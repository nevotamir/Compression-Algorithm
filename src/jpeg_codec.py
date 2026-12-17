"""
Author: Nevo Tamir & other contributers in the future
Date:   17/12/2026

Description:
    Lossless JPEG recompression codec (codec id 2).

    JPEG data is already Huffman coded, so a byte-level model gains little.
    This codec instead
      1. finds every baseline JPEG scan in the input (jpeg_format.parse_streams),
      2. Huffman-decodes each scan to its quantized DCT coefficients and checks
         that Huffman-encoding them again gives back the exact same bits,
      3. cuts the scans out; the remaining bytes (TIFF/JFIF headers, tables,
         anything else) go to an inner ContextMixCodec,
      4. codes the coefficients with jpeg_model (context mixing on DCT
         coefficients), which is far better than Huffman.
    The decoder rebuilds the remaining bytes, re-parses the same JPEG headers
    from them, decodes the coefficients, Huffman-encodes them and puts the
    scans back, so the output is bit-exact.

    Truncated scans (a file cut in the middle of a JPEG) are supported: only
    the complete MCUs are modelled and the leftover bits are stored as they
    are. Any scan that does not round-trip exactly is left in the remaining
    bytes, so the codec is safe on every input.

    Payload:
        varint  length of the remaining bytes
        varint  length of the inner codec payload, then that payload
        varint  number of cut scans; per scan:
                  varint index of the scan among those parsed from the
                         remaining bytes, varint complete MCUs,
                  varint leftover bit count, leftover bits (big-endian bytes),
                  1 byte: 1 if the scan ended with a lone 0xFF byte
        arithmetic-coded coefficients of all cut scans (to the end)
"""

# ---- Imports ---- #

from bitio import read_varint, write_varint
from cm_codec import ContextMixCodec
from codec_base import Codec
from jpeg_format import (ScanInfo, destuff, huffman_decode, huffman_encode,
                         parse_streams, stuff)
from jpeg_model import BitCoder, code_scan
from rangecoder import BinaryDecoder, BinaryEncoder


# ---- Constants ---- #


# ---- Classes ---- #

class _Cut(object):
    __slots__ = ("index", "info", "start", "end", "blocks", "mcus", "ntail", "tail",
                 "lone_ff")


class JpegCodec(Codec):
    codec_id = 2
    model_version = 1  # jpeg_model.code_scan version

    def __init__(self, inner=None):
        # inner: ContextMixCodec for the bytes that are not JPEG scans
        self.inner = inner if inner is not None else ContextMixCodec(
            [[(0, 1)], [(0, 2)], [(0, 3)]])

    def write_params(self, out):
        self.inner.write_params(out)

    @classmethod
    def read_params(cls, buf, pos):
        inner, pos = ContextMixCodec.read_params(buf, pos)
        return cls(inner), pos

    def describe(self):
        return "jpeg[%s]" % self.inner.describe()

    # ---- encoding ----------------------------------------------------------
    def encode(self, data):
        data = bytes(data)
        cuts = _find_cuts(data)
        rest = _cut_out(data, cuts)
        inner = self.inner.encode(rest)
        out = bytearray()
        write_varint(out, len(rest))
        write_varint(out, len(inner))
        out += inner
        write_varint(out, len(cuts))
        for cut in cuts:
            write_varint(out, cut.index)
            write_varint(out, cut.mcus)
            write_varint(out, cut.ntail)
            out += cut.tail.to_bytes((cut.ntail + 7) >> 3, "big")
            out.append(1 if cut.lone_ff else 0)
        if cuts:
            enc = BinaryEncoder()
            coder = BitCoder(enc=enc)
            for cut in cuts:
                code_scan(coder, cut.info, cut.blocks, self.model_version)
            out += enc.finish()
        return bytes(out)

    # ---- decoding ----------------------------------------------------------
    def decode(self, payload, n):
        rest_len, pos = read_varint(payload, 0)
        inner_len, pos = read_varint(payload, pos)
        rest = self.inner.decode(payload[pos:pos + inner_len], rest_len)
        pos += inner_len
        ncuts, pos = read_varint(payload, pos)
        if not ncuts:
            return rest
        infos = parse_streams(rest)
        cuts = []
        for _ in range(ncuts):
            index, pos = read_varint(payload, pos)
            mcus, pos = read_varint(payload, pos)
            ntail, pos = read_varint(payload, pos)
            nb = (ntail + 7) >> 3
            tail = int.from_bytes(payload[pos:pos + nb], "big")
            pos += nb
            lone = payload[pos]
            pos += 1
            info = infos[index]
            blocks = [[0] * 64 for _ in range(mcus * len(info.block_layout()))]
            cuts.append((info, blocks, ntail, tail, lone))
        coder = BitCoder(dec=BinaryDecoder(payload, pos))
        for info, blocks, _, _, _ in cuts:
            code_scan(coder, info, blocks, self.model_version)
        out = bytearray()
        last = 0
        for info, blocks, ntail, tail, lone in cuts:
            out += rest[last:info.start]
            out += _rebuild_scan(blocks, info, ntail, tail, lone)
            last = info.start
        out += rest[last:]
        return bytes(out)


class JpegCodec2(JpegCodec):
    """Same container, coefficient model version 2 (more contexts for the
    magnitude size and the sign of interior coefficients; ~0.15 s slower
    per direction on 64 KB)."""
    codec_id = 4
    model_version = 2

    def describe(self):
        return "jpeg2[%s]" % self.inner.describe()


# ---- Functions ---- #

def _rebuild_scan(blocks, info, ntail, tail, lone):
    coded, nbits = huffman_encode(blocks, info)
    value = int.from_bytes(coded, "big") >> (len(coded) * 8 - nbits) if nbits else 0
    value = (value << ntail) | tail
    total = nbits + ntail
    seg = stuff(value.to_bytes(total >> 3, "big"))
    return seg + b"\xff" if lone else seg


def _cut_out(data, cuts):
    out = bytearray()
    last = 0
    for cut in cuts:
        out += data[last:cut.start]
        last = cut.end
    out += data[last:]
    return bytes(out)


def _prepare(data, info):
    """Decode one scan of ``data`` and check the exact round trip.
    Returns a _Cut (without index) or None."""
    seg = data[info.start:info.end]
    lone = seg.endswith(b"\xff")
    if lone:
        seg = seg[:-1]
    if b"\xff" in seg.replace(b"\xff\x00", b""):
        return None
    bits = destuff(seg)
    nbits = len(bits) * 8
    blocks, mcus, used = huffman_decode(bits, nbits, info)
    if not mcus:
        return None
    try:
        coded, cbits = huffman_encode(blocks, info)
    except KeyError:
        return None
    if cbits != used:
        return None
    whole = int.from_bytes(bits, "big")
    if (int.from_bytes(coded, "big") >> (len(coded) * 8 - used)) != whole >> (nbits - used):
        return None
    cut = _Cut()
    cut.start = info.start
    cut.end = info.end
    cut.blocks = blocks
    cut.mcus = mcus
    cut.ntail = nbits - used
    cut.tail = whole & ((1 << cut.ntail) - 1)
    cut.lone_ff = lone
    return cut


def _find_cuts(data):
    """Scans of ``data`` to recompress, each verified to round-trip. The
    tables are taken from the data with the scans removed, exactly as the
    decoder will see them."""
    try:
        infos = parse_streams(data)
    except (ValueError, IndexError):
        return []
    chosen = list(range(len(infos)))
    for _ in range(len(infos) + 1):
        if not chosen:
            return []
        spans = [(infos[i].start, infos[i].end) for i in chosen]
        rest = bytearray()
        last = 0
        expected = {}
        removed = 0
        for i, (s, e) in zip(chosen, spans):
            rest += data[last:s]
            last = e
            expected[i] = s - removed
            removed += e - s
        rest += data[last:]
        try:
            rinfos = parse_streams(bytes(rest))
        except (ValueError, IndexError):
            return []
        if len(rinfos) != len(infos):
            return []
        cuts = []
        failed = []
        for i in chosen:
            rinfo = rinfos[i]
            if rinfo.start != expected[i] or rinfo.end != rinfo.start:
                failed.append(i)
                continue
            orig = infos[i]
            # decode the original bytes with the tables seen in the rest
            rinfo_on_data = _with_span(rinfo, orig.start, orig.end)
            cut = _prepare(data, rinfo_on_data)
            if cut is None:
                failed.append(i)
                continue
            cut.index = i
            cut.info = rinfo
            cuts.append(cut)
        if not failed:
            return cuts
        chosen = [i for i in chosen if i not in failed]
    return []


def _with_span(info, start, end):
    return ScanInfo(start, end, info.comps, info.mcu_x, info.mcu_y)
