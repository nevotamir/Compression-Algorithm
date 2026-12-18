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
        (JpegCodec3Counts only) varint 1 + position of the byte-count table
                in the remaining bytes, or 0 if none was cut out; if one was:
                varint entries, 1 byte (1 = big-endian), varint entries per row
        varint  number of cut scans; per scan:
                  varint index of the scan among those parsed from the
                         remaining bytes, varint complete MCUs,
                  varint leftover bit count, leftover bits (big-endian bytes),
                  1 byte: 1 if the scan ended with a lone 0xFF byte
        arithmetic-coded byte-count table (if any), then the coefficients of
        all cut scans (to the end)
"""

# ---- Imports ---- #

import struct

from bitio import read_varint, write_varint
from cm_codec import ORDER, ContextMixCodec
from codec_base import Codec
from count_table_model import code_counts
from count_table_model import new_coder as new_count_coder
from jpeg_format import destuff, huffman_decode, huffman_encode, parse_streams, stuff
from jpeg_model import BitCoder, code_scan
from rangecoder import BinaryDecoder, BinaryEncoder
from tiff_transform import find_count_table


# ---- Constants ---- #


# ---- Classes ---- #

class ScanCut(object):
    """One scan cut out of the input: where it was, its coefficients, and the
    bits after its last complete MCU, kept as they are."""
    __slots__ = ("index", "info", "start", "end", "blocks", "mcus", "tail_bit_count",
                 "tail", "lone_ff")


class JpegCodec(Codec):
    codec_id = 2
    model_version = 1     # jpeg_model.code_scan version
    count_table = False   # code a TIFF byte-count table with count_table_model

    def __init__(self, inner=None):
        # inner: ContextMixCodec for the bytes that are not JPEG scans
        if inner is None:
            inner = ContextMixCodec([[(ORDER, 1)], [(ORDER, 2)], [(ORDER, 3)]])
        self.inner = inner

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
        table = find_count_table(rest) if self.count_table else None
        if table:
            table_pos, table_length, endian, width = table
            counts = list(struct.unpack_from("%s%dI" % (endian, table_length), rest, table_pos))
            rest = rest[:table_pos] + rest[table_pos + 4 * table_length:]
        inner_payload = self.inner.encode(rest)
        out = bytearray()
        write_varint(out, len(rest))
        write_varint(out, len(inner_payload))
        out += inner_payload
        if self.count_table:
            if table:
                write_varint(out, table_pos + 1)
                write_varint(out, table_length)
                out.append(1 if endian == ">" else 0)
                write_varint(out, width)
            else:
                write_varint(out, 0)
        write_varint(out, len(cuts))
        for cut in cuts:
            write_varint(out, cut.index)
            write_varint(out, cut.mcus)
            write_varint(out, cut.tail_bit_count)
            out += cut.tail.to_bytes((cut.tail_bit_count + 7) >> 3, "big")
            out.append(1 if cut.lone_ff else 0)
        if cuts or table:
            encoder = BinaryEncoder()
            if table:
                code_counts(new_count_coder(encoder=encoder), counts, width)
            coder = BitCoder(encoder=encoder)
            for cut in cuts:
                code_scan(coder, cut.info, cut.blocks, self.model_version)
            out += encoder.finish()
        return bytes(out)

    # ---- decoding ----------------------------------------------------------
    def decode(self, payload, n):
        rest_length, pos = read_varint(payload, 0)
        inner_length, pos = read_varint(payload, pos)
        rest = self.inner.decode(payload[pos:pos + inner_length], rest_length)
        pos += inner_length
        table_pos = 0
        if self.count_table:
            table_pos, pos = read_varint(payload, pos)
            if table_pos:
                table_length, pos = read_varint(payload, pos)
                endian = ">" if payload[pos] else "<"
                pos += 1
                width, pos = read_varint(payload, pos)
        cut_count, pos = read_varint(payload, pos)
        scans = []
        for _ in range(cut_count):
            index, pos = read_varint(payload, pos)
            mcus, pos = read_varint(payload, pos)
            tail_bit_count, pos = read_varint(payload, pos)
            tail_byte_count = (tail_bit_count + 7) >> 3
            tail = int.from_bytes(payload[pos:pos + tail_byte_count], "big")
            pos += tail_byte_count
            lone_ff = payload[pos]
            pos += 1
            scans.append((index, mcus, tail_bit_count, tail, lone_ff))
        if not cut_count and not table_pos:
            return rest
        decoder = BinaryDecoder(payload, pos)
        if table_pos:
            counts = [0] * table_length
            code_counts(new_count_coder(decoder=decoder), counts, width)
            table_pos -= 1
            rest = (rest[:table_pos] + struct.pack("%s%dI" % (endian, table_length), *counts)
                    + rest[table_pos:])
        if not cut_count:
            return rest
        infos = parse_streams(rest)
        cuts = []
        for index, mcus, tail_bit_count, tail, lone_ff in scans:
            info = infos[index]
            blocks = [[0] * 64 for _ in range(mcus * len(info.block_layout()))]
            cuts.append((info, blocks, tail_bit_count, tail, lone_ff))
        coder = BitCoder(decoder=decoder)
        for info, blocks, _, _, _ in cuts:
            code_scan(coder, info, blocks, self.model_version)
        out = bytearray()
        last = 0
        for info, blocks, tail_bit_count, tail, lone_ff in cuts:
            # In the rest, every cut scan is an empty span at info.start.
            out += rest[last:info.start]
            out += _rebuild_scan(blocks, info, tail_bit_count, tail, lone_ff)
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


class JpegCodec3(JpegCodec):
    """Same container, coefficient model version 3 (sharper position
    statistics for the interior zero flags and the edge sizes and mantissas;
    about 8% slower than version 2)."""
    codec_id = 5
    model_version = 3

    def describe(self):
        return "jpeg3[%s]" % self.inner.describe()


class JpegCodec3Counts(JpegCodec3):
    """JpegCodec3, plus the TIFF tile/strip byte-count table (if the data has
    one) cut out of the remaining bytes and coded as numbers by
    count_table_model instead of by the inner byte model."""
    codec_id = 6
    count_table = True

    def describe(self):
        return "jpeg3c[%s]" % self.inner.describe()


# ---- Functions ---- #

def _rebuild_scan(blocks, info, tail_bit_count, tail, lone_ff):
    """The original bytes of a cut scan: Huffman-coded blocks, then the tail
    bits, byte-stuffed, plus the lone 0xFF if there was one."""
    coded, bit_count = huffman_encode(blocks, info)
    value = int.from_bytes(coded, "big") >> (len(coded) * 8 - bit_count) if bit_count else 0
    value = (value << tail_bit_count) | tail
    total_bits = bit_count + tail_bit_count
    segment = stuff(value.to_bytes(total_bits >> 3, "big"))
    return segment + b"\xff" if lone_ff else segment


def _cut_out(data, cuts):
    """``data`` without the byte ranges of ``cuts``."""
    out = bytearray()
    last = 0
    for cut in cuts:
        out += data[last:cut.start]
        last = cut.end
    out += data[last:]
    return bytes(out)


def _prepare(data, info):
    """Decode one scan of ``data`` and check the exact round trip.
    Returns a ScanCut (without index and info) or None."""
    segment = data[info.start:info.end]
    lone_ff = segment.endswith(b"\xff")
    if lone_ff:
        segment = segment[:-1]
    if b"\xff" in segment.replace(b"\xff\x00", b""):
        return None  # a marker inside the scan (e.g. RSTn): not supported
    bits = destuff(segment)
    bit_count = len(bits) * 8
    blocks, mcus, used = huffman_decode(bits, bit_count, info)
    if not mcus:
        return None
    try:
        coded, coded_bit_count = huffman_encode(blocks, info)
    except KeyError:
        return None  # a symbol the Huffman table cannot code
    if coded_bit_count != used:
        return None
    whole = int.from_bytes(bits, "big")
    if (int.from_bytes(coded, "big") >> (len(coded) * 8 - used)) != whole >> (bit_count - used):
        return None
    cut = ScanCut()
    cut.start = info.start
    cut.end = info.end
    cut.blocks = blocks
    cut.mcus = mcus
    cut.tail_bit_count = bit_count - used
    cut.tail = whole & ((1 << cut.tail_bit_count) - 1)
    cut.lone_ff = lone_ff
    return cut


def _find_cuts(data):
    """Scans of ``data`` to recompress, each verified to round-trip. The
    tables are taken from the data with the scans removed, exactly as the
    decoder will see them. Scans that fail are dropped and the rest is
    checked again, until every remaining scan works (or none is left)."""
    try:
        infos = parse_streams(data)
    except (ValueError, IndexError):
        return []
    chosen = list(range(len(infos)))
    for _ in range(len(infos) + 1):
        if not chosen:
            return []
        rest = bytearray()
        last = 0
        expected_start = {}  # where each cut scan will sit in the rest
        removed = 0
        for i in chosen:
            start, end = infos[i].start, infos[i].end
            rest += data[last:start]
            last = end
            expected_start[i] = start - removed
            removed += end - start
        rest += data[last:]
        try:
            rest_infos = parse_streams(bytes(rest))
        except (ValueError, IndexError):
            return []
        if len(rest_infos) != len(infos):
            return []
        cuts = []
        failed = []
        for i in chosen:
            rest_info = rest_infos[i]
            if rest_info.start != expected_start[i] or rest_info.end != rest_info.start:
                failed.append(i)
                continue
            # decode the original bytes with the tables seen in the rest
            original = infos[i]
            cut = _prepare(data, rest_info.with_span(original.start, original.end))
            if cut is None:
                failed.append(i)
                continue
            cut.index = i
            cut.info = rest_info
            cuts.append(cut)
        if not failed:
            return cuts
        chosen = [i for i in chosen if i not in failed]
    return []
