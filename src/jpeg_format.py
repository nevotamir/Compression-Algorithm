"""
Author: Nevo Tamir & other contributers in the future
Date:   17/12/2026

Description:
    Baseline JPEG syntax: find the entropy-coded scans inside any byte string,
    collect the tables they need, Huffman-decode a scan into quantized DCT
    coefficients and Huffman-encode them back to the identical bytes.

    Only what lossless recompression needs is implemented: baseline/extended
    sequential Huffman (SOF0/SOF1), 8-bit samples, no restart intervals. A scan
    that uses anything else is simply left alone (the caller keeps its bytes).

    ``parse_streams`` walks the data segment by segment from every SOI marker
    and returns, for each scan, where its entropy-coded data starts and ends
    plus a snapshot of the tables in force. It is run on the original file by
    the encoder and on the file *with the scans cut out* by the decoder; both
    see the same headers in the same order, so they get the same tables.
"""

# ---- Imports ---- #

import struct


# ---- Constants ---- #

# ZIGZAG[k] = natural (row * 8 + col) index of the k-th coefficient in scan order.
ZIGZAG = (0, 1, 8, 16, 9, 2, 3, 10, 17, 24, 32, 25, 18, 11, 4, 5,
          12, 19, 26, 33, 40, 48, 41, 34, 27, 20, 13, 6, 7, 14, 21, 28,
          35, 42, 49, 56, 57, 50, 43, 36, 29, 22, 15, 23, 30, 37, 44, 51,
          58, 59, 52, 45, 38, 31, 39, 46, 53, 60, 61, 54, 47, 55, 62, 63)

MAX_BLOCKS = 1 << 18  # refuse absurd frame sizes (inputs are at most 1 MiB)


# ---- Classes ---- #

class HuffTable(object):
    """One Huffman table: a 16-bit lookup for decoding, a code map for encoding."""

    def __init__(self, counts, symbols):
        self.lookup = [0] * 65536  # (symbol << 8) | length, 0 = invalid code
        self.codes = {}            # symbol -> (code, length)
        code = 0
        k = 0
        for length in range(1, 17):
            for _ in range(counts[length - 1]):
                sym = symbols[k]
                k += 1
                if code >= (1 << length):
                    raise ValueError("bad Huffman table")
                self.codes[sym] = (code, length)
                base = code << (16 - length)
                entry = (sym << 8) | length
                self.lookup[base:base + (1 << (16 - length))] = [entry] * (1 << (16 - length))
                code += 1
            code <<= 1


class ScanInfo(object):
    """Everything needed to decode one scan.

    comps: per scan component (h, v, quant_table_natural, dc_table, ac_table)
    in scan order; mcu_x, mcu_y: MCUs per row / column; ``start``/``end``: byte
    range of the entropy-coded data in the parsed buffer."""

    def __init__(self, start, end, comps, mcu_x, mcu_y):
        self.start = start
        self.end = end
        self.comps = comps
        self.mcu_x = mcu_x
        self.mcu_y = mcu_y

    def block_layout(self):
        """For every block of one MCU: (component index, dy, dx)."""
        out = []
        for ci, (h, v, _q, _dc, _ac) in enumerate(self.comps):
            for dy in range(v):
                for dx in range(h):
                    out.append((ci, dy, dx))
        return out


# ---- Functions ---- #

def _find_scan_end(data, pos):
    """First marker (0xFF followed by neither 0x00 nor RSTn) at or after pos,
    or len(data) if the data stops first."""
    n = len(data)
    while True:
        pos = data.find(b"\xff", pos)
        if pos < 0 or pos + 1 >= n:
            return n
        if data[pos + 1] == 0:
            pos += 2
            continue
        return pos


def parse_streams(data):
    """List of ScanInfo for the supported scans found in ``data``."""
    data = bytes(data)
    n = len(data)
    dqt = {}
    dht = {}
    sof = None
    scans = []
    pos = data.find(b"\xff\xd8")
    while pos >= 0:
        p = pos + 2
        restart = False
        while p + 4 <= n and data[p] == 0xFF:
            marker = data[p + 1]
            if marker == 0xD9:  # EOI
                p += 2
                break
            seg_len = (data[p + 2] << 8) | data[p + 3]
            if seg_len < 2 or p + 2 + seg_len > n:
                break
            seg = data[p + 4:p + 2 + seg_len]
            p += 2 + seg_len
            if marker == 0xDB:
                if not _read_dqt(seg, dqt):
                    break
            elif marker == 0xC4:
                if not _read_dht(seg, dht):
                    break
            elif marker in (0xC0, 0xC1):
                sof = _read_sof(seg)
            elif marker in (0xC2, 0xC3) or 0xC5 <= marker <= 0xCF and marker != 0xC8:
                sof = None  # progressive / lossless / arithmetic: unsupported
            elif marker == 0xDD:
                if len(seg) >= 2 and (seg[0] << 8 | seg[1]):
                    restart = True
            elif marker == 0xDA:
                end = _find_scan_end(data, p)
                info = None if restart else _scan_info(seg, sof, dqt, dht, p, end)
                if info is not None:
                    scans.append(info)
                p = end
        pos = data.find(b"\xff\xd8", max(p, pos + 2))
    return scans


def _read_dqt(seg, dqt):
    q = 0
    while q < len(seg):
        pq, tq = seg[q] >> 4, seg[q] & 15
        q += 1
        size = 128 if pq else 64
        if q + size > len(seg):
            return False
        if pq:
            vals = [(seg[q + 2 * i] << 8) | seg[q + 2 * i + 1] for i in range(64)]
        else:
            vals = list(seg[q:q + 64])
        q += size
        nat = [0] * 64
        for k in range(64):
            nat[ZIGZAG[k]] = vals[k] or 1
        dqt[tq] = nat
    return True


def _read_dht(seg, dht):
    q = 0
    while q < len(seg):
        if q + 17 > len(seg):
            return False
        tc, th = seg[q] >> 4, seg[q] & 15
        counts = list(seg[q + 1:q + 17])
        total = sum(counts)
        if q + 17 + total > len(seg):
            return False
        symbols = list(seg[q + 17:q + 17 + total])
        q += 17 + total
        try:
            dht[(tc, th)] = HuffTable(counts, symbols)
        except ValueError:
            return False
    return True


def _read_sof(seg):
    if len(seg) < 6:
        return None
    precision, height, width, ncomp = struct.unpack_from(">BHHB", seg, 0)
    if precision != 8 or len(seg) < 6 + 3 * ncomp or not height or not width:
        return None
    comps = {}
    for i in range(ncomp):
        cid, hv, tq = seg[6 + 3 * i], seg[7 + 3 * i], seg[8 + 3 * i]
        h, v = hv >> 4, hv & 15
        if not (1 <= h <= 4 and 1 <= v <= 4):
            return None
        comps[cid] = (h, v, tq)
    return (height, width, comps, ncomp)


def _scan_info(seg, sof, dqt, dht, start, end):
    if sof is None or not seg:
        return None
    height, width, comps, ncomp = sof
    ns = seg[0]
    if len(seg) < 4 + 2 * ns or ns < 1:
        return None
    ss, se, ahal = seg[1 + 2 * ns], seg[2 + 2 * ns], seg[3 + 2 * ns]
    if ss != 0 or se != 63 or ahal != 0:
        return None
    hmax = max(c[0] for c in comps.values())
    vmax = max(c[1] for c in comps.values())
    out = []
    for i in range(ns):
        cid, tables = seg[1 + 2 * i], seg[2 + 2 * i]
        if cid not in comps:
            return None
        h, v, tq = comps[cid]
        dc = dht.get((0, tables >> 4))
        ac = dht.get((1, tables & 15))
        q = dqt.get(tq)
        if dc is None or ac is None or q is None:
            return None
        out.append((h, v, list(q), dc, ac))
    if ns == 1:
        # non-interleaved: one block per MCU over the component's own grid
        h, v = out[0][0], out[0][1]
        cw = (width * h + hmax - 1) // hmax
        chh = (height * v + vmax - 1) // vmax
        out = [(1, 1) + out[0][2:]]
        mcu_x, mcu_y = (cw + 7) // 8, (chh + 7) // 8
    else:
        mcu_x = (width + 8 * hmax - 1) // (8 * hmax)
        mcu_y = (height + 8 * vmax - 1) // (8 * vmax)
    info = ScanInfo(start, end, out, mcu_x, mcu_y)
    if mcu_x * mcu_y * len(info.block_layout()) > MAX_BLOCKS:
        return None
    return info


def destuff(buf):
    """Remove JPEG byte stuffing (0xFF 0x00 -> 0xFF)."""
    return bytes(buf).replace(b"\xff\x00", b"\xff")


def stuff(buf):
    return bytes(buf).replace(b"\xff", b"\xff\x00")


def huffman_decode(bits, nbits, info):
    """Decode as many complete MCUs as fit in the first ``nbits`` bits of the
    destuffed scan ``bits``. Returns (blocks, mcus, bits_used); blocks is a
    flat list of 64-entry coefficient lists in natural order, DC as its value
    (not the difference)."""
    # one block reads at most 64 * (16 + 11) bits, so this padding keeps every
    # read in range until the per-block bounds check below stops the loop
    raw = bytes(bits) + bytes(256)
    layout = info.block_layout()
    tables = [(ci, info.comps[ci][3].lookup, info.comps[ci][4].lookup) for ci, _, _ in layout]
    pred = [0] * len(info.comps)
    zz = ZIGZAG
    blocks = []
    pos = 0
    used = 0
    mcus = 0
    total = info.mcu_x * info.mcu_y
    while mcus < total:
        mcu_blocks = []
        for ci, dct, act in tables:
            if pos > nbits:
                return blocks, mcus, used
            blk = [0] * 64
            p = pos >> 3
            e = dct[((raw[p] << 16 | raw[p + 1] << 8 | raw[p + 2]) >> (8 - (pos & 7))) & 0xFFFF]
            if not e:
                return blocks, mcus, used
            s = e >> 8
            pos += e & 255
            if s:
                if s > 11:
                    return blocks, mcus, used
                p = pos >> 3
                v = ((raw[p] << 24 | raw[p + 1] << 16 | raw[p + 2] << 8 | raw[p + 3])
                     >> (32 - s - (pos & 7))) & ((1 << s) - 1)
                pos += s
                if v < (1 << (s - 1)):
                    v -= (1 << s) - 1
                pred[ci] += v
            blk[0] = pred[ci]
            k = 1
            while k < 64:
                p = pos >> 3
                e = act[((raw[p] << 16 | raw[p + 1] << 8 | raw[p + 2]) >> (8 - (pos & 7))) & 0xFFFF]
                if not e:
                    return blocks, mcus, used
                pos += e & 255
                rs = e >> 8
                s = rs & 15
                if not s:
                    if rs == 0xF0:
                        k += 16
                        if k > 63:
                            return blocks, mcus, used
                        continue
                    if rs:
                        return blocks, mcus, used
                    break
                k += rs >> 4
                if k > 63 or s > 10:
                    return blocks, mcus, used
                p = pos >> 3
                v = ((raw[p] << 24 | raw[p + 1] << 16 | raw[p + 2] << 8 | raw[p + 3])
                     >> (32 - s - (pos & 7))) & ((1 << s) - 1)
                pos += s
                if v < (1 << (s - 1)):
                    v -= (1 << s) - 1
                blk[zz[k]] = v
                k += 1
            mcu_blocks.append(blk)
        if pos > nbits:
            break
        blocks.extend(mcu_blocks)
        mcus += 1
        used = pos
    return blocks, mcus, used


def huffman_encode(blocks, info):
    """Inverse of ``huffman_decode`` for complete MCUs: returns (bytes, nbits)
    of the destuffed bit string (last byte zero-padded)."""
    layout = info.block_layout()
    per_mcu = len(layout)
    tables = [(ci, info.comps[ci][3].codes, info.comps[ci][4].codes) for ci, _, _ in layout]
    pred = [0] * len(info.comps)
    zz = ZIGZAG
    out = bytearray()
    acc = 0
    nacc = 0
    total_bits = 0
    for b, blk in enumerate(blocks):
        ci, dcc, acc_codes = tables[b % per_mcu]
        # collect (code, length) pairs for this block, then flush
        diff = blk[0] - pred[ci]
        pred[ci] = blk[0]
        a = -diff if diff < 0 else diff
        s = a.bit_length()
        code, length = dcc[s]
        acc = (acc << length) | code
        nacc += length
        if s:
            acc = (acc << s) | (diff if diff > 0 else diff + (1 << s) - 1)
            nacc += s
        run = 0
        for k in range(1, 64):
            v = blk[zz[k]]
            if not v:
                run += 1
                continue
            while run > 15:
                code, length = acc_codes[0xF0]
                acc = (acc << length) | code
                nacc += length
                run -= 16
            a = -v if v < 0 else v
            s = a.bit_length()
            code, length = acc_codes[(run << 4) | s]
            acc = (acc << length) | code
            nacc += length
            acc = (acc << s) | (v if v > 0 else v + (1 << s) - 1)
            nacc += s
            run = 0
        if run:
            code, length = acc_codes[0]
            acc = (acc << length) | code
            nacc += length
        if nacc >= 64:
            keep = nacc & 7
            nbytes = nacc >> 3
            out += (acc >> keep).to_bytes(nbytes, "big")
            acc &= (1 << keep) - 1
            nacc = keep
            total_bits += nbytes * 8
    total_bits += nacc
    if nacc:
        pad = (-nacc) & 7
        out += (acc << pad).to_bytes((nacc + pad) >> 3, "big")
    return bytes(out), total_bits
