"""
Author: Nevo Tamir & other contributers in the future
Date:   17/12/2026

Description:
    TiffOffsetsTransform (transform id 3): makes the TIFF tile/strip offset
    table predictable.

    A tiled TIFF stores two tables of 32-bit numbers: TileOffsets (where each
    tile starts) and TileByteCounts (its size). Tiles are written one after
    the other, so offset[k] == offset[k-1] + count[k-1] almost always. The
    transform replaces every offset[k] (k >= 1) by
        offset[k] - offset[k-1] - count[k-1]   (mod 2^32),
    which is 0 for such files, and the context model then codes the whole
    offset table in a few bytes. Strips (StripOffsets / StripByteCounts) are
    handled the same way.

    Only the offset table changes. The TIFF header, the directory and the
    counts table stay as they are, so the inverse finds the same tables.
    Entries cut off by the end of the data are skipped. If the layout looks
    odd (tables overlapping each other or the directory) nothing is changed.
"""

# ---- Imports ---- #

import struct

from bitio import read_varint, write_varint
from codec_base import Transform


# ---- Constants ---- #

TAG_PAIRS = ((324, 325), (273, 279))  # (offsets tag, byte counts tag)


# ---- Classes ---- #

class TiffOffsetsTransform(Transform):
    transform_id = 3

    def __init__(self, start=0):
        self.start = start  # where the TIFF file begins (after a wrapper)

    def forward(self, data):
        return self._run(data, True)

    def inverse(self, data):
        return self._run(data, False)

    def _run(self, data, forward):
        tables = _find_tables(data, self.start)
        if not tables:
            return bytes(data)
        out = bytearray(data)
        for e, po, pc, count in tables:
            fmt = e + "I"
            if forward:
                order = range(count - 1, 0, -1)  # use original previous values
            else:
                order = range(1, count)          # previous already restored
            for k in order:
                prev, = struct.unpack_from(fmt, out, po + 4 * (k - 1))
                size, = struct.unpack_from(fmt, out, pc + 4 * (k - 1))
                cur, = struct.unpack_from(fmt, out, po + 4 * k)
                if forward:
                    cur = (cur - prev - size) & 0xFFFFFFFF
                else:
                    cur = (cur + prev + size) & 0xFFFFFFFF
                struct.pack_into(fmt, out, po + 4 * k, cur)
        return bytes(out)

    def write_params(self, out):
        write_varint(out, self.start)

    @classmethod
    def read_params(cls, buf, pos):
        start, pos = read_varint(buf, pos)
        return cls(start), pos


# ---- Functions ---- #

def _find_tables(data, base):
    """[(endian, offsets_pos, counts_pos, usable_count)] in absolute positions
    of ``data``, or [] if there is nothing safe to transform."""
    n = len(data)
    if base + 8 > n or bytes(data[base:base + 4]) not in (b"II*\x00", b"MM\x00*"):
        return []
    e = "<" if data[base] == 0x49 else ">"
    ifd, = struct.unpack_from(e + "I", data, base + 4)
    ifd += base
    if ifd + 2 > n:
        return []
    entries, = struct.unpack_from(e + "H", data, ifd)
    ifd_end = ifd + 2 + 12 * entries + 4
    if ifd_end > n:
        return []
    tags = {}
    for k in range(entries):
        tag, typ, cnt, val = struct.unpack_from(e + "HHII", data, ifd + 2 + 12 * k)
        tags[tag] = (typ, cnt, val)
    used = [(ifd, ifd_end), (base, base + 8)]
    out = []
    for off_tag, cnt_tag in TAG_PAIRS:
        if off_tag not in tags or cnt_tag not in tags:
            continue
        (t1, c1, v1), (t2, c2, v2) = tags[off_tag], tags[cnt_tag]
        if t1 != 4 or t2 != 4 or c1 != c2 or c1 < 2:
            continue
        po, pc = base + v1, base + v2
        usable = min(c1, (n - po) // 4 if n > po else 0, (n - pc) // 4 if n > pc else 0)
        if usable < 2:
            continue
        spans = [(po, po + 4 * c1), (pc, pc + 4 * c1)]
        if any(a < d and c < b for a, b in spans[:1] for c, d in spans[1:] + used):
            continue
        if any(a < d and c < b for a, b in spans[1:] for c, d in used):
            continue
        used.extend(spans)
        out.append((e, po, pc, usable))
    return out
