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
        return self._apply(data, True)

    def inverse(self, data):
        return self._apply(data, False)

    def _apply(self, data, forward):
        tables = _find_tables(data, self.start)
        if not tables:
            return bytes(data)
        out = bytearray(data)
        for endian, offsets_pos, counts_pos, count in tables:
            word = endian + "I"
            if forward:
                order = range(count - 1, 0, -1)  # use original previous values
            else:
                order = range(1, count)          # previous already restored
            for k in order:
                previous, = struct.unpack_from(word, out, offsets_pos + 4 * (k - 1))
                size, = struct.unpack_from(word, out, counts_pos + 4 * (k - 1))
                current, = struct.unpack_from(word, out, offsets_pos + 4 * k)
                if forward:
                    current = (current - previous - size) & 0xFFFFFFFF
                else:
                    current = (current + previous + size) & 0xFFFFFFFF
                struct.pack_into(word, out, offsets_pos + 4 * k, current)
        return bytes(out)

    def write_params(self, out):
        write_varint(out, self.start)

    @classmethod
    def read_params(cls, buf, pos):
        start, pos = read_varint(buf, pos)
        return cls(start), pos


# ---- Functions ---- #

def _overlaps(span, others):
    """True if byte range ``span`` intersects any range in ``others``."""
    start, end = span
    return any(start < other_end and other_start < end for other_start, other_end in others)


def _read_directory(data, base):
    """(endian, directory start, directory end, {tag: (type, count, value)})
    of the first TIFF directory of a TIFF file starting at ``base``, or None."""
    length = len(data)
    if base + 8 > length or bytes(data[base:base + 4]) not in (b"II*\x00", b"MM\x00*"):
        return None
    endian = "<" if data[base] == 0x49 else ">"
    directory, = struct.unpack_from(endian + "I", data, base + 4)
    directory += base
    if directory + 2 > length:
        return None
    entry_count, = struct.unpack_from(endian + "H", data, directory)
    directory_end = directory + 2 + 12 * entry_count + 4
    if directory_end > length:
        return None
    tags = {}
    for k in range(entry_count):
        tag, field_type, count, value = struct.unpack_from(endian + "HHII", data,
                                                           directory + 2 + 12 * k)
        tags[tag] = (field_type, count, value)
    return endian, directory, directory_end, tags


def _find_tables(data, base):
    """[(endian, offsets_pos, counts_pos, usable_count)] in absolute positions
    of ``data``, or [] if there is nothing safe to transform."""
    directory_info = _read_directory(data, base)
    if directory_info is None:
        return []
    endian, directory, directory_end, tags = directory_info
    length = len(data)
    used = [(directory, directory_end), (base, base + 8)]
    tables = []
    for offsets_tag, counts_tag in TAG_PAIRS:
        if offsets_tag not in tags or counts_tag not in tags:
            continue
        (offsets_type, offsets_count, offsets_value) = tags[offsets_tag]
        (counts_type, counts_count, counts_value) = tags[counts_tag]
        # both tables must be LONG arrays (type 4) of the same length >= 2
        if offsets_type != 4 or counts_type != 4 or offsets_count != counts_count \
                or offsets_count < 2:
            continue
        offsets_pos, counts_pos = base + offsets_value, base + counts_value
        usable = min(offsets_count,
                     (length - offsets_pos) // 4 if length > offsets_pos else 0,
                     (length - counts_pos) // 4 if length > counts_pos else 0)
        if usable < 2:
            continue
        offsets_span = (offsets_pos, offsets_pos + 4 * offsets_count)
        counts_span = (counts_pos, counts_pos + 4 * offsets_count)
        if _overlaps(offsets_span, [counts_span] + used) or _overlaps(counts_span, used):
            continue
        used += [offsets_span, counts_span]
        tables.append((endian, offsets_pos, counts_pos, usable))
    return tables


def _short_or_long(field, endian):
    """Value of a one-number SHORT (type 3) or LONG (type 4) tag, else 0."""
    field_type, count, value = field
    if count != 1 or field_type not in (3, 4):
        return 0
    if field_type == 3 and endian == ">":
        value >>= 16  # a big-endian SHORT sits in the first two bytes
    return value & 0xFFFF if field_type == 3 else value


def find_count_table(data, search_limit=4096):
    """The first TIFF tile/strip byte-count table in ``data``, for
    count_table_model: (position, number of entries that fit in the data,
    endian, entries per row) or None. The TIFF file may start anywhere in the
    first ``search_limit`` bytes (after a wrapper such as a .mat header)."""
    for signature in (b"II*\x00", b"MM\x00*"):
        base = data.find(signature, 0, search_limit + 4)
        while base >= 0:
            tables = _find_tables(data, base)
            if tables:
                endian, _, counts_pos, usable = tables[0]
                tags = _read_directory(data, base)[3]
                width = 1
                if 324 in tags:  # tiles: tiles per row = ceil(image width / tile width)
                    image_width = _short_or_long(tags.get(256, (0, 0, 0)), endian)
                    tile_width = _short_or_long(tags.get(322, (0, 0, 0)), endian)
                    if image_width and tile_width:
                        width = -(-image_width // tile_width)
                return counts_pos, usable, endian, width
            base = data.find(signature, base + 1, search_limit + 4)
    return None
