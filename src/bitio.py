"""
Author: Nevo Tamir & other contributers in the future
Date:   08/12/2026

Description:
    Small helpers for writing and reading compact headers. Every number in
    the header is an unsigned LEB128 varint (7 bits per byte, high bit set
    on all bytes except the last), so small values take a single byte.
"""

# ---- Imports ---- #


# ---- Constants ---- #


# ---- Classes ---- #


# ---- Functions ---- #

def write_varint(out, value):
    """Append ``value`` (int >= 0) to bytearray ``out`` as a varint."""
    if value < 0:
        raise ValueError("varint must be non-negative")
    while True:
        low_bits = value & 0x7F
        value >>= 7
        if value:
            out.append(low_bits | 0x80)
        else:
            out.append(low_bits)
            return


def read_varint(buf, pos):
    """Read a varint from ``buf`` at ``pos``. Returns (value, new_pos)."""
    value = 0
    shift = 0
    while True:
        byte = buf[pos]
        pos += 1
        value |= (byte & 0x7F) << shift
        if byte < 0x80:
            return value, pos
        shift += 7
