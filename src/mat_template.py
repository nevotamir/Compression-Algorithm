"""
Author: Nevo Tamir & other contributers in the future
Date:   17/12/2026

Description:
    Built-in template for the MATLAB .mat wrapper of the course files.

    Every sample file starts with the same 192-byte MATLAB v5 header: a text
    line with the creation time, then the description of one uint8 array
    called "Delta". Only the timestamp (about 5 characters) and the length
    fields change between files. Coding those 192 bytes with the context
    model still costs about 100 bytes per file, because the model has not
    seen them before.

    Here the header is compared with a template that is built into the code
    (with the length fields filled in from the input's size). The encoder
    stores only the bytes that differ, as (gap, byte) pairs, and compresses
    the rest of the file on its own. For the samples that is 5 differences,
    about 11 bytes instead of about 100. Inputs that do not match the template
    closely are left alone.
"""

# ---- Imports ---- #

import struct

from bitio import read_varint, write_varint


# ---- Constants ---- #

HEADER_LEN = 192
MAX_DIFFS = 24  # more differences than this: not our wrapper, do not strip

_TEXT = (b"MATLAB 5.0 MAT-file, Platform: MACI64, Created on: Sun Dec 11 18:34:55 2022"
         + b" " * 41)
_TAIL = (b"\x00\x00\x00\x00\x00\x00\x00\x00\x00\x01IM\x0e\x00\x00\x008\x00\x01\x00"
         b"\x06\x00\x00\x00\x08\x00\x00\x00\x06\x00\x00\x00\x00\x00\x00\x00"
         b"\x05\x00\x00\x00\x08\x00\x00\x00\x01\x00\x00\x00\x00\x00\x01\x00"
         b"\x01\x00\x00\x00\x05\x00\x00\x00Delta\x00\x00\x00"
         b"\x02\x00\x00\x00\x00\x00\x01\x00")

# Offsets of the little-endian uint32 length fields inside the header:
# (offset, value minus the body length).
_LENGTH_FIELDS = ((132, 56), (164, 0), (188, 0))


# ---- Classes ---- #


# ---- Functions ---- #

def template(body_len):
    """The expected 192-byte header for a body of ``body_len`` bytes."""
    header = bytearray(_TEXT + _TAIL)
    for offset, extra in _LENGTH_FIELDS:
        struct.pack_into("<I", header, offset, (body_len + extra) & 0xFFFFFFFF)
    return header


def find_diffs(data):
    """List of (position, byte) where ``data``'s header differs from the
    template, or None if ``data`` does not look like the wrapper."""
    if len(data) < HEADER_LEN:
        return None
    expected = template(len(data) - HEADER_LEN)
    diffs = [(i, data[i]) for i in range(HEADER_LEN) if data[i] != expected[i]]
    return diffs if len(diffs) <= MAX_DIFFS else None


def restore(diffs, body):
    """Rebuild the full input from the header differences and the body."""
    header = template(len(body))
    for pos, value in diffs:
        header[pos] = value
    return bytes(header) + bytes(body)


def write_diffs(out, diffs):
    """Write the differences as a count, then (gap from the previous
    position, byte) pairs."""
    write_varint(out, len(diffs))
    last = 0
    for pos, value in diffs:
        write_varint(out, pos - last)
        out.append(value)
        last = pos


def read_diffs(buf, pos):
    """Inverse of ``write_diffs``. Returns (diffs, pos)."""
    count, pos = read_varint(buf, pos)
    diffs = []
    last = 0
    for _ in range(count):
        gap, pos = read_varint(buf, pos)
        last += gap
        diffs.append((last, buf[pos]))
        pos += 1
    return diffs, pos
