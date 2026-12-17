"""
Author: Nevo Tamir & other contributers in the future
Date:   08/12/2026

Description:
    Reversible, length-preserving byte transforms.

    Each transform leaves the first ``start`` bytes untouched, so a file header
    (for example the MATLAB .mat wrapper) is not mixed into the payload logic.
"""

# ---- Imports ---- #

from bitio import read_varint, write_varint
from codec_base import Transform


# ---- Constants ---- #


# ---- Classes ---- #

class DeltaTransform(Transform):
    """out[i] = data[i] - data[i - stride] (mod 256), for i >= start + stride.

    stride=1 predicts each byte from its left neighbour; stride=width predicts
    an image pixel from the one above it.
    """

    transform_id = 1

    def __init__(self, stride=1, start=0):
        self.stride = stride
        self.start = start

    def forward(self, data):
        out = bytearray(data)
        stride = self.stride
        for i in range(self.start + stride, len(data)):
            out[i] = (data[i] - data[i - stride]) & 0xFF
        return bytes(out)

    def inverse(self, data):
        out = bytearray(data)
        stride = self.stride
        for i in range(self.start + stride, len(out)):
            out[i] = (out[i] + out[i - stride]) & 0xFF
        return bytes(out)

    def write_params(self, out):
        write_varint(out, self.stride)
        write_varint(out, self.start)

    @classmethod
    def read_params(cls, buf, pos):
        stride, pos = read_varint(buf, pos)
        start, pos = read_varint(buf, pos)
        return cls(stride, start), pos


class LaneSplitTransform(Transform):
    """Group the bytes of fixed-size records by position ("lanes").

    For 16-bit words (width=2), all high bytes come first, then all low bytes.
    Bytes after the last whole record stay at the end, unchanged.
    """

    transform_id = 2

    def __init__(self, width=2, start=0):
        self.width = width
        self.start = start

    def _body_range(self, length):
        """(start, end) of the whole records after the untouched prefix."""
        start = min(self.start, length)
        body_length = (length - start) // self.width * self.width
        return start, start + body_length

    def forward(self, data):
        start, end = self._body_range(len(data))
        width = self.width
        body = data[start:end]
        lanes = b"".join(body[lane::width] for lane in range(width))
        return data[:start] + lanes + data[end:]

    def inverse(self, data):
        start, end = self._body_range(len(data))
        width = self.width
        record_count = (end - start) // width
        body = bytearray(end - start)
        for lane in range(width):
            lane_start = start + lane * record_count
            body[lane::width] = data[lane_start:lane_start + record_count]
        return data[:start] + bytes(body) + data[end:]

    def write_params(self, out):
        write_varint(out, self.width)
        write_varint(out, self.start)

    @classmethod
    def read_params(cls, buf, pos):
        width, pos = read_varint(buf, pos)
        start, pos = read_varint(buf, pos)
        return cls(width, start), pos


# ---- Functions ---- #
