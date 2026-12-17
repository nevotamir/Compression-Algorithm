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
        s = self.stride
        for i in range(self.start + s, len(data)):
            out[i] = (data[i] - data[i - s]) & 0xFF
        return bytes(out)

    def inverse(self, data):
        out = bytearray(data)
        s = self.stride
        for i in range(self.start + s, len(out)):
            out[i] = (out[i] + out[i - s]) & 0xFF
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

    def _split(self, n):
        start = min(self.start, n)
        body = (n - start) // self.width * self.width
        return start, start + body

    def forward(self, data):
        a, b = self._split(len(data))
        w = self.width
        body = data[a:b]
        lanes = b"".join(body[k::w] for k in range(w))
        return data[:a] + lanes + data[b:]

    def inverse(self, data):
        a, b = self._split(len(data))
        w = self.width
        count = (b - a) // w
        body = bytearray(b - a)
        for k in range(w):
            body[k::w] = data[a + k * count:a + (k + 1) * count]
        return data[:a] + bytes(body) + data[b:]

    def write_params(self, out):
        write_varint(out, self.width)
        write_varint(out, self.start)

    @classmethod
    def read_params(cls, buf, pos):
        width, pos = read_varint(buf, pos)
        start, pos = read_varint(buf, pos)
        return cls(width, start), pos


# ---- Functions ---- #
