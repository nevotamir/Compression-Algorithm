"""
Author: Nevo Tamir & other contributers in the future
Date:   08/12/2026

Description:
    Binary arithmetic coder (carry-less, 32-bit, as in lpaq1).

    Probabilities are 12-bit integers: p = P(bit == 1) * 4096, 1 <= p <= 4095.
    The encoder and decoder are kept tiny so that model code can inline them.
"""

# ---- Imports ---- #


# ---- Constants ---- #


# ---- Classes ---- #

class BinaryEncoder(object):
    __slots__ = ("x1", "x2", "out")

    def __init__(self):
        self.x1 = 0
        self.x2 = 0xFFFFFFFF
        self.out = bytearray()

    def encode(self, bit, p):
        x1 = self.x1
        x2 = self.x2
        xmid = x1 + ((x2 - x1) >> 12) * p
        if bit:
            x2 = xmid
        else:
            x1 = xmid + 1
        while not ((x1 ^ x2) & 0xFF000000):
            self.out.append(x2 >> 24)
            x1 = (x1 << 8) & 0xFFFFFFFF
            x2 = ((x2 << 8) & 0xFFFFFFFF) | 0xFF
        self.x1 = x1
        self.x2 = x2

    def finish(self):
        # One byte is enough: the decoder pads missing input with 0xFF, so the
        # value it sees is (x1 >> 24) followed by 0xFF..., which lies inside
        # [x1, x2] because x1 and x2 differ in their top byte.
        self.out.append(self.x1 >> 24)
        out = self.out
        # Trailing 0xFF bytes are implied by the decoder's padding.
        end = len(out)
        while end and out[end - 1] == 0xFF:
            end -= 1
        return bytes(out[:end])


class BinaryDecoder(object):
    __slots__ = ("x1", "x2", "x", "buf", "pos")

    def __init__(self, buf, pos=0):
        self.buf = buf
        self.pos = pos
        self.x1 = 0
        self.x2 = 0xFFFFFFFF
        x = 0
        for _ in range(4):
            x = (x << 8) | self._next()
        self.x = x

    def _next(self):
        pos = self.pos
        self.pos = pos + 1
        if pos < len(self.buf):
            return self.buf[pos]
        return 0xFF

    def decode(self, p):
        x1 = self.x1
        x2 = self.x2
        xmid = x1 + ((x2 - x1) >> 12) * p
        if self.x <= xmid:
            bit = 1
            x2 = xmid
        else:
            bit = 0
            x1 = xmid + 1
        while not ((x1 ^ x2) & 0xFF000000):
            x1 = (x1 << 8) & 0xFFFFFFFF
            x2 = ((x2 << 8) & 0xFFFFFFFF) | 0xFF
            self.x = ((self.x << 8) & 0xFFFFFFFF) | self._next()
        self.x1 = x1
        self.x2 = x2
        return bit


# ---- Functions ---- #
