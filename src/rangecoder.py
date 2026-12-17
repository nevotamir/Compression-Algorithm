"""
Author: Nevo Tamir & other contributers in the future
Date:   08/12/2026

Description:
    Binary arithmetic coder (carry-less, 32-bit, as in lpaq1).

    Probabilities are 12-bit integers: p = P(bit == 1) * 4096, 1 <= p <= 4095.
    The coder keeps an interval [low, high] of 32-bit numbers. Each bit splits
    the interval at ``middle`` in proportion to p and keeps the half the bit
    falls in. Once low and high agree on their top byte, that byte is final:
    the encoder writes it and both sides shift it out.

    The encoder and decoder are kept tiny so that model code can inline them
    (cm_codec and tree_cm copy these steps into their generated kernels).
"""

# ---- Imports ---- #


# ---- Constants ---- #


# ---- Classes ---- #

class BinaryEncoder(object):
    __slots__ = ("low", "high", "out")

    def __init__(self):
        self.low = 0
        self.high = 0xFFFFFFFF
        self.out = bytearray()

    def encode(self, bit, p):
        low = self.low
        high = self.high
        middle = low + ((high - low) >> 12) * p
        if bit:
            high = middle
        else:
            low = middle + 1
        while not ((low ^ high) & 0xFF000000):
            self.out.append(high >> 24)
            low = (low << 8) & 0xFFFFFFFF
            high = ((high << 8) & 0xFFFFFFFF) | 0xFF
        self.low = low
        self.high = high

    def finish(self):
        # One byte is enough: the decoder pads missing input with 0xFF, so the
        # value it sees is (low >> 24) followed by 0xFF..., which lies inside
        # [low, high] because low and high differ in their top byte.
        self.out.append(self.low >> 24)
        out = self.out
        # Trailing 0xFF bytes are implied by the decoder's padding.
        end = len(out)
        while end and out[end - 1] == 0xFF:
            end -= 1
        return bytes(out[:end])


class BinaryDecoder(object):
    __slots__ = ("low", "high", "code", "buf", "pos")

    def __init__(self, buf, pos=0):
        self.buf = buf
        self.pos = pos
        self.low = 0
        self.high = 0xFFFFFFFF
        code = 0
        for _ in range(4):
            code = (code << 8) | self._next_byte()
        self.code = code  # the next 32 bits of the coded stream

    def _next_byte(self):
        pos = self.pos
        self.pos = pos + 1
        if pos < len(self.buf):
            return self.buf[pos]
        return 0xFF

    def decode(self, p):
        low = self.low
        high = self.high
        middle = low + ((high - low) >> 12) * p
        if self.code <= middle:
            bit = 1
            high = middle
        else:
            bit = 0
            low = middle + 1
        while not ((low ^ high) & 0xFF000000):
            low = (low << 8) & 0xFFFFFFFF
            high = ((high << 8) & 0xFFFFFFFF) | 0xFF
            self.code = ((self.code << 8) & 0xFFFFFFFF) | self._next_byte()
        self.low = low
        self.high = high
        return bit


# ---- Functions ---- #
