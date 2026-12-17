"""
Author: Nevo Tamir & other contributers in the future
Date:   08/12/2026

Description:
    Stored (no compression) codec: the safe fallback for incompressible data.
"""

# ---- Imports ---- #

from codec_base import Codec


# ---- Constants ---- #


# ---- Classes ---- #

class RawCodec(Codec):
    codec_id = 0

    def encode(self, data):
        return bytes(data)

    def decode(self, payload, n):
        return bytes(payload[:n])

    def write_params(self, out):
        pass

    @classmethod
    def read_params(cls, buf, pos):
        return cls(), pos

    def describe(self):
        return "raw"


# ---- Functions ---- #
