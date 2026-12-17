"""
Author: Nevo Tamir & other contributers in the future
Date:   08/12/2026

Description:
    Generic interfaces for codecs and transforms.

    A *transform* is a reversible, length-preserving rewrite of the bytes that
    makes them easier to model (delta coding, splitting 16-bit words into lanes).
    A *codec* turns bytes into a compressed payload and back.

    Every concrete class has a small integer id and knows how to write its own
    parameters into the header and read them back, so the decoder can rebuild the
    exact same object from the encoded bytes alone (see ``factory.py``).
"""

# ---- Imports ---- #


# ---- Constants ---- #


# ---- Classes ---- #

class Transform(object):
    transform_id = None  # unique small int, set by subclasses

    def forward(self, data):
        """bytes -> bytes of the same length."""
        raise NotImplementedError

    def inverse(self, data):
        """Undo ``forward``."""
        raise NotImplementedError

    def write_params(self, out):
        """Append this transform's parameters to bytearray ``out``."""
        raise NotImplementedError

    @classmethod
    def read_params(cls, buf, pos):
        """Read parameters written by ``write_params``. Returns (obj, pos)."""
        raise NotImplementedError

    def __repr__(self):
        return "%s(%s)" % (type(self).__name__, ", ".join(
            "%s=%r" % kv for kv in sorted(vars(self).items())))


class Codec(object):
    codec_id = None  # unique small int, set by subclasses

    def encode(self, data):
        """bytes -> compressed payload (bytes)."""
        raise NotImplementedError

    def decode(self, payload, n):
        """Compressed payload -> the original ``n`` bytes."""
        raise NotImplementedError

    def write_params(self, out):
        raise NotImplementedError

    @classmethod
    def read_params(cls, buf, pos):
        raise NotImplementedError

    def __repr__(self):
        return "%s(%s)" % (type(self).__name__, ", ".join(
            "%s=%r" % kv for kv in sorted(vars(self).items())))


# ---- Functions ---- #
