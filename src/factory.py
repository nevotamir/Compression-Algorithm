"""
Author: Nevo Tamir & other contributers in the future
Date:   08/12/2026

Description:
    Plans, the factory that builds codecs/transforms from ids, and the
    container format.

    A *plan* is what the analyzer decides for one input: a list of transforms
    followed by one codec. The encoded file is

        varint  2 * original length n + w   (the empty input encodes to b"")
        if w == 1: the .mat header differences (mat_template.write_diffs);
                   the plan then covers only the n - 192 bytes after it
        plan:   either one varint PRESET_BASE + k (the k-th preset plan),
                or  varint number of transforms
                    per transform: varint id, then its parameters
                    varint codec id, then its parameters
        payload produced by the codec (runs to the end of the file)

    so the decoder can rebuild the exact plan with ``read_plan`` and undo it.
    Preset plans (presets.py) are the plans the analyzer picks for common
    inputs; naming one by its number saves the ~30 bytes of its parameters.
    To add a new codec or transform: subclass ``Codec``/``Transform``, give it a
    fresh id, and register it below.
"""

# ---- Imports ---- #

from bitio import read_varint, write_varint
from cm_codec import ContextMixCodec
from jpeg_codec import JpegCodec, JpegCodec2
from mat_template import read_diffs, write_diffs
from raw_codec import RawCodec
from tiff_transform import TiffOffsetsTransform
from tree_cm import TreeContextMixCodec
from transforms import DeltaTransform, LaneSplitTransform


# ---- Constants ---- #

CODECS = {cls.codec_id: cls for cls in (RawCodec, ContextMixCodec, JpegCodec,
                                         TreeContextMixCodec, JpegCodec2)}
TRANSFORMS = {cls.transform_id: cls for cls in (DeltaTransform, LaneSplitTransform,
                                                TiffOffsetsTransform)}

# Plan sections starting with a count at least this large name a preset.
PRESET_BASE = 64


# ---- Classes ---- #

class Plan(object):
    def __init__(self, codec, transforms=(), name=""):
        self.codec = codec
        self.transforms = list(transforms)
        self.name = name  # for logs only, not stored

    def describe(self):
        parts = [repr(t) for t in self.transforms]
        desc = getattr(self.codec, "describe", None)
        parts.append(desc() if desc else repr(self.codec))
        return (self.name + ": " if self.name else "") + " | ".join(parts)

    # ---- running a plan ----------------------------------------------------
    def apply(self, data):
        for t in self.transforms:
            data = t.forward(data)
        return self.codec.encode(data)

    def undo(self, payload, n):
        data = self.codec.decode(payload, n)
        for t in reversed(self.transforms):
            data = t.inverse(data)
        return data

    # ---- header ------------------------------------------------------------
    def write(self, out):
        write_varint(out, len(self.transforms))
        for t in self.transforms:
            write_varint(out, t.transform_id)
            t.write_params(out)
        write_varint(out, self.codec.codec_id)
        self.codec.write_params(out)


# ---- Functions ---- #

def build_codec(codec_id, buf, pos):
    """Factory: build the codec with id ``codec_id`` from header bytes."""
    try:
        cls = CODECS[codec_id]
    except KeyError:
        raise ValueError("unknown codec id %d" % codec_id)
    return cls.read_params(buf, pos)


def build_transform(transform_id, buf, pos):
    """Factory: build the transform with id ``transform_id`` from header bytes."""
    try:
        cls = TRANSFORMS[transform_id]
    except KeyError:
        raise ValueError("unknown transform id %d" % transform_id)
    return cls.read_params(buf, pos)


def read_plan(buf, pos):
    count, pos = read_varint(buf, pos)
    transforms = []
    for _ in range(count):
        tid, pos = read_varint(buf, pos)
        t, pos = build_transform(tid, buf, pos)
        transforms.append(t)
    cid, pos = read_varint(buf, pos)
    codec, pos = build_codec(cid, buf, pos)
    return Plan(codec, transforms), pos


def plan_bytes(plan):
    out = bytearray()
    plan.write(out)
    return bytes(out)


def pack(plan, n, payload, diffs=None, presets=()):
    """Container bytes. ``diffs``: .mat header differences when the plan
    codes only the body; ``presets``: plan_bytes of the preset plans."""
    out = bytearray()
    write_varint(out, (n << 1) | (diffs is not None))
    if diffs is not None:
        write_diffs(out, diffs)
    blob = plan_bytes(plan)
    if blob in presets:
        write_varint(out, PRESET_BASE + presets.index(blob))
    else:
        out += blob
    out += payload
    return bytes(out)


def unpack(encoded, presets=()):
    """Returns (plan, n, payload, diffs); diffs is None without a .mat header."""
    v, pos = read_varint(encoded, 0)
    n = v >> 1
    diffs = None
    if v & 1:
        diffs, pos = read_diffs(encoded, pos)
    count, after = read_varint(encoded, pos)
    if count >= PRESET_BASE:
        plan, _ = read_plan(presets[count - PRESET_BASE], 0)
        pos = after
    else:
        plan, pos = read_plan(encoded, pos)
    return plan, n, encoded[pos:], diffs
