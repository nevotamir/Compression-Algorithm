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
from jpeg_codec import JpegCodec, JpegCodec2, JpegCodec3, JpegCodec3Counts, JpegCodec4
from mat_template import read_diffs, write_diffs
from raw_codec import RawCodec
from tiff_transform import TiffOffsetsTransform
from tree_cm import TreeContextMixCodec, TreeContextMixCodec2
from transforms import DeltaTransform, LaneSplitTransform


# ---- Constants ---- #

CODECS = {cls.codec_id: cls for cls in (RawCodec, ContextMixCodec, JpegCodec,
                                         TreeContextMixCodec, JpegCodec2,
                                         JpegCodec3, JpegCodec3Counts,
                                         TreeContextMixCodec2, JpegCodec4)}
TRANSFORMS = {cls.transform_id: cls for cls in (DeltaTransform, LaneSplitTransform,
                                                TiffOffsetsTransform)}

# Plan sections starting with a count at least this large name a preset.
PRESET_BASE = 64


# ---- Classes ---- #

class Plan(object):
    """Transforms applied in order, then one codec."""

    def __init__(self, codec, transforms=(), name=""):
        self.codec = codec
        self.transforms = list(transforms)
        self.name = name  # for logs only, not stored

    def describe(self):
        parts = [transform.describe() for transform in self.transforms]
        parts.append(self.codec.describe())
        return (self.name + ": " if self.name else "") + " | ".join(parts)

    # ---- running a plan ----------------------------------------------------
    def apply(self, data):
        for transform in self.transforms:
            data = transform.forward(data)
        return self.codec.encode(data)

    def undo(self, payload, n):
        data = self.codec.decode(payload, n)
        for transform in reversed(self.transforms):
            data = transform.inverse(data)
        return data

    # ---- header ------------------------------------------------------------
    def write(self, out):
        write_varint(out, len(self.transforms))
        for transform in self.transforms:
            write_varint(out, transform.transform_id)
            transform.write_params(out)
        write_varint(out, self.codec.codec_id)
        self.codec.write_params(out)


# ---- Functions ---- #

def _build(registry, kind, object_id, buf, pos):
    """Factory: build the codec or transform with id ``object_id`` of
    ``registry`` from its header bytes. Returns (object, pos)."""
    if object_id not in registry:
        raise ValueError("unknown %s id %d" % (kind, object_id))
    return registry[object_id].read_params(buf, pos)


def read_plan(buf, pos):
    """Inverse of ``Plan.write``. Returns (plan, pos)."""
    transform_count, pos = read_varint(buf, pos)
    transforms = []
    for _ in range(transform_count):
        transform_id, pos = read_varint(buf, pos)
        transform, pos = _build(TRANSFORMS, "transform", transform_id, buf, pos)
        transforms.append(transform)
    codec_id, pos = read_varint(buf, pos)
    codec, pos = _build(CODECS, "codec", codec_id, buf, pos)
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
    plan_header = plan_bytes(plan)
    if plan_header in presets:
        write_varint(out, PRESET_BASE + presets.index(plan_header))
    else:
        out += plan_header
    out += payload
    return bytes(out)


def unpack(encoded, presets=()):
    """Returns (plan, n, payload, diffs); diffs is None without a .mat header."""
    first, pos = read_varint(encoded, 0)
    n = first >> 1
    diffs = None
    if first & 1:
        diffs, pos = read_diffs(encoded, pos)
    transform_count, after_count = read_varint(encoded, pos)
    if transform_count >= PRESET_BASE:
        plan, _ = read_plan(presets[transform_count - PRESET_BASE], 0)
        pos = after_count
    else:
        plan, pos = read_plan(encoded, pos)
    return plan, n, encoded[pos:], diffs
