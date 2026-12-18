"""
Author: Nevo Tamir & other contributers in the future
Date:   08/12/2026

Description:
    Preprocessing: look at the input and decide how to compress it.

    ``analyze(data)`` returns a ``Profile`` (what the data looks like) and
    ``candidate_plans(profile)`` turns it into one or more ``Plan`` objects.
    ``choose_plan`` picks among candidates by compressing a short probe slice
    with each, so a wrong guess costs little.

    Detection steps:
      1. Container: a MATLAB v5 .mat wrapper is parsed so the real payload offset
         is known (``header_len``); transforms skip the wrapper.
      2. Content type of the payload: text, TIFF (raw 8-bit image or JPEG tiles),
         fixed-size numeric records (16/32-bit words), 2-D image width found by
         autocorrelation, or generic binary.
"""

# ---- Imports ---- #

import copy
import math
import struct
from collections import Counter
from operator import sub

from cm_codec import ORDER, POS, ContextMixCodec
from factory import Plan
from presets import (image_plan4, jpeg_plan5, tree_text_plan, tree_text_plan2, tree_tick_plan2,
                     tree_words_plan)
from raw_codec import RawCodec
from transforms import DeltaTransform, LaneSplitTransform
from tree_cm import PRIMER_FAST


# ---- Constants ---- #

PROBE_BYTES = 4096  # payload bytes used to compare candidate plans

# Probes code only PROBE_BYTES, which touches far fewer slots than a 2^22
# table holds; building and freeing the full tables was half the probe time.
# 2^18 slots per context ranks the sample plans the same as 2^22.
PROBE_TABLE_BITS = 18

# How much of the payload the statistics below look at.
SAMPLE_BYTES = 16384

# Bytes counted as text by _text_fraction: printable ASCII, tab/LF/CR and
# bytes 0xC2..0xFF (UTF-8 lead bytes, Latin-1 letters).
_TEXT_BYTES = frozenset([9, 10, 13]) | frozenset(range(32, 127)) | frozenset(range(0xC2, 256))
_NON_TEXT = bytes(b for b in range(256) if b not in _TEXT_BYTES)

# Very common English words; text where they are frequent gets the English
# / wiki primer (primer.py).
_ENGLISH_WORDS = (b" the ", b" of ", b" and ", b" in ", b" is ", b" to ")


# ---- Classes ---- #

class Profile(object):
    """What the analyzer found out about one input."""

    def __init__(self, length):
        self.length = length
        self.container = None   # "mat" or None
        self.header_len = 0     # bytes before the payload
        self.kind = "binary"    # text | image8 | jpeg | words | random | binary
        self.width = 0          # image width in bytes (image8)
        self.word_size = 0      # record size (words)
        self.period = 0         # clock period of big-endian 16-bit words (0: none)
        self.tiff = False       # payload is a TIFF file
        self.english = False    # text with common English words (use the primer)
        self.english_throughout = False  # ... in every part of the file, not only its start
        self.notes = []         # free-form findings, for logs

    def __repr__(self):
        return "Profile(%s)" % ", ".join(
            "%s=%r" % item for item in sorted(vars(self).items()))


# ---- Functions ---- #

def _mat_payload_offset(data):
    """Offset of the first numeric array's data in a MATLAB v5 .mat file,
    or 0 if the file is not one we understand."""
    if len(data) < 136 or not data.startswith(b"MATLAB 5.0 MAT-file"):
        return 0
    if data[126:128] != b"IM":  # little-endian marker
        return 0
    matrix_type, matrix_size = struct.unpack_from("<II", data, 128)
    if matrix_type != 14:  # miMATRIX
        return 0
    # Walk the sub-elements of the matrix; the payload is the data of the last one.
    pos = 136
    end = min(len(data), pos + matrix_size)
    last_data = 0
    while pos + 8 <= end:
        tag, = struct.unpack_from("<I", data, pos)
        if tag >> 16:  # small data element: 4-byte tag, data packed inside
            last_data = pos + 4
            pos += 8
        else:
            size, = struct.unpack_from("<I", data, pos + 4)
            last_data = pos + 8
            pos += 8 + ((size + 7) & ~7)
    return last_data if last_data < len(data) else 0


def _byte_entropy(buf):
    """Order-0 entropy of ``buf`` in bits per byte."""
    if not buf:
        return 0.0
    total = len(buf)
    entropy = 0.0
    # Sum in byte-value order, so the float result never depends on the order
    # in which the bytes first appear.
    for _, count in sorted(Counter(buf).items()):  # counted in C
        p = count / total
        entropy -= p * math.log2(p)
    return entropy


def _text_fraction(buf):
    if not buf:
        return 0.0
    text_count = len(bytes(buf).translate(None, _NON_TEXT))  # drops non-text bytes in C
    return text_count / len(buf)


def _is_english(buf):
    """True if the very common English words are frequent in ``buf``."""
    lowered = bytes(buf).lower()
    return sum(lowered.count(word) for word in _ENGLISH_WORDS) * 400 >= len(lowered)


def _tiff_info(buf):
    """Parse a TIFF header. Returns {"ifd": offset, tag: value, ...} for the
    tags found (only "ifd" if the directory is past the end, e.g. a
    truncated file), or None if ``buf`` is not a TIFF file."""
    if len(buf) < 8 or buf[:4] not in (b"II*\x00", b"MM\x00*"):
        return None
    endian = "<" if buf[:2] == b"II" else ">"
    directory, = struct.unpack_from(endian + "I", buf, 4)
    info = {"ifd": directory}
    if directory + 2 > len(buf):
        return info
    entry_count, = struct.unpack_from(endian + "H", buf, directory)
    for k in range(entry_count):
        pos = directory + 2 + 12 * k
        if pos + 12 > len(buf):
            break
        tag, field_type, _ = struct.unpack_from(endian + "HHI", buf, pos)
        if field_type == 3:  # SHORT
            value, = struct.unpack_from(endian + "H", buf, pos + 8)
        else:
            value, = struct.unpack_from(endian + "I", buf, pos + 8)
        info[tag] = value
    return info


def _best_stride(buf):
    """Find the record/row length that best predicts each byte from the byte
    that many positions back. Returns (stride, mean_abs_diff, diff_at_1)."""
    sample = buf[:6000]
    if len(sample) < 1024:
        return 1, 0.0, 0.0
    candidates = list(range(1, 17)) + list(range(32, min(4097, len(sample) // 2), 16))
    best_stride = best_difference = None
    difference_at_1 = None
    for stride in candidates:
        shifted = sample[stride:]
        # mean |sample[i + stride] - sample[i]|, summed in C
        difference = sum(map(abs, map(sub, shifted, sample))) / len(shifted)
        if stride == 1:
            difference_at_1 = difference
        if best_stride is None or difference < best_difference - 1e-9:
            best_stride, best_difference = stride, difference
    return best_stride, best_difference, difference_at_1


def analyze(data):
    """Profile of ``data``: container, kind of payload and its parameters."""
    profile = Profile(len(data))
    offset = _mat_payload_offset(data)
    if offset:
        profile.container = "mat"
        profile.header_len = offset
    payload = data[profile.header_len:]
    if not payload:
        return profile

    tiff = _tiff_info(payload)
    if tiff is not None:
        profile.tiff = True
        compression = tiff.get(259)
        profile.notes.append("tiff compression=%s" % compression)
        if compression in (6, 7):  # JPEG
            profile.kind = "jpeg"
            return profile
        # 256 = width, 258 = bits per sample, 277 = samples per pixel
        if 256 in tiff and tiff.get(258, 8) == 8 and tiff.get(277, 1) == 1:
            profile.kind = "image8"
            profile.width = tiff[256]
            return profile
        # IFD missing (truncated file): fall through to statistics

    sample = payload[:SAMPLE_BYTES]
    if _text_fraction(sample) > 0.97:
        profile.kind = "text"
        profile.english = _is_english(sample)
        # The trees per previous byte of tree_text_plan2 are built from the
        # primer; they cost bytes where the file stops looking like it (e.g.
        # binary data after the text), so every block has to pass.
        blocks = [payload[start:start + SAMPLE_BYTES]
                  for start in range(0, len(payload), SAMPLE_BYTES)]
        profile.english_throughout = profile.english and all(
            _text_fraction(block) > 0.97 and _is_english(block)
            for block in blocks if len(block) >= 1024)
        return profile

    # fixed-size records: bytes at different offsets in the record look
    # very different (e.g. high byte of small 16-bit numbers is mostly 0)
    for width in (2, 4):
        lane_entropies = [_byte_entropy(sample[lane::width]) for lane in range(width)]
        if max(lane_entropies) - min(lane_entropies) > 2.0:
            profile.kind = "words"
            profile.word_size = width
            profile.notes.append("lane entropies %s" % ["%.2f" % h for h in lane_entropies])
            if width == 2:
                profile.period = _clock_period(sample)
            return profile

    stride, difference, difference_at_1 = _best_stride(payload)
    profile.notes.append("best stride %d (mad %.1f, at 1: %.1f)"
                         % (stride, difference, difference_at_1))
    if stride >= 32 and difference_at_1 < 40:
        profile.kind = "image8"
        profile.width = stride
        return profile
    if _byte_entropy(sample) > 7.9:
        profile.kind = "jpeg" if payload.find(b"\xff\xd8") >= 0 else "random"
    return profile


def _clock_period(sample):
    """Period P (16..63) when most non-zero big-endian 16-bit values of
    ``sample`` lie within P/16 + 1 of a multiple of P, else 0."""
    values = [value for value in
              struct.unpack(">%dH" % (len(sample) // 2), sample[:len(sample) & ~1]) if value]
    if len(values) < 256:
        return 0
    best_period, best_score = 0, 0.3
    for period in range(16, 64):
        tolerance = period // 16 + 1
        half = period >> 1
        near = sum(1 for value in values if abs((value + half) % period - half) <= tolerance)
        # fraction near the grid minus the fraction expected by chance
        score = near / len(values) - (2 * tolerance + 1) / period
        if score > best_score:
            best_period, best_score = period, score
    return best_period


def candidate_plans(profile):
    """Plans worth trying for this profile, best guess first.

    The plans for text, 16-bit words, 8-bit images and JPEG come from
    presets.py. Each context costs roughly 0.2 s per direction on 64 KB in
    CPython."""
    start = profile.header_len
    if profile.kind == "text":
        if profile.english_throughout:
            return [tree_text_plan2()]
        return [tree_text_plan((3 | PRIMER_FAST) if profile.english else 0)]
    if profile.kind == "words":
        width = profile.word_size
        if profile.period:
            first = tree_tick_plan2(profile.period)
        else:
            first = tree_words_plan(width)
        lanes = Plan(ContextMixCodec([[(POS, width)], [(POS, width), (ORDER, 1)],
                                      [(POS, width), (ORDER, 2)]]),
                     [LaneSplitTransform(width, start)], name="words-lanes")
        return [first, lanes]
    if profile.kind == "image8":
        return [image_plan4(profile.width)]
    if profile.kind == "jpeg":
        return [jpeg_plan5(start, profile.tiff)]
    if profile.kind == "random":
        # Already-compressed data: keep the model cheap, raw fallback guards it.
        return [Plan(ContextMixCodec([[(ORDER, 1)], [(ORDER, 2)]]), name="binary-light")]
    return [Plan(ContextMixCodec([[(ORDER, 1)], [(ORDER, 2)], [(ORDER, 3)]]), name="generic"),
            Plan(ContextMixCodec([[(ORDER, 1)], [(ORDER, 2)]]),
                 [DeltaTransform(1, start)], name="generic-delta")]


def choose_plan(data, profile=None, log=None):
    """Pick the plan to use. With several candidates, compress a probe slice
    with each and keep the smallest."""
    if profile is None:
        profile = analyze(data)
    plans = candidate_plans(profile)
    if log:
        log("profile: %r" % profile)
    if len(plans) == 1:
        return plans[0]
    probe = data[:profile.header_len + PROBE_BYTES]
    best_size = best_plan = None
    for plan in plans:
        size = len(_probe_version(plan).apply(probe))
        if log:
            log("probe %6d  %s" % (size, plan.describe()))
        if best_plan is None or size < best_size:
            best_size, best_plan = size, plan
    return best_plan


def _probe_version(plan):
    """The plan with smaller codec tables, for scoring a short probe. The
    returned plan is only used to rank candidates; the chosen plan itself
    (full tables) is what gets stored and run on the whole file."""
    codec = plan.codec
    if getattr(codec, "table_bits", 0) > PROBE_TABLE_BITS:
        codec = copy.copy(codec)
        codec.table_bits = PROBE_TABLE_BITS
    return Plan(codec, plan.transforms, plan.name)


def fallback_plan():
    return Plan(RawCodec(), name="raw")
