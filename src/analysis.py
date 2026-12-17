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
from presets import (image_plan2, jpeg_plan2, tree_text_plan, tree_tick_plan, tree_words_plan,
                     words_plan)
from tree_cm import PRIMER_FAST
from raw_codec import RawCodec
from transforms import DeltaTransform, LaneSplitTransform


# ---- Constants ---- #

PROBE_BYTES = 4096  # payload bytes used to compare candidate plans

# Probes code only PROBE_BYTES, which touches far fewer slots than a 2^22
# table holds; building and freeing the full tables was half the probe time.
# 2^18 slots per context ranks the sample plans the same as 2^22.
PROBE_TABLE_BITS = 18

# Bytes counted as text by _text_fraction: printable ASCII, tab/LF/CR and
# bytes 0xC2..0xFF (UTF-8 lead bytes, Latin-1 letters).
_TEXT_BYTES = frozenset([9, 10, 13]) | frozenset(range(32, 127)) | frozenset(range(0xC2, 256))
_NON_TEXT = bytes(b for b in range(256) if b not in _TEXT_BYTES)

# Very common English words; text where they are frequent gets the English
# / wiki primer (primer.py).
_ENGLISH_WORDS = (b" the ", b" of ", b" and ", b" in ", b" is ", b" to ")


# ---- Classes ---- #

class Profile(object):
    def __init__(self, n):
        self.n = n
        self.container = None   # "mat" or None
        self.header_len = 0     # bytes before the payload
        self.kind = "binary"    # text | image8 | jpeg | words | binary
        self.width = 0          # image width in bytes (image8)
        self.word_size = 0      # record size (words)
        self.period = 0         # clock period of big-endian 16-bit words (0: none)
        self.tiff = False       # payload is a TIFF file
        self.english = False    # text with common English words (use the primer)
        self.notes = []

    def __repr__(self):
        return "Profile(%s)" % ", ".join(
            "%s=%r" % kv for kv in sorted(vars(self).items()))


# ---- Functions ---- #

def _mat_payload_offset(data):
    """Offset of the first numeric array's data in a MATLAB v5 .mat file,
    or 0 if the file is not one we understand."""
    if len(data) < 136 or not data.startswith(b"MATLAB 5.0 MAT-file"):
        return 0
    if data[126:128] != b"IM":  # little-endian marker
        return 0
    mtype, msize = struct.unpack_from("<II", data, 128)
    if mtype != 14:  # miMATRIX
        return 0
    pos = 136
    end = min(len(data), pos + msize)
    last = 0
    while pos + 8 <= end:
        word, = struct.unpack_from("<I", data, pos)
        if word >> 16:  # small data element: 4-byte tag, data packed inside
            size = word >> 16
            last = pos + 4
            pos += 8
        else:
            size, = struct.unpack_from("<I", data, pos + 4)
            last = pos + 8
            pos += 8 + ((size + 7) & ~7)
    return last if last < len(data) else 0


def _entropy(counts, total):
    h = 0.0
    for c in counts:
        if c:
            p = c / total
            h -= p * math.log2(p)
    return h


def _byte_entropy(buf):
    counts = [0] * 256
    for b, c in Counter(buf).items():  # counted in C
        counts[b] = c
    return _entropy(counts, len(buf)) if buf else 0.0


def _text_fraction(buf):
    if not buf:
        return 0.0
    good = len(bytes(buf).translate(None, _NON_TEXT))  # drops non-text bytes in C
    return good / len(buf)


def _tiff_info(buf):
    """Parse a TIFF header. Returns dict of the tags we care about (may be
    empty if the IFD is past the end, e.g. a truncated file)."""
    if len(buf) < 8 or buf[:4] not in (b"II*\x00", b"MM\x00*"):
        return None
    e = "<" if buf[:2] == b"II" else ">"
    ifd, = struct.unpack_from(e + "I", buf, 4)
    info = {"ifd": ifd}
    if ifd + 2 > len(buf):
        return info
    count, = struct.unpack_from(e + "H", buf, ifd)
    for k in range(count):
        p = ifd + 2 + 12 * k
        if p + 12 > len(buf):
            break
        tag, typ, cnt = struct.unpack_from(e + "HHI", buf, p)
        if typ == 3:
            val, = struct.unpack_from(e + "H", buf, p + 8)
        else:
            val, = struct.unpack_from(e + "I", buf, p + 8)
        info[tag] = val
    return info


def _best_stride(buf):
    """Find the record/row length that best predicts each byte from the byte
    that many positions back. Returns (stride, mean_abs_diff, diff_at_1)."""
    sample = buf[:6000]
    if len(sample) < 1024:
        return 1, 0.0, 0.0
    candidates = list(range(1, 17)) + list(range(32, min(4097, len(sample) // 2), 16))
    best = None
    d1 = None
    for s in candidates:
        a = sample[s:]
        m = sum(map(abs, map(sub, a, sample))) / len(a)  # same sum, loop in C
        if s == 1:
            d1 = m
        if best is None or m < best[1] - 1e-9:
            best = (s, m)
    return best[0], best[1], d1


def analyze(data):
    prof = Profile(len(data))
    off = _mat_payload_offset(data)
    if off:
        prof.container = "mat"
        prof.header_len = off
    payload = data[prof.header_len:]
    if not payload:
        return prof

    tiff = _tiff_info(payload)
    if tiff is not None:
        prof.tiff = True
        comp = tiff.get(259)
        prof.notes.append("tiff compression=%s" % comp)
        if comp in (6, 7):
            prof.kind = "jpeg"
            return prof
        if 256 in tiff and tiff.get(258, 8) == 8 and tiff.get(277, 1) == 1:
            prof.kind = "image8"
            prof.width = tiff[256]
            return prof
        # IFD missing (truncated file): fall through to statistics

    if _text_fraction(payload[:16384]) > 0.97:
        prof.kind = "text"
        sample = payload[:16384].lower()
        prof.english = sum(sample.count(w) for w in _ENGLISH_WORDS) * 400 >= len(sample)
        return prof

    sample = payload[:16384]
    # fixed-size records: bytes at different offsets in the record look
    # very different (e.g. high byte of small 16-bit numbers is mostly 0)
    for w in (2, 4):
        lanes = [_byte_entropy(sample[k::w]) for k in range(w)]
        if max(lanes) - min(lanes) > 2.0:
            prof.kind = "words"
            prof.word_size = w
            prof.notes.append("lane entropies %s" % ["%.2f" % h for h in lanes])
            if w == 2:
                prof.period = _clock_period(sample)
            return prof

    stride, diff, diff1 = _best_stride(payload)
    prof.notes.append("best stride %d (mad %.1f, at 1: %.1f)" % (stride, diff, diff1))
    if stride >= 32 and diff1 < 40:
        prof.kind = "image8"
        prof.width = stride
        return prof
    if _byte_entropy(sample) > 7.9:
        prof.kind = "jpeg" if payload.find(b"\xff\xd8") >= 0 else "random"
    return prof


def _clock_period(sample):
    """Period P (16..63) when most non-zero big-endian 16-bit values of
    ``sample`` lie within P/16 + 1 of a multiple of P, else 0."""
    vals = [v for v in struct.unpack(">%dH" % (len(sample) // 2), sample[:len(sample) & ~1])
            if v]
    if len(vals) < 256:
        return 0
    best, best_score = 0, 0.3
    for period in range(16, 64):
        tol = period // 16 + 1
        half = period >> 1
        near = sum(1 for v in vals if abs((v + half) % period - half) <= tol)
        score = near / len(vals) - (2 * tol + 1) / period
        if score > best_score:
            best, best_score = period, score
    return best


def candidate_plans(prof):
    """Plans worth trying for this profile, best guess first.

    The plans for text, 16-bit words, 8-bit images and JPEG come from
    presets.py (one candidate each, so no probe is needed). Each context
    costs roughly 0.2 s per direction on 64 KB in CPython."""
    h = prof.header_len
    cm = ContextMixCodec
    plans = []
    if prof.kind == "text":
        plans.append(tree_text_plan((3 | PRIMER_FAST) if prof.english else 0))
    elif prof.kind == "words":
        w = prof.word_size
        plans.append(tree_tick_plan(prof.period) if prof.period else tree_words_plan(w))
        plans.append(Plan(cm([[(POS, w)], [(POS, w), (ORDER, 1)], [(POS, w), (ORDER, 2)]]),
                          [LaneSplitTransform(w, h)], name="words-lanes"))
    elif prof.kind == "image8":
        plans.append(image_plan2(prof.width))
    elif prof.kind == "jpeg":
        plans.append(jpeg_plan2(h, prof.tiff))
    elif prof.kind == "random":
        # Already-compressed data: keep the model cheap, raw fallback guards it.
        plans.append(Plan(cm([[(ORDER, 1)], [(ORDER, 2)]]), name="binary-light"))
    else:
        plans.append(Plan(cm([[(ORDER, 1)], [(ORDER, 2)], [(ORDER, 3)]]), name="generic"))
        plans.append(Plan(cm([[(ORDER, 1)], [(ORDER, 2)]]),
                          [DeltaTransform(1, h)], name="generic-delta"))
    return plans


def choose_plan(data, prof=None, log=None):
    """Pick the plan to use. With several candidates, compress a probe slice
    with each and keep the smallest."""
    if prof is None:
        prof = analyze(data)
    plans = candidate_plans(prof)
    if log:
        log("profile: %r" % prof)
    if len(plans) == 1:
        return plans[0]
    probe = data[:prof.header_len + PROBE_BYTES]
    best = None
    for plan in plans:
        size = len(_probe_version(plan).apply(probe))
        if log:
            log("probe %6d  %s" % (size, plan.describe()))
        if best is None or size < best[0]:
            best = (size, plan)
    return best[1]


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
