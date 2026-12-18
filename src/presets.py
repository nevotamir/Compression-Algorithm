"""
Author: Nevo Tamir & other contributers in the future
Date:   17/12/2026

Description:
    The plans the analyzer uses for each kind of data, and the list of
    *preset* plans.

    A plan's parameters (codec id, table size, context list, ...) take about
    30 bytes in the header. Plans in PRESET_PLANS are instead written as one
    byte, their number in the list (see factory.pack). The list is part of
    the format: append new presets at the end, never reorder or edit them.

    Context choices (each context costs ~0.2 s per direction on 64 KB):
      text   orders 1, 2, 4 (previous bytes), the current word, and a match
             model that predicts the byte that followed the last occurrence
             of the previous 5 bytes (long repeats such as wiki markup).
      words  16-bit records: the position in the record with the byte
             before, the previous record, and the local level (mean of the
             same byte over the last 32 records); an APM refines the result.
      image  left pixel, upper pixel, the gradient predictor W+N-NW, and
             the pair (left, upper) quantized to 64 levels each; an APM
             with the previous pixel as context refines the result.
"""

# ---- Imports ---- #

from cm_codec import (BYTE, GRAD, MATCH, MEAN, ORDER, POS, QBYTE, TICK, WORD,
                      ContextMixCodec)
from factory import Plan, plan_bytes
from jpeg_codec import JpegCodec, JpegCodec2
from tiff_transform import TiffOffsetsTransform
from tree_cm import INDIRECT, PRIMER_FAST, TreeContextMixCodec


# ---- Constants ---- #

APM_ORDER0 = 7       # APM with learning rate 1/128, partial byte as context
APM_ORDER1 = 7 + 16  # same, plus the previous byte as context


# ---- Classes ---- #


# ---- Functions ---- #

def text_plan():
    return Plan(ContextMixCodec([[(ORDER, 1)], [(ORDER, 2)], [(ORDER, 4)],
                                 [(WORD, 0)], [(MATCH, 5)]], learning_rate=9), name="text")


def tree_text_plan(primer=2):
    # Text through the Huffman-tree codec: orders 1-3 as adaptive counters,
    # order 4 and the current word as bit histories (indirect), a direct
    # match model (repeats of >= 5 bytes), a second mixer weight set chosen
    # by the previous byte, and (for English) the built-in wiki primer.
    modes = (INDIRECT << 6) | (INDIRECT << 8)
    return Plan(TreeContextMixCodec([[(ORDER, 1)], [(ORDER, 2)], [(ORDER, 3)],
                                     [(ORDER, 4)], [(WORD, 0)]],
                                    learning_rate=5, apm_rate=0, match_min_length=5, primer=primer,
                                    previous_byte_mixer=1, context_modes=modes, skip_threshold=60),
                name="text-tree")


def tree_words_plan(w):
    # 16-bit records through the Huffman-tree codec: same contexts as
    # words_plan, plus a mixer weight set chosen by the previous byte and
    # faster-adapting counters (limit 15). About 30% faster than words_plan.
    return Plan(TreeContextMixCodec([[(POS, w), (BYTE, 1)], [(POS, w), (ORDER, w)],
                                     [(POS, w), (MEAN, w + (32 << 8))]],
                                    counter_limits=15, learning_rate=6, apm_rate=7,
                                    previous_byte_mixer=1),
                name="words-tree")


def tree_tick_plan(period):
    # Big-endian 16-bit values that sit near multiples of `period` (event
    # times on a clock grid): tree_words_plan(2) plus a context made of the
    # recent drift of the values around the grid (TICK atom) and the
    # previous byte.
    return Plan(TreeContextMixCodec([[(POS, 2), (BYTE, 1)], [(POS, 2), (ORDER, 2)],
                                     [(POS, 2), (MEAN, 2 + (32 << 8))],
                                     [(POS, 2), (TICK, period | (32 << 6) | (1 << 12)),
                                      (BYTE, 1)]],
                                    counter_limits=15, learning_rate=6, apm_rate=7,
                                    previous_byte_mixer=1),
                name="words-tick")


def words_plan(w):
    return Plan(ContextMixCodec([[(POS, w), (BYTE, 1)], [(POS, w), (ORDER, w)],
                                 [(POS, w), (MEAN, w + (32 << 8))]], apm=APM_ORDER0),
                name="words")


def image_plan(w):
    return Plan(ContextMixCodec([[(BYTE, 1)], [(BYTE, w)], [(GRAD, w)],
                                 [(QBYTE, 8 + 2), (QBYTE, w * 8 + 2)]], apm=APM_ORDER1),
                name="image")


def image_plan2(w):
    # 8-bit image: the previous two pixels (ORDER 2) as one context, which
    # also catches horizontal texture, the pixel above, the gradient
    # predictor, the coarse (left, above) pair and the left pixel alone;
    # slower-settling counters (limit 62).
    return Plan(ContextMixCodec([[(ORDER, 2)], [(BYTE, w)], [(GRAD, w)],
                                 [(QBYTE, 8 + 2), (QBYTE, w * 8 + 2)], [(BYTE, 1)]],
                                counter_limit=62, apm=APM_ORDER1),
                name="image")


def jpeg_plan(h, tiff):
    # JPEG recompression: scans are modelled as DCT coefficients, the
    # remaining bytes (TIFF tables, JPEG headers) by a small byte model.
    # The TIFF tile offset table becomes zeros with TiffOffsetsTransform.
    rest = ContextMixCodec([[(ORDER, 2)], [(BYTE, 4)], [(POS, 4), (BYTE, 4)], [(MATCH, 4)]])
    transforms = [TiffOffsetsTransform(h)] if tiff else []
    return Plan(JpegCodec(rest), transforms, name="jpeg")


def jpeg_plan2(h, tiff):
    # jpeg_plan with coefficient model version 2 (JpegCodec2).
    plan = jpeg_plan(h, tiff)
    return Plan(JpegCodec2(plan.codec.inner), plan.transforms, name="jpeg")


PRESET_PLANS = [text_plan(), words_plan(2), image_plan(512), jpeg_plan(0, True),
                tree_text_plan(2), tree_text_plan(0), tree_words_plan(2),
                tree_text_plan(3 | PRIMER_FAST), image_plan2(512), tree_tick_plan(48),
                jpeg_plan2(0, True)]
PRESET_BLOBS = [plan_bytes(p) for p in PRESET_PLANS]
