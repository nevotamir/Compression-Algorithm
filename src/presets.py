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

    Plans in use (analysis.candidate_plans):
      text   English from start to end: tree_text_plan2, the Huffman-tree
             codec with one tree per previous byte, orders 1-4, the current
             word, the word pair, a direct match model and the wiki primer.
             Other text: tree_text_plan (one tree, no word pair; the primer
             only if the start is English).
      words  tree_words_plan / tree_tick_plan2: 16-bit records with the
             position in the record, the previous record and the local
             level; tree_tick_plan2 adds the clock-grid drift (TICK atom).
      image  image_plan4: the coarse (left, above) pair, the previous two
             pixels, the gradient predictor W+N-NW (64 levels), the linear
             extrapolations 2W-WW and 2N-NN (32 levels each) and the one
             along the diagonal, 2NW-NWNW, plus an order-1 APM; found by a
             greedy search on Samp4.
      jpeg   jpeg_plan5: DCT coefficient model version 3, TIFF byte-count
             table coded as numbers, optimized Huffman tables regenerated
             from the coefficients instead of stored.
    text_plan, words_plan, tree_tick_plan, image_plan to image_plan3 and
    jpeg_plan to jpeg_plan4 are no longer chosen by the analyzer; they stay
    only because their presets are part of the format.
"""

# ---- Imports ---- #

from cm_codec import (BYTE, EXTRAP, GRAD, GRADQ, MATCH, MEAN, ORDER, POS, QBYTE, TICK,
                      WORD, ContextMixCodec)
from factory import Plan, plan_bytes
from jpeg_codec import JpegCodec, JpegCodec2, JpegCodec3, JpegCodec3Counts, JpegCodec4
from tiff_transform import TiffOffsetsTransform
from tree_cm import INDIRECT, PRIMER_FAST, TreeContextMixCodec, TreeContextMixCodec2


# ---- Constants ---- #

APM_ORDER0 = 7       # APM with learning rate 1/128, partial byte as context
APM_ORDER1 = 7 + 16  # same, plus the previous byte as context
APM_ORDER1_FAST = 6 + 16  # learning rate 1/64, previous byte as context


# ---- Classes ---- #


# ---- Functions ---- #

def text_plan():
    # Retired: kept for preset 0.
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
                                    learning_rate=5, apm_rate=0, match_min_length=5,
                                    primer=primer, previous_byte_mixer=1, context_modes=modes,
                                    skip_threshold=60),
                name="text-tree")


def tree_text_plan2(primer=3 | PRIMER_FAST):
    # English text: tree_text_plan with one Huffman tree per previous byte
    # (TreeContextMixCodec2; about 20% fewer decisions per byte) and the time
    # that saves spent on a sixth context, the current word together with
    # the word before it. 1.2% smaller than tree_text_plan on Samp1 in about
    # the same time. (pair_weight=64, pair_minimum=12 saves 15 more bytes
    # there but needs ~2% more decisions.)
    modes = (INDIRECT << 6) | (INDIRECT << 8)
    return Plan(TreeContextMixCodec2([[(ORDER, 1)], [(ORDER, 2)], [(ORDER, 3)],
                                      [(ORDER, 4)], [(WORD, 0)], [(WORD, 1)]],
                                     learning_rate=6, apm_rate=0, match_min_length=5,
                                     primer=primer, previous_byte_mixer=1, context_modes=modes,
                                     skip_threshold=60, pair_weight=256, pair_minimum=8),
                name="text-trees")


def tree_words_plan(width):
    # 16-bit records through the Huffman-tree codec: same contexts as
    # words_plan, plus a mixer weight set chosen by the previous byte and
    # faster-adapting counters (limit 15). About 30% faster than words_plan.
    return Plan(TreeContextMixCodec([[(POS, width), (BYTE, 1)], [(POS, width), (ORDER, width)],
                                     [(POS, width), (MEAN, width + (32 << 8))]],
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


def tree_tick_plan2(period):
    # tree_tick_plan with counters that keep averaging for longer (limit 60
    # instead of 15): the statistics of such data barely change along the
    # file. (A fifth context, the drift without the previous byte, saves 20
    # more bytes on Samp2 but costs 0.5 s, and files that only start like
    # this then come close to the time limit.)
    plan = tree_tick_plan(period)
    codec = plan.codec
    return Plan(TreeContextMixCodec(codec.contexts, counter_limits=60,
                                    learning_rate=codec.learning_rate, apm_rate=codec.apm_rate,
                                    previous_byte_mixer=codec.previous_byte_mixer),
                name="words-tick")


def words_plan(width):
    # Retired: kept for preset 1.
    return Plan(ContextMixCodec([[(POS, width), (BYTE, 1)], [(POS, width), (ORDER, width)],
                                 [(POS, width), (MEAN, width + (32 << 8))]], apm=APM_ORDER0),
                name="words")


def image_plan(width):
    # Retired: kept for preset 2.
    return Plan(ContextMixCodec([[(BYTE, 1)], [(BYTE, width)], [(GRAD, width)],
                                 [(QBYTE, 8 + 2), (QBYTE, width * 8 + 2)]], apm=APM_ORDER1),
                name="image")


def image_plan2(width):
    # 8-bit image: the previous two pixels (ORDER 2) as one context, which
    # also catches horizontal texture, the pixel above, the gradient
    # predictor, the coarse (left, above) pair and the left pixel alone;
    # slower-settling counters (limit 62).
    return Plan(ContextMixCodec([[(ORDER, 2)], [(BYTE, width)], [(GRAD, width)],
                                 [(QBYTE, 8 + 2), (QBYTE, width * 8 + 2)], [(BYTE, 1)]],
                                counter_limit=62, apm=APM_ORDER1),
                name="image")


def image_plan3(width):
    # 8-bit image, 4 contexts (faster than image_plan2 and smaller on Samp4):
    # the coarse (left, above) pair, the previous two pixels, the coarse
    # gradient predictor and the coarse linear extrapolations from the left
    # and from above; slow-settling counters (limit 63, rate 1/(n + 2)).
    return Plan(ContextMixCodec([[(QBYTE, 8 + 2), (QBYTE, width * 8 + 2)], [(ORDER, 2)],
                                 [(GRADQ, width * 8 + 2)],
                                 [(EXTRAP, 8 + 3), (EXTRAP, width * 8 + 3)]],
                                counter_limit=63, apm=APM_ORDER1_FAST, counter_rate=(10, 20)),
                name="image")


def image_plan4(width):
    # image_plan3 plus a fifth context: the coarse linear extrapolation along
    # the diagonal, 2 * NW - NWNW (32 levels).
    plan = image_plan3(width)
    codec = plan.codec
    contexts = list(codec.contexts) + [[(EXTRAP, (width + 1) * 8 + 3)]]
    return Plan(ContextMixCodec(contexts, counter_limit=codec.counter_limit, apm=codec.apm,
                                counter_rate=codec.counter_rate),
                name="image")


def jpeg_plan(start, tiff):
    # Retired (kept for preset 3; jpeg_plan2 builds on it).
    # JPEG recompression: scans are modelled as DCT coefficients, the
    # remaining bytes (TIFF tables, JPEG headers) by a small byte model.
    # The TIFF tile offset table becomes zeros with TiffOffsetsTransform.
    rest = ContextMixCodec([[(ORDER, 2)], [(BYTE, 4)], [(POS, 4), (BYTE, 4)], [(MATCH, 4)]])
    transforms = [TiffOffsetsTransform(start)] if tiff else []
    return Plan(JpegCodec(rest), transforms, name="jpeg")


def jpeg_plan2(start, tiff):
    # jpeg_plan with coefficient model version 2 (JpegCodec2).
    plan = jpeg_plan(start, tiff)
    return Plan(JpegCodec2(plan.codec.inner), plan.transforms, name="jpeg")


def jpeg_plan3(start, tiff):
    # jpeg_plan with coefficient model version 3 (JpegCodec3).
    plan = jpeg_plan(start, tiff)
    return Plan(JpegCodec3(plan.codec.inner), plan.transforms, name="jpeg")


def jpeg_plan4(start, tiff):
    # jpeg_plan3 with the TIFF byte-count table coded as numbers
    # (JpegCodec3Counts).
    plan = jpeg_plan(start, tiff)
    return Plan(JpegCodec3Counts(plan.codec.inner), plan.transforms, name="jpeg")


def jpeg_plan5(start, tiff):
    # jpeg_plan4 without the Huffman tables that the coefficients determine
    # (JpegCodec4).
    plan = jpeg_plan(start, tiff)
    return Plan(JpegCodec4(plan.codec.inner), plan.transforms, name="jpeg")


PRESET_PLANS = [text_plan(), words_plan(2), image_plan(512), jpeg_plan(0, True),
                tree_text_plan(2), tree_text_plan(0), tree_words_plan(2),
                tree_text_plan(3 | PRIMER_FAST), image_plan2(512), tree_tick_plan(48),
                jpeg_plan2(0, True), jpeg_plan3(0, True),
                jpeg_plan4(0, True), image_plan3(512), tree_text_plan2(),
                tree_tick_plan2(48), image_plan4(512), jpeg_plan5(0, True)]
PRESET_BLOBS = [plan_bytes(plan) for plan in PRESET_PLANS]
