"""
Author: Bar Dalal, Shahar Tamir, Nevo Tamir
Date:   17/12/2026

Description:
    The plans the analyzer uses for each kind of data, and the list of
    *preset* plans.

    A plan's parameters (codec id, table size, context list, ...) take about
    30 bytes in the header. Plans in PRESET_PLANS are instead written as one
    byte, their number in the list (see factory.pack). The list is part of
    the format: encoder and decoder must use the same list.

    Plans (analysis.candidate_plans):
      text   tree_text_plan (one Huffman tree, the primer only if the start
             is English).
      words  tree_words_plan / tree_tick_plan: 16-bit records with the
             position in the record, the previous record and the local
             level; tree_tick_plan adds the clock-grid drift (TICK atom).
      image  image_plan: the coarse (left, above) pair, the previous two
             pixels, the gradient predictor W+N-NW (64 levels), the linear
             extrapolations 2W-WW and 2N-NN (32 levels each) and the one
             along the diagonal, 2NW-NWNW, plus an order-1 APM; found by a
             greedy search on Samp4.
      jpeg   jpeg_plan: JPEG scans coded as DCT coefficients, TIFF
             byte-count table coded as numbers, optimized Huffman tables
             regenerated from the coefficients instead of stored.
"""

# ---- Imports ---- #

from cm_codec import (BYTE, EXTRAP, GRADQ, MATCH, MEAN, ORDER, POS, QBYTE, TICK, WORD,
                      ContextMixCodec)
from factory import Plan, plan_bytes
from jpeg_codec import JpegCodec
from tiff_transform import TiffOffsetsTransform
from tree_cm import INDIRECT, PRIMER_FAST, TreeContextMixCodec


# ---- Constants ---- #

APM_ORDER1_FAST = 6 + 16  # APM with learning rate 1/64, partial and previous byte as context


# ---- Classes ---- #


# ---- Functions ---- #

def tree_text_plan(primer):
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


def tree_words_plan(width):
    # 16-bit records through the Huffman-tree codec: the position in the
    # record with the previous byte, with the previous record and with the
    # local level (mean of the last 32 values), a second mixer weight set
    # chosen by the previous byte and fast-adapting counters (limit 15).
    return Plan(TreeContextMixCodec([[(POS, width), (BYTE, 1)], [(POS, width), (ORDER, width)],
                                     [(POS, width), (MEAN, width + (32 << 8))]],
                                    counter_limits=15, learning_rate=6, apm_rate=7,
                                    previous_byte_mixer=1),
                name="words-tree")


def tree_tick_plan(period):
    # Big-endian 16-bit values that sit near multiples of `period` (event
    # times on a clock grid): tree_words_plan(2) plus a context made of the
    # recent drift of the values around the grid (TICK atom) and the
    # previous byte, with counters that keep averaging for longer (limit 60
    # instead of 15): the statistics of such data barely change along the
    # file. (A fifth context, the drift without the previous byte, saves 20
    # more bytes on Samp2 but costs 0.5 s, and files that only start like
    # this then come close to the time limit.)
    return Plan(TreeContextMixCodec([[(POS, 2), (BYTE, 1)], [(POS, 2), (ORDER, 2)],
                                     [(POS, 2), (MEAN, 2 + (32 << 8))],
                                     [(POS, 2), (TICK, period | (32 << 6) | (1 << 12)),
                                      (BYTE, 1)]],
                                    counter_limits=60, learning_rate=6, apm_rate=7,
                                    previous_byte_mixer=1),
                name="words-tick")


def image_plan(width):
    # 8-bit image, 5 contexts: the coarse (left, above) pair, the previous
    # two pixels, the coarse gradient predictor W+N-NW, the coarse linear
    # extrapolations from the left and from above (2W-WW, 2N-NN) and the one
    # along the diagonal (2NW-NWNW); slow-settling counters (limit 63,
    # rate 1/(n + 2)) and an order-1 APM.
    return Plan(ContextMixCodec([[(QBYTE, 8 + 2), (QBYTE, width * 8 + 2)], [(ORDER, 2)],
                                 [(GRADQ, width * 8 + 2)],
                                 [(EXTRAP, 8 + 3), (EXTRAP, width * 8 + 3)],
                                 [(EXTRAP, (width + 1) * 8 + 3)]],
                                counter_limit=63, apm=APM_ORDER1_FAST, counter_rate=(10, 20)),
                name="image")


def jpeg_plan(start, tiff):
    # JPEG recompression: scans are modelled as DCT coefficients, the
    # remaining bytes (TIFF tables, JPEG headers) by a small byte model.
    # The TIFF tile offset table becomes zeros with TiffOffsetsTransform.
    rest = ContextMixCodec([[(ORDER, 2)], [(BYTE, 4)], [(POS, 4), (BYTE, 4)], [(MATCH, 4)]])
    transforms = [TiffOffsetsTransform(start)] if tiff else []
    return Plan(JpegCodec(rest), transforms, name="jpeg")


# The plans analysis.candidate_plans gives the course samples and other
# common inputs.
PRESET_PLANS = [tree_text_plan(0), tree_text_plan(3 | PRIMER_FAST), tree_words_plan(2),
                tree_tick_plan(48), image_plan(512), jpeg_plan(0, True)]
PRESET_BLOBS = [plan_bytes(plan) for plan in PRESET_PLANS]
