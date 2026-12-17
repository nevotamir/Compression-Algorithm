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

from cm_codec import (BYTE, GRAD, MATCH, MEAN, ORDER, POS, QBYTE, WORD,
                      ContextMixCodec)
from factory import Plan, plan_bytes
from jpeg_codec import JpegCodec
from tiff_transform import TiffOffsetsTransform


# ---- Constants ---- #

APM_ORDER0 = 7       # APM with learning rate 1/128, partial byte as context
APM_ORDER1 = 7 + 16  # same, plus the previous byte as context


# ---- Classes ---- #


# ---- Functions ---- #

def text_plan():
    return Plan(ContextMixCodec([[(ORDER, 1)], [(ORDER, 2)], [(ORDER, 4)],
                                 [(WORD, 0)], [(MATCH, 5)]], lr=9), name="text")


def words_plan(w):
    return Plan(ContextMixCodec([[(POS, w), (BYTE, 1)], [(POS, w), (ORDER, w)],
                                 [(POS, w), (MEAN, w + (32 << 8))]], apm=APM_ORDER0),
                name="words")


def image_plan(w):
    return Plan(ContextMixCodec([[(BYTE, 1)], [(BYTE, w)], [(GRAD, w)],
                                 [(QBYTE, 8 + 2), (QBYTE, w * 8 + 2)]], apm=APM_ORDER1),
                name="image")


def jpeg_plan(h, tiff):
    # JPEG recompression: scans are modelled as DCT coefficients, the
    # remaining bytes (TIFF tables, JPEG headers) by a small byte model.
    # The TIFF tile offset table becomes zeros with TiffOffsetsTransform.
    rest = ContextMixCodec([[(ORDER, 2)], [(BYTE, 4)], [(POS, 4), (BYTE, 4)], [(MATCH, 4)]])
    transforms = [TiffOffsetsTransform(h)] if tiff else []
    return Plan(JpegCodec(rest), transforms, name="jpeg")


PRESET_PLANS = [text_plan(), words_plan(2), image_plan(512), jpeg_plan(0, True)]
PRESET_BLOBS = [plan_bytes(p) for p in PRESET_PLANS]
