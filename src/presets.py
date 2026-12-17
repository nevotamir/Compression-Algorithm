"""
Author: Nevo Tamir & other contributers in the future
Date:   17/12/2026

Description:
    The plans the analyzer uses for each kind of data, and the list of
    *preset* plans.

    A plan's parameters (codec id, table size, context list, ...) take about
    30 bytes in the header. Plans in PRESET_PLANS are instead written as one
    byte, their number in the list (see factory.pack). The encoder and the
    decoder ship together, so the list may change between versions, but both
    sides must always use the same list.

    Context choices (each context costs ~0.2 s per direction on 64 KB). The
    sets below were picked by a greedy search on the course samples: try
    every candidate context, keep the one that gives the smallest output,
    repeat.
      text   orders 1, 2, 4 (previous bytes), the current word, and a match
             model that predicts the byte that followed the last occurrence
             of the previous 5 bytes (long repeats such as wiki markup).
             The mixer keeps a weight set per match length, and counters
             learn fast (rate 1/(0.6 n + 1.1)): in text a context that has
             been seen once or twice usually repeats.
      words  16-bit records: the position in the record alone (an order-0
             model per byte lane) and with the byte before; an APM refines
             the result. The sample is close to independent values around a
             slowly moving level, so more history only dilutes the counts.
      image  the pair (left, upper) quantized to 64 levels each, the two
             previous bytes, the gradient predictor W+N-NW (64 levels), and
             the linear extrapolations 2W-WW and 2N-NN (32 levels each); an
             APM with the previous pixel as context refines the result.
"""

# ---- Imports ---- #

from cm_codec import (BYTE, EXTRAP, GRADQ, MATCH, ORDER, POS, QBYTE, SEL_MATCH,
                      WORD, ContextMixCodec)
from factory import Plan, plan_bytes
from jpeg_codec import JpegCodec
from tiff_transform import TiffOffsetsTransform


# ---- Constants ---- #

APM_ORDER0 = 7       # APM with learning rate 1/128, partial byte as context
APM_ORDER1 = 6 + 16  # learning rate 1/64, plus the previous byte as context


# ---- Classes ---- #


# ---- Functions ---- #

def text_plan():
    return Plan(ContextMixCodec([[(ORDER, 1)], [(ORDER, 2)], [(ORDER, 4)],
                                 [(WORD, 0)], [(MATCH, 5)]], limit=20, lr=6,
                                sel=(SEL_MATCH, 5), rate=(6, 11)), name="text")


def words_plan(w):
    return Plan(ContextMixCodec([[(POS, w), (BYTE, 1)], [(POS, w)]], apm=APM_ORDER0),
                name="words")


def image_plan(w):
    return Plan(ContextMixCodec([[(QBYTE, 8 + 2), (QBYTE, w * 8 + 2)], [(ORDER, 2)],
                                 [(GRADQ, w * 8 + 2)], [(EXTRAP, 8 + 3), (EXTRAP, w * 8 + 3)]],
                                limit=63, apm=APM_ORDER1, rate=(10, 20)),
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
