"""
Author: Nevo Tamir & other contributers in the future
Date:   08/12/2026

Description:
    encode(data: bytes) -> bytes

    1. Preprocess: ``analysis.choose_plan`` inspects the data and picks a plan
       (transforms + codec with parameters).
    2. Run the plan and write the plan into the header (``factory.pack``) so the
       decoder can rebuild it from the bytes alone.
    3. If the result is not smaller than storing the data, store it raw.
"""

# ---- Imports ---- #

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from analysis import choose_plan, fallback_plan  # noqa: E402
from factory import pack  # noqa: E402
from mat_template import HEADER_LEN, find_diffs  # noqa: E402
from presets import PRESET_BLOBS  # noqa: E402


# ---- Constants ---- #


# ---- Classes ---- #


# ---- Functions ---- #

def encode(data, log=None):
    """Compress ``data``. ``log``, if given, is called with progress lines."""
    data = bytes(data)
    if not data:
        return b""
    # The course's .mat wrapper: store only where its header differs from
    # the built-in template, and compress the body after it on its own.
    diffs = find_diffs(data)
    body = data[HEADER_LEN:] if diffs is not None else data
    plan = choose_plan(body, log=log)
    encoded = pack(plan, len(data), plan.apply(body), diffs, PRESET_BLOBS)
    raw_plan = fallback_plan()
    stored = pack(raw_plan, len(data), raw_plan.apply(data))
    if len(stored) <= len(encoded):
        if log:
            log("stored raw (plan gave %d bytes)" % len(encoded))
        return stored
    if log:
        log("chose %s" % plan.describe())
    return encoded
