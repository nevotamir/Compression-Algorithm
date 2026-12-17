"""
Author: Nevo Tamir & other contributers in the future
Date:   08/12/2026

Description:
    decode(encoded: bytes) -> bytes

    Reads the plan from the header, rebuilds the codec and transforms through
    the factory, and undoes them.
"""

# ---- Imports ---- #

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from factory import unpack  # noqa: E402
from mat_template import HEADER_LEN, restore  # noqa: E402
from presets import PRESET_BLOBS  # noqa: E402


# ---- Constants ---- #


# ---- Classes ---- #


# ---- Functions ---- #

def decode(encoded):
    """Inverse of ``encode.encode``."""
    encoded = bytes(encoded)
    if not encoded:
        return b""
    plan, length, payload, diffs = unpack(encoded, PRESET_BLOBS)
    if diffs is None:
        return plan.undo(payload, length)
    return restore(diffs, plan.undo(payload, length - HEADER_LEN))
