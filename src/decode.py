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


# ---- Constants ---- #


# ---- Classes ---- #


# ---- Functions ---- #

def decode(encoded):
    encoded = bytes(encoded)
    if not encoded:
        return b""
    plan, n, payload = unpack(encoded)
    return plan.undo(payload, n)
