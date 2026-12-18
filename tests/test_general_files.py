"""
Author: Nevo Tamir & other contributers in the future
Date:   17/12/2026

Description:
    Round-trip tests on general files, not just the course samples: the
    generated corpus of scripts/make_corpus.py at a small scale (about 1 KB
    per "64 KB" file, so it stays fast), including the edge cases (empty,
    1 byte, .mat header with a foreign body, broken TIFF and JPEG headers).
    Each file must decode back to itself and never grow by more than a few
    bytes. The full-size benchmark is scripts/benchmark.py.

    Run with the other tests:
        uv run python -m unittest discover -s tests
"""

# ---- Imports ---- #

import os
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.join(ROOT, "scripts"))

from decode import decode  # noqa: E402
from encode import encode  # noqa: E402
from make_corpus import generated_files  # noqa: E402


# ---- Constants ---- #

SCALE = 1.0 / 64           # 64 KB files become 1 KB, 1 MB files 16 KB
GROW_SLACK = 16            # bytes of overhead allowed on incompressible input


# ---- Classes ---- #

class GeneralFilesTest(unittest.TestCase):

    def test_generated_round_trip(self):
        for name, data in sorted(generated_files(SCALE).items()):
            with self.subTest(file=name, size=len(data)):
                encoded = encode(data)
                self.assertEqual(decode(encoded), data)
                self.assertLessEqual(len(encoded), len(data) + GROW_SLACK)


# ---- Functions ---- #

if __name__ == "__main__":
    unittest.main()
