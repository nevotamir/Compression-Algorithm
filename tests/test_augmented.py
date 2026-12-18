"""
Author: Nevo Tamir & other contributers in the future
Date:   17/12/2026

Description:
    Quick round-trip check on the small part of the augmented dataset
    (tests/augment_dataset.py): every item of at most QUICK_MAX_SIZE bytes
    must satisfy decode(encode(x)) == x and not grow by more than the raw
    fallback's header. Skipped when the samples are not in data/.

    The full dataset (up to 1 MiB, with times and sizes) is run by
        uv run python scripts/augment_bench.py
"""

# ---- Imports ---- #

import os
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.join(ROOT, "tests"))

from augment_dataset import build_dataset, load_samples  # noqa: E402
from decode import decode  # noqa: E402
from encode import encode  # noqa: E402


# ---- Constants ---- #

DATA_DIR = os.path.join(ROOT, "data")
QUICK_MAX_SIZE = 4097
GROWTH_ALLOWED = 8


# ---- Classes ---- #

class AugmentedQuick(unittest.TestCase):
    def test_small_items_roundtrip(self):
        samples = load_samples(DATA_DIR)
        if not samples:
            self.skipTest("samples not in data/")
        items = [(name, group, data)
                 for name, group, data in build_dataset(samples, include_large=False)
                 if len(data) <= QUICK_MAX_SIZE]
        self.assertGreater(len(items), 50)
        for name, group, data in items:
            with self.subTest(item=name, group=group):
                encoded = encode(data)
                self.assertEqual(decode(encoded), data)
                self.assertLessEqual(len(encoded), len(data) + GROWTH_ALLOWED)

    def test_dataset_is_deterministic(self):
        samples = load_samples(DATA_DIR)
        if not samples:
            self.skipTest("samples not in data/")
        first = build_dataset(samples, include_large=False)
        second = build_dataset(samples, include_large=False)
        self.assertEqual([(name, data) for name, _, data in first],
                         [(name, data) for name, _, data in second])


# ---- Functions ---- #

if __name__ == "__main__":
    unittest.main()
