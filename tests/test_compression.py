"""
Author: Nevo Tamir & other contributers in the future
Date:   17/12/2026

Description:
    Compression-savings tests: compress each course sample in data/, check
    the round trip, and log the original size, compressed size, bytes saved
    and percent saved per file, plus a total over all samples. A test fails
    if a sample does not round-trip or its encoded output is larger than the
    original. Samples that are missing from data/ are skipped.

    Run with the other tests:
        uv run python -m unittest discover -s tests
    Or alone, for just the savings table:
        uv run python tests/test_compression.py [files...]
"""

# ---- Imports ---- #

import os
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

from decode import decode  # noqa: E402
from encode import encode  # noqa: E402


# ---- Constants ---- #

DATA_DIR = os.path.join(ROOT, "data")
SAMPLES = [os.path.join(DATA_DIR, "Samp%d.bin" % i) for i in range(1, 5)]
ROW_FORMAT = "%-12s %10s %12s %12s %9s"
HEADER = ROW_FORMAT % ("file", "original", "compressed", "saved (B)", "saved %")


# ---- Classes ---- #

class Savings(object):
    """Original and compressed size of one file, and what was saved."""

    def __init__(self, name: str, original: int, compressed: int, ok: bool = True):
        self.name = name
        self.original = original
        self.compressed = compressed
        self.ok = ok

    @property
    def saved(self) -> int:
        """Bytes saved (negative if the output grew)."""
        return self.original - self.compressed

    @property
    def percent(self) -> float:
        """Bytes saved as a percentage of the original size."""
        return 100.0 * self.saved / self.original if self.original else 0.0

    def row(self) -> str:
        """One formatted table row."""
        return ROW_FORMAT % (self.name, "{:,}".format(self.original),
                             "{:,}".format(self.compressed), "{:,}".format(self.saved),
                             "%.2f%%" % self.percent)


class SampleSavings(unittest.TestCase):
    """One test per sample, plus a total; the table is printed at the end."""

    results = {}

    @classmethod
    def tearDownClass(cls):
        if cls.results:
            sys.stderr.write("\n" + format_table([cls.results[k] for k in sorted(cls.results)])
                             + "\n")

    def measure(self, path: str) -> Savings:
        """Compress one sample (cached across tests), check its round trip."""
        name = os.path.basename(path)
        if name not in self.results:
            if not os.path.exists(path):
                self.skipTest("%s not in data/" % name)
            self.results[name] = measure_file(path)
        return self.results[name]

    def check(self, path: str):
        savings = self.measure(path)
        sys.stderr.write("\n" + savings.row() + "\n")
        self.assertTrue(savings.ok, "round trip failed")
        self.assertLessEqual(savings.compressed, savings.original, "compressed output is larger")

    def test_samp1(self):
        self.check(SAMPLES[0])

    def test_samp2(self):
        self.check(SAMPLES[1])

    def test_samp3(self):
        self.check(SAMPLES[2])

    def test_samp4(self):
        self.check(SAMPLES[3])

    def test_total(self):
        present = [path for path in SAMPLES if os.path.exists(path)]
        if not present:
            self.skipTest("no samples in data/")
        total = total_savings([self.measure(path) for path in present])
        sys.stderr.write("\n" + total.row() + "\n")
        self.assertTrue(total.ok)
        self.assertGreater(total.saved, 0, "no space saved over all samples")


class SavingsMath(unittest.TestCase):
    """The bookkeeping itself, without the codec."""

    def test_numbers(self):
        savings = Savings("x", 1000, 250)
        self.assertEqual(savings.saved, 750)
        self.assertAlmostEqual(savings.percent, 75.0)
        self.assertIn("75.00%", savings.row())

    def test_growth_and_empty(self):
        self.assertEqual(Savings("x", 10, 12).saved, -2)
        self.assertEqual(Savings("x", 0, 1).percent, 0.0)

    def test_total(self):
        total = total_savings([Savings("a", 100, 50), Savings("b", 300, 150, ok=False)])
        self.assertEqual((total.original, total.compressed, total.saved), (400, 200, 200))
        self.assertAlmostEqual(total.percent, 50.0)
        self.assertFalse(total.ok)


# ---- Functions ---- #

def measure_file(path: str) -> Savings:
    """Encode and decode one file and return its sizes."""
    with open(path, "rb") as f:
        data = f.read()
    encoded = encode(data)
    return Savings(os.path.basename(path), len(data), len(encoded), decode(encoded) == data)


def total_savings(rows: list) -> Savings:
    """Sum of several files' sizes, as one row named TOTAL."""
    return Savings("TOTAL", sum(savings.original for savings in rows),
                   sum(savings.compressed for savings in rows), all(savings.ok for savings in rows))


def format_table(rows: list) -> str:
    """Header, one row per file and a total row."""
    lines = [HEADER, "-" * len(HEADER)]
    lines += [savings.row() + ("" if savings.ok else "  ROUND-TRIP FAILED") for savings in rows]
    lines += ["-" * len(HEADER), total_savings(rows).row()]
    return "\n".join(lines)


def main(argv):
    """Print the savings table for the samples (or the given files)."""
    files = argv or [path for path in SAMPLES if os.path.exists(path)]
    if not files:
        print("no sample files found in %s" % DATA_DIR)
        return 1
    rows = [measure_file(path) for path in files]
    print(format_table(rows))
    return 0 if all(savings.ok for savings in rows) else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
