"""
Author: Nevo Tamir & other contributers in the future
Date:   17/12/2026

Description:
    Timing tests: profile encode and decode of each course sample in data/,
    print where the time goes per stage (analyzer, plan probes, transforms,
    codec, container), and fail if encode + decode of a sample takes more than
    the course's 5 s limit. Samples that are missing from data/ are skipped.

    Run with the other tests:
        uv run python -m unittest discover -s tests
    Or alone, for the full report (extra flags after the file name):
        uv run python tests/test_timings.py [--fine] [--repeat N] [--cprofile] [files...]
      --fine      also time building the specialised CM kernel
      --repeat N  plain times are the best of N runs (default 1)
      --cprofile  also print the 15 most expensive functions per file
"""

# ---- Imports ---- #

import cProfile
import os
import pstats
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from timing_profiler import ROOT, TIME_LIMIT, encode_mod, decode_mod, profile_file  # noqa: E402


# ---- Constants ---- #

DATA_DIR = os.path.join(ROOT, "data")
SAMPLES = [os.path.join(DATA_DIR, "Samp%d.bin" % i) for i in range(1, 5)]


# ---- Classes ---- #

class SampleTimings(unittest.TestCase):
    """One test per sample, so a slow file is named in the failure."""

    def check(self, path):
        if not os.path.exists(path):
            self.skipTest("%s not in data/" % os.path.basename(path))
        with open(path, "rb") as f:
            data = f.read()
        profile = profile_file(data, os.path.basename(path))
        sys.stderr.write("\n" + profile.report() + "\n")
        self.assertTrue(profile.ok, "round trip failed")
        self.assertLess(profile.total_seconds, TIME_LIMIT,
                        "encode+decode took %.2fs, limit %.0fs"
                        % (profile.total_seconds, TIME_LIMIT))

    def test_samp1(self):
        self.check(SAMPLES[0])

    def test_samp2(self):
        self.check(SAMPLES[1])

    def test_samp3(self):
        self.check(SAMPLES[2])

    def test_samp4(self):
        self.check(SAMPLES[3])


class ProfilerSelfTest(unittest.TestCase):
    """The profiler must not change results and must undo its patches."""

    def test_restores_patches(self):
        before = (encode_mod.encode, decode_mod.decode, encode_mod.choose_plan)
        data = b"hello profiler " * 50
        profile = profile_file(data, "small", fine=True)
        self.assertTrue(profile.ok)
        self.assertEqual(before, (encode_mod.encode, decode_mod.decode, encode_mod.choose_plan))
        names = [row[1] for row in profile.encode_tree.rows()]
        self.assertIn("choose_plan", names)
        # Text goes through the tree codec (tree_cm.py).
        self.assertIn("build_tree_kernel", names)
        self.assertIn("TreeContextMixCodec.decode", [row[1] for row in profile.decode_tree.rows()])


# ---- Functions ---- #

def main(argv):
    """Print the full timing report for the samples (or the given files)."""
    fine = "--fine" in argv
    use_cprofile = "--cprofile" in argv
    repeat = 1
    files = []
    i = 0
    while i < len(argv):
        a = argv[i]
        if a == "--repeat":
            repeat = int(argv[i + 1])
            i += 1
        elif not a.startswith("--"):
            files.append(a)
        i += 1
    files = files or [p for p in SAMPLES if os.path.exists(p)]
    if not files:
        print("no sample files found in %s" % DATA_DIR)
        return 1
    worst = 0.0
    failed = False
    for path in files:
        with open(path, "rb") as f:
            data = f.read()
        profile = profile_file(data, os.path.basename(path), repeat=repeat, fine=fine)
        print(profile.report())
        if use_cprofile:
            profiler = cProfile.Profile()
            profiler.enable()
            decode_mod.decode(encode_mod.encode(data))
            profiler.disable()
            pstats.Stats(profiler, stream=sys.stdout).sort_stats("tottime").print_stats(15)
        print("")
        worst = max(worst, profile.total_seconds)
        failed = failed or not profile.ok or profile.total_seconds >= TIME_LIMIT
    print("slowest file: %.2fs of %.0fs limit (%s)"
          % (worst, TIME_LIMIT, "FAIL" if failed else "OK"))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
