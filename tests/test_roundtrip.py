"""
Author: Nevo Tamir & other contributers in the future
Date:   08/12/2026

Description:
    Round-trip tests: decode(encode(x)) == x for edge cases, synthetic data
    of every kind the analyzer detects, each transform and codec on its own,
    and the course samples in data/ when they are present.
    Run with:  uv run python -m unittest discover -s tests -v
"""

# ---- Imports ---- #

import os
import random
import subprocess
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

from analysis import PROBE_TABLE_BITS, _probe_version, analyze, choose_plan  # noqa: E402
from cm_codec import AVG, BYTE, GRAD, ORDER, POS, WORD, ContextMixCodec  # noqa: E402
from decode import decode  # noqa: E402
from encode import encode  # noqa: E402
from factory import Plan, pack, unpack  # noqa: E402
from transforms import DeltaTransform, LaneSplitTransform  # noqa: E402


# ---- Constants ---- #

DATA_DIR = os.path.join(ROOT, "data")
SAMPLES = ["Samp%d.bin" % i for i in range(1, 5)]


# ---- Classes ---- #

class EdgeCases(unittest.TestCase):
    def check(self, data):
        enc = encode(data)
        self.assertEqual(decode(enc), data)
        return enc

    def test_empty(self):
        self.assertEqual(self.check(b""), b"")

    def test_tiny(self):
        for data in (b"\x00", b"\xff", b"a", b"ab", bytes(range(256))):
            self.check(data)

    def test_constant(self):
        enc = self.check(b"\x00" * 5000)
        self.assertLess(len(enc), 50)

    def test_random_is_not_expanded_much(self):
        rng = random.Random(1)
        data = bytes(rng.getrandbits(8) for _ in range(3000))
        enc = self.check(data)
        self.assertLessEqual(len(enc), len(data) + 8)

    def test_random_lengths(self):
        rng = random.Random(2)
        for n in (1, 2, 3, 7, 100, 1000):
            data = bytes(rng.choice(b"abcab\x00\x01") for _ in range(n))
            self.check(data)


class SyntheticKinds(unittest.TestCase):
    def roundtrip(self, data, kind):
        self.assertEqual(analyze(data).kind, kind)
        self.assertEqual(decode(encode(data)), data)

    def test_text(self):
        words = ["the", "compression", "of", "data", "entropy", "and", "Huffman"]
        rng = random.Random(3)
        text = " ".join(rng.choice(words) for _ in range(800)).encode()
        self.roundtrip(text, "text")

    def test_words16(self):
        rng = random.Random(4)
        data = b"".join((48 * rng.randrange(5) + rng.randrange(-3, 4)).to_bytes(2, "big", signed=True)
                        for _ in range(3000))
        self.roundtrip(data, "words")

    def test_image(self):
        rng = random.Random(5)
        w = 128
        img = bytearray()
        for y in range(40):
            for x in range(w):
                img.append((x * 2 + y * 3 + rng.randrange(-4, 5)) & 0xFF)
        self.roundtrip(bytes(img), "image8")


class Components(unittest.TestCase):
    def test_transforms_invert(self):
        rng = random.Random(6)
        data = bytes(rng.getrandbits(8) for _ in range(1001))
        for t in (DeltaTransform(1), DeltaTransform(7, 10), DeltaTransform(5000),
                  LaneSplitTransform(2), LaneSplitTransform(4, 3), LaneSplitTransform(3, 2000)):
            out = t.forward(data)
            self.assertEqual(len(out), len(data))
            self.assertEqual(t.inverse(out), data, repr(t))

    def test_every_atom_and_header(self):
        rng = random.Random(7)
        data = bytes(rng.choice(b"\x00\x10\x11abc") for _ in range(2500))
        ctxs = [[], [(ORDER, 2)], [(ORDER, 9)], [(BYTE, 3)], [(POS, 4), (BYTE, 1)],
                [(WORD, 0)], [(GRAD, 50)], [(AVG, 50)]]
        plan = Plan(ContextMixCodec(ctxs, table_bits=16, limit=10, lr=3),
                    [DeltaTransform(2, 5), LaneSplitTransform(2, 1)])
        packed = pack(plan, len(data), plan.apply(data))
        plan2, n, payload = unpack(packed)
        self.assertEqual(n, len(data))
        self.assertEqual(plan2.codec.contexts, plan.codec.contexts)
        self.assertEqual(plan2.undo(payload, n), data)

    def test_fresh_process_decode(self):
        """The decoder must work from the bytes alone, in a new process."""
        data = b"fresh process " * 200
        enc = encode(data)
        code = ("import sys; sys.path.insert(0, %r); from decode import decode; "
                "sys.stdout.buffer.write(decode(sys.stdin.buffer.read()))"
                % os.path.join(ROOT, "src"))
        out = subprocess.run([sys.executable, "-c", code], input=enc,
                             stdout=subprocess.PIPE, check=True).stdout
        self.assertEqual(out, data)


class PlanChoice(unittest.TestCase):
    def test_probe_version_keeps_chosen_plan_intact(self):
        """Probes run with small tables, but the plan that is returned (and
        stored in the header) keeps the full-size tables."""
        data = bytes(range(256)) * 40
        plan = choose_plan(data)
        full_bits = getattr(plan.codec, "table_bits", None)
        probe = _probe_version(plan)
        self.assertIsNot(probe.codec, plan.codec)
        self.assertEqual(probe.codec.table_bits, PROBE_TABLE_BITS)
        self.assertEqual(plan.codec.table_bits, full_bits)
        self.assertGreater(full_bits, PROBE_TABLE_BITS)


class Samples(unittest.TestCase):
    def test_samples(self):
        found = [s for s in SAMPLES if os.path.exists(os.path.join(DATA_DIR, s))]
        if not found:
            self.skipTest("no samples in data/")
        for name in found:
            with open(os.path.join(DATA_DIR, name), "rb") as f:
                data = f.read()
            enc = encode(data)
            self.assertEqual(decode(enc), data, name)
            self.assertLess(len(enc), len(data), name)


# ---- Functions ---- #

if __name__ == "__main__":
    unittest.main()
