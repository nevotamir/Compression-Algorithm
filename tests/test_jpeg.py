"""
Author: Nevo Tamir & other contributers in the future
Date:   17/12/2026

Description:
    Tests for JPEG recompression (jpeg_format, jpeg_model, jpeg_codec) and
    the TIFF tile-offset transform. Synthetic baseline JPEGs are built here
    with jpeg_format.huffman_encode, so no image library is needed. Every test
    checks the exact round trip, including truncated and damaged scans,
    which must fall back safely.
    Run with:  uv run python -m unittest tests.test_jpeg -v
"""

# ---- Imports ---- #

import os
import random
import struct
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

from decode import decode  # noqa: E402
from encode import encode  # noqa: E402
from factory import Plan, pack, unpack  # noqa: E402
from jpeg_codec import JpegCodec, _find_cuts  # noqa: E402
from jpeg_format import ZIGZAG, huffman_encode, parse_streams, stuff  # noqa: E402
from tiff_transform import TiffOffsetsTransform  # noqa: E402


# ---- Constants ---- #

DC_SYMBOLS = list(range(12))
AC_SYMBOLS = [0x00, 0xF0] + [(r << 4) | s for r in range(16) for s in range(1, 11)]
SAMPLE3 = os.path.join(ROOT, "data", "Samp3.bin")


# ---- Classes ---- #

class JpegRoundTrip(unittest.TestCase):
    def codec_roundtrip(self, data):
        plan = Plan(JpegCodec())
        packed = pack(plan, len(data), plan.apply(data))
        plan2, n, payload, _ = unpack(packed)
        self.assertEqual(plan2.undo(payload, n), data)
        return packed

    def test_synthetic_color(self):
        data = b"prefix bytes" + make_jpeg(48, 40, color=True, seed=1) + b"suffix"
        self.assertEqual(len(_find_cuts(data)), 1)
        self.codec_roundtrip(data)

    def test_synthetic_gray_and_two_images(self):
        data = make_jpeg(24, 16, color=False, seed=2) + make_jpeg(32, 32, color=True, seed=3)
        self.assertEqual(len(_find_cuts(data)), 2)
        self.codec_roundtrip(data)

    def test_truncated_everywhere(self):
        full = b"head" + make_jpeg(32, 32, color=True, seed=4)
        start = parse_streams(full)[0].start
        for cut in range(start - 3, len(full), 7):
            self.codec_roundtrip(full[:cut])

    def test_damaged_scan_falls_back(self):
        full = make_jpeg(32, 32, color=True, seed=5)
        start = parse_streams(full)[0].start
        rng = random.Random(6)
        for _ in range(30):
            data = bytearray(full)
            data[rng.randrange(start, len(data) - 2)] = rng.getrandbits(8)
            self.codec_roundtrip(bytes(data))

    def test_not_jpeg(self):
        rng = random.Random(7)
        for data in (b"", b"\xff\xd8", b"\xff\xd8\xff\xda\x00\x02",
                     bytes(rng.getrandbits(8) for _ in range(3000)),
                     b"\xff\xd8\xff\xdb" + bytes(rng.getrandbits(8) for _ in range(500))):
            self.codec_roundtrip(data)

    def test_full_pipeline(self):
        data = make_jpeg(64, 48, color=True, seed=8)
        self.assertEqual(decode(encode(data)), data)

    def test_sample3_prefixes(self):
        if not os.path.exists(SAMPLE3):
            self.skipTest("no Samp3.bin in data/")
        with open(SAMPLE3, "rb") as f:
            data = f.read()
        for cut in (12000, 61500, 61600, len(data) - 1):
            self.codec_roundtrip(data[:cut])


class TiffOffsets(unittest.TestCase):
    def test_tiled_tiff(self):
        counts = [100 + 7 * k for k in range(20)]
        offsets = [400]
        for c in counts[:-1]:
            offsets.append(offsets[-1] + c)
        data = bytearray(b"II*\x00" + struct.pack("<I", 8))
        data += struct.pack("<H", 2)
        data += struct.pack("<HHII", 324, 4, 20, 100)
        data += struct.pack("<HHII", 325, 4, 20, 180)
        data += struct.pack("<I", 0)
        data += bytes(100 - len(data))
        data += struct.pack("<20I", *offsets)
        data += struct.pack("<20I", *counts)
        data += bytes(range(256)) * 3
        t = TiffOffsetsTransform(0)
        out = t.forward(bytes(data))
        self.assertEqual(out[104:180], bytes(76))  # offsets 1.. became 0
        self.assertEqual(t.inverse(out), bytes(data))
        for cut in (8, 30, 102, 150, 190, 230, 300):  # truncated tables
            t = TiffOffsetsTransform(0)
            self.assertEqual(t.inverse(t.forward(bytes(data[:cut]))), bytes(data[:cut]))

    def test_not_tiff(self):
        t = TiffOffsetsTransform(3)
        for data in (b"", b"abc", b"xyzII*\x00\xff\xff\xff\xff", bytes(range(200))):
            self.assertEqual(t.inverse(t.forward(data)), data)


# ---- Functions ---- #

def _dht(tc, th, symbols, length):
    counts = [0] * 16
    counts[length - 1] = len(symbols)
    body = bytes([(tc << 4) | th]) + bytes(counts) + bytes(symbols)
    return b"\xff\xc4" + struct.pack(">H", len(body) + 2) + body


def make_jpeg(width, height, color, seed):
    """A valid baseline JPEG with random sparse coefficients."""
    from jpeg_format import ScanInfo, HuffTable
    rng = random.Random(seed)
    dc = HuffTable([0, 0, 0, 12] + [0] * 12, DC_SYMBOLS)
    ac = HuffTable([0] * 7 + [len(AC_SYMBOLS)] + [0] * 8, AC_SYMBOLS)
    q = [rng.randrange(1, 40) for _ in range(64)]
    if color:
        sampling = [(2, 2), (1, 1), (1, 1)]
    else:
        sampling = [(1, 1)]
    hmax = max(h for h, _ in sampling)
    vmax = max(v for _, v in sampling)
    mcu_x = (width + 8 * hmax - 1) // (8 * hmax)
    mcu_y = (height + 8 * vmax - 1) // (8 * vmax)
    comps = [(h, v, q, dc, ac) for h, v in sampling]
    info = ScanInfo(0, 0, comps, mcu_x, mcu_y)
    blocks = []
    for _ in range(mcu_x * mcu_y * len(info.block_layout())):
        blk = [0] * 64
        blk[0] = rng.randrange(-300, 300)
        for k in range(1, 64):
            if rng.random() < 0.6 / k ** 0.5:
                blk[ZIGZAG[k]] = rng.choice((-1, 1)) * rng.randrange(1, 60 // k + 2)
        blocks.append(blk)
    coded, nbits = huffman_encode(blocks, info)
    pad = (-nbits) & 7
    value = (int.from_bytes(coded, "big") >> (len(coded) * 8 - nbits) << pad) | ((1 << pad) - 1)
    scan = stuff(value.to_bytes((nbits + pad) >> 3, "big"))

    out = bytearray(b"\xff\xd8")
    out += b"\xff\xdb" + struct.pack(">H", 67) + b"\x00" + bytes(q[ZIGZAG[k]] for k in range(64))
    sof = struct.pack(">BHHB", 8, height, width, len(sampling))
    for i, (h, v) in enumerate(sampling):
        sof += bytes([i + 1, (h << 4) | v, 0])
    out += b"\xff\xc0" + struct.pack(">H", len(sof) + 2) + sof
    out += _dht(0, 0, DC_SYMBOLS, 4) + _dht(1, 0, AC_SYMBOLS, 8)
    sos = bytes([len(sampling)]) + b"".join(bytes([i + 1, 0x00]) for i in range(len(sampling)))
    sos += b"\x00\x3f\x00"
    out += b"\xff\xda" + struct.pack(">H", len(sos) + 2) + sos
    out += scan + b"\xff\xd9"
    return bytes(out)


if __name__ == "__main__":
    unittest.main()
