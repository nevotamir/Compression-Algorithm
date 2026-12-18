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

from count_table_model import code_counts, new_coder  # noqa: E402
from decode import decode  # noqa: E402
from encode import encode  # noqa: E402
from factory import Plan, pack, unpack  # noqa: E402
from jpeg_codec import (JpegCodec, JpegCodec2, JpegCodec3, JpegCodec3Counts,  # noqa: E402
                        _find_cuts)
from jpeg_format import ZIGZAG, huffman_encode, parse_streams, stuff  # noqa: E402
from rangecoder import BinaryDecoder, BinaryEncoder  # noqa: E402
from tiff_transform import TiffOffsetsTransform  # noqa: E402


# ---- Constants ---- #

DC_SYMBOLS = list(range(12))
AC_SYMBOLS = [0x00, 0xF0] + [(run << 4) | size for run in range(16) for size in range(1, 11)]
SAMPLE3 = os.path.join(ROOT, "data", "Samp3.bin")


# ---- Classes ---- #

class JpegRoundTrip(unittest.TestCase):
    def codec_roundtrip(self, data, codec_classes=(JpegCodec, JpegCodec2, JpegCodec3,
                                                   JpegCodec3Counts)):
        for codec_class in codec_classes:
            plan = Plan(codec_class())
            packed = pack(plan, len(data), plan.apply(data))
            decoded_plan, length, payload, _ = unpack(packed)
            self.assertEqual(decoded_plan.undo(payload, length), data)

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
        # cuts inside the byte-count table, the JPEG headers and the scans
        for cut in (1000, 3001, 12000, 61500, 61600, len(data) - 1):
            self.codec_roundtrip(data[:cut], (JpegCodec3Counts,))

    def test_tiff_with_count_table(self):
        jpeg = make_jpeg(32, 32, color=True, seed=9)
        counts = [len(jpeg)] * 3 + [1664] * 5
        header = bytearray(b"II*\x00" + struct.pack("<I", 8))
        header += struct.pack("<H", 4)
        header += struct.pack("<HHII", 256, 3, 1, 64)
        header += struct.pack("<HHII", 322, 3, 1, 16)
        header += struct.pack("<HHII", 324, 4, 8, 100)
        header += struct.pack("<HHII", 325, 4, 8, 132)
        header += struct.pack("<I", 0)
        header += bytes(100 - len(header))
        header += struct.pack("<8I", *[200 + k for k in range(8)])
        header += struct.pack("<8I", *counts)
        data = bytes(header) + jpeg
        for cut in (len(data), 140, 150):
            self.codec_roundtrip(data[:cut], (JpegCodec3Counts,))


class CountTable(unittest.TestCase):
    def roundtrip(self, values, width):
        encoder = BinaryEncoder()
        code_counts(new_coder(encoder=encoder), list(values), width)
        payload = encoder.finish()
        decoded = [0] * len(values)
        code_counts(new_coder(decoder=BinaryDecoder(payload, 0)), decoded, width)
        self.assertEqual(decoded, values)
        return len(payload)

    def test_values(self):
        rng = random.Random(10)
        self.roundtrip([], 3)
        self.roundtrip([0, 0, 1, 0xFFFFFFFF, 1 << 31, 5, 5, 5], 1)
        self.roundtrip([rng.getrandbits(rng.randrange(33)) for _ in range(500)], 7)
        grid = [50000 + rng.randrange(-2000, 2000) if column < 20 - row else 1664
                for row in range(20) for column in range(20)]
        self.assertLess(self.roundtrip(grid, 20), 2 * len(grid))


class TiffOffsets(unittest.TestCase):
    def test_tiled_tiff(self):
        counts = [100 + 7 * k for k in range(20)]
        offsets = [400]
        for count in counts[:-1]:
            offsets.append(offsets[-1] + count)
        data = bytearray(b"II*\x00" + struct.pack("<I", 8))
        data += struct.pack("<H", 2)
        data += struct.pack("<HHII", 324, 4, 20, 100)
        data += struct.pack("<HHII", 325, 4, 20, 180)
        data += struct.pack("<I", 0)
        data += bytes(100 - len(data))
        data += struct.pack("<20I", *offsets)
        data += struct.pack("<20I", *counts)
        data += bytes(range(256)) * 3
        transform = TiffOffsetsTransform(0)
        out = transform.forward(bytes(data))
        self.assertEqual(out[104:180], bytes(76))  # offsets 1.. became 0
        self.assertEqual(transform.inverse(out), bytes(data))
        for cut in (8, 30, 102, 150, 190, 230, 300):  # truncated tables
            truncated = bytes(data[:cut])
            self.assertEqual(transform.inverse(transform.forward(truncated)), truncated)

    def test_not_tiff(self):
        transform = TiffOffsetsTransform(3)
        for data in (b"", b"abc", b"xyzII*\x00\xff\xff\xff\xff", bytes(range(200))):
            self.assertEqual(transform.inverse(transform.forward(data)), data)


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
    quantization = [rng.randrange(1, 40) for _ in range(64)]
    if color:
        sampling = [(2, 2), (1, 1), (1, 1)]
    else:
        sampling = [(1, 1)]
    max_horizontal = max(h for h, _ in sampling)
    max_vertical = max(v for _, v in sampling)
    mcus_per_row = (width + 8 * max_horizontal - 1) // (8 * max_horizontal)
    mcu_rows = (height + 8 * max_vertical - 1) // (8 * max_vertical)
    components = [(h, v, quantization, dc, ac) for h, v in sampling]
    info = ScanInfo(0, 0, components, mcus_per_row, mcu_rows)
    blocks = []
    for _ in range(mcus_per_row * mcu_rows * len(info.block_layout())):
        block = [0] * 64
        block[0] = rng.randrange(-300, 300)
        for k in range(1, 64):
            if rng.random() < 0.6 / k ** 0.5:
                block[ZIGZAG[k]] = rng.choice((-1, 1)) * rng.randrange(1, 60 // k + 2)
        blocks.append(block)
    coded, nbits = huffman_encode(blocks, info)
    pad = (-nbits) & 7
    value = (int.from_bytes(coded, "big") >> (len(coded) * 8 - nbits) << pad) | ((1 << pad) - 1)
    scan = stuff(value.to_bytes((nbits + pad) >> 3, "big"))

    out = bytearray(b"\xff\xd8")
    zigzag_quantization = bytes(quantization[ZIGZAG[k]] for k in range(64))
    out += b"\xff\xdb" + struct.pack(">H", 67) + b"\x00" + zigzag_quantization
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
