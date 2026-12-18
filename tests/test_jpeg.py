"""
Author: Nevo Tamir & other contributers in the future
Date:   17/12/2026

Description:
    Tests for JPEG recompression (jpeg_format, jpeg_model, jpeg_codec) and
    the TIFF tile-offset transform. Synthetic baseline JPEGs are built here
    with jpeg_format.huffman_encode, so no image library is needed. Every test
    checks the exact round trip, including truncated and damaged scans,
    which must fall back safely. Also the parts JpegCodec4 leaves out of the
    file: optimized Huffman tables (regenerated from the coefficients) and
    standard quantization tables (stored as their quality).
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
                        JpegCodec4, _blank_tables, _cut_out, _find_cuts)
from jpeg_format import (ZIGZAG, HuffTable, ScanInfo, huffman_encode,  # noqa: E402
                         optimal_table, pack_quant_tables, parse_streams, regenerated_tables,
                         scaled_quant_table, stuff, unpack_quant_tables)
from rangecoder import BinaryDecoder, BinaryEncoder  # noqa: E402
from tiff_transform import TiffOffsetsTransform  # noqa: E402


# ---- Constants ---- #

DC_SYMBOLS = list(range(12))
AC_SYMBOLS = [0x00, 0xF0] + [(run << 4) | size for run in range(16) for size in range(1, 11)]
SAMPLE3 = os.path.join(ROOT, "data", "Samp3.bin")


# ---- Classes ---- #

class JpegRoundTrip(unittest.TestCase):
    def codec_roundtrip(self, data, codec_classes=(JpegCodec, JpegCodec2, JpegCodec3,
                                                   JpegCodec3Counts, JpegCodec4)):
        """Round trip through each codec class; returns the packed sizes."""
        sizes = []
        for codec_class in codec_classes:
            plan = Plan(codec_class())
            packed = pack(plan, len(data), plan.apply(data))
            decoded_plan, length, payload, _ = unpack(packed)
            self.assertEqual(decoded_plan.undo(payload, length), data)
            sizes.append(len(packed))
        return sizes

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
            self.codec_roundtrip(data[:cut], (JpegCodec3Counts, JpegCodec4))

    def test_sample3_tables_are_regenerated(self):
        # The first tile of the course sample is complete and was written
        # with optimized Huffman tables: all its tables must come out of the
        # coefficients exactly as they are in the file.
        if not os.path.exists(SAMPLE3):
            self.skipTest("no Samp3.bin in data/")
        with open(SAMPLE3, "rb") as f:
            data = f.read()
        cuts = _find_cuts(data)
        rest = _cut_out(data, cuts)
        blanked = _blank_tables(rest, cuts)
        self.assertTrue(cuts[0].regenerated)
        self.assertFalse(cuts[1].regenerated)  # truncated tile
        self.assertEqual(len(blanked), len(rest))
        self.assertGreater(blanked.count(0), rest.count(0) + 100)
        self.assertNotEqual(pack_quant_tables(blanked), blanked)

    def test_optimized_tables_left_out(self):
        for color in (False, True):
            data = b"head" + make_jpeg(40, 32, color=color, seed=11, optimized=True) + b"tail"
            cuts = _find_cuts(data)
            rest = _cut_out(data, cuts)
            self.assertNotEqual(_blank_tables(rest, cuts), rest)
            self.assertTrue(cuts[0].regenerated)
            with_tables, without_tables = self.codec_roundtrip(
                data, (JpegCodec3Counts, JpegCodec4))
            self.assertLess(without_tables, with_tables)
            # a truncated scan no longer has the counts the tables came from
            start = parse_streams(data)[0].start
            for cut in range(start + 5, len(data), 11):
                self.codec_roundtrip(data[:cut], (JpegCodec4,))
        # tables that are not the optimal ones stay as they are
        data = make_jpeg(40, 32, color=True, seed=11)
        cuts = _find_cuts(data)
        rest = _cut_out(data, cuts)
        self.assertEqual(_blank_tables(rest, cuts), rest)
        self.assertFalse(cuts[0].regenerated)

    def test_two_scans_with_optimized_tables(self):
        data = (make_jpeg(24, 16, color=False, seed=12, optimized=True)
                + make_jpeg(32, 32, color=True, seed=13, optimized=True, quality=60)
                + make_jpeg(16, 16, color=True, seed=14))
        self.assertEqual(len(_find_cuts(data)), 3)
        self.codec_roundtrip(data)

    def test_standard_quant_tables(self):
        self.assertEqual(scaled_quant_table(0, 75)[:7], bytes([8, 6, 6, 7, 6, 5, 8]))
        self.assertEqual(scaled_quant_table(1, 50)[:4], bytes([17, 18, 18, 24]))
        self.assertEqual(scaled_quant_table(0, 100), bytes([1]) * 64)
        data = make_jpeg(32, 32, color=True, seed=15, quality=75)
        packed = pack_quant_tables(data)
        self.assertEqual(len(packed), len(data))
        self.assertEqual(packed.count(0), data.count(0) + 63)
        self.assertEqual(unpack_quant_tables(packed), data)
        with_table, as_quality = self.codec_roundtrip(data, (JpegCodec3Counts, JpegCodec4))
        self.assertLess(as_quality, with_table)
        # a table that is not a scaled standard table is left alone
        other = make_jpeg(32, 32, color=True, seed=15)
        self.assertEqual(pack_quant_tables(other), other)
        # A table that already looks like a packed one cannot be told apart
        # from a real packed table, so nothing is packed then.
        fake = bytearray(make_jpeg(32, 32, color=True, seed=16, quality=40))
        spans = []
        parse_streams(bytes(fake), spans)
        fake[spans[0]:spans[0] + 64] = bytes([0, 30]) + bytes(62)
        fake = bytes(fake) + data
        self.assertEqual(pack_quant_tables(fake), fake)
        self.codec_roundtrip(fake)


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
            self.codec_roundtrip(data[:cut], (JpegCodec3Counts, JpegCodec4))


class OptimalHuffmanTable(unittest.TestCase):
    def check(self, counts):
        table = optimal_table(counts)
        lengths, symbols = list(table[:16]), list(table[16:])
        used = [symbol for symbol in range(256) if counts[symbol]]
        self.assertEqual(sorted(symbols), used)
        self.assertEqual(sum(lengths), len(used))
        # a prefix code with the all-ones code word left unused
        kraft = sum(count * 2.0 ** -(length + 1) for length, count in enumerate(lengths))
        self.assertLess(kraft, 1.0)
        HuffTable(lengths, symbols)  # raises if the code is not valid
        return lengths, symbols

    def test_shapes(self):
        rng = random.Random(17)
        counts = [0] * 256
        counts[5] = 9
        self.assertEqual(self.check(counts), ([1] + [0] * 15, [5]))
        counts[7] = 9
        # equal counts: the larger symbol is merged first and gets the longer code
        self.assertEqual(self.check(counts)[1], [5, 7])
        for _ in range(20):
            counts = [rng.randrange(1, 1 << rng.randrange(1, 16)) if rng.random() < 0.3 else 0
                      for _ in range(256)]
            counts[0] = 1 + rng.randrange(100)
            self.check(counts)

    def test_lengths_limited_to_16(self):
        counts = [0] * 256
        count, next_count = 1, 1
        for symbol in range(30):  # Fibonacci counts: a 30 level deep tree
            counts[symbol] = count
            count, next_count = next_count, count + next_count
        lengths, _ = self.check(counts)
        self.assertGreater(lengths[15], 0)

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

def make_jpeg(width, height, color, seed, optimized=False, quality=None):
    """A valid baseline JPEG with random sparse coefficients. ``optimized``:
    with the Huffman tables an optimizing encoder makes for these
    coefficients instead of fixed ones; ``quality``: with the standard
    luminance quantization table at that quality instead of a random one."""
    rng = random.Random(seed)
    dc = HuffTable([0, 0, 0, 12] + [0] * 12, DC_SYMBOLS)
    ac = HuffTable([0] * 7 + [len(AC_SYMBOLS)] + [0] * 8, AC_SYMBOLS)
    quantization = [rng.randrange(1, 40) for _ in range(64)]
    if quality:
        scaled = scaled_quant_table(0, quality)
        for k in range(64):
            quantization[ZIGZAG[k]] = scaled[k]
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
    tables = [bytes([0, 0, 0, 12] + [0] * 12) + bytes(DC_SYMBOLS),
              bytes([0] * 7 + [len(AC_SYMBOLS)] + [0] * 8) + bytes(AC_SYMBOLS)]
    if optimized:
        tables = [content for _, content in regenerated_tables(blocks, info)]
        dc, ac = [HuffTable(list(content[:16]), list(content[16:])) for content in tables]
        info = ScanInfo(0, 0, [(h, v, quantization, dc, ac) for h, v in sampling],
                        mcus_per_row, mcu_rows)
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
    for table_class, content in enumerate(tables):
        out += (b"\xff\xc4" + struct.pack(">H", len(content) + 3)
                + bytes([table_class << 4]) + content)
    sos = bytes([len(sampling)]) + b"".join(bytes([i + 1, 0x00]) for i in range(len(sampling)))
    sos += b"\x00\x3f\x00"
    out += b"\xff\xda" + struct.pack(">H", len(sos) + 2) + sos
    out += scan + b"\xff\xd9"
    return bytes(out)


if __name__ == "__main__":
    unittest.main()
