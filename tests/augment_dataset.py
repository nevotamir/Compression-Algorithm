"""
Author: Nevo Tamir & other contributers in the future
Date:   17/12/2026

Description:
    Augmented test dataset built from the four course samples.

    The course gives only four 64 KB files, but the grader promises that
    decode(encode(x)) == x for every input of 0 to 2^20 bytes. This module
    turns the samples into a few hundred related inputs that stress the
    places where the encoder makes guesses: the .mat header detection, the
    data-kind analysis (text / 16-bit words / 8-bit image / JPEG), the TIFF
    offset transform and the JPEG scan parser.

    Everything is generated in memory from the samples and a fixed seed, so
    nothing large is committed and every run sees the same bytes. Each item
    is (name, group, data). Groups:

        edge        empty, single bytes, header-only and header +- 1 byte
        slice       prefixes and windows of each sample body, many lengths
        rewrap      body slices put back into a .mat header of their length
        truncate    whole files cut at random points (header lies about length)
        shift       body with 1..7 bytes prepended / rotated (misaligned words,
                    image rows, JPEG markers)
        noise       bit flips, byte substitutions, +-k pixel / word noise
        variant     byte-reversed, inverted, word byte-swapped, image flips,
                    crops to other widths, shuffled bytes (same histogram)
        jpeg        a standalone JPEG cut from Samp3's first tile, corrupted
                    and truncated scans, TIFF offsets damaged
        concat      samples glued together, interleaved, repeated
        large       inputs from 128 KB up to exactly 2^20 bytes
        random      incompressible data and samples XORed with noise

    Usage:
        from augment_dataset import load_samples, build_dataset
        items = build_dataset(load_samples("data"))
"""

# ---- Imports ---- #

import os
import random
import struct
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

from mat_template import HEADER_LEN, template  # noqa: E402


# ---- Constants ---- #

SEED = 20261217
MAX_LEN = 1 << 20
SAMPLE_NAMES = ["Samp%d.bin" % i for i in range(1, 5)]

# Body lengths that sit on or next to sizes the code may treat specially
# (probe size 4096, word / row alignment, 2^15, 2^16).
SLICE_LENS = (1, 2, 3, 7, 16, 63, 100, 191, 192, 193, 255, 256, 511, 512, 513,
              1000, 2047, 4095, 4096, 4097, 8191, 10000, 16384, 32767, 32768, 50000, 65535)
IMAGE_WIDTH = 512      # Samp4 is an 8-bit grayscale TIFF, 512 pixels wide
IMAGE_START = 8        # Samp4 pixels start right after the 8-byte TIFF header
TIMESTAMPS = (b"Mon Jan  2 03:04:05 2023", b"Tue Feb 29 23:59:59 2028",
              b"Sun Dec 11 18:34:55 2022", b"Wed Dec 17 11:20:00 2026")


# ---- Classes ---- #


# ---- Functions ---- #

def load_samples(data_dir):
    """Map sample name -> bytes for the samples present in ``data_dir``."""
    out = {}
    for name in SAMPLE_NAMES:
        path = os.path.join(data_dir, name)
        if os.path.exists(path):
            with open(path, "rb") as f:
                out[name] = f.read()
    return out


def wrap(body, stamp=None):
    """Put ``body`` in the course's .mat header, with its length fields set
    and optionally another creation timestamp."""
    head = template(len(body))
    if stamp is not None:
        at = bytes(head).index(b"Created on: ") + len(b"Created on: ")
        head[at:at + len(stamp)] = stamp
    return bytes(head) + bytes(body)


def flip_bits(data, rate, rng):
    """Flip each bit with probability about ``rate`` (at least one flip)."""
    out = bytearray(data)
    flips = max(1, int(len(out) * 8 * rate))
    for _ in range(flips):
        pos = rng.randrange(len(out) * 8)
        out[pos >> 3] ^= 1 << (pos & 7)
    return bytes(out)


def substitute_bytes(data, count, rng):
    """Overwrite ``count`` random positions with random bytes."""
    out = bytearray(data)
    for _ in range(count):
        out[rng.randrange(len(out))] = rng.getrandbits(8)
    return bytes(out)


def add_noise8(data, amp, rng):
    """Add uniform +-amp noise to every byte, clamped to 0..255."""
    return bytes(min(255, max(0, b + rng.randint(-amp, amp))) for b in data)


def add_noise16(data, amp, rng):
    """Add +-amp noise to each big-endian uint16 word (wraps around)."""
    out = bytearray(data)
    for i in range(0, len(out) - 1, 2):
        v = (((out[i] << 8) | out[i + 1]) + rng.randint(-amp, amp)) & 0xFFFF
        out[i], out[i + 1] = v >> 8, v & 0xFF
    return bytes(out)


def byteswap16(data):
    """Swap the two bytes of each 16-bit word (big <-> little endian)."""
    out = bytearray(data)
    out[0:len(out) - 1:2], out[1::2] = data[1::2], data[0:len(data) - 1:2]
    return bytes(out)


def image_rows(pixels, width):
    """Split raw pixels into full rows of ``width``."""
    return [pixels[i:i + width] for i in range(0, len(pixels) - width + 1, width)]


def jpeg_from_tiff(body):
    """Cut a standalone baseline JPEG out of Samp3's first tile: SOI, the
    shared JPEGTables (DQT/DHT) and the tile's own frame and scan. Returns
    None if the TIFF tags are not where expected."""
    try:
        ifd = struct.unpack_from("<I", body, 4)[0]
        count = struct.unpack_from("<H", body, ifd)[0]
        tags = {}
        for k in range(count):
            tag, _typ, cnt, val = struct.unpack_from("<HHII", body, ifd + 2 + 12 * k)
            tags[tag] = (cnt, val)
        offs = struct.unpack_from("<I", body, tags[324][1])[0]
        size = struct.unpack_from("<I", body, tags[325][1])[0]
        tcnt, toff = tags[347]
    except (struct.error, KeyError):
        return None
    tables = body[toff:toff + tcnt]
    tile = body[offs:offs + size]
    if not (tables[:2] == tile[:2] == b"\xff\xd8" and tables[-2:] == b"\xff\xd9"):
        return None
    return b"\xff\xd8" + tables[2:-2] + tile[2:]


def _edge(samples):
    s1 = samples[SAMPLE_NAMES[0]] if SAMPLE_NAMES[0] in samples else next(iter(samples.values()))
    yield "empty", b""
    for b in (0, 1, 0x7F, 0x80, 0xFF):
        yield "byte_%02x" % b, bytes([b])
    yield "two_bytes", b"\xff\xd8"
    yield "header_only", s1[:HEADER_LEN]
    yield "header_minus_1", s1[:HEADER_LEN - 1]
    yield "header_plus_1", s1[:HEADER_LEN + 1]
    yield "empty_body_wrapped", wrap(b"")
    yield "one_byte_body_wrapped", wrap(b"A")
    yield "tiff_magic_only", b"II*\x00"
    yield "jpeg_soi_eoi", b"\xff\xd8\xff\xd9"
    yield "mat_text_only", b"MATLAB 5.0 MAT-file"
    yield "zeros_64k", bytes(65536)
    yield "ff_64k", b"\xff" * 65536
    yield "ramp_64k", bytes(range(256)) * 256
    yield "ramp16_64k", b"".join(struct.pack(">H", i) for i in range(32768))


def _per_sample(tag, full, rng):
    body = full[HEADER_LEN:]
    n = len(body)

    for k in SLICE_LENS:
        if k <= n:
            yield "slice", "%s_prefix_%d" % (tag, k), body[:k]
    for k in (100, 4096, 20000):
        start = rng.randrange(0, n - k)
        yield "slice", "%s_window_%d_at_%d" % (tag, k, start), body[start:start + k]
    yield "slice", "%s_suffix_1000" % tag, body[-1000:]
    yield "slice", "%s_body" % tag, body

    for k in (1, 7, 1000, 4096, 4097, 30001, 65535):
        if k <= n:
            stamp = TIMESTAMPS[k % len(TIMESTAMPS)]
            yield "rewrap", "%s_wrap_%d" % (tag, k), wrap(body[:k], stamp)
    yield "rewrap", "%s_new_timestamp" % tag, wrap(body, TIMESTAMPS[0])

    for _ in range(4):
        cut = rng.randrange(HEADER_LEN + 1, len(full))
        yield "truncate", "%s_cut_%d" % (tag, cut), full[:cut]
    yield "truncate", "%s_cut_last_byte" % tag, full[:-1]
    yield "truncate", "%s_extra_byte" % tag, full + b"\x00"

    for k in (1, 2, 3, 7):
        yield "shift", "%s_prepend_%d" % (tag, k), bytes(rng.getrandbits(8) for _ in range(k)) + body
    yield "shift", "%s_drop_first_1" % tag, body[1:]
    yield "shift", "%s_rotate_half" % tag, body[n // 2:] + body[:n // 2]
    yield "shift", "%s_wrapped_drop_first_1" % tag, wrap(body[1:])

    for rate in (1e-4, 1e-3, 1e-2):
        yield "noise", "%s_bitflip_%g" % (tag, rate), flip_bits(full, rate, rng)
    yield "noise", "%s_subst_20" % tag, substitute_bytes(body, 20, rng)
    yield "noise", "%s_header_bitflip" % tag, flip_bits(full[:HEADER_LEN], 1e-2, rng) + body

    yield "variant", "%s_reversed" % tag, body[::-1]
    yield "variant", "%s_inverted" % tag, bytes(255 - b for b in body)
    yield "variant", "%s_byteswap16" % tag, byteswap16(body)
    shuffled = bytearray(body)
    rng.shuffle(shuffled)
    yield "variant", "%s_shuffled" % tag, bytes(shuffled)


def _text(body, rng):
    text = body
    yield "variant", "text_upper", text.upper()
    yield "variant", "text_crlf", text.replace(b"\n", b"\r\n")[:len(text)]
    words = text.split(b" ")
    rng.shuffle(words)
    yield "variant", "text_word_shuffle", b" ".join(words)
    yield "noise", "text_typos", substitute_bytes(text, 300, rng)


def _words(body, rng):
    yield "noise", "words_noise_1", add_noise16(body, 1, rng)
    yield "noise", "words_noise_8", add_noise16(body, 8, rng)
    yield "variant", "words_little_endian", byteswap16(body)
    yield "variant", "words_odd_length", body[:-1]
    yield "variant", "words_scaled_x3", b"".join(
        struct.pack(">H", (v * 3) & 0xFFFF) for (v,) in struct.iter_unpack(">H", body))
    yield "variant", "words_low_bytes_only", body[1::2]


def _image(body, rng):
    pixels = body[IMAGE_START:]
    rows = image_rows(pixels, IMAGE_WIDTH)
    yield "variant", "image_raw_pixels", b"".join(rows)
    yield "variant", "image_flip_vertical", b"".join(rows[::-1])
    yield "variant", "image_flip_horizontal", b"".join(r[::-1] for r in rows)
    cols = [bytes(r[x] for r in rows) for x in range(IMAGE_WIDTH)]
    yield "variant", "image_transposed", b"".join(cols)
    for w in (100, 256, 300, 384, 500, 511):
        yield "variant", "image_crop_w%d" % w, b"".join(r[:w] for r in rows)
    yield "variant", "image_downsample_2", b"".join(r[::2] for r in rows[::2])
    yield "variant", "image_upscale_2", b"".join(
        bytes(b for p in r for b in (p, p)) * 2 for r in rows[:64])
    yield "noise", "image_noise_1", add_noise8(pixels, 1, rng)
    yield "noise", "image_noise_4", add_noise8(pixels, 4, rng)
    yield "noise", "image_noise_32", add_noise8(pixels, 32, rng)
    yield "variant", "image_16bit", b"".join(struct.pack("<H", p * 257) for p in pixels[:32768])
    yield "variant", "image_rgb_gray", bytes(b for p in pixels[:21845] for b in (p, p, p))


def _jpeg(body, rng):
    jpg = jpeg_from_tiff(body)
    if jpg is None:
        return
    yield "jpeg", "jpeg_standalone_tile", jpg
    yield "jpeg", "jpeg_standalone_wrapped", wrap(jpg)
    scan = jpg.index(b"\xff\xda")
    for frac in (0.0, 0.01, 0.25, 0.5, 0.99):
        cut = scan + 2 + int(frac * (len(jpg) - scan - 2))
        yield "jpeg", "jpeg_truncated_%g" % frac, jpg[:cut]
    yield "jpeg", "jpeg_no_eoi", jpg[:-2]
    yield "jpeg", "jpeg_cut_in_header", jpg[:scan // 2]
    for k in range(3):
        pos = rng.randrange(scan + 20, len(jpg) - 2)
        out = bytearray(jpg)
        out[pos] ^= 1 << rng.randrange(8)
        yield "jpeg", "jpeg_scan_bitflip_%d" % pos, bytes(out)
    yield "jpeg", "jpeg_scan_bitflips_1e-3", jpg[:scan] + flip_bits(jpg[scan:], 1e-3, rng)
    out = bytearray(jpg)
    out[scan + 100:scan + 102] = b"\xff\x00"
    yield "jpeg", "jpeg_stuffed_ff", bytes(out)
    out = bytearray(jpg)
    out[scan + 200:scan + 202] = b"\xff\xd3"
    yield "jpeg", "jpeg_stray_rst", bytes(out)
    out = bytearray(jpg)
    dqt = jpg.index(b"\xff\xdb")
    out[dqt + 5:dqt + 69] = bytes(rng.randrange(1, 256) for _ in range(64))
    yield "jpeg", "jpeg_random_quant", bytes(out)
    yield "jpeg", "jpeg_twice", jpg + jpg
    yield "jpeg", "jpeg_after_text", b"x" * 1000 + jpg
    # TIFF wrapper with damaged tile tables (tiff_transform must still invert)
    damaged = bytearray(body)
    struct.pack_into("<I", damaged, 4872, 0xFFFFFFFF)
    yield "jpeg", "tiff_bad_tile_offset", bytes(damaged)
    damaged = bytearray(body)
    struct.pack_into("<I", damaged, 4, len(body) + 10)
    yield "jpeg", "tiff_ifd_past_end", bytes(damaged)
    damaged = bytearray(body)
    struct.pack_into("<H", damaged, 8, 0xFFFF)
    yield "jpeg", "tiff_huge_tag_count", bytes(damaged)


def _concat(samples, rng):
    bodies = [samples[k][HEADER_LEN:] for k in SAMPLE_NAMES if k in samples]
    fulls = [samples[k] for k in SAMPLE_NAMES if k in samples]
    yield "concat", "all_bodies", b"".join(bodies)
    yield "concat", "all_files", b"".join(fulls)
    for i in range(len(bodies)):
        for j in range(len(bodies)):
            if i != j:
                yield "concat", "half_%d_half_%d" % (i + 1, j + 1), bodies[i][:32768] + bodies[j][:32768]
    a, b = bodies[0], bodies[-1]
    yield "concat", "interleave_bytes_1_4", bytes(x for pair in zip(a[:32768], b[:32768]) for x in pair)
    blocks = [bodies[rng.randrange(len(bodies))][k:k + 4096] for k in range(0, 65536, 4096)]
    yield "concat", "mixed_4k_blocks", b"".join(blocks)
    yield "concat", "sample_twice", fulls[0] * 2
    yield "concat", "body_wrapped_double", wrap(bodies[0] + bodies[1])


def _large(samples, rng):
    bodies = [samples[k][HEADER_LEN:] for k in SAMPLE_NAMES if k in samples]
    fulls = [samples[k] for k in SAMPLE_NAMES if k in samples]
    yield "large", "all_files_x2", b"".join(fulls) * 2
    for k, name in enumerate(SAMPLE_NAMES):
        if name in samples:
            data = (bodies[k] * 16)[:MAX_LEN]
            yield "large", "%s_x16_exact_1MiB" % name[:-4], data
    tiled = (b"".join(bodies) * 4)[:MAX_LEN]
    yield "large", "mixed_exact_1MiB", tiled
    yield "large", "mixed_1MiB_minus_1", tiled[:-1]
    yield "large", "noisy_text_1MiB", flip_bits((bodies[0] * 16)[:MAX_LEN], 1e-3, rng)
    yield "large", "wrapped_1MiB", wrap(tiled[:MAX_LEN - HEADER_LEN])


def _random(samples, rng):
    for n in (1000, 65536):
        yield "random", "random_%d" % n, bytes(rng.getrandbits(8) for _ in range(n))
    yield "random", "random_wrapped", wrap(bytes(rng.getrandbits(8) for _ in range(65536)))
    for name in SAMPLE_NAMES:
        if name in samples:
            body = samples[name][HEADER_LEN:]
            mask = bytes(rng.getrandbits(8) & 0x0F for _ in range(len(body)))
            yield "random", "%s_xor_low_nibble" % name[:-4], bytes(x ^ m for x, m in zip(body, mask))


def build_dataset(samples, seed=SEED, include_large=True):
    """Every augmented item as (name, group, data), in a fixed order. Items
    are capped at 2^20 bytes and names are unique."""
    rng = random.Random(seed)
    items = []
    seen = set()

    def add(group, name, data):
        if len(data) > MAX_LEN or name in seen:
            return
        seen.add(name)
        items.append((name, group, bytes(data)))

    if not samples:
        return items
    for name, data in _edge(samples):
        add("edge", name, data)
    for name in SAMPLE_NAMES:
        if name in samples:
            for group, item, data in _per_sample(name[:-4], samples[name], rng):
                add(group, item, data)
    specific = ((SAMPLE_NAMES[0], _text), (SAMPLE_NAMES[1], _words),
                (SAMPLE_NAMES[2], _jpeg), (SAMPLE_NAMES[3], _image))
    for name, gen in specific:
        if name in samples:
            for group, item, data in gen(samples[name][HEADER_LEN:], rng):
                add(group, item, data)
    for group, item, data in _concat(samples, rng):
        add(group, item, data)
    for group, item, data in _random(samples, rng):
        add(group, item, data)
    if include_large:
        for group, item, data in _large(samples, rng):
            add(group, item, data)
    return items
