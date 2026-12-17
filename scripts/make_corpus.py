"""
Author: Nevo Tamir & other contributers in the future
Date:   17/12/2026

Description:
    Build a corpus of general test files for scripts/benchmark.py.

    The grader may run the codec on any file from 0 to 2^20 bytes, not only
    on the four course samples. This script fills data/corpus/ (git-ignored)
    with three kinds of files:

    generated/  Made here from a fixed seed, so every machine gets the same
                bytes: edge cases (empty, 1 byte, exactly 2^20 bytes), zeros,
                random, repeats, text, CSV, JSON, logs, DNA, audio (WAV),
                images (PGM, BMP), number arrays, already-compressed data,
                and inputs that look like the course formats but are not
                (a .mat header with a foreign body, broken TIFF and JPEG
                headers) to make sure the analyzer never crashes on them.
    samples_damaged/
                The course samples with flipped bits, cut short, reversed
                or joined (only when data/Samp*.bin are present).
    system/     Real files from the running Python install: the interpreter
                binary, a shared library, stdlib source, a .pyc file. They
                differ between machines (ELF on Linux, PE on Windows).
    canterbury/, calgary/, artificial/, large/, silesia/
                Standard compression corpora, downloaded with --download
                (Silesia, 68 MB, only with --silesia). Files over 2^20 bytes
                are cut to their first 2^20 bytes, and every downloaded file
                over 64 KB also gets a 64 KB head slice ("*.64k"), the size
                the 5 s rule talks about.

    Run with:  uv run python scripts/make_corpus.py [--download] [--silesia]
                                                    [--out DIR] [--clean]

    ``generated_files(scale)`` is also used by tests/test_general_files.py
    with a small scale, so the edge cases run in the unit tests too.
"""

# ---- Imports ---- #

import argparse
import io
import math
import os
import py_compile
import random
import shutil
import struct
import sys
import sysconfig
import tarfile
import tempfile
import urllib.request
import zipfile
import zlib

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

from mat_template import template as mat_header  # noqa: E402


# ---- Constants ---- #

DEFAULT_OUT = os.path.join(ROOT, "data", "corpus")
MAX_LEN = 1 << 20          # the largest input the grader may give
SLICE_LEN = 1 << 16        # "a 66 KB file" in the 5 s rule
SEED = 20261217

# Official sources. They are fetched with urllib only when --download is given.
CORPORA = [
    ("canterbury", "https://corpus.canterbury.ac.nz/resources/cantrbry.tar.gz"),
    ("calgary", "https://corpus.canterbury.ac.nz/resources/calgary.tar.gz"),
    ("artificial", "https://corpus.canterbury.ac.nz/resources/artificl.tar.gz"),
    ("large", "https://corpus.canterbury.ac.nz/resources/large.tar.gz"),
]
SILESIA = ("silesia", "https://sun.aei.polsl.pl/~sdeor/corpus/silesia.zip")

WORDS = ("the of and to in a is that for it as was with be by on not he I this are or his "
         "from at which but have an they you were her she there one all we their been has "
         "would when if more no will can who so said about what out up into them some time "
         "could other than then its only new two may first any these like over also after "
         "where most made did many before must through back years such way well down should "
         "because each just those people state world little very still between both under "
         "never house water system number program information compression entropy channel "
         "code source signal model probability message random theory bits data file length "
         "Shannon Huffman arithmetic context mixing dictionary history university course").split()


# ---- Classes ---- #


# ---- Functions ---- #

def _rng(name):
    """A random generator seeded from the file name, so each file is stable."""
    return random.Random("%d:%s" % (SEED, name))


def _zipf_words(rng, n_bytes):
    """Pseudo-English: Zipf-distributed words, sentences, paragraphs."""
    weights = [1.0 / (i + 1) for i in range(len(WORDS))]
    out = []
    size = 0
    sentence = 0
    while size < n_bytes:
        k = rng.randint(4, 18)
        words = rng.choices(WORDS, weights, k=k)
        s = " ".join(words)
        s = s[0].upper() + s[1:] + rng.choice([".", ".", ".", ",", "?", "!", ";"]) + " "
        sentence += 1
        if sentence % 6 == 0:
            s += "\n\n"
        out.append(s)
        size += len(s)
    return "".join(out).encode("ascii")[:n_bytes]


def _csv(rng, n_bytes):
    rows = ["id,date,sensor,temperature,humidity,status\n"]
    size = len(rows[0])
    i = 0
    t = 20.0
    while size < n_bytes:
        t += rng.gauss(0, 0.3)
        row = "%d,2026-%02d-%02d,S%03d,%.2f,%d,%s\n" % (
            i, 1 + i // 2800 % 12, 1 + i // 100 % 28, rng.randint(1, 40), t,
            rng.randint(20, 90), rng.choice(["OK", "OK", "OK", "WARN", "FAIL"]))
        rows.append(row)
        size += len(row)
        i += 1
    return "".join(rows).encode()[:n_bytes]


def _json(rng, n_bytes):
    parts = ["["]
    size = 1
    i = 0
    while size < n_bytes:
        rec = ('{"id": %d, "name": "%s %s", "email": "user%d@example.com", "age": %d, '
               '"active": %s, "score": %.3f, "tags": ["%s", "%s"]},\n'
               % (i, rng.choice(WORDS).title(), rng.choice(WORDS).title(), i,
                  rng.randint(18, 80), rng.choice(["true", "false"]), rng.random() * 100,
                  rng.choice(WORDS), rng.choice(WORDS)))
        parts.append(rec)
        size += len(rec)
        i += 1
    return "".join(parts).encode()[:n_bytes]


def _log(rng, n_bytes):
    levels = ["INFO", "INFO", "INFO", "DEBUG", "WARN", "ERROR"]
    services = ["auth", "db", "api", "cache", "worker"]
    lines = []
    size = 0
    seconds = 0
    while size < n_bytes:
        seconds += rng.randint(0, 3)
        line = ("2026-12-17T%02d:%02d:%02d.%03dZ %-5s [%s] request %08x took %d ms"
                " from 10.0.%d.%d\n") % (
            seconds // 3600 % 24, seconds // 60 % 60, seconds % 60, rng.randint(0, 999),
            rng.choice(levels), rng.choice(services), rng.getrandbits(32),
            rng.randint(1, 900), rng.randint(0, 9), rng.randint(1, 254))
        lines.append(line)
        size += len(line)
    return "".join(lines).encode()[:n_bytes]


def _wav(rng, n_bytes, channels):
    """16-bit PCM WAV: a few tones with a slow envelope plus a little noise."""
    n_frames = max(0, (n_bytes - 44) // (2 * channels))
    samples = bytearray()
    for i in range(n_frames):
        env = 0.5 + 0.5 * math.sin(2 * math.pi * i / 22050.0)
        for c in range(channels):
            v = env * (6000 * math.sin(2 * math.pi * 440 * i / 44100.0 + c)
                       + 3000 * math.sin(2 * math.pi * 659 * i / 44100.0))
            v += rng.gauss(0, 150)
            samples += struct.pack("<h", max(-32768, min(32767, int(v))))
    header = (b"RIFF" + struct.pack("<I", 36 + len(samples)) + b"WAVEfmt "
              + struct.pack("<IHHIIHH", 16, 1, channels, 44100, 44100 * 2 * channels,
                            2 * channels, 16)
              + b"data" + struct.pack("<I", len(samples)))
    return header + bytes(samples)


def _pgm(rng, n_bytes):
    """8-bit grayscale PGM: smooth shapes plus sensor noise."""
    w = 256
    h = max(1, (n_bytes - 15) // w)
    head = b"P5\n%d %d\n255\n" % (w, h)
    pix = bytearray()
    for y in range(h):
        for x in range(w):
            v = 128 + 60 * math.sin(x / 23.0) * math.cos(y / 17.0) + 0.2 * (x - y)
            if (x - 128) ** 2 + (y - 100) ** 2 < 2500:
                v = 220
            pix.append(max(0, min(255, int(v + rng.gauss(0, 3)))))
    return head + bytes(pix)


def _bmp(rng, n_bytes):
    """24-bit BMP (bottom-up BGR rows padded to 4 bytes): a colour gradient."""
    w = 128
    row = (3 * w + 3) & ~3
    h = max(1, (n_bytes - 54) // row)
    body = bytearray()
    for y in range(h):
        line = bytearray()
        for x in range(w):
            line += bytes((max(0, min(255, int(2 * x + rng.gauss(0, 2)))),
                           max(0, min(255, int(y * 255 / h))),
                           max(0, min(255, int(128 + 100 * math.sin((x + y) / 15.0))))))
        body += line + b"\x00" * (row - len(line))
    head = (b"BM" + struct.pack("<IHHI", 54 + len(body), 0, 0, 54)
            + struct.pack("<IiiHHIIiiII", 40, w, h, 1, 24, 0, len(body), 2835, 2835, 0, 0))
    return head + bytes(body)


def _random_walk_f64(rng, n_bytes):
    out = bytearray()
    v = 100.0
    while len(out) < n_bytes:
        v += rng.gauss(0, 1)
        out += struct.pack("<d", v)
    return bytes(out[:n_bytes])


def _sorted_u32(rng, n_bytes):
    out = bytearray()
    v = 0
    while len(out) < n_bytes:
        v += rng.randint(1, 1000)
        out += struct.pack(">I", v & 0xFFFFFFFF)
    return bytes(out[:n_bytes])


def _u16_words(rng, n_bytes):
    """Big-endian uint16 values near multiples of 48, like Samp2's body."""
    out = bytearray()
    while len(out) < n_bytes:
        out += struct.pack(">H", 48 * rng.randint(0, 5) + rng.randint(-3, 3) + 3)
    return bytes(out[:n_bytes])


def _sparse(rng, n_bytes):
    buf = bytearray(n_bytes)
    for _ in range(n_bytes // 50):
        buf[rng.randrange(n_bytes)] = rng.randrange(1, 256)
    return bytes(buf)


def _dna(rng, n_bytes):
    base = "".join(rng.choice("ACGT") for _ in range(4000))
    out = []
    size = 0
    while size < n_bytes:
        if rng.random() < 0.5:
            i = rng.randrange(len(base) - 300)
            chunk = list(base[i:i + rng.randint(50, 300)])
            for _ in range(len(chunk) // 40):     # point mutations
                chunk[rng.randrange(len(chunk))] = rng.choice("ACGT")
            chunk = "".join(chunk)
        else:
            chunk = "".join(rng.choice("ACGT") for _ in range(rng.randint(20, 200)))
        out.append(chunk)
        size += len(chunk)
    return "".join(out).encode()[:n_bytes]


def _multilingual(rng, n_bytes):
    phrases = ["שלום עולם, תורת האינפורמציה היא יפה. ", "数据压缩是信息论的应用。",
               "Сжатие данных без потерь. ", "Compression sans perte de données. ",
               "ضغط البيانات بدون فقدان. ", "Hello world, entropy is fun. "]
    out = bytearray()
    while len(out) < n_bytes:
        out += rng.choice(phrases).encode("utf-8")
        if rng.random() < 0.1:
            out += b"\n"
    return bytes(out[:n_bytes])


def _mixed(rng, n_bytes):
    """Text, then random bytes, then zeros, then text again."""
    q = n_bytes // 4
    return (_zipf_words(rng, q) + bytes(rng.getrandbits(8) for _ in range(q))
            + bytes(q) + _zipf_words(rng, n_bytes - 3 * q))


def _rand(rng, n):
    return bytes(rng.getrandbits(8) for _ in range(n))


def _mat(body):
    """Wrap a body in the course's .mat header (same template as the samples)."""
    return bytes(mat_header(len(body))) + body


def _fake_tiff(rng, n_bytes, order):
    """TIFF magic and an IFD with nonsense entries, then random bytes."""
    if order == "II":
        head = b"II*\x00" + struct.pack("<I", 8) + struct.pack("<H", 3)
        ent = struct.pack("<HHII", 256, 4, 1, 512) + struct.pack("<HHII", 273, 4, 50, 999999)
        ent += struct.pack("<HHII", 279, 4, 50, 0xFFFFFFF0)
    else:
        head = b"MM\x00*" + struct.pack(">I", 0xFFFFFF00)    # IFD offset past the end
        ent = b""
    return (head + ent + _rand(rng, n_bytes))[:n_bytes]


def _fake_jpeg(rng, n_bytes, kind):
    """Bytes that start like a JPEG but break somewhere."""
    if kind == "markers":       # SOI, a bogus DQT/SOF/DHT, SOS, then random scan data
        head = (b"\xff\xd8\xff\xe0\x00\x10JFIF\x00\x01\x01\x00\x00\x01\x00\x01\x00\x00"
                b"\xff\xdb\x00\x43\x00" + bytes(range(1, 65))
                + b"\xff\xc0\x00\x11\x08\x01\x00\x01\x00\x03\x01\x22\x00\x02\x11\x01\x03\x11\x01"
                + b"\xff\xc4\x00\x14\x00\x01" + bytes(15) + b"\x00"
                + b"\xff\xda\x00\x0c\x03\x01\x00\x02\x11\x03\x11\x00\x3f\x00")
        body = head + _rand(rng, n_bytes) + b"\xff\xd9"
    elif kind == "soi_only":    # a lone SOI marker in otherwise random data
        body = _rand(rng, n_bytes // 2) + b"\xff\xd8" + _rand(rng, n_bytes)
    else:                       # many 0xFF bytes: marker-like noise
        body = bytes(rng.choice((0xFF, 0xFF, 0xD8, 0xC4, 0xDA, 0x00, rng.getrandbits(8)))
                     for _ in range(n_bytes))
    return body[:n_bytes]


def generated_files(scale=1.0):
    """{name: bytes} of generated test files.

    ``scale`` shrinks the normal sizes (64 KB and 1 MB) for fast unit tests;
    the edge cases of fixed size (empty, 1 byte, ...) are always included.
    """
    k64 = max(64, int(SLICE_LEN * scale))
    big = max(64, int(MAX_LEN * scale))
    files = {}

    def add(name, fn):
        files[name] = fn(_rng(name))

    add("empty.bin", lambda r: b"")
    add("one_byte.bin", lambda r: b"A")
    add("two_bytes.bin", lambda r: b"\x00\xff")
    add("random_100.bin", lambda r: _rand(r, 100))
    add("text_300.txt", lambda r: _zipf_words(r, 300))
    add("zeros_64k.bin", lambda r: bytes(k64))
    add("ff_64k.bin", lambda r: b"\xff" * k64)
    add("zeros_1m.bin", lambda r: bytes(big))
    add("random_64k.bin", lambda r: _rand(r, k64))
    add("random_1m.bin", lambda r: _rand(r, big))
    add("repeat_abc_64k.txt", lambda r: (b"abc" * k64)[:k64])
    add("repeat_block_64k.bin", lambda r: (_rand(r, 1000) * (k64 // 1000 + 1))[:k64])
    add("counter_64k.bin", lambda r: bytes(i & 255 for i in range(k64)))
    add("english_64k.txt", lambda r: _zipf_words(r, k64))
    add("english_1m.txt", lambda r: _zipf_words(r, big))
    add("multilingual_64k.txt", lambda r: _multilingual(r, k64))
    add("data_64k.csv", lambda r: _csv(r, k64))
    add("data_64k.json", lambda r: _json(r, k64))
    add("server_64k.log", lambda r: _log(r, k64))
    add("server_1m.log", lambda r: _log(r, big))
    add("dna_64k.txt", lambda r: _dna(r, k64))
    add("base64_64k.txt", lambda r: __import__("base64").encodebytes(_rand(r, k64 * 3 // 4))[:k64])
    add("hexdump_64k.txt", lambda r: _rand(r, k64 // 3).hex().encode()[:k64])
    add("mono_64k.wav", lambda r: _wav(r, k64, 1))
    add("stereo_1m.wav", lambda r: _wav(r, big, 2))
    add("gray_64k.pgm", lambda r: _pgm(r, k64))
    add("rgb_64k.bmp", lambda r: _bmp(r, k64))
    add("rgb_1m.bmp", lambda r: _bmp(r, big))
    add("float64_walk_64k.bin", lambda r: _random_walk_f64(r, k64))
    add("sorted_u32_64k.bin", lambda r: _sorted_u32(r, k64))
    add("u16_words_64k.bin", lambda r: _u16_words(r, k64))
    add("sparse_64k.bin", lambda r: _sparse(r, k64))
    add("mixed_64k.bin", lambda r: _mixed(r, k64))
    add("mixed_1m.bin", lambda r: _mixed(r, big))
    add("deflate_of_text_64k.bin",
        lambda r: zlib.compress(_zipf_words(r, k64 * 3), 9)[:k64])
    # Inputs that look like the course formats but are not.
    add("mat_text_64k.mat", lambda r: _mat(_zipf_words(r, k64)))
    add("mat_random_64k.mat", lambda r: _mat(_rand(r, k64)))
    add("mat_empty_body.mat", lambda r: _mat(b""))
    add("mat_tiny_body.mat", lambda r: _mat(b"xyz"))
    add("mat_header_cut.mat", lambda r: _mat(b"")[:100])
    add("mat_bad_lengths.mat", lambda r: _mat(_zipf_words(r, 5000))[:-1000])
    add("tiff_bad_ifd_64k.tif", lambda r: _fake_tiff(r, k64, "II"))
    add("tiff_mm_64k.tif", lambda r: _fake_tiff(r, k64, "MM"))
    add("tiff_magic_only.tif", lambda r: b"II*\x00")
    add("jpeg_broken_scan_64k.jpg", lambda r: _fake_jpeg(r, k64, "markers"))
    add("jpeg_soi_in_noise_64k.bin", lambda r: _fake_jpeg(r, k64, "soi_only"))
    add("jpeg_marker_noise_64k.bin", lambda r: _fake_jpeg(r, k64, "noise"))
    add("jpeg_soi_only.jpg", lambda r: b"\xff\xd8")
    add("mat_jpeg_header.mat", lambda r: _mat(_fake_jpeg(r, 4000, "markers")))
    add("mat_tiff_header.mat", lambda r: _mat(_fake_tiff(r, 4000, "II")))
    return files


def system_files():
    """{name: bytes} of real files from this Python install (machine dependent)."""
    files = {}

    def take(name, path, length):
        try:
            with open(path, "rb") as f:
                data = f.read(length)
        except OSError:
            return
        if data:
            files[name] = data

    take("python_binary_64k.bin", sys.executable, SLICE_LEN)
    exe = os.path.realpath(sys.executable)
    if os.path.getsize(exe) > SLICE_LEN:
        take("python_binary_1m.bin", exe, MAX_LEN)
    stdlib = sysconfig.get_paths()["stdlib"]
    for mod in ("typing.py", "_pydecimal.py", "argparse.py"):
        path = os.path.join(stdlib, mod)
        if os.path.exists(path):
            take("stdlib_source_64k.py", path, SLICE_LEN)
            break
    # Many stdlib sources concatenated up to 1 MB: a real-code "large" file.
    src = bytearray()
    for name in sorted(os.listdir(stdlib)):
        if name.endswith(".py") and len(src) < MAX_LEN:
            with open(os.path.join(stdlib, name), "rb") as f:
                src += f.read()
    if src:
        files["stdlib_sources_1m.py"] = bytes(src[:MAX_LEN])
    # Largest native extension module (ELF .so / Windows .pyd), first 64 KB.
    dyn = sysconfig.get_paths().get("platstdlib", stdlib)
    cands = []
    for d in (os.path.join(dyn, "lib-dynload"), os.path.join(sys.base_prefix, "DLLs")):
        if os.path.isdir(d):
            for name in os.listdir(d):
                p = os.path.join(d, name)
                if name.endswith((".so", ".pyd", ".dll")) and os.path.isfile(p):
                    cands.append((os.path.getsize(p), p))
    if cands:
        take("native_module_64k.bin", max(cands)[1], SLICE_LEN)
    # A compiled .pyc file.
    path = os.path.join(stdlib, "argparse.py")
    if os.path.exists(path):
        with tempfile.TemporaryDirectory() as tmp:
            out = os.path.join(tmp, "x.pyc")
            py_compile.compile(path, cfile=out, doraise=True)
            take("argparse.pyc", out, MAX_LEN)
    return files


def sample_variants(data_dir):
    """{name: bytes}: course samples damaged on purpose (if data/Samp*.bin exist).

    The JPEG and TIFF paths parse the input, so a sample with flipped bits or
    cut in the middle is the likeliest way to make them crash.
    """
    def read(i):
        path = os.path.join(data_dir, "Samp%d.bin" % i)
        if os.path.exists(path):
            with open(path, "rb") as f:
                return f.read()
        return None

    files = {}
    s1, s3, s4 = read(1), read(3), read(4)
    if s3:
        rng = _rng("samp3_bitflips")
        buf = bytearray(s3)
        for _ in range(20):
            i = rng.randrange(2000, len(buf))
            buf[i] ^= 1 << rng.randrange(8)
        files["samp3_bitflips.bin"] = bytes(buf)
        files["samp3_cut_30000.bin"] = s3[:30000]
        files["samp3_body_only.bin"] = s3[192:]
        files["samp3_jpeg_zeroed_tail.bin"] = s3[:40000] + bytes(len(s3) - 40000)
    if s1 and s4:
        files["samp1_then_samp4.bin"] = s1 + s4[192:]
    if s4:
        files["samp4_reversed.bin"] = s4[::-1]
    return files


def _safe_name(name):
    base = os.path.basename(name.replace("\\", "/"))
    return "".join(c if c.isalnum() or c in "._-" else "_" for c in base) or "file"


def _members(archive):
    """Yield (name, bytes) for every regular file in a tar.gz or zip, in memory.

    Nothing is extracted to disk by name, so paths inside the archive cannot
    escape the output folder.
    """
    if zipfile.is_zipfile(io.BytesIO(archive)):
        with zipfile.ZipFile(io.BytesIO(archive)) as z:
            for info in z.infolist():
                if not info.is_dir():
                    yield info.filename, z.read(info)
        return
    with tarfile.open(fileobj=io.BytesIO(archive), mode="r:*") as t:
        for m in t.getmembers():
            if m.isfile():
                yield m.name, t.extractfile(m).read()


def downloaded_files(sources):
    """{category/name: bytes} from the given (category, url) corpora."""
    files = {}
    for category, url in sources:
        print("downloading %s ..." % url, flush=True)
        try:
            with urllib.request.urlopen(url, timeout=120) as resp:
                archive = resp.read()
        except Exception as exc:  # network down, host blocked, moved...
            print("  FAILED: %s (skipping %s)" % (exc, category))
            continue
        for name, data in _members(archive):
            name = _safe_name(name)
            if len(data) > MAX_LEN:
                files["%s/%s.1m" % (category, name)] = data[:MAX_LEN]
            else:
                files["%s/%s" % (category, name)] = data
            if len(data) > SLICE_LEN:
                files["%s/%s.64k" % (category, name)] = data[:SLICE_LEN]
        print("  ok (%d bytes)" % len(archive))
    return files


def write_all(out_dir, category, files):
    for name, data in sorted(files.items()):
        path = os.path.join(out_dir, category, name) if category else os.path.join(out_dir, name)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "wb") as f:
            f.write(data)
    print("%-12s %3d files, %9d bytes" % (category or "downloaded", len(files),
                                          sum(len(d) for d in files.values())))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[1].strip())
    ap.add_argument("--out", default=DEFAULT_OUT, help="output folder (default data/corpus)")
    ap.add_argument("--download", action="store_true",
                    help="also download Canterbury, Calgary, artificial and large corpora")
    ap.add_argument("--silesia", action="store_true", help="also download Silesia (68 MB)")
    ap.add_argument("--clean", action="store_true", help="delete the output folder first")
    args = ap.parse_args(argv)
    if args.clean and os.path.isdir(args.out):
        shutil.rmtree(args.out)
    write_all(args.out, "generated", generated_files())
    write_all(args.out, "system", system_files())
    variants = sample_variants(os.path.join(ROOT, "data"))
    if variants:
        write_all(args.out, "samples_damaged", variants)
    sources = (CORPORA if args.download else []) + ([SILESIA] if args.silesia else [])
    if sources:
        write_all(args.out, "", downloaded_files(sources))
    print("corpus in %s" % args.out)


# Entry point
if __name__ == "__main__":
    main()
