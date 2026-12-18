"""
Author: Nevo Tamir & other contributers in the future
Date:   17/12/2026

Description:
    Benchmark encode/decode on a folder of general files (see make_corpus.py).

    For every file it reports: original and compressed size, ratio, bits per
    byte, encode and decode time, whether decode(encode(x)) == x, and the
    sizes from stdlib zlib (level 9), bz2 (level 9) and lzma (preset 9e) for
    reference. Those three are used here only as a yardstick; the codec
    itself never calls them.

    Each encode and each decode runs in its own fresh Python process, like
    the grader, with a timeout, so a crash, a hang or a blow-up on one file
    is reported and the run goes on. Times are measured inside the process
    around encode()/decode() (imports not included).

    Flags in the "status" column:
      OK        round trip correct
      MISMATCH  decode(encode(x)) != x
      ENC-ERR / DEC-ERR       exception or non-zero exit (last error line shown)
      ENC-TIMEOUT / DEC-TIMEOUT  the process ran longer than --timeout
      SLOW      a file up to 66 KB took more than 5 s to encode + decode
      SLOW-RATE a bigger file took more than 5 s per 64 KB (for information;
                the 5 s rule is only stated for a 66 KB file)
      GREW      output longer than input + 16 bytes (raw fallback should stop
                this)

    Run with:  uv run python scripts/benchmark.py [DIR or FILES...]
                   [--filter TEXT] [--max-size N] [--timeout S] [--jobs N]
                   [--samples] [--no-ref] [--csv FILE] [--md FILE]
    Default DIR is data/corpus. Make the corpus first with make_corpus.py.
"""

# ---- Imports ---- #

import argparse
import bz2
import csv
import json
import lzma
import os
import subprocess
import sys
import tempfile
import time
import zlib
from concurrent.futures import ThreadPoolExecutor

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, "src")


# ---- Constants ---- #

DEFAULT_DIR = os.path.join(ROOT, "data", "corpus")
TIME_LIMIT = 5.0           # seconds for encode + decode of a 66 KB file
SMALL_FILE = 66 * 1024     # files up to this size are held to TIME_LIMIT
RATE_UNIT = 1 << 16        # SLOW-RATE compares seconds per 64 KB
GROW_SLACK = 16            # bytes of container overhead we accept on incompressible input

# Runs in a fresh process: time one encode() or decode() and report as JSON.
WORKER = r"""
import json, sys, time
sys.path.insert(0, sys.argv[1])
mode, src, dst = sys.argv[2], sys.argv[3], sys.argv[4]
if mode == "enc":
    from encode import encode as function
else:
    from decode import decode as function
with open(src, "rb") as file:
    data = file.read()
start = time.perf_counter()
out = function(data)
seconds = time.perf_counter() - start
with open(dst, "wb") as file:
    file.write(out)
print(json.dumps({"seconds": seconds}))
"""


# ---- Classes ---- #


# ---- Functions ---- #

def collect(paths, name_filter, max_size, samples):
    """List of files to benchmark (recursively for folders), sorted."""
    files = []
    for path in paths:
        if os.path.isdir(path):
            for folder, _, names in os.walk(path):
                files += [os.path.join(folder, name) for name in names]
        elif os.path.isfile(path):
            files.append(path)
        else:
            print("not found: %s" % path, file=sys.stderr)
    if samples:
        files += [os.path.join(ROOT, "data", "Samp%d.bin" % i) for i in range(1, 5)]
    files = [file for file in files if os.path.isfile(file)]
    if name_filter:
        files = [file for file in files if name_filter in file]
    if max_size is not None:
        files = [file for file in files if os.path.getsize(file) <= max_size]
    return sorted(set(files))


def _run_worker(mode, src, dst, timeout):
    """(seconds or None, error text or None) for one encode or decode."""
    command = [sys.executable, "-c", WORKER, SRC, mode, src, dst]
    try:
        process = subprocess.run(command, capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        return None, "TIMEOUT"
    if process.returncode != 0:
        lines = [line for line in process.stderr.strip().splitlines() if line.strip()]
        return None, (lines[-1] if lines else "exit code %d" % process.returncode)[:200]
    try:
        return json.loads(process.stdout.strip().splitlines()[-1])["seconds"], None
    except (ValueError, IndexError, KeyError):
        return None, "bad worker output: %r" % process.stdout[-200:]


def reference_sizes(data):
    return {"zlib": len(zlib.compress(data, 9)),
            "bz2": len(bz2.compress(data, 9)),
            "lzma": len(lzma.compress(data, preset=9 | lzma.PRESET_EXTREME))}


def bench_file(path, root, timeout, with_ref):
    """Encode and decode one file in fresh processes; return a result dict."""
    with open(path, "rb") as file:
        data = file.read()
    if path.startswith(root + os.sep):
        relative = os.path.relpath(path, root).replace(os.sep, "/")
        category = relative.split("/")[0] if "/" in relative else "-"
    else:
        relative = os.path.basename(path)
        category = "samples" if relative.startswith("Samp") else "-"
    result = {"file": relative, "category": category, "size": len(data),
           "compressed": "", "bpb": "", "ratio": "", "enc_s": "", "dec_s": "",
           "total_s": "", "zlib": "", "bz2": "", "lzma": "", "best_ref": "",
           "vs_best_ref": "", "status": "", "error": ""}
    if with_ref:
        reference = reference_sizes(data)
        result.update(reference)
        result["best_ref"] = min(reference.values())
    with tempfile.TemporaryDirectory() as temp_dir:
        encoded_path = os.path.join(temp_dir, "enc")
        decoded_path = os.path.join(temp_dir, "dec")
        encode_seconds, error = _run_worker("enc", path, encoded_path, timeout)
        if error:
            result["status"] = "ENC-TIMEOUT" if error == "TIMEOUT" else "ENC-ERR"
            result["error"] = error
            return result
        with open(encoded_path, "rb") as file:
            encoded_size = len(file.read())
        result.update(compressed=encoded_size, enc_s=round(encode_seconds, 3),
                   bpb=round(8.0 * encoded_size / len(data), 4) if data else "",
                   ratio=round(len(data) / encoded_size, 3) if encoded_size else "")
        if with_ref and data:
            result["vs_best_ref"] = round(encoded_size / max(1, result["best_ref"]), 4)
        decode_seconds, error = _run_worker("dec", encoded_path, decoded_path, timeout)
        if error:
            result["status"] = "DEC-TIMEOUT" if error == "TIMEOUT" else "DEC-ERR"
            result["error"] = error
            return result
        with open(decoded_path, "rb") as file:
            same = file.read() == data
    total = encode_seconds + decode_seconds
    result.update(dec_s=round(decode_seconds, 3), total_s=round(total, 3))
    flags = ["OK" if same else "MISMATCH"]
    if len(data) <= SMALL_FILE and total > TIME_LIMIT:
        flags.append("SLOW")
    elif len(data) > SMALL_FILE and total * RATE_UNIT / len(data) > TIME_LIMIT:
        flags.append("SLOW-RATE")
    if encoded_size > len(data) + GROW_SLACK:
        flags.append("GREW")
    result["status"] = " ".join(flags)
    return result


def _format_row(row):
    def number(value, pattern="%d"):
        return (pattern % value) if value != "" else "-"
    return ("%-44s %8d %8s %6s %7s %7s %7s %8s %6s  %s %s"
            % (row["file"][-44:], row["size"], number(row["compressed"]),
               number(row["bpb"], "%.3f"), number(row["enc_s"], "%.2f"),
               number(row["dec_s"], "%.2f"), number(row["total_s"], "%.2f"),
               number(row["best_ref"]), number(row["vs_best_ref"], "%.3f"), row["status"],
               row["error"]))


HEADER = ("%-44s %8s %8s %6s %7s %7s %7s %8s %6s  %s"
          % ("file", "size", "ours", "bpb", "enc s", "dec s", "total", "best ref",
             "vs ref", "status"))


def summarize(rows):
    """Lines of text: totals per category, and every problem found."""
    out = []
    categories = {}
    for row in rows:
        categories.setdefault(row["category"], []).append(row)
    out.append("%-18s %5s %10s %10s %10s %7s %8s %8s"
               % ("category", "files", "original", "ours", "best ref", "ours/ref",
                  "max s", "problems"))
    for category in sorted(categories) + ["ALL"]:
        category_rows = rows if category == "ALL" else categories[category]
        done = [row for row in category_rows if row["compressed"] != ""]
        original = sum(row["size"] for row in done)
        ours = sum(row["compressed"] for row in done)
        reference = sum(row["best_ref"] for row in done if row["best_ref"] != "")
        max_seconds = max([row["total_s"] for row in category_rows if row["total_s"] != ""] or [0])
        problem_count = sum(1 for row in category_rows if row["status"] != "OK")
        out.append("%-18s %5d %10d %10d %10s %7s %8.2f %8d"
                   % (category, len(category_rows), original, ours, reference or "-",
                      ("%.3f" % (ours / reference)) if reference else "-", max_seconds,
                      problem_count))
    problems = [row for row in rows if row["status"] != "OK"]
    out.append("")
    if problems:
        out.append("PROBLEMS (%d):" % len(problems))
        for row in problems:
            out.append("  %-48s %-22s %s" % (row["file"], row["status"], row["error"]))
    else:
        out.append("No problems: every file round-tripped within the time limits.")
    return out


def write_md(path, rows, summary, meta):
    with open(path, "w", encoding="utf-8") as file:
        file.write("# Benchmark results\n\n%s\n\n```\n%s\n```\n\n" % (meta, "\n".join(summary)))
        columns = ["file", "size", "compressed", "bpb", "enc_s", "dec_s", "total_s",
                "zlib", "bz2", "lzma", "vs_best_ref", "status"]
        file.write("| " + " | ".join(columns) + " |\n|" + "---|" * len(columns) + "\n")
        for row in rows:
            file.write("| " + " | ".join(str(row[column]) for column in columns) + " |\n")


def main(argv=None):
    parser = argparse.ArgumentParser(description="Benchmark encode/decode on general files.")
    parser.add_argument("paths", nargs="*", help="folders or files (default data/corpus)")
    parser.add_argument("--filter", help="only files whose path contains this text")
    parser.add_argument("--max-size", type=int, help="skip files bigger than this many bytes")
    parser.add_argument("--timeout", type=float, default=600.0,
                    help="seconds allowed per encode and per decode (default 600)")
    parser.add_argument("--jobs", type=int, default=1,
                    help="files run in parallel (default 1; more skews the times)")
    parser.add_argument("--samples", action="store_true", help="also run data/Samp1..4.bin")
    parser.add_argument("--no-ref", action="store_true", help="skip zlib/bz2/lzma reference")
    parser.add_argument("--csv", help="write all results to this CSV file")
    parser.add_argument("--md", help="write a Markdown report to this file")
    args = parser.parse_args(argv)

    root = os.path.abspath(args.paths[0]) if len(args.paths) == 1 and \
        os.path.isdir(args.paths[0]) else DEFAULT_DIR
    files = collect([os.path.abspath(path) for path in args.paths] or [DEFAULT_DIR],
                    args.filter, args.max_size, args.samples)
    if not files:
        print("no files; run scripts/make_corpus.py first")
        return 1
    meta = ("Python %s on %s, %d files, timeout %.0f s, jobs %d"
            % (sys.version.split()[0], sys.platform, len(files), args.timeout, args.jobs))
    print(meta)
    print(HEADER)
    started = time.time()

    def run(path):
        row = bench_file(path, root, args.timeout, not args.no_ref)
        print(_format_row(row), flush=True)
        return row

    if args.jobs > 1:
        with ThreadPoolExecutor(args.jobs) as pool:
            rows = list(pool.map(run, files))
    else:
        rows = [run(path) for path in files]
    rows.sort(key=lambda row: row["file"])
    summary = summarize(rows)
    print("")
    print("\n".join(summary))
    print("wall time %.1f s" % (time.time() - started))
    if args.csv:
        with open(args.csv, "w", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
    if args.md:
        write_md(args.md, rows, summary, meta)
    return 0 if all(row["status"].startswith("OK") and "GREW" not in row["status"]
                    for row in rows) else 2


# Entry point
if __name__ == "__main__":
    sys.exit(main())
