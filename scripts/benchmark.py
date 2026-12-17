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
    from encode import encode as fn
else:
    from decode import decode as fn
with open(src, "rb") as f:
    data = f.read()
t0 = time.perf_counter()
out = fn(data)
t1 = time.perf_counter()
with open(dst, "wb") as f:
    f.write(out)
print(json.dumps({"seconds": t1 - t0}))
"""


# ---- Classes ---- #


# ---- Functions ---- #

def collect(paths, filt, max_size, samples):
    """List of files to benchmark (recursively for folders), sorted."""
    files = []
    for p in paths:
        if os.path.isdir(p):
            for d, _, names in os.walk(p):
                files += [os.path.join(d, n) for n in names]
        elif os.path.isfile(p):
            files.append(p)
        else:
            print("not found: %s" % p, file=sys.stderr)
    if samples:
        files += [os.path.join(ROOT, "data", "Samp%d.bin" % i) for i in range(1, 5)]
    files = [f for f in files if os.path.isfile(f)]
    if filt:
        files = [f for f in files if filt in f]
    if max_size is not None:
        files = [f for f in files if os.path.getsize(f) <= max_size]
    return sorted(set(files))


def _run_worker(mode, src, dst, timeout):
    """(seconds or None, error text or None) for one encode or decode."""
    cmd = [sys.executable, "-c", WORKER, SRC, mode, src, dst]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        return None, "TIMEOUT"
    if proc.returncode != 0:
        lines = [ln for ln in proc.stderr.strip().splitlines() if ln.strip()]
        return None, (lines[-1] if lines else "exit code %d" % proc.returncode)[:200]
    try:
        return json.loads(proc.stdout.strip().splitlines()[-1])["seconds"], None
    except (ValueError, IndexError, KeyError):
        return None, "bad worker output: %r" % proc.stdout[-200:]


def reference_sizes(data):
    return {"zlib": len(zlib.compress(data, 9)),
            "bz2": len(bz2.compress(data, 9)),
            "lzma": len(lzma.compress(data, preset=9 | lzma.PRESET_EXTREME))}


def bench_file(path, root, timeout, with_ref):
    """Encode and decode one file in fresh processes; return a result dict."""
    with open(path, "rb") as f:
        data = f.read()
    if path.startswith(root + os.sep):
        rel = os.path.relpath(path, root).replace(os.sep, "/")
        category = rel.split("/")[0] if "/" in rel else "-"
    else:
        rel = os.path.basename(path)
        category = "samples" if rel.startswith("Samp") else "-"
    res = {"file": rel, "category": category, "size": len(data),
           "compressed": "", "bpb": "", "ratio": "", "enc_s": "", "dec_s": "",
           "total_s": "", "zlib": "", "bz2": "", "lzma": "", "best_ref": "",
           "vs_best_ref": "", "status": "", "error": ""}
    if with_ref:
        ref = reference_sizes(data)
        res.update(ref)
        res["best_ref"] = min(ref.values())
    with tempfile.TemporaryDirectory() as tmp:
        enc_path = os.path.join(tmp, "enc")
        dec_path = os.path.join(tmp, "dec")
        t_enc, err = _run_worker("enc", path, enc_path, timeout)
        if err:
            res["status"] = "ENC-TIMEOUT" if err == "TIMEOUT" else "ENC-ERR"
            res["error"] = err
            return res
        with open(enc_path, "rb") as f:
            n_enc = len(f.read())
        res.update(compressed=n_enc, enc_s=round(t_enc, 3),
                   bpb=round(8.0 * n_enc / len(data), 4) if data else "",
                   ratio=round(len(data) / n_enc, 3) if n_enc else "")
        if with_ref and data:
            res["vs_best_ref"] = round(n_enc / max(1, res["best_ref"]), 4)
        t_dec, err = _run_worker("dec", enc_path, dec_path, timeout)
        if err:
            res["status"] = "DEC-TIMEOUT" if err == "TIMEOUT" else "DEC-ERR"
            res["error"] = err
            return res
        with open(dec_path, "rb") as f:
            same = f.read() == data
    total = t_enc + t_dec
    res.update(dec_s=round(t_dec, 3), total_s=round(total, 3))
    flags = ["OK" if same else "MISMATCH"]
    if len(data) <= SMALL_FILE and total > TIME_LIMIT:
        flags.append("SLOW")
    elif len(data) > SMALL_FILE and total * RATE_UNIT / len(data) > TIME_LIMIT:
        flags.append("SLOW-RATE")
    if n_enc > len(data) + GROW_SLACK:
        flags.append("GREW")
    res["status"] = " ".join(flags)
    return res


def _fmt_row(r):
    def num(v, f="%d"):
        return (f % v) if v != "" else "-"
    return ("%-44s %8d %8s %6s %7s %7s %7s %8s %6s  %s %s"
            % (r["file"][-44:], r["size"], num(r["compressed"]), num(r["bpb"], "%.3f"),
               num(r["enc_s"], "%.2f"), num(r["dec_s"], "%.2f"), num(r["total_s"], "%.2f"),
               num(r["best_ref"]), num(r["vs_best_ref"], "%.3f"), r["status"],
               r["error"]))


HEADER = ("%-44s %8s %8s %6s %7s %7s %7s %8s %6s  %s"
          % ("file", "size", "ours", "bpb", "enc s", "dec s", "total", "best ref",
             "vs ref", "status"))


def summarize(rows):
    """Lines of text: totals per category, and every problem found."""
    out = []
    cats = {}
    for r in rows:
        cats.setdefault(r["category"], []).append(r)
    out.append("%-18s %5s %10s %10s %10s %7s %8s %8s"
               % ("category", "files", "original", "ours", "best ref", "ours/ref",
                  "max s", "problems"))
    for cat in sorted(cats) + ["ALL"]:
        rs = rows if cat == "ALL" else cats[cat]
        done = [r for r in rs if r["compressed"] != ""]
        orig = sum(r["size"] for r in done)
        ours = sum(r["compressed"] for r in done)
        ref = sum(r["best_ref"] for r in done if r["best_ref"] != "")
        tmax = max([r["total_s"] for r in rs if r["total_s"] != ""] or [0])
        bad = sum(1 for r in rs if r["status"] != "OK")
        out.append("%-18s %5d %10d %10d %10s %7s %8.2f %8d"
                   % (cat, len(rs), orig, ours, ref or "-",
                      ("%.3f" % (ours / ref)) if ref else "-", tmax, bad))
    problems = [r for r in rows if r["status"] != "OK"]
    out.append("")
    if problems:
        out.append("PROBLEMS (%d):" % len(problems))
        for r in problems:
            out.append("  %-48s %-22s %s" % (r["file"], r["status"], r["error"]))
    else:
        out.append("No problems: every file round-tripped within the time limits.")
    return out


def write_md(path, rows, summary, meta):
    with open(path, "w", encoding="utf-8") as f:
        f.write("# Benchmark results\n\n%s\n\n```\n%s\n```\n\n" % (meta, "\n".join(summary)))
        cols = ["file", "size", "compressed", "bpb", "enc_s", "dec_s", "total_s",
                "zlib", "bz2", "lzma", "vs_best_ref", "status"]
        f.write("| " + " | ".join(cols) + " |\n|" + "---|" * len(cols) + "\n")
        for r in rows:
            f.write("| " + " | ".join(str(r[c]) for c in cols) + " |\n")


def main(argv=None):
    ap = argparse.ArgumentParser(description="Benchmark encode/decode on general files.")
    ap.add_argument("paths", nargs="*", help="folders or files (default data/corpus)")
    ap.add_argument("--filter", help="only files whose path contains this text")
    ap.add_argument("--max-size", type=int, help="skip files bigger than this many bytes")
    ap.add_argument("--timeout", type=float, default=600.0,
                    help="seconds allowed per encode and per decode (default 600)")
    ap.add_argument("--jobs", type=int, default=1,
                    help="files run in parallel (default 1; more skews the times)")
    ap.add_argument("--samples", action="store_true", help="also run data/Samp1..4.bin")
    ap.add_argument("--no-ref", action="store_true", help="skip zlib/bz2/lzma reference")
    ap.add_argument("--csv", help="write all results to this CSV file")
    ap.add_argument("--md", help="write a Markdown report to this file")
    args = ap.parse_args(argv)

    root = os.path.abspath(args.paths[0]) if len(args.paths) == 1 and \
        os.path.isdir(args.paths[0]) else DEFAULT_DIR
    files = collect([os.path.abspath(p) for p in args.paths] or [DEFAULT_DIR],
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
        r = bench_file(path, root, args.timeout, not args.no_ref)
        print(_fmt_row(r), flush=True)
        return r

    if args.jobs > 1:
        with ThreadPoolExecutor(args.jobs) as pool:
            rows = list(pool.map(run, files))
    else:
        rows = [run(p) for p in files]
    rows.sort(key=lambda r: r["file"])
    summary = summarize(rows)
    print("")
    print("\n".join(summary))
    print("wall time %.1f s" % (time.time() - started))
    if args.csv:
        with open(args.csv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
    if args.md:
        write_md(args.md, rows, summary, meta)
    return 0 if all(r["status"].startswith("OK") and "GREW" not in r["status"]
                    for r in rows) else 2


# Entry point
if __name__ == "__main__":
    sys.exit(main())
