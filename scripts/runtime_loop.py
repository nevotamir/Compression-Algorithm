"""
Author: Nevo Tamir & other contributers in the future
Date:   17/12/2026

Description:
    Measure how much encode + decode runtime varies between runs. Repeats the
    round trip of each sample in data/ (or the files given) N times and prints
    min / median / mean / max / stdev per file, plus the worst run against the
    course's 5 s limit.

    Two modes:
      in-process (default)  all runs in this Python process, back to back.
      --fresh               every encode and every decode runs in its own new
                            Python process, as the grader does for decode. The
                            time is measured inside the child (around the
                            encode()/decode() call, imports excluded); the
                            child's start-up plus import time is shown apart.

    Next to wall time it records CPU time of the process. If wall is well
    above CPU on a run, the machine was busy or throttled (other programs,
    battery saver, thermal limits), not the codec doing more work: the codec
    is deterministic, so its CPU work is the same every run.

    Run with:
        uv run python scripts/runtime_loop.py [-n N] [--fresh] [--runs] [--csv F] [files...]
      -n N     runs per file (default 10)
      --fresh  new process per encode and per decode (works on Windows)
      --runs   also print every run's times
      --csv F  also write every run to CSV file F (for plotting)
    Exit code 1 if any run fails the round trip or reaches the 5 s limit.
    Stdlib only; Python 3.8 compatible.
"""

# ---- Imports ---- #

import csv
import os
import shutil
import statistics
import subprocess
import sys
import tempfile
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, "src")


# ---- Constants ---- #

TIME_LIMIT = 5.0  # course limit for encode + decode of a ~66 KB file, seconds
DEFAULT_RUNS = 10
DEFAULT_FILES = [os.path.join(ROOT, "data", "Samp%d.bin" % i) for i in range(1, 5)]


# ---- Classes ---- #

class Run(object):
    """Times of one encode + decode round trip, in seconds."""

    def __init__(self, enc_wall, dec_wall, enc_cpu, dec_cpu, ok, startup=0.0):
        self.enc_wall = enc_wall
        self.dec_wall = dec_wall
        self.enc_cpu = enc_cpu
        self.dec_cpu = dec_cpu
        self.ok = ok
        self.startup = startup  # fresh mode: start-up + import of both children

    @property
    def total(self):
        return self.enc_wall + self.dec_wall

    @property
    def cpu(self):
        return self.enc_cpu + self.dec_cpu


# ---- Functions ---- #

def summary(values):
    """min, median, mean, max, stdev of a list of floats (stdev 0 for one value)."""
    sd = statistics.stdev(values) if len(values) > 1 else 0.0
    return (min(values), statistics.median(values), statistics.mean(values), max(values), sd)


def run_in_process(data):
    """One round trip in this process."""
    sys.path.insert(0, SRC)
    from decode import decode
    from encode import encode
    w0, c0 = time.perf_counter(), time.process_time()
    enc = encode(data)
    w1, c1 = time.perf_counter(), time.process_time()
    out = decode(enc)
    w2, c2 = time.perf_counter(), time.process_time()
    return Run(w1 - w0, w2 - w1, c1 - c0, c2 - c1, out == data)


def worker(direction, src_path, dst_path):
    """Child process: encode or decode one file, print its wall and CPU seconds."""
    sys.path.insert(0, SRC)
    if direction == "encode":
        from encode import encode as fn
    else:
        from decode import decode as fn
    with open(src_path, "rb") as f:
        data = f.read()
    w0, c0 = time.perf_counter(), time.process_time()
    out = fn(data)
    w1, c1 = time.perf_counter(), time.process_time()
    with open(dst_path, "wb") as f:
        f.write(out)
    print("%.6f %.6f" % (w1 - w0, c1 - c0))
    return 0


def spawn(direction, src_path, dst_path):
    """Run worker() in a new interpreter; return (wall, cpu, startup) seconds."""
    t0 = time.perf_counter()
    res = subprocess.run([sys.executable, os.path.abspath(__file__), "--worker",
                          direction, src_path, dst_path],
                         stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                         universal_newlines=True)
    elapsed = time.perf_counter() - t0
    if res.returncode != 0:
        raise RuntimeError("%s child failed:\n%s" % (direction, res.stderr))
    wall, cpu = (float(x) for x in res.stdout.split()[-2:])
    # Interpreter start-up + imports + file I/O: everything but the call itself.
    return wall, cpu, max(0.0, elapsed - wall)


def run_fresh(path, tmp):
    """One round trip with encode and decode each in a fresh process."""
    enc_path = os.path.join(tmp, "enc.bin")
    dec_path = os.path.join(tmp, "dec.bin")
    ew, ec, es = spawn("encode", path, enc_path)
    dw, dc, ds = spawn("decode", enc_path, dec_path)
    with open(path, "rb") as f, open(dec_path, "rb") as g:
        ok = f.read() == g.read()
    return Run(ew, dw, ec, dc, ok, startup=es + ds)


def fmt_stats(values):
    return "%6.2f %6.2f %6.2f %6.2f %6.3f" % summary(values)


def main(argv):
    if argv[:1] == ["--worker"]:
        return worker(*argv[1:4])
    runs = DEFAULT_RUNS
    fresh = "--fresh" in argv
    show_runs = "--runs" in argv
    csv_path = None
    files = []
    i = 0
    while i < len(argv):
        a = argv[i]
        if a in ("-n", "--repeat"):
            runs = int(argv[i + 1])
            i += 1
        elif a == "--csv":
            csv_path = argv[i + 1]
            i += 1
        elif not a.startswith("-"):
            files.append(a)
        i += 1
    files = files or [p for p in DEFAULT_FILES if os.path.exists(p)]
    if not files:
        print("no sample files found in %s" % os.path.join(ROOT, "data"))
        return 1

    print("Python %s on %s, %d runs per file, %s"
          % (sys.version.split()[0], sys.platform, runs,
             "fresh process per encode/decode" if fresh else "in-process"))
    print("times in seconds; total = encode + decode wall time\n")
    print("%-10s %-6s %6s %6s %6s %6s %6s" % ("file", "", "min", "median", "mean", "max", "stdev"))
    tmp = tempfile.mkdtemp(prefix="runtime_loop_") if fresh else None
    worst = (0.0, "")
    failed = False
    table = []  # CSV rows
    try:
        for path in files:
            name = os.path.basename(path)
            with open(path, "rb") as f:
                data = f.read()
            results = []
            for _ in range(runs):
                r = run_fresh(path, tmp) if fresh else run_in_process(data)
                results.append(r)
                table.append([name, len(results), "fresh" if fresh else "in-process",
                              "%.4f" % r.enc_wall, "%.4f" % r.dec_wall, "%.4f" % r.total,
                              "%.4f" % r.cpu, "%.4f" % r.startup, int(r.ok)])
                failed = failed or not r.ok
            rows = [("encode", [r.enc_wall for r in results]),
                    ("decode", [r.dec_wall for r in results]),
                    ("total", [r.total for r in results]),
                    ("cpu", [r.cpu for r in results])]
            if fresh:
                rows.append(("start", [r.startup for r in results]))
            for k, (label, vals) in enumerate(rows):
                print("%-10s %-6s %s" % (name if k == 0 else "", label, fmt_stats(vals)))
            if show_runs:
                print("%-10s runs   %s" % ("", " ".join("%.2f" % r.total for r in results)))
            bad = [r for r in results if not r.ok]
            if bad:
                print("%-10s ROUND-TRIP FAILED on %d of %d runs" % ("", len(bad), runs))
            top = max(r.total for r in results)
            if top > worst[0]:
                worst = (top, name)
            print("")
    finally:
        if tmp:
            shutil.rmtree(tmp, ignore_errors=True)

    if csv_path:
        with open(csv_path, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["file", "run", "mode", "encode_s", "decode_s", "total_s",
                        "cpu_s", "startup_s", "ok"])
            w.writerows(table)

    over = worst[0] >= TIME_LIMIT
    failed = failed or over
    print("worst run: %.2fs on %s, %.0f%% of the %.0f s limit (%s)"
          % (worst[0], worst[1], 100.0 * worst[0] / TIME_LIMIT, TIME_LIMIT,
             "FAIL" if failed else "OK"))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
