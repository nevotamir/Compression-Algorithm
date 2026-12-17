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

    def __init__(self, encode_wall, decode_wall, encode_cpu, decode_cpu, ok, startup=0.0):
        self.encode_wall = encode_wall
        self.decode_wall = decode_wall
        self.encode_cpu = encode_cpu
        self.decode_cpu = decode_cpu
        self.ok = ok
        self.startup = startup  # fresh mode: start-up + import of both children

    @property
    def total(self):
        return self.encode_wall + self.decode_wall

    @property
    def cpu(self):
        return self.encode_cpu + self.decode_cpu


# ---- Functions ---- #

def summary(values):
    """min, median, mean, max, stdev of a list of floats (stdev 0 for one value)."""
    stdev = statistics.stdev(values) if len(values) > 1 else 0.0
    return (min(values), statistics.median(values), statistics.mean(values), max(values), stdev)


def run_in_process(data):
    """One round trip in this process."""
    sys.path.insert(0, SRC)
    from decode import decode
    from encode import encode
    wall_start, cpu_start = time.perf_counter(), time.process_time()
    encoded = encode(data)
    wall_encoded, cpu_encoded = time.perf_counter(), time.process_time()
    out = decode(encoded)
    wall_decoded, cpu_decoded = time.perf_counter(), time.process_time()
    return Run(wall_encoded - wall_start, wall_decoded - wall_encoded,
               cpu_encoded - cpu_start, cpu_decoded - cpu_encoded, out == data)


def worker(direction, src_path, dst_path):
    """Child process: encode or decode one file, print its wall and CPU seconds."""
    sys.path.insert(0, SRC)
    if direction == "encode":
        from encode import encode as function
    else:
        from decode import decode as function
    with open(src_path, "rb") as file:
        data = file.read()
    wall_start, cpu_start = time.perf_counter(), time.process_time()
    out = function(data)
    wall_end, cpu_end = time.perf_counter(), time.process_time()
    with open(dst_path, "wb") as file:
        file.write(out)
    print("%.6f %.6f" % (wall_end - wall_start, cpu_end - cpu_start))
    return 0


def spawn(direction, src_path, dst_path):
    """Run worker() in a new interpreter; return (wall, cpu, startup) seconds."""
    start = time.perf_counter()
    result = subprocess.run([sys.executable, os.path.abspath(__file__), "--worker",
                          direction, src_path, dst_path],
                         stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                         universal_newlines=True)
    elapsed = time.perf_counter() - start
    if result.returncode != 0:
        raise RuntimeError("%s child failed:\n%s" % (direction, result.stderr))
    wall, cpu = (float(value) for value in result.stdout.split()[-2:])
    # Interpreter start-up + imports + file I/O: everything but the call itself.
    return wall, cpu, max(0.0, elapsed - wall)


def run_fresh(path, temp_dir):
    """One round trip with encode and decode each in a fresh process."""
    encoded_path = os.path.join(temp_dir, "enc.bin")
    decoded_path = os.path.join(temp_dir, "dec.bin")
    encode_wall, encode_cpu, encode_startup = spawn("encode", path, encoded_path)
    decode_wall, decode_cpu, decode_startup = spawn("decode", encoded_path, decoded_path)
    with open(path, "rb") as original, open(decoded_path, "rb") as decoded:
        ok = original.read() == decoded.read()
    return Run(encode_wall, decode_wall, encode_cpu, decode_cpu, ok,
               startup=encode_startup + decode_startup)


def format_stats(values):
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
        arg = argv[i]
        if arg in ("-n", "--repeat"):
            runs = int(argv[i + 1])
            i += 1
        elif arg == "--csv":
            csv_path = argv[i + 1]
            i += 1
        elif not arg.startswith("-"):
            files.append(arg)
        i += 1
    files = files or [path for path in DEFAULT_FILES if os.path.exists(path)]
    if not files:
        print("no sample files found in %s" % os.path.join(ROOT, "data"))
        return 1

    print("Python %s on %s, %d runs per file, %s"
          % (sys.version.split()[0], sys.platform, runs,
             "fresh process per encode/decode" if fresh else "in-process"))
    print("times in seconds; total = encode + decode wall time\n")
    print("%-10s %-6s %6s %6s %6s %6s %6s" % ("file", "", "min", "median", "mean", "max", "stdev"))
    temp_dir = tempfile.mkdtemp(prefix="runtime_loop_") if fresh else None
    worst = (0.0, "")
    failed = False
    table = []  # CSV rows
    try:
        for path in files:
            name = os.path.basename(path)
            with open(path, "rb") as file:
                data = file.read()
            results = []
            for _ in range(runs):
                run = run_fresh(path, temp_dir) if fresh else run_in_process(data)
                results.append(run)
                table.append([name, len(results), "fresh" if fresh else "in-process",
                              "%.4f" % run.encode_wall, "%.4f" % run.decode_wall,
                              "%.4f" % run.total,
                              "%.4f" % run.cpu, "%.4f" % run.startup, int(run.ok)])
                failed = failed or not run.ok
            rows = [("encode", [run.encode_wall for run in results]),
                    ("decode", [run.decode_wall for run in results]),
                    ("total", [run.total for run in results]),
                    ("cpu", [run.cpu for run in results])]
            if fresh:
                rows.append(("start", [run.startup for run in results]))
            for index, (label, values) in enumerate(rows):
                print("%-10s %-6s %s" % (name if index == 0 else "", label, format_stats(values)))
            if show_runs:
                print("%-10s runs   %s" % ("", " ".join("%.2f" % run.total for run in results)))
            bad = [run for run in results if not run.ok]
            if bad:
                print("%-10s ROUND-TRIP FAILED on %d of %d runs" % ("", len(bad), runs))
            top = max(run.total for run in results)
            if top > worst[0]:
                worst = (top, name)
            print("")
    finally:
        if temp_dir:
            shutil.rmtree(temp_dir, ignore_errors=True)

    if csv_path:
        with open(csv_path, "w", newline="") as file:
            writer = csv.writer(file)
            writer.writerow(["file", "run", "mode", "encode_s", "decode_s", "total_s",
                        "cpu_s", "startup_s", "ok"])
            writer.writerows(table)

    over = worst[0] >= TIME_LIMIT
    failed = failed or over
    print("worst run: %.2fs on %s, %.0f%% of the %.0f s limit (%s)"
          % (worst[0], worst[1], 100.0 * worst[0] / TIME_LIMIT, TIME_LIMIT,
             "FAIL" if failed else "OK"))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
