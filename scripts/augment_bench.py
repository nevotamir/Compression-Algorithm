"""
Author: Nevo Tamir & other contributers in the future
Date:   17/12/2026

Description:
    Round-trip benchmark on the augmented dataset (tests/augment_dataset.py).

    For every item it encodes, decodes and checks decode(encode(x)) == x, and
    reports the original and compressed size, the ratio and the encode and
    decode times. An item fails when:
        - encode or decode raises, or decode returns other bytes (ROUNDTRIP)
        - encode + decode takes longer than the time limit (SLOW). The limit
          is 5 s for inputs up to 66 KB, the course rule, and grows in
          proportion to the size above that (a 1 MiB input gets about 80 s),
          because the coder's cost is linear in the input length.
        - a step gets no answer within the hard timeout (HANG)
    It also flags items that grew by more than the raw fallback's few bytes
    (GREW).

    Encode and decode each run in their own worker process, so the decoder
    never sees the encoder's state (as on the grader) and a hang can be
    killed.

    Run:
        uv run python scripts/augment_bench.py                # everything
        uv run python scripts/augment_bench.py --no-large     # skip the 1 MiB items
        uv run python scripts/augment_bench.py --group jpeg --group edge
        uv run python scripts/augment_bench.py --csv out.csv --dump data/augmented
    Exit status is 1 if any item failed.
"""

# ---- Imports ---- #

import argparse
import csv
import multiprocessing
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "tests"))
sys.path.insert(0, os.path.join(ROOT, "src"))

from augment_dataset import build_dataset, load_samples  # noqa: E402


# ---- Constants ---- #

DATA_DIR = os.path.join(ROOT, "data")
BASE_LIMIT_S = 5.0
BASE_SIZE = 66 * 1000          # the course rule: 5 s for a 66 KB file
GROWTH_ALLOWED = 8             # raw fallback header bytes
HANG_FACTOR = 4                # hard timeout = HANG_FACTOR * time limit


# ---- Classes ---- #

class Worker:
    """One spawn-started process that runs encode or decode on request and
    can be killed and restarted when it hangs."""

    def __init__(self, func_name):
        self.func_name = func_name
        self.ctx = multiprocessing.get_context("spawn")
        self.pool = None
        self.start()

    def start(self):
        self.pool = self.ctx.Pool(1)

    def run(self, data, timeout):
        """(result, seconds, error) for one call."""
        job = self.pool.apply_async(_call, (self.func_name, data))
        try:
            return job.get(timeout)
        except multiprocessing.TimeoutError:
            self.pool.terminate()
            self.start()
            return None, timeout, "HANG"

    def close(self):
        self.pool.terminate()


# ---- Functions ---- #

def _call(func_name, data):
    """Runs inside a worker: import the codec and time one call."""
    if func_name == "encode":
        from encode import encode as func
    else:
        from decode import decode as func
    t0 = time.perf_counter()
    try:
        out = func(data)
    except Exception as exc:  # report, do not crash the benchmark
        return None, time.perf_counter() - t0, "%s: %s" % (type(exc).__name__, exc)
    return out, time.perf_counter() - t0, None


def time_limit(n):
    """Allowed encode + decode seconds for an input of ``n`` bytes."""
    return BASE_LIMIT_S * max(1.0, n / BASE_SIZE)


def run_item(name, group, data, enc_worker, dec_worker):
    limit = time_limit(len(data))
    row = {"name": name, "group": group, "size": len(data), "encoded": "",
           "ratio": "", "enc_s": "", "dec_s": "", "limit_s": round(limit, 1),
           "status": "OK", "detail": ""}
    enc, t_enc, err = enc_worker.run(data, HANG_FACTOR * limit)
    row["enc_s"] = round(t_enc, 3)
    if err:
        row["status"] = "HANG" if err == "HANG" else "ROUNDTRIP"
        row["detail"] = "encode: " + err
        return row
    row["encoded"] = len(enc)
    row["ratio"] = round(len(enc) / len(data), 4) if data else ""
    dec, t_dec, err = dec_worker.run(enc, HANG_FACTOR * limit)
    row["dec_s"] = round(t_dec, 3)
    if err:
        row["status"] = "HANG" if err == "HANG" else "ROUNDTRIP"
        row["detail"] = "decode: " + err
    elif dec != data:
        row["status"] = "ROUNDTRIP"
        row["detail"] = _first_difference(data, dec)
    elif t_enc + t_dec > limit:
        row["status"] = "SLOW"
        row["detail"] = "%.2f s > %.1f s" % (t_enc + t_dec, limit)
    elif len(enc) > len(data) + GROWTH_ALLOWED:
        row["status"] = "GREW"
        row["detail"] = "+%d bytes" % (len(enc) - len(data))
    return row


def _first_difference(want, got):
    if len(want) != len(got):
        return "length %d, expected %d" % (len(got), len(want))
    pos = next(i for i in range(len(want)) if want[i] != got[i])
    return "first difference at byte %d" % pos


def print_summary(rows):
    groups = {}
    for r in rows:
        g = groups.setdefault(r["group"], {"n": 0, "fail": 0, "orig": 0, "enc": 0, "t": 0.0})
        g["n"] += 1
        g["fail"] += r["status"] != "OK"
        if r["encoded"] != "":
            g["orig"] += r["size"]
            g["enc"] += r["encoded"]
        g["t"] = max(g["t"], (r["enc_s"] or 0) + (r["dec_s"] or 0))
    print()
    print("%-10s %5s %5s %12s %12s %7s %9s" % ("group", "items", "fail", "original", "compressed",
                                             "ratio", "worst s"))
    for name, g in groups.items():
        ratio = g["enc"] / g["orig"] if g["orig"] else 0
        print("%-10s %5d %5d %12d %12d %7.3f %9.2f" % (name, g["n"], g["fail"], g["orig"],
                                                      g["enc"], ratio, g["t"]))
    failed = [r for r in rows if r["status"] != "OK"]
    print("\n%d items, %d failed" % (len(rows), len(failed)))
    for r in failed:
        print("  %-9s %-40s %s" % (r["status"], r["name"], r["detail"]))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[1].strip())
    ap.add_argument("--data", default=DATA_DIR, help="folder with Samp1..4.bin")
    ap.add_argument("--group", action="append", help="only these groups (repeatable)")
    ap.add_argument("--match", help="only items whose name contains this text")
    ap.add_argument("--max-size", type=int, default=None, help="skip items larger than this")
    ap.add_argument("--no-large", action="store_true", help="skip the 'large' group")
    ap.add_argument("--seed", type=int, default=None, help="dataset seed (default fixed)")
    ap.add_argument("--csv", help="write one row per item to this CSV file")
    ap.add_argument("--dump", help="also write every item to this folder (for inspection)")
    ap.add_argument("--list", action="store_true", help="list the items and exit")
    args = ap.parse_args(argv)

    samples = load_samples(args.data)
    if not samples:
        print("no samples in %s (copy Samp1..4.bin there)" % args.data)
        return 2
    kwargs = {"include_large": not args.no_large}
    if args.seed is not None:
        kwargs["seed"] = args.seed
    items = build_dataset(samples, **kwargs)
    if args.group:
        items = [it for it in items if it[1] in args.group]
    if args.match:
        items = [it for it in items if args.match in it[0]]
    if args.max_size is not None:
        items = [it for it in items if len(it[2]) <= args.max_size]

    if args.dump:
        os.makedirs(args.dump, exist_ok=True)
        for name, group, data in items:
            with open(os.path.join(args.dump, "%s__%s.bin" % (group, name)), "wb") as f:
                f.write(data)
    if args.list:
        for name, group, data in items:
            print("%-10s %-40s %8d" % (group, name, len(data)))
        print("%d items, %d bytes" % (len(items), sum(len(d) for _, _, d in items)))
        return 0

    enc_worker, dec_worker = Worker("encode"), Worker("decode")
    rows = []
    print("%-10s %-40s %8s %8s %7s %7s %7s  %s" % ("group", "item", "size", "encoded", "ratio",
                                                   "enc s", "dec s", "status"))
    try:
        for name, group, data in items:
            r = run_item(name, group, data, enc_worker, dec_worker)
            rows.append(r)
            print("%-10s %-40s %8d %8s %7s %7s %7s  %s %s" % (
                group, name[:40], r["size"], r["encoded"], r["ratio"], r["enc_s"], r["dec_s"],
                r["status"] if r["status"] != "OK" else "ok", r["detail"]), flush=True)
    finally:
        enc_worker.close()
        dec_worker.close()

    print_summary(rows)
    if args.csv:
        with open(args.csv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
    return 1 if any(r["status"] != "OK" for r in rows) else 0


if __name__ == "__main__":
    sys.exit(main())
