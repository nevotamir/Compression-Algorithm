"""
Author: Nevo Tamir & other contributers in the future
Date:   08/12/2026

Description:
    Compress every sample in data/ (or the files given as arguments), check
    the round trip, and print size, plan and encode/decode time per file.
    With --lengths, also write lengths.txt ("a,b,c,d") for the submission.
    Run with:  uv run python scripts/report_sizes.py [--lengths] [files...]
"""

# ---- Imports ---- #

import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

from decode import decode  # noqa: E402
from encode import encode  # noqa: E402


# ---- Constants ---- #

DEFAULT_FILES = [os.path.join(ROOT, "data", "Samp%d.bin" % i) for i in range(1, 5)]


# ---- Classes ---- #


# ---- Functions ---- #

def main(argv):
    write_lengths = "--lengths" in argv
    files = [a for a in argv if not a.startswith("--")] or DEFAULT_FILES
    sizes = []
    total_in = total_out = 0
    for path in files:
        with open(path, "rb") as f:
            data = f.read()
        notes = []
        t0 = time.time()
        enc = encode(data, log=notes.append)
        t1 = time.time()
        ok = decode(enc) == data
        t2 = time.time()
        sizes.append(len(enc))
        total_in += len(data)
        total_out += len(enc)
        print("%-10s %7d -> %7d  (%5.2f bpc)  enc %.2fs dec %.2fs total %.2fs  %s"
              % (os.path.basename(path), len(data), len(enc),
                 8.0 * len(enc) / max(1, len(data)), t1 - t0, t2 - t1, t2 - t0,
                 "OK" if ok else "ROUND-TRIP FAILED"))
        print("           " + notes[-1])
    print("total      %7d -> %7d" % (total_in, total_out))
    if write_lengths:
        with open(os.path.join(ROOT, "lengths.txt"), "w") as f:
            f.write(",".join(str(s) for s in sizes))
        print("wrote lengths.txt")


if __name__ == "__main__":
    main(sys.argv[1:])
