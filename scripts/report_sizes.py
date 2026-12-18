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
    files = [arg for arg in argv if not arg.startswith("--")] or DEFAULT_FILES
    sizes = []
    total_in = total_out = 0
    for path in files:
        with open(path, "rb") as file:
            data = file.read()
        notes = []
        start = time.time()
        encoded = encode(data, log=notes.append)
        encoded_at = time.time()
        ok = decode(encoded) == data
        decoded_at = time.time()
        sizes.append(len(encoded))
        total_in += len(data)
        total_out += len(encoded)
        print("%-10s %7d -> %7d  (%5.2f bpc)  enc %.2fs dec %.2fs total %.2fs  %s"
              % (os.path.basename(path), len(data), len(encoded),
                 8.0 * len(encoded) / max(1, len(data)), encoded_at - start,
                 decoded_at - encoded_at, decoded_at - start,
                 "OK" if ok else "ROUND-TRIP FAILED"))
        print("           " + notes[-1])
    print("total      %7d -> %7d" % (total_in, total_out))
    if write_lengths:
        with open(os.path.join(ROOT, "lengths.txt"), "w") as file:
            file.write(",".join(str(size) for size in sizes))
        print("wrote lengths.txt")


if __name__ == "__main__":
    main(sys.argv[1:])
