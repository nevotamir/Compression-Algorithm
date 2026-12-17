"""
Author: Nevo Tamir & other contributers in the future
Date:   08/12/2026

Description:
    Bitwise context-mixing codec (a small, pure-Python relative of lpaq).

    How it works, per bit of every byte:
      1. Each *context* (for example "the previous 2 bytes") selects a slot in its
         own table. The slot holds an adaptive probability that the next bit is 1.
      2. A *mixer* combines all those probabilities in the logistic domain with
         learned weights (one weight set per partial-byte state).
      3. Optional APM (adaptive probability map, also called SSE): a table
         indexed by the partial byte (and optionally the previous byte) and by
         the mixed probability's bucket maps it to a corrected probability,
         learned from what actually happened; final p = (p + 3 * apm) / 4.
      4. The binary arithmetic coder codes the bit with the final probability.
      5. Every table slot, mixer weight and APM cell is updated with the real bit.
    The decoder runs the identical model, so it sees identical probabilities.

    A context is a list of *atoms*; the atom values are hashed together:
      (ORDER, k)  the previous k bytes
      (BYTE, d)   the single byte d positions back (d=512: pixel above in a
                  512-wide image; d=2: same lane of the previous 16-bit word)
      (POS, m)    the position modulo m (which byte of a record we are in)
      (WORD, 0)   hash of the letters of the current word (text)
      (GRAD, w)   clamp(W + N - NW) for an image of width w (gradient predictor)
      (AVG, w)    (W + N) // 2 for an image of width w
      (MATCH, m)  match model: the byte that followed the last occurrence of
                  the previous m bytes, plus how long the match has lasted
                  (long repeats such as wiki markup become nearly free)
      (QBYTE, a)  byte d = a >> 3 positions back, shifted right by a & 7 bits
                  (a coarse version, so pairs of them do not dilute the stats)
      (MEAN, a)   4 x mean of the last a >> 8 bytes, a & 255 apart (the local
                  level of a slowly varying signal)
    The analyzer chooses the context list per file; the list is stored in the
    header, so the decoder builds the same model.

    Speed: the steps above are not run as a generic loop. For the chosen
    context list, build_kernel writes the Python source of one function with
    the loops over contexts and over the 8 bits of a byte unrolled and the
    context hashes and arithmetic coder inlined, and compiles it with exec at
    run time (nothing is cached on disk). Counter tables are compact
    array('i') buffers instead of lists. Output is bit-identical to the
    straightforward loop kept in tests/test_cm_kernel.py.
"""

# ---- Imports ---- #

from array import array
from itertools import chain, repeat

from bitio import read_varint, write_varint
from codec_base import Codec
from rangecoder import BinaryDecoder, BinaryEncoder


# ---- Constants ---- #

# Context atom kinds (stored in the header, so never renumber them).
ORDER, BYTE, POS, WORD, GRAD, AVG, MATCH, QBYTE, MEAN, TICK = range(10)
ATOM_NAMES = ("ORDER", "BYTE", "POS", "WORD", "GRAD", "AVG", "MATCH", "QBYTE", "MEAN",
              "TICK")

# Interpolation points of squash(d) = 4096 / (1 + e^(-d/256)), as in lpaq1.
# Integer only, so encoder and decoder agree on every platform.
SQUASH_POINTS = (1, 2, 3, 6, 10, 16, 27, 45, 73, 120, 194, 310, 488, 747, 1101,
                 1546, 2047, 2549, 2994, 3348, 3607, 3785, 3901, 3975, 4022,
                 4050, 4068, 4079, 4085, 4089, 4092, 4093, 4094)

# Adaptive learning rate for the table counters: the n-th update moves the
# probability by 1/(n + 1.5) of the error, so new contexts learn fast.
RATE = [int(65536 / (n + 1.5)) for n in range(64)]

MASK64 = (1 << 64) - 1
HASH_MUL = 0x9E3779B97F4A7C15

_TABLE_CACHE = []  # [stretch, squash] once built


# ---- Classes ---- #

class ContextMixCodec(Codec):
    codec_id = 1

    def __init__(self, contexts, table_bits=22, limit=30, lr=6, apm=0):
        # contexts: list of contexts, each a list of (kind, arg) atoms
        self.contexts = [tuple(tuple(a) for a in c) for c in contexts]
        self.table_bits = table_bits
        self.limit = limit  # max counter count (caps adaptation slowness)
        self.lr = lr        # mixer learning rate
        self.apm = apm      # 0: no APM stage, else rate | (context order << 4)

    # ---- header ------------------------------------------------------------
    def write_params(self, out):
        write_varint(out, self.table_bits)
        write_varint(out, self.limit)
        write_varint(out, self.lr)
        write_varint(out, len(self.contexts))
        for ctx in self.contexts:
            write_varint(out, len(ctx))
            for kind, arg in ctx:
                write_varint(out, kind)
                write_varint(out, arg)
        write_varint(out, self.apm)

    @classmethod
    def read_params(cls, buf, pos):
        table_bits, pos = read_varint(buf, pos)
        limit, pos = read_varint(buf, pos)
        lr, pos = read_varint(buf, pos)
        nctx, pos = read_varint(buf, pos)
        contexts = []
        for _ in range(nctx):
            natoms, pos = read_varint(buf, pos)
            ctx = []
            for _ in range(natoms):
                kind, pos = read_varint(buf, pos)
                arg, pos = read_varint(buf, pos)
                ctx.append((kind, arg))
            contexts.append(ctx)
        apm, pos = read_varint(buf, pos)
        return cls(contexts, table_bits, limit, lr, apm), pos

    def describe(self):
        return " ".join(
            "+".join("%s%d" % (ATOM_NAMES[k], a) for k, a in c) or "ORDER0"
            for c in self.contexts)

    # ---- coding ------------------------------------------------------------
    def encode(self, data):
        enc = BinaryEncoder()
        self._run(bytearray(data), len(data), enc, None)
        return enc.finish()

    def decode(self, payload, n):
        dec = BinaryDecoder(payload)
        hist = bytearray(n)
        self._run(hist, n, None, dec)
        return bytes(hist)

    def _run(self, hist, n, enc, dec):
        """Code (enc) or decode (dec) n bytes through a generated kernel."""
        nc = len(self.contexts)
        mask = (1 << self.table_bits) - 1
        stretch, squash = logistic_tables()
        # Each slot: 16-bit probability << 6 | 6-bit update count.
        tables = [array('i', [2048 << 10]) * (mask + 1) for _ in range(nc)]
        weights = [[(1 << 16) * 3 // 10] * nc for _ in range(256)]
        apm_table = None
        if self.apm:
            row = array('i', [squash[min(4095, (j - 16) * 128 + 2048)] * 16
                              for j in range(33)])
            apm_table = row * (256 * 256 if self.apm >> 4 else 256)
        # Per-c0 part of the slot index, already masked:
        # (h + c0 * K) & mask == ((h & mask) + ((c0 * K) & mask)) & mask.
        cmul = [(c0 * 0x9E3779B1) & mask for c0 in range(256)]
        # Counter count after one more update, as an increment (0 or 1).
        inc = [1 if cnt < self.limit else 0 for cnt in range(64)]
        kernel = build_kernel(self.contexts, enc is not None, self.apm)
        args = (hist, n, tables, weights, stretch, squash, cmul, RATE, inc,
                self.lr, mask, apm_table)
        if enc is not None:
            x1, x2 = kernel(*args, enc.x1, enc.x2, enc.out)
            enc.x1, enc.x2 = x1, x2
        else:
            kernel(*args, dec.x, dec.buf, dec.pos)


# ---- Functions ---- #

def squash_int(d):
    """4096 / (1 + e^(-d/256)) for d in [-2047, 2047], piecewise linear."""
    if d > 2047:
        return 4095
    if d < -2047:
        return 1
    w = d & 127
    i = (d >> 7) + 16
    return (SQUASH_POINTS[i] * (128 - w) + SQUASH_POINTS[i + 1] * w + 64) >> 7


def build_squash_table():
    """SQUASH[d + 2048] for d in [-2048, 2047], clamped to [1, 4095]."""
    return [max(1, min(4095, squash_int(d))) for d in range(-2048, 2048)]


def build_stretch_table():
    """STRETCH[p] = ln(p / (1 - p)) * 256 for 12-bit p (inverse of squash)."""
    table = [0] * 4096
    pi = 0
    for x in range(-2047, 2048):
        v = squash_int(x)
        for i in range(pi, v + 1):
            table[i] = x
        pi = v + 1
    for i in range(pi, 4096):
        table[i] = 2047
    return table


def logistic_tables():
    """Returns (stretch, squash), built once per process."""
    if not _TABLE_CACHE:
        _TABLE_CACHE.extend([build_stretch_table(), build_squash_table()])
    return _TABLE_CACHE[0], _TABLE_CACHE[1]


def _atom_code(kind, arg):
    """Statements that leave the value of one context atom in `v` (the value
    for the byte at position i). Same semantics as the reference model."""
    if kind == ORDER:
        if arg == 0:
            return ["v = 1"]
        if arg == 1:
            return ["v = hist[i - 1] + 256 if i else 1"]
        # The previous `arg` bytes as a little-endian number plus a length
        # marker; near the start only the bytes that exist are used.
        return ["if i >= %d:" % arg,
                "    v = int.from_bytes(hist[i - %d:i], 'little') + %d" % (arg, 1 << (8 * arg)),
                "else:",
                "    v = int.from_bytes(hist[0:i], 'little') + (1 << (8 * i))"]
    if kind == BYTE:
        if arg == 0:
            return ["v = hist[i]"]
        return ["v = hist[i - %d] if i >= %d else 256" % (arg, arg)]
    if kind == POS:
        return ["v = i %% %d" % arg]
    if kind == WORD:
        return ["v = word"]
    if kind == MATCH:
        return ["v = mv"]
    if kind == QBYTE:
        d, shift = arg >> 3, arg & 7
        return ["v = (hist[i - %d] >> %d) if i >= %d else 256" % (d, shift, d)]
    if kind == MEAN:
        # 4 x the mean of the last `count` bytes `stride` apart (a local level)
        stride, count = arg & 255, arg >> 8
        return ["v = (sum(hist[i - %d:i:%d]) << 2) // %d if i >= %d else 1024"
                % (stride * count, stride, count, stride * count)]
    if kind == TICK:
        return _tick_code(arg)
    if kind == GRAD or kind == AVG:
        lines = ["w_ = hist[i - 1] if i >= 1 else 0",
                 "n_ = hist[i - %d] if i >= %d else w_" % (arg, arg)]
        if kind == AVG:
            return lines + ["v = (w_ + n_) >> 1"]
        return lines + ["nw = hist[i - %d] if i > %d else n_" % (arg + 1, arg),
                        "v = w_ + n_ - nw",
                        "v = 0 if v < 0 else (255 if v > 255 else v)"]
    raise ValueError("unknown context atom %d" % kind)


def _tick_code(arg):
    """TICK atom for big-endian 16-bit records whose values sit near
    multiples of a period P (event times on a clock grid). Each previous
    value x is split as x = m * P + r with |r| <= P / 2. Two parts, chosen
    by ``arg >> 12``:
      0  the drift of r per period over the last K records (small r only),
         in 1/8 units, clamped to -8..8, combined with r of the last record
      1  the drift alone
      2  r of the last record alone (clamped to -20..20)
      3  m of the last 1 and 2 records (each clamped to 0..7) and the drift
    arg = P | K << 6 | part << 12 (P < 64, K < 64)."""
    period, count, part = arg & 63, (arg >> 6) & 63, arg >> 12
    half = period >> 1
    lines = ["i0 = i - (i & 1)",
             "x_ = (hist[i0 - 2] << 8 | hist[i0 - 1]) if i0 >= 2 else 0",
             "m_ = (x_ + %d) // %d" % (half, period),
             "r_ = x_ - m_ * %d" % period]
    if part == 4:
        # mean phase of the last K record boundaries relative to the current
        # one (phases within +-10 only), and r of the last record
        lines += ["acc = sd = nd = 0",
                  "for j_ in range(i0 - 2, (i0 - %d if i0 >= %d else 0) - 1, -2):" % (2 * count + 2, 2 * count + 2),
                  "    acc += hist[j_] << 8 | hist[j_ + 1]",
                  "    ph = (%d - acc) %% %d - %d" % (half, period, half),
                  "    if -10 <= ph <= 10:",
                  "        sd += ph",
                  "        nd += 1",
                  "d_ = (2 * sd + nd) // (2 * nd) if nd else 0",
                  "d_ = -6 if d_ < -6 else (6 if d_ > 6 else d_)",
                  "r_ = -6 if r_ < -6 else (6 if r_ > 6 else r_)",
                  "v = (d_ + 6) * 13 + r_ + 6"]
        return lines
    if part != 2:
        lines += ["sr = sm = 0",
                  "for j_ in range(i0 - %d if i0 >= %d else 0, i0, 2):" % (2 * count, 2 * count),
                  "    y_ = hist[j_] << 8 | hist[j_ + 1]",
                  "    k_ = (y_ + %d) // %d" % (half, period),
                  "    e_ = y_ - k_ * %d" % period,
                  "    if -8 <= e_ <= 8:",
                  "        sr += e_",
                  "        sm += k_",
                  "q_ = (sr * 8) // sm if sm else 0",
                  "q_ = -8 if q_ < -8 else (8 if q_ > 8 else q_)"]
    lines.append("r_ = -20 if r_ < -20 else (20 if r_ > 20 else r_)")
    if part == 0:
        lines.append("v = (q_ + 8) * 64 + r_ + 20")
    elif part == 1:
        lines.append("v = q_ + 8")
    elif part == 2:
        lines.append("v = r_ + 20")
    else:
        lines += ["x2_ = (hist[i0 - 4] << 8 | hist[i0 - 3]) if i0 >= 4 else 0",
                  "m2_ = (x2_ + %d) // %d" % (half, period),
                  "v = ((q_ + 8) * 8 + (m_ if m_ < 7 else 7)) * 8 + (m2_ if m2_ < 7 else 7)"]
    return lines


def _bit_code(nc, j, encoding, apm):
    """Statements that model and code bit j (7 = most significant) of the
    current byte, then update every counter and mixer weight."""
    ks = range(nc)
    L = ["ws = weights[c0]",
         "cm = cmul[c0]"]
    for k in ks:
        L += ["i%d = (H%d + cm) & mask" % (k, k),
              "v%d = t%d[i%d]" % (k, k, k),
              "s%d = stretch[v%d >> 10]" % (k, k)]
    L += ["dot = (%s) >> 16" % " + ".join("ws[%d] * s%d" % (k, k) for k in ks),
          "if dot > 2047:",
          "    dot = 2047",
          "elif dot < -2047:",
          "    dot = -2047",
          "pr = squash[dot + 2048]"]
    if apm:
        # Secondary estimation: refine pr by an order-1 table indexed by
        # (previous byte, partial byte, pr bucket), interpolating 2 buckets.
        L += ["sa = stretch[pr] + 2048",
              "wa = sa & 127",
              "ia = abase + c0 * 33 + (sa >> 7)",
              "pa = (at[ia] * (128 - wa) + at[ia + 1] * wa) >> 11",
              "pf = (pr + 3 * pa) >> 2",
              "if pf < 1:",
              "    pf = 1",
              "elif pf > 4095:",
              "    pf = 4095",
              "ia += wa >> 6",
              "xmid = x1 + ((x2 - x1) >> 12) * pf"]
    else:
        L.append("xmid = x1 + ((x2 - x1) >> 12) * pr")
    L.append("if byte & %d:" % (1 << j) if encoding else "if x <= xmid:")

    def learn(bit):
        out = ["x2 = xmid" if bit else "x1 = xmid + 1",
               "err = %s * lr" % ("(4096 - pr)" if bit else "-pr")]
        if apm:
            rate = apm & 15
            target = (1 << 16) + (1 << rate) - 2 if bit else 0
            out.append("at[ia] += (%d - at[ia]) >> %d" % (target, rate))
        for k in ks:
            out.append("ws[%d] += (s%d * err) >> 14" % (k, k))
        for k in ks:
            p = "(v%d >> 6)" % k
            delta = ("(65535 - %s)" % p) if bit else ("-%s" % p)
            out += ["c = v%d & 63" % k,
                    "t%d[i%d] = v%d + (((%s * rate[c]) >> 16) << 6) + inc[c]"
                    % (k, k, k, delta)]
        out.append("c0 += c0 + 1" if bit else "c0 += c0")
        return ["    " + s for s in out]

    L += learn(1) + ["else:"] + learn(0)
    L += ["while (x1 ^ x2) < 16777216:",
          "    x1 = (x1 << 8) & 4294967295",
          "    x2 = ((x2 << 8) & 4294967295) | 255"]
    if encoding:
        # x2 >> 24 of the pre-shift value, as BinaryEncoder.encode does.
        L.insert(len(L) - 2, "    out_append(x2 >> 24)")
    else:
        L.append("    x = ((x << 8) & 4294967295) | next_byte()")
    return L


def _match_update(minlen):
    """Statements run after each byte to follow the longest recent repeat.

    mtab maps a hash of the last `minlen` bytes to the position after them.
    While the byte at mptr keeps matching, the match grows; otherwise it is
    looked up again. mv (the MATCH atom) is the byte the match predicts plus
    its length bucket, or 1 << 16 when there is no match."""
    return ["if mlen and hist[mptr] == byte:",
            "    mlen += 1",
            "    mptr += 1",
            "else:",
            "    mlen = 0",
            "if i >= %d:" % (minlen - 1),
            "    mh = hist[i - %d:i + 1]" % (minlen - 1),
            "    mh = int.from_bytes(mh, 'little')",
            "    if not mlen:",
            "        mptr = mtab.get(mh, 0)",
            "        if mptr:",
            "            mlen = 1",
            "            while mlen < 32 and mptr - mlen > 0 and "
            "hist[mptr - mlen - 1] == hist[i - mlen]:",
            "                mlen += 1",
            "    mtab[mh] = i + 1",
            "mv = (hist[mptr] | ((mlen if mlen < 16 else (16 + (mlen >> 3) if mlen < 256 else 48)) << 8)) "
            "if mlen else 65536"]


def kernel_source(contexts, encoding, apm=0):
    """Python source of a coder specialised to one context list.

    The generic model loops over contexts and bits and calls the arithmetic
    coder once per bit; in CPython those loops, calls and list lookups cost
    more than the arithmetic itself. The generated function does the same
    computation with every loop over contexts and over the 8 bits of a byte
    unrolled, the context hashes inlined and the arithmetic coder inlined,
    so encoder and decoder still produce bit-identical results."""
    nc = len(contexts)
    has_word = any(k == WORD for c in contexts for k, _ in c)
    match_min = [a for c in contexts for k, a in c if k == MATCH]
    match_min = max(match_min) if match_min else 0
    head = ("def kernel(hist, n, tables, weights, stretch, squash, cmul, rate, "
            "inc, lr, mask, at, %s):" % ("x1, x2, out" if encoding else "x, buf, pos"))
    L = []
    for k in range(nc):
        L.append("t%d = tables[%d]" % (k, k))
    if encoding:
        L.append("out_append = out.append")
    else:
        L += ["x1 = 0", "x2 = 4294967295",
              "next_byte = chain(buf[pos:], repeat(255)).__next__"]
    L += ["word = 0", "for i in range(n):"]
    if match_min:
        L[-1:-1] = ["mptr = 0", "mlen = 0", "mv = 1 << 16", "mtab = {}"]
    body = []
    for ci, ctx in enumerate(contexts):
        h = (ci + 1) * 0x2545F4914F6CDD1D
        body.append("h = %d" % h)
        for kind, arg in ctx:
            body += _atom_code(kind, arg)
            body.append("h = ((h ^ v) * %d + %d) & %d" % (HASH_MUL, kind, MASK64))
        body.append("H%d = ((h >> 20) ^ (h >> 41)) & mask" % ci)
    if apm:
        # apm = rate | order << 4: order 1 uses the previous byte as context
        body.append("abase = (hist[i - 1] if i else 0) * 8448" if apm >> 4 else "abase = 0")
    if encoding:
        body.append("byte = hist[i]")
    body.append("c0 = 1")
    for j in range(7, -1, -1):
        body += _bit_code(nc, j, encoding, apm)
    body.append("byte = c0 & 255")
    if not encoding:
        body.append("hist[i] = byte")
    if match_min:
        body += _match_update(match_min)
    if has_word:
        body += ["if 65 <= byte <= 90:",
                 "    byte += 32",
                 "if 97 <= byte <= 122:",
                 "    word = (word * 263 + byte) & 4294967295",
                 "else:",
                 "    word = 0"]
    L += ["    " + s for s in body]
    L.append("return (x1, x2)" if encoding else "return None")
    return "\n".join([head] + ["    " + s for s in L]) + "\n"


def build_kernel(contexts, encoding, apm=0):
    """Compiles kernel_source at run time and returns the kernel function."""
    namespace = {"chain": chain, "repeat": repeat}
    exec(compile(kernel_source(contexts, encoding, apm), "<cm-kernel>", "exec"),
         namespace)
    return namespace["kernel"]
