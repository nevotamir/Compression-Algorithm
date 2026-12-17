"""
Author: Nevo Tamir & other contributers in the future
Date:   17/12/2026

Description:
    Context mixing over a Huffman-shaped binary tree (codec 3).

    cm_codec.py codes every byte as 8 binary decisions (bit 7 .. bit 0). Here
    a byte is coded as the path from the root to its leaf in a Huffman tree
    built from the byte counts of the input. English text then needs about
    4.6 decisions per byte instead of 8, so each context costs ~40% less time
    and more contexts fit in the time limit. Rare bytes sit deep in the tree
    and common ones near the root, so the model also spends fewer decisions
    (fewer chances to mispredict) on the bulk of the data.

    Per decision (tree node), the model is:
      1. Every context (a list of atoms, same atoms as cm_codec) selects a
         counter slot from its hash plus the node number.
      2. A direct match model: the byte that followed the last occurrence of
         the recent bytes is expected; while the coded path still agrees with
         that byte's path, its next bit is predicted with a confidence learned
         per match length (long repeats become nearly free).
      3. A mixer adds the stretched counter probabilities with weights chosen
         by (node, match state), plus a bias input.
      4. Two APM/SSE stages refine the mixed probability: one indexed by the
         node, one by the previous byte and the node.
      5. The binary arithmetic coder codes the decision; everything is
         updated with the real bit.

    Payload layout: the code length of each of the 256 byte values (0 if the
    byte does not occur) coded with a small adaptive model, then the data,
    all in one arithmetic-coded stream.

    Optional *primer*: before coding, the model is trained on a built-in
    sample of English / wiki markup (primer.py, written for this project),
    so the first kilobytes of a text file are not coded with an empty model.
    The decoder trains on the same primer, so it stays in sync.

    The coding loop is generated per context list as Python source (contexts
    unrolled, hashing and range coder inlined) and compiled with exec at run
    time, like cm_codec.build_kernel. Integer arithmetic only.
"""

# ---- Imports ---- #

import heapq
from array import array
from itertools import chain, repeat

from bitio import read_varint, write_varint
from cm_codec import HASH_MUL, MASK64, MATCH, ORDER, WORD, _atom_code, logistic_tables
from codec_base import Codec
from primer import PRIMERS
from rangecoder import BinaryDecoder, BinaryEncoder


# ---- Constants ---- #

MAX_CODE_LEN = 15
# The primer parameter: primer.PRIMERS index in the low 4 bits; PRIMER_FAST
# set means the fast primer pass (see TreeContextMixCodec._run).
PRIMER_INDEX = 15
PRIMER_FAST = 16
PRIMER_TAIL = 4096
# Direct counters: slot = 16-bit probability << 8 | update count; the n-th
# update moves the probability by 1/(n + 1.5) of the error, until the count
# reaches the context's limit (then the rate stays fixed).
COUNTER_RATE = [int(65536 / (n + 1.5)) for n in range(256)]
DIRECT, INDIRECT, BOTH = range(3)  # context modes (2 bits each in `ind`)
NODE_SETS = 256          # weight sets per match state (>= number of tree nodes)
MATCH_STATES = 4         # no match / short / medium / long match
MATCH_BUCKETS = 64       # adaptive confidence per match length bucket

# Indirect contexts keep the last HISTORY_BITS bits seen in the slot (with a
# leading 1 as length marker); a per-context table maps each history to an
# adaptive 16-bit probability, starting at (ones + 0.4) / (bits + 0.8)
# (integer arithmetic, so every platform builds the same table).
HISTORY_BITS = 8
HISTORY_RATE = 5
HISTORY_NEXT = [0] * (4 << HISTORY_BITS)
HISTORY_INIT = [1 << 15] * (2 << HISTORY_BITS)
for _h in range(1, 2 << HISTORY_BITS):
    _nb = _h.bit_length() - 1
    _n1 = bin(_h).count("1") - 1
    HISTORY_INIT[_h] = (10 * _n1 + 4) * 65535 // (10 * _nb + 8)
for _h in range(2, 4 << HISTORY_BITS):
    HISTORY_NEXT[_h] = _h if _h < (2 << HISTORY_BITS) else (
        (_h & ((1 << HISTORY_BITS) - 1)) | (1 << HISTORY_BITS))


# ---- Classes ---- #

class TreeContextMixCodec(Codec):
    codec_id = 3

    def __init__(self, contexts, table_bits=22, limits=30, lr=6, apm_rate=7,
                 match_min=0, primer=0, mix2=0, ind=0, skip=0):
        self.contexts = [tuple(tuple(a) for a in c) for c in contexts]
        self.table_bits = table_bits
        if isinstance(limits, int):
            limits = [limits] * len(self.contexts)
        self.limits = list(limits)  # max counter count per context (<= 255)
        self.lr = lr
        self.apm_rate = apm_rate  # 0: no APM stages
        self.match_min = match_min  # 0: no direct match model
        self.primer = primer      # 0: none, else index into primer.PRIMERS
        self.mix2 = mix2          # 1: add a weight set chosen by the previous byte
        self.ind = ind            # 2 bits per context: DIRECT / INDIRECT / BOTH
        self.skip = skip          # no mixer update when the error is below skip/4096

    def modes(self):
        return [(self.ind >> (2 * k)) & 3 for k in range(len(self.contexts))]

    # ---- header ------------------------------------------------------------
    def write_params(self, out):
        for v in (self.table_bits, self.lr, self.apm_rate,
                  self.match_min, self.primer, self.mix2, self.ind, self.skip,
                  len(self.contexts)):
            write_varint(out, v)
        for ctx, lim in zip(self.contexts, self.limits):
            write_varint(out, lim)
            write_varint(out, len(ctx))
            for kind, arg in ctx:
                write_varint(out, kind)
                write_varint(out, arg)

    @classmethod
    def read_params(cls, buf, pos):
        vals = []
        for _ in range(9):
            v, pos = read_varint(buf, pos)
            vals.append(v)
        contexts = []
        limits = []
        for _ in range(vals[8]):
            lim, pos = read_varint(buf, pos)
            limits.append(lim)
            natoms, pos = read_varint(buf, pos)
            ctx = []
            for _ in range(natoms):
                kind, pos = read_varint(buf, pos)
                arg, pos = read_varint(buf, pos)
                ctx.append((kind, arg))
            contexts.append(ctx)
        return cls(contexts, vals[0], limits, *vals[1:8]), pos

    def describe(self):
        from cm_codec import ATOM_NAMES
        ctx = " ".join("+".join("%s%d" % (ATOM_NAMES[k], a) for k, a in c) or "ORDER0"
                       for c in self.contexts)
        return "tree[%s match=%d primer=%d]" % (ctx, self.match_min, self.primer)

    # ---- coding ------------------------------------------------------------
    def encode(self, data):
        enc = BinaryEncoder()
        if not data:
            return b""
        counts = [0] * 256
        for b in data:
            counts[b] += 1
        lens = huffman_lengths(counts)
        write_lengths(enc, lens)
        self._run(bytearray(data), len(data), lens, enc, None)
        return enc.finish()

    def decode(self, payload, n):
        if n == 0:
            return b""
        dec = BinaryDecoder(payload)
        lens = read_lengths(dec)
        hist = bytearray(n)
        return self._run(hist, n, lens, None, dec)

    def _run(self, data, n, lens, enc, dec):
        child, codes = build_tree(lens)
        primer = b""
        if self.primer:
            primer = bytes(b for b in PRIMERS[self.primer & PRIMER_INDEX] if lens[b])
        P = len(primer)
        hist = bytearray(primer) + data
        nc = len(self.contexts)
        mask = (1 << self.table_bits) - 1
        stretch, squash = logistic_tables()
        init = {DIRECT: 32768 << 8, INDIRECT: 1, BOTH: (1 << 32) | (32768 << 8)}
        tables = [array('q' if m == BOTH else 'i', [init[m]]) * (mask + 1)
                  for m in self.modes()]
        hmaps = [array('i', HISTORY_INIT) for _ in range(nc)]
        # Mixer inputs: one per context (two for BOTH), the match model, bias.
        w0 = []
        for m in self.modes():
            w0 += [(1 << 16) * 3 // 10] * (2 if m == BOTH else 1)
        if self.match_min:
            w0.append((1 << 16) // 2)
        w0.append(0)
        weights = [w0[:] for _ in range(NODE_SETS * MATCH_STATES)]
        nin = len(w0)
        apm0 = apm1 = None
        if self.apm_rate:
            row = array('i', [squash[min(4095, (j - 16) * 128 + 2048)] * 16
                              for j in range(33)])
            apm0 = row * NODE_SETS
            apm1 = row * (NODE_SETS * 256)
        nmul = [((node + 1) * 0x9E3779B1) & mask for node in range(NODE_SETS)]
        inc = [[1 if cnt < lim else 0 for cnt in range(256)] for lim in self.limits]
        mm = [3 << 14] * MATCH_BUCKETS  # P(expected bit is right), 16 bits
        # word hash, match pointer, match length, match table, last 8 bytes
        state = [0, 0, 0, {}, 0]
        wsets2 = [[0] * nin for _ in range(256)]
        common = (hist, tables, weights, stretch, squash, nmul, COUNTER_RATE, inc,
                  self.lr, mask, apm0, apm1, child, codes, mm, wsets2, hmaps,
                  HISTORY_NEXT, state)
        enc_kernel = None
        if P or enc is not None:
            enc_kernel = build_tree_kernel(self, True)
        if P:
            start = 0
            if self.primer & PRIMER_FAST:
                # Fast primer: only the context tables learn the primer,
                # except its last PRIMER_TAIL bytes, which go through the
                # whole model (mixer, match model) like coded data.
                start = max(0, P - PRIMER_TAIL)
                build_tree_kernel(self, True, True)(0, start, *common, 0, 0xFFFFFFFF,
                                                    bytearray())
            # Train on (the rest of) the primer: code it into a throwaway encoder.
            if start < P:
                enc_kernel(start, P, *common, 0, 0xFFFFFFFF, bytearray())
        if enc is not None:
            enc.x1, enc.x2 = enc_kernel(P, P + n, *common, enc.x1, enc.x2, enc.out)
            return None
        kernel = build_tree_kernel(self, False)
        kernel(P, P + n, *common, dec.x1, dec.x2, dec.x, dec.buf, dec.pos)
        return bytes(hist[P:])


# ---- Functions ---- #

def huffman_lengths(counts, max_len=MAX_CODE_LEN):
    """Code length per byte value (0 for absent bytes), at most max_len.
    Ties are broken by byte value, so the result is deterministic."""
    syms = [s for s in range(256) if counts[s]]
    if len(syms) == 1:
        lens = [0] * 256
        lens[syms[0]] = 1
        return lens
    cnt = {s: counts[s] for s in syms}
    while True:
        heap = [(cnt[s], s, (s,)) for s in syms]
        heapq.heapify(heap)
        depth = dict.fromkeys(syms, 0)
        uid = 256
        while len(heap) > 1:
            c1, _, g1 = heapq.heappop(heap)
            c2, _, g2 = heapq.heappop(heap)
            for s in g1 + g2:
                depth[s] += 1
            heapq.heappush(heap, (c1 + c2, uid, g1 + g2))
            uid += 1
        if max(depth.values()) <= max_len:
            lens = [0] * 256
            for s in syms:
                lens[s] = depth[s]
            return lens
        cnt = {s: (c + 1) >> 1 for s, c in cnt.items()}


def build_tree(lens):
    """Canonical code from the lengths. Returns (child, codes): child[2*node
    + bit] is the next node, or ~byte at a leaf; codes[byte] the tuple of bits
    from the root (empty for absent bytes)."""
    order = sorted((lens[s], s) for s in range(256) if lens[s])
    codes = [()] * 256
    child = [0] * (2 * NODE_SETS)
    if len(order) == 1:
        s = order[0][1]
        codes[s] = (0,)
        child[0] = child[1] = ~s
        return child, codes
    code = 0
    prev = order[0][0]
    nodes = 1
    for idx, (ln, s) in enumerate(order):
        if idx:
            code = (code + 1) << (ln - prev)
        prev = ln
        bits = tuple((code >> (ln - 1 - b)) & 1 for b in range(ln))
        codes[s] = bits
        node = 0
        for d, b in enumerate(bits):
            k = 2 * node + b
            if d == ln - 1:
                child[k] = ~s
            else:
                if child[k] == 0:
                    child[k] = nodes
                    nodes += 1
                node = child[k]
    return child, codes


def _length_coder(coder, lens, encoding):
    """Codes the 256 code lengths (4 bits each, MSB first) with counters
    whose context is the previous length and the bits so far."""
    probs = [2048] * (16 * 16)
    prev = 0
    for s in range(256):
        node = 1
        for j in range(3, -1, -1):
            k = prev * 16 + node
            p = probs[k]
            if encoding:
                bit = (lens[s] >> j) & 1
                coder.encode(bit, p)
            else:
                bit = coder.decode(p)
            probs[k] = p + (((4096 - p) if bit else -p) >> 3)
            probs[k] = min(4095, max(1, probs[k]))
            node = 2 * node + bit
        value = node - 16
        if not encoding:
            lens[s] = value
        prev = value


def write_lengths(enc, lens):
    _length_coder(enc, lens, True)


def read_lengths(dec):
    lens = [0] * 256
    _length_coder(dec, lens, False)
    return lens


def _node_code(nc, encoding, apm_rate, has_match, mix2, modes, skip):
    """Statements that model and code one tree decision at `node`.

    modes[k]: DIRECT (adaptive counter in the slot), INDIRECT (bit history in
    the slot, mapped to a probability) or BOTH (history in the high 32 bits,
    counter in the low 32 bits; two mixer inputs)."""
    L = ["ws = weights[node + msel]",
         "cm = nmul[node]"]
    inputs = []
    for k in range(nc):
        L += ["i%d = H%d ^ cm" % (k, k),
              "v%d = t%d[i%d]" % (k, k, k)]
        if modes[k] == INDIRECT:
            L += ["y%d = m%d[v%d]" % (k, k, k),
                  "u%d = stretch[y%d >> 4]" % (k, k)]
            inputs.append("u%d" % k)
        elif modes[k] == BOTH:
            L += ["q%d = v%d >> 32" % (k, k),
                  "v%d &= 4294967295" % k,
                  "s%d = stretch[v%d >> 12]" % (k, k),
                  "y%d = m%d[q%d]" % (k, k, k),
                  "u%d = stretch[y%d >> 4]" % (k, k)]
            inputs += ["s%d" % k, "u%d" % k]
        else:
            L.append("s%d = stretch[v%d >> 12]" % (k, k))
            inputs.append("s%d" % k)
    if has_match:
        L += ["if eb >= 0:",
              "    mp = mm[mb]",
              "    sm = stretch[mp >> 4] if eb else -stretch[mp >> 4]",
              "else:",
              "    sm = 0"]
        inputs.append("sm")
    nw = len(inputs)  # weight index of the bias input
    W = (lambda j: "(ws[%d] + wz[%d])" % (j, j)) if mix2 else (lambda j: "ws[%d]" % j)
    terms = ["%s * %s" % (W(j), name) for j, name in enumerate(inputs)]
    terms.append("(%s << 8)" % W(nw))
    L += ["dot = (%s) >> 16" % " + ".join(terms),
          "if dot > 2047:",
          "    dot = 2047",
          "elif dot < -2047:",
          "    dot = -2047",
          "pr = squash[dot + 2048]"]
    if apm_rate:
        L += ["sa = stretch[pr] + 2048",
              "wa = sa & 127",
              "ja = sa >> 7",
              "ia = node * 33 + ja",
              "ib = ab + ia",
              "pa = (a0[ia] * (128 - wa) + a0[ia + 1] * wa) >> 11",
              "pb = (a1[ib] * (128 - wa) + a1[ib + 1] * wa) >> 11",
              "pf = (2 * pr + pa + pb * 5) >> 3",
              "if pf < 1:",
              "    pf = 1",
              "elif pf > 4095:",
              "    pf = 4095",
              "ia += wa >> 6",
              "ib += wa >> 6",
              "xmid = x1 + ((x2 - x1) >> 12) * pf"]
    else:
        L.append("xmid = x1 + ((x2 - x1) >> 12) * pr")
    if encoding:
        L += ["bit = cb[d]", "d += 1", "if bit:"]
    else:
        L.append("if x <= xmid:")

    def learn(bit):
        out = ["x2 = xmid" if bit else "x1 = xmid + 1",
               "err = %s * lr" % ("(4096 - pr)" if bit else "-pr")]
        if not encoding:
            out.append("bit = %d" % bit)
        if apm_rate:
            target = (1 << 16) + (1 << apm_rate) - 2 if bit else 0
            out.append("a0[ia] += (%d - a0[ia]) >> %d" % (target, apm_rate))
            out.append("a1[ib] += (%d - a1[ib]) >> %d" % (target, apm_rate))
        sets = ("ws", "wz") if mix2 else ("ws",)
        mix = []
        for j, name in enumerate(inputs):
            mix.append("g = (%s * err) >> 14" % name)
            mix += ["%s[%d] += g" % (w, j) for w in sets]
        mix.append("g = err >> 6")
        mix += ["%s[%d] += g" % (w, nw) for w in sets]
        if skip:
            # Well-predicted bits barely move the weights: skip the update.
            out.append("if %s > %d:" % ("4096 - pr" if bit else "pr", skip))
            mix = ["    " + m for m in mix]
        out += mix
        for k in range(nc):
            hist_slot = "v%d" % k if modes[k] == INDIRECT else "q%d" % k
            if modes[k] != DIRECT:
                tgt = "(65535 - y%d)" % k if bit else "-y%d" % k
                out.append("m%d[%s] = y%d + (%s >> %d)" % (k, hist_slot, k, tgt, HISTORY_RATE))
            if modes[k] == INDIRECT:
                out.append("t%d[i%d] = hnext[v%d + v%d + %d]" % (k, k, k, k, bit))
                continue
            p = "(v%d >> 8)" % k
            delta = ("(65535 - %s)" % p) if bit else ("-%s" % p)
            out.append("c = v%d & 255" % k)
            new_v = "v%d + (((%s * rate[c]) >> 16) << 8) + n%d[c]" % (k, delta, k)
            if modes[k] == BOTH:
                new_v = "(hnext[q%d + q%d + %d] << 32) | (%s)" % (k, k, bit, new_v)
            out.append("t%d[i%d] = %s" % (k, k, new_v))
        return ["    " + s for s in out]

    L += learn(1) + ["else:"] + learn(0)
    L += ["while (x1 ^ x2) < 16777216:",
          "    x1 = (x1 << 8) & 4294967295",
          "    x2 = ((x2 << 8) & 4294967295) | 255"]
    if encoding:
        L.insert(len(L) - 2, "    out_append(x2 >> 24)")
    else:
        L.append("    x = ((x << 8) & 4294967295) | next_byte()")
    if has_match:
        # Learn how reliable the expected bit is; leave the expected path
        # once the coded bit disagrees with it.
        L += ["if eb >= 0:",
              "    if bit == eb:",
              "        mm[mb] = mp + ((65535 - mp) >> 6)",
              "        ed += 1",
              "        eb = ecode[ed] if ed < elen else -1",
              "    else:",
              "        mm[mb] = mp - (mp >> 6)",
              "        eb = -1",
              "        msel = 0"]
    L += ["nxt = child[2 * node + bit]",
          "if nxt < 0:",
          "    break",
          "node = nxt"]
    return L


def _train_node_code(nc, modes):
    """Statements that only train the context tables on one tree decision
    (no prediction, mixing or coding): used for the fast primer pass."""
    L = ["cm = nmul[node]", "bit = cb[d]", "d += 1"]
    for k in range(nc):
        L += ["i%d = H%d ^ cm" % (k, k),
              "v%d = t%d[i%d]" % (k, k, k)]
    for bit in (1, 0):
        out = []
        for k in range(nc):
            if modes[k] == INDIRECT:
                y = "m%d[v%d]" % (k, k)
                tgt = "(65535 - %s)" % y if bit else "-%s" % y
                out.append("%s += %s >> %d" % (y, tgt, HISTORY_RATE))
                out.append("t%d[i%d] = hnext[v%d + v%d + %d]" % (k, k, k, k, bit))
                continue
            if modes[k] == BOTH:
                out += ["q%d = v%d >> 32" % (k, k),
                        "y%d = m%d[q%d]" % (k, k, k),
                        "m%d[q%d] = y%d + (%s >> %d)" % (k, k, k, "(65535 - y%d)" % k if bit else "-y%d" % k, HISTORY_RATE),
                        "v%d &= 4294967295" % k]
            p = "(v%d >> 8)" % k
            delta = ("(65535 - %s)" % p) if bit else ("-%s" % p)
            out.append("c = v%d & 255" % k)
            new_v = "v%d + (((%s * rate[c]) >> 16) << 8) + n%d[c]" % (k, delta, k)
            if modes[k] == BOTH:
                new_v = "(hnext[q%d + q%d + %d] << 32) | (%s)" % (k, k, bit, new_v)
            out.append("t%d[i%d] = %s" % (k, k, new_v))
        L += (["if bit:"] if bit else ["else:"]) + ["    " + o for o in out]
    L += ["nxt = child[2 * node + bit]",
          "if nxt < 0:",
          "    break",
          "node = nxt"]
    return L


def tree_kernel_source(cfg, encoding, train=False):
    contexts, apm_rate, match_min, mix2 = cfg.contexts, cfg.apm_rate, cfg.match_min, cfg.mix2
    nc = len(contexts)
    has_word = any(k == WORD for c in contexts for k, _ in c)
    atom_match = [a for c in contexts for k, a in c if k == MATCH]
    minlen = max(atom_match + [match_min]) if (atom_match or match_min) else 0
    has_match = bool(match_min)
    head = ("def kernel(start, end, hist, tables, weights, stretch, squash, nmul, "
            "rate, inc, lr, mask, a0, a1, child, codes, mm, wsets2, hmaps, hnext, state, %s):"
            % ("x1, x2, out" if encoding else "x1, x2, x, buf, pos"))
    L = ["t%d = tables[%d]" % (k, k) for k in range(nc)]
    modes = cfg.modes()
    L += ["m%d = hmaps[%d]" % (k, k) for k in range(nc) if modes[k] != DIRECT]
    L += ["n%d = inc[%d]" % (k, k) for k in range(nc) if modes[k] != INDIRECT]
    if encoding:
        L.append("out_append = out.append")
    else:
        L += ["next_byte = chain(buf[pos:], repeat(255)).__next__"]
    L += ["word, mptr, mlen, mtab, c8 = state",
          "for i in range(start, end):"]
    body = []
    shift = 64 - cfg.table_bits
    for ci, ctx in enumerate(contexts):
        h = (ci + 1) * 0x2545F4914F6CDD1D
        if len(ctx) == 1 and ctx[0][0] == ORDER and 1 <= ctx[0][1] <= 8:
            # Previous k bytes straight from the rolling register c8, hashed
            # with one multiply (top bits of the 64-bit product).
            m = (1 << (8 * ctx[0][1])) - 1
            body.append("H%d = (((c8 & %d) ^ %d) * %d & %d) >> %d"
                        % (ci, m, h & MASK64, HASH_MUL, MASK64, shift))
            continue
        body.append("h = %d" % h)
        for kind, arg in ctx:
            body += _atom_code(kind, arg)
            body.append("h = ((h ^ v) * %d + %d) & %d" % (HASH_MUL, kind, MASK64))
        body.append("H%d = ((h >> 20) ^ (h >> 41)) & mask" % ci)
    if apm_rate:
        body.append("ab = (c8 & 255) * %d" % (NODE_SETS * 33))
    if encoding:
        body += ["cb = codes[hist[i]]", "d = 0"]
    if train:
        body += ["node = 0", "while True:"]
        body += ["    " + s_ for s_ in _train_node_code(nc, cfg.modes())]
    if mix2 and not train:
        body.append("wz = wsets2[c8 & 255]")
    if has_match and not train:
        body += ["if mlen:",
                 "    ecode = codes[hist[mptr]]",
                 "    elen = len(ecode)",
                 "    ed = 0",
                 "    eb = ecode[0]",
                 "    mb = mlen if mlen < 32 else 32 + min(31, (mlen - 32) >> 3)",
                 "    msel = %d * (1 if mlen < 16 else (2 if mlen < 32 else 3))" % NODE_SETS,
                 "else:",
                 "    eb = -1",
                 "    msel = 0"]
    elif not train:
        body.append("msel = 0")
    if not train:
        body += ["node = 0", "while True:"]
        body += ["    " + s for s in _node_code(nc, encoding, apm_rate, has_match, mix2,
                                                cfg.modes(), cfg.skip)]
    body.append("byte = ~nxt")
    if not encoding:
        body.append("hist[i] = byte")
    body.append("c8 = ((c8 << 8) | byte) & %d" % MASK64)
    if minlen and train:
        # Training only records where each minlen-byte string last occurred
        # (so the data can match into the primer); no match is followed.
        body += ["mtab[c8 & %d] = i + 1" % ((1 << (8 * minlen)) - 1)]
    elif minlen:
        # mtab maps the last minlen bytes (exact, as an int) to the position
        # after their latest occurrence; a new match is measured backwards
        # (up to 32 bytes) and then followed while it keeps predicting.
        body += ["if mlen:",
                 "    if hist[mptr] == byte:",
                 "        mlen += 1",
                 "        mptr += 1",
                 "    else:",
                 "        mlen = 0",
                 "mh = c8 & %d" % ((1 << (8 * minlen)) - 1),
                 "if not mlen:",
                 "    mptr = mtab.get(mh, 0)",
                 "    if mptr:",
                 "        mlen = %d" % minlen,
                 "        while mlen < 32 and mptr > mlen and "
                 "hist[mptr - mlen - 1] == hist[i - mlen]:",
                 "            mlen += 1",
                 "mtab[mh] = i + 1"]
        if atom_match:
            body.append("mv = (hist[mptr] | ((mlen if mlen < 16 else 16 + min(15, mlen >> 4)) << 8)) "
                        "if mlen else 65536")
    if has_word:
        body += ["if 65 <= byte <= 90:",
                 "    byte += 32",
                 "if 97 <= byte <= 122:",
                 "    word = (word * 263 + byte) & 4294967295",
                 "else:",
                 "    word = 0"]
    L += ["    " + s for s in body]
    L.append("state[:] = [word, mptr, mlen, mtab, c8]")
    if atom_match:
        L.insert(L.index("for i in range(start, end):"), "mv = 65536")
    L.append("return (x1, x2)" if encoding else "return None")
    src = "\n".join([head] + ["    " + s for s in L]) + "\n"
    return src


def build_tree_kernel(cfg, encoding, train=False):
    namespace = {"chain": chain, "repeat": repeat}
    exec(compile(tree_kernel_source(cfg, encoding, train),
                 "<tree-kernel>", "exec"), namespace)
    return namespace["kernel"]
