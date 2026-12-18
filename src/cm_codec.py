"""
Author: Nevo Tamir & other contributers in the future
Date:   08/12/2026

Description:
    Bitwise context-mixing codec (a small, pure-Python relative of lpaq).

    How it works, per bit of every byte:
      1. Each *context* (for example "the previous 2 bytes") selects a slot in its
         own table. The slot holds an adaptive probability that the next bit is 1.
         The n-th update of a slot moves it by 1/(slope * n + base) of the error
         (n capped at `counter_limit`); the schedule is a codec parameter
         (`counter_rate`), because image data wants slower-settling counters
         than the default.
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
      (WORD, 1)   the current word together with the word before it
      (GRAD, w)   clamp(W + N - NW) for an image of width w (gradient predictor)
      (AVG, w)    (W + N) // 2 for an image of width w
      (MATCH, m)  match model: the byte that followed the last occurrence of
                  the previous m bytes, plus how long the match has lasted
                  (long repeats such as wiki markup become nearly free)
      (QBYTE, a)  byte d = a >> 3 positions back, shifted right by a & 7 bits
                  (a coarse version, so pairs of them do not dilute the stats)
      (MEAN, a)   4 x mean of the last a >> 8 bytes, a & 255 apart (the local
                  level of a slowly varying signal)
      (TICK, a)   drift of big-endian 16-bit values around a clock grid
                  (see _tick_code)
      (EXTRAP, a) clamp(2 * b[d] - b[2d]) >> s with d = a >> 3, s = a & 7: the
                  linear extrapolation of the bytes d and 2d back (d=1: from
                  the two left pixels; d=width: from the two above)
      (GRADQ, a)  clamp(W + N - NW) >> s for an image of width w = a >> 3,
                  s = a & 7 (GRAD, coarse)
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
ORDER, BYTE, POS, WORD, GRAD, AVG, MATCH, QBYTE, MEAN, TICK, EXTRAP, GRADQ = range(12)
ATOM_NAMES = ("ORDER", "BYTE", "POS", "WORD", "GRAD", "AVG", "MATCH", "QBYTE", "MEAN",
              "TICK", "EXTRAP", "GRADQ")

# Interpolation points of squash(d) = 4096 / (1 + e^(-d/256)), as in lpaq1.
# Integer only, so encoder and decoder agree on every platform.
SQUASH_POINTS = (1, 2, 3, 6, 10, 16, 27, 45, 73, 120, 194, 310, 488, 747, 1101,
                 1546, 2047, 2549, 2994, 3348, 3607, 3785, 3901, 3975, 4022,
                 4050, 4068, 4079, 4085, 4089, 4092, 4093, 4094)

# Default counter schedule (slope, base), in tenths: the n-th update of a slot
# moves the probability by 1/(1.0 * n + 1.5) of the error, so new contexts
# learn fast (see ContextMixCodec.rate_table).
DEFAULT_COUNTER_RATE = (10, 15)

MASK64 = (1 << 64) - 1
HASH_MUL = 0x9E3779B97F4A7C15
WORD_PAIR_MUL = 0x2F0B3A55  # spreads the previous word's hash in (WORD, 1)

_LOGISTIC_TABLES = []  # [stretch, squash] once built


# ---- Classes ---- #

class ContextMixCodec(Codec):
    codec_id = 1

    def __init__(self, contexts, table_bits=22, counter_limit=30, learning_rate=6, apm=0,
                 counter_rate=DEFAULT_COUNTER_RATE):
        # contexts: list of contexts, each a list of (kind, arg) atoms
        self.contexts = [tuple(tuple(atom) for atom in context) for context in contexts]
        self.table_bits = table_bits        # each context table has 2^table_bits slots
        self.counter_limit = counter_limit  # max update count (caps adaptation slowness)
        self.learning_rate = learning_rate  # mixer learning rate
        self.apm = apm                      # 0: no APM stage, else rate | (context order << 4)
        self.counter_rate = tuple(counter_rate)  # counter schedule (slope, base) in tenths
        if len(self.counter_rate) != 2 or self.counter_rate[1] < 10:
            # base < 1.0 would overshoot the target
            raise ValueError("bad counter schedule %r" % (self.counter_rate,))

    # ---- header ------------------------------------------------------------
    def write_params(self, out):
        write_varint(out, self.table_bits)
        write_varint(out, self.counter_limit)
        write_varint(out, self.learning_rate)
        write_contexts(out, self.contexts)
        write_varint(out, self.apm)
        for value in self.counter_rate:
            write_varint(out, value)

    @classmethod
    def read_params(cls, buf, pos):
        table_bits, pos = read_varint(buf, pos)
        counter_limit, pos = read_varint(buf, pos)
        learning_rate, pos = read_varint(buf, pos)
        context_count, pos = read_varint(buf, pos)
        contexts = []
        for _ in range(context_count):
            context, pos = read_context(buf, pos)
            contexts.append(context)
        apm, pos = read_varint(buf, pos)
        slope, pos = read_varint(buf, pos)
        base, pos = read_varint(buf, pos)
        return cls(contexts, table_bits, counter_limit, learning_rate, apm, (slope, base)), pos

    def describe(self):
        return describe_contexts(self.contexts)

    def rate_table(self):
        """rate[n]: the n-th update of a slot moves it by rate[n] / 65536 of
        the error, i.e. 1 / (slope * n + base) with slope and base in tenths.
        Integer arithmetic, so every platform builds the same table."""
        slope, base = self.counter_rate
        return [655360 // (slope * n + base) for n in range(64)]

    # ---- coding ------------------------------------------------------------
    def encode(self, data):
        encoder = BinaryEncoder()
        self._run(bytearray(data), len(data), encoder, None)
        return encoder.finish()

    def decode(self, payload, n):
        decoder = BinaryDecoder(payload)
        history = bytearray(n)
        self._run(history, n, None, decoder)
        return bytes(history)

    def _run(self, history, n, encoder, decoder):
        """Code (encoder) or decode (decoder) n bytes through a generated
        kernel. When decoding, ``history`` is filled in."""
        context_count = len(self.contexts)
        slot_mask = (1 << self.table_bits) - 1
        stretch, squash = logistic_tables()
        # Each slot: 16-bit probability << 6 | 6-bit update count.
        tables = [array('i', [2048 << 10]) * (slot_mask + 1) for _ in range(context_count)]
        weights = [[(1 << 16) * 3 // 10] * context_count for _ in range(256)]
        apm_table = None
        if self.apm:
            apm_table = apm_rows(squash, 256 * 256 if self.apm >> 4 else 256)
        # Per-partial-byte part of the slot index, already masked:
        # (h + c * K) & mask == ((h & mask) + ((c * K) & mask)) & mask.
        partial_hashes = [(partial * 0x9E3779B1) & slot_mask for partial in range(256)]
        # Update count after one more update, as an increment (0 or 1).
        count_increments = [1 if count < self.counter_limit else 0 for count in range(64)]
        kernel = build_kernel(self.contexts, encoder is not None, self.apm)
        args = (history, n, tables, weights, stretch, squash, partial_hashes, self.rate_table(),
                count_increments, self.learning_rate, slot_mask, apm_table)
        if encoder is not None:
            encoder.low, encoder.high = kernel(*args, encoder.low, encoder.high, encoder.out)
        else:
            kernel(*args, decoder.code, decoder.buf, decoder.pos)


# ---- Functions ---- #

def write_contexts(out, contexts):
    """Write a context list: its length, then per context its atoms."""
    write_varint(out, len(contexts))
    for context in contexts:
        write_context(out, context)


def write_context(out, context):
    write_varint(out, len(context))
    for kind, arg in context:
        write_varint(out, kind)
        write_varint(out, arg)


def read_context(buf, pos):
    """Inverse of ``write_context``. Returns (list of (kind, arg), pos)."""
    atom_count, pos = read_varint(buf, pos)
    context = []
    for _ in range(atom_count):
        kind, pos = read_varint(buf, pos)
        arg, pos = read_varint(buf, pos)
        context.append((kind, arg))
    return context, pos


def describe_contexts(contexts):
    """Readable context list for logs, e.g. 'ORDER1 POS2+BYTE1'."""
    return " ".join(
        "+".join("%s%d" % (ATOM_NAMES[kind], arg) for kind, arg in context) or "ORDER0"
        for context in contexts)


def apm_rows(squash, row_count):
    """APM table of ``row_count`` rows. A row maps 33 buckets of the stretched
    input probability (-2048..2048 in steps of 128) to a probability, scaled
    by 16; every row starts as the identity map."""
    row = array('i', [squash[min(4095, (bucket - 16) * 128 + 2048)] * 16
                      for bucket in range(33)])
    return row * row_count


def squash_int(d):
    """4096 / (1 + e^(-d/256)) for d in [-2047, 2047], piecewise linear."""
    if d > 2047:
        return 4095
    if d < -2047:
        return 1
    weight = d & 127
    index = (d >> 7) + 16
    return (SQUASH_POINTS[index] * (128 - weight) + SQUASH_POINTS[index + 1] * weight + 64) >> 7


def build_squash_table():
    """SQUASH[d + 2048] for d in [-2048, 2047], clamped to [1, 4095]."""
    return [max(1, min(4095, squash_int(d))) for d in range(-2048, 2048)]


def build_stretch_table():
    """STRETCH[p] = ln(p / (1 - p)) * 256 for 12-bit p (inverse of squash)."""
    table = [0] * 4096
    next_p = 0
    for d in range(-2047, 2048):
        p = squash_int(d)
        for i in range(next_p, p + 1):
            table[i] = d
        next_p = p + 1
    for i in range(next_p, 4096):
        table[i] = 2047
    return table


def logistic_tables():
    """Returns (stretch, squash), built once per process."""
    if not _LOGISTIC_TABLES:
        _LOGISTIC_TABLES.extend([build_stretch_table(), build_squash_table()])
    return _LOGISTIC_TABLES[0], _LOGISTIC_TABLES[1]


def clamp_line(name, low, high):
    """Generated statement that clamps variable ``name`` to [low, high]."""
    return "%s = %d if %s < %d else (%d if %s > %d else %s)" % (
        name, low, name, low, high, name, high, name)


def atom_code(kind, arg):
    """Generated statements that leave the value of one context atom in `v`,
    for the byte at `position` of `history`. Same semantics as the reference
    model in tests/test_cm_kernel.py."""
    if kind == ORDER:
        if arg == 0:
            return ["v = 1"]
        if arg == 1:
            return ["v = history[position - 1] + 256 if position else 1"]
        # The previous `arg` bytes as a little-endian number plus a length
        # marker; near the start only the bytes that exist are used.
        return ["if position >= %d:" % arg,
                "    v = int.from_bytes(history[position - %d:position], 'little') + %d"
                % (arg, 1 << (8 * arg)),
                "else:",
                "    v = int.from_bytes(history[0:position], 'little') + (1 << (8 * position))"]
    if kind == BYTE:
        if arg == 0:
            return ["v = history[position]"]
        return ["v = history[position - %d] if position >= %d else 256" % (arg, arg)]
    if kind == POS:
        return ["v = position %% %d" % arg]
    if kind == WORD:
        if arg == 0:
            return ["v = word_hash"]
        if arg == 1:
            return ["v = word_hash + previous_word * %d" % WORD_PAIR_MUL]
        raise ValueError("unsupported WORD variant %d" % arg)
    if kind == MATCH:
        return ["v = match_value"]
    if kind == QBYTE:
        distance, shift = arg >> 3, arg & 7
        return ["v = (history[position - %d] >> %d) if position >= %d else 256"
                % (distance, shift, distance)]
    if kind == MEAN:
        # 4 x the mean of the last `count` bytes `stride` apart (a local level)
        stride, count = arg & 255, arg >> 8
        span = stride * count
        return ["v = (sum(history[position - %d:position:%d]) << 2) // %d if position >= %d"
                " else 1024" % (span, stride, count, span)]
    if kind == TICK:
        return _tick_code(arg)
    if kind == EXTRAP:
        # 2 * b[d] - b[2d], clamped to a byte, then coarsened by `shift` bits;
        # with fewer than 2d bytes of history the missing ones count as 0.
        distance, shift = arg >> 3, arg & 7
        return ["v = ((history[position - %d] if position >= %d else 0) * 2"
                " - (history[position - %d] if position >= %d else 0))"
                % (distance, distance, 2 * distance, 2 * distance),
                clamp_line("v", 0, 255),
                "v >>= %d" % shift]
    if kind == GRAD or kind == AVG or kind == GRADQ:
        width = arg >> 3 if kind == GRADQ else arg
        lines = ["left = history[position - 1] if position >= 1 else 0",
                 "above = history[position - %d] if position >= %d else left" % (width, width)]
        if kind == AVG:
            return lines + ["v = (left + above) >> 1"]
        lines += ["above_left = history[position - %d] if position > %d else above"
                  % (width + 1, width),
                  "v = left + above - above_left",
                  clamp_line("v", 0, 255)]
        if kind == GRADQ:
            lines.append("v >>= %d" % (arg & 7))
        return lines
    raise ValueError("unknown context atom %d" % kind)


def _tick_code(arg):
    """TICK atom for big-endian 16-bit records whose values sit near
    multiples of a period P (event times on a clock grid). Each of the last
    K whole records holds x = m * P + r with |r| <= P / 2; for those with a
    small r (|r| <= 8) the atom is the drift sum(r) / sum(m), in 1/8 units,
    clamped to -8..8.

    arg = P | K << 6 | 1 << 12 (P < 64, K < 64). The 1 << 12 bit marks this
    variant and is kept so stored plans stay the same; other values of the
    top bits were experiments and are not supported."""
    period, count, variant = arg & 63, (arg >> 6) & 63, arg >> 12
    if variant != 1:
        raise ValueError("unsupported TICK variant %d" % variant)
    half = period >> 1
    first = 2 * count
    return ["record_start = position - (position & 1)",
            "tick_error_sum = tick_multiple_sum = 0",
            "for tick_position in range(record_start - %d if record_start >= %d else 0, "
            "record_start, 2):" % (first, first),
            "    tick_value = history[tick_position] << 8 | history[tick_position + 1]",
            "    tick_multiple = (tick_value + %d) // %d" % (half, period),
            "    tick_error = tick_value - tick_multiple * %d" % period,
            "    if -8 <= tick_error <= 8:",
            "        tick_error_sum += tick_error",
            "        tick_multiple_sum += tick_multiple",
            "drift = (tick_error_sum * 8) // tick_multiple_sum if tick_multiple_sum else 0",
            clamp_line("drift", -8, 8),
            "v = drift + 8"]


def range_coder_shift_lines(encoding):
    """Generated loop that shifts out the settled top bytes of the arithmetic
    coder's interval (BinaryEncoder.encode / BinaryDecoder.decode inlined)."""
    lines = ["while (low ^ high) < 16777216:"]
    if encoding:
        lines.append("    out_append(high >> 24)")
    lines += ["    low = (low << 8) & 4294967295",
              "    high = ((high << 8) & 4294967295) | 255"]
    if not encoding:
        lines.append("    code = ((code << 8) & 4294967295) | next_byte()")
    return lines


def _bit_code(context_count, bit_index, encoding, apm):
    """Generated statements that model and code bit ``bit_index`` (7 = most
    significant) of the current byte, then update every counter and mixer
    weight."""
    contexts = range(context_count)
    lines = ["weight_set = weights[partial]",
             "partial_hash = partial_hashes[partial]"]
    for k in contexts:
        lines += ["slot%d = (context_hash%d + partial_hash) & slot_mask" % (k, k),
                  "counter%d = table%d[slot%d]" % (k, k, k),
                  "stretched%d = stretch[counter%d >> 10]" % (k, k)]
    lines += ["dot = (%s) >> 16" % " + ".join("weight_set[%d] * stretched%d" % (k, k)
                                              for k in contexts),
              "if dot > 2047:",
              "    dot = 2047",
              "elif dot < -2047:",
              "    dot = -2047",
              "p_mix = squash[dot + 2048]"]
    if apm:
        # Secondary estimation: refine p_mix by the APM row of (previous byte,
        # partial byte), interpolating between the 2 nearest buckets.
        lines += ["apm_input = stretch[p_mix] + 2048",
                  "apm_weight = apm_input & 127",
                  "apm_index = apm_base + partial * 33 + (apm_input >> 7)",
                  "p_apm = (apm_table[apm_index] * (128 - apm_weight)"
                  " + apm_table[apm_index + 1] * apm_weight) >> 11",
                  "p_final = (p_mix + 3 * p_apm) >> 2",
                  "if p_final < 1:",
                  "    p_final = 1",
                  "elif p_final > 4095:",
                  "    p_final = 4095",
                  # the bucket nearer to the input is the one that learns
                  "apm_index += apm_weight >> 6",
                  "middle = low + ((high - low) >> 12) * p_final"]
    else:
        lines.append("middle = low + ((high - low) >> 12) * p_mix")
    lines.append("if byte & %d:" % (1 << bit_index) if encoding else "if code <= middle:")

    def learn(bit):
        out = ["high = middle" if bit else "low = middle + 1",
               "error = %s * learning_rate" % ("(4096 - p_mix)" if bit else "-p_mix")]
        if apm:
            rate = apm & 15
            target = (1 << 16) + (1 << rate) - 2 if bit else 0
            out.append("apm_table[apm_index] += (%d - apm_table[apm_index]) >> %d"
                       % (target, rate))
        for k in contexts:
            out.append("weight_set[%d] += (stretched%d * error) >> 14" % (k, k))
        for k in contexts:
            probability = "(counter%d >> 6)" % k
            delta = ("(65535 - %s)" % probability) if bit else ("-%s" % probability)
            out += ["count = counter%d & 63" % k,
                    "table%d[slot%d] = counter%d + (((%s * rate[count]) >> 16) << 6)"
                    " + count_increments[count]" % (k, k, k, delta)]
        out.append("partial += partial + 1" if bit else "partial += partial")
        return ["    " + line for line in out]

    lines += learn(1) + ["else:"] + learn(0)
    lines += range_coder_shift_lines(encoding)
    return lines


def _match_update(min_length):
    """Generated statements run after each byte to follow the longest recent
    repeat.

    match_table maps the last `min_length` bytes to the position after them.
    While the byte at match_pointer keeps matching, the match grows;
    otherwise it is looked up again. match_value (the MATCH atom) is the byte
    the match predicts plus its length bucket, or 1 << 16 when there is no
    match."""
    return ["if match_length and history[match_pointer] == byte:",
            "    match_length += 1",
            "    match_pointer += 1",
            "else:",
            "    match_length = 0",
            "if position >= %d:" % (min_length - 1),
            "    match_key = int.from_bytes(history[position - %d:position + 1], 'little')"
            % (min_length - 1),
            "    if not match_length:",
            "        match_pointer = match_table.get(match_key, 0)",
            "        if match_pointer:",
            "            match_length = 1",
            "            while (match_length < 32 and match_pointer - match_length > 0 and",
            "                   history[match_pointer - match_length - 1]"
            " == history[position - match_length]):",
            "                match_length += 1",
            "    match_table[match_key] = position + 1",
            "if match_length:",
            "    if match_length < 16:",
            "        length_bucket = match_length",
            "    elif match_length < 256:",
            "        length_bucket = 16 + (match_length >> 3)",
            "    else:",
            "        length_bucket = 48",
            "    match_value = history[match_pointer] | (length_bucket << 8)",
            "else:",
            "    match_value = 65536"]


def word_update_lines(track_previous=False):
    """Generated statements that extend the hash of the current word with
    ``byte`` (letters only, case-folded) or reset it after a non-letter.
    With ``track_previous``, a word that ends is kept in previous_word."""
    lines = ["if 65 <= byte <= 90:",
             "    byte += 32",
             "if 97 <= byte <= 122:",
             "    word_hash = (word_hash * 263 + byte) & 4294967295",
             "else:"]
    if track_previous:
        lines += ["    if word_hash:",
                  "        previous_word = word_hash"]
    return lines + ["    word_hash = 0"]


def context_hash_lines(context_index, context):
    """Generated statements that hash the atoms of one context into
    ``context_hash<context_index>`` (a slot index before the per-bit part)."""
    lines = ["h = %d" % ((context_index + 1) * 0x2545F4914F6CDD1D)]
    for kind, arg in context:
        lines += atom_code(kind, arg)
        lines.append("h = ((h ^ v) * %d + %d) & %d" % (HASH_MUL, kind, MASK64))
    lines.append("context_hash%d = ((h >> 20) ^ (h >> 41)) & slot_mask" % context_index)
    return lines


def kernel_source(contexts, encoding, apm=0):
    """Python source of a coder specialised to one context list.

    The generic model loops over contexts and bits and calls the arithmetic
    coder once per bit; in CPython those loops, calls and list lookups cost
    more than the arithmetic itself. The generated function does the same
    computation with every loop over contexts and over the 8 bits of a byte
    unrolled, the context hashes inlined and the arithmetic coder inlined,
    so encoder and decoder still produce bit-identical results."""
    context_count = len(contexts)
    has_word = any(kind == WORD for context in contexts for kind, _ in context)
    has_previous_word = any(atom == (WORD, 1) for context in contexts for atom in context)
    match_lengths = [arg for context in contexts for kind, arg in context if kind == MATCH]
    match_min_length = max(match_lengths) if match_lengths else 0
    head = ("def kernel(history, n, tables, weights, stretch, squash, partial_hashes, rate, "
            "count_increments, learning_rate, slot_mask, apm_table, %s):"
            % ("low, high, out" if encoding else "code, buf, pos"))
    lines = ["table%d = tables[%d]" % (k, k) for k in range(context_count)]
    if encoding:
        lines.append("out_append = out.append")
    else:
        lines += ["low = 0",
                  "high = 4294967295",
                  "next_byte = chain(buf[pos:], repeat(255)).__next__"]
    if match_min_length:
        lines += ["match_pointer = 0", "match_length = 0", "match_value = 1 << 16",
                  "match_table = {}"]
    lines += ["word_hash = 0", "previous_word = 0", "for position in range(n):"]

    body = []
    for context_index, context in enumerate(contexts):
        body += context_hash_lines(context_index, context)
    if apm:
        # apm = rate | order << 4: order 1 uses the previous byte as context
        if apm >> 4:
            body.append("apm_base = (history[position - 1] if position else 0) * 8448")
        else:
            body.append("apm_base = 0")
    if encoding:
        body.append("byte = history[position]")
    body.append("partial = 1")
    for bit_index in range(7, -1, -1):
        body += _bit_code(context_count, bit_index, encoding, apm)
    body.append("byte = partial & 255")
    if not encoding:
        body.append("history[position] = byte")
    if match_min_length:
        body += _match_update(match_min_length)
    if has_word:
        body += word_update_lines(has_previous_word)
    lines += ["    " + line for line in body]
    lines.append("return (low, high)" if encoding else "return None")
    return "\n".join([head] + ["    " + line for line in lines]) + "\n"


def compile_kernel(source, filename):
    """Compile generated kernel source and return its ``kernel`` function."""
    namespace = {"chain": chain, "repeat": repeat}
    exec(compile(source, filename, "exec"), namespace)
    return namespace["kernel"]


def build_kernel(contexts, encoding, apm=0):
    """Compiles kernel_source at run time and returns the kernel function."""
    return compile_kernel(kernel_source(contexts, encoding, apm), "<cm-kernel>")
