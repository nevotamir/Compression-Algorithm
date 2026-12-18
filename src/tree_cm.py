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

    TreeContextMixCodec2 (codec 7) is the same model with one tree per
    previous byte instead of one tree for the whole input: the bytes that
    often follow the previous byte in the primer sit near the root, so a
    byte of English text needs about 4.4 decisions instead of 5.3. The
    trees come from the primer and the transmitted code lengths, which the
    decoder has too (see context_trees).
"""

# ---- Imports ---- #

import heapq
from array import array

from bitio import read_varint, write_varint
from cm_codec import (MASK64, HASH_MUL, MATCH, ORDER, WORD, WORD_PAIR_MUL, apm_rows,
                      compile_kernel,
                      context_hash_lines, describe_contexts, logistic_tables, read_context,
                      range_coder_shift_lines, word_update_lines, write_context)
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
DIRECT, INDIRECT, BOTH = range(3)  # context modes (2 bits each in `context_modes`)
NODE_SETS = 256          # weight sets per match state (>= number of tree nodes)
# With one tree per previous byte (TreeContextMixCodec2), node k is a
# different decision in every tree, so a node's weight set is chosen by what
# the node decides instead: the most likely byte below it (follow the heavier
# side down to a leaf) and how many steps down that leaf is (capped at
# TOP_DISTANCES), TOP_DISTANCES * 256 sets per match state.
TOP_DISTANCES = 8
TREE_WEIGHT_SETS = 256 * TOP_DISTANCES
MATCH_STATES = 4         # no match / short / medium / long match
MATCH_BUCKETS = 64       # adaptive confidence per match length bucket

# Indirect contexts keep the last HISTORY_BITS bits seen in the slot (with a
# leading 1 as length marker); a per-context table maps each history to an
# adaptive 16-bit probability, starting at (ones + 0.4) / (bits + 0.8)
# (integer arithmetic, so every platform builds the same table).
# HISTORY_NEXT[2 * history + bit] is the history after seeing `bit`: the bit
# is appended and, once there are more than HISTORY_BITS bits, the oldest
# one is dropped.
HISTORY_BITS = 8
HISTORY_RATE = 5
HISTORY_NEXT = [0] * (4 << HISTORY_BITS)
HISTORY_INIT = [1 << 15] * (2 << HISTORY_BITS)
for _history in range(1, 2 << HISTORY_BITS):
    _bit_count = _history.bit_length() - 1
    _one_count = bin(_history).count("1") - 1
    HISTORY_INIT[_history] = (10 * _one_count + 4) * 65535 // (10 * _bit_count + 8)
for _extended in range(2, 4 << HISTORY_BITS):
    if _extended < (2 << HISTORY_BITS):
        HISTORY_NEXT[_extended] = _extended
    else:
        HISTORY_NEXT[_extended] = (_extended & ((1 << HISTORY_BITS) - 1)) | (1 << HISTORY_BITS)


# ---- Classes ---- #

class TreeContextMixCodec(Codec):
    codec_id = 3

    def __init__(self, contexts, table_bits=22, counter_limits=30, learning_rate=6,
                 apm_rate=7, match_min_length=0, primer=0, previous_byte_mixer=0,
                 context_modes=0, skip_threshold=0, pair_weight=0, pair_minimum=0):
        self.contexts = [tuple(tuple(atom) for atom in context) for context in contexts]
        self.table_bits = table_bits
        if isinstance(counter_limits, int):
            counter_limits = [counter_limits] * len(self.contexts)
        self.counter_limits = list(counter_limits)  # max update count per context (<= 255)
        self.learning_rate = learning_rate          # mixer learning rate
        self.apm_rate = apm_rate                    # 0: no APM stages
        self.match_min_length = match_min_length    # 0: no direct match model
        self.primer = primer                        # 0: none, else PRIMER_INDEX | PRIMER_FAST bits
        # 1: add a second mixer weight set, chosen by the previous byte
        self.previous_byte_mixer = previous_byte_mixer
        self.context_modes = context_modes          # 2 bits per context: DIRECT / INDIRECT / BOTH
        # no mixer update when the error is below skip_threshold / 4096
        self.skip_threshold = skip_threshold
        # 0: one tree for the whole input; else one tree per previous byte
        # (see context_trees), only written by TreeContextMixCodec2
        self.pair_weight = pair_weight
        self.pair_minimum = pair_minimum

    def modes(self):
        """DIRECT, INDIRECT or BOTH for each context."""
        return [(self.context_modes >> (2 * k)) & 3 for k in range(len(self.contexts))]

    # ---- header ------------------------------------------------------------
    def write_params(self, out):
        for value in (self.table_bits, self.learning_rate, self.apm_rate,
                      self.match_min_length, self.primer, self.previous_byte_mixer,
                      self.context_modes, self.skip_threshold, len(self.contexts)):
            write_varint(out, value)
        for context, limit in zip(self.contexts, self.counter_limits):
            write_varint(out, limit)
            write_context(out, context)

    @classmethod
    def read_params(cls, buf, pos):
        values = []
        for _ in range(9):
            value, pos = read_varint(buf, pos)
            values.append(value)
        (table_bits, learning_rate, apm_rate, match_min_length, primer,
         previous_byte_mixer, context_modes, skip_threshold, context_count) = values
        contexts = []
        counter_limits = []
        for _ in range(context_count):
            limit, pos = read_varint(buf, pos)
            counter_limits.append(limit)
            context, pos = read_context(buf, pos)
            contexts.append(context)
        codec = cls(contexts, table_bits, counter_limits, learning_rate, apm_rate,
                    match_min_length, primer, previous_byte_mixer, context_modes,
                    skip_threshold)
        return codec, pos

    def describe(self):
        return "tree[%s match=%d primer=%d]" % (describe_contexts(self.contexts),
                                               self.match_min_length, self.primer)

    # ---- coding ------------------------------------------------------------
    def encode(self, data):
        if not data:
            return b""
        encoder = BinaryEncoder()
        counts = [0] * 256
        for byte in data:
            counts[byte] += 1
        code_lengths = huffman_lengths(counts)
        write_lengths(encoder, code_lengths)
        self._run(bytearray(data), len(data), code_lengths, encoder, None)
        return encoder.finish()

    def decode(self, payload, n):
        if n == 0:
            return b""
        decoder = BinaryDecoder(payload)
        code_lengths = read_lengths(decoder)
        return self._run(bytearray(n), n, code_lengths, None, decoder)

    def _run(self, data, n, code_lengths, encoder, decoder):
        """Code ``data`` into ``encoder``, or decode n bytes from ``decoder``
        and return them."""
        primer = b""
        if self.primer:
            # Bytes the input does not have are not in the tree: drop them.
            primer = bytes(byte for byte in PRIMERS[self.primer & PRIMER_INDEX]
                           if code_lengths[byte])
        slot_mask = (1 << self.table_bits) - 1
        if self.pair_weight:
            # One tree per previous byte: `child` is then the list of the 256
            # (child, codes, node_hashes, weight_sets) and the kernel picks
            # one per byte.
            child = context_trees(code_lengths, primer, self.pair_weight, self.pair_minimum,
                                  slot_mask)
            codes = node_hashes = None
            sets_per_state = TREE_WEIGHT_SETS
        else:
            child, codes = build_tree(code_lengths)
            node_hashes = [((node + 1) * 0x9E3779B1) & slot_mask for node in range(NODE_SETS)]
            sets_per_state = NODE_SETS
        primer_length = len(primer)
        history = bytearray(primer) + data
        modes = self.modes()
        stretch, squash = logistic_tables()
        initial_slot = {DIRECT: 32768 << 8, INDIRECT: 1, BOTH: (1 << 32) | (32768 << 8)}
        tables = [array('q' if mode == BOTH else 'i', [initial_slot[mode]]) * (slot_mask + 1)
                  for mode in modes]
        history_maps = [array('i', HISTORY_INIT) for _ in modes]
        # Mixer inputs: one per context (two for BOTH), the match model, bias.
        initial_weights = []
        for mode in modes:
            initial_weights += [(1 << 16) * 3 // 10] * (2 if mode == BOTH else 1)
        if self.match_min_length:
            initial_weights.append((1 << 16) // 2)
        initial_weights.append(0)
        weights = [initial_weights[:] for _ in range(sets_per_state * MATCH_STATES)]
        byte_weight_sets = [[0] * len(initial_weights) for _ in range(256)]
        apm_by_node = apm_by_byte = None
        if self.apm_rate:
            apm_by_node = apm_rows(squash, NODE_SETS)
            apm_by_byte = apm_rows(squash, NODE_SETS * 256)
        count_increments = [[1 if count < limit else 0 for count in range(256)]
                            for limit in self.counter_limits]
        match_confidence = [3 << 14] * MATCH_BUCKETS  # P(expected bit is right), 16 bits
        # Carried between kernel calls (primer, then data): word hash, match
        # pointer, match length, match table, last 8 bytes, previous word.
        state = [0, 0, 0, {}, 0, 0]
        shared_args = (history, tables, weights, stretch, squash, node_hashes, COUNTER_RATE,
                       count_increments, self.learning_rate, slot_mask, apm_by_node,
                       apm_by_byte, child, codes, match_confidence, byte_weight_sets,
                       history_maps, HISTORY_NEXT, state)
        encode_kernel = None
        if primer_length or encoder is not None:
            encode_kernel = build_tree_kernel(self, True)
        if primer_length:
            start = 0
            if self.primer & PRIMER_FAST:
                # Fast primer: only the context tables learn the primer,
                # except its last PRIMER_TAIL bytes, which go through the
                # whole model (mixer, match model) like coded data.
                start = max(0, primer_length - PRIMER_TAIL)
                train_kernel = build_tree_kernel(self, True, True)
                train_kernel(0, start, *shared_args, 0, 0xFFFFFFFF, bytearray())
            # Train on (the rest of) the primer: code it into a throwaway encoder.
            if start < primer_length:
                encode_kernel(start, primer_length, *shared_args, 0, 0xFFFFFFFF, bytearray())
        end = primer_length + n
        if encoder is not None:
            encoder.low, encoder.high = encode_kernel(primer_length, end, *shared_args,
                                                      encoder.low, encoder.high, encoder.out)
            return None
        decode_kernel = build_tree_kernel(self, False)
        decode_kernel(primer_length, end, *shared_args, decoder.low, decoder.high,
                      decoder.code, decoder.buf, decoder.pos)
        return bytes(history[primer_length:])


class TreeContextMixCodec2(TreeContextMixCodec):
    """TreeContextMixCodec with one Huffman tree per previous byte instead of
    one tree for the whole input (see context_trees). After "q" the tree
    puts "u" at the root, after a space the common first letters, so a byte
    needs fewer decisions (4.4 instead of 5.3 on the course text sample) and
    every context costs that much less time; the size stays about the same.
    The trees are built from the primer and the transmitted code lengths,
    which the decoder has too, so they cost no bytes. Without a primer all
    the trees have the same shape and nothing is gained.

    pair_weight: how much one occurrence of a byte pair in the primer
    counts against the code lengths; pair_minimum: how often a byte must
    follow the previous byte in the primer to get a place of its own."""
    codec_id = 7

    def __init__(self, contexts, table_bits=22, counter_limits=30, learning_rate=6,
                 apm_rate=7, match_min_length=0, primer=0, previous_byte_mixer=0,
                 context_modes=0, skip_threshold=0, pair_weight=256, pair_minimum=8):
        if pair_weight < 1:
            raise ValueError("pair_weight must be positive")
        TreeContextMixCodec.__init__(self, contexts, table_bits, counter_limits, learning_rate,
                                     apm_rate, match_min_length, primer, previous_byte_mixer,
                                     context_modes, skip_threshold, pair_weight, pair_minimum)

    def write_params(self, out):
        TreeContextMixCodec.write_params(self, out)
        write_varint(out, self.pair_weight)
        write_varint(out, self.pair_minimum)

    @classmethod
    def read_params(cls, buf, pos):
        codec, pos = super(TreeContextMixCodec2, cls).read_params(buf, pos)
        codec.pair_weight, pos = read_varint(buf, pos)
        codec.pair_minimum, pos = read_varint(buf, pos)
        if codec.pair_weight < 1:
            raise ValueError("pair_weight must be positive")
        return codec, pos

    def describe(self):
        return "tree2" + TreeContextMixCodec.describe(self)[4:]


# ---- Functions ---- #

def huffman_lengths(counts, max_len=MAX_CODE_LEN):
    """Code length per byte value (0 for absent bytes), at most max_len.
    Ties are broken by byte value, so the result is deterministic. If a code
    would be too long, the counts are halved and the tree is built again."""
    symbols = [symbol for symbol in range(256) if counts[symbol]]
    lengths = [0] * 256
    if len(symbols) == 1:
        lengths[symbols[0]] = 1
        return lengths
    weight = {symbol: counts[symbol] for symbol in symbols}
    while True:
        # Heap entries: (count, tie breaker, symbols under this subtree).
        heap = [(weight[symbol], symbol, (symbol,)) for symbol in symbols]
        heapq.heapify(heap)
        depth = dict.fromkeys(symbols, 0)
        next_id = 256
        while len(heap) > 1:
            count1, _, group1 = heapq.heappop(heap)
            count2, _, group2 = heapq.heappop(heap)
            for symbol in group1 + group2:
                depth[symbol] += 1
            heapq.heappush(heap, (count1 + count2, next_id, group1 + group2))
            next_id += 1
        if max(depth.values()) <= max_len:
            for symbol in symbols:
                lengths[symbol] = depth[symbol]
            return lengths
        weight = {symbol: (count + 1) >> 1 for symbol, count in weight.items()}


def build_tree(code_lengths):
    """Canonical code from the lengths. Returns (child, codes): child[2*node
    + bit] is the next node, or ~byte at a leaf; codes[byte] the tuple of bits
    from the root (empty for absent bytes)."""
    order = sorted((code_lengths[symbol], symbol) for symbol in range(256)
                   if code_lengths[symbol])
    codes = [()] * 256
    child = [0] * (2 * NODE_SETS)
    if len(order) == 1:
        symbol = order[0][1]
        codes[symbol] = (0,)
        child[0] = child[1] = ~symbol
        return child, codes
    code = 0
    previous_length = order[0][0]
    node_count = 1
    for index, (length, symbol) in enumerate(order):
        if index:
            code = (code + 1) << (length - previous_length)
        previous_length = length
        bits = tuple((code >> (length - 1 - depth)) & 1 for depth in range(length))
        codes[symbol] = bits
        node = 0
        for depth, bit in enumerate(bits):
            edge = 2 * node + bit
            if depth == length - 1:
                child[edge] = ~symbol
            else:
                if child[edge] == 0:
                    child[edge] = node_count
                    node_count += 1
                node = child[edge]
    return child, codes


def tree_from_weights(weights, grouped=()):
    """Huffman tree for the byte values with a non-zero weight. Returns
    (child, codes) like build_tree. The root is node 0 and the nodes are
    numbered breadth first with the heavier subtree on bit 0. Ties are
    broken by byte value / creation order.

    ``grouped``: (byte, weight inside the group) pairs, in byte order. These
    bytes first get a Huffman tree of their own from the weights given
    here; that subtree then takes part in the main tree as one item, with
    the sum of its bytes' entries in ``weights``."""
    grouped_bytes = set(symbol for symbol, _ in grouped)
    heap = [(weight, symbol, ~symbol) for symbol, weight in enumerate(weights)
            if weight and symbol not in grouped_bytes]
    codes = [()] * 256
    # merged[k]: the two subtrees of the k-th merge (heavier first); a
    # subtree is ~byte for a leaf, else the number of an earlier merge.
    merged = []

    def merge_all(items):
        heapq.heapify(items)
        while len(items) > 1:
            light_weight, _, light = heapq.heappop(items)
            heavy_weight, _, heavy = heapq.heappop(items)
            heapq.heappush(items, (light_weight + heavy_weight, 256 + len(merged), len(merged)))
            merged.append((heavy, light))
        return items[0]

    if grouped:
        _, order, subtree = merge_all([(weight, symbol, ~symbol) for symbol, weight in grouped])
        heap.append((sum(weights[symbol] for symbol in grouped_bytes), order, subtree))
    root = merge_all(heap)[2]
    if root < 0:  # a single byte value
        codes[~root] = (0,)
        return [root, root], codes
    child = [0] * (2 * len(merged))
    nodes = [(root, ())]  # (merge number, bits from the root); grows below
    for node, (merge, path) in enumerate(nodes):
        for bit, subtree in enumerate(merged[merge]):
            if subtree < 0:
                child[2 * node + bit] = subtree
                codes[~subtree] = path + (bit,)
            else:
                child[2 * node + bit] = len(nodes)
                nodes.append((subtree, path + (bit,)))
    return child, codes


def context_trees(code_lengths, primer, pair_weight, pair_minimum, slot_mask):
    """One Huffman tree per previous byte c. The bytes that follow c at
    least pair_minimum times in the primer are the *likely* ones; each has
    weight pair_weight * (its count after c) + 2^(MAX_CODE_LEN - its code
    length). All other bytes of the input are grouped in one subtree shaped
    by their code lengths alone (the same order-0 shape after every c),
    which enters the tree as one item with their total weight. So likely
    bytes sit near the root, and a byte that is unexpected after c costs
    one "none of the likely ones" path plus its usual order-0 path. (Giving
    every byte its own place by its primer count needs fewer decisions
    still, but the rarely visited deep nodes then predict badly and the
    output grows.)

    Returns, indexed by the previous byte, the tuples (child, codes,
    node_hashes, weight_sets): the tree as build_tree gives it, the slot
    hash of each node and the number of each node's mixer weight set (see
    TOP_DISTANCES). Previous bytes the primer does not have share one
    tree."""
    base_weights = [(1 << (MAX_CODE_LEN - length)) if length else 0 for length in code_lengths]
    followers = {}
    previous = 0
    for byte in primer:
        if previous not in followers:
            followers[previous] = [0] * 256
        followers[previous][byte] += 1
        previous = byte

    def tree(number, weights, grouped=()):
        child, codes = tree_from_weights(weights, grouped)
        node_count = len(child) >> 1
        first = number * NODE_SETS + 1
        node_hashes = [((first + node) * 0x9E3779B1) & slot_mask for node in range(node_count)]
        # Children have larger numbers than their parent, so going backwards
        # every node finds its heavier child already done.
        top = [0] * node_count       # most likely byte below the node
        distance = [0] * node_count  # steps down to it, less one
        for node in range(node_count - 1, -1, -1):
            heavy = child[2 * node]
            if heavy < 0:
                top[node] = ~heavy
            else:
                top[node] = top[heavy]
                distance[node] = min(distance[heavy] + 1, TOP_DISTANCES - 1)
        weight_sets = [top[node] + 256 * distance[node] for node in range(node_count)]
        return child, codes, node_hashes, weight_sets

    trees = [tree(0, base_weights)] * 256
    for number, previous in enumerate(sorted(followers)):
        counts = followers[previous]
        weights = [pair_weight * counts[symbol] + base_weights[symbol] for symbol in range(256)]
        unlikely = [(symbol, base_weights[symbol]) for symbol in range(256)
                    if base_weights[symbol] and counts[symbol] < pair_minimum]
        trees[previous] = tree(number + 1, weights, unlikely)
    return trees


def _length_coder(coder, code_lengths, encoding):
    """Codes the 256 code lengths (4 bits each, MSB first) with counters
    whose context is the previous length and the bits so far."""
    probabilities = [2048] * (16 * 16)
    previous = 0
    for symbol in range(256):
        node = 1
        for shift in range(3, -1, -1):
            index = previous * 16 + node
            p = probabilities[index]
            if encoding:
                bit = (code_lengths[symbol] >> shift) & 1
                coder.encode(bit, p)
            else:
                bit = coder.decode(p)
            p += ((4096 - p) if bit else -p) >> 3
            probabilities[index] = min(4095, max(1, p))
            node = 2 * node + bit
        value = node - 16
        if not encoding:
            code_lengths[symbol] = value
        previous = value


def write_lengths(encoder, code_lengths):
    _length_coder(encoder, code_lengths, True)


def read_lengths(decoder):
    code_lengths = [0] * 256
    _length_coder(decoder, code_lengths, False)
    return code_lengths


def _counter_update(k, bit):
    """Generated expression: counter k after an update with ``bit`` (16-bit
    probability << 8 | update count)."""
    probability = "(counter%d >> 8)" % k
    delta = ("(65535 - %s)" % probability) if bit else ("-%s" % probability)
    return "counter%d + (((%s * rate[count]) >> 16) << 8) + increments%d[count]" % (k, delta, k)


def _history_target(name, bit):
    return "(65535 - %s)" % name if bit else "-%s" % name


def _node_code(context_count, encoding, apm_rate, has_match, previous_byte_mixer, modes,
               skip_threshold, per_byte_trees=False):
    """Generated statements that model and code one tree decision at `node`.

    modes[k]: DIRECT (adaptive counter in the slot), INDIRECT (bit history in
    the slot, mapped to a probability) or BOTH (history in the high 32 bits,
    counter in the low 32 bits; two mixer inputs)."""
    lines = ["weight_set = weights[%s + match_state_offset]"
             % ("weight_sets[node]" if per_byte_trees else "node"),
             "node_hash = node_hashes[node]"]
    inputs = []  # names of the stretched probabilities fed to the mixer
    for k in range(context_count):
        lines.append("slot%d = context_hash%d ^ node_hash" % (k, k))
        if modes[k] == INDIRECT:
            lines += ["bit_history%d = table%d[slot%d]" % (k, k, k),
                      "history_p%d = history_map%d[bit_history%d]" % (k, k, k),
                      "stretched_history%d = stretch[history_p%d >> 4]" % (k, k)]
            inputs.append("stretched_history%d" % k)
        elif modes[k] == BOTH:
            lines += ["counter%d = table%d[slot%d]" % (k, k, k),
                      "bit_history%d = counter%d >> 32" % (k, k),
                      "counter%d &= 4294967295" % k,
                      "stretched%d = stretch[counter%d >> 12]" % (k, k),
                      "history_p%d = history_map%d[bit_history%d]" % (k, k, k),
                      "stretched_history%d = stretch[history_p%d >> 4]" % (k, k)]
            inputs += ["stretched%d" % k, "stretched_history%d" % k]
        else:
            lines += ["counter%d = table%d[slot%d]" % (k, k, k),
                      "stretched%d = stretch[counter%d >> 12]" % (k, k)]
            inputs.append("stretched%d" % k)
    if has_match:
        lines += ["if expected_bit >= 0:",
                  "    match_p = match_confidence[match_bucket]",
                  "    if expected_bit:",
                  "        stretched_match = stretch[match_p >> 4]",
                  "    else:",
                  "        stretched_match = -stretch[match_p >> 4]",
                  "else:",
                  "    stretched_match = 0"]
        inputs.append("stretched_match")
    bias_index = len(inputs)
    if previous_byte_mixer:
        def weight(j):
            return "(weight_set[%d] + byte_weight_set[%d])" % (j, j)
    else:
        def weight(j):
            return "weight_set[%d]" % j
    terms = ["%s * %s" % (weight(j), name) for j, name in enumerate(inputs)]
    terms.append("(%s << 8)" % weight(bias_index))
    lines += ["dot = (%s) >> 16" % " + ".join(terms),
              "if dot > 2047:",
              "    dot = 2047",
              "elif dot < -2047:",
              "    dot = -2047",
              "p_mix = squash[dot + 2048]"]
    if apm_rate:
        # Two APMs (by node, and by previous byte and node), interpolating
        # between the 2 nearest buckets; final p = (2 mix + node + 5 byte) / 8.
        lines += ["apm_input = stretch[p_mix] + 2048",
                  "apm_weight = apm_input & 127",
                  "apm_node_index = node * 33 + (apm_input >> 7)",
                  "apm_byte_index = apm_byte_base + apm_node_index",
                  "p_apm_node = (apm_by_node[apm_node_index] * (128 - apm_weight)"
                  " + apm_by_node[apm_node_index + 1] * apm_weight) >> 11",
                  "p_apm_byte = (apm_by_byte[apm_byte_index] * (128 - apm_weight)"
                  " + apm_by_byte[apm_byte_index + 1] * apm_weight) >> 11",
                  "p_final = (2 * p_mix + p_apm_node + p_apm_byte * 5) >> 3",
                  "if p_final < 1:",
                  "    p_final = 1",
                  "elif p_final > 4095:",
                  "    p_final = 4095",
                  # the bucket nearer to the input is the one that learns
                  "apm_node_index += apm_weight >> 6",
                  "apm_byte_index += apm_weight >> 6",
                  "middle = low + ((high - low) >> 12) * p_final"]
    else:
        lines.append("middle = low + ((high - low) >> 12) * p_mix")
    if encoding:
        lines += ["bit = path[depth]", "depth += 1", "if bit:"]
    else:
        lines.append("if code <= middle:")

    def learn(bit):
        out = ["high = middle" if bit else "low = middle + 1",
               "error = %s * learning_rate" % ("(4096 - p_mix)" if bit else "-p_mix")]
        if not encoding:
            out.append("bit = %d" % bit)
        if apm_rate:
            target = (1 << 16) + (1 << apm_rate) - 2 if bit else 0
            out += ["apm_by_node[apm_node_index] += (%d - apm_by_node[apm_node_index]) >> %d"
                    % (target, apm_rate),
                    "apm_by_byte[apm_byte_index] += (%d - apm_by_byte[apm_byte_index]) >> %d"
                    % (target, apm_rate)]
        weight_sets = ("weight_set", "byte_weight_set") if previous_byte_mixer else ("weight_set",)
        mixer_update = []
        for j, name in enumerate(inputs):
            mixer_update.append("step = (%s * error) >> 14" % name)
            mixer_update += ["%s[%d] += step" % (weights, j) for weights in weight_sets]
        mixer_update.append("step = error >> 6")
        mixer_update += ["%s[%d] += step" % (weights, bias_index) for weights in weight_sets]
        if skip_threshold:
            # Well-predicted bits barely move the weights: skip the update.
            out.append("if %s > %d:" % ("4096 - p_mix" if bit else "p_mix", skip_threshold))
            mixer_update = ["    " + line for line in mixer_update]
        out += mixer_update
        for k in range(context_count):
            if modes[k] != DIRECT:
                out.append("history_map%d[bit_history%d] = history_p%d + (%s >> %d)"
                           % (k, k, k, _history_target("history_p%d" % k, bit), HISTORY_RATE))
            if modes[k] == INDIRECT:
                out.append("table%d[slot%d] = history_next[bit_history%d + bit_history%d + %d]"
                           % (k, k, k, k, bit))
                continue
            out.append("count = counter%d & 255" % k)
            new_value = _counter_update(k, bit)
            if modes[k] == BOTH:
                new_value = ("(history_next[bit_history%d + bit_history%d + %d] << 32) | (%s)"
                             % (k, k, bit, new_value))
            out.append("table%d[slot%d] = %s" % (k, k, new_value))
        return ["    " + line for line in out]

    lines += learn(1) + ["else:"] + learn(0)
    lines += range_coder_shift_lines(encoding)
    if has_match:
        # Learn how reliable the expected bit is; leave the expected path
        # once the coded bit disagrees with it.
        lines += ["if expected_bit >= 0:",
                  "    if bit == expected_bit:",
                  "        match_confidence[match_bucket] = match_p + ((65535 - match_p) >> 6)",
                  "        expected_depth += 1",
                  "        if expected_depth < expected_length:",
                  "            expected_bit = expected_path[expected_depth]",
                  "        else:",
                  "            expected_bit = -1",
                  "    else:",
                  "        match_confidence[match_bucket] = match_p - (match_p >> 6)",
                  "        expected_bit = -1",
                  "        match_state_offset = 0"]
    lines += _next_node_lines()
    return lines


def _next_node_lines():
    """Generated statements that follow the coded bit down the tree, leaving
    the node loop at a leaf (child < 0 holds ~byte)."""
    return ["next_node = child[2 * node + bit]",
            "if next_node < 0:",
            "    break",
            "node = next_node"]


def _train_node_code(context_count, modes):
    """Generated statements that only train the context tables on one tree
    decision (no prediction, mixing or coding): used for the fast primer
    pass."""
    lines = ["node_hash = node_hashes[node]", "bit = path[depth]", "depth += 1"]
    for k in range(context_count):
        slot_value = "bit_history%d" % k if modes[k] == INDIRECT else "counter%d" % k
        lines += ["slot%d = context_hash%d ^ node_hash" % (k, k),
                  "%s = table%d[slot%d]" % (slot_value, k, k)]
    for bit in (1, 0):
        out = []
        for k in range(context_count):
            if modes[k] == INDIRECT:
                history_p = "history_map%d[bit_history%d]" % (k, k)
                out += ["%s += %s >> %d" % (history_p, _history_target(history_p, bit),
                                            HISTORY_RATE),
                        "table%d[slot%d] = history_next[bit_history%d + bit_history%d + %d]"
                        % (k, k, k, k, bit)]
                continue
            if modes[k] == BOTH:
                out += ["bit_history%d = counter%d >> 32" % (k, k),
                        "history_p%d = history_map%d[bit_history%d]" % (k, k, k),
                        "history_map%d[bit_history%d] = history_p%d + (%s >> %d)"
                        % (k, k, k, _history_target("history_p%d" % k, bit), HISTORY_RATE),
                        "counter%d &= 4294967295" % k]
            out.append("count = counter%d & 255" % k)
            new_value = _counter_update(k, bit)
            if modes[k] == BOTH:
                new_value = ("(history_next[bit_history%d + bit_history%d + %d] << 32) | (%s)"
                             % (k, k, bit, new_value))
            out.append("table%d[slot%d] = %s" % (k, k, new_value))
        lines += ["if bit:" if bit else "else:"] + ["    " + line for line in out]
    lines += _next_node_lines()
    return lines


def _match_start_lines(sets_per_state):
    """Generated statements, run before each byte, that set up the direct
    match model: the expected byte's path in the tree and the mixer weight
    set for the match length."""
    return ["if match_length:",
            "    expected_path = codes[history[match_pointer]]",
            "    expected_length = len(expected_path)",
            "    expected_depth = 0",
            "    expected_bit = expected_path[0]",
            "    if match_length < 32:",
            "        match_bucket = match_length",
            "    else:",
            "        match_bucket = 32 + min(31, (match_length - 32) >> 3)",
            "    if match_length < 16:",
            "        match_state_offset = %d" % sets_per_state,
            "    elif match_length < 32:",
            "        match_state_offset = %d" % (2 * sets_per_state),
            "    else:",
            "        match_state_offset = %d" % (3 * sets_per_state),
            "else:",
            "    expected_bit = -1",
            "    match_state_offset = 0"]


def _match_update_lines(min_length, has_match_atom):
    """Generated statements, run after each byte, that follow the current
    match or look for a new one.

    match_table maps the last min_length bytes (exact, as an int) to the
    position after their latest occurrence; a new match is measured
    backwards (up to 32 bytes) and then followed while it keeps predicting."""
    key_mask = (1 << (8 * min_length)) - 1
    lines = ["if match_length:",
             "    if history[match_pointer] == byte:",
             "        match_length += 1",
             "        match_pointer += 1",
             "    else:",
             "        match_length = 0",
             "match_key = last_bytes & %d" % key_mask,
             "if not match_length:",
             "    match_pointer = match_table.get(match_key, 0)",
             "    if match_pointer:",
             "        match_length = %d" % min_length,
             "        while (match_length < 32 and match_pointer > match_length and",
             "               history[match_pointer - match_length - 1]"
             " == history[position - match_length]):",
             "            match_length += 1",
             "match_table[match_key] = position + 1"]
    if has_match_atom:
        lines += ["if match_length:",
                  "    length_bucket = match_length if match_length < 16"
                  " else 16 + min(15, match_length >> 4)",
                  "    match_value = history[match_pointer] | (length_bucket << 8)",
                  "else:",
                  "    match_value = 65536"]
    return lines


def tree_kernel_source(codec, encoding, train=False):
    """Python source of the coding loop for ``codec``'s settings: encoder or
    decoder, or (train=True) the fast primer pass that only trains the
    context tables."""
    contexts = codec.contexts
    modes = codec.modes()
    context_count = len(contexts)
    has_word = any(kind == WORD for context in contexts for kind, _ in context)
    match_atom_lengths = [arg for context in contexts for kind, arg in context if kind == MATCH]
    has_match_atom = bool(match_atom_lengths)
    has_match = bool(codec.match_min_length)
    min_length = 0
    if has_match_atom or has_match:
        min_length = max(match_atom_lengths + [codec.match_min_length])
    has_previous_word = any(atom == (WORD, 1) for context in contexts for atom in context)
    # With one tree per previous byte, the tree arguments are lists of 256.
    tree_names = (("unused_hashes", "trees", "unused_codes") if codec.pair_weight
                  else ("node_hashes", "child", "codes"))
    head = ("def kernel(start, end, history, tables, weights, stretch, squash, %s, "
            "rate, count_increments, learning_rate, slot_mask, apm_by_node, apm_by_byte, "
            "%s, %s, match_confidence, byte_weight_sets, history_maps, history_next, "
            "state, %s):" % (tree_names + ("low, high, out" if encoding
                                           else "low, high, code, buf, pos",)))
    lines = ["table%d = tables[%d]" % (k, k) for k in range(context_count)]
    lines += ["history_map%d = history_maps[%d]" % (k, k)
              for k in range(context_count) if modes[k] != DIRECT]
    lines += ["increments%d = count_increments[%d]" % (k, k)
              for k in range(context_count) if modes[k] != INDIRECT]
    if encoding:
        lines.append("out_append = out.append")
    else:
        lines.append("next_byte = chain(buf[pos:], repeat(255)).__next__")
    lines.append("word_hash, match_pointer, match_length, match_table, last_bytes, "
                 "previous_word = state")
    if has_match_atom:
        lines.append("match_value = 65536")
    lines.append("for position in range(start, end):")

    body = []
    if codec.pair_weight:
        body.append("child, codes, node_hashes, weight_sets = trees[last_bytes & 255]")
    shift = 64 - codec.table_bits
    for context_index, context in enumerate(contexts):
        if len(context) == 1 and context[0][0] == ORDER and 1 <= context[0][1] <= 8:
            # Previous k bytes straight from the rolling register last_bytes,
            # hashed with one multiply (top bits of the 64-bit product).
            seed = ((context_index + 1) * 0x2545F4914F6CDD1D) & MASK64
            body.append("context_hash%d = (((last_bytes & %d) ^ %d) * %d & %d) >> %d"
                        % (context_index, (1 << (8 * context[0][1])) - 1, seed, HASH_MUL,
                           MASK64, shift))
        elif codec.pair_weight and len(context) == 1 and context[0][0] == WORD:
            # (TreeContextMixCodec2 only, so older plans keep their hashes.)
            # The word hash, or the word pair, hashed with one multiply.
            seed = ((context_index + 1) * 0x2545F4914F6CDD1D) & MASK64
            value = "word_hash"
            if context[0][1] == 1:
                value = "(word_hash + previous_word * %d)" % WORD_PAIR_MUL
            body.append("context_hash%d = ((%s ^ %d) * %d & %d) >> %d"
                        % (context_index, value, seed, HASH_MUL, MASK64, shift))
        else:
            body += context_hash_lines(context_index, context)
    if codec.apm_rate:
        body.append("apm_byte_base = (last_bytes & 255) * %d" % (NODE_SETS * 33))
    if encoding:
        body += ["path = codes[history[position]]", "depth = 0"]
    body += ["node = 0", "while True:"]
    if train:
        body += ["    " + line for line in _train_node_code(context_count, modes)]
    else:
        if codec.previous_byte_mixer:
            body.insert(-2, "byte_weight_set = byte_weight_sets[last_bytes & 255]")
        if has_match:
            body[-2:-2] = _match_start_lines(TREE_WEIGHT_SETS if codec.pair_weight
                                             else NODE_SETS)
        else:
            body.insert(-2, "match_state_offset = 0")
        body += ["    " + line for line in _node_code(context_count, encoding, codec.apm_rate,
                                                        has_match, codec.previous_byte_mixer,
                                                        modes, codec.skip_threshold,
                                                        bool(codec.pair_weight))]
    body.append("byte = ~next_node")
    if not encoding:
        body.append("history[position] = byte")
    body.append("last_bytes = ((last_bytes << 8) | byte) & %d" % MASK64)
    if min_length and train:
        # Training only records where each min_length-byte string last
        # occurred (so the data can match into the primer); no match is
        # followed.
        body.append("match_table[last_bytes & %d] = position + 1" % ((1 << (8 * min_length)) - 1))
    elif min_length:
        body += _match_update_lines(min_length, has_match_atom)
    if has_word:
        body += word_update_lines(has_previous_word)
    lines += ["    " + line for line in body]
    lines.append("state[:] = [word_hash, match_pointer, match_length, match_table, last_bytes, "
                 "previous_word]")
    lines.append("return (low, high)" if encoding else "return None")
    return "\n".join([head] + ["    " + line for line in lines]) + "\n"


def build_tree_kernel(codec, encoding, train=False):
    """Compiles tree_kernel_source at run time and returns the kernel."""
    return compile_kernel(tree_kernel_source(codec, encoding, train), "<tree-kernel>")
