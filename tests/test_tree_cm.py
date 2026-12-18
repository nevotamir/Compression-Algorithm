"""
Author: Nevo Tamir & other contributers in the future
Date:   17/12/2026

Description:
    Round-trip tests for the Huffman-tree context-mixing codec (tree_cm.py):
    edge cases of the tree (one symbol, all 256 symbols, very skewed counts
    that hit the 15-bit code length limit), every context mode, the match
    model, the APM stages and the primer (including data whose alphabet
    lacks most primer bytes), plus the codec's header round trip. The same
    for TreeContextMixCodec2 (one tree per previous byte), and checks that
    its trees are complete prefix codes.
    Run with:  uv run python -m unittest discover -s tests
"""

# ---- Imports ---- #

import os
import random
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

from cm_codec import BYTE, MEAN, ORDER, POS, WORD  # noqa: E402
from primer import PRIMERS  # noqa: E402
from tree_cm import (BOTH, INDIRECT, MAX_CODE_LEN, PRIMER_FAST,  # noqa: E402
                     TOP_DISTANCES, TreeContextMixCodec, TreeContextMixCodec2, build_tree,
                     context_trees, huffman_lengths, tree_from_weights)


# ---- Constants ---- #

TEXT_CONTEXTS = [[(ORDER, 1)], [(ORDER, 2)], [(ORDER, 3)], [(ORDER, 4)], [(WORD, 0)]]
PAIR_CONTEXTS = TEXT_CONTEXTS + [[(WORD, 1)]]


# ---- Classes ---- #

class TreeCodecRoundTrip(unittest.TestCase):
    def check(self, codec, data):
        payload = codec.encode(data)
        self.assertEqual(codec.decode(payload, len(data)), data)
        return payload

    def inputs(self):
        rng = random.Random(5)
        words = ["the", "Entropy", "of", "[[link]]", "a", "\n", "data", "1984"]
        text = " ".join(rng.choice(words) for _ in range(1500)).encode()
        # Fibonacci-like counts force Huffman codes longer than MAX_CODE_LEN.
        skewed = bytearray()
        count, next_count = 1, 1
        for symbol in range(24):
            skewed += bytes([symbol]) * count
            count, next_count = next_count, min(count + next_count, 3000)
        rng.shuffle(skewed)
        return [b"", b"x", b"\x00" * 300, b"ab" * 200, bytes(range(256)) * 3,
                bytes(rng.randrange(256) for _ in range(3000)), text, bytes(skewed)]

    def test_text_plan_options(self):
        variants = [
            dict(),
            dict(match_min_length=5, previous_byte_mixer=1, skip_threshold=60),
            dict(match_min_length=5, primer=2, context_modes=(INDIRECT << 6) | (INDIRECT << 8)),
            dict(apm_rate=7, context_modes=(BOTH << 0) | (INDIRECT << 4),
                 counter_limits=[255, 20, 5, 30, 30]),
        ]
        for options in variants:
            codec = TreeContextMixCodec(TEXT_CONTEXTS, table_bits=16, **options)
            for data in self.inputs():
                with self.subTest(options=options, length=len(data)):
                    self.check(codec, data)

    def test_trees_per_previous_byte(self):
        variants = [
            dict(),  # no primer: every previous byte has the same tree shape
            dict(match_min_length=5, primer=2, previous_byte_mixer=1, skip_threshold=60,
                 context_modes=(INDIRECT << 6) | (INDIRECT << 8)),
            dict(match_min_length=5, primer=3 | PRIMER_FAST, pair_weight=16, pair_minimum=1),
            dict(apm_rate=7, primer=1, context_modes=(BOTH << 0) | (INDIRECT << 10),
                 pair_minimum=1000),
        ]
        for options in variants:
            codec = TreeContextMixCodec2(PAIR_CONTEXTS, table_bits=16, **options)
            for data in self.inputs():
                with self.subTest(options=options, length=len(data)):
                    self.check(codec, data)

    def test_trees_need_fewer_bytes_than_one_tree(self):
        # English text with the primer: the same model through one tree per
        # previous byte must not be larger than through a single tree.
        text = PRIMERS[1][2000:8000]
        options = dict(table_bits=18, match_min_length=5, primer=2, previous_byte_mixer=1)
        one_tree = TreeContextMixCodec(TEXT_CONTEXTS, **options)
        many_trees = TreeContextMixCodec2(TEXT_CONTEXTS, **options)
        self.assertLessEqual(len(self.check(many_trees, text)),
                             len(self.check(one_tree, text)) + 16)

    def test_record_contexts(self):
        codec = TreeContextMixCodec([[(POS, 2), (BYTE, 1)], [(POS, 2), (ORDER, 2)],
                                     [(POS, 2), (MEAN, 2 + (32 << 8))]],
                                    table_bits=16, apm_rate=7, previous_byte_mixer=1)
        rng = random.Random(9)
        data = bytes(byte for _ in range(2000)
                     for byte in (0, 48 * rng.randrange(4) + rng.randrange(3)))
        self.check(codec, data)

    def test_primer_helps_english(self):
        text = (b"The town was founded in 1851 and it is the county seat. "
                b"See also [[List of towns]] and [[Category:Towns]].\n") * 3
        plain = TreeContextMixCodec(TEXT_CONTEXTS, table_bits=18, match_min_length=5)
        primed = TreeContextMixCodec(TEXT_CONTEXTS, table_bits=18, match_min_length=5, primer=2)
        self.assertLess(len(self.check(primed, text)), len(self.check(plain, text)))

    def test_header_round_trip(self):
        codec = TreeContextMixCodec(TEXT_CONTEXTS, counter_limits=[30, 30, 20, 10, 60],
                                    learning_rate=5, apm_rate=6, match_min_length=5, primer=2,
                                    previous_byte_mixer=1, context_modes=INDIRECT << 8,
                                    skip_threshold=60)
        out = bytearray()
        codec.write_params(out)
        read_back, pos = TreeContextMixCodec.read_params(bytes(out), 0)
        self.assertEqual(pos, len(out))
        self.assertEqual(vars(read_back), vars(codec))

    def test_header_round_trip_trees(self):
        codec = TreeContextMixCodec2(PAIR_CONTEXTS, learning_rate=5, apm_rate=0,
                                     match_min_length=5, primer=3 | PRIMER_FAST,
                                     previous_byte_mixer=1, context_modes=INDIRECT << 8,
                                     skip_threshold=60, pair_weight=300, pair_minimum=5)
        out = bytearray()
        codec.write_params(out)
        read_back, pos = TreeContextMixCodec2.read_params(bytes(out), 0)
        self.assertEqual(pos, len(out))
        self.assertIsInstance(read_back, TreeContextMixCodec2)
        self.assertEqual(vars(read_back), vars(codec))


class HuffmanTree(unittest.TestCase):
    def test_length_limit_and_prefix_code(self):
        counts = [0] * 256
        count, next_count = 1, 1
        for symbol in range(40):
            counts[symbol] = count
            count, next_count = next_count, count + next_count
        code_lengths = huffman_lengths(counts)
        self.assertLessEqual(max(code_lengths), MAX_CODE_LEN)
        # Kraft sum 1: a complete prefix code
        self.assertEqual(sum(2.0 ** -length for length in code_lengths if length), 1.0)
        child, codes = build_tree(code_lengths)
        for symbol in range(40):
            node = 0
            for bit in codes[symbol]:
                node = child[2 * node + bit]
            self.assertEqual(~node, symbol)

    def check_tree(self, child, codes, symbols):
        """Every symbol's code leads to its leaf, and every node is used."""
        reached = set()
        for symbol in symbols:
            node = 0
            for bit in codes[symbol]:
                reached.add(node)
                node = child[2 * node + bit]
            self.assertEqual(~node, symbol)
        self.assertEqual(len(reached), max(1, len(symbols) - 1))
        self.assertEqual(len(child), 2 * max(1, len(symbols) - 1))

    def test_tree_from_weights(self):
        rng = random.Random(3)
        for symbol_count in (1, 2, 3, 17, 256):
            symbols = rng.sample(range(256), symbol_count)
            weights = [0] * 256
            for symbol in symbols:
                weights[symbol] = rng.randrange(1, 1 << rng.randrange(1, 20))
            child, codes = tree_from_weights(weights)
            self.check_tree(child, codes, symbols)
            # heavier symbols never sit deeper than lighter ones
            by_weight = sorted(symbols, key=lambda symbol: weights[symbol])
            if symbol_count > 1:
                self.assertGreaterEqual(len(codes[by_weight[0]]), len(codes[by_weight[-1]]))
            # the same with some of the symbols grouped under one subtree
            for group_size in (1, symbol_count // 2, symbol_count):
                grouped = sorted((symbol, rng.randrange(1, 50))
                                 for symbol in symbols[:group_size])
                child, codes = tree_from_weights(weights, grouped)
                self.check_tree(child, codes, symbols)

    def test_context_trees(self):
        text = PRIMERS[1][:6000]
        counts = [0] * 256
        for byte in text + bytes(range(200, 210)):  # ten bytes the primer never has
            counts[byte] += 1
        code_lengths = huffman_lengths(counts)
        symbols = [symbol for symbol in range(256) if code_lengths[symbol]]
        trees = context_trees(code_lengths, text, 256, 8, (1 << 16) - 1)
        self.assertEqual(len(trees), 256)
        for child, codes, node_hashes, weight_sets in trees:
            self.check_tree(child, codes, symbols)
            self.assertEqual(len(node_hashes), len(child) // 2)
            self.assertEqual(len(weight_sets), len(child) // 2)
            self.assertLess(max(weight_sets), 256 * TOP_DISTANCES)
        # A byte that nearly always follows another sits right under the root
        # of that byte's tree: take the most one-sided frequent pair.
        followers = {}
        for previous, byte in zip(text, text[1:]):
            followers.setdefault(previous, [0] * 256)[byte] += 1
        share, previous, byte = max((max(row) / sum(row), previous, row.index(max(row)))
                                    for previous, row in followers.items() if sum(row) >= 50)
        self.assertGreater(share, 0.5)
        self.assertEqual(len(trees[previous][1][byte]), 1)
        # a previous byte the primer never has gets the shared tree
        self.assertIs(trees[205], trees[206])


# ---- Functions ---- #

if __name__ == "__main__":
    unittest.main()
