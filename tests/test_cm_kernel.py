"""
Author: Nevo Tamir & other contributers in the future
Date:   17/12/2026

Description:
    Bit-exactness test for the generated context-mixing kernel.

    cm_codec.py codes data through a kernel that is generated per context list
    (loops unrolled, hashing and arithmetic coder inlined). This file keeps the
    original straightforward model loop as a reference and checks that the
    kernel produces byte-identical output for every atom kind, so a speed-up
    can never silently change the compressed format or the sizes.
    Run with:  uv run python -m unittest discover -s tests
"""

# ---- Imports ---- #

import os
import random
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

from cm_codec import (AVG, BYTE, EXTRAP, GRAD, GRADQ, HASH_MUL, MASK64, MATCH,  # noqa: E402
                      MEAN, ORDER, POS, QBYTE, WORD, WORD_PAIR_MUL, ContextMixCodec,
                      logistic_tables)
from rangecoder import BinaryDecoder, BinaryEncoder  # noqa: E402


# ---- Constants ---- #

CONTEXT_LISTS = [
    [[]],                                               # order 0
    [[(ORDER, 1)], [(ORDER, 2)]],
    [[(ORDER, 1)], [(ORDER, 3)], [(WORD, 0)]],
    [[(POS, 2), (BYTE, 1)], [(POS, 2), (ORDER, 2)], [(POS, 2), (BYTE, 2)]],
    [[(BYTE, 1)], [(BYTE, 7)], [(GRAD, 7)]],
    [[(AVG, 5), (POS, 3)], [(ORDER, 6)], [(ORDER, 0), (BYTE, 3)], [(ORDER, 9)]],
    [[(ORDER, 1)], [(MATCH, 3)], [(WORD, 0)]],
    [[(QBYTE, 8 + 2), (QBYTE, 7 * 8 + 3)], [(POS, 2), (MEAN, 2 + (5 << 8))], [(MATCH, 5)]],
    [[(EXTRAP, 8 + 3), (EXTRAP, 7 * 8 + 2)], [(GRADQ, 7 * 8 + 2)], [(ORDER, 2)]],
    [[(ORDER, 1)], [(WORD, 0)], [(WORD, 1)]],           # word and word pair
]

# (table_bits, counter_limit, learning_rate, apm, counter_rate) tried with
# every context list.
PARAMS = ((22, 30, 6, 0, (10, 15)), (12, 5, 3, 7, (6, 11)), (16, 30, 9, 5 + 16, (10, 20)))


# ---- Classes ---- #

class KernelMatchesReference(unittest.TestCase):
    def test_identical_output(self):
        rng = random.Random(7)
        text = " ".join(rng.choice(["the", "Data", "of", "ENTROPY", "a1"])
                        for _ in range(600)).encode()
        blobs = [b"", b"x", bytes(range(256)) * 3, text,
                 bytes(rng.getrandbits(8) for _ in range(2000)),
                 bytes((i * i // 7) & 255 for i in range(3000))]
        for contexts in CONTEXT_LISTS:
            for params in PARAMS:
                codec = ContextMixCodec(contexts, *params)
                for data in blobs:
                    fast = codec.encode(data)
                    self.assertEqual(fast, reference_encode(codec, data),
                                     "%s %r len %d" % (codec.describe(), params, len(data)))
                    self.assertEqual(codec.decode(fast, len(data)), data)
                    self.assertEqual(reference_decode(codec, fast, len(data)), data)


# ---- Functions ---- #

def reference_hashes(contexts, history, position, word_hash, previous_word, match_value):
    """One 64-bit hash per context for the byte at ``position``."""
    hashes = []
    for context_index, context in enumerate(contexts):
        h = (context_index + 1) * 0x2545F4914F6CDD1D
        for kind, arg in context:
            if kind == ORDER:
                first = max(0, position - arg)
                value = (int.from_bytes(history[first:position], "little")
                         + (1 << (8 * (position - first))))
            elif kind == BYTE:
                value = history[position - arg] if position >= arg else 256
            elif kind == POS:
                value = position % arg
            elif kind == WORD:
                # arg 1: the current word together with the word before it
                value = word_hash + arg * previous_word * WORD_PAIR_MUL
            elif kind == MATCH:
                value = match_value
            elif kind == QBYTE:
                distance = arg >> 3
                value = history[position - distance] >> (arg & 7) if position >= distance else 256
            elif kind == MEAN:
                stride, count = arg & 255, arg >> 8
                if position >= stride * count:
                    value = 4 * sum(history[position - stride * k]
                                    for k in range(1, count + 1)) // count
                else:
                    value = 1024
            elif kind == EXTRAP:
                distance = arg >> 3
                near = history[position - distance] if position >= distance else 0
                far = history[position - 2 * distance] if position >= 2 * distance else 0
                value = min(255, max(0, 2 * near - far)) >> (arg & 7)
            else:  # GRAD, GRADQ or AVG
                width = arg >> 3 if kind == GRADQ else arg
                left = history[position - 1] if position >= 1 else 0
                above = history[position - width] if position >= width else left
                if kind == AVG:
                    value = (left + above) >> 1
                else:
                    above_left = history[position - width - 1] if position > width else above
                    value = min(255, max(0, left + above - above_left))
                    if kind == GRADQ:
                        value >>= arg & 7
            h = ((h ^ value) * HASH_MUL + kind) & MASK64
        hashes.append((h >> 20) ^ (h >> 41))
    return hashes


def reference_run(codec, history, n, encoder, decoder):
    """The original, unspecialised model loop of ContextMixCodec."""
    context_count = len(codec.contexts)
    slot_mask = (1 << codec.table_bits) - 1
    tables = [[2048 << 10] * (slot_mask + 1) for _ in range(context_count)]
    weights = [[(1 << 16) * 3 // 10] * context_count for _ in range(256)]
    slope, base = codec.counter_rate
    rate = [65536 * 10 // (slope * count + base) for count in range(64)]
    stretch, squash = logistic_tables()
    slots = [0] * context_count
    stretched = [0] * context_count
    word_hash = previous_word = 0
    match_min_length = max([arg for context in codec.contexts
                            for kind, arg in context if kind == MATCH] or [0])
    match_table, match_pointer, match_length, match_value = {}, 0, 0, 1 << 16
    apm_rate, apm_order = codec.apm & 15, codec.apm >> 4
    apm_initial_row = [squash[min(4095, (bucket - 16) * 128 + 2048)] * 16
                       for bucket in range(33)]
    apm_rows = {}
    for position in range(n):
        hashes = reference_hashes(codec.contexts, history, position, word_hash,
                                  previous_word, match_value)
        previous_byte = history[position - 1] if position and apm_order else 0
        partial = 1  # bits of the byte coded so far, after a leading 1
        for bit_index in range(7, -1, -1):
            weight_set = weights[partial]
            dot = 0
            for k in range(context_count):
                slots[k] = (hashes[k] + partial * 0x9E3779B1) & slot_mask
                stretched[k] = stretch[tables[k][slots[k]] >> 10]
                dot += weight_set[k] * stretched[k]
            dot = max(-2047, min(2047, dot >> 16))
            p_mix = squash[dot + 2048]
            p_final = p_mix
            if codec.apm:
                row = apm_rows.setdefault(previous_byte * 256 + partial, list(apm_initial_row))
                apm_input = stretch[p_mix] + 2048
                bucket, apm_weight = apm_input >> 7, apm_input & 127
                p_apm = (row[bucket] * (128 - apm_weight) + row[bucket + 1] * apm_weight) >> 11
                p_final = max(1, min(4095, (p_mix + 3 * p_apm) >> 2))
            if encoder is not None:
                bit = (history[position] >> bit_index) & 1
                encoder.encode(bit, p_final)
            else:
                bit = decoder.decode(p_final)
            if codec.apm:
                target = ((1 << 16) + (1 << apm_rate) - 2) if bit else 0
                nearest = bucket + (apm_weight >> 6)
                row[nearest] += (target - row[nearest]) >> apm_rate
            error = ((bit << 12) - p_mix) * codec.learning_rate
            for k in range(context_count):
                weight_set[k] += (stretched[k] * error) >> 14
                slot_value = tables[k][slots[k]]
                count, probability = slot_value & 63, slot_value >> 6
                probability += (((65535 if bit else 0) - probability) * rate[count]) >> 16
                tables[k][slots[k]] = (probability << 6) | min(count + 1, codec.counter_limit)
            partial = (partial << 1) | bit
        byte = partial & 0xFF
        history[position] = byte
        if match_min_length:
            match_table, match_pointer, match_length, match_value = reference_match(
                history, position, match_min_length, match_table, match_pointer, match_length)
        byte = byte + 32 if 65 <= byte <= 90 else byte
        if 97 <= byte <= 122:
            word_hash = (word_hash * 263 + byte) & 0xFFFFFFFF
        else:
            if word_hash:
                previous_word = word_hash  # the word that just ended
            word_hash = 0


def reference_match(history, position, min_length, match_table, match_pointer, match_length):
    """Match model state after the byte at ``position``: (table, pointer,
    length, atom value)."""
    if match_length and history[match_pointer] == history[position]:
        match_length += 1
        match_pointer += 1
    else:
        match_length = 0
    if position >= min_length - 1:
        key = bytes(history[position - min_length + 1:position + 1])
        if not match_length and key in match_table:
            match_pointer = match_table[key]
            match_length = 1
            while (match_length < 32 and match_pointer - match_length > 0
                   and history[match_pointer - match_length - 1]
                   == history[position - match_length]):
                match_length += 1
        match_table[key] = position + 1
    if not match_length:
        return match_table, match_pointer, match_length, 65536
    if match_length < 16:
        bucket = match_length
    elif match_length < 256:
        bucket = 16 + (match_length >> 3)
    else:
        bucket = 48
    return match_table, match_pointer, match_length, history[match_pointer] | (bucket << 8)


def reference_encode(codec, data):
    encoder = BinaryEncoder()
    reference_run(codec, bytearray(data), len(data), encoder, None)
    return encoder.finish()


def reference_decode(codec, payload, n):
    history = bytearray(n)
    reference_run(codec, history, n, None, BinaryDecoder(payload))
    return bytes(history)


if __name__ == "__main__":
    unittest.main()
