"""
Author: Nevo Tamir & other contributers in the future
Date:   17/12/2026

Description:
    Context-mixing model for quantized JPEG DCT coefficients (the part of
    JPEG recompression that actually saves bytes; packJPG / Lepton style).

    Each 8x8 block is coded in this order, every value as a few binary
    decisions with an adaptive probability:
      1. how many of the 49 interior coefficients (row >= 1 and col >= 1) are
         non-zero, predicted from the same count in the blocks above / left;
      2. the interior coefficients in zigzag order until that many non-zeros
         are seen: a zero flag, then the magnitude (bit length in unary, then
         the lower bits) and the sign;
      3. the first row and first column ("edges"). The interior is known now,
         so assuming the image is smooth across the block border gives a
         numeric prediction of each edge coefficient from the neighbouring
         block (Lepton-style edge prediction, via 1-D DCT profiles). Its size
         and sign are used as contexts;
      4. the DC value, predicted the same way from both borders.

    Smooth across the border means: extrapolate the neighbour's last two
    pixel rows (or columns) linearly to the border, do the same with this
    block's first two, and ask that both meet. Only the two-row slope makes
    this better than simply asking the edge pixels to be equal: on the course
    JPEG sample the coefficients take ~1.3% fewer bytes.
    Contexts use the neighbouring blocks above and to the left, the position
    in the block and what was already coded in this block. Two or three
    contexts per decision are combined by a small logistic mixer.

    The same ``code_scan`` runs in the encoder (values known, bits passed in)
    and in the decoder (bits come back from the arithmetic decoder and the
    values are rebuilt from them), so both sides see identical statistics.
"""

# ---- Imports ---- #

import math

from cm_codec import logistic_tables
from jpeg_format import ZIGZAG


# ---- Constants ---- #

# Counter update: the n-th update moves p by 1/(n + 1.6) of the error, up to
# a limit, so rare contexts learn fast and frequent ones settle.
COUNT_LIMIT = 127
RATE = [int(65536 / (n + 1.6)) for n in range(COUNT_LIMIT + 1)]
MIXER_LEARNING_RATE = 6
INITIAL_WEIGHT = (1 << 16) * 3 // 10

# Interior coefficients (row >= 1, col >= 1): (zigzag index, natural index).
INTERIOR = tuple((k, ZIGZAG[k]) for k in range(1, 64)
                 if ZIGZAG[k] >> 3 and ZIGZAG[k] & 7)
INTERIOR_NATURAL = tuple(natural for _, natural in INTERIOR)

# Edge prediction weights, scaled by 4096. _basis(y, w) is the 1-D DCT basis
# function w at pixel row y (up to a constant factor). A profile weighted by
# 1.5 * row 7 - 0.5 * row 6 is the neighbour's pixel row extrapolated half a
# pixel to the border; 1.5 * row 0 - 0.5 * row 1 does the same for this block.
# Dividing by the DC basis (1/sqrt 2) turns pixel units into DC units.
_ROOT_HALF = 1 / math.sqrt(2)


def _basis(y, w):
    return (_ROOT_HALF if w == 0 else 1.0) * math.cos((2 * y + 1) * w * math.pi / 16)


NEIGHBOUR_WEIGHTS = [int(round(4096 * (1.5 * _basis(7, w) - 0.5 * _basis(6, w)) / _ROOT_HALF))
                     for w in range(8)]
CURRENT_WEIGHTS = [0] + [int(round(4096 * (1.5 * _basis(0, w) - 0.5 * _basis(1, w)) / _ROOT_HALF))
                         for w in range(1, 8)]

# Counter tables, all in one list: name -> size; offsets assigned below.
# "size" is the bit length of a magnitude, "mantissa" its lower bits.
_TABLE_SIZES = (
    # 1. interior non-zero count
    ("count_by_prediction", 2 * 15 * 64), ("count_by_above", 3 * 22 * 64),
    ("count_by_left", 3 * 22 * 64),
    # 2. interior coefficients
    ("zero_by_neighbours", 2 * 64 * 8 * 10), ("zero_by_in_block", 2 * 64 * 16 * 4),
    ("zero_by_neighbour_sizes", 2 * 24 * 8 * 8),
    ("size_by_neighbours", 2 * 17 * 10 * 11), ("size_by_in_block", 2 * 24 * 16 * 11),
    ("size_by_neighbour_sizes", 2 * 16 * 16 * 11),
    ("mantissa_by_size", 2 * 12 * 12 * 10), ("mantissa_by_position", 2 * 64 * 12 * 12),
    ("sign", 2 * 64),
    # 3. edges
    ("edge_count_by_neighbour", 2 * 2 * 9 * 8), ("edge_count_by_interior", 2 * 2 * 16 * 8),
    ("edge_zero_by_prediction", 2 * 2 * 8 * 9 * 4), ("edge_zero_by_neighbour", 2 * 2 * 8 * 8),
    ("edge_zero_by_interior", 2 * 2 * 9 * 8),
    ("edge_size_by_prediction", 2 * 2 * 8 * 9 * 11), ("edge_size_by_neighbour", 2 * 8 * 16 * 11),
    ("edge_mantissa", 2 * 12 * 12 * 9), ("edge_sign", 2 * 3 * 9 * 5),
    # 4. DC
    ("dc_size_by_spread", 2 * 13 * 21), ("dc_size_by_interior", 2 * 13 * 21),
    ("dc_sign", 2), ("dc_mantissa", 2 * 17 * 2),
    # model version 2 only:
    ("size_by_count", 2 * 64 * 64 * 11), ("sign_by_neighbours", 2 * 64 * 9),
    ("sign_by_in_block", 2 * 64 * 9),
    # model version 3 only:
    ("zero_by_remaining", 2 * 64 * 50), ("edge_size_by_position", 2 * 2 * 8 * 11),
    ("edge_mantissa_by_position", 2 * 2 * 8 * 12 * 12),
)
TABLE_OFFSETS = {}
TABLE_SIZE = 0
for _name, _size in _TABLE_SIZES:
    TABLE_OFFSETS[_name] = TABLE_SIZE
    TABLE_SIZE += _size

# Mixer weight sets (3 weights each, the 4-input sets use 4 of them).
_WEIGHT_SET_COUNTS = (("count", 64), ("zero", 8), ("size", 2 * 11), ("mantissa", 2),
                      ("edge_count", 8), ("edge_zero", 4), ("edge_size", 2 * 11),
                      ("dc_size", 21),
                      # model version 2 only:
                      ("size_v2", 2 * 11 * 4 // 3 + 1), ("sign_v2", 2 * 64),
                      # model version 3 only:
                      ("zero_v3", 2 * 8 * 4 * 4 // 3 + 1), ("edge_size_v3", 2 * 2 * 11),
                      ("edge_mantissa_v3", 2 * 2 * 12))
WEIGHT_OFFSETS = {}
WEIGHT_SETS = 0
for _name, _size in _WEIGHT_SET_COUNTS:
    WEIGHT_OFFSETS[_name] = WEIGHT_SETS * 3
    WEIGHT_SETS += _size


# ---- Classes ---- #

class BitCoder(object):
    """Adaptive binary probabilities + 2/3/4-input mixer + arithmetic coder.

    ``encoder`` is a rangecoder.BinaryEncoder or None; ``decoder`` a
    BinaryDecoder or None. Each ``codeN`` call codes ``bit`` (encoder) or
    returns the decoded bit (decoder), then updates the model. Counters are
    16-bit probability << 7 | 7-bit update count. code2/3/4 are written out
    per input count because this is the innermost loop of the JPEG codec."""

    def __init__(self, encoder=None, decoder=None, table_size=TABLE_SIZE,
                 weight_sets=WEIGHT_SETS):
        # table_size / weight_sets: other models (count_table_model) reuse
        # the coder with tables of their own size
        self.counters = [32768 << 7] * table_size
        self.weights = [INITIAL_WEIGHT] * (weight_sets * 3)
        self.stretch, self.squash = logistic_tables()
        self.decoding = decoder is not None
        self.encode_bit = encoder.encode if encoder is not None else None
        self.decode_bit = decoder.decode if decoder is not None else None

    def code1(self, index, bit):
        """One counter, no mixing."""
        counters = self.counters
        counter = counters[index]
        probability = counter >> 7
        p_coded = probability >> 4
        if p_coded < 1:
            p_coded = 1
        elif p_coded > 4095:
            p_coded = 4095
        if self.decoding:
            bit = self.decode_bit(p_coded)
        else:
            self.encode_bit(bit, p_coded)
        count = counter & 127
        if bit:
            probability += ((65535 - probability) * RATE[count]) >> 16
        else:
            probability -= (probability * RATE[count]) >> 16
        if count < COUNT_LIMIT:
            count += 1
        counters[index] = (probability << 7) | count
        return bit

    def code2(self, index0, index1, weight_index, bit):
        counters = self.counters
        weights = self.weights
        stretch = self.stretch
        counter0 = counters[index0]
        counter1 = counters[index1]
        stretched0 = stretch[counter0 >> 11]
        stretched1 = stretch[counter1 >> 11]
        dot = (weights[weight_index] * stretched0
               + weights[weight_index + 1] * stretched1) >> 16
        if dot > 2047:
            dot = 2047
        elif dot < -2047:
            dot = -2047
        p_mix = self.squash[dot + 2048]
        if self.decoding:
            bit = self.decode_bit(p_mix)
        else:
            self.encode_bit(bit, p_mix)
        error = ((bit << 12) - p_mix) * MIXER_LEARNING_RATE
        weights[weight_index] += (stretched0 * error) >> 14
        weights[weight_index + 1] += (stretched1 * error) >> 14
        if bit:
            count = counter0 & 127
            probability = counter0 >> 7
            probability += ((65535 - probability) * RATE[count]) >> 16
            counters[index0] = (probability << 7) | (count + 1 if count < COUNT_LIMIT else count)
            count = counter1 & 127
            probability = counter1 >> 7
            probability += ((65535 - probability) * RATE[count]) >> 16
            counters[index1] = (probability << 7) | (count + 1 if count < COUNT_LIMIT else count)
        else:
            count = counter0 & 127
            probability = counter0 >> 7
            probability -= (probability * RATE[count]) >> 16
            counters[index0] = (probability << 7) | (count + 1 if count < COUNT_LIMIT else count)
            count = counter1 & 127
            probability = counter1 >> 7
            probability -= (probability * RATE[count]) >> 16
            counters[index1] = (probability << 7) | (count + 1 if count < COUNT_LIMIT else count)
        return bit

    def code3(self, index0, index1, index2, weight_index, bit):
        counters = self.counters
        weights = self.weights
        stretch = self.stretch
        counter0 = counters[index0]
        counter1 = counters[index1]
        counter2 = counters[index2]
        stretched0 = stretch[counter0 >> 11]
        stretched1 = stretch[counter1 >> 11]
        stretched2 = stretch[counter2 >> 11]
        dot = (weights[weight_index] * stretched0
               + weights[weight_index + 1] * stretched1
               + weights[weight_index + 2] * stretched2) >> 16
        if dot > 2047:
            dot = 2047
        elif dot < -2047:
            dot = -2047
        p_mix = self.squash[dot + 2048]
        if self.decoding:
            bit = self.decode_bit(p_mix)
        else:
            self.encode_bit(bit, p_mix)
        error = ((bit << 12) - p_mix) * MIXER_LEARNING_RATE
        weights[weight_index] += (stretched0 * error) >> 14
        weights[weight_index + 1] += (stretched1 * error) >> 14
        weights[weight_index + 2] += (stretched2 * error) >> 14
        if bit:
            count = counter0 & 127
            probability = counter0 >> 7
            probability += ((65535 - probability) * RATE[count]) >> 16
            counters[index0] = (probability << 7) | (count + 1 if count < COUNT_LIMIT else count)
            count = counter1 & 127
            probability = counter1 >> 7
            probability += ((65535 - probability) * RATE[count]) >> 16
            counters[index1] = (probability << 7) | (count + 1 if count < COUNT_LIMIT else count)
            count = counter2 & 127
            probability = counter2 >> 7
            probability += ((65535 - probability) * RATE[count]) >> 16
            counters[index2] = (probability << 7) | (count + 1 if count < COUNT_LIMIT else count)
        else:
            count = counter0 & 127
            probability = counter0 >> 7
            probability -= (probability * RATE[count]) >> 16
            counters[index0] = (probability << 7) | (count + 1 if count < COUNT_LIMIT else count)
            count = counter1 & 127
            probability = counter1 >> 7
            probability -= (probability * RATE[count]) >> 16
            counters[index1] = (probability << 7) | (count + 1 if count < COUNT_LIMIT else count)
            count = counter2 & 127
            probability = counter2 >> 7
            probability -= (probability * RATE[count]) >> 16
            counters[index2] = (probability << 7) | (count + 1 if count < COUNT_LIMIT else count)
        return bit

    def code4(self, index0, index1, index2, index3, weight_index, bit):
        counters = self.counters
        weights = self.weights
        stretch = self.stretch
        counter0 = counters[index0]
        counter1 = counters[index1]
        counter2 = counters[index2]
        counter3 = counters[index3]
        stretched0 = stretch[counter0 >> 11]
        stretched1 = stretch[counter1 >> 11]
        stretched2 = stretch[counter2 >> 11]
        stretched3 = stretch[counter3 >> 11]
        dot = (weights[weight_index] * stretched0
               + weights[weight_index + 1] * stretched1
               + weights[weight_index + 2] * stretched2
               + weights[weight_index + 3] * stretched3) >> 16
        if dot > 2047:
            dot = 2047
        elif dot < -2047:
            dot = -2047
        p_mix = self.squash[dot + 2048]
        if self.decoding:
            bit = self.decode_bit(p_mix)
        else:
            self.encode_bit(bit, p_mix)
        error = ((bit << 12) - p_mix) * MIXER_LEARNING_RATE
        weights[weight_index] += (stretched0 * error) >> 14
        weights[weight_index + 1] += (stretched1 * error) >> 14
        weights[weight_index + 2] += (stretched2 * error) >> 14
        weights[weight_index + 3] += (stretched3 * error) >> 14
        for index, counter in ((index0, counter0), (index1, counter1), (index2, counter2),
                               (index3, counter3)):
            count = counter & 127
            probability = counter >> 7
            if bit:
                probability += ((65535 - probability) * RATE[count]) >> 16
            else:
                probability -= (probability * RATE[count]) >> 16
            counters[index] = (probability << 7) | (count + 1 if count < COUNT_LIMIT else count)
        return bit


# ---- Functions ---- #

def _magnitude_bucket(magnitude):
    """0, 1, 2, then one bucket per power of two, capped at 9."""
    if magnitude < 3:
        return magnitude
    bucket = 1 + magnitude.bit_length()
    return bucket if bucket < 9 else 9


def _count_bucket(predicted_count):
    """Bucket of a predicted non-zero count (-1 = unknown) into 0..14."""
    if predicted_count < 4:
        return predicted_count + 1
    length = predicted_count.bit_length()
    bucket = 3 + (length - 2) * 2 + ((predicted_count >> (length - 2)) & 1)
    return bucket if bucket < 14 else 14


def _prediction_bucket(numerator, denominator):
    """Bucket of |numerator / denominator| in half units: 0 if < 0.5, else 2..8."""
    if numerator < 0:
        numerator = -numerator
    halves = (2 * numerator) // denominator
    if not halves:
        return 0
    bucket = 1 + halves.bit_length()
    return bucket if bucket < 8 else 8


def _profile_weights(quantization, weights_by_frequency):
    """[column u][row w] -> quantization[w][u] * weight[w], and the same with
    rows and columns swapped: the factors that turn a column (or row) of
    coefficients into its value at the block border."""
    by_column = [[quantization[w * 8 + u] * weights_by_frequency[w] for w in range(8)]
                 for u in range(8)]
    by_row = [[quantization[u * 8 + w] * weights_by_frequency[w] for w in range(8)]
              for u in range(8)]
    return by_column, by_row


def code_scan(coder, info, blocks, version=1):
    """Code (or, when decoding, fill in) ``blocks``: a flat list of 64-entry
    natural-order coefficient lists in MCU order, as ``huffman_decode`` makes.
    ``info`` is the jpeg_format.ScanInfo of the scan. Model version 2 adds a
    context (position, non-zero count of the block) to the magnitude size
    and two contexts (signs of the same coefficient in the blocks above and
    to the left; signs of the coefficients above and left in this block) to
    the sign of interior coefficients. Version 3 adds, on top of version 2,
    an input (position, exact number of non-zeros still to come) to the
    interior zero flag, with mixer weights chosen by (component class, row
    of eight zigzag positions, remaining non-zeros), and an input that knows
    only the position along the edge (top row / left column separately) to
    the size and the mantissa bits of edge coefficients. These sharpen the
    position statistics, which on a texture-like image carry more than the
    neighbouring blocks do.

    In the comments below, "size" is the bit length of a magnitude and
    "cls" (0 for the first component, 1 for the others) keeps separate
    statistics for luma and chroma."""
    tables = TABLE_OFFSETS
    count_by_prediction = tables["count_by_prediction"]
    count_by_above = tables["count_by_above"]
    count_by_left = tables["count_by_left"]
    zero_by_neighbours = tables["zero_by_neighbours"]
    zero_by_in_block = tables["zero_by_in_block"]
    zero_by_neighbour_sizes = tables["zero_by_neighbour_sizes"]
    size_by_neighbours = tables["size_by_neighbours"]
    size_by_in_block = tables["size_by_in_block"]
    size_by_neighbour_sizes = tables["size_by_neighbour_sizes"]
    mantissa_by_size = tables["mantissa_by_size"]
    mantissa_by_position = tables["mantissa_by_position"]
    sign_table = tables["sign"]
    edge_count_by_neighbour = tables["edge_count_by_neighbour"]
    edge_count_by_interior = tables["edge_count_by_interior"]
    edge_zero_by_prediction = tables["edge_zero_by_prediction"]
    edge_zero_by_neighbour = tables["edge_zero_by_neighbour"]
    edge_zero_by_interior = tables["edge_zero_by_interior"]
    edge_size_by_prediction = tables["edge_size_by_prediction"]
    edge_size_by_neighbour = tables["edge_size_by_neighbour"]
    edge_mantissa = tables["edge_mantissa"]
    edge_sign = tables["edge_sign"]
    dc_size_by_spread = tables["dc_size_by_spread"]
    dc_size_by_interior = tables["dc_size_by_interior"]
    dc_sign = tables["dc_sign"]
    dc_mantissa = tables["dc_mantissa"]
    size_by_count = tables["size_by_count"]
    sign_by_neighbours = tables["sign_by_neighbours"]
    sign_by_in_block = tables["sign_by_in_block"]
    zero_by_remaining = tables["zero_by_remaining"]
    edge_size_by_position = tables["edge_size_by_position"]
    edge_mantissa_by_position = tables["edge_mantissa_by_position"]
    weight_sets = WEIGHT_OFFSETS
    count_weights = weight_sets["count"]
    zero_weights = weight_sets["zero"]
    size_weights = weight_sets["size"]
    mantissa_weights = weight_sets["mantissa"]
    edge_count_weights = weight_sets["edge_count"]
    edge_zero_weights = weight_sets["edge_zero"]
    edge_size_weights = weight_sets["edge_size"]
    dc_size_weights = weight_sets["dc_size"]
    size_v2_weights = weight_sets["size_v2"]
    sign_v2_weights = weight_sets["sign_v2"]
    zero_v3_weights = weight_sets["zero_v3"]
    edge_size_v3_weights = weight_sets["edge_size_v3"]
    edge_mantissa_v3_weights = weight_sets["edge_mantissa_v3"]
    code1 = coder.code1
    code2 = coder.code2
    code3 = coder.code3
    code4 = coder.code4
    decoding = coder.decoding
    version2 = version >= 2
    version3 = version >= 3

    layout = info.block_layout()
    blocks_per_mcu = len(layout)
    component_count = len(info.components)
    # Blocks already coded, per component: grid position -> (coefficients,
    # interior non-zero count, bottom profile, right profile, top edge
    # non-zero count, left edge non-zero count).
    grid_widths = [info.mcus_per_row * component[0] for component in info.components]
    grids = [dict() for _ in range(component_count)]
    quantizations = [component[2] for component in info.components]
    neighbour_factors = [_profile_weights(quantizations[c], NEIGHBOUR_WEIGHTS)
                         for c in range(component_count)]
    current_factors = [_profile_weights(quantizations[c], CURRENT_WEIGHTS)
                       for c in range(component_count)]

    for block_index, block in enumerate(blocks):
        mcu, index_in_mcu = divmod(block_index, blocks_per_mcu)
        component, block_y, block_x = layout[index_in_mcu]
        mcu_row, mcu_column = divmod(mcu, info.mcus_per_row)
        horizontal, vertical = info.components[component][0], info.components[component][1]
        row = mcu_row * vertical + block_y
        column = mcu_column * horizontal + block_x
        cls = 1 if component else 0
        component3 = component if component < 3 else 2
        grid = grids[component]
        key = row * grid_widths[component] + column
        above = grid.get(key - grid_widths[component]) if row else None
        left = grid.get(key - 1) if column else None
        quantization = quantizations[component]

        # ---- 1. interior non-zero count (6 bits, MSB first) ----
        count_above = above[1] if above else -1
        count_left = left[1] if left else -1
        if above and left:
            predicted_count = (count_above + count_left + 1) >> 1
        else:
            predicted_count = count_above if above else count_left
        index0 = count_by_prediction + (cls * 15 + _count_bucket(predicted_count)) * 64
        above20 = count_above if count_above < 20 else 20
        left20 = count_left if count_left < 20 else 20
        index1 = count_by_above + (component3 * 22 + above20 + 1) * 64
        index2 = count_by_left + (component3 * 22 + left20 + 1) * 64
        nonzero_count = 0
        if not decoding:
            for natural in INTERIOR_NATURAL:
                if block[natural]:
                    nonzero_count += 1
        node = 1
        for shift in range(5, -1, -1):
            node = (node << 1) | code3(index0 + node, index1 + node, index2 + node,
                                       count_weights + node * 3, (nonzero_count >> shift) & 1)
        nonzero_count = node - 64
        if nonzero_count > 49:
            raise ValueError("corrupt JPEG payload")

        # ---- 2. interior coefficients, in zigzag order ----
        remaining = nonzero_count
        nonzero_positions = []  # natural positions of the non-zero coefficients
        above_block = above[0] if above else None
        left_block = left[0] if left else None
        for k, natural in INTERIOR:
            if not remaining:
                break
            above_magnitude = above_block[natural] if above_block else 0
            if above_magnitude < 0:
                above_magnitude = -above_magnitude
            left_magnitude = left_block[natural] if left_block else 0
            if left_magnitude < 0:
                left_magnitude = -left_magnitude
            if above_block and left_block:
                neighbour_bucket = _magnitude_bucket((above_magnitude + left_magnitude + 1) >> 1)
            else:
                neighbour_bucket = _magnitude_bucket(above_magnitude + left_magnitude)
            # the already coded coefficients above and to the left in this block
            up = block[natural - 8] if natural >= 16 else 0
            if up < 0:
                up = -up
            before = block[natural - 1] if natural & 7 > 1 else 0
            if before < 0:
                before = -before
            in_block = (up if up < 3 else 3) * 4 + (before if before < 3 else 3)
            remaining3 = remaining if remaining < 3 else 3
            position_bucket = k if k < 16 else 16 + (k >> 3)
            above7 = above_magnitude if above_magnitude < 7 else 7
            left7 = left_magnitude if left_magnitude < 7 else 7
            value = block[natural]
            if version3:
                if not code4(zero_by_neighbours
                             + ((cls * 64 + k) * 8 + (remaining if remaining < 7 else 7)) * 10
                             + neighbour_bucket,
                             zero_by_in_block + ((cls * 64 + k) * 16 + in_block) * 4 + remaining3,
                             zero_by_neighbour_sizes
                             + ((cls * 24 + position_bucket) * 8 + above7) * 8 + left7,
                             zero_by_remaining + (cls * 64 + k) * 50 + remaining,
                             zero_v3_weights + ((cls * 8 + (k >> 3)) * 4 + remaining3) * 4,
                             1 if value else 0):
                    continue
            elif not code3(zero_by_neighbours
                         + ((cls * 64 + k) * 8 + (remaining if remaining < 7 else 7)) * 10
                         + neighbour_bucket,
                         zero_by_in_block + ((cls * 64 + k) * 16 + in_block) * 4 + remaining3,
                         zero_by_neighbour_sizes + ((cls * 24 + position_bucket) * 8 + above7) * 8
                         + left7,
                         zero_weights + (cls * 4 + remaining3) * 3, 1 if value else 0):
                continue
            remaining -= 1
            size = abs(value).bit_length()
            # size in unary: one decision per bit length 1..9, "is it larger?"
            position16 = k if k < 16 else 16
            size_index0 = (size_by_neighbours
                           + ((cls * 17 + position16) * 10 + neighbour_bucket) * 11)
            size_index1 = size_by_in_block + ((cls * 24 + position_bucket) * 16 + in_block) * 11
            size_index2 = (size_by_neighbour_sizes
                           + ((cls * 16 + (above_magnitude if above_magnitude < 15 else 15)) * 16
                              + (left_magnitude if left_magnitude < 15 else 15)) * 11)
            coded_size = 1
            if version2:
                size_index3 = (size_by_count
                               + ((cls * 64 + k) * 64
                                  + (nonzero_count if nonzero_count < 63 else 63)) * 11)
                while coded_size < 10:
                    if not code4(size_index0 + coded_size, size_index1 + coded_size,
                                 size_index2 + coded_size, size_index3 + coded_size,
                                 size_v2_weights + (cls * 11 + coded_size) * 4,
                                 1 if coded_size < size else 0):
                        break
                    coded_size += 1
            else:
                while coded_size < 10:
                    if not code3(size_index0 + coded_size, size_index1 + coded_size,
                                 size_index2 + coded_size,
                                 size_weights + (cls * 11 + coded_size) * 3,
                                 1 if coded_size < size else 0):
                        break
                    coded_size += 1
            size = coded_size
            # mantissa: the bits below the leading 1, MSB first
            magnitude_bits = abs(value)
            magnitude = 1
            for shift in range(size - 2, -1, -1):
                bit_context = shift if shift >= size - 4 else 11
                magnitude = (magnitude << 1) | code2(
                    mantissa_by_size + ((cls * 12 + size) * 12 + bit_context) * 10
                    + (neighbour_bucket if shift == size - 2 else 0),
                    mantissa_by_position + ((cls * 64 + k) * 12 + size) * 12 + shift,
                    mantissa_weights + cls * 3, (magnitude_bits >> shift) & 1)
            if version2:
                sign_above = above_block[natural] if above_block else 0
                sign_left = left_block[natural] if left_block else 0
                sign_up = block[natural - 8] if natural >= 16 else 0
                sign_before = block[natural - 1] if natural & 7 > 1 else 0
                # sign classes: 0 zero, 1 positive, 2 negative
                neighbour_signs = ((0 if not sign_above else (1 if sign_above > 0 else 2)) * 3
                                   + (0 if not sign_left else (1 if sign_left > 0 else 2)))
                in_block_signs = ((0 if not sign_up else (1 if sign_up > 0 else 2)) * 3
                                  + (0 if not sign_before else (1 if sign_before > 0 else 2)))
                position = cls * 64 + k
                negative = code3(sign_table + position,
                                 sign_by_neighbours + position * 9 + neighbour_signs,
                                 sign_by_in_block + position * 9 + in_block_signs,
                                 sign_v2_weights + position * 3, 1 if value < 0 else 0)
            else:
                negative = code1(sign_table + cls * 64 + k, 1 if value < 0 else 0)
            block[natural] = -magnitude if negative else magnitude
            nonzero_positions.append(natural)
        if remaining:
            raise ValueError("corrupt JPEG payload")

        # ---- profiles of the interior for the edge predictions ----
        # column_sum[u]: sum over rows w >= 1 of X[w][u] * q * CURRENT_WEIGHTS[w]
        column_sum = [0] * 8
        row_sum = [0] * 8
        current_by_column, current_by_row = current_factors[component]
        for natural in nonzero_positions:
            value = block[natural]
            r = natural >> 3
            c = natural & 7
            column_sum[c] += value * current_by_column[c][r]
            row_sum[r] += value * current_by_row[r][c]

        # ---- 3. edges: top row (from the block above), left column (from the left) ----
        edge_counts = [0, 0]
        for edge in (0, 1):
            neighbour = above if edge == 0 else left
            if neighbour:
                neighbour_profile = neighbour[2] if edge == 0 else neighbour[3]
            else:
                neighbour_profile = None
            current_sum = column_sum if edge == 0 else row_sum
            step = 1 if edge == 0 else 8  # natural index step along the edge
            edge_count = 0
            if not decoding:
                for u in range(1, 8):
                    if block[u * step]:
                        edge_count += 1
            neighbour_count = neighbour[4 + edge] if neighbour else 8
            index0 = edge_count_by_neighbour + ((cls * 2 + edge) * 9 + neighbour_count) * 8
            index1 = edge_count_by_interior + ((cls * 2 + edge) * 16
                                               + (nonzero_count if nonzero_count < 15 else 15)) * 8
            node = 1
            for shift in (2, 1, 0):
                node = (node << 1) | code2(index0 + node, index1 + node,
                                           edge_count_weights + node * 3,
                                           (edge_count >> shift) & 1)
            edge_count = node - 8
            edge_counts[edge] = edge_count
            remaining = edge_count
            neighbour_block = neighbour[0] if neighbour else None
            nonzero7 = nonzero_count if nonzero_count < 7 else 7
            edge_cls = cls * 2 + edge
            for u in range(1, 8):
                if not remaining:
                    break
                natural = u * step
                if neighbour_profile is not None:
                    # predicted coefficient = numerator / (4096 * q)
                    numerator = neighbour_profile[u] - current_sum[u]
                    prediction_bucket = _prediction_bucket(numerator, 4096 * quantization[natural])
                else:
                    numerator = 0
                    prediction_bucket = 0
                neighbour_magnitude = abs(neighbour_block[natural]) if neighbour_block else 0
                remaining3 = remaining if remaining < 3 else 3
                value = block[natural]
                if not code3(edge_zero_by_prediction
                             + ((edge_cls * 8 + u) * 9 + prediction_bucket) * 4 + remaining3,
                             edge_zero_by_neighbour + (edge_cls * 8 + u) * 8
                             + (neighbour_magnitude if neighbour_magnitude < 7 else 7),
                             edge_zero_by_interior + (edge_cls * 9 + prediction_bucket) * 8
                             + nonzero7,
                             edge_zero_weights + edge_cls * 3, 1 if value else 0):
                    continue
                remaining -= 1
                size = abs(value).bit_length()
                size_index0 = (edge_size_by_prediction
                               + ((edge_cls * 8 + u) * 9 + prediction_bucket) * 11)
                size_index1 = (edge_size_by_neighbour
                               + ((cls * 8 + u) * 16
                                  + (neighbour_magnitude if neighbour_magnitude < 15 else 15)) * 11)
                coded_size = 1
                if version3:
                    size_index2 = edge_size_by_position + (edge_cls * 8 + u) * 11
                    while coded_size < 10:
                        if not code3(size_index0 + coded_size, size_index1 + coded_size,
                                     size_index2 + coded_size,
                                     edge_size_v3_weights + (edge_cls * 11 + coded_size) * 3,
                                     1 if coded_size < size else 0):
                            break
                        coded_size += 1
                else:
                    while coded_size < 10:
                        if not code2(size_index0 + coded_size, size_index1 + coded_size,
                                     edge_size_weights + (cls * 11 + coded_size) * 3,
                                     1 if coded_size < size else 0):
                            break
                        coded_size += 1
                size = coded_size
                magnitude_bits = abs(value)
                magnitude = 1
                for shift in range(size - 2, -1, -1):
                    bit_context = shift if shift >= size - 4 else 11
                    index0 = (edge_mantissa + ((cls * 12 + size) * 12 + bit_context) * 9
                              + (prediction_bucket if shift == size - 2 else 0))
                    if version3:
                        bit = code2(index0,
                                    edge_mantissa_by_position
                                    + ((edge_cls * 8 + u) * 12 + size) * 12 + bit_context,
                                    edge_mantissa_v3_weights + (edge_cls * 12 + size) * 3,
                                    (magnitude_bits >> shift) & 1)
                    else:
                        bit = code1(index0, (magnitude_bits >> shift) & 1)
                    magnitude = (magnitude << 1) | bit
                predicted_sign = 0 if numerator > 0 else (1 if numerator < 0 else 2)
                if code1(edge_sign + ((cls * 3 + predicted_sign) * 9 + prediction_bucket) * 5
                         + (size if size < 4 else 4), 1 if value < 0 else 0):
                    magnitude = -magnitude
                block[natural] = magnitude
                nonzero_positions.append(natural)
            if remaining:
                raise ValueError("corrupt JPEG payload")

        # ---- 4. DC, predicted from both borders ----
        denominator = 4096 * quantization[0]
        predictions = []
        if above:
            interior_part = 0
            for w in range(1, 8):
                if block[w * 8]:
                    interior_part += block[w * 8] * current_by_column[0][w]
            predictions.append(above[2][0] - interior_part)
        if left:
            interior_part = 0
            for w in range(1, 8):
                if block[w]:
                    interior_part += block[w] * current_by_row[0][w]
            predictions.append(left[3][0] - interior_part)
        if len(predictions) == 2:
            predicted_dc = (predictions[0] + predictions[1] + denominator) // (2 * denominator)
            spread = abs(predictions[0] - predictions[1]) // denominator
        elif predictions:
            predicted_dc = (2 * predictions[0] + denominator) // (2 * denominator)
            spread = 16
        else:
            predicted_dc = 0
            spread = 64
        spread_bucket = spread.bit_length()
        if spread_bucket > 12:
            spread_bucket = 12
        difference = block[0] - predicted_dc
        magnitude_bits = abs(difference)
        size = magnitude_bits.bit_length()
        index0 = dc_size_by_spread + (cls * 13 + spread_bucket) * 21
        index1 = (dc_size_by_interior
                  + (cls * 13 + (nonzero_count if nonzero_count < 12 else 12)) * 21)
        coded_size = 0
        while coded_size < 20:
            if not code2(index0 + coded_size, index1 + coded_size,
                         dc_size_weights + coded_size * 3, 1 if coded_size < size else 0):
                break
            coded_size += 1
        size = coded_size
        if size:
            negative = code1(dc_sign + cls, 1 if difference < 0 else 0)
            magnitude = 1
            for shift in range(size - 2, -1, -1):
                magnitude = (magnitude << 1) | code1(
                    dc_mantissa + (cls * 17 + (size if size < 16 else 16)) * 2
                    + (1 if shift == size - 2 else 0),
                    (magnitude_bits >> shift) & 1)
            difference = -magnitude if negative else magnitude
        else:
            difference = 0
        block[0] = predicted_dc + difference
        if block[0]:
            nonzero_positions.append(0)

        # ---- remember this block for its neighbours ----
        neighbour_by_column, neighbour_by_row = neighbour_factors[component]
        bottom = [0] * 8  # column profiles at this block's bottom row
        right = [0] * 8   # row profiles at this block's right column
        for natural in nonzero_positions:
            value = block[natural]
            r = natural >> 3
            c = natural & 7
            bottom[c] += value * neighbour_by_column[c][r]
            right[r] += value * neighbour_by_row[r][c]
        grid[key] = (block, nonzero_count, bottom, right, edge_counts[0], edge_counts[1])
