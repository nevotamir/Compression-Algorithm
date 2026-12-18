"""
Author: Nevo Tamir & other contributers in the future
Date:   18/12/2026

Description:
    Numeric model for a table of 32-bit numbers laid out as a grid, such as
    the TileByteCounts table of a tiled TIFF (the size of every compressed
    tile, row by row). A byte-level context model sees such a table as
    four unrelated bytes per number; here every number is coded as a value:

      1. its bit length (0..32), six binary decisions with the bit lengths
         of the numbers to the left and above, and whether the one above-right
         has the same length as the one above, as context (empty
         tiles, full tiles and the border between them form regions);
      2. if the number to the left has the same bit length: whether it is
         the very same number (runs of identical empty tiles);
      3. otherwise the bits below the leading 1, the top TOP_BITS of them
         through a binary tree (learns the distribution of the sizes), the
         rest with only (bit length, bit position) as context.

    The same ``code_counts`` runs in the encoder (values known) and in the
    decoder (values filled in), with a jpeg_model.BitCoder of its own that
    shares the arithmetic coder of the JPEG coefficients.
"""

# ---- Imports ---- #

from jpeg_model import BitCoder


# ---- Constants ---- #

TOP_BITS = 5
LENGTH_NODES = 64            # binary tree over 6-bit lengths (0..32)
TREE_NODES = 1 << TOP_BITS   # binary tree over the top bits of a value

# Counter tables in one list: name -> size; offsets assigned below.
_TABLE_SIZES = (
    ("length", 34 * 34 * 2 * LENGTH_NODES),   # (left, above lengths, above-right same, node)
    ("same", 34),                             # (length)
    ("top", 34 * TREE_NODES),                 # (length, node)
    ("low", 34 * 32),                         # (length, bit position)
)
TABLE_OFFSETS = {}
TABLE_SIZE = 0
for _name, _size in _TABLE_SIZES:
    TABLE_OFFSETS[_name] = TABLE_SIZE
    TABLE_SIZE += _size


# ---- Classes ---- #


# ---- Functions ---- #

def new_coder(encoder=None, decoder=None):
    """A BitCoder sized for this model (code1 only, no mixer weights)."""
    return BitCoder(encoder, decoder, table_size=TABLE_SIZE, weight_sets=1)


def code_counts(coder, values, width):
    """Code (or, when decoding, fill in) the list ``values`` of 32-bit
    numbers, ``width`` numbers per row of the grid."""
    code1 = coder.code1
    decoding = coder.decoding
    length_table = TABLE_OFFSETS["length"]
    same_table = TABLE_OFFSETS["same"]
    top_table = TABLE_OFFSETS["top"]
    low_table = TABLE_OFFSETS["low"]
    lengths = []
    for k in range(len(values)):
        value = 0 if decoding else values[k]
        left_length = lengths[k - 1] if k else 33
        above_length = lengths[k - width] if k >= width else 33
        if k >= width and k % width + 1 < width:
            above_right_same = 1 if lengths[k - width + 1] == above_length else 0
        else:
            above_right_same = 0
        # 1. bit length, MSB first (6 bits cover 0..32)
        length = value.bit_length()
        context = length_table + ((left_length * 34 + above_length) * 2
                                  + above_right_same) * LENGTH_NODES
        node = 1
        for shift in range(5, -1, -1):
            node = (node << 1) | code1(context + node, (length >> shift) & 1)
        length = node - LENGTH_NODES
        if length > 32:
            raise ValueError("corrupt count table")
        lengths.append(length)
        # 2. same number as on the left?
        if length and left_length == length:
            if code1(same_table + length, 1 if value == values[k - 1] else 0):
                values[k] = values[k - 1]
                continue
        # 3. the bits below the leading 1
        result = 1 if length else 0
        node = 1
        for shift in range(length - 2, -1, -1):
            if length - 2 - shift < TOP_BITS:
                bit = code1(top_table + length * TREE_NODES + node, (value >> shift) & 1)
                node = (node << 1) | bit
            else:
                bit = code1(low_table + length * 32 + shift, (value >> shift) & 1)
            result = (result << 1) | bit
        values[k] = result
    return values
