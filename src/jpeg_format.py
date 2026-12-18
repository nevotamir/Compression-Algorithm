"""
Author: Nevo Tamir & other contributers in the future
Date:   17/12/2026

Description:
    Baseline JPEG syntax: find the entropy-coded scans inside any byte string,
    collect the tables they need, Huffman-decode a scan into quantized DCT
    coefficients and Huffman-encode them back to the identical bytes.

    Only what lossless recompression needs is implemented: baseline/extended
    sequential Huffman (SOF0/SOF1), 8-bit samples, no restart intervals. A scan
    that uses anything else is simply left alone (the caller keeps its bytes).

    ``parse_streams`` walks the data segment by segment from every SOI marker
    and returns, for each scan, where its entropy-coded data starts and ends
    plus a snapshot of the tables in force. It is run on the original file by
    the encoder and on the file *with the scans cut out* by the decoder; both
    see the same headers in the same order, so they get the same tables.

    ``regenerated_tables`` rebuilds the Huffman tables an encoder with
    "optimized Huffman tables" made for a scan: they depend only on how often
    each symbol occurs in the scan, so a decoder that has the coefficients
    does not need them stored (jpeg_codec.JpegCodec4).

    ``pack_quant_tables`` / ``unpack_quant_tables`` write a quantization
    table that is one of the JPEG standard's two example tables scaled to a
    quality 1..100 (what libjpeg-based encoders use) as that quality alone.
"""

# ---- Imports ---- #

import struct


# ---- Constants ---- #

# ZIGZAG[k] = natural (row * 8 + col) index of the k-th coefficient in scan order.
ZIGZAG = (0, 1, 8, 16, 9, 2, 3, 10, 17, 24, 32, 25, 18, 11, 4, 5,
          12, 19, 26, 33, 40, 48, 41, 34, 27, 20, 13, 6, 7, 14, 21, 28,
          35, 42, 49, 56, 57, 50, 43, 36, 29, 22, 15, 23, 30, 37, 44, 51,
          58, 59, 52, 45, 38, 31, 39, 46, 53, 60, 61, 54, 47, 55, 62, 63)

MAX_BLOCKS = 1 << 18  # refuse absurd frame sizes (inputs are at most 1 MiB)

# The example quantization tables of the JPEG standard (Annex K, tables K.1
# and K.2), in natural order: luminance, then chrominance.
STANDARD_QUANT = (
    (16, 11, 10, 16, 24, 40, 51, 61, 12, 12, 14, 19, 26, 58, 60, 55,
     14, 13, 16, 24, 40, 57, 69, 56, 14, 17, 22, 29, 51, 87, 80, 62,
     18, 22, 37, 56, 68, 109, 103, 77, 24, 35, 55, 64, 81, 104, 113, 92,
     49, 64, 78, 87, 103, 121, 120, 101, 72, 92, 95, 98, 112, 100, 103, 99),
    (17, 18, 24, 47, 99, 99, 99, 99, 18, 21, 26, 66, 99, 99, 99, 99,
     24, 26, 56, 99, 99, 99, 99, 99, 47, 66, 99, 99, 99, 99, 99, 99,
     99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99,
     99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99))


# ---- Classes ---- #

class HuffTable(object):
    """One Huffman table: a 16-bit lookup for decoding, a code map for encoding.

    ``start``/``length``: where its 16 counts and its symbols sit in the
    parsed buffer; ``segment_end``: end of the DHT segment that holds it."""

    def __init__(self, counts, symbols):
        self.start = -1
        self.length = 0
        self.segment_end = -1
        # lookup[next 16 bits] = (symbol << 8) | code length, 0 = invalid code
        self.lookup = [0] * 65536
        self.codes = {}  # symbol -> (code, length)
        code = 0
        symbol_index = 0
        for length in range(1, 17):
            for _ in range(counts[length - 1]):
                symbol = symbols[symbol_index]
                symbol_index += 1
                if code >= (1 << length):
                    raise ValueError("bad Huffman table")
                self.codes[symbol] = (code, length)
                first = code << (16 - length)
                span = 1 << (16 - length)  # every 16-bit string starting with the code
                self.lookup[first:first + span] = [(symbol << 8) | length] * span
                code += 1
            code <<= 1


class ScanInfo(object):
    """Everything needed to decode one scan.

    components: per scan component (h, v, quant_table_natural, dc_table,
    ac_table) in scan order; mcus_per_row, mcu_rows: size of the MCU grid;
    ``start``/``end``: byte range of the entropy-coded data in the parsed
    buffer."""

    def __init__(self, start, end, components, mcus_per_row, mcu_rows):
        self.start = start
        self.end = end
        self.components = components
        self.mcus_per_row = mcus_per_row
        self.mcu_rows = mcu_rows

    def block_layout(self):
        """For every block of one MCU: (component index, dy, dx)."""
        layout = []
        for component, (horizontal, vertical, _, _, _) in enumerate(self.components):
            for dy in range(vertical):
                for dx in range(horizontal):
                    layout.append((component, dy, dx))
        return layout

    def with_span(self, start, end):
        """The same scan, located at [start, end) of another buffer."""
        return ScanInfo(start, end, self.components, self.mcus_per_row, self.mcu_rows)


# ---- Functions ---- #

def _find_scan_end(data, pos):
    """First marker (0xFF followed by neither 0x00 nor RSTn) at or after pos,
    or len(data) if the data stops first."""
    length = len(data)
    while True:
        pos = data.find(b"\xff", pos)
        if pos < 0 or pos + 1 >= length:
            return length
        if data[pos + 1] == 0:
            pos += 2
            continue
        return pos


def parse_streams(data, quant_spans=None):
    """List of ScanInfo for the supported scans found in ``data``. If
    ``quant_spans`` is a list, the position of every 8-bit quantization
    table (its 64 bytes) is appended to it."""
    data = bytes(data)
    length = len(data)
    quant_tables = {}
    huffman_tables = {}
    frame = None
    scans = []
    start_of_image = data.find(b"\xff\xd8")
    while start_of_image >= 0:
        pos = start_of_image + 2
        restart_interval = False
        while pos + 4 <= length and data[pos] == 0xFF:
            marker = data[pos + 1]
            if marker == 0xD9:  # EOI
                pos += 2
                break
            segment_length = (data[pos + 2] << 8) | data[pos + 3]
            if segment_length < 2 or pos + 2 + segment_length > length:
                break
            segment = data[pos + 4:pos + 2 + segment_length]
            pos += 2 + segment_length
            if marker == 0xDB:  # DQT
                if not _read_quant_tables(segment, quant_tables, quant_spans,
                                          pos - len(segment)):
                    break
            elif marker == 0xC4:  # DHT
                if not _read_huffman_tables(segment, huffman_tables,
                                            pos - len(segment)):
                    break
            elif marker in (0xC0, 0xC1):  # SOF0 / SOF1
                frame = _read_frame(segment)
            elif marker in (0xC2, 0xC3) or 0xC5 <= marker <= 0xCF and marker != 0xC8:
                frame = None  # progressive / lossless / arithmetic: unsupported
            elif marker == 0xDD:  # DRI
                if len(segment) >= 2 and (segment[0] << 8 | segment[1]):
                    restart_interval = True
            elif marker == 0xDA:  # SOS
                end = _find_scan_end(data, pos)
                if not restart_interval:
                    info = _scan_info(segment, frame, quant_tables, huffman_tables, pos, end)
                    if info is not None:
                        scans.append(info)
                pos = end
        start_of_image = data.find(b"\xff\xd8", max(pos, start_of_image + 2))
    return scans


def _read_quant_tables(segment, quant_tables, spans=None, offset=0):
    """DQT segment -> quant_tables[id] = 64 values in natural order (0 -> 1).
    ``spans``, ``offset``: see parse_streams (offset = position of segment)."""
    pos = 0
    while pos < len(segment):
        sixteen_bit, table_id = segment[pos] >> 4, segment[pos] & 15
        pos += 1
        size = 128 if sixteen_bit else 64
        if pos + size > len(segment):
            return False
        if sixteen_bit:
            values = [(segment[pos + 2 * i] << 8) | segment[pos + 2 * i + 1] for i in range(64)]
        else:
            values = list(segment[pos:pos + 64])
            if spans is not None:
                spans.append(offset + pos)
        pos += size
        natural = [0] * 64
        for k in range(64):
            natural[ZIGZAG[k]] = values[k] or 1
        quant_tables[table_id] = natural
    return True


def _read_huffman_tables(segment, huffman_tables, offset=0):
    """DHT segment -> huffman_tables[(class, id)] = HuffTable (class 0 = DC, 1 = AC).
    ``offset``: position of ``segment`` in the parsed buffer.

    A table whose 16 counts are all zero codes nothing, so no encoder writes
    one; here it stands for a table that was blanked out to be regenerated
    (jpeg_codec.JpegCodec4) and takes the whole rest of the segment."""
    pos = 0
    while pos < len(segment):
        if pos + 17 > len(segment):
            return False
        table_class, table_id = segment[pos] >> 4, segment[pos] & 15
        counts = list(segment[pos + 1:pos + 17])
        total = sum(counts)
        if pos + 17 + total > len(segment):
            return False
        symbols = list(segment[pos + 17:pos + 17 + total])
        try:
            table = HuffTable(counts, symbols)
        except ValueError:
            return False
        table.start = offset + pos + 1
        table.length = 16 + total if total else len(segment) - pos - 1
        table.segment_end = offset + len(segment)
        huffman_tables[(table_class, table_id)] = table
        pos += 1 + table.length
    return True


def _read_frame(segment):
    """SOF segment -> (height, width, {component id: (h, v, quant table id)}),
    or None if unsupported."""
    if len(segment) < 6:
        return None
    precision, height, width, component_count = struct.unpack_from(">BHHB", segment, 0)
    if precision != 8 or len(segment) < 6 + 3 * component_count or not height or not width:
        return None
    components = {}
    for i in range(component_count):
        component_id = segment[6 + 3 * i]
        sampling = segment[7 + 3 * i]
        quant_table_id = segment[8 + 3 * i]
        horizontal, vertical = sampling >> 4, sampling & 15
        if not (1 <= horizontal <= 4 and 1 <= vertical <= 4):
            return None
        components[component_id] = (horizontal, vertical, quant_table_id)
    return (height, width, components)


def _scan_info(segment, frame, quant_tables, huffman_tables, start, end):
    """SOS segment -> ScanInfo, or None if the scan is not baseline
    sequential or a table it needs is missing."""
    if frame is None or not segment:
        return None
    height, width, frame_components = frame
    scan_component_count = segment[0]
    if len(segment) < 4 + 2 * scan_component_count or scan_component_count < 1:
        return None
    spectral_start = segment[1 + 2 * scan_component_count]
    spectral_end = segment[2 + 2 * scan_component_count]
    approximation = segment[3 + 2 * scan_component_count]
    if spectral_start != 0 or spectral_end != 63 or approximation != 0:
        return None
    max_horizontal = max(c[0] for c in frame_components.values())
    max_vertical = max(c[1] for c in frame_components.values())
    components = []
    for i in range(scan_component_count):
        component_id, table_ids = segment[1 + 2 * i], segment[2 + 2 * i]
        if component_id not in frame_components:
            return None
        horizontal, vertical, quant_table_id = frame_components[component_id]
        dc_table = huffman_tables.get((0, table_ids >> 4))
        ac_table = huffman_tables.get((1, table_ids & 15))
        quant_table = quant_tables.get(quant_table_id)
        if dc_table is None or ac_table is None or quant_table is None:
            return None
        components.append((horizontal, vertical, list(quant_table), dc_table, ac_table))
    if scan_component_count == 1:
        # non-interleaved: one block per MCU over the component's own grid
        horizontal, vertical = components[0][0], components[0][1]
        component_width = (width * horizontal + max_horizontal - 1) // max_horizontal
        component_height = (height * vertical + max_vertical - 1) // max_vertical
        components = [(1, 1) + components[0][2:]]
        mcus_per_row = (component_width + 7) // 8
        mcu_rows = (component_height + 7) // 8
    else:
        mcus_per_row = (width + 8 * max_horizontal - 1) // (8 * max_horizontal)
        mcu_rows = (height + 8 * max_vertical - 1) // (8 * max_vertical)
    info = ScanInfo(start, end, components, mcus_per_row, mcu_rows)
    if mcus_per_row * mcu_rows * len(info.block_layout()) > MAX_BLOCKS:
        return None
    return info


def destuff(buf):
    """Remove JPEG byte stuffing (0xFF 0x00 -> 0xFF)."""
    return bytes(buf).replace(b"\xff\x00", b"\xff")


def stuff(buf):
    """Add JPEG byte stuffing (0xFF -> 0xFF 0x00)."""
    return bytes(buf).replace(b"\xff", b"\xff\x00")


def huffman_decode(bits, bit_count, info):
    """Decode as many complete MCUs as fit in the first ``bit_count`` bits of
    the destuffed scan ``bits``. Returns (blocks, mcus, bits_used); blocks is
    a flat list of 64-entry coefficient lists in natural order, DC as its
    value (not the difference)."""
    # one block reads at most 64 * (16 + 11) bits, so this padding keeps every
    # read in range until the per-block bounds check below stops the loop
    padded = bytes(bits) + bytes(256)
    layout = info.block_layout()
    tables = [(component, info.components[component][3].lookup,
               info.components[component][4].lookup) for component, _, _ in layout]
    dc_prediction = [0] * len(info.components)
    zigzag = ZIGZAG
    blocks = []
    pos = 0  # bit position
    used = 0
    mcus = 0
    total = info.mcus_per_row * info.mcu_rows
    while mcus < total:
        mcu_blocks = []
        for component, dc_lookup, ac_lookup in tables:
            if pos > bit_count:
                return blocks, mcus, used
            block = [0] * 64
            # DC: Huffman-coded size, then that many bits of the difference
            byte_pos = pos >> 3
            entry = dc_lookup[((padded[byte_pos] << 16 | padded[byte_pos + 1] << 8
                                | padded[byte_pos + 2]) >> (8 - (pos & 7))) & 0xFFFF]
            if not entry:
                return blocks, mcus, used
            size = entry >> 8
            pos += entry & 255
            if size:
                if size > 11:
                    return blocks, mcus, used
                byte_pos = pos >> 3
                value = ((padded[byte_pos] << 24 | padded[byte_pos + 1] << 16
                          | padded[byte_pos + 2] << 8 | padded[byte_pos + 3])
                         >> (32 - size - (pos & 7))) & ((1 << size) - 1)
                pos += size
                if value < (1 << (size - 1)):
                    value -= (1 << size) - 1
                dc_prediction[component] += value
            block[0] = dc_prediction[component]
            # AC: Huffman-coded (zero run, size) pairs, then the value bits
            k = 1
            while k < 64:
                byte_pos = pos >> 3
                entry = ac_lookup[((padded[byte_pos] << 16 | padded[byte_pos + 1] << 8
                                    | padded[byte_pos + 2]) >> (8 - (pos & 7))) & 0xFFFF]
                if not entry:
                    return blocks, mcus, used
                pos += entry & 255
                run_size = entry >> 8
                size = run_size & 15
                if not size:
                    if run_size == 0xF0:  # ZRL: 16 zeros
                        k += 16
                        if k > 63:
                            return blocks, mcus, used
                        continue
                    if run_size:
                        return blocks, mcus, used
                    break  # EOB: the rest of the block is zero
                k += run_size >> 4
                if k > 63 or size > 10:
                    return blocks, mcus, used
                byte_pos = pos >> 3
                value = ((padded[byte_pos] << 24 | padded[byte_pos + 1] << 16
                          | padded[byte_pos + 2] << 8 | padded[byte_pos + 3])
                         >> (32 - size - (pos & 7))) & ((1 << size) - 1)
                pos += size
                if value < (1 << (size - 1)):
                    value -= (1 << size) - 1
                block[zigzag[k]] = value
                k += 1
            mcu_blocks.append(block)
        if pos > bit_count:
            break
        blocks.extend(mcu_blocks)
        mcus += 1
        used = pos
    return blocks, mcus, used


def huffman_encode(blocks, info):
    """Inverse of ``huffman_decode`` for complete MCUs: returns (bytes,
    bit_count) of the destuffed bit string (last byte zero-padded)."""
    layout = info.block_layout()
    blocks_per_mcu = len(layout)
    tables = [(component, info.components[component][3].codes,
               info.components[component][4].codes) for component, _, _ in layout]
    dc_prediction = [0] * len(info.components)
    zigzag = ZIGZAG
    out = bytearray()
    pending = 0       # bits not yet written to out
    pending_count = 0
    total_bits = 0
    for block_index, block in enumerate(blocks):
        component, dc_codes, ac_codes = tables[block_index % blocks_per_mcu]
        difference = block[0] - dc_prediction[component]
        dc_prediction[component] = block[0]
        size = abs(difference).bit_length()
        code, length = dc_codes[size]
        pending = (pending << length) | code
        pending_count += length
        if size:
            # negative values are sent as value - 1 in `size` bits
            pending = (pending << size) | (difference if difference > 0
                                           else difference + (1 << size) - 1)
            pending_count += size
        run = 0
        for k in range(1, 64):
            value = block[zigzag[k]]
            if not value:
                run += 1
                continue
            while run > 15:
                code, length = ac_codes[0xF0]
                pending = (pending << length) | code
                pending_count += length
                run -= 16
            size = abs(value).bit_length()
            code, length = ac_codes[(run << 4) | size]
            pending = (pending << length) | code
            pending_count += length
            pending = (pending << size) | (value if value > 0 else value + (1 << size) - 1)
            pending_count += size
            run = 0
        if run:
            code, length = ac_codes[0]  # EOB
            pending = (pending << length) | code
            pending_count += length
        if pending_count >= 64:
            keep = pending_count & 7
            byte_count = pending_count >> 3
            out += (pending >> keep).to_bytes(byte_count, "big")
            pending &= (1 << keep) - 1
            pending_count = keep
            total_bits += byte_count * 8
    total_bits += pending_count
    if pending_count:
        pad = (-pending_count) & 7
        out += (pending << pad).to_bytes((pending_count + pad) >> 3, "big")
    return bytes(out), total_bits


def symbol_counts(blocks, info):
    """How often each Huffman symbol occurs when ``blocks`` (complete MCUs)
    are coded: a list of (HuffTable, 256 counts), one entry per distinct
    table of the scan, in order of first use. Same symbols as
    ``huffman_encode`` writes."""
    layout = info.block_layout()
    blocks_per_mcu = len(layout)
    counts = {}  # id(table) -> counts
    order = []
    tables = []
    for component, _, _ in layout:
        pair = []
        for table in info.components[component][3:5]:
            if id(table) not in counts:
                counts[id(table)] = [0] * 256
                order.append(table)
            pair.append(counts[id(table)])
        tables.append((component, pair[0], pair[1]))
    dc_prediction = [0] * len(info.components)
    zigzag = ZIGZAG
    for block_index, block in enumerate(blocks):
        component, dc_counts, ac_counts = tables[block_index % blocks_per_mcu]
        difference = block[0] - dc_prediction[component]
        dc_prediction[component] = block[0]
        dc_counts[abs(difference).bit_length()] += 1
        run = 0
        for k in range(1, 64):
            value = block[zigzag[k]]
            if not value:
                run += 1
                continue
            if run > 15:
                ac_counts[0xF0] += run >> 4
                run &= 15
            ac_counts[(run << 4) | abs(value).bit_length()] += 1
            run = 0
        if run:
            ac_counts[0] += 1  # EOB
    return [(table, counts[id(table)]) for table in order]


def optimal_table(counts):
    """The Huffman table libjpeg makes for these symbol counts when it
    optimizes the tables (jpeg_gen_optimal_table in jchuff.c, the procedure
    of the JPEG standard, section K.2): 16 bytes "codes of each length",
    then the symbols by code length. Returns None for counts it cannot code
    (more than 32 bits deep).

    The steps are the usual Huffman merge with libjpeg's tie rule (of equal
    counts, the larger symbol is merged first), a 257th symbol of count 1
    that keeps the all-ones code unused, and the standard's rule that
    shortens codes longer than 16 bits."""
    frequency = list(counts) + [1]
    code_size = [0] * 257
    others = [-1] * 257  # next symbol in the same subtree
    while True:
        first = second = -1
        smallest = 1 << 62
        for symbol in range(257):
            if frequency[symbol] and frequency[symbol] <= smallest:
                smallest = frequency[symbol]
                first = symbol
        smallest = 1 << 62
        for symbol in range(257):
            if frequency[symbol] and frequency[symbol] <= smallest and symbol != first:
                smallest = frequency[symbol]
                second = symbol
        if second < 0:
            break
        frequency[first] += frequency[second]
        frequency[second] = 0
        # Every symbol under the two merged subtrees gets one bit longer;
        # the second subtree's chain is hung after the first one's.
        symbol = first
        code_size[symbol] += 1
        while others[symbol] >= 0:
            symbol = others[symbol]
            code_size[symbol] += 1
        others[symbol] = second
        symbol = second
        code_size[symbol] += 1
        while others[symbol] >= 0:
            symbol = others[symbol]
            code_size[symbol] += 1
    if max(code_size) > 32:
        return None
    lengths = [0] * 34
    for symbol in range(257):
        if code_size[symbol]:
            lengths[code_size[symbol]] += 1
    for length in range(32, 16, -1):
        while lengths[length] > 0:
            shorter = length - 2
            while lengths[shorter] == 0:
                shorter -= 1
            lengths[length] -= 2
            lengths[length - 1] += 1
            lengths[shorter + 1] += 2
            lengths[shorter] -= 1
    longest = 16
    while lengths[longest] == 0:
        longest -= 1
    lengths[longest] -= 1  # the 257th symbol
    symbols = [symbol for length in range(1, 33) for symbol in range(256)
               if code_size[symbol] == length]
    return bytes(lengths[1:17]) + bytes(symbols)


def regenerated_tables(blocks, info):
    """(HuffTable, table bytes) for every table of the scan: the bytes an
    optimizing encoder would have written for it, or None."""
    return [(table, optimal_table(counts)) for table, counts in symbol_counts(blocks, info)]


def scaled_quant_table(kind, quality):
    """The 64 bytes (zigzag order, as in a DQT segment) of standard table
    ``kind`` (0 luminance, 1 chrominance) at ``quality`` 1..100, scaled the
    way libjpeg does (jpeg_set_quality, baseline: values clamped to 1..255)."""
    scale = 5000 // quality if quality < 50 else 200 - 2 * quality
    table = STANDARD_QUANT[kind]
    return bytes(min(255, max(1, (table[ZIGZAG[k]] * scale + 50) // 100)) for k in range(64))


def pack_quant_tables(data):
    """``data`` with every 8-bit quantization table that equals a scaled
    standard table replaced by 0, 1 + 100 * kind + (quality - 1), then 62
    zeros (a real table never starts with 0). Returns ``data`` itself if
    there is no such table or if ``unpack_quant_tables`` would not give it
    back."""
    spans = []
    try:
        parse_streams(data, spans)
    except (ValueError, IndexError):  # not JPEG headers after all
        return data
    known = {}
    for kind in (0, 1):
        for quality in range(1, 101):
            # several qualities can give the same table (e.g. all ones)
            known.setdefault(scaled_quant_table(kind, quality), 100 * kind + quality)
    packed = bytearray(data)
    for start in spans:
        code = known.get(bytes(data[start:start + 64]))
        if code:
            packed[start:start + 64] = bytes([0, code]) + bytes(62)
    packed = bytes(packed)
    if packed == data:
        return data
    try:
        if unpack_quant_tables(packed) != data:
            return data
    except (ValueError, IndexError):
        return data
    return packed


def unpack_quant_tables(data):
    """Inverse of ``pack_quant_tables``."""
    spans = []
    parse_streams(data, spans)
    unpacked = bytearray(data)
    for start in spans:
        code = data[start + 1]
        if data[start] == 0 and 1 <= code <= 200 and not any(data[start + 2:start + 64]):
            unpacked[start:start + 64] = scaled_quant_table((code - 1) // 100,
                                                            (code - 1) % 100 + 1)
    return bytes(unpacked)
