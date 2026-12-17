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
         so assuming the image is continuous across the block border gives a
         numeric prediction of each edge coefficient from the neighbouring
         block (Lepton's edge prediction, via 1-D DCT profiles). Its size and
         sign are used as contexts;
      4. the DC value, predicted the same way from both borders.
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
MIX_LR = 6
W_INIT = (1 << 16) * 3 // 10

# Interior coefficients (row >= 1, col >= 1): (zigzag index, natural index).
INTERIOR = tuple((k, ZIGZAG[k]) for k in range(1, 64)
                 if ZIGZAG[k] >> 3 and ZIGZAG[k] & 7)
INTERIOR_NAT = tuple(z for _, z in INTERIOR)

# Edge prediction weights, scaled by 4096 (see _edge_weights).
_R2 = 1 / math.sqrt(2)
_COS = [math.cos(v * math.pi / 16) for v in range(8)]
W_NEIGH = [4096] + [int(round(4096 * (-1) ** w * _COS[w] / _R2)) for w in range(1, 8)]
W_CUR = [0] + [int(round(4096 * _COS[w] / _R2)) for w in range(1, 8)]

# Context table layout: name -> size; offsets assigned below.
_SIZES = (
    ("NZ0", 2 * 15 * 64), ("NZ1", 3 * 22 * 64), ("NZ2", 3 * 22 * 64),
    ("ZF0", 2 * 64 * 8 * 10), ("ZF1", 2 * 64 * 16 * 4), ("ZF2", 2 * 24 * 8 * 8),
    ("MG0", 2 * 17 * 10 * 11), ("MG1", 2 * 24 * 16 * 11), ("MG2", 2 * 16 * 16 * 11),
    ("MT0", 2 * 12 * 12 * 10), ("MT1", 2 * 64 * 12 * 12),
    ("SG", 2 * 64),
    ("EN0", 2 * 2 * 9 * 8), ("EN1", 2 * 2 * 16 * 8),
    ("EZ0", 2 * 2 * 8 * 9 * 4), ("EZ1", 2 * 2 * 8 * 8), ("EZ2", 2 * 2 * 9 * 8),
    ("EM0", 2 * 2 * 8 * 9 * 11), ("EM1", 2 * 8 * 16 * 11),
    ("EMT", 2 * 12 * 12 * 9), ("ESG", 2 * 3 * 9 * 5),
    ("DC0", 2 * 13 * 21), ("DC1", 2 * 13 * 21), ("DCS", 2), ("DCM", 2 * 17 * 2),
    # model version 2 only:
    ("MGN", 2 * 64 * 64 * 11), ("SGA", 2 * 64 * 9), ("SGB", 2 * 64 * 9),
)
_OFFSETS = {}
_total = 0
for _name, _size in _SIZES:
    _OFFSETS[_name] = _total
    _total += _size
TABLE_SIZE = _total

# Mixer weight sets (3 weights each).
_WSETS = (("NZ", 64), ("ZF", 8), ("MG", 2 * 11), ("MT", 2),
          ("EN", 8), ("EZ", 4), ("EM", 2 * 11), ("DC", 21),
          ("MG4", 2 * 11 * 4 // 3 + 1), ("SG3", 2 * 64))  # version 2 only
_WOFF = {}
_total = 0
for _name, _size in _WSETS:
    _WOFF[_name] = _total * 3
    _total += _size
WEIGHT_SETS = _total


# ---- Classes ---- #

class BitCoder(object):
    """Adaptive binary probabilities + 2/3-input mixer + arithmetic coder.

    ``enc`` is a rangecoder.BinaryEncoder or None; ``dec`` a BinaryDecoder or
    None. Each ``codeN`` call codes ``bit`` (encoder) or returns the decoded
    bit (decoder), then updates the model."""

    def __init__(self, enc=None, dec=None):
        self.t = [32768 << 7] * TABLE_SIZE
        self.w = [W_INIT] * (WEIGHT_SETS * 3)
        self.stretch, self.squash = logistic_tables()
        self.decoding = dec is not None
        self.enc_bit = enc.encode if enc is not None else None
        self.dec_bit = dec.decode if dec is not None else None

    def code1(self, i, bit):
        t = self.t
        v = t[i]
        p = v >> 7
        pr = p >> 4
        if pr < 1:
            pr = 1
        elif pr > 4095:
            pr = 4095
        if self.decoding:
            bit = self.dec_bit(pr)
        else:
            self.enc_bit(bit, pr)
        n = v & 127
        if bit:
            p += ((65535 - p) * RATE[n]) >> 16
        else:
            p -= (p * RATE[n]) >> 16
        if n < COUNT_LIMIT:
            n += 1
        t[i] = (p << 7) | n
        return bit

    def code2(self, i0, i1, wi, bit):
        t = self.t
        w = self.w
        st = self.stretch
        v0 = t[i0]
        v1 = t[i1]
        s0 = st[v0 >> 11]
        s1 = st[v1 >> 11]
        dot = (w[wi] * s0 + w[wi + 1] * s1) >> 16
        if dot > 2047:
            dot = 2047
        elif dot < -2047:
            dot = -2047
        pr = self.squash[dot + 2048]
        if self.decoding:
            bit = self.dec_bit(pr)
        else:
            self.enc_bit(bit, pr)
        err = ((bit << 12) - pr) * MIX_LR
        w[wi] += (s0 * err) >> 14
        w[wi + 1] += (s1 * err) >> 14
        if bit:
            n = v0 & 127
            p = v0 >> 7
            p += ((65535 - p) * RATE[n]) >> 16
            t[i0] = (p << 7) | (n + 1 if n < COUNT_LIMIT else n)
            n = v1 & 127
            p = v1 >> 7
            p += ((65535 - p) * RATE[n]) >> 16
            t[i1] = (p << 7) | (n + 1 if n < COUNT_LIMIT else n)
        else:
            n = v0 & 127
            p = v0 >> 7
            p -= (p * RATE[n]) >> 16
            t[i0] = (p << 7) | (n + 1 if n < COUNT_LIMIT else n)
            n = v1 & 127
            p = v1 >> 7
            p -= (p * RATE[n]) >> 16
            t[i1] = (p << 7) | (n + 1 if n < COUNT_LIMIT else n)
        return bit

    def code4(self, i0, i1, i2, i3, wi, bit):
        t = self.t
        w = self.w
        st = self.stretch
        v0 = t[i0]
        v1 = t[i1]
        v2 = t[i2]
        v3 = t[i3]
        s0 = st[v0 >> 11]
        s1 = st[v1 >> 11]
        s2 = st[v2 >> 11]
        s3 = st[v3 >> 11]
        dot = (w[wi] * s0 + w[wi + 1] * s1 + w[wi + 2] * s2 + w[wi + 3] * s3) >> 16
        if dot > 2047:
            dot = 2047
        elif dot < -2047:
            dot = -2047
        pr = self.squash[dot + 2048]
        if self.decoding:
            bit = self.dec_bit(pr)
        else:
            self.enc_bit(bit, pr)
        err = ((bit << 12) - pr) * MIX_LR
        w[wi] += (s0 * err) >> 14
        w[wi + 1] += (s1 * err) >> 14
        w[wi + 2] += (s2 * err) >> 14
        w[wi + 3] += (s3 * err) >> 14
        for i, v in ((i0, v0), (i1, v1), (i2, v2), (i3, v3)):
            n = v & 127
            p = v >> 7
            if bit:
                p += ((65535 - p) * RATE[n]) >> 16
            else:
                p -= (p * RATE[n]) >> 16
            t[i] = (p << 7) | (n + 1 if n < COUNT_LIMIT else n)
        return bit

    def code3(self, i0, i1, i2, wi, bit):
        t = self.t
        w = self.w
        st = self.stretch
        v0 = t[i0]
        v1 = t[i1]
        v2 = t[i2]
        s0 = st[v0 >> 11]
        s1 = st[v1 >> 11]
        s2 = st[v2 >> 11]
        dot = (w[wi] * s0 + w[wi + 1] * s1 + w[wi + 2] * s2) >> 16
        if dot > 2047:
            dot = 2047
        elif dot < -2047:
            dot = -2047
        pr = self.squash[dot + 2048]
        if self.decoding:
            bit = self.dec_bit(pr)
        else:
            self.enc_bit(bit, pr)
        err = ((bit << 12) - pr) * MIX_LR
        w[wi] += (s0 * err) >> 14
        w[wi + 1] += (s1 * err) >> 14
        w[wi + 2] += (s2 * err) >> 14
        if bit:
            n = v0 & 127
            p = v0 >> 7
            t[i0] = ((p + (((65535 - p) * RATE[n]) >> 16)) << 7) | (n + 1 if n < COUNT_LIMIT else n)
            n = v1 & 127
            p = v1 >> 7
            t[i1] = ((p + (((65535 - p) * RATE[n]) >> 16)) << 7) | (n + 1 if n < COUNT_LIMIT else n)
            n = v2 & 127
            p = v2 >> 7
            t[i2] = ((p + (((65535 - p) * RATE[n]) >> 16)) << 7) | (n + 1 if n < COUNT_LIMIT else n)
        else:
            n = v0 & 127
            p = v0 >> 7
            t[i0] = ((p - ((p * RATE[n]) >> 16)) << 7) | (n + 1 if n < COUNT_LIMIT else n)
            n = v1 & 127
            p = v1 >> 7
            t[i1] = ((p - ((p * RATE[n]) >> 16)) << 7) | (n + 1 if n < COUNT_LIMIT else n)
            n = v2 & 127
            p = v2 >> 7
            t[i2] = ((p - ((p * RATE[n]) >> 16)) << 7) | (n + 1 if n < COUNT_LIMIT else n)
        return bit


# ---- Functions ---- #

def _bucket(m):
    """0, 1, 2, then one bucket per power of two, capped at 9."""
    if m < 3:
        return m
    b = 1 + m.bit_length()
    return b if b < 9 else 9


def _count_bucket(pn):
    """Bucket of a predicted non-zero count (-1 = unknown) into 0..14."""
    if pn < 4:
        return pn + 1
    bl = pn.bit_length()
    b = 3 + (bl - 2) * 2 + ((pn >> (bl - 2)) & 1)
    return b if b < 14 else 14


def _pred_bucket(num, den):
    """Bucket of |num / den| in half units: 0 if < 0.5, else 2..8."""
    if num < 0:
        num = -num
    a2 = (2 * num) // den
    if not a2:
        return 0
    b = 1 + a2.bit_length()
    return b if b < 8 else 8


def code_scan(coder, info, blocks, version=1):
    """Code (or, when decoding, fill in) ``blocks``: a flat list of 64-entry
    natural-order coefficient lists in MCU order, as ``huffman_decode`` makes.
    ``info`` is the jpeg_format.ScanInfo of the scan. Model version 2 adds a
    context (position, non-zero count of the block) to the magnitude size
    and two contexts (signs of the same coefficient in the blocks above and
    to the left; signs of the coefficients above and left in this block) to
    the sign of interior coefficients."""
    o = _OFFSETS
    NZ0, NZ1, NZ2 = o["NZ0"], o["NZ1"], o["NZ2"]
    ZF0, ZF1, ZF2 = o["ZF0"], o["ZF1"], o["ZF2"]
    MG0, MG1, MG2 = o["MG0"], o["MG1"], o["MG2"]
    MT0, MT1, SG = o["MT0"], o["MT1"], o["SG"]
    EN0, EN1 = o["EN0"], o["EN1"]
    EZ0, EZ1, EZ2 = o["EZ0"], o["EZ1"], o["EZ2"]
    EM0, EM1, EMT, ESG = o["EM0"], o["EM1"], o["EMT"], o["ESG"]
    DC0, DC1, DCS, DCM = o["DC0"], o["DC1"], o["DCS"], o["DCM"]
    wo = _WOFF
    WNZ, WZF, WMG, WMT = wo["NZ"], wo["ZF"], wo["MG"], wo["MT"]
    WEN, WEZ, WEM, WDC = wo["EN"], wo["EZ"], wo["EM"], wo["DC"]
    code1 = coder.code1
    code2 = coder.code2
    code3 = coder.code3
    code4 = coder.code4
    decoding = coder.decoding
    v2 = version >= 2
    MGN, SGA, SGB = o["MGN"], o["SGA"], o["SGB"]
    WMG4, WSG3 = wo["MG4"], wo["SG3"]

    layout = info.block_layout()
    per_mcu = len(layout)
    ncomp = len(info.comps)
    gw = [info.mcu_x * c[0] for c in info.comps]  # grid width per component
    grids = [dict() for _ in range(ncomp)]
    # per component: q (natural), weights for neighbour/current profiles
    qs = [c[2] for c in info.comps]
    nq = [[[qs[ci][w * 8 + u] * W_NEIGH[w] for w in range(8)] for u in range(8)]
          for ci in range(ncomp)]  # nq[ci][u][w]: column u, row w
    cq = [[[qs[ci][w * 8 + u] * W_CUR[w] for w in range(8)] for u in range(8)]
          for ci in range(ncomp)]
    nq_r = [[[qs[ci][u * 8 + w] * W_NEIGH[w] for w in range(8)] for u in range(8)]
            for ci in range(ncomp)]  # row u, column w
    cq_r = [[[qs[ci][u * 8 + w] * W_CUR[w] for w in range(8)] for u in range(8)]
            for ci in range(ncomp)]

    for b, blk in enumerate(blocks):
        m, j = divmod(b, per_mcu)
        ci, dy, dx = layout[j]
        my, mx = divmod(m, info.mcu_x)
        h, v = info.comps[ci][0], info.comps[ci][1]
        row = my * v + dy
        col = mx * h + dx
        cc = 1 if ci else 0
        c3 = ci if ci < 3 else 2
        grid = grids[ci]
        key = row * gw[ci] + col
        A = grid.get(key - gw[ci]) if row else None
        L = grid.get(key - 1) if col else None
        q = qs[ci]

        # ---- 1. interior non-zero count ----
        nzA = A[1] if A else -1
        nzL = L[1] if L else -1
        if A and L:
            pn = (nzA + nzL + 1) >> 1
        else:
            pn = nzA if A else nzL
        i0 = NZ0 + (cc * 15 + _count_bucket(pn)) * 64
        i1 = NZ1 + (c3 * 22 + (nzA if nzA < 20 else 20) + 1) * 64
        i2 = NZ2 + (c3 * 22 + (nzL if nzL < 20 else 20) + 1) * 64
        if decoding:
            nz = 0
        else:
            nz = 0
            for z in INTERIOR_NAT:
                if blk[z]:
                    nz += 1
        t = 1
        for sh in range(5, -1, -1):
            t = (t << 1) | code3(i0 + t, i1 + t, i2 + t, WNZ + t * 3, (nz >> sh) & 1)
        nz = t - 64
        if nz > 49:
            raise ValueError("corrupt JPEG payload")

        # ---- 2. interior coefficients ----
        rem = nz
        nzpos = []  # natural positions of the non-zero coefficients
        Ab = A[0] if A else None
        Lb = L[0] if L else None
        for k, z in INTERIOR:
            if not rem:
                break
            ak = Ab[z] if Ab else 0
            if ak < 0:
                ak = -ak
            lk = Lb[z] if Lb else 0
            if lk < 0:
                lk = -lk
            mb = _bucket((ak + lk + 1) >> 1 if (Ab and Lb) else ak + lk)
            up = blk[z - 8] if z >= 16 else 0
            if up < 0:
                up = -up
            lf = blk[z - 1] if z & 7 > 1 else 0
            if lf < 0:
                lf = -lf
            ib = (up if up < 3 else 3) * 4 + (lf if lf < 3 else 3)
            r3 = rem if rem < 3 else 3
            kb = k if k < 16 else 16 + (k >> 3)
            a7 = ak if ak < 7 else 7
            l7 = lk if lk < 7 else 7
            val = blk[z]
            if not code3(ZF0 + ((cc * 64 + k) * 8 + (rem if rem < 7 else 7)) * 10 + mb,
                         ZF1 + ((cc * 64 + k) * 16 + ib) * 4 + r3,
                         ZF2 + ((cc * 24 + kb) * 8 + a7) * 8 + l7,
                         WZF + (cc * 4 + r3) * 3, 1 if val else 0):
                continue
            rem -= 1
            a = -val if val < 0 else val
            s = a.bit_length()
            kb2 = k if k < 16 else 16
            g0 = MG0 + ((cc * 17 + kb2) * 10 + mb) * 11
            g1 = MG1 + ((cc * 24 + kb) * 16 + ib) * 11
            g2 = MG2 + ((cc * 16 + (ak if ak < 15 else 15)) * 16 + (lk if lk < 15 else 15)) * 11
            u = 1
            if v2:
                g3 = MGN + ((cc * 64 + k) * 64 + (nz if nz < 63 else 63)) * 11
                while u < 10:
                    if not code4(g0 + u, g1 + u, g2 + u, g3 + u, WMG4 + (cc * 11 + u) * 4,
                                 1 if u < s else 0):
                        break
                    u += 1
            else:
                while u < 10:
                    if not code3(g0 + u, g1 + u, g2 + u, WMG + (cc * 11 + u) * 3,
                                 1 if u < s else 0):
                        break
                    u += 1
            s = u
            a = 1
            for sh in range(s - 2, -1, -1):
                jj = sh if sh >= s - 4 else 11
                a = (a << 1) | code2(MT0 + ((cc * 12 + s) * 12 + jj) * 10 + (mb if sh == s - 2 else 0),
                                     MT1 + ((cc * 64 + k) * 12 + s) * 12 + sh,
                                     WMT + cc * 3, (val >> sh) & 1 if val > 0 else ((-val) >> sh) & 1)
            if v2:
                sa = Ab[z] if Ab else 0
                sl = Lb[z] if Lb else 0
                su = blk[z - 8] if z >= 16 else 0
                sf = blk[z - 1] if z & 7 > 1 else 0
                sab = (0 if not sa else (1 if sa > 0 else 2)) * 3 + (0 if not sl else (1 if sl > 0 else 2))
                suf = (0 if not su else (1 if su > 0 else 2)) * 3 + (0 if not sf else (1 if sf > 0 else 2))
                ck = cc * 64 + k
                neg = code3(SG + ck, SGA + ck * 9 + sab, SGB + ck * 9 + suf, WSG3 + ck * 3,
                            1 if val < 0 else 0)
            else:
                neg = code1(SG + cc * 64 + k, 1 if val < 0 else 0)
            if neg:
                a = -a
            blk[z] = a
            nzpos.append(z)
        if rem:
            raise ValueError("corrupt JPEG payload")

        # ---- profiles of the interior for the edge predictions ----
        colsum = [0] * 8  # column u: sum over rows w >= 1 of X[w][u] * q * W_CUR[w]
        rowsum = [0] * 8
        cqi = cq[ci]
        cqri = cq_r[ci]
        for z in nzpos:
            x = blk[z]
            r = z >> 3
            c = z & 7
            colsum[c] += x * cqi[c][r]
            rowsum[r] += x * cqri[r][c]

        # ---- 3. edges: top row (from A), left column (from L) ----
        enzs = [0, 0]
        for edge in (0, 1):
            N = A if edge == 0 else L
            nprof = (N[2] if edge == 0 else N[3]) if N else None
            cursum = colsum if edge == 0 else rowsum
            step = 1 if edge == 0 else 8
            enz = 0
            if not decoding:
                for u in range(1, 8):
                    if blk[u * step]:
                        enz += 1
            nb = N[4 + edge] if N else 8
            e0 = EN0 + ((cc * 2 + edge) * 9 + nb) * 8
            e1 = EN1 + ((cc * 2 + edge) * 16 + (nz if nz < 15 else 15)) * 8
            t = 1
            for sh in (2, 1, 0):
                t = (t << 1) | code2(e0 + t, e1 + t, WEN + t * 3, (enz >> sh) & 1)
            enz = t - 8
            enzs[edge] = enz
            rem = enz
            Nb = N[0] if N else None
            nz7 = nz if nz < 7 else 7
            for u in range(1, 8):
                if not rem:
                    break
                z = u * step
                if nprof is not None:
                    num = nprof[u] - cursum[u]
                    den = 4096 * q[z]
                    pb = _pred_bucket(num, den)
                else:
                    num = 0
                    pb = 0
                ak = Nb[z] if Nb else 0
                if ak < 0:
                    ak = -ak
                r3 = rem if rem < 3 else 3
                ce = cc * 2 + edge
                val = blk[z]
                if not code3(EZ0 + ((ce * 8 + u) * 9 + pb) * 4 + r3,
                             EZ1 + (ce * 8 + u) * 8 + (ak if ak < 7 else 7),
                             EZ2 + (ce * 9 + pb) * 8 + nz7,
                             WEZ + ce * 3, 1 if val else 0):
                    continue
                rem -= 1
                a = -val if val < 0 else val
                s = a.bit_length()
                g0 = EM0 + ((ce * 8 + u) * 9 + pb) * 11
                g1 = EM1 + ((cc * 8 + u) * 16 + (ak if ak < 15 else 15)) * 11
                uu = 1
                while uu < 10:
                    if not code2(g0 + uu, g1 + uu, WEM + (cc * 11 + uu) * 3, 1 if uu < s else 0):
                        break
                    uu += 1
                s = uu
                a = 1
                for sh in range(s - 2, -1, -1):
                    jj = sh if sh >= s - 4 else 11
                    a = (a << 1) | code1(EMT + ((cc * 12 + s) * 12 + jj) * 9 + (pb if sh == s - 2 else 0),
                                         (val >> sh) & 1 if val > 0 else ((-val) >> sh) & 1)
                sp = 0 if num > 0 else (1 if num < 0 else 2)
                if code1(ESG + ((cc * 3 + sp) * 9 + pb) * 5 + (s if s < 4 else 4), 1 if val < 0 else 0):
                    a = -a
                blk[z] = a
                nzpos.append(z)
            if rem:
                raise ValueError("corrupt JPEG payload")

        # ---- 4. DC, predicted from both borders ----
        den = 4096 * q[0]
        preds = []
        if A:
            s_ = 0
            for w in range(1, 8):
                if blk[w * 8]:
                    s_ += blk[w * 8] * cqi[0][w]
            preds.append(A[2][0] - s_)
        if L:
            s_ = 0
            for w in range(1, 8):
                if blk[w]:
                    s_ += blk[w] * cqri[0][w]
            preds.append(L[3][0] - s_)
        if len(preds) == 2:
            num = preds[0] + preds[1]
            pdc = (num + den) // (2 * den)
            spread = abs(preds[0] - preds[1]) // den
        elif preds:
            pdc = (2 * preds[0] + den) // (2 * den)
            spread = 16
        else:
            pdc = 0
            spread = 64
        spb = spread.bit_length()
        if spb > 12:
            spb = 12
        d = blk[0] - pdc
        a = -d if d < 0 else d
        s = a.bit_length()
        d0 = DC0 + (cc * 13 + spb) * 21
        d1 = DC1 + (cc * 13 + (nz if nz < 12 else 12)) * 21
        u = 0
        while u < 20:
            if not code2(d0 + u, d1 + u, WDC + u * 3, 1 if u < s else 0):
                break
            u += 1
        s = u
        if s:
            neg = code1(DCS + cc, 1 if d < 0 else 0)
            a = 1
            for sh in range(s - 2, -1, -1):
                a = (a << 1) | code1(DCM + (cc * 17 + (s if s < 16 else 16)) * 2 + (1 if sh == s - 2 else 0),
                                     (a_bits(d) >> sh) & 1)
            d = -a if neg else a
        else:
            d = 0
        blk[0] = pdc + d
        if blk[0]:
            nzpos.append(0)

        # ---- remember this block for its neighbours ----
        nq_c = nq[ci]
        nq_rr = nq_r[ci]
        bottom = [0] * 8  # column profiles at this block's bottom row
        right = [0] * 8   # row profiles at this block's right column
        for z in nzpos:
            x = blk[z]
            r = z >> 3
            c = z & 7
            bottom[c] += x * nq_c[c][r]
            right[r] += x * nq_rr[r][c]
        grid[key] = (blk, nz, bottom, right, enzs[0], enzs[1])


def a_bits(d):
    return -d if d < 0 else d
