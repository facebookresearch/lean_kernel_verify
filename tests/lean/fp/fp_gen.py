# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Test vectors for lean/KV/Fp.lean from the reference fp_ref.py (tests/lean/run_all.sh).

    fp_gen.py OUT                 self-check fp_ref, then write OUT/vectors.bin
    fp_gen.py --tables OUT        write OUT/tables.bin, every exhaustive table in full (minutes)
    fp_gen.py --digests           rewrite tables.txt next to this file from the reference (minutes)

1. Self-check of the reference: f32, f16 and f64 add, sub, mul, div, sqrt (and f64 fma where
   Python has math.fma) against Python floats rounded with `struct` (a double rounding that is
   innocuous for f32 and f16 at nearest even); for every format of at most 16 bits, rounding
   in every mode, with `.satfinite`, against a search among all its values; decode then pack
   gives every non-NaN code back; the GPU probes of `fp_ref.probes()` (the model's open
   choices) give their model results, which go into the vectors too.
2. vectors.bin: records of an operation, its formats, mode, modifiers, operands and the code
   fp_ref computes, for every operation x format x mode: edge cases (zeros, subnormals, the
   least normal, one and its neighbours, the greatest value, infinities, NaNs), ties, overflow
   boundaries and random operands. Lean (tests/lean/fp/fp_vectors.lean, `KV.Fp.Vectors`)
   evaluates each record and compares the code.
3. tables.txt: one line per exhaustive table (every pair of e4m3, e5m2 and e2m1 codes for the
   binary operations, every code of the formats of at most 16 bits for the unary ones and
   cvt) with the FNV-1a 64 digest of the reference's results; Lean computes each table and
   compares its digest. The reference takes minutes for them, so their digests are kept here;
   after a change of fp_ref.py, rerun --digests. --tables writes the full tables, which
   fp_vectors.lean compares entry by entry when LKV_FP_TABLES names the file.

Record (little-endian, 40 bytes): op u8, fa u8, fb u8, mode u8, flags u16, 0 u16, a, b, c,
expected u64. Formats are indexes into fp_ref.FORMATS, modes into fp_ref.MODES; fb is the
destination format of cvt and cvtI2F's source... see OPS.
"""

import math
import random
import struct
import sys
from bisect import bisect_right
from fractions import Fraction
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import fp_ref as R  # noqa: E402

# Operation codes, shared with lean/KV/Fp/Vectors.lean. fb: the cvt destination format, the
# comparison of setp (index into R.CMPS), the property of testp (R.TESTPS), the integer type of
# cvtF2I (index into INTS); for cvtI2F fa is the integer type and fb the destination format.
OPS = {
    "add": 0, "sub": 1, "mul": 2, "fma": 3, "div": 4, "rcp": 5, "sqrt": 6, "min": 7, "max": 8,
    "abs": 9, "neg": 10, "copysign": 11, "setp": 12, "testp": 13, "cvt": 14, "cvtri": 15,
    "f2i": 16, "i2f": 17, "min3": 18, "max3": 19, "setpall": 20, "testpall": 21,
}  # fmt: skip
INTS = [
    (8, True),
    (16, True),
    (32, True),
    (64, True),
    (8, False),
    (16, False),
    (32, False),
    (64, False),
]
FTZ, SAT, SATFINITE, RELU, PZO, NANOUT, ABS, XORSIGN = (1 << i for i in range(8))
REC = struct.Struct("<BBBBHH4Q")


def flags_of(o: R.Opts) -> int:
    """The flag bits of the modifiers of o (the inverse of opts)."""
    return (
        (FTZ if o.ftz else 0) | (SAT if o.sat else 0) | (SATFINITE if o.satfinite else 0)
        | (RELU if o.relu else 0) | (PZO if o.pzo else 0)
    )  # fmt: skip


def opts(mode: int, flags: int) -> R.Opts:
    return R.Opts(
        mode=R.MODES[mode], ftz=bool(flags & FTZ), sat=bool(flags & SAT),
        satfinite=bool(flags & SATFINITE), relu=bool(flags & RELU), pzo=bool(flags & PZO),
    )  # fmt: skip


def handlers():
    """The reference of each operation: (format, options, fb, mode, flags, a, b, c) to a code (a
    predicate as 0 or 1)."""

    def mm(o, flags):
        return {
            "ftz": o.ftz,
            "nan_out": bool(flags & NANOUT),
            "abs_mod": bool(flags & ABS),
        }

    def f2i(f, o, fb, mode, a):
        bits, signed = INTS[fb]
        return R.cvt_f2i(f, bits, signed, R.MODES[mode], o.ftz, a)

    return {
        0: lambda f, o, fb, mode, flags, a, b, c: R.add(f, o, a, b),
        1: lambda f, o, fb, mode, flags, a, b, c: R.sub(f, o, a, b),
        2: lambda f, o, fb, mode, flags, a, b, c: R.mul(f, o, a, b),
        3: lambda f, o, fb, mode, flags, a, b, c: R.fma(f, o, a, b, c),
        4: lambda f, o, fb, mode, flags, a, b, c: R.div(f, o, a, b),
        5: lambda f, o, fb, mode, flags, a, b, c: R.rcp(f, o, a),
        6: lambda f, o, fb, mode, flags, a, b, c: R.sqrt(f, o, a),
        7: lambda f, o, fb, mode, flags, a, b, c: R.minmax(f, False, a, b, xorsign=bool(flags & XORSIGN), **mm(o, flags)),
        8: lambda f, o, fb, mode, flags, a, b, c: R.minmax(f, True, a, b, xorsign=bool(flags & XORSIGN), **mm(o, flags)),
        9: lambda f, o, fb, mode, flags, a, b, c: R.abs_(f, o.ftz, a),
        10: lambda f, o, fb, mode, flags, a, b, c: R.neg(f, o.ftz, a),
        11: lambda f, o, fb, mode, flags, a, b, c: R.copysign(f, a, b),
        12: lambda f, o, fb, mode, flags, a, b, c: int(R.setp(f, R.CMPS[fb], o.ftz, a, b)),
        13: lambda f, o, fb, mode, flags, a, b, c: int(R.testp(f, R.TESTPS[fb], a)),
        14: lambda f, o, fb, mode, flags, a, b, c: R.cvt(f, R.FORMATS[fb], o, a),
        15: lambda f, o, fb, mode, flags, a, b, c: R.cvt_round_int(f, R.MODES[mode], o.ftz, a),
        16: lambda f, o, fb, mode, flags, a, b, c: f2i(f, o, fb, mode, a),
        18: lambda f, o, fb, mode, flags, a, b, c: R.minmax3(f, False, a, b, c, **mm(o, flags)),
        19: lambda f, o, fb, mode, flags, a, b, c: R.minmax3(f, True, a, b, c, **mm(o, flags)),
        20: lambda f, o, fb, mode, flags, a, b, c: sum(
            R.setp(f, cmp, o.ftz, a, b) << i for i, cmp in enumerate(R.CMPS)),
        21: lambda f, o, fb, mode, flags, a, b, c: sum(R.testp(f, t, a) << i for i, t in enumerate(R.TESTPS)),
    }  # fmt: skip


def evaluate(
    op: int, fa: int, fb: int, mode: int, flags: int, a: int, b: int, c: int
) -> int:
    """fp_ref's result of a record (a code, or a predicate as 0/1)."""
    o = opts(mode, flags)
    if op == OPS["i2f"]:  # fa is the integer type
        bits, signed = INTS[fa]
        return R.cvt_i2f(bits, signed, R.FORMATS[fb], o, a)
    return get_handlers()[op](R.FORMATS[fa], o, fb, mode, flags, a, b, c)


_handlers: dict | None = None


def get_handlers() -> dict:
    global _handlers
    if _handlers is None:
        _handlers = handlers()
    return _handlers


# ---- operands ----------------------------------------------------------------------------


def code_of(f: R.Fmt, neg: bool, mag: int) -> int:
    return (((1 << (f.ebits + f.mbits)) if neg and f.signed else 0) + mag) << f.pad


def edge_codes(f: R.Fmt) -> list[int]:
    """Zeros, subnormal ends, the least normal, one and its neighbours, the greatest value and
    its neighbour, infinities and NaNs, with both signs."""
    one = f.bias << f.mbits
    mags = {0, 1, 2, 3, (1 << f.mbits) - 1, 1 << f.mbits, (1 << f.mbits) + 1, one, one + 1, one - 1,
            one + (1 << f.mbits), f.max_code(), f.max_code() - 1, (one >> 1) if one > 1 else 0}  # fmt: skip
    top = ((1 << f.ebits) - 1) << f.mbits
    if f.inf:
        mags.add(top)
    if f.nan == "ieee":
        mags |= {top + 1, top + (1 << f.mbits) - 1, top + (1 << max(f.mbits - 1, 0))}
    elif f.nan == "ones":
        mags.add((1 << (f.ebits + f.mbits)) - 1)
    mags = {m for m in mags if 0 <= m < 1 << (f.ebits + f.mbits)}
    out = [
        code_of(f, n, m)
        for m in sorted(mags)
        for n in ((False, True) if f.signed else (False,))
    ]
    return sorted(set(out))


def random_code(rng: random.Random, f: R.Fmt) -> int:
    """A random code; half of them with few mantissa bits set (exact results and ties)."""
    w = f.width - f.pad
    x = rng.getrandbits(w)
    if rng.random() < 0.5 and f.mbits > 3:
        keep = rng.randint(0, 3)
        x &= ~((1 << (f.mbits - keep)) - 1)
        x |= rng.getrandbits(1)  # sometimes the last bit
    return x << f.pad


def random_near(rng: random.Random, f: R.Fmt, a: int) -> int:
    """A code whose value is a tie or near a tie when added to a's value: a's exponent field
    lowered by p or p + 1, or about the same magnitude."""
    p = f.mbits + 1
    fld = (a >> (f.pad + f.mbits)) & ((1 << f.ebits) - 1)
    k = rng.choice([p, p + 1, p - 1, 1, 0])
    nf = max(fld - k, 0)
    mant = rng.choice(
        [0, 1 << max(f.mbits - 1, 0), rng.getrandbits(f.mbits) if f.mbits else 0]
    )
    neg = rng.random() < 0.5
    return code_of(f, neg, (nf << f.mbits) + mant)


def operands(
    rng: random.Random, f: R.Fmt, n: int, arity: int
) -> list[tuple[int, int, int]]:
    edges = edge_codes(f)
    out = []
    if arity == 1:
        out = [(x, 0, 0) for x in edges]
    else:
        k = 8 if arity == 2 else 5
        sample = edges if len(edges) <= k else rng.sample(edges, k)
        out = [
            (x, y, rng.choice(edges) if arity == 3 else 0)
            for x in sample
            for y in sample
        ]
    target = len(out) + n
    while len(out) < target:
        x = random_code(rng, f)
        y = random_near(rng, f, x) if rng.random() < 0.4 else random_code(rng, f)
        z = random_code(rng, f) if rng.random() < 0.6 else random_near(rng, f, x)
        out.append((x, y, z))
    return out


# ---- self-check of the reference ----------------------------------------------------------

PY_FMT = {"f32": ("<f", "<I"), "f16": ("<e", "<H"), "f64": ("<d", "<Q")}


def to_float(f: R.Fmt, x: int) -> float:
    fmt, ifmt = PY_FMT[f.name]
    return struct.unpack(fmt, struct.pack(ifmt, x))[0]


def from_float(f: R.Fmt, x: float) -> int:
    fmt, ifmt = PY_FMT[f.name]
    if math.isnan(x):
        return R.nan_code(f)
    try:
        return struct.unpack(ifmt, struct.pack(fmt, x))[0]
    except OverflowError:
        return R.pack(f, ("inf", x < 0))


def check_floats(rng: random.Random, n: int) -> int:
    """fp_ref against Python floats: f64 exactly, f32 and f16 through a double rounding."""
    bad = 0
    ops = {
        "add": (R.add, lambda x, y: x + y), "sub": (R.sub, lambda x, y: x - y),
        "mul": (R.mul, lambda x, y: x * y), "div": (R.div, lambda x, y: x / y if y else math.nan),
    }  # fmt: skip
    for f in (R.F32, R.F16, R.F64):
        for name, (ref, py) in ops.items():
            for a, b, _ in operands(rng, f, n, 2):
                x, y = to_float(f, a), to_float(f, b)
                if (
                    math.isnan(x)
                    or math.isnan(y)
                    or math.isinf(x)
                    or math.isinf(y)
                    or (name == "div" and y == 0)
                ):
                    continue
                want, got = from_float(f, py(x, y)), ref(f, R.Opts(), a, b)
                if want != got:
                    bad += 1
                    print(
                        f"fp_gen: reference {name}.{f.name}({a:#x}, {b:#x}) = {got:#x}, floats {want:#x}"
                    )
        for a, _, _ in operands(rng, f, n, 1):
            x = to_float(f, a)
            if math.isnan(x) or x < 0 or math.isinf(x):
                continue
            want, got = from_float(f, math.sqrt(x)), R.sqrt(f, R.Opts(), a)
            if want != got:
                bad += 1
                print(
                    f"fp_gen: reference sqrt.{f.name}({a:#x}) = {got:#x}, floats {want:#x}"
                )
    return bad + check_fma(rng, n)


def check_fma(rng: random.Random, n: int) -> int:
    """fp_ref's f64 fma against math.fma (Python 3.13 and newer)."""
    if not hasattr(math, "fma"):
        return 0
    bad = 0
    for a, b, c in operands(rng, R.F64, n, 3):
        x, y, z = (to_float(R.F64, t) for t in (a, b, c))
        if any(math.isnan(t) or math.isinf(t) for t in (x, y, z)):
            continue
        try:
            want = from_float(R.F64, math.fma(x, y, z))
        except OverflowError:
            continue
        got = R.fma(R.F64, R.Opts(), a, b, c)
        if want != got:
            bad += 1
            print(
                f"fp_gen: reference fma.f64({a:#x}, {b:#x}, {c:#x}) = {got:#x}, floats {want:#x}"
            )
    return bad


def check_search(rng: random.Random, n: int) -> int:
    """Rounding of positive and negative rationals, every mode, with and without .satfinite,
    against a search among all values of each format of at most 16 bits: the neighbours of x,
    the tie broken toward the even code, beyond the greatest value the next value of the
    exponent range (as wide as the greatest binade's quantum)."""
    bad = 0
    for f in R.FORMATS:
        if f.width - f.pad > 16:
            continue
        mags = sorted({R.magnitude(f, m) for m in range(f.max_code() + 1)})
        codes = {v: R.mag_code(f, v) for v in mags}
        top = mags[-1]
        ulp_top = R.pow2(R.floor_log2(top) - f.mbits)
        nxt = top + ulp_top  # the first value past the greatest one
        pts = mags + [nxt]
        xs = [Fraction(rng.randint(1, 1 << 12), 1 << rng.randint(0, 12)) * R.pow2(rng.randint(f.qmin - 3, 4))
              for _ in range(n)]  # fmt: skip
        xs += [(u + v) / 2 for u, v in zip(pts, pts[1:])][:: max(1, len(pts) // 32)]
        xs += [
            top + ulp_top / 2,
            top + ulp_top / 3,
            nxt,
            nxt * 4,
            pts[1] / 2,
            pts[1] / 3,
            Fraction(0),
        ]
        for x in xs:
            for neg in (False, True):
                for mode in R.MODES:
                    for satf in (False, True):
                        o = R.Opts(mode=mode, satfinite=satf)
                        got = R.round_value(f, o, ("fin", neg, x))
                        want = search_round(f, mags, codes, nxt, neg, x, o)
                        if got != want:
                            bad += 1
                            print(
                                f"fp_gen: reference round {f.name} {mode} satfinite={satf} {'-' if neg else ''}{x}: {got}, search {want}"
                            )
    return bad


def search_pick(f, codes, lo, hi, x, mode, neg):
    """The neighbour lo or hi of x (lo < x < hi) that mode picks; neg: x is negative."""
    if mode == "rz" or (mode == "rm" and not neg) or (mode == "rp" and neg):
        return lo
    if mode in ("rm", "rp"):
        return hi
    d = (x - lo) - (hi - x)
    if d != 0:
        return hi if d > 0 else lo
    if mode == "rna" or f.mbits == 0:  # precision 1: no even digit; the model goes up
        return hi
    return (
        lo if codes[lo] % 2 == 0 else hi
    )  # the even code; past the greatest: the next one


def search_round(f, mags, codes, nxt, neg, x, o):
    neg_s = neg and f.signed
    if x == 0:
        return R.zero(f, neg_s)
    i = bisect_right(mags, x) - 1  # mags[i] <= x
    if i < 0:  # below the least value of a format without zero
        return R.least(f)
    r = mags[i]
    if r != x:
        hi = mags[i + 1] if i + 1 < len(mags) else nxt
        r = search_pick(f, codes, r, hi, x, o.mode, neg_s)
    if r <= mags[-1]:
        return ("fin", neg_s, r)
    to_max = o.satfinite or {"rz": True, "rm": not neg_s, "rp": neg_s}.get(
        o.mode, False
    )
    return R.max_val(f, neg_s) if to_max else R.beyond(f, neg_s)


def check_roundtrip() -> int:
    bad = 0
    for f in R.FORMATS:
        if (
            f.width > 8
        ):  # fp_vectors.lean checks the 16-bit ones, and Fp.lean proves it for all
            continue
        for x in range(1 << f.width):
            v = R.decode(f, x)
            if v[0] != "nan" and R.pack(f, v) != x:
                bad += 1
                print(
                    f"fp_gen: reference {f.name}: pack(decode({x:#x})) = {R.pack(f, v):#x}"
                )
    return bad


# ---- vectors -----------------------------------------------------------------------------

SMALL = ["e4m3", "e5m2", "e2m1", "e2m3", "e3m2", "ue8m0", "ue4m3", "ue5m3"]
IEEE = ["f32", "f16", "bf16", "f64", "tf32"]


class Records:
    """The records of the vectors: (op, fa, fb, mode, flags, a, b, c)."""

    def __init__(self, rng: random.Random):
        self.rng = rng
        self.out: list[tuple] = []
        self.fi = {f.name: i for i, f in enumerate(R.FORMATS)}

    def add(
        self, op: str, fa: int, fb: int, mode: int, flags: int, n: int, arity: int
    ) -> None:
        """Edge-case and n random operands of format fa (operands() of arity)."""
        for a, b, c in operands(self.rng, R.FORMATS[fa], n, arity):
            self.out.append(
                (
                    OPS[op],
                    fa,
                    fb,
                    mode,
                    flags,
                    a,
                    b if arity > 1 else 0,
                    c if arity > 2 else 0,
                )
            )

    def arithmetic(self, k: int, n: int, exh: bool) -> None:
        """add, sub, mul, div (only rn where the exhaustive tables cover every pair), fma, sqrt, rcp."""
        for op in ("add", "sub", "mul", "div"):
            for mode in (0,) if exh else range(5):
                self.add(op, k, 0, mode, 0, n, 2)
            self.add(op, k, 0, 0, SATFINITE, n // 2, 2)
            self.add(op, k, 0, 2, FTZ, n // 2, 2)
            self.add(op, k, 0, 0, FTZ | SAT, n // 2, 2)
            self.add(op, k, 0, 4, RELU | PZO, n // 2, 2)
        for mode in range(5):
            self.add("fma", k, 0, mode, 0, n, 3)
            self.add("sqrt", k, 0, mode, 0, n, 1)
            self.add("rcp", k, 0, mode, 0, n // 2, 1)
        self.add("fma", k, 0, 0, FTZ | SAT, n // 2, 3)
        self.add("sqrt", k, 0, 3, FTZ, n // 2, 1)

    def selection(self, k: int, n: int) -> None:
        """min, max (two and three operands), abs, neg, setp, copysign, testp."""
        for flags in (0, NANOUT, ABS, ABS | XORSIGN, FTZ, FTZ | NANOUT | ABS | XORSIGN):
            self.add("min", k, 0, 0, flags, n // 2, 2)
            self.add("max", k, 0, 0, flags, n // 2, 2)
        for flags in (0, NANOUT | ABS):
            self.add("min3", k, 0, 0, flags, n // 2, 3)
            self.add("max3", k, 0, 0, flags, n // 2, 3)
        for flags in (0, FTZ):
            self.add("abs", k, 0, 0, flags, 0, 1)
            self.add("neg", k, 0, 0, flags, 0, 1)
            self.add("setpall", k, 0, 0, flags, n, 2)
        self.add("copysign", k, 0, 0, 0, n // 2, 2)
        self.add("testpall", k, 0, 0, 0, n, 1)

    def conversions(self, k: int, n: int, wide: bool) -> None:
        """cvt to integral values, to integers and to every format (for the sources that the
        exhaustive tables cover, only the modifiers they leave out)."""
        for mode in (0, 2, 3, 4):
            self.add("cvtri", k, 0, mode, 0, n // 2, 1)
            self.add("cvtri", k, 0, mode, FTZ, n // 4, 1)
            for t in range(len(INTS)):
                if wide or mode == 0:
                    self.add("f2i", k, t, mode, FTZ if t == 2 else 0, n // 4, 1)
        for d in (self.fi[name] for name in IEEE + SMALL):
            if not wide:
                for flags in (RELU | PZO, SAT):
                    self.add("cvt", k, d, 2, flags, 0, 1)
                continue
            for mode in range(5):
                self.add("cvt", k, d, mode, 0, 12, 1)
            for flags in (
                SATFINITE,
                SATFINITE | RELU,
                RELU | PZO,
                FTZ,
                SAT,
                FTZ | SATFINITE,
            ):
                self.add("cvt", k, d, self.rng.choice([0, 2, 4]), flags, 4, 1)

    def from_ints(self) -> None:
        """cvt from every integer type to every format: edge values and random ones."""
        for t, (bits, _signed) in enumerate(INTS):
            ints = [
                0,
                1,
                2,
                3,
                (1 << bits) - 1,
                1 << (bits - 1),
                (1 << (bits - 1)) - 1,
                (1 << (bits - 1)) + 1,
            ]
            for d in (self.fi[name] for name in IEEE + SMALL):
                for mode in range(5):
                    xs = ints + [
                        self.rng.getrandbits(bits) >> self.rng.randint(0, bits - 1)
                        for _ in range(6)
                    ]
                    self.out += [(OPS["i2f"], t, d, mode, 0, x, 0, 0) for x in xs]
                self.out.append((OPS["i2f"], t, d, 0, SATFINITE, (1 << bits) - 1, 0, 0))


def records(rng: random.Random) -> list[tuple]:
    """(op, fa, fb, mode, flags, a, b, c) of every record."""
    rs = Records(rng)
    for name in IEEE + SMALL:
        k, n = rs.fi[name], (24 if name in IEEE else 10)
        rs.arithmetic(k, n, name in ("e4m3", "e5m2", "e2m1"))
        rs.selection(k, n)
        rs.conversions(k, n, name in ("f32", "f64", "tf32"))
    rs.from_ints()
    return rs.out


def probe_record(p: R.Probe) -> tuple:
    """The record of a probe of fp_ref.probes()."""
    fi = {f.name: i for i, f in enumerate(R.FORMATS)}
    a, b, c = (p.operands + (0, 0, 0))[:3]
    fb = fi[p.dst] if p.dst else 0
    return (
        OPS[p.op],
        fi[p.fmt],
        fb,
        R.MODES.index(p.opts.mode),
        flags_of(p.opts),
        a,
        b,
        c,
    )


def check_probes() -> int:
    """fp_ref gives each probe its model result (the choices of lean/KV/Fp.lean's module doc),
    which no other reading listed with it gives."""
    bad = 0
    for p in R.probes():
        got = evaluate(*probe_record(p))
        if got != p.model or any(code == p.model for _, code in p.others):
            bad += 1
            print(
                f"fp_gen: probe {p.name} ({p.ptx}): reference {got:#x}, model {p.model:#x}"
            )
    return bad


def write_vectors(path: Path, seed: int = 20261218) -> int:
    rng = random.Random(seed)
    buf = bytearray()
    recs = records(rng) + [probe_record(p) for p in R.probes()]
    for op, fa, fb, mode, flags, a, b, c in recs:
        buf += REC.pack(
            op,
            fa,
            fb,
            mode,
            flags,
            0,
            a,
            b,
            c,
            evaluate(op, fa, fb, mode, flags, a, b, c),
        )
    path.write_bytes(bytes(buf))
    return len(recs)


# ---- exhaustive tables -------------------------------------------------------------------


def binary_blocks(k: int) -> list[tuple[int, int, int, int, int, int]]:
    """Every pair of codes of format k through add, sub, mul, div (every mode, and .satfinite),
    min and max, and the comparisons of setp."""
    out = []
    for op in ("add", "sub", "mul", "div"):
        out += [(OPS[op], k, 0, mode, 0, 2) for mode in range(5)]
        out.append((OPS[op], k, 0, 0, SATFINITE, 2))
    for flags in (0, NANOUT, ABS | XORSIGN):
        out += [(OPS["min"], k, 0, 0, flags, 2), (OPS["max"], k, 0, 0, flags, 2)]
    out.append((OPS["setpall"], k, 0, 0, 0, 2))
    return out


def small_blocks(k: int) -> list[tuple[int, int, int, int, int, int]]:
    """Every code of format k through every unary operation and every cvt."""
    out = [(OPS[op], k, 0, 0, 0, 1) for op in ("abs", "neg", "testpall")]
    for mode in range(5):
        out += [(OPS["sqrt"], k, 0, mode, 0, 1), (OPS["rcp"], k, 0, mode, 0, 1)]
    for mode in (0, 2, 3, 4):
        out += [(OPS["cvtri"], k, 0, mode, 0, 1), (OPS["f2i"], k, 2, mode, 0, 1)]
    for d in range(len(R.FORMATS)):
        out += [(OPS["cvt"], k, d, mode, 0, 1) for mode in range(5)]
        out += [
            (OPS["cvt"], k, d, 0, flags, 1) for flags in (SATFINITE, SATFINITE | RELU)
        ]
    return out


def wide_blocks(k: int) -> list[tuple[int, int, int, int, int, int]]:
    """Every code of the 16-bit format k through a selection of operations and cvts."""
    fi = {f.name: i for i, f in enumerate(R.FORMATS)}
    out = [(OPS[op], k, 0, 0, 0, 1) for op in ("abs", "neg", "testpall")]
    for mode in (0, 2):
        out += [
            (OPS["sqrt"], k, 0, mode, 0, 1),
            (OPS["cvtri"], k, 0, mode, 0, 1),
            (OPS["f2i"], k, 2, mode, 0, 1),
        ]
    out += [(OPS["cvt"], k, d, 0, 0, 1) for d in range(len(R.FORMATS))]
    out += [(OPS["cvt"], k, fi[d], 2, 0, 1) for d in SMALL + ["f16", "bf16"]]
    out += [(OPS["cvt"], k, fi[d], 4, 0, 1) for d in ("ue8m0", "e4m3", "f16", "bf16")]
    out += [(OPS["cvt"], k, fi[d], 0, SATFINITE, 1) for d in SMALL]
    out += [
        (OPS["cvt"], k, fi[d], 0, SATFINITE | RELU, 1)
        for d in ("e4m3", "e5m2", "e2m1", "f16", "bf16")
    ]
    return out


def table_blocks() -> list[tuple[int, int, int, int, int, int]]:
    """(op, fa, fb, mode, flags, kind) of every exhaustive table; kind 1: every code of fa,
    kind 2: every pair of codes of fa (a major)."""
    fi = {f.name: i for i, f in enumerate(R.FORMATS)}
    out = []
    for name in ("e4m3", "e5m2", "e2m1"):
        out += binary_blocks(fi[name])
    for name in SMALL:
        out += small_blocks(fi[name])
    for name in ("f16", "bf16"):
        out += wide_blocks(fi[name])
    return out


def result_width(op: int, fb: int) -> int:
    """Bytes of a table entry."""
    if op in (OPS["setpall"], OPS["testpall"]):
        return 2
    if op == OPS["f2i"]:
        return INTS[fb][0] // 8
    if op == OPS["cvt"]:
        return (R.FORMATS[fb].width + 7) // 8
    return 2


def table(block) -> bytes:
    op, fa, fb, mode, flags, kind = block
    f = R.FORMATS[fa]
    n = 1 << (f.width - f.pad)
    rw = result_width(op, fb)
    out = bytearray()
    if kind == 1:
        for x in range(n):
            out += evaluate(op, fa, fb, mode, flags, x << f.pad, 0, 0).to_bytes(
                rw, "little"
            )
    else:
        for x in range(n):
            for y in range(n):
                out += evaluate(
                    op, fa, fb, mode, flags, x << f.pad, y << f.pad, 0
                ).to_bytes(rw, "little")
    return bytes(out)


def fnv1a(data: bytes) -> int:
    h = 0xCBF29CE484222325
    for byte in data:
        h = ((h ^ byte) * 0x100000001B3) & 0xFFFFFFFFFFFFFFFF
    return h


def table_job(block) -> tuple[tuple, bytes]:
    return block, table(block)


def all_tables() -> list[tuple[tuple, bytes]]:
    from multiprocessing import Pool  # only for the slow offline modes

    with Pool() as pool:
        return pool.map(table_job, table_blocks(), chunksize=1)


def main(argv: list[str]) -> int:
    if argv[:1] == ["--digests"]:
        lines = [
            "# op fa fb mode flags kind entries FNV-1a-64 (fp_gen.py --digests; see its doc)"
        ]
        for (op, fa, fb, mode, flags, kind), data in all_tables():
            lines.append(
                f"{op} {fa} {fb} {mode} {flags} {kind} {len(data) // result_width(op, fb)} {fnv1a(data):016x}"
            )
        (HERE / "tables.txt").write_text("\n".join(lines) + "\n")
        return 0
    if argv[:1] == ["--tables"]:
        out = Path(argv[1])
        out.mkdir(parents=True, exist_ok=True)
        buf = bytearray()
        for (op, fa, fb, mode, flags, kind), data in all_tables():
            buf += (
                struct.pack(
                    "<BBBBHBBI",
                    op,
                    fa,
                    fb,
                    mode,
                    flags,
                    kind,
                    result_width(op, fb),
                    len(data),
                )
                + data
            )
        (out / "tables.bin").write_bytes(bytes(buf))
        return 0
    out = Path(argv[0])
    out.mkdir(parents=True, exist_ok=True)
    rng = random.Random(7)
    bad = (
        check_floats(rng, 300)
        + check_search(rng, 24)
        + check_roundtrip()
        + check_probes()
    )
    if bad:
        print(f"fp_gen: FAIL: {bad} self-check(s) of fp_ref.py failed")
        return 1
    n = write_vectors(out / "vectors.bin")
    print(f"fp_gen: reference self-checks OK; {n} vectors in {out / 'vectors.bin'}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
