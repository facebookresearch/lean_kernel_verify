# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Reference semantics of lean/KV/Fp.lean with exact rationals (fractions.Fraction).

The same formats, rounding and PTX operations as the Lean model, written independently with
`Fraction` values and comparisons, for its tests (fp_gen.py) and for GPU probes: every function
takes and returns codes (non-negative ints), like the Lean functions of the same name.

    import fp_ref
    fp_ref.add(fp_ref.F32, fp_ref.Opts(mode="rz", ftz=True), 0x3F800000, 0x00000001)

Values are ("nan",), ("inf", neg) or ("fin", neg, q) with q a non-negative Fraction (a signed
zero for q == 0). Rounding (`round_real`) only compares the exact value with points of the
format's grid, so square roots round without being represented. The choices the PTX ISA leaves
open are those of lean/KV/Fp.lean (its module doc).

For GPU probes, `probes()` lists, for each of those choices that hardware can settle, a PTX
instruction (one lane of a packed one), operands, the result of this model and the results of the
other readings: run the instruction on the operands and compare.
"""

import math
from dataclasses import dataclass, field, replace
from fractions import Fraction

MODES = ("rn", "rna", "rz", "rm", "rp")


@dataclass(frozen=True)
class Fmt:
    name: str
    ebits: int
    mbits: int
    bias: int
    signed: bool = True
    inf: bool = True
    nan: str = "ieee"  # "ieee", "ones" (exponent and mantissa all ones) or "none"
    sub: bool = True  # subnormals and zeros; False: no zero, field 0 is a normal binade
    pad: int = 0  # don't-care low bits

    @property
    def width(self) -> int:
        return int(self.signed) + self.ebits + self.mbits + self.pad

    @property
    def emin(self) -> int:
        return (1 if self.sub else 0) - self.bias

    @property
    def qmin(self) -> int:
        return self.emin - self.mbits

    def max_code(self) -> int:
        """Magnitude code (no sign, no padding) of the greatest finite value."""
        ones = (1 << (self.ebits + self.mbits)) - 1
        if self.inf or self.nan == "ieee":
            return ones - (1 << self.mbits)
        return ones - 1 if self.nan == "ones" else ones

    def max_finite(self) -> Fraction:
        return magnitude(self, self.max_code())


F32 = Fmt("f32", 8, 23, 127)
F16 = Fmt("f16", 5, 10, 15)
BF16 = Fmt("bf16", 8, 7, 127)
TF32 = Fmt("tf32", 8, 10, 127, pad=13)
F64 = Fmt("f64", 11, 52, 1023)
E4M3 = Fmt("e4m3", 4, 3, 7, inf=False, nan="ones")
E5M2 = Fmt("e5m2", 5, 2, 15)
E2M1 = Fmt("e2m1", 2, 1, 1, inf=False, nan="none")
E2M3 = Fmt("e2m3", 2, 3, 1, inf=False, nan="none")
E3M2 = Fmt("e3m2", 3, 2, 3, inf=False, nan="none")
UE8M0 = Fmt("ue8m0", 8, 0, 127, signed=False, inf=False, nan="ones", sub=False)
UE4M3 = Fmt("ue4m3", 4, 3, 7, signed=False, inf=False, nan="ones")
UE5M3 = Fmt("ue5m3", 5, 3, 15, signed=False, inf=False, nan="ones")

FORMATS = [F32, F16, BF16, TF32, F64, E4M3, E5M2, E2M1, E2M3, E3M2, UE8M0, UE4M3, UE5M3]
BY_NAME = {f.name: f for f in FORMATS}


@dataclass(frozen=True)
class Opts:
    mode: str = "rn"
    ftz: bool = False
    sat: bool = False
    satfinite: bool = False
    relu: bool = False
    pzo: bool = False


NAN = ("nan",)
ZERO = ("fin", False, Fraction(0))


def pow2(e: int) -> Fraction:
    return Fraction(1 << e) if e >= 0 else Fraction(1, 1 << -e)


def magnitude(f: Fmt, mag: int) -> Fraction:
    """The magnitude of the finite magnitude code `mag` (exponent and mantissa fields)."""
    fld, mant = mag >> f.mbits, mag & ((1 << f.mbits) - 1)
    if f.sub and fld == 0:
        return mant * pow2(f.emin - f.mbits)
    return (mant + (1 << f.mbits)) * pow2(fld - f.bias - f.mbits)


def decode(f: Fmt, code: int):
    y = code >> f.pad
    mant = y & ((1 << f.mbits) - 1)
    fld = (y >> f.mbits) & ((1 << f.ebits) - 1)
    neg = f.signed and (y >> (f.mbits + f.ebits)) & 1 == 1
    top = fld == (1 << f.ebits) - 1
    if top and (
        (f.nan == "ieee" and mant != 0)
        or (f.nan == "ones" and mant == (1 << f.mbits) - 1)
    ):
        return NAN
    if top and f.inf and mant == 0:
        return ("inf", neg)
    return ("fin", neg, magnitude(f, y & ((1 << (f.ebits + f.mbits)) - 1)))


def floor_log2(q: Fraction) -> int:
    """floor(log2 q) for q > 0."""
    e = q.numerator.bit_length() - q.denominator.bit_length()
    return e if q >= pow2(e) else e - 1


def mag_code(f: Fmt, q: Fraction) -> int:
    """The magnitude code of the representable magnitude q."""
    if q == 0:
        assert f.sub
        return 0
    e = floor_log2(q)
    if f.sub and e < f.emin:
        m = q / pow2(f.qmin)
        assert m.denominator == 1 and m < (1 << f.mbits), (f, q)
        return int(m)
    m = q / pow2(e - f.mbits)
    fld = e + f.bias
    assert (
        m.denominator == 1
        and fld >= int(f.sub)
        and (fld << f.mbits) + int(m) - (1 << f.mbits) <= f.max_code()
    ), (f, q)
    return (fld << f.mbits) + int(m) - (1 << f.mbits)


def nan_code(f: Fmt) -> int:
    if f.nan == "none":
        return f.max_code() << f.pad
    return ((1 << (f.ebits + f.mbits)) - 1) << f.pad


def pack(f: Fmt, v) -> int:
    """The code of the value v of f (NaN: the canonical NaN)."""
    if v[0] == "nan":
        return nan_code(f)
    sign = (1 << (f.ebits + f.mbits)) if (v[1] and f.signed) else 0
    if v[0] == "inf":
        if f.inf:
            return (sign + (((1 << f.ebits) - 1) << f.mbits)) << f.pad
        return (sign + f.max_code()) << f.pad if f.nan == "none" else nan_code(f)
    return (sign + mag_code(f, v[2])) << f.pad


# ---- rounding ----------------------------------------------------------------------------


class Exact:
    """A positive real known through comparisons: `cmp(t)` is -1, 0 or 1 as the real is below,
    at or above the Fraction t, `floor_log2()`, and `floor_div(u)` = floor(real / u)."""

    def __init__(self, q: Fraction):
        self.q = q

    def cmp(self, t: Fraction) -> int:
        return (self.q > t) - (self.q < t)

    def floor_log2(self) -> int:
        return floor_log2(self.q)

    def floor_div(self, u: Fraction) -> int:
        return math.floor(self.q / u)


class Sqrt(Exact):
    """The square root of the positive Fraction q."""

    def cmp(self, t: Fraction) -> int:
        return (self.q > t * t) - (self.q < t * t)

    def floor_log2(self) -> int:
        return floor_log2(self.q) // 2

    def floor_div(self, u: Fraction) -> int:
        return math.isqrt(math.floor(self.q / (u * u)))


def grid_round(x: Exact, q: int, mode: str, neg: bool) -> Fraction:
    """x rounded to a multiple of 2^q (magnitude; neg: the value is negative)."""
    u = pow2(q)
    n = x.floor_div(u)
    lo = n * u
    if x.cmp(lo) == 0:
        return lo
    c = x.cmp(lo + u / 2)
    if mode == "rz" or (mode == "rm" and not neg) or (mode == "rp" and neg):
        up = False
    elif mode in ("rm", "rp"):
        up = True
    elif mode == "rna":
        up = c >= 0
    else:
        up = c > 0 or (c == 0 and n % 2 == 1)
    return lo + u if up else lo


def max_val(f: Fmt, neg: bool):
    return ("fin", neg and f.signed, f.max_finite())


def least(f: Fmt):
    return ("fin", False, pow2(f.emin))


def zero(f: Fmt, neg: bool):
    return ("fin", neg and f.signed, Fraction(0)) if f.sub else least(f)


def beyond(f: Fmt, neg: bool):
    if f.inf:
        return ("inf", neg)
    return max_val(f, neg) if f.nan == "none" else NAN


def post(f: Fmt, o: Opts, v):
    """.pzo on a rounded result."""
    if o.pzo and v[0] == "fin" and v[1] and v[2] == 0:
        return ("fin", False, Fraction(0))
    return v


def clamp_in(o: Opts, v):
    """.relu and .sat on the exact value, before rounding: negative values (and for .sat NaN) to
    +0, for .sat values above 1 to 1."""
    if o.relu and v[0] != "nan" and v[1]:
        v = ZERO
    if o.sat:
        if v[0] == "nan" or v[1]:
            return ZERO
        if v[0] == "inf" or v[2] > 1:
            return ("fin", False, Fraction(1))
    return v


def round_real(f: Fmt, o: Opts, neg: bool, x: Exact | None):
    """(-1)^neg * x rounded to f under o; x None is zero."""
    neg = neg and f.signed
    if x is None:
        return post(f, o, zero(f, neg))
    e = x.floor_log2()
    if o.ftz and f.sub and e < f.emin:
        # tiny after rounding to the precision with an unbounded exponent range
        if grid_round(x, e - f.mbits, o.mode, neg) < pow2(f.emin):
            return post(f, o, zero(f, neg))
    r = grid_round(x, max(e - f.mbits, f.qmin), o.mode, neg)
    if not f.sub and r < pow2(f.emin):
        return post(f, o, least(f))
    if r > f.max_finite():
        to_max = o.satfinite or {"rz": True, "rm": not neg, "rp": neg}.get(
            o.mode, False
        )
        return post(f, o, max_val(f, neg) if to_max else beyond(f, neg))
    return post(f, o, ("fin", neg, r))


def round_value(f: Fmt, o: Opts, v):
    v = clamp_in(o, v)
    if v[0] == "nan":
        return post(f, o, max_val(f, False) if f.nan == "none" else NAN)
    if v[0] == "inf":
        neg = v[1] and f.signed
        return post(f, o, max_val(f, neg) if o.satfinite else beyond(f, neg))
    return round_real(f, o, v[1], Exact(v[2]) if v[2] else None)


def encode(f: Fmt, v, o: Opts | None = None) -> int:
    return pack(f, round_value(f, o or Opts(), v))


# ---- operations --------------------------------------------------------------------------


def flush(f: Fmt, v):
    if v[0] == "fin" and f.sub and 0 < v[2] < pow2(f.emin):
        return ("fin", v[1], Fraction(0))
    return v


def inp(f: Fmt, ftz: bool, code: int):
    v = decode(f, code)
    return flush(f, v) if ftz else v


def signed_q(v) -> Fraction:
    return -v[2] if v[1] else v[2]


def from_signed(q: Fraction, zero_neg: bool):
    return ("fin", q < 0 or (q == 0 and zero_neg), abs(q))


def add_v(f: Fmt, o: Opts, a, b):
    if a[0] == "nan" or b[0] == "nan":
        return round_value(f, o, NAN)
    if a[0] == "inf" and b[0] == "inf":
        return round_value(f, o, a if a[1] == b[1] else NAN)
    if a[0] == "inf" or b[0] == "inf":
        return round_value(f, o, a if a[0] == "inf" else b)
    s = signed_q(a) + signed_q(b)
    zero_neg = a[1] if a[1] == b[1] else o.mode == "rm"
    return round_value(f, o, from_signed(s, zero_neg))


def neg_v(v):
    return v if v[0] == "nan" else (v[0], not v[1]) + v[2:]


def mul_exact(a, b):
    if a[0] == "nan" or b[0] == "nan":
        return NAN
    neg = a[1] != b[1]
    if a[0] == "inf" or b[0] == "inf":
        other = b if a[0] == "inf" else a
        if other[0] == "fin" and other[2] == 0:
            return NAN
        return ("inf", neg)
    return ("fin", neg, a[2] * b[2])


def mul_v(f, o, a, b):
    return round_value(f, o, mul_exact(a, b))


def fma_v(f, o, a, b, c):
    p = mul_exact(a, b)
    if p[0] == "nan" or c[0] == "nan":
        return round_value(f, o, NAN)
    return add_v(f, o, p, c)


def div_v(f, o, a, b):
    if a[0] == "nan" or b[0] == "nan" or (a[0] == "inf" and b[0] == "inf"):
        return round_value(f, o, NAN)
    neg = a[1] != b[1]
    if a[0] == "inf":
        return round_value(f, o, ("inf", neg))
    if b[0] == "inf":
        return round_value(f, o, ("fin", neg, Fraction(0)))
    if b[2] == 0:
        return round_value(f, o, NAN if a[2] == 0 else ("inf", neg))
    return round_value(f, o, ("fin", neg, a[2] / b[2]))


def sqrt_v(f, o, a):
    if a[0] == "nan" or a == ("inf", True):
        return round_value(f, o, NAN)
    if a[0] == "inf":
        return round_value(f, o, a)
    if a[2] == 0:
        return round_value(f, o, a)
    if a[1]:
        return round_value(f, o, NAN)
    if o.sat and a[2] > 1:  # clamp_in of a root above 1
        return round_value(f, o, ("fin", False, Fraction(1)))
    return round_real(f, o, False, Sqrt(a[2]))


def sign_bit(f: Fmt, code: int) -> bool:
    return f.signed and (code >> (f.pad + f.mbits + f.ebits)) & 1 == 1


def add(f, o, a, b):
    return pack(f, add_v(f, o, inp(f, o.ftz, a), inp(f, o.ftz, b)))


def sub(f, o, a, b):
    return pack(f, add_v(f, o, inp(f, o.ftz, a), neg_v(inp(f, o.ftz, b))))


def mul(f, o, a, b):
    return pack(f, mul_v(f, o, inp(f, o.ftz, a), inp(f, o.ftz, b)))


def fma(f, o, a, b, c):
    return pack(f, fma_v(f, o, inp(f, o.ftz, a), inp(f, o.ftz, b), inp(f, o.ftz, c)))


def div(f, o, a, b):
    return pack(f, div_v(f, o, inp(f, o.ftz, a), inp(f, o.ftz, b)))


def rcp(f, o, a):
    return pack(f, div_v(f, o, ("fin", False, Fraction(1)), inp(f, o.ftz, a)))


def sqrt(f, o, a):
    return pack(f, sqrt_v(f, o, inp(f, o.ftz, a)))


def abs_(f, ftz, a):
    v = inp(f, ftz, a)
    return pack(f, v if v[0] == "nan" else (v[0], False) + v[2:])


def neg(f, ftz, a):
    return pack(f, neg_v(inp(f, ftz, a)))


def copysign(f, a, b):
    s = 1 << (f.pad + f.mbits + f.ebits)
    return (b & ~s) | (a & s) if f.signed else b


def key_mm(v):
    """Total order key of min/max on numbers: -0 < +0."""
    if v[0] == "inf":
        return (-1 if v[1] else 1, Fraction(0), 0)
    q = signed_q(v)
    return (0, q, (0 if v[1] else 1) if q == 0 else 0)


def minmax(f, is_max, a, b, ftz=False, nan_out=False, abs_mod=False, xorsign=False):
    x, y = inp(f, ftz, a), inp(f, ftz, b)
    xs = sign_bit(f, a) != sign_bit(f, b)
    if abs_mod:
        x = x if x[0] == "nan" else (x[0], False) + x[2:]
        y = y if y[0] == "nan" else (y[0], False) + y[2:]
    if x[0] == "nan" and y[0] == "nan":
        r = NAN
    elif x[0] == "nan" or y[0] == "nan":
        r = NAN if nan_out else (y if x[0] == "nan" else x)
    else:
        kx, ky = key_mm(x), key_mm(y)
        r = (x if kx > ky else y) if is_max else (x if kx < ky else y)
    if xorsign and r[0] != "nan":
        r = (r[0], xs) + r[2:]
    return pack(f, flush(f, r) if ftz else r)


def minmax3(f, is_max, a, b, c, ftz=False, nan_out=False, abs_mod=False):
    def two(x, y):
        if abs_mod:
            x = x if x[0] == "nan" else (x[0], False) + x[2:]
            y = y if y[0] == "nan" else (y[0], False) + y[2:]
        if x[0] == "nan" and y[0] == "nan":
            return NAN
        if x[0] == "nan" or y[0] == "nan":
            return NAN if nan_out else (y if x[0] == "nan" else x)
        kx, ky = key_mm(x), key_mm(y)
        return (x if kx > ky else y) if is_max else (x if kx < ky else y)

    return pack(f, two(two(inp(f, ftz, a), inp(f, ftz, b)), inp(f, ftz, c)))


CMPS = (
    "eq",
    "ne",
    "lt",
    "le",
    "gt",
    "ge",
    "equ",
    "neu",
    "ltu",
    "leu",
    "gtu",
    "geu",
    "num",
    "nan",
)


def num_key(v) -> Fraction | float:
    if v[0] == "inf":
        return -math.inf if v[1] else math.inf
    return signed_q(v)


def setp(f, cmp, ftz, a, b) -> bool:
    x, y = inp(f, ftz, a), inp(f, ftz, b)
    if x[0] == "nan" or y[0] == "nan":
        return cmp in ("equ", "neu", "ltu", "leu", "gtu", "geu", "nan")
    p, q = num_key(x), num_key(y)
    base = cmp[:2] if cmp not in ("num", "nan") else cmp
    return {
        "eq": p == q, "ne": p != q, "lt": p < q, "le": p <= q, "gt": p > q, "ge": p >= q,
        "num": True, "nan": False,
    }[base]  # fmt: skip


TESTPS = ("finite", "infinite", "number", "notanumber", "normal", "subnormal")


def testp(f, t, a) -> bool:
    v = decode(f, a)
    sub = v[0] == "fin" and 0 < v[2] < pow2(f.emin)
    return {
        "finite": v[0] == "fin", "infinite": v[0] == "inf", "number": v[0] != "nan",
        "notanumber": v[0] == "nan", "normal": v[0] == "fin" and not sub, "subnormal": sub,
    }[t]  # fmt: skip


def cvt(src, dst, o, a):
    v = inp(src, o.ftz and src == F32, a)
    return pack(dst, round_value(dst, replace(o, ftz=o.ftz and dst == F32), v))


def cvt_round_int(f, mode, ftz, a):
    v = inp(f, ftz and f == F32, a)
    if v[0] != "fin":
        return pack(f, v)
    if v[2] == 0:
        return pack(f, v)
    r = grid_round(Exact(v[2]), 0, mode, v[1])
    return pack(f, round_value(f, Opts(mode=mode), ("fin", v[1], r)))


def cvt_f2i(src, bits, signed, mode, ftz, a):
    hi = (1 << (bits - 1)) - 1 if signed else (1 << bits) - 1
    lo = -(1 << (bits - 1)) if signed else 0
    v = inp(src, ftz and src == F32, a)
    if v[0] == "nan":
        z = (1 << (bits - 1)) if (src == F64 or bits == 64) else 0
    elif v[0] == "inf":
        z = lo if v[1] else hi
    elif v[2] == 0:
        z = 0
    else:
        n = int(grid_round(Exact(v[2]), 0, mode, v[1]))
        z = max(lo, min(hi, -n if v[1] else n))
    return z % (1 << bits)


def cvt_i2f(bits, signed, dst, o, a):
    a %= 1 << bits
    z = a - (1 << bits) if signed and a >= 1 << (bits - 1) else a
    v = ("fin", z < 0, Fraction(abs(z)))
    return pack(dst, round_value(dst, replace(o, ftz=o.ftz and dst == F32), v))


# ---- GPU probes ----------------------------------------------------------------------------


@dataclass(frozen=True)
class Probe:
    """A PTX instruction whose result on `operands` the ISA leaves open: `model` is the result of
    this reference and of lean/KV/Fp.lean, `others` the results of other readings. `op`, `fmt`,
    `dst` and `opts` name the computation in this module (fp_gen.py's operation names)."""

    name: str
    ptx: str
    op: str
    fmt: str
    operands: tuple[int, ...]
    model: int
    others: tuple[tuple[str, int], ...]
    dst: str = ""
    opts: Opts = field(default_factory=Opts)


def probes() -> list[Probe]:
    """The probes of the model's open choices (lean/KV/Fp.lean, module doc)."""
    ftz, any_nan = Opts(ftz=True), "the IEEE 754 default quiet NaN"
    return [
        # .ftz: tininess after rounding to the precision with an unbounded exponent range.
        # 2^-126 - 2^-150 + 2^-160 rounds to 2^-126 in f32 but to 2^-126 - 2^-150 at 24 bits.
        Probe("ftz-after-rounding", "cvt.rn.ftz.f32.f64", "cvt", "f64", (0x380FFFFFE0080000,), 0,
              (("flush only results subnormal after rounding to f32", 0x00800000),), "f32", ftz),
        # 2^-126 - 2^-151 (a tie at 24 bits) rounds to 2^-126 at 24 bits and in f32
        Probe("ftz-tie-f32", "mul.rn.ftz.f32", "mul", "f32", (0x1E918E00, 0x21612000), 0x00800000,
              (("tininess before rounding", 0),), opts=ftz),
        # 63 * 2^-13 x 65 * 2^-13 = 2^-14 - 2^-26, the same tie in f16
        Probe("ftz-tie-f16", "mul.rn.ftz.f16", "mul", "f16", (0x1FE0, 0x2010), 0x0400,
              (("tininess before rounding", 0),), opts=ftz),
        # in rp and rm the band lies where the rounding goes away from zero: the first value rounds
        # up to 2^-126 at 24 bits (not tiny) ...
        Probe("ftz-after-rounding-rp", "cvt.rp.ftz.f32.f64", "cvt", "f64", (0x380FFFFFE0080000,),
              0x00800000, (("tininess as in rn", 0), ("tininess before rounding", 0)), "f32",
              Opts(mode="rp", ftz=True)),
        Probe("ftz-after-rounding-rm", "cvt.rm.ftz.f32.f64", "cvt", "f64", (0xB80FFFFFE0080000,),
              0x80800000, (("tininess as in rn", 0x80000000), ("tininess before rounding", 0x80000000)),
              "f32", Opts(mode="rm", ftz=True)),
        # ... and 0x1FFFF000 x 0x20000800 = 2^-126 - 2^-150, a value at 24 bits below 2^-126 (tiny),
        # which rp rounds to 2^-126 in f32
        Probe("ftz-literal-rp", "mul.rp.ftz.f32", "mul", "f32", (0x1FFFF000, 0x20000800), 0,
              (("flush only results subnormal after rounding to f32", 0x00800000),),
              opts=Opts(mode="rp", ftz=True)),
        Probe("ftz-literal-rm", "mul.rm.ftz.f32", "mul", "f32", (0x9FFFF000, 0x20000800), 0x80000000,
              (("flush only results subnormal after rounding to f32", 0x80800000),),
              opts=Opts(mode="rm", ftz=True)),
        # canonical NaN results
        Probe("nan-f32", "add.rn.f32", "add", "f32", (0x7F800000, 0xFF800000), 0x7FFFFFFF,
              ((any_nan, 0x7FC00000),)),
        Probe("nan-f16", "add.rn.f16", "add", "f16", (0x7C00, 0xFC00), 0x7FFF, ((any_nan, 0x7E00),)),
        Probe("nan-bf16", "add.rn.bf16", "add", "bf16", (0x7F80, 0xFF80), 0x7FFF, ((any_nan, 0x7FC0),)),
        Probe("nan-f64", "add.rn.f64", "add", "f64", (0x7FF0000000000000, 0xFFF0000000000000),
              0x7FFFFFFFFFFFFFFF, ((any_nan, 0x7FF8000000000000),)),
        Probe("abs-nan", "abs.f32", "abs", "f32", (0xFFC00001,), 0x7FFFFFFF,
              (("sign bit cleared, payload kept", 0x7FC00001),)),
        Probe("neg-nan", "neg.f32", "neg", "f32", (0x7FC00001,), 0x7FFFFFFF,
              (("sign bit flipped, payload kept", 0xFFC00001),)),
        Probe("nan-e4m3", "cvt.rn.satfinite.e4m3x2.f32", "cvt", "f32", (0x7FC00000,), 0x7F,
              (("negative NaN", 0xFF),), "e4m3", Opts(satfinite=True)),
        Probe("nan-e5m2", "cvt.rn.satfinite.e5m2x2.f32", "cvt", "f32", (0x7FC00000,), 0x7F,
              (("quiet NaN 0x7E", 0x7E),), "e5m2", Opts(satfinite=True)),
        # .relu and .sat on a negative zero
        Probe("relu-negative-zero", "cvt.rn.relu.f16.f32", "cvt", "f32", (0x80000000,), 0x0000,
              (("-0 kept", 0x8000),), "f16", Opts(relu=True)),
        Probe("sat-negative-zero", "add.rn.sat.f32", "add", "f32", (0x80000000, 0x80000000), 0,
              (("-0 kept", 0x80000000),), opts=Opts(sat=True)),
        # ue8m0: negative inputs, .relu, results below 2^-127
        Probe("ue8m0-negative", "cvt.rp.satfinite.ue8m0x2.f32", "cvt", "f32", (0xBFC00000,), 0x80,
              (("negative to the least value", 0x00), ("NaN", 0xFF)), "ue8m0",
              Opts(mode="rp", satfinite=True)),
        Probe("ue8m0-relu-negative", "cvt.rz.satfinite.relu.ue8m0x2.bf16x2", "cvt", "bf16", (0xBF80,),
              0x00, (("relu ignored, the magnitude", 0x7F),), "ue8m0",
              Opts(mode="rz", satfinite=True, relu=True)),
        Probe("ue8m0-tiny", "cvt.rp.satfinite.ue8m0x2.f32", "cvt", "f32", (0x00000001,), 0x00,
              (("exponent field rounded up", 0x01),), "ue8m0", Opts(mode="rp", satfinite=True)),
        Probe("ue8m0-zero", "cvt.rz.satfinite.ue8m0x2.f32", "cvt", "f32", (0x00000000,), 0x00,
              (("NaN", 0xFF),), "ue8m0", Opts(mode="rz", satfinite=True)),
        # tf32: the 13 low bits written as zeros
        Probe("tf32-low-bits", "cvt.rna.satfinite.tf32.f32", "cvt", "f32", (0x3F801FFF,), 0x3F802000,
              (("half an ulp added, low bits kept", 0x3F802FFF),), "tf32",
              Opts(mode="rna", satfinite=True)),
        # f16 overflow in rn: infinity (the ISA's scalar conversion notes speak of about 131,000)
        Probe("f16-overflow", "cvt.rn.f16.f32", "cvt", "f32", (0x47800000,), 0x7C00,
              (("the largest value", 0x7BFF),), "f16"),
    ]  # fmt: skip
