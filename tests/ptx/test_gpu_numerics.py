# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""GPU truth for the hardware numeric contracts of PTX's approximate instructions
(references/numerics_contracts.md; the table frontend/ptx/numeric_contracts.json), for
each compiler that builds a family's cubins.

    LKV_PTXAS=/path/a/ptxas:/path/b/ptxas python3 -I tests/ptx/test_gpu_numerics.py

Needs libcuda.so.1 of a real driver, a visible sm_100+ GPU and a compiler; skips
otherwise. Compilers: each ptxas in LKV_PTXAS (os.pathsep-separated; one that cannot
target the GPU is skipped) and, with LKV_NUMERICS_CUTE=1, the CuTe DSL of this process
(its own pass pipeline and embedded PTX compiler, as tests/ptx/test_gpu_tma_issue.py).
A compiler's version is the one its cubin's .note.nv.tkinfo records.

Every input runs on the GPU: the 2^32 of each f32 instruction in a sweep kernel built
from the table's rules, which compares each result with a double-precision reference of
the exact value computed in the same thread (test_references checks the references
against Python's decimal module) and keeps, per rule, the largest value of its metric
over the rule's domain; the 2^16 of each 16-bit instruction, compared on the host with
decimal references. Each rule must hold on every input of its domain and its recorded
maximum must be the one measured; the instruction must be deterministic (a rerun in
another order agrees), monotone or symmetric where the table says so, and give the
fingerprint the table records for this (target, compiler), which must be a pair the
table names (as tma.ISSUE_PTXAS for the TMA rules): a new compiler, a new target or a
change of ptxas lowering fails here first. LKV_NUMERICS_UPDATE=1 prints what was measured
instead, per instruction and compiler (to extend the table).
"""

import ctypes as C
import hashlib
import json
import math
import os
import random
import re
import struct
import subprocess
import sys
import tempfile
import unittest
from decimal import Decimal, localcontext
from fractions import Fraction
from pathlib import Path
from types import ModuleType

if __package__ in (None, ""):
    sys.dont_write_bytecode = True
    _root = ModuleType("lkv_root")
    _root.__path__ = [str(Path(__file__).resolve().parents[2])]
    sys.modules["lkv_root"] = _root
    __package__ = "lkv_root.tests.ptx"  # noqa: A001

from ...frontend.ptx import numeric_contracts, tma  # noqa: E402

PTXAS = [p for p in os.environ.get("LKV_PTXAS", "").split(os.pathsep) if p]
CUTE = os.environ.get("LKV_NUMERICS_CUTE") == "1"
UPDATE = os.environ.get("LKV_NUMERICS_UPDATE") == "1"

PER = 16  # consecutive input codes per thread of a sweep
CHUNK = 1 << 28  # input codes per launch
MARK = 0x7FFFFFFF  # a metric for a NaN / infinity mismatch (above every float's bits)
FLT_MAX = struct.unpack("<f", struct.pack("<I", 0x7F7FFFFF))[0]


def f64c(v: float) -> str:
    return "0d%016X" % struct.unpack("<Q", struct.pack("<d", v))[0]


def bits32(v: float) -> int:
    return struct.unpack("<I", struct.pack("<f", v))[0]


def flt(b: int) -> float:
    return struct.unpack("<f", struct.pack("<I", b & 0xFFFFFFFF))[0]


# ---------------------------------------------------------------------------- PTX
class Asm:
    """PTX of one kernel body: lines and the registers they use (declared on first use)."""

    def __init__(self):
        self.lines, self.decl, self.n = [], {}, 0

    def reg(self, ty: str, hint: str = "") -> str:
        self.n += 1
        hint = hint or {"f64": "d", "f32": "f", "pred": "p", "u64": "l", "b64": "l",
                        "b16": "h"}.get(ty, "r")  # fmt: skip
        name = f"%{hint}{self.n}"
        self.decl[name] = ty
        return name

    def __call__(self, *lines: str) -> None:
        self.lines.extend(lines)

    def ins(self, ty: str, opcode: str, *args) -> str:
        d = self.reg(ty)
        self.lines.append(f"{opcode} {d}, {', '.join(str(x) for x in args)};")
        return d

    def kernel(self, name: str, params: str) -> str:
        decls = "\n".join(f"    .reg .{t} {n};" for n, t in self.decl.items())
        body = "\n".join(x if x.endswith(":") else "    " + x for x in self.lines)
        return f".visible .entry {name}({params})\n{{\n{decls}\n{body}\n    ret;\n}}\n"


def horner(a: Asm, t: str, coeffs: list) -> str:
    """sum coeffs[k] t^k (Horner, fused)."""
    p = a.ins("f64", "mov.f64", f64c(coeffs[-1]))
    for c in reversed(coeffs[:-1]):
        p = a.ins("f64", "fma.rn.f64", p, t, f64c(c))
    return p


def pow2(a: Asm, k: str) -> str:
    """2^k as a double, k an s32 register in [-1022, 1023]."""
    b = a.ins("s32", "add.s32", k, 1023)
    w = a.ins("u64", "cvt.u64.u32", b)
    w = a.ins("b64", "shl.b64", w, 52)
    return a.ins("f64", "mov.b64", w)


def scale2(a: Asm, p: str, n: str) -> str:
    """p 2^n, n an integral double in [-1100, 1100] (two factors: no exponent overflow)."""
    ni = a.ins("s32", "cvt.rzi.s32.f64", n)
    n1 = a.ins("s32", "shr.s32", ni, 1)
    n2 = a.ins("s32", "sub.s32", ni, n1)
    r = a.ins("f64", "mul.rn.f64", p, pow2(a, n1))
    return a.ins("f64", "mul.rn.f64", r, pow2(a, n2))


def nanpass(a: Asm, x: str, r: str) -> str:
    pn = a.ins("pred", "setp.nan.f64", x, x)
    return a.ins("f64", "selp.f64", x, r, pn)


# Double-precision references at an f32 input x (exact in the double register): about
# 3 ulps of a double each (test_references checks 2^-48 relative against decimal).
LN2 = math.log(2.0)
LN2_HI = struct.unpack("<d", struct.pack("<Q", 0x3FE62E42FEE00000))[0]  # 32 bits
LN2_LO = struct.unpack("<d", struct.pack("<Q", 0x3DEA39EF35793C76))[0]
EXP_T = [1.0 / math.factorial(k) for k in range(18)]  # e^t for |t| <= 0.35 (2^-60)
LOG_T = [2.0 / (2 * k + 1) for k in range(12)]  # 2 atanh(s) / s in s^2, |s| <= 0.1716
EXPM1_T = [1.0 / math.factorial(k + 1) for k in range(21)]  # (e^y - 1) / y, 0 <= y <= 1
# (sin r - r) / r^3 and (cos r - 1) / r^2 in r^2
SIN_T = [(-1) ** (j + 1) / math.factorial(2 * j + 3) for j in range(12)]
COS_T = [(-1) ** (j + 1) / math.factorial(2 * j + 2) for j in range(12)]
# |x| above it: no sin / cos reference (the reduction needs |k| < 2^20)
TRIG_MAX = 2.0**20


def ref_exp2(a: Asm, x: str) -> str:
    """2^x: n = rint(x), 2^(x - n) = e^((x - n) ln 2) (Taylor), times 2^n."""
    xc = a.ins("f64", "max.f64", x, f64c(-1100.0))
    xc = a.ins("f64", "min.f64", xc, f64c(1100.0))
    n = a.ins("f64", "cvt.rni.f64.f64", xc)
    f = a.ins("f64", "sub.rn.f64", xc, n)  # exact for an f32 x
    t = a.ins("f64", "mul.rn.f64", f, f64c(LN2))
    return nanpass(a, x, scale2(a, horner(a, t, EXP_T), n))


def ref_exp(a: Asm, y: str) -> str:
    """e^y for y in [1, 64] (Cody-Waite reduction by ln 2)."""
    n = a.ins("f64", "mul.rn.f64", y, f64c(1.0 / LN2))
    n = a.ins("f64", "cvt.rni.f64.f64", n)
    nn = a.ins("f64", "neg.f64", n)
    r = a.ins("f64", "fma.rn.f64", nn, f64c(LN2_HI), y)  # exact
    r = a.ins("f64", "fma.rn.f64", nn, f64c(LN2_LO), r)
    return scale2(a, horner(a, r, EXP_T), n)


def ref_log2(a: Asm, x: str) -> str:
    """log2 x: x = m 2^e, m in (2^-1/2, 2^1/2], ln m = 2 atanh((m - 1) / (m + 1))."""
    xb = a.ins("b64", "mov.b64", x)
    e = a.ins("u32", "cvt.u32.u64", a.ins("u64", "bfe.u64", xb, 52, 11))
    e = a.ins("s32", "sub.s32", e, 1023)
    mb = a.ins("b64", "and.b64", xb, "0x000FFFFFFFFFFFFF")
    m = a.ins("f64", "mov.b64", a.ins("b64", "or.b64", mb, "0x3FF0000000000000"))
    big = a.ins("pred", "setp.gt.f64", m, f64c(math.sqrt(2.0)))
    m = a.ins("f64", "selp.f64", a.ins("f64", "mul.rn.f64", m, f64c(0.5)), m, big)
    e = a.ins("s32", "selp.s32", a.ins("s32", "add.s32", e, 1), e, big)
    num = a.ins("f64", "sub.rn.f64", m, f64c(1.0))  # exact
    den = a.ins("f64", "add.rn.f64", m, f64c(1.0))  # exact
    s = a.ins("f64", "div.rn.f64", num, den)
    s2 = a.ins("f64", "mul.rn.f64", s, s)
    lnm = a.ins("f64", "mul.rn.f64", s, horner(a, s2, LOG_T))
    ed = a.ins("f64", "cvt.rn.f64.s32", e)
    r = a.ins("f64", "fma.rn.f64", lnm, f64c(1.0 / LN2), ed)
    for cmp, v, out in (("eq", math.inf, math.inf), ("eq", 0.0, -math.inf)):
        p = a.ins("pred", f"setp.{cmp}.f64", x, f64c(v))
        r = a.ins("f64", "selp.f64", f64c(out), r, p)
    p = a.ins("pred", "setp.lt.f64", x, f64c(0.0))
    r = a.ins("f64", "selp.f64", "0d7FF8000000000000", r, p)
    return nanpass(a, x, r)


def ref_tanh(a: Asm, x: str) -> str:
    """tanh x = E / (E + 2), E = e^(2|x|) - 1 (Taylor of (e^y - 1) / y for 2|x| <= 1)."""
    ax = a.ins("f64", "abs.f64", x)
    y = a.ins("f64", "add.rn.f64", ax, ax)
    ys = a.ins("f64", "min.f64", y, f64c(1.0))
    em1s = a.ins("f64", "mul.rn.f64", ys, horner(a, ys, EXPM1_T))
    yl = a.ins("f64", "min.f64", a.ins("f64", "max.f64", y, f64c(1.0)), f64c(64.0))
    em1b = a.ins("f64", "sub.rn.f64", ref_exp(a, yl), f64c(1.0))
    small = a.ins("pred", "setp.le.f64", y, f64c(1.0))
    em1 = a.ins("f64", "selp.f64", em1s, em1b, small)
    t = a.ins("f64", "div.rn.f64", em1, a.ins("f64", "add.rn.f64", em1, f64c(2.0)))
    huge = a.ins("pred", "setp.ge.f64", ax, f64c(20.0))
    t = a.ins("f64", "selp.f64", f64c(1.0), t, huge)
    return nanpass(a, x, a.ins("f64", "copysign.f64", x, t))


def _pi(prec: int) -> Decimal:
    """pi to `prec` digits (the decimal module documentation's recipe)."""
    with localcontext() as ctx:
        ctx.prec = prec + 2
        three = Decimal(3)
        lasts, t, s, n, na, d, da = 0, three, 3, 1, 0, 0, 24
        while s != lasts:
            lasts = s
            n, na = n + na, na + 8
            d, da = d + da, da + 32
            t = (t * n) / d
            s += t
    with localcontext() as ctx:
        ctx.prec = prec
        return +s


def pio2_parts() -> list:
    """pi/2 = P1 + P2 + P3 (33 significant bits each: k Pi is exact for |k| < 2^20) + P4
    (the rest, rounded to a double)."""
    rem = Fraction(_pi(90)) / 2
    parts = []
    for _ in range(3):
        e = math.floor(math.log2(rem))
        p = Fraction(math.floor(rem * Fraction(2) ** (32 - e)), 2 ** (32 - e))
        parts.append(float(p))
        rem -= p
    return parts + [float(rem)]


def two_sum(a: Asm, x: str, y: str) -> tuple:
    s = a.ins("f64", "add.rn.f64", x, y)
    bb = a.ins("f64", "sub.rn.f64", s, x)
    t1 = a.ins("f64", "sub.rn.f64", x, a.ins("f64", "sub.rn.f64", s, bb))
    return s, a.ins("f64", "add.rn.f64", t1, a.ins("f64", "sub.rn.f64", y, bb))


def ref_trig(a: Asm, x: str, kind: str) -> tuple:
    """(sin x or cos x, predicate |x| <= TRIG_MAX): r = x - k pi/2 in double-double (pi/2
    in four parts), Taylor polynomials of r, the quadrant k mod 4."""
    p1, p2, p3, p4 = pio2_parts()
    k = a.ins(
        "f64", "cvt.rni.f64.f64", a.ins("f64", "mul.rn.f64", x, f64c(2 / math.pi))
    )
    nk = a.ins("f64", "neg.f64", k)
    r1 = a.ins("f64", "fma.rn.f64", nk, f64c(p1), x)  # exact
    h, e1 = two_sum(a, r1, a.ins("f64", "mul.rn.f64", nk, f64c(p2)))  # product exact
    h, e2 = two_sum(a, h, a.ins("f64", "mul.rn.f64", nk, f64c(p3)))  # product exact
    lo = a.ins("f64", "add.rn.f64", e1, e2)
    lo = a.ins("f64", "add.rn.f64", lo, a.ins("f64", "mul.rn.f64", nk, f64c(p4)))
    rh = a.ins("f64", "add.rn.f64", h, lo)
    rl = a.ins("f64", "add.rn.f64", a.ins("f64", "sub.rn.f64", h, rh), lo)
    r2 = a.ins("f64", "mul.rn.f64", rh, rh)
    r3 = a.ins("f64", "mul.rn.f64", rh, r2)
    s = a.ins("f64", "fma.rn.f64", r3, horner(a, r2, SIN_T), rh)
    c = a.ins("f64", "fma.rn.f64", r2, horner(a, r2, COS_T), f64c(1.0))
    s1 = a.ins("f64", "fma.rn.f64", rl, c, s)
    c1 = a.ins("f64", "fma.rn.f64", a.ins("f64", "neg.f64", rl), s, c)
    q = a.ins("b32", "and.b32", a.ins("s32", "cvt.rni.s32.f64", k), 3)
    ns1, nc1 = a.ins("f64", "neg.f64", s1), a.ins("f64", "neg.f64", c1)
    seq = [s1, c1, ns1, nc1] if kind == "sin" else [c1, ns1, nc1, s1]
    r = seq[0]
    for i in (1, 2, 3):
        r = a.ins("f64", "selp.f64", seq[i], r, a.ins("pred", "setp.eq.u32", q, i))
    ok = a.ins("pred", "setp.le.f64", a.ins("f64", "abs.f64", x), f64c(TRIG_MAX))
    return nanpass(a, x, r), ok


def reference(a: Asm, fn: str, x: str) -> tuple:
    """(double reference of fn at x, predicate: it applies, or None: everywhere)."""
    if fn in ("sin", "cos"):
        return ref_trig(a, x, fn)
    if fn == "rcp":
        return a.ins("f64", "div.rn.f64", f64c(1.0), x), None
    if fn == "sqrt":
        return a.ins("f64", "sqrt.rn.f64", x), None
    if fn == "rsqrt":
        return a.ins(
            "f64", "div.rn.f64", f64c(1.0), a.ins("f64", "sqrt.rn.f64", x)
        ), None
    return {"exp2": ref_exp2, "log2": ref_log2, "tanh": ref_tanh}[fn](a, x), None


F32_OPS = numeric_contracts.F32  # instruction -> its exact function
EXACT = ("rcp", "sqrt", "rsqrt")  # faithful rounding decided exactly (residuals)
H16_OPS = numeric_contracts.H16  # instruction -> (function, format)
H16X2 = numeric_contracts.X2  # x2 form -> its scalar form
# Per input the sweeps count the violations of each monotonicity and symmetry property.
PROPERTIES = numeric_contracts.MONOTONE + numeric_contracts.SYMMETRY


def kname(op: str, kind: str) -> str:
    return f"{kind}_" + op.replace(".", "_")


def faithful(a: Asm, fn: str, x: str, y: str, yb: str, r: str) -> str:
    """Predicate: y is RD or RU of fn(x) for finite nonzero fn(x) (exact residual tests)."""
    ax = a.ins("f64", "abs.f64", a.ins("f64", "cvt.f64.f32", x))
    ay = a.ins("f64", "abs.f64", a.ins("f64", "cvt.f64.f32", y))
    ayb = a.ins("b32", "and.b32", yb, "0x7FFFFFFF")

    def resid(v: str) -> str:  # > 0 iff v is below fn(|x|)
        if fn == "rcp":  # 1 - x v
            return a.ins("f64", "fma.rn.f64", a.ins("f64", "neg.f64", ax), v, f64c(1.0))
        if fn == "sqrt":  # x - v^2
            return a.ins("f64", "fma.rn.f64", a.ins("f64", "neg.f64", v), v, ax)
        p = a.ins("f64", "mul.rn.f64", v, v)  # exact; rsqrt: 1 - x v^2
        return a.ins("f64", "fma.rn.f64", a.ins("f64", "neg.f64", ax), p, f64c(1.0))

    e0 = resid(ay)
    up = a.ins("pred", "setp.gt.f64", e0, f64c(0.0))
    nb = a.ins("u32", "selp.u32", a.ins("u32", "add.u32", ayb, 1),
               a.ins("u32", "sub.u32", ayb, 1), up)  # fmt: skip
    e1 = resid(a.ins("f64", "cvt.f64.f32", a.ins("f32", "mov.b32", nb)))
    fa = a.ins("pred", "setp.eq.f64", e0, f64c(0.0))
    c1 = a.ins("pred", "and.pred", a.ins("pred", "setp.le.f64", e1, f64c(0.0)), up)
    lt = a.ins("pred", "setp.lt.f64", e0, f64c(0.0))
    c2 = a.ins("pred", "and.pred", a.ins("pred", "setp.ge.f64", e1, f64c(0.0)), lt)
    fa = a.ins("pred", "or.pred", a.ins("pred", "or.pred", fa, c1), c2)
    ys = a.ins("u32", "shr.u32", yb, 31)
    if fn == "rcp":  # the sign of x; 1/x above FLT_MAX: RD is FLT_MAX, RU infinity
        xs = a.ins("u32", "shr.u32", a.ins("b32", "mov.b32", x), 31)
        sok = a.ins("pred", "setp.eq.u32", ys, xs)
        big = a.ins("pred", "setp.gt.f64", a.ins("f64", "abs.f64", r), f64c(FLT_MAX))
        bf = a.ins("pred", "or.pred", a.ins("pred", "setp.eq.u32", ayb, "0x7F800000"),
                   a.ins("pred", "setp.eq.u32", ayb, "0x7F7FFFFF"))  # fmt: skip
        fa = a.ins("pred", "and.pred", fa, a.ins("pred", "not.pred", big))
        fa = a.ins("pred", "or.pred", fa, a.ins("pred", "and.pred", bf, big))
    else:
        sok = a.ins("pred", "setp.eq.u32", ys, 0)
    return a.ins("pred", "and.pred", fa, sok)


def ordkey(a: Asm, b: str) -> str:
    """The total-order key of float bits b (unsigned order = float order)."""
    m = a.ins("b32", "or.b32", a.ins("s32", "shr.s32", b, 31), "0x80000000")
    return a.ins("b32", "xor.b32", b, m)


DELTA = 2.0**-48  # the references' relative error bound (test_references)


def metrics(a: Asm, fn: str, x: str, y: str, yb: str) -> dict:
    """Per input, upper bounds of the error of y = op(x) against the exact fn(x), given a
    double reference r with |r - fn(x)| <= DELTA |fn(x)| (f32 bits, rounded up; MARK where
    a NaN or an infinity does not match): in ulps of fn(x), relative, absolute, and in
    representable steps from the correctly rounded fn(x); "nf": y is not (certainly) a
    faithful rounding of fn(x) (exact residuals for the EXACT fns)."""
    r, ok = reference(a, fn, a.ins("f64", "cvt.f64.f32", x))
    yd = a.ins("f64", "cvt.f64.f32", y)
    ad = a.ins(
        "f64",
        "max.f64",
        a.ins("f64", "sub.rp.f64", yd, r),
        a.ins("f64", "sub.rp.f64", r, yd),
    )
    ar = a.ins("f64", "abs.f64", r)
    ad = a.ins("f64", "fma.rp.f64", ar, f64c(2 * DELTA), ad)  # + |r - fn(x)|
    arl = a.ins("f64", "mul.rz.f64", ar, f64c(1 - 2 * DELTA))  # <= |fn(x)|
    rel = a.ins("f64", "div.rp.f64", ad, arl)
    er = a.ins(
        "u32",
        "cvt.u32.u64",
        a.ins("u64", "bfe.u64", a.ins("b64", "mov.b64", arl), 52, 11),
    )
    er = a.ins("s32", "sub.s32", er, 1023)
    er = a.ins("s32", "min.s32", a.ins("s32", "max.s32", er, -126), 127)
    # exact: a power of two
    ulp = a.ins("f64", "mul.rn.f64", ad, pow2(a, a.ins("s32", "sub.s32", 23, er)))
    m = {k: a.ins("u32", "mov.b32", a.ins("f32", "cvt.rp.f32.f64", v))
         for k, v in (("ulp", ulp), ("rel", rel), ("abs", ad))}  # fmt: skip
    rnan, ynan = (
        a.ins("pred", "setp.nan.f64", r, r),
        a.ins("pred", "setp.nan.f32", y, y),
    )
    one, both = (
        a.ins("pred", "xor.pred", rnan, ynan),
        a.ins("pred", "and.pred", rnan, ynan),
    )
    rinf = a.ins("pred", "setp.eq.f64", ar, f64c(math.inf))
    yeq = a.ins("pred", "setp.eq.f64", yd, r)
    rz = a.ins("pred", "setp.eq.f64", ar, f64c(0.0))
    yz = a.ins("pred", "setp.eq.f64", yd, f64c(0.0))
    for k in ("ulp", "rel", "abs"):  # an exact zero: exact or not
        m[k] = a.ins(
            "u32", "selp.u32", a.ins("u32", "selp.u32", 0, "0x7F800000", yz), m[k], rz
        )
    # the f32 values bracketing the interval r (1 -+ 2 DELTA), which holds fn(x)
    ra = a.ins("f64", "fma.rn.f64", r, f64c(-2 * DELTA), r)
    rb = a.ins("f64", "fma.rn.f64", r, f64c(2 * DELTA), r)
    lo, hi = a.ins("f64", "min.f64", ra, rb), a.ins("f64", "max.f64", ra, rb)
    o = ordkey(a, yb)
    steps = None
    for v in (lo, hi):  # steps from RN(fn(x)), which lies between RN(lo) and RN(hi)
        on = ordkey(a, a.ins("b32", "mov.b32", a.ins("f32", "cvt.rn.f32.f64", v)))
        ge = a.ins("pred", "setp.ge.u32", o, on)
        d = a.ins(
            "u32",
            "selp.u32",
            a.ins("u32", "sub.u32", o, on),
            a.ins("u32", "sub.u32", on, o),
            ge,
        )
        steps = d if steps is None else a.ins("u32", "max.u32", steps, d)
    m["steps"] = steps
    exact = a.ins("u32", "selp.u32", 0, MARK, yeq)
    for k in ("ulp", "rel", "abs", "steps"):
        m[k] = a.ins("u32", "selp.u32", exact, m[k], rinf)
        m[k] = a.ins("u32", "selp.u32", MARK, m[k], one)
        m[k] = a.ins("u32", "selp.u32", 0, m[k], both)
        if ok:  # no reference: every metric rule fails
            m[k] = a.ins("u32", "selp.u32", m[k], MARK, ok)
    if fn in EXACT:
        fa = faithful(a, fn, x, y, yb, r)
    else:  # no f32 value inside [lo, hi]: RD(hi) and RU(lo); one, v: only v is certain
        dh = a.ins("f32", "cvt.rm.f32.f64", hi)
        ul = a.ins("f32", "cvt.rp.f32.f64", lo)
        empty = a.ins("pred", "setp.lt.f32", dh, ul)
        e1 = a.ins("pred", "setp.eq.f32", y, dh)
        e2 = a.ins("pred", "setp.eq.f32", y, ul)
        fa = a.ins("pred", "or.pred", a.ins("pred", "and.pred", empty, a.ins("pred", "or.pred", e1, e2)),
                   a.ins("pred", "and.pred", a.ins("pred", "not.pred", empty), e1))  # fmt: skip
    special = a.ins("pred", "or.pred", a.ins("pred", "or.pred", rnan, rinf), rz)
    zero = a.ins("pred", "setp.eq.u32", m["ulp"], 0)
    fa = a.ins("pred", "and.pred", fa, a.ins("pred", "not.pred", special))
    fa = a.ins("pred", "or.pred", fa, a.ins("pred", "and.pred", zero, special))
    if ok:
        fa = a.ins("pred", "and.pred", fa, ok)
    m["nf"] = a.ins("pred", "not.pred", fa)
    m["ynan"] = ynan
    return m


def domain(a: Asm, dom, c: str) -> str:
    """Predicate: input code c in the rule's domain: "nan", or [lo, hi] inclusive in the
    IEEE total order (-0 < +0; NaNs outside)."""
    if dom == "nan":
        return a.ins(
            "pred", "setp.gt.u32", a.ins("b32", "and.b32", c, MARK), "0x7F800000"
        )
    o = ordkey(a, c)
    lo, hi = (ordkey_py(tcode(v)) for v in dom)
    return a.ins("pred", "and.pred", a.ins("pred", "setp.ge.u32", o, lo),
                 a.ins("pred", "setp.le.u32", o, hi))  # fmt: skip


def rule_kind(rule: dict) -> str:
    (k,) = [k for k in numeric_contracts.CLAIMS if k in rule]
    return k


def rule_value(a: Asm, rule: dict, m: dict, c: str, y: str, yb: str) -> str:
    """The u32 the rule maximizes over its domain: a metric's f32 bits, or 1 where a
    yes / no rule (faithful, eq, range) fails."""
    k = rule_kind(rule)
    if k in ("ulp", "rel", "abs", "steps"):
        return m[k]
    if k == "faithful":
        bad = m["nf"]
    elif k == "eq":
        v = rule["eq"]
        if v == "nan":
            bad = a.ins("pred", "not.pred", m["ynan"])
        else:
            bad = a.ins("pred", "setp.ne.u32", yb, c if v == "x" else tcode(v))
    else:
        lo, hi = (f"0f{tcode(v):08X}" for v in rule["range"])
        ok = a.ins("pred", "and.pred", a.ins("pred", "setp.ge.f32", y, lo),
                   a.ins("pred", "setp.le.f32", y, hi))  # fmt: skip
        bad = a.ins("pred", "not.pred", ok)
    return a.ins("u32", "selp.u32", 1, 0, bad)


def fingerprint(a: Asm, c: str, yb: str, acc: tuple) -> None:
    """acc (two u32 sums) += splitmix64(code c << 32 | result bits yb)."""
    h = a.ins("b64", "or.b64", a.ins("b64", "shl.b64", a.ins("u64", "cvt.u64.u32", c), 32),
              a.ins("u64", "cvt.u64.u32", yb))  # fmt: skip
    h = a.ins("u64", "mul.lo.u64", h, "0x9E3779B97F4A7C15")
    for sh, mul in ((30, "0xBF58476D1CE4E5B9"), (27, "0x94D049BB133111EB"), (31, None)):
        h = a.ins("b64", "xor.b64", h, a.ins("u64", "shr.u64", h, sh))
        if mul:
            h = a.ins("u64", "mul.lo.u64", h, mul)
    lo, hi = a.reg("u32"), a.reg("u32")
    a(f"mov.b64 {{{lo}, {hi}}}, {h};")
    a(f"add.u32 {acc[0]}, {acc[0]}, {lo};", f"add.u32 {acc[1]}, {acc[1]}, {hi};")


def sweep_head(a: Asm, accs: list) -> tuple:
    """The start of a sweep: (output address, first code of this thread, loop counter at
    0); accs zeroed. The caller emits the loop's label."""
    out = a.ins("u64", "cvta.to.global.u64", a.ins("u64", "ld.param.u64", "[p_out]"))
    base = a.ins("u32", "ld.param.u32", "[p_base]")
    c0 = a.ins("u32", "add.u32", base, a.ins("u32", "shl.b32", gid(a), 4))
    for v in accs:
        a(f"mov.u32 {v}, 0;")
    j = a.reg("u32", "j")
    a(f"mov.u32 {j}, 0;")
    return out, c0, j


def sweep_tail(a: Asm, j: str, out: str, adds: list, maxes: list = ()) -> str:
    """The loop's end and the warp's reductions: adds (u32 sums) to consecutive words at
    out, maxes (u64) before them; returns the lane-0 predicate."""
    a(f"add.u32 {j}, {j}, 1;")
    a(f"@{a.ins('pred', 'setp.lt.u32', j, PER)} bra LOOP;")
    l0 = a.ins("pred", "setp.eq.u32", a.ins("u32", "mov.u32", "%laneid"), 0)
    for i, (val, at) in enumerate(maxes):
        wm = a.ins("u32", "redux.sync.max.u32", val, "0xFFFFFFFF")
        top = a.ins("u32", "selp.u32", at, 0, a.ins("pred", "setp.eq.u32", val, wm))
        wa = a.ins("u32", "redux.sync.max.u32", top, "0xFFFFFFFF")
        pk = a.reg("b64")
        a(
            f"mov.b64 {pk}, {{{wa}, {wm}}};",
            f"@{l0} red.global.max.u64 [{out}+{8 * i}], {pk};",
        )
    for w, v in enumerate(adds):
        t = a.ins("u32", "redux.sync.add.u32", v, "0xFFFFFFFF")
        a(f"@{l0} red.global.add.u32 [{out}+{8 * len(maxes) + 4 * w}], {t};")
    return l0


def claim_violations(
    a: Asm, op: str, c: str, y: str, yb: str, yprev: str, cnt: dict
) -> None:
    """Count, per property of PROPERTIES, its violations at code c: monotonicity on the pair
    (c - 1, c) of the same sign, neither input NaN (a NaN result compares false);
    symmetry of y(-x) against y(x) for positive non-NaN x (two NaN results agree)."""
    neg = a.ins("pred", "setp.ne.u32", a.ins("u32", "shr.u32", c, 31), 0)
    pos = a.ins("pred", "not.pred", neg)
    nn = a.ins("pred", "setp.le.u32", a.ins("b32", "and.b32", c, MARK), "0x7F800000")
    cm1 = a.ins("u32", "sub.u32", c, 1)
    same = a.ins("pred", "setp.eq.u32",
                 a.ins("u32", "shr.u32", a.ins("b32", "xor.b32", c, cm1), 31), 0)  # fmt: skip
    nn0 = a.ins("pred", "setp.le.u32", a.ins("b32", "and.b32", cm1, MARK), "0x7F800000")
    valid = a.ins("pred", "and.pred", a.ins("pred", "and.pred", same, nn), nn0)
    lt, gt = (
        a.ins("pred", "setp.lt.f32", y, yprev),
        a.ins("pred", "setp.gt.f32", y, yprev),
    )

    def count(k: str, p: str) -> None:
        a(f"@{p} add.u32 {cnt[k]}, {cnt[k]}, 1;")

    # x grows with the code for positive codes and falls for negative ones
    for k, on_pos, on_neg in (("increasing", lt, gt), ("decreasing", gt, lt)):
        v = a.ins("pred", "or.pred", a.ins("pred", "and.pred", pos, on_pos),
                  a.ins("pred", "and.pred", neg, on_neg))  # fmt: skip
        count(k, a.ins("pred", "and.pred", v, valid))
    ym = a.ins(
        "f32", op, a.ins("f32", "mov.b32", a.ins("b32", "or.b32", c, "0x80000000"))
    )
    ymb = a.ins("b32", "mov.b32", ym)
    nans = a.ins("pred", "and.pred", a.ins("pred", "setp.nan.f32", y, y),
                 a.ins("pred", "setp.nan.f32", ym, ym))  # fmt: skip
    here = a.ins("pred", "and.pred", a.ins("pred", "and.pred", pos, nn),
                 a.ins("pred", "not.pred", nans))  # fmt: skip
    for k, want in (("odd", a.ins("b32", "xor.b32", yb, "0x80000000")), ("even", yb)):
        v = a.ins("pred", "setp.ne.u32", ymb, want)
        count(k, a.ins("pred", "and.pred", v, here))


def check_kernel(op: str, rules: list) -> str:
    """The exhaustive sweep of an f32 instruction against its rules: per thread PER
    consecutive codes from p_base + PER * thread; at p_out + 8 j, for rule j, the largest
    value of its metric over the inputs of its domain (u64: value << 32 | the largest input
    code holding it); then u32 counters: the violations of each property of PROPERTIES and the
    fingerprint (two 32-bit sums of splitmix64(code << 32 | result))."""
    a = Asm()
    av = [a.reg("u32", "acc") for _ in rules]
    aa = [a.reg("u32", "acc") for _ in rules]
    cnt = {k: a.reg("u32", "acc") for k in PROPERTIES + ("fp_lo", "fp_hi")}
    out, c0, j = sweep_head(a, av + aa + list(cnt.values()))
    yprev = a.reg("f32", "yp")
    a(
        f"{op} {yprev}, {a.ins('f32', 'mov.b32', a.ins('u32', 'sub.u32', c0, 1))};",
        "LOOP:",
    )
    c = a.ins("u32", "add.u32", c0, j)
    x = a.ins("f32", "mov.b32", c)
    y = a.ins("f32", op, x)
    yb = a.ins("b32", "mov.b32", y)
    m = metrics(a, F32_OPS[op], x, y, yb)
    for i, rule in enumerate(rules):
        v = rule_value(a, rule, m, c, y, yb)
        p = a.ins("pred", "and.pred", a.ins("pred", "setp.ge.u32", v, av[i]),
                  domain(a, rule["x"], c))  # fmt: skip
        a(f"@{p} mov.u32 {av[i]}, {v};", f"@{p} mov.u32 {aa[i]}, {c};")
    claim_violations(a, op, c, y, yb, yprev, cnt)
    fingerprint(a, c, yb, (cnt["fp_lo"], cnt["fp_hi"]))
    a(f"mov.f32 {yprev}, {y};")
    sweep_tail(
        a, j, out, [cnt[k] for k in PROPERTIES + ("fp_lo", "fp_hi")], list(zip(av, aa))
    )
    return a.kernel(kname(op, "ck"), ".param .u64 p_out, .param .u32 p_base")


def fp_kernel(op: str) -> str:
    """The fingerprint alone of an f32 instruction's sweep (the determinism rerun)."""
    a = Asm()
    acc = (a.reg("u32", "acc"), a.reg("u32", "acc"))
    out, c0, j = sweep_head(a, list(acc))
    a("LOOP:")
    c = a.ins("u32", "add.u32", c0, j)
    fingerprint(
        a, c, a.ins("b32", "mov.b32", a.ins("f32", op, a.ins("f32", "mov.b32", c))), acc
    )
    sweep_tail(a, j, out, list(acc))
    return a.kernel(kname(op, "fp"), ".param .u64 p_out, .param .u32 p_base")


def x2_kernel(op: str) -> str:
    """Every pair of inputs of an x2 form (code v: lanes v & 0xFFFF and v >> 16) against
    the scalar form's results p_tab (u16 per input code): at p_out the largest v with a
    lane that differs (u64: v << 32 | v, 0 if none), then the number of such lanes (u32)."""
    a = Asm()
    bad, at = a.reg("u32", "acc"), a.reg("u32", "acc")
    out, c0, j = sweep_head(a, [bad, at])
    tab = a.ins("u64", "cvta.to.global.u64", a.ins("u64", "ld.param.u64", "[p_tab]"))
    a("LOOP:")
    v = a.ins("u32", "add.u32", c0, j)
    d = a.ins("b32", op, a.ins("b32", "mov.b32", v))
    for lane, code in ((a.ins("b32", "and.b32", d, "0xFFFF"), a.ins("b32", "and.b32", v, "0xFFFF")),
                       (a.ins("b32", "shr.u32", d, 16), a.ins("b32", "shr.u32", v, 16))):  # fmt: skip
        addr = a.ins("u64", "add.u64", tab, a.ins("u64", "mul.wide.u32", code, 2))
        want = a.ins(
            "u32", "cvt.u32.u16", a.ins("u16", "ld.global.nc.u16", f"[{addr}]")
        )
        p = a.ins("pred", "setp.ne.u32", lane, want)
        a(f"@{p} add.u32 {bad}, {bad}, 1;", f"@{p} max.u32 {at}, {at}, {v};")
    sweep_tail(a, j, out, [bad], [(at, at)])
    return a.kernel(
        kname(op, "x2"), ".param .u64 p_out, .param .u64 p_tab, .param .u32 p_base"
    )


def gid(a: Asm) -> str:
    return a.ins("u32", "mad.lo.u32", a.ins("u32", "mov.u32", "%ctaid.x"),
                 a.ins("u32", "mov.u32", "%ntid.x"), a.ins("u32", "mov.u32", "%tid.x"))  # fmt: skip


def ref_kernel(fn: str) -> str:
    """out[i] = the double reference of fn at the f32 in[i]."""
    a = Asm()
    g = gid(a)
    q = a.ins("pred", "setp.ge.u32", g, a.ins("u32", "ld.param.u32", "[p_n]"))
    a(f"@{q} bra DONE;")
    src = a.ins("u64", "cvta.to.global.u64", a.ins("u64", "ld.param.u64", "[p_in]"))
    dst = a.ins("u64", "cvta.to.global.u64", a.ins("u64", "ld.param.u64", "[p_out]"))
    x = a.ins(
        "f32",
        "ld.global.f32",
        f"[{a.ins('u64', 'add.u64', src, a.ins('u64', 'mul.wide.u32', g, 4))}]",
    )
    r, _ = reference(a, fn, a.ins("f64", "cvt.f64.f32", x))
    a(
        f"st.global.f64 [{a.ins('u64', 'add.u64', dst, a.ins('u64', 'mul.wide.u32', g, 8))}], {r};",
        "DONE:",
    )
    return a.kernel(f"rf_{fn}", ".param .u64 p_out, .param .u64 p_in, .param .u32 p_n")


def eval16_kernel(op: str) -> str:
    """Thread c < 2^16: the scalar 16-bit instruction at input code c (u16 per code)."""
    a = Asm()
    g = gid(a)
    dst = a.ins("u64", "cvta.to.global.u64", a.ins("u64", "ld.param.u64", "[p_out]"))
    d = a.ins("b16", op, a.ins("b16", "cvt.u16.u32", g))
    addr = a.ins("u64", "add.u64", dst, a.ins("u64", "mul.wide.u32", g, 2))
    a(f"st.global.b16 [{addr}], {d};")
    return a.kernel(kname(op, "eh"), ".param .u64 p_out")


def module(target: str, rules: dict) -> str:
    """The PTX module: the sweeps of the f32 instructions (rules: op -> its table entry's
    rules) and their fingerprint reruns, the references, the 16-bit kernels."""
    ver = "8.7" if target == "sm_100a" else "8.8"  # 8.8 introduced sm_103a
    ks = [check_kernel(op, rules[op]) for op in F32_OPS if op in rules]
    ks += [fp_kernel(op) for op in F32_OPS]
    ks += [ref_kernel(fn) for fn in sorted(set(F32_OPS.values()))]
    ks += [eval16_kernel(op) for op in H16_OPS] + [x2_kernel(op) for op in H16X2]
    return f".version {ver}\n.target {target}\n.address_size 64\n\n" + "\n".join(ks)


# ---------------------------------------------------------------------------- driver
class _Cuda:
    def __init__(self):
        self.cu = cu = C.CDLL("libcuda.so.1")
        dev, ctx, mj, mn = C.c_int(), C.c_void_p(), C.c_int(), C.c_int()
        if (cu.cuInit(0) or cu.cuDeviceGet(C.byref(dev), 0)
                or cu.cuDevicePrimaryCtxRetain(C.byref(ctx), dev) or cu.cuCtxSetCurrent(ctx)):  # fmt: skip
            raise OSError("no visible GPU")
        cu.cuDeviceGetAttribute(C.byref(mj), 75, dev)  # compute capability major
        cu.cuDeviceGetAttribute(C.byref(mn), 76, dev)
        self.cc = mj.value * 10 + mn.value
        self.target = f"sm_{self.cc}a"

    def ok(self, rc):
        if rc:
            raise RuntimeError(f"CUDA error {rc}")

    def alloc(self, n: int) -> int:
        d = C.c_uint64()
        self.ok(self.cu.cuMemAlloc_v2(C.byref(d), C.c_size_t(n)))
        self.ok(self.cu.cuMemsetD8_v2(d, 0, C.c_size_t(n)))
        return d.value

    def put(self, data: bytes) -> int:
        d = self.alloc(len(data))
        self.ok(self.cu.cuMemcpyHtoD_v2(C.c_uint64(d), data, C.c_size_t(len(data))))
        return d

    def get(self, d: int, n: int) -> bytes:
        b = (C.c_uint8 * n)()
        self.ok(self.cu.cuMemcpyDtoH_v2(b, C.c_uint64(d), C.c_size_t(n)))
        return bytes(b)

    def free(self, d: int) -> None:
        self.cu.cuMemFree_v2(C.c_uint64(d))

    def load(self, cubin: bytes):
        mod = C.c_void_p()
        self.ok(self.cu.cuModuleLoadData(C.byref(mod), cubin))
        return mod

    def launch(self, mod, name: str, grid: int, block: int, args: list) -> None:
        f = C.c_void_p()
        self.ok(self.cu.cuModuleGetFunction(C.byref(f), mod, name.encode()))
        ptrs = (C.c_void_p * len(args))(
            *[C.cast(C.pointer(x), C.c_void_p) for x in args]
        )
        self.ok(self.cu.cuLaunchKernel(f, grid, 1, 1, block, 1, 1, 0, None, ptrs, None))

    def sync(self) -> None:
        self.ok(self.cu.cuCtxSynchronize())


def ptxas_cubin(ptxas: str, src: str, target: str) -> bytes | None:
    """The cubin, or None if this ptxas cannot target the GPU (12.8 and sm_103a)."""
    with tempfile.TemporaryDirectory() as d:
        (Path(d) / "t.ptx").write_text(src)
        r = subprocess.run([ptxas, f"-arch={target}", "-o", f"{d}/t.cubin", f"{d}/t.ptx"],
                           capture_output=True, text=True)  # fmt: skip
        if r.returncode:
            if "is not defined for option" in r.stderr:
                return None
            raise RuntimeError(f"{ptxas}: {r.stderr}")
        return (Path(d) / "t.cubin").read_bytes()


def cute_cubin(src: str, target: str) -> bytes:
    """The cubin the CuTe DSL of this process makes of `src`'s kernels, through its own
    pass pipeline and embedded PTX compiler (as tests/ptx/test_gpu_tma_issue.py): each
    kernel an llvm.func whose body is the kernel's PTX as inline assembly, its
    parameters operands; registers renamed %x..., declared in the assembly's block."""
    from cutlass._mlir import ir, passmanager  # noqa: PLC0415

    out = ["module attributes {gpu.container_module} {", "gpu.module @kernels {"]
    for fn in src.split("\n.visible .entry ")[1:]:
        name, params = fn[: fn.index("(")], fn[fn.index("(") + 1 : fn.index(")")]
        ps = [p.split() for p in params.split(",")]  # [".param", ".u64", "p_out"]
        idx = {p[2]: i for i, p in enumerate(ps)}
        lines = []
        for x in fn[fn.index("{") + 1 : fn.rindex("}")].splitlines():
            x = x.strip()
            if not x or x == "ret;":
                continue
            m = re.fullmatch(r"ld\.param\.(u32|u64) (%\w+), \[(\w+)\];", x)
            if m:
                x = f"mov.{m.group(1)} {m.group(2)}, ${idx[m.group(3)]};"
            lines.append(re.sub(r"%([a-z]+\d+)\b", r"%x\1", x))
        asm = (
            ("{\n" + "\n".join(lines) + "\n}").replace("\\", "\\\\").replace('"', '\\"')
        )
        asm = asm.replace("\n", "\\n")
        tys = ["i64" if p[1] == ".u64" else "i32" for p in ps]
        args = ", ".join(f"%a{i}: {t}" for i, t in enumerate(tys))
        cons = ",".join("l" if t == "i64" else "r" for t in tys)
        ops = ", ".join(f"%a{i}" for i in range(len(tys)))
        out += [
            f"llvm.func @{name}({args}) attributes {{nvvm.kernel}} {{",
            f'llvm.inline_asm has_side_effects asm_dialect = att "{asm}", "{cons},~{{memory}}" '
            f"{ops} : ({', '.join(tys)}) -> ()",
            "llvm.return", "}",
        ]  # fmt: skip
    with tempfile.TemporaryDirectory() as d, ir.Context(), ir.Location.unknown():
        m = ir.Module.parse("\n".join(out + ["}", "}"]))
        passmanager.PassManager.parse(
            f"builtin.module(cute-to-nvvm{{cubin-format=bin opt-level=3 cubin-chip={target} "
            f"dump-cubin-path='{d}/t'}})"
        ).run(m.operation)
        return next(Path(d).iterdir()).read_bytes()


def gpu_reference(cu: _Cuda, mod, fn: str, codes: list) -> list:
    """The GPU's double reference of fn at each f32 input code."""
    n = len(codes)
    src = cu.put(struct.pack(f"<{n}I", *codes))
    dst = cu.alloc(8 * n)
    try:
        cu.launch(mod, f"rf_{fn}", (n + 127) // 128, 128,
                  [C.c_uint64(dst), C.c_uint64(src), C.c_uint32(n)])  # fmt: skip
        cu.sync()
        return list(struct.unpack(f"<{n}d", cu.get(dst, 8 * n)))
    finally:
        cu.free(src)
        cu.free(dst)


def evaluate16(cu: _Cuda, mod, op: str) -> list:
    """The scalar 16-bit instruction at every input code (u16 results)."""
    dst = cu.alloc(2 << 16)
    try:
        cu.launch(mod, kname(op, "eh"), 512, 128, [C.c_uint64(dst)])
        cu.sync()
        return list(struct.unpack(f"<{1 << 16}H", cu.get(dst, 2 << 16)))
    finally:
        cu.free(dst)


def sweep(
    cu: _Cuda, mod, name: str, words: int, args: list, reverse: bool = False
) -> list:
    """The u32 words a sweep kernel leaves over all 2^32 input codes (args before
    p_base); `reverse`: the chunks in the opposite order, other blocks."""
    d = cu.alloc(4 * words)
    try:
        block = 128 if reverse else 256
        bases = list(range(0, 1 << 32, CHUNK))
        for base in reversed(bases) if reverse else bases:
            cu.launch(mod, name, CHUNK // PER // block, block,
                      [C.c_uint64(d), *args, C.c_uint32(base)])  # fmt: skip
        cu.sync()
        return list(struct.unpack(f"<{words}I", cu.get(d, 4 * words)))
    finally:
        cu.free(d)


def lanes_differing(cu: _Cuda, mod, op: str, scalar: list) -> tuple:
    """(lanes of the x2 form op that differ from the scalar results, over every pair of
    inputs; the largest input pair code with one)."""
    tab = cu.put(struct.pack(f"<{1 << 16}H", *scalar))
    try:
        at, _, bad = sweep(cu, mod, kname(op, "x2"), 3, [C.c_uint64(tab)])
        return bad, at
    finally:
        cu.free(tab)


# ----------------------------------------------------------------- exact references
def _dec_tanh(d: Decimal) -> Decimal:
    if abs(d) > 40:
        return Decimal(1).copy_sign(d)
    if abs(d) < Decimal(2) ** -10:  # the series: (e - 1) / (e + 1) would cancel
        d2 = d * d
        return d * (1 - d2 * (Decimal(1) / 3 - d2 * (Decimal(2) / 15 - d2 * (
            Decimal(17) / 315 - d2 * Decimal(62) / 2835))))  # fmt: skip
    e = (2 * d).exp()
    return (e - 1) / (e + 1)


def _dec_trig(fn: str, d: Decimal, prec: int) -> Decimal:
    """sin or cos: r = d - k pi/2, the Taylor series of r, the quadrant k mod 4."""
    half_pi = _pi(prec + 10) / 2
    k = int((d / half_pi).to_integral_value())
    r = d - k * half_pi
    s, c, t, n = Decimal(0), Decimal(0), Decimal(1), 0
    while abs(t) >= Decimal(10) ** (-prec - 5):  # t = r^n / n!
        if n % 2:
            s += t if n % 4 == 1 else -t
        else:
            c += t if n % 4 == 0 else -t
        n += 1
        t = t * r / n
    seq = [s, c, -s, -c] if fn == "sin" else [c, -s, -c, s]
    return +seq[k % 4]


def dec_ref(fn: str, x: float, prec: int = 110) -> Decimal | None:
    """fn at x to `prec` digits; None where it is not a finite real (2^x beyond the
    double range: None above, 0 below)."""
    if not math.isfinite(x):
        return None
    with localcontext() as ctx:
        ctx.prec = prec
        d = Decimal(x)
        if fn in ("sin", "cos"):
            return _dec_trig(fn, d, prec)
        if fn == "tanh":
            return _dec_tanh(d)
        if fn == "exp2":
            if abs(x) > 1100:
                return None if x > 0 else Decimal(0)
            return (d * Decimal(2).ln()).exp()
        defined = {"log2": x > 0, "rcp": x != 0, "sqrt": x >= 0, "rsqrt": x > 0}[fn]
        if not defined:
            return None
        return {"log2": lambda: d.ln() / Decimal(2).ln(), "rcp": lambda: 1 / d,
                "sqrt": d.sqrt, "rsqrt": lambda: 1 / d.sqrt()}[fn]()  # fmt: skip


def ref_codes(fn: str, rng: random.Random) -> list:
    """f32 inputs at which to check the GPU reference of fn: random codes, powers of two
    and their neighbors, and the inputs near which fn's reference is delicate."""
    cs = {rng.getrandbits(32) for _ in range(3000)}
    cs |= {
        (bits32(2.0**e) + dd) & 0xFFFFFFFF
        for e in range(-149, 128)
        for dd in (-1, 0, 1)
    }
    if fn == "exp2":
        cs |= {bits32(float(i)) + dd for i in range(-160, 131) for dd in (-1, 0, 1)}
        cs |= {rng.getrandbits(32) & 0xBFFFFFFF for _ in range(2000)}  # |x| < 2
    elif fn == "log2":
        cs |= {0x3F800000 + dd for dd in range(-600, 600)}
    elif fn in ("sin", "cos"):
        for k in range(1, 4000):
            b = bits32(k * math.pi / 2)
            cs |= {b - 1, b, b + 1, b | 0x80000000}
    cs |= {c | 0x80000000 for c in list(cs)}
    out = []
    for c in sorted(cs):
        x = flt(c)
        if math.isnan(x) or (fn in ("sin", "cos") and abs(x) > TRIG_MAX):
            continue
        out.append(c)
    return out


def ref_error(g: float, d: Decimal | None) -> float:
    """The relative error of GPU reference g against exact d (special values, results
    beyond the double range and below 2^-1000: 0 if they agree, else inf)."""
    if d is None:
        return 0.0 if (math.isnan(g) or math.isinf(g)) else math.inf
    if abs(d) >= Decimal(2) ** 1024:  # beyond the double range
        return 0.0 if math.isinf(g) and (g > 0) == (d > 0) else math.inf
    if math.isnan(g) or math.isinf(g):
        return math.inf
    if abs(d) < Decimal(2) ** -1000:  # far below the f32 range: any tiny value
        return 0.0 if abs(g) < 2.0**-999 else math.inf
    return float(abs(Decimal(g) - d) / abs(d))


# ------------------------------------------------------------------------- formats
# name: (precision, emin, emax, bits)
FORMATS = {
    "f32": (24, -126, 127, 32),
    "f16": (11, -14, 15, 16),
    "bf16": (8, -126, 127, 16),
}


def fvalue(fmt: str, c: int) -> float:
    """The value of format code c."""
    if fmt == "f16":
        return struct.unpack("<e", struct.pack("<H", c))[0]
    return flt(c << 16 if fmt == "bf16" else c)


def fcode(fmt: str, v: float) -> int:
    """The code of format value v (exact)."""
    if fmt == "f16":
        c = struct.unpack("<H", struct.pack("<e", v))[0]
    else:
        c = bits32(v) >> (16 if fmt == "bf16" else 0)
    assert math.isnan(v) or fvalue(fmt, c) == v, f"{v!r} is not an {fmt} value"
    return c


def tcode(v: str, fmt: str = "f32") -> int:
    """The code of a table number (a C99 hex float, "inf", "-inf"; exact in fmt)."""
    return fcode(fmt, float(v) if v in ("inf", "-inf") else float.fromhex(v))


def ordkey_py(c: int, bits: int = 32) -> int:
    """The total-order key of format code c on the host (ordkey)."""
    sign = 1 << (bits - 1)
    return c ^ sign if not c & sign else ~c & ((1 << bits) - 1)


class Grid:
    """Rounding to a binary floating-point format."""

    def __init__(self, fmt: str):
        self.p, self.emin, emax, self.bits = FORMATS[fmt]
        self.fmt = fmt
        self.maxf = (2 - 2.0 ** (1 - self.p)) * 2.0**emax
        self.qmax = 2.0 ** (emax - self.p + 1)

    def quantum(self, a: float) -> float:
        """The spacing of the format at |value| a > 0 (its ulp; below the normal range
        the subnormals')."""
        return 2.0 ** (max(math.frexp(a)[1] - 1, self.emin) - self.p + 1)

    def round(self, v: float, mode: str) -> float:
        """Finite double v rounded to the format: "n" nearest even, "d" down, "u" up."""
        if v == 0:
            return v
        a = abs(v)
        q = self.quantum(a)
        t = a / q  # exact
        up = mode == "u" and v > 0 or mode == "d" and v < 0
        n = round(t) if mode == "n" else math.ceil(t) if up else math.floor(t)
        mag = n * q
        if mag > self.maxf:
            inf = up or mode == "n" and a >= self.maxf + self.qmax / 2
            mag = math.inf if inf else self.maxf
        return math.copysign(mag, v)


def f32_up(v: float) -> float:
    """The least f32 value >= v >= 0."""
    if math.isnan(v) or v > FLT_MAX:
        return v if math.isnan(v) else math.inf
    f = flt(bits32(v))
    return f if f >= v else flt(bits32(f) + 1)


def host_metrics(grid: Grid, y: float, r: float) -> dict:
    """metrics() on the host, for result y of the grid's format and a double reference
    r of fn(x) (|r - fn(x)| <= DELTA |fn(x)|): the same upper bounds."""
    if math.isnan(r) or math.isnan(y) or math.isinf(r) or r == 0:
        z = math.isnan(r) and math.isnan(y) or y == r
        v = 0.0 if z else math.nan
        return {"ulp": v, "rel": v, "abs": v, "steps": 0 if z else MARK, "nf": not z}
    ad = abs(y - r) * (1 + 2.0**-50) + 2 * DELTA * abs(r)
    arl = abs(r) * (1 - 2 * DELTA)
    m = {
        "abs": f32_up(ad),
        "rel": f32_up(ad / arl),
        "ulp": f32_up(ad / grid.quantum(arl)),
    }
    lo, hi = sorted((r * (1 - 2 * DELTA), r * (1 + 2 * DELTA)))
    o = ordkey_py(fcode(grid.fmt, y), grid.bits)
    m["steps"] = max(abs(o - ordkey_py(fcode(grid.fmt, grid.round(v, "n")), grid.bits))
                     for v in (lo, hi))  # fmt: skip
    dh, ul = grid.round(hi, "d"), grid.round(lo, "u")
    m["nf"] = not (y in (dh, ul) if dh < ul else y == dh)
    return m


# --------------------------------------------------------------------------- checks
def hexs(v: float) -> str:
    """A table number: the shortest C99 hex float of v (or "inf"; "nan": no bound holds)."""
    if math.isnan(v):
        return "nan"
    if math.isinf(v):
        return "inf" if v > 0 else "-inf"
    h = v.hex()  # 0x1.8000000000000p-23
    mant, exp = h.split("p")
    mant = mant.rstrip("0").rstrip(".")
    return f"{mant}p{exp}"


METRICS = numeric_contracts.METRICS


def judge(entry: dict, maxima: list, viol: dict, fp: str, fmt: str = "f32") -> tuple:
    """(problems, measured) of one instruction: maxima[j] = (value, input code) of rule j
    (metric: its maximum, f32 bits or steps; yes / no rule: 1 where it fails); viol: the
    violations of each property of PROPERTIES; fp: the fingerprint."""
    problems, measured = [], []
    for j, (rule, (v, at)) in enumerate(zip(entry["rules"], maxima)):
        k = rule_kind(rule)
        where = f"rule {j} ({k} on {rule['x']}) at x = {fvalue(fmt, at)!r} ({at:#x})"
        if k not in METRICS:
            measured.append(None)
            if v:
                problems.append(f"{where}: fails")
            continue
        got = v if k == "steps" else math.nan if v == MARK else flt(v)
        measured.append(got if k == "steps" else hexs(got))
        bound = rule[k] if k == "steps" else float.fromhex(rule[k])
        if not got <= bound:
            problems.append(f"{where}: {got!r} above the bound {rule[k]}")
        elif rule.get("max") != measured[-1]:
            problems.append(
                f"{where}: maximum {measured[-1]}, the table has {rule.get('max')}"
            )
    for key in ("monotone", "symmetry"):
        claim = entry.get(key)
        if claim is not None and viol.get(claim, 1):  # an unknown claim fails
            problems.append(f"{key} {claim}: {viol.get(claim)} violations")
    if fp != entry["fingerprint"]:
        problems.append(f"fingerprint {fp}, the table has {entry['fingerprint']}")
    return problems, {"fingerprint": fp, "max": measured, "violations": viol}


def check_f32(cu: _Cuda, mod, op: str, entry: dict) -> tuple:
    r = len(entry["rules"])
    words = sweep(cu, mod, kname(op, "ck"), 2 * r + len(PROPERTIES) + 2, [])
    maxima = [(words[2 * j + 1], words[2 * j]) for j in range(r)]
    viol = dict(zip(PROPERTIES, words[2 * r : 2 * r + len(PROPERTIES)]))
    fp = words[2 * r + len(PROPERTIES) :]
    problems, measured = judge(entry, maxima, viol, f"{fp[1]:08x}{fp[0]:08x}")
    if sweep(cu, mod, kname(op, "fp"), 2, [], reverse=True) != fp:
        problems.append("a rerun in another order differs: not deterministic")
    return problems, measured


_H16_REF: dict = {}


def h16_reference(fn: str, fmt: str) -> list:
    """The double reference of fn at every code of the 16-bit format (decimal)."""
    if (fn, fmt) not in _H16_REF:
        refs = []
        for c in range(1 << 16):
            x = fvalue(fmt, c)
            if math.isnan(x):
                refs.append(x)
            elif math.isinf(x):
                refs.append({"exp2": (0.0, math.inf), "tanh": (-1.0, 1.0)}[fn][x > 0])
            else:
                d = dec_ref(fn, x, 40)
                refs.append(math.inf if d is None else float(d))
        _H16_REF[fn, fmt] = refs
    return _H16_REF[fn, fmt]


def check_h16(results: list, op: str, entry: dict) -> tuple:
    """The rules of a 16-bit instruction over its 2^16 results (host metrics)."""
    fn, fmt = H16_OPS[op]
    grid, refs = Grid(fmt), h16_reference(fn, fmt)
    maxima = []
    for rule in entry["rules"]:
        k, dom = rule_kind(rule), rule["x"]
        if dom == "nan":
            codes = [c for c in range(1 << 16) if math.isnan(fvalue(fmt, c))]
        else:
            lo, hi = (ordkey_py(tcode(v, fmt), 16) for v in dom)
            codes = [c for c in range(1 << 16) if lo <= ordkey_py(c, 16) <= hi]
        best = (0, 0)
        for c in codes:
            y = fvalue(fmt, results[c])
            if k in METRICS:
                m = host_metrics(grid, y, refs[c])[k]
                v = m if k == "steps" else MARK if math.isnan(m) else bits32(m)
            elif k == "faithful":
                v = int(host_metrics(grid, y, refs[c])["nf"])
            elif k == "eq":
                e = rule["eq"]
                v = int(
                    not math.isnan(y)
                    if e == "nan"
                    else results[c] != (c if e == "x" else tcode(e, fmt))
                )
            else:
                a, b = (
                    float.fromhex(t) if t not in ("inf", "-inf") else float(t)
                    for t in rule["range"]
                )
                v = int(not a <= y <= b)
            best = max(best, (v, c))
        maxima.append(best)
    fp = hashlib.sha256(struct.pack(f"<{1 << 16}H", *results)).hexdigest()[:16]
    return judge(entry, maxima, violations16(fmt, results), fp, fmt)


def violations16(fmt: str, results: list) -> dict:
    """claim_violations over the 2^16 results of a 16-bit instruction."""
    viol = dict.fromkeys(PROPERTIES, 0)
    sign = 0x8000
    for c in range(1 << 16):
        x, y = fvalue(fmt, c), fvalue(fmt, results[c])
        if (
            c & 0x7FFF < 0x7FFF
            and not math.isnan(x)
            and not math.isnan(fvalue(fmt, c + 1))
        ):
            y1 = fvalue(fmt, results[c + 1])  # c + 1: the next larger magnitude
            pos = not c & sign
            viol["increasing"] += (y1 < y) if pos else (y1 > y)
            viol["decreasing"] += (y1 > y) if pos else (y1 < y)
        if not c & sign and not math.isnan(x):
            m = results[c | sign]
            if not (math.isnan(y) and math.isnan(fvalue(fmt, m))):
                viol["odd"] += m != results[c] ^ sign
                viol["even"] += m != results[c]
    return viol


# ------------------------------------------------------------------------------ tests
def entry_for(op: str, target: str, ver: str | None) -> tuple:
    """(the table entry of op for (target, ver), or the op's first entry to measure
    against; whether the table names the pair)."""
    for e in numeric_contracts.table()["ops"].get(op, []):
        if [target, ver] in e["on"]:
            return e, True
    entries = numeric_contracts.table()["ops"].get(op, [])
    return (entries[0] if entries else None), False


class NumericsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not (PTXAS or CUTE):
            raise unittest.SkipTest("no compiler: LKV_PTXAS, LKV_NUMERICS_CUTE")
        try:
            cls.cu = _Cuda()
        except (OSError, AttributeError) as e:
            raise unittest.SkipTest(f"no CUDA driver with a visible GPU ({e})")
        if cls.cu.cc < 100:
            raise unittest.SkipTest(f"{cls.cu.target}: needs sm_100 or later")

    def _compilers(self):
        """(what, version, module) per compiler that targets the GPU; the module's sweeps
        check the table's rules for that (target, version)."""
        tgt = self.cu.target
        builds = [(p, lambda src, p=p: ptxas_cubin(p, src, tgt)) for p in PTXAS]
        builds += [("cute-dsl", lambda src: cute_cubin(src, tgt))] if CUTE else []
        for what, build in builds:
            probe = build(module(tgt, {}))
            if probe is None:
                print(f"{what}: cannot target {tgt}, skipped", flush=True)
                continue
            ver = tma.tkinfo_version(probe)
            rules = {op: entry_for(op, tgt, ver)[0]["rules"] for op in F32_OPS
                     if entry_for(op, tgt, ver)[0]}  # fmt: skip
            yield what, ver, self.cu.load(build(module(tgt, rules)))

    def test_references(self):
        """The GPU's double references against decimal (110 digits) at about 10^4 inputs
        each: within DELTA, relative."""
        first = next(self._compilers(), None)
        if first is None:
            self.skipTest(f"no compiler targets {self.cu.target}")
        mod = first[2]
        rng = random.Random(1)
        for fn in sorted(set(F32_OPS.values())):
            codes = ref_codes(fn, rng)
            got = gpu_reference(self.cu, mod, fn, codes)
            e, c = max(
                (ref_error(g, dec_ref(fn, flt(c))), c) for c, g in zip(codes, got)
            )
            with self.subTest(fn=fn):
                self.assertLessEqual(e, DELTA, f"at {flt(c)!r} ({c:#010x})")

    def test_contracts(self):
        """Every rule of every instruction on every input, per compiler (module doc)."""
        if not UPDATE:
            self.assertEqual(
                numeric_contracts.check_table(numeric_contracts.table()), []
            )
        tgt = self.cu.target
        for what, ver, mod in self._compilers():
            scalars = {}
            for op in list(F32_OPS) + list(H16_OPS) + list(H16X2):
                entry, named = entry_for(op, tgt, ver)
                with self.subTest(compiler=what, version=ver, op=op):
                    self.assertIsNotNone(
                        entry, "an instruction the table does not have"
                    )
                    problems, measured = self._check(mod, op, entry, scalars)
                    if UPDATE:
                        print(json.dumps({"op": op, "on": [tgt, ver], **measured,
                                          "problems": problems}), flush=True)  # fmt: skip
                        continue
                    if not named:
                        problems.insert(0, f"({tgt}, {ver}) is not in the table's entries "
                                           f"of {op} (frontend/ptx/numeric_contracts.json)")  # fmt: skip
                    self.assertEqual(problems, [])

    def _check(self, mod, op: str, entry: dict, scalars: dict) -> tuple:
        """(problems, measured) of one instruction; scalars: the 16-bit results so far."""
        if op in F32_OPS:
            return check_f32(self.cu, mod, op, entry)
        if op in H16_OPS:
            res = scalars[op] = evaluate16(self.cu, mod, op)
            problems, measured = check_h16(res, op, entry)
            if evaluate16(self.cu, mod, op) != res:
                problems.append("a rerun differs: not deterministic")
            return problems, measured
        bad, at = lanes_differing(self.cu, mod, op, scalars[H16X2[op]])
        problems = [f"{bad} lanes differ from {H16X2[op]}, the last at inputs "
                    f"{at & 0xFFFF:#06x}, {at >> 16:#06x}"] if bad else []  # fmt: skip
        return problems, {"lanes_differing": bad}


if __name__ == "__main__":
    unittest.main()
