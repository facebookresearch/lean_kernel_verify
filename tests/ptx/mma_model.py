# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Bit-exact reference model of one tcgen05.mma output element (Blackwell tensor cores),
driven by the measured rules of the contract table frontend/ptx/numeric_contracts_mma.json
(references/numerics_contracts.md, "Tensor-core MMA"). Pure stdlib: integers for the
arithmetic, Fraction only to read values back.

    word = step(rule, a, b, c, sfa, sfb)

a and b are the K element codes of the A row and the B column of one output (in K order),
c the accumulator word (None: enable_input_d false), sfa / sfb the scale codes of the K
blocks of a block-scaled kind (one per `vec` elements); rule is a dict (`rule` makes it
of a table rule). The result is the D word: f32 or f16 bits, or the s32 as an
unsigned 32-bit int.

The model of a floating-point step (one instruction):
  1. Decode every element exactly. A finite value is (-1)^s M 2^(A - mb): M the integer
     significand with its hidden bit, A its alignment exponent, the unbiased exponent field
     (1 - bias for subnormals and zero). tf32 elements are the top 19 bits of their words.
  2. Terms: each product a_k b_k (times its block's scales sa sb), exact, with alignment
     exponent A_a + A_b (+ A_sa + A_sb) (`align: fields`); for `unit` > 1 (the FP4 kinds)
     the exact sum of each `unit` consecutive products times their scales, with alignment
     exponent A_sa + A_sb (`align: scales`); a product or unit none of whose products times
     its scales is nonzero is no term; and the accumulator, with its own alignment exponent
     (`acc: in`).
  3. emax = the largest alignment exponent of the terms. Every term is truncated toward
     zero (`trunc: rz`) to a multiple of 2^(emax - frac); the truncated terms are added
     exactly.
  4. The sum is rounded once (`round`: rz or rne) to the D format. Zero results are +0; a
     subnormal result is kept; a rounded magnitude of 2^(emax_fmt + 1) or more is Inf.
Products are grouped `group` at a time in K order; a group smaller than K rounds to the D
format before the next group starts. Variants the measurements rule out (the neighbours of
test_gpu_mma_numerics.py): `group` K/2 or K/4, `acc: out` (the products' sum rounded, then
added to the accumulator), `trunc: rd` (toward minus infinity), `align: value` (the leading
bit of the exact product) and `align: inputs` (of the operands, not their fields),
`acc_align: value` (a subnormal accumulator at its leading bit) and `zero_acc: aligns` (a
zero accumulator taking part in the alignment at 1 - bias).
Special values: a NaN operand, accumulator or scale, Inf * 0 and Inf - Inf give the NaN
word (`nan`); otherwise an infinite product or accumulator gives that infinity.
"""

from fractions import Fraction
from functools import lru_cache

# name: (exponent bits, mantissa bits, bias, specials, signed). specials: "ieee" (the
# all-ones exponent is Inf / NaN), "fn" (only the all-ones code is NaN; no Inf), "none"
# (every code finite), "e8m0" (2^(code - 127); 0xff is NaN).
FORMATS = {
    "f32": (8, 23, 127, "ieee", True),
    "f16": (5, 10, 15, "ieee", True),
    "bf16": (8, 7, 127, "ieee", True),
    "tf32": (8, 10, 127, "ieee", True),
    "e4m3": (4, 3, 7, "fn", True),
    "e5m2": (5, 2, 15, "ieee", True),
    "e2m3": (2, 3, 1, "none", True),
    "e3m2": (3, 2, 3, "none", True),
    "e2m1": (2, 1, 1, "none", True),
    "ue4m3": (4, 3, 7, "fn", False),
    "ue8m0": (8, 0, 127, "e8m0", False),
}
# Element bits in memory (tf32 occupies a 32-bit word).
BITS = {
    "f32": 32, "tf32": 32, "f16": 16, "bf16": 16, "e4m3": 8, "e5m2": 8, "e2m3": 6,
    "e3m2": 6, "e2m1": 4, "ue4m3": 8, "ue8m0": 8, "s8": 8, "u8": 8, "s32": 32,
}  # fmt: skip

NAN, INF, NUM = 0, 1, 2

# The measured rule of a floating-point kind, before the table's per-kind entries.
DEFAULTS = {
    "k": None,
    "unit": 1,
    "frac": 25,
    "align": "fields",
    "acc": "in",
    "trunc": "rz",
    "round": "rz",
    "nan": 0x7FFFFFFF,
    "vec": None,
    "scale": None,
    # variants the measurements rule out (module docstring)
    "acc_align": "fields",
    "zero_acc": "none",
}


@lru_cache(maxsize=1 << 16)
def decode(fmt: str, code: int) -> tuple:
    """(class, sign, M, A, mb) of one element code: value (-1)^sign M 2^(A - mb) for NUM;
    A is the exponent field's (1 - bias for subnormals and zero)."""
    eb, mb, bias, sp, signed = FORMATS[fmt]
    if fmt == "tf32":
        code = (code & 0xFFFFFFFF) >> 13
    if sp == "e8m0":
        return (NAN, 0, 0, 0, 0) if code == 0xFF else (NUM, 0, 1, code - 127, 0)
    s = (code >> (eb + mb)) & 1 if signed else 0
    e = (code >> mb) & ((1 << eb) - 1)
    m = code & ((1 << mb) - 1)
    if sp == "ieee" and e == (1 << eb) - 1:
        return (INF if m == 0 else NAN, s, 0, 0, mb)
    if sp == "fn" and e == (1 << eb) - 1 and m == (1 << mb) - 1:
        return (NAN, s, 0, 0, mb)
    if e == 0:
        return (NUM, s, m, 1 - bias, mb)
    return (NUM, s, m | (1 << mb), e - bias, mb)


def value(fmt: str, code: int) -> Fraction | float:
    """The exact value of a code (float('nan') / +-inf for the special ones)."""
    if fmt in ("s8", "u8", "s32"):
        n = 1 << BITS[fmt]
        return Fraction(code - n if fmt != "u8" and code >= n // 2 else code)
    cls, s, m, a, mb = decode(fmt, code)
    if cls == NAN:
        return float("nan")
    if cls == INF:
        return float("-inf") if s else float("inf")
    v = Fraction(m) * Fraction(2) ** (a - mb)
    return -v if s else v


def encode(fmt: str, sign: int, mag: int, q: int, mode: str = "rne") -> int:
    """The code of (-1)^sign mag 2^q (mag >= 0) in float format fmt, rounded with mode
    (rz / rne; rne overflows to Inf, rz to Inf from 2^(emax + 1) on: the tensor core's
    rule). A zero result is +0."""
    eb, mb, bias, _, _ = FORMATS[fmt]
    emin, emaxf = 1 - bias, (1 << eb) - 2 - bias
    inf = ((1 << eb) - 1) << mb | sign << (eb + mb)
    if mag == 0:
        return 0
    e = q + mag.bit_length() - 1
    if e > emaxf:
        return inf
    lsb = max(e, emin) - mb
    sh = lsb - q
    if sh <= 0:
        m = mag << -sh
    else:
        m, rem = mag >> sh, mag & ((1 << sh) - 1)
        half = 1 << (sh - 1)
        if mode == "rne" and (rem > half or (rem == half and m & 1)):
            m += 1
        elif mode not in ("rz", "rne"):
            raise ValueError(f"rounding mode {mode}")
    if m == 0:
        return 0
    if m >> (mb + 1):  # rounding carried into the next binade
        m >>= 1
        lsb += 1
    if m >> mb:
        ef = lsb + mb + bias
        if ef > (1 << eb) - 2:
            return inf
        return sign << (eb + mb) | ef << mb | (m & ((1 << mb) - 1))
    return sign << (eb + mb) | m  # subnormal


def nan_word(rule: dict) -> int:
    return rule["nan"] if rule["d"] == "f32" else rule.get("nan16", 0x7FFF)


def _special(rule: dict, prods: list, acc, scales_nan: bool) -> int | None:
    """The D word of a step with a NaN, or an infinite product or accumulator; None if
    every term is finite."""
    if scales_nan:
        return nan_word(rule)
    infs = set()
    for x, y in prods:
        if x[0] == NAN or y[0] == NAN:
            return nan_word(rule)
        if x[0] == INF or y[0] == INF:
            other = y if x[0] == INF else x
            if other[0] == NUM and other[2] == 0:
                return nan_word(rule)  # Inf * 0
            infs.add(x[1] ^ y[1])
    if acc is not None:
        if acc[0] == NAN:
            return nan_word(rule)
        if acc[0] == INF:
            infs.add(acc[1])
    if not infs:
        return None
    if len(infs) == 2:
        return nan_word(rule)  # Inf - Inf
    eb, mb = FORMATS[rule["d"]][:2]
    return infs.pop() << (eb + mb) | ((1 << eb) - 1) << mb


def _lead(x: tuple) -> int:
    """The exponent of the leading bit of a nonzero NUM (`align: value`)."""
    return x[3] - x[4] + x[2].bit_length() - 1


def _terms(rule: dict, A: list, B: list, SA: list, SB: list) -> list:
    """[(sign, mag, q, align)]: the exact terms of the products (value (-1)^sign mag 2^q)
    with their alignment exponents: every nonzero scaled product (`unit` 1), or the exact
    sum of each unit of `unit` products with a nonzero scaled product (a live unit, also
    when its sum cancels to 0; a zero ue4m3 scale makes its units dead)."""
    unit, vec, out = rule["unit"], rule["vec"], []
    for u in range(0, len(A), unit):
        parts = []
        for k in range(u, u + unit):
            x, y = A[k], B[k]
            mag, q = x[2] * y[2], x[3] - x[4] + y[3] - y[4]
            al = _lead(x) + _lead(y) if rule["align"] == "inputs" else x[3] + y[3]
            if vec:
                sa, sb = SA[k // vec], SB[k // vec]
                mag, q = mag * sa[2] * sb[2], q + sa[3] - sa[4] + sb[3] - sb[4]
                al += sa[3] + sb[3]
            if mag == 0:  # a zero operand or a zero (ue4m3) scale: no term
                continue
            if rule["align"] == "value":  # the leading bit of the exact product
                al = q + mag.bit_length() - 1
            parts.append((x[1] ^ y[1], mag, q, al))
        if unit == 1 or not parts:
            out += parts
            continue
        q0 = min(p[2] for p in parts)
        tot = sum((-m if s else m) << (q - q0) for s, m, q, _ in parts)
        al = max(p[3] for p in parts)
        if vec and rule["align"] == "scales":
            sa, sb = SA[u // vec], SB[u // vec]
            al = sa[3] + sb[3]
        out.append((int(tot < 0), abs(tot), q0, al))
    return out


def _sum(rule: dict, terms: list, acc) -> tuple[int, int, int]:
    """(sign, mag, q) of the terms and the accumulator (a NUM or None) aligned to the
    largest alignment exponent, truncated `frac` bits below it and added exactly."""
    t = list(terms)
    lead = rule["align"] in ("value", "inputs") or rule["acc_align"] == "value"
    if acc is not None and acc[2]:
        t.append((acc[1], acc[2], acc[3] - acc[4], _lead(acc) if lead else acc[3]))
    elif acc is not None and rule["zero_acc"] == "aligns":  # a zero term at 1 - bias
        t.append((0, 0, acc[3], acc[3]))
    if not t:
        return 0, 0, 0
    q = max(x[3] for x in t) - rule["frac"]
    total = 0
    for sign, mag, mq, _ in t:
        if mq >= q:
            v = mag << (mq - q)
        elif rule["trunc"] == "rz" or not sign:
            v = mag >> (q - mq)
        else:  # "rd": two's complement truncation, toward -inf
            v = -((-mag) >> (q - mq))
        total += -v if sign else v
    return int(total < 0), abs(total), q


def _check_shape(rule: dict, a: list, b: list, sfa, sfb) -> None:
    """ValueError unless a and b hold the rule's K elements and sfa and sfb one scale per
    `vec` of them (none without block scaling)."""
    k, vec = rule["k"], rule["vec"]
    if len(a) != k or len(b) != k:
        raise ValueError(f"{len(a)} x {len(b)} elements for K = {k}")
    want = k // vec if vec else 0
    if len(sfa) != want or len(sfb) != want:
        raise ValueError(f"{len(sfa)} / {len(sfb)} scales for K = {k}, {vec} per scale")
    if vec and (rule.get("group") or k) < k:
        raise ValueError("scale blocks with groups smaller than K")


def _add_out(rule: dict, terms: list, cur: tuple) -> int:
    """The `acc: out` variant: the group's terms aligned alone and rounded, then added to
    the accumulator cur exactly and rounded."""
    s, m, q = _sum(rule, terms, None)
    cq = cur[3] - cur[4]
    lo = min(q, cq)
    tot = ((-m if s else m) << (q - lo)) + (
        (-cur[2] if cur[1] else cur[2]) << (cq - lo)
    )
    return encode(rule["d"], int(tot < 0), abs(tot), lo, rule["round"])


def step(rule: dict, a: list, b: list, c, sfa=(), sfb=()) -> int:
    """The D word of one tcgen05.mma output element (module docstring); ValueError unless
    a and b hold the rule's K elements and sfa and sfb one scale per `vec` of them."""
    _check_shape(rule, a, b, sfa, sfb)
    if rule["d"] == "s32":
        return _step_int(rule, a, b, c)
    A = [decode(rule["a"], x) for x in a]
    B = [decode(rule["b"], x) for x in b]
    SA = [decode(rule["scale"], x) for x in sfa]
    SB = [decode(rule["scale"], x) for x in sfb]
    acc = decode(rule["d"], c) if c is not None else None
    sp = _special(rule, list(zip(A, B)), acc, any(x[0] == NAN for x in SA + SB))
    if sp is not None:
        return sp
    g, word = rule.get("group") or len(A), c
    for k0 in range(0, len(A), g):
        terms = _terms(rule, A[k0 : k0 + g], B[k0 : k0 + g], SA, SB)
        cur = decode(rule["d"], word) if word is not None else None
        if rule["acc"] == "out" and cur is not None and cur[2]:
            word = _add_out(rule, terms, cur)
        else:
            s, m, q = _sum(rule, terms, cur)
            word = encode(rule["d"], s, m, q, rule["round"])
    return word


def _step_int(rule: dict, a: list, b: list, c) -> int:
    """kind::i8: C + sum a_k b_k in exact integers, then wrapped (or, with the idesc
    saturate bit, `sat`, clamped) to s32."""
    sa, sb = rule["a"] == "s8", rule["b"] == "s8"
    tot = 0 if c is None else (c - (1 << 32) if c & 0x80000000 else c)
    for x, y in zip(a, b):
        tot += (x - 256 if sa and x & 0x80 else x) * (y - 256 if sb and y & 0x80 else y)
    if rule.get("sat"):
        tot = max(-(1 << 31), min((1 << 31) - 1, tot))
    return tot & 0xFFFFFFFF


def rule(contract: dict, a: str, b: str, d: str, scale: str | None = None,
         vec: int | None = None, sat: bool = False) -> dict:  # fmt: skip
    """The model rule of one configuration from its contract, the rule
    numeric_contracts.mma_contract gives for it (with the table's `special`): A, B and D
    formats a, b and d, a block-scaled kind's scale format and elements per scale, and
    kind::i8's saturate bit."""
    out = dict(DEFAULTS)
    out.update({k: int(contract["special"][k], 16) for k in ("nan", "nan16")})
    out.update({k: v for k, v in contract.items() if k in DEFAULTS or k == "group"})
    out.update(a=a, b=b, d=d, vec=vec, scale=scale, sat=sat)
    if isinstance(out["round"], dict):
        out["round"] = out["round"][d]
    return out


def chain(rule: dict, steps: list, c=None) -> int:
    """D after accumulating MMAs: steps = [(a, b, sfa, sfb, enable_input_d)] in issue
    order; c the initial accumulator word (ignored by a step without enable_input_d)."""
    word = c
    for a, b, sfa, sfb, en in steps:
        word = step(rule, a, b, word if en else None, sfa, sfb)
    if word is None:
        raise ValueError("no MMA and no accumulator")
    return word
