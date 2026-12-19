# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""The measured hardware numeric contracts of PTX's approximate instructions
(references/numerics_contracts.md): numeric_contracts.json, keyed by (instruction,
target, ptxas version), measured on every input by tests/ptx/test_gpu_numerics.py and
checked for consistency by tests/ptx/test_numeric_contracts.py.

    contract("ex2.approx.ftz.f32", "sm_100a", "13.4.92")

is the entry of the instruction measured for that compiler (its version string, as
tma.tkinfo_version or `ptxas --version` gives it, with default ptxas options) and PTX
target, or None where that pair was not measured: a spec that needs the contract is then
undecided, as the TMA issuing rules outside tma.ISSUE_PTXAS. Only an arch-specific
target (`sm_100a`, `sm_103a`) names the chip the code runs on: code for `sm_100` or
`sm_100f` may run on a later chip, whose results can differ, so those get None.
"""

import copy
import json
import math
import struct
from pathlib import Path

TABLE = Path(__file__).with_name("numeric_contracts.json")

# The instructions of the table: f32 instruction -> its exact function; 16-bit instruction
# -> (function, format); x2 form -> its scalar form (each lane is the scalar instruction).
F32 = {
    "ex2.approx.f32": "exp2",
    "ex2.approx.ftz.f32": "exp2",
    "lg2.approx.f32": "log2",
    "lg2.approx.ftz.f32": "log2",
    "rcp.approx.f32": "rcp",
    "rcp.approx.ftz.f32": "rcp",
    "rsqrt.approx.f32": "rsqrt",
    "rsqrt.approx.ftz.f32": "rsqrt",
    "sqrt.approx.f32": "sqrt",
    "sqrt.approx.ftz.f32": "sqrt",
    "tanh.approx.f32": "tanh",
    "sin.approx.ftz.f32": "sin",
    "cos.approx.ftz.f32": "cos",
}
H16 = {
    "ex2.approx.f16": ("exp2", "f16"),
    "ex2.approx.ftz.bf16": ("exp2", "bf16"),
    "tanh.approx.f16": ("tanh", "f16"),
    "tanh.approx.bf16": ("tanh", "bf16"),
}
X2 = {
    "ex2.approx.f16x2": "ex2.approx.f16",
    "ex2.approx.ftz.bf16x2": "ex2.approx.ftz.bf16",
    "tanh.approx.f16x2": "tanh.approx.f16",
    "tanh.approx.bf16x2": "tanh.approx.bf16",
}
TARGETS = ("sm_100a", "sm_103a")
METRICS = ("ulp", "rel", "abs", "steps")
CLAIMS = METRICS + ("faithful", "eq", "range")
MONOTONE = ("increasing", "decreasing")
SYMMETRY = ("odd", "even")
# |x| beyond which the measurement has no reference of sin and cos: their metric and
# faithful rules stay within it.
TRIG_MAX = 2.0**20
_table: dict | None = None


def table() -> dict:
    """The table (shared: do not modify)."""
    global _table
    if _table is None:
        _table = json.loads(TABLE.read_text())
    return _table


def contract(op: str, target: str, ptxas: str | None) -> dict | None:
    """A copy of the table's entry of instruction op for (target, ptxas), or None; for an
    x2 form, its scalar form's entry (each lane's contract)."""
    for entry in table()["ops"].get(op, ()):
        if [target, ptxas] in entry["on"]:
            if "same_as" in entry:
                return contract(entry["same_as"], target, ptxas)
            return copy.deepcopy(entry)
    return None


def number(v: str) -> float:
    """A table number: a C99 hex float, "inf" or "-inf"."""
    return float(v) if v in ("inf", "-inf") else float.fromhex(v)


def order_key(v: float) -> tuple:
    """The IEEE total order of non-NaN values (-0 before +0)."""
    return (v, math.copysign(1.0, v))


def exact(fmt: str, v: float) -> bool:
    """Whether v is a value of format fmt (f32, f16, bf16)."""
    if math.isnan(v):
        return False
    try:
        if fmt == "f16":
            return struct.unpack("<e", struct.pack("<e", v))[0] == v
        b = struct.unpack("<I", struct.pack("<f", v))[0]
    except OverflowError:
        return False
    f = struct.unpack(
        "<f", struct.pack("<I", b & (0xFFFF0000 if fmt == "bf16" else 0xFFFFFFFF))
    )[0]
    return f == v


def _values(fmt: str, vs) -> list:
    """The table numbers vs as values of fmt; ValueError if one is not."""
    out = [number(v) for v in vs]
    if not all(exact(fmt, v) for v in out):
        raise ValueError(f"{vs}: not all {fmt} values")
    return out


def _parse(fmt: str, rule: dict, k: str) -> tuple:
    """(lo, hi) of the rule's domain (NaN, NaN for "nan"); ValueError, TypeError or
    KeyError where a number of the rule is malformed or not a value of fmt."""
    dom = rule["x"]
    lo, hi = (math.nan, math.nan) if dom == "nan" else _values(fmt, dom)
    if k == "range":
        _values(fmt, rule["range"])
    if k == "eq" and rule["eq"] not in ("nan", "x"):
        _values(fmt, [rule["eq"]])
    if k in ("ulp", "rel", "abs"):
        number(rule[k])
        number(rule.get("max", "0x0p+0"))
    if k == "steps" and not all(type(rule.get(n, 0)) is int for n in (k, "max")):
        raise TypeError("steps and its max are integers")
    if k == "faithful" and rule[k] is not True:
        raise ValueError("faithful is true")
    return lo, hi


def _domain_problems(where: str, k: str, lo: float, hi: float, entry: dict) -> list:
    out = []
    if order_key(lo) > order_key(hi):
        out.append(f"{where}: empty domain")
    if entry.get("symmetry") and order_key(lo) < order_key(0.0):
        out.append(f"{where}: below +0 in a {entry['symmetry']} instruction")
    trig = entry.get("fn") in ("sin", "cos") and k in METRICS + ("faithful",)
    if trig and max(abs(lo), abs(hi)) > TRIG_MAX:
        out.append(f"{where}: beyond the sin / cos reference (|x| <= 2^20)")
    return out


def _max_problems(where: str, k: str, rule: dict) -> list:
    if k not in METRICS:
        return [f"{where}: a max on a {k} rule"] if "max" in rule else []
    if "max" not in rule:
        return [f"{where}: no measured max"]
    m, bound = (
        (rule["max"], rule[k])
        if k == "steps"
        else (number(rule["max"]), number(rule[k]))
    )
    return (
        [] if m <= bound else [f"{where}: max {rule['max']} above the bound {rule[k]}"]
    )


def _rule_problems(where: str, rule: dict, entry: dict) -> list:
    claims = [k for k in CLAIMS if k in rule]
    if len(claims) != 1 or set(rule) - set(CLAIMS) - {"x", "max"}:
        return [f"{where}: one claim of {CLAIMS} needed, has {sorted(rule)}"]
    (k,) = claims
    try:
        lo, hi = _parse(entry.get("format", "f32"), rule, k)
    except (ValueError, TypeError, KeyError) as e:
        return [f"{where}: {e!r}"]
    out = [] if math.isnan(lo) else _domain_problems(where, k, lo, hi, entry)
    return out + _max_problems(where, k, rule)


def _entry_problems(op: str, j: int, e: dict) -> list:
    where = f"{op} entry {j}"
    out = []
    if op in X2:
        if e.get("same_as") != X2[op] or set(e) != {"on", "same_as"}:
            out.append(f"{where}: an x2 entry is {{on, same_as: {X2[op]}}}")
        return out
    fn, fmt = (F32[op], "f32") if op in F32 else H16[op]
    if e.get("fn") != fn or e.get("format") != fmt:
        out.append(
            f"{where}: fn / format {e.get('fn')} / {e.get('format')}, not {fn} / {fmt}"
        )
    if e.get("monotone") not in (None,) + MONOTONE:
        out.append(f"{where}: monotone {e['monotone']!r} not in {MONOTONE}")
    if e.get("symmetry") not in (None,) + SYMMETRY:
        out.append(f"{where}: symmetry {e['symmetry']!r} not in {SYMMETRY}")
    need = {"on", "fn", "format", "fingerprint", "rules"}
    known = need | {"monotone", "symmetry"}
    if not need <= set(e) <= known or not isinstance(e.get("fingerprint"), str):
        out.append(
            f"{where}: keys {sorted(e)} ({sorted(need)}, maybe monotone, symmetry)"
        )
    for i, rule in enumerate(e.get("rules", [])):
        out += _rule_problems(f"{where} rule {i}", rule, e)
    return out


def check_table(t: dict) -> list:
    """What makes table t inconsistent (empty: none): instructions, keys, claims, bounds
    against maxima, domains, (instruction, pair) named twice, x2 forms on pairs their
    scalar form lacks."""
    out = []
    ops = set(F32) | set(H16) | set(X2)
    if set(t["ops"]) != ops:
        out.append(
            f"instructions {sorted(set(t['ops']) ^ ops)}: not in both the table and F32 / H16 / X2"
        )
    pairs = {}
    for op, entries in t["ops"].items():
        if op not in ops:
            continue
        seen = set()
        for j, e in enumerate(entries):
            out += _entry_problems(op, j, e)
            for p in e.get("on", []):
                if len(p) != 2 or p[0] not in TARGETS or not isinstance(p[1], str):
                    out.append(
                        f"{op} entry {j}: pair {p} (target in {TARGETS}, version)"
                    )
                if tuple(p) in seen:
                    out.append(f"{op}: {p} in two entries")
                seen.add(tuple(p))
        pairs[op] = seen
    for op, scalar in X2.items():
        if pairs.get(op, set()) - pairs.get(scalar, set()):
            out.append(
                f"{op}: pairs {sorted(pairs[op] - pairs.get(scalar, set()))} without {scalar}"
            )
    return out


# ------------------------------------------------------------------------ tcgen05.mma
# The tensor-core MMA contracts (references/numerics_contracts.md, "Tensor-core MMA"): per
# kind and formats a rule of the bit-exact model tests/ptx/mma_model.py, keyed like the
# table above by `[target, ptxas]` pairs, measured by tests/ptx/test_gpu_mma_numerics.py.
MMA_TABLE = Path(__file__).with_name("numeric_contracts_mma.json")
# kind -> (A and B formats, D formats, K, (scale format, elements per scale) pairs)
_F8F6F4 = ("e4m3", "e5m2", "e2m3", "e3m2", "e2m1")
MMA_KINDS = {
    "f16": (("f16", "bf16"), ("f32", "f16"), 16, ()),
    "tf32": (("tf32",), ("f32",), 8, ()),
    "f8f6f4": (_F8F6F4, ("f32", "f16"), 32, ()),
    "i8": (("s8", "u8"), ("s32",), 32, ()),
    "mxf8f6f4": (_F8F6F4, ("f32",), 32, (("ue8m0", 32),)),
    "mxf4": (("e2m1",), ("f32",), 64, (("ue8m0", 32),)),
    "mxf4nvf4": (
        ("e2m1",),
        ("f32",),
        64,
        (("ue8m0", 32), ("ue8m0", 16), ("ue4m3", 16)),
    ),
}
# The instruction's form, beyond kind, formats and shape: the keys of the table's `scope`
# (references/numerics_contracts.md, "Tensor-core MMA", "Table format").
MMA_FORM = ("cta_group", "a_from", "a_major", "b_major", "a_swizzle", "b_swizzle", "sparse",
            "ws", "a_negate", "b_negate", "ashift", "scale_input_d", "collector",
            "disable_output_lane", "a_sf_id", "b_sf_id")  # fmt: skip
_mma_table: dict | None = None


def mma_table() -> dict:
    """The tcgen05.mma table (shared: do not modify)."""
    global _mma_table
    if _mma_table is None:
        _mma_table = json.loads(MMA_TABLE.read_text())
    return _mma_table


def _in_scope(value, allowed: list) -> bool:
    """Whether value is one of allowed, of the same type (True is not 1, 0 is not False)."""
    return any(type(value) is type(x) and value == x for x in allowed)


def _mma_unsupported(t: dict, kind: str, a: str, b: str, d: str, target: str) -> bool:
    return any(
        u["kind"] == kind and target in u["targets"]
        and all(u.get(key, v) == v for key, v in (("a", a), ("b", b), ("d", d)))
        for u in t["unsupported"]
    )  # fmt: skip


def mma_contract(kind: str, a: str, b: str, d: str, target: str, ptxas: str | None, *,
                 k: int, m: int, n: int, form: dict, scale: str | None = None,
                 vec: int | None = None) -> dict | None:  # fmt: skip
    """The rule of one tcgen05.mma configuration on (target, ptxas): kind the PTX `.kind`
    (e.g. "mxf4nvf4"), a, b and d the A, B and D formats, k, m and n the shape, scale and
    vec a block-scaled kind's scale format and elements per scale, form the instruction's
    form: a value for each key of MMA_FORM (the table's `scope` lists the values measured,
    "Table format" in references/numerics_contracts.md says what each means). A copy of the
    table's rule with the table's `special`, or None for anything not measured: a pair not
    in the rule's `on` (as for `contract`, a plain or family target has none), a shape,
    scale or form outside the rule and the table's `scope` (a form value matches only a
    scope value of its own type), or a form that is no instruction (`unsupported`).
    ValueError if form lacks a key of MMA_FORM or has another."""
    t = mma_table()
    if set(form) != set(MMA_FORM):
        raise ValueError(f"form keys {sorted(form)}, not {sorted(MMA_FORM)}")
    if not all(_in_scope(form[key], t["scope"][key]) for key in MMA_FORM):
        return None
    if _mma_unsupported(t, kind, a, b, d, target):
        return None
    for rule in t["rules"]:
        fmts = a in rule["a"] and b in rule["b"] and d in rule["d"]
        if rule["kind"] != kind or not fmts or [target, ptxas] not in rule["on"]:
            continue
        scales = [list(p) for p in rule.get("scales", [])]
        sv = [scale, vec] in scales if scales else (scale, vec) == (None, None)
        if rule["k"] == k and m in rule["m"] and n in rule["n"] and sv:
            return dict(copy.deepcopy(rule), special=copy.deepcopy(t["special"]))
        return None
    return None


def _mma_format_problems(where: str, r: dict) -> list:
    ab, ds, k, scales = MMA_KINDS[r["kind"]]
    out = [f"{where}: k {r.get('k')}, not {k}"] if r.get("k") != k else []
    for key, allowed in (("a", ab), ("b", ab), ("d", ds)):
        vals = r.get(key, [])
        if not vals or set(vals) - set(allowed):
            out.append(f"{where}: {key} {vals} (some of {list(allowed)})")
    got = {tuple(p) for p in r.get("scales", [])}
    if bool(got) != bool(scales) or got - set(scales):
        out.append(f"{where}: scales {sorted(got)} (some of {list(scales)})")
    if not r.get("m") or set(r["m"]) - {64, 128} or not r.get("n"):
        out.append(f"{where}: m {r.get('m')} (64, 128), n {r.get('n')}")
    elif any(x % 8 or not 8 <= x <= 256 for x in r["n"]):
        out.append(f"{where}: n {r['n']} (multiples of 8 from 8 to 256)")
    return out


def _mma_float_problems(where: str, r: dict) -> list:
    if r["kind"] == "i8":
        return [] if "int" in r else [f"{where}: kind::i8 without its `int` rule"]
    need = ("group", "frac", "align", "acc", "trunc", "round")
    if any(x not in r for x in need):
        return [f"{where}: needs {list(need)}, has {sorted(r)}"]
    rnd = (
        r["round"]
        if isinstance(r["round"], dict)
        else dict.fromkeys(r["d"], r["round"])
    )
    out = []
    if set(rnd) != set(r["d"]) or set(rnd.values()) - {"rz", "rne"}:
        out.append(f"{where}: round {r['round']} (rz or rne for each of {r['d']})")
    scaled = r["align"] == "scales"
    if r["align"] not in ("fields", "scales") or scaled != (r.get("unit", 1) > 1):
        out.append(f"{where}: align {r['align']} with unit {r.get('unit', 1)}")
    if (r["acc"], r["trunc"]) != ("in", "rz") or r["group"] != r["k"]:
        out.append(
            f"{where}: acc / trunc / group {r['acc']} / {r['trunc']} / {r['group']}"
        )
    if not isinstance(r["frac"], int) or r["frac"] < 1:
        out.append(f"{where}: frac {r['frac']!r}")
    return out


def _mma_pair_problems(where: str, j: int, r: dict, seen: dict, t: dict) -> list:
    out = []
    for p in r.get("on", []):
        if len(p) != 2 or p[0] not in TARGETS or not isinstance(p[1], str):
            out.append(f"{where}: pair {p} (target in {TARGETS}, version)")
            continue
        for a, b, d in ((a, b, d) for a in r["a"] for b in r["b"] for d in r["d"]):
            cfg = (r["kind"], a, b, d)
            if seen.setdefault((cfg, tuple(p)), j) != j:
                out.append(
                    f"{where}: {cfg} on {p} also in rule {seen[(cfg, tuple(p))]}"
                )
            if _mma_unsupported(t, r["kind"], a, b, d, p[0]):
                out.append(f"{where}: {cfg} on {p} is unsupported")
    return out


def check_mma_table(t: dict) -> list:
    """What makes the tcgen05.mma table t inconsistent (empty: none): the scope's keys,
    kinds, formats, shapes and scales, the model's parameters, pairs (target in TARGETS), a
    configuration and pair in two rules or unsupported, the special-value words."""
    out = []
    if set(t["scope"]) != set(MMA_FORM) or not all(t["scope"].values()):
        out.append(f"scope: a list of values for each of {list(MMA_FORM)}")
    try:
        [int(t["special"][w], 16) for w in ("nan", "nan16")]
    except (KeyError, ValueError):
        out.append("special: the nan and nan16 words")
    seen: dict = {}
    for j, r in enumerate(t["rules"]):
        where = f"rule {j} ({r.get('kind')})"
        if r.get("kind") not in MMA_KINDS:
            out.append(f"{where}: kind not in {sorted(MMA_KINDS)}")
            continue
        out += _mma_format_problems(where, r) + _mma_float_problems(where, r)
        out += _mma_pair_problems(where, j, r, seen, t)
    return out
