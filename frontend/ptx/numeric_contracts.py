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
    if k == "steps" and not all(isinstance(rule.get(n, 0), int) for n in (k, "max")):
        raise TypeError("steps and its max are integers")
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
        if (
            e.get("same_as") != X2[op]
            or set(e) - {"on", "same_as", "rules"}
            or e.get("rules")
        ):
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
    known = {"on", "fn", "format", "fingerprint", "monotone", "symmetry", "rules"}
    if set(e) - known or not isinstance(e.get("fingerprint"), str):
        out.append(
            f"{where}: keys {sorted(e)} (a fingerprint and {sorted(known)} only)"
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
