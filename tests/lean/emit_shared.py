# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""emit_lean.py's shared terms (run by run_all.sh): an Expr whose Lean text is longer than
SHARE_MIN is one `def sx<n>`, emitted before its first use and named at every use; emits from
several threads at once (scripts/lkv.py checks KIRs in a thread pool) equal the serial ones.
Deep expressions: a gload whose offsets are an add chain far deeper than Python's default
recursion limit validates (frontend/kir.py) and emits, also in a worker thread, and the
explicit-stack emission gives the text of a plain recursive one. A V KIR (KIR change 52) whose
value expression is that deep validates and emits too, as Lean terms and as data, and its equal
long value expressions name one shared term.

    python3 -I tests/lean/emit_shared.py      exit 0 iff every check passes
"""

import concurrent.futures
import copy
import json
import os
import re
import sys
import threading

HERE = os.path.dirname(os.path.abspath(__file__))
sys.dont_write_bytecode = True
sys.path.insert(0, os.path.join(HERE, "..", "..", "frontend"))
import emit_data  # noqa: E402
import emit_lean  # noqa: E402
import kir  # noqa: E402


def fixture(name):
    with open(os.path.join(HERE, f"{name}.kir.json")) as f:
        return json.load(f)


def big(depth):
    """add(...add(n, 1)..., depth), whose text is longer than SHARE_MIN."""
    e = {"e": "var", "w": 32, "name": "n"}
    for i in range(depth):
        e = {
            "e": "bin",
            "w": 32,
            "o": "add",
            "a": e,
            "b": {"e": "const", "w": 32, "v": i + 1},
        }
    return e


def deep_offsets(depth):
    """A TExpr range + 0 + 0 ... (depth adds) plus the splat of a scalar chain N - N + N - N
    ... of the same depth (masked_overflow's param N; every value stays small)."""
    t = {"t": "range", "start": 0, "end": 4, "shape": [4], "w": 32}
    for _ in range(depth):
        t = {"t": "bin", "o": "add", "a": t, "shape": [4], "w": 32,
             "b": {"t": "full", "v": 0, "shape": [4], "w": 32}}  # fmt: skip
    e = {"e": "const", "v": 0, "w": 32}
    for i in range(depth):
        e = {"e": "bin", "o": "sub" if i % 2 else "add", "a": e, "w": 32,
             "b": {"e": "var", "name": "N", "w": 32}}  # fmt: skip
    return {"t": "bin", "o": "add", "a": t, "shape": [4], "w": 32,
            "b": {"t": "splat", "a": e, "shape": [4], "w": 32}}  # fmt: skip


def reference(n):
    """The Lean text of an Expr or TExpr by plain recursion (emit_lean before its explicit stack),
    shared terms through emit_lean._shared."""

    def go(n):
        if "e" in n:
            k, w = n["e"], str(n["w"])
            if k == "const":
                return emit_lean._shared(
                    emit_lean.ctor("const", emit_lean.lint(n["v"]), w), "KV.Expr"
                )
            if k == "var":
                return emit_lean._shared(
                    emit_lean.ctor("var", emit_lean.lstr(n["name"]), w), "KV.Expr"
                )
            a, b = go(n["a"]), go(n["b"])
            return emit_lean._shared(
                emit_lean.ctor("bin", "." + n["o"], a, b, w, emit_lean.laddr(False)),
                "KV.Expr",
            )
        k, shape, w = n["t"], emit_lean.llist(map(str, n["shape"])), str(n["w"])
        if k == "range":
            text = emit_lean.ctor(
                "range", emit_lean.lint(n["start"]), emit_lean.lint(n["end"]), shape, w
            )
        elif k == "full":
            text = emit_lean.ctor("full", emit_lean.lint(n["v"]), shape, w)
        elif k == "splat":
            text = emit_lean.ctor("splat", go(n["a"]), shape, w)
        else:
            a, b = go(n["a"]), go(n["b"])
            text = emit_lean.ctor(
                "bin", "." + n["o"], a, b, shape, w, emit_lean.laddr(False)
            )
        return emit_lean._shared(text, "KV.TExpr")

    limit = sys.getrecursionlimit()
    sys.setrecursionlimit(max(limit, 100000))
    return go(n)


def check_deep(bad):
    # the emission alone, at the default recursion limit (nothing raised it yet)
    try:
        emit_lean.texpr(deep_offsets(20000))
    except RecursionError:
        bad.append("a depth-20000 TExpr does not emit at the default recursion limit")
    k = fixture("masked_overflow")
    for depth in (3000, 20000):
        x = copy.deepcopy(k)
        x["roles"][0]["body"] = [{"op": "event", "ev": "gload", "loc": "deep.py:1", "tensor": "x",
                                  "offsets": deep_offsets(depth), "mask": None}]  # fmt: skip

        def check(x=x):  # what scripts/lkv.py does per KIR, in a worker thread as there
            return kir.validate(x), emit_lean.emit(x, "deep")

        try:
            with concurrent.futures.ThreadPoolExecutor(1) as pool:
                errors, text = pool.submit(check).result()
        except RecursionError:
            bad.append(
                f"a depth-{depth} offset does not validate and emit (RecursionError)"
            )
            continue
        if errors:
            bad.append(f"the depth-{depth} KIR is invalid: {errors[0][-200:]}")
        if "gload" not in text:
            bad.append(f"the depth-{depth} gload is missing from the Lean text")
    # the explicit stack gives the recursive emission's text (shared definitions included)
    t = deep_offsets(600)
    emit_lean._SHARED.stack = [emit_lean.Shared(type("C", (), {"pending": []})())]
    try:
        got, ref_defs = (
            emit_lean.texpr(t),
            list(emit_lean._SHARED.stack[-1].chunks.pending),
        )
        emit_lean._SHARED.stack = [emit_lean.Shared(type("C", (), {"pending": []})())]
        want, defs = reference(t), list(emit_lean._SHARED.stack[-1].chunks.pending)
    finally:
        emit_lean._SHARED.stack = []
    if (got, ref_defs) != (want, defs):
        bad.append("the explicit-stack emission differs from the recursive one")


def deep_values(depth):
    """A V KIR (KIR change 52) of two vlets of add(...add(a, 1.0)..., 1.0), `depth` adds of
    f32 values."""
    one = {"e": "const", "v": 1, "w": 32}
    v = {"x": "var", "name": "a", "fmt": "f32"}
    for _ in range(depth):
        v = {"x": "op", "o": "add", "fmt": "f32",
             "args": [v, {"x": "const", "bits": 0x3F800000, "fmt": "f32"}]}  # fmt: skip
    lanes = {"t": "range", "start": 0, "end": 32, "shape": [32], "w": 32}
    body = [{"op": "vload", "space": "global", "tensor": "x", "offsets": lanes, "mask": None,
             "fmt": "f32", "var": "a", "loc": "dv.py:1"},
            {"op": "vlet", "var": "y", "v": v, "loc": "dv.py:2"},
            {"op": "vlet", "var": "z", "v": copy.deepcopy(v), "loc": "dv.py:3"}]  # fmt: skip
    x = {"name": "x", "kind": "global", "elem_bytes": 4, "shape": [{**one, "v": 32}],
         "strides": [one], "segments": None, "role": "input", "metadata": False}  # fmt: skip
    return {"kir_version": 1, "kernel": "deep_values", "source": "emit_shared", "ir": "ptx",
            "grid": [one, one, one], "params": [], "tensors": [x], "barriers": [],
            "roles": [{"name": "r", "warps": 1, "threads_per_issue": 32, "body": body}],
            "case": {"name": "deep_values", "inputs": [{"name": "i", "params": {}}]},
            "values": True}  # fmt: skip


def check_values(bad):
    """V KIRs (KIR change 52): a value expression far deeper than Python's default recursion
    limit validates and emits, as Lean terms and as data, in a worker thread; the data hold
    each distinct VExpr node once; two equal long VExprs name one shared `KV.VExpr` term."""
    for depth in (12, 20000):
        k = deep_values(depth)

        def check(k=k):
            return kir.validate(k), emit_lean.emit(k, "deep"), emit_data.kernel_data(k)

        try:
            with concurrent.futures.ThreadPoolExecutor(1) as pool:
                errors, text, data = pool.submit(check).result()
        except RecursionError:
            bad.append(
                f"a depth-{depth} VExpr does not validate and emit (RecursionError)"
            )
            continue
        if errors:
            bad.append(f"the depth-{depth} V KIR is invalid: {errors[0][-200:]}")
        lines = data.split("\n")
        at = 2 + int(lines[1])  # the Expr table, then the TExpr and VExpr tables
        at += 1 + int(lines[at])
        at += 1 + int(lines[at])
        if int(lines[at]) != depth + 2:
            bad.append(
                f"the depth-{depth} V KIR's data hold {lines[at]} VExpr nodes, not {depth + 2}"
            )
        if not re.search(r"^def sx\d+ : KV\.VExpr := ", text, re.M):
            bad.append(f"the depth-{depth} V KIR's long VExpr is no shared term")
        uses = re.findall(r'\(\.val \(\.vlet "[yz]" (sx\d+)\) "dv\.py:\d"\)', text)
        if len(uses) != 2 or uses[0] != uses[1]:
            bad.append(
                f"the depth-{depth} V KIR's two equal vlets name no one shared term: {uses}"
            )


def main():
    bad = []
    check_deep(bad)
    check_values(bad)
    k = fixture("eval_semantics")
    role = k["roles"][0]
    e = big(12)
    role["body"] = [
        {"op": "let", "var": "s0", "expr": copy.deepcopy(e), "loc": "sh.cu:1"},
        {"op": "let", "var": "s1", "expr": copy.deepcopy(e), "loc": "sh.cu:2"},
    ] + role["body"]
    text = emit_lean.emit(k, "shared")
    defs = re.findall(r"^def (sx\d+) ", text, re.M)
    if len(emit_lean._expr(e)) <= emit_lean.SHARE_MIN:
        bad.append("the test term is not long enough to be shared")
    for n in set(re.findall(r"\b(sx\d+)\b", text)):
        at = text.find(f"def {n} ")
        if at < 0 or at > text.find(f" {n}", at + 1 + len(n) + 4):
            bad.append(f"{n} is used before its definition or never defined")
    lets = re.findall(r'\(\.«let» "s[01]" (.*) "sh\.cu:\d"\)', text)
    if len(lets) != 2 or lets[0] != lets[1] or not re.search(r"\bsx\d+\b", lets[0]):
        bad.append(f"the two equal lets do not name one shared term: {lets}")
    if not defs:
        bad.append("no shared term emitted")
    kirs = [k]
    for n, d in (("eval_semantics", 14), ("distinct_locs", 16)):  # other shared terms
        x = fixture(n)
        x["roles"][0]["body"] = [
            {"op": "let", "var": f"t{j}", "expr": big(d + j), "loc": "sh.cu:3"}
            for j in range(4)
        ] + x["roles"][0]["body"]
        kirs.append(x)
    serial = [emit_lean.emit(x, "t") for x in kirs]
    # every thread enters its first role body only when all three are inside kernel_defs, so
    # their emits interleave
    gate, block, local = threading.Barrier(3), emit_lean.block, threading.local()

    def gated(*a):
        if not getattr(local, "met", False):
            local.met = True
            gate.wait(timeout=60)
        return block(*a)

    emit_lean.block = gated
    try:
        with concurrent.futures.ThreadPoolExecutor(3) as pool:
            par = list(pool.map(lambda i: emit_lean.emit(kirs[i], "t"), range(3)))
    finally:
        emit_lean.block = block
    if par != serial:
        bad.append("emits from several threads differ from the serial ones")
    for b in bad:
        print(f"emit_shared: {b}", file=sys.stderr)
    print(f"emit_shared: {'FAIL' if bad else 'OK'} ({len(defs)} shared term(s))")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
