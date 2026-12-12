# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Tests of the PTX core's memory model (frontend/ptx/mem.py) through translate().

    python3 -I tests/ptx/test_mem.py      (or the buck target :test_mem)

Global accesses: provenance from a pointer parameter to element offsets (byte offsets
divided exactly), a byte offset that is no multiple of the element refused, loop-carried
pointers (uniform and per thread) whose slots' trailing zeros prove it, a vector access
as consecutive elements, a sub-element load of its element, a sub-element store a part
store (KIR change 48), a sub-element atomic refused, a generic load of shared memory
as data, an address of unknown provenance refused, a select between two tensors (the
CuTe policy splits the role by its warp-uniform condition; a condition that is one
value in the role but not known gives one access per tensor under it and its negation,
also through ld.param of a select of two parameter addresses; a global access through a
parameter's address refused), a per-lane table of
addresses of one base, unrolled loads of one instruction family merged into one event;
metadata loads (value in an address: load node, metadata tensor), strong
(.volatile/.relaxed/.acquire) loads as Data; cp.async with src-size and with a
cache-hint operand (R2); atom/red (gatomic, exch: gstore), on shared memory
(atom/red.shared, generic) no event and Data results. mbarriers:
init/arrive/expect_tx/wait resolved to arrays; runs split by init .loc (Triton) and by
uses (CuTe policy); the AST name of the init's line; an arrive count; threads_per_issue
(CuTe gcd) with an arrive counted in a thread loop; a loop-carried slot address keeping
its constant part (known trailing zeros prove the index exact); an offset aligned only
in the arm of a uniform `i % 4 == 0` test (both spellings, evaluated; `i % 2` and a
thread-varying test refused); a non-constant init and an unresolvable offset refused.
"""

import itertools
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import ModuleType, SimpleNamespace

if __package__ in (None, ""):
    sys.dont_write_bytecode = True
    _root = ModuleType("lkv_root")
    _root.__path__ = [str(Path(__file__).resolve().parents[2])]
    sys.modules["lkv_root"] = _root
    __package__ = "lkv_root.tests.ptx"  # noqa: A001

from ...frontend.ptx import expr as E, mem as M  # noqa: E402
from .fixtures.kernels import (  # noqa: E402
    evaluate,
    events,
    kir_errors,
    run,
    statements,
)

PRE = """
    mov.u32 %r1, %tid.x;
    ld.param.b32 %r2, [k_param_1];
    ld.param.u64 %rd1, [k_param_0];
    setp.eq.s32 %p9, %r1, 0;
"""


def _vars(e):
    """The `var` nodes of a KIR Expr."""
    if e.get("e") == "var":
        yield e
    for v in e.values():
        if isinstance(v, dict):
            yield from _vars(v)


def offset_text(ev):
    return str(ev["offsets"])


def _all_statements(stmts):
    for s in stmts:
        yield s
        for k in ("then", "else", "body"):
            yield from _all_statements(s.get(k, []))


class Global(unittest.TestCase):
    def test_provenance_and_division(self):
        f = run(
            PRE
            + """
    mul.wide.s32 %rd2, %r2, 4;
    add.s64 %rd3, %rd1, %rd2;
    @%p9 ld.global.f32 %f1, [%rd3+8];
    ret;
"""
        )
        (ev,) = events(f, "gload")
        self.assertEqual(ev["tensor"], "x")
        a = ev["offsets"]["a"]  # (sext(n) * 4 + 8) / 4 = sext(n) + 2, exactly
        self.assertEqual((a["e"], a["o"], a["b"]["v"]), ("bin", "add", 2))
        self.assertEqual(kir_errors(f), [])

    def test_pointer_inside_its_tensor(self):
        # A pointer the adapter names with an element offset param (CuTe's host-computed
        # view inside a tensor, cute/to_kir._jit_named): an access through it is its
        # tensor's at that offset plus its own; the offset is a 64-bit KIR param.
        f = run(
            PRE + "    @%p9 ld.global.f32 %f1, [%rd1+8];\n    ret;\n",
            offsets={"x": "x.off"},
        )
        (ev,) = events(f, "gload")
        self.assertEqual(ev["tensor"], "x")
        self.assertEqual(f.params["x.off"], 64)
        self.assertEqual(kir_errors(f), [])
        self.assertEqual(evaluate(f, {"n": 1, "x.off": 96}), [("gload", "x", [98])])

    def test_misaligned_and_sub_element(self):
        f = run(
            PRE
            + """
    cvt.u64.u32 %rd2, %r2;
    add.s64 %rd3, %rd1, %rd2;
    @%p9 ld.global.f32 %f1, [%rd3];
    ret;
"""
        )
        self.assertIn("not provably a multiple", f.refusals[0]["msg"])
        # a sub-element store is a part store (KIR change 48: test_sub_element_stores), a
        # sub-element atomic is refused (a load reads its element: test_sub_element_loads)
        f = run(PRE + "    @%p9 st.global.u8 [%rd1], %rs1;\n    ret;\n")
        self.assertEqual([e.get("part") for e in events(f, "gstore")], [1])
        f = run(PRE + "    @%p9 red.global.add.u16 [%rd1], %rs1;\n    ret;\n")
        self.assertIn("sub-element access", f.refusals[0]["msg"])

    def test_offsets_through_a_right_shift_and_a_lane_table(self):
        # LLVM's (sext(t) << 32) >> 30 is 4 t: exact for 4-byte elements
        f = run(
            PRE
            + """
    cvt.u64.u32 %rd2, %r1;
    shl.b64 %rd4, %rd2, 32;
    shr.s64 %rd5, %rd4, 30;
    add.s64 %rd3, %rd1, %rd5;
    ld.global.b32 %r5, [%rd3];
    ret;
"""
        )
        self.assertEqual((f.refusals, kir_errors(f)), ([], []))
        (ev,) = [t for t in evaluate(f, {"n": 1}) if t[0] == "gload"]
        self.assertEqual(ev[2], list(range(128)))
        # 2 meta[lane] bytes into 2-byte elements: the per-lane loads make the product a
        # lane table whose bound entries keep its trailing zero
        f = run(
            """
    mov.u32 %r1, %tid.x;
    ld.param.u64 %rd1, [k_param_0];
    ld.param.u64 %rd8, [k_param_1];
    setp.eq.s32 %p9, %r1, 0;
    and.b32 %r3, %r1, 31;
    mul.wide.u32 %rd6, %r3, 4;
    add.s64 %rd7, %rd8, %rd6;
    ld.global.u32 %r4, [%rd7];
    mul.wide.s32 %rd9, %r4, 2;
    add.s64 %rd10, %rd1, %rd9;
    mov.b16 %rs1, 7;
    @%p9 st.global.b16 [%rd10], %rs1;
    ret;
""",
            ptrs=("x", "meta"),
            elem={"x": 2},
        )
        self.assertEqual((f.refusals, kir_errors(f)), ([], []))
        meta = {"meta": [5 + 3 * k for k in range(32)]}
        trace = evaluate(f, {"n": 1}, metadata=meta)
        self.assertEqual([t for t in trace if t[0] == "gstore"], [("gstore", "x", [5])])

    def test_loop_carried_pointers(self):
        # LSR: x + 4*tid and x + 4*n step by 512 per trip (TLX's M and D pointers): both
        # are uniform slots, the first with its thread term 4*tid kept outside; their
        # trailing zeros prove the element offsets exact. A step of 514 does not; a step
        # of 4*tid makes the first a per-thread family.
        body = (
            PRE
            + """
    mul.wide.u32 %rd2, %r1, 4;
    add.s64 %rd3, %rd1, %rd2;
    mul.wide.s32 %rd4, %r2, 4;
    add.s64 %rd5, %rd1, %rd4;
    mov.b32 %r21, 0;
LOOP:
    ld.global.b32 %r5, [%rd3];
    @%p9 st.global.b32 [%rd5], %r5;
    add.s64 %rd3, %rd3, STEP;
    add.s64 %rd5, %rd5, 512;
    add.s32 %r21, %r21, 1;
    setp.lt.s32 %p13, %r21, %r2;
    @%p13 bra LOOP;
    ret;
"""
        )

        def family(f):  # per-thread slot variables c<k>_<thread>
            return [s["var"] for s in statements(f.roles[0]["body"])
                    if s["op"] == "let" and s["var"].count("_") == 1]  # fmt: skip

        f = run(body.replace("STEP", "512"))
        self.assertEqual(f.refusals, [])
        self.assertEqual(len(events(f, "gload")) + len(events(f, "gstore")), 2)
        self.assertEqual(family(f), [])
        self.assertEqual(kir_errors(f), [])
        f = run(body.replace("STEP", "514"))
        self.assertIn("not provably a multiple", f.refusals[0]["msg"])
        f = run(body.replace("STEP", "%rd2"))
        self.assertEqual(f.refusals, [])
        self.assertEqual(len(family(f)) % 128, 0)  # entry, temporaries, back edge
        self.assertTrue(family(f))
        self.assertEqual(kir_errors(f), [])

    def test_vector_and_generic_shared(self):
        f = run(
            PRE
            + """
    mov.u32 %r3, smem;
    cvt.u64.u32 %rd4, %r3;
    @%p9 ld.global.v4.b32 {%r4, %r5, %r6, %r7}, [%rd1+16];
    ld.u32 %r8, [%r3];
    ret;
""",
            elem={"x": 2},
        )
        (ev,) = events(f)
        self.assertEqual(ev["offsets"]["shape"], [8])  # 16 bytes of 2-byte elements
        self.assertEqual(ev["offsets"]["b"]["t"], "range")

    def test_unknown_provenance(self):
        f = run(
            PRE
            + """
    cvt.u64.u32 %rd2, %r2;
    @%p9 st.global.b32 [%rd2], %r2;
    ret;
"""
        )
        self.assertIn("no tensor provenance", f.refusals[0]["msg"])

    def test_select_between_tensors(self):
        # LLVM merges `if tid < 64: store x else: store y` into a selp of the base: the
        # CuTe policy splits the role by the warp-uniform condition, each part storing
        # one tensor; a condition that varies within a warp, or no splitting (Triton
        # partitions), makes one store per tensor masked per thread by the condition.
        body = """
    mov.u32 %r1, %tid.x;
    ld.param.u64 %rd1, [k_param_0];
    ld.param.u64 %rd2, [k_param_1];
    setp.lt.u32 %p1, %r1, LIMIT;
    selp.b64 %rd3, %rd1, %rd2, %p1;
    mul.wide.u32 %rd4, %r1, 4;
    add.s64 %rd5, %rd3, %rd4;
    st.global.b32 [%rd5+64], %r1;
    ret;
"""
        f = run(body.replace("LIMIT", "64"), "cute", ptrs=("x", "y"), scalars=())
        self.assertEqual(
            [(r["name"], [e["tensor"] for e in statements(r["body"]) if e["op"] == "event"])
             for r in f.roles],
            [("warps0_1", ["x"]), ("warps2_3", ["y"])],
        )  # fmt: skip
        self.assertEqual(kir_errors(f), [])
        # (an atom or red through it alike: one gatomic per tensor, masked per thread)
        atomics = (
            "red.global.add.u32 [%rd5+64], 1;",
            "atom.global.add.u32 %r6, [%rd5+64], 1;",
        )
        for limit, family in (("16", "cute"), ("64", "ttgir")):
            for access, ev in [("st.global.b32 [%rd5+64], %r1;", "gstore")] + [(a, "gatomic") for a in atomics]:  # fmt: skip
                f = run(body.replace("LIMIT", limit).replace("st.global.b32 [%rd5+64], %r1;", access),
                        family, ptrs=("x", "y"), scalars=())  # fmt: skip
                self.assertEqual(
                    (f.refusals, kir_errors(f)), ([], []), (limit, family, access)
                )
                got = [(t[1], o) for t in evaluate(f, {}) if t[0] == ev for o in t[2]]
                n = int(limit)
                self.assertEqual(sorted(got), sorted([("x", 16 + t) for t in range(n)]
                                                     + [("y", 16 + t) for t in range(n, 128)]),
                                 (limit, family, access))  # fmt: skip

    def test_sub_element_loads(self):
        # a byte-wise copy of an int32 tensor (a host's copy kernel for a misaligned
        # input): each u8 load reads element floor(b / 4) of x, exactly for P0-1 (a byte
        # past the tensor is an element past it); its value is Data; the u8 stores of the
        # byte tensor y are whole elements
        body = """
    mov.u32 %r1, %tid.x;
    ld.param.u64 %rd1, [k_param_0];
    ld.param.u64 %rd2, [k_param_1];
    ld.param.b32 %r2, [k_param_2];
    add.s32 %r3, %r1, %r2;
    cvt.s64.s32 %rd3, %r3;
    add.s64 %rd4, %rd1, %rd3;
    ld.global.u8 %rs1, [%rd4];
    add.s64 %rd5, %rd2, %rd3;
    st.global.u8 [%rd5], %rs1;
    ret;
"""
        f = run(body, ptrs=("x", "y"), scalars=("n",), elem={"x": 4, "y": 1})
        self.assertEqual((f.refusals, kir_errors(f)), ([], []))
        for n in (0, 5, -3):
            with self.subTest(n=n):
                trace = evaluate(f, {"n": n})
                loads = sorted(
                    o for t in trace if t[0] == "gload" and t[1] == "x" for o in t[2]
                )
                self.assertEqual(loads, sorted((t + n) // 4 for t in range(128)))
                stores = sorted(o for t in trace if t[0] == "gstore" for o in t[2])
                self.assertEqual(stores, sorted(t + n for t in range(128)))
        # a 2-byte load at an odd byte offset may straddle two elements: refused
        odd = body.replace(
            "ld.global.u8 %rs1, [%rd4];", "ld.global.u16 %rs1, [%rd4+1];"
        )
        self.assertIn("may straddle", run(odd, ptrs=("x", "y"), scalars=("n",),
                                          elem={"x": 4, "y": 1}).refusals[0]["msg"])  # fmt: skip

    def test_sub_element_stores(self):
        # KIR change 48: the u8 stores of a byte-wise copy into an int32 tensor y are part
        # stores, `part` 1 and offsets their bytes (1-byte units), which Lean reads as
        # byte b % 4 of element b // 4; the same for 2-byte stores (units of 2 bytes)
        body = """
    mov.u32 %r1, %tid.x;
    ld.param.u64 %rd1, [k_param_0];
    ld.param.u64 %rd2, [k_param_1];
    ld.param.b32 %r2, [k_param_2];
    add.s32 %r3, %r1, %r2;
    cvt.s64.s32 %rd3, %r3;
    add.s64 %rd4, %rd1, %rd3;
    ld.global.u8 %rs1, [%rd4];
    mul.wide.s32 %rd6, %r3, SIZE;
    add.s64 %rd5, %rd2, %rd6;
    st.global.uBITS [%rd5], %rs1;
    ret;
"""
        for size in (1, 2):
            with self.subTest(size=size):
                src = body.replace("SIZE", str(size)).replace("BITS", str(8 * size))
                f = run(src, ptrs=("x", "y"), scalars=("n",), elem={"x": 1, "y": 4})
                self.assertEqual((f.refusals, kir_errors(f)), ([], []))
                (st,) = events(f, "gstore")
                self.assertEqual(st["part"], size)
                trace = evaluate(f, {"n": 3})
                units = sorted(o for t in trace if t[0] == "gstore" for o in t[2])
                self.assertEqual(units, [t + 3 for t in range(128)])
        # a 2-byte store at an odd byte offset may straddle two elements: refused
        odd = body.replace("SIZE", "1").replace("BITS", "16")
        f = run(odd, ptrs=("x", "y"), scalars=("n",), elem={"x": 1, "y": 4})
        self.assertIn("2-byte store of 4-byte elements of y at a byte offset not provably "
                      "a multiple of 2", f.refusals[0]["msg"])  # fmt: skip

    def test_sub_element_store_through_a_select(self):
        # a u8 store through a select of x (1-byte elements) and y (4-byte elements): a
        # whole element of x, a part store of y (`part` 1), each arm with its own
        body = """
    mov.u32 %r1, %tid.x;
    ld.param.u64 %rd1, [k_param_0];
    ld.param.u64 %rd2, [k_param_1];
    ld.param.b32 %r2, [k_param_2];
    setp.gt.s32 %p1, %r2, 0;
    selp.b64 %rd3, %rd1, %rd2, %p1;
    cvt.u64.u32 %rd4, %r1;
    add.s64 %rd5, %rd3, %rd4;
    mov.u16 %rs1, 7;
    st.global.u8 [%rd5], %rs1;
    ret;
"""
        for xy in ((1, 4), (4, 1)):
            with self.subTest(elem_bytes=xy):
                f = run(
                    body, ptrs=("x", "y"), scalars=("n",), elem={"x": xy[0], "y": xy[1]}
                )
                self.assertEqual((f.refusals, kir_errors(f)), ([], []))
                parts = sorted(
                    (e["tensor"], e.get("part")) for e in events(f, "gstore")
                )
                want = [
                    ("x", None if xy[0] == 1 else 1),
                    ("y", None if xy[1] == 1 else 1),
                ]
                self.assertEqual(parts, want)
                for n, t in ((1, "x"), (0, "y")):
                    trace = evaluate(f, {"n": n})
                    st = [x for x in trace if x[0] == "gstore"]
                    self.assertEqual({x[1] for x in st}, {t})
                    self.assertEqual(
                        sorted(o for x in st for o in x[2]), list(range(128))
                    )

    def test_thread_varying_nested_selects_between_tensors(self):
        # a prologue that loads each thread's 16 bytes from one of three tensors picked by
        # w = tid / 48 (select(w == 1, y, select(w == 0, x, z)), as a hand-written PTX
        # megakernel does): one load per tensor, each masked by its arm's condition, and
        # the value each thread gets is its own tensor's
        body = """
    mov.u32 %r1, %tid.x;
    ld.param.u64 %rd1, [k_param_0];
    ld.param.u64 %rd2, [k_param_1];
    ld.param.u64 %rd6, [k_param_2];
    ld.param.u64 %rd9, [k_param_3];
    setp.ge.u32 %p3, %r1, 144;
    @%p3 bra $SKIP;
    div.u32 %r2, %r1, 48;
    rem.u32 %r3, %r1, 48;
    setp.eq.u32 %p1, %r2, 0;
    selp.b64 %rd3, %rd1, %rd6, %p1;
    setp.eq.u32 %p2, %r2, 1;
    selp.b64 %rd3, %rd2, %rd3, %p2;
    mul.wide.u32 %rd4, %r3, 4;
    add.s64 %rd5, %rd3, %rd4;
    ld.global.b32 %r4, [%rd5];
    mul.wide.u32 %rd7, %r1, 4;
    add.s64 %rd8, %rd9, %rd7;
    st.global.b32 [%rd8], %r4;
$SKIP:
    ret;
"""
        f = run(body, ptrs=("x", "y", "z", "out"), scalars=(), threads=160)
        self.assertEqual((f.refusals, kir_errors(f)), ([], []))
        loads = [(t[1], o) for t in evaluate(f, {}) if t[0] == "gload" for o in t[2]]
        want = [({0: "x", 1: "y", 2: "z"}[t // 48], t % 48) for t in range(144)]
        self.assertEqual(sorted(loads), sorted(want))
        # the stored value is the element each thread loaded: a metadata read of its tensor
        meta = {n: [100 * k + j for j in range(48)] for k, n in enumerate("xyz")}
        f2 = run(body.replace("st.global.b32 [%rd8], %r4;",
                              "mul.wide.u32 %rd10, %r4, 4;\n    add.s64 %rd8, %rd9, %rd10;\n"
                              "    st.global.b32 [%rd8], %r1;"),
                 ptrs=("x", "y", "z", "out"), scalars=(), threads=160)  # fmt: skip
        self.assertEqual((f2.refusals, kir_errors(f2)), ([], []))
        stores = sorted(o for t in evaluate(f2, {}, metadata=meta) if t[0] == "gstore"
                        for o in t[2])  # fmt: skip
        self.assertEqual(
            stores, sorted(meta["xyz"[t // 48]][t % 48] for t in range(144))
        )

    def test_nested_selects_between_tensors(self):
        # LLVM merges `if k == 0: st(x) elif k == 1: st(y) else: st(z)` into one store
        # through select(k == 0, x, select(k == 1, y, z)): exclusive arms, in order; a
        # cvta.to.global address is the same global address
        body = """
    mov.u32 %r1, %tid.x;
    mov.u32 %r9, %ctaid.y;
    ld.param.u64 %rd1, [k_param_0];
    ld.param.u64 %rd2, [k_param_1];
    ld.param.u64 %rd6, [k_param_2];
    cvta.to.global.u64 %rd7, %rd6;
    setp.eq.s32 %p1, %r9, 0;
    setp.eq.s32 %p2, %r9, 1;
    selp.b64 %rd8, %rd2, %rd7, %p2;
    selp.b64 %rd3, %rd1, %rd8, %p1;
    mul.wide.u32 %rd4, %r1, 4;
    add.s64 %rd5, %rd3, %rd4;
    st.global.b32 [%rd5+64], %r1;
    ret;
"""
        f = run(body, ptrs=("x", "y", "z"), scalars=())
        self.assertEqual(f.refusals, [])
        self.assertEqual(sorted(e["tensor"] for e in statements(f.roles[0]["body"])
                                if e["op"] == "event"), ["x", "y", "z"])  # fmt: skip
        self.assertEqual(kir_errors(f), [])
        trace = evaluate(f, {"x": 0, "y": 0, "z": 0}, pid=(0, 1, 0))
        self.assertEqual({t[1] for t in trace if t[0] == "gstore"}, {"y"})

    def test_select_between_tensors_uniform(self):
        # The same select under a condition that is one value in the whole role but not
        # known (here pid.y == 0, as LLVM merges `if pid.y == 0: f(x) else: f(y)`): one
        # access per tensor, under the condition and under its negation (both families);
        # the base addresses may come from ld.param through a select of two parameters.
        body = """
    mov.u32 %r1, %tid.x;
    mov.u32 %r9, %ctaid.y;
    setp.eq.s32 %p1, %r9, 0;
    BASE
    mul.wide.u32 %rd4, %r1, 4;
    add.s64 %rd5, %rd3, %rd4;
    st.global.b32 [%rd5+64], %r1;
    ret;
"""
        sel = """ld.param.u64 %rd1, [k_param_0];
    ld.param.u64 %rd2, [k_param_1];
    selp.b64 %rd3, %rd1, %rd2, %p1;"""
        par = """mov.b32 %r6, k_param_0;
    mov.b32 %r7, k_param_1;
    selp.b32 %r8, %r6, %r7, %p1;
    ld.param.u64 %rd3, [%r8];"""
        for base in (sel, par):
            for family in ("ttgir", "cute"):
                f = run(body.replace("BASE", base), family, ptrs=("x", "y"), scalars=())
                self.assertEqual(f.refusals, [], (family, base))
                got = []
                for st in statements(f.roles[0]["body"]):
                    if st["op"] == "if":
                        got += [(str(st["cond"]), e["tensor"]) for e in statements(st["then"])
                                if e["op"] == "event"]  # fmt: skip
                self.assertEqual([t for _, t in got], ["x", "y"], family)
                self.assertNotEqual(got[0][0], got[1][0])
                self.assertEqual(kir_errors(f), [])
        # a thread-varying select of parameter addresses: refused
        f = run(body.replace("BASE", par).replace("%ctaid.y", "%tid.x"), ptrs=("x", "y"),
                scalars=())  # fmt: skip
        self.assertIn("ld.param from a computed address", f.refusals[0]["msg"])

    def test_global_access_through_a_parameter_address(self):
        # a parameter's address (`mov r, k_param_0`) is read by ld.param only
        f = run("    mov.u32 %r1, %tid.x;\n    mov.b64 %rd1, k_param_0;\n"
                "    st.global.b32 [%rd1], %r1;\n    ret;\n")  # fmt: skip
        self.assertIn("a global access through the address of the parameter k_param_0 "
                      "(only ld.param reads it)", f.refusals[0]["msg"] if f.refusals else "")  # fmt: skip

    def test_select_between_shared_and_global(self):
        # A generic access through a select between a shared-memory and a global address
        # under a uniform condition: refused (taking the first arm's address space would
        # drop the global arm's access, or crash on it); two shared arms stay data.
        uniform = "    mov.u32 %r9, %ctaid.y;\n    setp.eq.s32 %p1, %r9, 0;\n"
        for sel in (
            "selp.b64 %rd6, %rd5, %rd1, %p1;",
            "selp.b64 %rd6, %rd1, %rd5, %p1;",
        ):
            for line in ("ld.u32 %r6, [%rd6];", "st.u32 [%rd6], %r1;",
                         "atom.add.u32 %r6, [%rd6], 1;"):  # fmt: skip
                with self.subTest(sel=sel, line=line):
                    f = run(
                        PRE + SHARED + uniform + f"    {sel}\n    {line}\n    ret;\n"
                    )
                    self.assertIn(
                        "a select between a shared-memory and a global address",
                        f.refusals[0]["msg"],
                    )
        f = run(PRE + SHARED + uniform + "    add.s64 %rd7, %rd5, 16;\n"
                "    selp.b64 %rd6, %rd5, %rd7, %p1;\n    ld.u32 %r6, [%rd6];\n"
                "    st.u32 [%rd6+4], %r6;\n    ret;\n")  # fmt: skip
        self.assertEqual((f.refusals, events(f)), ([], []))

    def test_peel_table(self):
        # A per-lane table of addresses of one base is that base plus a table of offsets.
        x, y = E.var("%g:x", 64), E.var("%g:y", 64)
        a, b = E.var("a", 64), E.var("b", 64)
        t = E.table(E.LANE, (E.bin("add", x, a), E.bin("add", x, b)))
        self.assertEqual(M.peel(t), (x, E.table(E.LANE, (a, b))))
        self.assertIsNone(M.peel(E.table(E.LANE, (E.bin("add", x, a), y))))

    def test_unrolled_loads_merge(self):
        body = (
            PRE
            + """
    mul.wide.u32 %rd2, %r1, 4;
    add.s64 %rd3, %rd1, %rd2;
    setp.lt.s32 %p1, %r1, %r2;
    add.s32 %r3, %r1, 128;
    setp.lt.s32 %p2, %r3, %r2;
    add.s32 %r4, %r1, 256;
    setp.lt.s32 %p3, %r4, %r2;
    @%p1 ld.global.b32 %r5, [%rd3];
    @%p2 ld.global.b32 %r6, [%rd3+512];
    @%p3 ld.global.b32 %r7, [%rd3+1024];
    ret;
"""
        )
        (ev,) = events(run(body), "gload")
        self.assertEqual(ev["offsets"]["shape"], [3, 128])  # instructions x threads
        self.assertEqual(ev["mask"]["shape"], [3, 128])
        cute = run(body, family="cute")
        self.assertEqual(
            len(events(cute, "gload")), 3
        )  # per thread, in one thread loop
        self.assertEqual(len([s for s in cute.roles[0]["body"] if s["op"] == "for"]), 1)

    def test_loop_slot_of_a_data_load(self):
        # a pipelined loop issues the next iteration's integer load early: its value is carried
        # in a slot, bound at the back edge; used only as float data, nothing reads the slot,
        # so its `let` is dropped and x is no metadata tensor (no recorded contents needed);
        # used as an offset, it is one
        body = """
    mov.u32 %r1, %tid.x;
    ld.param.u64 %rd1, [k_param_0];
    ld.param.u64 %rd4, [k_param_1];
    mul.wide.u32 %rd2, %r1, 4;
    add.s64 %rd3, %rd1, %rd2;
    add.s64 %rd5, %rd4, %rd2;
    ld.global.u32 %r5, [%rd3];
    mov.u32 %r6, 0;
$L__BB0_1:
    USE
    ld.global.u32 %r5, [%rd3+512];
    add.s32 %r6, %r6, 1;
    setp.lt.s32 %p1, %r6, 4;
    @%p1 bra $L__BB0_1;
    ret;
"""
        data = """mov.b32 %f1, %r5;
    add.f32 %f2, %f1, 0f3F800000;
    st.global.f32 [%rd5], %f2;"""
        index = """mul.wide.u32 %rd6, %r5, 4;
    add.s64 %rd7, %rd4, %rd6;
    st.global.b32 [%rd7], %r6;"""
        f = run(body.replace("USE", data), ptrs=("x", "y"), scalars=())
        self.assertEqual(f.refusals, [])
        self.assertFalse(f.tensors["x"]["metadata"])
        lets = [s for s in _all_statements(f.roles[0]["body"]) if s["op"] == "let"]
        self.assertFalse(any('"load"' in json.dumps(s["expr"]) for s in lets))
        f = run(body.replace("USE", index), ptrs=("x", "y"), scalars=())
        self.assertEqual(f.refusals, [])
        self.assertTrue(f.tensors["x"]["metadata"])

    def test_metadata_load(self):
        f = run(
            """
    mov.u32 %r1, %tid.x;
    setp.eq.s32 %p9, %r1, 0;
    ld.param.u64 %rd1, [k_param_0];
    ld.param.u64 %rd4, [k_param_1];
    ld.global.u32 %r3, [%rd4+4];
    mul.wide.s32 %rd2, %r3, 4;
    add.s64 %rd3, %rd1, %rd2;
    @%p9 st.global.b32 [%rd3], %r3;
    ret;
""",
            ptrs=("x", "seg"),
            scalars=(),
        )
        self.assertTrue(f.tensors["seg"]["metadata"])
        self.assertFalse(f.tensors["x"]["metadata"])
        self.assertEqual(f.written, ["x"])
        self.assertIn("'e': 'load'", str(f.roles[0]["body"]))
        self.assertEqual(kir_errors(f), [])

    def test_narrow_metadata_loads(self):
        # x[meta[lane]] with meta of 8 or 16 bits: zero- or sign-extended as the load type
        # says, whatever the recorded values' sign (a uint8 255 or an int8 -1 are one byte)
        for ld, eb, ext in (("ld.global.u8", 1, "cvt.u32.u16"), ("ld.global.s8", 1, "cvt.s32.s16"),
                            ("ld.global.b16", 2, "cvt.u32.u16")):  # fmt: skip
            f = run(
                f"""
    mov.u32 %r1, %tid.x;
    ld.param.u64 %rd1, [k_param_0];
    ld.param.u64 %rd4, [k_param_1];
    cvt.u64.u32 %rd5, %r1;
    mul.lo.s64 %rd6, %rd5, {eb};
    add.s64 %rd7, %rd4, %rd6;
    {ld} %rs1, [%rd7];
    {ext} %r3, %rs1;
    mul.wide.s32 %rd2, %r3, 4;
    add.s64 %rd3, %rd1, %rd2;
    st.global.b32 [%rd3], %r1;
    ret;
""",
                ptrs=("x", "seg"),
                scalars=(),
                threads=32,
                elem={"seg": eb},
            )
            self.assertEqual(f.refusals, [])
            self.assertTrue(f.tensors["seg"]["metadata"])
            self.assertEqual(kir_errors(f), [])
            for meta in ([3, 255, 128] + [0] * 29, [3, -1, -128] + [0] * 29):
                got = sorted(o for t in evaluate(f, {}, metadata={"seg": meta})
                             if t[0] == "gstore" for o in t[2])  # fmt: skip
                bits = 8 * eb
                low = [m & ((1 << bits) - 1) for m in meta]
                if ld.endswith("s8"):
                    low = [v - (1 << bits) if v >> (bits - 1) else v for v in low]
                self.assertEqual(got, sorted(low), (ld, meta))

    def test_narrow_value_bound_once(self):
        # x[seg[0]] and x[seg[0] + 1], seg of bytes: the zero extension of the byte (carried
        # in i32, expr.lower_narrow) is bound by one let at its instruction, which both read
        f = run(
            """
    mov.u32 %r1, %tid.x;
    ld.param.u64 %rd1, [k_param_0];
    ld.param.u64 %rd4, [k_param_1];
    ld.global.u8 %rs1, [%rd4];
    and.b16 %rs2, %rs1, 127;
    cvt.u32.u16 %r3, %rs2;
    setp.eq.s32 %p1, %r1, 0;
    mul.wide.s32 %rd2, %r3, 4;
    add.s64 %rd3, %rd1, %rd2;
    @%p1 st.global.b32 [%rd3], %r1;
    add.s32 %r4, %r3, 1;
    mul.wide.s32 %rd5, %r4, 4;
    add.s64 %rd6, %rd1, %rd5;
    @%p1 st.global.b32 [%rd6], %r1;
    ret;
""",
            ptrs=("x", "seg"),
            scalars=(),
            threads=32,
            elem={"seg": 1},
        )
        self.assertEqual((f.refusals, kir_errors(f)), ([], []))
        self.assertEqual(json.dumps(f.roles).count('"e": "load"'), 1)
        stores = [
            t[2] for t in evaluate(f, {}, metadata={"seg": [200]}) if t[0] == "gstore"
        ]
        self.assertEqual(stores, [[72], [73]])  # 200 & 127

    def test_cp_async(self):
        f = run(
            PRE
            + """
    mov.u32 %r3, smem;
    @%p9 cp.async.cg.shared.global [%r3], [%rd1], 16, %r2;
    @%p9 cp.async.cg.shared.global.L2::cache_hint [%r3], [%rd1+16], 16, %rd1;
    @%p9 cp.async.ca.shared.global.L2::cache_hint [%r3], [%rd1+32], 16, %r2, %rd1;
    ret;
"""
        )
        a, b, c = events(f, "gload")
        self.assertEqual(a["offsets"]["shape"], [4])
        # %rd1 is the cache policy, not a src-size (R2); with both, %r2 is the src-size
        self.assertEqual(b["offsets"]["shape"], [4])
        self.assertEqual(c["offsets"]["shape"], [4])
        asserts = [s for s in statements(f.roles[0]["body"]) if s["op"] == "assert"]
        self.assertEqual(len(asserts), 2)  # src-size is 0 or 16, for a and c only
        self.assertEqual(kir_errors(f), [])

    def test_atomics(self):
        f = run(
            PRE
            + """
    @%p9 red.global.add.u32 [%rd1], 1;
    @%p9 atom.global.exch.b32 %r3, [%rd1+4], 1;
    @%p9 atom.global.add.u32 %r4, [%rd1+8], %r3;
    ret;
"""
        )
        self.assertEqual([e["ev"] for e in events(f)], ["gatomic", "gstore", "gatomic"])

    def test_atomic_orderings_scopes_and_vectors(self):
        # Triton writes a .sem and .scope on every atomic, inline asm in either order;
        # red.async .global names no mbarrier. A vector atomic covers its elements (one
        # was a single element before) and every result register is Data.
        f = run(
            PRE
            + """
    @%p9 atom.global.gpu.acq_rel.add.f32 %f1, [%rd1], %f2;
    @%p9 red.relaxed.gpu.global.add.u32 [%rd1+4], 1;
    @%p9 atom.global.release.gpu.exch.b32 %r3, [%rd1+8], 1;
    @%p9 red.global.cta.relaxed.or.b32 [%rd1+12], 1;
    @%p9 red.async.release.gpu.global.add.s32 [%rd1+16], 1;
    @%p9 atom.max.acquire.gpu.u32 %r4, [%rd1+20], 1;
    @%p9 red.global.gpu.relaxed.add.noftz.v8.bf16 [%rd1+32], {%r5, %r5, %r5, %r5, %r5, %r5, %r5, %r5};
    @%p9 atom.global.gpu.acq_rel.add.v2.f32 {%r6, %r7}, [%rd1+64], {%r5, %r5};
    ret;
""",
            elem={"x": 2},
        )
        self.assertEqual(f.refusals, [])
        evs = events(f)  # (consecutive ones of a kind merge)
        self.assertEqual([e["ev"] for e in evs].count("gstore"), 1)
        self.assertEqual([e["offsets"].get("shape") for e in evs[-2:]], [[8], [4]])
        mov = "    mul.wide.u32 %rd2, %r7, 4;\n    add.s64 %rd3, %rd1, %rd2;\n"
        f = run(PRE + "    atom.global.gpu.acq_rel.add.v2.f32 {%r6, %r7}, [%rd1], {%r5, %r5};\n"
                + mov + "    @%p9 st.global.b32 [%rd3], %r1;\n    ret;\n")  # fmt: skip
        self.assertIn("data value from atom.global", f.refusals[0]["msg"])

    def test_generic_atomic_on_shared(self):
        # A generic atomic through the generic address of shared memory is shared data.
        f = run(
            PRE
            + """
    mov.u32 %r3, smem;
    cvt.u64.u32 %rd2, %r3;
    cvta.shared.u64 %rd3, %rd2;
    @%p9 atom.add.relaxed.gpu.u32 %r4, [%rd3+8], 1;
    @%p9 atom.add.relaxed.gpu.u32 %r5, [%rd1+8], 1;
    ret;
"""
        )
        (ev,) = events(f)
        self.assertEqual(ev["ev"], "gatomic")
        self.assertEqual(f.refusals, [])
        # its result is Data: refused where it reaches an address
        f = run(PRE + SHARED + "    atom.add.relaxed.gpu.u32 %r4, [%rd5+8], 1;\n"
                "    mul.wide.u32 %rd6, %r4, 4;\n    add.s64 %rd7, %rd1, %rd6;\n"
                "    @%p9 st.global.b32 [%rd7], %r1;\n    ret;\n")  # fmt: skip
        self.assertIn("data value from atom.add.relaxed.gpu.u32", f.refusals[0]["msg"])

    def test_shared_atomics(self):
        # atom/red.shared (.shared::cta too) are shared memory: no event; an atom's
        # result is Data, refused where it reaches an address
        f = run(
            PRE
            + """
    mov.u32 %r3, smem;
    @%p9 atom.shared.add.u32 %r4, [%r3+8], 1;
    atom.shared::cta.cas.b32 %r5, [%r3+12], 0, %r1;
    red.shared.max.s32 [%r3+16], %r1;
    @%p9 red.shared::cta.add.f32 [%r3+20], 0f3F800000;
    @%p9 st.global.b32 [%rd1], %r1;
    ret;
"""
        )
        self.assertEqual(f.refusals, [])
        self.assertEqual([e["ev"] for e in events(f)], ["gstore"])
        f = run(PRE + """
    mov.u32 %r3, smem;
    atom.shared.add.u32 %r4, [%r3+8], 1;
    mul.wide.u32 %rd4, %r4, 4;
    add.s64 %rd5, %rd1, %rd4;
    @%p9 st.global.b32 [%rd5], %r1;
    ret;
""")  # fmt: skip
        self.assertIn("data value from atom.shared.add.u32", f.refusals[0]["msg"])

    def test_strong_loads_are_data(self):
        # A strong load (.volatile, .relaxed/.acquire.<scope>, explicitly global or
        # generic; also .cv) reads what another thread may write while the kernel runs:
        # its value is Data (still a gload), refused where it reaches an address or a
        # bound, never a metadata read; a weak one (.cg, .nc, .weak) stays a metadata
        # read.
        head = """
    mov.u32 %r1, %tid.x;
    setp.eq.s32 %p9, %r1, 0;
    ld.param.u64 %rd1, [k_param_0];
    ld.param.u64 %rd4, [k_param_1];
    LOAD %r3, [%rd4+4];
"""
        addr = """
    mul.wide.s32 %rd2, %r3, 4;
    add.s64 %rd3, %rd1, %rd2;
    @%p9 st.global.b32 [%rd3], %r1;
    ret;
"""
        bound = """
    setp.lt.s32 %p1, %r1, %r3;
    @%p1 st.global.b32 [%rd1], %r1;
    ret;
"""
        kw = {"ptrs": ("x", "seg"), "scalars": ()}
        strong = "(a strong load: another thread may write it) reaches a global address"
        for ld, use, want in (
            ("ld.volatile.global.u32", addr, strong),
            ("ld.global.acquire.gpu.u32", bound, "reaches the predicate of an event"),
            ("ld.relaxed.gpu.global.b32", addr, strong),
            ("ld.acquire.sys.u32", bound, "reaches the predicate of an event"),
            ("ld.volatile.u32", addr, strong),
            ("ld.global.cv.u32", addr, strong),  # cache operator "fetch again"
        ):
            with self.subTest(ld):
                f = run(head.replace("LOAD", ld) + use, **kw)
                self.assertIn(want, f.refusals[0]["msg"])
                if use is addr:
                    self.assertIn(f"data value from {ld} of seg", f.refusals[0]["msg"])
        weak = ("ld.global.cg.u32", "ld.global.nc.u32", "ld.weak.global.u32")
        for ld, use in itertools.product(weak, (addr, bound)):
            with self.subTest(ld):
                f = run(head.replace("LOAD", ld) + use, **kw)
                self.assertEqual(f.refusals, [])
                self.assertTrue(f.tensors["seg"]["metadata"])
                self.assertEqual([e["ev"] for e in events(f)], ["gload", "gstore"])
        # used for data only, a strong load costs nothing
        f = run(head.replace("LOAD", "ld.volatile.global.u32")
                + "    @%p9 st.global.b32 [%rd1], %r3;\n    ret;\n", **kw)  # fmt: skip
        self.assertEqual(f.refusals, [])
        self.assertEqual([e["ev"] for e in events(f)], ["gload", "gstore"])

    def test_cache_operators_and_policies(self):
        # Cache operators, .volatile, .relaxed/.acquire.<scope> and an L2 cache policy
        # (createpolicy, the .L2::cache_hint operand) change no event; an integer ld
        # through .nc is still a metadata load where its value reaches a root.
        f = run(
            """
    mov.u32 %r1, %tid.x;
    setp.eq.s32 %p9, %r1, 0;
    ld.param.u64 %rd1, [k_param_0];
    ld.param.u64 %rd4, [k_param_1];
    createpolicy.fractional.L2::evict_last.b64 %rd9, 1.0;
    ld.global.nc.L1::evict_last.L2::cache_hint.b32 %r3, [%rd4+4], %rd9;
    ld.volatile.global.b32 %r4, [%rd1];
    ld.relaxed.gpu.global.b32 %r5, [%rd1+4];
    ld.global.acquire.gpu.b32 %r6, [%rd1+8];
    ld.global.cg.v2.b32 {%r7, %r8}, [%rd1+16];
    mul.wide.s32 %rd2, %r3, 4;
    add.s64 %rd3, %rd1, %rd2;
    @%p9 st.global.cs.L2::cache_hint.b32 [%rd3], %r3, %rd9;
    @%p9 st.release.sys.global.b32 [%rd1+32], %r3;
    ret;
""",
            ptrs=("x", "seg"),
            scalars=(),
        )
        self.assertEqual(f.refusals, [])
        self.assertEqual({e["ev"] for e in events(f)}, {"gload", "gstore"})
        self.assertTrue(f.tensors["seg"]["metadata"])
        self.assertEqual(kir_errors(f), [])
        # the policy itself is no value any rule may read
        f = run(PRE + "    createpolicy.fractional.L2::evict_first.b64 %rd9, 1.0;\n"
                "    add.s64 %rd3, %rd1, %rd9;\n    @%p9 st.global.b32 [%rd3], %r1;\n    ret;\n")  # fmt: skip
        self.assertIn("data value from createpolicy", f.refusals[0]["msg"])


SHARED = """
    mov.u32 %r3, smem;
    cvt.u64.u32 %rd4, %r3;
    cvta.shared.u64 %rd5, %rd4;
"""


class DeviceAssert(unittest.TestCase):
    def test_assert_block_after_the_ret(self):
        # Triton's tl.device_assert(t < n): the failing threads branch to a block after
        # the ret that calls __assertfail (a KIR assert under their mask) and traps; the
        # run goes on after the branch as if the trap were not reached (cfg.py)
        f = run(PRE + """
    setp.lt.u32 %p1, %r1, %r2;
    @!%p1 bra $ASSERT;
    mul.wide.u32 %rd2, %r1, 4;
    add.s64 %rd3, %rd1, %rd2;
    st.global.b32 [%rd3], %r1;
    ret;
$ASSERT:
    {
    .param .b64 param0;
    st.param::func.b64 [param0], 1;
    call.uni __assertfail, (param0);
    }
    trap;
""")  # fmt: skip
        self.assertEqual((f.refusals, kir_errors(f)), ([], []))
        trace = evaluate(f, {"n": 100})
        self.assertEqual([t[0] for t in trace], ["assert"] * 28 + ["gstore"])
        self.assertEqual(len(trace[-1][2]), 128)
        self.assertEqual([t[0] for t in evaluate(f, {"n": 128})], ["gstore"])


class AddressSpaces(unittest.TestCase):
    def test_cvta_shared_round_trip(self):
        # CuTe DSL 4.6.1: shared::cta -> generic -> shared::cluster, then truncated: the
        # same shared address (an mbarrier slot here). A generic address truncated
        # without cvta.to.shared, or cvta.to.shared of a global one, is not one.
        f = bars(
            SHARED
            + """
    cvta.to.shared::cluster.u64 %rd6, %rd5;
    cvt.u32.u64 %r4, %rd6;
    @%p12 mbarrier.init.shared::cta.b64 [%r4+8], 1;
    cvta.to.shared::cta.u64 %rd7, %rd5;
    cvt.u32.u64 %r5, %rd7;
    @%p12 mbarrier.arrive.shared::cta.b64 _, [%r5+8];
"""
        )
        self.assertEqual(f.refusals, [])
        self.assertEqual([e["ev"] for e in events(f)], ["bar_init", "arrive"])
        self.assertEqual({e["bar"] for e in events(f)}, {"mbar_8"})
        f = bars(SHARED + "    cvt.u32.u64 %r4, %rd5;\n"
                 "    @%p12 mbarrier.init.shared::cta.b64 [%r4+8], 1;\n")  # fmt: skip
        self.assertIn("not a shared-memory symbol", f.refusals[0]["msg"])
        f = bars("    cvta.to.shared.u64 %rd6, %rd1;\n    cvt.u32.u64 %r4, %rd6;\n"
                 "    @%p12 mbarrier.init.shared::cta.b64 [%r4], 1;\n")  # fmt: skip
        self.assertIn("data value from cvta.to.shared", f.refusals[0]["msg"])

    def test_generic_shared_access_is_data(self):
        f = run(PRE + SHARED + "    ld.u32 %r6, [%rd5+4];\n    st.u32 [%rd5+8], %r6;\n"
                "    ret;\n")  # fmt: skip
        self.assertEqual((f.refusals, events(f)), ([], []))
        # an explicit .global access through a shared address (generic, or the window
        # address itself) faults on the hardware: an error, as for atom/red
        for line in ("st.global.u32 [%rd5+8], %r1;", "ld.global.u32 %r6, [%rd5+8];",
                     "st.global.u32 [%rd4+8], %r1;", "atom.global.add.u32 %r6, [%rd5+8], 1;"):  # fmt: skip
            with self.subTest(line):
                f = run(PRE + SHARED + f"    {line}\n    ret;\n")
                self.assertIn(
                    "on shared memory through a global address", f.refusals[0]["msg"]
                )
                self.assertEqual(f.refusals[0]["kind"], "error")


DEPOT = """
    .local .align 8 .b8 __local_depot0[16];
    .reg .b64 %SP;
    .reg .b32 %SPL;
    mov.b32 %SPL, __local_depot0;
    cvt.u64.u32 %SP, %SPL;
    cvta.local.u64 %SP, %SP;
"""


class LocalMemory(unittest.TestCase):
    def test_depot_bytes(self):
        # A Triton kernel's printf: two bytes stored through the generic depot address
        # and loaded as one b16 (Data: not one store's bytes), the argument staging: no
        # event.
        f = run(PRE + DEPOT + """
    cvt.u16.u32 %rs1, %r1;
    st.b8 [%SP+1], %rs1;
    st.b8 [%SP], %rs1;
    ld.b16 %rs2, [%SP];
    st.local.v2.b32 [%SPL+8], {%r1, %r2};
    ret;
""")  # fmt: skip
        self.assertEqual((f.refusals, events(f)), ([], []))

    def test_constant_offsets_forward_within_a_block(self):
        # A value stored at a constant offset reloads exactly later in its basic block
        # (here an element offset); across a block boundary, at another width, after a
        # predicated store or a store at a runtime offset, it is Data.
        tail = """
    mul.wide.s32 %rd2, %r9, 4;
    add.s64 %rd3, %rd1, %rd2;
    @%p9 st.global.b32 [%rd3], %r1;
    ret;
"""
        store = "    st.local.b32 [%SPL+4], %r2;\n"
        load = "    ld.local.b32 %r9, [%SPL+4];\n"
        f = run(PRE + DEPOT + store + load + tail)
        self.assertEqual(f.refusals, [])
        (ev,) = events(f)
        self.assertIn("'name': 'n'", offset_text(ev))
        self.assertEqual(kir_errors(f), [])
        for between in ("NEXT:\n", "    @%p9 st.local.b32 [%SPL+4], %r1;\n",
                        "    add.s32 %r8, %SPL, %r1;\n    st.local.b8 [%r8], %r1;\n"):  # fmt: skip
            f = run(PRE + DEPOT + store + between + load + tail)
            self.assertIn("data value from ld.local", f.refusals[0]["msg"])
        f = run(PRE + DEPOT + store + "    ld.local.b16 %rs9, [%SPL+4];\n"
                "    cvt.u32.u16 %r9, %rs9;\n" + tail)  # fmt: skip
        self.assertIn("data value from ld.local", f.refusals[0]["msg"])

    def test_stores_stay_inside_the_depot(self):
        def asserts(f):
            return [s for s in statements(f.roles[0]["body"]) if s["op"] == "assert"]

        f = run(PRE + DEPOT + "    st.local.b32 [%SPL+12], %r1;\n    ret;\n")
        self.assertEqual((f.refusals, asserts(f)), ([], []))
        f = run(PRE + DEPOT + "    st.local.b32 [%SPL+16], %r1;\n    ret;\n")
        (a,) = asserts(f)
        self.assertEqual(
            (a["cond"]["v"], a["msg"]), (0, "st.local inside __local_depot0")
        )
        f = run(PRE + DEPOT + "    and.b32 %r8, %r1, 7;\n    shl.b32 %r8, %r8, 2;\n"
                "    add.s32 %r8, %SPL, %r8;\n    st.local.b32 [%r8], %r1;\n    ret;\n")  # fmt: skip
        self.assertEqual(f.refusals, [])
        self.assertTrue(asserts(f))  # per thread
        self.assertEqual(kir_errors(f), [])
        f = run(PRE + DEPOT + "    ld.global.b32 %r8, [%SP];\n    ret;\n")
        self.assertIn("global access through L:", f.refusals[0]["msg"])
        f = run(PRE + "    st.local.b32 [%rd1], %r1;\n    ret;\n")
        self.assertIn("local depot", f.refusals[0]["msg"])


def _count_at(e: dict, pid_x: int) -> int:
    """A KIR barrier count's value in CTA (pid_x, 0, 0): the nodes such a count uses."""
    k = e["e"]
    if k == "const":
        return e["v"]
    if k == "pid":
        return pid_x if e["axis"] == 0 else 0
    a, b = _count_at(e["a"], pid_x), _count_at(e["b"], pid_x)
    return {"add": a + b, "mul": a * b, "and": a & b, "xor": a ^ b, "shl": a << b}[
        e["o"]
    ]


def bars(body, family="ttgir", **pol):
    return run(
        PRE
        + """
    mov.u32 %r10, smem;
    elect.sync %r11|%p10, -1;
    shr.u32 %r12, %r1, 5;
    setp.eq.s32 %p11, %r12, 0;
    and.pred %p12, %p11, %p10;
"""
        + body
        + "\n    ret;\n",
        family=family,
        **pol,
    )


class Barriers(unittest.TestCase):
    def test_events_and_arrays(self):
        f = bars("""
    .loc 1 3 0
    @%p12 mbarrier.init.shared::cta.b64 [%r10+8], 1;
    @%p12 mbarrier.init.shared::cta.b64 [%r10+16], 1;
    .loc 1 4 0
    @%p12 mbarrier.init.shared::cta.b64 [%r10+24], 1;
    @%p9 mbarrier.arrive.expect_tx.shared::cta.b64 _, [%r10+16], 128;
    @%p12 mbarrier.arrive.shared::cta.b64 _, [%r10+24], 2;
    mov.b32 %r13, 0;
{
    .reg .pred P1;
WAIT:
    mbarrier.try_wait.parity.shared::cta.b64 P1, [%r10+24], %r13;
    @!P1 bra.uni WAIT;
}
""")
        self.assertEqual(
            [(b["name"], b["num"]["v"]) for b in f.barriers],
            [("mbar_8", 2), ("mbar_24", 1)],
        )
        evs = [(e["ev"], e["bar"], e["idx"]["v"]) for e in events(f)]
        self.assertEqual(evs, [("bar_init", "mbar_8", 0), ("bar_init", "mbar_8", 1), ("bar_init", "mbar_24", 0),
                               ("expect_tx", "mbar_8", 1), ("arrive", "mbar_8", 1), ("arrive", "mbar_24", 0),
                               ("wait", "mbar_24", 0)])  # fmt: skip
        arrive = events(f, "arrive")[1]
        self.assertEqual(arrive["n"], 2)
        self.assertEqual(kir_errors(f), [])

    def test_init_counts_of_the_launch(self):
        # a count from a parameter is the KIR barrier's (a host-side Expr)
        f = bars("    @%p12 mbarrier.init.shared::cta.b64 [%r10], %r2;")
        self.assertEqual((f.refusals, kir_errors(f)), ([], []))
        self.assertEqual(f.barriers[0]["count"]["e"], "var")
        # one from the CTA's index (CuTe's 2-CTA GEMM: 130 ^ 2 * (ctaid.x & 1)): the KIR
        # barrier's count reads pid, inline, no role's let (change 49: one value per CTA),
        # 130 in even CTAs and 128 in odd ones
        f = bars("""
    mov.u32 %r41, %ctaid.x;
    and.b32 %r42, %r41, 1;
    add.s32 %r43, %r42, %r42;
    xor.b32 %r44, %r43, 130;
    @%p12 mbarrier.init.shared::cta.b64 [%r10], %r44;
    @%p12 mbarrier.init.shared::cta.b64 [%r10+8], %r44;
""")
        self.assertEqual((f.refusals, kir_errors(f)), ([], []))
        (array,) = f.barriers
        self.assertEqual(array["num"]["v"], 2)
        self.assertEqual(
            [_count_at(array["count"], x) for x in range(4)], [130, 128, 130, 128]
        )
        # one the role computes from a parameter (2 n): inline too
        f = bars(
            "    add.s32 %r44, %r2, %r2;\n    @%p12 mbarrier.init.shared::cta.b64 [%r10], %r44;"
        )
        self.assertEqual((f.refusals, kir_errors(f)), ([], []))
        self.assertEqual(f.barriers[0]["count"]["e"], "bin")
        # one from a tensor's contents: refused
        f = bars(
            "    ld.global.u32 %r44, [%rd1];\n    @%p12 mbarrier.init.shared::cta.b64 [%r10], %r44;"
        )
        self.assertIn("mbarrier initialized with a count that depends on a tensor's contents",
                      f.refusals[0]["msg"] if f.refusals else "")  # fmt: skip

    def test_threads_per_issue_counts_thread_loop_arrives(self):
        # CuTe policy: Lean multiplies every arrive by threads_per_issue, so an arrive
        # counted per thread in a thread loop (lanes known at runtime only) keeps it 1.
        body = """
    @%p12 mbarrier.init.shared::cta.b64 [%r10], 128;
    @%p12 mbarrier.init.shared::cta.b64 [%r10+8], 64;
    mbarrier.arrive.shared::cta.b64 _, [%r10];
    setp.lt.s32 %p1, %r1, %r2;
    @%p1 mbarrier.arrive.shared::cta.b64 _, [%r10+8];
"""
        f = bars(body, family="cute")
        self.assertEqual(f.roles[0]["threads_per_issue"], 1)
        static, looped = events(f, "arrive")
        self.assertEqual((static["n"], looped.get("n", 1)), (128, 1))
        f = bars(body.replace("@%p1 ", ""), family="cute")  # both static: the gcd
        self.assertEqual(f.roles[0]["threads_per_issue"], 128)
        self.assertEqual(kir_errors(f), [])

    def test_ast_names(self):
        with tempfile.TemporaryDirectory() as d:
            (Path(d) / "k.py").write_text(
                "x = 1\nfulls = tlx.alloc_barriers(2, 1)\nb = f(\n"
            )
            f = run(
                PRE
                + """
    mov.u32 %r10, smem;
    .loc 1 2 0
    @%p9 mbarrier.init.shared::cta.b64 [%r10], 1;
    .loc 1 3 0
    @%p9 mbarrier.init.shared::cta.b64 [%r10+16], 1;
    ret;
""",
                src=d,
            )
        self.assertEqual([b["name"] for b in f.barriers], ["fulls", "mbar_16"])
        self.assertEqual(f.roles[0]["body"][-1]["loc"], "fbcode/k.py:3")
        cute = bars("    @%p12 mbarrier.init.shared::cta.b64 [%r10], 1;", family="cute")
        self.assertEqual(cute.barriers[0]["name"], "mbar_0")

    WAIT_PAIR = """
    @%p12 mbarrier.init.shared::cta.b64 [%r10], 1;
    @%p12 mbarrier.init.shared::cta.b64 [%r10+8], 1;
    @%p12 mbarrier.init.shared::cta.b64 [%r10+16], 1;
    @%p12 mbarrier.init.shared::cta.b64 [%r10+24], 1;
    mov.u32 %r30, %ctaid.x;
    and.b32 %r31, %r30, 1;
    shl.b32 %r32, %r31, 4;
    add.s32 %r33, %r10, %r32;
    mov.b32 %r21, 0;
LOOP:
    and.b32 %r22, %r21, 1;
    shl.b32 %r23, %r22, 3;
    add.s32 %r24, %r33, %r23;
    shr.u32 %r25, %r21, 1;
    and.b32 %r26, %r25, 1;
{
    .reg .pred P1;
WAIT:
    mbarrier.try_wait.parity.shared::cta.b64 P1, [%r24], %r26;
    @!P1 bra.uni WAIT;
}
    add.s32 %r21, %r21, 1;
    setp.lt.s32 %p14, %r21, %r2;
    @%p14 bra LOOP;
"""

    def test_wait_reach_bounds_a_ctas_slots(self):
        # KIR change 37: the loop waits on slot 2 * (ctaid % 2) + (i % 2), the pair of its
        # CTA: one wait_reach at the role's start, [2 * (ctaid % 2), 2 * (ctaid % 2) + 1]
        for family in ("ttgir", "cute"):
            f = bars(self.WAIT_PAIR, family=family)
            self.assertEqual((f.refusals, kir_errors(f)), ([], []), family)
            (reach,) = events(f, "wait_reach")
            body = f.roles[0][
                "body"
            ]  # (before the loop around its wait: sync._anchors)
            k = next(i for i, s in enumerate(body) if s["op"] in ("for", "while"))
            self.assertIs(body[k - 1], reach)
            self.assertEqual(reach["bar"], events(f, "wait")[0]["bar"])
            got = [[t for t in evaluate(f, {"n": 3}, pid=(c, 0, 0), reach=True)
                    if t[0] == "wait_reach"] for c in range(3)]  # fmt: skip
            bar = reach["bar"]
            self.assertEqual(got, [[("wait_reach", bar, 0, 1)], [("wait_reach", bar, 2, 3)],
                                   [("wait_reach", bar, 0, 1)]], family)  # fmt: skip

    def test_no_wait_reach_for_an_unbounded_index(self):
        # a slot from a kernel parameter: no bound, so no wait_reach for the array
        body = self.WAIT_PAIR.replace("and.b32 %r31, %r30, 1;", "and.b32 %r31, %r2, 1;").replace(
            "and.b32 %r22, %r21, 1;", "mov.b32 %r22, %r2;")  # fmt: skip
        f = bars(body)
        self.assertEqual((f.refusals, kir_errors(f)), ([], []))
        self.assertEqual(events(f, "wait_reach"), [])

    def test_wait_reach_runs_where_its_waits_run(self):
        # CTAs 2 and up skip the loop: its bound sits in the branch that runs it, so they
        # run neither (P0-2 then counts the role as a waiter of no slot there)
        body = self.WAIT_PAIR.replace("    mov.b32 %r21, 0;\n", "    setp.ge.u32 %p20, %r30, 2;\n"
                                      "    @%p20 bra SKIP;\n    mov.b32 %r21, 0;\n") + "SKIP:\n"  # fmt: skip
        f = bars(body)
        self.assertEqual((f.refusals, kir_errors(f)), ([], []))
        (reach,) = events(f, "wait_reach")
        self.assertNotIn(reach, f.roles[0]["body"])
        got = [[t[0] for t in evaluate(f, {"n": 3}, pid=(c, 0, 0), reach=True)
                if t[0] in ("wait_reach", "wait")] for c in range(4)]  # fmt: skip
        self.assertEqual(got, [["wait_reach"] + ["wait"] * 3] * 2 + [[]] * 2)

    STAGE_WRAP = """
    @%p12 mbarrier.init.shared::cta.b64 [%r10], 1;
    @%p12 mbarrier.init.shared::cta.b64 [%r10+8], 1;
    @%p12 mbarrier.init.shared::cta.b64 [%r10+16], 1;
    @%p12 mbarrier.init.shared::cta.b64 [%r10+24], 1;
    mov.b32 %r21, 1;
LOOP:
    add.s32 %r27, %r21, -3;
    min.u32 %r28, %r21, %r27;
    shl.b32 %r23, %r28, 3;
    add.s32 %r24, %r10, %r23;
{
    .reg .pred P1;
WAIT:
    mbarrier.try_wait.parity.shared::cta.b64 P1, [%r24], 0;
    @!P1 bra.uni WAIT;
}
    add.s32 %r21, %r21, 1;
    setp.ne.s32 %p14, %r21, 6;
    @%p14 bra LOOP;
"""

    def _wait_slot(self, ptx: str) -> str:
        """WAIT_PAIR waiting on slot `ptx` computes into %r44 from the counter %r21."""
        return self.WAIT_PAIR.replace(
            "    and.b32 %r22, %r21, 1;\n    shl.b32 %r23, %r22, 3;\n    add.s32 %r24, %r33, %r23;\n",
            ptx + "    shl.b32 %r23, %r44, 3;\n    add.s32 %r24, %r10, %r23;\n")  # fmt: skip

    @staticmethod
    def _assume_holds(assume: dict, value: int) -> bool:
        """The counter assume `assume` at counter value `value` (its one variable)."""

        def names(e):
            if e.get("e") == "var":
                yield e["name"]
            for v in e.values():
                if isinstance(v, dict):
                    yield from names(v)

        (name,) = set(names(assume["cond"]))
        facts = SimpleNamespace(roles=[{"body": [assume]}])
        return not [t for t in evaluate(facts, {name: value}) if t[0] == "assume"]

    def _check_counter_cap(self, assume: dict) -> None:
        # both halves: 0 <= c (a negative counter's remainder leaves the bound) and
        # c <= 2^30 (c + 1 wraps at 2^31 - 1: 3 + srem(c + 1, 3) is then 1, below [3, 5])
        for value, holds in ((0, True), (1 << 30, True), (-1, False), ((1 << 30) + 1, False),
                             ((1 << 31) - 1, False), (-(1 << 31), False)):  # fmt: skip
            self.assertEqual(self._assume_holds(assume, value), holds, value)

    def test_wait_reach_through_a_signed_remainder(self):
        # slot 2 + (i srem 2) of 4, i a counter without bounds (the loop runs n times):
        # LLVM's i - ((i + (i >>u 31)) & -2) is in [-1, 1] whatever i is (interp._rem_pow2,
        # through sync._e_bounds), [0, 1] for i >= 0, which the bound takes with an assume
        f = bars(self._wait_slot(
            "    shr.u32 %r40, %r21, 31;\n    add.s32 %r41, %r21, %r40;\n    and.b32 %r42, %r41, -2;\n"
            "    sub.s32 %r43, %r21, %r42;\n    add.s32 %r44, %r43, 2;\n"))  # fmt: skip
        self.assertEqual((f.refusals, kir_errors(f)), ([], []))
        (reach,) = events(f, "wait_reach")
        self.assertEqual((reach["lo"]["v"], reach["hi"]["v"]), (2, 3))
        (assume,) = [s for s in statements(f.roles[0]["body"]) if s["op"] == "assume"]
        self.assertIn("[0, 1073741824]", assume["msg"])
        self._check_counter_cap(assume)

    def test_wait_reach_through_a_magic_remainder(self):
        # slot i srem 3 of 4 by LLVM's mul.hi magic: in [-2, 2] for any i, so in the array
        # only for i >= 0: the bound takes the counter in [0, 2^30] and an assume before
        # the wait checks it (sync._reach, interp._rem_magic)
        f = bars(self._wait_slot(
            "    mul.hi.s32 %r40, %r21, 1431655766;\n    shr.u32 %r41, %r40, 31;\n"
            "    add.s32 %r42, %r40, %r41;\n    mul.lo.s32 %r43, %r42, 3;\n"
            "    sub.s32 %r44, %r21, %r43;\n"))  # fmt: skip
        self.assertEqual((f.refusals, kir_errors(f)), ([], []))
        (reach,) = events(f, "wait_reach")
        self.assertEqual((reach["lo"]["v"], reach["hi"]["v"]), (0, 2))
        (loop,) = [s for s in f.roles[0]["body"] if s["op"] in ("for", "while")]
        k = next(i for i, s in enumerate(loop["body"]) if s.get("ev") == "wait")
        assume = loop["body"][k - 1]
        self.assertEqual(assume["op"], "assume")
        self.assertIn("[0, 1073741824]", assume["msg"])
        self._check_counter_cap(assume)
        got = [t[0] for t in evaluate(f, {"n": 4}, pid=(0, 0, 0), reach=True)
               if t[0] in ("wait_reach", "wait")]  # fmt: skip
        self.assertEqual(got, ["wait_reach"] + ["wait"] * 4)

    def test_wait_reach_through_a_remainder_of_two_counters(self):
        # slot (t + i) srem 2 of 4: t a running count (each trip adds a loaded value, as a
        # persistent kernel adds each work item's tiles) and i the loop's counter, neither
        # bounded. Each taken in [0, 2^30], t + i reaches 2^31, where the 32-bit sum wraps
        # and its remainder may be -1: no bound. The bound takes each in [0, 2^29] instead
        # (their sum at most 2^30, sync._counter_cap) and the assume checks both
        body = self._wait_slot(
            "    add.s32 %r45, %r50, %r21;\n    shr.u32 %r40, %r45, 31;\n"
            "    add.s32 %r41, %r45, %r40;\n    and.b32 %r42, %r41, -2;\n"
            "    sub.s32 %r44, %r45, %r42;\n"
        )
        body = body.replace(
            "    mov.b32 %r21, 0;\n", "    mov.b32 %r21, 0;\n    mov.b32 %r50, 0;\n"
        )
        body = body.replace("    add.s32 %r21, %r21, 1;\n", "    ld.global.u32 %r51, [%rd1];\n"
                            "    add.s32 %r50, %r50, %r51;\n    add.s32 %r21, %r21, 1;\n")  # fmt: skip
        f = bars(body)
        self.assertEqual((f.refusals, kir_errors(f)), ([], []))
        (reach,) = events(f, "wait_reach")
        self.assertEqual((reach["lo"]["v"], reach["hi"]["v"]), (0, 1))
        (assume,) = [s for s in statements(f.roles[0]["body"]) if s["op"] == "assume"]
        self.assertIn("in [0, 536870912]", assume["msg"])
        names = sorted({e["name"] for e in _vars(assume["cond"])})
        self.assertEqual(len(names), 2)
        facts = SimpleNamespace(roles=[{"body": [assume]}])
        cap = 1 << 29
        for values, holds in (((0, 0), True), ((cap, cap), True), ((cap + 1, 0), False),
                              ((0, cap + 1), False), ((-1, 0), False), ((0, -1), False),
                              ((1 << 30, 1 << 30), False)):  # fmt: skip
            got = not [
                t for t in evaluate(facts, dict(zip(names, values))) if t[0] == "assume"
            ]
            self.assertEqual(got, holds, values)

    def test_wait_reach_through_a_counting_while(self):
        # stages c = 1 .. 5 (the latch c + 1 != 6: a KIR `while`) wait on slot umin(c, c -
        # 3), LLVM's c >= 3 ? c - 3 : c: the counter's values inside the loop (sync.py
        # _counted_whiles) bound it to [0, 2] of the 4 slots; with the latch c + 1 != 7 it
        # may reach slot 3 (c = 6), and with != 6 by 2 from 1 the counter wraps: no bound
        for family in ("ttgir", "cute"):
            f = bars(self.STAGE_WRAP, family=family)
            self.assertEqual((f.refusals, kir_errors(f)), ([], []), family)
            self.assertEqual([s["op"] for s in f.roles[0]["body"] if s["op"] in ("for", "while")],
                             ["while"], family)  # fmt: skip
            (reach,) = events(f, "wait_reach")
            self.assertEqual((reach["lo"]["v"], reach["hi"]["v"]), (0, 2), family)
        f = bars(self.STAGE_WRAP.replace("%r21, 6;", "%r21, 7;"))
        (reach,) = events(f, "wait_reach")
        self.assertEqual((reach["lo"]["v"], reach["hi"]["v"]), (0, 3))
        f = bars(
            self.STAGE_WRAP.replace("add.s32 %r21, %r21, 1;", "add.s32 %r21, %r21, 2;")
        )
        self.assertEqual((f.refusals, events(f, "wait_reach")), ([], []))

    def _beside(self, p0: int = 0, step: int = 8) -> str:
        """WAIT_PAIR waiting on slot (p - 16 trunc(i / 2)) / 8, p a byte offset from p0 that
        steps by `step` beside the counter i (LLVM's strength reduction: p = 8 i)."""
        ptx = self.WAIT_PAIR.replace(
            "    mov.b32 %r21, 0;\n", f"    mov.b32 %r21, 0;\n    mov.b32 %r50, {p0};\n"
        ).replace("    add.s32 %r21, %r21, 1;\n",
                  f"    add.s32 %r50, %r50, {step};\n    add.s32 %r21, %r21, 1;\n")  # fmt: skip
        return ptx.replace(
            "    and.b32 %r22, %r21, 1;\n    shl.b32 %r23, %r22, 3;\n    add.s32 %r24, %r33, %r23;\n",
            "    shr.u32 %r40, %r21, 31;\n    add.s32 %r41, %r21, %r40;\n    shr.s32 %r42, %r41, 1;\n"
            "    shl.b32 %r43, %r42, 4;\n    sub.s32 %r44, %r50, %r43;\n    add.s32 %r24, %r10, %r44;\n")  # fmt: skip

    def test_wait_reach_through_an_offset_beside_its_counter(self):
        # p = 8 i stepping beside the counter i (sync._links): the slot (p - 16 trunc(i /
        # 2)) / 8 is i srem 2 (sync._quotient), [0, 1] with i >= 0 assumed; from p = 8 one
        # slot further; p stepping by 16 is no multiple of i's step by 8 here: no bound
        f = bars(self._beside())
        self.assertEqual((f.refusals, kir_errors(f)), ([], []))
        (reach,) = events(f, "wait_reach")
        self.assertEqual((reach["lo"]["v"], reach["hi"]["v"]), (0, 1))
        (assume,) = [s for s in statements(f.roles[0]["body"]) if s["op"] == "assume"]
        self.assertIn("[0, 1073741824]", assume["msg"])
        got = [t for t in evaluate(f, {"n": 3}, pid=(0, 0, 0), reach=True)
               if t[0] in ("wait_reach", "wait")]  # fmt: skip
        self.assertEqual([t[0] for t in got], ["wait_reach"] + ["wait"] * 3)
        f = bars(self._beside(p0=8))
        (reach,) = events(f, "wait_reach")
        self.assertEqual((reach["lo"]["v"], reach["hi"]["v"]), (1, 2))
        f = bars(self._beside(step=16))
        self.assertEqual((f.refusals, events(f, "wait_reach")), ([], []))

    def test_split_by_uses_under_the_cute_policy(self):
        body = """
    @%p12 mbarrier.init.shared::cta.b64 [%r10], 1;
    @%p12 mbarrier.init.shared::cta.b64 [%r10+8], 1;
    @%p12 mbarrier.init.shared::cta.b64 [%r10+16], 1;
    @%p9 mbarrier.arrive.shared::cta.b64 _, [%r10+16];
    and.b32 %r14, %r2, 1;
    shl.b32 %r15, %r14, 3;
    add.s32 %r16, %r10, %r15;
    @%p9 mbarrier.arrive.shared::cta.b64 _, [%r16];
"""
        self.assertEqual([b["num"]["v"] for b in bars(body).barriers], [3])
        cute = bars(body, family="cute")
        self.assertEqual(
            [(b["name"], b["num"]["v"]) for b in cute.barriers],
            [("mbar_0", 2), ("mbar_16", 1)],
        )
        self.assertEqual(kir_errors(cute), [])

    def test_loop_carried_slot_address(self):
        # LSR: the address of slot blk is smem + 64 + 8*blk, the loop adds 8 per trip;
        # the slot keeps smem + 64 outside, its trailing zeros prove idx = (addr - 64)/8.
        f = bars("""
    @%p12 mbarrier.init.shared::cta.b64 [%r10+64], 1;
    @%p12 mbarrier.init.shared::cta.b64 [%r10+72], 1;
    @%p12 mbarrier.init.shared::cta.b64 [%r10+80], 1;
    @%p12 mbarrier.init.shared::cta.b64 [%r10+88], 1;
    add.s32 %r20, %r10, 64;
    mov.b32 %r21, 0;
LOOP:
    @%p9 mbarrier.arrive.shared::cta.b64 _, [%r20];
    add.s32 %r20, %r20, 8;
    add.s32 %r21, %r21, 1;
    setp.lt.s32 %p13, %r21, %r2;
    @%p13 bra LOOP;
""")
        self.assertEqual(f.refusals, [])
        (arrive,) = events(f, "arrive")
        self.assertEqual(arrive["bar"], "mbar_64")
        self.assertEqual(arrive["idx"]["o"], "sdiv")  # the slot variable / 8, exact
        self.assertEqual(kir_errors(f), [])

    def test_offset_aligned_by_the_arm_condition(self):
        # slot 2*i is a multiple of 8 only where i % 4 == 0: the uniform If's arm (either
        # spelling of the test) is where the arrive runs, so its index (2*i)/8 is exact
        def body(test, k=3):
            inits = "".join(
                f"    @%p12 mbarrier.init.shared::cta.b64 [%r10+{8 * j}], 1;\n"
                for j in range(4)
            )
            return (
                inits
                + f"""
    mov.b32 %r21, 0;
LOOP:
    and.b32 %r14, %r21, {k};
{test}
    shl.b32 %r15, %r21, 1;
    add.s32 %r16, %r10, %r15;
    @%p9 mbarrier.arrive.shared::cta.b64 _, [%r16];
NEXT:
    add.s32 %r21, %r21, 1;
    setp.lt.s32 %p14, %r21, %r2;
    @%p14 bra LOOP;
"""
            )

        skip = "    setp.ne.b32 %p13, %r14, 0;\n    @%p13 bra NEXT;"
        run_ = (
            "    setp.eq.b32 %p13, %r14, 0;\n    @%p13 bra DO;\n    bra.uni NEXT;\nDO:"
        )
        for test in (skip, run_):
            with self.subTest(test=test.split(";")[0].strip()):
                f = bars(body(test))
                self.assertEqual((f.refusals, kir_errors(f)), ([], []))
                trace = evaluate(f, {"x": 1, "n": 16})
                self.assertEqual(
                    [t[2] for t in trace if t[0] == "arrive"], [0, 1, 2, 3]
                )
        # i % 2 == 0 proves a multiple of 4 only; a thread-varying test proves nothing
        f = bars(body(skip, k=1))
        self.assertIn("multiple of 8", f.refusals[0]["msg"])
        f = bars(
            body(skip).replace(
                "and.b32 %r14, %r21, 3;",
                "add.s32 %r14, %r21, %r1;\n    and.b32 %r14, %r14, 3;",
            )
        )
        self.assertIn("multiple of 8", f.refusals[0]["msg"])

    def test_refusals(self):
        f = bars("""
    shl.b32 %r14, %r2, 3;
    add.s32 %r15, %r10, %r14;
    @%p12 mbarrier.init.shared::cta.b64 [%r15], 1;
""")
        self.assertIn("not a constant of the kernel", f.refusals[0]["msg"])
        f = bars("""
    @%p12 mbarrier.init.shared::cta.b64 [%r10], 1;
    add.s32 %r15, %r10, %r2;
    @%p9 mbarrier.arrive.shared::cta.b64 _, [%r15];
""")
        self.assertIn("multiple of 8", f.refusals[0]["msg"])
        # an address no array holds: the array of its symbol names it nominally, its index
        # out of range (kir.md change 25: a kernel error in Lean)
        f = bars("""
    @%p12 mbarrier.init.shared::cta.b64 [%r10], 1;
    @%p9 mbarrier.arrive.shared::cta.b64 _, [%r10+64];
""")
        self.assertEqual(f.refusals, [])
        (arrive,) = events(f, "arrive")
        self.assertEqual((arrive["bar"], arrive["idx"]["v"]), ("mbar_0", 8))


if __name__ == "__main__":
    unittest.main()
