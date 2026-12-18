# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Tests of the PTX core's determinism facts (references/kir.md change 51) through
translate().

    python3 -I tests/ptx/test_det.py      (or the buck target :test_det)

Only under policy `det`: without it no event carries `red` or `nondet`. KIR `red` of
atom/red/bulk reduces (op and type from the opcode; ops.red_op), none on a plain store or an
exchange; KIR `nondet` from the nondet pass (frontend/ptx/nondet.py): an atomic's result,
%clock, %clock_hi, %gridid and %pm0 stored (on every path), a value derived from one through
arithmetic, a selp with one tainted arm (`nondet_maybe`) or a tainted condition, a guarded
move of a tainted value (maybe), not into a later redefinition; through shared memory at a
resolved cell (Triton's scalar atomic broadcast: a guarded atom and st.shared, bar.sync,
ld.shared), not past another write of the cell or a write the pass does not resolve; %ctaid
in a kernel with CLC on every path only. The P2 specs are tested by tests/lean/run_all.sh
(det/).
"""

import sys
import unittest
from pathlib import Path
from types import ModuleType

if __package__ in (None, ""):
    sys.dont_write_bytecode = True
    _root = ModuleType("lkv_root")
    _root.__path__ = [str(Path(__file__).resolve().parents[2])]
    sys.modules["lkv_root"] = _root
    __package__ = "lkv_root.tests.ptx"  # noqa: A001

from ...frontend.ptx import cfg as C, nondet, ops, parse  # noqa: E402
from .fixtures.kernels import events, kernel, kir_errors, run  # noqa: E402

PRE = """
    mov.u32 %r1, %tid.x;
    ld.param.u64 %rd1, [k_param_0];
    mul.wide.u32 %rd2, %r1, 4;
    add.s64 %rd3, %rd1, %rd2;
    ld.param.b32 %r9, [k_param_1];
    setp.lt.u32 %p1, %r9, 3;
"""


def writes(body: str, det: bool = True) -> dict:
    """{line: (ev, red, nondet, nondet_maybe)} of the gstore/gatomic events (policy `det`)."""
    f = run(PRE + body + "    ret;\n", det=det)
    assert kir_errors(f) == [], kir_errors(f)
    out = {}
    for e in events(f):
        if e["ev"] in ("gstore", "gatomic"):
            line = int(e["loc"].rsplit(":", 1)[1])
            out[line] = (
                e["ev"],
                e.get("red"),
                e.get("nondet"),
                e.get("nondet_maybe", False),
            )
    return out


class Red(unittest.TestCase):
    def test_red_op(self) -> None:
        for opcode, want in [
            ("red.global.add.f32", "add.f32"),
            ("red.relaxed.gpu.global.add.s32", "add.s32"),
            ("atom.global.v4.f32.add", "add.f32"),
            ("atom.global.cas.b32", "cas.b32"),
            ("red.async.relaxed.cluster.shared::cluster.mbarrier::complete_tx::bytes.add.u32", "add.u32"),
            ("cp.reduce.async.bulk.global.shared::cta.bulk_group.add.f16", "add.f16"),
            ("cp.reduce.async.bulk.global.shared::cta.bulk_group.add.noftz.bf16", "add.bf16"),
        ]:  # fmt: skip
            self.assertEqual(ops.red_op(opcode), want, opcode)
        # a TMA reduce: the type from the descriptor, else the op alone
        tma = "cp.reduce.async.bulk.tensor.2d.global.shared::cta.add.tile.bulk_group"
        self.assertEqual(ops.red_op(tma, "f32"), "add.f32")
        self.assertEqual(ops.red_op(tma), "add")

    def test_atom_and_red_events(self) -> None:
        w = writes("""
    .loc 1 5 0
    red.global.add.f32 [%rd3], %f1;
    .loc 1 6 0
    atom.global.add.u32 %r2, [%rd3], 1;
    .loc 1 7 0
    atom.global.exch.b32 %r3, [%rd3], %r1;
    .loc 1 8 0
    st.global.u32 [%rd3], %r1;
""")
        self.assertEqual(w[5], ("gatomic", "add.f32", None, False))
        self.assertEqual(w[6][:2], ("gatomic", "add.u32"))
        self.assertEqual(w[7], ("gstore", None, None, False))  # an exchange is a store
        self.assertEqual(w[8], ("gstore", None, None, False))

    def test_opt_in(self) -> None:
        body = """
    atom.global.add.u32 %r2, [%rd3], 1;
    .loc 1 5 0
    red.global.add.f32 [%rd3], %f1;
    .loc 1 6 0
    st.global.u32 [%rd3], %r2;
"""
        self.assertEqual(writes(body, det=False), {1: ("gatomic", None, None, False),
                                                   5: ("gatomic", None, None, False),
                                                   6: ("gstore", None, None, False)})  # fmt: skip
        self.assertEqual(writes(body)[5][1], "add.f32")


class Nondet(unittest.TestCase):
    def test_sources_and_flow(self) -> None:
        w = writes("""
    atom.global.add.u32 %r2, [%rd3], 1;
    .loc 1 10 0
    st.global.u32 [%rd3], %r2;
    add.s32 %r3, %r2, 7;
    .loc 1 11 0
    red.global.add.u32 [%rd3], %r3;
    mov.u32 %r4, %clock;
    .loc 1 12 0
    st.global.u32 [%rd3], %r4;
    selp.b32 %r5, %r4, %r1, %p1;
    .loc 1 13 0
    st.global.u32 [%rd3], %r5;
    setp.lt.u32 %p2, %r4, 100;
    selp.b32 %r6, 1, 2, %p2;
    .loc 1 14 0
    st.global.u32 [%rd3], %r6;
    mov.u32 %r7, %r1;
    @%p1 mov.u32 %r7, %r2;
    .loc 1 15 0
    st.global.u32 [%rd3], %r7;
    mov.u32 %r2, %r1;
    .loc 1 16 0
    st.global.u32 [%rd3], %r2;
    st.shared.u32 [smem], %r4;
    ld.shared.u32 %r8, [smem];
    .loc 1 17 0
    st.global.u32 [%rd3], %r8;
""")
        atom = "the result of atom.global.add.u32 at fbcode/k.py:"
        self.assertTrue(w[10][2].startswith(atom))
        self.assertFalse(w[10][3])  # on every path
        self.assertTrue(w[11][2].startswith(atom))  # through add
        self.assertEqual(w[12][2:], ("%clock at fbcode/k.py:11", False))
        self.assertTrue(w[13][3])  # selp, one tainted arm: some paths
        self.assertEqual(
            w[14][2:], ("%clock at fbcode/k.py:11", False)
        )  # tainted condition
        self.assertTrue(w[15][3])  # a guarded move of a tainted value: some paths
        self.assertEqual(w[16][2:], (None, False))  # redefined
        self.assertEqual(
            w[17][2:], ("%clock at fbcode/k.py:11", False)
        )  # a shared cell

    def test_more_sources(self) -> None:
        w = writes("""
    mov.u32 %r2, %clock_hi;
    .loc 1 10 0
    st.global.u32 [%rd3], %r2;
    mov.u32 %r3, %gridid;
    .loc 1 11 0
    st.global.u32 [%rd3], %r3;
    mov.u32 %r4, %pm0;
    .loc 1 12 0
    st.global.u32 [%rd3], %r4;
    mov.u32 %r5, %ctaid.x;
    .loc 1 13 0
    st.global.u32 [%rd3], %r5;
""")
        self.assertEqual(
            [w[n][2].split()[0] for n in (10, 11, 12)], ["%clock_hi", "%gridid", "%pm0"]
        )
        self.assertEqual(w[13][2], None)  # %ctaid: only with CLC

    def test_scalar_atomic_broadcast(self) -> None:
        # Triton's tl.atomic_add on a scalar: one thread's atom, its result through shared
        # memory to every thread (LoadStoreOpToLLVM.cpp, AtomicRMWOpConversion)
        w = writes("""
    setp.eq.s32 %p3, %r1, 0;
    @%p3 atom.global.gpu.acq_rel.add.u32 %r2, [%rd1], 1;
    mov.u32 %r5, smem;
    @%p3 st.shared.b32 [%r5], %r2;
    bar.sync 0;
    ld.shared.u32 %r6, [%r5];
    .loc 1 10 0
    st.global.b32 [%rd3], %r6;
    @%p3 st.shared.b32 [%r5+4], %r2;
    st.shared.b32 [smem+4], %r1;
    ld.shared.u32 %r7, [%r5+4];
    .loc 1 11 0
    st.global.b32 [%rd3], %r7;
    @%p3 st.shared.b32 [%r5+8], %r2;
    st.shared.b32 [%rd3], %r1;
    ld.shared.u32 %r8, [%r5+8];
    .loc 1 12 0
    st.global.b32 [%rd3], %r8;
""")
        self.assertTrue(w[10][2].startswith("the result of atom.global"))
        self.assertFalse(w[10][3])  # on every path
        self.assertEqual(w[11][2:], (None, False))  # the cell written again
        self.assertTrue(
            w[12][3]
        )  # a shared write the pass does not resolve: some paths

    def test_ctaid_under_clc(self) -> None:
        # the pass alone: the minimal kernel's CLC query is no complete CLC protocol
        text = kernel(
            PRE
            + """
    mov.u32 %r2, %ctaid.x;
    .loc 1 10 0
    st.global.u32 [%rd3], %r2;
    @%p1 clusterlaunchcontrol.try_cancel.async.shared::cta.mbarrier::complete_tx::bytes.b128 [smem], [smem+16];
    ret;
"""
        )
        fn = parse.parse(text).function("k")
        got = nondet.analyze(C.build(fn), {}, {"smem"})
        self.assertEqual(
            sorted(got.values()), [("%ctaid.x at unknown in a kernel with CLC", True)]
        )


if __name__ == "__main__":
    unittest.main()
