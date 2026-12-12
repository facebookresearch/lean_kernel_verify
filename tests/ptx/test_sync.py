# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Tests of the PTX core's synchronization rules (frontend/ptx/sync.py and the mbarrier,
named-barrier and loop rules) through translate() on hand-written PTX.

    python3 -I tests/ptx/test_sync.py      (or the buck target :test_sync)

tcgen05: alloc/dealloc/relinquish/ld/st/wait/cp/shift/mma emit nothing in P0, ld's
registers are Data, a .sync.aligned form under a lane condition is refused, commit is a
commit_arrive per issuing thread, a multicast commit and cta_group::2 need a cluster
(test_cluster.py). CLC: the
try_cancel/query/get_first_ctaid sequence of Triton's CLC (evaluated over a schedule;
the per-axis get_first_ctaid::x/::y/::z too), the role prologue, a cluster's response
multicast to every CTA (`cta_mask`; a try_cancel without .multicast::cluster::all refused
there), refusals of other
response uses (a response read elsewhere than the try_cancel's address or before a wait
on its mbarrier, an unpredicated get_first_ctaid) and of CuTe CLC. Named barriers,
fences and griddepcontrol emit nothing; the cluster-scope forms are in test_cluster.py;
relaxed arrive is refused; mbarrier.inval
ends a private synchronous cycle (init, commit, wait, inval in each loop iteration),
which is removed, else it is an `inval` event (KIR change 26), refused only at a dynamic
offset; parts of a CuTe role that emit nothing are
merged. Pipelines: a
wait in a loop with stage and phase slots, the LSR form of `fulls[blk % 2]` (also an
integer slot whose entry holds the array's start: an induction variable), a barrier
index computed after a loop from registers the loop defines (also after a guarded loop,
through an if-merged variable), an smem descriptor (bit
operations on a shared address) carried in a loop; a select between two arrays on a
uniform condition (an `if` of two events). Peeks (CUTLASS's try_wait before the wait it
may skip): translated as failing, the wait under an assume naming the peek its flag holds
(through `mov.pred`/`not.pred` flags, a constant flag needing none, address computation
before the wait loop, quack's loop entered at two blocks); other uses refused.
"""

import json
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

from ...frontend.ptx import sync as S  # noqa: E402
from .fixtures.kernels import (  # noqa: E402
    evaluate,
    events,
    kir_errors,
    run,
    statements,
)

# thread id, n, the shared array, warp, thread 0, warp 0, the pointer x.
PRE = """
    mov.u32 %r1, %tid.x;
    ld.param.b32 %r2, [k_param_1];
    mov.u32 %r10, smem;
    shr.u32 %r3, %r1, 5;
    setp.eq.s32 %p12, %r1, 0;
    setp.eq.s32 %p11, %r3, 0;
    ld.param.u64 %rd1, [k_param_0];
"""


def sync(body, **kw):
    return run(PRE + body + "\n    ret;\n", **kw)


def refusal(f) -> str:
    return f.refusals[0]["msg"] if f.refusals else ""


def placed(f, bar: str, idx: int):
    """(array, index) of the slot that holds index `idx` of array `bar`, as Lean's slotOf
    resolves it by the arrays' places (kir.md change 25); None if no array holds it."""
    arrays = {b["name"]: b for b in f.barriers}
    p = arrays[bar]["place"]
    a = p["off"] + 8 * idx
    for b in f.barriers:
        q, n = b["place"], b["num"]["v"]
        if (
            q["sym"] == p["sym"]
            and q["off"] <= a < q["off"] + 8 * n
            and (a - q["off"]) % 8 == 0
        ):
            return b["name"], (a - q["off"]) // 8
    return None


TCGEN05 = """
    @%p12 mbarrier.init.shared::cta.b64 [%r10], 1;
    @%p11 tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%r10+16], 128;
    @%p11 tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;
    ld.shared.b32 %r20, [%r10+16];
    tcgen05.ld.sync.aligned.32x32b.x2.b32 {%r21, %r22}, [%r20];
    tcgen05.wait::ld.sync.aligned;
    tcgen05.st.sync.aligned.32x32b.x1.b32 [%r20], {%r21};
    tcgen05.wait::st.sync.aligned;
    tcgen05.fence::before_thread_sync;
    @%p12 tcgen05.mma.cta_group::1.kind::f16 [%r20], %rd5, %rd6, %r24, %p14;
    @%p12 tcgen05.cp.cta_group::1.128x256b [%r20], %rd5;
    @%p12 tcgen05.shift.cta_group::1.down [%r20];
    @%p12 tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%r10];
    @%p11 tcgen05.dealloc.cta_group::1.sync.aligned.b32 %r20, 128;
"""


class Tcgen05(unittest.TestCase):
    def test_p0_no_ops_and_commit(self):
        for family in ("ttgir", "cute"):
            f = sync(TCGEN05, family=family)
            self.assertEqual(f.refusals, [])
            evs = [(e["ev"], e["bar"]) for e in events(f)]
            self.assertEqual(evs, [("bar_init", "mbar_0"), ("commit_arrive", "mbar_0")])
            self.assertEqual(kir_errors(f), [])

    def test_commit_per_issuing_thread(self):
        f = sync("""
    @%p12 mbarrier.init.shared::cta.b64 [%r10], 4;
    elect.sync %r23|%p13, -1;
    @%p13 tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%r10];
""")
        loop = [s for s in f.roles[0]["body"] if s["op"] == "for"]
        self.assertEqual(loop[0]["ub"]["v"], 4)  # one per warp: the elected lanes
        self.assertEqual(loop[0]["body"][0]["ev"], "commit_arrive")
        self.assertEqual(kir_errors(f), [])

    def test_ld_registers_are_data(self):
        f = sync("""
    @%p12 mbarrier.init.shared::cta.b64 [%r10], 1;
    tcgen05.ld.sync.aligned.32x32b.x1.b32 {%r21}, [%r20];
    add.s32 %r25, %r10, %r21;
    @%p12 mbarrier.arrive.shared::cta.b64 _, [%r25];
""")
        self.assertIn("tcgen05.ld", refusal(f))
        self.assertIn("slice soundness", refusal(f))

    def test_refusals(self):
        f = sync("""
    setp.lt.u32 %p16, %r1, 16;
    @%p16 tcgen05.wait::ld.sync.aligned;
""")
        self.assertIn("differs between the lanes of a warp", refusal(f))
        f = sync("""
    @%p12 mbarrier.init.shared::cta.b64 [%r10], 1;
    @%p12 tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.multicast::cluster.b64 [%r10], %rs1;
""")
        self.assertIn("multicast tcgen05.commit outside a cluster", refusal(f))
        f = sync(
            "    @%p12 tcgen05.mma.cta_group::2.kind::f16 [%r20], %rd5, %rd6, %r24, %p14;"
        )
        self.assertIn("cta_group::2", refusal(f))


# CUTLASS's peek (consumer_try_wait / producer_try_acquire): a
# try_wait outside a wait loop whose predicate only guards a branch around the blocking
# wait on the same mbarrier and phase; the warp-0 guard around it is CuTe's leader test.
PEEK = """
    @%p12 mbarrier.init.shared::cta.b64 [%r10], 1;
    @%p12 mbarrier.arrive.shared::cta.b64 _, [%r10];
    mov.u32 %r20, 0;
    mov.pred %p5, -1;
    @!%p11 bra NOPEEK;
    mbarrier.try_wait.parity.shared::cta.b64 %p5, [%r10], %r20;
NOPEEK:
    @%p5 bra SKIP;
{
    .reg .pred P1;
WAIT:
    mbarrier.try_wait.parity.shared::cta.b64 P1, [%r10], PH;
    @!P1 bra.uni WAIT;
}
SKIP:
    mul.wide.s32 %rd2, %r1, 4;
    add.s64 %rd3, %rd1, %rd2;
    st.global.b32 [%rd3], %r1;
"""


# quack's producer_try_acquire: the peek of the next iteration's stage in a block that the
# loop's latch and its preheader both reach next to its test (irreducible flow before node
# splitting); its result reaches the branch through `not.pred` twice, the latch resets the
# flag to a constant register when no iteration follows, and the wait's address is
# computed between the branch and the wait loop.
QUACK_PEEK = """
    @%p12 mbarrier.init.shared::cta.b64 [%r10], 1;
    @%p12 mbarrier.arrive.shared::cta.b64 _, [%r10];
    mov.u32 %r20, 0;
    mov.u32 %r21, 0;
    mov.pred %p6, 0;
    mov.pred %p7, %p6;
    setp.lt.s32 %p8, %r2, 1;
    @%p8 bra HEAD;
PEEK:
    add.s32 %r22, %r10, 0;
    mbarrier.try_wait.parity.shared::cta.b64 %p5, [%r22], %r20;
    not.pred %p7, %p5;
HEAD:
    setp.ge.s32 %p9, %r21, %r2;
    @%p9 bra DONE;
    not.pred %p13, %p7;
    @%p13 bra SKIP;
    add.s32 %r23, %r10, 0;
{
    .reg .pred P1;
LAB_WAIT:
    mbarrier.try_wait.parity.shared::cta.b64 P1, [%r23], PH, 10000000;
    @P1 bra.uni WDONE;
    bra.uni LAB_WAIT;
WDONE:
}
SKIP:
    @%p12 mbarrier.arrive.shared::cta.b64 _, [%r10];
    mul.wide.s32 %rd2, %r21, 4;
    add.s64 %rd3, %rd1, %rd2;
    @%p12 st.global.b32 [%rd3], %r21;
    xor.b32 %r20, %r20, 1;
    add.s32 %r21, %r21, 1;
    setp.gt.s32 %p14, %r2, %r21;
    mov.pred %p7, %p6;
    @%p14 bra PEEK;
    bra.uni HEAD;
DONE:
"""


class Peeks(unittest.TestCase):
    def test_flags_through_moves_and_the_computation_before_the_wait(self):
        f = sync(QUACK_PEEK.replace("PH", "%r20"), family="cute")
        self.assertEqual(f.refusals, [])
        self.assertEqual(kir_errors(f), [])
        for n, phases in ((3, [0, 1, 0]), (0, [])):
            trace = evaluate(f, {"n": n, "x": 0}, role=0)
            got = [t for t in trace if t[0] in ("wait", "assume")]
            self.assertEqual([t[3] for t in got], phases)
            self.assertEqual([t[2] for t in trace if t[0] == "gstore"],
                             [[k] for k in range(n)])  # fmt: skip
        # the wait on another phase than the peek's: the assume stops the role
        f = sync(QUACK_PEEK.replace("PH", "1"), family="cute")
        got = [
            t
            for t in evaluate(f, {"n": 3, "x": 0}, role=0)
            if t[0] in ("wait", "assume")
        ]
        self.assertEqual([t[0] for t in got], ["assume"])

    def test_the_assume_names_the_peek_the_flag_holds(self):
        # two peeks joined by a move on one path: the flag at the branch holds the first
        # peek's result (slot 0) unless the move ran (then the second's, slot 1); the wait
        # is on slot 1, so its assume holds only where the move ran, whichever peek ran last
        f = sync(
            """
    @%p12 mbarrier.init.shared::cta.b64 [%r10], 1;
    add.s32 %r22, %r10, 8;
    @%p12 mbarrier.init.shared::cta.b64 [%r22], 1;
    @%p12 mbarrier.arrive.shared::cta.b64 _, [%r10];
    @%p12 mbarrier.arrive.shared::cta.b64 _, [%r22];
    mov.u32 %r20, 0;
    mbarrier.try_wait.parity.shared::cta.b64 %p5, [%r10], %r20;
    mbarrier.try_wait.parity.shared::cta.b64 %p6, [%r22], %r20;
    setp.eq.s32 %p8, %r2, 0;
    @%p8 bra JOIN;
    mov.pred %p5, %p6;
JOIN:
    @%p5 bra SKIP;
{
    .reg .pred P1;
WAIT:
    mbarrier.try_wait.parity.shared::cta.b64 P1, [%r22], %r20;
    @!P1 bra.uni WAIT;
}
SKIP:
    st.global.b32 [%rd1], %r1;
""",
            family="cute",
        )
        self.assertEqual(f.refusals, [])
        self.assertEqual(kir_errors(f), [])
        for n, want in ((0, ["assume"]), (1, ["wait"])):
            got = [t[0] for t in evaluate(f, {"n": n, "x": 0}, role=0)
                   if t[0] in ("wait", "assume")]  # fmt: skip
            self.assertEqual(got, want)

    def test_a_flag_holding_a_constant_needs_no_peek(self):
        # the flag holds the peek's result (phase 0) where n == 0, else a constant "not
        # complete": the wait (phase 1) runs then on hardware too, and its assume holds
        f = sync(
            """
    @%p12 mbarrier.init.shared::cta.b64 [%r10], 1;
    @%p12 mbarrier.arrive.shared::cta.b64 _, [%r10];
    mov.u32 %r20, 0;
    mbarrier.try_wait.parity.shared::cta.b64 %p5, [%r10], %r20;
    setp.eq.s32 %p8, %r2, 0;
    @%p8 bra JOIN;
    mov.pred %p5, 0;
JOIN:
    @%p5 bra SKIP;
{
    .reg .pred P1;
WAIT:
    mbarrier.try_wait.parity.shared::cta.b64 P1, [%r10], 1;
    @!P1 bra.uni WAIT;
}
SKIP:
    st.global.b32 [%rd1], %r1;
""",
            family="cute",
        )
        self.assertEqual(f.refusals, [])
        for n, want in ((0, ["assume"]), (1, ["wait"])):
            got = [t[0] for t in evaluate(f, {"n": n, "x": 0}, role=0)
                   if t[0] in ("wait", "assume")]  # fmt: skip
            self.assertEqual(got, want)

    def test_triton_wait_loop_through_an_integer(self):
        # Triton's wait: a first try_wait (a peek) skipping the loop, then `L: try_wait p;
        # r = p ? 1 : 0; @(r == 0) bra L`, the predicate passed through an integer
        body = """
    @%p12 mbarrier.init.shared::cta.b64 [%r10], 1;
    @%p12 mbarrier.arrive.shared::cta.b64 _, [%r10];
    mov.u32 %r20, 0;
{
    .reg .pred p;
    mbarrier.try_wait.parity.shared::cta.b64 p, [%r10], %r20;
    selp.u32 %r21, 1, 0, p;
}
    setp.ne.b32 %p5, %r21, 0;
    @%p5 bra DONE;
LOOP:
{
    .reg .pred p;
    mbarrier.try_wait.parity.shared::cta.b64 p, [%r10], %r20;
    selp.u32 %r22, 1, 0, p;
}
    setp.eq.b32 %p6, %r22, 0;
    @%p6 bra LOOP;
DONE:
    st.global.b32 [%rd1], %r1;
"""
        f = sync(body)
        self.assertEqual(f.refusals, [])
        self.assertEqual(kir_errors(f), [])
        got = [
            t[0] for t in evaluate(f, {"n": 1, "x": 0}) if t[0] in ("wait", "assume")
        ]
        self.assertEqual(got, ["wait"])
        # a loop that repeats while the try_wait succeeds is no wait loop
        f = sync(body.replace("setp.eq.b32 %p6", "setp.ne.b32 %p6"))
        self.assertIn("try_wait", refusal(f))

    def test_flag_rules_refuse_the_rest(self):
        body = QUACK_PEEK.replace("PH", "%r20")
        for what, b in {
            "flag read elsewhere": body.replace("DONE:\n", "DONE:\n    selp.b32 %r25, 1, 0, %p7;\n"
                                                "    add.s32 %r1, %r1, %r25;\n"),
            "taken when the peek failed": body.replace("not.pred %p13, %p7;", "mov.pred %p13, %p7;"),
            "another writer of data": body.replace("    mov.pred %p7, %p6;\n    @%p14",
                                                   "    setp.ne.s32 %p7, %r2, 5;\n    @%p14"),
            "computation live after the skip": body.replace("@%p12 st.global.b32 [%rd3], %r21;",
                                                            "@%p12 st.global.b32 [%rd3], %r23;"),
            "a store before the wait": body.replace("    add.s32 %r23, %r10, 0;\n",
                                                    "    add.s32 %r23, %r10, 0;\n    st.global.b32 [%rd1], %r1;\n"),
            "a flag of both polarities": body.replace("    mov.pred %p7, %p6;\n    @%p14",
                                                      "    mov.pred %p7, %p5;\n    @%p14"),
        }.items():  # fmt: skip
            with self.subTest(what):
                self.assertNotEqual(b, body)
                f = sync(b, family="cute")
                self.assertIn("try_wait", refusal(f))

    def test_peek_and_the_wait_it_skips(self):
        f = sync(PEEK.replace("PH", "%r20"), family="cute")
        self.assertEqual(f.refusals, [])
        self.assertEqual(kir_errors(f), [])
        names = [r["name"] for r in f.roles]
        self.assertEqual(names, ["warps0_0", "warps1_3"])
        # warp 0 peeks (taken as failing) and waits, under the assume that the wait is on
        # the peek's mbarrier and phase; warps 1-3 skip the wait (their predicate is -1).
        got = [
            t
            for t in evaluate(f, {"n": 3, "x": 0}, role=0)
            if t[0] in ("wait", "assume")
        ]
        self.assertEqual([t[0] for t in got], ["wait"])
        got = [
            t
            for t in evaluate(f, {"n": 3, "x": 0}, role=1)
            if t[0] in ("wait", "assume")
        ]
        self.assertEqual(got, [])

    def test_inline_asm_wait_whose_exit_label_is_the_skip_target(self):
        # CuTe's wait loop: `{ L: try_wait P1; @P1 bra.uni DONE; bra.uni L; DONE: }`; the
        # branch's target labels the same (empty) position as DONE: one block (cfg alias)
        body = PEEK.replace("PH", "%r20").replace(
            "WAIT:\n    mbarrier.try_wait.parity.shared::cta.b64 P1, [%r10], %r20;\n"
            "    @!P1 bra.uni WAIT;\n}\nSKIP:\n",
            "LAB_WAIT:\n    mbarrier.try_wait.parity.shared::cta.b64 P1, [%r10], %r20, 10000000;\n"
            "    @P1 bra.uni DONE;\n    bra.uni LAB_WAIT;\nDONE:\n}\nSKIP:\n",
        )
        self.assertIn("bra.uni DONE", body)
        f = sync(body, family="cute")
        self.assertEqual(f.refusals, [])
        got = [
            t
            for t in evaluate(f, {"n": 3, "x": 0}, role=0)
            if t[0] in ("wait", "assume")
        ]
        self.assertEqual([t[0] for t in got], ["wait"])

    def test_a_wait_on_another_phase_breaks_the_assume(self):
        f = sync(PEEK.replace("PH", "1"), family="cute")
        self.assertEqual(f.refusals, [])
        got = [
            t
            for t in evaluate(f, {"n": 3, "x": 0}, role=0)
            if t[0] in ("wait", "assume")
        ]
        self.assertEqual([t[0] for t in got], ["assume"])  # the role stops there
        self.assertIn("waits on that peek's mbarrier and phase", got[0][1])

    def test_other_uses_stay_refused(self):
        body = PEEK.replace("PH", "%r20")
        for what, b in {
            "read elsewhere": body.replace("NOPEEK:\n", "NOPEEK:\n    selp.b32 %r21, 1, 0, %p5;\n"
                                           "    add.s32 %r1, %r1, %r21;\n"),
            "skips more than the wait": body.replace("SKIP:\n", "    st.global.b32 [%rd1], %r1;\nSKIP:\n"),
            "negated branch": body.replace("@%p5 bra SKIP", "@!%p5 bra SKIP"),
            "relaxed peek": body.replace("mbarrier.try_wait.parity.shared::cta.b64 %p5",
                                         "mbarrier.try_wait.parity.relaxed.cta.shared::cta.b64 %p5"),
        }.items():  # fmt: skip
            with self.subTest(what):
                f = sync(b, family="cute")
                self.assertIn("try_wait", refusal(f))


# Triton's CLC loop: try_cancel by thread 0 (of the CTA ranked 0 in its cluster), wait,
# query, and the tile it returns stored by thread 0 until the schedule says -1.
CLC = """
    @%p12 mbarrier.init.shared::cta.b64 [%r10], 1;
    mov.b32 %r30, 0;
LOOP:
    @%p12 mbarrier.arrive.expect_tx.shared::cta.b64 _, [%r10], 16;
{
    .reg .u32 first;
    .reg .pred pf;
    .reg .pred pi;
    mov.u32 first, %cluster_ctaid.x;
    setp.u32.eq pf, first, 0x0;
    and.pred pi, %p12, pf;
    @pi clusterlaunchcontrol.try_cancel.async.shared::cta.mbarrier::complete_tx::bytes.multicast::cluster::all.b128 [%r10+16], [%r10];
}
{
    .reg .pred P1;
WAIT:
    mbarrier.try_wait.parity.shared::cta.b64 P1, [%r10], %r30;
    @!P1 bra.uni WAIT;
}
    xor.b32 %r30, %r30, 1;
    mov.u32 %r31, 0;
    mov.u32 %r32, 0;
{
    .reg .b128 clc_result;
    .reg .pred p1;
    mov.s32 %r31, -1;
    mov.s32 %r32, -1;
    ld.shared.b128 clc_result, [%r10+16];
    clusterlaunchcontrol.query_cancel.is_canceled.pred.b128 p1, clc_result;
    @p1 clusterlaunchcontrol.query_cancel.get_first_ctaid.v4.b32.b128 {%r31, %r32, %r33, _}, clc_result;
}
    setp.ne.s32 %p17, %r31, -1;
    and.pred %p18, %p17, %p12;
    add.s32 %r34, %r31, %r32;
    mul.wide.s32 %rd2, %r34, 4;
    add.s64 %rd3, %rd1, %rd2;
    @%p18 st.global.b32 [%rd3], %r1;
    @%p17 bra LOOP;
"""


class Clc(unittest.TestCase):
    def test_schedule_model(self):
        f = sync(CLC)
        self.assertEqual(f.refusals, [])
        self.assertTrue(f.clc)
        body = f.roles[0]["body"]
        self.assertEqual(
            body[0],
            {"op": "let", "var": "__clc_k", "expr": {"e": "const", "w": 32, "v": 0}},
        )
        self.assertEqual(
            (body[1]["op"], body[1]["cond"]["a"]["tensor"]), ("if", "__clc_launched")
        )
        (load,) = events(f, "tma_load")
        self.assertEqual(
            (load["desc"], load["coords"]),
            ("__clc_response", [{"e": "const", "w": 32, "v": 0}]),
        )
        self.assertEqual(kir_errors(f), [])
        sched = {(0, 0): 5, (0, 1): 7, (0, 2): -1}
        trace = evaluate(
            f, {"n": 1}, metadata={"__clc_launched": [1], "__clc_schedule": sched}
        )
        self.assertEqual(
            [t for t in trace if t[0] == "gstore"],
            [("gstore", "x", [5]), ("gstore", "x", [7])],
        )
        self.assertEqual(
            [t[3] for t in trace if t[0] == "wait"], [0, 1, 0]
        )  # phase flips
        self.assertEqual(len([t for t in trace if t[0] == "tma_load"]), 3)
        self.assertEqual(
            evaluate(
                f, {"n": 1}, metadata={"__clc_launched": [0], "__clc_schedule": sched}
            ),
            [],
        )

    def test_clusters(self):
        # a cluster of 2: the response lands in both CTAs (cta_mask 3); without
        # .multicast::cluster::all only in the asking CTA, which a cluster of more than one
        # CTA refuses (and a cluster of one takes)
        f = sync(CLC, cluster=(2, 1, 1))
        self.assertEqual(f.refusals, [])
        (load,) = events(f, "tma_load")
        self.assertEqual(load["cta_mask"], {"e": "const", "w": 32, "v": 3})
        self.assertEqual(kir_errors(f), [])
        self.assertNotIn("cta_mask", events(sync(CLC), "tma_load")[0])
        plain = CLC.replace(".multicast::cluster::all", "")
        self.assertEqual(sync(plain).refusals, [])
        self.assertIn(
            "without .multicast::cluster::all", refusal(sync(plain, cluster=(2, 1, 1)))
        )

    def test_response_of_the_asking_cta_only(self):
        # without .multicast::cluster::all the response lands in the asking CTA alone: one
        # fixed CTA of each cluster (by its rank) may ask, and only it may query (quack's
        # scheduler warp of rank 0 asks and relays what it decodes); a peer that waits for
        # such a response never gets its bytes, which P0-4 finds (tests/lean cluster_clc_local)
        plain = CLC.replace(".multicast::cluster::all", "")
        rank0 = (
            plain.replace(
                "    mov.b32 %r30, 0;\nLOOP:",
                "    mov.u32 %r41, %cluster_ctaid.x;\n    setp.ne.u32 %p21, %r41, 0;\n"
                "    @%p21 bra DONE;\n    mov.b32 %r30, 0;\nLOOP:",
            )
            + "DONE:\n"
        )
        self.assertNotEqual(rank0, plain + "DONE:\n")
        f = sync(rank0, cluster=(2, 1, 1))
        self.assertEqual(f.refusals, [])
        (load,) = events(f, "tma_load")
        self.assertNotIn("cta_mask", load)
        self.assertEqual(kir_errors(f), [])
        # every CTA of the cluster asks: each would claim a cluster of its own
        every = plain.replace("and.pred pi, %p12, pf;", "mov.pred pi, %p12;")
        self.assertNotEqual(every, plain)
        self.assertIn(
            "issued by other than one fixed CTA",
            refusal(sync(every, cluster=(2, 1, 1))),
        )
        # a CTA that does not ask queries
        self.assertIn("does not answer", refusal(sync(plain, cluster=(2, 1, 1))))
        # a condition on the cluster (its index in the grid: the same in each of its CTAs)
        # selects clusters, not CTAs: around both the try_cancel and the query (quack's
        # scheduler loop, skipped by a cluster with no first tile) the asker stays one fixed
        # CTA; on the try_cancel alone, the clusters that do not ask query anyway
        skip = "    mov.u32 %r42, %clusterid.x;\n    setp.ge.u32 %p22, %r42, %r2;\n    @%p22 bra DONE;\n"
        both = rank0.replace(
            "    mov.b32 %r30, 0;\nLOOP:", skip + "    mov.b32 %r30, 0;\nLOOP:"
        )
        self.assertNotEqual(both, rank0)
        f = sync(both, cluster=(2, 1, 1))
        self.assertEqual(f.refusals, [])
        self.assertEqual(kir_errors(f), [])
        alone = rank0.replace(
            "    and.pred pi, %p12, pf;\n",
            "    and.pred pi, %p12, pf;\n    mov.u32 %r43, %clusterid.x;\n"
            "    setp.eq.u32 %p23, %r43, 0;\n    and.pred pi, pi, %p23;\n",
        )
        self.assertNotEqual(alone, rank0)
        self.assertIn(
            "in the clusters that ask", refusal(sync(alone, cluster=(2, 1, 1)))
        )
        # a condition on the CTA's index in the grid itself is neither: refused
        grid = rank0.replace(
            "mov.u32 %r41, %cluster_ctaid.x;", "mov.u32 %r41, %ctaid.x;"
        )
        self.assertNotEqual(grid, rank0)
        self.assertIn(
            "issued by other than one fixed CTA", refusal(sync(grid, cluster=(2, 1, 1)))
        )
        # nor is a condition that differs between the CTAs of a cluster but names no fixed
        # rank (the rank against a parameter), around both the try_cancel and the query: it
        # selects no clusters, so the asker is not known to be one CTA
        ranked = rank0.replace(
            "    mov.b32 %r30, 0;\nLOOP:",
            "    setp.ge.u32 %p24, %r41, %r2;\n    @%p24 bra DONE;\n    mov.b32 %r30, 0;\nLOOP:",
        )
        self.assertNotEqual(ranked, rank0)
        self.assertIn(
            "issued by other than one fixed CTA",
            refusal(sync(ranked, cluster=(2, 1, 1))),
        )

    def test_refusals(self):
        bad = CLC.replace(
            "ld.shared.b128 clc_result", "mov.b64 %rd9, 0;\n    ld.shared.b64 %rd9"
        )
        self.assertIn("not a CLC response", refusal(sync(bad)))
        bad = CLC.replace(
            "clusterlaunchcontrol.query_cancel.is_canceled.pred.b128 p1, clc_result;",
            "",
        )
        bad = bad.replace("@p1 clusterlaunchcontrol", "clusterlaunchcontrol")
        self.assertIn("no is_canceled queried", refusal(sync(bad)))
        bad = CLC.replace(
            "clusterlaunchcontrol.query_cancel.is_canceled",
            "@%p12 clusterlaunchcontrol.query_cancel.is_canceled",
        )
        self.assertIn("CLC query under a condition", refusal(sync(bad)))

    def test_response_read_where_and_when_try_cancel_writes_it(self):
        """The queried response must be the try_cancel's: read from its address, after a
        wait on its mbarrier; get_first_ctaid must be predicated by is_canceled's p."""
        bad = CLC.replace(
            "[%r10+16];\n    clusterlaunchcontrol.query",
            "[%r10+48];\n    clusterlaunchcontrol.query",
        )
        self.assertIn("from an address no try_cancel writes", refusal(sync(bad)))
        wait = CLC[CLC.index("{\n    .reg .pred P1;") : CLC.index("    xor.b32 %r30")]
        read = CLC[
            CLC.index("    mov.u32 %r31, 0;") : CLC.index("    setp.ne.s32 %p17")
        ]
        flip = "    xor.b32 %r30, %r30, 1;\n"
        moved = CLC.replace(wait + flip + read, read + wait + flip)
        self.assertNotEqual(moved, CLC)
        self.assertIn(
            "before a wait on its try_cancel's mbarrier", refusal(sync(moved))
        )
        # unpredicated, its result is defined only where is_canceled holds: a use that
        # runs whether or not (here the loop's exit test) is data
        bad = CLC.replace(
            "@p1 clusterlaunchcontrol.query_cancel.get_first_ctaid",
            "clusterlaunchcontrol.query_cancel.get_first_ctaid",
        )
        self.assertIn("reaches", refusal(sync(bad)))
        bad = CLC.replace(
            "@p1 clusterlaunchcontrol.query_cancel.get_first_ctaid",
            "@%p12 clusterlaunchcontrol.query_cancel.get_first_ctaid",
        )
        self.assertIn("not predicated by the is_canceled result", refusal(sync(bad)))

    def test_cute_query(self):
        # the CuTe DSL kernels' inline-asm query: the response read as two b64 halves and
        # packed into a b128, get_first_ctaid unpredicated (ISA-undefined unless canceled)
        # and used only where `cancelled != 0`: by a selp on it and in a branch arm that
        # skips when not canceled; CuTe policy too
        start = CLC.index("{\n    .reg .b128 clc_result;")
        query = """{
    .reg .b64 lo, hi;
    .reg .b128 r;
    .reg .pred p;
    ld.shared.v2.b64 {lo, hi}, [%r10+16];
    mov.b128 r, {lo, hi};
    clusterlaunchcontrol.query_cancel.is_canceled.pred.b128 p, r;
    selp.u32 %r35, 1, 0, p;
    clusterlaunchcontrol.query_cancel.get_first_ctaid::x.b32.b128 %r31, r;
}
    setp.eq.s32 %p19, %r35, 0;
    selp.b32 %r32, 0, %r31, %p19;
    setp.ne.s32 %p17, %r35, 0;
    @%p19 bra SKIP;
    add.s32 %r34, %r31, %r32;
    mul.wide.s32 %rd2, %r34, 4;
    add.s64 %rd3, %rd1, %rd2;
    @%p12 st.global.b32 [%rd3], %r1;
SKIP:
    @%p17 bra LOOP;
"""
        cute = CLC[:start] + query
        # the CuTe DSL's own query (quack's tile scheduler): two 64-bit loads, the response
        # packed again before each query, one coordinate at a time
        halves = """    ld.shared.u64 %rd25, [%r10+16];
    ld.shared.u64 %rd24, [%r10+24];
{
    .reg .b128 h;
    mov.b128 h, {%rd25, %rd24};
    clusterlaunchcontrol.query_cancel.is_canceled.pred.b128 %p20, h;
}
    selp.u32 %r35, 1, 0, %p20;
{
    .reg .b128 h;
    mov.b128 h, {%rd25, %rd24};
    clusterlaunchcontrol.query_cancel.get_first_ctaid::x.b32.b128 %r31, h;
}
{
    .reg .b128 h;
    mov.b128 h, {%rd25, %rd24};
    clusterlaunchcontrol.query_cancel.get_first_ctaid::y.b32.b128 %r33, h;
}
"""
        quack = CLC[:start] + halves + query[query.index("    setp.eq.s32 %p19") :]
        # quack reads the halves at the symbol plus an immediate, the try_cancel writes
        # through a register: the offsets compare by value, whatever their widths
        symbol = quack.replace("[%r10+16];\n    ld.shared.u64 %rd24, [%r10+24]",
                               "[smem+16];\n    ld.shared.u64 %rd24, [smem+24]")  # fmt: skip
        self.assertNotEqual(symbol, quack)
        sched = {(0, 0): 5, (0, 1): 7, (0, 2): -1}
        for family, text in (
            ("ttgir", cute),
            ("cute", cute),
            ("cute", quack),
            ("cute", symbol),
        ):
            f = sync(text, family=family)
            self.assertEqual(f.refusals, [], family)
            self.assertEqual(kir_errors(f), [], family)
            trace = evaluate(
                f, {"n": 1}, metadata={"__clc_launched": [1], "__clc_schedule": sched}
            )
            self.assertEqual([t for t in trace if t[0] == "gstore"],
                             [("gstore", "x", [10]), ("gstore", "x", [14])], family)  # fmt: skip
        # a use outside `cancelled != 0` (the selp on the other side, an address before the
        # branch) is data; halves out of order, or not 8 bytes apart, are no response
        for old, new in (("mov.b128 h, {%rd25, %rd24};", "mov.b128 h, {%rd24, %rd25};"),
                         ("[%r10+24]", "[%r10+32]")):  # fmt: skip
            bad = quack.replace(old, new)
            self.assertNotEqual(bad, quack)
            self.assertNotEqual(refusal(sync(bad, family="cute")), "", old)
        for old, new in (("selp.b32 %r32, 0, %r31, %p19;", "selp.b32 %r32, %r31, 0, %p19;"),
                         ("    @%p19 bra SKIP;\n", "    mul.wide.s32 %rd5, %r31, 4;\n    add.s64 %rd6, %rd1, %rd5;\n"
                                               "    @%p12 st.global.b32 [%rd6], %r1;\n    @%p19 bra SKIP;\n"),
                         ("mov.b128 r, {lo, hi};", "mov.b128 r, {hi, lo};")):  # fmt: skip
            bad = cute.replace(old, new)
            self.assertNotEqual(bad, cute)
            self.assertNotEqual(refusal(sync(bad)), "", old)

    def test_per_axis_first_ctaid(self):
        # CuTe DSL 4.6.1 asks for one coordinate at a time: the same values as the .v4 form
        v4 = "@p1 clusterlaunchcontrol.query_cancel.get_first_ctaid.v4.b32.b128 {%r31, %r32, %r33, _}, clc_result;"
        axes = "\n    ".join(f"@p1 clusterlaunchcontrol.query_cancel.get_first_ctaid::{a}.b32.b128 %r3{k}, clc_result;"
                             for k, a in ((1, "x"), (2, "y"), (3, "z")))  # fmt: skip
        f, g = sync(CLC), sync(CLC.replace(v4, axes))
        self.assertEqual(g.refusals, [])
        sched = {(0, 0): 5, (0, 1): 7, (0, 2): -1}
        meta = {"__clc_launched": [1], "__clc_schedule": sched}
        self.assertEqual(
            evaluate(g, {"n": 1}, metadata=meta), evaluate(f, {"n": 1}, metadata=meta)
        )


# TLX's CLC loop with a two-stage context (clc_create_context(2)): claim k uses response
# slot k % 2 at smem+16+16 (k % 2) and its mbarrier smem+8 (k % 2), whose phase flips every
# second claim; the query reads its slot with a counter of its own (a consumer's), and
# thread 0 stores the tile it returns until the schedule says -1.
CLC_RING = """
    @%p12 mbarrier.init.shared::cta.b64 [%r10], 1;
    @%p12 mbarrier.init.shared::cta.b64 [%r10+8], 1;
    mov.b32 %r36, 0;
    mov.b32 %r37, 0;
LOOP:
    and.b32 %r50, %r36, 1;
    shl.b32 %r51, %r50, 4;
    shl.b32 %r52, %r50, 3;
    add.s32 %r53, %r10, %r51;
    add.s32 %r54, %r10, %r52;
    shr.u32 %r55, %r36, 1;
    and.b32 %r56, %r55, 1;
    @%p12 mbarrier.arrive.expect_tx.shared::cta.b64 _, [%r54], 16;
{
    .reg .u32 first;
    .reg .pred pf;
    .reg .pred pi;
    mov.u32 first, %cluster_ctaid.x;
    setp.u32.eq pf, first, 0x0;
    and.pred pi, %p12, pf;
    @pi clusterlaunchcontrol.try_cancel.async.shared::cta.mbarrier::complete_tx::bytes.multicast::cluster::all.b128 [%r53+16], [%r54];
}
{
    .reg .pred P1;
WAIT:
    mbarrier.try_wait.parity.shared::cta.b64 P1, [%r54], %r56;
    @!P1 bra.uni WAIT;
}
    mov.u32 %r31, 0;
    mov.u32 %r32, 0;
{
    .reg .b128 clc_result;
    .reg .pred p1;
    mov.s32 %r31, -1;
    mov.s32 %r32, -1;
    and.b32 %r60, %r37, 1;
    shl.b32 %r61, %r60, 4;
    add.s32 %r62, %r10, %r61;
    ld.shared.b128 clc_result, [%r62+16];
    clusterlaunchcontrol.query_cancel.is_canceled.pred.b128 p1, clc_result;
    @p1 clusterlaunchcontrol.query_cancel.get_first_ctaid.v4.b32.b128 {%r31, %r32, %r33, _}, clc_result;
}
    setp.ne.s32 %p17, %r31, -1;
    and.pred %p18, %p17, %p12;
    add.s32 %r34, %r31, %r32;
    mul.wide.s32 %rd2, %r34, 4;
    add.s64 %rd3, %rd1, %rd2;
    @%p18 st.global.b32 [%rd3], %r1;
    add.s32 %r36, %r36, 1;
    add.s32 %r37, %r37, 1;
    @%p17 bra LOOP;
"""


class ClcRing(unittest.TestCase):
    """A response ring (sync.py _ring_site, _ring): the k-th try_cancel and the k-th query
    of a role use slot k mod S (KIR assumes), S the try_cancels' mbarrier array's slots."""

    def test_ring(self):
        f = sync(CLC_RING)
        self.assertEqual(f.refusals, [])
        assumes = [s["msg"] for r in f.roles for s in statements(r["body"])
                   if s["op"] == "assume"]  # fmt: skip
        self.assertIn("CLC response ring smem+16: the role's try_cancel number k uses slot "
                      "k mod S", assumes)  # fmt: skip
        self.assertIn("CLC response ring smem+16: the role's query number k uses slot k mod S",
                      assumes)  # fmt: skip
        self.assertEqual(kir_errors(f), [])
        sched = {(0, 0): 5, (0, 1): 7, (0, 2): 9, (0, 3): -1}
        trace = evaluate(
            f, {"n": 1}, metadata={"__clc_launched": [1], "__clc_schedule": sched}
        )
        self.assertEqual([t for t in trace if t[0] == "gstore"],
                         [("gstore", "x", [5]), ("gstore", "x", [7]), ("gstore", "x", [9])])  # fmt: skip

    def test_constant_first_request(self):
        # TLX's prefetch: request 0 before the loop at the ring's slot 0 (a constant
        # offset: the role's try_cancel 0), request k + 1 in the loop at slot (k + 1) % 2
        cancel = CLC_RING[
            CLC_RING.index("{\n    .reg .u32 first;") : CLC_RING.index(
                "{\n    .reg .pred P1;"
            )
        ]
        first = ("    @%p12 mbarrier.arrive.expect_tx.shared::cta.b64 _, [%r10], 16;\n"
                 + cancel.replace("[%r53+16], [%r54]", "[%r10+16], [%r10]"))  # fmt: skip
        body = CLC_RING.replace(
            "    mov.b32 %r36, 0;\n", first + "    mov.b32 %r36, 0;\n"
        )
        body = body.replace("    and.b32 %r50, %r36, 1;\n",
                            "    add.s32 %r38, %r36, 1;\n    and.b32 %r50, %r38, 1;\n")  # fmt: skip
        # the wait is on the slot of request k, k % 2, its phase (k / 2) & 1
        body = body.replace("[%r54], %r56;", "[%r59], %r56;").replace(
            "    shr.u32 %r55, %r36, 1;\n",
            "    and.b32 %r57, %r36, 1;\n    shl.b32 %r58, %r57, 3;\n"
            "    add.s32 %r59, %r10, %r58;\n    shr.u32 %r55, %r36, 1;\n")  # fmt: skip
        f = sync(body)
        self.assertEqual(f.refusals, [])
        self.assertEqual(kir_errors(f), [])
        sched = {(0, 0): 5, (0, 1): 7, (0, 2): 9, (0, 3): -1}
        trace = evaluate(
            f, {"n": 1}, metadata={"__clc_launched": [1], "__clc_schedule": sched}
        )
        self.assertEqual([t for t in trace if t[0] == "gstore"],
                         [("gstore", "x", [5]), ("gstore", "x", [7]), ("gstore", "x", [9])])  # fmt: skip

    def test_offsets_scaled_in_steps(self):
        # the stage index scaled in two steps (a mul, then a shl) at every site; or each
        # response offset twice its mbarrier's (x << 3) * 2, at the try_cancel and the read:
        # the strides are the products, TLX's 16 and 8
        two = (CLC_RING.replace("shl.b32 %r51, %r50, 4;", "mul.lo.u32 %r57, %r50, 2;\n    shl.b32 %r51, %r57, 3;")
               .replace("shl.b32 %r52, %r50, 3;", "mul.lo.u32 %r58, %r50, 2;\n    shl.b32 %r52, %r58, 2;")
               .replace("shl.b32 %r61, %r60, 4;", "mul.lo.u32 %r59, %r60, 4;\n    shl.b32 %r61, %r59, 2;"))  # fmt: skip
        twice = (CLC_RING.replace("shl.b32 %r51, %r50, 4;\n    shl.b32 %r52, %r50, 3;",
                                  "shl.b32 %r52, %r50, 3;\n    mul.lo.u32 %r51, %r52, 2;")
                 .replace("shl.b32 %r61, %r60, 4;", "shl.b32 %r68, %r60, 3;\n    mul.lo.u32 %r61, %r68, 2;"))  # fmt: skip
        for body in (two, twice):
            with self.subTest(two=body is two):
                f = sync(body)
                self.assertEqual(f.refusals, [])
                sched = {(0, 0): 5, (0, 1): 7, (0, 2): 9, (0, 3): -1}
                trace = evaluate(
                    f,
                    {"n": 1},
                    metadata={"__clc_launched": [1], "__clc_schedule": sched},
                )
                self.assertEqual([t for t in trace if t[0] == "gstore"],
                                 [("gstore", "x", [5]), ("gstore", "x", [7]), ("gstore", "x", [9])])  # fmt: skip

    def test_not_a_ring(self):
        # one mbarrier slot initialized: no ring, so the read keeps the one-slot address
        # check, which its own counter's address does not pass
        one = CLC_RING.replace(
            "    @%p12 mbarrier.init.shared::cta.b64 [%r10+8], 1;\n", ""
        )
        self.assertIn("from an address no try_cancel writes (response ring: the ring's "
                      "mbarrier array has one slot)", refusal(sync(one)))  # fmt: skip
        # a response slot that is not its mbarrier's: a KIR assume false on every input
        f = sync(CLC_RING.replace("shl.b32 %r52, %r50, 3;", "mov.b32 %r52, 0;"))
        self.assertEqual(f.refusals, [])
        self.assertIn("CLC response ring smem+16: a try_cancel's response slot is its "
                      "mbarrier's slot", [s["msg"] for r in f.roles for s in statements(r["body"])
                                          if s["op"] == "assume"])  # fmt: skip


# CLC_RING with its two stages laid out apart (a struct of stages, as a megakernel's stage
# areas): stage s has its mbarrier at smem+40 s and its response slot at smem+16+48 s.
CLC_RING_APART = (
    CLC_RING.replace("[%r10+8], 1;", "[%r10+40], 1;")
    .replace("shl.b32 %r51, %r50, 4;", "mul.lo.u32 %r51, %r50, 48;")
    .replace("shl.b32 %r52, %r50, 3;", "mul.lo.u32 %r52, %r50, 40;")
    .replace("shl.b32 %r61, %r60, 4;", "mul.lo.u32 %r61, %r60, 48;")
)


class ClcRingApart(unittest.TestCase):
    """A response ring whose stages lie apart (sync.py _ring_site, _ring): the strides of the
    response slots and of the mbarriers come from the sites' scaled offsets."""

    def test_ring(self):
        f = sync(CLC_RING_APART)
        self.assertEqual(f.refusals, [])
        self.assertEqual(kir_errors(f), [])
        sched = {(0, 0): 5, (0, 1): 7, (0, 2): 9, (0, 3): -1}
        trace = evaluate(
            f, {"n": 1}, metadata={"__clc_launched": [1], "__clc_schedule": sched}
        )
        self.assertEqual([t for t in trace if t[0] == "gstore"],
                         [("gstore", "x", [5]), ("gstore", "x", [7]), ("gstore", "x", [9])])  # fmt: skip

    def test_not_a_ring(self):
        why = "from an address no try_cancel writes (response ring: "
        # the query reads at another stride than the try_cancels write
        f = sync(
            CLC_RING_APART.replace(
                "mul.lo.u32 %r61, %r60, 48;", "mul.lo.u32 %r61, %r60, 32;"
            )
        )
        self.assertIn(
            why + "the ring sites scale their offsets differently)", refusal(f)
        )
        # the second stage's mbarrier is not initialized
        f = sync(
            CLC_RING_APART.replace(
                "    @%p12 mbarrier.init.shared::cta.b64 [%r10+40], 1;\n", ""
            )
        )
        self.assertIn(why + "the ring's mbarrier array has one slot)", refusal(f))
        # response slots 8 bytes apart overlap
        f = sync(CLC_RING_APART.replace("48;", "8;"))
        self.assertIn(
            why + "the ring's response slots or mbarriers overlap)", refusal(f)
        )
        # a stage's response slot over another stage's mbarrier (responses 24 bytes apart:
        # stage 1's [40, 56) holds its mbarrier [40, 48))
        f = sync(CLC_RING_APART.replace("48;", "24;"))
        self.assertIn(
            why + "the ring's response slots or mbarriers overlap)", refusal(f)
        )

    def test_pairing_at_64_bits(self):
        # the pairing assume's products (rest x M, the mbarrier's offset x B) are 64-bit: at
        # 32 bits, e.g. B = M = 32768, 131072 x 32768 would wrap to 0 x 32768
        f = sync(CLC_RING_APART)
        (pair,) = {json.dumps(st["cond"]) for r in f.roles for st in statements(r["body"])
                   if st["op"] == "assume" and st["msg"].endswith("is its mbarrier's slot")}  # fmt: skip
        cond = json.loads(pair)
        self.assertEqual([cond["a"]["w"], cond["b"]["w"], cond["a"]["b"]["v"], cond["b"]["b"]["v"]],
                         [64, 64, 40, 48])  # fmt: skip

    def test_stage_of_another_mbarrier(self):
        # the response of stage s with the mbarrier of stage 1 - s: the pairing assume is
        # false on every input (the role stops there)
        f = sync(CLC_RING_APART.replace("mul.lo.u32 %r52, %r50, 40;",
                                        "add.s32 %r57, %r36, 1;\n    and.b32 %r58, %r57, 1;\n"
                                        "    mul.lo.u32 %r52, %r58, 40;"))  # fmt: skip
        self.assertEqual(f.refusals, [])
        pair = [s for r in f.roles for s in statements(r["body"]) if s["op"] == "assume"
                and s["msg"].endswith("a try_cancel's response slot is its mbarrier's slot")]  # fmt: skip
        self.assertTrue(pair)
        sched = {(0, 0): 5, (0, 1): 7, (0, 2): 9, (0, 3): -1}
        trace = evaluate(
            f, {"n": 1}, metadata={"__clc_launched": [1], "__clc_schedule": sched}
        )
        self.assertNotIn(("gstore", "x", [5]), trace)


# TLX's tlx.async_dot without mBarriers: per iteration a compiler barrier at smem+8 is
# initialized, the MMAs' commit arrives on it, the role waits for it and invalidates it.
CYCLE = """
    mov.b32 %r40, 0;
PLOOP:
    @%p12 mbarrier.init.shared::cta.b64 [%r10+8], 1;
    @%p12 tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%r10+8];
    mov.b32 %r41, 0;
{
    .reg .pred P1;
WAITP:
    mbarrier.try_wait.parity.shared::cta.b64 P1, [%r10+8], %r41;
    @!P1 bra.uni WAITP;
}
    @%p12 mbarrier.inval.shared::cta.b64 [%r10+8];
    @%p12 st.global.b32 [%rd1], %r40;
    add.s32 %r40, %r40, 1;
    setp.lt.s32 %p13, %r40, %r2;
    @%p13 bra PLOOP;
"""


class Inval(unittest.TestCase):
    def test_private_cycle_is_removed(self):
        f = sync(CYCLE)
        self.assertEqual(f.refusals, [])
        self.assertEqual(([e["ev"] for e in events(f)], f.barriers), (["gstore"], []))
        self.assertEqual(kir_errors(f), [])
        # beside a pipeline barrier at smem+0, which stays
        init = "    @%p12 mbarrier.init.shared::cta.b64 [%r10], 1;\n"
        f = sync(
            init + CYCLE + "    @%p12 mbarrier.arrive.shared::cta.b64 _, [%r10];\n"
        )
        self.assertEqual([b["name"] for b in f.barriers], ["mbar_0"])

    def test_other_invals_are_events(self):
        # No private synchronous cycle: the events stay and the inval is an `inval` event
        # (KIR change 26), which Lean decides (tests/lean/inval_lifetime), e.g. too few
        # arrivals (the wait hangs: P0-2), an arrival after the wait (a pending commit at
        # the inval: P0-4), a slot initialized once before the loop (used after its inval:
        # a kernel error), arrivals in a counted loop.
        init = "    @%p12 mbarrier.init.shared::cta.b64 [%r10+8], 1;\n"
        commit = "    @%p12 tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%r10+8];\n"
        arrive = "    @%p12 mbarrier.arrive.shared::cta.b64 _, [%r10+8];\n"
        counted = [
            CYCLE.replace(commit, f"    mov.b32 %r50, 0;\nCL:\n{ev}    add.s32 %r50, %r50, {step};\n"
                          "    setp.lt.s32 %p20, %r50, 4;\n    @%p20 bra CL;\n").replace("+8], 1;", f"+8], {n};")
            for n, ev, step in ((4, commit, 2), (1, arrive, 1))
        ]  # fmt: skip
        cases = [
            CYCLE.replace("[%r10+8], 1;", "[%r10+8], 2;"),
            CYCLE.replace(commit, commit * 2),
            CYCLE.replace(commit, "    @%p12 mbarrier.arrive.expect_tx.shared::cta.b64 _, [%r10+8], 16;\n"),
            init + CYCLE.replace(init, ""),
            CYCLE.replace("    @!P1 bra.uni WAITP;\n", "    @!P1 bra.uni WAITP;\n" + commit),
            *counted,
        ]  # fmt: skip
        for k, body in enumerate(cases):
            with self.subTest(k):
                f = sync(body)
                self.assertEqual(f.refusals, [])
                self.assertEqual(
                    [e["ev"] for e in events(f) if e["ev"] in ("bar_init", "inval")][
                        -1:
                    ],
                    ["inval"],
                )
                # one role, no warp-specialize dispatch: nothing to join (KIR change 44)
                self.assertNotIn("joined", events(f, "inval")[-1])
                self.assertEqual(kir_errors(f), [])
        # the trace: init, commit, wait, inval of mbar_8[0] once per trip
        f = sync(init + CYCLE.replace(init, ""))
        trace = [t[:3] for t in evaluate(f, {"n": 2}) if t[0] != "gstore"]
        self.assertEqual(trace[:4], [("bar_init", "mbar_8", 0), ("commit_arrive", "mbar_8", 0),
                                     ("wait", "mbar_8", 0), ("inval", "mbar_8", 0)])  # fmt: skip
        # the slot used again after an elided cycle: refused (an inval does not make a
        # later use valid)
        f = sync(CYCLE + init + arrive)
        self.assertIn("events outside a private synchronous cycle use", refusal(f))

    def test_p1_pass_keeps_the_cycle(self):
        # The P1 pass keeps a private synchronous cycle and emits its inval (KIR change 33):
        # its commit and wait order the role's tcgen05 ops before what follows, and each
        # trip's bar_init starts the slot's next lifetime in Lean (tests/lean/p1/sync_cycle).
        cycle = [("bar_init", "mbar_8", 0), ("commit_arrive", "mbar_8", 0),
                 ("wait", "mbar_8", 0), ("inval", "mbar_8", 0)]  # fmt: skip
        for family in ("cute", "ttgir"):
            with self.subTest(family):
                f = sync(CYCLE, family=family, p1=True, threads=32)
                self.assertEqual((f.refusals, len(f.roles)), ([], 1))
                trace = [t[:3] for t in evaluate(f, {"n": 2}) if t[0] != "gstore"]
                self.assertEqual(trace, cycle * 2)
                self.assertEqual(kir_errors(f), [])
        # a role of several warps whose thread 0 issues the cycle is split by issuing warps
        # (tmem.py): the other warps' part waits on the slot too, which Lean leaves to a
        # model limit (a slot an inval ends that another role uses)
        f = sync(CYCLE, p1=True)
        self.assertEqual(f.refusals, [])
        self.assertEqual(
            [
                [e["ev"] for e in events(f, role=r["name"]) if e["ev"] != "gstore"]
                for r in f.roles
            ],
            [["bar_init", "commit_arrive", "wait", "inval"], ["wait"]],
        )
        # a dynamic slot: refused in the P1 pass too
        dyn = "    add.s32 %r60, %r10, %r2;\n    @%p12 mbarrier.inval.shared::cta.b64 [%r60];"
        self.assertIn("not a constant offset", refusal(sync(dyn, p1=True)))


class Barriers(unittest.TestCase):
    def test_named_barriers_fences_griddepcontrol_emit_nothing(self):
        body = """
    bar.sync 1, 64;
    barrier.sync 2, 128;
    bar.arrive 3, 64;
    barrier.arrive 4, 64;
    barrier.sync.aligned 0;
    bar.warp.sync -1;
    fence.proxy.async.shared::cta;
    fence.mbarrier_init.release.cluster;
    griddepcontrol.wait;
    griddepcontrol.launch_dependents;
"""
        for family in ("ttgir", "cute"):
            f = sync(body, family=family)
            self.assertEqual((f.refusals, events(f)), ([], []))
        f = sync("    setp.lt.u32 %p16, %r1, 16;\n    @%p16 bar.sync 1, 64;")
        self.assertIn("differs between the lanes of a warp", refusal(f))
        f = sync("    elect.sync %r23|%p13, -1;\n    @%p13 barrier.sync.aligned 1, 64;")
        self.assertIn("differs between the lanes of a warp", refusal(f))

    def test_gaps_and_refused_forms(self):
        init = "    @%p12 mbarrier.init.shared::cta.b64 [%r10], 1;\n"
        # the cluster-scope forms in a CTA of its own (test_cluster.py: in clusters)
        for stmt in ("barrier.cluster.arrive.aligned;",
                     "@%p12 mbarrier.arrive.shared::cluster.b64 _, [%r10];"):  # fmt: skip
            self.assertEqual(sync(init + "    " + stmt).refusals, [], stmt)
        for stmt, why in [
            (
                "@%p12 mbarrier.complete_tx.shared::cta.b64 [%r10], 16;",
                "KIR complete_tx is a shared::cluster copy's",
            ),
            (
                "@%p12 mbarrier.arrive.relaxed.cta.shared::cta.b64 _, [%r10];",
                "relaxed arrive",
            ),
            (
                "add.s32 %r60, %r10, %r2;\n    @%p12 mbarrier.inval.shared::cta.b64 [%r60];",
                "not a constant offset",
            ),
        ]:
            f = sync(init + "    " + stmt)
            self.assertIn(why, refusal(f), stmt)
            self.assertEqual(f.refusals[0]["kind"], "gap")

    def test_idle_warps_are_one_role(self):
        # CuTe policy: warps 2 and 3 only park, tested in two branches (as LLVM splits
        # `warp in (2, 3)`); their parts emit nothing and are one role, as in the CuTe
        # frontend's.
        f = sync(
            """
    @%p12 mbarrier.init.shared::cta.b64 [%r10], 64;
    setp.eq.s32 %p30, %r3, 2;
    @%p30 bra END;
    setp.eq.s32 %p31, %r3, 3;
    @%p31 bra PARK;
    mbarrier.arrive.shared::cta.b64 _, [%r10];
    bra END;
PARK:
    setmaxnreg.dec.sync.aligned.u32 24;
END:
""",
            family="cute",
        )
        roles = [(r["name"], r["threads_per_issue"]) for r in f.roles]
        self.assertEqual(roles, [("warps0_1", 64), ("warps2_3", 1)])
        self.assertEqual(kir_errors(f), [])

    def test_wait_in_a_loop_with_stage_and_phase(self):
        # A 2-stage pipeline: index + 1 wraps to 0 by a select, the phase flips with it.
        body = """
    @%p12 mbarrier.init.shared::cta.b64 [%r10], 1;
    @%p12 mbarrier.init.shared::cta.b64 [%r10+8], 1;
    mov.b32 %r40, 0;
    mov.b32 %r41, 0;
    mov.b32 %r42, 0;
LOOP:
    shl.b32 %r43, %r40, 3;
    add.s32 %r44, %r10, %r43;
{
    .reg .pred P1;
WAIT:
    mbarrier.try_wait.parity.shared::cta.b64 P1, [%r44], %r41;
    @!P1 bra.uni WAIT;
}
    add.s32 %r40, %r40, 1;
    setp.eq.s32 %p20, %r40, 2;
    selp.b32 %r40, 0, %r40, %p20;
    xor.b32 %r45, %r41, 1;
    selp.b32 %r41, %r45, %r41, %p20;
    add.s32 %r42, %r42, 1;
    setp.lt.s32 %p21, %r42, %r2;
    @%p21 bra LOOP;
"""
        for family in ("ttgir", "cute"):
            f = sync(body, family=family)
            self.assertEqual(f.refusals, [])
            self.assertEqual(
                [(b["name"], b["num"]["v"]) for b in f.barriers], [("mbar_0", 2)]
            )
            waits = [t[2:] for t in evaluate(f, {"n": 5}) if t[0] == "wait"]
            self.assertEqual(waits, [(0, 0), (1, 0), (0, 1), (1, 1), (0, 0)])
            self.assertEqual(kir_errors(f), [])

    def test_cute_split_by_stage_ranges(self):
        # Two pipelines initialized in one block at one .loc (DSL 4.4.2): a 2-stage one
        # (full 0-8, empty 16-24; the stage wraps by a select) and a 1-stage one (full
        # 32 with its transaction bytes, empty 40). The stage slot's range [0, 1] splits
        # the run as the CuTe frontend does; 32 and 40, named by constants and used
        # differently, are two barriers. 48-56 are used through an address slot LLVM
        # rematerializes (invariant: a point range keeps that run whole, as before).
        # 64-72: a 2-stage pipeline whose stage index LLVM folded in unrolled copies
        # (constants, the same role and events on both): one array, as the DSL code's
        # dynamic index makes it for the CuTe frontend.
        body = """
    @%p12 mbarrier.init.shared::cta.b64 [%r10], 1;
    @%p12 mbarrier.init.shared::cta.b64 [%r10+8], 1;
    @%p12 mbarrier.init.shared::cta.b64 [%r10+16], 1;
    @%p12 mbarrier.init.shared::cta.b64 [%r10+24], 1;
    @%p12 mbarrier.init.shared::cta.b64 [%r10+32], 1;
    @%p12 mbarrier.init.shared::cta.b64 [%r10+40], 1;
    .loc 1 2 0
    @%p12 mbarrier.init.shared::cta.b64 [%r10+48], 1;
    @%p12 mbarrier.init.shared::cta.b64 [%r10+56], 1;
    .loc 1 4 0
    @%p12 mbarrier.init.shared::cta.b64 [%r10+64], 1;
    @%p12 mbarrier.init.shared::cta.b64 [%r10+72], 1;
    .loc 1 3 0
    mov.b32 %r40, 0;
    mov.b32 %r41, 0;
    mov.b32 %r42, 0;
    mov.u32 %r50, smem;
LOOP:
    shl.b32 %r43, %r40, 3;
    add.s32 %r44, %r10, %r43;
    @%p12 mbarrier.arrive.shared::cta.b64 _, [%r44];
    @%p12 mbarrier.arrive.shared::cta.b64 _, [%r44+16];
    @%p12 mbarrier.arrive.expect_tx.shared::cta.b64 _, [%r10+32], 16;
    @%p12 mbarrier.arrive.shared::cta.b64 _, [%r10+40];
    @%p12 mbarrier.arrive.shared::cta.b64 _, [%r50+48];
    @%p12 mbarrier.arrive.shared::cta.b64 _, [%r50+56];
    @%p12 mbarrier.arrive.shared::cta.b64 _, [%r10+64];
    @%p12 mbarrier.arrive.shared::cta.b64 _, [%r10+72];
    add.s32 %r40, %r40, 1;
    setp.eq.s32 %p20, %r40, 2;
    selp.b32 %r40, 0, %r40, %p20;
    mov.u32 %r50, smem;
    add.s32 %r42, %r42, 1;
    setp.lt.s32 %p21, %r42, %r2;
    @%p21 bra LOOP;
"""
        f = sync(body, family="cute")
        self.assertEqual(f.refusals, [])
        arrays = [(b["name"], b["num"]["v"]) for b in f.barriers]
        want = [
            ("mbar_0", 2),
            ("mbar_16", 2),
            ("mbar_32", 1),
            ("mbar_40", 1),
            ("mbar_48", 2),
            ("mbar_64", 2),
        ]
        self.assertEqual(arrays, want)
        self.assertEqual(kir_errors(f), [])
        trace = [t[1:3] for t in evaluate(f, {"n": 2}) if t[0] == "arrive"]
        self.assertEqual(
            trace[:2] + trace[6:10],
            [("mbar_0", 0), ("mbar_16", 0), ("mbar_64", 0), ("mbar_64", 1), ("mbar_0", 1),
             ("mbar_16", 1)],
        )  # fmt: skip
        ttgir = [(b["name"], b["num"]["v"]) for b in sync(body).barriers]
        self.assertEqual(
            ttgir, [("mbar_0", 6), ("mbar_48", 2), ("mbar_64", 2)]
        )  # no split (TLX)

    def test_array_of_a_scaled_srem_index(self):
        # `empties[(n - 1) % 2]` as LLVM writes it: 16 + ((n-1) - ((n-1 + sign) & -2)) << 3.
        # The -1 inside the scaled index is the index's: the array is the one at 16.
        f = sync("""
    .loc 1 2 0
    @%p12 mbarrier.init.shared::cta.b64 [%r10], 1;
    @%p12 mbarrier.init.shared::cta.b64 [%r10+8], 1;
    .loc 1 3 0
    @%p12 mbarrier.init.shared::cta.b64 [%r10+16], 1;
    @%p12 mbarrier.init.shared::cta.b64 [%r10+24], 1;
    add.s32 %r80, %r2, -1;
    shr.u32 %r81, %r80, 31;
    add.s32 %r82, %r80, %r81;
    and.b32 %r83, %r82, -2;
    sub.s32 %r84, %r80, %r83;
    shl.b32 %r85, %r84, 3;
    add.s32 %r86, %r10, %r85;
    @%p12 mbarrier.arrive.shared::cta.b64 _, [%r86+16];
""")
        self.assertEqual(f.refusals, [])
        for n, idx in ((1, 0), (2, 1), (5, 0)):
            arrive = [t[1:3] for t in evaluate(f, {"n": n}) if t[0] == "arrive"]
            self.assertEqual(arrive, [("mbar_16", idx)])

    def test_lsr_slot_with_a_folded_stage(self):
        # TLX `fulls[blk % 2]` after LSR: a slot smem + 64 + 8*blk (+8 per trip) minus
        # 16 * (blk sdiv 2); the slot keeps smem + 64 outside, trailing zeros prove idx.
        # The same with the slot an integer 8*blk added to smem after (the trailing zeros
        # of an integer slot too).
        loop = """
    @%p12 mbarrier.init.shared::cta.b64 [%r10+64], 1;
    @%p12 mbarrier.init.shared::cta.b64 [%r10+72], 1;
    mov.b32 %r51, 0;
    {init}
LOOP:
    shr.u32 %r52, %r51, 31;
    add.s32 %r53, %r51, %r52;
    shr.s32 %r54, %r53, 1;
    shl.b32 %r55, %r54, 4;
    sub.s32 %r56, %r50, %r55;
    {use}
    add.s32 %r50, %r50, 8;
    add.s32 %r51, %r51, 1;
    setp.lt.s32 %p21, %r51, %r2;
    @%p21 bra LOOP;
"""
        for init, use in [
            ("add.s32 %r50, %r10, 64;", "@%p12 mbarrier.arrive.shared::cta.b64 _, [%r56];"),
            ("shl.b32 %r50, %r51, 3;", "add.s32 %r57, %r10, %r56;\n"
             "    @%p12 mbarrier.arrive.shared::cta.b64 _, [%r57+64];"),
        ]:  # fmt: skip
            f = sync(loop.format(init=init, use=use))
            self.assertEqual(f.refusals, [])
            arrives = [t[2] for t in evaluate(f, {"n": 4}) if t[0] == "arrive"]
            self.assertEqual(arrives, [0, 1, 0, 1])
            self.assertEqual(kir_errors(f), [])

    def test_lsr_integer_slot_with_its_start_inside(self):
        # The megakernel's form: an integer slot 64 + 8*blk whose entry also has a
        # non-constant part (blk starts at n & 7); the address smem + slot - 16*(blk sdiv
        # 2) has no constant of its own. The slot steps by 8 on every edge (an induction
        # variable), so the array is the one at its entry constant 64.
        loop = """
    @%p12 mbarrier.init.shared::cta.b64 [%r10+64], 1;
    @%p12 mbarrier.init.shared::cta.b64 [%r10+72], 1;
    and.b32 %r51, %r2, 7;
    shl.b32 %r58, %r51, 3;
    add.s32 %r50, %r58, 64;
    mov.b32 %r59, 0;
LOOP:
    shr.u32 %r52, %r51, 31;
    add.s32 %r53, %r51, %r52;
    shr.s32 %r54, %r53, 1;
    shl.b32 %r55, %r54, 4;
    sub.s32 %r56, %r50, %r55;
    add.s32 %r57, %r10, %r56;
    @%p12 mbarrier.arrive.shared::cta.b64 _, [%r57];
    {step}
    add.s32 %r51, %r51, 1;
    add.s32 %r59, %r59, 1;
    setp.lt.s32 %p21, %r59, 4;
    @%p21 bra LOOP;
"""
        f = sync(loop.format(step="add.s32 %r50, %r50, 8;"))
        self.assertEqual(f.refusals, [])
        self.assertEqual(
            [(b["name"], b["num"]["v"]) for b in f.barriers], [("mbar_64", 2)]
        )
        for n, idx in ((4, [0, 1, 0, 1]), (5, [1, 0, 1, 0])):
            arrives = [t[2] for t in evaluate(f, {"n": n}) if t[0] == "arrive"]
            self.assertEqual(arrives, idx)
        self.assertEqual(kir_errors(f), [])
        # not stepped by a constant on every edge: no induction variable, so the offset's
        # constant (0) lies in no array: the array names it nominally (kir.md change 25),
        # and the exact address leaves every array from the third trip on (xor: smem+48,
        # no mbarrier: a kernel error in Lean), as the PTX does
        f = sync(loop.format(step="xor.b32 %r50, %r50, 8;"))
        self.assertEqual(f.refusals, [])
        arrives = [t[1:3] for t in evaluate(f, {"n": 4}) if t[0] == "arrive"]
        self.assertEqual([placed(f, *a) for a in arrives],
                         [("mbar_64", 0), ("mbar_64", 1), None, None])  # fmt: skip
        self.assertEqual(kir_errors(f), [])

    def test_select_between_two_arrays(self):
        # `if c: arrive(A[0]) else: arrive(B[0])` if-converted by LLVM into one arrive on
        # a selected address (c uniform: CTA 0 or not): an `if` of the two events
        body = """
    @%p12 mbarrier.init.shared::cta.b64 [%r10+64], 1;
    @%p12 mbarrier.init.shared::cta.b64 [%r10+128], 2;
    mov.u32 %r70, %ctaid.x;
    setp.eq.s32 %p30, %r70, 0;
    selp.b32 %r71, 64, 128, %p30;
    add.s32 %r72, %r10, %r71;
    @%p12 mbarrier.arrive.shared::cta.b64 _, [%r72];
"""
        f = sync(body)
        self.assertEqual(f.refusals, [])
        self.assertEqual(sorted(b["name"] for b in f.barriers), ["mbar_128", "mbar_64"])
        for pid, bar in ((0, "mbar_64"), (1, "mbar_128")):
            arrives = [
                t[1:3]
                for t in evaluate(f, {"n": 1}, pid=(pid, 0, 0))
                if t[0] == "arrive"
            ]
            self.assertEqual(arrives, [(bar, 0)])
        self.assertEqual(kir_errors(f), [])
        # an arm that is no mbarrier: the select's sum names an array nominally (kir.md
        # change 25), and CTA 1's address, smem+256, is no slot of any (a kernel error in
        # Lean)
        f = sync(body.replace("selp.b32 %r71, 64, 128", "selp.b32 %r71, 64, 256"))
        self.assertEqual(f.refusals, [])
        got = [
            [
                placed(f, *t[1:3])
                for t in evaluate(f, {"n": 1}, pid=(pid, 0, 0))
                if t[0] == "arrive"
            ]
            for pid in (0, 1)
        ]
        self.assertEqual(got, [[("mbar_64", 0)], [None]])

    def test_index_leaving_its_array(self):
        # LLVM folds another array's offset into the constant: `B[i]` (B at smem+80, 2
        # slots) at smem + 72 + 8 (i + 1), 72 the last slot of A (smem+64, 2 slots). The use
        # names A, the array holding 72, with index 1 + i + 1 out of A's range; each array
        # carries its place (kir.md change 25), from which Lean takes that index to B[i].
        # With 72 in the padding after A (A one slot), A names it nominally, as Lean
        # resolves it the same way.
        for a_slots in (2, 1):
            init_a = "".join(
                f"    @%p12 mbarrier.init.shared::cta.b64 [%r10+{64 + 8 * s}], 1;\n"
                for s in range(a_slots)
            )
            f = sync(
                init_a
                + """
    @%p12 mbarrier.init.shared::cta.b64 [%r10+80], 2;
    @%p12 mbarrier.init.shared::cta.b64 [%r10+88], 2;
    mov.u32 %r70, %ctaid.x;
    and.b32 %r71, %r70, 1;
    add.s32 %r72, %r71, 1;
    shl.b32 %r73, %r72, 3;
    add.s32 %r74, %r10, %r73;
    @%p12 mbarrier.arrive.shared::cta.b64 _, [%r74+72];
"""
            )
            self.assertEqual(f.refusals, [])
            self.assertEqual(
                [(b["name"], b["place"]) for b in f.barriers],
                [
                    ("mbar_64", {"sym": "smem", "off": 64}),
                    ("mbar_80", {"sym": "smem", "off": 80}),
                ],
            )
            for pid in (0, 1):
                (arrive,) = [
                    t[1:3]
                    for t in evaluate(f, {"n": 1}, pid=(pid, 0, 0))
                    if t[0] == "arrive"
                ]
                self.assertEqual(arrive, ("mbar_64", 2 + pid))
                self.assertEqual(placed(f, *arrive), ("mbar_80", pid))
            self.assertEqual(kir_errors(f), [])

    def test_index_computed_after_a_loop(self):
        # %r61 is written before it is read in every trip and read after the loop only
        # (undefined before it), %r64 too, an address (its slot keeps its base); a float
        # register like them stays data after the loop.
        f = sync("""
    @%p12 mbarrier.init.shared::cta.b64 [%r10], 1;
    @%p12 mbarrier.init.shared::cta.b64 [%r10+8], 1;
    mov.b32 %r60, 0;
LOOP:
    add.s32 %r61, %r60, 1;
    and.b32 %r61, %r61, 1;
    mov.u32 %r64, smem;
    mov.f32 %f1, 0f3F800000;
    add.s32 %r60, %r60, 1;
    setp.lt.s32 %p22, %r60, %r2;
    @%p22 bra LOOP;
    shl.b32 %r62, %r61, 3;
    add.s32 %r63, %r10, %r62;
    @%p12 mbarrier.arrive.shared::cta.b64 _, [%r63];
    @%p12 mbarrier.arrive.shared::cta.b64 _, [%r64+8];
    @%p12 st.global.f32 [%rd1], %f1;
""")
        self.assertEqual(f.refusals, [])
        for n, idx in ((3, 1), (4, 0)):
            arrives = [t[2] for t in evaluate(f, {"n": n}) if t[0] == "arrive"]
            self.assertEqual(arrives, [idx, 1])

    def test_index_after_a_guarded_loop(self):
        # Triton's pipelined `tl.dot` loop: the MMA barrier's address is computed in each
        # trip (smem + 8 idx + 64, idx cycling 0, 1 through a select) and waited on after the
        # loop, which a guard skips when n < 1. After the guard the address is the loop's
        # exit value or its entry value smem + 64: a merge slot, which keeps the trailing
        # zeros both arms share (8 | 8 idx + 64), so the index is exact.
        f = sync("""
    @%p12 mbarrier.init.shared::cta.b64 [%r10+64], 1;
    @%p12 mbarrier.init.shared::cta.b64 [%r10+72], 1;
    add.s32 %r50, %r10, 64;
    setp.lt.s32 %p20, %r2, 1;
    @%p20 bra SKIP;
    mov.b32 %r51, 0;
    mov.b32 %r59, 0;
LOOP:
    shl.b32 %r52, %r51, 3;
    add.s32 %r53, %r10, %r52;
    add.s32 %r50, %r53, 64;
    @%p12 mbarrier.arrive.shared::cta.b64 _, [%r50];
    add.s32 %r54, %r51, 1;
    setp.gt.s32 %p21, %r54, 1;
    selp.b32 %r51, 0, %r54, %p21;
    add.s32 %r59, %r59, 1;
    setp.lt.s32 %p22, %r59, %r2;
    @%p22 bra LOOP;
SKIP:
    @%p12 mbarrier.arrive.shared::cta.b64 _, [%r50];
""")
        self.assertEqual(f.refusals, [])
        for n, idx in ((0, [0]), (1, [0, 0]), (2, [0, 1, 1]), (3, [0, 1, 0, 0])):
            arrives = [t[2] for t in evaluate(f, {"n": n}) if t[0] == "arrive"]
            self.assertEqual(arrives, idx)
        self.assertEqual(kir_errors(f), [])

    def test_smem_descriptor_is_data(self):
        # tcgen05 smem descriptors: bit operations on a shared address depend on where
        # the buffer is; carried in a loop they are data, refused only at a root.
        body = """
    shr.u32 %r70, %r10, 4;
    and.b32 %r71, %r70, 16383;
    mov.b32 %r72, 0;
LOOP:
    add.s32 %r71, %r71, 64;
    add.s32 %r72, %r72, 1;
    setp.lt.s32 %p23, %r72, %r2;
    @%p23 bra LOOP;
"""
        self.assertEqual(sync(body).refusals, [])
        f = sync(body + "    @%p12 mbarrier.arrive.shared::cta.b64 _, [%r71];")
        self.assertIn("%r71 after the loop", refusal(f))
        f = sync(body + "    @%p12 mbarrier.arrive.shared::cta.b64 _, [%r70];")
        self.assertIn("an address transformed", refusal(f))


class AlignedMasks(unittest.TestCase):
    ALIGNED = ".extern .shared .align 1024 .b8 smem2[];"
    # (smem2 + 184995) & -352: LLVM's offset folded into the address before an alignment
    # mask of the barrier storage (CuTe's det kernel)
    BODY = """
    mov.u32 %r70, smem2;
    add.s32 %r71, %r70, 184995;
    and.b32 %r72, %r71, -352;
    @%p12 mbarrier.init.shared::cta.b64 [%r72+8], 1;
    @%p12 mbarrier.arrive.shared::cta.b64 _, [%r72+8];
"""

    def test_mask_that_keeps_the_bits_the_alignment_does_not_fix(self):
        # smem2 is a multiple of 1024 and -352 keeps every bit from 10 up: the address is
        # smem2 + (184995 & -352) = smem2 + 184992
        f = sync(self.BODY, extra=self.ALIGNED)
        self.assertEqual(f.refusals, [])
        self.assertEqual([b["place"]["off"] for b in f.barriers], [185000])
        self.assertEqual(kir_errors(f), [])
        arrives = [t[1:3] for t in evaluate(f, {"n": 1}) if t[0] == "arrive"]
        self.assertEqual(arrives, [(f.barriers[0]["name"], 0)])

    def test_mask_that_clears_a_bit_of_the_symbol_stays_data(self):
        # -1376 also clears bit 10, which the alignment does not fix; smem is aligned to 16
        for body, extra in ((self.BODY.replace("-352", "-1376"), self.ALIGNED),
                            (self.BODY.replace("smem2", "smem"), "")):  # fmt: skip
            with self.subTest(extra):
                f = sync(body, extra=extra)
                self.assertIn("an address transformed by and.b32", refusal(f))


class PerThreadInits(unittest.TestCase):
    # TLX initializes a barrier array with one thread per slot: threads 0-3 the four slots
    # of count 65 at smem+64, threads 4-7 the four of count 192 at smem+96
    BODY = """
    and.b32 %r53, %r1, 127;
    add.s32 %r25, %r10, 64;
    shl.b32 %r54, %r53, 3;
    add.s32 %r55, %r25, %r54;
    setp.lt.u32 %p20, %r53, 4;
    @%p20 mbarrier.init.shared::cta.b64 [%r55], 65;
    setp.ge.u32 %p21, %r53, 4;
    setp.lt.u32 %p22, %r53, 8;
    and.pred %p23, %p21, %p22;
    @%p23 mbarrier.init.shared::cta.b64 [%r55], 192;
    bar.sync 0;
    @%p12 mbarrier.arrive.shared::cta.b64 _, [%r10+72];
    @%p12 mbarrier.arrive.shared::cta.b64 _, [%r10+104];
"""

    def test_one_init_per_slot_of_each_issuing_thread(self):
        f = sync(self.BODY)
        self.assertEqual(f.refusals, [])
        self.assertEqual([(b["name"], b["num"]["v"], b["count"]["v"]) for b in f.barriers],
                         [("mbar_64", 4, 65), ("mbar_96", 4, 192)])  # fmt: skip
        got = [t[:3] for t in evaluate(f, {"n": 1}) if t[0] in ("bar_init", "arrive")]
        self.assertEqual(got, [("bar_init", "mbar_64", k) for k in range(4)]
                         + [("bar_init", "mbar_96", k) for k in range(4)]
                         + [("arrive", "mbar_64", 1), ("arrive", "mbar_96", 1)])  # fmt: skip
        self.assertEqual(kir_errors(f), [])

    def test_other_per_thread_inits_stay_refused(self):
        for what, body in {
            # threads 0-3 and 4-7 of one init initialize the same four slots
            "two threads per slot": self.BODY.replace("shl.b32 %r54, %r53, 3;",
                                                      "and.b32 %r56, %r53, 3;\n    shl.b32 %r54, %r56, 3;")
                                             .replace("setp.lt.u32 %p20, %r53, 4;",
                                                      "setp.lt.u32 %p20, %r53, 8;"),
            # the issuing threads depend on a parameter
            "a runtime choice of threads": self.BODY.replace("setp.lt.u32 %p20, %r53, 4;",
                                                             "setp.lt.u32 %p20, %r53, %r2;"),
        }.items():  # fmt: skip
            with self.subTest(what):
                self.assertNotEqual(body, self.BODY)
                f = sync(body)
                self.assertIn("mbarrier address varies across the threads", refusal(f))


def _c(v):
    return {"e": "const", "v": v, "w": 32}


def _v(n):
    return {"e": "var", "name": n, "w": 32}


def _b(o, a, b):
    return {"e": "bin", "o": o, "a": a, "b": b, "w": 32}


def _let(n, e):
    return {"op": "let", "var": n, "expr": e}


PID = {"e": "pid", "axis": 0, "w": 32}


class Ranges(unittest.TestCase):
    """The variable ranges of mbarrier offsets (use_ranges) and wait reaches (KIR change
    37): S._range, _boxed, _var_ranges, _reach."""

    def test_bounds_whatever_the_other_operand(self):
        self.assertEqual(S._range(_b("urem", PID, _c(6)), {}, {}), (0, 5))
        self.assertEqual(S._range(_b("and", _v("x"), _c(3)), {}, {}), (0, 3))
        self.assertEqual(
            S._range(_b("umin", _v("x"), _v("y")), {"x": (0, 7)}, {}), (0, 7)
        )
        self.assertIsNone(S._range(_b("umax", _v("x"), _v("y")), {"x": (0, 7)}, {}))
        self.assertEqual(
            S._range(_b("smin", _v("x"), _c(2)), {"x": (-4, 9)}, {}), (-4, 2)
        )

    def test_boxed_keeps_what_reuses_share(self):
        # LLVM's x % 3: x - (x * 171 >> 9) * 3, intervals give [-3, 5]
        x = _v("x")
        mod3 = _b("sub", x, _b("mul", _b("lshr", _b("mul", x, _c(171)), _c(9)), _c(3)))
        self.assertEqual(S._range(mod3, {"x": (0, 5)}, {}), (-3, 5))
        self.assertEqual(S._boxed(mod3, {"x": (0, 5)}), (0, 2))
        self.assertIsNone(S._boxed(mod3, {"x": (0, 1 << 20)}))
        # an 8-bit counter's stage, masked by 255: only the low 8 bits of x count
        low = _b(
            "and",
            _b(
                "sub",
                x,
                _b(
                    "mul",
                    _b("lshr", _b("mul", _b("and", x, _c(255)), _c(171)), _c(9)),
                    _c(3),
                ),
            ),
            _c(255),
        )
        self.assertEqual(S._boxed(low, {"x": None}), (0, 2))
        # lshr of the unmasked x reads its high bits: not enumerated by its low bits
        high = _b("and", _b("lshr", x, _c(9)), _c(255))
        self.assertIsNone(S._boxed(high, {"x": None}))

    def test_fixed_point_through_a_stage_wrap(self):
        # c = 1; loop { v = umin(c, c - 3); c = v + 1 }: v in [0, 2] (LLVM's c >= 3 ? c - 3 : c)
        stmts = [_let("c", _c(1)), {"op": "while", "cond": _c(1), "max_iters": 9, "body": [
            _let("d", _b("add", _v("c"), _c(-3))), _let("v", _b("umin", _v("c"), _v("d"))),
            _let("c", _b("add", _v("v"), _c(1)))]}]  # fmt: skip
        env, _defs = S._var_ranges(stmts)
        self.assertEqual((env["c"], env["v"]), ((1, 3), (0, 2)))
        # a counter that only grows: unknown, and so is what reads it
        stmts[1]["body"][2] = _let("c", _b("add", _v("c"), _c(1)))
        env, _defs = S._var_ranges(stmts)
        self.assertEqual((env["c"], env["v"]), (None, None))

    def test_reach_keeps_the_ctas_terms(self):
        # index 2 * (pid % 2) + (i & 1): per CTA [2 * (pid % 2), 2 * (pid % 2) + 1]
        stmts = [_let("g", _b("urem", PID, _c(2))), _let("i", _c(0)),
                 {"op": "while", "cond": _c(1), "max_iters": 9, "body": [
                     _let("s", _b("and", _v("i"), _c(1))), _let("i", _b("add", _v("i"), _c(1)))]}]  # fmt: skip
        env, defs = S._var_ranges(stmts)
        idx = _b("add", _b("mul", _v("g"), _c(2)), _v("s"))
        lo, hi = S._reach(idx, env, defs, set(), 4)
        for pid, want in ((0, (0, 1)), (1, (2, 3)), (2, (0, 1))):
            k = {"e": "const", "v": pid, "w": 32}
            self.assertEqual(
                tuple(S._value(_subst_pid(x, k), {}) for x in (lo, hi)), want, pid
            )
        self.assertIsNone(S._reach(idx, env, defs, set(), 3))  # may leave its 3 slots
        # a kernel parameter's term stays an expression, evaluated per input
        par = _b("add", _b("mul", _b("and", _v("n"), _c(1)), _c(2)), _v("s"))
        lo, hi = S._reach(par, env, defs, {"n"}, 4)
        self.assertEqual([S._value(x, {"n": 5}) for x in (lo, hi)], [2, 3])
        # a counter that only grows bounds no slot
        self.assertIsNone(S._reach(_b("add", _v("i"), _c(0)), env, defs, set(), 4))


def _cmp(o, a, b):
    return {"e": "cmp", "o": o, "a": a, "b": b, "w": 1}


class Remainders(unittest.TestCase):
    """LLVM's signed remainders in a wait's index (S._reach through S._e_bounds, the
    translation's interp.bounds_with)."""

    @staticmethod
    def _magic3(x):
        # x srem 3: q = mul.hi(x, 0x55555556) plus its sign bit; x - 3 q
        hi = {"e": "trunc", "w": 32, "a": {"e": "bin", "w": 64, "o": "lshr", "a": {
            "e": "bin", "w": 64, "o": "mul", "a": {"e": "ext", "w": 64, "signed": True, "a": x},
            "b": {"e": "const", "w": 64, "v": 1431655766}}, "b": {"e": "const", "w": 64, "v": 32}}}  # fmt: skip
        q = _b("add", hi, _b("lshr", hi, _c(31)))
        return _b("sub", x, _b("mul", q, _c(3)))

    def test_power_of_two_remainder(self):
        # [-1, 1] whatever c is, so in the array without an assumption; [0, 1] for c >= 0,
        # narrower, which the bound takes where the caller can assume it
        x = _v("c")
        rem = _b("sub", x, _b("and", _b("add", x, _b("lshr", x, _c(31))), _c(-2)))
        idx = _b("add", rem, _c(2))
        got = S._reach(idx, {"c": None}, {}, set(), 4)
        self.assertEqual([b["v"] for b in got], [1, 3])
        assumed = []
        got = S._reach(idx, {"c": None}, {}, set(), 4, assumed)
        self.assertEqual(([b["v"] for b in got], assumed), ([2, 3], ["c"]))

    def test_magic_remainder_takes_its_counter_nonnegative(self):
        # [-2, 2] whatever c is: in the array only with c >= 0, assumed (the caller writes
        # the assume); with c's range known >= 0, nothing to assume; no list: no bound
        idx = self._magic3(_v("c"))
        assumed = []
        got = S._reach(idx, {"c": None}, {}, set(), 4, assumed)
        self.assertEqual(([b["v"] for b in got], assumed), ([0, 2], ["c"]))
        assumed = []
        got = S._reach(idx, {"c": (0, 100)}, {}, set(), 4, assumed)
        self.assertEqual(([b["v"] for b in got], assumed), ([0, 2], []))
        self.assertIsNone(S._reach(idx, {"c": None}, {}, set(), 4))
        # in the array either way (+ 3 of 6 slots: [1, 5]), narrower with c >= 0: [3, 5]
        assumed = []
        got = S._reach(_b("add", idx, _c(3)), {"c": None}, {}, set(), 6, assumed)
        self.assertEqual(([b["v"] for b in got], assumed), ([3, 5], ["c"]))
        got = S._reach(_b("add", idx, _c(3)), {"c": None}, {}, set(), 6)
        self.assertEqual([b["v"] for b in got], [1, 5])
        # a counter whose range shows it may be negative stays as it is (+ 3 of 4: none)
        self.assertIsNone(
            S._reach(_b("add", idx, _c(3)), {"c": (-5, 5)}, {}, set(), 4, [])
        )
        # a kernel parameter is no counter: never assumed
        self.assertIsNone(
            S._reach(self._magic3(_v("n")), {"n": None}, {}, {"n"}, 4, [])
        )

    def test_assume_reads_each_counter(self):
        a = S._assume_counters(["c", "d"], "k.py:3")
        self.assertEqual((a["op"], a["loc"], a["cond"]["w"]), ("assume", "k.py:3", 1))
        self.assertEqual(S._var_names(a["cond"]), {"c", "d"})
        # each counter up to the cap of their number, as the bound took them (_reach)
        self.assertIn("in [0, 536870912]", a["msg"])
        self.assertIn("in [0, 1073741824]", S._assume_counters(["c"], "k.py:3")["msg"])

    def test_remainder_of_a_sum_of_counters(self):
        # (c + d) srem 2, c and d without ranges: [-1, 1], not in the array. Each taken in
        # [0, 2^30], c + d may reach 2^31 and wrap; each in [0, 2^29] (sync._counter_cap),
        # their sum stays at most 2^30: [0, 1], and +2 of 4 slots: [2, 3]
        x = _b("add", _v("c"), _v("d"))
        rem = _b("sub", x, _b("and", _b("add", x, _b("lshr", x, _c(31))), _c(-2)))
        idx = _b("sdiv", _b("shl", rem, _c(3)), _c(8))
        env = {"c": None, "d": None}
        self.assertIsNone(S._reach(idx, env, {}, set(), 4))
        for k, want in ((0, [0, 1]), (2, [2, 3])):
            assumed = []
            got = S._reach(_b("add", _c(k), idx), env, {}, set(), 4, assumed)
            self.assertEqual(([b["v"] for b in got], assumed), (want, ["c", "d"]), k)
        self.assertEqual([S._counter_cap(n) for n in (1, 2, 3)],
                         [1 << 30, 1 << 29, (1 << 30) // 3])  # fmt: skip


def _counting(
    test=("ne", 6), c0=None, step=1, on="then", body=(), stop_flag=True, flag="go"
):
    """[c = c0, go = 1, while go != 0 { body..., a wait at slot umin(c, c - 3), s = c + step,
    t = (s test), if t { c = s } else { c = s; go = 0 } }] (`on`: the arm going on; `flag`:
    the variable the stopping arm zeroes), as interp.run_loop writes a loop on its latch
    test, and the wait."""
    wait = {"op": "event", "ev": "wait", "bar": "b", "idx": _v("v"), "parity": _c(0),
            "loc": "k.py:2"}  # fmt: skip
    go_on = [_let("c", _v("s"))]
    stop = [_let("c", _v("s"))] + [_let(flag, _c(0))] * stop_flag
    latch = {"op": "if", "cond": _v("t"), "then": go_on if on == "then" else stop,
             "else": stop if on == "then" else go_on}  # fmt: skip
    loop = {"op": "while", "cond": _cmp("ne", _v("go"), _c(0)), "max_iters": 99, "body": [
        *body, _let("d", _b("add", _v("c"), _c(-3))), _let("v", _b("umin", _v("c"), _v("d"))),
        wait, _let("s", _b("add", _v("c"), _c(step))), _let("t", _cmp(test[0], _v("s"), _c(test[1]))),
        latch]}  # fmt: skip
    return [_let("c", _c(1) if c0 is None else c0), _let("go", _c(1)), loop], wait


class CountedWhiles(unittest.TestCase):
    """A `while` that steps a counter to a constant (S._counted_whiles, _counter): the
    counter's values inside its body, for the wait reaches (KIR change 37)."""

    def test_counter_values_inside_the_body(self):
        # c = 1, 2, ... while c + 1 != 6: c in [1, 5] in the body, so umin(c, c - 3) (LLVM's
        # c >= 3 ? c - 3 : c) in [0, 2]; the role's ranges alone (c's exit value 6 too, and
        # growing) bound nothing
        stmts, wait = _counting()
        env, defs = S._var_ranges(stmts)
        got = S._counted_whiles(stmts)
        self.assertEqual(got, {id(wait): {"c": (1, 5)}})
        reach = S._reach(wait["idx"], {**env, **got[id(wait)]}, defs, set(), 3)
        self.assertEqual([x["v"] for x in reach], [0, 2])
        self.assertIsNone(S._reach(wait["idx"], env, defs, set(), 3))
        # ... and with c in [1, 6], 3 would be in reach: the exit value is not a body value
        self.assertIsNone(S._reach(wait["idx"], {**env, "c": (1, 6)}, defs, set(), 3))

    def test_tests_and_arms(self):
        # the test negated where the arm going on is the else; < and <= (signed or unsigned:
        # -1 is 2^32 - 1 to ult)
        for test, on, want in ((("ne", 6), "then", (1, 5)), (("eq", 6), "else", (1, 5)),
                               (("slt", 6), "then", (1, 5)), (("sge", 6), "else", (1, 5)),
                               (("sle", 6), "then", (1, 6)), (("ult", 6), "then", (1, 5)),
                               (("ule", 6), "then", (1, 6)), (("slt", 0), "then", (1, 1)),
                               (("ult", -1), "then", (1, (1 << 32) - 2))):  # fmt: skip
            with self.subTest(test=test, on=on):
                stmts, wait = _counting(test=test, on=on)
                self.assertEqual(S._counted_whiles(stmts), {id(wait): {"c": want}})
        stmts, wait = _counting(test=("ne", 9), step=2, c0=_c(1))
        self.assertEqual(S._counted_whiles(stmts), {id(wait): {"c": (1, 7)}})

    def test_no_bound(self):
        # != with a step that skips N, or from N or above, wraps; a test a counter add can
        # wrap past (-1 is 2^32 - 1 unsigned: c + 1 <= it holds up to the wrap), a step that
        # is no positive constant; a body binding c elsewhere; no `go = 0` in the stopping
        # arm (none, or another variable's: the loop goes on past N); an entry that is no
        # constant; a while on another condition
        inner = {"op": "if", "cond": _v("x"), "then": [_let("c", _c(0))], "else": []}
        for kw in ({"test": ("ne", 6), "step": 2}, {"test": ("ne", 6), "c0": _c(6)},
                   {"test": ("sle", (1 << 31) - 1)}, {"test": ("ule", -1)},
                   {"test": ("ne", 6), "step": -1},
                   {"test": ("sgt", 6)}, {"body": [inner]}, {"stop_flag": False},
                   {"flag": "y"}, {"c0": _v("x")}):  # fmt: skip
            with self.subTest(**{k: str(v) for k, v in kw.items()}):
                stmts, _wait = _counting(**kw)
                self.assertEqual(S._counted_whiles(stmts), {})
        stmts, _wait = _counting()
        stmts[2]["cond"] = _c(1)
        self.assertEqual(S._counted_whiles(stmts), {})
        # c bound again after its constant entry, inside a block before the loop
        stmts, _wait = _counting()
        stmts.insert(1, inner)
        self.assertEqual(S._counted_whiles(stmts), {})

    def test_nested_and_after(self):
        # an event in an inner loop of the body has the counter's range, one after it not
        late = {"op": "event", "ev": "wait", "bar": "b", "idx": _v("c"), "parity": _c(0),
                "loc": "k.py:9"}  # fmt: skip
        deep = dict(late, loc="k.py:3")
        inner = {"op": "for", "var": "j", "lb": _c(0), "ub": _c(2), "step": _c(1),
                 "body": [deep]}  # fmt: skip
        stmts, wait = _counting(body=[inner])
        stmts.append(late)
        got = S._counted_whiles(stmts)
        self.assertEqual((got.get(id(deep)), got.get(id(wait)), got.get(id(late))),
                         ({"c": (1, 5)}, {"c": (1, 5)}, None))  # fmt: skip


def _trunc_half(x):
    """LLVM's x / 2 rounded toward zero: (x + (x >>> 31)) >> 1."""
    return _b("ashr", _b("add", x, _b("lshr", x, _c(31))), _c(1))


def _stepping(p0=None, i0=None, steps=((8, 1), (8, 1)), body=(), arm=()):
    """[i = i0 (default 0), p = p0 (default i0 << 3), go = 1, while go != 0 { body..., a wait at slot
    (p - 16 trunc(i / 2)) / 8, t = i < m, if t { p += sa; i += sb } else { the same; go = 0
    } }]: LLVM's byte offset stepping beside its counter, as interp.run_loop writes the loop
    (`arm`: more statements of the first arm), and the wait."""
    i, p, i0 = _v("i"), _v("p"), _c(0) if i0 is None else i0
    idx = _b("sdiv", _b("sub", p, _b("shl", _trunc_half(i), _c(4))), _c(8))
    wait = {"op": "event", "ev": "wait", "bar": "b", "idx": idx, "parity": _c(0),
            "loc": "k.py:2"}  # fmt: skip
    arms = []
    for (sa, sb), stop in zip(steps, (False, True)):
        arms.append([_let("p", _b("add", p, _c(sa))), _let("n", _b("add", i, _c(sb))),
                     _let("i", _v("n"))] + [_let("go", _c(0))] * stop)  # fmt: skip
    arms[0] += list(arm)
    latch = {"op": "if", "cond": _v("t"), "then": arms[0], "else": arms[1]}
    loop = {"op": "while", "cond": _cmp("ne", _v("go"), _c(0)), "max_iters": 99,
            "body": [*body, wait, _let("t", _cmp("slt", i, _v("m"))), latch]}  # fmt: skip
    p0 = _b("shl", i0, _c(3)) if p0 is None else p0
    return [_let("i", i0), _let("p", p0), _let("go", _c(1)), loop], wait


class SteppingTogether(unittest.TestCase):
    """A loop's variables that step together (S._linked_whiles, _links): LLVM's byte offset
    p = 8 i beside its counter i, read as that multiple in the body's waits, whose index (p
    - 16 trunc(i / 2)) / 8 is then i's remainder by 2 (S._quotient)."""

    def reach(self, stmts, wait, assumed=None):
        env, defs = S._var_ranges(stmts)
        links = S._linked_whiles(stmts).get(id(wait))
        got = S._reach(wait["idx"], env, defs, {"m"}, 4, assumed, links)
        return None if got is None else [b["v"] for b in got]

    def test_offset_reads_as_its_counters_multiple(self):
        # p = x << 3 and i = x on entry, p += 8 and i += 1 on both arms: p = 8 i, so the slot
        # is i srem 2, in [0, 1] taking i >= 0 (assumed: i has no range)
        stmts, wait = _stepping(i0=_v("x"))
        self.assertEqual(
            S._linked_whiles(stmts), {id(wait): {"p": _b("mul", _v("i"), _c(8))}}
        )
        assumed = []
        self.assertEqual((self.reach(stmts, wait, assumed), assumed), ([0, 1], ["i"]))
        # no counter to assume on: [-1, 1] is not in the array
        self.assertIsNone(self.reach(stmts, wait))
        # constant entries, p one stride ahead: p = 8 i + 8, slot 1 + i srem 2
        stmts, wait = _stepping(p0=_c(8))
        self.assertEqual(self.reach(stmts, wait, []), [1, 2])
        # an arm that ends the loop without stepping either keeps p = 8 i
        stmts, wait = _stepping(steps=((8, 1), (0, 0)))
        self.assertEqual(self.reach(stmts, wait, []), [0, 1])

    def test_no_link(self):
        # steps not in the entry's ratio (16 and 1, or 8 and 1 on one arm only); p bound
        # before the latch; entries of different variables; an arm that is no step (p = 0);
        # an arm holding an event: none of these keeps p = 8 i
        other = {
            "op": "event",
            "ev": "arrive",
            "bar": "b",
            "idx": _c(0),
            "loc": "k.py:5",
        }
        for kw in ({"steps": ((16, 1), (16, 1))}, {"steps": ((8, 1), (16, 1))},
                   {"body": [_let("p", _c(0))]}, {"p0": _b("shl", _v("y"), _c(3)), "i0": _v("x")},
                   {"arm": [_let("p", _c(0))]}, {"arm": [other]}):  # fmt: skip
            with self.subTest(**{k: str(v)[:40] for k, v in kw.items()}):
                stmts, wait = _stepping(**kw)
                self.assertEqual(S._linked_whiles(stmts), {})
                self.assertIsNone(self.reach(stmts, wait, []))
        # x bound again between the entries (p's x is not i's), or p after its entry
        for k, var in ((1, "x"), (2, "p")):
            stmts, wait = _stepping(i0=_v("x"))
            stmts.insert(
                k, {"op": "if", "cond": _v("z"), "then": [_let(var, _c(5))], "else": []}
            )
            self.assertEqual(S._linked_whiles(stmts), {}, var)

    def test_link_that_wraps_under_the_assume(self):
        # c = 2 d + 1 steps beside d (c += 2, d += 1, from x): the slot 3 + c srem 3 (LLVM's
        # mul.hi magic) read through the link is in [1, 5] with d taken in [0, 2^30] (2 d + 1
        # may wrap), in [3, 5] with c itself taken so: the narrower bound, assumed on c
        c, d = _v("c"), _v("d")
        hi = _b("lshr", _b("mul", {"e": "ext", "w": 64, "signed": True, "a": c},
                           {"e": "const", "w": 64, "v": 1431655766}), {"e": "const", "w": 64, "v": 32})  # fmt: skip
        q = {"e": "trunc", "w": 32, "a": hi}
        rem = _b("sub", c, _b("mul", _b("add", q, _b("lshr", q, _c(31))), _c(3)))
        wait = {"op": "event", "ev": "wait", "bar": "b", "idx": _b("add", _c(3), rem),
                "parity": _c(0), "loc": "k.py:2"}  # fmt: skip
        arms = [[_let("c", _b("add", c, _c(2))), _let("n", _b("add", d, _c(1))), _let("d", _v("n"))]
                + [_let("go", _c(0))] * stop for stop in (False, True)]  # fmt: skip
        latch = {"op": "if", "cond": _v("t"), "then": arms[0], "else": arms[1]}
        loop = {"op": "while", "cond": _cmp("ne", _v("go"), _c(0)), "max_iters": 99,
                "body": [wait, _let("t", _cmp("slt", d, _v("m"))), latch]}  # fmt: skip
        stmts = [_let("d", _v("x")), _let("c", _b("add", _b("shl", _v("x"), _c(1)), _c(1))),
                 _let("go", _c(1)), loop]  # fmt: skip
        self.assertEqual(
            S._linked_whiles(stmts),
            {id(wait): {"c": _b("add", _b("mul", d, _c(2)), _c(1))}},
        )
        env, defs = S._var_ranges(stmts)
        links = S._linked_whiles(stmts)[id(wait)]
        assumed = []
        got = S._reach(wait["idx"], env, defs, {"m"}, 6, assumed, links)
        self.assertEqual(([b["v"] for b in got], assumed), ([3, 5], ["c"]))

    def test_exact_quotient(self):
        # (8 c - 16 trunc(c / 2)) / 8 is c srem 2: [-1, 1], [0, 1] for c >= 0 (sdiv by 8 or
        # ashr by 3); minus 16 (c & 1) as well: -(c & 1) for c >= 0
        c = _v("c")
        num = _b("sub", _b("mul", c, _c(8)), _b("shl", _trunc_half(c), _c(4)))
        for op, k in (("sdiv", 8), ("ashr", 3)):
            e = _b(op, num, _c(k))
            self.assertEqual(S._bounds_of(e, {"c": None}, {}), (-1, 1), op)
            self.assertEqual(S._bounds_of(e, {"c": (0, 1 << 30)}, {}), (0, 1), op)
        low = _b("sub", num, _b("shl", _b("and", c, _c(1)), _c(4)))
        self.assertEqual(S._quotient(low, 3, {"c": (0, 1 << 30)}, {}), (-1, 0))
        # by 4: LLVM's (c + ((c >> 31) >>> 30)) >> 2, c srem 4 in [0, 3] for c >= 0
        q4 = _b("ashr", _b("add", c, _b("lshr", _b("ashr", c, _c(31)), _c(30))), _c(2))
        num4 = _b("sub", _b("shl", c, _c(3)), _b("mul", q4, _c(32)))
        self.assertEqual(S._quotient(num4, 3, {"c": (0, 1 << 30)}, {}), (0, 3))
        # not a multiple of 8 (+ 4), or 8 c alone, which may wrap: no exact quotient
        self.assertIsNone(
            S._quotient(_b("add", num, _c(4)), 3, {"c": (0, 1 << 30)}, {})
        )
        self.assertIsNone(S._quotient(_b("mul", c, _c(8)), 3, {"c": (0, 1 << 30)}, {}))
        # a quotient whose factor is not -2^m times the dividend's is no remainder
        twice = _b("sub", _b("mul", c, _c(16)), _b("shl", _trunc_half(c), _c(4)))
        self.assertIsNone(S._quotient(twice, 3, {"c": None}, {}))


def _subst_pid(e, k):
    if not isinstance(e, dict):
        return e
    if e.get("e") == "pid":
        return k
    return {f: _subst_pid(v, k) for f, v in e.items()}


if __name__ == "__main__":
    unittest.main()
