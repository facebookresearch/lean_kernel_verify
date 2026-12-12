# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Tests of the PTX frontend's P1 pass (frontend/ptx/tmem.py: P1-1 events on PTX)
through translate() with policy p1 on hand-written PTX.

    python3 -I tests/ptx/test_tmem.py      (or the buck target :test_tmem)

Events: tcgen05.ld/st per issuing warp (a `for` over the warps when all issue), wait::ld
and ::st, cp and shift and mma (dense with a TMEM A, block-scaled with its scale factors,
an instruction descriptor known only in its shape bits, cta_group::2 with the pair's
cta_mask, the .collector::a qualifiers) by one thread, named barriers; their order next
to the mbarrier events; the allocation and the KIR `tmem`; the role split by an mbarrier
event part of a role issues. Addresses relative to the allocation (either family): the
allocation's address read back from tcgen05.alloc's slot after a barrier (also by a part of
the role a split leaves without the allocating warp), plus an offset (also through 64-bit
arithmetic on it); every ld/st shape, with .pack::16b / .unpack::16b; a warp id a shuffle
broadcasts keeps a loop-carried address per warp. The read is the allocation's address only
after a sync of every thread that runs its block (no count, or one of at least the role's
threads before a split; not an arrive, a guarded barrier or a smaller count, a count
register's value where the barrier reads it), in the alloc's block, with no redefinition of
the alloc's address register (scalar, vector, pair destination) or a read wider than the
slot, and in P1-1 passes only, as the shuffle's broadcast (the P0 pass and a P1-2 pass alone
keep data and lane tables); with a 512-column allocation (address 0) absolute addresses
mix with relative ones. The read in another block or role after the first sync of a named
barrier that exactly its count of threads run, each role's first one of it a sync (a later
arrive too, quack's), the allocating warp's first after its allocation too (CuTe's
TmemAllocator); refused for a smaller count, an earlier phase, a first arrive, a guard the
reader may skip or a shared write in between. tcgen05.ld.red: the load's event, its reduction
register data.
Refusals R1, R2, R3, R5, R6, R7 and R10 (cp/mma by different threads); a commit by
another thread than the role's cp/mma (thread 0, the other lanes of an elect.sync) is a
plain arrive, noted; and the P0 pass unchanged.
"""

import sys
import unittest
from pathlib import Path
from types import ModuleType
from unittest import mock

if __package__ in (None, ""):
    sys.dont_write_bytecode = True
    _root = ModuleType("lkv_root")
    _root.__path__ = [str(Path(__file__).resolve().parents[2])]
    sys.modules["lkv_root"] = _root
    __package__ = "lkv_root.tests.ptx"  # noqa: A001

from ...frontend.ptx import interp, translate as T  # noqa: E402
from .fixtures.kernels import (  # noqa: E402
    evaluate,
    events,
    kir_errors,
    run,
    statements,
)

# thread id, n, the shared array, warp, thread 0, warp 0, the pointer x, an elected lane,
# and the 512-column allocation by warp 0 (its address at smem+16).
PRE = """
    mov.u32 %r1, %tid.x;
    ld.param.b32 %r2, [k_param_1];
    mov.u32 %r10, smem;
    shr.u32 %r3, %r1, 5;
    setp.eq.s32 %p12, %r1, 0;
    setp.eq.s32 %p11, %r3, 0;
    ld.param.u64 %rd1, [k_param_0];
    @%p12 mbarrier.init.shared::cta.b64 [%r10], 1;
"""
ALLOC = """
    mov.b32 %r9, 512;
    @%p11 tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%r10+16], %r9;
"""


def p1(body, alloc=ALLOC, threads=32, family="cute", **kw):
    return run(PRE + alloc + body + "\n    ret;\n", family=family, p1=True,
               threads=threads, **kw)  # fmt: skip


def refusal(f) -> str:
    return f.refusals[0]["msg"] if f.refusals else ""


def value(e: dict, env: dict) -> int:
    """A KIR Expr's value (the few nodes TMEM addresses use), unsigned at its width."""
    k, w = e["e"], e["w"]
    if k == "const":
        return e["v"] % (1 << w)
    if k == "var":
        return env[e["name"]]
    a, b = value(e["a"], env), value(e["b"], env)
    r = {"add": a + b, "sub": a - b, "mul": a * b, "and": a & b, "or": a | b,
         "shl": a << b, "lshr": a >> b}[e["o"]]  # fmt: skip
    return r % (1 << w)


def rects(ev: dict, env: dict | None = None) -> list:
    """(use, write, lane, nlanes, col, ncols) of a tmem event, values under env."""
    return [(r["use"], r["write"], value(r["lane"], env or {}), r["nlanes"],
             value(r["col"], env or {}), r["ncols"]) for r in ev["rects"]]  # fmt: skip


class MaybeArms(unittest.TestCase):
    # KIR change 45: a lazy rescale, `if any(x < 1.0):` on loaded floats (data, the same in
    # all lanes of a warp, as .aligned instructions in the arm need), its arm an ld, a
    # wait::ld, a multiply and an st of each warp's lane quarter (EXTRA: by default a
    # wait::st)
    ARM = """
    ld.global.f32 %f1, [%rd1];
    setp.lt.f32 %p0, %f1, 0f3F800000;
    vote.sync.any.pred %p1, %p0, -1;
    and.b32 %r20, %r3, 3;
    shl.b32 %r21, %r20, 21;
    or.b32 %r22, %r21, 64;
    @!%p1 bra $L_skip;
    tcgen05.ld.sync.aligned.32x32b.x2.b32 {%r30, %r31}, [%r22];
    tcgen05.wait::ld.sync.aligned;
    mul.lo.u32 %r32, %r30, 2;
    tcgen05.st.sync.aligned.32x32b.x1.b32 [%r22+8], {%r32};
    EXTRA
$L_skip:
    tcgen05.fence::before_thread_sync;
"""

    def body(self, extra="tcgen05.wait::st.sync.aligned;"):
        return self.ARM.replace("EXTRA", extra)

    def tmem_events(self, f):
        return [(e["ev"], e.get("inst", e.get("ld")), e.get("maybe")) for e in events(f)
                if e["ev"] in ("tmem", "tmem_wait")]  # fmt: skip

    def test_arm_runs_as_if_taken(self):
        f = p1(self.body(), threads=128)
        self.assertEqual(f.refusals, [])
        self.assertEqual(self.tmem_events(f), [
            ("tmem", "ld", "arm"), ("tmem_wait", True, True), ("tmem", "st", "arm"),
            ("tmem_wait", False, True)])  # fmt: skip
        self.assertEqual(kir_errors(f), [])

    def test_registers_of_the_arm_are_data(self):
        # %r32, set in the arm, is data after it: a TMEM address of it is refused (R1)
        body = (
            self.body() + "    tcgen05.ld.sync.aligned.32x32b.x1.b32 {%r33}, [%r32];\n"
        )
        self.assertIn("R1", refusal(p1(body, threads=128)))

    def test_exact_value_of_the_arm_is_data(self):
        # a register the arm sets to an exact value (32) is data after the join too: as a
        # TMEM address it is refused (R1), not taken at the arm's value
        body = self.ARM.replace("    EXTRA\n", "    mov.b32 %r33, 32;\n").replace(
            "    ld.global.f32 %f1", "    mov.b32 %r33, 0;\n    ld.global.f32 %f1"
        )
        body += ("    add.u32 %r34, %r22, %r33;\n"
                 "    tcgen05.st.sync.aligned.32x32b.x1.b32 [%r34], {%r30};\n"
                 "    tcgen05.wait::st.sync.aligned;\n")  # fmt: skip
        self.assertIn("R1", refusal(p1(body, threads=128)))

    def test_predicated_wait_in_an_arm(self):
        # an "arm" st completes at the next wait::st of the trace (Lean), so a wait there
        # must run whenever it is in the trace: under a predicate on data the branch is
        # refused (the arm's trial: the predicate of an event is data), and under one of
        # the role (pid.x == 0) the wait is emitted under that `if` (evaluated per CTA)
        pred = "@%p1 tcgen05.wait::st.sync.aligned;\n    tcgen05.wait::st.sync.aligned;"
        refused = refusal(p1(self.body(extra=pred), threads=128))
        self.assertIn("reaches a branch condition", refused)
        pre = "    mov.u32 %r40, %ctaid.x;\n    setp.eq.u32 %p9, %r40, 0;\n"
        body = self.body(extra=pred.replace("%p1", "%p9")).replace(
            "    ld.global.f32 %f1", pre + "    ld.global.f32 %f1"
        )
        f = p1(body, threads=128)
        self.assertEqual((f.refusals, kir_errors(f)), ([], []))
        self.assertEqual(self.tmem_events(f), [
            ("tmem", "ld", "arm"), ("tmem_wait", True, True), ("tmem", "st", "arm"),
            ("tmem_wait", False, True), ("tmem_wait", False, True)])  # fmt: skip
        guarded = [s for r in f.roles for s in statements(r["body"]) if s["op"] == "if"
                   and any(t.get("ev") == "tmem_wait" for t in s["then"])]  # fmt: skip
        self.assertEqual(
            len(guarded), len(f.roles)
        )  # (one per role: the predicated wait)

    def test_access_completed_outside_its_arm(self):
        # no wait::st in the arm: the st is maybe true (only a later plain wait completes it)
        f = p1(self.body(extra=""), threads=128)
        self.assertEqual(f.refusals, [])
        self.assertEqual(self.tmem_events(f), [
            ("tmem", "ld", "arm"), ("tmem_wait", True, True), ("tmem", "st", True)])  # fmt: skip
        # a predicated wait in the arm completes nothing for sure (here: if n != 0)
        f = p1(self.body(extra="setp.ne.u32 %p13, %r2, 0;\n    @%p13 tcgen05.wait::st.sync.aligned;"),
               threads=128)  # fmt: skip
        self.assertEqual(f.refusals, [])
        self.assertIn(("tmem", "st", True), self.tmem_events(f))
        self.assertIn(("tmem_wait", False, True), self.tmem_events(f))

    def test_arm_with_another_event_is_refused(self):
        # a barrier (or any event but tcgen05.ld/st/wait, or an instruction other than
        # register arithmetic, as a shared load P1-3 reads) in the arm: the branch on data
        # is a root, refused as before
        for extra in (
            "bar.sync 1, 128;",
            "@%p12 mbarrier.arrive.shared::cta.b64 %rd2, [%r10];",
            "ld.shared.u32 %r42, [%r10+64];",
            "cp.async.bulk.wait_group.read 0;",
        ):
            with self.subTest(extra=extra):
                f = p1(self.body(extra=extra), threads=128)
                self.assertNotEqual(f.refusals, [])
                self.assertEqual([e for e in events(f) if e.get("maybe")], [])

    def test_p0_pass_unchanged(self):
        f = run(PRE + ALLOC + self.body() + "\n    ret;\n", family="cute", threads=128)
        self.assertEqual(f.refusals, [])
        self.assertEqual([e for e in events(f) if e["ev"] in ("tmem", "tmem_wait")], [])


class LdStWait(unittest.TestCase):
    # every warp's lane quarter, columns 64..: ld x2, wait, st x1, wait
    BODY = """
    bar.sync 0;
    and.b32 %r20, %r3, 3;
    shl.b32 %r21, %r20, 21;
    or.b32 %r22, %r21, 64;
    tcgen05.ld.sync.aligned.32x32b.x2.b32 {%r30, %r31}, [%r22];
    tcgen05.wait::ld.sync.aligned;
    tcgen05.st.sync.aligned.32x32b.x1.b32 [%r22+8], {%r30};
    tcgen05.wait::st.sync.aligned;
    tcgen05.fence::before_thread_sync;
"""

    def test_per_warp_loop(self):
        f = p1(self.BODY, threads=128)
        self.assertEqual(f.refusals, [])
        self.assertEqual(f.tmem, {"cols": 512, "base": "zero"})
        self.assertEqual(
            [(e["ev"], e.get("inst", e.get("ld"))) for e in events(f) if e["ev"] != "bar_init"],
            [("named_bar", None), ("tmem", "ld"), ("tmem_wait", True), ("tmem", "st"),
             ("tmem_wait", False)],
        )  # fmt: skip
        bar = events(f, "named_bar")[0]
        self.assertEqual(
            (bar["id"]["v"], bar["count"]["v"], bar["sync"]), (0, 128, True)
        )
        loops = [s for s in statements(f.roles[0]["body"]) if s["op"] == "for"]
        self.assertEqual([lp["ub"]["v"] for lp in loops], [4, 4])  # one per warp
        for lp, (write, col, n) in zip(loops, ((False, 64, 2), (True, 72, 1))):
            ev = lp["body"][-1]
            for w in range(4):
                env = {lp["var"]: w}
                env.update({s["var"]: value(s["expr"], env) for s in lp["body"][:-1]})
                self.assertEqual(value(ev["warp"], env), w)
                self.assertEqual(rects(ev, env), [("data", write, 32 * w, 32, col, n)])
        self.assertEqual(kir_errors(f), [])

    def test_load_with_reduction(self):
        # tcgen05.ld.red (sm_103): a load of the same cells, plus a reduction of them into
        # one more register per thread (data)
        red = self.BODY.replace(
            "tcgen05.ld.sync.aligned.32x32b.x2.b32 {%r30, %r31}, [%r22];",
            "tcgen05.ld.red.sync.aligned.32x32b.x2.max.abs.f32 {%r30, %r31}, {%r32}, [%r22];",
        )
        self.assertNotEqual(red, self.BODY)
        f, g = p1(red, threads=128), p1(self.BODY, threads=128)
        self.assertEqual(f.refusals, [])
        self.assertEqual(events(f, "tmem"), events(g, "tmem"))
        # the reduction is data: a branch on it refuses (a write the translator missed
        # would leave %r32 its old value, 7)
        branch = "\n    setp.eq.u32 %p13, %r32, 0;\n    @%p13 bra SKIP;\n    bar.sync 1;\nSKIP:"
        f = p1("    mov.b32 %r32, 7;\n" + red + branch, threads=128)
        self.assertIn("reaches a branch condition", refusal(f))

    def test_shapes(self):
        # every ld/st shape (ISA "Data Movement Shape") at lane 0, column 64 of one warp:
        # its rectangles; 16x32bx2's second access at the address plus its immediate (here
        # 8 columns, or 16 lanes: 1 << 20); .pack::16b / .unpack::16b double the columns
        shapes = [
            ("ld.sync.aligned.16x64b.x2.b32 {%r30, %r31}, [%r22]", [(0, 16, 64, 4)]),
            ("ld.sync.aligned.16x128b.x1.b32 {%r30, %r31}, [%r22]", [(0, 16, 64, 4)]),
            ("ld.sync.aligned.16x256b.x1.b32 {%r30, %r31, %r32, %r33}, [%r22]", [(0, 16, 64, 8)]),
            ("ld.sync.aligned.16x32bx2.x2.b32 {%r30, %r31}, [%r22], 8", [(0, 16, 64, 2), (0, 16, 72, 2)]),
            ("ld.sync.aligned.16x32bx2.x1.b32 {%r30}, [%r22], 1048576", [(0, 16, 64, 1), (16, 16, 64, 1)]),
            ("ld.sync.aligned.32x32b.x2.pack::16b.b32 {%r30, %r31}, [%r22]", [(0, 32, 64, 4)]),
            ("ld.sync.aligned.16x64b.x1.pack::16b.b32 {%r30}, [%r22]", [(0, 16, 64, 4)]),
            ("st.sync.aligned.16x32bx2.x1.b32 [%r22], 8, {%r30}", [(0, 16, 64, 1), (0, 16, 72, 1)]),
            ("st.sync.aligned.32x32b.x1.unpack::16b.b32 [%r22], {%r30}", [(0, 32, 64, 2)]),
        ]  # fmt: skip
        for ins, want in shapes:
            st = ins.startswith("st")
            wait = "st" if st else "ld"
            f = p1(f"""
    bar.sync 0;
    mov.b32 %r22, 64;
    mov.b32 %r30, 0;
    tcgen05.{ins};
    tcgen05.wait::{wait}.sync.aligned;""")
            self.assertEqual(f.refusals, [], ins)
            ev = events(f, "tmem")
            self.assertEqual(len(ev), 1, ins)
            self.assertEqual(rects(ev[0]), [("data", st, *r) for r in want], ins)
            self.assertEqual(kir_errors(f), [], ins)

    def test_one_warp_and_p0(self):
        f = p1(self.BODY)
        ev = events(f, "tmem")
        self.assertEqual([e["warp"]["v"] for e in ev], [0, 0])
        self.assertEqual(rects(ev[0]), [("data", False, 0, 32, 64, 2)])
        self.assertEqual(kir_errors(f), [])
        p0 = run(PRE + ALLOC + self.BODY + "\n    ret;\n", family="cute", threads=32)
        self.assertEqual(p0.refusals, [])
        self.assertIsNone(p0.tmem)
        self.assertEqual([e["ev"] for e in events(p0)], ["bar_init"])

    def test_16_lane_shapes(self):
        # lanes [L, L+16) of the address's lane L; columns per shape and .xN (.pack::16b /
        # .unpack::16b twice those: CUTLASS's _16b atoms take as many registers); .16x32bx2
        # two halves, the second at the immediate column offset
        cases = {
            "tcgen05.ld.sync.aligned.16x64b.x2.b32 {%r30, %r31}, [%r25];": [(False, 4)],
            "tcgen05.ld.sync.aligned.16x128b.x1.b32 {%r30, %r31}, [%r25];": [(False, 4)],
            "tcgen05.ld.sync.aligned.16x256b.x2.pack::16b.b32 {%r30, %r31, %r32, %r33, %r34, %r35, %r36, %r37}, [%r25];": [(False, 32)],
            "tcgen05.st.sync.aligned.16x256b.x1.b32 [%r25], {%r30, %r31, %r32, %r33};": [(True, 8)],
            "tcgen05.ld.sync.aligned.16x32bx2.x2.b32 {%r30, %r31}, [%r25], 8;": [(False, 2), (False, 2, 8)],
            "tcgen05.st.sync.aligned.16x32bx2.x1.unpack::16b.b32 [%r25], 2, {%r30};": [(True, 2), (True, 2, 2)],
        }  # fmt: skip
        for inst, want in cases.items():
            for lane in (0, 16):
                with self.subTest(inst=inst, lane=lane):
                    f = p1(f"    mov.b32 %r25, {(lane << 16) | 64};\n    {inst}")
                    self.assertEqual(f.refusals, [])
                    (ev,) = events(f, "tmem")
                    self.assertEqual(rects(ev), [("data", w[0], lane, 16, 64 + (w[2] if len(w) > 2 else 0), w[1])
                                                 for w in want])  # fmt: skip
                    self.assertEqual(kir_errors(f), [])

    def test_refusals(self):
        for inst in (
            "tcgen05.ld.sync.aligned.16x256b.x64.b32 {%r30}, [%r9];",  # over .x32
            "tcgen05.ld.sync.aligned.16x32bx2.x1.b32 {%r30}, [%r9], %r2;",  # no immediate
            "tcgen05.st.sync.aligned.16x64b.x256.b32 [%r9], {%r30};",  # over .x128
        ):
            with self.subTest(inst=inst):
                self.assertIn("R5:", refusal(p1("    " + inst)))
        f = p1("    tcgen05.ld.sync.aligned.32x32b.x1.b32 {%r30}, [%r1];")
        self.assertIn("R6: tcgen05.ld: an operand varies across the lanes", refusal(f))
        f = p1("""
    setp.lt.u32 %p13, %r1, 16;
    @%p13 tcgen05.ld.sync.aligned.32x32b.x1.b32 {%r30}, [%r9];""")
        self.assertIn("R6: tcgen05.ld with only part of a warp", refusal(f))
        f = p1("""
    ld.global.u32 %r20, [%rd1];
    setp.lt.u32 %p13, %r1, %r20;
    @%p13 tcgen05.ld.sync.aligned.32x32b.x1.b32 {%r30}, [%r9];""")
        self.assertIn(
            "R6: tcgen05.ld under a lane condition that depends on runtime", refusal(f)
        )
        f = p1("    @%p11 tcgen05.wait::ld.sync.aligned;", threads=64)
        self.assertIn(
            "R7: tcgen05.wait::ld reached by only part of the role", refusal(f)
        )
        f = p1("""
    ld.shared.u32 %r20, [%r10+16];
    tcgen05.ld.sync.aligned.32x32b.x1.b32 {%r30}, [%r20];""")
        self.assertIn("R1: tcgen05.ld: data value from ld.shared", refusal(f))
        f = p1("    tcgen05.ld.sync.aligned.32x32b.x1.b32 {%r30}, [%r10];")
        self.assertIn(
            "R1: tcgen05.ld: a memory address used as a TMEM address", refusal(f)
        )


# One warp's MMA pipeline: two scale-factor copies, a block-scaled MMA (idesc known in
# its shape bits only), a dense MMA with A in TMEM, a shift, and a commit, all by
# elected lanes. Block-scaled idesc: M >> 7 = 1 at bits 27-28, N >> 3 = 32 (N 256) at
# 17-22, bit 13 runtime; dense 0x8200490: M >> 4 = 8 at 24-28, N >> 3 = 16 (N 128).
MMA = """
    setp.eq.s32 %p15, %r2, 1;
    elect.sync %r23|%p13, -1;
    mov.b32 %r40, 384;
    @%p13 tcgen05.cp.cta_group::1.32x128b.warpx4 [%r40], %rd5;
    mov.b32 %r41, 392;
    @%p13 tcgen05.cp.cta_group::1.128x256b [%r41], %rd5;
    tcgen05.wait::st.sync.aligned;
    selp.b32 %r44, 138420224, 138412032, %p15;
    mov.b32 %r45, 1073742208;
    mov.b32 %r42, 0;
    @%p13 tcgen05.mma.cta_group::1.kind::mxf8f6f4.block_scale.scale_vec::1X [%r42], %rd5, %rd6, %r44, [%r45], [%r41], %p14;
    mov.b32 %r46, 0x8200490;
    mov.b32 %r43, 256;
    @%p13 tcgen05.mma.cta_group::1.kind::f16 [%r43], [%r42+8], %rd6, %r46, {%r9, %r9, %r9, %r9}, 1;
    @%p13 tcgen05.shift.cta_group::1.down [%r40];
    elect.sync %r24|%p16, -1;
    @%p16 tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%r10];
"""


class CpMma(unittest.TestCase):
    def test_pipeline(self):
        f = p1(MMA)
        self.assertEqual(f.refusals, [])
        evs = [
            e for e in events(f) if e["ev"] in ("tmem", "tmem_wait", "commit_arrive")
        ]
        self.assertEqual([(e["ev"], e.get("inst")) for e in evs], [
            ("tmem", "cp"), ("tmem", "cp"), ("tmem_wait", None), ("tmem", "mma"),
            ("tmem", "mma"), ("tmem", "cp"), ("commit_arrive", None)])  # fmt: skip
        self.assertEqual(rects(evs[0]), [("data", True, 0, 128, 384, 4)])
        self.assertEqual(rects(evs[1]), [("data", True, 0, 128, 392, 8)])
        # SFA's byte selector (bits 30-31 of its address) dropped; SFB 8 columns (N 256)
        self.assertEqual(rects(evs[3]), [("d", True, 0, 128, 0, 256), ("sf", False, 0, 128, 384, 4),
                                         ("sf", False, 0, 128, 392, 8)])  # fmt: skip
        self.assertEqual(
            rects(evs[4]), [("d", True, 0, 128, 256, 128), ("a", False, 0, 128, 8, 8)]
        )
        self.assertEqual(rects(evs[5]), [("data", True, 0, 128, 384, 8)])  # the shift
        self.assertTrue(
            all(e["warp"]["v"] == 0 and "cta_mask" not in e for e in evs[:2])
        )
        self.assertEqual(kir_errors(f), [])

    def test_collector(self):
        # .collector::a::fill keeps A for the next MMA, ::lastuse reads that copy: both
        # are MMAs reading A from its operand (a TMEM A here: 8 columns at 8)
        f = p1(
            """
    elect.sync %r23|%p13, -1;
    mov.b32 %r46, 0x8200490;
    mov.b32 %r42, 0;
    mov.b32 %r43, 256;
    @%p13 tcgen05.mma.cta_group::1.kind::f16.collector::a::fill [%r43], [%r42+8], %rd6, %r46, 1;
    @%p13 tcgen05.mma.cta_group::1.kind::f16.collector::a::lastuse [%r42], [%r42+8], %rd6, %r46, 1;"""
        )
        self.assertEqual(f.refusals, [])
        fill, last = events(f, "tmem")
        self.assertEqual(
            rects(fill), [("d", True, 0, 128, 256, 128), ("a", False, 0, 128, 8, 8)]
        )
        self.assertEqual(
            rects(last), [("d", True, 0, 128, 0, 128), ("a", False, 0, 128, 8, 8)]
        )
        self.assertEqual(kir_errors(f), [])

    def test_m64(self):
        # M = 64, cta_group::1: D (and a TMEM A) in the lanes [L + 32q, +16) of each lane
        # quarter q (half sub-partitions), L the address's lane
        for lane in (0, 16):
            with self.subTest(lane=lane):
                f = p1(f"""
    elect.sync %r23|%p13, -1;
    mov.b32 %r46, 0x4200490;
    mov.b32 %r42, {lane << 16};
    mov.b32 %r43, {(lane << 16) | 256};
    @%p13 tcgen05.mma.cta_group::1.kind::f16 [%r43], %rd5, %rd6, %r46, 1;
    @%p13 tcgen05.mma.cta_group::1.kind::f16 [%r43], [%r42+8], %rd6, %r46, 1;""")
                self.assertEqual(f.refusals, [])
                ss, ts = events(f, "tmem")
                d = [("d", True, lane + 32 * q, 16, 256, 128) for q in range(4)]
                self.assertEqual(rects(ss), d)
                self.assertEqual(
                    rects(ts),
                    d + [("a", False, lane + 32 * q, 16, 8, 8) for q in range(4)],
                )
                self.assertEqual(kir_errors(f), [])

    def test_weight_stationary(self):
        # tcgen05.mma.ws (with its .collector::b<k>::* qualifier): P0 reads it as
        # tcgen05.mma; the P1 pass has no TMEM footprint model for it (R5)
        ws = """
    elect.sync %r23|%p13, -1;
    mov.b32 %r46, 0x8200490;
    mov.b32 %r43, 256;
    @%p13 tcgen05.mma.ws.cta_group::1.kind::f16.collector::b0::fill [%r43], %rd5, %rd6, %r46, 1;"""
        plain = ws.replace(".ws", "").replace(".collector::b0::fill", "")
        f = run(PRE + ALLOC + ws + "\n    ret;\n", family="cute", threads=32)
        g = run(PRE + ALLOC + plain + "\n    ret;\n", family="cute", threads=32)
        self.assertEqual(f.refusals, [])
        self.assertEqual(events(f), events(g))
        self.assertIn("R5: tcgen05.mma.ws.cta_group::1.kind::f16 (the weight-stationary MMA",
                      refusal(p1(ws)))  # fmt: skip

    def test_cta_pair(self):
        f = p1(
            """
    elect.sync %r23|%p13, -1;
    mov.b32 %r46, 0x8200490;
    mov.b32 %r43, 256;
    @%p13 tcgen05.mma.cta_group::2.kind::f16 [%r43], %rd5, %rd6, %r46, 1;
    mov.b32 %r40, 384;
    @%p13 tcgen05.cp.cta_group::2.32x128b.warpx4 [%r40], %rd5;""",
            cluster=(2, 1, 1),
        )
        self.assertEqual(f.refusals, [])
        mma, cp = events(f, "tmem")
        self.assertEqual(rects(mma), [("d", True, 0, 128, 256, 64)])  # M 128: N / 2
        for e in (mma, cp):  # 3 << (rank & ~1), rank = pid.x % 2
            self.assertEqual(e["cta_mask"]["o"], "shl")
            self.assertEqual(e["cta_mask"]["a"]["v"], 3)
        self.assertEqual(kir_errors(f), [])
        f = p1("    @%p12 tcgen05.cp.cta_group::2.32x128b.warpx4 [%r9], %rd5;")
        self.assertIn("R5: cp cta_group::2 without a cluster of CTA pairs", refusal(f))

    def test_refusals(self):
        bad = {
            "    @%p12 tcgen05.mma.cta_group::1.kind::f16 [%r9], %rd5, %rd6, %r2, 1;":
                "R5: tcgen05.mma instruction descriptor whose shape bits are not known",
            "    mov.b32 %r46, 0x2200490;\n    @%p12 tcgen05.mma.cta_group::1.kind::f16 [%r9], %rd5, %rd6, %r46, 1;":
                "R5: tcgen05.mma.cta_group::1.kind::f16 32x128",
            "    mov.b32 %r46, 0x8420000;\n    @%p12 tcgen05.mma.cta_group::1.kind::mxf4.block_scale.scale_vec::2X [%r9], %rd5, %rd6, %r46, [%r9], [%r9], 1;":
                "R5: tcgen05.mma.cta_group::1.kind::mxf4 128x264",
            "    @%p12 tcgen05.cp.cta_group::1.4x256b [%r9], %rd5;": "R5: tcgen05.cp.cta_group::1.4x256b",
            "    setp.lt.u32 %p13, %r1, 2;\n    @%p13 tcgen05.cp.cta_group::1.128x128b [%r9], %rd5;":
                "R6: tcgen05.cp issued by 2 threads",
            "    @%p12 tcgen05.cp.cta_group::1.128x128b [%r1], %rd5;":
                "R6: tcgen05.cp: an operand varies across the lanes",
        }  # fmt: skip
        for body, want in bad.items():
            with self.subTest(body=body):
                self.assertIn(want, refusal(p1(body)))
        f = p1("    @%p12 tcgen05.cp.cta_group::1.128x128b [%r9], %rd5;", threads=64)
        self.assertIn("R6: tcgen05.cp in a role of 2 warps", refusal(f))

    def test_commit_issuers(self):
        # an elected lane's MMA and thread 0's commit: the commit covers the MMA only if
        # elect.sync elects thread 0 (unspecified), so P1-1 takes it as a plain arrive,
        # noted (R10)
        f = p1("""
    elect.sync %r23|%p13, -1;
    mov.b32 %r46, 0x8200490;
    @%p13 tcgen05.mma.cta_group::1.kind::f16 [%r9], %rd5, %rd6, %r46, 1;
    @%p12 tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%r10];""")
        self.assertEqual(f.refusals, [])
        self.assertEqual([e["ev"] for e in events(f) if "bar" in e and e["ev"] != "bar_init"],
                         ["arrive"])  # fmt: skip
        (note,) = [n for n in f.notes if "R10" in n["msg"]]
        self.assertIn("covering none of them", note["msg"])
        self.assertEqual(kir_errors(f), [])
        # the commit under the negation of the elect.sync (directly, or and.pred with
        # warp 0): the other 31 lanes, never the MMA's issuer: plain arrives too
        mma = """
    elect.sync %r23|%p13, -1;
    mov.b32 %r46, 0x8200490;
    @%p13 tcgen05.mma.cta_group::1.kind::f16 [%r9], %rd5, %rd6, %r46, 1;
"""
        commit = "    @{p} tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%r10];"
        for other in ("", "    not.pred %p17, %p13;\n    and.pred %p18, %p11, %p17;\n"):
            with self.subTest(other=other):
                f = p1(mma + other + commit.format(p="%p18" if other else "!%p13"))
                self.assertEqual(f.refusals, [])
                self.assertNotIn("commit_arrive", [e["ev"] for e in events(f)])
        # by the elected lane both (another elect.sync elects the same lane): a commit
        mine = p1(mma + "    elect.sync %r24|%p16, -1;\n" + commit.format(p="%p16"))
        self.assertEqual(mine.refusals, [])
        self.assertIn("commit_arrive", [e["ev"] for e in events(mine)])
        self.assertFalse([n for n in mine.notes if "R10" in n["msg"]])
        # both, then thread 0's commit: the elected lane's stays a commit
        both = p1(mma + "    elect.sync %r24|%p16, -1;\n" + commit.format(p="%p16") + "\n"
                  + commit.format(p="%p12"))  # fmt: skip
        self.assertEqual([e["ev"] for e in events(both) if e["ev"] in ("arrive", "commit_arrive")],
                         ["commit_arrive", "arrive"])  # fmt: skip
        # the other lanes' commit and no cp/mma: nothing for R10 to match
        alone = p1("    elect.sync %r23|%p13, -1;\n" + commit.format(p="!%p13"))
        self.assertEqual(alone.refusals, [])
        self.assertIn("commit_arrive", [e["ev"] for e in events(alone)])
        f = p1("""
    mov.b32 %r46, 0x8200490;
    @%p12 tcgen05.mma.cta_group::1.kind::f16 [%r9], %rd5, %rd6, %r46, 1;
    @%p12 tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%r10];""")
        self.assertEqual(f.refusals, [])  # one fixed thread issues both
        self.assertIn("commit_arrive", [e["ev"] for e in events(f)])
        # MMAs by the elected lane and by thread 0: refused
        f = p1(
            mma
            + "    @%p12 tcgen05.mma.cta_group::1.kind::f16 [%r9], %rd5, %rd6, %r46, 1;"
        )
        self.assertIn(
            "R10: role warps0_0 issues its cp/mma by different threads", refusal(f)
        )

    def test_commit_by_another_thread_counts_once(self):
        # R10's plain arrive arrives once per issuing thread, as the commit did, and is
        # counted with the role's other arrives: beside an arrive by all 32 lanes the
        # role's threads_per_issue is 1 and that arrive's n is 32 (as one issue of 32
        # threads, thread 0's arrive would complete 32 phases of its count-1 barrier;
        # tests/lean/p1 r10_plain_arrive)
        every = ("    @%p12 mbarrier.init.shared::cta.b64 [%r10+8], 32;\n    bar.sync 0;\n"
                 "    mbarrier.arrive.shared::cta.b64 %rd9, [%r10+8];\n")  # fmt: skip
        mma = """
    elect.sync %r23|%p13, -1;
    mov.b32 %r46, 0x8200490;
    @%p13 tcgen05.mma.cta_group::1.kind::f16 [%r9], %rd5, %rd6, %r46, 1;
"""
        commit = "    @{p} tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%r10];"

        def counts(f):
            self.assertEqual(f.refusals, [])
            return [r["threads_per_issue"] for r in f.roles], [
                (e["ev"], e["bar"], e.get("n")) for e in events(f)
                if e["ev"] in ("arrive", "commit_arrive")]  # fmt: skip

        f = p1(every + mma + commit.format(p="%p12"))
        self.assertEqual(
            counts(f), ([1], [("arrive", "mbar_8", 32), ("arrive", "mbar_0", None)])
        )
        self.assertEqual(kir_errors(f), [])
        # the elected lane's commit stays a commit_arrive (one arrival, whatever the count)
        f = p1(
            every + mma + "    elect.sync %r24|%p16, -1;\n" + commit.format(p="%p16")
        )
        self.assertEqual(
            counts(f),
            ([32], [("arrive", "mbar_8", None), ("commit_arrive", "mbar_0", None)]),
        )

    def test_other_thread_commit_refusals(self):
        # a commit by another thread than the cp/mma's to other CTAs (a cta_mask), or by
        # threads that depend on runtime values: refused (R10)
        mma = """
    elect.sync %r23|%p13, -1;
    mov.b32 %r46, 0x8200490;
    @%p13 tcgen05.mma.cta_group::1.kind::f16 [%r9], %rd5, %rd6, %r46, 1;
"""
        multicast = ("    mov.u16 %rs1, 3;\n    @{p} tcgen05.commit.cta_group::1.mbarrier::arrive::one."
                     "shared::cluster.multicast::cluster.b64 [%r10], %rs1;")  # fmt: skip
        want = "R10: role warps0_0 issues its cp/mma and a commit to another CTA or by threads"
        self.assertIn(
            want, refusal(p1(mma + multicast.format(p="%p12"), cluster=(2, 1, 1)))
        )
        runtime = ("    setp.lt.u32 %p20, %r1, %r2;\n    @%p20 tcgen05.commit.cta_group::1."
                   "mbarrier::arrive::one.shared::cluster.b64 [%r10];")  # fmt: skip
        self.assertIn(want, refusal(p1(mma + runtime)))
        # the elected lane's multicast commit: a commit_arrive, not refused
        f = p1(mma + multicast.format(p="%p13"), cluster=(2, 1, 1))
        self.assertEqual(f.refusals, [])
        self.assertIn("commit_arrive", [e["ev"] for e in events(f)])


class Allocation(unittest.TestCase):
    ACCESS = "    mov.b32 %r25, 0;\n    tcgen05.ld.sync.aligned.32x32b.x1.b32 {%r30}, [%r25];"

    def test_rules(self):
        cases = {
            "": "R2: 0 TMEM allocations",
            "    tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%r10+16], 512;":
                "R2: 2 TMEM allocations",  # warps 0 and 1
            "    @%p11 tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%r10+16], 128;":
                "R3: absolute TMEM addresses with a 128-column allocation",
            "    @%p11 tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%r10+16], %r2;":
                "R2: tcgen05.alloc with a non-constant column count",
            "    @%p11 tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%r10+16], 96;":
                "R2: 96 columns",
            "    ld.global.u32 %r20, [%rd1];\n    setp.lt.u32 %p13, %r1, %r20;\n"
            "    @%p13 tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%r10+16], 512;":
                "R2: tcgen05.alloc under a runtime lane condition",
        }  # fmt: skip
        for alloc, want in cases.items():
            with self.subTest(alloc=alloc):
                self.assertIn(want, refusal(p1(self.ACCESS, alloc=alloc, threads=64)))
        f = p1(
            """
    mov.b32 %r20, 0;
L:
    @%p11 tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%r10+16], 512;
    add.s32 %r20, %r20, 1;
    setp.lt.s32 %p13, %r20, %r2;
    @%p13 bra L;""",
            alloc="",
        )
        self.assertIn("R2: tcgen05.alloc inside a loop", refusal(f))

    def test_no_tmem(self):
        f = p1("    bar.sync 0;", alloc="")
        self.assertEqual((f.refusals, f.tmem), ([], None))  # no tcgen05: no P1 events
        self.assertEqual([e["ev"] for e in events(f)], ["bar_init"])
        f = p1("    @%p12 tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%r10];\n"
               "    bar.sync 0;", alloc="")  # fmt: skip
        self.assertEqual(
            (f.refusals, f.tmem), ([], None)
        )  # nothing allocated or accessed


class AlignedPaths(unittest.TestCase):
    """LLVM's jump threading of `if (tid == 0) {init}; if (warp == 0) {alloc}`: the alloc
    block entered from the init block (lane 0) and from the else arm (lanes 1-31), so
    regions.py emits it on both paths (interp.check_aligned_paths)."""

    JT = """
    setp.eq.s32 %p1, %r1, 0;
    @!%p1 bra $L__BB0_2;
    mbarrier.init.shared::cta.b64 [%r10+8], 1;
    bra.uni $L__BB0_3;
$L__BB0_2:
    setp.gt.u32 %p2, %r1, {last};
    @%p2 bra $L__BB0_4;
$L__BB0_3:
    tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%r10+16], 512;
    tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;
$L__BB0_4:
    bar.sync 0;
"""
    ACCESS = Allocation.ACCESS

    def p0(self, alloc):
        return run(
            PRE + alloc + self.ACCESS + "\n    ret;\n", family="cute", threads=64
        )

    def test_paths_of_whole_warps(self):
        jt = self.JT.replace("{last}", "31")
        f = self.p0(jt)  # P0: one execution per warp, and a note per instruction
        self.assertEqual(f.refusals, [])
        self.assertEqual(kir_errors(f), [])
        self.assertEqual(len(f.notes), 2)
        self.assertEqual(T.notes_top(f), {"notes": f.notes})  # what every writer adds
        self.assertEqual(T.notes_top(self.p0("")), {})
        for n, what in zip(
            f.notes, ("tcgen05.alloc", "tcgen05.relinquish_alloc_permit")
        ):
            self.assertIn(f"{what}.cta_group::1.sync.aligned", n["msg"])
            self.assertIn("reached by the lanes of warp(s) [0] on 2 paths", n["msg"])
        f = p1(self.ACCESS, alloc=jt, threads=64)  # P1-1: one allocation (warp 0)
        self.assertEqual((f.refusals, f.tmem), ([], {"cols": 512, "base": "zero"}))
        self.assertEqual(len(f.notes), 2)

    def test_refusals(self):
        jt = self.JT.replace("{last}", "15")  # lanes 0-15 of warp 0: not whole warps
        loop = (
            "    mov.b32 %r20, 0;\nL:\n"
            + self.JT.replace("{last}", "31").replace("$L__BB0_4:", "$L__BB0_4:\n"
              "    add.s32 %r20, %r20, 1;\n    setp.lt.s32 %p13, %r20, %r2;\n    @%p13 bra L;")
        )  # fmt: skip
        differs = "tcgen05.alloc.cta_group::1.sync.aligned.shared under a condition that differs"
        cases = {  # alloc -> the P0 refusal, the P1-1 one
            jt: (differs, differs),
            # a bound that is a runtime value: the paths' lanes are not known
            self.JT.replace("{last}", "%r2"): (differs, "R2: tcgen05.alloc under a runtime lane condition"),
            loop: (differs, "R2: tcgen05.alloc inside a loop"),  # in a loop: judged at once
        }  # fmt: skip
        for alloc, (want0, want1) in cases.items():
            with self.subTest(alloc=alloc):
                self.assertIn(want0, refusal(self.p0(alloc)))
                self.assertIn(want1, refusal(p1(self.ACCESS, alloc=alloc, threads=64)))

    def test_overlapping_paths(self):
        # executions whose masks overlap (lane 0 on two of them) are no single run in every
        # lane of the warp, though their union is: refused. A CFG's paths are disjoint (each
        # lane takes one), so the overlap is injected: a third execution under the union of
        # the real two (lane 0 via the init block, lanes 1-31 via the else arm)
        real = interp.Translator.check_aligned_paths

        def overlapping(tr) -> None:
            for i, what, _mask, _ok in list(tr.aligned_paths)[:1]:
                masks = [m for j, _w, m, _o in tr.aligned_paths if j is i]
                tr.aligned_paths.append((i, what, interp._fold("or", masks), False))
            real(tr)

        jt = self.JT.replace("{last}", "31")
        with mock.patch.object(interp.Translator, "check_aligned_paths", overlapping):
            self.assertIn(
                "tcgen05.alloc.cta_group::1.sync.aligned.shared under a condition that differs",
                refusal(self.p0(jt)),
            )

    def test_two_warps_on_two_paths(self):
        # warp 0 reaches the alloc through the init block, warp 1 through the else arm: each
        # execution is a whole warp's (no note), and P1-1 counts one allocation per
        # execution: two, refused (R2)
        jt = self.JT.replace("setp.eq.s32 %p1, %r1, 0;", "setp.lt.u32 %p1, %r1, 32;")
        jt = jt.replace("{last}", "63")
        f = self.p0(jt)
        self.assertEqual((f.refusals, f.notes), ([], []))
        self.assertIn(
            "R2: 2 TMEM allocations (exactly one is supported)",
            refusal(p1(self.ACCESS, alloc=jt, threads=64)),
        )


class RelativeAddresses(unittest.TestCase):
    # Triton's addresses: the allocation's (read back from its slot at smem+16 after a
    # barrier) plus a lane quarter and 64 columns, in a 128-column allocation
    ALLOC128 = ALLOC.replace("%r9;", "128;")
    READ = """
    bar.sync 0;
    ld.shared.b32 %r40, [smem+16];
    add.s32 %r41, %r40, 64;
    and.b32 %r20, %r3, 3;
    shl.b32 %r21, %r20, 21;
    add.s32 %r22, %r41, %r21;
    tcgen05.ld.sync.aligned.32x32b.x2.b32 {%r30, %r31}, [%r22];
    tcgen05.wait::ld.sync.aligned;"""

    def check(self, f, warps=4):
        self.assertEqual(f.refusals, [])
        self.assertEqual(f.tmem, {"cols": 128, "base": "relative"})
        got = []
        for r in f.roles:
            for lp in (s for s in statements(r["body"]) if s["op"] == "for"):
                ev = lp["body"][-1]
                for w in range(lp["ub"]["v"]):
                    env = {lp["var"]: w}
                    env.update(
                        {s["var"]: value(s["expr"], env) for s in lp["body"][:-1]}
                    )
                    got.append((value(ev["warp"], env), rects(ev, env)))
            got += [(e["warp"]["v"], rects(e)) for e in events(f, "tmem", r["name"])
                    if isinstance(e["warp"], dict) and e["warp"]["e"] == "const"]  # fmt: skip
        self.assertEqual(sorted(got), [(w, [("data", False, 32 * w, 32, 64, 2)])
                                       for w in range(warps)])  # fmt: skip
        self.assertEqual(kir_errors(f), [])

    def test_either_family(self):
        for family in ("cute", "ttgir"):
            with self.subTest(family=family):
                self.check(
                    p1(self.READ, alloc=self.ALLOC128, threads=128, family=family)
                )

    def test_64_bit_arithmetic(self):
        # LLVM's trunc(zext(base + 64) + 2^21 w): the same 32 bits as base + 64 + 2^21 w
        wide = self.READ.replace(
            "    add.s32 %r22, %r41, %r21;\n",
            "    cvt.u64.u32 %rd40, %r41;\n    cvt.u64.u32 %rd41, %r21;\n"
            "    add.s64 %rd42, %rd40, %rd41;\n    cvt.u32.u64 %r22, %rd42;\n",
        )
        self.assertNotEqual(wide, self.READ)
        self.check(p1(wide, alloc=self.ALLOC128, threads=128, family="ttgir"))
        # twice the base is no offset from it, at 64 bits too
        twice = wide.replace(
            "    add.s64 %rd42, %rd40, %rd41;\n", "    add.s64 %rd42, %rd40, %rd40;\n"
        )
        f = p1(twice, alloc=self.ALLOC128, threads=128, family="ttgir")
        self.assertIn("R1: tcgen05.ld:", refusal(f))

    def test_mixed_with_absolute_under_512_columns(self):
        # a 512-column allocation's address is 0, so an address relative to it is the
        # absolute one: both kinds mix (base "zero"); under 512 columns that is R3
        absolute = "\n    mov.b32 %r25, 0;\n    tcgen05.ld.sync.aligned.32x32b.x1.b32 {%r30}, [%r25];"
        f = p1(self.READ + absolute, threads=128, family="ttgir")
        self.assertEqual((f.refusals, f.tmem), ([], {"cols": 512, "base": "zero"}))
        self.assertEqual(kir_errors(f), [])
        f = p1(self.READ + absolute, alloc=self.ALLOC128, threads=128, family="ttgir")
        self.assertIn("R3: absolute and allocation-relative TMEM addresses mixed with a "
                      "128-column allocation", refusal(f))  # fmt: skip

    def test_part_without_the_allocating_warp(self):
        # a thread-0 arrive splits the role: warps 1-3 read the slot after the barrier
        # warp 0 passed once it allocated; a count must cover the role before the split (a
        # barrier of 96 threads may complete with warps 1-3 alone)
        arrive = "    @%p12 mbarrier.arrive.shared::cta.b64 _, [%r10];\n"
        for bar in ("bar.sync 0;", "bar.sync 0, 128;"):
            with self.subTest(bar=bar):
                body = self.READ.replace("bar.sync 0;", bar)
                f = p1(body, alloc=arrive + self.ALLOC128, threads=128)
                self.assertEqual([r["name"] for r in f.roles], ["warps0_0", "warps1_3"])
                self.check(f)
        f = p1(self.READ.replace("bar.sync 0;", "bar.sync 0, 96;"),
               alloc=arrive + self.ALLOC128, threads=128)  # fmt: skip
        self.assertIn("R1: tcgen05.alloc's address read back after a named barrier: 128 "
                      "threads run named barrier 0, of count 96", refusal(f))  # fmt: skip

    def test_slot_read_in_p1_1_passes_only(self):
        # the slot gives the allocation's address in a P1-1 pass only: in the P0 pass and
        # a P1-2 pass alone it is data, as before (a branch on it, around a write into a
        # bulk store's source, is a branch on data there)
        body = (
            self.ALLOC128
            + """
    bar.sync 0;
    ld.shared.b32 %r40, [smem+16];
    setp.eq.s32 %p20, %r40, 0;
    @%p20 bra SKIP;
    st.shared.u32 [%r10+256], %r1;
SKIP:
    @%p12 cp.async.bulk.global.shared::cta.bulk_group [%rd1], [%r10+256], 2048;
    @%p12 cp.async.bulk.commit_group;
    @%p12 cp.async.bulk.wait_group.read 0;
"""
        )
        got = {str(specs): refusal(run(PRE + body + "\n    ret;\n", threads=128, p1=specs))
               for specs in ([], ["P1-1"], ["P1-2"], ["P1-1", "P1-2"])}  # fmt: skip
        data = (
            "data value from setp of data at fbcode/k.py:1 reaches a branch condition"
        )
        base = "data value from an address transformed by setp.eq.s32 at fbcode/k.py:1"
        self.assertEqual({k: (data in v, base in v) for k, v in got.items()}, {
            "[]": (True, False), "['P1-2']": (True, False),
            "['P1-1']": (False, True), "['P1-1', 'P1-2']": (False, True)})  # fmt: skip

    def test_broadcast_in_p1_1_passes_only(self):
        # a shuffle broadcasting lane 0's tid * tid, a global store's offset: in a P1-1 pass
        # its value there (an expression of the warp), in the P0 pass and a P1-2 pass alone
        # the lane table as before; the offsets are the same
        body = (
            ALLOC
            + """
    mul.lo.u32 %r49, %r1, %r1;
    shfl.sync.idx.b32 %r50, %r49, 0, 31, -1;
    mul.wide.u32 %rd5, %r50, 4;
    add.s64 %rd6, %rd1, %rd5;
    st.global.u32 [%rd6], %r1;
    @%p12 cp.async.bulk.global.shared::cta.bulk_group [%rd1], [%r10+4096], 2048;
    @%p12 cp.async.bulk.commit_group;
    @%p12 cp.async.bulk.wait_group.read 0;
"""
        )
        got = {}
        for specs in ([], ["P1-1"], ["P1-2"], ["P1-1", "P1-2"]):
            f = run(PRE + body + "\n    ret;\n", family="cute", threads=128, p1=specs)
            self.assertEqual(f.refusals, [])
            offs = sorted(
                o for t in evaluate(f, {"n": 1}) if t[0] == "gstore" for o in t[2]
            )
            got[str(specs)] = (events(f, "gstore")[0]["offsets"], offs)
        self.assertEqual(got["[]"], got["['P1-2']"])
        self.assertEqual(got["['P1-1']"], got["['P1-1', 'P1-2']"])
        self.assertNotEqual(got["[]"][0], got["['P1-1']"][0])
        self.assertEqual(got["[]"][1], got["['P1-1']"][1])

    def test_barriers(self):
        # the barrier between the allocation and the read orders the allocating warp with
        # every thread of the role (128): a sync (not an arrive) that every thread runs (no
        # guard), with no thread count or a count of at least 128 (a register's too, read
        # where the barrier reads it)
        ok = [
            "bar.sync 1, 128;",
            "barrier.sync 1, 128;",
            "bar.red.popc.u32 %r15, 1, %p11;",
            "bar.red.popc.u32 %r15, 1, 128, %p11;",
            "mov.b32 %r14, 128;\n    bar.sync 1, %r14;",
        ]
        refused = ["bar.sync 1, 32;", "barrier.sync.aligned 1, 96;", "bar.arrive 0, 128;",
                   "bar.red.popc.u32 %r15, 1, 32, %p11;",
                   "setp.ne.s32 %p13, %r2, 0;\n    @%p13 bar.sync 0;",
                   "mov.b32 %r14, 32;\n    bar.sync 1, %r14;\n    mov.b32 %r14, 128;"]  # fmt: skip
        for bar in ok + refused:
            with self.subTest(bar=bar):
                body = self.READ.replace("bar.sync 0;", bar)
                f = p1(body, alloc=self.ALLOC128, threads=128, family="ttgir")
                if bar in ok:
                    self.check(f)
                else:
                    self.assertIn(
                        "R1: tcgen05.ld: data value from ld.shared.b32", refusal(f)
                    )

    def test_broadcast_warp_id_in_a_loop(self):
        # the lane quarter from a shuffle's broadcast of the warp id, the address carried
        # by a loop (+32 columns a trip): one uniform slot plus the warp's part
        body = """
    bar.sync 0;
    ld.shared.b32 %r40, [smem+16];
    shfl.sync.idx.b32 %r50, %r3, 0, 31, -1;
    and.b32 %r51, %r50, 3;
    shl.b32 %r52, %r51, 21;
    add.s32 %r53, %r40, %r52;
    mov.b32 %r60, 0;
L:
    tcgen05.ld.sync.aligned.32x32b.x2.b32 {%r30, %r31}, [%r53];
    tcgen05.wait::ld.sync.aligned;
    add.s32 %r53, %r53, 32;
    add.s32 %r60, %r60, 1;
    setp.lt.s32 %p13, %r60, %r2;
    @%p13 bra L;"""
        f = p1(body, alloc=self.ALLOC128, threads=128, family="ttgir")
        self.assertEqual((f.refusals, f.tmem), ([], {"cols": 128, "base": "relative"}))
        self.assertEqual(kir_errors(f), [])

    def test_refusals(self):
        read = "    ld.shared.b32 %r40, [smem+16];"
        # the read through the alloc's address register, redefined in between (scalar,
        # vector, pair destinations): the alloc's slot is no longer where it points
        reread = "    ld.shared.b32 %r40, [%r10+16];"
        moved = "    add.s32 %r13, %r10, 64;\n"
        cases = {
            # no barrier between the allocation and the read
            self.READ.replace("    bar.sync 0;\n", ""): "R1: tcgen05.ld: data value from ld.shared.b32",
            # the role writes shared memory in between (an mbarrier object too)
            self.READ.replace(read, "    st.shared.u32 [smem+32], %r1;\n" + read):
                "R1: tcgen05.ld: data value from ld.shared.b32",
            self.READ.replace(read, "    @%p12 mbarrier.arrive.shared::cta.b64 _, [%r10];\n" + read):
                "R1: tcgen05.ld: data value from ld.shared.b32",
            self.READ.replace(read, "    add.s32 %r10, %r10, 64;\n" + reread):
                "R1: tcgen05.ld: data value from ld.shared.b32",
            self.READ.replace(read, moved + "    cvt.u64.u32 %rd7, %r13;\n    mov.b64 {%r10, %r11}, %rd7;\n" + reread):
                "R1: tcgen05.ld: data value from ld.shared.b32",
            self.READ.replace(read, moved + "    shfl.sync.idx.b32 %r10|%p5, %r13, 0, 31, -1;\n" + reread):
                "R1: tcgen05.ld: data value from ld.shared.b32",
            # another slot, or more than the slot's 4 bytes
            self.READ.replace("[smem+16]", "[smem+20]"): "R1: tcgen05.ld: data value from ld.shared.b32",
            self.READ.replace(read, "    ld.shared.u64 %rd40, [smem+16];\n    cvt.u32.u64 %r40, %rd40;"):
                "R1: tcgen05.ld: data value from ld.shared.u64",
            # no offset from the allocation's address
            self.READ.replace("add.s32 %r41, %r40, 64;", "sub.s32 %r41, 64, %r40;"):
                "R1: tcgen05.ld: an address that is no offset from the TMEM allocation's",
            # an absolute address too
            self.READ + "\n    mov.b32 %r25, 0;\n    tcgen05.ld.sync.aligned.32x32b.x1.b32 {%r30}, [%r25];":
                "R3: absolute and allocation-relative TMEM addresses mixed",
        }  # fmt: skip
        for body, want in cases.items():
            with self.subTest(body=body):
                f = p1(body, alloc=self.ALLOC128, threads=128, family="ttgir")
                self.assertIn(want, refusal(f))
        # the reads through the alloc's own address register, not redefined: the slot
        self.check(
            p1(
                self.READ.replace(read, reread),
                alloc=self.ALLOC128,
                threads=128,
                family="ttgir",
            )
        )
        # the allocation in a block of its own (skipped where n == 0): not before the read
        # in the read's block
        skip = (
            "    setp.eq.s32 %p13, %r2, 0;\n    @%p13 bra SKIP;\n"
            + self.ALLOC128
            + "SKIP:\n"
        )
        f = p1(self.READ, alloc=skip, threads=128, family="ttgir")
        self.assertIn("R1: tcgen05.ld: data value from ld.shared.b32", refusal(f))


class PublishedSlot(unittest.TestCase):
    # CuTe's TmemAllocator: warp 0 allocates in a block of its own, then every warp of the
    # CTA (5 warps: the epilogue's 4 and the MMA warp) runs `bar.sync 2, 160` and reads the
    # slot back; a thread-0 arrive splits warp 0 off (P1 roles warps0_0, warps1_4), so the
    # other role reads what warp 0's allocation wrote
    BODY = """
    @%p12 mbarrier.arrive.shared::cta.b64 _, [%r10];
    setp.ne.s32 %p30, %r3, 0;
    @%p30 bra L100;
    mov.b32 %r9, 128;
    tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%r10+16], %r9;
L100:
    BAR
    ld.shared.b32 %r40, [smem+16];
    add.s32 %r41, %r40, 64;
    and.b32 %r20, %r3, 3;
    shl.b32 %r21, %r20, 21;
    add.s32 %r22, %r41, %r21;
    tcgen05.ld.sync.aligned.32x32b.x2.b32 {%r30, %r31}, [%r22];
    tcgen05.wait::ld.sync.aligned;"""

    def translate(self, bar="bar.sync 2, 160;", body=None):
        body = (body or self.BODY).replace("BAR", bar)
        return p1(body, alloc="", threads=160)

    def test_read_in_another_role_after_the_first_sync(self):
        f = self.translate()
        self.assertEqual([r["name"] for r in f.roles], ["warps0_0", "warps1_4"])
        self.assertEqual((f.refusals, f.tmem), ([], {"cols": 128, "base": "relative"}))
        self.assertEqual(kir_errors(f), [])
        # also with the barrier's id and count in registers, and no count (every thread)
        regs = "mov.b32 %r50, 2;\n    mov.b32 %r51, 160;\n    bar.sync %r50, %r51;"
        for bar in (regs, "bar.sync 0;", "barrier.sync.aligned 2, 160;"):
            with self.subTest(bar=bar):
                self.assertEqual(self.translate(bar).refusals, [])

    def test_refusals(self):
        why = "R1: tcgen05.alloc's address read back after a named barrier: "
        data = "R1: tcgen05.ld: data value from ld.shared.b32"
        early = self.BODY.replace("    @%p12 mbarrier.arrive", "    bar.sync 2, 160;\n"
                                  "    @%p12 mbarrier.arrive")  # fmt: skip
        cases = {
            # a phase of 128 threads may complete without warp 0
            ("bar.sync 2, 128;", None): why + "160 threads run named barrier 2, of count 128",
            # an earlier phase of the barrier: not the first sync after the allocation
            ("bar.sync 2, 160;", early): why + "the reader's and the allocating warp's syncs "
                                         "are not their roles' first named barriers 2",
            # an arrive: no phase this read can rest on
            ("bar.arrive 2, 160;", None): data,
            # a shared write between the barrier and the read
            ("bar.sync 2, 160;\n    st.shared.u32 [smem+32], %r1;", None): data,
            # a barrier the reader may skip (a uniform runtime guard)
            ("setp.ne.s32 %p13, %r2, 0;\n    @%p13 bar.sync 2, 160;", None): data,
        }  # fmt: skip
        for (bar, body), want in cases.items():
            with self.subTest(bar=bar, early=body is not None):
                self.assertIn(want, refusal(self.translate(bar, body)))
        # warp 0 allocates, syncs and reads in a block of its own; the other warps sync
        # under a runtime guard they may skip, then read: not published
        split = """
    @%p12 mbarrier.arrive.shared::cta.b64 _, [%r10];
    setp.ne.s32 %p30, %r3, 0;
    @%p30 bra READERS;
    mov.b32 %r9, 128;
    tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%r10+16], %r9;
    bar.sync 2, 160;
    ld.shared.b32 %r40, [smem+16];
    bra.uni USE;
READERS:
    GUARDbar.sync 2, 160;
    ld.shared.b32 %r40, [smem+16];
USE:
    add.s32 %r41, %r40, 64;
    and.b32 %r20, %r3, 3;
    shl.b32 %r21, %r20, 21;
    add.s32 %r22, %r41, %r21;
    tcgen05.ld.sync.aligned.32x32b.x2.b32 {%r30, %r31}, [%r22];
    tcgen05.wait::ld.sync.aligned;"""
        self.assertEqual(self.translate(body=split.replace("GUARD", "")).refusals, [])
        guarded = split.replace("GUARD", "setp.ne.s32 %p13, %r2, 0;\n    @%p13 ")
        self.assertIn(data, refusal(self.translate(body=guarded)))
        # a later arrive of barrier 2 (quack's MMA warp, after its first sync): published
        later = self.BODY + "\n    bar.arrive 2, 160;"
        self.assertEqual(self.translate(body=later).refusals, [])
        # the MMA warp arrives instead of syncing: barrier 2 is no sync of every thread
        mma = self.BODY.replace("    BAR\n", "    setp.eq.s32 %p31, %r3, 4;\n"
                                "    @%p31 bar.arrive 2, 160;\n    @!%p31 bar.sync 2, 160;\n")  # fmt: skip
        self.assertIn("R1", refusal(self.translate(body=mma)))


class PublishedByClusterBarrier(unittest.TestCase):
    # CuTe's 2-CTA TmemAllocator (jagged flash attention's k_kvn): warp 0 allocates in a
    # block of its own, then every thread runs tcgen05.fence::before_thread_sync,
    # barrier.cluster.arrive.release / wait.acquire, tcgen05.fence::after_thread_sync and
    # reads the slot back
    BODY = """
    @%p12 mbarrier.arrive.shared::cta.b64 _, [%r10];
    setp.ne.s32 %p30, %r3, 0;
    @%p30 bra L100;
    mov.b32 %r9, 128;
    tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%r10+16], %r9;
L100:
    tcgen05.fence::before_thread_sync;
    ARRIVE
    WAIT
    tcgen05.fence::after_thread_sync;
    ld.shared.b32 %r40, [smem+16];
    add.s32 %r41, %r40, 64;
    and.b32 %r20, %r3, 3;
    shl.b32 %r21, %r20, 21;
    add.s32 %r22, %r41, %r21;
    tcgen05.ld.sync.aligned.32x32b.x2.b32 {%r30, %r31}, [%r22];
    tcgen05.wait::ld.sync.aligned;"""
    ARRIVE = "barrier.cluster.arrive.release.aligned;"
    WAIT = "barrier.cluster.wait.acquire.aligned;"

    def translate(self, arrive=ARRIVE, wait=WAIT, body=None):
        body = (body or self.BODY).replace("ARRIVE", arrive).replace("WAIT", wait)
        return p1(body, alloc="", threads=160, cluster=(2, 1, 1))

    def test_read_after_the_first_cluster_barrier(self):
        f = self.translate()
        self.assertEqual((f.refusals, f.tmem), ([], {"cols": 128, "base": "relative"}))
        self.assertEqual(kir_errors(f), [])
        # the default semantics (release, acquire) spelled out or not
        f = self.translate(
            "barrier.cluster.arrive.aligned;", "barrier.cluster.wait.aligned;"
        )
        self.assertEqual(f.refusals, [])

    def test_refusals(self):
        why = "R1: tcgen05.alloc's address read back after a cluster barrier: "
        data = "R1: tcgen05.ld: data value from ld.shared.b32"
        cases = {
            # a relaxed arrive does not order the allocation's write of the slot
            ("barrier.cluster.arrive.relaxed.aligned;", self.WAIT, None): data,
            # an earlier phase: every thread arrives and waits before the allocation
            (self.ARRIVE, self.WAIT, self.BODY.replace(
                "    @%p12 mbarrier.arrive", "    barrier.cluster.arrive.release.aligned;\n"
                "    barrier.cluster.wait.acquire.aligned;\n    @%p12 mbarrier.arrive")):
                why + "the allocating warp's first barrier.cluster.arrive is not the one "
                "after its allocation, or does not release",
            # a shared write between the wait and the read
            (self.ARRIVE, self.WAIT + "\n    st.shared.u32 [smem+32], %r1;", None): data,
        }  # fmt: skip
        for (arrive, wait, body), want in cases.items():
            with self.subTest(arrive=arrive, wait=wait, early=body is not None):
                self.assertIn(want, refusal(self.translate(arrive, wait, body)))

    def test_rules_each_case_pins(self):
        why = "R1: tcgen05.alloc's address read back after a cluster barrier: "
        data = "R1: tcgen05.ld: data value from ld.shared.b32"
        first_op = (
            why
            + "a role's first cluster barrier operation is no arrive of every thread"
        )
        body = self.BODY
        cases = {
            # an arrive between the wait and the read: no wait right before the read
            "wait, arrive, read": (self.WAIT + "\n    " + self.ARRIVE, body, data),
            # a guarded wait
            "guarded wait": ("setp.gt.s32 %p25, %r2, 0;\n    @%p25 " + self.WAIT, body, data),
            # the read's wait is the role's second
            "second wait": (self.WAIT + "\n    " + self.ARRIVE + "\n    " + self.WAIT, body,
                            why + "the reader's barrier.cluster.wait is not its role's first"),
            # a slot the allocation does not write
            "other slot": (self.WAIT, body.replace("[smem+16];", "[smem+24];"), data),
        }  # fmt: skip
        # warp 4 reads nothing; its first cluster barrier operation is a wait, an arrive in
        # a loop, or a guarded arrive
        quiet = body.replace(
            "    tcgen05.fence::after_thread_sync;\n",
            "    tcgen05.fence::after_thread_sync;\n    setp.eq.s32 %p21, %r3, 4;\n"
            "    @%p21 bra L300;\n") + "\nL300:"  # fmt: skip
        warp4 = "    setp.eq.s32 %p22, %r3, 4;\n    @!%p22 bra L301;\nOPS\nL301:\n    @%p12 mbarrier.arrive"
        for what, ops in (
            ("wait first", "    " + self.WAIT + "\n    " + self.ARRIVE),
            ("arrive in a loop", "    mov.u32 %r50, 0;\nL302:\n    " + self.ARRIVE + "\n    " + self.WAIT
             + "\n    add.s32 %r50, %r50, 1;\n    setp.lt.s32 %p23, %r50, %r2;\n    @%p23 bra L302;"),
            ("guarded arrive", "    setp.gt.s32 %p24, %r2, 0;\n    @%p24 " + self.ARRIVE + "\n    " + self.WAIT),
        ):  # fmt: skip
            cases[what] = (self.WAIT, quiet.replace(
                "    @%p12 mbarrier.arrive", warp4.replace("OPS", ops), 1), first_op)  # fmt: skip
        for what, (wait, b, want) in cases.items():
            with self.subTest(what):
                self.assertIn(want, refusal(self.translate(wait=wait, body=b)))
        # warp 4 reading nothing, with no cluster barrier operation of its own before:
        # translated (a role of its own)
        f = self.translate(body=quiet)
        self.assertEqual(f.refusals, [])
        self.assertIn("warps4_4", [r["name"] for r in f.roles])


class NamedBarriers(unittest.TestCase):
    def test_ids_and_counts(self):
        f = p1(
            """
    bar.sync 1, 64;
    barrier.sync.aligned 2;
    mov.b32 %r20, 3;
    bar.arrive %r20, 96;
    barrier.red.popc.aligned.u32 %r21, 4, %p12;
    bar.red.and.pred %p13, 5, 32, %p12;""",
            threads=64,
        )
        self.assertEqual(f.refusals, [])
        got = [
            (e["id"]["v"], e["count"]["v"], e["sync"]) for e in events(f, "named_bar")
        ]
        self.assertEqual(
            got,
            [
                (1, 64, True),
                (2, 64, True),
                (3, 96, False),
                (4, 64, True),
                (5, 32, True),
            ],
        )
        self.assertEqual(kir_errors(f), [])

    def test_per_warp_id_splits(self):
        f = p1("    bar.sync %r3, 32;", threads=64)
        self.assertEqual(f.refusals, [])
        self.assertEqual(
            [(r["name"], r["warps"]) for r in f.roles],
            [("warps0_0", 1), ("warps1_1", 1)],
        )
        self.assertEqual([e["id"]["v"] for e in events(f, "named_bar")], [0, 1])

    def test_refusals(self):
        for body, want in (
            ("    bar.sync 1, 48;", "R7: named barrier thread count 48"),
            ("    bar.sync %r2, 64;", "R7: named barrier id is not a constant"),
            (
                "    @%p11 bar.sync 1, 32;",
                "R7: bar.sync reached by only part of the role",
            ),
        ):
            with self.subTest(body=body):
                self.assertIn(want, refusal(p1(body, threads=64)))


class LoopExits(unittest.TestCase):
    # LLVM rematerializes `mov r, %tid.x` in a loop and reads r after it only: its value
    # there is the loop-invariant tid (interp.run_loop, P1 pass), so the TMEM address
    # built from it is warp-uniform; one derived from a `for` variable stays a slot.
    def test_invariant_value_after_loop(self):
        f = p1(
            """
    mov.b32 %r20, 0;
L:
    mov.u32 %r25, %tid.x;
    add.s32 %r20, %r20, 1;
    setp.lt.s32 %p13, %r20, %r2;
    @%p13 bra L;
    shr.u32 %r26, %r25, 5;
    shl.b32 %r27, %r26, 21;
    tcgen05.ld.sync.aligned.32x32b.x1.b32 {%r30}, [%r27];""",
            threads=64,
        )
        self.assertEqual(f.refusals, [])
        self.assertEqual(kir_errors(f), [])
        p0 = run(PRE + ALLOC + "    ret;\n", family="cute", threads=64)
        self.assertEqual(p0.refusals, [])

    def test_for_variable_not_used_after_loop(self):
        f = p1("""
    mov.b32 %r20, 0;
L:
    shl.b32 %r27, %r20, 21;
    add.s32 %r20, %r20, 1;
    setp.lt.s32 %p13, %r20, 4;
    @%p13 bra L;
    tcgen05.ld.sync.aligned.32x32b.x1.b32 {%r30}, [%r27];""")
        self.assertEqual(f.refusals, [])
        loop = next(s for s in statements(f.roles[0]["body"]) if s["op"] == "for")
        ev = events(f, "tmem")[0]
        self.assertNotIn(loop["var"], str(ev))  # the slot the loop left, not `i << 21`
        self.assertEqual(kir_errors(f), [])


class SplitByIssuers(unittest.TestCase):
    ARRIVE = "    @%p12 mbarrier.arrive.shared::cta.b64 _, [%r10];\n    tcgen05.wait::ld.sync.aligned;"

    def test_thread0_arrive_splits(self):
        f = p1(self.ARRIVE, threads=128)
        self.assertEqual(f.refusals, [])
        self.assertEqual(
            [(r["name"], r["warps"]) for r in f.roles],
            [("warps0_0", 1), ("warps1_3", 3)],
        )
        self.assertEqual([len(events(f, "arrive", r["name"])) for r in f.roles], [1, 0])
        self.assertEqual(kir_errors(f), [])
        p0 = run(PRE + ALLOC + self.ARRIVE + "\n    ret;\n", family="cute", threads=128)
        self.assertEqual(
            [r["name"] for r in p0.roles], ["warps0_3"]
        )  # P0 keeps its role

    def test_runtime_condition(self):
        f = p1(
            """
    ld.global.u32 %r20, [%rd1];
    setp.lt.u32 %p13, %r1, %r20;
    @%p13 mbarrier.arrive.shared::cta.b64 _, [%r10];""",
            threads=64,
        )
        self.assertIn("R7: mbarrier arrive under a lane condition", refusal(f))


if __name__ == "__main__":
    unittest.main()
