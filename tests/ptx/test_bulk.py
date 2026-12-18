# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Tests of the PTX frontend's P1-2 pass (frontend/ptx/bulk.py: "async store sources reuse
ordered" events on PTX) through translate() with policy p1 ["P1-2"] on hand-written PTX.

    python3 -I tests/ptx/test_bulk.py      (or the buck target :test_bulk)

Events: a bulk store by the elected lane of warp 0 (no `lane`), its commit and wait
groups (n, .read), named barriers, st.shared per thread (`warp`, `lane`), a write pruned
when it cannot meet a store source, a TMA store through an in-kernel descriptor with its
`tmap` and the cp_fenceproxy's `tmap_write`; the top-level `p1`, none without a bulk store;
the role split by a thread-0 arrive (parts named <partition>_w<a>_<b>); a load's landing
naming its mbarrier (`bar`, `idx`), its tma_load next; a shared::cluster bulk copy or
reduce or a red.shared::cluster into the peer CTA (an `async` smem_write with `cta`; the
red no P0 event); the `let`s nothing
reads dropped (a split part's per-lane loads would make their tensors metadata); a store
several lanes of a warp execute, one event per lane; a store source with no static bounds
listing in `misses` (KIR change 19) the runs of the objects written outside the events and of
the writes under a data predicate (of every role), which the bytes it reads meet or miss per
input (fixtures evaluate(); a negative offset, the runs' boundaries), with no KIR assume, while
plain writes that may meet it stay events (unbounded objects or writes still refused, also
against sources with static bounds only); a swizzled address (CuTe's
x ^ ((x >> 3) & 0x70)) taken apart where its symbol's alignment covers the bits the swizzle
reads and sets (each alone short of it refused, bits through a wider value data), in P1-2
passes only; the bounds of LLVM's x srem 2 shifted left (also with a mask a demanded-bits
narrowing cleared the high bits of), of x srem 2^j only with its own bias, and of x ^ y
(none where its mask holds the sign bit: ~x, and the srem of it), a write kept or pruned
by them; threads_per_issue as the gcd of the issuing threads (CuTe policy; the P0 KIR's
gcd of the arrivals). Refusals: a group the issuer does not
execute (also a lane of such a store), a write under a data
predicate that may overlap a source, an mbarrier object or tcgen05.alloc's slot inside a
source, an mbarrier wait by part of a warp, a wait or write under a negated elect.sync or
under elect.sync and a lane condition, a global store into a buffer holding the tensormaps
of bulk stores. LaneConditions: a write past LLVM's `@p bra` for `if (tid == 0 && n > 0)`
(p = or.pred(tid != 0, n <= 0)) by thread 0 under a KIR `if` on n > 0; under a disjunction
or a negated conjunction with n refused (a runtime lane condition), and with elect.sync in
the `or` refused as before (another condition on the elected lane). CLC responses in a ring indexed by a strength-reduced pointer beside the loop
counter: bounded by the basic induction variables (disjoint from a source: no refusal;
inside one, or the counter's add skippable so it is no induction variable: refused). Pruning keeps a loop whose lets carry values out of it, drops the loops
left empty and bounds a truncated offset as truncated; a landing whose load binds the
slot index after it moves past those lets and names the slot (none if another event
comes between). The P0 pass unchanged.
"""

import operator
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

from ...frontend.ptx import bulk, expr as E, translate as T  # noqa: E402
from .fixtures.kernels import (  # noqa: E402
    evaluate,
    events,
    kir_errors,
    run,
    statements,
)

P12 = {"p1": ["P1-2"]}
# thread id, the shared array, warp, warp 0, the pointer x, 16 bytes per thread at smem
# + 16 tid, an elected lane of warp 0 (%p3)
PRE = """
    mov.u32 %r1, %tid.x;
    mov.u32 %r10, smem;
    ld.param.u64 %rd1, [k_param_0];
    shr.u32 %r3, %r1, 5;
    setp.eq.s32 %p11, %r3, 0;
    shl.b32 %r5, %r1, 4;
    add.s32 %r6, %r10, %r5;
    elect.sync %r7|%p2, -1;
    and.pred %p3, %p11, %p2;
"""
# the staging-buffer step: wait for the previous store's reads, sync, write, sync, store
STEP = """
    cp.async.bulk.wait_group.read 0;
    bar.sync 1, 128;
    st.shared.v4.b32 [%r6], {%r1, %r1, %r1, %r1};
    fence.proxy.async.shared::cta;
    bar.sync 1, 128;
    @%p3 cp.async.bulk.global.shared::cta.bulk_group [%rd1], [%r10], 2048;
    cp.async.bulk.commit_group;
"""


def p12(body: str, threads: int = 128, **kw: object) -> "T.Facts":
    return run(PRE + body + "\n    ret;\n", threads=threads, **P12, **kw)


def refusal(f: "T.Facts") -> str:
    return f.refusals[0]["msg"] if f.refusals else ""


def stored(f: "T.Facts", n: int, role: int = 0) -> tuple:
    """The trace entry of the only bulk store of role `role` on input n (fixtures
    evaluate(): ("bulk_store", lo, hi, the runs of its `misses` that [lo, hi) meets))."""
    (t,) = [t for t in evaluate(f, {"x": 1, "n": n}, role=role) if t[0] == "bulk_store"]
    return t


class Events(unittest.TestCase):
    def test_staging_step(self) -> None:
        f = p12(STEP)
        self.assertEqual((f.refusals, f.p1), ([], ["P1-2"]))
        names = [e["ev"] for e in events(f) if e["ev"] != "gstore"]
        # PRE's elect.sync: a warp_sync (WarpSync)
        self.assertEqual(names, ["warp_sync", "bulk_wait", "named_bar", "smem_write", "named_bar",
                                 "bulk_store", "bulk_commit"])  # fmt: skip
        (w,) = events(f, "bulk_wait")
        self.assertEqual((w["n"], w["read"]), (0, True))
        (s,) = events(f, "bulk_store")
        self.assertEqual((s["kind"], s["sym"], s["bytes"], s["src"]["v"], s["warp"]["v"]),
                         ("bulk", "smem", 2048, 0, 0))  # fmt: skip
        self.assertNotIn("lane", s)  # the elected lane
        (x,) = events(f, "smem_write")  # in a loop over the 128 threads
        self.assertEqual((x["sym"], x["bytes"], "lane" in x, x.get("sync", False)),
                         ("smem", 16, True, False))  # fmt: skip
        self.assertEqual(kir_errors(f), [])

    def test_p0_unchanged(self) -> None:
        p0 = run(PRE + STEP + "\n    ret;\n", threads=128)
        self.assertEqual((p0.refusals, p0.p1), ([], []))
        self.assertEqual([e["ev"] for e in events(p0)], ["gstore"])

    def test_pruned_write_and_no_store(self) -> None:
        far = STEP.replace("st.shared.v4.b32 [%r6]", "st.shared.v4.b32 [%r6+4096]")
        f = p12(far)
        self.assertEqual((f.refusals, events(f, "smem_write")), ([], []))
        f = p12("    st.shared.v4.b32 [%r6], {%r1, %r1, %r1, %r1};")
        self.assertEqual(
            (f.refusals, f.p1), ([], [])
        )  # no bulk store: nothing to check

    def test_split_by_thread0_arrive(self) -> None:
        body = ("    setp.eq.s32 %p12, %r1, 0;\n"
                "    @%p12 mbarrier.init.shared::cta.b64 [%r10+4096], 1;\n"
                "    @%p12 mbarrier.arrive.shared::cta.b64 _, [%r10+4096];\n" + STEP)  # fmt: skip
        f = p12(body)
        self.assertEqual(f.refusals, [])
        self.assertEqual([(r["name"], r["warps"]) for r in f.roles],
                         [("default_w0_0", 1), ("default_w1_3", 3)])  # fmt: skip
        self.assertEqual(kir_errors(f), [])
        p0 = run(PRE + body + "\n    ret;\n", threads=128)
        self.assertEqual(
            [r["name"] for r in p0.roles], ["default"]
        )  # P0 keeps its role

    def test_loop_of_lets_kept(self) -> None:
        # the loop's write (smem+8192) is pruned, but its lets carry %r25 (8 n after the
        # loop) out of it to the later write's offset (smem [0, 2048) for every n, the
        # store's source): the loop stays, or the offset would read n
        body = """
    ld.param.u32 %r30, [k_param_1];
    mov.u32 %r20, 0;
    mov.u32 %r25, %r30;
LOOP:
    st.shared.u32 [%r10+8192], %r20;
    mul.lo.s32 %r25, %r25, 2;
    add.s32 %r20, %r20, 1;
    setp.lt.s32 %p20, %r20, 3;
    @%p20 bra LOOP;
    @%p3 cp.async.bulk.global.shared::cta.bulk_group [%rd1], [%r10], 2048;
    cp.async.bulk.commit_group;
    rem.u32 %r21, %r25, 2;
    mul.lo.s32 %r22, %r21, 2048;
    add.s32 %r23, %r10, %r22;
    add.s32 %r24, %r23, %r5;
    st.shared.v4.b32 [%r24], {%r1, %r1, %r1, %r1};
"""
        f = p12(body)
        self.assertEqual(f.refusals, [])
        (r,) = f.roles
        loop = next(s for s in r["body"] if s["op"] == "for")
        self.assertEqual({s["op"] for s in loop["body"]}, {"let"})
        self.assertLess(
            r["body"].index(loop), [s.get("ev") for s in r["body"]].index("bulk_store")
        )
        self.assertEqual(kir_errors(f), [])

    def test_truncated_offset(self) -> None:
        # (n & 1) 2048 + 2^32 in 64 bits, truncated to 32: smem [0, 16) or [2048, 2064), the
        # first inside the store's source (not pruned as the untruncated [2^32, 2^32 + 2064))
        body = """
    ld.param.u32 %r30, [k_param_1];
    @%p3 cp.async.bulk.global.shared::cta.bulk_group [%rd1], [%r10], 2048;
    @%p3 cp.async.bulk.commit_group;
    and.b32 %r31, %r30, 1;
    mul.wide.u32 %rd3, %r31, 2048;
    add.u64 %rd5, %rd3, 4294967296;
    cvt.u32.u64 %r21, %rd5;
    add.u32 %r22, %r10, %r21;
    @%p3 st.shared.v4.b32 [%r22], {%r1, %r1, %r1, %r1};
    @%p3 cp.async.bulk.wait_group.read 0;
"""
        f = p12(body)
        self.assertEqual(f.refusals, [])
        self.assertEqual(len(events(f, "smem_write")), 1)
        self.assertEqual(kir_errors(f), [])


def value(e: dict, env: dict) -> int:
    """A KIR Expr's value (the nodes the offsets below use), unsigned at its width."""
    k, w = e["e"], e["w"]
    if k == "const":
        return e["v"] % (1 << w)
    if k == "var":
        return env[e["name"]]
    a, b = value(e["a"], env), value(e["b"], env)
    ops = {"add": operator.add, "mul": operator.mul, "and": operator.and_,
           "or": operator.or_, "xor": operator.xor, "shl": operator.lshift,
           "lshr": operator.rshift, "udiv": operator.floordiv, "urem": operator.mod}  # fmt: skip
    return ops[e["o"]](a, b) % (1 << w)


class Swizzle(unittest.TestCase):
    # each thread writes 16 bytes at sbuf + (16 tid) ^ ((16 tid >> 3) & 0x70), CuTe's
    # Swizzle<3, 4, 3> (bits 4-6 xor bits 7-9), then the store of sbuf [0, 2048)
    BODY = """
    mov.u32 %r60, sbuf;
    shl.b32 %r61, %r1, 4;
    add.s32 %r62, %r60, %r61;
    shr.u32 %r63, %r62, 3;
    and.b32 %r64, %r63, 112;
    xor.b32 %r65, %r62, %r64;
    st.shared.v4.b32 [%r65], {%r1, %r1, %r1, %r1};
    fence.proxy.async.shared::cta;
    bar.sync 1, 128;
    @%p3 cp.async.bulk.global.shared::cta.bulk_group [%rd1], [%r60], 2048;
    @%p3 cp.async.bulk.commit_group;
    @%p3 cp.async.bulk.wait_group.read 0;
"""
    SBUF = ".shared .align 1024 .b8 sbuf[8192];"
    G = "    shr.u32 %r63, %r62, 3;\n    and.b32 %r64, %r63, 112;\n"  # g(x)

    def offsets(self, f: "T.Facts") -> list:
        """The write's offset in sbuf of each thread (KIR values)."""
        (lp,) = [s for s in statements(f.roles[0]["body"]) if s["op"] == "for"]
        (x,) = events(f, "smem_write")
        got = []
        for t in range(128):
            env = {lp["var"]: t}
            env.update(
                {
                    s["var"]: value(s["expr"], env)
                    for s in lp["body"]
                    if s["op"] == "let"
                }
            )
            got.append(value(x["offsets"]["a"], env))
        return got

    def test_unswizzled_offsets(self) -> None:
        f = p12(self.BODY, family="cute", extra=self.SBUF)
        self.assertEqual((f.refusals, f.p1), ([], ["P1-2"]))
        self.assertEqual(
            self.offsets(f), [16 * t ^ (16 * t >> 3 & 0x70) for t in range(128)]
        )
        self.assertEqual(kir_errors(f), [])

    def test_alignment_short_of_the_swizzle(self) -> None:
        # a 16-byte aligned symbol: bits 7-9 of the address are not the offset's
        f = p12(self.BODY, family="cute", extra=self.SBUF.replace("1024", "16"))
        self.assertIn("P1-2: st.shared at an address that is no shared-memory symbol plus "
                      "an offset", refusal(f))  # fmt: skip

    def test_bits_of_the_swizzle(self) -> None:
        # g(x) may set (value) and read only bits of x below the symbol's alignment:
        # g = (x & 0x70) << 4 sets bit 10, (x >> 7) & 7 reads bits 7-9, and an xor's bits
        # are either operand's (((x >> 3) & 0x70) ^ 0x470 sets bit 10)
        cases = [
            ("    and.b32 %r63, %r62, 112;\n    shl.b32 %r64, %r63, 4;\n", (1024, 2048),
             lambda x: (x & 0x70) << 4),
            ("    shr.u32 %r63, %r62, 7;\n    and.b32 %r64, %r63, 7;\n", (16, 1024),
             lambda x: (x >> 7) & 7),
            (self.G + "    xor.b32 %r64, %r64, 1136;\n", (1024, 2048),
             lambda x: (x >> 3) & 0x70 ^ 0x470),
        ]  # fmt: skip
        for g, (short, enough), want in cases:
            with self.subTest(g=g):
                body = self.BODY.replace(self.G, g)
                f = p12(
                    body, family="cute", extra=self.SBUF.replace("1024", str(short))
                )
                self.assertIn("P1-2: st.shared at an address that is no shared-memory "
                              "symbol plus an offset", refusal(f))  # fmt: skip
                f = p12(
                    body, family="cute", extra=self.SBUF.replace("1024", str(enough))
                )
                self.assertEqual(f.refusals, [])
                self.assertEqual(
                    self.offsets(f), [16 * t ^ want(16 * t) for t in range(128)]
                )

    def test_bits_through_a_wider_value(self) -> None:
        # x >> 3 computed on the address zero-extended to 64 bits and truncated back: bits
        # of another width than the operation's (and.b32) are data, the address too
        g = ("    cvt.u64.u32 %rd7, %r62;\n    shr.u64 %rd8, %rd7, 3;\n"
             "    cvt.u32.u64 %r63, %rd8;\n    and.b32 %r64, %r63, 112;\n")  # fmt: skip
        f = p12(self.BODY.replace(self.G, g), family="cute", extra=self.SBUF)
        self.assertEqual(f.refusals[0]["kind"], "gap")
        self.assertIn("P1-2: st.shared at an address that is no shared-memory symbol plus "
                      "an offset", refusal(f))  # fmt: skip

    def test_p1_2_passes_only(self) -> None:
        # the swizzled address (thread 0's, an mbarrier's) is exact in a P1-2 pass only: in
        # the P0 pass and a P1-1 pass alone it is data, as before (both have something to
        # check: a TMEM allocation, a bulk store); in a P1-2 pass the init, issued by thread
        # 0 alone, is at thread 0's exact address (interp._inits_per_thread)
        body = self.BODY.replace(
            "    st.shared.v4.b32 [%r65], {%r1, %r1, %r1, %r1};\n",
            "    setp.eq.s32 %p12, %r1, 0;\n    @%p12 mbarrier.init.shared::cta.b64 [%r65], 1;\n",
        ).replace("[%r60], 2048", "[%r60+4096], 2048")
        alloc = "    @%p11 tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%r10+16], 512;\n"
        data = "data value from an address transformed by shr.u32"
        for specs, want in (
            ([], data),
            (["P1-1"], data),
            (["P1-2"], ""),
            (["P1-1", "P1-2"], ""),
        ):
            with self.subTest(specs=specs):
                f = run(PRE + alloc + body + "\n    ret;\n", family="cute", threads=128,
                        extra=self.SBUF, p1=specs)  # fmt: skip
                if want:
                    self.assertIn(want, refusal(f))
                else:
                    self.assertEqual(f.refusals, [])


class RingIndexBounds(unittest.TestCase):
    # a store from smem + 16384 + ((n + 1) srem 2) << 14, as LLVM writes it (the mask
    # narrowed to 20 bits: only the low 18 bits of the remainder reach the address), so
    # smem [0, 34816); the mbarrier object at smem + AT
    BODY = """
    @%p3 mbarrier.init.shared::cta.b64 [%r10+AT], 1;
    ld.param.u32 %r30, [k_param_1];
    add.s32 %r31, %r30, 1;
    shr.u32 %r32, %r31, 31;
    add.s32 %r33, %r31, %r32;
    and.b32 %r34, %r33, 1048574;
    sub.s32 %r35, %r31, %r34;
    shl.b32 %r36, %r35, 12;
    shl.b32 %r37, %r36, 2;
    add.s32 %r38, %r37, 16384;
    add.s32 %r39, %r10, %r38;
    @%p3 cp.async.bulk.global.shared::cta.bulk_group [%rd1], [%r39], 2048;
    @%p3 cp.async.bulk.commit_group;
    @%p3 cp.async.bulk.wait_group.read 0;
"""

    def test_bounded(self) -> None:
        f = p12(self.BODY.replace("AT", "40960"))
        self.assertEqual((f.refusals, f.p1), ([], ["P1-2"]))
        (s,) = events(f, "bulk_store")
        self.assertNotIn("misses", s)  # checked statically
        self.assertEqual(kir_errors(f), [])
        f = p12(self.BODY.replace("AT", "8"))
        self.assertIn("P1-2: an mbarrier object may overlap a bulk store's shared-memory "
                      "source", refusal(f))  # fmt: skip

    def test_not_a_remainder(self) -> None:
        # -4 is the mask of x srem 4, whose bias is not x >>u 31: no static bound, so the
        # source's distance from the mbarrier object is checked per input
        f = p12(self.BODY.replace("AT", "40960").replace("1048574", "1048572"))
        self.assertEqual(f.refusals, [])
        (s,) = events(f, "bulk_store")
        self.assertEqual(
            s["misses"], [{"lo": 40960, "hi": 40968, "what": "an mbarrier object"}]
        )


class InductionBoundsOfSources(unittest.TestCase):
    # in a loop of n trips (a `while`), a store from smem + 16384 + ((2 i + 1) srem 4) << 13,
    # i its counter, as LLVM writes the remainder with the sign bias taken from 2 i; the
    # mbarrier object at smem + 8. Without i's bounds the remainder is in [-3, 3] and the
    # source may reach the object; with i >= 0 (an induction variable) it is in [0, 3]
    BODY = """
    @%p3 mbarrier.init.shared::cta.b64 [%r10+8], 1;
    ld.param.u32 %r30, [k_param_1];
    mov.u32 %r40, 0;
LOOP:
    shl.b32 %r41, %r40, 1;
    or.b32 %r42, %r41, 1;
    shr.s32 %r43, %r41, 31;
    shr.u32 %r44, %r43, 30;
    add.s32 %r45, %r42, %r44;
    and.b32 %r46, %r45, -4;
    sub.s32 %r47, %r42, %r46;
    shl.b32 %r48, %r47, 13;
    add.s32 %r49, %r48, 16384;
    add.s32 %r50, %r10, %r49;
    @%p3 cp.async.bulk.global.shared::cta.bulk_group [%rd1], [%r50], 2048;
    @%p3 cp.async.bulk.commit_group;
    @%p3 cp.async.bulk.wait_group.read 0;
    add.s32 %r40, %r40, 1;
    setp.lt.s32 %p20, %r40, %r30;
    @%p20 bra LOOP;
"""

    def test_objects_checked_with_the_induction_bounds(self) -> None:
        f = p12(self.BODY)
        self.assertEqual((f.refusals, f.p1), ([], ["P1-2"]))
        self.assertEqual(kir_errors(f), [])
        # i taken from a parameter: no static bound, so the source is checked per input,
        # the object in its misses (its induction footprint only narrows static bounds)
        f = p12(self.BODY.replace("shl.b32 %r41, %r40, 1;", "shl.b32 %r41, %r30, 1;"))
        self.assertEqual((f.refusals, f.p1, kir_errors(f)), ([], ["P1-2"], []))
        (store,) = events(f, "bulk_store")
        self.assertIn(
            {"lo": 8, "hi": 16, "what": "an mbarrier object"}, store["misses"]
        )

    def test_induction_bounds_only_narrow(self) -> None:
        # a source without static bounds is checked per input (its misses) even where its
        # induction footprint is finite: that footprint (here smem [-2^29, 2^29), as the
        # counters' types allow) may cover an object no input's bytes reach
        class Tr:
            iv_steps = {"i": 1}

            def iv_bounds(self, e: object) -> None:
                return None

            def _footprint(self, a: object, nbytes: int, iv: object) -> tuple | None:
                return ("%s:smem", -(1 << 29), 1 << 29)

        self.assertIsNone(bulk._range_iv(Tr(), None, 2048, None))
        # with static bounds, met with them
        self.assertEqual(bulk._range_iv(Tr(), None, 2048, (16384, 1 << 30)),
                         (16384, 1 << 29))  # fmt: skip
        Tr._footprint = lambda self, a, nbytes, iv: None
        self.assertEqual(
            bulk._range_iv(Tr(), None, 2048, (16384, 18432)), (16384, 18432)
        )


class RuntimeLanes(unittest.TestCase):
    # the threads t < n (n a parameter) each stage a word at smem + AT + 4 t, then a bulk
    # store from smem [0, 2048): the write's lanes depend on a runtime value, so it is
    # checked as a write under a data predicate over the bytes of every thread
    BODY = """
    ld.param.u32 %r30, [k_param_1];
    setp.lt.s32 %p14, %r1, %r30;
    shl.b32 %r31, %r1, 2;
    add.s32 %r32, %r10, %r31;
    @%p14 st.shared.u32 [%r32+AT], %r1;
    bar.sync 1, 128;
    fence.proxy.async.shared::cta;
    @%p3 cp.async.bulk.global.shared::cta.bulk_group [%rd1], [%r10], 2048;
    @%p3 cp.async.bulk.commit_group;
    @%p3 cp.async.bulk.wait_group.read 0;
"""

    def test_write_under_runtime_lanes(self) -> None:
        f = p12(self.BODY.replace("AT", "4096"))
        self.assertEqual((f.refusals, f.p1), ([], ["P1-2"]))
        self.assertEqual(events(f, "smem_write"), [])
        self.assertEqual(kir_errors(f), [])
        f = p12(self.BODY.replace("AT", "1536"))  # thread 127's word: [2044, 2048)
        self.assertIn("P1-2: a shared-memory write under a predicate that depends on data "
                      "may overlap a bulk store source", refusal(f))  # fmt: skip

    # LLVM's skip `@(t > 27 || t >= n) bra`: the lanes t <= 27 bound the write's bytes to
    # smem [1600, 1712), clear of a store from smem [2048, 4096) that the threads up to 127
    # would reach
    SKIP = """
    ld.param.u32 %r30, [k_param_1];
    setp.gt.u32 %p15, %r1, 27;
    setp.ge.s32 %p16, %r1, %r30;
    or.pred %p17, %p15, %p16;
    shl.b32 %r31, %r1, 2;
    add.s32 %r32, %r10, %r31;
    @%p17 bra SKIP;
    st.shared.u32 [%r32+1600], %r1;
SKIP:
    bar.sync 1, 128;
    fence.proxy.async.shared::cta;
    add.s32 %r33, %r10, 2048;
    @%p3 cp.async.bulk.global.shared::cta.bulk_group [%rd1], [%r33], 2048;
    @%p3 cp.async.bulk.commit_group;
    @%p3 cp.async.bulk.wait_group.read 0;
"""

    def test_unbounded_write_of_a_symbol_without_stores(self) -> None:
        # bytes without static bounds in a symbol no store or landing reads: nothing to check
        st = bulk.State(p12=True, p13=True)
        self.assertFalse(bulk._maybe(st, "k.py:1", ("smem", None, "st.shared"), ([], []),
                                     ({}, {}), True))  # fmt: skip

    def test_static_lanes_of_the_mask_bound_the_bytes(self) -> None:
        f = p12(self.SKIP)
        self.assertEqual((f.refusals, f.p1), ([], ["P1-2"]))
        self.assertEqual(kir_errors(f), [])
        f = p12(self.SKIP.replace("%r1, 27;", "%r1, 127;"))
        self.assertIn("may overlap a bulk store source", refusal(f))


class UnboundedSource(unittest.TestCase):
    # a store from smem + 2048 n (n a parameter: no static bound) with an mbarrier object at
    # smem+64 and tcgen05.alloc's slot at smem+72 (one run of shared bytes, [64, 76)), and a
    # write of smem [4096, 4100) under a predicate that depends on data
    STORE = """
    ld.param.u32 %r30, [k_param_1];
    shl.b32 %r31, %r30, 11;
    add.s32 %r32, %r10, %r31;
    @%p3 cp.async.bulk.global.shared::cta.bulk_group [%rd1], [%r32], 2048;
    @%p3 cp.async.bulk.commit_group;
"""
    PRED = """
    ld.shared.u32 %r20, [%r10+8192];
    setp.eq.s32 %p14, %r20, 0;
"""
    OBJECTS = """
    setp.eq.s32 %p12, %r1, 0;
    @%p12 mbarrier.init.shared::cta.b64 [%r10+64], 1;
    mov.b32 %r9, 512;
    @%p11 tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%r10+72], %r9;
"""
    WAIT = "    @%p3 cp.async.bulk.wait_group.read 0;\n"
    BODY = OBJECTS + PRED + "    @%p14 st.shared.u32 [%r10+4096], %r1;\n" + STORE + WAIT

    def test_misses_per_input(self) -> None:
        f = p12(self.BODY)
        self.assertEqual((f.refusals, f.p1), ([], ["P1-2"]))
        (s,) = events(f, "bulk_store")
        self.assertEqual(s["misses"], [
            {"lo": 64, "hi": 76, "what": "an mbarrier object, tcgen05.alloc's address slot"},
            {"lo": 4096, "hi": 4100, "what": "st.shared under a data predicate"}])  # fmt: skip
        # no KIR assume: the role's trace goes on whatever the source meets (P1-1 too)
        self.assertNotIn("assume", [x["op"] for x in statements(f.roles[0]["body"])])
        # n = 0: [0, 2048) meets [64, 76); n = 1, 3: [2048, 4096) and [6144, 8192) miss both;
        # n = 2: [4096, 6144) meets the predicated write
        self.assertEqual(
            [stored(f, n)[3] for n in range(4)], [[(64, 76)], [], [(4096, 4100)], []]
        )
        # the predicated write: in the runs, no event
        self.assertEqual(events(f, "smem_write"), [])
        self.assertEqual(kir_errors(f), [])

    def test_inval_object(self) -> None:
        # an mbarrier.inval, which a P1 pass keeps (KIR change 33), writes its object's 8
        # bytes outside the events: in the store's misses beside the object its init names
        body = """
    setp.eq.s32 %p12, %r1, 0;
    @%p12 mbarrier.init.shared::cta.b64 [%r10+64], 1;
    @%p12 mbarrier.inval.shared::cta.b64 [%r10+64];
"""
        f = p12(body + self.STORE + self.WAIT)
        self.assertEqual(f.refusals, [])
        (s,) = events(f, "bulk_store")
        what = "an mbarrier object, an mbarrier object (mbarrier.inval)"
        self.assertEqual(s["misses"], [{"lo": 64, "hi": 72, "what": what}])
        self.assertEqual(kir_errors(f), [])

    def test_negative_offset(self) -> None:
        # the source 8 bytes lower and the predicated write at smem [0, 4): on n = 0 the
        # store reads [-8, 2040), its source read signed as Lean reads offsets, which meets
        # the write's run (read unsigned, the source would miss it: a false PASS)
        body = self.PRED + "    @%p14 st.shared.u32 [%r10], %r1;\n" + self.STORE.replace(
            "add.s32 %r32, %r10, %r31;", "add.s32 %r32, %r10, %r31;\n    sub.s32 %r32, %r32, 8;"
        )  # fmt: skip
        f = p12(body)
        self.assertEqual(f.refusals, [])
        (s,) = events(f, "bulk_store")
        self.assertEqual(
            s["misses"],
            [{"lo": 0, "hi": 4, "what": "st.shared under a data predicate"}],
        )
        self.assertEqual(
            [stored(f, n)[1:] for n in range(2)],
            [(-8, 2040, [(0, 4)]), (2040, 4088, [])],
        )
        self.assertEqual(kir_errors(f), [])

    def test_boundaries(self) -> None:
        # a 16-byte store from smem + n against the mbarrier object [64, 72): n = 48 ends at
        # the run's start and n = 72 starts at its end (both miss it), n = 49 and n = 71 meet
        # one byte of it
        body = """
    setp.eq.s32 %p12, %r1, 0;
    @%p12 mbarrier.init.shared::cta.b64 [%r10+64], 1;
    ld.param.u32 %r30, [k_param_1];
    add.s32 %r32, %r10, %r30;
    @%p3 cp.async.bulk.global.shared::cta.bulk_group [%rd1], [%r32], 16;
    @%p3 cp.async.bulk.commit_group;
    @%p3 cp.async.bulk.wait_group.read 0;
"""
        f = p12(body)
        self.assertEqual(f.refusals, [])
        (s,) = events(f, "bulk_store")
        self.assertEqual(
            s["misses"], [{"lo": 64, "hi": 72, "what": "an mbarrier object"}]
        )
        got = {n: stored(f, n)[3] for n in (48, 49, 71, 72)}
        self.assertEqual(got, {48: [], 49: [(64, 72)], 71: [(64, 72)], 72: []})

    def test_plain_write_stays_an_event(self) -> None:
        # every thread writes smem [16 tid, +16) after the store, before its wait: on n = 0
        # the writes meet the source (F1), so they stay events, whatever its static bounds
        write = "    st.shared.v4.b32 [%r6], {%r1, %r1, %r1, %r1};\n"
        f = p12(self.STORE + write + self.WAIT)
        self.assertEqual((f.refusals, f.p1), ([], ["P1-2"]))
        # (one event, in a loop over the threads)
        self.assertEqual(len(events(f, "smem_write")), 1)
        (s,) = events(f, "bulk_store")
        self.assertNotIn("misses", s)  # nothing written outside the events
        self.assertEqual(kir_errors(f), [])

    def test_unbounded_writes_still_refused(self) -> None:
        # a predicated write at smem + 4 n: no static bound either
        body = self.BODY.replace("    @%p14 st.shared.u32 [%r10+4096], %r1;\n", "")
        body += "    shl.b32 %r33, %r30, 2;\n    add.s32 %r34, %r10, %r33;\n" \
                "    @%p14 st.shared.u32 [%r34], %r1;\n"  # fmt: skip
        self.assertIn("predicate that depends on data may overlap", refusal(p12(body)))
        # a store with static bounds over the mbarrier object stays refused
        fixed = self.BODY.replace("shl.b32 %r31, %r30, 11;", "mov.b32 %r31, 0;")
        self.assertIn(
            "may overlap a bulk store's shared-memory source", refusal(p12(fixed))
        )

    def test_unbounded_bytes_against_bounded_sources_refused(self) -> None:
        # bytes without static bounds of their own meet every source, also when each source
        # has static bounds (smem [0, 2048)): tcgen05.alloc's slot at smem + 4 n, a
        # predicated write there
        at = "    ld.param.u32 %r30, [k_param_1];\n    shl.b32 %r33, %r30, 2;\n" \
             "    add.s32 %r34, %r10, %r33;\n"  # fmt: skip
        store = self.STORE.replace("shl.b32 %r31, %r30, 11;", "mov.b32 %r31, 0;")
        alloc = at + ("    mov.b32 %r9, 512;\n    @%p11 tcgen05.alloc.cta_group::1.sync.aligned"
                      ".shared::cta.b32 [%r34], %r9;\n")  # fmt: skip
        self.assertIn("tcgen05.alloc's address slot may overlap a bulk store's shared-memory "
                      "source", refusal(p12(alloc + store)))  # fmt: skip
        pred = at + self.PRED + "    @%p14 st.shared.u32 [%r34], %r1;\n"
        self.assertIn(
            "predicate that depends on data may overlap", refusal(p12(pred + store))
        )


class ClcResponseRing(unittest.TestCase):
    # Triton's CLC loop with two responses at smem + 128 + 16 (i % 2): LLVM's pointer p
    # stepped by 16 beside the counter i, less 32 (i / 2) (no static bounds of its own;
    # the basic induction variables give them, interp's Translator.iv_bounds), and a bulk
    # store from smem + {src}
    BODY = """
    setp.eq.s32 %p12, %r1, 0;
    @%p12 mbarrier.init.shared::cta.b64 [%r10+64], 1;
    mov.b32 %r30, 0;
    mov.b32 %r35, 0;
    add.s32 %r40, %r10, 128;
LOOP:
    shr.u32 %r41, %r30, 31;
    add.s32 %r42, %r30, %r41;
    shr.s32 %r43, %r42, 1;
    shl.b32 %r44, %r43, 5;
    sub.s32 %r45, %r40, %r44;
    @%p12 mbarrier.arrive.expect_tx.shared::cta.b64 _, [%r10+64], 16;
{
    .reg .u32 first;
    .reg .pred pf;
    .reg .pred pi;
    mov.u32 first, %cluster_ctaid.x;
    setp.u32.eq pf, first, 0x0;
    and.pred pi, %p12, pf;
    @pi clusterlaunchcontrol.try_cancel.async.shared::cta.mbarrier::complete_tx::bytes.multicast::cluster::all.b128 [%r45], [%r10+64];
}
{
    .reg .pred P1;
WAIT:
    mbarrier.try_wait.parity.shared::cta.b64 P1, [%r10+64], %r35;
    @!P1 bra.uni WAIT;
}
    xor.b32 %r35, %r35, 1;
    mov.u32 %r31, 0;
{
    .reg .b128 clc_result;
    .reg .pred p1;
    mov.s32 %r31, -1;
    ld.shared.b128 clc_result, [%r45];
    clusterlaunchcontrol.query_cancel.is_canceled.pred.b128 p1, clc_result;
    @p1 clusterlaunchcontrol.query_cancel.get_first_ctaid.v4.b32.b128 {%r31, %r32, %r33, _}, clc_result;
}
    setp.ne.s32 %p17, %r31, -1;
    add.s32 %r30, %r30, 1;
    add.s32 %r40, %r40, 16;
    @%p17 bra LOOP;
    @%p3 cp.async.bulk.global.shared::cta.bulk_group [%rd1], [%r10+{src}], 2048;
    @%p3 cp.async.bulk.commit_group;
    @%p3 cp.async.bulk.wait_group.read 0;
"""

    def test_responses_bounded(self) -> None:
        f = p12(self.BODY.replace("{src}", "4096"), family="ttgir")
        self.assertEqual((f.refusals, f.p1), ([], ["P1-2"]))
        self.assertEqual(kir_errors(f), [])
        # the responses [128, 160) inside the source [0, 2048)
        f = p12(self.BODY.replace("{src}", "0"), family="ttgir")
        self.assertIn("P1-2: a CLC response may overlap a bulk store's shared-memory source",
                      refusal(f))  # fmt: skip

    def test_refuted_counter(self) -> None:
        # the counter's add skipped when n == 0: a back edge adds 0, so it is no induction
        # variable and the pointer is no longer 16 times it (with n == 0 the responses walk
        # 128 + 16 t, into the source at 4096): no bounds, refused
        add = "    add.s32 %r30, %r30, 1;\n    add.s32 %r40, %r40, 16;\n"
        skip = ("    ld.param.u32 %r60, [k_param_1];\n    setp.eq.s32 %p19, %r60, 0;\n"
                "    @%p19 bra SKIPINC;\n    add.s32 %r30, %r30, 1;\nSKIPINC:\n"
                "    add.s32 %r40, %r40, 16;\n")  # fmt: skip
        body = self.BODY.replace("{src}", "4096")
        self.assertIn(add, body)
        f = p12(body.replace(add, skip), family="ttgir")
        self.assertIn("P1-2: a CLC response may overlap a bulk store's shared-memory source",
                      refusal(f))  # fmt: skip


class TwoRoles(unittest.TestCase):
    def test_predicated_write_of_another_role(self) -> None:
        # a CuTe DSL kernel's warp-specialized roles (warps0_0, warps1_3): warp 0's elected
        # lane stores from smem + 2048 n, warps 1-3 write smem [12288, 12292) under a data
        # predicate; the store's misses name that write too (every role is pruned before any
        # store gets its runs)
        body = UnboundedSource.PRED + """
    setp.ne.s32 %p15, %r3, 0;
    @%p15 bra OTHER;
""" + UnboundedSource.STORE + UnboundedSource.WAIT + """    bra.uni DONE;
OTHER:
    @%p14 st.shared.u32 [%r10+12288], %r1;
DONE:
"""  # fmt: skip
        f = p12(body, family="cute")
        self.assertEqual((f.refusals, f.p1), ([], ["P1-2"]))
        self.assertEqual([r["name"] for r in f.roles], ["warps0_0", "warps1_3"])
        (s,) = events(f, "bulk_store", role="warps0_0")
        self.assertEqual(
            s["misses"],
            [{"lo": 12288, "hi": 12292, "what": "st.shared under a data predicate"}],
        )
        self.assertEqual(stored(f, 6)[3], [(12288, 12292)])  # [12288, 14336) on n = 6
        self.assertEqual(kir_errors(f), [])

    def test_bias_forms(self) -> None:
        # x - ((x + bias) & -2^j) is x srem 2^j, in [-(2^j - 1), 2^j - 1], only with the
        # bias x >>u 31 (j = 1) or (x >>s 31) >>u (32 - j): any other bias (another
        # value's sign, other shifts) is no remainder, unbounded
        x, y = E.var("x", 32), E.var("y", 32)

        def srem(j: int, bias: tuple) -> tuple:
            m = E.const(-(1 << j), 32)
            return E.bin("sub", x, E.bin("and", E.bin("add", x, bias), m))

        def sh(op: str, a: tuple, s: int) -> tuple:
            return E.bin(op, a, E.const(s, 32))

        self.assertEqual(bulk._iv(srem(1, sh("lshr", x, 31))), (-1, 1))
        self.assertEqual(bulk._iv(srem(3, sh("lshr", sh("ashr", x, 31), 29))), (-7, 7))
        for bias in (sh("lshr", y, 31), sh("lshr", x, 30)):
            self.assertIsNone(bulk._iv(srem(1, bias)))
        for bias in (sh("lshr", sh("ashr", y, 31), 29), sh("lshr", sh("ashr", x, 31), 28),
                     sh("lshr", sh("ashr", x, 30), 29), sh("lshr", x, 31)):  # fmt: skip
            self.assertIsNone(bulk._iv(srem(3, bias)))


class XorBounds(unittest.TestCase):
    # x ^ y for x in [lo, hi], lo >= 0: in [lo & ~M, hi | M], M the bits up to y's highest
    # one; no bound where that leaves the signed width (M holds the sign bit: ~x is
    # negative)
    def test_bounds(self) -> None:
        x = E.bin("and", E.var("n", 32), E.const(31, 32))  # [0, 31]
        y = E.bin("add", E.bin("and", E.var("n", 32), E.const(1, 32)), E.const(1, 32))

        def xor(a: tuple, m: int) -> tuple:
            return E.bin("xor", a, E.const(m, 32))

        self.assertEqual(bulk._iv(xor(x, 0x40)), (0, 127))
        self.assertEqual(bulk._iv(xor(y, 2)), (0, 3))  # y in [1, 2]: 3 and 0
        for m in (-1, 0x80000000, 0x80000010):
            self.assertIsNone(bulk._iv(xor(x, m)))
        # (~x) srem 8 is in [-7, 0] (-2 for x = 1): not the remainder of a value >= 0
        self.assertEqual(bulk._iv(E.bin("srem", xor(x, -1), E.const(8, 32))), (-7, 7))

    # the elected lane writes smem + AT + 16 ((n & 31) OP) before the wait for the store's
    # reads of smem [896, 1024)
    BODY = """
    ld.param.u32 %r30, [k_param_1];
    and.b32 %r31, %r30, 31;
    OP
    shl.b32 %r34, %r33, 4;
    add.s32 %r35, %r10, %r34;
    @%p3 cp.async.bulk.global.shared::cta.bulk_group [%rd1], [%r10+896], 128;
    @%p3 cp.async.bulk.commit_group;
    @%p3 st.shared.u32 [%r35+AT], %r1;
    @%p3 cp.async.bulk.wait_group.read 0;
"""

    def test_pruning(self) -> None:
        # (~(n & 31)) srem 8 in [-7, 0]: the write is in [912, 1028), in the source (992
        # for n = 1), kept
        for inv in ("xor.b32 %r32, %r31, -1;", "not.b32 %r32, %r31;"):
            with self.subTest(inv=inv):
                op = f"{inv}\n    rem.s32 %r33, %r32, 8;"
                f = p12(self.BODY.replace("OP", op).replace("AT", "1024"))
                self.assertEqual((f.refusals, len(events(f, "smem_write"))), ([], 1))
                self.assertEqual(kir_errors(f), [])
        # (n & 31) ^ 1 in [0, 31]: the write is in [2048, 2548), pruned
        f = p12(self.BODY.replace("OP", "xor.b32 %r33, %r31, 1;").replace("AT", "2048"))
        self.assertEqual(
            (f.refusals, f.p1, events(f, "smem_write")), ([], ["P1-2"], [])
        )


class Stmatrix(unittest.TestCase):
    def test_rows(self) -> None:
        body = STEP.replace("    st.shared.v4.b32 [%r6], {%r1, %r1, %r1, %r1};",
                            "    stmatrix.sync.aligned.m8n8.x1.shared.b16 [%r6], {%r1};")  # fmt: skip
        f = p12(body)
        self.assertEqual(f.refusals, [])
        (x,) = events(f, "smem_write")  # lanes 0..7 of every warp give a 16-byte row
        self.assertEqual((x["bytes"], x.get("sync"), "lane" in x), (16, True, False))
        self.assertEqual(kir_errors(f), [])


class RemoteWrite(unittest.TestCase):
    # a 2-CTA cluster: thread 0 copies 512 bytes into the peer CTA's smem+0 (a DSMEM bulk
    # copy completing on the peer's mbarrier) and stores its own smem [0, 2048) to global
    BODY = """
    mov.u32 %r1, %tid.x;
    mov.u32 %r10, smem;
    ld.param.u64 %rd1, [k_param_0];
    setp.eq.s32 %p12, %r1, 0;
    @%p12 mbarrier.init.shared::cta.b64 [%r10+4096], 1;
    mov.u32 %r30, %cluster_ctarank;
    xor.b32 %r31, %r30, 1;
    mapa.shared::cluster.u32 %r32, %r10, %r31;
    add.s32 %r35, %r10, 4096;
    mapa.shared::cluster.u32 %r33, %r35, %r31;
    @%p12 cp.async.bulk.shared::cluster.shared::cta.mbarrier::complete_tx::bytes [%r32], [%r10+8192], 512, [%r33];
    @%p12 cp.async.bulk.global.shared::cta.bulk_group [%rd1], [%r10], 2048;
    @%p12 cp.async.bulk.commit_group;
    ret;
"""

    def test_into_the_peer(self) -> None:
        f = run(self.BODY, family="cute", threads=32, cluster=(2, 1, 1), **P12)
        self.assertEqual((f.refusals, f.p1), ([], ["P1-2"]))
        (x,) = events(f, "smem_write")
        self.assertEqual((x["bytes"], x.get("async"), "cta" in x), (512, True, True))
        self.assertEqual(kir_errors(f), [])

    def test_reduce_into_the_peer(self) -> None:
        # a bulk reduce into the peer (ISA cp.reduce.async.bulk .shared::cluster) writes
        # its destination bytes as the copy does
        body = self.BODY.replace(
            "cp.async.bulk.shared::cluster.shared::cta.mbarrier::complete_tx::bytes",
            "cp.reduce.async.bulk.shared::cluster.shared::cta.mbarrier::complete_tx::bytes"
            ".max.s32",
        )
        f = run(body, family="cute", threads=32, cluster=(2, 1, 1), **P12)
        self.assertEqual((f.refusals, f.p1), ([], ["P1-2"]))
        (c,) = events(f, "complete_tx")
        self.assertEqual(c["bytes"]["v"], 512)
        (x,) = events(f, "smem_write")
        self.assertEqual((x["bytes"], x.get("async"), "cta" in x), (512, True, True))
        self.assertEqual(kir_errors(f), [])

    def test_reduction_into_the_peer(self) -> None:
        # red.shared::cluster through a mapa address (no mbarrier): a write of the peer's
        # shared memory, 4 bytes per executing thread; no P0 event
        body = self.BODY.replace(
            "    @%p12 cp.async.bulk.shared::cluster.shared::cta.mbarrier::complete_tx::bytes "
            "[%r32], [%r10+8192], 512, [%r33];\n",
            "    @%p12 red.release.cluster.shared::cluster.add.u32 [%r32], 1;\n",
        )
        f = run(body, family="cute", threads=32, cluster=(2, 1, 1), **P12)
        self.assertEqual((f.refusals, f.p1), ([], ["P1-2"]))
        (x,) = events(f, "smem_write")
        self.assertEqual((x["bytes"], x.get("async"), "cta" in x), (4, True, True))
        self.assertEqual(kir_errors(f), [])
        p0 = run(body, family="cute", threads=32, cluster=(2, 1, 1))
        self.assertEqual((p0.refusals, events(p0, "smem_write")), ([], []))
        # the mbarrier init and the bulk store's footprint
        self.assertEqual([e["ev"] for e in events(p0)], ["bar_init", "gstore"])


class Refusals(unittest.TestCase):
    def test_group_not_executed_by_the_issuer(self) -> None:
        body = STEP.replace("    cp.async.bulk.wait_group.read 0;",
                            "    setp.eq.s32 %p13, %r3, 1;\n    @%p13 cp.async.bulk.wait_group.read 0;")  # fmt: skip
        self.assertIn("does not execute", refusal(p12(body)))
        # warp 0 alone executes it: the issuer does (Triton's descriptor copy)
        body = STEP.replace("    cp.async.bulk.wait_group.read 0;",
                            "    @%p11 cp.async.bulk.wait_group.read 0;")  # fmt: skip
        self.assertEqual(p12(body).refusals, [])

    def test_store_by_several_lanes(self) -> None:
        # a store every lane of warp 0 executes (a CuTe TMA store of a whole warp): one
        # bulk_store per executing lane, each a thread of its own whose commit and wait
        # groups every lane executes; a wait only lane 0 executes leaves the others' stores
        # unordered by it: refused
        body = STEP.replace("@%p3 cp.async.bulk.global", "@%p11 cp.async.bulk.global")
        f = p12(
            body, ptxas="13.0.88"
        )  # a PTX compiler whose issuing was measured (tma.py)
        self.assertEqual((f.refusals, f.p1), ([], ["P1-2"]))
        (s,) = events(f, "bulk_store")  # in a loop over the issuing threads
        self.assertIn("lane", s)
        self.assertEqual(kir_errors(f), [])
        one = body.replace("    cp.async.bulk.wait_group.read 0;",
                           "    setp.eq.s32 %p13, %r1, 0;\n    @%p13 cp.async.bulk.wait_group.read 0;")  # fmt: skip
        self.assertIn("does not execute", refusal(p12(one, ptxas="13.0.88")))

    def test_elected_lane_unknown(self) -> None:
        # which lane elect.sync elects is unspecified (H1): the lanes of warp 0 but the
        # elected one (%p4) wait or write, or the elected lane waits if it is below 16
        # (%p9: lane 0 would be credited, lane 16 not); the elected lane itself (%p3) is not
        # refused
        pre = """
    not.pred %p5, %p2;
    and.pred %p4, %p11, %p5;
    mov.u32 %r8, %laneid;
    setp.lt.u32 %p8, %r8, 16;
    and.pred %p9, %p3, %p8;
    @%p3 cp.async.bulk.global.shared::cta.bulk_group [%rd1], [%r10], 2048;
    @%p3 cp.async.bulk.commit_group;
"""
        tail = """
    bar.sync 1, 128;
    st.shared.v4.b32 [%r6], {%r1, %r1, %r1, %r1};
"""
        wait = "    @{p} cp.async.bulk.wait_group.read 0;"
        f = p12(pre + wait.format(p="%p4") + tail)
        self.assertIn("P1-2: cp.async.bulk.wait_group.read under the negation of elect.sync",
                      refusal(f))  # fmt: skip
        f = p12(pre + wait.format(p="%p3") + "\n    @%p4 st.shared.u32 [%r10+64], %r1;")
        self.assertIn("P1-2: st.shared under the negation of elect.sync", refusal(f))
        f = p12(pre + wait.format(p="%p9") + tail)
        self.assertIn(
            "also guarded by a condition that depends on the lane", refusal(f)
        )
        f = p12(pre + wait.format(p="%p3") + tail)
        self.assertEqual((f.refusals, f.p1), ([], ["P1-2"]))

    def test_data_predicated_write(self) -> None:
        pred = "    ld.shared.u32 %r20, [%r10+8192];\n    setp.eq.s32 %p14, %r20, 0;\n"  # data
        near = pred + STEP.replace("    st.shared.v4", "    @%p14 st.shared.v4")
        self.assertIn("predicate that depends on data", refusal(p12(near)))
        far = near.replace("st.shared.v4.b32 [%r6]", "st.shared.v4.b32 [%r6+4096]")
        self.assertEqual(p12(far).refusals, [])

    def test_unmodeled_writes_inside_a_source(self) -> None:
        bar = ("    setp.eq.s32 %p12, %r1, 0;\n"
               "    @%p12 mbarrier.init.shared::cta.b64 [%r10+64], 1;\n" + STEP)  # fmt: skip
        self.assertIn("mbarrier object", refusal(p12(bar)))
        alloc = ("    mov.b32 %r9, 512;\n"
                 "    @%p11 tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%r10+16], %r9;\n"
                 + STEP)  # fmt: skip
        self.assertIn("tcgen05.alloc's address slot", refusal(p12(alloc)))

    def test_wait_by_part_of_a_warp(self) -> None:
        body = """
    setp.eq.s32 %p12, %r1, 0;
    @%p12 mbarrier.init.shared::cta.b64 [%r10+4096], 1;
    @%p12 mbarrier.arrive.shared::cta.b64 _, [%r10+4096];
    @!%p12 bra DONE;
WAIT:
    mbarrier.try_wait.parity.shared::cta.b64 %p5, [%r10+4096], 0;
    @!%p5 bra WAIT;
DONE:
""" + STEP  # fmt: skip
        self.assertIn("part of a warp", refusal(p12(body)))


# One warp: lane 0 alone (%p12) inits and arrives on the barrier at smem+4096, waits for its
# phase 0, stores the buffer and waits for the store's reads; the other lanes skip to DONE.
LANE0 = """
    setp.eq.s32 %p12, %r1, 0;
    @%p12 mbarrier.init.shared::cta.b64 [%r10+4096], 1;
    @%p12 mbarrier.arrive.shared::cta.b64 _, [%r10+4096];
    @!%p12 bra DONE;
WAIT:
    mbarrier.try_wait.parity.shared::cta.b64 %p5, [%r10+4096], 0;
    @!%p5 bra WAIT;
    cp.async.bulk.global.shared::cta.bulk_group [%rd1], [%r10], 2048;
    cp.async.bulk.commit_group;
    cp.async.bulk.wait_group.read 0;
DONE:
"""
WRITE = "    st.shared.v4.b32 [%r6], {%r1, %r1, %r1, %r1};\n"
CLUSTER = "    barrier.cluster.arrive.release.aligned;\n    barrier.cluster.wait.acquire.aligned;\n"


class PartialWaits(unittest.TestCase):
    """tmem.py "Partial waits": a wait of lane 0 alone stays a role wait if the other lanes
    issue nothing before they synchronize with it, at a rendezvous that follows it on every
    path and pairs with lane 0's after the wait."""

    def test_synchronized_after_the_wait(self) -> None:
        for spec in ("P1-2", "P1-3"):
            for sync in (
                "    bar.warp.sync -1;\n",
                "    elect.sync %r8|%p6, -1;\n",
                CLUSTER,
            ):
                with self.subTest(spec=spec, sync=sync):
                    f = run(
                        PRE + LANE0 + sync + WRITE + "\n    ret;\n",
                        threads=32,
                        p1=[spec],
                    )
                    self.assertEqual(f.refusals, [])
                    # lane 0's wait, a role event (and the cluster barrier's)
                    waits = [
                        e for e in events(f, "wait") if e["bar"] != "cluster_barrier"
                    ]
                    self.assertEqual(len(waits), 1)
                    self.assertEqual(kir_errors(f), [])

    def test_other_lanes_before_the_rendezvous(self) -> None:
        for spec in ("P1-2", "P1-3"):
            with self.subTest(spec=spec):
                f = run(PRE + LANE0 + WRITE + "    bar.warp.sync -1;\n    ret;\n", threads=32,
                        p1=[spec])  # fmt: skip
                self.assertIn(
                    "an mbarrier wait executed by part of a warp (at ", refusal(f)
                )
                self.assertIn("is followed by st.shared on other threads", refusal(f))

    def test_partial_member_mask_is_no_rendezvous(self) -> None:
        # every lane runs a warp sync whose member mask leaves lanes out: no lane waits for
        # the others there (tmem.py _full_mask), so it is no rendezvous and the window stays
        # open at it
        for sync, mn in (("    bar.warp.sync 0xffff;\n", "bar.warp.sync"),
                         ("    elect.sync %r8|%p6, 0xffff;\n", "elect.sync")):  # fmt: skip
            with self.subTest(sync=sync):
                f = p12(LANE0 + sync + WRITE, threads=32)
                self.assertIn(f"is followed by {mn} on other threads", refusal(f))

    def test_rendezvous_that_does_not_follow_the_wait(self) -> None:
        cases = {
            # the cluster wait pairs with the arrive before lane 0's wait
            "arrive before": "    barrier.cluster.arrive.release.aligned;\n" + LANE0
            + "    barrier.cluster.wait.acquire.aligned;\n",
            # lane 0's own warp sync before DONE pairs with the other lanes' one after it
            "uneven": LANE0.replace("DONE:", "    bar.warp.sync 1;\nDONE:")
            + "    bar.warp.sync -1;\n",
            # a rendezvous under a uniform branch: not on every path
            "branch": LANE0 + "    ld.param.u32 %r20, [k_param_1];\n"
            "    setp.eq.s32 %p9, %r20, 0;\n    @%p9 bra SKIP;\n    bar.warp.sync -1;\nSKIP:\n",
        }  # fmt: skip
        at = {"arrive before": "barrier.cluster.wait", "uneven": "bar.warp.sync",
              "branch": "bar.warp.sync"}  # fmt: skip
        for name, body in cases.items():
            with self.subTest(name):
                f = p12(body + WRITE, threads=32)
                self.assertIn(f"is followed by {at[name]}", refusal(f))

    def test_cluster_arrive_off_the_top_level(self) -> None:
        # every lane arrives at the cluster barrier, but under a uniform branch: on some
        # paths it does not run, so the later cluster wait pairs with an arrive from
        # before lane 0's wait and is no rendezvous
        branch = ("    ld.param.u32 %r20, [k_param_1];\n    setp.eq.s32 %p9, %r20, 0;\n"
                  "    @%p9 bra SKIP;\n    barrier.cluster.arrive.release.aligned;\nSKIP:\n")  # fmt: skip
        f = p12(
            LANE0 + branch + "    barrier.cluster.wait.acquire.aligned;\n" + WRITE,
            threads=32,
        )
        self.assertIn("is followed by barrier.cluster.wait", refusal(f))

    def test_cluster_arrive_before_a_second_wait(self) -> None:
        # every lane arrives at the cluster barrier after lane 0's first wait, then lane 0
        # waits again: the cluster wait pairs with an arrive from before that second wait,
        # so it is no rendezvous for it (a second wait restarts the window, its arrive too)
        again = ("    @!%p12 bra DONE2;\nWAIT2:\n"
                 "    mbarrier.try_wait.parity.shared::cta.b64 %p5, [%r10+4096], 0;\n"
                 "    @!%p5 bra WAIT2;\nDONE2:\n")  # fmt: skip
        body = (LANE0 + "    barrier.cluster.arrive.release.aligned;\n" + again
                + "    barrier.cluster.wait.acquire.aligned;\n" + WRITE)  # fmt: skip
        self.assertIn(
            "is followed by barrier.cluster.wait", refusal(p12(body, threads=32))
        )
        # (without the second wait the same cluster barrier is a rendezvous)
        body = LANE0 + CLUSTER + WRITE
        self.assertEqual(p12(body, threads=32).refusals, [])

    def test_tensormap_write_in_the_window(self) -> None:
        # lane 1 replaces a field of a tensormap in shared memory (a staging buffer P1-2
        # checks; its copy is a `tmap_write`) inside lane 0's window: refused, as any
        # instruction of _MAY_ORDER (the warp zeroes the buffer before lane 0's wait)
        zero = ("    add.s32 %r40, %r10, 8192;\n    shl.b32 %r41, %r1, 2;\n"
                "    add.s32 %r42, %r40, %r41;\n    mov.b32 %r43, 0;\n"
                "    st.shared.b32 [%r42], %r43;\n    bar.warp.sync -1;\n")  # fmt: skip
        replace = ("    setp.eq.s32 %p20, %r1, 1;\n    @!%p20 bra SKIPR;\n"
                   "    cvt.u64.u32 %rd15, %r40;\n"
                   "    tensormap.replace.tile.global_address.shared::cta.b1024.b64 [%rd15], %rd1;\n"
                   "SKIPR:\n")  # fmt: skip
        # (lane 0's mbarrier init and arrive before the zeroing: an mbarrier arrive closes
        # the open staging buffers, tma.py close_staging)
        head = ("    setp.eq.s32 %p12, %r1, 0;\n"
                "    @%p12 mbarrier.init.shared::cta.b64 [%r10+4096], 1;\n"
                "    @%p12 mbarrier.arrive.shared::cta.b64 _, [%r10+4096];\n")  # fmt: skip
        assert LANE0.startswith("\n" + head)
        body = (
            head
            + zero
            + LANE0[len(head) + 1 :]
            + replace
            + "    bar.warp.sync -1;\n"
            + WRITE
        )
        self.assertIn(
            "is followed by tensormap.replace", refusal(p12(body, threads=32))
        )

    def test_cluster_wait_of_a_lane_subset(self) -> None:
        # lane 0 alone waits at the cluster barrier, before its partial wait (for the phase of
        # every lane's arrive before it) or inside the window: the other lanes' later cluster
        # wait could complete with a phase lane 0 waited for alone (the barrier pairs by count)
        # and be no rendezvous. Refused at lane 0's wait itself: a cluster barrier operation of
        # part of the role (cluster.py _cluster_barrier), so the window's rendezvous rule never
        # sees a subset's cluster wait (and needs no rendezvous kind for it)
        lane0 = ("    setp.eq.s32 %p13, %r1, 0;\n    @!%p13 bra SKIPC;\n"
                 "    barrier.cluster.wait.acquire;\nSKIPC:\n")  # fmt: skip
        arrive = "    barrier.cluster.arrive.release.aligned;\n"
        for name, body in (("before", arrive + lane0 + LANE0 + CLUSTER),
                           ("inside", LANE0 + arrive + lane0 + CLUSTER)):  # fmt: skip
            with self.subTest(name):
                f = p12(body + WRITE, threads=32)
                self.assertIn(
                    "barrier.cluster reached by only part of the role", refusal(f)
                )
        # (every lane's wait instead of lane 0's: a rendezvous before the window, accepted)
        f = p12(CLUSTER + LANE0 + CLUSTER + WRITE, threads=32)
        self.assertEqual(f.refusals, [])

    def test_wait_in_a_loop_with_other_lanes(self) -> None:
        body = """
    setp.eq.s32 %p12, %r1, 0;
    @%p12 mbarrier.init.shared::cta.b64 [%r10+4096], 1;
    @%p12 mbarrier.arrive.shared::cta.b64 _, [%r10+4096];
    mov.u32 %r20, 0;
LOOP:
    st.shared.v4.b32 [%r6+8192], {%r1, %r1, %r1, %r1};
    bar.warp.sync -1;
    @!%p12 bra NEXT;
WAIT:
    mbarrier.try_wait.parity.shared::cta.b64 %p5, [%r10+4096], 0;
    @!%p5 bra WAIT;
    cp.async.bulk.global.shared::cta.bulk_group [%rd1], [%r10+8192], 512;
    cp.async.bulk.commit_group;
    cp.async.bulk.wait_group.read 0;
NEXT:
    add.s32 %r20, %r20, 1;
    setp.lt.s32 %p8, %r20, 2;
    @%p8 bra LOOP;
"""  # fmt: skip
        f = p12(body, threads=32)
        self.assertIn(
            "in a loop whose body runs instructions on other threads", refusal(f)
        )

    def test_lanes_that_are_not_fixed(self) -> None:
        elected = LANE0.replace("@!%p12 bra DONE", "@!%p3 bra DONE")
        self.assertIn(
            "part of a warp under elect.sync", refusal(p12(elected, threads=32))
        )
        runtime = ("    ld.param.u32 %r20, [k_param_1];\n    setp.lt.u32 %p13, %r1, %r20;\n"
                   + LANE0.replace("@!%p12 bra DONE", "@!%p13 bra DONE"))  # fmt: skip
        self.assertIn("wait under a lane condition that depends on runtime values",
                      refusal(p12(runtime, threads=32)))  # fmt: skip
        other = LANE0 + """
    setp.eq.s32 %p14, %r1, 1;
    @!%p14 bra D2;
W2:
    mbarrier.try_wait.parity.shared::cta.b64 %p7, [%r10+4096], 0;
    @!%p7 bra W2;
D2:
"""  # fmt: skip
        self.assertIn("part of a warp", refusal(p12(other, threads=32)))


def _arrives(f: "T.Facts") -> list:
    """The arrives on the barrier array at smem+4096 (slot 1 at +4104), by slot."""
    got = [e for e in events(f, "arrive") if e["bar"] == "mbar_4096"]
    return sorted(got, key=lambda e: e["idx"]["v"])


class IdleEvery(unittest.TestCase):
    """tmem.py, an arrive's `every` on `busy`: lane 0's arrives are every thread's while the
    other lanes issued nothing since the role's last rendezvous (PRE's full-mask
    elect.sync), not once they did, and not inside a loop whose body they run in."""

    RELEASE = "    mbarrier.arrive.shared::cta.b64 _, [%r10+4104];\n"
    # LANE0 with a second barrier (slot 1) lane 0 releases inside its region
    FIRST = "    @%p12 mbarrier.init.shared::cta.b64 [%r10+4096], 1;\n"
    BODY = LANE0.replace(FIRST, FIRST + FIRST.replace("4096", "4104")).replace(
        "DONE:", RELEASE + "DONE:"
    )

    def test_idle_other_lanes(self) -> None:
        body = self.BODY + "    bar.warp.sync -1;\n"
        for spec in ("P1-2", "P1-3"):
            with self.subTest(spec=spec):
                f = run(PRE + body + WRITE + "\n    ret;\n", threads=32, p1=[spec])
                self.assertEqual(f.refusals, [])
                # lane 0's arrive before its region (slot 0) and the one inside it (slot 1),
                # each naming its one issuing thread (kir.md change 46)
                self.assertEqual([a.get("every") for a in _arrives(f)], [True, True])
                lane0 = {
                    "warp": {"e": "const", "w": 32, "v": 0},
                    "lane": {"e": "const", "w": 32, "v": 0},
                }
                self.assertEqual([a.get("who") for a in _arrives(f)], [lane0, lane0])
                self.assertEqual(kir_errors(f), [])

    def test_busy_other_lanes(self) -> None:
        body = WRITE + self.BODY + "    bar.warp.sync -1;\n"
        f = p12(body, threads=32)
        self.assertEqual(f.refusals, [])
        self.assertEqual([a.get("every") for a in _arrives(f)], [None, None])

    def test_after_a_cluster_barrier(self) -> None:
        # every lane's cluster barrier (and the tcgen05 fences around it, which P1-2 and
        # P1-3 do not model) after a write of every lane: lane 0's arrives are every
        # thread's again
        sync = ("    tcgen05.fence::before_thread_sync;\n" + CLUSTER
                + "    tcgen05.fence::after_thread_sync;\n")  # fmt: skip
        f = p12(WRITE + sync + self.BODY + "    bar.warp.sync -1;\n", threads=32)
        self.assertEqual(f.refusals, [])
        self.assertEqual([a.get("every") for a in _arrives(f)], [True, True])
        f = p12(WRITE + CLUSTER.split("\n")[0] + "\n" + self.BODY + "    bar.warp.sync -1;\n",
                threads=32)  # an arrive alone: no rendezvous  # fmt: skip
        self.assertEqual([a.get("every") for a in _arrives(f)], [None, None])

    def test_tensormap_write_of_another_lane(self) -> None:
        # lane 1 replaces a field of a tensormap in shared memory (a staging buffer P1-2
        # checks) after PRE's rendezvous, then lane 0 arrives: lane 1 is busy since that
        # rendezvous, so the arrives are no every thread's (tensormap.* instructions may be
        # P1-2 events or order one, _MAY_ORDER)
        # (the warp zeroes the staging buffer at smem+8192 first, then syncs)
        zero = ("    add.s32 %r40, %r10, 8192;\n    shl.b32 %r41, %r1, 2;\n"
                "    add.s32 %r42, %r40, %r41;\n    mov.b32 %r43, 0;\n"
                "    st.shared.b32 [%r42], %r43;\n    bar.warp.sync -1;\n")  # fmt: skip
        replace = ("    setp.eq.s32 %p20, %r1, 1;\n    @!%p20 bra SKIPR;\n"
                   "    cvt.u64.u32 %rd15, %r40;\n"
                   "    tensormap.replace.tile.global_address.shared::cta.b1024.b64 [%rd15], %rd1;\n"
                   "SKIPR:\n")  # fmt: skip
        f = p12(zero + replace + self.BODY + "    bar.warp.sync -1;\n", threads=32)
        self.assertEqual(f.refusals, [])
        self.assertEqual([a.get("every") for a in _arrives(f)], [None, None])

    def test_loop_body_of_other_lanes(self) -> None:
        body = """
    setp.eq.s32 %p12, %r1, 0;
    @%p12 mbarrier.init.shared::cta.b64 [%r10+4096], 32;
    mov.u32 %r20, 0;
LOOP:
    @%p12 mbarrier.arrive.shared::cta.b64 _, [%r10+4096];
    st.shared.v4.b32 [%r6+8192], {%r1, %r1, %r1, %r1};
    add.s32 %r20, %r20, 1;
    setp.lt.s32 %p8, %r20, 2;
    @%p8 bra LOOP;
    bar.warp.sync -1;
    @%p12 cp.async.bulk.global.shared::cta.bulk_group [%rd1], [%r10], 2048;
    @%p12 cp.async.bulk.commit_group;
"""  # fmt: skip
        f = p12(body, threads=32)
        self.assertEqual(f.refusals, [])
        (a,) = _arrives(f)
        self.assertNotIn(
            "every", a
        )  # revoked: the next iteration runs the write before it
        f = p12(body.replace("    st.shared.v4.b32 [%r6+8192], {%r1, %r1, %r1, %r1};\n", ""),
                threads=32)  # fmt: skip
        (a,) = _arrives(f)
        self.assertEqual(a.get("every"), True)

    def test_who_in_a_role_from_warp_1(self) -> None:
        # lane 0 of warp 1 alone stores, drains and arrives; warp 0 only syncs: the role
        # split by issuing warps runs from warp 1, and the arrive's `who` and the store's
        # issuer name one thread in one numbering (the CTA's warps)
        body = """
    setp.eq.s32 %p12, %r1, 32;
    @%p12 mbarrier.init.shared::cta.b64 [%r10+4096], 1;
    @!%p12 bra DONE;
    cp.async.bulk.global.shared::cta.bulk_group [%rd1], [%r10], 2048;
    cp.async.bulk.commit_group;
    cp.async.bulk.wait_group.read 0;
    mbarrier.arrive.shared::cta.b64 _, [%r10+4096];
DONE:
    bar.warp.sync -1;
"""  # fmt: skip
        f = p12(body, threads=64)
        self.assertEqual(f.refusals, [])
        (s,) = events(f, "bulk_store")
        (a,) = _arrives(f)
        self.assertEqual((s["warp"]["v"], s["lane"]["v"]), (1, 0))
        self.assertEqual((a["who"]["warp"]["v"], a["who"]["lane"]["v"]), (1, 0))

    def test_who_of_one_thread_only(self) -> None:
        # every lane's arrive and the elected lane's name no one issuing thread
        init = self.FIRST.replace("%p12", "%p11")
        both = ("    mbarrier.arrive.shared::cta.b64 _, [%r10+4096];\n"
                "    @%p3 mbarrier.arrive.shared::cta.b64 _, [%r10+4104];\n")  # fmt: skip
        f = p12(init + init.replace("4096", "4104") + STEP + both, threads=32)
        self.assertEqual(f.refusals, [])
        self.assertEqual([x.get("who") for x in _arrives(f)], [None, None])


# In-kernel descriptor (tests/ptx/test_tma.py's): warp 0 zeroes the staging buffer
# smem+4096, thread 0 replaces the fields, the warp copies it to this CTA's scratch slot,
# the elected lane stores the box from smem+8192 through it, twice (two work items), the
# second rebuild after the first store with or without a full wait and named barrier first.
_DECL = {
    "ptr": ".param .u64 .ptr .global .align 1 k_param_{i}",
    "b32": ".param .b32 k_param_{i}",
}
KP = [
    ("ptr", "dv", 0x20000),
    ("b32", "rows", 70),
    ("ptr", "__global_scratch", "scratch"),
]
STAGE = """
    mov.u32 %r1, %tid.x;
    mov.u32 %r2, smem;
    ld.param.u64 %rd10, [k_param_2];
    mov.u32 %r30, %ctaid.x;
    mul.wide.u32 %rd11, %r30, 256;
    add.s64 %rd12, %rd10, %rd11;
    ld.param.b32 %r5, [k_param_1];
    add.s32 %r40, %r2, 4096;
    shl.b32 %r41, %r1, 2;
    add.s32 %r42, %r40, %r41;
    mov.b32 %r43, 0;
    setp.eq.u32 %p1, %r1, 0;
    elect.sync %r3|%p2, -1;
"""
ITEM = """
    st.shared.b32 [%r42], %r43;
    @!%p1 bra SKIP{k};
    cvt.u64.u32 %rd15, %r40;
    ld.param.u64 %rd14, [k_param_0];
    tensormap.replace.tile.global_address.shared::cta.b1024.b64 [%rd15], %rd14;
    tensormap.replace.tile.rank.shared::cta.b1024.b32 [%rd15], 0x1;
    tensormap.replace.tile.box_dim.shared::cta.b1024.b32 [%rd15], 0x0, 32;
    tensormap.replace.tile.box_dim.shared::cta.b1024.b32 [%rd15], 0x1, 64;
    tensormap.replace.tile.global_dim.shared::cta.b1024.b32 [%rd15], 0x0, 128;
    tensormap.replace.tile.global_dim.shared::cta.b1024.b32 [%rd15], 0x1, %r5;
    tensormap.replace.tile.global_stride.shared::cta.b1024.b64 [%rd15], 0x0, 256;
    tensormap.replace.tile.element_stride.shared::cta.b1024.b32 [%rd15], 0x0, 1;
    tensormap.replace.tile.elemtype.shared::cta.b1024.b32 [%rd15], 0xa;
    tensormap.replace.tile.swizzle_mode.shared::cta.b1024.b32 [%rd15], 0x2;
SKIP{k}:
    cvt.u64.u32 %rd16, %r40;
    tensormap.cp_fenceproxy.global.shared::cta.tensormap::generic.release.gpu.sync.aligned [%rd12], [%rd16], 0x80;
    cvta.global.u64 %rd21, %rd12;
    mov.b32 %r50, 0;
    mov.b32 %r51, 0;
    add.s32 %r52, %r2, 8192;
    @%p2 cp.async.bulk.tensor.2d.global.shared::cta.bulk_group [%rd21, {{%r50, %r51}}], [%r52];
    cp.async.bulk.commit_group;
"""


def in_kernel(drain: str, kp: list = KP) -> "T.Facts":
    decl = ", ".join(_DECL[k].format(i=i) for i, (k, _n, _v) in enumerate(kp))
    body = STAGE + ITEM.format(k=0) + drain + ITEM.format(k=1)
    text = f"""
.version 9.3
.target sm_100a
.address_size 64
.extern .shared .align 1024 .b8 smem[];
.visible .entry k({decl})
.reqntid 32
{{
    .reg .pred %p<32>;
    .reg .b32 %r<100>;
    .reg .b64 %rd<64>;
    .loc 1 1 0
{body}
    ret;
}}
    .file 1 "/src/k.py"
"""
    ps = [{"i": i, "ptx": f"k_param_{i}", "name": n, "kind": "ptr" if k == "ptr" else "scalar",
           "size": 8 if k == "ptr" else 4, "value": None if v == "scratch" else v,
           **({"scratch": {"bytes": 1024, "align": 128}} if v == "scratch" else {})}
          for i, (k, n, v) in enumerate(kp)]  # fmt: skip
    recs = [
        {"block": [32, 1, 1], "cluster": [1, 1, 1], "grid": [1, 1, 1], "params": ps}
    ]
    tensors = {n: {"elem_bytes": 2 if n == "dv" else 1}
               for k, n, v in kp if k == "ptr" and v != "scratch"}  # fmt: skip
    pol = T.policy("ttgir", src_root="/src", params=T.param_table(recs, "ttgir", None, []),
                   tensors=tensors, **P12)  # fmt: skip
    return T.translate(text, "k", recs, pol)


class LaneConditions(unittest.TestCase):
    # `if (tid == 0 && n > 0) smem[16] = tid` as LLVM branches past it
    SKIP = """
    ld.param.b32 %r20, [k_param_1];
    setp.ne.s32 %p20, %r1, 0;
    setp.le.s32 %p21, %r20, 0;
    or.pred %p22, %p20, %p21;
    @%p22 bra SKIP;
    st.shared.u32 [%r10+64], %r1;
SKIP:
"""

    def test_thread_part_and_uniform_part(self) -> None:
        # not(tid != 0 | n <= 0): thread 0, under the uniform n > 0 (a KIR if)
        f = p12(self.SKIP + STEP)
        self.assertEqual((f.refusals, kir_errors(f)), ([], []))
        (i,) = [s for s in f.roles[0]["body"] if s["op"] == "if"]
        (w,) = [s for s in statements(i["then"]) if s["op"] == "event"]
        self.assertEqual((w["ev"], w["warp"]["v"], w["lane"]["v"], w["bytes"]),
                         ("smem_write", 0, 0, 4))  # fmt: skip

    def test_other_conditions_stay_whole(self) -> None:
        # tid != 0 | n <= 0 (the bra inverted) and not(tid != 0 & n <= 0) depend on n in
        # every lane: a data-predicated write, refused where it may overlap a bulk store
        # source; not(!elect | n <= 0) keeps the elect symbol in one part
        for skip in (self.SKIP.replace("@%p22 bra", "@!%p22 bra"),
                     self.SKIP.replace("or.pred", "and.pred")):  # fmt: skip
            self.assertIn("P1-2: a shared-memory write under a predicate that depends on "
                          "data may overlap a bulk store source", refusal(p12(skip + STEP)))  # fmt: skip
        elect = self.SKIP.replace("    or.pred %p22, %p20, %p21;",
                                  "    not.pred %p24, %p2;\n    or.pred %p22, %p24, %p21;")  # fmt: skip
        self.assertIn("also guarded by another condition on the elected lane",
                      refusal(p12(elect + STEP)))  # fmt: skip


class InKernelDescriptor(unittest.TestCase):
    def test_tmap_events(self) -> None:
        f = in_kernel("    cp.async.bulk.wait_group 0;\n    bar.sync 1, 32;\n")
        self.assertEqual((f.refusals, f.p1), ([], ["P1-2"]))
        tw = events(f, "tmap_write")
        self.assertEqual([(e["base"], e["warp"]["v"]) for e in tw],
                         [("__global_scratch", 0)] * 2)  # fmt: skip
        stores = events(f, "bulk_store")
        self.assertEqual([(s["kind"], s["bytes"], s["src"]["v"], s["tmap"]["base"]) for s in stores],
                         [("tensor", 32 * 64 * 2, 8192, "__global_scratch")] * 2)  # fmt: skip
        self.assertEqual([e["n"] for e in events(f, "bulk_wait")], [0])
        # the staging buffer's zeroing (smem+4096) cannot meet the source [8192, 12288)
        self.assertEqual(events(f, "smem_write"), [])

    def test_global_store_into_the_tensormap(self) -> None:
        # the descriptors in a buffer of the kernel's own (`maps`, not the scratch): thread 0
        # overwrites the tensormap item 0's store reads before its wait; P1-2's tensormap
        # writes are the cp_fenceproxy ones only
        kp = KP[:2] + [("ptr", "maps", 0x30000)]
        drain = "    cp.async.bulk.wait_group 0;\n    bar.sync 1, 32;\n"
        f = in_kernel(drain, kp)
        self.assertEqual((f.refusals, f.p1), ([], ["P1-2"]))
        self.assertEqual({s["tmap"]["base"] for s in events(f, "bulk_store")}, {"maps"})
        f = in_kernel("    @%p1 st.global.b32 [%rd12], %r1;\n" + drain, kp)
        self.assertIn("P1-2: a global write into maps", refusal(f))


class Landing(unittest.TestCase):
    # the elected lane of warp 0 loads 2048 bytes into smem [0, 2048) on the mbarrier at
    # smem+4096, the warp waits for it, then the lane stores smem [0, 2048)
    BODY = """
    @%p3 mbarrier.init.shared::cta.b64 [%r10+4096], 1;
    @%p3 mbarrier.arrive.expect_tx.shared::cta.b64 _, [%r10+4096], 2048;
    @%p3 cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%r10], [%rd1], 2048, [%r10+4096];
    mov.b32 %r20, 0;
{
    .reg .pred P1;
WAIT:
    mbarrier.try_wait.parity.shared::cta.b64 P1, [%r10+4096], %r20;
    @!P1 bra.uni WAIT;
}
    @%p3 cp.async.bulk.global.shared::cta.bulk_group [%rd1], [%r10], 2048;
    @%p3 cp.async.bulk.commit_group;
"""

    def test_names_its_load_mbarrier(self) -> None:
        f = p12(self.BODY, threads=32)
        self.assertEqual(f.refusals, [])
        (x,) = events(f, "smem_write")
        (t,) = events(f, "tma_load")
        self.assertEqual(
            (x.get("async"), x["bar"], x["idx"]), (True, t["bar"], t["idx"])
        )
        names = [
            e["ev"] for e in events(f) if e["ev"] in ("smem_write", "gload", "tma_load")
        ]
        self.assertEqual(
            names, ["smem_write", "gload", "tma_load"]
        )  # its load follows it

    def test_slot_index_bound_after(self) -> None:
        # the load's mbarrier slot index (i & 1) is bound only after the landing, where
        # the copy's address and mbarrier are translated: only the copy's gload and the
        # index's lets lie between, so the landing moves past them and names its load's
        # slot (it must not read that variable before its `let`)
        body = """
    @%p3 mbarrier.init.shared::cta.b64 [%r10+8192], 1;
    @%p3 mbarrier.init.shared::cta.b64 [%r10+8200], 1;
    ld.param.b32 %r40, [k_param_1];
    mov.b32 %r41, 0;
LOOP:
    and.b32 %r42, %r41, 1;
    shl.b32 %r43, %r42, 3;
    add.s32 %r44, %r10, %r43;
    cp.async.bulk.wait_group.read 0;
    @%p3 cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%r10], [%rd1], 2048, [%r44+8192];
    @%p3 mbarrier.arrive.expect_tx.shared::cta.b64 _, [%r44+8192], 2048;
    shr.u32 %r47, %r41, 1;
    and.b32 %r48, %r47, 1;
{
    .reg .pred P1;
WAIT:
    mbarrier.try_wait.parity.shared::cta.b64 P1, [%r44+8192], %r48;
    @!P1 bra.uni WAIT;
}
    @%p3 cp.async.bulk.global.shared::cta.bulk_group [%rd1], [%r10], 2048;
    @%p3 cp.async.bulk.commit_group;
    add.s32 %r41, %r41, 1;
    setp.lt.s32 %p20, %r41, %r40;
    @%p20 bra LOOP;
"""
        f = p12(body, threads=32)
        self.assertEqual(f.refusals, [])
        (x,) = events(f, "smem_write")
        (t,) = events(f, "tma_load")
        self.assertEqual(
            (x.get("async"), x["bar"], x["idx"]), (True, t["bar"], t["idx"])
        )
        # its index's variables are bound before it (kir_errors also reports the bulk
        # copy's descriptor, which the helper does not declare)
        self.assertEqual([e for e in kir_errors(f) if "unbound variable" in e], [])
        # (the fixture declares every tensor global, the bulk load's descriptor too)
        self.assertEqual(
            [e for e in kir_errors(f) if "is not a desc tensor" not in e], []
        )


class DeadLets(unittest.TestCase):
    def test_lets_nothing_reads_are_dropped(self):
        def var(n: str) -> dict:
            return {"e": "var", "w": 32, "name": n}

        def load(t: str) -> dict:
            return {
                "e": "load",
                "w": 32,
                "tensor": t,
                "index": [{"e": "const", "w": 32, "v": 0}],
            }

        stmts = [
            {"op": "let", "var": "a", "expr": load("T")},  # read by b only
            {"op": "let", "var": "b", "expr": {"e": "bin", "w": 32, "o": "add", "a": var("a"), "b": var("a")}},
            {"op": "let", "var": "c", "expr": load("U")},  # read by the event
            {"op": "let", "var": "d", "expr": {"e": "const", "w": 32, "v": 1}},  # by the if
            {"op": "if", "cond": {"e": "cmp", "w": 1, "o": "eq", "a": var("d"), "b": var("d")},
             "then": [{"op": "let", "var": "e", "expr": load("V")},
                      {"op": "let", "var": "c", "expr": var("c")}], "else": []},
            {"op": "event", "ev": "bulk_wait", "n": var("c")},
        ]  # fmt: skip
        bulk._drop_dead_lets(stmts)
        self.assertEqual([s.get("var") for s in stmts], ["c", "d", None, None])
        self.assertEqual([s["var"] for s in stmts[2]["then"]], ["c"])

    def test_loop_left_empty_dropped(self) -> None:
        # the loop's write (smem+8192+(4i & 15)) is pruned and its address `let` then
        # reads nothing else: the loop, left empty, goes too
        body = """
    mov.u32 %r20, 0;
LOOP:
    shl.b32 %r21, %r20, 2;
    and.b32 %r22, %r21, 15;
    add.s32 %r23, %r10, %r22;
    st.shared.u32 [%r23+8192], %r20;
    add.s32 %r20, %r20, 1;
    setp.lt.s32 %p20, %r20, 4;
    @%p20 bra LOOP;
    @%p3 cp.async.bulk.global.shared::cta.bulk_group [%rd1], [%r10], 2048;
    cp.async.bulk.commit_group;
"""
        f = p12(body)
        self.assertEqual(f.refusals, [])
        (r,) = f.roles
        # PRE's warp_sync, the store, its gstore footprint and the commit
        self.assertEqual([s["op"] for s in r["body"]], ["event"] * 4)
        self.assertEqual(kir_errors(f), [])


class ThreadsPerIssue(unittest.TestCase):
    """CuTe policy: a P1 KIR's threads_per_issue is the gcd of its arrives' issuing threads
    (mem.Memory.barriers), so it is 32 x warps only when every thread issues every arrive
    (StoreReuse.everyThread raises `all` on that); the P0 KIR keeps the gcd of the arrivals."""

    BODY = """
    setp.eq.s32 %p12, %r1, 0;
    @%p12 mbarrier.init.shared::cta.b64 [%r10+4096], 32;
    @%p3 cp.async.bulk.global.shared::cta.bulk_group [%rd1], [%r10], 2048;
    cp.async.bulk.commit_group;
    cp.async.bulk.wait_group.read 0;
    {arrive}
"""

    def tpi(self, arrive: str, **kw: object) -> tuple:
        f = p12(self.BODY.format(arrive=arrive), threads=32, family="cute", **kw)
        self.assertEqual((f.refusals, kir_errors(f)), ([], []))
        (a,) = events(f, "arrive")
        return f.roles[0]["threads_per_issue"], a.get("n", 1)

    def test_every_lane(self) -> None:
        self.assertEqual(
            self.tpi("mbarrier.arrive.shared::cta.b64 _, [%r10+4096];"), (32, 1)
        )

    def test_elected_lane_with_a_count(self) -> None:
        # 32 arrivals from one thread: not every thread's arrive
        elected = "@%p3 mbarrier.arrive.shared::cta.b64 _, [%r10+4096], 32;"
        self.assertEqual(self.tpi(elected), (1, 32))
        p0 = run(PRE + self.BODY.format(arrive=elected) + "\n    ret;\n", threads=32,
                 family="cute")  # fmt: skip
        (a,) = events(p0, "arrive")
        self.assertEqual((p0.roles[0]["threads_per_issue"], a.get("n", 1)), (32, 1))


class WarpSync(unittest.TestCase):
    """A full-warp bar.warp.sync or elect.sync that every lane of the role executes is a
    `warp_sync` of the role (bulk.py; PRE's elect.sync is one), else no event; a role left
    without stores and writes keeps none; the P0 KIR has none."""

    # a 1-warp kernel: lane 0 stores [0, 1024), waits, syncs, lane 5 writes at 0
    BODY = """
    setp.eq.s32 %p12, %r1, 0;
    setp.eq.s32 %p13, %r1, 5;
    @%p12 cp.async.bulk.global.shared::cta.bulk_group [%rd1], [%r10], 1024;
    cp.async.bulk.commit_group;
    cp.async.bulk.wait_group.read 0;
    {sync}
    @%p13 st.shared.u32 [%r10], %r1;
"""

    def syncs(self, sync: str, **kw: object) -> list:
        f = p12(self.BODY.format(sync=sync), threads=32, **kw)
        self.assertEqual((f.refusals, kir_errors(f)), ([], []))
        evs = ("bulk_wait", "warp_sync", "smem_write")
        return [e["ev"] for e in events(f) if e["ev"] in evs]

    def test_bar_warp_sync(self) -> None:
        got = self.syncs("bar.warp.sync -1;")
        self.assertEqual(got, ["warp_sync", "bulk_wait", "warp_sync", "smem_write"])

    def test_elect_sync(self) -> None:
        got = self.syncs("elect.sync %r8|%p4, -1;", family="cute")
        self.assertEqual(got, ["warp_sync", "bulk_wait", "warp_sync", "smem_write"])

    def test_part_of_the_warp(self) -> None:
        half = "setp.lt.u32 %p14, %r1, 16;\n    @%p14 bar.warp.sync -1;"
        data = "ld.shared.u32 %r30, [%r10+64];\n    setp.eq.u32 %p15, %r30, 0;\n    @%p15 bar.warp.sync -1;"
        for sync in ("bar.warp.sync 65535;", half, data):
            got = self.syncs(sync)
            self.assertEqual(got, ["warp_sync", "bulk_wait", "smem_write"], sync)

    def test_role_without_stores_or_writes(self) -> None:
        # thread 0's arrive splits the 2-warp role: warp 1 keeps no warp sync
        body = """
    setp.eq.s32 %p12, %r1, 0;
    @%p12 mbarrier.init.shared::cta.b64 [%r10+4096], 1;
    @%p12 mbarrier.arrive.shared::cta.b64 _, [%r10+4096];
    @%p3 cp.async.bulk.global.shared::cta.bulk_group [%rd1], [%r10], 1024;
    cp.async.bulk.commit_group;
    cp.async.bulk.wait_group.read 0;
    bar.warp.sync -1;
"""
        f = p12(body, threads=64)
        self.assertEqual((f.refusals, kir_errors(f)), ([], []))
        per = [
            [s["ev"] for s in statements(r["body"]) if s["op"] == "event"]
            for r in f.roles
        ]
        self.assertEqual(len(per), 2)
        self.assertEqual([("bulk_store" in p, p.count("warp_sync")) for p in per],
                         [(True, 2), (False, 0)])  # fmt: skip

    def test_p0_unchanged(self) -> None:
        body = self.BODY.format(sync="bar.warp.sync -1;")
        p0 = run(PRE + body + "\n    ret;\n", threads=32)
        self.assertEqual([e for e in events(p0) if e["ev"] == "warp_sync"], [])


if __name__ == "__main__":
    unittest.main()
