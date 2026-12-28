# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Tests of the shared-memory exchanges within a role (frontend/ptx/xchg.py,
frontend_ptx.md "Exchanges") on roles of several warps, a role split by warps and a
warp-specialized kernel, through translate() on hand-written kernels.

    python3 -I tests/ptx/test_exchange.py      (or the buck target :test_exchange)

A role of 4 warps stores a value per thread into shared memory, passes a barrier and
loads another thread's value, which addresses a global store (values: fixtures
evaluate()): forwarded at the role's top level and in a loop body with a barrier at
either end of the trip, for 32- and 64-bit elements, vectors and a 64-bit load of two
32-bit elements, under a predicate (the load and the predicate of a global load, as
Triton's convert_layout of a per-row count); refused (the address data) where a byte has
two writers with different values, without a barrier, with one of part of the role or
whose id is also used with an arrive, another count or (with the role's count) by
another role, with another write between the store and the load or before the store in
its epoch, a write after the load in its epoch, a load across two elements, a strong
load, a store in a loop read after it, an asynchronous write (cp.async of floating-point
data) or an mbarrier array over the bytes, or another role's write of them; a write of
another role whose offsets have no static bounds keeps the exchange under a KIR assume
that it misses the bytes. cp.async copies of integer tensor elements are writes of their
values that land at the wait_group (wait_all) covering their group, zeros under
ignore-src; no value without the wait, with the group not waited for, a wait before the
commit, without a barrier for another thread, a write of the bytes while the copy is in
flight; a copy in flight at the end of a loop trip whose bytes the next trip writes
refuses the variant.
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

from .fixtures.kernels import evaluate, kir_errors, run, statements  # noqa: E402

N = 5  # the param n
REFUSED = (
    "data value from ld.shared"  # the exchanged value, Data: it reaches the address
)

PRE = """
    mov.u32 %r1, %tid.x;
    ld.param.u64 %rd1, [k_param_0];
    ld.param.b32 %r2, [k_param_1];
    mov.u32 %r5, smem;
    shl.b32 %r4, %r1, 2;
    add.s32 %r6, %r5, %r4;
    xor.b32 %r7, %r1, 1;
    shl.b32 %r8, %r7, 2;
    add.s32 %r9, %r5, %r8;
    add.s32 %r3, %r1, %r2;
"""
# thread t stores t + n at smem + 4t; after the barrier it reads smem + 4(t ^ 1)
STORE = "    st.shared.b32 [%r6], %r3;\n"
BAR = "    bar.sync 0;\n"
LOAD = "    ld.shared.b32 %r10, [%r9];\n"
USE = """
    mul.wide.s32 %rd2, %r10, 4;
    add.s64 %rd3, %rd1, %rd2;
    st.global.b32 [%rd3], %r1;
    ret;
"""


def stores(f: object, n: int = N) -> list:
    return sorted(o for t in evaluate(f, {"n": n}) if t[0] == "gstore" for o in t[2])


def refusal(f) -> str:
    return f.refusals[0]["msg"] if f.refusals else ""


class Exchange(unittest.TestCase):
    def ok(self, body: str, want: list, **kw: object) -> None:
        f = run(body, **kw)
        self.assertEqual((f.refusals, kir_errors(f)), ([], []))
        self.assertEqual(stores(f), sorted(want))

    def refused(self, body: str, why: str = REFUSED, **kw: object) -> None:
        self.assertIn(why, refusal(run(body, **kw)))

    def test_forwarded(self) -> None:
        # every thread reads the value thread t ^ 1 stored: (t ^ 1) + n
        self.ok(PRE + STORE + BAR + LOAD + USE, [(t ^ 1) + N for t in range(128)])
        # barrier.sync, its .aligned form, a count of every thread of the CTA
        for bar in ("barrier.sync 0;", "barrier.sync.aligned 0;", "bar.sync 0, 128;",
                    "bar.sync 3, 128;"):  # fmt: skip
            with self.subTest(bar):
                self.ok(PRE + STORE + f"    {bar}\n" + LOAD + USE,
                        [(t ^ 1) + N for t in range(128)])  # fmt: skip

    def test_stores_that_are_no_exchange(self) -> None:
        # under a lane condition (threads 64.. write nothing), under a data predicate (a
        # value of shared memory), of a data value, read by a strong load
        lane = (
            PRE + "    setp.lt.u32 %p3, %r1, 64;\n    @%p3 st.shared.b32 [%r6], %r3;\n"
        )
        self.refused(lane + BAR + LOAD + USE)
        data = (
            PRE + "    ld.shared.b32 %r15, [%r5+2048];\n    setp.ne.s32 %p3, %r15, 0;\n"
        )
        self.refused(data + "    @%p3 st.shared.b32 [%r6], %r3;\n" + BAR + LOAD + USE)
        value = PRE + "    ld.shared.b32 %r3, [%r5+2048];\n"
        self.refused(value + "    bar.sync 0;\n" + STORE + BAR + LOAD + USE)
        # a vector store of a data value beside an exact one: only the exact one forwarded
        mixed = (
            PRE
            + """
    ld.shared.b32 %r15, [%r5+2048];
    bar.sync 0;
    shl.b32 %r20, %r1, 3;
    add.s32 %r21, %r5, %r20;
    st.shared.v2.b32 [%r21], {%r3, %r15};
    bar.sync 0;
    shl.b32 %r22, %r7, 3;
    add.s32 %r23, %r5, %r22;
    ld.shared.v2.b32 {%r10, %r11}, [%r23];
"""
        )
        self.ok(mixed + USE, [(t ^ 1) + N for t in range(128)])
        self.refused(mixed + USE.replace("%r10, 4", "%r11, 4"))
        strong = LOAD.replace("ld.shared.b32", "ld.volatile.shared.b32")
        self.refused(
            PRE + STORE + BAR + strong + USE, "data value from ld.volatile.shared"
        )

    def test_without_the_barrier(self) -> None:
        self.refused(PRE + STORE + LOAD + USE)
        # a barrier of part of the role, an arrive, a barrier under a lane condition
        self.refused(PRE + STORE + "    bar.sync 0, 64;\n" + LOAD + USE)
        self.refused(PRE + STORE + "    bar.arrive 1, 128;\n" + LOAD + USE)
        under = "    setp.lt.u32 %p3, %r1, 64;\n    @%p3 bar.sync 1;\n"
        self.refused(PRE + STORE + under + LOAD + USE)
        # the barrier's id also used with another count, or by an arrive
        for other in ("bar.sync 1, 64;", "bar.arrive 1, 64;"):
            with self.subTest(other):
                use = USE.replace(
                    "    ret;\n", f"    bar.sync 0;\n    {other}\n    ret;\n"
                )
                self.refused(PRE + STORE + "    bar.sync 1;\n" + LOAD + use)

    def test_writers_disagree(self) -> None:
        # threads 2j and 2j + 1 store different values at smem + 4j
        pair = "    shr.u32 %r11, %r1, 1;\n    shl.b32 %r12, %r11, 2;\n    add.s32 %r6, %r5, %r12;\n"
        self.refused(PRE + pair + STORE + BAR + LOAD.replace("[%r9]", "[%r6]") + USE)
        # ... the same value (n) there: one writer value
        same = PRE + pair + "    st.shared.b32 [%r6], %r2;\n" + BAR
        same += "    add.s32 %r9, %r5, 16;\n" + LOAD + USE
        self.ok(same, [N] * 128)

    def test_a_write_between(self) -> None:
        one = "    setp.eq.u32 %p3, %r1, 0;\n"
        for write, hits in (("@%p3 st.shared.b32 [%r5+8], %r1;", True),
                            ("@%p3 st.shared.b32 [%r5+1024], %r1;", False),
                            ("@%p3 atom.shared.add.u32 %r13, [%r5+12], 1;", True),
                            ("@%p3 st.shared.b8 [%r5+16], %rs1;", True)):  # fmt: skip
            with self.subTest(write):
                body = PRE + one + STORE + BAR + f"    {write}\n" + LOAD + USE
                if hits:
                    self.refused(body)
                else:
                    self.ok(body, [(t ^ 1) + N for t in range(128)])
        # before the store in its epoch (no barrier between: thread 0's write may land
        # after another thread's store); with a barrier between, the store replaces it
        early = "    @%p3 st.shared.b32 [%r5+8], %r1;\n"
        self.refused(PRE + one + early + STORE + BAR + LOAD + USE)
        self.ok(PRE + one + early + BAR + STORE + BAR + LOAD + USE,
                [(t ^ 1) + N for t in range(128)])  # fmt: skip

    def test_write_after_the_read(self) -> None:
        # thread 0 writes the bytes after the load with no barrier between: another
        # thread's read may come after it (translated again without the exchange)
        late = "    setp.eq.u32 %p3, %r1, 0;\n    @%p3 st.shared.b32 [%r5+8], %r1;\n"
        use = USE.replace("    ret;\n", "")
        self.refused(PRE + STORE + BAR + LOAD + late + use + "    ret;\n")
        self.ok(PRE + STORE + BAR + LOAD + BAR + late + use + "    ret;\n",
                [(t ^ 1) + N for t in range(128)])  # fmt: skip

    def test_asynchronous_writes_and_mbarriers(self) -> None:
        # a cp.async of floating-point data (not followed: cp_async) lands at the latest at
        # a wait_group that covers it (xchg._copy_in_flight): issued after the reads and a
        # barrier, it changes nothing they read; issued before the store and never waited
        # for, it races the store (the exchanged value unknown)
        one = "    setp.eq.u32 %p3, %r1, 0;\n"
        cp = "    @%p3 cp.async.ca.shared.global [%r5+8], [%rd1], 4;\n"
        use = USE.replace("    ret;\n", "")
        self.ok(PRE + one + STORE + BAR + LOAD + use + BAR + cp + "    ret;\n",
                [(t ^ 1) + N for t in range(128)], floats=("x",))  # fmt: skip
        self.refused(PRE + one + cp + BAR + STORE + BAR + LOAD + use + "    ret;\n",
                     floats=("x",))  # fmt: skip
        cp_far = cp.replace("[%r5+8]", "[%r5+1024]")
        self.ok(PRE + one + STORE + BAR + LOAD + use + BAR + cp_far + "    ret;\n",
                [(t ^ 1) + N for t in range(128)], floats=("x",))  # fmt: skip
        # one of integer elements is followed: issued after the reads, it misses them
        self.ok(PRE + one + STORE + BAR + LOAD + use + BAR + cp + "    ret;\n",
                [(t ^ 1) + N for t in range(128)])  # fmt: skip
        # an mbarrier object over the bytes
        init = "    @%p3 mbarrier.init.shared::cta.b64 [%r5+8], 1;\n"
        self.refused(PRE + one + init + BAR + STORE + BAR + LOAD + USE)

    def test_widths_and_vectors(self) -> None:
        # a 64-bit value (a pointer) every thread stores at its own slot
        ptr = """
    shl.b32 %r20, %r1, 3;
    add.s32 %r21, %r5, %r20;
    mul.wide.u32 %rd4, %r2, 4;
    add.s64 %rd5, %rd1, %rd4;
    st.shared.b64 [%r21], %rd5;
    bar.sync 0;
    shl.b32 %r22, %r7, 3;
    add.s32 %r23, %r5, %r22;
    ld.shared.b64 %rd6, [%r23];
    st.global.b32 [%rd6], %r1;
    ret;
"""
        self.ok(PRE + ptr, [N] * 128)
        # .v2 stores read back as one .v4 (thread t reads the 4 words of threads 2u, 2u+1,
        # u = t >> 1)
        vec = """
    shl.b32 %r20, %r1, 3;
    add.s32 %r21, %r5, %r20;
    add.s32 %r24, %r3, 1000;
    st.shared.v2.b32 [%r21], {%r3, %r24};
    bar.sync 0;
    shr.u32 %r25, %r1, 1;
    shl.b32 %r26, %r25, 4;
    add.s32 %r27, %r5, %r26;
    ld.shared.v4.b32 {%r30, %r31, %r32, %r33}, [%r27];
    mul.wide.s32 %rd2, %r32, 4;
    add.s64 %rd3, %rd1, %rd2;
    st.global.b32 [%rd3], %r1;
    ret;
"""
        self.ok(PRE + vec, [2 * (t >> 1) + 1 + N for t in range(128)])
        # a load across two stored elements (bytes 2, 3 of thread 2u's, 0, 1 of 2u + 1's):
        # Data
        across = "    shr.u32 %r16, %r1, 1;\n    shl.b32 %r17, %r16, 3;\n    add.s32 %r9, %r5, %r17;\n"
        self.refused(
            PRE + STORE + BAR + across + LOAD.replace("[%r9]", "[%r9+2]") + USE
        )
        # a 32-bit load of a 64-bit element's low half: Data
        low = ptr.replace("ld.shared.b64 %rd6, [%r23];\n    st.global.b32 [%rd6], %r1;",
                          "ld.shared.b32 %r10, [%r23];")  # fmt: skip
        self.refused(PRE + low.replace("    ret;\n", "") + USE)
        # a 64-bit load of two 32-bit stores: their values, the first one low
        mixed = vec.replace("ld.shared.v4.b32 {%r30, %r31, %r32, %r33}, [%r27];",
                            "ld.shared.b64 %rd7, [%r27];\n    cvt.u32.u64 %r32, %rd7;")  # fmt: skip
        self.ok(PRE + mixed, [2 * (t >> 1) + N for t in range(128)])
        high = mixed.replace("cvt.u32.u64 %r32, %rd7;",
                             "shr.u64 %rd8, %rd7, 32;\n    cvt.u32.u64 %r32, %rd8;")  # fmt: skip
        self.ok(PRE + high, [2 * (t >> 1) + N + 1000 for t in range(128)])

    def test_predicate_from_an_exchange(self) -> None:
        # the item this closes: Triton's convert_layout of a per-row count c through shared
        # memory, read back by another thread and compared with the lane as the predicate
        # of a global load (and its address from an exchanged start)
        body = (
            PRE
            + """
    and.b32 %r11, %r1, 7;
    st.shared.b32 [%r6], %r11;
    bar.sync 0;
    ld.shared.b32 %r12, [%r9];
    and.b32 %r13, %r1, 31;
    setp.lt.s32 %p4, %r13, %r12;
    mul.wide.s32 %rd2, %r1, 4;
    add.s64 %rd3, %rd1, %rd2;
    @%p4 ld.global.b32 %r14, [%rd3];
    ret;
"""
        )
        f = run(body)
        self.assertEqual((f.refusals, kir_errors(f)), ([], []))
        got = sorted(o for t in evaluate(f, {"n": N}) if t[0] == "gload" for o in t[2])
        self.assertEqual(got, [t for t in range(128) if t % 32 < ((t ^ 1) & 7)])

    def test_masked_load(self) -> None:
        # a load under a lane predicate: forwarded where it runs, its register kept elsewhere
        body = (
            PRE
            + STORE
            + BAR
            + """
    mov.b32 %r10, 0;
    setp.lt.u32 %p5, %r1, 64;
    @%p5 ld.shared.b32 %r10, [%r9];
"""
            + USE
        )
        self.ok(body, [(t ^ 1) + N if t < 64 else 0 for t in range(128)])

    def test_loop_body(self) -> None:
        # a trip's exchange: a barrier, the store, a barrier, the load, a barrier
        loop = """
    mov.b32 %r40, 0;
LOOP:
    bar.sync 0;
    add.s32 %r3, %r1, %r40;
    st.shared.b32 [%r6], %r3;
    bar.sync 0;
    ld.shared.b32 %r10, [%r9];
    mul.wide.s32 %rd2, %r10, 4;
    add.s64 %rd3, %rd1, %rd2;
    st.global.b32 [%rd3], %r1;
    bar.sync 0;
    add.s32 %r40, %r40, 1;
    setp.lt.s32 %p6, %r40, %r2;
    @%p6 bra LOOP;
    ret;
"""
        want = [(t ^ 1) + k for k in range(N) for t in range(128)]
        self.ok(PRE + loop, want)
        # one barrier between a trip's loads and the next trip's stores suffices: the one
        # at the end of the trip, or the one at its start
        first = loop.replace("LOOP:\n    bar.sync 0;\n", "LOOP:\n", 1)
        self.ok(PRE + first, want)
        last = loop.replace("    bar.sync 0;\n    add.s32 %r40", "    add.s32 %r40")
        self.ok(PRE + last, want)
        # without both, the next trip's store may come before another thread's read
        self.refused(PRE + first.replace("    bar.sync 0;\n    add.s32 %r40",
                                         "    add.s32 %r40"))  # fmt: skip
        # after the loop, a load of a store in its body (which may run any number of
        # times, its value one trip's): Data, though a barrier follows the loop
        after = (
            """
    mov.b32 %r40, 0;
LOOP:
    bar.sync 0;
    add.s32 %r3, %r1, %r40;
    st.shared.b32 [%r6], %r3;
    bar.sync 0;
    add.s32 %r40, %r40, 1;
    setp.lt.s32 %p6, %r40, %r2;
    @%p6 bra LOOP;
    bar.sync 0;
"""
            + LOAD
            + USE
        )
        self.refused(PRE + after)


# A CuTe role of two warps that a branch on the warp splits (warps0_0, warps1_1: warp 1's
# arm stores to x): each part exchanges within its own warp; warp 1 then writes shared
# memory (`{write}`).
SPLIT = (
    PRE
    + STORE
    + BAR
    + LOAD
    + """
    mul.wide.s32 %rd2, %r10, 4;
    add.s64 %rd3, %rd1, %rd2;
    st.global.b32 [%rd3], %r1;
    bar.sync 0;
    shr.u32 %r11, %r1, 5;
    setp.eq.u32 %p1, %r11, 1;
    @!%p1 bra DONE;
    st.global.b32 [%rd1+4096], %r1;
{write}DONE:
    ret;
"""
)


# thread t copies element t of the metadata tensor m into smem + 4t (cp.async); after
# the group lands (CP_SYNC) and a barrier, it reads smem + 4(t ^ 1) and stores x at it
CP_PRE = """
    mov.u32 %r1, %tid.x;
    ld.param.u64 %rd1, [k_param_0];
    ld.param.u64 %rd4, [k_param_1];
    ld.param.b32 %r2, [k_param_2];
    mov.u32 %r5, smem;
    shl.b32 %r4, %r1, 2;
    add.s32 %r6, %r5, %r4;
    xor.b32 %r7, %r1, 1;
    shl.b32 %r8, %r7, 2;
    add.s32 %r9, %r5, %r8;
    mul.wide.u32 %rd5, %r1, 4;
    add.s64 %rd6, %rd4, %rd5;
"""
CP = "    cp.async.ca.shared.global [%r6], [%rd6], 4;\n"
CP_SYNC = "    cp.async.commit_group;\n    cp.async.wait_group 0;\n"
META = {"m": {i: 3 * i + 1 for i in range(128)}}


class CpAsync(unittest.TestCase):
    """cp.async copies of tensor elements into shared memory (xchg.cp_async)."""

    def run_cp(self, body: str, **kw):
        return run(CP_PRE + body, ptrs=("x", "m"), **kw)

    def stores(self, f: object) -> list:
        return sorted(
            o for t in evaluate(f, {"n": N}, META) if t[0] == "gstore" for o in t[2]
        )

    def test_landed_copies(self) -> None:
        # the group lands at its wait_group 0 (or a wait_all): m[t ^ 1] after the barrier
        for sync in (CP_SYNC, "    cp.async.wait_all;\n",
                     "    cp.async.commit_group;\n" + CP_SYNC):  # fmt: skip
            with self.subTest(sync=sync):
                f = self.run_cp(CP + sync + BAR + LOAD + USE)
                self.assertEqual((f.refusals, kir_errors(f)), ([], []))
                self.assertEqual(
                    self.stores(f), sorted(3 * (t ^ 1) + 1 for t in range(128))
                )
        # ignore-src (threads 64..): the copy writes zeros
        ign = "    setp.ge.u32 %p7, %r1, 64;\n" + CP.replace(", 4;", ", 4, %p7;")
        f = self.run_cp(ign + CP_SYNC + BAR + LOAD + USE)
        self.assertEqual((f.refusals, kir_errors(f)), ([], []))
        self.assertEqual(self.stores(f),
                         sorted(3 * (t ^ 1) + 1 if (t ^ 1) < 64 else 0 for t in range(128)))  # fmt: skip

    def test_copies_that_give_no_value(self) -> None:
        cases = {
            "no wait": CP + BAR,
            "the group not waited for": CP + "    cp.async.commit_group;\n"
            "    cp.async.wait_group 1;\n" + BAR,
            "no barrier after the wait": CP + CP_SYNC,
            "a wait before the commit": CP + "    cp.async.wait_group 0;\n"
            "    cp.async.commit_group;\n" + BAR,
            # the copying thread stores the bytes while its copy is in flight (either may
            # land last), or thread t ^ 1 does after a barrier
            "a write that races the copy": CP
            + "    st.shared.b32 [%r6], %r1;\n"
            + CP_SYNC
            + BAR,
            "another thread's write while in flight": CP
            + BAR
            + "    st.shared.b32 [%r9], %r1;\n"
            + CP_SYNC
            + BAR,
            # thread 33 stores thread 0's bytes before thread 0 issues its copy, with no
            # barrier between them: either may land last
            "another thread's write before the copy": "    setp.eq.u32 %p3, %r1, 33;\n"
            "    mov.u32 %r30, 100000;\n    @%p3 st.shared.b32 [%r5], %r30;\n"
            + CP
            + BAR
            + CP_SYNC
            + BAR,
        }
        for what, body in cases.items():
            with self.subTest(what):
                self.assertIn(REFUSED, refusal(self.run_cp(body + LOAD + USE)))
        # floating-point elements: a copy of unknown value (_copy_in_flight), so the bytes
        # it lands stay unknown
        f = self.run_cp(CP + CP_SYNC + BAR + LOAD + USE, floats=("m",))
        self.assertIn("data value", refusal(f))
        # 1- and 2-byte elements (no KIR `load` of their width): unknown bytes
        for eb, ld in ((1, "u8"), (2, "u16")):
            with self.subTest(elem_bytes=eb):
                f = self.run_cp(CP + CP_SYNC + BAR + LOAD.replace("b32", ld) + USE,
                                elem={"m": eb})  # fmt: skip
                self.assertIn("data value from ld.shared." + ld, refusal(f))
                self.assertNotIn("ExprError", refusal(f))

    def test_copies_of_unknown_values(self) -> None:
        # a cp.async of float elements (cp_async does not follow it): in flight until a
        # covering wait_group lands it, as its threads' unknown write of its footprint
        # (_copy_in_flight); an exchange stored after the landing and a barrier is known
        exch = "    st.shared.b32 [%r6], %r1;\n" + BAR + LOAD + USE
        for sync in (CP_SYNC, "    cp.async.wait_all;\n"):
            with self.subTest(sync=sync):
                f = self.run_cp(CP + sync + BAR + exch, floats=("m",))
                self.assertEqual((f.refusals, kir_errors(f)), ([], []))
                self.assertEqual(self.stores(f), sorted(t ^ 1 for t in range(128)))
        # a dynamic destination (any byte of the buffer): the same
        dyn = ("    ld.param.b32 %r31, [k_param_2];\n    and.b32 %r32, %r31, 124;\n"
               "    add.s32 %r33, %r5, %r32;\n")  # fmt: skip
        f = self.run_cp(
            dyn + CP.replace("[%r6]", "[%r33]") + CP_SYNC + BAR + exch, floats=("m",)
        )
        self.assertEqual((f.refusals, kir_errors(f)), ([], []))
        self.assertEqual(self.stores(f), sorted(t ^ 1 for t in range(128)))
        # still in flight at the exchange's store or read (no wait, the group not waited
        # for, no barrier after the landing): the exchanged value is unknown
        cases = {
            "no wait": CP + exch,
            "the group not waited for": CP + "    cp.async.commit_group;\n"
            "    cp.async.wait_group 1;\n" + BAR + exch,
            "no barrier after the wait": CP + CP_SYNC + exch,
            # a barrier between the issue and the wait: the landing, at the wait, is
            # still every issuer's write, which the store right after it races
            "no barrier after the landing": CP + BAR + CP_SYNC + exch,
            "stored before the wait": CP
            + "    st.shared.b32 [%r6], %r1;\n"
            + CP_SYNC
            + BAR
            + LOAD
            + USE,
        }
        for what, body in cases.items():
            with self.subTest(what):
                self.assertIn(REFUSED, refusal(self.run_cp(body, floats=("m",))))

    def test_copies_committed_in_one_arm(self) -> None:
        # a copy committed in one arm of a branch on n only: after the join its group is
        # not known, but `wait_group 0` waits for every committed group (State.merged:
        # -2); `wait_group 1` may leave it in flight
        exch = "    st.shared.b32 [%r6], %r1;\n" + BAR + LOAD + USE
        arm = ("    setp.ne.u32 %p8, %r2, 0;\n    @!%p8 bra $SKIP;\n" + CP
               + "    cp.async.commit_group;\n$SKIP:\n")  # fmt: skip
        for floats in ((), ("m",)):
            with self.subTest(floats=floats):
                f = self.run_cp(
                    arm + "    cp.async.wait_group 0;\n" + BAR + exch, floats=floats
                )
                self.assertEqual((f.refusals, kir_errors(f)), ([], []))
                self.assertEqual(self.stores(f), sorted(t ^ 1 for t in range(128)))
                body = arm + "    cp.async.wait_group 1;\n" + BAR + exch
                self.assertIn(REFUSED, refusal(self.run_cp(body, floats=floats)))

    def test_unknown_copy_in_flight_across_trips(self) -> None:
        # a float copy issued after the exchange in a loop body: drained before the back
        # edge (wait_group 0, barrier), the next trip's exchange is known; left in flight,
        # the next trip's store races it
        def loop(drain: str) -> str:
            return ("    mov.u32 %r20, 0;\n$CL:\n    st.shared.b32 [%r6], %r1;\n" + BAR + LOAD
                    + "    add.s32 %r21, %r21, %r10;\n" + BAR + CP + drain
                    + "    add.s32 %r20, %r20, 1;\n    setp.lt.u32 %p9, %r20, %r2;\n"
                    "    @%p9 bra $CL;\n    mov.u32 %r10, %r21;\n" + USE)  # fmt: skip

        f = self.run_cp("    mov.u32 %r21, 0;\n" + loop(CP_SYNC + BAR), floats=("m",))
        self.assertEqual((f.refusals, kir_errors(f)), ([], []))
        self.assertIn("a cp.async copy in flight from the previous trip",
                      refusal(self.run_cp("    mov.u32 %r21, 0;\n" + loop(""), floats=("m",))))  # fmt: skip
        # a pipeline (Triton's): each trip's copy into a buffer apart from the exchanged
        # bytes, the latest left in flight (wait_group 1): the next trip writes only bytes
        # of unknown value there (its own copy), which the in-flight one cannot make wrong
        far = CP.replace("[%r6]", "[%r6+1024]")
        piped = loop("").replace(
            CP, far + "    cp.async.commit_group;\n    cp.async.wait_group 1;\n"
        )
        f = self.run_cp("    mov.u32 %r21, 0;\n" + piped, floats=("m",))
        self.assertEqual((f.refusals, kir_errors(f)), ([], []))

    def test_rules_each_case_pins(self) -> None:
        # inputs on which a weaker rule gives a value (review killers): the copy's
        # bytes give none (refused at their use) where its landing or its value depends on
        # something the model does not follow
        u = "    setp.eq.u32 %p3, %r1, 33;\n"
        arms = "    setp.gt.u32 %p8, %r2, 3;\n    @%p8 bra $T;\n    bra.uni $J;\n$T:\n"
        store7 = "    mov.u32 %r31, 7;\n    st.shared.b32 [%r6], %r31;\n"
        refused = {
            # an If arm commits an extra group, then wait_group 1
            "commit in one arm": CP + "    cp.async.commit_group;\n" + arms
            + "    cp.async.commit_group;\n$J:\n    cp.async.wait_group 1;\n" + BAR,
            # a copy issued in one If arm (either), then the thread's store
            "copy in one arm": arms + CP + "$J:\n" + store7 + BAR,
            "copy in the other arm": "    setp.gt.u32 %p8, %r2, 3;\n    @%p8 bra $T;\n"
            + CP + "    bra.uni $J;\n$T:\n    mov.u32 %r32, 0;\n$J:\n" + store7 + BAR,
            # the wait under tid < 64 only
            "partial wait": CP + "    cp.async.commit_group;\n    setp.lt.u32 %p7, %r1, 64;\n"
            "    @%p7 cp.async.wait_group 0;\n" + BAR,
            # in flight across a trial translation of a data branch that writes
            "trial write": CP + "    ld.shared.b32 %r40, [%r5+3000];\n    setp.ne.s32 %p8, %r40, 0;\n"
            "    @%p8 bra $T;\n    bra.uni $J;\n$T:\n    atom.shared.add.u32 %r41, [%r5+4], 1;\n$J:\n"
            + BAR + "    cp.async.wait_all;\n" + BAR,
            # thread 33 writes thread 32's bytes while its copy is in flight: a store, an
            # atomic, a store at a data address
            "store in flight": CP + u + "    mov.u32 %r31, 100000;\n"
            "    @%p3 st.shared.b32 [%r5+128], %r31;\n" + BAR + CP_SYNC + BAR,
            "atomic in flight": CP + u + "    @%p3 atom.shared.add.u32 %r41, [%r5+128], 1;\n"
            + BAR + CP_SYNC + BAR,
            "unknown write in flight": CP + "    ld.volatile.global.b32 %r40, [%rd4];\n"
            "    and.b32 %r41, %r40, 508;\n    add.s32 %r42, %r5, %r41;\n" + u
            + "    @%p3 st.shared.b32 [%r42], %r1;\n" + BAR + CP_SYNC + BAR,
            # a copy only some threads issue, by a predicate on a parameter
            "runtime issuers": store7 + BAR + "    setp.lt.u32 %p7, %r1, %r2;\n"
            "    @%p7 cp.async.ca.shared.global [%r6], [%rd6], 4;\n" + CP_SYNC + BAR,
            # issued before a loop, landed in its body, which overwrites after its read
            "landed in a loop body": (
                CP + "    mov.u32 %r20, 0;\n$L:\n    cp.async.wait_all;\n" + BAR + LOAD
                + "    mul.wide.s32 %rd2, %r10, 4;\n    add.s64 %rd3, %rd1, %rd2;\n"
                "    st.global.b32 [%rd3], %r1;\n" + BAR + store7
                + "    add.s32 %r20, %r20, 1;\n    setp.lt.u32 %p9, %r20, %r2;\n"
                "    @%p9 bra $L;\n    ret;\n"
            ),
        }  # fmt: skip
        for what, body in refused.items():
            with self.subTest(what):
                text = body if body.endswith("ret;\n") else body + LOAD + USE
                self.assertIn(REFUSED, refusal(self.run_cp(text)))
        # a copy under a data predicate: refused at its predicate
        data = (store7 + BAR + "    ld.volatile.global.b32 %r40, [%rd4];\n"
                "    setp.ne.s32 %p7, %r40, 0;\n"
                "    @%p7 cp.async.ca.shared.global [%r6], [%rd6], 4;\n" + CP_SYNC + BAR)  # fmt: skip
        self.assertIn(
            "reaches the predicate of an event", refusal(self.run_cp(data + LOAD + USE))
        )
        # src-size 0 for threads >= 64: zeros there
        zfill = ("    setp.lt.u32 %p7, %r1, 64;\n    selp.b32 %r33, 4, 0, %p7;\n"
                 "    cp.async.ca.shared.global [%r6], [%rd6], 4, %r33;\n")  # fmt: skip
        f = self.run_cp(zfill + CP_SYNC + BAR + LOAD + USE)
        self.assertEqual((f.refusals, kir_errors(f)), ([], []))
        self.assertEqual(self.stores(f),
                         sorted(3 * (t ^ 1) + 1 if (t ^ 1) < 64 else 0 for t in range(128)))  # fmt: skip
        # copies of no known group (the arms commit differently), wait_all lands them all:
        # the thread's store after it gives 7
        f = self.run_cp(CP + arms + "    cp.async.commit_group;\n$J:\n    cp.async.wait_all;\n"
                        + store7 + BAR + LOAD + USE)  # fmt: skip
        self.assertEqual((f.refusals, kir_errors(f)), ([], []))
        self.assertEqual(self.stores(f), [7] * 128)
        # a copy from a sync tensor (another CTA may write it while the kernel runs)
        f = self.run_cp(CP + CP_SYNC + BAR + LOAD + USE, gsync=True, sync_tensors=["m"])
        self.assertTrue(f.refusals)
        self.assertNotIn("TRANSLATED", refusal(f))

    def test_landing_after_a_read_without_a_value(self) -> None:
        # thread t's copy lands at its wait, after thread t ^ 1 read the bytes (a data
        # value, only stored as data): no race, the read has no value the landing could
        # make wrong; the other exchange (t + n through smem + 2048) gives the addresses
        body = (
            """
    add.s32 %r3, %r1, %r2;
"""
            + CP
            + """    st.shared.b32 [%r6+2048], %r3;
    bar.sync 0;
    ld.shared.b32 %r40, [%r9];
    ld.shared.b32 %r10, [%r9+2048];
"""
            + CP_SYNC
            + """    mul.wide.s32 %rd2, %r10, 4;
    add.s64 %rd3, %rd1, %rd2;
    st.global.b32 [%rd3], %r40;
    ret;
"""
        )
        f = self.run_cp(body)
        self.assertEqual((f.refusals, kir_errors(f)), ([], []))
        self.assertEqual(self.stores(f), sorted((t ^ 1) + N for t in range(128)))

    def test_in_flight_across_trips(self) -> None:
        # a copy left in flight at the end of a trip, whose bytes the next trip reads
        # through the model with a value (thread t ^ 1's copy, read before any wait: its
        # store of the trip gave the value): refused
        loop = """    mov.u32 %r20, 0;
$CL:
    st.shared.b32 [%r6], %r1;
    bar.sync 0;
    ld.shared.b32 %r21, [%r9];
    bar.sync 0;
    cp.async.ca.shared.global [%r6], [%rd6], 4;
    add.s32 %r20, %r20, 1;
    setp.lt.u32 %p9, %r20, %r2;
    @%p9 bra $CL;
"""
        self.assertIn("a cp.async copy in flight from the previous trip",
                      refusal(self.run_cp(loop + CP_SYNC + BAR + LOAD + USE)))  # fmt: skip
        # a read without a value (no store in the body) takes nothing the copy could make
        # wrong (xchg.Exchanges.note: only reads with a value count); after the loop the
        # bytes are unknown, so the exchange there is data
        bare = loop.replace("    st.shared.b32 [%r6], %r1;\n", "")
        self.assertIn(REFUSED, refusal(self.run_cp(bare + CP_SYNC + BAR + LOAD + USE)))
        # whose bytes the next trip only writes (a store, then the copy again): a race no
        # read of the body takes; after the loop the bytes are unknown
        writes = """    mov.u32 %r20, 0;
$CL:
    st.shared.b32 [%r6], %r1;
    cp.async.ca.shared.global [%r6], [%rd6], 4;
    add.s32 %r20, %r20, 1;
    setp.lt.u32 %p9, %r20, %r2;
    @%p9 bra $CL;
"""
        self.assertIn(
            REFUSED, refusal(self.run_cp(writes + CP_SYNC + BAR + LOAD + USE))
        )
        # each trip waits for the previous trip's copy before issuing the next one into
        # bytes no exchange reads: translated, the exchange before the loop kept
        prefetch = """
    add.s32 %r3, %r1, %r2;
    st.shared.b32 [%r6], %r3;
    bar.sync 0;
    ld.shared.b32 %r10, [%r9];
    mul.wide.s32 %rd2, %r10, 4;
    add.s64 %rd3, %rd1, %rd2;
    st.global.b32 [%rd3], %r1;
    mov.u32 %r20, 0;
$CL:
    cp.async.wait_group 0;
    bar.sync 0;
    cp.async.ca.shared.global [%r6+2048], [%rd6], 4;
    cp.async.commit_group;
    add.s32 %r20, %r20, 1;
    setp.lt.u32 %p9, %r20, %r2;
    @%p9 bra $CL;
    cp.async.wait_all;
    ret;
"""
        f = self.run_cp(prefetch)
        self.assertEqual((f.refusals, kir_errors(f)), ([], []))
        self.assertEqual(self.stores(f), sorted((t ^ 1) + N for t in range(128)))


class OtherRoles(unittest.TestCase):
    def test_another_part_writes_the_bytes(self) -> None:
        # warp 1's write after the barrier: in another translation (part), checked after
        # every role, anywhere: warp 0's exchange is off; elsewhere both stay
        far = SPLIT.format(write="    st.shared.b32 [%r5+512], %r1;\n")
        f = run(far, family="cute", threads=64)
        self.assertEqual((f.refusals, kir_errors(f)), ([], []))
        self.assertEqual([r["name"] for r in f.roles], ["warps0_0", "warps1_1"])
        for role in (0, 1):
            got = sorted(o for t in evaluate(f, {"n": N}, role=role) if t[0] == "gstore"
                         for o in t[2] if o < 1024)  # fmt: skip
            self.assertEqual(
                got, sorted((t ^ 1) + N for t in range(32 * role, 32 * role + 32))
            )
        near = SPLIT.format(write="    st.shared.b32 [%r5+8], %r1;\n")
        self.assertIn(REFUSED, refusal(run(near, family="cute", threads=64)))

    def test_another_part_writes_matrix_rows(self) -> None:
        # the same with the reads an ldmatrix (rows of 16 bytes at smem + 16 r + 128 w:
        # lane l of warp w reads word 32 w + l, its own): warp 1's write of smem + 512
        # misses every row; one of smem + 8 meets warp 0's row 0, read through an exchange
        mat = ("    and.b32 %r60, %r1, 7;\n    shl.b32 %r61, %r60, 4;\n"
               "    shr.u32 %r62, %r1, 5;\n    shl.b32 %r63, %r62, 7;\n"
               "    add.s32 %r64, %r61, %r63;\n    add.s32 %r65, %r5, %r64;\n"
               "    ldmatrix.sync.aligned.m8n8.x1.shared.b16 {{%r10}}, [%r65];\n")  # fmt: skip
        text = SPLIT.replace(LOAD, mat)
        far = text.format(write="    st.shared.b32 [%r5+512], %r1;\n")
        f = run(far, family="cute", threads=64)
        self.assertEqual((f.refusals, kir_errors(f)), ([], []))
        for role in (0, 1):
            got = sorted(o for t in evaluate(f, {"n": N}, role=role) if t[0] == "gstore"
                         for o in t[2] if o < 1024)  # fmt: skip
            self.assertEqual(
                got, sorted(t + N for t in range(32 * role, 32 * role + 32))
            )
        near = text.format(write="    st.shared.b32 [%r5+8], %r1;\n")
        self.assertIn(
            "data value from ldmatrix", refusal(run(near, family="cute", threads=64))
        )

    def test_a_write_without_static_bounds(self) -> None:
        # warp 1 writes at an offset carried through a loop (no static bounds): the
        # exchange stays, warp 1's write under a KIR assume that it misses its bytes
        loop = """
    mov.b32 %r70, 0;
    mov.b32 %r71, 0;
RING:
    add.s32 %r72, %r5, %r71;
    st.shared.b32 [%r72+4096], %r1;
    add.s32 %r71, %r71, 512;
    add.s32 %r70, %r70, 1;
    setp.lt.s32 %p11, %r70, %r2;
    @%p11 bra RING;
"""
        f = run(SPLIT.format(write=loop), family="cute", threads=64)
        self.assertEqual((f.refusals, kir_errors(f)), ([], []))
        msgs = [
            s["msg"]
            for r in f.roles
            for s in statements(r["body"])
            if s["op"] == "assume"
        ]
        self.assertIn("a shared write misses the exchanged bytes [0, 128)", msgs)
        got = sorted(o for t in evaluate(f, {"n": N}, role=0) if t[0] == "gstore"
                     for o in t[2] if o < 1024)  # fmt: skip
        self.assertEqual(got, sorted((t ^ 1) + N for t in range(32)))

    def test_another_part_writes_around_the_bytes(self) -> None:
        # warp 0 (after the barrier) writes [64, 128) and [256, 320), each thread at a
        # constant offset: exactly those bytes, which miss warp 1's exchanged [128, 256)
        write = ("    and.b32 %r76, %r1, 31;\n    setp.lt.u32 %p12, %r76, 16;\n"
                 "    selp.b32 %r77, 64, 192, %p12;\n    shl.b32 %r78, %r76, 2;\n"
                 "    add.s32 %r79, %r78, %r77;\n    add.s32 %r80, %r5, %r79;\n"
                 "    st.shared.b32 [%r80], %r1;\n")  # fmt: skip
        text = SPLIT.replace("setp.eq.u32 %p1, %r11, 1;", "setp.eq.u32 %p1, %r11, 0;")
        f = run(text.format(write=write), family="cute", threads=64)
        self.assertEqual((f.refusals, kir_errors(f)), ([], []))
        got = sorted(o for t in evaluate(f, {"n": N}, role=1) if t[0] == "gstore"
                     for o in t[2] if o < 1024)  # fmt: skip
        self.assertEqual(got, sorted((t ^ 1) + N for t in range(32, 64)))

    def test_a_write_with_bounds_over_the_bytes(self) -> None:
        # warp 1 writes at smem + 4 (n & 127): its bounds [0, 512) meet warp 0's exchanged
        # bytes, its value may not: the exchange stays, warp 1's write under a KIR assume
        # that it misses them (the role stops where it does not)
        write = ("    and.b32 %r73, %r2, 127;\n    shl.b32 %r74, %r73, 2;\n"
                 "    add.s32 %r75, %r5, %r74;\n    st.shared.b32 [%r75], %r1;\n")  # fmt: skip
        f = run(SPLIT.format(write=write), family="cute", threads=64)
        self.assertEqual((f.refusals, kir_errors(f)), ([], []))
        msgs = [s["msg"] for s in statements(f.roles[1]["body"]) if s["op"] == "assume"]
        self.assertIn("a shared write misses the exchanged bytes [0, 128)", msgs)
        for n, met in ((100, False), (5, True)):
            trace = evaluate(f, {"n": n}, role=1)
            self.assertEqual(
                [t[1] for t in trace if t[0] == "assume"],
                ["a shared write misses the exchanged bytes [0, 128)"] if met else [],
            )
        got = sorted(o for t in evaluate(f, {"n": N}, role=0) if t[0] == "gstore"
                     for o in t[2] if o < 1024)  # fmt: skip
        self.assertEqual(got, sorted((t ^ 1) + N for t in range(32)))


# A Triton direct dispatch (8 warps: the default 0-3, partition0 = warp 6, partition1 =
# warp 7, padding 4-5): the default exchanges through smem + 1024 across its own named
# barrier 2 (count 128, its threads); partition1 runs `{late}` before its second fork
# barrier.
WS = """
    mov.u32 %r1, %tid.x;
    shr.u32 %r2, %r1, 5;
    shfl.sync.idx.b32 %r3, %r2, 0, 31, -1;
    ld.param.u64 %rd1, [k_param_0];
    ld.param.b32 %r20, [k_param_1];
    mov.u32 %r30, smem;
    setp.lt.u32 %p1, %r3, 4;
    @!%p1 bra $HDR;
    shl.b32 %r50, %r1, 2;
    add.s32 %r51, %r30, %r50;
    add.s32 %r52, %r1, %r20;
    st.shared.b32 [%r51+1024], %r52;
    barrier.sync 2, 128;
    xor.b32 %r53, %r1, 1;
    shl.b32 %r54, %r53, 2;
    add.s32 %r55, %r30, %r54;
    ld.shared.b32 %r56, [%r55+1024];
    mul.wide.s32 %rd20, %r56, 4;
    add.s64 %rd21, %rd1, %rd20;
    st.global.b32 [%rd21], %r1;
    barrier.sync 1;
    barrier.sync 1;
    bra.uni $RET;
$HDR:
    barrier.sync 1;
    setp.gt.u32 %p2, %r3, 6;
    @!%p2 bra $L2;
    setmaxnreg.dec.sync.aligned.u32 24;
{late}    barrier.sync 1;
    st.global.b32 [%rd1+4], %r3;
    bra.uni $RET;
$L2:
    setp.eq.b32 %p3, %r3, 6;
    @!%p3 bra $PAD;
    setmaxnreg.dec.sync.aligned.u32 24;
    barrier.sync 1;
    st.global.b32 [%rd1+8], %r3;
    bra.uni $RET;
$PAD:
    setmaxnreg.dec.sync.aligned.u32 24;
    barrier.sync 1;
$RET:
    ret;
"""


class WarpSpecialized(unittest.TestCase):
    def test_role_barrier(self) -> None:
        f = run(WS.format(late=""), threads=256)
        self.assertEqual((f.refusals, kir_errors(f)), ([], []))
        self.assertEqual(
            [r["name"] for r in f.roles], ["default", "partition0", "partition1"]
        )
        got = sorted(o for t in evaluate(f, {"n": N}, role=0) if t[0] == "gstore"
                     for o in t[2] if o >= 4)  # fmt: skip
        self.assertEqual(got, sorted((t ^ 1) + N for t in range(128)))
        # another role's use of barrier 2 (with the same count: its warps could complete
        # an instance of the default's), another count, an arrive
        for late in ("    barrier.sync 2, 128;\n", "    barrier.sync 2, 32;\n",
                     "    bar.arrive 2, 128;\n"):  # fmt: skip
            with self.subTest(late):
                f = run(WS.format(late=late), threads=256)
                self.assertIn(REFUSED, refusal(f))
        # another barrier id or other bytes are no concern of the exchange; nor is a write
        # of the bytes after the first fork barrier while the exchange runs before it
        # (that barrier, of every thread of the CTA, orders the reads first)
        write = "    st.shared.b32 [%r30+1032], %r1;\n"
        for late in ("    barrier.sync 3, 32;\n", "    st.shared.b32 [%r30+2048], %r1;\n",
                     write):  # fmt: skip
            with self.subTest(late):
                self.assertEqual(run(WS.format(late=late), threads=256).refusals, [])
        # ... with the exchange after the default's first fork barrier too, it may race
        after = WS.replace("    st.shared.b32 [%r51+1024], %r52;\n",
                           "    barrier.sync 1;\n    st.shared.b32 [%r51+1024], %r52;\n").replace(
            "    barrier.sync 1;\n    barrier.sync 1;\n    bra.uni $RET;",
            "    barrier.sync 1;\n    bra.uni $RET;")  # fmt: skip
        self.assertEqual(run(after.format(late=""), threads=256).refusals, [])
        self.assertIn(REFUSED, refusal(run(after.format(late=write), threads=256)))
        # ... stored again after the second fork barrier, the read sees that store, which
        # overwrites the write (and the default's own store of the bytes before it)
        again = WS.replace("    st.shared.b32 [%r51+1024], %r52;\n",
                           "    barrier.sync 1;\n    st.shared.b32 [%r51+1024], %r1;\n"
                           "    barrier.sync 1;\n    st.shared.b32 [%r51+1024], %r52;\n").replace(
            "    barrier.sync 1;\n    barrier.sync 1;\n    bra.uni $RET;", "    bra.uni $RET;")  # fmt: skip
        self.assertEqual(run(again.format(late=write), threads=256).refusals, [])

    def test_write_in_a_branch_on_data(self) -> None:
        # partition1's write of the exchanged bytes in a branch on data (a float load), which
        # the translation tries as one path (xchg.trial_writes): it races the default's
        # exchange made between the same fork barriers (1 and 2) ...
        branch = ("    ld.global.f32 %f1, [%rd1];\n    setp.lt.f32 %p7, %f1, 0f3F800000;\n"
                  "    @%p7 bra $SKW;\n    red.shared.add.u32 [%r30+1032], 1;\n$SKW:\n")  # fmt: skip
        after = WS.replace("    st.shared.b32 [%r51+1024], %r52;\n",
                           "    barrier.sync 1;\n    st.shared.b32 [%r51+1024], %r52;\n").replace(
            "    barrier.sync 1;\n    barrier.sync 1;\n    bra.uni $RET;",
            "    barrier.sync 1;\n    bra.uni $RET;")  # fmt: skip
        self.assertIn("may touch byte 1032",
                      refusal(run(after.format(late=branch), threads=256, floats=("x",))))  # fmt: skip
        # ... but not the default's exchange before fork barrier 1 (it orders the reads
        # before the write)
        f = run(WS.format(late=branch), threads=256, floats=("x",))
        self.assertEqual((f.refusals, kir_errors(f)), ([], []))


if __name__ == "__main__":
    unittest.main()
