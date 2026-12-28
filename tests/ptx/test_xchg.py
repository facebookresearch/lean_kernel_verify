# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Tests of the shared-memory exchanges within a role (frontend/ptx/xchg.py, its hooks in
interp.py, translate.py's retry; frontend_ptx.md "Exchanges"), through translate().

    python3 -I tests/ptx/test_xchg.py      (or the buck target :test_xchg)

Values (fixtures evaluate()): a layout conversion (each thread stores meta[tid], reads its
neighbour's after a barrier: a thread table), a broadcast (thread 0 stores a byte of a
uniform predicate, everyone branches on it: one value), a cross-warp reduction (each
warp's lane 0 stores its warp's sum; two threads load the partials into a register no
other thread set, a shuffle adds them, thread 0 stores the total: the undefined lanes
never matter), two threads storing one value in two orders of an add (known), the same
store in both arms of a uniform `if` (known), a store, a barrier and a load in each trip of
a loop, vector stores read back through a wider vector load. Refusals (the first
translation's refusal kept, with why the exchanges did not carry it): no barrier between
another thread's store and the load, a barrier of fewer threads than the role or under a
lane condition, a write-after-read race in one barrier interval and across a loop's back
edge, two threads storing different values, different stores in the two arms of an `if`, a
store before a loop read in it, a value set on some threads only that reaches an address, an
asynchronous write (cp.async) or an mbarrier object over the exchanged bytes. The retry:
translate() without the policy key translates such a variant again with exchanges; with
`exchanges` False it keeps the refusal. A CuTe role split by warps (Splits): a part replays
the whole role's loads before the split and takes over its elements at the split point;
a branch tried as one role (Trials) makes only its arms' written bytes unknown.
"""

import json
import sys
import unittest
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import TYPE_CHECKING

if __package__ in (None, ""):
    sys.dont_write_bytecode = True
    _root = ModuleType("lkv_root")
    _root.__path__ = [str(Path(__file__).resolve().parents[2])]
    sys.modules["lkv_root"] = _root
    __package__ = "lkv_root.tests.ptx"  # noqa: A001

from ...frontend.ptx import expr as E, interp, xchg  # noqa: E402
from .fixtures.kernels import evaluate, events, kir_errors, run  # noqa: E402

if TYPE_CHECKING:
    from ...frontend.ptx import translate as T

PRE = """
    mov.u32 %r1, %tid.x;
    ld.param.u64 %rd1, [k_param_0];
    ld.param.u64 %rd2, [k_param_1];
    mov.u32 %r30, smem;
"""
# meta[tid] into %r2
LOAD = """
    mul.wide.u32 %rd3, %r1, 4;
    add.s64 %rd4, %rd2, %rd3;
    ld.global.b32 %r2, [%rd4];
"""
# x[%r9] = tid
SCATTER = """
    mul.wide.s32 %rd5, %r9, 4;
    add.s64 %rd6, %rd1, %rd5;
    st.global.b32 [%rd6], %r1;
    ret;
"""
# smem[tid] = %r2; {barrier}; %r9 = smem[(tid + 1) % 64]
CONVERT = """
    shl.b32 %r3, %r1, 2;
    add.s32 %r4, %r30, %r3;
    st.shared.b32 [%r4], %r2;
{barrier}
    add.s32 %r5, %r1, 1;
    and.b32 %r6, %r5, 63;
    shl.b32 %r7, %r6, 2;
    add.s32 %r8, %r30, %r7;
    ld.shared.b32 %r9, [%r8];
"""
META = [(7 * n) % 64 for n in range(64)]
NOT_CARRIED = "translated again with shared-memory exchanges"


def go(body: str, threads: int = 64, **pol: object) -> "T.Facts":
    return run(PRE + body, ptrs=("x", "meta"), threads=threads, **pol)


def stores(f: "T.Facts", meta: list[int] = META, n: int = 1) -> list:
    """{thread order index: [offsets]} of the role's gstores, in trace order."""
    return [
        t[2] for t in evaluate(f, {"n": n}, metadata={"meta": meta}) if t[0] == "gstore"
    ]


def flat(offsets: list) -> list:
    return [o for x in offsets for o in x]


class Values(unittest.TestCase):
    def check(self, f: "T.Facts", want: list, **kw) -> None:
        self.assertEqual(f.refusals, [])
        self.assertEqual(kir_errors(f), [])
        self.assertEqual(sorted(flat(stores(f, **kw))), sorted(want))

    def test_layout_conversion(self) -> None:
        f = go(LOAD + CONVERT.format(barrier="    bar.sync 0;") + SCATTER)
        self.check(f, [META[(t + 1) % 64] for t in range(64)])
        f = go(LOAD + CONVERT.format(barrier="    barrier.sync 2, 64;") + SCATTER)
        self.check(f, [META[(t + 1) % 64] for t in range(64)])

    def test_broadcast_of_a_byte(self) -> None:
        body = (
            """
    ld.global.b32 %r2, [%rd2];
    setp.eq.s32 %p1, %r2, 3;
    selp.u16 %rs1, 1, 0, %p1;
    setp.eq.s32 %p2, %r1, 0;
    @%p2 st.shared.b8 [%r30+4], %rs1;
    bar.sync 0;
    ld.shared.u8 %rs2, [%r30+4];
    setp.ne.s16 %p3, %rs2, 0;
    @!%p3 bra $DONE;
    mov.u32 %r9, 5;
"""
            + SCATTER.replace("    ret;\n", "")
            + """
$DONE:
    ret;
"""
        )
        f = go(body)
        self.assertEqual(f.refusals, [])
        self.assertEqual(kir_errors(f), [])
        # one KIR `if` on the uniform flag (no per-thread value)
        self.assertEqual(flat(stores(f, meta=[3])), [5] * 64)
        self.assertEqual(stores(f, meta=[4]), [])

    def test_cross_warp_reduction(self) -> None:
        body = (
            LOAD
            + """
    and.b32 %r10, %r1, 31;
    shr.u32 %r11, %r1, 5;
    redux.sync.add.s32 %r3, %r2, -1;
    shl.b32 %r12, %r11, 2;
    add.s32 %r13, %r30, %r12;
    setp.eq.s32 %p1, %r10, 0;
    @%p1 st.shared.b32 [%r13], %r3;
    bar.sync 0;
    setp.lt.u32 %p2, %r1, 2;
    shl.b32 %r14, %r1, 2;
    add.s32 %r15, %r30, %r14;
    @%p2 ld.shared.b32 %r4, [%r15];
    shfl.sync.bfly.b32 %r5, %r4, 1, 31, -1;
    add.s32 %r6, %r5, %r4;
    setp.eq.s32 %p3, %r1, 0;
    @%p3 st.shared.b32 [%r30], %r6;
    bar.sync 0;
    ld.shared.b32 %r9, [%r30];
"""
            + SCATTER
        )
        f = go(body)
        self.check(f, [sum(META)] * 64)

    def test_reduction_in_one_warp(self) -> None:
        # lanes 0 and 1 hold the partials (lane tables: a lane's value that reads the
        # register's undefined lanes is undefined, never bound), thread 0 the total
        body = (
            LOAD
            + """
    and.b32 %r10, %r1, 31;
    setp.lt.u32 %p2, %r10, 2;
    shl.b32 %r14, %r10, 2;
    add.s32 %r15, %r30, %r14;
    @%p2 st.shared.b32 [%r15], %r2;
    bar.sync 0;
    @%p2 ld.shared.b32 %r4, [%r15];
    shfl.sync.bfly.b32 %r5, %r4, 1, 31, -1;
    add.s32 %r6, %r5, %r4;
    setp.eq.s32 %p3, %r1, 0;
    @%p3 st.shared.b32 [%r30+8], %r6;
    bar.sync 0;
    ld.shared.b32 %r9, [%r30+8];
"""
            + SCATTER
        )
        self.check(go(body, threads=32), [META[0] + META[1]] * 32)

    def test_cross_warp_reduction_in_a_loop(self) -> None:
        # the partials' register, set on two threads only, is carried by the loop
        body = (
            LOAD
            + """
    and.b32 %r10, %r1, 31;
    shr.u32 %r11, %r1, 5;
    shl.b32 %r12, %r11, 2;
    add.s32 %r13, %r30, %r12;
    setp.eq.s32 %p1, %r10, 0;
    setp.lt.u32 %p2, %r1, 2;
    shl.b32 %r14, %r1, 2;
    add.s32 %r15, %r30, %r14;
    setp.eq.s32 %p3, %r1, 0;
    mov.u32 %r40, 0;
$L:
    add.s32 %r16, %r2, %r40;
    redux.sync.add.s32 %r3, %r16, -1;
    bar.sync 0;
    @%p1 st.shared.b32 [%r13], %r3;
    bar.sync 0;
    @%p2 ld.shared.b32 %r4, [%r15];
    shfl.sync.bfly.b32 %r5, %r4, 1, 31, -1;
    add.s32 %r6, %r5, %r4;
    bar.sync 0;
    @%p3 st.shared.b32 [%r30], %r6;
    bar.sync 0;
    ld.shared.b32 %r9, [%r30];
    mul.wide.s32 %rd5, %r9, 4;
    add.s64 %rd6, %rd1, %rd5;
    st.global.b32 [%rd6], %r1;
    add.s32 %r40, %r40, 1;
    setp.lt.s32 %p9, %r40, 2;
    @%p9 bra $L;
    ret;
"""
        )
        f = go(body)
        self.check(f, [sum(META)] * 64 + [sum(META) + 64] * 64)

    def test_one_value_in_two_orders(self) -> None:
        # threads 0 and 1 both store meta[0] + meta[1], as a + b and as b + a
        body = (
            """
    ld.global.b32 %r2, [%rd2];
    ld.global.b32 %r3, [%rd2+4];
    setp.eq.s32 %p1, %r1, 0;
    selp.b32 %r4, %r2, %r3, %p1;
    selp.b32 %r5, %r3, %r2, %p1;
    add.s32 %r6, %r4, %r5;
    setp.lt.u32 %p2, %r1, 2;
    @%p2 st.shared.b32 [%r30], %r6;
    bar.sync 0;
    ld.shared.b32 %r9, [%r30];
"""
            + SCATTER
        )
        self.check(go(body), [META[0] + META[1]] * 64)

    def test_same_store_in_both_arms(self) -> None:
        body = (
            LOAD
            + """
    ld.param.b32 %r20, [k_param_2];
    shl.b32 %r3, %r1, 2;
    add.s32 %r4, %r30, %r3;
    setp.gt.s32 %p1, %r20, 0;
    @%p1 bra $T;
    st.shared.b32 [%r4], %r2;
    bra.uni $J;
$T:
    st.shared.b32 [%r4], %r2;
$J:
    bar.sync 0;
"""
            + CONVERT.split("{barrier}")[1]
            + SCATTER
        )
        f = go(body, scalars=("n",))
        self.check(f, [META[(t + 1) % 64] for t in range(64)])

    def test_exchange_in_each_trip(self) -> None:
        body = (
            LOAD
            + """
    mov.u32 %r40, 0;
$L:
    add.s32 %r2, %r2, %r40;
    bar.sync 0;
"""
            + CONVERT.format(barrier="    bar.sync 0;")
            + """
    mul.wide.s32 %rd5, %r9, 4;
    add.s64 %rd6, %rd1, %rd5;
    st.global.b32 [%rd6], %r1;
    add.s32 %r40, %r40, 1;
    setp.lt.s32 %p9, %r40, 2;
    @%p9 bra $L;
    ret;
"""
        )
        f = go(body)
        self.assertEqual(f.refusals, [])
        self.assertEqual(kir_errors(f), [])
        # trip 0 stores at meta[t + 1], trip 1 at meta[t + 1] + 0 + 1 (r2 += 0, then 1)
        want = [META[(t + 1) % 64] for t in range(64)]
        want += [META[(t + 1) % 64] + 1 for t in range(64)]
        self.assertEqual(sorted(flat(stores(f))), sorted(want))

    def test_vector_store_and_wider_load(self) -> None:
        # each thread stores meta[tid] and 2 * meta[tid] as a v2; tid reads back the v4 of
        # the 16 bytes starting at its own pair (an even thread: its pair and the next)
        body = (
            LOAD
            + """
    shl.b32 %r21, %r2, 1;
    shl.b32 %r3, %r1, 3;
    add.s32 %r4, %r30, %r3;
    st.shared.v2.b32 [%r4], {%r2, %r21};
    bar.sync 0;
    and.b32 %r5, %r1, 62;
    shl.b32 %r6, %r5, 3;
    add.s32 %r7, %r30, %r6;
    ld.shared.v4.b32 {%r22, %r23, %r24, %r9}, [%r7];
"""
            + SCATTER
        )
        self.check(go(body), [2 * META[(t & 62) + 1] for t in range(64)])

    def test_elements_of_other_widths(self) -> None:
        # halves stored as a v2.b16 read back as one b32; a b32 read back as its halves
        body = (
            LOAD
            + """
    cvt.u16.u32 %rs1, %r2;
    shr.u32 %r16, %r2, 16;
    cvt.u16.u32 %rs2, %r16;
    shl.b32 %r3, %r1, 2;
    add.s32 %r4, %r30, %r3;
    st.shared.v2.b16 [%r4], {%rs1, %rs2};
    bar.sync 0;
    add.s32 %r5, %r1, 1;
    and.b32 %r6, %r5, 63;
    shl.b32 %r7, %r6, 2;
    add.s32 %r8, %r30, %r7;
    ld.shared.b32 %r9, [%r8];
"""
            + SCATTER
        )
        self.check(go(body), [META[(t + 1) % 64] for t in range(64)])
        body = (
            LOAD
            + CONVERT.split("{barrier}")[0]
            + """
    bar.sync 0;
    add.s32 %r5, %r1, 1;
    and.b32 %r6, %r5, 63;
    shl.b32 %r7, %r6, 2;
    add.s32 %r8, %r30, %r7;
    ld.shared.u16 %rs3, [%r8];
    ld.shared.u16 %rs4, [%r8+2];
    cvt.u32.u16 %r17, %rs3;
    cvt.u32.u16 %r18, %rs4;
    shl.b32 %r19, %r18, 16;
    or.b32 %r9, %r17, %r19;
"""
            + SCATTER
        )
        self.check(go(body), [META[(t + 1) % 64] for t in range(64)])


# smem word tid = meta[tid]; bar.sync; ldmatrix .m8n8.{num} with the row address of lane r
# smem + 16 * ((r + 1) % 8) + 128 * (r / 8 % 2) + 256 * (warp % 2): lane l of warp w gets
# in destination j the word 64 (w % 2) + 32 (j % 2) + 4 ((l / 4 + 1) % 8) + l % 4 (row
# l / 4 of matrix j, addressed by lane 8 j + l / 4)
MATRIX = """
    shl.b32 %r3, %r1, 2;
    add.s32 %r4, %r30, %r3;
    st.shared.b32 [%r4], %r2;
    bar.sync 0;
    and.b32 %r10, %r1, 31;
    shr.u32 %r11, %r1, 5;
    and.b32 %r25, %r11, 1;
    add.s32 %r12, %r10, 1;
    and.b32 %r13, %r12, 7;
    shl.b32 %r14, %r13, 4;
    shr.u32 %r15, %r10, 3;
    and.b32 %r16, %r15, 1;
    shl.b32 %r17, %r16, 7;
    add.s32 %r18, %r14, %r17;
    shl.b32 %r19, %r25, 8;
    add.s32 %r20, %r18, %r19;
    add.s32 %r21, %r30, %r20{off};
    {pred}ldmatrix.sync.aligned.m8n8.{num}.shared.b16 {dst}, [%r21];
"""


def matrix_word(t: int, j: int) -> int:
    w, ln = divmod(t, 32)
    return 64 * (w % 2) + 32 * (j % 2) + 4 * ((ln // 4 + 1) % 8) + ln % 4


def matrix(num: str = "x1", dst: str = "{%r9}", off: str = "", pred: str = "") -> str:
    return MATRIX.format(num=num, dst=dst, off=off, pred=pred)


class Matrices(unittest.TestCase):
    # ldmatrix reads of exchanged words (xchg.load_matrix): lane l of each warp receives
    # word l % 4 of the row lane 8 j + l / 4 addresses, for each matrix j
    def test_rows_of_other_lanes(self) -> None:
        meta = [(5 * n + 3) % 128 for n in range(128)]
        f = go(LOAD + matrix() + SCATTER, threads=128)
        self.assertEqual(f.refusals, [])
        self.assertEqual(kir_errors(f), [])
        got = sorted(flat(stores(f, meta=meta)))
        self.assertEqual(got, sorted(meta[matrix_word(t, 0)] for t in range(128)))

    def test_two_and_four_matrices(self) -> None:
        meta = [(5 * n + 3) % 128 for n in range(128)]
        for num, regs in (("x2", 2), ("x4", 4)):
            dst = "{" + ", ".join(f"%r{40 + j}" for j in range(regs)) + "}"
            last = f"%r{40 + regs - 1}"
            f = go(LOAD + matrix(num, dst) + f"    mov.b32 %r9, {last};\n" + SCATTER,
                   threads=128)  # fmt: skip
            self.assertEqual(f.refusals, [], num)
            got = sorted(flat(stores(f, meta=meta)))
            want = sorted(meta[matrix_word(t, regs - 1)] for t in range(128))
            self.assertEqual(got, want, num)

    def test_refusals(self) -> None:
        # transposed (no exchange read in the kernel: no retry), some lanes of a warp only,
        # a row address off 16 bytes, a write of a read word by another thread before a
        # barrier: data, as before
        for body, why in (
            (matrix().replace(".m8n8.x1.", ".m8n8.x1.trans."), "data value from ldmatrix"),
            (matrix(pred="@%p9 ").replace(
                "    bar.sync 0;", "    bar.sync 0;\n    mov.b32 %r9, 0;\n    setp.lt.u32 %p9, %r1, 16;"),
             NOT_CARRIED),
            (matrix(off=", 4").replace("add.s32 %r21, %r30, %r20, 4;",
                                       "add.s32 %r22, %r30, %r20;\n    add.s32 %r21, %r22, 4;"),
             NOT_CARRIED),
            (matrix() + "    st.shared.b32 [%r30+4], %r2;\n", "may race a read by another thread"),
        ):  # fmt: skip
            f = go(LOAD + body + SCATTER, threads=128)
            self.assertEqual(len(f.refusals), 1, (body, f.refusals))
            self.assertIn(why, f.refusals[0]["msg"])


class Refusals(unittest.TestCase):
    def refused(
        self, body: str, why: str = NOT_CARRIED, threads: int = 64, **pol: object
    ) -> str:
        f = go(body, threads=threads, **pol)
        self.assertEqual(len(f.refusals), 1, f.refusals)
        msg = f.refusals[0]["msg"]
        self.assertIn("(slice soundness)", msg)
        self.assertIn(why, msg)
        return msg

    def test_no_barrier(self) -> None:
        self.refused(LOAD + CONVERT.format(barrier="") + SCATTER)

    def test_barrier_of_fewer_threads(self) -> None:
        self.refused(LOAD + CONVERT.format(barrier="    bar.sync 1, 32;") + SCATTER)

    def test_strong_load(self) -> None:
        # a volatile load of the exchanged element is data (a weak one beside it makes the
        # retry run)
        convert = CONVERT.format(barrier="    bar.sync 0;").replace(
            "ld.shared.b32 %r9, [%r8];",
            "ld.shared.b32 %r10, [%r4];\n    ld.volatile.shared.b32 %r9, [%r8];",
        )
        self.refused(LOAD + convert + SCATTER)
        weak = convert.replace("ld.volatile.shared.b32", "ld.shared.b32")
        self.assertEqual(go(LOAD + weak + SCATTER).refusals, [])

    def test_barrier_id_no_constant(self) -> None:
        # (the id a parameter: which barrier it is, and who else uses it, is not known)
        barrier = "    ld.param.b32 %r20, [k_param_2];\n    bar.sync %r20;"
        self.refused(LOAD + CONVERT.format(barrier=barrier) + SCATTER)

    def test_barrier_of_one_warp(self) -> None:
        # (a condition uniform in each warp: bar.sync is .aligned)
        barrier = """
    setp.lt.u32 %p7, %r1, 32;
    @!%p7 bra $C;
    bar.sync 0;
$C:"""
        self.refused(LOAD + CONVERT.format(barrier=barrier) + SCATTER)

    def test_write_after_read_race(self) -> None:
        body = (LOAD + CONVERT.format(barrier="    bar.sync 0;")
                + "    st.shared.b32 [%r4], %r9;\n" + SCATTER)  # fmt: skip
        self.refused(body, "may race a read by another thread")

    def test_stmatrix_rows(self) -> None:
        # after the reads, one interval: a stmatrix writes the 16-byte rows its lanes 0-7
        # address (the other lanes' addresses, inside the exchanged bytes, are ignored);
        # rows over the exchanged bytes race the reads
        def body(row: int) -> str:
            return (LOAD + CONVERT.format(barrier="    bar.sync 0;") + f"""
    and.b32 %r20, %r1, 31;
    setp.lt.u32 %p6, %r20, 8;
    shl.b32 %r21, %r20, 4;
    add.s32 %r22, %r21, {row};
    selp.b32 %r23, %r22, 0, %p6;
    add.s32 %r24, %r30, %r23;
    mov.b32 %r25, 0;
    stmatrix.sync.aligned.m8n8.x1.shared.b16 [%r24], {{%r25}};
""" + SCATTER)  # fmt: skip

        f = go(body(1024))
        self.assertEqual(f.refusals, [])
        self.assertEqual(
            sorted(flat(stores(f))), sorted(META[(t + 1) % 64] for t in range(64))
        )
        self.refused(body(0), "may race a read by another thread")

    def test_race_with_the_previous_trip(self) -> None:
        # no barrier between a trip's read and the next trip's store
        body = (
            LOAD
            + """
    mov.u32 %r40, 0;
$L:
"""
            + CONVERT.format(barrier="    bar.sync 0;")
            + """
    mul.wide.s32 %rd5, %r9, 4;
    add.s64 %rd6, %rd1, %rd5;
    st.global.b32 [%rd6], %r1;
    add.s32 %r40, %r40, 1;
    setp.lt.s32 %p9, %r40, 2;
    @%p9 bra $L;
    ret;
"""
        )
        self.refused(body, "a read of the previous trip")

    def test_two_values_in_one_interval(self) -> None:
        body = (
            """
    setp.lt.u32 %p2, %r1, 2;
    @%p2 st.shared.b32 [%r30], %r1;
    bar.sync 0;
    ld.shared.b32 %r9, [%r30];
"""
            + SCATTER
        )
        self.refused(body)

    def test_different_stores_in_the_arms(self) -> None:
        body = (
            LOAD
            + """
    ld.param.b32 %r20, [k_param_2];
    shl.b32 %r3, %r1, 2;
    add.s32 %r4, %r30, %r3;
    setp.gt.s32 %p1, %r20, 0;
    @%p1 bra $T;
    st.shared.b32 [%r4], %r2;
    bra.uni $J;
$T:
    st.shared.b32 [%r4], %r1;
$J:
    bar.sync 0;
"""
            + CONVERT.split("{barrier}")[1]
            + SCATTER
        )
        self.refused(body)

    def test_store_before_the_loop(self) -> None:
        body = (
            LOAD
            + CONVERT.split("{barrier}")[0]
            + """
    bar.sync 0;
    mov.u32 %r40, 0;
$L:
"""
            + CONVERT.split("{barrier}")[1]
            + """
    mul.wide.s32 %rd5, %r9, 4;
    add.s64 %rd6, %rd1, %rd5;
    st.global.b32 [%rd6], %r1;
    add.s32 %r40, %r40, 1;
    setp.lt.s32 %p9, %r40, 2;
    @%p9 bra $L;
    ret;
"""
        )
        self.refused(body)

    def test_value_set_on_some_threads(self) -> None:
        # threads 0 and 1 load the partials; every thread stores through the register
        body = (
            LOAD
            + """
    st.shared.b32 [%r30], %r2;
    bar.sync 0;
    setp.lt.u32 %p2, %r1, 2;
    @%p2 ld.shared.b32 %r9, [%r30];
"""
            + SCATTER
        )
        msg = self.refused(body)
        self.assertNotIn("Undefined", msg)

    def test_asynchronous_write_of_the_bytes(self) -> None:
        # a cp.async of floating-point data (xchg.cp_async does not follow it): issued
        # before a barrier and never waited for, it is in flight at the store, which races
        # it (xchg._copy_in_flight: the byte unknown); in the stores' interval it makes the
        # byte unknown; after the reads it races them
        cp = "    cp.async.ca.shared.global [%r30+8], [%rd1], 4;\n"
        convert = CONVERT.format(barrier="    bar.sync 0;")
        self.refused(cp + "    bar.sync 0;\n" + LOAD + convert + SCATTER,
                     "data value from ld.shared", floats=("x",))  # fmt: skip
        self.refused(cp + LOAD + convert + SCATTER, floats=("x",))
        self.refused(LOAD + convert + cp + SCATTER, "may race a read by another thread",
                     floats=("x",))  # fmt: skip
        # one of integer elements is followed (cp_async): in flight, no wait, when another
        # thread stores byte 8 (either may land last), the byte is unknown; after the reads
        # it races them
        self.refused(cp + "    bar.sync 0;\n" + LOAD + convert + SCATTER)
        self.refused(LOAD + convert + cp + SCATTER, "may race a read by another thread")

    def test_mbarrier_array_over_the_bytes(self) -> None:
        init = """
    setp.eq.s32 %p8, %r1, 0;
    @%p8 mbarrier.init.shared::cta.b64 [%r30+16], 1;
    bar.sync 0;
"""
        self.refused(init + LOAD + CONVERT.format(barrier="    bar.sync 0;") + SCATTER,
                     "lies in an mbarrier array")  # fmt: skip

    def test_race_on_a_read_without_a_value(self) -> None:
        # a byte no exchange gives a value (never written) read by every thread, then
        # written by thread 0 or 1 before a barrier: the read has no value a write could
        # make wrong, so it races nothing (thread 1's write follows other threads' reads);
        # a read with a value does (test_write_after_read_race)
        for who in (0, 1):
            body = (LOAD + CONVERT.format(barrier="    bar.sync 0;") + f"""
    ld.shared.b32 %r50, [%r30+512];
    setp.eq.s32 %p8, %r1, {who};
    @%p8 st.shared.b32 [%r30+512], %r1;
""" + SCATTER)  # fmt: skip
            f = go(body)
            with self.subTest(who=who):
                self.assertEqual((f.refusals, kir_errors(f)), ([], []))
                self.assertEqual(
                    sorted(flat(stores(f))),
                    sorted(META[(t + 1) % 64] for t in range(64)),
                )

    def test_writes_of_the_previous_trip(self) -> None:
        # thread 0 writes a byte before a loop body's barrier, thread 1 after it: the next
        # trip's first write is not ordered with the previous trip's second, which matters
        # only where the body reads the byte with a value (thread 1 its own write: then the
        # next trip's write races that read), not otherwise
        loop = """
    setp.eq.s32 %p8, %r1, 0;
    setp.eq.s32 %p7, %r1, 1;
    mov.u32 %r40, 0;
$L:
    @%p8 st.shared.b32 [%r30+512], %r1;
    bar.sync 0;
    @%p7 st.shared.b32 [%r30+512], %r1;
READ
    add.s32 %r40, %r40, 1;
    setp.lt.s32 %p9, %r40, 2;
    @%p9 bra $L;
"""
        conv = LOAD + CONVERT.format(barrier="    bar.sync 0;")
        f = go(conv + loop.replace("READ", "") + SCATTER)
        self.assertEqual((f.refusals, kir_errors(f)), ([], []))
        read = """    @%p7 ld.shared.b32 %r51, [%r30+512];
    mul.wide.s32 %rd9, %r51, 4;
    add.s64 %rd10, %rd1, %rd9;
    @%p7 st.global.b32 [%rd10], %r1;"""
        self.refused(
            conv + loop.replace("READ", read) + SCATTER, "of the previous trip"
        )
        # the head writes of several threads (threads 0 and 1 before the barrier): thread
        # 0's next-trip write races thread 1's read of its own write after the barrier
        both = loop.replace("    @%p8 st.shared.b32 [%r30+512], %r1;\n    bar.sync 0;",
                            "    @%p8 st.shared.b32 [%r30+512], %r1;\n"
                            "    @%p7 st.shared.b32 [%r30+512], %r1;\n    bar.sync 0;")  # fmt: skip
        self.refused(
            conv + both.replace("READ", read) + SCATTER, "of the previous trip"
        )


# thread 0 broadcasts meta[0] (smem + 4); {split}; a barrier; every thread stores x[meta[0]
# + tid] (the CuTe policy: a branch on the warp splits the role, or is tried as one role
# where its arms set registers only, Translator._inert)
BCAST = (
    """
    ld.global.b32 %r2, [%rd2];
    setp.ne.s32 %p2, %r1, 0;
    @%p2 bra $S;
    st.shared.b32 [%r30+4], %r2;
$S:
{split}
    bar.sync 0;
    ld.shared.b32 %r9, [%r30+4];
    add.s32 %r9, %r9, %r1;
"""
    + SCATTER
)


def cute(body: str, threads: int = 64) -> "T.Facts":
    return run(PRE + body, "cute", ptrs=("x", "meta"), threads=threads)


def role_stores(f: "T.Facts", meta0: int = 100) -> dict:
    """{role: sorted gstore offsets} on meta = [meta0]."""
    out = {}
    for k, r in enumerate(f.roles):
        trace = evaluate(f, {"n": 1}, metadata={"meta": [meta0]}, role=k)
        out[r["name"]] = sorted(o for t in trace if t[0] == "gstore" for o in t[2])
    return out


class Trials(unittest.TestCase):
    def test_writes_of_a_tried_branch(self) -> None:
        # warp 1 alone writes smem + 64 under a branch on the warp whose arms set registers
        # only (one role): only those bytes are unknown, the broadcast is carried; a write
        # of the broadcast's bytes, or at an address of no known bytes, there is not
        branch = """
    shr.u32 %r10, %r1, 5;
    setp.ne.s32 %p4, %r10, 1;
    @%p4 bra $J;
    WRITE
$J:"""
        for write, ok in (("st.shared.b32 [%r30+64], %r1;", True),
                          ("st.shared.b32 [%r30+4], %r1;", False),
                          ("ld.global.b32 %r12, [%rd2+4];\n    add.s32 %r13, %r30, %r12;\n"
                           "    st.shared.b32 [%r13], %r1;", False)):  # fmt: skip
            f = cute(BCAST.format(split=branch.replace("WRITE", write)))
            with self.subTest(write=write):
                if ok:
                    self.assertEqual((f.refusals, kir_errors(f)), ([], []))
                    self.assertEqual([r["name"] for r in f.roles], ["warps0_1"])
                    self.assertEqual(
                        role_stores(f), {"warps0_1": [100 + t for t in range(64)]}
                    )
                else:
                    self.assertIn(NOT_CARRIED, f.refusals[0]["msg"])
                    self.assertIn("data value from ld.shared.b32", f.refusals[0]["msg"])


class Splits(unittest.TestCase):
    """A role split by warps (CuTe): each part translates from the top, without the other
    parts' threads; it takes the values the whole role read before the split (a replayed
    load) and the elements it knew at the split point (taken over: ordered by a barrier
    of the role or the CTA afterwards)."""

    BRANCH = """
    shr.u32 %r10, %r1, 5;
    setp.ne.s32 %p4, %r10, 0;
    @%p4 bra $W1;
    mul.wide.u32 %rd5, %r1, 4;
    add.s64 %rd6, %rd1, %rd5;
    st.global.b32 [%rd6], %r1;
<W0>
    bra.uni $END;
$W1:
<W1>
$END:
    ret;
"""

    def split(self, w0: str = "", w1: str = "") -> str:
        return self.BRANCH.replace("<W0>", w0).replace("<W1>", w1)

    def test_load_before_the_split(self) -> None:
        # the broadcast read before the warps split: warp 1's part replays the load
        body = BCAST.format(split="").replace(SCATTER, "") + self.split(
            w1=SCATTER.replace("    ret;\n", ""))  # fmt: skip
        f = cute(body)
        self.assertEqual((f.refusals, kir_errors(f)), ([], []))
        self.assertEqual(role_stores(f), {"warps0_0": list(range(32)),
                                          "warps1_1": [100 + t for t in range(32, 64)]})  # fmt: skip
        # a replayed read races a later write of its bytes by another thread of the part
        racing = body.replace("$W1:\n", "$W1:\n    setp.eq.s32 %p6, %r1, 32;\n"
                              "    @%p6 st.shared.b32 [%r30+4], %r1;\n")  # fmt: skip
        self.assertIn("may race a read", cute(racing).refusals[0]["msg"])

    def test_split_at_an_instruction(self) -> None:
        # the warps split at a store through a base each warp selects (no branch, mem.py
        # _pick_bases), after thread 0's store and before the barrier: each part takes the
        # element over at that instruction (Translator.step: split_point)
        body = PRE.replace("    mov.u32 %r30", "    ld.param.u64 %rd7, [k_param_2];\n    mov.u32 %r30") + """
    ld.global.b32 %r2, [%rd2];
    setp.ne.s32 %p2, %r1, 0;
    @%p2 bra $S;
    st.shared.b32 [%r30+4], %r2;
$S:
    shr.u32 %r10, %r1, 5;
    setp.ne.s32 %p4, %r10, 0;
    selp.b64 %rd9, %rd7, %rd1, %p4;
    mul.wide.u32 %rd5, %r1, 4;
    add.s64 %rd8, %rd9, %rd5;
    st.global.b32 [%rd8+4096], %r1;
    bar.sync 0;
    ld.shared.b32 %r9, [%r30+4];
    add.s32 %r9, %r9, %r1;
""" + SCATTER  # fmt: skip
        f = run(body, "cute", ptrs=("x", "meta", "y"), threads=64)
        self.assertEqual((f.refusals, kir_errors(f)), ([], []))
        got = {}
        for k, r in enumerate(f.roles):
            trace = evaluate(f, {"n": 1}, metadata={"meta": [100]}, role=k)
            got[r["name"]] = sorted(o for t in trace if t[0] == "gstore" and t[1] == "x"
                                    for o in t[2] if o < 1024)  # fmt: skip
        self.assertEqual(got, {"warps0_0": list(range(100, 132)),
                               "warps1_1": list(range(132, 164))})  # fmt: skip

    def test_values_of_bindings_taken_over(self) -> None:
        # an element warp 0 wrote before the split holds a value the whole role bound (a
        # table entry of the first exchange: meta[t ^ 1]): warp 1's part takes it over with
        # the binding expanded (xchg._portable), not as the whole role's variable, which
        # names another binding in the part
        body = LOAD + """
    shl.b32 %r3, %r1, 2;
    add.s32 %r4, %r30, %r3;
    st.shared.b32 [%r4], %r2;
    bar.sync 0;
    xor.b32 %r5, %r1, 1;
    shl.b32 %r6, %r5, 2;
    add.s32 %r7, %r30, %r6;
    ld.shared.b32 %r8, [%r7];
    st.shared.b32 [%r4+256], %r8;
""" + self.split(w0="    bar.sync 0;\n", w1="""    bar.sync 0;
    ld.shared.b32 %r9, [%r4+128];
""" + SCATTER.replace("    ret;\n", ""))  # fmt: skip
        f = cute(body)
        self.assertEqual((f.refusals, kir_errors(f)), ([], []))
        meta = [100 + 3 * k for k in range(64)]
        trace = evaluate(f, {"n": 1}, metadata={"meta": meta}, role=1)
        self.assertEqual(f.roles[1]["name"], "warps1_1")
        self.assertEqual(sorted(o for t in trace if t[0] == "gstore" for o in t[2] if o < 32 or o >= 64),
                         [meta[k] for k in range(32)])  # fmt: skip

    def test_element_taken_over_at_the_split(self) -> None:
        # the warps split after thread 0's store, before the barrier: warp 1's part takes
        # the element over (written by a thread outside it), and its barrier orders it
        read = """
    BAR1
    ld.shared.b32 %r9, [%r30+4];
    add.s32 %r9, %r9, %r1;
""" + SCATTER.replace("    ret;\n", "")
        pre = BCAST.split("{split}")[0]
        for bar0, bar1, after0, ok in (
            ("bar.sync 0;", "bar.sync 0;", "", True),
            ("bar.sync 1, 64;", "bar.sync 1, 64;", "", True),  # (64: the CTA's threads)
            ("bar.sync 0;", "", "", False),  # (no barrier before the read)
            ("barrier.sync 1, 32;", "barrier.sync 2, 32;", "", False),  # (one warp each)
            ("st.shared.b32 [%r30+4], %r1;\n    bar.sync 0;", "bar.sync 0;", "", False),
            ("bar.sync 0;", "bar.sync 0;", "st.shared.b32 [%r30+4], %r1;", False),
        ):  # fmt: skip
            body = pre + self.split(
                w0=f"    {bar0}\n    {after0}", w1=read.replace("BAR1", bar1)
            )
            f = cute(body)
            with self.subTest(bar0=bar0, bar1=bar1, after0=after0):
                if ok:
                    self.assertEqual((f.refusals, kir_errors(f)), ([], []))
                    self.assertEqual(
                        role_stores(f)["warps1_1"], [100 + t for t in range(32, 64)]
                    )
                else:
                    self.assertEqual(len(f.refusals), 1)

    def test_nested_splits(self) -> None:
        # 4 warps split into warps 0-1 and 2-3, then warps 0-1 into 0 and 1, all after
        # thread 0's store and before the barrier: every part reads the broadcast
        body = (
            BCAST.split("{split}")[0]
            + """
    shr.u32 %r10, %r1, 5;
    setp.gt.u32 %p4, %r10, 1;
    @%p4 bra $HI;
    setp.ne.s32 %p5, %r10, 0;
    @%p5 bra $W1;
    bar.sync 0;
    bra.uni $END;
$W1:
    bar.sync 0;
    bra.uni $READ;
$HI:
    bar.sync 0;
$READ:
    ld.shared.b32 %r9, [%r30+4];
    add.s32 %r9, %r9, %r1;
"""
            + SCATTER.replace("    ret;\n", "")
            + """
$END:
    ret;
"""
        )
        f = cute(body, threads=128)
        self.assertEqual((f.refusals, kir_errors(f)), ([], []))
        got = role_stores(f)
        self.assertEqual(sorted(got), ["warps0_0", "warps1_1", "warps2_3"])
        self.assertEqual(got["warps1_1"], [100 + t for t in range(32, 64)])
        self.assertEqual(got["warps2_3"], [100 + t for t in range(64, 128)])


class Assumes(unittest.TestCase):
    def test_write_without_static_bytes(self) -> None:
        # after the reads, one interval: a store at smem + 4n (n a parameter) may meet the
        # read bytes [0, 256): assumed to miss them (the role stops where it meets them)
        body = (LOAD + CONVERT.format(barrier="    bar.sync 0;") + """
    ld.param.b32 %r20, [k_param_2];
    shl.b32 %r21, %r20, 2;
    add.s32 %r22, %r30, %r21;
    st.shared.b32 [%r22], %r1;
""" + SCATTER)  # fmt: skip
        f = go(body)
        self.assertEqual(f.refusals, [])
        self.assertEqual(kir_errors(f), [])
        miss = (
            "a shared write misses the bytes [0, 256) the role read through an exchange"
        )
        for n, met in ((64, False), (-1, False), (63, True), (0, True)):
            trace = evaluate(f, {"n": n}, metadata={"meta": META})
            self.assertEqual(any(t[0] == "assume" and t[1].startswith(miss) for t in trace),
                             met, n)  # fmt: skip

    def test_write_without_static_bytes_in_a_loop(self) -> None:
        # the same store in each trip of a loop without a barrier, after the reads: the
        # next trip's store follows the previous trip's reads too, which its assume covers
        loop = """
    ld.param.b32 %r20, [k_param_2];
    mov.u32 %r40, 0;
$L:
    add.s32 %r23, %r20, %r40;
    shl.b32 %r21, %r23, 2;
    add.s32 %r22, %r30, %r21;
    st.shared.b32 [%r22], %r1;
    add.s32 %r40, %r40, 1;
    setp.lt.s32 %p9, %r40, 2;
    @%p9 bra $L;
"""
        f = go(LOAD + CONVERT.format(barrier="    bar.sync 0;") + loop + SCATTER)
        self.assertEqual((f.refusals, kir_errors(f)), ([], []))
        miss = "a shared write misses the bytes [0, 256)"
        for n, met in (
            (64, False),
            (63, True),
            (-1, True),
            (-2, False),
        ):  # (-1: trip 1)
            trace = evaluate(f, {"n": n}, metadata={"meta": META})
            self.assertEqual(any(t[0] == "assume" and t[1].startswith(miss) for t in trace),
                             met, n)  # fmt: skip
        self.assertEqual(
            sorted(flat(stores(f, n=64))), sorted(META[(t + 1) % 64] for t in range(64))
        )


# Relays (module doc of xchg.py, frontend_ptx.md "Exchanges"): a Triton direct dispatch
# (8 warps: the default 0-3, partition0 = warp 6, partition1 = warp 7, padding 4-5, as
# test_exchange.py's) under the P1 translation, which splits the default where thread 0
# alone arrives on an mbarrier (warp 0 | warps 1-3). Thread 0 stores a byte of a uniform
# flag (n == 3), the default's barrier 2 (count 128, its threads), every thread reads the
# byte and branches on it around its barrier 3 (an event the translation needs exact);
# partition1 runs `{late}` before its second fork barrier.
RWS = """
    mov.u32 %r1, %tid.x;
    shr.u32 %r2, %r1, 5;
    shfl.sync.idx.b32 %r3, %r2, 0, 31, -1;
    ld.param.u64 %rd1, [k_param_0];
    ld.param.b32 %r20, [k_param_1];
    mov.u32 %r30, smem;
    setp.eq.s32 %p12, %r1, 0;
    setp.eq.s32 %p11, %r3, 0;
    setp.eq.s32 %p5, %r1, 64;
    setp.lt.u32 %p1, %r3, 4;
    @!%p1 bra $HDR;
    @%p12 mbarrier.init.shared::cta.b64 [%r30], 1;
    mov.b32 %r9, 512;
    @%p11 tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%r30+16], %r9;
    @%p12 mbarrier.arrive.shared::cta.b64 %rd9, [%r30];
    setp.eq.s32 %p6, %r20, 3;
    selp.u16 %rs1, 1, 0, %p6;
{ticket}    barrier.sync 1;
    barrier.sync 1;
    bra.uni $RET;
$HDR:
    barrier.sync 1;
    setp.gt.u32 %p2, %r3, 6;
    @!%p2 bra $L2;
    setmaxnreg.dec.sync.aligned.u32 24;
{late}    barrier.sync 1;
    bra.uni $RET;
$L2:
    setp.eq.b32 %p3, %r3, 6;
    @!%p3 bra $PAD;
    setmaxnreg.dec.sync.aligned.u32 24;
    barrier.sync 1;
    bra.uni $RET;
$PAD:
    setmaxnreg.dec.sync.aligned.u32 24;
    barrier.sync 1;
$RET:
    ret;
"""
TICKET = """{early}
    @%p12 st.shared.b8 [%r30+64], %rs1;
{before}
    barrier.sync 2, 128;
    ld.shared.u8 %rs2, [%r30+64];
{after}
    setp.ne.s16 %p4, %rs2, 0;
    @!%p4 bra $NEXT;
    barrier.sync 3, 128;
$NEXT:
"""
W64 = "    @%p5 st.shared.b8 [%r30+64], %rs1;"  # thread 64 (warp 2) writes the byte
# thread 64 writes data into the byte (no value the exchanges know)
W64D = """    mov.u32 %r51, %clock;
    cvt.u16.u32 %rs5, %r51;
    @%p5 st.shared.b8 [%r30+64], %rs5;"""
# only warps 1-3 read the byte and branch on it (around their barrier 3); thread 0 stores
# `{again}` after the barrier
OTHERS = """
    @%p12 st.shared.b8 [%r30+64], %rs1;
    barrier.sync 2, 128;
{again}    @%p11 bra $SKIP;
    ld.shared.u8 %rs2, [%r30+64];
    setp.ne.s16 %p4, %rs2, 0;
    @!%p4 bra $SKIP;
    barrier.sync 3, 96;
$SKIP:
"""


def ticket(early: str = "", before: str = "", after: str = "") -> str:
    return TICKET.format(early=early, before=before, after=after)


def relay(
    body: str | None = None,
    late: str = "",
    exchanges: object = None,
    gsync: object = None,
    **parts: str,
) -> "T.Facts":
    pol = {
        k: v for k, v in (("exchanges", exchanges), ("gsync", gsync)) if v is not None
    }
    return run(RWS.format(ticket=body or ticket(**parts), late=late), p1=True, threads=256,
               **pol)  # fmt: skip


def relays(f: "T.Facts", ev: str) -> dict:
    return {r["name"]: [(e["chan"], e["ord"]) for e in events(f, ev, r["name"])]
            for r in f.roles if events(f, ev, r["name"])}  # fmt: skip


class Relays(unittest.TestCase):
    def test_ticket_broadcast_across_the_split(self) -> None:
        f = relay()
        self.assertEqual(f.refusals, [])
        self.assertEqual([(r["name"], r["warps"]) for r in f.roles][:2],
                         [("default_w0_0", 1), ("default_w1_3", 3)])  # fmt: skip
        one = {"e": "const", "w": 32, "v": 1}
        ((chan, ord_),) = relays(f, "rput")["default_w0_0"]
        self.assertTrue(chan.startswith("exchange smem+64 at PTX line "), chan)
        self.assertEqual(ord_, one)  # (the first instance of barrier 2)
        self.assertEqual(relays(f, "rget"), {"default_w1_3": [(chan, one)]})
        (put,) = events(f, "rput", "default_w0_0")
        self.assertIn(
            put["value"]["e"], ("select", "var")
        )  # (the flag n == 3, or its let)
        self.assertEqual(kir_errors(f), [])
        # also through the global-synchronization translation (translate.py
        # _translate_gsync), which keeps a refused translation's wanted relays
        self.assertEqual(relays(relay(gsync=True), "rget"), relays(f, "rget"))
        # without the exchanges the reading part's flag is data
        (r,) = relay(exchanges=False).refusals
        self.assertIn("reaches a branch condition", r["msg"])

    def test_counted_arrivals(self) -> None:
        # warps 1-3 arrive once more before: their read takes the slot of instance 2,
        # which no part puts (Lean: an unwritten slot, a limit where read; the gsync
        # fixture `relay`, input `unwritten`)
        f = relay(early="    @%p11 bra $X;\n    barrier.sync 2, 128;\n$X:")
        self.assertEqual(f.refusals, [])
        ((chan, put),) = relays(f, "rput")["default_w0_0"]
        self.assertEqual(
            relays(f, "rget"),
            {"default_w1_3": [(chan, {"e": "const", "w": 32, "v": 2})]},
        )
        self.assertEqual(put, {"e": "const", "w": 32, "v": 1})

    def test_relay_in_a_loop(self) -> None:
        # (a barrier ends each trip: the next trip's store follows this one's reads)
        body = ("    mov.u32 %r40, 0;\n$LOOP:\n" + ticket()
                + "    barrier.sync 2, 128;\n    add.s32 %r40, %r40, 1;\n"
                "    setp.lt.s32 %p9, %r40, %r20;\n    @%p9 bra $LOOP;\n")  # fmt: skip
        f = relay(body)
        self.assertEqual(f.refusals, [])
        ((_c, put),) = relays(f, "rput")["default_w0_0"]
        ((_c, get),) = relays(f, "rget")["default_w1_3"]
        self.assertNotEqual(put["e"], "const")  # (the counter the loop carries)
        self.assertEqual(kir_errors(f), [])

    def test_other_part_in_an_earlier_interval(self) -> None:
        # thread 64 writes the byte, then a barrier of the role before thread 0's store: its
        # write precedes that store, so the putter's own read of it stays exact (_aligned)
        f = relay(early=W64D + "\n    barrier.sync 2, 128;")
        self.assertEqual(f.refusals, [])
        self.assertEqual(len(relays(f, "rget")["default_w1_3"]), 1)
        # ... where the reads are under a condition (warps 1-3 may not read there)
        guarded = ticket(early=W64D + "\n    barrier.sync 2, 128;").replace(
            "    ld.shared.u8", "    @!%p6 bra $NEXT;\n    ld.shared.u8")  # fmt: skip
        self.assertNotEqual(relay(guarded).refusals, [])

    def test_putter_does_not_read_it(self) -> None:
        f = relay(OTHERS.format(again=""))
        self.assertEqual(f.refusals, [])
        self.assertEqual(len(relays(f, "rget")["default_w1_3"]), 1)
        # a store of the putter after the barrier (in that instance warps 1-3 may read either)
        f = relay(OTHERS.format(again="    @%p12 st.shared.b8 [%r30+64], %rs5;\n"))
        self.assertIn("a relay of it to another part of the role", f.refusals[0]["msg"])

    def test_put_of_a_byte_written_in_the_interval_before(self) -> None:
        # thread 0 stores it a barrier earlier: no put at the barrier the reads follow (Lean:
        # the read of an unwritten slot, a limit where used)
        f = relay(before="    barrier.sync 2, 128;")
        self.assertEqual(f.refusals, [])
        self.assertEqual(relays(f, "rput"), {})
        self.assertEqual(len(relays(f, "rget")["default_w1_3"]), 1)

    def test_no_relay_within_a_role(self) -> None:
        # a role not split by warps reads data a thread stored two barriers before: its own
        # exchanges give no value, and no relay does (the data refusal stays)
        body = (
            """
    mov.u32 %r51, %clock;
    setp.eq.s32 %p2, %r1, 0;
    @%p2 st.shared.b32 [%r30+4], %r51;
    bar.sync 0;
    bar.sync 0;
    ld.shared.b32 %r9, [%r30+4];
"""
            + SCATTER
        )
        (r,) = go(body).refusals
        self.assertIn("reaches a global address", r["msg"])
        self.assertNotIn("relays", r["msg"])

    def test_clean(self) -> None:
        # a barrier id that orders a part's threads, used by another part without ordering
        # its threads (under a condition, an arrive, a reduction): no relay, nothing aligned
        a, b = xchg.State(role=(0, 4)), xchg.State(role=(0, 4))
        a.fences.add((2, 128, "sync"))
        states = [("default", a), ("default", b)]
        self.assertTrue(xchg._clean(a, states))
        for used in (2, None):
            b.unfenced = {used}
            self.assertFalse(xchg._clean(a, states), used)
        b.unfenced = {4}  # (an id no part's threads are ordered by)
        self.assertTrue(xchg._clean(a, states))
        other = xchg.State(
            role=(4, 1), unfenced={2}
        )  # (another role: _barrier_shared's)
        self.assertTrue(xchg._clean(a, states + [("partition0", other)]))

    def test_unfollowed_write_after_a_put(self) -> None:
        # a write the exchanges did not follow (an _inert trial's) while a put is open: the
        # element may be overwritten in that barrier instance, so check refuses
        st = xchg.State(role=(0, 4), relay_open={("smem", 64, 65)})
        st.havoc(range(0, 1))
        self.assertTrue(st.broken)
        with self.assertRaises(xchg.Unsupported):
            xchg._check_relays(None, [("default", st)], [], set())

    def test_refusals(self) -> None:
        for why, parts in (
            ("the putter writes it again before its next barrier", {"after": "    @%p12 st.shared.b8 [%r30+64], %rs2;"}),
            ("the putter writes it again before the reads",
             {"body": ticket().replace("    ld.shared.u8", "    @%p12 st.shared.b8 [%r30+64], %rs1;\n    ld.shared.u8")}),
            ("the reading part writes it in the putter's interval", {"before": W64}),
            ("the reading part writes data into it in that interval", {"early": W64D}),
            ("the reading part writes it after its read", {"after": W64}),
            ("the reading part writes data into it after the barrier, before its read",
             {"body": ticket().replace("    ld.shared.u8", W64D + "\n    ld.shared.u8")}),

            ("another role's use of the barrier's id", {"late": "    barrier.sync 2, 128;\n"}),
            ("the element in an mbarrier object",
             {"body": OTHERS.format(again="").replace("[%r30+64]", "[%r30+4]")}),
            ("... where the putter does not read it",
             {"body": OTHERS.format(again=""), "late": "    barrier.sync 2, 128;\n"}),
            ("an arrive on the barrier", {"after": "    bar.arrive 2, 128;"}),
            ("the reading part reaches the read without the barrier",
             {"body": ticket().replace("    barrier.sync 2, 128;\n",
                                       "    @!%p11 bra $SKIP;\n    barrier.sync 2, 128;\n$SKIP:\n")}),
        ):  # fmt: skip
            with self.subTest(why):
                f = relay(**parts)
                self.assertNotEqual(f.refusals, [], why)
                self.assertEqual(relays(f, "rget"), {})


class Unfollowed(unittest.TestCase):
    def test_write_at_its_fork_counts(self) -> None:
        # a write the exchanges did not follow (State.havoc), made at fork count 1: another
        # role's exchange made at fork count 1 may race it (check refuses); one ended before
        # fork barrier 1 or begun after fork barrier 2 is ordered with it by those barriers
        k = SimpleNamespace(xchg_protect=None)
        for (first, last), raced in (((1, 1), True), ((0, 2), True), ((0, 0), False),
                                     ((2, 2), False)):  # fmt: skip
            reader = xchg.State(role=(0, 4), who=(0, 4))
            reader.used = {("smem", 1024, 4, first, last, None)}
            writer = xchg.State(role=(4, 1), who=(4, 1))
            writer.havoc(range(1, 2))
            states = [("default", reader), ("partition0", writer)]
            with self.subTest(first=first, last=last):
                if raced:
                    with self.assertRaisesRegex(
                        interp.Unsupported, "a write in a branch on data"
                    ):
                        xchg.check(k, states, [])
                else:
                    xchg.check(k, states, [])
        # made at fork counts 1 or 2 (a fork barrier in the branch): either may race
        reader = xchg.State(role=(0, 4), who=(0, 4))
        reader.used = {("smem", 1024, 4, 2, 2, None)}
        writer = xchg.State(role=(4, 1), who=(4, 1))
        writer.havoc(range(1, 3))
        with self.assertRaises(interp.Unsupported):
            xchg.check(k, [("default", reader), ("partition0", writer)], [])


class Retry(unittest.TestCase):
    def test_retry_only_without_the_key(self) -> None:
        body = LOAD + CONVERT.format(barrier="    bar.sync 0;") + SCATTER
        self.assertEqual(go(body).refusals, [])
        (r,) = go(body, exchanges=False).refusals
        self.assertIn("data value from ld.shared.b32", r["msg"])
        self.assertNotIn(NOT_CARRIED, r["msg"])


class P0_6(unittest.TestCase):
    def test_bytes_the_p0_translation_read(self) -> None:
        # the P0-6 pass reads through an exchange only bytes the P0 translation's
        # exchanges read for the same warps (where its check passed): xchg.check_used
        def state(who: tuple, used: list) -> "xchg.State":
            st = xchg.State(who=who)
            st.used = set(used)
            return st

        k = SimpleNamespace(xchg_used=xchg.used_bytes(
            [("default", state((0, 4), [("smem", 1024, 4, 0, 0), ("smem", 1028, 4, 0, 1)]))]))  # fmt: skip
        self.assertEqual(
            k.xchg_used, {(0, 4): frozenset(("smem", b) for b in range(1024, 1032))}
        )
        xchg.check_used(k, [("default", state((0, 4), [("smem", 1024, 8, 0, 0)])),
                            ("default:w2-3", state((2, 2), [("smem", 1028, 4, 0, 0)]))])  # fmt: skip
        for who, used in (((0, 4), [("smem", 1032, 4, 0, 0)]),
                          ((4, 1), [("smem", 1024, 4, 0, 0)])):  # fmt: skip
            with self.subTest(who=who), self.assertRaisesRegex(
                    interp.Unsupported, "is none the P0 translation's exchanges read"):  # fmt: skip
                xchg.check_used(k, [("r", state(who, used))])


class Canon(unittest.TestCase):
    def test_same_up_to_operand_order(self) -> None:
        a, b, c = (E.var(n, 32) for n in "abc")
        x = E.bin("add", E.bin("add", a, b), c)
        y = E.bin("add", c, E.bin("add", b, a))
        self.assertTrue(xchg._same(x, y, {}))
        self.assertFalse(xchg._same(x, E.bin("add", a, E.bin("sub", b, c)), {}))
        # a binding (`rev`: name -> its expression) is expanded first
        self.assertTrue(
            xchg._same(E.bin("add", E.var("v", 32), c), y, {"v": E.bin("add", b, a)})
        )


if __name__ == "__main__":
    unittest.main()
