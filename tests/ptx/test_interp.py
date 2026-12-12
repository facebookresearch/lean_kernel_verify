# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Tests of the PTX core's thread model and value semantics (frontend/ptx/interp.py,
expr.py), through translate() on hand-written kernels.

    python3 -I tests/ptx/test_interp.py      (or the buck target :test_interp)

Covers: the PTX integer expansions against brute force (mul.hi, bfe, bfi, prmt and its
modes, lop3, shf, popc, clz, brev, cvt and cvt.sat, add/sub.sat, mul24, sad, div_exact),
the test of one bit of a packed predicate mask,
the constant added to a shifted value LLVM shrank taken back to the closest to 0;
per-thread events (Triton: one event over the threads, a replicated load over one thread
per class; CuTe: a thread loop), a uniform predicate as a KIR `if`, a lane-varying one as
a mask; a mask's conjuncts (MaskConjuncts: `and`s, a negated `or` by De Morgan; a
disjunction, a negated conjunction or a negated `or` with an elect symbol whole);
elect.sync and holes H1-H3 (an elect-guarded event issued once per warp, the
elected lane under another lane condition refused, an operand depending on the lane
refused, an elect symbol carried in a per-thread variable refused, a full-mask shfl on
part of a warp refused, on a runtime part asserted); shfl/vote; a divergent branch
merging by select, a uniform one as `if`; a loop as `while` with carried slots, one leaving
to two blocks followed by the exit taken (fixtures evaluate()); partition
refinement (CuTe roles warps<a>_<b>) against a mask (Triton); a predicated metadata load
kept inside its select arm (R1); special registers; %warpid refused. Review: values
(fixtures evaluate()) of an If joining at the loop's back edge and of a uniform If's slot
whose branch holds a loop; a value of the elected lane as an event operand or a branch
refused; a loop exit under a lane condition nested in a uniform If refused; a masked lane
table loading on no masked-off lane; select arms' wraps, loads and divisions dead (R1).
InductionBounds: bounds_with and Translator.iv_bounds (LLVM's x srem 2^j of an x >= 0, the
truncated remainder a x - a 2^j (x / 2^j), two induction variables of one loop related,
none across loops or past the signed range) against brute force; mem.Memory.step.
"""

import itertools
import json
import random
import re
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

from ...frontend.ptx import expr as E, interp, mem, translate as T  # noqa: E402
from .fixtures.kernels import (  # noqa: E402
    evaluate,
    events,
    kernel,
    kir_errors,
    run,
    statements,
)

PRE = """
    mov.u32 %r1, %tid.x;
    ld.param.b32 %r2, [k_param_1];
    ld.param.u64 %rd1, [k_param_0];
"""


def c32(v):
    return E.const(v, 32)


def u32(e):
    return e[2] & 0xFFFFFFFF


class Expansions(unittest.TestCase):
    """Each expansion of expr.py folds on constants to the ISA's value."""

    def setUp(self):
        self.rng = random.Random(7)

    def vals(self, n=300):
        edge = [0, 1, 0x7FFFFFFF, 0x80000000, 0xFFFFFFFF, 0x12345678]
        return edge + [self.rng.getrandbits(32) for _ in range(n)]

    def test_mul_hi_and_wide(self):
        for a in self.vals(100):
            for b in self.vals(3):
                sa, sb = a - (a >> 31 << 32), b - (b >> 31 << 32)
                self.assertEqual(u32(E.mul_hi(c32(a), c32(b), False)), (a * b) >> 32)
                self.assertEqual(
                    u32(E.mul_hi(c32(a), c32(b), True)), ((sa * sb) >> 32) & 0xFFFFFFFF
                )
                w = E.mul_wide(c32(a), c32(b), True)
                self.assertEqual(w[2] & (2**64 - 1), (sa * sb) & (2**64 - 1))

    def test_bfe_bfi(self):
        for a in self.vals(60):
            for pos in (0, 3, 31, 33, 255):
                for ln in (0, 1, 5, 32, 40):
                    bits = [
                        (a >> min(pos + i, 31)) & 1 if pos + i <= 31 else None
                        for i in range(32)
                    ]
                    u = sum(b << i for i, b in enumerate(bits[:ln]) if b)
                    self.assertEqual(u32(E.bfe(c32(a), pos, ln, False)), u)
                    sbit = 0 if ln == 0 else (a >> min(pos + ln - 1, 31)) & 1
                    s = sum(
                        (bits[i] if i < ln and bits[i] is not None else sbit) << i
                        for i in range(32)
                    )
                    self.assertEqual(u32(E.bfe(c32(a), pos, ln, True)), s)
                    b = self.rng.getrandbits(32)
                    want = b
                    for i in range(ln):
                        if pos + i <= 31:
                            want = want & ~(1 << (pos + i)) | (
                                ((a >> i) & 1) << (pos + i)
                            )
                    self.assertEqual(
                        u32(E.bfi(c32(a), c32(b), pos, ln)), want & 0xFFFFFFFF
                    )

    def test_prmt_lop3_shf(self):
        for a in self.vals(40):
            b, c = self.rng.getrandbits(32), self.rng.getrandbits(32)
            sel = self.rng.getrandbits(16)
            src = list(a.to_bytes(4, "little") + b.to_bytes(4, "little"))
            want = 0
            for i in range(4):
                s = (sel >> 4 * i) & 15
                byte = src[s & 7]
                if s & 8:
                    byte = 0xFF if byte & 0x80 else 0
                want |= byte << 8 * i
            self.assertEqual(u32(E.prmt(c32(a), c32(b), sel)), want)
            # a runtime selector: the same bytes; bits 16-31 of c are ignored
            c_sel = sel | self.rng.getrandbits(16) << 16
            self.assertEqual(u32(E.prmt_var(c32(a), c32(b), c32(c_sel))), want)
            sym = E.prmt_var(c32(a), c32(b), E.var("c", 32))
            self.assertEqual(
                _wraps(sym, {"c": E._wrap(c_sel, 32)})[1] & 0xFFFFFFFF, want
            )
            lut = self.rng.getrandbits(8)
            want = sum(
                ((lut >> ((a >> i & 1) * 4 + (b >> i & 1) * 2 + (c >> i & 1))) & 1) << i
                for i in range(32)
            )
            self.assertEqual(u32(E.lop3(c32(a), c32(b), c32(c), lut)), want)
            for n in (0, 1, 13, 31, 32, 40):
                wide = (b << 32) | a
                for left in (True, False):
                    for wrap in (True, False):
                        k = n & 31 if wrap else min(n, 32)
                        want = ((wide << k) >> 32) if left else (wide >> k)
                        self.assertEqual(
                            u32(E.shf(c32(a), c32(b), n, left, wrap)), want & 0xFFFFFFFF
                        )

    def test_bit_counts_and_cvt(self):
        for a in self.vals(60):
            self.assertEqual(u32(E.popc(c32(a))), bin(a).count("1"))
            self.assertEqual(u32(E.clz(c32(a))), 32 - a.bit_length())
            self.assertEqual(u32(E.brev(c32(a))), int(f"{a:032b}"[::-1], 2))
            self.assertEqual(
                u32(E.cvt_int(c32(a), 32, 16, True)),
                ((a & 0xFFFF) ^ 0x8000) - 0x8000 & 0xFFFFFFFF,
            )
            self.assertEqual(E.cvt_int(c32(a), 64, 32, False)[2], a)

    def test_div_exact(self):
        r = E.var("r", 32)
        off = E.bin(
            "add", E.bin("mul", E.ext(r, 64, True), E.const(4, 64)), E.const(16, 64)
        )
        self.assertIs(
            E.div_exact(off, 4), E.bin("add", E.ext(r, 64, True), E.const(4, 64))
        )
        x = E.var("x", 64)  # unbounded: the byte arithmetic stays, divided exactly
        self.assertEqual(E.div_exact(E.bin("shl", x, E.const(1, 64)), 2)[2], "sdiv")
        self.assertIsNone(E.div_exact(E.bin("add", x, E.const(1, 64)), 2))


class TableLowering(unittest.TestCase):
    def test_selects_over_distinct_entries(self):
        # entries[key] for every key in range: one select per entry besides the most
        # frequent, on `key urem p == r` for every p-th key from r, else key == i or'd.
        key = E.bin("urem", E.var("t", 32), c32(32))
        v, w, z = E.var("v", 32), E.var("w", 32), c32(0)
        for entries in ([v, z, z, z] * 8, [z] * 31 + [v], [v if i in (1, 5, 6) else z for i in range(32)],
                        [c32(3 * i) for i in range(32)], [v, w] * 16):  # fmt: skip
            got = E._table_select(key, tuple(entries))
            for k in range(32):
                self.assertIs(E.subst(got, {"t": c32(k)}), entries[k])
        lowered = E.to_json(E.table(key, tuple([v, z, z, z] * 8)))
        self.assertEqual(json.dumps(lowered).count('"select"'), 1)


class PackedPredicates(unittest.TestCase):
    def test_one_bit_of_a_packed_mask(self):
        # LLVM packs predicates into an i16 mask (selp of -1/1, shl, and 0xffff, disjoint
        # adds) and tests one bit per predicated load: the test folds to that predicate.
        c = [E.cmp("ult", E.var(f"x{i}", 32), E.var("n", 32)) for i in range(3)]

        def sel(p, v):
            return E.select(p, c32(v), c32(0))

        m = E.bin("and", E.bin("shl", sel(c[0], 0xFFFF), c32(3)), c32(0xFFFF))
        m = E.bin("add", m, E.bin("shl", sel(c[1], 1), c32(2)))
        m = E.bin("add", m, sel(c[2], 1))  # bits 3..15: c0, bit 2: c1, bit 0: c2

        def bit(k):
            return E.cmp("ne", E.bin("and", E.bin("lshr", m, c32(k)), c32(1)), c32(0))

        self.assertIs(bit(15), c[0])
        self.assertIs(bit(2), c[1])
        self.assertIs(bit(0), c[2])
        self.assertIs(bit(1), E.const(0, 1))
        self.assertIs(E.cmp("eq", E.bin("lshr", m, c32(15)), c32(0)), E.not1(c[0]))
        self.assertEqual(E.cmp("ne", m, c32(0))[0], "cmp")  # several bits: no fold

    def test_trailing_zeros_of_a_right_shift(self):
        # the bits a shift by k drops lie below x's known zeros: tz(x >> k) = tz(x) - k
        x = E.bin("shl", E.var("i", 64), E.const(32, 64))
        for op in ("ashr", "lshr"):
            self.assertEqual(E.tz(E.bin(op, x, E.const(31, 64))), 1)
            self.assertEqual(E.tz(E.bin(op, x, E.const(32, 64))), 0)
            self.assertEqual(E.tz(E.bin(op, x, E.const(40, 64))), 0)
            self.assertEqual(E.tz(E.bin(op, E.var("j", 64), E.const(1, 64))), 0)
        for v in range(-300, 300):  # against brute force
            for k in range(0, 9):
                c = E.const((v << 8) & 0xFFFFFFFF, 32)
                got = E.tz(E.bin("ashr", E.bin("shl", E.var("v", 32), c32(8)), c32(k)))
                exact = E.subst(E.bin("ashr", c, c32(k)), {})[2] & 0xFFFFFFFF
                self.assertTrue(exact == 0 or exact % (1 << got) == 0, (v, k, got))

    def test_or_below_trailing_zeros(self):
        # (128 z + 32) | 64 = 128 z + 96: 32 and 64 lie below z's 7 trailing zeros
        z = E.bin("shl", E.var("z", 32), c32(7))
        x = E.bin("add", z, c32(32))
        self.assertIs(E.bin("or", x, c32(64)), E.bin("add", z, c32(96)))
        self.assertEqual(E.bin("or", x, c32(32))[2], "or")  # overlapping bits
        self.assertEqual(E.bin("or", x, c32(128))[2], "or")  # not below the zeros


class SetInstruction(unittest.TestCase):
    """set.CmpOp{.BoolOp}.dtype.stype with an integer dtype: all ones where the
    comparison (combined with the predicate) holds, else 0 (ISA: set)."""

    def offset(self, body, n):
        # thread 0 stores at element (d & 12): 12 where its set held, else 0
        f = run(
            PRE
            + body
            + """
    and.b32 %r4, %r3, 12;
    mul.wide.u32 %rd2, %r4, 4;
    add.s64 %rd3, %rd1, %rd2;
    setp.eq.s32 %p1, %r1, 0;
    @%p1 st.global.b32 [%rd3], %r1;
    ret;
"""
        )
        self.assertEqual((f.refusals, kir_errors(f)), ([], []))
        (st,) = [t for t in evaluate(f, {"n": n}) if t[0] == "gstore"]
        return st[2]

    def test_set_compares_at_the_source_type(self):
        lt_u = "    set.lt.u32.u32 %r3, %r1, %r2;\n"  # 0 < n unsigned
        self.assertEqual(self.offset(lt_u, 5), [12])
        self.assertEqual(self.offset(lt_u, 0), [0])
        gt_s = "    set.gt.s32.s32 %r3, %r1, %r2;\n"  # 0 > n signed
        self.assertEqual(self.offset(gt_s, -5), [12])
        self.assertEqual(self.offset(gt_s, 5), [0])
        gt_u = "    set.gt.u32.u32 %r3, %r1, %r2;\n"  # 0 > 2^32 - 5 unsigned: false
        self.assertEqual(self.offset(gt_u, -5), [0])

    def test_set_combines_with_a_predicate(self):
        body = """
    setp.gt.s32 %p2, %r2, 3;
    set.lt.and.u32.u32 %r3, %r1, %r2, %p2;
"""
        self.assertEqual(self.offset(body, 5), [12])  # 0 < 5 and 5 > 3
        self.assertEqual(self.offset(body, 2), [0])  # 0 < 2 but not 2 > 3
        body = body.replace(".and.", ".or.").replace("%p2;\n", "%p2;\n", 1)
        self.assertEqual(self.offset(body, 0), [0])  # neither
        self.assertEqual(self.offset(body, 2), [12])  # 0 < 2


class DelayLoops(unittest.TestCase):
    """A loop of integer computation whose every register derives from a timer read in it
    (`while clock64() - t0 < d: pass`, a TLX staggered start) has no effect in the model:
    it is translated as nothing, its registers Data after it."""

    DELAY = """
    mov.u64 %rd6, %clock64;
    mul.wide.u32 %rd7, %r2, 1000;
DELAY:
    mov.u64 %rd32, %clock64;
    sub.s64 %rd33, %rd32, %rd6;
    setp.lt.s64 %p8, %rd33, %rd7;
    @%p8 bra DELAY;
"""
    STORE = """
    setp.eq.s32 %p1, %r1, 0;
    @%p1 st.global.b32 [%rd1+8], %r2;
    ret;
"""

    def test_delay_loop_is_nothing(self):
        for timer in ("%clock64", "%globaltimer"):
            body = self.DELAY.replace("%clock64", timer)
            f = run(PRE + body + "    nanosleep.u32 20;\n" + self.STORE)
            self.assertEqual((f.refusals, kir_errors(f)), ([], []))
            ops = [s["op"] for r in f.roles for s in statements(r["body"])]
            self.assertNotIn("while", ops)
            self.assertEqual(
                [t for t in evaluate(f, {"n": 3}) if t[0] == "gstore"],
                [("gstore", "x", [2])],
            )
        # its registers are Data after it
        body = (
            PRE
            + self.DELAY
            + "    cvt.u32.u64 %r3, %rd33;\n"
            + self.STORE.replace("%r1, 0", "%r3, 0")
        )
        f = run(body)
        self.assertIn("reaches the predicate of an event", f.refusals[0]["msg"])
        # A st.global to a write-only output the policy names
        # (`data_pred_ok`: `unchecked` in every input) runs as if always taken, by every
        # thread; another tensor's store stays refused
        f = run(body, data_pred_ok=["x"])
        self.assertEqual((f.refusals, kir_errors(f)), ([], []))
        got = [t for t in evaluate(f, {"n": 3}) if t[0] == "gstore"]
        self.assertEqual(got, [("gstore", "x", [2] * 128)])  # all 128 threads
        f = run(body, data_pred_ok=["y"])
        self.assertIn("reaches the predicate of an event", f.refusals[0]["msg"])

    def test_other_timed_loops_stay_loops(self):
        # a load or a counter of its own: a loop as before, whose timed exit is data
        # (slice soundness); an exit the timer does not decide: a loop on that condition
        pre = PRE + "    mov.b32 %r9, 0;\n    setp.eq.s32 %p9, %r2, 1;\n"
        other = {
            "load": "    ld.global.b32 %r9, [%rd1];\n    @%p8 bra DELAY;\n",
            "counter": "    add.s32 %r9, %r9, 1;\n    @%p8 bra DELAY;\n",
        }
        for what, b in other.items():
            with self.subTest(what):
                f = run(
                    pre + self.DELAY.replace("    @%p8 bra DELAY;\n", b) + self.STORE
                )
                self.assertIn("reaches a branch condition", f.refusals[0]["msg"])
        f = run(pre + self.DELAY.replace("@%p8 bra", "@%p9 bra") + self.STORE)
        self.assertEqual(f.refusals, [])
        ops = [s["op"] for r in f.roles for s in statements(r["body"])]
        self.assertIn("while", ops)


class TimedPolls(unittest.TestCase):
    """Triton's `while (seen < target) & (timer() < deadline): seen = atomic_add(cnt, 0)`,
    the add of 0 compiled to a relaxed load: a loop that polls an address an access of the
    role before it has, broadcasts what it reads in the warp and ends once its timer passes
    a deadline is translated as nothing (regions._poll), its registers Data after it, and
    the branch that skips it as one that controls no event."""

    POLL = """
    mov.b32 %r5, 0;
    setp.ne.s32 %p11, %r1, 0;
    @%p11 bra ARRIVED;
    red.global.gpu.relaxed.add.u32 [%rd1+4], 1;
    ld.global.gpu.relaxed.b32 %r5, [%rd1+4];
ARRIVED:
    shfl.sync.idx.b32 %r6, %r5, 0, 31, -1;
    mov.u64 %rd14, %globaltimer;
    add.s64 %rd3, %rd14, 50000;
    setp.ge.s32 %p13, %r6, %r2;
    mov.u64 %rd15, %globaltimer;
    setp.ge.s64 %p14, %rd15, %rd3;
    or.pred %p15, %p13, %p14;
    @%p15 bra DONE;
    bra.uni POLL;
LATCH:
    shfl.sync.idx.b32 %r7, %r8, 0, 31, -1;
    setp.lt.s32 %p17, %r7, %r2;
    mov.u64 %rd16, %globaltimer;
    setp.lt.s64 %p18, %rd16, %rd3;
    and.pred %p19, %p17, %p18;
    @!%p19 bra DONE;
POLL:
    mov.b32 %r8, 0;
    @%p11 bra LATCH;
    ld.global.gpu.relaxed.b32 %r8, [%rd1+4];
    bra.uni LATCH;
DONE:
"""
    STORE = DelayLoops.STORE

    def test_timed_poll_is_nothing(self):
        f = run(PRE + self.POLL + self.STORE)
        self.assertEqual((f.refusals, kir_errors(f)), ([], []))
        ops = [s["op"] for r in f.roles for s in statements(r["body"])]
        self.assertNotIn("while", ops)
        got = [t for t in evaluate(f, {"n": 3}) if t[0] != "let"]
        # the arrival and the first read before the loop, the store after it
        self.assertEqual(
            sorted(t for t in got if t[0] in ("gload", "gatomic", "gstore")),
            [("gatomic", "x", [1]), ("gload", "x", [1]), ("gstore", "x", [2])],
        )
        # its registers are Data after it
        body = PRE + self.POLL + self.STORE.replace("%r1, 0", "%r7, 0")
        f = run(body)
        self.assertIn("reaches the predicate of an event", f.refusals[0]["msg"])
        # Not even for a tensor the policy names write-only: the kernel
        # reads x (the poll's arrival and loads), so no store to it runs as if taken
        f = run(body, data_pred_ok=["x"])
        self.assertIn("st.global under a data predicate to x", f.refusals[0]["msg"])
        self.assertIn("the kernel also reads it (gatomic, gload)", f.refusals[0]["msg"])

    def test_poll_of_an_address_not_accessed_before(self):
        # entered unconditionally (behind a branch on data, its refusal is the branch's)
        poll = self.POLL.replace("    @%p15 bra DONE;\n", "")
        f = run(PRE + poll + self.STORE)
        self.assertEqual(f.refusals, [])
        for what, body in {
            "no access before": poll.replace(
                "    red.global.gpu.relaxed.add.u32 [%rd1+4], 1;\n"
                "    ld.global.gpu.relaxed.b32 %r5, [%rd1+4];\n", ""),
            "another address": poll.replace(
                "ld.global.gpu.relaxed.b32 %r8, [%rd1+4]", "ld.global.gpu.relaxed.b32 %r8, [%rd1+12]"),
            "access in a branch": poll.replace("@%p11 bra ARRIVED", "@%p13 bra ARRIVED").replace(
                "    setp.ne.s32 %p11, %r1, 0;\n", "    setp.ne.s32 %p11, %r1, 0;\n    setp.ne.s32 %p13, %r2, 0;\n"),
            "guarded access": poll.replace(
                "    red.global.gpu.relaxed.add.u32 [%rd1+4], 1;\n    ld.global",
                "    setp.ne.s32 %p12, %r2, 0;\n    @%p12 red.global.gpu.relaxed.add.u32 [%rd1+4], 1;\n"
                "    @%p12 ld.global"),
        }.items():  # fmt: skip
            with self.subTest(what):
                f = run(PRE + body + self.STORE)
                self.assertIn("a timed poll's load of x", f.refusals[0]["msg"])
        # behind the branch on data: refused there
        f = run(
            PRE
            + self.POLL.replace(
                "[%rd1+4];\n    bra.uni LATCH", "[%rd1+12];\n    bra.uni LATCH"
            )
            + self.STORE
        )
        self.assertIn("reaches a branch condition", f.refusals[0]["msg"])

    def test_other_polls_stay_loops(self):
        # an exit the timer does not force, a store in the loop, a weak load: a loop as
        # before, whose exit is data
        for what, body in {
            "exit on data": self.POLL.replace("and.pred %p19, %p17, %p18", "and.pred %p19, %p17, %p17"),
            "store": self.POLL.replace("    bra.uni LATCH;", "    st.global.b32 [%rd1+12], %r8;\n    bra.uni LATCH;"),
            "weak load": self.POLL.replace("ld.global.gpu.relaxed.b32 %r8", "ld.global.b32 %r8"),
        }.items():  # fmt: skip
            with self.subTest(what):
                f = run(PRE + body + self.STORE)
                self.assertIn("reaches a branch condition", f.refusals[0]["msg"])


class SharedSpins(unittest.TestCase):
    """A spin on shared memory (regions.Spin): thread 0 waits until a word in shared
    memory, which another thread or CTA writes, exceeds n (CuTe's `while
    ld.acquire(counter) <= done: pass`) is translated as nothing, its registers Data after
    it, and recorded in Facts.spins (the KIR's `spins`, kir.md change 29: P0-2 and P0-7
    undecided, lkv.py); the named barrier after it and every thread's events still run.
    Also the rotated form, under no thread condition, and in two threads with one exit
    test. Refused: the polled value used after the loop; threads that run it with exit
    tests that differ, a test that changes on every trip or reads data from before the loop;
    and, as loops under a thread condition, a loop with an event, a weak load, an address
    that moves between trips, a timer or performance counter read or a warp collective."""

    SPIN = """
    setp.ne.s32 %p1, %r1, 0;
    @%p1 bra SKIP;
SPIN:
    mov.u32 %r11, smem;
    add.s32 %r12, %r11, 64;
    ld.acquire.cluster.shared::cta.u32 %r13, [%r12];
    setp.le.s32 %p2, %r13, %r2;
    @%p2 bra SPIN;
    fence.proxy.async.global;
SKIP:
    bar.sync 1, 128;
"""
    # thread 5 stores n at x[2] and into the spin's word (no zeroing: the word is no
    # counter word, KIR change 35, so the spin stays translated as nothing)
    STORE = DelayLoops.STORE.replace("%r1, 0", "%r1, 5").replace(
        "    @%p1 st.global.b32 [%rd1+8], %r2;\n",
        "    @%p1 st.global.b32 [%rd1+8], %r2;\n    @%p1 st.shared.u32 [smem+64], %r2;\n",
    )

    def spin_line(self, body: str) -> int:
        """The PTX line of the spin's first instruction in the kernel of `body`."""
        lines = kernel(PRE + body + self.STORE).splitlines()
        return lines.index("    mov.u32 %r11, smem;") + 1

    def test_spin_is_nothing(self):
        rotated = self.SPIN.replace(
            "setp.le.s32 %p2, %r13, %r2;\n    @%p2 bra SPIN;\n",
            "setp.gt.s32 %p2, %r13, %r2;\n    @%p2 bra DONE;\n    bra.uni SPIN;\nDONE:\n",
        )
        for what, body in {
            "thread 0": self.SPIN,
            "rotated": rotated,
            "relaxed, nanosleep": self.SPIN.replace("ld.acquire.cluster", "ld.relaxed.cta")
            .replace("    @%p2 bra SPIN;", "    nanosleep.u32 20;\n    @%p2 bra SPIN;"),
            "every thread": self.SPIN.replace("    @%p1 bra SKIP;\n", ""),
            "threads 0 and 1": self.SPIN.replace("setp.ne.s32 %p1, %r1, 0", "setp.gt.u32 %p1, %r1, 1"),
        }.items():  # fmt: skip
            for family in ("cute", "ttgir"):
                with self.subTest(what=what, family=family):
                    f = run(PRE + body + self.STORE, family=family)
                    self.assertEqual((f.refusals, kir_errors(f)), ([], []))
                    ops = [s["op"] for r in f.roles for s in statements(r["body"])]
                    self.assertNotIn("while", ops)
                    self.assertEqual(
                        [(s["role"], s["line"]) for s in f.spins],
                        [(f.roles[0]["name"], self.spin_line(body))],
                    )
                    self.assertEqual(
                        [t for t in evaluate(f, {"n": 3}) if t[0] == "gstore"],
                        [("gstore", "x", [2])],
                    )
        # no spin: no `spins` (P0-2 and P0-7 decided as before)
        f = run(PRE + self.STORE, family="cute")
        self.assertEqual((f.refusals, f.spins, T.p0_top(f)), ([], [], {}))

    def test_polled_value_after_the_loop(self):
        # the spin's registers are Data after it: a root they reach refuses the variant
        for use, why in (
            ("    mul.wide.u32 %rd4, %r13, 4;\n    add.s64 %rd5, %rd1, %rd4;\n"
             "    st.global.b32 [%rd5], %r2;\n",
             "data value from %r13 after the spin on shared memory"),
            ("    @%p2 st.global.b32 [%rd1+4], %r2;\n",
             "data value from %p2 after the spin on shared memory"),
            ("    setp.eq.s32 %p3, %r13, 7;\n    @%p3 st.global.b32 [%rd1+4], %r2;\n",
             "reaches the predicate of an event"),
        ):  # fmt: skip
            body = self.SPIN.replace("SKIP:\n", use + "SKIP:\n")
            f = run(PRE + body + self.STORE, family="cute")
            self.assertIn(why, f.refusals[0]["msg"])

    def test_exit_tests_that_differ(self):
        # threads 0 and 1 each wait for the word to exceed their own thread index
        body = self.SPIN.replace("setp.ne.s32 %p1, %r1, 0", "setp.gt.u32 %p1, %r1, 1")
        body = body.replace("setp.le.s32 %p2, %r13, %r2", "setp.le.s32 %p2, %r13, %r1")
        f = run(PRE + body + self.STORE, family="cute")
        self.assertIn("exit test differs between the threads", f.refusals[0]["msg"])
        # thread 0 alone: one test
        body = body.replace("setp.gt.u32 %p1, %r1, 1", "setp.ne.s32 %p1, %r1, 0")
        self.assertEqual(run(PRE + body + self.STORE, family="cute").refusals, [])
        # a test whose registers change on every trip (a trip count) is not shown the same
        # on every trip
        body = self.SPIN.replace(
            "setp.le.s32 %p2, %r13, %r2",
            "add.s32 %r14, %r14, 1;\n    setp.le.s32 %p2, %r13, %r14",
        )
        f = run(PRE + "    mov.b32 %r14, 0;\n" + body + self.STORE, family="cute")
        self.assertIn("registers do not repeat within 4 trips", f.refusals[0]["msg"])
        # a test on data from before the loop (a shared load) cannot be shown the same
        body = self.SPIN.replace(
            "setp.le.s32 %p2, %r13, %r2", "setp.le.s32 %p2, %r13, %r9"
        )
        f = run(
            PRE + "    ld.shared.u32 %r9, [smem+128];\n" + body + self.STORE,
            family="cute",
        )
        self.assertIn(
            "exit test reads data other than the words it loads", f.refusals[0]["msg"]
        )

    def test_other_loops_stay_loops(self):
        for what, body in {
            "event": self.SPIN.replace("    @%p2 bra SPIN;", "    st.global.b32 [%rd1+12], %r2;\n    @%p2 bra SPIN;"),
            "weak load": self.SPIN.replace("ld.acquire.cluster.shared::cta", "ld.shared"),
            "moving address": self.SPIN.replace("    mov.u32 %r11, smem;\n    add.s32 %r12, %r11, 64;\n",
                                                "    add.s32 %r12, %r12, 4;\n"),
            "timer": self.SPIN.replace("    @%p2 bra SPIN;", "    mov.u64 %rd9, %clock64;\n    @%p2 bra SPIN;"),
            "counter": self.SPIN.replace("    @%p2 bra SPIN;", "    mov.u32 %r20, %pm0;\n    @%p2 bra SPIN;"),
            "collective": self.SPIN.replace("    @%p2 bra SPIN;",
                                            "    shfl.sync.idx.b32 %r20, %r13, 0, 31, -1;\n    @%p2 bra SPIN;"),
        }.items():  # fmt: skip
            with self.subTest(what):
                # not a spin: a divergent loop (run_loop), refused for its exit test on
                # data or its warp collective
                f = run(PRE + body + self.STORE, family="cute")
                self.assertRegex(f.refusals[0]["msg"], "data value from setp of data|"
                                 "shfl.sync with only part of warp")  # fmt: skip
        # an exit the loads do not decide: a loop as before (here under no thread condition)
        body = self.SPIN.replace("    @%p1 bra SKIP;\n", "").replace(
            "setp.le.s32 %p2, %r13, %r2",
            "add.s32 %r14, %r14, 1;\n    setp.le.s32 %p2, %r14, %r2",
        )
        f = run(PRE + "    mov.b32 %r14, 0;\n" + body + self.STORE, family="cute")
        self.assertEqual((f.refusals, f.spins), ([], []))
        ops = [s["op"] for r in f.roles for s in statements(r["body"])]
        self.assertIn("while", ops)


class Counters(unittest.TestCase):
    """Counter words (KIR change 35): the words spins on shared memory read, translated again
    as counters where every write of the word is a zeroing (a scalar 32-bit store of 0) or an
    add (`red.shared::cluster.add.u32` through mapa, or a local red/atom.shared.add.u32) of a
    value that is no data: `ctr_init`, `ctr_add` (`cta`: the mapa rank) and, for a spin going on
    exactly while `word cmp bound` (sle, slt, ule, ult; either operand order, negated or the
    rotated loop), `ctr_wait`, with the top-level `counters`; no `spins` then. The E1 pair:
    warp 1's elected lane zeroes smem+64 before a cluster barrier, per tile rank 0's thread 0
    adds 1 to rank 1's word and rank 1's thread 0 spins while word <= the tile. A word some
    other write may touch (a store of 1, a store or an add under a data predicate, an add of
    data, an exchange, a cp.async, an mbarrier, a swizzled store at it) is no counter: the spin stays
    translated as nothing (`spins`); a spin of another shape on a counter word too (equality,
    word + 1, a bound the trip rewrites), and a second word with an add of data while the first
    stays one. A swizzled store below the word misses it (bulk.unswizzle); a store without
    static bounds is assumed to miss it (a KIR assume). The P1 pass has no counters."""

    BODY = """
    mov.u32 %r1, %tid.x;
    ld.param.b32 %r2, [k_param_1];
    ld.param.u64 %rd1, [k_param_0];
    mov.u32 %r30, %cluster_ctarank;
    shr.u32 %r3, %r1, 5;
    setp.ne.s32 %p3, %r3, 1;
    @%p3 bra INITED;
    elect.sync %r4|%p4, -1;
    not.pred %p7, %p4;
    @%p7 bra INITED;
    mov.u32 %r5, smem;
    add.s32 %r6, %r5, 64;
    st.shared.u32 [%r6], 0;
INITED:
    barrier.cluster.arrive.relaxed;
    barrier.cluster.wait;
    mov.b32 %r20, 0;
LOOP:
    setp.ge.s32 %p5, %r20, %r2;
    @%p5 bra DONE;
    setp.ne.s32 %p1, %r1, 0;
    @%p1 bra NEXT;
    setp.ne.s32 %p6, %r30, 0;
    @%p6 bra SPIN;
    mov.u32 %r7, smem;
    add.s32 %r8, %r7, 64;
    mov.b32 %r9, 1;
    mapa.shared::cluster.u32 %r10, %r8, %r9;
    red.release.cluster.shared::cluster.add.u32 [%r10], 1;
    bra.uni NEXT;
SPIN:
    mov.u32 %r11, smem;
    add.s32 %r12, %r11, 64;
    ld.acquire.cluster.shared::cta.u32 %r13, [%r12];
    setp.le.s32 %p2, %r13, %r20;
    @%p2 bra SPIN;
NEXT:
    bar.sync 1, 128;
    add.s32 %r20, %r20, 1;
    bra.uni LOOP;
DONE:
    ret;
"""

    def test_counter_add_in_a_divergent_loop(self):
        # rank 0's warp 0 adds in a loop whose trips differ per thread (a divergent loop):
        # its counter events would need every thread of the role, so the counter pass
        # refuses and the spin stays translated as nothing (interp._SYNC_EVENTS)
        body = self.BODY.replace(
            "    setp.ne.s32 %p1, %r1, 0;\n    @%p1 bra NEXT;\n    setp.ne.s32 %p6, %r30, 0;\n"
            "    @%p6 bra SPIN;\n",
            "    setp.ne.s32 %p6, %r30, 0;\n    @%p6 bra RANK1;\n    setp.ge.u32 %p8, %r1, 32;\n"
            "    @%p8 bra NEXT;\n",
        ).replace(
            "    red.release.cluster.shared::cluster.add.u32 [%r10], 1;\n    bra.uni NEXT;\nSPIN:\n",
            "    mov.u32 %r14, %r1;\nADDS:\n    setp.ge.s32 %p9, %r14, 8;\n    @%p9 bra NEXT;\n"
            "    red.release.cluster.shared::cluster.add.u32 [%r10], 1;\n    add.s32 %r14, %r14, 32;\n"
            "    bra.uni ADDS;\nRANK1:\n    setp.ne.s32 %p1, %r1, 0;\n    @%p1 bra NEXT;\nSPIN:\n",
        )  # fmt: skip
        self.assertIn("ADDS:", body)
        for family in ("cute", "ttgir"):
            with self.subTest(family=family):
                f = run(body, family=family, cluster=(2, 1, 1))
                self.assertEqual((f.refusals, kir_errors(f)), ([], []))
                self.assertEqual(self.ctr(f), [])
                self.assertEqual(len(f.spins), 1)

    def ctr(self, f) -> list:
        return [(r["name"], s["ev"], {k: v for k, v in s.items() if k in ("ctr", "cmp", "n", "cta")})
                for r in f.roles for s in statements(r["body"])
                if s["op"] == "event" and s["ev"].startswith("ctr_")]  # fmt: skip

    def test_pair(self):
        one, rank1 = c32(1), {"cta": {"e": "const", "w": 32, "v": 1}}
        rotated = self.BODY.replace(
            "    setp.le.s32 %p2, %r13, %r20;\n    @%p2 bra SPIN;\n",
            "    setp.gt.s32 %p2, %r13, %r20;\n    @%p2 bra NEXT;\n    bra.uni SPIN;\n",
        )
        for what, body, cmp_, where in (
            ("pair", self.BODY, "sle", rank1),
            ("rotated", rotated, "sle", rank1),
            ("operands swapped", self.BODY.replace("setp.le.s32 %p2, %r13, %r20", "setp.ge.s32 %p2, %r20, %r13"), "sle", rank1),
            ("negated", self.BODY.replace("setp.le.s32 %p2, %r13, %r20;\n    @%p2", "setp.gt.s32 %p2, %r13, %r20;\n    @!%p2"), "sle", rank1),
            ("unsigned <", self.BODY.replace("setp.le.s32 %p2, %r13, %r20", "setp.lo.u32 %p2, %r13, %r20"), "ult", rank1),
            ("local add", self.BODY.replace("red.release.cluster.shared::cluster.add.u32 [%r10], 1", "red.shared.add.u32 [%r8], 1"), "sle", {}),
        ):  # fmt: skip
            for family in ("cute", "ttgir"):
                with self.subTest(what=what, family=family):
                    f = run(body, family=family, cluster=(2, 1, 1))
                    self.assertEqual((f.refusals, f.spins, kir_errors(f)), ([], [], []))
                    self.assertEqual(T.p0_top(f), {"counters": ["smem+64"]})
                    evs = sorted(
                        (ev, json.dumps(x, sort_keys=True)) for _r, ev, x in self.ctr(f)
                    )
                    want = [("ctr_add", json.dumps({"ctr": "smem+64", "n": E.to_json(one), **where}, sort_keys=True)),
                            ("ctr_init", json.dumps({"ctr": "smem+64"})),
                            ("ctr_wait", json.dumps({"cmp": cmp_, "ctr": "smem+64"}, sort_keys=True))]  # fmt: skip
                    self.assertEqual(evs, want)
        # the zeroing is warp 1's elected lane's (CuTe roles: warps1_1)
        f = run(self.BODY, family="cute", cluster=(2, 1, 1))
        self.assertEqual(
            [r for r, ev, _x in self.ctr(f) if ev == "ctr_init"], ["warps1_1"]
        )
        # the P1 pass has no counters (the spin's load is its smem_read)
        f = run(self.BODY, family="cute", cluster=(2, 1, 1), p1=["P1-3"])
        self.assertEqual(
            (f.refusals, self.ctr(f), T.p1_top(f).get("counters")), ([], [], None)
        )

    def test_other_writes_keep_the_spin(self):
        data = "    ld.shared.u32 %r40, [smem+256];\n"
        for what, body in {
            "a zeroing to 1": self.BODY.replace("st.shared.u32 [%r6], 0", "st.shared.u32 [%r6], 1"),
            "a store of another thread": self.BODY.replace(
                "INITED:\n", "INITED:\n    setp.eq.s32 %p9, %r1, 5;\n    @%p9 st.shared.u32 [smem+64], %r2;\n"),
            "a zeroing under a data predicate": self.BODY.replace(
                "    st.shared.u32 [%r6], 0;\n", data + "    setp.ne.s32 %p9, %r40, 0;\n    @%p9 st.shared.u32 [%r6], 0;\n"),
            "an add of data": self.BODY.replace(
                "    red.release.cluster.shared::cluster.add.u32 [%r10], 1;\n",
                data + "    red.release.cluster.shared::cluster.add.u32 [%r10], %r40;\n"),
            # an add that may not happen: counted, it could release a spin that hangs
            "an add under a data predicate": self.BODY.replace(
                "    red.release.cluster.shared::cluster.add.u32 [%r10], 1;\n",
                data + "    setp.ne.s32 %p9, %r40, 0;\n"
                "    @%p9 red.release.cluster.shared::cluster.add.u32 [%r10], 1;\n"),
            "a local add under a data predicate": self.BODY.replace(
                "    red.release.cluster.shared::cluster.add.u32 [%r10], 1;\n",
                data + "    setp.ne.s32 %p9, %r40, 0;\n    @%p9 red.shared.add.u32 [%r8], 1;\n"),
            "an atom add under a data predicate": self.BODY.replace(
                "    red.release.cluster.shared::cluster.add.u32 [%r10], 1;\n",
                data + "    setp.ne.s32 %p9, %r40, 0;\n    @%p9 atom.shared.add.u32 %r41, [%r8], 1;\n"),
            "an exchange": self.BODY.replace("st.shared.u32 [%r6], 0", "atom.shared.exch.b32 %r41, [%r6], 0"),
            "a cp.async": self.BODY.replace(
                "INITED:\n", "INITED:\n    cp.async.ca.shared.global [smem+64], [%rd1], 4;\n"),
            "an mbarrier": self.BODY.replace(
                "    st.shared.u32 [%r6], 0;\n", "    st.shared.u32 [%r6], 0;\n    mbarrier.init.shared::cta.b64 [smem+64], 1;\n"),
        }.items():  # fmt: skip
            with self.subTest(what=what):
                f = run(body, family="cute", cluster=(2, 1, 1))
                self.assertEqual(f.refusals, [])
                self.assertEqual(
                    (len(f.spins), self.ctr(f), T.p0_top(f).get("counters")),
                    (1, [], None),
                )

    def test_two_words(self):
        # a second word smem+128, zeroed and spun on alike, to which rank 0 adds data: no
        # counter (its spin translated as nothing), while smem+64 stays one
        body = self.BODY.replace(
            "    st.shared.u32 [%r6], 0;\n", "    st.shared.u32 [%r6], 0;\n    st.shared.u32 [%r6+64], 0;\n").replace(
            "    red.release.cluster.shared::cluster.add.u32 [%r10], 1;\n",
            "    red.release.cluster.shared::cluster.add.u32 [%r10], 1;\n    ld.shared.u32 %r40, [smem+256];\n"
            "    red.release.cluster.shared::cluster.add.u32 [%r10+64], %r40;\n").replace(
            "NEXT:\n", "SPIN2:\n    ld.acquire.cluster.shared::cta.u32 %r16, [smem+128];\n"
            "    setp.le.s32 %p10, %r16, %r20;\n    @%p10 bra SPIN2;\nNEXT:\n")  # fmt: skip
        f = run(body, family="cute", cluster=(2, 1, 1))
        self.assertEqual((f.refusals, len(f.spins), kir_errors(f)), ([], 1, []))
        self.assertEqual(T.p0_top(f)["counters"], ["smem+64"])
        self.assertEqual(
            sorted(ev for _r, ev, _x in self.ctr(f)),
            ["ctr_add", "ctr_init", "ctr_wait"],
        )

    def test_swizzled_and_ring_writes(self):
        # the word at sbuf+32768 (aligned 1024): a CuTe-swizzled store of 16 bytes near
        # sbuf+1024 (x ^ ((x >> 3) & 112), exact below the alignment: bulk.unswizzle) misses
        # it; a store at sbuf + (n << 12), no static bounds, is assumed to miss it on each
        # input (a KIR assume); the swizzled store near the word may hit it: no counter
        body = self.BODY.replace("smem", "sbuf")
        for r in ("%r6, %r5", "%r8, %r7", "%r12, %r11"):
            body = body.replace(f"add.s32 {r}, 64", f"add.s32 {r}, 32768")
        swz = ("    mov.u32 %r50, sbuf;\n    add.s32 %r51, %r50, 1024;\n    shr.u32 %r52, %r51, 3;\n"
               "    and.b32 %r53, %r52, 112;\n    xor.b32 %r54, %r53, %r51;\n"
               "    st.shared.v4.u32 [%r54], {%r1, %r1, %r1, %r1};\n")  # fmt: skip
        ring = ("    shl.b32 %r55, %r2, 12;\n    mov.u32 %r56, sbuf;\n    add.s32 %r57, %r56, %r55;\n"
                "    st.shared.u32 [%r57], %r1;\n")  # fmt: skip
        extra = ".shared .align 1024 .b8 sbuf[65536];"
        for what, w, counter, assumed in (("swizzled", swz, True, False), ("ring", ring, True, True),
                                          ("swizzled at the word", swz.replace("1024", "32768"), False, False)):  # fmt: skip
            with self.subTest(what=what):
                f = run(
                    body.replace("INITED:\n", "INITED:\n" + w),
                    family="cute",
                    cluster=(2, 1, 1),
                    extra=extra,
                )
                self.assertEqual((f.refusals, kir_errors(f)), ([], []))
                self.assertEqual((T.p0_top(f).get("counters"), len(f.spins)),
                                 ((["sbuf+32768"], 0) if counter else (None, 1)))  # fmt: skip
                msgs = {
                    s["msg"]
                    for r in f.roles
                    for s in statements(r["body"])
                    if s["op"] == "assume"
                }
                self.assertEqual(
                    msgs,
                    {"a shared write misses the counter word sbuf+32768"}
                    if assumed
                    else set(),
                )

    def test_other_tests_keep_the_spin(self):
        # a counter word whose spin goes on while the word == the tile, or compares word + 1:
        # its zeroing and adds are counter events, the spin is translated as nothing
        for what, body in {
            "equality": self.BODY.replace("setp.le.s32 %p2, %r13, %r20", "setp.eq.s32 %p2, %r13, %r20"),
            "word + 1": self.BODY.replace("setp.le.s32 %p2, %r13, %r20", "add.s32 %r14, %r13, 1;\n    setp.le.s32 %p2, %r14, %r20"),
            # the first trip tests the bound from before the loop, the others 7
            "a bound the trip rewrites": self.BODY.replace(
                "    setp.ne.s32 %p6, %r30, 0;\n", "    mov.b32 %r15, %r20;\n    setp.ne.s32 %p6, %r30, 0;\n").replace(
                "    setp.le.s32 %p2, %r13, %r20;\n", "    setp.le.s32 %p2, %r13, %r15;\n    mov.b32 %r15, 7;\n"),
        }.items():  # fmt: skip
            with self.subTest(what=what):
                f = run(body, family="cute", cluster=(2, 1, 1))
                self.assertEqual((f.refusals, len(f.spins), kir_errors(f)), ([], 1, []))
                self.assertEqual(
                    sorted(ev for _r, ev, _x in self.ctr(f)), ["ctr_add", "ctr_init"]
                )
                self.assertEqual(T.p0_top(f)["counters"], ["smem+64"])


class ShrunkConstants(unittest.TestCase):
    def test_shift_takes_the_constant_closest_to_zero(self):
        # LLVM writes (n - 2 - i) << 7 as (n + 0x1FFFFFE - i) << 7 (a 2-CTA forward
        # kernel's PTX): the same value, with the constant whose wrap P0-1 would report
        n, i, k = E.var("n", 32), E.var("i", 32), c32(7)
        got = E.bin("shl", E.bin("sub", E.bin("add", n, c32(0x1FFFFFE)), i), k)
        self.assertIs(got, E.bin("shl", E.bin("sub", E.bin("add", n, c32(-2)), i), k))
        self.assertIs(  # in either operand, also of a sub
            E.bin("shl", E.bin("sub", i, E.bin("add", n, c32(0x1000001))), k),
            E.bin("shl", E.bin("sub", i, E.bin("add", n, c32(-0xFFFFFF))), k),
        )
        for c in (0xFFFFFF, -0x1000000, 5):  # already the closest: unchanged
            e = E.bin("shl", E.bin("add", n, c32(c)), k)
            self.assertIs(e[3][4], c32(c))
        for a in (0, 1, 0x7FFFFFFF, 0xFFFFFFFF, 0x12345678):
            for c in (0x1FFFFFE, 0x1000000, -0x7000000):
                got = E.bin("shl", E.bin("add", n, c32(c)), k)
                self.assertEqual(
                    E.subst(got, {"n": c32(a)})[2] & 0xFFFFFFFF,
                    ((a + c) << 7) & 0xFFFFFFFF,
                )


class LoopInvariants(unittest.TestCase):
    def test_bound_before_the_loop(self):
        # n * 12 cannot change in the loop: its let precedes the `while` (Lean evaluates
        # the body every trip); the load x[0] may fail, so it stays where the body uses it.
        f = run(
            PRE
            + """
    setp.eq.s32 %p9, %r1, 0;
    mul.lo.s32 %r3, %r2, 12;
    ld.global.b32 %r5, [%rd1];
    mov.b32 %r21, 0;
LOOP:
    add.s32 %r4, %r3, %r21;
    add.s32 %r6, %r4, %r5;
    mul.wide.s32 %rd2, %r6, 4;
    add.s64 %rd3, %rd1, %rd2;
    @%p9 st.global.b32 [%rd3], %r21;
    add.s32 %r21, %r21, 1;
    setp.lt.s32 %p13, %r21, %r2;
    @%p13 bra LOOP;
    ret;
"""
        )
        self.assertEqual(f.refusals, [])
        body = f.roles[0]["body"]
        (loop,) = [s for s in body if s["op"] == "while"]
        inside = [s["expr"] for s in statements(loop["body"]) if s["op"] == "let"]
        before = [s["expr"] for s in body if s["op"] == "let"]

        def twelve(es):
            return any(e.get("o") == "mul" and e["b"].get("v") == 12 for e in es)

        self.assertTrue(twelve(before))
        self.assertFalse(twelve(inside))
        self.assertTrue(any(e["e"] == "load" for e in inside))
        self.assertEqual(kir_errors(f), [])

    def test_not_bound_before_the_loop_from_a_branch(self):
        # The same n * 12 used only under `if n > 5` in the body stays in that branch:
        # Lean evaluates it (and its wrap check) only when the branch is taken (R1).
        f = run(
            PRE
            + """
    setp.eq.s32 %p9, %r1, 0;
    setp.gt.s32 %p2, %r2, 5;
    mul.lo.s32 %r3, %r2, 12;
    mov.b32 %r21, 0;
LOOP:
    @!%p2 bra SKIP;
    add.s32 %r4, %r3, %r21;
    mul.wide.s32 %rd2, %r4, 4;
    add.s64 %rd3, %rd1, %rd2;
    @%p9 st.global.b32 [%rd3], %r21;
SKIP:
    add.s32 %r21, %r21, 1;
    setp.lt.s32 %p13, %r21, %r2;
    @%p13 bra LOOP;
    ret;
"""
        )
        self.assertEqual(f.refusals, [])
        body = f.roles[0]["body"]
        (loop,) = [s for s in body if s["op"] == "while"]
        (arm,) = [a for s in loop["body"] if s["op"] == "if" for a in (s["then"], s["else"])
                  if any(x["op"] == "event" for x in a)]  # fmt: skip
        twelve = lambda ss: any(  # noqa: E731
            s["op"] == "let"
            and s["expr"].get("o") == "mul"
            and s["expr"]["b"].get("v") == 12
            for s in ss
        )
        self.assertFalse(twelve(body))
        self.assertTrue(twelve(arm))
        self.assertEqual(kir_errors(f), [])


class Threads(unittest.TestCase):
    def test_masked_store_per_family(self):
        body = (
            PRE
            + """
    setp.lt.s32 %p1, %r1, %r2;
    mul.wide.s32 %rd2, %r1, 4;
    add.s64 %rd3, %rd1, %rd2;
    mov.b32 %r3, 0;
    @%p1 st.global.b32 [%rd3], %r3;
    ret;
"""
        )
        tlx = run(body)
        (ev,) = events(tlx, "gstore")
        self.assertEqual(ev["offsets"]["shape"], [128])  # one event over the threads
        self.assertEqual(ev["mask"]["t"], "cmp")
        cute = run(body, family="cute")
        loops = [s for s in cute.roles[0]["body"] if s["op"] == "for"]
        self.assertEqual(len(loops), 1)  # a thread loop with the thread's mask as `if`
        self.assertEqual(loops[0]["ub"]["v"], 128)
        self.assertEqual(loops[0]["body"][-1]["op"], "if")
        self.assertEqual(kir_errors(tlx) + kir_errors(cute), [])

    def test_replicated_load_once_per_thread_class(self):
        # Each warpgroup half reads all of x[n + 0..1] (thread t: x[n + t/64 % 2], under
        # n > 0): the Triton event is over one thread per class, threads 0 and 64; the
        # elements, all P0-1 sees, are those of the 128 loads. x[t] keeps 128 threads.
        f = run(
            PRE
            + """
    shr.u32 %r3, %r1, 6;
    and.b32 %r4, %r3, 1;
    add.s32 %r5, %r4, %r2;
    mul.wide.s32 %rd2, %r5, 4;
    add.s64 %rd3, %rd1, %rd2;
    setp.gt.s32 %p1, %r2, 0;
    @%p1 ld.global.b32 %r6, [%rd3];
    mul.wide.u32 %rd4, %r1, 4;
    add.s64 %rd5, %rd1, %rd4;
    ld.global.b32 %r7, [%rd5];
    add.s32 %r8, %r6, %r7;
    st.global.b32 [%rd5+1024], %r8;
    ret;
"""
        )
        self.assertEqual(f.refusals, [])
        rep, own = events(f, "gload")
        self.assertEqual(rep["offsets"]["shape"], [2])
        self.assertEqual(own["offsets"]["shape"], [128])
        loads = [o for e, _t, o in evaluate(f, {"n": 3}) if e == "gload"]
        self.assertEqual([sorted(o) for o in loads], [[3, 4], list(range(128))])
        self.assertEqual(kir_errors(f), [])

    def test_uniform_predicate_is_an_if(self):
        f = run(
            PRE
            + """
    setp.gt.s32 %p1, %r2, 0;
    setp.eq.s32 %p2, %r1, 0;
    and.pred %p3, %p1, %p2;
    @%p3 st.global.b32 [%rd1], %r2;
    ret;
"""
        )
        (s,) = [s for s in f.roles[0]["body"] if s["op"] != "let"]
        self.assertEqual(s["op"], "if")  # n > 0, then thread 0's single store
        self.assertEqual(s["then"][0]["offsets"]["shape"], [1])

    def test_elect_issues_once_per_warp(self):
        f = run(
            PRE
            + """
    elect.sync %r3|%p1, -1;
    shr.u32 %r4, %r1, 5;
    setp.eq.s32 %p2, %r4, 2;
    and.pred %p3, %p2, %p1;
    @%p3 st.global.b32 [%rd1], %r2;
    @%p1 red.global.add.u32 [%rd1+4], 1;
    ret;
"""
        )
        st, red = events(f)
        self.assertEqual(st["offsets"]["shape"], [1])  # warp 2's elected lane only
        self.assertEqual(red["ev"], "gatomic")
        self.assertEqual(
            red["offsets"]["shape"], [128]
        )  # one per warp: 4 lanes masked in
        self.assertEqual(kir_errors(f), [])

    def test_h1_elect_with_a_lane_condition(self):
        f = run(
            PRE
            + """
    elect.sync %r3|%p1, -1;
    setp.lt.u32 %p2, %r1, 16;
    and.pred %p3, %p2, %p1;
    @%p3 st.global.b32 [%rd1], %r2;
    ret;
"""
        )
        self.assertIn("depends on the lane", f.refusals[0]["msg"])
        f = run(
            PRE
            + """
    elect.sync %r3|%p1, -1;
    mov.u32 %r4, %laneid;
    mul.wide.u32 %rd2, %r4, 4;
    add.s64 %rd3, %rd1, %rd2;
    @%p1 st.global.b32 [%rd3], %r2;
    ret;
"""
        )
        self.assertIn("depends on which lane is elected", f.refusals[0]["msg"])

    def test_h2_elect_not_concretized_in_a_slot(self):
        f = run(
            PRE
            + """
    elect.sync %r3|%p1, -1;
    selp.b32 %r4, 1, 0, %p1;
    mov.b32 %r5, 0;
    mov.b32 %r6, 0;
LOOP:
    add.s32 %r5, %r5, %r4;
    add.s32 %r6, %r6, 1;
    setp.lt.s32 %p2, %r6, %r2;
    @%p2 bra LOOP;
    mul.wide.s32 %rd2, %r5, 4;
    add.s64 %rd3, %rd1, %rd2;
    st.global.b32 [%rd3], %r2;
    ret;
"""
        )
        self.assertIn("elect.sync picks is carried", f.refusals[0]["msg"])

    def test_h3_collective_on_part_of_a_warp(self):
        f = run(
            PRE
            + """
    mov.u32 %r4, %laneid;
    setp.lt.u32 %p1, %r4, 16;
    @!%p1 bra SKIP;
    shfl.sync.idx.b32 %r5, %r1, 0, 31, -1;
SKIP:
    ret;
"""
        )
        self.assertIn("only part of warp(s)", f.refusals[0]["msg"])
        f = run(
            PRE
            + """
    setp.lt.s32 %p1, %r1, %r2;
    @!%p1 bra SKIP;
    vote.sync.ballot.b32 %r5, %p1, -1;
SKIP:
    ret;
"""
        )
        (a,) = [s for s in statements(f.roles[0]["body"]) if s["op"] == "assert"]
        self.assertIn("all lanes of a warp or none", a["msg"])

    def test_h3_runtime_check_per_thread_under_cute(self):
        # The CuTe policy asserts per thread that its lane agrees with lane
        # 0 of its warp (one assert in a thread loop, not one conjunct per warp); n
        # splitting a warp fails it, whole warps (or none) pass.
        f = run(
            PRE
            + """
    setp.lt.s32 %p1, %r1, %r2;
    @!%p1 bra SKIP;
    vote.sync.ballot.b32 %r5, %p1, -1;
SKIP:
    ret;
""",
            family="cute",
        )
        self.assertEqual(f.refusals, [])
        (loop,) = [s for s in f.roles[0]["body"] if s["op"] == "for"]
        self.assertEqual(loop["body"][-1]["op"], "assert")
        self.assertEqual(kir_errors(f), [])
        for n, fails in ((64, False), (40, True), (0, False), (127, True)):
            got = [t for t in evaluate(f, {"n": n}) if t[0] == "assert"]
            self.assertEqual(bool(got), fails, n)

    def test_shfl_vote_popc(self):
        f = run(
            PRE
            + """
    shr.u32 %r3, %r1, 5;
    shfl.sync.idx.b32 %r4, %r3, 0, 31, -1;
    shfl.sync.down.b32 %r5, %r1, 1, 31, -1;
    setp.lt.s32 %p1, %r5, %r2;
    vote.sync.ballot.b32 %r6, %p1, -1;
    popc.b32 %r7, %r6;
    add.s32 %r8, %r7, %r4;
    mul.wide.s32 %rd2, %r8, 4;
    add.s64 %rd3, %rd1, %rd2;
    st.global.b32 [%rd3], %r2;
    ret;
"""
        )
        self.assertEqual(f.refusals, [])
        # The ballot reads every lane's shuffled value (a table): per-thread events.
        (loop,) = [s for s in f.roles[0]["body"] if s["op"] == "for"]
        self.assertEqual(loop["body"][-1]["ev"], "gstore")
        self.assertEqual(kir_errors(f), [])

    def test_branches(self):
        f = run(
            PRE
            + """
    setp.lt.s32 %p1, %r1, 64;
    mov.b32 %r3, 1;
    @%p1 bra A;
    mov.b32 %r3, 2;
A:
    setp.gt.s32 %p2, %r2, 5;
    @%p2 bra B;
    add.s32 %r3, %r3, %r2;
    st.global.b32 [%rd1+8], %r2;
B:
    mul.wide.s32 %rd2, %r3, 4;
    add.s64 %rd3, %rd1, %rd2;
    st.global.b32 [%rd3], %r2;
    ret;
"""
        )
        body = f.roles[0]["body"]
        ifs = [s for s in body if s["op"] == "if"]
        self.assertEqual(len(ifs), 1)  # n > 5 is uniform: a KIR if; tid < 64 a select
        self.assertEqual(kir_errors(f), [])

    def test_loop_is_a_while(self):
        f = run(
            PRE
            + """
    mov.b32 %r3, 0;
    mov.b32 %r4, %r1;
LOOP:
    add.s32 %r4, %r4, 128;
    add.s32 %r3, %r3, 1;
    setp.lt.s32 %p1, %r3, %r2;
    @%p1 bra LOOP;
    mul.wide.s32 %rd2, %r4, 4;
    add.s64 %rd3, %rd1, %rd2;
    st.global.b32 [%rd3], %r2;
    ret;
""",
            max_iters=77,
        )
        (w,) = [s for s in f.roles[0]["body"] if s["op"] == "while"]
        self.assertEqual(w["max_iters"], 77)
        self.assertEqual(kir_errors(f), [])

    def test_loop_carried_data_accumulator(self):
        # a carried register the body turns into data (a sum of the values of the float
        # tensor x) is Data at the loop header: the loop translates, and a root the sum
        # reaches is refused there, not the loop
        acc = (
            PRE
            + """
    mov.b32 %r3, 0;
    mov.b32 %r20, 0;
LOOP:
    mul.wide.s32 %rd2, %r3, 4;
    add.s64 %rd3, %rd1, %rd2;
    ld.global.b32 %r22, [%rd3];
    add.s32 %r20, %r20, %r22;
    add.s32 %r3, %r3, 1;
    setp.lt.s32 %p1, %r3, %r2;
    @%p1 bra LOOP;
    STORE
    ret;
"""
        )
        f = run(acc.replace("STORE", "st.global.b32 [%rd1], %r20;"), floats=("x",))
        self.assertEqual(f.refusals, [])
        self.assertEqual(kir_errors(f), [])
        f = run(acc.replace("STORE", "mul.wide.s32 %rd4, %r20, 4;\n    add.s64 %rd5, %rd1, %rd4;\n"
                                     "    st.global.b32 [%rd5], %r1;"), floats=("x",))  # fmt: skip
        self.assertEqual(len(f.refusals), 1)
        self.assertIn("reaches a global address", f.refusals[0]["msg"])
        self.assertNotIn("becomes data", f.refusals[0]["msg"])

    def test_loop_leaving_to_two_blocks(self):
        # A break (i == n) and the loop's test (i < 10) leave to different blocks, which
        # store at different offsets: the exit selector after the `while` goes to the
        # block of the exit taken.
        f = run(
            PRE
            + """
    mov.b32 %r3, 0;
    setp.eq.s32 %p8, %r1, 0;
LOOP:
    add.s32 %r3, %r3, 1;
    setp.eq.s32 %p1, %r3, %r2;
    @%p1 bra BREAK;
    setp.lt.s32 %p2, %r3, 10;
    @%p2 bra LOOP;
    @%p8 st.global.b32 [%rd1+4], %r3;
    bra.uni END;
BREAK:
    @%p8 st.global.b32 [%rd1], %r3;
END:
    ret;
"""
        )
        self.assertEqual((f.refusals, kir_errors(f)), ([], []))
        body = f.roles[0]["body"]
        ops = [s["op"] for s in body if s["op"] in ("while", "for", "if")]
        self.assertEqual(ops[:2], ["while", "if"])
        for n, offset in ((3, 0), (10, 0), (11, 1), (20, 1), (0, 1)):
            with self.subTest(n=n):
                stores = [t for t in evaluate(f, {"x": 1, "n": n}) if t[0] == "gstore"]
                self.assertEqual(stores, [("gstore", "x", [offset])])

    def test_counted_loop_is_a_for(self):
        body = (
            PRE
            + """
    mov.b32 %r3, 0;
    mov.b32 %r5, 0;
LOOP:
    add.s32 %r5, %r5, %r1;
    add.s32 %r3, %r3, 2;
    setp.lt.s32 %p1, %r3, UB;
    @%p1 bra LOOP;
    mul.wide.s32 %rd2, %r5, 4;
    add.s64 %rd3, %rd1, %rd2;
    st.global.b32 [%rd3+%s], %r3;
    ret;
"""
        )
        f = run(body.replace("UB", "7").replace("+%s", ""))
        loops = [s for s in f.roles[0]["body"] if s["op"] in ("for", "while")]
        loop = loops[0]  # then the per-thread store's thread loop
        self.assertEqual(
            (loop["op"], loop["lb"]["v"], loop["ub"]["v"], loop["step"]["v"]),
            ("for", 0, 7, 2),
        )
        self.assertEqual(kir_errors(f), [])
        f = run(
            body.replace("UB", "%r2").replace("+%s", "")
        )  # a runtime bound: no proof
        self.assertEqual(
            [s["op"] for s in f.roles[0]["body"] if s["op"] in ("for", "while")][0],
            "while",
        )

    def test_partition_refinement(self):
        body = (
            PRE
            + """
    shr.u32 %r3, %r1, 5;
    setp.eq.s32 %p1, %r3, 0;
    @!%p1 bra W;
    st.global.b32 [%rd1], %r2;
W:
    ret;
"""
        )
        cute = run(body, family="cute")
        self.assertEqual(
            [(r["name"], r["warps"]) for r in cute.roles],
            [("warps0_0", 1), ("warps1_3", 3)],
        )
        tlx = run(body)
        self.assertEqual([r["name"] for r in tlx.roles], ["default"])

    def test_partition_refinement_by_a_carried_entry_value(self):
        # A loop-carried value that starts at a per-warp value (warp w starts at w & 1,
        # as a CuTe warpgroup starts its pipeline state at its own stage) and decides
        # the loop's exit: CuTe splits the role into the runs of warps that agree, each
        # with a uniform loop; Triton keeps one role.
        body = (
            PRE
            + """
    shr.u32 %r3, %r1, 5;
    and.b32 %r5, %r3, 1;
LOOP:
    add.s32 %r5, %r5, 2;
    setp.lt.s32 %p1, %r5, 6;
    @%p1 bra LOOP;
    st.global.b32 [%rd1], %r5;
    ret;
"""
        )
        cute = run(body, family="cute")
        self.assertEqual(
            [(r["name"], r["warps"]) for r in cute.roles],
            [("warps0_0", 1), ("warps1_1", 1), ("warps2_2", 1), ("warps3_3", 1)],
        )
        self.assertEqual(kir_errors(cute), [])

    def test_predicated_metadata_load_stays_in_its_select_arm(self):
        f = run(
            """
    mov.u32 %r1, %tid.x;
    ld.param.b32 %r2, [k_param_2];
    ld.param.u64 %rd1, [k_param_0];
    ld.param.u64 %rd4, [k_param_1];
    setp.lt.s32 %p1, %r1, %r2;
    mul.wide.s32 %rd2, %r1, 4;
    add.s64 %rd3, %rd4, %rd2;
    mov.b32 %r4, 0;
    @%p1 ld.global.u32 %r4, [%rd3];
    mul.wide.s32 %rd5, %r4, 4;
    add.s64 %rd6, %rd1, %rd5;
    st.global.b32 [%rd6], %r2;
    ret;
""",
            ptrs=("x", "meta"),
        )
        self.assertTrue(f.tensors["meta"]["metadata"])

        def loads_outside_arms(node, arm=False):
            if not isinstance(node, dict):
                return 0
            n = int(node.get("e") == "load" and not arm)
            for k in ("a", "b", "c"):
                sub = node.get(k)
                n += loads_outside_arms(
                    sub, arm or (node.get("e") == "select" and k in "ab")
                )
            return n + sum(loads_outside_arms(i, arm) for i in node.get("index", []))

        for s in statements(f.roles[0]["body"]):
            for v in s.values():
                self.assertEqual(loads_outside_arms(v), 0, s)
        self.assertEqual(kir_errors(f), [])

    def test_special_registers(self):
        f = run(
            PRE
            + """
    mov.u32 %r3, %ctaid.x;
    mov.u32 %r4, %nctaid.y;
    mov.u32 %r5, %cluster_ctarank;
    mov.u32 %r6, %ntid.x;
    add.s32 %r7, %r3, %r4;
    add.s32 %r7, %r7, %r5;
    add.s32 %r7, %r7, %r6;
    setp.eq.s32 %p1, %r1, 0;
    mul.wide.s32 %rd2, %r7, 4;
    add.s64 %rd3, %rd1, %rd2;
    @%p1 st.global.b32 [%rd3], %r2;
    ret;
""",
            cluster=(2, 1, 1),
            family="cute",
        )
        text = str(f.roles[0]["body"])
        self.assertIn("'e': 'pid', 'w': 32, 'axis': 0", text)
        self.assertIn("'e': 'nprog', 'w': 32, 'axis': 1", text)
        self.assertIn("'o': 'urem'", text)  # the CTA rank in a cluster of 2
        f = run(PRE + "    mov.u32 %r3, %warpid;\n    ret;\n")
        self.assertIn("%warpid may change", f.refusals[0]["msg"])


class MaskConjuncts(unittest.TestCase):
    """interp._conjuncts: the parts split_mask sorts into thread-uniform and thread-varying."""

    A = E.cmp("ne", E.LANE, E.const(0, 32))  # thread-varying
    B = E.cmp("sle", E.var("n", 32), E.const(0, 32))  # uniform
    C = E.cmp("ne", E.WARP, E.const(1, 32))

    def test_negated_or_splits(self):
        A, B, C, nt = self.A, self.B, self.C, E.not1
        nor = nt(E.bin("or", A, B))
        self.assertEqual(interp._conjuncts(nor), [nt(A), nt(B)])
        self.assertEqual(interp._conjuncts(nt(E.bin("or", E.bin("or", A, B), C))),
                         [nt(A), nt(B), nt(C)])  # fmt: skip
        self.assertEqual(interp._conjuncts(E.and1(C, nor)), [C, nt(A), nt(B)])
        # not(not a | b) = a & not b
        self.assertEqual(interp._conjuncts(nt(E.bin("or", nt(A), B))), [A, nt(B)])

    def test_others_stay_whole(self):
        # a disjunction, a negated conjunction or xor, and a negated disjunction with an
        # elect symbol (its parts would be conjuncts on the elected lane)
        A, B, nt = self.A, self.B, E.not1
        for m in (E.bin("or", A, B), nt(E.and1(A, B)), nt(E.bin("xor", A, B)),
                  nt(E.bin("or", nt(E.ELECT), B))):  # fmt: skip
            self.assertEqual(interp._conjuncts(m), [m])

    def test_integer_or_equal_to_zero_splits(self):
        # LLVM's `rank == 0 && lane == 0` on integers: (rank | lane) == 0, or the negation
        # of (rank | lane) != 0 (`@p bra` past the body): rank == 0 and lane == 0
        rank, z = E.var("rank", 32), E.const(0, 32)
        both = E.bin("or", rank, E.LANE)
        want = [E.cmp("eq", rank, z), E.cmp("eq", E.LANE, z)]
        self.assertEqual(interp._conjuncts(E.cmp("eq", both, z)), want)
        self.assertEqual(interp._conjuncts(E.not1(E.cmp("ne", both, z))), want)
        self.assertEqual(interp._conjuncts(E.cmp("eq", E.bin("or", both, E.WARP), z)),
                         want + [E.cmp("eq", E.WARP, z)])  # fmt: skip
        # equal to another constant, an and, a not-equal: whole
        for m in (E.cmp("eq", both, E.const(1, 32)), E.cmp("eq", E.bin("and", rank, E.LANE), z),
                  E.cmp("ne", both, z)):  # fmt: skip
            self.assertEqual(interp._conjuncts(m), [m])

    def test_cta_and_lane_condition_of_an_event(self):
        # a wait under `(cta_rank | lane) == 0` (a CuTe scheduler's): issued by lane 0 under
        # the CTA's rank, not refused for a lane condition that depends on runtime values
        f = run(PRE + """
    mov.u32 %r5, %cluster_ctarank;
    mov.u32 %r10, smem;
    setp.eq.s32 %p12, %r1, 0;
    @%p12 mbarrier.init.shared::cta.b64 [%r10], 1;
    bar.sync 0;
    and.b32 %r6, %r1, 31;
    or.b32 %r7, %r5, %r6;
    setp.ne.s32 %p1, %r7, 0;
    @%p1 bra DONE;
    mbarrier.arrive.shared::cta.b64 _, [%r10];
{
    .reg .pred P1;
W:
    mbarrier.try_wait.parity.shared::cta.b64 P1, [%r10], 0;
    @!P1 bra.uni W;
}
DONE:
    ret;
""", threads=32, cluster=(2, 1, 1))  # fmt: skip
        self.assertEqual((f.refusals, kir_errors(f)), ([], []))
        (wait,) = [s for s in statements(f.roles[0]["body"]) if s.get("ev") == "wait"]
        (gate,) = [s for s in statements(f.roles[0]["body"]) if s["op"] == "if"
                   and any(x.get("ev") == "wait" for x in statements(s["then"]))]  # fmt: skip
        # the CTA rank's part a KIR `if` (thread-uniform), the lane's the wait's issuer
        self.assertFalse(
            {"%lane", "%warp", "%t"} & set(json.dumps(gate["cond"]).split('"'))
        )
        self.assertIn(wait, list(statements(gate["then"])))


class DivergentLoops(unittest.TestCase):
    """Loops whose edges some of the threads that run them take (run_loop): each thread
    runs its own iterations under its activity; a loop whose control is uniform under a
    thread-varying guard stays a uniform loop under the guard's mask."""

    STRIDED = (
        PRE
        + """
    setp.ge.s32 %p1, %r1, %r2;
    @%p1 bra DONE;
    mov.u32 %r3, %r1;
LOOP:
    mul.wide.s32 %rd2, %r3, 4;
    add.s64 %rd3, %rd1, %rd2;
    st.global.b32 [%rd3], %r2;
    add.s32 %r3, %r3, 32;
    setp.lt.s32 %p2, %r3, %r2;
    @%p2 bra LOOP;
DONE:
    ret;
"""
    )

    @staticmethod
    def stores(f, n):
        return sorted(
            o for t in evaluate(f, {"n": n}) if t[0] == "gstore" for o in t[2]
        )

    def test_per_thread_strided_loop(self):
        # `for (i = tid; i < n; i += 32) x[i] = ...`: every element once
        for family in ("ttgir", "cute"):
            f = run(self.STRIDED, family, threads=32)
            self.assertEqual((f.refusals, kir_errors(f)), ([], []), family)
            for n in (70, 10, 0):
                self.assertEqual(self.stores(f, n), list(range(n)), (family, n))

    def test_trip_counts_after_the_loop(self):
        # each thread leaves the loop with its own trip count, read after it
        f = run(
            PRE
            + """
    mov.u32 %r4, 0;
    setp.ge.s32 %p1, %r1, %r2;
    @%p1 bra DONE;
    mov.u32 %r3, %r1;
LOOP:
    add.s32 %r4, %r4, 1;
    add.s32 %r3, %r3, 32;
    setp.lt.s32 %p2, %r3, %r2;
    @%p2 bra LOOP;
DONE:
    mul.wide.s32 %rd2, %r4, 4;
    add.s64 %rd3, %rd1, %rd2;
    st.global.b32 [%rd3], %r2;
    ret;
""",
            threads=32,
        )
        self.assertEqual((f.refusals, kir_errors(f)), ([], []))
        for n in (70, 10):
            want = sorted(-(-(n - t) // 32) if t < n else 0 for t in range(32))
            self.assertEqual(self.stores(f, n), want, n)

    def test_back_edge_in_the_middle_of_the_body(self):
        # a thread that takes the first back edge skips the rest of the iteration
        f = run(
            PRE
            + """
    setp.ge.s32 %p1, %r1, %r2;
    @%p1 bra DONE;
    mov.u32 %r3, %r1;
LOOP:
    add.s32 %r3, %r3, 32;
    and.b32 %r6, %r3, 64;
    setp.ne.s32 %p3, %r6, 0;
    setp.lt.s32 %p4, %r3, %r2;
    and.pred %p5, %p3, %p4;
    @%p5 bra LOOP;
    mul.wide.s32 %rd2, %r3, 4;
    add.s64 %rd3, %rd1, %rd2;
    st.global.b32 [%rd3], %r2;
    setp.lt.s32 %p2, %r3, %r2;
    @%p2 bra LOOP;
DONE:
    ret;
""",
            threads=32,
        )
        self.assertEqual((f.refusals, kir_errors(f)), ([], []))

        def simulate(n):
            out = []
            for t in range(32):
                if t >= n:
                    continue
                i = t
                while True:
                    i += 32
                    if i & 64 and i < n:
                        continue
                    out.append(i)
                    if not i < n:
                        break
            return sorted(out)

        for n in (300, 70, 5):
            self.assertEqual(self.stores(f, n), simulate(n), n)

    def test_exit_inside_an_if_before_an_event(self):
        # a thread that leaves at an exit inside an `if` runs neither the event after the
        # `if`'s join nor any later trip: the exit edge ends its activity (act = 0), as each
        # thread's own run of the loop does
        f = run(
            PRE
            + """
    setp.ge.s32 %p1, %r1, %r2;
    @%p1 bra DONE;
    mov.u32 %r3, %r1;
LOOP:
    add.s32 %r3, %r3, 32;
    and.b32 %r6, %r3, 96;
    setp.eq.s32 %p3, %r6, 0;
    @%p3 bra JOIN;
    and.b32 %r7, %r3, 32;
    setp.ne.s32 %p4, %r7, 0;
    @%p4 bra DONE;
JOIN:
    mul.wide.s32 %rd2, %r3, 4;
    add.s64 %rd3, %rd1, %rd2;
    st.global.b32 [%rd3], %r2;
    setp.lt.s32 %p2, %r3, %r2;
    @%p2 bra LOOP;
DONE:
    ret;
""",
            threads=32,
        )
        self.assertEqual((f.refusals, kir_errors(f)), ([], []))

        def simulate(n):
            out = []
            for t in range(min(n, 32)):
                i = t
                while True:
                    i += 32
                    if i & 96 and i & 32:
                        break
                    out.append(i)
                    if not i < n:
                        break
            return sorted(out)

        for n in (300, 100, 40, 5):
            self.assertEqual(self.stores(f, n), simulate(n), n)
        # every edge, the exit too, ends the activity of the threads that took it (the
        # regions also put what follows an exit under its negated condition)
        (loop,) = [s for s in f.roles[0]["body"] if s["op"] == "while"]
        lets = [s for s in statements(loop["body"]) if s["op"] == "let"]
        tooks = sorted(
            {s["var"].split("_")[0] for s in lets if s["var"].startswith("took")}
        )
        ended = {
            t
            for t in tooks
            for s in lets
            if re.fullmatch(r"act\d+_\d+", s["var"]) and s["expr"].get("e") == "select"
            and t + "_" in json.dumps(s["expr"]["c"])
        }  # fmt: skip
        self.assertGreater(len(tooks), 1)
        self.assertEqual(ended, set(tooks))

    def test_edge_threads_fixed_before_the_edge_assigns(self):
        # the threads that take an edge (`took`) are recorded before the edge assigns the
        # loop's registers, which the edge's condition may read: in the latch, the `took`
        # let comes before every carried register's assignment
        f = run(self.STRIDED, threads=32)
        (loop,) = [s for s in f.roles[0]["body"] if s["op"] == "while"]
        lets = [s for s in statements(loop["body"]) if s["op"] == "let"]
        took = next(i for i, s in enumerate(lets) if s["var"].startswith("took"))
        # the counter's per-thread slots (c1_<lane>), which the edges assign
        counter = [i for i, s in enumerate(lets) if re.fullmatch(r"c\d+_\d+", s["var"])]
        self.assertTrue(counter)
        self.assertLess(took, min(counter))

    def test_uniform_loop_under_a_thread_varying_guard(self):
        # the loop's trips do not depend on the thread: a uniform loop under the guard
        f = run(
            PRE
            + """
    setp.ge.s32 %p1, %r1, %r2;
    @%p1 bra DONE;
    mov.u32 %r3, 0;
LOOP:
    mad.lo.s32 %r5, %r1, 4, %r3;
    mul.wide.s32 %rd2, %r5, 4;
    add.s64 %rd3, %rd1, %rd2;
    st.global.b32 [%rd3], %r2;
    add.s32 %r3, %r3, 1;
    setp.lt.s32 %p2, %r3, 4;
    @%p2 bra LOOP;
DONE:
    ret;
""",
            threads=32,
        )
        self.assertEqual((f.refusals, kir_errors(f)), ([], []))
        lets = {s["var"] for s in statements(f.roles[0]["body"]) if s["op"] == "let"}
        self.assertFalse([v for v in lets if v.startswith("act")])  # not divergent
        self.assertEqual(self.stores(f, 5), list(range(20)))

    def test_synchronization_in_a_divergent_loop_is_refused(self):
        # a barrier its threads take apart: refused (bar.sync by its own rule; an
        # mbarrier arrival by the divergent loop's)
        bar = self.STRIDED.replace(
            "    st.global.b32 [%rd3], %r2;\n",
            "    st.global.b32 [%rd3], %r2;\n    bar.sync 0;\n",
        )
        f = run(bar, threads=32)
        self.assertIn("differs between the lanes of a warp", f.refusals[0]["msg"])
        arrive = self.STRIDED.replace(
            "    setp.ge.s32 %p1, %r1, %r2;\n",
            "    mov.u32 %r10, smem;\n    setp.eq.s32 %p12, %r1, 0;\n"
            "    @%p12 mbarrier.init.shared::cta.b64 [%r10], 32;\n"
            "    setp.ge.s32 %p1, %r1, %r2;\n",
        ).replace("    st.global.b32 [%rd3], %r2;\n",
                  "    st.global.b32 [%rd3], %r2;\n"
                  "    mbarrier.arrive.shared::cta.b64 _, [%r10];\n")  # fmt: skip
        f = run(arrive, threads=32)
        self.assertRegex(
            f.refusals[0]["msg"], r"divergent loop\) and its body has \['arrive'\]"
        )
        # so are the counter words' events (KIR change 35), whose spins and adds pair across
        # the role's threads
        self.assertLessEqual({"ctr_init", "ctr_add", "ctr_wait"}, interp._SYNC_EVENTS)


_META = """
    mov.u32 %r1, %tid.x;
    ld.param.b32 %r2, [k_param_2];
    ld.param.u64 %rd1, [k_param_0];
    ld.param.u64 %rd4, [k_param_1];
    mov.b32 %r4, 0;
"""


class LazyLets(unittest.TestCase):
    # KIR change 42: a value evaluated only inside select arms (a predicated instruction's
    # result, a selp operand) that an instruction computed, or that the roots share, is bound
    # by a lazy let: evaluated at a read, so only where its arm is chosen, as inline

    def lazy(self, f):
        return [
            s
            for r in f.roles
            for s in statements(r["body"])
            if s["op"] == "let" and s.get("lazy")
        ]

    def selp(self, body):
        return run(
            _META + body + "    ret;\n", family="cute", ptrs=("x", "meta"), threads=32
        )

    def test_predicated_value(self):
        # r4 = n > 5 ? n + 2147483645 : 0, stored at x[r4] and x[r4 + 1]: one lazy let
        # computes the add, read by both; it wraps only where n > 5
        f = self.selp("""
    setp.gt.s32 %p1, %r2, 5;
    @%p1 add.s32 %r4, %r2, 2147483645;
    setp.eq.s32 %p2, %r1, 0;
    mul.wide.s32 %rd5, %r4, 4;
    add.s64 %rd6, %rd1, %rd5;
    @%p2 st.global.b32 [%rd6], %r2;
    add.s32 %r5, %r4, 1;
    mul.wide.s32 %rd7, %r5, 4;
    add.s64 %rd8, %rd1, %rd7;
    @%p2 st.global.b32 [%rd8], %r2;
""")
        self.assertEqual(kir_errors(f), [])
        (g,) = self.lazy(f)
        self.assertEqual((g["expr"]["e"], g["expr"]["o"]), ("bin", "add"))
        var = json.dumps({"e": "var", "w": 32, "name": g["var"]})
        reads = [s for s in statements(f.roles[0]["body"]) if var in json.dumps(s)]
        self.assertEqual(
            [s.get("ev") or s["op"] for s in reads], ["gstore", "let"]
        )  # r4, r5
        trace = evaluate(f, {"n": 3})
        self.assertNotIn(("overflow", "add"), trace)
        self.assertEqual([t[2] for t in trace if t[0] == "gstore"], [[0], [1]])
        self.assertIn(("overflow", "add"), evaluate(f, {"n": 6}))

    def test_selp_operands(self):
        # selp's operands, computed before it: n + 2147483645 (wraps for n > 2), meta[n] (an
        # unpredicated load), 7 / n; each read only where its selp chooses it (n > 5, n < 0,
        # n != 0), as inline: no wrap, no division by zero where not chosen, but the load's
        # access is an event of its own at the instruction (P0-1 checks it)
        f = self.selp("""
    add.s32 %r6, %r2, 2147483645;
    setp.gt.s32 %p1, %r2, 5;
    selp.b32 %r4, %r6, 0, %p1;
    mul.wide.s32 %rd2, %r2, 4;
    add.s64 %rd3, %rd4, %rd2;
    ld.global.u32 %r7, [%rd3];
    setp.lt.s32 %p3, %r2, 0;
    selp.b32 %r5, %r7, %r4, %p3;
    div.s32 %r8, 7, %r2;
    setp.ne.s32 %p4, %r2, 0;
    selp.b32 %r9, %r8, 1, %p4;
    add.s32 %r10, %r5, %r9;
    setp.eq.s32 %p2, %r1, 0;
    mul.wide.s32 %rd5, %r10, 4;
    add.s64 %rd6, %rd1, %rd5;
    @%p2 st.global.b32 [%rd6], %r2;
""")
        self.assertEqual(kir_errors(f), [])
        # n + 2147483645, n > 5 and the selp of them (an operand of another selp), meta[n], 7 / n
        self.assertEqual(sorted(g["expr"]["e"] for g in self.lazy(f)),
                         ["bin", "bin", "cmp", "load", "select"])  # fmt: skip
        meta = {"meta": [9, 9]}
        trace = evaluate(f, {"n": 0}, metadata=meta)  # 7 / 0 and the wrap: not chosen
        self.assertEqual([t for t in trace if t[0] != "gload"], [("gstore", "x", [1])])
        trace = evaluate(f, {"n": 3}, metadata=meta)  # meta[3]: accessed, never read
        self.assertIn(("gload", "meta", [3]), trace)
        self.assertNotIn("meta_oob", [t[0] for t in trace])
        self.assertEqual([t for t in trace if t[0] == "gstore"], [("gstore", "x", [2])])
        trace = evaluate(f, {"n": 6}, metadata=meta)  # chosen: the wrap, as inline
        self.assertIn(("overflow", "add"), trace)

    def test_address_copy(self):
        # n + 2147483645 (wraps for n > 2) is a selp operand twice: in r4 (n > 5), an address,
        # and in r7 (n > 3), only a store's predicate. The address reads the lazy let's copy,
        # the one marked (translate.mark_addr): its wrap counts only where r4 reads it
        f = self.selp("""
    add.s32 %r6, %r2, 2147483645;
    setp.gt.s32 %p1, %r2, 5;
    selp.b32 %r4, %r6, 0, %p1;
    setp.gt.s32 %p4, %r2, 3;
    selp.b32 %r7, %r6, 0, %p4;
    setp.eq.s32 %p2, %r1, 0;
    setp.ne.s32 %p5, %r7, 0;
    and.pred %p6, %p2, %p5;
    @%p6 st.global.b32 [%rd1], %r2;
    mul.wide.s32 %rd5, %r4, 4;
    add.s64 %rd6, %rd1, %rd5;
    @%p2 st.global.b32 [%rd6], %r2;
""")
        self.assertEqual(kir_errors(f), [])
        lazy = {g["var"]: g for g in self.lazy(f)}
        (a,) = [v for v in lazy if v.endswith("_a")]
        self.assertTrue(lazy[a]["expr"].get("addr"))
        self.assertFalse(lazy[a[:-2]]["expr"].get("addr"))
        trace = evaluate(f, {"n": 4})  # r7 reads it, r4 does not: no wrap
        self.assertNotIn(("overflow", "add"), trace)
        self.assertEqual(
            [t for t in trace if t[0] == "gstore"], [("gstore", "x", [0])] * 2
        )
        self.assertIn(("overflow", "add"), evaluate(f, {"n": 6}))

    def test_plain_let_after_lazy(self):
        # x = n + 2147483645 is first a selp operand (a lazy let), then read unconditionally
        # by an address whose store needs x > 0: a plain let binds it there, as without the
        # lazy let, and its wrap counts where that let is evaluated, though the store does not
        # run (x < 0 once it wraps)
        f = self.selp("""
    add.s32 %r6, %r2, 2147483645;
    setp.gt.s32 %p1, %r2, 5;
    selp.b32 %r4, %r6, 0, %p1;
    setp.eq.s32 %p2, %r1, 0;
    mul.wide.s32 %rd5, %r4, 4;
    add.s64 %rd6, %rd1, %rd5;
    @%p2 st.global.b32 [%rd6], %r2;
    setp.gt.s32 %p5, %r6, 0;
    mul.wide.s32 %rd7, %r6, 4;
    add.s64 %rd8, %rd1, %rd7;
    and.pred %p6, %p2, %p5;
    @%p6 st.global.b32 [%rd8], %r2;
""")
        self.assertEqual(kir_errors(f), [])
        lazy = {g["var"] for g in self.lazy(f)}
        plain = [s for s in statements(f.roles[0]["body"]) if s["op"] == "let" and not s.get("lazy")
                 and s["expr"].get("e") == "var" and s["expr"]["name"] in lazy]  # fmt: skip
        self.assertEqual(len(plain), 1)
        trace = evaluate(f, {"n": 3})
        self.assertIn(("overflow", "add"), trace)
        self.assertEqual([t for t in trace if t[0] == "gstore"], [("gstore", "x", [0])])


ARM_HEAD = """
    mov.u32 %r1, %tid.x;
    ld.param.u64 %rd1, [k_param_0];
    ld.param.b32 %r2, [k_param_1];
    mov.u32 %r10, smem;
    setp.eq.s32 %p12, %r1, 0;
    @%p12 mbarrier.init.shared::cta.b64 [%r10], 1;
    bar.sync 0;
"""
ARM_LOOP = """    mov.u32 %r3, 0;
LOOP:
    mbarrier.arrive.shared::cta.b64 _, [%r10];
BODY    add.s32 %r3, %r3, 1;
    setp.lt.s32 %p2, %r3, %r2;
    @%p2 bra LOOP;
"""


def arm_stores(trace):
    return sorted(o for t in trace if t[0] == "gstore" for o in t[2])


class OneThreadArms(unittest.TestCase):
    """A masked If's arm that one thread may run is translated as that thread
    (Translator._run_masked_arm): a lane-0 loop's values stay uniform, so its trips and
    synchronization events are that thread's, not a divergent loop's."""

    # thread 0 runs `for (i = tid; i < n; i += 32) { x[i] = n; arrive(bar) }`; the loop's
    # counter starts at tid, so translated over the warp it differs between the lanes
    LANE0 = (
        PRE
        + """
    mov.u32 %r10, smem;
    setp.eq.s32 %p12, %r1, 0;
    @%p12 mbarrier.init.shared::cta.b64 [%r10], 1;
    bar.sync 0;
    setp.GUARD.s32 %p1, %r1, BOUND;
    @%p1 bra DONE;
    mov.u32 %r3, %r1;
LOOP:
    mul.wide.s32 %rd2, %r3, 4;
    add.s64 %rd3, %rd1, %rd2;
    st.global.b32 [%rd3], %r2;
    mbarrier.arrive.shared::cta.b64 _, [%r10];
    add.s32 %r3, %r3, 32;
    setp.lt.s32 %p2, %r3, %r2;
    @%p2 bra LOOP;
DONE:
    ret;
"""
    )

    def test_lane_zero_loop(self):
        f = run(self.LANE0.replace("GUARD", "ne").replace("BOUND", "0"), threads=32)
        self.assertEqual((f.refusals, kir_errors(f)), ([], []))
        lets = {s["var"] for s in statements(f.roles[0]["body"]) if s["op"] == "let"}
        self.assertFalse([v for v in lets if v.startswith("act")])  # not divergent
        trace = evaluate(f, {"n": 70})
        self.assertEqual(sorted(o for t in trace if t[0] == "gstore" for o in t[2]),
                         [0, 32, 64])  # fmt: skip
        self.assertEqual(sum(1 for t in trace if t[0] == "arrive"), 3)

    def test_lane_zero_loop_over_loaded_bounds(self):
        # thread 0 loops until m[i] == 0 (a metadata load at the counter, guarded by the
        # arm's mask without its thread condition: a uniform exit)
        body = """
    mov.u32 %r1, %tid.x;
    ld.param.u64 %rd1, [k_param_0];
    ld.param.u64 %rd4, [k_param_1];
    ld.param.b32 %r2, [k_param_2];
    mov.u32 %r10, smem;
    setp.eq.s32 %p12, %r1, 0;
    @%p12 mbarrier.init.shared::cta.b64 [%r10], 1;
    bar.sync 0;
    setp.ne.s32 %p1, %r1, 0;
    @%p1 bra DONE;
    mov.u32 %r3, 0;
LOOP:
    mbarrier.arrive.shared::cta.b64 _, [%r10];
    mul.wide.s32 %rd5, %r3, 4;
    add.s64 %rd6, %rd4, %rd5;
    ld.global.u32 %r5, [%rd6];
    add.s32 %r3, %r3, 1;
    setp.ne.s32 %p2, %r5, 0;
    @%p2 bra LOOP;
DONE:
    ret;
"""
        f = run(body, ptrs=("x", "m"), threads=32)
        self.assertEqual((f.refusals, kir_errors(f)), ([], []))
        trace = evaluate(f, {"n": 5}, metadata={"m": {0: 1, 1: 1, 2: 1, 3: 0}})
        self.assertEqual(sum(1 for t in trace if t[0] == "arrive"), 4)

    # review (G1-B child C): lanes outside the arm, a loop no thread enters, the arm's
    # uniform part and thread condition, its issuer, elected lanes
    def test_lanes_outside_the_arm_load_nothing(self):
        body = (
            """
    mov.u32 %r1, %tid.x;
    ld.param.u64 %rd1, [k_param_0];
    ld.param.u64 %rd4, [k_param_1];
    ld.param.b32 %r2, [k_param_2];
    mov.u32 %r10, smem;
    setp.eq.s32 %p12, %r1, 0;
    @%p12 mbarrier.init.shared::cta.b64 [%r10], 1;
    bar.sync 0;
    mov.u32 %r5, 0;
    setp.gt.u32 %p3, %r1, 1;
    @%p3 bra DONE;
    setp.eq.s32 %p1, %r1, 1;
    @%p1 bra JOIN;
    mov.u32 %r20, %tid.x;
    mul.wide.u32 %rd5, %r20, 4;
    add.s64 %rd6, %rd4, %rd5;
    ld.global.u32 %r5, [%rd6];
"""
            + ARM_LOOP.replace("BODY", "")
            + """JOIN:
    mul.wide.s32 %rd7, %r5, 4;
    add.s64 %rd8, %rd1, %rd7;
    st.global.b32 [%rd8], %r2;
DONE:
    ret;
"""
        )
        for fam in ("ttgir", "cute"):
            f = run(body, family=fam, ptrs=("x", "m"), threads=32)
            self.assertEqual(f.refusals, [])
            trace = evaluate(f, {"n": 2}, metadata={"m": {0: 0}})
            self.assertFalse([t for t in trace if t[0] == "meta_oob"], (fam, trace))

    def test_lanes_outside_the_arm_load_nothing_in_its_loop(self):
        # as above, with lane 0's load of m[tid] in the arm's loop (a loop slot's value)
        body = """
    mov.u32 %r1, %tid.x;
    ld.param.u64 %rd1, [k_param_0];
    ld.param.u64 %rd4, [k_param_1];
    ld.param.b32 %r2, [k_param_2];
    mov.u32 %r10, smem;
    setp.eq.s32 %p12, %r1, 0;
    @%p12 mbarrier.init.shared::cta.b64 [%r10], 1;
    bar.sync 0;
    mov.u32 %r5, 0;
    setp.gt.u32 %p3, %r1, 1;
    @%p3 bra DONE;
    setp.eq.s32 %p1, %r1, 1;
    @%p1 bra JOIN;
    mov.u32 %r3, 0;
LOOP:
    mov.u32 %r20, %tid.x;
    mul.wide.u32 %rd5, %r20, 4;
    add.s64 %rd6, %rd4, %rd5;
    ld.global.u32 %r5, [%rd6];
    mbarrier.arrive.shared::cta.b64 _, [%r10];
    add.s32 %r3, %r3, 1;
    setp.lt.s32 %p2, %r3, %r2;
    @%p2 bra LOOP;
JOIN:
    mul.wide.s32 %rd7, %r5, 4;
    add.s64 %rd8, %rd1, %rd7;
    st.global.b32 [%rd8], %r2;
DONE:
    ret;
"""
        for fam in ("ttgir", "cute"):
            f = run(body, family=fam, ptrs=("x", "m"), threads=32)
            self.assertEqual(f.refusals, [])
            trace = evaluate(f, {"n": 2}, metadata={"m": {0: 0}})
            self.assertFalse([t for t in trace if t[0] == "meta_oob"], (fam, trace))

    def test_lanes_outside_the_arm_divide_by_nothing(self):
        # lane 0's arm divides n by 1 - tid (re-read in the arm): 1 there, 0 in lane 1,
        # which runs no part of the arm, so the division's guard keeps lane 1 out
        body = (
            ARM_HEAD
            + """    mov.u32 %r5, 0;
    setp.ne.s32 %p1, %r1, 0;
    @%p1 bra JOIN;
    mov.u32 %r3, 0;
LOOP:
    mov.u32 %r20, %tid.x;
    sub.s32 %r21, 1, %r20;
    div.u32 %r5, %r2, %r21;
    mbarrier.arrive.shared::cta.b64 _, [%r10];
    add.s32 %r3, %r3, 1;
    setp.lt.s32 %p2, %r3, %r2;
    @%p2 bra LOOP;
JOIN:
    mul.wide.u32 %rd7, %r5, 4;
    add.s64 %rd8, %rd1, %rd7;
    st.global.b32 [%rd8], %r2;
    ret;
"""
        )
        f = run(body, threads=32)
        self.assertEqual((f.refusals, kir_errors(f)), ([], []))
        self.assertEqual(arm_stores(evaluate(f, {"n": 2})), [0] * 31 + [2])

    def test_registers_the_arm_leaves_keep_their_values(self):
        # after lane 0's arm every thread stores x[tid]: tid, which the arm does not write,
        # keeps its value from before the arm (not the join's select of lane 0's 0)
        body = (
            ARM_HEAD
            + """    setp.ne.s32 %p1, %r1, 0;
    @%p1 bra JOIN;
"""
            + ARM_LOOP.replace("BODY", "")
            + """JOIN:
    mul.wide.u32 %rd7, %r1, 4;
    add.s64 %rd8, %rd1, %rd7;
    st.global.b32 [%rd8], %r2;
    ret;
"""
        )
        f = run(body, threads=32)
        self.assertEqual((f.refusals, kir_errors(f)), ([], []))
        (st,) = events(f, "gstore")
        self.assertNotIn("select", json.dumps(st["offsets"]))
        self.assertEqual(arm_stores(evaluate(f, {"n": 2})), list(range(32)))

    def test_no_loop_where_no_thread_enters(self):
        body = """
    mov.u32 %r1, %tid.x;
    ld.param.u64 %rd1, [k_param_0];
    ld.param.u64 %rd4, [k_param_1];
    ld.param.b32 %r2, [k_param_2];
    setp.eq.s32 %p5, %r1, 0;
    setp.gt.s32 %p6, %r2, 2;
    and.pred %p7, %p5, %p6;
    @!%p7 bra DONE;
    mov.u32 %r4, 0;
INNER:
    add.s32 %r4, %r4, 1;
    mul.wide.u32 %rd7, %r4, 4;
    add.s64 %rd8, %rd4, %rd7;
    ld.global.u32 %r5, [%rd8];
    setp.ne.s32 %p2, %r5, 0;
    @%p2 bra INNER;
    mul.wide.u32 %rd9, %r4, 4;
    add.s64 %rd10, %rd1, %rd9;
    st.global.b32 [%rd10], %r2;
DONE:
    ret;
"""
        f = run(body, ptrs=("x", "m"), threads=32)
        self.assertEqual(f.refusals, [])
        m = {0: 5, 1: 5, 2: 0, 3: 0}
        self.assertEqual(arm_stores(evaluate(f, {"n": 5}, metadata={"m": m})), [2])
        self.assertEqual(evaluate(f, {"n": 2}, metadata={"m": m}), [])

    def test_uniform_part_gates_the_arm(self):
        body = (
            ARM_HEAD.replace("    bar.sync 0;\n", "")
            + """    setp.eq.s32 %p5, %r1, 0;
    setp.gt.s32 %p6, %r2, 2;
    and.pred %p7, %p5, %p6;
    @!%p7 bra DONE;
    mov.u32 %r3, %r1;
LOOP:
    mul.wide.s32 %rd2, %r3, 4;
    add.s64 %rd3, %rd1, %rd2;
    st.global.b32 [%rd3], %r2;
    add.s32 %r3, %r3, 32;
    setp.lt.s32 %p2, %r3, %r2;
    @%p2 bra LOOP;
DONE:
    ret;
"""
        )
        f = run(body, threads=32)
        self.assertEqual(f.refusals, [])
        self.assertEqual(arm_stores(evaluate(f, {"n": 2})), [])
        self.assertEqual(arm_stores(evaluate(f, {"n": 70})), [0, 32, 64])

    def test_thread_condition_in_a_divergent_loop(self):
        body = """
    mov.u32 %r1, %tid.x;
    ld.param.u64 %rd1, [k_param_0];
    ld.param.b32 %r2, [k_param_1];
    mov.u32 %r3, 0;
    add.s32 %r9, %r2, %r1;
OUTER:
    setp.ne.s32 %p1, %r1, 0;
    @%p1 bra SKIP;
    mov.u32 %r4, 0;
INNER:
    mul.wide.u32 %rd7, %r3, 4;
    add.s64 %rd8, %rd1, %rd7;
    st.global.b32 [%rd8], %r4;
    add.s32 %r4, %r4, 1;
    setp.lt.s32 %p2, %r4, 2;
    @%p2 bra INNER;
SKIP:
    add.s32 %r3, %r3, 1;
    setp.lt.s32 %p3, %r3, %r9;
    @%p3 bra OUTER;
    ret;
"""
        f = run(body, threads=32)
        self.assertEqual(f.refusals, [])
        self.assertEqual(arm_stores(evaluate(f, {"n": 2})), [0, 0, 1, 1])

    def test_issuer_is_not_thread_0(self):
        for reread, want in ((False, [33, 65, 97]), (True, [33, 33, 33])):
            st = (
                "    mov.u32 %r21, %tid.x;\n    mul.wide.u32 %rd2, %r21, 4;\n"
                if reread
                else "    mul.wide.s32 %rd2, %r3, 4;\n"
            )
            body = (
                ARM_HEAD
                + """    setp.ne.s32 %p1, %r1, 33;
    @%p1 bra DONE;
    mov.u32 %r3, %r1;
LOOP:
"""
                + st
                + """    add.s64 %rd3, %rd1, %rd2;
    st.global.b32 [%rd3], %r2;
    mbarrier.arrive.shared::cta.b64 _, [%r10];
    add.s32 %r3, %r3, 32;
    setp.lt.s32 %p2, %r3, %r2;
    @%p2 bra LOOP;
DONE:
    ret;
"""
            )
            f = run(body, threads=64)
            self.assertEqual(f.refusals, [])
            trace = evaluate(f, {"n": 100})
            self.assertEqual(
                (arm_stores(trace), sum(t[0] == "arrive" for t in trace)), (want, 3)
            )

    def test_elected_lane_arm_stays_refused(self):
        body = """
    mov.u32 %r1, %tid.x;
    ld.param.b32 %r2, [k_param_1];
    ld.param.u64 %rd1, [k_param_0];
    elect.sync %r9|%p9, -1;
    @!%p9 bra DONE;
    mov.u32 %r3, 0;
LOOP:
    mul.wide.u32 %rd2, %r1, 4;
    add.s64 %rd3, %rd1, %rd2;
    st.global.b32 [%rd3], %r2;
    add.s32 %r3, %r3, 1;
    setp.lt.s32 %p2, %r3, %r2;
    @%p2 bra LOOP;
DONE:
    ret;
"""
        self.assertTrue(run(body, threads=32).refusals)

    def test_elected_lane_before_the_arm(self):
        # an elect.sync's predicate computed before thread 0's arm guards a store in it:
        # which lane is elected is unspecified, so the store stays elect-dependent (refused
        # with a lane condition, H1), not issued by thread 0 as if it were the elected lane
        body = self.LANE0.replace("GUARD", "ne").replace("BOUND", "0")
        body = body.replace(
            "    bar.sync 0;\n", "    bar.sync 0;\n    elect.sync %r9|%p9, -1;\n"
        )
        body = body.replace(
            "    st.global.b32 [%rd3], %r2;\n", "    @%p9 st.global.b32 [%rd3], %r2;\n"
        )
        f = run(body, threads=32)
        self.assertRegex(f.refusals[0]["msg"] if f.refusals else "",
                         r"an event under elect.sync is also guarded by a condition that "
                         r"depends on the lane")  # fmt: skip
        for fam in ("ttgir", "cute"):  # (also in a CuTe role)
            self.assertTrue(run(body, family=fam, threads=32).refusals, fam)

    def test_two_threads_stay_a_divergent_loop(self):
        # threads 0 and 1 may run it: a divergent loop, its arrive refused as before
        f = run(self.LANE0.replace("GUARD", "gt").replace("BOUND", "1"), threads=32)
        self.assertRegex(
            f.refusals[0]["msg"], r"divergent loop\) and its body has \['arrive'\]"
        )


class Review(unittest.TestCase):
    """Regressions found by adversarial reviews (values checked with evaluate())."""

    def store_offset(self, f, n, **kw):
        (st,) = [t for t in evaluate(f, {"n": n}, **kw) if t[0] == "gstore"]
        return st[2]

    def test_if_joining_at_the_back_edge_merges(self):
        # Both arms branch back to the header: join CONTINUE, r6 += 1 or 2 per trip.
        f = run(
            PRE
            + """
    mov.b32 %r3, 0;
    mov.b32 %r6, 0;
LOOP:
    setp.ge.s32 %p0, %r3, %r2;
    @%p0 bra OUT;
    add.s32 %r3, %r3, 1;
    setp.gt.s32 %p1, %r2, 5;
    @%p1 bra A;
    add.s32 %r6, %r6, 1;
    bra.uni LOOP;
A:
    add.s32 %r6, %r6, 2;
    bra.uni LOOP;
OUT:
    mul.wide.s32 %rd2, %r6, 4;
    add.s64 %rd3, %rd1, %rd2;
    st.global.b32 [%rd3], %r2;
    ret;
""",
            threads=32,
        )
        self.assertEqual(kir_errors(f), [])
        self.assertEqual(self.store_offset(f, 3), [3] * 32)
        self.assertEqual(self.store_offset(f, 7), [14] * 32)

    def test_value_of_the_elected_lane_is_not_lane_0s(self):
        # An event operand, or a branch, that depends on which lane elect.sync picks is
        # refused rather than evaluated for lane 0 (H1/H2), in both families.
        operand = """
    elect.sync %r3|%p1, -1;
    and.b32 %r4, %r1, 31;
    selp.b32 %r5, 32, 0, %p1;
    add.s32 %r6, %r4, %r5;
    mul.wide.u32 %rd2, %r6, 4;
    add.s64 %rd3, %rd1, %rd2;
    st.global.b32 [%rd3], %r2;
    ret;
"""
        branch = """
    elect.sync %r3|%p1, -1;
    and.b32 %r4, %r1, 31;
    selp.b32 %r5, %r4, 0, %p1;
    setp.ne.s32 %p2, %r5, 0;
    @!%p2 bra SKIP;
    st.global.b32 [%rd1], %r2;
SKIP:
    ret;
"""
        for fam in ("ttgir", "cute"):
            f = run(PRE + operand, family=fam, threads=32)
            self.assertIn(
                "depends on which lane elect.sync picks", f.refusals[0]["msg"]
            )
            f = run(PRE + branch, family=fam, threads=32)  # was folded away: no store
            self.assertIn("another condition on the elected lane", f.refusals[0]["msg"])

    def test_divergent_exit_in_a_nested_uniform_if(self):
        f = run(
            PRE
            + """
    and.b32 %r4, %r1, 31;
    mov.b32 %r3, 0;
LOOP:
    setp.lt.u32 %p1, %r4, 16;
    @%p1 bra A;
    setp.gt.s32 %p2, %r2, 5;
    @%p2 bra OUT;
    bra NEXT;
A:
    setp.gt.s32 %p3, %r2, 7;
    @%p3 bra OUT;
NEXT:
    add.s32 %r3, %r3, 1;
    setp.lt.s32 %p4, %r3, 10;
    @%p4 bra LOOP;
OUT:
    mul.wide.s32 %rd2, %r3, 4;
    add.s64 %rd3, %rd1, %rd2;
    st.global.b32 [%rd3], %r2;
    ret;
""",
            threads=32,
        )
        # A divergent loop (run_loop): each lane runs its own iterations, the lanes of
        # the uniform arm exit at its own test; each stores at its own trip count.
        self.assertEqual(f.refusals, [])
        self.assertEqual(kir_errors(f), [])
        for n, want in ((6, [10] * 16 + [0] * 16), (9, [0] * 32), (0, [10] * 32)):
            stores = [
                o for t in evaluate(f, {"n": n}) if t[0] == "gstore" for o in t[2]
            ]
            self.assertEqual(sorted(stores), sorted(want), n)

    def test_uniform_if_slot_is_declared_without_branch_names(self):
        # r3, live after the join, is a loop's carried slot inside the taken arm.
        f = run(
            PRE
            + """
    mov.b32 %r3, 0;
    setp.gt.s32 %p1, %r2, 0;
    @%p1 bra BODY;
    bra.uni J;
BODY:
    mov.b32 %r5, 0;
LOOP:
    add.s32 %r3, %r3, 4;
    add.s32 %r5, %r5, 1;
    setp.lt.s32 %p2, %r5, %r2;
    @%p2 bra LOOP;
J:
    mul.wide.s32 %rd2, %r3, 4;
    add.s64 %rd3, %rd1, %rd2;
    st.global.b32 [%rd3], %r2;
    ret;
""",
            threads=32,
        )
        self.assertEqual(kir_errors(f), [])
        self.assertEqual(self.store_offset(f, 3), [12] * 32)
        self.assertEqual(self.store_offset(f, -1), [0] * 32)

    def test_masked_lane_table_reads_no_off_lane(self):
        # if (lane < n) r = meta[lane]; shfl: the per-lane lets of r run unconditionally,
        # so a lane outside the mask must not load (an empty meta has no element 0).
        f = run(
            """
    mov.u32 %r1, %tid.x;
    ld.param.b32 %r2, [k_param_2];
    ld.param.u64 %rd1, [k_param_0];
    ld.param.u64 %rd4, [k_param_1];
    and.b32 %r3, %r1, 31;
    mov.b32 %r4, 0;
    setp.lt.s32 %p1, %r3, %r2;
    @!%p1 bra SKIP;
    mul.wide.s32 %rd2, %r3, 4;
    add.s64 %rd3, %rd4, %rd2;
    ld.global.u32 %r4, [%rd3];
SKIP:
    shfl.sync.idx.b32 %r5, %r4, 0, 31, -1;
    setp.eq.s32 %p2, %r1, 0;
    mul.wide.s32 %rd5, %r5, 4;
    add.s64 %rd6, %rd1, %rd5;
    @%p2 st.global.b32 [%rd6], %r2;
    ret;
""",
            family="cute",
            ptrs=("x", "meta"),
            threads=32,
        )
        self.assertEqual(kir_errors(f), [])
        self.assertEqual(self.store_offset(f, 0, metadata={"meta": []}), [0])
        self.assertEqual(self.store_offset(f, 2, metadata={"meta": [9, 8]}), [9])

    def test_address_from_a_scanned_offset(self):
        # x + 4 * (meta[lane] + meta[lane - 1]) - 4 (a tl.cumsum step through shfl.up):
        # the address is lane-varying through a shuffled load, so it is a table of one
        # address per lane, which mem.peel takes apart (was refused as a transformed
        # address).
        body = """
    ld.param.u64 %rd1, [k_param_0];
    ld.param.u64 %rd2, [k_param_1];
    mov.u32 %r1, %tid.x;
    and.b32 %r2, %r1, 31;
    mul.wide.u32 %rd3, %r2, 4;
    add.s64 %rd4, %rd2, %rd3;
    ld.global.b32 %r3, [%rd4];
    shfl.sync.up.b32 %r4, %r3, 1, 0, -1;
    setp.eq.b32 %p1, %r2, 0;
    selp.b32 %r5, 0, %r4, %p1;
    add.s32 %r6, %r5, %r3;
    mad.wide.s32 %rd5, %r6, 4, %rd1;
    add.s64 %rd6, %rd5, -4;
    st.global.b32 [%rd6], %r2;
    ret;
"""
        meta = [1, 0, 2, 5] + [0] * 28
        want = [meta[n] + (meta[n - 1] if n else 0) - 1 for n in range(32)]
        for fam in ("ttgir", "cute"):
            f = run(body, family=fam, ptrs=("x", "meta"), threads=32)
            self.assertEqual(f.refusals, [])
            self.assertEqual(kir_errors(f), [])
            got = [t[2] for t in evaluate(f, {"n": 0}, metadata={"meta": meta})
                   if t[0] == "gstore"]  # fmt: skip
            self.assertEqual(got, [[o] for o in want])

    def test_select_arm_side_conditions_are_dead(self):
        # R1: a predicated (or branch-local) value is a select arm; its address wrap and
        # its metadata load or division happen only where the arm is chosen.
        pred = (
            PRE
            + """
    mov.b32 %r3, 0;
    setp.gt.s32 %p1, %r2, 5;
    @%p1 add.s32 %r3, %r2, 2147483645;
    setp.eq.s32 %p2, %r1, 0;
    mul.wide.s32 %rd2, %r3, 4;
    add.s64 %rd3, %rd1, %rd2;
    @%p2 st.global.b32 [%rd3], %r2;
    ret;
"""
        )
        for fam in ("ttgir", "cute"):
            f = run(pred, family=fam, threads=32)
            self.assertNotIn(("overflow", "add"), evaluate(f, {"n": 3}))  # not run
            self.assertIn(("overflow", "add"), evaluate(f, {"n": 6}))
        branch = """
    mov.u32 %r1, %tid.x;
    ld.param.b32 %r2, [k_param_2];
    ld.param.u64 %rd1, [k_param_0];
    ld.param.u64 %rd4, [k_param_1];
    mov.b32 %r4, 0;
    mov.b32 %r6, 0;
    setp.gt.s32 %p1, %r2, 1000;
    @!%p1 bra J;
    ld.global.u32 %r5, [%rd4];
    div.u32 %r4, %r5, %r2;
    add.s32 %r6, %r2, 2147483645;
J:
    add.s32 %r7, %r4, %r6;
    setp.eq.s32 %p2, %r1, 0;
    mul.wide.s32 %rd5, %r7, 4;
    add.s64 %rd6, %rd1, %rd5;
    @%p2 st.global.b32 [%rd6], %r2;
    ret;
"""
        f = run(branch, family="cute", ptrs=("x", "meta"), threads=32)
        self.assertEqual(kir_errors(f), [])
        trace = evaluate(f, {"n": 3}, metadata={"meta": []})
        self.assertEqual([t for t in trace if t[0] != "gstore"], [])  # no load, wrap
        self.assertEqual(trace[-1][2], [0])


def _wraps(e, env: dict) -> tuple[list, int]:
    """(the add/sub/mul/shl/trunc nodes of e whose signed result wraps (what an addr mark
    reports) on the variable values env, outside the sign extensions ashr(shl(x, k), k2)
    translate.mark_addr skips; e's value, evaluated exactly on the way)."""
    out = []

    def go(x):
        k, w = x[0], E.width(x)
        if k == "const":
            return x[2]
        if k == "var":
            return env[x[2]]
        if k == "ext":
            v = go(x[3])
            return v if x[2] else v & ((1 << E.width(x[3])) - 1)
        if k == "trunc":
            v = go(x[2])
            r = E._wrap(v, w)
            if r != v:
                out.append(x)
            return r
        if k == "select":
            return go(x[3]) if go(x[2]) else go(x[4])
        if k == "cmp":
            a, b = go(x[2]), go(x[3])
            if x[1][0] == "u":
                m = (1 << E.width(x[2])) - 1
                a, b = a & m, b & m
            op = {"eq": "__eq__", "ne": "__ne__", "lt": "__lt__", "le": "__le__",
                  "gt": "__gt__", "ge": "__ge__"}[x[1].lstrip("su")]  # fmt: skip
            return int(getattr(a, op)(b))
        op, a, b = x[2], x[3], x[4]
        if op == "ashr" and a[0] == "bin" and a[2] == "shl" and E.is_const(a[4]) \
                and E.is_const(b) and a[4][2] <= b[2]:  # fmt: skip
            return E._wrap(go(a[3]) << a[4][2], w) >> b[2]
        va, vb = go(a), go(b)
        ua, ub = va & ((1 << w) - 1), vb & ((1 << w) - 1)
        full = {"add": va + vb, "sub": va - vb, "mul": va * vb,
                "shl": va << ub if ub < w else 0, "lshr": ua >> ub if ub < w else 0,
                "ashr": va >> min(ub, w - 1), "and": va & vb, "or": va | vb,
                "xor": va ^ vb, "smin": min(va, vb), "smax": max(va, vb),
                "umin": min(ua, ub), "umax": max(ua, ub)}[op]  # fmt: skip
        r = E._wrap(full, w)
        if op in ("add", "sub", "mul", "shl") and r != full:
            out.append(x)
        return r

    return out, go(e)


class MoreExpansions(unittest.TestCase):
    """mul.hi at 16 and 64 bits, packed 16-bit lanes, bfind, dp2a, add/sub.sat, mul24,
    sad, cvt.sat and prmt's modes against brute force; the mul.hi and add/sub.sat
    expansions have no node an address mark would report, the others only
    where the result does not fit."""

    def setUp(self):
        self.rng = random.Random(11)

    def test_narrow_index_of_a_load_is_lowered(self):
        # a load's index computed at 16 bits: its index is lowered too, so only KIR widths
        # remain (the load itself is 32 bits wide)
        idx = E.ext(E.bin("add", E.var("h", 16), E.const(65535, 16)), 64, signed=False)
        sym = E.lower_narrow(E.load("t", idx, 32))
        self.assertTrue(all(E.width(x) in E.KIR_WIDTHS for x in _walk(sym)))
        self.assertEqual(sym[0], "load")

    def test_mul_hi_16_and_64_bits(self):
        for w in (16, 64):
            edge = [0, 1, 2, (1 << (w - 1)) - 1, 1 << (w - 1), (1 << w) - 1]
            vals = edge + [self.rng.getrandbits(w) for _ in range(150)]
            if w == 64:
                vals.append(1418980313362273202)  # ceil(2**64 / 13): x // 13
            a, b = E.var("a", w), E.var("b", w)
            for signed in (False, True):
                sym = E.lower_narrow(E.mul_hi(a, b, signed))
                self.assertTrue(all(E.width(x) in E.KIR_WIDTHS for x in _walk(sym)))
                for x in vals:
                    for y in vals[:: 7 if w == 64 else 3]:
                        sx, sy = (E._wrap(v, w) if signed else v for v in (x, y))
                        want = ((sx * sy) >> w) & ((1 << w) - 1)
                        self.assertEqual(
                            E.mul_hi(E.const(x, w), E.const(y, w), signed)[2]
                            & ((1 << w) - 1),
                            want,
                        )
                        env = {"a": E._wrap(x, 64), "b": E._wrap(y, 64)}
                        if w == 16:  # lowered: the i32 zero extensions
                            env = {"a": x, "b": y}
                        wraps, v = _wraps(sym, env)
                        self.assertEqual(wraps, [], (w, signed, x, y))
                        self.assertEqual(v & ((1 << w) - 1), want)

    def test_packed_lanes_bfind_dp2a(self):
        for _ in range(400):
            a, b, c = (self.rng.getrandbits(32) for _ in range(3))
            lo, hi = (x[2] & 0xFFFF for x in E.lanes16(E.const(a, 32)))
            self.assertEqual((lo, hi), (a & 0xFFFF, a >> 16))
            packed = E.pack16(E.const(b >> 16, 16), E.const(c >> 16, 16))
            self.assertEqual(packed[2] & 0xFFFFFFFF, (c >> 16 << 16) | (b >> 16))
            for hmode in (False, True):
                for sa in (False, True):
                    for sb in (False, True):
                        h = [E._wrap(a >> 16 * j, 16) if sa else a >> 16 * j & 0xFFFF
                             for j in range(2)]  # fmt: skip
                        k = 2 if hmode else 0
                        by = [E._wrap(b >> 8 * (k + j), 8) if sb else b >> 8 * (k + j) & 255
                              for j in range(2)]  # fmt: skip
                        got = E.dp2a(c32(a), c32(b), c32(c), hmode, sa, sb)
                        want = (c + h[0] * by[0] + h[1] * by[1]) & 0xFFFFFFFF
                        self.assertEqual(u32(got), want)
            for w in (32, 64):
                x = self.rng.getrandbits(w) >> self.rng.randrange(w + 1)
                for signed in (False, True):
                    v = E._wrap(x, w) if signed else x
                    y = ~v if v < 0 else v
                    for shiftamt in (False, True):
                        want = 0xFFFFFFFF if y == 0 else (
                            w - y.bit_length() if shiftamt else y.bit_length() - 1)  # fmt: skip
                        got = E.bfind(E.const(x, w), signed, shiftamt)
                        self.assertEqual(u32(got), want)

    def fits(self, sym, env: dict, want: int, w: int = 32) -> None:
        """sym evaluates to want modulo 2**w, and an address mark reports a node of it
        exactly when want does not fit a signed i32."""
        wraps, v = _wraps(sym, env)
        self.assertEqual(v & ((1 << w) - 1), want & ((1 << w) - 1))
        self.assertEqual(wraps != [], not -(2**31) <= want < 2**31, (env, want))

    def test_sat_mul24_sad(self):
        edge = [0, 1, 2, 5, 0x7FFFFF, 0x800000, 0xFFFFFF, 0x1000000, 0x7FFFFFFF,
                0x80000000, 0xFFFFFFFB, 0xFFFFFFFF]  # fmt: skip
        vals = edge + [self.rng.getrandbits(32) for _ in range(30)]
        a, b, c = (E.var(n, 32) for n in "abc")
        for x in vals:
            for y in vals:
                sx, sy = E._wrap(x, 32), E._wrap(y, 32)
                for sub in (False, True):  # add/sub.sat.s32: never a wrap
                    want = max(min(sx - sy if sub else sx + sy, 2**31 - 1), -(2**31))
                    self.fits(E.add_sat(a, b, sub), {"a": sx, "b": sy}, want)
                    self.assertEqual(E.add_sat(c32(x), c32(y), sub)[2], want)
                z = vals[(x ^ y) % len(vals)]
                for signed in (False, True):
                    # mul24: the 24-bit fields' product; .lo wraps as mul.lo does
                    fx, fy = (
                        E._wrap(v, 24) if signed else v & 0xFFFFFF for v in (x, y)
                    )
                    for hi, want in ((False, fx * fy), (True, fx * fy >> 16)):
                        env = {"a": sx, "b": sy}
                        self.fits(E.mul24(a, b, hi, signed), env, want)
                        got = E.mul24(c32(x), c32(y), hi, signed)
                        self.assertEqual(u32(got), want & 0xFFFFFFFF)
                    # sad: c + |a - b| by the type, computed where only the sum wraps
                    rx, ry, rz = (E._wrap(v, 32) if signed else v for v in (x, y, z))
                    want = rz + abs(rx - ry)
                    env = {"a": sx, "b": sy, "c": E._wrap(z, 32)}
                    self.fits(E.sad(a, b, c, signed), env, want)
                    self.assertEqual(u32(E.sad(c32(x), c32(y), c32(z), signed)),
                                     want & 0xFFFFFFFF)  # fmt: skip
        for w in (16, 64):  # sad at the other widths: values; no wrap on small operands
            m = (1 << w) - 1
            ws = [0, 1, 7, (1 << (w - 1)) - 1, 1 << (w - 1), m]
            ws += [self.rng.getrandbits(w) for _ in range(12)]
            av, bv, cv = (E.var(n, w) for n in "abc")
            for signed in (False, True):
                sym = E.lower_narrow(E.sad(av, bv, cv, signed))
                for x in ws:
                    for y in ws:
                        for z in ws[:6]:
                            rx, ry, rz = (
                                E._wrap(v, w) if signed else v for v in (x, y, z)
                            )
                            want = rz + abs(rx - ry)
                            env = {n: (v if w == 16 else E._wrap(v, 64))
                                   for n, v in zip("abc", (x, y, z))}  # fmt: skip
                            wraps, v = _wraps(sym, env)
                            self.assertEqual(v & m, want & m)
                            if w == 16 or all(abs(e) < 2**61 for e in env.values()):
                                self.assertEqual(wraps, [], (w, signed, x, y, z))

    def test_cvt_sat(self):
        # every pair of integer types: the source value clamped to the destination's
        # range; only a truncation to u32 of a 64-bit value of 2**31 or more is lossy
        for sk, sw, dk, dw in itertools.product("su", (8, 16, 32, 64), repeat=2):
            rw = max(sw, 32)  # the source register
            ss, ds = sk == "s", dk == "s"
            lo, hi = (
                (-(1 << (dw - 1)), (1 << (dw - 1)) - 1) if ds else (0, (1 << dw) - 1)
            )
            sym = E.lower_narrow(E.cvt_sat(E.var("a", rw), dw, ds, sw, ss))
            edge = [0, 1, (1 << (sw - 1)) - 1, 1 << (sw - 1), (1 << sw) - 1]
            for x in edge + [self.rng.getrandbits(sw) for _ in range(40)]:
                junk = self.rng.getrandbits(rw - sw) << sw if rw > sw else 0
                v = E._wrap(x, sw) if ss else x
                want = max(min(v, hi), lo)
                got = E.cvt_sat(E.const(x | junk, rw), dw, ds, sw, ss)
                self.assertEqual(got[2] & ((1 << dw) - 1), want & ((1 << dw) - 1))
                wraps, r = _wraps(sym, {"a": E._wrap(x | junk, rw)})
                self.assertEqual(r & ((1 << dw) - 1), want & ((1 << dw) - 1))
                lossy = sw == 64 and dw == 32 and not ds and want >= 2**31
                self.assertEqual(wraps != [], lossy, (sk, sw, dk, dw, x))

    def test_prmt_modes(self):
        # the ISA's selections by name: forward and backward 4 extract (bytes c, c +- 1,
        # ...), replicate 8 and 16, edge clamp left and right; constant or runtime c
        pick = {"f4e": lambda c, i: c + i, "b4e": lambda c, i: (c - i) % 8,
                "rc8": lambda c, i: c, "ecl": max, "ecr": min,
                "rc16": lambda c, i: 2 * (c & 1) + (i & 1)}  # fmt: skip
        cv = E.var("c", 32)
        for _ in range(60):
            a, b, c = (self.rng.getrandbits(32) for _ in range(3))
            src = (b << 32 | a).to_bytes(8, "little")
            for mode, f in pick.items():
                want = sum(src[f(c & 3, i)] << 8 * i for i in range(4))
                self.assertEqual(u32(E.prmt_mode(c32(a), c32(b), c32(c), mode)), want)
                sym = E.prmt_mode(c32(a), c32(b), cv, mode)
                self.assertEqual(
                    _wraps(sym, {"c": E._wrap(c, 32)})[1] & 0xFFFFFFFF, want
                )


def _walk(e):
    seen, stack = set(), [e]
    while stack:
        x = stack.pop()
        if x not in seen:
            seen.add(x)
            yield x
            stack.extend(E.children(x))


class MoreIntegerOps(unittest.TestCase):
    """Kernels using integer ops that real kernels use: their store offsets on concrete
    inputs (fixtures evaluate()), with no address wrap reported, and the refusals that
    remain."""

    def offsets(self, body, n, family="cute", **kw):
        f = run(PRE + body + "    ret;\n", family=family, **kw)
        self.assertEqual(f.refusals, [])
        self.assertEqual(kir_errors(f), [])
        trace = evaluate(f, {"n": n})
        self.assertEqual([t for t in trace if t[0] != "gstore"], [])  # no wrap
        return [o for t in trace for o in t[2]]

    def test_abs(self):
        body = """
    sub.s32 %r3, %r1, %r2;
    abs.s32 %r4, %r3;
    cvt.s64.s32 %rd2, %r3;
    abs.s64 %rd3, %rd2;
    cvt.u32.u64 %r5, %rd3;
    add.s32 %r6, %r4, %r5;
    mul.wide.s32 %rd4, %r6, 4;
    add.s64 %rd5, %rd1, %rd4;
    st.global.b32 [%rd5], %r2;
"""
        self.assertEqual(self.offsets(body, 50), [2 * abs(t - 50) for t in range(128)])

    def test_mul_hi_64_and_16_bits(self):
        # (t + n) // 13 by LLVM's magic number (a Triton RoPE kernel), the signed high
        # half of (t - 64) * -2**62 (floor(-(t - 64) / 4)), and the 16-bit
        # (500 t * 0xCCCD) >> 16.
        body = """
    cvt.u64.u32 %rd2, %r1;
    cvt.u64.u32 %rd3, %r2;
    add.s64 %rd4, %rd2, %rd3;
    mul.hi.u64 %rd5, %rd4, 1418980313362273202;
    sub.s32 %r3, %r1, 64;
    cvt.s64.s32 %rd6, %r3;
    mul.hi.s64 %rd7, %rd6, -4611686018427387904;
    add.s64 %rd8, %rd5, %rd7;
    mul.lo.s32 %r4, %r1, 500;
    cvt.u16.u32 %rs1, %r4;
    mul.hi.u16 %rs2, %rs1, 52429;
    cvt.u64.u16 %rd9, %rs2;
    add.s64 %rd10, %rd8, %rd9;
    shl.b64 %rd11, %rd10, 2;
    add.s64 %rd12, %rd1, %rd11;
    st.global.b32 [%rd12], %r2;
"""
        want = [(t + 1000) // 13 + (-(t - 64)) // 4 + (500 * t * 52429 >> 16)
                for t in range(128)]  # fmt: skip
        for fam in ("cute", "ttgir"):
            self.assertEqual(self.offsets(body, 1000, family=fam), want)

    def test_packed_16x2(self):
        # lanes (lo, hi) = (-1, t & 7) and (2, 3): add (1, (t & 7) + 3), max.u (0xFFFF,
        # max(t & 7, 3)), min.s (-1, min(t & 7, 3)), sub (-3, (t & 7) - 3); max.relu.s of
        # the first with itself (0, t & 7)
        body = """
    and.b32 %r3, %r1, 7;
    shl.b32 %r4, %r3, 16;
    or.b32 %r5, %r4, 65535;
    mov.b32 %r6, 196610;
    add.s16x2 %r7, %r5, %r6;
    max.u16x2 %r8, %r5, %r6;
    min.s16x2 %r9, %r5, %r6;
    max.relu.s16x2 %r10, %r5, %r5;
    sub.u16x2 %r11, %r5, %r6;
    mov.b32 {%rs1, %rs2}, %r7;
    mov.b32 {%rs3, %rs4}, %r8;
    mov.b32 {%rs5, %rs6}, %r9;
    mov.b32 {%rs7, %rs8}, %r10;
    mov.b32 {%rs9, %rs10}, %r11;
    cvt.s32.s16 %r12, %rs1;
    cvt.s32.s16 %r13, %rs2;
    cvt.u32.u16 %r14, %rs3;
    cvt.s32.s16 %r15, %rs4;
    cvt.s32.s16 %r16, %rs5;
    cvt.s32.s16 %r17, %rs6;
    cvt.s32.s16 %r18, %rs7;
    cvt.s32.s16 %r19, %rs8;
    cvt.s32.s16 %r20, %rs9;
    cvt.s32.s16 %r21, %rs10;
    add.s32 %r22, %r12, %r13;
    add.s32 %r22, %r22, %r14;
    add.s32 %r22, %r22, %r15;
    add.s32 %r22, %r22, %r16;
    add.s32 %r22, %r22, %r17;
    add.s32 %r22, %r22, %r18;
    add.s32 %r22, %r22, %r19;
    add.s32 %r22, %r22, %r20;
    add.s32 %r22, %r22, %r21;
    mul.wide.s32 %rd2, %r22, 4;
    add.s64 %rd3, %rd1, %rd2;
    st.global.b32 [%rd3], %r2;
"""
        want = []
        for t in range(128):
            h = t & 7
            want.append((1 + h + 3) + (0xFFFF + max(h, 3)) + (-1 + min(h, 3))
                        + (0 + h) + (-3 + h - 3))  # fmt: skip
        self.assertEqual(self.offsets(body, 0), want)

    def test_redux_sync(self):
        # add of the lane ids (496), max.u of tid (32 w + 31), min.s of tid - 100, or of
        # 1 << (lane % 4) (15): every lane gets its warp's reduction
        body = """
    mov.u32 %r3, %laneid;
    redux.sync.add.s32 %r4, %r3, -1;
    redux.sync.max.u32 %r5, %r1, -1;
    sub.s32 %r6, %r1, 100;
    redux.sync.min.s32 %r7, %r6, -1;
    and.b32 %r8, %r3, 3;
    shl.b32 %r9, 1, %r8;
    redux.sync.or.b32 %r10, %r9, -1;
    add.s32 %r11, %r4, %r5;
    add.s32 %r11, %r11, %r7;
    add.s32 %r11, %r11, %r10;
    mul.wide.s32 %rd2, %r11, 4;
    add.s64 %rd3, %rd1, %rd2;
    st.global.b32 [%rd3], %r2;
"""
        want = [496 + (t | 31) + (t // 32 * 32 - 100) + 15 for t in range(128)]
        for fam in ("cute", "ttgir"):
            self.assertEqual(self.offsets(body, 0, family=fam), want)
        # Of data: one value per warp, Data; refused only where it reaches a root.
        data = """
    ld.global.f32 %f1, [%rd1];
    mov.b32 %r3, %f1;
    redux.sync.add.s32 %r4, %r3, -1;
    st.global.b32 [%rd1], %r4;
"""
        self.assertEqual(run(PRE + data + "    ret;\n").refusals, [])
        f = run(PRE + data.replace("st.global.b32 [%rd1], %r4", """
    mul.wide.s32 %rd2, %r4, 4;
    add.s64 %rd3, %rd1, %rd2;
    st.global.b32 [%rd3], %r2""") + "    ret;\n")  # fmt: skip
        self.assertIn("data value from", f.refusals[0]["msg"])
        f = run(PRE + """
    mov.u32 %r3, %laneid;
    setp.lt.u32 %p1, %r3, 16;
    @!%p1 bra SKIP;
    redux.sync.add.s32 %r4, %r3, -1;
SKIP:
    ret;
""")  # fmt: skip
        self.assertIn("only part of warp(s)", f.refusals[0]["msg"])

    def test_relu_bfind_dp2a(self):
        body = """
    sub.s32 %r3, %r1, 64;
    max.relu.s32 %r4, %r3, -5;
    min.relu.s32 %r5, %r3, 10;
    bfind.u32 %r6, %r1;
    bfind.shiftamt.u32 %r7, %r1;
    bfind.s32 %r8, %r3;
    dp2a.lo.u32.u32 %r9, %r1, 770, %r2;
    dp2a.hi.s32.s32 %r10, %r3, -16777216, 0;
    add.s32 %r11, %r4, %r5;
    add.s32 %r11, %r11, %r6;
    add.s32 %r11, %r11, %r7;
    add.s32 %r11, %r11, %r8;
    add.s32 %r11, %r11, %r9;
    add.s32 %r11, %r11, %r10;
    mul.wide.s32 %rd2, %r11, 4;
    add.s64 %rd3, %rd1, %rd2;
    st.global.b32 [%rd3], %r2;
"""

        def msb(v):
            return v.bit_length() - 1 if v else -1

        want = []
        for t in range(128):
            x = t - 64
            hi = -1 if x < 0 else 0  # x's upper half, sign-extended
            want.append(max(x, -5, 0) + max(min(x, 10), 0) + msb(t)
                        + (31 - msb(t) if t else -1) + msb(~x if x < 0 else x)
                        + 7 + 2 * t + hi * -1)  # fmt: skip
        self.assertEqual(self.offsets(body, 7), want)

    def test_carry_chain(self):
        # 0xFFFFFFFF + t carries for t >= 1 (add.cc/addc); so does t * 2**24 + 0xFF000000
        # (mad.lo.cc), which madc.hi adds to the high word of t * 2**28, t >> 4.
        body = """
    mov.b32 %r3, -1;
    add.cc.u32 %r4, %r3, %r1;
    addc.cc.u32 %r5, %r2, 0;
    addc.u32 %r6, 0, 0;
    mad.lo.cc.u32 %r7, %r1, 16777216, -16777216;
    madc.hi.u32 %r8, %r1, 268435456, 0;
    add.s32 %r9, %r5, %r8;
    add.s32 %r9, %r9, %r6;
    mul.wide.s32 %rd2, %r9, 4;
    add.s64 %rd3, %rd1, %rd2;
    st.global.b32 [%rd3], %r2;
"""
        want = [5 + (t >= 1) + (t >> 4) + (t >= 1) for t in range(128)]
        self.assertEqual(self.offsets(body, 5), want)
        f = run(PRE + """
    setp.lt.s32 %p1, %r1, %r2;
    @%p1 add.cc.u32 %r4, %r1, 1;
    ret;
""")  # fmt: skip
        self.assertIn("carry-flag instruction under a predicate", f.refusals[0]["msg"])
        f = run(PRE + """
    add.cc.u32 %r4, %r1, 1;
    setp.lt.s32 %p1, %r1, %r2;
    @%p1 bra NEXT;
NEXT:
    addc.u32 %r5, %r2, 0;
    mul.wide.s32 %rd2, %r5, 4;
    add.s64 %rd3, %rd1, %rd2;
    st.global.b32 [%rd3], %r2;
    ret;
""")  # fmt: skip
        self.assertIn("not set in its block", f.refusals[0]["msg"])

    def test_borrow_chain(self):
        # sub.cc/subc(.cc): a - (b + CC.CF), the borrow out to CC.CF (ISA), against that
        # formula for every thread and several n (n - t - borrow wraps for t > n); the
        # differences reach the address through their low and top bits.
        body = """
    sub.cc.u32 %r4, %r1, 64;
    subc.cc.u32 %r5, %r2, %r1;
    subc.cc.u32 %r6, 1, 0;
    subc.u32 %r7, 3, 1;
    sub.cc.u32 %r8, %r2, %r2;
    subc.u32 %r9, 5, 0;
    and.b32 %r10, %r5, 7;
    shr.u32 %r11, %r4, 29;
    shr.u32 %r12, %r5, 28;
    add.s32 %r13, %r10, %r11;
    add.s32 %r13, %r13, %r12;
    add.s32 %r13, %r13, %r6;
    add.s32 %r13, %r13, %r7;
    add.s32 %r13, %r13, %r9;
    mul.wide.s32 %rd2, %r13, 4;
    add.s64 %rd3, %rd1, %rd2;
    st.global.b32 [%rd3], %r2;
"""

        def sub(a, b, cin):  # (difference mod 2**32, borrow out)
            return (a - b - cin) % 2**32, int(b + cin > a)

        for n in (0, 5, 64, 127, 1000, -1):
            want = []
            for t in range(128):
                d4, c = sub(t, 64, 0)
                d5, c = sub(n % 2**32, t, c)
                d6, c = sub(1, 0, c)
                d7, _ = sub(3, 1, c)
                d9 = 5  # sub.cc of n - n: no borrow
                want.append((d5 & 7) + (d4 >> 29) + (d5 >> 28) + d6 + d7 + d9)
            with self.subTest(n=n):
                self.assertEqual(self.offsets(body, n), want)
        f = run(PRE + """
    setp.lt.s32 %p1, %r1, %r2;
    @%p1 subc.u32 %r4, %r1, 1;
    ret;
""")  # fmt: skip
        self.assertIn("carry-flag instruction under a predicate", f.refusals[0]["msg"])
        f = run(PRE + """
    sub.cc.u32 %r4, %r1, 1;
    setp.lt.s32 %p1, %r1, %r2;
    @%p1 bra NEXT;
NEXT:
    subc.cc.u32 %r5, %r2, 0;
    mul.wide.s32 %rd2, %r5, 4;
    add.s64 %rd3, %rd1, %rd2;
    st.global.b32 [%rd3], %r2;
    ret;
""")  # fmt: skip
        self.assertIn("not set in its block", f.refusals[0]["msg"])

    def test_barrier_red(self):
        # popc of t < n over the 128 threads, and of t < n (n >= 128): thread 0 stores at
        # min(n, 128) + 1000 * (n >= 128); exact when the role is the whole block
        body = """
    setp.lt.s32 %p1, %r1, %r2;
    barrier.red.popc.aligned.u32 %r3, 0, %p1;
    barrier.red.and.aligned.pred %p2, 0, %p1;
    bar.red.or.pred %p3, 0, 128, !%p1;
    selp.b32 %r4, 1000, 0, %p2;
    selp.b32 %r5, 10000, 0, %p3;
    add.s32 %r6, %r3, %r4;
    add.s32 %r6, %r6, %r5;
    setp.eq.s32 %p4, %r1, 0;
    mul.wide.s32 %rd2, %r6, 4;
    add.s64 %rd3, %rd1, %rd2;
    @%p4 st.global.b32 [%rd3], %r2;
"""
        for fam in ("cute", "ttgir"):
            f = run(PRE + body + "    ret;\n", family=fam)
            self.assertEqual(f.refusals, [])
            for n, want in ((40, 10040), (0, 10000), (200, 1128)):
                self.assertEqual(evaluate(f, {"n": n})[-1][2], [want])
        # CuTe splits warps 0-1 from 2-3 (the branch): each role sees half the block.
        split = """
    shr.u32 %r7, %r1, 6;
    setp.eq.s32 %p5, %r7, 0;
    @%p5 bra A;
    st.global.b32 [%rd1+4], %r2;
A:
"""
        f = run(PRE + split + body + "    ret;\n", family="cute")
        self.assertIn("barrier.red.popc.aligned.u32 over threads outside the role",
                      f.refusals[0]["msg"])  # fmt: skip
        # bar.red is barrier.red.aligned (ISA): under a lane-varying condition, refused
        lane = """
    and.b32 %r7, %r1, 31;
    setp.lt.u32 %p5, %r7, 16;
    @!%p5 bra B;
    {bar} %r8, 0, %p5;
B:
    ret;
"""
        for bar in ("bar.red.popc.u32", "barrier.red.popc.aligned.u32"):
            f = run(PRE + lane.format(bar=bar))
            self.assertIn(f"{bar[:-4]} under a condition that differs between the lanes",
                          f.refusals[0]["msg"])  # fmt: skip
        f = run(PRE + lane.format(bar="barrier.red.popc.u32"))  # not aligned: allowed
        self.assertEqual(f.refusals, [])

    def test_sat_mul24_sad_cvt_prmt(self):
        # x = t - 64: min(x, 47) + max(x, -48) by add/sub.sat; -x by mul24.lo.s32 of
        # 0xFFFFFF (-1 as 24 bits); t by mul24.hi.u32 of 0x1010000 (bit 24 dropped); -x
        # by mul24.hi.s32 of -65536; n + |x - 5| and |t - 100| by sad; max(x, 0) and
        # clamp(4x, -128, 127) by cvt.sat; 4x wrapped to s8, sign-extended into the b32
        # register as ptxas does; bytes of 0x08070605:0x04030201 picked by prmt's modes
        body = """
    sub.s32 %r3, %r1, 64;
    add.sat.s32 %r4, %r3, 2147483600;
    sub.s32 %r4, %r4, 2147483600;
    sub.sat.s32 %r5, %r3, 2147483600;
    add.s32 %r5, %r5, 2147483600;
    mul24.lo.s32 %r6, %r3, 16777215;
    mul24.hi.u32 %r7, %r1, 16842752;
    mul24.hi.s32 %r8, %r3, -65536;
    sad.s32 %r9, %r3, 5, %r2;
    sad.u32 %r10, %r1, 100, 0;
    cvt.sat.u8.s32 %r11, %r3;
    shl.b32 %r12, %r3, 2;
    cvt.sat.s8.s32 %r13, %r12;
    cvt.s8.s32 %r14, %r12;
    mov.b32 %r15, 67305985;
    mov.b32 %r16, 134678021;
    and.b32 %r17, %r1, 3;
    prmt.b32.rc16 %r18, %r15, %r16, %r17;
    shr.u32 %r18, %r18, 24;
    prmt.b32.ecl %r19, %r15, %r16, %r17;
    and.b32 %r19, %r19, 255;
    prmt.b32.f4e %r20, %r15, %r16, 6;
    shr.u32 %r20, %r20, 24;
    add.s32 %r21, %r4, %r5;
    add.s32 %r21, %r21, %r6;
    add.s32 %r21, %r21, %r7;
    add.s32 %r21, %r21, %r8;
    add.s32 %r21, %r21, %r9;
    add.s32 %r21, %r21, %r10;
    add.s32 %r21, %r21, %r11;
    add.s32 %r21, %r21, %r13;
    add.s32 %r21, %r21, %r14;
    add.s32 %r21, %r21, %r18;
    add.s32 %r21, %r21, %r19;
    add.s32 %r21, %r21, %r20;
    mul.wide.s32 %rd2, %r21, 4;
    add.s64 %rd3, %rd1, %rd2;
    st.global.b32 [%rd3], %r2;
"""
        want = []
        for t in range(128):
            x = t - 64
            want.append(min(x, 47) + max(x, -48) - x + t - x + 9 + abs(x - 5)
                        + abs(t - 100) + max(x, 0) + max(min(4 * x, 127), -128)
                        + ((4 * x + 128) % 256 - 128) + (4 if t & 1 else 2)
                        + (t & 3) + 1 + 6)  # fmt: skip
        for fam in ("cute", "ttgir"):
            self.assertEqual(self.offsets(body, 9, family=fam), want)
        # a runtime selector (each thread's own: tid), exact: byte i of the offset is
        # byte (t >> 4i) & 7 of {n, t}, sign-replicated when (t >> 4i) & 8
        rt = """
    prmt.b32 %r3, %r1, %r2, %r1;
    and.b32 %r3, %r3, 65535;
    mul.wide.s32 %rd2, %r3, 4;
    add.s64 %rd3, %rd1, %rd2;
    st.global.b32 [%rd3], %r2;
"""

        def prmt(a, b, c):
            src, out = (a | b << 32).to_bytes(8, "little"), 0
            for i in range(4):
                k = (c >> 4 * i) & 15
                out |= (
                    (0xFF if src[k & 7] & 0x80 else 0) if k & 8 else src[k & 7] << 8 * i
                )
            return out

        n = 0x8C80F3A1
        got = self.offsets(rt, E._wrap(n, 32))
        self.assertEqual(got, [prmt(t, n, t) & 0xFFFF for t in range(128)])

    def test_mma_sync_is_register_data(self):
        body = """
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%f1, %f2, %f3, %f4}, {%r3, %r4, %r5, %r6}, {%r7, %r8}, {%f5, %f6, %f7, %f8};
    st.global.f32 [%rd1], %f1;
    ret;
"""
        self.assertEqual(run(PRE + body).refusals, [])
        f = run(PRE + body.replace("st.global.f32 [%rd1], %f1", """
    mov.b32 %r9, %f1;
    mul.wide.s32 %rd2, %r9, 4;
    add.s64 %rd3, %rd1, %rd2;
    st.global.b32 [%rd3], %r2"""))  # fmt: skip
        self.assertIn("mma.sync", f.refusals[0]["msg"])


def _srem(x, j: int, narrowed: bool = False):
    """LLVM's x srem 2^j: x - ((x + bias) & -2^j), bias = (x >>s 31) >>u (32 - j); a
    narrowed mask keeps only the low 30 bits of -2^j (before a shift left by 2)."""
    bias = E.bin("lshr", E.bin("ashr", x, c32(31)), c32(32 - j))
    mask = -(1 << j) & (0x3FFFFFFF if narrowed else 0xFFFFFFFF)
    return E.bin("sub", x, E.bin("and", E.bin("add", x, bias), c32(mask)))


def _sdiv(x, j: int):
    """LLVM's x sdiv 2^j: (x + bias) >>s j."""
    bias = (
        E.bin("lshr", E.bin("ashr", x, c32(31)), c32(32 - j))
        if j > 1
        else E.bin("lshr", x, c32(31))
    )
    return E.bin("ashr", E.bin("add", x, bias), c32(j))


class InductionBounds(unittest.TestCase):
    """interp.induction_bounds (Translator.iv_bounds) and bounds_with (handoff rings, P1-2's
    fixed objects):
    each bound holds for every value of the variables in their ranges (brute force)."""

    def check(self, e, ranges: dict, got) -> None:
        self.assertIsNotNone(got)
        names = sorted(ranges)
        for vals in itertools.product(*(ranges[n] for n in names)):
            v = E.subst(e, {n: c32(x) for n, x in zip(names, vals)})
            self.assertTrue(E.is_const(v), v)
            self.assertTrue(got[0] <= v[2] <= got[1], (vals, v[2], got))

    def test_srem_of_a_non_negative_value(self) -> None:
        i = E.var("i", 32)
        e = E.bin("add", E.bin("shl", _srem(i, 2, narrowed=True), c32(2)), c32(128))
        self.assertIsNone(interp.bounds(i))
        got = interp.bounds_with(e, {"i": (0, 1000)})
        self.assertEqual(got, (128, 140))
        self.check(e, {"i": range(0, 1000, 7)}, got)
        # x may be negative: the remainder is in (-4, 4), with the full mask only (the
        # narrowed one keeps x's two high bits, shifted out: bounds has no rule for it)
        self.assertIsNone(interp.bounds_with(e, {"i": (-5, 1000)}))
        full = E.bin("add", E.bin("shl", _srem(i, 2), c32(2)), c32(128))
        got = interp.bounds_with(full, {"i": (-5, 1000)})
        self.assertEqual(got, (116, 140))
        self.check(full, {"i": range(-5, 1000, 3)}, got)

    def test_truncated_remainder(self) -> None:
        i = E.var("i", 32)
        e = E.bin("sub", E.bin("mul", i, c32(16)), E.bin("shl", _sdiv(i, 1), c32(5)))
        got = interp.bounds_with(e, {"i": (0, 65535)})
        self.assertEqual(got, (0, 16))
        self.check(e, {"i": range(0, 2000)}, got)
        self.assertIsNone(interp.bounds_with(e, {"i": (-1, 65535)}))

    def test_sign_of_a_value_of_known_sign(self) -> None:
        # x >> 31 (arithmetic) of an x of known sign: LLVM's sign bias of a remainder, here
        # taken from 2 i while the remainder is of 2 i + 1, is 0 for i >= 0
        i = E.var("i", 32)
        two = E.bin("shl", i, c32(1))
        sign = E.bin("ashr", two, c32(31))
        self.assertEqual(interp.bounds_with(sign, {"i": (0, 65535)}), (0, 0))
        self.assertEqual(interp.bounds_with(sign, {"i": (-9, -1)}), (-1, -1))
        self.assertIsNone(interp.bounds_with(sign, {"i": (-1, 65535)}))
        self.assertIsNone(interp.bounds_with(E.bin("ashr", two, c32(1)), {"i": (0, 9)}))
        x = E.bin("or", two, c32(1))
        bias = E.bin("lshr", sign, c32(30))
        rem = E.bin("sub", x, E.bin("and", E.bin("add", x, bias), c32(-4)))
        self.assertEqual(interp.bounds_with(rem, {"i": (0, 65535)}), (0, 3))
        self.assertEqual(interp.bounds(rem), (-3, 3))
        self.check(rem, {"i": range(0, 2000)}, (0, 3))

    def test_correlated_induction_variables(self) -> None:
        # a CLC response ring: a pointer stepped by 16 beside the counter, less 32 per
        # two trips (the strength-reduced 230976 + 16 (i srem 2))
        steps = {"i": (0, 1, 32, "loop", 1 << 16), "v": (0, 16, 32, "loop", 1 << 16)}
        e = E.bin("sub", E.bin("add", E.var("v", 32), c32(230976)),
                  E.bin("shl", _sdiv(E.var("i", 32), 1), c32(5)))  # fmt: skip
        got = interp.induction_bounds(steps, e)
        self.assertEqual(got, (230976, 230992))
        self.check(E.subst(e, {"v": E.bin("mul", E.var("i", 32), c32(16))}),
                   {"i": range(0, 3000)}, got)  # fmt: skip
        # in different loops, or stepping past the signed range, no relation and no bounds
        apart = {**steps, "v": (0, 16, 32, "other", 1 << 16)}
        self.assertIsNone(interp.induction_bounds(apart, e))
        wraps = {**steps, "i": (0, 1 << 20, 32, "loop", 1 << 16)}
        self.assertIsNone(interp.induction_bounds(wraps, e))

    def test_step(self) -> None:
        Memory = mem.Memory
        v = E.var("s", 32)
        self.assertEqual(Memory.step(E.bin("add", v, c32(16)), "s"), 16)
        self.assertEqual(Memory.step(E.bin("add", v, c32(-1)), "s"), -1)
        self.assertEqual(Memory.step(v, "s"), 0)
        self.assertIsNone(Memory.step(E.bin("mul", v, c32(2)), "s"))
        self.assertIsNone(Memory.step(E.bin("add", v, E.var("t", 32)), "s"))


def _float_value(bits: int, fmt: str, ftz: bool) -> float:
    """The number the bits of a float of format fmt (interp._FLOAT_FORMATS) stand for;
    with ftz, a subnormal one is zero."""
    import struct

    w, exp, man = interp._FLOAT_FORMATS[fmt]
    if ftz and not bits & exp and bits & man:
        return 0.0
    if fmt == "f32":
        return struct.unpack("<f", struct.pack("<I", bits))[0]
    if fmt == "f16":
        return struct.unpack("<e", struct.pack("<H", bits))[0]
    return struct.unpack("<f", struct.pack("<I", bits << 16))[0]


class FloatMetadata(unittest.TestCase):
    # bits of interesting values per format: +0, -0, 1.0, -1.0, the least and greatest
    # subnormal, the least normal, +inf, -inf, two NaNs, another number
    BITS = {
        "f32": [0, 0x80000000, 0x3F800000, 0xBF800000, 1, 0x007FFFFF, 0x00800000,
                0x7F800000, 0xFF800000, 0x7FC00000, 0xFF800001, 0x40490FDB],
        "f16": [0, 0x8000, 0x3C00, 0xBC00, 1, 0x03FF, 0x0400, 0x7C00, 0xFC00, 0x7E00,
                0xFC01, 0x4248],
        "bf16": [0, 0x8000, 0x3F80, 0xBF80, 1, 0x007F, 0x0080, 0x7F80, 0xFF80, 0x7FC0,
                 0xFF81, 0x4049],
    }  # fmt: skip

    def test_compare_bits_as_floats(self):
        # interp._float_cmp of constant bits folds to the comparison of the floats
        # (ISA setp: a NaN is unordered, -0 equals +0, .ftz flushes subnormals)
        import math

        for fmt, bits in self.BITS.items():
            w = interp._FLOAT_FORMATS[fmt][0]
            for op, ftz, a, c in itertools.product(("eq", "ne", "equ", "neu"), (False, True),
                                                  bits, bits):  # fmt: skip
                x, y = _float_value(a, fmt, ftz), _float_value(c, fmt, ftz)
                unordered = math.isnan(x) or math.isnan(y)
                want = {"eq": not unordered and x == y, "ne": not unordered and x != y,
                        "equ": unordered or x == y, "neu": unordered or x != y}[op]  # fmt: skip
                got = interp._float_cmp(
                    op, E.const(a, w), c, interp._FLOAT_FORMATS[fmt], ftz
                )
                with self.subTest(fmt=fmt, op=op, ftz=ftz, a=hex(a), c=hex(c)):
                    self.assertTrue(E.is_const(got))
                    self.assertEqual(bool(got[2]), want)
        self.assertIsNone(
            interp._float_cmp(
                "lt", E.const(0, 32), 0, interp._FLOAT_FORMATS["f32"], False
            )
        )

    BF16 = """
    mov.u32 %r1, %tid.x;
    ld.param.u64 %rd1, [k_param_0];
    ld.param.u64 %rd2, [k_param_1];
    ld.param.b32 %r2, [k_param_2];
    setp.gt.s32 %p2, %r2, 0;
    mov.b16 %rs4, 16256;
    mov.u16 %rs3, %rs4;
    @%p2 ld.global.b16 { %rs3 }, [ %rd1 + 0 ];
    mov.b16 %rs5, 16256;
    setp.eq.bf16 %p4, %rs3, %rs5;
    @%p4 bra $SKIP;
    st.global.b32 [%rd2], %r1;
$SKIP:
    ret;
"""

    def test_bf16_flag_of_metadata(self):
        # `tl.load(x, mask=n > 0, other=1.0) == 1.0` on a bfloat16 tensor whose contents
        # the case gives: an exact KIR load of the element's bits and an exact compare
        f = run(self.BF16, ptrs=("x", "y"), elem={"x": 2}, float_meta=("x",))
        self.assertEqual((f.refusals, kir_errors(f)), ([], []))
        for n, x0, stores in ((1, 0x3F80, False), (1, 0, True), (1, 0x8000, True),
                              (1, 0x7FC0, True), (1, 0x3F81, True), (0, 0, False)):  # fmt: skip
            with self.subTest(n=n, x0=hex(x0)):
                trace = evaluate(f, {"n": n}, metadata={"x": [x0, 0]})
                self.assertEqual(any(t[0] == "gstore" for t in trace), stores)
        # a float tensor whose contents are not given: data (refused at the branch)
        f = run(self.BF16, ptrs=("x", "y"), elem={"x": 2}, floats=("x",))
        self.assertIn("data value from setp", f.refusals[0]["msg"])

    def test_f32_flag_of_metadata(self):
        # setp.neu.ftz.f32 against a literal; ld.global.f32 into an .f32 register
        body = """
    mov.u32 %r1, %tid.x;
    ld.param.u64 %rd1, [k_param_0];
    ld.param.u64 %rd2, [k_param_1];
    ld.global.f32 %f1, [%rd1+4];
    setp.neu.ftz.f32 %p4, %f1, 0f00000000;
    @%p4 bra $SKIP;
    st.global.b32 [%rd2], %r1;
$SKIP:
    ret;
"""
        f = run(body, ptrs=("x", "y"), float_meta=("x",))
        self.assertEqual((f.refusals, kir_errors(f)), ([], []))
        for x1, stores in ((0, True), (0x80000000, True), (1, True), (0x00800000, False),
                           (0x7FC00000, False), (0x3F800000, False)):  # fmt: skip
            with self.subTest(x1=hex(x1)):
                trace = evaluate(f, {"n": 0}, metadata={"x": [0, x1]})
                self.assertEqual(any(t[0] == "gstore" for t in trace), stores)
        # a float compare of two loaded values (no constant) stays data
        two = body.replace("0f00000000", "%f2").replace(
            "    setp.neu", "    ld.global.f32 %f2, [%rd1];\n    setp.neu"
        )
        self.assertIn(
            "data value from setp",
            run(two, ptrs=("x", "y"), float_meta=("x",)).refusals[0]["msg"],
        )


if __name__ == "__main__":
    unittest.main()
