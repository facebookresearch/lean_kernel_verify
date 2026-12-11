# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Tests of the handoffs through shared memory (frontend/ptx/interp.py, translate.py,
frontend_ptx.md "Handoffs", KIR change 17), through translate().

    python3 -I tests/ptx/test_handoffs.py      (or the buck target :test_handoffs)

A Triton direct dispatch (8 warps: the default 0-3, partition0 = warp 6, partition1 =
warp 7, padding 4-5). partition1 puts n, n + 1, then -1 into a 32-bit word of shared
memory, arriving on `full` after each and waiting on `empty` before the next; partition0
waits on `full`, reads the word, stops at -1 and otherwise stores to x[word], arriving on
`empty`. The first translation refuses partition0's address (data); the second, with the
word a handoff channel, puts and gets it. A word stored by two roles, or with a value that
differs between threads, is no channel (the first refusal stays); another write that may
touch a channel refuses the second translation. The same through stmatrix / ldmatrix and a
warp reduction of the rows. A role that puts a channel gets none; a word no other role loads
after a wait is no channel; an ld.shared.s32 into a 64-bit register sign-extends the value
got; a write without static bounds assumes it misses the channel; a write at the zero extension
of a value that may be negative may overwrite a channel; a channel over an mbarrier array, or
an error in the second translation, refuses the variant. A ring (KIR change 22): partition1
puts into element i % 4 of 4 words, partition0 reads element j % 4 (`index` on both events, a
KIR assume that the read's is an element); a counter that is no induction variable widens
the ring to the remainder's bounds (7 words), element i itself has no static bounds (no
ring), nor does element i of a counter whose add a back edge may skip (no induction
variable); a put after the loop at the counter's exit value is one too; another role's write
into a ring refuses the second translation. Records: four (two) words put together by an
st.shared.v4 (v2) or a stmatrix .x1 of one row, read by an ld.shared.v4 (v2, a part of
the record, a 32-bit read of one word) or an ldmatrix .x1, are one element each of a ring
channel; rows that differ,
a word that differs between threads or a read at a varying address are no record; another
role's write into a record refuses; a ring of records, read with static bounds (no assume)
or without (an assume that the read's words are elements of the ring).
"""

import json
import sys
import unittest
from collections.abc import Iterable, Iterator
from pathlib import Path
from types import ModuleType
from unittest import mock

if __package__ in (None, ""):
    sys.dont_write_bytecode = True
    _root = ModuleType("lkv_root")
    _root.__path__ = [str(Path(__file__).resolve().parents[2])]
    sys.modules["lkv_root"] = _root
    __package__ = "lkv_root.tests.ptx"  # noqa: A001

from ...frontend import kir  # noqa: E402
from ...frontend.ptx import interp, translate as T  # noqa: E402

SRC = "/src"
BODY = """
    mov.u32 %r1, %tid.x;
    shr.u32 %r2, %r1, 5;
    shfl.sync.idx.b32 %r3, %r2, 0, 31, -1;
    ld.param.u64 %rd1, [k_param_0];
    ld.param.b32 %r20, [k_param_1];
    mov.u32 %r30, global_smem;
    and.b32 %r70, %r1, 7;
    shl.b32 %r71, %r70, 4;
    add.s32 %r72, %r30, %r71;
    setp.lt.u32 %p1, %r3, 4;
    @!%p1 bra $HDR;
    setp.eq.u32 %p5, %r1, 0;
    @%p5 mbarrier.init.shared::cta.b64 [%r30+72], 32;
    @%p5 mbarrier.init.shared::cta.b64 [%r30+80], 32;
    barrier.sync 1;
    barrier.sync 1;
{default}    bra.uni $RET;
$HDR:
    barrier.sync 1;
    setp.gt.u32 %p2, %r3, 6;
    @!%p2 bra $L2;
    setmaxnreg.dec.sync.aligned.u32 24;
    barrier.sync 1;
    mov.u32 %r50, 0;
$PL:
    add.s32 %r51, %r20, %r50;
{put}    mbarrier.arrive.shared::cta.b64 %rd30, [global_smem+72];
    and.b32 %r52, %r50, 1;
$PW:
    mbarrier.try_wait.parity.shared::cta.b64 %p20, [global_smem+80], %r52;
    @!%p20 bra $PW;
    add.s32 %r50, %r50, 1;
    setp.lt.u32 %p21, %r50, 2;
    @%p21 bra $PL;
    mov.u32 %r51, -1;
{put}    mbarrier.arrive.shared::cta.b64 %rd31, [global_smem+72];
    bra.uni $RET;
$L2:
    setp.eq.b32 %p3, %r3, 6;
    @!%p3 bra $PAD;
    setmaxnreg.dec.sync.aligned.u32 24;
    barrier.sync 1;
    mov.u32 %r60, 0;
$RL:
    and.b32 %r61, %r60, 1;
$RW:
    mbarrier.try_wait.parity.shared::cta.b64 %p22, [global_smem+72], %r61;
    @!%p22 bra $RW;
{get}    setp.eq.s32 %p23, %r62, -1;
    @%p23 bra $RET;
    mul.wide.s32 %rd20, %r62, 4;
    add.s64 %rd21, %rd1, %rd20;
    setp.eq.u32 %p24, %r1, 192;
    @%p24 st.global.b32 [%rd21], %r3;
    mbarrier.arrive.shared::cta.b64 %rd32, [global_smem+80];
    add.s32 %r60, %r60, 1;
    bra.uni $RL;
$PAD:
    setmaxnreg.dec.sync.aligned.u32 24;
    barrier.sync 1;
$RET:
    ret;
"""
WORD = {"put": "    st.shared.b32 [global_smem+128], %r51;\n",
        "get": "    ld.shared.b32 %r62, [global_smem+128];\n"}  # fmt: skip
MATRIX = {"put": "    stmatrix.sync.aligned.m8n8.x1.shared.b16 [%r72+128], {%r51};\n",
          "get": "    ldmatrix.sync.aligned.m8n8.x1.shared.b16 {%r63}, [%r72+128];\n"
                 "    redux.sync.max.s32 %r62, %r63, -1;\n"}  # fmt: skip


# A ring (KIR change 22): partition1 puts n, n + 1, then -1 into element i % 4 of a 4-word
# ring at 128 (LLVM's i srem 4: `step` the counter's increment), partition0 reads element
# j % 4 after its j-th wait.
PUTTER = """    mov.u32 %r50, 0;
$PL:
    add.s32 %r51, %r20, %r50;
{put}    mbarrier.arrive.shared::cta.b64 %rd30, [global_smem+72];
    and.b32 %r52, %r50, 1;
$PW:
    mbarrier.try_wait.parity.shared::cta.b64 %p20, [global_smem+80], %r52;
    @!%p20 bra $PW;
    add.s32 %r50, %r50, 1;
    setp.lt.u32 %p21, %r50, 2;
    @%p21 bra $PL;
    mov.u32 %r51, -1;
{put}    mbarrier.arrive.shared::cta.b64 %rd31, [global_smem+72];
    bra.uni $RET;
"""
RING_PUTTER = """    mov.u32 %r50, 0;
$PL:
    setp.lt.u32 %p21, %r50, 2;
    add.s32 %r51, %r20, %r50;
    selp.b32 %r51, %r51, -1, %p21;
    shr.s32 %r53, %r50, 31;
    shr.u32 %r54, %r53, 30;
    add.s32 %r55, %r50, %r54;
    and.b32 %r56, %r55, -4;
    sub.s32 %r57, %r50, %r56;
    shl.b32 %r58, %r57, 2;
    add.s32 %r59, %r30, %r58;
    st.shared.b32 [%r59+128], %r51;
    mbarrier.arrive.shared::cta.b64 %rd30, [global_smem+72];
    @!%p21 bra $RET;
    and.b32 %r52, %r50, 1;
$PW:
    mbarrier.try_wait.parity.shared::cta.b64 %p20, [global_smem+80], %r52;
    @!%p20 bra $PW;
    add.s32 %r50, %r50, {step};
    bra.uni $PL;
"""
RING_GET = """    shr.s32 %r63, %r60, 31;
    shr.u32 %r64, %r63, 30;
    add.s32 %r65, %r60, %r64;
    and.b32 %r66, %r65, -4;
    sub.s32 %r67, %r60, %r66;
    shl.b32 %r68, %r67, 2;
    add.s32 %r69, %r30, %r68;
    ld.shared.b32 %r62, [%r69+128];
"""


SREM = """    shr.s32 %r53, %r50, 31;
    shr.u32 %r54, %r53, 30;
    add.s32 %r55, %r50, %r54;
    and.b32 %r56, %r55, -4;
    sub.s32 %r57, %r50, %r56;
    shl.b32 %r58, %r57, 2;
"""


def run(
    default: str = "",
    ring: str = "",
    wrap: bool = True,
    skip: bool = False,
    read_step: str = "1",
    **hooks: str,
) -> "T.Facts":
    """translate() of BODY; `ring`: partition1's loop is RING_PUTTER with that step (`wrap`
    false: its element i, not i % 4; `skip`: the counter's add skipped when n == 0);
    `read_step`: the step of partition0's counter."""
    putter = RING_PUTTER.replace("{step}", ring)
    if not wrap:
        putter = putter.replace(SREM, "    shl.b32 %r58, %r50, 2;\n")
    if skip:
        add = f"    add.s32 %r50, %r50, {ring};\n"
        skipped = "    setp.eq.s32 %p29, %r20, 0;\n    @%p29 bra $SKIPINC;\n" + add
        putter = putter.replace(add, skipped + "$SKIPINC:\n")
    tmpl = BODY.replace(PUTTER, putter) if ring else BODY
    if ring:
        hooks.setdefault("get", RING_GET)
    body = tmpl.format(default=default, **{**WORD, **hooks})
    body = body.replace(
        "    add.s32 %r60, %r60, 1;\n", f"    add.s32 %r60, %r60, {read_step};\n"
    )
    text = f"""
.version 9.3
.target sm_100a
.address_size 64
.extern .shared .align 1024 .b8 global_smem[];
.visible .entry k(.param .u64 .ptr .global .align 1 k_param_0, .param .b32 k_param_1)
.reqntid 256
{{
    .reg .pred %p<32>;
    .reg .b32 %r<100>;
    .reg .b64 %rd<64>;
    .loc 1 1 0
{body}
}}
    .file 1 "{SRC}/k.py"
"""
    params = [{"i": 0, "ptx": "k_param_0", "name": "x", "kind": "ptr", "size": 8, "value": 0x20000},
              {"i": 1, "ptx": "k_param_1", "name": "n", "kind": "scalar", "size": 4, "value": 3}]  # fmt: skip
    recs = [
        {
            "block": [256, 1, 1],
            "cluster": [1, 1, 1],
            "grid": [1, 1, 1],
            "params": params,
        }
    ]
    table = T.param_table(recs, "ttgir", None, [])
    pol = T.policy(
        "ttgir", src_root=SRC, params=table, tensors={"x": {"elem_bytes": 4}}
    )
    return T.translate(text, "k", recs, pol)


def events(f: "T.Facts", ev: str) -> dict:
    """role name -> the `ev` events of its body, in order."""

    def walk(stmts: Iterable[dict]) -> Iterator[dict]:
        for s in stmts:
            if s.get("ev") == ev:
                yield s
            for k in ("then", "else", "body"):
                yield from walk(s.get(k, []))

    return {r["name"]: list(walk(r["body"])) for r in f.roles}


def refusal(f: "T.Facts") -> str:
    return f.refusals[0]["msg"] if f.refusals else ""


def kir_of(f: "T.Facts") -> dict:
    """A KIR of translation f's roles (for kir.validate)."""
    return {"kir_version": 1, "kernel": "k", "source": "k.py", "ir": "ptx",
            "grid": [{"e": "const", "w": 32, "v": 1}] * 3,
            "params": [{"name": n, "type": f"i{w}"} for n, w in f.params.items()],
            "tensors": [{"name": "x", "kind": "global", "elem_bytes": 4,
                         "shape": [{"e": "const", "w": 32, "v": 64}],
                         "strides": [{"e": "const", "w": 32, "v": 1}],
                         "segments": None, "role": "workspace", "metadata": False}],
            "barriers": f.barriers,
            "roles": [{k: r[k] for k in ("name", "warps", "threads_per_issue", "body", "group")
                       if k in r} for r in f.roles],
            "case": {"name": "k", "inputs": [{"name": "a", "params": {"n": 3, "x": 0}}]}}  # fmt: skip


def _exprs(x: object) -> Iterator[dict]:
    """Every dict nested in x."""
    if isinstance(x, dict):
        yield x
        for v in x.values():
            yield from _exprs(v)
    elif isinstance(x, list):
        for v in x:
            yield from _exprs(v)


class Handoffs(unittest.TestCase):
    def check_channel(self, f: "T.Facts") -> None:
        self.assertEqual(f.refusals, [])
        puts, gets = events(f, "handoff_put"), events(f, "handoff_get")
        self.assertEqual([len(puts[r]) for r in ("partition0", "partition1")], [0, 2])
        self.assertEqual([len(gets[r]) for r in ("partition0", "partition1")], [1, 0])
        self.assertEqual({e["chan"] for e in puts["partition1"] + gets["partition0"]},
                         {"%extern+128"})  # fmt: skip
        (store,) = events(f, "gstore")["partition0"]
        self.assertIn(gets["partition0"][0]["var"], str(store["offsets"]))

    def test_word(self) -> None:
        self.check_channel(run())

    def test_matrix_rows(self) -> None:
        self.check_channel(run(**MATRIX))

    def test_kir_valid(self) -> None:
        self.assertEqual([e for e in kir.validate(kir_of(run())) if "handoff" in e], [])

    def test_putter_gets_no_channel(self) -> None:
        # partition0 also puts a word partition1 reads after its first wait: partition1,
        # a putter, gets nothing, so the KIR stays valid
        f = run(get=WORD["get"] + "    st.shared.b32 [global_smem+132], %r60;\n",
                put=WORD["put"] + "    ld.shared.b32 %r55, [global_smem+132];\n")  # fmt: skip
        gets = events(f, "handoff_get") if not f.refusals else {}
        self.assertFalse(any(gets.get(r) for r in ("partition1",)))
        if f.refusals:
            self.assertIn("translated again with the handoff channel(s)", refusal(f))
        else:
            self.assertEqual([e for e in kir.validate(kir_of(f)) if "handoff" in e], [])

    def test_signed_load(self) -> None:
        # the 64-bit test of -1 stays (zero-extended, it would fold to false)
        f = run(get="    ld.shared.s32 %rd40, [global_smem+128];\n"
                    "    setp.eq.s64 %p25, %rd40, -1;\n    @%p25 bra $RET;\n"
                    "    cvt.u32.u64 %r62, %rd40;\n")  # fmt: skip
        self.assertEqual(f.refusals, [])
        (role,) = [r for r in f.roles if r["name"] == "partition0"]
        self.assertTrue(
            any(d.get("e") == "ext" and d.get("signed") for d in _exprs(role["body"]))
        )
        self.assertIn(
            {"e": "const", "w": 64, "v": -1},
            [d["b"] for d in _exprs(role["body"]) if d.get("e") == "cmp"],
        )

    def test_unread_word_is_no_channel(self) -> None:
        # partition0 also stores a word no role loads: it puts no channel, so it gets
        f = run(get="    st.shared.b32 [global_smem+136], %r20;\n" + WORD["get"])
        self.check_channel(f)

    def test_unbounded_write_assumes_it_misses_the_channel(self) -> None:
        f = run(default="    shl.b32 %r91, %r20, 2;\n    add.s32 %r92, %r30, %r91;\n"
                        "    st.shared.b32 [%r92], %r1;\n")  # fmt: skip
        self.assertEqual(f.refusals, [])
        (role,) = [r for r in f.roles if r["name"] == "default"]
        self.assertIn("a shared write misses the handoff channel %extern+128",
                      [s.get("msg") for s in _exprs(role["body"]) if s.get("op") == "assume"])  # fmt: skip

    def test_write_through_a_zero_extension_may_overwrite(self) -> None:
        # the default stores at the zero extension of x = (n & 7) - 1 in [-1, 6] at 16
        # bits: 0..6 or 65535, so its 4 bytes may cover the channel at 65536 (bounds of
        # the extension, not of x: interp.bounds)
        f = run(default="    and.b32 %r80, %r20, 7;\n    add.s32 %r81, %r80, -1;\n"
                        "    cvt.u32.u16 %r82, %r81;\n    add.s32 %r84, %r30, %r82;\n"
                        "    st.shared.b32 [%r84], %r1;\n",
                put="    st.shared.b32 [global_smem+65536], %r51;\n",
                get="    ld.shared.b32 %r62, [global_smem+65536];\n")  # fmt: skip
        self.assertIn("may overwrite the handoff channel %extern+65536", refusal(f))

    def test_channel_over_an_mbarrier_array_is_refused(self) -> None:
        f = run(put="    st.shared.b32 [global_smem+84], %r51;\n",
                get="    ld.shared.b32 %r62, [global_smem+84];\n")  # fmt: skip
        self.assertIn("overlaps an mbarrier array", refusal(f))

    def test_error_in_the_second_translation_is_an_error(self) -> None:
        load = interp.Translator._handoff_load

        def boom(
            tr: "interp.Translator", i: object, mn: str
        ) -> bool:  # a bug in the translation with channels
            if tr.k.handoffs:
                raise KeyError("a bug")
            return load(tr, i, mn)

        with mock.patch.object(interp.Translator, "_handoff_load", boom):
            f = run()
        self.assertEqual(f.refusals[0]["kind"], "error")

    def test_matrix_operand_count_no_channel(self) -> None:
        f = run(put="    stmatrix.sync.aligned.m8n8.x1.shared.b16 [%r72+128], {%r51, %r51};\n",
                get=MATRIX["get"])  # fmt: skip
        self.assertIn("reaches", refusal(f))
        self.assertNotIn("handoff", refusal(f))

    def test_two_writers_no_channel(self) -> None:
        f = run(default="    st.shared.b32 [global_smem+128], %r20;\n")
        self.assertIn("reaches", refusal(f))
        self.assertNotIn("handoff", refusal(f))

    def test_varying_value_no_channel(self) -> None:
        f = run(put="    st.shared.b32 [global_smem+128], %r1;\n")
        self.assertIn("reaches", refusal(f))
        self.assertNotIn("handoff", refusal(f))

    def test_ring(self) -> None:
        f = run(ring="1")
        self.assertEqual(f.refusals, [])
        (put,) = events(f, "handoff_put")["partition1"]
        (get,) = events(f, "handoff_get")["partition0"]
        self.assertEqual((put["chan"], get["chan"]), ("%extern+128", "%extern+128"))
        self.assertIn("index", put)
        self.assertIn("index", get)
        (role,) = [r for r in f.roles if r["name"] == "partition0"]
        self.assertIn("a read of the handoff ring %extern+128 is one of its 4 elements",
                      [s.get("msg") for s in _exprs(role["body"]) if s.get("op") == "assume"])  # fmt: skip
        self.assertEqual([e for e in kir.validate(kir_of(f)) if "handoff" in e], [])

    def test_ring_put_after_the_loop(self) -> None:
        # BODY's putter with its puts into element i % 4: the last (-1) after the loop, at
        # the counter's exit value (one step past a trip's: still i >= 0)
        store = (
            SREM
            + "    add.s32 %r59, %r30, %r58;\n    st.shared.b32 [%r59+128], %r51;\n"
        )
        f = run(put=store, get=RING_GET)
        self.assertEqual(f.refusals, [])
        puts = events(f, "handoff_put")["partition1"]
        self.assertEqual([("index" in p, p["chan"]) for p in puts],
                         [(True, "%extern+128"), (True, "%extern+128")])  # fmt: skip
        self.assertEqual([e for e in kir.validate(kir_of(f)) if "handoff" in e], [])

    def test_refuted_counter_makes_no_ring(self) -> None:
        # element i of a counter stepped by 1 is a ring element (its bounds from the
        # induction variable); with the counter's add skipped when n == 0 a back edge adds
        # 0, so it is no induction variable: element i has no static bounds, no ring
        f = run(ring="1", wrap=False)
        self.assertEqual(f.refusals, [])
        self.assertTrue(events(f, "handoff_put")["partition1"])
        f = run(ring="1", wrap=False, skip=True)
        self.assertIn("reaches", refusal(f))
        self.assertNotIn("handoff", refusal(f))

    def test_ring_bounds(self) -> None:
        # a counter stepped by n, a parameter, is no induction variable: i % 4 may be
        # negative, so the ring holds the 7 words from 116 (a read at 128 + 4 (j % 4) is
        # element 3 + j % 4); element i itself has no static bounds and makes no ring
        f = run(ring="%r20")
        self.assertEqual(f.refusals, [])
        (role,) = [r for r in f.roles if r["name"] == "partition0"]
        self.assertIn("a read of the handoff ring %extern+116 is one of its 7 elements",
                      [s.get("msg") for s in _exprs(role["body"]) if s.get("op") == "assume"])  # fmt: skip
        f = run(ring="%r20", wrap=False)
        self.assertIn("reaches", refusal(f))
        self.assertNotIn("handoff", refusal(f))

    def test_ring_overwritten_by_another_role_refused(self) -> None:
        f = run(ring="1", default="    st.shared.b32 [global_smem+136], %r1;\n")
        self.assertIn("may overwrite the handoff channel %extern+128", refusal(f))

    def test_other_write_refused(self) -> None:
        f = run(default="    st.shared.b32 [global_smem+128], %r1;\n")
        self.assertIn("reaches", refusal(f))
        self.assertIn("may overwrite the handoff channel %extern+128", refusal(f))


# Records (frontend_ptx.md "Handoffs"): several 32-bit words put and read together, each its
# own element of a ring channel of the record's bytes.
V4_PUT = ("    add.s32 %r53, %r51, 7;\n"
          "    st.shared.v4.b32 [global_smem+128], {%r51, %r53, %r51, %r53};\n")  # fmt: skip
V4_GET = "    ld.shared.v4.b32 {%r62, %r63, %r64, %r65}, [global_smem+128];\n"
# stmatrix .x1 whose 8 row addresses are one row: lane t's register is word t % 4, here
# n + i + t % 4; ldmatrix .x1 of that row gives lane t word t % 4, lane 0's is word 0
MAT_PUT = ("    and.b32 %r53, %r1, 3;\n    add.s32 %r54, %r51, %r53;\n"
           "    stmatrix.sync.aligned.m8n8.x1.shared.b16 [global_smem+128], {%r54};\n")  # fmt: skip
MAT_GET = ("    ldmatrix.sync.aligned.m8n8.x1.shared.b16 {%r63}, [global_smem+128];\n"
           "    shfl.sync.idx.b32 %r62, %r63, 0, 31, -1;\n")  # fmt: skip
# a ring of 4 records at 128: element 4 (i % 4) + w (LLVM's i srem 4, shifted by 4)
REC_RING_PUT = SREM.replace("shl.b32 %r58, %r57, 2", "shl.b32 %r58, %r57, 4") + (
    "    add.s32 %r59, %r30, %r58;\n"
    "    st.shared.v4.b32 [%r59+128], {%r51, %r51, %r51, %r51};\n")  # fmt: skip
REC_RING_GET = RING_GET.replace(
    "shl.b32 %r68, %r67, 2", "shl.b32 %r68, %r67, 4"
).replace(
    "ld.shared.b32 %r62, [%r69+128]",
    "ld.shared.v4.b32 {%r62, %r63, %r64, %r65}, [%r69+128]",
)


def indices(evs: list[dict]) -> list:
    """The `index` of each event, its constant where it is one."""
    return [e["index"].get("v", e["index"]) if "index" in e else None for e in evs]


class Records(unittest.TestCase):
    def check_record(
        self, f: "T.Facts", words: int, first: int = 0, last: int | None = None
    ) -> None:
        """No refusal; partition1's two puts of `words` words each, partition0's gets of
        elements first .. last - 1 (default: the whole record, or two from `first`)."""
        self.assertEqual(f.refusals, [])
        puts, gets = events(f, "handoff_put"), events(f, "handoff_get")
        self.assertEqual(indices(puts["partition1"]), list(range(words)) * 2)
        last = last if last is not None else (first + 2 if first else words)
        self.assertEqual(indices(gets["partition0"]), list(range(first, last)))
        self.assertEqual({e["chan"] for e in puts["partition1"] + gets["partition0"]},
                         {"%extern+128"})  # fmt: skip
        self.assertFalse(puts["partition0"] or gets["partition1"])
        (store,) = events(f, "gstore")["partition0"]
        self.assertIn(gets["partition0"][0]["var"], str(store["offsets"]))
        self.assertEqual([e for e in kir.validate(kir_of(f)) if "handoff" in e], [])

    def test_v4(self) -> None:
        self.check_record(run(put=V4_PUT, get=V4_GET), 4)

    def test_v2(self) -> None:
        put = V4_PUT.replace("v4.b32 [global_smem+128], {%r51, %r53, %r51, %r53}",
                             "v2.b32 [global_smem+128], {%r51, %r53}")  # fmt: skip
        self.check_record(
            run(put=put, get="    ld.shared.v2.b32 {%r62, %r63}, [global_smem+128];\n"),
            2,
        )

    def test_part_of_a_record(self) -> None:
        # a v2 read of words 2 and 3 of a v4 record: elements 2 and 3
        f = run(
            put=V4_PUT, get="    ld.shared.v2.b32 {%r62, %r63}, [global_smem+136];\n"
        )
        self.check_record(f, 4, first=2)

    def test_one_word_of_a_record(self) -> None:
        # a 32-bit read of word 3 of a v4 record: element 3
        f = run(put=V4_PUT, get="    ld.shared.b32 %r62, [global_smem+140];\n")
        self.check_record(f, 4, first=3, last=4)

    def test_values_per_word(self) -> None:
        f = run(put=V4_PUT, get=V4_GET)
        vals = [
            json.dumps(e["value"]) for e in events(f, "handoff_put")["partition1"][:4]
        ]
        self.assertEqual(vals[0], vals[2])
        self.assertEqual(vals[1], vals[3])
        self.assertNotEqual(vals[0], vals[1])

    def test_matrix(self) -> None:
        f = run(put=MAT_PUT, get=MAT_GET)
        self.check_record(f, 4)
        vals = [
            json.dumps(e["value"]) for e in events(f, "handoff_put")["partition1"][:4]
        ]
        self.assertEqual(len(set(vals)), 4)  # n + i + w: one value per word

    def test_matrix_rows_differ_no_record(self) -> None:
        # lane t holds t / 4: the 8 rows written to the one row differ, no record
        put = MAT_PUT.replace("and.b32 %r53, %r1, 3", "shr.u32 %r53, %r1, 2")
        f = run(put=put, get=MAT_GET)
        self.assertIn("reaches", refusal(f))
        self.assertNotIn("handoff", refusal(f))

    def test_varying_word_no_record(self) -> None:
        put = V4_PUT.replace("{%r51, %r53, %r51, %r53}", "{%r51, %r53, %r1, %r53}")
        f = run(put=put, get=V4_GET)
        self.assertIn("reaches", refusal(f))
        self.assertNotIn("handoff", refusal(f))

    def test_varying_address_no_record(self) -> None:
        # the reader's address differs between threads: no get, the first refusal stays
        get = V4_GET.replace("[global_smem+128]", "[%r72+128]")
        f = run(put=V4_PUT, get=get)
        self.assertIn("reaches", refusal(f))

    def test_word_of_a_record_overwritten(self) -> None:
        f = run(
            put=V4_PUT,
            get=V4_GET,
            default="    st.shared.b32 [global_smem+136], %r1;\n",
        )
        self.assertIn("may overwrite the handoff channel %extern+128", refusal(f))

    def test_ring_of_records(self) -> None:
        f = run(put=REC_RING_PUT, get=REC_RING_GET)
        self.assertEqual(f.refusals, [])
        puts, gets = (
            events(f, "handoff_put")["partition1"],
            events(f, "handoff_get")["partition0"],
        )
        self.assertEqual((len(puts), len(gets)), (8, 4))
        self.assertEqual({e["chan"] for e in puts + gets}, {"%extern+128"})
        self.assertTrue(all("index" in e for e in puts + gets))
        # the reader's element has static bounds (j an induction variable >= 0): no assume
        (role,) = [r for r in f.roles if r["name"] == "partition0"]
        self.assertFalse([s for s in _exprs(role["body"]) if s.get("op") == "assume"])
        self.assertEqual([e for e in kir.validate(kir_of(f)) if "handoff" in e], [])

    def test_ring_read_without_bounds_assumes_its_elements(self) -> None:
        # the reader's counter steps by n (no induction variable): its record has no static
        # bounds, so the read assumes its 4 words lie in the ring of 16
        get = REC_RING_GET
        f = run(put=REC_RING_PUT, get=get, read_step="%r20")
        self.assertEqual(f.refusals, [])
        (role,) = [r for r in f.roles if r["name"] == "partition0"]
        self.assertIn("a read of the handoff ring %extern+128 is 4 of its 16 elements",
                      [s.get("msg") for s in _exprs(role["body"]) if s.get("op") == "assume"])  # fmt: skip


if __name__ == "__main__":
    unittest.main()
