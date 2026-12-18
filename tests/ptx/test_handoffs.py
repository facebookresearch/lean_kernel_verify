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
into a ring refuses the second translation. Rings of two putters right after one another, read
by a third role as one array (with bounds and without): each is a channel, the read a get of
the one holding its element, a put at an offset without bounds one into its role's ring; a
read whose bounds stay in one ring reads it alone; rings with a gap between them are not read
as one, nor is a put without bounds of a value that differs between threads, or of a role that
puts two rings, a put. Chains (KIR change 28): a role that reads
one channel and puts another, read by a third role (three translations; with two rounds the
third role's read stays Data), and a putter's read of its own channel. Records: four (two)
words put together by an
st.shared.v4 (v2) or a stmatrix .x1 of one row, read by an ld.shared.v4 (v2, a part of
the record, a 32-bit read of one word) or an ldmatrix .x1, are one element each of a ring
channel; rows that differ,
a word that differs between threads or a read at a varying address are no record; another
role's write into a record refuses; a ring of records, read with static bounds (no assume)
or without (an assume that the read's words are elements of the ring). Ring bounds from
remainders by 3 (affine_bounds): a ring of 3 records (words) put at a pointer stepped
beside a counter of unknown entry through LLVM's signed division (each put assumes its
record lies in the ring) and read through its unsigned division by a counter that a mov
of its increment writes (exact: no assume); a wrong magic number leaves the read's bounds
unshown (an assume), a pointer stepped out of proportion gives no ring, a ring of 4
records put through LLVM's truncated signed division by 4 (an assume); the unsigned
magic numbers that are a division by d for every 32-bit value, and the bounds and their
exactness on expressions. Rings in the CTA's own words of a sync tensor (gring.py): lane 0
of partition1 stores into w[1 + 2 pid + i % 2], partition0 reads w[1 + 2 pid + j % 2]
after its wait (`index` on both events, the store still a gsig); words two CTAs may share
(a stride of 1 for a ring of 2, no pid term, a 32-bit 2^31 pid that may wrap, a grid of
two rows), a store by threads known only at run time or of a value that differs between
threads, a read by part of the role, or another role's candidate put into the words give no
channel (the read's refusal stands); a write that is no put into the words refuses the
translation with the channel, one below every ring's words does not.
"""

import json
import sys
import tempfile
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
from ...frontend.ptx import (  # noqa: E402
    anchors,
    expr as E,
    interp,
    parse,
    translate as T,
)
from .fixtures.kernels import (  # noqa: E402
    kernel as kernel_text,
    run as run_family,
    statements,
)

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
    putter: str = "",
    reader: tuple[str, str] | None = None,
    **hooks: str,
) -> "T.Facts":
    """translate() of BODY; `ring`: partition1's loop is RING_PUTTER with that step (`wrap`
    false: its element i, not i % 4; `skip`: the counter's add skipped when n == 0);
    `read_step`: the step of partition0's counter; `putter`: partition1's loop instead of
    PUTTER; `reader`: what partition0 runs before its loop and at its counter's step."""
    loop = RING_PUTTER.replace("{step}", ring)
    if not wrap:
        loop = loop.replace(SREM, "    shl.b32 %r58, %r50, 2;\n")
    if skip:
        add = f"    add.s32 %r50, %r50, {ring};\n"
        skipped = "    setp.eq.s32 %p29, %r20, 0;\n    @%p29 bra $SKIPINC;\n" + add
        loop = loop.replace(add, skipped + "$SKIPINC:\n")
    tmpl = BODY.replace(PUTTER, loop) if ring else BODY
    if putter:
        tmpl = BODY.replace(PUTTER, putter.replace("{", "{{").replace("}", "}}"))
    if ring:
        hooks.setdefault("get", RING_GET)
    body = tmpl.format(default=default, **{**WORD, **hooks})
    body = body.replace(
        "    add.s32 %r60, %r60, 1;\n", f"    add.s32 %r60, %r60, {read_step};\n"
    )
    if reader is not None:
        body = body.replace(
            "    mov.u32 %r60, 0;\n$RL:", f"    mov.u32 %r60, 0;\n{reader[0]}$RL:"
        )
        body = body.replace(f"    add.s32 %r60, %r60, {read_step};\n", reader[1])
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

    def test_putter_gets_a_channel(self) -> None:
        # partition0 also puts a word partition1 reads after a wait (KIR change 28: a
        # putter may read a channel): both roles get, in a cycle Lean takes as a limit
        f = run(get=WORD["get"] + "    st.shared.b32 [global_smem+132], %r60;\n",
                put=WORD["put"] + "    ld.shared.b32 %r55, [global_smem+132];\n")  # fmt: skip
        self.assertEqual(f.refusals, [])
        gets = events(f, "handoff_get")
        self.assertEqual({e["chan"] for e in gets["partition1"]}, {"%extern+132"})
        self.assertEqual({e["chan"] for e in gets["partition0"]}, {"%extern+128"})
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

    def test_rings_of_two_putters_read_as_one_array(self) -> None:
        # partition1 puts the ring at 128 (4 words: element i % 4), default the one right
        # after it at 144 (element k % 4 for k < 2, then one at element n, an offset without
        # bounds), partition0 reads 128 + 4 j (no bounds: it may read either ring). Both are
        # channels; the read is a get of the one holding element j of the 8, the put at
        # element n one of default's ring, each under a KIR assume
        second = """    mov.u32 %r80, 0;
$DL:
    shr.s32 %r81, %r80, 31;
    shr.u32 %r82, %r81, 30;
    add.s32 %r83, %r80, %r82;
    and.b32 %r84, %r83, -4;
    sub.s32 %r85, %r80, %r84;
    shl.b32 %r86, %r85, 2;
    add.s32 %r87, %r30, %r86;
    st.shared.b32 [%r87+144], %r80;
    add.s32 %r80, %r80, 1;
    setp.lt.u32 %p26, %r80, 2;
    @%p26 bra $DL;
    shl.b32 %r88, %r20, 2;
    add.s32 %r89, %r30, %r88;
    st.shared.b32 [%r89+144], %r20;
"""
        get = """    shl.b32 %r68, %r60, 2;
    add.s32 %r69, %r30, %r68;
    ld.shared.b32 %r62, [%r69+128];
"""
        # (j + n: a read without bounds, from the ring holding the constant of its offset)
        unbounded = get.replace("shl.b32 %r68, %r60, 2;",
                                "add.s32 %r67, %r60, %r20;\n    shl.b32 %r68, %r67, 2;")  # fmt: skip
        for g in (get, unbounded):
            with self.subTest(get=g):
                self.two_putters(run(default=second, ring="1", get=g))
        # a read whose bounds stay in partition1's ring (element j % 4) reads that ring alone:
        # default's is no channel, the read one get under the ring's own assume
        f = run(default=second, ring="1")
        self.assertEqual(f.refusals, [])
        self.assertEqual(events(f, "handoff_put")["default"], [])
        gets = events(f, "handoff_get")["partition0"]
        self.assertEqual([g["chan"] for g in gets], ["%extern+128"])

    def two_putters(self, f: "T.Facts") -> None:
        self.assertEqual(f.refusals, [])
        self.assertEqual([p["chan"] for p in events(f, "handoff_put")["partition1"]],
                         ["%extern+128"])  # fmt: skip
        self.assertEqual([p["chan"] for p in events(f, "handoff_put")["default"]],
                         ["%extern+144", "%extern+144"])  # fmt: skip
        gets = events(f, "handoff_get")["partition0"]
        self.assertEqual([g["chan"] for g in gets], ["%extern+128", "%extern+144"])
        msgs = {r["name"]: [s.get("msg") for s in _exprs(r["body"]) if s.get("op") == "assume"]
                for r in f.roles}  # fmt: skip
        self.assertIn("a read of the handoff rings %extern+128, %extern+144 is one of their 8 "
                      "elements", msgs["partition0"])  # fmt: skip
        self.assertIn("a put of the handoff ring %extern+144 is one of its 4 elements",
                      msgs["default"])  # fmt: skip
        (inside,) = [s for r in f.roles if r["name"] == "partition0" for s in _exprs(r["body"])
                     if s.get("op") == "assume" and "rings" in s.get("msg", "")]  # fmt: skip
        self.assertEqual(
            (inside["cond"]["a"]["b"]["v"], inside["cond"]["b"]["b"]["v"]), (0, 8)
        )
        self.assertEqual([e for e in kir.validate(kir_of(f)) if "handoff" in e], [])

    def test_rings_of_two_putters_limits(self) -> None:
        # test_rings_of_two_putters_read_as_one_array's kernel, read without bounds
        get = """    add.s32 %r67, %r60, %r20;
    shl.b32 %r68, %r67, 2;
    add.s32 %r69, %r30, %r68;
    ld.shared.b32 %r62, [%r69+128];
"""
        loop = """    mov.u32 %r80, 0;
$DL:
    shr.s32 %r81, %r80, 31;
    shr.u32 %r82, %r81, 30;
    add.s32 %r83, %r80, %r82;
    and.b32 %r84, %r83, -4;
    sub.s32 %r85, %r80, %r84;
    shl.b32 %r86, %r85, 2;
    add.s32 %r87, %r30, %r86;
    st.shared.b32 [%r87+START], %r80;
EXTRA    add.s32 %r80, %r80, 1;
    setp.lt.u32 %p26, %r80, 2;
    @%p26 bra $DL;
    shl.b32 %r88, %r20, 2;
    add.s32 %r89, %r30, %r88;
    st.shared.b32 [%r89+144], VALUE;
"""

        def second(start: int = 144, extra: str = "", value: str = "%r20") -> str:
            out = loop.replace("START", str(start)).replace("EXTRA", extra)
            return out.replace("VALUE", value)

        def assumes(f: "T.Facts", role: str) -> list:
            return [s.get("msg") for r in f.roles if r["name"] == role
                    for s in _exprs(r["body"]) if s.get("op") == "assume"]  # fmt: skip

        # a gap between the rings (default's at 148): no chain, default's ring no channel
        f = run(default=second(148), ring="1", get=get)
        self.assertEqual(f.refusals, [])
        self.assertEqual(events(f, "handoff_put")["default"], [])
        gets = events(f, "handoff_get")["partition0"]
        self.assertEqual([g["chan"] for g in gets], ["%extern+128"])
        # a put at an offset without bounds of a value that differs between threads: no put,
        # a write that assumes it misses the channels
        f = run(default=second(value="%r1"), ring="1", get=get)
        self.assertEqual(f.refusals, [])
        puts = events(f, "handoff_put")["default"]
        self.assertEqual([p["chan"] for p in puts], ["%extern+144"])
        self.assertIn("a shared write misses the handoff channel %extern+144",
                      assumes(f, "default"))  # fmt: skip
        # default puts two rings of the region (144 and 160): its put without bounds is in
        # neither, a write that assumes it misses the channels
        extra = "    st.shared.b32 [%r87+160], %r80;\n"
        f = run(default=second(extra=extra), ring="1", get=get)
        self.assertEqual(f.refusals, [])
        self.assertEqual(sorted({p["chan"] for p in events(f, "handoff_put")["default"]}),
                         ["%extern+144", "%extern+160"])  # fmt: skip
        self.assertEqual(len(events(f, "handoff_put")["default"]), 2)
        self.assertIn("a shared write misses the handoff channel %extern+144",
                      assumes(f, "default"))  # fmt: skip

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


# Chained handoffs (KIR change 28): partition0 reads A (+128) and puts it into B (+132) before
# its arrive on +80; the default role waits on +80 and stores to x at B. Three translations:
# the first finds A; with A, partition0's put of B carries a value, so the second finds B.
CHAIN = {
    "get": WORD["get"] + "    st.shared.b32 [global_smem+132], %r62;\n",
    "default": """    mov.u32 %r91, 0;
$DW:
    mbarrier.try_wait.parity.shared::cta.b64 %p25, [global_smem+80], %r91;
    @!%p25 bra $DW;
    ld.shared.b32 %r90, [global_smem+132];
    mul.wide.s32 %rd40, %r90, 4;
    add.s64 %rd41, %rd1, %rd40;
    setp.eq.u32 %p26, %r1, 0;
    @%p26 st.global.b32 [%rd41], %r1;
""",
}


class Chains(unittest.TestCase):
    def test_chain(self) -> None:
        f = run(**CHAIN)
        self.assertEqual(f.refusals, [])
        puts, gets = events(f, "handoff_put"), events(f, "handoff_get")
        self.assertEqual({e["chan"] for e in gets["partition0"]}, {"%extern+128"})
        self.assertEqual({e["chan"] for e in puts["partition0"]}, {"%extern+132"})
        self.assertEqual({e["chan"] for e in gets["default"]}, {"%extern+132"})
        # partition0 puts the value it read
        self.assertIn(
            gets["partition0"][0]["var"], json.dumps(puts["partition0"][0]["value"])
        )
        self.assertEqual([e for e in kir.validate(kir_of(f)) if "handoff" in e], [])

    def test_chain_needs_three_translations(self) -> None:
        # with two (the rounds before this change) the default role's read of B stays Data
        with mock.patch.object(T, "_HANDOFF_ROUNDS", 1):
            f = run(**CHAIN)
        self.assertIn(
            "translated again with the handoff channel(s) %extern+128", refusal(f)
        )

    def test_own_channel(self) -> None:
        # partition1 reads the word it put, after its wait on +80, and stores to x at it
        own = ("    ld.shared.b32 %r92, [global_smem+128];\n    mul.wide.s32 %rd42, %r92, 4;\n"
               "    add.s64 %rd43, %rd1, %rd42;\n    setp.eq.u32 %p27, %r1, 224;\n"
               "    @%p27 st.global.b32 [%rd43], %r1;\n")  # fmt: skip
        body = BODY.replace("    add.s32 %r50, %r50, 1;\n    setp.lt.u32 %p21",
                            own + "    add.s32 %r50, %r50, 1;\n    setp.lt.u32 %p21")  # fmt: skip
        with mock.patch.object(sys.modules[__name__], "BODY", body):
            f = run()
        self.assertEqual(f.refusals, [])
        gets = events(f, "handoff_get")
        self.assertEqual({e["chan"] for e in gets["partition1"]}, {"%extern+128"})
        self.assertEqual([e for e in kir.validate(kir_of(f)) if "handoff" in e], [])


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


# A ring of 4 stages 48 bytes apart (a stage struct): field a at 160 + 48 s, field b at
# 164 + 48 s, beside per-lane words at 128 + 48 s + 4 (lane % 4) (residues 32 .. 47 mod 48,
# the fields' 16 and 20): each field is a ring of its own, its elements the words 48 apart
STRIDED_PUT = SREM.replace("shl.b32 %r58, %r57, 2", "mul.lo.s32 %r58, %r57, 48") + (
    "    add.s32 %r59, %r30, %r58;\n"
    "    st.shared.b32 [%r59+160], %r51;\n"
    "    add.s32 %r53, %r51, 7;\n"
    "    st.shared.b32 [%r59+164], %r53;\n"
    "    and.b32 %r54, %r1, 3;\n    shl.b32 %r54, %r54, 2;\n    add.s32 %r55, %r59, %r54;\n"
    "    st.shared.b32 [%r55+128], %r1;\n")  # fmt: skip
STRIDED_GET = RING_GET.replace(
    "shl.b32 %r68, %r67, 2", "mul.lo.s32 %r68, %r67, 48"
).replace("ld.shared.b32 %r62, [%r69+128]", "ld.shared.b32 %r62, [%r69+164]")
# a dense read at 164 + 4 (j % 4): its constant at field b's residue, its varying part no
# multiple of 48 (j % 4 = 1 names the word 168, between field b's elements)
DENSE_GET = RING_GET.replace(
    "ld.shared.b32 %r62, [%r69+128]", "ld.shared.b32 %r62, [%r69+164]"
)
# the putter of field b alone (one strided ring channel); after its loop a store at 168 + 48 n
# (n a parameter: no bounds, so an unbounded put of that channel), a word between its elements
STRIDE_PUTTER = PUTTER.replace(
    "{put}    mbarrier.arrive.shared::cta.b64 %rd30, [global_smem+72];",
    SREM.replace("shl.b32 %r58, %r57, 2", "mul.lo.s32 %r58, %r57, 48")
    + "    add.s32 %r59, %r30, %r58;\n    st.shared.b32 [%r59+164], %r51;\n"
    "    mbarrier.arrive.shared::cta.b64 %rd30, [global_smem+72];",
).replace(
    "{put}    mbarrier.arrive.shared::cta.b64 %rd31, [global_smem+72];",
    "    mul.lo.s32 %r90, %r20, 48;\n    add.s32 %r91, %r30, %r90;\n"
    "    st.shared.b32 [%r91+168], %r51;\n"
    "    mbarrier.arrive.shared::cta.b64 %rd31, [global_smem+72];",
)
STRIDE_MSG = "of the handoff ring %extern+164 is one of its elements, 48 bytes apart"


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

    def test_rings_of_a_stage_struct(self) -> None:
        # two fields of a 48-byte stage struct, beside per-lane words: one ring channel each
        # (their words apart modulo 48); the reader's get of field b is its ring's element
        # (offset - 164) / 4, and the per-lane words write neither ring
        f = run(put=STRIDED_PUT, get=STRIDED_GET)
        self.assertEqual(f.refusals, [])
        puts, gets = (
            events(f, "handoff_put")["partition1"],
            events(f, "handoff_get")["partition0"],
        )
        self.assertEqual({e["chan"] for e in puts}, {"%extern+160", "%extern+164"})
        self.assertEqual({e["chan"] for e in gets}, {"%extern+164"})
        self.assertTrue(all("index" in e for e in puts + gets))
        self.assertEqual([e for e in kir.validate(kir_of(f)) if "handoff" in e], [])
        # per-lane words that reach field a's residue (148 + 48 s + 4 (lane % 4): 4 .. 19):
        # a write of its ring, refused
        g = run(put=STRIDED_PUT.replace("[%r55+128]", "[%r55+148]"), get=STRIDED_GET)
        self.assertIn("may overwrite the handoff channel %extern+160", refusal(g))
        # a two-word read of fields a and b reads two rings, no record of one: no get
        two = STRIDED_GET.replace("ld.shared.b32 %r62, [%r69+164]",
                                  "ld.shared.v2.b32 {%r62, %r63}, [%r69+160]")  # fmt: skip
        h = run(put=STRIDED_PUT, get=two)
        self.assertNotIn("handoff_get", json.dumps(h.roles))

    def test_strided_ring_accesses_assume_its_elements(self) -> None:
        # a strided ring's elements are the words 48 apart only: an access whose offset is
        # not 164 plus multiples of 48 by its form assumes it is one of them (else no put of
        # the channel holds the word); the accesses of the stage struct are by their form
        def stride_assumes(f: "T.Facts", role: str) -> list[str]:
            (r,) = [r for r in f.roles if r["name"] == role]
            return [x.get("msg", "") for x in _exprs(r["body"])
                    if x.get("op") == "assume" and STRIDE_MSG in x.get("msg", "")]  # fmt: skip

        f = run(put=STRIDED_PUT, get=STRIDED_GET)
        self.assertEqual(
            (stride_assumes(f, "partition0"), stride_assumes(f, "partition1")), ([], [])
        )
        # a dense read (element j % 4: 1, 2, 3 between the elements) of field b's channel
        g = run(put=STRIDED_PUT, get=DENSE_GET)
        self.assertEqual(g.refusals, [])
        self.assertEqual(stride_assumes(g, "partition0"), ["a read " + STRIDE_MSG])
        (role,) = [r for r in g.roles if r["name"] == "partition0"]
        order = [x.get("ev") or x.get("msg") for x in _exprs(role["body"])
                 if x.get("ev") == "handoff_get" or STRIDE_MSG in x.get("msg", "")]  # fmt: skip
        self.assertEqual(order, ["a read " + STRIDE_MSG, "handoff_get"])
        # an unbounded put at 168 + 48 n into field b's channel (element 1 + 12 n)
        h = run(putter=STRIDE_PUTTER, get=STRIDED_GET)
        self.assertEqual(h.refusals, [])
        puts = events(h, "handoff_put")["partition1"]
        self.assertEqual([p["chan"] for p in puts], ["%extern+164", "%extern+164"])
        self.assertEqual(stride_assumes(h, "partition1"), ["a put " + STRIDE_MSG])

    def test_ring_read_without_bounds_assumes_its_elements(self) -> None:
        # the reader's counter steps by n (no induction variable): its record has no static
        # bounds, so the read assumes its 4 words lie in the ring of 16
        get = REC_RING_GET
        f = run(put=REC_RING_PUT, get=get, read_step="%r20")
        self.assertEqual(f.refusals, [])
        (role,) = [r for r in f.roles if r["name"] == "partition0"]
        self.assertIn("a read of the handoff ring %extern+128 is 4 of its 16 elements",
                      [s.get("msg") for s in _exprs(role["body"]) if s.get("op") == "assume"])  # fmt: skip


# A ring of 3 records at 128 (frontend_ptx.md "Basic induction variables", affine_bounds):
# partition1's counter c starts at n (no constant entry) beside a pointer p = 16 c stepped
# by 16, and puts n + t (then -1) at p - 48 (c / 3) (LLVM's signed division by 3:
# mul.hi.s32 by 0x55555556 plus the sign bit), the record of c mod 3 where c >= 0;
# partition0's counter j (written by a mov of j + 1) beside a pointer stepped by 16 reads
# the record of j mod 3 through LLVM's unsigned division (mul.hi.u32 by 0xAAAAAAAB, >> 1).
MOD3_PUTTER = """    mov.u32 %r50, %r20;
    mov.u32 %r82, 0;
    shl.b32 %r80, %r20, 4;
    add.s32 %r81, %r80, %r30;
$PL:
    setp.lt.u32 %p21, %r82, 2;
    add.s32 %r51, %r20, %r82;
    selp.b32 %r51, %r51, -1, %p21;
    mul.hi.s32 %r53, %r50, 1431655766;
    shr.u32 %r54, %r53, 31;
    add.s32 %r55, %r53, %r54;
    mul.lo.s32 %r56, %r55, -48;
    add.s32 %r57, %r81, %r56;
    st.shared.v4.b32 [%r57+128], {%r51, %r51, %r51, %r51};
    mbarrier.arrive.shared::cta.b64 %rd30, [global_smem+72];
    @!%p21 bra $RET;
    and.b32 %r52, %r82, 1;
$PW:
    mbarrier.try_wait.parity.shared::cta.b64 %p20, [global_smem+80], %r52;
    @!%p20 bra $PW;
    add.s32 %r50, %r50, 1;
    add.s32 %r81, %r81, 16;
    add.s32 %r82, %r82, 1;
    bra.uni $PL;
"""
MOD3_GET = """    mul.hi.u32 %r63, %r60, -1431655765;
    shr.u32 %r64, %r63, 1;
    mul.lo.s32 %r65, %r64, -48;
    add.s32 %r66, %r86, %r65;
    ld.shared.v4.b32 {%r62, %r67, %r68, %r69}, [%r66+128];
"""
MOD3_READER = ("    mov.u32 %r86, %r30;\n",
               "    add.s32 %r85, %r60, 1;\n    add.s32 %r86, %r86, 16;\n    mov.u32 %r60, %r85;\n")  # fmt: skip


def assumes(f: "T.Facts", role: str) -> list:
    """The messages of the KIR assumes of a role's body."""
    (r,) = [r for r in f.roles if r["name"] == role]
    return [s.get("msg") for s in _exprs(r["body"]) if s.get("op") == "assume"]


class RingBounds(unittest.TestCase):
    def test_records_mod3(self) -> None:
        f = run(putter=MOD3_PUTTER, get=MOD3_GET, reader=MOD3_READER)
        self.assertEqual(f.refusals, [])
        puts, gets = (
            events(f, "handoff_put")["partition1"],
            events(f, "handoff_get")["partition0"],
        )
        # one put of 4 words in partition1's loop, one read of 4 words in partition0's
        self.assertEqual((len(puts), len(gets)), (4, 4))
        self.assertEqual({e["chan"] for e in puts + gets}, {"%extern+128"})
        self.assertEqual([e for e in kir.validate(kir_of(f)) if "handoff" in e], [])
        # c may be negative: the put assumes its record lies in the ring of 12 words
        self.assertEqual(assumes(f, "partition1"),
                         ["a put of the handoff ring %extern+128 is 4 of its 12 elements"])  # fmt: skip
        # j mod 3 through the unsigned division lies in [0, 2] for any j: no assume
        self.assertEqual(assumes(f, "partition0"), [])

    def test_wrong_unsigned_magic_assumes(self) -> None:
        # 0xAAAAAAAA is no division by 3 for every j: the read's bounds are not shown,
        # it assumes its words lie in the ring
        get = MOD3_GET.replace("-1431655765", "-1431655766")
        f = run(putter=MOD3_PUTTER, get=get, reader=MOD3_READER)
        self.assertEqual(f.refusals, [])
        self.assertIn("a read of the handoff ring %extern+128 is 4 of its 12 elements",
                      assumes(f, "partition0"))  # fmt: skip

    def test_pointer_out_of_step_no_ring(self) -> None:
        # a pointer stepped by 32 beside c: p - 48 (c / 3) is no remainder, no ring
        putter = MOD3_PUTTER.replace(
            "add.s32 %r81, %r81, 16;", "add.s32 %r81, %r81, 32;"
        )
        putter = putter.replace("shl.b32 %r80, %r20, 4;", "shl.b32 %r80, %r20, 5;")
        f = run(putter=putter, get=MOD3_GET, reader=MOD3_READER)
        self.assertIn("reaches", refusal(f))
        self.assertNotIn("handoff", refusal(f))

    def test_records_mod4_truncated_division(self) -> None:
        # a ring of 4 records put at p - 64 trunc(c / 4) (LLVM's signed division by 4: the
        # bias, then >>s 2), c of unknown entry: each put assumes its record lies in the ring
        putter = MOD3_PUTTER.replace(
            """    mul.hi.s32 %r53, %r50, 1431655766;
    shr.u32 %r54, %r53, 31;
    add.s32 %r55, %r53, %r54;
    mul.lo.s32 %r56, %r55, -48;
    add.s32 %r57, %r81, %r56;
""",
            """    shr.s32 %r53, %r50, 31;
    shr.u32 %r54, %r53, 30;
    add.s32 %r55, %r50, %r54;
    shr.s32 %r56, %r55, 2;
    shl.b32 %r58, %r56, 6;
    sub.s32 %r57, %r81, %r58;
""")  # fmt: skip
        f = run(putter=putter, get=REC_RING_GET)
        self.assertEqual(f.refusals, [])
        self.assertEqual({e["chan"] for e in events(f, "handoff_put")["partition1"]},
                         {"%extern+128"})  # fmt: skip
        self.assertEqual(assumes(f, "partition1"),
                         ["a put of the handoff ring %extern+128 is 4 of its 16 elements"])  # fmt: skip
        self.assertEqual(assumes(f, "partition0"), [])

    def test_words_mod3(self) -> None:
        # one word per element: p = 4 c, the word of c mod 3
        putter = (MOD3_PUTTER.replace("shl.b32 %r80, %r20, 4;", "shl.b32 %r80, %r20, 2;")
                  .replace("mul.lo.s32 %r56, %r55, -48;", "mul.lo.s32 %r56, %r55, -12;")
                  .replace("st.shared.v4.b32 [%r57+128], {%r51, %r51, %r51, %r51};",
                           "st.shared.b32 [%r57+128], %r51;")
                  .replace("add.s32 %r81, %r81, 16;", "add.s32 %r81, %r81, 4;"))  # fmt: skip
        get = (MOD3_GET.replace("mul.lo.s32 %r65, %r64, -48;", "mul.lo.s32 %r65, %r64, -12;")
               .replace("ld.shared.v4.b32 {%r62, %r67, %r68, %r69}, [%r66+128];",
                        "ld.shared.b32 %r62, [%r66+128];"))  # fmt: skip
        reader = (MOD3_READER[0], MOD3_READER[1].replace("%r86, 16;", "%r86, 4;"))
        f = run(putter=putter, get=get, reader=reader)
        self.assertEqual(f.refusals, [])
        puts = events(f, "handoff_put")["partition1"]
        self.assertEqual({e["chan"] for e in puts}, {"%extern+128"})
        self.assertEqual(assumes(f, "partition1"),
                         ["a put of the handoff ring %extern+128 is one of its 3 elements"])  # fmt: skip


class Remainders(unittest.TestCase):
    """interp._udiv_magic and interp.affine_bounds on expressions."""

    X = E.var("x", 32)

    def udiv(self, m: int, s: int) -> tuple:
        p = E.bin("mul", E.ext(self.X, 64, False), E.const(m, 64))
        q = E.trunc(E.bin("lshr", p, E.const(32, 64)), 32)
        return E.bin("lshr", q, E.const(s, 32)) if s else q

    def test_udiv_magic(self) -> None:
        self.assertEqual(interp._udiv_magic(self.udiv(0xAAAAAAAB, 1)), (self.X, 3))
        self.assertEqual(interp._udiv_magic(self.udiv(0xCCCCCCCD, 2)), (self.X, 5))
        self.assertIsNone(interp._udiv_magic(self.udiv(0xAAAAAAAA, 1)))
        self.assertIsNone(
            interp._udiv_magic(self.udiv(0x55555556, 0))
        )  # x / 3 fails at 2^32 - 1

    def test_udiv_magic_divides(self) -> None:
        # the claim: a recognized form is x udiv d for every 32-bit x
        for m, s in (
            (0xAAAAAAAB, 1),
            (0xCCCCCCCD, 2),
            (0x24924925, 0),
            (0xAAAAAAAB, 3),
        ):
            got = interp._udiv_magic(self.udiv(m, s))
            if got is None:
                continue
            d = got[1]
            for x in (0, 1, d - 1, d, 2**31 - 1, 2**31, 2**32 - 2, 2**32 - 1, 12345678):
                self.assertEqual((x * m) >> (32 + s), x // d, (m, s, x))

    def test_affine_bounds(self) -> None:
        c, p = E.var("c", 32), E.var("p", 32)
        q = self.udiv(0xAAAAAAAB, 1)
        q = E.subst(q, {"x": c})
        e = E.bin(
            "add", E.bin("sub", p, E.bin("mul", q, E.const(48, 32))), E.const(128, 32)
        )
        n = E.var("n", 32)
        affine = {
            "c": (n, 1, 32, 7, 100),
            "p": (E.bin("shl", n, E.const(4, 32)), 16, 32, 7, 100),
        }
        self.assertEqual(interp.affine_bounds(affine, e), (128, 160, True))
        # the signed division needs c >= 0: not exact
        h = E.trunc(E.bin("lshr", E.bin("mul", E.ext(c, 64, True), E.const(0x55555556, 64)),
                          E.const(32, 64)), 32)  # fmt: skip
        sq = E.bin("add", h, E.bin("lshr", h, E.const(31, 32)))
        e2 = E.bin(
            "add", E.bin("add", p, E.bin("mul", sq, E.const(-48, 32))), E.const(128, 32)
        )
        self.assertEqual(interp.affine_bounds(affine, e2), (128, 160, False))
        self.assertIsNone(interp.affine_bounds(affine, e2, nonneg=False) and None)
        # with c's entry constant (c >= 0 over the budget) it is exact
        affine0 = {
            "c": (E.const(0, 32), 1, 32, 7, 100),
            "p": (E.const(0, 32), 16, 32, 7, 100),
        }
        self.assertEqual(interp.affine_bounds(affine0, e2), (128, 160, True))
        # LLVM's signed division by 4, truncated: (c + bias) >>s 2, the bias c's sign bits
        bias = E.bin("lshr", E.bin("ashr", c, E.const(31, 32)), E.const(30, 32))
        tq = E.bin("ashr", E.bin("add", c, bias), E.const(2, 32))
        e3 = E.bin(
            "add", E.bin("sub", p, E.bin("shl", tq, E.const(6, 32))), E.const(128, 32)
        )
        self.assertEqual(interp.affine_bounds(affine, e3), (128, 176, False))
        self.assertEqual(interp.affine_bounds(affine0, e3), (128, 176, True))
        # entries that do not cancel (p's is not 16 times c's): no bounds
        bad = {**affine, "p": (E.bin("shl", n, E.const(3, 32)), 16, 32, 7, 100)}
        self.assertIsNone(interp.affine_bounds(bad, e))


# Handoff rings in the CTA's own words of a sync tensor (gring.py): partition1's lane 0
# stores n, n + 1, then -1 into w[1 + 2 pid + i % 2] (a ring of 2 words per CTA of a sync
# tensor), partition0 reads w[1 + 2 pid + j % 2] with a volatile load after its j-th wait.
G_PUT = """    mov.u32 %r80, %ctaid.x;
    shl.b32 %r81, %r80, {stride};
    and.b32 %r82, %r50, 1;
    add.s32 %r83, %r81, %r82;
    add.s32 %r84, %r83, 1;
    mul.wide.u32 %rd40, %r84, 4;
    add.s64 %rd41, %rd2, %rd40;
    mov.u32 %r85, %laneid;
    setp.eq.u32 %p30, %r85, 0;
    @%p30 st.global.b32 [%rd41], {value};
"""
G_GET = """    mov.u32 %r86, %ctaid.x;
    shl.b32 %r87, %r86, {stride};
    and.b32 %r88, %r60, 1;
    add.s32 %r89, %r87, %r88;
    add.s32 %r90, %r89, 1;
    mul.wide.u32 %rd42, %r90, 4;
    add.s64 %rd43, %rd2, %rd42;
    ld.volatile.global.b32 %r62, [%rd43];
"""
G_PUTTER = """    mov.u32 %r50, 0;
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


def run_g(put: str = "", get: str = G_GET, default: str = "", grid: tuple[int, int, int] = (2, 1, 1),
          stride: str = "1", value: str = "%r51") -> "T.Facts":  # fmt: skip
    """translate() of BODY with the words of the sync tensor w (gring.py) for the channel:
    `put` partition1's store (default G_PUT with `stride` the shift of pid and `value` the
    stored register), `get` partition0's load, `default` the default role's code, `grid`
    every launch record's grid."""
    put = put or G_PUT.replace("{stride}", stride).replace("{value}", value)
    get = get.replace("{stride}", stride)
    body = BODY.replace(
        "    ld.param.b32 %r20, [k_param_1];\n",
        "    ld.param.b32 %r20, [k_param_1];\n    ld.param.u64 %rd2, [k_param_2];\n",
    )
    assert G_PUTTER in body
    body = body.format(default=default, put=put, get=get)
    text = f"""
.version 9.3
.target sm_100a
.address_size 64
.extern .shared .align 1024 .b8 global_smem[];
.visible .entry k(.param .u64 .ptr .global .align 1 k_param_0, .param .b32 k_param_1,
                  .param .u64 .ptr .global .align 1 k_param_2)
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
              {"i": 1, "ptx": "k_param_1", "name": "n", "kind": "scalar", "size": 4, "value": 3},
              {"i": 2, "ptx": "k_param_2", "name": "w", "kind": "ptr", "size": 8, "value": 0x40000}]  # fmt: skip
    recs = [
        {
            "block": [256, 1, 1],
            "cluster": [1, 1, 1],
            "grid": list(grid),
            "params": params,
        }
    ]
    table = T.param_table(recs, "ttgir", None, [])
    pol = T.policy("ttgir", src_root=SRC, params=table, gsync=True, sync_tensors=["w"],
                   tensors={"x": {"elem_bytes": 4}, "w": {"elem_bytes": 4}})  # fmt: skip
    return T.translate(text, "k", recs, pol)


class GlobalRings(unittest.TestCase):
    """Handoff rings in the CTA's own words of a sync tensor (gring.py)."""

    def no_channel(self, f: "T.Facts") -> None:
        """The read's refusal stands, no channel tried."""
        self.assertIn(": a read of the sync tensor w outside a spin wait", refusal(f))
        self.assertNotIn("translated again", refusal(f))

    def test_ring_of_the_ctas_words(self) -> None:
        f = run_g()
        self.assertEqual(f.refusals, [])
        puts, gets = events(f, "handoff_put"), events(f, "handoff_get")
        self.assertEqual(len(puts["partition1"]), 2)  # in the loop, and after it
        self.assertEqual(len(gets["partition0"]), 1)
        self.assertEqual({e["chan"] for e in puts["partition1"] + gets["partition0"]},
                         {"%g:w+1"})  # fmt: skip
        self.assertTrue(
            all("index" in e for e in puts["partition1"] + gets["partition0"])
        )
        # the store stays a gsig of its word (its bounds checked), by its one thread
        self.assertEqual(len(events(f, "gsig")["partition1"]), 2)
        (store,) = events(f, "gstore")["partition0"]
        self.assertIn(gets["partition0"][0]["var"], str(store["offsets"]))
        k = kir_of(f)
        w = {**k["tensors"][0], "name": "w", "sync": {"width": 32}}
        k["tensors"].append(w)
        k["case"]["inputs"][0]["params"] = {n: 0 for n in f.params}
        self.assertEqual(kir.validate(k), [])

    def test_not_the_ctas_own_words(self) -> None:
        # CTAs overlap (a stride of 1 word for a ring of 2), or the 32-bit pid term may
        # wrap (2^31 pid)
        for stride in ("0", "31"):
            with self.subTest(stride=stride):
                self.no_channel(run_g(stride=stride))
        # no pid term
        self.no_channel(
            run_g(
                put=G_PUT.replace("{value}", "%r51").replace(
                    "    shl.b32 %r81, %r80, {stride};\n", "    mov.u32 %r81, 0;\n"
                ),
                get=G_GET.replace(
                    "    shl.b32 %r87, %r86, {stride};\n", "    mov.u32 %r87, 0;\n"
                ),
            )
        )

    def test_threads_that_store_and_read(self) -> None:
        # a store by threads only known at run time (lane == n) is no put; a read by part
        # of the role no get
        put = (
            G_PUT.replace("{stride}", "1")
            .replace("{value}", "%r51")
            .replace("setp.eq.u32 %p30, %r85, 0;", "setp.eq.u32 %p30, %r85, %r20;")
        )
        self.no_channel(run_g(put=put))
        get = G_GET.replace(
            "    ld.volatile", "    setp.lt.u32 %p31, %r1, 200;\n    @%p31 ld.volatile"
        )
        self.no_channel(run_g(get=get))

    def test_grid_of_several_rows(self) -> None:
        self.no_channel(run_g(grid=(2, 2, 1)))

    def test_value_that_differs_between_threads(self) -> None:
        put = (
            G_PUT.replace("{stride}", "1")
            .replace("{value}", "%r91")
            .replace(
                "    @%p30 st.global", "    add.s32 %r91, %r51, %r85;\n    st.global"
            )
        )
        self.no_channel(run_g(put=put))

    def test_another_write_of_a_window(self) -> None:
        clob = ("    mov.u32 %r92, %ctaid.x;\n    shl.b32 %r93, %r92, 1;\n"
                "    mul.wide.u32 %rd44, %r93, 4;\n    add.s64 %rd45, %rd2, %rd44;\n"
                "    setp.eq.u32 %p31, %r1, 0;\n"
                "    @%p31 st.global.b32 [%rd45+4], %r20;\n")  # fmt: skip
        # another role's candidate put into the words: no channel
        self.no_channel(run_g(default=clob))
        # a write that is no candidate (a value that differs between threads) refuses
        f = run_g(default=clob.replace("    @%p31 st.global.b32 [%rd45+4], %r20;",
                                       "    st.global.b32 [%rd45+4], %r1;"))  # fmt: skip
        self.assertIn(
            "a write of w that may overwrite the handoff ring %g:w+1", refusal(f)
        )
        # a word below every ring's (a claim cursor's) stays fine
        low = "    setp.eq.u32 %p31, %r1, 0;\n    @%p31 st.global.b32 [%rd2], %r20;\n"
        self.assertEqual(run_g(default=low).refusals, [])


# A CuTe kernel (4 warps; CuTe roles are runs of warps) in the shape of quack's tile
# scheduler: warp 1 waits on `empty` (smem2+8), lane 0 alone stores a record (tile, 2 tile,
# tile, valid) with st.shared.v4 and arrives on `full` (smem2); warp 0 waits on `full`,
# reads the record with ld.shared.v4, lane 0 arrives on `empty`, stops when it is not valid
# and otherwise stores to x[tile]; warps 2-3 only exit. {extra} is warp 0's code after the
# read (other shared writes). smem2 is aligned to 1024 bytes.
CUTE_SCHED = """
    mov.u32 %r1, %tid.x;
    shr.u32 %r3, %r1, 5;
    and.b32 %r4, %r1, 31;
    ld.param.u64 %rd1, [k_param_0];
    ld.param.b32 %r2, [k_param_1];
    mov.u32 %r10, smem2;
    setp.eq.s32 %p12, %r1, 0;
    @%p12 mbarrier.init.shared::cta.b64 [%r10], 1;
    @%p12 mbarrier.init.shared::cta.b64 [%r10+8], 1;
    bar.sync 0;
    setp.eq.s32 %p1, %r3, 1;
    @%p1 bra $SCHED;
    setp.ne.s32 %p2, %r3, 0;
    @%p2 bra $DONE;
    mov.u32 %r30, 0;
    mov.u32 %r60, 0;
$CLOOP:
{
    .reg .pred P1;
$CW:
    mbarrier.try_wait.parity.shared::cta.b64 P1, [%r10], %r30;
    @!P1 bra.uni $CW;
}
    ld.shared.v4.u32 {%r31, %r32, %r33, %r34}, [smem2+16];
    @%p12 mbarrier.arrive.shared::cta.b64 _, [%r10+8];
    xor.b32 %r30, %r30, 1;
    setp.eq.s32 %p3, %r34, 0;
    @%p3 bra $DONE;
    mul.wide.s32 %rd2, %r31, 4;
    add.s64 %rd3, %rd1, %rd2;
    @%p12 st.global.b32 [%rd3], %r32;
{extra}    add.s32 %r60, %r60, 1;
    bra.uni $CLOOP;
$SCHED:
    mov.u32 %r40, 0;
    mov.u32 %r41, 0;
$SLOOP:
    xor.b32 %r42, %r41, 1;
{
    .reg .pred P2;
$SW:
    mbarrier.try_wait.parity.shared::cta.b64 P2, [%r10+8], %r42;
    @!P2 bra.uni $SW;
}
    setp.lt.s32 %p4, %r40, %r2;
    selp.u32 %r43, 1, 0, %p4;
    shl.b32 %r44, %r40, 1;
    setp.ne.s32 %p5, %r4, 0;
    @%p5 bra $SKIPST;
    st.shared.v4.u32 [smem2+16], {%r40, %r44, %r40, %r43};
    mbarrier.arrive.shared::cta.b64 _, [%r10];
$SKIPST:
    xor.b32 %r41, %r41, 1;
    add.s32 %r40, %r40, 1;
    @%p4 bra $SLOOP;
$DONE:
    ret;
"""

# warp 0's swizzled staging write (CuTe's Swizzle<2, 4, 3> on the address itself: x ^ ((x
# >> 3) & 48)) at smem2 + BASE + 16 lane
CUTE_SWIZZLED = """    shl.b32 %r50, %r4, 4;
    add.s32 %r51, %r10, %r50;
    add.s32 %r52, %r51, BASE;
    shr.u32 %r53, %r52, 3;
    and.b32 %r54, %r53, 48;
    xor.b32 %r55, %r54, %r52;
    st.shared.v4.b32 [%r55], {%r31, %r31, %r31, %r31};
"""

# warp 0's staging writes swizzled by a counter computed apart from the address: c of an
# inner loop of 4 trips, the address (c << 5) ^ (smem2 + 1024 + 16 lane) and the next one
# ((c << 5) | 16) ^ that (CuTe's `(p ^ ((c % 8) * 16))` as LLVM strength-reduces it)
CUTE_COUNTER_SWIZZLE = """    shl.b32 %r50, %r4, 4;
    add.s32 %r51, %r10, %r50;
    add.s32 %r52, %r51, 1024;
    mov.u32 %r56, 0;
$INNER:
    shl.b32 %r53, %r56, 5;
    xor.b32 %r54, %r53, %r52;
    st.shared.v4.b32 [%r54], {%r31, %r31, %r31, %r31};
    or.b32 %r57, %r53, 16;
    xor.b32 %r55, %r57, %r52;
    st.shared.v4.b32 [%r55], {%r31, %r31, %r31, %r31};
    add.s32 %r56, %r56, 1;
    setp.lt.s32 %p8, %r56, 4;
    @%p8 bra $INNER;
"""

# warp 0's write at smem2 + 1024 + ((2 i + 1) srem 4) * 512, i its loop counter, the
# remainder as LLVM writes it with the sign bias taken from 2 i
CUTE_SREM = """    shl.b32 %r61, %r60, 1;
    or.b32 %r62, %r61, 1;
    shr.s32 %r63, %r61, 31;
    shr.u32 %r64, %r63, 30;
    add.s32 %r65, %r62, %r64;
    and.b32 %r66, %r65, -4;
    sub.s32 %r67, %r62, %r66;
    shl.b32 %r68, %r67, 9;
    add.s32 %r69, %r10, %r68;
    st.shared.b32 [%r69+1024], %r31;
"""


def run_sched(extra: str = "", body: str = "") -> "T.Facts":
    return run_family(
        (body or CUTE_SCHED).replace("{extra}", extra),
        family="cute",
        extra=".extern .shared .align 1024 .b8 smem2[];",
    )


class CuteRoles(unittest.TestCase):
    def check(self, f: "T.Facts") -> None:
        self.assertEqual(f.refusals, [])
        puts, gets = events(f, "handoff_put"), events(f, "handoff_get")
        self.assertEqual(sorted(puts), ["warps0_0", "warps1_1", "warps2_3"])
        self.assertEqual(indices(puts["warps1_1"]), [0, 1, 2, 3])
        self.assertEqual(indices(gets["warps0_0"]), [0, 1, 2, 3])
        self.assertEqual({e["chan"] for e in puts["warps1_1"] + gets["warps0_0"]},
                         {"%extern+16"})  # fmt: skip
        self.assertFalse(puts["warps0_0"] or gets["warps1_1"] or puts["warps2_3"])
        (store,) = events(f, "gstore")["warps0_0"]
        self.assertIn(gets["warps0_0"][0]["var"], str(store["offsets"]))
        self.assertEqual([e for e in kir.validate(kir_of(f)) if "handoff" in e], [])

    def test_one_lane_record_put_between_runs_of_warps(self) -> None:
        self.check(run_sched())

    def test_no_channel_keeps_the_first_refusal(self) -> None:
        base = run_sched(body=CUTE_SCHED.replace("[smem2+16], {", "[smem2+48], {"))
        self.assertIn("reaches a branch condition", refusal(base))
        for what, body in {
            "the lane a parameter": CUTE_SCHED.replace("setp.ne.s32 %p5, %r4, 0;",
                                                       "setp.ne.s32 %p5, %r4, %r2;"),
            "no lane stores": CUTE_SCHED.replace(
                "    st.shared.v4.u32 [smem2+16]",
                "    setp.eq.s32 %p7, %r4, 1;\n    @%p7 st.shared.v4.u32 [smem2+16]"),
            "a word that differs between lanes": CUTE_SCHED.replace(
                "{%r40, %r44, %r40, %r43}", "{%r40, %r44, %r4, %r43}"),
        }.items():  # fmt: skip
            with self.subTest(what):
                self.assertEqual(refusal(run_sched(body=body)), refusal(base))

    def test_swizzled_writes_have_exact_footprints(self) -> None:
        # a swizzle below the symbol's alignment keeps the address exact: a staging
        # buffer at 1024 misses the channel, one at 0 may overwrite it
        self.check(run_sched(CUTE_SWIZZLED.replace("BASE", "1024")))
        f = run_sched(CUTE_SWIZZLED.replace("BASE", "0"))
        self.assertIn("may overwrite the handoff channel %extern+16", refusal(f))

    def test_swizzle_by_a_counter_below_the_alignment(self) -> None:
        # c in [0, 3]: c << 5 and (c << 5) | 16 have no bit at 10 or above (smem2 is
        # aligned to 1024), so the xor keeps the addresses exact; with a lane shift that
        # reaches bit 10 (c << 9: up to 1536) the addresses stay data and may hit the channel
        self.check(run_sched(CUTE_COUNTER_SWIZZLE))
        f = run_sched(CUTE_COUNTER_SWIZZLE.replace("shl.b32 %r53, %r56, 5;",
                                                   "shl.b32 %r53, %r56, 9;"))  # fmt: skip
        self.assertIn("may overwrite the handoff channel %extern+16", refusal(f))
        # the inner loop's test as LLVM also writes it, `c != 4` or `c <u 4`: counted too;
        # `c != 5` with c stepping by 2 never holds (a `while`: c's bounds are the budget's)
        for test, ok in (("setp.ne.s32 %p8, %r56, 4;", True), ("setp.lt.u32 %p8, %r56, 4;", True),
                         ("setp.ne.s32 %p8, %r56, 5;", False)):  # fmt: skip
            with self.subTest(test):
                body = CUTE_COUNTER_SWIZZLE.replace("setp.lt.s32 %p8, %r56, 4;", test)
                if not ok:
                    body = body.replace(
                        "add.s32 %r56, %r56, 1;", "add.s32 %r56, %r56, 2;"
                    )
                f = run_sched(body)
                if ok:
                    self.check(f)
                else:
                    self.assertIn("may overwrite the handoff channel", refusal(f))

    def test_footprints_use_the_induction_variables(self) -> None:
        # i >= 0 (an induction variable), so 2 i has no sign bias and the remainder is in
        # [0, 3]: the write lies in [1024, 2560); without i's bounds it might reach 0
        self.check(run_sched(CUTE_SREM))
        f = run_sched(CUTE_SREM.replace("    shl.b32 %r61, %r60, 1;\n",
                                   "    shl.b32 %r61, %r2, 1;\n"))  # fmt: skip
        self.assertIn("may overwrite the handoff channel %extern+16", refusal(f))


# KIR change 36: in a pair of CTAs, warp 1 of rank 0 relays each round's record to both CTAs:
# lanes 0 and 1 expect 16 bytes on and st.async the record {tile + lane, tile, tile, valid}
# into smem2+16 of CTA `lane`, completing on its `full` (smem2+0), after the acks of the round
# before on rank 0's `ack` (smem2+8, count 2); warp 0 of each CTA waits on its `full`, reads
# the record, acks to rank 0 (lane 0) and stores x[tile + rank] = tile while valid
CUTE_RELAY = """
    mov.u32 %r1, %tid.x;
    shr.u32 %r3, %r1, 5;
    and.b32 %r4, %r1, 31;
    mov.u32 %r5, %cluster_ctarank;
    ld.param.u64 %rd1, [k_param_0];
    ld.param.b32 %r2, [k_param_1];
    mov.u32 %r10, smem2;
    setp.eq.s32 %p12, %r1, 0;
    @%p12 mbarrier.init.shared::cta.b64 [%r10], 1;
    @%p12 mbarrier.init.shared::cta.b64 [%r10+8], 2;
    barrier.cluster.arrive.release.aligned;
    barrier.cluster.wait.acquire.aligned;
    add.s32 %r11, %r10, 8;
    mapa.shared::cluster.u32 %r71, %r11, 0;
    setp.eq.s32 %p1, %r3, 1;
    @%p1 bra $SCHED;
    mov.u32 %r30, 0;
$CLOOP:
{
    .reg .pred P1;
$CW:
    mbarrier.try_wait.parity.shared::cta.b64 P1, [%r10], %r30;
    @!P1 bra.uni $CW;
}
    ld.shared.v4.u32 {%r31, %r32, %r33, %r34}, [smem2+16];
    mov.b32 %r72, 1;
    @%p12 mbarrier.arrive.release.cta.shared::cluster.b64 _, [%r71], %r72;
    xor.b32 %r30, %r30, 1;
    setp.eq.s32 %p3, %r34, 0;
    @%p3 bra $DONE;
    mul.wide.s32 %rd2, %r31, 4;
    add.s64 %rd3, %rd1, %rd2;
    @%p12 st.global.b32 [%rd3], %r32;
    bra.uni $CLOOP;
$SCHED:
    setp.ne.s32 %p6, %r5, 0;
    @%p6 bra $DONE;
    mov.u32 %r40, 0;
    mov.u32 %r41, 0;
$SLOOP:
    xor.b32 %r42, %r41, 1;
{
    .reg .pred P2;
$SW:
    mbarrier.try_wait.parity.shared::cta.b64 P2, [%r11], %r42;
    @!P2 bra.uni $SW;
}
    setp.lt.s32 %p4, %r40, %r2;
    selp.u32 %r43, 1, 0, %p4;
    setp.gt.u32 %p5, %r4, 1;
    @%p5 bra $SKIPST;
    mapa.shared::cluster.u32 %r45, %r10, %r4;
    add.s32 %r46, %r10, 16;
    mapa.shared::cluster.u32 %r47, %r46, %r4;
    mov.b32 %r48, 16;
    mbarrier.arrive.expect_tx.release.cta.shared::cluster.b64 _, [%r45], %r48;
    add.s32 %r49, %r40, %r4;
    ld.shared.u32 %r77, [smem2+512];
    STORE
$SKIPST:
    xor.b32 %r41, %r41, 1;
    add.s32 %r40, %r40, 1;
    @%p4 bra $SLOOP;
$DONE:
    ret;
"""
RELAY_STORE = (
    "st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.b32 [%r47], "
    "{%r49, %r40, %r40, %r43}, [%r45];"
)


def _statements(stmts: Iterable[dict]) -> Iterator[dict]:
    for s in stmts:
        yield s
        for k in ("then", "else", "body"):
            yield from _statements(s.get(k, []))


def run_relay(store: str = RELAY_STORE) -> "T.Facts":
    return run_family(CUTE_RELAY.replace("STORE", store), family="cute", threads=64,
                      cluster=(2, 1, 1), extra=".extern .shared .align 1024 .b8 smem2[];")  # fmt: skip


# CUTE_RELAY with a ring of 2 words at smem2+16, each on its own `full` barrier (smem2 and
# smem2+32): the scheduler's lane k puts round r's tile into element r % 2 of CTA k's ring
# (4 bytes on full[r % 2]), each CTA's warp 0 waits on full[j % 2] (parity j / 2 % 2) and
# reads element j % 2, and stops at -1
RING_RELAY = (
    CUTE_RELAY.replace("    mov.b32 %r48, 16;\n", "    mov.b32 %r48, 4;\n")
    .replace(
        "    @%p12 mbarrier.init.shared::cta.b64 [%r10], 1;\n",
        "    @%p12 mbarrier.init.shared::cta.b64 [%r10], 1;\n"
        "    @%p12 mbarrier.init.shared::cta.b64 [%r10+32], 1;\n",
    )
    .replace(
        "$CLOOP:\n{\n    .reg .pred P1;\n$CW:\n"
        "    mbarrier.try_wait.parity.shared::cta.b64 P1, [%r10], %r30;\n",
        "$CLOOP:\n    and.b32 %r80, %r30, 1;\n    shr.u32 %r81, %r30, 1;\n"
        "    and.b32 %r82, %r81, 1;\n    shl.b32 %r83, %r80, 5;\n    add.s32 %r84, %r10, %r83;\n"
        "{\n    .reg .pred P1;\n$CW:\n"
        "    mbarrier.try_wait.parity.shared::cta.b64 P1, [%r84], %r82;\n",
    )
    .replace(
        "    ld.shared.v4.u32 {%r31, %r32, %r33, %r34}, [smem2+16];\n",
        "    shl.b32 %r35, %r80, 2;\n    add.s32 %r36, %r10, %r35;\n"
        "    ld.shared.u32 %r31, [%r36+16];\n    mov.u32 %r32, %r31;\n"
        "    shr.u32 %r37, %r31, 31;\n    xor.b32 %r34, %r37, 1;\n",
    )
    .replace("    xor.b32 %r30, %r30, 1;\n", "    add.s32 %r30, %r30, 1;\n")
    .replace(
        "    mapa.shared::cluster.u32 %r45, %r10, %r4;\n",
        "    and.b32 %r60, %r40, 1;\n    shl.b32 %r65, %r60, 5;\n    add.s32 %r66, %r10, %r65;\n"
        "    mapa.shared::cluster.u32 %r45, %r66, %r4;\n",
    )
    .replace(
        "    STORE\n",
        "    shl.b32 %r61, %r60, 2;\n    add.s32 %r62, %r46, %r61;\n"
        "    mapa.shared::cluster.u32 %r63, %r62, %r4;\n    selp.b32 %r64, %r49, -1, %p4;\n"
        "    st.async.shared::cluster.mbarrier::complete_tx::bytes.b32 [%r63], %r64, [%r45];\n",
    )
)
assert RING_RELAY.count("[%r84], %r82") == 1 and "STORE" not in RING_RELAY


# RING_RELAY with the scheduler's puts made by its elected lane, once per destination CTA
# (unrolled: CTA 0, then CTA 1, tiles 2r and 2r + 1), as FlashAttention's ClusterSeqScheduler
# relays a claimed item under `elect_one`
_SCHED_ELECT = """    elect.sync %r79|%p25, -1;
    @!%p25 bra $SKIPST;
    add.s32 %r46, %r10, 16;
    and.b32 %r60, %r40, 1;
    shl.b32 %r61, %r60, 2;
    add.s32 %r62, %r46, %r61;
    mov.b32 %r48, 4;
    shl.b32 %r49, %r40, 1;
    selp.b32 %r64, %r49, -1, %p4;
    mapa.shared::cluster.u32 %r45, %r10, 0;
    mbarrier.arrive.expect_tx.release.cta.shared::cluster.b64 _, [%r45], %r48;
    mapa.shared::cluster.u32 %r63, %r62, 0;
    st.async.shared::cluster.mbarrier::complete_tx::bytes.b32 [%r63], %r64, [%r45];
    add.s32 %r50, %r49, 1;
    selp.b32 %r65, %r50, -1, %p4;
    mapa.shared::cluster.u32 %r66, %r10, 1;
    mbarrier.arrive.expect_tx.release.cta.shared::cluster.b64 _, [%r66], %r48;
    mapa.shared::cluster.u32 %r67, %r62, 1;
    st.async.shared::cluster.mbarrier::complete_tx::bytes.b32 [%r67], %r65, [%r66];
"""
_ring_put = "    st.async.shared::cluster.mbarrier::complete_tx::bytes.b32 [%r63], %r64, [%r45];\n"
_a = RING_RELAY.index("    setp.gt.u32 %p5, %r4, 1;\n")
_b = RING_RELAY.index(_ring_put) + len(_ring_put)
ELECT_RELAY = RING_RELAY[:_a] + _SCHED_ELECT + RING_RELAY[_b:]


class AsyncPuts(unittest.TestCase):
    def test_puts_into_a_ring(self) -> None:
        # each lane's put of a word at a dynamic offset with bounds is element (offset - 16) / 4
        # of the 2-word ring channel in its own CTA, as the reader's get
        f = run_family(RING_RELAY, family="cute", threads=64, cluster=(2, 1, 1),
                       extra=".extern .shared .align 1024 .b8 smem2[];")  # fmt: skip
        self.assertEqual(f.refusals, [])
        puts, gets = (
            events(f, "handoff_put")["warps1_1"],
            events(f, "handoff_get")["warps0_0"],
        )
        self.assertEqual({e["chan"] for e in puts + gets}, {"%extern+16"})
        self.assertTrue(all({"cta", "bar", "idx", "index"} <= e.keys() for e in puts))
        self.assertNotEqual(puts[0]["index"]["e"], "const")  # the round's element
        self.assertNotEqual(gets[0]["index"]["e"], "const")
        k = kir_of(f)
        k["cluster"], k["grid"][0] = [2, 1, 1], {"e": "const", "w": 32, "v": 2}
        k["case"]["inputs"][0]["params"] = dict.fromkeys(f.params, 1)
        self.assertEqual(kir.validate(k), [])
        # the put also under a thread-uniform condition (the CTA's rank): a put of the
        # CTAs where it holds, its events under it
        gated = RING_RELAY.replace(
            "    st.async.shared::cluster.mbarrier::complete_tx::bytes.b32 [%r63]",
            "    setp.eq.s32 %p29, %r5, 0;\n"
            "    @%p29 st.async.shared::cluster.mbarrier::complete_tx::bytes.b32 [%r63]",
        )
        g = run_family(gated, family="cute", threads=64, cluster=(2, 1, 1),
                       extra=".extern .shared .align 1024 .b8 smem2[];")  # fmt: skip
        self.assertEqual(g.refusals, [])
        self.assertEqual({e["chan"] for e in events(g, "handoff_put")["warps1_1"]},
                         {"%extern+16"})  # fmt: skip

    # review (G1-B child C): the put's index, the uniform gate, the ring assume
    def _ring_run(self, body: str) -> "T.Facts":
        return run_family(body, family="cute", threads=64, cluster=(2, 1, 1),
                          extra=".extern .shared .align 1024 .b8 smem2[];")  # fmt: skip

    def _lets(self, f: "T.Facts") -> dict:
        return {
            s["var"]: s["expr"]
            for r in f.roles
            for s in statements(r["body"])
            if s["op"] == "let"
        }

    def test_put_index_is_the_round_mod_2(self) -> None:
        f = self._ring_run(RING_RELAY)
        lets = self._lets(f)
        idx = events(f, "handoff_put")["warps1_1"][0]["index"]
        while idx["e"] == "var" and idx["name"] in lets:
            idx = lets[idx["name"]]
        self.assertEqual(
            (idx["e"], idx.get("o"), idx["b"]),
            ("bin", "and", {"e": "const", "w": 32, "v": 1}),
        )

    def test_uniform_condition_gates_the_puts(self) -> None:
        body = RING_RELAY.replace(
            "    setp.ne.s32 %p6, %r5, 0;\n    @%p6 bra $DONE;\n", ""
        )
        body = body.replace(
            "    st.async.shared::cluster.mbarrier::complete_tx::bytes.b32 [%r63]",
            "    setp.eq.s32 %p29, %r5, 0;\n"
            "    @%p29 st.async.shared::cluster.mbarrier::complete_tx::bytes.b32 [%r63]",
        )
        f = self._ring_run(body)
        self.assertEqual(f.refusals, [])
        lets = self._lets(f)

        def under(stmts, conds):
            for s in stmts:
                if s["op"] == "event" and s["ev"] == "handoff_put":
                    return conds
                for k in ("then", "else", "body"):
                    got = under(
                        s.get(k, []),
                        conds
                        + ([s["cond"]] if s["op"] == "if" and k == "then" else []),
                    )
                    if got is not None:
                        return got
            return None

        def expand(e: object, d: int = 0) -> object:
            if isinstance(e, dict):
                if e.get("e") == "var" and e.get("name") in lets and d < 8:
                    return expand(lets[e["name"]], d + 1)
                return {k: expand(v, d) for k, v in e.items()}
            return e

        conds = under(
            [s for r in f.roles if r["name"] == "warps1_1" for s in r["body"]], []
        )
        self.assertTrue(any('"pid"' in json.dumps(expand(c)) for c in conds), conds)

    def test_put_assumes_its_element_where_bounds_are_not_exact(self) -> None:
        body = RING_RELAY.replace(
            "    mov.u32 %r41, 0;\n", "    mov.u32 %r41, 0;\n    mov.u32 %r50, %r2;\n"
        )
        body = body.replace(
            "    and.b32 %r60, %r40, 1;\n",
            "    shr.u32 %r65, %r50, 31;\n    add.s32 %r66, %r50, %r65;\n"
            "    shr.s32 %r67, %r66, 1;\n    shl.b32 %r68, %r67, 1;\n"
            "    sub.s32 %r60, %r50, %r68;\n",
        )
        body = body.replace(
            "    add.s32 %r40, %r40, 1;\n",
            "    add.s32 %r40, %r40, 1;\n    add.s32 %r50, %r50, 1;\n",
        )
        f = self._ring_run(body)
        self.assertEqual(f.refusals, [])
        msgs = [
            s["msg"]
            for r in f.roles
            for s in statements(r["body"])
            if s["op"] == "assume"
        ]
        self.assertIn(
            "a put of the handoff ring %extern+16 is one of its 2 elements", msgs
        )

    def test_relay_to_each_cta_of_the_cluster(self) -> None:
        f = run_relay()
        self.assertEqual(f.refusals, [])
        puts, gets = events(f, "handoff_put"), events(f, "handoff_get")
        sched = puts["warps1_1"]
        self.assertEqual(indices(sched), [0, 1, 2, 3])
        self.assertTrue(all({"cta", "bar", "idx"} <= e.keys() for e in sched))
        self.assertEqual({e["chan"] for e in sched}, {"%extern+16"})
        # each lane's own CTA and values: the thread loop's variable in both
        self.assertIn("var", json.dumps(sched[0]["cta"]))
        self.assertIn("var", json.dumps(sched[0]["value"]))
        self.assertEqual(indices(gets["warps0_0"]), [0, 1, 2, 3])
        k = kir_of(f)
        k["cluster"], k["grid"][0] = [2, 1, 1], {"e": "const", "w": 32, "v": 2}
        k["case"]["inputs"][0]["params"] = dict.fromkeys(f.params, 1)
        self.assertEqual(kir.validate(k), [])

    def test_another_roles_store_of_the_channel_is_no_put(self) -> None:
        # the consumer's lane 0 stores the record it read into CTA 0's channel bytes with an
        # st.async: a candidate put once the channel exists (a value of the model, one
        # constant destination), but the channel's putter is the scheduler's role: a write
        # of the channel, refused
        back = (
            "    ld.shared.v4.u32 {%r31, %r32, %r33, %r34}, [smem2+16];\n"
            "    add.s32 %r90, %r10, 16;\n    mapa.shared::cluster.u32 %r91, %r90, 0;\n"
            "    mapa.shared::cluster.u32 %r92, %r10, 0;\n"
            "    @%p12 st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.b32 [%r91], "
            "{%r31, %r32, %r33, %r34}, [%r92];\n"
        )
        body = CUTE_RELAY.replace(
            "    ld.shared.v4.u32 {%r31, %r32, %r33, %r34}, [smem2+16];\n", back
        ).replace("STORE", RELAY_STORE)
        self.assertNotEqual(body, CUTE_RELAY.replace("STORE", RELAY_STORE))
        f = run_family(body, family="cute", threads=64, cluster=(2, 1, 1),
                       extra=".extern .shared .align 1024 .b8 smem2[];")  # fmt: skip
        self.assertIn("may overwrite the handoff channel %extern+16", refusal(f))

    def test_each_thread_lands_then_puts(self) -> None:
        # one thread loop per remote instruction: each issuing lane's expect_tx and arrive
        # on its own CTA's `full`, then its landing and its four puts, in that order
        f = run_relay()
        (sched,) = [r for r in f.roles if r["name"] == "warps1_1"]
        loops = [s for s in _statements(sched["body"]) if s["op"] == "for"
                 and any(x.get("ev") in ("complete_tx", "expect_tx", "arrive")
                         and "cta" in x for x in _statements(s["body"]))]  # fmt: skip
        evs = [
            [x["ev"] for x in _statements(lp["body"]) if x["op"] == "event"]
            for lp in loops
        ]
        self.assertEqual(
            evs, [["expect_tx"], ["arrive"], ["complete_tx"] + ["handoff_put"] * 4]
        )
        land = next(
            x for x in _statements(loops[2]["body"]) if x.get("ev") == "complete_tx"
        )
        put = next(
            x for x in _statements(loops[2]["body"]) if x.get("ev") == "handoff_put"
        )
        self.assertEqual(
            (put["bar"], put["idx"], put["cta"]),
            (land["bar"], land["idx"], land["cta"]),
        )

    def test_data_words_are_no_put(self) -> None:
        # a word the model does not know (a shared load): no candidate, the record stays data
        f = run_relay(RELAY_STORE.replace("{%r49, %r40, %r40, %r43}", "{%r49, %r40, %r77, %r43}")
                      .replace("STORE_PRE", ""))  # fmt: skip
        self.assertIn("reaches", refusal(f))
        self.assertNotIn("translated again with the handoff", refusal(f))

    def test_destinations_named_twice_are_no_put(self) -> None:
        # lanes 0 .. 3 into CTA lane & 1: two lanes' records would land in one CTA's channel
        # at once (no candidate: the first refusal stays)
        body = CUTE_RELAY.replace(
            "setp.gt.u32 %p5, %r4, 1;", "setp.gt.u32 %p5, %r4, 3;"
        )
        body = body.replace(
            "    mapa.shared::cluster.u32 %r45, %r10, %r4;",
            "    and.b32 %r78, %r4, 1;\n    mapa.shared::cluster.u32 %r45, %r10, %r78;",
        )
        body = body.replace(
            "mapa.shared::cluster.u32 %r47, %r46, %r4;",
            "mapa.shared::cluster.u32 %r47, %r46, %r78;",
        )
        f = run_family(body.replace("STORE", RELAY_STORE), family="cute", threads=64,
                       cluster=(2, 1, 1), extra=".extern .shared .align 1024 .b8 smem2[];")  # fmt: skip
        self.assertNotIn("translated again with the handoff", refusal(f))
        self.assertIn("reaches", refusal(f))

    def test_other_writes_of_the_channel_are_refused(self) -> None:
        # with the relay a channel, a red.async of its bytes, or another st.async of them that
        # is no candidate (an elected lane's of a value that differs between lanes, into CTA
        # 0), may overwrite it: refused
        red = ("    red.async.relaxed.cluster.shared::cluster.mbarrier::complete_tx::bytes"
               ".add.u32 [%r47], %r40, [%r45];")  # fmt: skip
        f = run_relay(RELAY_STORE + "\n" + red)
        self.assertIn("may overwrite the handoff channel %extern+16", refusal(f))
        elected = """$SKIPST:
    elect.sync %r79|%p25, -1;
    add.s32 %r81, %r10, 16;
    mapa.shared::cluster.u32 %r82, %r81, 0;
    mapa.shared::cluster.u32 %r83, %r10, 0;
    @%p25 st.async.shared::cluster.mbarrier::complete_tx::bytes.b32 [%r82], %r4, [%r83];
"""
        body = CUTE_RELAY.replace("$SKIPST:\n", elected).replace("STORE", RELAY_STORE)
        f = run_family(body, family="cute", threads=64, cluster=(2, 1, 1),
                       extra=".extern .shared .align 1024 .b8 smem2[];")  # fmt: skip
        self.assertIn("may overwrite the handoff channel %extern+16", refusal(f))
        # of a value the same in every lane it is a candidate of its own, overlapping the
        # record's: no channel, the record stays data (refused at its root)
        f = run_family(body.replace("[%r82], %r4, [%r83]", "[%r82], %r40, [%r83]"),
                       family="cute", threads=64, cluster=(2, 1, 1),
                       extra=".extern .shared .align 1024 .b8 smem2[];")  # fmt: skip
        self.assertIn("reaches a branch condition", refusal(f))

    def test_puts_of_an_elected_lane(self) -> None:
        # the scheduler's one warp: its elected lane puts round r's tiles 2r, 2r + 1 into
        # element r % 2 of CTA 0's and CTA 1's rings, one put per store (the destination a
        # constant), each with its landing's slot
        extra = ".extern .shared .align 1024 .b8 smem2[];"
        f = run_family(
            ELECT_RELAY, family="cute", threads=64, cluster=(2, 1, 1), extra=extra
        )
        self.assertEqual(f.refusals, [])
        puts = events(f, "handoff_put")["warps1_1"]
        self.assertEqual(sorted(e["cta"]["v"] for e in puts), [0, 1])
        self.assertTrue(all({"cta", "bar", "idx", "index"} <= e.keys() for e in puts))
        self.assertEqual({e["chan"] for e in events(f, "handoff_get")["warps0_0"]},
                         {"%extern+16"})  # fmt: skip
        k = kir_of(f)
        k["cluster"], k["grid"][0] = [2, 1, 1], {"e": "const", "w": 32, "v": 2}
        k["case"]["inputs"][0]["params"] = dict.fromkeys(f.params, 1)
        self.assertEqual(kir.validate(k), [])
        # a value that names the elect symbol only through the elected lane's own mask (a
        # masked load's index, here a select on the elect predicate): the lane's value
        sel = ELECT_RELAY.replace(
            "[%r67], %r65, [%r66];", "[%r67], %r68, [%r66];"
        ).replace(
            "    add.s32 %r50, %r49, 1;\n",
            "    add.s32 %r50, %r49, 1;\n    selp.b32 %r68, %r50, 7, %p25;\n",
        )
        g = run_family(sel, family="cute", threads=64, cluster=(2, 1, 1), extra=extra)
        self.assertEqual(g.refusals, [])
        puts = events(g, "handoff_put")["warps1_1"]
        self.assertEqual(sorted(e["cta"]["v"] for e in puts), [0, 1])
        self.assertNotIn("%elect", json.dumps(puts))
        # a guard beside the elect symbol that is the same in every lane of the warp: the
        # puts stay; one that depends on the lane (lane 0's may hold where the elected
        # lane's does not) makes no put, so the ring is no channel
        put = "    st.async.shared::cluster.mbarrier::complete_tx::bytes.b32 [%r6"
        assert ELECT_RELAY.count(put) == 2
        for cond, chan in (("setp.eq.u32 %p30, %r3, 1;", True),
                           ("setp.lt.u32 %p30, %r4, 16;", False)):  # fmt: skip
            src = ELECT_RELAY.replace(put, "    @%p30 " + put.lstrip()).replace(
                "    mov.b32 %r48, 4;\n", f"    mov.b32 %r48, 4;\n    {cond}\n"
            )
            with self.subTest(cond=cond):
                g = run_family(
                    src, family="cute", threads=64, cluster=(2, 1, 1), extra=extra
                )
                if chan:
                    self.assertEqual(g.refusals, [])
                    puts = events(g, "handoff_put")["warps1_1"]
                    self.assertEqual(sorted(e["cta"]["v"] for e in puts), [0, 1])
                else:
                    self.assertTrue(g.refusals)
                    self.assertNotIn("with the handoff channel", refusal(g))
        # a destination or a value that depends on which lane is elected: no put (the store a
        # write of the channel's bytes: refused)
        for old, new in (("mapa.shared::cluster.u32 %r67, %r62, 1;",
                          "mapa.shared::cluster.u32 %r67, %r62, %r4;"),
                         ("[%r67], %r65, [%r66];", "[%r67], %r4, [%r66];")):  # fmt: skip
            with self.subTest(new=new):
                g = run_family(ELECT_RELAY.replace(old, new), family="cute", threads=64,
                               cluster=(2, 1, 1), extra=extra)  # fmt: skip
                self.assertTrue(g.refusals)
                self.assertNotIn("handoff_put", json.dumps(g.roles))

    def test_other_st_async_may_not_overwrite_a_channel(self) -> None:
        # a red.async of the record's bytes is no put: no channel, the record stays data
        f = run_relay(RELAY_STORE.replace("st.async", "red.async").replace(".v4.b32", ".add.u32")
                      .replace("{%r49, %r40, %r40, %r43}", "%r49"))  # fmt: skip
        self.assertIn("reaches", refusal(f))


class GetAnchors(unittest.TestCase):
    """A CuTe work field read from a handoff record (anchors.py get anchors): the consumer's
    record read at k.py:5, word `word` of it, is the field where the read binds it."""

    def run_get(self, word: int, per: bool = True, skipped: bool = False) -> "T.Facts":
        """`skipped`: the read on the anchored line is instead a predicated read that no
        thread runs, beside the record's read on another line."""
        extra = ".extern .shared .align 1024 .b8 smem2[];"
        anchored = ("    .loc 1 5 0\n    setp.eq.s32 %p31, %r1, 1000;\n"
                    "    @%p31 ld.shared.u32 %r95, [smem2+16];\n    .loc 1 1 0\n"
                    if skipped else "    .loc 1 5 0\n")  # fmt: skip
        body = CUTE_RELAY.replace("STORE", RELAY_STORE).replace(
            "    ld.shared.v4.u32 {%r31", anchored + "    ld.shared.v4.u32 {%r31"
        )
        body = body.replace("[smem2+16];\n", "[smem2+16];\n    .loc 1 1 0\n", 1)
        with tempfile.TemporaryDirectory() as src:
            Path(src, "k.py").write_text(
                "x = 1\n" * 4 + "rec = load_record(smem2 + 16)\n"
            )
            fn = parse.parse(
                kernel_text(body, threads=64, extra=extra, src=src)
            ).function("k")
            work = {"tile": [{"get": "load_record(smem2", "word": word}]}
            sites, _ = anchors.resolve(work, "cute", fn, [src], "line_only")
            return run_family(body, family="cute", threads=64, cluster=(2, 1, 1), extra=extra,
                              src=src, work={"fields": ["tile"], "mode": "each",
                                             "per": {"tile": ["x"]} if per else {}, "sites": sites})  # fmt: skip

    def test_field_from_a_record_word(self) -> None:
        f = self.run_get(1)
        self.assertEqual(f.refusals, [])
        (cons,) = [r for r in f.roles if r["name"] == "warps0_0"]
        stmts = list(_statements(cons["body"]))
        gets = [s for s in stmts if s.get("ev") == "handoff_get"]
        # the field starts at -1; the anchor sets it to the get's variable of word 1 (index 1),
        # the work event right after
        init, let = [s for s in stmts if s["op"] == "let" and s["var"] == "work_tile"]
        self.assertEqual(init["expr"]["v"], -1)
        (g1,) = [g for g in gets if g["index"].get("v") == 1]
        self.assertIn(f'"name": "{g1["var"]}"', json.dumps(let["expr"]))
        self.assertEqual(len([s for s in stmts if s.get("ev") == "work"]), 1)

    def test_a_word_the_record_has_not(self) -> None:
        self.assertIn("the read has no word 4", refusal(self.run_get(4)))

    def test_a_read_no_thread_runs(self) -> None:
        # the anchored read under a predicate that holds in no thread: no field set from a
        # record word, no work event (the field's initial -1, read by nothing, may be dropped)
        f = self.run_get(0, skipped=True)
        self.assertEqual(f.refusals, [])
        (cons,) = [r for r in f.roles if r["name"] == "warps0_0"]
        stmts = list(_statements(cons["body"]))
        lets = [s for s in stmts if s["op"] == "let" and s["var"] == "work_tile"]
        gets = {s["var"] for s in stmts if s.get("ev") == "handoff_get"}
        self.assertTrue(gets)
        self.assertEqual([x for x in lets if x["expr"].get("v") != -1], [])
        self.assertFalse(
            any(f'"name": "{g}"' in json.dumps(x["expr"]) for x in lets for g in gets)
        )
        self.assertEqual([s for s in stmts if s.get("ev") == "work"], [])


if __name__ == "__main__":
    unittest.main()
