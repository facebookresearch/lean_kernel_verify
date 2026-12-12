# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Tests of the P0-6 barrier pass (frontend/ptx/nbar.py) on hand-written PTX.

    python3 -I tests/ptx/test_nbar.py      (or the buck target :test_nbar)

Each kernel's sites (counted `named_bar` events or `nb_open` events with their kind and
certainty), roles and the KIR it makes: a uniform barrier; a barrier only warp 0 reaches
(the role splits, warp 0 alone counts it: Lean finds the count unmet); one only half of
each warp's lanes reach (certain lane divergence); a spin loop on a strong load around a
barrier (certain, kind loop); a counted loop on a parameter (an exact KIR loop); a
producer `bar.arrive` / consumer `bar.sync` pair (split roles); a warp-specialized
kernel (the dispatch's fork barriers emit nothing, padding roles); a barrier id read from
memory (not certain, kind operand); a count no warps meet (certain); the value an inline
spin accepted controlling a loop around a barrier (a published value: an nb_rep region)
against a single strong read doing the same (certain divergence); the roles split from
one role inside a loop on uniform data sharing its region key, also where the loop's
bound is a ballot of per-lane data alike in every warp; a loop bound read from a tensor
with recorded contents (an exact KIR loop over a metadata `load`, without contents a
repeated region, of a tensor the kernel writes undecided); a switch `brx.idx` lowered to
its compare chain (exact `if`s, a role split per warp, an index not provably in range
refused); a class loop that leaves its dead registers unclassified; a cycle entered at
two blocks (made reducible by node splitting), also before a loop whose rotated test
leaves it to a path back to its header (the path copied into the loop); class rounds
that restore one snapshot each time (an exact inner loop's bindings of one round never
read in the next), a lane table of a class symbol left unbound; a call (refused,
P0-6 undecided); a
warp-specialized kernel whose default may run no round (the workers' barriers under its
decision, refused on a decision that is data); a nest of loops translated by classes
(the final rounds the enclosing fixed-point rounds drop are skipped: the same KIR, fewer
passes); and the KIRs frontend/kir.py accepts. The witness pass (nbwit.py, KIR change 23):
a certain nb_open that only a repeated region on a spin's accepted value keeps undecided
gets a witness KIR in which the region is an exact `if` on a take of the stored value
(certain there), also on a take of a claimed ticket's slot; none without such an nb_open,
and none where the spin's test is not one of the loaded value (why noted); a write of a
sync word by every thread is a `gdirty` at the role's start; a branch on `a & d` decides
its arm where `a` is false and stops the role elsewhere; a branch whose arms leave a
register one exact value and one of data binds an unknown variable; a write of several
sync words leaves each without value, one of part of a word refuses the witness KIR;
threads that store different values or to different words store no one value (a word of the
launch alone left without value, another not seen); a take forwarded to a worker through a
warp-specialize capture is the worker's own take, after the fork barriers the witness KIR
keeps (none for a store in an arm of a branch on data; under the KIR assume where a write
without static bounds may touch it); a data branch that may leave an exact loop stops the
role under a uniform condition and makes the loop a class loop without one; `a & d` with
`a` a constant takes its arm or stops the role. The warp-specialize captures (CaptureTest):
a capture of n + 7 or of a metadata load bounds an exact KIR loop, of uniform data a
repeated region; none is forwarded where the default stores it between its fork barriers,
in an arm of a branch on data or of a repeated region, or split by warps, nor where an
mbarrier object, a TMA load or a refused instruction may write it (a bulk copy's mbarrier
object included; reads the op table lacks or refuses do not), nor for a read at a per-lane
address (a divergent loop); a vector read of a capture and unknown bytes; a write without
static bounds keeps the capture under KIR assumes (in a thread loop for per-lane offsets),
not in a loop translated by classes; a conflict, a refusal or assumes no capture needs
translate the variant again without captures. A register an exact loop carries whose
value holds a class symbol (CarriedSymbolTest): a fresh symbol of its own, the loop exact,
from its entry or from a back edge; a barrier branch, mask or inner loop exit on it, or a
use after the loop: the loop by classes; a back edge that leaves it per thread: data.
"""

import json
import sys
import unittest
from collections.abc import Iterable, Iterator
from pathlib import Path
from types import ModuleType
from typing import Any
from unittest import mock

if __package__ in (None, ""):
    sys.dont_write_bytecode = True
    _root = ModuleType("lkv_root")
    _root.__path__ = [str(Path(__file__).resolve().parents[2])]
    sys.modules["lkv_root"] = _root
    __package__ = "lkv_root.tests.ptx"  # noqa: A001

from ...frontend import kir  # noqa: E402
from ...frontend.ptx import nbar, translate as T  # noqa: E402
from .fixtures.kernels import evaluate, kernel, kir_errors, run, SRC  # noqa: E402

WS = """
JT:
    .branchtargets
        $P0,
        $PAD1,
        $PAD2,
        $RET;
    mov.u32 %r1, %tid.x;
    shr.u32 %r2, %r1, 5;
    shfl.sync.idx.b32 %r3, %r2, 0, 31, -1;
    setp.lt.u32 %p1, %r3, 4;
    @!%p1 bra $LOOP;
    ld.param.u64 %rd1, [k_param_0];
    st.shared.b32 [smem+24], 33554689;
    barrier.sync 1;
    barrier.sync 1;
    st.global.b32 [%rd1], %r1;
    bar.sync 2, 128;
    barrier.sync 1;
    st.shared.b32 [smem+24], 50529027;
    barrier.sync 1;
$RET:
    ret;
$PAD2:
    barrier.sync 1;
    barrier.sync 1;
$LOOP:
    barrier.sync 1;
    mov.b32 %r6, smem;
    add.s32 %r7, %r6, %r3;
    ld.shared.b8 %r5, [%r7+20];
    setp.gt.u32 %p2, %r5, 3;
    @%p2 bra $BYPASS;
    brx.idx %r5, JT;
$P0:
    barrier.sync 1;
    bar.sync 3, 32;
    barrier.sync 1;
    bra.uni $LOOP;
$PAD1:
    barrier.sync 1;
    barrier.sync 1;
    bra.uni $LOOP;
$BYPASS:
    barrier.sync 1;
    barrier.sync 1;
    bra.uni $LOOP;
"""


# WS whose default may run no round (cfg.py, item rounds): with n < 1 it stores the exit
# state for every worker before one fork barrier and returns; barrier 4 (160 threads) is
# the default's and partition0's on the round side only.
WS_ZERO = (
    WS.replace(
        "    st.shared.b32 [smem+24], 33554689;\n",
        "    ld.param.b32 %r4, [k_param_1];\n    setp.lt.s32 %p3, %r4, 1;\n"
        "    @%p3 bra $NONE;\n    st.shared.b32 [smem+24], 33554689;\n",
    )
    .replace("    bar.sync 2, 128;\n", "    bar.sync 2, 128;\n    bar.sync 4, 160;\n")
    .replace(
        "    st.shared.b32 [smem+24], 50529027;\n    barrier.sync 1;\n$RET:\n",
        "    st.shared.b32 [smem+24], 50529027;\n    barrier.sync 1;\n    bra.uni $RET;\n"
        "$NONE:\n    st.shared.b32 [smem+24], 50529027;\n    barrier.sync 1;\n$RET:\n",
    )
    .replace("    bar.sync 3, 32;\n", "    bar.sync 3, 32;\n    bar.sync 4, 160;\n")
)


def facts(
    body: str,
    threads: int = 128,
    family: str = "ttgir",
    meta: Iterable[str] = (),
    cluster: int = 1,
    x: dict | None = None,
) -> "nbar.Facts":
    """nbar.translate of kernel(body); `x`: the policy's entry of tensor x."""
    params = [{"ptx": "k_param_0", "kind": "ptr", "name": "x", "size": 8, "fields": {}},
              {"ptx": "k_param_1", "kind": "scalar", "name": "n", "size": 4, "fields": {}}]  # fmt: skip
    pol = T.policy(
        family, src_root=SRC, params=params, tensors={"x": x or {"elem_bytes": 4}}
    )
    pol["nb_meta"] = frozenset(meta)
    rec = {"block": [threads, 1, 1], "cluster": [cluster, 1, 1]}
    return nbar.translate(kernel(body, threads=threads), "k", [rec], pol)


def witness_doc(f: "nbar.Facts") -> dict:
    """The witness KIR of f (its sync tensors declared as build_nb declares them)."""
    w = f.witness
    assert w is not None
    tensors = [{"name": n, "kind": "global", "elem_bytes": bits // 8,
                "shape": [{"e": "var", "w": 64, "name": f"{n}.shape.0"}],
                "strides": [{"e": "var", "w": 64, "name": f"{n}.stride.0"}],
                "role": "workspace", "segments": None, "metadata": False,
                "sync": {"width": bits}} for n, bits in w.sync.items()]  # fmt: skip
    tparams = {f"{n}.{x}.0": 64 for n in w.sync for x in ("shape", "stride")}
    params = {"n": 1, "x": 0, **{p: 8 if "shape" in p else 1 for p in tparams}}
    return nbar.document(w, "k", "k.py", "test", [{"name": "i", "params": params,
                                                    "grid": [1, 1, 1]}],
                         tensors=tensors, tensor_params=tparams, witness=True)  # fmt: skip


def events(f: "nbar.Facts", ev: str) -> list[dict]:
    return [e for r in f.roles for e in _stmts(r["body"]) if e.get("ev") == ev]


# Thread 0 stores 1 to x[0] (or, with CLAIM, claims a ticket of x[0] and stores ticket + 1 to
# x[1]); every thread spins on that word until it is not 0, and the odd lanes alone sync a
# barrier where the value is 1 (2 with CLAIM): a lane-divergent barrier in a branch on the
# spin's accepted value (a repeated region in the barrier pass).
FLAG = """
    ld.param.u64 %rd1, [k_param_0];
    mov.u32 %r9, %tid.x;
    setp.ne.u32 %p9, %r9, 0;
    @%p9 bra $SPIN;
    mov.u32 %r8, 1;
    st.relaxed.gpu.global.b32 [%rd1], %r8;
$SPIN:
    ld.acquire.gpu.global.u32 %r1, [%rd1];
    setp.ge.s32 %p1, %r1, 1;
    @!%p1 bra $SPIN;
    setp.ne.s32 %p2, %r1, 1;
    @%p2 bra $END;
    and.b32 %r3, %r9, 1;
    setp.eq.u32 %p3, %r3, 0;
    @%p3 bra $END;
    bar.sync 1, 128;
$END:
    ret;"""
CLAIM = (
    FLAG.replace(
        "    mov.u32 %r8, 1;\n    st.relaxed.gpu.global.b32 [%rd1], %r8;\n$SPIN:\n",
        "    atom.global.add.u32 %r7, [%rd1], 1;\n    add.s32 %r8, %r7, 1;\n"
        "    st.relaxed.gpu.global.b32 [%rd1+4], %r8;\n$SPIN:\n",
    )
    .replace("[%rd1];\n    setp.ge", "[%rd1+4];\n    setp.ge")
    .replace("setp.ne.s32 %p2, %r1, 1;", "setp.ne.s32 %p2, %r1, 2;")
)


# Before the barrier, a loop over n (an exact KIR loop) whose body leaves the loop on data
# (x[4], which the kernel writes), under a uniform condition (n > 5) or not (EXIT_UNGUARDED).
EXIT = FLAG.replace(
    "    setp.ne.s32 %p2, %r1, 1;\n",
    """    ld.param.u32 %r20, [k_param_1];
    mov.u32 %r30, 0;
$LOOP:
    setp.gt.s32 %p30, %r20, 5;
    @!%p30 bra $NEXT;
    ld.global.u32 %r31, [%rd1+16];
    setp.eq.u32 %p31, %r31, 0;
    @%p31 bra $OUT;
$NEXT:
    add.s32 %r30, %r30, 1;
    setp.lt.s32 %p29, %r30, %r20;
    @%p29 bra $LOOP;
$OUT:
    setp.ne.s32 %p2, %r1, 1;
""",
)
EXIT_UNGUARDED = EXIT.replace(
    "    setp.gt.s32 %p30, %r20, 5;\n    @!%p30 bra $NEXT;\n", ""
)
# Before the barrier, a store of 3 to x[2] skipped where `a & d` holds (`a` the comparison
# OP of the thread index with 0, a constant: false for lt, true for ge; `d` data).
PARTIAL = FLAG.replace(
    "    setp.ne.s32 %p2, %r1, 1;\n",
    """    setp.OP.u32 %p20, %r9, 0;
    ld.global.u32 %r21, [%rd1+16];
    setp.gt.s32 %p21, %r21, 0;
    and.pred %p22, %p20, %p21;
    @%p22 bra $SKIP;
    mov.u32 %r23, 3;
    st.relaxed.gpu.global.b32 [%rd1+8], %r23;
$SKIP:
    setp.ne.s32 %p2, %r1, 1;
""",
)
# A warp-specialized kernel (direct dispatch, 8 warps: default warps 0-3, partitions warp 7
# and warp 6, padding warps 4-5): the default's thread 0 stores 1 to x[0], the default spins
# on it and stores the accepted value to the capture byte smem+32 before its fork barriers;
# warp 6 loads it after its first fork and, where it is 1, its odd lanes sync barrier 2.
CAPTURE = """
    mov.u32 %r1, %tid.x;
    shr.u32 %r2, %r1, 5;
    shfl.sync.idx.b32 %r3, %r2, 0, 31, -1;
    ld.param.u64 %rd1, [k_param_0];
    setp.lt.u32 %p1, %r3, 4;
    @!%p1 bra $HDR;
    setp.eq.u32 %p5, %r1, 0;
    mov.u32 %r8, 1;
    @%p5 st.relaxed.gpu.global.b32 [%rd1], %r8;
$SPIN:
    ld.acquire.gpu.global.u32 %r50, [%rd1];
    setp.eq.u32 %p25, %r50, 0;
    @%p25 bra $SPIN;
    st.shared.b32 [smem+32], %r50;
    barrier.sync 1;
    barrier.sync 1;
    bra.uni $RET;
$HDR:
    barrier.sync 1;
    setp.gt.u32 %p2, %r3, 6;
    @!%p2 bra $L2;
    barrier.sync 1;
    bra.uni $RET;
$L2:
    setp.eq.b32 %p3, %r3, 6;
    @!%p3 bra $PAD;
    ld.shared.b32 %r4, [smem+32];
    barrier.sync 1;
    setp.ne.u32 %p20, %r4, 1;
    @%p20 bra $RET;
    and.b32 %r60, %r1, 1;
    setp.eq.u32 %p26, %r60, 0;
    @%p26 bra $RET;
    bar.sync 2, 32;
    bra.uni $RET;
$PAD:
    barrier.sync 1;
$RET:
    ret;"""


# A Triton direct dispatch (8 warps: the default 0-3, partition0 = warp 6, warp 7 and warps
# 4-5 padding unless a hook gives warp 7 more to do): the default stores n + 7 (`value`,
# `store`) at smem+32 before its fork barriers, warp 6 reads it (`read`) between its fork
# barriers and syncs barrier 2 (32 threads) that many times. Hooks: `early` (the default
# before its store), `default` (after it), `between` (between its fork barriers), `after`
# (after them), `late` (warp 7 before its second fork barrier), `w7` (warp 7's whole
# region).
CAPTURED = """
    mov.u32 %r1, %tid.x;
    shr.u32 %r2, %r1, 5;
    shfl.sync.idx.b32 %r3, %r2, 0, 31, -1;
    ld.param.u64 %rd1, [k_param_0];
    ld.param.b32 %r20, [k_param_1];
    mov.u32 %r30, smem;
    setp.lt.u32 %p1, %r3, 4;
    @!%p1 bra $HDR;
{early}{value}{store}{default}    barrier.sync 1;
{between}    barrier.sync 1;
{after}    bra.uni $RET;
$HDR:
    barrier.sync 1;
    setp.gt.u32 %p2, %r3, 6;
    @!%p2 bra $L2;
{w7}$L2:
    setp.eq.b32 %p3, %r3, 6;
    @!%p3 bra $PAD;
{read}    barrier.sync 1;
    mov.u32 %r70, 0;
    setp.lt.s32 %p12, %r4, 1;
    @%p12 bra $RET;
$NB:
    bar.sync 2, 32;
    add.s32 %r70, %r70, 1;
    setp.lt.s32 %p13, %r70, %r4;
    @%p13 bra $NB;
    bra.uni $RET;
$PAD:
    barrier.sync 1;
$RET:
    ret;"""
_CAPTURED = {"early": "", "value": "    add.s32 %r40, %r20, 7;\n",
             "store": "    st.shared.b32 [smem+32], %r40;\n", "default": "", "between": "",
             "after": "",
             "late": "", "w7": "{late}    barrier.sync 1;\n    bra.uni $RET;\n",
             "read": "    ld.shared.b32 %r4, [smem+32];\n"}  # fmt: skip


def captured(**hooks: str) -> str:
    """CAPTURED with the hooks given (the others as _CAPTURED)."""
    h = {**_CAPTURED, **hooks}
    h["w7"] = h["w7"].replace("{late}", h["late"])
    return CAPTURED.format(**h)


# One role (4 warps): a loop on n syncs barrier 2 (128 threads) and carries %r50, whose
# entry value (`entry`) is data of a shared load at a uniform address (a class-u symbol),
# stepped by `step` and used as a shared store address (`body`); `after` follows the loop.
CARRY = """
    mov.u32 %r1, %tid.x;
    ld.param.u64 %rd1, [k_param_0];
    ld.param.b32 %r20, [k_param_1];
    mov.u32 %r30, smem;
{entry}    mov.u32 %r70, 0;
    setp.lt.s32 %p12, %r20, 1;
    @%p12 bra $END;
$LOOP:
{body}    bar.sync 2, 128;
{step}    add.s32 %r70, %r70, 1;
    setp.lt.s32 %p13, %r70, %r20;
    @%p13 bra $LOOP;
$END:
{after}    ret;"""
_CARRY = {"entry": "    ld.shared.b32 %r50, [smem+0];\n",
          "body": "    st.shared.b32 [%r50], %r70;\n",
          "step": "    add.s32 %r50, %r50, 64;\n", "after": ""}  # fmt: skip


def carry(**hooks: str) -> str:
    """CARRY with the hooks given (the others as _CARRY)."""
    return CARRY.format(**{**_CARRY, **hooks})


def assumes(f: "nbar.Facts") -> list[str]:
    return [
        x["msg"] for r in f.roles for x in _stmts(r["body"]) if x.get("op") == "assume"
    ]


def sites(f: "nbar.Facts", status: str | None = None) -> list[dict]:
    return [s for s in f.sites if status in (None, s["status"])]


def doc(f: "nbar.Facts") -> dict:
    return nbar.document(f, "k", "k.py", "test", [{"name": "i", "params": {"n": 1, "x": 0},
                                                    "grid": [1, 1, 1]}])  # fmt: skip


class NbarTest(unittest.TestCase):
    def ok(self, f: "nbar.Facts") -> None:
        self.assertEqual(f.refusals, [])
        self.assertEqual(kir.validate(doc(f)), [])

    def test_uniform(self) -> None:
        f = facts("    bar.sync 1, 128;\n    ret;")
        self.ok(f)
        (s,) = sites(f)
        self.assertEqual((s["status"], s["id"], s["count"], s["op"], s["role"]),
                         ("counted", 1, 128, "sync", "default"))  # fmt: skip

    def test_warp_divergent_splits_the_role(self) -> None:
        f = facts("""
    mov.u32 %r1, %tid.x;
    setp.lt.u32 %p1, %r1, 32;
    @!%p1 bra $END;
    bar.sync 1, 128;
$END:
    ret;""")
        self.ok(f)
        self.assertEqual([r["name"] for r in f.roles], ["default:w0-0", "default:w1-3"])
        (s,) = sites(f)
        self.assertEqual(
            (s["status"], s["role"], s["warps"]), ("counted", "default:w0-0", 1)
        )

    def test_lane_divergent_is_certain(self) -> None:
        f = facts("""
    mov.u32 %r1, %tid.x;
    and.b32 %r2, %r1, 31;
    setp.lt.u32 %p1, %r2, 16;
    @!%p1 bra $END;
    bar.sync 1, 128;
$END:
    ret;""")
        self.ok(f)
        (s,) = sites(f)
        self.assertEqual((s["status"], s["kind"], s["certain"]), ("open", "lane", True))

    def test_spin_loop_is_certain(self) -> None:
        f = facts("""
    ld.param.u64 %rd1, [k_param_0];
$LOOP:
    bar.sync 1, 128;
    ld.volatile.global.u32 %r1, [%rd1];
    setp.eq.s32 %p1, %r1, 0;
    @%p1 bra $LOOP;
    ret;""")
        self.ok(f)
        (s,) = sites(f)
        self.assertEqual((s["status"], s["kind"], s["certain"]), ("open", "loop", True))
        self.assertIn("ld.volatile.global.u32", s["why"])

    def test_carry_written_under_a_data_predicate(self) -> None:
        # the threads whose predicate (a strong load) is false keep another carry, so the
        # addc that reads it outside the predicate decides the barrier on that data
        f = facts("""
    ld.param.u64 %rd1, [k_param_0];
    ld.volatile.global.u32 %r1, [%rd1];
    setp.eq.s32 %p1, %r1, 0;
    @%p1 add.cc.u32 %r3, -1, 1;
    addc.u32 %r4, 0, 0;
    setp.eq.s32 %p2, %r4, 0;
    @!%p2 bra $SKIP;
    bar.sync 1, 96;
$SKIP:
    ret;""")
        self.ok(f)
        (s,) = sites(f)
        self.assertEqual((s["status"], s["certain"]), ("open", True))
        self.assertIn("ld.volatile.global.u32", s["why"])

    def test_counted_loop_is_exact(self) -> None:
        f = facts("""
    ld.param.u32 %r1, [k_param_1];
    mov.u32 %r2, 0;
    setp.lt.s32 %p1, %r1, 1;
    @%p1 bra $END;
$LOOP:
    bar.sync 1, 128;
    add.s32 %r2, %r2, 1;
    setp.lt.s32 %p2, %r2, %r1;
    @%p2 bra $LOOP;
$END:
    ret;""")
        self.ok(f)
        (s,) = sites(f)
        self.assertEqual((s["status"], s["rep"]), ("counted", False))
        ops = {st["op"] for r in f.roles for st in _stmts(r["body"])}
        self.assertTrue(ops & {"for", "while"}, ops)

    def test_producer_consumer(self) -> None:
        f = facts("""
    mov.u32 %r1, %tid.x;
    setp.lt.u32 %p1, %r1, 64;
    @%p1 bra $PROD;
    bar.sync 1, 128;
    bra.uni $END;
$PROD:
    bar.arrive 1, 128;
$END:
    ret;""")
        self.ok(f)
        got = sorted((s["role"], s["op"]) for s in sites(f, "counted"))
        self.assertEqual(got, [("default:w0-1", "arrive"), ("default:w2-3", "sync")])

    def test_dispatch_forks_and_padding(self) -> None:
        f = facts(WS, threads=256)
        self.ok(f)
        self.assertTrue(f.dispatch)
        roles = {r["name"]: (r["w0"], r["warps"]) for r in f.roles}
        # cfg.py's roles, the padding states' (partition1, partition2) included: each
        # warp in exactly one role
        self.assertEqual(
            roles,
            {"default": (0, 4), "partition0": (6, 1), "partition1": (4, 2),
             "partition2": (7, 1)},
        )  # fmt: skip
        got = sorted((s["role"], s["id"], s["count"]) for s in sites(f, "counted"))
        self.assertEqual(got, [("default", 2, 128), ("partition0", 3, 32)])
        self.assertEqual(sites(f, "open"), [])

    def test_dispatch_without_rounds(self) -> None:
        f = facts(WS_ZERO, threads=256)
        self.ok(f)
        got = sorted((s["role"], s["id"], s["count"]) for s in sites(f, "counted"))
        self.assertEqual(got, [("default", 2, 128), ("default", 4, 160),
                               ("partition0", 3, 32), ("partition0", 4, 160)])  # fmt: skip
        # partition0's barriers run under the default's decision (n >= 1), a KIR `if`
        # like the default's own
        body = {r["name"]: r["body"] for r in f.roles}
        (gate,) = [s for s in body["partition0"] if s["op"] == "if"]
        self.assertEqual([x["id"]["v"] for x in _stmts(gate["then"]) if x.get("ev") == "named_bar"],
                         [3, 4])  # fmt: skip
        self.assertFalse(any(x.get("ev") == "named_bar" for x in body["partition0"]))
        (dif,) = [s for s in body["default"] if s["op"] == "if"]
        self.assertEqual(sorted(x["id"]["v"] for side in ("then", "else")
                                for x in _stmts(dif[side]) if x.get("ev") == "named_bar"),
                         [2, 4])  # fmt: skip
        # a decision on data (a strong load) cannot be paired: refused
        g = facts(WS_ZERO.replace("    ld.param.b32 %r4, [k_param_1];\n",
                                  "    ld.relaxed.gpu.global.b32 %r4, [%rd1];\n"), threads=256)  # fmt: skip
        self.assertIn(
            "run a round depends on data", g.refusals[0]["msg"] if g.refusals else ""
        )

    def test_nested_decisions(self) -> None:
        # `if n >= 1: if n <= 7: warp_specialize`, each decision with its own exit
        # sequence: the workers run their region iff both hold, the second evaluated only
        # where the first does (a select), in the P0 translation and in this pass
        text = (
            WS_ZERO.replace(
                "    @%p3 bra $NONE;\n",
                "    @%p3 bra $NONE;\n    setp.gt.s32 %p4, %r4, 7;\n    @%p4 bra $NONE2;\n",
            )
            .replace(
                "$NONE:\n",
                "$NONE2:\n    st.shared.b32 [smem+24], 50529027;\n    barrier.sync 1;\n"
                "    bra.uni $RET;\n$NONE:\n",
            )
            .replace(
                "    bar.sync 3, 32;\n",
                "    bar.sync 3, 32;\n    ld.param.u64 %rd9, [k_param_0];\n"
                "    st.global.b32 [%rd9+4], %r1;\n",
                1,
            )
        )
        f = run(text, threads=256)
        self.assertEqual((f.refusals, kir_errors(f)), ([], []))
        p0 = [r["name"] for r in f.roles].index("partition0")
        for n, runs in ((0, False), (1, True), (7, True), (8, False)):
            got = [t for t in evaluate(f, {"n": n}, role=p0) if t[0] == "gstore"]
            self.assertEqual(bool(got), runs, n)
        g = facts(text, threads=256)
        self.ok(g)
        body = {r["name"]: r["body"] for r in g.roles}
        (gate,) = [s for s in body["partition0"] if s["op"] == "if"]
        self.assertEqual(gate["cond"]["e"], "select")
        self.assertEqual([x["id"]["v"] for x in _stmts(gate["then"]) if x.get("ev") == "named_bar"],
                         [3, 4])  # fmt: skip

    def test_decision_through_an_exchange(self) -> None:
        # the default's decision reads n back from shared memory, another thread's store
        # across its barrier 2 (count 128): data to this pass, until it is translated again
        # with the exchanges, which read only the bytes the P0 translation's did
        text = WS_ZERO.replace(
            "    ld.param.b32 %r4, [k_param_1];\n",
            "    ld.param.b32 %r40, [k_param_1];\n    shl.b32 %r41, %r1, 2;\n"
            "    mov.u32 %r42, smem;\n    add.s32 %r43, %r42, %r41;\n"
            "    st.shared.b32 [%r43+1024], %r40;\n    bar.sync 2, 128;\n"
            "    add.s32 %r44, %r1, 1;\n    and.b32 %r45, %r44, 127;\n"
            "    shl.b32 %r46, %r45, 2;\n    add.s32 %r47, %r42, %r46;\n"
            "    ld.shared.b32 %r4, [%r47+1024];\n",
        )
        p0 = run(text, threads=256)
        self.assertEqual((p0.refusals, kir_errors(p0)), ([], []))
        f = facts(text, threads=256)
        self.ok(f)
        body = {r["name"]: r["body"] for r in f.roles}
        (gate,) = [s for s in body["partition0"] if s["op"] == "if"]
        self.assertEqual([x["id"]["v"] for x in _stmts(gate["then"]) if x.get("ev") == "named_bar"],
                         [3, 4])  # fmt: skip
        # an asynchronous copy into those bytes by partition0 (no fork barrier bounds when
        # it lands): the P0 translation's check refuses the exchange, so does this pass
        bad = text.replace("$P0:\n", "$P0:\n    mov.u32 %r48, smem;\n"
                           "    ld.param.u64 %rd9, [k_param_0];\n"
                           "    cp.async.ca.shared.global [%r48+1028], [%rd9], 4;\n")  # fmt: skip
        g = facts(bad, threads=256)
        msg = g.refusals[0]["msg"] if g.refusals else ""
        self.assertIn("run a round depends on data", msg)
        self.assertIn("translated again with shared-memory exchanges", msg)
        # before it, a loop in which thread t copies x[t] into smem + 2048 + 4t and waits
        # for it in the same trip: this pass lands the copies (xchg.cp_async_sync) as the
        # P0 translation does, so the loop leaves nothing in flight
        loop = ("    ld.param.u64 %rd50, [k_param_0];\n    mul.wide.u32 %rd51, %r1, 4;\n"
                "    add.s64 %rd52, %rd50, %rd51;\n    mov.u32 %r60, smem;\n"
                "    shl.b32 %r61, %r1, 2;\n    add.s32 %r62, %r60, %r61;\n"
                "    mov.u32 %r63, 0;\n$CL:\n"
                "    cp.async.ca.shared.global [%r62+2048], [%rd52], 4;\n"
                "    cp.async.commit_group;\n    cp.async.wait_group 0;\n"
                "    add.s32 %r63, %r63, 1;\n    setp.lt.u32 %p20, %r63, 4;\n"
                "    @%p20 bra $CL;\n")  # fmt: skip
        looped = text.replace("    ld.param.b32 %r40, [k_param_1];\n",
                              loop + "    ld.param.b32 %r40, [k_param_1];\n", 1)  # fmt: skip
        self.assertEqual(run(looped, threads=256).refusals, [])
        self.ok(facts(looped, threads=256))

    def test_id_from_memory_is_not_certain(self) -> None:
        f = facts("""
    ld.param.u64 %rd1, [k_param_0];
    ld.global.u32 %r1, [%rd1];
    bar.sync %r1, 128;
    ret;""")
        self.ok(f)
        (s,) = sites(f)
        self.assertEqual(
            (s["status"], s["kind"], s["certain"]), ("open", "operand", False)
        )

    def test_count_no_warps_meet(self) -> None:
        f = facts("    bar.sync 1, 100;\n    ret;")
        self.ok(f)
        (s,) = sites(f)
        self.assertEqual(
            (s["status"], s["kind"], s["certain"]), ("open", "operand", True)
        )

    def test_barrier_without_a_count_says_all(self) -> None:
        # warps 2-3 exit, warps 0-1 sync barrier 0: without a thread count the exited
        # threads release it (PTX ISA exit; the KIR says `all`), with count 128 not
        body = """
    mov.u32 %r1, %tid.x;
    setp.ge.u32 %p1, %r1, 64;
    @%p1 bra $X;
    bar.sync 0{};
$X:
    ret;"""
        for count, every in (("", True), (", 128", False)):
            f = facts(body.replace("{}", count))
            self.ok(f)
            bars = [e for r in doc(f)["roles"] for e in _stmts(r["body"])
                    if e.get("ev") == "named_bar"]  # fmt: skip
            self.assertEqual(
                [(e["count"]["v"], "all" in e) for e in bars], [(128, every)]
            )

    def test_published_spin_value(self) -> None:
        f = facts("""
    ld.param.u64 %rd1, [k_param_0];
$CHECK:
    ld.acquire.gpu.global.u32 %r1, [%rd1];
    setp.ge.s32 %p1, %r1, 1;
    @!%p1 bra $CHECK;
    mov.u32 %r2, 0;
$LOOP:
    bar.sync 1, 128;
    add.s32 %r2, %r2, 1;
    setp.lt.s32 %p2, %r2, %r1;
    @%p2 bra $LOOP;
    ret;""")
        self.ok(f)
        (s,) = sites(f)
        self.assertEqual((s["status"], s["rep"]), ("counted", True))

    def test_single_strong_read_is_certain(self) -> None:
        f = facts("""
    ld.param.u64 %rd1, [k_param_0];
    ld.acquire.gpu.global.u32 %r1, [%rd1];
    mov.u32 %r2, 0;
$LOOP:
    bar.sync 1, 128;
    add.s32 %r2, %r2, 1;
    setp.lt.s32 %p2, %r2, %r1;
    @%p2 bra $LOOP;
    ret;""")
        self.ok(f)
        (s,) = sites(f)
        self.assertEqual((s["status"], s["kind"], s["certain"]), ("open", "loop", True))

    def test_split_roles_share_a_keyed_region(self) -> None:
        f = facts("""
    ld.param.u64 %rd1, [k_param_0];
    ld.global.u32 %r1, [%rd1];
    mov.u32 %r2, 0;
    mov.u32 %r3, %tid.x;
    shr.u32 %r4, %r3, 5;
    setp.lt.s32 %p1, %r1, 1;
    @%p1 bra $END;
$LOOP:
    setp.eq.u32 %p2, %r4, 0;
    @!%p2 bra $SKIP;
    bar.sync 2, 32;
$SKIP:
    bar.sync 1, 128;
    add.s32 %r2, %r2, 1;
    setp.lt.s32 %p3, %r2, %r1;
    @%p3 bra $LOOP;
$END:
    ret;""")
        self.ok(f)
        self.assertEqual([r["name"] for r in f.roles], ["default:w0-0", "default:w1-3"])
        keys = _keys(f)
        self.assertEqual(len(keys["default:w0-0"]), 2)  # the If on n < 1 and the loop
        self.assertEqual(keys["default:w0-0"], keys["default:w1-3"])
        self.assertNotIn("", keys["default:w0-0"])

    def test_metadata_bound_is_an_exact_loop(self) -> None:
        body = """
    ld.param.u64 %rd1, [k_param_0];
    ld.global.u32 %r1, [%rd1];
    mov.u32 %r2, 0;
    setp.lt.s32 %p1, %r1, 1;
    @%p1 bra $END;
$LOOP:
    bar.sync 1, 128;
    add.s32 %r2, %r2, 1;
    setp.lt.s32 %p2, %r2, %r1;
    @%p2 bra $LOOP;
$END:
    ret;"""
        f = facts(body, meta=["x"])
        self.assertEqual(f.refusals, [])
        self.assertEqual(f.meta, {"x": 4})
        (s,) = sites(f)
        self.assertEqual((s["status"], s["rep"]), ("counted", False))
        loads = [
            n for r in f.roles for n in T._expr_nodes(r["body"]) if n.get("e") == "load"
        ]
        self.assertTrue(loads)
        d = nbar.document(f, "k", "k.py", "test", [{"name": "i", "params": {"x.nb_len": 1},
                                                    "grid": [1, 1, 1], "metadata": {"x": [3]}}],
                          tensors=[{"name": "x", "kind": "global", "elem_bytes": 4,
                                    "shape": [{"e": "var", "w": 64, "name": "x.nb_len"}],
                                    "strides": [{"e": "const", "w": 64, "v": 1}],
                                    "segments": None, "role": "input", "metadata": True}],
                          tensor_params={"x.nb_len": 64})  # fmt: skip
        self.assertEqual(kir.validate(d), [])
        self.assertEqual(d["case"]["inputs"][0]["metadata"], {"x": [3]})
        # without recorded contents the bound is uniform data: a repeated region
        (s,) = sites(facts(body))
        self.assertEqual((s["status"], s["rep"]), ("counted", True))

    def test_float_metadata_flag_is_exact(self) -> None:
        # the trip count chosen by `x[0] == 1.0` on a bfloat16 tensor whose contents the
        # case gives (float_meta): an exact load and compare, so an exact loop
        body = """
    ld.param.u64 %rd1, [k_param_0];
    ld.global.b16 %rs1, [%rd1];
    mov.b16 %rs2, 16256;
    setp.eq.bf16 %p3, %rs1, %rs2;
    selp.b32 %r1, 0, 3, %p3;
    mov.u32 %r2, 0;
    setp.lt.s32 %p1, %r1, 1;
    @%p1 bra $END;
$LOOP:
    bar.sync 1, 128;
    add.s32 %r2, %r2, 1;
    setp.lt.s32 %p2, %r2, %r1;
    @%p2 bra $LOOP;
$END:
    ret;"""
        x = {"elem_bytes": 2, "float": True, "float_meta": True}
        f = facts(body, meta=["x"], x=x)
        self.assertEqual(f.refusals, [])
        (s,) = sites(f)
        self.assertEqual((s["status"], s["rep"]), ("counted", False))
        # a float tensor without given contents: uniform data, a repeated region
        (s,) = sites(facts(body, meta=["x"], x={**x, "float_meta": False}))
        self.assertEqual((s["status"], s["rep"]), ("counted", True))

    def test_a_written_tensor_is_no_metadata(self) -> None:
        f = facts(
            """
    ld.param.u64 %rd1, [k_param_0];
    ld.global.u32 %r1, [%rd1];
    st.global.u32 [%rd1+4], %r1;
    mov.u32 %r2, 0;
    setp.lt.s32 %p1, %r1, 1;
    @%p1 bra $END;
$LOOP:
    bar.sync 1, 128;
    add.s32 %r2, %r2, 1;
    setp.lt.s32 %p2, %r2, %r1;
    @%p2 bra $LOOP;
$END:
    ret;""",
            meta=["x"],
        )
        self.assertEqual(f.meta, {})
        (s,) = sites(f)
        self.assertEqual(
            (s["status"], s["kind"], s["certain"]), ("open", "loop", False)
        )

    def test_ballot_of_lanes_keys_the_split_roles(self) -> None:
        f = facts("""
    ld.param.u64 %rd1, [k_param_0];
    mov.u32 %r3, %tid.x;
    and.b32 %r5, %r3, 31;
    mul.wide.u32 %rd2, %r5, 4;
    add.s64 %rd3, %rd1, %rd2;
    ld.global.u32 %r6, [%rd3];
    setp.gt.s32 %p4, %r6, 0;
    vote.sync.ballot.b32 %r1, %p4, -1;
    mov.u32 %r2, 0;
    shr.u32 %r4, %r3, 5;
    setp.lt.s32 %p1, %r1, 1;
    @%p1 bra $END;
$LOOP:
    setp.eq.u32 %p2, %r4, 0;
    @!%p2 bra $SKIP;
    bar.sync 2, 32;
$SKIP:
    bar.sync 1, 128;
    add.s32 %r2, %r2, 1;
    setp.lt.u32 %p3, %r2, %r1;
    @%p3 bra $LOOP;
$END:
    ret;""")
        self.ok(f)
        keys = _keys(f)
        self.assertEqual(sorted(keys), ["default:w0-0", "default:w1-3"])
        self.assertEqual(keys["default:w0-0"], keys["default:w1-3"])
        self.assertTrue(keys["default:w0-0"] and "" not in keys["default:w0-0"])

    def test_switch_is_lowered(self) -> None:
        """A switch brx.idx (not the dispatch) is cfg.lower_switches' compare chain, as in
        the P0 translation: on pid.x % 4 every warp takes the same case (exact KIR ifs);
        on the warp index the role splits per warp; an index not provably in range is
        refused."""
        body = """
JT:
    .branchtargets C0, C1, C2, C3;
    mov.u32 %r2, %ctaid.x;
    and.b32 %r3, %r2, 3;
    brx.idx %r3, JT;
C0:
    bar.sync 1, 128;
    bra.uni J;
C1:
    bar.sync 2, 128;
    bra.uni J;
C2:
    bar.sync 1, 128;
    bar.sync 1, 128;
    bra.uni J;
C3:
J:
    ret;"""
        f = facts(body)
        self.ok(f)
        self.assertEqual([(s["status"], s["ptx_line"] > 0) for s in sites(f)],
                         [("counted", True)] * 4)  # fmt: skip
        self.assertEqual([r["name"] for r in f.roles], ["default"])
        g = facts(
            body.replace(
                "mov.u32 %r2, %ctaid.x;",
                "mov.u32 %r1, %tid.x;\n    shr.u32 %r2, %r1, 5;",
            )
        )
        self.ok(g)
        self.assertEqual(len(g.roles), 4)  # one case per warp
        h = facts(body.replace("and.b32 %r3, %r2, 3;", "and.b32 %r3, %r2, 7;"))
        self.assertIn("not provably in [0, 4)", h.refusals[0]["msg"])

    def test_dead_registers_are_not_classified(self) -> None:
        """A class loop classifies only the registers live at its header or after its
        exit: a per-thread temporary it writes and nothing reads later (the bulk of a
        real loop body) is never classified, and the verdict-relevant classes are the
        same."""
        body = """
    ld.param.u64 %rd1, [k_param_0];
    ld.global.u32 %r1, [%rd1];
    mov.u32 %r2, 0;
    mov.u32 %r3, %tid.x;
$LOOP:
    mul.lo.u32 %r9, %r3, 4;
    add.u32 %r10, %r9, %r2;
    st.shared.u32 [smem], %r10;
    bar.sync 1, 128;
    add.s32 %r2, %r2, 1;
    setp.lt.s32 %p2, %r2, %r1;
    @%p2 bra $LOOP;
    ret;"""
        seen = []
        klass = nbar._Nb.klass

        def spy(tr: "nbar._Nb", v: object) -> tuple:
            seen.append(v)
            return klass(tr, v)

        with mock.patch.object(nbar._Nb, "klass", spy):
            f = facts(body)
        self.ok(f)
        (s,) = sites(f)
        self.assertEqual((s["status"], s["rep"]), ("counted", True))
        tid = [v for v in seen if v is not None and not isinstance(v, nbar.interp.Data)
               and "%lane" in nbar.E.free_vars(v) and "mul" in str(v)]  # fmt: skip
        self.assertEqual(tid, [])  # %r9 = tid * 4 and %r10 are dead: not classified

    def test_header_copy_of_a_uniform_loop_counter(self) -> None:
        """A loop whose exit reads uniform data (a shared load at a uniform address after a
        barrier) copies its counter at the header, and a branch after the loop reads the
        copy (LLVM's guard `count > 2^31 - 2` after a CLC loop): the copy is written before
        any read on every path from the header, so its value before the loop never reaches
        a read; at the exit it is the counter's, one value over the role, and the branch's
        barrier is a repeated region. Where the copy is written on some paths only, its
        value before the loop (each thread's) reaches the branch: open."""
        body = """
    mov.u32 %r1, %tid.x;
    mov.u32 %r5, 0;
{entry}$LOOP:
{copy}    bar.sync 2, 128;
    ld.shared.b32 %r40, [smem+0];
    add.s32 %r5, %r5, 1;
    setp.ne.s32 %p1, %r40, 0;
    @%p1 bra $LOOP;
    setp.gt.u32 %p2, %r6, 2147483646;
    @%p2 bra $SKIP;
    bar.sync 3, 128;
$SKIP:
    ret;"""
        f = facts(body.format(entry="", copy="    mov.u32 %r6, %r5;\n"))
        self.ok(f)
        self.assertEqual(sites(f, "open"), [])
        (s,) = [s for s in sites(f) if s["id"] == 3]
        self.assertEqual((s["status"], s["rep"]), ("counted", True))
        # ... the copy on some paths only, each thread's value before the loop
        some = body.format(entry="    mov.u32 %r6, %r1;\n",
                           copy="    setp.eq.s32 %p3, %r40, 7;\n    @%p3 bra $C;\n"
                                "    mov.u32 %r6, %r5;\n$C:\n")  # fmt: skip
        f = facts(some)
        self.ok(f)
        (s,) = [s for s in sites(f) if s["id"] == 3]
        self.assertEqual(s["status"], "open")
        # ... and without the header's liveness (regions.py gives every block one), every
        # register counts as read there: the copy's entry class (undefined), open as before
        # (the counter stored after the loop, so it stays live through its exit)
        store = ("    ld.param.u64 %rd1, [k_param_0];\n" + body.format(
            entry="", copy="    mov.u32 %r6, %r5;\n").replace(
            "$SKIP:\n    ret;", "$SKIP:\n    st.global.b32 [%rd1], %r5;\n    ret;"))  # fmt: skip
        self.assertEqual([s["status"] for s in sites(facts(store)) if s["id"] == 3],
                         ["counted"])  # fmt: skip
        orig = nbar._Nb._class_loop

        def no_header(tr: "nbar._Nb", node: Any, bars: bool) -> None:
            tr.tree.live_in.pop(node.header, None)
            return orig(tr, node, bars)

        with mock.patch.object(nbar._Nb, "_class_loop", no_header):
            f = facts(store)
        self.ok(f)
        (s,) = [s for s in sites(f) if s["id"] == 3]
        self.assertEqual(s["status"], "open")

    def test_irreducible_cycle_is_split(self) -> None:
        f = facts("""
    ld.param.u32 %r1, [k_param_1];
    setp.eq.s32 %p1, %r1, 0;
    @%p1 bra $B;
$A:
    bar.sync 1, 128;
$B:
    add.s32 %r1, %r1, -1;
    setp.gt.s32 %p2, %r1, 0;
    @%p2 bra $A;
    ret;""")
        self.ok(f)
        self.assertTrue(f.split)
        self.assertEqual({s["status"] for s in sites(f)}, {"counted"})

    def test_rotated_exit_path_is_copied_into_its_loop(self) -> None:
        """After node splitting, a loop that exits to two blocks, one of them the start of
        a path back to its header ($X, $Y: the only edges into it from outside come
        before the loop), gets a copy of that path: the loop then exits to $OUT alone and
        its barrier is counted."""
        f = facts("""
    ld.param.u32 %r1, [k_param_1];
    mov.u32 %r3, 0;
    setp.eq.s32 %p1, %r1, 0;
    @%p1 bra $B;
$A:
    bar.sync 1, 128;
$B:
    add.s32 %r1, %r1, -1;
    setp.gt.s32 %p2, %r1, 0;
    @%p2 bra $A;
$X:
    add.s32 %r3, %r3, 1;
$Y:
    mov.u32 %r4, 0;
$H:
    bar.sync 2, 128;
    setp.ge.s32 %p3, %r3, 4;
    @%p3 bra $OUT;
    add.s32 %r4, %r4, 1;
    setp.lt.s32 %p4, %r4, 2;
    @%p4 bra $H;
    bra.uni $X;
$OUT:
    ret;""")
        self.ok(f)
        self.assertLessEqual({"$A", "$X", "$Y"}, {b.split("~")[0] for b in f.split})
        self.assertEqual(sorted((s["status"], s["id"], s["rep"]) for s in sites(f)),
                         [("counted", 1, False)] * 2 + [("counted", 2, False)])  # fmt: skip

    def test_class_rounds_restore_their_snapshot_afresh(self) -> None:
        """A loop translated by classes (its exit reads a strong load) holding an exact
        inner loop: each class round restores one snapshot, so a binding the inner loop
        makes in a round (its carried values, its exit flag's condition) must not
        survive into the next round, which drops its `let`s (interp.Translator.restore
        copies the snapshot's bindings: a KIR variable read but never bound before)."""
        f = facts("""
    ld.param.u32 %r1, [k_param_1];
    ld.param.u64 %rd1, [k_param_0];
    mov.u32 %r2, 0;
    mov.u32 %r9, 0;
$OUTER:
    mov.u32 %r5, 0;
    mov.u32 %r6, 0;
$INNER:
    bar.sync 3, 128;
    add.s32 %r6, %r6, 32;
    add.s32 %r5, %r5, 1;
    setp.lt.s32 %p2, %r5, %r1;
    @%p2 bra $INNER;
    add.s32 %r9, %r9, %r6;
    ld.volatile.global.u32 %r3, [%rd1];
    add.s32 %r2, %r2, %r3;
    setp.eq.s32 %p1, %r3, 0;
    @%p1 bra $OUTER;
    ret;""")
        self.ok(f)
        (s,) = sites(f)
        self.assertEqual((s["status"], s["kind"], s["certain"]), ("open", "loop", True))

    def test_lane_table_of_a_class_symbol_is_not_bound(self) -> None:
        """In a loop translated by classes, a shuffle of a value computed from a register
        the round holds as a class symbol: its lane table (interp.scalarize) keeps the
        entries as expressions, since no KIR `let` may read a class symbol (nbar._Nb.bind;
        else the KIR reads the unbound variable `nb~<k>:%r4`)."""
        f = facts("""
    ld.param.u64 %rd1, [k_param_0];
    mov.u32 %r1, %tid.x;
    mov.u32 %r4, 0;
$LOOP:
    bar.sync 1, 128;
    add.s32 %r5, %r4, %r1;
    shfl.sync.bfly.b32 %r6, %r5, 1, 31, -1;
    st.global.u32 [%rd1+4], %r6;
    add.s32 %r4, %r4, 1;
    ld.volatile.global.u32 %r3, [%rd1];
    setp.eq.s32 %p1, %r3, 0;
    @%p1 bra $LOOP;
    ret;""")
        self.ok(f)
        (s,) = sites(f)
        self.assertEqual((s["status"], s["kind"]), ("open", "loop"))

    def test_call_is_refused(self) -> None:
        f = facts("""
    call.uni (_), helper, (0);
    bar.sync 1, 128;
    ret;""")
        self.assertEqual(len(f.refusals), 1)
        self.assertIn("call", f.refusals[0]["msg"])

    def test_split_roles_keys_follow_their_paths(self) -> None:
        """Roles split from one role share a region key only where their conditions
        came the same way: warp 0 reads its loop bound from x[0] and the other warps from
        x[1] (a branch that holds no barrier), or warp 0 adds 1 to it (a predicate). Each
        role's bound is one value over its own warps, but their keys differ (P0-6 is then
        undecided: Lean pairs no instance across nests)."""
        loop = """
    mov.u32 %r4, 0;
    setp.eq.u32 %p3, %r3, 0;
    @%p3 bra $E;
$L:
    bar.sync 1, 128;
    add.u32 %r4, %r4, 1;
    setp.lt.u32 %p2, %r4, %r3;
    @%p2 bra $L;
$E:
    ret;"""
        head = """
    mov.u32 %r1, %tid.x;
    shr.u32 %r2, %r1, 5;
    ld.param.u64 %rd1, [k_param_0];
    setp.eq.u32 %p1, %r2, 0;"""
        branch = (
            head
            + """
    @%p1 bra $W0;
    ld.global.nc.u32 %r3, [%rd1+4];
    bra $J;
$W0:
    ld.global.nc.u32 %r3, [%rd1];
$J:"""
        )
        pred = (
            head
            + """
    ld.global.nc.u32 %r3, [%rd1];
    @%p1 add.u32 %r3, %r3, 1;"""
        )
        for body in (branch + loop, pred + loop):
            f = facts(body)
            self.ok(f)
            keys = _keys(f)
            self.assertEqual(sorted(keys), ["default:w0-0", "default:w1-3"])
            self.assertEqual(len(keys["default:w0-0"]), 2)  # the If on n == 0, the loop
            for a, b in zip(keys["default:w0-0"], keys["default:w1-3"]):
                self.assertNotEqual(a, b)
                self.assertEqual(a.split("#")[0], b.split("#")[0])

    def test_split_roles_own_instances_key_apart(self) -> None:
        """A value a split role holds in a form only its own warps share keys its
        regions apart from the other roles': a branch on select(warp == 0, x[0], x[1]) (its
        instance in each role is one load), a KIR `if` on warp*4 < n picking a load's
        index, a loop carrying warp + i in a uniform slot, a shuffle of the warp index (a
        table of the role's threads) folding to one value; the barrier id per warp gives
        one role per warp."""
        start = """
    ld.param.u64 %rd1, [k_param_0];
    mov.u32 %r1, %tid.x;
    shr.u32 %r2, %r1, 5;"""
        loop = """
    mov.u32 %r13, 0;
    setp.eq.u32 %p7, %r10, 0;
    @%p7 bra $E;
$L:
    bar.sync 1, 128;
    add.u32 %r13, %r13, 1;
    setp.lt.u32 %p8, %r13, %r10;
    @%p8 bra $L;
$E:
    ret;"""
        per_warp = "\n    add.u32 %r20, %r2, 4;\n    bar.sync %r20, 32;"
        load = """
    mul.wide.u32 %rd2, %r9, 4;
    add.s64 %rd3, %rd1, %rd2;
    ld.global.nc.u32 %r10, [%rd3];"""
        select = (
            start
            + """
    ld.global.nc.u32 %r5, [%rd1];
    ld.global.nc.u32 %r6, [%rd1+4];
    setp.eq.u32 %p1, %r2, 0;
    selp.b32 %r3, %r5, %r6, %p1;
    setp.ne.u32 %p3, %r2, 0;
    @%p3 bra $S;
    bar.sync 2, 32;
$S:
    setp.eq.u32 %p4, %r3, 0;
    @%p4 bra $E;
    bar.sync 1, 128;
$E:
    ret;"""
        )
        kir_if = (
            start
            + per_warp
            + """
    ld.param.u32 %r30, [k_param_1];
    shl.b32 %r7, %r2, 2;
    setp.lt.u32 %p5, %r7, %r30;
    mov.u32 %r9, 2;
    @!%p5 bra $A;
    bar.sync 9, 32;
    mov.u32 %r9, 1;
$A:"""
            + load
            + loop
        )
        slot = (
            start
            + per_warp
            + """
    mov.u32 %r9, %r2;
    mov.u32 %r12, 0;
$K:
    add.u32 %r9, %r9, 1;
    add.s32 %r12, %r12, 1;
    setp.lt.s32 %p6, %r12, 3;
    @%p6 bra $K;"""
            + load
            + loop
        )
        shfl = (
            start
            + """
    ld.global.nc.u32 %r5, [%rd1];
    ld.global.nc.u32 %r6, [%rd1+4];
    shfl.sync.idx.b32 %r3, %r2, 0, 31, -1;
    setp.ge.u32 %p3, %r3, 2;
    @%p3 bra $S;
    bar.sync 2, 64;
$S:
    setp.lt.u32 %p1, %r3, 2;
    selp.b32 %r10, %r5, %r6, %p1;"""
            + loop
        )
        for body, nroles in ((select, 2), (kir_if, 4), (slot, 4), (shfl, 2)):
            f = facts(body)
            self.ok(f)
            keys = _keys(f)
            self.assertEqual(len(keys), nroles)
            self.assertTrue(all(keys.values()))
            self.assertEqual(len({tuple(k) for k in keys.values()}), nroles)

    def test_only_the_accepted_value_is_published(self) -> None:
        """A spin publishes the value it accepted, also through a copy, after a rotated
        guard testing some of its bits, or where it tests a uniform entry value first (a
        repeated region on it), not a value computed from it in the loop: here one per
        lane, so a branch on it is an open site, not certain (it differs between the
        lanes, but not on every value the spin may accept); nor where it tests a value
        per lane first (lanes that accept it leave with their own)."""
        spin = """
    ld.param.u64 %rd1, [k_param_0];
    mov.u32 %r8, %tid.x;
    and.b32 %r9, %r8, 31;
$S:
    ld.acquire.gpu.global.u32 %r1, [%rd1];
    xor.b32 %r2, %r1, %r9;
    mov.u32 %r3, %r1;
    setp.eq.s32 %p1, %r1, 0;
    @%p1 bra $S;"""
        f = facts(
            spin
            + """
    setp.eq.u32 %p2, %r2, 5;
    @%p2 bra $K;
    bar.sync 1, 128;
$K:
    ret;"""
        )
        self.ok(f)
        (s,) = sites(f)
        self.assertEqual((s["status"], s["certain"]), ("open", False))
        bounded = """
    mov.u32 %r4, 0;
$L:
    bar.sync 1, 128;
    add.s32 %r4, %r4, 1;
    setp.lt.s32 %p2, %r4, %r6;
    @%p2 bra $L;
    ret;"""
        rotated = """
    ld.param.u64 %rd1, [k_param_0];
    ld.relaxed.gpu.global.b32 %r1, [%rd1];
    and.b32 %r4, %r1, -32768;
    setp.eq.b32 %p1, %r4, 32768;
    @%p1 bra $G;
$S:
    ld.relaxed.gpu.global.b32 %r1, [%rd1];
    and.b32 %r5, %r1, -32768;
    setp.eq.b32 %p3, %r5, 32768;
    @!%p3 bra $S;
$G:
    and.b32 %r6, %r1, 32767;"""
        header = """
    ld.param.u64 %rd1, [k_param_0];
    ld.param.u32 %r1, [k_param_1];
$C:
    shr.u32 %r4, %r1, 14;
    setp.eq.u32 %p1, %r4, 3;
    @%p1 bra $D;
    ld.relaxed.gpu.global.b32 %r1, [%rd1];
    bra.uni $C;
$D:
    and.b32 %r6, %r1, 16383;"""
        for body in (spin + "\n    mov.u32 %r6, %r3;" + bounded, rotated + bounded,
                     header + bounded):  # fmt: skip
            (s,) = sites(facts(body))
            self.assertEqual((s["status"], s["rep"]), ("counted", True))
        lanes = header.replace(
            "ld.param.u32 %r1, [k_param_1];",
            "mov.u32 %r8, %tid.x;\n    and.b32 %r1, %r8, 31;",
        )
        (s,) = sites(facts(lanes + bounded))
        self.assertEqual((s["status"], s["certain"]), ("open", False))

    def test_strong_shared_load_is_no_uniform_data(self) -> None:
        """A strong shared load (.volatile, .relaxed, .acquire) may read another value in
        each warp, as a strong global load: a loop around a barrier exiting on one, and a
        branch on one around a barrier, are certain divergence."""
        f = facts("""
$L:
    bar.sync 1, 128;
    ld.volatile.shared.u32 %r1, [smem+8];
    setp.ne.s32 %p1, %r1, 0;
    @%p1 bra $L;
    ret;""")
        self.ok(f)
        (s,) = sites(f)
        self.assertEqual((s["status"], s["kind"], s["certain"]), ("open", "loop", True))
        g = facts("""
    ld.relaxed.cta.shared.u32 %r1, [smem+8];
    setp.eq.s32 %p1, %r1, 0;
    @%p1 bra $S;
    bar.sync 1, 128;
$S:
    ret;""")
        (s,) = sites(g)
        self.assertEqual((s["status"], s["kind"], s["certain"]), ("open", "cond", True))

    def test_certain_only_under_certain_conditions(self) -> None:
        """An open site is certain only if every divergent condition around it is and it
        lies in no repeated region (which may run no pass): a lane condition inside a branch
        on uniform data, an elected lane inside or around a branch on data the kernel
        writes, and a count no warps meet inside a branch on uniform data are not."""
        guard = """
    ld.param.u64 %rd1, [k_param_0];
    ld.global.nc.u32 %r7, [%rd1];
    setp.eq.s32 %p2, %r7, 0;
    @%p2 bra $E;"""
        lane = """
    mov.u32 %r1, %tid.x;
    and.b32 %r2, %r1, 31;
    setp.ge.u32 %p1, %r2, 16;
    @%p1 bra $E;"""
        written = """
    ld.param.u64 %rd1, [k_param_0];
    mov.u32 %r1, %tid.x;
    st.global.u32 [%rd1+64], %r1;"""
        data = """
    ld.global.u32 %r7, [%rd1];
    setp.ne.s32 %p2, %r7, 12345;
    @%p2 bra $E;"""
        elect = "\n    elect.sync %r9|%p1, -1;\n    @!%p1 bra $E;"
        tail = "\n    bar.sync 1, 128;\n$E:\n    ret;"
        for body in (guard + lane + tail, written + elect + data + tail,
                     written + data + elect + tail,
                     guard + "\n    bar.sync 1, 100;\n$E:\n    ret;"):  # fmt: skip
            f = facts(body)
            self.ok(f)
            (s,) = sites(f)
            self.assertEqual((s["status"], s["certain"]), ("open", False))

    def test_lanes_at_a_barrier_without_aligned(self) -> None:
        """Without .aligned each thread arrives on its own: lanes of a warp that reach a
        barrier.sync at two instructions, or only some lanes under a predicate, are open
        but not certain; the aligned bar.sync under the same predicate is certain."""
        f = facts("""
    mov.u32 %r1, %tid.x;
    and.b32 %r2, %r1, 31;
    setp.lt.u32 %p1, %r2, 16;
    @%p1 bra $LO;
    barrier.sync 3, 128;
    bra $END;
$LO:
    barrier.sync 3, 128;
$END:
    ret;""")
        self.ok(f)
        self.assertEqual([(s["status"], s["kind"], s["certain"]) for s in sites(f)],
                         [("open", "lane", False)] * 2)  # fmt: skip
        pred = """
    mov.u32 %r1, %tid.x;
    and.b32 %r2, %r1, 31;
    setp.lt.u32 %p1, %r2, 16;
    @%p1 {} 3, 128;
    ret;"""
        for op, certain in (("barrier.sync", False), ("bar.sync", True)):
            (s,) = sites(facts(pred.format(op)))
            self.assertEqual(
                (s["status"], s["kind"], s["certain"]), ("open", "lane", certain)
            )

    def test_barrier_cta_is_a_named_barrier(self) -> None:
        """bar/barrier's optional .cta changes nothing (PTX ISA): barrier.cta.sync,
        bar.cta.sync and barrier.cta.arrive.aligned are counted as their plain forms."""
        self.assertEqual(nbar.ops.mnemonic("barrier.cta.sync.aligned"),
                         "barrier.sync.aligned")  # fmt: skip
        self.assertEqual(nbar.ops.mnemonic("bar.cta.red.popc.u32"), "bar.red.popc")
        f = facts("""
    barrier.cta.sync 2, 128;
    bar.cta.sync 3, 128;
    mov.u32 %r1, %tid.x;
    setp.lt.u32 %p1, %r1, 64;
    @%p1 bra $P;
    barrier.cta.sync.aligned 4, 128;
    bra.uni $E;
$P:
    barrier.cta.arrive.aligned 4, 128;
$E:
    ret;""")
        self.ok(f)
        got = sorted((s["role"], s["op"], s["id"]) for s in sites(f, "counted"))
        self.assertEqual(got, [("default:w0-1", "arrive", 4), ("default:w0-1", "sync", 2),
                               ("default:w0-1", "sync", 3), ("default:w2-3", "sync", 2),
                               ("default:w2-3", "sync", 3), ("default:w2-3", "sync", 4)])  # fmt: skip

    def test_discarded_final_rounds_are_skipped(self) -> None:
        """A nest of loops bounded by a value read from x (uniform data: each loop is
        translated by classes, an nb_rep region): inside an enclosing loop's fixed-point
        round, whose work is discarded, a loop's final round is skipped
        (nbar._SKIP_DISCARDED). The KIR does not change (also the variable names of an
        exact loop inside the nest and of one after it: discarded work makes no names)
        and the innermost barrier is translated fewer times: 3^d passes at depth d
        without the cut (an exact attempt, one fixed-point round, the final round),
        81 -> 48 at depth 4."""
        passes = {}
        for skip in (False, True):
            seen = []
            named_bar = nbar._Nb.named_bar

            def spy(tr, i, mn, seen=seen, named_bar=named_bar):
                seen.append(i.line)
                return named_bar(tr, i, mn)

            with mock.patch.object(nbar, "_SKIP_DISCARDED", skip):
                with mock.patch.object(nbar._Nb, "named_bar", spy):
                    nest = facts(_nest(4))
                got = [nest, facts(NEST_NAMES)]
            for f in got:
                self.ok(f)
            passes[skip] = (len(seen), [doc(f) for f in got])
        self.assertEqual(passes[False][0], 81)
        self.assertEqual(passes[True][0], 48)
        self.assertEqual(passes[False][1], passes[True][1])  # the same KIRs
        names = [s.get("var") for s in _stmts(passes[True][1][1]["roles"][0]["body"])
                 if s["op"] in ("let", "for")]  # fmt: skip
        # the exact loop's variable in the nest, then the slots of the loop after it: the
        # first names of the role (the discarded rounds and attempts before them made
        # none, interp.Translator.restore)
        self.assertEqual(names[:3], ["i1", "c2", "go3"])


# The innermost barrier of NEST_NAMES is in an exact counted loop (a KIR `for`), and an
# exact loop on the parameter n follows the nest (`while` with its slots): both make
# fresh names, the first ones in the rounds the cut skips.
NEST_NAMES = """
    ld.param.u64 %rd1, [k_param_0];
    ld.global.u32 %r1, [%rd1];
    mov.u32 %r10, 0;
$L0:
    mov.u32 %r11, 0;
$L1:
    mov.u32 %r20, 0;
$E0:
    bar.sync 1, 128;
    add.s32 %r20, %r20, 1;
    setp.lt.s32 %p5, %r20, 4;
    @%p5 bra $E0;
    add.s32 %r11, %r11, 1;
    setp.lt.s32 %p2, %r11, %r1;
    @%p2 bra $L1;
    add.s32 %r10, %r10, 1;
    setp.lt.s32 %p1, %r10, %r1;
    @%p1 bra $L0;
    ld.param.u32 %r30, [k_param_1];
    mov.u32 %r31, 0;
$E1:
    bar.sync 2, 128;
    add.s32 %r31, %r31, 1;
    setp.lt.s32 %p6, %r31, %r30;
    @%p6 bra $E1;
    ret;"""


class CaptureTest(unittest.TestCase):
    """The warp-specialize captures in the barrier pass (nbar.py module doc; interp.py's
    rules): CAPTURED's warp 6 syncs barrier 2 as many times as the capture it reads."""

    @staticmethod
    def bar2(f: "nbar.Facts") -> dict:
        (s,) = [s for s in f.sites if s["id"] == 2]
        return s

    def exact(self, f: "nbar.Facts", captured: int = 4) -> None:
        """f forwards `captured` capture bytes, warp 6's barrier in an exact KIR loop."""
        self.assertEqual(f.refusals, [])
        self.assertEqual(f.captured, captured)
        s = self.bar2(f)
        self.assertEqual((s["status"], s["rep"]), ("counted", False))
        (six,) = [r for r in f.roles if r["w0"] == 6]
        (loop,) = [x for x in _stmts(six["body"]) if x["op"] in ("for", "while")]
        self.assertEqual(
            [e["id"]["v"] for e in _stmts(loop["body"]) if e.get("ev") == "named_bar"],
            [2],
        )

    def repeated(self, f: "nbar.Facts") -> None:
        """f forwards no capture: warp 6's bound is shared-memory data, uniform over its
        role (a repeated region)."""
        self.assertEqual(f.refusals, [])
        self.assertEqual(f.captured, 0)
        s = self.bar2(f)
        self.assertEqual((s["status"], s["rep"]), ("counted", True))

    def test_exact_capture_bounds_an_exact_loop(self) -> None:
        f = facts(captured(), threads=256)
        self.exact(f)
        self.assertEqual(f.captures_why, "")
        self.assertIn("n", f.params)  # the bound n + 7 reads the parameter
        d = doc(f)
        self.assertEqual(kir.validate(d), [])
        self.assertEqual(d["nbar"]["captured"], 4)
        with mock.patch.object(nbar, "_captured", lambda *a: "off"):  # no captures
            g = facts(captured(), threads=256)
        self.repeated(g)
        self.assertNotIn("captured", doc(g)["nbar"])

    def test_metadata_capture_is_exact_uniform_data_is_not(self) -> None:
        body = captured(value="    ld.global.u32 %r40, [%rd1];\n")
        f = facts(body, threads=256, meta=["x"])
        self.exact(f)
        self.assertEqual(f.meta, {"x": 4})
        (six,) = [r for r in f.roles if r["w0"] == 6]
        self.assertTrue(any(n.get("e") == "load" for n in T._expr_nodes(six["body"])))
        # without recorded contents x[0] is uniform data (no value of the launch): the
        # capture is unknown and its read shared-memory data, never more
        self.repeated(facts(body, threads=256))

    def test_capture_overwritten_or_unknown(self) -> None:
        tma = ("    cp.async.bulk.tensor.2d.shared::cta.global.mbarrier::complete_tx::bytes "
               "[smem+1024], [%rd1, {%r20, %r20}], [smem+64];\n")  # fmt: skip
        for hooks in (
            # the default's store between its fork barriers, as the workers read
            {"between": "    st.shared.b32 [smem+32], %r20;\n"},
            # an mbarrier object at the capture's bytes (changed asynchronously)
            {"default": "    mbarrier.init.shared::cta.b64 [smem+32], 1;\n"},
            # a TMA load before the store (no box here: it may land on any byte later)
            {"early": tma},
            # a bulk copy whose transactions complete on an mbarrier object there
            {
                "early": "    cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes "
                "[smem+1024], [%rd1], 16, [smem+32];\n"
            },
            # an instruction the op table refuses that may write memory: any byte
            {"early": "    discard.global.L2 [%rd1], 128;\n"},
            # a read at an address that holds no capture
            {"read": "    ld.shared.b32 %r4, [smem+36];\n"},
        ):
            with self.subTest(hooks=hooks):
                self.repeated(facts(captured(**hooks), threads=256))
        # an mbarrier object elsewhere leaves it
        self.exact(facts(captured(default="    mbarrier.init.shared::cta.b64 [smem+64], 1;\n"),
                         threads=256))  # fmt: skip

    def test_reads_leave_the_captures(self) -> None:
        # warp 7, before its second fork barrier, reads shared memory with instructions the
        # op table lacks (ld.shared::cluster) or refuses (a try_wait outside the wait idiom)
        for late in (
            "    ld.shared::cluster.u32 %r90, [%r30+32];\n",
            "    mbarrier.try_wait.parity.shared::cta.b64 %p30, [smem+32], 0;\n",
        ):
            with self.subTest(late=late):
                self.exact(facts(captured(late=late), threads=256))

    def test_writes_after_the_second_fork_barrier(self) -> None:
        # the default refreshing the slot after its second fork barrier, and warp 7
        # writing it after its own, follow every worker's read: the capture stays
        st = "    st.shared.b32 [smem+32], %r1;\n"
        for hooks in (
            {"after": st},
            {"w7": f"    barrier.sync 1;\n{st}    bra.uni $RET;\n"},
        ):
            with self.subTest(hooks=hooks):
                self.exact(facts(captured(**hooks), threads=256))
        # another CTA's write into it (st.async to a mapa address) is ordered by no
        # barrier of this CTA, also after warp 7's second fork barrier: translated again
        remote = ("    barrier.sync 1;\n    add.s32 %r90, %r30, 32;\n"
                  "    mapa.shared::cluster.u32 %r91, %r90, 1;\n    add.s32 %r92, %r30, 64;\n"
                  "    mapa.shared::cluster.u32 %r93, %r92, 1;\n"
                  "    st.async.shared::cluster.mbarrier::complete_tx::bytes.b32 [%r91], %r1, "
                  "[%r93];\n    bra.uni $RET;\n")  # fmt: skip
        f = facts(captured(w7=remote), threads=256, cluster=2)
        self.repeated(f)
        self.assertIn("may overwrite a warp-specialize capture", f.captures_why)
        # (elsewhere it leaves the capture)
        elsewhere = remote.replace("%r90, %r30, 32", "%r90, %r30, 128")
        self.exact(facts(captured(w7=elsewhere), threads=256, cluster=2))

    def test_worker_writes_a_capture_slot(self) -> None:
        # warp 6 writes the slot before it reads it: no capture, its read is shared-memory
        # data (warp 7 writing it after warp 6 read it: test_conflict_...)
        read = "    st.shared.b32 [smem+32], %r1;\n    ld.shared.b32 %r4, [smem+32];\n"
        self.repeated(facts(captured(read=read), threads=256))

    def test_conditional_capture_store(self) -> None:
        # the default stores n + 7 over 5 only where x[1] is 0: in an arm of a branch on a
        # strong load (data), or of a repeated region around a barrier of the default
        # (uniform data): either value, no capture
        for load, bar in (
            ("ld.volatile.global", ""),
            ("ld.global", "    bar.sync 3, 128;\n"),
        ):
            store = (f"    st.shared.b32 [smem+32], 5;\n    {load}.u32 %r41, [%rd1+4];\n"
                     "    setp.ne.u32 %p20, %r41, 0;\n    @%p20 bra $SKIP;\n"
                     f"{bar}    st.shared.b32 [smem+32], %r40;\n$SKIP:\n")  # fmt: skip
            with self.subTest(load=load):
                self.repeated(facts(captured(store=store), threads=256))

    def test_split_default_forwards_no_capture(self) -> None:
        # warps 0-1 alone sync barrier 3 before the store: the default is split by warps
        split = ("    setp.lt.u32 %p21, %r3, 2;\n    @!%p21 bra $J;\n    bar.sync 3, 64;\n"
                 "$J:\n")  # fmt: skip
        f = facts(captured(early=split), threads=256)
        self.assertIn("default:w0-1", [r["name"] for r in f.roles])
        self.repeated(f)

    def test_capture_read_per_lane(self) -> None:
        read = ("    and.b32 %r5, %r1, 31;\n    shl.b32 %r6, %r5, 2;\n"
                "    add.s32 %r7, %r30, %r6;\n    ld.shared.b32 %r4, [%r7+32];\n")  # fmt: skip
        f = facts(captured(read=read), threads=256)
        self.assertEqual(f.captured, 0)
        s = self.bar2(f)
        self.assertEqual(
            (s["status"], s["kind"], s["certain"]), ("open", "loop", False)
        )

    def test_vector_read_of_a_capture_and_unknown_bytes(self) -> None:
        # warp 6 reads bytes 28-35: its bound %r4 (28-31) holds no capture, %r8 the
        # capture: %r4 is shared-memory data as any read (uniform: a repeated region)
        f = facts(captured(read="    ld.shared.v2.b32 {%r4, %r8}, [smem+28];\n"),
                  threads=256)  # fmt: skip
        self.assertEqual((f.refusals, f.captured), ([], 4))
        s = self.bar2(f)
        self.assertEqual((s["status"], s["rep"]), ("counted", True))

    def test_conflict_translates_again_without_captures(self) -> None:
        # warp 7 (translated after warp 6) writes the capture before its second fork
        # barrier: a store, a write of any byte (a refused instruction), each in either arm
        # of a branch on data whose arms both hold that barrier (each arm counts the fork
        # barriers from the If)
        writes = (
            "    st.shared.b32 [smem+32], %r1;\n",
            "    discard.global.L2 [%rd1], 128;\n",
        )
        for w in writes:
            for arms in ((w, ""), ("", w)):
                w7 = ("    ld.volatile.global.u32 %r42, [%rd1+12];\n"
                      "    setp.eq.u32 %p23, %r42, 0;\n    @%p23 bra $W7;\n"
                      f"{arms[0]}    barrier.sync 1;\n    bra.uni $RET;\n"
                      f"$W7:\n{arms[1]}    barrier.sync 1;\n    bra.uni $RET;\n")  # fmt: skip
                with self.subTest(write=w, arms=arms):
                    f = facts(captured(w7=w7), threads=256)
                    self.repeated(f)
                    self.assertIn(
                        "may overwrite a warp-specialize capture", f.captures_why
                    )
                    self.assertEqual(doc(f)["nbar"]["captures_why"], f.captures_why)

    def test_write_without_static_bounds(self) -> None:
        ring = ("    mov.b32 %r71, 0;\n    mov.b32 %r72, 0;\n$RING:\n"
                "    add.s32 %r73, %r30, %r72;\n"
                "    cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%r73], "
                "[%rd1], 16, [smem+64];\n    add.s32 %r72, %r72, 4096;\n"
                "    add.s32 %r71, %r71, 1;\n    setp.lt.s32 %p22, %r71, BOUND;\n"
                "    @%p22 bra $RING;\n")  # fmt: skip
        miss = "a shared write misses the warp-specialize captures [32, 36)"
        # in a loop on n (exact) the capture stays, under a KIR assume per landing
        f = facts(captured(late=ring.replace("BOUND", "%r20")), threads=256)
        self.exact(f)
        self.assertEqual(assumes(f), [miss])
        self.assertEqual(kir.validate(doc(f)), [])
        # per issuing thread (a lane's own offset) in a thread loop
        lanes = ring.replace("    add.s32 %r73, %r30, %r72;\n", "    and.b32 %r74, %r1, 31;\n"
                             "    shl.b32 %r75, %r74, 4;\n    add.s32 %r76, %r72, %r75;\n"
                             "    add.s32 %r73, %r30, %r76;\n")  # fmt: skip
        g = facts(captured(late=lanes.replace("BOUND", "%r20")), threads=256)
        self.exact(g)
        (t,) = [s for r in g.roles for s in _stmts(r["body"])
                if s["op"] == "for" and any(x["op"] == "assume" for x in s["body"])]  # fmt: skip
        self.assertEqual(t["ub"]["v"], 32)
        self.assertEqual(kir.validate(doc(g)), [])
        # a loop on data (translated by classes): no KIR expression reads its offset, so
        # the landing may touch the capture warp 6 read: translated again without captures
        h = facts(captured(late="    ld.global.u32 %r77, [%rd1+8];\n"
                           + ring.replace("BOUND", "%r77")), threads=256)  # fmt: skip
        self.repeated(h)
        self.assertIn("without static bounds", h.captures_why)
        self.assertEqual(assumes(h), [])
        # no capture reaches a worker: again without captures, which needs no assume
        k = facts(captured(late=ring.replace("BOUND", "%r20"),
                           read="    ld.shared.b32 %r4, [smem+36];\n"), threads=256)  # fmt: skip
        self.repeated(k)
        self.assertEqual((assumes(k), k.captures_why), ([], ""))

    def test_refusal_with_captures_translates_again(self) -> None:
        def refuse(tr, i):
            tr.fail(i, "a test refusal")

        with mock.patch.object(nbar._Nb, "_capture_load", refuse):
            f = facts(captured(), threads=256)
        self.repeated(f)
        self.assertIn("refused with them", f.captures_why)
        self.assertIn("a test refusal", f.captures_why)


class CarriedSymbolTest(unittest.TestCase):
    """A register an exact loop carries whose value holds a class symbol (nbar.py module
    doc, carried_symbol): CARRY's %r50."""

    @staticmethod
    def bar(f: "nbar.Facts", i: int = 2) -> dict:
        (s,) = [s for s in f.sites if s["id"] == i]
        return s

    def exact(self, f: "nbar.Facts") -> None:
        """Barrier 2 is counted in a KIR loop, which reads no symbol."""
        self.assertEqual(f.refusals, [])
        d = doc(f)
        self.assertEqual(kir.validate(d), [])
        self.assertEqual(
            (self.bar(f)["status"], self.bar(f)["rep"]), ("counted", False)
        )
        (loop,) = [x for r in f.roles for x in _stmts(r["body"])
                   if x["op"] in ("for", "while")]  # fmt: skip
        self.assertEqual(
            [e["id"]["v"] for e in _stmts(loop["body"]) if e.get("ev") == "named_bar"],
            [2],
        )
        self.assertNotIn("nb~", json.dumps(d))

    def repeated(self, f: "nbar.Facts") -> None:
        """The loop is translated by classes (an nb_rep region), as before."""
        self.assertEqual(f.refusals, [])
        self.assertEqual((self.bar(f)["status"], self.bar(f)["rep"]), ("counted", True))

    def test_symbol_carried_by_an_exact_loop(self) -> None:
        self.exact(facts(carry()))
        # a register whose slot would take a class symbol at a back edge (entry 0, plus a
        # shared load at a uniform address each trip)
        self.exact(facts(carry(entry="    mov.u32 %r50, 0;\n",
                               step="    ld.shared.b32 %r52, [smem+8];\n"
                                    "    add.s32 %r50, %r50, %r52;\n")))  # fmt: skip
        with mock.patch.object(nbar._Nb, "carried_symbol", lambda *a: False):
            self.repeated(facts(carry()))  # (before: the loop by classes)

    def test_symbol_that_decides_falls_back(self) -> None:
        # a barrier decided by an exact value computed from it, the loop's exit on it, or
        # a use after the loop: the loop is translated by classes
        decide = ("    setp.eq.u32 %p14, %r50, 4096;\n    @%p14 bra $SKIP;\n"
                  "    bar.sync 3, 128;\n$SKIP:\n")  # fmt: skip
        under = "    setp.eq.u32 %p14, %r50, 4096;\n    @%p14 bar.sync 3, 128;\n"
        leave = ("    setp.eq.u32 %p14, %r50, 4096;\n    @%p14 bra $END;\n")  # fmt: skip
        # (an inner loop holding barrier 3 that it leaves on the symbol: by classes too)
        inner = ("    mov.u32 %r80, 0;\n$INNER:\n    bar.sync 3, 128;\n"
                 "    add.s32 %r80, %r80, 1;\n    setp.lt.u32 %p15, %r80, %r50;\n"
                 "    @%p15 bra $INNER;\n")  # fmt: skip
        for hooks in ({"body": decide}, {"body": under}, {"body": leave}, {"body": inner},
                      {"after": "    st.shared.b32 [%r50], %r1;\n"}):  # fmt: skip
            with self.subTest(hooks=hooks):
                self.repeated(facts(carry(**hooks)))

    def test_symbol_no_longer_one_value_is_data(self) -> None:
        # a step that differs between the threads: %r50 is carried as data from then on,
        # so a load through it is data that may differ, and barrier 3 under it an nb_open
        body = ("    ld.shared.b32 %r60, [%r50];\n    setp.eq.u32 %p14, %r60, 0;\n"
                "    @%p14 bra $SKIP;\n    bar.sync 3, 128;\n$SKIP:\n")  # fmt: skip
        f = facts(carry(body=body, step="    add.s32 %r50, %r50, %r1;\n"))
        self.assertEqual(f.refusals, [])
        self.assertEqual(self.bar(f, 3)["status"], "open")
        self.assertEqual(
            (self.bar(f)["status"], self.bar(f)["rep"]), ("counted", False)
        )

    def test_symbol_one_value_over_the_role_before_splitting(self) -> None:
        """A carried symbol is one value over the role before warp splitting too (sym_ou)
        where its entry value is and every back edge leaves it so: the parts of a split
        role then share the keys of the regions it reaches (_sign), as a class loop's
        symbols. A step that differs between the warps of that role (the warp index, one
        value in a part of one warp) makes it not `ou`: the loop is translated again."""
        seen: list[tuple[int, bool]] = []
        orig = nbar._Nb.carried_data

        def spy(tr: "nbar._Nb", r: str, v: object, kind: object) -> object:
            out = orig(tr, r, v, kind)
            if kind == "sym" and isinstance(out, tuple):
                seen.append((tr.w0, out[2] in tr.ctx["sym_ou"]))
            return out

        with mock.patch.object(nbar._Nb, "carried_data", spy):
            self.exact(facts(carry()))
        self.assertTrue(seen and all(ou for _w, ou in seen), seen)
        # the role split at warp 0 (barrier 4 of warp 0 alone), the step the warp index
        split = ("    shr.u32 %r4, %r1, 5;\n    setp.eq.u32 %p20, %r4, 0;\n"
                 "    @!%p20 bra $S;\n    bar.sync 4, 32;\n$S:\n")  # fmt: skip
        # (an entry at a per-warp address: one value in warp 0's part, not over the role)
        warp = ("    shr.u32 %r4, %r1, 5;\n    shl.b32 %r61, %r4, 2;\n"
                "    add.s32 %r62, %r30, %r61;\n    ld.shared.b32 %r50, [%r62];\n")  # fmt: skip
        for entry, step, want in ((_CARRY["entry"], "", True),
                                  (_CARRY["entry"], "    add.s32 %r50, %r50, %r4;\n", False),
                                  (warp, "", False)):  # fmt: skip
            seen.clear()
            with (
                self.subTest(entry=entry, step=step),
                mock.patch.object(nbar._Nb, "carried_data", spy),
            ):
                f = facts(carry(entry=entry, body=split + _CARRY["body"],
                                step=step + _CARRY["step"]))  # fmt: skip
                self.assertEqual(f.refusals, [])
                last = {}
                for w0, ou in seen:
                    last[w0] = ou
                self.assertEqual(last.get(0), want, seen)


class WitnessTest(unittest.TestCase):
    """The witness pass (frontend/ptx/nbwit.py, KIR change 23)."""

    def test_take_decides_the_repeated_region(self) -> None:
        f = facts(FLAG)
        self.assertEqual(f.refusals, [])
        (s,) = sites(f, "open")
        self.assertEqual((s["kind"], s["certain"], s["rep"]), ("lane", False, True))
        self.assertGreater(f.rep_blocked, 0)
        w = f.witness
        assert w is not None
        self.assertEqual(w.sync, {"x": 32})
        (o,) = sites(w, "open")
        self.assertEqual((o["kind"], o["certain"], o["rep"]), ("lane", True, False))
        (sig,) = events(w, "gsig")
        (take,) = events(w, "gtake")
        self.assertEqual((sig["tensor"], sig["value"]["v"]), ("x", 1))
        self.assertEqual((take["tensor"], take["w"]), ("x", 32))
        self.assertEqual(events(w, "nb_rep"), [])
        self.assertFalse(w.claims)
        k = witness_doc(f)
        self.assertEqual(kir.validate(k), [])
        self.assertIs(k["nbar"]["witness"], True)
        self.assertNotIn("representative", k)
        self.assertNotIn("witness_why", doc(f)["nbar"])

    def test_claimed_ticket(self) -> None:
        f = facts(CLAIM)
        w = f.witness
        assert w is not None
        (claim,) = events(w, "gclaim")
        self.assertEqual((claim["tensor"], claim["index"]["v"], claim["value"]["v"]),
                         ("x", 0, 1))  # fmt: skip
        self.assertEqual(len(events(w, "gsig")), 1)
        self.assertEqual(len(events(w, "gtake")), 1)
        self.assertTrue(w.claims)
        k = witness_doc(f)
        self.assertEqual(kir.validate(k), [])
        self.assertEqual(k["representative"], ["claims"])

    def test_no_witness_without_a_repeated_region(self) -> None:
        f = facts("""
    ld.param.u64 %rd1, [k_param_0];
    ld.acquire.gpu.global.u32 %r1, [%rd1];
    mov.u32 %r2, 0;
$LOOP:
    bar.sync 1, 128;
    add.s32 %r2, %r2, 1;
    setp.lt.s32 %p2, %r2, %r1;
    @%p2 bra $LOOP;
    ret;""")
        self.assertEqual((f.rep_blocked, f.witness, f.witness_why), (0, None, ""))

    def test_test_of_another_load_has_no_take(self) -> None:
        f = facts(FLAG.replace(
            "    setp.ge.s32 %p1, %r1, 1;\n",
            "    ld.global.u32 %r5, [%rd1+4];\n    setp.ge.s32 %p1, %r1, %r5;\n"))  # fmt: skip
        self.assertIsNone(f.witness)
        self.assertEqual(f.witness_why, "the witness run reaches no certain nb_open")
        self.assertEqual(doc(f)["nbar"]["witness_why"], f.witness_why)

    def test_unfixed_write_is_dirty(self) -> None:
        f = facts(FLAG.replace("    @%p9 bra $SPIN;\n", "    red.global.add.u32 [%rd1+8], 1;\n"
                                                          "    @%p9 bra $SPIN;\n"))  # fmt: skip
        w = f.witness
        assert w is not None
        first = w.roles[0]["body"][0]
        self.assertEqual((first["ev"], first["tensor"], first["index"]["v"]),
                         ("gdirty", "x", 2))  # fmt: skip
        self.assertEqual(kir.validate(witness_doc(f)), [])

    def test_write_of_several_words_is_dirty_per_word(self) -> None:
        f = facts(FLAG.replace("    @%p9 bra $SPIN;\n", "    st.global.v2.b32 [%rd1+8], {%r9, %r9};\n"
                                                          "    @%p9 bra $SPIN;\n"))  # fmt: skip
        w = f.witness
        assert w is not None
        dirty = [e for e in w.roles[0]["body"] if e.get("ev") == "gdirty"]
        self.assertEqual([e["index"] for e in dirty],
                         [{"e": "const", "w": 64, "v": 2}, {"e": "const", "w": 64, "v": 3}])  # fmt: skip

    def test_threads_storing_different_values_or_words_store_no_one_value(self) -> None:
        values = FLAG.replace("    @%p9 bra $SPIN;\n",
                              "    st.relaxed.gpu.global.b32 [%rd1+8], %r9;\n    @%p9 bra $SPIN;\n")  # fmt: skip
        words = FLAG.replace(
            "    @%p9 bra $SPIN;\n",
            """    mul.wide.u32 %rd5, %r9, 4;
    add.s64 %rd6, %rd1, %rd5;
    st.relaxed.gpu.global.b32 [%rd6+64], %r9;
    @%p9 bra $SPIN;
""",
        )
        for body, unseen in ((values, {}), (words, {"x": 1})):
            w = facts(body).witness
            assert w is not None
            self.assertEqual([e["value"]["v"] for e in events(w, "gsig")], [1])
            self.assertEqual(w.unseen, unseen)
        w = facts(values).witness
        assert w is not None
        dirty = events(w, "gdirty")
        self.assertEqual([e["index"] for e in dirty], [{"e": "const", "w": 64, "v": 2}])

    def test_take_reaches_the_workers_through_a_capture(self) -> None:
        f = facts(CAPTURE, threads=256)
        self.assertEqual(f.refusals, [])
        w = f.witness
        assert w is not None
        takes = {r["w0"]: [e for e in _stmts(r["body"]) if e.get("ev") == "gtake"]
                 for r in w.roles}  # fmt: skip
        six = next(r["name"] for r in w.roles if r["w0"] == 6)
        self.assertEqual(len(takes[0]), 1)  # the default's
        self.assertEqual(len(takes[6]), 1)  # warp 6's: the capture's take replayed
        self.assertEqual(takes[6][0]["index"], takes[0][0]["index"])
        (o,) = sites(w, "open")
        self.assertEqual((o["role"], o["kind"], o["certain"]), (six, "lane", True))
        forks = [e for e in events(w, "named_bar") if e.get("all")]
        self.assertEqual(sorted({e["id"]["v"] for e in forks}), [1])
        self.assertEqual(kir.validate(witness_doc(f)), [])

    def test_capture_rules_in_the_witness_pass(self) -> None:
        # the default's capture store in an arm of a branch on data may not run: warp 6
        # replays no take, so its branch on the value is data and its nb_open not certain
        arm = ("    ld.volatile.global.u32 %r51, [%rd1+4];\n    setp.ne.u32 %p27, %r51, 0;\n"
               "    @%p27 bra $NOST;\n    st.shared.b32 [smem+32], %r50;\n$NOST:\n")  # fmt: skip
        f = facts(
            CAPTURE.replace("    st.shared.b32 [smem+32], %r50;\n", arm), threads=256
        )
        self.assertEqual((f.witness, f.witness_why),
                         (None, "the witness run reaches no certain nb_open"))  # fmt: skip
        # warp 7's bulk copies at offsets without static bounds before its second fork
        # barrier: the take stays, under the KIR assume that they miss the capture
        ring = ("    ld.param.b32 %r20, [k_param_1];\n    mov.u32 %r30, smem;\n"
                "    mov.b32 %r71, 0;\n    mov.b32 %r72, 0;\n$RING:\n"
                "    add.s32 %r73, %r30, %r72;\n"
                "    cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%r73], "
                "[%rd1], 16, [smem+64];\n    add.s32 %r72, %r72, 4096;\n"
                "    add.s32 %r71, %r71, 1;\n    setp.lt.s32 %p22, %r71, %r20;\n"
                "    @%p22 bra $RING;\n")  # fmt: skip
        w = facts(CAPTURE.replace("    @!%p2 bra $L2;\n", "    @!%p2 bra $L2;\n" + ring),
                  threads=256).witness  # fmt: skip
        assert w is not None
        self.assertEqual(
            assumes(w), ["a shared write misses the warp-specialize captures [32, 36)"]
        )
        self.assertEqual(sites(w, "open")[0]["certain"], True)

    def test_data_exit_of_an_exact_loop(self) -> None:
        guarded = facts(EXIT).witness
        assert guarded is not None
        (msg,) = assumes(guarded)
        self.assertIn("may leave its loop", msg)
        self.assertEqual(sites(guarded, "open")[0]["certain"], True)
        unguarded = facts(EXIT_UNGUARDED).witness  # every CTA would stop: a class loop
        assert unguarded is not None
        self.assertEqual(assumes(unguarded), [])
        self.assertEqual(sites(unguarded, "open")[0]["certain"], True)
        self.assertEqual(kir.validate(witness_doc(facts(EXIT))), [])

    def test_and_with_a_constant_operand(self) -> None:
        decided = facts(
            PARTIAL.replace("OP", "lt")
        ).witness  # a & d with a false: false
        assert decided is not None
        self.assertEqual(
            sorted(e["value"]["v"] for e in events(decided, "gsig")), [1, 3]
        )
        self.assertEqual(assumes(decided), [])
        cut = facts(
            PARTIAL.replace("OP", "ge")
        ).witness  # a true: d decides, the role stops
        assert cut is not None
        self.assertEqual([e["value"]["v"] for e in events(cut, "gsig")], [1])
        (msg,) = assumes(cut)
        self.assertIn("where its fixed operand does not decide it", msg)

    def test_write_of_part_of_a_word_refuses_the_witness(self) -> None:
        f = facts(FLAG.replace("    @%p9 bra $SPIN;\n", "    mov.u16 %rs1, 1;\n"
                                                          "    st.global.b8 [%rd1+9], %rs1;\n"
                                                          "    @%p9 bra $SPIN;\n"))  # fmt: skip
        self.assertIsNone(f.witness)
        self.assertIn("the witness pass cannot map to its words", f.witness_why)
        self.assertEqual(f.refusals, [])

    def test_and_with_data_decides_where_its_fixed_operand_does(self) -> None:
        f = facts(
            FLAG.replace(
                "    @%p9 bra $SPIN;\n",
                """    @%p9 bra $SPIN;
    ld.param.u32 %r20, [k_param_1];
    ld.acquire.gpu.global.u32 %r21, [%rd1+8];
    setp.gt.s32 %p20, %r20, 0;
    setp.gt.s32 %p21, %r21, 0;
    and.pred %p22, %p20, %p21;
    @%p22 bra $SPIN;
""",
            )
        )
        w = f.witness
        assert w is not None
        (cut,) = [
            x for r in w.roles for x in _stmts(r["body"]) if x.get("op") == "assume"
        ]
        self.assertIn("the witness run does not fix the branch at PTX line", cut["msg"])
        self.assertEqual(len(events(w, "gsig")), 1)
        self.assertEqual(kir.validate(witness_doc(f)), [])

    def test_merge_of_data_binds_an_unknown_value(self) -> None:
        f = facts(
            FLAG.replace(
                "    @%p9 bra $SPIN;\n",
                """    @%p9 bra $SPIN;
    ld.param.u32 %r20, [k_param_1];
    setp.gt.s32 %p20, %r20, 0;
    mov.u32 %r22, 1;
    @%p20 bra $J;
    ld.acquire.gpu.global.u32 %r22, [%rd1+8];
$J:
    st.relaxed.gpu.global.b32 [%rd1+12], %r22;
""",
            )
        )
        w = f.witness
        assert w is not None
        (u,) = events(w, "unknown")
        self.assertEqual(u["w"], 32)
        self.assertEqual(len(events(w, "gsig")), 2)
        self.assertEqual(kir.validate(witness_doc(f)), [])


def _nest(depth: int) -> str:
    """depth loops, each counting to the value read from x, around one bar.sync."""
    out = "    ld.param.u64 %rd1, [k_param_0];\n    ld.global.u32 %r1, [%rd1];\n"
    for k in range(depth):
        out += f"    mov.u32 %r{10 + k}, 0;\n$L{k}:\n"
    out += "    bar.sync 1, 128;\n"
    for k in reversed(range(depth)):
        out += (f"    add.s32 %r{10 + k}, %r{10 + k}, 1;\n"
                f"    setp.lt.s32 %p{k + 1}, %r{10 + k}, %r1;\n    @%p{k + 1} bra $L{k};\n")  # fmt: skip
    return out + "    ret;"


def _keys(f: "nbar.Facts") -> dict:
    """role -> the keys of its nb_rep begin events (the ones Lean reads), in order."""
    return {r["name"]: [e["key"] for e in _stmts(r["body"])
                        if e.get("ev") == "nb_rep" and e["begin"]]
            for r in f.roles}  # fmt: skip


def _stmts(stmts: Iterable[dict]) -> Iterator[dict]:
    for s in stmts:
        yield s
        for k in ("then", "else", "body"):
            yield from _stmts(s.get(k, []))


if __name__ == "__main__":
    unittest.main()
