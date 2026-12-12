# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Tests of the warp-specialize captures (frontend/ptx/interp.py, frontend_ptx.md
"Threads and roles") against every kind of shared-memory write, through translate().

    python3 -I tests/ptx/test_captures.py      (or the buck target :test_captures)

A Triton direct dispatch (8 warps: the default 0-3, partition0 = warp 6, partition1 =
warp 7, padding 4-5): the default stores `n + 7` at global_smem+32 before its first fork
barrier, partition0 reads it between its fork barriers and stores at x[capture], so the
capture forwarded translates and an unknown one is Data that reaches an address. Each
write kind over the capture's bytes: by the default before its capture store (an
asynchronous write may land after it), between the store and its first fork barrier
(the capture becomes unknown), and by partition1 before its second fork barrier after
partition0 read it (refused); a write elsewhere leaves the capture alone. Kinds: a TMA
landing, a cp.async and a bulk copy, a generic store through cvta.shared (the direct
dispatch does not refuse it) or a data address (any byte), atom/red.shared, stmatrix, tcgen05.alloc's address slot, an
st.async landing, a red.shared::cluster or a shared::cluster bulk reduce from the other CTA of a cluster (after
the writer's second fork barrier: no barrier of this CTA orders it), a CLC response, mbarrier objects (their arrays, after
every role). A footprint through a ring-buffer index (x % k as LLVM writes it) is bounded,
unless the arithmetic may wrap at its width; one through a strength-reduced loop-carried
offset keeps the capture under a KIR assume; one under elect.sync covers every lane that
may be elected; a TMA landing through a packed sub-byte descriptor may touch any byte.
Each arm of an if (on a uniform value or per warp) counts the default's fork barriers
from the If. A P1 pass that splits the default at a thread-0 arrive: its parts forward a
capture they store alike, also after an earlier part's write at a loop-carried offset
(assumed to miss it), but not one they store differently; the abandoned translation of the
whole leaves no capture state behind. The op table's shared-memory writers are all covered: each has a kind of
interp.SHARED_WRITERS and reaches a capture hook and the shared-memory exchanges
(xchg.py) through the dispatch of its class and a P1-2 rule (bulk.py). A pointer captured
as two 32-bit halves (AddressHalves: the high half an address's bits, interp.AddrBits) is
the pointer again where the worker puts the halves together (expr.unsplit), a TMA
descriptor's address the default wrote in its prologue too; halves that do not make the
address stay data, and the high half is a capture like any other for the writes over it.
The default's exchange through shared memory is refused where partition1's TMA or bulk copy
lands on its bytes.
An inval of the default is `joined` (KIR change 44) after its second fork barrier when
partition1's arrive precedes its own second one, not when the arrive follows it or the inval
precedes the default's second; a second barrier 1 with a thread count is no fork barrier (the
dispatch is refused).
"""

import re
import sys
import unittest
from collections.abc import Iterable, Iterator
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import cast
from unittest import mock

if __package__ in (None, ""):
    sys.dont_write_bytecode = True
    _root = ModuleType("lkv_root")
    _root.__path__ = [str(Path(__file__).resolve().parents[2])]
    sys.modules["lkv_root"] = _root
    __package__ = "lkv_root.tests.ptx"  # noqa: A001

from ...frontend.ptx import (  # noqa: E402
    bulk,
    cluster,
    expr as E,
    interp,
    ops,
    tma as ptx_tma,
    translate as T,
    xchg,
)

SRC = "/src"
META = {"address": 0x10000, "host_dtype": 10, "elem_size": 2, "shape": [256, 128],
        "strides": [128, 1], "box": [64, 32], "swizzle": 3, "padding": 0}  # fmt: skip
# (kind, name, value): a host TMA descriptor (box 64 x 32 bf16: 4096 bytes), x, n
PARAMS = [("tmap", "desc_x", META), ("b32", "desc_x.shape.0", 256),
          ("b32", "desc_x.shape.1", 128), ("b64", "desc_x.stride.0", 128),
          ("b64", "desc_x.stride.1", 1), ("ptr", "x", 0x20000), ("b32", "n", 7)]  # fmt: skip
_DECL = {"tmap": ".param .align 64 .b8 k_param_{i}[128]",
         "ptr": ".param .u64 .ptr .global .align 1 k_param_{i}",
         "b32": ".param .b32 k_param_{i}", "b64": ".param .b64 k_param_{i}"}  # fmt: skip
_SIZE = {"tmap": 128, "ptr": 8, "b32": 4, "b64": 8}
_KIND = {"tmap": "tensormap", "ptr": "ptr", "b32": "scalar", "b64": "scalar"}

BODY = """
    mov.u32 %r1, %tid.x;
    shr.u32 %r2, %r1, 5;
    shfl.sync.idx.b32 %r3, %r2, 0, 31, -1;
    ld.param.u64 %rd1, [k_param_5];
    ld.param.b32 %r20, [k_param_6];
    mov.b64 %rd5, k_param_0;
    cvta.param.u64 %rd6, %rd5;
    mov.u32 %r30, global_smem;
    cvt.u64.u32 %rd8, %r30;
    cvta.shared.u64 %rd9, %rd8;
    setp.lt.u32 %p1, %r3, 4;
    @!%p1 bra $HDR;
    setp.eq.u32 %p5, %r1, 0;
    elect.sync %r31|%p6, -1;
    setp.eq.u32 %p7, %r3, 0;
    and.pred %p8, %p7, %p6;
    @%p5 mbarrier.init.shared::cta.b64 [%r30+64], 1;
{early}    add.s32 %r40, %r20, 7;
    st.shared.b32 [global_smem+32], %r40;
{default}    barrier.sync 1;
    barrier.sync 1;
    @%p5 st.global.b32 [%rd1], %r1;
    bra.uni $RET;
$HDR:
    barrier.sync 1;
    setp.gt.u32 %p2, %r3, 6;
    @!%p2 bra $L2;
    setmaxnreg.dec.sync.aligned.u32 24;
    elect.sync %r32|%p9, -1;
    setp.eq.u32 %p10, %r1, 224;
{late}    barrier.sync 1;
{after}    st.global.b32 [%rd1+4], %r3;
    bra.uni $RET;
$L2:
    setp.eq.b32 %p3, %r3, 6;
    @!%p3 bra $PAD;
    setmaxnreg.dec.sync.aligned.u32 24;
    ld.shared.b32 %r4, [global_smem+32];
    barrier.sync 1;
    mul.wide.s32 %rd2, %r4, 4;
    add.s64 %rd3, %rd1, %rd2;
    setp.eq.u32 %p4, %r1, 192;
    @%p4 st.global.b32 [%rd3], %r3;
    bra.uni $RET;
$PAD:
    setmaxnreg.dec.sync.aligned.u32 24;
    barrier.sync 1;
$RET:
    ret;
"""


# per hook: the predicate of one thread (`{one}`) and of an elected lane (`{elect}`) there
_PREDS = {"early": ("%p5", "%p8"), "default": ("%p5", "%p8"), "late": ("%p10", "%p9"),
          "after": ("%p10", "%p9")}  # fmt: skip


def kernel(cluster: int, text: str, hooks: dict, params: list = PARAMS) -> str:
    decl = ", ".join(_DECL[k].format(i=i) for i, (k, _n, _v) in enumerate(params))
    body = text.format(**{h: hooks.get(h, "").replace("{one}", _PREDS[h][0]).replace(
        "{elect}", _PREDS[h][1]) for h in _PREDS})  # fmt: skip
    req = f".reqnctapercluster {cluster}, 1, 1\n" if cluster > 1 else ""
    return f"""
.version 9.3
.target sm_100a
.address_size 64
.extern .shared .align 1024 .b8 global_smem[];
.visible .entry k({decl})
.reqntid 256
{req}{{
    .reg .pred %p<32>;
    .reg .b32 %r<100>;
    .reg .b64 %rd<64>;
    .loc 1 1 0
{body}
}}
    .file 1 "{SRC}/k.py"
"""  # fmt: skip


def run(cluster: int = 1, text: str = BODY, p1=None, **hooks: str) -> "T.Facts":
    """The translation of the kernel; `p1`: in a P1 pass of those P1 specs."""
    return run_kernel(cluster, text, hooks, p1=p1)


def run_kernel(
    cluster: int, text: str, hooks: dict, params: list = PARAMS, p1: list | None = None
) -> "T.Facts":
    """The kernel of `text` with `hooks` and `params` translated (`p1`: a P1 pass of
    those specs); a parameter valued "scratch" is Triton's global scratch."""
    recs = [{"block": [256, 1, 1], "cluster": [cluster, 1, 1], "grid": [2, 1, 1],
             "params": []}]  # fmt: skip
    for i, (k, name, v) in enumerate(params):
        p = {"i": i, "ptx": f"k_param_{i}", "name": name, "kind": _KIND[k],
             "size": _SIZE[k], "value": v}  # fmt: skip
        if v == "scratch":
            p["value"], p["scratch"] = None, {"bytes": 1024, "align": 128}
        recs[0]["params"].append(p)
    table = T.param_table(recs, "ttgir", None, [])
    sizes = {"x": 4, "o": 2}
    tensors = {n: {"elem_bytes": sizes[n]} for _k, n, _v in params if n in sizes}
    pol = T.policy("ttgir", src_root=SRC, params=table, tensors=tensors,
                   **({"p1": p1} if p1 else {}))  # fmt: skip
    return T.translate(kernel(cluster, text, hooks, params), "k", recs, pol)


def _statements(stmts: Iterable[dict]) -> Iterator[dict]:
    for s in stmts:
        yield s
        for k in ("then", "else", "body"):
            yield from _statements(s.get(k, []))


def refusal(f: "T.Facts") -> str:
    return f.refusals[0]["msg"] if f.refusals else ""


def tma(at: int) -> str:
    return ("    @{elect} cp.async.bulk.tensor.2d.shared::cta.global.mbarrier::complete_tx::bytes "
            f"[global_smem+{at}], [%rd6, {{%r20, %r20}}], [global_smem+64];\n")  # fmt: skip


def reaches_a_hook(mn: str, cls: str, exchanges: bool = False) -> bool:
    """mn, an op-table row of class cls, reaches _capture_store or _capture_clobber at a
    shared address through the dispatch Translator.execute takes for its class (event:
    _capture_write, drop: _shared_drop); with `exchanges`, xchg.store, xchg.cp_async or
    xchg.clobber instead (event: xchg.event, drop: _shared_drop)."""
    hits = []
    smem = E.var("%s:global_smem", 32)
    tma_ = SimpleNamespace(staging_store=lambda *a: None, close_staging=lambda *a: None)
    mem = SimpleNamespace(address=lambda *a: smem, execute=lambda *a: None, tma=tma_)
    stub = SimpleNamespace(k=SimpleNamespace(mem=mem, captures={}, counters={}), uniform=lambda v: v,
                           copy_size=lambda *a: 16,
                           _footprint=lambda *a: ("global_smem", 0, 16),
                           _capture_clobber=lambda *a, **kw: hits.append(mn),
                           _capture_store=lambda *a: hits.append(mn),
                           _handoff_store=lambda *a: None, _tracked=lambda: True,
                           xs=SimpleNamespace() if exchanges else None)  # fmt: skip
    tr = cast(interp.Translator, stub)  # only the attributes the two dispatchers read
    stub._capture_write = lambda i, mn, **kw: interp.Translator._capture_write(
        tr, i, mn, **kw
    )
    stub._write_site = lambda i, mn: interp.Translator._write_site(tr, i, mn)
    i = SimpleNamespace(opcode=mn + ".b32", operands=(("mem", None),) * 3)
    logged = []
    with mock.patch.object(cluster, "_address", lambda *a: smem), \
            mock.patch.object(xchg, "store", lambda *a: logged.append(mn)), \
            mock.patch.object(xchg, "cp_async", lambda *a: logged.append(mn) or True), \
            mock.patch.object(xchg, "clobber", lambda *a, **kw: logged.append(mn)):  # fmt: skip
        if cls == "event":
            if exchanges:
                xchg.event(tr, i, mn)
            else:
                interp.Translator._capture_write(tr, i, mn)
        elif cls == "drop":
            interp.Translator._shared_drop(tr, i, mn)
    return bool(logged if exchanges else hits)


def reaches_p1_2(mn: str) -> bool:
    """mn, an op-table row, reaches a P1-2 rule of shared writes (bulk.py: _write,
    landing, fixed, _stmatrix) through bulk.execute."""
    hits = []
    smem = E.var("%s:global_smem", 32)
    stub = SimpleNamespace(k=SimpleNamespace(mem=SimpleNamespace(address=lambda *a: smem)),
                           copy_size=lambda *a: 16)  # fmt: skip
    i = SimpleNamespace(opcode=mn + ".b32",
                        operands=(("mem", None), ("mem", None), ("imm", 16)))  # fmt: skip

    def hit(*_a: object, **_kw: object) -> None:
        hits.append(mn)

    with mock.patch.multiple(bulk, _write=hit, landing=hit, fixed=hit, _stmatrix=hit):
        bulk.execute(bulk.State(), cast(interp.Translator, stub), i, mn)
    return bool(hits)


# The default's capture store and fork barriers, a thread-0 arrive of the default (a P1
# pass splits the default there: tmem.P1.issued), a ring of bulk copies into shared memory
# at a loop-carried offset (no static bounds: under a KIR assume), and partition1's bulk copy
# after its second fork barrier (the P1-3 pass applies, the captures unchanged)
CAPTURE = "    st.shared.b32 [global_smem+32], %r40;\n"
FORKS = "{default}    barrier.sync 1;\n    barrier.sync 1;\n"
ARRIVE = "    @%p5 mbarrier.arrive.shared::cta.b64 _, [%r30+64];\n"
LATE_BULK = ("    @{elect} cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes "
             "[global_smem+1024], [%rd1], 16, [global_smem+64];\n")  # fmt: skip


def ring(pred: str) -> str:
    return ("    mov.b32 %r70, 0;\n    mov.b32 %r71, 0;\n$RING:\n    add.s32 %r72, %r30, %r71;\n"
            f"    @{pred} cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes "
            "[%r72], [%rd1], 16, [global_smem+64];\n"
            "    add.s32 %r71, %r71, 4096;\n    add.s32 %r70, %r70, 1;\n"
            "    setp.lt.s32 %p11, %r70, %r20;\n    @%p11 bra $RING;\n")  # fmt: skip


UNKNOWN = "reaches"  # the capture is Data: partition0's store address
OVERWRITE = "may overwrite a warp-specialize capture"


class Captures(unittest.TestCase):
    def check(
        self,
        write: str,
        overlaps: bool = True,
        asynchronous: bool = False,
        hooks: tuple[str, ...] | None = None,
    ) -> None:
        """The write `write` at each hook: refused / Data where it overlaps, else no
        refusal (the capture forwarded); a synchronous write before the capture store
        is overwritten by it."""
        for hook in hooks or ("early", "default", "late"):
            f = run(1, **{hook: write})
            hit = overlaps and (asynchronous or hook != "early")
            want = (
                "" if not hit else OVERWRITE if hook in ("late", "after") else UNKNOWN
            )
            if want:
                self.assertIn(want, refusal(f), (hook, write))
            else:
                self.assertEqual(f.refusals, [], (hook, write))

    def test_forwarded(self) -> None:
        f = run()
        self.assertEqual(f.refusals, [])
        self.assertEqual(
            [r["name"] for r in f.roles], ["default", "partition0", "partition1"]
        )

    def test_vector_capture_with_an_unknown_element(self) -> None:
        # A vector capture store one of whose elements is no value of the
        # launch (here a shared read): its other element is still a capture, forwarded;
        # a worker's read of the unknown element is Data (here an address: refused)
        text = BODY.replace(
            "    st.shared.b32 [global_smem+32], %r40;\n",
            "    ld.shared.b32 %r41, [global_smem+128];\n"
            "    st.shared.v2.b32 [global_smem+32], {{%r40, %r41}};\n",  # (a format)
        )
        self.assertNotEqual(text, BODY)
        f = run(1, text)
        self.assertEqual(f.refusals, [])
        f = run(1, text.replace("ld.shared.b32 %r4, [global_smem+32];",
                                "ld.shared.b32 %r4, [global_smem+36];"))  # fmt: skip
        self.assertIn("reaches", refusal(f))

    def test_tma_landing(self) -> None:
        # box 64 x 32 bf16 = 4096 bytes from the destination: [0, 4096) holds the capture
        self.check(tma(0), asynchronous=True)
        self.check(tma(1024), overlaps=False)

    def test_packed_tma_landing(self) -> None:
        # a packed sub-byte format's shared-memory copy may be wider than its packed bytes
        # (16U4_ALIGN16B, 16U6_ALIGN16B): such a landing reports no byte count, so it may
        # touch every capture; a plain one reports its box (16 x 64 bytes)
        class Stop(Exception):
            pass

        got: list[int | None] = []

        def landing(i: object, a: object, nbytes: int | None, remote: bool) -> None:
            got.append(nbytes)
            raise Stop

        cases = {None: 1024, "16U4_ALIGN16B": None, "16U4_ALIGN8B": None}
        for packed, want in cases.items():
            got.clear()
            d = ptx_tma.Desc("t", "host", "q", 1, [16, 64], packed=packed)
            tm = SimpleNamespace(_coords=lambda *a: [])
            tr = SimpleNamespace(capture_landing=landing)
            i = SimpleNamespace(operands=(None, None, None))
            with (
                mock.patch.object(cluster, "load_slot", lambda *a: (None, None, {})),
                mock.patch.object(cluster, "_address", lambda *a: None),
                self.assertRaises(Stop),
            ):
                ptx_tma.Tma._load_through(
                    cast(ptx_tma.Tma, tm), cast(interp.Translator, tr), i, d
                )
            self.assertEqual(got, [want], packed)

    def test_cp_async_and_bulk(self) -> None:
        cp = "    @{one} cp.async.ca.shared.global [global_smem+AT], [%rd1], 4;\n"
        self.check(cp.replace("AT", "32"), asynchronous=True)
        self.check(cp.replace("AT", "36"), overlaps=False)
        bulk = ("    @{elect} cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes "
                "[global_smem+AT], [%rd1], 16, [global_smem+64];\n")  # fmt: skip
        self.check(bulk.replace("AT", "24"), asynchronous=True)  # [24, 40)
        self.check(bulk.replace("AT", "16"), overlaps=False)  # [16, 32)
        self.check(bulk.replace("AT", "128"), overlaps=False)

    def test_generic_store_in_a_direct_dispatch(self) -> None:
        self.check("    @{one} st.u32 [%rd9+32], %r1;\n")
        self.check("    @{one} st.u32 [%rd9+256], %r1;\n", overlaps=False)
        self.check("    @{one} atom.add.u32 %r60, [%rd9+34], 1;\n")

    def test_generic_store_through_data(self) -> None:
        # a generic store whose address is data may write any shared byte: refused once a
        # worker read a capture, whatever the memory model does with the access itself
        w = "    ld.shared.u64 %rd30, [global_smem+512];\n    @{one} st.u32 [%rd30], %r1;\n"
        self.assertIn(OVERWRITE, refusal(run(late=w)))

    def test_elected_lane_footprint(self) -> None:
        # a write under elect.sync covers every lane that may be elected (unspecified),
        # not lane 0's bytes: at 60 - 4 lane (generic and st.shared), the elected lane 7
        # writes the capture; one at an offset that depends on the elected lane (28 + 4
        # lane if elected, else 0) touches any byte
        lane = ("    and.b32 %r50, %r1, 31;\n    mul.lo.s32 %r51, %r50, -4;\n"
                "    add.s32 %r52, %r51, 60;\n")  # fmt: skip
        self.check(lane + "    cvt.u64.u32 %rd50, %r52;\n    add.u64 %rd51, %rd9, %rd50;\n"
                   "    @{elect} st.b32 [%rd51], %r20;\n")  # fmt: skip
        self.check(lane + "    add.s32 %r53, %r30, %r52;\n"
                   "    @{elect} st.shared.b32 [%r53], %r20;\n")  # fmt: skip
        self.check(lane.replace("-4", "4").replace("60", "28") + "    selp.b32 %r54, %r52, 0, %p6;\n"
                   "    add.s32 %r55, %r30, %r54;\n    @%p8 st.shared.b32 [%r55], %r20;\n",
                   hooks=("default",))  # fmt: skip

    def test_shared_atomics_and_stmatrix(self) -> None:
        self.check("    @{one} red.shared.add.u32 [global_smem+32], 1;\n")
        self.check(
            "    @{one} red.shared.add.u32 [global_smem+40], 1;\n", overlaps=False
        )
        # each address-giving lane writes a 16-byte row
        rows = ("    mov.u32 %r61, global_smem;\n    add.s32 %r62, %r61, AT;\n"
                "    stmatrix.sync.aligned.m8n8.x1.shared.b16 [%r62], {%r1};\n")  # fmt: skip
        self.check(rows.replace("AT", "24"), hooks=("default", "late"))
        self.check(rows.replace("AT", "16"), overlaps=False, hooks=("default", "late"))

    def test_tcgen05_alloc_slot(self) -> None:
        alloc = "    tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [global_smem+AT], 32;\n"
        self.check(alloc.replace("AT", "32"), hooks=("default", "late"))
        self.check(alloc.replace("AT", "96"), overlaps=False, hooks=("default", "late"))

    def test_clc_response_and_mbarrier_objects(self):
        # a CLC response (16 bytes, asynchronous) and an mbarrier object (8 bytes) at 32
        clc = ("    @{elect} clusterlaunchcontrol.try_cancel.async.shared::cta.mbarrier::"
               "complete_tx::bytes.b128 [global_smem+AT], [global_smem+64];\n")  # fmt: skip
        self.check(clc.replace("AT", "32"), asynchronous=True)
        self.check(clc.replace("AT", "128"), overlaps=False)
        # an mbarrier object changes at its events (some asynchronous, at indices that
        # may be loop-carried): its whole array must miss every capture a worker read
        init = "    @{one} mbarrier.init.shared::cta.b64 [global_smem+AT], 1;\n"
        for hook in ("early", "default", "late"):
            f = run(**{hook: init.replace("AT", "32")})
            self.assertIn(
                "lies in an mbarrier array (global_smem + 32, 1 entries)", refusal(f)
            )
        self.check(init.replace("AT", "40"), overlaps=False)

    def test_ring_buffer_index_bounds(self) -> None:
        # `x % k` as LLVM writes it for any x: x - ((x + b) & -k) and x - q k with q the
        # magic-number quotient (signed mul.hi, its sign bit added): within (-k, k)
        x = E.var("c", 32)
        b = E.bin("lshr", E.bin("ashr", x, E.const(31, 32)), E.const(30, 32))
        pow2 = E.bin("sub", x, E.bin("and", E.bin("add", x, b), E.const(-4, 32)))
        self.assertEqual(interp.bounds(pow2), (-3, 3))
        h = E.trunc(E.bin("lshr", E.bin("mul", E.ext(x, 64, True), E.const(715827883, 64)),
                          E.const(32, 64)), 32)  # fmt: skip
        q = E.bin("add", h, E.bin("lshr", h, E.const(31, 32)))
        magic = E.bin("sub", x, E.bin("mul", q, E.const(6, 32)))
        self.assertEqual(interp.bounds(magic), (-5, 5))
        self.assertIsNone(interp.bounds(E.bin("add", x, E.const(4, 32))))
        # no bounds where the operation may wrap at its width (a sum of two selects of
        # 0x7FFFFFF0 or 0, plus 64, is 32 if both are taken), nor from a multiplier
        # that is no mul.hi.s32 operand (2^52 / 6 rounded up, shifted right by 20)
        big, z = E.const(0x7FFFFFF0, 32), E.const(0, 32)
        p, r = (E.cmp("ne", E.var(v, 32), z) for v in ("p", "r"))
        two = E.bin("add", E.select(p, big, z), E.select(r, big, z))
        self.assertIsNone(interp.bounds(E.bin("add", two, E.const(64, 32))))
        h20 = E.bin("ashr", E.trunc(E.bin("lshr", E.bin("mul", E.ext(x, 64, True),
                    E.const(-(-(1 << 52) // 6), 64)), E.const(32, 64)), 32), E.const(20, 32))  # fmt: skip
        q20 = E.bin("add", h20, E.bin("lshr", h20, E.const(31, 32)))
        self.assertIsNone(
            interp.bounds(E.bin("sub", x, E.bin("mul", q20, E.const(6, 32))))
        )
        # a mask keeps only the bits x can have: (x in [0, 1]) & 126 is 0
        bit = E.bin("lshr", E.bin("urem", E.pid(0), E.const(4, 32)), E.const(1, 32))
        self.assertEqual(interp.bounds(E.bin("and", bit, E.const(126, 32))), (0, 0))

    def test_zero_extension_of_a_negative_value(self) -> None:
        # x in [-1, 6] at 16 bits: its zero extension is 0..6 or 65535, its sign extension
        # -1..6, so a footprint 4 * zext(x) reaches 262140
        x = E.bin("sub", E.bin("and", E.var("n", 16), E.const(7, 16)), E.const(1, 16))
        self.assertEqual(interp.bounds(x), (-1, 6))
        z = E.ext(x, 32, False)
        self.assertEqual(interp.bounds(z), (0, 65535))
        self.assertEqual(interp.bounds(E.bin("mul", z, E.const(4, 32))), (0, 262140))
        self.assertEqual(interp.bounds(E.ext(x, 32, True)), (-1, 6))
        self.assertEqual(
            interp.bounds(E.ext(E.bin("and", x, E.const(7, 16)), 32, False)),
            (0, 7),
        )

    def test_sign_extension_of_a_bit(self) -> None:
        # a 1-bit value is 0 or 1 and its sign extension 0 or -1, so a footprint
        # 4 * sext(p) reaches -4
        p = E.cmp("slt", E.var("n", 32), E.const(4, 32))
        s = E.ext(p, 32, True)
        self.assertEqual(interp.bounds(s), (-1, 0))
        self.assertEqual(interp.bounds(E.ext(p, 32, False)), (0, 1))
        self.assertEqual(interp.bounds(E.bin("mul", s, E.const(4, 32))), (-4, 0))

    def test_strength_reduced_offset_is_assumed(self) -> None:
        # an offset carried through a loop (no static bounds): the capture stays known
        # under a KIR assume (change 16) that the landing misses it, evaluated per input
        loop = ("    mov.b32 %r70, 0;\n    mov.b32 %r71, 0;\n$RING:\n"
                "    add.s32 %r72, %r30, %r71;\n"
                "    @{elect} cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes "
                "[%r72], [%rd1], 16, [global_smem+64];\n"
                "    add.s32 %r71, %r71, 4096;\n    add.s32 %r70, %r70, 1;\n"
                "    setp.lt.s32 %p11, %r70, %r20;\n    @%p11 bra $RING;\n")  # fmt: skip
        f = run(late=loop)
        self.assertEqual(f.refusals, [])
        stmts = [s for r in f.roles for s in _statements(r["body"])]
        msgs = [s["msg"] for s in stmts if s["op"] == "assume"]
        self.assertIn(
            "a shared write misses the warp-specialize captures [32, 36)", msgs
        )
        self.assertFalse(
            any(s["op"] == "assert" for s in stmts)
        )  # never a certain error

    def test_st_async_from_another_cta(self) -> None:
        # the other CTA of the pair writes this CTA's capture: even after the writer's
        # second fork barrier (no barrier of this CTA orders it)
        st = ("    mov.u32 %r50, %cluster_ctarank;\n    xor.b32 %r51, %r50, 1;\n"
              "    add.s32 %r52, %r30, AT;\n    mapa.shared::cluster.u32 %r53, %r52, %r51;\n"
              "    add.s32 %r54, %r30, 64;\n    mapa.shared::cluster.u32 %r55, %r54, %r51;\n"
              "    @{elect} st.async.shared::cluster.mbarrier::complete_tx::bytes.b32 [%r53], %r1, [%r55];\n")  # fmt: skip
        for hook in ("late", "after"):
            self.assertIn(
                OVERWRITE, refusal(run(2, **{hook: st.replace("AT", "32")})), hook
            )
            self.assertEqual(
                run(2, **{hook: st.replace("AT", "128")}).refusals, [], hook
            )

    def test_reduction_from_another_cta(self) -> None:
        # red.shared::cluster into the other CTA's capture, as st.async (no mbarrier)
        red = ("    mov.u32 %r50, %cluster_ctarank;\n    xor.b32 %r51, %r50, 1;\n"
               "    add.s32 %r52, %r30, AT;\n    mapa.shared::cluster.u32 %r53, %r52, %r51;\n"
               "    @{elect} red.release.cluster.shared::cluster.add.u32 [%r53], 1;\n")  # fmt: skip
        for hook in ("late", "after"):
            self.assertIn(
                OVERWRITE, refusal(run(2, **{hook: red.replace("AT", "32")})), hook
            )
            self.assertEqual(
                run(2, **{hook: red.replace("AT", "128")}).refusals, [], hook
            )

    def test_bulk_reduce_from_another_cta(self) -> None:
        # cp.reduce.async.bulk .shared::cluster combines bytes into the other CTA's shared
        # memory, as st.async: even after the writer's second fork barrier
        red = ("    mov.u32 %r50, %cluster_ctarank;\n    xor.b32 %r51, %r50, 1;\n"
               "    add.s32 %r52, %r30, AT;\n    mapa.shared::cluster.u32 %r53, %r52, %r51;\n"
               "    add.s32 %r54, %r30, 64;\n    mapa.shared::cluster.u32 %r55, %r54, %r51;\n"
               "    add.s32 %r56, %r30, 256;\n"
               "    @{elect} cp.reduce.async.bulk.shared::cluster.shared::cta.mbarrier::complete_tx::bytes.add.u32 [%r53], [%r56], 16, [%r55];\n")  # fmt: skip
        for hook in ("late", "after"):
            self.assertIn(
                OVERWRITE, refusal(run(2, **{hook: red.replace("AT", "24")})), hook
            )
            self.assertEqual(
                run(2, **{hook: red.replace("AT", "128")}).refusals, [], hook
            )

    def test_capture_read_through_a_select(self) -> None:
        # partition0 reads the capture at +32 or +40 by a condition the same in all its
        # threads (the CTA's id: LLVM's select of a capture slot by the cluster rank): it
        # gets the select of the two values; with +40 not stored it is Data
        text = BODY.replace(
            "    st.shared.b32 [global_smem+32], %r40;\n",
            "    st.shared.b32 [global_smem+32], %r40;\n    st.shared.b32 [global_smem+40], %r20;\n",
        ).replace(
            "    ld.shared.b32 %r4, [global_smem+32];\n",
            "    mov.u32 %r60, %ctaid.x;\n    setp.lt.u32 %p30, %r60, 1;\n"
            "    selp.b32 %r61, 32, 40, %p30;\n    add.s32 %r62, %r30, %r61;\n"
            "    ld.shared.b32 %r4, [%r62];\n",
        )  # fmt: skip
        self.assertEqual(run(1, text).refusals, [])
        lone = text.replace("    st.shared.b32 [global_smem+40], %r20;\n", "")
        self.assertIn(UNKNOWN, refusal(run(1, lone)))
        # both slots count as read: partition1 writing +40 before its second fork
        # barrier is refused
        late = "    @{one} st.u32 [%rd9+40], %r1;\n"
        self.assertIn(OVERWRITE, refusal(run(1, text, late=late)))

    def test_store_after_an_assumed_write_is_a_capture(self) -> None:
        # the default stores the capture, a bulk copy through a strength-reduced offset is
        # assumed to miss it, and the default stores it again: still known (the copy
        # misses it, else the role stops at the assume), so partition0's read is forwarded
        loop = ("    mov.b32 %r70, 0;\n    mov.b32 %r71, 0;\n$RING:\n"
                "    add.s32 %r72, %r30, %r71;\n"
                "    @{elect} cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes "
                "[%r72], [%rd1], 16, [global_smem+64];\n"
                "    add.s32 %r71, %r71, 4096;\n    add.s32 %r70, %r70, 1;\n"
                "    setp.lt.s32 %p11, %r70, %r20;\n    @%p11 bra $RING;\n")  # fmt: skip
        store = "    st.shared.b32 [global_smem+32], %r40;\n"
        text = BODY.replace(store, store + loop.replace("{elect}", "%p8") + store)
        f = run(1, text)
        self.assertEqual(f.refusals, [])
        msgs = [
            s["msg"]
            for r in f.roles
            for s in _statements(r["body"])
            if s["op"] == "assume"
        ]
        self.assertIn(
            "a shared write misses the warp-specialize captures [32, 36)", msgs
        )
        # one that may land on it without an assume (static bounds over it) leaves it unknown
        landing = tma(0).replace("{elect}", "%p8").replace("{", "{{").replace("}", "}}")
        text = BODY.replace(store, store + landing + store)
        self.assertIn(UNKNOWN, refusal(run(1, text)))

    def test_loose_bounds_after_a_read_are_assumed(self) -> None:
        # the other CTA writes at (n & 7) * 4096 - 8128 + global_smem (one thread, or an
        # elected lane: the offset is the same in every lane): interval bounds [-8128,
        # 20548) cover the capture partition0 read, though n = 7 puts it at 20544; a KIR
        # assume that it misses the capture instead of the refusal (per input; the role
        # stops where it does not hold); a constant offset over it stays refused
        st = ("    mov.u32 %r50, %cluster_ctarank;\n    xor.b32 %r51, %r50, 1;\n"
              "    and.b32 %r57, %r20, 7;\n    shl.b32 %r58, %r57, 12;\n"
              "    add.s32 %r59, %r58, -8128;\n"
              "    add.s32 %r52, %r30, %r59;\n    mapa.shared::cluster.u32 %r53, %r52, %r51;\n"
              "    add.s32 %r54, %r30, 64;\n    mapa.shared::cluster.u32 %r55, %r54, %r51;\n"
              "    @%p10 st.async.shared::cluster.mbarrier::complete_tx::bytes.b32 [%r53], %r1, [%r55];\n")  # fmt: skip
        for hook, write in (
            ("late", st),
            ("after", st),
            ("late", st.replace("@%p10", "@{elect}")),
        ):
            f = run(2, **{hook: write})
            self.assertEqual(f.refusals, [], hook)
            msgs = [
                s["msg"]
                for r in f.roles
                for s in _statements(r["body"])
                if s["op"] == "assume"
            ]
            self.assertIn(
                "a shared write misses the warp-specialize captures [32, 36)", msgs
            )
            const = st.replace(
                "    add.s32 %r52, %r30, %r59;\n", "    add.s32 %r52, %r30, 32;\n"
            )
            self.assertIn(OVERWRITE, refusal(run(2, **{hook: const})), hook)

    def test_parts_of_a_split_default(self) -> None:
        # A P1 pass splits the default at a thread-0 arrive into warp 0 and warps 1-3, each
        # translated from the top (translate.split_role), so each part stores the capture.
        # A later part keeps the byte an earlier part stored where it stores the same value
        # there, also after that part's asynchronous write without static bounds between
        # its fork barriers (which assumes it misses the capture, _capture_assume): forwarded,
        # as by the unsplit default in the P0 translation
        text = BODY.replace(FORKS, "{default}    barrier.sync 1;\n" + ring("%p8") + ARRIVE
                            + "    barrier.sync 1;\n")  # fmt: skip
        for p1 in (None, ["P1-3"]):
            f = run(1, text, p1=p1)
            self.assertEqual(f.refusals, [], p1)
            self.assertIn("a shared write misses the warp-specialize captures [32, 36)",
                          [s["msg"] for r in f.roles for s in _statements(r["body"])
                           if s["op"] == "assume"])  # fmt: skip
        self.assertEqual(
            [r["name"] for r in f.roles][:2], ["default_w0_0", "default_w1_3"]
        )
        # a part that stores another value there (warp 0, after the capture: no capture of
        # the unsplit default either) makes the byte unknown: the parts' stores are not
        # ordered; the same value keeps it
        for value, known in (("9", False), ("7", True)):
            text = BODY.replace(CAPTURE, CAPTURE + f"    add.s32 %r42, %r20, {value};\n"
                                "    @%p7 st.shared.b32 [global_smem+32], %r42;\n"
                                ).replace(FORKS, FORKS + ARRIVE)  # fmt: skip
            self.assertIn(UNKNOWN, refusal(run(1, text, after=LATE_BULK)), value)
            f = run(1, text, p1=["P1-3"], after=LATE_BULK)
            self.assertEqual(UNKNOWN in refusal(f), not known, value)

    def test_abandoned_translation_leaves_no_capture_state(self) -> None:
        # the translation a split abandons leaves no capture, dirty footprint or forwarded
        # byte behind (Kernel.restore_captures): warp 0 alone stores the capture (none of
        # the unsplit default) and then writes shared memory asynchronously at a
        # loop-carried offset; its part records the capture before that write, which
        # assumes it misses it: forwarded
        text = BODY.replace(CAPTURE, "    @%p7 st.shared.b32 [global_smem+32], %r40;\n").replace(
            FORKS, "{default}    barrier.sync 1;\n" + ring("%p8") + ARRIVE + "    barrier.sync 1;\n")  # fmt: skip
        self.assertIn(UNKNOWN, refusal(run(1, text)))
        self.assertEqual(run(1, text, p1=["P1-3"]).refusals, [])

    def test_fork_barriers_in_both_arms(self) -> None:
        # the default runs its two fork barriers in both arms of an if, on n (a KIR `if`)
        # or on its warp (masked), and writes the capture in one arm before them: each
        # arm counts its fork barriers from the If, whichever arm is translated first
        forks = "    barrier.sync 1;\n    barrier.sync 1;\n"
        for cond in ("%r20, 3", "%r3, 0"):
            for write in ("st.shared.b32 [global_smem+32]", "st.u32 [%rd9+32]"):
                for arms in ((write, ""), ("", write)):
                    a, b = (f"    {w}, %r1;\n" if w else "" for w in arms)
                    text = BODY.replace("{default}" + forks, (
                        f"    setp.gt.s32 %p20, {cond};\n    @%p20 bra $THEN;\n{a}{forks}"
                        f"    bra.uni $JOIN;\n$THEN:\n{b}{forks}$JOIN:\n"))  # fmt: skip
                    self.assertIn(UNKNOWN, refusal(run(text=text)), (cond, write, arms))

    def test_writes_after_the_second_fork_barrier(self) -> None:
        # this CTA's own writes after partition1's second fork barrier follow every read
        self.assertEqual(run(after="    @{one} st.u32 [%rd9+32], %r1;\n").refusals, [])
        self.assertEqual(run(after=tma(0)).refusals, [])

    def test_op_table_writers_covered(self) -> None:
        # every op-table row (or prefix family) that may write shared memory has a kind of
        # interp.SHARED_WRITERS, and reaches a capture hook through the dispatch execute()
        # takes for its class, but TMA tensor loads (tma.py reports their landings) and the
        # mbarrier objects (their arrays, check_capture_barriers), and a P1-2 rule of
        # bulk.execute, but the kinds P1-2 reads elsewhere (bulk.ELSEWHERE)
        reads = re.compile(
            r"ld\.|cvta\.|mapa\.|(cp|cp\.reduce)\.async\.bulk(\.tensor\.\dd)?\.global\.shared"
            r"|cp\.reduce\.async\.bulk\.tensor\.\dd\.global\.shared|tensormap\.cp_fenceproxy"
            r"|(st|atom|red)\.(global|local|param)|red\.async\.global|mbarrier\.(try|test)_wait"
            r"|tensormap\.replace\.\w+\.global$|clusterlaunchcontrol\.query"
        )  # fmt: skip
        maybe = re.compile(r"shared|^stmatrix|^(st|atom|red)(\.|$)|^mbarrier\.|^tcgen05\."
                           r"(alloc|commit)|^clusterlaunchcontrol|^tensormap\.replace")  # fmt: skip
        rows = [(k, cls) for k, (cls, _r) in ops.TABLE.items()]
        rows += [(k, cls) for cls, _r, keys in ops._FAMILIES for k in keys]
        rows = [(k, cls) for k, cls in rows
                if cls != "refuse" and maybe.search(k) and not reads.match(k)]  # fmt: skip
        self.assertEqual([k for k, _c in rows if interp.shared_write(k) is None], [])
        self.assertEqual(
            [k for k, c in rows if interp.shared_write(k) not in ("tma.load", "mbarrier")
             and not reaches_a_hook(k, c)],
            [],
        )  # fmt: skip
        # ... and the exchanges through the same dispatch (xchg.py; TMA tensor loads
        # through capture_landing, mbarrier objects by their arrays in xchg.check)
        self.assertEqual(
            [k for k, c in rows if interp.shared_write(k) not in ("tma.load", "mbarrier")
             and not reaches_a_hook(k, c, exchanges=True)],
            [],
        )  # fmt: skip
        self.assertEqual(
            [k for k, _c in rows
             if interp.shared_write(k) not in bulk.ELSEWHERE and not reaches_p1_2(k)],
            [],
        )  # fmt: skip


# A 64-bit address passed as a capture in two 32-bit halves (LLVM splits a store of a
# pointer at an offset that is no multiple of 8): the default stores x + 4 (n + 7) as
# its low half at +32 and its high half (shr.u64 by 32, an address's bits) at +36;
# partition0 loads both into 64-bit registers and puts them back together.
_CAPTURE = "    st.shared.b32 [global_smem+32], %r40;\n"
_USE = ("    ld.shared.b32 %r4, [global_smem+32];\n    barrier.sync 1;\n"
        "    mul.wide.s32 %rd2, %r4, 4;\n    add.s64 %rd3, %rd1, %rd2;\n")  # fmt: skip
_ADDR = "    mul.wide.s32 %rd20, %r40, 4;\n    add.s64 %rd21, %rd1, %rd20;\n"
_SPLIT = _ADDR + ("    shr.u64 %rd22, %rd21, 32;\n    st.shared.b32 [global_smem+36], %rd22;\n"
                  "    st.shared.b32 [global_smem+32], %rd21;\n")  # fmt: skip
_JOIN = ("    ld.shared.b32 %rd30, [global_smem+36];\n    ld.shared.b32 %rd31, [global_smem+32];\n"
         "    barrier.sync 1;\n    shl.b64 %rd32, %rd30, 32;\n    or.b64 %rd3, %rd32, %rd31;\n")  # fmt: skip
# the halves of a mov unpack, packed again; of two cvts, widened again (the high one
# sign-extended: its upper bits are shifted out)
_PACK = _ADDR + ("    mov.b64 {{%r50, %r51}}, %rd21;\n"
                 "    st.shared.v2.b32 [global_smem+32], {{%r50, %r51}};\n")  # fmt: skip
_UNPACK = ("    ld.shared.v2.b32 {{%r60, %r61}}, [global_smem+32];\n"
           "    barrier.sync 1;\n    mov.b64 %rd3, {{%r60, %r61}};\n")  # fmt: skip
_CVT = _ADDR + ("    cvt.u32.u64 %r50, %rd21;\n    shr.u64 %rd22, %rd21, 32;\n"
                "    cvt.u32.u64 %r51, %rd22;\n    st.shared.b32 [global_smem+32], %r50;\n"
                "    st.shared.b32 [global_smem+36], %r51;\n")  # fmt: skip
_WIDEN = ("    ld.shared.b32 %r60, [global_smem+32];\n"
          "    ld.shared.b32 %r61, [global_smem+36];\n    barrier.sync 1;\n"
          "    cvt.u64.u32 %rd30, %r60;\n    cvt.s64.s32 %rd31, %r61;\n"
          "    shl.b64 %rd32, %rd31, 32;\n    or.b64 %rd3, %rd32, %rd30;\n")  # fmt: skip


def halves(store: str = _SPLIT, use: str = _JOIN) -> str:
    """BODY with the capture of `store` (the default) and `use` (partition0, which
    stores at the address in %rd3)."""
    assert _CAPTURE in BODY and _USE in BODY
    return BODY.replace(_CAPTURE, store).replace(_USE, use)


# The default builds an in-kernel descriptor of o (box 64 rows x 32 bf16 columns): its
# staging buffer at smem+1024 zeroed by warp 0 and filled by thread 0, copied by warp 0 to
# this CTA's 128 scratch bytes; it passes the descriptor's address in halves at +44 and
# +48. partition0 puts it back together; its elected lane stores the box at (column 0,
# row 32) from smem+8192 (TLX's tl.make_tensor_descriptor before tlx.async_tasks()).
DESC_PARAMS = PARAMS + [("ptr", "o", 0x40000), ("b32", "rows", 70),
                        ("ptr", "__global_scratch", "scratch")]  # fmt: skip
_BUILD = """    ld.param.u64 %rd40, [k_param_9];
    mov.u32 %r60, %ctaid.x;
    mul.wide.u32 %rd41, %r60, 128;
    add.s64 %rd42, %rd40, %rd41;
    ld.param.b32 %r61, [k_param_8];
    add.s32 %r62, %r30, 1024;
    shl.b32 %r63, %r1, 2;
    add.s32 %r64, %r62, %r63;
    mov.b32 %r65, 0;
    setp.lt.u32 %p30, %r1, 32;
    @%p30 st.shared.b32 [%r64], %r65;
    @!%p5 bra $FILLED;
    cvt.u64.u32 %rd43, %r62;
    ld.param.u64 %rd44, [k_param_7];
    tensormap.replace.tile.global_address.shared::cta.b1024.b64 [%rd43], %rd44;
    tensormap.replace.tile.rank.shared::cta.b1024.b32 [%rd43], 0x1;
    tensormap.replace.tile.box_dim.shared::cta.b1024.b32 [%rd43], 0x0, 32;
    tensormap.replace.tile.box_dim.shared::cta.b1024.b32 [%rd43], 0x1, 64;
    tensormap.replace.tile.global_dim.shared::cta.b1024.b32 [%rd43], 0x0, 128;
    tensormap.replace.tile.global_dim.shared::cta.b1024.b32 [%rd43], 0x1, %r61;
    tensormap.replace.tile.global_stride.shared::cta.b1024.b64 [%rd43], 0x0, 256;
    tensormap.replace.tile.element_stride.shared::cta.b1024.b32 [%rd43], 0x0, 1;
    tensormap.replace.tile.elemtype.shared::cta.b1024.b32 [%rd43], 0xa;
    tensormap.replace.tile.swizzle_mode.shared::cta.b1024.b32 [%rd43], 0x2;
$FILLED:
    cvt.u64.u32 %rd45, %r62;
    @%p30 tensormap.cp_fenceproxy.global.shared::cta.tensormap::generic.release.gpu.sync.aligned [%rd42], [%rd45], 0x80;
    cvta.global.u64 %rd46, %rd42;
    shr.u64 %rd47, %rd46, 32;
    st.shared.b32 [global_smem+48], %rd47;
    st.shared.b32 [global_smem+44], %rd46;
"""
_TMA_STORE = """    ld.shared.b32 %rd50, [global_smem+48];
    ld.shared.b32 %rd51, [global_smem+44];
    barrier.sync 1;
    shl.b64 %rd52, %rd50, 32;
    or.b64 %rd53, %rd52, %rd51;
    mov.b32 %r70, 0;
    mov.b32 %r71, 32;
    add.s32 %r72, %r30, 8192;
    elect.sync %r73|%p31, -1;
    @%p31 cp.async.bulk.tensor.2d.global.shared::cta.bulk_group [%rd53, {{%r70, %r71}}], [%r72];
    @%p31 cp.async.bulk.commit_group;
    @%p31 cp.async.bulk.wait_group.read 0;
"""
_STORE_X = "    setp.eq.u32 %p4, %r1, 192;\n    @%p4 st.global.b32 [%rd3], %r3;\n"


class AddressHalves(unittest.TestCase):
    """The bits of an address: data at every root (AddrBits), carried through shifts,
    truncations, extensions, packs and the captures, and the address again where they
    are all put back in place (expr.unsplit)."""

    def body(self, f: "T.Facts", role: str) -> list:
        return next(r["body"] for r in f.roles if r["name"] == role)

    def test_put_back_together(self) -> None:
        # partition0 gets the address the default split, whichever way the halves are
        # taken apart and put together: the same KIR as with n + 7 itself as the capture
        whole = "    ld.shared.b64 %rd3, [global_smem+32];\n    barrier.sync 1;\n"
        want = self.body(run(), "partition0")
        for name, text in (("shr and or", halves()), ("mov packs", halves(_PACK, _UNPACK)),
                           ("cvt", halves(_CVT, _WIDEN)), ("one load", halves(use=whole)),
                           ("stored twice", halves(_SPLIT + _SPLIT))):  # fmt: skip
            f = run(1, text)
            self.assertEqual(f.refusals, [], name)
            self.assertEqual(self.body(f, "partition0"), want, name)

    def test_not_the_address(self) -> None:
        # bits that do not make the address stay data: a high half of another address,
        # a shift by 31, a sign-extended low half (its upper bits meet the high half), a
        # high half cut to 16 bits (cvt converts the bits it carries)
        cut = _CVT.replace("    st.shared.b32 [global_smem+36], %r51;\n",
                           "    cvt.u32.u16 %r52, %r51;\n    st.shared.b32 [global_smem+36], %r52;\n")  # fmt: skip
        self.assertNotEqual(cut, _CVT)
        for text in (
            halves(_SPLIT.replace("shr.u64 %rd22, %rd21, 32",
                                  "add.s64 %rd23, %rd21, 4;\n    shr.u64 %rd22, %rd23, 32")),
            halves(use=_JOIN.replace("shl.b64 %rd32, %rd30, 32", "shl.b64 %rd32, %rd30, 31")),
            halves(use=_JOIN.replace("ld.shared.b32 %rd31", "ld.shared.s32 %rd31")),
            halves(cut, _WIDEN),
        ):  # fmt: skip
            f = run(1, text)
            self.assertIn("data value from an address transformed by ld.shared.b32",
                          refusal(f))  # fmt: skip
            self.assertIn("reaches a global address", refusal(f))

    def test_writes_of_the_high_half(self) -> None:
        # the high half is a capture like any other: one thread's store of it, another
        # value stored over it before the first fork barrier or an asynchronous landing
        # leave it unknown; another role's write of it after partition0 read it is
        # refused; a synchronous write before the store and one beside it change nothing
        one = "    @{one} st.shared.b32 [global_smem+AT], %r1;\n"
        for store in (_SPLIT.replace("    st.shared.b32 [global_smem+36]",
                                     "    @%p5 st.shared.b32 [global_smem+36]"),
                      _SPLIT + "    st.shared.b32 [global_smem+36], %r1;\n"):  # fmt: skip
            self.assertIn(UNKNOWN, refusal(run(1, halves(store))))
        f = run(1, halves(), default=one.replace("AT", "36"))
        self.assertIn(UNKNOWN, refusal(f))
        self.assertIn(UNKNOWN, refusal(run(1, halves(), early=tma(0))))
        f = run(1, halves(), late=one.replace("AT", "36"))
        self.assertIn(OVERWRITE, refusal(f))
        for hook, at in (("early", "36"), ("late", "40")):
            f = run(1, halves(), **{hook: one.replace("AT", at)})
            self.assertEqual(f.refusals, [], (hook, at))

    def test_descriptor_address(self) -> None:
        # the descriptor the default wrote in its prologue, reached through the halves:
        # partition0's TMA store is a gstore of o (P0) and a bulk store reading this CTA's
        # tensormap in the scratch (P1-2)
        text = BODY.replace(_CAPTURE, _CAPTURE + _BUILD).replace(_USE + _STORE_X,
                                                                  _TMA_STORE)  # fmt: skip
        f = run_kernel(1, text, {}, DESC_PARAMS)
        self.assertEqual(f.refusals, [])
        self.assertEqual(f.written, ["o", "x"])
        evs = [s for s in _statements(self.body(f, "partition0")) if s["op"] == "event"]
        self.assertEqual([(s["ev"], s.get("tensor")) for s in evs], [("gstore", "o")])
        g = run_kernel(1, text, {}, DESC_PARAMS, ["P1-2"])
        self.assertEqual((g.refusals, g.p1), ([], ["P1-2"]))
        (store,) = [s for s in _statements(self.body(g, "partition0"))
                    if s["op"] == "event" and s["ev"] == "bulk_store"]  # fmt: skip
        self.assertEqual(store["tmap"]["base"], "__global_scratch")
        # the high half of the next 128 bytes': no descriptor this role or the prologue wrote
        other = text.replace("shr.u64 %rd47, %rd46, 32;",
                             "add.s64 %rd48, %rd46, 128;\n    shr.u64 %rd47, %rd48, 32;")  # fmt: skip
        self.assertIn("reaches a TMA descriptor address",
                      refusal(run_kernel(1, other, {}, DESC_PARAMS)))  # fmt: skip

    def test_bit_moves(self) -> None:
        a = E.bin("add", E.var("%g:x", 64), E.ext(E.var("n", 32), 64, True))
        lo = E.ext(E.trunc(a, 32), 64, False)
        hi = E.ext(E.trunc(E.bin("lshr", a, E.const(32, 64)), 32), 64, False)
        top = E.bin("shl", hi, E.const(32, 64))
        for e in (E.bin("or", top, lo), E.bin("add", lo, top), E.bin("xor", top, lo),
                  E.bin("or", E.bin("and", a, E.const(-1 << 32, 64)),
                        E.bin("and", a, E.const(0xFFFFFFFF, 64))),
                  E.bin("or", E.shl_bits(hi, 32), lo)):  # fmt: skip
            self.assertIs(E.unsplit(e), a)
        self.assertEqual(E.unsplit(E.bin("lshr", lo, E.const(32, 64))), E.const(0, 64))
        # bits that meet (an add could carry), are missing, or are not a's in place
        for e in (E.bin("add", lo, E.bin("shl", hi, E.const(31, 64))), top, lo,
                  E.bin("or", E.bin("shl", lo, E.const(32, 64)), hi),
                  E.bin("or", top, E.ext(E.trunc(a, 32), 64, True)), a):  # fmt: skip
            self.assertIsNone(E.unsplit(e))


# the default's exchange through global_smem + 1024 + 4t across its own barrier 2
# (xchg.py, frontend_ptx.md "Exchanges"): thread t stores t + n and reads thread t ^ 1's
# value as the address of a store to x
EXCHANGE = """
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
"""


class Exchanges(unittest.TestCase):
    def test_landings_of_another_role(self) -> None:
        # partition1's TMA or bulk landing over the exchanged bytes [1024, 1536) may land
        # at any time: the exchange is refused (the address data); elsewhere it stays
        self.assertEqual(run(early=EXCHANGE).refusals, [])
        bulk_ = ("    @{elect} cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes "
                 "[global_smem+AT], [%rd1], 16, [global_smem+64];\n")  # fmt: skip
        for late, hits in ((tma(1024), True), (tma(8192), False),
                           (bulk_.replace("AT", "1520"), True),
                           (bulk_.replace("AT", "1536"), False)):  # fmt: skip
            with self.subTest(late=late, hits=hits):
                f = run(early=EXCHANGE, late=late)
                if hits:
                    self.assertIn("data value from ld.shared", refusal(f))
                else:
                    self.assertEqual(f.refusals, [])


class JoinedInval(unittest.TestCase):
    """KIR change 44 (sync._joined): an inval of the dispatch's default is `joined` where
    its fork-barrier count is at least each worker's count at its last mbarrier event plus
    one (every thread arrives at a fork barrier: barrier 1 over the whole CTA)."""

    ARRIVE = "    @{one} mbarrier.arrive.shared::cta.b64 _, [%r30+64];\n"
    INVAL = "    @%p5 mbarrier.inval.shared::cta.b64 [%r30+64];\n"
    FORKS = "{default}    barrier.sync 1;\n    barrier.sync 1;\n"

    def inval(self, text: str, **hooks: str) -> dict:
        f = run(1, text, **hooks)
        self.assertEqual(f.refusals, [])
        (e,) = [s for r in f.roles for s in _statements(r["body"])
                if s["op"] == "event" and s["ev"] == "inval"]  # fmt: skip
        return e

    def test_after_the_join(self) -> None:
        # partition1 arrives before its last fork barrier, the default invalidates after
        # its second: the inval follows the arrive
        text = BODY.replace(self.FORKS, self.FORKS + self.INVAL)
        self.assertIs(self.inval(text, late=self.ARRIVE).get("joined"), True)
        # the worker's arrive after its last fork barrier: no fork barrier orders it
        self.assertNotIn("joined", self.inval(text, after=self.ARRIVE))
        # the inval between the default's fork barriers: before the worker's last one
        early = BODY.replace(self.FORKS, "{default}    barrier.sync 1;\n" + self.INVAL
                             + "    barrier.sync 1;\n")  # fmt: skip
        self.assertNotIn("joined", self.inval(early, late=self.ARRIVE))

    def test_only_whole_cta_fork_barriers(self) -> None:
        # a second barrier 1 with a thread count is no fork barrier: the dispatch is
        # refused (the default reaches ret after one), so no inval is joined through it
        text = BODY.replace(self.FORKS, "{default}    barrier.sync 1;\n    barrier.sync 1, 256;\n"
                            + self.INVAL)  # fmt: skip
        self.assertIn("fork barriers, not 2", refusal(run(1, text, late=self.ARRIVE)))


if __name__ == "__main__":
    unittest.main()
