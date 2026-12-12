# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Tests of the PTX frontend's P1-3 pass (frontend/ptx/proxy.py and bulk.py's P1-3 part:
"async-proxy shared-memory accesses ordered" events on PTX, references/kir.md change 24)
through translate() with policy p1 ["P1-3"] on hand-written PTX.

    python3 -I tests/ptx/test_proxy.py      (or the buck target :test_proxy)

Events (the role split by the elected lane's mbarrier events, tmem.py: warp 0 and warps 1-3):
a bulk copy's landing with `proxy` "async" and its mbarrier slot; an ld.shared of every
thread as one smem_read over the part's threads (no `warp`, no `mask`), of lane 0 of each
warp with a `mask`, of the elected lane of warp 0 with `warp` and no `lane`; ldmatrix (16-byte
rows of the address-providing lanes); a generic ld of a shared address; the proxy fences
(`cluster` for no state
space and .shared::cluster, none for .global, one thread's with `warp`); an arrive of every
thread or of one lane per warp right after a warp sync `every` (not without the warp sync),
also in a KIR that names P1-2 but not P1-3 (KIR change 39) and after the `let`s of a remote
arrive's CTA rank (an elect.sync of a part of the full warp: refused);
the load of a spin on shared memory (translated as nothing) as thread 0's smem_read;
a read at an address swizzled by a term with one value per thread below the symbol's
alignment exact (refused at a smaller alignment or through elect.sync);
a cp.async landing without `proxy`; a CLC response as an async-proxy landing naming its
mbarrier, in a 2-CTA cluster one per CTA naming that CTA's (`cta`, KIR change 24); the
top-level `p1` and `cta_threads`; a read disjoint from every landing pruned; P1-3's events
absent from a P1-2 pass and from the P0 pass. Refusals ("P1-3:"): a uni-directional proxy
fence, a fence under a data predicate, a read under a data predicate that may meet a landing
(dropped where it cannot), an ldmatrix shape not modeled, an mbarrier object inside a
landing with static bounds (against a landing or store source without static bounds such
objects and data-predicated accesses are runs of its `misses`). translate_p1: a P1-3 refusal leaves P1-2 decided, and P1-3 is "none" without an
async-proxy access.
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

from ...frontend import kir  # noqa: E402
from ...frontend.ptx import translate as T  # noqa: E402
from .fixtures.kernels import events, kernel, run  # noqa: E402

P13 = {"p1": ["P1-3"]}
# thread id, the shared array, warp, warp 0, the pointer x, 16 bytes per thread at smem
# + 16 tid, an elected lane of warp 0 (%p3), lane 0 (%p4), thread 0 (%p5)
PRE = """
    mov.u32 %r1, %tid.x;
    mov.u32 %r10, smem;
    ld.param.u64 %rd1, [k_param_0];
    shr.u32 %r3, %r1, 5;
    and.b32 %r4, %r1, 31;
    setp.eq.s32 %p11, %r3, 0;
    shl.b32 %r5, %r1, 4;
    add.s32 %r6, %r10, %r5;
    elect.sync %r7|%p2, -1;
    and.pred %p3, %p11, %p2;
    setp.eq.s32 %p4, %r4, 0;
    setp.eq.s32 %p5, %r1, 0;
"""
# the elected lane of warp 0 loads 2048 bytes into smem [0, 2048) on the mbarrier at
# smem+4096, and every thread waits for it (the P1 pass splits the role into warp 0, W0, and
# warps 1-3, W13: tmem.P1.issued)
LOAD = """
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
"""
READ = "    ld.shared.v4.b32 {%r30, %r31, %r32, %r33}, [%r6];\n"
STORE = """
    @%p3 cp.async.bulk.global.shared::cta.bulk_group [%rd1], [%r10+1024], 2048;
    @%p3 cp.async.bulk.commit_group;
"""
W0, W13 = "default_w0_0", "default_w1_3"
# a predicate on shared-memory data (Data)
DATA = "    ld.shared.u32 %r50, [%r10+8000];\n    setp.ne.s32 %p20, %r50, 0;\n"


def p13(body, threads=128, **kw):
    return run(PRE + body + "\n    ret;\n", threads=threads, **{**P13, **kw})


def _tvalues(t: dict) -> list:
    """The per-thread values of a 1-D integer TExpr of `range`, `full`, the bit and
    add/sub/mul operations of offsets, a zero extension and a truncation."""
    m = (1 << t.get("w", 32)) - 1
    if t["t"] == "range":
        return list(range(t["start"], t["end"]))
    if t["t"] == "full":
        return [t["v"] & m] * t["shape"][0]
    if t["t"] in ("trunc", "ext") and not t.get("signed"):
        return [x & m for x in _tvalues(t["a"])]
    ops = {"add": lambda x, y: x + y, "sub": lambda x, y: x - y, "mul": lambda x, y: x * y,
           "xor": lambda x, y: x ^ y,
           "and": lambda x, y: x & y, "or": lambda x, y: x | y, "shl": lambda x, y: x << y,
           "lshr": lambda x, y: x >> y,
           "ashr": lambda x, y: (x - (1 << 32) if x >> 31 else x) >> y}  # fmt: skip
    op = ops[t["o"]]
    return [op(x, y) & m for x, y in zip(_tvalues(t["a"]), _tvalues(t["b"]))]


def refusal(f: "T.Facts") -> str:
    return f.refusals[0]["msg"] if f.refusals else ""


def kir_errors(f: "T.Facts") -> list:
    """frontend/kir.py's errors for a P1 KIR around the Facts: 1-D tensors of 4096
    elements, the bulk descriptors (over 4096 elements), the CLC tensors, every param 1."""
    c = lambda v, w=64: {"e": "const", "w": w, "v": v}  # noqa: E731
    ts = [{"name": n, "kind": "global", "elem_bytes": t["elem_bytes"], "shape": [c(4096)],
           "strides": [c(1)], "segments": None, "role": "output" if n in f.written else "input",
           "metadata": t["metadata"]} for n, t in f.tensors.items()]  # fmt: skip
    ts += [{"name": n, "kind": "desc", "elem_bytes": d["elem_bytes"], "box": d["box"],
            "shape": d["shape"] or [c(4096)], "strides": d["strides"] or [c(1)], "segments": None,
            "role": "input", "metadata": False} for n, d in f.descs.items()]  # fmt: skip
    metadata = {n: [0] * 4096 for n, t in f.tensors.items() if t["metadata"]}
    if f.clc:  # frontend/ttgir/to_kir.py's CLC tensors (sync.py)
        ts.append({"name": "__clc_response", "kind": "desc", "elem_bytes": 1, "shape": [c(16, 32)],
                   "strides": [c(1)], "box": [16], "segments": None, "role": "input", "metadata": False})  # fmt: skip
        for n, strides in (("__clc_schedule", [4, 1]), ("__clc_launched", [1])):
            ts.append({"name": n, "kind": "global", "elem_bytes": 4, "shape": [c(4)] * len(strides),
                       "strides": [c(x) for x in strides], "segments": None, "role": "input",
                       "metadata": True})  # fmt: skip
            metadata[n] = [0] * 4 ** len(strides)
    obj = {"kir_version": 1, "kernel": "k", "source": "k.py", "ir": "ptx", "target": "sm_100",
           **T.p1_top(f), **({"cluster": list(f.cluster)} if f.cluster != (1, 1, 1) else {}),
           "grid": [c(1, 32)] * 3, "params": [{"name": n, "type": f"i{w}"} for n, w in f.params.items()],
           "tensors": ts, "barriers": f.barriers,
           "roles": [{k: r[k] for k in ("name", "warps", "threads_per_issue", "body")} for r in f.roles],
           "case": {"name": "t", "inputs": [{"name": "i", "params": {**dict.fromkeys(f.params, 1),
                                                                    **(f.values[0] if f.values else {})},
                                              "metadata": metadata,
                                              "intended_writes": dict.fromkeys(f.written, "unchecked")}]}}  # fmt: skip
    return kir.validate(obj)


class Events(unittest.TestCase):
    def test_landing_at_a_cluster_address_of_the_own_cta(self) -> None:
        # the destination a shared::cluster address of the issuing CTA (mapa to its own rank,
        # in a cluster of one CTA): the landing names its load's slot as a local one does
        own = LOAD.replace(
            "    @%p3 cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%r10], ",
            "    mov.u32 %r43, %cluster_ctarank;\n    mapa.shared::cluster.u32 %r44, %r10, %r43;\n"
            "    @%p3 cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%r44], ",
        )
        f = p13(own + READ)
        self.assertEqual(f.refusals, [])
        (x,) = [w for w in events(f, "smem_write") if w.get("proxy")]
        (t,) = events(f, "tma_load")
        self.assertNotIn("cta", x)
        self.assertEqual((x["bar"], x["idx"]), (t["bar"], t["idx"]))
        self.assertEqual(kir_errors(f), [])

    def test_landing_read_fence(self) -> None:
        f = p13(LOAD + READ + "    fence.proxy.async.shared::cta;\n")
        self.assertEqual((f.refusals, f.p1, f.cta_threads), ([], ["P1-3"], 128))
        names = [
            e["ev"]
            for e in events(f, role=W0)
            if e["ev"] not in ("bar_init", "arrive", "expect_tx", "gload")
        ]
        self.assertEqual(
            names,
            ["warp_sync", "smem_write", "tma_load", "wait", "smem_read", "proxy_fence"],
        )
        (x,) = events(f, "smem_write")
        (t,) = events(f, "tma_load")
        self.assertEqual(
            (x["proxy"], x["async"], x["bar"], x["idx"]),
            ("async", True, t["bar"], t["idx"]),
        )
        (r,) = events(f, "smem_read", role=W13)
        # every thread of the part: one event over its 96 threads, no warp and no mask
        self.assertEqual(
            (r["sym"], r["bytes"], r["offsets"]["shape"]), ("smem", 16, [96])
        )
        self.assertFalse({"warp", "lane", "mask", "cta"} & r.keys())
        (p,) = events(f, "proxy_fence", role=W13)
        self.assertFalse(
            {"warp", "lane", "cluster"} & p.keys()
        )  # .shared::cta, every thread
        self.assertEqual(kir_errors(f), [])
        self.assertEqual(T.p1_top(f), {"p1": ["P1-3"], "cta_threads": 128})

    def test_absent_outside_p1_3(self) -> None:
        body = LOAD + READ + "    fence.proxy.async;\n" + STORE
        f = run(PRE + body + "\n    ret;\n", threads=128, p1=["P1-2"])
        self.assertEqual((f.refusals, f.p1), ([], ["P1-2"]))
        self.assertEqual((events(f, "smem_read"), events(f, "proxy_fence")), ([], []))
        self.assertFalse(any("proxy" in e or "every" in e for e in events(f)))
        p0 = run(PRE + body + "\n    ret;\n", threads=128)
        self.assertEqual(p0.p1, [])
        self.assertFalse(
            {"smem_read", "proxy_fence", "smem_write"} & {e["ev"] for e in events(p0)}
        )

    def test_spin_reads_its_word(self) -> None:
        # a spin on shared memory of thread 0 (regions.Spin, translated as nothing): its
        # load is the smem_read of its word by thread 0, once where the spin is; pruned
        # where no landing meets the word, and none in the P0 pass
        spin = ("    @!%p5 bra SKIP;\nSPIN:\n    ld.acquire.cta.shared::cta.u32 %r40, [%r10+64];\n"
                "    setp.eq.s32 %p21, %r40, 0;\n    @%p21 bra SPIN;\nSKIP:\n")  # fmt: skip
        f = p13(LOAD + spin)
        self.assertEqual((f.refusals, [s["role"] for s in f.spins]), ([], [W0]))
        (r,) = events(f, "smem_read")
        self.assertEqual((r["bytes"], r["offsets"]["a"]["v"], r["warp"]["v"], r["lane"]["v"]),
                         (4, 64, 0, 0))  # fmt: skip
        self.assertEqual(kir_errors(f), [])
        # its address computed in the loop before the load (the same on every trip)
        inside = spin.replace(
            "SPIN:\n", "SPIN:\n    mov.u32 %r41, smem;\n    add.s32 %r42, %r41, 64;\n"
        )
        f = p13(LOAD + inside.replace("[%r10+64]", "[%r42]"))
        (r,) = events(f, "smem_read")
        self.assertEqual((f.refusals, r["offsets"]["a"]["v"]), ([], 64))
        f = p13(LOAD + spin.replace("[%r10+64]", "[%r10+3000]"))
        self.assertEqual((f.refusals, events(f, "smem_read")), ([], []))
        p0 = run(PRE + LOAD + spin + "\n    ret;\n", threads=128)
        self.assertEqual((p0.refusals, events(p0, "smem_read")), ([], []))

    def test_reading_threads(self) -> None:
        # lane 0 of each warp: one event with a mask; the elected lane of warp 0: one thread
        f = p13(LOAD + "    @%p4 ld.shared.u32 %r30, [%r6];\n")
        (r,) = events(f, "smem_read", role=W13)
        self.assertEqual((r["bytes"], r["mask"]["shape"], r["mask"]["w"]), (4, [96], 1))
        self.assertNotIn("warp", r)
        self.assertEqual(kir_errors(f), [])
        f = p13(LOAD + "    @%p3 ld.shared.u32 %r30, [%r10+16];\n")
        (r,) = events(f, "smem_read")
        self.assertEqual(
            (r["warp"]["v"], "lane" in r, r["offsets"]["a"]["v"]), (0, False, 16)
        )
        self.assertEqual(kir_errors(f), [])

    def test_ldmatrix_and_generic_ld(self) -> None:
        # .x2: 16 rows, lanes 0-15 give their addresses (a mask of the role's threads)
        f = p13(
            LOAD + "    ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%r30, %r31}, [%r6];\n"
        )
        (r,) = events(f, "smem_read", role=W13)
        self.assertEqual((r["bytes"], r["mask"]["shape"]), (16, [96]))
        f = p13(
            LOAD
            + "    ldmatrix.sync.aligned.m8n16.x1.shared.b8x16.b4x16_p64 {%r30}, [%r6];\n"
        )
        self.assertIn("P1-3: ldmatrix.sync.aligned.m8n16", refusal(f))
        gen = "    cvt.u64.u32 %rd4, %r6;\n    cvta.shared.u64 %rd5, %rd4;\n    ld.u32 %r41, [%rd5];\n"
        f = p13(LOAD + gen)
        self.assertEqual(f.refusals, [])
        self.assertEqual([r["bytes"] for r in events(f, "smem_read", role=W13)], [4])

    def test_fences(self) -> None:
        cases = [("fence.proxy.async", True), ("fence.proxy.async.shared::cluster", True),
                 ("fence.proxy.async.shared::cta", False)]  # fmt: skip
        for fence, cluster in cases:
            with self.subTest(fence=fence):
                (p,) = events(
                    p13(LOAD + READ + f"    {fence};\n"), "proxy_fence", role=W13
                )
                self.assertEqual(p.get("cluster", False), cluster)
        # .global orders no shared memory: no event
        self.assertEqual(
            events(p13(LOAD + READ + "    fence.proxy.async.global;\n"), "proxy_fence"),
            [],
        )
        # one thread's fence: its warp (the elected lane: no lane)
        (p,) = events(
            p13(LOAD + READ + "    @%p3 fence.proxy.async.shared::cta;\n"),
            "proxy_fence",
        )
        self.assertEqual((p["warp"]["v"], "lane" in p), (0, False))
        uni = "    fence.proxy.async::generic.release.sync_restrict::shared::cta.cluster;\n"
        self.assertIn(
            "P1-3: fence.proxy.async::generic.release", refusal(p13(LOAD + uni))
        )
        f = p13(LOAD + DATA + "    @%p20 fence.proxy.async.shared::cta;\n")
        self.assertIn(
            "P1-3: fence.proxy.async.shared under a predicate that depends on data",
            refusal(f),
        )

    def test_every(self) -> None:
        init = "    @%p3 mbarrier.init.shared::cta.b64 [%r10+4104], 4;\n"
        arrive = "mbarrier.arrive.shared::cta.b64 _, [%r10+4104];\n"
        f = p13(LOAD + READ + init + "    " + arrive)  # every thread
        self.assertEqual(
            [a.get("every") for a in events(f, "arrive", role=W13)], [True]
        )
        f = p13(
            LOAD + READ + init + "    bar.warp.sync -1;\n    @%p4 " + arrive
        )  # lane 0 per warp
        self.assertEqual(
            [a.get("every") for a in events(f, "arrive", role=W13)], [True]
        )
        f = p13(LOAD + READ + init + "    @%p4 " + arrive)  # no warp sync before it
        self.assertEqual(
            [a.get("every") for a in events(f, "arrive", role=W13)], [None]
        )
        self.assertEqual(kir_errors(f), [])

    def test_swizzle_by_a_value_per_thread(self) -> None:
        # the xor term (w srem 8) << 4, w the warp index through LLVM's srem idiom, has one
        # value per thread, all below smem2's 1024-byte alignment: the read's address is
        # exact (a CuTe epilogue's swizzled tile row); at 16-byte alignment, or with a term
        # from the lane elect.sync picks, it stays refused
        term = """    shr.s32 %r72, %r3, 31;
    shr.u32 %r73, %r72, 29;
    add.s32 %r74, %r3, %r73;
    and.b32 %r75, %r74, 268435448;
    sub.s32 %r76, %r3, %r75;
    shl.b32 %r77, %r76, 4;
"""
        read = """    mov.u32 %r70, smem2;
    @%p3 cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%r70+2048], [%rd1], 1024, [%r10+4096];
{term}    add.s32 %r78, %r70, 2048;
    shl.b32 %r79, %r4, 4;
    add.s32 %r80, %r78, %r79;
    xor.b32 %r81, %r80, %r77;
    ld.shared.v4.u32 {{%r30, %r31, %r32, %r33}}, [%r81];
"""

        def p13_at(align, t=term):
            return run(PRE + LOAD + read.format(term=t) + "\n    ret;\n", threads=128,
                       extra=f".shared .align {align} .b8 smem2[8192];", **P13)  # fmt: skip

        f = p13_at(1024)
        self.assertEqual(f.refusals, [])
        got = []
        for r in (W0, W13):
            (rd,) = [e for e in events(f, "smem_read", role=r) if e["sym"] == "smem2"]
            got += _tvalues(rd["offsets"])
        want = [(2048 + 16 * (t % 32)) ^ (16 * (t // 32 % 8)) for t in range(128)]
        self.assertEqual(got, want)
        self.assertEqual(kir_errors(f), [])
        no = "ld.shared at an address that is no shared-memory symbol plus an offset"
        self.assertIn(no, refusal(p13_at(16)))
        elected = "    elect.sync %r51|%p21, -1;\n    shl.b32 %r77, %r51, 6;\n"
        self.assertIn(no, refusal(p13_at(1024, elected)))

    def test_shared_offset_from_a_pointer_difference(self) -> None:
        # an inline asm computes a shared offset from a global pointer: smem +
        # trunc((x + 16 tid) - x), or ((x + 8 tid) - x) << 1 (mem.difference)
        read = """
    mul.wide.u32 %rd60, %r1, STEP;
    add.s64 %rd61, %rd1, %rd60;
    sub.s64 %rd62, %rd61, %rd1;
    cvt.u32.u64 %r60, %rd62;
SHIFT    add.u32 %r61, %r60, %r10;
    ld.shared.v4.b32 {%r30, %r31, %r32, %r33}, [%r61];
"""
        for step, shift in (("16", ""), ("8", "    shl.b32 %r60, %r60, 1;\n")):
            with self.subTest(step=step):
                body = read.replace("STEP", step).replace("SHIFT", shift)
                f = p13(LOAD + body)
                self.assertEqual(f.refusals, [])
                got = []
                for r in (W0, W13):
                    (rd,) = events(f, "smem_read", role=r)
                    got += _tvalues(rd["offsets"])
                self.assertEqual(got, [16 * t for t in range(128)])
                self.assertEqual(kir_errors(f), [])
        # a difference of two tensors' pointers stays an address (the tensors' distance
        # is not known): refused as before
        two = read.replace("STEP", "16").replace("SHIFT", "").replace(
            "    sub.s64 %rd62, %rd61, %rd1;", "    ld.param.u64 %rd63, [k_param_1];\n"
            "    sub.s64 %rd62, %rd61, %rd63;")  # fmt: skip
        no = "ld.shared at an address that is no shared-memory symbol plus an offset"
        self.assertIn(no, refusal(p13(LOAD + two, ptrs=("x", "y"))))

    def test_every_in_a_p1_2_kir(self) -> None:
        # KIR change 39: a KIR that names P1-2 but not P1-3 (a bulk store, no P1-3 event)
        # carries `every` too
        init = "    @%p3 mbarrier.init.shared::cta.b64 [%r10+4104], 4;\n"
        arrive = "mbarrier.arrive.shared::cta.b64 _, [%r10+4104];\n"
        for body, want in (
            ("    " + arrive, True),  # every thread
            ("    bar.warp.sync -1;\n    @%p4 " + arrive, True),  # lane 0 per warp
            ("    @%p4 " + arrive, None),  # no warp sync before it
        ):
            with self.subTest(body=body):
                f = run(
                    PRE + LOAD + init + body + STORE + "\n    ret;\n",
                    threads=128,
                    p1=["P1-2"],
                )
                self.assertEqual(
                    [a.get("every") for a in events(f, "arrive", role=W13)], [want]
                )
                self.assertEqual(kir_errors(f), [])

    def test_every_after_the_bindings_of_its_fields(self) -> None:
        # the lane elect.sync picks in each warp (reached by a branch on the negated
        # predicate) arrives on the other CTA's barrier: the `let`s of its CTA rank come
        # between the warp sync and the arrive, and are no events
        remote = """    mov.u32 %r60, %cluster_ctarank;
    xor.b32 %r61, %r60, 1;
    mapa.shared::cluster.u32 %r62, %r10, %r61;
    elect.sync %r51|%p21, -1;
    not.pred %p22, %p21;
    @%p22 bra SKIP;
    mbarrier.arrive.release.cta.shared::cluster.b64 _, [%r62+4104], 1;
SKIP:
"""
        init = "    @%p3 mbarrier.init.shared::cta.b64 [%r10+4104], 4;\n"
        f = run(PRE + LOAD + READ + init + remote + "\n    ret;\n", threads=128,
                cluster=(2, 1, 1), **P13)  # fmt: skip
        self.assertEqual(f.refusals, [])
        got = [(a.get("every"), "cta" in a) for r in (W0, W13)
               for a in events(f, "arrive", role=r) if a.get("bar") == "mbar_4104"]  # fmt: skip
        self.assertEqual(got, [(True, True), (True, True)])
        # a member mask other than the full warp is refused
        f = p13(LOAD + READ + init + "    elect.sync %r51|%p21, 0xffff;\n")
        self.assertIn(
            "elect.sync with a member mask other than the full warp", refusal(f)
        )

    def test_cp_async_is_generic(self) -> None:
        f = p13(LOAD + "    cp.async.cg.shared.global [%r6], [%rd1], 16;\n")
        ws = [w for w in events(f, "smem_write", role=W13) if "proxy" not in w]
        self.assertEqual([(w["async"], w["bytes"]) for w in ws], [(True, 16)])

    def test_pruning(self) -> None:
        f = p13(LOAD + "    ld.shared.v4.b32 {%r30, %r31, %r32, %r33}, [%r6+8192];\n")
        self.assertEqual((f.refusals, events(f, "smem_read")), ([], []))
        f = p13(LOAD + DATA + "    @%p20 ld.shared.u32 %r30, [%r6];\n")
        self.assertIn("P1-3: a shared-memory read under a predicate that depends on data may "
                      "overlap an async-proxy write", refusal(f))  # fmt: skip
        f = p13(LOAD + DATA + "    @%p20 ld.shared.u32 %r30, [%r6+8192];\n")
        self.assertEqual((f.refusals, events(f, "smem_read")), ([], []))

    def test_objects_in_a_bounded_landing(self) -> None:
        # a landing with static bounds [0, 8192) that meets the mbarrier object at +4096 and
        # tcgen05.alloc's slot at +5000: their runs go to its `misses`, checked per input (U5
        # where the landing's bytes meet one), instead of a refusal; the landing stays though
        # no generic access may meet it; an object without static bounds stays refused
        body = LOAD.replace("[%r10], [%rd1], 2048", "[%r10], [%rd1], 8192").replace(
            "expect_tx.shared::cta.b64 _, [%r10+4096], 2048",
            "expect_tx.shared::cta.b64 _, [%r10+4096], 8192",
        )
        alloc = "    @%p11 tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%r10+5000], 32;\n"
        f = p13(body + alloc)
        self.assertEqual(f.refusals, [])
        (x,) = [w for w in events(f, "smem_write") if w.get("proxy")]
        self.assertEqual(
            [(m["lo"], m["hi"]) for m in x["misses"]], [(4096, 4104), (5000, 5004)]
        )
        self.assertIn("an mbarrier object", x["misses"][0]["what"])
        self.assertIn("tcgen05.alloc's address slot", x["misses"][1]["what"])
        self.assertEqual(kir_errors(f), [])
        # a landing that misses them keeps no `misses`
        f = p13(LOAD + READ + alloc.replace("+5000", "+6000"))
        self.assertEqual(f.refusals, [])
        self.assertFalse(any("misses" in w for w in events(f, "smem_write")))
        unbounded = alloc.replace("[%r10+5000]", "[%r42]").replace(
            "    @%p11",
            "    ld.param.b32 %r40, [k_param_1];\n    add.s32 %r42, %r10, %r40;\n    @%p11",
        )
        self.assertIn("P1-3: tcgen05.alloc's address slot may overlap an async-proxy access",
                      refusal(p13(body + unbounded)))  # fmt: skip

    def test_unbounded_landing_misses(self) -> None:
        # a landing at smem + 16 n (no static bounds) may meet the mbarrier object at +4096 and
        # a read under a data predicate: their runs go to its `misses` (kir.md change 24),
        # checked per input (as a bounded landing's they meet, above)
        unbounded = LOAD.replace(
            "    @%p3 cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%r10], ",
            "    ld.param.b32 %r40, [k_param_1];\n    shl.b32 %r41, %r40, 4;\n    add.s32 %r42, %r10, %r41;\n"
            "    @%p3 cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%r42], ",
        )
        f = p13(
            unbounded + READ + DATA + "    @%p20 ld.shared.u32 %r30, [%r10+6000];\n"
        )
        self.assertEqual(f.refusals, [])
        (x,) = [w for w in events(f, "smem_write") if w.get("proxy")]
        self.assertEqual(
            [(m["lo"], m["hi"]) for m in x["misses"]], [(4096, 4104), (6000, 6004)]
        )
        self.assertIn("an mbarrier object", x["misses"][0]["what"])
        self.assertIn("under a data predicate", x["misses"][1]["what"])
        self.assertEqual(kir_errors(f), [])
        # a store source without static bounds gets its `misses` in a P1-3 pass too
        store = STORE.replace("[%rd1], [%r10+1024], 2048", "[%rd1], [%r42], 2048")
        f = p13(unbounded + store)
        (b,) = events(f, "bulk_store")
        self.assertEqual([(m["lo"], m["hi"]) for m in b["misses"]], [(4096, 4104)])


# Triton's CLC: try_cancel by thread 0 into smem+16 on the mbarrier at smem, every thread
# waits and reads the response (ld.shared.b128) and queries it
CLC = """
    @%p5 mbarrier.init.shared::cta.b64 [%r10], 1;
    mov.b32 %r30, 0;
    @%p5 mbarrier.arrive.expect_tx.shared::cta.b64 _, [%r10], 16;
    @%p5 clusterlaunchcontrol.try_cancel.async.shared::cta.mbarrier::complete_tx::bytes.multicast::cluster::all.b128 [%r10+16], [%r10];
{
    .reg .pred P1;
WAIT:
    mbarrier.try_wait.parity.shared::cta.b64 P1, [%r10], %r30;
    @!P1 bra.uni WAIT;
}
{
    .reg .b128 clc_result;
    .reg .pred p1;
    ld.shared.b128 clc_result, [%r10+16];
    clusterlaunchcontrol.query_cancel.is_canceled.pred.b128 p1, clc_result;
}
"""


class ClcResponse(unittest.TestCase):
    def test_landing_names_its_mbarrier(self) -> None:
        f = p13(CLC)
        self.assertEqual((f.refusals, f.p1), ([], ["P1-3"]))
        (x,) = events(f, "smem_write")
        (t,) = events(f, "tma_load")
        self.assertEqual(
            (x["proxy"], x["bytes"], x["bar"], x["idx"]),
            ("async", 16, t["bar"], t["idx"]),
        )
        self.assertEqual({r["bytes"] for r in events(f, "smem_read")}, {16})
        self.assertEqual(kir_errors(f), [])

    def test_multicast_names_each_cta_slot(self) -> None:
        # in a 2-CTA cluster the response lands in both CTAs, each completing on its CTA's
        # mbarrier: one landing per CTA naming that slot with `cta` (P1-3 only)
        f = p13(CLC, cluster=(2, 1, 1))
        self.assertEqual(f.refusals, [])
        ws = events(f, "smem_write")
        self.assertEqual(
            [(w["cta"]["v"], "bar" in w, w["proxy"]) for w in ws],
            [(0, True, "async"), (1, True, "async")],
        )
        self.assertEqual(kir_errors(f), [])
        p12 = run(
            PRE + CLC + STORE + "\n    ret;\n",
            threads=128,
            cluster=(2, 1, 1),
            p1=["P1-2"],
        )
        self.assertEqual(
            (p12.refusals, events(p12, "smem_write")), ([], [])
        )  # P1-2: not an event


def translate_p1(body: str, threads: int = 128):
    params = [{"ptx": "k_param_0", "kind": "ptr", "name": "x", "size": 8, "fields": {}, "off_param": None},
              {"ptx": "k_param_1", "kind": "scalar", "name": "n", "size": 4, "fields": {}}]  # fmt: skip
    pol = T.policy(
        "ttgir",
        src_root="/src",
        params=params,
        tensors={"x": {"elem_bytes": 4, "float": False}},
    )
    rec = {"block": [threads, 1, 1], "cluster": [1, 1, 1]}
    return T.translate_p1(
        kernel(PRE + body + "\n    ret;\n", threads=threads), "k", [rec], pol
    )


class TranslateP1(unittest.TestCase):
    def test_p1_3_refusal_keeps_p1_2(self) -> None:
        uni = "    fence.proxy.async::generic.release.sync_restrict::shared::cta.cluster;\n"
        facts, results = translate_p1(LOAD + READ + uni + STORE)
        self.assertEqual(facts.p1, ["P1-2"])
        self.assertEqual(results["P1-2"], ("kir", ""))
        self.assertEqual(results["P1-3"][0], "gap")
        self.assertIn("uni-directional proxy fence", results["P1-3"][1])
        self.assertEqual(T.p1_spec_of(results["P1-3"][1]), "P1-3")

    def test_none_without_async_proxy_access(self) -> None:
        facts, results = translate_p1(READ)
        self.assertIsNone(facts)
        self.assertEqual(results["P1-3"], ("none", T.p1specs.NONE["P1-3"]))


if __name__ == "__main__":
    unittest.main()
