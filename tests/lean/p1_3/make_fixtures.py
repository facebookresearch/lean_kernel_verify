# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Writes the P1-3 Lean fixtures of tests/lean/p1_3 (P1 KIR with "p1": ["P1-3"],
references/kir.md change 24). Each fixture is a small hand-made kernel; its inputs select
the variant (param MODE) and the trip count (T tiles). Expected verdicts:
tests/lean/p1_3/expected.txt; run by tests/lean/run_all.sh, which writes them into
$LKV_TEST_OUT/gen/p1_3.

    python3 -I tests/lean/p1_3/make_fixtures.py OUT_DIR    # writes OUT_DIR/<fixture>.kir.json

The fixtures model the patterns P1-3 was written for: a shared-memory slot that a 4-warp
consumer reads with generic loads and releases through an mbarrier every thread arrives on,
and that a producer refills with a TMA load (`slot_reuse`: unfenced, the fence on the
reader side before the release, on the issuer side after the wait, before the wait, by one
lane only, a release whose arrivals are not every thread's, the read before the landing's
wait, a named barrier used with two counts, a stopped role trace); a staging buffer written
by an epilogue and stored with a TMA store (`write_store`: the fence after the writes, on
the store's issuer after the barrier, by the issuer before the barrier, none); a multicast
TMA load into a 2-CTA cluster whose landings complete on each destination's mbarrier
(`multicast`: one tile, the fence on each reader, a cluster-scope and a CTA-scope fence on
the issuer); a CTA that reads its peer's slot through DSMEM (`remote_read`: a CTA-scope
and a cluster-scope fence on the reader); the issuing thread's identity (`lane_identity`: a
fixed lane's read and an elected lane's fence and copy, a warp sync between them); a read
after a wait that never returns (`blocked`); a generic write that lands later (a cp.async)
before a TMA load into its bytes (`timed`); a landing and a store source without static bounds
with the `misses` the frontend gives them (`misses`); a Triton TMA block of two messages whose
one tma_load follows both landings, or a later landing that names no slot (`block_messages`);
a 2-CTA response that a split consumer releases from one thread after a named barrier of its
two roles (`named_release`: exact, none, not exact); a response each CTA of a cluster arms for
itself and rank 0 relays to both, as TLX's CLC with clusters (`clc_relay`: one round, three
rounds fenced, unfenced, without the wait for the readers' releases);
a slot whose mbarrier is initialized again after its inval per tile (`reinit_slot`);
a copy into the peer CTA (`peer_copy`); three CTAs exchanging partial sums through a ring of
two receive slots, whose reuse only the landings' phases order (`peer_rounds`: fenced,
unfenced, all copies issued ahead of the waits); a peer's copies that only their phases show
complete before the reads, as a lander attribution proves them (`phase_landing`: by the phase,
a read of the next round's bytes, the copies issued ahead); plain accesses classified once per
class, which accesses of two threads, of the async access's own role, of a role with a fence of
one thread or across a fence are not (`classes`).
"""

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.dont_write_bytecode = True  # keep the source tree free of __pycache__
sys.path.insert(0, str(HERE.parent))
from kirgen import (  # noqa: E402
    arrive,
    b,
    c,
    cmp,
    ev,
    for_,
    if_,
    inp,
    mode_is,
    nbar,
    role,
    var,
    wait,
    write,
)

SYM = "smem"


def when(cond, body, loc):
    return if_(cond, body, [], loc)


def splat(x, n=1):
    return {"t": "splat", "shape": [n], "w": 32, "a": x}


def lanes_offsets(n, step, base=None):
    """Byte offsets base + step * t for t < n (one per reading thread)."""
    t = {
        "t": "bin",
        "o": "mul",
        "a": {"t": "range", "start": 0, "end": n, "shape": [n], "w": 32},
        "b": splat(c(step), n),
        "shape": [n],
        "w": 32,
    }
    if base is None:
        return t
    return {"t": "bin", "o": "add", "a": t, "b": splat(base, n), "shape": [n], "w": 32}


def below(n, k):
    """A mask over n reading threads: thread t reads iff t < k."""
    t = {"t": "range", "start": 0, "end": n, "shape": [n], "w": 32}
    return {"t": "cmp", "o": "ult", "a": t, "b": splat(c(k), n), "shape": [n], "w": 1}


def read(loc, n=128, step=8, base=None, warp=None, lane=None, cta=None, mask=None):
    """An smem_read of `step` bytes per thread at base + step t, t < n (some threads of the
    role: no warp), or by one thread; with `mask`, of the threads it holds for."""
    e = ev("smem_read", loc, sym=SYM, offsets=lanes_offsets(n, step, base), bytes=step)
    if mask is not None:
        e["mask"] = mask
    if warp is not None:
        e["warp"] = c(warp)
        if lane is not None:
            e["lane"] = c(lane)
    if cta is not None:
        e["cta"] = cta
    return e


def fence(loc, warp=None, lane=None, cluster=False):
    e = ev("proxy_fence", loc)
    if warp is not None:
        e["warp"] = c(warp)
        if lane is not None:
            e["lane"] = c(lane)
    if cluster:
        e["cluster"] = True
    return e


def landing(off, nbytes, loc, bar="full", cta=None, warp=0, idx=None, lane=None):
    """The async-proxy landing of a copy issued by the elected lane of `warp` (with `lane`: by
    that lane), completing on `bar`[idx] (idx 0 by default; with `cta`: that CTA's)."""
    e = ev("smem_write", loc, sym=SYM, offsets=splat(off), mask=None, bytes=nbytes,
           warp=c(warp), proxy="async", bar=bar, idx=c(0) if idx is None else idx)  # fmt: skip
    if lane is not None:
        e["lane"] = c(lane)
    e["async"] = True
    if cta is not None:
        e["cta"] = cta
    return e


def tma_load(loc, bar="full", cta_mask=None):
    e = ev("tma_load", loc, desc="src", coords=[c(0)], bar=bar, idx=c(0))
    if cta_mask is not None:
        e["cta_mask"] = cta_mask
    return e


def write1(off, nbytes, loc, warp, lane=None, async_=False):
    e = ev("smem_write", loc, sym=SYM, offsets=splat(off), mask=None, bytes=nbytes,
           warp=warp)  # fmt: skip
    if lane is not None:
        e["lane"] = lane
    if async_:
        e["async"] = True
    return e


def write_threads(base, loc, threads=128):
    """Every thread t of a role writes 16 bytes at base + 16 t (st.shared.v4)."""
    t = var("t")
    return for_("t", c(0), c(threads),
                [write1(b("add", base, b("mul", t, c(16))), 16, loc, b("udiv", t, c(32)),
                        b("urem", t, c(32)))], loc)  # fmt: skip


def every_arrive(bar, n, loc, cta=None, every=True):
    """An arrive of every thread of the role (`threads_per_issue` 1: n arrivals)."""
    e = arrive(bar, loc)
    e["n"] = n
    if every:
        e["every"] = True
    if cta is not None:
        e["cta"] = cta
    return e


def store(src, nbytes, loc, warp=0):
    return ev(
        "bulk_store", loc, kind="tensor", warp=c(warp), sym=SYM, src=src, bytes=nbytes
    )


SRC = {"name": "src", "kind": "desc", "elem_bytes": 4, "shape": [c(256)], "strides": [c(1)],
       "box": [256], "segments": None, "role": "input", "metadata": False}  # fmt: skip


def kernel(
    name, roles, inputs, params, barriers=(), grid=1, cta_threads=None, cluster=None
):
    out = {
        "kir_version": 1,
        "kernel": name,
        "source": f"tests/lean/p1_3/{name}.kir.json",
        "ir": "ptx",
        "grid": [c(grid), c(1), c(1)],
        "params": [{"name": p, "type": "i32"} for p in params],
        "tensors": [SRC],
        "barriers": [
            {"name": x[0], "count": c(x[1]), "num": c(x[2] if len(x) > 2 else 1)}
            for x in barriers
        ],  # fmt: skip
        "roles": roles,
        "p1": ["P1-3"],
        "case": {"name": name, "inputs": inputs},
    }
    if cta_threads is not None:
        out["cta_threads"] = cta_threads
    if cluster is not None:
        out["cluster"] = cluster
    return out


def prod_parity(i):
    """The producer's wait parity on an empty barrier at tile i: (i & 1) ^ 1."""
    return b("xor", b("and", i, c(1)), c(1))


# ------------------------------------------------------------------ a reused slot


def slot_reuse():
    """Role prod (1 warp): per tile i of T, waits `empty` (producer parity), expects 1024
    bytes on `full`, arrives and issues a 1024-byte TMA load into the slot [0, 1024) (its
    landing names `full`). Role cons (4 warps): per tile waits `full`, its threads read the
    slot (8 bytes each: generic loads), and every thread arrives on `empty` (count 128,
    `every`). MODE: 0 no fence (the next tile's TMA may overwrite what the last tile's reads
    still read: F1 from the second tile on); 1 the consumers fence after the reads, before
    the release (reader side: PASS); 2 prod's elected lane fences after the wait, before the
    copy (issuer side: PASS); 3 that fence before the wait (F1); 4 only lane 0 of warp 0 of
    the consumers fences (the other readers are not fenced unless the KIR's unknown reading
    threads are lane 0: undecided, U2); 5 as 1 but the arrive is not marked `every` (the
    KIR does not say which threads arrive: the readers precede the copy only in the lock
    reading, U1); 6 the consumers read before their wait (the copy races with the read: F2,
    and F1); 7 as 0 with a named barrier of cons used with two counts (the F1 pairs are
    undecided); 8 as 1 with an `assume` that does not hold in cons after its loop (a
    stopped trace: undecided); 9 as 0 with a read mask that no thread holds (nothing read:
    PASS); 10 as 0 with a read mask of the first 64 threads (F1)."""
    f = "slot_reuse.py"
    i = var("i")
    prod_body = [
        when(mode_is(3), [fence(f"{f}:3", warp=0)], f"{f}:3"),
        wait("empty", prod_parity(i), f"{f}:4"),
        when(mode_is(2), [fence(f"{f}:5", warp=0)], f"{f}:5"),
        ev("expect_tx", f"{f}:6", bar="full", idx=c(0), bytes=c(1024)),
        arrive("full", f"{f}:6"),
        landing(c(0), 1024, f"{f}:7"),
        tma_load(f"{f}:7"),
    ]
    cons_body = [
        when(mode_is(6), [read(f"{f}:12")], f"{f}:12"),
        wait("full", b("and", i, c(1)), f"{f}:13"),
        when(b("and", cmp_ne(6), b("and", cmp_ne(9), cmp_ne(10), 1), 1), [read(f"{f}:14")],
             f"{f}:14"),
        when(mode_is(9), [read(f"{f}:14", mask=below(128, 0))], f"{f}:14"),
        when(mode_is(10), [read(f"{f}:14", mask=below(128, 64))], f"{f}:14"),
        when(mode_is(1, 5, 8), [fence(f"{f}:15")], f"{f}:15"),
        when(mode_is(4), [fence(f"{f}:16", warp=0, lane=0)], f"{f}:16"),
        if_(mode_is(5), [every_arrive("empty", 128, f"{f}:17", every=False)],
            [every_arrive("empty", 128, f"{f}:17")], f"{f}:17"),
    ]  # fmt: skip
    tail = [
        when(mode_is(7), [nbar(3, 128, f"{f}:19"), nbar(3, 64, f"{f}:20")], f"{f}:19"),
        when(mode_is(8), [{"op": "assume", "cond": mode_is(0), "msg": "the tail is not reached",
                           "loc": f"{f}:21"}], f"{f}:21"),
    ]  # fmt: skip
    roles = [
        role("prod", 1, [for_("i", c(0), var("T"), prod_body, f"{f}:2")]),
        role("cons", 4, [for_("i", c(0), var("T"), cons_body, f"{f}:11")] + tail),
    ]
    inputs = [
        inp("unfenced_1", MODE=0, T=1),
        inp("unfenced_2", MODE=0, T=2),
        inp("unfenced_3", MODE=0, T=3),
        inp("reader_fence_3", MODE=1, T=3),
        inp("issuer_fence_3", MODE=2, T=3),
        inp("fence_before_wait_2", MODE=3, T=2),
        inp("one_lane_fence_2", MODE=4, T=2),
        inp("not_every_2", MODE=5, T=2),
        inp("read_before_wait_2", MODE=6, T=2),
        inp("two_counts_2", MODE=7, T=2),
        inp("stopped_2", MODE=8, T=2),
        inp("masked_none_2", MODE=9, T=2),
        inp("masked_half_2", MODE=10, T=2),
    ]
    return kernel("slot_reuse", roles, inputs, ("MODE", "T"),
                  barriers=(("full", 1), ("empty", 128)))  # fmt: skip


def ring_reuse():
    """A two-slot TMA ring: a reader fence must precede the slot's release."""
    f = "ring_reuse.py"
    i = var("i")
    slot = b("and", i, c(1))
    phase = b("and", b("udiv", i, c(2)), c(1))
    offset = b("mul", slot, c(1024))
    prod = [
        dict(wait("empty", b("xor", phase, c(1)), f"{f}:4"), idx=slot),
        ev("expect_tx", f"{f}:5", bar="full", idx=slot, bytes=c(1024)),
        dict(arrive("full", f"{f}:5"), idx=slot),
        landing(offset, 1024, f"{f}:6", idx=slot),
        dict(tma_load(f"{f}:6"), idx=slot),
    ]
    cons = [
        dict(wait("full", phase, f"{f}:10"), idx=slot),
        read(f"{f}:11", base=offset),
        when(mode_is(1), [fence(f"{f}:12")], f"{f}:12"),
        dict(every_arrive("empty", 128, f"{f}:13"), idx=slot),
        when(mode_is(2), [fence(f"{f}:14", cluster=True)], f"{f}:14"),
    ]
    roles = [
        role("prod", 1, [for_("i", c(0), var("T"), prod, f"{f}:3")]),
        role("cons", 4, [for_("i", c(0), var("T"), cons, f"{f}:9")]),
    ]
    inputs = [
        inp("no_refill", MODE=0, T=2),
        inp("unfenced_refill", MODE=0, T=4),
        inp("fence_before_release", MODE=1, T=4),
        inp("cluster_fence_after_release", MODE=2, T=4),
    ]
    return kernel(
        "ring_reuse",
        roles,
        inputs,
        ("MODE", "T"),
        barriers=(("full", 1, 2), ("empty", 128, 2)),
    )


def cmp_ne(k):
    return {"e": "cmp", "o": "ne", "a": var("MODE"), "b": c(k), "w": 1}


def elected_release(warps=1):
    """`slot_reuse` with reader fences, whose consumers release the slot through the lane
    elect.sync picks in each warp: role cons (`warps` warps, `threads_per_issue` 1) per tile
    waits `full`, every thread reads the slot and fences, the warp syncs (elect.sync), and
    the elected lane of each warp arrives on `empty` (count `warps`: one arrive event of n
    `warps`). MODE: 0 that arrive with the KIR's `every` (the PTX translation's, change 24:
    one lane of each warp right after a warp sync), PASS; 1 without it. With one warp
    (`elected_release`) the warp sync alone shows every lane passed its reads (P1-2's warp
    syncs of a one-warp role): PASS too; with two (`elected_release_2w`) only the lockstep
    reading orders the readers of the other warp (U1). MODE 2 (two warps): only warp 0's
    elected lane arrives, with count 2 (not every warp's: no `every`): U1."""
    name = "elected_release" if warps == 1 else f"elected_release_{warps}w"
    f = f"{name}.py"
    i = var("i")
    prod_body = [
        wait("empty", prod_parity(i), f"{f}:4"),
        ev("expect_tx", f"{f}:6", bar="full", idx=c(0), bytes=c(1024)),
        arrive("full", f"{f}:6"),
        landing(c(0), 1024, f"{f}:7"),
        tma_load(f"{f}:7"),
    ]
    rel = every_arrive("empty", warps, f"{f}:17")
    plain = every_arrive("empty", warps, f"{f}:17", every=False)
    releases = if_(mode_is(1), [plain], [rel], f"{f}:17")
    if warps > 1:
        one = every_arrive("empty", warps, f"{f}:18", every=False)
        releases = if_(mode_is(2), [one], [releases], f"{f}:18")
    cons_body = [
        wait("full", b("and", i, c(1)), f"{f}:13"),
        read(f"{f}:14", n=32 * warps),
        fence(f"{f}:15"),
        ev("warp_sync", f"{f}:16"),
        releases,
    ]
    roles = [
        role("prod", 1, [for_("i", c(0), var("T"), prod_body, f"{f}:2")]),
        role("cons", warps, [for_("i", c(0), var("T"), cons_body, f"{f}:11")]),
    ]
    inputs = [inp("every_3", MODE=0, T=3), inp("not_every_3", MODE=1, T=3)]
    if warps > 1:
        inputs.append(inp("one_warp_3", MODE=2, T=3))
    return kernel(name, roles, inputs, ("MODE", "T"),
                  barriers=(("full", 1), ("empty", warps)))  # fmt: skip


# ------------------------------------------------------------------ a staging buffer


def write_store():
    """A 4-warp epilogue (128 threads, `cta_threads` 128): per tile, it waits `.read` for the
    last store and syncs (bar.sync 1, 128), every thread writes 16 bytes of the staging buffer
    [0, 2048), the warps sync again and the elected lane of warp 0 TMA-stores the buffer and
    commits. MODE: 0 every thread fences after its writes, before the sync (PASS); 1 no fence
    (the writes happen before the store, unfenced: F1); 2 the store's issuer fences after the
    sync (issuer side: PASS); 3 the issuer fences before the sync (the other warps' writes do
    not precede it: F1; warp 0's other lanes: U2)."""
    f = "write_store.py"
    body = [
        ev("bulk_wait", f"{f}:3", n=0, read=True),
        nbar(1, 128, f"{f}:3"),
        write_threads(c(0), f"{f}:4"),
        when(mode_is(0), [fence(f"{f}:5")], f"{f}:5"),
        when(mode_is(3), [fence(f"{f}:6", warp=0)], f"{f}:6"),
        nbar(1, 128, f"{f}:7"),
        when(mode_is(2), [fence(f"{f}:8", warp=0)], f"{f}:8"),
        store(c(0), 2048, f"{f}:9"),
        ev("bulk_commit", f"{f}:9"),
    ]
    roles = [role("epi", 4, [for_("i", c(0), var("T"), body, f"{f}:2")])]
    inputs = [
        inp("fenced_3", MODE=0, T=3),
        inp("unfenced_1", MODE=1, T=1),
        inp("issuer_fence_3", MODE=2, T=3),
        inp("issuer_fence_before_bar_2", MODE=3, T=2),
    ]
    return kernel("write_store", roles, inputs, ("MODE", "T"), cta_threads=128)


# ------------------------------------------------------------------ a multicast load


def multicast():
    """A 2-CTA cluster. Role prod (1 warp) of rank 0: per tile i of T, waits `empty` of its CTA
    (count 256: both CTAs' consumers), expects 1024 bytes on and arrives on `full` of each
    CTA, and issues a multicast TMA load into the slot [0, 1024) of both CTAs (each landing
    names the destination CTA's `full`). Role cons (4 warps) of each CTA: per tile waits its
    `full`, reads its slot and every thread arrives on rank 0's `empty`. MODE: 0 no fence
    (F1 from the second tile on; one tile: each read follows its CTA's landing through that
    CTA's `full`, PASS); 1 the consumers fence (CTA scope) before their release (PASS); 2 the
    producer fences with cluster scope after its wait (PASS); 3 that fence with CTA scope
    (it orders only rank 0's shared memory: rank 1's reads F1)."""
    f = "multicast.py"
    i = var("i")
    rank = b("urem", {"e": "pid", "axis": 0, "w": 32}, c(2))
    prod_body = [
        wait("empty", prod_parity(i), f"{f}:4"),
        when(mode_is(2), [fence(f"{f}:5", warp=0, cluster=True)], f"{f}:5"),
        when(mode_is(3), [fence(f"{f}:5", warp=0)], f"{f}:5"),
    ]
    for d in (0, 1):
        e = ev("expect_tx", f"{f}:6", bar="full", idx=c(0), bytes=c(1024), cta=c(d))
        a = arrive("full", f"{f}:6")
        a["cta"] = c(d)
        prod_body += [e, a]
    prod_body += [landing(c(0), 1024, f"{f}:7", cta=c(0)), landing(c(0), 1024, f"{f}:7", cta=c(1)),
                  tma_load(f"{f}:7", cta_mask=c(3))]  # fmt: skip
    cons_body = [
        wait("full", b("and", i, c(1)), f"{f}:13"),
        read(f"{f}:14"),
        when(mode_is(1), [fence(f"{f}:15")], f"{f}:15"),
        every_arrive("empty", 128, f"{f}:16", cta=c(0)),
    ]
    roles = [
        role("prod", 1, [when({"e": "cmp", "o": "eq", "a": rank, "b": c(0), "w": 1},
                              [for_("i", c(0), var("T"), prod_body, f"{f}:3")], f"{f}:2")]),
        role("cons", 4, [for_("i", c(0), var("T"), cons_body, f"{f}:12")]),
    ]  # fmt: skip
    inputs = [
        inp("one_tile", grid=2, MODE=0, T=1),
        inp("unfenced_2", grid=2, MODE=0, T=2),
        inp("reader_fence_3", grid=2, MODE=1, T=3),
        inp("issuer_cluster_fence_3", grid=2, MODE=2, T=3),
        inp("issuer_cta_fence_2", grid=2, MODE=3, T=2),
    ]
    return kernel("multicast", roles, inputs, ("MODE", "T"), grid=2, cluster=[2, 1, 1],
                  barriers=(("full", 1), ("empty", 256)))  # fmt: skip


# ------------------------------------------------------------- a read of the peer's slot


def remote_read():
    """A 2-CTA cluster. Rank 0's role prod (1 warp): per tile, waits `empty` of its CTA (count
    128), expects and arrives on its `full` and issues a TMA load into its slot [0, 1024).
    Rank 1's role cons (4 warps): per tile waits rank 0's `full`, reads rank 0's slot through
    DSMEM (`cta` 0) and every thread arrives on rank 0's `empty`. MODE: 0 cons fences with
    CTA scope (its own CTA's shared memory, not rank 0's: F1 from the second tile on); 1 with
    cluster scope (PASS)."""
    f = "remote_read.py"
    i = var("i")
    rank = b("urem", {"e": "pid", "axis": 0, "w": 32}, c(2))
    is0 = {"e": "cmp", "o": "eq", "a": rank, "b": c(0), "w": 1}
    prod_body = [
        wait("empty", prod_parity(i), f"{f}:4"),
        ev("expect_tx", f"{f}:5", bar="full", idx=c(0), bytes=c(1024)),
        arrive("full", f"{f}:5"),
        landing(c(0), 1024, f"{f}:6"),
        tma_load(f"{f}:6"),
    ]
    w = wait("full", b("and", i, c(1)), f"{f}:13")
    w["cta"] = c(0)
    cons_body = [
        w,
        read(f"{f}:14", cta=c(0)),
        if_(
            mode_is(1), [fence(f"{f}:15", cluster=True)], [fence(f"{f}:15")], f"{f}:15"
        ),
        every_arrive("empty", 128, f"{f}:16", cta=c(0)),
    ]
    roles = [
        role("prod", 1, [when(is0, [for_("i", c(0), var("T"), prod_body, f"{f}:3")], f"{f}:2")]),
        role("cons", 4, [if_(is0, [], [for_("i", c(0), var("T"), cons_body, f"{f}:12")], f"{f}:11")]),
    ]  # fmt: skip
    inputs = [
        inp("cta_fence_2", grid=2, MODE=0, T=2),
        inp("cluster_fence_3", grid=2, MODE=1, T=3),
    ]
    return kernel("remote_read", roles, inputs, ("MODE", "T"), grid=2, cluster=[2, 1, 1],
                  barriers=(("full", 1), ("empty", 128)))  # fmt: skip


# ------------------------------------------------------------- the issuing thread


def lane_identity():
    """One 1-warp role: lane 0 reads [0, 64) of the slot, then (MODE) a fence, and the elected
    lane issues a TMA load into the slot (expect_tx, arrive, landing on `full`) and the role
    waits for it. MODE: 0 the elected lane fences (lane 0's read precedes the fence and the
    copy only if lane 0 is the elected lane: U2); 1 every lane fences (lane 0's fence precedes
    the copy of another thread: U2); 2 a warp sync after the read, then the elected lane
    fences (PASS); 3 no fence after the warp sync (F1)."""
    f = "lane_identity.py"
    body = [
        read(f"{f}:2", n=1, step=64, warp=0, lane=0),
        when(mode_is(2, 3), [ev("warp_sync", f"{f}:3")], f"{f}:3"),
        when(mode_is(0, 2), [fence(f"{f}:4", warp=0)], f"{f}:4"),
        when(mode_is(1), [fence(f"{f}:5")], f"{f}:5"),
        ev("expect_tx", f"{f}:6", bar="full", idx=c(0), bytes=c(1024)),
        arrive("full", f"{f}:6"),
        landing(c(0), 1024, f"{f}:7"),
        tma_load(f"{f}:7"),
        wait("full", c(0), f"{f}:8"),
    ]
    inputs = [
        inp("elected_fence", MODE=0),
        inp("every_lane_fence", MODE=1),
        inp("warp_sync_fence", MODE=2),
        inp("warp_sync_no_fence", MODE=3),
    ]
    return kernel("lane_identity", [role("w", 1, body)], inputs, ("MODE",),
                  barriers=(("full", 1),))  # fmt: skip


# ------------------------------------------------------------------ blocked, timed


def blocked():
    """Role a (1 warp) reads the slot [0, 1024) and role b (1 warp) issues a TMA load into it,
    unordered. MODE 0: a reads after a wait on `never`, which nothing arrives on (the ledger
    finds it blocked: in the lockstep model the read never runs, U4); 1: no such wait (F2)."""
    f = "blocked.py"
    a_body = [
        when(mode_is(0), [wait("never", c(0), f"{f}:2")], f"{f}:2"),
        read(f"{f}:3", n=32, step=32),
    ]
    b_body = [
        ev("expect_tx", f"{f}:10", bar="full", idx=c(0), bytes=c(1024)),
        arrive("full", f"{f}:10"),
        landing(c(0), 1024, f"{f}:11", warp=0),
        tma_load(f"{f}:11"),
        wait("full", c(0), f"{f}:12"),
    ]
    inputs = [inp("after_blocked_wait", MODE=0), inp("no_wait", MODE=1)]
    return kernel("blocked", [role("a", 1, a_body), role("b", 1, b_body)], inputs, ("MODE",),
                  barriers=(("never", 1), ("full", 1)))  # fmt: skip


def timed():
    """One 1-warp role: lane 0 issues a cp.async-like copy into [0, 64) (a generic write that
    lands later: `async` without `proxy`), then the elected lane issues a TMA load into
    [0, 1024) and the role waits for it. MODE 0: nothing shows the generic write landed before
    the copy (U3); 1: the generic write is plain (st.shared) and unfenced before the copy (F1)."""
    f = "timed.py"
    body = [
        if_(mode_is(0), [write1(c(0), 64, f"{f}:2", c(0), c(0), async_=True)],
            [write1(c(0), 64, f"{f}:2", c(0), c(0))], f"{f}:2"),
        ev("warp_sync", f"{f}:3"),
        ev("expect_tx", f"{f}:4", bar="full", idx=c(0), bytes=c(1024)),
        arrive("full", f"{f}:4"),
        landing(c(0), 1024, f"{f}:5"),
        tma_load(f"{f}:5"),
        wait("full", c(0), f"{f}:6"),
    ]  # fmt: skip
    inputs = [inp("lands_later", MODE=0), inp("plain_write", MODE=1)]
    return kernel(
        "timed", [role("w", 1, body)], inputs, ("MODE",), barriers=(("full", 1),)
    )


# ------------------------------------------------------------------ misses


def misses():
    """Accesses without static bounds with the KIR `misses` (change 24; a store's, change 19)
    the frontend gives them: role w (1 warp) issues a 64-byte TMA load into smem + 16 N, whose
    landing must not meet the 8 bytes at 1024 (an mbarrier object), waits for it and reads
    [0, 64); with MODE 1 it also bulk-stores 64 bytes from smem + 16 N, whose source must not
    meet them either. N 60: next to the run (PASS); 61: the landing meets it (U5); MODE 1 with N
    61: the store meets it too; MODE 2 with N 61: the issuing lane writes the landing's bytes
    [976, 1040) unfenced before it (F1), beside the U5 line."""
    f = "misses.py"
    run = [{"lo": 1024, "hi": 1032, "what": "an mbarrier object"}]
    at = b("mul", var("N"), c(16))
    land = landing(at, 64, f"{f}:4")
    land["misses"] = run
    st = store(at, 64, f"{f}:7")
    st["misses"] = run
    body = [
        when(mode_is(2), [write1(c(976), 64, f"{f}:2", c(0))], f"{f}:2"),
        ev("expect_tx", f"{f}:3", bar="full", idx=c(0), bytes=c(64)),
        arrive("full", f"{f}:3"),
        land,
        tma_load(f"{f}:4"),
        wait("full", c(0), f"{f}:5"),
        read(f"{f}:6", n=8, step=8, warp=0, lane=0),
        when(mode_is(1), [st, ev("bulk_commit", f"{f}:7"), ev("bulk_wait", f"{f}:8", n=0, read=True)],
             f"{f}:7"),
    ]  # fmt: skip
    inputs = [
        inp("next_to_run", MODE=0, N=60),
        inp("into_run", MODE=0, N=61),
        inp("store_into_run", MODE=1, N=61),
        inp("racy_into_run", MODE=2, N=61),
    ]
    return kernel(
        "misses", [role("w", 1, body)], inputs, ("MODE", "N"), barriers=(("full", 1),)
    )


# ------------------------------------------------------------- a copy into the peer CTA


def peer_copy():
    """A 2-CTA cluster; role w (1 warp) of each CTA expects 64 bytes on and arrives on its own
    `full`, copies 64 bytes into the peer CTA's [1024, 1088) (a shared::cluster bulk copy: an
    async-proxy landing naming the peer's `full`, KIR change 24, whose load is its complete_tx
    there), waits on its own `full` and reads [1024, 1088), where the peer's copy lands. MODE 0:
    the read follows the wait (the landing shown complete through the bytes of `full`: PASS);
    1: the read precedes the wait, unordered with the peer's landing both ways (F2)."""
    f = "peer_copy.py"
    peer = b("xor", b("urem", {"e": "pid", "axis": 0, "w": 32}, c(2)), c(1))
    body = [
        ev("expect_tx", f"{f}:2", bar="full", idx=c(0), bytes=c(64)),
        arrive("full", f"{f}:2"),
        landing(c(1024), 64, f"{f}:3", cta=peer),
        ev("complete_tx", f"{f}:3", bar="full", idx=c(0), bytes=c(64), cta=peer),
        when(
            mode_is(1),
            [read(f"{f}:4", n=8, step=8, base=c(1024), warp=0, lane=0)],
            f"{f}:4",
        ),
        wait("full", c(0), f"{f}:5"),
        when(
            mode_is(0),
            [read(f"{f}:6", n=8, step=8, base=c(1024), warp=0, lane=0)],
            f"{f}:6",
        ),
    ]
    inputs = [
        inp("read_after_wait", grid=2, MODE=0),
        inp("read_before_wait", grid=2, MODE=1),
    ]
    return kernel("peer_copy", [role("w", 1, body)], inputs, ("MODE",), grid=2,
                  cluster=[2, 1, 1], barriers=(("full", 1),))  # fmt: skip


# ------------------------------------------------------------- rounds of peer copies


def peer_rounds():
    """A 3-CTA cluster exchanging partial sums each round through a ring of two receive slots
    (the pattern of `tests/lean/cluster_peer_rounds` `two_buffers`, P0-4 PASS). Role w (1 warp)
    of each CTA, per round i of T, slot s = i % 2: a warp sync, then its elected lane copies
    128 bytes into each peer's receive slot s, at [512 s + 128 r, +128) for its own rank r (a
    shared::cluster bulk copy: an async-proxy landing naming the peer's `full`[s], whose load
    is its complete_tx there), expects their 256 bytes on its own `full`[s] and arrives, waits
    on it and reads its slot s [512 s, 512 s + 384). The landings of round i + 2 into slot s
    follow the read of round i only through the bytes of the peers' waits for round i + 1,
    which need this CTA's copies of round i + 1 (KIR: their phases, which the lander
    attribution proves). MODE: 0 a proxy fence of every thread before each round's warp sync
    (after the last round's read: PASS); 1 none (F1 from round 2 on); 2 as 0, but the copies
    of all rounds come before the first wait (round i + 2's copy may overwrite slot s before
    round i's read: the attribution does not hold, F2); 3 as 0, but each copy completes as 4
    landings of 32 bytes in a row, as per-thread st.async do (a landing run, `TxRec.count` 4:
    the waits order the copies of round i + 1 through the run's phase, `landsCover`, PASS)."""
    f = "peer_rounds.py"
    i = var("i")
    rank = b("urem", {"e": "pid", "axis": 0, "w": 32}, c(3))
    s = b("urem", i, c(2))
    copies = [
        when(mode_is(0, 2, 3), [fence(f"{f}:2")], f"{f}:2"),
        ev("warp_sync", f"{f}:3"),
    ]
    for d in (1, 2):
        peer = b("urem", b("add", rank, c(d)), c(3))
        off = b("add", b("mul", s, c(512)), b("mul", rank, c(128)))
        whole = ev("complete_tx", f"{f}:4", bar="full", idx=s, bytes=c(128), cta=peer)
        run = for_("t", c(0), c(4), [ev("complete_tx", f"{f}:4", bar="full", idx=s, bytes=c(32), cta=peer)],
                   f"{f}:4")  # fmt: skip
        copies += [landing(off, 128, f"{f}:4", cta=peer, idx=s),
                   if_(mode_is(3), [run], [whole], f"{f}:4")]  # fmt: skip
    copies += [ev("expect_tx", f"{f}:5", bar="full", idx=s, bytes=c(256)),
               {**arrive("full", f"{f}:5"), "idx": s}]  # fmt: skip
    w = wait("full", b("and", b("udiv", i, c(2)), c(1)), f"{f}:6")
    w["idx"] = s
    reads = [w, read(f"{f}:7", n=32, step=12, base=b("mul", s, c(512)))]
    T = var("T")
    roles = [role("w", 1, [if_(mode_is(2), [for_("i", c(0), T, copies, f"{f}:1"),
                                             for_("i", c(0), T, reads, f"{f}:6")],
                               [for_("i", c(0), T, copies + reads, f"{f}:1")], f"{f}:1")])]  # fmt: skip
    inputs = [
        inp("fenced_2", grid=3, MODE=0, T=2),
        inp("fenced_4", grid=3, MODE=0, T=4),
        inp("unfenced_4", grid=3, MODE=1, T=4),
        inp("copies_ahead_4", grid=3, MODE=2, T=4),
        inp("landing_runs_4", grid=3, MODE=3, T=4),
    ]
    return kernel("peer_rounds", roles, inputs, ("MODE", "T"), grid=3, cluster=[3, 1, 1],
                  barriers=(("full", 1, 2),))  # fmt: skip


# ------------------------------------------------- a response each CTA arms for itself


def clc_relay():
    """A 2-CTA cluster relaying a 16-byte response each round, as TLX's CLC with clusters does
    (`multicast`'s producer arms both CTAs' slots; here each CTA arms its own). Role arm (1 warp)
    of each CTA, per round i of T: in rank 0, waits `empty` (count 4: one lane of both roles of
    both CTAs each round); expects 16 bytes on and arrives on its own `full`; in rank 0, issues
    the response into [0, 16) of both CTAs (landings naming each CTA's `full`); then, as role
    cons (1 warp) of each CTA: waits its `full`, every lane reads [0, 16), a proxy fence, a warp
    sync, and lane 0 arrives on rank 0's `empty`. Rank 1's arm re-arms without waiting for rank
    0, so its arrivals on `full` do not order its next release after rank 0's wait: only the
    bytes of rank 1's `full` do (each phase needs the next response, issued after the wait;
    Ledger.lean module doc, "Bytes carry order"), and with them the landing of round i + 1 after
    rank 1's reads of round i. MODE: 0 as above (PASS); 1 no fence in the readers (F1 from round
    2 on); 2 rank 0 issues each response without waiting `empty` (round i + 1's may overwrite
    round i's before its reads: F2)."""
    f = "clc_relay.py"
    i = var("i")
    rank0 = cmp("eq", b("urem", {"e": "pid", "axis": 0, "w": 32}, c(2)), c(0))
    consume = [
        wait("full", b("and", i, c(1)), f"{f}:8"),
        ev("smem_read", f"{f}:9", sym=SYM, offsets=splat(c(0), 32), bytes=16),
        when(mode_is(0, 2), [fence(f"{f}:10")], f"{f}:10"),
        ev("warp_sync", f"{f}:11"),
        {**arrive("empty", f"{f}:12"), "cta": c(0)},
    ]
    arm = [
        when(b("and", rank0, mode_is(0, 1), 1), [wait("empty", prod_parity(i), f"{f}:3")], f"{f}:3"),
        ev("expect_tx", f"{f}:4", bar="full", idx=c(0), bytes=c(16)),
        arrive("full", f"{f}:4"),
        when(rank0, [landing(c(0), 16, f"{f}:5", cta=c(0)), landing(c(0), 16, f"{f}:5", cta=c(1))]
             + [ev("complete_tx", f"{f}:5", bar="full", idx=c(0), bytes=c(16), cta=c(d)) for d in (0, 1)],
             f"{f}:5"),
    ] + consume  # fmt: skip
    T = var("T")
    roles = [role("arm", 1, [for_("i", c(0), T, arm, f"{f}:2")]),
             role("cons", 1, [for_("i", c(0), T, consume, f"{f}:7")])]  # fmt: skip
    inputs = [
        inp("one_round", grid=2, MODE=0, T=1),
        inp("fenced_3", grid=2, MODE=0, T=3),
        inp("unfenced_3", grid=2, MODE=1, T=3),
        inp("no_wait_3", grid=2, MODE=2, T=3),
    ]
    return kernel("clc_relay", roles, inputs, ("MODE", "T"), grid=2, cluster=[2, 1, 1],
                  barriers=(("full", 1), ("empty", 4)))  # fmt: skip


# ------------------------------------------------------------- a block of messages


def block_messages():
    """A Triton TMA block of two hardware boxes, one copy each (frontend_ptx.md, "P1-3
    pass"): role prod (1 warp) per tile i of T waits `empty` (producer parity), expects 2048
    bytes on `full`, arrives and issues the two messages, landing in [0, 1024) and
    [1024, 2048), and one tma_load carries the block's bytes. Role cons (4 warps) per tile
    waits `full`, reads [0, 2048), fences and every thread arrives on `empty`. MODE: 0 both
    landings name `full` and precede the tma_load, as the frontend emits them (each shown
    complete by the bytes of `full` before the reads, the next tile's copies fenced after
    them: PASS); 1 the second landing names no slot and follows the tma_load, as the frontend
    emitted it before (its completion is not modeled: undecided, U3, not a race); 2 it names
    `full` but follows the tma_load (no load after it with only the block's landings between:
    U3 as 1); 3 as 0 with the reads before the wait (a race with both landings: F2)."""
    f = "block_messages.py"
    i = var("i")
    second_named = landing(c(1024), 1024, f"{f}:8")
    second_unnamed = landing(c(1024), 1024, f"{f}:8")
    for k in ("bar", "idx"):
        second_unnamed.pop(k)
    prod_body = [
        wait("empty", prod_parity(i), f"{f}:4"),
        ev("expect_tx", f"{f}:6", bar="full", idx=c(0), bytes=c(2048)),
        arrive("full", f"{f}:6"),
        landing(c(0), 1024, f"{f}:7"),
        if_(mode_is(0, 3), [second_named, tma_load(f"{f}:7")],
            [tma_load(f"{f}:7"), if_(mode_is(1), [second_unnamed], [second_named], f"{f}:8")],
            f"{f}:7"),
    ]  # fmt: skip
    cons_body = [
        when(mode_is(3), [read(f"{f}:12", n=128, step=16)], f"{f}:12"),
        wait("full", b("and", i, c(1)), f"{f}:13"),
        when(cmp_ne(3), [read(f"{f}:14", n=128, step=16)], f"{f}:14"),
        fence(f"{f}:15"),
        every_arrive("empty", 128, f"{f}:16"),
    ]
    roles = [
        role("prod", 1, [for_("i", c(0), var("T"), prod_body, f"{f}:2")]),
        role("cons", 4, [for_("i", c(0), var("T"), cons_body, f"{f}:11")]),
    ]
    inputs = [
        inp("named_3", MODE=0, T=3),
        inp("unnamed_2", MODE=1, T=2),
        inp("named_after_load_2", MODE=2, T=2),
        inp("read_before_wait_2", MODE=3, T=2),
    ]
    return kernel("block_messages", roles, inputs, ("MODE", "T"),
                  barriers=(("full", 1), ("empty", 128)))  # fmt: skip


# --------------------------------------------- a release after a common named barrier


RESP = {"name": "resp", "kind": "desc", "elem_bytes": 1, "shape": [c(16)], "strides": [c(1)],
        "box": [16], "segments": None, "role": "input", "metadata": False}  # fmt: skip


def named_release():
    """A 2-CTA cluster, a CLC-like 16-byte response multicast to both CTAs. Rank 0's role prod
    (1 warp): per tile i of T, waits `empty` (count 2: one arrival per CTA), expects 16 bytes on
    and arrives on `full` of each CTA, and issues the multicast load (a landing per CTA). Each
    CTA's consumer is split into roles w0 (1 warp) and w1 (3 warps): per tile both wait `full`,
    read the response with every thread and fence; then they meet at named barrier 0 and w0's
    issuing thread alone releases the slot to rank 0's `empty` (TLX's clc_consumer: a bar.sync
    of the 4 warps, then one thread's remote arrive). MODE: 0 the bar.sync of count 128, w0's
    32 and w1's 96 threads (exact: w1 cannot fall a phase behind w0, so the next landing waits
    for w1's read: PASS); 1 no named barrier (w1's reads unordered with the next landings: F2);
    2 the barrier's count 192, neither its participants' 128 threads nor the CTA's 160 (not
    exact: threads outside the roles may take part, so w0 may pass it without w1: undecided)."""
    f = "named_release.py"
    i = var("i")
    rank = b("urem", {"e": "pid", "axis": 0, "w": 32}, c(2))
    prod_body = [wait("empty", prod_parity(i), f"{f}:4")]
    for d in (0, 1):
        e = ev("expect_tx", f"{f}:6", bar="full", idx=c(0), bytes=c(16), cta=c(d))
        a = arrive("full", f"{f}:6")
        a["cta"] = c(d)
        prod_body += [e, a]
    load = tma_load(f"{f}:7", cta_mask=c(3))
    load["desc"] = "resp"
    prod_body += [
        landing(c(0), 16, f"{f}:7", cta=c(0)),
        landing(c(0), 16, f"{f}:7", cta=c(1)),
        load,
    ]
    release = arrive("empty", f"{f}:17")
    release["cta"] = c(0)

    def cons(extra):
        return [wait("full", b("and", i, c(1)), f"{f}:13"),
                ev("smem_read", f"{f}:14", sym=SYM, offsets=splat(c(0), 32), bytes=16),
                fence(f"{f}:15"),
                when(mode_is(0), [nbar(0, 128, f"{f}:16")], f"{f}:16"),
                when(mode_is(2), [nbar(0, 192, f"{f}:16")], f"{f}:16")] + extra  # fmt: skip

    roles = [
        role("prod", 1, [when({"e": "cmp", "o": "eq", "a": rank, "b": c(0), "w": 1},
                              [for_("i", c(0), var("T"), prod_body, f"{f}:3")], f"{f}:2")]),
        role("w0", 1, [for_("i", c(0), var("T"), cons([release]), f"{f}:12")]),
        role("w1", 3, [for_("i", c(0), var("T"), cons([]), f"{f}:12")]),
    ]  # fmt: skip
    inputs = [
        inp("one_tile", grid=2, MODE=0, T=1),
        inp("exact_3", grid=2, MODE=0, T=3),
        inp("no_barrier_3", grid=2, MODE=1, T=3),
        inp("inexact_3", grid=2, MODE=2, T=3),
    ]
    k = kernel("named_release", roles, inputs, ("MODE", "T"), grid=2, cluster=[2, 1, 1],
               barriers=(("full", 1), ("empty", 2)), cta_threads=160)  # fmt: skip
    k["tensors"].append(RESP)
    return k


def reinit_slot():
    """Triton's pipelined loads inside a persistent loop (kir.md change 33): per tile i of T,
    role w (one warp) initializes `full`, expects 1024 bytes and arrives, issues a 1024-byte
    TMA load into the slot [0, 1024) (its landing names `full`), waits for it, reads the slot
    with generic loads, fences, syncs its warp and invalidates `full`. Each tile is a lifetime
    of `full` of its own, so each landing's load and the wait that shows it complete are those
    of its lifetime. MODE: 0 (PASS); 1 the last tile reads before its wait (U3: the landing is
    not shown complete before the read, which its own role issues after the copy)."""
    f = "reinit_slot.py"
    last = {"e": "cmp", "o": "eq", "a": var("i"), "b": b("sub", var("T"), c(1)), "w": 1}
    early = b("and", mode_is(1), last, 1)
    late = {"e": "bin", "o": "xor", "a": early, "b": c(1, 1), "w": 1}
    body = [
        ev("bar_init", f"{f}:3", bar="full", idx=c(0), count=c(1)),
        ev("expect_tx", f"{f}:4", bar="full", idx=c(0), bytes=c(1024)),
        arrive("full", f"{f}:4"),
        landing(c(0), 1024, f"{f}:5"),
        tma_load(f"{f}:5"),
        when(early, [read(f"{f}:6", n=32)], f"{f}:6"),
        wait("full", c(0), f"{f}:7"),
        when(late, [read(f"{f}:8", n=32)], f"{f}:8"),
        fence(f"{f}:9"),
        ev("warp_sync", f"{f}:9"),
        ev("inval", f"{f}:10", bar="full", idx=c(0)),
    ]
    inputs = [inp("lifetimes_3", MODE=0, T=3), inp("read_before_wait_3", MODE=1, T=3)]
    return kernel("reinit_slot", [role("w", 1, [for_("i", c(0), var("T"), body, f"{f}:2")])],
                  inputs, ("MODE", "T"), barriers=(("full", 1),))  # fmt: skip


# ------------------------------------------------- a landing completed by its phase only


def phase_landing():
    """A landing shown complete only by its phase (`Core.landedByPhase`: on a slot whose lander
    attribution is proven, a lander's landing is put in the phase after its floor, and a wait
    for that phase returns only after it landed). A 2-CTA cluster; per round i of T:
    - in rank 1, role prod (1 warp) expects 64 bytes on `full`, arrives, and waits for phase
      i + 1;
    - in rank 0, role lander (1 warp) copies 64 bytes into rank 1's [64 i, 64 i + 64): a
      shared::cluster copy, an async-proxy landing whose load is its complete_tx on rank 1's
      `full`, with no expect_tx and no arrival on that slot (a lander). But in MODE 2, it then
      waits on its own `go` before the next copy;
    - in rank 1, role relay (1 warp) waits for phase i + 1 of `full` and arrives on rank 0's
      `go`;
    - in rank 1, role cons (1 warp) waits for phase i + 1 and reads round i's 64 bytes.
    The lander's next copy follows relay's wait, not cons's, so it may be issued before cons's
    wait returns. The bytes that may land before that return then exceed the phase's, and the
    bytes test (`landingWait`) shows nothing but for the last round. Through `go`, the copy's
    floor is phase i + 1, so the proven attribution puts it in phase i + 2.
    MODE:
    - 0: cons reads round i's bytes after its wait for phase i + 1 (PASS, rounds 0 and 1 only
      through their phase);
    - 1: cons also reads round i + 1's bytes there. Their copy is put in phase i + 2, which that
      wait does not show complete (not decided);
    - 2: the lander copies every round without waiting on `go`. The attribution does not hold:
      the second copy may complete phase 1 before the first lands (not decided)."""
    f = "phase_landing.py"
    i = var("i")
    T = var("T")
    par = b("and", i, c(1))
    rank = b("urem", {"e": "pid", "axis": 0, "w": 32}, c(2))
    r0 = cmp("eq", rank, c(0))
    r1 = cmp("eq", rank, c(1))
    off = b("mul", i, c(64))
    prod = [ev("expect_tx", f"{f}:2", bar="full", idx=c(0), bytes=c(64)),
            arrive("full", f"{f}:2"),
            wait("full", par, f"{f}:3")]  # fmt: skip
    lander = [landing(off, 64, f"{f}:5", cta=c(1)),
              ev("complete_tx", f"{f}:5", bar="full", idx=c(0), bytes=c(64), cta=c(1)),
              when(mode_is(0, 1), [wait("go", par, f"{f}:6")], f"{f}:6")]  # fmt: skip
    relay = [wait("full", par, f"{f}:8"), {**arrive("go", f"{f}:9"), "cta": c(0)}]
    cons = [wait("full", par, f"{f}:11"),
            read(f"{f}:12", n=8, step=8, base=off, warp=0, lane=0),
            when(b("and", mode_is(1), cmp("slt", b("add", i, c(1)), T), 1),
                 [read(f"{f}:13", n=8, step=8, base=b("add", off, c(64)), warp=0, lane=0)], f"{f}:13")]  # fmt: skip

    def looped(cond, body, line):
        return [when(cond, [for_("i", c(0), T, body, f"{f}:{line}")], f"{f}:{line}")]

    roles = [role("prod", 1, looped(r1, prod, 1)),
             role("lander", 1, looped(r0, lander, 4)),
             role("relay", 1, looped(r1, relay, 7)),
             role("cons", 1, looped(r1, cons, 10))]  # fmt: skip
    inputs = [
        inp("by_phase", grid=2, MODE=0, T=3),
        inp("next_phase", grid=2, MODE=1, T=3),
        inp("copies_ahead", grid=2, MODE=2, T=3),
    ]
    return kernel("phase_landing", roles, inputs, ("MODE", "T"), grid=2, cluster=[2, 1, 1],
                  barriers=(("full", 1), ("go", 1)))  # fmt: skip


def classes():
    """Plain generic accesses of one role, thread and CTA between the same two other events of
    the role are classified once per async access (`ProxyFence.breakpoints`); accesses of other
    threads, of the async access's own role, of a role with a fence of one thread, or across a
    fence are not one class. MODE 0: one 1-warp role, lanes 0 and 1 read [0, 64) and [64, 128) of
    the slot, then lane 0 issues a TMA load into it: lane 0's read is issued before the copy in
    its thread and unfenced (F1), lane 1's is unordered with it (F2). MODE 1: role r's lanes 0
    and 1 read the slot, lane 0 alone fences, every thread releases `empty`, then role p loads
    the slot: lane 0's read is fenced, lane 1's is not (F1). MODE 2: role r's lane 0 reads the
    slot, every thread fences, lane 0 reads it again and every thread releases `empty`: the
    first read is fenced, the second is not (F1). MODE 3: as 2 with lane 0's fence alone, which
    is no fence cut (`pairs`' window starts below it): again the first read alone is fenced."""
    f = "classes.py"
    lane0 = read(f"{f}:2", n=1, step=64, warp=0, lane=0)
    lane1 = read(f"{f}:3", n=1, step=64, base=c(64), warp=0, lane=1)
    load = [
        ev("expect_tx", f"{f}:20", bar="full", idx=c(0), bytes=c(1024)),
        arrive("full", f"{f}:20"),
    ]
    r_body = [
        when(
            mode_is(0),
            [
                lane0,
                lane1,
                *load,
                landing(c(0), 1024, f"{f}:5", lane=0),
                tma_load(f"{f}:5"),
                wait("full", c(0), f"{f}:6"),
            ],
            f"{f}:1",
        ),
        when(
            mode_is(1),
            [
                lane0,
                lane1,
                fence(f"{f}:7", warp=0, lane=0),
                every_arrive("empty", 32, f"{f}:8"),
            ],
            f"{f}:1",
        ),
        when(
            mode_is(2),
            [
                lane0,
                fence(f"{f}:9"),
                dict(lane0, loc=f"{f}:10"),
                every_arrive("empty", 32, f"{f}:11"),
            ],
            f"{f}:1",
        ),
        when(
            mode_is(3),
            [
                lane0,
                fence(f"{f}:12", warp=0, lane=0),
                dict(lane0, loc=f"{f}:13"),
                every_arrive("empty", 32, f"{f}:14"),
            ],
            f"{f}:1",
        ),
    ]
    p_body = [
        when(
            mode_is(1, 2, 3),
            [
                wait("empty", c(0), f"{f}:21"),
                *load,
                landing(c(0), 1024, f"{f}:22"),
                tma_load(f"{f}:22"),
                wait("full", c(0), f"{f}:23"),
            ],
            f"{f}:21",
        )
    ]
    inputs = [
        inp("same_role", MODE=0),
        inp("one_thread_fence", MODE=1),
        inp("across_fence", MODE=2),
        inp("across_lane_fence", MODE=3),
    ]
    return kernel("classes", [role("r", 1, r_body), role("p", 1, p_body)], inputs, ("MODE",),
                  barriers=(("full", 1), ("empty", 32)))  # fmt: skip


def fixtures():
    ks = (slot_reuse(), write_store(), multicast(), remote_read(), lane_identity(), blocked(),
          timed(), misses(), peer_copy(), peer_rounds(), block_messages(), named_release(), reinit_slot(),
          elected_release(), elected_release(2), clc_relay(), phase_landing(), classes(),
          ring_reuse())  # fmt: skip
    return {k["kernel"]: k for k in ks}


def main():
    write(fixtures())


if __name__ == "__main__":
    main()
