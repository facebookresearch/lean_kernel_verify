# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Writes the P1-2 Lean fixtures of tests/lean/p1_2 (P1 KIR with "p1": ["P1-2"],
references/kir.md change 15). Each fixture is a small hand-made kernel; its inputs select
the variant (param MODE) and the trip count (T tiles or I work items). Expected verdicts:
tests/lean/p1_2/expected.txt; run by tests/lean/run_all.sh, which writes them into
$LKV_TEST_OUT/gen/p1_2.

    python3 -I tests/lean/p1_2/make_fixtures.py OUT_DIR    # writes OUT_DIR/<fixture>.kir.json

The fixtures model the TLX/Triton patterns P1-2 was written for: an epilogue whose 128
threads write a staging buffer in shared memory and whose elected lane of warp 0 stores it
with a TMA store (`staging`, single and double buffered, with and without the `.read` wait
and the named barrier; `staging_wide`, its CTA-wide barrier without `cta_threads`); a
partition that rebuilds an in-kernel tensor descriptor in global scratch at the top of
every work item while the previous item's stores through it may still read it
(`tmap_rebuild`); a cross-role handoff through mbarriers or a named barrier (`handoff`);
the issuing thread's own program order (`same_thread`); warp syncs (`warp_syncs`: an
elected arrive after elect.sync, the lanes of a warp of a 2-warp role); a TMA load landing
in a store source, completed through its mbarrier before the store or not (`landing`), also
in a 2-CTA pair whose loads complete on the pair leader's mbarrier (`pair_chain`); a lander's
writes of a store source ordered before the store only by its TMA load's bytes
(`lander_handoff`: with and without a warp sync before the load); a write
after a wait that never returns in the lockstep model (`blocked`, U4; `blocked_cross`, a
tensormap write in another CTA); an st.async into the other CTA's store source
(`cluster_remote`); an `assume` that does not hold (`assume_stop`); a store source without static bounds whose
`misses` (KIR change 19) it meets on some inputs (`misses`, U5: at and one byte into a run, at a
negative offset, beside a certain F1 or a U2 pair); the CuTe DSL staging buffer of
tests/e2e/cases/store_reuse_staging_cute.json, stored by thread 0 (`staging_lane0`). Also
a CuTe DSL store
epilogue whose named barrier's count changes per phase in a fixed pattern
(`epilogue`,
`epilogue_idle`) and a handoff where every thread of the storing role arrives
(`every_lane`, `every_lane_mixed`; `every_lane_flag`: that arrive's KIR `every`, change 39);
an arrive naming the store's issuing thread (`issuer_release`, KIR change 46), another lane
or not exactly the issuer (`issuer_release_other_lane`, `issuer_release_elected`).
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
SCR = "scratch"


def ext64(x):
    return {"e": "ext", "signed": False, "a": x, "w": 64}


def when(cond, body, loc):
    return if_(cond, body, [], loc)


def store(src, nbytes, loc, warp=0, lane=None, tmap=None, kind="tensor"):
    e = ev("bulk_store", loc, kind=kind, warp=c(warp), sym=SYM, src=src, bytes=nbytes)
    if lane is not None:
        e["lane"] = c(lane)
    if tmap is not None:
        e["tmap"] = {"base": SCR, "addr": tmap}
    return e


def commit(loc):
    return ev("bulk_commit", loc)


def bwait(n, read, loc):
    return ev("bulk_wait", loc, n=n, read=read)


def splat(x):
    return {"t": "splat", "shape": [1], "w": 32, "a": x}


def write1(
    off, nbytes, loc, warp, lane=None, sync=False, async_=False, bar=None, leader=False
):
    e = ev(
        "smem_write",
        loc,
        sym=SYM,
        offsets=splat(off),
        mask=None,
        bytes=nbytes,
        warp=warp,
    )
    if lane is not None:
        e["lane"] = lane
    if sync:
        e["sync"] = True
    if async_:
        e["async"] = True
    if bar is not None:  # a landing's mbarrier slot (index 0)
        e["bar"], e["idx"] = bar, c(0)
        if leader:  # in the pair leader's CTA
            e["leader"] = True
    return e


def write_threads(base, loc, threads=128, w0=0):
    """Every thread t of a role writes 16 bytes at base + 16 t (st.shared.v4)."""
    t = var("t")
    return for_(
        "t",
        c(0),
        c(threads),
        [write1(b("add", base, b("mul", t, c(16))), 16, loc,
                b("add", b("udiv", t, c(32)), c(w0)), b("urem", t, c(32)))],
        loc,
    )  # fmt: skip


def tmapw(addr, warp, loc):
    return ev("tmap_write", loc, base=SCR, addr=addr, warp=c(warp))


def kernel(
    name, roles, inputs, params, barriers=(), grid=1, cta_threads=None, tensors=()
):
    out = {
        "kir_version": 1,
        "kernel": name,
        "source": f"tests/lean/p1_2/{name}.kir.json",
        "ir": "ptx",
        "grid": [c(grid), c(1), c(1)],
        "params": [{"name": p, "type": "i32"} for p in params],
        "tensors": list(tensors),
        "barriers": [{"name": n, "count": c(k), "num": c(1)} for n, k in barriers],
        "roles": roles,
        "p1": ["P1-2"],
        "case": {"name": name, "inputs": inputs},
    }
    if cta_threads is not None:
        out["cta_threads"] = cta_threads
    return out


# ------------------------------------------------------------------ staging buffer


def staging():
    """A 4-warp epilogue: per tile, the 128 threads write a 2048-byte staging buffer, the
    elected lane of warp 0 stores it (TMA) and commits. MODE: 0 `.read` wait + bar.sync
    before the writes (single buffer); 1 no wait; 2 wait, no bar.sync before the writes;
    3 double buffer, wait_group.read 1; 4 double buffer, wait_group.read 2 (too lax);
    5 full wait; 6 bar.sync before the wait only; 7 no bar.sync between the writes and the
    store; 8 the second bar.sync uses another count on the same id; 9 as 0 with barriers of
    256 threads, the CTA's (`cta_threads` 256: idle warps without a role take part)."""
    f = "staging.py"
    i = var("i")
    double = mode_is(3, 4)
    buf = {
        "e": "select",
        "c": double,
        "a": b("mul", b("urem", i, c(2)), c(2048)),
        "b": c(0),
        "w": 32,
    }
    body = [
        {"op": "let", "var": "buf", "expr": buf, "loc": f"{f}:3"},
        when(mode_is(0, 2, 7, 8), [bwait(0, True, f"{f}:4")], f"{f}:4"),
        when(mode_is(3), [bwait(1, True, f"{f}:5")], f"{f}:5"),
        when(mode_is(4), [bwait(2, True, f"{f}:6")], f"{f}:6"),
        when(mode_is(5), [bwait(0, False, f"{f}:7")], f"{f}:7"),
        when(mode_is(0, 1, 3, 4, 5, 7, 8), [nbar(1, 128, f"{f}:8")], f"{f}:8"),
        when(mode_is(9), [bwait(0, True, f"{f}:4"), nbar(2, 256, f"{f}:8")], f"{f}:8"),
        when(mode_is(6), [nbar(1, 128, f"{f}:9"), bwait(0, True, f"{f}:9")], f"{f}:9"),
        write_threads(var("buf"), f"{f}:10"),
        when(mode_is(0, 1, 2, 3, 4, 5, 6), [nbar(1, 128, f"{f}:11")], f"{f}:11"),
        when(mode_is(8), [nbar(1, 64, f"{f}:12")], f"{f}:12"),
        when(mode_is(9), [nbar(2, 256, f"{f}:11")], f"{f}:11"),
        store(var("buf"), 2048, f"{f}:13"),
        commit(f"{f}:13"),
    ]
    roles = [role("epi", 4, [for_("i", c(0), var("T"), body, f"{f}:2")])]
    inputs = [
        inp("read_bar_1", MODE=0, T=1),
        inp("read_bar_3", MODE=0, T=3),
        inp("no_wait_1", MODE=1, T=1),
        inp("no_wait_2", MODE=1, T=2),
        inp("wait_no_bar_2", MODE=2, T=2),
        inp("double_wait1_3", MODE=3, T=3),
        inp("double_wait2_2", MODE=4, T=2),
        inp("double_wait2_3", MODE=4, T=3),
        inp("full_wait_3", MODE=5, T=3),
        inp("bar_before_wait_2", MODE=6, T=2),
        inp("no_bar_before_store_1", MODE=7, T=1),
        inp("inconsistent_bar_2", MODE=8, T=2),
        inp("cta_wide_bar_3", MODE=9, T=3),
    ]
    return kernel("staging", roles, inputs, ("MODE", "T"), cta_threads=256)


def staging_wide():
    """staging's MODE 9 without `cta_threads`: its 256-thread barriers are not exact (the
    role has 128 threads), so they order nothing in the sound reading (undecided)."""
    k = staging()
    k["kernel"] = k["case"]["name"] = "staging_wide"
    k["source"] = "tests/lean/p1_2/staging_wide.kir.json"
    k["case"]["inputs"] = [
        i for i in k["case"]["inputs"] if i["name"] == "cta_wide_bar_3"
    ]
    del k["cta_threads"]
    return k


# ------------------------------------------------------------- descriptor rebuild


def tmap_rebuild():
    """A 4-warp partition that rebuilds an in-kernel descriptor (tensormap.cp_fenceproxy of
    warp 0 to its CTA's 128-byte scratch slot) at the top of each of I work items, then per
    item stores one tile through it. MODE: 0 unfixed (the only wait, wait_group.read 0 +
    bar.sync, follows the rebuild); 1 fixed (wait_group 0 + bar.sync before it); 2 fixed with
    wait_group.read 0 (the PTX ISA: .read covers the tensormap read); 3 full wait, no
    bar.sync, rebuild by warp 1; 4 full wait, no bar.sync, rebuild by warp 0 (the issuer's
    warp: undecided); 5 the fix, but every CTA uses scratch slot 0 (two CTAs, no clusters)."""
    f = "tmap_rebuild.py"
    slot = {"e": "select", "c": mode_is(5), "a": c(0, 64),
            "b": b("mul", ext64({"e": "pid", "axis": 0, "w": 32}), c(128, 64), 64), "w": 64}  # fmt: skip
    body = [
        when(
            mode_is(1, 5),
            [bwait(0, False, f"{f}:4"), nbar(10, 128, f"{f}:4")],
            f"{f}:4",
        ),
        when(mode_is(2), [bwait(0, True, f"{f}:5"), nbar(10, 128, f"{f}:5")], f"{f}:5"),
        when(mode_is(3, 4), [bwait(0, False, f"{f}:6")], f"{f}:6"),
        if_(
            mode_is(3),
            [tmapw(var("slot", 64), 1, f"{f}:7")],
            [tmapw(var("slot", 64), 0, f"{f}:8")],
            f"{f}:7",
        ),
        bwait(0, True, f"{f}:9"),
        nbar(10, 128, f"{f}:9"),
        write_threads(c(0), f"{f}:10"),
        nbar(10, 128, f"{f}:11"),
        store(c(0), 2048, f"{f}:12", tmap=var("slot", 64)),
        commit(f"{f}:12"),
    ]
    roles = [role("ln", 4, [{"op": "let", "var": "slot", "expr": slot, "loc": f"{f}:2"},
                            for_("it", c(0), var("I"), body, f"{f}:3")])]  # fmt: skip
    inputs = [
        inp("unfixed_1", MODE=0, I=1),
        inp("unfixed_2", MODE=0, I=2),
        inp("fixed_3", MODE=1, I=3),
        inp("fixed_read_3", MODE=2, I=3),
        inp("other_warp_2", MODE=3, I=2),
        inp("issuer_warp_2", MODE=4, I=2),
        inp("shared_slot_2ctas", grid=2, MODE=5, I=1),
        inp("own_slots_2ctas", grid=2, MODE=1, I=2),
    ]
    return kernel("tmap_rebuild", roles, inputs, ("MODE", "I"))


# ------------------------------------------------- a per-phase pattern of counts


def epilogue(name="epilogue", cta_threads=None, modes=None):
    """A CuTe DSL kernel's store epilogue: per tile i of T, role `lead` (the storing
    warp, warp 0) and role `rest` (warps 1..3) write the staging buffer [0, 2048) (every
    thread 16 bytes), meet on named barrier 2 with count 128 (all four warps), then lead's
    elected lane stores the buffer, commits, waits `.read` and arrives on barrier 2 with
    count 160, and all four warps sync on it with count 160 before the next tile's writes.
    Barrier 2's count changes per phase in a pattern both roles follow (lead's chunks
    [sync 128], [arrive 160, sync 160], rest's [sync 128], [sync 160]: chunk-exact, as P0-6
    pairs it). MODE: 0 as described (PASS); 1 lead waits after its 160 sync (the next
    tile's writes may meet the store: FAIL F1); 2 every 160 is 192 (no count the chunks'
    threads make: undecided); 3 rest's two syncs in the other order (no pattern both follow:
    undecided); 4 lead arrives once more after its loop (an arrive no sync follows:
    undecided); 5 rest syncs once more after its loop, with count 96 (a chunk lead has
    none of: undecided)."""
    f = f"{name}.py"

    def bar(loc, sync=True, count=None):
        if count is not None:
            return nbar(2, count, loc, sync)
        return if_(
            mode_is(2), [nbar(2, 192, loc, sync)], [nbar(2, 160, loc, sync)], loc
        )

    lead = [
        write_threads(c(0), f"{f}:3", threads=32),
        bar(f"{f}:4", count=128),
        store(c(0), 2048, f"{f}:5"),
        commit(f"{f}:5"),
        when(cmp("ne", var("MODE"), c(1)), [bwait(0, True, f"{f}:6")], f"{f}:6"),
        bar(f"{f}:7", sync=False),
        bar(f"{f}:8"),
        when(mode_is(1), [bwait(0, True, f"{f}:9")], f"{f}:9"),
    ]
    rest = [
        write_threads(c(512), f"{f}:13", threads=96, w0=1),
        if_(mode_is(3), [bar(f"{f}:18"), bar(f"{f}:14", count=128)],
            [bar(f"{f}:14", count=128), bar(f"{f}:18")], f"{f}:14"),
    ]  # fmt: skip
    roles = [
        role("lead", 1, [for_("i", c(0), var("T"), lead, f"{f}:2"),
                         when(mode_is(4), [bar(f"{f}:10", sync=False)], f"{f}:10")]),
        role("rest", 3, [for_("i", c(0), var("T"), rest, f"{f}:12"),
                         when(mode_is(5), [bar(f"{f}:19", count=96)], f"{f}:19")]),
    ]  # fmt: skip
    inputs = [
        inp("pattern_2", MODE=0, T=2),
        inp("pattern_3", MODE=0, T=3),
        inp("wait_after_sync_2", MODE=1, T=2),
        inp("count_not_made_2", MODE=2, T=2),
        inp("order_differs_2", MODE=3, T=2),
        inp("trailing_arrive_2", MODE=4, T=2),
        inp("extra_chunk_2", MODE=5, T=2),
    ]
    if modes is not None:
        inputs = [i for i in inputs if i["params"]["MODE"] in modes]
    return kernel(name, roles, inputs, ("MODE", "T"), cta_threads=cta_threads)


def epilogue_idle():
    """epilogue's MODE 0 in a CTA of 160 threads (`cta_threads`): one idle warp without a
    role, which may take part in a barrier of the CTA's count, so the 160 phases may hold
    its arrivals: not chunk-exact, undecided."""
    return epilogue("epilogue_idle", cta_threads=160, modes=(0,))


# ------------------------------------------------- an arrive of every thread


def _lanes(body, loc):
    return for_("l", c(0), c(32), body, loc)


def _lane_stores(f, line, warp, base, wait_, arrive_):
    """Per tile: `wait_`, each lane l stores its 64 bytes [base + 64 l, +64) (a CuTe TMA
    store, one per lane), commits, waits `.read`, then `arrive_`."""
    lane = var("l")
    get = [ev("bulk_store", f"{f}:{line + 1}", kind="tensor", warp=c(warp), lane=lane, sym=SYM,
              src=b("add", c(base), b("mul", lane, c(64))), bytes=64)]  # fmt: skip
    body = wait_ + [_lanes(get, f"{f}:{line + 1}"), commit(f"{f}:{line + 2}"),
                    bwait(0, True, f"{f}:{line + 3}"), arrive_]  # fmt: skip
    return [for_("i", c(0), var("T"), body, f"{f}:{line - 1}")]


def _lane_writes(f, bases):
    """Role wr per tile: waits `empty` (producer parity), each lane l writes its 64 bytes
    [base + 64 l, +64) of every base, and every lane arrives on `full`."""
    i, lane = var("i"), var("l")
    put = [
        write1(b("add", c(x), b("mul", lane, c(64))), 64, f"{f}:4", c(1), lane)
        for x in bases
    ]
    body = [wait("empty", b("xor", b("and", i, c(1)), c(1)), f"{f}:3"), _lanes(put, f"{f}:4"),
            arrive("full", f"{f}:5")]  # fmt: skip
    return dict(
        role("wr", 1, [for_("i", c(0), var("T"), body, f"{f}:2")]), threads_per_issue=32
    )


def every_lane(name="every_lane", tpi=32, per_warp=False, every=False):
    """A handoff where every thread arrives: role `st` (warp 0) per tile waits
    `full`, then each lane l stores its 64 bytes [64 l, +64) of the buffer (a CuTe TMA
    store, one per lane), commits, waits `.read` and arrives on `empty` (count 64: every
    lane twice, `threads_per_issue` 32, n 2); role `wr` (warp 1) per tile waits `empty`
    (producer parity), every lane writes its 64 bytes and arrives once on `full` (count
    32). Each role's next arrive follows its wait on the other's barrier, which cannot
    return before the wait that needs it, so a returned wait's phase needs every arrival
    of the other role that may precede its return: every thread of it arrived, so passed
    what precedes its arrive, its own wait_group included (`StoreReuse.everyThread`,
    `all`): PASS. MODE 1: a role `credit` arrives on `empty` once (32) without waiting, so
    phase 1 needs only half of st's 64 arrivals that may precede the return (slack): st's
    lanes are not known to have passed their waits, which only the lockstep reading
    orders (undecided). `every_lane_tpi1` (st's `threads_per_issue` 1, its arrive n = 64:
    the KIR does not say which threads arrive) and `every_lane_per_warp` (st's arrive
    `per_warp`, n = 64: one thread of the warp): undecided. `every_lane_flag` (as
    `every_lane_tpi1`, its arrive with the KIR's `every`, change 39: every thread of st
    passed what precedes it once its arrivals happened, as in a CuTe P1 KIR whose per-thread
    role every thread of which arrives): PASS, and its slack_2 undecided (the phase needs only
    half of st's arrivals: `every` shows nothing about the other half's threads)."""
    f = f"{name}.py"
    done = arrive("empty", f"{f}:15", per_warp=per_warp)
    done["n"] = 2 if tpi == 32 and not per_warp else 64
    if every:
        done["every"] = True
    st = _lane_stores(
        f, 11, 0, 0, [wait("full", b("and", var("i"), c(1)), f"{f}:11")], done
    )
    roles = [
        dict(role("st", 1, st), threads_per_issue=tpi),
        _lane_writes(f, (0,)),
        dict(role("credit", 1, [when(mode_is(1), [arrive("empty", f"{f}:20")], f"{f}:20")]),
             threads_per_issue=32),
    ]  # fmt: skip
    inputs = [inp("every_thread_2", MODE=0, T=2), inp("every_thread_3", MODE=0, T=3)]
    if name in ("every_lane", "every_lane_flag"):
        inputs.append(inp("slack_2", MODE=1, T=2))
    return kernel(
        name, roles, inputs, ("MODE", "T"), barriers=(("full", 32), ("empty", 64))
    )


def issuer_release(name="issuer_release", who_lane=0, store_lane=0, early=False):
    """A handoff through the store's one issuing thread (KIR change 46): role `st` (warp 0,
    `threads_per_issue` 1) per tile waits `full`, then lane 0 alone TMA-stores the 2048-byte
    buffer, commits, waits `.read` and arrives once on `empty` (count 1), that arrive naming
    its issuer (`who`); role `wr` (warp 1) per tile waits `empty` (producer parity), every
    lane writes its 64 bytes and arrives on `full` (count 32). wr's wait for phase k needs
    st's k-th arrive: lane 0 issued it, so had passed its wait_group, and the store completed
    before wr's next write (`StoreReuse.Hb.thr`): PASS. `issuer_release_other_lane`: the
    arrive names lane 1, another thread than the store's issuer, which says nothing of the
    store; `issuer_release_elected`: the store is the elected lane's, the arrive lane 0's (not
    exactly the same thread): undecided (the lockstep reading orders them).
    `issuer_release_early`: lane 0 arrives before it stores (store, commit and wait after the
    arrive): the credited arrive shows that lane 0 passed what precedes it, not the store,
    which may still read the buffer when wr rewrites it: FAIL."""
    f = f"{name}.py"
    i = var("i")
    rel = arrive("empty", f"{f}:15")
    rel["who"] = {"warp": c(0), "lane": c(who_lane)}
    body = [wait("full", b("and", i, c(1)), f"{f}:11"), store(c(0), 2048, f"{f}:12", lane=store_lane),
            commit(f"{f}:13"), bwait(0, True, f"{f}:14"), rel]  # fmt: skip
    if early:
        body = [body[0], rel] + body[1:4]
    roles = [dict(role("st", 1, [for_("i", c(0), var("T"), body, f"{f}:10")]), threads_per_issue=1),
             _lane_writes(f, (0,))]  # fmt: skip
    inputs = [inp("two_tiles", T=2), inp("three_tiles", T=3)]
    return kernel(name, roles, inputs, ("T",), barriers=(("full", 32), ("empty", 1)))


def every_lane_mixed():
    """`every_lane` with two storing roles arriving on one `empty` (count 64): st (warp 0,
    `threads_per_issue` 32, every lane arrives once) per tile waits `full`, arrives on
    `go` (count 32, every lane) and stores [0, 2048); st_b (warp 2, `threads_per_issue` 1,
    its arrive n = 32) per tile waits `go` and stores [2048, 4096) the same way; wr writes
    both halves. Each phase of `empty` needs every arrival of both that may precede the
    return of wr's wait (their next arrives follow waits that cannot return first), but
    only st's are every thread's: st's stores are ordered, st_b's undecided."""
    f = "every_lane_mixed.py"
    i = var("i")
    st = _lane_stores(f, 11, 0, 0, [wait("full", b("and", i, c(1)), f"{f}:11"), arrive("go", f"{f}:16")],
                      arrive("empty", f"{f}:15"))  # fmt: skip
    done_b = arrive("empty", f"{f}:35")
    done_b["n"] = 32
    st_b = _lane_stores(
        f, 31, 2, 2048, [wait("go", b("and", i, c(1)), f"{f}:31")], done_b
    )
    roles = [dict(role("st", 1, st), threads_per_issue=32), _lane_writes(f, (0, 2048)),
             role("st_b", 1, st_b)]  # fmt: skip
    inputs = [inp("every_thread_2", MODE=0, T=2), inp("every_thread_3", MODE=0, T=3)]
    return kernel("every_lane_mixed", roles, inputs, ("MODE", "T"),
                  barriers=(("full", 32), ("empty", 64), ("go", 32)))  # fmt: skip


# ---------------------------------------------------------------- cross-role handoff


def handoff():
    """A 1-warp store role and a 4-warp fill role share one staging buffer through a
    full/empty mbarrier pair: fill waits `empty` (producer parity), writes, bar.syncs its
    warps and arrives `full` once per warp; store waits `full`, stores from the elected
    lane, commits, waits wait_group.read 0 and arrives `empty`. MODE: 0 as described (the
    arrive's issuing threads are not in the KIR: undecided); 1 store and fill also meet on
    named barrier 2 (32 + 128 threads) after the store's wait and before the writes; 2 no
    wait_group in the store role."""
    f = "handoff.py"
    i = var("i")
    fill = [
        wait("empty", b("xor", b("and", i, c(1)), c(1)), f"{f}:3"),
        when(mode_is(1), [nbar(2, 160, f"{f}:4")], f"{f}:4"),
        write_threads(c(0), f"{f}:5"),
        nbar(1, 128, f"{f}:6"),
        arrive("full", f"{f}:7", per_warp=True),
    ]
    st = [
        wait("full", b("and", i, c(1)), f"{f}:9"),
        store(c(0), 2048, f"{f}:10"),
        commit(f"{f}:10"),
        when(mode_is(0, 1), [bwait(0, True, f"{f}:11")], f"{f}:11"),
        when(mode_is(1), [nbar(2, 160, f"{f}:12")], f"{f}:12"),
        arrive("empty", f"{f}:13"),
    ]
    roles = [
        role("fill", 4, [for_("i", c(0), var("T"), fill, f"{f}:2")]),
        role("store", 1, [for_("i", c(0), var("T"), st, f"{f}:8")]),
    ]
    inputs = [
        inp("mbarrier_only_2", MODE=0, T=2),
        inp("named_2", MODE=1, T=2),
        inp("named_3", MODE=1, T=3),
        inp("no_wait_1", MODE=2, T=1),
        inp("no_wait_2", MODE=2, T=2),
    ]
    return kernel(
        "handoff", roles, inputs, ("MODE", "T"), barriers=(("full", 4), ("empty", 1))
    )


# --------------------------------------------------------------- same-thread order


def same_thread():
    """A 1-warp role: one bulk store of shared bytes [0, 1024), one 16-byte write at 0.
    MODE: 0 store by lane 0, wait, write by lane 0 (program order); 1 write by lane 5 (another
    lane: a warp-synchronizing instruction the KIR does not keep may order it: undecided);
    2 store by the elected lane, write by lane 3 (maybe the issuer: undecided); 3 store and
    write both by the elected lane (a TMA load by the same elected lane); 4 a warp-collective
    write (stmatrix) and then the store, no barrier; 5 a write by lane 7 then the store by the
    elected lane, no barrier (undecided); 6 store and write by the elected lane, no wait;
    7 a bulk reduce never waited for and no conflicting write (a note); 8 a TMA load by the
    elected lane landing in the source, then the store (the landing may follow the store's
    read: undecided); 9 the store, its wait, then such a load (PASS); 10 store by lane 0, wait,
    then every lane writes 16 bytes (lane 0's ordered, the others as in 1: undecided); 11 as
    1 with a warp sync (bar.warp.sync -1) between the wait and the write (PASS)."""
    f = "same_thread.py"
    w0 = c(0)
    body = [
        if_(mode_is(0, 1, 11), [store(c(0), 1024, f"{f}:2", lane=0, kind="bulk")],
            [when(mode_is(2, 3, 6), [store(c(0), 1024, f"{f}:3", kind="bulk")], f"{f}:3")], f"{f}:2"),
        when(mode_is(7), [store(c(0), 1024, f"{f}:4", kind="bulk_reduce")], f"{f}:4"),
        commit(f"{f}:5"),
        when(mode_is(0, 1, 2, 3, 11), [bwait(0, True, f"{f}:6")], f"{f}:6"),
        when(mode_is(11), [ev("warp_sync", f"{f}:24"), write1(c(0), 16, f"{f}:25", w0, c(5))], f"{f}:24"),
        when(mode_is(0), [write1(c(0), 16, f"{f}:7", w0, c(0))], f"{f}:7"),
        when(mode_is(1), [write1(c(0), 16, f"{f}:8", w0, c(5))], f"{f}:8"),
        when(mode_is(2), [write1(c(0), 16, f"{f}:9", w0, c(3))], f"{f}:9"),
        when(mode_is(3, 6), [write1(c(0), 16, f"{f}:10", w0)], f"{f}:10"),
        when(mode_is(4), [write1(c(0), 16, f"{f}:11", w0, sync=True),
                          store(c(0), 1024, f"{f}:12", kind="bulk"), commit(f"{f}:12")], f"{f}:11"),
        when(mode_is(5), [write1(c(0), 16, f"{f}:13", w0, c(7)),
                          store(c(0), 1024, f"{f}:14", kind="bulk"), commit(f"{f}:14")], f"{f}:13"),
        when(mode_is(7), [write1(c(4096), 16, f"{f}:15", w0, c(0))], f"{f}:15"),
        when(mode_is(8), [write1(c(0), 1024, f"{f}:16", w0, async_=True),
                          store(c(0), 1024, f"{f}:17", kind="bulk"), commit(f"{f}:17")], f"{f}:16"),
        when(mode_is(9), [store(c(0), 1024, f"{f}:18", kind="bulk"), commit(f"{f}:18"),
                          bwait(0, True, f"{f}:19"), write1(c(0), 1024, f"{f}:20", w0, async_=True)],
             f"{f}:18"),
        when(mode_is(10), [store(c(0), 1024, f"{f}:21", lane=0, kind="bulk"), commit(f"{f}:21"),
                           bwait(0, True, f"{f}:22"), write_threads(c(0), f"{f}:23", threads=32)],
             f"{f}:21"),
    ]  # fmt: skip
    roles = [role("w", 1, body)]
    inputs = [
        inp("lane0_lane0", MODE=0),
        inp("lane0_lane5", MODE=1),
        inp("elect_lane3", MODE=2),
        inp("elect_elect", MODE=3),
        inp("collective_before", MODE=4),
        inp("lane7_before_elect", MODE=5),
        inp("elect_elect_no_wait", MODE=6),
        inp("never_completed", MODE=7),
        inp("landing_before", MODE=8),
        inp("landing_after_wait", MODE=9),
        inp("lane0_warp_after_wait", MODE=10),
        inp("lane0_sync_lane5", MODE=11),
    ]
    return kernel("same_thread", roles, inputs, ("MODE",))


def warp_syncs():
    """Warp syncs (`warp_sync`: a full-warp bar.warp.sync or elect.sync). MODE 0: role st
    (warp 0) per tile waits `full`, each lane l stores its 64 bytes [64 l, +64) (one store
    per lane), commits, waits `.read`, syncs the warp (elect.sync) and its elected lane
    arrives on `empty` (`threads_per_issue` 1); role wr (warp 1) per tile waits `empty`,
    every lane writes its 64 bytes, syncs the warp and its elected lane arrives on `full`.
    The elected lane's arrive after the warp sync shows every lane passed what precedes it
    (each one-warp role's warp syncs an exact named barrier of the role alone): PASS. MODE 1:
    no warp syncs (only the lockstep reading orders: undecided). MODE 2: st syncs before its
    wait_group (its lanes' stores are not shown complete: undecided). MODE 3: role red (warps
    2 and 3) per tile waits `.read`, syncs, lets every lane of warp 2 write [4096 + 64 l, +64),
    syncs again, and the elected lane of warp 2 reduces [4096, 6144) with a TMA reduce and
    commits: the warp syncs order the lanes' writes after the previous reduce's wait and before
    the next reduce, within warp 2 (PASS). MODE 4: as 3 without the second sync (the writes
    are ordered before the reduce only if the elected lane is the writing lane: undecided).
    MODE 5: as 3 with the writes by warp 3, which a warp sync does not order against warp 2
    (FAIL F1)."""
    f = "warp_syncs.py"
    i, lane = var("i"), var("l")
    sync = ev("warp_sync", f"{f}:7")
    synced = cmp("ne", var("MODE"), c(1))

    def lanes(body, loc):
        return for_("l", c(0), c(32), body, loc)

    get = [ev("bulk_store", f"{f}:12", kind="tensor", warp=c(0), lane=lane, sym=SYM,
              src=b("mul", lane, c(64)), bytes=64)]  # fmt: skip
    st = [
        wait("full", b("and", i, c(1)), f"{f}:11"),
        lanes(get, f"{f}:12"),
        commit(f"{f}:13"),
        when(mode_is(2), [ev("warp_sync", f"{f}:14")], f"{f}:14"),
        bwait(0, True, f"{f}:15"),
        when(mode_is(0, 3, 4, 5), [ev("warp_sync", f"{f}:16")], f"{f}:16"),
        arrive("empty", f"{f}:17"),
    ]
    wr = [
        wait("empty", b("xor", b("and", i, c(1)), c(1)), f"{f}:3"),
        lanes([write1(b("mul", lane, c(64)), 64, f"{f}:4", c(1), lane)], f"{f}:4"),
        when(synced, [sync], f"{f}:7"),
        arrive("full", f"{f}:8"),
    ]
    red = [
        bwait(0, True, f"{f}:21"),
        ev("warp_sync", f"{f}:22"),
        lanes(
            [
                write1(
                    b("add", c(4096), b("mul", lane, c(64))),
                    64,
                    f"{f}:23",
                    {"e": "select", "c": mode_is(5), "a": c(3), "b": c(2), "w": 32},
                    lane,
                )
            ],
            f"{f}:23",
        ),  # fmt: skip
        when(mode_is(3, 5), [ev("warp_sync", f"{f}:24")], f"{f}:24"),
        store(c(4096), 2048, f"{f}:25", warp=2, kind="tensor_reduce"),
        commit(f"{f}:25"),
    ]
    roles = [
        role("st", 1, [for_("i", c(0), var("T"), st, f"{f}:10")]),
        role("wr", 1, [for_("i", c(0), var("T"), wr, f"{f}:2")]),
        role("red", 2, [when(mode_is(3, 4, 5), [for_("i", c(0), var("T"), red, f"{f}:20")], f"{f}:20")]),
    ]  # fmt: skip
    inputs = [
        inp("elect_arrive_2", MODE=0, T=2),
        inp("elect_arrive_3", MODE=0, T=3),
        inp("no_sync_2", MODE=1, T=2),
        inp("sync_before_wait_2", MODE=2, T=2),
        inp("two_warps_2", MODE=3, T=2),
        inp("two_warps_one_sync_2", MODE=4, T=2),
        inp("other_warp_2", MODE=5, T=2),
    ]
    return kernel("warp_syncs", roles, inputs, ("MODE", "T"),
                  barriers=(("full", 1), ("empty", 1)))  # fmt: skip


def assume_stop():
    """A 1-warp role: lane 0's bulk store of shared bytes [0, 1024), commit, then an `assume`
    (KIR change 16) of MODE == 0 and lane 0's 16-byte write at 0 with no wait (an F1
    violation where reached). MODE: 0 the assumption holds (the write FAILs as usual); 1 it
    does not: the role stops before the write, so P1-2 is undecided, not FAIL; 2 lane 5
    writes before the assumption, which does not hold either: undecided too, the pair is not
    listed (P1-2 decides pairs only in clusters whose roles all ran to their end, as after an
    out-of-bounds metadata load)."""
    f = "assume_stop.py"
    w0 = c(0)
    body = [
        store(c(0), 1024, f"{f}:2", lane=0, kind="bulk"),
        commit(f"{f}:3"),
        when(mode_is(2), [write1(c(0), 16, f"{f}:4", w0, c(5))], f"{f}:4"),
        {"op": "assume", "cond": mode_is(0), "msg": "the write misses the capture", "loc": f"{f}:5"},
        write1(c(0), 16, f"{f}:6", w0, c(0)),
    ]  # fmt: skip
    roles = [role("w", 1, body)]
    inputs = [inp("holds", MODE=0), inp("fails", MODE=1), inp("pair_before", MODE=2)]
    return kernel("assume_stop", roles, inputs, ("MODE",))


def misses():
    """A 1-warp role: per tile i of T, lane 0 bulk-stores 16 bytes from smem + SRC (a parameter:
    a source without static bounds), commits and waits for it. The store's `misses` (KIR change
    19) name smem [0, 4) (a write under a data predicate), [64, 72) (an mbarrier object) and
    [4096, 4100) (tcgen05.alloc's address slot): where the bytes it reads meet one, P1-2 is
    undecided (U5) and the role goes on. SRC 48 ends at [64, 72) and 72 starts at its end
    (PASS), 49 and 71 meet one byte of it (U5); -8 meets [0, 4) (offsets read signed; read
    unsigned the source would miss it: a false PASS); 4090 over three tiles (one U5 line for
    the three stores). MODE 1: lane 0 also writes the source after the store, before the wait
    (F1: FAIL, beside the U5 line where the source meets a run); 2: lane 5 writes it after
    the wait (U2, beside U5: one `not decided` head line names both)."""
    f = "misses.py"
    st = store(var("SRC"), 16, f"{f}:3", lane=0, kind="bulk")
    st["misses"] = [{"lo": 0, "hi": 4, "what": "st.shared under a data predicate"},
                    {"lo": 64, "hi": 72, "what": "an mbarrier object"},
                    {"lo": 4096, "hi": 4100, "what": "tcgen05.alloc's address slot"}]  # fmt: skip
    body = [
        for_("i", c(0), var("T"), [
            st,
            commit(f"{f}:4"),
            when(mode_is(1), [write1(var("SRC"), 16, f"{f}:5", c(0), c(0))], f"{f}:5"),
            bwait(0, True, f"{f}:6"),
            when(mode_is(2), [write1(var("SRC"), 16, f"{f}:7", c(0), c(5))], f"{f}:7"),
        ], f"{f}:2"),
    ]  # fmt: skip
    inputs = [
        inp("ends_at_run", MODE=0, SRC=48, T=1),
        inp("one_byte_into_run", MODE=0, SRC=49, T=1),
        inp("last_byte_of_run", MODE=0, SRC=71, T=1),
        inp("starts_at_run_end", MODE=0, SRC=72, T=1),
        inp("negative_offset", MODE=0, SRC=-8, T=1),
        inp("three_tiles", MODE=0, SRC=4090, T=3),
        inp("racy_write_meets", MODE=1, SRC=0, T=1),
        inp("racy_write_misses", MODE=1, SRC=16, T=1),
        inp("other_lane_meets", MODE=2, SRC=0, T=1),
    ]
    return kernel("misses", [role("w", 1, body)], inputs, ("MODE", "SRC", "T"))


def staging_lane0():
    """The staging buffer of the CuTe DSL race kernel (tests/e2e/cases/store_reuse_staging_cute.json,
    tests/e2e/kernels/lkv_e2e_store_reuse_cute.py `Staging`): per tile of T, the 128 threads of
    one 4-warp role write a 8192-byte buffer (64 bytes each), sync (`cute.arch.barrier()`,
    bar.sync 0 of the CTA's 128 threads), and thread 0 (lane 0 of warp 0, no elect.sync)
    TMA-stores it and commits; after the loop thread 0 waits `.read`. MODE 0 (drain): before
    the writes thread 0 waits `.read` and the CTA syncs (PASS); 1 (race): neither (FAIL from
    the second tile on: thread 0's write against its own store, the other threads' too)."""
    f = "staging_lane0.py"
    t = var("t")
    body = [
        when(mode_is(0), [bwait(0, True, f"{f}:4"), nbar(0, 128, f"{f}:5")], f"{f}:4"),
        for_("t", c(0), c(128),
             [write1(b("mul", t, c(64)), 64, f"{f}:8", b("udiv", t, c(32)), b("urem", t, c(32)))],
             f"{f}:8"),
        nbar(0, 128, f"{f}:10"),
        store(c(0), 8192, f"{f}:12", lane=0),
        commit(f"{f}:13"),
    ]  # fmt: skip
    roles = [role("staging", 4, [for_("i", c(0), var("T"), body, f"{f}:2"),
                                 bwait(0, True, f"{f}:15")])]  # fmt: skip
    inputs = [
        inp("drain_three_tiles", MODE=0, T=3),
        inp("race_one_tile", MODE=1, T=1),
        inp("race_three_tiles", MODE=1, T=3),
    ]
    return kernel("staging_lane0", roles, inputs, ("MODE", "T"), cta_threads=128)


# ------------------------------------------------------------------ landings


def landing():
    """A 1-warp role, one mbarrier `full` (count 1): per tile i of T, the elected lane
    expects 1024 bytes on `full`, a TMA load of 1024 bytes lands in the store source
    [0, 1024) on `full` (the landing names that slot, its tma_load next), the role waits
    for phase i + 1, the elected lane stores the source and waits `.read` for it. MODE:
    0 as described (the wait's phase needs the bytes of every load issued before it, so the
    landing is complete before the store: PASS); 1 the store before the wait (undecided);
    2 a second load (into [4096, 5120)) on `full` without its own expect_tx, before the wait
    (the phase can complete with either load's bytes: undecided); 3 the landing names no
    slot (undecided); 4 the load is one block of two TMA messages: two landings of 512
    bytes on `full`, then its tma_load (the second landing is between the first and the
    load: PASS as 0)."""
    f = "landing.py"
    i = var("i")
    w0 = c(0)

    def load(loc, off, bar):
        return [write1(c(off), 1024, loc, w0, async_=True, bar=bar),
                ev("tma_load", loc, desc="src", coords=[c(0)], bar="full", idx=c(0))]  # fmt: skip

    def block(loc):
        return [write1(c(0), 512, loc, w0, async_=True, bar="full"),
                write1(c(512), 512, loc, w0, async_=True, bar="full"),
                ev("tma_load", loc, desc="src", coords=[c(0)], bar="full", idx=c(0))]  # fmt: skip

    wait_ = wait("full", b("urem", i, c(2)), f"{f}:5")
    store_ = [store(c(0), 1024, f"{f}:6", kind="bulk"), commit(f"{f}:6")]
    body = [
        for_("i", c(0), var("T"), [
            ev("expect_tx", f"{f}:2", bar="full", idx=c(0), bytes=c(1024)),
            arrive("full", f"{f}:2"),
            if_(mode_is(3), load(f"{f}:3", 0, None),
                [if_(mode_is(4), block(f"{f}:3"), load(f"{f}:3", 0, "full"), f"{f}:3")], f"{f}:3"),
            when(mode_is(2), load(f"{f}:4", 4096, "full"), f"{f}:4"),
            if_(mode_is(1), store_ + [wait_], [wait_] + store_, f"{f}:5"),
            bwait(0, True, f"{f}:7"),
        ], f"{f}:1"),
    ]  # fmt: skip
    src = {"name": "src", "kind": "desc", "elem_bytes": 4, "shape": [c(256)],
           "strides": [c(1)], "box": [256], "segments": None, "role": "input",
           "metadata": False}  # fmt: skip
    roles = [role("w", 1, body)]
    inputs = [
        inp("resolved_1", MODE=0, T=1),
        inp("resolved_2", MODE=0, T=2),
        inp("store_before_wait_2", MODE=1, T=2),
        inp("load_ahead_1", MODE=2, T=1),
        inp("no_slot_1", MODE=3, T=1),
        inp("two_messages_2", MODE=4, T=2),
    ]
    return kernel("landing", roles, inputs, ("MODE", "T"), barriers=(("full", 1),),
                  tensors=[src])  # fmt: skip


# ------------------------------------------------------------- a lander's handoff


def lander_handoff():
    """Role l (1 warp) per tile i of T waits `empty` (producer parity), its 32 lanes write
    16 bytes each of the store source of tile i, [2048 + 512 i, +512), then its elected lane
    issues a TMA load into [0, 1024) completing on `full`, which l neither arrives on nor
    expects (a lander, Ledger.lean "Landers"). Role c (1 warp, every thread arrives) per tile
    expects the 1024 bytes on `full` and arrives, waits for phase i + 1, stores the source of
    tile i with its elected lane, waits `.read` for it and arrives on `empty`. Phase i + 1 of
    `full` needs l's load i (its lander attribution holds), so l had issued it before c's
    wait returned (landings carry order). MODE: 0 a warp sync of l between the writes and the
    load (every lane passed the writes before the load: PASS); 1 none (the elected lane's
    load shows only its own writes before the store: the other lanes' are ordered only in
    the lock reading, undecided)."""
    f = "lander_handoff.py"
    i = var("i")
    t = var("t")
    src = b("add", c(2048), b("mul", i, c(512)))
    lanes = for_("t", c(0), c(32), [write1(b("add", src, b("mul", t, c(16))), 16, f"{f}:4",
                                           c(0), t)], f"{f}:4")  # fmt: skip
    l_body = [
        wait("empty", b("xor", b("and", i, c(1)), c(1)), f"{f}:3"),
        lanes,
        when(mode_is(0), [ev("warp_sync", f"{f}:5")], f"{f}:5"),
        write1(c(0), 1024, f"{f}:6", c(0), async_=True, bar="full"),
        ev("tma_load", f"{f}:6", desc="src", coords=[c(0)], bar="full", idx=c(0)),
    ]
    c_body = [
        ev("expect_tx", f"{f}:11", bar="full", idx=c(0), bytes=c(1024)),
        arrive("full", f"{f}:11"),
        wait("full", b("and", i, c(1)), f"{f}:12"),
        store(src, 512, f"{f}:13", kind="bulk"),
        commit(f"{f}:13"),
        bwait(0, True, f"{f}:14"),
        arrive("empty", f"{f}:15"),
    ]
    desc = {"name": "src", "kind": "desc", "elem_bytes": 4, "shape": [c(256)],
            "strides": [c(1)], "box": [256], "segments": None, "role": "input",
            "metadata": False}  # fmt: skip
    cons = role("c", 1, [for_("i", c(0), var("T"), c_body, f"{f}:10")])
    cons["threads_per_issue"] = 32
    roles = [role("l", 1, [for_("i", c(0), var("T"), l_body, f"{f}:2")]), cons]
    inputs = [inp("warp_sync_3", MODE=0, T=3), inp("no_warp_sync_3", MODE=1, T=3)]
    return kernel("lander_handoff", roles, inputs, ("MODE", "T"),
                  barriers=(("full", 32), ("empty", 32)), tensors=[desc])  # fmt: skip


# ------------------------------------------------------------- a pair's landings


def pair_chain():
    """A 2-CTA cluster, a cta_group::2 chain: per tile i of T a producer of each CTA waits
    `empty` and loads 1024 bytes into its CTA's buffer [0, 1024) on the pair leader's `full`
    (a cta_group::2 TMA load, `leader`; only rank 0 expects the bytes of both CTAs and
    arrives); rank 0's MMA role waits `full` and commits on `done` of both CTAs; each CTA's
    bias role waits `done` and arrives on `empty`, and after its loop bulk-stores the buffer.
    MODE: 0 as described (each landing names the leader's slot: complete before the store by
    `full`'s bytes, PASS); 1 the landings name no slot (issued before the store only in the
    lock reading, by the bytes of `full`: undecided, not FAIL); 2 the bias role stores before
    its last `done` wait (the last load may still land: FAIL F1); 3 no pair leader: each CTA's
    loads complete on its own `full`, which its own MMA role waits (PASS)."""
    f = "pair_chain.py"
    i = var("i")
    t = var("T")
    rank = b("urem", {"e": "pid", "axis": 0, "w": 32}, c(2))
    r0 = cmp("eq", rank, c(0))
    w0 = c(0)

    def load(leader):
        e = ev("tma_load", f"{f}:6", desc="src", coords=[c(0)], bar="full", idx=c(0))
        if leader:
            e["leader"] = True
        return e

    landing = [
        if_(mode_is(3), [write1(c(0), 1024, f"{f}:6", w0, async_=True, bar="full"), load(False)],
            [if_(mode_is(1), [write1(c(0), 1024, f"{f}:6", w0, async_=True)],
                 [write1(c(0), 1024, f"{f}:6", w0, async_=True, bar="full", leader=True)], f"{f}:6"),
             load(True)], f"{f}:6"),
    ]  # fmt: skip
    expect = if_(mode_is(3), [ev("expect_tx", f"{f}:4", bar="full", idx=c(0), bytes=c(1024)),
                              arrive("full", f"{f}:4")],
                 [when(r0, [ev("expect_tx", f"{f}:4", bar="full", idx=c(0), bytes=c(2048)),
                            arrive("full", f"{f}:4")], f"{f}:4")], f"{f}:4")  # fmt: skip
    prod = [
        for_("i", c(0), t, [wait("empty", b("xor", b("urem", i, c(2)), c(1)), f"{f}:3"), expect]
             + landing, f"{f}:2"),
    ]  # fmt: skip
    commit_done = ev("commit_arrive", f"{f}:12", bar="done", idx=c(0))
    commit_both = dict(commit_done, cta_mask=c(3))
    mma = [
        if_(mode_is(3), [for_("i", c(0), t, [wait("full", b("urem", i, c(2)), f"{f}:11"), commit_done], f"{f}:10")],
            [when(r0, [for_("i", c(0), t, [wait("full", b("urem", i, c(2)), f"{f}:11"), commit_both],
                            f"{f}:10")], f"{f}:10")], f"{f}:10"),
    ]  # fmt: skip
    step = [wait("done", b("urem", i, c(2)), f"{f}:21"), arrive("empty", f"{f}:22")]
    out = [store(c(0), 1024, f"{f}:24", kind="bulk"), commit(f"{f}:24")]
    last = [
        wait("done", b("urem", b("sub", t, c(1)), c(2)), f"{f}:26"),
        arrive("empty", f"{f}:26"),
    ]
    bias = [
        if_(mode_is(2), [for_("i", c(0), b("sub", t, c(1)), step, f"{f}:20")] + out + last,
            [for_("i", c(0), t, step, f"{f}:20")] + out, f"{f}:20"),
        bwait(0, True, f"{f}:28"),
    ]  # fmt: skip
    src = {"name": "src", "kind": "desc", "elem_bytes": 4, "shape": [c(256)],
           "strides": [c(1)], "box": [256], "segments": None, "role": "input",
           "metadata": False}  # fmt: skip
    roles = [role("prod", 1, prod), role("mma", 1, mma), role("bias", 1, bias)]
    inputs = [
        inp("leader_slot_2", MODE=0, T=2),
        inp("leader_slot_3", MODE=0, T=3),
        inp("no_slot_3", MODE=1, T=3),
        inp("store_early_3", MODE=2, T=3),
        inp("own_cta_3", MODE=3, T=3),
    ]
    k = kernel("pair_chain", roles, inputs, ("MODE", "T"), grid=2,
               barriers=(("full", 1), ("done", 1), ("empty", 1)), tensors=[src])  # fmt: skip
    k["cluster"] = [2, 1, 1]
    return k


def blocked():
    """Role a writes 16 bytes of shared memory [0, 16) that role b's bulk store reads, with
    no happens-before between them. MODE 0: a writes after a wait on `never`, which nothing
    arrives on (the ledger finds it blocked: in the lockstep model the write never runs, so
    the pair is undecided, U4, not FAIL); 1: no such wait (FAIL F1)."""
    f = "blocked.py"
    a_body = [when(mode_is(0), [wait("never", c(0), f"{f}:2")], f"{f}:2"),
              write1(c(0), 16, f"{f}:3", c(0))]  # fmt: skip
    b_body = [store(c(0), 1024, f"{f}:10", warp=1, kind="bulk"), commit(f"{f}:10"),
              bwait(0, True, f"{f}:11")]  # fmt: skip
    inputs = [inp("after_blocked_wait", MODE=0), inp("no_wait", MODE=1)]
    return kernel("blocked", [role("a", 1, a_body), role("b", 1, b_body)], inputs, ("MODE",),
                  barriers=(("never", 1),))  # fmt: skip


def blocked_cross():
    """Two CTAs without clusters, one 1-warp role: CTA 0's lane 0 stores through the
    tensormap at scratch+0 and waits for it, CTA 1 writes that tensormap (no happens-before
    across clusters). MODE 0: CTA 1 writes after a wait on `never`, which nothing arrives on
    (the ledger finds it blocked: in the lockstep model the write never runs, so the pair is
    undecided, U4, not FAIL); 1: no such wait (FAIL F2)."""
    f = "blocked_cross.py"
    body = [
        if_(cmp("eq", {"e": "pid", "axis": 0, "w": 32}, c(0)),
            [store(c(0), 1024, f"{f}:2", lane=0, tmap=c(0, 64)), commit(f"{f}:2"),
             bwait(0, True, f"{f}:3")],
            [when(mode_is(0), [wait("never", c(0), f"{f}:5")], f"{f}:5"),
             tmapw(c(0, 64), 0, f"{f}:6")], f"{f}:1"),
    ]  # fmt: skip
    inputs = [inp("after_blocked_wait", MODE=0), inp("no_wait", MODE=1)]
    return kernel("blocked_cross", [role("w", 1, body)], inputs, ("MODE",), grid=2,
                  barriers=(("never", 1),))  # fmt: skip


# ------------------------------------------------------------ another CTA's write


def cluster_remote():
    """A 2-CTA cluster, one 1-warp role per CTA: lane 0 stores its CTA's shared bytes
    [0, 1024) with a bulk store, then writes 16 bytes into the peer CTA's shared memory (an
    st.async: `cta` the peer's rank, `async`) and waits for its store. MODE 0: at offset 0,
    inside the peer's store source, with no happens-before between the CTAs (FAIL F1);
    1: at offset 4096 (PASS)."""
    f = "cluster_remote.py"
    peer = b("xor", b("urem", {"e": "pid", "axis": 0, "w": 32}, c(2)), c(1))
    off = {"e": "select", "c": mode_is(0), "a": c(0), "b": c(4096), "w": 32}
    w = write1(off, 16, f"{f}:4", c(0), c(0), async_=True)
    w["cta"] = peer
    body = [
        store(c(0), 1024, f"{f}:2", lane=0, kind="bulk"),
        commit(f"{f}:2"),
        w,
        bwait(0, True, f"{f}:5"),
    ]
    inputs = [inp("into_source", MODE=0), inp("elsewhere", MODE=1)]
    k = kernel("cluster_remote", [role("w", 1, body)], inputs, ("MODE",), grid=2)
    k["cluster"] = [2, 1, 1]
    return k


def fixtures():
    ks = (staging(), staging_wide(), epilogue(), epilogue_idle(), every_lane(),
          every_lane("every_lane_tpi1", tpi=1), every_lane("every_lane_per_warp", per_warp=True),
          every_lane("every_lane_flag", tpi=1, every=True),
          every_lane_mixed(), issuer_release(),
          issuer_release("issuer_release_other_lane", who_lane=1),
          issuer_release("issuer_release_elected", store_lane=None),
          issuer_release("issuer_release_early", early=True),
          tmap_rebuild(), handoff(), same_thread(), warp_syncs(), landing(), lander_handoff(),
          pair_chain(),
          blocked(), blocked_cross(), cluster_remote(), assume_stop(), misses(),
          staging_lane0())  # fmt: skip
    return {k["kernel"]: k for k in ks}


def main():
    write(fixtures())


if __name__ == "__main__":
    main()
