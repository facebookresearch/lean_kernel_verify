# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Synchronization rows of the PTX frontend besides plain mbarriers:
tcgen05, cluster launch control (CLC), mbarrier invalidation and the cluster-scope
barrier forms.

    PREFIXES                          the mnemonics mem.Memory.execute routes here
    execute(tr, i, mnemonic)          one instruction of a role (interp.Translator)
    finish(translators) -> bool       after every role: the invalidated slots' check, the
                                      CLC role prologue; whether the kernel uses CLC
                                      (Facts.clc)
    use_ranges(translators)           the byte ranges of dynamic mbarrier offsets over
                                      slots (BarrierUse.rng), for the CuTe array split
    wait_reaches(translators, arrays, params)
                                      per role and array, `wait_reach` events bounding
                                      its waits' indices per CTA (KIR change 37)
    top_const(offset) -> int          the constant that picks an mbarrier offset's array

The plain mbarrier rows (init, arrive, expect_tx, the wait pseudo-instruction) and the
named barriers (bar/barrier.sync/arrive: no P0 event, as both legacy frontends drop
them; .aligned forms need a warp-uniform mask) stay in mem.py.

tcgen05 (P0): the P0 specs do not see TMEM, as neither legacy frontend's P0 pass does
(TTGIR drops ttng.tmem_*, CuTe takes the tcgen05 ops as data). So alloc, dealloc,
relinquish_alloc_permit, ld, st, wait::ld/st, cp, shift and mma emit nothing; a
.sync.aligned form needs a mask uniform in each warp (interp.Translator.aligned);
tcgen05.ld's registers are Data. tcgen05.commit[.mbarrier::arrive::one] is a
`commit_arrive` once per issuing thread (ISA: the mbarrier tracks the completion of the
executing thread's prior async tcgen05 ops; the CuTe frontend's rule; the TTGIR
frontend's one per tc_gen5_mma barrier or tc_gen5_commit is the same count where one
thread issues it). The P1 pass adds its tmem events before these rules run (tmem.py,
from interp.Translator.execute); nothing here hides what it needs. cta_group::2 needs a
cluster of CTA pairs, a multicast commit has the commit_arrive's cta_mask (cluster.py).

CLC (both families; the schedules with_clc, the tables clc_tensors):
  * try_cancel [resp], [mbar] -> `tma_load(__clc_response, [0], mbar)` per issuing
    thread: the 16-byte response lands through the async proxy and completes its
    transaction bytes on the barrier. .multicast::cluster::all is the same with a cluster
    of one CTA; in a cluster of n > 1 CTAs (TLX multi_ctas: the cluster's rank-0 CTA asks
    for the next pending cluster, ISA clusterlaunchcontrol.try_cancel) the response lands
    at the same address of every CTA of the cluster, its bytes completing on each one's
    mbarrier at the same offset: `cta_mask` (1 << n) - 1. Without it only the asking CTA
    receives the response (a `tma_load` without `cta_mask`): one fixed CTA of the cluster,
    by its rank (_cta_ranks: the uniform conditions over it are functions of its
    coordinates in the cluster), must ask, and only CTAs among the asking ones may query
    (the schedule model hands an entry to every query); a CTA that waits for such a
    response without asking never gets its bytes (P0-4).
  * ld.shared.b128 r, [a] -> r holds a CLC response token (ClcResponse, a Data: any use
    but the queries below is refused as data); so does mov.b128 r, {lo, hi} of the two
    halves of one ld.shared.v2.b64 {lo, hi}, [a] of a try_cancel's response address
    translated before it (the CuTe DSL kernels' inline asm). A queried token must have been read from
    the response address of a try_cancel of the kernel (any role), after a wait of the
    reading role on that try_cancel's mbarrier (earlier in its code: flow-insensitive);
    finish() refuses any other (the model hands out the schedule entry whatever the
    kernel reads, so a stale or wrong buffer would pass).
  * query_cancel.is_canceled p, r: one query by the whole role (the mask must be true):
    `let clc<k> = load(__clc_schedule, [pid.x, __clc_k])`, then `__clc_k += 1`;
    p = clc<k> != -1, and r's token remembers clc<k> and p.
  * query_cancel.get_first_ctaid.v4 {x, y, z, _}, r of a queried token, predicated by
    its p (ISA: undefined on a response that is not canceled): x = clc<k>, y, z =
    (clc<k> == -1 ? -1 : 0) (the mov defaults before it stay where p is false); the
    per-axis forms get_first_ctaid::x/::y/::z d, r (CuTe DSL 4.6.1) give that one.
    Unpredicated, each destination is defined only where p holds (interp.Conditional:
    Data, but read as its value in a uniform If arm or under a guard that implies p, or
    in a selp that picks it only under p; the CuTe DSL kernels' `if cancelled != 0`).
  Any other use of a response is refused. finish() gives every role the prologue
  `let __clc_k = 0; if __clc_launched[pid.x] != 0 { body }` (a CTA the schedule never
  launches runs nothing) when some role uses CLC. The family assembly declares
  __clc_response, __clc_schedule and __clc_launched and makes the per-schedule inputs
  (Facts.clc, frontend/ttgir/to_kir.py).

Wait reach (KIR change 37, wait_reaches): per role and barrier array its waits name, the
`wait_reach` events at the start of its body bound the indices those waits take in each CTA
(frontend_ptx.md, "Memory"), from the same variable ranges.

Pipeline stages (CuTe policy): a run of barriers that one guard block and one .loc
initialize (DSL 4.4.2 gives every pipeline's inits the same .loc, and LLVM merges guard
blocks) is split by the slots each dynamic use may take (mem._split, the CuTe frontend's
_split_arrays). A stage index is a loop-carried or merged slot, `i = i + 1 == S ? 0 : i +
1`, whose expression alone has no interval: use_ranges gives every KIR variable of a role
the hull of the values its lets assign anywhere (flow-insensitive, so it holds wherever
the variable is read), to a fixed point, with `select(x == k, a, x)` excluding k from x
in the else arm; a range that keeps growing is unknown (the run stays whole). Only an
index that varies is narrowed: an offset over slots proved invariant (LLVM unrolled the
stages into copies) keeps the unknown interval of its expression, as without the
analysis, so its run stays whole as the CuTe frontend's dynamic index over the stages
keeps it.

mbarrier.inval [a] of a constant slot, with no runtime condition (a dynamic slot or a
runtime condition is refused), is an `inval` event (KIR change 26, once per role): the
slot's lifetime ends, and a bar_init of the role after it starts the slot's next lifetime,
a barrier of its own (KIR change 33). Lean decides them (P0-4: a slot only its own role
uses, whose asynchronous arrivals and TMA bytes its waits observe before the inval; a slot
other roles use too, whose events happen before the inval (KIR change 44); a
later event of the role on the slot before its next bar_init is a kernel error; a second
lifetime of a slot another role also uses, and in a P1 KIR an inval of such a slot, is a
model limit), e.g. Triton's pipelined `tl.dot` loops, which wait for their last MMAs
after the loop and invalidate the barrier at the end, once per instance of the loop in a
persistent kernel. The P0 pass removes a private synchronous cycle instead: TLX's
tlx.async_dot without mBarriers waits for its MMAs on a compiler barrier,
`init(n); tcgen05.commit; wait(parity 0); inval` in each iteration. The cycle is the
role's events on the slot (a constant offset) since its last bar_init: that init of a
constant count n, arrivals (arrive, commit_arrive on the issuing CTA's slot, each of
statically known issuing threads) adding up to exactly n, then one wait of parity 0;
each of them, and the inval (statically known issuing threads, no runtime condition), in
one KIR statement list (no uniform branch or loop between them). So the wait returns
once the arrivals land (a commit's when its MMAs complete), the phase is complete and
nothing is pending when the slot is invalidated: the cycle only orders the role after
its own arrivals, which no P0 spec sees (P0 has no TMEM), and its events are removed.
finish() refuses a kernel in which any other event names that slot (another role's, or
this role's outside such a cycle: an inval does not make a later use valid). The P1
pass keeps the cycle and emits its inval: the commit and wait order the role's tcgen05
ops before what follows (P1-1: a cp/mma completes at a landed later commit of its
thread), and the object's bytes are shared bytes written outside the events (P1-2,
P1-3: bulk.fixed). In a warp-specialize dispatch an inval of the default is `joined` (KIR
change 44, _joined) where its fork-barrier count is at least w + 1 for every worker, w the
worker's count at its last mbarrier event, and the worker reaches that (w + 1)-th fork
barrier: barrier 1 over the whole CTA, whose phase k completes after every thread's k-th
arrival, so every worker event precedes the inval (Triton's invalidation of its barriers
after the dispatch's join); Lean then decides an inval of a slot the workers use too.

Cluster scope: barrier.cluster.*, mbarrier.arrive(.expect_tx).shared::cluster (a remote
arrive) and mbarrier.complete_tx go to cluster.py.
"""

import collections
import itertools
import json
import math
import re
from dataclasses import dataclass, field

from . import bulk, cluster, expr as E, regions as R
from .interp import (
    _conjuncts as interp_conjuncts,
    bounds_with,
    Conditional,
    Data,
    Translator,
    Unsupported,
)

PREFIXES = (
    "tcgen05.", "clusterlaunchcontrol.", "ld.shared", "barrier.cluster",
    "mbarrier.arrive.shared::cluster", "mbarrier.arrive.expect_tx.shared::cluster",
    "mbarrier.complete_tx", "mbarrier.inval",
)  # fmt: skip

CLC_K = "__clc_k"  # the role's query counter (frontend/ttgir/to_kir.py)
CLC_SCHEDULES = ("none", "round_robin", "greedy")  # with_clc's, the default
MAX_SHARED_MEM = 232448  # bytes of shared memory a CTA may have (sm_100), for with_clc


class ClcScheduleError(ValueError):
    """with_clc cannot make an input's CLC schedule (`kind`: "gap" or "error")."""

    def __init__(self, msg: str, kind: str = "gap") -> None:
        super().__init__(msg)
        self.kind = kind


def clc_tensors() -> tuple:
    """(KIR tensors, params) of a kernel that uses CLC (Facts.clc): the 16-byte response
    every try_cancel loads, and the schedule tables with_clc fills per input."""
    tensors = [{"name": "__clc_response", "kind": "desc", "elem_bytes": 1,
                "shape": [{"e": "const", "v": 16, "w": 32}],
                "strides": [{"e": "const", "v": 1, "w": 64}], "box": [16],
                "segments": None, "role": "input", "metadata": False}]  # fmt: skip
    params = []
    for name, rank in (("__clc_schedule", 2), ("__clc_launched", 1)):
        tensors.append({"name": name, "kind": "global", "elem_bytes": 4,
                        "shape": [{"e": "var", "name": f"{name}.shape.{i}", "w": 64} for i in range(rank)],
                        "strides": [{"e": "var", "name": f"{name}.stride.{i}", "w": 64} for i in range(rank)],
                        "segments": None, "role": "input", "metadata": True})  # fmt: skip
        params += [
            {"name": f"{name}.{f}.{i}", "type": "i64"}
            for i in range(rank)
            for f in ("shape", "stride")
        ]
    return tensors, params


def with_clc(
    inp: dict, schedule: str, resident: int, cluster: tuple = (1, 1, 1)
) -> dict:
    """KIR input `inp` with a Cluster Launch Control schedule (which CTAs launch, what each
    query returns), named `<input>@clc:<schedule>`.

    Up to `resident` CTAs start at once (SMs x CTAs per SM by shared memory); the others
    are pending and may be cancelled by a running CTA's try_cancel and processed by it:
      none        every try_cancel fails; every CTA launches and runs its own tile
      round_robin pending CTAs are stolen in order, cycling over the resident CTAs
      greedy      CTA 0 steals every pending CTA
    With clusters of c = cluster[0] CTAs along x that span the grid's y and z extents
    (1-D grids: the cluster is (c, 1, 1); a (1, gy, gz) cluster of a (gx, gy, gz) grid is
    one column per x) the unit is the cluster: resident CTAs make resident // (c gy gz)
    clusters (at least one), a try_cancel cancels a whole pending cluster, and every CTA
    of the asking cluster receives the response, whose first CTA id is the cancelled
    cluster's first CTA (x, 0, 0) (each CTA adds its own rank: TLX multi_ctas). So both
    tables are per CTA x index (sync.py's query reads `[pid.x, k]`), equal within a
    cluster: a CTA launches iff its cluster does, and its k-th entry is the first x of the
    k-th cluster its cluster steals. A grid that c does not divide does not launch (KIR:
    a kernel error). ClcScheduleError for other cluster shapes and no resident CTA.
    """
    grid = list(inp["grid"]) + [1] * (3 - len(inp["grid"]))
    span = grid[1] * grid[2]  # CTAs per x index
    if tuple(cluster[1:]) != tuple(grid[1:3]):
        if span != 1:
            raise ClcScheduleError(f"input {inp['name']}: CLC with a multi-dimensional grid "
                                   f"{inp['grid']} whose clusters {list(cluster)} do not span "
                                   "its y and z extents")  # fmt: skip
        raise ClcScheduleError(f"input {inp['name']}: CLC with cluster dims {cluster}")
    if resident < 1:
        raise ClcScheduleError(f"input {inp['name']}: CLC needs at least one resident CTA, "
                               f"got {resident} (check the case's num_sms)", kind="error")  # fmt: skip
    g, c = grid[0], cluster[0]
    n = g // c  # clusters
    rc = max(1, min(g * span, resident) // (c * span))  # resident clusters
    steals = [[] for _ in range(n)]
    up = [1] * n
    if schedule != "none":
        for t in range(rc, n):
            thief = 0 if schedule == "greedy" else (t - rc) % rc
            steals[thief].append(t * c)
            up[t] = 0
    k = 1 + max((len(s) for s in steals), default=0)
    rows = [s + [-1] * (k - len(s)) for s in steals]
    table = [rows[x // c] if x // c < n else [-1] * k for x in range(g)]
    launched = [up[x // c] if x // c < n else 1 for x in range(g)]
    out = {**inp, "name": f"{inp['name']}@clc:{schedule}"}
    out["metadata"] = dict(
        inp["metadata"],
        __clc_schedule=[x for row in table for x in row],
        __clc_launched=launched,
    )
    out["params"] = dict(
        inp["params"],
        **{
            "__clc_schedule.shape.0": g,
            "__clc_schedule.shape.1": k,
            "__clc_schedule.stride.0": k,
            "__clc_schedule.stride.1": 1,
            "__clc_launched.shape.0": g,
            "__clc_launched.stride.0": 1,
        },
    )
    if "shapes" in inp:  # (the TTGIR family's inputs)
        out["shapes"] = dict(inp["shapes"], __clc_schedule=[g, k], __clc_launched=[g])
    return out


@dataclass(frozen=True)
class ClcResponse(Data):
    """The 16-byte CLC response in a register; `query` is the schedule entry an
    is_canceled read for it (a KIR variable) and `pred` the predicate it set, None
    before; `read` the ld.shared it came from: (response address, the mbarriers its
    role waited on before, instruction)."""

    query: object = None
    pred: object = None
    read: tuple = ()
    halves: tuple = ()  # the registers a mov.b128 packed it from (pack_response)


@dataclass(frozen=True)
class ClcResponseHalf(Data):
    """Bytes [8 part, 8 part + 8) of a CLC response read as 64-bit halves (the CuTe DSL
    kernels: `ld.shared.v2.b64 {lo, hi}, [a]`, or two `ld.shared.u64` at a and a + 8, then
    `mov.b128 r, {lo, hi}` before each query): Data, but the two halves of one response
    packed back in order are its response (pack_response). `read` as ClcResponse's, of
    the response address; `query` and `pred` the is_canceled result of a response packed
    from them (_query), so that a query of another packing sees it."""

    part: int = 0
    read: tuple = ()
    query: object = None
    pred: object = None


def pack_response(vals: list, regs: tuple):
    """The ClcResponse a mov.b128 r, {lo, hi} packs from the halves (part 0, part 1) of one
    response (the same address; the waits before both), in registers `regs`, else None."""
    if (
        len(vals) == 2
        and all(isinstance(v, ClcResponseHalf) for v in vals)
        and [v.part for v in vals] == [0, 1]
        and vals[0].read[0] == vals[1].read[0]
        and vals[0].read[0] is not None
        and (vals[0].query, vals[0].pred) == (vals[1].query, vals[1].pred)
    ):
        lo, hi = vals
        read = (lo.read[0], lo.read[1] & hi.read[1], lo.read[2])
        return ClcResponse(lo.origin, lo.query, lo.pred, read, regs)
    return None


def execute(tr: Translator, i, mn: str) -> None:
    if mn.startswith("tcgen05."):
        _tcgen05(tr, i, mn)
    elif mn.startswith("clusterlaunchcontrol."):
        _clc(tr, i, mn)
    elif mn == "ld.shared":
        _response(tr, i)
    elif mn == "mbarrier.inval.shared":
        _inval(tr, i)
    else:
        cluster.execute(tr, i, mn)


# ------------------------------------------------------------------- tcgen05


_ALLOC_OPS = ("tcgen05.alloc.", "tcgen05.dealloc.", "tcgen05.relinquish_alloc_permit.")


def _tcgen05(tr: Translator, i, mn: str) -> None:
    if "cta_group::2" in mn:
        cluster.pair(tr, i, mn)
    if mn.startswith("tcgen05.commit"):
        v = cluster._address(tr, i.operands[0])
        if isinstance(v, cluster.Remote) and "multicast" not in mn:
            # A commit to another CTA's mbarrier
            # (TLX tcgen05_commit(remote_view(bar, rank))): its one arrival lands on that
            # CTA's slot, which is the commit_arrive with cta_mask 1 << rank.
            cluster._several(tr, i, "a tcgen05.commit to a shared::cluster address")
            sym, off = cluster._symbol_offset(tr, i, v.addr)
            mask = E.bin("shl", E.const(1, 32), E.resize(v.cta, 32, False))
            tr.barrier_event("commit_arrive", sym, off, "thread", cta_mask=mask)
            return
        sym, off = tr.k.mem._smem(tr, i, i.operands[0])
        fields = cluster.commit_fields(tr, i, mn)  # a multicast commit's cta_mask
        tr.barrier_event("commit_arrive", sym, off, "thread", **fields)
        return
    if ".sync.aligned" in mn:  # the allocation's ops emit no event: judged per warp
        tr.aligned(mn, defer=mn.startswith(_ALLOC_OPS))
    for r in R.dests(i):  # tcgen05.ld: TMEM contents (ld.red: and their reduction)
        tr.env[r] = Data(f"{i.opcode} at {tr.loc(i)}")


# ----------------------------------------------------------------------- CLC


def _clc(tr: Translator, i, mn: str) -> None:
    if mn.startswith("clusterlaunchcontrol.try_cancel"):
        sym, off = tr.k.mem._smem(tr, i, i.operands[1])
        resp = _address(tr, i)
        zero = E.const(0, 32)
        issued = len(tr.barriers)
        n = tr.k.ncta
        if n > 1 and ".multicast::cluster::all" not in mn:
            # only the asking CTA receives the response: one CTA per cluster may ask (the
            # schedule model's one claim per cluster and round), and only it may query
            # (_query; quack's scheduler warp of rank 0, which relays the tile it decodes)
            got = _cta_ranks(tr)
            if got is None or len(got[0]) != 1:
                tr.fail(i, f"{mn} in a cluster of {n} CTAs without .multicast::cluster::all, "
                           "issued by other than one fixed CTA of the cluster (by its rank): "
                           "every asking CTA would claim a cluster of its own (gap)")  # fmt: skip
            if resp is not None:
                ranks, clusters = tr.k.clc_local.get(resp, (frozenset(), frozenset()))
                tr.k.clc_local[resp] = (ranks | got[0], clusters | got[1])
        fields = (
            {"cta_mask": E.const((1 << n) - 1, 32)}
            if n > 1 and ".multicast::cluster::all" in mn
            else {}
        )
        tr.barrier_event(
            "tma_load",
            sym,
            off,
            "thread",
            desc="__clc_response",
            coords=[zero],
            **fields,
        )
        if len(tr.barriers) > issued:  # some thread issues it: it writes `resp`
            tr.clc_cancels.append((resp, (sym, tr.uniform(off))))
            if resp is not None and resp not in tr.k.clc_responses:
                tr.k.clc_responses.append(resp)
            _ring_site(tr, i, "try_cancel", resp, (sym, tr.uniform(off)))
        bulk.clc_landed(tr, i, issued)  # P1-3: the response's mbarrier slot
        tr.uses_clc = True
        return
    reg = i.operands[-1]
    tok = tr.env.get(reg[1]) if reg[0] == "reg" else None
    if not isinstance(tok, ClcResponse):
        tr.fail(i, f"{mn} of a value that is not a CLC response read (ld.shared.b128)")
    if mn == "clusterlaunchcontrol.query_cancel.is_canceled":
        _query(tr, i, reg[1], tok)
        return
    if tok.query is None:
        tr.fail(i, f"{mn} of a CLC response no is_canceled queried")
    g = i.guard
    # Unpredicated (the CuTe DSL kernels' query): ISA-undefined for a response that is not
    # canceled, so each destination is defined only where is_canceled holds (Conditional:
    # Data, but read as the value where its use runs only under that predicate).
    bare = g is None
    if not bare and (g[1] or tok.pred is None or tr.env.get(g[0]) is not tok.pred):
        tr.fail(i, f"{mn} not predicated by the is_canceled result of its response (ISA: "
                   "undefined for a response that is not canceled)")  # fmt: skip
    x = tok.query
    y = E.select(E.cmp("eq", x, E.const(-1, 32)), E.const(-1, 32), E.const(0, 32))
    dst = i.operands[0]
    regs = dst[1] if dst[0] == "vec" else [dst]
    axis = "xyz".index(mn[-1]) if "::" in mn else 0  # get_first_ctaid::x/::y/::z
    for k, r in enumerate(regs, axis):
        if r[0] == "reg":
            w = Data(f"the 4th component of {i.opcode} at {tr.loc(i)}")
            v = x if k == 0 else y if k < 3 else w
            if bare and not isinstance(v, Data):
                v = Conditional(f"{i.opcode} at {tr.loc(i)}, undefined unless its response "
                                "is canceled", value=v, cond=tok.pred)  # fmt: skip
            tr.write(r[1], v)


def _has_pid(e) -> bool:
    return e[0] == "pid" or any(_has_pid(x) for x in E.children(e))


def _cta_ranks(tr: Translator):
    """(ranks, cluster conditions) of the CTAs that run the current instruction, by the
    conjuncts of the open uniform conditions and the uniform part of the mask that depend on
    the CTA (a pid): each must be a function of the CTA's coordinates in its cluster alone
    (`urem(pid.a, cluster[a])`, as `%cluster_ctarank` and `%cluster_ctaid` read), so that
    the ranks are the same in every cluster, or of its cluster's coordinates alone
    (`udiv(pid.a, cluster[a])`, `%clusterid`: the same in every CTA of a cluster), a
    cluster condition, which selects clusters (e.g. quack's scheduler loop, skipped by a
    cluster with no first tile) and is returned apart; None otherwise."""
    dims = tr.k.cluster
    conds = [c for u in (*tr.uconds, tr.split_mask()[0]) for c in interp_conjuncts(u)
             if _has_pid(c)]  # fmt: skip
    ranks, clusters = set(range(tr.k.ncta)), set()
    for c in conds:
        per = []
        for r in range(tr.k.ncta):
            xyz = (r % dims[0], r // dims[0] % dims[1], r // (dims[0] * dims[1]))
            x = c
            for a in range(3):
                x = E.subst_node(x, E.bin("urem", E.pid(a), E.const(dims[a], 32)),
                                 E.const(xyz[a], 32))  # fmt: skip
                x = E.subst_node(x, E.bin("udiv", E.pid(a), E.const(dims[a], 32)),
                                 E.var(f"%cluster_index.{a}", 32))  # fmt: skip
            if _has_pid(x):
                return None
            per.append(x)
        if all(E.is_const(x) for x in per):
            ranks &= {r for r, x in enumerate(per) if x[2] != 0}
        elif all(x == per[0] for x in per):
            clusters.add(c)
        else:
            return None
    return frozenset(ranks), frozenset(clusters)


def _query(tr: Translator, i, reg: str, tok: ClcResponse) -> None:
    """is_canceled: the role's next entry of its CTA's schedule, read into a variable of
    its own before the counter advances (a later use must not see the new count). A
    response already queried (packed again from its halves) gives the same entry. A
    response that lands in the asking CTA only (no .multicast) is queried only there."""
    if not E.is_const(tr.mask, 1):
        tr.fail(i, "a CLC query under a condition (the role queries as a whole)")
    local = tr.k.clc_local.get(tok.read[0]) if tok.read else None
    if local is not None:
        # only in the asking CTA, and only in a cluster that asked (the query's cluster
        # conditions include every asking site's)
        got = _cta_ranks(tr)
        if got is None or not got[0] <= local[0] or not local[1] <= got[1]:
            tr.fail(i, "a CLC query in a CTA of the cluster that a try_cancel without "
                       ".multicast::cluster::all does not answer (only the asking CTA, "
                       f"rank {sorted(local[0])}, receives the response, in the clusters "
                       "that ask)")  # fmt: skip
    dst = i.operands[0]
    if tok.query is not None:
        if dst[0] == "reg":
            tr.write(dst[1], tok.pred)
        return
    _ring_site(tr, tok.read[2], "read", tok.read[0])
    name = tr.fresh("clc")
    k = _j("var", name=CLC_K)
    load = _j("load", tensor="__clc_schedule", index=[_j("pid", axis=0), k])
    tr.emit({"op": "let", "var": name, "expr": load})
    step = _j("bin", o="add", a=k, b=_j("const", v=1))
    tr.emit({"op": "let", "var": CLC_K, "expr": step})
    x = E.var(name, 32)
    pred = E.cmp("ne", x, E.const(-1, 32))
    if dst[0] == "reg":
        tr.write(dst[1], pred)
        pred = tr.env[dst[1]]
    tr.env[reg] = ClcResponse(tok.origin, x, pred, tok.read, tok.halves)
    for part, r in enumerate(tok.halves):  # a later packing of them is this response
        h = tr.env.get(r)
        if isinstance(h, ClcResponseHalf):
            tr.env[r] = ClcResponseHalf(h.origin, part, h.read, x, pred)
    tr.clc_reads.append(tok.read)
    tr.uses_clc = True


CLC_TC = "__clc_tc"  # ring mode: the role's try_cancel counter (_ring_site)
_RESP = 16  # bytes of a CLC response


@dataclass
class RingSite:
    """A CLC response ring site (_ring_site): a try_cancel or a queried read at the
    dynamic offset c + rest of shared symbol `sym`; `slots`, `stride` and `mstride` are the
    constant nodes of its assumes that finish() sets to the ring's slot count, the bytes
    between its response slots and those between its mbarriers; `scale` (and `mscale`, the
    try_cancel's mbarrier offset's) the stride its own offset shows (_scale; None if it does
    not); `bar` the try_cancel's mbarrier (symbol, offset)."""

    kind: str
    sym: str
    c: int
    slots: dict
    fault: str | None
    instr: object
    bar: tuple | None = None
    # the statements the site emitted (dropped without a ring)
    stmts: list = field(default_factory=list)
    stride: dict = field(default_factory=lambda: _j("const", v=_RESP))
    mstride: dict = field(default_factory=lambda: _j("const", v=8))
    # the same at 64 bits, for the pairing assume's products (which 32 bits may wrap)
    stride64: dict = field(default_factory=lambda: {"e": "const", "w": 64, "v": _RESP})
    mstride64: dict = field(default_factory=lambda: {"e": "const", "w": 64, "v": 8})
    scale: int | None = None
    mscale: int | None = None


def _scale(e) -> int | None:
    """c > 1 if the offset e is x * c, the product of the constants of nested muls by a
    constant and shls by one around x (address arithmetic scaling a stage index, in one step
    or several: CuTe's `s * 12144`, TLX's `(s * 2) << 3`), else None (e constant, or no such
    product: a bare index)."""
    if E.is_const(e):
        return None
    k = 1
    while e[0] == "bin":
        if e[2] == "mul" and E.is_const(e[4]) and e[4][2] > 0 and not E.is_const(e[3]):
            k, e = k * e[4][2], e[3]
        elif (
            e[2] == "mul" and E.is_const(e[3]) and e[3][2] > 0 and not E.is_const(e[4])
        ):
            k, e = k * e[3][2], e[4]
        elif e[2] == "shl" and E.is_const(e[4]) and 0 <= e[4][2] < E.width(e):
            k, e = k << e[4][2], e[3]
        else:
            break
    return k if k > 1 else None


def _ring_site(tr: Translator, i, kind: str, address, bar=None) -> None:
    """A try_cancel or a queried response read at a dynamic offset c + rest of its shared
    symbol: a response ring (TLX clc_create_context with several stages: the k-th claim
    uses slot k % S; or stages laid out apart, each with its response and mbarrier at a
    stride of its own). The role's k-th try_cancel (counter __clc_tc; one issuing thread,
    its response slot the one of its mbarrier: rest x M == the mbarrier's offset in its
    array x B, B the bytes between response slots, 16 in TLX's array, M those between the
    mbarriers, 8) and its k-th query (__clc_k, before it advances) must use slot k mod S
    (rest == (k mod S) x B), KIR assumes (false on an input: the role stops there,
    undecided), so that the k-th query of every role reads the response of the k-th
    try_cancel, as the schedule model hands it out. S, B and M are set by finish(), which
    also checks that the sites form one ring. A constant offset is the one-slot model
    (finish's address check), no site."""
    if address is None or address[1] is None:
        return
    sym, off = address
    c, rest = tr.k.mem.split_offset(off)
    if E.is_const(rest, 0) and kind != "try_cancel":
        return
    # A try_cancel at a constant offset is a site too, slot 0 of a ring at that constant,
    # e.g. TLX's first request `clc_producer(clc, 1, k=0)` before the loop that issues
    # request k + 1 at slot (k + 1) % 2. Without a ring (a one-slot context, several
    # constants) finish drops it as every site.
    slots = _j("const", v=1)
    site = RingSite(kind, sym, c, slots, None, i, bar, [], scale=_scale(rest))
    cnt = _j("var", name=CLC_TC if kind == "try_cancel" else CLC_K)
    want = _j("bin", o="mul", a=_j("bin", o="urem", a=cnt, b=slots), b=site.stride)
    cond = {"e": "cmp", "w": 1, "o": "eq", "a": tr.json(E.resize(rest, 32)), "b": want}
    what = "try_cancel" if kind == "try_cancel" else "query"
    msg = f"CLC response ring {sym}+{c}: the role's {what} number k uses slot k mod S"
    tr.clc_ring.append(site)
    assume = {"op": "assume", "cond": cond, "msg": msg, "loc": tr.loc(i)}
    if kind == "read":
        tr.flush()
        tr.stmts.append(assume)
        site.stmts.append(assume)
        return
    uni, var = tr.split_mask()
    act = tr.active(var)
    if act is None or len(act) != 1 or bar is None or bar[1] is None:
        site.fault = "a try_cancel not issued by one thread at a uniform mbarrier"
        return
    cb, brest = tr.k.mem.split_offset(bar[1])
    site.mscale = _scale(brest)

    # rest x M == brest x B: the response slot and the mbarrier of one stage (at 64 bits:
    # offsets below 2^32 times strides below 2^32 do not wrap there)
    def times(x, k):
        return {
            "e": "bin",
            "w": 64,
            "o": "mul",
            "a": tr.json(E.resize(x, 64, False)),
            "b": k,
        }

    pair = {"e": "cmp", "w": 1, "o": "eq",
            "a": times(E.resize(rest, 32, False), site.mstride64),
            "b": times(E.resize(brest, 32, False), site.stride64)}  # fmt: skip
    tr.flush()
    n0 = len(tr.stmts)
    tr._emit_under(uni, assume)
    tr._emit_under(uni, {"op": "assume", "cond": pair, "loc": tr.loc(i),
                         "msg": f"CLC response ring {sym}+{c}: a try_cancel's response "
                                "slot is its mbarrier's slot"})  # fmt: skip
    step = _j("bin", o="add", a=_j("var", name=CLC_TC), b=_j("const", v=1))
    tr._emit_under(uni, {"op": "let", "var": CLC_TC, "expr": step, "loc": tr.loc(i)})
    site.stmts.extend(tr.stmts[n0:])


def _ring(translators: list):
    """(fault, ring sites, the try_cancels' mbarrier (symbol, array constant), slot count):
    the sites must name one ring (symbol and constant), have one role issuing every
    try_cancel at a dynamic offset (none at a constant one), and complete on one mbarrier
    array whose slot count S is the run of bar_inits of one count from its constant on, at
    the stride M of the try_cancels' mbarrier offsets: 8 and of one source line (TLX
    alloc_barriers / clc_create_context), or the stride of stages laid out apart (any lines:
    such stages are set up apart). The stride B of the response slots is the one every site
    with a scaled offset shows (16 if none does), at least 16; finish sets B and M into the
    sites' assumes."""
    sites = [(tr, r) for tr in translators for r in tr.clc_ring]
    cancels = [(tr, r) for tr, r in sites if r.kind == "try_cancel"]
    bad = next((r for _tr, r in sites if r.fault), None)
    if bad is not None:
        return bad.fault, None, None, None
    if not cancels:
        return "no try_cancel at a dynamic offset", None, None, None
    if len({(r.sym, r.c) for _tr, r in sites}) != 1:
        return "the ring sites name several rings", None, None, None
    if len({id(tr) for tr, _r in cancels}) != 1:
        return "try_cancels in more than one role", None, None, None
    n_cancels = sum(len(tr.clc_cancels) for tr in translators)
    if n_cancels != len(cancels):
        return "a try_cancel at a constant offset beside the ring", None, None, None
    mbs = {(r.bar[0], top_const(r.bar[1])) for _tr, r in cancels}
    if len(mbs) != 1:
        return "the try_cancels complete on several mbarrier arrays", None, None, None
    ((msym, mc),) = mbs
    scales = {r.scale for _tr, r in sites if r.scale is not None}
    mscales = {r.mscale for _tr, r in cancels if r.mscale is not None}
    if len(scales) > 1 or len(mscales) > 1:
        return "the ring sites scale their offsets differently", None, None, None
    b = next(iter(scales), _RESP)
    m = next(iter(mscales), 8)
    if b < _RESP or m < 8:
        return "the ring's response slots or mbarriers overlap", None, None, None
    inits = {}
    for tr in translators:
        for u in tr.barriers:
            if u.init is not None and u.sym == msym:
                key = u.key if m == 8 else ()
                inits.setdefault(u.init, (key, json_dumps(u.event.get("count"))))
    if mc not in inits:
        return (
            "the ring's mbarrier array has no bar_init at its constant",
            None,
            None,
            None,
        )
    n = 1
    while inits.get(mc + m * n) == inits[mc]:
        n += 1
    if n < 2:
        return "the ring's mbarrier array has one slot", None, None, None
    # (one symbol) no stage's response slot meets a stage's mbarrier
    ((sym, c),) = {(r.sym, r.c) for _tr, r in sites}
    if sym == msym and any(c + s * b < mc + t * m + 8 and mc + t * m < c + s * b + _RESP
                           for s in range(n) for t in range(n)):  # fmt: skip
        return "the ring's response slots or mbarriers overlap", None, None, None
    for _tr, r in sites:
        r.stride["v"], r.stride64["v"] = b, b
        r.mstride["v"], r.mstride64["v"] = m, m
    return None, sites, (msym, mc), n


def _drop_stmts(stmts: list, ids: set) -> None:
    """Remove the statements whose id is in `ids` from `stmts` and the blocks nested in it."""
    if not ids:
        return
    stmts[:] = [s for s in stmts if id(s) not in ids]
    for s in stmts:
        for k in ("then", "else", "body"):
            if isinstance(s.get(k), list):
                _drop_stmts(s[k], ids)


def json_dumps(x) -> str:
    return json.dumps(x, sort_keys=True)


def _response(tr: Translator, i) -> None:
    """ld.shared: a b128 load is a CLC response token (where it was read from, after which
    waits: finish checks it if queried); a v2.b64 load gives its two halves, which a
    mov.b128 packs back into one (pack_response); any other is data."""
    dst = i.operands[0]
    origin = f"CLC response {i.opcode} at {tr.loc(i)}"
    if i.opcode.endswith(".v2.b64") and dst[0] == "vec" and len(dst[1]) == 2:
        read = (_address(tr, i), frozenset(tr.waited), i)
        for part, r in enumerate(dst[1]):
            if r[0] == "reg":
                tr.env[r[1]] = ClcResponseHalf(origin, part=part, read=read)
        return
    half = response_half(tr, i)
    if half is not None and dst[0] == "reg":
        read = (half[0], frozenset(tr.waited), i)
        tr.env[dst[1]] = ClcResponseHalf(origin, part=half[1], read=read)
        return
    if not i.opcode.endswith(".b128") or dst[0] != "reg":
        for r in R.dests(i):
            tr.env[r] = Data(f"{i.opcode} at {tr.loc(i)}")
        return
    read = (_address(tr, i), frozenset(tr.waited), i)
    tr.env[dst[1]] = ClcResponse(origin, read=read)


def response_half(tr: Translator, i):
    """(response address, half) of an ld.shared.v2.b64 (half 0) or a 64-bit
    ld.shared.{b,u,s}64 at the response address (half 0) or 8 bytes past it (half 1) of a
    try_cancel translated so far (Kernel.clc_responses), else None."""
    if not tr.k.clc_responses or not re.search(r"\.(v2\.b64|[bus]64)$", i.opcode):
        return None
    a = _address(tr, i)
    if a is None:
        return None

    def at(x, k: int):  # (offsets compare by value, whatever their widths)
        return E.resize(E.bin("add", x, E.const(k, E.width(x))), 64, False)

    for r in tr.k.clc_responses:
        if r[0] == a[0] and at(r[1], 0) == at(a[1], 0):
            return r, 0
        if ".v2." not in i.opcode and r[0] == a[0] and at(r[1], 8) == at(a[1], 0):
            return r, 1
    return None


def _address(tr: Translator, i):
    """(shared symbol, offset) of i's address operand [a] (try_cancel's response, an
    ld.shared's source) if the offset is the same in every thread of the role, else
    None."""
    op = next(x for x in i.operands if x[0] == "mem")
    try:
        sym, off = tr.k.mem._smem(tr, i, op)
    except Unsupported:
        return None
    u = tr.uniform(off)
    return None if u is None else (sym, u)


# -------------------------------------------------------------- invalidation

_ARRIVALS = ("arrive", "commit_arrive")


def _inval(tr: Translator, i) -> None:
    """mbarrier.inval [a]: an `inval` event (KIR changes 26 and 33; module doc), but in the
    P0 pass the end of a private synchronous cycle on a's slot, whose events are removed. The
    P1 pass keeps the cycle (its commit and wait order the role's tcgen05 ops before what
    follows, which P1-1 checks) and reports the object's bytes as written outside the events
    (P1-2, P1-3: bulk.fixed)."""
    sym, off = tr.k.mem._smem(tr, i, i.operands[0])
    c = tr.uniform(off)
    uni, var = tr.split_mask()
    if c is None or not E.is_const(c) or not E.is_const(uni, 1) or not tr.active(var):
        tr.fail(i, "mbarrier.inval of a slot that is not a constant offset, or under a "
                   "condition that depends on runtime values (or that no thread meets)")  # fmt: skip
    if tr.k.p1 is not None:
        if tr.k.p1.bulk is not None:
            bulk.fixed(tr.k.p1.bulk, tr, tr.k.mem.address(tr, i.operands[0]), 8,
                       "an mbarrier object (mbarrier.inval)")  # fmt: skip
        tr.barrier_event("inval", sym, off, "once")
        return
    mine = [u for u in tr.barriers if u.sym == sym and u.const == c[2]]
    start = max(
        (k for k, u in enumerate(mine) if u.event["ev"] == "bar_init"), default=None
    )
    cycle = mine[start:] if start is not None else []
    tops = [_top(tr.stmts, u.event) for u in cycle]
    if _cycle_fault(cycle, tops):
        tr.barrier_event("inval", sym, off, "once")
        return
    gone = {id(u) for u in cycle}
    tr.barriers[:] = [u for u in tr.barriers if id(u) not in gone]
    drop = {id(t[0]) for t in tops if t is not None}
    tr.stmts[:] = [s for s in tr.stmts if id(s) not in drop]
    tr.invals.append((sym, c[2], i))


def _top(stmts: list, ev: dict):
    """(the statement of `stmts` holding event ev, its issuing threads): ev itself (1),
    or a `for` over the issuing threads whose body is ev (thread mode, tr._issue: its
    variable `issuer<n>`, which no other loop is named); None if ev is not at the top of
    the list (inside an `if`, a program loop, a thread loop, another list)."""
    for s in stmts:
        if s is ev:
            return s, 1
        if (s["op"] == "for" and s["var"].startswith("issuer") and s["body"] == [ev]
                and s["body"][0] is ev and s["lb"] == {"e": "const", "w": 32, "v": 0}
                and s["step"] == {"e": "const", "w": 32, "v": 1}
                and s["ub"]["e"] == "const"):  # fmt: skip
            return s, s["ub"]["v"]
    return None


def _cycle_fault(cycle: list, tops: list) -> str | None:
    """Why the role's uses `cycle` of a slot (from its last bar_init on) with their
    statements `tops` are no private synchronous cycle, or None."""
    if not cycle:
        return "no bar_init of the slot before it"
    if None in tops:
        return "an event of the cycle in another branch, loop or thread loop"
    if any(u.rest is not None for u in cycle):
        return "a dynamic offset names the slot"
    init, wait, arrivals = cycle[0].event, cycle[-1].event, cycle[1:-1]
    count = init["count"]
    if wait["ev"] != "wait" or wait.get("parity") != {"e": "const", "w": 32, "v": 0}:
        return "it does not end in one wait of parity 0"
    if count["e"] != "const":
        return "the init count is not a constant"
    n = 0
    for u, (_s, k) in zip(arrivals, tops[1:-1]):
        ev = u.event
        if ev["ev"] not in _ARRIVALS or {"cta", "cta_mask", "leader"} & set(ev):
            return f"a {ev['ev']} event on the slot (only arrivals of the issuing CTA)"
        m = ev.get("n", {"e": "const", "v": 1})
        if m["e"] != "const":
            return "an arrive of a count that is not a constant"
        n += (u.issuers if ev["ev"] == "arrive" else k) * m["v"]
    if n != count["v"]:
        return f"{n} arrivals before the wait for a count of {count['v']}"
    return None


def _check_invals(translators: list) -> None:
    """Refuse a kernel in which an event outside an elided cycle names an invalidated
    slot (module doc)."""
    for tr in translators:
        for sym, c, i in tr.invals:
            if any(
                u.sym == sym and u.const == c for t in translators for u in t.barriers
            ):
                tr.fail(i, f"mbarrier.inval of {sym}+{c}, a slot that events outside a "
                           "private synchronous cycle use")  # fmt: skip


def _joined(translators: list) -> None:
    """KIR change 44 (module doc): mark `joined` each `inval` of the warp-specialize
    default at which its fork-barrier count is at least w + 1 for every other role, w the
    role's count at its last mbarrier event, where the role's final count reaches w + 1 too
    (a worker that ends at `ret` without a further fork barrier marks none)."""
    default = [tr for tr in translators if tr.name == "default"]
    if len(default) != 1:
        return
    need = 0  # the fork barriers every other role passed after its last mbarrier event
    for tr in translators:
        if tr is default[0] or not tr.barriers:
            continue
        w = max(u.forks for u in tr.barriers) + 1
        if tr.forks < w:
            return
        need = max(need, w)
    for u in default[0].barriers:
        if u.event["ev"] == "inval" and u.forks >= need:
            u.event["joined"] = True


def finish(translators: list, joins: bool = False) -> bool:
    """The CLC prologue of every role if some role uses CLC; whether one does. Refused:
    a queried response read from an address no try_cancel writes, or before its role
    waits on one of that address's try_cancel mbarriers; an invalidated slot used outside
    its elided cycles. A response ring (_ring_site, _ring) replaces the address check of
    its reads by the slot assumes of its sites and a wait on its mbarrier array. `joins`:
    the roles are a warp-specialize dispatch's, whose default's invals may be `joined`
    (_joined)."""
    _check_invals(translators)
    if joins:
        _joined(translators)
    if not any(tr.uses_clc for tr in translators):
        return False
    bars: dict = {}
    for tr in translators:
        for resp, bar in tr.clc_cancels:
            bars.setdefault(resp, set()).add(bar)
    ring_sites = any(tr.clc_ring for tr in translators)
    fault, ring, ring_bars, slots = (
        _ring(translators) if ring_sites else (None, None, None, None)
    )
    if ring is not None:
        for _tr, r in ring:
            r.slots["v"] = slots
    elif ring_sites:
        # no ring: the sites' assumes and counter steps are dropped, and their reads keep
        # the address check below (the one-slot model)
        for tr in translators:
            _drop_stmts(tr.stmts, {id(x) for r in tr.clc_ring for x in r.stmts or ()})
    for tr in translators:
        ringed = {id(r.instr) for r in tr.clc_ring if r.kind == "read"}
        for resp, waited, i in tr.clc_reads:
            if ring is not None and ring_bars is not None and id(i) in ringed:
                # a read of the ring (its slot assumed at the query): after a wait of its
                # role on the ring's mbarrier array (flow-insensitive, as below)
                if not any(
                    s == ring_bars[0] and o is not None and top_const(o) == ring_bars[1]
                    for s, o in waited
                ):
                    tr.fail(
                        i,
                        "CLC response read before a wait on its try_cancel's mbarrier",
                    )
                continue
            if resp is None or resp not in bars:
                why = f" (response ring: {fault})" if ring_sites and fault else ""
                tr.fail(
                    i, f"CLC response read from an address no try_cancel writes{why}"
                )
            if not bars[resp] & waited:
                tr.fail(
                    i, "CLC response read before a wait on its try_cancel's mbarrier"
                )
    load = _j("load", tensor="__clc_launched", index=[_j("pid", axis=0)])
    launched = {"e": "cmp", "w": 1, "o": "ne", "a": load, "b": _j("const", v=0)}
    for tr in translators:
        inits = [{"op": "let", "var": CLC_K, "expr": _j("const", v=0)}]
        if ring is not None:
            inits.append({"op": "let", "var": CLC_TC, "expr": _j("const", v=0)})
        tr.stmts = [
            *inits,
            {"op": "if", "cond": launched, "then": tr.stmts, "else": []},
        ]
    return True


def _j(e: str, **fields) -> dict:
    """A 32-bit KIR Expr node (the CLC tables are i32, frontend/ttgir/to_kir.py)."""
    return {"e": e, "w": 32, **fields}


# ------------------------------------------------------------ barrier arrays


def top_const(e) -> int:
    """The constant of e's top-level sum (adds and subtracts, not through a scale)."""
    if E.is_const(e):
        return e[2]
    if e[0] == "bin" and e[2] in ("add", "sub"):
        a, b = top_const(e[3]), top_const(e[4])
        return a + b if e[2] == "add" else a - b
    return 0


_BOTTOM = "bottom"  # a variable no let has given a range yet
_ROUNDS = 16  # fixed-point rounds before a growing range becomes unknown
_BOX = 4096  # most combinations of its variables' values an offset is evaluated at
_BOX_LET = 64  # the same for a let's expression in the fixed point (_var_ranges)
_LOW_BITS = (
    12  # widest low-bit mask an expression's variables are enumerated under (_low)
)
_INLINE = 4096  # most nodes a wait index grows to with its variables' lets inlined


def use_ranges(translators: list) -> None:
    """Set the byte range of each dynamic mbarrier offset the interval of its expression
    alone left unknown, from the ranges of the role's variables, where it spans several
    slots (module docstring); narrow every dynamic offset's range to the values of its
    expression over its variables' ranges (_boxed)."""
    for tr in translators:
        todo = [u for u in tr.barriers if u.rest is not None]
        if not todo:
            continue
        env, defs = _var_ranges(tr.stmts)
        for u in todo:
            box = _boxed(u.rest, env)
            if u.rng is not None:
                if box is not None:
                    lo, hi = u.const + 8 * box[0], u.const + 8 * box[1]
                    u.rng = (max(u.rng[0], lo), min(u.rng[1], hi))
                continue
            r = _meet(_range(u.rest, env, defs), box)
            if r not in (None, _BOTTOM) and r[0] < r[1]:
                u.rng = (u.const + 8 * r[0], u.const + 8 * r[1])


def _var_ranges(stmts: list) -> tuple:
    """({variable: (lo, hi) or None (unknown)} over every let of the statements and the
    constant-bound `for` variables, {variable: expr} of those assigned once)."""
    lets, env = [], {}

    def walk(ss):
        for s in ss:
            if s["op"] == "let":
                lets.append((s["var"], s["expr"]))
            if s["op"] == "for":
                lb, ub = s["lb"], s["ub"]
                const = lb["e"] == ub["e"] == "const" and lb["v"] < ub["v"]
                env[s["var"]] = (lb["v"], ub["v"] - 1) if const else None
            for k in ("then", "else", "body"):
                walk(s.get(k, []))

    walk(stmts)
    env.update((v, _BOTTOM) for v, _e in lets)
    once = collections.Counter(v for v, _e in lets)
    defs = {v: e for v, e in lets if once[v] == 1}
    # each let's expression with the lets it reads inlined, for _boxed (a value it reads
    # twice through two variables, `umin(c, c - 3)`, keeps its correlation)
    whole = [_inlined(e, defs, (), set(), [_INLINE - _BOX_LET]) or e for _v, e in lets]
    for k in range(_ROUNDS + len(lets)):
        changed = False
        for (v, e), x in zip(lets, whole):
            if env[v] is None:
                continue
            r = _hull(env[v], _meet(_range(e, env, defs), _boxed(x, env, _BOX_LET)))
            if k >= _ROUNDS and r != env[v]:
                # still growing: what holds whatever its operands are, else unknown (from
                # here on only these and None spread)
                r = _operand_free(e, {}, {}) if e.get("e") == "bin" else None
            if r != env[v]:
                env[v], changed = r, True
        if not changed:
            break
    return env, defs


def _counted_whiles(stmts: list) -> dict:
    """{id(event): {counter: (lo, hi)}}: for each event inside the body of a `while` that
    counts (_counter), the values each enclosing such loop's counter takes there."""
    out: dict = {}

    def walk(ss, inside):
        for k, s in enumerate(ss):
            if s.get("op") == "event" and inside:
                out[id(s)] = inside
            body = inside
            if s.get("op") == "while":
                got = _counter(s, ss[:k])
                if got is not None:
                    body = {**inside, got[0]: got[1]}
            for key in ("then", "else"):
                walk(s.get(key) or [], inside)
            walk(s.get("body") or [], body)

    walk(stmts, {})
    return out


def _counter(w: dict, before: list):
    """(c, (lo, hi)) if `while` w counts with variable c, as the PTX translation writes a
    loop whose latch test steps a counter (interp.run_loop's `while` on its exit flag): the
    body ends in an `if` whose condition, through the body's lets, compares c + s (s a
    constant > 0) with a constant N, one arm only `let c = <that sum>` (the loop goes on),
    the other that and `let go = 0` (go the flag w tests); the last `let c` before the loop
    in its statement list is a constant c0 and no other statement of the body, nor one after
    that let, binds c. The body then runs with c = c0, c0 + s, ...: in [c0, N - s] where it
    goes on while c + s != N (c0 < N, N - c0 a multiple of s: else the sum wraps past N), in
    [c0, max(c0, N - 1)] while c + s < N and [c0, max(c0, N)] while c + s <= N (signed or
    unsigned, where the sum does not wrap). Other exits only end the loop earlier."""
    cond, body = w.get("cond") or {}, w.get("body") or []
    go = cond.get("a", {}).get("name")
    if not (cond.get("e") == "cmp" and cond.get("o") == "ne" and go and
            cond["b"] == {**cond["b"], "e": "const", "v": 0} and body and body[-1]["op"] == "if"):  # fmt: skip
        return None
    latch = body[-1]
    lets = {s["var"]: s["expr"] for s in body[:-1] if s["op"] == "let"}
    test = _through(latch["cond"], lets)
    if test.get("e") != "cmp" or test["b"].get("e") != "const":
        return None
    total = _through(test["a"], lets)
    if not (total.get("e") == "bin" and total["o"] == "add" and total["a"].get("e") == "var"
            and total["b"].get("e") == "const"):  # fmt: skip
        return None
    c, s, n = total["a"]["name"], total["b"]["v"], test["b"]["v"]
    arms = {k: latch.get(k) or [] for k in ("then", "else")}
    stop = [k for k, ss in arms.items() if _sets(ss, go, {"e": "const", "v": 0})]
    if len(stop) != 1:
        return None
    on = "else" if stop[0] == "then" else "then"
    sums = {test["a"].get("name"), None} - {None}
    if not all(len(ss) == want and any(_sets(ss, c, {"e": "var", "name": v}) for v in sums)
               for ss, want in ((arms[on], 1), (arms[stop[0]], 2))):  # fmt: skip
        return None
    if _binds(body[:-1], c):
        return None
    entry = next(
        (x for x in reversed(before) if x.get("op") == "let" and x["var"] == c), None
    )
    if (
        entry is None
        or entry["expr"].get("e") != "const"
        or _binds_after(before, c, entry)
    ):
        return None
    op = test["o"] if on == "then" else _NEGATED.get(test["o"])
    return (c, r) if (r := _counter_range(op, entry["expr"]["v"], s, n)) else None


_NEGATED = {"eq": "ne", "ne": "eq", "sge": "slt", "slt": "sge", "sgt": "sle", "sle": "sgt",
            "uge": "ult", "ult": "uge", "ugt": "ule", "ule": "ugt"}  # fmt: skip


def _counter_range(op, c0: int, s: int, n: int) -> tuple | None:
    """_counter's [lo, hi] for a 32-bit counter from c0 stepped by s while `c + s op n`
    (the constants read as signed, unsigned for ult/ule, whichever way the KIR writes
    them): None where the sum may wrap."""
    u = (lambda v: v & 0xFFFFFFFF) if op in ("ult", "ule") else _s32
    c0, n = u(c0), u(n)
    if not 0 < _s32(s) <= 1 << 16:
        return None
    if op == "ne":
        ok = 0 <= c0 < n and (n - c0) % s == 0
        return (c0, n - s) if ok else None
    if op not in ("slt", "sle", "ult", "ule"):
        return None
    top = (1 << 32) - 1 if op[0] == "u" else (1 << 31) - 1
    hi = max(c0, n - 1 if op[1:] == "lt" else n)
    return (c0, hi) if hi + s <= top else None


def _s32(v: int) -> int:
    v &= 0xFFFFFFFF
    return v - (1 << 32) if v >> 31 else v


def _through(e: dict, lets: dict) -> dict:
    """e, a variable of `lets` replaced by its expression (one step: the latch's test and
    sum are lets of the body)."""
    return lets.get(e.get("name"), e) if e.get("e") == "var" else e


def _sets(ss: list, var: str, value: dict) -> bool:
    """One of the statements is `let var = value` (value's fields matched, widths aside)."""
    return any(s["op"] == "let" and s["var"] == var
               and all(s["expr"].get(k) == v for k, v in value.items()) for s in ss)  # fmt: skip


def _binds(ss: list, var: str) -> bool:
    """A statement of ss, at any depth, binds var (a let; a `for` variable)."""
    for s in ss:
        if (s["op"] == "let" and s["var"] == var) or (
            s["op"] == "for" and s["var"] == var
        ):
            return True
        if any(_binds(s.get(k) or [], var) for k in ("then", "else", "body")):
            return True
    return False


def _binds_after(ss: list, var: str, entry: dict) -> bool:
    """A statement of ss after `entry` binds var (in a nested block, or as a `for`
    variable: a value the loop's entry may see instead of entry's)."""
    return _binds(ss[next(k for k, s in enumerate(ss) if s is entry) + 1 :], var)


def _linked_whiles(stmts: list) -> dict:
    """{id(event): {a: Expr}}: for each event inside the body of a `while` with variables
    that step together (_links), each such variable a as the multiple of another the loop
    keeps it at there."""
    out: dict = {}

    def walk(ss, inside):
        for k, s in enumerate(ss):
            if s.get("op") == "event" and inside:
                out[id(s)] = inside
            body = inside
            if s.get("op") == "while":
                links = _links(s, ss[:k])
                if links:
                    body = {**inside, **links}
            for key in ("then", "else"):
                walk(s.get(key) or [], inside)
            walk(s.get("body") or [], body)

    walk(stmts, {})
    return out


def _links(w: dict, before: list) -> dict:
    """{a: b * k + c0} for variables a, b of `while` w that step together, as the PTX
    translation writes LLVM's strength-reduced pointer beside its loop's counter: the body
    binds them only in its last statement, an `if` of lets only (its arms: the latch), each
    arm steps a by k s and b by s (constants, s = 0 where the arm leaves both; _arm_steps),
    and the statements before w in its block leave a = k b + c0 on entry (_entry_values,
    _affine). Then a = k b + c0 (mod 2^32) whenever the body starts (induction over the
    trips), so every event of the body, none of which is in the latch, reads a as k b + c0."""
    body = w.get("body") or []
    if not body or body[-1].get("op") != "if":
        return {}
    arms = [body[-1].get(key) or [] for key in ("then", "else")]
    if not all(s["op"] == "let" for ss in arms for s in ss):
        return {}
    once = collections.Counter(s["var"] for s in body[:-1] if s["op"] == "let")
    pre = {s["var"]: s["expr"] for s in body[:-1] if s["op"] == "let" and once[s["var"]] == 1
           and not _binds([x for x in body[:-1] if x["op"] != "let"], s["var"])}  # fmt: skip
    steps = [_arm_steps(ss, pre) for ss in arms]
    entry = _entry_values(before)
    names = sorted(n for n in set(steps[0]) | set(steps[1])
                   if n in entry and not _binds(body[:-1], n))  # fmt: skip
    out = {}
    for a in names:
        for b in names:
            if a == b or b in out:
                continue
            got = _affine(
                entry[a], entry[b], [(st.get(a, 0), st.get(b, 0)) for st in steps]
            )
            if got is not None:
                k, c0 = got
                out[a] = _j("bin", o="mul", a=_j("var", name=b), b=_c(k))
                if c0:
                    out[a] = _j("bin", o="add", a=out[a], b=_c(c0))
                break
    return out


def _arm_steps(ss: list, pre: dict) -> dict:
    """{v: s} for each variable the lets ss (an arm of a latch) bind: s (a constant, as a
    signed 32-bit value) where the arm's one let of v gives it v + s, read through another
    let of the arm or one `pre` of the body before the latch (`let t = v + 1; ...; let v =
    t`), None where it binds v otherwise."""
    lets, count = {}, collections.Counter(s["var"] for s in ss)
    for s in ss:
        lets[s["var"]] = s["expr"]
    out: dict = {}
    for v, n in count.items():
        e = lets[v]
        if e.get("e") == "var" and e["name"] != v and count[e["name"]] <= 1:
            e = lets.get(e["name"]) or pre.get(e["name"], e)
        ok = (
            n == 1 and e.get("e") == "bin" and e["w"] == 32 and e["o"] in ("add", "sub")
        )
        if (
            ok
            and e["a"] == {**e["a"], "e": "var", "name": v}
            and e["b"].get("e") == "const"
        ):
            out[v] = _s32(e["b"]["v"] if e["o"] == "add" else -e["b"]["v"])
        elif (
            ok
            and e["o"] == "add"
            and e["b"] == {**e["b"], "e": "var", "name": v}
            and (e["a"].get("e") == "const")
        ):
            out[v] = _s32(e["a"]["v"])
        else:
            out[v] = None
    return out


def _entry_values(before: list) -> dict:
    """{v: Expr}: the value each variable a top-level let of `before` binds has at its end,
    over the values the block's other variables have where it starts (the lets' expressions
    with the earlier lets' values put in); none for a variable a nested statement binds, nor
    for one whose let reads a variable `before` binds elsewhere."""
    vals: dict = {}
    for s in before:
        if s.get("op") == "let":
            if any(n not in vals and _binds(before, n) for n in _var_names(s["expr"])):
                vals.pop(s["var"], None)
                continue
            vals[s["var"]] = _put(s["expr"], vals)
            continue
        for n in list(vals):
            if _binds([s], n):
                vals.pop(n)
    return vals


def _affine(ea: dict, eb: dict, steps: list) -> tuple | None:
    """(k, c0) with ea = k eb + c0 (mod 2^32) and every (step of a, step of b) of `steps`
    (None: a let that is no step) a = k b, or None: ea eb's shift or product by a constant,
    plus a constant or not, or both constants (k from the steps)."""
    if any(sa is None or sb is None for sa, sb in steps):
        return None
    got = None
    if ea.get("e") == eb.get("e") == "const":
        k = next((sa // sb for sa, sb in steps if sb and sa % sb == 0), None)
        got = None if k is None else (k, _s32(ea["v"] - k * eb["v"]))
    else:
        c0 = 0
        if ea.get("e") == "bin" and ea["o"] == "add" and ea != eb:
            for x, c in ((ea["a"], ea["b"]), (ea["b"], ea["a"])):
                if c.get("e") == "const":
                    ea, c0 = x, _s32(c["v"])
                    break
        k = _factor(ea, eb)
        got = None if k is None else (k, c0)
    if got is None or not all((sa - got[0] * sb) % (1 << 32) == 0 for sa, sb in steps):
        return None
    return got


def _factor(ea: dict, eb: dict) -> int | None:
    """k if ea is eb (k = 1), eb shifted left by a constant (2^c) or eb times a constant."""
    if ea == eb:
        return 1
    if ea.get("e") != "bin":
        return None
    if (
        ea["o"] == "shl"
        and ea["a"] == eb
        and ea["b"].get("e") == "const"
        and 0 <= ea["b"]["v"] < 32
    ):
        return 1 << ea["b"]["v"]
    if ea["o"] == "mul":
        for x, c in ((ea["a"], ea["b"]), (ea["b"], ea["a"])):
            if x == eb and c.get("e") == "const":
                return _s32(c["v"])
    return None


def _put(e: dict, vals: dict) -> dict:
    """e with each variable of `vals` replaced by its value there."""
    if e.get("e") == "var":
        return vals.get(e["name"], e)
    out = dict(e)
    for k in ("a", "b", "c"):
        if isinstance(e.get(k), dict):
            out[k] = _put(e[k], vals)
    if "index" in e:
        out["index"] = [_put(x, vals) for x in e["index"]]
    return out


def wait_reaches(translators: list, arrays: list, params) -> None:
    """KIR change 37: per role and barrier array its `wait` events name, `wait_reach`
    events that bound the indices those waits take in each CTA (_reach; in a counting loop
    with its counter's values there, _counted_whiles; in a loop whose variables step
    together, one read through the other, _linked_whiles), each before the outermost loop
    around its wait, in the block holding that loop, or before the wait outside loops
    (_anchors): one per distinct bound and place, for an array every such wait of the role
    has one for; none for the array otherwise (P0-2 then counts the role as a static waiter
    of every slot of it, as without them). A role that runs none of its bounds on an array in a CTA runs
    none of its waits on it there (one runs on every path to each), so P0-2 counts it as a
    waiter of no slot of it there (and is not decided on a data-ready slot there no role
    waits on)."""
    nums = {a["name"]: a["num"]["v"] for a in arrays if a["num"]["e"] == "const"}
    for tr in translators:
        waits = [x for x in _events(tr.stmts) if x["ev"] == "wait"]
        if not waits:
            continue
        env, defs = _var_ranges(tr.stmts)
        counted, linked = _counted_whiles(tr.stmts), _linked_whiles(tr.stmts)
        anchors, places = _anchors(tr.stmts), _places(tr.stmts)
        by: dict = {}
        for x in waits:
            by.setdefault(x["bar"], []).append(x)
        out, seen = [], set()
        for bar, evs in by.items():
            num = nums.get(bar)
            assumed = [[] for _x in evs]
            got = [None if num is None or x.get("cta") is not None
                   else _reach(x["idx"], {**env, **counted.get(id(x), {})}, defs, params, num,
                               a, linked.get(id(x)))
                   for x, a in zip(evs, assumed)]  # fmt: skip
            bounds = [g for g in got if g is not None]
            if len(bounds) < len(got):
                continue
            for (lo, hi), x, a in zip(bounds, evs, assumed):
                if a:  # (before the wait itself: the counters as its index reads them)
                    ss, k = places[id(x)]
                    out.append((ss, k, 0, _assume_counters(a, x["loc"])))
                ss, k = anchors[id(x)]
                key = (id(ss), k, json.dumps([bar, lo, hi], sort_keys=True))
                if key not in seen:
                    seen.add(key)
                    out.append((ss, k, 1, {"op": "event", "ev": "wait_reach", "bar": bar,
                                           "lo": lo, "hi": hi, "loc": x["loc"]}))  # fmt: skip
        # (from the last place in each list, so the earlier indices stay valid; at one
        # place the assume first, so that it stays right before its wait)
        for ss, k, _n, st in sorted(out, key=lambda t: (-t[1], t[2])):
            ss.insert(k, st)


def _assume_counters(names: list, loc: str) -> dict:
    """The KIR `assume` that each variable of `names` lies in [0, _counter_cap(n)] (n names),
    which a wait's bound took them in (_reach)."""
    cap = _counter_cap(len(names))
    cond = None
    for n in names:
        v = _j("var", name=n)
        c = _j("bin", w=1, o="and", a=_j("cmp", w=1, o="sge", a=v, b=_c(0)),
               b=_j("cmp", w=1, o="sle", a=v, b=_c(cap)))  # fmt: skip
        cond = c if cond is None else _j("bin", w=1, o="and", a=cond, b=c)
    msg = (f"a wait's slot bound (KIR change 37) takes {', '.join(names)} in "
           f"[0, {cap}]")  # fmt: skip
    return {"op": "assume", "cond": cond, "msg": msg, "loc": loc}


def _places(stmts: list) -> dict:
    """{id(event): (statement list, index)} of every event."""
    out: dict = {}

    def walk(ss):
        for k, s in enumerate(ss):
            if s.get("op") == "event":
                out[id(s)] = (ss, k)
            for key in ("then", "else", "body"):
                walk(s.get(key) or [])

    walk(stmts)
    return out


def _anchors(stmts: list) -> dict:
    """{id(event): (statement list, index)}: where a bound of the event goes (wait_reaches):
    before the outermost loop around it, in the block that holds that loop (an `if` arm or
    the role's body), else before the event itself. Control reaches that place on every
    path to the event, and only where it reaches the block."""
    out: dict = {}

    def walk(ss, at):
        for k, s in enumerate(ss):
            here = at if at is not None else (ss, k)
            if s.get("op") == "event":
                out[id(s)] = here
            for key in ("then", "else"):
                walk(s.get(key) or [], at)
            walk(s.get("body") or [], here if s.get("op") in ("for", "while") else at)

    walk(stmts, None)
    return out


def _events(stmts: list):
    for x in stmts:
        if x.get("op") == "event":
            yield x
        for k in ("then", "else", "body"):
            yield from _events(x.get(k) or [])


# A variable of a wait's index without a range (a counter of a loop whose trips the
# translation does not bound) is taken in [0, _COUNTER_CAP] where that bounds the index, and
# a KIR `assume` before the wait checks it (_reach, wait_reaches); n such variables of one
# index each in [0, _counter_cap(n)].
_COUNTER_CAP = 1 << 30


def _counter_cap(n: int) -> int:
    """The bound each of n variables without a range of one wait's index is taken up to:
    their sum stays at most _COUNTER_CAP, below 2^31 (two counters at _COUNTER_CAP each add
    up to 2^31, where a 32-bit sum wraps: LLVM's running count, a loop's counter plus the
    trips of the loops before it, whose signed remainder gives the slot)."""
    return _COUNTER_CAP // max(n, 1)


def _reach(idx: dict, env: dict, defs: dict, params, num: int,
           assumed: list | None = None, links: dict | None = None) -> tuple | None:  # fmt: skip
    """(lo, hi) KIR Exprs bounding a wait's index in each CTA, or None: its terms (the
    top-level sum, its variables' lets inlined) that read only the CTA's position, kernel
    parameters and constants, which a CTA evaluates, plus the sum of the bounds of its
    other terms over the role's variables' ranges (sync's, and the translation's,
    _e_bounds). None unless the index lies in its array in every CTA (its own bounds, the
    array's `num` slots). Where that leaves it unbounded or wider, a list `assumed` takes
    the index's variables without a range in [0, _counter_cap(n)] (n of them; LLVM's signed
    remainder of a counter: its sign) and gets their names when that bounds it narrower. `links`: the
    variables the index reads as multiples of others there (_linked_whiles), put in after
    the lets; the index is bounded with and without them and the narrowest bound kept, one
    without an assume on a tie (a link can also widen it: c = 2 c' + 1 with c' taken in
    [0, _COUNTER_CAP] may wrap where c taken so does not)."""
    e = _inlined(idx, defs, params, set(), [0])
    if e is None:
        return None
    forms = [(idx, e)]
    if links:
        put = _put(e, links)
        forms.append((put, put))
    plain = [(_reach_in(ix, ex, env, defs, params, num), []) for ix, ex in forms]
    taken = []
    if assumed is not None:
        for ix, ex in forms:
            free = sorted(n for n, w in _var_widths(ex).items()
                          if w == 32 and n not in params and env.get(n) is None)  # fmt: skip
            if free:
                cap = _counter_cap(len(free))
                nonneg = {**env, **{n: (0, cap) for n in free}}
                taken.append((_reach_in(ix, ex, nonneg, defs, params, num), free))
    best, names = None, []
    for got, free in plain + taken:
        if got is not None and (best is None or _span(got) < _span(best)):
            best, names = got, free
    if names and assumed is not None:
        assumed.extend(names)
    return best


def _span(bounds: tuple) -> int:
    """hi - lo of a _reach result (its bounds share their CTA-evaluated base, if any)."""
    lo, hi = bounds
    if lo.get("e") == "const":
        return hi["v"] - lo["v"]
    return hi["b"]["v"] - lo["b"]["v"]


def _reach_in(
    idx: dict, e: dict, env: dict, defs: dict, params, num: int
) -> tuple | None:
    """_reach for the inlined index e over the ranges env gives."""
    # (the inlined index's values: a counter's range inside its loop, _counted_whiles, holds
    # there only, so the lets reading it may have no range of their own)
    full = _meet(
        _meet(_range(idx, env, defs), _boxed(idx, env)), _bounds_of(e, env, defs)
    )
    if not isinstance(full, tuple) or full[0] < 0 or full[1] >= num:
        return None
    uni, rest, lo, hi = [], [], 0, 0
    for sign, t in _terms(e, 1):
        if t.get("e") == "const":
            lo, hi = lo + sign * t["v"], hi + sign * t["v"]
        else:
            (uni if _closed(t, params) else rest).append((sign, t))
    if rest:
        # (term by term, else the terms' sum whole: a remainder the sum splits)
        rs = [_bounds_of(t, env, defs) for _sign, t in rest]
        signs = [sign for sign, _t in rest]
        if not all(isinstance(r, tuple) for r in rs):
            rs, signs = [_bounds_of(_sum(rest), env, defs)], [1]
        known = [r for r in rs if isinstance(r, tuple)]
        if len(known) < len(rs):
            return None
        for sign, r in zip(signs, known):
            lo, hi = (lo + r[0], hi + r[1]) if sign > 0 else (lo - r[1], hi - r[0])
    if not uni:
        return _c(max(lo, full[0])), _c(min(hi, full[1]))
    base = _sum(uni)
    return (_j("bin", o="add", a=base, b=_c(lo)), _j("bin", o="add", a=base, b=_c(hi)))


def _sum(terms: list) -> dict:
    """The KIR Expr of a signed sum of terms (_terms), at least one."""
    sign, t = terms[0]
    base = t if sign > 0 else _j("bin", o="sub", a=_c(0), b=t)
    for sign, t in terms[1:]:
        base = _j("bin", o="add" if sign > 0 else "sub", a=base, b=t)
    return base


def _bounds_of(e: dict, env: dict, defs: dict):
    """Bounds of a term of an inlined index: sync's own (_range, _boxed), the
    translation's (_e_bounds), and for a node with a constant operand its other operand's
    bounds through it (add, sub, mul, shl, sdiv, ashr), so that either bounding a subterm
    bounds the term (a remainder shifted to a byte offset and back)."""
    r = _meet(_meet(_range(e, env, defs), _boxed(e, env)), _e_bounds(e, env))
    if e.get("e") == "bin" and e["w"] == 32 and e["b"].get("e") == "const":
        k = e["b"]["v"]
        if e["o"] == "sdiv" and k > 1 and k & (k - 1) == 0:
            r = _meet(r, _quotient(e["a"], k.bit_length() - 1, env, defs))
        elif e["o"] == "ashr" and 0 < k < 32:
            r = _meet(r, _quotient(e["a"], k, env, defs))
    if r not in (None, _BOTTOM) or e.get("e") != "bin" or e["w"] != 32:
        return r
    o, x, k = e["o"], e["a"], e["b"]
    if o in ("add", "mul") and x.get("e") == "const":
        x, k = k, x
    if k.get("e") != "const":
        return None
    a = _bounds_of(x, env, defs)
    if a in (None, _BOTTOM):
        return None
    c, w = k["v"], e["w"]
    if o == "add":
        r = a[0] + c, a[1] + c
    elif o == "sub":
        r = a[0] - c, a[1] - c
    elif o == "mul":
        r = min(a[0] * c, a[1] * c), max(a[0] * c, a[1] * c)
    elif o == "shl" and 0 <= c < w:
        r = a[0] << c, a[1] << c
    elif o == "sdiv" and c > 0:
        r = _tdiv(a[0], c), _tdiv(a[1], c)
    elif o == "ashr" and 0 <= c < w:
        r = a[0] >> c, a[1] >> c
    else:
        return None
    return _fit(r, w)


def _quotient(x: dict, k: int, env: dict, defs: dict):
    """Bounds of x / 2^k (`sdiv`, or `ashr` by k) where x, a 32-bit sum of terms with
    constant factors (_linear), is 2^k R for R a sum whose terms all have bounds (_parts):
    R's bounds where 2^k R fits in 32 bits (x's value is 2^k R then, which both divide
    exactly), else None. A strength-reduced pointer minus a scaled quotient,
    `(8 c - 16 trunc(c / 2)) / 8`, is c's remainder by 2."""
    terms: dict = {}
    c = _linear(x, 1, terms)
    if c is None:
        return None
    d = 1 << k
    coefs = [_s32(t[0]) for t in terms.values()]
    if _s32(c) % d or any(f % d for f in coefs):
        return None
    reduced = {key: [_s32(t[0]) // d, t[1]] for key, t in terms.items()}
    r = _parts(reduced, env, defs)
    if r is None:
        return None
    lo, hi = r[0] + _s32(c) // d, r[1] + _s32(c) // d
    if d * lo < -(1 << 31) or d * hi > (1 << 31) - 1:
        return None
    return lo, hi


def _linear(e: dict, f: int, terms: dict) -> int | None:
    """Add f e to `terms` ({key: [factor, term]}: e's terms through 32-bit adds, subtracts,
    and products and left shifts by constants; mod 2^32) and return its constant part, or
    None past _INLINE terms."""
    if e.get("e") == "const":
        return f * e["v"]
    if e.get("e") == "bin" and e["w"] == 32:
        o, a, b = e["o"], e["a"], e["b"]
        if o in ("add", "sub"):
            ca = _linear(a, f, terms)
            cb = _linear(b, f if o == "add" else -f, terms)
            return None if ca is None or cb is None else ca + cb
        if o == "mul" and (a.get("e") == "const" or b.get("e") == "const"):
            x, k = (b, a) if a.get("e") == "const" else (a, b)
            return _linear(x, f * k["v"], terms)
        if o == "shl" and b.get("e") == "const" and 0 <= b["v"] < 32:
            return _linear(a, f << b["v"], terms)
    if len(terms) > _INLINE:
        return None
    key = json.dumps(e, sort_keys=True)
    terms[key] = [(terms[key][0] if key in terms else 0) + f, e]
    return 0


def _parts(terms: dict, env: dict, defs: dict):
    """Bounds of the exact sum of factor x term over `terms` ({key: [factor, term]}), each
    term's value a signed 32-bit one: a term x with x's truncated quotient by 2^m (LLVM's
    `(x + (x >>> 31)) >> 1`, or `(x + ((x >> 31) >>> (32 - m))) >> m`) at -2^m times a
    factor t of x's is t times x's remainder by 2^m, in t [1 - 2^m, 2^m - 1] or, where x's
    bounds show it is not negative, t (x & (2^m - 1)), which then counts with the term of
    that mask; every other term by its bounds. None if one has none."""
    terms = {key: list(t) for key, t in terms.items()}
    lo = hi = 0
    for key in list(terms):
        if key not in terms:
            continue
        got = _trunc_quotient(terms[key][1])
        if got is None:
            continue
        x, m = got
        xk = json.dumps(x, sort_keys=True)
        fq, fx = terms[key][0], terms.get(xk, [0])[0]
        if fq % (1 << m) or fx == 0 or -fq >> m != fx:
            continue
        del terms[key], terms[xk]
        b = (x["v"], x["v"]) if x.get("e") == "const" else _bounds_of(x, env, defs)
        if b not in (None, _BOTTOM) and b[0] >= 0:
            mask = _j("bin", o="and", a=x, b=_c((1 << m) - 1))
            mk = json.dumps(mask, sort_keys=True)
            terms[mk] = [(terms[mk][0] if mk in terms else 0) + fx, mask]
            continue
        top = (1 << m) - 1
        lo, hi = lo + min(-fx * top, fx * top), hi + max(-fx * top, fx * top)
    for f, t in terms.values():
        if f == 0:
            continue
        b = (t["v"], t["v"]) if t.get("e") == "const" else _bounds_of(t, env, defs)
        if b in (None, _BOTTOM):
            return None
        lo, hi = lo + min(f * b[0], f * b[1]), hi + max(f * b[0], f * b[1])
    return lo, hi


def _trunc_quotient(e: dict) -> tuple | None:
    """(x, m) if e is LLVM's quotient of x by 2^m rounded toward zero: `(x + (x >>> 31))
    >> 1` for m = 1, `(x + ((x >> 31) >>> (32 - m))) >> m` (arithmetic >>), else None."""
    if not (e.get("e") == "bin" and e["o"] == "ashr" and e["w"] == 32
            and e["b"].get("e") == "const" and e["a"].get("e") == "bin"
            and e["a"]["o"] == "add"):  # fmt: skip
        return None
    m, (a, b) = e["b"]["v"], (e["a"]["a"], e["a"]["b"])
    if not 0 < m < 31:
        return None
    for x, t in ((a, b), (b, a)):
        if not (
            t.get("e") == "bin" and t["o"] == "lshr" and t["b"].get("e") == "const"
        ):
            continue
        y, sh = t["a"], t["b"]["v"]
        if m == 1 and y == x and sh == 31:
            return x, m
        sign = y.get("e") == "bin" and y["o"] == "ashr" and y["a"] == x
        if sign and sh == 32 - m and y["b"] == {**y["b"], "e": "const", "v": 31}:
            return x, m
    return None


def _tdiv(x: int, c: int) -> int:
    """x / c rounded toward zero (`sdiv`), c > 0."""
    return -(-x // c) if x < 0 else x // c


def _e_bounds(e: dict, env: dict):
    """The translation's bounds of a KIR Expr (interp.bounds_with on expr.from_json's
    expression, env's ranges of its variables known): LLVM's remainders by constants
    among them (interp._rem_pow2, interp._rem_magic, with the dividend's sign where its
    bounds show it). None if e has a node from_json does not read, or no bounds."""
    x = E.from_json(e)
    if x is None:
        return None
    known = {n: r for n in _var_names(e) if isinstance(r := env.get(n), tuple)}
    try:
        return bounds_with(x, known)
    except E.ExprError:
        return None


def _var_names(e: dict) -> set:
    """The names of the variables a KIR Expr reads."""
    return set(_var_widths(e))


def _var_widths(e: dict) -> dict:
    """{name: width} of the variables a KIR Expr reads."""
    if e.get("e") == "var":
        return {e["name"]: e["w"]}
    out: dict = {}
    for k in ("a", "b", "c"):
        if isinstance(e.get(k), dict):
            out.update(_var_widths(e[k]))
    for x in e.get("index") or ():
        out.update(_var_widths(x))
    return out


def _c(v: int) -> dict:
    return _j("const", v=v)


def _inlined(e: dict, defs: dict, params, open_: set, count: list):
    """e with each variable assigned by one let replaced by its expression (not a kernel
    parameter, nor a variable inside its own expression), no `addr`; None past _INLINE
    nodes."""
    count[0] += 1
    if count[0] > _INLINE:
        return None
    if e.get("e") == "var":
        n = e["name"]
        d = None if n in params or n in open_ else defs.get(n)
        if d is None:
            return e
        open_.add(n)
        try:
            return _inlined(d, defs, params, open_, count)
        finally:
            open_.discard(n)
    out = {k: v for k, v in e.items() if k != "addr"}
    for k in ("a", "b", "c"):
        if isinstance(e.get(k), dict):
            x = _inlined(e[k], defs, params, open_, count)
            if x is None:
                return None
            out[k] = x
    return out


def _terms(e: dict, sign: int) -> list:
    """[(sign, term)] of e's top-level sum of 32-bit adds and subtracts."""
    if e.get("e") == "bin" and e["o"] in ("add", "sub") and e["w"] == 32:
        return _terms(e["a"], sign) + _terms(e["b"], sign if e["o"] == "add" else -sign)
    return [(sign, e)]


def _closed(e: dict, params) -> bool:
    """e reads only constants, the CTA's position (pid, nprog) and kernel parameters, and
    divides only by nonzero constants: every CTA can evaluate it at the role's start."""
    k = e.get("e")
    if k in ("const", "pid", "nprog"):
        return True
    if k == "var":
        return e["name"] in params
    if k not in ("bin", "cmp", "select", "ext", "trunc"):
        return False
    if k == "bin" and e["o"] in ("udiv", "sdiv", "urem", "srem"):
        d = e["b"]
        if d.get("e") != "const" or d["v"] == 0 or (d["v"] == -1 and e["o"][0] == "s"):
            return False
    return all(
        _closed(e[x], params) for x in ("a", "b", "c") if isinstance(e.get(x), dict)
    )


def _meet(a, b):
    """The intersection of two bounds of one value (None: unknown)."""
    if a in (None, _BOTTOM):
        return b if b is not None else a
    if b is None:
        return a
    return max(a[0], b[0]), min(a[1], b[1])


def _boxed(e: dict, env: dict, limit: int = _BOX):
    """Exact bounds of e over every combination of the values in its variables' ranges
    (at most `limit` of them), or of their low bits where e only reads those (_low), or
    None: unlike _range, it keeps what the variables' reuses share (`x - (x * 171 >> 9) *
    3`, LLVM's x % 3, is in [0, 2] for x in [0, 5], where intervals give [-3, 5])."""
    names = sorted(_names(e))
    if not names:
        return None
    rs = [r for n in names if isinstance(r := env.get(n), tuple)]
    if len(rs) < len(names) or math.prod(r[1] - r[0] + 1 for r in rs) > limit:
        k = _low(e, limit, len(names))
        if k is None:
            return None
        rs = [(0, (1 << k) - 1)] * len(names)
    vs = []
    for vals in itertools.product(*(range(r[0], r[1] + 1) for r in rs)):
        v = _value(e, dict(zip(names, vals)))
        if v is None:
            return None
        vs.append(v)
    return (min(vs), max(vs)) if vs else None


def _low(e: dict, limit: int, n: int) -> int | None:
    """k if e's value is a function of the low k bits of its variables (each enumerated
    over [0, 2^k) then, at most `limit` combinations for its n variables), for the
    smallest such k of the masks `x & (2^k - 1)` in e, else None: TLX's stage index
    `(c & 255) % 3` of an 8-bit counter, LLVM's `c - ((c & 255) * 171 >> 9) * 3` masked
    by 255, reads only the low 8 bits of c."""
    masks = sorted({x["b"]["v"].bit_length() for x in _nodes(e)
                    if x.get("e") == "bin" and x["o"] == "and" and x["b"].get("e") == "const"
                    and x["b"]["v"] > 0 and x["b"]["v"] & (x["b"]["v"] + 1) == 0})  # fmt: skip
    for k in masks:
        if k > _LOW_BITS or (1 << k) ** n > limit:
            break
        if _bits(e, k)[0]:
            return k
    return None


def _nodes(e):
    if isinstance(e, dict):
        yield e
        for x in ("a", "b", "c"):
            yield from _nodes(e.get(x))


def _bits(e: dict, k: int) -> tuple:
    """(F, L): e's value (F), its low k bits (L), are functions of the low k bits of its
    variables (32-bit and wider nodes; any other width: neither)."""
    t, w = e.get("e"), e.get("w", 0)
    if t == "const":
        return True, True
    if t in ("cmp", "select", "ext"):
        f = all(
            _bits(e[x], k)[0] for x in ("a", "b", "c") if isinstance(e.get(x), dict)
        )
        return f, f
    if w < k or t not in ("var", "trunc", "bin"):
        return False, False
    if t == "var":
        return False, True
    if t == "trunc":
        return _bits(e["a"], k)
    (fa, la), (fb, lb), o = _bits(e["a"], k), _bits(e["b"], k), e["o"]
    if o == "and":
        small = [
            x
            for x in (e["a"], e["b"])
            if x.get("e") == "const" and 0 <= x["v"] < (1 << k)
        ]
        f = fa and fb or bool(small) and (la if e["b"] in small else lb)
        return f, f or (la and lb)
    if (
        o in ("add", "sub", "mul", "or", "xor")
        or o == "shl"
        and e["b"].get("e") == "const"
    ):
        return fa and fb, la and lb
    f = fa and fb
    return f, f


def _names(e) -> set:
    if not isinstance(e, dict):
        return set()
    if e.get("e") == "var":
        return {e["name"]}
    return set().union(*(_names(v) for k, v in e.items() if k in ("a", "b", "c")))


def _signed(v: int, w: int) -> int:
    if w == 1:
        return v & 1
    v &= (1 << w) - 1
    return v - (1 << w) if v >> (w - 1) else v


def _value(e: dict, vals: dict):  # noqa: C901 (one case per KIR node)
    """The value of a KIR Expr (signed, a 1-bit value 0 or 1) given its variables', with
    the KIR's wrapping semantics; None where it is not defined here (a division by zero,
    a shift by its width or more, a node other than arithmetic)."""
    k, w = e["e"], e["w"]
    if k == "const":
        return _signed(e["v"], w)
    if k == "var":
        return _signed(vals[e["name"]], w)
    if k == "select":
        c = _value(e["c"], vals)
        return None if c is None else _value(e["a"] if c else e["b"], vals)
    if k not in ("bin", "cmp", "ext", "trunc"):
        return None
    a = _value(e["a"], vals)
    if a is None:
        return None
    wa = e["a"]["w"]
    ua = a & ((1 << wa) - 1)
    if k == "ext":
        return _signed(-a if wa == 1 and e["signed"] else (a if e["signed"] else ua), w)
    if k == "trunc":
        return _signed(a, w)
    b = _value(e["b"], vals)
    if b is None:
        return None
    ub = b & ((1 << wa) - 1)
    o = e["o"]
    if k == "cmp":
        signed = {"slt": a < b, "sle": a <= b, "sgt": a > b, "sge": a >= b}
        unsigned = {"ult": ua < ub, "ule": ua <= ub, "ugt": ua > ub, "uge": ua >= ub}
        r = {"eq": a == b, "ne": a != b, **signed, **unsigned}.get(o)
        return None if r is None else int(r)
    if o in ("shl", "lshr", "ashr") and not 0 <= ub < w:
        return None
    if o in ("udiv", "urem", "sdiv", "srem") and b == 0:
        return None
    if o in ("sdiv", "srem") and w > 1 and a == -(1 << (w - 1)) and b == -1:
        return None
    q = (
        abs(a) // abs(b) * (1 if (a < 0) == (b < 0) else -1)
        if o in ("sdiv", "srem")
        else 0
    )
    r = {
        "add": lambda: a + b, "sub": lambda: a - b, "mul": lambda: a * b,
        "and": lambda: a & b, "or": lambda: a | b, "xor": lambda: a ^ b,
        "shl": lambda: ua << ub, "lshr": lambda: ua >> ub, "ashr": lambda: a >> ub,
        "udiv": lambda: ua // ub, "urem": lambda: ua % ub,
        "sdiv": lambda: q, "srem": lambda: a - q * b,
        "smin": lambda: min(a, b), "smax": lambda: max(a, b),
        "umin": lambda: min(ua, ub), "umax": lambda: max(ua, ub),
    }.get(o)  # fmt: skip
    return None if r is None else _signed(r(), w)


def _hull(a, b):
    if a == _BOTTOM:
        return b
    if b == _BOTTOM:
        return a
    if a is None or b is None:
        return None
    return min(a[0], b[0]), max(a[1], b[1])


def _range(e: dict, env: dict, defs: dict):  # noqa: C901 (one case per KIR node)
    """Signed bounds of a KIR Expr given the variables' ranges, None if unknown, _BOTTOM
    if it reads a variable without one yet; `defs` holds the expressions of variables
    assigned once (a select's condition is often one)."""
    k, w = e["e"], e["w"]
    if k == "const":
        return e["v"], e["v"]
    if k == "var":
        return env.get(e["name"])
    if k == "cmp":
        return 0, 1
    if k == "select":
        return _hull(*_arms(e, env, defs))
    if k in ("load", "pid", "nprog"):
        return None
    if k == "bin":
        r = _operand_free(e, env, defs)
        if r is not None:
            return r
    a = _range(e["a"], env, defs)
    if a in (None, _BOTTOM):
        return a
    if k == "ext" and e["a"]["w"] == 1:
        return (-1, 0) if e["signed"] else (0, 1)
    if k == "ext" and not e["signed"] and a[0] < 0:
        return None
    if k in ("ext", "trunc"):
        return _fit(a, w)
    if k != "bin":
        return None
    b = _range(e["b"], env, defs)
    if b in (None, _BOTTOM):
        return b
    o, c = e["o"], (b[0] if b[0] == b[1] else None)
    if o == "shl" and c is not None and 0 <= c < w:
        o, b = "mul", (1 << c, 1 << c)
    if o in ("smin", "smax"):
        f = min if o == "smin" else max
        return _fit((f(a[0], b[0]), f(a[1], b[1])), w)
    if o == "add":
        r = a[0] + b[0], a[1] + b[1]
    elif o == "sub":
        r = a[0] - b[1], a[1] - b[0]
    elif o == "mul":
        ps = [x * y for x in a for y in b]
        r = min(ps), max(ps)
    elif a[0] < 0 or b[0] < 0:
        return None
    elif o == "and":
        r = 0, min(a[1], b[1])
    elif o in ("or", "xor"):
        r = 0, (1 << max(a[1], b[1]).bit_length()) - 1
    elif o in ("urem", "srem") and b[0] > 0:
        r = 0, min(a[1], b[1] - 1)
    elif o in ("udiv", "sdiv") and b[0] > 0:
        r = a[0] // b[1], a[1] // b[0]
    elif o in ("lshr", "ashr") and c is not None:
        r = a[0] >> c, a[1] >> c
    elif o in ("umin", "umax"):
        f = min if o == "umin" else max
        r = f(a[0], b[0]), f(a[1], b[1])
    else:
        return None
    return _fit(r, w)


def _operand_free(e: dict, env: dict, defs: dict):
    """Bounds of a `bin` node that hold whatever one operand is, or None: `urem` by a
    positive constant c is in [0, c - 1] (an unsigned remainder), `and` with an operand
    in [0, h] is in [0, h] (its sign bit clear, no bit outside it)."""
    o, w = e["o"], e["w"]
    if w == 1:
        return None
    if o == "urem" and e["b"]["e"] == "const" and 0 < e["b"]["v"] < (1 << (w - 1)):
        return 0, e["b"]["v"] - 1
    if o not in ("and", "umin"):
        return None
    rs = (_range(e["a"], env, defs), _range(e["b"], env, defs))
    nonneg = [r for r in rs if isinstance(r, tuple) and r[0] >= 0]
    if o == "umin" and len(nonneg) == 2:
        return None  # both in [0, 2^(w-1)): the interval rule's tighter bounds
    return (0, min(r[1] for r in nonneg)) if nonneg else None


def _arms(e: dict, env: dict, defs: dict) -> tuple:
    """The ranges of a select's arms, each where the condition chooses it: under
    `x == k` (x != k) the other arm sees x without k, as the stage wraps
    `i == S - 1 ? 0 : i + 1` and `i == S - 2 ? 0 : i + 2` need. Each arm is evaluated
    once (a lane table is a deep select chain)."""
    c = defs.get(e["c"].get("name"), e["c"])
    arms = [e["a"], e["b"]]
    if c["e"] != "cmp" or c["o"] not in ("eq", "ne") or c["b"]["e"] != "const":
        return _range(arms[0], env, defs), _range(arms[1], env, defs)
    x, kv = c["a"], c["b"]["v"]
    other = 1 if c["o"] == "eq" else 0  # the arm taken when x != k
    out = [None, None]
    out[1 - other] = _range(arms[1 - other], env, defs)
    old = env.get(x.get("name")) if x["e"] == "var" else None
    if arms[other] == x and x["e"] != "var":  # x == k ? a : x, x an expression
        r = _range(x, env, defs)
        out[other] = _without(r, kv) if isinstance(r, tuple) else r
    elif isinstance(old, tuple):  # evaluate the arm with x != k
        env[x["name"]] = _without(old, kv)
        try:
            out[other] = _range(arms[other], env, defs)
        finally:
            env[x["name"]] = old
    else:
        out[other] = _range(arms[other], env, defs)
    return out[0], out[1]


def _fit(r, w: int):
    """r if no value in it wraps at width w, else None."""
    if w == 1:
        return r if 0 <= r[0] <= r[1] <= 1 else None
    return r if -(1 << (w - 1)) <= r[0] <= r[1] < (1 << (w - 1)) else None


def _without(r, k: int):
    """The range r without the value k where k is an end of it (_BOTTOM if r is k)."""
    if r == (k, k):
        return _BOTTOM
    if r[0] == k:
        return k + 1, r[1]
    return (r[0], k - 1) if r[1] == k else r
