# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""P1-3 rules of the PTX frontend's P1 pass ("async-proxy shared-memory accesses ordered",
references/specs.md "P1-3", references/kir.md change 24): the generic-proxy reads of shared
memory and the proxy fences, read off the PTX instructions. P1-3 also reads bulk.py's events:
its writes of shared memory (generic, or with `proxy` "async" the landings of the async proxy:
TMA and bulk loads, shared::cluster bulk copies, CLC responses), its bulk stores (whose source
reads are async-proxy accesses) and its warp syncs, which bulk.py adds in a P1 pass of P1-2 or
P1-3 (tmem.P1).

    execute(tr, i, mn, maybe)        before the P0 rule of every instruction (tmem.P1.execute):
                                     ld.shared, a generic ld of a shared address and
                                     ldmatrix: an smem_read; fence.proxy.async (and membar.proxy.async)
                                     with no state space, .shared::cta or .shared::cluster: a
                                     proxy_fence; `maybe`: under a predicate that depends on
                                     data

Events (kir.md change 24). A read of shared memory is an `smem_read` of `bytes` (the vector
width times the element size; ldmatrix: a 16-byte row per address-providing lane, ISA
ldmatrix) at `sym` + its offsets, in the issuing CTA or, at a mapa address, the CTA of rank
`cta` (ld.shared::cluster has no op-table row: every pass refuses it): one event of the role's
threads that execute it, its offsets over the role's
threads (the `%t` axis of interp.mem_event) with a `mask` of those that execute it (absent:
every thread), or with `warp` and `lane` (absent: the elected lane) when one thread executes
it; per executing thread where no tensor expression carries its offset (interp._tensor_safe).
An smem_read without `warp` is "some threads of the role": P1-3 orders it only through an
order of every thread of the role, so which threads the mask names never matters to a PASS.

A proxy fence is a `proxy_fence`: of the whole role when every thread of the role executes it
(no `warp`), else per executing thread (`warp`, `lane`; absent: the elected lane); `cluster`
when it orders the cluster's shared memory too (`.shared::cluster`, or no state space: every
state space; PTX ISA fence: `.global` orders only global memory, so it is no event). The
uni-directional `fence.proxy.async::generic.{release,acquire}.sync_restrict::...` forms (a
release paired with an acquire across threads) are not modeled: refused. `fence.proxy.alias`,
`fence.proxy.tensormap`, `fence.{sc,acq_rel}` and `fence.mbarrier_init` order no async-proxy
shared-memory access: no event.

Refusals (the P1-3 pass refuses; P0 and the other P1 specs are unaffected, translate.
translate_p1), tagged "P1-3:": a read at an address that is no shared symbol plus an offset,
through a pair's peer address, or of an ldmatrix shape other than m8n8 (.x1/.x2/.x4) and
m16n16 (.x1/.x2); a read under a data predicate that may meet an async-proxy landing; a proxy
fence under a data predicate or a lane condition that depends on runtime values, or a
uni-directional one. A read whose bytes are statically disjoint from every async-proxy
landing of its symbol is dropped (bulk.finish): a read conflicts only with a write, and a
bulk store's source read is a read.
"""

from . import bulk, cluster, expr as E, interp

# The bi-directional async proxy fences (ops.mnemonic: `.shared::cta` is `.shared`):
# mnemonic -> whether it orders the cluster's shared memory too
FENCES = {
    "fence.proxy.async": True,
    "fence.proxy.async.shared": False,
    "fence.proxy.async.shared::cluster": True,
    "membar.proxy.async": True,
    "membar.proxy.async.shared": False,
    "membar.proxy.async.shared::cluster": True,
}
_LDMATRIX = {"m8n8": ("x1", "x2", "x4"), "m16n16": ("x1", "x2")}
_TAG = "P1-3: "


def execute(tr, i, mn: str, maybe: bool = False) -> None:
    if mn in FENCES:
        return _fence(tr, i, mn, maybe)
    if mn.startswith(("fence.proxy.async::", "membar.proxy.async::")):
        tr.fail(i, f"{_TAG}{mn}, a uni-directional proxy fence (not modeled)")
    if mn == "ld.shared":
        return _read(tr, i, i.operands[1], interp.access_bytes(i.opcode), mn, maybe)
    if mn == "ld":  # generic: at a shared address only
        p = bulk._peel(cluster._address(tr, i.operands[1]))
        if p is not None and p[0][2][:3] in ("%s:", "%S:"):
            _read(
                tr, i, i.operands[1], interp.access_bytes(i.opcode), "generic ld", maybe
            )
        return None
    if mn.startswith("ldmatrix."):
        return _ldmatrix(tr, i, maybe)
    return None


def _ldmatrix(tr: interp.Translator, i, maybe: bool) -> None:
    """ldmatrix.sync.aligned.<shape>.<num>{.trans}.shared.<type> d, [p]: lanes 0 .. rows-1
    each give the address of one 16-byte row (ISA ldmatrix: m8n8 .b16 has 8 rows per matrix,
    m16n16 .b8 16; .x1/.x2/.x4 matrices)."""
    parts = i.opcode.split(".")
    shape = next((p for p in parts if p in _LDMATRIX), None)
    num = next((p for p in parts if p in ("x1", "x2", "x4")), None)
    if shape is None or num is None or num not in _LDMATRIX[shape]:
        tr.fail(i, f"{_TAG}{i.opcode} (only the m8n8 .x1/.x2/.x4 and m16n16 .x1/.x2 shapes "
                   "are modeled)")  # fmt: skip
    rows = (8 if shape == "m8n8" else 16) * int(num[1])
    saved = tr.mask
    tr.mask = E.and1(saved, E.cmp("ult", E.LANE, E.const(min(rows, 32), 32)))
    try:
        _read(tr, i, i.operands[1], 16, "ldmatrix", maybe)
    finally:
        tr.mask = saved


def _read(tr, i, op, nbytes, what: str, maybe: bool) -> None:
    """An smem_read of `nbytes` per executing thread at the address operand `op` (module
    doc)."""
    if nbytes is None:
        tr.fail(i, f"{_TAG}{i.opcode}: a read of no known size")
    a = cluster._address(tr, op)
    if isinstance(a, cluster.Peer):
        tr.fail(i, f"{_TAG}{what} through a pair's peer address (not modeled)")
    cta = None
    if isinstance(a, cluster.Remote):
        a, cta = a.addr, (None if tr.k.ncta <= 1 else a.cta)
    sym, off = bulk._shared_offset(tr, i, a, what, _TAG)
    info = (sym, bulk._range(tr, a, nbytes), maybe, what)
    if maybe:  # bulk.finish drops it or refuses (keep)
        tr.flush()
        tr.emit({"op": "event", "ev": "smem_read", "sym": sym, "offsets": bulk._splat(tr.json(E.const(0, 32))),
                 "bytes": nbytes, "loc": tr.loc(), "_p1_3": info})  # fmt: skip
        return
    uni, var = tr.split_mask()
    extra = [cta] if cta is not None else []
    tr._check_elected(var, [off] + extra)
    act = tr.active(var)
    if act == []:
        return
    if (
        act is not None
        and len(act) == 1
        or not _multi(tr, uni, var, act, off, cta, sym, nbytes, info)
    ):
        _per_thread(tr, sym, off, cta, nbytes, info)


def _multi(tr, uni, var, act, off, cta, sym: str, nbytes: int, info) -> bool:
    """One smem_read of the executing threads, its offsets and mask tensor expressions over
    the role's threads (interp.mem_event's `%t` axis; the elected lane of an elect symbol is
    lane 0, which its offsets cannot see: interp._check_elected); False if no tensor
    expression carries them or the CTA varies across the threads."""
    if cta is not None and tr.uniform(cta) is None:
        return False
    tv = E.var("%t", 32)
    lane = E.bin("urem", tv, E.const(32, 32))
    m = {"%lane": lane, "%warp": E.bin("udiv", tv, E.const(32, 32))}
    m.update({v: E.cmp("eq", lane, E.const(0, 32))
              for v in E.free_vars(off) | E.free_vars(var) if v.startswith("%elect")})  # fmt: skip
    full = act is not None and len(act) == 32 * tr.nw
    toff = interp._lowered(E.subst(off, m))
    tvar = E.TRUE if full else interp._lowered(E.subst(var, m))
    if not (interp._tensor_safe(toff) and interp._tensor_safe(tvar)):
        return False
    tr._bind_deps([toff, tvar])  # in program order, as in thread_event
    tr.flush()
    sizes = {"k": 1, "t": 32 * tr.nw, "j": 1}
    stmt = {"op": "event", "ev": "smem_read", "sym": sym,
            "offsets": interp._vectorize(tr, interp._antiunify([toff]), sizes, ("t",)),
            "bytes": nbytes, "loc": tr.loc(), "_p1_3": info}  # fmt: skip
    if not full:
        stmt["mask"] = interp._vectorize(tr, interp._antiunify([tvar]), sizes, ("t",))
    if cta is not None:
        stmt["cta"] = tr.json(tr.uniform(cta))
    tr._emit_under(uni, stmt)
    return True


def _per_thread(tr, sym: str, off, cta, nbytes: int, info) -> None:
    """An smem_read per executing thread (`warp`, `lane`; the elected lane: no `lane`)."""
    _uni, var = tr.split_mask()
    elect = any(map(E.is_elect, interp._conjuncts(var)))
    ops = (
        [E.WARP]
        + ([] if elect else [E.LANE])
        + [off]
        + ([cta] if cta is not None else [])
    )
    k = 1 if elect else 2
    loc = tr.loc()

    def build(v, j):
        e = {"op": "event", "ev": "smem_read", "sym": sym, "offsets": bulk._splat(j(v[k])),
             "bytes": nbytes, "warp": j(v[0]), "loc": loc, "_p1_3": info}  # fmt: skip
        if not elect:
            e["lane"] = j(v[1])
        if cta is not None:
            e["cta"] = j(v[k + 1])
        return e

    tr.thread_event(ops, build, tag="p1_3")


def _fence(tr, i, mn: str, maybe: bool) -> None:
    """A proxy_fence of the role, or per executing thread (module doc)."""
    if maybe:
        tr.fail(i, f"{_TAG}{mn} under a predicate that depends on data")
    uni, var = tr.split_mask()
    act = tr.active(var)
    if act is None:
        tr.fail(i, f"{_TAG}{mn} under a lane condition that depends on runtime values")
    if act == []:
        return
    cluster_ = FENCES[mn]
    if len(act) == 32 * tr.nw:
        stmt = {"op": "event", "ev": "proxy_fence", "loc": tr.loc()}
        if cluster_:
            stmt["cluster"] = True
        tr.flush()
        tr._emit_under(uni, stmt)
        return
    tr._check_elected(var, [])
    elect = any(map(E.is_elect, interp._conjuncts(var)))
    ops = [E.WARP] + ([] if elect else [E.LANE])
    loc = tr.loc()

    def build(v, j):
        e = {"op": "event", "ev": "proxy_fence", "warp": j(v[0]), "loc": loc}
        if not elect:
            e["lane"] = j(v[1])
        if cluster_:
            e["cluster"] = True
        return e

    tr.thread_event(ops, build, tag="p1_3")
