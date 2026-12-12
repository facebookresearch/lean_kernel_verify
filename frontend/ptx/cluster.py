# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Thread-block clusters in the PTX frontend: the cluster semantics of the CuTe family
as the legacy CuTe frontend models them (references/frontend_cute.md "Clusters",
references/kir.md change 11).

    mapa(tr, i)                       mem.py: mapa.shared::cluster d, a, rank
    offset(base, args, w) -> Remote | None
                                      interp.py: add/sub of a byte offset to a mapa result
    peer(tr, v) -> Peer | None        interp.py: a shared address with the peer bit cleared
    per_rank(tr, e) -> [int] | None   the value of a rank expression in each CTA of the
                                      cluster (a TMA load's mapa'd mbarrier)
    execute(tr, i, mnemonic)          sync.py: barrier.cluster.*, mbarrier.arrive(.expect_tx)
                                      on shared::cluster, mbarrier.complete_tx
    pair(tr, i, mnemonic)             sync.py, here: a cta_group::2 instruction needs a
                                      cluster of CTA pairs
    commit_fields(tr, i, mnemonic)    sync.py: {cta_mask} of a multicast tcgen05.commit
    load_slot(tr, i) -> (symbol, offset, fields)
                                      tma.py: a TMA load's mbarrier slot and its fields
                                      cta_mask (multicast) and leader (cta_group::2)
    own_cta(tr, i, k, what)           tma.py: memory operand k is the issuing CTA's
    bulk_s2cluster(tr, i)             tma.py: the shared::cluster bulk copy and reduce
    async_store(tr, i, mnemonic)      mem.py: st.async / red.async into another CTA
    pair_mask(tr) -> expression       the CTAs 3 << (rank & ~1) of the issuing CTA's pair
                                      (a cta_group::2 tmem access in P1)
    barriers(translators) -> [barrier]
                                      mem.py: the cluster barrier array, if a role uses it
    prologue(tr) -> [statement]       translate.py: a role's cluster barrier parity

The cluster special registers (%cluster_ctarank, %cluster_nctarank, %clusterid,
%nclusterid, %cluster_ctaid, %cluster_nctaid, %is_explicit_cluster) are folded from the
LaunchRecords' cluster dims by interp.Translator.sreg.

Addresses. `mapa.shared::cluster d, a, r` makes a Remote: the shared address `a` (a
shared symbol plus an offset, or another Remote's) in the CTA of rank r. A byte offset
added to a Remote moves its address within that CTA (`offset`: `add` of an integer
operand, either order, or `sub` of one from it, 32-bit), as a memory operand's immediate
offset does (`_address`): a CTA's shared memory is one contiguous range of its
shared::cluster window, so mapa(a) + k = mapa(a + k) while a + k stays in the symbol (the
slot rules below accept only a known mbarrier slot of it). E.g. the CuTe DSL maps an
mbarrier array's base to the leader CTA once and indexes the result. A Remote is Data to
every other rule but the operands below, so any other arithmetic on it is refused where it
reaches a root, as a mapa result was before. An mbarrier arrive or arrive.expect_tx through a
Remote gets the event's `cta` (uniform over the role, a role whose warps differ in it is
split), as the legacy frontend's interp.Remote; through a shared::cta address it is the
issuing CTA's slot (no `cta`). In a cluster of one CTA a Remote must name rank 0, and no
`cta` is written (KIR: the field needs a cluster of several CTAs).

The peer bit (a trust item, references/ir_ops_ptx.md "Thread barriers and clusters").
`a & 0xFEFFFFF8` of a shared address `a` clears bit 24 of its shared::cluster window
address, which names the even CTA of the issuing CTA's pair (CUTLASS's
Sm100MmaPeerBitMask; the PTX ISA does not document the bit): a Peer, the slot at offset
`a` in the CTA of rank `rank & ~1`. LLVM shrinks the mask by the bits it knows are zero
(a 1024-aligned barrier: 0xFEFFFC00), so a mask is accepted when it keeps every bit at or
above the symbol's .align but bit 24, clears bit 24, and every lower bit it clears is
provably zero in the offset (known trailing zeros, the bits its bit operations and
disjoint adds may set, or an interval below that bit); else the value is Data, as before.
A Peer is a TMA load's mbarrier only, and only with .cta_group::2: KIR `leader` (each
destination's bytes complete on the slot of the even CTA of its pair). A cta_group::2
load whose mbarrier is a shared::cta address completes on the issuing CTA's own slot (no
leader: the ISA lets the mbarrier be in either CTA of the pair, the address says which);
a Peer without .cta_group::2 is refused (the mbarrier must be in the destination CTA).
TLX names the pair leader's mbarrier by mapa instead (`mapa d, a, rank & ~1`): a TMA
load's mbarrier that is a Remote is decided per CTA rank (per_rank: the rank expression
evaluated in each CTA of the cluster, refused unless it depends on the CTA only through
its cluster rank, as the special registers fold): the issuing CTA's own rank in every CTA
is its own slot (no leader), the even CTA of its pair in every CTA with .cta_group::2 is
`leader`, anything else is refused.

Events (the legacy frontend's, references/frontend_cute.md "Clusters"):
  * barrier.cluster.arrive{.release,.relaxed}{.aligned}: an `arrive` of every thread of the role
    (counted: n = threads / threads_per_issue) on `cluster_barrier`, a frontend-made
    barrier of one slot in the cluster's CTA of rank 0 (`cta` 0) whose count is one
    arrival per thread of the cluster; barrier.cluster.wait{.acquire}{.aligned}: a `wait` on it for
    the role's next phase, its parity the role variable `cluster_barrier_parity` (0 at
    the role's start, prologue; flipped after each wait). Reached by part of a role, or
    under a lane condition that depends on runtime values: refused (threads that exit
    early are not modeled; in PTX they count as arrived).
  * tcgen05.commit...multicast::cluster [a], m: the commit_arrive per issuing thread
    (sync.py) with `cta_mask` m (zero-extended, uniform over the role).
  * TMA load .multicast::cluster [dst], [tmap, {...}], [mbar], m: `cta_mask` m; with
    .cta_group::2 and a Peer mbarrier also `leader`. The box is the descriptor's (the
    hardware box: the legacy frontend's slice of a multicast descriptor's tile).
  * cp{.reduce}.async.bulk.shared::cluster.shared::cta [dst], [src], n, [mbar] with dst
    and mbar Remotes of one CTA: a `complete_tx` of n bytes on that CTA's slot, per
    issuing thread (a reduce combines the source into the destination: ISA
    cp.reduce.async.bulk, complete-tx of the size).
  * st.async / red.async .shared::cluster.mbarrier::complete_tx::bytes [dst], v, [mbar]
    with dst and mbar Remotes of one CTA: a `complete_tx` of the access's bytes on that
    CTA's slot per executing thread (a per-thread instruction: no issuing question).
  * cta_group::2 tcgen05 instructions emit nothing in P0 (sync.py); they need a cluster
    of an even number of CTAs.
A load (TMA or bulk) must write the issuing CTA's shared memory unless it multicasts:
a destination Remote of another rank is refused (the mbarrier must be in the destination
CTA, and KIR has no remote tma_load). mbarrier.complete_tx and any other use of a Remote
are gaps (ld/st/atom on .shared::cluster have no op table row: errors; red.shared::cluster
writes the shared memory its address names with no P0 event, interp.SHARED_WRITERS).

Issuing. A remote arrive and a commit follow the ISA (per executing
thread, as their shared::cta forms). The ptxas lowering of a multicast or cta_group::2 TMA
load and of a shared::cluster bulk copy or reduce that several lanes execute was not
measured on hardware (tests/ptx/test_gpu_tma_issue.py covers the other forms), so such an
instruction is translated only where at most one lane of each warp executes it
(elect.sync, a lane test), once per executing thread, and refused otherwise.

Both families: the TLX/Triton kernels launched with clusters (2-CTA GEMMs: remote arrives
on the leader's barriers, cta_group::2 MMAs and loads, multicast commits, the cluster
barrier around the warp-specialized region, CLC with clusters, sync.py) follow the same
rules; the Triton family's own conventions (one event over the issuing threads,
threads_per_issue 1) are policy.
"""

import math
from dataclasses import dataclass

from . import expr as E
from .interp import BarrierUse, Data, Translator, write_bytes

PEER_BIT = 1 << 24  # the CTA-pair bit of a shared::cluster address (module doc)
CLUSTER_BAR = "cluster_barrier"  # the legacy frontend's names (frontend/cute/interp.py)
CLUSTER_PARITY = "cluster_barrier_parity"
_MASK32 = (1 << 32) - 1


@dataclass(frozen=True)
class Remote(Data):
    """A shared::cluster address made by mapa: the shared address `addr` (32-bit, over a
    %s: base) in the CTA of rank `cta` (i32) of the cluster."""

    addr: tuple = ()
    cta: tuple = ()


@dataclass(frozen=True)
class Peer(Data):
    """A shared address `addr` with the peer bit cleared: that slot in the even CTA of the
    issuing CTA's pair (module doc)."""

    addr: tuple = ()


# ------------------------------------------------------------------ addresses


def mapa(tr: Translator, i) -> None:
    """mapa.shared::cluster d, a, r: d is a Remote, or Data if a is no shared address."""
    dst = i.operands[0]
    origin = f"shared::cluster address (mapa) at {tr.loc(i)}"
    a = tr.operand_value(i.operands[1], 32)
    if isinstance(a, Remote):
        a = a.addr
    r = tr.operand(i, 2, 32)
    if dst[0] != "reg":
        return
    if isinstance(a, Data) or isinstance(r, Data) or _shared(a) is None:
        tr.env[dst[1]] = Data(origin)
        return
    tr.env[dst[1]] = Remote(origin, E.resize(a, 32, False), r)


def offset(base: str, args: list, w: int):
    """The Remote `add` (either operand order) or `sub` (from the Remote) of a 32-bit integer
    operand makes from a Remote: its address moved by that many bytes in the same CTA
    (module doc), or None (no such operands: _result's Data)."""
    if w != 32 or len(args) != 2 or base not in ("add", "sub"):
        return None
    r, k = args
    if base == "add" and isinstance(k, Remote) and not isinstance(r, Remote):
        r, k = k, r
    if not isinstance(r, Remote) or isinstance(k, Data) or E.width(k) != 32:
        return None
    a = E.bin(base, r.addr, k)
    return Remote(r.origin, a, r.cta) if _shared(a) is not None else None


def peer(tr: Translator, v):
    """Peer(addr) if v is `addr & M` for a shared address addr and the peer-bit mask M up
    to bits addr provably has zero (module doc), else None."""
    if v[0] != "bin" or v[2] != "and" or E.width(v) != 32 or not E.is_const(v[4]):
        return None
    p = _shared(v[3])
    if p is None:
        return None
    m = v[4][2] & _MASK32
    s = min(_align_bits(tr, p[0][2][3:]), 24)
    keep = (_MASK32 & -(1 << s)) & ~PEER_BIT  # address bits the symbol does not fix
    if m & PEER_BIT or m & keep != keep:
        return None
    # offset bits known to be zero: trailing zeros (a slot's facts), bit structure
    zero = ~E._ones(p[1]) | ((1 << E.tz(p[1], tr.slot_facts)) - 1)
    rng = E.interval(p[1])
    for k in range(s):
        below = rng is not None and 0 <= rng[0] and rng[1] < 1 << k
        if not m >> k & 1 and not zero >> k & 1 and not below:
            return None  # the mask clears an offset bit that may be 1
    return Peer(f"the pair leader's address (peer bit cleared) at {tr.loc()}", v[3])


def masked(tr: Translator, v):
    """sym + (off & M) for v = (sym + off) & M, a shared address whose symbol is aligned to
    2^k and a constant mask M whose bits k and above are all one, else None. Exact: sym is
    a multiple of 2^k, so sym + off and off have the same bits below k, and the mask keeps
    every bit from k up (LLVM folds an offset into the address before an alignment mask,
    e.g. (sym + 184995) & -352). Bits of v that the mask clears at k or above are left to
    peer (the peer bit) or refused."""
    if v[0] != "bin" or v[2] != "and" or E.width(v) != 32 or not E.is_const(v[4]):
        return None
    p = _shared(v[3])
    if p is None:
        return None
    m = v[4][2] & _MASK32
    if m | ((1 << _align_bits(tr, p[0][2][3:])) - 1) != _MASK32:
        return None
    return E.bin("add", p[0], E.bin("and", p[1], E.const(m, 32)))


def own_cta(tr: Translator, i, k: int, what: str) -> None:
    """Refuse memory operand k of i if it is a Remote of a CTA other than the issuing one."""
    v = _address(tr, i.operands[k])
    if isinstance(v, Remote) and not _is_own(tr, v.cta):
        tr.fail(i, f"{what} is in another CTA of the cluster (a mapa result): only the "
                   "issuing CTA's shared memory is modeled there")  # fmt: skip


def pair(tr: Translator, i, mn: str) -> None:
    """A cta_group::2 instruction runs on a CTA pair: the cluster has an even size."""
    if tr.k.ncta % 2:
        tr.fail(
            i, f"{mn} without a cluster of CTA pairs (cluster {tuple(tr.k.cluster)})"
        )


def per_rank(tr: Translator, e) -> list | None:
    """[the value of e in the CTA of rank r, for every rank r of the cluster] if e is the
    same in every thread of the role and depends on the CTA only through its cluster rank:
    pid.a only inside `pid.a urem c_a` (c_a the cluster dim of axis a, the folding of the
    cluster special registers), no other variable; else None."""
    u = tr.uniform(e)
    if u is None:
        return None
    dims = tuple(tr.k.cluster)
    names = [f"%crank{a}" for a in range(3)]
    memo: dict = {}

    def go(x):
        if x in memo:
            return memo[x]
        if (x[0] == "bin" and x[2] == "urem" and x[3][0] == "pid"
                and E.is_const(x[4], dims[x[3][2]])):  # fmt: skip
            r = E.var(names[x[3][2]], 32)
        elif x[0] in ("pid", "nprog", "load", "table") or (
            x[0] == "var" and x[2] not in names
        ):
            r = None
        else:
            kids = [go(c) for c in E.children(x)]
            r = None if None in kids else E.rebuild(x, kids) if kids else x
        memo[x] = r
        return r

    v = go(u)
    if v is None:
        return None
    out = []
    for r in range(math.prod(dims)):
        at = (r % dims[0], r // dims[0] % dims[1], r // (dims[0] * dims[1]))
        x = E.subst(v, {n: E.const(c, 32) for n, c in zip(names, at)})
        if not E.is_const(x):
            return None
        out.append(x[2])
    return out


def pair_mask(tr: Translator):
    """The CTA mask of the issuing CTA's pair, 3 << (rank & ~1) (i32)."""
    rank = tr.sreg("%cluster_ctarank")
    return E.bin("shl", E.const(3, 32), E.bin("and", rank, E.const(-2, 32)))


# --------------------------------------------------------------------- events


def execute(tr: Translator, i, mn: str) -> None:
    if mn.startswith("barrier.cluster"):
        _cluster_barrier(tr, i, mn)
    elif mn in (
        "mbarrier.arrive.shared::cluster",
        "mbarrier.arrive.expect_tx.shared::cluster",
    ):
        _remote_arrive(tr, i, mn)
    else:
        tr.fail(i, f"{mn} (gap: KIR complete_tx is a shared::cluster copy's, as in the CuTe "
                   "frontend)")  # fmt: skip


def _cluster_barrier(tr: Translator, i, mn: str) -> None:
    arrive = ".arrive" in mn
    if mn.endswith(".aligned"):
        tr.aligned(mn)
    _uni, var = tr.split_mask()
    act = tr.active(var)
    if act is None or (act and len(act) != 32 * tr.nw):
        tr.fail(i, "barrier.cluster reached by only part of the role (or under a lane "
                   "condition that depends on runtime values)")  # fmt: skip
    zero = {"e": "const", "w": 32, "v": 0}
    cta = {k: tr.json(v) for k, v in _cta(tr, i, E.const(0, 32)).items()}
    loc = tr.loc()
    stmt = {"op": "event", "ev": "arrive" if arrive else "wait", "bar": CLUSTER_BAR,
            "idx": zero, **cta, "loc": loc}  # fmt: skip
    parity = {"e": "var", "w": 32, "name": CLUSTER_PARITY}
    if not arrive:
        stmt["parity"] = parity
    issued = tr._issue(stmt, "count" if arrive else "once", [])
    if issued is None:
        return
    tr.barriers.append(
        BarrierUse(stmt, CLUSTER_BAR, 0, None, None, issued[2], loc, forks=tr.forks)
    )
    tr._emit_under(issued[0], issued[1])
    if not arrive:
        flip = {"e": "bin", "w": 32, "o": "xor", "a": parity, "b": {**zero, "v": 1}}
        tr._emit_under(issued[0], {"op": "let", "var": CLUSTER_PARITY, "expr": flip,
                                   "loc": loc})  # fmt: skip


def _remote_arrive(tr: Translator, i, mn: str) -> None:
    """mbarrier.arrive(.expect_tx).shared::cluster _, [a](, n): mem.py's arrive on the
    slot a names, `cta` when a is a Remote. Where the CTA varies across the issuing
    threads (a mapa by the lane index: each lane arrives on another CTA's barrier, as a
    scheduler warp's lanes relay to the CTAs of a cluster), each thread arrives on its own
    CTA's slot, in a thread loop (barrier_event `lanes`)."""
    sym, off, where = _slot(tr, i, i.operands[1])
    if i.operands[0][0] == "reg":
        tr.env[i.operands[0][1]] = Data(f"mbarrier state at {tr.loc(i)}")
    n = (
        tr.as_int(tr.operand(i, 2, 32), "the mbarrier count")
        if len(i.operands) > 2
        else None
    )
    per = bool(where) and tr.uniform(where["cta"]) is None
    if "expect_tx" in mn:
        tr.barrier_event("expect_tx", sym, off, "thread", lanes=per, bytes=n, **where)
        tr.barrier_event("arrive", sym, off, "thread" if per else "count", lanes=per,
                         **where)  # fmt: skip
        return
    u = E.const(1, 32) if n is None else tr.uniform(n)
    if u is None or not E.is_const(u) or u[2] < 1:
        tr.fail(i, "mbarrier arrive with a count that is not a positive constant")
    tr.barrier_event("arrive", sym, off, "thread" if per else "count", lanes=per, **where,
                     **({} if E.is_const(u, 1) else {"n": u}))  # fmt: skip


def commit_fields(tr: Translator, i, mn: str) -> dict:
    """{"cta_mask": m} of tcgen05.commit...multicast::cluster [a], m; {} without it."""
    if "multicast" not in mn:
        return {}
    _several(tr, i, "a multicast tcgen05.commit")
    return {"cta_mask": tr.as_int(tr.operand(i, 1, 32), "the tcgen05.commit CTA mask")}


def load_slot(tr: Translator, i) -> tuple:
    """(symbol, offset, fields) of the mbarrier of a TMA load
    cp.async.bulk.tensor...[.multicast::cluster][.cta_group::2] [dst], [tmap, {..}],
    [mbar](, mask)(, policy): fields {cta_mask, leader} (module doc)."""
    op, group2 = i.opcode, ".cta_group::2" in i.opcode
    if group2:
        pair(tr, i, "TMA load .cta_group::2")
    v = _address(tr, i.operands[2])
    fields: dict = {}
    if isinstance(v, Remote):  # TLX: mapa to the pair leader (module doc)
        n = tr.k.ncta
        ranks = per_rank(tr, v.cta)
        own = ranks == list(range(n))
        if not own and not (group2 and ranks == [r & ~1 for r in range(n)]):
            tr.fail(i, "TMA load completing on an mbarrier of another CTA (a mapa result) "
                       "that is neither the issuing CTA's nor, with .cta_group::2, its pair "
                       f"leader's (its CTA by rank: {ranks or 'not a function of the rank'})")  # fmt: skip
        if not own:
            fields["leader"] = True
        v = v.addr
    elif isinstance(v, Peer):
        if not group2:
            tr.fail(i, "TMA load completing on the pair leader's mbarrier (address & "
                       "0xFEFFFFF8) without .cta_group::2 (ISA: the mbarrier is in the "
                       "destination CTA)")  # fmt: skip
        fields["leader"], v = True, v.addr
    if ".multicast::cluster" in op:
        _several(tr, i, "a multicast TMA load")
        fields["cta_mask"] = tr.as_int(
            tr.operand(i, 3, 32), "the TMA multicast CTA mask"
        )
    if fields or group2:  # not measured (module doc), on the own mbarrier too
        _one_lane(tr, i, "TMA load" + " .multicast::cluster" * ("cta_mask" in fields)
                  + " .cta_group::2" * group2)  # fmt: skip
    sym, off = _symbol_offset(tr, i, tr.as_int(v, "an mbarrier address"))
    return sym, off, fields


def bulk_s2cluster(tr: Translator, i) -> None:
    """cp.async.bulk.shared::cluster.shared::cta.mbarrier::complete_tx::bytes [dst], [src],
    n, [mbar] and the reduce cp.reduce.async.bulk.shared::cluster.shared::cta.mbarrier::
    complete_tx::bytes.op.type (same operands): complete_tx(n) on the slot of mbar's CTA,
    which must be dst's."""
    _several(tr, i, "a shared::cluster bulk copy")
    bar = _dst_mbarrier(tr, i, "shared::cluster bulk copy", 3)
    n = tr.as_int(tr.operand(i, 2, 32), "the bulk copy size")
    _one_lane(tr, i, "shared::cluster bulk copy")
    sym, off = _symbol_offset(tr, i, bar.addr)
    tr.barrier_event("complete_tx", sym, off, "thread", bytes=n, cta=bar.cta)


def async_store(tr: Translator, i, mn: str) -> None:
    """st.async{.sem.scope}.shared::cluster.mbarrier::complete_tx::bytes{.vec}.type
    [dst], v, [mbar] and red.async{.sem.scope}.shared::cluster.mbarrier::complete_tx::bytes
    .op.type [dst], v, [mbar] (ISA st.async, red.async): each executing thread writes
    (or reduces into) another CTA's shared memory and completes its bytes on mbar, which
    must be in dst's CTA: a complete_tx of the access's bytes (vector width x element
    size) per executing thread on that CTA's slot, each thread's own CTA (a thread
    loop where the destination varies across the threads). The data is Data (shared
    memory), unless the st.async puts a handoff channel: then each thread's
    asynchronous handoff_puts follow its complete_tx (KIR change 36,
    Translator.async_handoff)."""
    what = mn.split(".")[0]
    _several(tr, i, what)
    bar = _dst_mbarrier(tr, i, what, 2)
    sym, off = _symbol_offset(tr, i, bar.addr)
    dst = _address(tr, i.operands[0])
    # KIR change 36: an st.async of a handoff channel puts it into the destination CTA,
    # each issuing thread's puts right after its landing (interp.Translator.async_handoff)
    puts = tr.async_handoff(i, dst.addr, dst.cta)
    n = len(tr.barriers)
    tr.barrier_event("complete_tx", sym, off, "thread", lanes=True, extra=puts,
                     bytes=E.const(write_bytes(i.opcode), 32), cta=bar.cta)  # fmt: skip
    if puts:
        use = tr.barriers[n] if len(tr.barriers) > n else None
        tr.async_puts = [(use if u is None else u, p) for u, p in tr.async_puts]


def _dst_mbarrier(tr: Translator, i, what: str, k: int) -> Remote:
    """The mbarrier operand k of a write of another CTA's shared memory at operand 0, both
    mapa results of one CTA (the destination's), else refused."""
    dst, bar = _address(tr, i.operands[0]), _address(tr, i.operands[k])
    if not (isinstance(dst, Remote) and isinstance(bar, Remote)):
        tr.fail(i, f"{what} whose destination and mbarrier are not mapa results")
    same = tr.uniform(E.cmp("eq", dst.cta, bar.cta))
    if same is None or not E.is_const(same, 1):
        tr.fail(i, f"{what} into one CTA completing on another's mbarrier")
    return bar


# ----------------------------------------------------------- after the roles


def barriers(translators: list) -> list:
    """[the KIR barrier `cluster_barrier`] if some role uses it, else []: one slot, one
    arrival per thread of the cluster."""
    if not any(
        u.event.get("bar") == CLUSTER_BAR for tr in translators for u in tr.barriers
    ):
        return []
    k = translators[0].k
    count = k.block[0] * k.ncta
    return [{"name": CLUSTER_BAR, "count": {"e": "const", "w": 32, "v": count},
             "num": {"e": "const", "w": 32, "v": 1}}]  # fmt: skip


def prologue(tr: Translator) -> list:
    """`let cluster_barrier_parity = 0` for a role that waits on the cluster barrier."""
    if not any(u.event["ev"] == "wait" and u.event.get("bar") == CLUSTER_BAR
               for u in tr.barriers):  # fmt: skip
        return []
    return [
        {"op": "let", "var": CLUSTER_PARITY, "expr": {"e": "const", "w": 32, "v": 0}}
    ]


# -------------------------------------------------------------------- helpers


def _peel(e):
    from .mem import peel  # mem.py imports this module (through sync.py)

    return peel(e)


def _shared(a):
    """peel(a) if a is a shared symbol plus an offset, else None."""
    p = None if isinstance(a, Data) else _peel(a)
    return p if p is not None and p[0][2].startswith("%s:") else None


def _address(tr: Translator, op):
    """The value a memory operand [base + offset] names: a Remote (or Peer) base keeps its
    kind, its address moved by the offset; else mem.Memory.address."""
    if op[0] == "mem" and op[1][0] == "reg" and op[3] is None:
        v = tr.env.get(op[1][1])
        if isinstance(v, (Remote, Peer)) and op[2]:
            a = E.bin("add", v.addr, E.const(op[2], 32))
            return (
                Remote(v.origin, a, v.cta)
                if isinstance(v, Remote)
                else Peer(v.origin, a)
            )
        if isinstance(v, (Remote, Peer)):
            return v
    return tr.k.mem.address(tr, op)


def _symbol_offset(tr: Translator, i, a) -> tuple:
    p = _shared(a)
    if p is None:
        tr.fail(i, "mbarrier address is not a shared-memory symbol plus an offset")
    return p[0][2][3:], p[1]


def _slot(tr: Translator, i, op) -> tuple:
    """(symbol, offset, {"cta": rank} or {}) of an mbarrier operand in shared::cluster."""
    v = _address(tr, op)
    where = _cta(tr, i, v.cta) if isinstance(v, Remote) else {}
    a = v.addr if isinstance(v, Remote) else tr.as_int(v, "an mbarrier address")
    return (*_symbol_offset(tr, i, a), where)


def _cta(tr: Translator, i, cta) -> dict:
    """{"cta": cta}, or {} in a cluster of one CTA (cta must be 0 there)."""
    if tr.k.ncta > 1:
        return {"cta": cta}
    if not _is_own(tr, cta):
        tr.fail(
            i,
            "shared::cluster address of a CTA rank other than 0 in a cluster of one CTA",
        )
    return {}


def _is_own(tr: Translator, cta) -> bool:
    """cta is the issuing CTA's rank (in every thread of the role)."""
    if tr.k.ncta == 1:
        return E.is_const(cta, 0)
    same = tr.uniform(E.cmp("eq", cta, tr.sreg("%cluster_ctarank")))
    return same is not None and E.is_const(same, 1)


def _several(tr: Translator, i, what: str) -> None:
    """The KIR forms cta_mask and complete_tx need a cluster of several CTAs."""
    if tr.k.ncta == 1:
        tr.fail(i, f"{what} outside a cluster of several CTAs")


def _one_lane(tr: Translator, i, what: str) -> None:
    """At most one lane of each warp issues i under the current mask (module doc)."""
    act = tr.active(tr.split_mask()[1])
    if act is None or len({t // 32 for t in act}) != len(act):
        tr.fail(i, f"{what} that several lanes of a warp may execute: its issuing is not "
                   "measured (tests/ptx/test_gpu_tma_issue.py covers the other copies)")  # fmt: skip


def _align_bits(tr: Translator, sym: str) -> int:
    """log2 of the declared .align of shared symbol sym (0 if unknown)."""
    align = (tr.k.mem.policy.get("shared_align") or {}).get(sym)
    if align is None:
        align = next((v.align for v in tr.k.fn.vars if v.name == sym), 1)
    return max(align, 1).bit_length() - 1
