# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""P1-2 rules of the PTX frontend's P1 pass ("async store sources reuse ordered",
references/specs.md "P1-2", references/kir.md change 15): bulk stores, their commit and
wait groups, and the writes of shared memory and of tensormaps that may overlap what a
bulk store reads, read off the PTX instructions.

    State()                          per kernel (tmem.P1.bulk)
    execute(st, tr, i, mn, maybe)    before the P0 rule of every instruction (tmem.P1.execute):
                                     commit/wait groups, non-tensor bulk stores, and every
                                     write of shared memory by its kind (interp.shared_write)
                                     but those P1-2 reads elsewhere (ELSEWHERE): st.shared,
                                     stmatrix, atom/red on shared memory, generic stores to
                                     it, cp.async and bulk loads, tcgen05.alloc, CLC
                                     responses, writes of another CTA's shared memory;
                                     `maybe`: under a predicate that depends on data
    warp_sync(tr, i, mn)             a WARP_SYNC instruction not under a data predicate
                                     (tmem.P1.execute)
    store(st, tr, i, kind, src, nbytes, tmap)
                                     a bulk store (tma.py: cp{.reduce}.async.bulk{.tensor}
                                     .global.shared::cta.bulk_group)
    landing(st, tr, i, dst, nbytes, mask)
                                     a TMA, bulk or cp.async copy into shared memory
                                     (tma.py, mem.py): an asynchronous write (`mask`: a
                                     multicast TMA load's CTA mask)
    tmap(st, tr, i, dst)             tensormap.cp_fenceproxy (tma.py): a tensormap write
    fixed(st, tr, a, nbytes, what)   shared bytes written outside the events (tensormap
                                     staging buffers, CLC responses): checked disjoint
    finish(st, translators) -> bool  after every role: the checks below, pruning, the
                                     unbounded sources' `misses`; whether the kernel has
                                     bulk stores (P1-2 applies)

Events (kir.md change 15). A bulk store is a `bulk_store` of its issuing thread: `warp`,
`lane` (absent: the elected lane of a full-warp elect.sync), the shared-memory source
`sym` + `src`, `bytes` (a TMA store: the hardware box times the element bytes, the box
dense in shared memory; a bulk store: its size) and, through an in-kernel descriptor, the
tensormap it reads (`tmap`: the global buffer, Triton's scratch, and the byte offset of the
128-byte tensormap). One event per issuing thread. A store several lanes of a warp
execute (a CuTe DSL kernel's TMA store of a whole warp) is one event per executing lane:
ptxas issues it once per distinct operands, by one of the lanes that hold them (tma.py's
waterfall), so the event of that lane stands for the store the hardware issues and the
others add stores of the same bytes, each completing at its own lane's waits (more
stores to order, never fewer). cp.async.bulk.commit_group and
cp.async.bulk.wait_group{.read} N are `bulk_commit` / `bulk_wait` events of the role; the
P1-2 model applies them to every bulk store issuer of the role, so each must be executed by
every issuing thread of the role's bulk stores (checked in finish; a wait with
.sync_restrict::proxy::async, which orders only async-proxy accesses, is refused). A write
of shared memory is a `smem_write` per executing thread (`warp`, `lane` as above) of
`bytes` at `sym` + its offset: st.shared and generic stores to shared memory (vector width
times element size), atom/red on shared memory, a stmatrix (`sync`: one warp-synchronizing
instruction of the warp; each address-providing lane writes a 16-byte row), and, with
`async`, the landing of a TMA load, a bulk copy or a cp.async (its box, size or copy size;
a TMA or bulk load's landing names its load's mbarrier slot (`bar`, `idx`; `leader`: the
pair leader's; not when its load computes the slot index only after it), which lets P1-2
order it before a later store through that mbarrier's bytes; otherwise the KIR orders it
only by its issue: a store issued after it may read before it lands, which P1-2 leaves
undecided). A write of another CTA's shared memory
(st.async, red.async, a shared::cluster bulk copy or reduce through a mapa address) is such
an `async` smem_write with `cta`, the destination's rank; so is each landing of a multicast
TMA load, one per CTA its constant CTA mask names, at the same offset (no mbarrier slot for
P1-2: ordered only by its issue; a P1-3 pass names the destination's, `_slot_of`). tensormap.cp_fenceproxy is a `tmap_write` of every warp
executing it (`.sync.aligned`). A `bar.warp.sync` or `elect.sync` with the full member mask
(-1) that every lane of every warp of the role executes is a `warp_sync` of the role (the
P0 pass drops bar.warp.sync; elect.sync is no event there): trust item, the PTX ISA's `.sync`
qualifier, no lane of a warp leaves the instruction before every lane of the warp executed
it (an order of execution; only bar.warp.sync is documented to order memory too), so it
orders the lanes of each warp as one thread's program order would (StoreReuse, "Warp
syncs"). Under a mask other than the full warp, a lane condition, part of the role or
a data predicate it is no event (an order left out, never one added). The other `.sync`
warp instructions (shfl.sync, vote.sync, redux.sync, match.sync) synchronize the same way
but are no event: P1-2 leaves a pair they might order undecided (U2), not FAIL.

Checks, refusals (the P1-2 pass refuses; P0 is unaffected): every executing thread of an
async-proxy write must be statically known (no lane condition that depends on runtime
values), and so must the issuers of stores and groups (a generic write under such a lane
condition is checked as a write under a data predicate, by every thread: _lane_maybe); none of them may depend on which lane elect.sync elects
(interp._check_elected) or run under a negated elect.sync; an address that is no shared
symbol plus an offset; a write under a predicate that depends on data, and shared bytes
written outside the events (mbarrier objects, tensormap staging buffers, tcgen05.alloc's
address slot, CLC responses), that may overlap a store source with static bounds or that
have no static bounds themselves (static intervals over the issuing threads); a global
store or atomic into a buffer that holds the tensormaps of bulk stores (only
tensormap.cp_fenceproxy is a tensormap write); a multicast TMA load whose CTA mask is not a
constant or names a CTA outside the cluster.

Unbounded sources: a store source without static bounds (an offset from a loop-carried
slot, a parameter) must still miss those bytes, which P1-2 (and P1-3) checks per input: such a
`bulk_store` lists them in `misses` (kir.md change 19), one run per stretch of adjacent
bytes of its symbol, naming what writes them; on an input where the bytes the store reads
(its source read signed, as every offset) meet a run, P1-2 is undecided (StoreReuse.lean,
U5; never a pass). The role's trace goes on (no KIR `assume`), so P1-1, decided on the same
P1 KIR, is unaffected. A write under a data predicate whose bytes only such sources could
meet is in those runs and is no event.

P1-3 (kir.md change 24; proxy.py adds the generic reads and the proxy fences): a TMA or bulk
copy's landing and a CLC response (`_clc`) are async-proxy writes (`proxy`), a shared::cluster
bulk copy's naming its complete_tx's slot in the destination CTA. In a P1-3 pass the bytes
written outside the events and the reads and writes under a data predicate must miss every
async-proxy access, a landing or a store source: refused where they may meet one with static
bounds, else runs of the `misses` of the landings and store sources without (U5 on an input
where one meets a run; `_check_fixed`, `_maybe`); the bytes written outside the events
(objects with static bounds: an mbarrier, tcgen05.alloc's slot) are runs of the `misses` of
a landing with static bounds they meet too, instead of refused (`met_landings`: such a
landing's interval over a loop spans the buffers of every stage); a write stays if it may
meet an async-proxy access, a landing if it may meet a generic access or carries `misses`
(`_keeps`).

Pruning: a `smem_write` whose bytes are statically disjoint from every store source of its
symbol is dropped (no pair can involve it); the static intervals are computed over the
issuing threads (an offset with a loop-carried part keeps its event); the `warp_sync`s of a
role left with no store and no write are dropped (they order only its own stores and writes);
the loops and ifs left empty are dropped.
"""

import weakref
from dataclasses import dataclass, field

from . import cluster, expr as E, interp

_COMMIT = "cp.async.bulk.commit_group"
_WAIT = "cp.async.bulk.wait_group"
# the full-warp `.sync` instructions a `warp_sync` stands for: the operand of the member mask
WARP_SYNC = {"bar.warp.sync": 0, "elect.sync": 1}
# the events a warp_sync orders (StoreReuse, ProxyFence): a role without them needs none
_ACCESSES = ("bulk_store", "smem_write", "tmap_write", "smem_read", "proxy_fence")
# The kinds of shared-memory writes (interp.shared_write) P1-2 reads elsewhere: a TMA
# tensor load's landing and a tensormap staging buffer (tensormap.replace) in tma.py,
# mbarrier objects in finish, an mbarrier.inval's object in sync.py (`fixed`)
ELSEWHERE = ("tma.load", "tensormap.replace", "mbarrier", "mbarrier.inval")


@dataclass
class _Role:
    # (warp, lane or None: the elected lane) of every bulk store issuer
    issuers: set = field(default_factory=set)
    # per commit/wait: (executing threads {(warp, lane)}, elected warps {warp}, loc)
    groups: list = field(default_factory=list)


class State:
    def __init__(self, p12: bool = True, p13: bool = False):
        self.p12, self.p13 = p12, p13  # the P1 specs that read the events: P1-2, P1-3
        self._roles: weakref.WeakKeyDictionary = weakref.WeakKeyDictionary()
        # shared bytes written outside the events: (symbol, (lo, hi) or None, what, loc,
        # whether P1-3 checks them too)
        self.fixed: list = []
        # generic writes under a lane condition that depends on runtime values: (symbol,
        # (lo, hi) or None, what, loc), checked at finish as writes under a data predicate
        self.lane_maybes: list = []
        # id(instruction) -> the holder of its load's mbarrier use, for its latest landing
        self.holders: dict = {}

    def role(self, tr) -> _Role:
        r = self._roles.get(tr)
        if r is None:
            r = self._roles[tr] = _Role()
        return r


def of(tr) -> State | None:
    """The P1-2 state of tr's kernel (tmem.P1.bulk), None outside a P1 pass of P1-2 or
    P1-3."""
    return None if tr.k.p1 is None else tr.k.p1.bulk


def tag(st: State, p13: bool = True) -> str:
    """The tag of a refusal of what P1-2 reads and, with `p13`, P1-3 too: the one such spec
    of the pass's, none if both are (translate.translate_p1 then translates each alone)."""
    specs = [x for x, on in (("P1-2", st.p12), ("P1-3", st.p13 and p13)) if on]
    return f"{specs[0]}: " if len(specs) == 1 else ""


# ------------------------------------------------------------------ dispatch


def execute(st: State, tr, i, mn: str, maybe: bool = False) -> None:
    if mn == _COMMIT or mn.startswith(_WAIT):
        if not st.p12:  # (P1-3 reads no group)
            return None
        if maybe:
            tr.fail(i, f"P1-2: {mn} under a predicate that depends on data")
        return _group(st, tr, i, mn)
    if mn.startswith(
        ("cp.async.bulk.global.shared", "cp.reduce.async.bulk.global.shared")
    ):
        kind = "bulk_reduce" if mn.startswith("cp.reduce") else "bulk"
        return store(st, tr, i, kind, i.operands[1], _size(st, tr, i, 2))
    kind = interp.shared_write(mn)
    if kind in ("st.async", "red.cluster", "bulk.cluster"):  # into a CTA of the cluster
        return _into_cta(st, tr, i, mn, kind)
    if kind == "bulk.load":
        return landing(st, tr, i, i.operands[0], _size(st, tr, i, 2), proxy=True)
    if kind == "cp.async":  # (the generic proxy, PTX ISA cp.async)
        n = i.operands[2]
        if n[0] != "imm":
            tr.fail(i, f"{mn} with a non-constant copy size", "error")
        return landing(st, tr, i, i.operands[0], n[1], proxy=False)
    if kind == "clc":
        return _clc(st, tr, i, mn)
    if kind == "tcgen05.alloc":
        a = tr.k.mem.address(tr, i.operands[0])
        return fixed(st, tr, a, 4, "tcgen05.alloc's address slot")
    if kind == "stmatrix":
        return _stmatrix(st, tr, i, mn, maybe)
    if kind in ("st.shared", "atom.shared", "generic"):
        return _plain_write(st, tr, i, mn, kind, maybe)
    return None


def _into_cta(st: State, tr, i, mn: str, kind: str) -> None:
    """st.async / red.async (`st.async`) and red.shared::cluster (`red.cluster`, no
    mbarrier), generic-proxy writes, and a shared::cluster bulk copy or reduce
    (`bulk.cluster`, which lands through the async proxy; PTX ISA): a write into another
    CTA of the cluster, or the issuing one."""
    cluster_copy = kind == "bulk.cluster"
    nbytes = _size(st, tr, i, 2) if cluster_copy else interp.write_bytes(i.opcode)
    holder = None
    if cluster_copy and st.p13:  # (P1-3: the destination CTA's slot, `_slot_of`)
        st.holders[id(i)] = holder = {}
    return _write(st, tr, i, i.operands[0], nbytes, mn.split(".")[0], async_=True,
                  slot=holder, proxy=cluster_copy)  # fmt: skip


def _clc(st: State, tr, i, mn: str) -> None:
    """clusterlaunchcontrol.try_cancel: its 16-byte response, bytes written outside the
    events for P1-2 (`fixed`) and an async-proxy write for P1-3 (PTX ISA
    clusterlaunchcontrol.try_cancel: "weak async-proxy writes"), landing in every CTA of the
    cluster with `.multicast::cluster::all`."""
    if st.p12:
        a = tr.k.mem.address(tr, i.operands[0])
        fixed(st, tr, a, 16, "a CLC response", False)
    if st.p13:
        n = tr.k.ncta
        multi = n > 1 and ".multicast::cluster::all" in mn
        mask = E.const((1 << n) - 1, 32) if multi else None
        landing(st, tr, i, i.operands[0], 16, mask, proxy=True, what="a CLC response")


def clc_landed(tr, i, issued: int) -> None:
    """After sync.py emitted the CLC `tma_load` of the try_cancel at i (`issued`: the
    translator's mbarrier uses before it): in a P1 pass of P1-2 or P1-3, that use names the
    response landing's slot (landed_on), if the try_cancel made exactly one."""
    st = of(tr)
    if st is not None and len(tr.barriers) == issued + 1:
        landed_on(st, i, tr.barriers[-1])


def _plain_write(st: State, tr, i, mn: str, kind: str, maybe: bool) -> None:
    """st.shared, atom/red on shared memory and a generic st/atom/red at a shared address:
    a generic-proxy write of shared memory (a generic one at another address: none)."""
    op = i.operands[1 if mn.startswith("atom") else 0]
    what = mn
    if kind != "st.shared":
        what = mn.split(".")[0]
    if kind == "generic":  # at a shared address
        p = _peel(tr.k.mem.address(tr, op))
        if p is None or p[0][2][:3] not in ("%s:", "%S:"):
            return None
        what = f"generic {what}"
    return _write(st, tr, i, op, interp.write_bytes(i.opcode), what, maybe=maybe)


def _size(st: State, tr, i, k: int) -> int:
    """The constant byte size operand k of a bulk copy (Translator.copy_size), else
    refused."""
    n = tr.copy_size(i, k)
    if n is None:
        tr.as_int(tr.operand(i, k, 32), "the bulk copy size")  # data: slice soundness
        tr.fail(i, f"{tag(st)}a bulk copy of a size that is not a positive constant")
    return n


def _peel(a):
    from .mem import peel

    return None if isinstance(a, interp.Data) or a is None else peel(a)


def _threads(tr, what: str, operands=(), tag_: str = "P1-2: "):
    """(threads() indices of the executing threads, issued by the elected lane?). Which
    lane elect.sync elects is unspecified, so nothing may depend on it:
    interp._check_elected (H1) over the mask and `operands`, and no negated elect.sync
    (the other lanes). `tag_`: the refusals' tag."""
    _uni, var = tr.split_mask()
    tr._check_elected(var, list(operands))
    cs = interp._conjuncts(var)
    if any(interp._bare_elect(c) and not E.is_elect(c) for c in cs):
        tr.fail(tr.cur, f"{tag_}{what} under the negation of elect.sync (its executing "
                        "lanes depend on which lane is elected)")  # fmt: skip
    act = tr.active(var)
    if act is None:
        tr.fail(
            tr.cur,
            f"{tag_}{what} under a lane condition that depends on runtime values",
        )
    return act, any(map(E.is_elect, cs))


def _shared_offset(tr, i, a, what: str, tag_: str = "P1-2: "):
    """(symbol, i32 offset) of a shared address (window or generic), else refused (`tag_`:
    the refusal's); the symbol of a .extern variable is its region's (interp._region)."""
    p = _peel(a)
    if p is None or p[0][2][:3] not in ("%s:", "%S:"):
        tr.fail(
            i,
            f"{tag_}{what} at an address that is no shared-memory symbol plus an offset",
        )
    return tr._region(p[0][2][3:]), E.resize(p[1], 32, False)


# ------------------------------------------------------------------ swizzles


def unswizzle(tr, v):
    """base + (off ^ g(off)) for v = (base + off) ^ g(base + off), a shared-memory address
    (window, %s:) whose symbol is aligned to 2^k and g a function of the address's bits
    below k whose value has no bit at k or above, through shifts by constants, and / or /
    xor and constants (CuTe's swizzled shared-memory layouts, Swizzle<B, M, S>: the address
    x ^ ((x >> S) & mask)), or g a value without an address and without a bit at k or
    above (_below: a swizzle term computed apart, e.g. from a loop counter), else None.
    Exact: base is a multiple of 2^k, so base + off and off have the same bits below k,
    and the xor changes only those (Translator.write, P1-2 passes and translations with
    handoff channels; elsewhere such an address is data)."""
    if v[0] != "bin" or v[2] != "xor":
        return None
    for a, g in ((v[3], v[4]), (v[4], v[3])):
        p = _peel(a)
        if p is None or p[0][2][:3] != "%s:":
            continue
        k = cluster._align_bits(tr, p[0][2][3:])
        low = _low(g, a, p[1], (1 << k) - 1)
        if low is None and _below(tr, g, k):
            low = g
        if low is not None:
            return E.bin("add", p[0], E.bin("xor", p[1], low))
    return None


def _below(tr, g, k: int) -> bool:
    """g holds no address and no bit at k or above (unswizzle: a swizzle term computed apart
    from the address, e.g. a loop counter's bits `c << 5`): its bits that may be one
    (expr._ones), each basic induction variable of the role's loops (Translator.iv_steps)
    masked to the bits its bounds leave (iv_range: over its loop's trips, which a latch
    test `c != 4` may bound; it records the use); or every thread's value of it is such a
    constant (_per_thread_below)."""
    if E.reserved(g):  # (an address base or another value the frontend resolves)
        return False
    mapping = {}
    for n in E.free_vars(g):
        if n in tr.iv_steps:
            w = tr.iv_steps[n][2]
            b = tr.iv_range(n)
            if b is None or b[0] < 0:
                return False
            mapping[n] = E.bin(
                "and", E.var(n, w), E.const((1 << b[1].bit_length()) - 1, w)
            )
    if E._ones(E.subst(g, mapping) if mapping else g) >> k == 0:
        return True
    return _per_thread_below(tr, g, k)


def _per_thread_below(tr, g, k: int) -> bool:
    """g reads only its thread's warp and lane, and every thread's value of it is a constant
    without a bit at k or above (Translator.instances: e.g. a row from the warp index
    through LLVM's `x srem 8` idiom, whose bits _ones cannot bound). Not an elect.sync
    symbol: instances() takes the elected lane for lane 0."""
    if not E.free_vars(g) <= {"%warp", "%lane"}:
        return False
    return all(
        E.is_const(x) and E._unsigned(x[2], E.width(x)) >> k == 0
        for x in tr.instances(g)
    )


def _low(g, a, off, mask: int):
    """g with the subexpression `a` replaced by `off` if g reads only the bits of `a` in
    `mask` and its value has no bit outside `mask` (shifts by constants, and / or / xor,
    constants), else None."""
    w = E.width(g)
    full = (1 << w) - 1

    def go(e):
        """(e with `off` for `a`, per result bit the bits of `a` it reads, the bits that
        may be one), or None."""
        if e is a:
            return off, [1 << k for k in range(w)], full
        if E.is_const(e):
            return e, [0] * w, E._unsigned(e[2], w)
        if (
            e[0] != "bin"
            or E.width(e) != w
            or e[2] not in ("shl", "lshr", "and", "or", "xor")
        ):
            return None
        op, x, y = e[2], e[3], e[4]
        rx = go(x)
        if op in ("shl", "lshr"):
            if rx is None or not E.is_const(y):
                return None
            s = min(E._unsigned(y[2], w), w)
            deps = rx[1][s:] + [0] * s if op == "lshr" else [0] * s + rx[1][: w - s]
            ones = rx[2] >> s if op == "lshr" else (rx[2] << s) & full
            return E.bin(op, rx[0], y), deps, ones
        ry = go(y)
        if rx is None or ry is None:
            return None
        ones = rx[2] & ry[2] if op == "and" else rx[2] | ry[2]
        deps = [rx[1][k] | ry[1][k] if ones >> k & 1 else 0 for k in range(w)]
        return E.bin(op, rx[0], ry[0]), deps, ones

    r = go(g)
    if r is None:
        return None
    reads = 0
    for k in range(w):
        reads |= r[1][k]
    return r[0] if not (r[2] | reads) & ~mask else None


# ------------------------------------------------------------------ intervals


def _iv(e):
    """Signed bounds of e, or None: expr.interval, else expr's rules over the operands'
    _iv (expr._interval), plus srem by a positive constant (a ring index `i % N` of a
    loop-carried i), LLVM's x srem 2^j (_srem_range) and x ^ y for x >= 0 (unswizzle: only
    the bits of M, the bits up to y's highest one, change); for pruning and the
    disjointness checks only (the P0 translation keeps expr.interval; the captures' finer
    interp.bounds, with masks and LLVM's remainders, would prune writes the P1 KIRs keep).
    As in expr.interval, None where the bounds of e or of a subexpression leave its signed
    width (the value may wrap; x ^ y too where M holds the sign bit, e.g. ~x)."""
    r = E.interval(e)
    if r is not None:
        return r
    ia = _iv(e[3]) if e[0] == "bin" and e[2] == "xor" else None
    if ia is not None and ia[0] >= 0:
        m = (1 << E._ones(e[4]).bit_length()) - 1
        r = ia[0] & ~m, ia[1] | m
    elif e[0] == "bin" and e[2] == "srem" and E.is_const(e[4]) and e[4][2] > 0:
        ia, k = _iv(e[3]), e[4][2] - 1
        r = (0, k) if ia is not None and ia[0] >= 0 else (-k, k)
    elif (s := _srem_range(e, E.width(e))) is not None:
        r = s
    else:
        r = E._interval(e, _iv)
    w = E.width(e)
    if r is not None and w > 1 and not -(1 << (w - 1)) <= r[0] <= r[1] < 1 << (w - 1):
        return None
    return r


def _srem_range(e, bits: int):
    """Signed bounds of e's low `bits` bits (as a bits-wide two's complement value), if e is
    LLVM's x srem 2^j there (_srem_pow2), shifted left by constants: (v << s) mod 2^bits is
    (v mod 2^(bits - s)) << s. Else None."""
    if e[0] == "bin" and e[2] == "shl" and E.is_const(e[4]):
        s = E._unsigned(e[4][2], E.width(e))
        r = _srem_range(e[3], bits - s) if 0 < s < bits else None
        return None if r is None else (r[0] << s, r[1] << s)
    j = _srem_pow2(e, bits)
    return None if j is None or j >= bits - 1 else (-(1 << j) + 1, (1 << j) - 1)


def _srem_pow2(e, bits: int) -> int | None:
    """j if e's low `bits` bits are those of LLVM's x srem 2^j, x - ((x + bias) & M) with M
    equal to -2^j in its low `bits` bits (a demanded-bits narrowing may clear M's high ones)
    and bias (x >>u (w - 1)) for j = 1, else ((x >>s (w - 1)) >>u (w - j)) (x + bias rounds
    a negative x toward zero), else None."""
    if e[0] != "bin" or e[2] != "sub" or e[4][0] != "bin" or e[4][2] != "and":
        return None
    x, w, s, c = e[3], e[4][1], e[4][3], e[4][4]
    if not E.is_const(c) or s[0] != "bin" or s[2] != "add" or s[3] is not x or bits > w:
        return None
    low = (1 << bits) - 1
    j = next((k for k in range(1, bits) if (c[2] - (-1 << k)) & low == 0), None)
    if j is None:
        return None
    return j if _srem_bias(s[4], x, w, j) else None


def _srem_bias(t, x, w: int, j: int) -> bool:
    """t is the bias LLVM's x srem 2^j adds to x (x + bias rounds a negative x toward
    zero): x >>u (w - 1) for j = 1, else (x >>s (w - 1)) >>u (w - j)."""
    if j == 1:
        return (
            t[0] == "bin" and t[2] == "lshr" and t[3] is x and E.is_const(t[4], w - 1)
        )
    u = t[3] if t[0] == "bin" and t[2] == "lshr" and E.is_const(t[4], w - j) else None
    return (u is not None and u[0] == "bin" and u[2] == "ashr" and u[3] is x
            and E.is_const(u[4], w - 1))  # fmt: skip


def _range(tr, a, nbytes: int):
    """[lo, hi) of the bytes the executing threads write at shared address a, each
    nbytes, or None: their footprint (interp's Translator._footprint, over _iv), None
    where it has no static bounds."""
    fp = tr._footprint(a, nbytes, _iv)
    return (fp[1], fp[2]) if fp is not None and len(fp) == 3 else None


def _range_iv(tr, a, nbytes: int, iv):
    """iv (_range) met with the footprint over the basic induction variables' bounds
    (interp's Translator.iv_bounds, which records the use: a loop counter i >= 0 makes
    LLVM's i srem 2^j lie in [0, 2^j)), for _check_fixed only: the bytes written outside
    the events are checked against these finer intervals, pruning keeps _range's. Only a
    narrowing: without static bounds (iv None) the bytes stay checked per input (_misses),
    whatever their induction footprint (an over-approximation, as wide as the counters'
    types allow, that may cover an object no input's bytes reach)."""
    if not tr.iv_steps or iv is None:
        return iv
    fp = tr._footprint(a, nbytes, tr.iv_bounds)
    r = (fp[1], fp[2]) if fp is not None and len(fp) == 3 else None
    if r is None:
        return iv
    return max(iv[0], r[0]), min(iv[1], r[1])


# ------------------------------------------------------------------ events


def _splat(x: dict) -> dict:
    return {"t": "splat", "shape": [1], "w": 32, "a": x}


def _write(st: State, tr, i, op, nbytes: int, what: str, sync=False, async_=False, maybe=False,
           addr=None, cta=None, slot=None, proxy=False) -> None:  # fmt: skip
    """A smem_write per executing thread (module doc); `addr`: the address, else op's;
    `cta`: the rank of the CTA whose shared memory it writes (another CTA's); `slot`: a
    landing's holder of its load's mbarrier use (`landing`); `proxy`: an async-proxy write
    (in a P1-3 pass the event's `proxy` "async")."""
    a = addr if addr is not None else cluster._address(tr, op)
    if isinstance(a, cluster.Remote):
        return _remote_write(st, tr, i, a, nbytes, what, proxy, slot)
    t = tag(st)
    sym, off = _shared_offset(tr, i, a, what, t)
    if not (proxy or async_ or sync) and cta is None and _lane_maybe(st, tr, a, sym, off,
                                                                     nbytes, what):  # fmt: skip
        return
    act, elect = _threads(tr, what, [off], t)
    if not act:
        return
    iv = _range(tr, a, nbytes)
    ivx = _range_iv(tr, a, nbytes, iv) if proxy else iv
    lanes = not (elect or sync)
    k = 2 if lanes else 1  # the offset's operand
    ops = (
        [E.WARP]
        + ([E.LANE] if lanes else [])
        + [off]
        + ([cta] if cta is not None else [])
    )
    loc = tr.loc()

    def build(v, j):
        e = {"op": "event", "ev": "smem_write", "sym": sym, "offsets": _splat(j(v[k])),
             "mask": None, "bytes": nbytes, "warp": j(v[0]), "loc": loc,
             "_p1_2": (sym, iv, maybe, what, proxy), "_p1_2x": ivx}  # fmt: skip
        if lanes:
            e["lane"] = j(v[1])
        if cta is not None:
            e["cta"] = j(v[k + 1])
        if sync:
            e["sync"] = True
        if async_:
            e["async"] = True
        if proxy and st.p13:
            e["proxy"] = "async"
        if slot is not None:
            e["_slot"] = slot
        return e

    tr.thread_event(ops, build, tag="p1_2")


def _lane_maybe(st: State, tr, a, sym: str, off, nbytes: int, what: str) -> bool:
    """A generic write whose executing lanes depend on runtime values (a bias staged into
    shared memory by the threads `t < 28` with `8 t < n - 224 tile`): checked as a write
    under a data predicate (_maybe at finish: refused where it may meet a store source or,
    in a P1-3 pass, an async-proxy access with static bounds), over the bytes of every
    thread its mask's conjuncts of static lanes allow, whichever runtime values hold
    (Translator._footprint over them). True if it is one (no event), False if its lanes
    are static (_threads decides)."""
    _uni, var = tr.split_mask()
    tr._check_elected(var, [off])
    cs = _lane_parts(var)
    if tr.active(var) is not None or any(map(interp._bare_elect, cs)):
        return False
    act = set(range(32 * tr.nw))
    for c in cs:
        if (lanes := tr.active(c)) is not None:
            act &= set(lanes)
    if act:
        fp = tr._footprint(a, nbytes, _iv, sorted(act))
        iv = (fp[1], fp[2]) if fp is not None and len(fp) == 3 else None
        st.lane_maybes.append((sym, iv, what, tr.loc()))
    return True


def _lane_parts(c) -> list:
    """The conjuncts of a 1-bit mask c, through `not (a or b)` = `not a and not b` too
    (LLVM's `@p bra skip` over a write, p = a or b)."""
    if c[0] == "bin" and c[1] == 1 and c[2] == "and":
        return _lane_parts(c[3]) + _lane_parts(c[4])
    if c[0] == "bin" and c[1] == 1 and c[2] == "xor" and E.is_const(c[4], 1):
        a = c[3]
        if a[0] == "bin" and a[1] == 1 and a[2] == "or":
            one = E.const(1, 1)
            return _lane_parts(E.bin("xor", a[3], one)) + _lane_parts(
                E.bin("xor", a[4], one)
            )
    return [] if E.is_const(c, 1) else [c]


def _remote_write(
    st: State, tr, i, a, nbytes: int, what: str, proxy: bool, slot=None
) -> None:
    """A write of another CTA's shared memory (a Remote, cluster.py): a `smem_write` with
    `cta`, the destination's rank, and `async` (st.async and the shared::cluster copies
    complete through the destination's mbarrier, `slot`: a landing's holder, _slot_of); in
    a cluster of one CTA the rank is 0, the issuing CTA's own (no `cta`: a TMA or bulk load
    whose destination is a shared::cluster address of the issuing CTA names its load's
    mbarrier as a local landing does)."""
    p = _peel(a.addr)
    if p is None or p[0][2][:3] != "%s:":
        tr.fail(i, f"{tag(st)}{what} into another CTA at an address that is no shared symbol "
                   "plus an offset")  # fmt: skip
    one = tr.k.ncta <= 1
    _write(
        st,
        tr,
        i,
        None,
        nbytes,
        what,
        async_=True,
        addr=a.addr,
        cta=None if one else a.cta,
        slot=slot,
        proxy=proxy,
    )


def _stmatrix(st: State, tr, i, mn: str, maybe: bool) -> None:
    """stmatrix.sync.aligned.m8n8.x{1,2,4}{.trans}.shared.b16 [p], {...}: lanes 0 .. 8x-1
    each give the address of one 16-byte row (ISA stmatrix)."""
    parts = i.opcode.split(".")  # (the mnemonic drops the .x1/.x2/.x4 count)
    if "m8n8" not in parts or not any(p in ("x1", "x2", "x4") for p in parts):
        tr.fail(
            i, f"{tag(st)}{i.opcode} (only the m8n8 .x1/.x2/.x4 shapes are modeled)"
        )
    x = next(int(p[1]) for p in parts if p in ("x1", "x2", "x4"))
    saved = tr.mask
    tr.mask = E.and1(saved, E.cmp("ult", E.LANE, E.const(8 * x, 32)))
    try:
        _write(st, tr, i, i.operands[0], 16, "stmatrix", sync=True, maybe=maybe)
    finally:
        tr.mask = saved


def landing(st: State, tr, i, dst_op, nbytes: int, mask=None, proxy: bool = True,
            what: str | None = None) -> None:  # fmt: skip
    """An asynchronous copy into shared memory (a TMA or bulk load, a cp.async, a CLC
    response): a smem_write with `async` per issuing thread into the issuing CTA, or for a
    multicast (`mask`: its CTA mask, a constant) one into each CTA of the mask at the same
    offset (`cta`: the destination's rank); a load that then emits its tma_load (tma.py,
    sync.py: `landed_on`) gives its landing that event's mbarrier slot (`finish`; a
    multicast landing names it only in a P1-3 pass, as the destination's: KIR change 24);
    `proxy`: an async-proxy write (not a cp.async)."""
    what = what or i.opcode.split(".")[0] + " landing"
    if mask is None:
        st.holders[id(i)] = holder = {}
        _write(st, tr, i, dst_op, nbytes, what, async_=True, slot=holder, proxy=proxy)
        return
    m = tr.uniform(mask)
    if m is None or not E.is_const(m):
        tr.fail(i, f"{tag(st)}a multicast TMA load whose CTA mask is not a constant")
    bits = E._unsigned(m[2], E.width(m))
    if bits >> tr.k.ncta:
        tr.fail(
            i,
            f"{tag(st)}a multicast TMA load into a CTA outside the cluster (mask {bits:#x})",
        )
    holder = None
    if st.p13 and proxy:  # (P1-3: each destination's slot, `_slot_of`)
        st.holders[id(i)] = holder = {}
    for r in range(tr.k.ncta):
        if bits >> r & 1:
            _write(st, tr, i, dst_op, nbytes, what, async_=True, cta=E.const(r, 32),
                   slot=holder, proxy=proxy)  # fmt: skip


def landed_on(st: State, i, use) -> None:
    """The tma_load the translation emitted for the copy at i, after its landing: its
    mbarrier use (interp.BarrierUse), whose slot `finish` gives the landing's events."""
    holder = st.holders.get(id(i))
    if holder is not None:
        holder["use"] = use


def _slot_of(e: dict, holder) -> None:
    """The landing `e`'s `bar`, `idx` and `leader`: those of its load's tma_load, if that is
    one event on an mbarrier of the issuing CTA or (`leader`, a cta_group::2 load) of its
    pair leader (not wrapped by a select between arrays, no `cta_mask` or `cta`); for a
    landing with `cta` (an async-proxy write of a P1-3 pass), the slot in its destination
    CTA: of a multicast load (`landing`), the slot at that offset, if its tma_load has a
    `cta_mask` and no `leader` (whose bytes complete on the pair leaders'); of a load whose
    destination is a shared::cluster address of the issuing CTA (in a cluster of several
    CTAs), its tma_load's, with no `cta_mask`, `cta` or `leader`; and of a shared::cluster
    bulk copy (`_into_cta`), its complete_tx's (cluster.py: on the destination CTA's
    mbarrier)."""
    use = None if holder is None else holder.get("use")
    ev = None if use is None else use.event
    if (
        ev is None
        or ev.get("op") != "event"
        or ev.get("ev") not in ("tma_load", "tma_gather4", "complete_tx")
        or ev.get("bar") is None
    ):
        return
    load = ev["ev"] in ("tma_load", "tma_gather4")
    if "cta" in e:
        multicast = "cta_mask" in ev and not {"cta", "leader"} & ev.keys()
        # a load into the issuing CTA through a shared::cluster address of it (tma.py: the
        # P0 rule refuses another destination), whose tma_load's slot is that CTA's
        own = load and not {"cta", "cta_mask", "leader"} & ev.keys()
        if "proxy" in e and (multicast or own or ev["ev"] == "complete_tx"):
            e["bar"], e["idx"] = ev["bar"], ev["idx"]
        return
    if load and not {"cta", "cta_mask"} & ev.keys():
        e["bar"], e["idx"] = ev["bar"], ev["idx"]
        if ev.get("leader"):
            e["leader"] = True


def _tensormap(tr, i, a, what: str) -> tuple:
    """(global buffer, i64 byte offset) of a tensormap's address a, Triton's scratch or a
    tensor plus an offset, else refused."""
    p = _peel(a)
    if p is None or p[0][2][:3] not in ("%x:", "%g:"):
        tr.fail(i, f"P1-2: {what} of unknown provenance")
    return p[0][2][3:], E.resize(p[1], 64)


def tmap(st: State, tr, i, dst) -> None:
    """tensormap.cp_fenceproxy [dst], ...: a tmap_write of every warp executing it (P1-2
    only: a tensormap is global memory)."""
    if not st.p12:
        return
    base, off = _tensormap(tr, i, dst, "tensormap.cp_fenceproxy to an address")
    act, _elect = _threads(tr, "tensormap.cp_fenceproxy")
    off = tr.json(off)
    for w in sorted({tr.threads()[t][0] for t in act}):
        tr.emit({"op": "event", "ev": "tmap_write", "base": base, "addr": off,
                 "warp": interp._c32(w), "loc": tr.loc()})  # fmt: skip


def fixed(st: State, tr, a, nbytes: int, what: str, p13: bool = True) -> None:
    """Shared bytes written outside the events (module doc): their static interval, also
    from the basic induction variables where _iv has none (interp's Translator.iv_bounds:
    a CLC response ring indexed by a strength-reduced pointer beside the loop counter);
    `p13`: P1-3 checks them too (a CLC response is a P1-3 event)."""
    t = tag(st, p13)
    sym, off = _shared_offset(tr, tr.cur, a, what, t)
    act, _elect = _threads(tr, what, [off], t)
    if act:
        iv = _range(tr, a, nbytes)
        if iv is None:
            fp = tr._footprint(a, nbytes, tr.iv_bounds)
            iv = (fp[1], fp[2]) if fp is not None and len(fp) == 3 else None
        st.fixed.append((sym, iv, what, tr.loc(), p13))


def store(st: State, tr, i, kind: str, src_op, nbytes: int, tmap_addr=None) -> None:
    """A bulk store of `nbytes` from shared memory (module doc)."""
    a = tr.k.mem.address(tr, src_op)
    t = tag(st)
    sym, off = _shared_offset(tr, i, a, "a bulk store source", t)
    act, elect = _threads(tr, "a bulk store", [off], t)
    if not act:
        return
    tm = None
    if tmap_addr is not None:
        tm = _tensormap(tr, i, tmap_addr, "a bulk store through a tensormap")
    r = st.role(tr)
    for t in act:
        w, lane = tr.threads()[t]
        r.issuers.add((w, None if elect else lane))
    iv = _range(tr, a, nbytes)
    ivx = _range_iv(tr, a, nbytes, iv)
    ops = [E.WARP] + ([] if elect else [E.LANE]) + [off] + ([tm[1]] if tm else [])
    loc = tr.loc()

    def build(v, j):
        k = 1 if elect else 2
        e = {"op": "event", "ev": "bulk_store", "kind": kind, "warp": j(v[0]), "sym": sym,
             "src": j(v[k]), "bytes": nbytes, "loc": loc, "_p1_2": (sym, iv, False, "store"),
             "_p1_2x": ivx}  # fmt: skip
        if not elect:
            e["lane"] = j(v[1])
        if tm:
            e["tmap"] = {"base": tm[0], "addr": j(v[k + 1])}
        return e

    tr.thread_event(ops, build, tag="p1_2")


def _group(st: State, tr, i, mn: str) -> None:
    """cp.async.bulk.commit_group / wait_group{.read} N: an event of the role, with its
    executing threads recorded for finish's check."""
    if "sync_restrict" in mn:
        tr.fail(i, f"P1-2: {mn} orders only async-proxy accesses (not modeled)")
    uni, _var = tr.split_mask()
    act, elect = _threads(tr, mn)
    if not act:
        return
    threads = tr.threads()
    execs = {threads[t] for t in act}
    warps = {w for w, _l in execs} if elect else set()
    st.role(tr).groups.append(
        (frozenset() if elect else frozenset(execs), frozenset(warps), tr.loc())
    )
    if mn == _COMMIT:
        stmt = {"op": "event", "ev": "bulk_commit", "loc": tr.loc()}
    else:
        n = i.operands[0]
        if n[0] != "imm":
            tr.fail(i, f"{mn} with a non-constant group count", "error")
        stmt = {"op": "event", "ev": "bulk_wait", "n": n[1], "read": mn.endswith(".read"),
                "loc": tr.loc()}  # fmt: skip
    tr._emit_under(uni, stmt)


def warp_sync(tr, i, mn: str) -> None:
    """bar.warp.sync -1 / elect.sync d|p, -1 (module doc): a `warp_sync` of the role if every
    lane of every warp of the role executes it with the full member mask, else no event."""
    k = WARP_SYNC[mn]
    if k >= len(i.operands):
        return
    m = tr.operand(i, k, 32)
    if isinstance(m, interp.Data) or not E.is_const(m, -1):
        return
    uni, var = tr.split_mask()
    act = tr.active(var)
    if act is not None and len(act) == 32 * tr.nw:
        tr._emit_under(uni, {"op": "event", "ev": "warp_sync", "loc": tr.loc()})


# ------------------------------------------------------------------ finish


def _covers(group, issuer) -> bool:
    """The commit/wait `group` is executed by the bulk store issuer (warp, lane | None)."""
    execs, elected, _loc = group
    w, lane = issuer
    if lane is None:  # the elected lane: every lane of its warp, or the elected one
        return w in elected or all((w, k) in execs for k in range(32))
    return (w, lane) in execs


def _events(stmts):
    for s in stmts:
        if s["op"] == "event":
            yield s
        for k in ("then", "else", "body"):
            yield from _events(s.get(k, []))


def _prune(stmts: list, keep) -> list:
    """stmts without the events `keep` rejects, and without the loops and ifs left empty
    (a loop left with `let`s stays: they may carry values out of it)."""
    out = []
    for s in stmts:
        if s["op"] == "event":
            if keep(s):
                out.append(s)
            continue
        if s["op"] in ("for", "while"):
            body = _prune(s["body"], keep)
            if body:
                out.append({**s, "body": body})
            continue
        if s["op"] == "if":
            t, e = _prune(s["then"], keep), _prune(s["else"], keep)
            if t or e:
                out.append({**s, "then": t, "else": e})
            continue
        out.append(s)
    return out


def _lone_warp_syncs_dropped(stmts: list) -> list:
    """stmts without their `warp_sync`s if no store and no write is left in them: a warp sync
    orders only its role's own stores and writes (module doc, "Pruning")."""
    if any(s["ev"] in _ACCESSES for s in _events(stmts)):
        return stmts
    return _prune(stmts, lambda s: s["ev"] != "warp_sync")


def _overlap(a, b) -> bool:
    return a is None or b is None or (a[0] < b[1] and b[0] < a[1])


def _meets(iv, sources) -> bool:
    """The bytes iv (None: no static bounds) may meet a store source among `sources` that
    no per-input check keeps off them: any source if iv is unbounded, else one with static
    bounds that overlaps it (an unbounded source checks them per input: its `misses`,
    _misses)."""
    if iv is None:
        return bool(sources)
    return any(x is not None and _overlap(iv, x) for x in sources)


def _misses(unbounded: list, misses: dict) -> None:
    """Each bulk store of `unbounded`, whose source has no static bounds: its `misses`
    (kir.md change 19), the runs of the byte spans (lo, hi, what) of its symbol written
    outside the events (`misses`, by symbol: the objects of _check_fixed, the writes under a
    data predicate of every role), which P1-2 checks on every input against the bytes the
    store reads (no field without such bytes)."""
    for s in unbounded:
        runs = _runs(misses.get(s["sym"], []))
        if runs:
            s["misses"] = [
                {"lo": lo, "hi": hi, "what": ", ".join(whats)} for lo, hi, whats in runs
            ]


def _runs(spans: list) -> list:
    """(lo, hi, whats) of the disjoint runs that the byte spans (lo, hi, what) cover."""
    out: list = []
    for lo, hi, what in sorted(spans):
        if out and lo <= out[-1][1]:
            out[-1][1] = max(out[-1][1], hi)
            out[-1][2].add(what)
        else:
            out.append([lo, hi, {what}])
    return [(lo, hi, sorted(whats)) for lo, hi, whats in out]


def _check_fixed(
    st: State, translators: list, found, misses: dict, lmisses: dict
) -> None:
    """The shared bytes written outside the events (st.fixed and the mbarrier objects): in a
    P1-2 pass refused where they may meet a store source (`_meets`: one with static bounds,
    or any if they have none), in a P1-3 pass (the objects P1-3 checks) where they may meet an
    async-proxy access, a store source or a landing (`found`, _Accesses), whose order with
    them P1-3 does not model; else added to `misses` (`lmisses`) for the store sources (the
    landings, P1-3) without static bounds of their symbol, checked per input."""
    objects = {(tr._region(u.sym), u.init, u.loc) for tr in translators for u in tr.barriers
               if u.init is not None}  # fmt: skip
    for sym, off, loc in sorted(objects):  # mbarrier objects (8 bytes; mem.py's arrays)
        st.fixed.append((sym, (off, off + 8), "an mbarrier object", loc, True))
    for sym, iv, what, loc, p13 in st.fixed:
        xs, ls = found.stores.get(sym, []), found.landings.get(sym, [])
        xi = found.stores_iv.get(sym, [])
        p13 = st.p13 and p13
        if st.p12 and _meets(iv, xi):
            raise interp.Unsupported("shared memory", loc, f"P1-2: {what} may overlap a bulk "
                                     "store's shared-memory source (not modeled)")  # fmt: skip
        # (a landing with static bounds that meets them checks them per input: met_landings)
        if p13 and (_meets(iv, xi) or (iv is None and ls)):
            raise interp.Unsupported("shared memory", loc, f"P1-3: {what} may overlap an "
                                     "async-proxy access of shared memory (not modeled)")  # fmt: skip
        if (st.p12 or p13) and None in xs:
            misses.setdefault(sym, []).append((*iv, what))
        if p13 and ls and (None in ls or _meets(iv, ls)):
            lmisses.setdefault(sym, []).append((*iv, what))


def finish(st: State, translators: list) -> tuple:
    """After every role (module doc): the issuers of each role's bulk stores execute each
    of its commit/wait groups; no global store or atomic writes a buffer holding the
    tensormaps bulk stores read; the shared bytes written outside the events and the
    writes under a data predicate are disjoint from every store source with static bounds
    and checked per input against the others (their `misses`, _misses); the writes that
    cannot meet a store source are pruned (P1-2's checks). In a P1-3 pass the same bytes
    and writes, and the reads under a data predicate, must miss every async-proxy access with
    static bounds and are checked per input against the others (the `misses` of the store
    sources and landings without static bounds), and a write, read (proxy.py) or landing stays
    if it may meet an access of the other proxy (_keeps). Returns whether the kernel has bulk
    stores (P1-2 applies) and async-proxy accesses of shared memory (P1-3 applies: a bulk
    store, or a landing that is an async-proxy write)."""
    if st.p12:
        for tr in translators:
            _check_groups(st.role(tr))
    found = _Accesses()
    for tr in translators:
        for s in _events(tr.stmts):
            found.add(s)
    if st.p12:
        _check_tmap_writes(translators, found.bases)
    misses: dict = {}  # symbol -> [(lo, hi, what)]: bytes its unbounded sources must miss
    lmisses: dict = {}  # P1-3: the same for its unbounded landings and those they meet
    _check_fixed(st, translators, found, misses, lmisses)
    for sym, iv, what, loc in st.lane_maybes:
        xs, ls = found.stores.get(sym, []), found.landings.get(sym, [])
        _maybe(st, loc, (sym, iv, what), (xs, ls), (misses, lmisses), True)
    checked = found.unbounded_landings + found.met_landings(lmisses)
    keep = _keeps(st, found, misses, lmisses, frozenset(id(s) for s in checked))
    for tr in translators:
        tr.stmts[:] = _lone_warp_syncs_dropped(_prune(tr.stmts, keep))
    # (after every role's pruning: every role's writes)
    _misses(found.unbounded, misses)
    _misses(checked, lmisses)
    for tr in translators:
        _unbound_slots(tr.stmts, set(tr.k.mem.used_params))
        while _drop_dead_lets(tr.stmts):  # and then the loops and ifs left empty
            tr.stmts[:] = _prune(tr.stmts, lambda s: True)
    return bool(found.stores), bool(found.stores) or bool(found.landings)


class _Accesses:
    """finish's scan of the roles' events: by symbol, the intervals (None: no static bounds)
    of the bulk stores' sources, of the async-proxy landings and of the generic accesses
    (P1-3), the stores and the landings (P1-3) without static bounds and the global buffers of
    the tensormaps the stores read."""

    def __init__(self) -> None:
        self.stores: dict = {}
        self.landings: dict = {}
        self.generic: dict = {}
        self.unbounded: list = []
        self.unbounded_landings: list = []
        self.bounded_landings: list = []  # (symbol, interval, event)
        self.bases: set = set()
        # the stores' and landings' intervals with the induction variables' bounds
        # (_range_iv), for _check_fixed
        self.stores_iv: dict = {}
        self.landings_iv: dict = {}

    def add(self, s: dict) -> None:
        if s["ev"] == "bulk_store":
            sym, iv = s["_p1_2"][:2]
            self.stores.setdefault(sym, []).append(iv)
            self.stores_iv.setdefault(sym, []).append(s.get("_p1_2x", iv))
            if iv is None:  # no static bounds: checked per input (_misses)
                self.unbounded.append(s)
            if "tmap" in s:
                self.bases.add(s["tmap"]["base"])
        elif s["ev"] == "smem_write" and not s["_p1_2"][2]:
            sym, iv, _maybe, _what, proxy_ = s["_p1_2"]
            (self.landings if proxy_ else self.generic).setdefault(sym, []).append(iv)
            if proxy_:
                self.landings_iv.setdefault(sym, []).append(s.get("_p1_2x", iv))
            if proxy_ and iv is None:  # (P1-3: checked per input, _misses)
                self.unbounded_landings.append(s)
            elif proxy_:
                self.bounded_landings.append((sym, iv, s))
        elif s["ev"] == "smem_read" and not s["_p1_3"][2]:
            self.generic.setdefault(s["_p1_3"][0], []).append(s["_p1_3"][1])

    def met_landings(self, spans: dict) -> list:
        """The landings with static bounds that meet a byte span of `spans` (by symbol,
        (lo, hi, what)): checked per input against them as the unbounded ones are (their
        `misses`), not refused (a landing's static interval over a loop may span the
        buffers of every stage)."""
        return [s for sym, iv, s in self.bounded_landings
                if any(_overlap(iv, (lo, hi)) for lo, hi, _w in spans.get(sym, []))]  # fmt: skip


def _check_groups(r) -> None:
    """Every issuer of the role's bulk stores executes each of its commit/wait groups."""
    for g in r.groups:
        for iss in r.issuers:
            if not _covers(g, iss):
                who = f"lane {iss[1]}" if iss[1] is not None else "the elected lane"
                raise interp.Unsupported(
                    "cp.async.bulk", g[2], f"P1-2: a bulk commit or wait group that the bulk "
                    f"store issuer ({who} of warp {iss[0]}) does not execute")  # fmt: skip


def _check_tmap_writes(translators: list, bases: set) -> None:
    """No global store or atomic writes a buffer holding the tensormaps bulk stores read (a
    tensormap write is a tmap_write only)."""
    for tr in translators:
        for s in _events(tr.stmts):
            if s["ev"] in ("gstore", "gatomic") and s["tensor"] in bases:
                why = (
                    f"P1-2: a global write into {s['tensor']}, which holds the "
                    "tensormaps of bulk stores (not modeled)"
                )
                raise interp.Unsupported(s["ev"], s["loc"], why)


def _keeps(
    st: State, found, misses: dict, lmisses: dict, checked: frozenset = frozenset()
):
    """finish's pruning predicate (module doc, "Pruning"; proxy.py): a store, a group or a
    fence stays; an smem_read stays if it may meet an async-proxy landing (a read conflicts
    only with a write); a write if it may meet a store source (P1-2) or, in a P1-3 pass, a
    generic write an async-proxy access, a landing a generic access, and a landing whose
    `misses` are checked (`checked`, ids). A read or write under a data predicate is no
    event: refused where it may meet such an access with static bounds (`_meets`), else
    added to the `misses` (`lmisses`) of the unbounded ones it may meet (_maybe). The
    landings get their slots (_slot_of)."""

    def keep(s) -> bool:
        s.pop("_p1_2x", None)
        if "_slot" in s:
            _slot_of(s, s.pop("_slot"))
        if s["ev"] == "smem_read":  # (proxy.py)
            sym, iv, maybe, what = s.pop("_p1_3")
            ls = found.landings.get(sym, [])
            if maybe:
                return _maybe(
                    st, s["loc"], (sym, iv, what), ([], ls), (misses, lmisses)
                )
            return any(_overlap(iv, x) for x in ls)
        info = s.pop("_p1_2", None)
        if info is None or s["ev"] != "smem_write":
            return True
        sym, iv, maybe, what, proxy_ = info
        xs, ls = found.stores.get(sym, []), found.landings.get(sym, [])
        if maybe:  # (a landing is never under a data predicate)
            return _maybe(
                st, s["loc"], (sym, iv, what), (xs, ls), (misses, lmisses), True
            )
        if id(s) in checked:  # (its misses: checked per input)
            return True
        ys = found.generic.get(sym, []) if proxy_ else xs + ls
        return (st.p12 and any(_overlap(iv, x) for x in xs)) or (
            st.p13 and any(_overlap(iv, y) for y in ys)
        )

    return keep


def _maybe(
    st: State, loc, access: tuple, asyncs: tuple, out: tuple, write: bool = False
) -> bool:
    """A `write` or read `access` (symbol, interval, what) under a data predicate, no event,
    with the store sources and landings of its symbol (`asyncs`; a read meets only landings):
    refused where it may meet a store source (P1-2) or an async-proxy access (P1-3) with
    static bounds, else a run of the `misses` of the store sources (`out[0]`) and landings
    (`out[1]`, P1-3) without them (_misses). Returns False (pruned)."""
    sym, iv, what = access
    xs, ls = asyncs
    if st.p12 and _meets(iv, xs):
        raise interp.Unsupported(what, loc, "P1-2: a shared-memory write under a predicate "
                                 "that depends on data may overlap a bulk store source")  # fmt: skip
    if st.p13 and _meets(iv, xs + ls):
        which = "write under a predicate that depends on data may overlap an async-proxy access"
        if not write:
            which = "read under a predicate that depends on data may overlap an async-proxy write"
        raise interp.Unsupported(what, loc, f"P1-3: a shared-memory {which}")
    if iv is None:  # (no source or access of its symbol: nothing to check)
        return False
    run = (*iv, f"{what} under a data predicate")
    if (st.p12 or st.p13) and None in xs:
        out[0].setdefault(sym, []).append(run)
    if st.p13 and None in ls:
        out[1].setdefault(sym, []).append(run)
    return False


def _unbound_slots(stmts: list, bound: set) -> None:
    """A landing whose mbarrier slot's `idx` reads a variable not bound before it (in place;
    kir.py's scopes: `bound` holds the params and the variables of the enclosing `for`s, a
    `let` binds to the end of its statement list): its load computes the index after the
    landing (`_slot_of`). If only `let`s and `gload`s follow it up to the `let`s that bind
    those variables, it moves right after them (`_past_lets`: no other event crosses it, and
    its load still follows it with only `gload`s between, kir.md change 15). Otherwise it
    loses its slot (`bar`, `idx`, `leader`) and names none, as one whose load names none."""
    bound = set(bound)
    i = 0
    while i < len(stmts):
        s = stmts[i]
        if s["op"] == "let":
            bound.add(s["var"])
        elif s["op"] == "event":
            if s["ev"] == "smem_write" and "idx" in s and not _vars(s["idx"]) <= bound:
                j = _past_lets(stmts, i, bound, _vars(s["idx"]))
                if j is not None:
                    stmts.insert(j, stmts.pop(i))
                    continue  # stmts[i] is now the statement after it
                for k in ("bar", "idx", "leader"):
                    s.pop(k, None)
        elif s["op"] == "for":
            _unbound_slots(s["body"], bound | {s["var"]})
        else:
            for k in ("then", "else", "body"):
                if k in s:
                    _unbound_slots(s[k], bound)
        i += 1


def _past_lets(stmts: list, i: int, bound: set, need: set) -> int | None:
    """Where the landing stmts[i] moves to in `stmts` once it is taken out (_unbound_slots):
    right after the `let` that binds the last of `need` with `bound`, if only `let`s and
    `gload`s lie between; None if another statement comes first."""
    have = set(bound)
    for j in range(i + 1, len(stmts)):
        t = stmts[j]
        if t["op"] == "let":
            have.add(t["var"])
            if need <= have:
                return j
        elif not (t["op"] == "event" and t["ev"] == "gload"):
            return None
    return None


def _drop_dead_lets(stmts: list) -> bool:
    """Drop the `let`s of variables nothing reads, transitively (in place); whether it
    dropped one (a loop or if may be left empty: `_prune` drops it). The P1 specs
    read only events, so a dead `let` matters only where it can fail on its own: a load
    (P0-1's concern). A part of a role this pass splits off binds the per-lane values of
    lane-only loads (interp.scalarize), which data uses only, and those loads would make
    their tensors metadata, whose contents the dump records only where P0 needs them."""
    reads: dict = {}  # let variable -> the variables its expressions read
    roots: set = set()

    def walk(ss: list) -> None:
        for s in ss:
            if s["op"] == "let":
                reads.setdefault(s["var"], set()).update(_vars(s["expr"]))
                continue
            for k, v in s.items():
                if k in ("then", "else", "body"):
                    walk(v)
                else:
                    roots.update(_vars(v))

    walk(stmts)
    live, todo = set(), list(roots)
    while todo:
        v = todo.pop()
        if v not in live:
            live.add(v)
            todo.extend(reads.get(v, ()))

    def cut(ss: list) -> list:
        out = []
        for s in ss:
            if s["op"] == "let" and s["var"] not in live:
                continue
            for k in ("then", "else", "body"):
                if k in s:
                    s[k] = cut(s[k])
            out.append(s)
        return out

    stmts[:] = cut(stmts)
    return bool(reads.keys() - live)


def _vars(x) -> set:
    """The variable names a KIR JSON value reads."""
    out, stack = set(), [x]
    while stack:
        y = stack.pop()
        if isinstance(y, dict):
            if y.get("e") == "var":
                out.add(y["name"])
            stack.extend(y.values())
        elif isinstance(y, list):
            stack.extend(y)
    return out
