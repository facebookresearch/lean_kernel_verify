# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Shared-memory exchanges within a role (frontend_ptx.md, "Exchanges").

TLX and Triton move integer values between the threads of one role through shared
memory: a layout conversion stores each thread's registers and loads them back in other
threads after a barrier, a reduction or a scan across warps stores each warp's partial
result, and a scalar that one thread computed (an atomic's result) is broadcast. Without
a model of those bytes such a value is data, and a variant whose addresses, branches or
predicates read it is refused. In the translation of such a variant (translate.py: a
variant refused because a data value reaches a root is translated again with
`Kernel.exchanges`), the shared-memory stores and loads of each role are followed thread
by thread (State, one per role translation):

* a `st.shared` of b/u/s 8- to 64-bit elements, scalar or vector, records for every
  thread of the role that surely runs it (its mask a constant there) at an address that
  is a constant offset of a shared symbol there, each element's value in that thread (an
  expression without thread variables) and the thread. Two threads that store one
  element since the last barrier of the role must store the same value (the same
  operands of one chain of add, mul, and, or, xor, min or max, in any order and
  grouping, through the role's `let`s: a shuffle reduction's lanes), else the element is
  unknown. A thread that may run it, a data value, and every other write of shared
  memory by the role (stmatrix, atomics, a generic store, the asynchronous and remote
  writes, a store under a data predicate) make the bytes they may touch unknown: exactly
  those of each thread where its offset is a constant per thread (a stmatrix's rows: its
  first 8, 16 or 32 lanes' addresses, written by its warp), else every byte its offsets'
  bounds allow, which a synchronous write is assumed (a KIR assume) to keep off the
  bytes read since the last barrier;
* a `cp.async` of integer tensor elements by every thread that may run it, to a constant
  offset per thread, writes each element's `load(T, [index])` (0 under ignore-src) when
  it lands: at the latest at the thread's `cp.async.wait_group` (`wait_all`) covering its
  group (cp_async, cp_async_sync); until then its bytes are unknown and every write of
  them races it (State._in_flight); any other `cp.async` into the CTA with a footprint is
  in flight the same way, landing as its threads' write of unknown values over its
  footprint (_copy_in_flight), so the role's own exchanges follow it;
* a `bar.sync` / `barrier.sync` (with a reduction too) with a constant id that every
  thread of the role runs, without a thread count or with the role's (before a split by
  warps) or the CTA's thread count, is a barrier of the role: it orders every write of
  the role before it before every access after it (PTX ISA, the memory consistency
  model: bar.sync synchronizes the threads that take part), provided (check) that its id
  is used nowhere in the kernel with an arrive, as a reduction where it is a sync (or the
  reverse), with another count or with an id that is no constant, and, with the role's
  count, by no other role: else an instance could complete without all of the role's
  threads (P0-6's convergence does not give which threads take part);
* a weak `ld.shared` of b/u/s 8- to 64-bit elements at a constant offset per thread reads, in
  every thread that may run it, the elements recorded over each of its elements' bytes
  (one of its width, a part of a wider one or narrower ones in a row, little-endian),
  written by that thread or before a barrier of the role: then its destination holds
  the recorded value in each thread (one expression if all threads read the same, else a
  table over the lanes or threads, as a shuffle's result), else it is data as before;
  an `ldmatrix .m8n8.x{1,2,4}.shared.b16` (not `.trans`) reads in each lane, for each
  matrix j, the 32-bit word 4 (l % 4) bytes into the 16-byte row that lane 8j + l / 4 of
  its warp addresses (PTX ISA: lane l holds elements 2 (l % 4) and 2 (l % 4) + 1 of row
  l / 4), the same way, when every lane of each warp runs it or none does (an .aligned
  instruction) and every such row address is a constant 16-byte-aligned offset per thread
  (load_matrix);
* a write of an element that another thread read since the last barrier (a
  write-after-read race: the read may see the new value) refuses the variant;
* a uniform `if` (and a warp-specialize worker's gated region) runs each arm on its own
  copy and keeps what both arms agree on, the other elements unknown; a loop body
  starts with every element unknown, its writes before its first barrier must not race
  the accesses after its last barrier (the previous trip's) unless all of them are one
  thread's, else the variant is refused (a write after the last barrier only where the
  body reads its bytes with a value, and not a read an assume keeps the write off), and
  after the loop every element is unknown and the bytes the body wrote are unordered
  until a barrier. A value naming a binding whose scope ends is unknown after it. Only a
  read the exchanges give a value is recorded for these races (note);
* an _inert trial (a branch tried as one path) runs its arms' shared writes unfollowed:
  after it they make the bytes they may touch unknown (trial_writes);
* Replays: a role split by warps (translate.split_role) translates each part from the
  top without the other parts' threads. The translation of the whole role leaves a Split
  (its logged loads, its elements at the split point); a part's load that is the same run
  as a logged one gets its values (_replay), and at the split point the part takes over
  the elements it does not know (seed), written by threads outside it until a barrier of
  the role or CTA orders them. check orders the other parts' writes of those bytes
  (_before_split).

After all roles (check): the bytes a role read through an exchange must miss every
shared write of every other role (no barrier of the reader orders those) but one that a
fork barrier of the warp-specialize dispatch orders before the role's latest store of
those bytes (the one the read sees, which overwrites it) or after the read
(Translator.forks: each one an instance of every thread of the CTA, the same count in
every role, cfg.py), the role's own asynchronous and remote writes (but its cp.async
copies, which it follows), and the mbarrier arrays; else the variant is refused.
Where only such writes whose offsets are no constant per thread may meet them (their
bounds or "dyn" footprint does: a TMA ring's landings, an offset strength-reduced through
a loop or from a parameter), the kernel is translated again once with each of those
writes under a KIR assume (per thread) that it misses the bytes (Kernel.xchg_protect,
Protect); a write at constant offsets meets them or not, and is refused where it does. The barriers order the role's own threads only if they
are convergent, which P0-6 decides.

Relays. A role split by warps (a P1 translation splits one whose wait, arrive or commit
only some warps issue; tmem.py `issued`) is translated part by part, each with its own
State, so a value one part stores and another reads after a barrier of the role (a
last-arriver ticket thread 0 broadcasts) is data in the reading part. Where a part reads
an element that its own threads did not write since its barrier before its last one, its
last barrier a sync of the role's threads (State.fence) that every thread of the part ran,
the translation of the variant refused for data is translated again (translate.py,
policy `xchg_relays`) with that element relayed: its key (relay_key) is the role, the
element and that barrier's PTX line, id and count; at that barrier every part whose
threads wrote the element since their barrier before, all one known value, emits the
KIR `rput` of it (KIR change 18) in the slot of the barrier's instance, and the reading
part emits the `rget` of the slot of its own arrival there. The slot of an instance is the
part's count of its arrivals at the barrier's id and count (`counters`: a register every
loop carries): where every use of the id in the kernel is a sync with the role's thread
count by the role's threads and orders them (check: _barrier_shared, _clean), an
instance completes only when every thread of the role arrived, each thread once, so a
thread's k-th arrival is in the k-th instance; a part that arrives at another instance
there (one more arrival on its way, an instance it skips) reads a slot no part put,
which Lean takes as a limit where the read value is used (an unwritten slot), never a
value. The put follows the putter's write: no write of its part may touch the element
before its next barrier (State.relay_open: a race), and the reading part wrote none of
the element's bytes since its barrier before its last one (_relay_load), so its earlier
writes precede an arrival at a barrier of the role that the putter passed before its
write (a part reaches a barrier's next instance only when every other part reached it),
and its later ones in that interval race its own threads' reads (State._war). check
refuses a relay whose element meets a write of another role or another part from the
fork barrier before the putter's write on (as an exchange's), or an mbarrier array. A
part that reads, once and outside loops, the bytes it put itself after that barrier
(its own exchange) is ordered with the synchronous writes of a part that relays them
there once, outside loops and conditions (_aligned).
"""

import re
from dataclasses import dataclass, field

from . import expr as E, ops, regions as R
from .interp import (
    _has_elect,
    _reg_width,
    access_bytes,
    Data,
    shared_write,
    Unsupported,
)
from .mem import _reg_type, peel

_TYPE = re.compile(r"([bsu])(8|16|32|64)")
_STORED = re.compile(r"([bsuf])(8|16|32|64)")  # st.shared: floats are data elements
_BARRIERS = ("bar.sync", "barrier.sync", "barrier.sync.aligned")
_ARRIVES = ("bar.arrive", "barrier.arrive", "barrier.arrive.aligned")
_REDUCING = ("bar.red.", "barrier.red.")
# The operators whose operands an equality of two stored values may reorder (_chain).
_AC = frozenset(("add", "mul", "and", "or", "xor", "smin", "smax", "umin", "umax"))
FENCED = frozenset()  # Entry.writers of an element written before the last barrier


@dataclass(frozen=True)
class Entry:
    """An element of shared memory: its width, its value (None: unknown) and the threads
    (Translator.threads() indices) that wrote it since the role's last barrier (FENCED:
    none; None: not known)."""

    bits: int
    value: tuple | None
    writers: frozenset | None


class Race(Exception):
    """A write of a byte another thread of the role read, or wrote, since the role's last
    barrier: refused where it matters (store, clobber, Translator.run_loop)."""

    def __init__(self, region: str, byte: int, what: str):
        super().__init__(region, byte, what)
        self.region, self.byte, self.what = region, byte, what

    def why(self) -> str:
        return (f"a shared write of byte {self.byte} of {self.region} may race {self.what} "
                "by another thread of the role (exchanges)")  # fmt: skip


def _overlaps(k: int, bits: int, lo, hi) -> bool:
    return lo is None or (k < hi and k + bits // 8 > lo)


@dataclass
class State:
    """What a role's translation knows of its shared memory (module doc)."""

    # region -> {byte: Entry}: the element starting at that byte
    elems: dict = field(default_factory=dict)
    # {(region or None (every region), lo, hi)}: bytes an unknown write may have touched
    # since the last barrier (lo, hi None: the whole region)
    taints: set = field(default_factory=set)
    # region -> {byte: (bits, threads)}: the elements read since the last barrier
    reads: dict = field(default_factory=dict)
    # name -> {(region, byte)}: the elements whose value names that variable
    named: dict = field(default_factory=dict)
    # per open loop body: [{(region, lo, hi): threads (None: not known)} of its writes
    # before its first barrier, whether no barrier passed yet], its writes
    # {(region, lo, hi)} and its reads {(region, byte, bits)}
    heads: list = field(default_factory=list)
    bodies: list = field(default_factory=list)
    body_reads: list = field(default_factory=list)
    last_body: tuple = ((), ())  # (writes, reads) of the loop body translated last
    # (region, byte, nbytes, store epoch, read epoch) of every element read with a known
    # value (check); epochs: the role's fork barriers (Translator.forks) before the
    # latest store of its bytes (stored), before the read
    used: set[tuple] = field(default_factory=set)
    # {(footprint, asynchronous or remote (True; "others": a cp.async whose landing this
    # role follows, cp_async, unordered for the other roles only), runs a KIR assume keeps
    # it off, the instruction, whether a KIR assume can keep it off bytes, the fork
    # barriers before it)} of the role's shared writes (check); footprints as
    # Translator._footprint's
    writes: set[tuple] = field(default_factory=set)
    # {(id or None, thread count or None (the CTA's), kind, ow0, onw)} of every CTA barrier
    # the role uses (kind: sync, red or arrive; ow0, onw: the role before a split)
    uses: set[tuple] = field(default_factory=set)
    # {(id, count, kind)} of the barriers that ordered its threads (State.barrier)
    fences: set[tuple] = field(default_factory=set)
    # (first warp, warps) of the role's translation (a part of a role split by warps too)
    who: tuple = ()
    # (region, byte) -> the fork barriers before the role's latest st.shared of it (after
    # an If: the least of its arms')
    stored: dict = field(default_factory=dict)
    # the role's cp.async copies of tensor elements not known to have landed: [group (None:
    # not committed yet), region, byte, bits, thread, value (None: lands an unknown
    # value)] (cp_async, cp_async_sync), and the cp.async groups it committed
    pending: list = field(default_factory=list)
    committed: int = 0
    # site (_site) -> how many times the role ran a shared write (wcount) or an ld.shared
    # (lcount) there: 1, or 2 for more than once or in a loop body; for a write site, the
    # threads (absolute: 32 * first warp + index) that may have run it and the
    # translation's step (Translator.xs_step) of its first run (Replays)
    wcount: dict = field(default_factory=dict)
    lcount: dict = field(default_factory=dict)
    wthreads: dict = field(default_factory=dict)
    wfirst: dict = field(default_factory=dict)
    # (region, byte, bytes) -> origin (who, step, (wcount, wfirst, wthreads)) of each
    # element read through a load of the role before a split by warps (Replays): the
    # role that read it, the step of the read, and that role's write counts at the split
    replays: dict = field(default_factory=dict)
    # (region, byte) -> origin of each element taken over from the whole role at the
    # point where it was split by warps (seed), until the role writes it
    seeded: dict = field(default_factory=dict)
    # Relays (module doc): (PTX line, id, count) of the barrier that ordered the role's
    # threads last (None: not known, after a loop or an If whose arms differ); the
    # elements it put as relay slots at it, which no write of the role may touch before
    # its next barrier ((region, lo, hi)); the relay slots it put (relay_key -> the fork
    # barriers before its latest st.shared of the element); the elements it read through
    # a relay ((region, byte, nbytes, fork barriers before the read, relay_key, whether
    # _aligned may rely on it)); why a write it did not follow may touch an element it put
    # (check refuses)
    fence: tuple | None = None
    relay_open: set[tuple] = field(default_factory=set)
    put: dict[tuple, int] = field(default_factory=dict)
    relayed: set[tuple] = field(default_factory=set)
    broken: str = ""
    # Parts of a role split by warps (module doc, "Relays"): (first warp, warps) of the
    # role before the split; the bytes the part wrote between its last two barriers
    # ({(region, lo, hi)}, region or lo None: any); the ids of its barriers that did not
    # order its threads (None: an id that is no constant)
    role: tuple = ()
    prev: frozenset[tuple] = frozenset()
    unfenced: set[int | None] = field(default_factory=set)

    def copy(self) -> "State":
        return State(
            {r: dict(d) for r, d in self.elems.items()},
            set(self.taints),
            {r: dict(d) for r, d in self.reads.items()},
            {n: set(k) for n, k in self.named.items()},
            [[dict(h), o] for h, o in self.heads],
            [set(b) for b in self.bodies],
            [set(b) for b in self.body_reads],
            self.last_body,
            set(self.used),
            set(self.writes),
            set(self.uses),
            set(self.fences),
            self.who,
            dict(self.stored),
            [list(x) for x in self.pending],
            self.committed,
            dict(self.wcount),
            dict(self.lcount),
            dict(self.wthreads),
            dict(self.wfirst),
            dict(self.replays),
            dict(self.seeded),
            self.fence,
            set(self.relay_open),
            dict(self.put),
            set(self.relayed),
            self.broken,
            self.role,
            self.prev,
            set(self.unfenced),
        )

    def ran(self, counts: dict, site: str) -> int:
        """Count one run of the instruction at `site` in `counts` (wcount, lcount): 2 in a
        loop body (it may run again); the count."""
        n = counts[site] = 2 if self.heads else min(counts.get(site, 0) + 1, 2)
        return n

    def wrote(self, site: str, threads, step: int) -> None:
        """A shared write at `site` that the threads `threads` (absolute) may run, at the
        translation's step `step`."""
        self.ran(self.wcount, site)
        self.wthreads[site] = self.wthreads.get(site, frozenset()) | frozenset(threads)
        self.wfirst.setdefault(site, step)

    # ------------------------------------------------------------- writes
    def write(self, region: str, b: int, bits: int, t: int, v, same) -> None:
        """Thread t writes the element [b, b + bits / 8) of region with value v (None:
        not known); `same(x, y)`: two stored values are equal (_same)."""
        nb = bits // 8
        me = frozenset((t,))
        self._noted(region, b, b + nb)
        self._war(region, b, b + nb, me)
        self._track(region, b, b + nb, me)
        self._unseed(region, b, b + nb)
        els = self.elems.setdefault(region, {})
        old = els.get(b)
        racing = self._tainted(region, b, b + nb) or self._in_flight(region, b, b + nb)
        for k in [k for k in range(b - 7, b + nb) if k != b and k in els
                  and k + els[k].bits // 8 > b]:  # fmt: skip
            e = els.pop(k)  # an element of another shape: overwritten, or raced
            racing = racing or e.writers is None or bool(e.writers - me)
        if old is not None and old.bits != bits:
            racing = racing or old.writers is None or bool(old.writers - me)
            old = None
        if racing:
            els[b] = Entry(bits, None, None)
        elif old is None or old.writers == FENCED or old.writers == me:
            self._set(region, b, Entry(bits, v, me))
        elif old.writers is None or v is None or old.value is None:
            els[b] = Entry(
                bits, None, None if old.writers is None else old.writers | me
            )
        elif same(old.value, v):
            els[b] = Entry(bits, old.value, old.writers | me)
        else:
            els[b] = Entry(bits, None, old.writers | me)

    def read_runs(self, fp) -> list:
        """[lo, hi) runs of the bytes read since the last barrier that footprint fp (a
        region's bounds or "dyn") may touch."""
        region, lo, hi = (fp[1], None, None) if fp[0] == "dyn" else fp
        got = sorted((k, k + bits // 8) for k, (bits, _r) in self.reads.get(region, {}).items()
                     if _overlaps(k, bits, lo, hi))  # fmt: skip
        runs: list = []
        for a, b in got:
            if runs and a <= runs[-1][1]:
                runs[-1][1] = max(runs[-1][1], b)
            else:
                runs.append([a, b])
        return runs

    def taint(self, fp, war: bool = True, misses: tuple = ()) -> None:
        """An unknown write of the bytes of footprint fp (Translator._footprint: None any
        byte, ("dyn", region, ...) any of its region, () none, (region, lo, hi)); `war`:
        a read of them since the last barrier is a race (else the caller assumed the write
        misses those: the runs `misses`)."""
        if fp == ():
            return
        if fp is None or fp[0] == "dyn":
            region, lo, hi = (None if fp is None else fp[1]), None, None
        else:
            region, lo, hi = fp
        for r in list(self.reads) if region is None else [region]:
            for k, (bits, _readers) in self.reads.get(r, {}).items():
                if war and _overlaps(k, bits, lo, hi):
                    raise Race(r, k, "a read")
        self._noted(region, lo, hi)
        self._track(region, lo, hi, None, misses)
        self._in_flight(region, lo, hi)
        self._unseed(region, lo, hi)
        for r in list(self.elems) if region is None else [region]:
            els = self.elems.get(r, {})
            for k in [k for k, e in els.items() if _overlaps(k, e.bits, lo, hi)]:
                del els[k]
        self.taints.add((region, lo, hi))

    def taint_bytes(self, region: str, lo: int, hi: int, writers: frozenset) -> None:
        """An unknown write of bytes [lo, hi) of region by `writers`, ordered before their
        own later accesses and after their own earlier ones."""
        self._noted(region, lo, hi)
        self._war(region, lo, hi, writers)
        self._track(region, lo, hi, writers)
        self._in_flight(region, lo, hi)
        self._unseed(region, lo, hi)
        els = self.elems.get(region, {})
        for k in [k for k, e in els.items() if _overlaps(k, e.bits, lo, hi)]:
            del els[k]
        self.taints.add((region, lo, hi))

    def _in_flight(self, region, lo, hi) -> bool:
        """Whether a copy that may not have landed covers bytes [lo, hi) of region (None:
        every region; lo, hi None: all of it): a write of them races it (the copy may land
        before or after), so the write's value is unknown, and so is the copy's when it
        lands (its value dropped)."""
        hit = False
        for x in self.pending:
            if (region is None or x[1] == region) and _overlaps(x[2], x[3], lo, hi):
                x[5], hit = None, True
        return hit

    def poison(self) -> None:
        """Every copy that may not have landed lands an unknown value (State.unknown, a
        loop body)."""
        for x in self.pending:
            x[5] = None

    def _unseed(self, region, lo, hi) -> None:
        """The role writes bytes [lo, hi) of region (None: every region; lo None: every
        byte): the elements there are no longer the ones taken over (seed)."""
        if self.seeded:
            self.seeded = {(r, k): o for (r, k), o in self.seeded.items()
                           if not ((region is None or r == region)
                                   and (lo is None or (k < hi and lo < k + 8)))}  # fmt: skip

    def _set(self, region: str, b: int, e: Entry) -> None:
        self.elems.setdefault(region, {})[b] = e
        for n in E.free_vars(e.value) if e.value is not None else ():
            if not n.startswith("%"):
                self.named.setdefault(n, set()).add((region, b))

    def _tainted(self, region: str, lo: int, hi: int) -> bool:
        return any((r is None or r == region) and (a is None or (a < hi and lo < z))
                   for r, a, z in self.taints)  # fmt: skip

    def _noted(self, region, lo, hi) -> None:
        """A write of bytes [lo, hi) of region (None: any) after the role put them as a relay
        slot at its last barrier: another part of the role may read them in that barrier's
        instance (a race)."""
        for r, a, z in sorted(self.relay_open, key=repr):
            if (region is None or region == r) and (lo is None or (lo < z and a < hi)):
                raise Race(r, a, "a relay of it to another part of the role")

    def _war(self, region: str, lo: int, hi: int, writers: frozenset) -> None:
        for k, (bits, readers) in self.reads.get(region, {}).items():
            if _overlaps(k, bits, lo, hi) and readers - writers:
                raise Race(region, k, "a read")

    def _track(self, region, lo, hi, threads, misses: tuple = ()) -> None:
        """A write for the open loop bodies (heads: until their first barrier); `misses`:
        the runs [lo, hi) of bytes a KIR assume keeps it off (clobber)."""
        for h, open_ in self.heads:
            if open_:
                key = (region, lo, hi, misses)
                old = h.get(key, FENCED)
                h[key] = None if threads is None or old is None else old | threads
        for body in self.bodies:
            body.add((region, lo, hi))

    # ------------------------------------------------------------- order
    def barrier(self) -> None:
        """A barrier of the role: every write before it is ordered before what follows."""
        self.prev = frozenset(
            {(r, k, k + e.bits // 8) for r, els in self.elems.items()
             for k, e in els.items() if e.writers != FENCED} | self.taints
        )  # fmt: skip
        for els in self.elems.values():
            for k, e in els.items():
                if e.writers != FENCED:
                    els[k] = Entry(e.bits, e.value, FENCED)
        self.taints.clear()
        self.reads.clear()
        self.relay_open.clear()
        for h in self.heads:
            h[1] = False

    def unknown(self) -> None:
        """Every element unknown and unordered (after a loop, a spin region)."""
        for els in self.elems.values():
            for k, e in els.items():
                els[k] = Entry(e.bits, None, None)
        self.named.clear()
        self.poison()

    def havoc(self, forks: range) -> None:
        """A write of any byte the exchanges did not follow (an _inert trial's), made while
        the role's fork barrier count (Translator.forks) is one of `forks`: for check, one
        write at each (a fork barrier orders it with another role's exchange only if it
        does so at every count it may have been made at)."""
        self.unknown()
        self.taints.add((None, None, None))
        for fork in forks:
            self.writes.add(
                (None, False, (), "a write in a branch on data", False, fork)
            )
        if self.relay_open:
            self.broken = "a write in a branch on data after a relay put"

    def forget(self, names) -> None:
        """The bindings `names` go out of scope: the values naming them are unknown."""
        for n in names:
            for region, b in self.named.pop(n, ()):
                e = self.elems.get(region, {}).get(b)
                if e is not None and e.value is not None and n in E.free_vars(e.value):
                    self.elems[region][b] = Entry(e.bits, None, e.writers)

    def note(self, region: str, b: int, bits: int, t: int) -> None:
        """Thread t reads the element at b, a value the exchanges give (load): a later
        write of it by another thread before a barrier races the read."""
        reads = self.reads.setdefault(region, {})
        rb, readers = reads.get(b, (bits, FENCED))
        reads[b] = (max(rb, bits), readers | {t})
        for body in self.body_reads:
            body.add((region, b, bits))

    def read(self, region: str, b: int, bits: int, t: int):
        """The value thread t reads from the element at b, or None (not recorded: note,
        once every thread's value is known; a read whose value is data gives the
        exchanges nothing a write could make wrong)."""
        els = self.elems.get(region, {})
        e = els.get(b)
        if e is not None and e.bits == bits:
            return _seen(e, t)
        for k in range(b - 7, b + 1):  # the read inside one wider element
            e = els.get(k)
            if e is not None and k + e.bits // 8 >= b + bits // 8:
                v = _seen(e, t)
                if v is None or (k, e.bits) == (b, bits):
                    return v
                return E.trunc(E.bin("lshr", v, E.const(8 * (b - k), e.bits)), bits)
        out, off = None, b  # the read over narrower elements (little-endian)
        while off < b + bits // 8:
            e = els.get(off)
            v = None if e is None or off + e.bits // 8 > b + bits // 8 else _seen(e, t)
            if v is None:
                return None
            part = E.bin("shl", E.ext(v, bits, False), E.const(8 * (off - b), bits))
            out = part if out is None else E.bin("or", out, part)
            off += e.bits // 8
        return out

    # ------------------------------------------------------------- regions
    @staticmethod
    def merged(a: "State", b: "State") -> "State":
        """The state after an If whose arms left a and b (each from a copy of the state
        before it): an element both agree on stays, any other is unknown, with the writers
        of both."""
        self = State()  # (sorted: the first race found, its message, is one)
        for r in sorted(set(a.elems) | set(b.elems)):
            ea, eb = a.elems.get(r, {}), b.elems.get(r, {})
            out = self.elems[r] = {}
            for k in sorted(set(ea) | set(eb)):
                x, y = ea.get(k), eb.get(k)
                if x == y:
                    out[k] = x
                    continue
                wx = FENCED if x is None else x.writers
                wy = FENCED if y is None else y.writers
                w = None if wx is None or wy is None else wx | wy
                out[k] = Entry((x or y).bits, None, w)
        self.taints = a.taints | b.taints
        self.reads = {}
        for r in sorted(set(a.reads) | set(b.reads)):
            ra, rb = a.reads.get(r, {}), b.reads.get(r, {})
            out = self.reads[r] = {}
            for k in sorted(set(ra) | set(rb)):
                ba, ta = ra.get(k, (0, FENCED))
                bb, tb = rb.get(k, (0, FENCED))
                out[k] = (max(ba, bb), ta | tb)
        self.named = {}
        for r, els in self.elems.items():
            for k, e in els.items():
                if e.value is not None:
                    self._set(r, k, e)
        self.heads = [_merge_heads(x, y) for x, y in zip(a.heads, b.heads)]
        self.bodies = [x | y for x, y in zip(a.bodies, b.bodies)]
        self.body_reads = [x | y for x, y in zip(a.body_reads, b.body_reads)]
        self.used = a.used | b.used
        self.writes = a.writes | b.writes
        self.uses = a.uses | b.uses
        self.fences = a.fences | b.fences
        self.who = a.who
        self.stored = {k: min(a.stored.get(k, v), v) for k, v in b.stored.items()}
        self.stored.update((k, v) for k, v in a.stored.items() if k not in b.stored)
        self.last_body = a.last_body
        # the copies either arm leaves in flight, with their values where both agree (the
        # arms committed the same groups), else unknown: one an arm has not committed yet
        # stays so (a later commit_group commits it), one it committed is of a committed
        # group no wait_group but `wait_group 0` places (-2), one of no known group stays
        # so (-1: only wait_all covers it)
        both = a.committed == b.committed
        self.committed = max(a.committed, b.committed)

        def lost(x: list) -> list:
            return [x[0] if x[0] is None or x[0] == -1 else -2, *x[1:5], None]

        self.pending = [
            list(x) if both and x in b.pending else lost(x) for x in a.pending
        ]
        self.pending += [lost(x) for x in b.pending if not (both and x in a.pending)]
        for mine, x, y in (
            (self.wcount, a.wcount, b.wcount),
            (self.lcount, a.lcount, b.lcount),
        ):
            mine.update({s: max(x.get(s, 0), y.get(s, 0)) for s in set(x) | set(y)})
        self.wthreads = {s: a.wthreads.get(s, frozenset()) | b.wthreads.get(s, frozenset())
                         for s in set(a.wthreads) | set(b.wthreads)}  # fmt: skip
        self.wfirst = {s: min(a.wfirst.get(s, n), n) for s, n in b.wfirst.items()}
        self.wfirst.update((s, n) for s, n in a.wfirst.items() if s not in b.wfirst)
        self.replays = {**b.replays, **a.replays}
        self.seeded = {k: o for k, o in a.seeded.items() if b.seeded.get(k) == o}
        self.fence = a.fence if a.fence == b.fence else None
        self.role, self.prev = a.role, a.prev | b.prev
        self.unfenced = a.unfenced | b.unfenced
        self.relay_open = a.relay_open | b.relay_open
        self.put = {k: min(a.put.get(k, v), v) for k, v in b.put.items()}
        self.put.update((k, v) for k, v in a.put.items() if k not in b.put)
        self.relayed = a.relayed | b.relayed
        self.broken = a.broken or b.broken
        return self

    def enter_body(self) -> None:
        """A loop body starts: values from before it or from the previous trip are not
        known (the body may overwrite them on a later trip)."""
        for els in self.elems.values():
            for k, e in els.items():
                els[k] = Entry(e.bits, None, e.writers)
        self.named.clear()
        self.poison()  # (a copy that lands on one trip only gives no value)
        self.heads.append([{}, True])
        self.bodies.append(set())
        self.body_reads.append(set())
        self.fence = (
            None  # (the previous trip's last barrier, or the one before the loop)
        )

    def leave_body(self) -> None:
        """The end of one translation of a loop body: its writes before its first barrier
        (the next trip's) must not race the reads and writes after its last barrier (Race
        otherwise)."""
        (head, _), body, reads = (
            self.heads.pop(),
            self.bodies.pop(),
            self.body_reads.pop(),
        )
        # a copy in flight at the end of a trip lands during the next one (at the latest
        # at the issuing thread's covering wait): a read of its bytes there may see it land
        # or not (the body was translated with no copy in flight at its start); a write of
        # them there may race it, a value no read of the body takes (after the loop every
        # element is unknown: after_loop)
        for x in self.pending:
            for region, lo, bits in reads:
                if region == x[1] and _overlaps(x[2], x[3], lo, lo + bits // 8):
                    raise Race(
                        x[1], x[2], "a cp.async copy in flight from the previous trip"
                    )
        for outer in self.bodies:  # the enclosing bodies write what this one does
            outer |= body
        for outer in self.body_reads:
            outer |= reads
        self.last_body = (tuple(sorted(body, key=repr)), tuple(sorted(reads)))
        for (region, lo, hi, misses), threads in head.items():
            for r in list(self.reads) if region is None else [region]:
                for k, (bits, readers) in self.reads.get(r, {}).items():
                    if any(a <= k and k + bits // 8 <= z for a, z in misses):
                        continue  # (an assume keeps the write off it, every trip)
                    if _overlaps(k, bits, lo, hi) and not _one(threads, readers):
                        raise Race(r, k, "a read of the previous trip")
            for r in list(self.elems) if region is None else [region]:
                for k, e in self.elems.get(r, {}).items():
                    if e.writers == FENCED or not _overlaps(k, e.bits, lo, hi):
                        continue
                    if not any(rr == r and x < k + e.bits // 8 and k < x + rb // 8
                               for rr, x, rb in reads):  # fmt: skip
                        continue  # (no value the body reads: the order does not matter)
                    if not _one(threads, e.writers):
                        raise Race(r, k, "a write of the previous trip")

    def after_loop(self) -> None:
        """After a loop: every element unknown and, where the body wrote, unordered (its
        last trip's writes, or an exit's, may follow no barrier); the body's reads may
        follow none either."""
        self.unknown()
        self.fence = None
        body, reads = self.last_body
        self.taints |= set(body)
        for region, b, bits in reads:
            rs = self.reads.setdefault(region, {})
            rb, readers = rs.get(b, (bits, FENCED))
            rs[b] = (max(rb, bits), readers | _ANY)


_ANY = frozenset((-1,))  # a reader no set of writers covers (the threads are not known)


def _one(a, b) -> bool:
    """The accesses of threads a and b (sets; None: not known) are all one thread's: the
    next trip's writes of a loop body's head (several instructions' threads, joined) are
    ordered with the previous trip's accesses only then (no barrier between)."""
    return a is not None and b is not None and len(a | b) == 1 and -1 not in a | b


def _seen(e: Entry, t: int):
    """The value thread t reads from element e: known, and written by t or before the
    last barrier; else None."""
    if e.value is None or e.writers is None or (e.writers and t not in e.writers):
        return None
    return e.value


def _merge_heads(x, y) -> list:
    out = dict(x[0])
    for k, t in y[0].items():
        old = out.get(k, FENCED)
        out[k] = None if t is None or old is None else old | t
    return [out, x[1] or y[1]]


def _same(a, b, rev: dict, memo: dict | None = None) -> bool:
    """a and b, values two threads stored, are equal: the same operands of one chain of a
    commutative and associative operator in any order and grouping (a shuffle reduction's
    lanes add one set of terms in different orders), the role's bindings (`rev`: name ->
    expression) expanded in the chain; operands compare by identity (`memo`: the chains
    seen, for the same `rev`)."""
    if a is b:
        return True
    memo = {} if memo is None else memo
    return _chain(a, rev, memo)[0] == _chain(b, rev, memo)[0]


def _chain(e, rev: dict, memo: dict):
    """((operator, width, sorted operand ids) of e's top chain of one AC operator through
    bindings, or ("leaf", id) of e itself; the nodes, kept alive so their ids stay
    theirs)."""
    r = memo.get(e)
    if r is not None:
        return r
    x = e
    while x[0] == "var" and x[2] in rev:
        x = rev[x[2]]
    if x[0] != "bin" or x[2] not in _AC:
        r = memo[e] = (("leaf", id(x)), x)
        return r
    op, w = x[2], x[1]
    leaves, stack = [], [x]
    while stack:
        y = stack.pop()
        while y[0] == "var" and y[2] in rev:
            y = rev[y[2]]
        if y[0] == "bin" and y[2] == op and y[1] == w:
            stack += [y[3], y[4]]
        else:
            leaves.append(y)
    r = memo[e] = ((op, w, tuple(sorted(map(id, leaves)))), tuple(leaves))
    return r


# ------------------------------------------------------------------ the hooks
def _runs(tr) -> list:
    """Per thread of the role (threads() order): 1 if it surely runs the instruction, 0
    if surely not, None if that depends on runtime values or on the elected lane."""
    uni, var = tr.split_mask()
    n = 32 * tr.nw
    if E.is_const(uni, 0):
        return [0] * n
    base = 1 if E.is_const(uni, 1) else None
    if E.is_const(var, 1):
        return [base] * n
    if _has_elect(var):
        return [None] * n
    return [(base if x[2] else 0) if E.is_const(x) else None for x in tr.instances(var)]


def _place(tr, op):
    """(region, [byte offset per thread, or None where it is no constant]) of a shared
    address operand; None if it is no shared symbol plus an offset."""
    try:
        a = tr.k.mem.address(tr, op)
    except Unsupported:
        return None
    if isinstance(a, Data) or not isinstance(a, tuple):
        return None
    p = peel(a)
    if p is None or not p[0][2].startswith("%s:"):
        return None
    off = E.resize(p[1], 32, False)
    if _has_elect(off):
        return None
    offs = [x[2] if E.is_const(x) else None for x in tr.instances(off)]
    return tr._region(p[0][2][3:]), offs


def _values(tr, op, bits: int):
    """Per thread, the value of a stored element (None: data)."""
    v = tr.operand_value(op, bits)
    if isinstance(v, Data) or v is None or _has_elect(v):
        return None
    if E.width(v) != bits:
        v = E.resize(v, bits, False)
    vs = [v] * (32 * tr.nw) if not E.thread_varying(v) else tr.instances(v)
    return [None if E.has_undef(x) else x for x in vs]


def store(tr, i, maybe: bool) -> None:
    """A st.shared (Translator._shared_drop); `maybe`: under a data predicate."""
    mem = next((x for x in i.operands if x[0] == "mem"), None)
    if tr.xs_trial:  # (an _inert trial: its writes are taken after it, trial_writes)
        tr.xs_trial_writes.append(
            (i, _address(tr, mem), access_bytes(i.opcode), False, False)
        )
        return
    m = _STORED.fullmatch(i.opcode.rsplit(".", 1)[-1])
    place = _place(tr, mem) if mem is not None else None
    runs = _runs(tr)
    if maybe:
        runs = [None if r else r for r in runs]
    if m is None or place is None or any(r != 0 and o is None
                                         for r, o in zip(runs, place[1])):  # fmt: skip
        return clobber(tr, i, _address(tr, mem), access_bytes(i.opcode))
    region, offs = place
    tr.xs.wrote(_site(i), _threads(tr, runs), tr.xs_step())
    bits = int(m[2])
    nb = bits // 8
    src = i.operands[1]
    elems = src[1] if src[0] == "vec" else (src,)
    vals = [_values(tr, op, bits) if m[1] != "f" else None for op in elems]
    rev: dict = {}
    memo: dict = {}  # (one store: the role's bindings do not change in it)

    def same(x, y) -> bool:
        if x is y:
            return True
        if not rev:
            rev.update((n, e) for e, n in tr.names.items())
        return _same(x, y, rev, memo)

    spans = []
    try:
        for t, (r, o) in enumerate(zip(runs, offs)):
            if r == 0:
                continue
            spans.append((o, o + nb * len(elems)))
            for x in range(o, o + nb * len(elems)):
                tr.xs.stored[(region, x)] = tr.forks
            for k, vs in enumerate(vals):
                v = vs[t] if vs is not None and r == 1 else None  # (None: not known)
                tr.xs.write(region, o + k * nb, bits, t, v, same)
    except Race as e:
        tr.fail(i, e.why())
    _exact_writes(tr, i, region, spans)


def _exact_writes(tr, i, region: str, spans: list) -> None:
    """The runs of bytes [lo, hi) of `spans` that a write touches, for check."""
    runs: list = []
    for lo, hi in sorted(spans):
        if runs and lo <= runs[-1][1]:
            runs[-1][1] = max(runs[-1][1], hi)
        else:
            runs.append([lo, hi])
    for lo, hi in runs:
        tr.xs.writes.add(((region, lo, hi), False, (), _site(i), False, tr.forks))


def _site(i) -> str:
    return f"{i.opcode} at PTX line {i.line}"


def _threads(tr, runs: list) -> frozenset:
    """The threads (absolute: 32 * first warp + index) that may run an instruction (_runs)."""
    return frozenset(32 * tr.w0 + t for t, r in enumerate(runs) if r != 0)


def _address(tr, op):
    try:
        return tr.k.mem.address(tr, op) if op is not None else None
    except Unsupported:
        return None


def clobber_site(tr, i, site) -> None:
    """clobber of a write at Translator._write_site's `site` (address, bytes per thread,
    asynchronous, remote), or one it cannot place (None: any byte)."""
    if site is None:
        clobber(tr, i, None, None)
        return
    a, nbytes, asynchronous, remote = site
    clobber(tr, i, a, nbytes, asynchronous=bool(asynchronous), remote=bool(remote))


def clobber(tr, i, a, nbytes, asynchronous: bool = False, remote: bool = False) -> None:
    """A shared write the exchanges do not follow, of nbytes per executing thread at
    address a (None: any byte): the bytes it may touch are unknown (and, asynchronous or
    remote, they stay out of every exchange: check). A synchronous one at a constant
    offset per thread makes exactly its bytes unknown (_exact); a remote one's bytes are
    those its address in the target CTA bounds (_local)."""
    if tr.xs_trial:  # (an _inert trial: its writes are taken after it, trial_writes)
        tr.xs_trial_writes.append((i, a, nbytes, asynchronous, remote))
        return
    tr.xs.wrote(_site(i), _threads(tr, _runs(tr)), tr.xs_step())
    exact = None if asynchronous or remote or not nbytes else _exact(tr, i, a, nbytes)
    if exact is not None:
        region, runs = exact
        try:
            for lo, writers in runs:
                tr.xs.taint_bytes(region, lo, lo + nbytes, writers)
        except Race as e:
            tr.fail(i, e.why())
        _exact_writes(tr, i, region, [(lo, lo + nbytes) for lo, _w in runs])
        return
    fp, at = None, _local(a) if remote else a
    if at is not None and not isinstance(at, Data):
        try:
            fp = tr._footprint(at, nbytes)
        except Unsupported:
            fp = None
    unordered = asynchronous or remote  # (a race whatever its bytes: refused)
    assumable = bool(nbytes) and fp not in (None, ()) and _varies(tr, at)
    tr.xs.writes.add((fp, unordered, _protect(tr, i, at, nbytes, fp, unordered),
                      _site(i), assumable, tr.forks))  # fmt: skip
    runs = tr.xs.read_runs(fp) if fp not in (None, ()) and not unordered else []
    if runs:  # an offset without constant per-thread values: assumed to miss the reads
        _assume_misses(tr, i, a, nbytes, runs, "the bytes [{lo}, {hi}) the role read "
                       "through an exchange since its last barrier")  # fmt: skip
    try:
        tr.xs.taint(fp, war=not runs, misses=tuple(map(tuple, runs)))
    except Race as e:
        tr.fail(i, e.why())


def _protect(tr, i, a, nbytes, fp, unordered: bool) -> tuple:
    """The runs [lo, hi) of exchanged bytes (Kernel.xchg_protect: another role's, or any
    role's for an asynchronous write) that a write whose offsets are no constant per
    thread is assumed to miss (_assume_misses) where its footprint (its offsets' bounds,
    or "dyn") meets them, in the translation again that check asks for. For a remote
    write, a is its address in the target CTA (_local): each CTA's assume on its own
    copies covers the copies every CTA receives, since the exchanged bytes sit at the
    same offsets in every CTA."""
    if not tr.k.xchg_protect or not nbytes or fp in (None, ()) or not _varies(tr, a):
        return ()
    runs = tuple(sorted({(lo, hi) for reader, region, lo, hi in tr.k.xchg_protect
                         if region == fp[1 if fp[0] == "dyn" else 0]
                         and (unordered or reader != tr.xs.who)
                         and (fp[0] == "dyn" or (fp[1] < hi and lo < fp[2]))}))  # fmt: skip
    if runs:
        _assume_misses(tr, i, a, nbytes, runs, "the exchanged bytes [{lo}, {hi})")
    return runs


def _local(a):
    """The bytes of this CTA that remote writes like one at a (a mapa Remote or a Peer:
    its shared window address in the target CTA) may touch: that address, since every CTA
    of the cluster runs the same code, so the copies other CTAs make land at the offsets
    its footprint bounds (over every CTA's values) here; None if a is no such address."""
    from . import cluster  # (it imports interp)

    if isinstance(a, (cluster.Remote, cluster.Peer)) and isinstance(a.addr, tuple):
        return a.addr if peel(a.addr) is not None else None
    return None


def remote_address(a) -> bool:
    """a is no shared window address of this CTA (a mapa Remote or Peer)."""
    return not isinstance(a, tuple) or peel(a) is None


def _varies(tr, a) -> bool:
    """a is a shared window address of this CTA whose offset is no constant in some
    thread (its bytes depend on values the translation does not fix: a KIR assume can
    keep them off others; a constant one meets them or not)."""
    if remote_address(a):
        return False
    off = peel(a)[1]
    return not E.is_const(off) and not all(map(E.is_const, tr.instances(off)))


def _assume_misses(tr, i, a, nbytes: int, runs, what: str) -> None:
    """KIR assumes (change 16; per executing thread) that a write of nbytes at address a
    misses each run [lo, hi) of bytes (`what`, formatted with lo and hi): a thread of the
    role read them since its last barrier, or another role reads them through an exchange
    (_protect); were the write to meet one, the read could see it (a race), so where the
    assumption does not hold on an input the role stops there (undecided). A stmatrix's
    rows are those its first 8, 16 or 32 lanes address."""
    p = peel(a)
    off = E.ext(E.resize(p[1], 32, False), 64, True)
    m = (
        re.search(r"\.x([124])\.", i.opcode)
        if i.opcode.startswith("stmatrix")
        else None
    )
    for lo, hi in runs:
        below = E.cmp("sle", E.bin("add", off, E.const(nbytes, 64)), E.const(lo, 64))
        cond = E.bin("or", below, E.cmp("sge", off, E.const(hi, 64)))
        if m is not None:
            cond = E.bin("or", cond, E.cmp("uge", E.LANE, E.const(8 * int(m[1]), 32)))
        tr.assume(cond, "a shared write misses " + what.format(lo=lo, hi=hi))


def _exact(tr, i, a, nbytes: int):
    """(region, [(byte offset, writers)]) of a synchronous write of nbytes per executing
    thread at address a whose offset is a constant in every thread that may execute it, or
    None. A stmatrix writes the 16-byte rows its first 8, 16 or 32 lanes address, with
    data of every lane of the warp (writers: the warp, which .sync orders); any other
    write, its thread's bytes."""
    if a is None or isinstance(a, Data) or not isinstance(a, tuple):
        return None
    p = peel(a)
    if p is None or not p[0][2].startswith("%s:"):
        return None
    off = E.resize(p[1], 32, False)
    if _has_elect(off):
        return None
    offs = [x[2] if E.is_const(x) else None for x in tr.instances(off)]
    runs = _runs(tr)
    m = (
        re.search(r"\.x([124])\.", i.opcode)
        if i.opcode.startswith("stmatrix")
        else None
    )
    out = []
    for t, (r, o) in enumerate(zip(runs, offs)):
        if r == 0 or (m is not None and t % 32 >= 8 * int(m[1])):
            continue
        if o is None:
            return None
        w = frozenset(range(t - t % 32, t - t % 32 + 32)) if m else frozenset((t,))
        out.append((o, w))
    return tr._region(p[0][2][3:]), out


def load(tr, i) -> bool:
    """A ld.shared (Translator.execute): its destinations hold the values the exchanges
    give, the others data. False (nothing set) if they give none."""
    st = tr.xs
    m = _TYPE.fullmatch(i.opcode.rsplit(".", 1)[-1])
    mem = next((x for x in i.operands if x[0] == "mem"), None)
    if tr.xs_trial or m is None or mem is None or ops.strong(i.opcode):
        return False  # (a strong load's value is data, as every one: LKV's convention)
    place = _place(tr, mem)
    runs = _runs(tr)
    if place is None or any(r != 0 and o is None for r, o in zip(runs, place[1])):
        return False
    region, offs = place
    signed, bits = m[1] == "s", int(m[2])
    nb = bits // 8
    dst = i.operands[0]
    regs = [
        x[1] if x[0] == "reg" else None for x in (dst[1] if dst[0] == "vec" else (dst,))
    ]
    site, mine, step = _site(i), _threads(tr, runs), tr.xs_step()
    once = st.ran(st.lcount, site) == 1
    replay = _replay(tr, site, mine) if once else None
    masks, got, log = None, [], {}
    for k, reg in enumerate(regs):
        vals: list = []
        for t, (r, o) in enumerate(zip(runs, offs)):
            v = None if r == 0 else st.read(region, o + k * nb, bits, t)
            if r != 0 and v is None:
                break
            if r is None and E.unsafe(v):  # (a thread that may not run it: no load)
                masks = masks or tr.instances(tr.mask)
                v = E.select(masks[t], v, E.const(0, bits))
            vals.append(E.const(0, bits) if r == 0 else v)
        origin = None
        if len(vals) < len(
            runs
        ):  # not known here: what the whole role read, before a split
            if replay is None or k not in replay[1]:
                continue
            base = 32 * (tr.w0 - replay[0])
            vals = replay[1][k][0][base : base + 32 * tr.nw]
            origin = replay[1][k][1] or (replay[2], replay[1][k][2], replay[3])
        for t, (r, o) in enumerate(zip(runs, offs)):
            if r != 0:
                st.note(region, o + k * nb, bits, t)  # (later writes race it)
        if reg is not None:
            got.append((reg, vals))
        at = [o + k * nb for r, o in zip(runs, offs) if r != 0]
        first = min((st.stored.get((region, x + j), 0) for x in at for j in range(nb)),
                    default=0)  # fmt: skip
        # (the barrier before the read outside loops: _aligned)
        fence = None if tr.loops else st.fence
        st.used.update((region, x, nb, first, tr.forks, fence) for x in at)
        if origin is None:  # an element taken over at the split point (seed)?
            origin = next((st.seeded[(region, x + j)] for x in at for j in range(nb)
                           if (region, x + j) in st.seeded), None)  # fmt: skip
        if origin is not None:
            st.replays.update(((region, x, nb), origin) for x in at)
        log[k] = (vals, origin, step)
    if once and not st.heads:
        _log(tr, site, mine, log)
    if not got:
        return len(regs) == 1 and _relay_load(tr, i, place, runs, regs[0], m)
    for reg in regs:
        if reg is not None:
            tr.env[reg] = Data(f"{i.opcode} at {tr.loc(i)}")
    for reg, vals in got:
        v = _table(tr, vals)
        rw = _reg_width(tr.k.fn.regs.get(reg, "b32"))
        tr.write(reg, E.ext(v, rw, signed) if rw > bits else v)
    return True


_LDMATRIX = re.compile(r"ldmatrix\.sync\.aligned\.m8n8\.x([124])\.shared\.b16")


def load_matrix(tr, i) -> bool:
    """An ldmatrix .m8n8.x{1,2,4}.shared.b16, not .trans (Translator.execute): each of a
    warp's first 8, 16 or 32 lanes gives the address of one 16-byte row, 8 per matrix, and
    lane l receives in destination j the 32-bit word at offset 4 * (l % 4) of row l // 4 of
    matrix j, the row lane 8j + l // 4 addresses (PTX ISA, ldmatrix: elements 2(l % 4) and
    2(l % 4) + 1 of that row, the lower in the lower half). An .aligned instruction: every
    lane of a warp runs it or none does, which every thread's run must show; every row
    address must be a constant 16-byte-aligned offset per thread. Its destinations then hold
    the values the exchanges give each lane for those words, as a ld.shared.b32 of them by
    the lane (load: recorded for the races and the check after all roles), else (and for a
    word one role part took over at a split point: seed) False, nothing set."""
    st = tr.xs
    m = _LDMATRIX.fullmatch(i.opcode)
    mem = next((x for x in i.operands if x[0] == "mem"), None)
    if tr.xs_trial or m is None or mem is None:
        return False
    dst = i.operands[0]
    regs = [
        x[1] if x[0] == "reg" else None for x in (dst[1] if dst[0] == "vec" else (dst,))
    ]
    place = _place(tr, mem)
    runs = _runs(tr)
    if len(regs) != int(m[1]) or None in regs or place is None:
        return False
    if any(set(runs[w : w + 32]) not in ({0}, {1}) for w in range(0, len(runs), 32)):
        return False
    region, offs = place
    words: list = []  # per destination, the offset each thread reads (None: it does not run)
    for j in range(len(regs)):
        at = []
        for t, r in enumerate(runs):
            row = offs[t - t % 32 + 8 * j + t % 32 // 4] if r else 0
            if row is None or row % 16:
                return False
            at.append(row + 4 * (t % 4) if r else None)
        words.append(at)
    got = []
    for reg, at in zip(regs, words):
        vals = [
            E.const(0, 32) if x is None else st.read(region, x, 32, t)
            for t, x in enumerate(at)
        ]
        if any(v is None for v in vals) or any(
            (region, x + b) in st.seeded for x in at if x is not None for b in range(4)
        ):
            return False
        got.append((reg, vals))
    fence = None if tr.loops else st.fence  # (the barrier before the read: _aligned)
    for at in words:
        xs = [x for x in at if x is not None]
        for t, x in enumerate(at):
            if x is not None:
                st.note(region, x, 32, t)  # (later writes race it)
        first = min((st.stored.get((region, x + b), 0) for x in xs for b in range(4)),
                    default=0)  # fmt: skip
        st.used.update((region, x, 4, first, tr.forks, fence) for x in xs)
    for reg, vals in got:
        tr.write(reg, _table(tr, vals))
    return True


def _relay_load(tr, i, place, runs, reg, m) -> bool:
    """A part of a role split by warps reads an element its own threads did not write since
    its last barrier, the same one in every thread of the part (module doc, "Relays"): with
    that element relayed (Kernel.xchg_relays) an `rget` of the slot its last barrier's
    instance keys gives its value; else it is wanted (Kernel.xchg_wants: translate.py
    translates the variant again with it relayed) and the register is data, as before."""
    st, region, offs = tr.xs, place[0], place[1]
    signed, bits = m[1] == "s", int(m[2])
    nb = bits // 8
    if (reg is None or (tr.w0, tr.nw) == (tr.ow0, tr.onw) or st.fence is None
            or any(r != 1 for r in runs) or len(set(offs)) != 1):  # fmt: skip
        return False
    b = offs[0]
    if st._tainted(region, b, b + nb) or any(
        k < b + nb and b < k + e.bits // 8 and e.writers != FENCED
        for k, e in st.elems.get(region, {}).items()
    ) or any((r is None or r == region) and (lo is None or (lo < b + nb and b < hi))
             for r, lo, hi in st.prev):  # fmt: skip
        return False  # (the part wrote it since its last barrier but one)
    key = relay_key(tr, region, b, bits)
    ctr = tr.env.get(tr.xc.get(key[6:8], ""))
    if key not in tr.k.xchg_relays or ctr is None or isinstance(ctr, Data):
        tr.k.xchg_wants.add(key)
        return False
    for t in range(len(runs)):
        st.note(region, b, bits, t)  # (later writes race it)
    w = 32 if bits <= 32 else 64
    var = tr.fresh("relay")
    tr.emit({"op": "event", "ev": "rget", "chan": _chan(key), "ord": tr.json(ctr),
             "field": 0, "var": var, "w": w, "loc": tr.loc(i)})  # fmt: skip
    v = E.var(var, w)
    v = E.trunc(v, bits) if bits < w else v
    rw = _reg_width(tr.k.fn.regs.get(reg, "b32"))
    tr.write(reg, E.ext(v, rw, signed) if rw > bits else v)
    # (_aligned: read once, outside loops and conditions)
    st.relayed.add((region, b, nb, tr.forks, key, not tr.loops and not tr.uconds))
    return True


def relay_key(tr, region: str, b: int, bits: int) -> tuple:
    """The key of a relay (Kernel.xchg_relays): the role (its first warp and warps before
    the split), the element (region, byte, bits), and the PTX line, id and count of the
    barrier its put and reads follow (the reader's last one, State.fence)."""
    return (tr.ow0, tr.onw, region, b, bits) + tuple(tr.xs.fence)


def _chan(key: tuple) -> str:
    """The relay channel of a relay key: one per element and barrier instruction, its slot
    the barrier's instance (the parts' arrivals at the barrier, counted)."""
    return f"exchange {key[2]}+{key[3]} at PTX line {key[5]}"


def counters(tr) -> dict:
    """The arrival counters of the barriers that key the relays of tr's role
    (Kernel.xchg_relays): (id, count) -> a register, 0 at the role's start (module doc,
    "Relays"); every loop carries them (Translator.run_loop)."""
    out = {}
    for key in tr.k.xchg_relays:
        if key[:2] == (tr.ow0, tr.onw) and key[6:8] not in out:
            reg = f"%xchg.bar{key[6]}.{key[7]}"
            out[key[6:8]] = reg
            tr.env[reg] = E.const(0, 32)
    return out


def _count(tr, bid, cnt) -> None:
    """A barrier sync that orders the role's threads: an arrival of every thread of the
    part at its id and count (counters). check refuses the relays of a role that uses a
    counted id otherwise (_barrier_shared, _clean)."""
    reg = tr.xc.get((bid, cnt))
    v = tr.env.get(reg) if reg is not None else None
    if v is not None and not isinstance(v, Data):
        tr.env[reg] = E.bin("add", v, E.const(1, 32))


def _puts(tr, i, bid, cnt) -> list:
    """At a barrier sync that orders the role's threads, its arrival counted, before the
    state forgets the writes since the role's previous barrier: the `rput` of each element
    relayed at it (Kernel.xchg_relays) that the part's threads wrote since that barrier
    with one known value (State), in the slot of this instance. The (region, lo, hi) of
    each, which no write of the part may touch before its next barrier (State.relay_open)."""
    st, out = tr.xs, []
    for key in tr.k.xchg_relays:
        if key[:2] != (tr.ow0, tr.onw) or tuple(key[5:8]) != (i.line, bid, cnt):
            continue
        region, b, bits = key[2:5]
        e = st.elems.get(region, {}).get(b)
        ctr = tr.env.get(tr.xc.get(key[6:8], ""))
        if (e is None or e.bits != bits or e.value is None or e.writers in (None, FENCED)
                or st._tainted(region, b, b + bits // 8)):  # fmt: skip
            continue  # (not written by the part since that barrier: another may put it)
        if ctr is None or isinstance(ctr, Data):
            continue  # (Lean: an unwritten slot, a limit where read)
        w = 32 if bits <= 32 else 64
        tr.emit({"op": "event", "ev": "rput", "chan": _chan(key), "ord": tr.json(ctr),
                 "field": 0, "value": tr.json(E.ext(e.value, w, False) if w > bits else e.value),
                 "loc": tr.loc(i)})  # fmt: skip
        st.put[key] = min(st.put.get(key, st.stored.get((region, b), 0)),
                          st.stored.get((region, b), 0))  # fmt: skip
        out.append((region, b, b + bits // 8))
    return out


def _replay(tr, site: str, mine: frozenset):
    """(first warp, {destination: (per-thread values, origin, step)}, who, write counts)
    of the load at `site` that the translation of the whole role logged before splitting
    it by warps (Translator.xs_replay), if this run is the one it logged: the load's only
    run here (lcount), outside loop bodies, by threads that ran it there; else None
    (Replays)."""
    sp = tr.xs_replay
    if sp is None or tr.xs.heads:
        return None
    e = sp.log.get(site)
    if e is None or not mine <= e[1]:
        return None
    return sp.w0, e[0], sp.who, sp.counts


@dataclass(frozen=True)
class Split:
    """What a role's translation left for its parts where it was split by warps
    (translate.split_role, Translator.xs_replay; Replays): its first warp, its load log
    (Translator.xs_log), who, its write counts (wcount, wfirst, wthreads), the instruction
    and step where it was split and the threads that ran it there, and its elements with
    a known value there [(region, byte, bits, value with its bindings expanded, writers
    (absolute; FENCED), origin of a taken-over one or None)], None in a loop body."""

    w0: int
    log: dict
    who: tuple
    counts: tuple
    at: object
    step: int
    threads: frozenset
    seeds: list | None


def split_info(tr) -> Split:
    """The Split of tr's role, split by warps at its current instruction."""
    st = tr.xs
    seeds = None
    if not st.heads:
        rev: dict = {}
        cache: dict = {}
        seeds = []
        for region, els in sorted(st.elems.items()):
            for b, e in sorted(els.items()):
                if e.value is None or e.writers is None:
                    continue
                v = _portable(tr, e.value, rev, cache)
                if v is None:
                    continue
                w = (e.writers if e.writers == FENCED else
                     frozenset(32 * tr.w0 + t for t in e.writers if t >= 0) | (
                         frozenset((-1,)) if any(t < 0 for t in e.writers) else frozenset()))  # fmt: skip
                seeds.append((region, b, e.bits, v, w, st.seeded.get((region, b))))
    return Split(tr.w0, dict(tr.xs_log), st.who,
                 (dict(st.wcount), dict(st.wfirst), dict(st.wthreads)), tr.cur,
                 tr.xs_step(), _threads(tr, _runs(tr)), seeds)  # fmt: skip


def seed(tr) -> None:
    """A part of a role split by warps reaches the instruction where the whole role was
    split (Translator.split_per_warp, its first run outside loop bodies, by threads that ran
    it there): the elements the whole role knew there and the part does not (written by
    threads of other parts) are taken over, with those threads as writers (-1: outside
    the part) until a barrier of the role orders them (State.seeded; check orders the
    other parts' writes of them, _before_split)."""
    sp, st = tr.xs_replay, tr.xs
    if tr.xs_seeded or st is None or sp.seeds is None or st.heads:
        return
    tr.xs_seeded = True
    if not _threads(tr, _runs(tr)) <= sp.threads:
        return
    lo, hi = 32 * tr.w0, 32 * (tr.w0 + tr.nw)
    for region, b, bits, v, writers, origin in sp.seeds:
        els = st.elems.setdefault(region, {})
        cur = els.get(b)
        if (cur is not None and (cur.value is not None or cur.bits != bits)) or any(
            k != b and k in els and k + els[k].bits // 8 > b for k in range(b - 7, b + bits // 8)
        ) or st._tainted(region, b, b + bits // 8):  # fmt: skip
            continue
        w = writers if writers == FENCED else frozenset(
            a - lo if lo <= a < hi else -1 for a in writers)  # fmt: skip
        st._set(region, b, Entry(bits, v, w))
        st.seeded[(region, b)] = origin or (sp.who, sp.step, sp.counts)


def _log(tr, site: str, mine: frozenset, log: dict) -> None:
    """Log a load's first run outside loop bodies (Translator.xs_log), for the parts of
    the role should it be split by warps later: its threads, and per destination with a
    value its per-thread values with the role's own bindings expanded (_portable), the
    origin of a value it took from a log itself, and the translation's step; a second run
    of the same site leaves no log (Replays)."""
    if site in tr.xs_log:
        tr.xs_log[site] = None
        return
    rev: dict = {}
    cache: dict = {}
    out = {}
    for k, (vals, origin, step) in log.items():
        pv = [_portable(tr, v, rev, cache) for v in vals]
        if all(x is not None for x in pv):
            out[k] = (pv, origin, step)
    tr.xs_log[site] = (out, mine)
    tr.xs_log_keys.append(site)


def _portable(tr, v, rev: dict, cache: dict):
    """v with the role's own bindings expanded, if every other variable it reads is a
    parameter or a reserved `%` name (a part of the role binds its own), else None.
    `rev`: name -> expression of the role's bindings, filled on first use."""
    r = cache.get(v, False)
    if r is not False:
        return r
    params = tr.k.mem.used_params
    todo = {}
    for n in E.free_vars(v):
        if n.startswith("%") or n in params:
            continue
        if not rev:
            rev.update((name, e) for e, name in tr.names.items())
        e = rev.get(n)
        x = None if e is None else _portable(tr, e, rev, cache)
        if x is None:
            cache[v] = None
            return None
        todo[n] = x
    r = cache[v] = E.subst(v, todo) if todo else v
    return r


def _table(tr, vals: list):
    """One value per thread: the value itself if all agree, else a lane or thread table."""
    if all(v is vals[0] for v in vals):
        return vals[0]
    if all(v is vals[t % 32] for t, v in enumerate(vals)):
        return tr.lane_table(vals[:32], "x")
    return tr.lane_table(vals, "x")


def event(tr, i, mn: str, maybe: bool = False) -> None:
    """An event instruction (Translator.execute): a CTA barrier (recorded; it may order
    the role's threads, unless `maybe`: under a data predicate), or a shared write the
    exchanges do not follow (Translator._write_site)."""
    if mn in _BARRIERS or mn in _ARRIVES or mn.startswith(_REDUCING):
        return _barrier(tr, i, mn, maybe)
    if shared_write(mn) is None:
        return None
    if shared_write(mn) == "cp.async" and not maybe and cp_async(tr, i):
        return None
    site = tr._write_site(i, mn)
    if (
        site is not None
        and shared_write(mn) == "cp.async"
        and not maybe
        and _copy_in_flight(tr, i, site)
    ):
        return None
    if site is not None:
        clobber(tr, i, *site)
    elif tr.xs_trial:  # (one the exchanges take as no write: seen, trial_writes)
        tr.xs_trial_writes.append((i, None, None, None, None))
    return None


def _cp_values(tr, i, nb: int):
    """Per thread, the values of the elements of `nb` bytes a cp.async copies (PTX ISA
    cp.async: `size` bytes at src, the rest zero where src-size is 0 or ignore-src
    holds): `load(T, [index])` of tensor T, as an integer ld.global's (mem.py), 0 where
    the copy reads nothing; None if its source is no integer tensor whose element is nb
    bytes, at least 4 (a narrower element has no KIR `load`), or its operands are none the
    mem.py model takes."""
    hint = ".L2::cache_hint" in i.opcode
    ops_ = i.operands[: len(i.operands) - 1] if hint else i.operands
    size = ops_[2] if len(ops_) in (3, 4) else None
    if size is None or size[0] != "imm" or size[1] % nb:
        return None
    try:
        g = tr.k.mem._global(tr, i, ops_[1], size[1])
    except Unsupported:
        return None
    if g is None:
        return None
    name, off, n = g
    t = tr.k.mem.tensors[name]
    if t["elem_bytes"] != nb or nb < 4 or t.get("float") or n * nb != size[1]:
        return None
    if tr.k.mem._gsync(tr, name):  # (another CTA may write it while the kernel runs)
        return None
    reads = E.TRUE
    if len(ops_) == 4:
        x = ops_[3]
        if (
            x[0] in ("reg", "not")
            and _reg_type(tr, x[1] if x[0] == "reg" else x[1][1]) == "pred"
        ):
            p = tr.operand_value(x)
            if isinstance(p, Data) or p is None:
                return None
            reads = E.not1(p)
        else:
            m = tr.operand(i, 3, 32)
            if isinstance(m, Data) or m is None:
                return None
            reads = E.cmp("ne", m, E.const(0, 32))
    bits = nb * 8
    out = []
    for k in range(n):
        idx = E.bin("add", off, E.const(k, E.width(off)))
        v = E.load(
            name, tr.guard(E.select(reads, idx, E.const(0, E.width(idx))), 0), bits
        )
        out.append(E.select(reads, v, E.const(0, bits)))
    per = [
        [x] * (32 * tr.nw) if not E.thread_varying(x) else tr.instances(x) for x in out
    ]
    return [
        [None if E.has_undef(per[k][th]) else per[k][th] for k in range(n)]
        for th in range(32 * tr.nw)
    ]


def cp_async(tr, i) -> bool:
    """A cp.async (event) whose destination is a constant offset of a shared symbol in
    every thread that surely runs it (every thread of the role that may run it does) and
    whose source is an integer tensor (_cp_values): the copy lands at the latest at the
    issuing thread's `cp.async.wait_group` that covers its group (cp_async_sync); until
    then its bytes are unknown, and every other write of them makes them unknown for good
    (State._in_flight). True if so modeled (the bytes, as a st.shared's, are the role's
    writes for check), else False (the caller makes them unknown: clobber)."""
    if tr.xs_trial:  # (an _inert trial: clobber records it, trial_writes)
        return False
    hint = ".L2::cache_hint" in i.opcode
    ops_ = i.operands[: len(i.operands) - 1] if hint else i.operands
    size = ops_[2] if len(ops_) in (3, 4) else None
    place = _place(tr, ops_[0])
    runs = _runs(tr)
    if size is None or size[0] != "imm" or place is None:
        return False
    if any(r is None or (r != 0 and o is None) for r, o in zip(runs, place[1])):
        return False
    region, offs = place
    nb = next((b for b in (8, 4, 2, 1) if size[1] % b == 0 and
               (tr.k.mem.tensors.get(_tensor_of(tr, i, ops_[1], size[1])) or {}).get(
                   "elem_bytes") == b), None)  # fmt: skip
    if nb is None:
        return False
    vals = _cp_values(tr, i, nb)
    if vals is None:
        return False
    st, spans = tr.xs, []
    try:
        for t, (r, o) in enumerate(zip(runs, offs)):
            if r == 0:
                continue
            spans.append((o, o + size[1]))
            for k, v in enumerate(vals[t]):
                st.write(region, o + k * nb, nb * 8, t, None, lambda x, y: x == y)
                # it lands its value only over bytes no other thread wrote since the last
                # barrier (an unordered or unknown write may land after it)
                e = st.elems.get(region, {}).get(o + k * nb)
                own = e is not None and e.writers == frozenset((t,))
                st.pending.append(
                    [None, region, o + k * nb, nb * 8, t, v if own else None]
                )
    except Race as e:
        tr.fail(i, e.why())
    # for check: its own role's exchanges follow when it lands, another role's do not
    # ("others": unordered for them, whatever the fork barriers)
    runs: list = []
    for lo, hi in sorted(spans):
        if runs and lo <= runs[-1][1]:
            runs[-1][1] = max(runs[-1][1], hi)
        else:
            runs.append([lo, hi])
    for lo, hi in runs:
        st.writes.add(((region, lo, hi), "others", (), _site(i), False, tr.forks))
    return True


def _copy_in_flight(tr, i, site) -> bool:
    """A cp.async that cp_async does not follow (its source no integer tensor, or its
    destination no constant offset per thread), into this CTA, with a footprint (its
    offsets' bounds, or "dyn": all of its region): its bytes are unknown from its issue on
    (State.taint), and it is in flight until a `cp.async.wait_group` that covers its group
    lands it (cp_async_sync), as the issuing threads' unknown write of the footprint at that
    wait (_land): a pending copy of no value over the footprint (State.pending). Any write
    of those bytes meanwhile races it (State._in_flight), and one in flight at the end of a
    loop trip whose bytes the next trip reads with a value is a Race (leave_body); so for
    check it is ordered for its own role ("others", as cp_async's copies), unordered for the
    others.
    False (clobber, unordered for every role) otherwise."""
    a, nbytes, _asynchronous, remote = site
    if tr.xs_trial or remote or not nbytes or a is None or isinstance(a, Data):
        return False
    try:
        fp = tr._footprint(a, nbytes)
    except Unsupported:
        return False
    if fp in (None, ()):
        return False
    st, runs = tr.xs, _runs(tr)
    st.wrote(_site(i), _threads(tr, runs), tr.xs_step())
    try:
        st.taint(fp, war=True, misses=())
    except Race as e:
        tr.fail(i, e.why())
    region, lo, hi = (fp[1], 0, _ALL_BYTES) if fp[0] == "dyn" else fp
    issuers = frozenset(t for t, r in enumerate(runs) if r != 0)  # (as State.write's t)
    st.pending.append([None, region, lo, 8 * (hi - lo), issuers, None])
    st.writes.add((fp, "others", (), _site(i), False, tr.forks))
    return True


_ALL_BYTES = 1 << 32  # (the bytes of a region a "dyn" footprint may touch: all of them)


def _tensor_of(tr, i, op, nbytes: int):
    """The tensor a global access of nbytes at operand op reads, or None."""
    try:
        g = tr.k.mem._global(tr, i, op, nbytes)
    except Unsupported:
        return None
    return None if g is None else g[0]


def cp_async_sync(tr, i, mn: str) -> None:
    """cp.async.commit_group, cp.async.wait_group N and cp.async.wait_all of every thread
    of the role (PTX ISA cp.async: wait_group waits until at most the N most recent
    committed groups are pending; wait_all commits, then waits for all): the copies of the
    groups waited for land, each its thread's write of its value (State.write; `wait_group
    0` also lands the copies of a committed group a merge lost the place of, State.merged).
    Under a mask that some threads of the role do not run, every pending copy gives no
    value."""
    st = tr.xs
    uni, var = tr.split_mask()
    if not (E.is_const(uni, 1) and E.is_const(var, 1)):
        st.poison()  # (in flight, of no known group: no wait covers them)
        for x in st.pending:
            x[0] = -1
        return
    if mn in ("cp.async.commit_group", "cp.async.wait_all"):
        for x in st.pending:
            if x[0] is None:
                x[0] = st.committed
        st.committed += 1
    if mn == "cp.async.wait_all":  # (also the copies of no known group)
        done, st.pending = st.pending, []
        _land(tr, i, done)
        return
    if mn == "cp.async.commit_group":
        return
    k = tr.operand(i, 0, 32)
    if not E.is_const(k):
        st.poison()
        return
    done = [
        x
        for x in st.pending
        if x[0] is not None
        and (0 <= x[0] < st.committed - k[2] or (x[0] == -2 and k[2] == 0))
    ]
    st.pending = [x for x in st.pending if x not in done]
    _land(tr, i, done)


def _land(tr, i, done: list) -> None:
    """The copies `done` land: each its thread's write of its value (State.write), or for
    a copy _copy_in_flight follows (its threads a set), their unknown write of its
    footprint (State.taint_bytes)."""
    try:
        for _g, region, b, bits, t, v in done:
            if isinstance(t, frozenset):
                tr.xs.taint_bytes(region, b, b + bits // 8, t)
            else:
                tr.xs.write(region, b, bits, t, v, lambda x, y: x == y)
    except Race as e:
        tr.fail(i, e.why())


def _barrier(tr, i, mn: str, maybe: bool = False) -> None:
    """A CTA barrier: its use recorded (check); one with a constant id that every thread
    of the role runs, without a thread count or with the CTA's or the role's (before a
    split by warps), and no arrive, orders the role's threads (State.barrier)."""
    kind = "red" if mn.startswith(_REDUCING) else "arrive" if mn in _ARRIVES else "sync"
    first = 1 if kind == "red" else 0  # (bar.red's first operand is its result)
    bid = _constant(tr, i, first)
    cnt = (
        _constant(tr, i, first + 1)
        if len(i.operands) > first + 1 + (kind == "red")
        else None
    )
    if len(i.operands) > first + 1 + (kind == "red") and cnt is None:
        cnt = "?"  # (a count that is no constant)
    if cnt == tr.k.block[0] * tr.k.block[1] * tr.k.block[2]:
        cnt = None  # (every thread of the CTA)
    tr.xs.uses.add((bid, cnt, kind, tr.ow0, tr.onw))
    uni, var = tr.split_mask()
    fenced = (kind != "arrive" and bid is not None and cnt in (None, 32 * tr.onw)
              and not maybe and E.is_const(uni, 1) and E.is_const(var, 1))  # fmt: skip
    if not fenced:
        tr.xs.unfenced.add(bid)
        return
    if kind == "sync":
        _count(tr, bid, cnt)
    tr.xs.fences.add((bid, cnt, kind))
    puts = _puts(tr, i, bid, cnt) if kind == "sync" else []
    tr.xs.barrier()
    tr.xs.fence = (i.line, bid, cnt) if kind == "sync" else None
    for span in puts:
        tr.xs.relay_open.add(span)


def _constant(tr, i, k: int) -> int | None:
    """Operand k of i, if a constant the same in every thread."""
    if k >= len(i.operands):
        return None
    v = tr.operand(i, k, 32)
    u = None if isinstance(v, Data) else tr.uniform(v)
    return u[2] if u is not None and E.is_const(u) else None


def writes_shared(seq) -> bool:
    """A region sequence (an _inert trial's arm) holds a write of shared memory."""
    return bool(_shared_writes(seq))


def _shared_writes(seq) -> set:
    """The (line, text) of the shared-memory writes of a region sequence, at any depth."""
    out: set = set()
    for n in seq:
        if isinstance(n, R.If):
            out |= _shared_writes(n.then) | _shared_writes(n.else_)
        elif isinstance(n, R.Loop):
            out |= _shared_writes(n.body)
        elif isinstance(n, R.Block):
            out |= {
                (x.line, x.text)
                for x in n.instrs
                if shared_write(ops.mnemonic(x.opcode))
            }
        elif isinstance(n, R.Wait):
            x = n.instr
            if shared_write(ops.mnemonic(x.opcode)):
                out.add((x.line, x.text))
    return out


def trial_writes(tr, node, writes: list, f0: int) -> None:
    """After an _inert trial whose arms set registers only (Translator._inert): the arms'
    shared writes, which the trial ran without following them (store, clobber record
    them instead), make the bytes they may touch unknown (clobber, under the If's mask:
    every thread that may reach it), each as any write the exchanges do not follow. If a
    shared write of the arms was not recorded (the trial did not run it), every byte is
    unknown (State.havoc, at the fork counts from the branch's, `f0`, to the trial's end)."""
    static = _shared_writes(node.then) | _shared_writes(node.else_)
    if not static:
        return
    if not static <= {(i.line, i.text) for i, *_rest in writes}:
        tr.xs.havoc(range(f0, tr.forks + 1))
        return
    for i, a, nbytes, asynchronous, remote in writes:
        if asynchronous is not None:  # (None: an mbarrier object's, no exchange byte)
            clobber(tr, i, a, nbytes, asynchronous, remote)


class Protect(Exception):
    """check: translate the kernel again with Kernel.xchg_protect = `runs`."""

    def __init__(self, runs: tuple):
        super().__init__(runs)
        self.runs = runs


def check(k, states: list[tuple[str, "State"]], arrays: list) -> None:
    """After every role (translate.py): the bytes a role read through an exchange miss
    every other role's shared writes, its own asynchronous and remote ones and the
    mbarrier arrays (mem.Memory.arrays), and the barriers that ordered its threads are
    used nowhere else with an arrive, a reduction or another count (nor, with the role's
    count, by another role: its warps could complete an instance), else the variant is
    refused. Where only writes whose offsets are no constant per thread may meet them (a
    footprint of bounds or "dyn", at a shared address of this CTA), Protect (once):
    translated again with those writes assumed to miss the bytes (_protect). `states`:
    (role name, State) of every role."""
    from .interp import _region

    protect = set()
    _check_relays(k, states, arrays, protect)
    for name, st in states:
        if not st.used:
            continue
        why = _barrier_shared(st, states)
        if why is not None:
            raise Unsupported("exchanges", name, why)
        for region, b, nb, first, last, fence in sorted(st.used, key=repr):
            for other, ost in states:
                # (another part of the role the barrier orders: its synchronous writes)
                aligned = ost is not st and _aligned(
                    st, ost, region, b, nb, fence, states
                )
                for fp, unordered, assumed, site, assumable, fork in sorted(
                    ost.writes, key=repr
                ):
                    if ((ost is st and unordered is not True) or (aligned and not unordered)
                            or not _meets(fp, region, b, nb)):  # fmt: skip
                        continue  # ("others": a cp.async its own role follows, cp_async)
                    if ost is not st and not unordered and not first <= fork <= last:
                        continue  # (a fork barrier orders it before the stores, or after)
                    if (
                        ost is not st
                        and not unordered
                        and _before_split(st.replays.get((region, b, nb)), ost, site)
                    ):
                        continue  # (a write the read saw or ordered, before the split)
                    if any(lo <= b and b + nb <= hi for lo, hi in assumed):
                        continue
                    if assumable and not k.xchg_protect:
                        protect.add((st.who, region, b, b + nb))
                        continue
                    whose = (
                        f"role {other}'s"
                        if ost is not st
                        else "an asynchronous or remote"
                    )
                    raise Unsupported("exchanges", name, f"{whose} shared write ({site}) may "
                                      f"touch byte {b} of {region}, which role {name} reads "
                                      "through an exchange")  # fmt: skip
            for s, a, n, *_rest in arrays:
                if _region(k, s) == region and a < b + nb and b < a + 8 * n:
                    raise Unsupported("exchanges", name, f"byte {b} of {region}, which role "
                                      f"{name} reads through an exchange, lies in an "
                                      f"mbarrier array ({s} + {a}, {n} entries)")  # fmt: skip
    if protect:
        raise Protect(_runs_of(protect))


def _aligned(st: "State", ost: "State", region: str, b: int, nb: int, fence,
             states: list[tuple[str, "State"]]) -> bool:  # fmt: skip
    """Whether the synchronous shared writes of part ost of st's role to bytes [b, b + nb)
    of region are ordered with st's read of them after barrier `fence` ((PTX line, id,
    count) of its last barrier sync, passed once: outside loops; None: not so) (module doc,
    "Relays"): st alone put them there as a relay slot (written since its barrier before,
    and not again before its next one: _puts, State.relay_open), which ost reads once
    there, outside loops and conditions, so Lean shows both arrivals there in one instance
    (an rget of another instance's slot reads an unwritten one), around which ost wrote
    none of them (_relay_load: not since its barrier before; until its next one, as after
    any read of its threads: State._war, or a KIR assume that a write misses the read
    bytes); the parts' barriers are _clean."""
    if fence is None or fence[2] is None or ost.role != st.role or not ost.role:
        return False
    return _clean(st, states) and any(
        strict
        and tuple(key[5:8]) == tuple(fence)
        and key[2] == region
        and key[3] <= b
        and b + nb <= key[3] + key[4] // 8
        and key in st.put
        and sum(key in s.put for _o, s in states) == 1
        for _r, _b, _nb, _last, key, strict in ost.relayed
    )


def _clean(st: "State", states: list[tuple[str, "State"]]) -> bool:
    """Whether every barrier of an id that ordered the threads of a part of st's role (a
    sync of the role's threads or of the CTA's, which delimits the parts' intervals) orders
    them wherever a part of the role uses it (none under a condition of some of its warps or
    lanes, nor an arrive or a reduction on it): the k-th arrival of every thread of the role
    there is then in the k-th instance, and a part reaches its next one only when every
    other part reached it."""
    parts = [s for _o, s in states if s.role == st.role]
    ids = {bid for s in parts for bid, _c, _k in s.fences}
    return not any(u is None or u in ids for s in parts for u in s.unfenced)


def _check_relays(
    k, states: list[tuple[str, "State"]], arrays: list, protect: set
) -> None:
    """check's part for the relays (module doc, "Relays"): the barriers that key them order
    only the role's threads (the k-th arrival of every thread at one is in its k-th
    instance: _barrier_shared), no write a part did not follow may touch an element it put
    (State.broken), and an element read through a relay meets no shared write but its
    putters' synchronous ones (whose writes after the put its next barrier orders after the
    read) from the fork barriers before the putters' latest st.shared of it on, nor an
    mbarrier array; else the variant is refused, but where only writes whose offsets are
    no constant per thread may meet it: those are assumed to miss it (`protect`, as check).
    A relay no part put leaves its slot unwritten: Lean takes its read's use as a limit."""
    from .interp import _region

    for name, st in states:
        if st.broken:
            raise Unsupported("exchanges", name, st.broken)
        if not (st.relayed or st.put):
            continue
        why = _barrier_shared(st, states)
        if why is not None:
            raise Unsupported("exchanges", name, why)
        if not _clean(st, states):
            raise Unsupported("exchanges", name, "a barrier that orders the threads of a "
                              "part of the role is also used without ordering them (under "
                              "a condition, an arrive, a reduction): no relay")  # fmt: skip
        for region, b, nb, last, key, _strict in sorted(st.relayed, key=repr):
            putters = [s for _o, s in states if key in s.put]
            if not putters:
                continue
            first = min(s.put[key] for s in putters)
            for other, ost in states:
                # (the putters' and the reader's synchronous writes: ordered by the barriers,
                # _relay_load, _puts and State.relay_open)
                mine = ost is st or any(ost is s for s in putters)
                for fp, unordered, assumed, site, assumable, fork in sorted(
                    ost.writes, key=repr
                ):
                    if not _meets(fp, region, b, nb) or (mine and not unordered):
                        continue
                    if not unordered and not first <= fork <= last:
                        continue  # (a fork barrier orders it before the put, or after)
                    if any(lo <= b and b + nb <= hi for lo, hi in assumed):
                        continue
                    if assumable and not k.xchg_protect:
                        protect.add((st.who, region, b, b + nb))
                        continue
                    raise Unsupported("exchanges", name, f"role {other}'s shared write "
                                      f"({site}) may touch byte {b} of {region}, which role "
                                      f"{name} reads through a relay")  # fmt: skip
            for s, a, n, *_rest in arrays:
                if _region(k, s) == region and a < b + nb and b < a + 8 * n:
                    raise Unsupported("exchanges", name, f"byte {b} of {region}, which role "
                                      f"{name} reads through a relay, lies in an mbarrier "
                                      f"array ({s} + {a}, {n} entries)")  # fmt: skip


def _before_split(origin, ost: "State", site: str) -> bool:
    """A synchronous write of role ost at `site` meeting an element that another part of
    a role split by warps read through a replayed load (origin: State.replays) is one the
    whole role's translation ran before the read and ordered with it: ost is a part of
    that role, and the site ran once there, before the read, and once in ost, by threads
    that ran it there (so it is that run, in the code before the split)."""
    if origin is None:
        return False
    (w0, nw), step, (wcount, wfirst, wthreads) = origin
    a, n = ost.who
    return (w0 <= a and a + n <= w0 + nw and wcount.get(site) == 1
            and wfirst.get(site, step) < step and ost.wcount.get(site) == 1
            and ost.wthreads.get(site, frozenset()) <= wthreads.get(site, frozenset()))  # fmt: skip


def used_bytes(states: list) -> dict:
    """{State.who: frozenset of the (region, byte) its exchanges read} (Facts.xchg_used)."""
    out: dict = {}
    for _name, st in states:
        got = {(region, b + j) for region, b, nb, *_ep in st.used for j in range(nb)}
        out[st.who] = frozenset(got) | out.get(st.who, frozenset())
    return out


def check_used(k, states: list) -> None:
    """After every role of the P0-6 pass (nbar.py), which follows the exchanges as the
    P0 translation does but executes no memory event: the bytes each role read through an
    exchange are among those the P0 translation's exchanges read for the same warps
    (Kernel.xchg_used), where its check passed (so no other role's write, asynchronous or
    remote write, TMA landings included, or mbarrier array touches them anywhere), and
    the barriers that ordered its threads are used nowhere else as check requires; else
    the variant's P0-6 is refused."""
    for name, st in states:
        if not st.used:
            continue
        why = _barrier_shared(st, states)
        if why is not None:
            raise Unsupported("exchanges", name, why)
        w0, nw = st.who
        ok = set().union(*(u for (a, n), u in k.xchg_used.items()
                           if a < w0 + nw and w0 < a + n))  # fmt: skip
        miss = sorted((region, b + j) for region, b, nb, *_ep in st.used
                      for j in range(nb) if (region, b + j) not in ok)  # fmt: skip
        if miss:
            raise Unsupported("exchanges", name, f"byte {miss[0][1]} of {miss[0][0]}, "
                              f"which role {name} reads through an exchange, is none the "
                              "P0 translation's exchanges read")  # fmt: skip


def _runs_of(protect: set) -> tuple:
    """(reader, region, lo, hi) runs of the (reader, region, b, b + nb) of `protect`
    (reader: State.who)."""
    out: list = []
    for who, region, lo, hi in sorted(protect):
        if out and out[-1][:2] == [who, region] and lo <= out[-1][3]:
            out[-1][3] = max(out[-1][3], hi)
        else:
            out.append([who, region, lo, hi])
    return tuple(map(tuple, out))


def _barrier_shared(st: "State", states: list[tuple[str, "State"]]) -> str | None:
    """Why a barrier that ordered st's threads may complete without all of them (another
    use of its id: an arrive, a reduction or a sync of another kind or count, an id that is
    no constant; with the role's count, a use by another role), or None."""
    for bid, cnt, kind in sorted(st.fences, key=repr):
        mine = next(
            (w0, nw) for b, c, kd, w0, nw in st.uses if (b, c, kd) == (bid, cnt, kind)
        )
        for other, ost in states:
            for uid, ucnt, ukind, w0, nw in sorted(ost.uses, key=repr):
                if uid is not None and uid != bid:
                    continue
                if (ukind, ucnt) != (kind, cnt):
                    return (f"barrier {bid} (count {cnt}) that orders its threads is also "
                            f"used as {ukind} {uid} with count {ucnt}")  # fmt: skip
                if cnt is not None and (w0, nw) != mine:
                    return (f"barrier {bid} (count {cnt}) that orders its threads is also "
                            f"used by role {other}")  # fmt: skip
    return None


def _meets(fp, region: str, b: int, nb: int) -> bool:
    if fp is None:
        return True
    if fp == ():
        return False
    if fp[0] == "dyn":
        return fp[1] == region
    return fp[0] == region and fp[1] < b + nb and b < fp[2]
