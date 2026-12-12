# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""P1 pass of the PTX frontend, either family: for P1-1 "TMEM reuse ordered" the events
of frontend/cute/ops_tmem.py read off the PTX instructions, so that the P1 KIR is the P0
KIR plus `tmem`, `tmem_wait` and `named_bar` events and the top-level `tmem`
(references/kir.md change 10); for P1-2 the events of bulk.py and `named_bar` (change
15); one pass and KIR for the specs the policy names (translate.translate_p1).

    P1(specs)                       per-kernel state (the P1 specs); translate.py hands it
                                    to interp.Kernel.p1 when the policy asks for P1 ("p1")
      .execute(tr, i, mn)           before the P0 rule of an instruction (interp.py): adds
                                    its P1 event, if any; the P0 rule still runs
      .issued(tr, ev, var, act)     an mbarrier event about to be issued (interp._issue)
      .r10(translators)             R10's plain arrives, before mem.barriers counts the
                                    roles' arrivals (translate.py)
      .base_load(tr, i) -> bool     an ld.shared of tcgen05.alloc's slot: its destination
                                    is the allocation's address (interp.py)
      .top(translators) -> dict | None
                                    the KIR `tmem` after every role; None: the kernel
                                    allocates and accesses no TMEM (nothing to check)

Events (the CuTe P1 pass's rules, ops_tmem.py, on PTX):

* tcgen05.ld / tcgen05.st: one `tmem` ld/st per issuing warp, every lane of the warp
  active, the address the same in all its lanes (ISA: .sync.aligned, one taddr): .32x32b.xN
  lanes [L, L+32) x columns [C, C+N); .16x64b / .16x128b / .16x256b lanes [L, L+16) x
  2N / 4N / 8N columns; .16x32bx2 two rectangles of lanes [L, L+16) x N columns, the
  second at the address plus the immediate operand (ISA "Data Movement Shape"); with
  .pack::16b (ld) or .unpack::16b (st) twice the columns (two 16-bit elements of adjacent
  columns per register). The 16-lane shapes access lanes [L, L+16): .16x64b
  columns [C, C+2N), .16x128b [C, C+4N), .16x256b [C, C+8N), and .16x32bx2 the two halves
  [C, C+N) and [C+S, C+S+N), S its immediate half offset (ISA "Matrix fragments for
  tcgen05.ld/st"; CUTLASS's SM100 TMEM copy layouts, the data path lanes and bits of each
  shape). One event per warp, or a `for` over the warps when every warp of
  the role issues
  it.
* tcgen05.cp (128x256b: 8 columns; 128x128b, 64x128b.warpx2, 32x128b.warpx4: 4; all 128
  lanes, the multicast shapes replicating into every lane quarter) writes; tcgen05.shift
  (never seen in a kernel so far) is a cp writing lanes [0, 128) x [C, C+8), an
  over-approximation of the rows it moves (KIR has no shift; a write conflicts wherever
  a read-write does).
* tcgen05.mma: D (written) 128 lanes x N columns, N / 2 for M = 128 with cta_group::2
  (CuTe's 2x2 data path layout, ops_tmem._d_cols), and for M = 64 with cta_group::1 the
  lanes [L + 32q, L + 32q + 16) of each lane quarter q, L the address's lane (the half
  sub-partition layout, CUTLASS's UMMA_1SM M = 64 atom; A from TMEM the same lanes); A
  from TMEM (read) 8 columns (every
  kind's K per instruction is 256 bits of a row); block-scaled kinds read SFA 4 columns and
  SFB 4 per 128 rows of N, the CuTe DSL's TMEM layouts (wider than the ISA's: the
  max of the two). M and N come from the instruction descriptor's known bits (expr._bit:
  N >> 3 at bits 17-22; M >> 4 at bits 24-28, or M >> 7 at bits 27-28 for the block-scaled
  kinds; ISA instruction descriptor). The disable-output-lane mask is ignored (D is taken
  as all 128 lanes, a superset). `.collector::a::fill` and `::discard` read A from its
  operand as without them; `::use` and `::lastuse` read the copy of A an earlier `::fill`
  kept in the collector buffer, taken as a read of A's operand at this MMA too: more reads
  than the hardware makes, so a reuse race on A is never missed, but one the buffer
  avoids may be reported. An SF address keeps the byte the DSL selects in bits
  30-31 (the descriptor's SF id picks it): those bits are dropped, as the CuTe pass floors
  the SF pointer to its column.
* cp, shift and mma are issued by one thread of a one-warp role, the elected lane of an
  elect.sync or one fixed thread (ISA: single-thread issue); cta_group::2 accesses the
  same rectangles in both CTAs of the pair, `cta_mask` 3 << (rank & ~1).
* tcgen05.wait::ld / ::st: a `tmem_wait` of the whole role.
* bar.sync / bar.arrive / barrier.sync / barrier.arrive id[, count]: a `named_bar` of the
  whole role, id and count constants (count absent: the block's threads).
* tcgen05.alloc: the allocation (one per issuing warp); dealloc, relinquish_alloc_permit
  and tcgen05.fence::* are not modeled (P1-1 checks neither lifetime nor fences).
* An mbarrier wait, arrive or commit that only some warps of a role issue splits the role
  into runs of issuing and non-issuing warps (SplitWarps; interp.Translator.
  _p1_split_by_issuers of the CuTe frontend), as P1-1 takes a role's event as every
  warp's.

Partial waits (P1-2, P1-3): those specs take a role's mbarrier wait as every thread's: a
thread that passed a position passed the waits before it, and they returned
(references/specs.md, P1-2 "Happens-before"). A wait executed by a fixed set S of lanes
(no runtime value or elect.sync decides which: `if lane == 0:` around a producer loop)
keeps that reading if no other thread of the role issues an instruction that may order or
be ordered (_may_order) after it, until the role synchronizes S with them (_window): a
thread outside S then passes the wait's position only after S's threads passed it. That
rendezvous is a full-mask bar.warp.sync or elect.sync, or a barrier.cluster.wait after a
barrier.cluster.arrive since the wait (S's latest one: a later wait of S restarts the
window, its arrive too), each executed by every thread of the role, outside
any loop and uniform branch (it follows the wait on every path) and of a kind no thread
subset of the role executed alone (such a rendezvous pairs by count: an earlier one of S
alone would pair with the others' later one). Before it, a thread outside S may issue such
an every-thread barrier.cluster.arrive (a phase completes only when S's threads arrived
too, after the wait) and the tcgen05.fence::* that P1-2 and P1-3 do not model. A wait
inside a loop also needs the instructions of the loop body before it to be S's (the next
iteration runs them after it).

An arrive's `every` (kir.md changes 24, 39: every thread of the role passed the role's
events before it) holds when every thread that issued an instruction that _may_order since
the role's last such rendezvous (or since the role's start) issues the arrive: the other
threads passed all their events at that rendezvous, which the arrive's issuers left only
after every thread arrived (P1.every, "busy"; S's arrives in a partial wait's window).
Inside a loop, the threads of the whole loop body count (its instructions after the arrive
run before it in the next iteration): top() revokes an `every` whose loop body runs
instructions on other threads.

TMEM addresses are absolute (the CuTe DSL's fake-zero-base idiom: constants and the
integer arithmetic on them), KIR `tmem.base` "zero" with a 512-column allocation, or
relative to the allocation, `tmem.base` "relative" (Triton's): an ld.shared.b32 of the slot
of a tcgen05.alloc earlier in its basic block, an unguarded barrier sync between them that
every thread running the block must reach (no thread count, or one of at least the role's
threads before a P1 split) and nothing there that may write shared memory or the alloc's
address register (_after_alloc), reads
the allocation's address TMEM_BASE (mem.py's base %T:), and an address is TMEM_BASE plus
an offset (peeled as any address; forwarded whole through captures, interp._whole). So does
a read in another block or role that a named barrier B publishes (CuTe's TmemAllocator:
warp 0 allocates in a block of its own, then every warp runs `bar.sync 2, 160` and reads the
slot): the read follows a sync of B on every path, outside loops, with no shared write
between (_barrier_before); the allocation runs on every run of its warp (no runtime
condition) and the first named barrier after it on its path, before any shared write, is a
sync of B (_barrier_after); both syncs are their roles' first of B, every named barrier of
B has one count, each role's first one is a sync outside loops, and exactly that many
threads run B (P1._published, at top: B's first phase then holds every thread's first sync,
the allocating warp's after its allocation; quack's MMA warp arrives on B again later). That the slot holds the address is trust: no other
role writes it, and the sync orders the allocation's write before the read, as a store's. In a P1-1 pass a
shuffle broadcasting one source lane gives that lane's value, an expression of the warp
(interp._shfl), so a TMEM address of each warp's lane quarter carried by a loop stays a
uniform slot plus its warp part. An address
built after a loop from a register the loop rematerializes (`mov r, %tid.x` in the body,
r read after the loop only) is warp-uniform only if r keeps that value there: in the P1
pass interp.Translator.run_loop gives such a register the one loop-invariant value every
loop edge leaves it at, instead of its slot (whose placeholder entry value makes it a
per-thread family). The P0 pass keeps its slots, so the P0 KIR does not change.

Refusals (Unsupported, the P1 KIR is not checked; P0 is unaffected), tagged as the CuTe
pass's (references/frontend_cute.md R1-R9; R4 and R8 are gone with the MLIR):
R1 a TMEM address that is data (e.g. read back from shared memory other than as above),
a memory address, or no offset from the allocation's; R2 not exactly one allocation, one
in a loop or under a runtime lane condition, or of a non-constant or unsupported column
count; R3 absolute addresses with an allocation under 512 columns, or absolute and
relative ones mixed with one (a 512-column allocation's address is 0, so there they are
one kind: absolute); R5 shapes and kinds outside the above (a .16x32bx2 without its
immediate half offset), an unknown or unsupported M/N, a block-scaled N over 256,
cta_group::2 without a cluster; R6 an ld/st with part of a warp
active, a lane-varying address or under a runtime lane condition, a cp/mma in a role of
several warps, issued by several threads or with a lane-varying operand; R7 a named
barrier or tcgen05.wait reached by part of the role, a named barrier id or count that is
not a constant (one uniform per warp splits the role) or a count that is not a positive
multiple of 32, an mbarrier wait, arrive or commit under a runtime lane condition in a
role of several warps; for P1-2 and P1-3, an mbarrier wait under a lane condition that
depends on runtime values or elect.sync, or a partial wait whose window (above) another
thread's instruction or another lane's partial wait enters; R10 a role whose cp/mma are not all issued alike
(elected lane, or one fixed thread; the other lanes of an elect.sync are a kind of their
own), or a commit by another kind of thread to another CTA or by threads that depend on
runtime values: P1-1 takes a commit as covering the same thread's earlier cp/mma, and
another commit by another kind of thread as a plain arrive (_r10).
"""

import collections
import re
import weakref
from dataclasses import dataclass, field
from typing import NoReturn

from . import bulk, cluster, expr as E, interp, ops, proxy

_SYNC_EVENTS = ("arrive", "wait", "commit_arrive")  # order TMEM accesses in P1-1
# Partial waits (module doc): the instructions that may be an event of P1-2 or P1-3 or
# order one (memory accesses other than of global, local, param or const memory, bulk
# copies, barriers, fences, tcgen05, warp-level synchronization and the tensormap
# instructions: a copy is a P1-2 `tmap_write`, a field replace writes a staging buffer)
_MAY_ORDER = ("cp.", "mbarrier.", "barrier.", "bar.", "fence.", "membar.", "tcgen05.",
              "elect.", "ldmatrix", "stmatrix", "multimem.", "wgmma.",
              "clusterlaunchcontrol.", "tensormap.")  # fmt: skip
_OTHER_SPACES = (".global", ".local", ".param", ".const")
_NAMED_BARS = ("bar.sync", "bar.arrive", "barrier.sync", "barrier.arrive",
               "barrier.sync.aligned", "barrier.arrive.aligned")  # fmt: skip
_CLUSTER_BARS = ("barrier.cluster.arrive", "barrier.cluster.wait")
_CP_COLS = {"128x256b": 8, "128x128b": 4, "64x128b": 4, "32x128b": 4}
# tcgen05.ld/st shapes (ISA "Data Movement Shape"): (lanes from the address's lane, 32-bit
# columns per repetition xN, the largest .xN); 16x32bx2 makes two 16x32b accesses, the
# second at the address plus its immediate operand
_LD_ST = {"32x32b": (32, 1, 128), "16x64b": (16, 2, 128), "16x128b": (16, 4, 64),
          "16x256b": (16, 8, 32), "16x32bx2": (16, 1, 128)}  # fmt: skip
_BLOCK_SCALED = ("mxf8f6f4", "mxf4", "mxf4nvf4")
_ALLOC_COLS = (32, 64, 128, 256, 512)
# The address of the CTA's TMEM allocation (mem.py's base %T:), read back from the slot
# tcgen05.alloc writes (P1.base_load); a TMEM address is this plus an offset (relative).
TMEM_BASE = "%T:tmem"
_BASE_LOAD = re.compile(r"ld\.shared(::cta)?\.[bsu]32")


@dataclass
class _Role:
    """What a role's translator recorded (top() reads the final roles' only: a role that
    split, or a loop translated again, leaves no trace)."""

    # id(tcgen05.alloc) -> (issuing threads, columns, loc, first warp): by instruction, so
    # that an arm translated twice (interp._inert's trial, a loop widened) counts once; the
    # threads of all its executions (a block on two paths: interp.check_aligned_paths),
    # whole warps each (top())
    allocs: dict = field(default_factory=dict)
    accessed: bool = False  # a tcgen05 ld/st/cp/shift/mma
    issuers: dict = field(default_factory=dict)  # cp/mma issuer -> loc
    # the role's commits: (issuer (_issuer), its event statement, loc) (_r10)
    commits: list = field(default_factory=list)
    async_ops: bool = False  # a cp, shift or mma
    bases: set = field(default_factory=set)  # TMEM address kinds: "zero", "relative"
    # id(tcgen05.alloc) -> (its slot, the named barrier sync after it on its path: the
    # instruction, or None) (_barrier_after)
    alloc_at: dict = field(default_factory=dict)
    # the named barriers the role ran, in translation order: (id(instruction), id,
    # count, sync, in a loop) (_named_bar)
    bars: list = field(default_factory=list)
    # ld.shared reads of a tcgen05.alloc slot a named barrier sync before them publishes
    # (base_load): (slot, id(the barrier instruction), loc), checked by top (_published)
    published: list = field(default_factory=list)
    # the cluster barrier operations the role ran, in translation order: (id(instruction),
    # "arrive" or "wait", whether its memory semantics order (arrive: release, wait:
    # acquire), in a loop, by every thread of the role unconditionally) (_cluster_bar)
    cbars: list = field(default_factory=list)
    threads: int = 0  # the role's threads
    # P1-2, P1-3 partial waits (module doc): the lanes (threads() indices) of the waits by
    # part of a warp since the role last synchronized them with its other threads, the
    # first one's loc, whether every thread issued a barrier.cluster.arrive since
    partial: frozenset | None = None
    partial_loc: str = ""
    # an every-thread barrier.cluster.arrive outside loops and uniform branches since the
    # window opened and since the last rendezvous
    arrived: bool = False
    # the threads that issued an instruction that _may_order since the role's last
    # rendezvous (module doc; the role's start: none), over every path translated since
    busy: set = field(default_factory=set)
    # (arrive statement, its issuers, the loops open at it) of each `every` granted on
    # `busy` inside loops (top() revokes it if a loop body runs other threads' instructions)
    grants: list = field(default_factory=list)
    # rendezvous kinds some but not every thread of the role executed
    uneven: set = field(default_factory=set)
    # id(loop) -> (the loop, the threads of its body's instructions that _may_order)
    loop_threads: dict = field(default_factory=dict)


class P1:
    def __init__(self, specs=("P1-1",)):
        self.specs = tuple(specs)  # the P1 specs whose events the pass adds
        self._roles: weakref.WeakKeyDictionary = weakref.WeakKeyDictionary()
        self._index: dict = {}  # id(instr) -> its index in fn.instructions() (site)
        # P1-2 (bulk.py): bulk stores, groups and writes of shared memory and tensormaps,
        # which P1-3 reads too (its reads and fences: proxy.py)
        p12, p13 = "P1-2" in self.specs, "P1-3" in self.specs
        self.bulk = bulk.State(p12, p13) if p12 or p13 else None
        self._blocks: dict | None = None  # id(instr) -> its basic block's instructions

    def _role(self, tr: interp.Translator) -> _Role:
        r = self._roles.get(tr)
        if r is None:
            r = self._roles[tr] = _Role(threads=32 * tr.nw)
        return r

    # ------------------------------------------------------------- dispatch
    def execute(self, tr: interp.Translator, i, mn: str, maybe: bool = False) -> None:
        """`maybe`: i is under a predicate that depends on data (P1-2's and P1-3's events
        only)."""
        if self.bulk is not None:
            self._window(tr, i, mn)
            bulk.execute(self.bulk, tr, i, mn, maybe)
        if "P1-3" in self.specs:
            proxy.execute(tr, i, mn, maybe)
        if maybe:
            return
        if self.bulk is not None and mn in bulk.WARP_SYNC:  # P1-2, P1-3 (bulk.py)
            return bulk.warp_sync(tr, i, mn)
        if mn in _NAMED_BARS or mn.startswith(("bar.red.", "barrier.red.")):
            return _named_bar(tr, i, mn)
        if "P1-1" not in self.specs:
            return
        if mn.startswith(_CLUSTER_BARS):
            self._cluster_bar(tr, i)
            return
        if mn.startswith(("tcgen05.ld.", "tcgen05.st.")):
            self._ld_st(tr, i, mn)
        elif mn.startswith("tcgen05.wait::"):
            what = "ld" if mn.startswith("tcgen05.wait::ld") else "st"
            mark = {} if tr.tmem_maybe is None else {"maybe": True}  # (KIR change 45)
            _role_event(tr, {"op": "event", "ev": "tmem_wait", "ld": what == "ld", **mark,
                             "loc": tr.loc()}, f"tcgen05.wait::{what}")  # fmt: skip
        elif mn.startswith(("tcgen05.cp.", "tcgen05.shift.")):
            self._cp(tr, i, mn)
        elif mn.startswith("tcgen05.mma."):
            self._mma(tr, i, mn)
        elif mn.startswith("tcgen05.alloc."):
            self._alloc(tr, i)

    def base_load(self, tr: interp.Translator, i) -> bool:
        """An ld.shared.{b,u,s}32 of the slot of a tcgen05.alloc earlier in its basic block,
        with a barrier sync between them (_after_alloc): its destination is the
        allocation's address, TMEM_BASE (interp.py's ld.shared rule; top() checks that
        the kernel allocates once)."""
        if "P1-1" not in self.specs:
            return False
        dst = i.operands[0]
        op = next((x for x in i.operands if x[0] == "mem"), None)
        if not _BASE_LOAD.fullmatch(i.opcode) or dst[0] != "reg" or op is None:
            return False
        slot = _slot(tr, op)
        if slot is None:
            return False
        if not self._after_alloc(tr, i, slot):
            x = None if tr.loops else self._barrier_before(tr, i)
            if x is None or not self._may_publish(tr, slot, x):
                return False
            self._role(tr).published.append((slot, id(x), tr.loc()))
        tr.write(dst[1], E.var(TMEM_BASE, 32))
        return True

    def _cluster_bar(self, tr: interp.Translator, i) -> None:
        """A barrier.cluster.arrive or .wait (cluster.py's events), recorded for R1's
        publication by a cluster barrier (_published): its kind, whether its memory
        semantics order (an arrive's release, the default, not .relaxed; a wait's acquire,
        its only one), in a loop, and whether every thread of the role runs it, unguarded
        and under no uniform condition."""
        mn = ops.mnemonic(i.opcode)
        kind = "arrive" if mn.startswith("barrier.cluster.arrive") else "wait"
        orders = ".relaxed" not in i.opcode
        uni, var = tr.split_mask()
        full = i.guard is None and E.is_const(uni, 1) and E.is_const(var, 1)
        self._role(tr).cbars.append((id(i), kind, orders, bool(tr.loops), full))

    def _may_publish(self, tr: interp.Translator, slot, x) -> bool:
        """What base_load can tell of a read after the named barrier sync x before top's
        checks (_published) see every role: x, as the role ran it, is a sync outside loops
        of at least the role's threads (a barrier.cluster.wait: its role's, ordering,
        outside loops, of every thread), and an allocation already translated writes this
        slot with a sync after it."""
        r = self._role(tr)
        crec = next((b for b in reversed(r.cbars) if b[0] == id(x)), None)
        if crec is not None:
            if crec[1] != "wait" or not crec[2] or crec[3] or not crec[4]:
                return False
            known = [a for q in self._roles.values() for a in q.alloc_at.values()]
            return all(a == slot and after is not None for a, after in known)
        rec = next((b for b in reversed(r.bars) if b[0] == id(x)), None)
        if rec is None or not rec[3] or rec[4] or rec[2] < r.threads:
            return False
        known = [a for q in self._roles.values() for a in q.alloc_at.values()]
        return all(a == slot and after is not None for a, after in known)

    def _block_of(self, tr: interp.Translator, i):
        """(the name of i's basic block, its instructions, i's index there)."""
        blocks = tr.k.mem.cfg.blocks
        for name, b in blocks.items():
            for k, x in enumerate(b.instrs):
                if x is i:
                    return name, b.instrs, k
        return None, [], 0

    def _barrier_before(self, tr: interp.Translator, i):
        """The unguarded named barrier sync on every path to i, outside loops, with
        nothing between it and i that may write shared memory (whichever threads execute
        it) or the barrier's id or count registers: scanning back from i through its basic
        block and then through each block's one predecessor (no merge). None otherwise."""
        cfg = tr.k.mem.cfg
        looped = {b for blocks in cfg.loops.values() for b in blocks}
        name, instrs, k = self._block_of(tr, i)
        dests: set = set()
        while name is not None and name not in looped:
            for x in reversed(instrs[:k]):
                mn = ops.mnemonic(x.opcode)
                if mn.startswith("barrier.cluster.wait"):  # (R1 by a cluster barrier)
                    return x if x.guard is None else None
                if mn.startswith("barrier.cluster.arrive"):
                    return None
                if mn in _NAMED_BARS or mn.startswith(("bar.red.", "barrier.red.")):
                    regs = {o[1] for o in x.operands if o[0] == "reg"}
                    ok = ".sync" in mn and x.guard is None and not regs & dests
                    return x if ok else None
                if interp.shared_write(mn) is not None:
                    return None
                dests.update(interp.R.dests(x))
            preds = cfg.blocks[name].preds
            if len(preds) != 1:
                return None
            name = next(iter(preds))
            instrs = cfg.blocks[name].instrs
            k = len(instrs)
        return None

    def _barrier_after(self, tr: interp.Translator, i):
        """The first named barrier instruction after the tcgen05.alloc i on its path, if a
        sync with nothing before it that may write shared memory: scanning on through i's
        basic block and then each block's one successor. None otherwise."""
        cfg = tr.k.mem.cfg
        name, instrs, k = self._block_of(tr, i)
        seen: set = set()
        while name is not None and name not in seen:
            seen.add(name)
            for x in instrs[k + 1 :]:
                mn = ops.mnemonic(x.opcode)
                if mn.startswith("barrier.cluster.arrive"):  # (R1 by a cluster barrier)
                    return x if x.guard is None and ".relaxed" not in x.opcode else None
                if mn.startswith("barrier.cluster.wait"):
                    return None
                if mn in _NAMED_BARS or mn.startswith(("bar.red.", "barrier.red.")):
                    return x if ".sync" in mn and x.guard is None else None
                if interp.shared_write(mn) is not None or mn in ("ret", "exit"):
                    return None
            succs = cfg.blocks[name].succs
            if len(succs) != 1:
                return None
            name = succs[0]
            instrs, k = cfg.blocks[name].instrs, -1
        return None

    def _published(self, roles: list, alloc: int) -> None:
        """The reads of tcgen05.alloc's slot that a named barrier sync B before them
        publishes (base_load) read what the allocation wrote: each reads the allocation's
        slot; the barrier sync after the allocation on its path (_barrier_after) and the
        reader's are of B, each the first named barrier of B its role ran; every named
        barrier of B any role runs has one count, each role's first one is a sync outside
        loops, and exactly that many threads run B (each role runs its named barriers
        whole: _role_event). A sync blocks until its phase completes, so no thread's later
        arrive or sync of B can count toward B's first phase, which then holds every
        thread's first sync and completes only once every such thread arrived, the
        allocating warp after its allocation too (bar.sync orders the shared memory
        accesses of the threads it synchronizes; that the slot holds the address is trust,
        as for base_load's other reads). Else refused (R1)."""
        r_alloc = next(r for r in roles if alloc in r.alloc_at)
        slot, after = r_alloc.alloc_at[alloc]

        def first(r, bid):
            return next((b for b in r.bars if b[1] == bid), None)

        def fail(loc, why) -> NoReturn:
            raise interp.Unsupported("ld.shared", loc, "R1: tcgen05.alloc's address read back "
                                     f"after a named barrier: {why}")  # fmt: skip

        if any(b[0] == after for b in r_alloc.cbars):

            def cfail(loc, why) -> NoReturn:
                raise interp.Unsupported("ld.shared", loc, "R1: tcgen05.alloc's address read "
                                         f"back after a cluster barrier: {why}")  # fmt: skip

            self._published_cluster(roles, r_alloc, slot, after, cfail)
            return
        mine = next((b for b in r_alloc.bars if b[0] == after), None)
        for r in roles:
            for s, x, loc in r.published:
                if s != slot:
                    fail(loc, f"the slot read is not the allocation's {slot}")
                if mine is None:
                    fail(loc, "no named barrier sync follows the allocation on its path "
                              "before any shared write")  # fmt: skip
                bid, count = mine[1], mine[2]
                got = first(r, bid)
                if first(r_alloc, bid) is not mine or got is None or got[0] != x:
                    fail(loc, f"the reader's and the allocating warp's syncs are not their "
                              f"roles' first named barriers {bid}")  # fmt: skip
                n = 0
                for q in roles:
                    ops_b = [b for b in q.bars if b[1] == bid]
                    if not ops_b:
                        continue
                    if (
                        any(b[2] != count for b in ops_b)
                        or not ops_b[0][3]
                        or ops_b[0][4]
                    ):
                        fail(loc, f"named barrier {bid} has another count, or a role's first "
                                  "one is an arrive or in a loop")  # fmt: skip
                    n += q.threads
                if n != count:
                    fail(loc, f"{n} threads run named barrier {bid}, of count {count}")

    @staticmethod
    def _published_cluster(roles: list, r_alloc, slot, after: int, fail) -> None:
        """_published where the allocation's path reaches a barrier.cluster.arrive first
        (_barrier_after): every read reads the allocation's slot after a barrier.cluster.
        wait that is its role's first cluster wait; the allocating role's first cluster
        arrive is the one after the allocation; and every role's first cluster barrier
        operation is an arrive, outside loops, of every thread of the role. Each thread
        arrives once per phase of the cluster barrier and waits for a phase before it
        arrives again (ISA barrier.cluster), so a role's first wait waits for the first
        phase, which completes only once every thread of the cluster made its first
        arrive, the allocating warp's after its allocation (release and acquire at
        cluster scope order its write of the slot before the read; that the slot holds
        the address is trust, as for the named barrier's reads). Else refused (R1)."""

        def first(r, kind):
            return next((b for b in r.cbars if b[1] == kind), None)

        for r in roles:
            for s, x, loc in r.published:
                if s != slot:
                    fail(loc, f"the slot read is not the allocation's {slot}")
                arrive = first(r_alloc, "arrive")
                if arrive is None or arrive[0] != after or not arrive[2]:
                    fail(loc, "the allocating warp's first barrier.cluster.arrive is not "
                              "the one after its allocation, or does not release")  # fmt: skip
                wait = first(r, "wait")
                if wait is None or wait[0] != x or not wait[2]:
                    fail(
                        loc, "the reader's barrier.cluster.wait is not its role's first"
                    )
                for q in roles:
                    if q.cbars and (q.cbars[0][1] != "arrive" or q.cbars[0][3]
                                    or not q.cbars[0][4]):  # fmt: skip
                        fail(loc, "a role's first cluster barrier operation is no arrive "
                                  "of every thread outside loops")  # fmt: skip

    def _after_alloc(self, tr: interp.Translator, i, slot) -> bool:
        """A tcgen05.alloc of `slot` precedes i in i's basic block, a barrier sync that
        orders the allocating warp with every thread of the role lies between them
        (_orders) and nothing else there may write shared memory or the alloc's address
        register (as any destination, a vector's or pair's too), whichever threads
        execute it: so every thread that reaches i reads what the allocation wrote (a part
        of a role a P1 split leaves without the allocating warp too; Triton: alloc,
        barrier, the load, barrier)."""
        if self._blocks is None:
            blocks = tr.k.mem.cfg.blocks.values()
            self._blocks = {id(x): b.instrs for b in blocks for x in b.instrs}
        instrs = self._blocks.get(id(i), [])
        k = next((n for n, x in enumerate(instrs) if x is i), 0)
        synced, dests = False, set()
        for x in reversed(instrs[:k]):
            mn = ops.mnemonic(x.opcode)
            if mn.startswith("tcgen05.alloc."):
                base = x.operands[0][1]
                return (synced and _slot(tr, x.operands[0]) == slot
                        and not (base[0] == "reg" and base[1] in dests))  # fmt: skip
            if (mn in _NAMED_BARS and ".sync" in mn) or mn.startswith(
                ("bar.red.", "barrier.red.")
            ):
                synced = synced or _orders(tr, x, mn, dests)
            elif interp.shared_write(mn) is not None:
                return False
            dests.update(interp.R.dests(x))
        return False

    def issued(self, tr: interp.Translator, ev: str, var, act, stmt=None) -> None:
        """An mbarrier event `stmt` under the thread-varying mask `var`, issued by the
        threads `act` (threads() indices, None: it depends on runtime values): a commit's
        issuer and statement are recorded (R10); a role of several warps of which only
        some issue a wait, arrive or commit is split (SplitWarps), refused under a runtime
        condition (R7)."""
        if ev == "commit_arrive":
            self._role(tr).commits.append((_issuer(var, act), stmt, tr.loc()))
        if ev == "wait" and self.bulk is not None:
            self._partial_wait(tr, var, act)
        if ev not in _SYNC_EVENTS or tr.nw == 1:
            return
        if act is None:
            tr.fail(tr.cur, f"R7: mbarrier {ev} under a lane condition that depends on runtime "
                            f"values in a role of {tr.nw} warps (the warps it orders are unknown)")  # fmt: skip
        issuing = {k // 32 for k in act}
        if len(issuing) == tr.nw:
            return
        groups, start = [], 0
        for w in range(1, tr.nw + 1):
            if w == tr.nw or (w in issuing) != (w - 1 in issuing):
                groups.append((tr.w0 + start, w - start))
                start = w
        raise interp.SplitWarps(groups)

    def _partial_wait(self, tr: interp.Translator, var, act) -> None:
        """P1-2, P1-3: an mbarrier wait issued by the threads `act` under the thread-varying
        mask `var`. One by part of a warp opens (or narrows) the role's window, or is
        refused (module doc, "Partial waits")."""
        why = "(P1-2 and P1-3 take a role's wait as every thread's)"
        tag = bulk.tag(self.bulk)
        if act is None:
            tr.fail(tr.cur, f"{tag}an mbarrier wait under a lane condition that depends on "
                            f"runtime values {why}")  # fmt: skip
        per = {}
        for t in act:
            per[t // 32] = per.get(t // 32, 0) + 1
        if all(n == 32 for n in per.values()):
            return
        r, lanes = self._role(tr), frozenset(act)
        head = f"{tag}an mbarrier wait executed by part of a warp"
        if interp._has_elect(var):
            tr.fail(tr.cur, f"{head} under elect.sync {why}")
        if r.partial is not None and not lanes <= r.partial:
            tr.fail(tr.cur, f"{head}, by other lanes than the one at {r.partial_loc} before "
                            f"the role synchronizes them {why}")  # fmt: skip
        for lp in tr.loops:
            if not r.loop_threads.get(id(lp), (lp, set()))[1] <= lanes:
                tr.fail(tr.cur, f"{head}, in a loop whose body runs instructions on other "
                                f"threads {why}")  # fmt: skip
        # (a wait opens the window, or restarts it: only a cluster arrive after the role's
        # latest partial wait makes the next cluster wait a rendezvous for it)
        r.partial, r.partial_loc, r.arrived = lanes, tr.loc(), False

    def _window(self, tr: interp.Translator, i, mn: str) -> None:
        """P1-2, P1-3: instruction i in the role (module doc, "Partial waits"): the
        rendezvous kinds a thread subset executed, the threads busy since the last
        rendezvous and those of each open loop's instructions are recorded; a rendezvous
        clears `busy` and ends a partial wait's window; inside the window, an instruction
        of a thread outside its lanes is refused unless the window allows it."""
        if not _may_order(mn) or mn.startswith("tcgen05.fence::"):  # (not modeled)
            return
        r = self._role(tr)
        kind, n = _rendezvous(mn), 32 * tr.nw
        sync = kind is not None or mn.startswith("barrier.cluster.wait")
        if r.partial is None and not tr.loops and not sync and len(r.busy) == n:
            return
        uni, var = tr.split_mask()
        act = None if interp._has_elect(var) else tr.active(var)
        every = act is not None and len(act) == n
        if kind is not None and not every:
            r.uneven.add(kind)
        touched = range(n) if act is None else act
        r.busy.update(touched)
        for lp in tr.loops:
            r.loop_threads.setdefault(id(lp), (lp, set()))[1].update(touched)
        top = every and E.is_const(uni, 1) and not tr.uconds and not tr.loops
        if top and kind == "cluster" and kind not in r.uneven:
            r.arrived = True
        if top and (
            (kind in bulk.WARP_SYNC and kind not in r.uneven and _full_mask(tr, i, mn))
            or (mn.startswith("barrier.cluster.wait") and r.arrived
                and "cluster" not in r.uneven)
        ):  # fmt: skip
            r.partial, r.busy, r.arrived = None, set(), False
            return
        if r.partial is None or (act is not None and r.partial.issuperset(act)):
            return
        if every and kind == "cluster" and kind not in r.uneven:
            return
        tr.fail(i, f"{bulk.tag(self.bulk)}an mbarrier wait executed by part of a warp "
                   f"(at {r.partial_loc}) is followed by {mn} on other threads of the role "
                   "before they synchronize with its lanes (P1-2 and P1-3 take a role's "
                   "wait as every thread's)")  # fmt: skip

    def every(self, tr: interp.Translator, stmt: dict, var, act) -> None:
        """P1-2 and P1-3 (kir.md changes 24, 39): an arrive about to be issued by the threads `act` under
        the thread-varying mask `var` is `every` when it shows that every thread of the role
        passed the role's events before it: every thread issues it, or one lane of each warp
        (its elected lane, or a fixed one) issues it right after a warp sync of the role (its
        last statement but `let`s a `warp_sync`, bulk.warp_sync: no lane leaves it before
        every lane of its warp arrived, the trust item P1-2's warp syncs rest on; TLX turns an
        arrive of every thread into one per warp so). The `let`s bind its fields (e.g. the
        CTA rank of a remote arrive) and are no events: nothing runs between the warp sync
        and the arrive. Else it is `every` when its issuers are every thread busy since the
        role's last rendezvous (module doc), its lanes fixed (no elect.sync).
        An arrive of one thread, its lane fixed (no elect.sync), names it (`who`, kir.md
        change 46: P1-2 then knows that thread passed what precedes it)."""
        if (
            not {"P1-2", "P1-3"} & set(self.specs)
            or stmt["ev"] != "arrive"
            or act is None
        ):
            return
        if len(act) == 1 and not interp._has_elect(var) and not stmt.get("per_warp"):
            w, lane = tr.threads()[act[0]]
            stmt["who"] = {
                "warp": tr.json(E.const(w, 32)),
                "lane": tr.json(E.const(lane, 32)),
            }
        if len(act) == 32 * tr.nw:
            stmt["every"] = True
            return
        warps = {tr.threads()[t][0] for t in act}
        if len(act) == tr.nw and len(warps) == tr.nw:
            tr.flush()
            last = next((s for s in reversed(tr.stmts) if s.get("op") != "let"), None)
            if (
                last is not None
                and last.get("op") == "event"
                and last.get("ev") == "warp_sync"
            ):
                stmt["every"] = True
                return
        if interp._has_elect(var):
            return
        r = self._role(tr)
        if r.busy <= set(act):
            stmt["every"] = True
            if tr.loops:
                r.grants.append((stmt, frozenset(act), list(tr.loops)))

    def r10(self, translators: list) -> None:
        """R10's plain arrives (_r10), made before mem.barriers counts each role's arrivals
        (threads_per_issue, each arrive's `n`), as a commit counts one arrival per issuing
        thread: where the role's other arrives are by every lane (threads_per_issue 32),
        the arrive one thread's commit becomes must not count 32."""
        if "P1-1" in self.specs:
            _r10(translators, [self._role(tr) for tr in translators], convert=True)

    def top(self, translators: list):
        """The P1 KIR's top-level `tmem` from the final roles' allocations and accesses;
        None if there are neither (ops_tmem.tmem_top). First, the final roles' `every`
        granted inside loops on `busy` whose loop body runs instructions on other threads
        than the arrive's are revoked (module doc)."""
        for tr in translators:
            r = self._role(tr)
            for stmt, issuers, loops in r.grants:
                if any(not r.loop_threads.get(id(lp), (lp, set()))[1] <= issuers
                       for lp in loops):  # fmt: skip
                    stmt.pop("every", None)
        if "P1-1" not in self.specs:
            return None
        roles = [self._role(tr) for tr in translators]
        allocs = []
        for threads, c, loc, w0 in (a for r in roles for a in r.allocs.values()):
            lanes = collections.Counter(t // 32 for t in threads)
            partial = sorted(w0 + w for w, n in lanes.items() if n != 32)
            if partial:
                raise interp.Unsupported("tcgen05.alloc", loc, f"tcgen05.alloc with only "
                                         f"part of warp(s) {partial} active (undefined in PTX)")  # fmt: skip
            allocs += [(c, loc)] * len(lanes)
        if not allocs and not any(r.accessed for r in roles):
            return None
        if len(allocs) != 1:
            loc = allocs[1][1] if len(allocs) > 1 else "kernel"
            raise interp.Unsupported("tcgen05.alloc", loc,
                                     f"R2: {len(allocs)} TMEM allocations (exactly one is supported)")  # fmt: skip
        cols, loc = allocs[0]
        if cols not in _ALLOC_COLS:
            raise interp.Unsupported("tcgen05.alloc", loc, f"R2: {cols} columns")
        if any(r.published for r in roles):
            self._published(roles, next(a for r in roles for a in r.allocs))
        bases = {b for r in roles for b in r.bases}
        # A 512-column allocation spans every column, so its address is 0 (lane 0, column
        # 0): an address relative to it is the absolute one (the reading absolute addresses
        # rest on), and both kinds may mix.
        if len(bases) > 1 and cols != 512:
            raise interp.Unsupported("tcgen05.alloc", loc, "R3: absolute and allocation-relative "
                                     f"TMEM addresses mixed with a {cols}-column allocation")  # fmt: skip
        if bases == {"zero"} and cols != 512:
            raise interp.Unsupported("tcgen05.alloc", loc, f"R3: absolute TMEM addresses with a {cols}-column "
                                     "allocation (the allocation's address is not known)")  # fmt: skip
        _r10(translators, roles)
        return {"cols": cols, "base": "relative" if bases == {"relative"} else "zero"}

    # ------------------------------------------------------------- accesses
    def _ld_st(self, tr: interp.Translator, i, mn: str) -> None:
        inst, what = mn.split(".")[1], f"tcgen05.{mn.split('.')[1]}"
        m = re.search(r"\.(32x32b|16x64b|16x128b|16x256b|16x32bx2)\.x(\d+)\b", i.opcode)
        if m is None or not 1 <= int(m.group(2)) <= _LD_ST[m.group(1)][2]:
            tr.fail(i, f"R5: {i.opcode} (shapes in the table: "
                       f"{', '.join(f'.{k}.x1-x{v[2]}' for k, v in _LD_ST.items())})")  # fmt: skip
        nlanes, per, _top = _LD_ST[m.group(1)]
        # .pack::16b / .unpack::16b: each 32-bit register holds the 16-bit elements of two
        # adjacent columns
        packed = re.search(r"\.(un)?pack::16b\b", i.opcode) is not None
        ncols = int(m.group(2)) * per * (2 if packed else 1)
        coords = self._addr(tr, i, _mem(i), what)
        if (
            m.group(1) == "16x32bx2"
        ):  # the second access at the address + immHalfSplitoff
            imm = next((x[1] for x in i.operands if x[0] == "imm"), None)
            if imm is None:
                tr.fail(i, f"R5: {i.opcode} without its immediate offset")
            coords += self._addr(tr, i, _mem(i), what, plus=imm)
        loc = tr.loc()
        # in a maybe arm (interp.Translator._maybe_arms, KIR change 45): true or "arm"
        maybe = (
            {} if tr.tmem_maybe is None else {"maybe": tr.tmem_maybe.get(id(i), True)}
        )
        _per_warp(tr, coords, lambda v, w, j: {
            "op": "event", "ev": "tmem", "inst": inst, "warp": j(w),
            "rects": [_rect("data", inst == "st", v[k], nlanes, v[k + 1], ncols, j)
                      for k in range(0, len(v), 2)], "site": "", **maybe, "loc": loc,
        }, what)  # fmt: skip

    def _cp(self, tr: interp.Translator, i, mn: str) -> None:
        if mn.startswith("tcgen05.shift."):
            shape, ncols, what = None, 8, "tcgen05.shift"
        else:
            shape = mn.split(".")[3]
            ncols, what = _CP_COLS.get(shape), "tcgen05.cp"
            if ncols is None:
                tr.fail(
                    i, f"R5: {i.opcode} (cp shapes in the table: {sorted(_CP_COLS)})"
                )
        lane, col = self._addr(tr, i, _mem(i), what)
        if shape is None:  # shift: every lane, whatever the address's lane
            lane = E.const(0, 32)
        mask = _pair_mask(tr, i, mn)
        loc = tr.loc()
        self._one_thread(tr, i, [lane, col] + ([mask] if mask is not None else []), lambda v, j: {
            "op": "event", "ev": "tmem", "inst": "cp", "warp": j(E.const(tr.w0, 32)),
            "rects": [_rect("data", True, v[0], 128, v[1], ncols, j)],
            **({"cta_mask": j(v[2])} if mask is not None else {}), "site": "", "loc": loc,
        }, what)  # fmt: skip

    def _mma(self, tr: interp.Translator, i, mn: str) -> None:
        if mn.startswith("tcgen05.mma.ws."):  # (no TMEM footprint model)
            tr.fail(i, f"R5: {mn} (the weight-stationary MMA is not in the table)")
        kind = re.search(r"kind::(\w+)", mn)
        kind = kind.group(1) if kind else "?"
        bs = kind in _BLOCK_SCALED
        ncta = 2 if "cta_group::2" in mn else 1
        idesc = tr.operand(i, 3, 32)
        n_f = None if isinstance(idesc, interp.Data) else _field(idesc, 17, 6)
        m_f = None if isinstance(idesc, interp.Data) else (
            _field(idesc, 27, 2) if bs else _field(idesc, 24, 5))  # fmt: skip
        if n_f is None or m_f is None:
            tr.fail(
                i,
                "R5: tcgen05.mma instruction descriptor whose shape bits are not known",
            )
        m, n = m_f << (7 if bs else 4), n_f << 3
        if (m, ncta) not in (
            (64, 1),
            (128, 1),
            (128, 2),
            (256, 2),
        ) or not 8 <= n <= 256:
            tr.fail(i, f"R5: tcgen05.mma.cta_group::{ncta}.kind::{kind} {m}x{n} (only M = 64 or "
                       "128 with cta_group::1, M = 128 or 256 with cta_group::2, N <= 256)")  # fmt: skip
        # M = 64: lanes [L + 32q, +16) of each quarter q (half sub-partitions), else all 128
        quarters = (0, 32, 64, 96) if m == 64 else None
        lane, col = self._addr(tr, i, i.operands[0], "tcgen05.mma D")
        d_cols = n // 2 if (m, ncta) == (128, 2) else n  # ops_tmem._d_cols
        operands, shapes = [lane, col], [("d", True, d_cols)]
        if i.operands[1][0] == "mem":  # A from TMEM
            operands += self._addr(tr, i, i.operands[1], "tcgen05.mma A")
            shapes.append(("a", False, 8))
        if bs:
            for k, ncols in ((4, 4), (5, 4 * -(-n // 128))):
                operands += self._addr(tr, i, i.operands[k], "tcgen05.mma SF", sf=True)
                shapes.append(("sf", False, ncols))
        mask = _pair_mask(tr, i, mn)
        if mask is not None:
            operands.append(mask)
        loc, site = tr.loc(), self._site(tr, i)
        self._one_thread(tr, i, operands, lambda v, j: {
            "op": "event", "ev": "tmem", "inst": "mma", "warp": j(E.const(tr.w0, 32)),
            "rects": [r for k, (u, wr, nc) in enumerate(shapes) for r in (
                [_rect(u, wr, v[2 * k], 128, v[2 * k + 1], nc, j)] if quarters is None or u == "sf"
                else [_rect(u, wr, _plus(v[2 * k], q), 16, v[2 * k + 1], nc, j) for q in quarters])],
            **({"cta_mask": j(v[-1])} if mask is not None else {}), "site": site, "loc": loc,
        }, "tcgen05.mma")  # fmt: skip

    def _alloc(self, tr: interp.Translator, i) -> None:
        n = tr.operand(i, 1, 32)
        u = None if isinstance(n, interp.Data) else tr.uniform(n)
        if u is None or not E.is_const(u):
            tr.fail(i, "R2: tcgen05.alloc with a non-constant column count")
        if tr.loops:
            tr.fail(i, "R2: tcgen05.alloc inside a loop")
        uni, var = tr.split_mask()
        act = tr.active(var)
        if act is None:
            tr.fail(i, "R2: tcgen05.alloc under a runtime lane condition")
        if act:  # warp-collective: one allocation per issuing warp (top())
            r = self._role(tr)
            prev = r.allocs.get(id(i))
            threads = frozenset(act) | (prev[0] if prev else frozenset())
            r.allocs[id(i)] = (threads, u[2], tr.loc(), tr.w0)
            # (an allocation under a runtime condition publishes nothing: P1._published)
            on_every_run = E.is_const(uni, 1) and not tr.uconds
            after = self._barrier_after(tr, i) if on_every_run else None
            r.alloc_at[id(i)] = (_slot(tr, i.operands[0]), _id(after))

    def _addr(
        self, tr: interp.Translator, i, op, what: str, sf: bool = False, plus: int = 0
    ) -> list:
        """[lane, column] (i32) of the TMEM address operand [a + off] (ISA: lane in bits
        31-16, column in 15-0), plus `plus` (16x32bx2's second access); an SF address
        without its byte bits 30-31."""
        a = tr.k.mem.address(tr, op)
        if isinstance(a, interp.Data) or a is None:
            origin = a.origin if a is not None else "an undefined register"
            tr.fail(
                i,
                f"R1: {what}: data value from {origin} used as a TMEM address (slice soundness)",
            )
        kind = "zero"
        if TMEM_BASE in E.free_vars(a):  # relative to the allocation: its offset
            from .mem import peel  # (it imports this module)

            p = peel(a)
            if p is None and E.width(a) == 32:
                p = peel(_low32(a))  # 64-bit arithmetic on the 32-bit address
            if p is None or p[0][2] != TMEM_BASE or E.reserved(p[1]):
                tr.fail(
                    i,
                    f"R1: {what}: an address that is no offset from the TMEM allocation's",
                )
            a, kind = p[1], "relative"
        elif E.reserved(a):
            tr.fail(i, f"R1: {what}: a memory address used as a TMEM address")
        self._role(tr).accessed = True
        self._role(tr).bases.add(kind)
        a = E.resize(a, 32, False)
        if plus:
            a = E.bin("add", a, E.const(plus, 32))
        if sf:
            a = E.bin("and", a, E.const(0x3FFFFFFF, 32))
        return [E.bin("lshr", a, E.const(16, 32)), E.bin("and", a, E.const(0xFFFF, 32))]

    def _one_thread(
        self, tr: interp.Translator, i, operands: list, build, what: str
    ) -> None:
        """A cp/shift/mma: issued by one thread of the role's only warp (the elected lane
        or a fixed thread), its operands the same in every lane (ops_tmem.one_warp_event)."""
        if tr.nw != 1:
            tr.fail(
                i,
                f"R6: {what} in a role of {tr.nw} warps (the landing rule needs the issuing thread)",
            )
        _uni, var = tr.split_mask()
        act = tr.active(var)
        if act is None:
            tr.fail(
                i, f"R6: {what} under a lane condition that depends on runtime values"
            )
        if not act:
            return
        if len(act) != 1:
            tr.fail(i, f"R6: {what} issued by {len(act)} threads")
        if any(tr.uniform(e) is None for e in operands):
            tr.fail(i, f"R6: {what}: an operand varies across the lanes of the warp")
        r = self._role(tr)
        r.async_ops = True
        r.issuers.setdefault(_issuer(var, act), tr.loc())
        tr.thread_event(operands, build)

    def _site(self, tr: interp.Translator, i) -> str:
        """The closest preceding location in another file (ops_tmem.site_of over the
        loc history; here the static instruction order): the kernel line that reached the
        DSL helper an MMA is located in ("" under DSL 4.4.2, whose PTX names one file)."""
        instrs = tr.k.fn.instructions()
        if not self._index:
            self._index = {id(x): k for k, x in enumerate(instrs)}
        here = tr.loc(i).rsplit(":", 1)[0]
        for k in range(self._index[id(i)] - 1, -1, -1):
            loc = tr.k.locs.get(id(instrs[k]), "unknown")
            if loc != "unknown" and loc.rsplit(":", 1)[0] != here:
                return loc
        return ""


# ------------------------------------------------------------------ helpers


def _low32(e):
    """A 32-bit expression equal to e (32 bits) with its truncations of 64-bit sums,
    differences and products taken apart (trunc(x op y) = trunc(x) op trunc(y) modulo 2^32,
    trunc(ext(x)) = x), so that a TMEM address LLVM computes as trunc(zext(base + o) + p)
    reads as base + o + trunc(p): the same 32 bits."""
    if e[0] == "trunc" and E.width(e) == 32:
        return _low32_of(e[2])
    kids = E.children(e)
    return E.rebuild(e, [_low32(x) for x in kids]) if kids else e


def _low32_of(x):
    """The low 32 bits of the 64-bit expression x (_low32)."""
    if E.is_const(x):
        return E.const(x[2], 32)
    if x[0] == "bin" and x[2] in ("add", "sub", "mul"):
        return E.bin(x[2], _low32_of(x[3]), _low32_of(x[4]))
    if x[0] == "ext" and E.width(x[3]) == 32:
        return _low32(x[3])
    return E.trunc(_low32(x), 32) if E.width(x) > 32 else _low32(x)


def _r10(translators: list, roles: list, convert: bool = False) -> None:
    """R10: each role issues its cp/mma by one kind of thread K (the elected lane, the
    other lanes of an elect.sync, a fixed lane; _issuer). P1-1 takes a commit_arrive as
    covering its role's earlier cp/mma, which a commit by K does (ISA tcgen05.commit: the
    mbarrier tracks the async tcgen05 operations of the executing thread). A commit by
    another kind of thread (a fixed lane, where the cp/mma are the elected lane's: which
    lane elect.sync elects is unspecified) covers none of them unless its thread is K's,
    so it becomes a plain `arrive` at the commit: what it is where the threads differ
    (nothing to track); where they are one thread it arrives later, after the MMAs, which
    only adds orders, so a spec that holds with the arrive holds then too. Noted. Refused:
    cp/mma by several kinds of thread, and such a commit to another CTA (a cta_mask) or
    by threads that depend on runtime values.

    `convert` (P1.r10, before mem.barriers counts each role's arrivals): only the
    conversions, in the roles nothing here refuses; the refusals and the note come with
    top(). A commit arrives once per issuing thread, so the arrive it becomes is counted
    with the role's arrives (its threads_per_issue divides that count, mem._issue_counts),
    not taken as one issue of threads_per_issue threads."""
    for tr, r in zip(translators, roles):
        if not r.async_ops:
            continue
        name = f"warps{tr.w0}_{tr.w0 + tr.nw - 1}"
        if len(r.issuers) > 1:
            if convert:
                continue
            raise interp.Unsupported("tcgen05.mma", ", ".join(sorted(set(r.issuers.values()))),
                                     f"R10: role {name} issues its cp/mma by different threads "
                                     "(elected lane, the other lanes of an elect.sync, fixed lane)")  # fmt: skip
        k = next(iter(r.issuers))
        other = [(who, st, loc) for who, st, loc in r.commits if who != k]
        bad = [
            (st, loc)
            for who, st, loc in other
            if who is None or st is None or "cta_mask" in st
        ]
        if bad and convert:
            continue
        for _st, loc in bad[:1]:
            raise interp.Unsupported("tcgen05.commit", f"{loc}, {r.issuers[k]}",
                                     f"R10: role {name} issues its cp/mma and a commit to "
                                     "another CTA or by threads that depend on runtime "
                                     "values by different threads")  # fmt: skip
        for _who, st, _loc in other:
            st["ev"] = "arrive"  # (refused above otherwise: st is not None)
        if other and not convert:
            locs = ", ".join(sorted({loc for _w, _s, loc in other}))
            tr.k.notes.append({"loc": locs, "msg": (
                f"R10: role {name}'s commits at {locs} are issued by another thread than its "
                f"cp/mma ({_who_text(k)}); P1-1 takes them as covering none of them (plain "
                "arrives): they cover them only where that thread is the cp/mma's, e.g. "
                "where elect.sync elects it, which the PTX ISA does not specify")})  # fmt: skip


def _who_text(who) -> str:
    """An _issuer, in words."""
    if who == "elect":
        return "the elected lane of an elect.sync"
    if who == "not elect":
        return "the other lanes of an elect.sync"
    return f"thread(s) {', '.join(map(str, who))} of the role"


def _mem(i):
    return next(op for op in i.operands if op[0] == "mem")


def _id(x):
    return None if x is None else id(x)


def _slot(tr: interp.Translator, op):
    """(region, byte offset) of the shared address operand op if it is a shared symbol plus
    an offset that is one constant in every thread of the role, else None."""
    from .mem import peel  # (it imports this module)

    a = tr.k.mem.address(tr, op)
    p = None if isinstance(a, interp.Data) else peel(a)
    if p is None or not p[0][2].startswith("%s:"):
        return None
    u = tr.uniform(p[1])
    return (tr._region(p[0][2][3:]), u[2]) if u is not None and E.is_const(u) else None


def _orders(tr: interp.Translator, x, mn: str, written: set) -> bool:
    """Barrier sync x (bar/barrier.sync or .red, _named_bar's operands) returns only once
    every thread that runs its block arrived, the allocating warp too: it is unguarded,
    with no thread count (every thread of the CTA) or a constant one of at least the
    threads of tr's role before a P1 split (every thread that may run the block).
    `written`: the registers written after x in its block (a count read from one of them
    is unknown here)."""
    if x.guard is not None:
        return False
    red = ".red." in mn
    k = 2 if red else 1  # the count; barrier.red's last operand is its predicate
    if k >= len(x.operands) - (1 if red else 0):
        return True
    if x.operands[k][0] == "reg" and x.operands[k][1] in written:
        return False
    n = tr.operand(x, k, 32)
    u = None if isinstance(n, interp.Data) else tr.uniform(n)
    return u is not None and E.is_const(u) and u[2] >= 32 * tr.onw


def _plus(e, k: int):
    """The i32 e + k (e for k = 0)."""
    return e if k == 0 else E.bin("add", e, E.const(k, 32))


def _rect(use, write, lane, nlanes, col, ncols, j) -> dict:
    return {"use": use, "write": write, "lane": j(lane), "nlanes": nlanes, "col": j(col),
            "ncols": ncols}  # fmt: skip


def _field(e, lo: int, n: int):
    """Bits [lo, lo + n) of the i32 e if every one is known (expr._bit), else None."""
    v = 0
    for k in range(n):
        b = E._bit(e, lo + k)
        if b is None or not E.is_const(b):
            return None
        v |= b[2] << k
    return v


def _may_order(mn: str) -> bool:
    """Instruction mn may be an event of P1-2 or P1-3 or order one (_MAY_ORDER; a load,
    store or atomic of shared memory or of a generic address)."""
    if mn.startswith(("ld.", "st.", "atom.", "red.")):
        return not any(s in mn for s in _OTHER_SPACES)
    return mn.startswith(_MAY_ORDER)


def _rendezvous(mn: str) -> str | None:
    """The kind of rendezvous mn takes part in (its threads pair by count): a warp sync
    (bulk.WARP_SYNC, by its mnemonic) or the cluster barrier's arrive ("cluster"). A cluster
    wait has none: every barrier.cluster operation is one of every thread of the role
    (cluster.py `_cluster_barrier` refuses one of part of it), so no subset's wait pairs."""
    if mn in bulk.WARP_SYNC:
        return mn
    return "cluster" if mn.startswith("barrier.cluster.arrive") else None


def _full_mask(tr: interp.Translator, i, mn: str) -> bool:
    """bar.warp.sync / elect.sync i names every lane in its member mask (bulk.warp_sync)."""
    k = bulk.WARP_SYNC[mn]
    if k >= len(i.operands):
        return False
    m = tr.operand(i, k, 32)
    return not isinstance(m, interp.Data) and E.is_const(m, -1)


def _issuer(var, act):
    """Who issues an event under the thread-varying mask `var`: "elect" (the elected lane
    of an elect.sync over the full warp: the same lane for every elect.sync of the warp,
    ISA elect.sync), "not elect" (the warp's other lanes, under a negated elect symbol) or
    the issuing threads (threads() indices; None if unknown)."""
    cs = [c for c in interp._conjuncts(var) if interp._bare_elect(c)]
    if cs:
        return "elect" if any(map(E.is_elect, cs)) else "not elect"
    return tuple(act) if act is not None else None


def _pair_mask(tr: interp.Translator, i, mn: str):
    """The CTA mask of a cta_group::2 access, both CTAs of the issuing CTA's pair
    (cluster.pair_mask); None for cta_group::1."""
    if "cta_group::2" not in mn:
        return None
    if tr.k.ncta % 2:
        tr.fail(
            i, f"R5: {mn.split('.')[1]} cta_group::2 without a cluster of CTA pairs"
        )
    return cluster.pair_mask(tr)


def _per_warp(tr: interp.Translator, operands: list, build, what: str) -> None:
    """One event per issuing warp (ops_tmem.per_warp_event): every lane of an issuing
    warp active, the operands uniform in each warp. build(values, warp, to_json) -> KIR
    statement. A `for` over the role's warps when every warp issues it, else one event per
    issuing warp."""
    uni, var = tr.split_mask()
    act = tr.active(var)
    if act is None:
        tr.fail(
            tr.cur, f"R6: {what} under a lane condition that depends on runtime values"
        )
    if not act:
        return
    warps = sorted({k // 32 for k in act})
    if any(sum(1 for k in act if k // 32 == w) != 32 for w in warps):
        tr.fail(tr.cur, f"R6: {what} with only part of a warp active")
    if any(tr.per_warp(e) is None for e in operands):
        tr.fail(tr.cur, f"R6: {what}: an operand varies across the lanes of a warp")
    loc = tr.loc()
    if len(warps) == 1 or len(warps) != tr.nw:
        for w in warps:
            warp = E.const(tr.w0 + w, 32)
            vals = [
                E.subst(e, {"%warp": warp, "%lane": E.const(0, 32)}) for e in operands
            ]
            tr._emit_under(uni, build(vals, warp, tr.json))
        return
    # Every warp: `for wq in [0, nw)` with the warp wq + w0; the operands' uniform parts
    # are bound before the loop, what the body uses twice at its top (as _thread_loop).
    tr.flush()
    tr._bind_deps([interp._lowered(e) for e in operands])
    t = tr.fresh("wq")
    warp = E.bin("add", E.var(t, 32), E.const(tr.w0, 32))
    m = {"%warp": warp, "%lane": E.const(0, 32)}
    vals = [interp._lowered(E.subst(interp._lowered(e), m)) for e in operands]
    names = dict(tr.names)
    order, shared, _arms, _count = interp._hoistable(vals, names, True)
    body = []
    for x in order:
        if x in shared:
            n = f"{t}_{len(names) - len(tr.names)}"
            body.append(
                {"op": "let", "var": n, "expr": E.to_json(x, names, n), "loc": loc}
            )
            names[x] = n
    body.append(build(vals, warp, lambda e: E.to_json(interp._lowered(e), names)))
    tr._emit_under(uni, {"op": "for", "var": t, "lb": interp._c32(0), "ub": interp._c32(tr.nw),
                         "step": interp._c32(1), "body": body, "loc": loc})  # fmt: skip


def _role_event(tr: interp.Translator, stmt: dict, what: str) -> None:
    """An event of the whole role (tcgen05.wait, named barriers): every thread of the role
    executes it, under thread-uniform conditions only (ops_tmem.role_event)."""
    uni, var = tr.split_mask()
    act = tr.active(var)
    if act is None or (act and len(act) != 32 * tr.nw):
        tr.fail(
            tr.cur,
            f"R7: {what} reached by only part of the role (or under a runtime lane condition)",
        )
    if act:
        tr._emit_under(uni, stmt)


def _named_bar(tr: interp.Translator, i, mn: str) -> None:
    """bar/barrier.sync|arrive id[, count], or bar/barrier.red d, id[, count], c (a sync
    with a result): a named_bar of every thread of the role; count absent, every thread
    of the block (ops_tmem._named_bar_asm, nvvm.barrier)."""
    red = ".red." in mn
    n = len(i.operands) - (1 if red else 0)  # without barrier.red's predicate c

    def value(k: int, what: str) -> int:
        if k >= n:
            return tr.k.block[0]
        e = tr.operand(i, k, 32)
        u = None if isinstance(e, interp.Data) else tr.uniform(e)
        if u is None and not isinstance(e, interp.Data):
            tr.split_per_warp(e)  # one role per run of warps with one value
        if u is None or not E.is_const(u):
            tr.fail(i, f"R7: named barrier {what} is not a constant")
        return u[2]

    k = 1 if red else 0  # barrier.red's operand 0 is its result
    bid, count = value(k, "id"), value(k + 1, "thread count")
    if count <= 0 or count % 32:
        tr.fail(
            i,
            f"R7: named barrier thread count {count} is not a positive multiple of 32",
        )
    sync = red or ".sync" in mn
    p1 = tr.k.p1
    if p1 is not None and tr.active(tr.split_mask()[1]):  # (P1._published)
        p1._role(tr).bars.append((id(i), bid, count, sync and not red, bool(tr.loops)))
    _role_event(tr, {"op": "event", "ev": "named_bar", "id": interp._c32(bid),
                     "count": interp._c32(count), "sync": sync, "loc": tr.loc()},
                f"{mn.split('.')[0]}.{'sync' if sync else 'arrive'}")  # fmt: skip
