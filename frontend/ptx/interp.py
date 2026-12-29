# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Translation of one role of a PTX kernel into KIR statements.

The IR-agnostic core of frontend/cute/interp.py (thread model, slots and families,
masks, emitters, partition refinement), driven by the region tree of regions.py instead
of scf ops. A role is a contiguous warp range [w0, w0 + nw) running the same code; it is
translated with WARP and LANE symbolic. A branch whose condition is uniform within each
warp but differs between warps of the range raises SplitWarps when the kernel's policy
splits (CuTe: roles warps<a>_<b>), and the caller translates each part again, from the
warp-specialize capture state the abandoned translation started from
(Kernel.restore_captures, translate.split_role); otherwise
(Triton: the roles are the warp-specialize partitions) such a branch is a mask.

Registers are mutable slots, not SSA values: `env` maps each register to
  * an integer expression (expr.py) at the register's width: thread-varying ones over
    LANE/WARP/elect symbols, addresses over the reserved bases of mem.py;
  * Data(origin): a value the model drops (floats, shared-memory contents, data loads,
    an address transformed by more than adds and selects, e.g. a tcgen05 smem
    descriptor: its value depends on where the buffer is; but not a mask that keeps the
    bits the symbol's alignment does not fix, cluster.masked; AddrBits keeps such an
    address's expression for the bit operations that may give the address back).
    Data reaching a root (an event operand, a branch condition, an address, a predicate,
    a barrier field, a work anchor) is the slice soundness error, named by its origin.
    WarpData is Data known to be the same in all lanes of each warp (a vote.sync of
    data, and integer operations of it with values uniform per warp): a branch on it
    keeps each warp together (Translator._inert).
Nothing is emitted for a value until a root needs it (so dead integer code costs
nothing): then each thread-uniform subexpression an instruction computed is bound by a
`let` at that instruction's loc, before the root. Bindings are scoped like KIR
variables: one made inside an `if` branch or a loop body is forgotten after it. A node
whose evaluation can stop the run (a metadata load, a division by a value that may be
zero; expr.unsafe) is never bound ahead of a `select` arm holding it: KIR evaluates only
the chosen arm, and the arm is what a predicate or a divergent branch guarded.

Control flow (regions.py). An If with a thread-uniform condition is a KIR `if`; the
registers live at its join that differ get `select(c, then, else)` or, when a value uses
a name bound inside its branch, a slot assigned in both branches. A thread-varying
condition is a mask: both branches are translated in place, events carry the mask,
registers merge by select, and partial operations and metadata loads under the mask have
their operand replaced where it is false. A predicated instruction is a one-instruction
mask region. A Loop is a KIR `for` if it is an exact signed-i32 counted loop with
constant bounds (_counted), else a `while` on an exit flag with the policy's max_iters
(a loop some of whose edges some of its threads take: a divergent loop, run_loop):
the registers it writes that are live at its header or exit are carried in slots (kinds
widened, and the trailing zeros of a slot narrowed, to a fixed point;
assigned in parallel at every back edge and exit edge), and an exit edge clears the
flag. A register merged at an `if`'s join in a variable keeps the trailing zeros both arms'
values share. A register the body writes before reading it, read only after the loop, starts its
slot at any value (Data after the loop if the body makes it data); after the loop it is
the loop-invariant value every edge leaves it at, if there is one. A Wait is one `wait`
event per role.

Events execute once per issuing thread (frontend/cute/interp.py's rules): a single event
when one thread issues it, else a `for` over the role's threads with the thread's mask
as an `if` (consecutive ones share the loop); waits and inits once per role, arrivals
counted. Under the Triton policy a global access of several threads is one event over
them (mem_event). The holes of the CuTe frontend are closed:
  H1 the elect check is on the final event mask: under an elect symbol every other
     conjunct must be the same in every lane of a warp, and the operands must not depend
     on the lane;
  H2 elect symbols stay symbolic through merges (select); a value depending on the
     elected lane is never judged uniform (a branch on it is a mask), and one that would
     be an event operand or need a per-thread slot is refused rather than made concrete
     (lane 0);
  H3 full-mask elect/shfl/vote need every lane of each executing warp active (asserted
     per warp when the mask depends on runtime values).
"""

import itertools
import math
import re
from dataclasses import dataclass, field
from typing import NoReturn, TYPE_CHECKING

from . import cfg as C, expr as E, ops, parse, regions as R

if TYPE_CHECKING:  # mem.py, tmem.py and gsev.py import this module
    from .gsev import State as GState
    from .mem import Memory
    from .tmem import P1

_LANES = tuple(range(32))
# Entries of a translator's substitution memos (Translator.memo) beyond which they are
# dropped.
_MEMO_MAX = 2_000_000
# A capture byte no earlier part of a split role stored (Translator._capture_store).
_ABSENT = object()
# The op-table rows that write shared memory (re.match patterns of the mnemonic, first
# match) and the kind of each write (shared_write), on which every model of those writes
# dispatches: the warp-specialize captures (Translator._shared_drop and _capture_write;
# TMA tensor loads in tma.py; mbarrier objects by their arrays, after every role, in
# check_capture_barriers), the P1-2 events (bulk.execute; TMA tensor loads and
# tensormap.replace in tma.py, mbarrier objects in bulk.finish, an mbarrier.inval's object
# in sync.py) and the tensormap staging buffers (tma.py, tma.CLOSE_ALL).
# tests/ptx/test_captures.py checks the op table against them and that each kind reaches
# the cp.async group operations, which exchanges follow (xchg.cp_async_sync)
_CP_ASYNC_SYNC = ("cp.async.commit_group", "cp.async.wait_group", "cp.async.wait_all")

# the captures and P1-2, tests/ptx/test_tma.py that each closes the staging buffers.
SHARED_WRITERS = (
    (r"st\.shared$", "st.shared"),  # drops (Translator._shared_drop): the first three
    (r"stmatrix", "stmatrix"),
    (r"(atom|red)\.shared\.", "atom.shared"),
    # a generic st/atom/red: at a shared address
    (r"st$|(atom|red)\.(add|and|cas|dec|exch|inc|max|min|or|xor)$", "generic"),
    (r"cp\.async\.(ca|cg)\.shared", "cp.async"),
    # bulk copies and reduces into (another CTA's) shared memory, then bulk loads
    (
        r"cp\.async\.bulk\.shared::cluster\.shared|cp\.reduce\.async\.bulk\.shared",
        "bulk.cluster",
    ),  # fmt: skip
    (r"cp\.async\.bulk\.shared", "bulk.load"),
    (r"(st|red)\.async\.shared", "st.async"),
    (r"red\.shared::cluster\.", "red.cluster"),  # (no mbarrier: a write, as st.async's)
    (r"cp\.async\.bulk\.tensor\.\dd\.shared", "tma.load"),
    (r"clusterlaunchcontrol\.try_cancel", "clc"),
    (r"tcgen05\.alloc", "tcgen05.alloc"),
    (r"tensormap\.replace\.\w+\.shared$", "tensormap.replace"),
    (r"mbarrier\.inval", "mbarrier.inval"),
    (r"mbarrier\.(init|arrive|expect_tx|complete_tx)|tcgen05\.commit", "mbarrier"),
)
# Translator.env key (no PTX register has this name) of what mem.py knows of the thread's
# local memory; run forgets it at the start of each basic block.
LOCAL = "%local"


class Unsupported(Exception):
    """A construct the frontend cannot translate exactly. `kind`: "gap", refused by
    design (a known limit), or "error", something the case, the dump or LKV must fix."""

    def __init__(self, op: str, loc: str, why: str, kind: str = "gap"):
        super().__init__(f"{op} at {loc}: {why}")
        self.op, self.loc, self.why, self.kind = op, loc, why, kind


class CounterBreak(Exception):
    """In the translation with counter words (Kernel.counters): `word` is no counter (a
    write the pattern does not allow may touch it, `why`); translate.py translates again
    without it."""

    def __init__(self, word: tuple, why: str):
        super().__init__(why)
        self.word, self.why = word, why


class DataRoot(Unsupported):
    """A data value reaches a root (the slice soundness error, Translator.as_int)."""


class SplitWarps(Exception):
    def __init__(self, groups: list):
        super().__init__(f"split into warp groups {groups}")
        self.groups = groups  # [(w0, nw)]


class _Widen(Exception):
    """A loop-carried slot needs a wider kind: translate the loop again."""


class _Divergent(Exception):
    """A loop's edge is taken by some of the threads that run it: translate it again with
    per-thread activity (run_loop, divergent loops)."""


# The events a divergent loop's body may not hold: their semantics need every thread of the
# role, or a protocol the masked iterations do not model (run_loop); a `work` event is the
# role's work item, which a loop that runs while any thread does would repeat.
_SYNC_EVENTS = frozenset(
    {
        "wait",
        "arrive",
        "bar_init",
        "inval",
        "expect_tx",
        "complete_tx",
        "commit_arrive",
        "tma_load",
        "tma_gather4",
        "tma_store",
        "tma_reduce",
        "named_bar",
        "nb_open",
        "nb_rep",
        "tmem",
        "tmem_wait",
        "bulk_store",
        "bulk_commit",
        "bulk_wait",
        "smem_write",
        "smem_read",
        "proxy_fence",
        "tmap_write",
        "warp_sync",
        "handoff_put",
        "handoff_get",
        "gsig",
        "gwait",
        "gclaim",
        "rput",
        "rget",
        "gtake",
        "gdirty",
        "unknown",
        "try_cancel",
        "work",
        "ctr_init",  # the counter words of KIR change 35
        "ctr_add",
        "ctr_wait",
    }
)


@dataclass(frozen=True)
class Data:
    origin: str


@dataclass(frozen=True)
class WarpData(Data):
    """Data that is the same in all lanes of each warp (module doc)."""


@dataclass(frozen=True)
class AddrBits(Data):
    """Data that is an address under bit operations, `expr` the register's value at its
    width: shifts, and / or / xor, integer cvt and mov packs carry it on (Translator._value,
    _from_bits) and the warp-specialize captures store it (_capture_values), so that a
    swizzle of a shared-memory address in a P1-2 pass, a translation with handoff channels
    or one with counter words (KIR change 35; bulk.unswizzle) or bits that all come back to
    their places (expr.unsplit) can give an exact address again; everything
    else reads it as data."""

    expr: tuple = ()


@dataclass(frozen=True)
class Conditional(Data):
    """A value defined only where the 1-bit `cond` holds, an ISA-undefined result elsewhere
    (an unpredicated clusterlaunchcontrol.query_cancel.get_first_ctaid of a response that
    may not be canceled, sync.py): Data, except where its use runs only under `cond`, which
    reads `value` (Translator.operand_value: an open uniform condition or the instruction's
    own uniform guard implies it; a selp that picks it only under `cond`)."""

    value: object = ()
    cond: object = ()


def implies(c, p) -> bool:
    """The 1-bit c implies p: c with each occurrence of the expression p replaced by false
    folds to false (where p does not hold, c does not either). Sound, not complete: a
    condition equivalent to p in another form does not imply it here."""
    return E.is_const(E.subst_node(c, p, E.FALSE), 0)


@dataclass
class Kernel:
    """State shared by the roles of one kernel (mem.Memory holds the memory model)."""

    fn: parse.Function
    mem: "Memory"
    locs: dict  # id(instr) -> KIR loc "path:line"
    block: tuple = (32, 1, 1)
    cluster: tuple = (1, 1, 1)
    max_iters: int = 1 << 16
    split: bool = True  # SplitWarps (CuTe role naming) or masks (Triton partitions)
    vectorize: bool = False  # memory events over the threads as one TExpr (Triton)
    work: dict = field(default_factory=dict)  # id(instr) -> [anchor site]
    work_fields: tuple = ()
    work_mode: str = "gate"  # "gate" (the TTGIR rule) or "each" (the CuTe rule)
    work_per: dict = field(default_factory=dict)  # field -> tensors segmented per it
    # expression -> (loc, line) of its instruction, for the expressions that read no
    # variable of a role (Translator.origins)
    origin: dict = field(default_factory=dict)
    # Policy `det` (a P0 KIR of a case with `determinism`, kir.md change 51): the write events
    # carry `red` and `nondet` (mem.py, tma.py); `nondet`: id(store instr) -> (origin, certain),
    # its stored value derives from a nondeterministic source on every path (certain) or on
    # some (nondet.py, P2-3)
    det: bool = False
    nondet: dict = field(default_factory=dict)
    srclocs: dict = field(default_factory=dict)  # id(instr) -> (source path, line)
    elects: dict = field(default_factory=dict)  # id(elect.sync) -> its elect symbol
    p1: "P1 | None" = None  # the P1 pass's events (translate.py, tmem.py), else None
    # id(the first case's setp of a lowered brx.idx) -> (targets, line) (cfg.py)
    switches: dict = field(default_factory=dict)
    # Warp-specialize captures (a kernel with a dispatch; else None): (shared symbol,
    # byte) -> the byte the default stored there before its first fork barrier (an
    # 8-bit expression), or None if unknown (Translator._capture_store)
    captures: dict | None = None
    # id(instr) -> (its block's instructions, its index there), made by the first
    # Translator._warp_load that needs it
    warp_load_pos: dict | None = None
    # The policy's `data_pred_ok` (tensors whose
    # data-predicated st.global runs as if always taken, Translator._write_only_output) and
    # the ones that did: tensor -> (opcode, loc) of the first such store
    data_pred_ok: frozenset = frozenset()
    data_pred_writes: dict = field(default_factory=dict)
    # Findings that block no verdict, {"loc", "msg"} each (Translator.check_aligned_paths;
    # KIR top-level `notes`, kir.md change 27)
    notes: list = field(default_factory=list)
    # (footprint, the captures it was assumed to miss) of the asynchronous or other-CTA
    # shared writes reported so far, by (instruction, role, its warps): a byte the default
    # stores later is not a known capture there (_capture_clobber, _capture_store); a role
    # translated again replaces the entries of its writes (the last translation is the KIR's)
    capture_dirty: dict = field(default_factory=dict)
    # (shared symbol, byte) of the captures a worker read as known (check_capture_barriers;
    # not empty: some worker read a capture, _capture_clobber)
    capture_forwarded: set = field(default_factory=set)
    # (shared symbol, offset) of the response of every try_cancel translated so far
    # (sync.py): an ld.shared.v2.b64 there reads a CLC response's halves
    clc_responses: list = field(default_factory=list)
    # response address -> the ranks in the cluster of the CTAs whose try_cancel without
    # .multicast::cluster::all writes it there (sync.py: only those may query it)
    clc_local: dict = field(default_factory=dict)
    # A dispatch that may run no round (cfg.py, item rounds): ((G, F), ...) of
    # cfg.Dispatch.gate (nested decisions in path order), and the condition under which
    # the default takes the round's side of each, values of the launch the default records
    # at each G (Translator.record_gate: gate_conds, by decision) and their conjunction,
    # `gate`, which each worker's region runs under (run_gated)
    gate_at: tuple | None = None
    gate: tuple | None = None
    gate_conds: dict = field(default_factory=dict)
    # Handoffs through shared memory (KIR change 17, frontend_ptx.md "Handoffs"): the
    # bytes (region, lo, hi) a store may put as a channel -> the roles storing them
    # (Translator._handoff_store, every translation), the bytes a load after a wait may
    # get -> the roles loading them (Translator._handoff_load, the first translation),
    # and in the translation with channels (translate.py) each channel's name ->
    # (region, lo, hi, putter role, n): n the elements of a ring (4 bytes each, read and
    # written at their index), 0 for one value in every word. A ring's bytes are those of
    # the stores at a dynamic offset with static bounds (handoff_rings,
    # Translator._ring_rows) and of the records (several words stored together, at a
    # constant offset or a dynamic one with static bounds: Translator._record_put), its
    # loads by the constant of their offset or their bounds (handoff_ring_loads,
    # Translator._ring_load_rows, Translator._record_get).
    handoff_cands: dict = field(default_factory=dict)
    handoff_loads: dict = field(default_factory=dict)
    handoffs: dict | None = None
    handoff_rings: set = field(default_factory=set)
    # a ring's stage stride S (bytes from one stage's word to the next, its elements the
    # words lo + k S): rows -> S, None where its puts disagree (translate._channels)
    handoff_ring_steps: dict = field(default_factory=dict)
    handoff_ring_loads: dict = field(default_factory=dict)
    # handoff rings in the CTA's own words of a sync tensor (gring.py): (tensor, A, B, W) ->
    # the roles that store them / load them after a wait; every launch record's grid
    gring_cands: dict = field(default_factory=dict)
    gring_loads: dict = field(default_factory=dict)
    gring_grids: list = field(default_factory=list)
    # plain reads of sync words (mem.py _sync_read): tensor -> {constant element offset:
    # (opcode, loc) of the first such read}; translate.py _check_sync_reads
    sync_reads: dict = field(default_factory=dict)
    # the bytes (region, lo, hi) a ring load at a dynamic offset may read by its bounds
    # (Translator._ring_bounds) -> the roles loading them, and (region, c) of one without
    # bounds (c the constant of its offset) -> the roles loading it: the rings of one
    # putter each that follow one another from the one holding lo (or c), inside those
    # bytes, are each a channel (translate._channels), read through the one holding the
    # load's element (Translator._ring_chain)
    handoff_ring_spans: dict = field(default_factory=dict)
    handoff_ring_open: dict = field(default_factory=dict)
    # id of a regions.Loop -> {register: the loop's instructions that write it}
    # (Translator._syntactic_step)
    loop_defs: dict = field(default_factory=dict)
    gsync: "GState | None" = (
        None  # policy gsync: global synchronization events (gsev.py)
    )
    # policy protocols: proto.Region by index, and what the roles' translations recorded
    protocols: dict = field(default_factory=dict)
    protocol_records: dict = field(default_factory=dict)
    # Counter words (KIR change 35, frontend_ptx.md "Control flow"): (region, byte offset)
    # -> name in the translation with counters (translate.py), and the words that spins on
    # shared memory read (run_spin), the candidates of that translation
    counters: dict = field(default_factory=dict)
    counter_cands: set = field(default_factory=set)
    # Shared-memory exchanges within a role (xchg.py, frontend_ptx.md "Exchanges"): the
    # translation follows each role's st.shared / ld.shared thread by thread
    exchanges: bool = False
    # ... and, translated again (xchg.Protect), the bytes they read that writes without
    # static bounds of other roles, or asynchronous ones, are assumed to miss: (reading
    # role's (first warp, warps), region, lo, hi)
    xchg_protect: tuple = ()
    # ... and in the P0-6 pass (nbar.py), the bytes the P0 translation's exchanges read
    # where its check passed (translate.Facts.xchg_used), the only ones that pass reads
    # through an exchange (xchg.check_used); None in the P0 translation
    xchg_used: dict | None = None
    # ... and the relays between the parts of a role split by warps (xchg.py, "Relays"):
    # the elements translated again as relay slots (xchg.relay_key's), and those a part
    # read without a value that a relay may give (translate.py: translated again with them)
    xchg_relays: tuple = ()
    xchg_wants: set = field(default_factory=set)

    @property
    def ncta(self) -> int:
        """The CTAs of a cluster."""
        return math.prod(self.cluster)

    def capture_state(self) -> tuple:
        """A copy of the warp-specialize capture state: (captures, capture_dirty,
        capture_forwarded). A translation of a role starts from it (Translator.caps0)."""
        caps = None if self.captures is None else dict(self.captures)
        return caps, dict(self.capture_dirty), set(self.capture_forwarded)

    def restore_captures(self, state: tuple) -> None:
        """The capture state back to `state` (capture_state), in place: a translation that
        an interp.SplitWarps abandons (translate.split_role) leaves no capture, dirty
        footprint or forwarded byte of its own, so the parts start where it started."""
        caps, dirty, fwd = state
        if self.captures is not None and caps is not None:
            self.captures.clear()
            self.captures.update(caps)
        self.capture_dirty.clear()
        self.capture_dirty.update(dirty)
        self.capture_forwarded.clear()
        self.capture_forwarded.update(fwd)


# An mbarrier event awaiting its array (mem.Memory.barriers): the KIR event (bar and idx
# filled in then), the shared-memory symbol, the constant part `const` of the slot's byte
# offset and the KIR JSON of the rest divided by 8 (None for a constant offset; bound in
# the role's scope at the event), the interval of the offset (CuTe array splitting), the
# issuing thread count of an arrive (None when counted inside a thread loop), and for a
# bar_init its offset, its source line (path, line) and the key its array is split by;
# `readings`: the other readings of the offset, for an offset whose own constant is no
# initialized mbarrier (mem._resolve; Translator._readings), each (condition JSON or None,
# ((constant, rest JSON) per arm)): the offset counting the entry constants of the
# induction variables in it (Translator.slot_iv), then the two arms of a select on a
# thread-uniform condition in its top-level sum; `select`: (condition, the event of the
# second arm) of a select between two arrays, wrapped in an `if` by Memory.barriers;
# `forks`: the role's fork barriers before the event (sync.finish, KIR change 44).
@dataclass
class BarrierUse:
    event: dict
    sym: str
    const: int
    rest: dict | None
    rng: tuple | None
    issuers: object
    loc: str
    init: int | None = None
    srcloc: tuple | None = None
    key: tuple = ()
    readings: tuple = ()
    select: tuple | None = None
    forks: int = 0
    # a bar_init's count without the role's lets (its value inline), or None where it has
    # no such form: the KIR barrier's count (mem.Memory.barriers; change 49)
    count: dict | None = None


def _whole(bs: list, w: int):
    """v if the w // 8 bytes bs are the bytes of one w-bit value v, as _capture_values takes
    them apart (byte j: trunc(v >> 8j, 8)), else None."""
    if w <= 8 or len(bs) != w // 8 or bs[0][0] != "trunc" or E.width(bs[0][2]) != w:
        return None
    v = bs[0][2]
    for j, b in enumerate(bs[1:], 1):
        x = b[2] if b[0] == "trunc" else None
        if (
            x is None
            or x[0] != "bin"
            or x[2] != "lshr"
            or x[3] is not v
            or not E.is_const(x[4], 8 * j)
        ):
            return None
    return v


def _bytes_value(bs: list, w: int):
    """The w-bit value of the bytes bs (the low byte first). The bytes of one value (_whole)
    that holds the TMEM allocation's address (tmem.TMEM_BASE) give that value: it is not
    taken apart."""
    whole = _whole(bs, w)
    if whole is not None and "%T:tmem" in E.free_vars(whole):
        return whole
    v = E.ext(bs[0], w, False) if w > 8 else bs[0]
    for j, b in enumerate(bs[1:], 1):
        v = E.bin("or", v, E.bin("shl", E.ext(b, w, False), E.const(8 * j, w)))
    return v


def _select_leaves(e, limit: int) -> list | None:
    """The constants a tree of selects with constant leaves takes (at most `limit`), or
    None if e is no such tree."""
    if e[0] == "select":
        a = _select_leaves(e[3], limit)
        if a is None:
            return None
        b = _select_leaves(e[4], limit)
        return None if b is None or len(a) + len(b) > limit else a + b
    return [e[2]] if E.is_const(e) else None


def _launch_only(e, params, created) -> bool:
    """e depends on nothing but the launch: no thread variable, no variable of a role
    (one it created), only parameters and the frontend's reserved symbols."""
    return not any(
        E.is_thread_var(v)
        or v in created
        or (v not in params and not v.startswith("%"))
        for v in E.free_vars(e)
    )


@dataclass(eq=False)
class _Loop:
    """An open loop of a translator (Translator.loops): the registers it carries (in a
    class round of the P0-6 pass, nbar.py: every register it writes) and their slots, the
    kinds, trailing-zero caps and seeds a retry narrows (end_iteration), the registers live
    at its header, its exit flag (None for a `for`), the latch test of a counted loop
    (run: the `for` does it), the carried values at its edges (run_loop), its
    induction variable candidates (slot_iv), the step of each carried register that one
    `add r, r, imm` of the loop writes (iv_steps; None once a back edge disagrees) and its
    trip budget (the `while`'s max_iters, a `for`'s trips)."""

    carried: list
    slots: list
    kinds: list
    caps: list
    seeds: list
    live: frozenset
    go: tuple | None = None
    latch: R.If | None = None
    exits: dict = field(default_factory=dict)
    ivs: list | None = None
    steps: list | None = None
    budget: int = 0
    loose: list | None = None
    # The mask the loop was entered under: an edge under it is taken by every thread that
    # runs the loop. A divergent loop's (run_loop) per-thread `act` (the thread runs this
    # iteration) and `cont` (it took a back edge in this iteration) families.
    entry_mask: object = None
    act: tuple | None = None
    cont: tuple | None = None


class Translator:
    # Peeks (regions._peeks) translated as failing, their skipped
    # waits assumed to match (step, run); the P0-6 pass reads try_waits its own way
    peeks_model = True

    def __init__(self, k: Kernel, tree, w0: int, nw: int, name: str, orig=None):
        self.k, self.tree = k, tree
        self.w0, self.nw, self.name = w0, nw, name
        # the role in the handoff channels (Kernel.handoff_cands): its name, or (policy
        # warps, translate._role) its run of warps `warps<w0>_<w1>`
        self.hname = name
        # (first warp, warps) of the role before warp splitting (translate.split_role)
        self.ow0, self.onw = orig or (w0, nw)
        # the capture state this translation starts from (Kernel.capture_state): the
        # captures of the earlier parts of a split role (_capture_store)
        self.caps0 = k.capture_state()
        self.env: dict = {}
        self.stmts: list = []
        self.mask = E.TRUE
        self.nfresh = 0
        self.barriers: list = []
        self.created: list = []  # every KIR variable name made so far, in order
        self.names: dict = {}  # expression -> visible let variable
        self.scopes: list = [[]]  # expressions bound in each open scope
        self.loops: list = []  # open loops (_Loop)
        # per open loop: (the statement list before it, the names defined before it, the
        # index of the scope enclosing it, its body's statement list): where _let puts a
        # loop-invariant binding
        self.hoist: list = []
        self.regions: list = []  # open If branches: (id(node), side) (barrier keys)
        # id(If node) -> its uniform condition (tma.py
        # _Ctx.open_at: a branch of another If on the very same condition, same side)
        self.region_cond: dict = {}
        self.uconds: list = []  # the conditions of the open uniform If arms (the captures)
        # the `%warp == w`, `%lane == l` of the open arms specialized to one thread
        # (_run_masked_arm, value_mask)
        self.spec: list = []
        self.gated = False  # in a worker's region under the dispatch's gate (run_gated)
        self.work_scopes: list = [{}]  # work fields defined in each open region
        self.work_events = 0
        # KIR change 36: (the landing's BarrierUse, an asynchronous handoff_put) pairs, whose
        # put lands on the landing's slot (translate.py copies its bar and idx)
        self.async_puts: list = []
        self.novalue: dict = {}  # `per` field defined without a value -> its first anchor
        self.slot_facts: dict = {}  # slot variable -> known trailing zeros
        # uniform integer slot variable -> the constant part of its entry value, where every
        # edge of its loop adds a constant to it (an induction variable: _loop_once)
        self.slot_iv: dict = {}
        # uniform slot variable (an integer, or an address's offset from its base) -> (its
        # constant entry value, step, width, loop, the loop's trip budget), where every back
        # edge of its loop adds the step (one `add r, r, step` writes it in the loop): a
        # basic induction variable (iv_bounds); after its loop, with loop ("exit", name)
        # and one trip more (its exit value)
        self.iv_steps: dict = {}
        # id(loop) -> the trips its latch test bounds a `while` to (_latch_count, iv_range)
        self.loop_trips: dict = {}
        # slot name -> (entry, step, width, loop, budget) for every uniform slot whose
        # loop's back edges add the step (one `add r, r, step`, or `mov r, t` of one
        # `add t, r, step`, writes it in the loop), whatever its entry, during its loop
        # (a ring's bounds where iv_bounds finds none: _ring_bounds, affine_bounds)
        self.iv_affine: dict = {}
        # the induction variables a bound rested on (iv_bounds, _ring_bounds): a back edge
        # that refutes one of them retranslates its loop, any other only drops it
        # (end_iteration)
        self.iv_used: set = set()
        self.cur = None  # the instruction being translated
        self._inst: dict = {}
        # expression -> (loc, line) of its instruction, for the expressions that read a
        # variable this role made (origins: another role's variables of the same name are
        # others)
        self.origin: dict = {}
        self._local: dict = {}  # expression -> it reads a variable of this role (origins)
        self._memos: dict = {}  # substitution memos shared between expressions (memo)
        self._nmemo = 0  # memo() calls since the memos' size was last checked
        self._tvals: dict = {}  # (%t term, threads) -> its value per thread (_read_once)
        self._uniform_checked: dict = {}  # (id(statement list), mask, uniform) -> list
        self.pending = None  # events not emitted yet (mem_event, thread_event; flush)
        self.uses_clc = False  # sync.py: the role issues or queries CLC
        self.waited: set = set()  # (symbol, offset) of every mbarrier waited on so far
        self.clc_cancels: list = []  # sync.py: (response address, mbarrier) per try_cancel
        self.clc_reads: list = []  # sync.py: ClcResponse.read of every queried response
        self.clc_ring: list = []  # sync.py: response ring sites (_ring_site)
        # Peeks (regions._peeks): the role variables of their flags (_peek_names;
        # translate.py initializes them), and each group's shared symbol
        self.peek_vars: dict = {}
        self.peek_sym: dict = {}
        self.invals: list = []  # sync.py: (symbol, offset, instr) of each elided cycle
        # (instr, what, mask, warp-uniform?) of each execution of a .aligned instruction
        # that emits no event (aligned(defer=True); check_aligned_paths)
        self.aligned_paths: list = []
        self.forks = 0  # fork barriers (barrier.sync 1, the whole CTA) executed so far
        # gsev.py (policy gsync): (statement list, its length) right after the role's last
        # named barrier of the whole role (mark_bar), else None
        self.gs_bar = None
        # (statement list, tensor, element offset) of each global access with one offset
        # for every thread that surely runs (mem_event): what a timed poll's loads may
        # repeat (run, regions.Delay)
        self.accessed: list = []
        # PTX line of each spin on shared memory translated as nothing -> its loc
        # (run_spin; translate.py: the KIR's top-level `spins`)
        self.spins: dict = {}
        # the counter word's zeroing or add being run (_shared_drop)
        self._ctr_ok = None
        # what the role's exchanges know of shared memory (xchg.State; Kernel.exchanges),
        # else None; xs_trial: open _inert trials, which read no exchange
        self.xs = None
        self.xs_trial = 0
        # Replays (xchg.py): the role's loads logged for its parts, should a split by warps
        # follow (site -> entry, or None: run twice; and the sites in log order), what the
        # translation this one is a part of left at its split (xchg.Split, or None:
        # split_role) and whether its elements were taken over at the split point
        # (xchg.seed), and the count of shared accesses run so far (xs_step)
        self.xs_log: dict = {}
        self.xs_log_keys: list = []
        self.xs_replay = None
        self.xs_seeded = False
        self.xs_steps = 0
        # the shared writes the open _inert trial ran (xchg.trial_writes)
        self.xs_trial_writes: list = []
        # In a maybe arm (_maybe_arms, KIR change 45): id(tcgen05.ld/st) -> its "maybe".
        self.tmem_maybe: dict | None = None
        # the counters of this part's arrivals at the barriers its relays are keyed by
        # ((id, count) -> a register of the translation, xchg.py "Relays")
        self.xc: dict = {}
        # KIR fields of the write events being emitted (kir.md change 51, policy `det`): `red`
        # of a reduction, `nondet` / `nondet_maybe` of a store (mem.py, tma.py set them)
        self.tags: dict = {}
        # policy `det`: the memory events being emitted are a bulk copy's (tma.py), which
        # name their issuing thread; some bulk commit/wait of the role is not run by all its
        # threads (translate.py then drops the role's issuers and group events)
        self.bulk_issuer = False
        self.bulk_partial = False
        if k.exchanges:
            from . import xchg  # (it imports this module)

            self.xs = xchg.State(who=(w0, nw), role=(self.ow0, self.onw))
            self.xc = xchg.counters(self)

    def xs_step(self) -> int:
        """The next step of the translation's shared accesses (xchg Replays)."""
        self.xs_steps += 1
        return self.xs_steps

    def replay_info(self):
        """What the parts of this role take from its exchanges if it is split by warps
        here (translate.split_role; xchg.Split), or None."""
        if self.xs is None:
            return None
        from . import xchg  # (it imports this module)

        return xchg.split_info(self)

    # ---------------------------------------------------------------- basics
    def loc(self, i=None) -> str:
        i = i if i is not None else self.cur
        return self.k.locs.get(id(i), "unknown") if i is not None else "unknown"

    def fail(self, i, why: str, kind: str = "gap") -> NoReturn:
        op = i.opcode if i is not None else "role"
        line = f" (PTX line {i.line})" if i is not None else ""
        raise Unsupported(op, self.loc(i) + line, why, kind)

    def fresh(self, hint: str) -> str:
        self.nfresh += 1
        name = f"{hint}{self.nfresh}"
        self.created.append(name)
        return name

    def emit(self, stmt: dict) -> None:
        self.flush()
        stmt.setdefault("loc", self.loc())
        self.stmts.append(stmt)

    def as_int(self, v, use: str):
        if isinstance(v, Data):
            i = self.cur
            line = f" (PTX line {i.line})" if i is not None else ""
            raise DataRoot(i.opcode if i is not None else "role", self.loc(i) + line,
                           f"data value from {v.origin} reaches {use} (slice soundness)")  # fmt: skip
        if v is None:
            self.fail(self.cur, f"an undefined register reaches {use}")
        return v

    def json(self, e) -> dict:
        """KIR JSON of a thread-uniform expression; its subexpressions computed by
        instructions (and those it uses twice) are bound by `let`s first."""
        e = _lowered(e)
        if E.has_undef(e):
            self.undefined()
        self._bind_deps([e])
        return E.to_json(e, self.names)

    def undefined(self) -> NoReturn:
        """A value of an undefined register reaches KIR (E.UNDEF, _select)."""
        self.fail(self.cur, "a register value that a predicated write left unset on some "
                            "threads reaches a root (exchanges)")  # fmt: skip

    def origins(self, x) -> dict:
        """The map of binding origins that holds x: the role's own (origin) if x reads a
        variable the role made (not a parameter, nor a reserved `%` name), else the
        kernel's (Kernel.origin), shared by its roles."""
        r = self._local.get(x)
        if r is None:
            params = self.k.mem.used_params
            r = self._local[x] = any(
                not v.startswith("%") and v not in params for v in E.free_vars(x)
            )
        return self.origin if r else self.k.origin

    def _bind_origin(self, x):
        """The binding origin of x, or, for a node lower_narrow made, the origin of the node
        with narrow integers it lowers (E.lowered_from): the instruction that computed its
        value."""
        o = self.origins(x).get(x)
        x0 = E.lowered_from(x) if o is None else None
        return o if x0 is None else self.origins(x0).get(x0)

    def _bind_deps(self, roots: list) -> None:
        """Bind the hoistable subexpressions of roots that an instruction computed (or that
        they share), in program order: a metadata load that fails stops the role where
        the kernel's first failing load would."""
        order, shared, arms, count = _hoistable(roots, self.names, True)
        keys: dict = {}
        for x in order:  # children first: an unmarked node runs after its last child
            o = self._bind_origin(x)
            keys[x] = (
                o[1] if o else max((keys.get(c, -1) for c in E.children(x)), default=-1)
            )
        for x in sorted(order, key=keys.__getitem__):
            o = self._bind_origin(x)
            if not _bindable(x) or o is None and count[x] < 2:
                continue
            if x in arms:  # evaluated only inside select arms: lazily
                self._let(x, o[0] if o is not None else self.loc(), lazy=True)
            elif o is not None or x in shared:
                self._let(x, o[0] if o is not None else self.loc())

    def _let(self, x, loc: str, lazy: bool = False) -> str:
        """Bind x where it is used, or, if the innermost open loop cannot change it (its
        variables are params or defined before the loop), it cannot stop the run and it is
        used in the loop body's own statement list, right before that loop (a while body
        runs at least once): legacy KIR computes such values outside the loop too, and Lean
        evaluates the body on every trip. Not from an `if` arm, which runs only when taken:
        before the loop its wraps (addr marks) would be unconditional (R1). A `lazy` one
        (KIR change 42: nothing happens until a read of its variable) is bound where used."""
        stmts, scope = self.stmts, self.scopes[-1]
        if lazy:
            pass
        elif (self.hoist and self.stmts is self.hoist[-1][3]
                and self._invariant(x, self.hoist[-1][1])):  # fmt: skip
            stmts, scope = self.hoist[-1][0], self.scopes[self.hoist[-1][2]]
        elif E.unsafe(x):  # it may stop the run: not ahead of a pending event
            self.flush()
        if E.has_undef(x):
            self.undefined()
        name = self.fresh(LAZY if lazy else "v")
        stmts.append(
            {
                "op": "let",
                "var": name,
                "expr": E.to_json(x, self.names, name),
                "loc": loc,
            }
        )
        if lazy:
            stmts[-1]["lazy"] = True
        if stmts is not self.stmts:
            self.hoist[-1][1].add(name)
        self.names[x] = name
        scope.append(x)
        return name

    def _invariant(self, x, before: set) -> bool:
        """x may be bound before the innermost loop: the variables it reads and the
        bindings it uses are params or from before the loop (`before`), and no node
        outside those bindings can stop the run (a load or a partial division,
        E.unsafe)."""
        stack, seen = [x], set()  # x itself is not bound yet
        while stack:
            e = stack.pop()
            if e in seen:
                continue
            seen.add(e)
            if e in self.names:
                if self.names[e] not in before:
                    return False
                continue
            k = e[0]
            if k == "var" and e[2] not in before and e[2] not in self.k.mem.used_params:
                return False
            if k == "load" or k == "bin" and e[2] in E.PARTIAL_OPS and not (
                    E.is_const(e[4]) and e[4][2] != 0):  # fmt: skip
                return False
            stack.extend(E.children(e))
        return True

    def bind(self, e, hint: str = "v"):
        """Bind a thread-uniform, non-trivial expression now; its variable."""
        if (
            e[0] in ("const", "var", "pid", "nprog")
            or not _bindable(e)
            or E.has_narrow(e)
        ):
            return e
        self._bind_deps([e])
        if e not in self.names:
            o = self.origins(e).get(e)
            self._let(e, o[0] if o is not None else self.loc())
        return E.var(self.names[e], E.width(e))

    def push_scope(self) -> int:
        self.scopes.append([])
        return len(self.created)

    def pop_scope(self, mark: int) -> set:
        """Forget the bindings of the innermost scope; the names made in it."""
        for x in self.scopes.pop():
            self.names.pop(x, None)
        made = set(self.created[mark:])
        if self.xs is not None:
            self.xs.forget(made)
        return made

    def require(self, cond, msg: str, op: str = "assert") -> None:
        """A condition the instruction's meaning depends on, checked by a KIR assert (per
        issuing thread when it varies across threads or holds under a mask): false on an
        input, a certain error. `op` "assume": a condition the translation relies on but
        could not prove statically, a KIR assume (change 16; assume() below)."""
        u = self.uniform(cond)
        if u is not None and E.is_const(u, 1):
            return
        if u is not None and E.is_const(self.mask, 1):
            self.emit({"op": op, "cond": self.json(u), "msg": msg})
            return
        loc = self.loc()
        self.thread_event(
            [cond],
            lambda v, j: {"op": op, "cond": j(v[0]), "msg": msg, "loc": loc},
            tag=op,
        )

    def assume(self, cond, msg: str) -> None:
        """A model assumption (KIR change 16): false on an input, the role stops there and
        the specs that need its later events are undecided on that input, not FAIL (a
        broken assumption is no certain violation of the kernel)."""
        self.require(cond, msg, "assume")

    def guard(self, x, safe: int):
        """`x` where the current mask holds, `safe` elsewhere (operands of partial ops)."""
        m = self.mask if E.thread_varying(x) else self.value_mask()
        if E.is_const(m, 1):
            return x
        return E.select(m, x, E.const(safe, E.width(x)))

    def value_mask(self):
        """The mask a value computed here is guarded by: the current mask, but in an arm
        specialized to one thread (_run_masked_arm) without the `%warp == w and %lane == l` that
        keeps its events to that thread: its values are that thread's, used by it alone
        (the If's join selects them by the arm's condition), so they stay uniform."""
        if not self.spec:
            return self.mask
        drop = set(self.spec[-1])
        out = E.TRUE
        for c in _conjuncts(self.mask):
            if c not in drop:
                out = E.and1(out, c)
        return out

    # --------------------------------------------------------------- threads
    def threads(self) -> list[tuple[int, int]]:
        return [(w, ln) for w in range(self.w0, self.w0 + self.nw) for ln in range(32)]

    def thread_subst(self, w, lane, fv=()) -> dict:
        m = {"%warp": E.const(w, 32), "%lane": E.const(lane, 32)}
        m.update({v: E.const(int(lane == 0), 1) for v in fv if v.startswith("%elect")})
        return m

    def memo(self, key) -> dict:
        """The memo (expr.subst's `cache`) of one substitution, shared by every
        expression this translator applies it to; `key` names the mapping: ("w", w)
        %warp := w, ("l", s) %lane := s (an Expr), ("e", lane) _lane_elect's %lane :=
        lane with every elect symbol := (lane == 0) (_warp_instances). The substitutions
        are pure, so a shared memo gives the very nodes a fresh one does. Dropped when
        large."""
        self._nmemo += 1
        if self._nmemo >= 4096:
            self._nmemo = 0
            if sum(map(len, self._memos.values())) > _MEMO_MAX:
                self._memos.clear()
        return self._memos.setdefault(key, {})

    def instances(self, e) -> list:
        """e for every thread of the role, in threads() order (folded). The elected lane
        is instantiated as lane 0: uniform() and per_warp() do not judge a value that
        depends on it, and _check_elected keeps that choice invisible to events."""
        r = self._inst.get(e)
        if r is None:
            r = [x for w in range(self.w0, self.w0 + self.nw)
                 for x in self._warp_instances(e, w)]  # fmt: skip
            self._inst[e] = r
        return r

    def _warp_instances(self, e, w: int, lanes: tuple = _LANES) -> list:
        """e for some lanes of warp w, the very nodes instances() holds for them (callers
        compare instances by identity). The substitutions are memoized per translator
        across expressions (memo: ("w", w) for %warp := w, ("e", lane) for _lane_elect's
        %lane := lane with every elect symbol := (lane == 0)): the values of a role mostly
        share their thread-dependent subexpressions (thread index, lane offsets), which
        then are rebuilt once."""
        r = self._inst.get(e)
        if r is not None:
            return [r[32 * (w - self.w0) + ln] for ln in lanes]
        fv = E.free_vars(e)
        if not any(map(E.is_thread_var, fv)):
            return [e] * len(lanes)
        ew = (
            E.subst(e, {"%warp": E.const(w, 32)}, self.memo(("w", w)))
            if "%warp" in fv
            else e
        )
        if not _lane_dep(e):
            return [ew] * len(lanes)  # every lane's substitution is the identity
        return [_lane_elect(ew, lane, self.memo(("e", lane))) for lane in lanes]

    def _varies(self, e, in_warp: bool, across: bool) -> bool:
        """A cheap refutation before instances(e) (all threads; the 8-warp TLX default
        role substitutes each of its 256): lanes 0 and 1 of the first warp differ
        (in_warp), or lane 0 of some warp from the first's (across; TLX values often
        differ per warpgroup only, `tid & 128`)."""
        if e in self._inst:
            return False
        a, b = self._warp_instances(e, self.w0, (0, 1))
        if in_warp and a is not b:
            return True
        return across and any(self._warp_instances(e, w, (0,))[0] is not a
                              for w in range(self.w0 + 1, self.w0 + self.nw))  # fmt: skip

    def uniform(self, e):
        """The expression if it has one value for every thread of the role, else None."""
        if not E.thread_varying(e):
            return e
        if _has_elect(e):  # its instances assume lane 0 is elected (r5 ? lane : 0)
            return None
        if self._varies(e, True, True):
            return None
        inst = self.instances(e)
        return inst[0] if all(x is inst[0] for x in inst) else None

    def split_per_warp(self, e) -> None:
        """Raise SplitWarps on the runs of warps with one value of `e` if e is uniform
        within each warp but not across the role (and the policy splits); else return."""
        if not self.k.split:
            return
        pw = self.per_warp(e)
        if pw is None or all(x is pw[0] for x in pw):
            return
        groups, start = [], self.w0
        for i in range(1, self.nw + 1):
            if i == self.nw or pw[i] is not pw[i - 1]:
                groups.append((start, self.w0 + i - start))
                start = self.w0 + i
        raise SplitWarps(groups)

    def per_warp(self, e):
        """[value per warp] if e is uniform within each warp, else None."""
        if _has_elect(e) or self._varies(e, True, False):  # as in uniform()
            return None
        inst = self.instances(e)
        out = []
        for i in range(self.nw):
            part = inst[32 * i : 32 * i + 32]
            if not all(x is part[0] for x in part):
                return None
            out.append(part[0])
        return out

    def lane_only(self, e) -> bool:
        """e does not depend on WARP (one value per lane, the same in every warp)."""
        if "%warp" not in E.free_vars(e):
            return True
        if self._varies(e, False, True):
            return False
        inst = self.instances(e)
        return all(inst[i] is inst[i % 32] for i in range(len(inst)))

    def thread_key(self, lane_only: bool):
        if lane_only:
            return E.LANE
        return E.bin(
            "add",
            E.bin("mul", E.bin("sub", E.WARP, E.const(self.w0, 32)), E.const(32, 32)),
            E.LANE,
        )

    def lane_table(self, values: list, hint: str):
        """table over lanes (32 values) or threads (32 * nw values); entries bound, each
        bound variable with the trailing zeros of its value (slot_facts: an address offset
        or mbarrier index read through the table stays exact)."""
        bound: dict = {}
        # (a thread's value that reads an undefined register is undefined: E.UNDEF)
        values = [E.undef(E.width(v)) if E.has_undef(v) else v for v in values]
        for v in values:
            if v not in bound:
                b = bound[v] = self.bind(v, hint)
                tz = E.tz(v, self.slot_facts) if b[0] == "var" and b is not v else 0
                if tz:
                    self.slot_facts[b[2]] = tz
        entries = tuple(bound[v] for v in values)
        return E.table(self.thread_key(len(values) == 32), entries)

    def scalarize(self, v):
        """A lane-varying integer computed from per-lane memory reads or shuffles (warp-
        cooperative code: a thread-varying load or table in it) becomes a table of 32
        bound per-lane values, so that later uses do not copy its expression. (A uniform
        load in a lane-varying value is just a uniform part, bound where it is used.)
        Under a mask a value that may fail (its load) has the entry select(mask, value,
        0): the bound `let`s run unconditionally, and a lane that does not run the
        instruction must not evaluate its load (KIR evaluates only the chosen arm); such
        an entry is never read."""
        if isinstance(v, Data) or not E.thread_varying(v) or not _varying_data(v):
            return v
        m = v
        if not E.is_const(self.mask, 1) and E.unsafe(v):
            m = E.select(self.mask, v, E.const(0, E.width(v)))
        if _has_elect(m) or not self.lane_only(m):
            return v
        return self.lane_table(self._warp_instances(m, self.w0), "l")

    # ------------------------------------------------------------- slots
    # A slot stores one register in KIR variables: ("u", name, w, base, part) for a
    # uniform value, ("f", names, w, base, None) for a family indexed by lane (32) or
    # thread. `base` is the address base and constant part kept outside the variables
    # (mem.slot_base; None for a plain integer), `part` a thread-varying term kept outside
    # a uniform loop-carried slot (_loop_once; else None): the slot holds value - base -
    # part.

    def new_slot(self, e, kind: str, hint: str, base=None, part=None):
        if kind == "u":
            return ("u", self.fresh(hint), E.width(e), base, part)
        name = self.fresh(hint)
        n = 32 if kind == "lane" else 32 * self.nw
        names = tuple(f"{name}_{i}" for i in range(n))
        self.created.extend(names)
        return ("f", names, E.width(e), base, None)

    def content(self, slot, e):
        """What `slot` holds for the value e."""
        if slot[3] is not None:
            e = self.k.mem.rebase(self, e, slot[3])
        return e if slot[4] is None else self.k.mem.minus(e, slot[4])

    def assign(self, slot, e) -> list:
        e = self.content(slot, e)
        if slot[0] == "u":
            u = self.uniform(e)
            if u is None:
                self.fail(
                    self.cur, "thread-varying value assigned to a uniform variable"
                )
            return self._lets([(slot[1], u)])
        names = slot[1]
        if _has_elect(e):
            self.fail(
                self.cur,
                "a value depending on which lane elect.sync picks is carried in a "
                "per-thread variable",
            )
        inst = self.instances(e)
        if len(names) == 32 and not self.lane_only(e):
            self.fail(self.cur, "warp-dependent value assigned to a per-lane variable")
        return self._lets(list(zip(names, inst)))

    def _lets(self, pairs: list) -> list:
        """`let name = x` statements, with the lets of their subexpressions first. The
        caller places them (possibly inside a branch), so those bindings are forgotten
        after."""
        saved, self.stmts = self.stmts, []
        mark = self.push_scope()
        out = []
        for n, x in pairs:
            j = self.json(x)
            out += self.stmts
            self.stmts = []
            out.append({"op": "let", "var": n, "expr": j, "loc": self.loc()})
        self.pop_scope(mark)
        self.stmts = saved
        return out

    def read(self, slot):
        if slot[0] == "u":
            v = E.var(slot[1], slot[2])
        else:
            v = E.table(
                self.thread_key(len(slot[1]) == 32),
                tuple(E.var(n, slot[2]) for n in slot[1]),
            )
        if slot[4] is not None:
            v = E.bin("add", slot[4], v)
        return v if slot[3] is None else E.bin("add", slot[3], v)

    def kind_of(self, e) -> str:
        if self.uniform(e) is not None:
            return "u"
        return "lane" if self.lane_only(e) else "thread"

    @staticmethod
    def join(a: str, b: str) -> str:
        order = ("u", "lane", "thread")
        return order[max(order.index(a), order.index(b))]

    def slot_kind(self, slot) -> str:
        return "u" if slot[0] == "u" else ("lane" if len(slot[1]) == 32 else "thread")

    def snapshot(self):
        self.flush()
        return (len(self.stmts), len(self.barriers), self.stmts, dict(self.names),
                [list(s) for s in self.scopes], len(self.created), dict(self.env),
                dict(self.slot_facts), self.work_events,
                len(self.work_scopes), len(self.regions),
                (self.nfresh, len(self.origin), dict(self.slot_iv), self.cur,
                 dict(self.iv_steps), dict(self.iv_affine)),
                self.gs_bar, len(self.accessed), len(self.aligned_paths),
                None if self.xs is None else self.xs.copy(), len(self.async_puts),
                len(self.xs_log_keys))  # fmt: skip

    def restore(self, snap, forget: bool = True) -> None:
        """Back to a snapshot (a loop translated again): the statement lists, bindings,
        environment and the stacks a translation interrupted by _Widen left open, and the
        mark of the role's last named barrier in them (gs_bar); with `forget`, also every
        trace of the discarded work (forget), so that it does not change what the
        translation makes later (its variable numbers included)."""
        self.pending = None
        (
            n,
            nb,
            stmts,
            names,
            scopes,
            nc,
            env,
            facts,
            works,
            nw,
            nr,
            more,
            bar,
            na,
            nal,
            xs,
            nap,
            nlog,
        ) = snap
        for site in self.xs_log_keys[nlog:]:  # (the loads it ran again log again)
            self.xs_log.pop(site, None)
        del self.xs_log_keys[nlog:]
        del self.accessed[na:]
        del self.aligned_paths[nal:]
        if xs is not None:
            self.xs = xs.copy()
        del self.async_puts[nap:]
        del self.work_scopes[nw:]
        del self.regions[nr:]
        self.stmts = stmts
        del self.stmts[n:]
        del self.barriers[nb:]
        # Copies: a snapshot may be restored again (nbar's class rounds restore one
        # snapshot per round), and the work after this restore must not change it (a
        # binding made then would outlive the next restore, which drops its `let`).
        self.names, self.env = dict(names), dict(env)
        self.scopes = [list(x) for x in scopes]
        self.slot_facts, self.work_events, self.gs_bar = dict(facts), works, bar
        if forget:
            self.forget(nc, more)
        del self.created[nc:]

    def forget(self, nc: int, more: tuple, dead=None) -> None:
        """Undo the discarded work's state outside the statements (snapshot's `more`):
        the fresh-name counter (the names it made are free again), the current
        instruction (the loc of what is emitted before the next one), the induction
        variables it found, and the names it made from the sets and maps that outlive it
        (the role's binding origins of expressions that read them, the variables defined
        before each open loop, the mbarriers waited on, the in-kernel descriptors by
        address): a later translation may reuse those names (`dead`: those names, default
        the ones made since). Its other binding origins stay, as they did when names were
        not reused."""
        nfresh, norigin, ivs, cur, steps, affine = more
        dead = frozenset(self.created[nc:] if dead is None else dead)
        self.nfresh, self.cur = nfresh, cur
        self.slot_iv, self.iv_steps = dict(ivs), dict(steps)  # (copies: restore)
        self.iv_affine = dict(affine)
        if not dead:
            return
        for x in list(itertools.islice(self.origin, norigin, None)):
            if _mentions(x, dead):
                del self.origin[x]
        for h in self.hoist:
            h[1].difference_update(dead)
        self.waited = {w for w in self.waited if not _mentions(w[1], dead)}
        descs = self.k.mem.tma.dyn.get(self, {}).get("descs", {})
        for key in [a for a in descs if _mentions(a, dead)]:
            del descs[key]

    # ------------------------------------------------------------ regions
    def run(self, seq: list, inherit: bool = True, stop=None, fields=None) -> None:
        """Translate a region sequence of regions.py. Its work fields start as those the
        enclosing region defined so far (a branch arm: LLVM sinks a field's computation
        into the branch that uses it, e.g. TLX's off_h below `if start_m >= seqlen`), or
        `fields` (inherit False: a loop body, as TTGIR's blocks, keeps only the fields
        _loop_work names). `stop()` (_inert's trials) ends it early, checked after each
        node."""
        self.work_scopes.append(
            dict(self.work_scopes[-1]) if inherit else dict(fields or {})
        )
        for node in seq:
            if stop is not None and stop():
                break
            if isinstance(node, R.Block):
                self.env.pop(_CC, None)  # the carry flag lives within a block (_carry)
                self.env.pop(LOCAL, None)  # so do known local bytes (mem.py)
                for i in node.instrs:
                    self.step(i)
            elif isinstance(node, R.If) and self.loops and node is self.loops[-1].latch:
                self.flush()  # a counted loop's latch test: the `for` does it
                self.end_iteration(False)
            elif isinstance(node, R.If):
                self.flush()
                self.run_if(node)
            elif isinstance(node, R.Loop):
                self.flush()
                self.run_loop(node)
            elif isinstance(node, R.Wait):
                self.cur = node.instr
                if self.peeks_model and node.header in self.tree.peek_waits:
                    self._peek_assume(node.instr, *self.tree.peek_waits[node.header])
                self.k.mem.wait(self, node.instr)
            elif isinstance(node, R.GSpin):
                from . import gsev  # gsev.py imports this module

                self.flush()
                gsev.spin(self, node)
            elif isinstance(node, R.Delay):
                head = self.k.mem.first_instr(node.header)
                for i in node.loads:
                    self._polled(i)
                for r in self.tree.defs[node.header]:
                    self.env[r] = Data(f"{r} after the delay loop at {self.loc(head)}")
            elif isinstance(node, R.Spin):
                self.flush()
                self.run_spin(node)
            elif node in (R.CONTINUE, R.BREAK):
                self.flush()
                self.end_iteration(node == R.BREAK)
        self.work_scopes.pop()

    def split_point(self) -> None:
        """At the instruction where the whole role was split by warps (a part's
        translation, xchg.Split.at): take over its exchange elements (xchg.seed)."""
        if (
            self.xs_replay is not None
            and not self.xs_seeded
            and self.cur is self.xs_replay.at
        ):
            from . import xchg  # (it imports this module)

            xchg.seed(self)

    def step(self, i) -> None:
        self.cur = i
        self.split_point()
        try:
            cls, why = ops.classify(i)
        except ops.UnknownInstruction as e:
            self.fail(i, str(e), kind="error")
        if cls == "refuse" and self.peeks_model and id(i) in self.tree.peeks:
            self._peek(i)
            return
        if cls == "refuse":
            self.fail(i, why)
        if self.peeks_model and (id(i) in self.tree.peek_moves
                                 or id(i) in self.tree.peek_consts):  # fmt: skip
            self._peek_flag(i)
        if cls == "control":
            return
        if id(i) in self.k.switches:
            self._switch_index(i, *self.k.switches[id(i)])
        if i.guard is None:
            self.execute(i, cls)
        else:
            self.predicated(i, cls)
        sites = self.k.work.get(id(i))
        if sites:
            self.work(i, sites)

    def _peek_operands(self, i, what: str) -> tuple:
        """(shared symbol, 32-bit offset, phase) of a try_wait, thread-uniform, issued by
        every thread of the role (peeks: _peek, _peek_assume)."""
        sym, off = self.k.mem._smem(self, i, i.operands[1])
        parity = self.as_int(self.operand(i, 2, 32), f"the {what} parity")
        u_off, u_ph = self.uniform(E.resize(off, 32)), self.uniform(parity)
        if u_off is None or u_ph is None or not E.is_const(self.mask, 1):
            self.fail(i, f"the mbarrier or phase of a {what} varies across the threads "
                         "of the role, or it runs under a lane condition")  # fmt: skip
        return sym, u_off, u_ph

    def _peek(self, i) -> None:
        """A peek (regions._peeks): translated as failing, its predicate false, so the
        wait it guards runs; its mbarrier offset and phase are kept in the role variables
        of its predicate (_peek_names), which each wait that a branch on a flag holding its
        result may skip is assumed to match (_peek_assume)."""
        p, group = self.tree.peeks[id(i)]
        sym, off, ph = self._peek_operands(i, "peek try_wait")
        if self.peek_sym.setdefault(group, sym) != sym:
            self.fail(i, f"peeks of the flags of {group} on two shared symbols")
        a, b, c = self._peek_vars(p)
        self.emit({"op": "let", "var": a, "expr": self.json(off)})
        self.emit({"op": "let", "var": b, "expr": self.json(ph)})
        self.emit({"op": "let", "var": c, "expr": self.json(E.const(1, 32))})
        self.env[p] = E.const(0, 1)

    def _peek_flag(self, i) -> None:
        """A write of a flag (regions._peeks): a move of another flag copies its role
        variables, a constant sets its source to 0 (_peek_names)."""
        mv = self.tree.peek_moves.get(id(i))
        if mv is not None:
            for dst, src in zip(self._peek_vars(mv[0]), self._peek_vars(mv[1])):
                if dst != src:
                    self.emit({"op": "let", "var": dst,
                               "expr": {"e": "var", "w": 32, "name": src}})  # fmt: skip
        elif id(i) in self.tree.peek_consts:
            c = self._peek_vars(self.tree.peek_consts[id(i)])[2]
            self.emit({"op": "let", "var": c, "expr": self.json(E.const(0, 32))})

    def _peek_vars(self, p: str) -> tuple:
        names = _peek_names(p)
        for v in names:
            self.peek_vars[v] = 32
        return names

    def _peek_assume(self, i, f: str, group: str, lines: tuple) -> None:
        """At a wait that a branch on flag f may skip: assume that f holds a constant or
        the result of a peek on the wait's mbarrier and phase, which makes a peek that
        succeeded (the wait skipped) the same as the wait (regions._peeks)."""
        sym, off, ph = self._peek_operands(i, "wait a peek may skip")
        if self.peek_sym.get(group, sym) != sym:
            self.fail(i, f"a wait a peek may skip is on another shared symbol than the "
                         f"peeks of {group} (PTX lines {list(lines)})")  # fmt: skip
        a, b, c = self._peek_vars(f)

        def eq(x, name):
            return {"e": "cmp", "w": 1, "o": "eq", "a": self.json(x),
                    "b": {"e": "var", "w": 32, "name": name}}  # fmt: skip

        same = {"e": "bin", "w": 1, "o": "and", "a": eq(off, a), "b": eq(ph, b)}
        cond = {"e": "bin", "w": 1, "o": "or", "a": eq(E.const(0, 32), c), "b": same}
        self.emit({"op": "assume", "cond": cond,
                   "msg": f"a wait a peek may skip (peek try_wait at PTX lines "
                          f"{list(lines)}) waits on that peek's mbarrier and phase"})  # fmt: skip

    def _switch_index(self, i, n: int, line: int) -> None:
        """The index of a brx.idx lowered to a compare chain (cfg.lower_switches; i is
        the first case's setp) must lie in [0, n): an index out of range is undefined in
        PTX, and the chain would take the last target. An index of the warp (a dispatch
        switch on the warp id, cfg.py) is bounded in each of the translator's warps."""
        v = self.operand(i, 1, 32)
        r = None if isinstance(v, Data) else E.interval(v)
        if r is not None and 0 <= r[0] and r[1] < n:
            return
        if not isinstance(v, Data) and "%warp" in E.free_vars(v):
            rs = [
                E.interval(E.subst(v, {"%warp": E.const(w, 32)}, self.memo(("w", w))))
                for w in range(self.w0, self.w0 + self.nw)
            ]
            if all(x is not None and 0 <= x[0] and x[1] < n for x in rs):
                return
        if r is None and not isinstance(v, Data):
            # An index without static bounds (e.g.
            # program_id(0) of a grid the input sizes) is checked per input by a KIR assert:
            # out of range on an input is a certain error, as the PTX is undefined there.
            inside = E.bin(
                "and", E.cmp("sge", v, E.const(0, 32)), E.cmp("slt", v, E.const(n, 32))
            )
            self.require(
                inside, f"brx.idx at line {line} over {n} targets: index in [0, {n})"
            )
            return
        self.fail(i, f"brx.idx at line {line} over {n} targets: its index is not "
                     f"provably in [0, {n}) (out of range is undefined in PTX)")  # fmt: skip

    def predicated(self, i, cls: str) -> None:
        if _carries(ops.mnemonic(i.opcode)):  # CC.CF is not merged per thread
            self.fail(i, "a carry-flag instruction under a predicate")
        reg, neg = i.guard
        p = self.env.get(reg, Data(f"undefined {reg}"))
        if isinstance(p, Data):
            if cls in ("value", "drop"):  # a data value, used by no root so far
                if self.k.p1 is not None:  # P1-2: a write that may not happen (bulk.py)
                    self.k.p1.execute(self, i, ops.mnemonic(i.opcode), maybe=True)
                self._shared_drop(i, ops.mnemonic(i.opcode), True)
                for r in R.dests(i):
                    self.env[r] = Data(
                        f"{i.opcode} under a data predicate at {self.loc(i)}"
                    )
                return
            mn = ops.mnemonic(i.opcode)
            if (
                cls == "event"
                and mn.startswith(_DATA_PRED_GLOBAL)
                and self._write_only_output(i)
            ):
                # A st.global under a data predicate
                # (e.g. TLX's `tl.store(flag, 1, mask=row_overflowed)`) to a tensor the
                # policy names write-only (`data_pred_ok`: intended writes `unchecked` in
                # every input) is taken as executed by every thread of the enclosing mask:
                # P0-1 checks its addresses as if it always ran. translate._translate
                # refuses the kernel if it reads that tensor in any way (a load, an
                # atomic, a metadata read, a sync word): only a word nothing reads may
                # be written more often in the model than on the GPU.
                self.execute(i, cls)
                for r in R.dests(i):
                    self.env[r] = Data(
                        f"{i.opcode} under a data predicate at {self.loc(i)}"
                    )
                return
            self.as_int(p, "the predicate of an event")
        if neg:
            p = E.not1(p)
        u = self.uniform(p)
        if u is not None and E.is_const(u):
            if u[2]:
                self.execute(i, cls)
            return
        old = {r: self.env.get(r) for r in R.dests(i)}
        saved = self.mask
        self.mask = E.and1(saved, p)
        self.execute(i, cls)
        self.mask = saved
        for r, x in old.items():
            self.env[r] = self._select(p, self.env.get(r), x, r)

    def _select(self, c, x, y, reg: str):
        if x is y:
            return x
        if self.k.exchanges and (x is None) != (y is None):
            # a register set on some threads only: undefined on the others (E.UNDEF), so
            # that a shuffle or a store of the threads that set it keeps their values
            v = x if y is None else y
            if not isinstance(v, Data):
                u = E.undef(E.width(v))
                x, y = (v, u) if y is None else (u, v)
        if isinstance(x, Data) or isinstance(y, Data) or x is None or y is None:
            return Data(f"{reg} merged at {self.loc()} with a value outside the model")
        return E.select(c, x, y)

    def _cond(self, node: R.If):
        assert node.branch.guard is not None, "regions.py: an If is a guarded bra"
        reg, neg = node.branch.guard
        self.cur = node.branch
        self.split_point()
        c = self.as_int(
            self.env.get(reg, Data(f"undefined {reg}")), "a branch condition"
        )
        return E.not1(c) if neg else c

    def run_if(self, node: R.If) -> None:
        assert node.branch.guard is not None, "regions.py: an If is a guarded bra"
        self.record_gate(node)
        if isinstance(self.env.get(node.branch.guard[0]), Data) and self._inert(node):
            return
        c = self._cond(node)
        cu = self.uniform(c)
        if cu is not None and E.is_const(cu):
            self.run(node.then if cu[2] else node.else_)
            return
        if cu is None:
            if not (
                self.k.split and self.per_warp(c) is not None and self._inert(node, c)
            ):
                self.split_per_warp(c)
                self._masked_if(node, c)
        else:
            self._uniform_if(node, cu)

    def record_gate(self, node: R.If) -> None:
        """At a decision of the default whether the workers run their round (cfg.py, item
        rounds; Kernel.gate_at: its blocks and the first block of each one's side toward
        the round), every pass that translates the default (the P0-6 pass too, nbar.py).
        The workers learn it from the state bytes only, so it must be one value of the
        launch that each worker evaluates alike (parameters, program id, metadata):
        recorded in Kernel.gate_conds and, once every decision of the chain is, their
        conjunction in Kernel.gate (a later one only where the earlier ones took the
        round's side: a select, which evaluates only the side it takes), under which
        run_gated translates their regions; else the variant is refused. The If itself is
        translated as any other: in the P0 translation the two sides are a KIR `if`, each
        from the fork barriers before the decision."""
        chain = self.k.gate_at
        at = (None if chain is None or self.name != "default" else
              next((j for j, (b, _f) in enumerate(chain) if b == node.block), None))  # fmt: skip
        if chain is None or at is None:
            return
        assert node.branch.guard is not None  # (cfg.py: G is a conditional branch)
        reg, _neg = node.branch.guard
        self.cur = node.branch
        why = "the decision whether the warp-specialize workers run a round"
        if isinstance(self.env.get(reg), Data):
            self.fail(node.branch, f"{why} depends on data ({self.env[reg].origin}): "
                                   "the workers cannot evaluate it")  # fmt: skip
        c = self._cond(node)
        cu = self.uniform(c)
        if cu is None:
            self.fail(node.branch, f"{why} differs between the default's threads")
        if not _launch_only(cu, self.k.mem.used_params, self.created):
            # A gate the default computes through its own
            # `let`s (e.g. TLX's `expert = sum(pid >= cumsum(cdiv(ends - starts, BM)))`
            # over a metadata tensor: shfl/redux lanes bound by lets) is the same value
            # with every such binding replaced by its definition; if that expansion reads
            # only the launch, the workers evaluate it alike.
            cu = self._expand_lets(cu)
        if not _launch_only(cu, self.k.mem.used_params, self.created):
            self.fail(node.branch, f"{why} is no value of the launch (parameters, program "
                                   "id, metadata): the workers cannot evaluate it")  # fmt: skip
        full_then = self.k.mem.cfg.blocks[node.block].succs[0] == chain[at][1]
        g = cu if full_then else E.not1(cu)
        if self.k.gate_conds.get(at, g) != g:
            self.fail(node.branch, f"{why} differs between the parts of the default")
        self.k.gate_conds[at] = g
        if len(self.k.gate_conds) == len(chain):
            conds = [self.k.gate_conds[j] for j in range(len(chain))]
            gate = conds[-1]
            for c in reversed(conds[:-1]):
                gate = E.select(c, gate, E.FALSE)
            self.k.gate = gate

    def _expand_lets(self, e, rounds: int = 64):
        """e with every variable this role bound by a `let` (Translator.names, in scope
        here) replaced by its defining expression, to a fixed point (at most `rounds`
        substitutions); variables without a binding in scope stay."""
        rev = {n: x for x, n in self.names.items()}
        for _ in range(rounds):
            todo = {v: rev[v] for v in E.free_vars(e) if v in rev}
            if not todo:
                break
            e = E.subst(e, todo)
        return e

    def run_gated(self, seq: list, start: str) -> None:
        """A worker role of a dispatch that may run no round (cfg.Role.gate): its region,
        from the top-level node of block `start` on, runs under the default's decision
        (Kernel.gate, a KIR `if`); the code before (the worker side, the switch loop
        header's first pass) runs in either case."""
        at = next((j for j, n in enumerate(seq) if _starts(n, start)), None)
        if at is None:
            self.fail(self.cur, f"the region at {start} of a warp-specialize worker does "
                                "not start at the top of its role")  # fmt: skip
        self.run(seq[:at])
        self.flush()
        g = self.k.gate
        if g is None:
            self.fail(self.cur, "the default never reached its decision whether the "
                                "warp-specialize workers run a round")  # fmt: skip
        if E.is_const(g) and not g[2]:
            return
        cj = None if E.is_const(g) else self.json(g)
        saved, self.stmts = self.stmts, []
        xs0 = None if self.xs is None or cj is None else self.xs.copy()
        mark = self.push_scope()
        self.regions.append(("gate", 1))
        self.uconds.append(g)
        self.gated = True
        self.run(seq[at:])
        self.flush()
        self.gated = False
        self.uconds.pop()
        self.regions.pop()
        self.pop_scope(mark)
        if xs0 is not None and self.xs is not None:  # the region may not run
            self.xs = xs0.merged(self.xs, xs0)
        body, self.stmts = self.stmts, saved
        if cj is None:
            self.stmts += body
        elif body:
            self.stmts.append({"op": "if", "cond": cj, "then": body, "else": [],
                               "loc": self.loc()})  # fmt: skip

    def _inert(self, node: R.If, c=None) -> bool:
        """A branch whose arms emit nothing controls no event, so its condition is no root
        (control dependence; the CuTe frontend's slicer drops such an `if`):
        on data (c None; e.g. a 2-CTA CuTe kernel's `if tmem_addr != 0: trap()`, trap
        not being modeled) the registers its arms set differently are Data at the join;
        on the warp (c) it splits no role (a 2-CTA CuTe kernel's `if warp == 1:` of
        shared stores only), its arms run under the mask and merge by select; if one arm
        emits nothing and the other splits the role at a branch on the warp inside it,
        that split is the role's (LLVM merged `if warp == 0: init` into the else arm,
        which the CuTe frontend splits at alone). Else False, with nothing changed (also
        the kernel's binding origins, collective checks and lets hoisted before the
        loop: the snapshot keeps the current statement list only): the branch is
        translated as before. On the warp, arms that both may emit (_effects) are not
        tried, and a trial ends at the first node that emits: it would translate whole
        roles only to fail. On data, only arms that set registers alone are tried
        (_register_only), as the trial runs them under the enclosing mask: the memory
        and P1 models keep state outside the snapshot, and their rules (the H3 and
        .aligned checks among them) read the mask; an arm the trial refuses leaves the
        refusal to the branch condition (as before the trials)."""
        if not self._tried(node, c):
            return False
        f0 = self.forks  # (the arms' writes are made at this fork count or a later one)
        snap = self.snapshot()
        base = (snap[0], snap[1], snap[8])  # statements, barrier uses, work events

        def emitted() -> bool:  # an arm that emits ends its trial
            now = (len(self.stmts), len(self.barriers), self.work_events)
            return self.pending is not None or now != base

        checked, made = dict(self._uniform_checked), set()  # made: the trials' names
        nkeys = (len(self.k.origin), len(self.origin))
        hoisted = self.hoist[-1][0] if self.hoist else []
        nhoisted = len(hoisted)
        env0, saved, arms = self.env, self.mask, []
        aligned = []  # the arms' deferred .aligned executions (kept if the trial succeeds)
        writes, outer = (
            [],
            self.xs_trial_writes,
        )  # the arms' shared writes (xchg.trial_writes)
        self.xs_trial_writes = writes
        for seq, m in ((node.then, c), (node.else_, None if c is None else E.not1(c))):
            self.env = dict(env0)
            self.mask = saved if m is None else E.and1(saved, m)
            self.xs_trial += 1
            try:
                self.run(seq, stop=emitted)
                self.flush()
                arms.append(None if emitted() else self.env)
            except (Unsupported, SplitWarps) as e:
                if c is None and isinstance(e, SplitWarps):
                    raise
                arms.append(e)
            finally:
                self.mask = saved
                self.xs_trial -= 1
            made.update(self.created[snap[5] :])
            aligned += self.aligned_paths[snap[14] :]
            self.restore(snap, forget=False)  # a trial that succeeds keeps its values
            del hoisted[nhoisted:]
        self.xs_trial_writes = outer
        if all(isinstance(a, dict) for a in arms):
            self.aligned_paths += aligned
            self.env = dict(env0)
            if self.xs is not None:  # (the trials' writes are not followed)
                from . import xchg  # (it imports this module)

                xchg.trial_writes(self, node, writes, f0)
            for r in self._live(node):
                x, y = arms[0].get(r), arms[1].get(r)
                self.env[r] = (self._select(c, x, y, r) if c is not None else x if x is y
                               else Data(f"{r} set under a data condition at {self.loc(node.branch)}"))  # fmt: skip
            return True
        self._uniform_checked = checked
        for m, n in zip((self.k.origin, self.origin), nkeys):
            for x in list(itertools.islice(m, n, None)):
                del m[x]
        self.forget(snap[5], snap[11], made)
        split = [a for a in arms if isinstance(a, SplitWarps)]
        if len(split) == 1 and any(isinstance(a, dict) for a in arms):
            raise split[0]
        if (
            c is None
            and self.k.p1 is not None
            and _maybe_ok(node)
            and any(a is None for a in arms)
            and not any(isinstance(a, Exception) for a in arms)
        ):
            return self._maybe_arms(node)
        return False

    def _maybe_arms(self, node: R.If) -> bool:
        """P1 pass (KIR change 45): a branch on data whose arms are straight-line code that
        sets registers and accesses tensor memory only (tcgen05.ld/st/wait and arithmetic:
        _maybe_ok, which no P1 model reads), as a lazy rescale's `if min(a) < 1.0:` of a
        TMEM accumulator. Each arm
        runs as if taken, under the enclosing mask, its tcgen05 events marked maybe: an
        ld/st "arm" when an unpredicated wait of its kind follows it in the arm, where it
        completes, else true (it completes only at a later wait that is not maybe). P1-1
        decides with them present; a violation one of them takes part in is not certain
        (TmemReuse.lean, U3). The registers the arms set differently are Data at the join."""
        env0, outs = self.env, []
        for seq in (node.then, node.else_):
            self.env = dict(env0)
            self.tmem_maybe = _maybe_marks(seq)
            try:
                self.run(seq)
                self.flush()
            finally:
                self.tmem_maybe = None
            outs.append(self.env)
        self.env = dict(env0)
        for r in self._live(node):
            x, y = outs[0].get(r), outs[1].get(r)
            self.env[r] = (
                x
                if x is y
                else Data(f"{r} set under a data condition at {self.loc(node.branch)}")
            )
        return True

    def _tried(self, node: R.If, c) -> bool:
        """Whether _inert tries the arms of node (c None: its condition is data)."""
        if c is not None:
            return not (_effects(node.then) and _effects(node.else_))
        guard = node.branch.guard  # never None (regions.py: an If is a guarded bra)
        warp = guard is not None and isinstance(self.env.get(guard[0]), WarpData)
        return all(_register_only(arm, warp) for arm in (node.then, node.else_))

    def _live(self, node: R.If):
        """The registers to merge at the join of an If. A join CONTINUE (BREAK) is the
        innermost loop's back (exit) edge, which reads its carried registers."""
        if node.join in (R.CONTINUE, R.BREAK):
            return self.loops[-1].carried
        live = self.tree.live_in.get(node.join, frozenset()) if node.join else ()
        return frozenset(live) | frozenset(self.xc.values()) if self.xc else live

    def _branch(self, node, side: int, seq: list, env: dict):
        saved, self.stmts = self.stmts, []
        self.env = dict(env)
        mark = self.push_scope()
        self.regions.append((id(node), side))
        self.run(seq)
        self.flush()
        self.regions.pop()
        local = self.pop_scope(mark)
        out, self.stmts = self.stmts, saved
        return out, self.env, local

    def _uniform_if(self, node: R.If, c) -> None:
        """A KIR `if` on the uniform condition c; each arm counts its fork barriers from
        the count before the If (the captures)."""
        loc = self.loc(node.branch)
        cj = self.json(c)  # before the branches, which may reuse its lets
        self.region_cond[id(node)] = c
        env0, f0 = self.env, self.forks
        xs0 = None if self.xs is None else self.xs.copy()
        self.uconds.append(c)
        try:
            then_s, env_t, loc_t = self._branch(node, 1, node.then, env0)
        finally:
            self.uconds.pop()
        f1, self.forks = self.forks, f0
        xs_t, self.xs = self.xs, xs0
        self.uconds.append(E.not1(c))
        try:
            else_s, env_e, loc_e = self._branch(node, 0, node.else_, env0)
        finally:
            self.uconds.pop()
        self.forks = max(f1, self.forks)
        if xs0 is not None and xs_t is not None and self.xs is not None:
            self.xs = xs0.merged(xs_t, self.xs)
        self.env = dict(env0)
        self.cur = node.branch
        pre = []
        for r in sorted(self._live(node)):
            x, y = env_t.get(r), env_e.get(r)
            if x is y:
                self.env[r] = x
                continue
            if isinstance(x, Data) or isinstance(y, Data) or x is None or y is None:
                xy = self.merge_unknown(x, y)
                if xy is None:
                    self.env[r] = Data(
                        f"{r} merged at {loc} with a value outside the model"
                    )
                    continue
                x, y = xy
            if E.free_vars(x).isdisjoint(loc_t) and E.free_vars(y).isdisjoint(loc_e):
                self.env[r] = E.select(c, x, y)
                continue
            base = self.k.mem.slot_base(self, x)
            slot = self.new_slot(
                x, self.join(self.kind_of(x), self.kind_of(y)), "r", base
            )
            # Declared before the `if`, where x may read names its branch binds (or a
            # load only the branch may run): any value of the slot's width does.
            pre += self.assign(slot, E.const(0, E.width(x)) if base is None else base)
            then_s += self.assign(slot, x)
            else_s += self.assign(slot, y)
            # It holds one arm's value after the `if`: the trailing zeros both share (an
            # mbarrier offset after a guarded loop, its exit or its entry value: _resolve's
            # index stays exact)
            tz = min(
                E.tz(self.content(slot, x), self.slot_facts),
                E.tz(self.content(slot, y), self.slot_facts),
            )
            for n in _slot_vars(slot):
                self.slot_facts[n] = tz
            self.env[r] = self.read(slot)
        self.stmts += pre
        if then_s or else_s:
            self.stmts.append(
                {"op": "if", "cond": cj, "then": then_s, "else": else_s, "loc": loc}
            )

    def merge_unknown(self, x, y):
        """A KIR `if` whose arms leave a register one exact value and one outside the model
        (Data, or undefined): (x, y) with the latter replaced by a value the merge can
        select, or None (the register is Data after the `if`). Here None; the P0-6 witness
        pass (nbwit.py) gives an unknown variable (KIR change 23)."""
        return None

    def _masked_if(self, node: R.If, c) -> None:
        env0, saved, f0 = self.env, self.mask, self.forks
        self.env = dict(env0)
        self.mask = E.and1(saved, c)
        self.regions.append((id(node), 1))
        self._run_masked_arm(node.then)
        env_t = self.env
        self.env = dict(env0)
        self.mask = E.and1(saved, E.not1(c))
        self.regions[-1] = (id(node), 0)
        f1, self.forks = (
            self.forks,
            f0,
        )  # (each arm from the fork barriers before the If)
        self._run_masked_arm(node.else_)
        self.forks = max(f1, self.forks)
        self.regions.pop()
        env_e = self.env
        self.mask = saved
        self.env = dict(env0)
        self.cur = node.branch
        for r in self._live(node):
            self.env[r] = self._select(c, env_t.get(r), env_e.get(r), r)

    def _run_masked_arm(self, seq) -> None:
        """An arm of a masked If under the current mask. Where exactly one thread t of the
        role may run it (the mask's thread-varying part is false in every other thread:
        one_issuer; a CuTe scheduler's `if lane == 0` loop), it runs specialized to t: each
        register holds its value in t, so the arm's values, branches and loops are uniform
        (no per-lane families, no divergent loop), and its mask is the thread-uniform part
        and t's condition there, with `%warp == w and %lane == l` keeping its events to t's.
        That mask holds exactly where the arm's does (in every other thread both are false),
        and the If's join selects the arm's values by its condition, which only t meets; a
        register the arm leaves as it found it keeps its value from before the arm (the
        same in t). Else as any arm."""
        uni, var = self.split_mask()
        got = self.one_issuer(var) if self._lane_loop(seq) else None
        if got is None:
            self.run(seq)
            return
        t, cond, one = got
        w, ln = self.threads()[t]
        before = self.env
        entry = {r: one(v) if isinstance(v, tuple) else v for r, v in before.items()}
        self.env = dict(entry)
        only = (E.cmp("eq", E.var("%warp", 32), E.const(w, 32)),
                E.cmp("eq", E.var("%lane", 32), E.const(ln, 32)))  # fmt: skip
        self.mask = E.and1(E.and1(uni, cond), E.and1(*only))
        self.spec.append(only)
        try:
            self.run(seq)
        finally:
            self.spec.pop()
        for r, v in entry.items():
            if self.env.get(r) is v:
                self.env[r] = before[r]

    def _lane_loop(self, seq) -> bool:
        """The arm `seq` holds a loop and no elect.sync (_run_masked_arm specializes such
        arms only: a loop one thread runs, whose values a masked translation keeps per
        lane, a divergent loop; an elected lane's events keep their own rules)."""
        cfg = self.k.mem.cfg
        loop, elect = False, False

        def walk(nodes) -> None:
            nonlocal loop, elect
            for n in nodes:
                if isinstance(n, R.Loop):
                    loop = True
                    for b in n.blocks:
                        elect = elect or any(i.opcode.startswith("elect.sync")
                                             for i in cfg.blocks[b].instrs)  # fmt: skip
                elif isinstance(n, R.If):
                    walk(n.then)
                    walk(n.else_)
                elif isinstance(n, R.Block):
                    elect = elect or any(
                        i.opcode.startswith("elect.sync") for i in n.instrs
                    )

        walk(seq)
        return loop and not elect

    # ------------------------------------------------------------- loops
    def run_loop(self, node: R.Loop) -> None:
        """A loop as KIR `for` when it is an exact signed-i32 counted loop (_counted),
        else as `while` on an exit flag with the policy's max_iters. Under a thread-varying
        mask (a masked If's arm) it runs for the threads of the mask, its events under the
        mask; an edge taken by some of those threads only (a thread-varying exit or back
        edge: a grid-stride or per-thread strided loop) makes it a divergent loop, translated
        again as the threads run it: a `while` that runs while some thread does, each
        thread's iterations under its own activity (_loop_once), refused if its body holds
        a synchronization event (_SYNC_EVENTS)."""
        if _has_elect(self.mask):
            self.fail(
                self.cur, "a loop under a thread-varying condition (divergent loop)"
            )
        head = self.k.mem.first_instr(node.header)
        live = self.tree.live_in.get(node.header, frozenset()) | self.tree.live_in.get(
            node.exit, frozenset()
        )
        everything = sorted(r for r in self.tree.defs[node.header] if r in live)
        divergent = False
        while True:
            carried = everything
            counted = None if divergent else self._counted(node, carried)
            if counted is not None:
                carried = [r for r in carried if r != counted[0]]
            elif (
                not divergent
            ):  # a `while` whose latch test bounds its trips (iv_range)
                got = self._latch_count(node, carried)
                if got is not None:
                    self.loop_trips[id(node)] = -(-(got[2] - got[1]) // got[3])
            # (the barrier counters of the relays: every loop carries them, xchg.py)
            carried = carried + [r for r in sorted(self.xc.values())
                                 if not isinstance(self.env.get(r), Data)]  # fmt: skip
            # a divergent loop carries every register in a per-thread family
            kinds = [("thread" if divergent else None)] * len(carried)
            caps = [None] * len(carried)  # trailing zeros assumed for offset slots
            seeds = [None] * len(
                carried
            )  # entry values of registers read after it only
            ivs = [not divergent] * len(
                carried
            )  # induction variable candidates (slot_iv)
            steps = [None if divergent else self._syntactic_step(node, r)
                     for r in carried]  # (iv_steps)  # fmt: skip
            loose = [None if divergent else self._loose_step(node, r)
                     for r in carried]  # (iv_affine)  # fmt: skip
            budget = (
                self.k.max_iters
                if counted is None
                else -(-(counted[2] - counted[1]) // counted[3])
            )
            try:
                body, slots, go, exits, snap = self._loop_tries(
                    node, carried, kinds, caps, seeds, counted,
                    (ivs, steps, budget, loose), divergent,
                )  # fmt: skip
                break
            except _Divergent:
                divergent = True
                self.loop_trips.pop(id(node), None)  # (a thread's own trips)
        if divergent:
            evs = _event_kinds(body) & _SYNC_EVENTS
            if evs:
                self.fail(
                    head,
                    "a loop exits or continues under a thread-varying condition "
                    f"(divergent loop) and its body has {sorted(evs)} events, which need "
                    "every thread of the role",
                )
        if self.xs is not None:
            self.xs.after_loop()
        # After the loop its induction variables' slots hold an exit value, at most one
        # step past a trip's: no longer related to each other (a variable of its own)
        snap, _cands = snap
        self.iv_steps = {
            n: (v[0], v[1], v[2], ("exit", n), v[4] + 1) if v[3] == id(node) else v
            for n, v in self.iv_steps.items()
        }
        self.iv_affine = {n: v for n, v in self.iv_affine.items() if v[3] != id(node)}
        inside = set(self.created[snap[5] :])  # the names the loop made, its `for` var
        inside |= {counted[5]} if counted is not None else set()
        if counted is None:
            cond = self.json(E.cmp("ne", self.read(go), E.const(0, 32)))
            self.stmts.append({"op": "while", "cond": cond, "body": body,
                               "max_iters": self.k.max_iters, "loc": self.loc(head)})  # fmt: skip
        else:
            reg, lb, ub, step, _latch, var = counted
            self.stmts.append({"op": "for", "var": var, "lb": _c32(lb), "ub": _c32(ub),
                               "step": _c32(step), "body": body, "loc": self.loc(head)})  # fmt: skip
            self.env[reg] = E.const(lb + -(-(ub - lb) // step) * step, 32)
        for k, (r, s) in enumerate(zip(carried, slots)):
            self.env[r] = (
                self.read(s)
                if s is not None
                else Data(f"{r} after the loop at {self.loc(head)}")
            )
            # A register read after the loop only that every edge leaves at one
            # loop-invariant value is that value, not its slot's (whose entry value is a
            # placeholder, so it is a per-thread family): LLVM rematerializes `mov r,
            # %tid.x` (P1: TMEM addresses must be warp-uniform), `setp.eq p, tid, 0` or
            # `mov r, 0` (a tensormap staging buffer's zeroing, tma.py) in the loop.
            v = exits.get(k)
            if (isinstance(v, tuple) and not E.unsafe(v)
                    and E.free_vars(v).isdisjoint(inside)):  # fmt: skip
                self.env[r] = v

    def _loop_tries(self, node, carried, kinds, caps, seeds, counted, steps, divergent):
        """_loop_once until no slot needs a wider kind (_Widen); a divergent edge in a loop
        not translated as divergent raises _Divergent, the state restored. Returns its
        result and the snapshot before the loop (and handoff candidates)."""
        while True:
            snap, cands = self.snapshot(), self._handoff_candidates()
            try:
                return (*self._loop_once(node, carried, kinds, caps, seeds, counted, steps,
                                         divergent), (snap, cands))  # fmt: skip
            except _Widen:
                self.restore(snap)
                self._handoff_candidates(cands)
            except _Divergent:
                self.restore(snap)
                self._handoff_candidates(cands)
                raise

    def _counted(self, node: R.Loop, carried: list):
        """(register, lb, ub, step, latch If, for variable) if the loop is the rotated
        counted loop `do { ... iv += step; } while (iv <s ub)` with every exit at that
        latch test, constant step > 0 and ub, and iv constant on entry with lb < ub and
        no i32 wrap of its last value: then `for iv in [lb, ub) step step` runs the same
        iterations. Else None (a `while`)."""
        got = self._latch_count(node, carried)
        if got is None or got[5] != "lt.s32":
            return None
        return (*got[:5], self.fresh("i"))

    def _latch_count(self, node: R.Loop, carried: list):
        """(register, lb, ub, step, latch If, test) of a rotated counted loop as _counted
        takes it, its test `iv <s ub` ("lt.s32", _counted's `for`), `iv <u ub` with lb >= 0
        ("lt.u32", the same test) or `iv != ub` with ub - lb a multiple of step ("ne": iv
        reaches ub exactly, LLVM's test of a loop of known trips); the loop runs at most
        (ub - lb) / step trips (rounded up) whichever it is. Else None."""
        latch = node.body[-1] if node.body else None
        if (
            not isinstance(latch, R.If)
            or (latch.then, latch.else_)
            not in (([R.CONTINUE], [R.BREAK]), ([R.BREAK], [R.CONTINUE]))
            or _exits(node.body[:-1])
        ):
            return None
        assert latch.branch.guard is not None, "regions.py: an If is a guarded bra"
        reg, neg = latch.branch.guard
        cont_is_p = (latch.then == [R.CONTINUE]) != neg
        instrs = self.k.mem.cfg.blocks[latch.block].instrs
        defs = [(k, i) for k, i in enumerate(instrs) if reg in R.dests(i)]
        if not defs or defs[-1][1].guard is not None:
            return None
        k_setp, setp = defs[-1]
        m = re.fullmatch(r"setp\.(lt|ge|ne|eq)\.([su]32|b32)", setp.opcode)
        if (
            m is None
            or len(setp.operands) != 3
            or setp.operands[1][0] != "reg"
            or setp.operands[2][0] != "imm"
            or (m[1] in ("lt", "ge") and m[2] == "b32")
            or (m[1] in ("lt", "ne")) != cont_is_p
        ):
            return None
        test = "ne" if m[1] in ("ne", "eq") else f"lt.{m[2]}"
        iv, ub = setp.operands[1][1], setp.operands[2][1]
        incs = [
            i
            for b in node.blocks
            for i in self.k.mem.cfg.blocks[b].instrs
            if iv in R.dests(i)
        ]
        if iv not in carried or len(incs) != 1:
            return None
        add = incs[0]
        if (add.opcode not in ("add.s32", "add.u32") or add.guard is not None
                or not any(add is i for i in instrs[:k_setp]) or add.operands[1] != ("reg", iv)
                or add.operands[2][0] != "imm" or add.operands[2][1] <= 0):  # fmt: skip
            return None
        v, step = self.env.get(iv), add.operands[2][1]
        lb = self.uniform(v) if isinstance(v, tuple) else None
        if lb is None or not E.is_const(lb) or not lb[2] < ub:
            return None
        lb = lb[2]
        if (test == "lt.u32" and lb < 0) or (test == "ne" and (ub - lb) % step):
            return None  # (an unsigned test of a negative start; iv stepping over ub)
        if lb + -(-(ub - lb) // step) * step > 2**31 - 1:
            return None
        return iv, lb, ub, step, latch, test

    def _loop_once(
        self, node, carried, kinds, caps, seeds, counted, steps, divergent=False
    ):
        ivs, iv_steps, budget, loose = steps
        slots, env = [], dict(self.env)
        before = set(self.created)  # the names the loop cannot change (_let)
        if counted is not None:
            env[counted[0]] = E.var(counted[5], 32)
            before.discard(counted[5])
            # the `for` variable holds lb + step x t on trip t < trips: a basic induction
            # variable too (iv_bounds)
            self.iv_steps[counted[5]] = (counted[1], counted[3], 32, id(node), budget)
        live = self.tree.live_in.get(node.header, frozenset())
        for k, (r, kind, cap, seed) in enumerate(zip(carried, kinds, caps, seeds)):
            v = self.env.get(r)
            if v is None and r not in live:
                # Written before it is read in every iteration, read after the loop: its
                # entry value is never read, any value of its width (and address base,
                # learned from the body: the seed) will do.
                w = _reg_width(self.k.fn.regs.get(r, "b32"))
                v = seed if seed is not None else E.const(0, w)
            undefined = v is None or (not isinstance(v, Data) and E.has_undef(v))
            if undefined and self.k.exchanges and kind != "data":
                # Undefined on entry (on some threads at least), set on some threads in
                # the body (a predicated ld.shared of a cross-warp reduction): undefined at
                # the header of every trip (E.UNDEF, any value), so the threads that set it
                # before reading it keep their values (_select)
                slots.append(None)
                env[r] = E.undef(_reg_width(self.k.fn.regs.get(r, "b32")))
                continue
            if kind is None and self.carried_symbol(node, r, v):
                kinds[k] = kind = "sym"
            if isinstance(v, Data) or v is None or kind in ("data", "sym"):
                slots.append(None)
                env[r] = self.carried_data(r, v, kind)
                continue
            base = self.k.mem.slot_base(self, v)
            vk = kind or self.kind_of(v)
            part = self._thread_part(v, base) if kind is None and vk != "u" else None
            if kind is None and vk != "u" and part is None:
                # An entry value uniform within each warp but not
                # across the role (CuTe: warpgroup g starts its pipeline state at stage g)
                # splits the role into warp ranges, as a barrier address or a branch
                # condition does, so each range carries it in one variable.
                self.split_per_warp(v)
            s = self.new_slot(v, "u" if part is not None else vk, "c", base, part)
            self.stmts += self.assign(s, v)
            # An offset or an index (LSR: +8 per trip) alike; a family's entries share
            # the bound (tz of the thread expression bounds each instance's).
            off = self.content(s, v)
            tz = E.tz(off, self.slot_facts)
            for n in _slot_vars(s):
                self.slot_facts[n] = tz if cap is None else min(tz, cap)
            # A plain uniform integer whose every edge adds a constant (end_iteration checks
            # it, else the loop is translated again without): the constant part of its entry
            # value stays known (LLVM strength-reduces `base + 8 * i` into such a register:
            # an mbarrier array's start, mem._resolve)
            c0 = self.k.mem.entry_const(off, E.width(off))
            if ivs[k] and s[0] == "u" and s[3] is None and s[4] is None and c0:
                self.slot_iv[s[1]] = c0
            # ... and one with a constant entry that every back edge steps alike
            # (end_iteration checks the step _syntactic_step found) is a basic induction
            # variable (iv_bounds)
            if (
                iv_steps[k] is not None
                and s[0] == "u"
                and s[4] is None
                and E.is_const(off)
            ):
                self.iv_steps[s[1]] = (
                    off[2],
                    iv_steps[k],
                    E.width(off),
                    id(node),
                    budget,
                )
            if loose[k] is not None and s[0] == "u" and s[4] is None:
                self.iv_affine[s[1]] = (off, loose[k], E.width(off), id(node), budget)
            slots.append(s)
            env[r] = self.read(s)
        go = None
        exits: dict = {}  # P1: the value of each carried register at every edge, or None
        entry, act, cont = self.mask, None, None
        zero, one = E.const(0, 32), E.const(1, 32)
        if divergent:
            # Each thread's activity: it runs the loop where the mask holds; it runs an
            # iteration while `act`, and `cont` keeps the threads that took a back edge in
            # this one (their rest of it is masked off), active again at its end. The loop
            # runs while some thread is active.
            act = self.new_slot(one, "thread", "act")
            self.stmts += self.assign(act, E.select(entry, one, zero))
            cont = self.new_slot(zero, "thread", "cont")
            self.stmts += self.assign(cont, zero)
            go = self.new_slot(one, "u", "go")
            self.stmts += self.assign(go, self._any(act))
        elif counted is None:
            go = self.new_slot(E.const(1, 32), "u", "go")
            start = E.const(1, 32)
            if self.spec:  # a one-thread arm's loop runs where its thread runs the arm
                u, _v = self.split_mask()
                if not E.is_const(u, 1):
                    start = E.select(u, E.const(1, 32), E.const(0, 32))
            self.stmts += self.assign(go, start)
        # a `for` runs at least once too (_counted: lb < ub)
        saved, self.stmts = self.stmts, []
        self.hoist.append((saved, before, len(self.scopes) - 1, self.stmts))
        self.env = env
        mark = self.push_scope()
        self.loops.append(_Loop(carried, slots, kinds, caps, seeds, live, go,
                                counted[4] if counted else None, exits, ivs, iv_steps,
                                budget, loose, entry, act, cont))  # fmt: skip
        if self.xs is not None:
            self.xs.enter_body()
        if divergent:
            self.mask = E.and1(entry, E.cmp("ne", self.read(act), zero))
        try:
            self.run(node.body, inherit=False, fields=self._loop_work(node))
            if self.xs is not None:
                self._leave_body()
            if divergent:
                self.flush()
                self.stmts += self.assign(act, self.read(cont))
                self.stmts += self.assign(cont, zero)
                self.stmts += self.assign(go, self._any(act))
        finally:
            self.mask = entry
            self.loops.pop()
            self.hoist.pop()
            self.pop_scope(mark)
        body, self.stmts = self.stmts, saved
        return body, slots, go, exits

    def carried_symbol(self, node, r, v) -> bool:
        """Whether loop node carries register r, of entry value v, without a slot as a
        symbol of its own (the P0-6 pass, nbar.py); never here."""
        return False

    def carried_data(self, r, v, kind):
        """The header value of a register a loop carries without a slot: data, or (kind
        "sym": carried_symbol) the P0-6 pass's symbol."""
        return Data(f"{r} carried by the loop at {self.loc()}")

    def _leave_body(self) -> None:
        """The exchanges at the end of a loop body (xchg.State.leave_body)."""
        from . import xchg  # (it imports this module)

        if self.xs is None:
            return
        try:
            self.xs.leave_body()
        except xchg.Race as e:
            self.fail(self.cur, e.why())

    def _any(self, fam):
        """1 if an entry of the per-thread family `fam` (0 or 1 each) is 1, else 0: a
        balanced `or` of its variables."""
        xs = [E.var(n, fam[2]) for n in fam[1]]
        while len(xs) > 1:
            xs = [E.bin("or", xs[i], xs[i + 1]) if i + 1 < len(xs) else xs[i]
                  for i in range(0, len(xs), 2)]  # fmt: skip
        return xs[0]

    def _loop_work(self, node) -> dict:
        """The work fields a loop body starts with: those the enclosing region defined
        whose anchors all lie outside the loop, so every iteration sees their value (LLVM
        hoists a loop-invariant field's computation, e.g. a TLX megakernel's
        `off_h = cluster_cta_rank % H`, out of the work loop TTGIR defines it in)."""
        scope = self.work_scopes[-1]
        if not scope:
            return {}
        blocks = self.k.mem.cfg.blocks
        inside = {s["field"] for b in node.blocks for i in blocks[b].instrs
                  for s in self.k.work.get(id(i), ())}  # fmt: skip
        return {f: v for f, v in scope.items() if f not in inside}

    def _thread_part(self, v, base):
        """The thread-varying terms of a loop-carried value's offset from its base
        (mem.thread_part), to keep outside a uniform slot when the rest is uniform: the
        trip then adds uniform terms only, or end_iteration falls back to a family.
        None if there are none, or they hold data (a load or table: a family binds its
        per-thread values once) or an elect symbol (which no slot may carry)."""
        off = v if base is None else self.k.mem.rebase(self, v, base)
        part = self.k.mem.thread_part(off)
        if part is None or _has_elect(part) or _varying_data(part):
            return None
        return part if self.uniform(self.k.mem.minus(off, part)) is not None else None

    def end_iteration(self, brk: bool) -> None:
        """A back edge (or, brk, an exit edge) of the innermost loop: the carried slots
        take the registers' values, in parallel; an exit also clears the loop's flag. A
        slot (an offset from a base, or an index LSR steps by 8) keeps the trailing
        zeros assumed for it (a known-bits fixed point), else
        the loop is translated again with fewer. Under a mask other than the loop's entry
        mask (a masked If's arm, however deeply nested in uniform ones) the edge is taken by
        some threads only: the loop is translated again as a divergent loop (run_loop),
        where the edge's threads take it alone: its slots take the values on those threads,
        which stop running the iteration (and, at an exit, the loop)."""
        lp = self.loops[-1]
        entry = E.TRUE if lp.entry_mask is None else lp.entry_mask  # (nbar.py's rounds)
        if lp.act is None and self.mask != entry:
            if _has_elect(self.mask) or lp.entry_mask is None:
                self.fail(
                    self.cur,
                    "a loop exits or continues under a thread-varying condition "
                    "(divergent loop)",
                )
            raise _Divergent()
        carried, live, kinds, exits = lp.carried, lp.live, lp.kinds, lp.exits
        values = [self.env.get(r) for r in carried]
        _exit_values(exits, carried, live, values)  # the P1 pass reads them (run_loop)
        widened = False
        for k, (s, v) in enumerate(zip(lp.slots, values)):
            if s is None:
                continue
            bad = isinstance(v, Data) or v is None
            if carried[k] not in live and s[3] is None and not bad and E.reserved(v):
                if (
                    lp.seeds[k] is None
                ):  # read after the loop only: an address of this base
                    lp.seeds[k], widened = self.k.mem.slot_base(self, v), True
                    continue
                bad = True  # its base changes
            if carried[k] not in live and bad:
                kinds[k], widened = "data", True  # read after the loop only: Data there
                continue
            if bad:
                # A carried register the body turns into data
                # (an accumulator of data, e.g. TLX's `total_counts += tl.sum(...)` of a
                # data-dependent count) is Data in every iteration: the loop is translated
                # again with it Data at the header, so any root it reaches is refused
                # there (slice soundness) instead of the whole loop here.
                kinds[k], widened = "data", True
                continue
            off = self.content(s, v)
            kind = self.join(
                self.slot_kind(s), self.kind_of(v if s[4] is None else off)
            )
            if kind != self.slot_kind(s):  # a thread part no longer enough: the family
                kinds[k], widened = (kind if s[4] is None else self.kind_of(v)), True
            have = E.tz(off, self.slot_facts)
            if have < self.slot_facts.get(_slot_vars(s)[0], 0):
                lp.caps[k], widened = have, True
            if s[0] == "u" and s[1] in self.slot_iv and not self.k.mem.steps(off, s[1]):
                lp.ivs[k], widened = False, True  # not an induction variable
            step = self.iv_steps.get(s[1], (0, None))[1] if s[0] == "u" else None
            if not brk and step is not None and self.k.mem.step(off, s[1]) != step:
                lp.steps[k] = None  # no basic induction variable (iv_steps)
                self.iv_steps.pop(s[1], None)
                widened |= (
                    s[1] in self.iv_used
                )  # a bound rested on it: translated again
            step = self.iv_affine.get(s[1], (0, None))[1] if s[0] == "u" else None
            if not brk and step is not None and self.k.mem.step(off, s[1]) != step:
                lp.loose[k] = None  # (iv_affine)
                self.iv_affine.pop(s[1], None)
                widened |= s[1] in self.iv_used
        if widened:
            raise _Widen()
        if lp.act is not None:  # a divergent loop: the edge's threads alone
            zero, one = E.const(0, 32), E.const(1, 32)
            # the edge's threads, fixed before any variable the mask reads changes
            took = self.new_slot(one, "thread", "took")
            self.stmts += self.assign(took, E.select(self.mask, one, zero))
            m = E.cmp("ne", self.read(took), zero)
            values = [v if s is None else E.select(m, v, self.read(s))
                      for s, v in zip(lp.slots, values)]  # fmt: skip
            self.stmts += self._parallel_assign(lp.slots, values)
            if not brk:
                self.stmts += self.assign(lp.cont, E.select(m, one, self.read(lp.cont)))
            self.stmts += self.assign(lp.act, E.select(m, zero, self.read(lp.act)))
            return
        self.stmts += self._parallel_assign(lp.slots, values)
        if brk and lp.go is not None:
            self.stmts += self.assign(lp.go, E.const(0, 32))

    def _handoff_candidates(self, saved: tuple | None = None) -> tuple:
        """A copy of the kernel's handoff candidates (Kernel.handoff_cands, handoff_rings,
        handoff_loads, handoff_ring_loads, handoff_ring_spans, handoff_ring_open,
        handoff_ring_steps), or with
        `saved` those set back to it: a loop
        translated again (run_loop) drops what its aborted attempt recorded under the
        assumptions it refuted (a ring's bounds from a refuted induction variable)."""
        k = self.k
        if saved is not None:
            (k.handoff_cands, k.handoff_rings, k.handoff_loads, k.handoff_ring_loads,
             k.gring_cands, k.gring_loads, k.handoff_ring_spans, k.handoff_ring_open,
             k.handoff_ring_steps) = saved  # fmt: skip
        return ({r: set(v) for r, v in k.handoff_cands.items()}, set(k.handoff_rings),
                {r: set(v) for r, v in k.handoff_loads.items()},
                {r: set(v) for r, v in k.handoff_ring_loads.items()},
                {r: set(v) for r, v in k.gring_cands.items()},
                {r: set(v) for r, v in k.gring_loads.items()},
                {r: set(v) for r, v in k.handoff_ring_spans.items()},
                {r: set(v) for r, v in k.handoff_ring_open.items()},
                dict(k.handoff_ring_steps))  # fmt: skip

    def _syntactic_step(self, node, reg: str) -> int | None:
        """c if the only instruction of the loop that writes `reg` is an unguarded
        `add r, r, c` (c an immediate): the step of a basic induction variable, which every
        back edge must show (end_iteration); else None. (The loop's writes per register
        are found once per loop: Kernel.loop_defs.)"""
        defs = self.k.loop_defs.get(id(node))
        if defs is None:
            blocks, defs = self.k.mem.cfg.blocks, {}
            for b in node.blocks:
                for i in blocks[b].instrs:
                    for r in R.dests(i):
                        defs.setdefault(r, []).append(i)
            self.k.loop_defs[id(node)] = defs
        defs = defs.get(reg, [])
        if len(defs) != 1 or defs[0].guard is not None:
            return None
        i = defs[0]
        ops_ = i.operands
        if not re.fullmatch(r"add\.[bsu](32|64)", i.opcode) or len(ops_) != 3:
            return None
        if ops_[1] == ("reg", reg) and ops_[2][0] == "imm":
            return ops_[2][1]
        if ops_[2] == ("reg", reg) and ops_[1][0] == "imm":
            return ops_[1][1]
        return None

    def _loose_step(self, node, reg: str) -> int | None:
        """c if the only instruction of the loop that writes `reg` is an unguarded `add r,
        r, c` (_syntactic_step) or a `mov r, t` whose t only an unguarded `add t, r, c` of
        the loop writes (LLVM's counter whose next value the loop also uses, e.g. in its
        exit test); else None. A candidate only: every back edge must show the step
        (end_iteration), else the slot leaves iv_affine."""
        got = self._syntactic_step(node, reg)
        if got is not None:
            return got
        defs = self.k.loop_defs.get(id(node), {})
        mine = defs.get(reg, [])
        if len(mine) != 1 or mine[0].guard is not None:
            return None
        i = mine[0]
        if not re.fullmatch(r"mov\.[bsu](32|64)", i.opcode) or len(i.operands) != 2:
            return None
        src = i.operands[1]
        if src[0] != "reg":
            return None
        tdefs = defs.get(src[1], [])
        if len(tdefs) != 1 or tdefs[0].guard is not None:
            return None
        j = tdefs[0]
        ops_ = j.operands
        if not re.fullmatch(r"add\.[bsu](32|64)", j.opcode) or len(ops_) != 3:
            return None
        if ops_[1] == ("reg", reg) and ops_[2][0] == "imm":
            return ops_[2][1]
        if ops_[2] == ("reg", reg) and ops_[1][0] == "imm":
            return ops_[1][1]
        return None

    def _ring_bounds(self, off, nbytes: int):
        """(lo, hi, exact): the bytes [lo, hi) of a ring an access of nbytes at offset off
        (the same in every thread, no constant) may touch, every offset lo + nbytes k
        (exact), or None: from iv_bounds, else from affine_bounds (a remainder by any
        constant, loop variables whatever their entries), which is not `exact` where it
        took a signed remainder's dividend >= 0: an access there assumes it lies in the
        ring (a KIR assume per access: _ring_assume)."""
        b, exact = self.iv_bounds(off), True
        if b is None:
            self.iv_used.update(self.iv_affine)
            got = affine_bounds(self.iv_affine, off)
            if got is None:
                return None
            b, exact = got[:2], got[2]
        if (b[1] - b[0]) % nbytes:
            return None
        rel = E.bin("sub", off, E.const(b[0], 32))
        if E.div_exact(rel, nbytes, self.slot_facts) is None:
            return None
        return b[0], b[1] + nbytes, exact

    def _ring_assume(self, off, lo: int, hi: int, nbytes: int, what: str) -> None:
        """A KIR assume (change 16) that an access of nbytes at offset off lies in the
        ring [lo, hi) (`what`: the message's subject)."""
        o = E.ext(off, 64, True)
        inside = E.bin("and", E.cmp("sge", o, E.const(lo, 64)),
                       E.cmp("sle", o, E.const(hi - nbytes, 64)))  # fmt: skip
        self.assume(inside, what)

    def _stride_assume(self, name: str, off, lo: int, what: str) -> None:
        """For a strided ring channel `name` (Channels.steps: its elements the words lo + k
        S only), a KIR assume (change 16) that the access of the channel at offset `off`
        is one of its elements, (off - lo) a multiple of S, unless its form shows it (its
        terms that are no multiples of S, _terms_mod, sum to lo modulo S): a dense offset
        with an aligned constant may name a word between the elements, which belongs to no
        put of the channel (an input where it does stops there, undecided). Nothing for any
        other channel."""
        step = getattr(self.k.handoffs, "steps", {}).get(name)
        if not step:
            return
        off = E.resize(off, 32, False)
        rest = _terms_mod(off, step)
        if E.is_const(rest) and (rest[2] - lo) % step == 0:
            return
        d = E.bin("sub", E.ext(off, 64, True), E.const(lo, 64))
        self.assume(E.cmp("eq", E.bin("srem", d, E.const(step, 64)), E.const(0, 64)),
                    f"{what} of the handoff ring {name} is one of its elements, "
                    f"{step} bytes apart")  # fmt: skip

    def iv_range(self, n: str):
        """Signed bounds of basic induction variable n (iv_steps) over its loop's trips, the
        budget or fewer where its loop's latch test bounds them (loop_trips, _latch_count),
        recording the use (iv_used); None if n is none or its values leave its width."""
        v = self.iv_steps.get(n)
        if v is None:
            return None
        entry, step, w, loop, budget = v
        trips = min(budget, self.loop_trips.get(loop, budget))
        ends = (entry, entry + step * max(trips - 1, 0))
        if not (-(1 << (w - 1)) <= min(ends) and max(ends) < 1 << (w - 1)):
            return None
        self.iv_used.add(n)
        return min(ends), max(ends)

    def iv_bounds(self, e):
        """Signed bounds of e from the basic induction variables (iv_steps), or None (a
        handoff ring's bytes, _ring_rows; P1-2's fixed objects, bulk.fixed):
        induction_bounds; the variables are then `iv_used`."""
        self.iv_used.update(self.iv_steps)
        return induction_bounds(self.iv_steps, e)

    def _parallel_assign(self, slots: list, values: list) -> list:
        """slot := value for all pairs, as if simultaneous (temporaries where a value
        reads a slot assigned before it, or another entry of its own family)."""
        pairs = [(s, v) for s, v in zip(slots, values) if s is not None]
        written = set()
        temps, final = [], []
        for sl, x in pairs:
            names = {sl[1]} if sl[0] == "u" else set(sl[1])
            reads = E.free_vars(x)
            cross = sl[0] == "f" and any(
                (E.free_vars(y) & names) - {n} for n, y in zip(sl[1], self.instances(x))
            )
            if reads & written or cross:
                tmp = self.new_slot(x, self.slot_kind(sl), "tmp", sl[3], sl[4])
                temps += self.assign(tmp, x)
                x = self.read(tmp)
            final += self.assign(sl, x)
            written |= names
        return temps + final

    # ---------------------------------------------------------------- events
    def split_mask(self, mask=None):
        """(thread-uniform part, thread-varying part) of the current mask (or `mask`)."""
        uni, var = E.TRUE, E.TRUE
        for c in _conjuncts(self.mask if mask is None else mask):
            if E.thread_varying(c):
                var = E.and1(var, c)
            else:
                uni = E.and1(uni, c)
        return uni, var

    def active(self, cond):
        """Indices (threads() order) of the threads where cond holds; None if that depends
        on runtime values."""
        if not E.is_const(self._warp_instances(cond, self.w0, (0,))[0]):
            return None
        inst = self.instances(cond)
        if not all(E.is_const(x) for x in inst):
            return None
        return [i for i, x in enumerate(inst) if x[2]]

    def _emit_under(self, uni, stmt: dict) -> None:
        self.flush()
        if not E.is_const(uni, 1):
            stmt = {"op": "if", "cond": self.json(uni), "then": [stmt], "else": [],
                    "loc": self.loc()}  # fmt: skip
        self.stmts.append(stmt)

    def stmts_under(self, uni, stmt: dict) -> None:
        """Append stmt, inside `if uni` unless uni is true (pending events flushed)."""
        if not E.is_const(uni, 1):
            stmt = {"op": "if", "cond": self.json(uni), "then": [stmt], "else": [],
                    "loc": stmt["loc"]}  # fmt: skip
        self.stmts.append(stmt)

    def _thread_loop(self, items: list) -> dict:
        """`for t in [0, 32*nw): ... if cond_i(t): build_i(...) ...` for the per-thread
        events items [(cond, operands, build, loc)] in order, with thread t's values: the
        thread-major order of consecutive memory events (and asserts), which no spec
        sees. Uniform parts are bound before the loop; the subexpressions the body uses
        twice become lets at its top, as frontend/cute/interp.py's thread loops (address
        arithmetic is evaluated on every thread, as it executes on every thread), but one
        evaluated only inside a select arm becomes a lazy let (KIR change 42: evaluated at a
        read, so only where the arm is chosen, as before; _hoistable)."""
        for cond, operands, _b, _l in items:
            self._bind_deps([_lowered(x) for x in operands] + [_lowered(cond)])
        t = self.fresh("t")
        tv = E.var(t, 32)
        lane = E.bin("urem", tv, E.const(32, 32))
        m = {
            "%lane": lane,
            "%warp": E.bin(
                "add", E.bin("udiv", tv, E.const(32, 32)), E.const(self.w0, 32)
            ),
        }
        cache: dict = {}
        parts = []
        for cond, operands, build, loc in items:
            fv = set().union(*map(E.free_vars, operands + [cond]))
            m.update(
                {
                    v: E.cmp("eq", lane, E.const(0, 32))
                    for v in fv
                    if v.startswith("%elect")
                }
            )
            vals = [_lowered(E.subst(_lowered(e), m, cache)) for e in operands]
            parts.append(
                (_lowered(E.subst(_lowered(cond), m, cache)), vals, build, loc)
            )
        names = dict(self.names)
        order, shared, arms, count = _hoistable(
            [x for c, vals, _b, _l in parts for x in [c, *vals]], names, True
        )
        body = []
        for x in order:  # arms: the nodes evaluated only in select arms, lazily
            if x in shared or x in arms and count[x] > 1:
                n = f"{t}_{len(names) - len(self.names)}"
                body.append({"op": "let", "var": n, "expr": E.to_json(x, names, n),
                             "loc": items[0][3]})  # fmt: skip
                if x not in shared:
                    body[-1]["lazy"] = True  # KIR change 42
                names[x] = n
        for c, vals, build, loc in parts:
            inner = build(vals, lambda e: E.to_json(_lowered(e), names))
            if not E.is_const(c, 1):
                inner = {"op": "if", "cond": E.to_json(c, names), "then": [inner], "else": [],
                         "loc": loc}  # fmt: skip
            body.append(inner)
        return {"op": "for", "var": t, "lb": _c32(0), "ub": _c32(32 * self.nw), "step": _c32(1),
                "body": body, "loc": items[0][3]}  # fmt: skip

    def run_spin(self, node: R.Spin) -> None:
        """A spin on shared memory (regions.Spin), translated as nothing: its registers
        are Data after it, and its end is assumed, not checked (`spins`: the KIR's
        top-level `spins`, on which lkv.py reports P0-2 and P0-7 undecided), or on a
        counter word a counter wait (_end_spin). Its exit test, each load's value an
        unknown one (the same in every thread and trip), must be the same in every thread
        that runs it, on every trip until the loop's registers repeat (at most 4): one wait
        of those threads for a value of the words, not a test of each thread's own. In a P1
        pass each load is its smem_read (proxy.py), issued where the spin is."""
        body = self.k.mem.cfg.blocks[node.header].instrs[:-1]
        head, guard = body[0], node.branch.guard  # (regions._spin: loads, `@p bra`)
        assert guard is not None
        loads = {id(i) for i in node.loads}
        defs = sorted(self.tree.defs[node.header])
        env0, prev, tests, word = dict(self.env), None, [], None
        act = self.active(self.split_mask()[1])
        act = None if act is None else set(act)
        for trip in range(4):
            for i in body:
                if id(i) not in loads:
                    if ops.mnemonic(i.opcode) != "nanosleep":
                        self.step(i)
                    continue
                self.cur = i
                if trip == 0 and self.k.p1 is not None:
                    self.k.p1.execute(self, i, ops.mnemonic(i.opcode))
                if trip == 0 and len(loads) == 1 and re.search(r"\.[bsu]32$", i.opcode):
                    word = self._word(self.k.mem.address(self, i.operands[1]))
                (r,) = R.dests(i)
                w = _reg_width(self.k.fn.regs.get(r, "b32"))
                self.env[r] = E.var(f"spin_{i.line}", w)
            self.cur = node.branch
            c = self.env.get(guard[0])
            tests.append(c)
            if not isinstance(c, tuple):
                self.fail(node.branch, "a spin on shared memory whose exit test reads data "
                                       "other than the words it loads (slice soundness)")  # fmt: skip
            if _has_elect(c) or not (
                (self.uniform(c) is not None) if act is None
                else len({id(x) for k, x in enumerate(self.instances(c)) if k in act}) < 2
            ):  # fmt: skip
                self.fail(node.branch, "a spin on shared memory whose exit test differs "
                                       "between the threads that run it (divergent loop)")  # fmt: skip
            state = [self.env.get(r) for r in defs]
            if state == prev:
                break
            prev = state
        else:
            self.fail(node.branch, "a spin on shared memory whose registers do not repeat "
                                   "within 4 trips (divergent loop)")  # fmt: skip
        self.env = env0
        self._end_spin(node, head, word, tests)
        for r in defs:
            self.env[r] = Data(
                f"{r} after the spin on shared memory at {self.loc(head)}"
            )

    def _end_spin(self, node: R.Spin, head, word, tests: list) -> None:
        """A spin's record (run_spin): its word, the 32-bit word its one load reads at one
        constant address (None if it is none), is a counter candidate in a P0 pass
        (Kernel.counter_cands); on a counter word, an exit test of the counter shape the
        same on every trip (`tests`) makes it a `ctr_wait` (KIR change 35), else it is in
        `spins` (translated as nothing)."""
        if word is not None and self.k.p1 is None:
            self.k.counter_cands.add(word)
        test = None
        if word in self.k.counters and all(t == tests[0] for t in tests):
            (load,) = node.loads
            test = self._ctr_test(node, tests[0], E.var(f"spin_{load.line}", 32))
        if test is None:
            self.spins[head.line] = self.loc(head)
            return
        op, bound = test
        name, loc = self.k.counters[word], self.loc(head)
        self.cur = head
        self.thread_event([bound], lambda v, j: {"op": "event", "ev": "ctr_wait",
                          "ctr": name, "cmp": op, "bound": j(v[0]), "loc": loc}, tag="ctr")  # fmt: skip

    def _word(self, a) -> tuple | None:
        """(region, byte offset) of shared address a (window or generic) if it is a shared
        symbol plus an offset that is one constant in every thread of the role, else None:
        a counter word's identity (KIR change 35)."""
        from .mem import peel  # (it imports this module)

        if a is None or isinstance(a, Data):
            return None
        p = peel(a)
        if p is None or p[0][2][:3] not in ("%s:", "%S:"):
            return None
        off = self.uniform(E.resize(p[1], 32, False))
        if off is None or not E.is_const(off):
            return None
        return self._region(p[0][2][3:]), off[2]

    def _ctr_test(self, node: R.Spin, c, lv) -> tuple | None:
        """(cmp, bound) if the spin goes on exactly while `lv cmp bound` holds (lv: its load's
        32-bit value; cmp sle, slt, ule or ult; bound w=32, not reading lv), from its branch
        condition c (taken: another trip, or the exit), with the comparison and its operands
        as setp wrote them (either order) or negated; else None (KIR change 35)."""
        guard = node.branch.guard
        if guard is None:  # (a spin's branch is conditional: regions.Spin)
            return None
        neg, back = guard[1], node.branch.operands[0][1] == node.header
        taken = E.not1(c) if neg else c
        cont = taken if back else E.not1(taken)
        negated = cont[0] == "bin" and cont[2] == "xor" and E.is_const(cont[4], 1)
        if negated:
            cont = cont[3]
        if cont[0] != "cmp" or cont[1] not in _CTR_SWAP:
            return None
        op, a, b = cont[1], cont[2], cont[3]
        if b == lv and a != lv:
            op, a, b = _CTR_SWAP[op], b, a
        if negated:
            op = _CTR_NOT[op]
        if (a != lv or op not in ("sle", "slt", "ule", "ult") or isinstance(b, Data)
                or E.width(b) != 32 or lv[2] in E.free_vars(b)):  # fmt: skip
            return None
        return op, b

    def _counter_store(self, i, maybe: bool) -> bool:
        """A st.shared in the translation with counter words (KIR change 35): a scalar
        32-bit store of 0 at a word, under no data predicate (`maybe`), is its zeroing, a
        `ctr_init` per executing thread (True); any other store that may touch a word
        drops the word (CounterBreak)."""
        mem = next((x for x in i.operands if x[0] == "mem"), None)
        a = self.k.mem.address(self, mem) if mem is not None else None
        w = self._word(a)
        if (
            w in self.k.counters
            and not maybe
            and re.fullmatch(r"st\.shared(::cta)?\.[bsu]32", i.opcode)
        ):
            v = self.operand_value(i.operands[1], 32)
            if not isinstance(v, Data) and E.is_const(v, 0):
                name, loc = self.k.counters[w], self.loc()
                self.thread_event([], lambda _v, _j: {"op": "event", "ev": "ctr_init",
                                  "ctr": name, "loc": loc}, tag="ctr")  # fmt: skip
                return True
        self._counter_clobber(i, a, access_bytes(i.opcode))
        return False

    def _counter_add(self, i, mn: str, maybe: bool = False) -> bool:
        """An add to a counter word (KIR change 35): `red.shared.add.u32 [w], n`,
        `atom.shared.add.u32 d, [w], n` (d Data) or, through a mapa address (cluster.Remote),
        `red.shared::cluster.add.u32`, of a value n that is no data, under no data predicate
        (`maybe`): a `ctr_add` per executing thread (`cta`: the rank the mapa address names).
        False if it is none; an add of data, or one that may not happen (a counted add could
        release a spin that hangs), drops the word (CounterBreak), as a zeroing under a data
        predicate does (_counter_store)."""
        from . import cluster  # (it imports this module)

        adds = ("red.shared.add", "atom.shared.add", "red.shared::cluster.add")
        if mn not in adds or not i.opcode.endswith(".add.u32"):
            return False
        k = 1 if mn.startswith("atom") else 0
        a = cluster._address(self, i.operands[k])
        remote = isinstance(a, cluster.Remote)
        w = self._word(a.addr if remote else a)
        if w not in self.k.counters:
            return False
        if maybe:
            raise CounterBreak(w, f"{i.opcode} at {self.loc(i)} adds to the word under a data "
                                  "predicate (it may not happen)")  # fmt: skip
        n = self.operand_value(i.operands[k + 1], 32)
        if isinstance(n, Data):
            raise CounterBreak(w, f"{i.opcode} at {self.loc(i)} adds data to the word")
        where = cluster._cta(self, i, a.cta) if remote else {}
        name, loc = self.k.counters[w], self.loc()

        def build(v, j):
            e = {"op": "event", "ev": "ctr_add", "ctr": name, "n": j(v[0]), "loc": loc}
            if where:
                e["cta"] = j(v[1])
            return e

        self.thread_event([n] + ([where["cta"]] if where else []), build, tag="ctr")
        return True

    def _counter_clobber(self, i, a, nbytes) -> None:
        """A shared write other than a counter word's zeroing or add (_counter_store,
        _counter_add) that may touch a word's 4 bytes (_footprint) drops the word; one whose
        offsets have no static bounds (a ring index carried through a loop) is assumed to
        miss the words of its region on each input (a KIR assume, as _capture_assume)."""
        from . import bulk  # (it imports this module)

        if not self.k.counters or i is self._ctr_ok:
            return
        fp = self._footprint(a, nbytes, bulk._iv)  # (a swizzled offset: bulk.unswizzle)
        for region, off in self.k.counters:
            if fp and fp[0] == "dyn" and fp[1] == region:
                o, n = E.ext(fp[2], 64, True), fp[3]
                below = E.cmp("sle", E.bin("add", o, E.const(n, 64)), E.const(off, 64))
                self.assume(E.bin("or", below, E.cmp("sge", o, E.const(off + 4, 64))),
                            f"a shared write misses the counter word {region}+{off}")  # fmt: skip
                continue
            if any(_covers(fp, region, b) for b in range(off, off + 4)):
                raise CounterBreak((region, off), f"{i.opcode} at {self.loc(i)} may write "
                                                  "the word")  # fmt: skip

    def _polled(self, i) -> None:
        """A load of a timed poll (regions.Delay `loads`), which the model skips with its
        loop: its address must have one value for every thread and be one that an access
        of the role before the loop, in the same statement list and by threads that surely
        run, has (mem_event; so its bounds are checked there), else the variant is refused."""
        from .mem import _elem_bits, _vec  # mem.py imports this module

        self.cur = i
        g = self.k.mem._global(
            self, i, i.operands[1], _vec(i.opcode) * _elem_bits(i.opcode) // 8
        )
        if g is None:
            self.fail(i, "a timed poll's load from shared memory")
        name, off, _n = g
        if E.thread_varying(off) or not any(
            s is self.stmts and t == name and o == off for s, t, o in self.accessed
        ):
            self.fail(i, f"a timed poll's load of {name} at an address no access of the role "
                         "before the loop has: its bounds would not be checked")  # fmt: skip

    def mem_event(self, kind: str, tensor: str, off, n: int, part=None) -> None:
        """A gload/gstore/gatomic of n consecutive elements of `tensor` at element offset
        `off` (i64) by every issuing thread (`part`, KIR change 48: a gstore of `part`
        bytes of an element, `off` counting `part`-byte units). Under the policy `vectorize` (Triton: the
        TTGIR frontend's one event per tensor operation) the issuing threads are an axis
        of one event: thread t's values come from its expressions over %t = 32 WARP +
        LANE (the elected lane of an elect symbol is lane 0, which _check_elected makes
        invisible); and consecutive accesses of one instruction family (same kind,
        tensor, width, uniform condition and loc, nothing emitted in between but safe
        lets) whose offsets and conditions differ only in constants of one arithmetic
        progression are one event over another axis (an unrolled tl.load is many PTX
        loads); a load is over one thread per class of threads reading the same elements
        (_read_once). Without `vectorize` (CuTe: the CuTe frontend's events per issuing
        thread), or with a value no TExpr can carry (a metadata load or a division that
        may fail on another thread, a table), the event is issued per thread."""
        uni, var = self.split_mask()
        if E.is_const(uni, 1) and self.active(var) and not E.thread_varying(off):
            self.accessed.append((self.stmts, tensor, off))
        if not self.k.vectorize:
            self._per_thread_access(kind, tensor, off, n, part)
            return
        self._check_elected(var, [off])
        act = self.active(var)
        if act == []:
            return
        if act is not None and len(act) == 1:
            w, ln = self.threads()[act[0]]
            m = self.thread_subst(w, ln, E.free_vars(off) | E.free_vars(var))
            toff, tvar, threads = E.subst(off, m), E.TRUE, 1
            if self.bulk_issuer and self.k.det:
                lane = 32 if any(map(E.is_elect, _conjuncts(var))) else ln
                self.tags = {
                    **self.tags,
                    "issuer": {"e": "const", "v": 64 * w + lane, "w": 32},
                }
        else:
            tv = E.var("%t", 32)
            lane = E.bin("urem", tv, E.const(32, 32))
            m = {"%lane": lane, "%warp": E.bin("udiv", tv, E.const(32, 32))}
            m.update({v: E.cmp("eq", lane, E.const(0, 32))
                      for v in E.free_vars(off) | E.free_vars(var) if v.startswith("%elect")})  # fmt: skip
            toff, tvar, threads = E.subst(off, m), E.subst(var, m), 32 * self.nw
        toff, tvar = _lowered(toff), _lowered(tvar)
        if threads > 1 and not (_tensor_safe(toff) and _tensor_safe(tvar)):
            self._per_thread_access(kind, tensor, off, n, part)
            return
        if (
            threads > 1
            and kind == "gload"
            and "%t" not in E.free_vars(toff)
            and act is not None
        ):
            tvar, threads = (
                E.TRUE,
                1,
            )  # every issuing thread reads the same elements: once
        elif threads > 1 and kind == "gload":
            toff, tvar, threads = self._read_once(toff, tvar, threads)
        self._bind_deps([toff, tvar])  # in program order, as in thread_event
        key = (
            kind, tensor, n, uni, self.loc(), threads, self.w0, part,
            tuple(sorted(self.tags.items())),
        )  # fmt: skip
        p = self.pending
        if p is not None and not p.get("loop") and p["key"] == key \
                and _antiunify(p["offs"] + [toff]) is not None \
                and _antiunify(p["conds"] + [tvar]) is not None:  # fmt: skip
            p["offs"].append(toff)
            p["conds"].append(tvar)
            return
        self.flush()
        self.pending = {"key": key, "offs": [toff], "conds": [tvar]}

    def _read_once(self, toff, tvar, n: int):
        """(toff, tvar, threads) of a load over n threads (%t) reduced to one thread per
        class of threads that read the same elements under the same condition: those whose
        %t terms (the largest subexpressions over %t alone, all of %t's uses) agree. A
        layout that replicates a vector makes every warpgroup load all of it (TLX's
        8-warp backward: each of 256 threads loads 64 of the 128 rows of M), where the
        TTGIR frontend has one event per tensor element; Lean evaluates the replicas
        anyway. The element set, all P0-1 sees, stays; done when the classes' first
        threads are a + b*c for c in [0, k): %t becomes that, over k threads."""
        terms: dict = {}
        _t_terms(toff, terms)
        _t_terms(tvar, terms)
        if not terms:
            return toff, tvar, n
        cols = []
        for x in terms:
            vals = self._tvals.get((x, n))
            if vals is None:
                vals = [E.subst(x, {"%t": E.const(t, 32)}) for t in range(n)]
                vals = self._tvals[(x, n)] = (
                    tuple(v[2] for v in vals) if all(map(E.is_const, vals)) else ()
                )
            if not vals:
                return toff, tvar, n
            cols.append(vals)
        first: dict = {}
        for t, key in enumerate(zip(*cols)):
            first.setdefault(key, t)
        reps = sorted(first.values())
        k = len(reps)
        b = reps[1] - reps[0] if k > 1 else 1
        if k == n or any(r != reps[0] + c * b for c, r in enumerate(reps)):
            return toff, tvar, n
        rep = E.bin(
            "add", E.const(reps[0], 32), E.bin("mul", E.var("%t", 32), E.const(b, 32))
        )
        m = {"%t": rep}
        return E.subst(toff, m), E.subst(tvar, m), k

    def issuer_expr(self):
        """A bulk write's issuing thread (P2-1, kir.md change 51): 64 x %warp + %lane, lane 32
        for the elected lane of elect.sync (the same lane at every election)."""
        _uni, var = self.split_mask()
        elect = any(map(E.is_elect, _conjuncts(var)))
        return E.bin("add", E.bin("mul", E.WARP, E.const(64, 32)),
                     E.const(32, 32) if elect else E.LANE)  # fmt: skip

    def _bulk_group(self, i, mn: str) -> None:
        """cp.async.bulk.commit_group / wait_group{.read} N under policy `det` (P2-1): a
        bulk_commit / bulk_wait event of the role when every thread of the role executes it,
        else `bulk_partial` (the role's bulk writes lose their `issuer`, translate.py).
        Nothing for another instruction or without the policy."""
        if not (mn.startswith(_BULK_GROUP) and self.k.det):
            return
        uni, var = self.split_mask()
        act = self.active(var)
        n = i.operands[0] if i.operands else None
        commit = mn == _BULK_GROUP[0]
        if (
            act is None
            or len(act) != 32 * self.nw
            or (not commit and (n is None or n[0] != "imm"))
        ):
            self.bulk_partial = True
            return
        stmt = {"op": "event", "ev": "bulk_commit", "loc": self.loc()}
        if not commit:
            assert n is not None  # checked above
            stmt = {"op": "event", "ev": "bulk_wait", "n": n[1], "read": mn.endswith(".read"),
                    "loc": self.loc()}  # fmt: skip
        self._emit_under(uni, stmt)

    def _per_thread_access(
        self, kind: str, tensor: str, off, n: int, part=None
    ) -> None:
        loc, tags = self.loc(), dict(self.tags)
        extra = {} if part is None else {"part": part}
        ops_ = [off] + [self.issuer_expr()] * (self.bulk_issuer and self.k.det)
        self.thread_event(ops_, lambda v, j: {
            "op": "event", "ev": kind, "tensor": tensor, "mask": None,
            "offsets": _scalar_offsets(j(v[0]), n), **extra, "loc": loc, **tags,
            **({"issuer": j(v[1])} if len(v) > 1 else {})})  # fmt: skip

    def flush(self) -> None:
        """Emit what is pending: memory events (mem_event) as one event, or consecutive
        per-thread events (thread_event) as one thread loop."""
        p, self.pending = self.pending, None
        if p is None:
            return
        if p.get("loop"):
            self.stmts_under(p["key"][0], self._thread_loop(p["items"]))
            return
        kind, tensor, n, uni, loc, threads, _w0, part, tags = p["key"]
        sizes = {"k": len(p["offs"]), "t": threads, "j": n}
        want = tuple(a for a in _AXES if sizes[a] > 1)
        off = _vectorize(self, _antiunify(p["offs"]), sizes, want)
        if n > 1:
            j = {"t": "range", "shape": [n], "w": 64, "start": 0, "end": n}
            off = {"t": "bin", "shape": off["shape"], "w": 64, "o": "add", "a": off,
                   "b": _lift(j, ("j",), want, sizes)}  # fmt: skip
        cond = _antiunify(p["conds"])
        mask = None if cond is E.TRUE else _vectorize(self, cond, sizes, want)
        self.pending = None
        stmt = {"op": "event", "ev": kind, "tensor": tensor, "mask": mask, "offsets": off,
                "loc": loc, **dict(tags)}  # fmt: skip
        if part is not None:
            stmt["part"] = part
        if not E.is_const(uni, 1):
            stmt = {
                "op": "if",
                "cond": self.json(uni),
                "then": [stmt],
                "else": [],
                "loc": loc,
            }
        self.stmts.append(stmt)

    def thread_event(self, operands: list, build, tag: str = "event") -> None:
        """Emit an event once per issuing thread of the role. `operands` are the
        (possibly thread-varying) expressions it uses; build(values, to_json) returns the
        KIR statement for one thread's values. Consecutive ones of one `tag` and uniform
        condition share a thread loop (flush)."""
        uni, var = self.split_mask()
        self._check_elected(var, operands)
        act = self.active(var)
        if act == []:
            return
        if act is not None and len(act) == 1:
            self._emit_under(uni, self._thread_stmt(act[0], operands, build))
            return
        full = act is not None and len(act) == 32 * self.nw
        # Bind the uniform parts here, in program order: a part that may fail (a metadata
        # load) then flushes the earlier events first (_let), cutting the thread loop.
        self._bind_deps([_lowered(x) for x in operands] + [_lowered(var)])
        item = (E.TRUE if full else var, operands, build, self.loc())
        p = self.pending
        if p is not None and p.get("loop") and p["key"] == (uni, tag):
            p["items"].append(item)
            return
        self.flush()
        self.pending = {"loop": True, "key": (uni, tag), "items": [item]}

    def _check_elected(self, var, operands: list) -> None:
        """Under elect.sync the elected lane is unspecified (ISA elect.sync), so an event
        must not depend on which lane it is (H1): an elect symbol may appear only as one
        conjunct of the mask, itself or negated; every other conjunct must be the same in
        every lane of a warp, and the operands too. An operand never depends on the
        elected lane, under elect.sync or not (its threads' values would be lane 0's)."""
        if any(map(_has_elect, operands)):
            self.fail(
                self.cur, "an event operand depends on which lane elect.sync picks"
            )
        if not _has_elect(var):
            return
        elect = [c for c in _conjuncts(var) if _has_elect(c)]
        if len(elect) != 1 or not _bare_elect(elect[0]):
            self.fail(
                self.cur,
                "an event under elect.sync is also guarded by another condition on the "
                "elected lane",
            )
        for c in _conjuncts(var):
            if c is not elect[0] and self.per_warp(c) is None:
                self.fail(
                    self.cur,
                    "an event under elect.sync is also guarded by a condition that "
                    "depends on the lane",
                )
        for e in operands:
            if self.per_warp(e) is None:
                self.fail(
                    self.cur,
                    "an operand under elect.sync depends on which lane is elected",
                )

    def _thread_stmt(self, i: int, operands: list, build) -> dict:
        """build() with the operand values of thread i (threads() order) of the role."""
        fv = set().union(*map(E.free_vars, operands)) if operands else set()
        m = self.thread_subst(*self.threads()[i], fv)
        return build([E.subst(e, m) for e in operands], self.json)

    def full_warps(self, act: list, what: str) -> int:
        """The number of warps among the threads `act`, each of which must be fully
        active: `what` runs with the full member mask, undefined in PTX when a lane of the
        warp does not execute it (H3)."""
        lanes: dict = {}
        for i in act:
            lanes[i // 32] = lanes.get(i // 32, 0) + 1
        partial = sorted(self.w0 + w for w, n in lanes.items() if n != 32)
        if partial:
            self.fail(
                self.cur,
                f"{what} with only part of warp(s) {partial} active (undefined in PTX)",
            )
        return len(lanes)

    def collective(self, what: str) -> None:
        """A full-mask warp collective: every executing warp must be fully active (H3).
        Under a lane condition that depends on runtime values, a KIR assert per warp
        checks that its lanes agree on the condition (all active or none);
        without `vectorize` (CuTe: events per thread) every thread asserts that its lane
        agrees with lane 0 of its warp, in a thread loop: one assert of the condition's
        size, not one conjunct per warp and distinct lane value."""
        uni, var = self.split_mask()
        if _has_elect(var):
            self.fail(self.cur, f"{what} under elect.sync (one lane of the warp)")
        act = self.active(var)
        if act is not None:
            self.full_warps(act, what)
            return
        key = (id(self.stmts), var, uni)
        if self._uniform_checked.get(key) is self.stmts:
            return  # an earlier check in this statement list covers it
        self._uniform_checked[key] = self.stmts  # kept alive: its id is not reused
        msg = f"{what} with the full member mask: all lanes of a warp or none"
        if not self.k.vectorize:
            lane0 = E.subst(var, {"%lane": E.const(0, 32)})
            same = E.bin("or", E.and1(var, lane0), E.not1(E.bin("or", var, lane0)))
            loc = self.loc()
            saved, self.mask = self.mask, uni  # every thread checks, active or not
            try:
                self.thread_event([same], lambda v, j: {
                    "op": "assert", "cond": j(v[0]), "msg": msg, "loc": loc}, tag="assert")  # fmt: skip
            finally:
                self.mask = saved
            return
        inst = self.instances(var)
        ok = E.TRUE
        for w in range(self.nw):
            lanes = list(dict.fromkeys(inst[32 * w : 32 * w + 32]))
            ok = E.and1(
                ok, E.bin("or", _fold("and", lanes), E.not1(_fold("or", lanes)))
            )
        if not E.is_const(ok, 1):
            self._emit_under(uni, {"op": "assert", "cond": self.json(ok), "msg": msg,
                                   "loc": self.loc()})  # fmt: skip

    def aligned(self, what: str, defer: bool = False) -> None:
        """A .sync.aligned instruction: every thread of a warp executes it or none
        (ISA: .aligned), so the mask must be the same in all lanes of each warp. `defer`
        (an instruction that emits no event, outside loops): the execution is recorded
        and judged with the instruction's other executions once the role is translated
        (check_aligned_paths)."""
        uni, var = self.split_mask()
        elect = _has_elect(var)
        ok = E.is_const(var, 1) or not (elect or self.per_warp(var) is None)
        if defer and not elect and not self.loops:
            self.aligned_paths.append((self.cur, what, E.and1(uni, var), ok))
            return
        if not ok:
            self.fail(
                self.cur,
                f"{what} under a condition that differs between the lanes of a warp",
            )

    def check_aligned_paths(self) -> None:
        """The deferred executions of .aligned instructions (aligned(defer=True)). An
        instruction some execution of which runs under a mask that differs between the
        lanes of a warp is accepted when its executions together run it once in every
        thread of whole warps: their masks are pairwise disjoint and their union is the
        same in all lanes of each warp. regions.py emits a block reached on two paths on
        each of them, so LLVM's jump threading of `if (tid == 0) {init}; if (warp == 0)
        tcgen05.alloc` (the alloc block entered from the init block and from the else
        arm) gives two such executions, lane 0 and lanes 1-31. PTX leaves an .aligned
        instruction undefined unless all lanes of the warp evaluate the conditions on
        their paths identically; ptxas reconverges the warp before it (WARPSYNC), and the
        model takes one execution per warp, which a note records (Kernel.notes). Else
        refused, as an execution under a lane-varying mask always was."""
        execs: dict = {}
        for i, what, mask, ok in self.aligned_paths:
            execs.setdefault(id(i), (i, what, []))[2].append((mask, ok))
        for i, what, copies in execs.values():
            if all(ok for _, ok in copies):
                continue
            masks = [m for m, _ in copies]
            disjoint = all(
                E.is_const(x, 0)
                for a, b in itertools.combinations(masks, 2)
                for x in self.instances(E.and1(a, b))
            )
            union = _fold("or", masks)
            if not disjoint or self.per_warp(union) is None:
                self.fail(
                    i,
                    f"{what} under a condition that differs between the lanes of a warp",
                )
            warps = sorted({self.w0 + t // 32 for t in self.active(union) or ()})
            self.k.notes.append({"loc": self.loc(i), "msg": (
                f"{what} is reached by the lanes of warp(s) {warps} on {len(masks)} paths "
                "whose conditions differ between the lanes (each lane on one of them): PTX "
                "leaves an .aligned instruction undefined unless all lanes of the warp "
                "execute it convergently; the model takes one execution per warp, as "
                "when the warp reconverges before it")})  # fmt: skip

    def barrier_event(
        self,
        ev: str,
        sym: str,
        addr,
        mode: str,
        lanes: bool = False,
        extra=(),
        **fields,
    ) -> None:
        """An mbarrier event at byte offset `addr` of shared symbol `sym`; bar/idx are
        resolved once every role is translated (mem.Memory.barriers): the offset's
        constant part picks the array, the rest divided by 8 (exactly, else refused) is
        bound here. Modes: "once" (one event if any thread issues it: bar_init, wait),
        "count" (one arrive counting the issuing threads), "thread" (once per issuing
        thread). `lanes` (mode "thread": a TMA load several lanes of a warp issue, each
        with its own operands, tma.py): a field that varies across the issuing threads,
        and is not one value per warp (split_per_warp splits the role on that first), is
        each thread's own, in a thread loop (_issue); else it must be uniform. `extra`:
        events each issuing thread emits right after this one, with its own values
        [(operands, build)] (_issue: `build(values, to_json)` gives the statement), in
        the same thread loop (an asynchronous handoff put after its landing, change 36)."""
        a = self.uniform(addr)
        if a is None and ev == "bar_init" and not lanes:
            got = self._inits_per_thread(addr)
            if got is not None:
                for x in got:
                    self.barrier_event(ev, sym, x, mode, **fields)
                return
        if a is None:
            self.split_per_warp(addr)
            self.fail(
                self.cur, "mbarrier address varies across the threads of the role"
            )
        stmt: dict = {"op": "event", "ev": ev, "bar": None, "idx": None}
        count = None  # a bar_init's count, inline (BarrierUse.count)
        per = []  # `lanes`: (field, its expressions, a list?) of each thread's own
        for key, v in fields.items():
            if isinstance(v, (str, bool)):  # a name (desc) or a flag (leader)
                stmt[key] = v
                continue
            xs = v if isinstance(v, list) else [v]
            loose = [x for x in xs if self.uniform(x) is None]
            if lanes and loose:
                for x in loose:  # a value per warp splits the role, as without lanes
                    self.split_per_warp(x)
                stmt[key] = None  # filled per issuing thread (_issue)
                per.append((key, xs, isinstance(v, list)))
                continue
            us = []
            for x in xs:  # a list: a tma_load's coords
                u = self.uniform(x)
                if u is None:
                    self.split_per_warp(x)
                    self.fail(
                        self.cur,
                        f"mbarrier event operand '{key}' varies across the threads of the role",
                    )
                us.append(self.json(u))
                if ev == "bar_init" and key == "count":
                    count = _inline_json(u)
            stmt[key] = us if isinstance(v, list) else us[0]
        stmt["loc"] = self.loc()
        issued = self._issue(stmt, mode, per, extra)
        if issued is None:
            return
        if ev == "wait":
            self.waited.add((sym, a))
        c, rest = self.k.mem.split_offset(a)
        q = E.div_exact(rest, 8, self.arm_facts())
        if q is None:
            self.fail(
                self.cur,
                "mbarrier offset not provably a multiple of 8 bytes from its array",
            )
        if ev == "bar_init" and not E.is_const(rest, 0):
            self.fail(
                self.cur,
                "mbarrier initialized at an address that is not a constant of the kernel",
            )
        restj = None if E.is_const(q, 0) else self.json(E.resize(q, 32))
        init = c if ev == "bar_init" else None
        self.barriers.append(BarrierUse(
            stmt, sym, c, restj, E.interval(a), issued[2], stmt["loc"], init,
            self.k.srclocs.get(id(self.cur)) if init is not None else None,
            self.k.mem.init_key(self) if init is not None else (),
            self._readings(c, rest, a), forks=self.forks, count=count))  # fmt: skip
        self._emit_under(issued[0], issued[1])

    def one_issuer(self, var):
        """(t, cond, one) if only thread t (threads() order) of the role may run under the
        thread-varying condition var (false in every other thread): cond, its condition in
        that thread (thread-uniform: a divergent loop's runtime activity of the lane), and
        one(x), expression x in that thread, its elect symbols kept (which lane elect.sync
        elects is unspecified: a value from one, e.g. an elect.sync's predicate computed
        before the arm, stays elect-dependent, judged by the rules of the elected lane);
        else None."""
        if _has_elect(var) or E.is_const(var, 1):
            return None
        may = [t for t, x in enumerate(self.instances(var)) if not E.is_const(x, 0)]
        if len(may) != 1:
            return None
        wl = self.threads()[may[0]]

        def one(x):
            return E.subst(x, self.thread_subst(*wl))

        cond = one(var)
        return None if E.thread_varying(cond) else (may[0], cond, one)

    def _inits_per_thread(self, addr):
        """The addresses of an mbarrier.init whose address varies across the issuing
        threads, each thread initializing its own slot (TLX initializes an array of
        barriers with one thread per slot: `@(t < 4) mbarrier.init [base + 8 t], 65`): the
        active threads are known from the thread index (no runtime value, no elect symbol)
        and each one's address is the same in every other respect, so every distinct
        address is one init of its slot, issued if the role reaches the instruction
        (barrier_event, mode "once"). None otherwise (refused: an init per thread of a
        runtime choice of slot, or two threads initializing one slot, is not modeled)."""
        _uni, var = self.split_mask()
        if _has_elect(addr) or _has_elect(var):
            return None
        act = self.active(var)
        if not act:
            return None
        inst = self.instances(addr)
        out = list({id(inst[t]): inst[t] for t in act}.values())
        if len(out) != len(act) or any(E.thread_varying(x) for x in out):
            return None  # (two threads initializing one slot: refused, not merged)
        return out

    def arm_facts(self) -> dict:
        """slot_facts with the trailing zeros the open uniform If arms imply: an arm under
        `(x & (2^k - 1)) == 0`, or under the negation of `!= 0`, runs only where the
        variable x is a multiple of 2^k (`if i % 4 == 0: wait(bars + 2 * i)`). A variable
        keeps its value within the arm: a slot is assigned only on a loop's back and exit
        edges, which end the arm's iteration."""
        facts = None
        for c in self.uconds:
            neg = c[0] == "bin" and c[2] == "xor" and E.is_const(c[4], 1)
            c = c[3] if neg else c
            if (
                c[0] != "cmp"
                or c[1] != ("ne" if neg else "eq")
                or not E.is_const(c[3], 0)
            ):
                continue
            x = c[2]
            if (
                x[0] != "bin"
                or x[2] != "and"
                or x[3][0] != "var"
                or not E.is_const(x[4])
            ):
                continue
            m = E._unsigned(x[4][2], x[1])
            k = (m + 1).bit_length() - 1
            if k and m == (1 << k) - 1:
                facts = dict(self.slot_facts) if facts is None else facts
                facts[x[3][2]] = max(facts.get(x[3][2], 0), k)
        return self.slot_facts if facts is None else facts

    def _readings(self, c: int, rest, a) -> tuple:
        """BarrierUse.readings of the offset a = c + rest: counting the entry constants of
        its induction variables (slot_iv) as constant, and the arms of the one select on a
        uniform condition in a's top-level sum (LLVM if-converts `if c: wait(A[i]) else:
        wait(B[j])` into one wait on a selected address); each left out if none is in it
        or an arm's rest is not provably a multiple of 8. The JSON binds nothing (it is used
        only if c is no mbarrier): its terms are in scope at the event."""
        out: list[tuple] = []
        civ = self.k.mem.iv_const(rest, self.slot_iv) if self.slot_iv else 0
        if civ:
            w = E.width(rest)
            r = self._reading(c + civ, E.bin("sub", rest, E.const(civ, w)), w)
            if r is not None:
                out.append((None, (r,)))
        got = self.k.mem.select_arms(a)
        cond = None if got is None else self.uniform(got[0])
        if cond is not None:
            arms = []
            for x in got[1:]:
                c2, rest2 = self.k.mem.split_offset(x)
                arms.append(self._reading(c2, rest2, E.width(x)))
            try:
                if None not in arms:
                    out.append((E.to_json(cond, self.names), tuple(arms)))
            except E.ExprError:  # not expressible without a binding: no alternative
                pass
        return tuple(out)

    def _reading(self, c: int, rest, w: int):
        """(c mod 2^w, rest / 8 as KIR JSON or None for 0) of a reading of an mbarrier
        offset (_readings), or None: the rest not provably a multiple of 8, or not
        expressible without a binding."""
        q = E.div_exact(rest, 8, self.arm_facts())
        if q is None:
            return None
        try:
            j = None if E.is_const(q, 0) else E.to_json(E.resize(q, 32), self.names)
        except E.ExprError:  # not expressible without a binding: no alternative
            return None
        return c % (1 << w), j

    def _issue(self, stmt: dict, mode: str, per: list, extra=()):
        """(uniform condition, statement, issuer count in mode "count") for an event
        issued under the current mask, or None if no thread issues it. `per`
        (barrier_event): fields each issuing thread gives its own values, in a thread
        loop; `extra` (barrier_event): events each issuing thread emits after it, in that
        loop too (one is then made for them)."""
        uni, var = self.split_mask()
        ops = [x for _k, xs, _l in per for x in xs]
        self._check_elected(var, ops)
        act = self.active(var)
        if act == []:
            return None
        if self.k.p1 is not None:  # P1 pass: split by issuing warps (tmem.py)
            self.k.p1.issued(self, stmt["ev"], var, act, stmt)
            self.k.p1.every(self, stmt, var, act)  # P1-3: an arrive's `every`
        if per or extra:
            if mode != "thread":
                self.fail(self.cur, f"{stmt['ev']} with events of each issuing thread")

            def build(vals, j):
                it = iter(vals)
                for key, xs, is_list in per:
                    got = [j(next(it)) for _ in xs]
                    stmt[key] = got if is_list else got[0]
                return stmt

            full = act is not None and len(act) == 32 * self.nw
            cond = E.TRUE if full else var
            items = [(cond, ops, build, stmt["loc"])]
            items += [(cond, o, b, stmt["loc"]) for o, b in extra]
            return uni, self._thread_loop(items), None
        issuers = None
        if act is None:
            if mode == "once":
                self.fail(
                    self.cur,
                    "issued under a lane condition that depends on runtime values",
                )
            out = self._thread_loop([(var, [], lambda _v, _j: stmt, stmt["loc"])])
        elif mode == "once":
            out = stmt
        elif mode == "count":
            out, issuers = stmt, len(act)
        else:
            k = len(act)
            out = stmt if k == 1 else {
                "op": "for", "var": self.fresh("issuer"), "lb": _c32(0), "ub": _c32(k),
                "step": _c32(1), "body": [stmt], "loc": stmt["loc"]}  # fmt: skip
        return uni, out, issuers

    # ---------------------------------------------------------------- work
    def work(self, i, sites: list) -> None:
        """Work-item anchors resolved at instruction i (anchors.py, translate.py):
        "gate" emits one `work` event in a region once every declared field is defined
        in it (a branch arm counts the fields defined before it, run()), after the last
        definition (the TTGIR rule); "each" sets `work_<f>` and
        emits the event at every anchor (the CuTe rule; fields start at -1).

        An anchor counts only where it runs: under the mask and, for a load, the load's
        predicate (an assignment's register already holds the predicated merge); one no
        thread runs is skipped. "each" sets the field and emits the event inside `if` the
        thread-uniform part, whichever lanes run it (the CuTe frontend's rule,
        frontend/cute/ops_mem.py metadata_value: the work item is the role's; LLVM sinks
        an anchored load into lane-guarded uses, e.g. a row-predicated store); "gate"
        refuses a conditional one."""
        for site in sites:
            name = site["field"]
            cond = self.mask
            if site["kind"] in ("load", "get") and i.guard is not None:
                reg, neg = i.guard  # an int: predicated() refuses data for an event
                cond = E.and1(cond, E.not1(self.env[reg]) if neg else self.env[reg])
            uni, var = self.split_mask(cond)
            self._check_elected(var, [])
            act = self.active(var)
            if E.is_const(uni, 0) or act == []:
                continue  # no thread runs it here
            if self.k.work_mode != "each" and (act is None or not E.is_const(uni, 1)):
                self.fail(
                    i,
                    f"work field '{name}': the anchor runs under a condition "
                    + (
                        "that depends on runtime values in each lane"
                        if act is None
                        else "(gate rule: the work event must follow it unconditionally)"
                    ),
                )
            if site["kind"] == "novalue":  # defined here, no instruction holds it
                if (
                    name in self.k.work_per
                ):  # refused if the role needs it (translate.py)
                    self.novalue.setdefault(name, i)
                v = E.const(-1, 64)
            else:
                v = self.k.mem.anchor_value(self, i, site)
            if v is None:
                continue  # a load of another tensor on the anchored line
            z = self.uniform(v)
            if z is None:
                self.fail(
                    i,
                    f"work field '{name}': the anchor's value varies across the role's threads",
                    "error",
                )
            if self.k.work_mode == "each":
                fields = {
                    f: {"e": "var", "w": 64, "name": f"work_{f}"}
                    for f in self.k.work_fields
                }
                event = {"op": "event", "ev": "work", "fields": fields}
                if E.is_const(uni, 1):
                    self.emit(
                        {
                            "op": "let",
                            "var": f"work_{name}",
                            "expr": self.json(E.resize(z, 64)),
                        }
                    )
                    self.emit(event)
                else:  # the value is computed inside the `if` too (it may be a load)
                    self.flush()
                    body = self._lets([(f"work_{name}", E.resize(z, 64))])
                    body.append({**event, "loc": self.loc()})
                    self.stmts.append({"op": "if", "cond": self.json(uni), "then": body,
                                       "else": [], "loc": self.loc()})  # fmt: skip
                self.work_events += 1
                continue
            scope = self.work_scopes[-1]
            scope[name] = z
            if set(scope) >= set(self.k.work_fields):
                fields = {f: self.json(scope[f]) for f in self.k.work_fields}
                self.emit({"op": "event", "ev": "work", "fields": fields})
                self.work_events += 1
                scope.clear()

    # ---------------------------------------------------------- instructions
    def execute(self, i, cls: str) -> None:
        mn = ops.mnemonic(i.opcode)
        if mn == "lkv.outcome":  # a protocol region's outcome (proto.py)
            from . import proto  # proto.py imports this module lazily

            proto.outcome(self, i)
            return
        if self.k.p1 is not None:  # P1 pass: TMEM, named-barrier, P1-2 events (tmem.py)
            self.k.p1.execute(self, i, mn)
        if C._is_fork(i, mn):  # (cfg.py)
            self.forks += 1
        if cls == "event" and self._tracked():
            self._capture_write(i, mn)
        if self.k.gsync is not None:  # global synchronization (gsev.py)
            from . import gsev

            if gsev.hook(self, i, mn, cls):
                return
        if cls == "drop":
            self._bulk_group(
                i, mn
            )  # P2-1 (kir.md change 51; no result: the rest is a no-op)
            if self.xs is not None and mn in _CP_ASYNC_SYNC:
                from . import xchg  # (it imports this module)

                xchg.cp_async_sync(self, i, mn)  # (the landing of cp.async copies)
                return
            if mn == "ld.shared" and (
                i.opcode.endswith(".b128") or self._response_halves(i)
            ):  # a CLC response
                self.k.mem.execute(self, i, mn)  # (sync.py)
                return
            self._shared_drop(i, mn)
            if mn == "ld.shared" and self._known_load(i):
                return
            if self._handoff_load(i, mn):
                return
            if mn == "ld.shared" and self.xs is not None:
                from . import xchg  # (it imports this module)

                if xchg.load(self, i):
                    return
            if mn.startswith("ldmatrix") and self.xs is not None:
                from . import xchg  # (it imports this module)

                if xchg.load_matrix(self, i):
                    return
            if mn == "setp.f" and self._float_compare(i):
                return
            kind = (
                WarpData if self._warp_load(i, mn) or self._warp_float(i, mn) else Data
            )
            for r in R.dests(i):
                self.env[r] = kind(f"{i.opcode} at {self.loc(i)}")
            return
        if cls == "event" or mn == "ld.param" or mn.startswith(("mapa", "cvta")):
            self.k.mem.execute(self, i, mn)
            if mn.startswith(("bar.red.", "barrier.red.")):  # a bar.sync with a result
                self._barrier_red(i, mn)
            if cls == "event" and self.xs is not None:
                from . import xchg  # (it imports this module)

                xchg.event(self, i, mn)
            return
        base = mn.split(".")[0]
        if base in ("elect", "shfl", "vote", "redux"):
            self._collective(i, mn)
            return
        dsts = _dest_regs(i)
        values = self._value(i, mn, len(dsts))
        if len(values) != len(dsts):
            self.fail(i, f"{len(values)} results for {len(dsts)} destinations", "error")
        for r, v in zip(dsts, values):
            if r is not None:
                self.write(r, v)

    def _shared_drop(self, i, mn: str, maybe: bool = False) -> None:
        """A dropped write of shared memory (st.shared, stmatrix, atom/red.shared:
        shared_write) closes the tensormap staging buffers it may overlap (tma.py); a
        st.shared may also zero one, unless `maybe` (under a data predicate: it may not
        happen). It may also write warp-specialize captures (_capture_store,
        _capture_write) and handoff channels (_handoff_store)."""
        kind = shared_write(mn)
        # a counter word's zeroing or add: no write of it (_counter_clobber)
        self._ctr_ok = None
        if self.k.counters and kind == "st.shared" and self._counter_store(i, maybe):
            self._ctr_ok = i
        elif (
            self.k.counters
            and kind in ("atom.shared", "red.cluster")
            and self._counter_add(i, mn, maybe)
        ):
            self._ctr_ok = i
        if kind is not None and self.xs is not None:
            from . import xchg  # (it imports this module)

            if kind == "st.shared":
                xchg.store(self, i, maybe)
            else:  # stmatrix, atom/red.shared
                xchg.clobber_site(self, i, self._write_site(i, mn))
        if kind in ("st.shared", "stmatrix"):
            self._handoff_store(i, maybe)
        if kind == "st.shared":
            self.k.mem.tma.staging_store(self, i, maybe)
            self._capture_store(i, maybe)
        elif kind == "stmatrix":  # (tma.CLOSE_ALL)
            self.k.mem.tma.close_staging(self)
            self._capture_write(i, mn, checked=True)
        elif kind in ("atom.shared", "red.cluster"):  # as a generic one (mem.py)
            self.k.mem.execute(self, i, mn)
            self._capture_write(i, mn)

    # ------------------------------------------------- warp-specialize captures
    def _capture_bytes(self, i, op) -> list | None:
        """[(shared symbol, byte)] of the bytes a scalar or vector st/ld.shared i
        accesses through address operand op, if the address is the same constant in
        every thread of the role; else None."""
        t = i.opcode.rsplit(".", 1)[-1]
        if i.base not in ("ld", "st") or not re.fullmatch(r"[bsu](8|16|32|64)", t):
            return None  # (stmatrix: bytes over the lanes, unknown here)
        n = next(
            (int(m[1:]) for m in i.opcode.split(".") if re.fullmatch(r"v\d", m)), 1
        )
        try:
            sym, off = self.k.mem._smem(self, i, op)
        except Unsupported:
            return None
        u = self.uniform(off)
        if u is None or not E.is_const(u):
            return None
        nb = n * int(t[1:]) // 8
        return [(sym, u[2] + b) for b in range(nb)]

    def _capture_store(self, i, maybe: bool) -> None:
        """A st.shared in a kernel with a warp-specialize dispatch (the captures,
        frontend_ptx.md "Threads and roles"): the default's st.shared before its first
        fork barrier records the bytes it writes if every thread of the role runs it (a
        store of only some may land before another thread's earlier one; no predicate,
        `if` or loop around it, but the decision of a dispatch that may run no round on
        its round side, under which the workers read it, run_gated) and stores one value
        in every thread that depends on nothing but the launch (parameters, program id,
        shared symbols, metadata): a worker reads that value between its first and
        second fork barrier (a byte an earlier asynchronous or remote write may touch is
        unknown).
        Any other st.shared before its role's second fork barrier (an unknown address,
        under a condition, of a value of the role, a worker's, the default's after its
        first fork barrier) records no capture: a write of the bytes it may touch
        (_capture_clobber).
        A part of a split default (translate.split_role, after the parts before it,
        caps0) keeps a byte an earlier part stored only if it stores the same value there
        and its own asynchronous writes so far miss it (the earlier parts' later writes
        made it unknown or assumed they miss it, _capture_assume); another value, or a byte
        already unknown, is unknown: the parts' stores are not ordered."""
        caps = self.k.captures
        if caps is None or self.forks > 1:
            return
        mem = next((x for x in i.operands if x[0] == "mem"), None)
        where = self._capture_bytes(i, mem) if mem else None
        vals = None
        if (
            where is not None
            and self.name == "default"
            and not self.forks
            and not maybe
            and not self.loops
            # (a gate given by its expanded lets, record_gate, is compared expanded)
            and [self._expand_lets(u) for u in self.uconds]
            in ([], [self.k.gate_conds[j] for j in sorted(self.k.gate_conds)])
        ):
            uni, var = self.split_mask()
            act = self.active(var)
            if E.is_const(uni, 1) and act is not None and len(act) == 32 * self.nw:
                vals = self._capture_values(i, len(where))
        if vals is None or where is None:  # no capture: the bytes it may touch
            a = self.k.mem.address(self, mem) if mem else None
            self._capture_clobber(i, a, access_bytes(i.opcode), checked=True)
            return
        before = self.caps0[0] or {}
        start = self.caps0[1]  # (capture_dirty when the part started)
        own = [v for key, v in self.k.capture_dirty.items() if start.get(key) is not v]
        for k, b in enumerate(where):
            prev = before.get(b, _ABSENT)
            if prev is not _ABSENT and prev is not vals[k]:
                caps[b] = None
                continue
            # Not over an earlier asynchronous write (the part's own, where an earlier part
            # stored the byte), unless it was assumed to miss the byte (_capture_assume:
            # the KIR assume holds there or the role stops).
            fps = own if prev is not _ABSENT else list(self.k.capture_dirty.values())
            hit = any(b not in missed and _covers(fp, self._region(b[0]), b[1])
                      for fp, missed in fps)  # fmt: skip
            caps[b] = None if hit else vals[k]

    def _capture_values(self, i, nb: int) -> list | None:
        """The bytes (8-bit expressions, little-endian) a st.shared i writes, if every
        element is one value in every thread of the role and depends on nothing but the
        launch; else None."""
        t = i.opcode.rsplit(".", 1)[-1]
        w = int(t[1:])
        src = i.operands[1]
        elems = src[1] if src[0] == "vec" else (src,)
        out = []
        known = 0
        for op in elems:
            v = self.operand_value(op, w)
            if isinstance(v, AddrBits):  # an address's bits (an i64's half): exact
                v = v.expr
            if not isinstance(v, Data):
                v = self.uniform(E.resize(v, w, False) if E.width(v) != w else v)
            if (
                v is not None
                and not isinstance(v, Data)
                and not _launch_only(v, self.k.mem.used_params, self.created)
            ):
                v = self._expand_lets(v)  # as record_gate
            if (
                v is None
                or isinstance(v, Data)
                or not _launch_only(v, self.k.mem.used_params, self.created)
            ):
                # An element of a vector store that is
                # no value of the launch (e.g. the TMEM base read back from tcgen05.alloc's
                # slot) is an unknown capture, its bytes None; the vector's other elements
                # stay captures (was: the whole store recorded none). A worker's load of
                # an unknown byte leaves its register Data (_capture_load).
                out += [None] * (w // 8)
                continue
            known += 1
            out += [E.trunc(E.bin("lshr", v, E.const(8 * b, w)), 8) if w > 8 else v
                    for b in range(w // 8)]  # fmt: skip
        return out if len(out) == nb and known else None

    def _known_load(self, i) -> bool:
        """An ld.shared whose destinations the model knows: a capture (_capture_load) or, in
        a P1 pass, of tcgen05.alloc's slot, the TMEM allocation's address (tmem.py)."""
        return self._capture_load(i) or (
            self.k.p1 is not None and self.k.p1.base_load(self, i)
        )

    def _capture_load(self, i) -> bool:
        """A worker's ld.shared between its first and second fork barrier of every byte
        the default stored before its first one (_capture_store): its destination(s) get
        the stored values. False (the destinations stay Data) otherwise."""
        caps = self.k.captures
        if caps is None or None in caps or self.name == "default" or self.forks != 1:
            return False
        if self.k.gate_at is not None and not self.gated:
            return False  # before its region: the default may have run no round
        mem = next((x for x in i.operands if x[0] == "mem"), None)
        where = self._capture_bytes(i, mem) if mem else None
        t = i.opcode.rsplit(".", 1)[-1]
        w, signed = int(t[1:]), t[0] == "s"
        dst = i.operands[0]
        regs = [x[1] for x in (dst[1] if dst[0] == "vec" else (dst,))]
        if where is None:
            return mem is not None and self._capture_select_load(
                i, mem, regs, w, signed
            )
        if any(r is None for r in regs) or len(regs) * w // 8 != len(where):
            return False
        # Forward each destination register of a
        # vector ld.shared whose own bytes are all known captures; the others stay Data
        # (register k holds exactly bytes [k w/8, (k+1) w/8) of the access).
        nb = w // 8
        parts = [where[k * nb : (k + 1) * nb] for k in range(len(regs))]
        known = [all(caps.get(b) is not None for b in p) for p in parts]
        if not any(known):
            return False
        for k, r in enumerate(regs):
            if not known[k]:
                self.env[r] = Data(f"{i.opcode} at {self.loc(i)}")
                continue
            bs = [caps[b] for b in parts[k]]
            v = _whole(bs, w)  # (the stored value itself: no narrow byte pieces)
            v = _bytes_value(bs, w) if v is None else v
            rw = _reg_width(self.k.fn.regs.get(r, "b32"))
            self.write(r, E.ext(v, rw, signed) if rw > w else v)
            self.k.capture_forwarded.update(parts[k])
        return True

    def _capture_select_load(self, i, mem, regs: list, w: int, signed: bool) -> bool:
        """_capture_load of an address that picks one of a few constant offsets by
        conditions that are the same in every thread of the role (LLVM's select of a capture
        slot by the CTA's cluster rank: `selp off, A, B, rank < 3`): each destination gets
        the select, by those conditions, of the values stored at the candidates, if every
        byte of every candidate is a known capture; False (the destinations stay Data)
        otherwise. Every candidate's bytes count as read (check_capture_barriers)."""
        caps = self.k.captures
        if caps is None or any(r is None for r in regs):
            return False
        try:
            sym, off = self.k.mem._smem(self, i, mem)
        except Unsupported:
            return False
        u = self.uniform(off)
        leaves = _select_leaves(u, 8) if u is not None else None
        nb = w // 8
        if not leaves or any(caps.get((sym, c + b)) is None
                             for c in leaves for b in range(nb * len(regs))):  # fmt: skip
            return False

        known: dict = caps

        def value(e, k: int):
            if e[0] == "select":
                return E.select(e[2], value(e[3], k), value(e[4], k))
            bs = [known[(sym, e[2] + k * nb + b)] for b in range(nb)]
            v = _whole(bs, w)
            return _bytes_value(bs, w) if v is None else v

        for k, r in enumerate(regs):
            v = value(u, k)
            rw = _reg_width(self.k.fn.regs.get(r, "b32"))
            self.write(r, E.ext(v, rw, signed) if rw > w else v)
        self.k.capture_forwarded.update(
            (sym, c + b) for c in leaves for b in range(nb * len(regs))
        )
        return True

    def _write_only_output(self, i) -> bool:
        """Whether st.global i stores to a tensor the policy's
        `data_pred_ok` names (Kernel.data_pred_ok; recorded in Kernel.data_pred_writes for
        translate._translate's check that the kernel never reads it)."""
        ok = self.k.data_pred_ok
        mem = next((x for x in i.operands if x[0] == "mem"), None)
        if not ok or mem is None or mem[3] is not None:
            return False
        from .mem import peel  # (it imports this module)

        a = self.k.mem.address(self, mem)
        p = None if isinstance(a, Data) else peel(a)
        if p is None or not p[0][2].startswith("%g:") or p[0][2][3:] not in ok:
            return False
        self.k.data_pred_writes.setdefault(
            p[0][2][3:], (i.opcode, f"{self.loc(i)} (PTX line {i.line})")
        )
        return True

    def _float_compare(self, i) -> bool:
        """setp.{eq,ne,equ,neu}{.ftz}.{f32,f16,bf16} p{|q}, a, b with one operand a
        constant and the other a known value (the bits of a float metadata element or of
        a scalar parameter, whose KIR param holds them: mem.py): the comparison as one on
        the bits, exact (ISA setp: a NaN compares unordered, -0 equals +0, .ftz flushes
        subnormal inputs to zero), written as an integer setp's. False for any other form
        (the op table's drop: data)."""
        parts = i.opcode.split(".")
        fmt = _FLOAT_FORMATS.get(parts[-1])
        mods = [m for m in parts[1:-1] if m != "ftz"]
        if fmt is None or len(mods) != 1 or len(i.operands) != 3:
            return False
        w = fmt[0]
        x, y = (self._float_operand(i.operands[k], w) for k in (1, 2))
        if x is None or y is None or not (E.is_const(x) or E.is_const(y)):
            return False
        a, c = (y, x) if E.is_const(x) else (x, y)
        p = _float_cmp(mods[0], a, c[2] & ((1 << w) - 1), fmt, "ftz" in parts)
        if p is None:
            return False
        for r, v in zip(_dest_regs(i), (p, E.not1(p))):
            if r is not None:
                self.write(r, v)
        return True

    def _float_operand(self, op, w: int):
        """A float setp operand as its w bits: a 32-bit literal (0f...) of an f32
        comparison, an integer literal, or a register holding a known value of at least w
        bits (truncated); else None."""
        if op[0] in ("f32", "f64"):
            return E.const(op[1], 32) if op[0] == "f32" and w == 32 else None
        if op[0] == "imm":
            return E.const(op[1], w)
        v = self.env.get(op[1]) if op[0] == "reg" else None
        if v is None or isinstance(v, Data) or E.width(v) < w:
            return None
        return v if E.width(v) == w else E.trunc(v, w)

    def _warp_float(self, i, mn: str) -> bool:
        """A floating-point instruction (the op table's
        drop of floats: arithmetic, comparison, conversion, select) whose register sources
        are all WarpData or values the same in all lanes of each warp (literals are) has a
        result the same in all lanes of each warp too: WarpData (a compare of a
        warp-uniform read-back, _warp_load, branches each warp together)."""
        if mn.split(".")[0] not in _WARP_FLOAT_OPS or i.guard is not None:
            return False
        try:
            why = ops.classify(i)[1]
        except ops.UnknownInstruction:
            return False
        if not str(why).startswith("floating-point"):
            return False
        dsts = set(R.dests(i))
        for op in i.operands:
            if op[0] in ("imm", "f32", "f64"):
                continue
            if op[0] != "reg":
                return False
            if op[1] in dsts and op is i.operands[0]:
                continue
            v = self.env.get(op[1])
            if isinstance(v, WarpData):
                continue
            if v is None or isinstance(v, Data):
                return False
            if E.thread_varying(v) and self.per_warp(v) is None:
                return False
        return True

    def _warp_load(self, i, mn: str) -> bool:
        """A scalar ld.shared, unguarded, outside any
        lane condition, of an address the same in every thread, right after an aligned
        CTA barrier (barrier.sync / bar.sync, the instruction before it in its basic
        block): the warp leaves the barrier converged and runs the load as one
        instruction for all its lanes, which read the same bytes, so its value is
        WarpData (TLX's `if tl.min(a) < 1.0:` reads the reduction back from one shared
        word after the barrier; a branch on it keeps each warp together, _inert)."""
        if mn != "ld.shared" or i.guard is not None or ".v" in i.opcode:
            return False
        if not E.is_const(self.split_mask()[1], 1):
            return False
        mem = next((x for x in i.operands if x[0] == "mem"), None)
        if mem is None or mem[3] is not None:
            return False
        a = self.k.mem.address(self, mem)
        if isinstance(a, Data) or E.thread_varying(a) or _has_elect(a):
            return False
        pos = self.k.warp_load_pos
        if pos is None:
            pos = {id(x): (blk.instrs, k) for blk in self.k.mem.cfg.blocks.values()
                   for k, x in enumerate(blk.instrs)}  # fmt: skip
            self.k.warp_load_pos = pos
        at = pos.get(id(i))
        if at is None or at[1] == 0:
            return False
        prev = at[0][at[1] - 1]
        bar = ops.mnemonic(prev.opcode)
        return prev.guard is None and bar in (
            "barrier.sync",
            "barrier.sync.aligned",
            "bar.sync",
        )

    def _region(self, sym: str) -> str:
        return _region(self.k, sym)

    def _footprint(self, a, nbytes: int | None, iv=None, act=None, dyn: bool = False):
        """The shared bytes a write of nbytes per executing thread at address a (window
        or generic; a mapa Remote or Peer: its address in that CTA) may touch: (region,
        lo, hi) over the threads of the role that may execute it, whichever lane
        elect.sync elects (all of them where that depends on runtime values; `act`: those
        threads, given), () if none may, ("dyn", region, offset, nbytes) if the offsets
        have no static bounds (_capture_assume), None if the address is no shared symbol
        plus an offset or its offset depends on the elected lane (any byte). `iv`: the
        bounds of an offset (default `bounds`; P1-2's pruning: bulk._iv). `dyn`: the "dyn" form whatever the
        bounds (_capture_clobber)."""
        from . import cluster  # (it imports this module)
        from .mem import peel

        if isinstance(a, (cluster.Remote, cluster.Peer)):
            a = a.addr
        if a is None or isinstance(a, Data) or nbytes is None:
            return None
        p = peel(a)
        if p is None or p[0][2][:3] not in ("%s:", "%S:"):
            return None
        if act is None:
            act = self.active(_any_elected(self.split_mask()[1]))
        if act is None:
            act = list(range(32 * self.nw))
        if not act:
            return ()
        off = E.resize(p[1], 32, False)
        if _has_elect(off):
            return None
        vals = [off]
        if E.thread_varying(off):
            inst = self.instances(off)
            vals = list({id(inst[t]): inst[t] for t in act}.values())
        rs = [(iv or bounds)(v) for v in vals]
        region = self._region(p[0][2][3:])
        if dyn or any(
            r is None for r in rs
        ):  # (a loop-carried, strength-reduced offset)
            return ("dyn", region, off, nbytes)
        lo, hi = min(r[0] for r in rs), max(r[1] for r in rs)
        return region, lo, hi + nbytes

    def _capture_clobber(self, i, a, nbytes: int | None, asynchronous: bool = False,
                         remote: bool = False, checked: bool = False):  # fmt: skip
        """A shared write that records no capture, of nbytes per executing thread at
        address a, for the warp-specialize captures: the captured bytes its footprint fp
        (_footprint) may touch become unknown, all of them if fp is None; if some worker
        already read a capture and the write may touch a known one, the kernel is refused
        (roles are translated one after the other, the default first). A write after its
        role's second fork barrier follows every worker's reads, unless it is another
        CTA's (`remote`: no barrier of this CTA orders it). An asynchronous or remote write
        may land after a later store: its footprint stays dirty, so the default records no
        capture over it. A write whose offsets have no static bounds keeps the captures,
        under a KIR assume that it misses them (_capture_assume). First the handoff
        channels (_handoff_clobber), unless the caller `checked` them. The footprint (the
        offset's instances over the role's threads) is computed only for a write that can
        matter: in the translation with handoff channels, and for the captures not in a
        kernel without them, nor after the second fork barrier."""
        self._counter_clobber(i, a, nbytes)
        handoffs = bool(self.k.handoffs) and not checked
        caps = self.k.captures
        if not handoffs and (caps is None or (self.forks > 1 and not remote)):
            return
        fp = self._footprint(a, nbytes)
        if handoffs:
            fh = self._handoff_footprint(a, nbytes)
            if fh is None and nbytes is None:  # a copy of a size of the model
                fh = self._sized_footprint(i, a)
            self._handoff_clobber(i, fh, a, nbytes)
        if caps is None or fp == () or (self.forks > 1 and not remote):
            return
        if (fp is not None and fp[0] != "dyn" and self.k.capture_forwarded
                and any(v is not None and b is not None and _covers(fp, self._region(b[0]), b[1])
                        for b, v in caps.items())):  # fmt: skip
            # interval bounds of a varying offset too wide to keep the write off a capture
            # some worker read (a ring of DSMEM slots that ends at the captures): assumed
            # per input to miss it instead; a constant offset over one, or one that varies
            # by lane under elect.sync (the assume would name the elected lane), stays
            # refused
            dfp = self._footprint(a, nbytes, dyn=True)
            if (
                dfp is not None
                and dfp[0] == "dyn"
                and not E.is_const(dfp[2])
                and not (_has_elect(self.split_mask()[1]) and E.thread_varying(dfp[2]))
            ):
                fp = dfp
        missed: frozenset = frozenset()
        if fp is not None and fp[0] == "dyn":  # assumed per input instead
            missed = self._capture_assume(fp)
        if asynchronous or remote:
            self.k.capture_dirty[(id(i), self.name, self.w0, self.nw)] = (fp, missed)
        if fp is not None and fp[0] == "dyn":
            return None
        hit = [b for b in caps if b is not None
               and (fp is None or _covers(fp, self._region(b[0]), b[1]))]  # fmt: skip
        if self.k.capture_forwarded and (
            fp is None or any(caps[b] is not None for b in hit)
        ):
            self.fail(i, "a shared write that may overwrite a warp-specialize capture "
                         "another role read before its second fork barrier")  # fmt: skip
        if fp is None:
            caps.clear()  # (the known bytes are forgotten: every read is Data)
            caps[None] = None
            return
        for b in hit:
            caps[b] = None

    def _capture_assume(self, fp) -> frozenset:
        """A write with offsets `off` (fp: ("dyn", region, off, nbytes)) that no static
        bounds keep off the known captures of its region (a ring-buffer index LLVM
        carries strength-reduced through a loop): a KIR assume (change 16; per executing
        thread) that its bytes miss each run of them, evaluated on every input. A write
        over a capture is no certain violation (it may land after the workers read it),
        so where the assumption does not hold the role stops there: undecided. Returns
        the (shared symbol, byte) of the captures it assumes the write misses."""
        _dyn, region, off, nbytes = fp
        mine = [b for b, v in (self.k.captures or {}).items()
                if b is not None and v is not None and self._region(b[0]) == region]  # fmt: skip
        known = sorted(b[1] for b in mine)
        runs: list = []
        for b in known:
            if runs and runs[-1][1] == b:
                runs[-1][1] = b + 1
            else:
                runs.append([b, b + 1])
        o = E.ext(off, 64, True)
        for lo, hi in runs:
            below = E.cmp("sle", E.bin("add", o, E.const(nbytes, 64)), E.const(lo, 64))
            self.assume(E.bin("or", below, E.cmp("sge", o, E.const(hi, 64))),
                        f"a shared write misses the warp-specialize captures [{lo}, {hi})")  # fmt: skip
        return frozenset(mine)

    def capture_landing(self, i, a, nbytes: int | None, remote: bool = False) -> None:
        """An asynchronous write of nbytes per issuing thread into shared memory at a (a
        TMA load's landing, tma.py), for the captures; remote: it also lands in other
        CTAs (multicast), as one into a mapa address does."""
        from . import cluster  # (it imports this module)

        remote = remote or isinstance(a, cluster.Remote)
        if self.xs is not None:
            from . import xchg

            xchg.clobber(self, i, a, nbytes, asynchronous=True, remote=remote)
        if self._tracked():
            self._capture_clobber(i, a, nbytes, True, remote)

    def _capture_write(self, i, mn: str, checked: bool = False) -> None:
        """The shared bytes a write of shared memory (shared_write) but st.shared
        (_capture_store) may touch (_write_site), for the captures and the handoff
        channels (_capture_clobber; `checked`: the caller checked the channels,
        _handoff_store). TMA tensor loads report theirs (tma.py); mbarrier objects are
        checked by their arrays after every role (check_capture_barriers)."""
        # (an st.async's channels: cluster.async_store, async_handoff)
        checked = checked or shared_write(mn) == "st.async"
        tracked = self.k.captures is not None or (self.k.handoffs and not checked)
        tracked = tracked or bool(self.k.counters)
        if not tracked:
            return None
        site = self._write_site(i, mn)
        if site is None:
            return None
        a, nbytes, asynchronous, remote = site
        return self._capture_clobber(i, a, nbytes, asynchronous=asynchronous,
                                     remote=remote, checked=checked)  # fmt: skip

    def _write_site(self, i, mn: str):
        """(address, bytes per executing thread, asynchronous, remote) of a write of
        shared memory (shared_write) but st.shared, TMA tensor loads and mbarrier objects,
        at its address operand: a generic st/atom/red at a shared address; atom/red.shared;
        stmatrix (each address-giving lane: a 16-byte row); cp.async and bulk copies and
        reduces into shared memory (asynchronous; multicast, or into another CTA: remote);
        st.async/red.async (remote); a CLC response (asynchronous; multicast: remote);
        tcgen05.alloc's address slot; tensormap.replace of a staging buffer;
        mbarrier.inval. None for the others and for a generic write of global memory."""
        from . import cluster  # (it imports this module)

        kind, ops_, mem = shared_write(mn), i.operands, self.k.mem
        if kind in ("st.async", "red.cluster", "cp.async", "bulk.load", "bulk.cluster"):
            a = cluster._address(self, ops_[0])
            if kind in ("st.async", "red.cluster"):
                return a, access_bytes(i.opcode), True, True
            remote = "multicast" in mn or isinstance(a, cluster.Remote)
            return a, self.copy_size(i), True, remote
        if kind in ("generic", "atom.shared"):
            a = mem.address(self, ops_[1 if mn.startswith("atom") else 0])
            # generic: a shared address only (a global one writes no shared memory); at
            # a data address any byte (mem.py refuses the access itself too)
            if (kind == "generic" and not isinstance(a, Data)
                    and not any(v[:3] in ("%s:", "%S:") for v in E.free_vars(a))):  # fmt: skip
                return None
            return a, access_bytes(i.opcode), False, False
        sizes = {"stmatrix": 16, "clc": 16, "tcgen05.alloc": 4,
                 "tensormap.replace": 128, "mbarrier.inval": 8}  # fmt: skip
        if kind in sizes:
            clc = kind == "clc"
            return (
                mem.address(self, ops_[0]),
                sizes[kind],
                clc,
                clc and "multicast" in mn,
            )
        return None

    # ------------------------------------------- handoffs through shared memory
    def _tracked(self) -> bool:
        """Every shared write is followed: for the captures, the handoff channels or the
        counter words."""
        return (
            self.k.captures is not None
            or bool(self.k.handoffs)
            or bool(self.k.counters)
        )

    def _handoff_rows(self, i):
        """The bytes (region, lo, hi) a 32-bit handoff access writes or reads in each warp
        of the role, the same in every warp (frontend_ptx.md, "Handoffs"): an
        st/ld.shared.{b,u,s}32 at an address the same in every thread; a stmatrix or
        ldmatrix .m8n8.x{1,2,4}.shared.b16 (not .trans) whose lanes 0 .. 8x-1 of each
        warp address 16-byte rows that together are one run of bytes. Else None."""
        from .mem import peel

        mat = re.fullmatch(r"(ld|st)matrix\.sync\.aligned\.m8n8\.x([124])\.shared\.b16",
                           i.opcode)  # fmt: skip
        if mat is None and not re.fullmatch(r"(ld|st)\.shared\.[bsu]32", i.opcode):
            return None
        mem = next((x for x in i.operands if x[0] == "mem"), None)
        a = self.k.mem.address(self, mem) if mem is not None else None
        p = peel(a) if a is not None and not isinstance(a, Data) else None
        if p is None or p[0][2][:3] not in ("%s:", "%S:"):
            return None
        region, off = self._region(p[0][2][3:]), E.resize(p[1], 32, False)
        if _has_elect(off):
            return None
        if mat is None:
            u = self.uniform(off)
            return (region, u[2], u[2] + 4) if u is not None and E.is_const(u) else None
        lanes, runs = tuple(range(8 * int(mat[2]))), set()
        for w in range(self.w0, self.w0 + self.nw):
            rows = self._warp_instances(off, w, lanes)
            if not all(E.is_const(r) for r in rows):
                return None
            lo = min(r[2] for r in rows)
            if sorted(r[2] for r in rows) != [lo + 16 * k for k in range(len(rows))]:
                return None
            runs.add((region, lo, lo + 16 * len(rows)))
        return runs.pop() if len(runs) == 1 else None

    def _put_mask(self, uniform: bool = False, elect: bool = False) -> bool:
        """The mask of a handoff put allows it: none, or a condition on the thread index
        alone (no elect symbol, no data or parameter) that holds for some thread of the role
        (a one-lane store, CuTe's `if lane == 0`): some thread stores the value, which
        _handoff_value / _word_values require to be one for every thread of the role. An
        asynchronous put (async_handoff) carries each issuing thread's own values into its
        own destination CTA instead, which no other issuing thread names (_distinct_ctas);
        `uniform`: its mask may also have a thread-uniform part without an elect symbol (the
        put of the CTAs where it holds, a CuTe scheduler's `if cta_rank == 0`: its events
        are emitted under that part, Translator.barrier_event); `elect`: its thread-varying
        part may also hold one bare elect.sync conjunct (one lane of the warp, instantiated
        as lane 0 as everywhere, _check_elected; async_handoff allows it in a role of one
        warp, with operands the same in every lane), its other conjuncts then the same in
        every lane of a warp, as _check_elected requires of an event's."""
        mask = self.mask
        if uniform:
            uni, mask = self.split_mask()
            if _has_elect(uni) or E.thread_varying(uni):
                return False
        if E.is_const(mask, 1):
            return True
        if _has_elect(mask):
            el = [c for c in _conjuncts(mask) if _has_elect(c)]
            if not elect or len(el) != 1 or not _bare_elect(el[0]):
                return False
            if any(
                c is not el[0] and self.per_warp(c) is None for c in _conjuncts(mask)
            ):
                return False  # (the elected lane unspecified: lane 0's guard may not be its)
        ok = (
            E.is_thread_var(v) or (elect and v.startswith("%elect"))
            for v in E.free_vars(mask)
        )
        if not all(ok):
            return False
        some = False
        for w in range(self.w0, self.w0 + self.nw):
            for m in self._warp_instances(mask, w):
                if not E.is_const(m):
                    return False
                some = some or E.is_const(m, 1)
        return some

    def _handoff_value(self, i):
        """The value a 32-bit handoff store writes into every 4-byte word of its bytes:
        its source register(s) (a stmatrix: a braced list of one per matrix), one value
        the same in every thread of the role; else None."""
        if len(i.operands) != 2:
            return None
        src = i.operands[1]
        mat = (
            re.search(r"\.x([124])\.", i.opcode)
            if i.opcode.startswith("stmatrix")
            else None
        )
        if (src[0] == "vec") != (mat is not None) or (
            mat is not None and len(src[1]) != int(mat[1])
        ):
            return None
        out = None
        for op in src[1] if src[0] == "vec" else (src,):
            v = self.operand_value(op, 32)
            if isinstance(v, Data) or v is None:
                return None
            v = self.uniform(E.resize(v, 32, False) if E.width(v) != 32 else v)
            if v is None or _has_elect(v) or (out is not None and v != out):
                return None
            out = v
        return out

    def async_handoff(self, i, a, cta) -> list:
        """An st.async (cluster.async_store) of a 32-bit word or a vector of them at shared
        address `a` of the CTA of rank `cta` (frontend_ptx.md, "Handoffs", KIR change
        36). Every translation records its bytes as a channel
        candidate of this role (Kernel.handoff_cands; a vector's as a ring of its words, a
        word's at a dynamic offset with bounds as the ring they bound (_ring_bounds; its
        element (offset - lo) / 4, under a KIR assume where the bounds rest on a signed
        remainder's dividend being >= 0), Kernel.handoff_rings) if each issuing thread
        puts one value of the model per word,
        at an offset the same in every thread, under a mask on the thread index alone
        (_put_mask; in a role of one warp, also its elected lane, with values and
        destination the same in every lane: FlashAttention's ClusterSeqScheduler relays each
        claimed item under `elect_one`, once per destination CTA): each thread puts its words
        into its own destination CTA, a constant no other issuing thread names
        (_distinct_ctas). In the
        translation with channels, such a store of exactly a channel's bytes by its putter
        gives the events [(operands, build)] the store's landing (barrier_event `extra`)
        adds to its thread loop: one asynchronous `handoff_put` per word, with the thread's
        `cta` and values (a ring's word w as element w), whose `bar` and `idx` are its
        landing's (translate.py, from Translator.async_puts); any other st.async that may
        touch a channel is a shared write of the role (_handoff_clobber: refused where it
        may). Returns [] when it puts no channel."""
        from .mem import peel

        t = i.opcode.rsplit(".", 1)[-1]
        src = i.operands[1] if len(i.operands) == 3 else None
        elems = (src[1] if src[0] == "vec" else [src]) if src is not None else []
        p = None if isinstance(a, Data) else peel(a)
        rows = None  # (a red.async reduces: no put)
        ring = None  # (offset, exact) of a word put at a dynamic offset with bounds
        if p is not None and p[0][2][:3] in ("%s:", "%S:"):
            u = self.uniform(E.resize(p[1], 32, False))
            if i.opcode.startswith("st.") and re.fullmatch(r"[bsu]32", t) and elems \
                    and u is not None and E.is_const(u):  # fmt: skip
                rows = (self._region(p[0][2][3:]), u[2], u[2] + 4 * len(elems))
            elif i.opcode.startswith("st.") and re.fullmatch(r"[bsu]32", t) \
                    and len(elems) == 1 and u is not None and not _has_elect(u):  # fmt: skip
                b = self._ring_bounds(u, 4)  # a ring's word (_ring_rows)
                if b is not None:
                    rows, ring = (self._region(p[0][2][3:]), b[0], b[1]), (u, b[2])
        vals = None
        elected = _has_elect(
            self.mask
        )  # one elected lane of a one-warp role (_put_mask)
        if (
            rows is not None
            and self._put_mask(uniform=True, elect=self.nw == 1)
            and self._distinct_ctas(cta)
        ):
            vals = [self.operand_value(op, 32) for op in elems]
            if elected:  # the elected lane's values: its elect conjunct holds there (a
                # masked load's index `select(elect, i, 0)` reads i)
                (el,) = [c for c in _conjuncts(self.mask) if _has_elect(c)]
                vals = [v if v is None or isinstance(v, Data)
                        else E.subst_node(v, el, E.const(1, 1)) for v in vals]  # fmt: skip
            if any(v is None or isinstance(v, Data) or _has_elect(v)
                   or (elected and self.per_warp(v) is None) for v in vals):  # fmt: skip
                vals = None
        if vals is not None:
            self.k.handoff_cands.setdefault(rows, set()).add(self.hname)
            if len(vals) > 1 or ring is not None:
                self.k.handoff_rings.add(rows)
        if not self.k.handoffs:
            return []
        for name, (region, lo, hi, putter, n) in self.k.handoffs.items():
            if vals is not None and rows == (region, lo, hi) and putter == self.hname \
                    and bool(n) == (len(vals) > 1 or ring is not None):  # fmt: skip
                if ring is not None:  # its element: (offset - lo) / 4
                    q = E.div_exact(
                        E.bin("sub", ring[0], E.const(lo, 32)), 4, self.slot_facts
                    )
                    if q is None:
                        self.fail(i, f"a put of the handoff ring {name} at an offset that "
                                     "is no element of it")  # fmt: skip
                    if not ring[1]:
                        self._ring_assume(ring[0], lo, hi, 4,
                                          f"a put of the handoff ring {name} is one of its {n} elements")  # fmt: skip
                    self._stride_assume(name, ring[0], lo, "a put")
                    return [
                        self._async_put_item(
                            name, E.resize(q, 32), cta, vals[0], self.loc()
                        )
                    ]
                if getattr(self.k.handoffs, "steps", {}).get(name):
                    self.fail(i, f"a put of several words into the strided handoff ring "
                                 f"{name} (its elements are no adjacent words)")  # fmt: skip
                return [self._async_put_item(name, w if n else None, cta, v, self.loc())
                        for w, v in enumerate(vals)]  # fmt: skip
        self._handoff_clobber(i, self._handoff_footprint(a, write_bytes(i.opcode)))
        return []

    def _distinct_ctas(self, cta) -> bool:
        """The threads that issue the current instruction (under the mask, known from the
        thread index) each name another destination CTA, a constant: no two threads' puts
        land in one CTA's channel at once (async_handoff). Under elect.sync only in a role of
        one warp (one issuing lane), and with a destination the same in every lane."""
        if _has_elect(cta):
            return False
        if _has_elect(self.mask) and (self.nw != 1 or self.per_warp(cta) is None):
            return False
        act = self.active(self.split_mask()[1])
        if not act:
            return False
        seen = set()
        for t in act:
            (x,) = self._warp_instances(cta, self.w0 + t // 32, (t % 32,))
            if not E.is_const(x) or x[2] in seen:
                return False
            seen.add(x[2])
        return True

    def _async_put_item(self, name: str, index, cta, value, loc: str) -> tuple:
        """(operands, build) of one asynchronous handoff_put (async_handoff), the statement
        recorded in Translator.async_puts once its landing's BarrierUse exists."""

        def build(vals, j):
            stmt = {"op": "event", "ev": "handoff_put", "chan": name, "value": j(vals[1]),
                    "cta": j(vals[0]), "bar": None, "idx": None}  # fmt: skip
            if isinstance(index, int):
                stmt["index"] = _c32(index)
            elif index is not None:  # (a ring's element at a dynamic offset)
                stmt["index"] = j(vals[2])
            stmt["loc"] = loc
            self.async_puts.append((None, stmt))
            return stmt

        v = E.resize(value, 32, False) if E.width(value) != 32 else value
        ops_ = [E.resize(cta, 32, False) if E.width(cta) != 32 else cta, v]
        return (
            ops_ + [index] if index is not None and not isinstance(index, int) else ops_
        ), build

    def _handoff_store(self, i, maybe: bool) -> None:
        """A st.shared or stmatrix (frontend_ptx.md, "Handoffs"). Every translation records
        the bytes of a store that may put a channel (Kernel.handoff_cands): a 32-bit store
        of one value the same in every thread of the role, under no mask (`maybe`: under a
        data predicate), each warp writing the same bytes; at a dynamic offset (the same in
        every thread) with static bounds, the bytes of a ring (_ring_rows,
        Kernel.handoff_rings). In the translation with channels, such a store of exactly a
        channel's bytes by its putter is a `handoff_put` (KIR change 17), into a ring with
        the element's `index` (change 22); any other store that may touch a channel is
        refused (_handoff_clobber)."""
        rows = self._handoff_rows(i)
        ring = self._ring_rows(i) if rows is None else None
        rows = rows or ring
        ok = rows is not None and not maybe and self._put_mask()
        val = self._handoff_value(i) if ok else None
        if val is not None:
            self.k.handoff_cands.setdefault(rows, set()).add(self.hname)
            if ring is not None:
                self.k.handoff_rings.add(ring)
                got = self._ring_offset(i, r"st\.shared\.[bsu]32")
                step = _ring_step(got[1]) if got is not None else None
                if got is not None and step is not None:
                    rest = _terms_mod(got[1], step)
                    if not E.is_const(rest) or (rest[2] - ring[1]) % step:
                        step = None  # (its words not lo + k S by its form)
                old_step = self.k.handoff_ring_steps.get(ring, step)
                self.k.handoff_ring_steps[ring] = step if old_step == step else None
        rec = self._record_put(i, maybe) if val is None else None
        if rec is not None:
            self.k.handoff_cands.setdefault(rec[0], set()).add(self.hname)
            self.k.handoff_rings.add(rec[0])
        handoffs = self.k.handoffs
        if not handoffs:
            return
        if rec is not None and self._record_put_event(rec):
            return
        if rows is None and rec is None and not maybe and self._unbounded_put(i):
            return
        for name, (region, lo, hi, putter, n) in handoffs.items():
            if val is not None and rows == (region, lo, hi) and self.hname == putter \
                    and bool(n) == (ring is not None):  # fmt: skip
                stmt = {"op": "event", "ev": "handoff_put", "chan": name,
                        "value": self.json(val)}  # fmt: skip
                if n:
                    ro = self._ring_offset(i, r"st\.shared\.[bsu]32")
                    rb = None if ro is None else self._ring_bounds(ro[1], 4)
                    if ro is None or rb is None:  # (_ring_rows found both)
                        self.fail(
                            i, f"a put of the handoff ring {name} without its bounds"
                        )
                    if not rb[2]:
                        self._ring_assume(ro[1], lo, hi, 4,
                                          f"a put of the handoff ring {name} is one of its {n} elements")  # fmt: skip
                    self._stride_assume(name, ro[1], lo, "a put")
                    stmt["index"] = self.json(self._ring_index(i, lo))
                self.emit(stmt)
                return
        mem = next((x for x in i.operands if x[0] == "mem"), None)
        a = self.k.mem.address(self, mem) if mem is not None else None
        nb = 16 if i.opcode.startswith("stmatrix") else access_bytes(i.opcode)
        self._handoff_clobber(i, self._handoff_footprint(a, nb), a, nb)

    def _unbounded_put(self, i) -> bool:
        """In the translation with channels: a 32-bit store of one value the same in every
        thread of the role (_handoff_value), under no mask but the put's (_put_mask), at a
        dynamic offset without bounds (a ring slot of a counter after the loop that stepped
        it), by the putter of exactly one ring channel of its region, is a `handoff_put`
        into that ring at element (offset - start) / 4 (exact) under a KIR assume that the
        store writes one of its elements (it puts the channel only then; an input where it
        does not stops there, undecided). True if emitted."""
        got = self._ring_offset(i, r"st\.shared\.[bsu]32")
        if got is None or not self._put_mask():
            return False
        chans = self.k.handoffs or {}
        mine = [(name, lo, hi, n) for name, (r, lo, hi, putter, n) in chans.items()
                if n and putter == self.hname and r == got[0]]  # fmt: skip
        val = self._handoff_value(i) if len(mine) == 1 else None
        if val is None:
            return False
        name, lo, hi, n = mine[0]
        idx = self._ring_index(i, lo)
        if idx is None:
            return False
        self._ring_assume(got[1], lo, hi, 4, f"a put of the handoff ring {name} is one of its {n} elements")  # fmt: skip
        self._stride_assume(name, got[1], lo, "a put")
        self.emit({"op": "event", "ev": "handoff_put", "chan": name, "value": self.json(val),
                   "index": self.json(idx)})  # fmt: skip
        return True

    def _handoff_footprint(self, a, nbytes: int | None):
        """_footprint of a shared write in the translation with channels; where that may
        touch a channel or has no static bounds, with the induction variables' bounds too
        (iv_bounds: a loop counter i >= 0 makes LLVM's i srem n lie in [0, n))."""
        fp = self._footprint(a, nbytes)
        if fp is None or fp == ():
            return fp
        if fp[0] != "dyn" and not any(
            fp[0] == region and fp[1] < hi and lo < fp[2]
            for region, lo, hi, _putter, _n in (self.k.handoffs or {}).values()
        ):
            return fp
        return self._footprint(a, nbytes, self.iv_bounds)

    def _sized_footprint(self, i, a):
        """("dyn", region, offset, size) of a bulk copy into shared memory whose size is a
        value of the model (a register: tma._chunks, the rows a tile holds times its row
        bytes) at an offset the same in every thread, for _handoff_clobber's KIR assume
        that its bytes miss a channel; None otherwise (any byte)."""
        from .mem import peel

        if shared_write(i.opcode) not in ("bulk.load", "bulk.cluster") \
                or len(i.operands) < 3 or i.operands[2][0] != "reg":  # fmt: skip
            return None
        size = self.operand_value(i.operands[2], 32)
        if size is None or isinstance(size, Data) or _has_elect(size) \
                or E.thread_varying(size):  # fmt: skip
            return None
        p = None if a is None or isinstance(a, Data) else peel(a)
        if p is None or p[0][2][:3] not in ("%s:", "%S:"):
            return None
        off = E.resize(p[1], 32, False)
        if _has_elect(off) or E.thread_varying(off):
            return None
        return ("dyn", self._region(p[0][2][3:]), off, size)

    def _handoff_clobber(self, i, fp, a=None, nb: int | None = None) -> None:
        """A shared write other than a handoff put, with footprint fp (_footprint), in the
        translation with channels: refused if it may touch a channel (fp None: any
        byte); one whose offsets have no static bounds (fp "dyn") gets a KIR assume per
        channel of its region that its bytes miss it (change 16). A ring channel with a
        stage stride S (its elements the words lo + k S) is touched only where the write's
        bytes at address `a` (nb per thread) may meet those words modulo S
        (_misses_ring_words)."""
        if fp == ():
            return
        steps = getattr(self.k.handoffs, "steps", {})
        for name, (region, lo, hi, _putter, _n) in (self.k.handoffs or {}).items():
            if fp is not None and fp[0] == region and steps.get(name) \
                    and self._misses_ring_words(a, nb, lo, steps[name]):  # fmt: skip
                continue
            if fp is not None and fp[0] == "dyn":
                if fp[1] == region:
                    o, n = E.ext(fp[2], 64, True), fp[3]
                    # (a copy's size of the model: _sized_footprint)
                    n = E.const(n, 64) if isinstance(n, int) else E.ext(n, 64, False)
                    below = E.cmp("sle", E.bin("add", o, n), E.const(lo, 64))
                    self.assume(E.bin("or", below, E.cmp("sge", o, E.const(hi, 64))),
                                f"a shared write misses the handoff channel {name}")  # fmt: skip
            elif fp is None or (fp[0] == region and fp[1] < hi and lo < fp[2]):
                self.fail(
                    i, f"a shared write that may overwrite the handoff channel {name}"
                )

    def _misses_ring_words(self, a, nb: int | None, lo: int, step: int) -> bool:
        """The write of nb bytes per thread at shared address `a` misses every word lo + k
        step (a strided ring's elements) in every thread that may execute it: each thread's
        offset, without its terms that are multiples of step (_terms_mod), has bounds no
        more than step - nb wide, and its bytes modulo step miss [lo mod step, + 4).
        False where that is not shown."""
        from .mem import peel

        if a is None or isinstance(a, Data) or nb is None or step % 4 or step <= 4:
            return False
        p = peel(a)
        if p is None or p[0][2][:3] not in ("%s:", "%S:"):
            return False
        off = E.resize(p[1], 32, False)
        if _has_elect(off):
            return False
        act = self.active(_any_elected(self.split_mask()[1]))
        vals = [off]
        if E.thread_varying(off):
            if act is None:
                act = list(range(32 * self.nw))
            inst = self.instances(off)
            vals = list({id(inst[t]): inst[t] for t in act}.values())
        word = lo % step
        for v in vals:
            rest = _terms_mod(v, step)
            b = None if rest is None else self.iv_bounds(rest) or bounds(rest)
            if b is None or b[1] - b[0] + nb > step:
                return False
            r0 = b[0] % step
            # the bytes [r0, r0 + width) modulo step, against the word [word, word + 4)
            width = b[1] - b[0] + nb
            for shift in (0, step):
                if r0 < word + 4 + shift and word + shift < r0 + width:
                    return False
        return True

    def _handoff_load(self, i, mn: str) -> bool:
        """In the translation with channels: a 32-bit handoff load (_handoff_rows) under no
        mask of words of a channel, after an mbarrier wait of its own, is a `handoff_get`
        (also by a role that puts that channel or another: KIR change 28): every
        destination register holds the value it binds (an ld.shared.s32 sign-extends it
        into a wider register). False otherwise (the destinations stay Data). Every
        translation records such loads (Kernel.handoff_loads), so that one with channels
        finds the channels of the roles they let put (translate._channels)."""
        if mn != "ld.shared" and not mn.startswith("ldmatrix"):
            return False
        handoffs = self.k.handoffs
        ok = E.is_const(self.mask, 1) and self.waited
        rec = self._record_access(i, False) if ok else None
        if rec is not None:
            return self._record_get(i, rec)
        rows = self._handoff_rows(i) if ok else None
        ring = self._ring_load_rows(i) if ok and rows is None else None
        if rows is None and ring is None:
            return False
        loads = self.k.handoff_loads if ring is None else self.k.handoff_ring_loads
        loads.setdefault(rows or ring, set()).add(self.hname)
        span = self._ring_span(i) if ring is not None else None
        if span is not None:
            self.k.handoff_ring_spans.setdefault(span, set()).add(self.hname)
        elif ring is not None:
            self.k.handoff_ring_open.setdefault(ring[:2], set()).add(self.hname)
        if handoffs is None:
            return False
        get = self._handoff_get_event(i, handoffs, rows, ring)
        if get is None:
            return False
        chain = get.pop("chain", None)
        if chain is None:
            self.emit(get)
        else:  # the value, bound before the gets (a KIR variable an `if` binds stays inside it)
            self.emit(
                {"op": "let", "var": get["var"], "expr": self.json(E.const(0, 32))}
            )
        for cond, g in chain or ():
            tmp, g["var"] = g["var"], self.fresh("handoff")
            self.emit({"op": "if", "cond": self.json(cond), "else": [], "then": [
                g, {"op": "let", "var": tmp, "expr": self.json(E.var(g["var"], 32)),
                    "loc": g["loc"]}]})  # fmt: skip
        signed = i.opcode.endswith(".s32")
        dst = i.operands[0]
        for op in dst[1] if dst[0] == "vec" else (dst,):
            rw = _reg_width(self.k.fn.regs.get(op[1], "b32"))
            v = E.var(get["var"], 32)
            self.write(op[1], E.ext(v, rw, signed) if rw > 32 else v)
        return True

    def _record_access(self, i, put: bool):
        """(region, offset, words, form) of a record access (frontend_ptx.md, "Handoffs"):
        several 32-bit words of shared memory written (`put`) or read together at an
        offset the same in every thread of the role, not depending on the elected lane:
        `st.shared.v{2,4}` / `ld.shared.v{2,4}.{b,u,s}32` (form "vec", words: the vector
        length), or a `stmatrix` / `ldmatrix .m8n8.x1.shared.b16` (not `.trans`) whose
        lanes all address the same 16-byte row (form "mat", 4 words). Else None."""
        from .mem import peel

        op = "st" if put else "ld"
        vec = re.fullmatch(rf"{op}\.shared\.v([24])\.[bsu]32", i.opcode)
        mat = i.opcode == f"{op}matrix.sync.aligned.m8n8.x1.shared.b16"
        if vec is None and not mat:
            return None
        mem = next((x for x in i.operands if x[0] == "mem"), None)
        a = self.k.mem.address(self, mem) if mem is not None else None
        p = peel(a) if a is not None and not isinstance(a, Data) else None
        if p is None or p[0][2][:3] not in ("%s:", "%S:"):
            return None
        off = E.resize(p[1], 32, False)
        u = None if _has_elect(off) else self.uniform(off)
        if u is None:
            return None
        return (
            self._region(p[0][2][3:]),
            u,
            (4 if vec is None else int(vec[1])),
            ("mat" if mat else "vec"),
        )

    def _record_rows(self, region: str, off, nbytes: int):
        """((region, lo, hi), exact): the bytes of the records an access of nbytes at
        offset `off` may touch: [off, off + nbytes) for a constant offset; for one with
        bounds [lo, hi - nbytes] (_ring_bounds), each offset lo + nbytes x k (exact), a
        ring of records [lo, hi), not `exact` where those bounds hold only for a
        non-negative dividend. Else None."""
        if E.is_const(off):
            return (region, off[2], off[2] + nbytes), True
        b = self._ring_bounds(off, nbytes)
        return None if b is None else ((region, b[0], b[1]), b[2])

    def _word_values(self, i, form: str, words: int):
        """The value of each 32-bit word a record put writes (_record_access), one value
        for every thread of the role that executes it: "vec", its source registers, each
        one value over the role; "mat" (stmatrix .x1, lane t's register is word t % 4 of
        row t / 4, and every row goes to the one 16-byte row its lanes address), word w is
        the register of lanes 4 k + w (k = 0 .. 7), one value over those lanes of every
        warp. A value with an elect symbol or Data is none. Else None."""
        src = i.operands[1] if len(i.operands) == 2 else None
        if (
            src is None
            or src[0] != "vec"
            or len(src[1]) != (1 if form == "mat" else words)
        ):
            return None
        vals = [self.operand_value(op, 32) for op in src[1]]
        if any(v is None or isinstance(v, Data) for v in vals):
            return None
        vals = [E.resize(v, 32, False) if E.width(v) != 32 else v for v in vals]
        if any(_has_elect(v) for v in vals):
            return None
        if form == "vec":
            out = [self.uniform(v) for v in vals]
            return None if any(v is None for v in out) else out
        out = []
        for w in range(words):
            got = set()
            for warp in range(self.w0, self.w0 + self.nw):
                got.update(
                    self._warp_instances(
                        vals[0], warp, tuple(4 * k + w for k in range(8))
                    )
                )
            if len(got) != 1 or E.thread_varying(next(iter(got))):
                return None
            out.append(next(iter(got)))
        return out

    def _record_put(self, i, maybe: bool):
        """A record put (frontend_ptx.md, "Handoffs"): a record access (_record_access) of
        every thread of the role, under no mask (`maybe`: under a data predicate), whose
        words each hold one value (_word_values), at a constant offset or one with bounds
        (_record_rows): ((region, lo, hi), offset, [value per word], exact). Every
        translation records its bytes as a ring candidate (Kernel.handoff_rings): a ring of
        (hi - lo) / 4 elements, word w of the record at offset o being element
        (o - lo) / 4 + w. Else None."""
        if maybe or not self._put_mask():
            return None
        got = self._record_access(i, True)
        if got is None:
            return None
        region, off, words, form = got
        vals = self._word_values(i, form, words)
        rows = self._record_rows(region, off, 4 * words) if vals is not None else None
        return None if rows is None else (rows[0], off, vals, rows[1])

    def _record_put_event(self, rec) -> bool:
        """In the translation with channels: a record put of exactly a ring channel's bytes
        by its putter is one `handoff_put` per word, word w with `index` (offset - lo) / 4
        + w (exact: _record_rows), after a KIR assume that it lies in the ring where its
        bounds hold only for a non-negative dividend (not `exact`); False for any other
        record put (a write that may touch a channel: the caller's _handoff_clobber)."""
        (region, lo, hi), off, vals, exact = rec
        steps = getattr(self.k.handoffs, "steps", {})
        for name, (cregion, clo, chi, putter, n) in (self.k.handoffs or {}).items():
            if (cregion, clo, chi) != (region, lo, hi) or putter != self.hname or not n:
                continue
            if steps.get(
                name
            ):  # a record's words are adjacent, a strided ring's are not
                return False
            base = E.div_exact(E.bin("sub", off, E.const(lo, 32)), 4, self.slot_facts)
            if base is None:
                return False
            base = E.resize(base, 32)
            if not exact:
                self._ring_assume(off, lo, hi, 4 * len(vals),
                                  f"a put of the handoff ring {name} is {len(vals)} of its {n} elements")  # fmt: skip
            for w, v in enumerate(vals):
                idx = E.bin("add", base, E.const(w, 32)) if w else base
                self.emit({"op": "event", "ev": "handoff_put", "chan": name,
                           "value": self.json(v), "index": self.json(idx)})  # fmt: skip
            return True
        return False

    def _record_get(self, i, rec) -> bool:
        """A record read (_record_access) under no mask after an mbarrier wait of the
        role (the caller's checks): the first translation records the bytes it reads, by
        its offset's bounds (_record_rows) and by the constant c of its offset's top-level
        sum, [c, c + 4 words) (as _ring_load_rows: the offset itself if constant, else the
        element a strength-reduced pointer starts at), among the ring loads; in the
        translation with channels, a read of a ring channel holding those bytes is one
        `handoff_get` per word, word w of element (offset - lo) / 4 + w (exact, else no
        get), after a KIR assume that the words lie in the ring unless the offset's exact
        bounds show it: "vec" destination w holds word w, the "mat" destination of lane t
        holds word t % 4 (ldmatrix .x1 of one row). False otherwise (the destinations stay
        Data)."""
        from .sync import top_const

        region, off, words, form = rec
        nbytes = 4 * words
        c = top_const(off)
        got = self._record_rows(region, off, nbytes)
        handoffs = self.k.handoffs
        for rows in {(region, c, c + nbytes), *([got[0]] if got else [])}:
            self.k.handoff_ring_loads.setdefault(rows, set()).add(self.hname)
        if handoffs is None:
            return False
        b = got[0] if got is not None and got[1] else None
        cands = [(region, c, c + nbytes), *([got[0]] if got else [])]
        dst = i.operands[0]
        regs = dst[1] if dst[0] == "vec" else [dst]
        if len(regs) != (1 if form == "mat" else words) or any(
            r[0] != "reg" for r in regs
        ):
            return False
        steps = getattr(handoffs, "steps", {})
        for name, (cregion, lo, hi, _putter, n) in handoffs.items():
            if (
                not n
                or cregion != region
                or not any(lo <= r[1] and r[2] <= hi for r in cands)
            ):
                continue
            if steps.get(name) and (words > 1 or (c - lo) % steps[name]):
                continue  # words of another strided ring between its elements
            base = E.div_exact(E.bin("sub", off, E.const(lo, 32)), 4, self.slot_facts)
            if base is None:
                return False
            base = E.resize(base, 32)
            if b is None or not (lo <= b[1] and b[2] <= hi):
                inside = E.bin("and", E.cmp("sge", base, E.const(0, 32)),
                               E.cmp("sle", base, E.const(n - words, 32)))  # fmt: skip
                self.assume(
                    inside,
                    f"a read of the handoff ring {name} is {words} of its {n} elements",
                )
            got = []
            for w in range(words):
                get = {"op": "event", "ev": "handoff_get", "chan": name, "var": self.fresh("handoff"),
                       "index": self.json(E.bin("add", base, E.const(w, 32)) if w else base)}  # fmt: skip
                self.emit(get)
                got.append(E.var(get["var"], 32))
            if form == "mat":  # lane t holds word t % 4
                q = E.bin("and", E.LANE, E.const(3, 32))
                v = got[3]
                for w in (2, 1, 0):
                    v = E.select(E.cmp("eq", q, E.const(w, 32)), got[w], v)
                got = [v]
            signed = i.opcode.endswith(".s32")
            for r, v in zip(regs, got):
                rw = _reg_width(self.k.fn.regs.get(r[1], "b32"))
                self.write(r[1], E.ext(v, rw, signed) if rw > 32 else v)
            return True
        return False

    def _handoff_get_event(self, i, handoffs: dict, rows, ring) -> dict | None:
        """The `handoff_get` of a handoff load (_handoff_load) in the translation with
        channels, or None (no channel holds its words): of a channel holding its constant
        words `rows` (every word holds the channel's value), of the ring whose bytes hold
        the one constant word `rows` (a word of a record), element (word - start) / 4, or
        of the ring whose bytes hold the constant `ring` of its dynamic offset, element
        `index` = (offset - start) / 4 (exact, else None), under a KIR assume that it is
        an element of the ring (the load reads the ring only then; KIR change 16), which
        leaves an input where it is not undecided."""
        word = rows is not None and rows[2] - rows[1] == 4
        steps = getattr(handoffs, "steps", {})
        for name, (region, lo, hi, _putter, n) in handoffs.items():
            got = ring if n and ring is not None else (rows if not n or word else None)
            if got is None or got[0] != region or not lo <= got[1] < hi:
                continue
            if (got[1] - lo) % 4 or got[2] > hi:
                continue
            if steps.get(name) and (got[1] - lo) % steps[name]:
                continue  # a word of another strided ring between its elements
            get = {"op": "event", "ev": "handoff_get", "chan": name}
            if n and ring is None:
                get["index"] = self.json(E.const((got[1] - lo) // 4, 32))
            elif n:
                chain = self._ring_chain(i, handoffs)
                if chain is not None:
                    return chain
                idx = self._ring_index(i, lo)
                if idx is None:
                    return None
                inside = E.bin("and", E.cmp("sge", idx, E.const(0, 32)),
                               E.cmp("slt", idx, E.const(n, 32)))  # fmt: skip
                self.assume(
                    inside,
                    f"a read of the handoff ring {name} is one of its {n} elements",
                )
                ro = self._ring_offset(i, r"ld\.shared\.[bsu]32")
                if ro is None:
                    return None
                self._stride_assume(name, ro[1], lo, "a read")
                get["index"] = self.json(idx)
            get["var"] = self.fresh("handoff")
            return get
        return None

    def _ring_span(self, i):
        """(region, lo, hi): the bytes a 32-bit ring load at a dynamic offset may read, by
        its offset's bounds (_ring_bounds); else None."""
        got = self._ring_offset(i, r"ld\.shared\.[bsu]32")
        b = None if got is None else self._ring_bounds(got[1], 4)
        return None if b is None else (got[0], b[0], b[1])

    def _ring_chain(self, i, handoffs: dict) -> dict | None:
        """The `handoff_get` of a ring load that may read several ring channels, each of
        its own putter (the staging rings of consumer groups that a store role reads as
        one array): the channels that follow one another from the one holding the start
        of its bounds (_ring_span) inside them, or without bounds from the one holding the
        constant of its offset (_ring_load_rows). {"var", "chain": [(cond, get)]}: the get
        of the channel holding element (offset - lo) / 4 of their bytes under the
        condition that it does, under a KIR assume that the element is one of theirs (the
        load reads them only then); None if there are not two such channels, or the
        element is not exact."""
        span = self._ring_span(i)
        load = self._ring_load_rows(i)
        if span is None and load is None:
            return None
        region, start = (span or load)[:2]
        end = span[2] if span is not None else None
        steps = getattr(handoffs, "steps", {})
        # (a strided ring's elements are no run of its bytes: never part of a chain)
        rings = sorted((lo, hi, name) for name, (r, lo, hi, _p, n) in handoffs.items()
                       if n and r == region and not steps.get(name))  # fmt: skip
        run = [x for x in rings if x[0] <= start < x[1]]
        while run and (nxt := next((x for x in rings if x[0] == run[-1][1]), None)):
            if end is not None and nxt[1] > end:
                break
            run.append(nxt)
        if len(run) < 2:
            return None
        rings, a, b = run, run[0][0], run[-1][1]
        idx = self._ring_index(i, a)
        if idx is None:
            return None
        total = (b - a) // 4
        self.assume(E.bin("and", E.cmp("sge", idx, E.const(0, 32)),
                          E.cmp("slt", idx, E.const(total, 32))),
                    f"a read of the handoff rings {', '.join(r[2] for r in rings)} is one of "
                    f"their {total} elements")  # fmt: skip
        var, chain = self.fresh("handoff"), []
        for lo, hi, name in rings:
            k0, k1 = (lo - a) // 4, (hi - a) // 4
            cond = E.bin("and", E.cmp("sge", idx, E.const(k0, 32)),
                         E.cmp("slt", idx, E.const(k1, 32)))  # fmt: skip
            chain.append((cond, {"op": "event", "ev": "handoff_get", "chan": name, "var": var,
                                 "index": self.json(E.bin("sub", idx, E.const(k0, 32))),
                                 "loc": self.loc()}))  # fmt: skip
        return {"var": var, "chain": chain}

    def _ring_rows(self, i):
        """The bytes (region, lo, hi) of a handoff ring a 32-bit st.shared may write: its
        offset the same in every thread of the role but no constant, with bounds
        (_ring_bounds: iv_bounds, the induction variables' lower bounds, LLVM's x srem 2^j
        of an x >= 0; else affine_bounds, a put outside them stopping the role)
        [lo, hi - 4], each offset lo + 4 k (exact); else None. Its bytes are a ring's
        elements, one written at a time (Kernel.handoff_rings)."""
        got = self._ring_offset(i, r"st\.shared\.[bsu]32")
        if got is None:
            return None
        b = self._ring_bounds(got[1], 4)
        return None if b is None else (got[0], b[0], b[1])

    def _ring_load_rows(self, i):
        """(region, c, c + 4) of a 32-bit ld.shared whose offset is the same in every
        thread of the role but no constant, c the constant of its top-level sum (with a
        strength-reduced pointer's constant part, which a loop slot keeps outside: the
        element it starts at): the ring a load reads, if any ring's bytes hold c; whether it
        reads an element is checked per input (_handoff_get_event). Else None."""
        from .sync import top_const

        got = self._ring_offset(i, r"ld\.shared\.[bsu]32")
        if got is None:
            return None
        c = top_const(got[1])
        return got[0], c, c + 4

    def _ring_offset(self, i, opcode: str):
        """(region, offset) of a shared access matching `opcode` at an offset the same in
        every thread of the role, not a constant and not depending on the elected lane;
        else None."""
        from .mem import peel

        if not re.fullmatch(opcode, i.opcode):
            return None
        mem = next((x for x in i.operands if x[0] == "mem"), None)
        a = self.k.mem.address(self, mem) if mem is not None else None
        p = peel(a) if a is not None and not isinstance(a, Data) else None
        if p is None or p[0][2][:3] not in ("%s:", "%S:"):
            return None
        off = E.resize(p[1], 32, False)
        u = None if _has_elect(off) else self.uniform(off)
        if u is None or E.is_const(u):
            return None
        return self._region(p[0][2][3:]), u

    def _ring_index(self, i, lo: int):
        """The ring element a ring access at byte `lo` of its region reads or writes:
        (offset - lo) / 4, exact (known trailing zeros), else None."""
        got = self._ring_offset(i, r"(ld|st)\.shared\.[bsu]32")
        if got is None:
            return None
        q = E.div_exact(E.bin("sub", got[1], E.const(lo, 32)), 4, self.slot_facts)
        return None if q is None else E.resize(q, 32)

    def write(self, reg: str, v) -> None:
        """Assign a register at its declared width (a narrower or wider value is extended
        or truncated by the callers' types; here only zero-extended or truncated)."""
        if isinstance(v, AddrBits):
            if E.width(v.expr) != _reg_width(self.k.fn.regs.get(reg, "b32")):
                v = Data(v.origin)  # (AddrBits holds the register's value at its width)
        elif not isinstance(v, Data):
            w = _reg_width(self.k.fn.regs.get(reg, "b32"))
            if E.width(v) != w:
                v = E.resize(v, w, False)
        if not isinstance(v, Data) and E.reserved(v):
            from .mem import difference  # (it imports this module)

            v = difference(v) or v  # a pointer difference: an offset
        if not isinstance(v, Data) and E.reserved(v) and _transformed(v):
            # Bit operations on an address (a tcgen05 smem descriptor): the value depends
            # on where the buffer is, which the model does not know; but the peer-bit
            # mask of a CTA pair's barrier names the pair's even CTA (cluster.py), a mask
            # that keeps every bit the symbol's alignment does not fix only clears offset
            # bits (cluster.masked), in a P1-2 pass, a translation with handoff channels
            # (the footprints of the shared writes, _handoff_clobber) or one with counter
            # words (the footprints of the writes that may touch them) a swizzle below the
            # symbol's alignment keeps the address exact (bulk.unswizzle), and bits that
            # only move give the address back where they are all put back in place
            # (_addr_bits).
            from . import bulk  # (they import this module)
            from .cluster import masked, peer

            op = self.cur.opcode if self.cur else "?"
            origin = f"an address transformed by {op} at {self.loc()}"
            shared = any(n.startswith("%s:") for n in E.free_vars(v))
            exact = shared and (
                bulk.of(self) is not None
                or bool(self.k.handoffs)
                or bool(self.k.counters)
            )
            v = (
                peer(self, v)
                or masked(self, v)
                or (bulk.unswizzle(self, v) if exact else None)
                or self._addr_bits(v, origin)
            )
        if not isinstance(v, Data):
            v = self.scalarize(v)
            if v[0] not in ("const", "var", "pid", "nprog"):
                self.origins(v).setdefault(
                    v, (self.loc(), self.cur.line if self.cur else 0)
                )
        self.env[reg] = v

    def _addr_bits(self, v, origin: str):
        """v, an exact value an address's bits make (E.reserved, _transformed): the
        address itself if v puts all of its bits back in place (E.unsplit: an i64
        address stored as two i32 halves and put together again), else AddrBits, data
        that carries v (Translator._result)."""
        u = E.unsplit(v)
        if u is not None and not _transformed(u):
            return u
        return AddrBits(origin, v)

    def _from_bits(self, r, origin: str):
        """r, an instruction's result computed from an AddrBits operand of origin
        `origin`: in a P1-2 or P1-3 pass, a translation with handoff channels or one with
        counter words r itself (write() takes it as the result of exact operands:
        bulk.unswizzle); else the address r's bits make (_addr_bits), or AddrBits with that
        first transformation's origin, as Data keeps it."""
        from . import bulk  # (it imports this module)

        if (
            bulk.of(self) is not None
            or bool(self.k.handoffs)
            or bool(self.k.counters)
            or not (E.reserved(r) and _transformed(r))
        ):
            return r
        return self._addr_bits(r, origin)

    def operand(self, i, k: int, w: int | None = None, signed: bool = False):
        """Operand k of i as an integer expression of width w (extended by `signed` or
        truncated), or Data."""
        op = i.operands[k]
        kind = op[0]
        if kind == "imm":
            return E.const(op[1], w or 32)
        if kind in ("f32", "f64"):
            # (a literal is the same in every lane, WarpData)
            return WarpData(f"a float literal in {i.opcode} at {self.loc(i)}")
        v = self.operand_value(op, w)
        if isinstance(v, Data) or w is None or E.width(v) == w:
            return v
        return E.resize(v, w, signed)

    def copy_size(self, i, k: int = 2) -> int | None:
        """The byte size operand k of a copy if it is a positive constant (the same in
        every thread), else None."""
        v = self.operand(i, k, 32) if len(i.operands) > k else None
        n = None if v is None or isinstance(v, Data) else self.uniform(v)
        return n[2] if n is not None and E.is_const(n) and n[2] > 0 else None

    def operand_value(self, op, w=None):
        kind = op[0]
        if kind == "reg":
            v = self.env.get(op[1])
            if isinstance(v, Conditional) and self._defined(v):
                return v.value
            return Data(f"undefined register {op[1]}") if v is None else v
        if kind == "imm":
            return E.const(op[1], w or 32)
        if kind == "sreg":
            return self.sreg(op[1])
        if kind == "sym":
            return self.k.mem.symbol(self, op[1], w or 32)
        if kind == "not":
            v = self.operand_value(op[1])
            return v if isinstance(v, Data) else E.not1(v)
        return Data(f"operand {op[0]} in {self.cur.opcode if self.cur else '?'}")

    def _response_halves(self, i) -> bool:
        """An ld.shared of 64-bit halves of the response of a try_cancel translated so far
        (Kernel.clc_responses; sync.response_half)."""
        if not self.k.clc_responses:
            return False
        from . import sync  # (it imports this module)

        return sync.response_half(self, i) is not None

    def _defined(self, v: Conditional) -> bool:
        """The use of v here runs only where its condition holds: an open uniform If
        arm's condition, or the uniform part of the instruction's mask, implies it."""
        uni, _var = self.split_mask()
        return any(implies(c, v.cond) for c in (*self.uconds, uni))

    def sreg(self, name: str):  # noqa: C901 (one case per special register)
        """Special registers: folded from the block and cluster dims."""
        base, _, axis = name.partition(".")
        dims = self.k.cluster
        if name == "%laneid":
            return E.LANE
        if name == "%cluster_nctarank":
            return E.const(dims[0] * dims[1] * dims[2], 32)
        if name == "%cluster_ctarank":
            rank, scale = E.const(0, 32), 1
            for a, n in enumerate(dims):
                c = E.bin("urem", E.pid(a), E.const(n, 32))
                rank = E.bin("add", rank, E.bin("mul", c, E.const(scale, 32)))
                scale *= n
            return rank
        if name == "%is_explicit_cluster":
            return E.const(int(tuple(dims) != (1, 1, 1)), 1)
        if name.startswith("%lanemask_"):
            # by logical shifts of all ones (a shift by 32 is 0): bit moves, no
            # arithmetic that could wrap as an address's (shl(1, 31), E.shl_bits)
            ones = E.const(-1, 32)
            lt = E.bin("lshr", ones, E.bin("sub", E.const(32, 32), E.LANE))
            le = E.bin("lshr", ones, E.bin("sub", E.const(31, 32), E.LANE))
            eq = E.bin("xor", le, lt)
            return {"eq": eq, "lt": lt, "le": le, "gt": E.bin("xor", le, ones),
                    "ge": E.bin("xor", lt, ones)}[name[len("%lanemask_"):]]  # fmt: skip
        if axis not in ("x", "y", "z"):  # the rest are vectors read one axis at a time
            return Data(f"special register {name}")
        ax = "xyz".index(axis)
        if name == "%tid.x":
            return E.bin("add", E.bin("mul", E.WARP, E.const(32, 32)), E.LANE)
        if base == "%tid":
            return E.const(0, 32)  # the block is (32k, 1, 1) (translate.py)
        if base == "%ntid":
            return E.const(self.k.block[ax], 32)
        if base == "%ctaid":
            return E.pid(ax)
        if base == "%nctaid":
            return E.nprog(ax)
        if base == "%clusterid":
            return E.bin("udiv", E.pid(ax), E.const(dims[ax], 32))
        if base == "%nclusterid":
            return E.bin("udiv", E.nprog(ax), E.const(dims[ax], 32))
        if base == "%cluster_ctaid":
            return E.bin("urem", E.pid(ax), E.const(dims[ax], 32))
        if base == "%cluster_nctaid":
            return E.const(dims[ax], 32)
        return Data(f"special register {name}")

    def _value(self, i, mn: str, ndst: int) -> list:  # noqa: C901 (operand widths per opcode)
        """Results of an integer value instruction (op table class "value"), one per
        destination register."""
        types = _types(i.opcode)
        base = mn.split(".")[0]
        if base == "mov":
            return self._mov(i, ndst)
        if base == "cvt":
            return [self._cvt(i, mn, types)]
        packed = _packed_sign(i.opcode)
        if packed:
            return [self._packed(i, mn, packed == "s")]
        if not types:
            self.fail(i, "integer instruction without a type", "error")
        kind, w = types[-1]
        signed = kind == "s"
        if _carries(mn):
            return [self._carry(i, mn, w, signed)]
        if base == "setp":
            return self._setp(i, types)
        if base == "set":
            # set.CmpOp{.BoolOp}.dtype.stype d, a, b{, c}: an integer dtype gets all ones
            # where the comparison (combined) holds, else 0 (ISA: set); a float dtype is
            # the op table's set.f (Data)
            (p,) = self._setp(i, types, ndst=1)
            if isinstance(p, Data):
                return [p]
            dw = types[0][1]
            return [E.select(p, E.const(-1, dw), E.const(0, dw))]
        if base == "selp":
            c = self.operand(i, 3, 1)
            a, b = self.operand(i, 1, w), self.operand(i, 2, w)
            if not isinstance(c, Data):  # an arm picked only where it is defined
                if isinstance(a, Conditional) and implies(c, a.cond):
                    a = (
                        E.resize(a.value, w, False)
                        if E.width(a.value) != w
                        else a.value
                    )
                if isinstance(b, Conditional) and implies(E.not1(c), b.cond):
                    b = (
                        E.resize(b.value, w, False)
                        if E.width(b.value) != w
                        else b.value
                    )
            if any(isinstance(x, Data) for x in (a, b, c)):
                return [self._data(f"selp of data at {self.loc(i)}", (a, b, c))]
            return [E.select(c, a, b)]
        n = len(i.operands)
        if mn in ("mul.wide", "mad.wide"):
            args = [self.operand(i, 1, w, signed), self.operand(i, 2, w, signed)]
            if n == 4:
                args.append(self.operand(i, 3, 2 * w, signed))
        elif base in ("shl", "shr"):
            args = [self.operand(i, 1, w), self.operand(i, 2, 32)]
        elif base in ("bfe", "bfi"):
            args = [self.operand(i, k, w if k <= (2 if base == "bfi" else 1) else 32)
                    for k in range(1, n)]  # fmt: skip
        elif base == "popc" or base == "clz" or base == "brev":
            args = [self.operand(i, 1, w)]
        else:
            args = [self.operand(i, k, w, signed) for k in range(1, n)]
        from .cluster import offset  # (it imports this module)

        if (moved := offset(base, args, w)) is not None:  # a mapa result's offset
            return [moved]
        return self._result(i, mn, base, args, w, signed)

    def _result(self, i, mn, base, args, w, signed) -> list:
        """_value's results from its operands `args`: data if an operand is data, else the
        arithmetic; bit operations on an address (AddrBits) are exact, for bulk.unswizzle
        and for the bits put back into the address (_from_bits)."""
        bits = next((a for a in args if isinstance(a, AddrBits)), None)
        if base in ("shl", "shr", "and", "or", "xor") and bits is not None:
            ex = [a.expr if isinstance(a, AddrBits) else a for a in args]
            if not any(isinstance(a, Data) for a in ex) and all(
                E.width(a) == w for a in ex[: 1 if base in ("shl", "shr") else 2]
            ):
                r = self._arith(i, mn, base, ex, w, signed)
                return [self._from_bits(r, bits.origin)]
        data = next((a for a in args if isinstance(a, Data)), None)
        if data is not None:
            return [self._data(data.origin, args)] * len(_dest_regs(i))
        return [self._arith(i, mn, base, args, w, signed)]

    def _data(self, origin: str, args) -> Data:
        """The Data an integer instruction computes from `args` (None: no operand):
        WarpData if every Data among them is and every other is uniform per warp."""
        for a in args:
            if isinstance(a, Data) and not isinstance(a, WarpData):
                return Data(origin)
        for a in args:
            if not (a is None or isinstance(a, Data) or not E.thread_varying(a)
                    or self.per_warp(a) is not None):  # fmt: skip
                return Data(origin)
        return WarpData(origin)

    def _arith(self, i, mn, base, args, w, signed):  # noqa: C901 (one case per opcode)
        a = args[0]
        b = args[1] if len(args) > 1 else None
        if mn in ("add.sat", "sub.sat"):
            return E.add_sat(a, b, base == "sub")
        if base in ("add", "sub", "and", "or", "xor") and ".cc" not in i.opcode:
            return E.bin(base, a, b)
        if base == "not":
            return E.bin("xor", a, E.const(-1, w)) if w > 1 else E.not1(a)
        if base == "neg":
            return E.bin("sub", E.const(0, w), a)
        if base == "abs":
            return E.select(
                E.cmp("slt", a, E.const(0, w)), E.bin("sub", E.const(0, w), a), a
            )
        if mn == "mul.lo":
            return E.bin("mul", a, b)
        if mn == "mul.wide":
            return E.mul_wide(a, b, signed)
        if mn == "mul.hi":
            return E.mul_hi(a, b, signed)
        if mn == "mad.lo":
            return E.bin("add", E.bin("mul", a, b), args[2])
        if mn == "mad.wide":
            return E.bin("add", E.mul_wide(a, b, signed), args[2])
        if mn == "mad.hi":
            return E.bin("add", E.mul_hi(a, b, signed), args[2])
        if base == "mul24":
            return E.mul24(a, b, mn == "mul24.hi", signed)
        if base == "sad":
            return E.sad(a, b, args[2], signed)
        if base in ("div", "rem"):
            return E.bin(
                ("s" if signed else "u") + base, self.guard(a, 0), self.guard(b, 1)
            )
        if mn in ("min", "max"):
            return E.bin(("s" if signed else "u") + base, a, b)
        if mn in ("min.relu", "max.relu") and signed:  # negative results become 0
            return E.bin("smax", E.bin("s" + base, a, b), E.const(0, w))
        if base == "bfind":
            return E.bfind(a, signed, mn == "bfind.shiftamt")
        if base == "dp2a":
            (ka, _), (kb, _) = _types(i.opcode)
            return E.dp2a(a, b, args[2], mn == "dp2a.hi", ka == "s", kb == "s")
        if base in ("shl", "shr"):
            amt = _shift_amount(b, w)
            op = "shl" if base == "shl" else ("ashr" if signed else "lshr")
            return E.bin(op, a, amt)
        if base == "popc":
            return E.popc(a)
        if base == "clz":
            return E.clz(a)
        if base == "brev":
            return E.brev(a)
        consts = [x[2] if E.is_const(x) else None for x in args]
        if base == "bfe":
            if None in consts[1:3]:
                self.fail(i, "bfe with a runtime position or length")
            return E.bfe(a, consts[1], consts[2], signed)
        if base == "bfi":
            if None in consts[2:4]:
                self.fail(i, "bfi with a runtime position or length")
            return E.bfi(a, b, consts[2], consts[3])
        if base == "prmt":
            if mn != "prmt":
                return E.prmt_mode(a, b, args[2], mn.split(".")[1])
            if consts[2] is None:
                return E.prmt_var(a, b, args[2])
            return E.prmt(a, b, consts[2])
        if base == "lop3":
            if len(args) != 4 or consts[3] is None:
                self.fail(i, "lop3 with a predicate output or a runtime truth table")
            return E.lop3(a, b, args[2], consts[3])
        if base == "shf":
            if consts[2] is None:
                self.fail(i, "shf with a runtime shift amount")
            return E.shf(a, b, consts[2], ".l." in i.opcode, ".wrap" in i.opcode)
        self.fail(i, f"no integer rule for {i.opcode}", "error")

    def _packed(self, i, mn: str, signed: bool):
        """add/sub/min/max(.relu) on .s16x2/.u16x2: the operation on each 16-bit lane of
        the 32-bit operands, wrapping within the lane (ISA: add, sub, min, max)."""
        a, b = self.operand(i, 1, 32), self.operand(i, 2, 32)
        if isinstance(a, Data) or isinstance(b, Data):
            return self._data(f"{i.opcode} of data at {self.loc(i)}", (a, b))
        op = mn.split(".")[0]
        if op in ("min", "max"):
            op = ("s" if signed else "u") + op
        lanes = [E.bin(op, x, y) for x, y in zip(E.lanes16(a), E.lanes16(b))]
        if ".relu." in mn:  # negative lanes become 0
            lanes = [E.bin("smax", x, E.const(0, 16)) for x in lanes]
        return E.pack16(*lanes)

    def _carry(self, i, mn: str, w: int, signed: bool):
        """add.cc, addc(.cc), mad.lo/hi.cc, madc.lo/hi(.cc) (ISA: Extended-Precision
        Integer Arithmetic): x + y + CC.CF, CC.CF read by addc/madc and else 0, where x
        is a (add) or the lo/hi half of a * b (mad); .cc writes the carry out of that sum
        to CC.CF. sub.cc, subc(.cc): a - (b + CC.CF), CC.CF read by subc, .cc writing
        the borrow out (b + CC.CF > a) to it. The flag is the pseudo register _CC,
        forgotten at the start of each basic block (run) and refused under a predicate
        (predicated): a read of a flag not written earlier in the block is Data. The
        flag is computed without an add of its own (an address mark would report the
        wrap that is the carry); the sum and the low product are marked as add, sub and
        mad.lo's are."""
        args = [self.operand(i, k, w, signed) for k in range(1, len(i.operands))]
        cin = E.FALSE
        if mn.startswith(("addc", "subc", "madc")):
            cin = self.env.get(_CC, Data(f"a carry flag {i.opcode} reads at "
                                         f"{self.loc(i)} not set in its block"))  # fmt: skip
        data = next((x for x in [*args, cin] if isinstance(x, Data)), None)
        if data is not None:
            out = self._data(data.origin, [*args, cin])
            if mn.endswith(".cc"):
                self.env[_CC] = out
            return out
        x, y = args[0], args[-1]
        if mn.startswith("sub"):
            if mn.endswith(".cc"):  # borrow: y > x, or y == x with cin
                self.env[_CC] = E.bin(
                    "or", E.cmp("ugt", y, x), E.and1(cin, E.cmp("eq", y, x))
                )
            return E.bin("sub", E.bin("sub", x, y), E.ext(cin, w, False))
        if mn.startswith("mad"):
            hi = ".hi" in mn
            x = E.mul_hi(args[0], args[1], signed) if hi else E.bin("mul", *args[:2])
        if mn.endswith(".cc"):  # x + y + cin >= 2**w: y > ~x, or y == ~x with cin
            nx = E.bin("xor", x, E.const(-1, w))
            self.env[_CC] = E.bin(
                "or", E.cmp("ugt", y, nx), E.and1(cin, E.cmp("eq", y, nx))
            )
        return E.bin("add", E.bin("add", x, y), E.ext(cin, w, False))

    def _mov(self, i, ndst: int) -> list:
        dst, src = i.operands[0], i.operands[1]
        if dst[0] == "vec":  # unpack: mov.b32 {lo, hi}, x
            x = self.operand(i, 1)
            bits = x if isinstance(x, AddrBits) else None
            x = x if bits is None else bits.expr
            out, pos = [], 0
            for op in dst[1]:
                w = (
                    _reg_width(self.k.fn.regs.get(op[1], "b16"))
                    if op[0] == "reg"
                    else 16
                )
                v = (x if isinstance(x, Data) else
                     E.trunc(E.bin("lshr", x, E.const(pos, E.width(x))), w))  # fmt: skip
                out.append(v if bits is None else self._from_bits(v, bits.origin))
                pos += w
            return out
        if src[0] == "vec":  # pack: mov.b64 x, {lo, hi}
            vals = [self.operand_value(op) for op in src[1]]
            bits = next((v for v in vals if isinstance(v, AddrBits)), None)
            vals = [v.expr if isinstance(v, AddrBits) else v for v in vals]
            if any(isinstance(v, Data) for v in vals):
                from . import sync  # (it imports this module)

                # the halves of one CLC response read, packed back (mov.b128 r, {lo, hi})
                regs = tuple(op[1] if op[0] == "reg" else None for op in src[1])
                resp = sync.pack_response(vals, regs)
                return [
                    resp
                    if resp is not None
                    else Data(f"{i.opcode} of data at {self.loc(i)}")
                ]
            w = sum(E.width(v) for v in vals)
            out, pos = E.const(0, w), 0
            for v in vals:
                out = E.bin("or", out, E.shl_bits(E.resize(v, w, False), pos))
                pos += E.width(v)
            return [out if bits is None else self._from_bits(out, bits.origin)]
        types = _types(i.opcode)
        return [self.operand(i, 1, types[-1][1] if types else None)]

    def _cvt(self, i, mn: str, types):
        """Integer cvt (ISA cvt): the source's low bits read by its type, resized to the
        destination type, with .sat clamped to its range first; a destination register
        wider than the type gets the value extended by the type's signedness (ISA:
        Operand Size Exceeding Instruction-Type Size; ptxas sign-extends cvt.s8.s32)."""
        if len(types) != 2 or any(k not in "bsu" for k, _ in types):
            return Data(f"{i.opcode} at {self.loc(i)}")
        if re.search(r"\.(rn|rz|rm|rp|rni|rzi|rmi|rpi)\b", i.opcode):
            self.fail(i, "integer cvt with rounding")
        (dk, dw), (sk, sw) = types
        a = self.operand(i, 1)
        bits = a if isinstance(a, AddrBits) else None
        if bits is not None:  # the conversion of the bits it carries (not the bits)
            a = bits.expr
        elif isinstance(a, Data):
            return a
        if mn == "cvt.sat":
            v = E.cvt_sat(a, dw, dk == "s", sw, sk == "s")
        else:
            v = E.cvt_int(a, dw, sw, sk == "s")
        reg = _dest_regs(i)[0]
        rw = _reg_width(self.k.fn.regs.get(reg, "b32")) if reg else dw
        v = E.resize(v, rw, dk == "s") if rw > dw else v
        return v if bits is None else self._from_bits(v, bits.origin)

    def _setp(self, i, types, ndst=None):
        # The type may precede the comparison: `setp.u32.eq` (Triton's CLC asm). `set`
        # (ndst 1) compares at its source type, the last one.
        mods = [t for t in i.opcode.split(".")[1:] if not _TYPE.fullmatch(t)]
        cmpop = mods[0] if mods else ""
        boolop = mods[1] if mods[1:] and mods[1] in ("and", "or", "xor") else None
        kind, w = types[-1]
        a, b = self.operand(i, 1, w), self.operand(i, 2, w)
        c = self.operand(i, 3, 1) if boolop else None
        ndst = len(_dest_regs(i)) if ndst is None else ndst
        if any(isinstance(x, Data) for x in (a, b, c)):
            return [self._data(f"setp of data at {self.loc(i)}", (a, b, c))] * ndst
        op = _CMP.get((cmpop, kind == "s"))
        if (op is None or (len(i.operands) > 3) != (boolop is not None)
                or len(mods) != 1 + (boolop is not None)):  # fmt: skip
            self.fail(i, f"setp form {i.opcode}", "error")
        p = E.cmp(op, a, b)
        out = [p, E.not1(p)]
        if boolop:
            out = [E.bin(boolop, x, c) for x in out]
        return out[:ndst]

    # ----------------------------------------------------------- collectives
    def _collective(self, i, mn: str) -> None:
        if mn == "elect.sync":
            self._elect(i)
        elif mn.startswith("shfl.sync"):
            self._shfl(i, mn.split(".")[2])
        elif mn.startswith("vote.sync"):
            self._vote(i, mn.split(".")[2])
        elif mn.startswith("redux.sync"):
            self._redux(i, mn.split(".")[2])
        else:
            self.fail(i, f"{mn} (gap: not supported)")

    def _redux(self, i, op: str) -> None:
        """redux.sync.op d, a, -1 on integers (add, min, max, and, or, xor): every lane
        receives op over the 32 lanes' a (ISA redux.sync), from a at each lane as
        vote.sync's predicate; of data, one Data for the whole warp."""
        self._full_mask(i, 2, f"redux.sync.{op}")
        a = self.operand(i, 1, 32)
        if isinstance(a, Data):
            self.write(i.operands[0][1], WarpData(a.origin))
            return
        if _has_elect(a):
            self.fail(
                i,
                f"redux.sync.{op} of a value that depends on which lane elect.sync picks",
            )
        if op in ("min", "max"):
            op = ("s" if _types(i.opcode)[-1][0] == "s" else "u") + op
        lanes = [E.subst(a, {"%lane": E.const(k, 32)}) for k in range(32)]
        self.write(i.operands[0][1], _fold(op, lanes))

    def _barrier_red(self, i, mn: str) -> None:
        """barrier.red.{and,or,popc} d, id[, count], c (bar.red: .aligned): mem.py ran it
        as a bar.sync (no P0 event); d, the same in every thread, is the and/or/number of
        threads of c over the threads taking part (ISA barrier.red). Exact when those are
        this role's threads, all of the block's, every one executing it; else (some are
        another role's) Data, the same in all lanes of a warp."""
        op, n = mn.split(".")[2], len(i.operands)
        c = self.operand(i, n - 1, 1)
        count = self.operand(i, 2, 32) if n == 4 else E.const(self.k.block[0], 32)
        whole = (
            self.w0 == 0
            and 32 * self.nw == self.k.block[0]
            and E.is_const(self.split_mask()[1], 1)
            and not isinstance(count, Data)
            and E.is_const(count, self.k.block[0])
        )
        dst = i.operands[0][1]
        if isinstance(c, Data) or not whole:
            why = "data" if isinstance(c, Data) else "threads outside the role"
            self.write(dst, WarpData(f"{i.opcode} over {why} at {self.loc(i)}"))
            return
        if _has_elect(c):
            self.fail(i, f"{mn} of a value that depends on which lane elect.sync picks")
        bits = [E.subst(c, self.thread_subst(w, ln)) for w, ln in self.threads()]
        if op == "popc":
            self.write(dst, _fold("add", [E.ext(b, 32, False) for b in bits]))
        else:
            self.write(dst, _fold(op, bits))

    def _full_mask(self, i, k: int, what: str) -> None:
        m = self.operand(i, k, 32)
        if isinstance(m, Data) or not E.is_const(m, -1):
            self.fail(i, f"{what} with a member mask other than the full warp")
        self.collective(what)

    def _elect(self, i) -> None:
        """elect.sync d|p, -1: p holds on one lane of each warp, which one the ISA does
        not say (an elect symbol of its own); d, that lane's id, is Data."""
        self._full_mask(i, 1, "elect.sync")
        sym = self.k.elects.setdefault(id(i), E.elect(len(self.k.elects)))
        dst = i.operands[0]
        regs = [dst[1], dst[2]] if dst[0] == "pair" else [dst]
        if regs[0][0] == "reg":
            self.env[regs[0][1]] = Data(f"elect.sync leader lane at {self.loc(i)}")
        if len(regs) > 1 and regs[1][0] == "reg":
            self.env[regs[1][1]] = sym

    def _shfl(self, i, kind: str) -> None:
        """shfl.sync d[|p], a, b, c, -1 on integers: lane l receives a at source lane j(l),
        or its own a when j(l) is outside its segment, p telling which (ISA shfl.sync;
        frontend/cute/ops.py _shfl)."""
        self._full_mask(i, 4, "shfl.sync")
        dst = i.operands[0]
        regs = [dst[1], dst[2]] if dst[0] == "pair" else [dst]
        v = self.operand(i, 1, 32)
        b, c = self.operand(i, 2, 32), self.operand(i, 3, 32)
        b, c = self.as_int(b, "the shfl lane"), self.as_int(c, "the shfl clamp")
        lane, m31 = E.LANE, E.const(31, 32)
        bval = E.bin("and", b, m31)
        segmask = E.bin("and", E.bin("lshr", c, E.const(8, 32)), m31)
        notseg = E.bin("xor", segmask, E.const(-1, 32))
        min_lane = E.bin("and", lane, segmask)
        max_lane = E.bin("or", min_lane, E.bin("and", E.bin("and", c, m31), notseg))
        if kind == "up":
            j = E.bin("sub", lane, bval)
            ok = E.cmp("sge", j, max_lane)
        elif kind == "down":
            j = E.bin("add", lane, bval)
            ok = E.cmp("sle", j, max_lane)
        elif kind == "bfly":
            j = E.bin("xor", lane, bval)
            ok = E.cmp("sle", j, max_lane)
        else:
            j = E.bin("or", min_lane, E.bin("and", bval, notseg))
            ok = E.cmp("sle", j, max_lane)
        if len(regs) > 1 and regs[1][0] == "reg":
            self.write(regs[1][1], ok)
        if regs[0][0] != "reg":
            return
        if isinstance(v, Data) or self.uniform(v) is not None:
            self.write(regs[0][1], v)  # every lane holds the same value (or data)
            return
        if _has_elect(v):
            self.fail(
                i, "shfl.sync of a value that depends on which lane elect.sync picks"
            )
        src = E.select(ok, j, lane)
        if E.is_const(src) and self.k.p1 is not None and "P1-1" in self.k.p1.specs:
            # a broadcast from one source lane: its value there, an expression of the warp
            # (a P1-1 pass: a TMEM address of each warp's lane quarter, kept by a uniform
            # loop slot plus its warp part; the P0 pass keeps its lane table)
            self.write(regs[0][1], E.subst(v, {"%lane": src}))
            return
        out, vw = [], {}  # vw: v in each warp
        for w, ln in self.threads():
            s = E.subst(src, self.thread_subst(w, ln))
            if w not in vw:
                vw[w] = E.subst(v, {"%warp": E.const(w, 32)}, self.memo(("w", w)))
            out.append(E.subst(vw[w], {"%lane": s}, self.memo(("l", s))))
        lane_only = all(out[k] is out[k % 32] for k in range(len(out)))
        self.write(regs[0][1], self.lane_table(out[:32] if lane_only else out, "sh"))

    def _vote(self, i, mode: str) -> None:
        """vote.sync over the full warp: ballot (the lanes' predicate bits), any, all or
        uni, from the predicate at each lane (frontend/cute/ops.py _ballot)."""
        self._full_mask(i, 2, f"vote.{mode}.sync")
        p = self.operand(i, 1, 1)
        if isinstance(p, Data):  # one result for the whole warp (ISA: vote.sync)
            self.write(i.operands[0][1], WarpData(p.origin))
            return
        if _has_elect(p):
            self.fail(
                i,
                f"vote.{mode}.sync of a value that depends on which lane elect.sync picks",
            )
        bits = [E.subst(p, {"%lane": E.const(k, 32)}) for k in range(32)]
        if mode == "ballot":
            v = E.const(0, 32)
            for k, bit in enumerate(bits):
                v = E.bin("or", v, E.shl_bits(E.ext(bit, 32, False), k))
        elif mode == "any":
            v = _fold("or", bits)
        elif mode == "all":
            v = _fold("and", bits)
        else:
            v = E.bin("or", _fold("and", bits), E.not1(_fold("or", bits)))
        self.write(i.operands[0][1], v)


# --------------------------------------------------------------------- helpers


_TRANSFORMED: dict = {}


def _region(k: Kernel, sym: str) -> str:
    """The shared region a symbol's bytes are in, named by a symbol: every .extern shared
    variable starts at the dynamic shared memory (one region, the first of them), the
    others are their own."""
    ext = k.mem.policy.get("shared_extern", ())
    return min(ext) if sym in ext else sym


def check_capture_barriers(k: Kernel, arrays: list) -> None:
    """After every role (translate.py), for the warp-specialize captures: an mbarrier
    object changes at its events (all but waits, some asynchronously, some from another
    CTA), at a slot index that may be loop-carried, so its bytes are taken as its array's
    (mem.Memory.barriers: (symbol, offset, entries, ...); a PASS needs every index in
    range, Lean's evaluation errs otherwise). A capture a worker read as known must miss
    them all, else the kernel is refused."""
    for s, a, n, *_rest in arrays:
        for sym, b in k.capture_forwarded:
            if _region(k, sym) == _region(k, s) and a <= b < a + 8 * n:
                raise Unsupported("captures", sym, f"the warp-specialize capture at byte "
                                  f"{b} of {sym} lies in an mbarrier array ({s} + {a}, "
                                  f"{n} entries)")  # fmt: skip
        for name, (region, lo, hi, _putter, _n) in (k.handoffs or {}).items():
            if region == _region(k, s) and lo < a + 8 * n and a < hi:
                raise Unsupported("handoffs", name, f"the handoff channel {name} overlaps "
                                  f"an mbarrier array ({s} + {a}, {n} entries)")  # fmt: skip
        for region, off in k.counters:  # (KIR change 35)
            if region == _region(k, s) and off < a + 8 * n and a < off + 4:
                raise CounterBreak((region, off), f"the word lies in an mbarrier array "
                                                  f"({s} + {a}, {n} entries)")  # fmt: skip


_BOUNDS: dict = {}


def bounds(e):
    """Signed bounds of e, or None, for the footprints of the captures' shared writes
    (Translator._footprint): expr.interval, refined by expr's own rules over the
    operands' refined bounds (expr._interval with this function as its recursion: sums,
    products, shifts, extensions, selects), masks (x & m for a constant m >= 0 is in
    [0, m], within the bits x can have), urem/srem by a positive constant, and the
    remainders LLVM writes for `x % k` (a ring buffer's index), with x's bounds or any
    32-bit value: x - ((x + b) & -k) for k a power of two and b in [0, k) (_rem_pow2), and
    x - q k for q = mul.hi(x, M) >> s, plus its sign bit or not (_rem_magic)."""
    if e in _BOUNDS:
        return _BOUNDS[e]
    r = _meet(E.interval(e), _bounds_parts(e))
    w = E.width(e)
    if r is not None and w > 1 and not -(1 << (w - 1)) <= r[0] <= r[1] < (1 << (w - 1)):
        r = None  # (the operation may wrap at its width)
    _BOUNDS[e] = r
    return r


def _meet(a, b):
    if a is None or b is None:
        return a or b
    return max(a[0], b[0]), min(a[1], b[1])


def induction_bounds(iv_steps: dict, e):
    """Signed bounds of e from basic induction variables `iv_steps` (name -> (entry, step,
    width, loop, budget): Translator.iv_steps), or None: each holds entry + step x t at
    the start of trip t < budget (past the budget the evaluation errs: a `while` over
    max_iters), bounds where that stays inside its signed width; two of one loop with
    steps a and b, a dividing b, keep v = ev + (b / a)(u - eu), which is substituted first
    (LLVM's strength-reduced `base + b * i` stepped beside the counter i); then bounds'
    rules, with LLVM's x srem 2^j of an x >= 0 in [0, 2^j) and a x - (a 2^j) trunc(x / 2^j)
    = a (x srem 2^j) (bounds_with)."""
    known, by_loop = {}, {}
    for n, (entry, step, w, loop, budget) in iv_steps.items():
        ends = (entry, entry + step * max(budget - 1, 0))
        if -(1 << (w - 1)) <= min(ends) and max(ends) < 1 << (w - 1):
            known[n] = (min(ends), max(ends))
            by_loop.setdefault(loop, []).append((abs(step), n))
    mapping = {}
    for ivs in by_loop.values():
        u = min(ivs)[1]
        eu, su, w = iv_steps[u][:3]
        for _b, v in ivs:
            ev, sv, wv = iv_steps[v][:3]
            if v != u and su and sv % su == 0 and wv == w:
                rel = E.bin("sub", E.var(u, w), E.const(eu, w))
                rel = E.bin("mul", rel, E.const(sv // su, w))
                mapping[v] = E.bin("add", E.const(ev, w), rel)
    return bounds_with(E.subst(e, mapping) if mapping else e, known)


def _merge(c: int, terms: list) -> tuple:
    """(c, terms) with the terms of one atom added and zero coefficients dropped."""
    acc: dict = {}
    for k, t in terms:
        acc[t] = acc.get(t, 0) + k
    return c, [(k, t) for t, k in acc.items() if k]


def _udiv_magic(q):
    """(x, d) if q is x udiv d for every 32-bit x: LLVM's unsigned division by a constant,
    trunc(zext(x) M >> 32) >> s (mul.hi.u32, then shr.u32; s may be 0), where for K = 32 + s
    and d = ceil(2^K / M), e = M d - 2^K has (2^32 - 1) e < 2^K: then x M / 2^K = x / d +
    x e / (d 2^K), the second term below 1/d, so the floors agree (Granlund and Montgomery,
    as expr._magic_div). Else None."""
    s = 0
    if q[0] == "bin" and q[2] == "lshr" and E.width(q) == 32 and E.is_const(q[4]):
        q, s = q[3], E._unsigned(q[4][2], 32)
    if not (q[0] == "trunc" and E.width(q) == 32 and q[2][0] == "bin" and q[2][2] == "lshr"
            and E.is_const(q[2][4], 32)):  # fmt: skip
        return None
    p = q[2][3]
    if p[0] != "bin" or p[2] != "mul" or not s < 32:
        return None
    xe, m = (p[3], p[4]) if E.is_const(p[4]) else (p[4], p[3])
    if not E.is_const(m) or xe[0] != "ext" or xe[2] or E.width(xe[3]) != 32:
        return None
    mu, big = E._unsigned(m[2], 64), 1 << (32 + s)
    if not 0 < mu < 1 << 32:
        return None
    d = -(-big // mu)
    if (mu * d - big) * ((1 << 32) - 1) >= big or d >= 1 << 31:
        return None
    return xe[3], d


def affine_bounds(affine: dict, e, nonneg: bool = True):
    """(lo, hi, exact): signed bounds of e from the loop-carried variables `affine` (name ->
    (entry, step, width, loop, budget): Translator.iv_affine, every slot a loop steps by a
    constant at each back edge, whatever its entry) and LLVM's remainders by a constant, or
    None (a ring's bytes where iv_bounds finds none: Translator._ring_bounds). Two of one
    loop with steps a and b, a dividing b, keep v = ev + (b / a)(u - eu), whose entries
    cancel where v's entry is (b / a) times u's plus a constant (LLVM's strength-reduced
    `base + b * i` beside the counter i); u is tried as each variable of the loop in turn
    (a remainder's dividend must stay a variable). One with a constant entry lies in
    entry + step x t for the trips t < budget. Then _rem_bounds. Else None."""
    known, loops = {}, {}
    for n, (entry, step, w, loop, budget) in affine.items():
        loops.setdefault(loop, []).append(n)
        if E.is_const(entry):
            ends = (entry[2], entry[2] + step * max(budget - 1, 0))
            if -(1 << (w - 1)) <= min(ends) and max(ends) < 1 << (w - 1):
                known[n] = (min(ends), max(ends))
    used = E.free_vars(e)
    involved = [ns for ns in loops.values() if any(n in used for n in ns)]
    order = [sorted(ns, key=lambda n: (abs(affine[n][1]), n)) for ns in involved]
    for us in itertools.islice(itertools.product(*order), 64):
        mapping = {}
        for ns, u in zip(involved, us):
            mapping.update(_relations(affine, ns, u))
        got = _rem_bounds(E.subst(e, mapping) if mapping else e, known, nonneg)
        if got is not None:
            return got
    return None


def _relations(affine: dict, names: list, u: str) -> dict:
    """v -> ev + (sv / su)(u - eu) for the variables v of one loop (`names`) whose step sv
    is a multiple of u's step su (equal widths), in the linear form with like terms of the
    entries added (affine_bounds)."""
    from .mem import _linear, _sum  # (it imports this module)

    eu, su, w = affine[u][:3]
    out = {}
    for v in names:
        ev, sv, wv = affine[v][:3]
        if v == u or not su or sv % su or wv != w:
            continue
        k = sv // su
        cv, tv = _linear(ev)
        cu, tu = _linear(eu)
        c, terms = _merge(
            cv - k * cu, tv + [(-k * f, t) for f, t in tu] + [(k, E.var(u, w))]
        )
        out[v] = _sum(c, terms, w)
    return out


def _sign_terms(c: int, terms: list) -> tuple:
    """(c, terms) with a k t and a k (y >>u 31), y t or a term of t (the linear form splits
    LLVM's signed quotient h + (h >>u 31) or h + (x >>u 31)), one term k (t + (y >>u 31)):
    a regrouping, exact."""
    out, gone = [], set()
    for i, (k, t) in enumerate(terms):
        if i in gone:
            continue
        for j, (k2, s) in enumerate(terms):
            if j == i or j in gone or k2 != k or s[0] != "bin" or s[2] != "lshr":
                continue
            if not E.is_const(s[4], 31) or E.width(s) != 32 or not _has_term(t, s[3]):
                continue
            t, gone = E.bin("add", t, s), gone | {j}
            break
        out.append((k, t))
    return c, out


def _has_term(e, y) -> bool:
    """y is e or a subexpression of e."""
    return e == y or any(_has_term(x, y) for x in E.children(e))


def _rem_bounds(e, known: dict, nonneg: bool):
    """(lo, hi, exact) of e from its linear form: a term a x with a term -a d q, q the
    quotient of x by d (d >= 2), is a times the remainder x - d q: in [0, d - 1] for LLVM's
    unsigned division (_udiv_magic, any x); for its signed one by 2^j (_trunc_div: the
    quotient truncated) [0, d - 1] for an x >= 0, [-(d - 1), d - 1] for any x; for its signed
    one by another constant (mul.hi.s32, the form _rem_magic reads) _rem_magic's bounds for
    x's bounds. Where x's bounds do not show x >= 0, `nonneg` takes it, and the result is
    then not `exact` (it holds where x >= 0). The other terms take their bounds
    (bounds_with, `known`); some remainder must be paired. Else None."""
    from . import bulk
    from .mem import _linear  # (they import this module)

    w = E.width(e)
    c, terms = _sign_terms(*_merge(*_linear(e)))
    rec = lambda x: bounds_with(x, known)  # noqa: E731
    lo = hi = c
    exact, paired = True, set()
    for j, (a, q) in enumerate(terms):
        for i, (b, x) in enumerate(terms):
            if {i, j} & paired or i == j or not b or a % b or -a // b < 2:
                continue
            d = -a // b
            if _udiv_magic(q) == (x, d):
                r = (0, d - 1)
            elif (sh := _trunc_div(q, x, w, bulk)) is not None and 1 << sh == d:
                # LLVM's signed division by 2^j, truncated: x - d q in [0, d - 1] for x >= 0
                rx = rec(x)
                if rx is not None and rx[0] >= 0:
                    r = (0, d - 1)
                elif nonneg:
                    r, exact = (0, d - 1), False
                else:
                    r = (-(d - 1), d - 1)
            else:
                rx = rec(x)
                take = rx
                if nonneg and (rx is None or rx[0] < 0):
                    take = (0, (1 << 31) - 1 if rx is None or rx[1] < 0 else rx[1])
                r = _rem_magic(x, E.bin("mul", q, E.const(d, w)), False,
                               lambda y, t=take, x=x: t if y == x else rec(y))  # fmt: skip
                if r is not None and take != rx:
                    exact = False
            if r is None:
                continue
            paired.update((i, j))
            lo, hi = lo + min(b * r[0], b * r[1]), hi + max(b * r[0], b * r[1])
            break
    if not paired:
        return None
    for i, (k, t) in enumerate(terms):
        if i in paired:
            continue
        r = rec(t)
        if r is None:
            return None
        lo, hi = lo + min(k * r[0], k * r[1]), hi + max(k * r[0], k * r[1])
    if not -(1 << (w - 1)) <= lo <= hi < 1 << (w - 1):
        return None
    return lo, hi, exact


def bounds_with(e, known: dict):
    """bounds(e) with the bounds `known` gives some variables (by name), and for an x
    those make >= 0, LLVM's x srem 2^j (bulk.py's narrowed-mask form, also shifted left by
    constants) in [0, 2^j) shifted: its bias is 0 there, so it is x mod 2^j (the
    induction variables of Translator.iv_bounds); the sign x >> (w - 1) (arithmetic) of
    an x of known sign is 0 or -1 (LLVM's sign bias of a remainder, also one taken from
    another value than the remainder's, is 0 for an x those make >= 0). Memoized per
    call: the bounds of a variable are the caller's."""
    if not known:
        return bounds(e)
    memo: dict = {}

    def rec(x):
        if x in memo:
            return memo[x]
        if x[0] == "var" and x[2] in known:
            r = known[x[2]]
        elif x[0] == "bin" and x[2] == "ashr" and E.is_const(x[4], E.width(x) - 1):
            ia, r = rec(x[3]), None  # the sign of a value of known sign
            if ia is not None and (ia[0] >= 0 or ia[1] < 0):
                r = (0, 0) if ia[0] >= 0 else (-1, -1)
        else:
            r = _srem_nonneg(x, rec) or _trunc_rem(x, rec)
            r = r or _meet(E.interval(x), _bounds_parts(x, rec))
            w = E.width(x)
            if (
                r is not None
                and w > 1
                and not -(1 << (w - 1)) <= r[0] <= r[1] < 1 << (w - 1)
            ):
                r = None
        memo[x] = r
        return r

    return rec(e)


def _srem_nonneg(e, rec):
    """[0, 2^j - 1] << s if e is LLVM's x srem 2^j (bulk._srem_pow2, its mask maybe
    narrowed to the bits that survive) shifted left by s, and rec(x) >= 0; else None."""
    from . import bulk  # (it imports this module)

    s, inner = 0, e
    while inner[0] == "bin" and inner[2] == "shl" and E.is_const(inner[4]):
        s += E._unsigned(inner[4][2], E.width(inner))
        inner = inner[3]
    w = E.width(e)
    if s >= w - 1:
        return None
    j = bulk._srem_pow2(inner, w - s)
    if j is None or j >= w - s - 1:
        return None
    ix = rec(inner[3])
    return (0, ((1 << j) - 1) << s) if ix is not None and ix[0] >= 0 else None


def _trunc_rem(e, rec):
    """Bounds of e if its linear form (mem._linear) holds a x and -a 2^j t for t the
    quotient x / 2^j truncated (LLVM's signed division by 2^j, (x + bias) >>s j with the
    bias bulk._srem_bias names; or x >>s j, x >>u j) and rec(x) >= 0: a x - a 2^j t =
    a (x mod 2^j) lies between 0 and a (2^j - 1), the other terms by rec; else None."""
    from . import bulk
    from .mem import _linear  # (they import this module)

    if e[0] != "bin" or e[2] not in ("add", "sub"):
        return None
    c, terms = _linear(e)
    w = E.width(e)
    for (a, x), (b, t) in itertools.permutations(terms, 2):
        j = _trunc_div(t, x, w, bulk)
        if j is None or b != -a * (1 << j) or (rec(x) or (-1, 0))[0] < 0:
            continue
        rest = [(k, y) for k, y in terms if y is not x and y is not t]
        lo = hi = c
        for k, y in rest:
            r = rec(y)
            if r is None:
                return None
            lo, hi = lo + min(k * r[0], k * r[1]), hi + max(k * r[0], k * r[1])
        span = a * ((1 << j) - 1)
        return lo + min(0, span), hi + max(0, span)
    return None


def _trunc_div(t, x, w: int, bulk) -> int | None:
    """j if t is x / 2^j truncated toward zero for an x >= 0: (x + bias) >>s j (LLVM's
    signed division, bulk._srem_bias), x >>s j or x >>u j; else None."""
    if t[0] != "bin" or t[2] not in ("ashr", "lshr") or not E.is_const(t[4]):
        return None
    j, y = E._unsigned(t[4][2], w), t[3]
    if not 0 < j < w - 1:
        return None
    if y is x:
        return j
    if t[2] == "ashr" and y[0] == "bin" and y[2] == "add" and y[3] is x:
        return j if bulk._srem_bias(y[4], x, w, j) else None
    return None


def _bounds_parts(e, rec=None):  # noqa: C901 (one case per expression kind)
    """bounds(e) before its meet with expr.interval and its width check: the masks and
    remainders above, else expr's rules over the operands' bounds (a zero extension of a
    value that may be negative has every value of the source width, a 1-bit value's sign
    extension is 0 or -1, as in expr.interval). `rec`: the operands' bounds (default
    bounds; bounds_with's)."""
    rec = rec or bounds
    if e[0] == "bin":
        o, a, b = e[2], e[3], e[4]
        if o in ("urem", "srem") and E.is_const(b) and b[2] > 0:
            ia = rec(a)
            k = b[2] - 1
            return (0, k) if o == "urem" or (ia is not None and ia[0] >= 0) else (-k, k)
        if o == "and" and (E.is_const(b) or E.is_const(a)):
            x, m = (a, b[2]) if E.is_const(b) else (b, a[2])
            if m >= 0:
                ix = rec(x)
                if ix is not None and ix[0] >= 0:  # x's bits are below 2^bitlen(max x)
                    return 0, min(ix[1], m & ((1 << ix[1].bit_length()) - 1))
                return 0, m
        if o == "sub" or (o == "add" and b[0] == "bin" and b[2] == "mul"):
            r = _rem_pow2(a, b, rec) if o == "sub" else None
            r = r or _rem_magic(a, b, o == "add", rec)
            if r is not None:
                return r
    return E._interval(e, rec)


def _full(x, rec=None):
    """x's bounds (`rec`, default bounds), or every value of its width (signed)."""
    r = (rec or bounds)(x)
    w = E.width(x)
    return r if r is not None else (-(1 << (w - 1)), (1 << (w - 1)) - 1)


def _rem_pow2(x, m, rec=None):
    """Bounds of x - m for m = (x + b) & -k (or x & -k: b = 0), k a power of two, b in
    [0, k): m is floor((x + b) / k) k, so x - m = ((x + b) mod k) - b lies in
    [-max b, k - 1 - min b]; else None."""
    if m[0] != "bin" or m[2] != "and" or not E.is_const(m[4]):
        return None
    k = -m[4][2]
    if k < 2 or k & (k - 1):
        return None
    y = m[3]
    if y == x:
        return 0, k - 1
    if y[0] != "bin" or y[2] != "add" or x not in (y[3], y[4]):
        return None
    ib = (rec or bounds)(y[4] if y[3] == x else y[3])
    if ib is None or ib[0] < 0 or ib[1] > k - 1:
        return None
    return -ib[1], k - 1 - ib[0]


def _rem_magic(x, m, negated: bool, rec=None):
    """Bounds of x - q d (`negated`: x + q (-d)) for m = q d, d > 0, q = h or h + c, c
    the sign bit of h or x (in [0, 1]), and h = mul.hi(x, M) >> s as the translator
    builds a signed mul.hi (trunc(lshr(sext(x) M, 32)) shifted right arithmetically by s,
    possibly after adding x: the form for M >= 2^31): h = x M' / 2^K - f with f in
    [0, 1), K = 32 + s, M' the effective multiplier, so x - q d = -x e / 2^K + d f - d c,
    e = M' d - 2^K, which bounds it for x's bounds (any i32 value if unknown). No claim
    that q is x / d: only arithmetic on the bounds. Else None."""
    if m[0] != "bin" or m[2] != "mul":
        return None
    q, d = (m[3], m[4]) if E.is_const(m[4]) else (m[4], m[3])
    if not E.is_const(d):
        return None
    d = -d[2] if negated else d[2]
    if d <= 0 or E.width(x) != 32:
        return None
    c = (0, 0)
    if q[0] == "bin" and q[2] == "add":
        for h, t in ((q[3], q[4]), (q[4], q[3])):
            if (
                t[0] == "bin"
                and t[2] == "lshr"
                and E.is_const(t[4], 31)
                and t[3] in (h, x)
            ):
                q, c = h, (0, 1)
                break
    s = 0
    if q[0] == "bin" and q[2] == "ashr" and E.is_const(q[4]):
        q, s = q[3], q[4][2]
    madd = 0
    if q[0] == "bin" and q[2] == "add" and x in (q[3], q[4]):
        q, madd = (q[4] if q[3] == x else q[3]), 1 << 32
    # q = trunc(lshr(mul(sext(x), M), 32), 32)
    if not (q[0] == "trunc" and E.width(q) == 32 and q[2][0] == "bin" and q[2][2] == "lshr"
            and E.is_const(q[2][4], 32)):  # fmt: skip
        return None
    p = q[2][3]
    if p[0] != "bin" or p[2] != "mul":
        return None
    xe, mc = (p[3], p[4]) if E.is_const(p[4]) else (p[4], p[3])
    if (
        not E.is_const(mc)
        or xe != E.ext(x, 64, True)
        or not -(1 << 31) <= mc[2] < 1 << 31
    ):
        return None  # (M a mul.hi.s32 operand: x M does not wrap at 64 bits)
    big = 1 << (32 + s)
    e = (mc[2] + madd) * d - big
    m_eff = mc[2] + madd
    xl, xh = _full(x, rec)
    out = None
    # by the sign of x: with M' > 0, h < 0 iff x < 0, so a sign-bit c is 1 exactly there
    for lo_x, hi_x, cc in ((xl, min(xh, -1), (1, 1)), (max(xl, 0), xh, (0, 0))):
        if lo_x > hi_x:
            continue
        if c == (0, 0) or m_eff <= 0:
            cc = c
        t = [-lo_x * e, -hi_x * e]  # x - q d = t / 2^K + d f - d c, f in [0, 1)
        lo = -((-min(t)) // big) - d * cc[1]  # ceil(min t / 2^K) - d max c
        hi = -((-max(t)) // big) + d - d * cc[0] - 1  # < max t / 2^K + d - d min c
        out = (lo, hi) if out is None else (min(out[0], lo), max(out[1], hi))
    return out


# A counter spin's comparison with its operands swapped, and negated (_ctr_test)
_CTR_SWAP = {"slt": "sgt", "sle": "sge", "sgt": "slt", "sge": "sle",
             "ult": "ugt", "ule": "uge", "ugt": "ult", "uge": "ule"}  # fmt: skip
_CTR_NOT = {"slt": "sge", "sle": "sgt", "sgt": "sle", "sge": "slt",
            "ult": "uge", "ule": "ugt", "ugt": "ule", "uge": "ult"}  # fmt: skip


def _covers(fp, region: str, byte: int) -> bool:
    """A footprint (_footprint: None, any byte; "dyn": any byte of its region) may cover
    the byte of a shared region."""
    if fp is None or (fp and fp[0] == "dyn"):
        return fp is None or fp[1] == region
    return fp != () and fp[0] == region and fp[1] <= byte < fp[2]


_KINDS: dict = {}  # mnemonic -> shared_write's kind


def shared_write(mn: str) -> str | None:
    """The kind of shared-memory write (SHARED_WRITERS) of the mnemonic mn, or None."""
    kind = _KINDS.get(mn, False)
    if kind is False:
        kind = _KINDS[mn] = next(
            (k for p, k in SHARED_WRITERS if re.match(p, mn)), None
        )
    return kind


def access_bytes(opcode: str) -> int | None:
    """Bytes one thread's ld/st/atom/red accesses: the vector width times the element
    size (b128: 16), or None if the opcode names no element type."""
    parts = opcode.split(".")
    vec = next((int(x[1:]) for x in parts if re.fullmatch(r"v\d", x)), 1)
    for x in reversed(parts):
        m = re.fullmatch(r"(?:[bsuf]|bf)(8|16|32|64|128)(x2)?", x)
        if m:
            return vec * int(m[1]) * (2 if m[2] else 1) // 8
    return None


def write_bytes(opcode: str) -> int:
    """access_bytes of a write whose element type the PTX ISA requires (P1-2's st.shared,
    atom/red and st.async/red.async, cluster.async_store), else a ValueError (as mem.py's
    _elem_type)."""
    n = access_bytes(opcode)
    if n is None:
        raise ValueError(f"no element type in {opcode}")
    return n


def _transformed(e) -> bool:
    """e computes with an address beyond adds, subtracts, truncations, zero extensions,
    selects and per-thread tables (which mem.peel follows, or refuses where it is used):
    bit operations or a comparison."""
    r = _TRANSFORMED.get(e)
    if r is None:
        if e[0] == "var" or not E.reserved(e):
            r = False
        elif (
            (e[0] == "bin" and e[2] in ("add", "sub"))
            or e[0] in ("select", "trunc")
            or (
                e[0] == "ext"
                and not e[2]  # cvt.u64.u32 of a shared or param address (tma.py)
            )
        ):
            r = any(map(_transformed, E.children(e)))
        elif e[0] == "table":  # one address per thread (mem.peel takes it apart)
            r = E.reserved(e[2]) or any(map(_transformed, e[3]))
        else:
            r = True
        _TRANSFORMED[e] = r
    return r


def _event_kinds(stmts: list) -> set:
    """The `ev` of every event among KIR statements (nested ones too)."""
    out: set = set()
    for st in stmts:
        if st.get("op") == "event":
            out.add(st.get("ev"))
        for k in ("then", "else", "body"):
            out |= _event_kinds(st.get(k) or [])
    return out


def _exit_values(exits: dict, carried: list, live, values: list) -> None:
    """exits[k]: the value every edge of the loop so far leaves carried[k] at, for a
    register not live at its header (read after the loop only); None once two differ."""
    for k, r in enumerate(carried):
        if r not in live:
            exits[k] = values[k] if exits.get(k, values[k]) is values[k] else None


def _starts(node, block: str) -> bool:
    """A region tree node (regions.py) starts at CFG block `block`."""
    if isinstance(node, R.Block):
        return node.name == block
    if isinstance(node, R.If):
        return node.block == block
    return isinstance(node, (R.Loop, R.Wait, R.Delay, R.Spin)) and node.header == block


def _effects(seq) -> bool:
    """A region sequence may emit (Translator._inert): an event instruction, a wait, a
    loop, a loop edge or an instruction without an op table row, in it or a nested If."""
    for n in seq:
        if isinstance(n, R.If):
            if _effects(n.then) or _effects(n.else_):
                return True
        elif not isinstance(n, R.Block):
            return True  # Loop, Wait, CONTINUE, BREAK
        else:
            for i in n.instrs:
                try:
                    if ops.classify(i)[0] == "event":
                        return True
                except ops.UnknownInstruction:
                    return True
    return False


_TMEM_REGISTERS = ("tcgen05.ld.", "tcgen05.st.", "tcgen05.wait::")  # no P0 event
# Plain global stores to a write-only `unchecked` output
# run under a data predicate as if always taken (Translator.predicated, _write_only_output).
_DATA_PRED_GLOBAL = ("st.global",)
# Float ops whose result is WarpData when every source is
# (Translator._warp_float)
_WARP_FLOAT_OPS = frozenset(("setp", "set", "add", "sub", "mul", "fma", "mad", "min", "max",
                           "neg", "abs", "cvt", "mov", "selp", "rcp", "sqrt", "rsqrt", "ex2",
                           "lg2", "div", "copysign", "testp"))  # fmt: skip


# Register arithmetic no P0 or P1 model reads (opcode roots; Translator._maybe_arms)
_MAYBE_ALU = frozenset((
    "mov", "add", "sub", "mul", "mad", "fma", "div", "rem", "abs", "neg", "min", "max",
    "and", "or", "xor", "not", "cnot", "shl", "shr", "shf", "selp", "slct", "setp", "set",
    "cvt", "ex2", "lg2", "rcp", "sqrt", "rsqrt", "sin", "cos", "tanh", "copysign", "testp",
    "bfe", "bfi", "bfind", "prmt", "popc", "clz", "brev", "lop3", "mul24", "mad24", "sad",
    "dp4a", "dp2a", "bmsk", "szext"))  # fmt: skip


def _maybe_ok(node: R.If) -> bool:
    """Both arms are straight-line code of tcgen05.ld/st/wait and register arithmetic only
    (_MAYBE_ALU), whose P1 effects are the tmem events alone (Translator._maybe_arms)."""
    for arm in (node.then, node.else_):
        for n in arm:
            if not isinstance(n, R.Block):
                return False
            for i in n.instrs:
                if not (i.opcode.split(".")[0] in _MAYBE_ALU
                        or ops.mnemonic(i.opcode).startswith(_TMEM_REGISTERS)):  # fmt: skip
                    return False
    return True


def _maybe_marks(seq) -> dict:
    """id(tcgen05.ld/st) -> "arm" if an unpredicated tcgen05.wait of its kind follows it in
    the straight-line arm `seq`, else True (KIR change 45, Translator._maybe_arms). Lean
    completes an "arm" access at the next wait of its kind in the trace, which is one that
    runs: a predicated wait in the arm is emitted under a KIR `if` on its predicate (one value
    in the role: tmem._role_event; Lean evaluates it), and a predicate on data refuses the
    branch (the arm's trial: DataRoot), so no wait in the trace may skip its execution."""
    ins = [i for n in seq for i in n.instrs]
    out = {}
    for k, i in enumerate(ins):
        mn = ops.mnemonic(i.opcode)
        for kind in ("ld", "st"):
            if mn.startswith(f"tcgen05.{kind}."):
                done = any(x.guard is None and ops.mnemonic(x.opcode).startswith(f"tcgen05.wait::{kind}")
                           for x in ins[k + 1 :])  # fmt: skip
                out[id(i)] = "arm" if done else True
    return out


def _register_only(seq, warp: bool) -> bool:
    """A region sequence that only sets registers (Translator._inert, on data): no loop,
    wait or loop edge, nested Ifs alike; event rows only tcgen05.ld/st/wait (no P0
    event; in P1 an event, which ends the trial); no st.shared (it may zero a tensormap
    staging buffer, tma.py) or ld.shared.b128 (a CLC response, sync.py); a warp
    collective or a .sync.aligned instruction (setmaxnreg is exempt) only
    if `warp`, the branch condition being the same in all lanes of each warp."""
    for n in seq:
        if isinstance(n, R.If):
            if not (_register_only(n.then, warp) and _register_only(n.else_, warp)):
                return False
            continue
        if isinstance(n, R.Delay):
            continue  # registers only (a timed poll's loads: Translator._polled)
        if not isinstance(n, R.Block):
            return False  # Loop, Wait, CONTINUE, BREAK
        for i in n.instrs:
            try:
                cls = ops.classify(i)[0]
            except ops.UnknownInstruction:
                return False
            mn = ops.mnemonic(i.opcode)
            if cls == "event":
                ok = mn.startswith(_TMEM_REGISTERS)
            else:
                ok = (
                    cls != "refuse"
                    and mn != "st.shared"
                    and not (mn == "ld.shared" and i.opcode.endswith(".b128"))
                )
            warpwide = mn.split(".")[0] in ("elect", "shfl", "vote", "redux") or (
                ".aligned" in i.opcode and not mn.startswith("setmaxnreg")
            )
            if not ok or (warpwide and not warp):
                return False
    return True


def _slot_vars(slot) -> tuple:
    """The KIR variables of a slot: a uniform one's, a family's entries."""
    return (slot[1],) if slot[0] == "u" else slot[1]


def _exits(seq) -> bool:
    """seq has a CONTINUE or BREAK of its loop (not of an inner one)."""
    for n in seq:
        if n in (R.CONTINUE, R.BREAK):
            return True
        if isinstance(n, R.If) and (_exits(n.then) or _exits(n.else_)):
            return True
    return False


def _fold(op, xs):
    out = xs[0]
    for x in xs[1:]:
        out = E.bin(op, out, x)
    return out


def _peek_names(p: str) -> tuple:
    """The role variables of flag p (regions._peeks): the mbarrier offset and phase of the
    peek whose result it holds, and its source (1: a peek, 0: a constant) (Translator._peek,
    _peek_flag)."""
    q = p.lstrip("%").replace("%", "_")
    return f"__peek_off_{q}", f"__peek_ph_{q}", f"__peek_src_{q}"


def _ring_step(off):
    """The stage stride of a ring offset `off`: the nested-product coefficient (sync._scale)
    of its one non-constant top-level term (a stage index times the stride), a multiple of
    4 above 4 (a ring of consecutive words has none); else None."""
    from .sync import _scale

    terms = [t for t in _sum_terms(off) if not E.is_const(t)]
    k = _scale(terms[0]) if len(terms) == 1 else None
    return k if k is not None and k > 4 and k % 4 == 0 else None


def _sum_terms(e) -> list:
    """The terms of e's top-level sum (nested adds flattened; a sub of a constant as its
    negation)."""
    if e[0] == "bin" and e[2] == "add":
        return _sum_terms(e[3]) + _sum_terms(e[4])
    if e[0] == "bin" and e[2] == "sub" and E.is_const(e[4]):
        return _sum_terms(e[3]) + [E.const(-e[4][2], E.width(e))]
    return [e]


def _terms_mod(e, step: int):
    """e without its top-level terms whose nested-product coefficient (sync._scale) is a
    multiple of `step` (zero modulo step), as a sum; e itself where none is."""
    from .sync import _scale

    kept, dropped = [], False
    for t in _sum_terms(e):
        k = None if E.is_const(t) else _scale(t)
        if k is not None and k % step == 0:
            dropped = True
        else:
            kept.append(t)
    if not dropped:
        return e
    if not kept:
        return E.const(0, E.width(e))
    out = kept[0]
    for t in kept[1:]:
        out = E.bin("add", out, t)
    return out


def _has_elect(e) -> bool:
    return any(v.startswith("%elect") for v in E.free_vars(e))


def _mentions(e, names: frozenset) -> bool:
    """The expression e (or anything else: no) reads one of the variables `names`."""
    return isinstance(e, tuple) and bool(names) and not names.isdisjoint(E.free_vars(e))


def _lane_elect(e, lane: int, cache: dict):
    """e with %lane := lane and every %elect var := (lane == 0), memoized in `cache`:
    Translator._warp_instances's per-lane substitution (a node's result depends only on
    the vars it holds, so one memo per lane serves every expression)."""

    def go(x):
        r = cache.get(x)
        if r is None:
            if x[0] == "var":
                name = x[2]
                if name == "%lane":
                    r = E.const(lane, 32)
                elif name.startswith("%elect"):
                    r = E.const(int(lane == 0), 1)
                else:
                    r = x
            elif not _lane_dep(x):
                r = x
            else:
                r = E.rebuild(x, [go(c) for c in E.children(x)])
            cache[x] = r
        return r

    return go(e)


_LANE_DEP: dict = {}  # node -> _lane_dep(node)


def _lane_dep(x) -> bool:
    """x reads %lane or an elect symbol (memoized per node: expressions are interned)."""
    r = _LANE_DEP.get(x)
    if r is None:
        r = _LANE_DEP[x] = any(
            v == "%lane" or v.startswith("%elect") for v in E.free_vars(x)
        )
    return r


def _any_elected(var):
    """The mask var without its conjuncts on the elected lane: the threads that may run
    under it, whichever lane elect.sync elects (unspecified)."""
    rest = E.TRUE
    for c in _conjuncts(var):
        if not _has_elect(c):
            rest = E.and1(rest, c)
    return rest


_CC = "%cc"  # the carry flag CC.CF in Translator.env (no PTX register has this name)


def _carries(mn: str) -> bool:
    """mn reads or writes the carry flag (Translator._carry)."""
    return mn.startswith(("addc", "subc", "madc")) or mn.endswith(".cc")


def _bare_elect(c) -> bool:
    """c is an elect symbol or its negation."""
    if E.is_elect(c):
        return True
    return c[0] == "bin" and c[2] == "xor" and E.is_elect(c[3]) and E.is_const(c[4], 1)


LAZY = "lz"  # the name of a lazy let's variable: LAZY and a number (Translator._let)


def _bindable(x) -> bool:
    return not (E.thread_varying(x) or E.reserved(x) or E.has_narrow(x))


def _hoistable(roots: list, names: dict, unlazy: bool = False):
    """(order, shared, arms, count): the non-trivial nodes of `roots`, children first, those
    a `let` may compute ahead of them reached more than once, those evaluated only inside
    select arms, and how often each node is reached. Only a node every evaluation of the roots
    evaluates is hoistable: KIR evaluates a select's arm only when chosen, so the wraps (addr
    marks) and failing loads or divisions of the other arm are dead (lean/KV/Eval.lean), and a
    `let` ahead of the select would make them unconditional (R1: a predicated instruction's or
    a branch's value is such an arm); a node of the arms may be bound by a lazy `let` (KIR
    change 42), which evaluates nothing until a read of its variable, so only where its arm
    is chosen. The arm nodes come right before the select whose arm first reaches them. With
    `unlazy`, a node a lazy `let` binds (its variable named LAZY...) counts as unbound where the
    roots reach it unconditionally, so that a plain `let` (of that variable) binds it there as
    without the lazy `let`."""
    reached: set = set()
    count: dict = {}
    order: list = []
    stack = [(r, False, False) for r in reversed(roots)]
    while stack:
        x, arm, done = stack.pop()
        if done:
            order.append(x)
            continue
        if x[0] in ("const", "var", "pid", "nprog") or x in names and not (
                unlazy and names[x].startswith(LAZY)):  # fmt: skip
            continue
        count[x] = count.get(x, 0) + 1
        if arm or x in reached:
            continue
        reached.add(x)
        stack.append((x, False, True))
        kids = E.children(x)
        if x[0] == "select":
            stack += [
                (kids[2], True, False),
                (kids[1], True, False),
                (kids[0], False, False),
            ]
        else:
            stack += [(c, False, False) for c in reversed(kids)]
    shared = {x for x, n in count.items() if n > 1 and x in reached}
    arms: set = set()
    out: list = []
    for x in order:
        stack2 = (
            [(a, False) for a in reversed(E.children(x)[1:])]
            if x[0] == "select"
            else []
        )
        while stack2:
            y, done = stack2.pop()
            if done:
                out.append(y)
                continue
            if (
                y[0] in ("const", "var", "pid", "nprog")
                or y in names
                or y in reached
                or y in arms
            ):
                continue
            arms.add(y)
            stack2.append((y, True))
            stack2 += [(c, False) for c in reversed(E.children(y))]
        out.append(x)
    for y in out:  # the arm nodes' own parents
        if y in arms:
            for c in E.children(y):
                if c in arms:
                    count[c] = count.get(c, 0) + 1
    return out, shared, arms, count


_CMP = {
    ("eq", True): "eq", ("eq", False): "eq", ("ne", True): "ne", ("ne", False): "ne",
    ("lt", True): "slt", ("le", True): "sle", ("gt", True): "sgt", ("ge", True): "sge",
    ("lt", False): "ult", ("le", False): "ule", ("gt", False): "ugt", ("ge", False): "uge",
    ("lo", False): "ult", ("ls", False): "ule", ("hi", False): "ugt", ("hs", False): "uge",
    ("lo", True): "ult", ("ls", True): "ule", ("hi", True): "ugt", ("hs", True): "uge",
}  # fmt: skip

_TYPE = re.compile(r"([bsu])(8|16|32|64|128)|(pred)")

# float format -> (bits, exponent mask, mantissa mask) (Translator._float_compare)
_FLOAT_FORMATS = {
    "f32": (32, 0x7F800000, 0x007FFFFF),
    "f16": (16, 0x7C00, 0x03FF),
    "bf16": (16, 0x7F80, 0x007F),
}


def _float_cmp(op: str, a, c: int, fmt: tuple, ftz: bool):
    """The predicate `a op c` of two floats of format fmt (_FLOAT_FORMATS) as one on the
    bits of a (an expression; c: constant bits), or None for an op other than eq, ne,
    equ, neu. A NaN is unordered: eq and ne false, equ and neu true; -0 equals +0; with
    `ftz` a subnormal input is zero."""
    w, exp, man = fmt
    if op not in ("eq", "ne", "equ", "neu"):
        return None
    if (c & exp) == exp and c & man:  # c is a NaN: every comparison is unordered
        return E.TRUE if op in ("equ", "neu") else E.FALSE
    k = lambda x: E.const(x, w)  # noqa: E731
    nan = E.and1(E.cmp("eq", E.bin("and", a, k(exp)), k(exp)),
                 E.cmp("ne", E.bin("and", a, k(man)), k(0)))  # fmt: skip
    if ftz and not c & exp:
        c = 0  # (a subnormal constant is flushed too)
    if not c & ~(1 << (w - 1)):  # +-0: a zero (with ftz: or a subnormal) of either sign
        eq = E.cmp("eq", E.bin("and", a, k(exp if ftz else (1 << (w - 1)) - 1)), k(0))
    else:  # (a NaN, and with ftz a subnormal, has other bits than c)
        eq = E.cmp("eq", a, k(c))
    if op == "eq":
        return eq
    if op == "ne":
        return E.and1(E.not1(eq), E.not1(nan))
    if op == "equ":
        return E.not1(E.and1(E.not1(eq), E.not1(nan)))
    return E.not1(eq)


_TYPES: dict = {}  # opcode -> _types(opcode)
_WIDTHS: dict = {}  # register type -> _reg_width(type)


def _types(opcode: str) -> list:
    """The integer types of an opcode, in order: [(kind "b"|"s"|"u", bits)]; .pred is
    ("b", 1). A float type makes the list end in ("f", bits). Memoized (callers only
    read it)."""
    out = _TYPES.get(opcode)
    if out is None:
        out = _TYPES[opcode] = _opcode_types(opcode)
    return out


def _opcode_types(opcode: str) -> list:
    out = []
    for t in opcode.split(".")[1:]:
        m = _TYPE.fullmatch(t)
        if m:
            out.append(("b", 1) if m.group(3) else (m.group(1), int(m.group(2))))
        elif re.fullmatch(r"b?f(16|32|64)(x2)?", t):
            out.append(("f", 32))
    return out


_PACKED: dict = {}  # opcode -> _packed_sign(opcode)


def _packed_sign(opcode: str) -> str:
    """The signedness of an opcode on packed 16-bit pairs (.s16x2 / .u16x2), "s" or
    "u", else "" (memoized)."""
    r = _PACKED.get(opcode)
    if r is None:
        m = re.search(r"\.([su])16x2$", opcode)
        r = _PACKED[opcode] = m.group(1) if m else ""
    return r


def _reg_width(t: str) -> int:
    w = _WIDTHS.get(t)
    if w is None:
        m = None if t == "pred" else re.fullmatch(r"[bsuf](\d+)", t)
        w = _WIDTHS[t] = 1 if t == "pred" else int(m.group(1)) if m else 32
    return w


def _dest_regs(i) -> list:
    op = i.operands[0] if i.operands else None
    if op is None:
        return []
    if op[0] == "pair":
        return [x[1] if x[0] == "reg" else None for x in (op[1], op[2])]
    if op[0] == "reg":
        return [op[1]]
    if op[0] == "vec":
        return [x[1] if x[0] == "reg" else None for x in op[1]]
    return [None]


def _shift_amount(b, w: int):
    """A PTX shift amount (an unsigned 32-bit value; amounts beyond the width shift
    everything out, ISA shl/shr) at width w."""
    if E.width(b) == w:
        return b
    if E.width(b) < w:
        return E.resize(b, w, False)
    big = E.cmp("ugt", b, E.const(w, E.width(b)))
    return E.trunc(E.select(big, E.const(w, E.width(b)), b), w)


def _c32(v: int) -> dict:
    return {"e": "const", "w": 32, "v": v}


def _lowered(e):
    return E.lower_narrow(e) if E.has_narrow(e) else e


def _inline_json(e) -> dict | None:
    """KIR JSON of the thread-uniform expression e with no `let` (every subexpression
    inline), or None where it has none (BarrierUse.count)."""
    try:
        return E.to_json(_lowered(e))
    except E.ExprError:
        return None


def _conjuncts(c) -> list:
    """The conjuncts of a mask: the operands of its `and`s and, by De Morgan, the negated
    operands of a negated `or` with no elect symbol (not(a | b) = not a & not b: LLVM's
    `@p bra` past the body of `if (a && b)`, with p = or.pred(!a, !b)); and `(a | b) == 0`
    as `a == 0` and `b == 0` (LLVM's test of `a == 0 && b == 0` on integers: a CuTe
    scheduler's `cta_rank == 0 and lane == 0`, whose CTA-uniform and lane parts then
    split)."""
    if c[0] == "bin" and c[1] == 1:
        if c[2] == "and":
            return _conjuncts(c[3]) + _conjuncts(c[4])
        x = c[3]
        if (c[2] == "xor" and E.is_const(c[4], 1) and x[0] == "bin" and x[2] == "or"
                and not _has_elect(x)):  # fmt: skip
            return _conjuncts(E.not1(x[3])) + _conjuncts(E.not1(x[4]))
        if (c[2] == "xor" and E.is_const(c[4], 1) and x[0] == "cmp" and x[1] == "ne"
                and E.is_const(x[3], 0) and x[2][0] == "bin" and x[2][2] == "or"):  # fmt: skip
            return _conjuncts(E.cmp("eq", x[2], x[3]))
    if (c[0] == "cmp" and c[1] == "eq" and E.is_const(c[3], 0) and c[2][0] == "bin"
            and c[2][2] == "or" and not _has_elect(c[2])):  # fmt: skip
        w = E.width(c[2])
        return (_conjuncts(E.cmp("eq", c[2][3], E.const(0, w)))
                + _conjuncts(E.cmp("eq", c[2][4], E.const(0, w))))  # fmt: skip
    return [] if E.is_const(c, 1) else [c]


# ------------------------------------------------------------------ vectorizing


def _tensor_safe(e, arm: bool = False) -> bool:
    """e has a TExpr form evaluated on every thread with the same outcome as per thread:
    no table, no thread-varying metadata load or division that may fail, and nothing
    that may fail under a select arm (a TExpr select evaluates both arms)."""
    if not E.unsafe(e) and not _has_table(e):
        return True
    if "%t" not in E.free_vars(e):
        return not arm and not _has_table(e)
    k = e[0]
    if k in ("load", "table") or (
        k == "bin" and e[2] in E.PARTIAL_OPS and "%t" in E.free_vars(e[4])
    ):
        return False
    if k == "select":
        return (
            _tensor_safe(e[2], arm)
            and _tensor_safe(e[3], True)
            and _tensor_safe(e[4], True)
        )
    return all(_tensor_safe(c, arm) for c in E.children(e))


def _t_terms(e, out: dict) -> None:
    """Add to `out` the largest subexpressions of e whose only variable is %t."""
    fv = E.free_vars(e)
    if fv == {"%t"}:
        out[e] = None
    elif "%t" in fv:
        for c in E.children(e):
            _t_terms(c, out)


def _varying_data(e) -> bool:
    """e has a load or table that varies across threads."""
    return any(x[0] in ("load", "table") and E.thread_varying(x) for x in _walk(e))


def _has_table(e) -> bool:
    return any(x[0] == "table" for x in _walk(e))


def _walk(e):
    seen, todo = set(), [e]
    while todo:
        x = todo.pop()
        if x not in seen:
            seen.add(x)
            yield x
            todo += E.children(x)


def _scalar_offsets(off: dict, n: int) -> dict:
    """TExpr of n consecutive element offsets from off (i64)."""
    s = {"t": "splat", "shape": [n], "w": 64, "a": off}
    if n == 1:
        return s
    r = {"t": "range", "shape": [n], "w": 64, "start": 0, "end": n}
    return {"t": "bin", "shape": [n], "w": 64, "o": "add", "a": s, "b": r}


def _antiunify(xs: list):
    """The common pattern of expressions xs: an expression where they agree, ("k", c0,
    d, w) where they are the constants c0 + k*d (k = their index), ("node", x0, [child
    patterns]) where they have the same kind; None if they differ otherwise."""
    x0 = xs[0]
    if all(x is x0 for x in xs):
        return x0
    if all(E.is_const(x) for x in xs) and len({E.width(x) for x in xs}) == 1:
        d = xs[1][2] - x0[2]
        if all(x[2] == x0[2] + i * d for i, x in enumerate(xs)):
            return ("k", x0[2], d, E.width(x0))
        return None
    head = _head(x0)
    if head is None or any(_head(x) != head for x in xs):
        return _antiunify_const_term(xs)
    kids = [E.children(x) for x in xs]
    out = []
    for j in range(len(kids[0])):
        pj = _antiunify([c[j] for c in kids])
        if pj is None:
            return None
        out.append(pj)
    return ("node", x0, out)


def _antiunify_const_term(xs: list):
    """The pattern of xs where some are add(y, c) or or(y, c) with a constant c and the
    others are taken as y + 0 (y | 0): the identity an unrolled offset's first copy
    folded away."""
    for op in ("add", "or"):
        tmpl = next(
            (x for x in xs if x[0] == "bin" and x[2] == op and E.is_const(x[4])), None
        )
        if tmpl is None:
            continue
        parts = [(x[3], x[4]) if x[0] == "bin" and x[2] == op and E.is_const(x[4])
                 else (x, E.const(0, E.width(x))) for x in xs]  # fmt: skip
        py = _antiunify([y for y, _c in parts])
        pc = _antiunify([c for _y, c in parts])
        if py is not None and pc is not None:
            return ("node", tmpl, [py, pc])
    return None


def _head(x):
    """What two expressions of one pattern share besides their children."""
    k = x[0]
    if k == "bin":
        return ("bin", x[1], x[2])
    if k == "cmp":
        return ("cmp", x[1])
    if k in ("select", "trunc"):
        return (k, x[1])
    if k == "ext":
        return ("ext", x[1], x[2])
    return None


_AXES = ("k", "t", "j")
# bulk async-group instructions (P2-1, policy `det`): commit first
_BULK_GROUP = ("cp.async.bulk.commit_group", "cp.async.bulk.wait_group")


def _lift(te: dict, have: tuple, want: tuple, sizes: dict) -> dict:
    """te over the axes `have` broadcast to the axes `want` (a superset, in _AXES order)."""
    cur = [sizes[a] for a in have]
    for pos, a in enumerate(want):
        if a not in have:
            cur = cur[:pos] + [1] + cur[pos:]
            te = {"t": "expand", "shape": list(cur), "w": te["w"], "a": te, "axis": pos}
    for pos, a in enumerate(want):
        if a not in have:
            cur[pos] = sizes[a]
            te = {"t": "bcast", "shape": list(cur), "w": te["w"], "a": te, "axis": pos}
    return te


def _vectorize(tr, pat, sizes: dict, want: tuple) -> dict:  # noqa: C901 (one case per node)
    """TExpr over the axes `want` of a pattern (_antiunify): axis "k" indexes the merged
    instructions, "t" the role's threads (the values of %t). Each node is computed over
    the axes it depends on and broadcast where it meets a node with more (the TTGIR
    frontend's form); a thread-uniform node is a splat."""
    memo: dict = {}

    def scalar(x, axes):
        shape = [sizes[a] for a in axes] or [1]
        if E.is_const(x):
            return {"t": "full", "shape": shape, "w": E.width(x), "v": x[2]}
        return {"t": "splat", "shape": shape, "w": E.width(x), "a": tr.json(x)}

    def materialize(r, axes):
        if r[0] == "s":
            return scalar(r[1], axes)
        return _lift(r[1], r[2], axes, sizes)

    def go(p):
        """("s", expr) for a uniform value, ("t", texpr, axes) for a varying one."""
        key = id(p) if p[0] == "node" else p
        if key in memo:
            return memo[key]
        if p[0] == "k":
            _k, c0, d, w = p
            n = sizes["k"]
            te = {"t": "range", "shape": [n], "w": w, "start": 0, "end": n}
            if d != 1:
                te = {"t": "bin", "shape": [n], "w": w, "o": "mul", "a": te,
                      "b": {"t": "full", "shape": [n], "w": w, "v": d}}  # fmt: skip
            if c0:
                te = {"t": "bin", "shape": [n], "w": w, "o": "add", "a": te,
                      "b": {"t": "full", "shape": [n], "w": w, "v": c0}}  # fmt: skip
            out = ("t", te, ("k",))
        elif p[0] != "node" and "%t" not in E.free_vars(p):
            out = ("s", p)
        elif p[0] == "var":
            lo = 32 * tr.w0
            out = ("t", {"t": "range", "shape": [sizes["t"]], "w": 32, "start": lo,
                         "end": lo + sizes["t"]}, ("t",))  # fmt: skip
        else:
            x, kids = (p[1], [go(c) for c in p[2]]) if p[0] == "node" else (
                p, [go(c) for c in E.children(p)])  # fmt: skip
            axes = tuple(
                a for a in _AXES if any(r[0] == "t" and a in r[2] for r in kids)
            )
            shape = [sizes[a] for a in axes]
            m = [materialize(r, axes) for r in kids]
            k, w = x[0], E.width(x)
            if k == "bin":
                te = {
                    "t": "bin",
                    "shape": shape,
                    "w": w,
                    "o": x[2],
                    "a": m[0],
                    "b": m[1],
                }
            elif k == "cmp":
                te = {
                    "t": "cmp",
                    "shape": shape,
                    "w": 1,
                    "o": x[1],
                    "a": m[0],
                    "b": m[1],
                }
            elif k == "select":
                te = {
                    "t": "select",
                    "shape": shape,
                    "w": w,
                    "c": m[0],
                    "a": m[1],
                    "b": m[2],
                }
            elif k == "ext":
                te = {"t": "ext", "shape": shape, "w": w, "signed": x[2], "a": m[0]}
            elif k == "trunc":
                te = {"t": "trunc", "shape": shape, "w": w, "a": m[0]}
            else:
                raise E.ExprError(f"no tensor form for {k}")
            out = ("t", te, axes)
        memo[key] = out
        return out

    return materialize(go(pat), want)
