# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Region tree of one role of a PTX kernel: what interp.py walks.

    build(cfg, role) -> Tree

The role's own control flow (cfg.Role.succs: the warp-specialize dispatch already
resolved; a block with one successor there is unconditional, whatever its last
instruction says) becomes a tree of

    Block(name, instrs)     straight-line code of a CFG block, its branch dropped
    If(block, branch, then, else_, join)
                            the two successors of `block` up to their immediate post-
                            dominator `join` (CONTINUE: they meet only at the loop's back
                            edge, which follows the If; None: they never meet again inside
                            the enclosing loop iteration or before ret); `then` starts at the
                            branch target, taken when the guard of `branch` (`@p bra` /
                            `@!p bra`) holds
    Loop(header, body, exit, blocks)
                            a natural loop: `body` is one iteration from the header and
                            ends on every path in CONTINUE (a back edge) or BREAK (an edge
                            to `exit`, the one block all exit edges go to, cfg.py's shape
                            rule; several exit edges join there: interp.py's exit flag; a
                            loop that left to several blocks leaves to its exit selector,
                            cfg.lower_loop_exits)
    Delay(header, exit, blocks, loads)
                            a delay loop (_delay; `build(..., delays=True)`, the roles
                            translate.py translates): a natural loop of integer
                            computation in which every register written derives from a
                            timer special register (`%clock`, `%clock64`, `%globaltimer`
                            ...), such as `while clock64() - t0 < d: pass`; no memory
                            access, event or warp collective. interp.py translates it as
                            nothing: the model has no time, the loop has no effect but its
                            registers (Data after it), and it ends once its timer passes
                            the bound (trusted). With `loads`, a timed poll (_poll): it
                            also reads global words with strong loads, ends once its
                            timer passes a deadline, and each load repeats an access of
                            the role before it (interp.py `_polled`)
    Spin(header, exit, blocks, loads, branch)
                            a spin on shared memory (_spin; `delays`, as Delay): a loop
                            of one block (or one and a `bra` back to it) of integer
                            computation and strong loads (`.relaxed`, `.acquire`,
                            `.volatile`) of shared memory at addresses that do not change
                            from one trip to the next, whose exit test derives from those
                            loads: only another thread's write can end it, e.g. CuTe's
                            `while ld.acquire(counter) <= done: pass`. No other memory
                            access, event, warp collective or timer. interp.py translates
                            it as nothing (`run_spin`); its end is assumed, not checked
    Wait(instr, header)     the blocking wait pseudo-instruction (_wait): a loop
                            that is exactly `L: try_wait.parity p, [a], ph(, hint); @!p bra
                            L` or `L: try_wait...; @p bra D; bra L; D:`, or Triton's `L:
                            try_wait p...; selp.u32 r, 1, 0, p; setp.eq.b32 q, r, 0; @q
                            bra L` (_wait_through_flags), its predicate p read nowhere
                            else (frontend/cute/ops_mem.py _wait_loops, on the CFG:
                            try_wait may return false spuriously, so only the whole loop
                            is a blocking wait, ISA mbarrier.test_wait/try_wait). Any
                            other use of try_wait reaches the op table, which refuses it,
                            except a peek (_peeks, `Tree.peeks`)

Structuring: inner loops are collapsed into their headers, so every scope (the role, a
loop body with back edges as CONTINUE and exit edges as BREAK) is a DAG; an If is
followed by its immediate post-dominator in that DAG. A block reached on two paths that
meet only later is emitted on each path, which is exact for acyclic code.

`Tree.live_in[block]`: the registers live on entry of each block of the role (a guarded
definition does not kill); interp.py merges at a join and carries around a loop only
those. `Tree.defs[header]`: the registers a loop's blocks may write.
"""

import re
from dataclasses import dataclass, field
from types import SimpleNamespace

from . import cfg as C, ops, parse

EXIT, CONTINUE, BREAK = "<exit>", "<continue>", "<break>"
WAIT = "mbarrier.try_wait.parity.shared"


@dataclass
class Block:
    name: str
    instrs: list


@dataclass
class If:
    block: str
    branch: parse.Instr  # `@p bra target`
    then: list
    else_: list
    join: str | None


@dataclass
class Loop:
    header: str
    body: list
    exit: str
    blocks: frozenset


@dataclass
class Delay:
    header: str
    exit: str
    blocks: frozenset
    loads: tuple = ()  # a timed poll's loads (_poll)


@dataclass
class Spin:
    header: str
    exit: str
    blocks: frozenset
    loads: tuple  # its strong ld.shared instructions
    branch: parse.Instr  # the header's last instruction, `@p bra`: its exit test


@dataclass
class Wait:
    instr: parse.Instr  # mbarrier.try_wait.parity p, [addr], parity(, hint)
    header: str


@dataclass
class GSpin:
    """A spin wait on global memory (policy gsync, gsev.py): the natural loop at `header`
    that the census classifies as a wait (`site`), exiting to `exit`; translated as gwait
    events instead of a loop."""

    header: str
    exit: str
    site: dict
    blocks: frozenset


@dataclass
class Tree:
    body: list
    live_in: dict  # block -> frozenset of registers
    defs: dict  # loop header -> frozenset of registers its blocks may write
    # Peeks and their flags (_peeks): id(peek try_wait) -> (its predicate, its group),
    # id(flag move) -> (destination, source flag), id(constant writer of a flag) -> the
    # flag, the header of each Wait a branch skips -> (the branch's flag, its group, the
    # group's peek lines)
    peeks: dict = field(default_factory=dict)
    peek_moves: dict = field(default_factory=dict)
    peek_consts: dict = field(default_factory=dict)
    peek_waits: dict = field(default_factory=dict)


class RegionError(Exception):
    """Control flow the region builder cannot structure: refuse the role."""


def build(cfg, role, spins=None, delays=False):
    """The region tree of `role` (a cfg.Role) of the shape-checked `cfg`; `spins` (policy
    gsync): census wait sites by their loop header's first PTX line, whose loops are GSpin;
    `delays`: delay loops are Delay."""
    g = _Graph(cfg, role)
    g.spins = spins or {}
    g.delays = delays
    body = _Scope(g, None).seq(role.entry, EXIT)
    defs = {
        h: frozenset(r for b in blk for r in g.writes(b)) for h, blk in g.loops.items()
    }
    live = _liveness(g)
    return Tree(body, live, defs, *_peeks(g, live))


def _peeks(g, live) -> tuple:
    """The role's peeks: a `try_wait.parity p, [a], ph` (acquire, the default semantics)
    outside a wait loop, as CUTLASS's consumer_try_wait / producer_try_acquire emit. Its result flows only through flags: p, and the registers
    an unguarded `mov.pred d, f` or `not.pred d, f` of a flag f writes, each holding "the
    peek succeeded" or its negation on every path (its polarity); every other writer of a
    flag sets a constant (`mov.pred d, imm`, or a move of a register that only such movs
    write). A flag is read only by those moves and by branches `@f bra T` / `@!f bra T`
    taken exactly when the peek succeeded, each the last instruction of its block, whose
    fall-through runs register computation only (op table class value, through blocks of
    one successor; no register it writes is live at T) into the header of a Wait whose exit
    is T (through empty blocks): the peek decides only whether that wait, and the
    computation of its operands, runs. A peek that succeeded saw the phase complete, so the
    wait it skips would return at once if it waits on the same mbarrier and phase:
    interp.py translates the peek as failing (p false); role variables follow, per flag,
    the mbarrier and phase of the peek whose result it holds, or that it holds a constant,
    and at each such wait a KIR assume (evaluated per input) states that the flag of its
    branch holds a constant or the result of a peek of the wait's mbarrier and phase.
    Anything else stays refused (the op table). Returns ({id(try_wait): (p, group)},
    {id(move): (d, f)}, {id(constant writer): d}, {Wait header: (the branch's flag,
    group, the group's peek lines)}), a group named by its least peek predicate."""
    waits = {}
    for h in g.loops:
        try:
            w = _wait(g, h)
        except RegionError:
            w = None
        if w is not None:
            waits[h] = w
    in_loop = {id(w.instr) for w in waits.values()}
    where: dict = {}  # id(instr) -> the role's blocks holding it (node splitting: copies)
    tws = {}
    for b in g.succ:
        for i in g.instrs(b):
            where.setdefault(id(i), []).append(b)
            if (ops.mnemonic(i.opcode) == WAIT and i.guard is None
                    and id(i) not in in_loop and i.operands
                    and i.operands[0][0] == "reg"):  # fmt: skip
                tws[id(i)] = i
    if not tws:
        return {}, {}, {}, {}
    defs: dict = {}
    for i in g.fn.instructions():
        for r in dests(i):
            defs.setdefault(r, []).append(i)
    pol, parent, bad = _flags(g, tws)
    groups: dict = {}
    for f in pol:
        groups.setdefault(_root(parent, f), set()).add(f)
    peeks, moves, consts, peek_waits = {}, {}, {}, {}
    for flags in groups.values():
        got = None if flags & bad else _flag_group(g, flags, pol, defs, tws, where,
                                                   waits, live)  # fmt: skip
        if got is None or any(h in peek_waits for h, _f in got[3]):
            continue
        peek, move, const, skipped = got
        if len(dict(skipped)) != len(set(skipped)):
            continue  # a wait skipped by branches on two flags
        name = min(i.operands[0][1] for i in peek)
        lines = tuple(sorted({i.line for i in peek}))
        for i in peek:
            peeks[id(i)] = (i.operands[0][1], name)
        for i, d, f in move:
            moves[id(i)] = (d, f)
        for i, d in const:
            consts[id(i)] = d
        for h, f in skipped:
            peek_waits[h] = (f, name, lines)
    return peeks, moves, consts, peek_waits


def _flags(g, tws) -> tuple:
    """The flags of the peeks tws (_peeks): {flag: polarity} (True: holds "the peek
    succeeded"), the union-find parents that join flags one moves into another, and the
    flags reached with both polarities."""
    pol, parent, bad, todo = {}, {}, set(), []
    for i in tws.values():
        p = i.operands[0][1]
        if p not in pol:
            pol[p], parent[p] = True, p
            todo.append(p)
    while todo:
        f = todo.pop()
        for j in g.readers(f):
            mv = _flag_move(j)
            if mv is None or mv[1] != f:
                continue
            d, s = mv[0], pol[f] != mv[2]
            if d not in pol:
                pol[d], parent[d] = s, d
                todo.append(d)
            elif pol[d] != s:
                bad.add(d)
            parent[_root(parent, d)] = _root(parent, f)
    return pol, parent, bad


def _root(parent: dict, x: str) -> str:
    while parent[x] != x:
        x = parent[x]
    return x


def _flag_group(g, flags, pol, defs, tws, where, waits, live):
    """(the peek try_waits, the flag moves (instr, d, f), the constant writers (instr, d),
    the (header, flag) of each Wait a branch skips) of one group of flags (_peeks), else
    None."""
    peek, move, const = [], [], []
    for f in sorted(flags):
        for w in defs.get(f, ()):
            mv = _flag_move(w)
            if id(w) in tws:
                peek.append(w)
            elif mv is not None and mv[1] in flags:  # polarities agree (_flags)
                move.append((w, f, mv[1]))
            elif _const_mov(w) or (mv is not None and defs.get(mv[1])
                                   and all(map(_const_mov, defs[mv[1]]))):  # fmt: skip
                const.append((w, f))
            else:
                return None
    skipped = []
    for f in sorted(flags):
        for r in g.readers(f):
            mv = _flag_move(r)
            if mv is not None and mv[0] in flags:
                continue
            if (r.base != "bra" or r.guard is None or r.guard[0] != f
                    or pol[f] == r.guard[1] or id(r) not in where):  # fmt: skip
                return None
            for b in where[id(r)]:
                h = _skipped_wait(g, b, r, waits, live)
                if h is None:
                    return None
                skipped.append((h, f))
    return (peek, move, const, skipped) if peek and skipped else None


def _flag_move(i):
    """(destination, source, negates) of an unguarded move of a flag (_peeks, the wait
    loops of _wait_through_flags): `mov.pred d, s`, `not.pred d, s`, `selp.{b,u,s}32 d, 1,
    0, s` (0, 1: negated) and `setp.{ne,eq}.{b,u,s}32 d, s, 0` (eq: negated), s a
    register; else None."""
    ops_ = i.operands
    if i.guard is not None or not ops_ or ops_[0][0] != "reg":
        return None
    if i.opcode in ("mov.pred", "not.pred") and len(ops_) == 2 and ops_[1][0] == "reg":
        return ops_[0][1], ops_[1][1], i.opcode == "not.pred"
    if (
        re.fullmatch(r"selp\.[bsu]32", i.opcode)
        and len(ops_) == 4
        and ops_[3][0] == "reg"
    ):
        consts = (ops_[1], ops_[2])
        if consts in ((("imm", 1), ("imm", 0)), (("imm", 0), ("imm", 1))):
            return ops_[0][1], ops_[3][1], consts[0] == ("imm", 0)
    m = re.fullmatch(r"setp\.(ne|eq)\.[bsu]32", i.opcode)
    if m and len(ops_) == 3 and ops_[1][0] == "reg" and ops_[2] == ("imm", 0):
        return ops_[0][1], ops_[1][1], m.group(1) == "eq"
    return None


def _const_mov(i) -> bool:
    """`mov.pred p, <immediate>` (unguarded)."""
    return (
        i.base == "mov"
        and i.guard is None
        and len(i.operands) == 2
        and i.operands[1][0] == "imm"
    )


def _skipped_wait(g, b, r, waits, live):
    """The header of the Wait that branch r, the last instruction of block b, skips: b's
    fall-through runs register computation only (op table class value, through blocks of
    one successor) into the Wait's header, whose exit leads to r's target T through empty
    blocks, and no register that computation writes is live at T; else None (_peeks)."""
    if g.instrs(b)[-1] is not r or len(g.succ[b]) != 2:
        return None
    target, x = g.succ[b]  # (the branch's target block, the fall-through block)
    wrote, seen = set(), set()
    while x not in waits:
        if (
            x in seen
            or len(g.succ.get(x, ())) != 1
            or not all(map(C._pure, g.instrs(x)))
        ):
            return None
        seen.add(x)
        wrote |= g.writes(x)
        x = g.succ[x][0]
    end = g.exit.get(x)
    while end is not None and end != target and end not in seen:
        seen.add(end)
        if g.instrs(end) or len(g.succ.get(end, ())) != 1:
            return None
        end = g.succ[end][0]
    if end != target or wrote & live.get(target, frozenset()):
        return None
    return x


class _Graph:
    """The role's blocks, successors, dominators and natural loops."""

    def __init__(self, cfg, role):
        self.cfg, self.fn = cfg, cfg.fn
        self._readers = None  # register -> the instructions reading it (readers)
        succ = {b: tuple(dict.fromkeys(s)) for b, s in role.succs.items()}
        self.entry = role.entry
        rpo = C._rpo(self.fn, self.entry, succ)
        self.succ = {b: succ[b] for b in rpo}
        preds = {b: [] for b in rpo}
        for b in rpo:
            for s in self.succ[b]:
                preds[s].append(b)
        nodes = {b: SimpleNamespace(preds=preds[b]) for b in rpo}
        idom = C._idom(nodes, rpo)
        index = {b: i for i, b in enumerate(rpo)}

        def dominates(a, b):
            while b != a:
                if b == self.entry:
                    return False
                b = idom[b]
            return True

        loops = {}
        for b in rpo:
            for s in self.succ[b]:
                if index[s] <= index[b]:
                    if not dominates(s, b):
                        raise RegionError(
                            f"{self.fn.name}: irreducible flow at {cfg.where(b)}"
                        )
                    loops.setdefault(s, set()).update(C._natural_loop(nodes, s, b))
        self.loops = {h: frozenset(b) for h, b in loops.items()}
        self.exit = {}
        for h, blk in self.loops.items():
            outs = {s for u in blk for s in self.succ[u] if s not in blk}
            if len(outs) != 1:
                raise RegionError(
                    f"{self.fn.name}: the loop at {cfg.where(h)} exits to "
                    f"{sorted(outs) or 'nothing'}; only exits to one block are supported"
                )
            self.exit[h] = outs.pop()

    def readers(self, reg) -> list:
        """The function's instructions that read reg (reads_of), in program order; one
        scan of the function for every wait loop of the role."""
        if self._readers is None:
            self._readers = {}
            for i in self.fn.instructions():
                for r in reads_of(i):
                    self._readers.setdefault(r, []).append(i)
        return self._readers.get(reg, [])

    def instrs(self, b):
        return self.cfg.blocks[b].instrs

    def writes(self, b):
        return {r for i in self.instrs(b) for r in dests(i)}


class _Scope:
    """Structuring of one scope: the role (loop None) or one loop's body."""

    def __init__(self, g, loop):
        self.g, self.loop = g, loop
        self.order = self._postorder(loop if loop is not None else g.entry)
        self.ipdom = self._ipdoms()

    def succ(self, n):
        g = self.g
        if n in (CONTINUE, BREAK):
            return (EXIT,)
        if n == EXIT:
            return ()
        if n in g.loops and n != self.loop:  # an inner loop, collapsed into its header
            return (self._map(g.exit[n]),)
        return tuple(dict.fromkeys(self._map(s) for s in g.succ[n])) or (EXIT,)

    def _map(self, s):
        if self.loop is None:
            return s
        if s == self.loop:
            return CONTINUE
        return s if s in self.g.loops[self.loop] else BREAK

    def _postorder(self, entry):
        order, seen, stack = [], {entry}, [(entry, iter(self.succ(entry)))]
        while stack:
            n, it = stack[-1]
            for s in it:
                if s not in seen:
                    seen.add(s)
                    stack.append((s, iter(self.succ(s))))
                    break
            else:
                stack.pop()
                order.append(n)
        return order

    def _ipdoms(self):
        """Immediate post-dominators in the scope DAG: in postorder every node comes
        after its successors, so after its post-dominators (EXIT, the only sink, first)."""
        index = {n: i for i, n in enumerate(self.order)}
        ipdom = {EXIT: EXIT}

        def meet(a, b):
            while a != b:
                if index[a] > index[b]:
                    a = ipdom[a]
                else:
                    b = ipdom[b]
            return a

        for n in self.order:
            if n == EXIT:
                continue
            ss = self.succ(n)
            p = ss[0]
            for s in ss[1:]:
                p = meet(p, s)
            ipdom[n] = p
        return ipdom

    def seq(self, n, stop):
        g, out = self.g, []
        while n not in (stop, EXIT):
            if n in (CONTINUE, BREAK):
                out.append(n)
                break
            if n in g.loops and n != self.loop:
                out.append(self._loop_node(n))
                n = self._map(g.exit[n])
                continue
            instrs = g.instrs(n)
            last = instrs[-1] if instrs else None
            ends = last is not None and last.base in ("bra", "brx", "ret", "exit")
            out.append(Block(n, instrs[:-1] if ends else list(instrs)))
            ss = self.succ(n)
            if len(ss) == 1:
                n = ss[0]
                continue
            if len(ss) != 2 or last is None or last.base != "bra" or last.guard is None:
                raise RegionError(
                    f"{g.fn.name}: {g.cfg.where(n)} has successors {ss} in its role"
                )
            j = self.ipdom[n]
            then, else_ = (self.seq(s, j) for s in ss)
            out.append(If(n, last, then, else_, None if j == EXIT else j))
            n = j
        return out

    def _loop_node(self, h):
        g = self.g
        wait = _wait(g, h)
        if wait is not None:
            return wait
        ins = g.instrs(h)
        site = g.spins.get(ins[0].line) if ins and g.spins else None
        if site is not None:
            if g.exit[h].startswith("$__lx"):  # (cfg.lower_loop_exits: its index unset)
                raise RegionError(f"{g.fn.name}: the spin wait at {g.cfg.where(h)} leaves "
                                  "to several blocks; not modeled")  # fmt: skip
            return GSpin(h, g.exit[h], site, g.loops[h])
        if g.delays and _delay(g, h):
            return Delay(h, g.exit[h], g.loops[h])
        loads = _poll(g, h) if g.delays else None
        if loads:
            return Delay(h, g.exit[h], g.loops[h], tuple(loads))
        spin = _spin(g, h) if g.delays else None
        if spin is not None:
            return spin
        return Loop(h, _Scope(g, h).seq(h, EXIT), g.exit[h], g.loops[h])


TIMERS = ("%clock", "%clock_hi", "%clock64", "%globaltimer", "%globaltimer_lo",
          "%globaltimer_hi")  # fmt: skip
_COLLECTIVES = ("elect", "shfl", "vote", "redux")


def _delay(g, h) -> bool:
    """The loop at h is a delay loop: it reads a timer, every instruction is a branch,
    `nanosleep` or an integer value row (no warp collective), and every register it
    writes derives from a timer read in it, so nothing but the time changes from one trip
    to the next and its exits are decided by the time alone."""
    instrs = [i for b in g.loops[h] for i in g.instrs(b)]
    timed, timer = set(), False
    for i in instrs:
        if i.base == "bra":
            continue
        try:
            cls = ops.classify(i)[0]
        except ops.UnknownInstruction:
            return False
        mn = ops.mnemonic(i.opcode)
        if mn == "nanosleep":
            continue
        if cls != "value" or mn.split(".")[0] in _COLLECTIVES:
            return False
        timer = timer or any(op[0] == "sreg" and op[1] in TIMERS for op in i.operands)
    changed = True
    while changed:  # the registers that derive from a timer read in the loop
        changed = False
        for i in instrs:
            ds = dests(i)
            if i.base == "bra" or not ds or set(ds) <= timed:
                continue
            if (
                any(op[0] == "sreg" and op[1] in TIMERS for op in i.operands)
                or (reads_of(i) - set(ds)) & timed
            ):
                timed.update(ds)
                changed = True
    written = {r for i in instrs for r in dests(i)}
    guards = {i.guard[0] for i in instrs if i.base == "bra" and i.guard is not None}
    return timer and bool(guards) and (written | guards) <= timed


_STRONG = frozenset(("relaxed", "acquire", "volatile"))


def _poll(g, h):
    """The loads of the loop at h if it is a timed poll, else None: Triton's `while (seen <
    target) & (timer() < deadline): seen = atomic_add(cnt, 0)`, the add of 0 compiled to a
    relaxed load. Besides what a delay loop holds (_delay) it reads global memory with
    strong loads (`.relaxed`, `.acquire`, `.volatile`) at addresses it does not compute and
    broadcasts what they read in the warp (`shfl`, `vote`); every register it writes derives
    from a timer read in it, such a load or a constant (with registers it does not write);
    and it ends once the timer passes a deadline it does not compute: its one exit edge
    leaves the block that ends every trip (the loop's one back edge) at `@!p bra` with p =
    t & x or t, or at `@p bra` with p = t' | x or t', where t is a timer read in the loop
    `setp.lt` the deadline and t' one `setp.ge`/`setp.gt` it."""
    blk = g.loops[h]
    instrs = [i for b in blk for i in g.instrs(b)]
    written = {r for i in instrs for r in dests(i)}
    loads, timer = [], False
    for i in instrs:
        if i.base == "bra":
            continue
        try:
            cls = ops.classify(i)[0]
        except ops.UnknownInstruction:
            return None
        mn = ops.mnemonic(i.opcode)
        if mn == "nanosleep":
            continue
        if mn == "ld.global" and _STRONG & set(i.opcode.split(".")):
            op = i.operands[1]
            if op[0] != "mem" or op[1][0] != "reg" or op[1][1] in written:
                return None
            loads.append(i)
            continue
        if cls != "value" or mn.split(".")[0] in ("elect", "redux"):
            return None
        timer = timer or any(op[0] == "sreg" and op[1] in TIMERS for op in i.operands)
    if not (timer and loads and _derived(instrs, written, loads)):
        return None
    return loads if _ends_by_time(g, h, blk, instrs, written) else None


def _derived(instrs, written, loads) -> bool:
    """Every register the loop writes derives from a timer read in it, one of its loads,
    or a constant (other inputs: registers it does not write) (_poll)."""
    ok: set = set()
    changed = True
    while changed:
        changed = False
        for i in instrs:
            ds = set(dests(i))
            if i.base == "bra" or not ds or ds <= ok:
                continue
            src = (reads_of(i) - ds) | ({i.guard[0]} if i.guard is not None else set())
            if (
                i in loads
                or any(op[0] == "sreg" and op[1] in TIMERS for op in i.operands)
                or all(r in ok or r not in written for r in src)
            ):
                ok |= ds
                changed = True
    return written <= ok


def _ends_by_time(g, h, blk, instrs, written) -> bool:
    """The loop's one exit edge is taken once its timer passes a deadline (_poll)."""
    outs = [(u, s) for u in blk for s in g.succ[u] if s not in blk]
    backs = [u for u in blk if h in g.succ[u]]
    if len(outs) != 1 or backs != [outs[0][0]]:
        return False
    u, out = outs[0]
    br = g.instrs(u)[-1] if g.instrs(u) else None
    if br is None or br.base != "bra" or br.guard is None or br.operands[0][1] != out:
        return False
    defs = {r: i for i in instrs for r in dests(i)}
    timers = {r for r, i in defs.items()
              if i.base == "mov" and i.operands[1][0] == "sreg" and i.operands[1][1] in TIMERS}  # fmt: skip

    def cmp(
        p, past: bool
    ) -> bool:  # p: the timer compared with a deadline, true once past
        i = defs.get(p)
        if i is None or i.base != "setp" or len(i.operands) != 3:
            return False
        o = i.opcode.split(".")[1]
        a, b = (x[1] if x[0] == "reg" else None for x in i.operands[1:])
        if a in timers and b is not None and b not in written:
            return o in (("ge", "gt") if past else ("lt", "le"))
        if b in timers and a is not None and a not in written:
            return o in (("lt", "le") if past else ("gt", "ge"))
        return False

    p, neg = br.guard
    i = defs.get(p)
    join, arms = (
        (i.base, [x[1] for x in i.operands[1:] if x[0] == "reg"]) if i else ("", [])
    )
    if neg:  # exits once p is false: p = t & x, t false once past
        return cmp(p, False) or (join == "and" and any(cmp(q, False) for q in arms))
    return cmp(p, True) or (join == "or" and any(cmp(q, True) for q in arms))


def _spin(g, h):
    """Spin(...) if the loop at h is a spin on shared memory, else None: its shape is one
    block, or one and a block of just `bra h` (_spin_branch); its other instructions are
    `nanosleep`, integer value rows and strong loads of shared memory (_spin_loads), each at
    an address the same on every trip (_fixed_at); and the branch's predicate derives from
    those loads (an exit that does not is no data: such a loop translates as any other)."""
    br = _spin_branch(g, h)
    body = g.instrs(h)[:-1]
    loads = _spin_loads(body) if br is not None else None
    if not loads or not all(_fixed_at(body, i) for i in loads):
        return None
    dep = {r for i in loads for r in dests(i)}  # what derives from the loads
    changed = True
    while changed:
        changed = False
        for i in body:
            if reads_of(i) & dep and not set(dests(i)) <= dep:
                dep.update(dests(i))
                changed = True
    if br.guard[0] not in dep:
        return None
    return Spin(h, g.exit[h], g.loops[h], tuple(loads), br)


def _spin_branch(g, h):
    """The `@p bra` that ends the header of the loop at h if the loop is `L: ...; @p bra L`
    or `L: ...; @p bra D; bra L; D:`, else None (_spin)."""
    blk, ins, ex = g.loops[h], g.instrs(h), g.exit[h]
    br = ins[-1] if ins else None
    if br is None or br.base != "bra" or br.guard is None or br.operands[0][0] != "sym":
        return None
    target = br.operands[0][1]
    if blk == {h}:
        return br if target == h and g.succ[h] == (h, ex) else None
    if len(blk) != 2:
        return None
    (m,) = blk - {h}
    tail = g.instrs(m)
    ok = (target == ex and g.succ[h] == (ex, m) and g.succ[m] == (h,) and len(tail) == 1
          and tail[0].base == "bra" and tail[0].guard is None)  # fmt: skip
    return br if ok else None


def _spin_loads(body: list):
    """The loads of a spin's body if it holds only `nanosleep`, integer value rows (no warp
    collective, no timer or performance counter) and unguarded scalar strong loads of
    shared memory (`ld{.relaxed,.acquire,.volatile}...shared{::cta}`), else None (_spin)."""
    loads = []
    for i in body:
        try:
            cls = ops.classify(i)[0]
        except ops.UnknownInstruction:
            return None
        mn = ops.mnemonic(i.opcode)
        if mn == "ld.shared":
            if not ops.strong(i.opcode) or i.guard is not None or len(dests(i)) != 1:
                return None
            loads.append(i)
        elif mn != "nanosleep" and (
            cls != "value" or mn.split(".")[0] in _COLLECTIVES
            or any(op[0] == "sreg" and _ticks(op[1]) for op in i.operands)
        ):  # fmt: skip
            return None
    return loads


def _ticks(sreg: str) -> bool:
    """A special register whose value changes while a thread runs: a timer or a
    performance-monitoring counter (ISA: Special Registers)."""
    return sreg in TIMERS or re.fullmatch(r"%pm\d+(_64)?", sreg) is not None


def _fixed_at(body: list, load) -> bool:
    """The address of `load`, an instruction of the straight-line loop body `body` (its
    trips run it in order), is the same on every trip: a symbol or immediate base, or a
    register that holds one value there on every trip: one the loop never writes, or one
    an unguarded value instruction before `load` wrote from such registers alone (a
    register the trip writes only after `load` still holds the previous trip's value, or on
    the first trip the one from before the loop)."""
    base = load.operands[1][1] if load.operands[1][0] == "mem" else None
    if base is None or base[0] != "reg":
        return base is not None
    fixed = {r for i in body for r in reads_of(i)} - {r for i in body for r in dests(i)}
    for i in body:
        if i is load:
            return base[1] in fixed
        same = i.guard is None and i.base != "ld" and reads_of(i) <= fixed
        fixed = fixed | set(dests(i)) if same else fixed - set(dests(i))
    return False


def _wait(g, h):
    """Wait(instr) if the loop at h is a blocking wait loop, else None."""
    blk, instrs = g.loops[h], g.instrs(h)
    if len(instrs) == 4 and blk == {h}:
        return _wait_through_flags(g, h, instrs)
    if len(instrs) != 2 or ops.mnemonic(instrs[0].opcode) != WAIT:
        return None
    tw, br = instrs
    pred = tw.operands[0]
    if tw.guard is not None or pred[0] != "reg":
        return None
    if br.base != "bra" or br.guard is None or br.guard[0] != pred[1]:
        return None
    target = br.operands[0][1]
    if blk == {h} and br.guard[1] and target == h:  # L: try_wait; @!p bra L
        pass
    elif len(blk) == 2 and not br.guard[1] and target == g.exit[h]:
        (m,) = blk - {h}  # L: try_wait; @p bra D; bra L; D:
        back = g.instrs(m)
        if not (
            len(back) == 1
            and back[0].base == "bra"
            and back[0].guard is None
            and g.succ[m] == (h,)
            and g.succ[h] == (target, m)
        ):
            return None
    else:
        return None
    reads = [
        i for i in g.readers(pred[1]) if i is not br and not _killed(g, i, pred[1])
    ]
    if reads:
        raise RegionError(
            f"{g.fn.name}: the result of the try_wait at line {tw.line} is read at line "
            f"{reads[0].line} (only the blocking wait loop is supported)"
        )
    return Wait(tw, h)


def _wait_through_flags(g, h, instrs):
    """Wait(instr) for the loop `L: try_wait.parity p, [a], ph; selp.u32 r, 1, 0, p;
    setp.eq.b32 q, r, 0; @q bra L` (Triton's form: the predicate through an integer, any
    polarity of the moves, _flag_move) whose branch is taken exactly when the try_wait
    returned false, p, r and q read nowhere else; else None."""
    tw, s, c, br = instrs
    if (
        ops.mnemonic(tw.opcode) != WAIT
        or tw.guard is not None
        or tw.operands[0][0] != "reg"
    ):
        return None
    p = tw.operands[0][1]
    m1, m2 = _flag_move(s), _flag_move(c)
    if m1 is None or m2 is None or m1[1] != p or m2[1] != m1[0]:
        return None
    if br.base != "bra" or br.guard is None or br.guard[0] != m2[0]:
        return None
    # the branch reads q = p, negated by each negating move and by `@!q`
    if br.operands[0][1] != h or not (m1[2] ^ m2[2] ^ br.guard[1]):
        return None
    for reg, user in ((p, s), (m1[0], c), (m2[0], br)):
        if any(i is not user and not _killed(g, i, reg) for i in g.readers(reg)):
            return None
    return Wait(tw, h)


def _killed(g, i, reg) -> bool:
    """An instruction of i's basic block before i writes reg, so no other definition
    of reg reaches i (e.g. two wait loops of one inline-asm block on one predicate
    register: `W0: try_wait c0, [a0]; @!c0 bra W0; W1: try_wait c0, [a1]; @!c0 bra W1`)."""
    pos = getattr(g, "_pos", None)
    if pos is None:
        pos = g._pos = {}
        for b, blk in g.cfg.blocks.items():
            for k, x in enumerate(blk.instrs):
                pos[id(x)] = (b, k)
    at = pos.get(id(i))
    if at is None:
        return False
    b, k = at
    return any(reg in dests(x) for x in g.cfg.blocks[b].instrs[:k])


# --------------------------------------------------------------------- registers


def dests(i):
    """Registers instruction i writes: the registers of its first operand (cfg.py's
    rule: a store, barrier or branch writes none)."""
    return C._dests(i)


def reads_of(i):
    """Registers instruction i reads: every register operand but the ones it writes,
    its guard, and address bases; a guarded instruction also reads what it writes (the
    old value survives where the guard is false). A frozenset, memoized in a
    parse.Instr's `memo`."""
    memo = getattr(i, "memo", None)
    r = None if memo is None else memo.get("reads")
    if r is None:
        r = frozenset(_reads(i))
        if memo is not None:
            memo["reads"] = r
    return r


def _reads(i) -> set:
    out = set()
    ds = set(dests(i))

    def visit(op, top):
        kind = op[0]
        if kind == "reg":
            if not top or op[1] not in ds:
                out.add(op[1])
        elif kind in ("vec", "list"):
            for x in op[1]:
                visit(x, top)
        elif kind == "pair":
            visit(op[1], top)
            visit(op[2], top)
        elif kind == "not":
            visit(op[1], False)
        elif kind == "mem":
            visit(op[1], False)
            if op[3] is not None:
                visit(op[3], False)

    for k, op in enumerate(i.operands):
        visit(op, k == 0)
    if i.guard is not None:
        out.add(i.guard[0])
        out |= ds
    return out


def _liveness(g):
    """Registers live on entry of each block (backward dataflow to a fixed point)."""
    use, kill = {}, {}
    for b in g.succ:
        u, k = set(), set()
        for i in g.instrs(b):
            u |= reads_of(i) - k
            if i.guard is None:
                k |= set(dests(i))
        use[b], kill[b] = u, k
    live = {b: set(use[b]) for b in g.succ}
    changed = True
    while changed:
        changed = False
        for b in reversed(list(g.succ)):
            out = set().union(*(live[s] for s in g.succ[b]))
            new = use[b] | (out - kill[b])
            if new != live[b]:
                live[b], changed = new, True
    return {b: frozenset(v) for b, v in live.items()}
