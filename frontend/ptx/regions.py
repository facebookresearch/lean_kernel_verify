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
    Wait(instr, header)     the blocking wait pseudo-instruction (_wait): a loop
                            that is exactly `L: try_wait.parity p, [a], ph(, hint); @!p bra
                            L` or `L: try_wait...; @p bra D; bra L; D:`, its predicate p
                            read nowhere else (frontend/cute/ops_mem.py _wait_loops, on the
                            CFG: try_wait may return false spuriously, so only the whole
                            loop is a blocking wait, ISA mbarrier.test_wait/try_wait). Any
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
    # id(peek try_wait) -> its predicate register, and the header
    # of each Wait a peek's branch skips -> (that predicate, the peeks' lines) (_peeks)
    peeks: dict = field(default_factory=dict)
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
    return Tree(body, _liveness(g), defs, *_peeks(g))


def _peeks(g) -> tuple:
    """The role's peeks: a `try_wait.parity p, [a], ph` (acquire,
    the default semantics) outside a wait loop, as CUTLASS's consumer_try_wait /
    producer_try_acquire emit, whose predicate p every other writer sets to a constant
    or by another such peek, and which only `@p bra T` branches read, each the last
    instruction of a block whose fall-through is the header of a Wait whose exit is T
    (through empty blocks): p decides only whether that wait runs. A peek that succeeds
    saw the phase complete, so the wait it skips would return at once if it waits on the
    same mbarrier and phase: interp.py translates the peek as failing (p false) and
    assumes at each such wait (a KIR assume, evaluated per input) that it waits on the
    last peek's mbarrier and phase. Anything else stays refused (the op table). Returns
    ({id(try_wait): p}, {Wait header: (p, the peeks' PTX lines)})."""
    cands = [(b, i) for b in g.succ for i in g.instrs(b)
             if ops.mnemonic(i.opcode) == WAIT and i.guard is None
             and i.operands and i.operands[0][0] == "reg"]  # fmt: skip
    if not cands:
        return {}, {}
    waits = {}
    for h in g.loops:
        try:
            w = _wait(g, h)
        except RegionError:
            w = None
        if w is not None:
            waits[h] = w
    in_loop = {id(w.instr) for w in waits.values()}
    block_of = {id(i): b for b in g.succ for i in g.instrs(b)}
    by_pred: dict = {}
    for _b, i in cands:
        if id(i) not in in_loop:
            by_pred.setdefault(i.operands[0][1], []).append(i)
    peeks, peek_waits = {}, {}
    for p, tws in by_pred.items():
        ids = {id(i) for i in tws}
        writers = [i for i in g.fn.instructions() if p in dests(i)]
        if not all(id(i) in ids or _const_mov(i) for i in writers):
            continue
        skipped = []
        for r in g.readers(p):
            h = _skipped_wait(g, r, p, block_of, waits)
            if h is None:
                break
            skipped.append(h)
        else:
            if not skipped or not all(id(i) in block_of for i in tws):
                continue
            for i in tws:
                peeks[id(i)] = p
            lines = tuple(sorted(i.line for i in tws))
            for h in skipped:
                peek_waits[h] = (p, lines)
    return peeks, peek_waits


def _const_mov(i) -> bool:
    """`mov.pred p, <immediate>` (unguarded)."""
    return (
        i.base == "mov"
        and i.guard is None
        and len(i.operands) == 2
        and i.operands[1][0] == "imm"
    )


def _skipped_wait(g, r, p, block_of, waits):
    """The header of the Wait that reader r of predicate p skips (`@p bra T` ending its
    block, whose fall-through is the Wait's header and T its exit, through empty
    blocks), else None (_peeks)."""
    if r.base != "bra" or r.guard != (p, False) or id(r) not in block_of:
        return None
    b = block_of[id(r)]
    if g.instrs(b)[-1] is not r:
        return None
    succ = g.succ[b]  # (the branch's target block, the fall-through block)
    if len(succ) != 2 or succ[1] not in waits:
        return None
    target, fall = succ
    end = g.exit.get(fall)
    seen = set()
    while end is not None and end != target and end not in seen:
        seen.add(end)
        if g.instrs(end) or len(g.succ.get(end, ())) != 1:
            return None
        end = g.succ[end][0]
    return fall if end == target else None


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


def _wait(g, h):
    """Wait(instr) if the loop at h is a blocking wait loop, else None."""
    blk, instrs = g.loops[h], g.instrs(h)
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
