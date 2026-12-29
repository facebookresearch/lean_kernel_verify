# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Control flow of the PTX frontend: basic blocks, dominators, natural loops, the shape
check, and the roles of a kernel (the Triton warp-specialize dispatch recognizer).

    lower_switches(fn) -> {id(setp): (n, line)}
                                        build(fn) -> Cfg
                                        build_split(fn, split) -> Cfg
    roles(cfg, family) -> ([Role], Dispatch or None)

lower_switches (before build): a `brx.idx i, T` over n targets that is not a candidate
warp-specialize dispatch (its index register is never the result of an 8-bit
`ld.shared`, the dispatch's state byte) is a switch, as LLVM lowers a select chain or a
`switch` to a jump table. It is rewritten in place into the compare chain `setp.eq.u32
p_k, i, k; @p_k bra T_k` for k < n - 1, then `bra T_{n-1}` (labels `$__sw<line>_<k>`;
one target: `setp.eq.u32 p_0, i, 0; bra T_0`): the same transfer for every index in
[0, n). An index out of range is undefined in PTX (LLVM guards its jump tables by a
range check or by the index's known bits), so the interpreter requires the index of the
first case's setp to be provably in [0, n) (its interval) and refuses the variant
otherwise. A kernel that already has a register or label of such a name is refused.

build: the basic blocks of a parse.Function. A block starts at a label or after a
branch and ends at `bra` (guarded: successors are the target, then the fall-through),
`brx.idx` (the labels of its `.branchtargets`), `ret`/`exit` (none) or an unguarded
`trap`: the kernel aborts, and the run goes on as if the trap were not reached (ops.py),
at the other successor of the block's one predecessor, a conditional branch (Triton's
`call __assertfail; trap;` blocks after the ret, CuTe's `if x: trap()`); else refused.
Labels of inline-asm scopes (`waitLoop#k`) are blocks like any other, so a wait loop is
a natural loop with one exit. A block without a label is named `@<line of its first
instruction>`. Unreachable blocks are dropped. Dominators: Cooper, Harvey and Kennedy,
"A Simple, Fast Dominance Algorithm". Then the shape check admits only what the real
kernels have: reducible, every natural loop's exit edges leaving to one block, exactly
one `ret`. Anything else, like a guarded ret or control falling off the end, is a
CfgError naming the lines: the variant is refused, not guessed.

Several exit blocks (lower_loop_exits, which build runs first): a natural loop whose exit
edges leave to n > 1 blocks X_1..X_n (text order), e.g. a `break` on one condition plus
the loop's own test, is rewritten into one leaving to one block. Every block of a natural
loop reaches its latch, so a block that leaves it does so through one arm of its
conditional branch; it gets `mov.u32 %__lx<L>_0, k` (k: the index of the exit block of
that arm) right before its branch, and that arm goes to `$__lx<L>_1` instead (a
fall-through arm: the branch's guard negated to `$__lx<L>_1`, then `bra` to the old
target). The selector chain after the function's last instruction, `$__lx<L>_k:
setp.eq.u32 %__lx<L>_k, %__lx<L>_0, k; @%__lx<L>_k bra X_k` for k < n and `$__lx<L>_n: bra
X_n` (L: the header's line; an unlabeled X_k gets the label `$__lx<L>_x<k>`), goes on to
the exit block of the index set last, which the block that left set: the paths are the
same. interp.py carries the index out of the loop like any register and translates the
selector as an `if` on it. The innermost loop is rewritten first; a block that leaves
otherwise (a jump table) and names already taken are a CfgError.

Irreducible cycles (build_split; the P0, P1 and P0-6 translations build with it): where
build refuses a cycle entered other than at its header, the CFG is made reducible by node
splitting. The cycle's entries are ordered by reverse postorder; the first is the header,
and for every other entry e the blocks of the cycle reachable from e without passing the
header are copied (block `<name>~<k>`, the same instruction objects and successors, those
in the copied set renamed), and e's predecessors outside the cycle enter the copy. Every
path runs the same instructions in the same order, so the transfer is the same. LLVM makes
such cycles when it merges two identical blocks, e.g. the try_wait that CUTLASS's pipelines
issue before a loop and at the end of each iteration (a loop rotated so that both lead to
its test), or the exits of two inlined spin loops. Then a loop whose exits lead to several
blocks, one of them the start of a path that only returns to its header (a test LLVM
rotated into one path of the body), gets a copy of that path (at most 64 blocks, reaching
neither the loop body nor ret) entered from the loop instead. Up to 64 rounds; the result
must pass the shape check like any CFG.

roles: a kernel with brx.idx, or (Triton family only) with a loop whose header loads the
state byte as below and branches on comparing it (with at most 3 worker states LLVM
lowers the switch to a compare chain, no jump table), is a Triton warp-specialized
kernel, and its dispatch must match the protocol item by item, else a CfgError names the
failing item; any other kernel without a direct dispatch (below) is one role, "default".
The match is on the CFG and on reaching definitions, never on adjacency: unrelated
instructions may sit anywhere in between. A branch condition is a `setp.cmp p, a, b`
whose only result p is the guard: of `setp p|q` the guard may be q, the complement, and
a matcher reading cmp would get it wrong.

  entry    wid = shfl.sync.idx(%tid.x >> 5, 0, 31, -1), then a branch on wid < D (D
           default warps) of either polarity; one side reaches the worker switch loop,
           the other (the default) never does
  header   the switch loop header: optional setmaxnreg, barrier.sync 1 (no count: the
           whole CTA), ld.shared.b8 s, [smem + wid + K], then either the out-of-range
           bypass `@(s > N) bra` and a block ending in `brx.idx s` over N+1 targets
           (state k: target k; with `setp.gt.u32` to the terminal block, states > N also
           terminate), or a chain of `@(s == v) bra T` (or the negation): the
           header's own branch, then each next block holding only pure instructions and
           such a branch, with the previous link as its only predecessor (state v: the T
           of the first link comparing v; the chain ends at a block that is no link, the
           bypass)
  table    immediate st.shared stores of the default (a vector of immediates too: LLVM
           merges adjacent ones, `st.shared.v2.b32 [..], {imm, imm}`) write the state of
           every worker warp w (byte smem + K + w, D <= w < nwarps) before its first fork
           barrier
  exit     ... and the exit state E, the target holding only `ret` (after bulk async-
           group waits, `cp.async.bulk.wait_group{.read} N`: every role runs them
           last), to every worker after its second and before its fourth (last) fork
           barrier; both rounds run on every path of the default, no other st.shared to
           smem + constant touches those bytes, and no worker starts in state E
  forks    the count of fork barriers (barrier.sync 1, no count) never depends on the
           path: none before the header, 1 in it, 2 in each used state's region, 4 in
           the default
  rounds   or the default decides once whether the workers run their round: one
           conditional branch G outside every loop, on every path of the default and with
           no fork barrier before it, whose two successors are entered from G alone and
           meet only at ret; on every path of one (the round side F) the default runs the
           protocol above (4 fork barriers, the table before the first, the exit state
           after the second; "on every path" of F), on every path of the other (the
           zero-round side Z) it stores the exit state E to every worker before its one
           fork barrier and returns. Nested `if`s around the warp_specialize make a chain
           of such decisions: before G, branches outside every loop that dominate G, each
           with one successor entered from it alone that is such a zero-round side (and
           does not reach G) and one that reaches G; G is then on every path of the
           default but those sides, and no fork barrier runs before G elsewhere. No other
           st.shared to smem + constant touches the state bytes (none before G)

Each worker runs the switch loop exactly twice: once into its state, once into E. So
state k's role is the pre-dispatch code, the worker-side code up to the header, one pass
of the header and of the brx.idx block (or the chain links up to the one deciding k)
with their branches resolved to target k, the region from target k to its back edges
into the header, then `ret`. The header pass stays because the pure instructions LLVM
puts in the header, the brx.idx block and the links (anything else there is refused)
define registers the regions read; their second pass, into E, only precedes `ret`. In a
dispatch that may run no round (item rounds), a worker that reads E at its first pass
returns at once: its role runs the region only if the default took F (Role.gate, the
region's first block; Dispatch.gate: each decision G and its side toward the round, the
last one's F). The translation (interp.py) takes the default's branch conditions at the
decisions as the decision (values of the launch that every role can evaluate, else
refused; with several, the round's side of each, a later one evaluated only where the
earlier ones take theirs) and translates each worker's region under it, and the captures
the default stores on F before its first fork barrier hold under it.
A used state whose region only syncs (fork and cluster
barriers, setmaxnreg, unconditional bra) is padding (Role.padding): its warps run the
shared code and that region, and translate.py keeps its role only if that emits an event
(a cluster kernel's padding warps arrive on the cluster barrier). Roles: "default" (warps
0..D-1) and "partition<k>" (the warps in state k), as the TTGIR frontend names them.

Direct dispatch: no state bytes and no switch loop; the worker warps branch on their warp
id to their partition directly. Triton emits it for a module with one warp_specialize
(`tlx.async_tasks(exclusive=True)`, `ttg.single-warp-specialize`: every region, padding
included, ends in `ret` after the barrier that follows its captures' loads) and, since
upstream #12664, for any single warp_specialize that dominates the return (the default and
the workers meet at a join barrier after their regions, preceded by the captures' barrier
only if there are captures). Items:

  entry    as above
  header   the block the worker side reaches first that holds a fork barrier and ends in
           a branch on a test of the warp id (optional setmaxnreg, one fork barrier, pure
           instructions); outside every loop
  chain    from the header, links: a block ending in `@p bra` with p the only result of
           `setp.cmp p, x, imm`, x the entry's wid (by reaching definitions) or computed
           from it by mov and integer add, sub, and, or, xor, shl, shr with immediates
           (_wid_value: LLVM's switch lowering, a warpgroup test `wid & -4`, a range
           `wid - k`, a bit `1 << wid`; any comparison and type), holding only pure
           instructions besides, or a register group's setmaxnreg, with the previous link
           as its only predecessor (the header is the first link). Each worker warp w
           (D <= w < nwarps) follows the links' comparisons evaluated at w to the first
           block that is no link: its partition's target. Two warps that reach one target
           through different links: refused, unless it is padding (then a role per path,
           and per run of consecutive warps: the empty regions of several padding
           partitions all branch to their join)
  forks    none before the header, 1 in it, n - 1 on every path of each partition from its
           target to ret, n on every path of the default to ret: n = 2 (the captures'
           barrier and no join, or a join and no captures) or 3 (both); the regions share
           no block with the default, the pre-dispatch code, the worker side or the links
           but the ret block (two regions may share a tail).
           With unaligned `barrier.sync 1`, n can also be 4 for paired TMEM teardown:
           workers arrive at the cluster barrier before fork 3 and wait at fork 4 while
           the default arrives, waits, and deallocates between forks 3 and 4.
  single   every worker warp in one partition (no test of the warp id follows the worker
           side's fork barrier, so there is no header): the worker side's first fork
           barrier is on every path, n on every path from its block to ret; partition0 is
           every worker warp and its region the worker side from that block
The captures' loads come between a worker's first and second fork barrier (interp.py),
whichever barrier the second is: with a join and no captures there is nothing to load,
and taking the join for the second only orders fewer writes after the loads.
So partition k's role is the pre-dispatch code, the worker side, the links up to its
target (branches resolved) and its region to ret. Roles: "default", then "partition<k>"
numbered by their first warp, the partitions that do more than sync first and padding
after (Triton allocates warps to partitions by size, larger first, so k is the TTGIR
partition index where the warp counts do not grow in TTGIR order; the names are labels
only).

Ceiling: the table/exit check sees st.shared whose address folds to smem + constant
through mov/add; a computed-address st.shared into the state bytes would go unseen (the
smem address-slot analysis can close this). atom/red.shared and a generic st/atom/red
of shared memory (cvta.shared) in a kernel with a switch-loop dispatch are refused
(mem.py); the direct dispatch has no state bytes.
"""

import functools
import re
from dataclasses import dataclass, field, replace
from itertools import combinations

from . import ops, parse


class CfgError(Exception):
    """The control flow is outside what the frontend translates: refuse the variant."""


@dataclass
class Block:
    name: str
    instrs: list
    succs: tuple = ()
    preds: list = field(default_factory=list)


@dataclass
class Cfg:
    fn: parse.Function
    blocks: dict  # name -> Block: the reachable blocks in text order, the entry first
    idom: dict  # block -> immediate dominator (the entry's is itself)
    loops: dict  # natural loop header -> its blocks

    @property
    def entry(self):
        return next(iter(self.blocks))

    def dominates(self, a, b):
        while b != a:
            if b == self.entry:
                return False
            b = self.idom[b]
        return True

    def where(self, b):
        instrs = self.blocks[b].instrs
        return f"{b} (line {instrs[0].line})" if instrs else b

    @functools.cached_property
    def defs(self) -> dict:
        """register -> the positions (block, index) of the instructions that may write
        it (_dests), in text order: _def's search for its only definition."""
        out: dict = {}
        for c, blk in self.blocks.items():
            for j, x in enumerate(blk.instrs):
                for r in dict.fromkeys(_dests(x)):
                    out.setdefault(r, []).append((c, j))
        return out


@dataclass
class Role:
    name: str  # "default" or "partition<k>"
    # None for a kernel without .reqntid: the block size is not in the PTX.
    warps: tuple | None
    entry: str
    # The role's own control flow: its blocks -> successors, with the dispatch branch,
    # the bypass and brx.idx resolved and the back edges into the switch loop header
    # redirected to the ret block. A block with one successor here is unconditional,
    # whatever its last instruction says.
    succs: dict
    # A padding state's role (its region only syncs): translate.py keeps it only if its
    # translation emits an event.
    padding: bool = False
    # A worker of a dispatch that may run no round (module doc, item rounds): its region's
    # first block, from which the role runs only if the default chose the round.
    gate: str | None = None


@dataclass
class Dispatch:
    default_warps: int  # D: warps 0..D-1 run the default
    warps: dict  # worker warp -> state (direct dispatch: its partition's number)
    exit_state: int | None  # None in a direct dispatch
    padding: tuple  # used states whose region only syncs
    dispatch: str  # the block ending in the wid < D branch
    header: str  # the switch loop header: one pass of it in each worker role
    direct: bool = False  # the direct dispatch (no state bytes, module doc)
    # A dispatch that may run no round (module doc, item rounds): ((G, F), ...), the
    # default's decision blocks in path order (nested `if`s: the last one's F runs the
    # round) and the first block of each one's side toward the round.
    gate: tuple | None = None


# ---------------------------------------------------------------------------- CFG


def lower_switches(fn) -> dict:
    """Rewrite each switch brx.idx of fn into a compare chain, in place (module doc);
    {id(the first case's setp): (targets, line of the brx.idx)} for the interpreter's
    range check of the index."""
    state = {
        i.operands[0][1]
        for i in fn.instructions()
        if i.opcode.startswith("ld.shared") and i.opcode.rsplit(".", 1)[-1] in ("b8", "u8", "s8")
        and i.operands and i.operands[0][0] == "reg"
    }  # fmt: skip
    names = set(fn.regs) | {x.name for x in fn.body or () if isinstance(x, parse.Label)}
    out, body = {}, []
    for x in fn.body or ():
        table = idx = None
        if isinstance(x, parse.Instr) and x.base == "brx" and x.guard is None:
            idx = x.operands[0]
            table = fn.branchtargets.get(x.operands[1][1])
            if idx[0] != "reg" or idx[1] in state:
                table = None
        if not table or idx is None:
            body.append(x)
            continue
        n, at = len(table), (x.loc, x.line, x.asm)
        if any(m.startswith((f"$__sw{x.line}_", f"%__sw{x.line}_")) for m in names):
            raise CfgError(f"{fn.name}: brx.idx at line {x.line}: the names of its compare "
                           f"chain ($__sw{x.line}_<k>, %__sw{x.line}_<k>) are taken")  # fmt: skip
        for k, t in enumerate(table):
            if k:
                body.append(parse.Label(f"$__sw{x.line}_{k}", x.line))
            pk = f"%__sw{x.line}_{k}"
            if k < n - 1 or not k:
                fn.regs[pk] = "pred"
                setp = parse.Instr("setp.eq.u32", (("reg", pk), idx, ("imm", k)), None, *at,
                                   f"setp.eq.u32 {pk}, {idx[1]}, {k}; // case {k} of {x.text}")  # fmt: skip
                if not k:
                    out[id(setp)] = (n, x.line)
                body.append(setp)
            if k == n - 1:
                body.append(parse.Instr("bra", (("sym", t),), None, *at, f"bra {t}; // case {k} of {x.text}"))  # fmt: skip
            else:
                body.append(parse.Instr("bra", (("sym", t),), (pk, False), *at,
                                        f"@{pk} bra {t}; // case {k} of {x.text}"))  # fmt: skip
    fn.body = body
    return out


def gate_tail_refusal(err) -> bool:
    """err is the refusal split_gate_tails may lift: in the default of a warp-specialize
    dispatch, the fork barriers executed before a block depend on the path."""
    s = str(err)
    return (
        "warp-specialize dispatch (forks)" in s
        and "in the default" in s
        and "depend on the path" in s
    )


def split_gate_tails(fn) -> int:
    """Tail duplication for item rounds (module doc), in place: Triton lowers an
    `if pid < n:` around a warp_specialize to a default that branches at G either to its
    round or to the exit sequence (the exit state's stores, one fork barrier), and LLVM
    merges that exit sequence with the round side's tail, so the two sides of G meet before
    ret and _gate finds no gate. For each conditional branch outside every loop whose
    successor Z is entered from other blocks too and starts a straight chain (one successor
    per block, no loop, no branch but unconditional `bra`, a fork barrier in it) to the
    block of the one ret, the chain is copied for G's edge: a new label `<Z>__gt<k>`, fresh
    copies of the chain's instructions without its `bra`s, then `bra` to the ret block's
    label; G's branch targets the copy (a fall-through edge: the copy is placed right after
    G). Every path keeps its instructions, so the transfer is the same; the number of edges
    redirected (0: fn unchanged)."""
    blocks, succ = _blocks(fn)
    cfg = _graph(fn, blocks, succ)
    looped = set().union(*cfg.loops.values()) if cfg.loops else set()
    rets = [b for b, blk in cfg.blocks.items()
            if blk.instrs and blk.instrs[-1].base in ("ret", "exit")]  # fmt: skip
    if len(rets) != 1 or rets[0].startswith("@"):
        return 0
    ret = rets[0]
    labels = {x.name for x in fn.body if isinstance(x, parse.Label)}
    # G runs before every fork barrier (item rounds): no block holding one reaches it.
    after_fork = set()
    for b in cfg.blocks:
        if any(_is_fork(i) for i in cfg.blocks[b].instrs):
            after_fork |= _reach(cfg, b, set())
    plans = []
    for g, blk in cfg.blocks.items():
        last = blk.instrs[-1] if blk.instrs else None
        if (g in looped or g in after_fork or len(blk.succs) != 2
                or blk.succs[0] == blk.succs[1]
                or last is None or last.base != "bra" or last.guard is None):  # fmt: skip
            continue
        for side, z in enumerate(blk.succs):
            chain = _gate_chain(cfg, z, ret, looped)
            if chain is None or len(cfg.blocks[z].preds) < 2:
                continue
            plans.append((g, side, z, chain))
            break  # one edge per branch
    done = 0
    for g, side, z, chain in plans:
        k = 1
        while f"{z}__gt{k}" in labels:
            k += 1
        name = f"{z}__gt{k}"
        labels.add(name)
        body = [replace(i, memo={}) for c in chain for i in cfg.blocks[c].instrs
                if not (i.base == "bra" and i.guard is None)]  # fmt: skip
        tail = body[-1] if body else cfg.blocks[g].instrs[-1]
        copy = [parse.Label(name, tail.line), *body,
                parse.Instr("bra.uni", (("sym", ret),), None, tail.loc, tail.line, None,
                            f"bra.uni {ret}; // copy of the tail at {z} for {g}")]  # fmt: skip
        last = cfg.blocks[g].instrs[-1]
        at = next(j for j, x in enumerate(fn.body) if x is last)
        if side == 0:  # the branch target: retarget it, the copy after the last instr
            fn.body[at] = replace(last, operands=(("sym", name), *last.operands[1:]),
                                  memo={}, text=f"{last.text} // -> {name}")  # fmt: skip
            fn.body.extend(copy)
        else:  # the fall-through: the copy right after G's branch
            fn.body[at + 1 : at + 1] = copy
        done += 1
    return done


def roles_split(fn, cfg, family, rebuild):
    """(cfg, *roles(cfg, family)); where roles refuses what split_gate_tails may lift
    (gate_tail_refusal), the same for fn after that rewrite, its Cfg from rebuild(fn)."""
    try:
        return (cfg, *roles(cfg, family))
    except CfgError as e:
        if not gate_tail_refusal(e) or not split_gate_tails(fn):
            raise
    cfg = rebuild(fn)
    return (cfg, *roles(cfg, family))


def _gate_chain(cfg, z, ret, looped):
    """The blocks from z to (not including) the block ret if they form a straight chain
    holding a fork barrier (split_gate_tails), else None."""
    chain, b = [], z
    while b != ret:
        blk = cfg.blocks[b]
        if b in looped or b in chain or len(blk.succs) != 1:
            return None
        if any(
            _ends(i) and not (i.base == "bra" and i.guard is None) for i in blk.instrs
        ):
            return None
        chain.append(b)
        b = blk.succs[0]
    if not chain or not any(_is_fork(i) for c in chain for i in cfg.blocks[c].instrs):
        return None
    return chain


def build(fn, check_exits=True):
    """The shape-checked CFG of a parsed function; CfgError outside the shape. With
    `check_exits` False the loops' exits are not checked (proto.py finds its regions on
    that CFG, then the rewritten function is built again with the check); with the check,
    a loop that leaves to several blocks is first rewritten into one leaving to one
    (lower_loop_exits: fn changes in place)."""
    if check_exits:
        lower_loop_exits(fn)
    cfg = _graph(fn, *_blocks(fn))
    _check_shape(cfg, check_exits)
    return cfg


_SPLIT_BUDGET = 64  # node splitting rounds (each removes one irreducible entry)


def build_split(fn, split: list | None = None):
    """build, with a cycle entered other than at its header made reducible by node
    splitting and a loop whose rotated test leaves it on a path back to its header
    given a copy of that path (module doc, "Irreducible cycles"); the names of the copied
    blocks are appended to `split`."""
    split = [] if split is None else split
    try:
        return build(fn)
    except CfgError as e:
        if "irreducible control flow" not in str(e):
            raise
    blocks, succ = _blocks(fn)
    entry = next(iter(blocks))
    for _round in range(_SPLIT_BUDGET):
        found = _irreducible(fn, entry, succ)
        if found is not None:
            cyc, entries, preds = found
            _split_entries(blocks, succ, cyc, entries, preds, split)
        elif not _absorb_exits(fn, entry, blocks, succ, split):
            break
    else:
        raise CfgError(
            f"{fn.name}: irreducible control flow beyond the node splitting budget"
        )
    cfg = _graph(fn, blocks, succ)
    _check_shape(cfg)
    return cfg


def _absorb_exits(fn, entry, blocks, succ, split) -> bool:
    """One loop that exits to several blocks, one of them the start of a path back to
    its header (LLVM rotates a loop's test into one path of its body, so that path
    leaves the natural loop and re-enters it through the old test): copy that path, if it
    only reaches the header or the loop's other exits, into the loop. True if a loop
    changed."""
    loops = _graph(fn, blocks, succ).loops  # no cycle has several entries here
    index = {b: k for k, b in enumerate(_rpo(fn, entry, succ))}
    for h, body in loops.items():
        outs = {x for u in body for x in succ[u] if x not in body}
        if len(outs) < 2:
            continue
        for t in sorted(outs, key=index.__getitem__):
            path = _back_path(succ, t, h, body, outs - {t})
            if path is None:
                continue
            k = sum(1 for b in blocks if "~" in b) + 1
            copy = {b: f"{b}~{k}" for b in path}
            for b in path:
                blocks[copy[b]] = Block(copy[b], blocks[b].instrs)
                succ[copy[b]] = tuple(copy.get(x, x) for x in succ[b])
                split.append(copy[b])
            for u in body:
                succ[u] = tuple(copy[t] if x == t else x for x in succ[u])
            return True
    return False


def _back_path(succ, t, h, body, others):
    """The blocks reachable from t without passing h or `others`, if all of them stay
    outside the loop body, none is the ret, and there are at most 64 (cycles among them
    become loops nested in the loop), else None."""
    path, todo = [t], [t]
    while todo:
        for x in succ[todo.pop()]:
            if x == h or x in others or x in path:
                continue
            if x is None or x in body or not succ.get(x) or len(path) >= 64:
                return None  # the loop body, ret, or too far: a real exit
            path.append(x)
            todo.append(x)
    return path


def _irreducible(fn, entry, succ) -> tuple | None:
    """(cycle, its entries in reverse postorder, predecessors) of a cycle entered at
    several blocks (loop nesting forest by recursive strongly connected components:
    a component entered at one block is a loop; its body without that block is searched
    again), or None."""
    rpo = _rpo(fn, entry, succ)
    index = {b: k for k, b in enumerate(rpo)}
    preds: dict = {b: set() for b in rpo}
    for b in rpo:
        for x in succ[b]:
            preds[x].add(b)

    def visit(nodes) -> tuple | None:
        for comp in _sccs(nodes, succ, index):
            cyc = set(comp)
            if len(comp) == 1 and comp[0] not in succ[comp[0]]:
                continue
            entries = sorted((n for n in cyc if n == entry or preds[n] - cyc),
                             key=index.__getitem__)  # fmt: skip
            if len(entries) > 1:
                return cyc, entries, preds
            inner = visit(cyc - {entries[0]})
            if inner is not None:
                return inner
        return None

    return visit(set(rpo))


def _sccs(nodes: set, succ: dict, index: dict) -> list:
    """The strongly connected components of the subgraph on `nodes` (iterative Tarjan,
    roots in reverse postorder)."""
    num, low, stack, on, out = {}, {}, [], set(), []

    def push(v):
        num[v] = low[v] = len(num)
        stack.append(v)
        on.add(v)
        return v, iter([x for x in succ[v] if x in nodes])

    for root in sorted(nodes, key=index.__getitem__):
        if root in num:
            continue
        work = [push(root)]
        while work:
            v, it = work[-1]
            for w in it:
                if w not in num:
                    work.append(push(w))
                    break
                if w in on:
                    low[v] = min(low[v], num[w])
            else:
                work.pop()
                if work:
                    u = work[-1][0]
                    low[u] = min(low[u], low[v])
                if low[v] == num[v]:
                    comp = []
                    while True:
                        w = stack.pop()
                        on.discard(w)
                        comp.append(w)
                        if w == v:
                            break
                    out.append(comp)
    return out


def _split_entries(blocks, succ, cyc, entries, preds, split) -> None:
    """Make the cycle entered at one block: its first entry in reverse postorder is the
    header; for every other entry e, the blocks of the cycle reachable from e without
    passing the header are copied, and e's predecessors outside the cycle enter the
    copy."""
    head = entries[0]
    for e in entries[1:]:
        part, todo = [e], [e]
        while todo:
            for x in succ[todo.pop()]:
                if x in cyc and x != head and x not in part:
                    part.append(x)
                    todo.append(x)
        k = sum(1 for b in blocks if "~" in b) + 1
        copy = {b: f"{b}~{k}" for b in part}
        for b in part:
            blocks[copy[b]] = Block(copy[b], blocks[b].instrs)
            succ[copy[b]] = tuple(copy.get(x, x) for x in succ[b])
            split.append(copy[b])
        for p in preds[e] - cyc:
            succ[p] = tuple(copy[e] if x == e else x for x in succ[p])


_EXIT_BUDGET = 64  # lower_loop_exits rounds (each rewrites one loop)


def lower_loop_exits(fn) -> int:
    """Rewrite each natural loop of fn whose exit edges leave to several blocks into one
    whose exit edges all leave to a new block, in place (fn.body, fn.regs; module doc,
    "Several exit blocks"), the innermost such loop first; the number of loops rewritten.
    CfgError for an exit the rewrite does not cover (it changes nothing then)."""
    for done in range(_EXIT_BUDGET):
        cfg = _graph(fn, *_blocks(fn))
        order = {b: k for k, b in enumerate(cfg.blocks)}
        multi = [(len(body), order[h], h) for h, body in cfg.loops.items()
                 if len(_exit_blocks(cfg, body)) > 1]  # fmt: skip
        if not multi:
            return done
        _lower_exits(fn, cfg, min(multi)[2])
    raise CfgError(
        f"{fn.name}: loops with several exit blocks beyond the rewrite budget"
    )


def _exit_blocks(cfg, body) -> list:
    """The blocks a loop's exit edges leave to, in text order."""
    outs = {s for u in body for s in cfg.blocks[u].succs if s not in body}
    return [b for b in cfg.blocks if b in outs]


def _lower_exits(fn, cfg, h) -> None:
    """lower_loop_exits for the loop at h: each block of the loop that leaves it (through
    one arm of its conditional branch: every block of a natural loop reaches its latch,
    so it has a successor inside) sets %__lx<L>_0 to the index k of its exit block X_k
    (1..n in text order) right before its branch and leaves to the selector chain
    instead, appended after the function's last instruction: `$__lx<L>_k: setp.eq.u32
    %__lx<L>_k, %__lx<L>_0, k; @%__lx<L>_k bra X_k` for k < n, then `$__lx<L>_n: bra X_n`
    (L: the header's line). The block that leaves the loop is the last of it to run, so
    the selector reads the index it set and goes to its exit block: the same paths."""
    blocks, body = cfg.blocks, cfg.loops[h]
    exits = _exit_blocks(cfg, body)
    head = blocks[h].instrs[0].line if blocks[h].instrs else fn.line
    pre = (f"$__lx{head}_", f"%__lx{head}_")
    names = set(fn.regs) | {x.name for x in fn.body if isinstance(x, parse.Label)}
    if any(m.startswith(pre) for m in names):
        raise CfgError(f"{fn.name}: the loop at {cfg.where(h)}: the names of its exit "
                       f"selector ({pre[0]}<k>, {pre[1]}<k>) are taken")  # fmt: skip
    # the selector goes after the last instruction (debug labels may follow it): that
    # ends its block, or is unreachable (_graph: control does not fall off the end)
    end = max(k for k, x in enumerate(fn.body) if isinstance(x, parse.Instr))
    last_item = fn.body[end]
    index = {x: k for k, x in enumerate(exits, 1)}
    reg = f"{pre[1]}0"
    edits = {}
    for u in (b for b in blocks if b in body):
        blk = blocks[u]
        outs = [s for s in blk.succs if s not in body]
        if not outs:
            continue
        last = blk.instrs[-1] if blk.instrs else None
        if (last is None or last.base != "bra" or last.guard is None
                or len(blk.succs) != 2 or len(outs) != 1):  # fmt: skip
            raise CfgError(
                f"{fn.name}: the loop at {cfg.where(h)} leaves to {len(exits)} blocks, "
                f"from {cfg.where(u)} other than through one arm of a conditional branch; "
                "only such exits are rewritten into one exit block"
            )
        k = index[outs[0]]
        at = (last.loc, last.line, last.asm)
        note = f"// exit {k} of the loop at line {head}: {last.text.strip()}"
        mov = parse.Instr("mov.u32", (("reg", reg), ("imm", k)), None, *at,
                          f"mov.u32 {reg}, {k}; {note}")  # fmt: skip
        new: list[parse.Instr | parse.Label] = [mov]
        sel = ("sym", f"{pre[0]}1")
        if blk.succs[0] == outs[0]:  # the branch target leaves
            g = last.guard
        else:  # the fall-through leaves: branch out on the negated guard, then to the target
            g = (last.guard[0], not last.guard[1])
        new.append(parse.Instr(last.opcode, (sel,), g, *at,
                               f"@{'!' * g[1]}{g[0]} {last.opcode} {sel[1]}; {note}"))  # fmt: skip
        if blk.succs[0] != outs[0]:
            new.append(parse.Label(f"{pre[0]}f{len(edits)}", last.line))
            new.append(parse.Instr(last.opcode, last.operands, None, *at,
                                   f"{last.opcode} {last.operands[0][1]}; {note}"))  # fmt: skip
        edits[id(last)] = new
    # an unlabeled exit block gets a label for the selector's branch
    target = {
        x: x if not x.startswith("@") else f"{pre[0]}x{k}" for x, k in index.items()
    }
    first = {id(blocks[x].instrs[0]): target[x] for x in exits if x.startswith("@")}
    out = []
    for item in fn.body[: end + 1]:
        if id(item) in first:
            out.append(parse.Label(first[id(item)], item.line))
        out += edits.get(id(item), [item])
    # the selector stands where the loop is left: the header's source location
    at = (blocks[h].instrs[0].loc if blocks[h].instrs else None, last_item.line, None)
    fn.regs[reg] = "b32"
    for x, k in index.items():
        out.append(parse.Label(f"{pre[0]}{k}", last_item.line))
        if k == len(exits):
            out.append(parse.Instr("bra", (("sym", target[x]),), None, *at,
                                   f"bra {target[x]}; // exit selector of the loop at line {head}"))  # fmt: skip
            continue
        p = f"{pre[1]}{k}"
        fn.regs[p] = "pred"
        out.append(parse.Instr("setp.eq.u32", (("reg", p), ("reg", reg), ("imm", k)), None, *at,
                               f"setp.eq.u32 {p}, {reg}, {k}; // exit selector of the loop at line {head}"))  # fmt: skip
        out.append(parse.Instr("bra", (("sym", target[x]),), (p, False), *at,
                               f"@{p} bra {target[x]}; // exit selector of the loop at line {head}"))  # fmt: skip
    fn.body = out + fn.body[end + 1 :]


def _blocks(fn):
    """({name: Block} in text order, {name: successors}): the basic blocks of fn (module
    doc) before reachability, with a trap block's successor rewired (build's first part;
    nbar.py splits nodes between the parts)."""
    blocks, alias, cur = {}, {}, None
    for x in fn.body:
        if isinstance(x, parse.Label):
            # Consecutive labels name one block, but an inline-asm scope's label (`L#k`)
            # starts its own: a wait loop right at an outer loop's header stays a loop
            # of its own (regions.py's Wait), not part of the outer one.
            if cur is not None and not cur.instrs and "#" not in x.name:
                alias[x.name] = cur.name
                continue
            cur = blocks[x.name] = Block(x.name, [])
        else:
            if cur is None or (cur.instrs and _ends(cur.instrs[-1])):
                cur = blocks[f"@{x.line}"] = Block(f"@{x.line}", [])
            cur.instrs.append(x)
    if not blocks:
        raise CfgError(f"{fn.name}: no instructions")
    names = list(blocks)
    succ = {
        n: _succs(fn, blocks, alias, n, names[k + 1] if k + 1 < len(names) else None)
        for k, n in enumerate(names)
    }
    for n in names:
        last = blocks[n].instrs[-1] if blocks[n].instrs else None
        if last is not None and last.base == "trap" and last.guard is None:
            preds = [m for m, s in succ.items() if n in s]
            other = set(succ[preds[0]]) - {n} if len(preds) == 1 else set()
            if len(other) != 1:
                raise CfgError(f"{fn.name}: trap at line {last.line} is not reached by "
                               "one conditional branch")  # fmt: skip
            succ[n] = (other.pop(),)
    return blocks, succ


def _graph(fn, blocks, succ):
    """The Cfg of the blocks reachable from the first one under `succ` (their succs and
    preds set), with dominators and natural loops, without the shape check; CfgError if a
    cycle is entered other than through its header."""
    rpo = _rpo(fn, next(iter(blocks)), succ)
    reach = set(rpo)
    blocks = {n: b for n, b in blocks.items() if n in reach}
    for n, b in blocks.items():
        b.succs, b.preds = succ[n], []
    for n, b in blocks.items():
        for s in dict.fromkeys(b.succs):
            blocks[s].preds.append(n)
    cfg = Cfg(fn, blocks, _idom(blocks, rpo), {})
    index = {b: i for i, b in enumerate(rpo)}
    for b in rpo:
        for s in dict.fromkeys(blocks[b].succs):
            if index[s] > index[b]:
                continue  # only a retreating edge (in reverse postorder) closes a cycle
            if not cfg.dominates(s, b):
                raise CfgError(
                    f"{fn.name}: irreducible control flow: {cfg.where(b)} -> "
                    f"{cfg.where(s)} enters a cycle other than through its header"
                )
            cfg.loops.setdefault(s, set()).update(_natural_loop(blocks, s, b))
    return cfg


def _ends(i):
    return i.base in ("bra", "brx", "ret", "exit") or (
        i.base == "trap" and i.guard is None
    )


def _succs(fn, blocks, alias, name, fall):
    """Successors of a block; a fall-through past the last block is None."""
    instrs = blocks[name].instrs
    last = instrs[-1] if instrs else None
    if last is None or not _ends(last):
        return (fall,)
    if last.base in ("ret", "exit", "brx") and last.guard is not None:
        raise CfgError(f"{fn.name}: guarded {last.opcode} at line {last.line}")
    if last.base == "brx":
        table = fn.branchtargets.get(last.operands[1][1])
        if table is None:
            raise CfgError(f"{fn.name}: brx.idx at line {last.line}: no .branchtargets")
        return tuple(alias.get(t, t) for t in table)
    if last.base != "bra":
        return ()
    kind, target = last.operands[0][:2]
    target = alias.get(target, target)
    if kind != "sym" or target not in blocks:
        raise CfgError(f"{fn.name}: bra to {target} at line {last.line}: no such label")
    return (target, fall) if last.guard is not None else (target,)


def _rpo(fn, entry, succ):
    """Reverse postorder of the blocks reachable from entry (iterative DFS)."""
    order, seen, stack = [], {entry}, [(entry, iter(succ[entry]))]
    while stack:
        b, it = stack[-1]
        for s in it:
            if s is None:
                raise CfgError(f"{fn.name}: control falls off the end after block {b}")
            if s not in seen:
                seen.add(s)
                stack.append((s, iter(succ[s])))
                break
        else:
            stack.pop()
            order.append(b)
    return order[::-1]


def _idom(blocks, rpo):
    """Cooper-Harvey-Kennedy: iterate idom over reverse postorder to a fixed point."""
    index = {b: i for i, b in enumerate(rpo)}
    idom = {rpo[0]: rpo[0]}

    def meet(a, b):
        while a != b:
            while index[a] > index[b]:
                a = idom[a]
            while index[b] > index[a]:
                b = idom[b]
        return a

    changed = True
    while changed:
        changed = False
        for b in rpo[1:]:
            done = [p for p in blocks[b].preds if p in idom]
            new = done[0]
            for p in done[1:]:
                new = meet(p, new)
            if idom.get(b) != new:
                idom[b], changed = new, True
    return idom


def _natural_loop(blocks, header, latch):
    body, todo = {header, latch}, [latch] if latch != header else []
    while todo:
        for p in blocks[todo.pop()].preds:
            if p not in body:
                body.add(p)
                todo.append(p)
    return body


def _check_shape(cfg, check_exits=True):
    name = cfg.fn.name
    for h, body in cfg.loops.items() if check_exits else ():
        exits = sorted(
            {(u, s) for u in body for s in cfg.blocks[u].succs if s not in body}
        )
        # Several exit edges are fine when they all leave to one block (`while (a && b)`
        # in TLX backward kernels): the region translator joins them with an exit flag.
        if len({s for _u, s in exits}) != 1:
            edges = ", ".join(f"{cfg.where(u)} -> {s}" for u, s in exits) or "none"
            raise CfgError(
                f"{name}: the loop at {cfg.where(h)} has {len(exits)} exit edges "
                f"({edges}); only exits to one block are supported"
            )
    rets = [
        i.line
        for b in cfg.blocks.values()
        for i in b.instrs
        if i.base in ("ret", "exit")
    ]
    if len(rets) != 1:
        raise CfgError(
            f"{name}: {len(rets)} ret/exit (lines {rets}); exactly one is supported"
        )


# ---------------------------------------------------------------------------- roles


def roles(cfg, family="ttgir"):
    """The roles of the kernel and its warp-specialize Dispatch (None without one; a
    compare-chain dispatch is looked for in the Triton family only)."""
    fn = cfg.fn
    brx = [
        b
        for b, blk in cfg.blocks.items()
        if blk.instrs and blk.instrs[-1].base == "brx"
    ]
    if len(brx) > 1:
        lines = [cfg.blocks[b].instrs[-1].line for b in brx]
        raise CfgError(
            f"{fn.name}: brx.idx at lines {lines}; only one dispatch is supported"
        )
    nwarps = _nwarps(fn)
    if brx:
        return _warp_specialized(cfg, *_jump_table(cfg, brx[0]), nwarps)
    chains = [(h, ld) for h in cfg.loops if family == "ttgir"
              for ld in [_state_load(cfg, h)]
              if ld is not None and _link(cfg, h, (h, ld))]  # fmt: skip
    if len(chains) > 1:
        lines = [cfg.blocks[h].instrs[ld].line for h, ld in chains]
        raise CfgError(
            f"{fn.name}: state byte loads at lines {lines}; only one dispatch is supported"
        )
    if chains:
        h, ld = chains[0]
        return _warp_specialized(cfg, h, ld, _compare_chain(cfg, h, ld), nwarps)
    direct = _direct(cfg, nwarps) if family == "ttgir" else None
    if direct is not None:
        return direct
    warps = tuple(range(nwarps)) if nwarps else None
    succs = {b: blk.succs for b, blk in cfg.blocks.items()}
    return [Role("default", warps, cfg.entry, succs)], None


def _nwarps(fn):
    n = fn.directives.get("reqntid")
    if n and n[0] % 32 == 0 and all(v == 1 for v in n[1:]):
        return n[0] // 32
    return None


def _no(cfg, item, msg):
    return CfgError(f"{cfg.fn.name}: warp-specialize dispatch ({item}): {msg}")


_LD_B8 = re.compile(r"ld\.shared(?:::cta)?\.[bu]8")


def _warp_specialized(cfg, h, ld, arms, nwarps):
    """arms: {state: (the blocks from the header h to the one deciding it, its target)}."""
    blocks = cfg.blocks
    db, D, wid, default, worker = _entry(cfg, h, nwarps)
    smem, K = _state_base(cfg, h, ld, wid)
    ret = _ret(cfg)
    pre, side, dflt, gate = _parts(cfg, h, db, default, worker, ret)
    warps, E = _state_map(cfg, smem, K, D, nwarps, arms, default, dflt, ret, gate)
    out = [_default_role(cfg, D, pre, db, default, dflt)]
    padding = []
    for k in sorted(set(warps.values())):
        path, t = arms[k]
        region = _region(cfg, k, t, h)
        pad = all(_syncs_only(i) for u in region for i in blocks[u].instrs)
        if pad:
            padding.append(k)
        mine = tuple(w for w, s in warps.items() if s == k)
        own = {u: _to(blocks[u].succs, h, ret) for u in region}
        succs = _worker_flow(cfg, pre, db, worker, side, path, t, own, ret)
        out.append(Role(f"partition{k}", mine, cfg.entry, succs, pad,
                        t if gate is not None else None))  # fmt: skip
    cut = gate.chain if gate is not None else None
    return out, Dispatch(D, warps, E, tuple(padding), db, h, gate=cut)


# ---------------------------------------------------------------- direct dispatch


def _direct(cfg, nwarps):
    """([Role], Dispatch) of a direct dispatch (module doc), None if the kernel has no
    candidate header; CfgError for a candidate that breaks an item."""
    looped = set().union(*cfg.loops.values()) if cfg.loops else set()
    heads = [b for b, blk in cfg.blocks.items() if b not in looped
             and any(i.guard is None and _is_fork(i) for i in blk.instrs)
             and _wid_test(cfg, b, None) is not None]  # fmt: skip
    if not heads:
        return _single_partition(cfg, nwarps, looped)
    # A region's own branch on the warp after its fork barrier is no header: the header
    # dominates every block of the regions. One in the default fails item entry.
    top = [h for h in heads if not any(o != h and cfg.dominates(o, h) for o in heads)]
    found, errors = [], []
    for h in top:
        try:
            found.append((h, _entry(cfg, h, nwarps)))
        except CfgError as e:
            errors.append(e)
    if not found:
        raise errors[0]
    if len(found) > 1:
        where = ", ".join(cfg.where(h) for h, _e in found)
        raise _no(cfg, "header", f"several blocks start a warp-id dispatch ({where})")
    ((h, (db, D, wid, default, worker)),) = found
    _direct_header(cfg, h)
    arms = _wid_chain(cfg, h, wid, D, nwarps)
    return _direct_roles(cfg, h, db, D, default, worker, arms)


def _single_partition(cfg, nwarps, looped):
    """([Role], Dispatch) of a direct dispatch whose worker warps all run one partition
    (module doc, item single): the worker side's first fork barrier is followed by no test
    of the warp id. None if no fork barrier outside every loop has the entry's dispatch
    (a kernel without a warp-specialize dispatch); CfgError if one does but the rest
    breaks an item."""
    found = []
    for h, blk in cfg.blocks.items():
        if h in looped or not any(i.guard is None and _is_fork(i) for i in blk.instrs):
            continue
        try:
            found.append((h, _entry(cfg, h, nwarps)))
        except CfgError:
            continue  # the default's, or no dispatch
    if not found:
        return None
    top = [(h, e) for h, e in found
           if not any(o != h and cfg.dominates(o, h) for o, _e in found)]  # fmt: skip
    if len(top) > 1:
        where = ", ".join(cfg.where(h) for h, _e in top)
        raise _no(cfg, "single", f"the worker side has no first fork barrier ({where})")
    ((h, (db, D, _wid, default, worker)),) = top
    blocks = cfg.blocks
    ret = _ret(cfg)
    pre = _forks(cfg, cfg.entry, {default, worker}, "before the dispatch")
    side = _forks(cfg, worker, {h}, "on the worker side") if worker != h else {}
    dflt = _forks(cfg, default, set(), "in the default")
    _check_sides(cfg, db, default, worker, pre, side, "worker side's first one")
    n = _direct_fork_count(cfg, dflt, ret)
    reg = _forks(cfg, h, set(), "in the partition")
    if reg.get(ret) != n:
        got = reg.get(ret, "no")
        raise _no(cfg, "forks", f"the partition at {cfg.where(h)} reaches ret after "
                                f"{got} fork barriers, not {n}")  # fmt: skip
    if n == 4:
        _check_four_fork_worker(cfg, h, reg, ret, 0)
    fixed = {"pre-dispatch": set(pre), "worker-side": set(side),
             "default": set(dflt) - {ret}, "partition": set(reg) - {ret}}  # fmt: skip
    for a, c in combinations(fixed, 2):
        if fixed[a] & fixed[c]:
            shared = cfg.where(min(fixed[a] & fixed[c]))
            raise _no(cfg, "forks", f"the {a} and {c} code share {shared}")
    pad = all(_syncs_only(i) for u in reg if u != ret for i in blocks[u].instrs)
    own = {u: blocks[u].succs for u in reg}
    succs = _worker_flow(cfg, pre, db, worker, side, (), h, own, ret)
    workers = tuple(range(D, nwarps))
    out = [_default_role(cfg, D, pre, db, default, dflt),
           Role("partition0", workers, cfg.entry, succs, pad)]  # fmt: skip
    padding = (0,) if pad else ()
    return out, Dispatch(D, dict.fromkeys(workers, 0), None, padding, db, h, True)


def _direct_header(cfg, h):
    """The header holds an optional setmaxnreg, one fork barrier and pure instructions
    besides its branch."""
    forks = 0
    for i in cfg.blocks[h].instrs[:-1]:
        if i.guard is None and _is_fork(i):
            forks += 1
        elif not (i.guard is None and i.opcode.startswith("setmaxnreg")) and not _pure(
            i
        ):
            raise _no(cfg, "header", f"unexpected `{i.text}` at line {i.line}")
    if forks != 1:
        raise _no(cfg, "forks", f"{forks} fork barriers in the header {cfg.where(h)}")


_SETP_CMP = {
    "eq": lambda a, b: a == b, "ne": lambda a, b: a != b,
    "lt": lambda a, b: a < b, "lo": lambda a, b: a < b,
    "le": lambda a, b: a <= b, "ls": lambda a, b: a <= b,
    "gt": lambda a, b: a > b, "hi": lambda a, b: a > b,
    "ge": lambda a, b: a >= b, "hs": lambda a, b: a >= b,
}  # fmt: skip


def _wid_test(cfg, b, wid):
    """(taken(w), taken successor, other successor) if block b ends in `@p bra` (either
    polarity) with p the only result of `setp.cmp p, x, imm` and x computed from the
    warp-id shuffle at position wid (wid None: any `shfl.sync.idx` of %tid.x >> 5) by
    _wid_value; taken(w) tells whether warp w takes the branch. None otherwise."""
    blk = cfg.blocks[b]
    br = blk.instrs[-1] if blk.instrs else None
    if br is None or br.base != "bra" or br.guard is None or len(blk.succs) != 2:
        return None
    pp, p = _setp(cfg, b)
    if not p or p.operands[1][0] != "reg" or p.operands[2][0] != "imm":
        return None
    parts = p.opcode.split(".")
    ty = parts[-1]
    if len(parts) != 3 or parts[1] not in _SETP_CMP or ty[:1] not in "bsu":
        return None
    bits = _int_bits(ty)
    if bits not in (16, 32, 64):
        return None
    x = _wid_value(cfg, pp, p.operands[1], wid)
    if x is None or len(x[1]) != 1:
        return None
    k = _as_type(p.operands[2][1], ty[0], bits)
    f, op, neg = x[0], _SETP_CMP[parts[1]], br.guard[1]
    taken, fall = blk.succs
    return (lambda w: op(_as_type(f(w), ty[0], bits), k) != neg), taken, fall


def _int_bits(ty):
    """The width of an integer type suffix (b32, s16, u64, ...); 0 for any other."""
    return int(ty[1:]) if ty[:1] in ("b", "s", "u") and ty[1:].isdigit() else 0


def _as_type(v, kind, bits):
    """v at the width `bits`, signed for kind "s"."""
    v &= (1 << bits) - 1
    return v - (1 << bits) if kind == "s" and v >> (bits - 1) else v


def _shr(a, b, kind, bits):
    """`shr.<kind><bits>`: arithmetic for kind "s", logical otherwise (a shift by the width
    or more shifts every bit out, as in PTX)."""
    return _as_type(a, kind, bits) >> min(b, bits) if kind == "s" else a >> b


# How LLVM lowers the direct dispatch's switch on the warp id: a test of wid itself, of a
# warpgroup (`and.b32 r, wid, -4` before `setp.eq`), of a range (`add.s32 r, wid, -k`
# before `setp.lt.u32`), of a bit (`shl.b32 r, 1, wid`, then `and` with the cases' mask);
# a jump table, which lower_switches turns into a compare chain on its index (wid - k).
_WID_OPS = {
    "mov": lambda a, kind, bits: a,
    "add": lambda a, b, kind, bits: a + b,
    "sub": lambda a, b, kind, bits: a - b,
    "and": lambda a, b, kind, bits: a & b,
    "or": lambda a, b, kind, bits: a | b,
    "xor": lambda a, b, kind, bits: a ^ b,
    "shl": lambda a, b, kind, bits: a << b if b < bits else 0,
    "shr": _shr,
}


def _wid_value(cfg, pos, op, wid, depth=6):
    """(f, shuffles) of operand op of the instruction at pos: f(w) its value (at the width
    of the instruction that computes it) in warp w, and the positions of the warp-id
    shuffles it reads (wid, or any `shfl.sync.idx` of %tid.x >> 5 if wid is None), if it
    is an immediate, such a shuffle, or computed from them by unguarded _WID_OPS of
    integer type (each definition the only one that reaches its use, _def); None
    otherwise. Exact: the caller decides each warp's branch by evaluating f."""
    if op[0] == "imm":
        return (lambda w, v=op[1]: v), frozenset()
    d = _def(cfg, *pos, op[1]) if op[0] == "reg" and depth else None
    if d is None:
        return None
    if d == wid or (wid is None and _is_wid(cfg, d)):
        return (lambda w: w), frozenset([d])
    x = _instr(cfg, d)
    calc = _WID_OPS.get(ops.mnemonic(x.opcode))
    ty = x.opcode.rsplit(".", 1)[-1]
    bits = _int_bits(ty)
    nargs = 1 if ops.mnemonic(x.opcode) == "mov" else 2
    if calc is None or bits not in (16, 32, 64) or len(x.operands) != nargs + 1:
        return None
    args = [_wid_value(cfg, d, o, wid, depth - 1) for o in x.operands[1:]]
    if any(a is None for a in args):
        return None
    fs = [a[0] for a in args]
    kind = ty[0]
    return (
        lambda w: _as_type(calc(*(_as_type(g(w), "u", bits) for g in fs), kind, bits),
                           "u", bits),
        frozenset().union(*(a[1] for a in args)),
    )  # fmt: skip


def _is_wid(cfg, pos):
    """The instruction at pos is the warp-id shuffle shfl.sync.idx(%tid.x >> 5, 0, 31,
    -1)."""
    shfl = _instr(cfg, pos)
    return bool(
        shfl
        and ops.mnemonic(shfl.opcode) == "shfl.sync.idx"
        and shfl.operands[2:] == (("imm", 0), ("imm", 31), ("imm", -1))
        and _is_warp_id(cfg, pos, shfl.operands[1])
    )


def _wid_chain(cfg, h, wid, D, nwarps):
    """{(target, links from h to it): its warps}: each worker warp follows the links'
    comparisons to its partition's target (module doc, item chain); a target reached
    through several paths has an entry per path (padding only, _direct_roles)."""
    arms: dict = {}
    for w in range(D, nwarps):
        path, b = (), h
        while True:
            t = _wid_test(cfg, b, wid)
            if t is None or b in path or (b != h and not _direct_link(cfg, b, path)):
                break
            path += (b,)
            b = t[1] if t[0](w) else t[2]
        if b == h or b in path:
            raise _no(cfg, "header", f"warp {w} does not leave the dispatch chain")
        arms.setdefault((b, path), []).append(w)
    return arms


def _direct_link(cfg, b, path):
    """b, reached from the last link of `path`, is the next link of the chain: pure
    instructions besides its branch, and the setmaxnreg of a group of partitions with a
    register limit of its own (Triton's register groups: one link per group, below the
    header's test of the group's warps)."""
    blk = cfg.blocks[b]
    return blk.preds == [path[-1]] and all(
        _pure(i) or (i.guard is None and i.opcode.startswith("setmaxnreg"))
        for i in blk.instrs[:-1]
    )


def _runs(warps):
    """The maximal runs of consecutive warps in the sorted `warps`."""
    out = []
    for w in warps:
        if out and w == out[-1][-1] + 1:
            out[-1].append(w)
        else:
            out.append([w])
    return [tuple(r) for r in out]


def _direct_roles(cfg, h, db, D, default, worker, arms):
    """The roles of a direct dispatch and its Dispatch (module doc, items forks)."""
    blocks = cfg.blocks
    ret = _ret(cfg)
    pre = _forks(cfg, cfg.entry, {default, worker}, "before the dispatch")
    side = _forks(cfg, worker, {h}, "on the worker side") if worker != h else {}
    dflt = _forks(cfg, default, set(), "in the default")
    _check_sides(cfg, db, default, worker, pre, side, "dispatch header")
    n = _direct_fork_count(cfg, dflt, ret)
    links = {u for _t, path in arms for u in path} | {h}
    fixed = {"pre-dispatch": set(pre), "worker-side": set(side),
             "default": set(dflt) - {ret}, "dispatch chain": links}  # fmt: skip
    regions = {}
    for t in dict.fromkeys(t for t, _path in arms):
        reg = regions[t] = _forks(cfg, t, set(), f"in the partition at {cfg.where(t)}")
        if reg.get(ret) != n - 1:
            got = reg.get(ret, "no")
            raise _no(cfg, "forks", f"the partition at {cfg.where(t)} reaches ret after "
                                    f"{got} fork barriers, not {n - 1}")  # fmt: skip
        if n == 4:
            _check_four_fork_worker(cfg, t, reg, ret, 1)
        fixed[f"partition at {cfg.where(t)}"] = set(reg) - {ret}
    names = list(fixed)
    for a, c in combinations(names, 2):
        if a.startswith("partition") and c.startswith("partition"):
            continue  # regions may share a tail
        if fixed[a] & fixed[c]:
            shared = cfg.where(min(fixed[a] & fixed[c]))
            raise _no(cfg, "forks", f"the {a} and {c} code share {shared}")
    pad = {t for t, reg in regions.items()
           if all(_syncs_only(i) for u in reg if u != ret for i in blocks[u].instrs)}  # fmt: skip
    for t in regions:
        paths = [a for a in arms if a[0] == t]
        if len(paths) > 1 and t not in pad:
            ws = sorted(w for a in paths for w in arms[a])
            raise _no(cfg, "chain", f"warps {ws} reach the partition at {cfg.where(t)} "
                                    "through different links")  # fmt: skip
    # A padding target reached by warps that are not consecutive (Triton's empty padding
    # regions all branch to their group's join, where LLVM sends them at once): a role per
    # run of consecutive warps, as for one reached through several links.
    parts = [(t, path, run) for (t, path), ws in arms.items()
             for run in (_runs(sorted(ws)) if t in pad else [tuple(sorted(ws))])]  # fmt: skip
    order = sorted(parts, key=lambda a: (a[0] in pad, a[2][0]))
    out = [_default_role(cfg, D, pre, db, default, dflt)]
    warps = {}
    for k, (t, path, ws) in enumerate(order):
        warps.update(dict.fromkeys(ws, k))
        own = {u: blocks[u].succs for u in regions[t]}
        succs = _worker_flow(cfg, pre, db, worker, side, path, t, own, ret)
        out.append(Role(f"partition{k}", ws, cfg.entry, succs, t in pad))
    padding = tuple(k for k, (t, _path, _ws) in enumerate(order) if t in pad)
    return out, Dispatch(D, dict(sorted(warps.items())), None, padding, db, h, True)


_CLUSTER_ARRIVE = "barrier.cluster.arrive.aligned"
_CLUSTER_WAIT = "barrier.cluster.wait.aligned"
_PAIRED_DEALLOC = "tcgen05.dealloc.cta_group::2.sync.aligned"


def _direct_fork_count(cfg, default, ret):
    n = default.get(ret)
    if n in (2, 3):
        return n
    if n != 4 or cfg.fn.directives.get("reqnctapercluster") != (2, 1, 1):
        raise _no(cfg, "forks", f"the default reaches ret after "
                                f"{'no' if n is None else n} fork barriers, not 2 or 3")  # fmt: skip
    _check_four_fork_id(cfg)
    sites = list(_fork_epoch(cfg, default, 2))
    forks = [(b, k) for b, k, i in sites if _is_fork(i)]
    if (
        len(forks) != 1
        or any(i.opcode.startswith("barrier.cluster.") for _, _, i in sites)
        or _four_fork_tail(cfg, *forks[0])
        != (
            "barrier.sync",
            _CLUSTER_ARRIVE,
            _CLUSTER_WAIT,
            _PAIRED_DEALLOC,
            "barrier.sync",
            "ret",
        )
    ):
        raise _no(cfg, "forks", "expected the default to arrive, wait, and deallocate "
                                "paired TMEM between forks 3 and 4")  # fmt: skip
    return n


def _check_four_fork_id(cfg):
    """Barrier 1 has no other users, and its rendezvous sites are not CTA-aligned."""
    for blk in cfg.blocks.values():
        for i in blk.instrs:
            mn = ops.mnemonic(i.opcode)
            if i.base not in ("bar", "barrier") or mn.startswith(
                ("barrier.cluster.", "bar.warp.")
            ):
                continue
            if mn == "barrier.sync" and _is_fork(i, mn) and i.guard is None:
                continue
            k = 1 if mn.startswith(("bar.red.", "barrier.red.")) else 0
            if i.operands[k : k + 1] not in _OTHER_BARRIER_IDS:
                raise _no(cfg, "forks", f"unsupported use of barrier 1 or an unknown "
                                        f"barrier ID at line {i.line}")  # fmt: skip


_OTHER_BARRIER_IDS = tuple((("imm", n),) for n in range(16) if n != 1)


def _fork_epoch(cfg, region, epoch):
    """Instruction positions executed with exactly `epoch` prior forks in this region."""
    for b, n in region.items():
        for k, i in enumerate(cfg.blocks[b].instrs):
            if n == epoch:
                yield b, k, i
            n += _is_fork(i)
            if n > epoch:
                break


def _four_fork_tail(cfg, b, k):
    """The operations in a straight-line teardown suffix, ignoring register budgets."""
    seen, tail = set(), []
    while b not in seen:
        seen.add(b)
        blk = cfg.blocks[b]
        for i in blk.instrs[k:]:
            mn = ops.mnemonic(i.opcode)
            if i.guard is not None and mn != _PAIRED_DEALLOC:
                return None
            if mn != "bra" and not mn.startswith("setmaxnreg."):
                tail.append(mn)
        if not blk.succs:
            return tuple(tail)
        if len(blk.succs) != 1:
            return None
        b, k = blk.succs[0], 0
    return None


def _check_four_fork_worker(cfg, start, region, ret, header_forks):
    """Every worker arrives after its work and stays at the fourth fork until teardown."""
    sites = [(b, k) for b, k, i in _fork_epoch(cfg, region, 2 - header_forks)
             if i.opcode.startswith("barrier.cluster.")]  # fmt: skip
    if len(sites) == 1:
        b, k = sites[0]
        if (b == start or ret not in _reach(cfg, start, {b})) and _four_fork_tail(
            cfg, b, k
        ) == (_CLUSTER_ARRIVE, "barrier.sync", "barrier.sync", "ret"):
            return
    raise _no(cfg, "forks", f"the partition at {cfg.where(start)} must arrive before fork 3 "
                            "on every path and then only synchronize until ret")  # fmt: skip


def _parts(cfg, h, db, default, worker, ret):
    """{block: fork barriers before it} of the pre-dispatch code, the worker side up to
    the header and the default; they and the switch loop must not overlap."""
    pre = _forks(cfg, cfg.entry, {default, worker}, "before the dispatch")
    side = _forks(cfg, worker, {h}, "on the worker side") if worker != h else {}
    gate = None
    try:
        dflt = _forks(cfg, default, set(), "in the default")
    except CfgError as e:
        gate = _gate(cfg, default, ret, e)  # item rounds, else e
        dflt = {**gate.top, **{b: n for zf in gate.zeros.values() for b, n in zf.items()},
                **gate.full_forks}  # fmt: skip
    parts = {
        "pre-dispatch": pre,
        "worker-side": side,
        "default": dflt,
        "switch loop": cfg.loops[h],
    }
    for (a, x), (c, y) in combinations(parts.items(), 2):
        if set(x) & set(y):
            shared = cfg.where(min(set(x) & set(y)))
            raise _no(cfg, "entry", f"the {a} and {c} code share {shared}")
    _check_sides(cfg, db, default, worker, pre, side, "switch loop header")
    if gate is None and dflt.get(ret) != 4:
        n = dflt.get(ret, "no")
        raise _no(
            cfg, "forks", f"the default reaches ret after {n} fork barriers, not 4"
        )
    return pre, side, dflt, gate


def _ret(cfg):
    """The block of the kernel's one ret (or exit)."""
    return next(b for b, blk in cfg.blocks.items()
                if blk.instrs and blk.instrs[-1].base in ("ret", "exit"))  # fmt: skip


def _check_sides(cfg, db, default, worker, pre, side, header):
    """Items entry and forks (both dispatches): the dispatch block db, pre-dispatch code,
    dominates both sides; no fork barrier runs before the `header`."""
    if db not in pre or not (cfg.dominates(db, default) and cfg.dominates(db, worker)):
        raise _no(cfg, "entry", f"{cfg.where(db)} does not dominate both sides")
    if any(_nforks(cfg, b) for b in [*pre, *side]):
        raise _no(cfg, "forks", f"a fork barrier before the {header}")


def _default_role(cfg, D, pre, db, default, dflt):
    """The default's Role (both dispatches): warps 0..D-1, its blocks dflt."""
    succs = _flow(cfg, pre, db, default, {b: cfg.blocks[b].succs for b in dflt})
    return Role("default", tuple(range(D)), cfg.entry, succs)


def _worker_flow(cfg, pre, db, worker, side, path, t, own, ret):
    """A worker role's successors (both dispatches): the worker side, the links of
    `path` resolved each to the next and the last to t, its region `own` and ret."""
    rest = {u: cfg.blocks[u].succs for u in side}
    rest.update(zip(path, [(u,) for u in path[1:] + (t,)]))
    rest.update(own)
    rest[ret] = ()
    return _flow(cfg, pre, db, worker, rest)


@dataclass
class _Gate:
    """A default that decides at block g whether the workers run their round (module
    doc, item rounds): the first blocks of its round side and its zero-round side, and
    {block: fork barriers before it} of the code before the decision and of each side;
    `outer`: the decisions before g on every path to it (nested `if`s around the
    warp_specialize), each (its block, the first block of its side toward g, the first
    block of its zero-round side, {block: fork barriers before it} of that side), in path
    order."""

    g: str
    full: str
    zero: str
    top: dict
    full_forks: dict
    zero_forks: dict
    outer: tuple = ()

    @property
    def zeros(self) -> dict:
        """{first block of a zero-round side: its {block: fork barriers before it}}."""
        out = {z: zf for _b, _c, z, zf in self.outer}
        out[self.zero] = self.zero_forks
        return out

    @property
    def chain(self) -> tuple:
        """((decision block, first block of its side toward the round), ...): the
        default runs the round iff it takes each of those sides (Dispatch.gate)."""
        return tuple((b, c) for b, c, _z, _zf in self.outer) + ((self.g, self.full),)


def _gate(cfg, default, ret, err):
    """The _Gate of a default whose fork barrier count depends on the path because it
    may run no round (module doc, item rounds); else raise err, the path dependence."""
    blocks = cfg.blocks
    looped = set().union(*cfg.loops.values()) if cfg.loops else set()
    found = []
    for g in _reach(cfg, default, set()):
        succs = blocks[g].succs
        if g in looped or len(succs) != 2 or succs[0] == succs[1]:
            continue
        if any(blocks[x].preds != [g] for x in succs):
            continue  # a side entered otherwise
        try:
            sides = [_forks(cfg, x, set(), "in the default") for x in succs]
        except CfgError:
            continue
        if sorted(x.get(ret) or 0 for x in sides) != [1, 4]:
            continue
        outer = _outer_gates(cfg, default, g, set(succs), ret, looped)
        stop = set(succs) | {o[2] for o in outer}
        if g != default and ret in _reach(cfg, default, stop - set(succs) | {g}):
            continue  # g not on every path of the default but the earlier exits
        try:
            top = _forks(cfg, default, stop, "in the default")
        except CfgError:
            continue
        if any(_nforks(cfg, b) for b in top):
            continue
        parts = [set(top), *map(set, sides), *(set(o[3]) for o in outer)]
        if any((x & y) - {ret} for x, y in combinations(parts, 2)) or ret in top:
            continue
        z, f = (0, 1) if sides[0][ret] == 1 else (1, 0)
        found.append(
            _Gate(g, succs[f], succs[z], top, sides[f], sides[z], tuple(outer))
        )
    if len(found) != 1:
        raise err
    return found[0]


def _outer_gates(cfg, default, g, stop, ret, looped) -> list:
    """The decisions before g (_Gate.outer): blocks outside every loop that the default
    reaches before g (without entering `stop`, g's sides) and that dominate g, ending in a
    conditional branch one of whose successors z, entered from that block alone, returns
    after one fork barrier without reaching g (an exit sequence: a zero-round side) while
    the other reaches g; in path order."""
    blocks, out = cfg.blocks, []
    for b in _reach(cfg, default, stop):
        succs = blocks[b].succs
        if (b == g or b in looped or len(succs) != 2 or succs[0] == succs[1]
                or not cfg.dominates(b, g)):  # fmt: skip
            continue
        for k, z in enumerate(succs):
            if blocks[z].preds != [b]:
                continue
            try:
                zf = _forks(cfg, z, set(), "in the default")
            except CfgError:
                continue
            if (
                zf.get(ret) == 1
                and g not in zf
                and g in _reach(cfg, succs[1 - k], set())
            ):
                out.append((b, succs[1 - k], z, zf))
                break
    return sorted(out, key=lambda o: sum(cfg.dominates(p[0], o[0]) for p in out))


def _state_map(cfg, smem, K, D, nwarps, arms, default, dflt, ret, gate=None):
    """({worker warp: state}, exit state) from the default's two rounds of stores (and,
    with a gate, its zero-round side's stores of the exit state)."""
    lo, hi = K + D, K + nwarps
    table, exit_, zero = _state_stores(cfg, smem, lo, hi, default, dflt, ret, gate)
    rounds = [("table", table), ("exit", exit_)]
    rounds += [("rounds", zero.get(z, {})) for z in (gate.zeros if gate else ())]
    for item, got in rounds:
        missing = [a - K for a in range(lo, hi) if a not in got]
        if missing:
            raise _no(cfg, item, f"the state byte of warps {missing} is not written")
    E = exit_[lo]
    for z in gate.zeros if gate is not None else ():
        if set(zero[z].values()) != {E}:
            raise _no(cfg, "rounds", f"the zero-round side ({cfg.where(z)}) writes "
                                     f"states {sorted(set(zero[z].values()))}, not the "
                                     f"exit state {E}")  # fmt: skip
    if (
        set(exit_.values()) != {E}
        or E not in arms
        or arms[E][1] != ret
        or not _exit_block(cfg.blocks[ret])
    ):
        raise _no(
            cfg,
            "exit",
            f"the exit stores write states {sorted(set(exit_.values()))},"
            " not the one state whose target is the block holding only ret (after "
            "bulk async-group waits)",
        )
    warps = {w: table[K + w] for w in range(D, nwarps)}
    bad = {w: s for w, s in warps.items() if s not in arms or arms[s][1] == ret}
    if bad:
        raise _no(cfg, "table", f"warps start in states {bad}: the exit state or none")
    return warps, E


def _region(cfg, k, t, h):
    """{block: fork barriers before it} of state k: from its target t to the back edges
    into the header h, with 2 fork barriers on every path."""
    region = _forks(cfg, t, {h}, f"in state {k}") if t != h else {}
    if not region or not set(region) <= cfg.loops[h]:
        raise _no(cfg, "forks", f"state {k} ({t}) leaves the switch loop")
    for u in region:
        n = region[u] + _nforks(cfg, u)
        if h in cfg.blocks[u].succs and n != 2:
            raise _no(
                cfg,
                "forks",
                f"state {k} reaches the header from "
                f"{cfg.where(u)} after {n} fork barriers, not 2",
            )
    return region


def _jump_table(cfg, xb):
    """(header, index of the state load, arms) of the switch loop whose brx.idx ends block
    xb. Besides the protocol's instructions, the header and xb hold only pure ones."""
    blocks = cfg.blocks
    brx = blocks[xb].instrs[-1]
    if len(blocks[xb].preds) != 1:
        raise _no(
            cfg,
            "header",
            f"the block of brx.idx at line {brx.line} has "
            f"{len(blocks[xb].preds)} predecessors",
        )
    h = blocks[xb].preds[0]
    instrs = blocks[h].instrs
    bypass = instrs[-1] if instrs else None
    if (
        xb not in cfg.loops.get(h, ())
        or bypass is None
        or bypass.base != "bra"
        or bypass.guard is None
    ):
        raise _no(
            cfg,
            "header",
            f"{cfg.where(h)} is not a switch loop header ending "
            "in the out-of-range bypass `@p bra`",
        )
    ld = _header_load(cfg, h)
    for i in blocks[xb].instrs[:-1]:
        if not _pure(i):
            raise _no(cfg, "header", f"unexpected `{i.text}` at line {i.line}")
    state, n = instrs[ld].operands[0], len(blocks[xb].succs) - 1
    cpos, cmp = _setp(cfg, h)
    if (
        bypass.guard[1]
        or not cmp
        or not cmp.opcode.startswith("setp.gt.")
        or cmp.operands[1:] != (state, ("imm", n))
        or _def(cfg, *cpos, state[1]) != (h, ld)
        or brx.operands[0] != state
        or _def(cfg, xb, len(blocks[xb].instrs) - 1, state[1]) != (h, ld)
    ):
        raise _no(
            cfg,
            "header",
            f"the bypass at line {bypass.line} is not "
            f"`@(state > {n}) bra` before brx.idx of that state",
        )
    arms = {k: ((h, xb), t) for k, t in enumerate(blocks[xb].succs)}
    # The taken side of the checked unsigned range test may itself be the terminal arm.
    taken, *fall = blocks[h].succs
    if cmp.opcode == "setp.gt.u32" and fall == [xb] and _exit_block(blocks[taken]):
        arms.update((k, ((h,), taken)) for k in range(n + 1, 256))
    return h, ld, arms


def _header_load(cfg, h):
    """The index of the state load ld.shared.b8 in the switch loop header h, after an
    optional setmaxnreg and the fork barrier; the header's other instructions but its last
    (its branch) must be pure."""
    fork = ld = None
    instrs = cfg.blocks[h].instrs
    for k, i in enumerate(instrs[:-1]):
        if i.guard is None and _is_fork(i) and fork is None:
            fork = k
        elif i.guard is None and i.opcode.startswith("setmaxnreg") and fork is None:
            pass
        elif (
            i.guard is None
            and _LD_B8.fullmatch(i.opcode)
            and fork is not None
            and ld is None
        ):
            ld = k
        elif not _pure(i):
            raise _no(cfg, "header", f"unexpected `{i.text}` at line {i.line}")
    if ld is None:
        raise _no(
            cfg,
            "header",
            f"{cfg.where(h)} lacks barrier.sync 1 followed by "
            "ld.shared.b8 of the state byte",
        )
    return ld


def _state_load(cfg, h):
    """The index of an unguarded ld.shared.b8 after an unguarded fork barrier in block h,
    or None: what marks a compare-chain dispatch's header (roles)."""
    instrs = cfg.blocks[h].instrs
    fork = next(
        (k for k, i in enumerate(instrs) if i.guard is None and _is_fork(i)), None
    )
    if fork is None:
        return None
    return next((k for k, i in enumerate(instrs) if k > fork and i.guard is None
                 and _LD_B8.fullmatch(i.opcode)), None)  # fmt: skip


def _link(cfg, b, ld):
    """(v, target, other) if block b ends in `@p bra` on p = (s == v) or (s != v), s the
    state the instruction at position ld loads: target is b's successor when s == v;
    else None."""
    blk = cfg.blocks[b]
    br = blk.instrs[-1] if blk.instrs else None
    if br is None or br.base != "bra" or br.guard is None or len(blk.succs) != 2:
        return None
    pp, p = _setp(cfg, b)
    parts = p.opcode.split(".") if p else []
    if not (
        p
        and parts[1] in ("eq", "ne")
        and p.operands[1][0] == "reg"
        and p.operands[2][0] == "imm"
        and _def(cfg, *pp, p.operands[1][1]) == ld
    ):
        return None
    taken, fall = blk.succs
    if (parts[1] == "eq") != br.guard[1]:
        return p.operands[2][1], taken, fall
    return p.operands[2][1], fall, taken


def _compare_chain(cfg, h, ld):
    """{state: (links from the header h to the one deciding it, target)} of the compare
    chain the header h starts (module doc, item header); the first link comparing a value
    decides it."""
    _header_load(cfg, h)
    arms, path, b = {}, (h,), h
    while True:
        v, t, b = _link(cfg, b, (h, ld))
        if not 0 <= v < 256:
            raise _no(cfg, "header", f"the chain compares the state byte with {v}")
        arms.setdefault(v, (path, t))
        blk = cfg.blocks[b]
        if b in path or _link(cfg, b, (h, ld)) is None:
            return arms  # the bypass: no role runs it
        bad = [i for i in blk.instrs[:-1] if not _pure(i)]
        if len(blk.preds) != 1 or bad:
            why = f"`{bad[0].text}`" if bad else f"{len(blk.preds)} predecessors"
            raise _no(cfg, "header", f"the chain link {cfg.where(b)} has {why}")
        path += (b,)


def _pure(i):
    """i only computes a register (op table class "value"): harmless to run again."""
    try:
        return ops.classify(i)[0] == "value"
    except ops.UnknownInstruction:
        return False


def _entry(cfg, h, nwarps):
    """(dispatch block, D, position of the wid shfl, default side, worker side): the
    first conditional branch on the dominator path to the header must be on wid < D."""
    blocks = cfg.blocks
    path, b = [], h
    while b != cfg.entry:
        b = cfg.idom[b]
        path.append(b)
    db = next((b for b in reversed(path) if len(blocks[b].succs) == 2), None)
    if db is None:
        raise _no(cfg, "entry", f"no conditional branch dominates {cfg.where(h)}")
    br = blocks[db].instrs[-1]
    pp, p = _setp(cfg, db)
    parts = p.opcode.split(".") if p else []
    if not (
        p
        and parts[1] in ("lt", "ge")
        and p.operands[1][0] == "reg"
        and p.operands[2][0] == "imm"
    ):
        raise _no(cfg, "entry", f"the branch at line {br.line} is not on wid < D")
    wid = _def(cfg, *pp, p.operands[1][1])
    if not _is_wid(cfg, wid):
        raise _no(
            cfg,
            "entry",
            f"the branch at line {br.line} compares "
            f"{p.operands[1][1]}, not shfl.sync.idx(%tid.x >> 5, 0)",
        )
    D = p.operands[2][1]
    if nwarps is None or not 0 < D < nwarps:
        raise _no(
            cfg,
            "entry",
            f"wid < {D} with .reqntid "
            f"{cfg.fn.directives.get('reqntid')}: no 1-D block with warps beyond D",
        )
    taken, fall = blocks[db].succs
    lt_taken = (parts[1] == "lt") != br.guard[1]
    default, worker = (taken, fall) if lt_taken else (fall, taken)
    if h in _reach(cfg, default, {db}) or h not in _reach(cfg, worker, {db}):
        raise _no(
            cfg,
            "entry",
            f"the side of line {br.line} taken when wid < {D} "
            f"({cfg.where(default)}) is not the one apart from the switch loop",
        )
    return db, D, wid, default, worker


def _is_warp_id(cfg, pos, op):
    """op (an operand at position pos) = %tid.x >> 5, possibly through a mov."""
    spos = _def(cfg, *pos, op[1]) if op[0] == "reg" else None
    shr = _instr(cfg, spos)
    if not (
        shr and ops.mnemonic(shr.opcode) == "shr" and shr.operands[2] == ("imm", 5)
    ):
        return False
    t = shr.operands[1]
    if t[0] == "reg":
        mov = _instr(cfg, _def(cfg, *spos, t[1]))
        t = mov.operands[1] if mov and ops.mnemonic(mov.opcode) == "mov" else t
    return t == ("sreg", "%tid.x")


def _state_base(cfg, h, ld, wid):
    """(smem symbol, K) of the state byte load ld.shared.b8 [smem + wid + K]."""
    load = cfg.blocks[h].instrs[ld]
    addr = _lin(cfg, h, ld, load.operands[1], wid)
    syms = [t for t in addr or () if t not in ("", "%wid")]
    if not addr or addr.get("%wid") != 1 or len(syms) != 1 or addr[syms[0]] != 1:
        raise _no(
            cfg,
            "header",
            f"the state byte load at line {load.line} is not [smem + wid + K]",
        )
    return syms[0], addr[""]


def _state_stores(cfg, smem, lo, hi, default, dflt, ret, gate=None):
    """({byte: state} stored before the default's first fork barrier, {byte: state}
    stored after its second and before its fourth, {first block of a gate's zero-round
    side: {byte: state} stored on it}), from the st.shared to smem + constant overlapping
    [lo, hi);
    CfgError for any other such store. With a gate, the first two are the round side's
    and "on every path" is of that side."""
    rounds = ({}, {}, {})
    for b, blk in cfg.blocks.items():
        for k, i in enumerate(blk.instrs):
            if ops.mnemonic(i.opcode) != "st.shared":
                continue
            addr = _lin(cfg, b, k, i.operands[0], None)
            if addr is None or set(addr) != {"", smem} or addr[smem] != 1:
                continue  # not smem + constant (see the module's ceiling)
            vec = re.search(r"\.v(\d)\.", i.opcode)
            size = parse.type_bytes(i.opcode.split(".")[-1]) * int(vec[1] if vec else 1)
            span = range(max(addr[""], lo), min(addr[""] + size, hi))
            if not span:
                continue
            start, forks = _store_side(gate, b, default, dflt)
            n = (
                forks[b] + sum(_is_fork(x) for x in blk.instrs[:k])
                if b in forks
                else None
            )
            item, why = _store_item(
                gate, start, default, n, _store_fault(cfg, i, n, b, start, ret)
            )
            if why:
                msg = f"`{i.text}` at line {i.line} writes the state bytes {why}"
                raise _no(cfg, item, msg)
            got = (rounds[2].setdefault(start, {})
                   if gate is not None and start in gate.zeros else rounds[n > 0])  # fmt: skip
            vals = _immediates(i.operands[1])  # not None: _store_fault
            k = size // len(vals)
            data = b"".join((v % (1 << 8 * k)).to_bytes(k, "little") for v in vals)
            for a in span:
                if a in got:
                    raise _no(
                        cfg, item, f"state byte {a} written twice (line {i.line})"
                    )
                got[a] = data[a - addr[""]]
    return rounds


def _store_side(gate, b, default, dflt):
    """(the first block of the part of the default holding block b, its {block: fork
    barriers before it}): the default's, or with a gate a zero-round or its round side's."""
    for z, zf in gate.zeros.items() if gate is not None else ():
        if b in zf:
            return z, zf
    if gate is not None and b in gate.full_forks:
        return gate.full, gate.full_forks
    return default, dflt


def _store_item(gate, start, default, n, why):
    """(protocol item, fault or None) of a state store after n fork barriers of the part
    of the default starting at `start` (_store_side), whose fault so far is `why`."""
    if gate is not None and start in gate.zeros:
        return "rounds", why
    if gate is not None and start == default and n is not None:
        return "table", "before the decision whether the workers run a round"
    return ("exit" if n is not None and n >= 2 else "table"), why


def _store_fault(cfg, i, n, b, default, ret):
    """Why store i (in block b, after n fork barriers of the default, or of the gate's
    side `default` starts; None outside the default) to the state bytes breaks the
    protocol, or None."""
    if n is None:
        return "outside the default"
    if n not in (0, 2, 3):
        return f"after {n} fork barriers"
    if i.guard is not None:
        return "under a guard"
    if _immediates(i.operands[1]) is None:
        return "not as an immediate"
    if b != default and ret in _reach(cfg, default, {b}):
        return "not on every path"
    return None


def _immediates(op):
    """The values of an immediate store operand, or of a vector of immediates (LLVM
    merges adjacent state stores into `st.shared.v2.b32 [..], {imm, imm}`), in memory
    order; None if any is not an immediate."""
    xs = op[1] if op[0] == "vec" else (op,)
    return [x[1] for x in xs] if all(x[0] == "imm" for x in xs) else None


def _flow(cfg, pre, db, first, rest):
    """A role's successors: the pre-dispatch blocks, the dispatch branch resolved to
    `first`, then rest (block -> successors); in text order."""
    succs = {b: cfg.blocks[b].succs for b in pre}
    succs[db] = (first,)
    succs.update(rest)
    return {b: succs[b] for b in cfg.blocks if b in succs}


def _to(succs, frm, to):
    return tuple(to if s == frm else s for s in succs)


_FORK_BARRIERS = ("bar.sync", "barrier.sync", "barrier.sync.aligned")


def _is_fork(i, mn: str | None = None):
    """i is a fork barrier: barrier 1 over the whole CTA (no thread count) in any spelling
    the op table admits; interp.py counts the same instructions (for every one it
    executes: the operand test first, then the mnemonic, `mn` if the caller has it)."""
    return (
        i.operands == (("imm", 1),)
        and (mn if mn is not None else ops.mnemonic(i.opcode)) in _FORK_BARRIERS
    )


def _nforks(cfg, b):
    n = 0
    for i in cfg.blocks[b].instrs:
        if _is_fork(i):
            if i.guard is not None:
                raise _no(cfg, "forks", f"guarded fork barrier at line {i.line}")
            n += 1
    return n


def _exit_block(blk) -> bool:
    """The exit state's target (item exit): `ret`, after only bulk async-group waits
    (`cp.async.bulk.wait_group{.read} N`, N an immediate, unguarded). Every role ends
    there (the workers' back edges into the header are redirected to it, Role.succs), so
    each runs the waits last, as on the GPU, where the workers reach it through the
    header's second pass and the default after its last fork barrier: a wait completes
    the role's own bulk groups (bulk.py: a `bulk_wait` event of the P1 passes; the P0
    pass drops it)."""
    *waits, last = blk.instrs or [None]
    return (
        last is not None
        and last.base == "ret"
        and last.guard is None
        and all(
            i.guard is None
            and i.opcode
            in ("cp.async.bulk.wait_group", "cp.async.bulk.wait_group.read")
            and len(i.operands) == 1
            and i.operands[0][0] == "imm"
            for i in waits
        )
    )


def _syncs_only(i):
    """i only synchronizes: a fork barrier, setmaxnreg, an unconditional bra, or a
    cluster barrier (2-CTA kernels end every worker region with barrier.cluster.arrive,
    padding included)."""
    return (
        _is_fork(i)
        or i.opcode.startswith("setmaxnreg")
        or (i.guard is None and i.opcode.startswith("barrier.cluster."))
        or (i.base == "bra" and i.guard is None)
    )


def _reach(cfg, start, stop):
    seen, todo = {start}, [start]
    while todo:
        for s in cfg.blocks[todo.pop()].succs:
            if s not in seen and s not in stop:
                seen.add(s)
                todo.append(s)
    return seen


def _forks(cfg, start, stop, what):
    """{block: fork barriers executed before it} over the blocks reachable from start
    without entering stop; CfgError if a count depends on the path."""
    count, todo = {start: 0}, [start]
    while todo:
        b = todo.pop()
        n = count[b] + _nforks(cfg, b)
        for s in cfg.blocks[b].succs:
            if s in stop:
                continue
            if s not in count:
                count[s] = n
                todo.append(s)
            elif count[s] != n:
                raise _no(
                    cfg,
                    "forks",
                    f"{what}, the fork barriers executed before "
                    f"{cfg.where(s)} depend on the path ({count[s]} or {n})",
                )
    return count


# ---------------------------------------------------------------------------- dataflow

# Opcodes whose first operand is read, not written (but barrier.red's is its result).
_READS_FIRST = ("brx", "bar.", "barrier", "nanosleep", "tcgen05.dealloc")
_BAR_RED = ("bar.red.", "barrier.red.")
# Opcodes whose second operand is written too: tcgen05.ld.red's reduction of the loaded
# values (ISA: tcgen05.ld).
_SECOND_TOO = ("tcgen05.ld.red.",)


def _dests(i):
    """Registers i may write: those of its first operand (tcgen05.ld.red: of its second
    too, the reduction's). Taking a read for a write only makes a match fail, never
    succeed. Memoized in a parse.Instr's `memo`."""
    memo = getattr(i, "memo", None)
    r = None if memo is None else memo.get("dests")
    if r is None:
        r = _first_regs(i)
        if memo is not None:
            memo["dests"] = r
    return r


def _first_regs(i) -> tuple:
    if not i.operands or (
        i.opcode.startswith(_READS_FIRST) and not i.opcode.startswith(_BAR_RED)
    ):
        return ()
    ops_ = i.operands[:2] if i.opcode.startswith(_SECOND_TOO) else i.operands[:1]
    regs = [
        o
        for op in ops_
        for o in (
            op[1] if op[0] in ("vec", "list") else op[1:] if op[0] == "pair" else (op,)
        )
    ]
    return tuple(o[1] for o in regs if o[0] == "reg")


def _def(cfg, b, k, reg):
    """Position (block, index) of the definition of reg that reaches instruction k of
    block b: the latest one before it in b or, up a chain of single predecessors, in
    theirs; else the only definition in the function if its block strictly dominates b.
    None otherwise, or if that definition is guarded (it may not execute)."""
    use, seen = b, set()
    while b not in seen:
        seen.add(b)
        instrs = cfg.blocks[b].instrs
        for j in range(k - 1, -1, -1):
            if reg in _dests(instrs[j]):
                return (b, j) if instrs[j].guard is None else None
        if len(cfg.blocks[b].preds) != 1:
            break
        b = cfg.blocks[b].preds[0]
        k = len(cfg.blocks[b].instrs)
    defs = cfg.defs.get(reg, ())
    if len(defs) != 1 or defs[0][0] == use or not cfg.dominates(defs[0][0], use):
        return None
    return defs[0] if _instr(cfg, defs[0]).guard is None else None


def _instr(cfg, pos):
    return cfg.blocks[pos[0]].instrs[pos[1]] if pos else None


def _setp(cfg, b):
    """(position, instruction) of the `setp.cmp p, a, b` defining the guard of the
    branch ending block b (module doc, roles); (None, None) if it is defined otherwise,
    like by a pair `setp p|q` or a `setp.cmp.bop p, a, b, c` (combining with c)."""
    instrs = cfg.blocks[b].instrs
    pos = _def(cfg, b, len(instrs) - 1, instrs[-1].guard[0])
    p = _instr(cfg, pos)
    if not p or p.base != "setp" or p.operands[0][0] != "reg" or len(p.operands) != 3:
        return None, None
    return pos, p


def _lin(cfg, b, k, op, wid, depth=8):
    """Operand op of instruction k of block b as {symbol: coefficient, "%wid":
    coefficient, "": constant} through mov and add, "%wid" being the result of the
    instruction at position wid; None if it is anything else."""
    kind = op[0]
    if kind == "imm":
        return {"": op[1]}
    if kind == "sym":
        return {op[1]: 1, "": 0}
    if kind == "mem":
        base = _lin(cfg, b, k, op[1], wid, depth)
        return base and {**base, "": base[""] + op[2]}
    pos = _def(cfg, b, k, op[1]) if kind == "reg" and depth else None
    if pos is None:
        return None
    if pos == wid:
        return {"%wid": 1, "": 0}
    x = _instr(cfg, pos)
    m = ops.mnemonic(x.opcode)
    if (m, len(x.operands)) not in (("mov", 2), ("add", 3)):
        return None
    out = {"": 0}
    for o in x.operands[1:]:
        t = _lin(cfg, *pos, o, wid, depth - 1)
        if t is None:
            return None
        for key, v in t.items():
            out[key] = out.get(key, 0) + v
    return out
