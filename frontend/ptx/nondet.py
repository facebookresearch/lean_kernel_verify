# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""P2-3 "no nondeterministic stored values": the nondet pass of the PTX frontend.

    analyze(cfg, locs, shared=()) -> {id(store instr): (origin, certain)}

Which global stores and reductions write a value derived from a nondeterministic source
(references/specs.md "P2-3"). Under policy `det` (a P0 KIR of a case with `determinism`,
references/kir.md change 51) the translator tags their KIR events `nondet` (and
`nondet_maybe` where `certain` is false) and Lean decides P2-3 on the events an input
executes.

Sources: the result of an `atom` (any state space: its old value depends on the order of
the other threads' atomics); a value read from a timer (ops.TIMERS, which the barrier pass
shares), %smid, %gridid or a performance counter (%pm0..%pm7, %pm0_64..%pm7_64): PTX ISA,
they differ between runs. In a kernel with Cluster Launch Control
(`clusterlaunchcontrol.*`) also %ctaid: the tiles a CTA works on depend on the schedule, so a
value of its launch id is not a value of its tile; that source counts only on every path
(a tile id is %ctaid on the first tile and a CLC response's later, some paths only: no
finding), a limit.

Flow: a forward dataflow over the function's CFG with two sets per point, `may` (derived from
a source on some path) and `must` (on every path): union and intersection at a join; their
keys are registers and shared-memory cells. An instruction's destinations are derived from
what it reads (regions.reads_of without the guard: operands and address bases) and, for an
`ld.shared` of a cell, from the cell. A guarded instruction keeps its old value where the
guard is false, so a destination is `must` if the guard is, or if the value and the old value
both are, and `may` if any of them is; a value that is `must` where guard g holds is recorded
as such (`under`), and an instruction guarded by the same g (the guard register not written
in between) reads it as `must`: Triton's scalar atomics run `@p atom` then `@p st.shared`.
A `selp` / `slct` is `must` only if both arms are or its condition is.

Shared memory: an `st.shared` / `ld.shared` whose address is a shared symbol plus a constant
(directly, or a register the function defines once as `mov r, sym` or as such a register plus
a constant) names cells (symbol, byte offset, element bytes), one per vector element: a store
sets its cells' state to its value's (a guarded store: its value's where the guard holds;
the cell is taken to hold that thread's value, as when some thread's guard holds, otherwise
it holds no value the kernel defined) and drops what it overlaps of other cells from `must`;
a load reads its cells. Any other write that may reach shared memory (a store, atomic or
reduction not to global, local or parameter space, cp.*, stmatrix, mbarrier, tensormap,
clusterlaunchcontrol, tcgen05) drops every cell from `must`. This follows Triton's broadcast
of a scalar atomic's result (`st.shared`, `bar.sync`, `ld.shared`); a value passed between
roles, through global memory or through an address the pass does not resolve is not followed
(a limit: references/specs.md "P2-3"). Branches carry nothing: a branch on data is refused by
the translator (interp.py), so control dependence cannot reach a store.

A store's value registers: `st` operands after the address, `red` after the address,
`atom` after its result and address. Shared, local and parameter stores are not findings.
"""

import re
from types import SimpleNamespace

from . import cfg as C, ops, regions as R

SOURCE_SREGS = frozenset(
    ops.TIMERS + ("%smid", "%gridid")
    + tuple(f"%pm{k}" for k in range(8)) + tuple(f"%pm{k}_64" for k in range(8))
)  # fmt: skip
CLC_SREGS = frozenset({"%ctaid.x", "%ctaid.y", "%ctaid.z"})
_LOCAL_SPACES = (".shared", ".local", ".param")
_OTHER_SPACES = (".global", ".local", ".param")
# instructions that may write shared memory besides st/atom/red (their state space decides)
_SMEM_WRITERS = (
    "cp",
    "stmatrix",
    "mbarrier",
    "tensormap",
    "clusterlaunchcontrol",
    "tcgen05",
)
_ELEM = re.compile(r"\.[busf](\d+)$")


def _plain_reads(i) -> set:
    """Registers i reads for its value: reads_of without its guard."""
    return R.reads_of(SimpleNamespace(operands=i.operands, guard=None, opcode=i.opcode))


def _source(i, loc: str, sregs, atoms: bool) -> str | None:
    """The origin if i's destinations are a source (module doc)."""
    if atoms and i.opcode.startswith("atom"):
        return f"the result of {i.opcode} at {loc}"
    for op in i.operands:
        if op[0] == "sreg" and op[1] in sregs:
            clc = " in a kernel with CLC" if op[1] in CLC_SREGS else ""
            return f"{op[1]} at {loc}{clc}"
    return None


def _values(i) -> list:
    """The value registers of a global store or reduction (module doc), else []."""
    base = i.opcode.split(".")[0]
    if base not in ("st", "red", "atom") or any(s in i.opcode for s in _LOCAL_SPACES):
        return []
    return _regs(i.operands[2:] if base == "atom" else i.operands[1:])


def _regs(ops_) -> list:
    out = []
    for op in ops_:
        for x in op[1] if op[0] == "vec" else [op]:
            if x[0] == "reg":
                out.append(x[1])
    return out


def _addresses(cfg, shared) -> dict:
    """{register: (shared symbol, byte offset)} of the registers the function defines once,
    as `mov r, sym` of a shared symbol or as `add r, q, imm` of such a register q."""
    defs: dict = {}
    for b in cfg.blocks.values():
        for i in b.instrs:
            for d in C._dests(i):
                defs.setdefault(d, []).append(i)
    out: dict = {}
    changed = True
    while changed:
        changed = False
        for r, ds in defs.items():
            if r in out or len(ds) != 1 or ds[0].guard is not None:
                continue
            i, ops_ = ds[0], ds[0].operands
            base = i.opcode.split(".")[0]
            if (
                base == "mov"
                and len(ops_) == 2
                and ops_[1][0] == "sym"
                and ops_[1][1] in shared
            ):
                out[r], changed = (ops_[1][1], 0), True
            elif base == "add" and len(ops_) == 3 and ops_[1][0] == "reg" and ops_[1][1] in out \
                    and ops_[2][0] == "imm":  # fmt: skip
                s, o = out[ops_[1][1]]
                out[r], changed = (s, o + ops_[2][1]), True
    return out


def _cells(i, mem_op, addrs: dict, shared, n: int) -> list | None:
    """The cells (symbol, offset, bytes) of the n elements an st/ld.shared i accesses at
    `mem_op`, None if its address is not resolved."""
    if mem_op[0] != "mem" or mem_op[3] is not None:
        return None
    base = mem_op[1]
    if base[0] == "sym" and base[1] in shared:
        s, o = base[1], 0
    elif base[0] == "reg" and base[1] in addrs:
        s, o = addrs[base[1]]
    else:
        return None
    m = _ELEM.search(i.opcode)
    if m is None:
        return None
    w = int(m.group(1)) // 8
    return [(s, o + mem_op[2] + k * w, w) for k in range(n)]


def _writes_shared(i) -> bool:
    base = i.opcode.split(".")[0]
    if base in ("st", "atom", "red"):
        return not any(s in i.opcode for s in _OTHER_SPACES)
    return base in _SMEM_WRITERS


class _State:
    """may: key -> origin; must: keys; under: key -> the guard where it is `must`."""

    def __init__(self, may=None, must=None, under=None):
        self.may, self.must, self.under = (
            dict(may or {}),
            set(must or ()),
            dict(under or {}),
        )

    def copy(self):
        return _State(self.may, self.must, self.under)

    def join(self, o):
        return _State({**self.may, **o.may}, self.must & o.must,
                      {k: g for k, g in self.under.items() if o.under.get(k) == g})  # fmt: skip

    def same(self, o) -> bool:
        return (
            self.may.keys() == o.may.keys()
            and self.must == o.must
            and self.under == o.under
        )

    def certain(self, k, guard) -> bool:
        return k in self.must or (guard is not None and self.under.get(k) == guard)

    def set(self, k, origin, must: bool, under=None) -> None:
        if origin is not None:
            self.may[k] = origin
        else:
            self.may.pop(k, None)
        (self.must.add if must else self.must.discard)(k)
        if under is not None and not must:
            self.under[k] = under
        else:
            self.under.pop(k, None)

    def drop_must(self, keep) -> None:
        """Drops the cells not kept from `must` and `under`."""
        for k in [
            k
            for k in self.must | set(self.under)
            if isinstance(k, tuple) and not keep(k)
        ]:
            self.must.discard(k)
            self.under.pop(k, None)


def _step(i, st: _State, loc: str, sregs, atoms: bool, addrs: dict, shared) -> None:  # noqa: C901
    """Instruction i's transfer, in place (module doc)."""
    g = i.guard
    base = i.opcode.split(".")[0]
    shared_op = ".shared" in i.opcode and base in ("st", "ld")
    if base == "st" and shared_op:  # a store to cells
        regs = [x for op in i.operands[1:] for x in (op[1] if op[0] == "vec" else [op])]
        cells = _cells(i, i.operands[0], addrs, shared, len(regs))
        if cells is None:
            st.drop_must(lambda k: False)
            return
        for (s, o, w), x in zip(cells, regs):
            st.drop_must(lambda k, s=s, o=o, w=w: k[0] != s or k[1] + k[2] <= o or o + w <= k[1]
                         or k == (s, o, w))  # fmt: skip
            r = x[1] if x[0] == "reg" else None
            origin = st.may.get(r) if r else None
            sure = r is not None and st.certain(r, g)
            if g is None:
                st.set((s, o, w), origin, sure)
            else:  # the cell holds the storing thread's value (module doc)
                st.set((s, o, w), origin or st.may.get((s, o, w)), sure)
        return
    if _writes_shared(i):
        st.drop_must(lambda k: False)
    ds = C._dests(i)
    if not ds:
        return
    src = _source(i, loc, sregs, atoms)
    reads = list(_plain_reads(i))
    hit = next((st.may[r] for r in reads if r in st.may), None)
    hit_must = any(st.certain(r, g) for r in reads)
    if base == "ld" and shared_op:
        cells = _cells(i, i.operands[1], addrs, shared, len(_regs(i.operands[:1])))
        for c in cells or ():
            hit = hit or st.may.get(c)
            hit_must = hit_must or st.certain(c, g)
    if i.opcode.startswith(("selp", "slct")) and len(i.operands) == 4:
        # d = c ? a : b: on every path only if both arms are, or the condition is
        a, b, c = (op[1] if op[0] == "reg" else None for op in i.operands[1:])
        hit_must = (st.certain(a, g) and st.certain(b, g)) or st.certain(c, g)
    val_must = src is not None or hit_must  # the value written where the guard holds
    for d in ds:
        origin = src or hit or (st.may.get(g[0]) if g else None)
        if g is None:
            st.set(d, origin, val_must)
        else:
            now_must = g[0] in st.must or (val_must and d in st.must)
            st.set(d, origin or st.may.get(d), now_must, g if val_must else None)
        # a guard register written: what was `must` under it no longer is
        for k in [k for k, gg in st.under.items() if gg[0] == d and k != d]:
            del st.under[k]


def _run(cfg, locs: dict, shared, sregs, atoms: bool) -> dict:
    addrs = _addresses(cfg, shared)
    entry_in = {cfg.entry: _State()}  # block -> state on entry
    work = [cfg.entry]
    while work:
        b = work.pop()
        st = entry_in[b].copy()
        for i in cfg.blocks[b].instrs:
            _step(i, st, locs.get(id(i), "unknown"), sregs, atoms, addrs, shared)
        for s in cfg.blocks[b].succs:
            old = entry_in.get(s)
            new = st.copy() if old is None else old.join(st)
            if old is None or not new.same(old):
                entry_in[s] = new
                work.append(s)
    out = {}
    for b, st0 in entry_in.items():
        st = st0.copy()
        for i in cfg.blocks[b].instrs:
            vals = _values(i)
            hit = [r for r in vals if r in st.may]
            if hit:
                out[id(i)] = (st.may[hit[0]], any(st.certain(r, i.guard) for r in vals))
            _step(i, st, locs.get(id(i), "unknown"), sregs, atoms, addrs, shared)
    return out


def analyze(cfg, locs: dict, shared=frozenset()) -> dict:
    """{id(instr): (origin, certain)} of the global stores whose value derives from a
    source (module doc); `shared`: the module's shared symbols."""
    out = _run(cfg, locs, shared, SOURCE_SREGS, True)
    if any(
        i.opcode.startswith("clusterlaunchcontrol")
        for b in cfg.blocks.values()
        for i in b.instrs
    ):
        for k, (origin, certain) in _run(cfg, locs, shared, CLC_SREGS, False).items():
            if certain and k not in out:
                out[k] = (origin, True)
    return out
