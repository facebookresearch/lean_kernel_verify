# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""P0-6 witness pass: one execution of the barrier pass's model (references/kir.md change 23).

    witness_translator(), witness_memory(): the translator and memory classes nbar.py's
    driver uses for the witness KIR of a variant (nbar.translate, `witness`).

The barrier pass (nbar.py) leaves an `nb_open` undecided when it lies in a repeated region
(`nb_rep`: a branch or loop on a value uniform over the role that the model does not fix),
because the region may run no pass. Such values often come through global memory: a spin
loop accepts the value another role or CTA stored, which that one computed from a fetch-add
(a ticket, a claimed work item). For a variant with such an nb_open (Facts.rep_blocked) the
driver translates the PTX once more, with this module's classes, into a witness KIR: the
same roles, barrier events and classification, in ONE execution the model admits, in which
values the barrier pass leaves unknown are fixed:

* a claim (a fetch-add of a sync word whose result register is written, by one thread of
  the role, under control the run fixes, by at most one CTA per cluster: a condition on the
  cluster rank) reads its turn in the representative schedule (`gclaim`, kir.md change 18:
  the claiming CTAs claim in turn, checked in Lean to be an outcome of the fetch-adds that
  agrees with the run's cross-CTA order; the words where it is not are left out);
* a store of a fixed value to a sync word, the same word and value in every thread that
  executes it, is a `gsig`;
* the value a spin loop on one sync word accepts (as nbar.py publishes it: the loop's exit
  test on a strong load of a uniform address) is the value of a store that the test
  accepts (`gtake`, its test the loop's exit condition as a function of the loaded value):
  the published-value assumption (trust item 7: the producer publishes that value once);
* a warp-specialize capture (interp.py's) of a value made from takes reaches the workers,
  which take the same word with the same test (the published value, again);
* a branch on `a & d` or `a | d` (predicates) with `a` fixed and `d` not is decided where
  `a` decides it (`a` false, resp. true); elsewhere the role stops there (a KIR `assume`
  false: the run does not fix that branch, so that CTA's role ends its part of the run);
* a register that a branch on a uniform condition leaves exact in one arm and data in the
  other is a select of an `unknown` variable: exact where the exact arm ran (another CTA's
  path, e.g. a non-leader's, holds the unknown one, and a role that uses it stops);
* a branch on data that may leave a loop translated exactly stops the role where a uniform
  condition of the loop body guards it; where none does, the loop is translated by classes
  (every CTA that runs it would stop);
so the regions on those values become exact KIR control and their barriers count as the
barrier pass counts them outside repeated regions. Writes of sync words the run does not fix
(atomics other than claims, reductions, stores of other values, and every write of a sync
word under control the run does not fix: inside a repeated or divergent region, a loop
translated by classes, a branch or predicate on data) are `gdirty` where their word is a
value of the launch alone (parameters, program id, constants), emitted at the start of the
role (the run reads no value of such a word: Lean's claims and takes of it have none);
elsewhere they are not seen, which the witness run's trust item states. Everything else is
what the barrier pass makes it, so the witness KIR's PASS says nothing: Lean evaluates it
(Eval.lean evalWitness) and lkv.py counts its certain FAILs only.
"""

import dataclasses
import re

from . import cfg as C, cluster, expr as E, interp, mem as M, nbar, ops, regions as R

_FALSE = {"e": "const", "w": 1, "v": 0}
# The roles' writes of a sync word the run does not fix: at most this many words per role
# (the rest are not seen: trust item 7).
_DIRTY_MAX = 4096


@dataclasses.dataclass(frozen=True)
class Partial(nbar.NbData):
    """`a & d` / `a | d` of predicates with `a` exact and `d` data: data, except that where
    `known` (a) is `dec` the result is `res` (0 for and, 1 for or; `not` flips it)."""

    known: tuple | None = None
    dec: int = 0
    res: int = 0


def _or_zero(c) -> list:
    """The conjuncts of c, `(a | b) == 0` split into `a == 0` and `b == 0` (the mask of
    `if (tid | rank) == 0`: one thread of one CTA of the cluster)."""
    if c[0] == "bin" and c[2] == "and" and c[1] == 1:
        return _or_zero(c[3]) + _or_zero(c[4])
    # (a cmp node is ("cmp", op, a, b))
    if (c[0] == "bin" and c[2] == "xor" and E.is_const(c[4], 1) and c[3][0] == "cmp"
            and c[3][1] == "ne"):  # fmt: skip
        c = E.cmp("eq", c[3][2], c[3][3])  # !(a != b)
    if c[0] == "cmp" and c[1] == "eq" and E.is_const(c[3], 0):
        a = c[2]
        if a[0] == "bin" and a[2] == "or":
            z = E.const(0, E.width(a))
            return _or_zero(E.cmp("eq", a[3], z)) + _or_zero(E.cmp("eq", a[4], z))
    return [] if E.is_const(c, 1) else [c]


def _rank_eq(c, rank) -> bool:
    """c is `rank == k` (or `!(rank != k)`) for a constant k."""
    neg = False
    if c[0] == "bin" and c[2] == "xor" and E.is_const(c[4], 1):
        c, neg = c[3], True
    if c[0] != "cmp" or c[1] != ("ne" if neg else "eq"):
        return False
    return (c[2] is rank and E.is_const(c[3])) or (c[3] is rank and E.is_const(c[2]))


class _MemoryW(nbar._Memory):
    """nbar.py's memory with the witness run's sync words: claims, stores and the writes
    the run does not fix (module doc); every other access as in the barrier pass."""

    def execute(self, tr, i, mn: str) -> None:
        kind = _sync_kind(mn)
        hit = None
        if kind is not None:
            hit = self.sync_access(tr, i, i.operands[1 if kind == "atom" else 0])
        if hit is None:
            super().execute(tr, i, mn)
        elif hit[2] == 1:
            tr.w_access(i, mn, kind, hit[0], hit[1], hit[3])
        else:  # a write of several words: none of them fixed
            for k in range(hit[2]):
                tr.w_dirty(i, hit[0], E.bin("add", hit[1], E.const(k, E.width(hit[1]))))
            for r in R.dests(i):
                tr.env[r] = nbar.NbData(f"{i.opcode} at {tr.where(i)}", "t", True)

    def word(self, tr, i, op):
        """(tensor, element offset, word width) of a one-word access of a sync tensor at
        address operand `op` of i (a load's), else None."""
        hit = self.sync_access(tr, i, op)
        return None if hit is None or hit[2] != 1 else (hit[0], hit[1], hit[3])

    def sync_access(self, tr, i, op):
        """(tensor, element offset, words, word width) of an access of a sync tensor at
        address operand `op` of i, else None (another tensor, shared memory, an address of
        no tensor); one the pass cannot map to whole words is refused (no witness KIR)."""
        sync = self.policy.get("nb_sync") or {}
        if op[0] != "mem":
            return None
        try:
            a = self.address(tr, op)
        except interp.Unsupported:
            return None
        p = None if isinstance(a, interp.Data) else M.peel(a)
        if p is None or not p[0][2].startswith("%g:") or p[0][2][3:] not in sync:
            return None
        vec = re.search(r"\.v(\d)", i.opcode)
        nbytes = max(1, _mem_bits(i.opcode) // 8) * (int(vec.group(1)) if vec else 1)
        try:
            g = self._access(tr, i, tr.as_int(a, "a global address"), nbytes)
        except interp.Unsupported as e:
            tr.fail(i, f"an access of sync tensor {p[0][2][3:]} the witness pass cannot map "
                       f"to its words ({e})")  # fmt: skip
        return None if g is None else (g[0], g[1], g[2], sync[g[0]])


def _mem_bits(opcode: str) -> int:
    """The bits of an access's element type (b/s/u/f 8 to 128), 32 if it names none."""
    m = re.search(r"\.[bsuf](8|16|32|64|128)\b", opcode)
    return int(m.group(1)) if m else 32


def _spin_shape(node) -> tuple | None:
    """(the controlling If, whether its taken side leaves the loop, the load, the instructions
    after it) of a loop whose body's straight-line code before its one controlling If holds
    one strong load with one destination; else None."""
    ifs = [
        k for k, n in enumerate(node.body) if isinstance(n, R.If) and nbar._controls(n)
    ]
    if len(ifs) != 1:
        return None
    branch, head = node.body[ifs[0]], node.body[: ifs[0]]
    out = nbar._outcomes(branch.then)
    if out not in ({"break"}, {"continue"}) or not all(
        isinstance(n, R.Block) for n in head
    ):
        return None
    instrs = [x for n in head for x in n.instrs]
    loads = [k for k, x in enumerate(instrs) if x.base == "ld" and ops.strong(x.opcode)]
    if len(loads) != 1 or len(R.dests(instrs[loads[0]])) != 1:
        return None
    return branch, out == {"break"}, instrs[loads[0]], instrs[loads[0] + 1 :]


def _sync_kind(mn: str) -> str | None:
    """ "atom", "red" or "st" for a global (or generic) atomic, reduction or store, else
    None."""
    if mn.startswith(("atom.global", "atom.")) and "shared" not in mn or mn == "atom":
        return "atom"
    if (
        mn.startswith(("red.global", "red."))
        and "shared" not in mn
        and "async" not in mn
    ):
        return "red"
    if mn in ("st", "st.global") or mn.startswith("st.global"):
        return "st"
    return None


class _NbW(nbar._Nb):
    """nbar._Nb with the witness run's fixed values (module doc)."""

    def __init__(self, k, tree, w0: int, nw: int, name: str, ctx: dict, orig=None):
        super().__init__(k, tree, w0, nw, name, ctx, orig)
        self.data_arms = 0  # arms of branches on data being translated
        self.pred_data = 0  # an instruction under a data predicate being translated
        self.takes: dict = {}  # (site, word, test) -> its take variable, at this point
        self.replayed: dict = {}  # another role's take variable -> this role's
        self.dirty: dict = {}  # json of (tensor, index) -> gdirty event (start of role)
        self.loop_uconds: list = []  # per open loop: the open uniform conditions at its start

    # ------------------------------------------------------------- context
    def exact(self) -> bool:
        """The run fixes the control here: no repeated or divergent region, no loop
        translated by classes, no arm of a branch on data, no data predicate."""
        return (not self.div and self.reps == 0 and not self._in_class()
                and self.data_arms == 0 and self.pred_data == 0)  # fmt: skip

    def snapshot(self):
        return super().snapshot() + (dict(self.takes), dict(self.replayed))

    def _live(self, node) -> list:
        """interp's registers to merge at an If's join, in name order: a merge may bind an
        unknown variable (merge_unknown), whose name must not depend on a set's order."""
        return sorted(super()._live(node))

    def restore(self, snap, forget: bool = True) -> None:
        super().restore(snap[:-2], forget)
        self.takes, self.replayed = dict(snap[-2]), dict(snap[-1])

    def split_mask(self, mask=None):
        """(uniform part, thread-varying part) of the mask, `(a | b) == 0` split
        (_or_zero)."""
        uni, var = E.TRUE, E.TRUE
        for c in _or_zero(self.mask if mask is None else mask):
            if E.thread_varying(c):
                var = E.and1(var, c)
            else:
                uni = E.and1(uni, c)
        return uni, var

    def uniform(self, e):
        """interp's uniform; an expression that is not, under the open uniform conditions
        (each true here) taken as known (a merge with an unknown variable selects on one: in
        the arm of a branch on it, the other operand of the select is not read)."""
        u = super().uniform(e)
        if u is not None or not self.uconds:
            return u
        known = e
        for c in self.uconds:
            if c[0] == "bin" and c[2] == "xor" and E.is_const(c[4], 1):
                known = E.subst_node(known, c[3], E.const(0, 1))
            else:
                known = E.subst_node(known, c, E.TRUE)
        return super().uniform(known) if known is not e else None

    def _closed(self, e) -> bool:
        """e depends on the launch alone: parameters, constants, the program id."""
        return not any(
            E.is_thread_var(v) or v.startswith("nb~")
            or (v not in self.k.mem.used_params and not v.startswith("%"))
            for v in E.free_vars(e)
        )  # fmt: skip

    def _cut(self, i, why: str) -> None:
        """The run does not fix what follows: the role stops here (a KIR `assume` false). In
        a loop translated exactly where no uniform condition of its body guards this point,
        the loop is translated by classes instead (nbar._Fallback): the role then goes on
        after it, the loop's writes of sync words unknown."""
        if self._unguarded():
            raise nbar._Fallback()
        self.emit(self._cut_stmt(i, why))

    def _cut_stmt(self, i, why: str) -> dict:
        return {"op": "assume", "cond": dict(_FALSE), "loc": self.loc(i),
                "msg": f"the witness run does not fix {why}"}  # fmt: skip

    def _unguarded(self) -> bool:
        """In a loop being translated exactly, at a point no uniform condition of the loop's
        body guards (every CTA that runs the loop gets here)."""
        return (bool(self.loop_uconds) and bool(self.nb) and self.nb[-1]["mode"] == "exact"
                and len(self.uconds) <= self.loop_uconds[-1])  # fmt: skip

    def _run_loop(self, node) -> None:
        self.loop_uconds.append(len(self.uconds))
        try:
            super()._run_loop(node)
        finally:
            self.loop_uconds.pop()

    def _emit_bound(self, uni, stmt: dict, width: int):
        """Emit event `stmt`, which binds stmt["var"], inside `if uni` unless uni is true;
        the value after it (under `if uni`, a variable declared before the `if` that the
        event's arm sets: 0 where uni is false, which the merge of the register written
        under that mask never selects)."""
        bind = stmt["var"]
        if E.is_const(uni, 1):
            self.emit(stmt)
            return E.var(bind, width)
        slot = self.fresh(bind + "_")
        self.emit(self._lets([(slot, E.const(0, width))])[-1])
        self.flush()
        self.stmts.append({"op": "if", "cond": self.json(uni), "loc": stmt["loc"],
                           "then": [stmt, *self._lets([(slot, E.var(bind, width))])],
                           "else": []})  # fmt: skip
        return E.var(slot, width)

    # --------------------------------------------------------- sync words
    def w_access(self, i, mn: str, kind: str, name: str, off, width: int) -> None:
        """An atomic, reduction or store of sync word `name`[off] (_MemoryW)."""
        dst = i.operands[0] if kind == "atom" and i.operands[0][0] == "reg" else None
        mods = i.opcode.split(".")
        if kind == "atom" and "add" in mods and dst is not None:
            add = self.operand(i, 2, width)
            if self._claim(i, name, off, add, width, dst[1]):
                return
        elif kind == "st":
            if self._store(i, name, off, width):
                return
        self.w_dirty(i, name, off)
        if dst is not None:
            self.env[dst[1]] = nbar.NbData(f"{i.opcode} at {self.where(i)}", "t", True)

    def _issuers(self):
        """(uniform part of the mask, the issuing threads) or None if they depend on runtime
        values."""
        uni, var = self.split_mask()
        act = self.active(var)
        return None if act is None else (uni, act)

    def _one_per_cluster(self, uni) -> bool:
        """At most one CTA of a cluster gets here: no cluster, or a condition of the open
        uniform branches or of the mask is `rank == r` (the cluster rank, %cluster_ctarank)."""
        if self.k.cluster[0] * self.k.cluster[1] * self.k.cluster[2] == 1:
            return True
        rank = self.sreg("%cluster_ctarank")
        conds = [x for u in self.uconds for x in _or_zero(u)] + _or_zero(uni)
        return any(_rank_eq(c, rank) for c in conds)

    def _claim(self, i, name: str, off, add, width: int, dst: str) -> bool:
        """A claim (module doc): a `gclaim` and its variable in `dst`; False if it is
        none."""
        iss = self._issuers()
        if (
            not self.exact()
            or iss is None
            or len(iss[1]) != 1
            or isinstance(add, interp.Data)
        ):
            return False
        uni, act = iss
        if self._symbolic(uni) or not self._one_per_cluster(uni):
            return False
        warp, lane = self.threads()[act[0]]
        sub = self.thread_subst(warp, lane, E.free_vars(off) | E.free_vars(add))
        idx, val = E.subst(off, sub), E.subst(add, sub)
        if E.thread_varying(idx) or E.thread_varying(val):
            return False
        try:
            index, value = self.json(idx), self.json(E.resize(val, width, False))
        except nbar._Symbolic:
            return False
        stmt = {"op": "event", "ev": "gclaim", "tensor": name, "index": index, "value": value,
                "var": self.fresh("claim"), "w": width, "loc": self.loc(i)}  # fmt: skip
        value = self._emit_bound(uni, stmt, width)
        self.ctx["claims"] = True
        self.write(dst, value)
        return True

    def _store(self, i, name: str, off, width: int) -> bool:
        """A store of one fixed value to one word in every executing thread: a `gsig`;
        False if it is none."""
        iss = self._issuers()
        if not self.exact() or iss is None or not iss[1]:
            return False
        uni, act = iss
        src = i.operands[1]
        if src[0] == "vec" and len(src[1]) == 1:  # `{ %r }` (inline asm)
            v = self.operand_value(src[1][0], width)
        elif src[0] in ("reg", "imm"):
            v = self.operand(i, 1, width)
        else:
            return False
        if isinstance(v, interp.Data) or v is None or self._symbolic(uni):
            return False
        pairs = set()
        for t in act:
            w, ln = self.threads()[t]
            sub = self.thread_subst(w, ln, E.free_vars(off) | E.free_vars(v))
            pairs.add((E.subst(off, sub), E.subst(E.resize(v, width, False), sub)))
        if len(pairs) != 1:
            return False
        idx, val = next(iter(pairs))
        if E.thread_varying(idx) or E.thread_varying(val):
            return False
        try:
            stmt = {"op": "event", "ev": "gsig", "tensor": name, "index": self.json(idx),
                    "value": self.json(val), "loc": self.loc(i)}  # fmt: skip
        except nbar._Symbolic:
            return False
        self._emit_under(uni, stmt)
        return True

    def w_dirty(self, i, name: str, off) -> None:
        """A write of sync word `name`[off] the run does not fix: a `gdirty` at the start of
        the role where the word is a value of the launch alone (module doc), else not seen
        (trust item 7)."""
        unseen = self.ctx["unseen"]
        if (
            isinstance(off, interp.Data)
            or not self._closed(off)
            or len(self.dirty) >= _DIRTY_MAX
        ):
            unseen[name] = unseen.get(name, 0) + 1
            return
        try:
            idx = E.to_json(interp._lowered(off), {})
        except E.ExprError:
            unseen[name] = unseen.get(name, 0) + 1
            return
        key = repr((name, idx))
        self.dirty.setdefault(key, {"op": "event", "ev": "gdirty", "tensor": name,
                                    "index": idx, "loc": self.loc(i)})  # fmt: skip

    def merge_unknown(self, x, y):
        """A KIR `if` whose arms leave a register one exact value and one data value, where
        the run fixes the control: the data one is an unknown variable (an `unknown` event
        before the `if`), which Lean's select reads only where that arm ran (reading it
        stops the role, KIR change 23), so the register stays exact where the other arm
        runs."""
        known = x if isinstance(x, tuple) else y if isinstance(y, tuple) else None
        if known is None or not self.exact() or self._symbolic(known):
            return None
        var, w = self.fresh("unknown"), E.width(known)
        kw = w if w in (1, 32, 64) else 32
        if w > 64:
            return None
        self.emit({"op": "event", "ev": "unknown", "var": var, "w": kw,
                   "why": f"a value outside the witness run, merged at {self.where(self.cur)}"})  # fmt: skip
        u = E.var(var, kw) if kw == w else E.trunc(E.var(var, kw), w)
        return (x, u) if known is x else (u, y)

    def _select(self, c, x, y, reg):
        """nbar's merge of a register at the join of an If; on an exact condition uniform
        over the role with one arm exact and the other data, where the run fixes the
        control, the data arm's value is an unknown variable (merge_unknown: the CTAs that
        take the exact arm keep an exact value; a condition that differs between the
        threads would leave every CTA's value unknown, which stays data, as in nbar)."""
        if (isinstance(c, tuple) and not isinstance(c, interp.Data)
                and (isinstance(x, interp.Data) or isinstance(y, interp.Data))
                and self.uniform(c) is not None):  # fmt: skip
            xy = self.merge_unknown(x, y)
            if xy is not None:
                return E.select(c, *xy)
        return super()._select(c, x, y, reg)

    # --------------------------------------------------------------- takes
    def _record_spin(self, node, keys) -> None:
        """nbar's record of a spin loop's acceptance test, with the test as a function of the
        loaded value (_accept_expr), for its take."""
        super()._record_spin(node, keys)
        rec = self.ctx["spins"].get(node.header)
        if rec is not None:
            rec["node"], rec["owner"] = node, id(self)

    def _accept_expr(self, node):
        """(load, placeholder variable, the loop's exit condition as an exact w=1 expression
        of the placeholder) of a spin loop of _spin_shape's shape, else None."""
        shape = _spin_shape(node)
        if shape is None:
            return None
        branch, leaves, load, rest = shape
        reg = R.dests(load)[0]
        w = nbar._width(self.k.fn.regs.get(reg, ""))
        if w not in (32, 64):
            return None
        place = E.var(self.fresh("take"), w)  # before the snapshot: the name stays made
        p = self._exit_test(reg, place, rest, branch.branch.guard)
        if p is None:
            return None
        return load, place, p if leaves else E.not1(p)

    def _exit_test(self, reg: str, place, rest: list, guard: tuple):
        """The condition under which the branch with `guard` is taken after the value
        instructions `rest`, `reg` holding `place` (an exact w=1 expression), else None;
        the translator's state is as before."""
        snap = self.snapshot()
        try:
            self.env[reg] = place
            for x in rest:
                cls, _why = ops.classify(x)
                if cls != "value" or x.guard is not None:
                    return None
                self.execute(x, cls)
            p = self.env.get(guard[0])
        except (interp.Unsupported, E.ExprError):
            return None
        finally:
            self.restore(snap)
        if p is None or isinstance(p, interp.Data) or E.width(p) != 1:
            return None
        return E.not1(p) if guard[1] else p

    def _published(self, reg, keys, what: str):
        """The value a spin accepted: a take of its word where the run fixes the control and
        the word, else nbar's published symbol."""
        v = self._take(keys, what)
        return v if v is not None else super()._published(reg, keys, what)

    def _take(self, keys, what: str):
        """The variable of the take of the one word `keys` names (module doc), its event
        emitted once per spin and point; None where there is none."""
        if not self.exact() or len(keys) != 1:
            return None
        site = (what, repr(sorted(map(repr, keys))))
        if site in self.takes:
            return self.takes[site]
        rec = next((r for r in self.ctx["spins"].values()
                    if r["keys"] == keys and r.get("owner") == id(self)), None)  # fmt: skip
        got = self._accept_expr(rec["node"]) if rec is not None else None
        if got is None:
            return None
        load, place, acc = got
        mem = self.k.mem
        word = (
            mem.word(self, load, load.operands[1])
            if isinstance(mem, _MemoryW)
            else None
        )
        if word is None:
            return None
        name, off, width = word
        if E.width(place) != width:
            return None
        iss = self._issuers()
        if iss is None or not iss[1] or self._symbolic(iss[0]) or E.thread_varying(off):
            return None
        try:
            idx = self.json(off)
            test = E.to_json(interp._lowered(acc), self.names)
        except (nbar._Symbolic, E.ExprError):
            return None
        if any(v.startswith("nb~") for v in E.free_vars(acc)):
            return None
        bind = place[2]
        out = self._emit_bound(iss[0], {"op": "event", "ev": "gtake", "tensor": name,
                                        "index": idx, "accept": test, "var": bind,
                                        "w": width, "loc": self.loc(load)}, width)  # fmt: skip
        self.ctx["takes"][bind] = (name, off, acc, place)
        self.takes[site] = out
        return out

    # ------------------------------------------------------------ branches
    def _data_arms(self, node) -> tuple:
        """nbar's arms of a data If, as code under control the run does not fix."""
        self.data_arms += 1
        try:
            return super()._data_arms(node)
        finally:
            self.data_arms -= 1

    def predicated(self, i, cls) -> None:
        p = self.env.get(i.guard[0])
        data = p is None or isinstance(p, interp.Data)
        self.pred_data += data
        try:
            super().predicated(i, cls)
        finally:
            self.pred_data -= data

    def _run_if(self, node, dec) -> None:
        """A branch on a Partial (module doc) around barriers or sync accesses, where the
        run fixes the control: decided where its fixed operand decides it, elsewhere the
        role stops; else nbar's."""
        reg, neg = node.branch.guard
        c = self.env.get(reg)
        if isinstance(c, Partial) and self.exact() and self._matters(node):
            if self._partial_if(node, c, neg):
                return
        top = self.nb[-1] if self.nb else None
        if (isinstance(c, interp.Data) and self.exact() and top is not None
                and top["mode"] == "exact" and not self._unguarded()
                and (interp._exits(node.then) or interp._exits(node.else_))):  # fmt: skip
            # nbar would translate the loop by classes (_Fallback): the role stops here
            # instead, where the run does not fix whether the loop goes on
            self.record_gate(node)
            self._cut(node.branch, f"the branch at PTX line {node.branch.line} on data "
                                   f"({c.origin}) that may leave its loop")  # fmt: skip
            return
        super()._run_if(node, dec)

    def _matters(self, node) -> bool:
        """The arms hold a named barrier or a global atomic, reduction, store or strong
        load (a sync access the run may fix)."""
        if self._bars(node.then) or self._bars(node.else_):
            return True
        return any(
            _sync_kind(ops.mnemonic(x.opcode)) is not None
            or (x.base == "ld" and ops.strong(x.opcode))
            for x in nbar._instrs([node.then, node.else_])
        )

    def _partial_if(self, node, p: Partial, neg: bool) -> bool:
        """_run_if on a Partial: a KIR `if` on `known == dec` taking the decided arm, the
        role stopping on the other side; False where `known == dec` is not one value of the
        role (nbar's handling then)."""
        side = p.res ^ int(neg)
        k = p.known if p.dec else E.not1(p.known)
        ku = self.uniform(k)
        if ku is None or self._symbolic(ku):
            return False
        why = (f"the branch at PTX line {node.branch.line} on data ({p.origin}) where "
               "its fixed operand does not decide it")  # fmt: skip
        if E.is_const(ku):
            if ku[2]:
                self._run_arm(node, side)
            else:
                self._cut(node.branch, why)
            return True
        if self._unguarded():
            raise nbar._Fallback()
        arm = node.then if side else node.else_
        one = R.If(node.block, node.branch, arm, [], node.join)
        snap = self.snapshot()
        n0 = len(self.stmts)
        try:
            interp.Translator._uniform_if(self, one, ku)
        except nbar._Symbolic:
            self.restore(snap)
            return False
        stmt = self.stmts[-1] if len(self.stmts) > n0 else None
        cut = self._cut_stmt(node.branch, why)
        if stmt is not None and stmt.get("op") == "if":
            stmt["else"].insert(0, cut)
        else:
            self.stmts.append({"op": "if", "cond": self.json(ku), "then": [],
                               "else": [cut], "loc": self.loc(node.branch)})  # fmt: skip
        return True

    # -------------------------------------------------------- instructions
    def named_bar(self, i, mn: str) -> None:
        """nbar's named_bar; a warp-specialize fork barrier, which the barrier pass skips
        (cfg.py checks its protocol), is a `named_bar` of the whole CTA (no thread count)
        where the run fixes the control, so that Lean's schedule of the run (witnessReach)
        runs the workers' regions after the default's forks; elsewhere an nb_open that is not
        certain (its role stops there)."""
        if id(i) not in self.ctx["forks"]:
            super().named_bar(i, mn)
            return
        bid = self.operand(i, 0, 32) if i.operands else None
        uni, var = self.split_mask()
        if (not self.exact() or not E.is_const(var, 1) or self._symbolic(uni)
                or bid is None or isinstance(bid, interp.Data) or not E.is_const(bid)):  # fmt: skip
            self._open(i, mn, "dispatch", False, "a warp-specialize fork barrier where the "
                       "witness run does not fix the control", [None, self.k.block[0]])  # fmt: skip
            return
        self._emit_under(uni, {"op": "event", "ev": "named_bar", "id": interp._c32(bid[2]),
                               "count": interp._c32(self.k.block[0]), "sync": True,
                               "all": True, "loc": self.loc(i)})  # fmt: skip

    def execute(self, i, cls) -> None:
        mn = ops.mnemonic(i.opcode)
        if C._is_fork(i, mn):  # nbar.named_bar skips them: the captures count them
            self.forks += 1
        if mn in ("and", "or", "not") and i.opcode.endswith(".pred"):
            if self._partial(i, mn):
                return
        shared = interp.shared_write(mn)
        if shared is not None and self.k.captures is not None:
            self._capture_shared(i, mn, shared)
        super().execute(i, cls)

    def _partial(self, i, mn: str) -> bool:
        """and/or of an exact and a data predicate, or not of a Partial: a Partial; False
        for any other (nbar's then)."""
        dst = i.operands[0]
        if dst[0] != "reg":
            return False
        vals = [self.operand(i, k, 1) for k in range(1, len(i.operands))]
        if mn == "not":
            p = vals[0] if vals else None
            if not isinstance(p, Partial):
                return False
            self.env[dst[1]] = dataclasses.replace(p, res=1 - p.res)
            return True
        a, b = vals[0], vals[1]
        dec = 0 if mn == "and" else 1
        for x, y in ((a, b), (b, a)):
            if (isinstance(y, interp.Data) and not isinstance(x, interp.Data)
                    and x is not None and E.width(x) == 1):  # fmt: skip
                d = self._data(f"{i.opcode} at {self.where(i)}", [x, y])
                base = d if isinstance(d, nbar.NbData) else nbar.NbData(d.origin)
                self.env[dst[1]] = Partial(**{f.name: getattr(base, f.name)
                                              for f in dataclasses.fields(nbar.NbData)},
                                           known=x, dec=dec, res=dec)  # fmt: skip
                return True
        return False

    def _capture_shared(self, i, mn: str, kind: str) -> None:
        """A write of shared memory, for the warp-specialize captures (interp.py's): a
        st.shared may record one (_capture_store), any other write clobbers what it may
        touch (_capture_write; a TMA tensor load any byte, an mbarrier object its 8
        bytes)."""
        if kind == "st.shared":
            p = self.env.get(i.guard[0]) if i.guard is not None else None
            self._capture_store(
                i, i.guard is not None and (p is None or isinstance(p, interp.Data))
            )
            return
        if kind == "tma.load":
            self._capture_clobber(i, None, None, asynchronous=True)
        elif kind == "mbarrier":
            op = next((x for x in i.operands if x[0] == "mem"), None)
            try:
                a = cluster._address(self, op) if op is not None else None
            except interp.Unsupported:
                a = None
            remote = isinstance(a, (cluster.Remote, cluster.Peer))
            self._capture_clobber(i, a, 8, asynchronous=True, remote=remote)
        else:
            self._capture_write(i, mn)

    def _shared_load(self, i, mn: str) -> None:
        """A worker's load of a warp-specialize capture (interp.py's): the default's value
        (_capture_load); any other shared load as in the barrier pass."""
        if self.k.captures is not None and mn == "ld.shared" and self._capture_load(i):
            return
        super()._shared_load(i, mn)

    def _capture_values(self, i, nb: int):
        """interp's capture values, also of values made from takes (another role takes the
        same word with the same test: _capture_load)."""
        t = i.opcode.rsplit(".", 1)[-1]
        w = int(t[1:])
        src = i.operands[1]
        elems = src[1] if src[0] == "vec" else (src,)
        out = []
        for op in elems:
            v = self.operand_value(op, w)
            if isinstance(v, interp.Data):
                return None
            v = self.uniform(E.resize(v, w, False) if E.width(v) != w else v)
            if v is None or not self._replayable(v):
                return None
            out += [E.trunc(E.bin("lshr", v, E.const(8 * b, w)), 8) if w > 8 else v
                    for b in range(w // 8)]  # fmt: skip
        return out if len(out) == nb else None

    def _replayable(self, e) -> bool:
        """e depends on the launch and on takes of words of the launch alone."""
        takes = self.ctx["takes"]
        for v in E.free_vars(e):
            if v in takes:
                if not self._closed(takes[v][1]):
                    return False
            elif (
                E.is_thread_var(v)
                or v.startswith("nb~")
                or (v not in self.k.mem.used_params and not v.startswith("%"))
            ):
                return False
        return True

    def _capture_load(self, i) -> bool:
        """interp's capture load; another role's take variables in the value are this
        role's own takes of the same words (emitted at the first such load)."""
        if not super()._capture_load(i):
            return False
        dst = i.operands[0]
        regs = [
            x[1] for x in (dst[1] if dst[0] == "vec" else (dst,)) if x[1] is not None
        ]
        for r in regs:
            v = self.env.get(r)
            if isinstance(v, tuple):
                self.env[r] = self._replay(v, i)
        return True

    def _replay(self, v, i):
        """v with every other role's take variable replaced by this role's take of the same
        word with the same test."""
        sub = {}
        for x in sorted(
            E.free_vars(v)
        ):  # (the order of the fresh names: deterministic)
            spec = self.ctx["takes"].get(x)
            if spec is None or x in self.created:
                continue
            if x not in self.replayed:
                name, off, acc, place = spec
                bind = self.fresh("take")
                mine = E.var(bind, E.width(place))
                test = E.subst(acc, {place[2]: mine})
                self.emit({"op": "event", "ev": "gtake", "tensor": name,
                           "index": E.to_json(interp._lowered(off), {}),
                           "accept": E.to_json(interp._lowered(test), {}), "var": bind,
                           "w": E.width(place), "loc": self.loc(i)})  # fmt: skip
                self.ctx["takes"][bind] = (name, off, test, mine)
                self.replayed[x] = mine
            sub[x] = self.replayed[x]
        return E.subst(v, sub) if sub else v


def witness_translator():
    return _NbW


def witness_memory():
    return _MemoryW
