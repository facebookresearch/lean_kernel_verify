# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""KIR JSON -> KIR data files (lean/KV/Load.lean): the kernel and each input of a KIR as compact
text that Lean decodes, instead of Lean terms it elaborates (frontend/emit_lean.py writes the
Lean file that names them).

    kernel_data(k) -> str        the kernel's data (`LKVD1 K ...`)
    input_data(k, inp) -> str    one case input's data (`LKVD1 I ...`)

The format is lean/KV/Load.lean's (its module doc): a string table, the kernel's `Expr`,
`TExpr` and `VExpr` (KIR change 52) nodes in tables, each distinct node once (a subterm that
recurs, e.g. a lane's select chain in many events, is one node its uses share), then the payload,
every field in KV/IR.lean's declaration order, an absent KIR field given the value emit_lean.py's
Lean terms give it. Run on a KIR that frontend/kir.py validated.
"""

import kir  # (frontend/, on the path as for emit_lean.py)

BIN_OPS = ["add", "sub", "mul", "sdiv", "udiv", "srem", "urem", "shl", "ashr", "lshr",
           "and", "or", "xor", "smin", "smax", "umin", "umax"]  # fmt: skip
CMP_OPS = ["eq", "ne", "slt", "sle", "sgt", "sge", "ult", "ule", "ugt", "uge"]


def _index(names):
    return {n: i for i, n in enumerate(names)}


BIN, CMP = _index(BIN_OPS), _index(CMP_OPS)
STMT_TAGS = _index(["let", "for", "while", "if", "event", "assert", "assume", "val"])
TMEM_INSTS = _index(["ld", "st", "cp", "mma"])
RECT_USES = _index(["data", "d", "a", "sf"])
BULK_KINDS = _index(["tensor", "tensor_reduce", "bulk", "bulk_reduce"])
IRS = _index(["ttgir", "cute-mlir", "ptx"])
INT_TYPES = _index(["i1", "i32", "i64"])
TENSOR_KINDS = _index(["global", "desc"])
TENSOR_ROLES = _index(["input", "output", "workspace"])
INTENDED = {"all_rows_of_segments": 0, "all": 1, "unchecked": 3}  # 2: `rows`

# The fields of each event after its tag, in the order of its KV.Event constructor (IR.lean), as
# (KIR key, kind[, default]); `loc` follows them all. Kinds: `str`, `nat`, `bool` (with a default
# where the KIR may omit the key), `expr` and `texpr` (a node), `oexpr` and `otexpr` (an Option
# of one, none for an absent or null key), `exprs` (a list of nodes), and the compound kinds of
# `_compound`.
EVENTS = {
    "bar_init": [("bar", "str"), ("idx", "expr"), ("count", "expr")],
    "inval": [("bar", "str"), ("idx", "expr"), ("joined", "bool", False)],
    "arrive": [("bar", "str"), ("idx", "expr"), ("n", "nat", 1), ("per_warp", "bool", False),
               ("cta", "oexpr"), ("every", "bool", False), ("who", "who")],
    "commit_arrive": [("bar", "str"), ("idx", "expr"), ("cta_mask", "oexpr")],
    "expect_tx": [("bar", "str"), ("idx", "expr"), ("bytes", "expr"), ("cta", "oexpr")],
    "wait": [("bar", "str"), ("idx", "expr"), ("parity", "expr"), ("cta", "oexpr")],
    "tma_load": [("desc", "str"), ("coords", "exprs"), ("bar", "str"), ("idx", "expr"),
                 ("cta_mask", "oexpr"), ("leader", "bool", False)],
    "complete_tx": [("bar", "str"), ("idx", "expr"), ("bytes", "expr"), ("cta", "oexpr")],
    "tma_store": [("desc", "str"), ("coords", "exprs"), ("issuer", "oexpr")],
    "tma_reduce": [("desc", "str"), ("coords", "exprs"), ("red", "ostr"), ("issuer", "oexpr")],
    "gload": [("tensor", "str"), ("offsets", "texpr"), ("mask", "otexpr")],
    "gstore": [("tensor", "str"), ("offsets", "texpr"), ("mask", "otexpr"), ("nondet", "nondet"),
               ("issuer", "oexpr")],
    "gatomic": [("tensor", "str"), ("offsets", "texpr"), ("mask", "otexpr"), ("red", "ostr"),
                ("nondet", "nondet"), ("issuer", "oexpr")],
    "work": [("fields", "fields")],
    "tmem": [("inst", "inst"), ("warp", "expr"), ("rects", "rects"), ("cta_mask", "oexpr"),
             ("site", "str", ""), ("maybe", "maybe")],
    "tmem_wait": [("ld", "bool"), ("maybe", "bool", False)],
    "named_bar": [("id", "expr"), ("count", "expr"), ("sync", "bool"), ("all", "bool", False)],
    "nb_open": [("certain", "bool"), ("why", "str")],
    "nb_rep": [("begin", "bool"), ("key", "str", "")],
    "bulk_store": [("kind", "bulk"), ("warp", "expr"), ("lane", "oexpr"), ("sym", "str"),
                   ("src", "expr"), ("bytes", "nat"), ("tmap", "tmap"), ("misses", "runs")],
    "bulk_commit": [],
    "bulk_wait": [("n", "nat"), ("read", "bool")],
    "smem_write": [("sym", "str"), ("offsets", "texpr"), ("bytes", "nat"), ("warp", "expr"),
                   ("lane", "oexpr"), ("sync", "bool", False), ("async", "bool", False),
                   ("cta", "oexpr"), ("bar", "slot"), ("proxy", "aproxy"), ("misses", "runs")],
    "smem_read": [("sym", "str"), ("offsets", "texpr"), ("bytes", "nat"), ("mask", "otexpr"),
                  ("warp", "oexpr"), ("lane", "oexpr"), ("cta", "oexpr")],
    "proxy_fence": [("warp", "oexpr"), ("lane", "oexpr"), ("cluster", "bool", False)],
    "tmap_write": [("base", "str"), ("addr", "expr"), ("warp", "expr")],
    "warp_sync": [],
    "handoff_put": [("chan", "str"), ("value", "expr"), ("index", "oexpr"),
                    ("cta", "aput")],
    "handoff_get": [("chan", "str"), ("var", "str"), ("index", "oexpr")],
    "gsig": [("tensor", "str"), ("index", "expr"), ("value", "expr"), ("data_lo", "bool", False)],
    "gwait": [("tensor", "str"), ("index", "expr"), ("target", "expr"), ("var", "gvar")],
    "gclaim": [("tensor", "str"), ("index", "expr"), ("value", "expr"), ("var", "str"),
               ("w", "nat")],
    "rput": [("chan", "str"), ("ord", "expr"), ("field", "nat"), ("value", "expr")],
    "rget": [("chan", "str"), ("ord", "expr"), ("field", "nat"), ("var", "str"), ("w", "nat")],
    "gtake": [("tensor", "str"), ("index", "expr"), ("accept", "expr"), ("var", "str"),
              ("w", "nat")],
    "gdirty": [("tensor", "str"), ("index", "expr")],
    "unknown": [("var", "str"), ("w", "nat"), ("why", "str")],
    # (later KIR changes: tags after the ones above, whatever their place in KV.Event)
    "wait_reach": [("bar", "str"), ("lo", "expr"), ("hi", "expr")],
    "ctr_init": [("ctr", "str")],
    "ctr_add": [("ctr", "str"), ("n", "expr"), ("cta", "oexpr")],
    "ctr_wait": [("ctr", "str"), ("cmp", "ctrcmp"), ("bound", "expr")],
    # KIR change 48: a gstore with `part` (KV.Event.gstore_part)
    "gstore_part": [("tensor", "str"), ("offsets", "texpr"), ("mask", "otexpr"),
                    ("part", "nat"), ("nondet", "nondet")],
    "tma_gather4": [("desc", "str"), ("coords", "exprs"), ("bar", "str"), ("idx", "expr")],
}  # fmt: skip
EVENT_TAGS = _index(EVENTS)  # Load.lean's `event` tags
CTR_CMPS = _index(["sle", "slt", "ule", "ult"])  # KV.CtrCmp

# KIR change 52, the value statements (one `Stmt.val` each) and expressions, in IR.lean's order:
# KV.VInstr, KV.VExpr, KV.VFmt (b<w>, s<w> and u<w> the tags 12, 13 and 14 and the width, pred
# 15), KV.VOp, KV.IOp, KV.FCmp, KV.Rnd, KV.Sat, KV.VRed and KV.VSpace
VINSTR = _index(["vlet", "vload", "vstore", "vred", "vshfl"])
VEXPR = _index(["var", "const", "int", "op", "cvt", "cmp", "sel", "bits", "iop", "pack",
                "extract", "undef"])  # fmt: skip
VFMT = _index(["f64", "f32", "tf32", "f16", "bf16", "e4m3", "e5m2", "e2m3", "e3m2", "e2m1",
               "ue8m0", "ue4m3", "b", "s", "u", "pred"])  # fmt: skip
VOP = _index(["add", "sub", "mul", "fma", "div", "sqrt", "rcp", "min", "max", "min_nan", "max_nan",
              "abs", "neg", "copysign", "ex2_approx", "lg2_approx", "rcp_approx", "rsqrt_approx",
              "sqrt_approx", "tanh_approx", "sin_approx", "cos_approx", "div_approx",
              "div_full"])  # fmt: skip
IOP = _index(["add", "sub", "mul", "mulhi", "mulhi_u", "and", "or", "xor", "not", "shl", "lshr",
              "ashr", "smin", "smax", "umin", "umax"])  # fmt: skip
FCMP = _index(["eq", "ne", "lt", "le", "gt", "ge", "equ", "neu", "ltu", "leu", "gtu", "geu", "num",
               "nan"])  # fmt: skip
RND = _index(["rn", "rz", "rm", "rp", "rna"])
SAT = {None: 0, "sat": 1, "satfinite": 2}  # a cvt's `sat` (absent: KV.Sat.none)
VRED = _index(["add", "min", "max"])
VSPACE = _index(["global", "shared"])


def _expr_operands(n):
    k = n["e"]
    if k in ("bin", "cmp"):
        return [n["a"], n["b"]]
    if k == "select":
        return [n["c"], n["a"], n["b"]]
    if k in ("ext", "trunc"):
        return [n["a"]]
    if k == "load":
        return list(n["index"])
    return []


def _texpr_operands(n):
    """The TExpr operands of a TExpr node (a `splat`'s operand is an Expr)."""
    k = n["t"]
    if k in ("bcast", "expand", "ext", "trunc"):
        return [n["a"]]
    if k in ("bin", "cmp"):
        return [n["a"], n["b"]]
    if k == "select":
        return [n["c"], n["a"], n["b"]]
    return []


def _vexpr_operands(n):
    """The VExpr operands of a VExpr node (KIR change 52; an `int`'s operand is a TExpr)."""
    k = n["x"]
    if k in ("op", "iop"):
        return list(n["args"])
    if k == "pack":
        return list(n["parts"])
    if k in ("cvt", "bits", "extract"):
        return [n["a"]]
    if k == "cmp":
        return [n["a"], n["b"]] if "b" in n else [n["a"]]
    if k == "sel":
        return [n["c"], n["a"], n["b"]]
    return []


def _vfmt(f):
    """The tokens of a value format (KV.Load.vfmt): its tag, the width after b, s and u."""
    if f in VFMT:
        return [str(VFMT[f])]
    return [str(VFMT[f[0]]), f[1:]]


def _b(v):
    return "1" if v else "0"


def _a(v):
    """An `addr` mark (KV.Load.addr): 0 none, 1 an address path, 2 "tma" (KIR change 47)."""
    return "2" if v == "tma" else "1" if v else "0"


class Data:
    """One data file: its string table, node tables and payload tokens."""

    def __init__(self):
        self.strs: dict = {}
        # per node table (Expr "e", TExpr "t", VExpr "v"): node key -> index, node lines
        self.tables = {table: ({}, []) for table in ("e", "t", "v")}
        self._ids: dict = {}  # (table, id of a JSON node) -> index: a KIR may share dicts
        self._keep: list = []  # the nodes `_ids` names, alive while it is (ids stay unique)
        self.out: list = []

    def put(self, *toks):
        self.out.extend(toks)

    def sid(self, s) -> str:
        """The index of string `s` in the string table."""
        i = self.strs.get(s)
        if i is None:
            i = self.strs[s] = len(self.strs)
        return str(i)

    def node(self, table, root) -> str:
        """The index of the Expr (`table` "e"), TExpr ("t") or VExpr ("v") `root` in its table,
        its operands first (an explicit stack: KIR expressions can be thousands of nodes deep)."""
        operands, toks_of = {
            "e": (_expr_operands, self._expr_toks),
            "t": (_texpr_operands, self._texpr_toks),
            "v": (_vexpr_operands, self._vexpr_toks),
        }[table]
        stack = [(root, False)]
        while stack:
            n, ready = stack.pop()
            if (table, id(n)) in self._ids:
                continue
            ops = operands(n)
            if not ready:
                stack.append((n, True))
                stack.extend(
                    (c, False) for c in reversed(ops) if (table, id(c)) not in self._ids
                )
                continue
            a = [str(self._ids[(table, id(c))]) for c in ops]
            toks = toks_of(n, a)
            keys, lines = self.tables[table]
            key = tuple(toks)
            i = keys.get(key)
            if i is None:
                i = keys[key] = len(lines)
                lines.append(" ".join(toks))
            self._ids[(table, id(n))] = i
            self._keep.append(n)
        return str(self._ids[(table, id(root))])

    def _expr_toks(self, n, a):
        """An Expr node (KV.Load.exprNode) given its operands' indices `a`."""
        k, w = n["e"], str(n["w"])
        if k == "const":
            return ["0", str(n["v"]), w]
        if k == "var":
            return ["1", self.sid(n["name"]), w]
        if k in ("pid", "nprog"):
            return ["2" if k == "pid" else "3", str(n["axis"]), w]
        if k == "bin":
            return ["4", str(BIN[n["o"]]), *a, w, _a(n.get("addr", False))]
        if k == "cmp":
            return ["5", str(CMP[n["o"]]), *a, w]
        if k == "select":
            return ["6", *a, w]
        if k == "ext":
            return ["7", _b(n["signed"]), *a, w]
        if k == "trunc":
            return ["8", *a, w, _a(n.get("addr", False))]
        if k == "load":
            return ["9", self.sid(n["tensor"]), str(len(a)), *a, w]
        raise AssertionError(k)  # unreachable after kir.validate

    def _texpr_toks(self, n, a):
        """A TExpr node (KV.Load.texprNode) given its TExpr operands' indices `a`."""
        k, w = n["t"], str(n["w"])
        sh = [str(len(n["shape"])), *map(str, n["shape"])]
        if k == "range":
            return ["0", str(n["start"]), str(n["end"]), *sh, w]
        if k == "splat":
            return ["1", self.node("e", n["a"]), *sh, w]
        if k in ("bcast", "expand"):
            return ["2" if k == "bcast" else "3", *a, str(n["axis"]), *sh, w]
        if k == "bin":
            return ["4", str(BIN[n["o"]]), *a, *sh, w, _a(n.get("addr", False))]
        if k == "cmp":
            return ["5", str(CMP[n["o"]]), *a, *sh, w]
        if k == "select":
            return ["6", *a, *sh, w]
        if k == "full":
            return ["7", str(n["v"]), *sh, w]
        if k == "ext":
            return ["8", _b(n["signed"]), *a, *sh, w]
        if k == "trunc":
            return ["9", *a, *sh, w, _a(n.get("addr", False))]
        raise AssertionError(k)

    def _vexpr_toks(self, n, a):
        """A VExpr node (KV.Load.vexprNode, KIR change 52) given its VExpr operands' indices
        `a`."""
        k, f = n["x"], _vfmt(n["fmt"])
        tag = str(VEXPR[k])
        if k == "var":
            return [tag, self.sid(n["name"]), *f]
        if k == "const":
            return [tag, str(n["bits"]), *f]
        if k == "int":
            return [tag, self.node("t", n["t"]), *f]
        if k == "op":
            rnd = ["1", str(RND[n["rnd"]])] if "rnd" in n else ["0"]
            mods = [_b(n.get(m, False)) for m in ("ftz", "sat", "contract")]
            return [tag, str(VOP[n["o"]]), str(len(a)), *a, *rnd, *mods, *f]
        if k == "cvt":
            rnd = ["1", str(RND[n["rnd"]])] if "rnd" in n else ["0"]
            return [tag, *a, *rnd, str(SAT[n.get("sat")]), _b(n.get("relu", False)), *f]
        if k == "cmp":
            b = ["1", a[1]] if len(a) == 2 else ["0"]
            return [tag, str(FCMP[n["o"]]), a[0], *b, *f]
        if k == "iop":
            return [tag, str(IOP[n["o"]]), str(len(a)), *a, *f]
        if k == "pack":
            return [tag, str(len(a)), *a, *f]
        if k == "extract":
            return [tag, *a, str(n["lo"]), *f]
        return [tag, *a, *f]  # sel, bits, undef

    def expr(self, e):
        self.put(self.node("e", e))

    def vexpr(self, v):
        self.put(self.node("v", v))

    def texpr(self, t):
        self.put(self.node("t", t))

    def string(self, s):
        self.put(self.sid(s))

    def nat(self, n):
        self.put(str(n))

    def opt(self, v, f):
        self.put("0") if v is None else (self.put("1"), f(v))

    def seq(self, xs, f):
        self.put(str(len(xs)))
        for x in xs:
            f(x)

    def text(self, kind: str) -> str:
        """The file: header, string table, node tables (empty in an input's), payload."""
        parts = [f"LKVD1 {kind}", str(len(self.strs))]
        parts += [f"{len(s.encode())}:{s}" for s in self.strs]  # in index order
        if kind == "K":
            for table in ("e", "t", "v"):
                lines = self.tables[table][1]
                parts += [str(len(lines)), *lines]
        parts.append(" ".join(self.out))
        return "\n".join(parts) + "\n"


def _compound(d: Data, kind: str, s: dict, key: str):
    """The compound fields of `EVENTS`."""
    if kind == "fields":  # work: (name, Expr) pairs
        d.seq(list(s[key].items()), lambda kv: (d.string(kv[0]), d.expr(kv[1])))
    elif kind == "inst":
        d.nat(TMEM_INSTS[s[key]])
    elif kind == "bulk":
        d.nat(BULK_KINDS[s[key]])
    elif kind == "rects":  # KV.TmemRect: use, write, lane, nlanes, col, ncols
        d.seq(s[key], lambda r: (d.nat(RECT_USES[r["use"]]), d.put(_b(r["write"])), d.expr(r["lane"]),
                                 d.nat(r["nlanes"]), d.expr(r["col"]), d.nat(r["ncols"])))  # fmt: skip
    elif kind == "tmap":  # Option (base, addr)
        d.opt(s.get(key), lambda m: (d.string(m["base"]), d.expr(m["addr"])))
    elif kind == "runs":  # KV.ByteRun: lo, hi, what
        d.seq(
            s.get(key, []),
            lambda m: (d.nat(m["lo"]), d.nat(m["hi"]), d.string(m["what"])),
        )
    elif kind == "slot":  # Option (bar, idx, leader): present with the KIR's `bar`
        slot = (s["bar"], s["idx"], s.get("leader", False)) if key in s else None
        d.opt(slot, lambda x: (d.string(x[0]), d.expr(x[1]), d.put(_b(x[2]))))
    elif kind == "aproxy":  # the KIR's `proxy` "async"
        d.put(_b(s.get(key) == "async"))
    elif kind == "aput":  # Option (cta, bar, idx): an asynchronous put (KIR change 36)
        d.opt(
            (s["cta"], s["bar"], s["idx"]) if key in s else None,
            lambda x: (d.expr(x[0]), d.string(x[1]), d.expr(x[2])),
        )
    elif kind == "who":  # Option (warp, lane): its issuing thread (KIR change 46)
        d.opt(s.get(key), lambda w: (d.expr(w["warp"]), d.expr(w["lane"])))
    elif kind == "ctrcmp":  # KV.CtrCmp (KIR change 35)
        d.nat(CTR_CMPS[s[key]])
    elif kind == "maybe":  # KIR change 45: 0 absent, 1 true, 2 "arm" (IR.lean `tmem`)
        d.nat({None: 0, True: 1, "arm": 2}[s.get(key)])
    elif kind == "gvar":  # Option (var, w): present with the KIR's `var`
        d.opt(
            (s["var"], s["w"]) if key in s else None,
            lambda x: (d.string(x[0]), d.nat(x[1])),
        )
    else:
        _det(d, kind, s, key)


def _det(d: Data, kind: str, s: dict, key: str):
    """The P2 fields of `EVENTS` (KIR change 51)."""
    if kind == "ostr":  # Option String: a reduction's `red` (KIR change 51)
        d.opt(s.get(key), d.string)
    elif kind == "nondet":  # Option (origin, on every path) (KIR change 51)
        d.opt(
            s.get(key),
            lambda o: (d.string(o), d.put(_b(not s.get("nondet_maybe", False)))),
        )
    else:
        raise AssertionError(kind)


def _event(d: Data, s: dict):
    ev = s["ev"]
    if ev == "gstore" and s.get("part") is not None:
        ev = "gstore_part"
    d.nat(EVENT_TAGS[ev])
    for key, kind, *default in EVENTS[ev]:
        if kind in ("str", "nat"):
            (d.string if kind == "str" else d.nat)(
                s.get(key, *default) if default else s[key]
            )
        elif kind == "bool":
            d.put(_b(s.get(key, *default) if default else s[key]))
        elif kind in ("expr", "texpr"):
            (d.expr if kind == "expr" else d.texpr)(s[key])
        elif kind in ("oexpr", "otexpr"):
            d.opt(s.get(key), d.expr if kind == "oexpr" else d.texpr)
        elif kind == "exprs":
            d.seq(s[key], d.expr)
        else:
            _compound(d, kind, s, key)
    d.string(s["loc"])


def _vinstr(d: Data, s: dict):
    """A value statement's KV.VInstr (KIR change 52; its `Stmt.val` loc follows)."""
    op = s["op"]
    d.nat(VINSTR[op])
    if op in ("vlet", "vshfl"):
        d.string(s["var"])
        d.vexpr(s["v"])
        if op == "vshfl":
            d.texpr(s["src"])
            d.opt(s["valid"], d.texpr)
        return
    d.nat(VSPACE[s["space"]])
    d.string(s["tensor"] if s["space"] == "global" else s["sym"])  # IR.lean's `name`
    d.texpr(s["offsets"])
    d.opt(s["mask"], d.texpr)
    if op == "vload":
        d.put(*_vfmt(s["fmt"]))
        d.string(s["var"])
        d.opt(s.get("other"), d.vexpr)
    elif op == "vstore":
        d.vexpr(s["v"])
    else:  # vred
        d.nat(VRED[s["o"]])
        d.vexpr(s["v"])
        d.opt(s.get("var"), d.string)


def _block(d: Data, stmts):
    d.nat(len(stmts))
    for s in stmts:
        op = s["op"]
        if op in VINSTR:  # KIR change 52
            d.nat(STMT_TAGS["val"])
            _vinstr(d, s)
            d.string(s["loc"])
            continue
        d.nat(STMT_TAGS[op])
        if op == "event":
            _event(d, s)
            continue
        if op == "let":
            d.string(s["var"])
            d.expr(s["expr"])
            d.put(_b(s.get("lazy") is True))  # change 42
        elif op == "for":
            d.string(s["var"])
            for key in ("lb", "ub", "step"):
                d.expr(s[key])
            _block(d, s["body"])
        elif op == "while":
            d.expr(s["cond"])
            _block(d, s["body"])
            d.nat(s["max_iters"])
        elif op == "if":
            d.expr(s["cond"])
            _block(d, s["then"])
            _block(d, s["else"])
        else:  # assert, assume
            d.expr(s["cond"])
            d.string(s["msg"])
        d.string(s.get("loc", ""))


def _tensor(d: Data, t):
    d.string(t["name"])
    d.nat(TENSOR_KINDS[t["kind"]])
    d.nat(t["elem_bytes"])
    d.seq(t["shape"], d.expr)
    d.seq(t["strides"], d.expr)
    d.opt(
        t["segments"],
        lambda g: (d.nat(g["dim"]), d.string(g["offsets"]), d.string(g["per"])),
    )
    d.nat(TENSOR_ROLES[t["role"]])
    d.put(_b(t["metadata"]))
    d.seq(t.get("box", []), d.nat)
    d.opt(t["sync"]["width"] if "sync" in t else None, d.nat)
    d.put(_b(t.get("metadata_written") is True))  # change 41
    d.opt(t.get("alloc"), lambda a: (d.expr(a[0]), d.expr(a[1])))  # change 50


def _barrier(d: Data, b):
    d.string(b["name"])
    d.expr(b["count"])
    d.expr(b["num"])
    place = (b["place"]["sym"], b["place"]["off"]) if "place" in b else None
    d.opt(place, lambda p: (d.string(p[0]), d.nat(p[1])))


def _role(d: Data, r):
    d.string(r["name"])
    d.nat(r["warps"])
    d.nat(r["threads_per_issue"])
    _block(d, r["body"])
    d.string(r.get("group", ""))


def kernel_data(k, tix=None) -> str:
    """The data file of KIR `k`'s kernel (KV.Kernel: `KV.Load.kernelP`)."""
    d = Data()
    d.nat(k["kir_version"])
    d.string(k["kernel"])
    d.string(k["source"])
    d.nat(IRS[k["ir"]])
    d.seq(k["grid"], d.expr)
    d.seq(k["params"], lambda p: (d.string(p["name"]), d.nat(INT_TYPES[p["type"]])))
    d.seq(k["tensors"], lambda t: _tensor(d, t))
    d.seq(k["barriers"], lambda b: _barrier(d, b))
    d.seq(k["roles"], lambda r: _role(d, r))
    d.opt(k["tmem"] if "tmem" in k else None,
          lambda t: (d.nat(t["cols"]), d.put(_b(t["base"] == "zero"))))  # fmt: skip
    d.seq(k.get("cluster", [1, 1, 1]), d.nat)
    d.opt(k["cta_threads"] if "cta_threads" in k else None, d.nat)
    d.put(_b(k.get("nbar", {}).get("witness") is True))  # change 23
    d.put(_b("tmem" in k or "p1" in k))  # a P1 KIR (change 33's `p1`)
    d.put(_b(bool(k.get("spins"))))  # change 29
    # change 38: the ticket certificate's static part (`tix`: emit_lean's tickets.analyze, a
    # KIR with representative claims), else why not
    info, why = tix if tix is not None else (None, "")
    d.opt(info, lambda t: (
        d.seq(t["aliases"], lambda a: (d.string(a[0]), d.string(a[1]))),
        d.seq(t["private_bars"], lambda b: (d.nat(b[0]), d.put(str(b[1])))),
        d.put(_b(t.get("local") is True)),
        d.put(_b(t.get("sync_free") is True)),
    ))  # fmt: skip
    d.string(why if info is None else "")
    d.put(_b(k.get("determinism") is True))  # change 51
    d.put(_b(k.get("values") is True))  # change 52
    return d.text("K")


def _intended(d: Data, v):
    if isinstance(v, str):
        d.nat(INTENDED[v])
    else:
        d.nat(2)
        d.seq(v, lambda r: (d.nat(r[0]), d.nat(r[1])))


def input_data(k, inp) -> str:
    """The data file of case input `inp` of KIR `k` (KV.Input: `KV.Load.inputP`), with the
    case's `elision_flags` and, for a CLC schedule input, its reference schedule input
    inline (change 51, `schedRef`)."""
    d = Data()
    _input(d, k, inp)
    return d.text("I")


def _input(d: Data, k, inp):
    d.string(inp["name"])
    d.seq(list(inp["params"].items()), lambda kv: (d.string(kv[0]), d.nat(kv[1])))
    d.opt(inp["grid"] if "grid" in inp else None, lambda g: d.seq(g, d.nat))
    # metadata values in one token run (no call per value: a tensor can hold millions)
    d.seq(list(inp.get("metadata", {}).items()),
          lambda kv: (d.string(kv[0]), d.nat(len(kv[1])), d.put(" ".join(map(str, kv[1])))))  # fmt: skip
    d.seq(
        list(inp.get("flags", {}).items()),
        lambda kv: (d.string(kv[0]), d.put(_b(kv[1]))),
    )
    d.seq(
        list(inp.get("shapes", {}).items()),
        lambda kv: (d.string(kv[0]), d.seq(kv[1], d.nat)),
    )
    d.seq(list(inp.get("intended_writes", {}).items()),
          lambda kv: (d.string(kv[0]), _intended(d, kv[1])))  # fmt: skip
    d.seq(k["case"].get("elision_flags", []), d.string)
    d.opt(inp["capacity"] if "capacity" in inp else None,
          lambda c: (d.nat(c["ctas"]), d.opt(c["clusters"] if "clusters" in c else None, d.nat)))  # fmt: skip
    d.seq(inp.get("sync_groups") or [], lambda g: d.seq(g, d.nat))  # change 18
    d.seq(sorted(inp.get("views", {}).items()),
          lambda kv: (d.string(kv[0]), d.string(kv[1]["of"]), d.nat(kv[1]["offset"])))  # change 31  # fmt: skip
    d.seq(sorted(x for x, v in inp.get("views", {}).items() if v.get("unchecked")),
          d.string)  # change 31: the views named `unchecked`  # fmt: skip
    ref = kir.sched_refs(k).get(inp["name"])  # change 51
    by_name = {i["name"]: i for i in k["case"]["inputs"]}
    d.opt(by_name.get(ref), lambda r: _input(d, k, r))
