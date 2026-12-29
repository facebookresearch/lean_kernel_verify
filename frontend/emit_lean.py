# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""KIR JSON -> Lean file checked against lean/KV.

    python3 -I emit_lean.py KERNEL.kir.json [-o OUT.lean] [--text]
    scripts/run_lean_check.sh OUT.lean

The KIR is validated with kir.py first (invalid KIR: errors on stderr, exit 1). The Lean
file imports KV, lifts the heartbeat limit, defines `kernel` and one `KV.Input` per case
input (each with the case's `elision_flags`): with `-o`, from data files written next to
OUT.lean (`OUT.kernel.lkvd`, `OUT.input<i>.lkvd`; frontend/emit_data.py), as
`def kernel : KV.Kernel := lkv_kernel% "OUT.kernel.lkvd"` and
`def input0_x : KV.Input := lkv_input% "OUT.input0.lkvd"`, which Lean decodes
(lean/KV/Load.lean) instead of elaborating terms; to stdout or with --text, as Lean terms (one
constructor per KIR node, see lean/KV/IR.lean; an Expr, TExpr or VExpr whose text is longer
than SHARE_MIN characters is a definition `sx<n>` of its own, named wherever it recurs), whose
elaboration grows fast with their size. Then per input one
`#lkv_check kernel <input> <spec>...` (lean/KV/Command.lean;
the five P0 specs, and P0-7 `gwait` for a KIR with sync tensors, KIR change 18):
one evaluation of the kernel on the input prints the report (verdicts, counterexamples and
notes with IR loc; lean/KV/Check.lean, Report.render) and proves, per spec, the theorem
`KV.Holds .<spec> kernel <input>` or its negation, then prints `THEOREM <input> <spec> PASS|FAIL`.
A P1 KIR (top-level `tmem` or `p1`, file suffix .p1.json; references/kir.md changes 10,
15, 21 and 33) has `tmem := some {...}`, `cta_threads := some n` and `p1 := true` in the
kernel and `#lkv_check_p1` with its P1 specs (`tmemReuse`, `storeReuse`, `proxyFence`) instead; the output
for a P0 KIR is unchanged; a P0-6 KIR (top-level `nbar`, file suffix .nb.json; change 14)
`#lkv_check_nb` with P0-6 (`namedBarriers`), a witness KIR (`nbar` `witness` true, file suffix
.nbw.json; change 23) the same with `witness := true` in the kernel. --legacy-theorems writes the earlier form
(`#eval KV.runCase` / `KV.runP1` / `KV.runNb` per input, then one theorem per (spec, input)
closed by `native_decide`: one evaluation of the kernel per spec), for comparisons.
--selfcheck writes `#eval KV.SelfCheck.run kernel <input>` per input instead (the
evaluator's shortcuts against what they replace, lean/KV/SelfCheck.lean), --profile LOG[:N]
`#eval KV.Profile.run ...` (the phases of one evaluation timed into LOG, lean/KV/Profile.lean);
neither proves a verdict. --with-selfcheck writes the self-checks after the checks, in the same
file (tests/lean/run_all.sh: one Lean run per fixture).
"""

import argparse
import json
import os
import re
import sys
import threading

sys.dont_write_bytecode = True  # keep the source tree free of __pycache__
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import emit_data  # noqa: E402
import kir  # noqa: E402
import tickets  # noqa: E402

# Lean elaborates long list literals recursively (a few hundred elements exhaust the
# default limits), so longer lists are split into chunk definitions joined by List.flatten.
CHUNK = 32
KEYWORD_CTORS = {"let", "for", "while", "if"}


def lstr(s):
    """Lean string literal."""
    out = []
    for c in s:
        if c in '"\\':
            out.append("\\" + c)
        elif c == "\n":
            out.append("\\n")
        elif c == "\t":
            out.append("\\t")
        elif ord(c) < 0x20:
            out.append(f"\\x{ord(c):02x}")
        else:
            out.append(c)
    return '"' + "".join(out) + '"'


def lint(v):
    return f"({v})" if v < 0 else str(v)


def lbool(b):
    return "true" if b else "false"


def laddr(a):
    """KV.Addr of an `addr` mark (KIR change 47: "tma" a TMA unit's address)."""
    return ".tma" if a == "tma" else ".yes" if a else ".no"


def llist(xs):
    return "[" + ", ".join(xs) + "]"


def opt_str(x):
    return "none" if x is None else f"(some {lstr(x)})"


def nondet(s):
    """A store's `nondet` (kir.md change 51): origin and whether on every path."""
    if "nondet" not in s:
        return "none"
    return f"(some ({lstr(s['nondet'])}, {lbool(not s.get('nondet_maybe', False))}))"


def ctor(name, *args):
    name = f"«{name}»" if name in KEYWORD_CTORS else name
    return "(." + " ".join([name, *args]) + ")"


# Shared terms: an Expr, TExpr or VExpr whose Lean text is longer than SHARE_MIN characters
# becomes a definition of its own (`sx<n>`), one per distinct text of a kernel's role bodies,
# emitted before its first use: KIRs repeat large subtrees (a lane's select chain in many
# events), which the text would otherwise copy at every use (a DAG of tens of thousands of
# distinct nodes printed as millions); the values, and so every verdict, are the same.
SHARE_MIN = 256


class Shared:
    """The shared-term definitions of one kernel's role bodies (emit)."""

    def __init__(self, chunks):
        self.chunks = chunks
        self.names: dict = {}

    def use(self, text: str, typ: str) -> str:
        if len(text) <= SHARE_MIN:
            return text
        name = self.names.get((typ, text))
        if name is None:
            name = self.names[(typ, text)] = f"sx{len(self.names)}"
            self.chunks.pending.append(f"def {name} : {typ} := {text}\n")
        return name


_SHARED = threading.local()  # .stack: the Shared of the role bodies this thread emits


def _shared(text: str, typ: str) -> str:
    stack = getattr(_SHARED, "stack", None)
    return stack[-1].use(text, typ) if stack else text


def expr(e):
    return _shared(_expr(e), "KV.Expr")


def texpr(t):
    return _shared(_texpr(t), "KV.TExpr")


def vexpr(v):
    """The Lean text of a VExpr (KIR change 52), shared as an Expr's."""
    return _shared(_emit(v, "v"), "KV.VExpr")


def _expr(e):
    """The Lean text of an Expr, its operands through `_shared` (not itself)."""
    return _emit(e, "e")


def _texpr(t):
    """The Lean text of a TExpr, its operands through `_shared` (not itself)."""
    return _emit(t, "t")


# The Lean type of each kind of node: "e" an Expr, "t" a TExpr, "v" a VExpr (KIR change 52)
NODE_TYPES = {"e": "KV.Expr", "t": "KV.TExpr", "v": "KV.VExpr"}


def _operands(n, kind: str) -> list:
    """The operands of an Expr (kind "e"), TExpr ("t") or VExpr ("v") node, each with its kind,
    in the order its Lean constructor takes them."""
    if kind == "e":
        k = n["e"]
        if k in ("bin", "cmp"):
            return [(n["a"], "e"), (n["b"], "e")]
        if k == "select":
            return [(n["c"], "e"), (n["a"], "e"), (n["b"], "e")]
        if k in ("ext", "trunc"):
            return [(n["a"], "e")]
        if k == "load":
            return [(x, "e") for x in n["index"]]
        return []
    if kind == "v":
        return _vexpr_operands(n)
    k = n["t"]
    if k == "splat":
        return [(n["a"], "e")]
    if k in ("bcast", "expand", "ext", "trunc"):
        return [(n["a"], "t")]
    if k in ("bin", "cmp"):
        return [(n["a"], "t"), (n["b"], "t")]
    if k == "select":
        return [(n["c"], "t"), (n["a"], "t"), (n["b"], "t")]
    return []


def _vexpr_operands(n) -> list:
    """The operands of a VExpr node (`_operands`): VExprs, an `int`'s a TExpr."""
    k = n["x"]
    if k == "int":
        return [(n["t"], "t")]
    if k in ("op", "iop"):
        return [(x, "v") for x in n["args"]]
    if k == "pack":
        return [(x, "v") for x in n["parts"]]
    if k in ("cvt", "bits", "extract"):
        return [(n["a"], "v")]
    if k == "cmp":
        return [(n["a"], "v"), (n["b"], "v")] if "b" in n else [(n["a"], "v")]
    if k == "sel":
        return [(n["c"], "v"), (n["a"], "v"), (n["b"], "v")]
    return []


def _emit(root, kind: str) -> str:
    """`_expr` / `_texpr` (a VExpr's text likewise) with an explicit stack instead of recursion:
    KIR expressions can be thousands of nodes deep (a lane's select or add chain), deeper than
    Python's recursion limit. Operands are emitted in constructor order and each passes through
    `_shared` when it is complete, as the recursive form did, so the text and the shared
    definitions' order are the same."""
    texts: list = []
    stack = [(root, kind, False)]
    while stack:
        n, t, ready = stack.pop()
        ops = _operands(n, t)
        if not ready:
            stack.append((n, t, True))
            stack.extend((c, ct, False) for c, ct in reversed(ops))
            continue
        args = texts[len(texts) - len(ops) :]
        del texts[len(texts) - len(ops) :]
        text = {"e": _expr_text, "t": _texpr_text, "v": _vexpr_text}[t](n, args)
        texts.append(text if not stack else _shared(text, NODE_TYPES[t]))
    return texts[0]


def _expr_text(e, args):
    """The Lean text of Expr node `e` given its operands' texts (`_operands` order)."""
    k, w = e["e"], str(e["w"])
    if k == "const":
        return ctor("const", lint(e["v"]), w)
    if k == "var":
        return ctor("var", lstr(e["name"]), w)
    if k in ("pid", "nprog"):
        return ctor(k, str(e["axis"]), w)
    if k == "bin":
        return ctor(
            "bin", "." + e["o"], args[0], args[1], w, laddr(e.get("addr", False))
        )
    if k == "cmp":
        return ctor("cmp", "." + e["o"], args[0], args[1], w)
    if k == "select":
        return ctor("select", args[0], args[1], args[2], w)
    if k == "ext":
        return ctor("ext", lbool(e["signed"]), args[0], w)
    if k == "trunc":
        return ctor("trunc", args[0], w, laddr(e.get("addr", False)))
    if k == "load":
        return ctor("load", lstr(e["tensor"]), llist(args), w)
    raise AssertionError(k)  # unreachable after kir.validate


def _texpr_text(t, args):
    """The Lean text of TExpr node `t` given its operands' texts (`_operands` order)."""
    k, shape, w = t["t"], llist(map(str, t["shape"])), str(t["w"])
    if k == "range":
        return ctor("range", lint(t["start"]), lint(t["end"]), shape, w)
    if k == "splat":
        return ctor("splat", args[0], shape, w)
    if k in ("bcast", "expand"):
        return ctor(k, args[0], str(t["axis"]), shape, w)
    if k == "bin":
        return ctor(
            "bin", "." + t["o"], args[0], args[1], shape, w, laddr(t.get("addr", False))
        )
    if k == "cmp":
        return ctor("cmp", "." + t["o"], args[0], args[1], shape, w)
    if k == "select":
        return ctor("select", args[0], args[1], args[2], shape, w)
    if k == "full":
        return ctor("full", lint(t["v"]), shape, w)
    if k == "ext":
        return ctor("ext", lbool(t["signed"]), args[0], shape, w)
    if k == "trunc":
        return ctor("trunc", args[0], shape, w, laddr(t.get("addr", False)))
    raise AssertionError(k)


# KIR change 52: the IR.lean names of the `op` and `iop` instructions whose JSON names differ
VOP_NAMES = {"min_nan": "minNaN", "max_nan": "maxNaN", "ex2_approx": "ex2", "lg2_approx": "lg2",
             "rcp_approx": "rcpApprox", "rsqrt_approx": "rsqrt", "sqrt_approx": "sqrtApprox",
             "tanh_approx": "tanh", "sin_approx": "sin", "cos_approx": "cos",
             "div_approx": "divApprox", "div_full": "divFull"}  # fmt: skip
IOP_NAMES = {"mulhi_u": "mulhiU"}


def vfmt(f):
    """The KV.VFmt of a value format (KIR change 52): `.f32`, `(.b 32)`, `.pred`."""
    if f[0] in "bsu" and f[1:].isdigit():
        return ctor(f[0], f[1:])
    return "." + f


def opt_rnd(n):
    """A VExpr's optional `rnd` (KIR change 52) as an Option KV.Rnd."""
    return f"(some .{n['rnd']})" if "rnd" in n else "none"


def _vexpr_text(v, args):
    """The Lean text of VExpr node `v` (KIR change 52) given its operands' texts (`_operands`
    order)."""
    k, f = v["x"], vfmt(v["fmt"])
    if k == "var":
        return ctor("var", lstr(v["name"]), f)
    if k == "const":
        return ctor("const", str(v["bits"]), f)
    if k == "op":
        mods = [lbool(v.get(m, False)) for m in ("ftz", "sat", "contract")]
        return ctor(
            "op", "." + VOP_NAMES.get(v["o"], v["o"]), llist(args), opt_rnd(v), *mods, f
        )
    if k == "cvt":
        return ctor("cvt", args[0], opt_rnd(v), "." + (v.get("sat") or "none"),
                    lbool(v.get("relu", False)), f)  # fmt: skip
    if k == "cmp":
        b = f"(some {args[1]})" if len(args) == 2 else "none"
        return ctor("cmp", "." + v["o"], args[0], b, f)
    if k == "iop":
        return ctor("iop", "." + IOP_NAMES.get(v["o"], v["o"]), llist(args), f)
    if k == "pack":
        return ctor("pack", llist(args), f)
    if k == "extract":
        return ctor("extract", args[0], str(v["lo"]), f)
    return ctor(k, *args, f)  # int, sel, bits, undef


def opt_expr(e):
    """`none` or `(some <Expr>)` for an optional Expr field."""
    return "none" if e is None else f"(some {expr(e)})"


def opt_texpr(t):
    """`none` or `(some <TExpr>)` for an optional TExpr field (a null `mask`)."""
    return "none" if t is None else f"(some {texpr(t)})"


def value_stmt(s, loc):
    """A value statement (KIR change 52) as its `Stmt.val`: the KV.VInstr and the loc."""
    op = s["op"]
    if op in ("vlet", "vshfl"):
        shfl = [texpr(s["src"]), opt_texpr(s["valid"])] if op == "vshfl" else []
        return ctor("val", ctor(op, lstr(s["var"]), vexpr(s["v"]), *shfl), loc)
    name = s["tensor"] if s["space"] == "global" else s["sym"]  # IR.lean's `name`
    head = ["." + s["space"], lstr(name), texpr(s["offsets"]), opt_texpr(s["mask"])]
    if op == "vload":
        other = "none" if s.get("other") is None else f"(some {vexpr(s['other'])})"
        tail = [vfmt(s["fmt"]), lstr(s["var"]), other]
    elif op == "vstore":
        tail = [vexpr(s["v"])]
    else:  # vred
        tail = ["." + s["o"], vexpr(s["v"]), opt_str(s.get("var"))]
    return ctor("val", ctor(op, *head, *tail), loc)


def opt_who(w):
    """An arrive's `who` (KIR change 46): `none` or `(some (<warp>, <lane>))`."""
    return "none" if w is None else f"(some ({expr(w['warp'])}, {expr(w['lane'])}))"


def byte_runs(runs):
    """A bulk store's `misses` (KIR change 19) as a Lean list of KV.ByteRun."""
    return llist(
        f"({{ lo := {lint(m['lo'])}, hi := {lint(m['hi'])}, "
        f"what := {lstr(m['what'])} }} : KV.ByteRun)"
        for m in runs
    )


def smem_event(ev: str, s: dict, loc: str) -> str:
    """The shared-memory events of the P1 specs: smem_write (P1-2, P1-3; its mask is null,
    kir.py), smem_read and proxy_fence (P1-3, kir.md change 24)."""
    if ev == "smem_write":
        slot = (
            "none"
            if "bar" not in s
            else f"(some ({lstr(s['bar'])}, {expr(s['idx'])}, {lbool(s.get('leader', False))}))"
        )
        return ctor(ev, lstr(s["sym"]), texpr(s["offsets"]), str(s["bytes"]),
                    expr(s["warp"]), opt_expr(s.get("lane")), lbool(s.get("sync", False)),
                    lbool(s.get("async", False)), opt_expr(s.get("cta")), slot,
                    lbool(s.get("proxy") == "async"), byte_runs(s.get("misses", [])), loc)  # fmt: skip
    if ev == "smem_read":
        mask = "none" if s.get("mask") is None else f"(some {texpr(s['mask'])})"
        return ctor(ev, lstr(s["sym"]), texpr(s["offsets"]), str(s["bytes"]), mask,
                    opt_expr(s.get("warp")), opt_expr(s.get("lane")), opt_expr(s.get("cta")),
                    loc)  # fmt: skip
    return ctor(ev, opt_expr(s.get("warp")), opt_expr(s.get("lane")),
                lbool(s.get("cluster", False)), loc)  # fmt: skip


def event(s):
    ev, loc = s["ev"], lstr(s["loc"])
    if ev == "bar_init":
        return ctor(ev, lstr(s["bar"]), expr(s["idx"]), expr(s["count"]), loc)
    if ev == "inval":  # KIR changes 26, 44
        return ctor(
            ev, lstr(s["bar"]), expr(s["idx"]), lbool(s.get("joined", False)), loc
        )
    if ev == "arrive":
        return ctor(
            ev,
            lstr(s["bar"]),
            expr(s["idx"]),
            str(s.get("n", 1)),
            lbool(s.get("per_warp", False)),
            opt_expr(s.get("cta")),
            lbool(s.get("every", False)),
            opt_who(s.get("who")),
            loc,
        )
    if ev == "commit_arrive":
        return ctor(
            ev, lstr(s["bar"]), expr(s["idx"]), opt_expr(s.get("cta_mask")), loc
        )
    if ev in ("expect_tx", "complete_tx"):
        return ctor(
            ev,
            lstr(s["bar"]),
            expr(s["idx"]),
            expr(s["bytes"]),
            opt_expr(s.get("cta")),
            loc,
        )
    if ev == "wait":
        return ctor(
            ev,
            lstr(s["bar"]),
            expr(s["idx"]),
            expr(s["parity"]),
            opt_expr(s.get("cta")),
            loc,
        )
    if ev == "wait_reach":  # KIR change 37
        return ctor(ev, lstr(s["bar"]), expr(s["lo"]), expr(s["hi"]), loc)
    if ev == "tma_load":
        return ctor(
            ev,
            lstr(s["desc"]),
            llist(map(expr, s["coords"])),
            lstr(s["bar"]),
            expr(s["idx"]),
            opt_expr(s.get("cta_mask")),
            lbool(s.get("leader", False)),
            loc,
        )
    if ev == "tma_gather4":
        return ctor(
            ev, lstr(s["desc"]), llist(map(expr, s["coords"])),
            lstr(s["bar"]), expr(s["idx"]), loc,
        )  # fmt: skip
    if ev in ("tma_store", "tma_reduce"):
        red = [opt_str(s.get("red"))] if ev == "tma_reduce" else []
        return ctor(ev, lstr(s["desc"]), llist(map(expr, s["coords"])), *red,
                    opt_expr(s.get("issuer")), loc)  # fmt: skip
    if ev in ("gload", "gstore", "gatomic"):
        mask = "none" if s["mask"] is None else f"(some {texpr(s['mask'])})"
        if ev == "gstore" and s.get("part") is not None:  # KIR change 48
            return ctor("gstore_part", lstr(s["tensor"]), texpr(s["offsets"]), mask,
                        str(s["part"]), nondet(s), loc)  # fmt: skip
        who = opt_expr(s.get("issuer"))
        extra = {"gload": [], "gstore": [nondet(s), who],
                 "gatomic": [opt_str(s.get("red")), nondet(s), who]}[ev]  # fmt: skip
        return ctor(ev, lstr(s["tensor"]), texpr(s["offsets"]), mask, *extra, loc)
    if ev == "work":
        return ctor(
            ev, llist(f"({lstr(k)}, {expr(v)})" for k, v in s["fields"].items()), loc
        )
    if ev == "tmem":
        rects = [
            f"({{ use := .{r['use']}, write := {lbool(r['write'])}, lane := {expr(r['lane'])}, "
            f"nlanes := {r['nlanes']}, col := {expr(r['col'])}, ncols := {r['ncols']} }} : KV.TmemRect)"
            for r in s["rects"]
        ]
        return ctor(
            ev,
            "." + s["inst"],
            expr(s["warp"]),
            llist(rects),
            opt_expr(s.get("cta_mask")),
            lstr(s.get("site", "")),
            str({None: 0, True: 1, "arm": 2}[s.get("maybe")]),
            loc,
        )
    if ev == "tmem_wait":
        return ctor(ev, lbool(s["ld"]), lbool(s.get("maybe", False)), loc)
    if ev == "named_bar":
        return ctor(ev, expr(s["id"]), expr(s["count"]), lbool(s["sync"]),
                    lbool(s.get("all", False)), loc)  # fmt: skip
    if ev == "nb_open":  # its kind, id, count and sync are for audit (IR.lean)
        return ctor(ev, lbool(s["certain"]), lstr(s["why"]), loc)
    if ev == "nb_rep":  # its why is for audit (IR.lean)
        return ctor(ev, lbool(s["begin"]), lstr(s.get("key", "")), loc)
    if ev == "bulk_store":
        t = s.get("tmap")
        tmap = "none" if t is None else f"(some ({lstr(t['base'])}, {expr(t['addr'])}))"
        return ctor(ev, "." + s["kind"], expr(s["warp"]), opt_expr(s.get("lane")),
                    lstr(s["sym"]), expr(s["src"]), str(s["bytes"]), tmap,
                    byte_runs(s.get("misses", [])), loc)  # fmt: skip
    if ev in ("bulk_commit", "warp_sync"):
        return ctor(ev, loc)
    if ev == "bulk_wait":
        return ctor(ev, str(s["n"]), lbool(s["read"]), loc)
    if ev in ("smem_write", "smem_read", "proxy_fence"):
        return smem_event(ev, s, loc)
    if ev == "tmap_write":
        return ctor(ev, lstr(s["base"]), expr(s["addr"]), expr(s["warp"]), loc)
    if ev == "handoff_put":  # `cta`/`bar`/`idx`: an asynchronous put (KIR change 36)
        put = (f"(some ({expr(s['cta'])}, {lstr(s['bar'])}, {expr(s['idx'])}))"
               if "cta" in s else "none")  # fmt: skip
        return ctor(
            ev, lstr(s["chan"]), expr(s["value"]), opt_expr(s.get("index")), put, loc
        )
    if ev == "handoff_get":
        return ctor(ev, lstr(s["chan"]), lstr(s["var"]), opt_expr(s.get("index")), loc)
    if ev == "gsig":
        return ctor(ev, lstr(s["tensor"]), expr(s["index"]), expr(s["value"]),
                    lbool(s.get("data_lo", False)), loc)  # fmt: skip
    if ev == "gwait":
        var = f"(some ({lstr(s['var'])}, {s['w']}))" if "var" in s else "none"
        return ctor(
            ev, lstr(s["tensor"]), expr(s["index"]), expr(s["target"]), var, loc
        )
    if ev == "gclaim":
        return ctor(ev, lstr(s["tensor"]), expr(s["index"]), expr(s["value"]),
                    lstr(s["var"]), str(s["w"]), loc)  # fmt: skip
    if ev == "rput":
        return ctor(
            ev, lstr(s["chan"]), expr(s["ord"]), str(s["field"]), expr(s["value"]), loc
        )
    if ev == "rget":
        return ctor(ev, lstr(s["chan"]), expr(s["ord"]), str(s["field"]), lstr(s["var"]),
                    str(s["w"]), loc)  # fmt: skip
    if ev in WITNESS_ARGS:  # KIR change 23
        return witness_ctor(s, loc)
    if ev == "ctr_init":  # KIR change 35
        return ctor(ev, lstr(s["ctr"]), loc)
    if ev == "ctr_add":
        return ctor(ev, lstr(s["ctr"]), expr(s["n"]), opt_expr(s.get("cta")), loc)
    if ev == "ctr_wait":
        return ctor(ev, lstr(s["ctr"]), "." + s["cmp"], expr(s["bound"]), loc)
    raise AssertionError(ev)


def witness_ctor(s: dict, loc: str) -> str:
    """The Lean constructor of a witness KIR's own event (KIR change 23)."""
    return ctor(s["ev"], *[f(s[k]) for k, f in WITNESS_ARGS[s["ev"]]], loc)


# The constructor arguments of the witness KIR's own events (KIR change 23), in order: (field,
# how it is emitted).
WITNESS_ARGS = {
    "gtake": (
        ("tensor", lstr),
        ("index", expr),
        ("accept", expr),
        ("var", lstr),
        ("w", str),
    ),
    "gdirty": (("tensor", lstr), ("index", expr)),
    "unknown": (("var", lstr), ("w", str), ("why", lstr)),
}


class Chunks:
    """Chunk definitions; `take()` returns the pending ones, to be emitted before their use."""

    def __init__(self):
        self.count = 0
        self.pending = []

    def take(self):
        defs, self.pending = self.pending, []
        return defs

    def list(self, items, elem_type, indent=None):
        """Lean list of `items` (terms of type elem_type), one per line if `indent` is given."""
        if len(items) > CHUNK:
            names = []
            for j in range(0, len(items), CHUNK):
                names.append(f"chunk{self.count}")
                self.count += 1
                body = self.list(
                    items[j : j + CHUNK], elem_type, None if indent is None else 0
                )
                self.pending.append(f"def {names[-1]} : List ({elem_type}) := {body}\n")
            return f"(List.flatten {self.list(names, f'List ({elem_type})')})"
        if indent is None or not items:
            return llist(items)
        pad = " " * (indent + 2)
        return "[\n" + ",\n".join(pad + x for x in items) + "]"


def block(stmts, indent, chunks):
    return chunks.list([stmt(s, indent + 2, chunks) for s in stmts], "KV.Stmt", indent)


def stmt(s, indent, chunks):
    op, loc = s["op"], lstr(s.get("loc", ""))
    if op == "event":
        return ctor("event", event(s))
    if op in emit_data.VINSTR:  # KIR change 52
        return value_stmt(s, loc)
    if op == "let":  # lazy: KIR change 42
        lazy = "true" if s.get("lazy") else "false"
        return ctor("let", lstr(s["var"]), expr(s["expr"]), lazy, loc)
    if op == "for":
        body = block(s["body"], indent, chunks)
        return ctor(
            "for",
            lstr(s["var"]),
            expr(s["lb"]),
            expr(s["ub"]),
            expr(s["step"]),
            body,
            loc,
        )
    if op == "while":
        return ctor(
            "while",
            expr(s["cond"]),
            block(s["body"], indent, chunks),
            str(s["max_iters"]),
            loc,
        )
    if op == "if":
        return ctor(
            "if",
            expr(s["cond"]),
            block(s["then"], indent, chunks),
            block(s["else"], indent, chunks),
            loc,
        )
    if op in ("assert", "assume"):
        return ctor(op, expr(s["cond"]), lstr(s["msg"]), loc)
    raise AssertionError(op)


def tensor(t):
    seg = t["segments"]
    seg_l = (
        "none"
        if seg is None
        else (
            f"(some {{ dim := {seg['dim']}, offsets := {lstr(seg['offsets'])}, per := {lstr(seg['per'])} }})"
        )
    )
    return (
        f"{{ name := {lstr(t['name'])}, kind := .{t['kind']}, elem_bytes := {t['elem_bytes']},\n"
        f"      shape := {llist(map(expr, t['shape']))},\n"
        f"      strides := {llist(map(expr, t['strides']))},\n"
        f"      segments := {seg_l}, role := .{t['role']}, metadata := {lbool(t['metadata'])},\n"
        f"      box := {llist(map(str, t.get('box', [])))}"
        + (f", sync := some {t['sync']['width']}" if "sync" in t else "")
        + (", metadataWritten := true" if t.get("metadata_written") else "")
        + (
            f", alloc := some ({expr(t['alloc'][0])}, {expr(t['alloc'][1])})"
            if "alloc" in t
            else ""
        )
        + " }"
    )


def intended(v, chunks):
    if isinstance(v, str):
        return "." + v
    return f"(.rows {chunks.list([f'({lo}, {hi})' for lo, hi in v], 'Nat × Nat')})"


def ident(s):
    """`s` with every character outside [A-Za-z0-9_] replaced by '_'."""
    return re.sub(r"\W", "_", s, flags=re.ASCII)


def roles(k, chunks):
    """The role definitions of kernel `k`, each after the chunk and shared-term definitions it
    uses (one Shared for all its role bodies), and their names."""
    out, names = [], []
    stack = _SHARED.__dict__.setdefault("stack", [])
    stack.append(Shared(chunks))
    try:
        for i, r in enumerate(k["roles"]):
            name = f"role{i}_{ident(r['name'])}"
            names.append(name)
            body = block(r["body"], 2, chunks)
            out += chunks.take() + [
                f"def {name} : KV.Role where",
                f"  name := {lstr(r['name'])}",
                f"  warps := {r['warps']}",
                f"  threads_per_issue := {r['threads_per_issue']}",
                f"  body := {body}",
                *([f"  group := {lstr(r['group'])}"] if "group" in r else []),
                "",
            ]
    finally:
        stack.pop()
    return out, names


def input_specs(k, picked=None):
    """Per input (the indices `picked`, default all), (Lean name, label) of its specs
    (kir.labels), in report order."""
    inps = k["case"]["inputs"]
    return [[(spec, label) for label, (spec, _) in kir.SPECS.items() if label in labels]
            for labels in (kir.labels(k, inps[i]["name"])
                           for i in (range(len(inps)) if picked is None else picked))]  # fmt: skip


def debug_evals(inputs, kind, specs, profile, selfcheck):
    """The per-input `#eval`s that replace the verdicts under --profile (lean/KV/Profile.lean;
    `profile` = (log path, CTA limit), a negative limit: every issue and note of every spec,
    `dumpIssues`) or --selfcheck (lean/KV/SelfCheck.lean); None for neither. `kind` is
    checkAll's report kind (lean/KV/Command.lean: 0 P0, 1 P1, 2 P0-6), `specs` the Lean list
    of each input's specs."""
    if profile is not None:
        log, limit = profile
        if limit < 0:
            return [
                f"#eval KV.Profile.dumpIssues kernel {name} {lstr(log)} {ss}"
                for name, ss in zip(inputs, specs)
            ]
        return [
            f"#eval KV.Profile.run kernel {name} {lstr(log)} {limit} {kind} {ss}"
            for name, ss in zip(inputs, specs)
        ]
    if selfcheck:
        return [
            f"#eval KV.SelfCheck.run kernel {name} {ss}"
            for name, ss in zip(inputs, specs)
        ]
    return None


def data_files(stem, k):
    """The data files of KIR `k` (lean/KV/Load.lean) for a Lean file named `<stem>.lean`: file
    name -> text, the kernel's `<stem>.kernel.lkvd` first, then `<stem>.input<i>.lkvd` per case
    input."""
    claims = "claims" in (k.get("representative") or ())  # change 38
    files = {
        f"{stem}.kernel.lkvd": emit_data.kernel_data(
            k, tickets.analyze(k) if claims else None
        )
    }
    for i, inp in enumerate(k["case"]["inputs"]):
        files[f"{stem}.input{i}.lkvd"] = emit_data.input_data(k, inp)
    return files


def input_names(k):
    """The Lean names of KIR `k`'s case inputs."""
    return [
        f"input{i}_{ident(inp['name'])}" for i, inp in enumerate(k["case"]["inputs"])
    ]


def certificate_kinds(k):
    """The certificate commands KIR `k` gets, by the first word of the line each prints: the
    ticket certificate's `#lkv_schedules` (change 38) on a KIR with representative claims, and
    the cursor certificate's `#lkv_cursors` (lean/KV/Cursors.lean) when the ticket analysis
    refuses its claims."""
    if "claims" not in (k.get("representative") or ()):
        return []
    return ["SCHEDULES"] + (["CURSORS"] if tickets.analyze(k)[0] is None else [])


def emit(
    k,
    src_name,
    legacy=False,
    profile=None,
    selfcheck=False,
    with_selfcheck=False,
    data=None,
    inputs=None,
    certs="inline",
):
    """The Lean file of KIR `k`: with `data` (a file stem), `kernel` and the inputs read from
    `data_files(data, k)` next to it; else as Lean terms (`text_defs`). `inputs`: the indices
    of the case inputs it checks (default all), each under its name in the whole KIR. `certs`:
    the certificate commands (`certificate_kinds`) after the checks ("inline"), left out
    ("none"), or alone, without the checks ("only": scripts/lkv.py runs them in a Lean file of
    their own, so that their time never touches the verdicts)."""
    out = [
        f"-- Generated by frontend/emit_lean.py from {src_name}; do not edit.",
        "import KV"
        + (
            "\nimport KV.Profile"
            if profile is not None
            else "\nimport KV.SelfCheck"
            if selfcheck or with_selfcheck
            else ""
        ),
        "",
        "set_option maxHeartbeats 0",
        "",
        f"namespace KIR.«{ident(k['kernel'])}»",
        "",
    ]
    names = input_names(k)
    picked = range(len(names)) if inputs is None else inputs
    if data is None:
        out += text_defs(k)
    else:
        out += [f'def kernel : KV.Kernel := lkv_kernel% "{data}.kernel.lkvd"', ""]
        out += [
            f'def {names[i]} : KV.Input := lkv_input% "{data}.input{i}.lkvd"'
            for i in picked
        ]
        out.append("")
    inputs = [names[i] for i in picked]
    nb = "nbar" in k
    p1 = "tmem" in k or "p1" in k
    specs = input_specs(k, picked)
    kind = 1 if p1 else 2 if nb else 0
    spec_lists = [llist(f".{spec}" for spec, _ in ss) for ss in specs]
    debug = debug_evals(inputs, kind, spec_lists, profile, selfcheck)
    if debug is not None:
        out += debug
    elif legacy:
        run = "KV.runP1" if p1 else "KV.runNb" if nb else "KV.runCase"
        out += [f"#eval {run} kernel {name}{'' if nb else ' ' + sl}"
                for name, sl in zip(inputs, spec_lists)]  # fmt: skip
        out.append("")
        for name, ss in zip(inputs, specs):
            for spec, label in ss:
                out.append(
                    f"theorem {label.replace('-', '_')}_{spec}__{name} : KV.Holds .{spec} kernel {name} := by native_decide"
                )
    else:
        cmd = "#lkv_check_p1" if p1 else "#lkv_check_nb" if nb else "#lkv_check"
        names = [" ".join(spec for spec, _ in ss) for ss in specs]
        if certs != "only":
            out += [f"{cmd} kernel {name} {ns}" for name, ns in zip(inputs, names)]
        if certs != "none":
            cert = {"SCHEDULES": "#lkv_schedules", "CURSORS": "#lkv_cursors"}
            for kind_ in certificate_kinds(k):
                out += [
                    f"{cert[kind_]} kernel {name} {ns}"
                    for name, ns in zip(inputs, names)
                ]
        if with_selfcheck and certs != "only":
            out += debug_evals(inputs, kind, spec_lists, None, True)
    out += ["", f"end KIR.«{ident(k['kernel'])}»", ""]
    return "\n".join(out)


def text_defs(k):
    """`kernel` and the inputs of KIR `k` as Lean terms (elaborated; `--text`)."""
    # IR.lean's `Ir` constructor of each kir.IRS value (`cute-mlir` needs «»).
    ir = {"ttgir": ".ttgir", "cute-mlir": ".«cute-mlir»", "ptx": ".ptx"}[k["ir"]]
    out = []
    chunks = Chunks()
    defs, role_defs = roles(k, chunks)
    out += defs
    out += [
        "def kernel : KV.Kernel where",
        f"  kir_version := {k['kir_version']}",
        f"  kernel := {lstr(k['kernel'])}",
        f"  source := {lstr(k['source'])}",
        f"  ir := {ir}",
        f"  grid := {llist(map(expr, k['grid']))}",
        "  params := "
        + llist(
            f"{{ name := {lstr(p['name'])}, type := .{p['type']} }}"
            for p in k["params"]
        ),
        "  tensors := [\n    " + ",\n    ".join(map(tensor, k["tensors"])) + "]",
        "  barriers := "
        + llist(
            f"{{ name := {lstr(b['name'])}, count := {expr(b['count'])}, num := {expr(b['num'])}"
            + (
                f", place := some ({lstr(b['place']['sym'])}, {b['place']['off']})"
                if "place" in b
                else ""
            )
            + " }"
            for b in k["barriers"]
        ),
        f"  roles := {llist(role_defs)}",
    ]
    if k.get("cluster", [1, 1, 1]) != [1, 1, 1]:
        out.append(f"  cluster := {llist(map(str, k['cluster']))}")
    if "tmem" in k:
        t = k["tmem"]
        out.append(
            f"  tmem := some {{ cols := {t['cols']}, zeroBase := {lbool(t['base'] == 'zero')} }}"
        )
    if "cta_threads" in k:
        out.append(f"  cta_threads := some {k['cta_threads']}")
    if (
        "tmem" in k or "p1" in k
    ):  # change 33: an inval of a slot other roles use is a limit
        out.append("  p1 := true")
    out += ["  witness := true"] * (
        k.get("nbar", {}).get("witness") is True
    )  # change 23
    out += ["  spins := true"] * bool(k.get("spins"))  # change 29
    claims = "claims" in (k.get("representative") or ())
    if claims:  # change 38
        info, why = tickets.analyze(k)
        if info is None:
            out.append(f"  ticketsWhy := {lstr(why)}")
        else:
            aliases = llist(f"({lstr(a)}, {lstr(c)})" for a, c in info["aliases"])
            bars = llist(f"({ri}, {i})" for ri, i in info["private_bars"])
            out.append(
                f"  tickets := some {{ aliases := {aliases}, privateBars := {bars}, "
                f"localOutcomes := {lbool(info['local'])}, "
                f"syncFreeOutcomes := {lbool(info['sync_free'])} }}"
            )
    out += ["  determinism := true"] * (k.get("determinism") is True)  # change 51
    out += ["  values := true"] * (k.get("values") is True)  # change 52
    out.append("")
    elision = llist(map(lstr, k["case"].get("elision_flags", [])))
    refs = kir.sched_refs(k)  # P2-2 (change 51): an input's reference schedule
    defs = {inp["name"]: n for inp, n in zip(k["case"]["inputs"], input_names(k))}
    for inp, name in zip(k["case"]["inputs"], input_names(k)):
        grid = f"(some {llist(map(str, inp['grid']))})" if "grid" in inp else "none"
        meta = llist(
            f"({lstr(n)}, {chunks.list([lint(x) for x in v], 'Int')}.toArray)"
            for n, v in inp.get("metadata", {}).items()
        )
        iw = llist(
            f"({lstr(n)}, {intended(v, chunks)})"
            for n, v in inp.get("intended_writes", {}).items()
        )
        out += chunks.take() + [
            f"def {name} : KV.Input where",
            f"  name := {lstr(inp['name'])}",
            "  params := "
            + llist(f"({lstr(n)}, {lint(v)})" for n, v in inp["params"].items()),
            f"  grid := {grid}",
            f"  metadata := {meta}",
            "  flags := "
            + llist(
                f"({lstr(n)}, {lbool(v)})" for n, v in inp.get("flags", {}).items()
            ),
            "  shapes := "
            + llist(
                f"({lstr(n)}, {llist(map(str, v))})"
                for n, v in inp.get("shapes", {}).items()
            ),
            f"  intended_writes := {iw}",
            f"  elision_flags := {elision}",
        ]
        if "capacity" in inp:  # KIR change 18
            c = inp["capacity"]
            cl = f"some {c['clusters']}" if "clusters" in c else "none"
            out.append(f"  capacity := some ({c['ctas']}, {cl})")
        if inp.get("sync_groups"):  # KIR change 18
            out.append(
                "  syncGroups := "
                + llist(llist(map(str, g)) for g in inp["sync_groups"])
            )
        if inp.get("views"):  # KIR change 31
            out.append(
                "  views := "
                + llist(
                    f"({lstr(x)}, {lstr(v['of'])}, {lint(v['offset'])})"
                    for x, v in sorted(inp["views"].items())
                )  # fmt: skip
            )
            if any(v.get("unchecked") for v in inp["views"].values()):
                out.append(
                    "  uncheckedViews := "
                    + llist(lstr(x) for x, v in sorted(inp["views"].items()) if v.get("unchecked"))
                )  # fmt: skip
        out += [f"  schedRef := some {defs.get(refs.get(inp['name']))}"] * bool(
            refs.get(inp["name"])
        )
        out.append("")
    return out


def write_data(k, directory, stem):
    """Write the data files of KIR `k` (`data_files(stem, k)`) into `directory`; their paths."""
    paths = []
    for name, body in data_files(stem, k).items():
        path = os.path.join(os.fspath(directory), name)
        with open(path, "w", encoding="utf-8") as f:
            f.write(body)
        paths.append(path)
    return paths


def write(k, src_name, lean_path, text=False, **kw):
    """Write the Lean file of KIR `k` to `lean_path` and its data files next to it (with `text`,
    the Lean-terms form, no data file); `kw` as `emit`'s. Returns the paths written."""
    lean_path = os.fspath(lean_path)
    stem = os.path.basename(lean_path).removesuffix(".lean")
    paths = [] if text else write_data(k, os.path.dirname(lean_path), stem)
    with open(lean_path, "w", encoding="utf-8") as f:
        f.write(emit(k, src_name, data=None if text else stem, **kw))
    return [lean_path, *paths]


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("kir", help="KIR JSON file")
    ap.add_argument(
        "-o",
        "--output",
        help="Lean file to write, with its data files next to it (default: stdout, --text)",
    )
    ap.add_argument(
        "--text",
        action="store_true",
        help="the kernel and inputs as Lean terms in the Lean file (elaborated), no data file",
    )
    ap.add_argument(
        "--legacy-theorems",
        action="store_true",
        help="one native_decide theorem per (spec, input), as before #lkv_check",
    )
    ap.add_argument(
        "--profile",
        metavar="LOG[:N]",
        help="time one evaluation per input instead of checking it (lean/KV/Profile.lean), "
        "appending to LOG; N > 0 evaluates only the first N CTAs; N = -1 appends every issue "
        "and note of every spec instead",
    )
    ap.add_argument(
        "--selfcheck",
        action="store_true",
        help="compare the evaluator's shortcuts with what they replace on every input "
        "instead of checking it (lean/KV/SelfCheck.lean)",
    )
    ap.add_argument(
        "--with-selfcheck",
        action="store_true",
        help="the self-checks of --selfcheck after the checks, in the same file",
    )
    args = ap.parse_args()
    profile = None
    if args.profile:
        log, _, n = args.profile.partition(":")
        profile = (os.path.abspath(log), int(n or 0))
    with open(args.kir) as f:
        k = json.load(f)
    errors = kir.validate(k)
    if errors:
        for e in errors:
            print(f"{args.kir}: {e}", file=sys.stderr)
        return 1
    kw = {
        "legacy": args.legacy_theorems,
        "profile": profile,
        "selfcheck": args.selfcheck,
        "with_selfcheck": args.with_selfcheck,
    }
    if args.output:
        write(k, os.path.basename(args.kir), args.output, args.text, **kw)
    else:
        sys.stdout.write(emit(k, os.path.basename(args.kir), **kw))
    return 0


if __name__ == "__main__":
    sys.exit(main())
