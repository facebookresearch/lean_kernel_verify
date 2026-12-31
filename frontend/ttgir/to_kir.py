# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""TTGIR -> KIR (references/kir.md), Layer 1 for TLX/Triton.

    to_kir --dump /tmp/lkv_out/tlx/<case>/dump.json --case CASE.json [--jobs N]

For every specialization in dump.json: parse its TTGIR (mlir_text), slice it (slicing),
translate the kept ops with the op table (op_table, references/ir_ops.md) and write
<spec>.kir.json next to the dump, with `case.inputs` holding every input whose launch
compiled to that specialization. Every unsupported construct on the kept slice and every
dropped op whose result reaches the slice is a hard error naming the op and its loc, of
kind "gap" (refused by design) or "error" (the case or LKV must be fixed; `KirError`).

Translation switch: LKV_FRONTEND=ptx, the default (unset or empty), translates each
specialization's PTX instead (build_ptx: the PTX core's Facts, frontend/ptx/translate.py,
with this file's naming, tensors, inputs and checks; KIR `ir` "ptx"), and where its
launches prefer other cluster dims also the all-preferred geometry, <spec>@cluster<dims>
(geometries; launches that disagree on the preferred dims or break a CUDA rule
for them: `<spec>@cluster` refused, the regular KIR kept); "legacy" is the TTGIR
translation above, which refuses such a specialization (check_preferred_cluster: it
checks one geometry).

Geometries (geometries, one rule for the P0 translation of the PTX, P0-6 and P1): a
specialization's regular cluster dims, `<spec>`, and where its launches prefer other
cluster dims the all-preferred geometry `<spec>@cluster<dims>` or the refused
`<spec>@cluster`, decided before anything is translated; a launch whose function's
required cluster differs from its cluster dims refuses each of them.

P1 pass (LKV_FRONTEND=ptx only; LKV_P1=0 skips it): the PTX core's P1 pass of both P1
specs (frontend/ptx/translate.py translate_p1: the TMEM events of P1-1, tmem.py, and the
bulk store events of P1-2, bulk.py; references/kir.md changes 10 and 15) gives a P1 KIR
<spec>.p1.json per specialization that allocates TMEM or has a bulk async store (and per
all-preferred geometry; where preferred_geometry fails: `<spec>@cluster` refused), deciding
the specs that translate (a refusal of one spec's rules leaves the other's verdicts),
logged as `[to_kir] <spec>: P1 (<specs>): ...` and, per spec it does not decide,
`<spec> refused|error|not_applicable: <why>`; it never changes the P0 KIR or the exit
status.

P0-6 pass (whatever the translation): the PTX's barrier pass (build_nb,
frontend/ptx/nbar.py; references/kir.md change 14) gives a P0-6 KIR <spec>.nb.json per
specialization (and per all-preferred geometry), logged as `[to_kir] <spec>: P0-6 ...`,
or `P0-6 FAILED (<kind>): <why>`; it never changes the P0 KIR or the exit status.

Tasks (translate_all): the P0 translation, the P0-6 pass and the P1 pass of each
(specialization, geometry) are independent tasks, run in up to --jobs forked processes
(one KIR each), each child sending back only its log line's contents (the KIR's summary,
or the failure's kind and message); the lines come in task order (P0, then P0-6, then
P1, each in spec order), each as soon as the tasks before it ended.

report.json (Report), next to dump.json, is what lkv.py reads (the log lines are for
humans): one entry per variant (`<spec>`, `<spec>@cluster<dims>`, `<spec>@cluster`; in
spec order, each specialization's regular variant first), as in the CuTe frontend's
kir/report.json: {variant, kernel, inputs (those with a launch of the specialization),
the P0 translation's "kir" or "error" and "kind" (none for a geometry the legacy P0
translation does not check), "not_tensors" (if any: the parameters the case's `tensors`
or `intended_writes` name that are no tensors in this variant, not_tensors), "nb":
{status, kir | error} (P0-6), "p1": [{status, kir | error, specs}] (one entry per result
of the P1 pass, each P1 spec in one: the P1 KIR and the specs it decides first; every
spec not_checked in the legacy translation)}. It is
written before the first task, every result still to come an error (to_kir stopped before
it), and again as each line is logged, so a to_kir that stops leaves every result it
logged.
"""

import argparse
import copy
import itertools
import json
import math
import multiprocessing
import multiprocessing.connection
import os
import re
import struct
import sys
import traceback
from pathlib import Path
from typing import Any, NamedTuple

from .. import kir as kir_contract
from ..ptx import launch as ptx_launch, p1specs, sync as ptx_sync
from . import kir_build as K, op_table, var_names
from .mlir_text import (
    Block,
    Op,
    parse,
    ParseError,
    REPO_PREFIX,
    split_top,
    strip_strings,
    Value,
    walk,
)
from .op_table import OpError
from .slicing import SliceError, Slicer, terminator

# Fuel for `while` loops: the frontend does not prove loop bounds, so `max_iters` is a
# budget; reaching it is a verdict error in Layer 2, never a silent pass.
WHILE_FUEL = 1 << 16
CLC_SCHEDULES = ptx_sync.CLC_SCHEDULES
MAX_PROTOCOL_INPUTS = (
    4096  # KIR inputs one launch input may expand to (_with_protocols)
)
# Bytes per element of the tensormap `elem_type` values Triton's tensormap_create carries:
# the PTX `tensormap.replace .elemtype` encoding (0 u8, 1 u16, 2 u32, 3 s32, 4 u64, 5 s64,
# 6 f16, 7 f32, 8 f32.ftz, 9 f64, 10 bf16, 11 tf32, 12 tf32.ftz); 13-15 are the packed
# sub-byte formats (b4x16, b4x16_p64, b6x16_p32).
TMA_ELEM_BYTES = {
    0: 1,
    1: 2,
    2: 4,
    3: 4,
    4: 8,
    5: 8,
    6: 2,
    7: 4,
    8: 4,
    9: 8,
    10: 2,
    11: 4,
    12: 4,
}


class KirError(Exception):
    """A construct the frontend cannot translate exactly. `kind`: "gap", a construct it
    refuses by design (a known limit, not an error), or "error", something the case or LKV
    must fix (the `[to_kir] <spec>: FAILED (<kind>): ...` line)."""

    def __init__(self, msg: str, kind: str = "gap"):
        super().__init__(msg)
        self.kind = kind


def failure_kind(e: Exception) -> str:
    """ "gap" or "error" for an exception that stopped a translation (KirError.kind; a
    TTGIR text the parser cannot read is an error, a slice or op-table refusal a gap)."""
    return getattr(e, "kind", "error" if isinstance(e, ParseError) else "gap")


def _mod_int(attrs: str, key: str, default: int | None = None) -> int | None:
    m = re.search(rf'"?{re.escape(key)}"? = (\d+) : i32', attrs)
    return int(m.group(1)) if m else default


class Translator:
    def __init__(self, module, case: dict, work_fields: dict):
        self.m = module
        self.body: Block = module.func.regions[0]
        num_warps = _mod_int(module.attrs, "ttg.num-warps")
        if num_warps is None:
            raise KirError(
                "module attribute ttg.num-warps (warps of the default role) is missing"
            )
        self.num_warps: int = num_warps
        if _mod_int(module.attrs, "ttg.threads-per-warp") != 32:
            raise KirError("module attribute ttg.threads-per-warp must be 32")
        self.cluster = [
            _mod_int(module.attrs, f"ttg.cluster-dim-{a}", 1) for a in "xyz"
        ]
        # Multi-CTA layouts scale barrier counts and paired (2-CTA) MMA modules multicast
        # every tcgen05 commit to the peer CTA: both need cross-CTA events (not in KIR v1).
        if _mod_int(module.attrs, "ttg.num-ctas", 1) != 1:
            raise KirError("ttg.num-ctas > 1 (multi-CTA layouts) is not in KIR v1")
        for flag in ("ttng.two-ctas", "tlx.enable_paired_cta_mma"):
            if re.search(rf'"?{re.escape(flag)}"? = true', module.attrs):
                raise KirError(
                    f"module attribute {flag} (2-CTA paired MMA) is not in KIR v1"
                )
        self.case = case
        self.work_fields = work_fields
        self.tensors: dict[str, dict] = {}
        self.barriers: dict[str, dict] = {}
        # (kind, KIR name) -> the op whose value has that name (_claim).
        self.claimed: dict[tuple, Op] = {}
        self.metadata: set[str] = set()
        self.written: set[str] = set()
        self.uses_clc = False
        self.device_descs: dict[
            int, dict
        ] = {}  # id(scratch op) -> in-kernel descriptor
        self.desc_bases: dict[
            str, str
        ] = {}  # KIR desc tensor of an in-kernel descriptor -> base pointer
        self.param_names = {v.name for v in module.args if v.type in K.INT_WIDTHS}
        self.captures: dict = {}
        self.work_events = 0
        # The KIR variable of each SSA value is a token until the role is complete
        # (_var, var_names.name_role).
        self.var_tokens: dict[Value, str] = {}
        self.var_values: list[Value] = []
        for op in walk(self.body):
            op_table.classify(op)
        self.slice = Slicer(self.body).run_with(self._work_roots())

    # -- roles ---------------------------------------------------------------------------
    def roles(self) -> list[dict]:
        ws_ops = [op for op in walk(self.body) if op.name == "ttg.warp_specialize"]
        if not ws_ops:
            return [
                self._role(
                    "default", self.num_warps, lambda: self._region(self.body), []
                )
            ]
        ws = ws_ops[0]
        if (
            len(ws_ops) > 1
            or ws not in self.body.ops
            or self.body.more
            or ws.regions[0].more
        ):
            raise KirError(
                f"{ws.where()}: only one top-level warp_specialize in a structured "
                f"kernel body is supported"
            )
        k = self.body.ops.index(ws)
        ops = self.body.ops[:k] + ws.regions[0].ops + self.body.ops[k + 1 :]
        roles = [self._role("default", self.num_warps, lambda: self._block(ops), [])]
        for idx, (region, hdr) in enumerate(zip(ws.regions[1:], ws.region_headers[1:])):
            m = re.search(r"num_warps\((\d+)\)", hdr)
            if not m:
                raise KirError(f"partition{idx} of {ws.where()} has no num_warps")
            binds = list(zip(region.args, ws.operands))
            roles.append(
                self._role(
                    f"partition{idx}",
                    int(m.group(1)),
                    lambda r=region: self._region(r),
                    binds,
                )
            )
        return roles

    def _region(self, block: Block) -> list:
        return self._cfg(block) if block.more else self._block(block.ops)

    def _cfg(self, entry: Block) -> list:
        """An acyclic CFG without block arguments (e.g. early `return`) as nested ifs.

        A block reached along several paths is emitted on each path; that is exact for
        acyclic control flow. Loops and block arguments are hard errors.
        """
        blocks = {b.label: b for b in entry.more}

        def go(b: Block, path: tuple) -> list:
            if b.label in path:
                raise KirError(f"unstructured loop through block {b.label}")
            if b is not entry and b.args:
                raise KirError(
                    f"block {b.label} has arguments (unstructured control flow)"
                )
            term = b.ops[-1]
            if term.name not in ("cf.cond_br", "cf.br"):
                return self._block(b.ops)
            succ = re.findall(r"\^(\w+)(\()?", strip_strings(term.text))
            if any(paren for _, paren in succ):
                raise KirError(f"branch with block operands {term.where()}")
            stmts = self._block(b.ops[:-1])
            targets = [blocks["^" + name] for name, _ in succ]
            if term.name == "cf.br":
                return stmts + go(targets[0], path + (b.label,))
            cond = self._int(term.operands[0])["e"]
            then, else_ = (go(t, path + (b.label,)) for t in targets)
            return stmts + [
                self._stmt("if", term, cond=cond, then=then, **{"else": else_})
            ]

        return go(entry, ())

    def _role(self, name: str, warps: int, emit, captures: list) -> dict:
        self.env: dict = {}
        self.role = name
        self.warps = warps
        # Partitions are isolated from above: a captured value is rebuilt from kernel
        # arguments only (inline); integer captures are bound once at role entry.
        self.captures = dict(captures)
        body = []
        for arg, outer in captures:
            if arg in self.slice.needed and arg.type in K.INT_WIDTHS:
                e = self._inline(outer)["e"]
                body.append(self._stmt("let", None, var=self._var(arg), expr=e))
                self.env[arg] = {"k": "int", "e": K.var(self._var(arg), e["w"])}
        body += emit()
        if self.uses_clc:
            launched = K.cmp(
                "ne", K.load("__clc_launched", [K.pid(0)], 32), K.const(0, 32)
            )
            body = [
                self._stmt("let", None, var="__clc_k", expr=K.const(0, 32)),
                self._stmt("if", None, cond=launched, then=body, **{"else": []}),
            ]
        body = self._name_vars(body)
        return {"name": name, "warps": warps, "threads_per_issue": 1, "body": body}

    def _var(self, v: Value) -> str:
        """The KIR variable of SSA value `v`: a token that _name_vars replaces once the
        role is complete (var_names: the printed name, unless that would share a variable
        inexactly with another value of the same printed name)."""
        tok = self.var_tokens.get(v)
        if tok is None:
            tok = self.var_tokens[v] = var_names.token(len(self.var_values))
            self.var_values.append(v)
        return tok

    def _name_vars(self, body: list) -> list:
        printed = [v.name for v in self.var_values]
        lines = [v.owner.line for v in self.var_values]  # defining op or block header
        try:
            return var_names.name_role(body, printed, lines, self.param_names)
        except ValueError as e:
            raise KirError(f"internal: role {self.role}: {e}", kind="error") from e

    # -- statements ----------------------------------------------------------------------
    @staticmethod
    def _stmt(kind: str, op: Op | None, **fields) -> dict:
        s = {"op": kind, **fields}
        if op is not None and op.loc:
            s["loc"] = op.loc
        return s

    @staticmethod
    def _event(op: Op, ev: str, **fields) -> dict:
        """An event statement: the Event object inline (frontend/kir.py), loc required."""
        return {"op": "event", "ev": ev, **fields, "loc": op.loc}

    def _guard(self, op: Op, pred: Value | None, stmts: list) -> list:
        if pred is None:
            return stmts
        c = self._int(pred)["e"]
        if c["e"] == "const":
            return stmts if c["v"] & 1 else []
        return [self._stmt("if", op, cond=c, then=stmts, **{"else": []})]

    def _block(self, ops: list) -> list:
        out = []
        for op in ops:
            out += self._op(op)
        return self._with_work(ops, out)

    def _with_work(self, ops: list, stmts: list) -> list:
        """Insert the case's `work` event after the last definition of its fields.

        Emitted in every block that defines all declared fields (each exactly once);
        roles that never compute some field (e.g. an MMA role that needs no head index)
        get no work event.
        """
        if not self.work_fields:
            return stmts
        defs = {}
        for op in ops:
            for r in op.results:
                for field_, pyvar in self.work_fields.items():
                    if op.loc_name == pyvar and self._is_int(r):
                        defs.setdefault(field_, []).append((op, r))
        if set(defs) != set(self.work_fields):
            return stmts
        if any(len(d) != 1 for d in defs.values()):
            raise KirError(
                f"work fields {self.work_fields}: several integer definitions in one "
                f"block: {[(f, [o.where() for o, _ in d]) for f, d in defs.items()]}",
                kind="error",
            )
        anchor = ops[max(ops.index(d[0][0]) for d in defs.values())]
        fields = {f: self._int(d[0][1])["e"] for f, d in defs.items()}
        self.work_events += 1
        ev = self._event(anchor, "work", fields=fields)
        names = {self._var(r) for r in anchor.results}
        for i, s in enumerate(stmts):
            if s.get("op") == "let" and s.get("var") in names:
                return stmts[: i + 1] + [ev] + stmts[i + 1 :]
        raise KirError(
            f"cannot place the work event after {anchor.where()}", kind="error"
        )

    def _op(self, op: Op) -> list:
        try:
            return self._translate(op)
        except (KeyError, IndexError, AttributeError, ValueError, TypeError) as e:
            raise KirError(
                f"cannot translate {op.where()}: {type(e).__name__}: {e}", kind="error"
            ) from e

    def _translate(self, op: Op) -> list:
        n = op.name
        if n in ("scf.for", "scf.if", "scf.while"):
            return self._structured(op) if op in self.slice.live else []
        if n in (
            "scf.yield",
            "scf.condition",
            "ttg.warp_yield",
            "ttg.warp_return",
            "tt.return",
        ):
            return []
        if n in ("cf.cond_br", "cf.br"):
            raise KirError(
                f"unstructured control flow outside a kernel/partition body {op.where()}"
            )
        if n == "ttg.warp_specialize":
            raise KirError(f"nested warp_specialize {op.where()}")
        stmts = self._events(op) if op_table.has_effect(op) else []
        if n == "ttng.clc_query_cancel":
            return stmts
        for r in op.results:
            if r in self.slice.needed and self._is_int(r) and n != "arith.constant":
                s = self._build(op, r)
                if s["k"] != "int":
                    raise KirError(
                        f"internal: {op.where()} expected an integer", kind="error"
                    )
                expr = K.mark_addr(s["e"]) if "addr" in self.slice.needed[r] else s["e"]
                stmts.append(self._stmt("let", op, var=self._var(r), expr=expr))
                self.env[r] = {"k": "int", "e": K.var(self._var(r), expr["w"])}
        return stmts

    # -- structured control flow ---------------------------------------------------------
    def _structured(self, op: Op) -> list:
        need = self.slice.needed
        if op.name == "scf.for":
            if strip_strings(op.text).startswith("scf.for unsigned"):
                raise KirError(
                    f"scf.for with unsigned bound comparison (unsignedCmp) {op.where()}: "
                    "KIR `for` compares signed"
                )
            lb, ub, step = (self._int(v)["e"] for v in op.operands[:3])
            for e in (lb, ub, step):
                if e["w"] != 32:
                    raise KirError(f"non-i32 loop bounds {op.where()}")
            body_blk = op.regions[0]
            iv = body_blk.args[0]
            carried = [
                (a, init, k)
                for k, (a, init) in enumerate(zip(body_blk.args[1:], op.operands[3:]))
                if a in need
            ]
            self._scalar_ints(op, [a for a, _, _ in carried])
            pre = []
            for a, init, _ in carried:
                e = self._int(init)["e"]
                pre.append(self._stmt("let", op, var=self._var(a), expr=e))
                self.env[a] = {"k": "int", "e": K.var(self._var(a), e["w"])}
            self.env[iv] = {"k": "int", "e": K.var(self._var(iv), 32)}
            body = self._block(body_blk.ops)
            body += self._carry(
                op, terminator(body_blk), [(a, k) for a, _, k in carried]
            )
            stmts = pre + [
                self._stmt(
                    "for", op, var=self._var(iv), lb=lb, ub=ub, step=step, body=body
                )
            ]
            # Results get their own variables: a later sibling loop's carried args may
            # print with this loop's arg names (var_names).
            for r in op.results:
                if r in need:
                    arg = body_blk.args[r.index + 1]
                    e = K.var(self._var(arg), self._width(r))
                    stmts.append(self._stmt("let", op, var=self._var(r), expr=e))
                    self.env[r] = {"k": "int", "e": K.var(self._var(r), e["w"])}
            return stmts
        if op.name == "scf.if":
            cond = self._int(op.operands[0])["e"]
            # Results are assigned in both branches; a name first assigned inside a branch
            # is not readable after it, so each result is declared (as 0) before the if.
            self._scalar_ints(op, [r for r in op.results if r in need])
            pre = [
                self._stmt("let", op, var=self._var(r), expr=K.const(0, self._width(r)))
                for r in op.results
                if r in need
            ]
            branches = []
            for region in op.regions:
                stmts = self._block(region.ops)
                y = terminator(region)
                for r in op.results:
                    if r in need:
                        stmts.append(
                            self._stmt(
                                "let",
                                y,
                                var=self._var(r),
                                expr=self._int(y.operands[r.index])["e"],
                            )
                        )
                branches.append(stmts)
            if len(branches) == 1:
                branches.append([])
            for r in op.results:
                if r in need:
                    self.env[r] = {
                        "k": "int",
                        "e": K.var(self._var(r), self._width(r)),
                    }
            return pre + [
                self._stmt(
                    "if", op, cond=cond, then=branches[0], **{"else": branches[1]}
                )
            ]
        return self._while(op)

    def _scalar_ints(self, op: Op, values: list) -> None:
        """Values carried by a loop or yielded by an if must be scalar integers (KIR variables)."""
        for v in values:
            if K.is_ptr_type(self._type(v)):
                raise KirError(
                    f"pointer %{v.name} carried by {op.where()} (e.g. `ptrs += BLOCK` in a loop): "
                    "KIR carries integers only; compute the pointer from the loop index"
                )
            if not self._is_int(v):
                raise KirError(
                    f"%{v.name} of type {self._type(v)} carried by {op.where()}: KIR variables are "
                    "scalar i1/i32/i64 integers (for a tensor such as `offs += BLOCK` in a loop, "
                    "compute it from the loop index)"
                )

    def _carry(self, op: Op, yield_op: Op, carried: list) -> list:
        """Parallel assignment of loop-carried values at the end of an iteration."""
        exprs = [
            (self._var(a), self._int(yield_op.operands[k])["e"]) for a, k in carried
        ]
        stmts = [self._stmt("let", yield_op, var=f"{x}.next", expr=e) for x, e in exprs]
        stmts += [
            self._stmt("let", yield_op, var=x, expr=K.var(f"{x}.next", e["w"]))
            for x, e in exprs
        ]
        return stmts

    def _while(self, op: Op) -> list:
        need = self.slice.needed
        before, after = op.regions
        cond_op = terminator(before)
        carried = [(a, k) for k, a in enumerate(before.args) if a in need]
        self._scalar_ints(
            op, [a for a, _ in carried] + [b for b in after.args if b in need]
        )
        pre = []
        for a, k in carried:
            e = self._int(op.operands[k])["e"]
            pre.append(self._stmt("let", op, var=self._var(a), expr=e))
            self.env[a] = {"k": "int", "e": K.var(self._var(a), e["w"])}
        # The before region runs before every test, so it is emitted before the loop and
        # again at the end of each iteration.
        before_stmts = self._block(before.ops)
        cond = self._int(cond_op.operands[0])["e"]
        # The after args are assigned in parallel (through `.in` temporaries): they print
        # with the before args' names (and usually share their variables, var_names), and
        # scf.condition may forward them permuted.
        fwd = [
            (b, self._int(cond_op.operands[b.index + 1])["e"])
            for b in after.args
            if b in need
        ]
        body = [
            self._stmt("let", cond_op, var=f"{self._var(b)}.in", expr=e) for b, e in fwd
        ]
        for b, e in fwd:
            tmp = K.var(f"{self._var(b)}.in", e["w"])
            body.append(self._stmt("let", cond_op, var=self._var(b), expr=tmp))
            self.env[b] = {"k": "int", "e": K.var(self._var(b), e["w"])}
        body += self._block(after.ops)
        body += self._carry(op, terminator(after), carried)
        body += self._block(before.ops)
        post = []
        for r in op.results:
            if r in need:
                e = self._int(cond_op.operands[r.index + 1])["e"]
                post.append(self._stmt("let", op, var=self._var(r), expr=e))
                self.env[r] = {"k": "int", "e": K.var(self._var(r), e["w"])}
        loop = self._stmt("while", op, cond=cond, body=body, max_iters=WHILE_FUEL)
        return pre + before_stmts + [loop] + post

    # -- events --------------------------------------------------------------------------
    def _events(self, op: Op) -> list:
        n = op.name
        try:
            if n == "ttng.init_barrier":
                b = op_table.barrier_op(op)
                bar = self._bar(b["bar"], op)
                slot = self.barriers.setdefault(
                    bar["name"], {"count": b["count"], "num": bar["num"]}
                )
                if slot["count"] != b["count"]:
                    raise KirError(
                        f"barrier {bar['name']} slots initialized with different counts {op.where()}"
                    )
                return [
                    self._event(
                        op,
                        "bar_init",
                        bar=bar["name"],
                        idx=bar["idx"],
                        count=K.const(b["count"], 32),
                    )
                ]
            if n == "ttng.arrive_barrier":
                b = op_table.barrier_op(op)
                attrs = b["attrs"]
                if "ctaMask" in attrs:
                    raise KirError(
                        f"cross-CTA (ctaMask) arrive is not in KIR v1: {op.where()}"
                    )
                n_arr = b["count"] * (self.warps * 32 if "perThread" in attrs else 1)
                bar = self._bar(b["bar"], op)
                ev = self._event(
                    op,
                    "arrive",
                    bar=bar["name"],
                    idx=bar["idx"],
                    n=n_arr,
                    per_warp=False,
                )
                return self._guard(op, b["pred"], [ev])
            if n == "ttng.barrier_expect":
                b = op_table.barrier_op(op)
                bar = self._bar(b["bar"], op)
                evs = [
                    self._event(
                        op,
                        "expect_tx",
                        bar=bar["name"],
                        idx=bar["idx"],
                        bytes=K.const(b["bytes"], 32),
                    ),
                    self._event(
                        op,
                        "arrive",
                        bar=bar["name"],
                        idx=bar["idx"],
                        n=1,
                        per_warp=False,
                    ),
                ]
                return self._guard(op, b["pred"], evs)
            if n == "ttng.wait_barrier":
                b = op_table.barrier_op(op)
                bar = self._bar(b["bar"], op)
                ev = self._event(
                    op,
                    "wait",
                    bar=bar["name"],
                    idx=bar["idx"],
                    parity=self._int(b["phase"])["e"],
                )
                return self._guard(op, b["pred"], [ev])
            if n in ("ttng.tc_gen5_mma", "ttng.tc_gen5_mma_scaled"):
                attrs = op_table.attr_dict(op)
                if "two_ctas" in attrs or "multicast" in attrs:
                    raise KirError(
                        f"2-CTA / multicast MMA completion is not in KIR v1: {op.where()}"
                    )
                pred, bars = op_table.mma_barriers(op)
                out = []
                for bv, bp in bars:
                    bar = self._bar(bv, op)
                    ev = self._event(
                        op, "commit_arrive", bar=bar["name"], idx=bar["idx"]
                    )
                    out += self._guard(op, bp, [ev])
                return self._guard(op, pred, out)
            if n == "ttng.tc_gen5_commit":
                b = op_table.barrier_op(op)
                bar = self._bar(b["bar"], op)
                return self._guard(
                    op,
                    b["pred"],
                    [self._event(op, "commit_arrive", bar=bar["name"], idx=bar["idx"])],
                )
            if n in op_table.TMA_OPS:
                t = op_table.tma_op(op)
                d = self._sym(t["desc"])
                if d["k"] != "desc":
                    raise KirError(
                        f"{op.where()}: %{t['desc'].name} is not a TMA descriptor"
                    )
                block = self._tma_block(op, d["dev"])
                coords = [K.mark_addr(self._int(c)["e"]) for c in t["coords"]]
                if n == "ttng.async_tma_copy_global_to_local":
                    bar = self._bar(t["bar"], op)
                    ev = self._event(
                        op,
                        "tma_load",
                        desc=self._load_desc(op, d, block),
                        coords=coords,
                        bar=bar["name"],
                        idx=bar["idx"],
                    )
                    return self._guard(op, t["pred"], [ev])
                if d["dev"] is not None:
                    return [self._clipped_store(op, d["dev"], block, coords)]
                self.tensors.setdefault(
                    d["name"], {"name": d["name"], "kind": "desc"}
                )  # build() completes it
                self.written.add(d["name"])
                kind = (
                    "tma_store"
                    if n == "ttng.async_tma_copy_local_to_global"
                    else "tma_reduce"
                )
                return [self._event(op, kind, desc=d["name"], coords=coords)]
            if n in ("tt.load", "tt.store", "tt.atomic_rmw", "tt.atomic_cas"):
                return self._mem_event(op)
            if n == "ttng.async_clc_try_cancel":
                # The 16-byte response lands through the async proxy and completes its
                # transaction bytes on the barrier: a tma_load of the constant 16-byte
                # descriptor __clc_response (what the response says comes from the
                # schedule, see _clc_query).
                self._clc_check(op)
                bar = self._bar(op.operands[0], op)
                return [
                    self._event(
                        op,
                        "tma_load",
                        desc="__clc_response",
                        coords=[K.const(0, 32)],
                        bar=bar["name"],
                        idx=bar["idx"],
                    )
                ]
            if n == "ttng.clc_query_cancel":
                return self._clc_query(op)
            if n == "ttng.tensormap_create":
                return self._tensormap(op)
            if n == "tt.assert":
                c = self._sym(op.operands[0])
                if c["k"] != "int":
                    raise KirError(f"tensor-valued device assert {op.where()}")
                m = re.search(r'"((?:[^"\\]|\\.)*)"', op.text)
                return [
                    self._stmt("assert", op, cond=c["e"], msg=m.group(1) if m else "")
                ]
        except OpError as e:
            raise KirError(str(e)) from e
        raise KirError(f"internal: no event rule for {op.where()}", kind="error")

    def _mem_event(self, op: Op) -> list:
        m = op_table.mem_op(op)
        p = self._sym(m["ptr"])
        if p["k"] != "ptr":
            raise KirError(
                f"pointer of {op.where()} does not derive from a kernel pointer argument"
            )
        offs = self._offsets(p)
        mask = None
        if m["mask"] is not None:
            mk = self._sym(m["mask"])
            mask = mk["t"] if mk["k"] == "tensor" else K.t_splat(mk["e"], offs["shape"])
        kind = {"tt.load": "gload", "tt.store": "gstore"}.get(op.name, "gatomic")
        if kind != "gload":
            self.written.add(p["tensor"])
        return [self._event(op, kind, tensor=p["tensor"], offsets=offs, mask=mask)]

    @staticmethod
    def _scalar_offset(p: dict) -> dict:
        """Element offset of a scalar pointer: the sum of its sign-extended terms (i64)."""
        off = K.const(0, 64)
        for t in p["terms"]:
            e = K.ext(t, 64, True)
            off = e if off == K.const(0, 64) else K.bin_("add", off, e, 64, True)
        return off

    def _offsets(self, p: dict) -> dict:
        """Element offsets TExpr of a (tensor of) pointer(s) for a global access event.

        A single tensor offset over the base argument stays in its own width: offsets are
        read as signed integers, which is the sign extension addptr applies, and i32
        address arithmetic keeps its overflow checks. Otherwise the terms are summed in
        i64, extending i32 tensor terms elementwise (TExpr `ext`).
        """
        scalars = [t for t in p["terms"] if not K.is_texpr(t)]
        tensors = [t for t in p["terms"] if K.is_texpr(t)]
        shape = p["shape"] or [1]
        if len(tensors) == 1 and all(K.is_const_zero(t) for t in scalars):
            return tensors[0]
        off = K.t_splat(self._scalar_offset({"terms": scalars}), shape)
        for t in tensors:
            off = K.t_bin("add", off, K.t_ext(t, 64, True), 64, True)
        return off

    def _tensormap(self, op: Op) -> list:
        """A TMA descriptor created in the kernel (`tl.make_tensor_descriptor`).

        Recorded under the scratch buffer it is written to: base tensor, extents, element
        strides and tensormap box. Extents that are host-side expressions (params and
        constants) are used inline; runtime extents (e.g. a segment end loaded from
        metadata) are bound by `let`s here. Loads through it are `tma_load`s of a `desc`
        tensor (host-side extents only); stores and reduces are global accesses of the
        base tensor with the TMA footprint (_clipped_store).
        """
        t = op_table.tensormap_op(op)
        if "interleave_layout = 0" not in t["attrs"]:
            raise KirError(
                f"interleaved tensormap is not in the op table: {op.where()}"
            )
        for v in t["estride"]:
            if self._int(v)["e"] != K.const(1, 32):
                raise KirError(f"tensormap element strides must be 1: {op.where()}")
        g = self._sym(t["global"])
        if g["k"] != "ptr" or g["terms"]:
            raise KirError(
                f"tensormap global address must be a kernel pointer argument: {op.where()}"
            )
        scratch = t["desc_ptr"].owner
        if not isinstance(scratch, Op) or scratch.name != "ttg.global_scratch_alloc":
            raise KirError(
                f"tensormap target is not a global_scratch_alloc: {op.where()}"
            )
        elem = self.tensors[g["tensor"]]["elem_bytes"]
        m = re.search(r"elem_type = (\d+)", t["attrs"])
        etype = int(m.group(1)) if m else None
        if etype not in TMA_ELEM_BYTES:
            raise KirError(
                f"tensormap elem_type {etype} (packed sub-byte data) is not in the op table: {op.where()}"
            )
        if TMA_ELEM_BYTES[etype] != elem:
            raise KirError(
                f"tensormap elem_type {etype} has {TMA_ELEM_BYTES[etype]}-byte elements but "
                f"%{g['tensor']} has {elem}-byte elements: {op.where()}"
            )
        box = [self._int(v)["e"] for v in t["box"]]
        if any(b["e"] != "const" for b in box):
            raise KirError(f"non-constant TMA box {op.where()}")
        name = t["desc_ptr"].name
        prev = self.device_descs.get(id(scratch))
        if prev is not None and prev["op"] is not op:
            raise KirError(
                f"{op.where()} writes a second TMA descriptor into %{name} (first at "
                f"{prev['op'].where()}): which one a use reads depends on the execution order"
            )
        # tensormap operands are innermost-first; KIR descriptors are outermost-first. Its
        # strides are in bytes for every dim but the innermost (element stride 1).
        rec = {
            "name": name,
            "op": op,
            "base": g["tensor"],
            "elem_bytes": elem,
            "role": self.role,
            "box": [b["v"] for b in reversed(box)],
        }
        self.device_descs[id(scratch)] = rec
        dims = [self._try_inline(v) for v in reversed(t["gdim"])]
        strides = [self._try_inline(v) for v in reversed(t["gstride"])]
        rec["runtime"] = not all(
            e is not None and self._host_side(e) for e in dims + strides
        )
        if not rec["runtime"]:
            rec["shape"] = dims
            # Not runtime: every dim and stride inlined, so no entry is None.
            rec["strides"] = [
                self._elem_stride(e, elem) for e in strides if e is not None
            ] + [K.const(1, 64)]
            return []
        stmts, rec["shape"], rec["strides"] = [], [], []
        x = self._var(t["desc_ptr"])  # the variables of the descriptor's extents
        for i, v in enumerate(reversed(t["gdim"])):
            e = self._int(v)["e"]
            stmts.append(self._stmt("let", op, var=f"{x}.shape.{i}", expr=e))
            rec["shape"].append(K.var(f"{x}.shape.{i}", e["w"]))
        for i, v in enumerate(reversed(t["gstride"])):
            stmts.append(
                self._stmt(
                    "let",
                    op,
                    var=f"{x}.stride.{i}",
                    expr=self._elem_stride(self._int(v)["e"], elem),
                )
            )
            rec["strides"].append(K.var(f"{x}.stride.{i}", 64))
        rec["strides"].append(K.const(1, 64))
        return stmts

    @staticmethod
    def _elem_stride(byte_stride: dict, elem: int) -> dict:
        return K.bin_("sdiv", K.ext(byte_stride, 64, True), K.const(elem, 64), 64)

    def _tma_block(self, op: Op, dev: dict | None) -> list:
        """The block a TMA op moves: the block shape of its `!tt.tensordesc` type.

        The lowering (LoadStoreOpToLLVM.cpp) cuts the shared-memory tile into messages of
        K.tma_message_box(tile) and the hardware moves one tensormap box per message: the
        host's (getTMABlockShape of the descriptor type) or the in-kernel tensormap's.
        Together they move exactly the block iff the tile is the block (leading unit dims
        may be dropped), both are the same NVMMA layout (not fp4Padded), and the message
        box divides the block and equals the tensormap box. Anything else is refused.
        """
        sec = K.type_section(op.text)
        desc = K.tensordesc_type(split_top(sec)[0])
        smem = K.memdesc_type((K.types_after(sec, " -> ") or split_top(sec))[-1])
        if desc is None or smem is None or not desc[2] or not smem[2]:
            raise KirError(
                f"cannot read the descriptor and shared-memory types of {op.where()}"
            )
        (block, elem, denc), (tile, _, senc) = desc, smem
        lead = len(block) - len(tile)
        if lead < 0 or block[lead:] != tile or any(b != 1 for b in block[:lead]):
            raise KirError(
                f"{op.where()}: shared-memory tile {tile} is not the descriptor block {block}"
            )
        dp, sp = (K.nvmma_params(self.m.resolve(e[0])) for e in (denc, senc))
        if dp is None or sp is None:
            raise KirError(
                f"{op.where()}: TMA with a non-NVMMA shared encoding is not in the op table"
            )
        if "true" in (dp.get("fp4Padded"), sp.get("fp4Padded")):
            raise KirError(
                f"{op.where()}: fp4Padded TMA (the lowering doubles the innermost "
                "coordinate) is not in the op table"
            )
        if any(
            dp.get(k) != sp.get(k)
            for k in ("swizzlingByteWidth", "transposed", "elementBitWidth")
        ):
            raise KirError(
                f"{op.where()}: descriptor encoding {dp} differs from the shared-memory encoding {sp}"
            )
        if dev is not None and K.elem_bits(elem) != 8 * dev["elem_bytes"]:
            raise KirError(
                f"{op.where()}: descriptor element type {elem} differs from %{dev['base']}'s elements"
            )
        msg = [1] * lead + K.tma_message_box(tile, sp)
        hw = dev["box"] if dev is not None else K.tma_message_box(block, dp)
        if hw != msg or any(b % m for b, m in zip(block, msg)):
            raise KirError(
                f"{op.where()}: tensormap box {hw} (lowering messages {msg}) does not tile "
                f"the descriptor block {block}"
            )
        return block

    def _load_desc(self, op: Op, d: dict, block: list) -> str:
        """The KIR `desc` tensor a TMA load reads (host descriptors are completed in build())."""
        name, dev = d["name"], d["dev"]
        if dev is None:
            self.tensors.setdefault(name, {"name": name, "kind": "desc"})
            return name
        if dev["runtime"]:
            raise KirError(
                f"TMA load through a descriptor created in the kernel with runtime extents "
                f"is not in KIR v1: {op.where()}"
            )
        self._claim("descriptor", name, dev["op"])
        shape = [
            K.ext(e, 64, False) for e in dev["shape"]
        ]  # unsigned extents, as in _clipped_store
        t = self.tensors.setdefault(
            name,
            {
                "name": name,
                "kind": "desc",
                "elem_bytes": dev["elem_bytes"],
                "shape": shape,
                "strides": dev["strides"],
                "box": block,
            },
        )
        self.desc_bases[name] = dev["base"]
        if t["box"] != block:
            raise KirError(
                f"{op.where()}: descriptor %{name} is used with blocks {t['box']} and {block}"
            )
        return name

    def _try_inline(self, v: Value) -> dict | None:
        """`v` as an expression over kernel arguments, or None if it depends on the role."""
        try:
            s = self._inline(v)
        except KirError:
            return None
        return s["e"] if s["k"] == "int" else None

    def _host_side(self, e: dict) -> bool:
        """True if `e` only uses constants and kernel parameters."""
        if e["e"] == "const":
            return True
        if e["e"] == "var":
            return e["name"] in self.param_names
        if e["e"] in ("pid", "nprog", "load"):
            return False
        return all(self._host_side(e[k]) for k in ("a", "b", "c") if k in e)

    def _clipped_store(self, op: Op, d: dict, box: list, coords: list) -> dict:
        """A TMA store/reduce through an in-kernel descriptor as a global access of its base.

        Element `i` of the block lands at row-major coordinate coords + i of the base tensor
        iff 0 <= coords + i < shape in every dim (TMA drops the rest); its element offset
        is sum((coords + i) * strides). Coordinates are signed i32, extents unsigned (the
        tensormap global_dim is a b32 TMA reads as unsigned: -64 is 2^32 - 64, not empty);
        offsets are i64.
        """
        if d["runtime"] and d["role"] != self.role:
            raise KirError(
                f"{op.where()}: descriptor %{d['name']} with runtime extents is created in role "
                f"{d['role']} and used in role {self.role}"
            )
        rank = len(box)
        offsets = mask = None
        for dim in range(rank):
            idx: dict[str, Any] = K.t_bin(
                "add",
                K.t_splat(K.ext(coords[dim], 64, True), [box[dim]]),
                {**K.t_range(0, box[dim]), "w": 64},
                64,
            )
            for axis in range(rank):  # place along `dim`, broadcast over the other dims
                if axis != dim:
                    shape = idx["shape"][:axis] + [1] + idx["shape"][axis:]
                    idx = {
                        "t": "expand",
                        "shape": shape,
                        "a": idx,
                        "axis": axis,
                        "w": 64,
                    }
            for axis in range(rank):
                if axis != dim:
                    shape = list(idx["shape"])
                    shape[axis] = box[axis]
                    idx = {
                        "t": "bcast",
                        "shape": shape,
                        "a": idx,
                        "axis": axis,
                        "w": 64,
                    }
            term = K.t_bin("mul", idx, K.t_splat(d["strides"][dim], box), 64, True)
            offsets = (
                term if offsets is None else K.t_bin("add", offsets, term, 64, True)
            )
            extent = K.t_splat(K.ext(d["shape"][dim], 64, False), box)
            inside = K.t_bin(
                "and",
                K.t_cmp("sge", idx, K.t_full(0, box, 64)),
                K.t_cmp("slt", idx, extent),
                1,
            )
            mask = inside if mask is None else K.t_bin("and", mask, inside, 1)
        self.written.add(d["base"])
        kind = (
            "gstore" if op.name == "ttng.async_tma_copy_local_to_global" else "gatomic"
        )
        return self._event(op, kind, tensor=d["base"], offsets=offsets, mask=mask)

    def _clc_check(self, op: Op) -> None:
        if self.cluster != [1, 1, 1]:
            raise KirError(
                f"CLC with clusters of {self.cluster} CTAs is not in KIR v1: {op.where()}"
            )
        self.uses_clc = True

    def _clc_query(self, op: Op) -> list:
        self._clc_check(op)
        x = K.load("__clc_schedule", [K.pid(0), K.var("__clc_k", 32)], 32)
        stmts = []
        for r in op.results:
            if r in self.slice.needed:
                e = (
                    x
                    if r.index == 0
                    else K.select(
                        K.cmp("eq", x, K.const(-1, 32)), K.const(-1, 32), K.const(0, 32)
                    )
                )
                stmts.append(self._stmt("let", op, var=self._var(r), expr=e))
                self.env[r] = {"k": "int", "e": K.var(self._var(r), 32)}
        stmts.append(
            self._stmt(
                "let",
                op,
                var="__clc_k",
                expr=K.bin_("add", K.var("__clc_k", 32), K.const(1, 32), 32),
            )
        )
        return stmts

    # -- values --------------------------------------------------------------------------
    def _is_int(self, v: Value) -> bool:
        t = self._type(v)
        return t in K.INT_WIDTHS

    def _width(self, v: Value) -> int:
        t = self._type(v)
        if t not in K.INT_WIDTHS:
            shape_elem = K.tensor_type(t)
            if shape_elem and shape_elem[1] in K.INT_WIDTHS:
                return K.INT_WIDTHS[shape_elem[1]]
            raise KirError(f"%{v.name} has non-integer type {t!r}")
        return K.INT_WIDTHS[t]

    def _type(self, v: Value) -> str:
        if v.type:
            return v.type
        op = v.owner
        if isinstance(op, Block):
            return v.type
        v.type = result_type(op, v.index)
        return v.type

    def _int(self, v: Value) -> dict:
        s = self._sym(v)
        if s["k"] != "int":
            raise KirError(f"%{v.name} ({s['k']}) used where an integer is required")
        return s

    def _inline(self, v: Value) -> dict:
        """`v` rebuilt from its definitions down to kernel arguments (no role variables)."""
        saved, self.env = self.env, {}
        try:
            return self._sym(v, inline=True)
        finally:
            self.env = saved

    def _sym(self, v: Value, inline: bool = False) -> dict:
        if v in self.env:
            return self.env[v]
        owner = v.owner
        if v in self.captures:
            s = self._inline(self.captures[v])
        elif isinstance(owner, Block):
            if owner is not self.body:
                raise KirError(f"block argument %{v.name} used before it is bound")
            s = self._kernel_arg(v)
        else:
            s = self._build(owner, v, inline)
            if s["k"] == "int" and s["e"]["e"] != "const" and not inline:
                # Non-constant integers are let-bound where they are defined (_op).
                raise KirError(
                    f"internal: %{v.name} used before its definition {owner.where()}"
                )
        self.env[v] = s
        return s

    def _kernel_arg(self, v: Value) -> dict:
        t = v.type
        if t in K.INT_WIDTHS:
            return {"k": "int", "e": K.var(v.name, K.INT_WIDTHS[t])}
        pointee = K.ptr_pointee(t)
        if pointee is not None:
            self._register_ptr(v.name, pointee)
            return {"k": "ptr", "tensor": v.name, "terms": [], "shape": []}
        if K.tensordesc_type(t) is not None:
            return {"k": "desc", "name": v.name, "dev": None}
        raise KirError(f"kernel argument %{v.name} of type {t} on the kept slice")

    def _register_ptr(self, name: str, pointee: str | None) -> None:
        if name in self.tensors:
            return
        elem = K.elem_bytes(pointee) if pointee is not None else None
        if elem is None:
            raise KirError(
                f"pointer argument %{name} has elements of type {pointee} (not whole bytes)"
            )
        self.tensors[name] = {"name": name, "kind": "global", "elem_bytes": elem}

    def _claim(self, kind: str, name: str, op: Op) -> str:
        """`name`, the SSA name of the value `op` defines (a descriptor: writes), as a
        kernel-wide KIR `kind` name. Sibling regions may print one name for two values
        (mlir_text.py), which KIR would merge: refused."""
        first = self.claimed.setdefault((kind, name), op)
        if first is not op:
            raise KirError(
                f"{op.where()}: %{name} also names the {kind} of {first.where()} "
                f"(sibling regions reuse SSA names; KIR {kind} names are kernel-wide)"
            )
        return name

    def _bar(self, v: Value, op: Op) -> dict:
        s = self._sym(v)
        if s["k"] == "barray":
            if s["num"] != 1:
                raise KirError(
                    f"barrier array %{v.name} used without an index {op.where()}"
                )
            return {"name": s["name"], "idx": K.const(0, 32), "num": 1}
        if s["k"] != "bar":
            raise KirError(
                f"{op.where()}: %{v.name} is not a local mbarrier ({s['k']})"
            )
        return s

    def _build(self, op: Op, v: Value, inline: bool = False) -> dict:
        n = op.name

        def sym(x):
            return self._sym(x, inline)

        addr = v in self.slice.needed and "addr" in self.slice.needed[v]
        if n == "arith.constant":
            return self._constant(op)
        if n in op_table.ARITH_BIN or n == "arith.cmpi":
            a, b = (sym(x) for x in op.operands[-2:])
            if n == "arith.cmpi":
                pred = strip_strings(op.text).split()[1].rstrip(",")
                if pred not in op_table.CMP_PREDS:
                    raise KirError(f"unknown cmpi predicate {pred} {op.where()}")
                return self._lift(
                    a,
                    b,
                    lambda x, y: K.cmp(pred, x, y),
                    lambda x, y: K.t_cmp(pred, x, y),
                )
            o = op_table.ARITH_BIN[n]
            w = self._width(v)
            return self._lift(
                a,
                b,
                lambda x, y: K.bin_(o, x, y, w, addr),
                lambda x, y: K.t_bin(o, x, y, w, addr),
            )
        if n == "arith.select":
            c, a, b = (sym(x) for x in op.operands)
            if c["k"] == "int" and a["k"] == "int":
                return {"k": "int", "e": K.select(c["e"], a["e"], b["e"])}
            ta, tb = self._as_t(a), self._as_t(b)
            tc = c["t"] if c["k"] == "tensor" else K.t_splat(c["e"], ta["shape"])
            return {"k": "tensor", "t": K.t_select(tc, ta, tb)}
        if n in ("arith.extsi", "arith.extui", "arith.trunci", "arith.index_cast"):
            a = sym(op.operands[0])
            w = self._width(v)
            signed = n != "arith.extui"
            if a["k"] == "int":
                e = (
                    K.trunc(a["e"], w, addr)
                    if w < a["e"]["w"]
                    else K.ext(a["e"], w, signed)
                )
                return {"k": "int", "e": e}
            t = a["t"]
            return {
                "k": "tensor",
                "t": K.t_trunc(t, w, addr) if w < t["w"] else K.t_ext(t, w, signed),
            }
        if n == "math.absi":
            a = sym(op.operands[0])
            if a["k"] != "int":
                raise KirError(f"tensor math.absi on the kept slice {op.where()}")
            e, w = a["e"], a["e"]["w"]
            neg = K.cmp("slt", e, K.const(0, w))
            return {
                "k": "int",
                "e": K.select(neg, K.bin_("sub", K.const(0, w), e, w), e),
            }
        if n in ("tt.get_program_id", "tt.get_num_programs"):
            axis = "xyz".index(strip_strings(op.text).split()[1])
            return {
                "k": "int",
                "e": (K.pid if n == "tt.get_program_id" else K.nprog)(axis),
            }
        if n == "tt.make_range":
            m = re.search(r"end = (\d+) : i32, start = (\d+) : i32", op.text)
            if not m:
                raise KirError(f"cannot read the range of {op.where()}")
            return {"k": "tensor", "t": K.t_range(int(m.group(2)), int(m.group(1)))}
        if n in ("tt.splat", "tt.broadcast", "tt.expand_dims", "ttg.convert_layout"):
            return self._shape_op(op, v, sym(op.operands[0]))
        if n == "tt.addptr":
            # Each addptr adds its own sign-extended offset in 64-bit address arithmetic;
            # the terms are kept separate (in their own width) until an event uses them.
            p, off = sym(op.operands[0]), sym(op.operands[1])
            if p["k"] != "ptr" or off["k"] not in ("int", "tensor"):
                raise KirError(f"tt.addptr on a non-argument pointer {op.where()}")
            term = off["e"] if off["k"] == "int" else off["t"]
            return {**p, "terms": p["terms"] + [term]}
        if n == "tt.load":
            return self._metadata_load(op, v, sym)
        if n == "ttg.local_alloc":
            md = K.memdesc_type(self._type(v))
            if not md or md[1] != "i64" or len(md[0]) != 1:
                raise KirError(f"{op.where()} is not an mbarrier array")
            return {
                "k": "barray",
                "name": self._claim("barrier", v.name, op),
                "num": md[0][0],
            }
        if n == "ttg.memdesc_index":
            src = sym(op.operands[0])
            if src["k"] != "barray":
                raise KirError(
                    f"memdesc_index of a non-barrier buffer on the kept slice {op.where()}"
                )
            idx = sym(op.operands[1])
            return {"k": "bar", "name": src["name"], "idx": idx["e"], "num": src["num"]}
        if n == "ttng.map_to_remote_buffer":
            raise KirError(
                f"remote (cluster peer) shared-memory barrier is not in KIR v1: {op.where()}"
            )
        if n == "nvg.cluster_id":
            if self.cluster != [1, 1, 1]:
                raise KirError(
                    f"cluster CTA rank with cluster {self.cluster} is not in KIR v1: {op.where()}"
                )
            return {"k": "int", "e": K.const(0, 32)}
        if n == "ttg.global_scratch_alloc":
            return {"k": "scratch", "op": op}
        if n == "ttng.reinterpret_tensor_descriptor":
            rec = self.device_descs.get(id(op.operands[0].owner))
            if rec is None:
                raise KirError(
                    f"{op.where()}: descriptor memory not written by tensormap_create first"
                )
            return {"k": "desc", "name": rec["name"], "dev": rec}
        raise KirError(f"no value rule for {op.where()}")

    def _constant(self, op: Op) -> dict:
        text = strip_strings(op.text)
        body = text[len("arith.constant") :].strip()
        if body in ("true", "false"):
            return {"k": "int", "e": K.const(1 if body == "true" else 0, 1)}
        ty = K.type_section(op.text)
        m = re.match(r"^dense<(-?\d+|true|false)>", body)
        if m:
            shape, elem = K.elem_and_shape(ty)
            if elem not in K.INT_WIDTHS:
                raise KirError(
                    f"non-integer dense constant on the kept slice {op.where()}"
                )
            val = {"true": 1, "false": 0}.get(m.group(1))
            return {
                "k": "tensor",
                "t": K.t_full(
                    int(m.group(1)) if val is None else val, shape, K.INT_WIDTHS[elem]
                ),
            }
        m = re.match(r"^(-?\d+) : (i\d+)$", body)
        if not m or m.group(2) not in K.INT_WIDTHS:
            raise KirError(f"non-integer constant on the kept slice {op.where()}")
        return {"k": "int", "e": K.const(int(m.group(1)), K.INT_WIDTHS[m.group(2)])}

    @staticmethod
    def _as_t(s: dict, shape=None) -> dict:
        if s["k"] == "tensor":
            return s["t"]
        if s["k"] == "int":
            return K.t_splat(s["e"], shape or [])
        raise KirError(f"expected an integer tensor, got {s['k']}")

    def _lift(self, a: dict, b: dict, scalar, tensor) -> dict:
        if a["k"] == "int" and b["k"] == "int":
            return {"k": "int", "e": scalar(a["e"], b["e"])}
        if a["k"] not in ("int", "tensor") or b["k"] not in ("int", "tensor"):
            raise KirError(f"integer op on {a['k']}/{b['k']} values")
        shape = (a if a["k"] == "tensor" else b)["t"]["shape"]
        return {"k": "tensor", "t": tensor(self._as_t(a, shape), self._as_t(b, shape))}

    def _shape_op(self, op: Op, v: Value, a: dict) -> dict:
        n = op.name
        out_shape, _ = K.elem_and_shape(self._type(v))
        if a["k"] == "ptr":
            terms = [
                self._reshape_t(op, t, out_shape) if K.is_texpr(t) else t
                for t in a["terms"]
            ]
            return {**a, "terms": terms, "shape": out_shape}
        if a["k"] == "int":
            if n != "tt.splat":
                raise KirError(f"{op.where()} on a scalar")
            return {"k": "tensor", "t": K.t_splat(a["e"], out_shape)}
        if a["k"] != "tensor":
            raise KirError(f"{op.where()} on a {a['k']} value")
        return {"k": "tensor", "t": self._reshape_t(op, a["t"], out_shape)}

    @staticmethod
    def _reshape_t(op: Op, t: dict, out_shape: list) -> dict:
        n = op.name
        if n == "ttg.convert_layout":
            return t
        if n == "tt.expand_dims":
            m = re.search(r"axis = (\d+)", op.text)
            if not m:
                raise KirError(f"cannot read the axis of {op.where()}")
            return {
                "t": "expand",
                "shape": out_shape,
                "a": t,
                "axis": int(m.group(1)),
                "w": t["w"],
            }
        if n == "tt.broadcast":
            cur: dict[str, Any] = t
            for axis, (src, dst) in enumerate(zip(t["shape"], out_shape)):
                if src != dst:
                    if src != 1:
                        raise KirError(f"invalid broadcast {op.where()}")
                    shape = list(cur["shape"])
                    shape[axis] = dst
                    cur = {
                        "t": "bcast",
                        "shape": shape,
                        "a": cur,
                        "axis": axis,
                        "w": t["w"],
                    }
            return cur
        raise KirError(f"no shape rule for {op.where()}")

    def _metadata_load(self, op: Op, v: Value, sym) -> dict:
        m = op_table.mem_op(op)
        p = sym(m["ptr"])
        if p["k"] != "ptr" or p["shape"]:
            raise KirError(
                f"tensor-valued load on the kept slice (data-dependent addresses or "
                f"control from a tensor of loaded values) {op.where()}"
            )
        w = self._width(v)
        self.metadata.add(p["tensor"])
        index = self._scalar_offset(p)
        if m["mask"] is None:
            return {"k": "int", "e": K.load(p["tensor"], [index], w)}
        # Lanes the mask disables read nothing: their index is replaced by 0, so the load
        # is total (an out-of-range index under a false mask is not an evaluation error).
        mask = sym(m["mask"])["e"]
        other = sym(m["other"])["e"] if m["other"] is not None else K.const(0, w)
        e = K.load(p["tensor"], [K.select(mask, index, K.const(0, 64))], w)
        return {"k": "int", "e": K.select(mask, e, other)}

    # -- slicing roots for declared work-item fields -------------------------------------
    def _work_roots(self) -> list:
        roots = []
        if not self.work_fields:
            return roots
        for op in walk(self.body):
            for r in op.results:
                if (
                    op.loc_name in self.work_fields.values()
                    and result_type(op, r.index) in K.INT_WIDTHS
                ):
                    roots.append((r, f"work field `{op.loc_name}` at {op.where()}"))
        return roots


def result_type(op: Op, k: int) -> str:
    """Printed result type of an op result (custom forms of the op table's value ops)."""
    sec = K.type_section(op.text)
    n = op.name
    if n == "arith.constant":
        return sec or "i1"
    if n == "arith.cmpi":
        shape, _ = K.elem_and_shape(sec)
        return f"tensor<{'x'.join(map(str, shape))}xi1>" if shape else "i1"
    if n == "arith.select":
        return split_top(sec)[-1]
    if n in (
        "arith.extsi",
        "arith.extui",
        "arith.trunci",
        "arith.index_cast",
        "arith.fptosi",
        "arith.sitofp",
        "arith.truncf",
        "arith.extf",
        "arith.bitcast",
    ):
        return K.types_after(sec, " to ")[0]
    if n == "tt.addptr":
        return split_top(sec)[0]
    if n == "tt.load":
        shape, ptr = K.elem_and_shape(sec)
        pointee = (
            K.ptr_pointee(ptr) or ""
        )  # "" (unknown, as below) if ptr is not a !tt.ptr type
        return f"tensor<{'x'.join(map(str, shape))}x{pointee}>" if shape else pointee
    if n in (
        "tt.get_program_id",
        "tt.get_num_programs",
        "nvg.cluster_id",
        "ttng.clc_query_cancel",
    ):
        return "i32"
    arrow = K.types_after(sec, " -> ")
    if arrow:
        return arrow[k] if k < len(arrow) else ""
    types = split_top(sec) if sec else []
    return types[k] if k < len(types) else (types[0] if types else "")


# -- KIR document ---------------------------------------------------------------------------
def build(ttgir: str, dump: dict, key: str, case: dict) -> dict:
    check_required_cluster(dump, key)
    check_compile(dump, key)
    check_ttgir_runs(dump, key)
    module = parse(
        ttgir,
        dump["src_root"],
        generated={f: n for n, f in generated_names(dump, key).items()},
    )
    target = dump["target"]
    m = re.search(r'ttg\.target = "cuda:(\d+)"', module.attrs)
    if not m or int(m.group(1)) != target["arch"]:
        raise KirError(
            f"TTGIR ttg.target is {m and m.group(0)}, but the dump is for {target['name']}",
            kind="error",
        )
    tr = Translator(module, case, case.get("work", {}))
    roles = tr.roles()
    _check_roles(dump, roles, tr.work_fields, tr.work_events, tr.metadata, tr.written)
    args = {v.name: v for v in module.args}
    launches = _launches(dump, key)
    snap0 = launches[0][1]["args"]

    tensor_args = {
        n for n, v in args.items() if K.ptr_pointee(v.type) or K.tensordesc_type(v.type)
    }
    absent = _check_case_names(
        case,
        tensor_args,
        dump["specs"][key],
        _spec_kernel_name(dump, dump["specs"][key]),
    )
    annotations = _annotations(case, [inp["name"] for inp, _ in launches], key, absent)
    # Segment offsets (cu_seqlens) are metadata of the specs even where the kernel itself
    # never reads them (e.g. output offsets recomputed in the kernel).
    for ann in annotations.values():
        seg = ann.get("segments")
        if seg:
            tr._register_ptr(seg["offsets"], K.ptr_pointee(args[seg["offsets"]].type))
            tr.metadata.add(seg["offsets"])

    params = [
        {"name": n, "type": v.type} for n, v in args.items() if v.type in K.INT_WIDTHS
    ]
    tensors = []
    _flatten_metadata(launches, tr.metadata)
    ranks = _ranks(case, launches, annotations, tr.metadata)
    for name, t in tr.tensors.items():
        if name in args and t["kind"] == "desc":  # host descriptor
            desc_type = K.tensordesc_type(args[name].type)
            if desc_type is None:
                raise KirError(
                    f"host descriptor {name} has type {args[name].type}, not a !tt.tensordesc"
                )
            block, elem, _ = desc_type
            for inp, launch in launches:
                rec = launch["args"][name]
                if rec["block_shape"] != block or 8 * rec["elem_bytes"] != K.elem_bits(
                    elem
                ):
                    raise KirError(
                        f"input {inp['name']}: host descriptor {name} (block {rec['block_shape']}, "
                        f"{rec['elem_bytes']}-byte elements) does not match its type {args[name].type}"
                    )
            t.update(
                {
                    "elem_bytes": snap0[name]["elem_bytes"],
                    "shape": [
                        K.var(f"{name}.shape.{i}", 32) for i in range(len(block))
                    ],
                    "strides": [
                        K.var(f"{name}.stride.{i}", 64) for i in range(len(block))
                    ],
                    "box": block,
                }
            )
        elif (
            name in args
        ):  # pointer argument (in-kernel descriptors are complete already)
            rank = ranks[name]
            t["shape"] = [K.var(f"{name}.shape.{i}", 64) for i in range(rank)]
            t["strides"] = [K.var(f"{name}.stride.{i}", 64) for i in range(rank)]
            params += [
                {"name": f"{name}.{f}.{i}", "type": "i64"}
                for i in range(rank)
                for f in ("shape", "stride")
            ]
        ann = annotations.get(name, {})
        t["role"] = ann.get("role", "output" if name in tr.written else "input")
        t["segments"] = ann.get("segments")
        t["metadata"] = name in tr.metadata
        tensors.append(t)
    if tr.uses_clc:
        _add_clc(tensors, params)

    barriers = [
        {"name": b, "count": K.const(c["count"], 32), "num": K.const(c["num"], 32)}
        for b, c in tr.barriers.items()
    ]
    check_preferred_cluster(dump, key)  # last: a refused construct is reported first
    return _document(dump, key, case, "ttgir", target["name"], params, tensors,
                     barriers, roles, launches, tr.written, tr.desc_bases, tr.uses_clc)  # fmt: skip


def _add_clc(tensors: list, params: list) -> None:
    """The tensors of a kernel that uses CLC and their shape/stride params
    (ptx/sync.py clc_tensors)."""
    t, p = ptx_sync.clc_tensors()
    tensors += t
    params += p


def build_ptx(
    where: Path,
    dump: dict,
    key: str,
    case: dict,
    geometry: tuple | None = None,
    p1: bool = False,
    written_only: bool = False,
) -> dict | tuple | list:
    """The KIR of a specialization from its PTX (LKV_FRONTEND=ptx): the PTX
    core's Facts (frontend/ptx/translate.py) assembled as build() assembles the
    Translator's, with the same names, tensors (host descriptors and the CLC tables
    included), params, inputs and checks. `geometry`: the cluster dims every cluster
    of the launches has instead of their regular ones (preferred_geometry: dims that
    divide every grid). With `p1` the P1 pass of both P1 specs (translate_p1): (the P1
    KIR, with the top-level `tmem` / `p1` / `cta_threads` of the specs it decides, or None
    if it decides none, {spec: (kind, text)}); a kernel with neither tcgen05 instructions
    nor a bulk store (seen in the parsed PTX, before anything is translated) gives (None,
    "none" for both). The PTX is parsed once: the core translates the parsed module. A
    launch's required cluster is refused by the caller (geometries), as for every
    pass. With `written_only`, the tensors the translation writes (Facts.written: its
    events), not the KIR (p0_written)."""
    # Imported here: the legacy translation must not depend on the new core while both run.
    from ..ptx import anchors, parse as ptx_parse, translate as T

    launches: list[tuple[dict, dict]] = _launches(dump, key)
    if geometry is not None:
        launches = _geometry_launches(launches, geometry)
    spec = dump["specs"][key]
    snap0 = launches[0][1]["args"]
    absent = _check_case_names(
        case,
        {n for n, a in snap0.items() if a["kind"] in ("tensor", "desc")},
        spec,
        _spec_kernel_name(dump, spec),
    )
    annotations = _annotations(case, [inp["name"] for inp, _ in launches], key, absent)
    records = [la["launch"] for _, la in launches]
    text = (where / spec["ptx"]).read_text()
    files, generated = generated_files(where, dump, key)
    try:
        module = ptx_parse.parse(text, file_map=files)
        fn = module.function(records[0]["entry"])
    except (ptx_parse.PtxSyntaxError, KeyError) as e:
        raise KirError(f"{spec['ptx']}: {type(e).__name__}: {e}", kind="error") from e
    if p1 and not any(T.p1_present(fn.instructions()).values()):
        return None, {s: ("none", p1specs.NONE[s]) for s in p1specs.SPECS}
    work = case.get("work", {})
    roots = [dump["src_root"]] + ([str(where / GENERATED)] if generated else [])
    try:
        sites, _notes = anchors.resolve(work, "ttgir", fn, roots, "file_line")
    except anchors.AnchorError as e:
        raise KirError(f"case `work`: {e}", kind="error") from e
    per = T.per_fields(annotations)
    pol = T.policy("ttgir", src_root=dump["src_root"], generated=generated,
                   params=T.param_table(records, "ttgir", fn),
                   tensors={n: {"elem_bytes": a["elem_bytes"], **float_tensor(case, n, a["dtype"])}
                            for n, a in snap0.items() if a["kind"] == "tensor"}, blocks=_desc_blocks(launches),
                   work={"fields": list(work), "mode": "gate", "per": per, "sites": sites},
                   data_pred_ok=_unchecked_everywhere(case, launches),
                   det=case.get("determinism") is True and not p1,  # kir.md change 51
                   **_gsync_policy(case))  # fmt: skip
    results = None
    if p1:
        facts, results = T.translate_p1(text, fn.name, records, pol, module)
        if facts is None:
            return None, results
    else:
        facts = T.translate(text, fn.name, records, pol, module)
        if facts.refusals:
            raise KirError(facts.refusals[0]["msg"], kind=facts.refusals[0]["kind"])
        if written_only:
            return sorted(facts.written)
    roles = [{k: r[k] for k in ("name", "warps", "threads_per_issue", "body", "group") if k in r}
             for r in facts.roles]  # fmt: skip
    metadata = {n for n, t in facts.tensors.items() if t["metadata"]}
    written = set(facts.written)
    _check_roles(dump, roles, work, facts.work_events, metadata, written, marked=True)
    elem_bytes = {n: t["elem_bytes"] for n, t in facts.tensors.items()}
    for ann in annotations.values():  # segment offsets are metadata (as in build)
        seg = ann.get("segments")
        if seg:
            elem_bytes.setdefault(seg["offsets"], snap0[seg["offsets"]]["elem_bytes"])
            metadata.add(seg["offsets"])
    params = [{"name": n, "type": f"i{w}"} for n, w in facts.params.items()]
    tensors = []
    _flatten_metadata(launches, metadata)
    ranks = _ranks(case, launches, annotations, metadata)
    for name, eb in elem_bytes.items():
        rank = ranks[name]
        ann = annotations.get(name, {})
        tensors.append({"name": name, "kind": "global", "elem_bytes": eb,
                        "shape": [K.var(f"{name}.shape.{i}", 64) for i in range(rank)],
                        "strides": [K.var(f"{name}.stride.{i}", 64) for i in range(rank)],
                        "role": ann.get("role", "output" if name in written else "input"),
                        "segments": ann.get("segments"), "metadata": name in metadata})  # fmt: skip
        if name in metadata and name in written:  # kir.md change 41
            tensors[-1]["metadata_written"] = True
        if (
            name in facts.sync
        ):  # kir.md change 18: a sync tensor; metadata where the kernel
            # also reads words of it plainly, then `metadata_written` (kir.md change 41)
            tensors[-1].update(role="workspace", segments=None,
                               elem_bytes=facts.sync[name] // 8, sync={"width": facts.sync[name]})  # fmt: skip
            if name in metadata:
                tensors[-1]["metadata_written"] = True
            else:
                tensors[-1].pop("metadata_written", None)
        params += [{"name": f"{name}.{f}.{i}", "type": "i64"}
                   for i in range(rank) for f in ("shape", "stride")]  # fmt: skip
    tensors += _desc_tensors(facts.descs, annotations, written)
    if facts.clc:
        _add_clc(tensors, params)
    if geometry is not None and facts.clc:
        raise KirError("CLC with a preferred cluster geometry (gap: which clusters a "
                       "try_cancel may cancel when the sizes mix is not modeled)")  # fmt: skip
    for region, _rec in facts.protocols:  # proto.py: the outcome tables
        name = f"__proto{region.k}"
        tensors.append({"name": name, "kind": "global", "elem_bytes": 4,
                        "shape": [K.var(f"{name}.shape.0", 64)], "strides": [K.var(f"{name}.stride.0", 64)],
                        "segments": None, "role": "input", "metadata": True})  # fmt: skip
        params += [
            {"name": f"{name}.{f}.0", "type": "i64"} for f in ("shape", "stride")
        ]
    doc = _document(dump, key, case, "ptx", facts.target, params, tensors, facts.barriers,
                    roles, launches, written, {}, facts.clc, facts.cluster, sync=facts.sync,
                    protocols=facts.protocols, block=tuple(facts.block),
                    synthetic=facts.values)  # fmt: skip
    if geometry is not None:
        doc["case"]["name"] += geometry_suffix(geometry)
    doc |= T.p1_top(facts) if p1 else T.p0_top(facts)
    # `determinism`: a P0 KIR only (kir.md change 51)
    doc = {f: v for f, v in doc.items() if not (p1 and f == "determinism")}
    if facts.representative:  # kir.md change 18
        doc["representative"] = list(facts.representative)
    doc |= T.notes_top(facts)
    return (doc, results) if p1 else doc


def _geometry_launches(launches: list, geometry: tuple) -> list:
    """The launches, each with every cluster of the dims `geometry` (the all-preferred
    geometry: preferred_geometry, which refuses dims that do not divide every grid)."""
    return [(inp, {**la, "launch": {**la["launch"], "cluster": list(geometry)}})
            for inp, la in launches]  # fmt: skip


def geometry_suffix(cluster: tuple) -> str:
    """The variant name suffix of a cluster geometry, e.g. `@cluster4x1x1`."""
    return "@cluster" + "x".join(map(str, cluster))


def check_required_cluster(dump: dict, key: str) -> None:
    """KirError (gap) if a launch of the specialization records a function attribute
    REQUIRED_CLUSTER (cuFuncSetAttribute; LaunchRecord attrs.func_attributes
    .required_cluster) other than its cluster dims: which of the two the hardware uses
    is not modeled, so the geometry LKV would check may not be the one that runs (an
    absent attribute: the launch's cluster)."""
    for inp, la in _launches(dump, key):
        rec = la.get("launch") or {}  # (a dump without launch records: no attribute)
        attrs = (rec.get("attrs") or {}).get("func_attributes") or {}
        req, cluster = (
            attrs.get("required_cluster"),
            tuple(rec.get("cluster") or (1, 1, 1)),
        )
        if req is not None and tuple(req) != cluster:
            raise KirError(f"the launch of input {inp['name']} has cluster dims {cluster} "
                           f"but its function's required cluster (cuFuncSetAttribute "
                           f"REQUIRED_CLUSTER) is {tuple(req)} (gap: which one the "
                           "hardware uses is not modeled)")  # fmt: skip


def check_compile(dump: dict, key: str) -> None:
    """KirError (gap) if the specialization was compiled under a host setting whose effect
    the analysis does not reproduce (dump.json `specs[key].compile.unmodeled`, compiles.py:
    e.g. a compile-stage hook that replaces the `cubin` stage, Triton's IR override): the
    PTX and TTGIR LKV would read need not be what runs."""
    unmodeled = (dump["specs"][key].get("compile") or {}).get("unmodeled")
    if unmodeled:
        raise KirError("compiled under host settings whose effect LKV does not reproduce "
                       f"(gap: the analyzed code need not be what runs): {'; '.join(unmodeled)}")  # fmt: skip


def check_ttgir_runs(dump: dict, key: str) -> None:
    """The TTGIR translation's (build) KirError (gap) if a compile-stage hook replaced a stage
    after `ttgir` (`llir`, `ptx`; dump.json `specs[key].compile.stages_hook`): the TTGIR is
    not the code the GPU runs (the PTX translation reads the replaced stages' PTX)."""
    hook = (dump["specs"][key].get("compile") or {}).get("stages_hook") or {}
    after = [s for s in hook.get("replaced", ()) if s in ("llir", "ptx")]
    if after:
        fn = hook.get("hook") or {}
        name = f"{fn['function']} ({fn['source']})" if "function" in fn else str(fn)
        raise KirError(f"the compile-stage hook {name} replaced the {after} stage(s) "
                       "(gap: the TTGIR is not what runs; the PTX translation reads the "
                       "replaced stages' PTX)")  # fmt: skip


# The dump's directory of generated sources (dump.json `generated_sources`, compiles.py).
GENERATED = "generated"


def generated_names(dump: dict, key: str) -> dict:
    """{KIR name: file name} of the generated sources the specialization was compiled from
    (dump.json `specs[key].compile.sources`, `generated_sources`): the file names the
    TTGIR and PTX locations give them."""
    sources = dump.get("generated_sources") or {}
    names = (dump["specs"][key].get("compile") or {}).get("sources") or ()
    return {n: sources[n]["file"] for n in names}


def generated_files(where: Path, dump: dict, key: str) -> tuple[dict, dict]:
    """The PTX translation's view of the specialization's generated sources: ({file name:
    path of the dump's copy}, ptx parse's file_map, and {path: KIR name}, the policy's
    `generated`)."""
    sources = dump.get("generated_sources") or {}
    files, names = {}, {}
    for name, file in generated_names(dump, key).items():
        path = str((where / sources[name]["path"]).resolve())
        files[file], names[path] = path, name
    return files, names


def check_preferred_cluster(dump: dict, key: str) -> None:
    """The TTGIR translation's (build) KirError (gap) if a launch of the specialization
    asks for a preferred cluster (LaunchRecord attrs.preferred_cluster) other than its
    cluster dims: the device may then run clusters of either size, and this translation
    checks one geometry (the PTX translation checks both: preferred_geometry)."""
    for inp, la in _launches(dump, key):
        # (a dump without launch records: no preference)
        dims = ptx_launch.preferred_cluster(la.get("launch") or {})
        if dims:
            raise KirError(f"the launch of input {inp['name']} asks for a preferred cluster "
                           f"{dims[0]} beside its cluster dims {dims[1]} (gap: a preferred "
                           "cluster geometry: the TTGIR translation checks one geometry; the "
                           "PTX translation checks both)")  # fmt: skip


def preferred_geometry(dump: dict, key: str) -> tuple | None:
    """The preferred cluster dims of the specialization's launches (LaunchRecord
    attrs.preferred_cluster: Triton's preferred_ctas_per_cga, passed as the launch
    attribute cudaLaunchAttributePreferredClusterDimension) where they differ from the
    regular ones (the launch's cluster): the device groups CTAs into such clusters where
    it can and into regular ones elsewhere (references/frontend_ptx.md, "Clusters").
    KirError (gap) if the launches disagree, or if they break a rule CUDA states for the
    attribute, as what the device then runs is not modeled: every launch has a regular
    cluster (cluster dims other than 1 x 1 x 1, or the function's REQUIRED_CLUSTER; a
    `.reqnctapercluster 1, 1, 1` alone is not in the LaunchRecord, so it is refused too),
    the preferred x and y are multiples of the regular ones and z is the regular z, and the
    preferred dims divide the grid of every launch."""
    launches = _launches(dump, key)
    recs = [la["launch"] for _, la in launches]
    prefs = {tuple((r.get("attrs") or {}).get("preferred_cluster") or ()) for r in recs}
    if prefs == {()}:
        return None
    regular = {tuple(r.get("cluster") or (1, 1, 1)) for r in recs}
    if len(prefs) != 1 or len(regular) != 1 or () in prefs:
        raise KirError(
            f"launches differ in their (preferred) cluster dims {prefs}, {regular}"
        )
    pref, reg = prefs.pop(), regular.pop()
    if pref == reg:
        return None
    unmodeled = "(gap: CUDA requires it; what the device runs then is not modeled)"
    required = [((r.get("attrs") or {}).get("func_attributes") or {}).get("required_cluster")
                for r in recs]  # fmt: skip
    if reg == (1, 1, 1) and not all(required):
        raise KirError(f"preferred cluster dims {pref} without a regular cluster (cluster "
                       f"dims or REQUIRED_CLUSTER) in every launch {unmodeled}")  # fmt: skip
    if (len(pref) != 3 or pref[2] != reg[2]
            or any(p < 1 or p % r for p, r in zip(pref[:2], reg[:2]))):  # fmt: skip
        raise KirError(f"preferred cluster dims {pref} are no multiple of the regular "
                       f"{reg} in x and y with the same z {unmodeled}")  # fmt: skip
    bad = sorted({inp["name"] for inp, la in launches
                  if any(g % p for g, p in zip(la["launch"]["grid"], pref))})  # fmt: skip
    if bad:
        raise KirError(f"preferred cluster dims {pref} do not divide the grid of input(s) "
                       f"{', '.join(bad)} {unmodeled}")  # fmt: skip
    return pref


def build_nb(
    where: Path, dump: dict, key: str, case: dict, geometry: tuple | None = None
) -> dict:
    """The P0-6 KIR of a specialization (frontend/ptx/nbar.py) from its PTX, whatever
    the translation; KirError if the barrier pass refuses it (a launch's required cluster
    is refused by the caller, geometries, as for the P0 KIR). Its integer loads of 1-D
    tensors with recorded contents that the kernel never writes are exact metadata loads
    (as in the P0 translation), except for a tensor some launch cannot hold as metadata
    (_metadata_problem: the checks _input makes of each metadata tensor's contents, with
    the pass's write set, nbar.writes, which does not depend on them; none where the case
    gives the input's contents, metadata_contents, as in _input): such tensors are left
    out before the pass, which runs once. `geometry`: the all-preferred cluster
    geometry, as build_ptx's (the cluster dims, and with them the CTA's rank and the
    cluster special registers that may decide which warps reach a barrier). Where the
    barrier pass ran its witness pass (nbar.Facts.witness: kir.md change 23), the
    witness KIR is the result's `_witness` (_kir writes it as <name>.nbw.json), its sync
    tensors declared as the P0 KIR's (role workspace, `sync` width)."""
    from ..ptx import nbar, parse as ptx_parse, translate as T

    launches = _launches(dump, key)
    if geometry is not None:
        launches = _geometry_launches(launches, geometry)
    # A contiguous integer tensor of several dims with recorded
    # contents may be a metadata tensor of the P0-6 KIR too, as its 1-D view (as
    # _flatten_metadata lets it be one in the P0 translation; on a copy of the records,
    # which the other passes read as they are).
    launches = copy.deepcopy(launches)
    _flatten_metadata(launches, {n for n, a in launches[0][1]["args"].items()
                                 if a.get("kind") == "tensor" and "values" in a})  # fmt: skip
    spec = dump["specs"][key]
    snap0 = launches[0][1]["args"]
    records = [la["launch"] for _, la in launches]
    text = (where / spec["ptx"]).read_text()
    files, generated = generated_files(where, dump, key)
    try:
        module = ptx_parse.parse(text, file_map=files)
        fn = module.function(records[0]["entry"])
    except (ptx_parse.PtxSyntaxError, KeyError) as e:
        raise KirError(f"{spec['ptx']}: {type(e).__name__}: {e}", kind="error") from e
    pol = T.policy("ttgir", src_root=dump["src_root"], generated=generated,
                   params=T.param_table(records, "ttgir", fn),
                   tensors={n: {"elem_bytes": a["elem_bytes"], **float_tensor(case, n, a["dtype"])}
                            for n, a in snap0.items() if a["kind"] == "tensor"},
                   data_pred_ok=_unchecked_everywhere(case, launches))  # fmt: skip
    # A tensor whose contents the case gives (metadata_contents:
    # the contents of a stale tensor, trusted as in the P0 translation) is judged by those
    # contents, as the recorded contents of a tensor no skipped launch writes are
    snaps, stale = [], []
    for inp, la in launches:
        snap, old = dict(la["args"]), {n for n, w in la["stale"].items() if w}
        for n, a in la["args"].items():
            if a.get("kind") == "tensor" and (g := _given(case, inp, n)) is not None:
                snap[n] = {
                    **a,
                    "values": list(g["at"].values() if isinstance(g, dict) else g),
                }
                old.discard(n)
        snaps.append(snap)
        stale.append(old)
    plain = T.plain_tensors(snaps, stale)
    pol["nb_written"] = nbar.writes(text, fn.name, pol["params"], module, plain)
    if pol["nb_written"] is None:  # (unknown from the PTX alone: p0_written)
        pol["nb_written"] = p0_written(build_ptx, where, dump, key, case, geometry)
    written = set(pol["nb_written"] or ())
    pol["nb_meta"] = frozenset(
        n for n, a in snap0.items()
        if a["kind"] == "tensor" and len(a["shape"]) == 1
        and ("values" in a or all(_given(case, inp, n) is not None for inp, _ in launches))
        and not any(_metadata_problem(n, la, written) for inp, la in launches
                    if _given(case, inp, n) is None))  # fmt: skip
    facts = nbar.translate(text, fn.name, records, pol, module)
    if facts.refusals:
        raise KirError(facts.refusals[0]["msg"], kind=facts.refusals[0]["kind"])
    name = f"{dump['case']}/{key}" + (geometry_suffix(geometry) if geometry else "")
    doc = _nb_document(facts, dump, case, launches, (key, spec, written, name))
    if facts.witness is not None:
        _add_witness(
            doc, facts.witness, dump, case, launches, (key, spec, written, name)
        )
    return doc


def _add_witness(
    doc: dict, witness, dump: dict, case: dict, launches: list, what: tuple
) -> None:
    """build_nb's witness KIR of P0-6 KIR `doc` (`_witness`), its sync words' start value 0
    checked (_start_values); one that cannot be made or is invalid (frontend/kir.py) is none,
    the P0-6 KIR's `nbar.witness_why` says why: the P0-6 KIR stands whatever happens to its
    witness KIR."""
    try:
        assumed = _start_values(witness.sync, case, launches)
        w = _nb_document(witness, dump, case, launches, what, witness=True)
    except (KirError, KeyError) as e:
        doc["nbar"]["witness_why"] = f"the witness KIR cannot be made: {e}"
        return
    if assumed:
        w["nbar"]["start_assumed"] = assumed
    violations = kir_contract.validate(w)
    if violations:
        doc["nbar"]["witness_why"] = ("invalid witness KIR (frontend/kir.py): "
                                      + "; ".join(violations[:5]))  # fmt: skip
        return
    doc["_witness"] = w


def _start_values(sync: dict, case: dict, launches: list) -> dict:
    """The sync tensors of a witness KIR whose words Lean takes to start at 0 (Eval.lean's
    takes) without the dump showing it, with why: an earlier launch writes the tensor (the
    dump's CPU run skips it, so its recorded contents are stale) or its contents were not
    recorded; KirError if the case's `metadata_contents` or the recorded contents of a launch
    no earlier launch writes hold a nonzero word."""
    assumed = {}
    for name in sync:
        for inp, launch in launches:
            got = _given(case, inp, name)
            stale = launch["stale"].get(name)
            if got is None and stale:
                w = stale[0]
                assumed[name] = (f"launch {w['launch']} of {w['kernel']} (argument "
                                 f"{w['param']}) writes it before this launch")  # fmt: skip
                continue
            vals = got if got is not None else launch["args"][name].get("values")
            if vals is None:
                assumed[name] = "its contents were not recorded"
            elif any(int(v) for v in vals):
                raise KirError(f"sync tensor {name} of input {inp['name']} does not start at 0 "
                               "(the witness run's takes read the start value 0)")  # fmt: skip
    return assumed


def _nb_document(facts, dump: dict, case: dict, launches: list, what: tuple,
                 witness: bool = False) -> dict:  # fmt: skip
    """build_nb's KIR of the barrier pass's Facts (or of its witness pass's, `witness`):
    its metadata tensors, the witness KIR's sync tensors, their params, the inputs."""
    from ..ptx import nbar

    key, spec, written, name = what
    sync = facts.sync if witness else {}
    tensors = [{"name": n, "kind": "global", "elem_bytes": eb,
                "shape": [K.var(f"{n}.shape.0", 64)], "strides": [K.var(f"{n}.stride.0", 64)],
                "role": "input", "segments": None, "metadata": True}
               for n, eb in facts.meta.items() if n not in sync]  # fmt: skip
    # a sync tensor also read as metadata: one tensor, `metadata_written` (kir.md change 41)
    tensors += [{"name": n, "kind": "global", "elem_bytes": w // 8,
                 "shape": [K.var(f"{n}.shape.0", 64)], "strides": [K.var(f"{n}.stride.0", 64)],
                 "role": "workspace", "segments": None, "metadata": n in facts.meta,
                 "sync": {"width": w}} | ({"metadata_written": True} if n in facts.meta else {})
                for n, w in sync.items()]  # fmt: skip
    declared = [t["name"] for t in tensors]
    tparams = {f"{n}.{f}.0": 64 for n in declared for f in ("shape", "stride")}
    params = [
        {"name": n, "type": f"i{w}"} for n, w in {**facts.params, **tparams}.items()
    ]
    # a witness KIR's inputs carry P0-7's co-resident capacity (Lean's witnessReach: the
    # schedules that need every CTA resident at once)
    capacity = _capacity(dump, spec) if witness else {}
    inputs = [{**_input(_input_name(inp, launch, key), inp, launch, params, tensors, spec,
                        case, written, {}), **capacity}
              for inp, launch in launches]  # fmt: skip
    compiler = {
        "name": dump["compiler"]["name"],
        "version": dump["compiler"]["version"],
    }
    return nbar.document(facts, _spec_kernel_name(dump, spec), case.get("source", ""), name, inputs,
                         compiler, tensors, tparams, witness=witness)  # fmt: skip


# The passes of to_kir (translate_all), in the order of their log lines: the P0
# translation, the P0-6 barrier pass (whatever the translation) and the P1 pass (P1-1 and
# P1-2, LKV_FRONTEND=ptx only); per pass the suffix of its KIR files and its name in a
# message.
PASSES = ("p0", "nb", "p1")
KIR_SUFFIX = {"p0": ".kir.json", "nb": ".nb.json", "p1": ".p1.json"}
WITNESS_SUFFIX = ".nbw.json"  # a P0-6 pass's witness KIR (kir.md change 23)
PASS_NAME = {"p0": "P0 translation", "nb": "P0-6 pass", "p1": "P1 pass"}


class Done(NamedTuple):
    """What a task (translate_all) sends back, all its log line needs (_line): `kind`
    "kir" with the KIR's summary in `text` (and for a P1 KIR the P1 specs it decides,
    `p1`), "none" for a P1 pass that has nothing to check (why in `text`), or the failure
    kind "gap" or "error" (failure_kind) with its message in `text` and the exception's
    class in `exc` (_loaded gives it back). A P1 pass's `others`: (spec, kind, text) of
    each P1 spec its KIR does not decide (translate_p1's results: "none", "gap",
    "error"); without them a failure of the P1 pass is every spec's."""

    kind: str
    text: str = ""
    p1: tuple = ()
    exc: str = ""
    others: tuple = ()
    witness: bool = False  # a P0-6 pass's witness KIR too (<name>.nbw.json, build_nb)


def geometries(dump: dict, key: str) -> list:
    """The variants of a specialization, (name, geometry, refusal), that the PTX passes
    check, the same in each (the P0 translation of the PTX, P0-6, P1): its regular
    cluster dims (`key`, geometry None) and, where its launches prefer other cluster dims,
    the all-preferred geometry `<key>@cluster<dims>` (preferred_geometry: a CTA of such a
    launch runs as in one of the two geometries), or `<key>@cluster` refused with
    preferred_geometry's KirError where the launches disagree on the preferred dims or
    break a CUDA rule for them (the preferred geometry is never silently unchecked).
    Decided before anything is translated, whether or not a geometry translates. A launch
    whose function's required cluster differs from its cluster dims refuses each
    geometry with check_required_cluster's KirError (gap): the geometry checked may not be
    the one that runs (a refused `<key>@cluster` keeps its own reason)."""
    try:
        check_compile(dump, key)
        check_required_cluster(dump, key)
        required = None
    except KirError as e:
        required = e
    try:
        pref = preferred_geometry(dump, key)
    except KirError as e:
        return [(key, None, required), (key + "@cluster", None, e)]
    out: list[tuple[str, tuple | None, KirError | None]] = [(key, None, required)]
    if pref is not None:
        out.append((key + geometry_suffix(pref), pref, required))
    return out


def _variants(dump: dict, key: str, pas: str) -> list:
    """The variants (geometries) of a specialization that pass `pas` checks: every
    geometry, except in the legacy P0 translation, which checks one (build refuses a
    launch's required cluster and a preferred cluster itself)."""
    if pas == "p0" and frontend() == "legacy":
        return [(key, None, None)]
    return geometries(dump, key)


def _kir(where: Path, dump: dict, case: dict, pas: str, key: str, geometry) -> tuple:
    """Pass `pas` of one variant: (its KIR, checked against the KIR contract, or None for
    a P1 pass that decides no spec; the P1 pass's results per spec, else None; the P0-6
    pass's witness KIR, checked alike, else None)."""
    results = witness = None
    if pas == "nb":
        kir, what = build_nb(where, dump, key, case, geometry), "P0-6 KIR contract"
        witness = kir.pop("_witness", None)
    elif pas == "p1":
        (kir, results), what = (
            build_ptx(where, dump, key, case, geometry, p1=True),
            "P1 KIR contract",
        )
    elif frontend() == "ptx":
        kir, what = build_ptx(where, dump, key, case, geometry), "KIR contract"
    else:
        ttgir = (where / dump["specs"][key]["ttgir"]).read_text()
        kir, what = build(ttgir, dump, key, case), "KIR contract"
    violations = [] if kir is None else kir_contract.validate(kir)
    if violations:
        raise KirError(f"{what} (frontend/kir.py): {'; '.join(violations[:5])}",
                       kind="error")  # fmt: skip
    return kir, results, witness


def _task(where: Path, dump: dict, case: dict, task: tuple) -> Done:
    """One task, (pass, name, specialization, geometry): its KIR written to
    <name>.kir.json / .nb.json / .p1.json next to dump.json, or why it has none. A
    construct a pass refuses or a failure it reports is the task's; any other exception
    too (with its traceback on stderr): one variant never stops the others (the P0-6 and
    P1 passes never stop the P0 KIRs)."""
    pas, name, key, geometry = task
    try:
        kir, results, witness = _kir(where, dump, case, pas, key, geometry)
    except (KirError, SliceError, OpError, ParseError) as e:
        return Done(failure_kind(e), str(e), exc=type(e).__name__)
    except Exception as e:  # noqa: BLE001 - see the docstring
        traceback.print_exc()
        why = PASS_NAME[pas] + ("" if pas == "nb" else " internal error")
        return Done("error", f"{why}: {type(e).__name__}: {e}")
    others = tuple((s, k, t) for s, (k, t) in (results or {}).items() if k != "kir")
    if kir is None:  # a P1 pass that decides no spec: its first refusal, else "none"
        first = [(k, t) for _s, k, t in others if k != "none"] + [x[1:] for x in others]
        return Done(
            *(first[0] if first else ("none", "nothing to check")), others=others
        )
    (where / f"{name}{KIR_SUFFIX[pas]}").write_text(json.dumps(kir))
    if witness is not None:
        (where / f"{name}{WITNESS_SUFFIX}").write_text(json.dumps(witness))
    decided = tuple(s for s, (k, _t) in (results or {}).items() if k == "kir")
    return Done(
        "kir", summary(kir), decided, others=others, witness=witness is not None
    )


def _child(where: Path, dump: dict, case: dict, task: tuple, conn) -> None:
    """A forked child's task, its Done sent to the parent: never the KIR, nor an
    exception (a KirError's `kind` does not survive pickling)."""
    conn.send(_task(where, dump, case, task))
    conn.close()


def _forked(where: Path, dump: dict, case: dict, tasks: list, jobs: int, done) -> None:
    """Every task, each in a child process forked for it, up to `jobs` at a time (the
    parent starts no thread, so it forks single-threaded; one KIR per child, so the
    expression tables it builds are freed with it); done(k, Done) as the k-th ends. A
    child that dies gives its task an error."""
    ctx = multiprocessing.get_context("fork")
    todo, running = list(enumerate(tasks)), {}
    while todo or running:
        while todo and len(running) < jobs:
            k, task = todo.pop(0)
            recv, send = ctx.Pipe(duplex=False)
            sys.stderr.flush()  # nothing buffered to be written again by a child
            child = ctx.Process(target=_child, args=(where, dump, case, task, send))
            child.start()
            send.close()
            running[recv] = (k, task, child)
        for conn in multiprocessing.connection.wait(list(running)):
            assert isinstance(conn, multiprocessing.connection.Connection)
            k, task, child = running.pop(conn)
            try:
                r = conn.recv()
            except EOFError:
                r = None
            conn.close()
            child.join()
            if r is None:
                r = Done("error", f"{PASS_NAME[task[0]]}: its process died "
                                  f"(exit status {child.exitcode})")  # fmt: skip
            done(k, r)


def _plan(dump: dict, passes: tuple) -> tuple[list, list]:
    """translate_all's results in task order, (pass, name, a refusal's Done or the index
    of its task), and its tasks, (pass, name, specialization, geometry)."""
    order, tasks = [], []
    for pas in passes:
        for key in dump["specs"]:
            for name, geometry, refusal in _variants(dump, key, pas):
                if refusal is not None:
                    order.append((pas, name, Done(failure_kind(refusal), str(refusal))))
                else:
                    order.append((pas, name, len(tasks)))
                    tasks.append((pas, name, key, geometry))
    return order, tasks


# The P1 result of a variant of the legacy translation, which has no P1 pass.
LEGACY_P1 = Done(
    "not_checked",
    "P1-1, P1-2 and P1-3 not checked: the legacy TTGIR translation has no P1 pass",
)


def p1_entries(kir: str, r: Done) -> list:
    """report.json's "p1" of a P1 pass's result (p1specs.entries): the P1 KIR (`kir`) and
    the specs it decides, if any, then one entry per (status, why) of the specs it does not
    decide; a result without `others` (a failure of the whole pass, the legacy translation,
    to_kir stopped) is every spec's."""
    if r.kind == "kir":
        checked = {"status": "checked", "kir": kir, "specs": list(r.p1)}
        return p1specs.entries(checked, r.others)
    return p1specs.entries(
        None, r.others or [(s, r.kind, r.text) for s in p1specs.SPECS]
    )


class Report:
    """report.json (module doc) of translate_all's results `order`, at `path`: written
    here, each result still to come the error that to_kir stopped before it, and again
    with each result (put)."""

    def __init__(self, path: Path, dump: dict, order: list, case: dict):
        rank = {key: i for i, key in enumerate(dump["specs"])}
        self.path = path
        self.kernel = (
            dump["kernel"] if isinstance(dump["kernel"], str) else str(dump["kernel"])
        )
        self.kernels = {
            key: _spec_kernel_name(dump, spec) for key, spec in dump["specs"].items()
        }
        self.absent = {
            key: not_tensors(case, spec) for key, spec in dump["specs"].items()
        }
        self.inputs = {key: [inp["name"] for inp in dump["inputs"]
                             if any(la["spec"] == key for la in inp.get("launches", []))]
                       for key in rank}  # fmt: skip
        # variant -> {pass: Done}, the variants in spec order, their passes in task order
        self.results: dict[str, dict[str, Done]] = {}
        for pas, name, _x in sorted(order, key=lambda o: rank[o[1].partition("@")[0]]):
            stopped = (
                f"to_kir stopped before the {PASS_NAME[pas]} of this variant ended"
            )
            self.results.setdefault(name, {})[pas] = Done("error", stopped)
        if frontend() == "legacy":  # no P1 pass: no P1 spec checked on its P0 variants
            for passes in self.results.values():
                if "p0" in passes:
                    passes.setdefault("p1", LEGACY_P1)
        self.write()

    def put(self, pas: str, name: str, r: Done) -> None:
        self.results[name][pas] = r
        self.write()

    def write(self) -> None:
        """The entries, replacing the file whole (a reader never sees half of it)."""
        entries = []
        for name, passes in self.results.items():
            e: dict[str, Any] = {
                "variant": name,
                "kernel": self.kernels.get(name.partition("@")[0], self.kernel),
                "inputs": self.inputs[name.partition("@")[0]],
            }
            if self.absent[name.partition("@")[0]]:
                e["not_tensors"] = self.absent[name.partition("@")[0]]
            for pas, r in passes.items():
                out = (
                    {"kir": str(self.path.parent / f"{name}{KIR_SUFFIX[pas]}")}
                    if r.kind == "kir"
                    else {"error": r.text}
                )
                if pas == "p0":  # at the top, as in the CuTe frontend's kir/report.json
                    e |= out if r.kind == "kir" else {**out, "kind": r.kind}
                elif pas == "nb":
                    e["nb"] = {"status": p1specs.STATUS[r.kind], **out}
                    if r.witness:
                        e["nb"]["witness"] = str(
                            self.path.parent / f"{name}{WITNESS_SUFFIX}"
                        )
                else:
                    e["p1"] = p1_entries(out.get("kir", ""), r)
            entries.append(e)
        tmp = self.path.with_name(self.path.name + ".tmp")
        tmp.write_text(json.dumps(entries, indent=1))
        os.replace(tmp, self.path)


def translate_all(dump_path: Path, case: dict, passes: tuple = PASSES, jobs: int = 1,
                  emit=None, report: bool = False) -> dict:  # fmt: skip
    """Passes `passes` of every specialization of a dump and of its other geometries
    (_variants): {(pass, name): Done}, in task order: pass by pass, in spec order. Each
    KIR is written next to dump.json (<name>.kir.json, .nb.json, .p1.json). The tasks are
    independent: with jobs > 1 they run in up to `jobs` forked processes (_forked), else
    here one after another; the results and files are the same. emit(pass, name, Done)
    for each result in task order, as soon as the tasks before it ended; with `report`,
    report.json next to dump.json (Report) gets each result just before."""
    dump = json.loads(dump_path.read_text())
    where = dump_path.parent
    order, tasks = _plan(dump, passes)
    rep = Report(where / "report.json", dump, order, case) if report else None
    finished: dict[int, Done] = {}
    got: dict[tuple, Done] = {}

    def flush() -> None:  # the results in task order, as far as they go
        while len(got) < len(order):
            pas, name, x = order[len(got)]
            if isinstance(x, int) and x not in finished:
                return
            got[(pas, name)] = finished.pop(x) if isinstance(x, int) else x
            if rep is not None:
                rep.put(pas, name, got[(pas, name)])
            if emit is not None:
                emit(pas, name, got[(pas, name)])

    def done(k: int, r: Done) -> None:
        finished[k] = r
        flush()

    flush()  # the refusals before the first task
    jobs = max(1, min(jobs, len(tasks), os.cpu_count() or 1))
    if jobs == 1:
        for k, task in enumerate(tasks):
            done(k, _task(where, dump, case, task))
        return got
    try:  # imported once, before the children fork (each would import it again)
        from ..ptx import anchors, nbar  # noqa: F401
    except Exception:  # noqa: BLE001 - then each task's own import fails, as without
        pass
    _forked(where, dump, case, tasks, jobs, done)
    return got


def _loaded(dump_path: Path, got: dict) -> dict:
    """translate_all's results of one pass by name: the KIR (read back from its file),
    None (no bulk store) or the exception that stopped it, of its class (a KirError with
    its kind, a SliceError, OpError or ParseError)."""
    errors = {"SliceError": SliceError, "OpError": OpError, "ParseError": ParseError}
    out: dict[str, dict | Exception | None] = {}
    for (pas, name), r in got.items():
        if r.kind == "kir":
            path = dump_path.parent / f"{name}{KIR_SUFFIX[pas]}"
            out[name] = json.loads(path.read_text())
        elif r.kind == "none":
            out[name] = None
        else:
            cls = errors.get(r.exc)
            out[name] = cls(r.text) if cls else KirError(r.text, kind=r.kind)
    return out


def translate_nb(dump_path: Path, case: dict, jobs: int = 1) -> dict:
    """The P0-6 KIR (or the error that stopped it) of every specialization of a dump, and
    of its all-preferred cluster geometry (geometries): writes <name>.nb.json next to
    dump.json for each one the barrier pass translates (translate_all's P0-6 pass, in up
    to `jobs` forked processes)."""
    return _loaded(dump_path, translate_all(dump_path, case, ("nb",), jobs))


def _unchecked_everywhere(case: dict, launches: list) -> list:
    """The tensors whose intended writes are `unchecked`
    in every input of the launches (its own, else the case's), not sync tensors of the
    case: the PTX core's `data_pred_ok` (a st.global to one under a data predicate runs as
    if always taken; the core refuses the kernel if it reads the tensor)."""
    names = None
    for inp, _la in launches:
        per = next((i for i in case["inputs"] if i["name"] == inp["name"]), {})
        intended = per.get("intended_writes", case.get("intended_writes", {})) or {}
        mine = {t for t, v in intended.items() if v == "unchecked" and t != "*"}
        names = mine if names is None else names & mine
    return sorted((names or set()) - set(case.get("sync_tensors", ())))


def _gsync_policy(case: dict) -> dict:
    """The PTX core's global-synchronization policy keys from the case (opt-in:
    frontend_ttgir.md "Global synchronization"): `gsync`, `sync_tensors`, `claims`,
    `relay_channels`, and `protocols` (proto.py)."""
    out: dict = {"protocols": [dict(p) for p in case.get("protocols", ())]}
    if "gsync" in case and not case["gsync"]:
        out["gsync"] = False  # no translation again with claims (ptx/translate.py)
    if case.get("gsync"):
        out.update(gsync=True, sync_tensors=list(case.get("sync_tensors", ())),
                   claims=case.get("claims"), relay_channels=list(case.get("relay_channels", ())))  # fmt: skip
    return out


def _desc_blocks(launches: list) -> dict:
    """The block of each host descriptor (its !tt.tensordesc type's, as build() checks),
    its KIR box: the core merges the hardware boxes Triton cuts a block into."""
    blocks = {n: a["block_shape"] for n, a in launches[0][1]["args"].items()
              if a["kind"] == "desc"}  # fmt: skip
    for inp, la in launches:
        for n, b in blocks.items():
            if la["args"][n]["block_shape"] != b:
                raise KirError(f"input {inp['name']}: host descriptor {n} has block "
                               f"{la['args'][n]['block_shape']}, another launch {b}")  # fmt: skip
    return blocks


def _desc_tensors(descs: dict, annotations: dict, written: set) -> list:
    """The host descriptors of Facts.descs as build() completes them: named by the jit
    argument, shape/strides the kernel's own <d>.shape.i/<d>.stride.i params (Facts.params;
    _input reads their values from the snapshot), box the block. An in-kernel descriptor
    needs no tensor: the core writes its stores and loads as clipped accesses of the base;
    a load's transaction bytes go to a box descriptor (kind "box": extents the box,
    constants, role input; frontend/ptx/tma.py)."""
    out = []
    for name, d in descs.items():
        if d["kind"] == "box":  # an in-kernel descriptor load's transaction bytes
            out.append({"name": name, "kind": "desc", "elem_bytes": d["elem_bytes"],
                        "shape": d["shape"], "strides": d["strides"], "box": d["box"],
                        "role": "input", "segments": None, "metadata": False})  # fmt: skip
            continue
        if d["kind"] != "host":
            raise KirError(f"{d['kind']} descriptor {name}: not in the Triton family")
        ann = annotations.get(name, {})
        out.append({"name": name, "kind": "desc", "elem_bytes": d["elem_bytes"],
                    "shape": d["shape"], "strides": d["strides"], "box": d["box"],
                    "role": ann.get("role", "output" if name in written else "input"),
                    "segments": ann.get("segments"), "metadata": False})  # fmt: skip
        if (
            "origin" in d
        ):  # a host-encoded tensormap in global memory (kir.md change 21)
            out[-1]["origin"] = d["origin"]
    return out


def _launches(dump: dict, key: str) -> list:
    """(input, launch) of every launch of the specialization."""
    launches = [
        (inp, la)
        for inp in dump["inputs"]
        for la in inp["launches"]
        if la["spec"] == key
    ]
    if not launches:
        raise KirError(f"no input launched spec {key}", kind="error")
    return launches


def _check_roles(
    dump: dict,
    roles: list,
    work_fields,
    work_events: int,
    metadata: set,
    written: set,
    marked: bool = False,
) -> None:
    generated = dump.get("generated_sources") or {}
    for role in roles:
        for ev in events_of(role["body"]):
            if not _source_loc(ev["loc"], generated):
                raise KirError(
                    f"{ev['ev']} in role {role['name']} has location {ev['loc']!r}, not a line of the "
                    "exported sources or of a generated source the dump recorded (did a "
                    "compiler switch such as USE_IR_LOC rewrite the locations?)",
                    kind="error",
                )
    if work_fields and not work_events:
        raise KirError(f"no block defines all work fields {work_fields}", kind="error")
    # Metadata contents are the values at launch time; a launch that also writes them
    # (directly, or through storage they share, checked per input in _input) breaks that,
    # unless the KIR marks them `metadata_written` (`marked`: the PTX translation's; kir.md
    # change 41, Lean checks the elements its loads read).
    rewritten = metadata & written
    if rewritten and not marked:
        raise KirError(
            f"metadata tensor(s) {sorted(rewritten)} are written by {dump['kernel']} itself, "
            "so their contents during the launch are not the recorded ones"
        )


def _source_loc(loc: str, generated: dict) -> bool:
    """`loc` is a line of the exported sources (REPO_PREFIX) or of a generated source the
    dump recorded (`<name>:line`, a line of its text)."""
    if loc.startswith(REPO_PREFIX):
        return True
    name, _, line = loc.rpartition(":")
    return (
        name in generated
        and line.isdigit()
        and 1 <= int(line) <= generated[name]["lines"]
    )


def _case_names(case: dict, key_: str) -> set:
    """The names the case's `key_` (`tensors`, `intended_writes`) gives, at the case level
    or in any input."""
    inputs = case.get("inputs", [])
    names = set(case.get(key_, {})).union(*(i.get(key_, {}).keys() for i in inputs))
    if key_ == "intended_writes":
        names.discard("*")
    return names


def not_tensors(case: dict, spec: dict) -> dict:
    """The parameters the case's `tensors` and `intended_writes` name that are no tensors in
    the specialization `spec` (dump.json `specs[key]`): passed as None (a constexpr) or as
    a scalar there, so the kernel has no tensor of that name: {name: "None", the constexpr
    value or the scalar type}. Such an entry applies only to the variants where the
    parameter is a tensor; the report lists the others (report.json `not_tensors`). A spec
    without a signature (a synthetic dump) gives none."""
    sig, out = spec.get("signature") or {}, {}
    for name in sorted(
        _case_names(case, "tensors") | _case_names(case, "intended_writes")
    ):
        t = sig.get(name)
        if t is None or t.startswith(("*", "tensordesc")):
            continue
        out[name] = repr(spec["constexprs"].get(name)) if t == "constexpr" else t
    return out


def _spec_kernel_name(dump: dict, spec: dict) -> str:
    """Concrete string kernel name of `spec`, falling back to `dump["kernel"]`."""
    name = spec.get("kernel") or dump["kernel"]
    return name if isinstance(name, str) else str(name)


def _check_case_names(case: dict, tensor_args: set, spec: dict, kernel: str) -> dict:
    """not_tensors(case, spec), after a KirError (error) for a name that is no parameter
    of the kernel at all (a typo), or a pointer/descriptor parameter that is no tensor
    argument of this KIR."""
    absent = not_tensors(case, spec)
    params = set(spec.get("signature") or tensor_args)
    for key_ in ("tensors", "intended_writes"):
        named = _case_names(case, key_)
        unknown = sorted(named - params)
        if unknown:
            raise KirError(
                f"case `{key_}` names {unknown} that are no parameters of {kernel}",
                kind="error",
            )
        other = sorted(named - tensor_args - set(absent))
        if other:
            raise KirError(
                f"case `{key_}` names {other} that are not pointer/descriptor arguments "
                f"of {kernel}",
                kind="error",
            )
    return absent


def _input_name(inp: dict, launch: dict, key: str) -> str:
    """The KIR input name of `launch`, a launch of specialization `key` in input `inp`:
    the input's name, or `<name>#<i>` for the i-th of its launches of `key`. A copy of
    one of them with other cluster dims (_geometry_launches) is found by its `index` (the
    launch's position in the host run) and keeps the name of its original."""
    same = [la for la in inp["launches"] if la["spec"] == key]
    if len(same) == 1:
        return inp["name"]
    k = next((i for i, la in enumerate(same) if la is launch), None)
    if k is None:
        k = [la["index"] for la in same].index(launch["index"])
    return f"{inp['name']}#{k}"


def _document(dump: dict, key: str, case: dict, ir: str, target: str, params: list,
              tensors: list, barriers: list, roles: list, launches: list, written: set,
              desc_bases: dict, uses_clc: bool, cluster: tuple = (1, 1, 1),
              sync: dict | None = None, protocols: list | None = None,
              block: tuple = (), synthetic: list | None = None) -> dict:  # fmt: skip
    """The KIR document: the inputs of every launch (one per CLC schedule with CLC, one per
    reachable outcome of the protocols' teams with protocol regions: _with_protocols);
    `cluster` the launches' cluster dims (the PTX translation's Facts.cluster);
    `synthetic` per launch the values of the PTX translation's synthetic params
    (Facts.values: a host-encoded tensormap's extents and strides)."""
    spec = dump["specs"][key]
    inputs = []
    for j, (inp, launch) in enumerate(launches):
        base = _input(_input_name(inp, launch, key), inp, launch, params, tensors, spec,
                      case, written, desc_bases, (synthetic or [{}] * len(launches))[j])  # fmt: skip
        if sync:
            base.update(_capacity(dump, spec))
        inputs += _expand(base, protocols, uses_clc, dump, spec, case, cluster, block)

    kernel_name = _spec_kernel_name(dump, spec)
    elision = case.get("elision_flags", [])
    unknown = sorted(set(elision) - set(inputs[0]["flags"]))
    if unknown:
        raise KirError(
            f"case `elision_flags` names {unknown}, which are not boolean constexprs of "
            f"{kernel_name} (flags {sorted(inputs[0]['flags'])})",
            kind="error",
        )
    return {
        "kir_version": 1,
        "kernel": kernel_name,
        "source": case.get("source", ""),
        "ir": ir,
        "target": target,
        "compiler": {
            "name": dump["compiler"]["name"],
            "version": dump["compiler"]["version"],
        },
        # Every input carries its own grid (it overrides these); the first one is shown.
        "grid": [K.const(g, 32) for g in inputs[0]["grid"]],
        **({"cluster": list(cluster)} if tuple(cluster) != (1, 1, 1) else {}),
        "params": params,
        "tensors": tensors,
        "barriers": barriers,
        "roles": roles,
        "case": {
            "name": f"{dump['case']}/{key}",
            "inputs": inputs,
            **({"elision_flags": elision} if elision else {}),
        },
        # the P2 determinism specs (references/kir.md change 51; a P0 KIR only)
        **({"determinism": True} if case.get("determinism") else {}),
    }


def _flatten_metadata(launches: list, metadata) -> None:
    """A metadata tensor of several dims, contiguous (row-major strides) at storage offset
    0, is its elements in index order: the record of each launch is seen as the 1-D tensor
    of its numel elements (shape [numel], strides [1]), whose element offsets are the ones
    the kernel's loads compute from its base (e.g. a [units, 3] work table read at
    3 * unit + j). The recorded contents are already in that order."""
    for _inp, la in launches:
        for n in metadata:
            rec = la["args"].get(n)
            if not rec or rec.get("kind") != "tensor" or len(rec["shape"]) < 2:
                continue
            shape, strides = rec["shape"], rec["strides"]
            want, acc = [], 1
            for d in reversed(shape):
                want.insert(0, acc)
                acc *= d
            if rec.get("storage_offset", 0) != 0 or (list(strides) != want and acc > 1):
                continue
            rec["shape"], rec["strides"] = [acc], [1]


def _ranks(case: dict, launches: list, annotations: dict, metadata) -> dict:
    """{tensor argument: its KIR rank}, the most dims any launch of the specialization passes
    it with: one compiled kernel may be launched with a pointer argument's tensor of another
    rank (a partials buffer [S, R, C] and [S, R] summed by one flat-indexed kernel), and a
    launch that passes fewer dims is seen with leading dims of extent 1 (_as_rank), which
    hold the same elements. A metadata tensor must be 1-D in every launch, and a tensor whose
    rank differs between launches may not be annotated by dims (segments, row ranges of
    intended_writes, all_rows_of_segments: which rows they name would depend on the launch):
    KirError (error) naming the launches' shapes."""
    shapes: dict = {}
    for inp, la in launches:
        for n, a in la["args"].items():
            if a["kind"] == "tensor":
                shapes.setdefault(n, []).append(
                    (_input_name(inp, la, la["spec"]), a["shape"])
                )
    ranks = {}
    for n, seen in shapes.items():
        # A 0-dim tensor (e.g. a bool flag torch.empty(()))
        # is seen with one dim of extent 1 (_as_rank), as the KIR needs non-empty shapes.
        ranks[n] = max(1, max(len(s) for _i, s in seen))
        bad = [s for _i, s in seen if len(s) != 1]
        if n in metadata and bad:
            raise KirError(f"metadata tensor {n} must be 1-D (shape {bad[0]})")
        if len({len(s) for _i, s in seen}) == 1:
            continue
        rows = [i["name"] for i in [case, *case.get("inputs", [])]
                if isinstance((i.get("intended_writes") or {}).get(n), list)
                or (i.get("intended_writes") or {}).get(n) == "all_rows_of_segments"]  # fmt: skip
        if (annotations.get(n) or {}).get("segments") or rows:
            what = ", ".join(f"{i} {s}" for i, s in seen)
            raise KirError(
                f"tensor {n} has another rank in some launches of the specialization ({what}), "
                "and the case names its rows (segments or intended_writes rows), which would "
                "be another dim in each: split the inputs into cases of one rank",
                kind="error",
            )
    return ranks


def _as_rank(rec: dict, rank: int) -> tuple[list, list]:
    """(shape, strides) of a tensor argument's launch record seen with `rank` dims (_ranks):
    leading dims of extent 1 added as torch's unsqueeze(0) adds them (the stride of the dims
    below it, shape[0] * strides[0])."""
    shape, strides = list(rec["shape"]), list(rec["strides"])
    while len(shape) < rank:
        strides.insert(0, shape[0] * strides[0] if shape else 1)
        shape.insert(0, 1)
    return shape, strides


def _annotations(case: dict, input_names: list, key: str, absent=()) -> dict:
    """Tensor annotations (case-level, overridden per input); one KIR needs one set. The
    annotations of `absent` parameters (not_tensors: no tensors here) do not apply."""
    by_name = {i["name"]: i for i in case["inputs"]}
    sets = [
        {
            t: a
            for t, a in {
                **case.get("tensors", {}),
                **by_name[n].get("tensors", {}),
            }.items()
            if t not in absent
        }
        for n in input_names
    ]
    if any(s != sets[0] for s in sets):
        raise KirError(
            f"inputs {input_names} of spec {key} disagree on tensor annotations",
            kind="error",
        )
    return sets[0]


def _expand(base: dict, protocols, uses_clc: bool, dump: dict, spec: dict, case: dict,
            cluster: tuple, block: tuple) -> list:  # fmt: skip
    """The KIR inputs of one launch input: one per reachable outcome of the protocols' teams
    (_with_protocols), else one per CLC schedule with CLC, else itself."""
    if protocols and uses_clc:
        raise KirError("protocol regions together with CLC (gap: the inputs would need both "
                       "the outcome tables and the CLC schedules)")  # fmt: skip
    if protocols:
        return _with_protocols(base, protocols, case, block)
    if uses_clc:
        resident = dump["num_sms"] * max(
            1, dump["target"]["max_shared_mem"] // max(1, spec["shared_bytes"])
        )
        return [
            _with_clc(base, sched, resident, tuple(cluster))
            for sched in case.get("clc_schedules", CLC_SCHEDULES)
        ]
    return [base]


def _input(
    name: str,
    inp: dict,
    launch: dict,
    params: list,
    tensors: list,
    spec: dict,
    case: dict,
    written: set,
    desc_bases: dict,
    synthetic: dict | None = None,
) -> dict:
    snap = launch["args"]
    ranks = {t["name"]: len(t["shape"]) for t in tensors if t["kind"] == "global"}
    recorded = {r["name"]: r for r in (launch.get("launch") or {}).get("params", ())}
    values = {}
    for p in params:
        pname = p["name"]
        if pname.startswith(
            ("__clc_", "__proto")
        ):  # attached later (_with_clc, _with_protocols)
            continue
        if synthetic and pname in synthetic:  # the PTX translation's (Facts.values)
            values[pname] = int(synthetic[pname])
            continue
        if pname in snap:
            values[pname] = _scalar_value(
                name, p, snap[pname]["value"], recorded.get(pname)
            )
            continue
        base, field_, idx = pname.rsplit(".", 2)
        rank = ranks.get(base, len(snap[base]["shape"]))
        values[pname] = int(_as_rank(snap[base], rank)[field_ != "shape"][int(idx)])
    # Every launch is skipped: host code that read data an earlier launch may write may
    # have computed this launch (its grid, arguments, whether it happens) from stale
    # CPU contents.
    for r in inp["stale_reads"]:
        if r["after"] <= launch["index"]:
            w = r["writers"][0]
            raise KirError(
                f"input {name}: before this launch the host reads data ({r['op']} at {r['loc']}) that "
                f"launch {w['launch']} of {w['kernel']} (argument {w['param']}) may write; the CPU run "
                "skipped that launch, so the host may branch or size this launch differently"
            )
    metadata, shapes = {}, {}
    for t in tensors:
        if "origin" in t:  # a host-encoded tensormap in global memory
            shapes[t["name"]] = _check_global_tensormap(name, t, launch, written)
            continue
        if (
            t["kind"] == "desc" and t["name"] in desc_bases
        ):  # in-kernel descriptor with host-side extents
            base = desc_bases[t["name"]]
            dims = [_host_value(e, values, name) for e in t["shape"] + t["strides"]]
            rank = len(t["shape"])
            _check_extents(name, t["name"], dims[:rank], dims[rank:], base, snap[base])
        rec = snap.get(t["name"])
        if rec is None:  # created in the kernel, or CLC schedule (attached later)
            continue
        shapes[t["name"]] = (
            _as_rank(rec, ranks[t["name"]])[0] if t["name"] in ranks else rec["shape"]
        )
        if rec["kind"] == "desc":
            _check_extents(
                name,
                t["name"],
                rec["shape"],
                rec["strides"],
                "its base tensor",
                rec["base"],
            )
        given = (
            _given_contents(case, inp, t["name"], rec["shape"], rec.get("dtype", ""))
            if t["metadata"]
            else None
        )
        if given is not None:
            metadata[t["name"]] = given
            continue
        if t["metadata"]:
            # (a metadata tensor the kernel writes: Lean checks its loads' elements, KIR
            # change 41; another written tensor over its storage stays a problem)
            mine = {t["name"]} if t.get("metadata_written") else set()
            problem = _metadata_problem(t["name"], launch, written - mine)
            if problem is not None:
                raise KirError(f"input {name}: {problem}")
            metadata[t["name"]] = rec["values"]
    intended = _intended(case, inp, tensors, snap)
    views, rows = _views(name, launch, tensors, written, desc_bases, values, intended)
    if views:
        try:
            intended = ptx_launch.merge_intended(intended, views, rows)
        except ptx_launch.ViewError as e:
            raise KirError(f"input {name}: {e} (kir.md change 31)", kind=e.kind) from e
    return {
        "name": name,
        "params": values,
        "grid": launch["grid"],
        "metadata": metadata,
        # Boolean constexprs are the host-selected flags; integer constexprs (block sizes,
        # window sizes) are compiled into the KIR itself.
        "flags": {k: v for k, v in spec["constexprs"].items() if isinstance(v, bool)},
        "shapes": shapes,
        "intended_writes": intended,
        **({"views": views} if views else {}),
    }


def _scalar_value(input_name: str, param: dict, value, rec: dict | None) -> int:
    """The value in an input of KIR param `param` (name, type) whose launch argument is
    scalar `value` (its snapshot's) and whose launch record entry is `rec`: the bits
    the kernel reads (ptx_launch.record_value: a Triton record's host value packed as
    its type says, so a float parameter's IEEE bits, which a float compare of the param
    compares: frontend/ptx/interp.py _float_compare). A raw-PTX launch's argument is its
    bytes already, as the KIR value (frontend/rawptx/dump.py); one without a record
    entry (a dump without launch records) must be an integer. KirError (error) where
    the bits are unknown."""
    width = int(param["type"][1:])
    try:
        if rec is not None and "bytes" not in rec:
            return ptx_launch.record_value({**rec, "value": value}, width)
        if isinstance(value, int):
            return int(value)
        raise ptx_launch.LaunchError(
            f"{value!r} without a recorded type: its bits are unknown"
        )
    except ptx_launch.LaunchError as e:
        raise KirError(
            f"input {input_name}: scalar parameter {param['name']}: {e}", kind="error"
        ) from e


def _span(t: dict, launch: dict, desc_bases: dict, values: dict,
          input_name: str) -> tuple | None:  # fmt: skip
    """The bytes [lo, hi) of KIR tensor `t`'s elements in a launch, the address of its
    element 0 (a descriptor's: its global address; its base tensor's for a host one, its
    pointer argument's for one the kernel builds, the tensormap's) and its rows (row stride,
    inner dims: (extent, stride) pairs, in elements; row count), or None (no elements, or
    not a launch argument's)."""
    snap = launch["args"]
    if "origin" in t:  # a tensormap the host encoded into global memory
        param = t["origin"]["param"]
        rec = next(p for p in launch["launch"]["params"] if p["name"] == param)[
            "tensormap"
        ]
        kd = ptx_launch.kir_desc(rec, t["elem_bytes"])
        start, shape, strides = rec["address"], kd["shape"], kd["strides"]
    elif t["kind"] == "desc" and t["name"] in desc_bases:  # built in the kernel
        dims = [_host_value(e, values, input_name) for e in t["shape"] + t["strides"]]
        rank = len(t["shape"])
        start = snap[desc_bases[t["name"]]]["data_ptr"]
        shape, strides = dims[:rank], dims[rank:]
    else:
        rec = snap.get(t["name"])
        if rec is None or rec.get("kind") not in ("tensor", "desc"):
            return None
        start = (rec["base"] if rec["kind"] == "desc" else rec)["data_ptr"]
        shape, strides = rec["shape"], rec["strides"]
    if any(int(d) <= 0 for d in shape):
        return None
    e = t["elem_bytes"]
    steps = [(int(d) - 1) * int(st) for d, st in zip(shape, strides)]
    lo = start + sum(x for x in steps if x < 0) * e
    hi = start + (sum(x for x in steps if x > 0) + 1) * e
    rows = (
        (
            int(strides[0]),
            tuple((int(d), int(st)) for d, st in zip(shape[1:], strides[1:])),
            int(shape[0]),
        )
        if strides
        else (1, (), 1)  # a 0-dim tensor: one row
    )
    return lo, hi, start, rows


def _views(input_name: str, launch: dict, tensors: list, written: set, desc_bases: dict,
           values: dict, named: dict | set) -> tuple[dict, dict]:  # fmt: skip
    """The input's `views` (kir.md change 31, launch.views): the written tensors whose
    bytes overlap in the launch, each group a view of the member the input's intended_writes
    (`named`) names, else of its first (a global one, then the lowest address); and the
    rows of those tensors (launch.merge_intended). Refused as launch.views refuses."""
    spans, rows = [], {}
    for t in tensors:
        sp = (
            _span(t, launch, desc_bases, values, input_name)
            if t["name"] in written
            else None
        )
        if sp is not None:
            spans.append((t["name"], None, *sp[:3], t["elem_bytes"],
                          (t["kind"] != "global", sp[2], t["name"])))  # fmt: skip
            rows[t["name"]] = sp[3]
    outputs = {t["name"] for t in tensors if t.get("role") == "output"}
    try:
        return ptx_launch.views(spans, named, outputs), rows
    except ptx_launch.ViewError as e:
        raise KirError(
            f"input {input_name}: {e} (kir.md change 31)", kind=e.kind
        ) from e


def _check_global_tensormap(
    input_name: str, t: dict, launch: dict, written: set
) -> list:
    """The KIR shape of desc `t`, a tensormap the host encoded into global memory (its
    `origin`; frontend/ptx/tma.py _make_global), in a launch, after checking that every
    in-extent element lies in the host storage its global address lies in at the launch
    (the bytes from the address to the storage's end: TMA clips at the extents, so extents
    beyond the allocation would hide out-of-bounds accesses, as _check_extents for host
    descriptors). Refused: a global address in no live host storage, a tensormap an
    earlier launch the CPU run skipped may have written (`stale`: the record would not be
    what the kernel reads), and one in the storage of a tensor the kernel writes
    (`written`: through another pointer into the same allocation; through its own
    pointer the PTX translation refuses it)."""
    param = t["origin"]["param"]
    if stale := launch["stale"].get(param):
        w = stale[0]
        raise KirError(f"input {input_name}: the tensormap {param} points to may hold data "
                       f"that launch {w['launch']} of {w['kernel']} (argument {w['param']}) "
                       "writes before this launch; the CPU run skipped it, so the recorded "
                       "encoding is not what the kernel reads")  # fmt: skip
    blob = launch["args"][param]["storage"]
    for w in sorted(written):
        lo, hi = _arg_storage(launch["args"].get(w))
        if w == param or (lo < blob[1] and blob[0] < hi):
            raise KirError(f"input {input_name}: the tensormap {param} points to lies in the "
                           f"storage of {w}, which the kernel writes")  # fmt: skip
    rec = next(p for p in launch["launch"]["params"] if p["name"] == param)["tensormap"]
    if rec["storage"] is None:
        raise KirError(f"input {input_name}: the global address {rec['address']:#x} of "
                       f"the tensormap {param} points to lies in no live host tensor at "
                       "the launch")  # fmt: skip
    kd = ptx_launch.kir_desc(rec, t["elem_bytes"])
    count = (rec["storage"][1] - rec["address"]) // t["elem_bytes"]
    _check_extents(input_name, t["name"], kd["shape"], kd["strides"],
                   "the host storage its global address lies in",
                   {"shape": [count], "strides": [1]})  # fmt: skip
    return kd["shape"]


def _arg_storage(rec: dict | None) -> tuple:
    """The bytes [lo, hi) of the host storage a launch argument's snapshot holds (a
    descriptor's: its base's), or (0, 0) if it holds none."""
    if rec is None or rec.get("kind") not in ("tensor", "desc"):
        return (0, 0)
    return tuple((rec["base"] if rec["kind"] == "desc" else rec)["storage"])


def float_tensor(case: dict, name: str, dtype: str) -> dict:
    """The PTX policy's float fields of a tensor argument (mem.py): `float` for a
    floating-point dtype, and `float_meta` if the case also gives its contents
    (`metadata_contents`, the case's or an input's; trusted, as for an integer tensor):
    then a scalar load of one of its 16- or 32-bit elements reads its bits (exact float
    comparisons with a constant: interp._float_compare), and every input of the case
    must give them (_input: a float tensor's contents are never recorded)."""
    if not dtype.startswith(("float", "bfloat")):
        return {"float": False}
    srcs = [case] + list(case.get("inputs", []))
    return {"float": True,
            "float_meta": any(name in (src.get("metadata_contents") or {}) for src in srcs)}  # fmt: skip


def _given_contents(case: dict, inp: dict, tensor: str, shape: list, dtype: str = ""):
    """The case's `metadata_contents` of a metadata tensor of `shape` (an input's own, else the
    case's), zero-padded to its elements, or None: the contents an earlier launch of the run
    writes (the dump's CPU run skips it, so the recorded ones are stale), as that launch
    computes them (trusted). A list gives the leading elements; {"at": {index: value}}
    the elements at those indices. A float tensor's values are numbers of its dtype, each
    exactly representable, given as their bits (_float_bits)."""
    got = _given(case, inp, tensor)
    if got is None:
        return None
    numel = 1
    for d in shape:
        numel *= int(d)
    what = f"input {inp['name']}: metadata_contents of {tensor}"
    if isinstance(got, dict):
        at = {int(k): v for k, v in (got.get("at") or {}).items()}
        if set(got) != {"at"} or any(not 0 <= k < numel for k in at):
            raise KirError(f"{what}: an object takes `at`, indices below {numel}",
                           kind="error")  # fmt: skip
        vals = [0] * numel
        for k, v in at.items():
            vals[k] = v
    elif len(got) > numel:
        raise KirError(
            f"{what} has {len(got)} elements, the tensor {numel}", kind="error"
        )
    else:
        vals = list(got) + [0] * (numel - len(got))
    if not dtype.startswith(("float", "bfloat")):
        return [int(v) for v in vals]
    return [
        0 if isinstance(v, int) and v == 0 else _float_bits(v, dtype, what)
        for v in vals
    ]


def _float_bits(v, dtype: str, what: str) -> int:
    """The bits of number v as an element of a float32, float16 or bfloat16 tensor; a
    KirError unless the dtype holds v exactly (or v is nan)."""
    x = float(v)
    if dtype == "float32":
        bits = struct.unpack("<I", struct.pack("<f", x))[0]
        back = struct.unpack("<f", struct.pack("<I", bits))[0]
    elif dtype == "float16":
        bits = struct.unpack("<H", struct.pack("<e", x))[0]
        back = struct.unpack("<e", struct.pack("<H", bits))[0]
    elif dtype == "bfloat16":
        f32 = struct.unpack("<I", struct.pack("<f", x))[0]
        bits, back = (
            f32 >> 16,
            struct.unpack("<f", struct.pack("<I", f32 & 0xFFFF0000))[0],
        )
    else:
        raise KirError(f"{what}: contents of a {dtype} tensor", kind="error")
    if back != x and not (math.isnan(x) and math.isnan(back)):
        raise KirError(f"{what}: {v!r} is no {dtype} value", kind="error")
    return bits


def _given(case: dict, inp: dict, tensor: str) -> list | None:
    """The case's `metadata_contents` of `tensor` for an input (its own, else the case's), as
    the case gives them, or None (_given_contents checks and pads them)."""
    per = next((i for i in case["inputs"] if i["name"] == inp["name"]), {})
    return next((g for src in (per, case)
                 if (g := (src.get("metadata_contents") or {}).get(tensor)) is not None), None)  # fmt: skip


def _intended(case: dict, inp: dict, tensors: list, args: dict) -> dict:
    """The input's intended writes (its own, else the case's). An entry applies only where
    its parameter is a tensor: one of a parameter the launch passes as None or a scalar
    (`args`, the launch's arguments; not_tensors) is dropped. An `unchecked` entry asks for
    no check: one of a tensor that is no output of this KIR (a specialization or cluster
    geometry that never writes it) is dropped."""
    per = next((i for i in case["inputs"] if i["name"] == inp["name"]), {})
    intended = per.get("intended_writes", case.get("intended_writes", {})) or {}
    outputs = {t["name"] for t in tensors if t.get("role") == "output"}
    out = {
        t: v
        for t, v in intended.items()
        if t != "*"
        and args.get(t, {"kind": "tensor"})["kind"] in ("tensor", "desc")
        and (v != "unchecked" or t in outputs)
    }
    if intended.get("*") == "unchecked":
        for t in outputs:
            if t not in out and args.get(t, {"kind": "tensor"})["kind"] in (
                "tensor",
                "desc",
            ):
                out[t] = "unchecked"
    return out


def p0_written(build, *args) -> list | None:
    """The tensors the P0 translation of a specialization writes (its events), or None if
    it refuses: the P0-6 pass's write set where nbar.writes cannot tell it (a store
    through a pointer read back from shared memory, which translate._Bases does not
    follow). Its metadata checks (_metadata_problem: storage shared with a written tensor)
    are made with that set; an unknown write set never makes a tensor metadata.
    `build`: the family's build_ptx, called with `args` and `written_only`."""
    try:
        return build(*args, written_only=True)
    except KirError:
        return None


def _metadata_problem(name: str, launch: dict, written: set) -> str | None:
    """Why tensor `name` of a launch cannot be a metadata tensor of it, whose contents in
    the KIR are the recorded ones (`metadata tensor <name> ...`; _input's KirError puts the
    input first), or None. The checks need nothing but the launch and the kernel's write
    set `written`, so a pass can make them before it translates (build_nb). A view (a
    storage offset) is one too: its recorded contents are its own elements in index order,
    which the kernel reads at element offsets from its data pointer (the argument it
    gets); the storage check below covers the rest of its storage."""
    snap = launch["args"]
    rec = snap[name]
    if "values" not in rec:
        return f"metadata tensor {name} contents were not recorded"
    if rec["shape"][0] > 1 and rec["strides"] != [1]:
        return (
            f"metadata tensor {name} has strides {rec['strides']}: its "
            "contents are recorded in index order, but `load` indices are element offsets"
        )
    stale = launch["stale"].get(name)
    if stale:
        w = stale[0]
        return (
            f"metadata tensor {name} may hold data that launch {w['launch']} "
            f"of {w['kernel']} (argument {w['param']}) writes before this launch (directly or "
            "through host computation); the CPU run skipped it, so the recorded contents are "
            "not what the kernel would read"
        )
    lo, hi = rec["storage"]
    for w in sorted(written):
        wlo, whi = (snap[w]["base"] if snap[w]["kind"] == "desc" else snap[w])[
            "storage"
        ]
        if lo < whi and wlo < hi:
            return f"metadata tensor {name} shares storage with {w}, which the analyzed kernel writes"
    return None


def _host_value(e: dict, values: dict, input_name: str) -> int:
    try:
        return K.evaluate(e, values)
    except ValueError as err:
        raise KirError(f"input {input_name}: {err}") from err


# Descriptor rows (outer index combinations) checked one by one at most.
MAX_CHECKED_ROWS = 1 << 20


def _check_extents(
    input_name: str, desc: str, shape: list, strides: list, base_name: str, base: dict
) -> None:
    """Every in-extent element of a TMA descriptor (element offsets sum c_i * strides_i from
    its global address, the base tensor's data pointer) is an element of the base tensor's
    allocation (kir.md: its elements when the strides do not overlap, else its offset
    span); else a KirError. Layer 2 checks TMA accesses against the descriptor's extents
    (TMA clips there), so extents beyond the allocation would hide out-of-bounds accesses."""
    bad = _outside(shape, strides, base["shape"], base["strides"])
    if bad is not None:
        raise KirError(
            f"input {input_name}: TMA descriptor {desc} (shape {shape}, strides {strides}) has in-extent "
            f"elements outside {base_name} (shape {base['shape']}, strides {base['strides']}), e.g. "
            f"element offset {bad}"
        )


def _outside(shape: list, strides: list, bshape: list, bstrides: list) -> int | None:
    """An element offset of the box {sum c_i s_i : 0 <= c_i < n_i} outside the allocation
    of a tensor (bshape, bstrides), or None. The box is a set of runs (its dims of stride
    1, n_0, n_0 n_1, ... merged), each checked against the run of the allocation it starts in."""
    dims = sorted((s, n) for n, s in zip(shape, strides) if n != 1)
    if any(n <= 0 for _, n in dims):
        return None  # no element
    if any(n <= 0 for n in bshape):
        return 0
    lo = sum(min(0, (n - 1) * s) for s, n in dims)
    hi = sum(max(0, (n - 1) * s) for s, n in dims)
    bdims = sorted((s, n) for n, s in zip(bshape, bstrides) if n != 1)
    span = 0
    for s, n in bdims:
        if s <= span:  # overlapping strides: the allocation is the offset span
            blo = sum(min(0, (m - 1) * t) for t, m in bdims)
            bhi = sum(max(0, (m - 1) * t) for t, m in bdims)
            return lo if lo < blo else hi if hi > bhi else None
        span += (n - 1) * s
    run, k = (
        1,
        0,
    )  # length of the allocation's contiguous runs, and its dims beyond them
    while k < len(bdims) and bdims[k][0] == run:
        run *= bdims[k][1]
        k += 1
    outer_b = bdims[k:][::-1]
    length, j = 1, 0
    while j < len(dims) and dims[j][0] == length:
        length *= dims[j][1]
        j += 1
    outer = dims[j:]
    rows = math.prod(n for _, n in outer)
    if rows > MAX_CHECKED_ROWS:
        raise KirError(
            f"TMA descriptor with {rows} rows: too many to check against its base tensor"
        )
    for c in itertools.product(*(range(n) for _, n in outer)):
        a = sum(ci * s for ci, (s, _) in zip(c, outer))
        r = a
        for s, n in outer_b:
            d = r // s
            if not 0 <= d < n:
                return a
            r -= d * s
        if not 0 <= r < run:
            return a
        if r + length > run:
            return a - r + run
    return None


def _with_clc(
    inp: dict, schedule: str, resident: int, cluster: tuple = (1, 1, 1)
) -> dict:
    """The input with a Cluster Launch Control schedule (ptx/sync.py with_clc)."""
    try:
        return ptx_sync.with_clc(inp, schedule, resident, cluster)
    except ptx_sync.ClcScheduleError as e:
        raise KirError(str(e), kind=e.kind) from e


def _capacity(dump: dict, spec: dict) -> dict:
    """The co-resident capacity of a launch with sync tensors (kir.md change 18) when its
    shared memory fits one CTA per SM (registers cannot lower that: a launchable kernel fits
    one CTA): `num_sms` CTAs; otherwise none (P0-7 leaves a cross-CTA wait undecided)."""
    smem = int(spec.get("shared_bytes") or 0)
    if smem and dump["target"]["max_shared_mem"] // smem == 1:
        return {"capacity": {"ctas": int(dump["num_sms"])}}
    return {}


def _with_protocols(inp: dict, protocols: list, case: dict, block: tuple) -> list:
    """The inputs of one launch with protocol regions (frontend/ptx/proto.py): one per
    reachable outcome vector of every group of every protocol (the product), named
    `<input>@proto:<tensor>:<vector>`, the vector the CTAs' exits group by group (digits in
    linear CTA order, groups by first CTA, separated by `-`). Each carries the table
    `__proto<k>`: per CTA (linear) its exit and live-out values (-1: the CTA does not run the
    region), and the groups as `sync_groups`. Refused: live-outs that are not one integer per
    CTA, more than MAX_PROTOCOL_INPUTS inputs."""
    from ..ptx import proto as PR

    grid = tuple(inp["grid"]) + (1,) * (3 - len(inp["grid"]))
    n = grid[0] * grid[1] * grid[2]
    per_protocol = []
    groups_all: list = []  # the groups synchronize through the region (Input.syncGroups)
    for region, rec in protocols:
        start = next((int(p.get("start", 0)) for p in case.get("protocols", ())
                      if p.get("tensor") == region.tensor), 0)  # fmt: skip
        try:
            groups = PR.agents(rec, grid, inp["params"], inp["metadata"])
            launch = {"grid": grid, "block": tuple(block) or (32, 1, 1), "warp": rec.w0}
            outs = []
            for g in sorted(groups, key=lambda g: g[0].cta):
                ex = PR.explore(region, g, start, launch)
                if ex.stuck:
                    raise PR.ProtocolError(f"the protocol of {region.tensor} can hang by itself "
                                           f"(group of CTAs {[a.cta for a in g]})")  # fmt: skip
                if any(
                    not isinstance(v, int)
                    for vec in ex.outcomes
                    for _e, vals in vec
                    for v in vals
                ):
                    raise PR.ProtocolError(f"a live-out of the protocol region of {region.tensor} is "
                                           "not one integer per CTA (lane-varying, a pointer or data)")  # fmt: skip
                outs.append((g, sorted(ex.outcomes)))
        except PR.ProtocolError as e:
            raise KirError(f"input {inp['name']}: {e}") from e
        cols = 1 + len(region.live_out)
        vecs = []
        for choice in itertools.product(*[o for _, o in outs]):
            table = [-1] * (n * cols)
            label = []
            for (g, _), vec in zip(outs, choice):
                for a, (exit_, vals) in zip(g, vec):
                    table[a.cta * cols] = exit_
                    for j, v in enumerate(vals, 1):
                        table[a.cta * cols + j] = v if isinstance(v, int) else -1
                label.append("".join(str(e) for e, _ in vec))
            vecs.append((f"{region.tensor}:{'-'.join(label)}", table))
        per_protocol.append((region.k, vecs))
        groups_all += [[a.cta for a in g] for g, _ in outs]
    total = 1
    for _k, vecs in per_protocol:
        total *= len(vecs)
    if total > MAX_PROTOCOL_INPUTS:
        raise KirError(f"input {inp['name']}: {total} outcome vectors of its protocol regions, more "
                       f"than {MAX_PROTOCOL_INPUTS} KIR inputs")  # fmt: skip
    out = []
    for combo in itertools.product(*[v for _, v in per_protocol]):
        x = {**inp, "name": inp["name"] + "".join(f"@proto:{lab}" for lab, _ in combo),
             "sync_groups": groups_all}  # fmt: skip
        x["metadata"] = dict(inp["metadata"])
        x["params"] = dict(inp["params"])
        x["shapes"] = dict(inp.get("shapes", {}))
        for (k, _), (_, table) in zip(per_protocol, combo):
            name = f"__proto{k}"
            x["metadata"][name] = table
            x["params"][f"{name}.shape.0"] = len(table)
            x["params"][f"{name}.stride.0"] = 1
            x["shapes"][name] = [len(table)]
        out.append(x)
    return out


def frontend() -> str:
    """The Layer-1 translation LKV_FRONTEND selects: "ptx" (unset, the TLX/Triton
    default) or "legacy"."""
    name = os.environ.get("LKV_FRONTEND") or "ptx"
    if name not in ("legacy", "ptx"):
        raise SystemExit(f"LKV_FRONTEND={name!r}: expected legacy or ptx")
    return name


def translate(dump_path: Path, case: dict) -> dict:
    """KIR (or the error that stopped extraction) for every specialization of a dump,
    and in the PTX translation for its other geometries (geometries: `<spec>@cluster<dims>`,
    or the refused `<spec>@cluster`; the regular KIR is kept either way).

    Writes <name>.kir.json next to dump.json for each one that translates (translate_all's
    P0 pass).
    """
    return _loaded(dump_path, translate_all(dump_path, case, ("p0",)))


def translate_p1(dump_path: Path, case: dict) -> dict:
    """The P1 pass (module doc): {name: P1 KIR, None (nothing to check) or the exception
    that refused it (a refusal of every spec; one that leaves a spec decided is in the
    report, report.json "p1")} per specialization and, with a preferred cluster geometry,
    also for the all-preferred geometry (`<spec>@cluster<dims>`, or `<spec>@cluster`
    refused: the variants of translate, geometries); writes <name>.p1.json for each P1 KIR
    (translate_all's P1 pass)."""
    return _loaded(dump_path, translate_all(dump_path, case, ("p1",)))


def _line(pas: str, name: str, r: Done) -> str:
    """The log line of a task's result, for humans (lkv.py reads report.json)."""
    if pas == "p0":
        if r.kind == "kir":
            return f"[to_kir] {name}: {name}.kir.json ({r.text})"
        return f"[to_kir] {name}: FAILED ({r.kind}): {r.text}"
    if pas == "nb":
        if r.kind == "kir":
            return f"[to_kir] {name}: P0-6 {name}.nb.json ({r.text})"
        return f"[to_kir] {name}: P0-6 FAILED ({r.kind}): {r.text}"
    lines = [f"[to_kir] {name}: P1 ({', '.join(r.p1)}): {name}.p1.json ({r.text})"
             ] if r.kind == "kir" else []  # fmt: skip
    lines += [f"[to_kir] {name}: {'/'.join(e['specs'])} {e['status']}: {e['error']}"
              for e in p1_entries("", r) if e["status"] != "checked"]  # fmt: skip
    return "\n".join(lines)


def events_of(stmts: list):
    """The events of a statement list, nested ones included, in program order."""
    for s in stmts:
        if s["op"] == "event":
            yield s
        for key in ("body", "then", "else"):
            yield from events_of(s.get(key, []))


def summary(kir: dict) -> str:
    counts = {r["name"]: sum(1 for _ in events_of(r["body"])) for r in kir["roles"]}
    roles = ", ".join(
        f"{r['name']}:{r['warps']}w/{counts[r['name']]}ev" for r in kir["roles"]
    )
    return (
        f"roles=[{roles}] static_events={sum(counts.values())} "
        f"tensors={len(kir['tensors'])} barriers={len(kir['barriers'])} "
        f"inputs={len(kir['case']['inputs'])}"
    )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dump", required=True, type=Path)
    ap.add_argument("--case", required=True, type=Path)
    ap.add_argument("--jobs", type=int, default=1,
                    help="processes for the translations (one KIR each: the P0, P0-6 and "
                         "P1 KIRs of every specialization and geometry)")  # fmt: skip
    args = ap.parse_args()
    ptx = frontend() == "ptx"
    if ptx:  # shows in lkv.py's logs/to_kir.log that the switch arrived
        print("[to_kir] LKV_FRONTEND=ptx: translating the PTX", file=sys.stderr)
    case = json.loads(args.case.read_text())
    # P0-6 whatever the translation; P1 in the PTX translation unless LKV_P1=0
    passes = PASSES if ptx and os.environ.get("LKV_P1") != "0" else ("p0", "nb")
    got = translate_all(args.dump, case, passes, args.jobs,
                        lambda pas, name, r: print(_line(pas, name, r), file=sys.stderr),
                        report=True)  # fmt: skip
    sys.exit(
        1 if any(p == "p0" and r.kind != "kir" for (p, _), r in got.items()) else 0
    )


if __name__ == "__main__":
    main()
