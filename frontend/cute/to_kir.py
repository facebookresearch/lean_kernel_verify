# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""to_kir: analyzed CuTe stage + recorded launches -> KIR JSON (references/kir.md).

For every kernel variant (distinct initial MLIR) the host compiled and launched:

  1. parse the stages (generic MLIR, mlir_text.py);
  2. bind the host function's arguments to KIR params (dynamic shape/stride leaves of
     tensor arguments, i32/i64 scalars) and translate the host function: grid, block,
     shared memory, TMA descriptors and every kernel operand as an expression over params;
  3. slice the kernel (slicer.py) and translate it role by role (interp.py), refining
     the warp partition whenever a branch separates warps of a role;
  4. resolve mbarrier addresses into barrier arrays, set `threads_per_issue`, mark
     address arithmetic (`addr`), build tensors, descriptors and the case inputs from the
     recorded launches;
  5. validate with frontend/kir.py and, only if valid, write
     <out>/kir/<Kernel>__<digest>.json;
  6. P1 pass: translate the variant again for the P1 specs into
     <out>/kir/<Kernel>__<digest>.p1.json, the P0 events plus the P1 events of the specs
     it decides (in the PTX translation both P1 specs, translate_p1_ptx: P1-1's tmem,
     tmem_wait and named_bar events with the top-level `tmem`, and P1-2's bulk store
     events with the top-level `p1` and `cta_threads`; in the legacy one P1-1 with the
     P1 slice and op table of ops_tmem.py). The variant's "p1" entries in report.json
     give the P1 KIR and the specs it decides, and why each other spec has none (refused,
     "error", not applicable; one spec's refusal leaves the other's verdicts), also where
     the P0 KIR is invalid (where the variant's inputs are refused, the specs the P1 KIR
     decides are refused with them); the P0 KIR is not affected (`--no-p1` skips the
     pass);
  7. P0-6 pass (named barriers convergent, frontend/ptx/nbar.py): every launched
     variant's PTX, whatever the translation and also where it refused the variant, into
     <out>/kir/<Kernel>__<digest>.nb.json (translate_nb), recorded as the variant's "nb"
     entry in report.json; a variant refused for a preferred cluster (below) has no P0-6
     KIR either.

A construct without an exact translation stops that variant with the op name and its
source location; every outcome is in <out>/kir/report.json, a stopped variant with its
"kind" (`Unsupported.kind`: "gap" for a construct refused by design, "error" for what the
case, the DSL install or LKV must fix). A metadata tensor written by
the analyzed launch itself (or sharing storage with a tensor it writes), or holding data
an earlier (skipped) launch of the run may write, directly or through host computation,
is a hard error too: the KIR would read the recorded contents, not what the kernel
reads. So is a host read, before a launch of the variant, of data an earlier launch may
write (the host may branch or size the launch differently), and a dump made with a CuTe
DSL other than the ones the op table was checked against (ops.DSL_NATIVE). A variant
some launch of which asks for a preferred cluster other than its cluster dims is refused,
its P0-6 KIR too (a gap, preferred_cluster_gap): only the regular geometry would be
checked.

Translation switch: LKV_FRONTEND=ptx, the default (unset or empty), translates each
variant's PTX instead of steps 1-4 (translate_ptx: the PTX core's Facts,
frontend/ptx/translate.py, assembled by PtxVariant with Variant's tensors, inputs, checks
and report: parameters named by the LaunchRecords' jit_params, TMA descriptors as KIR
desc tensors, LLVM's unrolled blocks rerolled into `for`s; KIR `ir` "ptx"; step 6
translates the PTX again with the P1 pass of both P1 specs, translate_p1_ptx);
"legacy" is the translation above. Under DSL 4.4.2 only the PTX's line numbers are trusted
(PTX_LOCS), so a translated variant's report.json entry has "loc_quality": "line_only"
(lkv.py marks the report's lines best effort).

Standalone (no CuTe DSL needed): python3 -I to_kir.py CASE.json [--out DIR]
"""

import argparse
import bisect
import functools
import importlib.util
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
import types
from pathlib import Path
from typing import cast, NamedTuple

if __package__ in (None, ""):  # python3 -I path/to/to_kir.py
    sys.dont_write_bytecode = True  # keep the source tree free of __pycache__
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    __package__ = "cute"  # noqa: A001

from . import (  # noqa: E402
    expr as E,
    layout as L,
    mlir_text,
    ops,
    ops_mem,
    ops_tmem,
    slicer,
)
from .interp import (  # noqa: E402
    CLUSTER_BAR,
    CLUSTER_PARITY,
    Data,
    int_width,
    Kernel,
    Lay,
    Opaque,
    Ptr,
    SplitWarps,
    Translator,
    Unsupported,
    View,
)

assert ops_mem  # registers the memory, TMA, mbarrier and host part of the op table

KIR_PY = Path(__file__).resolve().parents[1] / "kir.py"

TORCH_BITS = {
    "float64": 64, "int64": 64, "float32": 32, "int32": 32, "bfloat16": 16, "float16": 16,
    "int16": 16, "uint8": 8, "int8": 8, "bool": 8, "float8_e4m3fn": 8, "float8_e5m2": 8,
    "float8_e8m0fnu": 8, "float4_e2m1fn_x2": 8,
}  # fmt: skip

# Kernel-stage verifier failures whose op-table meaning does not use the violated
# constraint (stage.py; ops_mem.py bulk_copy_g2s does not use the alignment).
ACCEPTED_FAILURES = {
    "cute_nvgpu.arch.copy.SM90.bulk_copy_g2s": "must be CuTe pointer to global memory with byte alignment",
}


class Variant:
    """One compiled kernel variant and the inputs that launched it."""

    def __init__(self, case: dict, dump: dict, rec: dict, p1: bool = False):
        self.case, self.rec = case, rec
        self.p1 = p1  # the P1 pass: ops_tmem's slice and op table (TMEM events)
        self.spec = ops_tmem.spec_p1 if p1 else ops.spec
        self.dsl_version = dump["dsl"]["version"]
        self.target = dump.get("target", "sm_100")  # (dumps before --target: sm_100)
        self.cls = rec["callable"].rsplit(".", 1)[-1]
        self.notes = case.get("kernels", {}).get(self.cls, {})
        self.src_root = dump["source"]["src"].rstrip("/") + "/"
        self.stage = mlir_text.parse(Path(rec["stage"]).read_text())
        self.host_stage = mlir_text.parse(Path(rec["host_stage"]).read_text())
        self.params: dict = {}  # name -> width
        self.host_args: list = []  # (name, kind, info) per host-function argument
        self.k = Kernel(self.stage, self.src_root, max_iters=int(case.get("max_iters", 4096)),
                        dsl=self.dsl_version, work=self.notes.get("work", {}))  # fmt: skip
        self.k.det = case.get("determinism") is True and not p1

    # ----------------------------------------------------------------- host side
    def host(self, first_args: list) -> dict:
        func = next(
            o for o in self.host_stage.top.regions[0][0].ops if o.name == "func.func"
        )
        hk = Kernel(
            self.host_stage, self.src_root, tensors=self.k.tensors, descs=self.k.descs
        )
        tr = Translator(hk, self.spec, host=True, p1=self.p1)
        tr.cur_loc = hk.user_loc(func) or "host"
        args = self._bind_host_args(func, first_args)
        hk.slice = slicer.Slice(func, ops.effect_operands(tr, ops_mem.HOST_EFFECTS))
        tr.run_block(func.regions[0][0], args)
        if len(tr.launches) != 1:
            raise Unsupported(
                "cuda.launch_ex",
                "host",
                f"{len(tr.launches)} kernel launches in one host function",
            )
        return tr.launches[0]

    def _bind_host_args(self, func, first_args: list) -> list:
        """Host-function arguments in order: the non-constexpr compile arguments (tuples
        flattened, None dropped). The launch passes the same values except the stream
        (the TVM-FFI environment stream is implicit)."""
        block = func.regions[0][0]
        names = [
            leaf
            for p in self.rec["params"]
            if not p["constexpr"]
            for leaf in p["leaves"]
        ]
        types = [self.host_stage.resolve_type(t) for _n, t in block.args]
        launch = iter(_flatten(first_args))
        nlaunch = len(_flatten(first_args))
        nlive = sum(not t.startswith("!cuda.stream") for t in types)
        if len(names) != len(types) or nlaunch != nlive:
            raise Unsupported("func.func", "host", f"{len(types)} host arguments, {len(names)} compile arguments, "
                                                   f"{nlaunch} launch arguments")  # fmt: skip
        values: list[Opaque | View | Data | tuple] = []
        for name, ty in zip(names, types):
            if ty.startswith("!cuda.stream"):
                values.append(Opaque("stream"))
                continue
            arg = next(launch)
            w = int_width(ty)
            if ty.startswith("!cute.memref<"):
                values.append(self._tensor_arg(name, ty, arg))
            elif w in (32, 64):
                self.params[name] = w
                self.host_args.append((name, "scalar", None))
                values.append(E.var(name, w))
            else:
                self.host_args.append((name, "data", None))
                values.append(Data(f"host argument {name} ({ty})"))
        return values

    def _tensor_arg(self, name: str, ty: str, arg: dict):
        bits, space, ltxt = ops.memref_info(ty)
        if space != "gmem" or arg["kind"] != "tensor":
            raise Unsupported(
                "func.func",
                "host",
                f"host argument {name}: {space} memref for a {arg['kind']}",
            )
        if ltxt is None:
            raise Unsupported(
                "func.func",
                "host",
                f"host argument {name}: memref type {ty} has no layout",
            )
        shape, stride = L.parse_layout(ltxt)
        if any(isinstance(x, list) for x in (shape if isinstance(shape, list) else [])):
            raise Unsupported(
                "func.func", "host", f"hierarchical host layout for {name}"
            )
        tbits = TORCH_BITS.get(arg["dtype"])
        if tbits is None or tbits % bits:
            raise Unsupported(
                "func.func",
                "host",
                f"{name}: {arg['dtype']} storage for {bits}-bit elements",
            )
        leaf = (
            lambda pname, x: x if not isinstance(x, L.Dyn) else self._param(pname, x.w)
        )  # noqa: E731
        sh = [leaf(f"{name}_shape{i}", x) for i, x in enumerate(L.leaves(shape))]
        st = [leaf(f"{name}_stride{i}", x) for i, x in enumerate(L.leaves(stride))]
        self.k.tensors[name] = {"bits": bits, "elem_bytes": tbits // 8, "pack": tbits // bits, "shape": sh,
                                "strides": st, "uses": set(), "metadata": False}  # fmt: skip
        self.host_args.append(
            (name, "tensor", {"shape": L.leaves(shape), "stride": L.leaves(stride)})
        )
        lay = Lay(sh, st) if isinstance(shape, list) else Lay(sh[0], st[0])
        return View(Ptr("gmem", name, E.const(0, 64), bits), lay)

    def _param(self, name: str, w: int):
        self.params[name] = w
        return E.var(name, w)

    # --------------------------------------------------------------- kernel side
    def roles(self, launch: dict):
        kop = next(
            (o for o in mlir_text.walk(self.stage.top)
             if o.name == "cuda.kernel" and f'"{launch["kernel"]}"' in o.props.get("sym_name", "")), None)  # fmt: skip
        if kop is None:
            raise Unsupported(
                "cuda.launch_ex", "host", f"kernel {launch['kernel']} not in the stage"
            )
        cfg = dict(launch["cfg"].info)
        kargs = kop.regions[0][0].args
        if len(kargs) != len(launch["args"]):
            raise Unsupported(
                "cuda.launch_ex",
                "host",
                f"{len(launch['args'])} launch operands for {len(kargs)} kernel arguments",
            )
        if not all(E.is_const(b) for b in cfg["block"]):
            raise Unsupported(
                "cuda.launch_cfg.create", "host", "the block size is not a constant"
            )
        block = tuple(b[2] for b in cfg["block"])
        if block[1] != 1 or block[2] != 1 or block[0] % 32:
            raise Unsupported(
                "cuda.launch_cfg.create",
                "host",
                f"block {block} (only (32k, 1, 1) is supported)",
            )
        cluster = tuple(
            x[2] if E.is_const(x) else -1
            for x in cfg.get("cluster", (E.const(1, 32),) * 3)
        )
        if any(c < 1 for c in cluster):
            raise Unsupported(
                "cuda.launch_cfg.cluster_dim",
                "host",
                f"cluster dims {cluster} are not positive constants",
            )
        self.k.block, self.k.cluster, self.k.smem = block, cluster, cfg["smem"]
        effects = ops_tmem.effects_p1() if self.p1 else None
        self.k.slice = slicer.Slice(
            kop, ops.effect_operands(Translator(self.k, self.spec, p1=self.p1), effects)
        )
        todo, roles = [(0, block[0] // 32)], []
        while todo:
            w0, nw = todo.pop(0)
            tr = Translator(self.k, self.spec, w0, nw, p1=self.p1)
            tr.cur_loc = self.k.user_loc(kop) or "unknown"
            try:
                tr.run_block(kop.regions[0][0], launch["args"])
            except SplitWarps as s:
                todo = s.groups + todo
                continue
            if self.k.work:  # work fields are role-level variables, -1 until set
                tr.stmts[:0] = [
                    {
                        "op": "let",
                        "var": f"work_{f}",
                        "expr": E.to_json(E.const(-1, 64)),
                    }
                    for f in self.k.work
                ]
            if (
                tr.uses_cluster_wait
            ):  # the role's first cluster barrier wait is for phase 0
                tr.stmts[:0] = [
                    {
                        "op": "let",
                        "var": CLUSTER_PARITY,
                        "expr": E.to_json(E.const(0, 32)),
                    }
                ]
            roles.append(tr)
        return roles

    def barriers(self, roles: list) -> list:
        """Barrier arrays from the constant init addresses; resolves every event's
        (bar, idx) and sets each role's threads_per_issue."""
        inits, arrays = _barrier_runs(roles)
        arrays = _split_arrays(
            arrays, [u for tr in roles for u in tr.barriers if not u.fixed]
        )
        for tr in roles:
            for u in tr.barriers:
                if not u.fixed:  # a fixed slot's bar and idx are the translator's
                    _resolve_barrier(u, arrays)
            arrive = [u for u in tr.barriers if u.event["ev"] == "arrive"]
            tr.tpi = math.gcd(*[u.issuers or 1 for u in arrive]) if arrive else 1
            for u in arrive:
                if (u.issuers or 1) != tr.tpi:
                    u.event["n"] = (u.issuers or 1) // tr.tpi
        for start, _num, count in arrays:
            if _json_vars(count) - set(self.params):
                raise Unsupported(
                    "nvvm.mbarrier.init.shared",
                    inits[start][1],
                    "mbarrier count is not a host value",
                )
        out = [
            {"name": f"mbar_{s}", "count": c, "num": E.to_json(E.const(n, 32))}
            for s, n, c in arrays
        ]
        if any(u.fixed == CLUSTER_BAR for tr in roles for u in tr.barriers):
            # one arrival per thread of the cluster (interp.Translator.cluster_barrier_event)
            threads = self.k.block[0] * math.prod(self.k.cluster)
            out.append(
                {
                    "name": CLUSTER_BAR,
                    "count": E.to_json(E.const(threads, 32)),
                    "num": E.to_json(E.const(1, 32)),
                }
            )
        return out

    # ---------------------------------------------------------------- assembly
    def mark_segment_offsets(self) -> None:
        """Segment offsets are metadata even if the kernel never reads them."""
        notes = self.notes.get("tensors", {})
        unknown = set(notes) - set(self.k.tensors)
        if unknown:
            raise Unsupported(
                "case",
                "kernels",
                f"{self.cls}: annotated tensors {sorted(unknown)} are not kernel tensors",
                kind="error",
            )
        for note in notes.values():
            seg = note.get("segments")
            if seg and seg["offsets"] in self.k.tensors:
                self.k.tensors[seg["offsets"]]["metadata"] = True

    def check_metadata_writes(self, launches: list, sync=()) -> None:
        """No metadata tensor is written by this kernel, or shares storage bytes with a
        tensor it writes in one of its launches (the KIR reads the recorded contents). A
        sync tensor (`sync`) read as metadata is written only by sync events, which Lean
        orders against those reads (kir.md change 41)."""
        written = {
            n
            for n, t in self.k.tensors.items()
            if t["uses"] & {"gstore", "gatomic"} and n not in sync
        }
        meta = {n for n, t in self.k.tensors.items() if t["metadata"]}
        if meta & written:
            raise Unsupported(
                "case",
                "kernels",
                f"{self.cls} writes its metadata tensors {sorted(meta & written)}",
            )
        for in_name, args in launches:
            spans = {
                name: _byte_span(a)
                for (name, kind, _i), a in zip(self.host_args, _flatten(args))
                if kind == "tensor"
            }
            for m in sorted(meta):
                for w in sorted(written):
                    if _overlap(spans[m], spans[w]):
                        raise Unsupported("case", "kernels", f"{self.cls}, input {in_name}: metadata tensor {m} shares "
                                                             f"storage with the written tensor {w}")  # fmt: skip

    def tensors(self) -> list:
        out = []
        notes = self.notes.get("tensors", {})
        for name, t in self.k.tensors.items():
            if not (t["uses"] or t["metadata"]):
                continue
            if t["metadata"]:  # flat buffer: `load` indices are element offsets
                shape, strides = [self._extent(t)], [E.const(1, 64)]
            else:
                shape, strides = self._storage(t)
            written = bool(t["uses"] & {"gstore", "gatomic"})
            note = notes.get(name, {})
            out.append({
                "name": name, "kind": "global", "elem_bytes": t["elem_bytes"],
                "shape": [E.to_json(x) for x in shape], "strides": [E.to_json(x) for x in strides],
                "segments": note.get("segments"), "role": note.get("role", "output" if written else "input"),
                "metadata": t["metadata"],
            })  # fmt: skip
        for name, d in self.k.descs.items():
            if not d["uses"]:
                continue
            if "bulk" in d:
                t = self.k.tensors[d["bulk"]]
                shape, strides, eb, segments = (
                    [self._extent(t)],
                    [E.const(1, 64)],
                    t["elem_bytes"],
                    None,
                )
            else:
                shape, strides, eb = d["shape"], d["strides"], d["elem_bytes"]
                seg = notes.get(d["base"], {}).get("segments")
                dims = [
                    i
                    for i, td in enumerate(d["tensor_dims"])
                    if seg and td == seg["dim"]
                ]
                segments = {**seg, "dim": dims[0]} if dims else None
            role = notes.get(d.get("base", d.get("bulk")), {}).get("role", "input")
            out.append({
                "name": name, "kind": "desc", "elem_bytes": eb, "shape": [E.to_json(x) for x in shape],
                "strides": [E.to_json(x) for x in strides], "box": d["box"], "segments": segments,
                "role": role, "metadata": False,
            })  # fmt: skip
        return out

    def _storage(self, t):
        """Shape/strides in storage elements (`pack` DSL elements per storage element)."""
        k = t["pack"]
        if k == 1:
            return list(t["shape"]), list(t["strides"])
        sh, st = [], []
        for x, s in zip(t["shape"], t["strides"]):
            unit = E.is_const(s, 1)
            sh.append(E.bin("sdiv", x, E.const(k, E.width(x))) if unit else x)
            st.append(s if unit else E.bin("sdiv", s, E.const(k, E.width(s))))
        return sh, st

    def _extent(self, t):
        """Number of storage elements spanned by the tensor (1 + sum (n-1) * stride)."""
        ext = E.const(1, 64)
        for x, s in zip(*self._storage(t)):
            ext = E.bin(
                "add",
                ext,
                E.bin(
                    "mul",
                    E.bin("sub", E.resize(x, 64), E.const(1, 64)),
                    E.resize(s, 64),
                ),
            )
        return ext

    def inputs(self, launches: list) -> list:
        out = []
        for in_name, args in launches:
            params, meta = {}, {}
            for (name, kind, info), a in zip(self.host_args, _flatten(args)):
                if kind == "scalar":
                    params[name] = int(a["value"])
                elif kind == "tensor":
                    self._tensor_params(name, info, a, params)
                    if self.k.tensors[name]["metadata"]:
                        given = _given_data(self.case, in_name, name, a)
                        if given is not None:
                            meta[name] = given
                        elif "data" not in a:
                            raise Unsupported(
                                "cuda.launch_ex",
                                "host",
                                f"metadata tensor {name} has no recorded contents",
                            )
                        else:
                            meta[name] = a["data"]
            inp = {
                "name": in_name,
                "params": params,
                "metadata": meta,
                "flags": self.rec["flags"],
            }
            if self.notes.get("intended_writes"):
                inp["intended_writes"] = self.notes["intended_writes"]
            out.append(inp)
        return out

    def _tensor_params(self, name, info, a, params) -> None:
        k = self.k.tensors[name]["pack"]
        shape, stride = list(a["shape"]), list(a["stride"])
        if len(shape) != len(info["shape"]):
            raise Unsupported(
                "cuda.launch_ex",
                "host",
                f"{name}: rank {len(shape)} vs host rank {len(info['shape'])}",
            )
        if k != 1:  # in the kernel's (unpacked) element units
            shape = [s * k if st == 1 else s for s, st in zip(shape, stride)]
            stride = [st if st == 1 else st * k for st in stride]
        for kind, leaves, vals in (
            ("shape", info["shape"], shape),
            ("stride", info["stride"], stride),
        ):
            for i, (leaf, v) in enumerate(zip(leaves, vals)):
                if isinstance(leaf, L.Dyn):
                    params[f"{name}_{kind}{i}"] = v
                elif leaf[2] != v:
                    raise Unsupported(
                        "cuda.launch_ex",
                        "host",
                        f"{name}: static {kind} {leaf[2]} but the launch passes {v}",
                    )

    def kir(self, launch: dict, roles: list, barriers: list, inputs: list) -> dict:
        roles = [
            {
                "name": f"warps{tr.w0}_{tr.w0 + tr.nw - 1}",
                "warps": tr.nw,
                "threads_per_issue": tr.tpi,
                "body": tr.stmts,
            }
            for tr in roles
        ]
        obj = self.document(
            "cute-mlir",
            self.target,  # dump.py's CUTE_DSL_ARCH (sm_100a or sm_103a)
            [E.to_json(g) for g in launch["cfg"].get("grid")],
            barriers,
            roles,
            inputs,
        )
        mark_addr(obj)
        return obj

    def document(self, ir, target, grid, barriers, roles, inputs) -> dict:
        elision = self.notes.get("elision_flags", [])
        unknown = sorted(set(elision) - set(self.rec["flags"]))
        if unknown:
            raise Unsupported("case", "kernels", f"{self.cls}: elision_flags {unknown} are not flags of the variant "
                                                 f"({sorted(self.rec['flags'])})", kind="error")  # fmt: skip
        return {
            "kir_version": 1,
            "kernel": self.cls,
            "source": self.rec["callable"].rsplit(".", 1)[0].replace(".", "/") + ".py",
            "ir": ir,
            "target": target,
            "compiler": {"name": "nvidia-cutlass-dsl", "version": self.dsl_version},
            "grid": grid,
            "params": [
                {"name": n, "type": f"i{w}"} for n, w in sorted(self.params.items())
            ],
            **(
                {"cluster": list(self.k.cluster)} if self.k.cluster != (1, 1, 1) else {}
            ),
            "tensors": self.tensors(),
            "barriers": barriers,
            "roles": roles,
            "case": {
                "name": self.case["name"],
                "inputs": inputs,
                **({"elision_flags": elision} if elision else {}),
            },
            **({"determinism": True} if self.case.get("determinism") else {}),
        }


# PTX frontend policy per DSL. Locations: 4.4.2's .loc file numbers are unreliable,
# only lines are trusted; 4.6.1 has a true file table, and the
# instructions of an inline asm block take the block's start loc. The TMA issuing rules
# are gated on the compiler of the variant's cubin instead (_ptxas).
PTX_LOCS = {
    "4.4.2": {"loc_mode": "line_only", "asm_locs": False},
    "4.6.1": {"loc_mode": "file_line", "asm_locs": True},
}


class PtxVariant(Variant):
    """A variant translated from its PTX (LKV_FRONTEND=ptx): the PTX core's
    Facts in Variant's assembly (segment offsets, metadata checks, tensors, inputs). The
    host arguments are the launch's: every tensor argument has `<t>_shape<i>` and
    `<t>_stride<i>` params, whether the DSL made the leaf static or dynamic (the values
    are the launch's either way); the scalar params are the kernel-parameter bytes the PTX
    reads (param<i>, param<i>_<off>) with each launch's LaunchRecord values; each input
    has its launch's grid."""

    def __init__(
        self, case: dict, dump: dict, rec: dict, launched: list, first_args: list
    ):
        self.case, self.rec, self.launched = case, rec, launched
        self.dump_sms = dump.get("num_sms")  # (CLC: _clc_inputs)
        self.clc_tensors: list = []  # Facts.clc: sync.clc_tensors (_clc_inputs)
        self.sync: dict = {}  # Facts.sync: {sync tensor: word bits} (policy gsync)
        self.dsl_version = dump["dsl"]["version"]
        self.cls = rec["callable"].rsplit(".", 1)[-1]
        self.notes = case.get("kernels", {}).get(self.cls, {})
        self.params = {}
        self.descs: dict = {}  # Facts.descs
        self.dims: list = []  # per launch: {tensor: (shape, strides)}
        self.allocs: set = set()  # tensors with a storage span (kir.md change 50)
        # host_args and k.tensors in Variant's form, so that its assembly and
        # _check_provenance read them as they read the legacy translation's (of k only
        # tensors, descs and cluster: nothing is translated with it)
        self.host_args = []
        k = types.SimpleNamespace(tensors={}, descs={}, cluster=(1, 1, 1))
        self.k = cast(Kernel, k)
        for name, a in _named_args(launched, first_args):
            if a["kind"] != "tensor":  # scalars come from the LaunchRecords
                self.host_args.append((name, "data", None))
                continue
            if a["dtype"] not in TORCH_BITS:
                raise Unsupported(
                    "cuda.launch_ex", "host", f"{name}: torch dtype {a['dtype']}"
                )
            rank = len(a["shape"])
            dims = {f: [self._param(f"{name}_{f}{i}", 64) for i in range(rank)]
                    for f in ("shape", "stride")}  # fmt: skip
            self.k.tensors[name] = {"elem_bytes": TORCH_BITS[a["dtype"]] // 8, "pack": 1,
                                    "shape": dims["shape"], "strides": dims["stride"],
                                    "uses": set(), "metadata": False,
                                    "first": {"shape": a["shape"], "strides": a["stride"]}}  # fmt: skip
            self.host_args.append((name, "tensor", None))

    def _tensor_params(self, name, info, a, params) -> None:
        for i, (n, s) in enumerate(zip(a["shape"], a["stride"])):
            params[f"{name}_shape{i}"], params[f"{name}_stride{i}"] = n, s
        if name in self.allocs:  # kir.md change 50: its recorded storage span
            params[f"{name}_alloc_lo"], params[f"{name}_alloc_hi"] = _storage_span(a)

    def assemble(self, facts, table: list, launches: list, records: list) -> dict:
        """The KIR: Facts' roles (LLVM's unrolled blocks rerolled) and barriers, the
        tensors and descriptors they touch, every launch an input with its record's scalar
        values, its descriptors' synthetic params (Facts.values) and its grid."""
        for name, t in facts.tensors.items():
            self.k.tensors[name].update(uses=set(t["uses"]), metadata=t["metadata"])
        self.params.update(facts.params)
        self.k.cluster = facts.cluster
        self.descs = facts.descs
        self.dims = [{n: (a["shape"], a["stride"]) for n, a in _named_args(self.launched, args)
                      if a["kind"] == "tensor"} for _n, args in launches]  # fmt: skip
        self.allocs = {n for n in _storage_allocs(self.launched, launches)
                       if n in self.k.tensors and not self.k.tensors[n]["metadata"]
                       and n not in facts.sync}  # fmt: skip
        for n in self.allocs:
            self.params[f"{n}_alloc_lo"] = self.params[f"{n}_alloc_hi"] = 64
        self.mark_segment_offsets()
        self.check_metadata_writes(launches, set(facts.sync))
        inputs = self.inputs(launches)
        written = {
            n for n, t in self.k.tensors.items() if t["uses"] & {"gstore", "gatomic"}
        }
        order = {n: k for k, (n, _kind, _i) in enumerate(self.host_args)}
        outputs = _written_outputs(self.notes, written)
        for inp, (in_name, args) in zip(inputs, launches):
            named = _named_args(self.launched, args)
            intended = inp.get("intended_writes") or {}
            views = _views(self.cls, in_name, named, written, order, intended, outputs)
            if views:
                inp["views"] = views
                if "intended_writes" in inp:
                    inp["intended_writes"] = _merged_intended(
                        self.cls, in_name, named, intended, views
                    )
        values = facts.values or [{}] * len(records)
        for inp, record, vals in zip(inputs, records, values):
            inp["params"].update(_record_values(table, record, facts.params))
            inp["params"].update(vals)
            inp["grid"] = record["grid"]
        if facts.protocols:
            raise Unsupported("gsync", "protocols", "protocol regions in a CuTe kernel (gap: "
                              "the outcome tables are the TTGIR assembly's)")  # fmt: skip
        self.sync = dict(facts.sync)
        for inp, record in zip(inputs, records) if facts.sync else ():
            # a sync tensor is a workspace, no output; P0-7's co-resident capacity
            # (kir.md change 18) where the shared memory fits one CTA per SM
            if "intended_writes" in inp:  # (a copy: the inputs share the notes' dict)
                inp["intended_writes"] = {t: w for t, w in inp["intended_writes"].items()
                                          if t not in facts.sync}  # fmt: skip
            smem = int(record.get("smem_dynamic") or 0)
            if smem and _ptx("sync").MAX_SHARED_MEM // smem == 1:
                inp["capacity"] = {"ctas": int(self.dump_sms or 0)}
        if facts.clc:  # one input per CLC schedule (ptx/sync.py with_clc)
            inputs = self._clc_inputs(inputs, records, facts.cluster)
        host = {n for n, d in self.descs.items() if d["kind"] != "bulk"}
        roles = [{**{k: r[k] for k in ("name", "warps", "threads_per_issue")},
                  "body": reroll(_innermost_first(r["body"], host))} for r in facts.roles]  # fmt: skip
        grid = [E.to_json(E.const(g, 32)) for g in records[0]["grid"]]
        self.values = values
        doc = self.document("ptx", facts.target, grid, facts.barriers, roles, inputs)
        if (
            facts.representative
        ):  # kir.md change 18: claims on the representative schedule
            doc["representative"] = list(facts.representative)
        return doc | _ptx("translate").notes_top(facts)

    def tensors(self) -> list:
        out = super().tensors()
        # a sync tensor that only sync events name (a work counter only claims touch: no data
        # use, not read as metadata) is declared all the same, as the TTGIR assembly declares
        # every sync tensor (Facts.sync), where Variant.tensors skips a tensor with no use
        have = {t["name"] for t in out}
        for name in self.sync:
            if name in have or name not in self.k.tensors:
                continue
            k = self.k.tensors[name]
            shape, strides = self._storage(k)
            out.append({"name": name, "kind": "global", "elem_bytes": k["elem_bytes"],
                        "shape": [E.to_json(x) for x in shape], "strides": [E.to_json(x) for x in strides],
                        "segments": None, "role": "workspace", "metadata": False})  # fmt: skip
        for t in out:
            w = self.sync.get(t["name"])
            if (
                w
            ):  # kir.md change 18: a sync tensor (Facts.sync, policy gsync); metadata
                # where the kernel also reads words of it plainly (kir.md change 41)
                t.update(
                    role="workspace",
                    segments=None,
                    elem_bytes=w // 8,
                    sync={"width": w},
                )
                if t["metadata"]:
                    t["metadata_written"] = True
            elif (
                t["name"] in self.allocs and t["kind"] == "global" and not t["metadata"]
            ):
                t["alloc"] = [
                    E.to_json(E.var(f"{t['name']}_alloc_{e}", 64)) for e in ("lo", "hi")
                ]
        return (
            out + [self._desc(n, d) for n, d in self.descs.items()] + self.clc_tensors
        )

    def _clc_inputs(self, inputs: list, records: list, cluster: tuple) -> list:
        """The inputs of a kernel that uses CLC (Facts.clc): its tables and their params
        (sync.clc_tensors), and one input per schedule of the case's `clc_schedules`
        (default sync.CLC_SCHEDULES; sync.with_clc), resident CTAs num_sms x the CTAs an
        SM's shared memory holds (the launch's dynamic shared memory)."""
        sync = _ptx("sync")
        self.clc_tensors, params = sync.clc_tensors()
        self.params.update({p["name"]: 64 for p in params})
        out = []
        for inp, record in zip(inputs, records):
            smem = max(1, int(record.get("smem_dynamic") or 0))
            resident = int(self.dump_sms or 0) * max(1, sync.MAX_SHARED_MEM // smem)
            for schedule in self.case.get("clc_schedules", sync.CLC_SCHEDULES):
                try:
                    out.append(sync.with_clc(inp, schedule, resident, tuple(cluster)))
                except sync.ClcScheduleError as e:
                    raise Unsupported("CLC", "host", str(e), kind=e.kind) from e
        return out

    def _desc(self, name: str, d: dict) -> dict:
        """The KIR desc of a Facts descriptor, as Variant.tensors makes the legacy ones: a
        bulk one spans its base (shape its extent, stride 1); a host one has its dims
        innermost first (_innermost_first) and inherits its base's segments on the dim
        that walks the segmented tensor dim in every launch (tma.segment_dims), none if no
        dim does; the role is the base's note."""
        note = self.notes.get("tensors", {}).get(d["base"], {})
        box = d["box"][::-1]
        if d["kind"] == "bulk":
            shape = [E.to_json(self._extent(self.k.tensors[d["base"]]))]
            strides, segments = [E.to_json(E.const(1, 64))], None
        else:
            shape, strides = d["shape"][::-1], d["strides"][::-1]
            segments = self._desc_segments(d, note.get("segments"))
        return {"name": name, "kind": "desc", "elem_bytes": d["elem_bytes"], "shape": shape,
                "strides": strides, "box": box, "segments": segments,
                "role": note.get("role", "input"), "metadata": False}  # fmt: skip

    def _desc_segments(self, d: dict, seg):
        if not seg or d["base"] is None:
            return None
        per = [([_json_value(x, v) for x in d["shape"]], [_json_value(x, v) for x in d["strides"]])
               for v in self.values]  # fmt: skip
        dims = _ptx("tma").segment_dims(per, [ds[d["base"]] for ds in self.dims])
        js = [len(dims) - 1 - j for j, t in enumerate(dims) if t == seg["dim"]]
        return {**seg, "dim": js[0]} if len(js) == 1 else None


def _innermost_first(stmts: list, descs: set) -> list:
    """The role body with the coordinates of every tma_load of the host descriptors
    `descs` innermost first: the CuTe family's KIR desc dims, as the legacy CuTe frontend
    (the CuTe layout's mode order) has them, so its parity footprints (rows: dim 0) are the
    same; the core gives them outermost first (the TTGIR order)."""
    out = []
    for s in stmts:
        s = {
            **s,
            **{
                k: _innermost_first(s[k], descs)
                for k in ("then", "else", "body")
                if k in s
            },
        }
        if s["op"] == "event" and s["ev"] == "tma_load" and s["desc"] in descs:
            s["coords"] = s["coords"][::-1]
        out.append(s)
    return out


def _json_value(e: dict, values: dict):
    """The value of a KIR Expr that is a constant or a param of `values`, else None."""
    return e["v"] if e["e"] == "const" else values.get(e.get("name"))


def _jit_named(table: list, records: list, tensors: dict) -> list:
    """param_table's names refined by the LaunchRecords' jit_params (host_patches.py
    P11), when every record has the same list: a parameter passing a jit tensor leaf
    through names its pointer (a .ptr parameter, or a struct's field at offset 0) by that
    leaf whatever its address (one tensor under two jit names, a zero-length tensor); a
    computed one (a descriptor, a view) keeps only the address candidates it is computed
    from, named if exactly one remains in every record. A computed pointer field left
    unnamed that points inside that one tensor (a view at an element offset that may
    differ per launch: _inside) is named too, with the KIR param `off_param` holding its
    element offset (_record_values; mem.py adds it to the tensor's base). Without
    jit_params (an older dump, or naming failed) the address naming stays."""
    jits = [r.get("jit_params") for r in records]
    if jits[0] is None or any(j != jits[0] for j in jits):
        return table
    for k, (p, j) in enumerate(zip(table, jits[0])):
        if "leaf" in j:
            ptr = p if p["kind"] == "ptr" else p["fields"].get(0)
            if (
                j["leaf"] in tensors
                and ptr is not None
                and ptr.get("kind", "ptr") == "ptr"
            ):
                ptr["name"] = j["leaf"]
            continue
        src = set(j.get("from", ()))
        for off, f in p["fields"].items():
            cands = [[c for c in rf.get("tensor") or () if c["tensor"] in src]
                     for r in records for rf in r["params"][k]["fields"] if rf["off"] == off]  # fmt: skip
            got = {
                frozenset(c["tensor"] for c in cs if c["match"] == "exact")
                for cs in cands
            }
            if f["kind"] != "ptr":
                continue
            if len(got) == 1 and len(names := next(iter(got))) == 1:
                f["name"] = next(iter(names))
            elif f["name"] not in tensors and (inside := _inside(cands)) is not None:
                f["name"], f["off_param"] = inside, f"{p['name']}_{off}.off"
        if p["kind"] == "tensormap":
            got = set()
            for r in records:
                cands = (r["params"][k].get("tensormap") or {}).get("base") or []
                got.add(frozenset(c["tensor"] for c in cands
                                  if c["match"] == cands[0]["match"] and c["tensor"] in src))  # fmt: skip
            if len(got) == 1 and len(names := next(iter(got))) == 1:
                p["base"], p["aliases"] = next(iter(names)), []
    return table


def _inside(cands: list) -> str | None:
    """The tensor a computed pointer field points into (_jit_named): `cands`, per record
    its address candidates among the tensors it is computed from, hold one candidate in
    every record, of the same tensor, at its start or inside it, and inside it in at
    least one; else None (a null pointer, two tensors, an address outside them)."""
    names = {c["tensor"] for cs in cands for c in cs}
    if len(names) != 1 or any(len(cs) != 1 or cs[0]["match"] not in ("exact", "inside")
                              for cs in cands):  # fmt: skip
        return None
    return names.pop() if any(cs[0]["match"] == "inside" for cs in cands) else None


def _named_args(params: list, args: list) -> list:
    """(leaf name, argument) of a launch's arguments in _flatten order: the launch passes
    the jit function's parameters `params` (_launch_params) in order, each a value per
    leaf of its compile-time parameter; constexpr parameters and an explicit stream take
    no host argument. Where host_patches recorded the leaves' positions in the compile
    argument's (named)tuple nesting ("paths"), each launch value is
    the leaf at its position: a field the compile made a constant (a Python bool or enum
    in an arguments tuple: quack's EpilogueArguments.add_to_output, rounding_mode) is a
    compile leaf without a launch value (None in the launch), which _passes_through refuses
    if a kernel parameter passes it through; a launch value at a position where the compile
    argument has no leaf is an error."""
    if len(params) != len(args):
        raise Unsupported("cuda.launch_ex", "host", f"{len(args)} launch arguments for the parameters "
                                                    f"{[p['name'] for p in params]}", kind="error")  # fmt: skip
    out = []
    for p, a in zip(params, args):
        values = _flatten([a])
        if p["constexpr"] or not values:
            continue
        if "paths" in p:  # by position: _flatten_at
            at = dict(zip(map(tuple, p["paths"]), p["leaves"]))
            got = _flatten_at(a)
            stray = [list(q) for q, _ in got if q not in at]
            if stray:
                raise Unsupported("cuda.launch_ex", "host", f"argument {p['name']}: launch values at "
                                                            f"{stray}, where its compile argument has no leaf "
                                                            f"(leaves {p['leaves']} at {p['paths']})")  # fmt: skip
            out += [(at[q], v) for q, v in got]
            continue
        if len(values) != len(p["leaves"]):
            raise Unsupported("cuda.launch_ex", "host", f"argument {p['name']}: {len(values)} launch values "
                                                        f"for the leaves {p['leaves']}")  # fmt: skip
        out += zip(p["leaves"], values)
    if len(out) != len(_flatten(args)):
        raise Unsupported("cuda.launch_ex", "host", f"{len(_flatten(args))} launch values for the "
                                                    f"arguments {[n for n, _ in out]}")  # fmt: skip
    return out


def _launch_params(rec: dict, launches: list, records: list) -> list:
    """The jit function's parameters (host_patches records the compile call's, a TVM-FFI
    environment stream included) that the launches pass, in order: a launch passes no
    value for the environment stream, wherever it sits among the parameters. The skipped
    ones must agree with the LaunchRecords' jit_params: each kernel parameter that passes
    a jit leaf through holds that leaf's launch value in every launch (a tensor's data
    pointer, a scalar's bits; _passes_through). The parameters host_patches marks as the
    environment streams ("env_stream") if it marks any, else the last parameters if they
    agree (a CuTe DSL kernel usually takes its stream last; without jit_params nothing
    can be checked), else the one choice of single-leaf parameters that does (a choice
    whose launch values are no leaves of their parameters does not); none, or several,
    is an error: shifted names bind annotations and metadata to the wrong tensors.
    A launch may also pass no value for the Constexpr parameters (the DSL's compiled
    function takes the runtime values only: `compiled(*ptrs, stream)` after
    `cute.compile(fn, *ptrs, mnk, clusters, stream)`): if no choice
    agrees with every parameter, the same choice is made among the non-constexpr ones."""
    params = rec["params"]
    nargs = len(launches[0][1])
    good = _skip_choices(params, nargs, launches, records)
    if not good and any(p["constexpr"] for p in params):
        params = [p for p in params if not p["constexpr"]]
        good = _skip_choices(params, nargs, launches, records)
    if len(good) != 1:
        why = "several choices" if good else "no choice"
        raise Unsupported("cuda.launch_ex", "host", f"{nargs} launch arguments for {len(rec['params'])} parameters: {why} "
                          "of the skipped ones agrees with the LaunchRecords' jit_params", kind="error")  # fmt: skip
    return [p for k, p in enumerate(params) if k not in good[0]]


def _skip_choices(params: list, nargs: int, launches: list, records: list) -> list:
    """_launch_params' choices of skipped (stream) parameters among `params` that agree
    with the launches and their records."""
    skippable = [
        k for k, p in enumerate(params) if not p["constexpr"] and len(p["leaves"]) == 1
    ]

    def fits(skip: tuple) -> bool:
        kept = [p for k, p in enumerate(params) if k not in skip]
        try:
            return set(skip) <= set(skippable) and all(
                len(args) == len(kept) and _passes_through(_named_args(kept, args), r)
                for (_n, args), r in zip(launches, records)
            )
        except Unsupported:  # a launch value that is no leaf of its parameter
            return False

    streams = tuple(k for k, p in enumerate(params) if p.get("env_stream"))
    trailing = tuple(range(nargs, len(params)))
    if streams:
        return [streams] if fits(streams) else []
    return [trailing] if fits(trailing) else [
        c for c in itertools.combinations(skippable, max(0, len(params) - nargs)) if fits(c)]  # fmt: skip


def _passes_through(named: list, record: dict) -> bool:
    """The launch values `named` (_named_args) agree with the record's jit_params: every
    kernel parameter passing a jit leaf through has a launch value; where the record has
    its bytes (a pointer, a struct's pointer field 0, a scalar), that leaf's value: a
    non-empty tensor's data pointer, an integer's or float's bits."""
    values = dict(named)
    for rp, j in zip(record["params"], record.get("jit_params") or ()):
        if "leaf" not in j or "part" in j:
            continue
        a = values.get(j["leaf"])
        if a is None:
            return False
        if a["kind"] == "tensor":
            ptr = rp if rp["kind"] == "ptr" else next(
                (f for f in rp.get("fields") or () if f["off"] == 0 and f["kind"] == "ptr"), None)  # fmt: skip
            got = (
                None if ptr is None else ptr.get("value")
            )  # None: the record has no bytes
            empty = any(n == 0 for n in a["shape"])
            if (
                got is not None
                and got != a["storage"][0] + a["byte_offset"]
                and not empty
            ):
                return False
        elif a["kind"] == "scalar" and rp["kind"] == "scalar" and "value" in rp:
            if a["type"] == "float":
                try:
                    bits = int.from_bytes(
                        struct.pack({4: "<f", 8: "<d"}[rp["size"]], a["value"]),
                        "little",
                    )
                except (KeyError, OverflowError):
                    return False
            else:
                bits = int(a["value"])
            if (bits - rp["value"]) % (1 << 8 * rp["size"]):
                return False
    return True


def _check_candidates(named: list, record: dict) -> None:
    """The LaunchRecord's address candidates (pointer fields, descriptor bases), which
    host_patches resolves against the launch's tensors under its own reading of the
    arguments, must not give a name _named_args binds to another tensor (another
    storage): that happens when host_patches named the arguments after a skipped stream
    shifted, and the address naming would then bind computed parameters to the wrong
    tensors. Other names (a tuple's positional leaves where the compile call passed a
    namedtuple) name no argument, and no annotation reads them."""
    tensors = {n: a for n, a in named if a["kind"] == "tensor"}
    for p in record["params"]:
        cands = [c for f in p.get("fields") or () for c in f.get("tensor") or ()]
        cands += (p.get("tensormap") or {}).get("base") or []
        for c in cands:
            a = tensors.get(c["tensor"])
            if a is not None and c["storage"] != [
                a["storage"][0],
                a["storage"][0] + a["storage"][1],
            ]:
                raise Unsupported("cuda.launch_ex", "host", f"the LaunchRecord resolves an address to "
                                  f"{c['tensor']}, a name the launch's arguments give another tensor", kind="error")  # fmt: skip


def _record_values(table: list, record: dict, widths: dict) -> dict:
    """The KIR scalar params (param<i>, param<i>_<off>) of one launch: its LaunchRecord's
    parameter bytes, as signed integers of the param's width; a pointer field's
    `off_param` (_jit_named) is its element offset in its tensor."""
    out = {}
    for k, p in enumerate(table):
        rp = record["params"][k]
        fields = {f["off"]: f["value"] for f in rp.get("fields") or ()}
        found = [(p["name"], rp.get("value"))] if p["kind"] == "scalar" else []
        found += [(f["name"], fields[off]) for off, f in p["fields"].items()]
        found += [(f["off_param"], next(c["elem_off"] for rf in rp["fields"] if rf["off"] == off
                                        for c in rf["tensor"] if c["tensor"] == f["name"]))
                  for off, f in p["fields"].items() if f.get("off_param")]  # fmt: skip
        for name, v in found:
            if name in widths:
                w = widths[name]
                out[name] = v - (1 << w) if v >= 1 << (w - 1) else v
    return out


def _ptx(module: str):
    """A module of frontend/ptx, this package's sibling (a top-level package when this
    file runs standalone)."""
    parent = (__package__ or "").rpartition(".")[0]
    return importlib.import_module(
        f"{parent}.ptx.{module}" if parent else f"ptx.{module}"
    )


def _ptx_pass(case: dict, dump: dict, recs: list, launches: list, las: list) -> tuple:
    """(PtxVariant, PTX text, entry function, LaunchRecords, param table, parsed module,
    the core's policy) for a translation of the variant compiled by `recs` (one
    initial-MLIR digest) from its PTX and the LaunchRecords of its launches `las` (named in
    `launches`): translate_ptx's and translate_p1_ptx's."""
    T, anchors = _ptx("translate"), _ptx("anchors")
    locs = PTX_LOCS.get(dump["dsl"]["version"])
    if locs is None:
        raise Unsupported("dump", "dsl", f"CuTe DSL {dump['dsl']['version']}: the PTX frontend knows the "
                                         f"locations of {sorted(PTX_LOCS)}", kind="error")  # fmt: skip
    v, text, fn, records, table, module = _ptx_variant(case, dump, recs, launches, las)
    work = v.notes.get("work", {})
    try:
        sites, _notes = anchors.resolve(
            work, "cute", fn, [dump["source"]["src"]], locs["loc_mode"]
        )
    except anchors.AnchorError as e:
        raise Unsupported("case", "work", str(e), kind="error") from e
    notes = v.notes.get("tensors", {})
    per = T.per_fields(notes)
    pol = T.policy("cute", src_root=dump["source"]["src"], params=table, **locs, ptxas=_ptxas(recs[0]),
                   tensors={n: {"elem_bytes": t["elem_bytes"], **t["first"]} for n, t in v.k.tensors.items()},
                   max_iters=int(case.get("max_iters", 4096)),
                   work={"fields": list(work), "mode": "each", "per": per, "sites": sites})  # fmt: skip
    return v, text, fn, records, table, module, pol


def _p0_written(case: dict, dump: dict, recs: list, launches: list, las: list):
    """The tensors the P0 translation of the variant writes (its events), or None if it
    refuses: the P0-6 pass's write set where nbar.writes cannot tell it (as the TTGIR
    hook's to_kir.p0_written); its metadata checks are made with it."""
    try:
        v, text, fn, records, table, module, pol = _ptx_pass(
            case, dump, recs, launches, las
        )
    except Unsupported:
        return None
    facts = _ptx("translate").translate(text, fn.name, records, pol, module)
    return None if facts.refusals else sorted(facts.written)


def translate_ptx(case: dict, dump: dict, recs: list, launches: list, las: list):
    """(PtxVariant, KIR) of the variant compiled by `recs` from its PTX (_ptx_pass)."""
    v, text, fn, records, table, module, pol = _ptx_pass(
        case, dump, recs, launches, las
    )
    T = _ptx("translate")
    pol["det"] = case.get("determinism") is True  # kir.md change 51: the P2 facts
    facts = T.translate(text, fn.name, records, pol, module)
    if facts.refusals:
        where = Path(recs[0]["ptx"]["file"]).name
        refusal = facts.refusals[0]
        raise Unsupported("PTX", where, refusal["msg"], kind=refusal["kind"])
    return v, v.assemble(facts, table, launches, records) | T.p0_top(facts)


def _ptxas(rec: dict) -> str | None:
    """The version of the compiler that built a compile's cubin (its .note.nv.tkinfo: the
    DSL's embedded PTX compiler), which gates the PTX frontend's TMA issuing rules
    (frontend/ptx/tma.py ISSUE_PTXAS); None without a readable cubin."""
    cubin = rec.get("ptx", {}).get("cubin")
    try:
        return _ptx("tma").tkinfo_version(Path(cubin).read_bytes()) if cubin else None
    except OSError:
        return None


def _nb_plain(dump: dict, host_args: list, launches: list, T, case: dict) -> frozenset:
    """translate.plain_tensors of a variant's launches (`launches`: (input, arguments)),
    for the P0-6 write set (translate_nb): integer tensors with recorded contents (`data`)
    holding no address, which no earlier launch of the run may write (a tensor whose
    "sources" an earlier launch may address, any of its tensor arguments or storages its
    integer arguments point into, may hold what that launch writes, which the CPU run
    skipped), or whose contents the case gives (`metadata_contents`, _given_data)."""
    may = [dict.fromkeys(_writes(None, la), la.get("kernel", "?"))
           for inp in dump["inputs"] for la in inp["launches"]]  # fmt: skip
    snaps, stale = [], []
    for n, la_args in launches:
        snap, old = {}, set()
        for (name, kind, _i), a in zip(host_args, _flatten(la_args)):
            if kind != "tensor" or a.get("kind") != "tensor":
                continue
            lo, size = a["storage"]
            given = _given_data(case, n, name, a)
            data = given if given is not None else a.get("data")
            snap[name] = {"kind": "tensor", "storage": [lo, lo + size],
                          **({"values": data} if data is not None else {})}  # fmt: skip
            if given is None and _writer(a.get("sources") or [], may):
                old.add(name)
        snaps.append(snap)
        stale.append(old)
    return T.plain_tensors(snaps, stale)


def ptx_writer(case: dict, dump: dict, recs: list, launches: list, las: list):
    """A PtxVariant whose written tensors are the PTX write set (translate.writes) of a
    variant translate_ptx refused, for _check_provenance; None if the PTX does not bound
    them (then every argument of its launches may be written, as for the legacy
    translation's refusals)."""
    try:
        v, text, fn, records, table, module = _ptx_variant(
            case, dump, recs, launches, las
        )
    except Unsupported:
        return None
    written = _ptx("translate").writes(text, fn.name, table, module=module)
    if written is None:
        return None
    for name in written:
        v.k.tensors[name]["uses"].add("gstore")
    return v


def translate_p1_ptx(
    case: dict, dump: dict, recs: list, launches: list, las: list
) -> tuple:
    """(P1 KIR or None, {spec: (kind, text)}) of a variant (to_kir step 6): its PTX
    translated again by the P1 pass of both P1 specs (frontend/ptx/translate.py
    translate_p1: kind "kir", "none", "gap" or "error" per spec, a refusal's text prefixed
    `PTX at <file>.ptx: `); the KIR, with the top-level fields of the specs it decides
    (translate.p1_top), is None if it decides none. A PTX without tcgen05 instructions and
    bulk stores is not translated again."""
    T, specs = _ptx("translate"), _ptx("p1specs")
    text = Path(recs[0]["ptx"]["file"]).read_text()
    if "tcgen05." not in text and not T._BULK_STORE.search(text):
        return None, {s: ("none", specs.NONE[s]) for s in specs.SPECS}
    v, text, fn, records, table, module, pol = _ptx_pass(
        case, dump, recs, launches, las
    )
    facts, results = T.translate_p1(text, fn.name, records, pol, module)
    where = Path(recs[0]["ptx"]["file"]).name
    results = {s: (k, f"PTX at {where}: {t}" if k in ("gap", "error") else t)
               for s, (k, t) in results.items()}  # fmt: skip
    if facts is None:
        return None, results
    obj = v.assemble(facts, table, launches, records) | T.p1_top(facts)
    obj.pop("determinism", None)  # (a P0 KIR only, kir.md change 51)
    return obj, results


def translate_nb(case: dict, dump: dict, recs: list, launches: list, las: list,
                 path: Path, exclude: frozenset = frozenset()) -> dict:  # fmt: skip
    """The P0-6 KIR of a variant (frontend/ptx/nbar.py) from its PTX, whatever the
    translation, written to `path`: its report entry, {"status": "checked", "kir"} or
    {"status": "refused" | "error", "error"} (refused as the P0 KIR is for a preferred
    cluster, preferred_cluster_gap). Integer loads of 1-D contiguous tensors whose
    contents every launch recorded (or the case gives, `metadata_contents`), that the
    kernel never writes and that share no storage with a tensor it writes, are exact
    metadata loads (flat buffers, as in the P0 translation), except those of the tensors
    `exclude` names (data an earlier launch may write: run's _nb_recheck translates a
    variant again without them): the pass's write set (nbar.writes) is known before the
    pass, so it runs once, on the PTX parsed once."""
    gap = preferred_cluster_gap(las)
    if gap is not None:  # one geometry would be checked, as for the P0 KIR
        return {"status": "refused", "error": gap}
    nbar, T = _ptx("nbar"), _ptx("translate")
    locs = PTX_LOCS.get(dump["dsl"]["version"])
    if locs is None:
        return {"status": "error", "error": f"CuTe DSL {dump['dsl']['version']}: the PTX "
                                            f"frontend knows the locations of {sorted(PTX_LOCS)}"}  # fmt: skip
    try:
        v, text, fn, records, table, module = _ptx_variant(
            case, dump, recs, launches, las
        )
        args = [{n: a for (n, kind, _i), a in zip(v.host_args, _flatten(la_args)) if kind == "tensor"}
                for _n, la_args in launches]  # fmt: skip
        args = [{n: _with_given(case, ln, n, a) for n, a in got.items()}
                for (ln, _a), got in zip(launches, args)]  # fmt: skip
        pol = T.policy("cute", src_root=dump["source"]["src"], params=table, **locs,
                       tensors={n: {"elem_bytes": t["elem_bytes"], **t["first"]}
                                for n, t in v.k.tensors.items()},
                       max_iters=int(case.get("max_iters", 4096)))  # fmt: skip
        plain = _nb_plain(dump, v.host_args, launches, T, case)
        pol["nb_written"] = nbar.writes(text, fn.name, table, module, plain)
        if pol["nb_written"] is None:  # (unknown from the PTX alone: _p0_written)
            pol["nb_written"] = _p0_written(case, dump, recs, launches, las)
        written = set(pol["nb_written"] or ())
        pol["nb_meta"] = frozenset(n for n in args[0] if n not in exclude and all(
            n in a and "data" in a[n] and len(a[n]["shape"]) == 1
            and (a[n]["shape"][0] <= 1 or list(a[n]["stride"]) == [1])
            and not any(_overlap(_byte_span(a[n]), _byte_span(a[w])) for w in written & set(a))
            for a in args))  # fmt: skip
        facts = nbar.translate(text, fn.name, records, pol, module)
        if facts.refusals:
            r = facts.refusals[0]
            return {
                "status": "error" if r["kind"] == "error" else "refused",
                "error": r["msg"],
            }
        obj, wobj = _nb_documents(
            facts, (case, dump, recs, launches, records, args, table)
        )
    except Unsupported as e:
        return {"status": "error" if e.kind == "error" else "refused", "error": str(e)}
    except Exception as e:  # noqa: BLE001 - the P0-6 pass must never stop the P0 KIR
        return {"status": "error", "error": f"P0-6 pass: {type(e).__name__}: {e}"}
    errors = validate(obj)
    if errors:
        return {"status": "error",
                "error": "invalid P0-6 KIR (frontend/kir.py): " + "; ".join(errors[:20])}  # fmt: skip
    path.write_text(json.dumps(obj, separators=(",", ":")))
    if wobj is None:
        return {"status": "checked", "kir": str(path)}
    wpath = path.with_name(path.name.removesuffix(".nb.json") + ".nbw.json")
    wpath.write_text(json.dumps(wobj, separators=(",", ":")))
    return {"status": "checked", "kir": str(path), "witness": str(wpath)}


def _with_given(case: dict, launch: str, name: str, a: dict) -> dict:
    """A tensor argument with the contents the case gives it (_given_data) as its `data`."""
    given = _given_data(case, launch, name, a) if a.get("kind") == "tensor" else None
    return a if given is None else {**a, "data": given}


def _nb_documents(facts, what: tuple) -> tuple:
    """translate_nb's P0-6 KIR and witness KIR (None without one: a witness KIR that cannot be
    made or is invalid is none, the P0-6 KIR's `nbar.witness_why` says why, and the P0-6 KIR
    stands)."""
    obj, wobj = _nb_document(facts, what), None
    if facts.witness is not None:
        try:
            wobj = _nb_document(facts.witness, what, witness=True)
        except (Unsupported, KeyError) as e:
            obj["nbar"]["witness_why"] = f"the witness KIR cannot be made: {e}"
            return obj, None
        errors = validate(wobj)
        if errors:
            obj["nbar"]["witness_why"] = ("invalid witness KIR (frontend/kir.py): "
                                          + "; ".join(errors[:5]))  # fmt: skip
            wobj = None
    return obj, wobj


def _nb_document(facts, what: tuple, witness: bool = False) -> dict:
    """translate_nb's KIR of the barrier pass's Facts, or of its witness pass's (`witness`,
    kir.md change 23: its sync tensors flat, of the length every launch gives them, `sync`
    width; Unsupported if a sync tensor is not contiguous)."""
    nbar = _ptx("nbar")
    case, dump, recs, launches, records, args, table = what
    sync = facts.sync if witness else {}
    tensors = [{"name": n, "kind": "global", "elem_bytes": eb,
                "shape": [{"e": "var", "w": 64, "name": f"{n}.nb_len"}],
                "strides": [{"e": "const", "w": 64, "v": 1}], "segments": None,
                "role": "input", "metadata": True} for n, eb in facts.meta.items()
               if n not in sync]  # fmt: skip
    # a sync tensor also read as metadata: one tensor, `metadata_written` (kir.md change 41)
    tensors += [{"name": n, "kind": "global", "elem_bytes": w // 8,
                 "shape": [{"e": "var", "w": 64, "name": f"{n}.nb_len"}],
                 "strides": [{"e": "const", "w": 64, "v": 1}], "segments": None,
                 "role": "workspace", "metadata": n in facts.meta, "sync": {"width": w}}
                | ({"metadata_written": True} if n in facts.meta else {})
                for n, w in sync.items()]  # fmt: skip
    flat = [t["name"] for t in tensors]
    lens = [{n: _flat_len(a, n) for n in flat} for a in args]
    tparams = {f"{n}.nb_len": 64 for n in flat}
    inputs = [{"name": n, "grid": r["grid"], "flags": recs[0].get("flags", {}),
               "params": {**_record_values(table, r, facts.params),
                          **{f"{m}.nb_len": k for m, k in ln.items()}},
               "metadata": {m: list(a[m]["data"]) for m in facts.meta}}
              for (n, _a), r, a, ln in zip(launches, records, args, lens)]  # fmt: skip
    return nbar.document(facts, recs[0]["callable"].rsplit(".", 1)[-1],
                         recs[0]["callable"].rsplit(".", 1)[0].replace(".", "/") + ".py",
                         case["name"], inputs,
                         {"name": "nvidia-cutlass-dsl", "version": dump["dsl"]["version"]},
                         tensors, tparams, witness=witness)  # fmt: skip


def _flat_len(args: dict, name: str) -> int:
    """The element count of a launch's tensor `name`, which the P0-6 KIRs index flat:
    its recorded contents' (a metadata tensor), else its shape's if it is contiguous."""
    a = args[name]
    if "data" in a:
        return len(a["data"])
    shape, stride, want = list(a["shape"]), list(a["stride"]), 1
    for d, st in reversed(list(zip(shape, stride))):
        if d > 1 and st != want:
            raise Unsupported("P0-6 witness KIR", name, f"sync tensor {name} is not "
                              f"contiguous (shape {shape}, strides {stride})")  # fmt: skip
        want *= d
    return want


def _ptx_variant(case: dict, dump: dict, recs: list, launches: list, las: list):
    """(PtxVariant, PTX text, parsed entry, LaunchRecord per launch, param_table, parsed
    PTX module: the passes take it instead of parsing the text again)."""
    T, parse = _ptx("translate"), _ptx("parse")
    rec = recs[0]
    if len({c.get("ptx", {}).get("sha256") for c in recs}) != 1 or "ptx" not in rec:
        raise Unsupported("dump", "ptx", f"no single PTX for the variant ({rec.get('ptx_error', 'differing PTX')})",
                          kind="error")  # fmt: skip
    records = []
    for (name, _args), la in zip(launches, las):
        got = la.get("launch_records", [])
        if la.get("capture_error") or len(got) != 1:
            raise Unsupported("cuda.launch_ex", "host", f"input {name}: "
                              f"{la.get('capture_error') or f'{len(got)} launch records'}", kind="error")  # fmt: skip
        records.append(got[0])
    text = Path(rec["ptx"]["file"]).read_text()
    try:
        module = parse.parse(text)
        fn = module.function(records[0]["entry"])
    except (parse.PtxSyntaxError, KeyError) as e:
        raise Unsupported("PTX", Path(rec["ptx"]["file"]).name, f"{type(e).__name__}: {e}",
                          kind="error") from e  # fmt: skip
    launched = _launch_params(rec, launches, records)
    for (_n, args), r in zip(launches, records):
        _check_candidates(_named_args(launched, args), r)
    v = PtxVariant(case, dump, rec, launched, launches[0][1])
    v.notes = _entry_notes(v.notes, records[0]["entry"])
    leaves = [x for p in rec["params"] if not p["constexpr"] for x in p["leaves"]]
    table = _jit_named(T.param_table(records, "cute", fn, leaves), records, v.k.tensors)
    return v, text, fn, records, table, module


def _written_outputs(notes: dict, written: set) -> set:
    """The written tensors that are outputs, as Variant.tensors gives their roles: a written
    tensor is an output unless the case's notes annotate another role (a workspace)."""
    ann = notes.get("tensors", {})
    return {n for n in written if ann.get(n, {}).get("role", "output") == "output"}


def _views(cls: str, in_name: str, named: list, written: set, order: dict,
           intended: dict, outputs: set | None = None) -> dict:  # fmt: skip
    """An input's `views` (kir.md change 31, launch.views): the written jit tensors of its
    launch (`named`, _named_args) whose bytes overlap in one storage (one host tensor under
    several jit names, or views of one buffer), each group a view of the one the case's
    intended_writes names, else of the first by address, then jit order (`order`). A TMA
    store is a footprint on its base tensor (the PTX translation's "footprint" mode), so a
    descriptor needs none. Refused as launch.views refuses."""
    launch = _ptx("launch")
    spans = []
    for name, a in named:
        sp = _byte_span(a) if a["kind"] == "tensor" and name in written else None
        if sp is not None:
            spans.append((name, sp[0], sp[1], sp[2], a["byte_offset"], TORCH_BITS[a["dtype"]] // 8,
                          (a["byte_offset"], order.get(name, 0))))  # fmt: skip
    try:
        return launch.views(spans, intended, outputs)
    except launch.ViewError as e:
        raise Unsupported("case", "kernels", f"{cls}, input {in_name}: {e} (kir.md change 31)",
                          kind=e.kind) from e  # fmt: skip


def _merged_intended(
    cls: str, in_name: str, named: list, intended: dict, views: dict
) -> dict:
    """The input's intended_writes with each view's own entry merged into its root's
    (launch.merge_intended; rows from the jit tensors' shapes and strides)."""
    launch = _ptx("launch")
    rows = {name: (int(a["stride"][0]), tuple(zip(map(int, a["shape"][1:]), map(int, a["stride"][1:]))),
                   int(a["shape"][0]))
            for name, a in named if a["kind"] == "tensor" and a["shape"]}  # fmt: skip
    try:
        return launch.merge_intended(intended, views, rows)
    except launch.ViewError as e:
        raise Unsupported("case", "kernels", f"{cls}, input {in_name}: {e} (kir.md change 31)",
                          kind=e.kind) from e  # fmt: skip


def _byte_span(a: dict):
    """(storage block, first byte, end byte) a tensor argument can address; None if empty."""
    if any(n == 0 for n in a["shape"]):
        return None
    eb = TORCH_BITS[a["dtype"]] // 8
    lo = sum(min(0, (n - 1) * st) for n, st in zip(a["shape"], a["stride"]))
    hi = sum(max(0, (n - 1) * st) for n, st in zip(a["shape"], a["stride"]))
    return a["storage"][0], a["byte_offset"] + lo * eb, a["byte_offset"] + (hi + 1) * eb


def _overlap(x, y) -> bool:
    return (
        x is not None and y is not None and x[0] == y[0] and x[1] < y[2] and y[1] < x[2]
    )


def _flatten_at(a: dict, path: tuple = ()) -> list:
    """(index path, value) of _flatten([a]), in its order: the positions of the values in
    the argument's tuple nesting (host_patches._leaves_at)."""
    if a["kind"] == "tuple":
        return [x for i, item in enumerate(a["items"]) for x in _flatten_at(item, path + (i,))]  # fmt: skip
    if a["kind"] == "none" or (a["kind"] == "opaque" and a.get("type") == "CUstream"):
        return []
    return [(path, a)]


def _flatten(args: list) -> list:
    """Launch arguments in host-function order: tuples flattened, None dropped, and an
    explicit `cuda.CUstream` dropped (the host function's stream argument takes no launch
    value: a kernel uses the TVM-FFI environment stream or passes its stream explicitly)."""
    out = []
    for a in args:
        if a["kind"] == "tuple":
            out += _flatten(a["items"])
        elif a["kind"] == "opaque" and a.get("type") == "CUstream":
            continue
        elif a["kind"] != "none":
            out.append(a)
    return out


def _json_vars(e) -> set:
    """Variable names in a KIR Expr."""
    if e.get("e") == "var":
        return {e["name"]}
    out = set()
    for k in ("a", "b", "c"):
        if isinstance(e.get(k), dict):
            out |= _json_vars(e[k])
    for x in e.get("index", []):
        out |= _json_vars(x)
    return out


def _linear(e):
    """e = c + sum k_i * t_i (exact in wrapping i64 arithmetic) -> (c, [(k_i, t_i)])."""
    if E.is_const(e):
        return e[2], []
    if e[0] == "bin" and e[2] in ("add", "sub"):
        ca, ta = _linear(e[3])
        cb, tb = _linear(e[4])
        if e[2] == "sub":
            cb, tb = -cb, [(-k, t) for k, t in tb]
        return ca + cb, ta + tb
    if e[0] == "bin" and e[2] in ("mul", "shl") and E.is_const(e[4]):
        f = e[4][2] if e[2] == "mul" else 1 << e[4][2]
        c, ts = _linear(e[3])
        return c * f, [(k * f, t) for k, t in ts]
    return 0, [(1, e)]


def _barrier_runs(roles: list):
    """({init address: (count, loc, site)}, [[start byte, num, count]]): the initialized
    barriers and their runs, consecutive 8-byte barriers initialized at one site (source
    frames and enclosing op, interp.BarrierUse) with one count."""
    inits = {}
    for tr in roles:
        for u in tr.barriers:
            for a in () if u.fixed else u.inits:
                count = u.event["count"]
                if inits.setdefault(a, (count, u.loc, u.site))[0] != count:
                    raise Unsupported(
                        "nvvm.mbarrier.init.shared",
                        u.loc,
                        f"smem+{a} initialized with two counts",
                    )
    arrays = []
    for a in sorted(inits):
        count, _loc, site = inits[a]
        last = arrays[-1] if arrays else None
        if (
            last
            and last[0] + 8 * last[1] == a
            and last[2] == count
            and inits[last[0]][2] == site
        ):
            last[1] += 1
        else:
            arrays.append([a, 1, count])
    return inits, arrays


def _resolve_barrier(u, arrays: list) -> None:
    """Set the event's bar and idx: address `C + sum k_i t_i` in the array holding the
    constant part of the address with let-bound index variables expanded (an index `v`
    bound to `stage + 29` names the array of slot 29), idx `(C - start)/8 + sum
    (k_i/8) t_i`."""
    c, terms = _linear(u.addr)
    cb = _constant_part(u.base) if u.base is not None else c
    arr = next((x for x in arrays if x[0] <= cb < x[0] + 8 * x[1]), None)
    if arr is None:
        raise Unsupported(
            u.event["ev"], u.loc, f"smem+{cb} is not an initialized mbarrier"
        )
    if (c - arr[0]) % 8 or any(k % 8 for k, _t in terms):
        raise Unsupported(
            u.event["ev"],
            u.loc,
            "mbarrier address is not a multiple of 8 bytes from its array",
        )
    idx = E.const((c - arr[0]) // 8, 64)
    for k, t in terms:
        idx = E.bin("add", idx, E.bin("mul", t, E.const(k // 8, 64)))
    u.event["bar"] = f"mbar_{arr[0]}"
    u.event["idx"] = E.to_json(E.trunc(idx, 32))


def _split_arrays(arrays: list, uses: list) -> list:
    """Split each run of barriers (one call site, one count) into the barrier arrays its
    uses index: a use with a dynamic index keeps together the slots its address may take
    (interval of the address with let-bound index variables expanded); a run with a use
    whose range is unknown, or leaves the run, stays whole. Slots only constant addresses
    name become arrays of one."""
    cuts = [set(range(1, num)) for _start, num, _count in arrays]
    for u in uses:
        if not _linear(u.addr)[1]:
            continue  # a constant address
        base = u.base if u.base is not None else u.addr
        cb = _constant_part(base)
        i = next(
            (j for j, (st, n, _c) in enumerate(arrays) if st <= cb < st + 8 * n), None
        )
        if i is None:
            continue  # reported when the address is resolved
        start, num, _count = arrays[i]
        rng = E.interval(base)
        if rng is None or rng[0] < start or rng[1] >= start + 8 * num:
            cuts[i] = set()
        else:
            cuts[i] -= set(range((rng[0] - start) // 8 + 1, (rng[1] - start) // 8 + 1))
    out = []
    for (start, num, count), cs in zip(arrays, cuts):
        bounds = [0, *sorted(cs), num]
        out += [[start + 8 * a, b - a, count] for a, b in zip(bounds, bounds[1:])]
    return out


def _constant_part(e) -> int:
    """The constant c of e = c + sum k_i * t_i, looking through integer casts (which is
    exact without wrapping): it picks the barrier array of an address only, the index
    itself is computed from _linear of the unexpanded address."""
    if e[0] in ("ext", "trunc"):
        return _constant_part(e[3] if e[0] == "ext" else e[2])
    if E.is_const(e):
        return e[2]
    if e[0] == "bin" and e[2] in ("add", "sub"):
        a, b = _constant_part(e[3]), _constant_part(e[4])
        return a + b if e[2] == "add" else a - b
    if e[0] == "bin" and e[2] in ("mul", "shl") and E.is_const(e[4]):
        f = e[4][2] if e[2] == "mul" else 1 << e[4][2]
        return _constant_part(e[3]) * f
    return 0


# ------------------------------------------------------------------ rerolling
#
# LLVM fully unrolls the DSL's constexpr loops (cutlass.range_constexpr), so a CuTe
# kernel's PTX repeats a block of statements once per iteration, its constants stepping
# with the iteration (the row 16 k of a copy, ...), where the legacy translation kept the
# MLIR's loop as a KIR `for`. reroll turns such repeats back into a `for` (to keep
# per-kernel Lean bytes within 1.5x of the legacy translation's); the events, their order
# and every value stay the same.

_REROLL_MAX = 512  # the longest block tried, in statements
_REROLL_TRIES = 8  # block lengths tried at a position: the next statements of its shape
# In the compact JSON of a KIR fragment: an integer constant, and a name read ("name") or
# defined by a let or a for ("var"); a JSON string value cannot hold either (its quotes
# are escaped).
_CONST = re.compile(r'\{"e":"const","w":(\d+),"v":(-?\d+)\}')
_NAME = re.compile(r'"(name|var)":"([^"]*)"')


def reroll(body: list) -> list:
    """A role body with each run of K >= 2 consecutive blocks of p statements, equal but
    for the names each block defines and for integer constants c_k = c_0 + k d (k: the
    block's index), as `for u in [0, K): block_0` with c_0 + u d for each stepping
    constant: inner statement lists first, then greedily from the start, at each position
    the run that saves the most. A run stays unrolled if a statement after it reads a name
    it defines, unless every block defines that same name and it is visible before the run
    (the loop then leaves it as the last block did)."""
    return _Reroll(body).stmts(body, frozenset())


def _storage_allocs(launched: list, launches: list) -> set:
    """The tensors whose recorded storage extends past their view in some launch (kir.md
    change 50): their KIR tensors carry the storage span as `alloc`, P0-1's allocation for
    reads (host_patches records each tensor argument's storage and byte offset; never
    guessed)."""
    out = set()
    for _n, args in launches:
        for name, a in _named_args(launched, args):
            if (
                a["kind"] != "tensor"
                or "storage" not in a
                or a["dtype"] not in TORCH_BITS
            ):
                continue
            shape, stride = a["shape"], a["stride"]
            if any(n <= 0 for n in shape):
                continue
            vlo = sum(min(0, (n - 1) * st) for n, st in zip(shape, stride))
            vhi = sum(max(0, (n - 1) * st) for n, st in zip(shape, stride))
            lo, hi = _storage_span(a)
            if lo < vlo or hi > vhi + 1:
                out.add(name)
    return out


def _storage_span(a: dict) -> tuple:
    """(lo, hi): the elements [lo, hi) of a tensor argument's recorded storage, relative to
    its data pointer (host_patches: `storage` [pointer, bytes], `byte_offset` of the view)
    and whole elements only (kir.md change 50)."""
    eb = TORCH_BITS[a["dtype"]] // 8
    return -(a["byte_offset"] // eb), (a["storage"][1] - a["byte_offset"]) // eb


class _Reroll:
    def __init__(self, body: list):
        self.names = _defined(body, set())
        self.count = 0
        while f"u{self.count}" in self.names:
            self.count += 1

    def stmts(self, stmts: list, visible) -> list:
        vis, done = set(visible), []
        for s in stmts:
            inner = vis | {s["var"]} if s["op"] == "for" else vis
            done.append({**s, **{k: self.stmts(s[k], inner)
                                 for k in ("then", "else", "body") if k in s}})  # fmt: skip
            if s["op"] == "let":
                vis.add(s["var"])
        b = _Blocks(done)
        last = {}  # name -> index of the last statement reading it
        for j, s in enumerate(done):
            last.update(dict.fromkeys(_read(s, set()), j))
        out, i, vis = [], 0, set(visible)
        while i < len(done):
            run = self.best(b, i, vis, last)
            if run is None:
                if done[i]["op"] == "let":
                    vis.add(done[i]["var"])
                out.append(done[i])
                i += 1
            else:
                self.fresh()
                out.append(run[1])
                i += run[0]
        return out

    def best(self, b: "_Blocks", i: int, vis: set, last: dict):
        """(statements covered, `for`) of the run at i saving the most, or None."""
        best = None
        for p in b.periods(i):
            got = self.run(b, i, p, vis, last)
            if got is not None and (best is None or got[0] > best[0]):
                best = got
        return None if best is None else best[1:]

    def run(self, b: "_Blocks", i: int, p: int, vis: set, last: dict):
        """(bytes saved, statements covered, `for`) of the longest run of blocks of p
        statements at i, or None."""
        key = b.keys[i : i + p]
        if b.keys[i + p : i + 2 * p] != key:
            return None
        form, defs, base = b.canon(i, p, vis)
        steps, blocks = None, [defs]
        while i + (len(blocks) + 1) * p <= len(b.keys):
            k, j = len(blocks), i + len(blocks) * p
            if b.keys[j : j + p] != key:
                break
            got = b.like(j, p, vis, form)
            if got is None:
                break
            d, vals = got
            if steps is None:
                steps = [v - c for (_w, v), (_w2, c) in zip(vals, base)]
                if any(st and w == 1 for st, (w, _c) in zip(steps, base)):
                    break  # an i1 constant has no progression longer than 2
            elif any(
                v != c + k * st for (_w, v), (_w2, c), st in zip(vals, base, steps)
            ):
                break
            blocks.append(d)
        if steps is None or len(blocks) < 2:
            return None
        end = i + len(blocks) * p
        for at, name in enumerate(defs):
            names = {d[at] for d in blocks}
            if any(last.get(n, -1) >= end for n in names) and (
                len(names) > 1 or name not in vis
            ):
                return None
        u = f"u{self.count}"  # stmts() takes the name if it uses this run (fresh)
        body = _stepped_body(b.texts[i : i + p], u, steps)
        loop = {"op": "for", "var": u, "lb": _c32(0), "ub": _c32(len(blocks)), "step": _c32(1),
                "body": body, "loc": body[0].get("loc", "unknown")}  # fmt: skip
        saved = len(blocks) * b.length(i, p) - len(
            json.dumps(loop, separators=(",", ":"))
        )
        return (saved, len(blocks) * p, loop) if saved > 0 else None

    def fresh(self) -> None:
        """Take the loop variable name u<count>, move count to the next free name."""
        self.names.add(f"u{self.count}")
        while f"u{self.count}" in self.names:
            self.count += 1


class _Blocks:
    """A statement list as reroll compares it, per statement: its compact JSON, its key
    (the JSON with every constant and name blanked; equal keys share a number), the
    names it reads or defines and those it defines, in text order, and its constants,
    [(width, value)] in text order. A block (p consecutive statements) has the form of
    its JSON with its constants abstracted to their widths and the names it defines
    numbered by first definition; a name visible before the block keeps its name (a
    variable the block reassigns: it may read the value from before the block, so blocks
    match only if they reassign the same one). Among blocks of equal keys (the same JSON
    but for constants and names, at the same places) two forms are equal iff the widths
    and the names so renamed are, which is what canon and like compare."""

    def __init__(self, stmts: list):
        self.texts = [json.dumps(s, separators=(",", ":")) for s in stmts]
        ids: dict = {}
        self.keys = [ids.setdefault(_NAME.sub(r'"\1":""', _CONST.sub("C", t)), len(ids))
                     for t in self.texts]  # fmt: skip
        self.at: dict = {}  # key -> the indices of its statements, in order
        for j, k in enumerate(self.keys):
            self.at.setdefault(k, []).append(j)
        self.names, self.defs, self.consts, self.widths = [], [], [], []
        for t in self.texts:
            found = _NAME.findall(t)
            consts = tuple((int(w), int(v)) for w, v in _CONST.findall(t))
            self.names.append(tuple(n for _kind, n in found))
            self.defs.append(tuple(n for kind, n in found if kind == "var"))
            self.consts.append(consts)
            self.widths.append(tuple(w for w, _v in consts))
        self.ends = list(itertools.accumulate(map(len, self.texts), initial=0))

    def periods(self, i: int) -> list:
        """The block lengths tried at i: the first _REROLL_TRIES lengths p (at most
        _REROLL_MAX, two blocks fitting) whose statement i + p has statement i's key."""
        limit = min(_REROLL_MAX, (len(self.keys) - i) // 2)
        at = self.at[self.keys[i]]
        k = bisect.bisect_right(at, i)
        return [q - i for q in at[k : k + _REROLL_TRIES] if q - i <= limit]

    def length(self, i: int, p: int) -> int:
        """The JSON length of the block at i of p statements."""
        return self.ends[i + p] - self.ends[i]

    def canon(self, i: int, p: int, visible: set):
        """(form, defined names, constants) of the block at i of p statements; the form
        is (constant widths, names renamed)."""
        defs = [n for j in range(i, i + p) for n in self.defs[j]]
        own = _numbered(defs, visible)
        names = tuple(own.get(n, n) for j in range(i, i + p) for n in self.names[j])
        consts = [c for j in range(i, i + p) for c in self.consts[j]]
        return (self.widths[i : i + p], names), defs, consts

    def like(self, j: int, p: int, visible: set, form: tuple):
        """(defined names, constants) of the block at j of p statements if its form is
        `form`, that of a block with the same keys (canon), else None."""
        widths, names = form
        if self.widths[j : j + p] != widths:
            return None
        defs = [n for q in range(j, j + p) for n in self.defs[q]]
        own = _numbered(defs, visible)
        mine = (own.get(n, n) for q in range(j, j + p) for n in self.names[q])
        if any(a != b for a, b in zip(mine, names, strict=True)):
            return None
        return defs, [c for q in range(j, j + p) for c in self.consts[q]]


def _numbered(defs: list, visible: set) -> dict:
    """The names of `defs` not visible, each to `#<k>`: k numbers them by first
    definition."""
    own: dict = {}
    for n in defs:
        if n not in visible and n not in own:
            own[n] = f"#{len(own)}"
    return own


def _stepped_body(texts: list, u: str, steps: list) -> list:
    """The statements `texts` (JSON) with their constants (in text order) c replaced by
    c + u * d for their step d (kept when d is 0)."""
    it = iter(steps)
    joined = "[" + ",".join(texts) + "]"
    return json.loads(_CONST.sub(lambda m: _step_text(m, u, next(it)), joined))


def _step_text(m, u: str, d: int) -> str:
    if not d:
        return m.group(0)
    w = int(m.group(1))
    uw = {"e": "var", "w": 32, "name": u}
    if w == 64:
        uw = {"e": "ext", "w": 64, "signed": True, "a": uw}
    step = {
        "e": "bin",
        "w": w,
        "o": "mul",
        "a": uw,
        "b": {"e": "const", "w": w, "v": d},
    }
    return json.dumps({"e": "bin", "w": w, "o": "add", "a": json.loads(m.group(0)), "b": step},
                      separators=(",", ":"))  # fmt: skip


def _defined(x, out: set) -> set:
    """Every name a KIR fragment reads or defines."""
    if isinstance(x, dict):
        if x.get("e") == "var":
            out.add(x["name"])
        if x.get("op") in ("let", "for"):
            out.add(x["var"])
        for v in x.values():
            _defined(v, out)
    elif isinstance(x, list):
        for v in x:
            _defined(v, out)
    return out


def _read(x, out: set) -> set:
    """The names a KIR fragment reads."""
    if isinstance(x, dict):
        if x.get("e") == "var":
            out.add(x["name"])
        for v in x.values():
            _read(v, out)
    elif isinstance(x, list):
        for v in x:
            _read(v, out)
    return out


def _c32(v: int) -> dict:
    return {"e": "const", "w": 32, "v": v}


# ------------------------------------------------------------------ addr marking

_ADDR_OPS = ("add", "sub", "mul", "shl")  # wraps are P0-1 violations on address paths
_MEM_EVENTS = ("gload", "gstore", "gatomic")


def _mark(node) -> None:
    kind = node.get("e") or node.get("t")
    if kind == "trunc" or kind == "bin" and node["o"] in _ADDR_OPS:
        node["addr"] = True


def _statements(stmts):
    for s in stmts:
        yield s
        for k in ("then", "else", "body"):
            yield from _statements(s.get(k, []))


def _children(node) -> list:
    """Sub-nodes of a KIR Expr or TExpr (operands and load indices)."""
    return [
        node[k] for k in ("a", "b", "c") if isinstance(node.get(k), dict)
    ] + node.get("index", [])


def _nodes(node):
    yield node
    for c in _children(node):
        yield from _nodes(c)


def mark_addr(kir: dict) -> None:
    """Set "addr" on every add/sub/mul/shl and trunc whose value reaches a global-memory
    offset, a TMA coordinate or a metadata load index, through any chain of `let`s of its
    role (Lean reports their wraps and lossy truncations as P0-1 violations). Each role has
    its own variables (kir.md), numbered independently: a name in one role is not the same
    variable as that name in another."""
    for r in kir["roles"]:
        _mark_role(list(_statements(r["body"])))


def _mark_role(stmts: list) -> None:
    lets: dict = {}
    seeds: list = []
    for s in stmts:
        if s["op"] == "let":
            lets.setdefault(s["var"], []).append(s["expr"])
        if s["op"] == "event" and s["ev"] in _MEM_EVENTS:
            seeds += [
                n["a"]
                for n in _nodes(s["offsets"])
                if "t" in n and "e" in n.get("a", {})
            ]
            for n in _nodes(s["offsets"]):  # the TExpr arithmetic itself
                if "t" in n:
                    _mark(n)
        if s["op"] == "event" and s["ev"] == "tma_load":
            seeds += s["coords"]
        roots = [v for k, v in s.items() if isinstance(v, dict) and "e" in v] + s.get(
            "coords", []
        )
        seeds += [
            i
            for r in roots
            for n in _nodes(r)
            if n.get("e") == "load"
            for i in n["index"]
        ]
    done: set = set()
    while seeds:
        e = seeds.pop()
        if id(e) in done:
            continue
        done.add(id(e))
        _mark(e)
        if e.get("e") == "var":
            seeds += lets.get(e["name"], [])
        seeds += _children(e)


# ------------------------------------------------------------------ driver


@functools.cache
def _validator():
    """frontend/kir.py, loaded once."""
    spec = importlib.util.spec_from_file_location("lkv_kir_validator", KIR_PY)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load the KIR validator {KIR_PY}")
    mod = importlib.util.module_from_spec(spec)
    sys.dont_write_bytecode = True  # KIR_PY is in the source tree
    spec.loader.exec_module(mod)
    return mod


def validate(obj) -> list:
    return _validator().validate(obj)


def write_kir(path: Path, obj: dict, entry: dict) -> bool:
    """Write obj to path only if frontend/kir.py accepts it; the outcome goes to the
    variant's report entry."""
    return _write(path, _prepared(obj), entry)


def _prepared(obj: dict) -> tuple:
    """What writing a KIR takes (_write): frontend/kir.py's errors, and if there are
    none its compact JSON and the summary of its roles."""
    errors = validate(obj)
    if errors:
        return errors, None, None
    roles = [[r["name"], r["warps"], r["threads_per_issue"]] for r in obj["roles"]]
    return errors, json.dumps(obj, separators=(",", ":")), roles


def _write(path: Path, kir: tuple, entry: dict) -> bool:
    """Write a _prepared KIR to path if it has no errors; the outcome goes to the
    variant's report entry."""
    errors, text, roles = kir
    if errors:
        entry["error"] = "invalid KIR (frontend/kir.py): " + "; ".join(errors[:20])
        entry["kind"] = "error"
        return False
    path.write_text(text)
    entry.update({"kir": str(path), "bytes": path.stat().st_size, "roles": roles})
    return True


def translate_p1(case: dict, dump: dict, rec: dict, launches: list) -> dict | None:
    """The P1 KIR of a variant (to_kir step 6): a fresh translation with the P1 slice."""
    v = Variant(case, dump, rec, p1=True)
    launch = v.host(launches[0][1])
    roles = v.roles(launch)
    barriers = v.barriers(roles)
    v.mark_segment_offsets()
    v.check_metadata_writes(launches)
    obj = v.kir(launch, roles, barriers, v.inputs(launches))
    if not any(tr.tmem_allocs or tr.tmem_bases for tr in roles):
        return None  # no TMEM in this kernel: nothing for P1-1 to check
    obj["tmem"] = ops_tmem.tmem_top(roles)
    obj.pop("determinism", None)  # (a P0 KIR only, kir.md change 51)
    return obj


def translate(case: dict, dump: dict, rec: dict, launches: list):
    dsl = dump["dsl"]
    lib = ops.DSL_NATIVE.get(dsl["version"], "nvidia-cutlass-dsl-libs-base")
    native = dsl.get("installed", {}).get(lib)
    if dsl["version"] not in ops.DSL_NATIVE or native != dsl["version"]:
        raise Unsupported("dump", "dsl", f"the dump was made with CuTe DSL {dsl['version']} (native library "
                                         f"{lib} {native}); the op table was checked against "
                                         f"{' and '.join(ops.DSL_NATIVE)} (references/ir_ops_cute.md)", kind="error")  # fmt: skip
    for f in rec.get("verifier_failures", []):
        if ACCEPTED_FAILURES.get(f["op"], "\0") not in f["error"]:
            raise Unsupported(
                f["op"], f["loc"], f"does not verify: {f['error'][:300]}", kind="error"
            )
    v = Variant(case, dump, rec)
    launch = v.host(launches[0][1])
    roles = v.roles(launch)
    barriers = v.barriers(roles)
    v.mark_segment_offsets()
    v.check_metadata_writes(launches)
    return v, v.kir(launch, roles, barriers, v.inputs(launches))


def _case_input(case: dict, name: str) -> str:
    """The case input of a launch named `name` by _launches (`<input>#<k>` when the input
    launches the variant more than once)."""
    names = {i.get("name") for i in case.get("inputs", ())}
    if name in names:
        return name
    base = name.rpartition("#")[0]
    return base if base in names else name


def _given(case: dict, input_name: str, tensor: str) -> list | None:
    """The case's `metadata_contents` of `tensor` for a case input (its own, else the
    case's), as the case gives them, or None."""
    per = next((i for i in case.get("inputs", ()) if i.get("name") == input_name), {})
    return next((g for src in (per, case)
                 if (g := (src.get("metadata_contents") or {}).get(tensor)) is not None), None)  # fmt: skip


def _given_data(case: dict, launch: str, tensor: str, a: dict) -> list | None:
    """The case's `metadata_contents` of the integer tensor argument `a` named `tensor` at
    the launch `launch` (_launches' name), by element offset from its data pointer as dump
    records contents (host_patches.describe), zero-padded to the elements the argument
    spans; None if the case gives none. The contents an earlier launch of the run writes,
    which the CPU run skipped (trusted, as that launch computes them). Unsupported (error):
    contents of a non-integer tensor, more elements than the argument spans, or an input
    that launches the variant more than once (the case gives one contents per input)."""
    base = _case_input(case, launch)
    got = _given(case, base, tensor)
    if got is None:
        return None
    where = f"input {base}: metadata_contents of {tensor}"
    if base != launch:
        raise Unsupported("case", "metadata_contents", f"{where}: the input launches the kernel "
                          "more than once, and the case gives one contents per input", kind="error")  # fmt: skip
    if a.get("dtype") not in ("int32", "int64"):
        raise Unsupported("case", "metadata_contents", f"{where}: a {a.get('dtype')} tensor, "
                          "not an integer one", kind="error")  # fmt: skip
    span = _span(a)
    if len(got) > span:
        raise Unsupported("case", "metadata_contents", f"{where}: {len(got)} elements, the "
                          f"argument spans {span}", kind="error")  # fmt: skip
    return [int(v) for v in got] + [0] * (span - len(got))


def _span(a: dict) -> int:
    """The elements a tensor argument spans from its data pointer (its recorded contents'
    length, host_patches.describe)."""
    if any(n == 0 for n in a["shape"]):
        return 0
    return 1 + sum((n - 1) * st for n, st in zip(a["shape"], a["stride"]))


def _writes(variant, launch: dict) -> list:
    """Storage blocks a launch may write: its written tensors, or, when the kernel was not
    translated, every tensor argument and every storage its integer arguments point into
    (address hints, ttgir.host_reads)."""
    flat = _flatten(launch["args"])
    if variant is None:
        return [a["storage"][0] for a in flat if a["kind"] == "tensor"] + launch[
            "hinted"
        ]
    written = {
        n for n, t in variant.k.tensors.items() if t["uses"] & {"gstore", "gatomic"}
    }
    return [
        a["storage"][0]
        for (name, kind, _i), a in zip(variant.host_args, flat)
        if kind == "tensor" and name in written
    ]


def preferred_cluster_gap(las: list) -> str | None:
    """The refusal (gap) of a variant some launch of which asks for a preferred cluster
    shape (cudaLaunchAttributePreferredClusterDimension, recorded by host_patches as
    attrs.preferred_cluster) other than its cluster dims, and of its P0-6 KIR: the
    device may then run clusters of either size, and the CuTe frontend checks one
    geometry (the PTX translation of TLX/Triton kernels checks both,
    references/frontend_ptx.md "Clusters"); None otherwise."""
    for la in las:
        for r in la.get("launch_records", []):
            dims = _ptx("launch").preferred_cluster(r)
            if dims:
                return (f"cuda.launch_ex: a preferred cluster {dims[0]} beside the cluster "
                        f"dims {dims[1]} (gap: clusters of either size may run; the CuTe "
                        "frontend checks only the regular geometry)")  # fmt: skip
    return None


def _load_dump(out: Path) -> dict:
    """<out>/dump.json; one an older dump wrote (per-input launch indices, no address
    hints) is refused."""
    dump = json.loads((out / "dump.json").read_text())
    if any("hinted" not in la for inp in dump["inputs"] for la in inp["launches"]):
        raise SystemExit(
            f"{out / 'dump.json'} was written by an older dump (per-input launch indices, no "
            "address hints): dump the case again"
        )
    return dump


def frontend() -> str:
    """The Layer-1 translation LKV_FRONTEND selects: "ptx" (unset, the default) or
    "legacy"."""
    name = os.environ.get("LKV_FRONTEND") or "ptx"
    if name not in ("legacy", "ptx"):
        raise SystemExit(f"LKV_FRONTEND={name!r}: expected legacy or ptx")
    return name


def run(case_path: Path, out: Path, p1: bool = True, jobs: int = 1) -> list:
    """The KIRs of a dump (module doc) in <out>/kir and its report.json: their paths.
    With `jobs` > 1 the passes of the variants run first, in up to `jobs` processes
    (_Passes); the files are the same."""
    case = json.loads(Path(case_path).read_text())
    dump = _load_dump(out)
    kir_dir = out / "kir"
    kir_dir.mkdir(parents=True, exist_ok=True)
    for old in kir_dir.glob("*.json"):
        old.unlink()
    by_digest: dict = {}
    for c in dump["compiles"]:
        by_digest.setdefault(c["digest"], []).append(c)
    ptx = frontend() == "ptx"
    if ptx:  # shows in lkv.py's logs/to_kir.log that the switch arrived
        print("[to_kir] LKV_FRONTEND=ptx: translating the PTX", file=sys.stderr)
    variants = [(d, recs, *_launches(dump, recs)) for d, recs in by_digest.items()]
    if ptx:  # one variant per kernel of a multi-kernel jit function
        variants = [sv for v in variants for sv in _split_kernels(*v)]
        for d, recs, _l, _las in variants:
            by_digest.setdefault(d, recs)
    passes = _Passes(case, dump, ptx)
    for digest, recs, launches, las in variants:
        passes.plan(digest, recs, launches, las, p1, kir_dir)
    passes.start(jobs)
    report, results, writers, nb_todo = [], {}, {}, []
    for digest, recs, launches, las in variants:
        rec = recs[0]
        entry = {
            "kernel": rec["callable"].rsplit(".", 1)[-1],
            "digest": digest,
            "inputs": [n for n, _a in launches],
            "dsl": dump["dsl"]["version"],
        }
        report.append(entry)
        if launches:  # P0-6 from the PTX, after the loop, whatever the translation does
            nb_todo.append((entry, digest, (recs, launches, las)))
        # "kind" of a variant that gets no KIR: "gap", a construct the frontend refuses by
        # design (not an error), or "error", a failure the case, the DSL or LKV must fix.
        if "stage" not in rec and not ptx:
            entry["error"] = f"no analyzed stage: {rec.get('stage_error', '?')}"
            entry["kind"] = "error"
            continue
        if not launches:
            entry["error"] = "compiled but never launched"
            entry["kind"] = "gap"
            continue
        gap = preferred_cluster_gap(las)
        if gap is not None:  # the regular geometry alone would be checked
            entry["error"], entry["kind"] = gap, "gap"
            if ptx:
                writers[digest] = passes.get("writer", digest)
            continue
        got = passes.get("p0", digest)
        if got[0] == "refused":
            entry["error"], entry["kind"] = got[1], got[2]
            if ptx:
                writers[digest] = got[3]
            continue
        results[digest] = (got[1], got[2], entry)
        if ptx and PTX_LOCS[entry["dsl"]]["loc_mode"] == "line_only":
            # lkv.py marks the report's source lines best effort
            entry["loc_quality"] = "line_only"
        if p1:
            entry["p1"] = passes.get("p1", digest)
    for entry, digest, _v in nb_todo:
        entry["nb"] = passes.get("nb", digest)
    for inp in dump["inputs"]:
        if "host_error" in inp:
            report.append({"kernel": "(host)", "digest": "-", "inputs": [inp["name"]], "dsl": dump["dsl"]["version"],
                           "error": f"the host rejected input {inp['name']}: {inp['host_error']}"})  # fmt: skip
    writes = _check_provenance(dump, by_digest, results, writers, case)
    stale_reads = _stale_reads(dump, writes)
    for entry, d, v in nb_todo:
        # (a kernel of a multi-kernel launch: its compile digest's launches, _split_kernels)
        _nb_recheck(entry, case, dump, v, writes, stale_reads.get(d.split("_k")[0]))
    written = []
    for digest, (_variant, kir, entry) in results.items():
        path = kir_dir / f"{entry['kernel']}__{digest}.json"
        p1e = entry.pop("p1", None)
        # (_check_provenance's refusal: the inputs of the P1 KIR too)
        refused = (entry["kind"], entry["error"]) if "error" in entry else None
        if refused is None and _write(path, kir, entry):
            written.append(str(path))
        if p1e is not None:  # listed whatever the P0 KIR is (an invalid one is P0's)
            p1path = kir_dir / f"{entry['kernel']}__{digest}.p1.json"
            entry["p1"] = _p1_entries(p1path, p1e, written, refused)
    (kir_dir / "report.json").write_text(json.dumps(report, indent=1))
    return written + [str(kir_dir / "report.json")]


def _nb_recheck(entry: dict, case: dict, dump: dict, v: tuple, writes: list,
                stale_read: str | None = None) -> None:  # fmt: skip
    """A P0-6 KIR whose metadata tensors (exact loads, translate_nb) hold, at some launch,
    data an earlier launch of the run may write (`writes`, _check_provenance's; the CPU run
    skipped that launch, so the recorded contents are not what the kernel reads), unless the
    case gives their contents: translated again without them (their loads are data), its
    report entry replaced. One of a variant the host may have launched differently
    (`stale_read`, _stale_reads: it read such data before a launch; given contents do not
    change that) is refused with that reason, as its P0 KIR is, and removed."""
    nb = entry.get("nb") or {}
    if nb.get("status") != "checked":
        return
    if stale_read is not None:
        for key in ("kir", "witness"):
            if key in nb:
                Path(nb[key]).unlink(missing_ok=True)
        entry["nb"] = {"status": "refused", "error": stale_read}
        return
    recs, launches, las = v
    kir = json.loads(Path(nb["kir"]).read_text())
    meta = {t["name"] for t in kir["tensors"] if t.get("metadata")}
    if not meta:
        return
    records = [la["launch_records"][0] for la in las]
    stale = set()
    try:
        params = _launch_params(recs[0], launches, records)
        for name, args in launches:
            for leaf, a in _named_args(params, args):
                if (leaf in meta and _given(case, _case_input(case, name), leaf) is None
                        and _writer(a.get("sources") or [], writes)):  # fmt: skip
                    stale.add(leaf)
    except Unsupported as e:  # as the P0-6 pass itself would have been
        entry["nb"] = {"status": "error", "error": f"P0-6 metadata provenance: {e}"}
        return
    if not stale:
        return
    for key in ("kir", "witness"):
        if key in nb:
            Path(nb[key]).unlink(missing_ok=True)
    entry["nb"] = translate_nb(case, dump, recs, launches, las, Path(nb["kir"]),
                               exclude=frozenset(stale))  # fmt: skip


def _split_kernels(digest: str, recs: list, launches: list, las: list) -> list:
    """A jit function that launches several kernels in one host call
    (each launch carries k > 1 LaunchRecords, the same PTX entries in the same order, e.g.
    a deterministic reduction's main kernel and its two reduce kernels): one variant per
    kernel, digest `<digest>_k<i>`, whose launches carry the i-th record only, so each is
    translated as a launch of its own (the PTX module is the compile's; _ptx_variant takes
    the record's entry). Unchanged when every launch has one record, or when the launches
    disagree in their records (then _ptx_variant refuses). Per-kernel case notes:
    _entry_notes."""
    ks = {len(la.get("launch_records", [])) for la in las}
    k = ks.pop() if len(ks) == 1 else 0
    if k < 2 or any(la.get("capture_error") for la in las):
        return [(digest, recs, launches, las)]
    if any(
        len({la["launch_records"][i]["entry"] for la in las}) != 1 for i in range(k)
    ):
        return [(digest, recs, launches, las)]
    return [(f"{digest}_k{i}", recs, launches,
             [{**la, "launch_records": [la["launch_records"][i]]} for la in las])
            for i in range(k)]  # fmt: skip


def _sub_digests(results: dict, digest: str) -> list:
    """The variants of a compile digest: itself, or its kernels' (_split_kernels)."""
    if digest in results:
        return [digest]
    return sorted(d for d in results if d.startswith(f"{digest}_k"))


def _entry_notes(notes: dict, entry: str) -> dict:
    """The case notes of one kernel of a multi-kernel jit function:
    `kernels.<class>.entries.<kernel function>` (the PTX entry is
    `kernel_cutlass_<kernel function>_...`) over the class's other notes; the class's notes
    when it has no "entries"."""
    per = notes.get("entries")
    if not per:
        return notes
    hit = [k for k in per if entry.startswith(f"kernel_cutlass_{k}_")]
    if len(hit) != 1:
        raise Unsupported("case", "kernels", f"kernel {entry}: {len(hit)} of the class's entries "
                                             f"{sorted(per)} match it", kind="error")  # fmt: skip
    return {**{k: v for k, v in notes.items() if k != "entries"}, **per[hit[0]]}


def _launches(dump: dict, recs: list) -> tuple:
    """([(input name, launch arguments)], [launch]) of the variant compiled by `recs`:
    its launches in input order, named by their input (`<input>#<k>` if the input
    launches it more than once)."""
    indices = {c["index"] for c in recs}
    launches, las = [], []
    for inp in dump["inputs"]:
        mine = [la for la in inp["launches"] if la["compile"] in indices]
        las += mine
        for j, la in enumerate(mine):
            name = inp["name"] if len(mine) == 1 else f"{inp['name']}#{j}"
            launches.append((name, la["args"]))
    return launches, las


class _Failed(NamedTuple):
    """A pass that raised in its process (_Passes.start): the traceback."""

    text: str


class _Passes:
    """The passes of run's variants by (pass, digest): "p0" its translation (_p0), "p1"
    its P1 pass (_p1), "nb" its P0-6 pass (translate_nb, which writes the P0-6 KIR) and
    "writer" the write set of a variant refused before its translation (ptx_writer); each
    a function of the case and the dump alone. A pass runs when run first asks for it
    (get), unless start(jobs) ran every one run may ask for (plan) up front, in up to
    `jobs` processes forked for it (the parent starts no thread, so it forks
    single-threaded), the P1 pass also of a variant whose translation is then refused
    (unused). A pass that raises stops run when it is asked for."""

    def __init__(self, case: dict, dump: dict, ptx: bool):
        self.case, self.dump, self.ptx = case, dump, ptx
        self.todo: dict = {}  # (pass, digest) -> its arguments
        self.done: dict = {}  # (pass, digest) -> its result or _Failed

    def plan(self, digest: str, recs: list, launches: list, las: list, p1: bool,
             kir_dir: Path) -> None:  # fmt: skip
        """The passes run may ask for of a variant (its loop's conditions)."""
        args = (recs, launches, las)
        if launches:
            cls = recs[0]["callable"].rsplit(".", 1)[-1]
            self.todo[("nb", digest)] = (*args, kir_dir / f"{cls}__{digest}.nb.json")
        if not launches or ("stage" not in recs[0] and not self.ptx):
            return
        if preferred_cluster_gap(las) is not None:
            if self.ptx:
                self.todo[("writer", digest)] = args
            return
        self.todo[("p0", digest)] = args
        if p1:
            self.todo[("p1", digest)] = args

    def start(self, jobs: int) -> None:
        jobs = min(jobs, len(self.todo), os.cpu_count() or 1)
        if jobs <= 1:
            return
        for module in ("translate", "anchors", "nbar", "launch", "parse", "tma"):
            _ptx(module)  # imported once, before the children fork
        _validator()
        ctx = multiprocessing.get_context("fork")
        todo, running = list(self.todo), {}
        while todo or running:
            while todo and len(running) < jobs:
                key = todo.pop(0)
                recv, send = ctx.Pipe(duplex=False)
                sys.stdout.flush()  # nothing buffered to be written again by a child
                sys.stderr.flush()
                child = ctx.Process(target=self._child, args=(key, send))
                child.start()
                send.close()
                running[recv] = (key, child)
            for conn in multiprocessing.connection.wait(list(running)):
                assert isinstance(conn, multiprocessing.connection.Connection)
                key, child = running.pop(conn)
                try:
                    r = conn.recv()
                except EOFError:
                    r = None
                conn.close()
                child.join()
                if r is None:
                    r = _Failed(f"its process died (exit status {child.exitcode})")
                self.done[key] = r

    def _child(self, key: tuple, conn) -> None:
        try:
            r = self._run(key)
        except Exception:  # noqa: BLE001 - get raises it where run asks for the pass
            r = _Failed(traceback.format_exc())
        conn.send(r)
        conn.close()

    def _run(self, key: tuple):
        pas, args = key[0], self.todo[key]
        if pas == "nb":
            return translate_nb(self.case, self.dump, *args)
        if pas == "writer":
            return _view(ptx_writer(self.case, self.dump, *args))
        return (_p0 if pas == "p0" else _p1)(self.case, self.dump, self.ptx, *args)

    def get(self, pas: str, digest: str):
        key = (pas, digest)
        if key not in self.done:
            self.done[key] = self._run(key)
        r = self.done[key]
        if isinstance(r, _Failed):
            raise RuntimeError(f"to_kir: the {pas} pass of {digest} failed:\n{r.text}")
        return r


def _p0(case: dict, dump: dict, ptx: bool, recs: list, launches: list, las: list):
    """The translation of a variant: ("ok", its _view, its KIR _prepared), or
    ("refused", message, kind, the _view of its PTX write set: ptx_writer)."""
    try:
        if ptx:
            variant, obj = translate_ptx(case, dump, recs, launches, las)
        else:
            variant, obj = translate(case, dump, recs[0], launches)
    except Unsupported as e:
        refused = ("refused", str(e), e.kind)
    else:
        return ("ok", _view(variant), _prepared(obj))
    return (
        *refused,
        _view(ptx_writer(case, dump, recs, launches, las)) if ptx else None,
    )


# The P1-2 and P1-3 results of a variant of the legacy translation (the P1 specs, why one has
# nothing to check and report.json's statuses: frontend/ptx/p1specs.py, which imports nothing
# of the PTX core).
LEGACY_P1_2 = ("not_checked", "P1-2 not checked: the legacy CuTe DSL MLIR translation has no "
               "P1-2 pass")  # fmt: skip
LEGACY_P1_3 = ("not_checked", "P1-3 not checked: the legacy CuTe DSL MLIR translation has no "
               "P1-3 pass")  # fmt: skip


def _failed_p1(ptx: bool, result: tuple) -> dict:
    """The results of a P1 pass that failed with `result` (kind, text): every P1 spec's in
    the PTX translation; the legacy translation's P1-1 (it checks no P1-2 and no P1-3)."""
    return (
        dict.fromkeys(_ptx("p1specs").SPECS, result)
        if ptx
        else {"P1-1": result, "P1-2": LEGACY_P1_2, "P1-3": LEGACY_P1_3}
    )


def _p1(
    case: dict, dump: dict, ptx: bool, recs: list, launches: list, las: list
) -> dict:
    """The P1 result of a variant (to_kir step 6): {"obj": its P1 KIR _prepared, or None
    if it decides no spec; "results": {spec: (kind, text)}} (translate_p1_ptx's; the legacy
    translation checks P1-1 only)."""
    try:
        if ptx:
            obj1, results = translate_p1_ptx(case, dump, recs, launches, las)
        else:
            obj1 = translate_p1(case, dump, recs[0], launches)
            none = ("none", _ptx("p1specs").NONE["P1-1"])
            p1_1 = ("kir", "") if obj1 is not None else none
            results = {"P1-1": p1_1, "P1-2": LEGACY_P1_2, "P1-3": LEGACY_P1_3}
    except Unsupported as e:
        kind = "error" if e.kind == "error" else "gap"
        return {"obj": None, "results": _failed_p1(ptx, (kind, str(e)))}
    except Exception as e:  # noqa: BLE001 - the P1 pass must never stop the P0 KIR
        why = f"P1 pass internal error: {type(e).__name__}: {e}"
        return {"obj": None, "results": _failed_p1(ptx, ("error", why))}
    return {"obj": _prepared(obj1) if obj1 is not None else None, "results": results}


def _p1_entries(path: Path, p1e: dict, written: list, refused=None) -> list:
    """report.json's "p1" entries of a variant's P1 result (_p1; p1specs.entries): its P1
    KIR, written to `path` (appended to `written`) if frontend/kir.py accepts it, with the
    specs it decides, then one entry per (status, why) of the other specs. `refused`: the
    (kind, why) of the variant's inputs (_check_provenance), which the specs the P1 KIR
    decides get instead (nothing is written)."""
    results, checked = dict(p1e["results"]), None
    decided = [s for s, (k, _t) in results.items() if k == "kir"]
    if p1e["obj"] is not None:
        errors, text, roles = p1e["obj"]
        if refused is not None:
            results.update(dict.fromkeys(decided, refused))
        elif errors:
            why = "invalid P1 KIR (frontend/kir.py): " + "; ".join(errors[:20])
            results.update(dict.fromkeys(decided, ("error", why)))
        else:
            path.write_text(text)
            checked = {"status": "checked", "kir": str(path), "bytes": path.stat().st_size,
                       "roles": roles, "specs": decided}  # fmt: skip
            written.append(str(path))
    others = [(s, k, t) for s, (k, t) in results.items() if k != "kir"]
    return _ptx("p1specs").entries(checked, others)


def _view(variant):
    """What _check_provenance reads of a variant (translated, or a refused one's PTX write
    set): the names and kinds of its host arguments, the metadata flag and uses of its
    tensors; None for None (no write set)."""
    if variant is None:
        return None
    tensors = {n: {"metadata": t.get("metadata"), "uses": set(t["uses"])}
               for n, t in variant.k.tensors.items()}  # fmt: skip
    return types.SimpleNamespace(
        host_args=[(n, kind, None) for n, kind, _i in variant.host_args],
        k=types.SimpleNamespace(tensors=tensors),
    )


def _check_provenance(
    dump: dict,
    by_digest: dict,
    results: dict,
    writers: dict | None = None,
    case: dict | None = None,
) -> list:
    """Every launch is skipped, so data an earlier launch of the run may write keeps its
    CPU contents (the inputs run in one process, so a launch of one input may write what a
    later input reads, e.g. through a module-level cache). A translated variant must not
    read such data as metadata, nor may the host read it before one of the variant's
    launches; data reaches a launch argument or a host read directly or through host
    computation (its "sources", ttgir.host_reads). Launch indices are run-wide; a host
    read in an earlier input counts too (it may have filled a cache). A variant without
    a translation writes what `writers` gives for its digest (ptx_writer), else
    anything it may address (_writes). A metadata tensor whose contents the case gives
    for the input (`metadata_contents`, _given) holds those. Returns the storage blocks
    each launch of the run may write (run-wide, as _writer reads them)."""
    digest_of = {c["index"]: c["digest"] for c in dump["compiles"]}
    writes = []  # per launch of the run: storage blocks it may write -> its kernel
    for inp in dump["inputs"]:
        for la in inp["launches"]:
            digest = digest_of[la["compile"]]
            kernel = by_digest[digest][0]["callable"]
            w: dict = {}
            # A multi-kernel launch writes what its kernels write
            for d in _sub_digests(results, digest) or [digest]:
                pres = results.get(d)
                if pres and "error" not in pres[2]:
                    variant = pres[0]
                else:
                    variant = (writers or {}).get(d)
                w.update(dict.fromkeys(_writes(variant, la), kernel))
            writes.append(w)
    reads, i = (
        [],
        0,
    )  # the host reads of the run so far; the run-wide index of the launch
    for inp in dump["inputs"]:
        reads += inp["host_reads"]
        for la in inp["launches"]:
            for d in _sub_digests(results, digest_of[la["compile"]]) or [None]:
                _provenance_launch(results.get(d), la, inp, reads, writes, i, case)
            i += 1
    return writes


def _provenance_launch(
    res, la: dict, inp: dict, reads: list, writes: list, i: int, case: dict | None
) -> None:
    """_check_provenance's checks of one variant `res` (results' value, or None) at launch
    `la`, the run's i-th (once per kernel of a multi-kernel launch)."""
    if res is None or "error" in res[2]:
        return
    variant, entry = res[0], res[2]
    for (name, kind, _i), a in zip(variant.host_args, _flatten(la["args"])):
        if (
            kind == "tensor"
            and variant.k.tensors[name]["metadata"]
            and (case is None or _given(case, inp["name"], name) is None)
            and (w := _writer(a["sources"], writes))
        ):
            entry["error"] = (
                f"metadata tensor {name} of input {inp['name']} may hold data that {w} writes "
                "(directly or through host computation), but the CPU host skipped that launch"
            )
            entry["kind"] = "gap"  # skipped launches: a known limit
    why = _stale_read(inp, reads, writes, i)
    if why is not None:
        entry["error"], entry["kind"] = why, "gap"


def _stale_read(inp: dict, reads: list, writes: list, i: int) -> str | None:
    """Why the host may have made the run's i-th launch (of input `inp`) differently: it read
    data an earlier, skipped launch may write before it (`reads`, the host reads of the run so
    far; the last one found), or None."""
    why = None
    for r in reads:
        if r["after"] <= i and (w := _writer(r["sources"], writes)):
            why = (
                f"input {inp['name']}: before launch {i} the host reads data ({r['op']} at "
                f"{r['loc']}) that {w} may write; the CPU host skipped that launch, so it may "
                "branch or size the launch differently"
            )
    return why


def _stale_reads(dump: dict, writes: list) -> dict:
    """Compile digest -> _stale_read's reason at one of its launches (the run's last such),
    for its P0-6 KIRs (_nb_recheck), as _check_provenance refuses its P0 and P1 KIRs."""
    digest_of = {c["index"]: c["digest"] for c in dump["compiles"]}
    out, reads, i = {}, [], 0
    for inp in dump["inputs"]:
        reads = reads + inp["host_reads"]
        for la in inp["launches"]:
            why = _stale_read(inp, reads, writes, i)
            if why is not None:
                out[digest_of[la["compile"]]] = why
            i += 1
    return out


def _writer(sources: list, writes: list):
    """The first earlier launch that may write data with these sources: (storage, t) is
    stale if one of the first t launches writes the storage."""
    return next(
        (
            f"launch {k} ({writes[k][blk]})"
            for blk, t in sources
            for k in range(t)
            if blk in writes[k]
        ),
        None,
    )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("case", type=Path)
    ap.add_argument("--out", type=Path)
    ap.add_argument(
        "--no-p1", action="store_true", help="skip the P1 pass (no .p1.json KIR)"
    )
    ap.add_argument(
        "--jobs", type=int, default=1, help="processes for the passes of the variants"
    )
    a = ap.parse_args()
    case = json.loads(a.case.read_text())
    out = a.out or Path("/tmp/lkv_out") / a.case.resolve().parent.name / case["name"]
    for p in run(a.case, out, p1=not a.no_p1, jobs=a.jobs):
        print(p)


if __name__ == "__main__":
    main()
