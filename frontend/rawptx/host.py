# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Host-side bookkeeping of the rawptx dump: which tensor each kernel parameter names, and
the LaunchRecords (frontend/ptx/launch.py format) of the launches the driver stand-in saw.

Naming (references/frontend_rawptx.md, "Parameter names"). Host code passes addresses (`t.data_ptr()` ints)
and CUtensorMaps, never tensors, so a parameter is named by the tensor whose storage holds
its address, among the tensors the host call created or received, by these rules, in
order (never by guessing an address that matches nothing):

1. a tensor whose `data_ptr()` host code read as exactly this value (RawReads tracks every
   read, frontend/ttgir/host_reads.py HostReads._addresses); of several (views at one
   address), the one with the largest element span, then the earliest read;
2. else a tensor whose `data_ptr()` host code read and whose storage holds the address at a
   whole element offset from that pointer (an interior pointer, `p + k * elem_bytes`): the
   one with the largest data pointer not above the address; the parameter then carries the
   element offset per launch (KIR param `param<i>.off`, mem.py's `off_param`);
3. else a live tensor some torch call made or received whose storage holds the address
   (an address taken from `untyped_storage().data_ptr()`), as in 1 and 2;
4. else the parameter names no tensor: a `.ptr` parameter whose value lies in no storage
   (0, an integer passed in a pointer slot) is taken as the scalar it is (an access through
   it is then refused by the translation: no tensor provenance).

A tensor's name is the case argument it is (the case's `args` name), else the name the
outermost frame of the exported sources that binds the object gives it when its pointer is
read (a local variable `rotary`, a list element `bufs_0`, a dict value `cache_key`), else
`t<line>` of the reading line. Two tensors of one launch with one name get `_2`, `_3` by
parameter order.
"""

import dis
import re
import sys
import weakref
from pathlib import Path

import torch

from ..ptx import launch as ptx_launch
from ..ttgir import capture
from ..ttgir.host_reads import _key, HostReads

_IDENT = re.compile(r"[^A-Za-z0-9_]")


def _clean(name: str) -> str:
    return _IDENT.sub("_", name).strip("_") or "t"


class RawReads(HostReads):
    """HostReads plus the names of the tensors whose data pointers host code reads.

    A tensor's names (`candidates`, best first) come from where host code first reads its
    `data_ptr()`: a case argument by its argument name, else the bindings of the outermost
    host frame that binds it (_bindings: variables, then container elements and
    attributes, then loop and comprehension variables, which name one tensor after
    another), else `t<line>`. Names are made unique per launch (complete): two tensors of
    one launch never share a name; the same name in two launches may name two tensors
    (two calls of the host, as the TLX dump's jit argument names)."""

    def __init__(self, root: Path):
        super().__init__(root)
        self.cands: dict = {}  # id(tensor) -> candidate names, best first
        self.case_names: dict = {}  # id(tensor) -> case argument name
        self.read: dict = {}  # address -> [(seq, tensor)] (strong refs: ids stay unique)
        self.seq = 0
        self.objects: list = []  # every tensor named (kept alive)

    def register_case(self, call: dict) -> None:
        """The case's tensor arguments of one input, by argument name (list elements
        `name_k`)."""

        def walk(name, v):
            if isinstance(v, torch.Tensor):
                self.case_names[id(v)] = name
                self.objects.append(v)
            elif isinstance(v, (list, tuple)):
                for k, x in enumerate(v):
                    walk(f"{name}_{k}", x)
            elif isinstance(v, dict):
                for k, x in v.items():
                    walk(f"{name}_{k}", x)

        for name, v in call.items():
            walk(name, v)

    def __torch_function__(self, func, types, args=(), kwargs=None):
        result = super().__torch_function__(func, types, args, kwargs)
        if (not self._paused and getattr(func, "__name__", "") == "data_ptr"
                and type(result) is int and args and isinstance(args[0], torch.Tensor)):  # fmt: skip
            t = args[0]
            self.seq += 1
            self.read.setdefault(result, []).append((self.seq, t))
            if id(t) not in self.cands and id(t) not in self.case_names:
                self.cands[id(t)] = self._names(t, sys._getframe(1))
                self.objects.append(t)
        return result

    def _names(self, t: torch.Tensor, frame) -> list:
        best, line = [], None
        while frame is not None:
            path = Path(frame.f_code.co_filename)
            if path.is_absolute() and path.resolve().is_relative_to(self.root):
                line = line or frame.f_lineno
                got = _bindings(frame.f_locals, t, _loop_vars(frame.f_code))
                if got:
                    best = got  # the outermost frame that binds it
            frame = frame.f_back
        return best or [f"t{line or 0}"]

    def candidates(self, t: torch.Tensor) -> list:
        if id(t) in self.case_names:
            return [self.case_names[id(t)]]
        return self.cands.get(id(t)) or [f"t{id(t) & 0xFFFF}"]

    def tensor_name(self, t: torch.Tensor) -> str:
        return self.candidates(t)[0]

    # ------------------------------------------------------------- resolution

    def resolve(self, address: int) -> dict | None:
        """{tensor (object), elem_off, rule, alternatives} for an address (module doc), or
        None."""
        if not address:
            return None
        exact = [(s, t) for s, t in self.read.get(address, ()) if _alive(t)]
        if exact:
            return _pick(exact, address, "exact data_ptr read", self)
        inside = [(s, t) for a, ts in self.read.items() for s, t in ts
                  if _alive(t) and _in_storage(t, address) and t.data_ptr() <= address
                  and (address - t.data_ptr()) % t.element_size() == 0]  # fmt: skip
        if inside:
            top = max(t.data_ptr() for _s, t in inside)
            return _pick([(s, t) for s, t in inside if t.data_ptr() == top], address,
                         "inside a tensor whose data_ptr was read", self)  # fmt: skip
        live = []
        for refs in self._live.values():
            for r in refs:
                t = r()
                if t is not None and _in_storage(t, address) and t.data_ptr() <= address and (
                    address - t.data_ptr()) % t.element_size() == 0:  # fmt: skip
                    live.append((0, t))
        if live:
            top = max(t.data_ptr() for _s, t in live)
            return _pick([(s, t) for s, t in live if t.data_ptr() == top], address,
                         "in the storage of a live tensor", self)  # fmt: skip
        return None


def _alive(t) -> bool:
    try:
        t.untyped_storage()
    except RuntimeError:
        return False
    return True


def _in_storage(t: torch.Tensor, address: int) -> bool:
    s = t.untyped_storage()
    lo = s.data_ptr()
    return s.nbytes() > 0 and lo <= address < lo + s.nbytes()


def _span(t: torch.Tensor) -> int:
    if t.numel() == 0:
        return 0
    return 1 + sum((n - 1) * abs(s) for n, s in zip(t.shape, t.stride()))


def _pick(cands: list, address: int, rule: str, reads: RawReads) -> dict:
    """The candidate with the largest element span, then the earliest read (module doc)."""
    uniq: dict = {}
    for s, t in cands:
        if id(t) not in uniq or s < uniq[id(t)][0]:
            uniq[id(t)] = (s, t)
    ordered = sorted(uniq.values(), key=lambda st: (-_span(st[1]), st[0]))
    t = ordered[0][1]
    alts = [reads.tensor_name(x) for _s, x in ordered[1:]]
    return {"tensor": t, "elem_off": (address - t.data_ptr()) // t.element_size(),
            "rule": rule, "alternatives": alts}  # fmt: skip


def _bindings(f_locals, t, loop_vars=frozenset()) -> list:
    """The names a frame's locals give the object `t`, best first: variables, then elements
    of list, tuple or dict variables and attributes of object variables (`self.x`), then
    variables that are loop or comprehension targets (`loop_vars`); names without a
    leading underscore first in each group."""
    direct, inner, loops = [], [], []
    for var, val in list(f_locals.items()):
        if val is t:
            (loops if var in loop_vars else direct).append(var)
        elif isinstance(val, (list, tuple)):
            inner += [f"{var}_{k}" for k, x in enumerate(val) if x is t]
        elif isinstance(val, dict):
            inner += [f"{var}_{_clean(str(k))}" for k, x in val.items() if x is t]
        elif hasattr(val, "__dict__") and not isinstance(val, type):
            try:
                attrs = vars(val)
            except TypeError:
                continue
            inner += [f"{var}_{a}" for a, x in attrs.items() if x is t]
    out = []
    for group in (direct, inner, loops):
        pub = sorted(g for g in group if not g.startswith("_"))
        out += [_clean(g) for g in pub + sorted(g for g in group if g.startswith("_"))]
    return list(dict.fromkeys(out))


_LOOP_VARS: dict = {}


def _loop_vars(code) -> frozenset:
    """The local names a code object stores as `for` loop or comprehension targets (the
    store right after a FOR_ITER, unpacked targets included)."""
    got = _LOOP_VARS.get(code)
    if got is None:
        names, after = set(), 0
        for ins in dis.get_instructions(code):
            if ins.opname == "FOR_ITER":
                after = 1
                continue
            if after:
                if ins.opname.startswith("UNPACK_"):
                    after = 1 + (ins.arg or 0)
                    continue
                if ins.opname.startswith("STORE_FAST"):
                    v = ins.argval
                    if ins.opname == "STORE_FAST_LOAD_FAST" and isinstance(v, tuple):
                        v = v[0]
                    names |= set(v) if isinstance(v, tuple) else {v}
                    after -= 1 if ins.opname != "STORE_FAST_STORE_FAST" else 2
                    after = max(after, 0)
                    continue
                if ins.opname.startswith("STORE_"):  # a target that is no local
                    after -= 1
                    continue
                after = 0
        got = _LOOP_VARS[code] = frozenset(names)
    return got


# ------------------------------------------------------------------ LaunchRecords

_TENSORMAP = {"kind": "bytes", "size": 128, "align": 64}


def _ld_param_fields(ptx: str, name: str) -> list:
    """(offset, bytes) of every element the kernel reads from parameter `name` with
    ld.param (a vector load is one element per lane): frontend/cute/host_patches.py's
    _ld_param_fields (copied: that module needs the CuTe DSL)."""
    out = set()
    pattern = (
        r"ld\.param(?:\.v(\d))?\.[a-z]+(\d+)\s[^;\[]*\[\s*"
        + re.escape(name)
        + r"\s*(?:\+\s*(\d+))?\s*\]"
    )
    for m in re.finditer(pattern, ptx):
        n, size, off = int(m[1] or 1), int(m[2]) // 8, int(m[3] or 0)
        out |= {(off + k * size, size) for k in range(n)}
    return sorted(out)


def complete(raw: dict, model, reads: RawReads) -> tuple:
    """(the LaunchRecord of a raw launch of the driver model, {name: tensor} it names,
    [(KIR param name, value)] of its scalars). Every parameter interpreted (module doc):
    kind tensormap (a 128-byte `.align 64` parameter: the CUtensorMap decoded, its
    `base` the tensor its global address names, the encode call that made it), aggregate
    (the fields the kernel reads with ld.param, a pointer field named like a pointer),
    ptr (named) or scalar."""
    mod = model.modules[raw["module"]]
    named: dict = {}  # name -> tensor, unique in this launch
    here: dict = {}  # id(tensor) -> its name in this launch
    scalars: list = []
    params = []

    def name_of(t) -> str:
        if id(t) not in here:
            cands = reads.candidates(t)
            nm = next((c for c in cands if c not in named), None)
            k = 2
            while nm is None:
                nm = f"{cands[0]}_{k}" if f"{cands[0]}_{k}" not in named else None
                k += 1
            here[id(t)], named[nm] = nm, t
        return here[id(t)]

    for p in raw["params"]:
        p = dict(p)
        b = bytes.fromhex(p["bytes"])
        p["ptx"] = p["name"]
        if all(p[k] == v for k, v in _TENSORMAP.items()):
            try:
                d = ptx_launch.decode(b)
            except ptx_launch.LaunchError as e:
                p.update(kind="aggregate", tensormap_error=str(e), fields=[],
                         name=f"param{p['i']}")  # fmt: skip
                params.append(p)
                continue
            got = reads.resolve(d["address"]) if d["address"] else None
            base, nm = [], ""
            if got is not None:
                nm = name_of(got["tensor"])
                base = [_candidate(nm, got)]
            enc = model.encode_record(b)
            p.update(kind="tensormap", name=f"param{p['i']}",
                     tensormap=d | {"base": base, "encode": None if enc is None else
                                    {"index": enc["index"], "loc": enc["loc"], "call": enc["call"]}})  # fmt: skip
            if got is not None:
                p["resolved"] = _resolved(got, nm)
        elif p["kind"] == "bytes":
            p.update(kind="aggregate", name=f"param{p['i']}")
            fields = []
            for off, size in _ld_param_fields(mod.ptx, p["ptx"]):
                v = int.from_bytes(b[off : off + size], "little")
                f = {"off": off, "size": size, "name": f"param{p['i']}_{off}", "value": v,
                     "kind": "scalar"}  # fmt: skip
                got = reads.resolve(v) if size == 8 and v else None
                if got is not None:
                    nm = name_of(got["tensor"])
                    f.update(
                        kind="ptr",
                        tensor=[_candidate(nm, got)],
                        resolved=_resolved(got, nm),
                    )
                else:
                    scalars.append((f["name"], v, size))
                fields.append(f)
            p["fields"] = fields
        else:
            v = int.from_bytes(b, "little")
            p["value"] = v
            got = reads.resolve(v) if p["size"] == 8 and v else None
            if got is not None:
                nm = name_of(got["tensor"])
                p.update(kind="ptr", name=nm, tensor=[_candidate(nm, got)],
                         resolved=_resolved(got, nm))  # fmt: skip
            else:
                if p["kind"] == "ptr":
                    p["declared_ptr"] = True
                p.update(kind="scalar", name=f"param{p['i']}")
                scalars.append((p["name"], v, p["size"]))
        params.append(p)
    return (
        {**{k: v for k, v in raw.items() if k != "params"}, "params": params},
        named,
        scalars,
    )


def _candidate(name: str, got: dict) -> dict:
    t = got["tensor"]
    s = t.untyped_storage()
    lo = s.data_ptr()
    return {"tensor": name, "storage": [lo, lo + s.nbytes()], "elem_off": got["elem_off"],
            "match": "exact" if got["elem_off"] == 0 else "inside"}  # fmt: skip


def _resolved(got: dict, name: str) -> dict:
    return {"tensor": name, "elem_off": got["elem_off"],
            "rule": got["rule"], "alternatives": got["alternatives"]}  # fmt: skip


def snapshot(t: torch.Tensor) -> dict:
    """The TLX dump's argument snapshot of a tensor (capture._tensor)."""
    return capture._tensor(t)


def storage_key(t: torch.Tensor):
    return _key(t)


__all__ = ["RawReads", "complete", "snapshot", "storage_key", "weakref"]
