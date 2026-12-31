# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""rawptx to_kir: the per-kernel TLX-format dumps of `rawptx dump` -> P0, P0-6 and P1 KIRs
and report.json, with the TTGIR frontend's to_kir machinery (frontend/ttgir/to_kir.py:
translate_all, Report, geometries, _document, _input, the host-side checks) and the PTX
core (frontend/ptx), references/frontend_rawptx.md.

    rawptx to_kir --dump-root DIR --case CASE.json [--jobs N]

Per kernel directory DIR/<kernel>/ (dump.py) to_kir.translate_all runs with this module's
build_ptx and build_nb in place of the TTGIR ones (the same Facts -> KIR assembly, with
these differences, all for code that comes with no TTGIR and no source):

* family: the dump's per-spec `family` (dump.family_of: Triton/TLX PTX "ttgir", CuTe/NVVM
  PTX "cute") picks the core's policy (roles: Triton's warp-specialize dispatch or CuTe's
  warp partition; vectorized or per-thread events; `while` budget), with the rawptx
  overrides: KIR locations are PTX lines (`loc_mode` "ptx_line": `<kernel dir>/<spec>.ptx:
  <line>`, the instruction's line in the PTX the dump wrote; its `.loc` file:line, where
  the PTX has one, is shown beside it in the report), barrier names by offset, TMA through
  host CUtensorMaps by their decoded bytes (`desc_names` "tma", `tma` "footprint": the
  CuTe convention, since the host encoded them itself: `tma<k>_<base>`, extents and
  strides from the decoded descriptor per launch, a load also a footprint gload of the
  base and a store a gstore of it, so a TMA store and pointer stores write one tensor);
* parameters: named by the LaunchRecords (host.py): a pointer by its tensor (in every
  launch, else unnamed), an interior pointer with `param<i>.off`, scalars `param<i>`,
  struct fields `param<i>_<off>`;
* work anchors: load anchors only, matched on PTX lines (`{"load": T, "where": TEXT}`: the
  `ld.global` instructions on a PTX line whose text or `<spec>.ptx:<line>` contains TEXT);
* checks the TTGIR assembly makes from its snapshots and this one from the records: every
  in-extent element of a host tensormap lies in its base tensor's allocation (per launch),
  event locations are lines of the analyzed PTX.
"""

import argparse
import json
import os
import re
import sys
from pathlib import Path

from .. import kir as kir_contract
from ..ptx import nbar, p1specs, parse as ptx_parse, tma as ptx_tma, translate as T
from ..ttgir import kir_build as K, to_kir as TK
from ..ttgir.to_kir import KirError

_ORIG_LOCS = T._locs


def _locs(fn, pol) -> tuple:
    """translate._locs with the rawptx mode `ptx_line`: every instruction's KIR loc is its
    PTX line (pol["ptx_loc"]:line); its source frame the PTX file and line."""
    if pol.get("loc_mode") != "ptx_line":
        return _ORIG_LOCS(fn, pol)
    name, path = pol["ptx_loc"], pol.get("ptx_path", pol["ptx_loc"])
    locs, srcs = {}, {}
    for i in fn.instructions():
        locs[id(i)] = f"{name}:{i.line}"
        srcs[id(i)] = (path, i.line)
    return locs, srcs


def _one_issuer_per_warp(tr) -> bool:
    """tma._one_thread for rawptx: the statically known issuing threads of a TMA or bulk
    load are one thread, or one lane in each of several warps (TLX's elected lane of warps
    0-1 splitting a block): either way each issuing thread's copy is an event of its own,
    with that thread's operands (Translator.barrier_event `lanes`). The TLX dump instead
    merges such copies into one block event by the descriptor's TTGIR block (policy
    `blocks`), which embedded PTX does not carry."""
    act = tr.active(tr.split_mask()[1])
    return act is not None and len({t // 32 for t in act}) == len(act)


def install() -> None:
    """Route the core's locations and the TTGIR to_kir's builders to this module."""
    T._locs = _locs
    TK.build_ptx = build_ptx
    TK.build_nb = build_nb
    ptx_tma._one_thread = _one_issuer_per_warp


# ------------------------------------------------------------------ parameters


def param_table(records: list, fn) -> list:
    """Memory's parameter view of a variant's LaunchRecords (translate.param_table's form):
    names from the records (host.py), a pointer or pointer field named by its tensor only
    where every record names the same one (else unnamed: an access through it is Data),
    with `off_param` where some record points inside it; a tensormap's base from its
    decoded address (tma.desc_base over the records' candidates)."""
    out, taken = [], {}
    for k, p in enumerate(records[0]["params"]):
        kind = p["kind"]
        kinds = {r["params"][k]["kind"] for r in records}
        entry = {"ptx": fn.params[k].name, "kind": kind, "name": p["name"], "size": p["size"],
                 "fields": {}}  # fmt: skip
        if kind == "ptr" or (kinds == {"ptr", "scalar"} and kind == "scalar"):
            got = _pointer([r["params"][k] for r in records])
            if got is None:
                entry.update(kind="ptr", name=f"param{k}.unnamed")
            else:
                entry.update(kind="ptr", name=got[0])
                if got[1]:
                    entry["off_param"] = f"param{k}.off"
        elif kind == "aggregate":
            for f in p.get("fields") or ():
                fs = [
                    next(x for x in r["params"][k]["fields"] if x["off"] == f["off"])
                    for r in records
                ]
                fk = {x["kind"] for x in fs}
                field = {"size": f["size"], "kind": "scalar", "name": f["name"]}
                if "ptr" in fk:
                    got = _pointer(fs)
                    field.update(
                        kind="ptr", name=got[0] if got else f"{f['name']}.unnamed"
                    )
                    if got and got[1]:
                        field["off_param"] = f"{f['name']}.off"
                entry["fields"][f["off"]] = field
        elif kind == "tensormap":
            entry["base"], entry["aliases"] = ptx_tma.desc_base(records, k, [], taken)
        if p.get("scratch"):  # Triton's global scratch (dump.py): in-kernel descriptors
            entry.update(kind="ptr", scratch=True, name=p.get("name") or f"param{k}")
        if len(kinds - {"ptr", "scalar"}) and len(kinds) > 1:
            raise KirError(
                f"parameter {k} has kinds {sorted(kinds)} in the launches", kind="error"
            )
        out.append(entry)
    return out


def _pointer(ps: list):
    """(tensor name, any interior offset) of a pointer parameter or field in every record,
    else None (a record with no tensor, or another one)."""
    names = {(x.get("resolved") or {}).get("tensor") for x in ps}
    if len(names) != 1 or None in names:
        return None
    return names.pop(), any((x.get("resolved") or {}).get("elem_off") for x in ps)


def _positions(params: list):
    """(position key, the dict naming its tensor) of each pointer parameter, pointer field
    and tensormap base of a LaunchRecord."""
    for p in params:
        if p.get("resolved"):
            yield (p["i"], None), p
        for f in p.get("fields") or ():
            if f.get("resolved"):
                yield (p["i"], f["off"]), f


def plain_tensors(args: dict) -> set:
    """The launch's tensors whose 64-bit loads hold no pointer (dump.writes_of, build_nb):
    integer tensors whose recorded contents hold no address (translate.plain_tensors), and
    floating-point tensors (a pointer stored in one would be a type pun)."""
    floats = {n for n, a in args.items()
              if a["kind"] == "tensor" and a["dtype"].startswith(("float", "bfloat"))}  # fmt: skip
    return set(T.plain_tensors([args])) | floats


def views_as_allocations(launches: list) -> list:
    """The launches with each recorded integer view (a tensor at a storage offset whose
    contents the dump recorded, row-major contiguous) given as an allocation of its own:
    storage offset 0, its storage the bytes of its elements. Its recorded contents are its
    elements in index order, which are the element offsets a load computes from the
    pointer the host passed (its data_ptr), so a metadata `load` of them is exact (as the
    TTGIR to_kir takes a view, _metadata_problem, judging its whole storage); an access
    outside its elements is outside the tensor (P0-1), and only a written tensor whose
    bytes overlap its elements shares its storage."""
    import copy  # noqa: PLC0415

    out = []
    for inp, la in launches:
        views = [n for n, a in la["args"].items()
                 if a.get("kind") == "tensor" and a.get("storage_offset") and "values" in a
                 and _row_major(a["shape"], a["strides"])]  # fmt: skip
        if views:
            la = copy.deepcopy(la)
            for n in views:
                a = la["args"][n]
                numel = 1
                for d in a["shape"]:
                    numel *= int(d)
                a["view_of"] = {
                    "storage": a["storage"],
                    "storage_offset": a["storage_offset"],
                }
                a["storage"] = [a["data_ptr"], a["data_ptr"] + numel * a["elem_bytes"]]
                a["storage_offset"] = 0
        out.append((inp, la))
    return out


def _row_major(shape: list, strides: list) -> bool:
    want, acc = [], 1
    for d in reversed(shape):
        want.insert(0, acc)
        acc *= d
    return list(strides) == want or acc <= 1


def unify_names(launches: list) -> list:
    """The launches of one spec with one tensor name per pointer position: a host that
    launches a kernel twice with tensors its variables name differently (a forward and a
    recompute) gives the names of the first launch; in a later launch the tensor at that
    position is also given under that name (an alias of its snapshot, its staleness
    kept), unless the name is another tensor's there (then the position stays as it is,
    and param_table leaves it unnamed)."""
    import copy  # noqa: PLC0415

    canon = {
        k: d["resolved"]["tensor"]
        for k, d in _positions(launches[0][1]["launch"]["params"])
    }
    out = [launches[0]]
    for inp, la in launches[1:]:
        la = copy.deepcopy(la)
        args = la["args"]
        for k, d in _positions(la["launch"]["params"]):
            c, n = canon.get(k), d["resolved"]["tensor"]
            if c is None or c == n or n not in args:
                continue
            if c in args and args[c].get("storage") != args[n].get("storage"):
                continue
            args[c] = args[n]
            if n in la.get("stale", {}):
                la["stale"][c] = la["stale"][n]
            d["resolved"] = {**d["resolved"], "tensor": c}
            for cand in d.get("tensor") or ():
                if cand["tensor"] == n:
                    cand["tensor"] = c
            tm = d.get("tensormap")
            for cand in (tm or {}).get("base") or ():
                if cand["tensor"] == n:
                    cand["tensor"] = c
            if d.get("kind") == "ptr" and d.get("name") == n:
                d["name"] = c
        out.append((inp, la))
    return out


# ------------------------------------------------------------------ work anchors


def anchor_sites(work: dict, fn, ptx_lines: list, ptx_name: str) -> list:
    """Load-anchor sites on PTX lines (module doc), in translate's dict form."""
    sites = []
    instrs = fn.instructions()
    for field, anchors in (work or {}).items():
        if not isinstance(anchors, list) or not all(
            isinstance(a, dict) and set(a) == {"load", "where"} for a in anchors
        ):
            raise KirError(f"work field {field!r}: rawptx takes load anchors only "
                           '[{"load": tensor, "where": text}]', kind="error")  # fmt: skip
        hit = False
        for a in anchors:
            for k, i in enumerate(instrs):
                if not i.opcode.startswith("ld.global") and not (
                    i.opcode.startswith("ld.") and ".global" in i.opcode
                ):
                    continue
                text = ptx_lines[i.line - 1] if 0 < i.line <= len(ptx_lines) else ""
                if a["where"] in text or a["where"] in f"{ptx_name}:{i.line}":
                    sites.append({"field": field, "kind": "load", "instr": (fn.name, k, i.line),
                                  "detail": {"tensor": a["load"], "where": a["where"]}})  # fmt: skip
                    hit = True
        if not hit:
            raise KirError(f"work field {field!r}: no ld.global of {fn.name} on a PTX line "
                           f"matching {[a['where'] for a in anchors]}", kind="error")  # fmt: skip
    return sites


# ------------------------------------------------------------------ assembly


def _policy(where: Path, dump: dict, key: str, case: dict, records: list, fn, table,
            launches: list, extra: dict | None = None) -> dict:  # fmt: skip
    spec = dump["specs"][key]
    family = spec.get("family") or "ttgir"
    tensors: dict = {}
    for _inp, la in launches:
        for n, a in la["args"].items():
            if a["kind"] == "tensor":
                tensors.setdefault(n, {"elem_bytes": a["elem_bytes"],
                                       **TK.float_tensor(case, n, a["dtype"])})  # fmt: skip
    pol = T.policy(family, src_root=dump["src_root"], params=table, tensors=tensors,
                   loc_mode="ptx_line", ptx_loc=f"{where.name}/{spec['ptx']}",
                   ptx_path=str((where / spec["ptx"]).resolve()), barrier_names="offset",
                   tma="footprint", desc_names="tma", **(extra or {}))  # fmt: skip
    if ".loc" not in (where / spec["ptx"]).read_text():
        # no .loc chain tells a TLX kernel's barrier allocations apart (mem.init_key):
        # split the runs of slots by their dynamic uses, as for CuTe
        pol["barrier_split"] = True
    if case.get("max_iters"):
        pol["max_iters"] = int(case["max_iters"])
    return pol


def _shared_keys(case: dict, launches: list) -> dict:
    """Policy keys the TTGIR to_kir derives from the case, derived the same way:
    `data_pred_ok`, the tensors whose intended writes are `unchecked` in every input."""
    return {"data_pred_ok": TK._unchecked_everywhere(case, launches)}


def _check_names(case: dict, tensor_names: set, kernel: str) -> None:
    for key_ in ("tensors", "intended_writes"):
        unknown = sorted(TK._case_names(case, key_) - tensor_names)
        if unknown:
            raise KirError(f"case `{key_}` of {kernel} names {unknown}, which are no tensors "
                           f"of its launches (they are {sorted(tensor_names)})", kind="error")  # fmt: skip


def build_ptx(
    where: Path,
    dump: dict,
    key: str,
    case: dict,
    geometry: tuple | None = None,
    p1: bool = False,
    written_only: bool = False,
):  # noqa: C901
    """to_kir.build_ptx for a rawptx dump (module doc); with `written_only`, the tensors
    the translation writes (to_kir.p0_written)."""
    launches = views_as_allocations(unify_names(TK._launches(dump, key)))
    if geometry is not None:
        launches = TK._geometry_launches(launches, geometry)
    spec = dump["specs"][key]
    records = [la["launch"] for _, la in launches]
    text = (where / spec["ptx"]).read_text()
    try:
        module = ptx_parse.parse(text)
        fn = module.function(records[0]["entry"])
    except (ptx_parse.PtxSyntaxError, KeyError) as e:
        raise KirError(f"{spec['ptx']}: {type(e).__name__}: {e}", kind="error") from e
    if p1 and not any(T.p1_present(fn.instructions()).values()):
        return None, {s: ("none", p1specs.NONE[s]) for s in p1specs.SPECS}
    table = param_table(records, fn)
    names = {
        n for _i, la in launches for n, a in la["args"].items() if a["kind"] == "tensor"
    }
    _check_names(case, names, dump["kernel"])
    annotations = TK._annotations(case, [inp["name"] for inp, _ in launches], key)
    work = case.get("work", {})
    sites = anchor_sites(work, fn, text.split("\n"), f"{where.name}/{spec['ptx']}")
    family = spec.get("family") or "ttgir"
    pol = _policy(where, dump, key, case, records, fn, table, launches, {
        "work": {"fields": list(work), "mode": "gate" if family == "ttgir" else "each",
                 "per": T.per_fields(annotations), "sites": sites},
        "det": case.get("determinism") is True and not p1,
        **_shared_keys(case, launches), **TK._gsync_policy(case)})  # fmt: skip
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
    _check_roles(
        pol["ptx_loc"], text, roles, work, facts.work_events, metadata, written, dump
    )
    elem_bytes = {n: t["elem_bytes"] for n, t in facts.tensors.items()}
    snap0 = launches[0][1]["args"]
    for ann in annotations.values():
        seg = ann.get("segments")
        if seg:
            elem_bytes.setdefault(seg["offsets"], snap0[seg["offsets"]]["elem_bytes"])
            metadata.add(seg["offsets"])
    params = [{"name": n, "type": f"i{w}"} for n, w in facts.params.items()]
    tensors = []
    TK._flatten_metadata(launches, metadata)
    ranks = TK._ranks(case, launches, annotations, metadata)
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
        if name in facts.sync:  # metadata where the kernel also reads words of it
            # plainly, then `metadata_written` (kir.md change 41)
            tensors[-1].update(role="workspace", segments=None,
                               elem_bytes=facts.sync[name] // 8, sync={"width": facts.sync[name]})  # fmt: skip
            if name in metadata:
                tensors[-1]["metadata_written"] = True
            else:
                tensors[-1].pop("metadata_written", None)
        params += [{"name": f"{name}.{f}.{i}", "type": "i64"}
                   for i in range(rank) for f in ("shape", "stride")]  # fmt: skip
    synthetic = [dict(v) for v in (facts.values or [{}] * len(launches))]
    while len(synthetic) < len(launches):
        synthetic.append({})
    tensors += _desc_tensors(
        facts.descs, annotations, written, launches, params, synthetic
    )
    if facts.clc:
        TK._add_clc(tensors, params)
    if geometry is not None and facts.clc:
        raise KirError("CLC with a preferred cluster geometry (gap: which clusters a "
                       "try_cancel may cancel when the sizes mix is not modeled)")  # fmt: skip
    for region, _rec in facts.protocols:
        name = f"__proto{region.k}"
        tensors.append({"name": name, "kind": "global", "elem_bytes": 4,
                        "shape": [K.var(f"{name}.shape.0", 64)], "strides": [K.var(f"{name}.stride.0", 64)],
                        "segments": None, "role": "input", "metadata": True})  # fmt: skip
        params += [
            {"name": f"{name}.{f}.0", "type": "i64"} for f in ("shape", "stride")
        ]
    doc = TK._document(dump, key, case, "ptx", facts.target, params, tensors, facts.barriers,
                       roles, launches, written, {}, facts.clc, facts.cluster, sync=facts.sync,
                       protocols=facts.protocols, block=tuple(facts.block), synthetic=synthetic)  # fmt: skip
    _check_desc_extents(facts.descs, launches, synthetic)
    if geometry is not None:
        doc["case"]["name"] += TK.geometry_suffix(geometry)
    if p1:
        doc |= T.p1_top(facts)
    if facts.representative:
        doc["representative"] = list(facts.representative)
    doc |= T.notes_top(facts)
    return (doc, results) if p1 else doc


def _check_roles(
    ptx_loc, text, roles, work, work_events, metadata, written, dump
) -> None:
    nlines = text.count("\n") + 1
    for role in roles:
        for ev in TK.events_of(role["body"]):
            name, _, line = ev["loc"].rpartition(":")
            if name != ptx_loc or not line.isdigit() or not 1 <= int(line) <= nlines:
                raise KirError(f"{ev['ev']} in role {role['name']} has location {ev['loc']!r}, "
                               f"not a line of {ptx_loc}", kind="error")  # fmt: skip
    if work and not work_events:
        raise KirError(f"no block defines all work fields {sorted(work)}", kind="error")
    # (a metadata tensor the kernel writes is marked `metadata_written`: kir.md change 41)


def _span(shape, strides) -> int:
    return (
        1 + sum((int(n) - 1) * abs(int(s)) for n, s in zip(shape, strides))
        if all(int(n) > 0 for n in shape)
        else 0
    )


def _desc_tensors(descs: dict, annotations: dict, written: set, launches: list,
                  params: list, synthetic: list) -> list:  # fmt: skip
    """The KIR desc tensors of Facts.descs: a host tensormap (`tma<k>_<base>`) with its
    synthetic extents, an in-kernel descriptor load's box descriptor, a bulk copy's 1-D
    descriptor over its base (extent: the base's element span per launch, a synthetic
    param `<name>.shape.0`, stride 1)."""
    out = []
    for name, d in descs.items():
        if d["kind"] == "bulk":
            pname = f"{name}.shape.0"
            params.append({"name": pname, "type": "i64"})
            for j, (_inp, la) in enumerate(launches):
                b = la["args"][d["base"]]
                synthetic[j][pname] = _span(b["shape"], b["strides"])
            out.append({"name": name, "kind": "desc", "elem_bytes": d["elem_bytes"],
                        "shape": [K.var(pname, 64)], "strides": [K.const(1, 64)],
                        "box": d["box"], "role": "input", "segments": None, "metadata": False})  # fmt: skip
            continue
        if d["kind"] == "box":
            out.append({"name": name, "kind": "desc", "elem_bytes": d["elem_bytes"],
                        "shape": d["shape"], "strides": d["strides"], "box": d["box"],
                        "role": "input", "segments": None, "metadata": False})  # fmt: skip
            continue
        if d["kind"] != "host":
            raise KirError(f"{d['kind']} descriptor {name}: not modeled by rawptx")
        ann = annotations.get(d.get("base") or name, {})
        out.append({"name": name, "kind": "desc", "elem_bytes": d["elem_bytes"],
                    "shape": d["shape"], "strides": d["strides"], "box": d["box"],
                    "role": "output" if name in written else "input",
                    "segments": None, "metadata": False})  # fmt: skip
        if ann.get("segments"):
            out[-1]["segments_note"] = "base segments not inherited (rawptx)"
        if "origin" in d:
            out[-1]["origin"] = d["origin"]
    return out


def _check_desc_extents(descs: dict, launches: list, synthetic: list) -> None:
    """Every in-extent element of each host tensormap (offsets off + sum c_i * stride_i
    from its base's data pointer) lies in the base tensor's allocation, per launch
    (to_kir._check_extents; TMA clips at the extents, so extents beyond the allocation
    would hide out-of-bounds accesses). KirError otherwise."""
    for name, d in descs.items():
        if d["kind"] != "host" or "origin" in d or not d.get("base"):
            continue
        for j, (inp, la) in enumerate(launches):
            vals = synthetic[j]
            try:
                shape = [K.evaluate(e, vals) for e in d["shape"]]
                strides = [K.evaluate(e, vals) for e in d["strides"]]
            except (ValueError, KeyError) as e:
                raise KirError(f"input {inp['name']}: extents of {name}: {e}") from e
            off = int(vals.get(f"{name}.off", 0))
            base = la["args"][d["base"]]
            if off == 0:
                TK._check_extents(inp["name"], name, shape, strides, d["base"], base)
                continue
            dense = (
                TK._outside(
                    base["shape"],
                    base["strides"],
                    [_span(base["shape"], base["strides"])],
                    [1],
                )
                is None
            )
            lo = off + sum(min(0, (n - 1) * s) for n, s in zip(shape, strides))
            hi = off + sum(max(0, (n - 1) * s) for n, s in zip(shape, strides))
            if not dense or lo < 0 or hi >= _span(base["shape"], base["strides"]):
                raise KirError(f"input {inp['name']}: TMA descriptor {name} at element offset "
                               f"{off} of {d['base']} (shape {shape}, strides {strides}) has "
                               f"in-extent elements outside {d['base']} (shape {base['shape']})")  # fmt: skip


def build_nb(
    where: Path, dump: dict, key: str, case: dict, geometry: tuple | None = None
) -> dict:
    """to_kir.build_nb for a rawptx dump (the P0-6 barrier pass, module doc)."""
    launches = views_as_allocations(unify_names(TK._launches(dump, key)))
    if geometry is not None:
        launches = TK._geometry_launches(launches, geometry)
    spec = dump["specs"][key]
    records = [la["launch"] for _, la in launches]
    text = (where / spec["ptx"]).read_text()
    try:
        module = ptx_parse.parse(text)
        fn = module.function(records[0]["entry"])
    except (ptx_parse.PtxSyntaxError, KeyError) as e:
        raise KirError(f"{spec['ptx']}: {type(e).__name__}: {e}", kind="error") from e
    table = param_table(records, fn)
    pol = _policy(where, dump, key, case, records, fn, table, launches,
                  _shared_keys(case, launches))  # fmt: skip
    pol["tensors"] = {
        n: {k: t[k] for k in ("elem_bytes", "float", "float_meta") if k in t}
        for n, t in pol["tensors"].items()
    }
    plain = frozenset.intersection(*(frozenset(plain_tensors(la["args"])) - {
        n for n, w in la["stale"].items() if w} for _, la in launches))  # fmt: skip
    pol["nb_written"] = nbar.writes(text, fn.name, pol["params"], module, plain)
    if pol["nb_written"] is None:  # (unknown from the PTX alone: to_kir.p0_written)
        pol["nb_written"] = TK.p0_written(build_ptx, where, dump, key, case, geometry)
    written = set(pol["nb_written"] or ())
    snap0 = launches[0][1]["args"]
    pol["nb_meta"] = frozenset(
        n for n, a in snap0.items()
        if a["kind"] == "tensor" and len(a["shape"]) == 1
        and ("values" in a or all(TK._given(case, inp, n) is not None for inp, _ in launches))
        and not any(TK._metadata_problem(n, la, written) for inp, la in launches
                    if TK._given(case, inp, n) is None))  # fmt: skip
    facts = nbar.translate(text, fn.name, records, pol, module)
    if facts.refusals:
        raise KirError(facts.refusals[0]["msg"], kind=facts.refusals[0]["kind"])
    name = f"{dump['case']}/{key}" + (TK.geometry_suffix(geometry) if geometry else "")
    doc = TK._nb_document(facts, dump, case, launches, (key, spec, written, name))
    if facts.witness is not None:
        TK._add_witness(
            doc, facts.witness, dump, case, launches, (key, spec, written, name)
        )
    return doc


# ------------------------------------------------------------------ the case per kernel


def _pick(d, entry: str):
    """A per-kernel case value: by the entry's full name, else a unique key it starts with,
    else "*"."""
    if not isinstance(d, dict):
        return d
    if entry in d:
        return d[entry]
    pre = [k for k in d if k != "*" and entry.startswith(k)]
    if len(pre) > 1:
        raise SystemExit(f"case keys {pre} all match kernel {entry}")
    if pre:
        return d[pre[0]]
    return d.get("*")


PER_KERNEL = ("intended_writes", "tensors", "work", "metadata_contents", "elision_flags",
              "protocols", "gsync", "sync_tensors", "claims", "relay_channels",
              "clc_schedules", "max_iters")  # fmt: skip


def kernel_case(case: dict, entry: str) -> dict:
    """The TLX-format case of one kernel: the per-kernel keys (PER_KERNEL; case-level and
    per input, each a {kernel: value} map) picked for `entry`."""
    out = {k: v for k, v in case.items() if k not in PER_KERNEL}
    out["kernel"] = entry
    for k in PER_KERNEL:
        v = _pick(case.get(k), entry) if k in case else None
        if v is not None:
            out[k] = v
    out["inputs"] = []
    for inp in case["inputs"]:
        x = {k: v for k, v in inp.items() if k not in PER_KERNEL}
        for k in PER_KERNEL:
            if k in inp:
                v = _pick(inp[k], entry)
                if v is not None:
                    x[k] = v
        out["inputs"].append(x)
    return out


# ------------------------------------------------------------- write sets


# KIR events that only read the tensor or descriptor they name (every other event that names
# one may write it: stores, atomics, reductions, claims, takes, signals, dirty marks)
READ_EVENTS = ("gload", "gwait", "tma_load")


def written_tensors(kir: dict) -> set:
    """The tensors a P0 KIR may write: every tensor whose role is not "input" (outputs,
    workspaces, sync tensors) and every one an event other than a read names (READ_EVENTS:
    a claim, take or signal on a sync tensor, a store into a tensor the case calls input)."""
    names = {t["name"] for t in kir["tensors"] if t.get("role") != "input"}
    stack = [s for r in kir.get("roles", []) for s in r.get("body", [])]
    while stack:
        s = stack.pop()
        if s.get("op") == "event" and s.get("ev") not in READ_EVENTS:
            names.update(s[k] for k in ("tensor", "desc") if isinstance(s.get(k), str))
        for k in ("then", "else", "body"):
            stack.extend(s.get(k, []))
    return names


def kir_writes(root: Path, kdir: str, dump: dict, got: dict) -> dict:
    """{run-wide launch index: start of each storage it may write} for the launches of one
    kernel whose spec has a P0 KIR (`got`: translate_all's results): the tensors its KIR may
    write (written_tensors; every global write of a translated kernel is a KIR event on a
    named tensor, a TMA store a gstore of its base; anything else is refused) and its
    scratch, which tensormap.cp_fenceproxy writes with no KIR event. Left out: a spec whose
    KIR writes a descriptor (KIR desc tensors name no base) and a launch without one of
    the tensors it writes."""
    out = {}
    for key in dump["specs"]:
        r = got.get(("p0", key))
        if r is None or r.kind != "kir":
            continue
        kir = json.loads((root / kdir / f"{key}{TK.KIR_SUFFIX['p0']}").read_text())
        wrote = written_tensors(kir)
        outs = [t for t in kir["tensors"] if t["name"] in wrote]
        if any(t.get("kind") != "global" for t in outs):
            continue
        for _inp, la in unify_names(TK._launches(dump, key)):
            args = la["args"]
            if any(args.get(t["name"], {}).get("kind") != "tensor" for t in outs):
                continue
            scratch = [args.get(p["name"]) for p in la["launch"]["params"]
                       if p.get("scratch") or p.get("profile_scratch")]  # fmt: skip
            mine = [args[t["name"]] for t in outs] + [a for a in scratch if a]
            out[la["index"]] = {
                a["storage"][0] for a in mine if a.get("kind") == "tensor"
            }
    return out


def refine_stale(root: Path, kernels: list, got: dict) -> set:
    """The kernel dumps' stale entries (dump.py: per launch and argument, and per host
    read, the earlier launches that may write its data) narrowed to what the translated
    launches write (kir_writes; `got`: per kernel directory, translate_all's results).
    dump.py takes an earlier launch's write set from its PTX (translate.writes), else every
    argument and address hint of it, e.g. for a TMA store through a descriptor address the
    kernel reads back from the warp-specialize captures; a translated launch writes the
    storages kir_writes gives, so an entry for another argument or an address hint of it
    goes. The dumps whose entries change are rewritten; returns their directories."""
    dumps = {k["dir"]: json.loads((root / k["dir"] / "dump.json").read_text())
             for k in kernels}  # fmt: skip
    written: dict = {}
    for kdir, dump in dumps.items():
        written.update(kir_writes(root, kdir, dump, got.get(kdir, {})))
    args = {la["index"]: la["args"]
            for dump in dumps.values() for inp in dump["inputs"] for la in inp["launches"]}  # fmt: skip

    def stands(e: dict) -> bool:
        w = written.get(e["launch"])
        a = args.get(e["launch"], {}).get(e["param"]) or {}
        return w is None or (a.get("kind") == "tensor" and a["storage"][0] in w)

    changed = set()
    for kdir, dump in dumps.items():
        old = json.dumps(dump, sort_keys=True)
        for inp in dump["inputs"]:
            for la in inp["launches"]:
                la["stale"] = {n: kept for n, es in la["stale"].items()
                               if (kept := [e for e in es if stands(e)])}  # fmt: skip
            if "stale_reads" in inp:
                inp["stale_reads"] = [{**r, "writers": kept} for r in inp["stale_reads"]
                                      if (kept := [e for e in r["writers"] if stands(e)])]  # fmt: skip
        if json.dumps(dump, sort_keys=True) != old:
            (root / kdir / "dump.json").write_text(json.dumps(dump, indent=1))
            changed.add(kdir)
    return changed


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dump-root", required=True, type=Path)
    ap.add_argument("--case", required=True, type=Path)
    ap.add_argument("--jobs", type=int, default=1)
    args = ap.parse_args()
    install()
    os.environ.setdefault("LKV_FRONTEND", "ptx")
    case = json.loads(args.case.read_text())
    top = json.loads((args.dump_root / "dump.json").read_text())
    passes = TK.PASSES if os.environ.get("LKV_P1") != "0" else ("p0", "nb")
    only = case.get("analyze")
    todo = [k for k in top["kernels"]
            if not only or any(k["entry"] == a or k["entry"].startswith(a) for a in only)]  # fmt: skip

    def translate(k: dict, why: str = "") -> dict:
        dump_path = args.dump_root / k["dir"] / "dump.json"
        print(f"[rawptx to_kir] {k['dir']} ({k['entry'][:80]}): {len(k['specs'])} spec(s){why}",
              file=sys.stderr)  # fmt: skip
        return TK.translate_all(dump_path, kernel_case(case, k["entry"]), passes, args.jobs,
                                lambda pas, name, r: print(TK._line(pas, name, r), file=sys.stderr),
                                report=True)  # fmt: skip

    got = {k["dir"]: translate(k) for k in todo}
    # Entries only drop, through the write sets of launches with a P0 KIR (the tensors
    # their PTX writes, the same in every round): a round changes something only after the
    # one before translated a kernel anew, so one round per kernel suffices (stopping
    # earlier only keeps entries).
    for _ in todo:
        again = refine_stale(args.dump_root, top["kernels"], got)
        if not again & set(got):
            break
        for k in todo:
            if k["dir"] in again:
                got[k["dir"]] = translate(k, ", again: fewer stale entries (the translated "
                                             "launches' write sets)")  # fmt: skip
    failed = any(
        p == "p0" and r.kind != "kir" for g in got.values() for (p, _), r in g.items()
    )
    sys.exit(1 if failed else 0)


__all__ = [
    "build_ptx",
    "build_nb",
    "install",
    "kernel_case",
    "kir_writes",
    "main",
    "refine_stale",
    "param_table",
    "re",
    "kir_contract",
]
