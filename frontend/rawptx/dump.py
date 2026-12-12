# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""rawptx dump: run the real host code of an embedded-PTX implementation on CPU tensors and
record every launch it makes (references/frontend_rawptx.md).

    rawptx dump --case CASE.json --out DIR [--src SRC] [--inputs a,b]

The environment is pinned first (frontend/ttgir/host_env.py: variables the exported sources
read and compiler switches come from the case's `env` only). Then the host patches go in
(references/frontend_rawptx.md, "Trust base"): the TLX dump's device queries and placement (gpu_free.install:
torch.cuda.*, CudaOnCpu) for the case's `arch`, the driver stand-in for both bindings
(driver.py), the ptxas stand-in (ptxas.py), host-read tracking with tensor naming
(host.py RawReads), and the router module is imported from the export. Each input calls the
case's entry (the router) with the case's arguments; the host's launches are recorded as
they happen (driver.Model.on_launch): LaunchRecord (host.complete), argument snapshots,
the sources of their data (HostReads.launch). An input the host refuses (a `raise` or
`assert` of the exported sources, host_errors.py) keeps its earlier launches and records the
refusal; a driver call the stand-in does not model fails the dump.

Writes DIR/dump.json (all inputs and launches, the driver stand-in's records) and per
launched kernel (PTX entry) a TLX-format dump the to_kir step translates:
DIR/<kernel dir>/dump.json with one spec per distinct PTX of the entry,
DIR/<kernel dir>/<spec>.ptx (the PTX the host loaded, its `.target` as the host rewrote it).
"""

import argparse
import hashlib
import json
import re
import sys
import tempfile
from pathlib import Path

from ..ttgir import host_env

DEFAULT_OUT = Path("/tmp/lkv_out/rawptx")
TARGETS = {"sm_100": 100, "sm_103": 103}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--case", required=True, type=Path)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--inputs", help="comma-separated subset of input names")
    ap.add_argument(
        "--src", type=Path, help="exported source root (overrides src_root)"
    )
    ap.add_argument("--save-args", type=Path,
                    help="save each input's entry arguments here (rawptx record)")  # fmt: skip
    args = ap.parse_args()
    case = json.loads(args.case.read_text())
    if args.src:
        case["src_root"] = str(args.src.resolve())
    if case.get("recorded") and not Path(case["recorded"]).is_absolute():
        case["recorded"] = str((args.case.parent / case["recorded"]).resolve())
    out = args.out or DEFAULT_OUT / case["name"]
    try:
        run(case, out, set(args.inputs.split(",")) if args.inputs else None,
            args.save_args)  # fmt: skip
    finally:
        host_env.release()


def target_of(case: dict) -> str:
    m = re.fullmatch(r"sm_(10[03])a?", case.get("arch", ""))
    if not m:
        raise SystemExit(f"case arch {case.get('arch')!r}: expected sm_100a or sm_103a")
    return f"sm_{m[1]}"


def run(
    case: dict, out: Path, wanted: set | None = None, save_args: Path | None = None
) -> dict:  # noqa: C901
    out.mkdir(parents=True, exist_ok=True)
    root = Path(case["src_root"]).resolve()
    target = target_of(case)
    # The host's file-system caches (assembled cubins under ~/.cache or the temp
    # directory) start empty and stay in the dump: HOME and TMPDIR are the dump's own.
    fs = out / "host_fs"
    for d in ("home", "tmp"):
        (fs / d).mkdir(parents=True, exist_ok=True)
    own = {"HOME": str(fs / "home"), "TMPDIR": str(fs / "tmp")}
    pinned = host_env.pin(case.get("env", {}), [root], own)
    tempfile.tempdir = None  # re-read from TMPDIR
    # Imported only now (Triton and torch read their environment at import).
    import torch  # noqa: F401, PLC0415
    from triton import knobs  # noqa: PLC0415
    from triton.backends.nvidia.compiler import get_ptxas  # noqa: PLC0415

    from ..ttgir import case_args, dump as tdump, gpu_free  # noqa: PLC0415
    from ..ttgir.host_errors import host_rejection  # noqa: PLC0415
    from . import driver, host, ptxas  # noqa: PLC0415

    driver.ROOT[:] = [root]
    local = get_ptxas(TARGETS[target])
    tools = {"ptxas": {"path": local.path, "version": tdump.ptxas_version(local.path)},
             "cuobjdump": knobs.nvidia.cuobjdump.path}  # fmt: skip
    model = driver.Model(case["arch"], case["num_sms"], int(case.get("driver_version", 13000)),
                         tools)  # fmt: skip
    stand_in = ptxas.Ptxas(
        model, case["ptxas"] if "ptxas" in case else ptxas.Ptxas.UNSET
    )
    mode = gpu_free.install(case["num_sms"], target)
    _torch_extras(torch)
    restores = [driver.install_bindings(model), driver.install_ctypes(model),
                ptxas.install(stand_in)]  # fmt: skip
    reads = host.RawReads(root)
    rec = Recorder(model, reads, case.get("family"), regions_of(case))
    from . import record as recording  # noqa: PLC0415

    replay = (
        json.loads(Path(case["recorded"]).read_text()) if case.get("recorded") else None
    )
    if replay is not None and (replay.get("kind"), replay.get("version")) != (
        recording.KIND,
        recording.VERSION,
    ):
        raise SystemExit(f"case recorded {case['recorded']}: not a rawptx recording")
    saved: dict = {}  # input -> digests of its entry arguments (save_args)
    model.on_launch = rec.on_launch
    try:
        module, entry = tdump.load_entry(case, mode)
        inputs = []
        for inp in case["inputs"]:
            if wanted is not None and inp["name"] not in wanted:
                continue
            rec.begin(inp["name"])
            rejected = None
            host_env.seed_rngs()
            with mode, reads:
                call = (
                    _recorded_call(case, replay, inp["name"])
                    if replay is not None and inp["name"] in replay.get("inputs", {})
                    else case_args.build_call(case, inp, module)
                )
                reads.register_case(call)
                if save_args is not None or replay is not None:
                    with reads.paused():  # (the dump's own reads of the arguments)
                        _arguments(inp["name"], call, save_args, replay, saved)
                try:
                    entry(**call)
                except driver.Unmodeled:
                    raise
                except Exception as e:  # noqa: BLE001 - the host refusing an input is a result
                    if (rejected := host_rejection(e, root)) is None:
                        raise
            if model.errors:
                raise driver.Unmodeled(f"input {inp['name']}: {model.errors[0]}")
            got = rec.end()
            if rejected is None and not got["launches"]:
                rejected = "no launch (the host launched nothing)"
            if rejected is not None:
                got["host_error"] = rejected
                print(
                    f"[rawptx] the host rejected input {inp['name']}: {rejected}",
                    file=sys.stderr,
                )
            got["stale_reads"] = [{"op": r["op"], "loc": r["loc"], "after": r["after"],
                                   "sources": r["sources"]} for r in reads.reads]  # fmt: skip
            inputs.append(got)
            print(f"[rawptx] {inp['name']}: {len(got['launches'])} launch(es) "
                  f"{[la['entry'][:60] for la in got['launches']]}", file=sys.stderr)  # fmt: skip
        tdump.check_exported(root)
    finally:
        for r in reversed(restores):
            r()
    if save_args is not None:
        (save_args / "digests.json").write_text(json.dumps(saved, indent=1))
    env = host_env.record(pinned)
    return write(case, out, model, stand_in, inputs, env, target, rec.records, replay)


def _recorded_call(case: dict, replay: dict, name: str) -> dict:
    """The entry arguments a recording was made from (record.py saves them; the case's
    setup steps may draw random values, which this process would draw otherwise): the
    tensors that stand for CUDA tensors marked so (gpu_free.mark_on_device)."""
    import torch  # noqa: PLC0415

    from ..ttgir import gpu_free  # noqa: PLC0415
    from . import record as recording  # noqa: PLC0415

    path = Path(case["recorded"]).parent / replay.get("args", "") / f"{name}.pt"
    if "args" not in replay or not path.is_file():
        raise SystemExit(f"input {name}: the recording's arguments {path} are missing")
    return recording.restore(
        torch.load(path, weights_only=False), None, gpu_free.mark_on_device
    )


def _arguments(
    name: str, call: dict, save_args: Path | None, replay, saved: dict
) -> None:
    """Save an input's entry arguments for the GPU runs (record.py) and their digests, and
    check them against a recording's: a recording replays the contents the GPU computed from
    these arguments only."""
    import torch  # noqa: PLC0415

    from ..ttgir import gpu_free  # noqa: PLC0415
    from . import record as recording  # noqa: PLC0415

    portable = recording.portable(call, gpu_free.on_device)
    got = recording.digests(portable)
    if save_args is not None:
        save_args.mkdir(parents=True, exist_ok=True)
        torch.save(portable, save_args / f"{name}.pt")
        saved[name] = got
    if replay is not None and name in replay.get("inputs", {}):
        want = (replay.get("arg_digests") or {}).get(name)
        if want != got:
            diff = sorted(
                k
                for k in set(got) | set(want or {})
                if got.get(k) != (want or {}).get(k)
            )
            raise SystemExit(f"input {name}: the recording was made from other entry arguments "
                             f"({', '.join(diff) or 'none recorded'})")  # fmt: skip


def apply_recording(records: list, inputs: list, replay: dict, modules: dict) -> set:
    """The recording's contents (record.py) in the launches' snapshots, in place: per input
    and launch position, each recorded tensor's `values` (and `recorded`). A launch whose
    entry, PTX (sha256; `modules`: the run's modules by handle), scalar parameters, grid,
    block or dynamic shared memory differs from the recording's, a recording that names no
    PTX (older than version 2), a recorded tensor the launch does not pass or one of
    another size fails the dump. Returns the (launch index, tensor) pairs recorded: their
    contents are the GPU's, not stale."""
    from . import record as recording  # noqa: PLC0415

    pos = {
        la["index"]: (inp["name"], k)
        for inp in inputs
        for k, la in enumerate(inp["launches"])
    }
    done = set()
    for e in records:
        name, k = pos[e["index"]]
        got = (replay["inputs"].get(name) or {}).get("launches") or []
        if not got:
            continue
        if k >= len(got):
            raise SystemExit(
                f"input {name}: launch {k} is not in the recording ({len(got)} launches)"
            )
        r, rec = got[k], e["record"]
        if r.get("ptx_sha256") is None:
            raise SystemExit(f"input {name}: the recording names no PTX for launch {k} (a "
                             "recording older than version 2): record it again")  # fmt: skip
        scalars = {str(p["i"]): p.get("bytes") for p in rec.get("params", ())
                   if p.get("kind") == "scalar"}  # fmt: skip
        for i in sorted(set(scalars) | set(r.get("params") or {}), key=int):
            mine, theirs = scalars.get(i), (r.get("params") or {}).get(i)
            if mine != theirs:
                raise SystemExit(f"input {name}: launch {k} has parameter {i} {mine}, the "
                                 f"recording's {theirs}: the recording is not of this run")  # fmt: skip
        for key, mine in (("entry", rec["entry"]), ("ptx_sha256", modules[rec["module"]].sha256),
                          ("grid", rec["grid"]), ("block", rec["block"]),
                          ("smem", rec["smem_dynamic"])):  # fmt: skip
            if r[key] != mine:
                raise SystemExit(f"input {name}: launch {k} has {key} {mine}, the recording's "
                                 f"{r[key]}: the recording is not of this run")  # fmt: skip
        for t, packed in r["contents"].items():
            vals = recording.unpack(packed)
            a = e["args"].get(t) or {}
            numel = 1
            for d in a.get("shape", ()):
                numel *= int(d)
            if a.get("kind") != "tensor" or numel != len(vals):
                raise SystemExit(f"input {name}: launch {k} ({rec['entry']}): the recording "
                                 f"has {len(vals)} elements of {t}, the launch "
                                 f"{'a tensor of ' + str(numel) if a.get('kind') == 'tensor' else 'no such tensor'}")  # fmt: skip
            a["values"], a["recorded"] = vals, True
            done.add((e["index"], t))
    return done


def _torch_extras(torch) -> None:
    """Device queries gpu_free does not answer that the embedded-PTX host code makes:
    `torch.cuda.init` (CUDA is initialized: no-op), `is_current_stream_capturing` (the
    CPU run captures no graph: False), `get_device_name` (raises: a host that picks its
    implementation by GPU type reads it from the case's `env`) and torch's raw
    current-stream query (device 0's default stream, handle 0, as torch.cuda.current_stream
    answers)."""
    torch.cuda.init = lambda: None
    torch.cuda.is_current_stream_capturing = lambda: False

    def name(device=None):
        raise RuntimeError("torch.cuda.get_device_name is not answered by the CPU-only "
                           "stand-in (give the host's GPU type in the case's env)")  # fmt: skip

    torch.cuda.get_device_name = name

    def raw_stream(index):
        if int(index) != 0:
            raise RuntimeError(f"_cuda_getCurrentRawStream({index}): device 0 only")
        return 0

    torch._C._cuda_getCurrentRawStream = raw_stream


_REGION_DTYPES = {"int8": 1, "uint8": 1, "int16": 2, "uint16": 2, "int32": 4, "uint32": 4,
                  "int64": 8, "uint64": 8, "float32": 4, "bfloat16": 2, "float16": 2}  # fmt: skip


def regions_of(case: dict) -> dict:
    """The case's `regions` checked: {tensor: [{name, lo, hi, dtype}, ...]} by `lo`, byte
    ranges [lo, hi) from the tensor's data pointer, disjoint, each a whole number of its
    dtype's elements at an offset that is a multiple of that size (SystemExit otherwise)."""
    out = {}
    for tensor, regs in (case.get("regions") or {}).items():
        if not isinstance(regs, list) or not regs:
            raise SystemExit(f"case regions of {tensor}: expected a non-empty list")
        names, at = set(), -1
        for r in sorted(regs, key=lambda r: r.get("lo", -1)):
            if set(r) != {"name", "lo", "hi", "dtype"} or not re.fullmatch(
                r"[A-Za-z_]\w*", str(r["name"])
            ):
                raise SystemExit(
                    f"case regions of {tensor}: {r} (expected name, lo, hi, dtype)"
                )
            eb = _REGION_DTYPES.get(r["dtype"])
            if eb is None:
                raise SystemExit(f"case regions of {tensor}: dtype {r['dtype']!r}")
            lo, hi = r["lo"], r["hi"]
            if not (isinstance(lo, int) and isinstance(hi, int) and 0 <= lo < hi):
                raise SystemExit(
                    f"case regions of {tensor}: {r['name']} needs 0 <= lo < hi"
                )
            if lo % eb or (hi - lo) % eb:
                raise SystemExit(f"case regions of {tensor}: {r['name']} is not a whole "
                                 f"number of {r['dtype']} elements at a multiple of {eb}")  # fmt: skip
            if lo < at or r["name"] in names:
                raise SystemExit(f"case regions of {tensor}: {r['name']} overlaps another "
                                 "region or repeats a name")  # fmt: skip
            names.add(r["name"])
            at = hi
        out[tensor] = sorted(regs, key=lambda r: r["lo"])
    return out


def region_name(tensor: str, region: dict) -> str:
    """The KIR tensor of a region (references/frontend_rawptx.md, "Regions")."""
    return f"{tensor}_{region['name']}"


def split_regions(record: dict, named: dict, regions: dict) -> dict:
    """Point the record's pointer parameters and pointer fields into a tensor with
    `regions` at the region that holds their byte offset (in place: `resolved`, `tensor`,
    a pointer parameter's `name`; the element offset in the region's elements) and return
    {region tensor: (tensor, region)} for the regions the launch points into. A pointer
    into such a tensor outside every region, at an offset inside a region that is no
    multiple of its element size, or a tensormap over it fails the dump (SystemExit)."""
    out = {}
    for p in record["params"]:
        for x in [p, *p.get("fields", ())]:
            r = x.get("resolved")
            if not r or r["tensor"] not in regions:
                continue
            name = r["tensor"]
            if p.get("kind") == "tensormap":
                raise SystemExit(f"{record['entry']}: param {p['i']} is a tensormap over "
                                 f"{name}, which the case splits into regions")  # fmt: skip
            t = named[name]
            byte = r["elem_off"] * t.element_size()
            reg = next((g for g in regions[name] if g["lo"] <= byte < g["hi"]), None)
            if reg is None:
                raise SystemExit(f"{record['entry']}: param {p['i']} points into {name} at "
                                 f"byte {byte}, in none of the case's regions of it")  # fmt: skip
            eb = _REGION_DTYPES[reg["dtype"]]
            if (byte - reg["lo"]) % eb:
                raise SystemExit(f"{record['entry']}: param {p['i']} points into region "
                                 f"{reg['name']} of {name} at byte {byte}, not at a "
                                 f"{reg['dtype']} element")  # fmt: skip
            rn = region_name(name, reg)
            base = t.data_ptr()
            off = (byte - reg["lo"]) // eb
            x["resolved"] = {**r, "tensor": rn, "elem_off": off,
                             "rule": f"{r['rule']}, in region {reg['name']}"}  # fmt: skip
            x["tensor"] = [{"tensor": rn, "storage": [base + reg["lo"], base + reg["hi"]],
                            "elem_off": off, "match": "exact" if off == 0 else "inside"}]  # fmt: skip
            if x is p:
                p["name"] = rn
            out[rn] = (name, reg)
    return out


def region_snapshot(t, reg: dict, max_values: int) -> dict:
    """The argument snapshot of region `reg` of tensor `t` (split_regions): an allocation
    of its own, the bytes [lo, hi) from t's data pointer as a 1-D tensor of the region's
    dtype, its contents recorded as the other snapshots' are (integer, at most
    `max_values` elements); `region_of` names the tensor and its storage."""
    import torch  # noqa: PLC0415

    eb = _REGION_DTYPES[reg["dtype"]]
    base = t.data_ptr()
    s = t.untyped_storage()
    lo_s, hi_s = s.data_ptr(), s.data_ptr() + s.nbytes()
    if base + reg["hi"] > hi_s:
        raise SystemExit(f"region {reg['name']} [{reg['lo']}, {reg['hi']}) ends past the "
                         f"storage of its tensor ({hi_s - base} bytes from its data pointer)")  # fmt: skip
    n = (reg["hi"] - reg["lo"]) // eb
    snap = {"kind": "tensor", "dtype": reg["dtype"], "elem_bytes": eb, "shape": [n],
            "strides": [1], "storage_offset": 0, "storage": [base + reg["lo"], base + reg["hi"]],
            "data_ptr": base + reg["lo"],
            "region_of": {"tensor": reg.get("tensor"), "region": reg["name"], "lo": reg["lo"],
                          "hi": reg["hi"], "storage": [lo_s, hi_s]}}  # fmt: skip
    dt = getattr(torch, reg["dtype"])
    if not dt.is_floating_point and n <= max_values and t.is_contiguous():
        raw = t.reshape(-1).view(torch.uint8)[reg["lo"] : reg["hi"]]
        snap["values"] = raw.view(dt).tolist()
    return snap


class Recorder:
    """The launches of the run as the driver stand-in sees them (Model.on_launch)."""

    def __init__(self, model, reads, families=None, regions=None):
        self.model, self.reads, self.families = model, reads, families or {}
        self.regions = regions or {}
        self.records: list = []  # every launch of the run: {input, record, named, sources, hinted}
        self.current = None

    def begin(self, name: str) -> None:
        self.current = {"name": name, "launches": [], "queries_from": len(self.model.queries),
                        "answered_from": len(self.model.answered)}  # fmt: skip

    def on_launch(self, raw: dict) -> None:
        from . import host  # noqa: PLC0415

        with self.reads.paused():
            record, named, scalars = host.complete(raw, self.model, self.reads)
            split = split_regions(record, named, self.regions) if self.regions else {}
            mod = self.model.modules[record["module"]]
            fn = mod.entries[record["entry"]]
            if family_of(mod.ptx, fn, self.families, record["entry"]) == "ttgir" and (
                _triton_scratch(fn)
            ):
                # Triton's trailing global and profile scratch pointers: the first holds
                # the kernel's in-kernel descriptors (mem.py / tma.py "scratch")
                record["params"][-2]["scratch"] = True
                record["params"][-1]["profile_scratch"] = True
            names = sorted(named)
            tensors = [named[n] for n in names]
            hints = [v for _n, v, size in scalars if size == 8]
            addressed = self.reads.pointees(hints)
            sources = self.reads.launch(tensors, addressed)
            args = {n: host.snapshot(t) for n, t in zip(names, tensors)}
            by_name = dict(zip(names, sources))
            for rn, (name, reg) in split.items():
                # a region: an allocation of its own whose data come from where its
                # tensor's may (stale as the whole storage: any earlier write of it)
                from ..ttgir.capture import MAX_RECORDED_INTS  # noqa: PLC0415

                args[rn] = region_snapshot(
                    named[name], {**reg, "tensor": name}, MAX_RECORDED_INTS
                )
                by_name[rn] = by_name[name]
            for name in {n for n, _reg in split.values()}:
                if not any((x.get("resolved") or {}).get("tensor") == name
                           for p in record["params"] for x in [p, *p.get("fields", ())]):  # fmt: skip
                    del args[name], by_name[name]
            for n, v, size in scalars:
                w = max(32, 8 * size)
                args[n] = {
                    "kind": "scalar",
                    "value": v - (1 << w) if v >= 1 << (w - 1) else v,
                }
            for p in record[
                "params"
            ]:  # off params of interior pointers (mem.py off_param)
                for x in [p, *p.get("fields", ())]:
                    r = x.get("resolved")
                    if r and r["elem_off"]:
                        args[_off_name(p, x)] = {
                            "kind": "scalar",
                            "value": r["elem_off"],
                        }
        entry = {"index": len(self.records), "input": self.current["name"], "record": record,
                 "args": args, "sources": by_name,
                 "hinted": {f"param{p['i']}": addressed for p in record["params"] if addressed}}  # fmt: skip
        self.records.append(entry)
        self.current["launches"].append(entry)

    def end(self) -> dict:
        cur, self.current = self.current, None
        queries = self.model.queries[cur["queries_from"] :]
        occupancy = [
            q
            for q in queries
            if q["call"].startswith("cuOccupancyMax") and "model" in q
        ]
        return {
            "name": cur["name"],
            "launches": [
                {"index": e["index"], "entry": e["record"]["entry"]}
                for e in cur["launches"]
            ],
            # occupancy queries in the TLX dump's form (lkv.py md_compile lists them)
            **(
                {
                    "host_queries": [
                        {
                            **q,
                            "block": q.get("block", [q.get("threads")]),
                            "cluster": q.get("cluster"),
                        }
                        for q in occupancy
                    ]
                }
                if occupancy
                else {}
            ),
            "driver_queries": queries,
            "driver_errors": self.model.answered[cur["answered_from"] :],
        }


def _off_name(p: dict, x: dict) -> str:
    """The KIR param of an interior pointer's element offset (assemble.param_table)."""
    return f"param{p['i']}.off" if x is p else f"{x['name']}.off"


# ------------------------------------------------------------------ output


def family_of(ptx: str, fn, overrides: dict, entry: str) -> str:
    """The PTX core family for a kernel (frontend/ptx/translate.py policy): the case's
    `family` (by entry name or prefix), else by the producer: NVVM (CuTe DSL) -> "cute",
    LLVM's NVPTX back end (Triton/TLX) -> "ttgir"; PTX without the header: Triton's two
    trailing global scratch pointers (`.ptr .global .align 1`) -> "ttgir", else "cute"."""
    for k, v in (overrides or {}).items():
        if entry == k or entry.startswith(k):
            return v
    head = ptx[:4000]
    if "Generated by NVIDIA NVVM Compiler" in head:
        return "cute"
    if "Generated by LLVM NVPTX Back-End" in head:
        return "ttgir"
    tail = [p.decl for p in fn.params[-2:]]
    if len(tail) == 2 and all(".ptr .global .align 1" in d for d in tail):
        return "ttgir"
    return "cute"


def writes_of(mod, entry: str, table: list, plain: set) -> list | None:
    """translate.writes of a kernel, where a 64-bit value loaded from `plain` tensors is no
    pointer (so `d_key + key_offset[b] * s` keeps the single base d_key); a plain tensor
    the kernel may write is not plain (translate.function_writes' fixed point)."""
    from ..ptx import translate as T  # noqa: PLC0415

    return T.writes(mod.ptx, entry, table, module=mod.parsed, plain=frozenset(plain))


def _triton_scratch(fn) -> bool:
    """The entry ends with Triton's two scratch pointers (`.ptr .global .align 1`)."""
    tail = [p.decl for p in fn.params[-2:]]
    return len(tail) == 2 and all(".ptr .global .align 1" in d for d in tail)


def _short(entry: str) -> str:
    return re.sub(r"[^A-Za-z0-9_]", "_", entry)[:48]


def write(
    case,
    out: Path,
    model,
    stand_in,
    inputs: list,
    env: dict,
    target: str,
    records: list,
    replay: dict | None = None,
) -> dict:
    """dump.json of the run and one TLX-format dump per kernel (module doc); a recording's
    contents replace stale ones (apply_recording)."""
    from ..ptx import translate as T  # noqa: PLC0415
    from . import assemble  # noqa: PLC0415

    recorded = (
        apply_recording(records, inputs, replay, model.modules)
        if replay is not None
        else set()
    )

    kernels: dict = {}  # entry -> {key -> spec}
    order: list = []
    for e in records:
        entry = e["record"]["entry"]
        mod = model.modules[e["record"]["module"]]
        if entry not in kernels:
            kernels[entry] = {}
            order.append(entry)
        key = f"{_short(entry)}__{mod.sha256[:10]}"
        e["spec"] = key
        e["kdir"] = f"k{order.index(entry)}_{_short(entry)}"
        specs = kernels[entry]
        if key not in specs:
            fn = mod.entries[entry]
            specs[key] = {"module": mod, "fn": fn, "smem": 0,
                          "family": family_of(mod.ptx, fn, case.get("family"), entry)}  # fmt: skip
        st = e["record"]["smem_dynamic"]
        f = model.functions[e["record"]["function"]]
        specs[key]["smem"] = max(specs[key]["smem"], st + f.static_smem(model))
    # write sets (stale data): per launch, the tensors the kernel may write (PTX), None: any
    writes = []
    cache: dict = {}

    def writers(sources: list) -> list:
        return [{"launch": k, **x} for storage, t in sources for k in range(t)
                for x in writes[k].get(storage, [])]  # fmt: skip

    for e in records:
        table = assemble.param_table(
            [e["record"]],
            model.modules[e["record"]["module"]].entries[e["record"]["entry"]],
        )
        mod = model.modules[e["record"]["module"]]
        k = (
            mod.sha256,
            e["record"]["entry"],
            json.dumps([[p["name"], p["kind"]] for p in table]),
        )
        # (contents an earlier launch may write are not the recorded ones)
        plain = assemble.plain_tensors(e["args"]) - {
            n
            for n, src in e["sources"].items()
            if writers(src) and (e["index"], n) not in recorded
        }
        k = (*k, tuple(sorted(plain)))
        if k not in cache:
            try:
                cache[k] = writes_of(mod, e["record"]["entry"], table, plain)
            except Exception:  # noqa: BLE001 - an unreadable write set is "any"
                cache[k] = None
        w = cache[k]
        by_storage: dict = {}
        for name, snap in e["args"].items():
            if snap["kind"] != "tensor" or (w is not None and name not in w):
                continue
            # a region's writes are its tensor's (the storage the sources name)
            storage = (snap.get("region_of") or snap)["storage"]
            by_storage.setdefault(storage[0], []).append(
                {"kernel": e["record"]["entry"], "param": name}
            )
        if w is None:
            for pname, storages in e["hinted"].items():
                for s in storages:
                    by_storage.setdefault(s, []).append(
                        {"kernel": e["record"]["entry"], "param": pname}
                    )
        writes.append(by_storage)
        e["written"] = None if w is None else sorted(w)

    common = {
        "case": case["name"], "source": case.get("source", case["module"]),
        "src_root": case["src_root"], "num_sms": case["num_sms"],
        "target": {"name": target, "arch": TARGETS[target], "max_shared_mem": 232448},
        "compiler": {"name": "rawptx", "version": "embedded PTX"}, "env": env,
    }  # fmt: skip
    for entry in order:
        kdir = out / f"k{order.index(entry)}_{_short(entry)}"
        kdir.mkdir(parents=True, exist_ok=True)
        specs = {}
        for key, s in kernels[entry].items():
            mod = s["module"]
            (kdir / f"{key}.ptx").write_text(mod.ptx)
            specs[key] = {
                "kernel": entry, "ptx": f"{key}.ptx", "ptx_sha256": mod.sha256,
                "signature": {}, "constexprs": {}, "attrs": {}, "specialization": {},
                "options": {}, "shared_bytes": s["smem"], "tensordesc_meta": None,
                "global_scratch": None, "profile_scratch_size": 0, "family": s["family"],
                "ptxas": {"path": mod.how.get("path"), "version": mod.how.get("version")},
                "loaded": {k: v for k, v in mod.how.items() if k != "ptx"},
                "target_directive": mod.target,
            }  # fmt: skip
        kin = []
        for inp in inputs:
            las = []
            for la in inp["launches"]:
                e = records[la["index"]]
                if e["record"]["entry"] != entry:
                    continue
                launch = {**e["record"], "kernel": entry,
                          "ptxas": model.modules[e["record"]["module"]].how.get("version")}  # fmt: skip
                las.append({
                    "spec": e["spec"], "index": e["index"], "grid": e["record"]["grid"],
                    "config": None, "args": e["args"],
                    "stale": {n: w for n, src in e["sources"].items()
                              if (w := writers(src)) and (e["index"], n) not in recorded},
                    "recorded": sorted(n for i, n in recorded if i == e["index"]),
                    "launch": launch, "written": e["written"],
                })  # fmt: skip
            others = sorted(
                {records[la["index"]]["record"]["entry"] for la in inp["launches"]}
                - {entry}
            )
            reads = [{"op": r["op"], "loc": r["loc"], "after": r["after"], "writers": w}
                     for r in inp["stale_reads"] if (w := writers(r["sources"]))]  # fmt: skip
            x = {
                "name": inp["name"],
                "launches": las,
                "other_launches": others,
                "stale_reads": reads,
            }
            if "host_error" in inp:
                x["host_error"] = inp["host_error"]
            elif not las:
                x["host_error"] = (
                    f"no launch of {entry} (the host launched: {', '.join(others) or 'nothing'})"
                )
            kin.append(x)
        (kdir / "dump.json").write_text(
            json.dumps(
                {**common, "kernel": entry, "specs": specs, "inputs": kin}, indent=1
            )
        )
    top = {
        **common, "kernel": None, "kernels": [{"entry": k, "dir": f"k{order.index(k)}_{_short(k)}",
                                               "specs": list(kernels[k])} for k in order],
        "specs": {}, "inputs": [{k: v for k, v in i.items() if k != "stale_reads"} for i in inputs],
        "rawptx": {
            "ptxas_runs": stand_in.runs, "encodes": model.encodes, "queries": model.queries,
            "driver_errors": model.answered,
            "modules": {hex(h): {"sha256": m.sha256, "target": m.target, "entries": list(m.entries),
                                 **{k: v for k, v in m.how.items()}} for h, m in model.modules.items()},
            "calls": sorted({c for c, _l in model.calls}),
        },
    }  # fmt: skip
    (out / "dump.json").write_text(json.dumps(top, indent=1, default=str))
    print(f"[rawptx] wrote {out}/dump.json: {len(inputs)} inputs, {len(records)} launches of "
          f"{len(order)} kernels", file=sys.stderr)  # fmt: skip
    return top


__all__ = ["main", "run", "hashlib"]
