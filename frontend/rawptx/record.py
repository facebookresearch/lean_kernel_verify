# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""rawptx record: the contents a launch reads that an earlier launch writes, recorded on a
GPU (references/frontend_rawptx.md, "Recordings").

    rawptx record --case CASE.json --out DIR [--src SRC] [--inputs a,b] [--repeats 2]

The CPU dump (dump.py) skips the launches it records, so a tensor an earlier launch of the
host call writes holds stale data in it (`stale`): a kernel that loads counts or offsets
another launch computed reads data the model does not know. This command, run on a machine
with the case's GPU, makes those contents known:

1. the CPU dump of the case into DIR/cpu, which also saves the entry arguments it built for
   each input (DIR/cpu/args/<input>.pt) and their digests;
2. the plan (`plan`): per input and launch, its identity in the CPU run (entry, the sha256
   of its PTX, grid, block, dynamic shared memory, the bytes of its scalar parameters) and
   the integer tensors (or regions) it reads stale, with the parameter that points at each
   (none for a launch whose write set is unknown: it may write them);
3. `repeats` runs of the real host on the GPU, each in a fresh process (host state such as
   a module cache or a one-time setup launch is the CPU run's), with those arguments
   (`record_gpu`): every driver launch (cuda.bindings and ctypes libcuda) is checked against
   the plan, and before a launch that reads stale data the device is synchronized and each
   such tensor's bytes are copied from the address its parameter holds;
4. DIR/recorded.json: per input and launch its identity (entry, PTX sha256, scalar
   parameters, grid, block, dynamic shared memory) and the contents, kept only where every
   run agrees.

The CPU run then replays them (the case's `recorded`, dump.py `apply_recording`): a launch
whose identity differs from the recording's fails the dump (the recording is of other
kernels or arguments); otherwise each recorded tensor's contents replace the snapshot's and
it is no longer stale. Everything but
step 3 runs on the CPU; step 3 needs only this binary and the GPU.
"""

import argparse
import base64
import bisect
import contextlib
import ctypes
import hashlib
import json
import os
import struct
import subprocess
import sys
import zlib
from pathlib import Path

KIND = "lkv-rawptx-recording"
VERSION = 2  # (2: each launch names its PTX and scalar parameters)
# The most elements of one recorded tensor (larger ones are noted, not recorded).
MAX_ELEMENTS = 1 << 24
_INT_DTYPES = {
    "int8",
    "uint8",
    "int16",
    "uint16",
    "int32",
    "uint32",
    "int64",
    "uint64",
    "bool",
}


# ------------------------------------------------------------------ arguments


def portable(x, on_device) -> dict:
    """`x` (an entry argument, or the whole call) for torch.save, keeping which tensors are
    one object and which share storage (a host may require two arguments to be the same
    tensor): {"__portable__": 1, "storages": {sid: {"bytes": uint8 tensor} | {"zeros":
    nbytes}, "cuda": bool}, "value": x with each tensor as {"__view__": sid, "offset",
    "shape", "stride", "dtype", "obj"}} (offset in elements; `obj`: one id per tensor
    object). `on_device`: whether a tensor stands for a CUDA tensor (gpu_free.on_device);
    the views of one storage must agree. Plain values as they are; anything else raises
    ValueError."""
    import torch  # noqa: PLC0415

    storages: dict = {}  # storage key -> its entry
    objs: dict = {}  # id(tensor) -> its object number

    def view(t) -> dict:
        st = t.untyped_storage()
        key = (st.data_ptr(), st.nbytes(), str(st.device))
        cuda = bool(on_device(t))
        if key not in storages:
            u8 = torch.empty(0, dtype=torch.uint8, device=st.device).set_(st)
            entry = (
                {"zeros": st.nbytes()}
                if not bool(u8.any())
                else {"bytes": u8.detach().clone()}
            )
            storages[key] = {**entry, "cuda": cuda, "sid": len(storages)}
        elif storages[key]["cuda"] != cuda:
            raise ValueError(
                "an entry argument's storage stands for both host and device memory"
            )
        n = objs.setdefault(id(t), len(objs))
        return {"__view__": storages[key]["sid"], "offset": t.storage_offset(), "shape": list(t.shape),
                "stride": list(t.stride()), "dtype": str(t.dtype).removeprefix("torch."), "obj": n}  # fmt: skip

    def walk(v):
        if isinstance(v, torch.Tensor):
            return view(v)
        if isinstance(v, (list, tuple)):
            return type(v)(walk(y) for y in v)
        if isinstance(v, dict):
            return {k: walk(y) for k, y in v.items()}
        if v is None or isinstance(v, (bool, int, float, str)):
            return v
        raise ValueError(
            f"an entry argument of type {type(v).__name__} cannot be recorded"
        )

    value = walk(x)
    table = {
        e["sid"]: {k: e[k] for k in ("bytes", "zeros", "cuda") if k in e}
        for e in storages.values()
    }
    return {"__portable__": 1, "storages": table, "value": value}


def restore(x, device: str | None = "cuda", mark=None):
    """portable's inverse: each storage once, the tensors standing for CUDA tensors on
    `device` (or, with device None, on the CPU, each such tensor passed to `mark`:
    gpu_free.mark_on_device), each tensor a view of its storage, one object per `obj`.
    Also reads the earlier per-tensor form ({"__tensor__"} / {"__zeros__"})."""
    import torch  # noqa: PLC0415

    if not (isinstance(x, dict) and x.get("__portable__") == 1):
        return _restore_old(x, device, mark)
    built: dict = {}
    for sid, e in x["storages"].items():
        dev = device if (e["cuda"] and device is not None) else "cpu"
        u8 = torch.zeros(e["zeros"], dtype=torch.uint8) if "zeros" in e else e["bytes"]
        # (a copy: the restored tensors must not write the saved bytes)
        built[int(sid)] = (u8.to(dev, copy=True).untyped_storage(), e["cuda"])
    objs: dict = {}

    def walk(v):
        if isinstance(v, dict) and "__view__" in v:
            if v["obj"] not in objs:
                st, cuda = built[int(v["__view__"])]
                t = torch.empty(0, dtype=getattr(torch, v["dtype"]), device=st.device)
                t.set_(st, v["offset"], v["shape"], v["stride"])
                objs[v["obj"]] = mark(t) if (cuda and device is None and mark) else t
            return objs[v["obj"]]
        if isinstance(v, (list, tuple)):
            return type(v)(walk(y) for y in v)
        if isinstance(v, dict):
            return {k: walk(y) for k, y in v.items()}
        return v

    return walk(x["value"])


def _restore_old(x, device, mark):
    import torch  # noqa: PLC0415

    def place(t, cuda: bool):
        if not cuda:
            return t
        return t.to(device) if device is not None else (mark(t) if mark else t)

    if isinstance(x, dict) and "__zeros__" in x:
        return place(
            torch.zeros(x["__zeros__"], dtype=getattr(torch, x["dtype"])), x["cuda"]
        )
    if isinstance(x, dict) and "__tensor__" in x:
        return place(x["__tensor__"], x["cuda"])
    if isinstance(x, (list, tuple)):
        return type(x)(_restore_old(v, device, mark) for v in x)
    if isinstance(x, dict):
        return {k: _restore_old(v, device, mark) for k, v in x.items()}
    return x


def digests(x, path: str = "") -> dict:
    """{argument path: digest} of the tensors of an entry argument (portable's form or
    host values): sha256 of the dtype, shape and bytes, "zeros" for a zero tensor."""
    import torch  # noqa: PLC0415

    if isinstance(x, dict) and x.get("__portable__") == 1:
        return digests(restore(x, device="cpu"), path)
    out = {}
    if isinstance(x, dict) and "__zeros__" in x:
        out[path] = f"zeros:{x['dtype']}:{x['__zeros__']}"
    elif isinstance(x, dict) and "__tensor__" in x:
        out.update(digests(x["__tensor__"], path))
    elif isinstance(x, torch.Tensor):
        dt = str(x.dtype).removeprefix("torch.")
        if x.numel() and not bool(x.any()):
            out[path] = f"zeros:{dt}:{list(x.shape)}"
        else:
            raw = (
                x.detach()
                .contiguous()
                .cpu()
                .reshape(-1)
                .view(torch.uint8)
                .numpy()
                .tobytes()
            )
            out[path] = f"sha256:{dt}:{list(x.shape)}:{hashlib.sha256(raw).hexdigest()}"
    elif isinstance(x, (list, tuple)):
        for k, v in enumerate(x):
            out.update(digests(v, f"{path}[{k}]"))
    elif isinstance(x, dict):
        for k, v in x.items():
            out.update(digests(v, f"{path}.{k}" if path else str(k)))
    return out


# ------------------------------------------------------------------ the plan


def plan(cpu: Path, max_elements: int = MAX_ELEMENTS) -> dict:
    """The recording plan of a CPU dump directory (module doc, step 2)."""
    top = json.loads((cpu / "dump.json").read_text())
    launches = {}  # global launch index -> its per-kernel dump entry
    shas = {}  # global launch index -> the sha256 of its kernel's PTX
    for k in top["kernels"]:
        d = json.loads((cpu / k["dir"] / "dump.json").read_text())
        for inp in d["inputs"]:
            for la in inp["launches"]:
                launches[la["index"]] = la
                spec = d.get("specs", {}).get(la.get("spec")) or {}
                shas[la["index"]] = spec.get("ptx_sha256")
    out = {"case": top["case"], "inputs": [], "launches": {}, "notes": []}
    for inp in top["inputs"]:
        name = inp["name"]
        out["inputs"].append(name)
        rows = []
        for pos, ref in enumerate(inp["launches"]):
            la = launches[ref["index"]]
            rec = la["launch"]
            reads, notes = _reads(la, max_elements)
            out["notes"] += [
                f"input {name} launch {pos} ({rec['entry']}): {n}" for n in notes
            ]
            rows.append({
                "position": pos, "index": ref["index"], "entry": rec["entry"],
                "ptx_sha256": shas.get(ref["index"]),
                "grid": rec["grid"], "block": rec["block"], "smem": rec["smem_dynamic"],
                "params": [{"i": p["i"], "size": p["size"], "kind": p["kind"],
                            "bytes": p.get("bytes") if p["kind"] == "scalar" else None}
                           for p in rec["params"]],
                "reads": reads,
            })  # fmt: skip
        out["launches"][name] = rows
    return out


def _reads(la: dict, max_elements: int) -> tuple:
    """([read], [note]): the integer tensors and regions launch `la` reads stale, each with
    the parameter (or aggregate field) holding a pointer at its element `elem_off`; not the
    tensors the launch may write (its `written`: no metadata, dump.py refuses them as such)
    nor those over `max_elements` elements (noted)."""
    if la.get("written") is None:
        return [], ["its write set is unknown (it may write the stale tensors it reads): "
                    "nothing recorded"]  # fmt: skip
    reads, notes = [], []
    written = set(la["written"])
    for name in sorted(la["stale"]):
        a = la["args"].get(name) or {}
        if (
            a.get("kind") != "tensor"
            or a.get("dtype") not in _INT_DTYPES
            or name in written
        ):
            continue
        if not _row_major(a["shape"], a["strides"]):
            notes.append(f"{name} is not row-major contiguous: not recorded")
            continue
        at = _pointer_to(la["launch"]["params"], name)
        if at is None:
            notes.append(
                f"no pointer parameter of the launch points at {name}: not recorded"
            )
            continue
        (param, field), elem_off = at
        numel = 1
        for d in a["shape"]:
            numel *= int(d)
        if numel > max_elements:
            notes.append(
                f"{name} has {numel} elements, more than {max_elements}: not recorded"
            )
            continue
        reads.append({"name": name, "param": param, "field": field,
                      "back": elem_off * a["elem_bytes"], "nbytes": numel * a["elem_bytes"],
                      "dtype": a["dtype"]})  # fmt: skip
    return reads, notes


def _pointer_to(params: list, name: str):
    """((param index, aggregate field offset or None), element offset) of the first pointer
    parameter or field that points into tensor `name`, or None."""
    for p in params:
        for x in [p, *p.get("fields", ())]:
            r = x.get("resolved")
            if r and r["tensor"] == name and x.get("kind") == "ptr":
                return (p["i"], None if x is p else x["off"]), r["elem_off"]
    return None


def _row_major(shape: list, strides: list) -> bool:
    acc = 1
    for d, s in zip(reversed(shape), reversed(strides)):
        if d > 1 and s != acc:
            return False
        acc *= d
    return True


# ------------------------------------------------------------------ on the GPU


class Recording:
    """The launches of one GPU run checked against the plan and the contents copied before
    them (module doc, step 3). `copy(address, nbytes) -> bytes` and `sync()` are the
    device's; `on_launch` is called by the driver hooks before each launch goes ahead."""

    def __init__(self, plan: dict, copy, sync, holds_addresses=None):
        self.plan, self.copy, self.sync = plan, copy, sync
        # (8-byte words that are device addresses are no data the CPU run can replay)
        self.holds_addresses = holds_addresses or (lambda vals: False)
        self.inputs: dict = {}
        self.current = None

    def begin(self, name: str) -> None:
        self.current = name
        self.inputs[name] = {
            "launches": [],
            "problems": [],
            "notes": [],
            "streams": set(),
        }

    def on_launch(
        self, entry: str, grid, block, smem: int, stream: int, read_param
    ) -> None:
        """One launch of the current input. `read_param(i, size) -> bytes`: the bytes of
        its parameter i."""
        cur = self.inputs.get(self.current)
        if cur is None or cur.get("stopped"):
            return
        rows = self.plan["launches"].get(self.current, [])
        pos = len(cur["launches"])
        got = {"position": pos, "entry": entry, "grid": list(grid), "block": list(block),
               "smem": int(smem), "contents": {}}  # fmt: skip
        cur["launches"].append(got)
        cur["streams"].add(int(stream))
        if pos >= len(rows):
            return self._stop(
                cur, f"launch {pos} ({entry}): the CPU run made {len(rows)} launches"
            )
        row = rows[pos]
        for key, want in (("entry", row["entry"]), ("grid", list(row["grid"])),
                          ("block", list(row["block"])), ("smem", int(row["smem"]))):  # fmt: skip
            if got[key] != want:
                return self._stop(cur, f"launch {pos} ({entry}): {key} {got[key]} on the GPU, "
                                       f"{want} in the CPU run")  # fmt: skip
        params = {p["i"]: p for p in row["params"]}
        for p in row["params"]:
            if (
                p["bytes"] is not None
                and read_param(p["i"], p["size"]).hex() != p["bytes"]
            ):
                return self._stop(cur, f"launch {pos} ({entry}): parameter {p['i']} is "
                                       f"{read_param(p['i'], p['size']).hex()} on the GPU, "
                                       f"{p['bytes']} in the CPU run")  # fmt: skip
        if len(cur["streams"]) > 1:
            return self._stop(cur, f"launch {pos} ({entry}): the launches of the input use "
                                   "several streams, whose order on the GPU is not the host's")  # fmt: skip
        # (the replay checks that its launch is of this PTX with these scalars)
        got["ptx_sha256"] = row.get("ptx_sha256")
        got["params"] = {
            str(p["i"]): p["bytes"] for p in row["params"] if p["bytes"] is not None
        }
        if not row["reads"]:
            return None
        self.sync()
        for r in row["reads"]:
            raw = read_param(r["param"], params[r["param"]]["size"])
            off = 0 if r["field"] is None else r["field"]
            ptr = int.from_bytes(raw[off : off + 8], "little")
            raw = self.copy(ptr - r["back"], r["nbytes"])
            if r["dtype"] in ("int64", "uint64") and self.holds_addresses(
                decode(raw, r["dtype"])
            ):
                cur["notes"].append(f"launch {pos} ({entry}): {r['name']} holds device "
                                    "addresses, which the CPU run cannot replay (not recorded)")  # fmt: skip
                continue
            got["contents"][r["name"]] = pack(raw, r["dtype"])
        return None

    def _stop(self, cur: dict, why: str) -> None:
        cur["problems"].append(why)
        cur["stopped"] = True

    def result(self) -> dict:
        out = {}
        for name, cur in self.inputs.items():
            rows = self.plan["launches"].get(name, [])
            if not cur.get("stopped") and len(cur["launches"]) != len(rows):
                cur["problems"].append(f"{len(cur['launches'])} launches on the GPU, "
                                       f"{len(rows)} in the CPU run")  # fmt: skip
            out[name] = {"launches": [] if cur["problems"] else cur["launches"],
                         "problems": cur["problems"], "notes": cur["notes"]}  # fmt: skip
        return out


def pack(raw: bytes, dtype: str) -> dict:
    """Recorded contents as stored: the raw little-endian bytes, zlib and base64."""
    return {
        "dtype": dtype,
        "zlib_b64": base64.b64encode(zlib.compress(raw, 6)).decode(),
    }


def unpack(c: dict) -> list:
    """The elements of contents `pack` stored."""
    return decode(zlib.decompress(base64.b64decode(c["zlib_b64"])), c["dtype"])


def decode(raw: bytes, dtype: str) -> list:
    """The elements of `raw` as Python ints (little-endian, `dtype` one of _INT_DTYPES)."""
    fmt = {"int8": "b", "uint8": "B", "bool": "?", "int16": "h", "uint16": "H", "int32": "i",
           "uint32": "I", "int64": "q", "uint64": "Q"}[dtype]  # fmt: skip
    n = len(raw) // struct.calcsize(fmt)
    return [
        int(v) for v in struct.unpack(f"<{n}{fmt}", raw[: n * struct.calcsize(fmt)])
    ]


def merge(runs: list, plan_: dict) -> dict:
    """recorded.json of the GPU runs (module doc, step 4): per input, the contents of the
    launches every run recorded alike; a difference drops that tensor (a problem)."""
    out = {"kind": KIND, "version": VERSION, "case": plan_["case"], "repeats": len(runs),
           "device": runs[0].get("device") if runs else None, "inputs": {}}  # fmt: skip
    for name in plan_["inputs"]:
        got = [r["inputs"].get(name) for r in runs]
        problems = sorted({p for g in got if g for p in g["problems"]})
        if not runs or any(g is None for g in got):
            problems.append("not run on the GPU")
        notes = sorted({n for g in got if g for n in g.get("notes", ())})
        if problems:
            out["inputs"][name] = {"launches": [], "problems": problems, "notes": notes}
            continue
        launches = []
        for pos, first in enumerate(got[0]["launches"]):
            contents = {}
            for t, vals in first["contents"].items():
                if all(g["launches"][pos]["contents"].get(t) == vals for g in got[1:]):
                    contents[t] = vals
                else:
                    problems.append(f"launch {pos} ({first['entry']}): the contents of {t} "
                                    "differ between the GPU runs (not recorded)")  # fmt: skip
            keys = (
                "position",
                "entry",
                "ptx_sha256",
                "params",
                "grid",
                "block",
                "smem",
            )
            launches.append({**{k: first.get(k) for k in keys}, "contents": contents})
        out["inputs"][name] = {
            "launches": launches,
            "problems": problems,
            "notes": notes,
        }
    return out


# ------------------------------------------------------------------ driver hooks


def _libcuda_real():
    lib = ctypes.CDLL("libcuda.so.1")
    lib.cuCtxSynchronize.argtypes = []
    lib.cuCtxSynchronize.restype = ctypes.c_int
    lib.cuMemcpyDtoH_v2.argtypes = [ctypes.c_void_p, ctypes.c_uint64, ctypes.c_size_t]
    lib.cuMemcpyDtoH_v2.restype = ctypes.c_int
    return lib


def device_io(lib):
    """(copy, sync) through the real libcuda `lib` in the current context."""

    def sync():
        if lib.cuCtxSynchronize() != 0:
            raise RuntimeError("cuCtxSynchronize failed before a recorded launch")

    def copy(address: int, nbytes: int) -> bytes:
        buf = ctypes.create_string_buffer(nbytes)
        code = lib.cuMemcpyDtoH_v2(buf, address, nbytes)
        if code != 0:
            raise RuntimeError(
                f"cuMemcpyDtoH of {nbytes} bytes at {address:#x}: CUresult {code}"
            )
        return buf.raw

    return copy, sync


def _reader(params_addr: int):
    """read_param(i, size) over a kernelParams void** at `params_addr`."""

    def read(i: int, size: int) -> bytes:
        slot = ctypes.c_void_p.from_address(params_addr + 8 * i).value or 0
        if not slot:
            raise RuntimeError(f"kernelParams[{i}] is null")
        return ctypes.string_at(slot, size)

    return read


def install(rec: Recording) -> list:
    """Hook cuModuleGetFunction and cuLaunchKernel(Ex) of cuda.bindings.driver and of ctypes
    libcuda (the real functions run after the hook); returns restore functions."""
    from .driver import CU  # noqa: PLC0415 - (the real cuda.bindings.driver module)

    names: dict = {}  # CUfunction handle -> entry name
    return [install_bindings(rec, names, CU), _install_ctypes(rec, names)]


def install_bindings(rec: Recording, names: dict, CU):
    """The cuda.bindings.driver hooks (install) on module `CU`; returns their undo."""
    from . import driver  # noqa: PLC0415

    saved = {
        n: getattr(CU, n)
        for n in ("cuModuleGetFunction", "cuLaunchKernel", "cuLaunchKernelEx")
    }

    def get_function(hmod, name):
        res = saved["cuModuleGetFunction"](hmod, name)
        if int(res[0]) == 0:
            nm = name.decode() if isinstance(name, (bytes, bytearray)) else str(name)
            names[int(res[1])] = nm
        return res

    def launch(f, gx, gy, gz, bx, by, bz, smem, stream, kernelParams, extra):
        keep: list = []
        addr = driver._params_address(kernelParams, keep)
        rec.on_launch(names.get(int(f), f"function {int(f):#x}"), (gx, gy, gz), (bx, by, bz),
                      int(smem), driver._int(stream), _reader(addr))  # fmt: skip
        return saved["cuLaunchKernel"](
            f, gx, gy, gz, bx, by, bz, smem, stream, kernelParams, extra
        )

    def launch_ex(config, f, kernelParams, extra):
        keep: list = []
        addr = driver._params_address(kernelParams, keep)
        rec.on_launch(names.get(int(f), f"function {int(f):#x}"),
                      (config.gridDimX, config.gridDimY, config.gridDimZ),
                      (config.blockDimX, config.blockDimY, config.blockDimZ),
                      int(config.sharedMemBytes), driver._int(config.hStream), _reader(addr))  # fmt: skip
        return saved["cuLaunchKernelEx"](config, f, kernelParams, extra)

    CU.cuModuleGetFunction, CU.cuLaunchKernel, CU.cuLaunchKernelEx = (
        get_function,
        launch,
        launch_ex,
    )

    def undo():
        for n, fn in saved.items():
            setattr(CU, n, fn)

    return undo


class _HookedLibcuda:
    """`ctypes.CDLL("libcuda.so.1")` with cuModuleGetFunction and cuLaunchKernel(Ex) as C
    callbacks (driver.PROTOTYPES) that record and call the real ones; every other name is
    the real library's."""

    HOOKED = ("cuModuleGetFunction", "cuLaunchKernel", "cuLaunchKernelEx")

    def __init__(self, real, rec: Recording, names: dict):
        object.__setattr__(self, "_real", real)
        object.__setattr__(self, "_rec", rec)
        object.__setattr__(self, "_names", names)
        object.__setattr__(self, "_funcs", {})
        object.__setattr__(self, "_callbacks", [])
        object.__setattr__(self, "errors", [])

    def __getattr__(self, name):
        if name.startswith("__"):
            raise AttributeError(name)
        return self[name]

    def __getitem__(self, name):
        from . import driver  # noqa: PLC0415

        if name in self._funcs:
            return self._funcs[name]
        if name not in self.HOOKED:
            return getattr(self._real, name)
        real = getattr(self._real, name)
        real.argtypes, real.restype = list(driver.PROTOTYPES[name]), ctypes.c_int
        impl = getattr(self, "_" + name)

        def call(*args):
            try:
                return impl(real, *args)
            except Exception as e:  # noqa: BLE001 - a C callback cannot raise
                self.errors.append(f"libcuda.{name}: {type(e).__name__}: {e}")
                return 999  # CUDA_ERROR_UNKNOWN

        cb = ctypes.CFUNCTYPE(ctypes.c_int, *driver.PROTOTYPES[name])(call)
        self._callbacks.append(cb)
        fp = self._real._FuncPtr(ctypes.cast(cb, ctypes.c_void_p).value)
        fp.__name__ = name
        self._funcs[name] = fp
        return fp

    def __setattr__(self, name, value):  # host code caching a function: as on a CDLL
        self._funcs[name] = value

    def _cuModuleGetFunction(self, real, out, module, name):
        code = real(out, module, name)
        if code == 0:
            self._names[ctypes.c_void_p.from_address(out).value or 0] = name.decode()
        return code

    def _cuLaunchKernel(
        self, real, f, gx, gy, gz, bx, by, bz, smem, stream, params, extra
    ):
        self._rec.on_launch(self._names.get(f or 0, f"function {f or 0:#x}"), (gx, gy, gz),
                            (bx, by, bz), smem, stream or 0, _reader(params or 0))  # fmt: skip
        return real(f, gx, gy, gz, bx, by, bz, smem, stream, params, extra)

    def _cuLaunchKernelEx(self, real, config, f, params, extra):
        from . import driver  # noqa: PLC0415

        grid, block, smem, stream, _attrs = driver._config_at(config)
        self._rec.on_launch(self._names.get(f or 0, f"function {f or 0:#x}"), grid, block,
                            smem, stream, _reader(params or 0))  # fmt: skip
        return real(config, f, params, extra)


def _install_ctypes(rec: Recording, names: dict):
    from . import driver  # noqa: PLC0415

    real_cdll = ctypes.CDLL
    lib = None

    class CDLL(real_cdll):
        def __new__(cls, name, *a, **k):
            nonlocal lib
            if driver._is_libcuda(name):
                if lib is None:
                    lib = _HookedLibcuda(real_cdll(name, *a, **k), rec, names)
                return lib
            return super().__new__(cls)

    loader = ctypes.cdll
    saved = (ctypes.CDLL, loader._dlltype)
    ctypes.CDLL = CDLL
    loader._dlltype = CDLL  # pyrefly: ignore[missing-attribute]

    def undo():
        ctypes.CDLL = saved[0]
        loader._dlltype = saved[1]  # pyrefly: ignore[missing-attribute]
        if lib is not None and lib.errors:
            raise RuntimeError(lib.errors[0])

    return undo


def run_gpu(case: dict, plan_: dict, args_dir: Path) -> dict:
    """One GPU run of the host over the plan's inputs, in their order (module doc, step 3)."""
    from ..ttgir import dump as tdump, host_env  # noqa: PLC0415

    root = Path(case["src_root"]).resolve()
    pinned = host_env.pin(case.get("env", {}), [root], {})
    import torch  # noqa: PLC0415

    if not torch.cuda.is_available():
        raise SystemExit("rawptx record: no CUDA device")
    major, minor = torch.cuda.get_device_capability(0)
    want = case["arch"].removeprefix("sm_").removesuffix("a")
    if f"{major}{minor}" != want:
        raise SystemExit(
            f"rawptx record: the GPU is sm_{major}{minor}, the case's arch {case['arch']}"
        )
    lib = _libcuda_real()
    copy, sync = device_io(lib)

    def holds_addresses(vals: list) -> bool:
        """Some value lies in a segment of torch's CUDA allocator (a device address)."""
        segs = sorted((s["address"], s["address"] + s["total_size"])
                      for s in torch.cuda.memory_snapshot())  # fmt: skip
        starts = [lo for lo, _hi in segs]
        for v in vals:
            k = bisect.bisect_right(starts, v) - 1
            if k >= 0 and v < segs[k][1]:
                return True
        return False

    rec = Recording(plan_, copy, sync, holds_addresses)
    restores = install(rec)
    try:
        _module, entry = tdump.load_entry(case, contextlib.nullcontext())
        for name in plan_["inputs"]:
            call = restore(torch.load(args_dir / f"{name}.pt", weights_only=False))
            rec.begin(name)
            entry(**call)
            torch.cuda.synchronize()
    finally:
        for r in reversed(restores):
            r()
        host_env.release()
    del pinned
    return {"device": {"name": torch.cuda.get_device_name(0), "capability": [major, minor]},
            "inputs": rec.result()}  # fmt: skip


# ------------------------------------------------------------------ commands


def _self_command() -> list:
    """This binary (or the module, when run from source)."""
    argv0 = sys.argv[0]
    if argv0.endswith(".py") or not os.access(argv0, os.X_OK):
        return [sys.executable, "-m", "lean_kernel_verify.frontend.rawptx.main"]
    return [argv0]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--case", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--src", type=Path)
    ap.add_argument("--inputs")
    ap.add_argument("--repeats", type=int, default=2)
    ap.add_argument("--max-elements", type=int, default=MAX_ELEMENTS)
    args = ap.parse_args()
    out = args.out.resolve()
    cpu = out / "cpu"
    cmd = _self_command()
    extra = [*(["--src", str(args.src)] if args.src else []),
             *(["--inputs", args.inputs] if args.inputs else [])]  # fmt: skip
    subprocess.run([*cmd, "dump", "--case", str(args.case), "--out", str(cpu),
                    "--save-args", str(cpu / "args"), *extra], check=True)  # fmt: skip
    p = plan(cpu, args.max_elements)
    (out / "plan.json").write_text(json.dumps(p, indent=1))
    wanted = sum(len(r["reads"]) for rows in p["launches"].values() for r in rows)
    print(f"[rawptx record] {wanted} stale read(s) to record over {len(p['inputs'])} input(s)",
          file=sys.stderr)  # fmt: skip
    runs = []
    for k in range(args.repeats if wanted else 0):
        part = out / f"gpu_{k}.json"
        subprocess.run([*cmd, "record-gpu", "--case", str(args.case), "--plan", str(out / "plan.json"),
                        "--args", str(cpu / "args"), "--out", str(part),
                        *(["--src", str(args.src)] if args.src else [])], check=True)  # fmt: skip
        runs.append(json.loads(part.read_text()))
    merged = merge(runs, p)
    # (the CPU runs that replay it take these arguments: a case's setup steps may draw
    # random values, which another process draws otherwise)
    merged["args"] = "cpu/args"
    merged["arg_digests"] = json.loads((cpu / "args" / "digests.json").read_text())
    (out / "recorded.json").write_text(json.dumps(merged))
    for name, inp in merged["inputs"].items():
        n = sum(len(la["contents"]) for la in inp["launches"])
        print(f"[rawptx record] {name}: {n} tensor(s) recorded"
              + (f"; problems: {inp['problems']}" if inp["problems"] else ""), file=sys.stderr)  # fmt: skip
    print(f"[rawptx record] wrote {out / 'recorded.json'}: give it to the case as "
          '"recorded": "<path>" (relative to the case file) and run the case on a CPU',
          file=sys.stderr)  # fmt: skip


def main_gpu() -> None:
    ap = argparse.ArgumentParser(
        description="rawptx record-gpu: one GPU run (record.py)"
    )
    ap.add_argument("--case", required=True, type=Path)
    ap.add_argument("--plan", required=True, type=Path)
    ap.add_argument("--args", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--src", type=Path)
    a = ap.parse_args()
    case = json.loads(a.case.read_text())
    if a.src:
        case["src_root"] = str(a.src.resolve())
    got = run_gpu(case, json.loads(a.plan.read_text()), a.args)
    a.out.write_text(json.dumps(got))


__all__ = ["main", "main_gpu", "merge", "plan", "Recording"]
