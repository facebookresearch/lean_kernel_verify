# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""The CUDA driver on the CPU-only host, for embedded-PTX host code (rawptx dump).

One model (`Model`) answers both bindings the host code of an embedded-PTX
implementation uses:

* `cuda.bindings.driver`: the real package (its types, enums and structs: CUlaunchConfig,
  CUlaunchAttribute, CUtensorMap, CUfunction, ...) with every `cu*` function replaced
  (`install_bindings`): the modeled ones by the model, every other one by a stand-in that
  raises `Unmodeled` (the dump fails with its name). Results follow the binding: a tuple
  `(CUresult, value...)`.
* `ctypes.CDLL("libcuda.so[.1]")` / `ctypes.cdll.LoadLibrary(...)` (`install_ctypes`): a
  library object whose functions are real ctypes function pointers to callbacks with
  cuda.h's prototypes, so the host's own argtypes/restype marshal the arguments exactly as
  they would for the real library (a host that passes a pointer without argtypes passes
  what ctypes makes of it there too). An unmodeled function name raises `Unmodeled` (not
  AttributeError: host code must not take it for a missing symbol). A callback that fails
  returns CUDA_ERROR_UNKNOWN and records why; the dump fails on it after the host call.

What the model answers (references/frontend_rawptx.md, "Trust base"):

* the device of the case: compute capability from its `arch` (sm_100a -> 10.0, sm_103a ->
  10.3), `num_sms` SMs, 232448 bytes of opt-in shared memory per block, 233472 per SM;
  driver version `driver_version` (default 13000, the GB300 measurement host's); torch has
  initialized CUDA (as it has when the host receives CUDA tensors), so the driver is
  initialized and device 0's primary context is current;
* modules: an image the stand-in ptxas made (ptxas.py: a marker naming the PTX it
  assembled) or PTX text (the driver's JIT); the module's PTX is what the dump records;
  any other image (a real cubin or fatbin) fails the dump: its PTX is unknown;
* function attributes: set ones are recorded and checked at the launch as the driver
  checks them (dynamic shared memory above 48 KiB needs MAX_DYNAMIC_SHARED_SIZE_BYTES;
  a cluster above 8 CTAs needs NON_PORTABLE_CLUSTER_SIZE_ALLOWED; REQUIRED_CLUSTER_* on a
  kernel whose PTX fixes its cluster is CUDA_ERROR_NOT_PERMITTED); an attribute value the
  driver of `driver_version` does not have is CUDA_ERROR_INVALID_VALUE; read ones:
  SHARED_SIZE_BYTES (static shared memory, measured on a cubin of the PTX made with the
  local ptxas), MAX_DYNAMIC_SHARED_SIZE_BYTES, REQUIRED_CLUSTER_*;
* launches: every kernel parameter read from the parameter array the host passes, by the
  sizes of the PTX `.entry` list (as the driver reads them), the launch configuration and
  attributes (cluster dims, PDL, cooperative, preferred cluster, scheduling policy),
  validated as the driver validates them (block and grid limits, `.reqntid`,
  `.reqnctapercluster`, shared memory limits); nothing runs;
* tensormaps: cuTensorMapEncodeTiled writes real CUtensorMap bytes (tmap.py) and records
  the call; cuTensorMapReplaceAddress rewrites the address field;
* occupancy: answered for the modeled GPU (frontend/ttgir/occupancy.py's limits) with the
  registers of a cubin of the PTX made with the local ptxas (its version recorded: the
  deployment's ptxas may allocate other counts).
"""

import ctypes
import hashlib
import inspect
import json
import re
import struct
import subprocess
import tempfile
import threading
import traceback
from pathlib import Path
from typing import Any, cast

from cuda.bindings import driver as CU  # pyrefly: ignore [missing-module-attribute]

from ..ptx import launch as ptx_launch, parse as ptx_parse
from ..ttgir import occupancy
from . import tmap

SUCCESS = 0
INVALID_VALUE = 1
INVALID_IMAGE = 200
INVALID_CONTEXT = 201
INVALID_HANDLE = 400
NOT_FOUND = 500
NOT_PERMITTED = 800
INVALID_CLUSTER_SIZE = 912
UNKNOWN = 999

PRIMARY_CTX = 0x7C7C0000  # device 0's primary context (a stand-in handle)
MAX_SHARED_OPTIN = (
    232448  # CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN (sm_100/103)
)
MAX_SHARED_SM = 233472  # CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_MULTIPROCESSOR
DEFAULT_DYNAMIC = 48 * 1024  # a kernel's dynamic shared memory without the attribute
MARKER = b"LKV-RAWPTX-CUBIN\0"  # ptxas.py's fake cubin (make_cubin)


def make_cubin(rec: dict) -> bytes:
    """The stand-in ptxas's output for one assembly `rec` {ptx, version, flags, gpu_name,
    path}: MARKER, the 8-byte length of a JSON header (the record without the PTX, plus its
    sha256 and length), the header, the PTX bytes. Self-contained, so a cubin the host
    cached on disk (some hosts keep assembled cubins under ~/.cache) maps back to its PTX
    in any process."""
    ptx = rec["ptx"].encode()
    head = {k: v for k, v in rec.items() if k != "ptx"}
    head |= {"sha256": hashlib.sha256(ptx).hexdigest(), "ptx_bytes": len(ptx)}
    h = json.dumps(head, sort_keys=True).encode()
    return MARKER + len(h).to_bytes(8, "little") + h + ptx


def parse_cubin(image: bytes) -> dict:
    """make_cubin's record back from its bytes (Unmodeled if they are not whole)."""
    n = int.from_bytes(image[len(MARKER) : len(MARKER) + 8], "little")
    start = len(MARKER) + 8
    try:
        head = json.loads(image[start : start + n])
        ptx = image[start + n : start + n + head["ptx_bytes"]]
    except (ValueError, KeyError) as e:
        raise Unmodeled(f"a damaged stand-in cubin: {e}") from e
    if hashlib.sha256(ptx).hexdigest() != head["sha256"]:
        raise Unmodeled("a stand-in cubin whose PTX does not match its digest")
    return {**head, "ptx": ptx.decode()}


class Unmodeled(RuntimeError):
    """A driver function, argument or image the CPU-only stand-in does not model: the
    dump fails rather than guess."""


ROOT: list = []  # the export root (dump.py sets it): host frames lie below it


def _caller() -> str:
    """The innermost host-code frame: `<path below the export root>:line`."""
    root = ROOT[0] if ROOT else None
    for f in reversed(traceback.extract_stack()[:-1]):
        p = Path(f.filename)
        if root is not None and p.is_absolute() and p.resolve().is_relative_to(root):
            return f"{p.resolve().relative_to(root)}:{f.lineno}"
    return "?"


class Module:
    def __init__(self, handle: int, ptx: str, how: dict):
        self.handle, self.ptx, self.how = handle, ptx, how
        self.sha256 = hashlib.sha256(ptx.encode()).hexdigest()
        try:
            self.parsed = ptx_parse.parse(ptx)
        except ptx_parse.PtxSyntaxError as e:
            raise Unmodeled(f"the loaded PTX does not parse: {e}") from e
        self.target = self.parsed.target
        self.entries = {f.name: f for f in self.parsed.entries}
        self._cubin = None

    def cubin(self, model) -> tuple:
        """(cubin bytes, ptxas version) of this PTX made with the local ptxas (static
        shared memory, registers), cached."""
        if self._cubin is None:
            self._cubin = model.local_cubin(self.ptx, self.target)
        return self._cubin


class Function:
    def __init__(self, handle: int, module: Module, entry: str):
        self.handle, self.module, self.entry = handle, module, entry
        self.fn = module.entries[entry]
        self.attrs: dict = {}  # CUfunction_attribute value -> int, as the host set them
        self.cache_config = None
        self.params = ptx_launch.ptx_params(module.ptx, entry)
        req = self.fn.directives.get("reqnctapercluster")
        self.req_cluster = tuple(req) + (1,) * (3 - len(req)) if req else None
        req = self.fn.directives.get("reqntid")
        self.reqntid = tuple(req) + (1,) * (3 - len(req)) if req else None
        self._static = None

    def static_smem(self, model) -> int:
        """SHARED_SIZE_BYTES: 0 for a kernel without static .shared variables (its PTX
        declares only extern, dynamic ones), else measured on a cubin of the local ptxas."""
        if self._static is None:
            mod = self.module.parsed
            static = [
                v
                for v in mod.vars + self.fn.vars
                if v.space == "shared" and not v.extern
            ]
            if not static:
                self._static = 0
            else:
                cubin, _v = self.module.cubin(model)
                self._static = _static_smem(cubin, self.entry)
        return self._static


def _static_smem(cubin: bytes, entry: str) -> int:
    """cuFuncGetAttribute SHARED_SIZE_BYTES of `entry` in an ELF cubin: its
    .nv.shared.<entry> section without the 1 KiB the device reserves at its bottom
    (frontend/cute/host_patches.py static_smem, measured against the driver on GB300;
    copied: that module needs the CuTe DSL); 0 without the section."""
    (shoff,) = struct.unpack_from("<Q", cubin, 0x28)
    shentsize, shnum, shstrndx = struct.unpack_from("<HHH", cubin, 0x3A)

    def section(i: int) -> tuple:
        return struct.unpack_from("<IIQQQQIIQQ", cubin, shoff + i * shentsize)

    names = section(shstrndx)[4]
    want = f".nv.shared.{entry}\0".encode()
    for i in range(shnum):
        name, size = section(i)[0], section(i)[5]
        if cubin[names + name : names + name + len(want)] == want:
            if size < 1024:
                raise Unmodeled(f"{entry}: .nv.shared section of {size} bytes")
            return size - 1024
    return 0


class Model:
    def __init__(
        self,
        arch: str,
        num_sms: int,
        driver_version: int = 13000,
        tools: dict | None = None,
    ):
        m = re.fullmatch(r"sm_(\d+)(\d)a?", arch)
        if not m:
            raise ValueError(f"arch {arch!r}: expected sm_<major><minor>[a]")
        self.cc = (int(m[1]), int(m[2]))
        if self.cc not in ((10, 0), (10, 3)):
            raise ValueError(f"arch {arch}: the stand-in models sm_100 and sm_103 only")
        self.arch, self.num_sms, self.driver_version = arch, num_sms, driver_version
        self.target = f"sm_{self.cc[0]}{self.cc[1]}"
        self.stack = [PRIMARY_CTX]  # current contexts (torch initialized CUDA)
        self.capture_mode = 0  # CU_STREAM_CAPTURE_MODE_GLOBAL
        self.modules: dict[int, Module] = {}
        self.functions: dict[int, Function] = {}
        self.images: dict = {}  # sha256 hex -> {ptx, via, version, flags, loc}: ptxas.py
        self.launches: list = []  # raw launch records, in order
        self.encodes: list = []  # cuTensorMapEncodeTiled records
        self.queries: list = []  # occupancy / attribute queries answered
        self.answered: list = []  # calls answered with an error code
        self.errors: list = []  # failures inside ctypes callbacks (fail the dump)
        self.calls: list = []  # every modeled call: (name, loc)
        self.on_launch = None  # dump.py: called with each raw launch record
        # the local ptxas {path, version} and cuobjdump path (resolved before the patches)
        self.tools = tools or {}
        self.lock = threading.Lock()
        self._next = 0x10000

    # ------------------------------------------------------------ bookkeeping
    def _handle(self) -> int:
        self._next += 0x10
        return self._next

    def note(self, name: str) -> None:
        self.calls.append((name, _caller()))

    def fail(self, name: str, code: int, why: str) -> int:
        self.answered.append({"call": name, "code": code, "why": why, "loc": _caller()})
        return code

    def current(self) -> int:
        return self.stack[-1] if self.stack else 0

    # ------------------------------------------------------------- device
    def device_attribute(self, attr: int, dev: int) -> tuple:
        if dev != 0:
            return self.fail("cuDeviceGetAttribute", 101, f"device {dev}"), None
        A = CU.CUdevice_attribute
        table = {
            int(A.CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR): self.cc[0],
            int(A.CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR): self.cc[1],
            int(A.CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT): self.num_sms,
            int(
                A.CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN
            ): MAX_SHARED_OPTIN,
            int(
                A.CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_MULTIPROCESSOR
            ): MAX_SHARED_SM,
            int(A.CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_BLOCK): 1024,
            int(A.CU_DEVICE_ATTRIBUTE_WARP_SIZE): 32,
        }
        if attr not in table:
            raise Unmodeled(
                f"cuDeviceGetAttribute({_enum_name(A, attr)}) is not modeled"
            )
        self.queries.append({"call": "cuDeviceGetAttribute", "attr": _enum_name(A, attr),
                             "answer": table[attr], "loc": _caller()})  # fmt: skip
        return SUCCESS, table[attr]

    # ------------------------------------------------------------- contexts
    def ctx_push(self, ctx: int) -> int:
        if ctx != PRIMARY_CTX:
            raise Unmodeled(
                f"cuCtxPushCurrent of context {ctx:#x} (only device 0's primary)"
            )
        self.stack.append(ctx)
        return SUCCESS

    def ctx_pop(self) -> tuple:
        if not self.stack:
            return self.fail(
                "cuCtxPopCurrent", INVALID_CONTEXT, "no current context"
            ), 0
        return SUCCESS, self.stack.pop()

    def ctx_set(self, ctx: int) -> int:
        if ctx not in (0, PRIMARY_CTX):
            raise Unmodeled(f"cuCtxSetCurrent of context {ctx:#x}")
        if self.stack:
            self.stack.pop()
        if ctx:
            self.stack.append(ctx)
        return SUCCESS

    # ------------------------------------------------------------- modules
    def load(self, image: bytes, via: str) -> tuple:
        """cuModuleLoadData: (CUresult, module handle)."""
        if not self.current():
            return self.fail(via, INVALID_CONTEXT, "no current context"), 0
        if image.startswith(MARKER):
            rec = parse_cubin(image)
            ptx, how = (
                rec["ptx"],
                {"via": "ptxas", **{k: v for k, v in rec.items() if k != "ptx"}},
            )
            self.images.setdefault(rec["sha256"], rec)
        elif image.startswith(b"\x7fELF") or image[:4] in (
            b"\x50\xed\x55\xba",
            b"\x46\x41\x54\x42",
        ):
            raise Unmodeled(
                "a cubin or fatbin the stand-in ptxas did not make: its PTX is unknown"
            )
        else:
            text = image.split(b"\0", 1)[0].decode("utf-8", errors="strict")
            if ".version" not in text or ".target" not in text:
                return self.fail(via, INVALID_IMAGE, "not PTX text"), 0
            ptx, how = text, {"via": "jit", "version": None}
        h = self._handle()
        self.modules[h] = Module(h, ptx, {**how, "loc": _caller()})
        return SUCCESS, h

    def get_function(self, module: int, name: str) -> tuple:
        mod = self.modules.get(module)
        if mod is None:
            return self.fail(
                "cuModuleGetFunction", INVALID_HANDLE, f"module {module:#x}"
            ), 0
        if name not in mod.entries:
            return self.fail("cuModuleGetFunction", NOT_FOUND, f"no .entry {name}"), 0
        h = self._handle()
        self.functions[h] = Function(h, mod, name)
        return SUCCESS, h

    def function(self, handle: int, call: str) -> Function:
        f = self.functions.get(int(handle))
        if f is None:
            raise Unmodeled(
                f"{call} of a function handle {int(handle):#x} the stand-in did not make"
            )
        return f

    # ------------------------------------------------------------- attributes
    def set_attribute(self, handle: int, attr: int, value: int) -> int:
        f = self.function(handle, "cuFuncSetAttribute")
        F = CU.CUfunction_attribute
        name = _enum_name(F, attr)
        if attr >= int(F.CU_FUNC_ATTRIBUTE_MAX):  # not an attribute of this driver
            return self.fail("cuFuncSetAttribute", INVALID_VALUE,
                             f"attribute {attr} (no CUfunction_attribute of driver {self.driver_version})")  # fmt: skip
        if attr == int(F.CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES):
            if value < 0 or value + f.static_smem(self) > MAX_SHARED_OPTIN:
                return self.fail("cuFuncSetAttribute", INVALID_VALUE,
                                 f"MAX_DYNAMIC_SHARED_SIZE_BYTES {value} + static {f.static_smem(self)} "
                                 f"> {MAX_SHARED_OPTIN}")  # fmt: skip
        elif attr in (int(F.CU_FUNC_ATTRIBUTE_REQUIRED_CLUSTER_WIDTH),
                      int(F.CU_FUNC_ATTRIBUTE_REQUIRED_CLUSTER_HEIGHT),
                      int(F.CU_FUNC_ATTRIBUTE_REQUIRED_CLUSTER_DEPTH)):  # fmt: skip
            if f.req_cluster is not None:
                return self.fail("cuFuncSetAttribute", NOT_PERMITTED,
                                 "REQUIRED_CLUSTER of a kernel whose PTX fixes its cluster")  # fmt: skip
        elif attr not in (int(F.CU_FUNC_ATTRIBUTE_NON_PORTABLE_CLUSTER_SIZE_ALLOWED),
                          int(F.CU_FUNC_ATTRIBUTE_CLUSTER_SCHEDULING_POLICY_PREFERENCE),
                          int(F.CU_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT)):  # fmt: skip
            raise Unmodeled(f"cuFuncSetAttribute({name}) is not modeled")
        f.attrs[attr] = int(value)
        return SUCCESS

    def get_attribute(self, attr: int, handle: int) -> tuple:
        f = self.function(handle, "cuFuncGetAttribute")
        F = CU.CUfunction_attribute
        if attr == int(F.CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES):
            v = f.static_smem(self)
        elif attr == int(F.CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES):
            v = f.attrs.get(attr, DEFAULT_DYNAMIC - f.static_smem(self))
        elif attr in (int(F.CU_FUNC_ATTRIBUTE_REQUIRED_CLUSTER_WIDTH),
                      int(F.CU_FUNC_ATTRIBUTE_REQUIRED_CLUSTER_HEIGHT),
                      int(F.CU_FUNC_ATTRIBUTE_REQUIRED_CLUSTER_DEPTH)):  # fmt: skip
            k = attr - int(F.CU_FUNC_ATTRIBUTE_REQUIRED_CLUSTER_WIDTH)
            v = f.req_cluster[k] if f.req_cluster else f.attrs.get(attr, 0)
        else:
            raise Unmodeled(f"cuFuncGetAttribute({_enum_name(F, attr)}) is not modeled")
        self.queries.append({"call": "cuFuncGetAttribute", "attr": _enum_name(F, attr),
                             "kernel": f.entry, "answer": v, "loc": _caller()})  # fmt: skip
        return SUCCESS, v

    def set_cache_config(self, handle: int, config: int) -> int:
        f = self.function(handle, "cuFuncSetCacheConfig")
        f.cache_config = int(config)
        return SUCCESS

    # ------------------------------------------------------------- launches
    def launch(self, handle, grid, block, smem: int, stream: int, params_addr: int,
               extra: int, attrs: list, via: str) -> int:  # fmt: skip
        """Validate and record one launch (`attrs`: [(id, 64 value bytes)])."""
        f = self.function(handle, via)
        if extra:
            raise Unmodeled(
                f"{via} with `extra` (CU_LAUNCH_PARAM_BUFFER_*) is not modeled"
            )
        if not self.current():
            return self.fail(via, INVALID_CONTEXT, "no current context")
        cluster = None
        info: dict[str, Any] = {
            "pdl": False,
            "cooperative": False,
            "preferred_cluster": None,
        }
        for aid, val in attrs:
            L = CU.CUlaunchAttributeID
            if aid == int(L.CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION):
                cluster = tuple(struct.unpack_from("<3I", val))
            elif aid == int(L.CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION):
                info["pdl"] = bool(struct.unpack_from("<i", val)[0])
            elif aid == int(L.CU_LAUNCH_ATTRIBUTE_COOPERATIVE):
                info["cooperative"] = bool(struct.unpack_from("<i", val)[0])
            elif aid == int(L.CU_LAUNCH_ATTRIBUTE_PREFERRED_CLUSTER_DIMENSION):
                info["preferred_cluster"] = list(struct.unpack_from("<3I", val))
            elif aid == int(L.CU_LAUNCH_ATTRIBUTE_CLUSTER_SCHEDULING_POLICY_PREFERENCE):
                info["scheduling_policy"] = _enum_name(
                    CU.CUclusterSchedulingPolicy, struct.unpack_from("<i", val)[0]
                )
            elif aid == int(L.CU_LAUNCH_ATTRIBUTE_IGNORE):
                continue
            else:
                raise Unmodeled(f"launch attribute {_enum_name(L, aid)} is not modeled")
        why = self._launch_problem(f, tuple(grid), tuple(block), smem, cluster)
        if why:
            return self.fail(via, *why)
        if cluster is None:
            cluster = f.req_cluster or (1, 1, 1)
        params = [dict(p) for p in f.params]
        if params and not params_addr:
            return self.fail(
                via, INVALID_VALUE, "no kernelParams for a kernel with parameters"
            )
        ptrs = (
            (ctypes.c_void_p * len(params)).from_address(params_addr) if params else []
        )
        for p, ptr in zip(params, ptrs):
            if not ptr:
                raise Unmodeled(f"{via}: kernelParams[{p['i']}] is null")
            p["bytes"] = ctypes.string_at(ptr, p["size"]).hex()
        F = CU.CUfunction_attribute
        func_attrs = {_enum_name(F, a): v for a, v in sorted(f.attrs.items())}
        req = [f.attrs.get(int(getattr(F, f"CU_FUNC_ATTRIBUTE_REQUIRED_CLUSTER_{d}")), 0)
               for d in ("WIDTH", "HEIGHT", "DEPTH")]  # fmt: skip
        rec = {
            "entry": f.entry, "function": f.handle, "module": f.module.handle,
            "grid": list(grid), "block": list(block), "cluster": list(cluster),
            "smem_dynamic": int(smem), "stream": int(stream),
            "attrs": {**info, "func_attributes": {"required_cluster": req} if any(req) else {}},
            "func_attrs": func_attrs, "params": params, "via": via, "loc": _caller(),
        }  # fmt: skip
        self.launches.append(rec)
        if self.on_launch is not None:
            self.on_launch(rec)
        return SUCCESS

    def _launch_problem(self, f: Function, grid, block, smem, cluster):
        """(code, why) where the driver refuses the launch, else None."""
        F = CU.CUfunction_attribute
        if (
            any(g < 1 for g in grid)
            or grid[0] >= 1 << 31
            or grid[1] > 65535
            or grid[2] > 65535
        ):
            return INVALID_VALUE, f"grid {grid}"
        if any(b < 1 for b in block) or block[0] * block[1] * block[2] > 1024:
            return INVALID_VALUE, f"block {block}"
        if f.reqntid and tuple(block) != f.reqntid:
            return INVALID_VALUE, f"block {block} but .reqntid {f.reqntid}"
        static = f.static_smem(self)
        limit = f.attrs.get(int(F.CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES),
                            DEFAULT_DYNAMIC - static)  # fmt: skip
        if smem > limit:
            return INVALID_VALUE, (f"{smem} bytes of dynamic shared memory above the "
                                   f"kernel's MAX_DYNAMIC_SHARED_SIZE_BYTES {limit}")  # fmt: skip
        if smem + static > MAX_SHARED_OPTIN:
            return (
                INVALID_VALUE,
                f"shared memory {smem} + {static} > {MAX_SHARED_OPTIN}",
            )
        dims = cluster or f.req_cluster
        if cluster and f.req_cluster and tuple(cluster) != tuple(f.req_cluster):
            return (
                INVALID_VALUE,
                f"cluster {cluster} but .reqnctapercluster {f.req_cluster}",
            )
        if dims:
            size = dims[0] * dims[1] * dims[2]
            portable = f.attrs.get(
                int(F.CU_FUNC_ATTRIBUTE_NON_PORTABLE_CLUSTER_SIZE_ALLOWED), 0
            )
            if size > (16 if portable else 8):
                return INVALID_CLUSTER_SIZE, f"cluster {dims} of {size} CTAs"
            if any(g % c for g, c in zip(grid, dims)):
                return (
                    INVALID_CLUSTER_SIZE,
                    f"grid {grid} not a multiple of cluster {dims}",
                )
        return None

    # ------------------------------------------------------------- tensormaps
    def encode(self, out: int, code, rank, address, dims, strides, box, estrides, modes,
               call: str, binding_owned: bool = False) -> int:  # fmt: skip
        """cuTensorMapEncodeTiled into the 128 bytes at `out`. `binding_owned`: cuda-python's
        own CUtensorMap object (its cuTensorMapEncodeTiled allocates the output), whose
        address alignment (cuda.h: 64 bytes) is the binding's, not the host's: not
        checked."""
        tmap.check(0 if binding_owned else out, code, rank, address, dims, strides, box,
                   estrides, modes)  # fmt: skip
        raw = tmap.encode(code, rank, address, dims, strides, box, estrides, *modes)
        ctypes.memmove(out, raw, 128)
        self.encodes.append({"index": len(self.encodes), "call": call, "loc": _caller(),
                             "args": {"dtype": code, "rank": rank, "address": address,
                                      "dims": dims, "strides": strides, "box": box,
                                      "estrides": estrides, "modes": list(modes)},
                             "raw": raw.hex()})  # fmt: skip
        return SUCCESS

    def encode_record(self, raw: bytes) -> dict | None:
        """The latest encode call whose bytes `raw` are; else the latest one they are
        address bits aside (cuTensorMapReplaceAddress keeps the record); else None."""
        for rec in reversed(self.encodes):
            if rec["raw"] == raw.hex():
                return rec
        mask = ((1 << 53) - 1) << 4
        key = int.from_bytes(raw, "little") & ~mask
        for rec in reversed(self.encodes):
            if (
                int(rec["raw"], 16)
                and int.from_bytes(bytes.fromhex(rec["raw"]), "little") & ~mask == key
            ):
                return rec
        return None

    def replace_address(self, ptr: int, address: int, call: str) -> int:
        raw = ctypes.string_at(ptr, 128)
        try:
            why = tmap.address_problem(raw, address)
        except ptx_launch.LaunchError as e:
            raise Unmodeled(f"{call} on bytes that are no CUtensorMap: {e}") from e
        if why:
            return self.fail(call, INVALID_VALUE, why)
        ctypes.memmove(ptr, tmap.replace_address(raw, address), 128)
        self.calls.append((f"{call} {address:#x}", _caller()))
        return SUCCESS

    # ------------------------------------------------------------- occupancy
    def local_cubin(self, ptx: str, target: str) -> tuple:
        """(cubin, version) of `ptx` assembled for its target with the local ptxas
        (Triton's): the static shared memory and registers the driver reads from a cubin.
        Unmodeled if it cannot be made."""
        ptxas = self.tools.get("ptxas")
        if not ptxas:
            raise Unmodeled(
                "no local ptxas to measure a cubin's static shared memory / registers"
            )
        with tempfile.TemporaryDirectory() as d:
            src, out = Path(d) / "k.ptx", Path(d) / "k.cubin"
            src.write_text(ptx)
            proc = _REAL_RUN(
                [ptxas["path"], f"--gpu-name={target}", str(src), "-o", str(out)]
            )
            if proc.returncode != 0:
                raise Unmodeled(f"the local ptxas ({ptxas['path']}) cannot assemble the PTX: "
                                f"{proc.stderr[-1000:]}")  # fmt: skip
            return out.read_bytes(), ptxas["version"]

    def resources(self, f: Function) -> dict:
        cubin, version = f.module.cubin(self)
        if not self.tools.get("cuobjdump"):
            raise Unmodeled("no local cuobjdump to read a cubin's registers")
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "k.cubin"
            path.write_bytes(cubin)
            out = _REAL_RUN([self.tools["cuobjdump"], "-res-usage", str(path)])
        found = {m[1]: m for m in occupancy._RES.finditer(out.stdout)}
        m = found.get(f.entry)
        if m is None:
            raise Unmodeled(f"cuobjdump -res-usage gave no resources of {f.entry}")
        return {"registers": int(m[2]), "static_smem": int(m[4]), "ptxas": version}

    def ctas_per_sm(self, f: Function, threads: int, smem: int) -> dict:
        lim = occupancy.LIMITS[self.target]
        res = self.resources(f)
        warps = -(-threads // 32)
        regs_per_warp = -(-res["registers"] * 32 // lim["reg_unit"]) * lim["reg_unit"]
        total = res["static_smem"] + smem
        smem_cta = (
            -(-(total + lim["smem_reserved"]) // lim["smem_unit"]) * lim["smem_unit"]
        )
        bounds = {"ctas": lim["ctas"], "threads": lim["threads"] // threads if threads else 0,
                  "registers": lim["regs"] // (warps * regs_per_warp) if regs_per_warp else lim["ctas"],
                  "smem": lim["smem"] // smem_cta}  # fmt: skip
        if threads > 1024 or total > lim["smem_cta"]:
            bounds["launch"] = 0
        by = min(bounds, key=lambda k: bounds[k])
        return {"ctas": bounds[by], "limited_by": by, "registers": res["registers"],
                "smem_per_cta": smem_cta, "registers_from_ptxas": res["ptxas"]}  # fmt: skip

    def max_active_clusters(self, handle, block, smem, cluster) -> tuple:
        f = self.function(handle, "cuOccupancyMaxActiveClusters")
        dims = cluster or f.req_cluster
        if not dims:
            return self.fail(
                "cuOccupancyMaxActiveClusters", INVALID_CLUSTER_SIZE, "no cluster"
            ), 0
        per = self.ctas_per_sm(f, block[0] * block[1] * block[2], smem)
        size = dims[0] * dims[1] * dims[2]
        answer = self.num_sms * per["ctas"] // size
        self.queries.append({"call": "cuOccupancyMaxActiveClusters", "kernel": f.entry,
                             "block": list(block), "dynamic_smem": smem, "cluster": list(dims),
                             "model": {"num_sms": self.num_sms, "target": self.target,
                                       "ctas_per_sm": per["ctas"], **per},
                             "answer": answer, "loc": _caller()})  # fmt: skip
        return SUCCESS, answer

    def max_blocks_per_sm(self, handle, threads: int, smem: int) -> tuple:
        f = self.function(handle, "cuOccupancyMaxActiveBlocksPerMultiprocessor")
        per = self.ctas_per_sm(f, threads, smem)
        self.queries.append({"call": "cuOccupancyMaxActiveBlocksPerMultiprocessor",
                             "kernel": f.entry, "threads": threads, "dynamic_smem": smem,
                             "model": {"num_sms": self.num_sms, "target": self.target,
                                       "ctas_per_sm": per["ctas"], **per},
                             "answer": per["ctas"], "loc": _caller()})  # fmt: skip
        return SUCCESS, per["ctas"]

    def available_dynamic_smem(self, handle, blocks: int, threads: int) -> tuple:
        f = self.function(handle, "cuOccupancyAvailableDynamicSMemPerBlock")
        lim = occupancy.LIMITS[self.target]
        res = self.resources(f)
        if blocks < 1:
            return self.fail(
                "cuOccupancyAvailableDynamicSMemPerBlock", INVALID_VALUE, "blocks"
            ), 0
        per = lim["smem"] // blocks - lim["smem_reserved"]
        per = per // lim["smem_unit"] * lim["smem_unit"]
        answer = max(0, min(per, lim["smem_cta"]) - res["static_smem"])
        self.queries.append({"call": "cuOccupancyAvailableDynamicSMemPerBlock", "kernel": f.entry,
                             "blocks": blocks, "threads": threads, "answer": answer,
                             "loc": _caller()})  # fmt: skip
        return SUCCESS, answer


_REAL_POPEN = (
    subprocess.Popen
)  # the model's own ptxas/cuobjdump runs (ptxas.py patches Popen)


def _REAL_RUN(cmd: list, **_kw):
    """subprocess.run(cmd, capture_output=True, text=True) with the real Popen."""
    p = _REAL_POPEN(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    out, err = p.communicate()
    return subprocess.CompletedProcess(cmd, p.returncode, out, err)


def _enum_name(enum, value: int) -> str:
    try:
        return enum(value).name
    except ValueError:
        return f"{enum.__name__}({value})"


# ------------------------------------------------------------------ cuda.bindings shim


def _int(x) -> int:
    """The integer value of a binding handle, enum or int argument."""
    if x is None:
        return 0
    if isinstance(x, int):
        return int(x)
    try:
        return int(x)
    except TypeError:
        raise Unmodeled(
            f"argument {x!r} of type {type(x).__name__} is not modeled"
        ) from None


def _params_address(kernel_params, keep: list) -> int:
    """The void** a `kernelParams` argument passes, as cuda.bindings builds it
    (_HelperKernelParams): None/0, an int address, a buffer (its address), or a pair of
    tuples (values, ctypes types) packed one value per slot."""
    if kernel_params is None or (isinstance(kernel_params, int) and kernel_params == 0):
        return 0
    if isinstance(kernel_params, int):
        return kernel_params
    if (
        isinstance(kernel_params, tuple)
        and len(kernel_params) == 2
        and all(isinstance(x, tuple) for x in kernel_params)
    ):
        values, types = kernel_params
        if len(values) != len(types):
            raise TypeError("Argument 'kernelParams' has tuples with different length")
        slots = (ctypes.c_void_p * max(1, len(values)))()
        for k, (v, t) in enumerate(zip(values, types)):
            if t is None:
                if callable(getattr(v, "getPtr", None)):
                    slots[k] = v.getPtr()
                elif isinstance(v, ctypes.Structure):
                    slots[k] = ctypes.addressof(v)
                else:
                    raise Unmodeled(f"kernelParams value {v!r} with type None")
            elif t is ctypes.c_void_p:
                if isinstance(v, ctypes.c_void_p):
                    v = v.value or 0
                elif callable(getattr(v, "getPtr", None)):
                    v = v.getPtr()
                cell = ctypes.c_void_p(v)
                keep.append(cell)
                slots[k] = ctypes.addressof(cell)
            else:
                cell = t(v)
                keep.append(cell)
                slots[k] = ctypes.addressof(cell)
        keep.append(slots)
        return ctypes.addressof(slots)
    try:
        view = memoryview(kernel_params)
    except TypeError:
        raise TypeError(
            f"Argument 'kernelParams' is not a valid type: {type(kernel_params)}"
        ) from None
    buf = (ctypes.c_char * view.nbytes).from_buffer(view) if not view.readonly else None
    if buf is None:
        raise Unmodeled("a read-only kernelParams buffer")
    keep.append(buf)
    return ctypes.addressof(buf)


def _attr_bytes(a) -> tuple:
    """(id, the 64 value bytes) of a CUlaunchAttribute (its C struct: id, pad, value)."""
    raw = ctypes.string_at(a.getPtr(), 72)
    return struct.unpack_from("<I", raw)[0], raw[8:72]


def install_bindings(model: Model):
    """Replace the functions of the real cuda.bindings.driver module (module doc); returns
    a function that restores them."""
    # every driver API function (not the types: cuuint64_t, ... stay the real ones)
    saved = {
        n: getattr(CU, n)
        for n in dir(CU)
        if n.startswith("cu")
        and callable(getattr(CU, n))
        and not isinstance(getattr(CU, n), type)
    }
    R = CU.CUresult

    def res(code, *values):
        return (R(code), *values)

    def refuse(name):
        def stub(*a, **k):
            raise Unmodeled(
                f"cuda.bindings.driver.{name} is not modeled by the CPU-only stand-in"
            )

        return stub

    def guarded(name, fn):
        def call(*a, **k):
            with model.lock:
                model.note(name)
                return fn(*a, **k)

        call.__name__ = name
        return call

    def cuLaunchKernel(f, gx, gy, gz, bx, by, bz, smem, stream, kernelParams, extra):
        keep: list = []
        addr = _params_address(kernelParams, keep)
        return res(model.launch(f, (gx, gy, gz), (bx, by, bz), int(smem), _int(stream), addr,
                                _int(extra), [], "cuda.bindings.cuLaunchKernel"))  # fmt: skip

    def cuLaunchKernelEx(config, f, kernelParams, extra):
        keep: list = []
        addr = _params_address(kernelParams, keep)
        attrs = list(config.attrs or [])
        n = int(config.numAttrs)
        if n > len(attrs):
            raise Unmodeled(f"CUlaunchConfig.numAttrs {n} > {len(attrs)} attributes")
        return res(model.launch(f, (config.gridDimX, config.gridDimY, config.gridDimZ),
                                (config.blockDimX, config.blockDimY, config.blockDimZ),
                                int(config.sharedMemBytes), _int(config.hStream), addr, _int(extra),
                                [_attr_bytes(a) for a in attrs[:n]], "cuda.bindings.cuLaunchKernelEx"))  # fmt: skip

    def cuModuleLoadData(image):
        if isinstance(image, (bytes, bytearray, memoryview)):
            data = bytes(image)
        elif isinstance(image, str):
            data = image.encode()
        elif isinstance(image, int):
            data = _image_at(image)
        else:
            raise Unmodeled(f"cuModuleLoadData image of type {type(image).__name__}")
        code, h = model.load(data, "cuda.bindings.cuModuleLoadData")
        return res(code, CU.CUmodule(h) if code == SUCCESS else None)

    def cuModuleGetFunction(hmod, name):
        nm = name.decode() if isinstance(name, (bytes, bytearray)) else str(name)
        code, h = model.get_function(_int(hmod), nm)
        return res(code, CU.CUfunction(h) if code == SUCCESS else None)

    def cuTensorMapEncodeTiled(dtype, rank, address, dims, strides, box, estrides, interleave,
                               swizzle, l2, oob):  # fmt: skip
        t = CU.CUtensorMap()
        r = _int(rank)
        code = model.encode(t.getPtr(), _int(dtype), r, _int(address),
                            [_int(x) for x in list(dims)[:r]], [_int(x) for x in list(strides or [])[: r - 1]],
                            [_int(x) for x in list(box)[:r]], [_int(x) for x in list(estrides)[:r]],
                            [_int(interleave), _int(swizzle), _int(l2), _int(oob)],
                            "cuda.bindings.cuTensorMapEncodeTiled", binding_owned=True)  # fmt: skip
        return res(code, t if code == SUCCESS else None)

    def cuTensorMapReplaceAddress(tensorMap, address):
        return res(
            model.replace_address(
                tensorMap.getPtr(),
                _int(address),
                "cuda.bindings.cuTensorMapReplaceAddress",
            )
        )

    def cuDeviceGetAttribute(attrib, dev):
        return res(*model.device_attribute(_int(attrib), _int(dev)))

    def cuFuncGetAttribute(attrib, hfunc):
        return res(*model.get_attribute(_int(attrib), _int(hfunc)))

    def cuCtxGetCurrent():
        return res(SUCCESS, CU.CUcontext(model.current()))

    def cuCtxPopCurrent():
        code, c = model.ctx_pop()
        return res(code, CU.CUcontext(c))

    def cuOccupancyMaxActiveClusters(func, config):
        cluster = None
        for a in list(config.attrs or [])[: int(config.numAttrs)]:
            aid, val = _attr_bytes(a)
            if aid == int(CU.CUlaunchAttributeID.CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION):
                cluster = tuple(struct.unpack_from("<3I", val))
            elif aid != int(
                CU.CUlaunchAttributeID.CU_LAUNCH_ATTRIBUTE_CLUSTER_SCHEDULING_POLICY_PREFERENCE
            ):
                raise Unmodeled(
                    f"cuOccupancyMaxActiveClusters with launch attribute {aid}"
                )
        return res(*model.max_active_clusters(func, (config.blockDimX, config.blockDimY, config.blockDimZ),
                                              int(config.sharedMemBytes), cluster))  # fmt: skip

    def cuGetErrorName(err):
        return res(SUCCESS, _enum_name(CU.CUresult, _int(err)).encode())

    def cuGetErrorString(err):
        return res(SUCCESS, _enum_name(CU.CUresult, _int(err)).encode())

    def cuThreadExchangeStreamCaptureMode(mode):
        # the calling thread's capture interaction mode; the driver starts it at GLOBAL
        prev, model.capture_mode = model.capture_mode, _int(mode)
        return res(SUCCESS, CU.CUstreamCaptureMode(prev))

    modeled = {
        "cuThreadExchangeStreamCaptureMode": cuThreadExchangeStreamCaptureMode,
        # the CPU run captures no stream (torch.cuda.is_current_stream_capturing: False)
        "cuStreamIsCapturing": lambda stream: res(
            SUCCESS, CU.CUstreamCaptureStatus.CU_STREAM_CAPTURE_STATUS_NONE),
        "cuInit": lambda flags: res(SUCCESS),
        "cuDriverGetVersion": lambda: res(SUCCESS, model.driver_version),
        "cuDeviceGet": lambda ordinal: res(SUCCESS, CU.CUdevice(0)) if _int(ordinal) == 0
        else res(101, None),
        "cuDeviceGetCount": lambda: res(SUCCESS, 1),
        "cuDeviceGetAttribute": cuDeviceGetAttribute,
        "cuDevicePrimaryCtxRetain": lambda dev: res(SUCCESS, CU.CUcontext(PRIMARY_CTX))
        if _int(dev) == 0 else res(101, None),
        "cuCtxGetCurrent": cuCtxGetCurrent,
        "cuCtxSetCurrent": lambda ctx: res(model.ctx_set(_int(ctx))),
        "cuCtxPushCurrent": lambda ctx: res(model.ctx_push(_int(ctx))),
        "cuCtxPopCurrent": cuCtxPopCurrent,
        "cuCtxGetDevice": lambda: res(SUCCESS, CU.CUdevice(0)),
        "cuModuleLoadData": cuModuleLoadData,
        "cuModuleGetFunction": cuModuleGetFunction,
        "cuFuncSetAttribute": lambda f, a, v: res(model.set_attribute(_int(f), _int(a), _int(v))),
        "cuFuncGetAttribute": cuFuncGetAttribute,
        "cuFuncSetCacheConfig": lambda f, c: res(model.set_cache_config(_int(f), _int(c))),
        "cuLaunchKernel": cuLaunchKernel,
        "cuLaunchKernelEx": cuLaunchKernelEx,
        "cuTensorMapEncodeTiled": cuTensorMapEncodeTiled,
        "cuTensorMapReplaceAddress": cuTensorMapReplaceAddress,
        "cuOccupancyMaxActiveClusters": cuOccupancyMaxActiveClusters,
        "cuOccupancyMaxActiveBlocksPerMultiprocessor": lambda f, b, s: res(
            *model.max_blocks_per_sm(f, _int(b), _int(s))),
        "cuOccupancyAvailableDynamicSMemPerBlock": lambda f, n, b: res(
            *model.available_dynamic_smem(f, _int(n), _int(b))),
        "cuGetErrorName": cuGetErrorName,
        "cuGetErrorString": cuGetErrorString,
    }  # fmt: skip
    for n in saved:
        setattr(CU, n, refuse(n))
    for n, fn in modeled.items():
        setattr(CU, n, guarded(n, fn))

    def restore():
        for n, fn in saved.items():
            setattr(CU, n, fn)

    return restore


def _image_at(address: int) -> bytes:
    """The image bytes at a host address: a stand-in cubin (its length from its header,
    make_cubin) or a NUL-terminated PTX text."""
    head = ctypes.string_at(address, len(MARKER))
    if head == MARKER:
        n = int.from_bytes(ctypes.string_at(address + len(MARKER), 8), "little")
        h = json.loads(ctypes.string_at(address + len(MARKER) + 8, n))
        return ctypes.string_at(address, len(MARKER) + 8 + n + h["ptx_bytes"])
    if ctypes.string_at(address, 4) == b"\x7fELF":
        raise Unmodeled(
            "a cubin image the stand-in ptxas did not make: its PTX is unknown"
        )
    return ctypes.string_at(address)


# ------------------------------------------------------------------ ctypes libcuda shim

_P, _I, _U, _U64, _S = (
    ctypes.c_void_p,
    ctypes.c_int,
    ctypes.c_uint,
    ctypes.c_uint64,
    ctypes.c_size_t,
)
# cuda.h prototypes: name -> (argument types) (every function returns CUresult, an int)
PROTOTYPES = {
    "cuInit": (_U,),
    "cuDriverGetVersion": (_P,),
    "cuDeviceGet": (_P, _I),
    "cuDeviceGetCount": (_P,),
    "cuDeviceGetAttribute": (_P, _I, _I),
    "cuDevicePrimaryCtxRetain": (_P, _I),
    "cuCtxGetCurrent": (_P,),
    "cuCtxSetCurrent": (_P,),
    "cuCtxPushCurrent": (_P,),
    "cuCtxPushCurrent_v2": (_P,),
    "cuCtxPopCurrent": (_P,),
    "cuCtxPopCurrent_v2": (_P,),
    "cuCtxGetDevice": (_P,),
    "cuModuleLoadData": (_P, _P),
    "cuModuleGetFunction": (_P, _P, ctypes.c_char_p),
    "cuFuncSetAttribute": (_P, _I, _I),
    "cuFuncGetAttribute": (_P, _I, _P),
    "cuFuncSetCacheConfig": (_P, _I),
    "cuLaunchKernel": (_P, _U, _U, _U, _U, _U, _U, _U, _P, _P, _P),
    "cuLaunchKernelEx": (_P, _P, _P, _P),
    "cuTensorMapEncodeTiled": (
        _P,
        _I,
        ctypes.c_uint32,
        _P,
        _P,
        _P,
        _P,
        _P,
        _I,
        _I,
        _I,
        _I,
    ),
    "cuTensorMapReplaceAddress": (_P, _P),
    "cuOccupancyMaxActiveClusters": (_P, _P, _P),
    "cuOccupancyMaxActiveBlocksPerMultiprocessor": (_P, _P, _I, _S),
    "cuOccupancyAvailableDynamicSMemPerBlock": (_P, _P, _I, _I),
    "cuGetErrorName": (_I, _P),
    "cuGetErrorString": (_I, _P),
    "cuThreadExchangeStreamCaptureMode": (_P,),
    "cuStreamIsCapturing": (_P, _P),
}


def _config_at(addr: int) -> tuple:
    """(grid, block, smem, stream, [(attr id, 64 value bytes)]) of a CUlaunchConfig in
    host memory (cuda.h layout)."""
    raw = ctypes.string_at(addr, 56)
    gx, gy, gz, bx, by, bz, smem = struct.unpack_from("<7I", raw, 0)
    stream, attrs, n = struct.unpack_from("<QQI", raw, 32)
    out = []
    for k in range(n):
        a = ctypes.string_at(attrs + 72 * k, 72)
        out.append((struct.unpack_from("<I", a)[0], a[8:72]))
    return (gx, gy, gz), (bx, by, bz), smem, stream, out


class Libcuda:
    """The stand-in `ctypes.CDLL("libcuda.so.1")` (module doc)."""

    def __init__(self, model: Model):
        object.__setattr__(self, "_model", model)
        object.__setattr__(self, "_funcs", {})
        object.__setattr__(self, "_callbacks", {})
        object.__setattr__(self, "_FuncPtr", ctypes.CDLL(None)._FuncPtr)
        object.__setattr__(self, "_name", "libcuda.so.1")
        object.__setattr__(self, "_strings", {})

    def __getattr__(self, name):
        if name.startswith("__"):
            raise AttributeError(name)
        return self[name]

    def __getitem__(self, name):
        funcs = self._funcs
        if name not in funcs:
            if name not in PROTOTYPES:
                raise Unmodeled(
                    f"libcuda {name} is not modeled by the CPU-only stand-in"
                )
            impl = getattr(self, "_" + name.removesuffix("_v2"))
            cb = ctypes.CFUNCTYPE(ctypes.c_int, *PROTOTYPES[name])(
                self._guard(name, impl)
            )
            self._callbacks[name] = cb
            fp = self._FuncPtr(ctypes.cast(cb, ctypes.c_void_p).value)
            fp.__name__ = name
            funcs[name] = fp
        return funcs[name]

    def __setattr__(self, name, value):  # host code caching a function: as on a CDLL
        self._funcs[name] = value

    def _guard(self, name, impl):
        model = self._model

        def call(*args):
            try:
                with model.lock:
                    model.note("libcuda." + name)
                    return impl(*args)
            except Exception as e:  # noqa: BLE001 - reported by the dump (a C callback cannot raise)
                model.errors.append(f"libcuda.{name}: {type(e).__name__}: {e}")
                return UNKNOWN

        return call

    # cuda.h functions (pointers as ints; out-parameters written as the driver writes them)
    def _cuInit(self, flags):
        return SUCCESS

    def _cuDriverGetVersion(self, out):
        ctypes.c_int.from_address(out).value = self._model.driver_version
        return SUCCESS

    def _cuDeviceGet(self, out, ordinal):
        if ordinal != 0:
            return self._model.fail("libcuda.cuDeviceGet", 101, f"device {ordinal}")
        ctypes.c_int.from_address(out).value = 0
        return SUCCESS

    def _cuDeviceGetCount(self, out):
        ctypes.c_int.from_address(out).value = 1
        return SUCCESS

    def _cuThreadExchangeStreamCaptureMode(self, mode_ptr):
        # in/out: the new mode in, the previous one out (bindings shim: the same state)
        m = ctypes.c_int.from_address(mode_ptr)
        m.value, self._model.capture_mode = self._model.capture_mode, m.value
        return SUCCESS

    def _cuStreamIsCapturing(self, stream, out):
        ctypes.c_int.from_address(out).value = 0  # CU_STREAM_CAPTURE_STATUS_NONE
        return SUCCESS

    def _cuDeviceGetAttribute(self, out, attr, dev):
        code, v = self._model.device_attribute(attr, dev)
        if code == SUCCESS:
            ctypes.c_int.from_address(out).value = v
        return code

    def _cuDevicePrimaryCtxRetain(self, out, dev):
        if dev != 0:
            return self._model.fail(
                "libcuda.cuDevicePrimaryCtxRetain", 101, f"device {dev}"
            )
        ctypes.c_void_p.from_address(out).value = PRIMARY_CTX
        return SUCCESS

    def _cuCtxGetCurrent(self, out):
        ctypes.c_void_p.from_address(out).value = self._model.current() or None
        return SUCCESS

    def _cuCtxSetCurrent(self, ctx):
        return self._model.ctx_set(ctx or 0)

    def _cuCtxPushCurrent(self, ctx):
        return self._model.ctx_push(ctx or 0)

    def _cuCtxPopCurrent(self, out):
        code, c = self._model.ctx_pop()
        if out:
            ctypes.c_void_p.from_address(out).value = c or None
        return code

    def _cuCtxGetDevice(self, out):
        ctypes.c_int.from_address(out).value = 0
        return SUCCESS

    def _cuModuleLoadData(self, out, image):
        code, h = self._model.load(_image_at(image), "libcuda.cuModuleLoadData")
        if code == SUCCESS:
            ctypes.c_void_p.from_address(out).value = h
        return code

    def _cuModuleGetFunction(self, out, module, name):
        code, h = self._model.get_function(module or 0, name.decode())
        if code == SUCCESS:
            ctypes.c_void_p.from_address(out).value = h
        return code

    def _cuFuncSetAttribute(self, f, attr, value):
        return self._model.set_attribute(f or 0, attr, value)

    def _cuFuncGetAttribute(self, out, attr, f):
        code, v = self._model.get_attribute(attr, f or 0)
        if code == SUCCESS:
            ctypes.c_int.from_address(out).value = v
        return code

    def _cuFuncSetCacheConfig(self, f, config):
        return self._model.set_cache_config(f or 0, config)

    def _cuLaunchKernel(self, f, gx, gy, gz, bx, by, bz, smem, stream, params, extra):
        return self._model.launch(f or 0, (gx, gy, gz), (bx, by, bz), smem, stream or 0,
                                  params or 0, extra or 0, [], "libcuda.cuLaunchKernel")  # fmt: skip

    def _cuLaunchKernelEx(self, config, f, params, extra):
        grid, block, smem, stream, attrs = _config_at(config)
        return self._model.launch(f or 0, grid, block, smem, stream, params or 0, extra or 0,
                                  attrs, "libcuda.cuLaunchKernelEx")  # fmt: skip

    def _cuTensorMapEncodeTiled(self, out, dtype, rank, address, dims, strides, box,
                                estrides, interleave, swizzle, l2, oob):  # fmt: skip
        def arr(p, n, t):
            return (
                [t.from_address(p + ctypes.sizeof(t) * k).value for k in range(n)]
                if n
                else []
            )

        if not 1 <= rank <= 5:
            raise Unmodeled(f"cuTensorMapEncodeTiled tensorRank {rank}")
        return self._model.encode(out or 0, dtype, rank, address or 0,
                                  arr(dims, rank, ctypes.c_uint64), arr(strides, rank - 1, ctypes.c_uint64),
                                  arr(box, rank, ctypes.c_uint32), arr(estrides, rank, ctypes.c_uint32),
                                  [interleave, swizzle, l2, oob], "libcuda.cuTensorMapEncodeTiled")  # fmt: skip

    def _cuTensorMapReplaceAddress(self, tmap_p, address):
        return self._model.replace_address(
            tmap_p or 0, address or 0, "libcuda.cuTensorMapReplaceAddress"
        )

    def _cuOccupancyMaxActiveClusters(self, out, f, config):
        grid, block, smem, stream, attrs = _config_at(config)
        cluster = None
        for aid, val in attrs:
            if aid == int(CU.CUlaunchAttributeID.CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION):
                cluster = tuple(struct.unpack_from("<3I", val))
            elif aid != int(
                CU.CUlaunchAttributeID.CU_LAUNCH_ATTRIBUTE_CLUSTER_SCHEDULING_POLICY_PREFERENCE
            ):
                raise Unmodeled(
                    f"cuOccupancyMaxActiveClusters with launch attribute {aid}"
                )
        code, v = self._model.max_active_clusters(f or 0, block, smem, cluster)
        if code == SUCCESS:
            ctypes.c_int.from_address(out).value = v
        return code

    def _cuOccupancyMaxActiveBlocksPerMultiprocessor(self, out, f, threads, smem):
        code, v = self._model.max_blocks_per_sm(f or 0, threads, smem)
        if code == SUCCESS:
            ctypes.c_int.from_address(out).value = v
        return code

    def _cuOccupancyAvailableDynamicSMemPerBlock(self, out, f, blocks, threads):
        code, v = self._model.available_dynamic_smem(f or 0, blocks, threads)
        if code == SUCCESS:
            ctypes.c_size_t.from_address(out).value = v
        return code

    def _error_string(self, err, out):
        name = _enum_name(CU.CUresult, err).encode()
        buf = self._strings.setdefault(name, ctypes.create_string_buffer(name))
        ctypes.c_void_p.from_address(out).value = ctypes.addressof(buf)
        return SUCCESS

    _cuGetErrorName = _error_string
    _cuGetErrorString = _error_string


def _is_libcuda(name) -> bool:
    if not isinstance(name, (str, bytes)):
        return False
    base = str(name if isinstance(name, str) else name.decode()).rsplit("/", 1)[-1]
    return base in ("libcuda.so", "libcuda.so.1")


def install_ctypes(model: Model):
    """ctypes.CDLL / ctypes.cdll.LoadLibrary of libcuda.so[.1] -> one Libcuda stand-in;
    returns a function that restores ctypes."""
    lib = Libcuda(model)
    real = ctypes.CDLL

    class CDLL(real):
        def __new__(cls, name, *a, **k):
            if _is_libcuda(name):
                return lib
            return super().__new__(cls)

    loader = cast(
        Any, ctypes.cdll
    )  # (LibraryLoader._dlltype: the class it instantiates)
    saved = (ctypes.CDLL, loader._dlltype, loader.__dict__.copy())
    ctypes.CDLL = CDLL
    loader._dlltype = CDLL

    def restore():
        ctypes.CDLL = saved[0]
        loader._dlltype = saved[1]

    return restore


__all__ = ["Model", "Unmodeled", "install_bindings", "install_ctypes", "inspect"]
