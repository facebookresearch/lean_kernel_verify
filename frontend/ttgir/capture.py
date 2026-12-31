# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Intercept Triton kernel launches made by real host code, without launching.

Two hooks (both documented in references/frontend_ttgir.md):

* `JITFunction._do_compile` is replaced by a recorder. `JITFunction.run` reaches it after
  the real binder and `_pack_args` computed the specialization (signature, constexprs,
  divisibility attrs, backend options), exactly as for a GPU launch. The recorder compiles
  the specialization there, as `_do_compile` would, under the compiler settings the host
  has in effect at the launch (knobs, environment, a compile-stage hook: compiles.py),
  once per kernel-cache entry `(jit, device, key)`: a later launch with that entry gets
  the same kernel, as Triton's cache hit gives it on the GPU. It also evaluates the launch
  grid on the real bound arguments and returns None, which makes `run` return before any
  launch.
* `Autotuner.run` is replaced by a loop over every config the autotuner would benchmark
  for these arguments (`prune_configs`, i.e. after `early_config_prune`/`perf_model`).
  For each config it does what `Autotuner.run` does for the selected config on a cold
  tuning cache: zero the `reset_to_zero` arguments if it benchmarked, set `best_config`,
  run the config `pre_hook` (e.g. TMA descriptor block shapes), then
  `fn.run(..., **config.all_kwargs())`. Heuristics wrappers run unchanged.

A launch returns the kernel it compiled, as JITFunction.run does on the GPU, with a
stand-in CUfunction handle (`Functions`, as for a warmup's kernel): host code that keeps it
to launch the same CompiledKernel directly later (a bound launcher: `kernel[grid](...)`,
or `kernel.run(...)` after `kernel._init_handles()`) launches it as a warmup kernel
(below). `warmup` calls (`kernel.warmup(...)`) compile without launching, here as on the
GPU: they are not recorded as launches and return the compiled kernel, with a stand-in
CUfunction handle. Host code may set function attributes on that handle through the
driver API (`ctypes.CDLL("libcuda.so.1").cuFuncSetAttribute`, or the library from
`ctypes.cdll.LoadLibrary`, answered by `_Libcuda`); the attributes the CPU run models are
recorded and every later launch of that kernel carries them in its LaunchRecord
(`attrs.func_attributes`). It may ask how many CTAs or clusters of the kernel fit at once
(`cuOccupancyMaxActiveClusters`, `cuOccupancyMaxActiveBlocksPerMultiprocessor`), answered
for the modeled GPU (occupancy.py) and recorded (`Capture.queries`). A launch of a kernel
whose handle the host loaded (`_init_handles()`) but used in no driver call `_Libcuda`
answered fails: the handle may have reached a driver call the CPU run does not see.
Preloads are not recorded.

Host code may also launch a warmup kernel itself: through its launcher (`kernel.run(...)`,
`kernel[grid](...)`: `_Launcher`, the CudaLauncher stand-in), or through the driver's C
launcher (`driver.active.utils.launch`) with the flat parameter list it built, descriptors
encoded by Triton's make_tensordesc_arg (the driver stand-in's `fill_tma_descriptor_tiled`
gives it a HostTensorMap). `Capture.direct` records such a launch as JITFunction.run
records the same launch: a pointer passed as an address is the CUDA tensor host code read
that data pointer from, a CUtensorMap is the descriptor it encodes, the binder must
specialize the arguments as the warmup did, and the parameters must be the ones Triton's
launcher builds from them; anything else fails the dump.

Host code may also encode a CUtensorMap through `_Libcuda` (cuTensorMapEncodeTiled,
answered by tensormaps.TensorMaps.encode: checked, recorded, a blob naming the record
written in its place) and copy it to device memory with a launch of a 1-D copy kernel,
which `Capture.carry` runs on the CPU when its compiled TTGIR is exactly such a copy and
the bytes it copies are exactly a recorded blob no launch may have written
(`Launch.cpu_copy`; dump.py counts no stale write of it). A later launch's pointer argument
whose bytes hold a recorded blob carries the record (`Launch.tensormaps`, the LaunchRecord
parameter's `tensormap`).

Arguments are snapshotted at capture time because later pre_hooks mutate the same
TensorDescriptor objects. The specialization (tt.divisibility of pointers and ints, ints
equal to 1 as constexprs) is the binder's, computed from the same values a GPU launch
sees; pointer alignment agrees with the GPU because every storage base is checked to be
16-byte aligned, as CUDA caching-allocator blocks (512-byte aligned) are.

After the compile, `launch_record` gives the launch as the GPU would see it (a
LaunchRecord): grid, block, cluster and dynamic shared memory as CudaLauncher and the C
launcher derive them from the kernel metadata, and the flat device parameter list as Triton
itself builds it: `expand_signature` for the types and `wrap_handle_tensordesc` (Triton's
make_tensordesc_args and make_tensordesc_arg) for the values, constexprs dropped and the
global and profile scratch pointers appended. Nothing is encoded: a host TensorDescriptor's
CUtensorMap parameter is the arguments the launcher passes to `fill_tma_descriptor_tiled`
(gpu_free.recorded_tma_fills), i.e. its base address, shape and strides plus the box,
swizzle and element type of `tensordesc_meta`. The list is checked against the `.entry`
of the PTX (count, kind, size and alignment of every parameter) and `.reqntid` /
`.reqnctapercluster`; any difference fails the dump.

During the capture the dump's HostReads mode (host_reads.py, one for the whole run) tracks
host data: every launch records, per tensor argument, the earlier launches' storages its
data may come from (`Launch.sources`) and the storages its integer arguments point into
(`Launch.hinted`), and host reads of such data are logged (`HostReads.reads`). The grid
callable is host code and runs tracked; the binder and the argument snapshots run paused.
"""

import contextvars
import copy
import ctypes
import hashlib
import json
import math
import os
import re
from dataclasses import dataclass, field, fields
from itertools import zip_longest
from typing import Any, cast

import torch
import triton.backends.nvidia.driver as nvidia_driver
from triton.backends.nvidia.compiler import CUDAOptions
from triton.backends.nvidia.driver import expand_signature, wrap_handle_tensordesc
from triton.runtime import driver as triton_driver
from triton.runtime.autotuner import Autotuner
from triton.runtime.jit import JITFunction
from triton.tools.tensor_descriptor import TensorDescriptor

from ..ptx import launch as ptx_launch
from . import gpu_free, occupancy, tensormaps as tmaps
from .compiles import Compiles
from .host_reads import HostReads

# Integer tensors up to this many elements are recorded with their contents (metadata).
MAX_RECORDED_INTS = 1 << 16

_CALL = contextvars.ContextVar("lkv_jit_call")
_CONFIG = contextvars.ContextVar("lkv_autotune_config", default=None)
# The Capture of the host call running (a warmup kernel's launcher stand-in records its
# launches there: _Launcher, Capture.direct).
_ACTIVE = contextvars.ContextVar("lkv_capture", default=None)


@dataclass
class Launch:
    kernel: str
    jit: JITFunction
    signature: dict
    constexprs: dict  # param name -> value
    attrs: dict  # param name -> [[attr, value], ...]
    specialization: dict  # param name -> [type, key] as the binder computed it
    options: dict
    grid: tuple
    args: dict  # param name -> snapshot record
    config: dict | None
    compile_args: (
        tuple  # (signature, constexprs, attrs, options) exactly as JITFunction has them
    )
    sources: dict  # tensor/descriptor param -> [[storage, t], ...] its data may come from (host_reads.py)
    hinted: dict  # integer param -> storages its values point into (address hints, host_reads.py)
    values: tuple  # bound argument values as the launcher reads them (_detached)
    # Function attributes the host set on this kernel before the launch (Functions).
    func_attributes: dict = field(default_factory=dict)
    # Pointer argument -> the recorded tensormap its bytes hold at the launch (tensormaps.py).
    tensormaps: dict = field(default_factory=dict)
    # A launch the capture ran on the CPU (Capture.carry): {src, dst, bytes, tensormap}.
    cpu_copy: dict | None = None
    # The kernel the launch runs, compiled at the launch or at an earlier one with its
    # kernel-cache entry (Capture.kernel), its compile record (compiles.py: the host's
    # compiler settings, the generated sources) and the seconds its compile took (0 if
    # it reused an earlier compile).
    compiled: Any = None  # (a CompiledKernel: triton.compiler.compiler)
    compile_record: dict = field(default_factory=dict)
    compile_seconds: float = 0.0
    # How host code launched it: "jit" (JITFunction.run), "compiled_kernel" (a warmup
    # kernel's own launcher: kernel.run, kernel[grid]) or "driver" (the driver's C
    # launcher, driver.active.utils.launch, with the parameters encoded by host code).
    via: str = "jit"

    def key(self, extra=None) -> str:
        """The specialization's key: a hash of kernel, signature, constexprs, attrs and
        options, and of the compile record's settings and generated sources where it has
        some (dump.json `specs`); `extra` (dump.py: the PTX's digest) tells apart two
        compiles that would share a key."""
        parts = [self.kernel, self.signature, self.constexprs, self.attrs, self.options]
        keyed = {k: v for k, v in self.compile_record.items() if k in KEYED}
        if keyed:
            parts.append(keyed)
        if extra is not None:
            parts.append(extra)
        blob = json.dumps(parts, sort_keys=True, default=str)
        return hashlib.sha256(blob.encode()).hexdigest()[:12]


# The parts of a compile record (compiles.py) that make a specialization of their own.
KEYED = ("knobs", "env", "stages_hook", "sources")


# CUfunction_attribute values (cuda.h) that cuFuncSetAttribute may set: the ones the CPU
# run models (CU_FUNC_ATTRIBUTE_REQUIRED_CLUSTER_{WIDTH,HEIGHT,DEPTH}, by the index of the
# LaunchRecord `func_attributes` entry `required_cluster` they set).
REQUIRED_CLUSTER = {11: 0, 12: 1, 13: 2}
CUDA_ERROR_NOT_PERMITTED = 800
LIBCUDA = ("libcuda.so", "libcuda.so.1")


@dataclass
class Function:
    """A kernel a `warmup` or a launch compiled: its stand-in CUfunction handle, the function
    attributes the host set on it, by LaunchRecord `func_attributes` entry, and whether
    host code loaded the handle (`_init_handles()`); its compile record (compiles.py)."""

    handle: int
    kernel: Any  # the CompiledKernel
    attributes: dict = field(default_factory=dict)
    handed_out: bool = False
    record: dict = field(default_factory=dict)
    # (jit, device key, signature, constexprs, options, attrs) of the warmup's compile
    compile_args: tuple = ()
    launcher: Any = None  # the kernel's launcher stand-in (_Launcher)
    # host code used the handle in a driver call the stand-in answered (an occupancy
    # query, a driver launch): its driver calls reach the stand-in
    queried: bool = False


@dataclass
class Functions:
    """The kernels of the run's warmups and launches, by stand-in handle and by JITFunction kernel-cache
    entry ((id(jit), device key, cache key): later launches with that entry run the same
    compiled kernel, so they get its attributes). One for the run: host code keeps
    handles in module-level caches across inputs."""

    by_handle: dict = field(default_factory=dict)
    by_entry: dict = field(default_factory=dict)

    def add(self, entry: tuple, kernel, record: dict, compile_args: tuple) -> Function:
        handle = 0x10000 + 0x100 * len(self.by_handle)
        fn = Function(handle, kernel, record=record, compile_args=compile_args)
        fn.launcher = _Launcher(kernel, fn)
        self.by_handle[handle] = self.by_entry[entry] = fn

        def init_handles():  # loads nothing: the CPU run has no device
            kernel.function = handle
            kernel._run = fn.launcher
            fn.handed_out = True

        kernel._init_handles = init_handles
        return fn


class _Opaque:
    """What the launcher stand-in gives host code for a value only the C launcher reads
    (its argument annotations and signature metadata): host code may only hand it back."""

    __slots__ = ("what",)

    def __init__(self, what: str):
        self.what = what

    def __repr__(self) -> str:
        return f"<{self.what} (stand-in)>"


class HostTensorMap:
    """What the driver stand-in's fill_tma_descriptor_tiled gives host code for a
    CUtensorMap (Triton's make_tensordesc_arg calls it): the fill's arguments
    (gpu_free.tiled_fill). Host code may only hand it to a launch (Capture.direct)."""

    __slots__ = ("fill",)

    def __init__(self, fill: dict):
        self.fill = fill

    def __repr__(self) -> str:
        return f"<CUtensorMap stand-in {self.fill}>"


def _host_tiled_fill(*args) -> HostTensorMap:
    return HostTensorMap(gpu_free.tiled_fill(*args))


class _Launcher:
    """Stand-in for a warmup kernel's CudaLauncher (`kernel.run` once host code loaded the
    kernel's handles): the attributes host code reads to launch through the driver's C
    launcher itself (driver.active.utils.launch), as the real one has them, and a call
    (kernel.run(...), kernel[grid](...)) that records the launch (Capture.direct)."""

    def __init__(self, kernel, fn: Function):
        md = kernel.metadata
        self._fn = fn
        self.launch_cooperative_grid = md.launch_cooperative_grid
        self.launch_pdl = md.launch_pdl
        self.global_scratch_size = md.global_scratch_size
        self.global_scratch_align = md.global_scratch_align
        self.profile_scratch_size = md.profile_scratch_size
        self.profile_scratch_align = md.profile_scratch_align
        self.auto_tma_recipes = getattr(md, "auto_tma_recipes", []) or []
        self.gsan_enabled = self.gsan_profile_enabled = False
        self.shared = md.shared
        self.arg_annotations = _Opaque(f"arg_annotations of {md.name}")
        self.kernel_signature = _Opaque(f"kernel_signature of {md.name}")

    def __call__(self, gridX, gridY, gridZ, stream, function, kernel_metadata,
                 launch_metadata, launch_enter_hook, launch_exit_hook, *args):  # fmt: skip
        _active("a launch of a warmup kernel").direct(
            self._fn,
            (gridX, gridY, gridZ),
            function,
            kernel_metadata,
            args,
            "compiled_kernel",
        )


def _driver_launch(*args):
    """driver.active.utils.launch while host code runs: Capture._driver_launch of the
    host call running (host code may keep the function across inputs)."""
    return _active("driver.active.utils.launch")._driver_launch(*args)


def _active(what: str):
    capture = _ACTIVE.get()
    if capture is None:
        raise RuntimeError(f"{what} outside a host call of the dump")
    return capture


# CUlaunchConfig and CUlaunchAttribute as cuda.h lays them out (the value union is 64
# bytes); CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION's value is {x, y, z}.
class _CuLaunchAttribute(ctypes.Structure):
    _fields_ = [("id", ctypes.c_int), ("pad", ctypes.c_char * 4), ("value", ctypes.c_uint * 16)]  # fmt: skip


class _CuLaunchConfig(ctypes.Structure):
    _fields_ = [
        ("grid", ctypes.c_uint * 3),
        ("block", ctypes.c_uint * 3),
        ("shared", ctypes.c_uint),
        ("stream", ctypes.c_void_p),
        ("attrs", ctypes.POINTER(_CuLaunchAttribute)),
        ("num_attrs", ctypes.c_uint),
    ]


CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION = 4
_CPARAM = re.compile(r"\(0x([0-9a-f]+)\)>$")


def _pointer(x) -> int:
    """The address a pointer argument of a driver call passes: ctypes.byref(...) (its
    address, offset included), a ctypes pointer, array or structure, c_void_p or an int."""
    if type(x).__name__ == "CArgObject":
        m = _CPARAM.search(repr(x))
        if m is None:
            raise RuntimeError(f"cannot read the address of {x!r}")
        return int(m[1], 16)
    try:
        return tmaps._address(x, "pointer")
    except tmaps.EncodeError as e:
        raise RuntimeError(str(e)) from None


class _Libcuda:
    """Stand-in for `ctypes.CDLL("libcuda.so.1")` (and `ctypes.cdll.LoadLibrary`) during
    the host run: only `cuFuncSetAttribute` on a handle of `Functions`, for the attributes
    in REQUIRED_CLUSTER, `cuTensorMapEncodeTiled` (tensormaps.TensorMaps.encode), and the
    occupancy queries `cuOccupancyMaxActiveClusters` and
    `cuOccupancyMaxActiveBlocksPerMultiprocessor` on such a handle, answered for the
    modeled GPU (Capture.occupancy). Any other driver function, attribute or handle
    raises."""

    def __init__(self, capture):
        self.cuFuncSetAttribute = _CuFuncSetAttribute(capture.functions)
        self.cuTensorMapEncodeTiled = _DriverFunction(capture.tensormaps.encode)
        # recorded in the host call running when host code asks (it may keep this object)
        self.cuOccupancyMaxActiveClusters = _DriverFunction(
            lambda *a: _active("an occupancy query").occupancy_clusters(*a)
        )
        self.cuOccupancyMaxActiveBlocksPerMultiprocessor = _DriverFunction(
            lambda *a: _active("an occupancy query").occupancy_blocks(*a)
        )

    def __getattr__(self, name):
        raise AttributeError(
            "the CPU-only stand-in of libcuda has only cuFuncSetAttribute, "
            "cuTensorMapEncodeTiled, cuOccupancyMaxActiveClusters and "
            f"cuOccupancyMaxActiveBlocksPerMultiprocessor, not {name}"
        )


class _DriverFunction:
    """A stand-in driver function with the attributes host code sets on a ctypes function
    (`restype`, `argtypes`, `errcheck`). Its arguments are taken as given (Python ints or
    ctypes objects, which the stand-in reads either way) and it returns the CUresult as an
    int, what a ctypes function with an integer restype returns; an errcheck is called on
    it as ctypes calls it."""

    def __init__(self, fn):
        self._fn = fn
        self.restype = self.argtypes = self.errcheck = None

    def __call__(self, *args):
        result = self._fn(*args)
        return result if self.errcheck is None else self.errcheck(result, self, args)


class _CuFuncSetAttribute:
    """CUresult cuFuncSetAttribute(CUfunction hfunc, CUfunction_attribute attrib, int value).
    A required cluster dimension set on a kernel whose cluster dims are fixed at compile
    time (`.reqnctapercluster`) is CUDA_ERROR_NOT_PERMITTED, as the driver documents;
    otherwise it is recorded (unset dimensions stay 0, the driver's default)."""

    def __init__(self, functions: Functions):
        self.functions = functions

    def __call__(self, hfunc, attrib, value):
        handle, attrib, value = (getattr(x, "value", x) for x in (hfunc, attrib, value))
        fn = self.functions.by_handle.get(handle)
        if fn is None:
            raise RuntimeError(
                f"cuFuncSetAttribute on {handle!r}: not the function handle of a kernel "
                "the CPU run compiled with warmup"
            )
        if attrib not in REQUIRED_CLUSTER:
            raise RuntimeError(
                f"cuFuncSetAttribute({attrib}) is not modeled by the CPU-only dump"
            )
        if type(value) is not int or value < 0:
            raise RuntimeError(f"cuFuncSetAttribute({attrib}, {value!r}): not modeled")
        if _directive(fn.kernel.asm["ptx"], "reqnctapercluster") is not None:
            return CUDA_ERROR_NOT_PERMITTED
        fn.attributes.setdefault("required_cluster", [0, 0, 0])[
            REQUIRED_CLUSTER[attrib]
        ] = value
        return 0


def supports_disable_all_nv_fence_insertion() -> bool:
    """Whether this Triton build's CUDAOptions supports disabling compiler fence insertion."""
    return any(f.name == "disable_all_nv_fence_insertion" for f in fields(CUDAOptions))


@dataclass
class Capture:
    reads: HostReads  # the dump's source tracking (shared by every input of the run)
    # The run's compiles (the target, the baseline of the compiler settings, the generated
    # sources), warmup kernels and host-encoded tensormaps, shared by its inputs.
    compiles: Compiles
    functions: Functions
    tensormaps: tmaps.TensorMaps
    launches: list = field(default_factory=list)
    # The occupancy queries host code made, answered for the modeled GPU (dump.json
    # `inputs[...].host_queries`).
    queries: list = field(default_factory=list)
    # The kernel the running JITFunction.run launched (what it returns), set by its
    # _do_compile.
    launched: Any = None
    disable_all_nv_fence_insertion: bool = False

    def __enter__(self):
        self._saved = (
            JITFunction.run,
            JITFunction._do_compile,
            Autotuner.run,
            ctypes.CDLL,
            ctypes.cdll,
        )
        orig_run = JITFunction.run
        orig_cdll = ctypes.CDLL
        capture = self

        def run(jit, *args, grid, warmup, **kwargs):
            if getattr(jit, "c_cache", False):
                raise RuntimeError(
                    f"{jit.fn.__name__}: c_cache launches bypass JITFunction.run"
                )
            if (
                capture.disable_all_nv_fence_insertion
                and supports_disable_all_nv_fence_insertion()
            ):
                kwargs["disable_all_nv_fence_insertion"] = True
            token = _CALL.set((args, kwargs, grid))
            capture.launched = None
            try:
                out = orig_run(jit, *args, grid=grid, warmup=warmup, **kwargs)
            finally:
                _CALL.reset(token)
            if out is None and not warmup and capture.launched is not None:
                # the kernel the launch ran, as on the GPU (module doc)
                out, capture.launched = capture.launched, None
            return out

        def do_compile(
            jit, key, signature, device, device_key, constexprs, options, attrs, warmup
        ):
            entry = (id(jit), device_key, key)
            if warmup:
                return capture.warmup(entry, jit, signature, constexprs, options, attrs)
            fn = capture.functions.by_entry.get(entry)
            if (
                fn is not None
                and fn.handed_out
                and not fn.attributes
                and not fn.queried
            ):
                raise RuntimeError(
                    f"{jit.fn.__name__}: launched after the host loaded the function "
                    "handle of its compiled kernel (_init_handles()) without setting an "
                    "attribute through the libcuda stand-in: a driver call the CPU run "
                    "does not see (a libcuda loaded before the host call, cuda-python) "
                    "may have set one"
                )
            kernel, record, seconds = capture.kernel(
                entry, jit, signature, constexprs, options, attrs
            )
            launch = _record(jit, device_key, signature, constexprs, options, attrs,
                             capture.reads, capture.tensormaps)  # fmt: skip
            launch.compiled, launch.compile_record = kernel, record
            launch.compile_seconds = seconds
            if fn is not None:
                launch.func_attributes = copy.deepcopy(fn.attributes)
            else:  # what the launch returns: a later launch of the entry runs it too
                compile_args = (jit, device_key, signature, constexprs, options, attrs)
                fn = capture.functions.add(entry, kernel, record, compile_args)
            capture.launched = fn.kernel
            capture.carry(launch)
            capture.launches.append(launch)
            return None

        def cdll(name, *args, **kwargs):
            if isinstance(name, str) and os.path.basename(name) in LIBCUDA:
                return _Libcuda(capture)
            return orig_cdll(name, *args, **kwargs)

        JITFunction.run = run
        JITFunction._do_compile = do_compile
        Autotuner.run = _autotuner_run
        ctypes.CDLL = cdll
        ctypes.cdll = ctypes.LibraryLoader(cast(Any, cdll))
        # The driver's C launcher and the descriptor fill host code calls itself.
        utils = triton_driver.active.utils
        utils.launch = _driver_launch
        utils.fill_tma_descriptor_tiled = _host_tiled_fill
        self._token = _ACTIVE.set(self)
        self.reads.__enter__()
        return self

    def __exit__(self, *exc):
        self.reads.__exit__(*exc)
        _ACTIVE.reset(self._token)
        utils = triton_driver.active.utils
        del utils.launch, utils.fill_tma_descriptor_tiled
        (
            JITFunction.run,
            JITFunction._do_compile,
            Autotuner.run,
            ctypes.CDLL,
            ctypes.cdll,
        ) = self._saved
        return False

    def carry(self, launch: Launch) -> None:
        """Run `launch` on the CPU if it carries a recorded tensormap into device memory: a
        one-program launch of a kernel whose parameters are two pointers and constexprs and
        whose compiled TTGIR is exactly a 1-D copy between them (tensormaps.copy_kernel),
        when the bytes it copies are 128, lie in the source's storage, are exactly a
        recorded tensormap's blob, and come from no launch (the source's data has no
        launched source: HostReads), and the destination bytes lie in its storage, apart
        from the source's. Then the destination holds what the GPU's holds after the launch
        (`cpu_copy`). Any other launch is skipped as every launch is."""
        ptrs = [n for n, t in launch.signature.items() if t != "constexpr"]
        if (
            launch.grid != (1, 1, 1)
            or len(ptrs) != 2
            or not all(str(launch.signature[n]).startswith("*") for n in ptrs)
        ):
            return
        got = tmaps.copy_kernel(launch.compiled.asm["ttgir"])
        if got is None:
            return
        n, eb, si, di = got
        src, dst, nbytes = launch.args[ptrs[si]], launch.args[ptrs[di]], n * eb
        if nbytes != tmaps.BLOB_BYTES or launch.sources.get(ptrs[si]):
            return
        if not (_holds(src, nbytes) and _holds(dst, nbytes)):
            return
        lo, hi = src["data_ptr"], dst["data_ptr"]
        if lo < hi + nbytes and hi < lo + nbytes:
            return
        rec = self.tensormaps.find(ctypes.string_at(lo, nbytes))
        if rec is None:
            return
        tmaps.copy_bytes(lo, hi, nbytes)
        launch.cpu_copy = {"src": ptrs[si], "dst": ptrs[di], "bytes": nbytes,
                           "tensormap": rec["index"]}  # fmt: skip

    def warmup(self, entry, jit, signature, constexprs, options, attrs):
        """JITFunction.warmup: the compile a launch with these arguments would do, as on
        the GPU, returning the compiled kernel; a later warmup or launch of the same
        kernel-cache entry gets the same kernel (the GPU's cache hit), and so does a warmup
        after a launch of the entry."""
        fn = self.functions.by_entry.get(entry)
        if fn is None:
            kernel, record, _ = self.kernel(
                entry, jit, signature, constexprs, options, attrs
            )
            compile_args = (jit, entry[1], signature, constexprs, options, attrs)
            fn = self.functions.add(entry, kernel, record, compile_args)
        return fn.kernel

    def kernel(self, entry, jit, signature, constexprs, options, attrs) -> tuple:
        """(kernel, compile record, compile seconds) of a launch or warmup with kernel-cache
        entry `entry`: the kernel an earlier warmup or launch of the entry compiled (0 s), as
        Triton's cache returns it on the GPU, else the compile of this launch, now, under the
        host's settings (compiles.py; host reads paused)."""
        fn = self.functions.by_entry.get(entry)
        if fn is not None:
            return fn.kernel, fn.record, 0.0
        got = self.compiles.by_entry.get(entry)
        if got is not None:
            return got[1], got[2], 0.0
        with self.reads.paused():
            kernel, record, seconds = self.compiles.compile(
                jit, signature, constexprs, attrs, options.__dict__
            )
        self.compiles.by_entry[entry] = (jit, kernel, record)
        return kernel, record, seconds

    def _function(self, handle, call: str) -> Function:
        handle = getattr(handle, "value", handle)
        fn = self.functions.by_handle.get(handle)
        if fn is None:
            raise RuntimeError(
                f"{call} on {handle!r}: not the function handle of a kernel the CPU run "
                "compiled with warmup"
            )
        fn.queried = True
        return fn

    def occupancy_clusters(self, num_clusters, func, config) -> int:
        """CUresult cuOccupancyMaxActiveClusters(int *numClusters, CUfunction func, const
        CUlaunchConfig *config): the clusters of the config's cluster dimension (the
        kernel's .reqnctapercluster when it sets none) that the modeled GPU holds at once
        (occupancy.max_active_clusters), for the config's block and dynamic shared
        memory. Another launch attribute, or a cluster dimension the kernel's compiled
        one contradicts, is not modeled."""
        fn = self._function(func, "cuOccupancyMaxActiveClusters")
        cfg = _CuLaunchConfig.from_address(_pointer(config))
        ptx = fn.kernel.asm["ptx"]
        cluster = None
        for i in range(cfg.num_attrs):
            attr = cfg.attrs[i]
            if attr.id != CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION:
                raise RuntimeError(
                    f"cuOccupancyMaxActiveClusters: launch attribute {attr.id} is not "
                    "modeled by the CPU-only dump"
                )
            cluster = [int(attr.value[k]) for k in range(3)]
        compiled = _directive(ptx, "reqnctapercluster")
        if cluster is None:
            cluster = compiled or [1, 1, 1]
        elif compiled is not None and cluster != compiled:
            raise RuntimeError(
                f"cuOccupancyMaxActiveClusters: cluster {cluster} for a kernel compiled "
                f"for {compiled} is not modeled"
            )
        threads = math.prod(int(x) for x in cfg.block)
        self._check_block(fn, threads, "cuOccupancyMaxActiveClusters")
        got = occupancy.max_active_clusters(
            fn.kernel, threads, int(cfg.shared), math.prod(cluster), *self._gpu()
        )
        self._answer(num_clusters, got["clusters"])
        self._query("cuOccupancyMaxActiveClusters", fn, threads, int(cfg.shared), cluster,
                    got, got["clusters"])  # fmt: skip
        return 0

    def occupancy_blocks(self, num_blocks, func, block_size, dynamic_smem) -> int:
        """CUresult cuOccupancyMaxActiveBlocksPerMultiprocessor(int *numBlocks, CUfunction
        func, int blockSize, size_t dynamicSMemSize): the CTAs one SM of the modeled GPU
        holds at once (occupancy.ctas_per_sm)."""
        fn = self._function(func, "cuOccupancyMaxActiveBlocksPerMultiprocessor")
        threads = int(getattr(block_size, "value", block_size))
        smem = int(getattr(dynamic_smem, "value", dynamic_smem))
        self._check_block(fn, threads, "cuOccupancyMaxActiveBlocksPerMultiprocessor")
        got = occupancy.ctas_per_sm(fn.kernel, threads, smem, self._gpu()[1])
        self._answer(num_blocks, got["ctas"])
        self._query("cuOccupancyMaxActiveBlocksPerMultiprocessor", fn, threads, smem,
                    None, got, got["ctas"])  # fmt: skip
        return 0

    def _gpu(self) -> tuple:
        props = cast(Any, triton_driver.active).utils.get_device_properties(0)
        return props["multiprocessor_count"], self.compiles.target

    @staticmethod
    def _check_block(fn: Function, threads: int, call: str) -> None:
        reqntid = _directive(fn.kernel.asm["ptx"], "reqntid")
        if reqntid is not None and threads != math.prod(reqntid):
            raise RuntimeError(
                f"{call}: a block of {threads} threads for a kernel compiled for "
                f"{reqntid} is not modeled"
            )

    @staticmethod
    def _answer(out, value: int) -> None:
        ctypes.c_int.from_address(_pointer(out)).value = value

    def _query(self, call, fn, threads, smem, cluster, got, answer) -> None:
        num_sms, target = self._gpu()
        self.queries.append({
            "call": call, "kernel": fn.kernel.metadata.name, "loc": self.reads.location(),
            "block": threads, "dynamic_smem": smem, "cluster": cluster,
            "model": {"num_sms": num_sms, "target": target, "ctas_per_sm": got["ctas"],
                      "limited_by": got["limited_by"], "registers": got["registers"],
                      "smem_per_cta": got["smem_per_cta"]},
            "answer": answer,
        })  # fmt: skip

    def _driver_launch(self, gridX, gridY, gridZ, stream, function, cooperative, pdl,
                       kernel_metadata, launch_metadata, launch_enter_hook,
                       launch_exit_hook, global_scratch, profile_scratch,
                       arg_annotations, kernel_signature, auto_tma_recipes, params):  # fmt: skip
        """The driver's C launcher (driver.active.utils.launch) called by host code: a
        launch of a warmup kernel with the flat parameter list host code encoded. The
        launcher arguments must be the kernel's own (its launcher's signature metadata,
        flags and packed metadata, no scratch buffers: none modeled), else the launch is
        not modeled; the parameters are decoded and checked (Capture.direct)."""
        fn = self._function(function, "driver.active.utils.launch")
        own = fn.launcher
        problems = [
            what
            for what, ok in (
                ("arg_annotations", arg_annotations is own.arg_annotations),
                ("kernel_signature", kernel_signature is own.kernel_signature),
                ("auto_tma_recipes", list(auto_tma_recipes or []) == list(own.auto_tma_recipes)),
                ("launch_cooperative_grid", bool(cooperative) == bool(own.launch_cooperative_grid)),
                ("launch_pdl", bool(pdl) == bool(own.launch_pdl)),
                ("global_scratch", global_scratch is None and not own.global_scratch_size),
                ("profile_scratch", profile_scratch is None and not own.profile_scratch_size),
            )
            if not ok
        ]  # fmt: skip
        if problems:
            raise RuntimeError(
                f"{fn.kernel.metadata.name}: a driver launch whose {problems} are not the "
                "kernel's own launcher's: not modeled by the CPU-only dump"
            )
        self.direct(
            fn, (gridX, gridY, gridZ), function, kernel_metadata, params, "driver"
        )

    def direct(
        self, fn: Function, grid, function, kernel_metadata, args, via: str
    ) -> None:
        """A launch of kernel `fn` (a warmup's or a launch's) not made through
        JITFunction.run: `args` are the
        launch's arguments by signature entry (via "compiled_kernel": kernel.run or
        kernel[grid]) or its flat parameters as host code encoded them (via "driver").
        Recorded as JITFunction.run would record the same launch: the arguments are
        mapped back to the tensors and descriptors they stand for (_direct_values), the
        binder must specialize them as the warmup was (signature, constexprs, attrs), and
        the parameters the launch passes must be the ones Triton's launcher builds from
        those (the descriptors' CUtensorMaps included)."""
        kernel = fn.kernel
        jit, device_key, signature, constexprs, options, attrs = fn.compile_args
        name = jit.fn.__name__
        if getattr(function, "value", function) != fn.handle:
            raise RuntimeError(f"{name}: launched with another function handle")
        if tuple(kernel_metadata) != tuple(kernel.packed_metadata):
            raise RuntimeError(
                f"{name}: launched with packed metadata {tuple(kernel_metadata)}, the "
                f"kernel's is {tuple(kernel.packed_metadata)}: not modeled"
            )
        grid = tuple(int(getattr(g, "value", g)) for g in grid)
        with self.reads.paused():
            values = _direct_values(name, signature, constexprs, kernel.metadata, args,
                                    via == "driver", self.reads, jit.arg_names)  # fmt: skip
            binder, backend = (
                jit.device_caches[device_key][4],
                jit.device_caches[device_key][3],
            )
            bound, specialization, _ = binder(*values.values())
            _, sig2, cex2, attrs2 = jit._pack_args(
                backend, {}, bound, specialization, None
            )
        hook_attr = (len(jit.arg_names),)  # the custom_pipeline entry (_launch.by_name)
        if (dict(sig2), cex2, attrs2) != (dict(signature), constexprs,
                                          {k: v for k, v in attrs.items() if k != hook_attr}):  # fmt: skip
            raise RuntimeError(
                f"{name}: the launch's arguments specialize the kernel otherwise than its "
                f"warmup (signature {dict(sig2)}, attrs {attrs2}; the warmup's "
                f"{dict(signature)}, {attrs}): the compiled kernel does not fit them"
            )
        with self.reads.paused():
            launch = _launch(jit, signature, constexprs, options, attrs, self.reads,
                             bound, specialization, grid, self.tensormaps)  # fmt: skip
        launch.compiled, launch.compile_record, launch.via = kernel, fn.record, via
        launch.func_attributes = copy.deepcopy(fn.attributes)
        if via == "driver":
            _check_driver_params(launch, kernel, args)
        self.carry(launch)
        self.launches.append(launch)


def _autotuner_run(tuner, *args, **kwargs):
    if getattr(tuner, "include_npot", False):
        raise RuntimeError(
            "autotune(include_npot=True) adds configs at tune time; not supported"
        )
    tuner.nargs = dict(zip(tuner.arg_names, args))
    configs = tuner.prune_configs(kwargs) if len(tuner.configs) > 1 else tuner.configs
    benchmarked = len(tuner.configs) > 1 and (
        len(configs) > 1 or tuner.ir_config_prune is not None
    )
    for config in configs:
        full_nargs = {**tuner.nargs, **kwargs, **config.all_kwargs()}
        if benchmarked:
            tuner.pre_hook(full_nargs, reset_only=True)
        tuner.best_config = config
        if config.pre_hook is not None:
            config.pre_hook(full_nargs)
        token = _CONFIG.set({k: _plain(v) for k, v in config.all_kwargs().items()})
        try:
            tuner.fn.run(*args, **kwargs, **config.all_kwargs())
        finally:
            _CONFIG.reset(token)
    tuner.nargs = None


def _record(
    jit,
    device_key,
    signature,
    constexprs,
    options,
    attrs,
    reads: HostReads,
    tensormaps: tmaps.TensorMaps,
) -> Launch:
    args, kwargs, grid = _CALL.get()
    binder = jit.device_caches[device_key][4]
    with reads.paused():
        bound, specialization, _ = binder(*args, **kwargs)
    if callable(grid):  # host code: its reads are tracked like any other
        grid = grid(bound)
    grid = tuple(int(g) for g in grid) + (1,) * (3 - len(grid))
    with reads.paused():
        return _launch(
            jit,
            signature,
            constexprs,
            options,
            attrs,
            reads,
            bound,
            specialization,
            grid,
            tensormaps,
        )


def _launch(
    jit,
    signature,
    constexprs,
    options,
    attrs,
    reads: HostReads,
    bound: dict,
    specialization,
    grid: tuple,
    tensormaps: tmaps.TensorMaps,
) -> Launch:
    names = jit.arg_names
    # Tuple kernel arguments are flattened to their leaves, named
    # as Triton names them in the TTGIR (tuple._set_name: `arg.i`, `arg.field` of a named
    # tuple, nested `arg.i.j`), so that every by-name table (signature, constexprs, attrs,
    # snapshots, sources, the TTGIR write sets of provenance.written_params) has one entry
    # per leaf.
    leaf_names = _leaf_names(jit.fn.__name__, signature, bound)
    leaves = _leaf_values(leaf_names, bound)

    def by_name(paths: dict) -> dict:
        out = {}
        for path, value in paths.items():
            if path == (len(names),) and paths is attrs:
                # JITFunction.run appends ("custom_pipeline", hash) to the specialization
                # while a compile-stage hook is installed; _pack_args makes it an attr of
                # no parameter (the hook is in the compile record)
                continue
            if path not in leaf_names:
                raise RuntimeError(
                    f"{jit.fn.__name__}: specialization path {path} is no leaf of the "
                    "signature"
                )
            out[leaf_names[path]] = value
        return out

    data = {
        k: v.base if isinstance(v, TensorDescriptor) else v
        for k, v in leaves.items()
        if isinstance(v, (torch.Tensor, TensorDescriptor))
    }
    snapshots = {k: _snapshot(v) for k, v in leaves.items()}
    hinted = {
        k: keys for k, rec in snapshots.items() if (keys := reads.pointees(_ints(rec)))
    }
    return Launch(
        kernel=jit.fn.__name__,
        jit=jit,
        signature=_flat_signature(signature, leaf_names),
        constexprs={k: _plain(v) for k, v in by_name(constexprs).items()},
        attrs=by_name(attrs),
        specialization=_flat_specialization(names, specialization, leaf_names),
        options={k: _plain(v) for k, v in options.__dict__.items()},
        grid=grid,
        args=snapshots,
        config=_CONFIG.get(),
        compile_args=(signature, constexprs, attrs, options.__dict__),
        sources=dict(
            zip(
                data,
                reads.launch(
                    list(data.values()), [k for ks in hinted.values() for k in ks]
                ),
            )
        ),
        hinted=hinted,
        values=tuple(_detached(v) for v in bound.values()),
        tensormaps={
            k: tensormaps.at_launch(rec)
            for k, v in leaves.items()
            if isinstance(v, torch.Tensor)
            and (rec := tensormaps.find(_head(v, tmaps.BLOB_BYTES))) is not None
        },
    )


def _direct_values(
    name, signature, constexprs, md, args, expanded, reads, names
) -> dict:
    """The bound arguments (name -> value, in signature order) a launch of a warmup kernel
    not made through JITFunction.run stands for: its arguments by signature entry or, when
    `expanded`, its flat parameters as the C launcher takes them (expand_signature: a
    descriptor of a kernel with tensordesc_meta is its CUtensorMap, shape and strides; a
    constexpr takes a parameter whose value the launcher ignores). A pointer argument
    given as an address is the CUDA tensor host code read that data pointer from
    (_pointee); a descriptor given as a CUtensorMap is rebuilt from it (_descriptor_of); a
    constexpr is its compiled value. A tuple argument is one value holding its leaves'
    (as JITFunction.run binds it; flat, a descriptor's parameters spliced in where it
    stands), of the type given (a named tuple's leaves keep their field names)."""
    cex = dict(constexprs)
    meta = getattr(md, "tensordesc_meta", None)
    k = 0

    def value(path: tuple, param: str, ty, it):
        nonlocal k
        if isinstance(ty, tuple):
            v = next(it)
            if not isinstance(v, tuple):
                raise RuntimeError(f"{name}: tuple argument {param} passed as {v!r}")
            sub = iter(v)
            vals = [value((*path, j), f"{param}.{j}", t, sub) for j, t in enumerate(ty)]
            if next(sub, sub) is not sub:
                raise RuntimeError(f"{name}: tuple argument {param}: more values than "
                                   "its signature takes")  # fmt: skip
            return type(v)(*vals) if hasattr(type(v), "_fields") else tuple(vals)
        if ty == "constexpr":
            next(it)
            return cex[path]
        if ty.startswith("tensordesc"):
            desc_meta = meta[k] if meta else None
            k += 1
            if not expanded:
                v = next(it)
                if not isinstance(v, TensorDescriptor):
                    raise RuntimeError(f"{name}: descriptor {param} passed as {v!r}")
                return v
            if desc_meta is None:
                raise RuntimeError(
                    f"{name}: a decomposed descriptor ({param}) in a driver launch is "
                    "not modeled"
                )
            types = _expand_descriptor(name, ty, meta, desc_meta)
            leaves = [next(it) for _ in types]
            return _descriptor_of(name, param, ty, leaves, reads)
        if ty.startswith("*"):
            v = next(it)
            return v if isinstance(v, torch.Tensor) else _pointee(name, param, v, reads)
        return next(it)

    it = iter(args)
    out = {}
    try:
        for i, (param, ty) in enumerate(signature.items()):
            out[param] = value((i,), param, ty, it)
    except StopIteration:
        raise RuntimeError(
            f"{name}: fewer launch arguments than its signature takes"
        ) from None
    if next(it, it) is not it:
        raise RuntimeError(f"{name}: more launch arguments than its signature takes")
    return out


def _pointee(name: str, param: str, value, reads: HostReads) -> torch.Tensor:
    """The CUDA tensor a pointer argument passed as an address stands for: one whose
    data_ptr() host code read as that address. Several such tensors that differ in dtype,
    shape, strides or offset, a tensor that stands for host memory, or none (an address
    host code computed) are not modeled."""
    address = int(getattr(value, "value", value) or 0)
    found = (
        [t for t in reads.tensors_at(address) if gpu_free.on_device(t)]
        if address
        else []
    )
    if not found:
        raise RuntimeError(
            f"{name}: pointer argument {param} is {address:#x}, the data pointer of no CUDA "
            "tensor host code read: not modeled"
        )
    if (
        len(
            {
                (t.dtype, tuple(t.shape), tuple(t.stride()), t.storage_offset())
                for t in found
            }
        )
        > 1
    ):
        raise RuntimeError(
            f"{name}: pointer argument {param} ({address:#x}) is the data pointer of "
            "several different tensors: not modeled"
        )
    return found[-1]


_DESC_TYPE = re.compile(r"tensordesc<[^\[>]*\[([^\]]*)\]>$")


def _descriptor_of(name: str, param: str, ty: str, leaves: list, reads: HostReads):
    """The TensorDescriptor a descriptor's flat parameters [CUtensorMap, *shape, *strides]
    stand for: the CUtensorMap must be the driver stand-in's (HostTensorMap), its base the
    CUDA tensor host code read its address from, the block shape the descriptor type's.
    _check_driver_params checks that Triton's launcher encodes it into this CUtensorMap."""
    tmap, rest = leaves[0], leaves[1:]
    if not isinstance(tmap, HostTensorMap):
        raise RuntimeError(
            f"{name}: descriptor {param} is passed as {tmap!r}, not a CUtensorMap the "
            "dump's fill_tma_descriptor_tiled encoded: not modeled"
        )
    m = _DESC_TYPE.match(ty)
    if m is None:
        raise RuntimeError(f"{name}: descriptor type {ty} is not modeled")
    rank = len(rest) // 2
    base = _pointee(name, param, tmap.fill["address"], reads)
    try:
        return TensorDescriptor(
            base,
            [int(x) for x in rest[:rank]],
            [int(x) for x in rest[rank:]],
            [int(x) for x in m[1].split(",")],
            padding="nan" if tmap.fill["padding"] else "zero",
        )
    except (AssertionError, ValueError) as e:
        raise RuntimeError(f"{name}: descriptor {param}: {e}") from None


def _check_driver_params(launch: Launch, kernel, params) -> None:
    """The flat parameters a driver launch passes are the ones Triton's launcher builds
    for the arguments they stand for (_device_params; a CUtensorMap's fill arguments
    included), constexprs aside."""
    md = kernel.metadata
    ours = [p for p in _device_params(launch, md, math.prod(launch.grid)) if not p["name"].startswith("__")]  # fmt: skip
    theirs = []
    it = iter(params)
    for ty in launch.signature.values():
        n = len(_expand_descriptor(launch.kernel, ty, getattr(md, "tensordesc_meta", None), True)) if ty.startswith("tensordesc") else 1  # fmt: skip
        leaves = [next(it) for _ in range(n)]
        if ty != "constexpr":
            theirs += leaves
    for p, v in zip_longest(ours, theirs):
        got = v.fill if isinstance(v, HostTensorMap) else _plain(getattr(v, "value", v))
        if p is not None and p["kind"] == "ptr":
            got = (
                int(got.data_ptr())
                if hasattr(got, "data_ptr")
                else int(cast(Any, got) or 0)
            )
        if p is None or got != p["value"]:
            raise RuntimeError(
                f"{launch.kernel}: driver launch parameter {p and p['name']} is {got!r}, "
                f"Triton's launcher would pass {p and p['value']!r} for the arguments it "
                "stands for: not modeled"
            )


def _head(t: torch.Tensor, n: int) -> bytes:
    """The first bytes (at most n) of host memory from a tensor's data pointer, up to the
    end of its storage."""
    storage = t.untyped_storage()
    end = storage.data_ptr() + storage.nbytes()
    count = min(n, end - t.data_ptr()) if storage.nbytes() else 0
    return ctypes.string_at(t.data_ptr(), count) if count > 0 else b""


def _holds(rec: dict, nbytes: int) -> bool:
    """A tensor snapshot's storage holds nbytes from its data pointer."""
    lo, hi = rec.get("storage", (0, 0)) if rec["kind"] == "tensor" else (0, 0)
    return lo <= rec.get("data_ptr", -1) and rec["data_ptr"] + nbytes <= hi


class _Ptr(int):
    """A tensor argument reduced to its address: what the launcher reads of it."""

    def data_ptr(self) -> int:
        return int(self)


def _leaf_names(kernel: str, signature: dict, bound: dict) -> dict:
    """{path: name} of every leaf of the signature, in the launcher's order (Triton's
    find_paths_if, as get_kernel_argument_layout): a top-level argument is its own name, a
    tuple element `name.i` (`name.field` of a named tuple), as tuple._set_name names its
    TTGIR block arguments. A tensor descriptor is one leaf wherever it is (the launcher
    expands it in place, inside a tuple too: make_tensordesc_args, _device_params)."""
    out: dict = {}

    def walk(path: tuple, name: str, ty, value) -> None:
        if not isinstance(ty, tuple):
            out[path] = name
            return
        fields = getattr(type(value), "_fields", None)
        for i, sub in enumerate(ty):
            walk((*path, i), f"{name}.{fields[i] if fields else i}", sub, value[i])

    for i, ((name, ty), value) in enumerate(zip(signature.items(), bound.values())):
        walk((i,), name, ty, value)
    return out


def _at(root, path: tuple):
    """The element of nested tuples `root` at `path`."""
    for i in path:
        root = root[i]
    return root


def _leaf_values(leaf_names: dict, bound: dict) -> dict:
    """{leaf name: bound value} (_leaf_names)."""
    values = list(bound.values())
    return {name: _at(values, path) for path, name in leaf_names.items()}


def _flat_signature(signature: dict, leaf_names: dict) -> dict:
    """{leaf name: type} of a signature whose tuple arguments have nested types."""
    types = list(signature.values())
    return {name: _at(types, path) for path, name in leaf_names.items()}


def _flat_specialization(names: list, specialization, leaf_names: dict) -> dict:
    """{leaf name: [type, key]}: the binder's (type, key) of a tuple argument holds nested
    tuples of its leaves' types and keys."""
    out = {}
    for path, name in leaf_names.items():
        if path[0] >= len(specialization):
            continue
        ty, key = specialization[path[0]][:2]
        out[name] = [_plain(_at(ty, path[1:])), _plain(_at(key, path[1:]))]
    return out


def _detached(v):
    """A bound argument as the launcher reads it at the (skipped) launch, holding no tensor:
    keeping the tensors alive until the dump's compile would change which storage addresses
    later inputs get. A TensorDescriptor is copied because later pre_hooks mutate it."""
    if isinstance(v, torch.Tensor):
        return _Ptr(v.data_ptr())
    if isinstance(v, tuple):  # a tuple argument: its leaves detached
        leaves = [_detached(x) for x in v]
        return type(v)(*leaves) if hasattr(type(v), "_fields") else tuple(leaves)
    if isinstance(v, TensorDescriptor):
        v = copy.copy(v)
        v.base = _Ptr(v.base.data_ptr())
    return v


# Device parameter of a leaf type of Triton's expanded signature -> (kind, bytes, alignment),
# as the C launcher packs it (driver.c; scalars in their own type, i1 as a byte).
_SCALAR_BYTES = {
    "i1": 1, "u1": 1, "i8": 1, "u8": 1, "i16": 2, "u16": 2, "fp16": 2, "bf16": 2,
    "i32": 4, "u32": 4, "fp32": 4, "i64": 8, "u64": 8, "fp64": 8,
}  # fmt: skip
# ptx_params kind of each LaunchRecord kind.
_PTX_KIND = {"ptr": "ptr", "scalar": "scalar", "tensormap": "bytes"}


def _leaf(ty: str) -> tuple:
    if ty == "nvTmaDesc":
        return "tensormap", 128, 64  # CUtensorMap: 128 bytes, 64-byte aligned
    if ty.startswith("*"):
        return "ptr", 8, 8
    if ty not in _SCALAR_BYTES:
        raise RuntimeError(f"kernel parameter of type {ty}: not supported")
    return "scalar", _SCALAR_BYTES[ty], _SCALAR_BYTES[ty]


def launch_record(launch: Launch, kernel) -> dict:
    """The launch as CudaLauncher makes it, for the compiled `kernel`:
    {entry, grid, block, cluster, smem_dynamic, attrs, params}. Every parameter must agree
    with the PTX .entry (launch.ptx_params), block and cluster with its .reqntid and
    .reqnctapercluster."""
    md = kernel.metadata
    ptx = kernel.asm["ptx"]
    # CudaLauncher: ctas_per_cga (TLX) regroups the grid into clusters through the PTX's
    # .reqnctapercluster; num_ctas (Triton) multiplies grid x and sets the cluster attribute.
    ctas_per_cga = getattr(md, "ctas_per_cga", None)
    num_ctas = 1 if ctas_per_cga is not None else md.num_ctas
    reqn = _directive(ptx, "reqnctapercluster")
    cluster = [num_ctas, 1, 1] if num_ctas > 1 else reqn or [1, 1, 1]
    block = [32 * md.num_warps, 1, 1]
    for what, ours, ptx_value in (
        ("block", block, _directive(ptx, "reqntid")),
        ("cluster", cluster, reqn or cluster),
        ("ctas_per_cga", cluster, _dims3(ctas_per_cga) if ctas_per_cga else cluster),
    ):
        if ours != ptx_value:
            raise RuntimeError(
                f"{launch.kernel}: {what} {ours} disagrees with the PTX / metadata ({ptx_value})"
            )
    params = _device_params(launch, md, math.prod(launch.grid) * num_ctas)
    _check_params(launch.kernel, md.name, params, ptx_launch.ptx_params(ptx, md.name))
    for p in params:
        rec = launch.tensormaps.get(p["name"]) if p["kind"] == "ptr" else None
        if rec is not None:
            snap = launch.args[p["name"]]
            p["tensormap"] = {**rec, "at": snap["data_ptr"] - snap["storage"][0]}
    attrs = {
        "pdl": bool(md.launch_pdl),
        "cooperative": bool(md.launch_cooperative_grid),
        "preferred_cluster": _plain(getattr(md, "preferred_ctas_per_cga", None)),
    }
    if launch.func_attributes:
        attrs["func_attributes"] = launch.func_attributes
    return {
        "entry": md.name,
        "grid": [launch.grid[0] * num_ctas, *launch.grid[1:]],
        "block": block,
        "cluster": cluster,
        "smem_dynamic": md.shared,
        "attrs": attrs,
        "params": params,
    }


def _directive(ptx: str, name: str) -> list | None:
    """The values of a performance directive of the (single) .entry, padded to 3 dims."""
    m = re.search(rf"^\s*\.{name}\s+(\d+(?:\s*,\s*\d+)*)", ptx, re.M)
    if m is None:
        return None
    return _dims3(int(x) for x in m.group(1).split(","))


def _dims3(dims) -> list:
    dims = list(dims)
    return dims + [1] * (3 - len(dims))


def _expand_descriptor(kernel: str, ty: str, meta, desc_meta) -> list:
    """The launcher's parameter types of one descriptor argument. CudaLauncher passes
    every descriptor of a kernel with `tensordesc_meta` as a CUtensorMap, else
    decomposed; older Triton decided per descriptor."""
    # Newer Triton takes one descriptor ABI per kernel as a `TensorDescABI` enum.
    abi_enum = getattr(nvidia_driver, "TensorDescABI", None)
    if abi_enum is None:
        return expand_signature([ty], [desc_meta] if meta else None)
    if meta and desc_meta is None:
        raise RuntimeError(
            f"{kernel}: a descriptor without tensordesc_meta in a kernel whose other "
            "descriptors have it: not supported"
        )
    abi = abi_enum.CUDA_TMA if meta else abi_enum.DECOMPOSED
    return expand_signature([ty], abi)


def _device_params(launch: Launch, md, programs: int) -> list:
    """The flat device parameter list: [{name, type, kind, size, align, value}]."""
    if getattr(md, "auto_tma_recipes", None):
        raise RuntimeError(
            f"{launch.kernel}: compiler-synthesized TMA descriptors (auto_tma_recipes) "
            "are not supported"
        )
    signature = launch.compile_args[0]
    meta = getattr(md, "tensordesc_meta", None)
    wrapped: list = []
    with gpu_free.recorded_tma_fills():
        wrap_handle_tensordesc(lambda *a: wrapped.extend(a[-1]), signature, meta)(
            launch.values
        )
    # The launcher's values: a tuple argument is one value holding its leaves' values, a
    # descriptor's expansion spliced in where it stands (inside a tuple too), a constexpr
    # one value (a tuple of them too).
    leaves = _leaf_names(launch.kernel, signature, dict(zip(signature, launch.values)))
    params = []
    k = 0  # tensor descriptors so far, depth first (tensordesc_meta's order)

    def emit(path: tuple, ty, values) -> None:
        nonlocal k
        if isinstance(ty, tuple):
            sub = iter(next(values))
            for j, t in enumerate(ty):
                emit((*path, j), t, sub)
            if next(sub, sub) is not sub:
                raise RuntimeError(f"{launch.kernel}: more launcher values in tuple "
                                   f"argument {leaves.get((*path, 0), path)} than its leaves")  # fmt: skip
            return
        name = leaves[path]
        if str(ty).startswith("tensordesc"):
            desc_meta = meta[k] if meta else None
            types = _expand_descriptor(launch.kernel, ty, meta, desc_meta)
            k += 1
            rank = (len(types) - 1) // 2
            names = (
                [name]
                + [f"{name}.shape.{i}" for i in range(rank)]
                + [f"{name}.stride.{i}" for i in range(rank)]
                if desc_meta is not None
                else [f"{name}.{j}" for j in range(len(types))]  # decomposed (no TMA)
            )
        else:
            types, names = [ty], [name]
        for leaf, leaf_ty in zip(names, types):
            value = next(values, values)
            if value is values:
                raise RuntimeError(
                    f"{launch.kernel}: fewer launcher arguments than signature leaves"
                )
            if leaf_ty == "constexpr":
                continue
            params.append(_param(leaf, leaf_ty, value))

    values = iter(wrapped)
    for i, ty in enumerate(signature.values()):
        emit((i,), ty, values)
    if next(values, values) is not values:
        raise RuntimeError(
            f"{launch.kernel}: more launcher arguments than signature leaves"
        )
    # CudaLauncher.allocate_scratch: a fresh buffer of size x programs (no host address),
    # NULL when the size is 0.
    for name, size, align in (
        ("__global_scratch", md.global_scratch_size, md.global_scratch_align),
        ("__profile_scratch", md.profile_scratch_size, md.profile_scratch_align),
    ):
        p: dict = {"name": name, "type": "*i8", "kind": "ptr", "size": 8, "align": 8}
        if size:
            p.update(value=None, scratch={"bytes": programs * size, "align": align})
        else:
            p.update(value=0)
        params.append(p)
    return params


def _param(leaf: str, leaf_ty: str, value) -> dict:
    """One device parameter of _device_params."""
    kind, size, align = _leaf(leaf_ty)
    if kind == "ptr":  # a tensor (_Ptr) or a decomposed descriptor's base
        value = 0 if value is None else int(value.data_ptr())
    elif kind == "scalar":
        value = _plain(value)
    return {
        "name": leaf,
        "type": leaf_ty,
        "kind": kind,
        "size": size,
        "align": align,
        "value": value,  # a tensormap: the _tiled_fill record
    }


def _check_params(kernel: str, entry: str, params: list, entry_params: list) -> None:
    """Every parameter has the PTX parameter's kind, size and alignment (the launcher packs
    exactly this list); the PTX declaration is added to each."""
    ours = [(_PTX_KIND[p["kind"]], p["size"], p["align"]) for p in params]
    theirs = [(d["kind"], d["size"], d["align"]) for d in entry_params]
    if ours != theirs:
        rows = "\n".join(
            f"  {i}: {p['name'] if p else '-'} {o or '-'} | {d['decl'] if d else '-'}"
            for i, (p, o, d) in enumerate(zip_longest(params, ours, entry_params))
        )
        raise RuntimeError(
            f"{kernel}: the launcher's device parameters (name (kind, size, align)) do not "
            f"match .entry {entry} of the PTX:\n{rows}"
        )
    params[:] = [
        {"i": i, **p, "decl": d["decl"]}
        for i, (p, d) in enumerate(zip(params, entry_params))
    ]


def _ints(rec: dict) -> list:
    """The values of a snapshot that may be byte addresses: an integer scalar, the recorded
    contents of an int64 tensor."""
    if rec["kind"] == "scalar":
        v = rec["value"]
        return [v] if isinstance(v, int) and not isinstance(v, bool) else []
    return (
        rec.get("values", [])
        if rec["kind"] == "tensor" and rec["dtype"] == "int64"
        else []
    )


def _plain(v):
    """JSON-friendly constexpr / option value (tl.constexpr and dtypes become plain)."""
    v = getattr(v, "value", v)
    if v is None or isinstance(v, (bool, int, float, str)):
        return v
    if isinstance(v, (list, tuple)):
        return [_plain(x) for x in v]
    return str(v)


def _snapshot(v) -> dict:
    if isinstance(v, TensorDescriptor):
        return {
            "kind": "desc",
            "dtype": str(v.base.dtype).removeprefix("torch."),
            "elem_bytes": v.base.element_size(),
            "shape": [int(x) for x in v.shape],
            "strides": [int(x) for x in v.strides],
            "block_shape": [int(x) for x in v.block_shape],
            "padding": v.padding,
            "base": _tensor(v.base),
        }
    if isinstance(v, torch.Tensor):
        return _tensor(v)
    return {"kind": "scalar", "value": _plain(v)}


def _tensor(t: torch.Tensor) -> dict:
    base = t.untyped_storage().data_ptr()
    if base % 16:
        raise RuntimeError(
            f"tensor storage at {base:#x} is not 16-byte aligned (CUDA allocations are), "
            "so the CPU specialization (tt.divisibility) could differ from the GPU's"
        )
    rec = {
        "kind": "tensor",
        "dtype": str(t.dtype).removeprefix("torch."),
        "elem_bytes": t.element_size(),
        "shape": list(t.shape),
        "strides": list(t.stride()),
        "storage_offset": t.storage_offset(),
        "storage": [
            base,
            base + t.untyped_storage().nbytes(),
        ],  # byte range of the storage
        "data_ptr": t.data_ptr(),
    }
    if not t.dtype.is_floating_point and t.numel() <= MAX_RECORDED_INTS:
        rec["values"] = t.reshape(-1).tolist()
    return rec
