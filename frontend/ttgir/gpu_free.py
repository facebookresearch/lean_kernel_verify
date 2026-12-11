# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Run real Triton host code on a CPU-only machine.

Everything this module changes is part of the trust base and is listed, with its
justification, in references/frontend_ttgir.md ("What dump runs, and what it
monkeypatches"). Only device *queries* and device *placement* are replaced, and, while
capture.launch_record runs, the driver's TMA descriptor fill (recorded_tma_fills); no
host computation (tile tables, grids, flags, descriptor shapes) is touched. Launches are
intercepted separately (capture.py).
"""

import contextlib
from types import SimpleNamespace
from typing import Any, cast

import torch
from torch.overrides import TorchFunctionMode
from triton import knobs
from triton.backends.compiler import GPUTarget
from triton.backends.driver import DriverBase
from triton.runtime import driver as triton_driver

# Analyzed targets (32-thread warps): B200 (sm_100) and GB300 (sm_103).
TARGETS = {"sm_100": GPUTarget("cuda", 100, 32), "sm_103": GPUTarget("cuda", 103, 32)}
# CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN, the same on both targets (Triton's
# offline table in third_party/nvidia/backend/compiler.py).
MAX_SHARED_MEM = 232448


class CpuOnlyCudaDriver:
    """Stand-in for triton's CudaDriver: answers device/stream/target queries only.

    Any other attribute access raises AttributeError, so host code that needs more of
    the driver fails loudly instead of being silently faked.
    """

    def __init__(self, num_sms: int, target: GPUTarget):
        self.utils = SimpleNamespace(get_device_properties=self._props)
        self._num_sms = num_sms
        self._target = target

    def _props(self, device):
        return {"multiprocessor_count": self._num_sms, "max_shared_mem": MAX_SHARED_MEM}

    def get_current_target(self):
        return self._target

    def get_current_device(self):
        return 0

    def get_current_stream(self, device=None):
        return 0

    def get_active_torch_device(self):
        return torch.device("cpu")


@contextlib.contextmanager
def recorded_tma_fills():
    """While active, the stand-in's `utils.fill_tma_descriptor_tiled` (Triton's launcher calls
    it to encode a host TensorDescriptor's CUtensorMap) returns its arguments instead of a
    CUtensorMap: capture.launch_record computes the device parameters with Triton's own
    launcher code but encodes nothing. During a host call, host code calling it gets a
    stand-in CUtensorMap holding the same record (capture.HostTensorMap); outside both it
    fails (AttributeError), as does every other descriptor fill (im2col, legacy 1-D/2-D)."""
    utils = triton_driver.active.utils
    saved = getattr(utils, "fill_tma_descriptor_tiled", None)
    utils.fill_tma_descriptor_tiled = tiled_fill
    try:
        yield
    finally:
        if saved is None:
            del utils.fill_tma_descriptor_tiled
        else:
            utils.fill_tma_descriptor_tiled = saved


def tiled_fill(address, swizzle, elem_size, host_dtype, box, shape, strides, padding):
    """The arguments of make_tensordesc_arg's fill_tma_descriptor_tiled call (shape, strides
    and box outermost first, in elements; host_dtype is the CUtensorMapDataType)."""
    return {
        "address": int(address),
        "host_dtype": int(host_dtype),
        "elem_size": int(elem_size),
        "shape": [int(x) for x in shape],
        "strides": [int(x) for x in strides],
        "box": [int(x) for x in box],
        "swizzle": int(swizzle),
        "padding": int(padding),
    }


# Where a placement query of a tensor that stands for a CUDA tensor is answered (CudaOnCpu).
DEVICE0 = torch.device("cuda", 0)
# Its attribute on such a tensor (mark_on_device).
_ON_DEVICE = "_lkv_on_device"
# Moves to the host: what they return stands for a host tensor.
_TO_HOST = (torch.Tensor.cpu, torch.Tensor.numpy, torch.Tensor.tolist)


def _placement_queries() -> dict:
    """The placement queries of a tensor CudaOnCpu answers for one that stands for a CUDA
    tensor, by the function TorchFunctionMode receives (a property getter's `__get__`):
    the query's answer on CUDA device 0."""
    # (torch's stubs declare is_cuda and is_cpu as plain bools: at runtime they are
    # getset descriptors of the tensor class)
    return {
        cast(Any, torch.Tensor.is_cuda).__get__: True,
        cast(Any, torch.Tensor.is_cpu).__get__: False,
        torch.Tensor.device.__get__: DEVICE0,
        torch.Tensor.get_device: 0,
    }


_QUERIES = _placement_queries()


def mark_on_device(t: torch.Tensor) -> torch.Tensor:
    """Make `t` stand for a tensor on CUDA device 0: while CudaOnCpu is active, its
    placement queries answer cuda:0 (case_args: the case's tensor arguments)."""
    setattr(t, _ON_DEVICE, True)
    return t


def on_device(x) -> bool:
    return isinstance(x, torch.Tensor) and getattr(x, _ON_DEVICE, False)


def _tensors(x) -> list:
    if isinstance(x, torch.Tensor):
        return [x]
    if isinstance(x, (list, tuple)):
        return [t for v in x for t in _tensors(v)]
    if isinstance(x, dict):
        return [t for v in x.values() for t in _tensors(v)]
    return []


class CudaOnCpu(TorchFunctionMode):
    """Serve every CUDA placement request on CPU; make pin_memory a no-op; answer the
    placement queries of tensors that stand for CUDA tensors as CUDA device 0 would.

    Values are unchanged: only the `device` of created/moved tensors differs, and what
    host code reads of a placement. A tensor stands for a CUDA tensor (mark_on_device) if
    it is one of the case's tensor arguments (case_args, unless the case places it on the
    host), if a CUDA placement request created or moved it here, or if a torch call made
    it from one without a placement request (a view, an op's result, an `*_like` tensor):
    torch puts an op's result on its inputs' device. `.cpu()` (and `.to` a host device) of
    one, and a `.cuda()` or `.to` CUDA of a host tensor, return a new view of the same
    storage with the other placement (on the GPU a copy; the alias is HostReads' to
    check, as when the move returned its input). `torch.device("cuda")` is a CUDA device,
    as on the GPU: a placement request made with it is rewritten where it is made. Torch's
    own code inside a call sees the tensors as they are (the mode is not active there).
    """

    def __torch_function__(self, func, types, args=(), kwargs=None):
        kwargs = dict(kwargs or {})
        answer = _query_answer(func, args)
        if answer is not _NO_ANSWER:
            return answer
        if (
            func is torch.device
        ):  # a device value: placement requests made with it are rewritten
            return func(*args, **kwargs)
        if func is torch.Tensor.pin_memory:
            return args[0]
        if func is torch.Tensor.cuda:
            return _moved(args[0], True)
        to_cuda, to_host, args, kwargs = _served_on_cpu(func, args, kwargs)
        inputs = _tensors((args, kwargs))
        result = func(*args, **kwargs)
        return _placed(func, result, inputs, to_cuda, to_host)


_NO_ANSWER = object()


def _query_answer(func, args):
    """The answer of a placement query of a tensor that stands for a CUDA tensor, else
    _NO_ANSWER."""
    try:
        answer = _QUERIES.get(func, _NO_ANSWER)
    except TypeError:  # an unhashable callable
        return _NO_ANSWER
    return answer if args and on_device(args[0]) else _NO_ANSWER


def _served_on_cpu(func, args: tuple, kwargs: dict):
    """A call's placement request (a `device` keyword, or a device argument of `Tensor.to`)
    served on the CPU: (to CUDA?, to the host?, args, kwargs) with every CUDA device
    replaced by cpu and `pin_memory=` dropped."""
    explicit = kwargs.get("device")
    to_cuda = explicit is not None and _is_cuda(explicit, index=True)
    to_host = explicit is not None and not to_cuda
    if to_cuda:
        kwargs["device"] = "cpu"
    kwargs.pop("pin_memory", None)
    moves = func is torch.Tensor.to
    for a in args[1:] if moves else ():
        if _is_cuda(a, index=True):
            to_cuda = True
        elif isinstance(a, (str, torch.device)):
            to_host = True
    args = tuple(
        "cpu" if _is_cuda(a, index=moves and i > 0) else a for i, a in enumerate(args)
    )
    return to_cuda, to_host, args, kwargs


def _placed(func, result, inputs: list, to_cuda: bool, to_host: bool):
    """`result` with the placement the call gives it on the GPU: a move to the host or to
    CUDA that returned its input becomes a new view with the other placement; what a CUDA
    request made, or a call without a placement request made from a tensor that stands for
    a CUDA tensor, stands for a CUDA tensor (inputs the call returned keep theirs)."""
    returned_input = any(result is t for t in inputs)
    if func in _TO_HOST or (to_host and func is torch.Tensor.to):
        return _moved(result, False) if returned_input else result
    if to_cuda and func is torch.Tensor.to and returned_input:
        return _moved(result, True)
    if to_cuda or (not to_host and any(map(on_device, inputs))):
        for t in _tensors(result):
            if not any(t is i for i in inputs):
                mark_on_device(t)
    return result


def _moved(t, cuda: bool):
    """A move of `t` that returned its input: on the GPU a new tensor with the other
    placement; here a new view of the same storage with that placement."""
    if on_device(t) == cuda:
        return t
    moved = t.view_as(t)
    if cuda:
        mark_on_device(moved)
    return moved


def _is_cuda(x, index: bool = False) -> bool:
    """Whether a placement request names a CUDA device: a CUDA torch.device, "cuda[:i]",
    or, where `index` (a `device=` keyword, a device argument of Tensor.to), a device index
    (torch reads `device=0` as the current accelerator's device 0)."""
    if isinstance(x, torch.device):
        return x.type == "cuda"
    if index and isinstance(x, int) and not isinstance(x, bool):
        return True
    return isinstance(x, str) and x.split(":")[0] == "cuda"


class DefaultStream:
    """Stand-in for what `torch.cuda.current_stream()` returns: device 0's default stream,
    the stream every launch of the CPU run is reported on (CpuOnlyCudaDriver). Host code
    reads its handle `cuda_stream` (e.g. to key per-stream buffers); any other attribute
    (synchronize, events, priorities, ...) raises AttributeError, so host code that needs
    more of the stream fails loudly instead of being silently faked."""

    cuda_stream = 0

    def wait_stream(self, other) -> None:
        """Ordering against a side stream (SideStream) is a no-op:
        the CPU run reports every launch on this stream, in host program order."""

    def synchronize(self) -> None:
        """A no-op. The CPU run skips every launch, so there is
        nothing to wait for; a host read of data a skipped launch writes is the dump's
        stale-data check's business (host_reads), with or without this wait."""

    def __getattr__(self, name):
        raise AttributeError(
            f"the CPU-only stand-in of torch.cuda.current_stream() has only `cuda_stream`, "
            f"`wait_stream` and `synchronize`, not {name!r}"
        )


DEFAULT_STREAM = DefaultStream()


class SideStream:
    """torch.cuda.Stream on the CPU host. Host code that runs some
    launches on a side stream (e.g. a high-priority stream for a serial scan) and orders the
    streams with wait_stream gets a stand-in whose launches are reported, like every launch of
    the CPU run, on device 0's default stream in host program order (the order of the stream
    waits the host code issues): each launch is analyzed on its own, and data written by an
    earlier skipped launch counts as stale for every later launch whatever its stream. Only
    the handle, wait_stream and the context use (torch.cuda.stream) exist; any other
    attribute raises."""

    cuda_stream = 0

    def __init__(self, device=None, priority=0, **_kwargs):
        if device is not None and not _device0(device):
            raise RuntimeError(
                f"torch.cuda.Stream(device={device!r}): the CPU-only host has CUDA device 0 only"
            )

    def wait_stream(self, other) -> None:
        pass

    def __getattr__(self, name):
        raise AttributeError(
            f"the CPU-only stand-in of torch.cuda.Stream has only `cuda_stream` and "
            f"`wait_stream`, not {name!r}"
        )


class StreamContext:
    """torch.cuda.stream(s) on the CPU host for a stand-in stream
    (SideStream, DefaultStream) or None: nothing changes (SideStream)."""

    def __init__(self, stream):
        if stream is not None and not isinstance(stream, (SideStream, DefaultStream)):
            raise RuntimeError(
                f"torch.cuda.stream({stream!r}): not a CPU-run stand-in stream"
            )

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def _device0(device) -> bool:
    """`device` names CUDA device 0, the stand-ins' only device. A `cpu` device stands for
    it: CudaOnCpu placed that device's tensors on the CPU."""
    dev = torch.device(device) if isinstance(device, str) else device
    if isinstance(dev, torch.device):
        return dev.type == "cpu" or (dev.type == "cuda" and dev.index in (None, 0))
    return dev is None or (type(dev) is int and dev == 0)


def current_stream(device=None) -> DefaultStream:
    """torch.cuda.current_stream on the CPU host: device 0 has no stream but its default
    one. Any other device raises, as on a one-GPU host."""
    if not _device0(device):
        raise RuntimeError(
            f"torch.cuda.current_stream({device!r}): the CPU-only host has CUDA device 0 only"
        )
    return DEFAULT_STREAM


class CudaDevice:
    """torch.cuda.device on the CPU host: a context that makes device 0 current, which it
    already is (device_count 1, current_device 0), so entering and leaving change nothing.
    -1 is torch's "no device" (no change either). Any other device raises, as on a
    one-GPU host."""

    def __init__(self, device):
        if device != -1 and not _device0(device):
            raise RuntimeError(
                f"torch.cuda.device({device!r}): the CPU-only host has CUDA device 0 only"
            )

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def install(num_sms: int, target: str) -> CudaOnCpu:
    """Install the device-query shims for `target` (a TARGETS key); returns the placement
    mode (use as a context).

    Call before importing kernel modules: `@triton.jit` reads the C-cache knob at
    decoration time, and the C launch fast path would bypass JITFunction.run. Every
    compile runs (always_compile): Triton's cache is keyed by source content, not path,
    so a hit would return TTGIR whose locs name another export of the same file.
    """
    gpu = TARGETS[target]
    # The stand-in implements only the queries host code makes, deliberately not the rest
    # of DriverBase (see CpuOnlyCudaDriver), so it is not a DriverBase subclass.
    triton_driver.set_active(cast(DriverBase, CpuOnlyCudaDriver(num_sms, gpu)))
    knobs.nvidia.enable_c_cache = False
    knobs.compilation.always_compile = True
    major, minor = divmod(
        int(gpu.arch), 10
    )  # TARGETS are CUDA targets: an integer arch
    props = SimpleNamespace(
        multi_processor_count=num_sms,
        major=major,
        minor=minor,
        name=f"cpu-only {target} stand-in",
        shared_memory_per_block_optin=MAX_SHARED_MEM,
    )
    torch.cuda.is_available = lambda: True
    torch.cuda.device_count = lambda: 1
    torch.cuda.current_device = lambda: 0
    torch.cuda.get_device_capability = lambda device=None: (props.major, props.minor)
    torch.cuda.get_device_properties = lambda device=None: props
    # Stand-ins with only the parts host code may use (see the classes), not torch's types.
    torch.cuda.current_stream = cast(Any, current_stream)
    torch.cuda.device = cast(Any, CudaDevice)
    torch.cuda.Stream = cast(Any, SideStream)  # side streams (SideStream)
    torch.cuda.stream = cast(Any, StreamContext)
    # The CPU run captures no CUDA graph (eager launches only).
    torch.cuda.is_current_stream_capturing = lambda: False
    return CudaOnCpu()
