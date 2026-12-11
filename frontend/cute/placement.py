# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""CUDA placement on the CPU host for the CuTe DSL dump (P14).

A copy of the TLX/Triton dump's placement mode (frontend/ttgir/gpu_free.py: CudaOnCpu and
its helpers, which import only torch), so that the CuTe dump answers the placement queries
of the case's tensors (`device`, `get_device`, `is_cpu`; `is_cuda` stays P3) as CUDA device
0 and serves every CUDA placement request (`device="cuda"`, `.cuda()`, `.to("cuda")`) on
the CPU, exactly as the TLX/Triton dump does: host validation such as
`x.device.type == "cuda"` sees CUDA tensors. Values are unchanged. The module is a
verbatim copy of the gpu_free definitions it names.
"""

from typing import Any, cast

import torch
from torch.overrides import TorchFunctionMode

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


# A builder's tensor that stands for a host tensor (e.g. a
# CPU copy of offsets that the host checks with `is_cpu`, as a TLX case arg's "device":
# "cpu"): the builder sets this attribute to True and mark_tensors leaves it on the host.
HOST = "_lkv_host"


def mark_tensors(x) -> None:
    """Mark every tensor leaf of `x` (the builder's args and kwargs) as standing for a
    tensor on CUDA device 0, as the TLX/Triton dump marks a case's tensor arguments; a
    tensor the builder marked HOST stays a host tensor."""
    for t in _tensors(x):
        if not getattr(t, HOST, False):
            mark_on_device(t)
