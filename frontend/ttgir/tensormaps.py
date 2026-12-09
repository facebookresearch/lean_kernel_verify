# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Tensormaps the host encodes with the CUDA driver API, on the CPU host
(references/frontend_ttgir.md, patches 15 and 16).

Host code may encode a CUtensorMap itself (`ctypes.CDLL("libcuda.so.1")
.cuTensorMapEncodeTiled`), copy its 128 bytes to device memory with a small kernel and pass
a pointer to that copy to the kernel it analyzes, which reads it as a TMA descriptor
(`tl._experimental_reinterpret_tensor_descriptor`). On the CPU host:

* `TensorMaps.encode` is the libcuda stand-in's cuTensorMapEncodeTiled (capture._Libcuda).
  It checks its arguments against the requirements cuda.h documents for the function and
  raises on any argument outside them (what the driver answers to those is not modeled),
  records the encoding as a record with the fields of frontend/ptx/launch.py `decode`
  (plus the host storage its global address lies in, the calling source line and the
  enums' names) and writes, where the driver writes the CUtensorMap, a 128-byte blob that
  names the record (`MAGIC`, its index, a digest of it).
* `copy_kernel` recognizes a compiled kernel whose TTGIR is exactly a 1-D copy of N
  elements from one pointer parameter to the other. capture.py runs a launch of such a
  kernel on the CPU (`copy_bytes`) when the bytes it copies are exactly a recorded blob
  that no launch may have written: its destination then holds what the GPU's holds after
  the copy, and the launch writes no stale data (dump.py).
* `TensorMaps.find` names the record whose blob a pointer argument of a launch points to,
  read at the launch (capture._launch), with the storage of its global address resolved
  then (`at_launch`); its LaunchRecord parameter carries the record (`tensormap`), which
  the PTX translation reads as the descriptor of a TMA instruction whose tensormap
  address is that pointer (frontend/ptx/tma.py).
"""

import ctypes
import hashlib
import json
from collections.abc import Callable

from . import mlir_text

# The blob's first 16 bytes; no CUtensorMap starts with them (w0's low 4 bits are 0 in
# every tiled encoding, frontend/ptx/launch.py).
MAGIC = b"LKV tensormap\x00\x01\x0f"
BLOB_BYTES = 128
CUDA_SUCCESS = 0

# CUtensorMapDataType (cuda.h) -> (name, element bits).
HOST_DTYPES = {
    0: ("UINT8", 8), 1: ("UINT16", 16), 2: ("UINT32", 32), 3: ("INT32", 32),
    4: ("UINT64", 64), 5: ("INT64", 64), 6: ("FLOAT16", 16), 7: ("FLOAT32", 32),
    8: ("FLOAT64", 64), 9: ("BFLOAT16", 16), 10: ("FLOAT32_FTZ", 32), 11: ("TFLOAT32", 32),
    12: ("TFLOAT32_FTZ", 32), 13: ("16U4_ALIGN8B", 4), 14: ("16U4_ALIGN16B", 4),
    15: ("16U6_ALIGN16B", 6),
}  # fmt: skip
_FLOATS = frozenset(range(6, 13))  # FLOAT16 .. TFLOAT32_FTZ
_PACKED_16B = frozenset({14, 15})  # the 16-byte-aligned packed formats
# Enum names (cuda.h CUtensorMapInterleave, CUtensorMapSwizzle, CUtensorMapL2promotion,
# CUtensorMapFloatOOBfill), and the span of each swizzle in bytes.
INTERLEAVE = ("NONE", "16B", "32B")
SWIZZLE = ("NONE", "32B", "64B", "128B", "128B_ATOM_32B", "128B_ATOM_32B_FLIP_8B",
           "128B_ATOM_64B")  # fmt: skip
_SPAN = (0, 32, 64, 128, 128, 128, 128)
L2_PROMOTION = ("NONE", "64B", "128B", "256B")
OOB_FILL = ("NONE", "NAN_REQUEST_ZERO_FMA")


class EncodeError(RuntimeError):
    """cuTensorMapEncodeTiled called with arguments the CPU-only stand-in does not model."""


class TensorMaps:
    """The tensormaps the host encodes during a dump (one for the run, as
    capture.Functions: host code keeps them in module-level caches across inputs).
    `storage(address, live=False)` names the host storage [lo, hi) an address lies in, or
    None (`live`: only one a live tensor holds: HostReads.storage); `where()` the calling
    source line."""

    def __init__(self, storage: Callable, where: Callable):
        self.records: list = []
        self.storage, self.where = storage, where

    def encode(self, *args) -> int:
        """CUresult cuTensorMapEncodeTiled(CUtensorMap *tensorMap, CUtensorMapDataType
        tensorDataType, cuuint32_t tensorRank, void *globalAddress, const cuuint64_t
        *globalDim, const cuuint64_t *globalStrides, const cuuint32_t *boxDim, const
        cuuint32_t *elementStrides, CUtensorMapInterleave interleave, CUtensorMapSwizzle
        swizzle, CUtensorMapL2promotion l2Promotion, CUtensorMapFloatOOBfill oobFill)."""
        if len(args) != 12:
            raise EncodeError(
                f"cuTensorMapEncodeTiled takes 12 arguments, got {len(args)}"
            )
        out = _address(args[0], "tensorMap")
        code, rank = _int(args[1], "tensorDataType"), _int(args[2], "tensorRank")
        if not 1 <= rank <= 5:
            raise EncodeError(
                f"cuTensorMapEncodeTiled: tensorRank {rank} (cuda.h: 1 to 5)"
            )
        dims = _array(args[4], rank, "globalDim")
        strides = _array(args[5], rank - 1, "globalStrides")
        box = _array(args[6], rank, "boxDim")
        estrides = _array(args[7], rank, "elementStrides")
        modes = [_int(a, n) for a, n in zip(args[8:], ("interleave", "swizzle", "l2Promotion", "oobFill"))]  # fmt: skip
        address = _address(args[3], "globalAddress")
        wide = code in _PACKED_16B or modes[0] == 2  # (32-byte units: interleave 32B)
        problems = _layout_problems(
            out, code, address, dims, strides, box, estrides, wide
        )
        problems += _mode_problems(code, rank, box, *modes)
        if problems:
            raise EncodeError("cuTensorMapEncodeTiled arguments outside the requirements "
                              "cuda.h documents: " + "; ".join(problems))  # fmt: skip
        rec = self._record(code, rank, address, dims, strides, box, estrides, modes)
        ctypes.memmove(out, blob(rec), BLOB_BYTES)
        return CUDA_SUCCESS

    def _record(self, code, rank, address, dims, strides, box, estrides, modes) -> dict:
        interleave, swizzle, l2, oob = modes
        name, bits = HOST_DTYPES[code]
        rec = {
            "index": len(self.records),
            "loc": self.where(),
            "dtype": name,
            "elem_bits": bits,
            "tf32": code in (11, 12),
            "rank": rank,
            "address": address,
            "dims": dims,
            "strides_bytes": strides,
            "box": box,
            "estrides": estrides,
            "interleave": INTERLEAVE[interleave],
            "swizzle": SWIZZLE[swizzle],
            "l2": L2_PROMOTION[l2],
            "oob_fill": OOB_FILL[oob],
            "storage": self.storage(address),
        }
        self.records.append(rec)
        return rec

    def at_launch(self, rec: dict) -> dict:
        """Record `rec` as a launch passes it: its global address's storage resolved now
        (`storage(address, live=True)`: the storage some live tensor holds at the launch,
        else None, which to_kir refuses), not when the host encoded it (a tensormap kept
        across calls may outlive its tensor)."""
        return {**rec, "storage": self.storage(rec["address"], live=True)}

    def find(self, raw: bytes) -> dict | None:
        """The record whose blob `raw` (the first bytes a pointer points to) starts with,
        or None if `raw` does not start with MAGIC. Bytes that start with MAGIC but are no
        recorded blob raise: host code changed a blob, so what the kernel reads is not
        known."""
        if raw[: len(MAGIC)] != MAGIC:
            return None
        k = int.from_bytes(raw[len(MAGIC) : len(MAGIC) + 8], "little")
        if len(raw) >= BLOB_BYTES and k < len(self.records):
            if raw[:BLOB_BYTES] == blob(self.records[k]):
                return self.records[k]
        raise EncodeError(
            "a launch argument holds bytes that start like a recorded tensormap but are "
            "none (host code changed the cuTensorMapEncodeTiled stand-in's output)"
        )


def blob(rec: dict) -> bytes:
    """The 128 bytes the stand-in writes for record `rec`: MAGIC, its index (8 bytes,
    little-endian), the sha256 of its JSON, zeros."""
    digest = hashlib.sha256(json.dumps(rec, sort_keys=True).encode()).digest()
    head = MAGIC + rec["index"].to_bytes(8, "little") + digest
    return head + bytes(BLOB_BYTES - len(head))


def _int(x, what: str) -> int:
    """The value of an integer argument: a Python int or a ctypes integer."""
    v = getattr(x, "value", x)
    if isinstance(v, bool) or not isinstance(v, int):
        raise EncodeError(f"cuTensorMapEncodeTiled {what}: {x!r} is not an integer")
    return v


def _address(x, what: str) -> int:
    """The address a pointer argument passes: an int, a ctypes.c_void_p, a ctypes pointer,
    or a ctypes array or structure (passed by reference)."""
    if isinstance(x, ctypes.Array | ctypes.Structure):
        return ctypes.addressof(x)
    if isinstance(x, ctypes._Pointer):
        return ctypes.cast(x, ctypes.c_void_p).value or 0
    v = getattr(x, "value", x)
    if v is None:
        return 0
    if isinstance(v, bool) or not isinstance(v, int):
        raise EncodeError(f"cuTensorMapEncodeTiled {what}: {x!r} is not a pointer")
    return v


def _array(x, n: int, what: str) -> list:
    """The first n elements of an array argument: a ctypes array or pointer of integers
    (a list or tuple too)."""
    if isinstance(x, ctypes.Array | list | tuple):
        if len(x) < n:
            raise EncodeError(
                f"cuTensorMapEncodeTiled {what}: {len(x)} elements, need {n}"
            )
        return [_int(x[k], what) for k in range(n)]
    if isinstance(x, ctypes._Pointer):
        return [_int(x[k], what) for k in range(n)]
    raise EncodeError(f"cuTensorMapEncodeTiled {what}: {x!r} is not an array")


def _layout_problems(out, code, address, dims, strides, box, estrides, wide) -> list:
    """The documented requirements on the tensormap address, data type, global address,
    extents, strides, box and element strides that the arguments break (cuda.h,
    cuTensorMapEncodeTiled; the other interleave-dependent ones in _mode_problems).
    `wide`: the global address and strides in 32-byte units (interleave 32B or a packed
    16-byte data type), else 16."""
    bad = []
    if out % 64:
        bad.append(f"tensorMap {out:#x} is not 64-byte aligned")
    if code not in HOST_DTYPES:
        return bad + [f"tensorDataType {code} is no CUtensorMapDataType"]
    unit = 32 if wide else 16
    if address % unit:
        bad.append(f"globalAddress {address:#x} is not {unit}-byte aligned")
    if any(not 1 <= d <= 1 << 32 for d in dims):
        bad.append(f"globalDim {dims}: each must be in [1, 2^32]")
    if code in _PACKED_16B and dims[0] % 128 or code == 13 and dims[0] % 2:
        bad.append(f"globalDim[0] {dims[0]} for {HOST_DTYPES[code][0]}")
    if any(s % unit or s >= 1 << 40 for s in strides):
        bad.append(f"globalStrides {strides}: each a multiple of {unit} below 2^40")
    if any(not 1 <= b <= 256 for b in box):
        bad.append(f"boxDim {box}: each must be in [1, 256]")
    if code in _PACKED_16B and box[0] != 128:
        bad.append(f"boxDim[0] {box[0]} for {HOST_DTYPES[code][0]} (must be 128)")
    if any(not 1 <= e <= 8 for e in estrides):
        bad.append(f"elementStrides {estrides}: each must be in [1, 8]")
    return bad


def _mode_problems(code, rank, box, interleave, swizzle, l2, oob) -> list:
    """The documented requirements on interleave, swizzle, L2 promotion and OOB fill (and
    the extents' rules that depend on them) that the arguments break."""
    if not (0 <= interleave < 3 and 0 <= swizzle < 7 and 0 <= l2 < 4 and 0 <= oob < 2):
        return [f"interleave {interleave}, swizzle {swizzle}, l2Promotion {l2}, "
                f"oobFill {oob}: not values of their enums"]  # fmt: skip
    bad = []
    inner = box[0] * HOST_DTYPES.get(code, ("", 8))[1]  # bits
    if interleave and rank < 3:
        bad.append(f"tensorRank {rank} with interleave {INTERLEAVE[interleave]}")
    if interleave == 0 and inner % 128:
        bad.append(f"boxDim[0] {box[0]} is not a multiple of 16 bytes")
    if interleave == 0 and swizzle and inner > 8 * _SPAN[swizzle]:
        bad.append(f"boxDim[0] {box[0]} exceeds the swizzle span of {SWIZZLE[swizzle]}")
    if interleave == 2 and swizzle != 1:
        bad.append("interleave 32B needs swizzle 32B")
    if code == 15 and (interleave or swizzle not in (0, 3, 4, 6)):
        bad.append(f"16U6_ALIGN16B with interleave {interleave}, swizzle {swizzle}")
    if code == 14 and swizzle not in (0, 3, 4):
        bad.append(f"16U4_ALIGN16B with swizzle {SWIZZLE[swizzle]}")
    if oob and code not in _FLOATS:
        bad.append("oobFill NAN_REQUEST_ZERO_FMA needs a floating-point data type")
    return bad


# ----------------------------------------------------------------- copy kernels

_COPY_OPS = {"tt.make_range": 1, "tt.splat": 2, "tt.addptr": 2, "tt.load": 1, "tt.store": 1,
             "tt.return": 1}  # fmt: skip
# Pointee types -> bytes (a value-preserving copy of any of them).
_ELEM_BYTES = {"i8": 1, "i16": 2, "i32": 4, "i64": 8, "f16": 2, "bf16": 2, "f32": 4,
               "f64": 8}  # fmt: skip


def copy_kernel(ttgir: str) -> tuple | None:
    """(N, element bytes, source parameter index, destination parameter index) if the
    TTGIR's tt.func has exactly two parameters, pointers to one element type, and its body
    is exactly `offs = tt.make_range {start = 0, end = N}; tt.store(splat(dst) + offs,
    tt.load(splat(src) + offs))` (any order, plus value-preserving ttg.convert_layout of
    the loaded value): every one of the N elements at src is stored at the same offset from
    dst, and nothing else is read or written (TTGIR value semantics: tt.load and tt.store of
    a tensor of pointers without a mask move every element). Else None."""
    try:
        module = mlir_text.parse(ttgir)
    except mlir_text.ParseError:
        return None
    args, ops = module.args, module.func.regions[0].ops
    types = {_pointee(a.type) for a in args}
    elem = types.pop() if len(types) == 1 else None
    if len(args) != 2 or elem is None:
        return None
    counts: dict = {}
    for op in ops:
        if op.name != "ttg.convert_layout":
            counts[op.name] = counts.get(op.name, 0) + 1
    if counts != _COPY_OPS:
        return None
    by_name = {op.name: [o for o in ops if o.name == op.name] for op in ops}
    n = _range_end(by_name["tt.make_range"][0])
    rng = by_name["tt.make_range"][0].results[0]
    src = _pointer_of(by_name, by_name["tt.load"][0].operands, rng)
    store = by_name["tt.store"][0].operands
    if n is None or src is None or len(store) != 2 or by_name["tt.return"][0].operands:
        return None
    dst = _pointer_of(by_name, store[:1], rng)
    if (
        dst is None
        or src is dst
        or _through_layouts(store[1], ops) is not by_name["tt.load"][0]
    ):
        return None
    return n, _ELEM_BYTES[elem], args.index(src), args.index(dst)


def _pointee(ty: str) -> str | None:
    """The element type of a `!tt.ptr<T>` parameter type with a copyable T, else None."""
    ty = ty.split("{")[0].strip()
    if ty.startswith("!tt.ptr<") and ty.endswith(">"):
        t = ty[len("!tt.ptr<") : -1]
        return t if t in _ELEM_BYTES else None
    return None


def _range_end(op) -> int | None:
    """N of `tt.make_range {end = N : i32, start = 0 : i32}`, else None."""
    attrs = op.text[op.text.find("{") + 1 : op.text.find("}")]
    fields = {
        k.strip(): v.split(":")[0].strip()
        for k, _, v in (a.partition("=") for a in attrs.split(","))
    }
    if fields.get("start") != "0" or not fields.get("end", "").isdigit():
        return None
    return int(fields["end"])


def _pointer_of(by_name: dict, operands: list, rng):
    """The parameter p if `operands` is exactly [tt.addptr(tt.splat(p), rng)], else None."""
    if len(operands) != 1:
        return None
    add = next((o for o in by_name["tt.addptr"] if operands[0] in o.results), None)
    if add is None or len(add.operands) != 2 or add.operands[1] is not rng:
        return None
    splat = next((o for o in by_name["tt.splat"] if add.operands[0] in o.results), None)
    if splat is None or len(splat.operands) != 1:
        return None
    return (
        splat.operands[0]
        if isinstance(splat.operands[0].owner, mlir_text.Block)
        else None
    )


def _through_layouts(v, ops):
    """The op that defines v, looking through ttg.convert_layout."""
    while True:
        op = next((o for o in ops if v in o.results), None)
        if op is None or op.name != "ttg.convert_layout" or len(op.operands) != 1:
            return op
        v = op.operands[0]


def copy_bytes(src: int, dst: int, nbytes: int) -> None:
    """Copy nbytes of host memory from address src to dst (capture.py checked that both
    ranges lie in their storages and do not overlap)."""
    ctypes.memmove(dst, src, nbytes)
