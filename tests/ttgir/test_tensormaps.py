# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Tests of the host-encoded tensormaps (frontend/ttgir/tensormaps.py,
references/frontend_ttgir.md, patches 15 and 16), without a compiler run.

    python3 -I tests/ttgir/test_tensormaps.py      (or the buck target :test_tensormaps)

The cuTensorMapEncodeTiled stand-in records an encoding whose arguments meet cuda.h's
requirements and writes the blob naming the record where the driver writes the
CUtensorMap; an argument outside them raises (each requirement once); `find` names the
record a blob's bytes start, ignores other bytes and raises on bytes that start like a blob
but are none. `copy_kernel` recognizes the TTGIR of an exact 1-D copy between two pointer
parameters (a layout conversion of the loaded value allowed) and nothing else: a mask, an
offset range not starting at 0, a changed value, an extra operation, another parameter
count or element type, a store back to the source. `at_launch` resolves a record's storage at
the launch, only a live one. to_kir's check of a desc read through such a tensormap
(_check_global_tensormap): its extents within the storage of its global address, refused
beyond it, with no live storage, with a stale writer of the tensormap, or in the storage of a
tensor the kernel writes.
"""

import ctypes
import sys
import unittest
from collections.abc import Iterable
from pathlib import Path
from types import ModuleType
from typing import Any

if __package__ in (None, ""):
    sys.dont_write_bytecode = True
    _root = ModuleType("lkv_root")
    _root.__path__ = [str(Path(__file__).resolve().parents[2])]
    sys.modules["lkv_root"] = _root
    __package__ = "lkv_root.tests.ttgir"  # noqa: A001

from ...frontend.ttgir import tensormaps as T, to_kir  # noqa: E402

GLOBAL = 0x7F0000001000  # a 4 KiB-aligned host address (never dereferenced)


def args(**over: object) -> tuple:
    """cuTensorMapEncodeTiled's arguments for a bf16 [1100, 384] row-major tensor at GLOBAL,
    [128, 64] boxes, 128-byte swizzle, 256-byte L2 promotion (`over` replaces some)."""
    a: dict[str, Any] = {
        "dtype": 9, "rank": 2, "address": GLOBAL, "dims": (384, 1100), "strides": (768,),
        "box": (64, 128), "estrides": (1, 1), "interleave": 0, "swizzle": 3, "l2": 3,
        "oob": 0,
    } | over  # fmt: skip
    rank = a["rank"]
    u64, u32 = ctypes.c_uint64, ctypes.c_uint32
    return (
        ctypes.c_int(a["dtype"]),
        ctypes.c_uint32(rank),
        ctypes.c_void_p(a["address"]),
        (u64 * max(rank, 1))(*a["dims"]),
        (u64 * max(rank - 1, 1))(*a["strides"]),
        (u32 * max(rank, 1))(*a["box"]),
        (u32 * max(rank, 1))(*a["estrides"]),
        ctypes.c_int(a["interleave"]),
        ctypes.c_int(a["swizzle"]),
        ctypes.c_int(a["l2"]),
        ctypes.c_int(a["oob"]),
    )


class Encode(unittest.TestCase):
    def setUp(self) -> None:
        self.alive = (
            True  # (storage(live=True): whether a live tensor holds the storage)
        )
        self.maps = T.TensorMaps(
            lambda a, live=False: [GLOBAL, GLOBAL + 1100 * 768]
            if GLOBAL <= a < GLOBAL + 1100 * 768 and (self.alive or not live)
            else None,
            lambda: "host.py:7",
        )
        self.raw = ctypes.create_string_buffer(128 + 64)
        self.out = (ctypes.addressof(self.raw) + 63) // 64 * 64

    def encode(self, out: int | None = None, **over: object) -> int:
        return self.maps.encode(
            ctypes.c_void_p(self.out if out is None else out), *args(**over)
        )

    def test_records_and_writes_the_blob(self) -> None:
        self.assertEqual(self.encode(), T.CUDA_SUCCESS)
        (rec,) = self.maps.records
        self.assertEqual(
            {k: rec[k] for k in ("index", "loc", "dtype", "elem_bits", "tf32", "rank", "dims",
                                 "strides_bytes", "box", "estrides", "interleave", "swizzle",
                                 "l2", "oob_fill", "storage")},  # fmt: skip
            {"index": 0, "loc": "host.py:7", "dtype": "BFLOAT16", "elem_bits": 16,
             "tf32": False, "rank": 2, "dims": [384, 1100], "strides_bytes": [768],
             "box": [64, 128], "estrides": [1, 1], "interleave": "NONE", "swizzle": "128B",
             "l2": "256B", "oob_fill": "NONE", "storage": [GLOBAL, GLOBAL + 1100 * 768]},
        )  # fmt: skip
        self.assertEqual(rec["address"], GLOBAL)
        written = ctypes.string_at(self.out, T.BLOB_BYTES)
        self.assertEqual(written, T.blob(rec))
        self.assertTrue(written.startswith(T.MAGIC))
        self.assertIs(self.maps.find(written), rec)

    def test_find(self) -> None:
        self.encode()
        self.encode(address=GLOBAL + 768 * 64)
        second = ctypes.string_at(self.out, T.BLOB_BYTES)
        found = self.maps.find(second)
        self.assertEqual(found["index"] if found else None, 1)
        self.assertIsNone(self.maps.find(bytes(128)))
        changed = bytearray(second)
        changed[100] ^= 1
        with self.assertRaisesRegex(T.EncodeError, "start like a recorded tensormap"):
            self.maps.find(bytes(changed))
        with self.assertRaises(T.EncodeError):
            self.maps.find(T.MAGIC + (7).to_bytes(8, "little") + bytes(104))

    def test_requirements(self) -> None:
        cases: list[tuple[dict[str, Any], str]] = [
            ({"out": 0x7F0000002010}, "is not 64-byte aligned"),
            (
                {
                    "rank": 6,
                    "dims": (1,) * 6,
                    "strides": (16,) * 5,
                    "box": (8,) * 6,
                    "estrides": (1,) * 6,
                },
                "tensorRank 6",
            ),  # fmt: skip
            ({"dtype": 16}, "no CUtensorMapDataType"),
            ({"address": GLOBAL + 8}, "globalAddress"),
            ({"dims": (0, 1100)}, "globalDim"),
            ({"strides": (776,)}, "globalStrides"),
            ({"box": (64, 257)}, "boxDim"),
            ({"estrides": (1, 9)}, "elementStrides"),
            ({"box": (4, 128), "swizzle": 0}, "not a multiple of 16 bytes"),
            ({"box": (128, 128)}, "exceeds the swizzle span"),
            ({"interleave": 1}, "tensorRank 2 with interleave"),
            ({"dtype": 3, "oob": 1}, "needs a floating-point data type"),
            ({"l2": 4}, "not values of their enums"),
            # interleave 32B (rank 3, swizzle 32B): address and strides in 32-byte units
            (
                {
                    "rank": 3,
                    "dims": (16, 64, 64),
                    "strides": (48, 3072),
                    "box": (16, 8, 8),
                    "estrides": (1, 1, 1),
                    "interleave": 2,
                    "swizzle": 1,
                },
                "globalStrides .48, 3072.: each a multiple of 32",
            ),
            (
                {
                    "rank": 3,
                    "dims": (16, 64, 64),
                    "strides": (64, 4096),
                    "box": (16, 8, 8),
                    "estrides": (1, 1, 1),
                    "interleave": 2,
                    "swizzle": 1,
                    "address": GLOBAL + 16,
                },
                "is not 32-byte aligned",
            ),
        ]
        for over, text in cases:
            out = over.pop("out", None)
            with self.subTest(over=over), self.assertRaisesRegex(T.EncodeError, text):
                self.encode(out, **over)
        self.assertEqual(self.maps.records, [])  # nothing recorded for a refused call

    def test_interleave_32b(self) -> None:
        # its own units met (32-byte address and strides): recorded
        self.encode(rank=3, dims=(16, 64, 64), strides=(64, 4096), box=(16, 8, 8),
                    estrides=(1, 1, 1), interleave=2, swizzle=1)  # fmt: skip
        self.assertEqual(self.maps.records[0]["interleave"], "32B")

    def test_storage_at_the_launch(self) -> None:
        self.encode()
        (rec,) = self.maps.records
        self.assertEqual(self.maps.at_launch(rec)["storage"], rec["storage"])
        self.alive = (
            False  # its tensor freed after the encode: no storage at the launch
        )
        self.assertIsNone(self.maps.at_launch(rec)["storage"])
        self.assertEqual(rec["storage"], [GLOBAL, GLOBAL + 1100 * 768])  # (unchanged)

    def test_argument_kinds(self) -> None:
        with self.assertRaisesRegex(T.EncodeError, "takes 12 arguments"):
            self.maps.encode(ctypes.c_void_p(self.out), *args()[:-1])
        a = list(args())
        a[1] = 2.0  # tensorRank as a float
        with self.assertRaisesRegex(T.EncodeError, "is not an integer"):
            self.maps.encode(ctypes.c_void_p(self.out), *a)
        a = list(args())
        a[3] = (ctypes.c_uint64 * 1)(384)  # globalDim with fewer elements than the rank
        with self.assertRaisesRegex(T.EncodeError, "1 elements, need 2"):
            self.maps.encode(ctypes.c_void_p(self.out), *a)


BLOB = 0x7F0000F00000  # the tensormap's own storage (a 128-byte device tensor)


def launch_of(
    rows: int = 1100,
    storage_rows: int = 1100,
    stale: list | None = None,
    live: bool = True,
) -> tuple:
    """A desc read through XMap's host-encoded tensormap (bf16, 384 columns, `rows` rows at
    GLOBAL, a storage of `storage_rows` rows there if `live`) and the dump's launch of it."""
    rec = {"index": 0, "loc": "host.py:7", "dtype": "BFLOAT16", "elem_bits": 16, "tf32": False,
           "rank": 2, "address": GLOBAL, "dims": [384, rows], "strides_bytes": [768],
           "box": [64, 128], "estrides": [1, 1], "interleave": "NONE", "swizzle": "128B",
           "l2": "256B", "oob_fill": "NONE", "at": 0,
           "storage": [GLOBAL, GLOBAL + storage_rows * 768] if live else None}  # fmt: skip
    t = {"name": "XMap.tmap", "kind": "desc", "elem_bytes": 2,
         "origin": {"param": "XMap", "encode": "host.py:7"}}  # fmt: skip
    tensor = {"kind": "tensor", "dtype": "uint8", "elem_bytes": 1, "shape": [128],
              "strides": [1], "storage_offset": 0, "storage": [BLOB, BLOB + 128],
              "data_ptr": BLOB}  # fmt: skip
    out = dict(tensor, storage=[GLOBAL, GLOBAL + storage_rows * 768], data_ptr=GLOBAL)
    far = dict(out, storage=[1 << 40, (1 << 40) + 64])
    launch = {"stale": {"XMap": stale} if stale else {},
              "args": {"XMap": tensor, "out": out, "far": far},
              "launch": {"params": [{"name": "XMap", "kind": "ptr", "tensormap": rec}]}}  # fmt: skip
    return t, launch


class GlobalTensormapCheck(unittest.TestCase):
    def check(self, written: Iterable[str] = (), **kw: Any) -> list:
        t, launch = launch_of(**kw)
        return to_kir._check_global_tensormap("in", t, launch, set(written))

    def test_in_bounds(self) -> None:
        self.assertEqual(self.check(), [1100, 384])  # KIR order: rows, columns
        self.assertEqual(self.check(rows=1024), [1024, 384])
        self.assertEqual(self.check(written=["far"]), [1100, 384])

    def test_refused(self) -> None:
        writer = [{"launch": 0, "kernel": "fill", "param": "x"}]
        cases = [
            (
                {"storage_rows": 1099},
                (),
                "has in-extent elements outside the host storage",
            ),
            ({"live": False}, (), "lies in no live host tensor at the launch"),
            ({"stale": writer}, (), "launch 0 of fill [(]argument x[)] writes before"),
            ({}, ("XMap",), "lies in the storage of XMap, which the kernel writes"),
        ]
        for kw, written, text in cases:
            with self.subTest(text=text), self.assertRaisesRegex(to_kir.KirError, text):
                self.check(written=written, **kw)
        # a written tensor sharing the tensormap's storage (another pointer into it)
        t, launch = launch_of()
        launch["args"]["alias"] = dict(launch["args"]["XMap"], data_ptr=BLOB + 64)
        with self.assertRaisesRegex(
            to_kir.KirError, "storage of alias, which the kernel"
        ):
            to_kir._check_global_tensormap("in", t, launch, {"alias"})


COPY = """\
#blocked = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [4], order = [0]}>
#loc = loc("copy.py":7:1)
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:100", "ttg.threads-per-warp" = 32 : i32} {
  tt.func public @copy(%src_ptr: !tt.ptr<i8> {tt.divisibility = 16 : i32} loc("src_ptr"(#loc)), %dst_ptr: !tt.ptr<i8> {tt.divisibility = 16 : i32} loc("dst_ptr"(#loc))) attributes {noinline = false} {
    %offs = tt.make_range {end = 128 : i32, start = 0 : i32} : tensor<128xi32, #blocked> loc(#loc)
    %0 = tt.splat %dst_ptr : !tt.ptr<i8> -> tensor<128x!tt.ptr<i8>, #blocked> loc(#loc)
    %1 = tt.addptr %0, %offs : tensor<128x!tt.ptr<i8>, #blocked>, tensor<128xi32, #blocked> loc(#loc)
    %2 = tt.splat %src_ptr : !tt.ptr<i8> -> tensor<128x!tt.ptr<i8>, #blocked> loc(#loc)
    %3 = tt.addptr %2, %offs : tensor<128x!tt.ptr<i8>, #blocked>, tensor<128xi32, #blocked> loc(#loc)
    %4 = tt.load %3 : tensor<128x!tt.ptr<i8>, #blocked> loc(#loc)
    tt.store %1, %4 : tensor<128x!tt.ptr<i8>, #blocked> loc(#loc)
    tt.return loc(#loc)
  } loc(#loc)
} loc(#loc)
"""


class CopyKernel(unittest.TestCase):
    def test_copy(self) -> None:
        self.assertEqual(T.copy_kernel(COPY), (128, 1, 0, 1))

    def test_layout_conversion_of_the_value(self) -> None:
        text = COPY.replace(
            "    tt.store %1, %4 :",
            "    %5 = ttg.convert_layout %4 : tensor<128xi8, #blocked> -> tensor<128xi8, "
            "#blocked> loc(#loc)\n    tt.store %1, %5 :",
        )
        self.assertEqual(T.copy_kernel(text), (128, 1, 0, 1))

    def test_no_copy(self) -> None:
        mask = (
            "    %m = arith.constant dense<true> : tensor<128xi1, #blocked> loc(#loc)\n"
            "    %4 = tt.load %3, %m :"
        )
        cases = {
            "masked load": COPY.replace("    %4 = tt.load %3 :", mask),
            "range from 1": COPY.replace(
                "end = 128 : i32, start = 0", "end = 128 : i32, start = 1"
            ),
            "value changed": COPY.replace(
                "    tt.store %1, %4 :",
                "    %5 = arith.addi %4, %4 : tensor<128xi8, #blocked> loc(#loc)\n"
                "    tt.store %1, %5 :",
            ),
            "store to the source": COPY.replace(
                "    tt.store %1, %4", "    tt.store %3, %4"
            ),
            "other element types": COPY.replace(
                "%dst_ptr: !tt.ptr<i8>", "%dst_ptr: !tt.ptr<i16>"
            ),
            "three parameters": COPY.replace(
                'loc("dst_ptr"(#loc)))', 'loc("dst_ptr"(#loc)), %n: i32 loc(#loc))'
            ),
        }
        for name, text in cases.items():
            with self.subTest(name):
                self.assertNotEqual(text, COPY)
                self.assertIsNone(T.copy_kernel(text))


if __name__ == "__main__":
    unittest.main()
