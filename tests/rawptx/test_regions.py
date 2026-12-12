# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Tests of rawptx's regions (dump.py): a case's byte ranges of one tensor as tensors of
their own, the pointers into it pointed at them."""

import copy
import unittest

import torch

from ...frontend.rawptx import dump

REGIONS = {"scratch": [{"name": "cnt", "lo": 64, "hi": 128, "dtype": "int32"},
                       {"name": "ptrs", "lo": 0, "hi": 32, "dtype": "uint64"},
                       {"name": "big", "lo": 256, "hi": 1024, "dtype": "int64"}]}  # fmt: skip


def _record(params: list) -> dict:
    return {"entry": "k", "params": params}


def _ptr(i: int, tensor: str, elem_off: int) -> dict:
    return {"i": i, "kind": "ptr", "name": tensor,
            "resolved": {"tensor": tensor, "elem_off": elem_off, "rule": "exact data_ptr read",
                         "alternatives": []},
            "tensor": [{"tensor": tensor}]}  # fmt: skip


class Regions(unittest.TestCase):
    def setUp(self) -> None:
        self.scratch = torch.zeros(1024, dtype=torch.uint8)
        self.scratch[64:128].view(torch.int32).copy_(
            torch.arange(16, dtype=torch.int32)
        )
        self.regions = dump.regions_of({"regions": REGIONS})

    def test_regions_of(self) -> None:
        self.assertEqual(
            [r["name"] for r in self.regions["scratch"]], ["ptrs", "cnt", "big"]
        )
        bad = [
            [{"name": "a", "lo": 0, "hi": 8, "dtype": "int32"},
             {"name": "b", "lo": 4, "hi": 12, "dtype": "int32"}],  # overlap
            [{"name": "a", "lo": 2, "hi": 10, "dtype": "int32"}],  # misaligned start
            [{"name": "a", "lo": 0, "hi": 6, "dtype": "int32"}],  # no whole element
            [{"name": "a", "lo": 0, "hi": 8, "dtype": "complex64"}],  # dtype
            [{"name": "a b", "lo": 0, "hi": 8, "dtype": "int32"}],  # name
            [{"name": "a", "lo": 8, "hi": 8, "dtype": "int32"}],  # empty
        ]  # fmt: skip
        for regs in bad:
            with self.subTest(regs=regs), self.assertRaises(SystemExit):
                dump.regions_of({"regions": {"scratch": regs}})

    def test_pointers_into_regions(self) -> None:
        agg = {"i": 2, "kind": "aggregate", "name": "param2",
               "fields": [{"off": 0, "size": 8, "kind": "ptr", "name": "param2_0",
                           "resolved": {"tensor": "scratch", "elem_off": 264, "rule": "r",
                                        "alternatives": []}}]}  # fmt: skip
        rec = _record([_ptr(0, "scratch", 72), _ptr(1, "x", 0), agg])
        got = dump.split_regions(
            rec, {"scratch": self.scratch, "x": torch.zeros(4)}, self.regions
        )
        self.assertEqual(set(got), {"scratch_cnt", "scratch_big"})
        p0, p1, p2 = rec["params"]
        # byte 72 of scratch: element 2 of cnt (int32 from byte 64)
        self.assertEqual((p0["name"], p0["resolved"]["tensor"], p0["resolved"]["elem_off"]),
                         ("scratch_cnt", "scratch_cnt", 2))  # fmt: skip
        base = self.scratch.data_ptr()
        self.assertEqual(p0["tensor"][0]["storage"], [base + 64, base + 128])
        self.assertEqual(p1["resolved"]["tensor"], "x")  # another tensor: as it was
        f = p2["fields"][0]
        self.assertEqual(
            (f["resolved"]["tensor"], f["resolved"]["elem_off"]), ("scratch_big", 1)
        )
        for off, why in (
            (40, "in none of the case's regions"),
            (66, "not at a int32 element"),
        ):
            with self.subTest(off=off), self.assertRaises(SystemExit) as e:
                dump.split_regions(_record([_ptr(0, "scratch", off)]), {"scratch": self.scratch},
                                   self.regions)  # fmt: skip
            self.assertIn(why, str(e.exception))
        tmap = {**_ptr(0, "scratch", 64), "kind": "tensormap"}
        with self.assertRaises(SystemExit):
            dump.split_regions(_record([tmap]), {"scratch": self.scratch}, self.regions)

    def test_region_snapshot(self) -> None:
        base = self.scratch.data_ptr()
        cnt = dump.region_snapshot(
            self.scratch, {**REGIONS["scratch"][0], "tensor": "scratch"}, 64
        )
        self.assertEqual({k: cnt[k] for k in ("dtype", "elem_bytes", "shape", "strides",
                                              "storage_offset", "storage", "data_ptr")},
                         {"dtype": "int32", "elem_bytes": 4, "shape": [16], "strides": [1],
                          "storage_offset": 0, "storage": [base + 64, base + 128],
                          "data_ptr": base + 64})  # fmt: skip
        self.assertEqual(cnt["values"], list(range(16)))
        self.assertEqual(cnt["region_of"]["storage"], [base, base + 1024])
        # more elements than recorded: no contents
        big = dump.region_snapshot(
            self.scratch, {**REGIONS["scratch"][2], "tensor": "scratch"}, 64
        )
        self.assertNotIn("values", big)
        past = {
            "name": "past",
            "lo": 1000,
            "hi": 1040,
            "dtype": "int32",
            "tensor": "scratch",
        }
        with self.assertRaises(SystemExit):
            dump.region_snapshot(self.scratch, past, 64)
        copy.deepcopy(cnt)  # (plain JSON data)


if __name__ == "__main__":
    unittest.main()
