# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Tests of rawptx's recordings (record.py, dump.apply_recording) without a GPU: the saved
arguments, the plan from a CPU dump, the launch checks and copies of a GPU run (through
the cuda.bindings and the ctypes libcuda hooks over fake drivers), the merge of runs and
the replay in the CPU dump."""

import ctypes
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch

from ...frontend.rawptx import dump, record

SEEDED = """
import random

import torch

DRAWS = []


def run(x):
    DRAWS.append([random.random(), torch.randint(0, 1 << 30, (4,)).tolist()])


def churn():
    random.random()
    torch.rand(3)
"""


def _launch_row(**kw) -> dict:
    row = {"position": 0, "index": 0, "entry": "k", "ptx_sha256": "ab12", "grid": [2, 1, 1],
           "block": [32, 1, 1], "smem": 0,
           "params": [{"i": 0, "size": 8, "kind": "ptr", "bytes": None},
                      {"i": 1, "size": 4, "kind": "scalar", "bytes": "07000000"}],
           "reads": [{"name": "cnt", "param": 0, "field": None, "back": 8, "nbytes": 16,
                      "dtype": "int32"}]}  # fmt: skip
    return {**row, **kw}


def _plan(rows=None) -> dict:
    return {
        "case": "c",
        "inputs": ["i"],
        "launches": {"i": rows or [_launch_row()]},
        "notes": [],
    }


class Memory:
    """Fake device memory: a host buffer, its address standing for the device's."""

    def __init__(self, values: list):
        self.buf = (ctypes.c_int32 * len(values))(*values)
        self.addr = ctypes.addressof(self.buf)
        self.syncs = 0

    def copy(self, address: int, nbytes: int) -> bytes:
        return ctypes.string_at(address, nbytes)

    def sync(self) -> None:
        self.syncs += 1


def _params(ptr: int, scalar: int):
    """A kernelParams void** of a pointer and an i32 (kept alive with it)."""
    vals = (ctypes.c_uint64 * 2)(ptr, scalar)
    base = ctypes.addressof(vals)
    slots = (ctypes.c_void_p * 2)(base, base + 8)
    return slots, vals


class Arguments(unittest.TestCase):
    def test_portable_restore_digests(self) -> None:
        marked = torch.arange(6, dtype=torch.int64)
        call = {"x": marked, "z": torch.zeros(3, 4, dtype=torch.bfloat16), "n": 5,
                "pair": [torch.ones(2), None]}  # fmt: skip
        p = record.portable(call, lambda t: t is marked)
        zs = [e for e in p["storages"].values() if "zeros" in e]
        self.assertEqual(
            zs, [{"zeros": 24, "cuda": False}]
        )  # a zero storage: its size only
        back = record.restore(p, device="cpu")
        self.assertTrue(torch.equal(back["x"], marked) and back["n"] == 5)
        self.assertEqual(back["z"].dtype, torch.bfloat16)
        self.assertFalse(bool(back["z"].any()))
        d = record.digests(p)
        self.assertEqual(d, record.digests(call))  # the same from host values
        self.assertEqual(set(d), {"x", "z", "pair[0]"})
        other = record.digests({**call, "x": marked + 1})
        self.assertNotEqual(d["x"], other["x"])
        # on the CPU (a replay): the CUDA ones marked
        seen = []
        record.restore(p, None, lambda t: seen.append(t) or t)
        self.assertEqual(len(seen), 1)
        self.assertTrue(torch.equal(seen[0], marked))
        with self.assertRaises(ValueError):
            record.portable({"o": object()}, lambda t: False)

    def test_aliases(self) -> None:
        # two arguments that are one tensor, a view of it, and one zero tensor twice: after
        # torch.save / load, one object, a view of its storage, one object (the host may
        # require `q is residual`); the CPU run's other tensors stay apart
        q = torch.arange(12, dtype=torch.bfloat16).reshape(3, 4)
        z = torch.zeros(5, dtype=torch.int32)
        call = {
            "q": q,
            "residual": q,
            "row1": q[1],
            "z": z,
            "z2": z,
            "other": q.clone(),
        }
        p = record.portable(call, lambda t: True)
        self.assertEqual(len(p["storages"]), 3)
        buf = io.BytesIO()
        torch.save(p, buf)
        buf.seek(0)
        loaded = torch.load(buf, weights_only=False)
        for device in ("cpu", None):
            with self.subTest(device=device):
                b = record.restore(loaded, device=device, mark=lambda t: t)
                self.assertIs(b["q"], b["residual"])
                self.assertIs(b["z"], b["z2"])
                self.assertEqual(
                    b["row1"].untyped_storage().data_ptr(),
                    b["q"].untyped_storage().data_ptr(),
                )
                self.assertEqual(b["row1"].data_ptr(), b["q"].data_ptr() + 4 * 2)
                self.assertTrue(torch.equal(b["row1"], q[1]) and torch.equal(b["q"], q))
                self.assertNotEqual(b["other"].data_ptr(), b["q"].data_ptr())
                b["q"][0, 0] = 100  # one storage: the view sees it
                self.assertEqual(float(b["residual"][0, 0]), 100.0)
        self.assertEqual(record.digests(loaded), record.digests(call))
        # the earlier per-tensor form still restores
        old = {
            "t": {"__tensor__": q, "cuda": False},
            "z": {"__zeros__": [2], "dtype": "int32", "cuda": False},
        }
        self.assertTrue(torch.equal(record.restore(old, device="cpu")["t"], q))


class Plan(unittest.TestCase):
    def test_plan_from_a_cpu_dump(self) -> None:
        params = [{"i": 0, "kind": "ptr", "size": 8, "bytes": "00" * 8,
                   "resolved": {"tensor": "scratch_cnt", "elem_off": 2}},
                  {"i": 1, "kind": "scalar", "size": 4, "bytes": "07000000"},
                  {"i": 2, "kind": "aggregate", "size": 16, "bytes": "00" * 16,
                   "fields": [{"off": 8, "kind": "ptr", "resolved": {"tensor": "m", "elem_off": 0}}]}]  # fmt: skip
        args = {"scratch_cnt": {"kind": "tensor", "dtype": "int32", "elem_bytes": 4, "shape": [4],
                                "strides": [1]},
                "m": {"kind": "tensor", "dtype": "int64", "elem_bytes": 8, "shape": [2, 3],
                      "strides": [3, 1]},
                "f": {"kind": "tensor", "dtype": "float32", "elem_bytes": 4, "shape": [4],
                      "strides": [1]},
                "col": {"kind": "tensor", "dtype": "int32", "elem_bytes": 4, "shape": [2, 2],
                        "strides": [1, 2]}}  # fmt: skip
        args["out"] = {
            "kind": "tensor",
            "dtype": "int32",
            "elem_bytes": 4,
            "shape": [4],
            "strides": [1],
        }
        args["huge"] = {
            "kind": "tensor",
            "dtype": "int32",
            "elem_bytes": 4,
            "shape": [1 << 25],
            "strides": [1],
        }
        params.append(
            {
                "i": 3,
                "kind": "ptr",
                "size": 8,
                "resolved": {"tensor": "huge", "elem_off": 0},
            }
        )
        la = {"index": 5, "spec": "k__ab12", "args": args, "stale": {n: [{"launch": 0}] for n in args},
              "written": ["out"],
              "launch": {"entry": "k", "grid": [1, 1, 1], "block": [32, 1, 1],
                         "smem_dynamic": 0, "params": params}}  # fmt: skip
        # (launch 6, the same kernel, writes what nobody bounded: it records nothing)
        unknown = {**la, "index": 6, "written": None}
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            (root / "k0").mkdir()
            (root / "k0" / "dump.json").write_text(
                json.dumps({"specs": {"k__ab12": {"ptx_sha256": "ab12ef"}},
                            "inputs": [{"launches": [la, unknown]}]})
            )  # fmt: skip
            (root / "dump.json").write_text(json.dumps(
                {"case": "c", "kernels": [{"dir": "k0"}],
                 "inputs": [{"name": "i", "launches": [{"index": 5, "entry": "k"},
                                                       {"index": 6, "entry": "k"}]}]}))  # fmt: skip
            p = record.plan(root)
        row, row6 = p["launches"]["i"]
        self.assertEqual(row6["reads"], [])
        self.assertIn("launch 1 (k): its write set is unknown", p["notes"].pop())
        self.assertEqual((row["position"], row["index"], row["smem"]), (0, 5, 0))
        self.assertEqual(row["ptx_sha256"], "ab12ef")
        self.assertEqual(
            [x["bytes"] for x in row["params"]], [None, "07000000", None, None]
        )
        self.assertEqual(row["reads"], [
            {"name": "m", "param": 2, "field": 8, "back": 0, "nbytes": 48, "dtype": "int64"},
            {"name": "scratch_cnt", "param": 0, "field": None, "back": 8, "nbytes": 16,
             "dtype": "int32"}])  # fmt: skip
        # a float tensor is no metadata, nor one the launch writes; a column-major one and
        # one over the element cap are noted and not recorded
        self.assertEqual(len(p["notes"]), 2)
        self.assertIn("col is not row-major", p["notes"][0])
        self.assertIn("huge has 33554432 elements, more than 16777216", p["notes"][1])


class GpuRun(unittest.TestCase):
    def test_contents_before_the_launch(self) -> None:
        # the region [1, 2, 3, 4] from byte 8; the kernel's pointer at its element 2
        mem = Memory([0, 0, 1, 2, 3, 4])
        rec = record.Recording(_plan(), mem.copy, mem.sync)
        rec.begin("i")
        slots, keep = _params(mem.addr + 16, 7)
        rec.on_launch(
            "k", (2, 1, 1), (32, 1, 1), 0, 0, record._reader(ctypes.addressof(slots))
        )
        got = rec.result()["i"]
        self.assertEqual(got["problems"], [])
        self.assertEqual(
            record.unpack(got["launches"][0]["contents"]["cnt"]), [1, 2, 3, 4]
        )
        self.assertEqual(
            (got["launches"][0]["ptx_sha256"], got["launches"][0]["params"]),
            ("ab12", {"1": "07000000"}),
        )
        self.assertEqual(mem.syncs, 1)
        del keep

    def test_launches_that_differ(self) -> None:
        mem = Memory([0, 0, 1, 2, 3, 4])
        slots, keep = _params(mem.addr + 16, 7)
        bad_scalar, keep2 = _params(mem.addr + 16, 8)
        cases = {
            "grid [3, 1, 1] on the GPU, [2, 1, 1] in the CPU run": (
                "k",
                (3, 1, 1),
                slots,
            ),
            "entry other on the GPU": ("other", (2, 1, 1), slots),
            "parameter 1 is 08000000 on the GPU, 07000000 in the CPU run": (
                "k",
                (2, 1, 1),
                bad_scalar,
            ),
        }
        for why, (entry, grid, ps) in cases.items():
            with self.subTest(why=why):
                rec = record.Recording(_plan(), mem.copy, mem.sync)
                rec.begin("i")
                rec.on_launch(
                    entry, grid, (32, 1, 1), 0, 0, record._reader(ctypes.addressof(ps))
                )
                got = rec.result()["i"]
                self.assertEqual(got["launches"], [])
                self.assertIn(why, got["problems"][0])
        # two streams; a launch the CPU run did not make; one it made and the GPU did not
        two = _plan([_launch_row(reads=[]), _launch_row(position=1, reads=[])])
        rec = record.Recording(two, mem.copy, mem.sync)
        rec.begin("i")
        for stream in (0, 5):
            rec.on_launch(
                "k",
                (2, 1, 1),
                (32, 1, 1),
                0,
                stream,
                record._reader(ctypes.addressof(slots)),
            )
        self.assertIn("several streams", rec.result()["i"]["problems"][0])
        rec = record.Recording(_plan([_launch_row(reads=[])]), mem.copy, mem.sync)
        rec.begin("i")
        for _ in range(2):
            rec.on_launch(
                "k",
                (2, 1, 1),
                (32, 1, 1),
                0,
                0,
                record._reader(ctypes.addressof(slots)),
            )
        self.assertIn("the CPU run made 1 launches", rec.result()["i"]["problems"][0])
        rec = record.Recording(two, mem.copy, mem.sync)
        rec.begin("i")
        rec.on_launch(
            "k", (2, 1, 1), (32, 1, 1), 0, 0, record._reader(ctypes.addressof(slots))
        )
        self.assertIn(
            "1 launches on the GPU, 2 in the CPU run", rec.result()["i"]["problems"][0]
        )
        del keep, keep2

    def test_device_addresses_are_not_recorded(self) -> None:
        mem = Memory([5, 0, 6, 0])  # two int64 words
        row = _launch_row(reads=[{"name": "ptrs", "param": 0, "field": None, "back": 0,
                                  "nbytes": 16, "dtype": "int64"}])  # fmt: skip
        rec = record.Recording(_plan([row]), mem.copy, mem.sync, lambda vals: 6 in vals)
        rec.begin("i")
        slots, keep = _params(mem.addr, 7)
        rec.on_launch(
            "k", (2, 1, 1), (32, 1, 1), 0, 0, record._reader(ctypes.addressof(slots))
        )
        got = rec.result()["i"]
        self.assertEqual(got["launches"][0]["contents"], {})
        self.assertIn("holds device addresses", got["notes"][0])
        del keep

    def test_merge(self) -> None:
        one = {"launches": [{"position": 0, "entry": "k", "ptx_sha256": "ab12", "params": {"1": "07000000"},
                             "grid": [2, 1, 1], "block": [32, 1, 1],
                             "smem": 0, "contents": {"cnt": [1, 2], "tot": [3]}}],
               "problems": [], "notes": []}  # fmt: skip
        two = json.loads(json.dumps(one))
        two["launches"][0]["contents"]["tot"] = [4]
        out = record.merge([{"inputs": {"i": one}}, {"inputs": {"i": two}}], _plan())
        got = out["inputs"]["i"]
        self.assertEqual(got["launches"][0]["contents"], {"cnt": [1, 2]})
        self.assertEqual((got["launches"][0]["ptx_sha256"], got["launches"][0]["params"]),
                         ("ab12", {"1": "07000000"}))  # fmt: skip
        self.assertIn("contents of tot differ between the GPU runs", got["problems"][0])
        out = record.merge([{"inputs": {}}], _plan())
        self.assertEqual(out["inputs"]["i"], {"launches": [], "problems": ["not run on the GPU"],
                                              "notes": []})  # fmt: skip


def _fn(proto, impl):
    """A plain ctypes function pointer to a callback (as a CDLL's)."""
    cb = ctypes.CFUNCTYPE(ctypes.c_int, *proto)(impl)
    fp = ctypes.CDLL(None)._FuncPtr(ctypes.cast(cb, ctypes.c_void_p).value)
    return fp, cb


class Hooks(unittest.TestCase):
    def test_ctypes_libcuda(self) -> None:
        from ...frontend.rawptx import driver

        mem = Memory([0, 0, 1, 2, 3, 4])
        rec = record.Recording(_plan(), mem.copy, mem.sync)
        rec.begin("i")
        launched = []

        def get(out, module, name):
            ctypes.c_void_p.from_address(out).value = 0x55
            return 0

        def launch(*args):
            launched.append(args[1:4])
            return 0

        fps = {"cuModuleGetFunction": _fn(driver.PROTOTYPES["cuModuleGetFunction"], get),
               "cuLaunchKernel": _fn(driver.PROTOTYPES["cuLaunchKernel"], launch),
               "cuMemAlloc_v2": _fn((ctypes.c_void_p,), lambda p: 0)}  # fmt: skip
        real = SimpleNamespace(
            _FuncPtr=ctypes.CDLL(None)._FuncPtr, **{n: f for n, (f, _cb) in fps.items()}
        )
        lib = record._HookedLibcuda(real, rec, {})
        self.assertIs(lib.cuMemAlloc_v2, real.cuMemAlloc_v2)  # not hooked: the real one
        h = ctypes.c_void_p()
        self.assertEqual(
            lib.cuModuleGetFunction(ctypes.byref(h), ctypes.c_void_p(1), b"k"), 0
        )
        self.assertEqual(h.value, 0x55)
        slots, keep = _params(mem.addr + 16, 7)
        code = lib.cuLaunchKernel(
            ctypes.c_void_p(0x55), 2, 1, 1, 32, 1, 1, 0, None, slots, None
        )
        self.assertEqual((code, launched, lib.errors), (0, [(2, 1, 1)], []))
        self.assertEqual(
            record.unpack(rec.result()["i"]["launches"][0]["contents"]["cnt"]),
            [1, 2, 3, 4],
        )
        del keep

    def test_cuda_bindings(self) -> None:
        mem = Memory([0, 0, 1, 2, 3, 4])
        rec = record.Recording(_plan(), mem.copy, mem.sync)
        rec.begin("i")
        calls = []
        CU = SimpleNamespace(
            cuModuleGetFunction=lambda hmod, name: (0, 0x77),
            cuLaunchKernel=lambda *a: calls.append(a) or (0,),
            cuLaunchKernelEx=lambda *a: (0,),
        )
        undo = record.install_bindings(rec, {}, CU)
        self.assertEqual(CU.cuModuleGetFunction(1, b"k"), (0, 0x77))
        slots, keep = _params(mem.addr + 16, 7)
        self.assertEqual(
            CU.cuLaunchKernel(
                0x77, 2, 1, 1, 32, 1, 1, 0, 0, ctypes.addressof(slots), 0
            ),
            (0,),
        )
        undo()
        self.assertEqual(len(calls), 1)
        self.assertEqual(
            record.unpack(rec.result()["i"]["launches"][0]["contents"]["cnt"]),
            [1, 2, 3, 4],
        )
        CU.cuLaunchKernel(
            0, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0
        )  # restored: straight to the original
        self.assertEqual((len(calls), len(rec.inputs["i"]["launches"])), (2, 1))
        del keep


class Replay(unittest.TestCase):
    def _records(self):
        args = {"cnt": {"kind": "tensor", "dtype": "int32", "elem_bytes": 4, "shape": [2],
                        "strides": [1], "storage_offset": 0, "storage": [0, 8]}}  # fmt: skip
        params = [{"i": 0, "kind": "ptr", "bytes": "00" * 8},
                  {"i": 1, "kind": "scalar", "bytes": "07000000"}]  # fmt: skip
        records = [{"index": 0, "record": {"entry": "k", "module": "0x1", "params": params,
                                           "grid": [2, 1, 1], "block": [32, 1, 1],
                                           "smem_dynamic": 0}, "args": args}]  # fmt: skip
        inputs = [{"name": "i", "launches": [{"index": 0, "entry": "k"}]}]
        return records, inputs

    MODULES = {"0x1": SimpleNamespace(sha256="ab12")}

    def _replay(self, **launch) -> dict:
        la = {"position": 0, "entry": "k", "ptx_sha256": "ab12", "params": {"1": "07000000"},
              "grid": [2, 1, 1], "block": [32, 1, 1], "smem": 0,
              "contents": {"cnt": record.pack(b"\x05\0\0\0\x06\0\0\0", "int32")}, **launch}  # fmt: skip
        return {"inputs": {"i": {"launches": [la], "problems": []}}}

    def test_apply_recording(self) -> None:
        records, inputs = self._records()
        done = dump.apply_recording(records, inputs, self._replay(), self.MODULES)
        self.assertEqual(done, {(0, "cnt")})
        self.assertEqual((records[0]["args"]["cnt"]["values"], records[0]["args"]["cnt"]["recorded"]),
                         ([5, 6], True))  # fmt: skip
        for launch, why in (({"grid": [4, 1, 1]}, "has grid [2, 1, 1], the recording's [4, 1, 1]"),
                            # (another kernel's PTX, or the same with other scalars, or a
                            # recording that names no PTX: not of this run)
                            ({"ptx_sha256": "cd34"}, "has ptx_sha256 ab12, the recording's cd34"),
                            ({"params": {"1": "08000000"}}, "parameter 1 07000000, the recording's 08000000"),
                            ({"params": {}}, "parameter 1 07000000, the recording's None"),
                            ({"ptx_sha256": None}, "names no PTX for launch 0"),
                            ({"contents": {"cnt": record.pack(bytes(12), "int32")}}, "has 3 elements of cnt"),
                            ({"contents": {"tot": record.pack(bytes(4), "int32")}}, "no such tensor")):  # fmt: skip
            records, inputs = self._records()
            with self.subTest(launch=launch), self.assertRaises(SystemExit) as e:
                dump.apply_recording(
                    records, inputs, self._replay(**launch), self.MODULES
                )
            self.assertIn(why, str(e.exception))
        # an input without recorded launches is left as it is
        records, inputs = self._records()
        self.assertEqual(
            dump.apply_recording(records, inputs, {"inputs": {}}, self.MODULES), set()
        )
        self.assertNotIn("values", records[0]["args"]["cnt"])


class SeededInputs(unittest.TestCase):
    """The dump resets the default random generators before each input's setup
    (host_env.seed_rngs): a host that draws its inputs at random draws the same values for
    every input and in every run, whatever was drawn before."""

    def test_each_input_draws_the_same_values(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            root = Path(d) / "src"
            root.mkdir()
            (root / "lkv_seeded_rawptx.py").write_text(SEEDED)
            x = {"x": {"dtype": "float32", "shape": [4]}}
            case = {"name": "seeded", "src_root": str(root), "module": "lkv_seeded_rawptx",
                    "entry": "run", "arch": "sm_100a", "num_sms": 2,
                    "inputs": [{"name": "a", "args": x}, {"name": "b", "args": x}]}  # fmt: skip
            dump.run(case, Path(d) / "ab")
            host = sys.modules["lkv_seeded_rawptx"]
            host.churn()  # the generators move on between the runs
            dump.run({**case, "inputs": case["inputs"][1:]}, Path(d) / "b")
        self.assertEqual(len(host.DRAWS), 3)
        self.assertEqual(host.DRAWS[1], host.DRAWS[0])  # b after a
        self.assertEqual(host.DRAWS[2], host.DRAWS[0])  # b alone, in a later run


if __name__ == "__main__":
    unittest.main()
