# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""The TTGIR dump's PTX capture for the PTX frontend, on small TLX kernels.

    buck2 test fbcode//lean_kernel_verify/tests/ttgir:test_ptx_capture

Each test writes a kernel module plus its host function into a temporary source tree, runs
the real dump (CPU host run, launch capture, compile for sm_100) and checks what it adds
for the PTX frontend: <spec>.ptx with its sha256 and source paths kept, the compiled
kernel's metadata per spec, and per launch the LaunchRecord whose device parameters
(Triton's own expand_signature / wrap_handle_tensordesc, constexprs dropped, the two
scratch pointers appended) agree with the PTX `.entry` (frontend/ptx/launch.py). One test
also translates its kernel's PTX (to_kir.build_ptx): a descriptor address the
warp-specialize captures carry as two 32-bit halves.
"""

import hashlib
import shutil
import sys
import tempfile
import textwrap
import unittest
from pathlib import Path
from types import ModuleType

if __package__ in (None, ""):
    # Run as a script (with torch and Triton importable): the project root becomes the
    # package `lkv_root`, so the relative imports below resolve as in the buck target.
    sys.dont_write_bytecode = True
    _root = ModuleType("lkv_root")
    _root.__path__ = [str(Path(__file__).resolve().parents[2])]
    sys.modules["lkv_root"] = _root
    __package__ = "lkv_root.tests.ttgir"  # noqa: A001

from ...frontend.ptx import launch as ptx_launch
from ...frontend.ttgir import capture, dump, provenance, to_kir

KERNELS = """
import torch
import triton
import triton.language as tl
import triton.language.extra.tlx as tlx
from triton.tools.tensor_descriptor import TensorDescriptor


@triton.jit
def probe(x_ptr, n, BLOCK: tl.constexpr):
    bars = tlx.alloc_barriers(num_barriers=1, arrive_count=1)
    b = tlx.local_view(bars, 0)
    with tlx.async_tasks():
        with tlx.async_task("default"):
            offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
            v = tl.load(x_ptr + offs, mask=offs < n)
            tl.store(x_ptr + offs, v + 1, mask=offs < n)
            tlx.barrier_arrive(b)
        with tlx.async_task(num_warps=1):
            tlx.barrier_wait(b, 0)


def run(x, BLOCK=128):
    probe[(triton.cdiv(x.numel(), BLOCK),)](x, x.numel(), BLOCK=BLOCK)


@triton.jit
def desc_copy(in_desc, out_ptr, n, flag, scale, big, one, BLOCK: tl.constexpr):
    row = tl.program_id(0) * BLOCK
    tile = in_desc.load([row, 0])
    if flag:
        tile = tile * scale + (big % 7).to(tl.float32) * one
    out = tl.make_tensor_descriptor(
        out_ptr, shape=[n, BLOCK], strides=[BLOCK, 1], block_shape=[BLOCK, BLOCK]
    )
    out.store([row, 0], tile)


def run_desc(x, out, BLOCK=32):
    triton.set_allocator(lambda size, align, stream: torch.empty(size, dtype=torch.int8))
    desc = TensorDescriptor.from_tensor(x, [BLOCK, BLOCK])
    n = x.shape[0]
    desc_copy[(triton.cdiv(n, BLOCK),)](desc, out, n, True, 0.5, 2**40, 1, BLOCK=BLOCK)


@triton.jit
def copy_map(src_ptr, dst_ptr, N: tl.constexpr):
    offs = tl.arange(0, N)
    tl.store(dst_ptr + offs, tl.load(src_ptr + offs))


@triton.jit
def copy_map_masked(src_ptr, dst_ptr, N: tl.constexpr):
    offs = tl.arange(0, N)
    tl.store(dst_ptr + offs, tl.load(src_ptr + offs, mask=offs < N - 1, other=0))


@triton.jit
def map_load(XMap, out_ptr, BM: tl.constexpr, BK: tl.constexpr):
    desc = tl._experimental_reinterpret_tensor_descriptor(XMap, [BM, BK], tl.bfloat16)
    tile = desc.load([0, 0])
    offs = tl.arange(0, BM)[:, None] * BK + tl.arange(0, BK)[None, :]
    tl.store(out_ptr + offs, tile)


_BOUND = {}


def run_bound(x, BLOCK=128, args="all"):
    # a bound launcher: keeps the launch's CompiledKernel and launches through it later
    # (its runner takes every argument of the signature, the constexprs too)
    key = (tuple(x.shape), x.dtype, args)
    bound = _BOUND.get(key)
    if bound is not None:
        return bound(x)
    grid = (triton.cdiv(x.numel(), BLOCK), 1, 1)
    compiled = probe[grid](x, x.numel(), BLOCK=BLOCK)
    if compiled is not None:
        if args == "all":
            _BOUND[key] = lambda t: compiled[grid](t, t.numel(), BLOCK)
        else:  # the constexpr left out: the launcher rejects the call
            _BOUND[key] = lambda t: compiled[grid](t, t.numel())


@triton.jit
def tuple_copy(io, meta, Config: tl.constexpr):
    offs = tl.program_id(0) * Config[0] + tl.arange(0, Config[0])
    v = tl.load(io[0] + offs, mask=offs < meta[0])
    tl.store(io[1] + offs, v * meta[1], mask=offs < meta[0])


def run_tuple(x, out, BLOCK=128):
    # tuple arguments: two tensors; an int and an int 1 (specialized as a constexpr leaf);
    # a constexpr tuple
    tuple_copy[(triton.cdiv(x.numel(), BLOCK),)](
        (x, out), (x.numel(), 1), Config=(BLOCK, 7)
    )


_BOUND_TUPLE = {}


def run_bound_tuple(x, out, BLOCK=128):
    # a bound launcher of a kernel with tuple arguments: the runner takes each tuple as one
    # argument (and the constexpr tuple too)
    key = (tuple(x.shape), x.dtype)
    bound = _BOUND_TUPLE.get(key)
    if bound is not None:
        return bound(x, out)
    grid = (triton.cdiv(x.numel(), BLOCK), 1, 1)
    compiled = tuple_copy[grid]((x, out), (x.numel(), 1), Config=(BLOCK, 7))
    if compiled is not None:
        _BOUND_TUPLE[key] = lambda a, o: compiled[grid]((a, o), (a.numel(), 1), (BLOCK, 7))


@triton.jit
def tuple_desc_copy(io, n, BLOCK: tl.constexpr):
    row = tl.program_id(0) * BLOCK
    tile = io[0].load([row, 0])
    rows = row + tl.arange(0, BLOCK)
    offs = rows[:, None] * BLOCK + tl.arange(0, BLOCK)[None, :]
    tl.store(io[1] + offs, tile, mask=rows[:, None] < n)


def run_tuple_desc(x, out, BLOCK=32):
    # a host tensor descriptor inside a tuple argument, beside a pointer
    triton.set_allocator(lambda size, align, stream: torch.empty(size, dtype=torch.int8))
    desc = TensorDescriptor.from_tensor(x, [BLOCK, BLOCK])
    n = x.shape[0]
    tuple_desc_copy[(triton.cdiv(n, BLOCK),)]((desc, out), n, BLOCK=BLOCK)


@triton.jit
def zero_bytes(p, N: tl.constexpr):
    tl.store(p + tl.arange(0, N), tl.zeros([N], tl.uint8))


def run_map(x, out, mode="exact"):
    # mode: how the blob reaches the device ("exact": copy_map's one-program copy)
    import ctypes

    encode = ctypes.CDLL("libcuda.so.1").cuTensorMapEncodeTiled
    encode.restype = ctypes.c_int
    raw = ctypes.create_string_buffer(128 + 64)
    addr = (ctypes.addressof(raw) + 63) // 64 * 64
    rows, cols = x.shape
    res = encode(
        ctypes.c_void_p(addr), ctypes.c_int(9), ctypes.c_uint32(2),
        ctypes.c_void_p(x.data_ptr()), (ctypes.c_uint64 * 2)(cols, rows),
        (ctypes.c_uint64 * 1)(x.stride(0) * x.element_size()),
        (ctypes.c_uint32 * 2)(64, 64), (ctypes.c_uint32 * 2)(1, 1),
        ctypes.c_int(0), ctypes.c_int(3), ctypes.c_int(2), ctypes.c_int(0),
    )
    assert res == 0, res
    pinned = torch.frombuffer(bytearray(ctypes.string_at(addr, 128)), dtype=torch.uint8)
    pinned = pinned.pin_memory()
    device_map = torch.empty(128, dtype=torch.uint8, device=x.device)
    if mode == "masked":
        copy_map_masked[(1,)](pinned, device_map, N=128)
    elif mode == "grid2":
        copy_map[(2,)](pinned, device_map, N=128)
    elif mode == "half":
        copy_map[(1,)](pinned, device_map, N=64)
    elif mode == "written":  # a launch writes the source before the copy reads it
        zero_bytes[(1,)](pinned, N=16)
        copy_map[(1,)](pinned, device_map, N=128)
    elif mode == "overlap":  # source and destination in one buffer, overlapping
        buf = torch.zeros(256, dtype=torch.uint8, device=x.device)
        buf[:128] = pinned
        copy_map[(1,)](buf, buf[64:], N=128)
        device_map = buf[64:192]
    else:
        copy_map[(1,)](pinned, device_map, N=128)
    map_load[(1,)](device_map, out, BM=64, BK=64)


@triton.jit
def split_capture(out_ptr, meta_ptr, n, BLOCK: tl.constexpr):
    a_rows = tl.load(meta_ptr)
    z_desc = tl.make_tensor_descriptor(
        out_ptr, shape=[n, BLOCK], strides=[BLOCK, 1], block_shape=[BLOCK, BLOCK]
    )
    with tlx.async_tasks():
        with tlx.async_task("default"):
            pass
        with tlx.async_task(num_warps=1):
            tile = tl.zeros([BLOCK, BLOCK], tl.float32) + a_rows
            z_desc.store([tl.program_id(0) * BLOCK, 0], tile)


def run_split(out, BLOCK=32):
    triton.set_allocator(lambda size, align, stream: torch.empty(size, dtype=torch.int8))
    meta = torch.full((1,), out.shape[0] - 1, dtype=torch.int32, device=out.device)
    split_capture[(triton.cdiv(out.shape[0], BLOCK),)](out, meta, out.shape[0], BLOCK=BLOCK)
"""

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


def case(root: Path, entry: str, kernel: str, inputs: list) -> dict:
    return {
        "name": f"test_ptx_{kernel}",
        "src_root": str(root),
        "module": "lkv_ptx_capture_kernels",
        "entry": entry,
        "kernel": kernel,
        "num_sms": 2,
        "inputs": inputs,
    }


class PtxCaptureTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.root = Path(tempfile.mkdtemp(prefix="lkv_ptx_src_"))
        cls.out = Path(tempfile.mkdtemp(prefix="lkv_ptx_out_"))
        (cls.root / "lkv_ptx_capture_kernels.py").write_text(textwrap.dedent(KERNELS))

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.root)
        shutil.rmtree(cls.out)

    def dump(self, c: dict) -> tuple:
        out = self.out / c["name"]
        return dump.run(c, out), out

    def assert_matches_ptx(self, launch: dict, ptx: str):
        decls = ptx_launch.ptx_params(ptx, launch["entry"])
        self.assertEqual(len(launch["params"]), len(decls))
        for p, d in zip(launch["params"], decls):
            self.assertEqual(p["decl"], d["decl"])
            self.assertEqual(
                ({"tensormap": "bytes"}.get(p["kind"], p["kind"]), p["size"]),
                (d["kind"], d["size"]),
                p["name"],
            )

    def test_probe_ptx_and_launch(self):
        c = case(
            self.root,
            "run",
            "probe",
            [
                {
                    "name": "partial",
                    "args": {"x": {"dtype": "float32", "shape": [300]}},
                },
                {"name": "empty", "args": {"x": {"dtype": "float32", "shape": [0]}}},
            ],
        )
        d, out = self.dump(c)
        for key, spec in d["specs"].items():
            ptx = (out / spec["ptx"]).read_text()
            self.assertEqual(spec["ptx"], f"{key}.ptx")
            self.assertEqual(
                spec["ptx_sha256"], hashlib.sha256(ptx.encode()).hexdigest()
            )
            self.assertTrue((out / spec["ttgir"]).is_file())  # legacy output unchanged
            # TRITON_PRESERVE_PTX_SOURCE_PATHS: .file names the exported source.
            self.assertIn(f'"{self.root / "lkv_ptx_capture_kernels.py"}"', ptx)
            self.assertEqual(spec["tensordesc_meta"], [])
            self.assertEqual(spec["global_scratch"]["size"], 0)
            self.assertEqual(spec["profile_scratch_size"], 0)
            self.assertTrue(spec["ptxas"]["version"])
        self.assertEqual(d["env"]["own"]["TRITON_PRESERVE_PTX_SOURCE_PATHS"], "1")
        grids = {}
        for inp in d["inputs"]:
            (la,) = inp["launches"]
            rec = la["launch"]
            self.assert_matches_ptx(rec, (out / f"{la['spec']}.ptx").read_text())
            self.assertEqual(
                [(p["name"], p["kind"]) for p in rec["params"]],
                [
                    ("x_ptr", "ptr"),
                    ("n", "scalar"),  # BLOCK (constexpr) is not a parameter
                    ("__global_scratch", "ptr"),
                    ("__profile_scratch", "ptr"),
                ],
            )
            x_ptr, n, gs, ps = (p["value"] for p in rec["params"])
            self.assertEqual(x_ptr, la["args"]["x_ptr"]["data_ptr"])
            self.assertEqual(n, la["args"]["n"]["value"])
            self.assertEqual((gs, ps), (0, 0))  # no scratch: NULL
            self.assertEqual(rec["entry"], "probe")
            self.assertEqual(rec["cluster"], [1, 1, 1])
            self.assertEqual(rec["block"][1:], [1, 1])
            self.assertIn(
                f".reqntid {rec['block'][0]}", (out / f"{la['spec']}.ptx").read_text()
            )
            spec = d["specs"][la["spec"]]
            self.assertEqual(rec["smem_dynamic"], spec["shared_bytes"])
            grids[inp["name"]] = rec["grid"]
        self.assertEqual(grids, {"partial": [3, 1, 1], "empty": [0, 1, 1]})

    def test_host_descriptor_scalars_and_scratch(self):
        c = case(
            self.root,
            "run_desc",
            "desc_copy",
            [
                {
                    "name": "rows96",
                    "args": {
                        "x": {"dtype": "float32", "shape": [96, 32]},
                        "out": {"dtype": "float32", "shape": [96, 32]},
                    },
                }
            ],
        )
        d, out = self.dump(c)
        (la,) = d["inputs"][0]["launches"]
        rec = la["launch"]
        spec = d["specs"][la["spec"]]
        self.assert_matches_ptx(rec, (out / spec["ptx"]).read_text())
        params = {p["name"]: p for p in rec["params"]}
        self.assertEqual(
            list(params),
            [
                "in_desc",
                "in_desc.shape.0",
                "in_desc.shape.1",
                "in_desc.stride.0",
                "in_desc.stride.1",
                "out_ptr",
                "n",
                "flag",
                "scale",
                "big",  # one == 1 is specialized as a constexpr: no parameter
                "__global_scratch",
                "__profile_scratch",
            ],
        )
        self.assertEqual(
            [(p["type"], p["size"]) for p in rec["params"][:5]],
            [("nvTmaDesc", 128), ("i32", 4), ("i32", 4), ("i64", 8), ("i64", 8)],
        )
        self.assertEqual(
            [(params[k]["type"], params[k]["size"]) for k in ("flag", "scale", "big")],
            [("u1", 1), ("fp32", 4), ("i64", 8)],  # a bool is u1
        )
        self.assertEqual(
            [params[k]["value"] for k in ("n", "flag", "scale", "big")],
            [96, True, 0.5, 2**40],
        )
        # The host descriptor: what the launcher would encode, from the snapshot plus
        # tensordesc_meta (box, swizzle, element type), not an encoded CUtensorMap.
        snap = la["args"]["in_desc"]
        (meta,) = spec["tensordesc_meta"]
        tmap = params["in_desc"]["value"]
        self.assertEqual(tmap["address"], snap["base"]["data_ptr"])
        self.assertEqual(
            (tmap["shape"], tmap["strides"]), (snap["shape"], snap["strides"])
        )
        self.assertEqual(tmap["box"], meta["block_size"])
        self.assertEqual(tmap["swizzle"], meta["swizzle"])
        self.assertEqual(tmap["elem_size"], 4)
        self.assertEqual(
            [
                params[f"in_desc.{f}.{i}"]["value"]
                for f in ("shape", "stride")
                for i in (0, 1)
            ],
            [96, 32, 32, 1],
        )
        self.assertEqual(params["out_ptr"]["value"], la["args"]["out_ptr"]["data_ptr"])
        # The in-kernel descriptor lives in the global scratch: size per program x grid.
        gs = spec["global_scratch"]
        self.assertGreater(gs["size"], 0)
        self.assertIsNone(params["__global_scratch"]["value"])
        self.assertEqual(
            params["__global_scratch"]["scratch"],
            {"bytes": 3 * gs["size"], "align": gs["align"]},
        )
        self.assertEqual(rec["grid"], [3, 1, 1])

    def test_descriptor_address_captured_in_halves(self):
        # The warp-specialize captures are packed in order without padding: after the i32
        # a_rows, the address of the in-kernel descriptor z_desc lands at offset 4, so LLVM
        # stores it as two 32-bit halves (the high one shifted out of the address) and
        # partition0 loads both and puts them back together for its TMA store. The PTX
        # translation gives the address back (frontend_ptx.md "Values and slicing"): the
        # store is a gstore of out_ptr, not a data value at a TMA descriptor address.
        c = case(self.root, "run_split", "split_capture",
                 [{"name": "rows96", "args": {"out": {"dtype": "float32", "shape": [96, 32]}}}])  # fmt: skip
        c["intended_writes"] = {"out_ptr": "all"}
        d, out = self.dump(c)
        (la,) = d["inputs"][0]["launches"]
        ptx = (out / d["specs"][la["spec"]]["ptx"]).read_text()
        self.assertRegex(ptx, r"st\.shared\.b32\s+\[global_smem\+4\], %rd\d+;")
        self.assertRegex(
            ptx,
            r"shr\.u64\s+(%rd\d+), %rd\d+, 32;\s+st\.shared\.b32\s+\[global_smem\+8\], \1;",
        )
        kir = to_kir.build_ptx(out, d, la["spec"], c)

        def events(x, out: list) -> list:
            if isinstance(x, dict):
                if x.get("ev") in ("gload", "gstore"):
                    out.append((x["ev"], x["tensor"]))
                for v in x.values():
                    events(v, out)
            elif isinstance(x, list):
                for v in x:
                    events(v, out)
            return out

        self.assertEqual(
            {r["name"]: sorted(set(events(r["body"], []))) for r in kir["roles"]},
            {"default": [("gload", "meta_ptr")], "partition0": [("gstore", "out_ptr")]},
        )

    def test_bound_launcher_launches_the_kernel_the_launch_returned(self):
        # the capture's launch returns its CompiledKernel (patch 6): a host that keeps it
        # launches the second input through its runner, recorded as the same launch
        # through the JIT would be (patch 17); a runner call short of the signature's
        # arguments, which the launcher rejects on the GPU, fails the dump
        x = {"dtype": "float32", "shape": [256]}
        c = case(self.root, "run_bound", "probe",
                 [{"name": "first", "args": {"x": x}}, {"name": "second", "args": {"x": x}}])  # fmt: skip
        d, _out = self.dump(c)
        (jit,), (own,) = (i["launches"] for i in d["inputs"])
        self.assertTrue(all("host_error" not in i for i in d["inputs"]))
        self.assertNotIn("via", jit)
        self.assertEqual(own["via"], "compiled_kernel")
        for k in (
            "spec",
            "grid",
            "config",
        ):  # (the inputs' tensors are other allocations)
            self.assertEqual(own[k], jit[k], k)
        c = case(self.root, "run_bound", "probe",
                 [{"name": n, "args": {"x": x, "args": "short"}} for n in ("first", "second")])  # fmt: skip
        c["name"] = "test_ptx_bound_short"
        with self.assertRaisesRegex(
            RuntimeError, "fewer launch arguments than its signature"
        ):
            self.dump(c)

    def test_host_encoded_tensormap(self):
        # The stand-in records the encoding; the copy launch runs on the CPU (its TTGIR is
        # an exact copy of the recorded blob), so map_load's XMap holds the blob and its
        # LaunchRecord parameter carries the record. A copy launch that breaks a guard
        # (Capture.carry) is skipped as any other: XMap carries no record.
        x = {"dtype": "bfloat16", "shape": [64, 64]}
        out = {"dtype": "bfloat16", "shape": [64, 64]}
        modes = ["exact", "masked", "grid2", "half", "written", "overlap"]
        c = case(self.root, "run_map", "map_load",
                 [{"name": m, "args": {"x": x, "out": out, "mode": m}} for m in modes])  # fmt: skip
        d, _out = self.dump(c)
        exact, *skipped = d["inputs"]
        (copy,) = exact["cpu_copies"]
        self.assertEqual(
            {k: copy[k] for k in ("kernel", "src", "dst", "bytes", "tensormap")},
            {"kernel": "copy_map", "src": "src_ptr", "dst": "dst_ptr", "bytes": 128,
             "tensormap": 0},
        )  # fmt: skip
        (la,) = [la for la in exact["launches"] if la["launch"]["entry"] == "map_load"]
        (xmap,) = [p for p in la["launch"]["params"] if p["name"] == "XMap"]
        rec = xmap["tensormap"]
        self.assertEqual(
            {k: rec[k] for k in ("index", "dtype", "rank", "dims", "strides_bytes", "box",
                                 "swizzle", "l2", "oob_fill", "at")},
            {"index": 0, "dtype": "BFLOAT16", "rank": 2, "dims": [64, 64],
             "strides_bytes": [128], "box": [64, 64], "swizzle": "128B", "l2": "128B",
             "oob_fill": "NONE", "at": 0},
        )  # fmt: skip
        self.assertEqual(rec["storage"][1] - rec["storage"][0], 64 * 64 * 2)
        for inp in skipped:
            with self.subTest(mode=inp["name"]):
                self.assertNotIn("cpu_copies", inp)
                (la,) = [
                    la for la in inp["launches"] if la["launch"]["entry"] == "map_load"
                ]
                (xmap,) = [p for p in la["launch"]["params"] if p["name"] == "XMap"]
                self.assertNotIn("tensormap", xmap)

    def test_tuple_arguments_flattened_to_named_leaves(self):
        # Tuple kernel arguments: one leaf per element, named as the
        # TTGIR names them (`arg.i`), in the launcher's order with constexpr leaves dropped
        c = case(
            self.root,
            "run_tuple",
            "tuple_copy",
            [
                {
                    "name": "partial",
                    "args": {
                        "x": {"dtype": "float32", "shape": [300]},
                        "out": {"dtype": "float32", "shape": [300]},
                    },
                }
            ],
        )
        d, out = self.dump(c)
        ((key, spec),) = d["specs"].items()
        self.assertEqual(
            spec["signature"],
            {
                "io.0": "*fp32",
                "io.1": "*fp32",
                "meta.0": "i32",
                "meta.1": "constexpr",
                "Config": "constexpr",
            },
        )
        self.assertEqual(spec["constexprs"], {"meta.1": 1, "Config": [128, 7]})
        ((la,),) = [inp["launches"] for inp in d["inputs"]]
        rec = la["launch"]
        self.assert_matches_ptx(rec, (out / spec["ptx"]).read_text())
        self.assertEqual(
            [(p["name"], p["kind"]) for p in rec["params"]],
            [
                ("io.0", "ptr"),
                ("io.1", "ptr"),
                ("meta.0", "scalar"),  # meta.1 (constexpr) and Config are no parameters
                ("__global_scratch", "ptr"),
                ("__profile_scratch", "ptr"),
            ],
        )
        x, o, n = (p["value"] for p in rec["params"][:3])
        self.assertEqual(
            (x, o), (la["args"]["io.0"]["data_ptr"], la["args"]["io.1"]["data_ptr"])
        )
        self.assertNotEqual(x, o)
        self.assertEqual(n, 300)
        self.assertEqual(la["args"]["meta.0"]["value"], 300)
        # the TTGIR's write set names the same leaf (dump staleness checks match by name)
        ttgir = (out / spec["ttgir"]).read_text()
        self.assertEqual(provenance.written_params(ttgir), {"io.1"})

    def test_tuple_with_a_descriptor(self):
        # a host descriptor inside a tuple argument is the leaf `io.0`, which the launcher
        # expands in place (its CUtensorMap, then shape and strides), as a top-level one
        c = case(
            self.root,
            "run_tuple_desc",
            "tuple_desc_copy",
            [
                {
                    "name": "rows96",
                    "args": {
                        "x": {"dtype": "float32", "shape": [96, 32]},
                        "out": {"dtype": "float32", "shape": [96, 32]},
                    },
                }
            ],
        )
        d, out = self.dump(c)
        (la,) = d["inputs"][0]["launches"]
        rec = la["launch"]
        spec = d["specs"][la["spec"]]
        self.assert_matches_ptx(rec, (out / spec["ptx"]).read_text())
        self.assertEqual(
            [p["name"] for p in rec["params"]],
            ["io.0", "io.0.shape.0", "io.0.shape.1", "io.0.stride.0", "io.0.stride.1",
             "io.1", "n", "__global_scratch", "__profile_scratch"],
        )  # fmt: skip
        self.assertEqual(
            [(p["type"], p["size"]) for p in rec["params"][:5]],
            [("nvTmaDesc", 128), ("i32", 4), ("i32", 4), ("i64", 8), ("i64", 8)],
        )
        self.assertEqual(la["args"]["io.0"]["kind"], "desc")
        self.assertEqual(la["args"]["io.0"]["shape"], [96, 32])
        self.assertTrue(spec["signature"]["io.0"].startswith("tensordesc"))
        self.assertEqual(rec["params"][5]["value"], la["args"]["io.1"]["data_ptr"])

    def test_bound_launcher_of_tuple_arguments(self):
        # a launch through the CompiledKernel of a kernel with tuple arguments is recorded
        # as the same launch through the JIT (_direct_values binds each tuple)
        x = {"dtype": "float32", "shape": [300]}
        c = case(self.root, "run_bound_tuple", "tuple_copy",
                 [{"name": n, "args": {"x": x, "out": x}} for n in ("first", "second")])  # fmt: skip
        d, out = self.dump(c)
        (jit,), (own,) = (i["launches"] for i in d["inputs"])
        self.assertTrue(all("host_error" not in i for i in d["inputs"]))
        self.assertEqual((own["via"], own["spec"], own["grid"]),
                         ("compiled_kernel", jit["spec"], jit["grid"]))  # fmt: skip
        self.assertEqual(
            [p["name"] for p in own["launch"]["params"]],
            [p["name"] for p in jit["launch"]["params"]],
        )
        self.assertEqual(own["args"]["meta.0"]["value"], 300)
        self.assert_matches_ptx(
            own["launch"], (out / d["specs"][own["spec"]]["ptx"]).read_text()
        )

    def test_tuple_leaves_helpers(self):
        from collections import namedtuple

        Pair = namedtuple("Pair", ["a", "b"])
        sig = {
            "x": ("*fp32", ("i32", "constexpr")),
            "p": ("*fp16", "i64"),
            "c": "constexpr",
        }
        bound = {"x": (0, (5, 1)), "p": Pair(0, 9), "c": 3}
        names = capture._leaf_names("k", sig, bound)
        self.assertEqual(
            list(names.items()),
            [((0, 0), "x.0"), ((0, 1, 0), "x.1.0"), ((0, 1, 1), "x.1.1"),
             ((1, 0), "p.a"), ((1, 1), "p.b"), ((2,), "c")],
        )  # fmt: skip
        self.assertEqual(
            capture._flat_signature(sig, names),
            {"x.0": "*fp32", "x.1.0": "i32", "x.1.1": "constexpr", "p.a": "*fp16",
             "p.b": "i64", "c": "constexpr"},
        )  # fmt: skip
        # a descriptor inside a tuple is one leaf (_device_params expands it in place)
        self.assertEqual(
            capture._leaf_names(
                "k", {"t": ("tensordesc<fp16[64, 64]>", "i32")}, {"t": (None, 1)}
            ),
            {(0, 0): "t.0", (0, 1): "t.1"},
        )

    def test_parameters_disagreeing_with_the_ptx_fail(self):
        decls = ptx_launch.ptx_params(
            ".visible .entry k(.param .u64 .ptr .global .align 1 k_param_0, "
            ".param .b32 k_param_1)"
        )
        ours = [
            {"name": "x_ptr", "type": "*fp32", "kind": "ptr", "size": 8, "align": 8},
            {"name": "n", "type": "i64", "kind": "scalar", "size": 8, "align": 8},
        ]
        with self.assertRaisesRegex(RuntimeError, r"do not match \.entry k(.|\n)*1: n"):
            capture._check_params("k", "k", ours, decls)
        with self.assertRaisesRegex(RuntimeError, "do not match"):
            capture._check_params("k", "k", ours[:1], decls)
        ours[1].update(type="i32", size=4, align=4)
        capture._check_params("k", "k", ours, decls)
        self.assertEqual(
            [(p["i"], p["decl"]) for p in ours],
            [(i, d["decl"]) for i, d in enumerate(decls)],
        )


class SeededInputs(unittest.TestCase):
    """The dump resets the default random generators before each input's setup
    (host_env.seed_rngs): a host that draws its inputs at random draws the same values for
    every input and in every run, whatever was drawn before."""

    def test_each_input_draws_the_same_values(self):
        root = Path(tempfile.mkdtemp(prefix="lkv_seeded_src_"))
        out = Path(tempfile.mkdtemp(prefix="lkv_seeded_out_"))
        self.addCleanup(shutil.rmtree, root)
        self.addCleanup(shutil.rmtree, out)
        (root / "lkv_seeded_ttgir.py").write_text(textwrap.dedent(SEEDED))
        x = {"x": {"dtype": "float32", "shape": [4]}}
        c = {**case(root, "run", "none", [{"name": "a", "args": x}, {"name": "b", "args": x}]),
             "module": "lkv_seeded_ttgir"}  # fmt: skip
        dump.run(c, out / "ab")
        host = sys.modules["lkv_seeded_ttgir"]
        host.churn()  # the generators move on between the runs
        dump.run({**c, "inputs": c["inputs"][1:]}, out / "b")
        self.assertEqual(len(host.DRAWS), 3)
        self.assertEqual(host.DRAWS[1], host.DRAWS[0])  # b after a
        self.assertEqual(host.DRAWS[2], host.DRAWS[0])  # b alone, in a later run


class WildcardAndFenceOptionTest(unittest.TestCase):
    """Wildcard kernel capture, wildcard unchecked intended_writes, and explicit
    disable_all_nv_fence_insertion recording in dump.json."""

    def test_wildcard_kernel_unchecked_intended_writes_and_no_compiler_fences(
        self,
    ) -> None:
        from lean_kernel_verify.frontend.ttgir import to_kir

        root = Path(tempfile.mkdtemp(prefix="lkv_wildcard_src_"))
        out = Path(tempfile.mkdtemp(prefix="lkv_wildcard_out_"))
        self.addCleanup(shutil.rmtree, root)
        self.addCleanup(shutil.rmtree, out)
        (root / "lkv_wildcard_kernels.py").write_text(
            textwrap.dedent(
                """
                import torch
                import triton
                import triton.language as tl

                @triton.jit
                def fill_a(out_ptr, n, BLOCK: tl.constexpr):
                    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
                    tl.store(out_ptr + offs, offs.to(tl.float32), mask=offs < n)

                @triton.jit
                def fill_b(out_ptr, n, BLOCK: tl.constexpr):
                    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
                    tl.store(out_ptr + offs, (offs + 1).to(tl.float32), mask=offs < n)

                def run_both(a, b):
                    fill_a[(1,)](a, a.numel(), BLOCK=16)
                    fill_b[(1,)](b, b.numel(), BLOCK=16)
                """
            )
        )
        c = {
            **case(
                root,
                "run_both",
                "*",
                [
                    {
                        "name": "two_launches",
                        "args": {
                            "a": {"dtype": "float32", "shape": [16]},
                            "b": {"dtype": "float32", "shape": [16]},
                        },
                    }
                ],
            ),
            "module": "lkv_wildcard_kernels",
            "intended_writes": {"*": "unchecked"},
            "disable_all_nv_fence_insertion": True,
        }
        dumped = dump.run(c, out)
        from lean_kernel_verify.frontend.ttgir import capture as ttgir_capture

        self.assertEqual(
            dumped["compiler"].get("disable_all_nv_fence_insertion"),
            ttgir_capture.supports_disable_all_nv_fence_insertion(),
        )
        self.assertEqual(
            {spec["kernel"] for spec in dumped["specs"].values()},
            {"fill_a", "fill_b"},
        )
        kirs = to_kir.translate(out / "dump.json", c)
        self.assertEqual(len(kirs), 2)
        seen_names = set()
        for kir in kirs.values():
            self.assertNotIsInstance(kir, Exception)
            self.assertIsInstance(kir["kernel"], str)
            seen_names.add(kir["kernel"])
            inp0 = kir["case"]["inputs"][0]
            self.assertEqual(inp0["intended_writes"].get("out_ptr"), "unchecked")
        self.assertEqual(seen_names, {"fill_a", "fill_b"})

        # List kernel selector must also produce valid string `$.kernel` in each KIR.
        out_list = Path(tempfile.mkdtemp(prefix="lkv_list_out_"))
        self.addCleanup(shutil.rmtree, out_list)
        c_list = {**c, "kernel": ["fill_a", "fill_b"]}
        dump.run(c_list, out_list)
        kirs_list = to_kir.translate(out_list / "dump.json", c_list)
        self.assertEqual(len(kirs_list), 2)
        from lean_kernel_verify.frontend import kir as kir_spec

        list_names = set()
        for doc in kirs_list.values():
            self.assertNotIsInstance(doc, Exception)
            self.assertIsInstance(doc["kernel"], str)
            list_names.add(doc["kernel"])
            self.assertEqual(kir_spec.validate(doc), [])
        self.assertEqual(list_names, {"fill_a", "fill_b"})


if __name__ == "__main__":
    unittest.main()
