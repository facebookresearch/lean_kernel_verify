# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""The PTX capture of the CuTe dump (host_patches.py P5/P6/P9/P10/P11) on the CPU.

The e2e probe kernel (tests/e2e/cases/probe_cute.json) and a small TMA kernel compiled
with and without TVM-FFI run through dump.run: every compile keeps the initial MLIR the
variant digest is taken from (the PTX capture must not change it) and gets its PTX and
cubin, and every launch gets the LaunchRecord its compiled host code makes, with the
parameter bytes it built, the CUtensorMap decoded, addresses resolved to the named
tensors and the parameters named by position from the trace ("jit_params"), also where
addresses cannot tell (a zero-length tensor; one tensor passed under two jit names), and
raw pointer arguments of a jit method resolved to the tensors host code read their
addresses from. Needs the CuTe DSL (no GPU): buck target :test_ptx_capture.
"""

import ctypes
import hashlib
import importlib.metadata
import importlib.util
import json
import platform
import re
import sys
import tempfile
import unittest
from pathlib import Path
from types import ModuleType

if __package__ in (None, ""):
    # Run as a script: the project root becomes the package `lkv_root`, so the relative
    # imports below resolve as they do in the buck target.
    sys.dont_write_bytecode = True
    _root = ModuleType("lkv_root")
    _root.__path__ = [str(Path(__file__).resolve().parents[2])]
    sys.modules["lkv_root"] = _root
    __package__ = "lkv_root.tests.cute"  # noqa: A001

from ...frontend.cute import dump  # noqa: E402

# host_patches imports the DSL, which reads its environment (CUTE_DSL_ARCH) once: it is
# imported only after a dump pinned it (dump.run), in the tests below.

SKILL = Path(__file__).resolve().parents[2]
DSL = importlib.metadata.version("nvidia-cutlass-dsl")  # this test binary's

# A TMA descriptor over a column view of a bf16 matrix (its address is 32 bytes into the
# storage) and a tensor the kernel updates; mA2 and mB2 are the same two tensors under
# other jit names (the descriptor is made from mA2). Written to a temporary source
# directory.
TMA_KERNELS = """
import cutlass
import cutlass.cute as cute
import torch
from cutlass.cute.nvgpu import cpasync
from cutlass.cute.runtime import from_dlpack


@cute.kernel
def touch(
    atom: cute.CopyAtom, gA: cute.Tensor, mB: cute.Tensor, n: cutlass.Int32, mB2: cute.Tensor
):
    tidx, _, _ = cute.arch.thread_idx()
    cpasync.prefetch_descriptor(atom)
    if tidx < n:
        mB[tidx] = mB2[tidx] + 1.0


@cute.jit
def host(
    mA: cute.Tensor, mB: cute.Tensor, n: cutlass.Int32, mA2: cute.Tensor, mB2: cute.Tensor
):
    smem = cute.make_layout((64, 32), stride=(32, 1))
    atom, gA = cpasync.make_tiled_tma_atom(
        cpasync.CopyBulkTensorTileG2SOp(), mA2, smem, (64, 32)
    )
    touch(atom, gA, mB, n, mB2).launch(
        grid=(3, 1, 1), block=(128, 1, 1), cluster=(1, 1, 1), smem=1024
    )


def run(a, b, n, tvm_ffi):
    ma, mb, ma2, mb2 = (
        from_dlpack(t, assumed_align=16, enable_tvm_ffi=tvm_ffi) for t in (a, b, a, b)
    )
    options = {"options": "--enable-tvm-ffi"} if tvm_ffi else {}
    compiled = cute.compile(
        host,
        ma.mark_layout_dynamic(leading_dim=1),
        mb.mark_layout_dynamic(leading_dim=0),
        n,
        ma2.mark_layout_dynamic(leading_dim=1),
        mb2.mark_layout_dynamic(leading_dim=0),
        **options,
    )
    compiled(a, b, n, a, b)  # torch tensors, as TVM-FFI callers pass them


def args(inp):
    base = torch.zeros(256, 96, dtype=torch.bfloat16)
    return [base[:, 16:80], torch.zeros(128), inp["n"], inp["tvm_ffi"]], {}, {}
"""


# Raw pointer arguments (cute.runtime.make_ptr) of a jit method compiled as a bound method:
# a pointer at a tensor's data pointer stands for that tensor, one at an address host code
# computed inside a tensor stays opaque.
PTR_KERNELS = """
import cutlass
import cutlass.cute as cute
import torch
from cutlass.cute.runtime import make_ptr


@cute.kernel
def bump(mX: cute.Tensor, mY: cute.Tensor, n: cutlass.Int32):
    tidx, _, _ = cute.arch.thread_idx()
    if tidx < n:
        mY[tidx] = mX[tidx] + 1.0


class Bump:
    def __init__(self):
        self.vectorize = True

    @cute.jit
    def run(self, x_ptr: cute.Pointer, y_ptr: cute.Pointer, n: cutlass.Int32):
        mX = cute.make_tensor(x_ptr, cute.make_layout((128,)))
        mY = cute.make_tensor(y_ptr, cute.make_layout((128,)))
        bump(mX, mY, n).launch(grid=(1, 1, 1), block=(128, 1, 1))


def _ptr(t, offset=0):
    return make_ptr(cutlass.Float32, t.data_ptr() + offset, cute.AddressSpace.gmem, assumed_align=16)


def run(x, y, n, offset):
    compiled = cute.compile(Bump().run, _ptr(x), _ptr(y), n)
    compiled(_ptr(x), _ptr(y, offset), n)


def args(inp):
    return [torch.zeros(128), torch.zeros(256), inp["n"], inp["offset"]], {}, {}
"""


# Host code that checks and requests CUDA placement (P14), enters torch.cuda.device and
# reads the stream handle (P12, P13), launches with min_blocks_per_mp > 1 (the DSL asks the
# device's shared memory per SM, P15), and checks that a CPU copy the builder marks
# HOST is on the host.
PLACE_KERNELS = """
import cutlass
import cutlass.cute as cute
import torch
from cutlass.cute.runtime import from_dlpack


@cute.kernel
def bump(mX: cute.Tensor, n: cutlass.Int32):
    tidx, _, _ = cute.arch.thread_idx()
    if tidx < n:
        mX[tidx] = mX[tidx] + 1.0


@cute.jit
def launch(mX: cute.Tensor, n: cutlass.Int32):
    bump(mX, n).launch(grid=(1, 1, 1), block=(128, 1, 1), min_blocks_per_mp=2)


def run(x, h, n):
    assert x.is_cuda and x.device.type == "cuda" and x.get_device() == 0
    assert h.is_cpu and h.device.type == "cpu"
    y = torch.zeros(128, device="cuda")
    assert y.is_cuda
    with torch.cuda.device(x.device):
        assert torch.cuda.current_stream(x.device).cuda_stream == 0
        compiled = cute.compile(launch, from_dlpack(x), n)
        compiled(from_dlpack(x), n)


def args(inp):
    h = torch.zeros(2, dtype=torch.int32)
    setattr(h, "_lkv_host", True)
    return [torch.zeros(128), h, inp["n"]], {}, {}
"""


def run_dump(case: dict, src: Path) -> dict:
    tmp = Path(tempfile.mkdtemp(prefix=f"lkv_ptx_capture_{case['name']}_"))
    path = tmp / "case.json"
    path.write_text(json.dumps(case))
    return dump.run(path, tmp / "out", str(src), lineinfo_check=DSL == "4.4.2")


def entries(ptx: str) -> list:
    return re.findall(r"\.entry\s+(\w+)", ptx)


def skip_unless_cute_dsl_loads(test: unittest.TestCase) -> None:
    """Skip a case that loads the CuTe DSL where its native MLIR library cannot load:
    the aarch64 build of DSL 4.4.2 links libcuda.so.1, which CPU-only hosts lack."""
    if platform.machine() == "x86_64":
        return
    spec = importlib.util.find_spec("cutlass")
    packages = (spec.submodule_search_locations if spec else None) or []
    try:
        for package in packages:
            for library in Path(package).glob("_mlir/_mlir_libs/_cutlass_ir*.so"):
                ctypes.CDLL(str(library))
    except OSError as error:
        test.skipTest(str(error))


class PtxCaptureTest(unittest.TestCase):
    def assert_compiles(self, recorded: dict, tvm_ffi: list):
        self.assertEqual([c["ptx"]["tvm_ffi"] for c in recorded["compiles"]], tvm_ffi)
        for c in recorded["compiles"]:
            self.assertNotIn("ptx_error", c)
            # The variant digest is still the initial MLIR's.
            mlir = Path(c["ir"]).read_text()
            self.assertEqual(
                c["digest"], hashlib.sha256(mlir.encode()).hexdigest()[:16]
            )
            ptx = Path(c["ptx"]["file"]).read_text()
            self.assertEqual(
                c["ptx"]["sha256"], hashlib.sha256(ptx.encode()).hexdigest()
            )
            self.assertEqual(c["ptx"]["target"], "sm_100a")
            self.assertRegex(ptx, r"\n\s*\.loc\s")  # compiled with line info
            if DSL == "4.4.2":
                self.assertTrue(c["ptx"]["lineinfo_check"]["identical"], c["ptx"])

    def assert_static_smem(self, record: dict, compile_: dict):
        from ...frontend.cute.host_patches import static_smem  # noqa: PLC0415

        cubin = Path(compile_["ptx"]["cubin"]).read_bytes()
        static = static_smem(cubin, record["entry"])
        # The host asks for the opt-in maximum minus the kernel's static shared memory.
        self.assertEqual(record["kernel_attrs"], {"8": 232448 - static, "14": 1})

    def test_probe_kernel(self):
        skip_unless_cute_dsl_loads(self)
        case = json.loads((SKILL / "tests/e2e/cases/probe_cute.json").read_text())
        case |= {
            "dsl": DSL,
            "builder": str(SKILL / "tests/e2e/kernels/lkv_e2e_probe_cute.py") + ":args",
        }
        recorded = run_dump(case, SKILL / "tests/e2e/kernels")
        self.assert_compiles(recorded, [False, False, False])
        # The three inputs compile the same module: one digest (line info must not leak
        # from one compile into the next initial MLIR).
        self.assertEqual(len({c["digest"] for c in recorded["compiles"]}), 1)
        inputs = {i["name"]: i for i in recorded["inputs"]}
        self.assertEqual(inputs["n200"]["launches"], [])
        for name, n in (("n128", 128), ("n100", 100), ("n0", 0)):
            (launch,) = inputs[name]["launches"]
            self.assertNotIn("capture_error", launch)
            (r,) = launch["launch_records"]
            c = recorded["compiles"][launch["compile"]]
            self.assertEqual(entries(Path(c["ptx"]["file"]).read_text()), [r["entry"]])
            self.assertEqual(
                (r["kernel"], r["grid"], r["block"], r["cluster"], r["smem_dynamic"]),
                ("host", [1, 1, 1], [128, 1, 1], [1, 1, 1], 0),
            )
            self.assertEqual(r["attrs"], {"pdl": False, "cooperative": False})
            self.assert_static_smem(r, c)
            # The tensor is a struct: its data pointer, then its dynamic extent.
            (p,) = r["params"]
            self.assertEqual((p["kind"], p["size"]), ("aggregate", 16))
            raw = bytes.fromhex(p["bytes"])
            self.assertEqual(int.from_bytes(raw[8:12], "little"), n)
            (ptr,) = p["fields"]  # the kernel reads the pointer only
            self.assertEqual((ptr["off"], ptr["size"], ptr["name"]), (0, 8, "param0_0"))
            arg = launch["args"][0]
            self.assertEqual(ptr["value"], arg["storage"][0] + arg["byte_offset"])
            if n:
                self.assertEqual(
                    ptr["tensor"],
                    [{"tensor": "m", "storage": [arg["storage"][0], arg["storage"][0] + 4 * n],
                      "elem_off": 0, "match": "exact"}],
                )  # fmt: skip
            else:  # an empty tensor's data pointer is 0: no address resolves to it
                self.assertNotIn("tensor", ptr)
            # By position the parameter is m, the empty tensor too.
            self.assertEqual(r["jit_params"], [{"arg": "m", "leaf": "m"}])
            self.assertNotIn("jit_params_error", r)

    def test_tma_descriptor_with_and_without_tvm_ffi(self):
        skip_unless_cute_dsl_loads(self)
        src = Path(tempfile.mkdtemp(prefix="lkv_ptx_capture_src_"))
        (src / "lkv_tma_kernels.py").write_text(TMA_KERNELS)
        case = {
            "name": "tma",
            "source": {"package": "lkv_tma_kernels.py", "src": str(src)},
            "entry": "lkv_tma_kernels:run",
            "builder": f"{src / 'lkv_tma_kernels.py'}:args",
            "num_sms": 2,
            "dsl": DSL,
            "inputs": [
                {"name": "plain", "n": 7, "tvm_ffi": False},
                {"name": "tvm_ffi", "n": 7, "tvm_ffi": True},
            ],
        }
        recorded = run_dump(case, src)
        self.assert_compiles(recorded, [False, True])
        for inp in recorded["inputs"]:
            (launch,) = inp["launches"]
            self.assertNotIn("capture_error", launch)
            (r,) = launch["launch_records"]
            self.assertEqual(
                (r["grid"], r["block"], r["cluster"], r["smem_dynamic"]),
                ([3, 1, 1], [128, 1, 1], [1, 1, 1], 1024),
            )
            self.assert_static_smem(r, recorded["compiles"][launch["compile"]])
            tmap, coords, b, n, b2 = r["params"]
            self.assertEqual(
                [p["kind"] for p in r["params"]],
                ["tensormap", "aggregate", "aggregate", "scalar", "aggregate"],
            )
            t = tmap["tensormap"]
            self.assertEqual(
                (t["dtype"], t["rank"], t["dims"], t["strides_bytes"], t["box"]),
                ("BFLOAT16", 2, [64, 256], [192], [32, 64]),
            )
            self.assertEqual(
                t["unwritten_words"], [] if DSL == "4.4.2" else list(range(8, 16))
            )
            mA, mB = launch["args"][0], launch["args"][1]
            self.assertEqual(t["address"], mA["storage"][0] + mA["byte_offset"])
            self.assertEqual(mA["byte_offset"], 32)
            # Addresses cannot tell mA from mA2, nor mB from mB2 ...
            self.assertEqual(
                [(x["tensor"], x["elem_off"], x["match"]) for x in t["base"]],
                [("mA", 0, "exact"), ("mA2", 0, "exact")],
            )
            for p in (b, b2):
                self.assertEqual(
                    [
                        (f["off"], [x["tensor"] for x in f.get("tensor", [])])
                        for f in p["fields"]
                    ],
                    [(0, ["mB", "mB2"])],
                )
                self.assertEqual(p["fields"][0]["value"], mB["storage"][0])
            self.assertEqual((n["type"], n["value"]), ("u32", 7))
            # ... the trace does: mB, n and mB2 are passed through, the descriptor and
            # the coordinate tensor are made from mA2.
            self.assertEqual(
                r["jit_params"],
                [{"from": ["mA2"]}, {"from": ["mA2"]}, {"arg": "mB", "leaf": "mB"},
                 {"arg": "n", "leaf": "n"}, {"arg": "mB2", "leaf": "mB2"}],
            )  # fmt: skip

    def test_raw_pointer_arguments_of_a_bound_method(self):
        skip_unless_cute_dsl_loads(self)
        src = Path(tempfile.mkdtemp(prefix="lkv_ptx_capture_src_"))
        (src / "lkv_ptr_kernels.py").write_text(PTR_KERNELS)
        case = {
            "name": "ptr",
            "source": {"package": "lkv_ptr_kernels.py", "src": str(src)},
            "entry": "lkv_ptr_kernels:run",
            "builder": f"{src / 'lkv_ptr_kernels.py'}:args",
            "num_sms": 2,
            "dsl": DSL,
            "inputs": [
                {"name": "exact", "n": 100, "offset": 0},
                {"name": "inside", "n": 100, "offset": 64},
            ],
        }
        recorded = run_dump(case, src)
        self.assert_compiles(recorded, [False, False])
        for c in recorded["compiles"]:
            # A bound method is named and switched by its object.
            self.assertEqual(c["callable"], "lkv_ptr_kernels.Bump")
            self.assertEqual(c["flags"], {"vectorize": True})
            # each leaf's position in its argument (to_kir binds a launch's values to the
            # leaves by position, _named_args)
            self.assertEqual([p["paths"] for p in c["params"]], [[[]], [[]], [[]]])
        for inp in recorded["inputs"]:
            (launch,) = inp["launches"]
            self.assertNotIn("capture_error", launch)
            x, y, n = launch["args"]
            # x_ptr is x's data pointer, host code read it: recorded as the tensor x.
            self.assertEqual(
                (x["kind"], x["shape"], x["dtype"]), ("tensor", [128], "float32")
            )
            (r,) = launch["launch_records"]
            self.assertNotIn("jit_params_error", r)
            self.assertEqual(
                r["jit_params"],
                [{"from": ["x_ptr"]}, {"from": ["y_ptr"]}, {"arg": "n", "leaf": "n"}],
            )
            px, py, _ = r["params"]
            self.assertEqual(
                [(c["tensor"], c["match"]) for c in px["fields"][0]["tensor"]],
                [("x_ptr", "exact")],
            )
            if inp["name"] == "exact":
                self.assertEqual((y["kind"], y["shape"]), ("tensor", [256]))
                self.assertEqual(
                    [(c["tensor"], c["match"]) for c in py["fields"][0]["tensor"]],
                    [("y_ptr", "exact")],
                )
            else:
                # 64 bytes into y: an address host code computed, no tensor stands for it.
                self.assertEqual(y, {"kind": "opaque", "type": "_Pointer"})
                self.assertNotIn("tensor", py["fields"][0])

    def test_cuda_placement_device_and_stream_on_the_host(self):
        skip_unless_cute_dsl_loads(self)
        src = Path(tempfile.mkdtemp(prefix="lkv_ptx_capture_src_"))
        (src / "lkv_place_kernels.py").write_text(PLACE_KERNELS)
        case = {
            "name": "place",
            "source": {"package": "lkv_place_kernels.py", "src": str(src)},
            "entry": "lkv_place_kernels:run",
            "builder": f"{src / 'lkv_place_kernels.py'}:args",
            "num_sms": 2,
            "dsl": DSL,
            "inputs": [{"name": "n100", "n": 100}],
        }
        recorded = run_dump(case, src)
        (inp,) = recorded["inputs"]
        self.assertNotIn("host_error", inp)
        (launch,) = inp["launches"]
        self.assertNotIn("capture_error", launch)

    def test_unexact_parameter_names_are_refused(self):
        # (Runs after the dumps above: test methods run in name order.)
        skip_unless_cute_dsl_loads(self)
        from ...frontend.cute import host_patches  # noqa: PLC0415

        m = {"arg": "m", "leaf": "m"}

        def named(traced: dict, pointer: int) -> dict:
            record = {
                "entry": "k",
                "params": [{"i": 0, "bytes": pointer.to_bytes(8, "little").hex()}],
            }
            return host_patches._name_params(record, traced, {"m": 16})

        self.assertEqual(named({"k": [m]}, 16)["jit_params"], [m])
        for traced, pointer, why in (
            ({}, 16, "kernel k was not traced"),
            ({"k": "the reason"}, 16, "the reason"),
            ({"k": []}, 16, "0 kernel parameters traced, 1 in the PTX"),
            ({"k": [m]}, 32, "parameter 0 does not start with the data pointer of m"),
        ):
            r = named(traced, pointer)
            self.assertEqual((r["jit_params"], r["jit_params_error"]), (None, why))

    def test_unmodeled_runtime_functions_stop_the_engine(self):
        # (Runs after the dumps above: test methods run in name order.)
        skip_unless_cute_dsl_loads(self)
        from ...frontend.cute import host_patches  # noqa: PLC0415

        class Engine:
            def raw_register_runtime(self, name, ptr):
                raise AssertionError("nothing is registered when a function is unknown")

        runtime = host_patches._HostRuntime(num_sms=2)
        with self.assertRaisesRegex(
            RuntimeError, r"declares _cudaMalloc, _cudaMemcpy, which"
        ):
            runtime.register(
                Engine(),
                ["_cudaLaunchKernelEx", "printf", "_cudaMalloc", "_cudaMemcpy"],
            )


if __name__ == "__main__":
    unittest.main()
