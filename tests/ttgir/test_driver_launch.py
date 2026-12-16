# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Launches of warmup kernels that host code makes itself, and the driver's occupancy
queries (frontend/ttgir/capture.py, occupancy.py).

    buck2 test fbcode//lean_kernel_verify/tests/ttgir:test_driver_launch

Each test writes a kernel module plus its host functions into a temporary source tree,
runs the real dump (CPU host run, launch capture, compile for sm_100) and checks dump.json
and what to_kir makes of it:

* host code that compiles a kernel with `warmup`, asks the driver how many clusters fit
  (`cuOccupancyMaxActiveClusters` through ctypes) and then launches the kernel itself,
  through its launcher (`kernel[grid](...)`) or the driver's C launcher
  (`driver.active.utils.launch`, with the descriptor encoded by `make_tensordesc_arg`):
  the launch is recorded exactly as the same launch through JITFunction.run is (same
  specialization, arguments and LaunchRecord), the query is answered for the modeled GPU
  (num_sms SMs, the CTAs per SM the kernel's resources allow) and recorded, and an answer
  too small for the grid takes the host's other path;
* a driver launch the dump cannot map back to what Triton's launcher would pass fails the
  dump: a pointer no CUDA tensor's data_ptr() gave, a CUtensorMap encoded with another
  box, another kernel's signature metadata, a pointer the warmup's specialization
  (16-byte divisibility) does not fit;
* a driver launch of a TLX kernel translates to KIR.
"""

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

from ...frontend import kir as kir_contract
from ...frontend.ttgir import dump, to_kir

MODULE = "lkv_driver_launch"

KERNELS = """
import ctypes

import triton
import triton.language as tl
import triton.language.extra.tlx as tlx
from triton import knobs
from triton.backends.nvidia.driver import make_tensordesc_arg
from triton.tools.tensor_descriptor import TensorDescriptor


@triton.jit
def tma_copy(in_desc, out_ptr, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    x = in_desc.load([pid * BLOCK, 0])
    offs = (pid * BLOCK + tl.arange(0, BLOCK))[:, None] * 64 + tl.arange(0, 64)[None, :]
    tl.store(out_ptr + offs, x, mask=offs < n)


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


class _Attr(ctypes.Structure):  # CUlaunchAttribute
    _fields_ = [("id", ctypes.c_int), ("pad", ctypes.c_char * 4),
                ("dims", ctypes.c_uint * 3), ("rest", ctypes.c_char * 52)]


class _Cfg(ctypes.Structure):  # CUlaunchConfig
    _fields_ = [("grid", ctypes.c_uint * 3), ("block", ctypes.c_uint * 3),
                ("shared", ctypes.c_uint), ("stream", ctypes.c_void_p),
                ("attrs", ctypes.POINTER(_Attr)), ("num_attrs", ctypes.c_uint)]


def clusters(kern, n_ctas, cluster):
    kern._init_handles()
    attr = _Attr(id=4)  # CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION
    attr.dims[:] = (cluster, 1, 1)
    cfg = _Cfg((n_ctas, 1, 1), (32 * kern.metadata.num_warps, 1, 1),
               kern.metadata.shared, None, ctypes.pointer(attr), 1)
    n = ctypes.c_int(-1)
    err = ctypes.CDLL("libcuda.so.1").cuOccupancyMaxActiveClusters(
        ctypes.byref(n), ctypes.c_void_p(kern.function), ctypes.byref(cfg))
    assert err == 0, err
    return n.value


def _driver(kern, grid, params, run=None):
    run = run or kern.run
    stream = triton.runtime.driver.active.get_current_stream(0)
    triton.runtime.driver.active.utils.launch(
        grid, 1, 1, stream, kern.function, run.launch_cooperative_grid, run.launch_pdl,
        kern.packed_metadata, kern.launch_metadata((grid, 1, 1), stream),
        knobs.runtime.launch_enter_hook, knobs.runtime.launch_exit_hook, None, None,
        run.arg_annotations, run.kernel_signature, run.auto_tma_recipes, params)


def run_copy(x, out, n_ctas=4, how="driver", jit_too=False, misuse=None):
    desc = TensorDescriptor.from_tensor(x, [32, 64])
    kern = tma_copy.warmup(desc, out, out.numel(), grid=(n_ctas,), BLOCK=32, num_warps=4)
    if clusters(kern, n_ctas, 1) < n_ctas:  # the host's other path
        tma_copy[(n_ctas,)](desc, out, out.numel(), BLOCK=32)
        return
    if jit_too:  # the same launch through JITFunction.run first
        tma_copy[(n_ctas,)](desc, out, out.numel(), BLOCK=32)
    if how == "compiled_kernel":
        kern[(n_ctas, 1, 1)](desc, out, out.numel(), 32)
        return
    meta = kern.metadata.tensordesc_meta[0]
    if misuse == "box":
        meta = {**meta, "block_size": [16, 64]}
    ptr = out.data_ptr() + 128 if misuse == "computed" else out.data_ptr()
    if misuse == "unaligned":  # 2 bytes into out (kept alive: a live tensor's pointer)
        view = out.view(-1)[1:]
        ptr = view.data_ptr()
    params = [*make_tensordesc_arg(desc, meta, None), ptr, out.numel(), 32]
    run = probe.warmup(x, 1, grid=(1,), BLOCK=128).run if misuse == "signature" else None
    _driver(kern, n_ctas, params, run)


def run_bound(x, out, how, n_ctas=4, misuse=None):
    # A host that keeps what a launch returns, the compiled kernel, to launch it directly
    # later: through its runner, or through its launcher (as a host binding its own
    # launch function does)
    desc = TensorDescriptor.from_tensor(x, [32, 64])
    kern = tma_copy[(n_ctas,)](desc, out, out.numel(), BLOCK=32)
    dst = out.view(-1)[1:] if misuse == "unaligned" else out
    if how == "subscript":
        kern[(n_ctas, 1, 1)](desc, dst, out.numel(), 32)
        return
    kern._init_handles()
    kern.run(n_ctas, 1, 1, 0, kern.function, kern.packed_metadata, None, None, None,
             desc, dst, out.numel(), 32)  # fmt: skip


def run_probe(x, BLOCK=128):
    grid = triton.cdiv(x.numel(), BLOCK)
    kern = probe.warmup(x, x.numel(), grid=(grid,), BLOCK=BLOCK)
    assert clusters(kern, grid, 1) >= grid
    _driver(kern, grid, [x.data_ptr(), x.numel(), BLOCK])
"""


def case(root: Path, entry: str, kernel: str, args: dict, num_sms: int = 8, name: str = "") -> dict:  # fmt: skip
    return {
        "name": f"test_driver_{entry}{name}",
        "src_root": str(root),
        "module": MODULE,
        "entry": entry,
        "kernel": kernel,
        "num_sms": num_sms,
        "intended_writes": {"out_ptr" if kernel == "tma_copy" else "x_ptr": "all"},
        "inputs": [{"name": "in0", "args": args}],
    }


COPY = {
    "x": {"dtype": "float16", "shape": [128, 64]},
    "out": {"dtype": "float16", "shape": [128, 64]},
}


class DriverLaunchTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.root = Path(tempfile.mkdtemp(prefix="lkv_driver_src_"))
        cls.out = Path(tempfile.mkdtemp(prefix="lkv_driver_out_"))
        (cls.root / f"{MODULE}.py").write_text(textwrap.dedent(KERNELS))

    @classmethod
    def tearDownClass(cls) -> None:
        shutil.rmtree(cls.root)
        shutil.rmtree(cls.out)

    def dump(self, c: dict) -> dict:
        return dump.run(c, self.out / c["name"])

    def test_launches_by_host_code_are_recorded_as_jit_launches(self) -> None:
        for how in ("driver", "compiled_kernel"):
            with self.subTest(how=how):
                c = case(self.root, "run_copy", "tma_copy",
                         {**COPY, "how": how, "jit_too": True}, name=f"_{how}")  # fmt: skip
                d = self.dump(c)
                jit, own = d["inputs"][0]["launches"]
                self.assertNotIn("via", jit)
                self.assertEqual(own["via"], how)
                # the same launch: specialization, arguments and LaunchRecord
                for k in ("spec", "grid", "args", "launch", "config"):
                    self.assertEqual(own[k], jit[k], k)
                # it may write what the JIT launch wrote: tracked as for any launch
                self.assertEqual(list(own["stale"]), ["out_ptr"])

    def test_the_kernel_a_launch_returns_launches_as_a_warmup_kernel(self) -> None:
        for how in ("subscript", "run"):
            with self.subTest(how=how):
                c = case(self.root, "run_bound", "tma_copy", {**COPY, "how": how},
                         name=f"_{how}")  # fmt: skip
                jit, own = self.dump(c)["inputs"][0]["launches"]
                self.assertNotIn("via", jit)
                self.assertEqual(own["via"], "compiled_kernel")
                for k in ("spec", "grid", "args", "launch", "config"):
                    self.assertEqual(own[k], jit[k], k)
        # arguments the compiled kernel was not specialized for fail the dump
        c = case(self.root, "run_bound", "tma_copy",
                 {**COPY, "how": "run", "misuse": "unaligned"}, name="_unaligned")  # fmt: skip
        with self.assertRaisesRegex(RuntimeError, "specialize the kernel otherwise"):
            self.dump(c)

    def test_occupancy_queries_are_answered_for_the_modeled_gpu(self) -> None:
        d = self.dump(case(self.root, "run_copy", "tma_copy", COPY, num_sms=8))
        (q,) = d["inputs"][0]["host_queries"]
        self.assertEqual(q["call"], "cuOccupancyMaxActiveClusters")
        self.assertEqual((q["block"], q["cluster"]), (128, [1, 1, 1]))
        model = q["model"]
        self.assertEqual((model["num_sms"], model["target"]), (8, "sm_100"))
        # 128 threads per CTA, 2048 per SM: 16 CTAs; registers and shared memory allow more
        self.assertEqual((model["ctas_per_sm"], model["limited_by"]), (16, "threads"))
        self.assertGreater(model["registers"], 0)
        self.assertEqual(q["answer"], 8 * 16)
        (la,) = d["inputs"][0]["launches"]
        self.assertEqual(la["via"], "driver")
        # 40 CTAs on 2 SMs (32 at once): the host takes its other path, a JIT launch
        c = case(self.root, "run_copy", "tma_copy", {**COPY, "n_ctas": 40}, num_sms=2,
                 name="_small")  # fmt: skip
        d = self.dump(c)
        self.assertEqual(d["inputs"][0]["host_queries"][0]["answer"], 32)
        (la,) = d["inputs"][0]["launches"]
        self.assertNotIn("via", la)

    def test_driver_launches_the_dump_cannot_map_back_fail(self) -> None:
        for misuse, msg in (
            ("computed", r"pointer argument out_ptr is 0x[0-9a-f]+, the data pointer of no CUDA tensor"),
            ("box", r"driver launch parameter in_desc is .*Triton's launcher would pass"),
            ("signature", r"whose \['arg_annotations', 'kernel_signature'\] are not the kernel's own"),
            ("unaligned", r"specialize the kernel otherwise than its warmup"),
        ):  # fmt: skip
            with self.subTest(misuse=misuse):
                c = case(self.root, "run_copy", "tma_copy", {**COPY, "misuse": misuse},
                         name=f"_{misuse}")  # fmt: skip
                with self.assertRaisesRegex(RuntimeError, msg):
                    self.dump(c)

    def test_a_driver_launch_translates(self) -> None:
        c = case(self.root, "run_probe", "probe",
                 {"x": {"dtype": "float32", "shape": [300]}})  # fmt: skip
        d = self.dump(c)
        (la,) = d["inputs"][0]["launches"]
        self.assertEqual((la["via"], la["grid"]), ("driver", [3, 1, 1]))
        (kir,) = to_kir.translate(self.out / c["name"] / "dump.json", c).values()
        self.assertIsInstance(kir, dict, kir)
        self.assertEqual(kir_contract.validate(kir), [])
        self.assertEqual(kir["case"]["inputs"][0]["grid"], [3, 1, 1])


if __name__ == "__main__":
    unittest.main()
