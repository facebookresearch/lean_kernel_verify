# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""GPU truth for a TMA address computation that wraps modulo 2^64 (KIR change 47: the PTX
translation stops a role where a TMA footprint's arithmetic wraps, a model limit, until
this test shows what the TMA unit does).

    LKV_PTXAS=/path/a/ptxas:/path/b/ptxas python3 -I tests/ptx/test_gpu_tma_wrap.py

Needs libcuda.so.1 of a real driver, a visible sm_100+ GPU and a ptxas in LKV_PTXAS (the
first one is used); skips otherwise. Pure stdlib (ctypes), as tests/ptx/test_gpu_tma_issue.py.

CuTe's ragged descriptors shift a tensor map's base back by 2^30 rows and add 2^30 to the
row coordinate, so for a large row stride the coordinate times the stride, and the base
address, wrap modulo 2^64. One warp's thread 0 issues a 2-D u32 TMA load (box 8 x 1) into
shared memory and copies it out, or a TMA store of eight known words, through a tensor map
of extents (8, 2^31) and row stride S over a buffer X:

  plain    base X, coordinates (0, 0), S = 32: the control;
  product  base X, coordinates (0, 2^30), S = 2^34: the product is 2^64, which is X modulo
           2^64 only if the unit wraps it;
  shifted  base X - 2^30 S modulo 2^64, coordinates (0, 2^30), S = 2^34 + 16 (the ragged
           shift: base and product both wrap, to X).

Each form must read X[0..8) (load) or write X[0..8) and nothing else of X (store). A
failure, a fault or a different result shows the unit does not compute these addresses
modulo 2^64.
"""

import ctypes as C
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

PTXAS = [p for p in os.environ.get("LKV_PTXAS", "").split(os.pathsep) if p]
ROW = 1 << 30
FORMS = {  # name: (base shift in rows, row coordinate, row stride in bytes)
    "plain": (0, 0, 32),
    "product": (0, ROW, 1 << 34),
    "shifted": (ROW, ROW, (1 << 34) + 16),
}
BODY = """
    mov.u32 %r0, %tid.x;
    setp.eq.u32 %p0, %r0, 0;
    setp.lt.u32 %p2, %r0, 8;
    ld.param.u32 %r1, [p_c1];
    ld.param.u64 %rd0, [p_out];
    cvta.to.global.u64 %rd0, %rd0;
    mov.b64 %rd1, tm;
    cvta.param.u64 %rd1, %rd1;
    mov.u32 %r2, smem;
    mov.u32 %r3, mbar;
    mov.u32 %r4, 0;
    shl.b32 %r5, %r0, 2;
    add.u32 %r6, %r2, %r5;
    mul.wide.u32 %rd2, %r0, 4;
    add.u64 %rd3, %rd0, %rd2;
"""
LOAD = (
    BODY
    + """
    @%p0 mbarrier.init.shared::cta.b64 [%r3], 1;
    fence.mbarrier_init.release.cluster;
    bar.sync 0;
    @%p0 mbarrier.arrive.expect_tx.shared::cta.b64 %rd4, [%r3], 32;
    @%p0 cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%r2], [%rd1, {%r4, %r1}], [%r3];
WAIT:
    mbarrier.try_wait.parity.shared::cta.b64 %p1, [%r3], 0;
    @!%p1 bra WAIT;
    @%p2 ld.shared.u32 %r7, [%r6];
    @%p2 st.global.u32 [%rd3], %r7;
    ret;
"""
)
STORE = (
    BODY
    + """
    add.u32 %r7, %r0, 1000;
    @%p2 st.shared.u32 [%r6], %r7;
    fence.proxy.async.shared::cta;
    bar.sync 0;
    @%p0 cp.async.bulk.tensor.2d.global.shared::cta.tile.bulk_group [%rd1, {%r4, %r1}], [%r2];
    @%p0 cp.async.bulk.commit_group;
    @%p0 cp.async.bulk.wait_group 0;
    ret;
"""
)


class _Cuda:
    """The primary context of device 0 (test_gpu_tma_issue.py's, without its kernels)."""

    def __init__(self) -> None:
        self.cu = cu = C.CDLL("libcuda.so.1")
        dev, ctx, mj, mn = C.c_int(), C.c_void_p(), C.c_int(), C.c_int()
        if (cu.cuInit(0) or cu.cuDeviceGet(C.byref(dev), 0)
                or cu.cuDevicePrimaryCtxRetain(C.byref(ctx), dev) or cu.cuCtxSetCurrent(ctx)):  # fmt: skip
            raise OSError("no visible GPU")
        cu.cuDeviceGetAttribute(C.byref(mj), 75, dev)  # compute capability major
        cu.cuDeviceGetAttribute(C.byref(mn), 76, dev)
        self.cc = mj.value * 10 + mn.value
        self.target = f"sm_{self.cc}a"

    def ok(self, rc: int) -> None:
        if rc:
            raise RuntimeError(f"CUDA error {rc}")

    def alloc(self, data: bytes) -> int:
        d = C.c_uint64()
        self.ok(self.cu.cuMemAlloc_v2(C.byref(d), C.c_size_t(len(data))))
        self.ok(self.cu.cuMemcpyHtoD_v2(d, data, C.c_size_t(len(data))))
        return d.value

    def get(self, d: int, n: int) -> list:
        b = (C.c_uint32 * (n // 4))()
        self.ok(self.cu.cuMemcpyDtoH_v2(b, C.c_uint64(d), C.c_size_t(n)))
        return list(b)


def ptxas_cubin(ptxas: str, src: str, target: str) -> bytes:
    with tempfile.TemporaryDirectory() as d:
        (Path(d) / "t.ptx").write_text(src)
        subprocess.run(
            [ptxas, f"-arch={target}", "-o", f"{d}/t.cubin", f"{d}/t.ptx"], check=True
        )
        return (Path(d) / "t.cubin").read_bytes()


def module(target: str) -> str:
    ver = "8.7" if target == "sm_100a" else "8.8"
    head = ("(.param .align 64 .b8 tm[128], .param .u64 p_out, .param .u32 p_c1)\n{\n"
            "    .reg .pred %p<4>;\n    .reg .b32 %r<16>;\n    .reg .b64 %rd<8>;\n"
            "    .shared .align 1024 .b8 smem[128];\n    .shared .align 8 .b64 mbar;\n")  # fmt: skip
    return (f".version {ver}\n.target {target}\n.address_size 64\n"
            f".visible .entry wrap_load{head}{LOAD}}}\n"
            f".visible .entry wrap_store{head}{STORE}}}\n")  # fmt: skip


class TmaWrapTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        if not PTXAS:
            raise unittest.SkipTest("no compiler: LKV_PTXAS")
        try:
            cls.cu = _Cuda()
        except (OSError, AttributeError) as e:
            raise unittest.SkipTest(f"no CUDA driver with a visible GPU ({e})")
        if cls.cu.cc < 100:
            raise unittest.SkipTest(f"{cls.cu.target}: needs sm_100 or later")

    def tmap(self, base: int, stride: int) -> "C.Array[C.c_uint8]":
        """A 2-D u32 tiled CUtensorMap of extents (8, 2^31), row stride `stride` bytes,
        box 8 x 1, no swizzle, at global address `base` (modulo 2^64)."""
        cu = self.cu
        buf = (C.c_uint8 * 192)()
        at = C.addressof(buf) + (-C.addressof(buf)) % 64
        U64, U32 = C.c_uint64, C.c_uint32
        cu.ok(cu.cu.cuTensorMapEncodeTiled(
            C.c_void_p(at), 2, U32(2), C.c_void_p(base % (1 << 64)), (U64 * 2)(8, 1 << 31),
            (U64 * 1)(stride), (U32 * 2)(8, 1), (U32 * 2)(1, 1), 0, 0, 0, 0))  # fmt: skip
        return (C.c_uint8 * 128).from_buffer_copy(C.string_at(at, 128))

    def launch(
        self, mod: "C.c_void_p", name: str, tm: "C.Array[C.c_uint8]", out: int, c1: int
    ) -> None:
        cu = self.cu
        f = C.c_void_p()
        cu.ok(cu.cu.cuModuleGetFunction(C.byref(f), mod, name.encode()))
        args = [tm, C.c_uint64(out), C.c_uint32(c1)]
        ptrs = (C.c_void_p * 3)(*[C.cast(C.pointer(x), C.c_void_p) for x in args])
        cu.ok(cu.cu.cuLaunchKernel(f, 1, 1, 1, 32, 1, 1, 0, None, ptrs, None))
        cu.ok(cu.cu.cuCtxSynchronize())

    def test_wrapped_addresses(self) -> None:
        cu = self.cu
        cubin = ptxas_cubin(PTXAS[0], module(cu.target), cu.target)
        mod = C.c_void_p()
        cu.ok(cu.cu.cuModuleLoadData(C.byref(mod), cubin))
        words = list(range(1, 65))
        try:
            for form, (shift, c1, stride) in FORMS.items():
                with self.subTest(form=form, op="load"):
                    x = cu.alloc(b"".join(w.to_bytes(4, "little") for w in words))
                    out = cu.alloc(bytes(64))
                    try:
                        self.launch(mod, "wrap_load", self.tmap(x - shift * stride, stride),
                                    out, c1)  # fmt: skip
                        self.assertEqual(cu.get(out, 32), words[:8])
                    finally:
                        for d in (x, out):
                            cu.cu.cuMemFree_v2(C.c_uint64(d))
                with self.subTest(form=form, op="store"):
                    x = cu.alloc(bytes(256))
                    out = cu.alloc(bytes(64))
                    try:
                        self.launch(mod, "wrap_store", self.tmap(x - shift * stride, stride),
                                    out, c1)  # fmt: skip
                        self.assertEqual(
                            cu.get(x, 256), [1000 + t for t in range(8)] + [0] * 56
                        )
                    finally:
                        for d in (x, out):
                            cu.cu.cuMemFree_v2(C.c_uint64(d))
        finally:
            cu.cu.cuModuleUnload(mod)
        print(f"tma wrap: {cu.target}, ptxas {PTXAS[0]}: every form reads and writes X[0..8)",
              file=sys.stderr)  # fmt: skip


if __name__ == "__main__":
    unittest.main()
