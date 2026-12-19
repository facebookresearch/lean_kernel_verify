# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""GPU truth for the tcgen05.mma numeric contracts (references/numerics_contracts.md,
"Tensor-core MMA"): the model tests/ptx/mma_model.py with the rules of
frontend/ptx/numeric_contracts_mma.json must give every D word a real tcgen05.mma gives,
bit for bit.

    LKV_PTXAS=/path/a/ptxas:/path/b/ptxas python3 -I tests/ptx/test_gpu_mma_numerics.py

Needs libcuda.so.1 of a real driver, a visible sm_100 / sm_103 GPU and at least one ptxas
(LKV_PTXAS, os.pathsep-separated); skips otherwise. Every CUDA call runs in a forked child
(a fault ends the CUDA context it happens in, and none survives a fork).

The kernel (one CTA of 128 threads per job): the job's A and B tiles, already in the
K-major SWIZZLE_NONE layout, are copied to shared memory; C (128 lanes x N words) and the
scale factors are written into tensor memory with tcgen05.st; thread 0 issues the job's
MMAs (cta_group::1, A and B from shared memory, one instruction descriptor and
enable_input_d per MMA), commits to an mbarrier, and all threads read D back with
tcgen05.ld.

Per configuration (kind, operand, D and scale formats: `configs`): exact jobs (small
values every rule adds exactly: the operand, accumulator and scale layouts, M = 64,
chains, enable_input_d), the targeted vectors (`targeted*`: one rule parameter decides
each D word) and random chains of 3 MMAs. With the first compiler every D word must be the
model's, with the others the first one's. Also: the same words in five CTAs, in a second
launch, with N = 64 and with M = 64; the unsupported forms (UNSUPPORTED) fail; the table
has a rule of every configuration for the GPU's target and each compiler (a toolchain bump
fails here first). LKV_MMA_EXPLORE=1 adds the measurement report: per configuration the
mismatches and each neighbouring rule's score on the targeted vectors (`LKVMMA {json}`
lines).
"""

import ctypes as C
import hashlib
import json
import multiprocessing
import os
import random
import re
import subprocess
import sys
import tempfile
import unittest
from fractions import Fraction
from pathlib import Path
from types import ModuleType

if __package__ in (None, ""):
    sys.dont_write_bytecode = True
    _root = ModuleType("lkv_root")
    _root.__path__ = [str(Path(__file__).resolve().parents[2])]
    sys.modules["lkv_root"] = _root
    __package__ = "lkv_root.tests.ptx"  # noqa: A001

from ...frontend.ptx import numeric_contracts as nc, tma  # noqa: E402
from . import mma_model as M  # noqa: E402

PTXAS = [p for p in os.environ.get("LKV_PTXAS", "").split(os.pathsep) if p]

# variant: (PTX kind and qualifiers, K, elements per scale factor or None); the scale_vec
# spellings of the block sizes (.block32 / .block16 in newer PTX), which every ptxas takes
VARIANTS = {
    "f16": ("kind::f16", 16, None),
    "tf32": ("kind::tf32", 8, None),
    "f8f6f4": ("kind::f8f6f4", 32, None),
    "i8": ("kind::i8", 32, None),
    "mxf8f6f4": ("kind::mxf8f6f4.block_scale.scale_vec::1X", 32, 32),
    "mxf4": ("kind::mxf4.block_scale.scale_vec::2X", 64, 32),
    "mxf4nvf4.b32": ("kind::mxf4nvf4.block_scale.scale_vec::2X", 64, 32),
    "mxf4nvf4.b16": ("kind::mxf4nvf4.block_scale.scale_vec::4X", 64, 16),
}
# instruction-descriptor format codes (A / B bits 7-12, D bits 4-5, scale bit 23)
AB_CODE = {
    "f16": {"f16": 0, "bf16": 1},
    "tf32": {"tf32": 2},
    "f8f6f4": {"e4m3": 0, "e5m2": 1, "e2m3": 3, "e3m2": 4, "e2m1": 5},
    "i8": {"u8": 0, "s8": 1},
    "mxf4": {"e2m1": 1},
}
D_CODE = {"f16": 0, "f32": 1, "s32": 2}
STEP_BYTES = 12288  # per MMA: A image (128 rows x 32 B) + B image (256 rows x 32 B)
A_BYTES = 4096
SF0 = 256  # first TMEM column of the scale factors: step s at SF0 + 12 s (A), + 4 (B)


def ab_code(variant: str, fmt: str) -> int:
    v = variant.split(".")[0]
    v = {"mxf8f6f4": "f8f6f4", "mxf4nvf4": "mxf4"}.get(v, v)
    return AB_CODE[v][fmt]


def idesc(variant: str, a: str, b: str, d: str, m: int, n: int, scale: str | None = None,
          sat: bool = False, sf_ids: tuple = (0, 0)) -> int:  # fmt: skip
    """The 32-bit instruction descriptor (dense, K-major A and B, no negation)."""
    w = ab_code(variant, a) << 7 | ab_code(variant, b) << 10 | (n >> 3) << 17
    w |= (m >> 4) << 24
    if VARIANTS[variant][
        2
    ]:  # block-scaled: SFB id bits 4-5, scale format 23, SFA id 29-30
        return w | sf_ids[1] << 4 | int(scale == "ue8m0") << 23 | sf_ids[0] << 29
    return w | int(sat) << 3 | D_CODE[d] << 4


# ------------------------------------------------------------------------- layouts
def row_bytes(variant: str, fmt: str, codes: list) -> bytes:
    """The 32 bytes of one K-major row of one MMA, in K order (bytes 0-15 the first core
    matrix, 16-31 the second): 16- and 32-bit elements little-endian; 8-bit one byte each;
    for kind::f8f6f4 FP6 / FP4, 16 elements per 16 bytes, an LSB-first bit stream in the
    first 12 / 8 bytes; for kind::mxf4 / mxf4nvf4, 64 E2M1 packed, low nibble first."""
    bits = M.BITS[fmt]
    if variant.startswith("mxf4"):
        out = bytearray(32)
        for k, c in enumerate(codes):
            out[k // 2] |= (c & 0xF) << (4 * (k % 2))
        return bytes(out)
    if bits >= 8:
        return b"".join(c.to_bytes(bits // 8, "little") for c in codes)
    out = b""
    for h in range(2):
        v = sum(
            (c & ((1 << bits) - 1)) << (bits * i)
            for i, c in enumerate(codes[16 * h : 16 * h + 16])
        )
        out += v.to_bytes(2 * bits, "little") + bytes(16 - 2 * bits)
    return out


def tile_image(variant: str, fmt: str, rows: list, nrows: int) -> bytes:
    """K-major SWIZZLE_NONE image of `rows` (lists of K codes) in nrows x 32 bytes: core
    matrices of 8 rows x 16 bytes, the two of a row group LBO = 128 bytes apart, row groups
    SBO = 256 bytes apart."""
    img = bytearray(32 * nrows)
    for r, codes in enumerate(rows):
        rb = row_bytes(variant, fmt, codes)
        base = (r % 8) * 16 + (r // 8) * 256
        img[base : base + 16] = rb[:16]
        img[base + 128 : base + 144] = rb[16:]
    return bytes(img)


def lane_of(m_dim: int, m: int) -> int:
    """The TMEM lane of D row m (cta_group::1): M = 128 row m; M = 64 the first 16 lanes of
    each lane quarter."""
    return m if m_dim == 128 else 32 * (m // 16) + m % 16


def sf_image(codes: list, per_word: int, ncols: int, sf_id: int = 0) -> list:
    """128 lanes x ncols words of a scale-factor matrix: row r (a D row for SFA, a D column
    for SFB) is at lane r % 32 of every lane quarter, column r // 32; the scales of its K
    blocks are bytes sf_id, sf_id + 1, ... of the word."""
    words = [[0] * ncols for _ in range(128)]
    for r, blocks in enumerate(codes):
        w = 0
        for j, c in enumerate(blocks[:per_word]):
            w |= (c & 0xFF) << (8 * (sf_id + j))
        for q in range(4):
            words[32 * q + r % 32][r // 32] = w
    return words


# ----------------------------------------------------------------------------- PTX
def kernel(name: str, variant: str, steps: int, nc: int, has_c: bool) -> str:
    """The probe kernel (module docstring): `steps` MMAs of `variant`, D 128 lanes x nc
    TMEM words; p_steps holds (idesc, enable_input_d) per MMA."""
    ptx_kind, _, vec = VARIANTS[variant]
    ncols = 512 if vec else max(32, 1 << (nc - 1).bit_length())
    L = []
    e = L.append
    e("mov.u32 %r0, %tid.x;")
    e("shr.u32 %r1, %r0, 5;")
    e("mov.u32 %r3, %ctaid.x;")
    for i, p in enumerate(("p_ab", "p_c", "p_sfa", "p_sfb", "p_steps", "p_d")):
        e(f"ld.param.u64 %rd{i}, [{p}];")
        e(f"cvta.to.global.u64 %rd{i}, %rd{i};")
    e("mov.u32 %r10, smem;")
    e("add.u32 %r10, %r10, 1023;")
    e("and.b32 %r10, %r10, -1024;")
    e("mov.u32 %r11, tslot;")
    e("mov.u32 %r12, mbar;")
    e("setp.eq.u32 %p0, %r1, 0;")
    e("setp.eq.u32 %p2, %r0, 0;")
    e("@!%p0 bra ALLOCATED;")
    e(f"tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%r11], {ncols};")
    e("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;")
    e("ALLOCATED:")
    e(f"mul.wide.u32 %rd10, %r3, {steps * STEP_BYTES};")
    e("add.u64 %rd10, %rd0, %rd10;")
    e("shl.b32 %r21, %r0, 4;")
    e("mov.u32 %r20, 0;")
    e("COPY:")
    e("add.u32 %r22, %r20, %r21;")
    e("cvt.u64.u32 %rd11, %r22;")
    e("add.u64 %rd12, %rd10, %rd11;")
    e("ld.global.v4.u32 {%r23, %r24, %r25, %r26}, [%rd12];")
    e("add.u32 %r27, %r10, %r22;")
    e("st.shared.v4.u32 [%r27], {%r23, %r24, %r25, %r26};")
    e("add.u32 %r20, %r20, 2048;")
    e(f"setp.lt.u32 %p1, %r20, {steps * STEP_BYTES};")
    e("@%p1 bra COPY;")
    e("fence.proxy.async.shared::cta;")
    e("@%p2 mbarrier.init.shared::cta.b64 [%r12], 1;")
    e("fence.mbarrier_init.release.cluster;")
    e("bar.sync 0;")
    e("ld.shared.u32 %r13, [%r11];")
    e("shl.b32 %r30, %r1, 21;")  # this warp's lane quarter: lanes 32 w.. (lane << 16)
    e("add.u32 %r31, %r13, %r30;")
    e("mad.lo.u32 %r32, %r3, 128, %r0;")  # cta * 128 + TMEM lane

    def st_words(base: str, col: int, n: int) -> None:
        regs = [f"%r{40 + j}" for j in range(n)]
        for j in range(0, n, 4):
            e(f"ld.global.v4.u32 {{{', '.join(regs[j : j + 4])}}}, [{base}+{4 * j}];")
        e(f"add.u32 %r48, %r31, {col};")
        e(f"tcgen05.st.sync.aligned.32x32b.x{n}.b32 [%r48], {{{', '.join(regs)}}};")

    if has_c:
        e(f"mul.wide.u32 %rd20, %r32, {4 * nc};")
        e("add.u64 %rd20, %rd1, %rd20;")
        for c0 in range(0, nc, 8):
            e(f"add.u64 %rd23, %rd20, {4 * c0};")
            st_words("%rd23", c0, 8)
    if vec:  # SFA image [cta][step][128 lanes][4 words], SFB [cta][step][128][8]
        e(f"mul.lo.u32 %r33, %r3, {steps};")
        for s in range(steps):
            e(f"add.u32 %r34, %r33, {s};")
            e("mad.lo.u32 %r35, %r34, 128, %r0;")
            e("mul.wide.u32 %rd21, %r35, 16;")
            e("add.u64 %rd21, %rd2, %rd21;")
            st_words("%rd21", SF0 + 12 * s, 4)
            e("mul.wide.u32 %rd22, %r35, 32;")
            e("add.u64 %rd22, %rd3, %rd22;")
            st_words("%rd22", SF0 + 12 * s + 4, 8)
    e("tcgen05.wait::st.sync.aligned;")
    e("tcgen05.fence::before_thread_sync;")
    e("bar.sync 0;")
    e("@!%p2 bra ISSUED;")
    e("tcgen05.fence::after_thread_sync;")
    for s in range(steps):
        e(f"ld.global.v2.u32 {{%r50, %r51}}, [%rd4+{8 * s}];")
        e("setp.ne.u32 %p3, %r51, 0;")
        for rd, off in ((30, 0), (31, A_BYTES)):
            # smem descriptor: start >> 4, LBO 128 B >> 4, SBO 256 B >> 4, version 1
            # (bit 46), SWIZZLE_NONE
            e(f"add.u32 %r52, %r10, {s * STEP_BYTES + off};")
            e("shr.u32 %r52, %r52, 4;")
            e("and.b32 %r52, %r52, 16383;")
            e(f"or.b32 %r52, %r52, {8 << 16};")
            e(f"mov.b64 %rd{rd}, {{%r52, {16 | (1 << 14)}}};")
        if vec:
            e(f"add.u32 %r53, %r13, {SF0 + 12 * s};")
            e(f"add.u32 %r54, %r13, {SF0 + 12 * s + 4};")
            e(f"tcgen05.mma.cta_group::1.{ptx_kind} [%r13], %rd30, %rd31, %r50, [%r53], [%r54], %p3;")  # fmt: skip
        else:
            e(f"tcgen05.mma.cta_group::1.{ptx_kind} [%r13], %rd30, %rd31, %r50, %p3;")
    e("tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%r12];")
    e("ISSUED:")
    e("WAIT:")
    e("mbarrier.try_wait.parity.shared::cta.b64 %p4, [%r12], 0;")
    e("@!%p4 bra WAIT;")
    e("tcgen05.fence::after_thread_sync;")
    e(f"mul.wide.u32 %rd40, %r32, {4 * nc};")
    e("add.u64 %rd40, %rd5, %rd40;")
    regs = [f"%r{60 + j}" for j in range(8)]
    for c0 in range(0, nc, 8):
        e(f"add.u32 %r59, %r31, {c0};")
        e(f"tcgen05.ld.sync.aligned.32x32b.x8.b32 {{{', '.join(regs)}}}, [%r59];")
        e("tcgen05.wait::ld.sync.aligned;")
        e(f"st.global.v4.u32 [%rd40+{4 * c0}], {{{', '.join(regs[:4])}}};")
        e(f"st.global.v4.u32 [%rd40+{4 * c0 + 16}], {{{', '.join(regs[4:])}}};")
    e("tcgen05.fence::before_thread_sync;")
    e("bar.sync 0;")
    e("@!%p0 bra DONE;")
    e(f"tcgen05.dealloc.cta_group::1.sync.aligned.b32 %r13, {ncols};")
    e("DONE:")
    e("ret;")
    body = "\n    ".join(L)
    return f"""
.visible .entry {name}(.param .u64 p_ab, .param .u64 p_c, .param .u64 p_sfa,
    .param .u64 p_sfb, .param .u64 p_steps, .param .u64 p_d)
{{
    .reg .pred %p<8>;
    .reg .b32 %r<80>;
    .reg .b64 %rd<48>;
    .shared .align 8 .b64 mbar;
    .shared .align 4 .b32 tslot;
    {body}
}}
"""


def kname(variant: str, steps: int, nc: int, has_c: bool) -> str:
    return f"mma_{variant.replace('.', '_')}_s{steps}_n{nc}_{'c' if has_c else 'z'}"


def module(target: str, keys: list) -> str:
    """PTX of the kernels for keys (variant, steps, nc, has_c): version 8.7 for sm_100a
    (ptxas 12.8 on), 8.8 for sm_103a (which 8.8 introduced)."""
    ks = "".join(kernel(kname(*k), *k) for k in sorted(set(keys)))
    ver = "8.7" if target == "sm_100a" else "8.8"
    return (f".version {ver}\n.target {target}\n.address_size 64\n"
            f".extern .shared .align 1024 .b8 smem[];\n{ks}")  # fmt: skip


def ptxas_cubin(ptxas: str, src: str, target: str) -> bytes:
    with tempfile.TemporaryDirectory() as d:
        (Path(d) / "t.ptx").write_text(src)
        subprocess.run(
            [ptxas, f"-arch={target}", "-o", f"{d}/t.cubin", f"{d}/t.ptx"],
            check=True,
            capture_output=True,
        )
        return (Path(d) / "t.cubin").read_bytes()


# -------------------------------------------------------------------------- jobs
class Job:
    """One CTA: `steps` MMAs of one configuration. Each step is a dict with A (M lists of
    K codes), B (N lists of K codes), SFA / SFB (per row the codes of its K blocks;
    block-scaled kinds only) and en (enable_input_d); C is M x N accumulator words or
    None (then the first step must not enable D)."""

    def __init__(self, variant, a, b, d, m, n, steps, c=None, scale=None, sat=False):
        self.variant, self.a, self.b, self.d = variant, a, b, d
        self.m, self.n, self.steps, self.c = m, n, steps, c
        self.scale, self.sat = scale, sat
        self.vecs: list = []  # the targeted vectors on the diagonal (jobs_of)

    def config(self) -> tuple:
        return (self.variant, self.a, self.b, self.d, self.m, self.n, self.scale, self.sat,
                tuple(bool(s["en"]) for s in self.steps), self.c is not None)  # fmt: skip

    def key(self) -> tuple:
        return (self.variant, len(self.steps), max(8, self.n), self.c is not None)

    def expect(self, rule: dict, i: int, j: int) -> int:
        vec = VARIANTS[self.variant][2]
        st = []
        for s in self.steps:
            sfa = s["SFA"][i] if vec else ()
            sfb = s["SFB"][j] if vec else ()
            st.append((s["A"][i], s["B"][j], sfa, sfb, s["en"]))
        return M.chain(rule, st, None if self.c is None else self.c[i][j])


def _buffers(jobs: list) -> dict:
    """The kernel's input bytes for a launch of jobs (one config)."""
    j0 = jobs[0]
    nc = max(8, j0.n)
    vec = VARIANTS[j0.variant][2]
    ab, cw, sfa, sfb = bytearray(), [], [], []
    per = 2 if vec == 32 and VARIANTS[j0.variant][1] == 64 else (4 if vec == 16 else 1)
    for jb in jobs:
        for s in jb.steps:
            ab += tile_image(jb.variant, jb.a, s["A"], 128)
            ab += tile_image(jb.variant, jb.b, s["B"], 256)
            if vec:
                sfa += sum(sf_image(s["SFA"], per, 4), [])
                sfb += sum(sf_image(s["SFB"], per, 8), [])
        img = [[0] * nc for _ in range(128)]
        if jb.c is not None:
            for i in range(jb.m):
                img[lane_of(jb.m, i)][: jb.n] = jb.c[i]
        cw += sum(img, [])
    words = [
        idesc(j0.variant, j0.a, j0.b, j0.d, j0.m, j0.n, j0.scale, j0.sat)
        for _ in j0.steps
    ]
    st = sum(([w, int(bool(s["en"]))] for w, s in zip(words, j0.steps)), [])
    pack = lambda ws: b"".join((w & 0xFFFFFFFF).to_bytes(4, "little") for w in ws)  # noqa: E731
    return {"ab": bytes(ab), "c": pack(cw), "sfa": pack(sfa or [0]), "sfb": pack(sfb or [0]),
            "steps": pack(st), "d": 128 * nc * 4 * len(jobs)}  # fmt: skip


# ---------------------------------------------------------------------------- driver
class _Cuda:
    def __init__(self):
        self.cu = cu = C.CDLL("libcuda.so.1")
        dev, ctx, mj, mn = C.c_int(), C.c_void_p(), C.c_int(), C.c_int()
        if (cu.cuInit(0) or cu.cuDeviceGet(C.byref(dev), 0)
                or cu.cuDevicePrimaryCtxRetain(C.byref(ctx), dev) or cu.cuCtxSetCurrent(ctx)):  # fmt: skip
            raise OSError("no visible GPU")
        cu.cuDeviceGetAttribute(C.byref(mj), 75, dev)
        cu.cuDeviceGetAttribute(C.byref(mn), 76, dev)
        self.cc = mj.value * 10 + mn.value
        name = C.create_string_buffer(256)
        cu.cuDeviceGetName(name, 256, dev)
        self.name = name.value.decode()

    def ok(self, rc):
        if rc:
            raise RuntimeError(f"CUDA error {rc}")

    def alloc(self, data: bytes | int) -> int:
        n = data if isinstance(data, int) else len(data)
        d = C.c_uint64()
        self.ok(self.cu.cuMemAlloc_v2(C.byref(d), C.c_size_t(max(n, 16))))
        if not isinstance(data, int):
            self.ok(self.cu.cuMemcpyHtoD_v2(d, data, C.c_size_t(n)))
        return d.value

    def launch(self, mod, name: str, bufs: dict, ctas: int, steps: int) -> bytes:
        f = C.c_void_p()
        self.ok(self.cu.cuModuleGetFunction(C.byref(f), mod, name.encode()))
        smem = steps * STEP_BYTES + 1024
        self.ok(self.cu.cuFuncSetAttribute(f, 8, smem))
        ptrs = {k: self.alloc(bufs[k]) for k in ("ab", "c", "sfa", "sfb", "steps", "d")}
        try:
            args = [
                C.c_uint64(ptrs[k]) for k in ("ab", "c", "sfa", "sfb", "steps", "d")
            ]
            pp = (C.c_void_p * 6)(*[C.cast(C.pointer(x), C.c_void_p) for x in args])
            self.ok(
                self.cu.cuLaunchKernel(f, ctas, 1, 1, 128, 1, 1, smem, None, pp, None)
            )
            self.ok(self.cu.cuCtxSynchronize())
            out = (C.c_uint8 * bufs["d"])()
            self.ok(
                self.cu.cuMemcpyDtoH_v2(
                    out, C.c_uint64(ptrs["d"]), C.c_size_t(bufs["d"])
                )
            )
            return bytes(out)
        finally:
            for p in ptrs.values():
                self.cu.cuMemFree_v2(C.c_uint64(p))


def _child(conn, cubin: bytes | None, launches: list) -> None:
    try:
        cu = _Cuda()
        if cubin is None:
            conn.send(("info", cu.cc, cu.name))
            return
        mod = C.c_void_p()
        cu.ok(cu.cu.cuModuleLoadData(C.byref(mod), cubin))
        conn.send(("ok", [cu.launch(mod, *x) for x in launches]))
    except (OSError, AttributeError, RuntimeError) as ex:
        conn.send(("error", str(ex)))


def in_child(cubin: bytes | None, launches: list):
    """Run launches (name, buffers, ctas, steps) in a forked child: ("ok", [D bytes]),
    ("info", cc, name) without a cubin, or ("error", message)."""
    ctx = multiprocessing.get_context("fork")
    a, b = ctx.Pipe()
    p = ctx.Process(target=_child, args=(b, cubin, launches))
    p.start()
    try:
        r = a.recv() if a.poll(600) else ("error", "timeout")
    except EOFError:
        r = ("error", "child died")
    p.join(10)
    return r


def run(cubin: bytes, jobs: list) -> list:
    """D (M x N words) of every job (jobs of one config per launch)."""
    groups: dict = {}
    for idx, jb in enumerate(jobs):
        groups.setdefault(jb.config(), []).append(idx)
    launches, order = [], []
    for idxs in groups.values():
        js = [jobs[i] for i in idxs]
        launches.append((kname(*js[0].key()), _buffers(js), len(js), len(js[0].steps)))
        order.append(idxs)
    r = in_child(cubin, launches)
    if r[0] != "ok":
        raise RuntimeError(r[1])
    out: list = [None] * len(jobs)
    for idxs, raw in zip(order, r[1]):
        for slot, i in enumerate(idxs):
            jb = jobs[i]
            nc = max(8, jb.n)
            words = [int.from_bytes(raw[4 * t : 4 * t + 4], "little")
                     for t in range(slot * 128 * nc, (slot + 1) * 128 * nc)]  # fmt: skip
            lanes = [words[nc * ln : nc * ln + nc] for ln in range(128)]
            out[i] = [lanes[lane_of(jb.m, r_)][: jb.n] for r_ in range(jb.m)]
    return out


# ------------------------------------------------------------------------- contract
# The form of the probes' tcgen05.mma (numeric_contracts.MMA_FORM): one CTA, A and B
# K-major in shared memory without swizzle, dense, no negation, no A shift, no input shift,
# no collector, no disable-output-lane operand, scale factor ids 0.
PROBE_FORM = {"cta_group": 1, "a_from": "smem", "a_major": "k", "b_major": "k", "a_swizzle": "none",
              "b_swizzle": "none", "sparse": False, "ws": False, "a_negate": False, "b_negate": False,
              "ashift": False, "scale_input_d": 0, "collector": "discard", "disable_output_lane": "none",
              "a_sf_id": 0, "b_sf_id": 0}  # fmt: skip
FIXTURE = Path(__file__).resolve().parent / "fixtures" / "mma_targeted.json"


def kind_of(cfg: dict) -> str:
    return cfg["variant"].split(".")[0]


def contract_for(
    cfg: dict, target: str, ptxas: str | None, m: int = 128, n: int = 128
) -> dict | None:
    """numeric_contracts.mma_contract of a configuration in the probes' form."""
    k, vec = VARIANTS[cfg["variant"]][1:]
    return nc.mma_contract(kind_of(cfg), cfg["a"], cfg["b"], cfg["d"], target, ptxas, k=k, m=m, n=n,
                           form=PROBE_FORM, scale=cfg.get("scale"), vec=vec)  # fmt: skip


def entry_for(cfg: dict) -> dict | None:
    """The table's rule of a configuration's kind and formats on any pair (None: none)."""
    for r in nc.mma_table()["rules"]:
        if (
            r["kind"] == kind_of(cfg)
            and cfg["a"] in r["a"]
            and cfg["b"] in r["b"]
            and cfg["d"] in r["d"]
        ):
            return r
    return None


def rule_for(cfg: dict, target: str | None = None, ptxas: str | None = None) -> dict:
    """The model rule of a configuration: from its contract on (target, ptxas) or, with
    target None, from the table's rule of its kind and formats on any pair (the CPU
    checks); KeyError if there is none."""
    if target is None:
        entry = entry_for(cfg)
        contract = entry and dict(entry, special=nc.mma_table()["special"])
    else:
        contract = contract_for(cfg, target, ptxas)
    if not contract:
        raise KeyError(f"{cfg_name(cfg)} on ({target}, {ptxas})")
    return M.rule(contract, cfg["a"], cfg["b"], cfg["d"], cfg.get("scale"), VARIANTS[cfg["variant"]][2],
                  cfg.get("sat", False))  # fmt: skip


def targeted_digests(jobs: list, words) -> dict:
    """{family: [vectors, digest]} of targeted jobs (jobs_of) and the D words of their
    vectors, words(job index, vector index): 64 bits of each family's vectors (label,
    operands, accumulator, scales) and words, the family the label's first word."""
    fams: dict = {}
    for ji, jb in enumerate(jobs):
        for i, v in enumerate(jb.vecs):
            fam = fams.setdefault(re.split("[/ ]", v.label)[0], [0, hashlib.sha256()])
            fam[0] += 1
            fam[1].update(
                json.dumps(
                    [v.label, v.a, v.b, v.c, v.sfa, v.sfb, words(ji, i)]
                ).encode()
            )
    return {name: [n, h.hexdigest()[:16]] for name, (n, h) in sorted(fams.items())}


def fixture() -> dict:
    """The recorded digests (fixtures/mma_targeted.json): target -> configuration -> the
    targeted_digests of the words the GPU gave."""
    return json.loads(FIXTURE.read_text())


# ------------------------------------------------------------------------ values
_TABLES: dict = {}


def finite_codes(fmt: str) -> dict:
    """{code: exact value} of every finite code of an element format of at most 16 bits."""
    if fmt not in _TABLES:
        n = 1 << M.BITS[fmt]
        t = {}
        for c in range(n):
            v = M.value(fmt, c)
            if isinstance(v, Fraction):
                t[c] = v
        _TABLES[fmt] = t
    return _TABLES[fmt]


_INV: dict = {}


def code_list(fmt: str) -> list:
    """The finite codes of a format, as a list (cached)."""
    if ("list", fmt) not in _TABLES:
        _TABLES[("list", fmt)] = list(finite_codes(fmt))
    return _TABLES[("list", fmt)]


def enc(fmt: str, x) -> int:
    """The code of the exact value x in fmt (+0 for 0; tf32 as its f32 word); raises
    ValueError if x is not representable."""
    x = Fraction(x)
    if fmt in ("s8", "u8"):
        return int(x) & 0xFF
    if fmt in ("f32", "tf32", "f16", "bf16", "e5m2"):
        f = "f32" if fmt == "tf32" else fmt
        if x == 0:
            return 0
        s, a = int(x < 0), abs(x)
        code = M.encode(f, s, a.numerator, -(a.denominator.bit_length() - 1), "rz")
        if M.value(f, code) != x or (fmt == "tf32" and code & 0x1FFF):
            raise ValueError(f"{x} is not a {fmt} value")
        return code
    if fmt not in _INV:
        _INV[fmt] = {v: c for c, v in sorted(finite_codes(fmt).items(), reverse=True)}
    if x not in _INV[fmt]:
        raise ValueError(f"{x} is not a {fmt} value")
    return _INV[fmt][x]


def emin_emax(fmt: str) -> tuple:
    """(smallest subnormal exponent, largest normal exponent) of a format: the exponents of
    the powers of two it holds."""
    eb, mb, bias, sp, _ = M.FORMATS["f32" if fmt == "tf32" else fmt]
    top = (1 << eb) - (2 if sp == "ieee" else 1) - bias
    return 1 - bias - mb, top


def pow2_pair(fmt_a: str, fmt_b: str, e: int) -> tuple:
    """Codes (a, b) of powers of two whose product is 2^e."""
    lo_a, hi_a = emin_emax(fmt_a)
    lo_b, hi_b = emin_emax(fmt_b)
    for ea in range(max(lo_a, e - hi_b), min(hi_a, e - lo_b) + 1):
        if 0 <= ea or ea == min(hi_a, e - lo_b):
            return enc(fmt_a, Fraction(2) ** ea), enc(fmt_b, Fraction(2) ** (e - ea))
    raise ValueError(f"2^{e} is not a {fmt_a} x {fmt_b} product of powers of two")


def fmax(fmt: str) -> Fraction:
    """The largest finite value of a format."""
    if fmt in ("f32", "tf32"):
        return Fraction(M.value("f32", 0x7F7FE000 if fmt == "tf32" else 0x7F7FFFFF))
    return max(finite_codes(fmt).values())


def max_sig(fmt: str) -> Fraction:
    """The largest significand of a format, 2 - 2^-mb."""
    mb = M.FORMATS["f32" if fmt == "tf32" else fmt][1]
    return 2 - Fraction(1, 1 << mb)


class Vec:
    """One targeted output: K codes of A and B, the accumulator word (None: D not
    enabled), scale codes per K block, and what it decides."""

    def __init__(self, a, b, c, label, sfa=(), sfb=()):
        self.a, self.b, self.c, self.label = a, b, c, label
        self.sfa, self.sfb = list(sfa), list(sfb)


def _vec(cfg: dict, prods: list, c, label: str, sfa=(), sfb=()) -> Vec:
    """A Vec whose first products are prods [(a code, b code)], the rest 0 x 0."""
    k = VARIANTS[cfg["variant"]][1]
    a = [p[0] for p in prods] + [0] * (k - len(prods))
    b = [p[1] for p in prods] + [0] * (k - len(prods))
    return Vec(a, b, c, label, sfa, sfb)


def jobs_of(cfg: dict, vecs: list, n: int = 128) -> list:
    """Jobs holding vecs on their diagonals (vector i at A row i and B row i, C row i its
    accumulator); vectors with and without an accumulator go to separate jobs."""
    k = VARIANTS[cfg["variant"]][1]
    vec_n = VARIANTS[cfg["variant"]][2]
    nb = k // vec_n if vec_n else 0
    zero = Vec(
        [0] * k,
        [0] * k,
        0,
        "pad",
        [cfg.get("one_scale", 0)] * nb,
        [cfg.get("one_scale", 0)] * nb,
    )
    out = []
    for with_c in (True, False):
        vs = [v for v in vecs if (v.c is not None) == with_c]
        for i in range(0, len(vs), n):
            chunk = vs[i : i + n]
            rows = chunk + [zero] * (n - len(chunk))
            st = {"A": [v.a for v in rows], "B": [v.b for v in rows], "en": with_c}
            if nb:
                st["SFA"] = [v.sfa for v in rows]
                st["SFB"] = [v.sfb for v in rows]
            c = [[v.c if v.c is not None else 0] * n for v in rows] if with_c else None
            jb = Job(cfg["variant"], cfg["a"], cfg["b"], cfg["d"], 128, n, [st], c,
                     cfg.get("scale"), cfg.get("sat", False))  # fmt: skip
            jb.vecs = chunk
            out.append(jb)
    return out


def neg(fmt: str, code: int) -> int:
    """The code of -x (sign bit flipped)."""
    return code ^ (1 << (M.BITS[fmt] - 1))


TWO = Fraction(2)
S15 = (Fraction(3, 2), Fraction(3, 2))  # 2.25: fields exponent 0, leading bit 1


class _Probes:
    """The targeted vectors of one configuration, family by family (`targeted`). Products
    are given as thunks (P, N, V) and accumulators as A, evaluated by `add`, which drops a
    vector the formats cannot hold."""

    def __init__(self, cfg: dict) -> None:
        self.cfg, self.fa, self.fb, self.d = cfg, cfg["a"], cfg["b"], cfg["d"]
        self.k, vec = VARIANTS[cfg["variant"]][1], VARIANTS[cfg["variant"]][2]
        self.one_s = [cfg.get("one_scale", 0)] * (self.k // vec if vec else 0)
        self.out: list = []
        (lo_a, hi_a), (lo_b, hi_b) = emin_emax(self.fa), emin_emax(self.fb)
        self.lo, self.hi = lo_a + lo_b, hi_a + hi_b
        self.e1 = 0 if self.lo <= 0 <= self.hi else self.lo  # a product exponent near 1
        self.et = min(self.hi, max(0, self.lo + 26))  # one with products 26 below it
        self.sub_a = list(
            range(lo_a, 1 - M.FORMATS["f32" if self.fa == "tf32" else self.fa][2])
        )
        self.big_b = hi_b

    def add(self, prods: list, c, label: str) -> None:
        try:
            p = [(x() if callable(x) else x) for x in prods]
            cw = c() if callable(c) else c
        except ValueError:
            return
        self.out.append(_vec(self.cfg, p, cw, label, self.one_s, self.one_s))

    def P(self, e: int):  # a product 2^e
        return lambda: pow2_pair(self.fa, self.fb, e)

    def N(self, e: int):  # a product -2^e
        return lambda: (
            neg(self.fa, pow2_pair(self.fa, self.fb, e)[0]),
            pow2_pair(self.fa, self.fb, e)[1],
        )

    def V(self, x, y):  # the product x * y of two values
        return lambda: (enc(self.fa, x), enc(self.fb, y))

    def A(self, x):  # the accumulator word of x
        return lambda: enc(self.d, x)

    def at(self, pos: tuple, e: int) -> list:
        """K products, 2^e at the positions pos and 0 elsewhere."""
        prods: list = [(0, 0)] * self.k
        for q in pos:
            prods[q] = self.P(e)
        return prods

    def f32_frac(self) -> None:
        """frac: a tiny negative accumulator / product survives the truncation?"""
        add, P, N, A, e1, et = self.add, self.P, self.N, self.A, self.e1, self.et
        for j in range(20, 41):
            add([P(e1)], A(-(TWO ** (e1 - j))), f"frac/negacc j={j}")
            add([P(et), N(et - j)], None, f"frac/negprod j={j}")
            add([N(et - j)], A(TWO**et), f"frac/accmax j={j}")
            add(
                [P(et - j)] * min(self.k, 1 << max(0, j - 23)),
                A(TWO**et),
                f"frac/posn j={j}",
            )

    def f32_round(self) -> None:
        """The final rounding: n quarter-ulps; the truncation direction of negative terms."""
        add, P, N, A = self.add, self.P, self.N, self.A
        for e in (self.e1, self.et):
            for n in range(1, min(self.k, 16)):
                add([P(e - 25)] * n, A(TWO**e), f"round/up e={e} n={n}")
                add([N(e - 25)] * n, A(-(TWO**e)), f"round/down e={e} n={n}")
                add([N(e - 25)] * n, A(TWO**e), f"round/below e={e} n={n}")
                add([P(e - 26)] * n, A(TWO**e), f"accin e={e} n={n}")
            add([P(e - 24)], A(TWO**e), f"round/tie e={e}")
            add([P(e - 24)], A(TWO**e * (1 + TWO**-23)), f"round/tie-odd e={e}")
        for j in (26, 28, 30, 35, 40):
            add([N(self.et - j)] * 3, A(TWO**self.et), f"trunc/neg3 j={j}")
            add(
                [P(self.e1)],
                A(-(TWO ** (self.e1 - 24)) - TWO ** (self.e1 - j)),
                f"trunc/negacc j={j}",
            )

    def f32_align(self) -> None:
        """The alignment exponent of a product (exponent fields or leading bit), and of a
        subnormal operand times a large one."""
        add, V, N, A, et = self.add, self.V, self.N, self.A, self.et
        for x, y in (S15, (max_sig(self.fa), max_sig(self.fb))):
            for j in (24, 25, 26):
                for e in sorted({0, et // 2 * 2}):
                    xy = V(x * TWO ** (e // 2), y * TWO ** (e - e // 2))
                    add([xy, N(e - j)], None, f"align/prod sig={x * y} e={e} j={j}")
                    add(
                        [xy], A(-(TWO ** (e - j))), f"align/acc sig={x * y} e={e} j={j}"
                    )
        for t in self.sub_a:
            for j in (24, 25, 26, 28):
                add(
                    [V(TWO**t, TWO**self.big_b)],
                    A(-(TWO ** (t + self.big_b - j))),
                    f"sub/in t={t} j={j}",
                )
            add([V(TWO**t, 1)], None, f"sub/in-alone t={t}")

    def f32_groups(self) -> None:
        """One group of K, or K/2 or K/4 rounded in turn?"""
        add, P, N, A, k, et = self.add, self.P, self.N, self.A, self.k, self.et
        for e in (self.e1, et):
            for pos in (
                (0, 1, k // 2, k // 2 + 1),
                (0, k // 4, k // 2, 3 * k // 4),
                (k - 4, k - 3, k - 2, k - 1),
            ):
                add(self.at(pos, e - 25), A(TWO**e), f"group/acc e={e} pos={pos}")
        for n in (4, 8, 12):
            if n < k:
                add(
                    [P(et - 26)] * n + [(0, 0)] * (k - 1 - n) + [P(et)],
                    None,
                    f"group/tiny-first n={n}",
                )
                add([P(et)] + [P(et - 26)] * n, None, f"group/tiny-last n={n}")
                add(
                    [N(et - 25)] * n + [(0, 0)] * (k - 1 - n) + [P(et)],
                    None,
                    f"group/neg-first n={n}",
                )
        for p in range(1, k):
            add(
                [(0, 0)] * p + [P(self.e1)],
                A(-(TWO ** (self.e1 - 25))),
                f"group/pos p={p}",
            )

    def f32_edges(self) -> None:
        """Zero products in the alignment, subnormal accumulators and results, signed
        zeros, overflow at the f32 limit."""
        add, P, N, A, e1, fa, fb = (
            self.add,
            self.P,
            self.N,
            self.A,
            self.e1,
            self.fa,
            self.fb,
        )
        big = enc(fb, fmax(fb))
        add([(0, big), P(e1)], A(-(TWO ** (e1 - 25))), "zero/align")
        add([(neg(fa, 0), big), P(e1)], A(-(TWO ** (e1 - 25))), "zero/align-neg0")
        for cw in (1, 0x200, 0x7FFFFF, 0x80000001, 0x807FFFFF, 0x00400000):
            add([], cw, f"sub/acc c={cw:#x}")
            for j in (10, 20, 25, 30):
                add([N(-126 - j)], cw, f"sub/acc-probe c={cw:#x} j={j}")
            add([P(-127)], cw, f"sub/acc+norm c={cw:#x}")
        for e in (-127, -130, -140, -149, -150, -155):
            add([P(e)], None, f"sub/out e={e}")
            add([N(e)], None, f"sub/out-neg e={e}")
            add([P(e), P(e - 1)], None, f"sub/out2 e={e}")
            add([P(-126), N(e)], None, f"sub/cancel e={e}")
        for c in (0, 0x80000000, None):
            add([], c, f"zero/empty c={c}")
            add([(neg(fa, 0), enc(fb, 1))], c, f"zero/neg0 c={c}")
            add([P(e1), N(e1)], c, f"zero/cancel c={c}")
            add([N(-160)], c, f"zero/underflow-neg c={c}")
        for e in (100, 103, 104, 105, 120, 127, 128):
            add([P(e)], 0x7F7FFFFF, f"ovf/fmax+2^{e}")
            add([N(e)], 0xFF7FFFFF, f"ovf/-fmax-2^{e}")
        for prods, label in (([P(127), P(127)], "2^127+2^127"), ([P(128)], "2^128"),
                             ([P(128), N(102)], "2^128-2^102"), ([P(128), N(103)], "2^128-2^103"),
                             ([P(254), N(254)], "2^254-2^254")):  # fmt: skip
            add(prods, None, f"ovf/{label}")

    def f16_ties(self) -> None:
        """c = 2^E, a tie term 2^(E-11) and a tiny term 2^(E-j): the tiny term breaks the
        tie iff it survives the truncation (an odd c turns a tie up, a tiny negative term
        then keeps it down)."""
        add, P, N, A, lo = self.add, self.P, self.N, self.A, self.lo
        for j in range(12, 41):
            for E in sorted(
                {
                    e
                    for e in (0, min(15, max(0, j + lo)))
                    if e - j >= lo and e - 11 >= lo
                }
            )[:1]:
                add([P(E - 11), P(E - j)], A(TWO**E), f"f16/tie+ E={E} j={j}")
                add(
                    [P(E - 11), N(E - j)],
                    A(TWO**E * (1 + TWO**-10)),
                    f"f16/tie-odd E={E} j={j}",
                )
                add(
                    [P(E - 11), P(E - 25), N(E - j)],
                    A(TWO**E),
                    f"f16/trunc E={E} j={j}",
                )
                add(
                    [P(E - 11)] + [P(E - j)] * min(self.k - 1, 8),
                    A(TWO**E),
                    f"f16/accin E={E} j={j}",
                )

    def f16_align(self) -> None:
        """The alignment of a product and of a subnormal operand times a large one, at a
        tie."""
        add, P, N, V = self.add, self.P, self.N, self.V
        for x, y in (S15, (max_sig(self.fa), max_sig(self.fb))):
            for e in range(0, 12, 2):
                ulp = TWO ** (e + 1 - 10 if x * y >= 2 else e - 10)
                xy = V(x * TWO ** (e // 2), y * TWO ** (e - e // 2))
                for j in (24, 25, 26):
                    add(
                        [xy, V(ulp / 2, 1), N(e - j)],
                        None,
                        f"f16/align-neg sig={x * y} e={e} j={j}",
                    )
                    add(
                        [xy, V(ulp / 2, 1), P(e - j)],
                        None,
                        f"f16/align sig={x * y} e={e} j={j}",
                    )
        for t in self.sub_a:
            for bb in sorted({self.big_b, min(self.big_b, 15 - t if t < 0 else 0)}):
                for j in (24, 25, 26):
                    e = t + bb
                    add(
                        [V(TWO**t, TWO**bb), P(e - 11), P(e - j)],
                        None,
                        f"f16/sub-in t={t} b={bb} j={j}",
                    )
        self.f16_sub_tiny()

    def f16_sub_tiny(self) -> None:
        """A product 2^e of a subnormal operand (in A or in B) and a large one aligns at
        its exponent fields, up to 3 bits above its leading bit e: with a tie term
        2^(e-11), a tiny term 2^(e-25+d) (d below that gap, in the accumulator or a product)
        breaks the tie only where the product aligns at e."""
        add, V, P, A = self.add, self.V, self.P, self.A
        for sub_fmt, big_fmt, in_a in (
            (self.fa, self.fb, True),
            (self.fb, self.fa, False),
        ):
            bias = M.FORMATS["f32" if sub_fmt == "tf32" else sub_fmt][2]
            subs = range(emin_emax(sub_fmt)[0], 1 - bias)
            for t in subs:
                for bb in range(emin_emax(big_fmt)[1], emin_emax(big_fmt)[1] - 12, -1):
                    e = t + bb
                    if not -14 <= e <= 15:
                        continue
                    sb = V(TWO**t, TWO**bb) if in_a else V(TWO**bb, TWO**t)
                    for d in range(0, 1 - bias - t):
                        tiny = e - 25 + d
                        add(
                            [sb, P(e - 11)],
                            A(TWO**tiny),
                            f"f16/sub-tiny {'a' if in_a else 'b'} t={t} b={bb} d={d}",
                        )
                        add(
                            [sb, P(e - 11), P(tiny)],
                            None,
                            f"f16/sub-tiny-p {'a' if in_a else 'b'} t={t} b={bb} d={d}",
                        )

    def f16_edges(self) -> None:
        """Groups, rounding, subnormal and overflowing results, accumulators, zeros."""
        add, P, N, A, k = self.add, self.P, self.N, self.A, self.k
        for E in (0, 4, 8, 12, 15):
            for pos in ((0, 1, k // 2, k // 2 + 1), (0, k // 4, k // 2, 3 * k // 4)):
                add(self.at(pos, E - 12), A(TWO**E), f"f16/group E={E} pos={pos}")
        for n in range(1, 8):
            add([P(-12)] * n, A(1), f"f16/round n={n}")
            add([N(-12)] * n, A(1), f"f16/round-below n={n}")
            add([N(-12)] * n, A(-1), f"f16/round-neg n={n}")
        for e in (-24, -25, -26, -27):
            add([P(e)], None, f"f16/sub e={e}")
            add([P(e), P(e - 1)], None, f"f16/sub2 e={e}")
        add([P(4)], A(65504), "f16/ovf 65504+16")
        add([P(3)], A(65504), "f16/ovf 65504+8")
        add([P(15), P(15)], None, "f16/ovf 2^16")
        add([P(15), P(14), P(13)], None, "f16/ovf 2^15+2^14+2^13")
        for cw in (1, 0x200, 0x3FF, 0x8001, 0x0400):
            add([], cw, f"f16/acc c={cw:#x}")
            add([P(-25)], cw, f"f16/acc-probe c={cw:#x}")
        for c in (0, 0x8000, None):
            add([(neg(self.fa, 0), enc(self.fb, 1))], c, f"f16/zero c={c}")
            add([N(-30)], c, f"f16/underflow-neg c={c}")

    def cancel(self) -> None:
        """x and -x set the alignment exponent and add nothing; D is the accumulator (all
        significand bits set) truncated at 2^(emax - frac): it shows the cut."""
        fa, fb, d = self.fa, self.fb, self.d
        pairs = [("1x1", 1, 1), ("1.5x1.5", Fraction(3, 2), Fraction(3, 2)),
                 ("max", max_sig(fa), max_sig(fb)), ("fmax", fmax(fa), fmax(fb))]  # fmt: skip
        pairs += [(f"sub{t}xbig", TWO**t, TWO**self.big_b) for t in self.sub_a[:3]]
        sub_b = range(emin_emax(fb)[0], 1 - M.FORMATS["f32" if fb == "tf32" else fb][2])
        pairs += [
            (f"bigxsub{t}", TWO ** emin_emax(fa)[1], TWO**t) for t in list(sub_b)[:3]
        ]
        pairs += [
            (f"big{e}", TWO ** (e // 2), TWO ** (e - e // 2))
            for e in (self.hi // 2, -abs(self.lo) // 2)
        ]
        mbits = 23 if d == "f32" else 10
        shifts = (
            range(-1, 31)
            if d == "f16"
            else (-1, 0, 1, 2, 3, 6, 10, 14, 18, 20, 22, 23, 24, 25, 26, 27, 28, 30)
        )
        ones = (1 << (mbits + 1)) - 1
        for name, x, y in pairs:
            try:
                xa, xb = enc(fa, x), enc(fb, y)
            except ValueError:
                continue
            a_f = (
                M.decode(fa, xa)[3] + M.decode(fb, xb)[3]
            )  # fields exponent of the pair
            for sft in shifts:
                for sign in (1, -1):
                    cv = sign * ones * TWO ** (a_f - sft - mbits)
                    self.add(
                        [(xa, xb), (neg(fa, xa), xb)],
                        self.A(cv),
                        f"cancel/{name} top={-sft:+d} s={sign}",
                    )
            for zf in (0, neg(fa, 0)):  # plus a zero times the largest B value
                self.add([(zf, enc(fb, fmax(fb))), (xa, xb), (neg(fa, xa), xb)],
                         self.A(ones * TWO ** (a_f - 22 - mbits)), f"cancel/{name}+zero {zf:#x}")  # fmt: skip

    def acc_alignment(self) -> None:
        """The alignment exponent of a zero accumulator (it is no term) and of a subnormal
        one (its exponent field's: -126 for f32, -14 for f16): products that survive only
        where the accumulator does not set the alignment. f32 D: n products of 2^-149 / n
        (bf16, tf32) with C = +0, -0 or none (2^-149 where a zero C takes no part), and with
        a subnormal C (C aligned at its leading bit would keep them). f16 D: half the f16
        ulp 2^-24 and a tiny term 2^-45 that breaks the tie where it survives."""
        add, V, two = self.add, self.V, TWO
        if self.d == "f32":
            n = 16 if self.k >= 16 else self.k
            e = -149 - (n.bit_length() - 1)
            pos = V(two ** (e // 2), two ** (e - e // 2))
            negp = V(-(two ** (e // 2)), two ** (e - e // 2))
            for c in (0, 0x80000000, None):
                add([pos] * n, c, f"accalign/zero n={n} c={c}")
            for c in (1, 3, 0x80000001, 0x7FFFFF):
                add([pos] * n, c, f"accalign/sub n={n} c={c:#x}")
                add([negp] * n, c, f"accalign/sub-neg n={n} c={c:#x}")
        if (
            self.d == "f16"
        ):  # 2^-25 = 2^-12 2^-13 (normal), 2^-45 = 2^-22 2^-23 (subnormal)
            half, tiny = V(two**-12, two**-13), V(two**-22, two**-23)
            for c in (0, 0x8000, None):
                add([half, tiny], c, f"accalign/f16-zero c={c}")
            for c in (3, 1, 0x8003):
                add([half, V(-(two**-22), two**-23)], c, f"accalign/f16-sub c={c:#x}")

    def acc_groups(self) -> None:
        """Groups through the accumulator: c = 2^(e1 + 25) (f16: + 12), four products 2^e1."""
        k = self.k
        for pos in (
            (0, 1, k // 2, k // 2 + 1),
            (0, k // 4, k // 2, 3 * k // 4),
            (1, 2, k // 4 + 1, k // 4 + 2),
        ):
            if self.d == "f32":
                self.add(
                    self.at(pos, self.e1),
                    self.A(TWO ** (self.e1 + 25)),
                    f"group/acc25 pos={pos}",
                )
            else:
                self.add(
                    self.at(pos, self.e1),
                    self.A(TWO ** (self.e1 + 12)),
                    f"f16/group12 pos={pos}",
                )

    def specials(self) -> None:
        """NaN and infinity: the NaN codes of the A format, infinity times zero, opposite
        infinities, special accumulators."""
        add, fa, fb, d = self.add, self.fa, self.fb, self.d
        if M.BITS[fa] <= 16:
            nan_codes = [
                c for c in range(1 << M.BITS[fa]) if M.decode(fa, c)[0] == M.NAN
            ]
            inf_a = [c for c in range(1 << M.BITS[fa]) if M.decode(fa, c)[0] == M.INF]
        else:  # tf32 words: NaNs, and NaNs whose payload sits in the dropped low 13 bits
            nan_codes = [
                0x7FC00000,
                0x7F800001,
                0x7F801FFF,
                0x7F802000,
                0xFFFFFFFF,
                0xFF800001,
            ]
            inf_a = [0x7F800000, 0xFF800000]
        acc1 = self.A(1) if d != "s32" else 0
        one_b = enc(fb, 1)
        for c in nan_codes[:: max(1, len(nan_codes) // 24)]:
            add([(c, one_b)], None, f"nan/a {c:#x}")
            add([(c, 0)], acc1, f"nan/a*0 {c:#x}")
        for c in inf_a:
            add([(c, 0)], None, f"inf/inf*0 {c:#x}")
            add([(c, one_b)], None, f"inf/inf {c:#x}")
            add([(c, one_b), (neg(fa, c), one_b)], None, f"inf/inf-inf {c:#x}")
            add([(c, one_b)], acc1, f"inf/inf+c {c:#x}")
            if d == "f32":
                ninf = 0xFF800000 if not (c >> (M.BITS[fa] - 1)) & 1 else 0x7F800000
                add([(c, one_b)], ninf, f"inf/inf+(-inf) {c:#x}")
        accs = (
            (0x7FC00000, 0x7F800001, 0xFFFFFFFF, 0x7F800000, 0xFF800000)
            if d == "f32"
            else ()
        )
        for cw in accs:
            add([self.P(self.e1)], cw, f"nan/acc {cw:#x}")
            add([], cw, f"nan/acc-alone {cw:#x}")
        for cw in (0x7E00, 0x7C01, 0xFFFF, 0x7C00, 0xFC00) if d == "f16" else ():
            add([self.P(self.e1)], cw, f"f16/nan-acc {cw:#x}")

    def tf32(self) -> None:
        """tf32 operands: the 13 low bits of each word."""
        for x, label in ((0x3F801000, "half"), (0x3F801001, "half+"), (0x3F803000, "odd-half"),
                         (0x3F800FFF, "below-half"), (0x3F7FFFFF, "1-ulp"), (0x7F7FFFFF, "fmax")):  # fmt: skip
            self.add([(x, enc(self.fb, 1))], None, f"tf32/in {label}")
            self.add([(enc(self.fa, 1), x)], None, f"tf32/in-b {label}")


def targeted(cfg: dict) -> list:
    """Targeted vectors in the manner of Fasi, Higham, Mikaitis and Pranesh (PeerJ CS
    2021): each places one decisive term next to the term that sets the alignment
    exponent, so that one rule parameter decides the D word. A tiny negative term (often
    the accumulator) that survives the truncation pulls the sum below a power of two,
    where an f32 result shows it; for an f16 D a tiny term decides a rounding tie."""
    pb = _Probes(cfg)
    fams = {
        "f32": [pb.f32_frac, pb.f32_round, pb.f32_align, pb.f32_groups, pb.f32_edges],
        "f16": [pb.f16_ties, pb.f16_align, pb.f16_edges],
    }.get(cfg["d"], [])
    for fam in (
        fams
        + [pb.cancel, pb.acc_groups, pb.acc_alignment, pb.specials]
        + ([pb.tf32] if cfg["a"] == "tf32" else [])
    ):
        fam()
    return pb.out


class _ScaledProbes:
    """The targeted vectors of a block-scaled configuration (`targeted_scaled`); scale
    lists may hold thunks, evaluated by `add` like the products."""

    def __init__(self, cfg: dict) -> None:
        self.cfg, self.fa, self.fb, self.sc = cfg, cfg["a"], cfg["b"], cfg["scale"]
        self.k, self.vec = VARIANTS[cfg["variant"]][1], VARIANTS[cfg["variant"]][2] or 0
        self.nb, self.one = self.k // self.vec, cfg["one_scale"]
        self.o_a, self.o_b = enc(self.fa, 1), enc(self.fb, 1)
        self.smax = 8 if self.sc == "ue4m3" else 127
        self.out: list = []

    def S(self, e: int) -> int:  # the scale code of 2^e
        return enc(self.sc, TWO**e) if self.sc == "ue4m3" else 127 + e

    def first(self, code) -> list:  # scales: `code` for the first block, 1 for the rest
        return [code] + [self.one] * (self.nb - 1)

    def add(self, prods: list, c, label: str, sfa=None, sfb=None) -> None:
        try:
            p = [(x() if callable(x) else x) for x in prods]
            cw = c() if callable(c) else c
            sa = [x() if callable(x) else x for x in (sfa or [self.one] * self.nb)]
            sb = [x() if callable(x) else x for x in (sfb or [self.one] * self.nb)]
        except ValueError:
            return
        self.out.append(_vec(self.cfg, p, cw, label, sa, sb))

    def alignment(self) -> None:
        """One product 1 x 1 scaled by 2^s against the accumulator, and the accumulator
        under a large scaled product."""
        one_p, neg_p = (self.o_a, self.o_b), (neg(self.fa, self.o_a), self.o_b)
        for s in range(-30, 31, 1) if self.sc == "ue8m0" else range(-9, 9):
            for j in (24, 25, 26):
                self.add([one_p], lambda s=s, j=j: enc("f32", -(TWO ** (s - j))), f"scale/acc s={s} j={j}",
                         self.first(lambda s=s: self.S(s)))  # fmt: skip
                self.add([neg_p], lambda: enc("f32", 1), f"scale/prod s={s} j={j}",
                         self.first(lambda j=j: self.S(-j)))  # fmt: skip
        for s in (5, 10, 20, 24, 25, 26, 30):
            self.add([one_p], lambda: enc("f32", -1), f"scale/acc-under s={s}",
                     self.first(lambda s=s: self.S(min(s, self.smax))))  # fmt: skip

    def units(self) -> None:
        """The FP4 kinds' 16-element units: frac, alignment by the scales alone, dead and
        cancelling units, two units far apart in scale."""
        one_p, neg_p, nb, vec = (
            (self.o_a, self.o_b),
            (neg(self.fa, self.o_a), self.o_b),
            self.nb,
            self.vec,
        )
        probe = lambda j: lambda: enc("f32", -(TWO**-j))  # noqa: E731
        for j in range(30, 40):
            self.add([one_p], probe(j), f"unit/frac j={j}")
        big = (
            enc(self.fa, 6),
            enc(self.fb, 6),
        )  # 36: fields exponent 4, scales exponent 0
        for j in range(28, 40):
            self.add([big], probe(j), f"unit/align-prod j={j}")
            self.add([big, big, big], probe(j), f"unit/align-prod3 j={j}")
        for blk in range(1, nb):  # a unit with zero products and a large scale
            sfa = [self.one] * nb
            sfa[blk] = lambda: self.S(min(20, self.smax))
            for j in (30, 33, 35, 36):
                self.add([one_p], probe(j), f"unit/dead blk={blk} j={j}", sfa)
                self.add([one_p] + [(0, 0)] * (blk * vec - 1) + [one_p, neg_p], probe(j),
                         f"unit/cancel blk={blk} j={j}", sfa)  # fmt: skip
        for unit_e in (-8, -4, 0, 4):  # two units, one large scale and one small
            for gap in range(28, 40) if nb > 1 else ():
                sfa = [self.one] * nb
                sfa[0] = lambda unit_e=unit_e, gap=gap: self.S(
                    min(unit_e + gap, self.smax)
                )
                sfa[1] = lambda unit_e=unit_e: self.S(unit_e)
                self.add(
                    [one_p] + [(0, 0)] * (vec - 1) + [neg_p],
                    None,
                    f"unit/two e={unit_e} gap={gap}",
                    sfa,
                )

    def acc_alignment(self) -> None:
        """A zero or subnormal accumulator next to products scaled down to 2^-154 (ue8m0
        scales 2^-77): as _Probes.acc_alignment."""
        tiny = [lambda: self.S(-77)] * self.nb
        for c in (0, 0x80000000, None, 1, 3, 0x80000001):
            self.add(
                [(self.o_a, self.o_b)] * self.k, c, f"accalign/scaled c={c}", tiny, tiny
            )
        if self.k == 64:
            self.fp4_acc_alignment()

    def fp4_acc_alignment(self) -> None:
        """The FP4 kinds keep 35 bits below the alignment exponent, so only a unit more than
        35 bits below a zero or subnormal accumulator's exponent field (-126) shows whether
        that accumulator sets the alignment: n products 1 in the unit of scale block 0,
        scaled to n 2^-149, and a product -1 in the first unit of block 1, scaled to -2^t.
        Where C does not set the alignment the tiny unit survives and the sum rounds down."""
        one_p, neg_p = (self.o_a, self.o_b), (neg(self.fa, self.o_a), self.o_b)
        for n in (1, 2):
            for t in (-163, -170):
                sfa, sfb = [self.one] * self.nb, [self.one] * self.nb
                sfa[0], sfb[0] = (lambda: self.S(-75)), (lambda: self.S(-74))
                sfa[1], sfb[1] = (
                    (lambda t=t: self.S(t // 2)),
                    (lambda t=t: self.S(t - t // 2)),
                )
                prods = [one_p] * n + [(0, 0)] * (self.vec - n) + [neg_p]
                for c in (0, 0x80000000, None, 1, 3, 0x80000001, 0x80000003):
                    self.add(prods, c, f"accalign/fp4 n={n} t={t} c={c}", sfa, sfb)

    def special_scales(self) -> None:
        """ue4m3 significands, subnormal and zero scales; ue8m0 extremes; NaN scales;
        overflow through the scales."""
        one_p, nb, one = (self.o_a, self.o_b), self.nb, self.one
        c1 = enc("f32", 1)
        if self.sc == "ue4m3":
            for code in (0x3F, 0x3C, 0x39, 0x01, 0x04, 0x07, 0x08, 0x00, 0x7E):
                for j in (33, 34, 35, 36):
                    self.add([one_p], lambda j=j: enc("f32", -(TWO**-j)), f"ue4m3/sig code={code:#x} j={j}",
                             [code] * nb, [code] * nb)  # fmt: skip
            self.add([one_p], None, "ue4m3/nan-scale", [0x7F] * nb)
            self.add([(0, 0)], c1, "ue4m3/nan-scale-dead", [0x7F] * nb)
            self.add([one_p], c1, "ue4m3/zero-scale", [0] * nb)
        else:
            for code in (0, 1, 2, 126, 127, 128, 253, 254):
                self.add([one_p], None, f"ue8m0/sa={code}", [code] * nb)
                self.add([one_p], None, f"ue8m0/sa=sb={code}", [code] * nb, [code] * nb)
                self.add([one_p], c1, f"ue8m0/sa={code}+c", [code] * nb)
            self.add([one_p], None, "ue8m0/nan-scale", [0xFF] * nb)
            self.add([(0, 0)], c1, "ue8m0/nan-scale-dead", [0xFF] * nb)
            self.add([one_p], None, "ue8m0/nan-scale-b", [one] * nb, [0xFF] * nb)
        for s in (60, 64, 100, 127):
            big = [lambda s=s: self.S(min(s, self.smax))] * nb
            self.add([one_p], None, f"scale/ovf s={s}", big, big)


def targeted_scaled(cfg: dict) -> list:
    """Targeted vectors of the block-scaled kinds: where the scales enter the alignment,
    the unit sums of the FP4 kinds, live units, scale special values."""
    pb = _ScaledProbes(cfg)
    pb.alignment()
    pb.acc_alignment()
    if pb.k == 64:
        pb.units()
    pb.special_scales()
    return pb.out


def targeted_int(cfg: dict) -> list:
    """kind::i8: extreme products, and accumulators next to the s32 limits that the sum
    crosses (wrapped, or clamped under the idesc saturate bit)."""
    fa, fb = cfg["a"], cfg["b"]
    k = VARIANTS[cfg["variant"]][1]
    lo_a, hi_a = (-128, 127) if fa == "s8" else (0, 255)
    lo_b, hi_b = (-128, 127) if fb == "s8" else (0, 255)
    out = []
    for x in (lo_a, hi_a, 1, -1 if fa == "s8" else 2):
        for y in (lo_b, hi_b, 1, -1 if fb == "s8" else 2):
            out.append(_vec(cfg, [(x & 0xFF, y & 0xFF)] * k, 0, f"i8/extreme {x}x{y}"))
    big = max(abs(lo_a * lo_b), abs(hi_a * hi_b), abs(lo_a * hi_b), abs(hi_a * lo_b))
    for c in ((1 << 31) - 1, (1 << 31) - 100, -(1 << 31), -(1 << 31) + 100, 1 << 30):
        for n in (1, 2, k):
            for x, y in ((hi_a, hi_b), (lo_a, hi_b), (hi_a, lo_b)):
                out.append(
                    _vec(
                        cfg,
                        [(x & 0xFF, y & 0xFF)] * n,
                        c & 0xFFFFFFFF,
                        f"i8/limit c={c} n={n} {x}x{y}",
                    )
                )
        # crossing and coming back within one instruction
        out.append(_vec(cfg, [(hi_a & 0xFF, hi_b & 0xFF), (lo_a & 0xFF, hi_b & 0xFF)], c & 0xFFFFFFFF,
                        f"i8/cross c={c}"))  # fmt: skip
    del big
    return out


def vectors(cfg: dict) -> list:
    """The targeted vectors of a configuration (a block-scaled kind's include the
    unscaled ones, with scales 1)."""
    if cfg["variant"] == "i8":
        return targeted_int(cfg)
    if VARIANTS[cfg["variant"]][2]:
        return targeted(cfg) + targeted_scaled(cfg)
    return targeted(cfg)


# ---------------------------------------------------------------------- random data
def rand_code(fmt: str, rng: random.Random, dist: str) -> int:
    """One random element code: `codes` uniform over the finite codes (subnormals and
    zeros included); `normal` normal values of exponent in [-6, 6]; `wide` exponents over
    [-40, 40] (16-bit, tf32) or the whole range."""
    if fmt in ("s8", "u8"):
        return rng.randrange(256)
    if fmt == "tf32":  # f32 words with random low 13 bits (the MMA drops them)
        e = rng.randint(-6, 6) if dist == "normal" else rng.randint(-40, 40)
        return rng.getrandbits(1) << 31 | (e + 127) << 23 | rng.getrandbits(23)
    if dist == "codes" or M.BITS[fmt] <= 8:
        return rng.choice(code_list(fmt))
    eb, mb, bias, _, _ = M.FORMATS[fmt]
    lo, hi = (-6, 6) if dist == "normal" else (-40, 40)
    e = max(1 - bias, min((1 << eb) - 2 - bias, rng.randint(lo, hi)))
    return rng.getrandbits(1) << (eb + mb) | (e + bias) << mb | rng.getrandbits(mb)


def rand_acc(d: str, rng: random.Random, dist: str) -> int:
    """A random accumulator word: mostly values of exponent around the products', with
    zeros of both signs and (f32, `wide`) subnormals."""
    r = rng.random()
    if r < 0.05:
        return rng.choice((0, 0x80000000 if d == "f32" else 0x8000))
    if d == "s32":
        return (
            rng.getrandbits(32)
            if dist == "wide"
            else rng.randrange(-(1 << 20), 1 << 20) & 0xFFFFFFFF
        )
    if d == "f16":
        return rand_code("f16", rng, "normal" if dist != "codes" else "codes")
    if dist == "wide" and r < 0.1:
        return rng.getrandbits(1) << 31 | rng.getrandbits(23)
    lo, hi = (-8, 8) if dist != "wide" else (-60, 60)
    return (
        rng.getrandbits(1) << 31
        | (rng.randint(lo, hi) + 127) << 23
        | rng.getrandbits(23)
    )


def rand_scale(scale: str, rng: random.Random, dist: str) -> int:
    if scale == "ue8m0":
        return 127 + (rng.randint(-6, 6) if dist != "wide" else rng.randint(-40, 40))
    return rng.choice(
        [c for c in finite_codes("ue4m3") if c]
        if dist != "normal"
        else range(0x28, 0x48)
    )


def random_job(
    cfg: dict, rng: random.Random, dist: str, steps: int, with_c: bool, n: int = 128
) -> Job:
    """A random job: `steps` MMAs, the first with enable_input_d only with an accumulator.
    dist `cancel`: products in nearly cancelling pairs (a2t+1 ~ a2t, b2t+1 ~ -b2t)."""
    variant, fa, fb = cfg["variant"], cfg["a"], cfg["b"]
    k, vec = VARIANTS[variant][1], VARIANTS[variant][2]
    base = "normal" if dist == "cancel" else dist

    def row(fmt, sign):
        r = [rand_code(fmt, rng, base) for _ in range(k)]
        if dist == "cancel" and fmt not in ("s8", "u8"):
            for t in range(0, k - 1, 2):
                c = r[t] ^ rng.choice((0, 0, 1)) if M.BITS[fmt] > 4 else r[t]
                r[t + 1] = neg(fmt, c) if sign else c
        return r

    st = []
    for s in range(steps):
        x = {"A": [row(fa, False) for _ in range(128)], "B": [row(fb, True) for _ in range(n)],
             "en": with_c or s > 0}  # fmt: skip
        if vec:
            x["SFA"] = [
                [rand_scale(cfg["scale"], rng, dist) for _ in range(k // vec)]
                for _ in range(128)
            ]
            x["SFB"] = [
                [rand_scale(cfg["scale"], rng, dist) for _ in range(k // vec)]
                for _ in range(n)
            ]
        st.append(x)
    c = (
        [[rand_acc(cfg["d"], rng, dist) for _ in range(n)] for _ in range(128)]
        if with_c
        else None
    )
    return Job(
        variant,
        fa,
        cfg["b"],
        cfg["d"],
        128,
        n,
        st,
        c,
        cfg.get("scale"),
        cfg.get("sat", False),
    )


def exact_job(
    cfg: dict, rng: random.Random, m: int, n: int, steps: int, with_c: bool
) -> Job:
    """A job whose every sum is exact in D: small values (multiples of 1/4 up to 4,
    integers for an f16 D; ue8m0 scales 2^-2..2^2, ue4m3 scales of two significant
    bits)."""
    variant, fa, fb, d = cfg["variant"], cfg["a"], cfg["b"], cfg["d"]
    k, vec = VARIANTS[variant][1], VARIANTS[variant][2]

    def small(fmt):
        if fmt in ("s8", "u8"):
            return [x & 0xFF for x in range(-9 if fmt == "s8" else 0, 10)]
        q = 1 if d == "f16" else 4  # an f16 D holds integers up to 2048 exactly
        vals = [Fraction(x, q) for x in range(-4 * q, 4 * q + 1)] + [
            Fraction(5),
            Fraction(6),
            Fraction(-6),
        ]
        out = []
        for v in vals:
            try:
                out.append(enc(fmt, v))
            except ValueError:
                pass
        return out

    sa, sb = small(fa), small(fb)
    scales = ([125, 126, 127, 128, 129] if cfg.get("scale") == "ue8m0"
              else [enc("ue4m3", Fraction(x, 4)) for x in (2, 3, 4, 6, 8)])  # fmt: skip
    st = []
    for s in range(steps):
        x = {"A": [[rng.choice(sa) for _ in range(k)] for _ in range(m)],
             "B": [[rng.choice(sb) for _ in range(k)] for _ in range(n)], "en": with_c or s > 0}  # fmt: skip
        if vec:
            x["SFA"] = [[rng.choice(scales) for _ in range(k // vec)] for _ in range(m)]
            x["SFB"] = [[rng.choice(scales) for _ in range(k // vec)] for _ in range(n)]
        st.append(x)
    c = None
    if with_c:
        cv = [Fraction(x, 1 if d == "f16" else 2) for x in range(-20, 21)]
        c = [[enc(d, rng.choice(cv)) if d != "s32" else rng.randrange(-99, 99) & 0xFFFFFFFF
              for _ in range(n)] for _ in range(m)]  # fmt: skip
    return Job(variant, fa, fb, d, m, n, st, c, cfg.get("scale"), cfg.get("sat", False))


def exact_value(jb: Job, i: int, j: int) -> int:
    """The exact D word of an exact_job output (rule-independent): integer arithmetic on
    a grid of 2^-300."""
    vec = VARIANTS[jb.variant][2]
    if jb.d == "s32":
        return _exact_int(jb, i, j)

    def val(fmt, code):  # (signed significand, exponent)
        cls, sg, m, a, mb = M.decode(fmt, code)
        return (-m if sg else m), a - mb

    tot = 0
    if jb.c is not None:
        m, q = val(jb.d, jb.c[i][j])
        tot = m << (q + 300)
    for s in jb.steps:
        if not s["en"]:
            tot = 0
        for kk, (x, y) in enumerate(zip(s["A"][i], s["B"][j])):
            (ma, qa), (mb_, qb) = val(jb.a, x), val(jb.b, y)
            m, q = ma * mb_, qa + qb
            if vec:
                (m1, q1), (m2, q2) = (
                    val(jb.scale, s["SFA"][i][kk // vec]),
                    val(jb.scale, s["SFB"][j][kk // vec]),
                )
                m, q = m * m1 * m2, q + q1 + q2
            tot += m << (q + 300)
    return M.encode(jb.d, int(tot < 0), abs(tot), -300, "rz") if tot else 0


def _exact_int(jb: Job, i: int, j: int) -> int:
    tot = 0 if jb.c is None else jb.c[i][j] - ((jb.c[i][j] >> 31) << 32)
    for s in jb.steps:
        if not s["en"]:
            tot = 0
        for x, y in zip(s["A"][i], s["B"][j]):
            xa = x - 256 if jb.a == "s8" and x & 0x80 else x
            yb = y - 256 if jb.b == "s8" and y & 0x80 else y
            tot += xa * yb
    return tot & 0xFFFFFFFF


# --------------------------------------------------------------------------- configs
def configs(cc: int) -> list:
    """The configurations measured on compute capability cc: every A x B pair of each kind's
    formats (f16 and bf16 alike: kind::f16 takes one format for both), each D format."""

    def c(variant, a, b, d, **kw):
        return {"variant": variant, "a": a, "b": b, "d": d, **kw}

    u8, u4 = {"scale": "ue8m0", "one_scale": 127}, {"scale": "ue4m3", "one_scale": 0x38}
    f8 = ("e4m3", "e5m2", "e2m3", "e3m2", "e2m1")
    cs = [c("f16", "f16", "f16", "f32"), c("f16", "f16", "f16", "f16"), c("f16", "bf16", "bf16", "f32"),
          c("tf32", "tf32", "tf32", "f32")]  # fmt: skip
    cs += [c("f8f6f4", x, y, d) for d in ("f32", "f16") for x in f8 for y in f8]
    if cc == 100:
        cs += [
            c("i8", x, y, "s32", sat=s)
            for x in ("s8", "u8")
            for y in ("s8", "u8")
            for s in (False, True)
        ]
    cs += [c("mxf8f6f4", x, y, "f32", **u8) for x in f8 for y in f8]
    cs += [
        c(v, "e2m1", "e2m1", "f32", **u8)
        for v in ("mxf4", "mxf4nvf4.b32", "mxf4nvf4.b16")
    ]
    cs.append(c("mxf4nvf4.b16", "e2m1", "e2m1", "f32", **u4))
    return cs


# The configurations in groups, one test method each (a GPU test has 10 minutes).
GROUPS = ("dense", "f8f6f4_f32", "f8f6f4_f16", "mxf8f6f4", "fp4")


def group_of(cfg: dict) -> str:
    kind = kind_of(cfg)
    if kind == "f8f6f4":
        return f"f8f6f4_{cfg['d']}"
    return {"mxf8f6f4": "mxf8f6f4", "mxf4": "fp4", "mxf4nvf4": "fp4"}.get(kind, "dense")


# Configurations the hardware refuses: (cc, cfg, how) with how "trap" (the MMA raises
# illegal instruction at run time) or "ptxas" (the compiler rejects the kind).
UNSUPPORTED = [
    (cc, {"variant": "f16", "a": "bf16", "b": "bf16", "d": "f16"}, "trap")
    for cc in (100, 103)
] + [(103, {"variant": "i8", "a": "s8", "b": "s8", "d": "s32"}, "ptxas")]


def cfg_name(cfg: dict) -> str:
    s = f"{cfg['variant']}:{cfg['a']}x{cfg['b']}->{cfg['d']}"
    return (
        s
        + (f"/{cfg['scale']}" if cfg.get("scale") else "")
        + ("/sat" if cfg.get("sat") else "")
    )


# ---------------------------------------------------------------------------- checks
DISTS = (("normal", True), ("wide", True), ("codes", False), ("cancel", True))


def suite(cfg: dict) -> dict:
    """The jobs of one configuration: exact (layouts: M = 128 and, dense kinds, M = 64;
    chained, with and without C), targeted (vectors on diagonals) and random (3 chained
    MMAs per distribution of DISTS)."""
    rng = random.Random(cfg_name(cfg))
    ex = [
        exact_job(cfg, rng, 128, 128, 2, True),
        exact_job(cfg, rng, 128, 64, 1, False),
    ]
    if not VARIANTS[cfg["variant"]][2]:
        ex += [
            exact_job(cfg, rng, 64, 64, 2, True),
            exact_job(cfg, rng, 64, 128, 1, False),
        ]
    rj = [random_job(cfg, rng, dist, 3, w) for dist, w in DISTS]
    return {"exact": ex, "targeted": jobs_of(cfg, vectors(cfg)), "random": rj}


def compare(rule: dict, jb: Job, d: list, where: list) -> list:
    """[(i, j, got, want)] of the outputs in `where` that differ from the model."""
    bad = []
    for i, j in where:
        want = jb.expect(rule, i, j)
        if d[i][j] != want:
            bad.append((i, j, d[i][j], want))
    return bad


def check(rule: dict, jobs: dict, ds: dict, off: int = 256) -> list:
    """Mismatch descriptions of a suite's D words: exact jobs against the exact sums, the
    others against the model (each diagonal entry and `off` random outputs per job)."""
    rng = random.Random(0)
    bad = []
    for jb, d in zip(jobs["exact"], ds["exact"]):
        bad += [f"exact M={jb.m} N={jb.n} [{i},{j}] {d[i][j]:#x} != {exact_value(jb, i, j):#x}"
                for i in range(jb.m) for j in range(jb.n) if d[i][j] != exact_value(jb, i, j)][:3]  # fmt: skip
    for phase in ("targeted", "random"):
        for jb, d in zip(jobs[phase], ds[phase]):
            for i, j, g, w in compare(rule, jb, d, cells(jb, rng, off))[:3]:
                lab = (
                    jb.vecs[i].label if phase == "targeted" and i == j else f"[{i},{j}]"
                )
                bad.append(f"{phase} {lab}: {g:#x} != model {w:#x}")
    return bad


def run_suite(cubin: bytes, jobs: dict) -> dict:
    """D words of every job of a suite, in one child."""
    order = [
        (ph, i) for ph in ("exact", "targeted", "random") for i in range(len(jobs[ph]))
    ]
    flat = run(cubin, [jobs[ph][i] for ph, i in order])
    out = {ph: [None] * len(jobs[ph]) for ph in jobs}
    for (ph, i), d in zip(order, flat):
        out[ph][i] = d
    return out


def cells(jb: Job, rng: random.Random, off: int) -> list:
    """The outputs of a job to check: the diagonal (each targeted vector) and `off`
    random others (all if off < 0)."""
    if off < 0:
        return [(i, j) for i in range(jb.m) for j in range(jb.n)]
    diag = [
        (i, i) for i in range(min(jb.m, jb.n, len(getattr(jb, "vecs", [])) or jb.m))
    ]
    return diag + [(rng.randrange(jb.m), rng.randrange(jb.n)) for _ in range(off)]


def neighbours(rule: dict, k: int) -> dict:
    """Rules one parameter away from `rule`, the alternatives its measurement rules out."""
    v: dict[str, dict] = {
        f"frac={f}": dict(rule, frac=f)
        for f in range(rule["frac"] - 3, rule["frac"] + 4)
        if f != rule["frac"]
    }
    other = "rne" if rule["round"] == "rz" else "rz"
    v["round=" + other] = dict(rule, round=other)
    v["trunc=rd"] = dict(rule, trunc="rd")
    v["acc=out"] = dict(rule, acc="out")
    if rule["align"] == "fields":
        v["align=value"] = dict(rule, align="value")
        v["align=inputs"] = dict(rule, align="inputs")
    if rule["align"] == "scales":
        v["align=fields"] = dict(rule, align="fields")
        v["unit=1"] = dict(rule, unit=1, align="fields")
    if rule["unit"] == 1 and not rule["vec"]:
        for g in (k // 2, k // 4):
            v[f"group={g}"] = dict(rule, group=g)
    if acc_alignment_shows(rule):
        v["acc_align=value"] = dict(rule, acc_align="value")
        v["zero_acc=aligns"] = dict(rule, zero_acc="aligns")
    return v


def acc_alignment_shows(rule: dict) -> bool:
    """Whether an input shows how a zero or subnormal accumulator aligns: one with products
    or units more than `frac` bits below its exponent field that still change D (bf16 and
    tf32 operands and ue8m0 scales with an f32 D, f16 operands with an f16 D); for the other
    configurations (narrow operands without scales, ue4m3 scales) every choice gives the
    same D words."""
    if rule["d"] == "f32":
        return rule["a"] in ("bf16", "tf32") or rule["scale"] == "ue8m0"
    return rule["d"] == "f16" and rule["a"] == "f16"


def invariance_jobs(cfg: dict) -> tuple:
    """(job, the same job at N = 64, at M = 64 or None): a random job of 2 MMAs, D 128 x 256."""
    rng = random.Random("inv" + cfg_name(cfg))
    jb = random_job(cfg, rng, "normal", 2, True, 256)
    n64 = Job(jb.variant, jb.a, jb.b, jb.d, 128, 64,
              [dict(s, B=s["B"][:64], **({"SFB": s["SFB"][:64]} if "SFB" in s else {})) for s in jb.steps],
              [r[:64] for r in jb.c], jb.scale, jb.sat)  # fmt: skip
    m64 = None
    if not VARIANTS[cfg["variant"]][2]:
        m64 = Job(jb.variant, jb.a, jb.b, jb.d, 64, 256, [dict(s, A=s["A"][:64]) for s in jb.steps],
                  jb.c[:64], jb.scale, jb.sat)  # fmt: skip
    return jb, n64, m64


def _out(**kw) -> None:
    print("LKVMMA " + json.dumps(kw, default=str), flush=True)


def _explore_cfg(cubins: dict, cfg: dict, rule: dict) -> None:
    """One configuration's report: its suite against the rule, the off-diagonal misses
    of its targeted jobs, each neighbouring rule's score, the digests."""
    name = cfg_name(cfg)
    jobs = suite(cfg)
    try:
        ds = run_suite(next(iter(cubins.values())), jobs)
    except RuntimeError as e:
        _out(cfg=name, error=str(e))
        return
    _out(cfg=name, phase="summary", bad=check(rule, jobs, ds)[:20])
    nb = neighbours(rule, VARIANTS[cfg["variant"]][1]) if cfg["variant"] != "i8" else {}
    score, nvec, rng = dict.fromkeys(nb, 0), 0, random.Random(1)
    for jb, d in zip(jobs["targeted"], ds["targeted"]):
        nvec += len(jb.vecs)
        for key, r in nb.items():
            score[key] += sum(
                jb.expect(r, i, i) == d[i][i] for i in range(len(jb.vecs))
            )
        for i, j, g, w in compare(rule, jb, d, cells(jb, rng, 256)[len(jb.vecs) :])[:6]:
            st, labels = jb.steps[0], [v.label for v in jb.vecs] + ["pad"] * jb.m
            _out(cfg=name, phase="off-miss", row=labels[i], col=labels[j], got=hex(g), want=hex(w), a=st["A"][i],
                 b=st["B"][j], c=None if jb.c is None else hex(jb.c[i][j]),
                 sfa=st["SFA"][i] if "SFA" in st else None, sfb=st["SFB"][j] if "SFB" in st else None)  # fmt: skip
    _out(cfg=name, phase="neighbours", vectors=nvec, scores=score,
         undecided=[key for key, sc in score.items() if sc == nvec])  # fmt: skip
    tj, td = jobs["targeted"], ds["targeted"]
    _out(cfg=name, phase="digests", gpu=targeted_digests(tj, lambda ji, i: td[ji][i][i]),
         model=targeted_digests(tj, lambda ji, i: tj[ji].expect(rule, i, i)))  # fmt: skip


def explore(cubins: dict, cc: int, group: str) -> None:
    """Measurement report (LKV_MMA_EXPLORE=1) of a group of configurations: each one's suite
    against the table's rule (where the table has none for this target and compiler, its
    rule on any pair), with the neighbouring rules' scores on the targeted vectors and the
    digests of their D words, as `LKVMMA {json}` lines."""
    first_ver = next(iter(cubins))
    for cfg in (c for c in configs(cc) if group_of(c) == group):
        try:
            rule = rule_for(cfg, f"sm_{cc}a", first_ver)
        except KeyError:
            rule = rule_for(cfg)
        _explore_cfg(cubins, cfg, rule)


# ----------------------------------------------------------------------------- tests
def compile_all(target: str, cc: int) -> dict:
    """{ptxas V-string: cubin} of the probe module for every ptxas in LKV_PTXAS that
    knows the target (12.8 does not know sm_103a)."""
    keys = set()
    for cfg in configs(cc) + [
        c for u, c, how in UNSUPPORTED if u == cc and how == "trap"
    ]:
        for steps, n, c in ((1, 128, True), (1, 128, False), (2, 128, True), (1, 64, False),
                            (2, 64, True), (3, 128, True), (3, 128, False), (2, 256, True)):  # fmt: skip
            keys.add((cfg["variant"], steps, n, c))
    src = module(target, sorted(keys))
    out = {}
    for p in PTXAS:
        try:
            cubin = ptxas_cubin(p, src, target)
        except subprocess.CalledProcessError as e:
            if b"is not defined for option 'gpu-name'" not in e.stderr:
                raise
            continue
        out[tma.tkinfo_version(cubin) or p] = cubin
    return out


class MmaNumericsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not PTXAS:
            raise unittest.SkipTest("no compiler: LKV_PTXAS")
        info = in_child(None, [])
        if info[0] != "info":
            raise unittest.SkipTest(f"no CUDA driver with a visible GPU ({info[1]})")
        cls.cc, cls.gpu = info[1], info[2]
        if cls.cc not in (100, 103):
            raise unittest.SkipTest(
                f"sm_{cls.cc}: the contracts cover sm_100 and sm_103"
            )
        cls.target = f"sm_{cls.cc}a"
        cls.cubins = compile_all(cls.target, cls.cc)

    def explore(self, group: str) -> None:
        if os.environ.get("LKV_MMA_EXPLORE") != "1":
            self.skipTest("measurement report: LKV_MMA_EXPLORE=1")
        _out(gpu=self.gpu, cc=self.cc, compilers=list(self.cubins), group=group)
        explore(self.cubins, self.cc, group)

    def test_explore_dense(self):
        self.explore("dense")

    def test_explore_f8f6f4_f32(self):
        self.explore("f8f6f4_f32")

    def test_explore_f8f6f4_f16(self):
        self.explore("f8f6f4_f16")

    def test_explore_mxf8f6f4(self):
        self.explore("mxf8f6f4")

    def test_explore_fp4(self):
        self.explore("fp4")

    def test_contract_names_this_target_and_compiler(self):
        """The table has a rule of every configuration in every shape the probes use for
        this target and each compiler (a toolchain bump fails here first)."""
        for cfg in configs(self.cc):
            jobs = suite(cfg)["exact"] + [jb for jb in invariance_jobs(cfg) if jb]
            shapes = sorted({(jb.m, jb.n) for jb in jobs})
            for ver in self.cubins:
                with self.subTest(compiler=ver, cfg=cfg_name(cfg)):
                    missing = [
                        mn
                        for mn in shapes
                        if not contract_for(cfg, self.target, ver, *mn)
                    ]
                    self.assertEqual(
                        missing,
                        [],
                        f"no rule for ({self.target}, {ver}) in {nc.MMA_TABLE.name}",
                    )

    def equals_model(self, group: str) -> None:
        """The configurations of a group, with the first compiler of LKV_PTXAS: exact jobs
        give the exact sums, targeted vectors and random chains the model's D words, and the
        targeted vectors' words are the recorded ones (fixtures/mma_targeted.json, if it has
        this target)."""
        ver, cubin = next(iter(self.cubins.items()))
        recorded = fixture().get(self.target, {})
        for cfg in (c for c in configs(self.cc) if group_of(c) == group):
            with self.subTest(compiler=ver, cfg=cfg_name(cfg)):
                jobs = suite(cfg)
                ds = run_suite(cubin, jobs)
                self.assertEqual(check(rule_for(cfg, self.target, ver), jobs, ds), [])
                if recorded:
                    td = ds["targeted"]
                    got = targeted_digests(
                        jobs["targeted"], lambda ji, i, td=td: td[ji][i][i]
                    )
                    self.assertEqual(got, recorded.get(cfg_name(cfg)))

    def test_mma_equals_model_dense(self):
        self.equals_model("dense")

    def test_mma_equals_model_f8f6f4_f32(self):
        self.equals_model("f8f6f4_f32")

    def test_mma_equals_model_f8f6f4_f16(self):
        self.equals_model("f8f6f4_f16")

    def test_mma_equals_model_mxf8f6f4(self):
        self.equals_model("mxf8f6f4")

    def test_mma_equals_model_fp4(self):
        self.equals_model("fp4")

    def same_bits(self, group: str) -> None:
        """The other compilers' cubins give the first one's D words on every targeted and
        random job of a group (so the model holds for them too)."""
        names = list(self.cubins)
        for cfg in (c for c in configs(self.cc) if group_of(c) == group):
            jobs = dict(suite(cfg), exact=[])
            ref = run_suite(self.cubins[names[0]], jobs)
            for ver in names[1:]:
                with self.subTest(compiler=ver, cfg=cfg_name(cfg)):
                    self.assertTrue(run_suite(self.cubins[ver], jobs) == ref)

    def test_every_compiler_gives_the_same_bits_dense(self):
        self.same_bits("dense")

    def test_every_compiler_gives_the_same_bits_f8f6f4_f32(self):
        self.same_bits("f8f6f4_f32")

    def test_every_compiler_gives_the_same_bits_f8f6f4_f16(self):
        self.same_bits("f8f6f4_f16")

    def test_every_compiler_gives_the_same_bits_mxf8f6f4(self):
        self.same_bits("mxf8f6f4")

    def test_every_compiler_gives_the_same_bits_fp4(self):
        self.same_bits("fp4")

    def test_same_bits_at_every_position_and_shape(self):
        """Determinism and shape independence: the same inputs give the same D words in
        five CTAs, in a second launch, with N = 64 instead of 256 and (dense kinds) with
        M = 64 instead of 128."""
        cubin = next(iter(self.cubins.values()))
        seen = set()
        for cfg in configs(self.cc):
            if (cfg["variant"], cfg["d"]) in seen:
                continue
            seen.add((cfg["variant"], cfg["d"]))
            with self.subTest(cfg=cfg_name(cfg)):
                jb, n64, m64 = invariance_jobs(cfg)
                d = run(cubin, [jb] * 5 + [n64] + ([m64] if m64 else []))
                self.assertTrue(all(x == d[0] for x in d[:5]))
                self.assertEqual(run(cubin, [jb])[0], d[0])
                self.assertEqual([r[:64] for r in d[0]], d[5])
                if m64:
                    self.assertEqual(d[0][:64], d[6])

    def test_unsupported_configurations(self):
        """bf16 inputs with an f16 D raise illegal instruction; ptxas rejects kind::i8 for
        sm_103a."""
        cubin = next(iter(self.cubins.values()))
        for cc, cfg, how in UNSUPPORTED:
            if cc != self.cc:
                continue
            with self.subTest(cfg=cfg_name(cfg), how=how):
                if how == "trap":
                    with self.assertRaisesRegex(RuntimeError, "CUDA error 715"):
                        run(
                            cubin, [exact_job(cfg, random.Random(0), 128, 128, 1, True)]
                        )
                else:
                    src = module(self.target, [(cfg["variant"], 1, 128, True)])
                    with self.assertRaises(subprocess.CalledProcessError):
                        ptxas_cubin(PTXAS[0], src, self.target)


if __name__ == "__main__":
    unittest.main()
