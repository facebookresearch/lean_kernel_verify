# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""CuTe DSL kernel of P1-2 "async store sources reuse ordered" (references/specs.md, "P1-2";
cases/store_reuse_staging_cute.json), the CuTe twin of lkv_e2e_store_reuse_tlx.py
`staging`.

`Staging`: one CTA of 128 threads writes the 64x64 fp16 tiles of x (TILES = columns / 64)
through one shared-memory staging buffer: each tile is written into the buffer by every
thread (32 elements each), then a proxy fence, a CTA barrier and a TMA store of the buffer
issued by thread 0. drain=True: before the buffer is written again thread 0 waits for the
previous store to have read it (`cp.async.bulk.wait_group.read 0`) and the CTA syncs;
drain=False writes it right away: the classic staging-buffer race (P1-2 F1 from the second
tile on). `run` is the case entry and `args` its builder. Loaded from this directory like an
exported source tree.
"""

import cutlass
import cutlass.cute as cute
import torch
from cutlass.cute.nvgpu import cpasync
from cutlass.cute.runtime import from_dlpack

ROWS, COLS, THREADS = 64, 64, 128


class Staging:
    def __init__(self, drain: bool):
        self.drain = drain

    @cute.jit
    def __call__(self, mX: cute.Tensor):
        smem_layout = cute.make_layout((ROWS, COLS), stride=(COLS, 1))
        atom, mX_tma = cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileS2GOp(), mX, smem_layout, (ROWS, COLS)
        )
        self.kernel(atom, mX_tma, smem_layout).launch(
            grid=(1, 1, 1), block=(THREADS, 1, 1), smem=ROWS * COLS * 2 + 128
        )

    @cute.kernel
    def kernel(self, atom: cute.CopyAtom, mX: cute.Tensor, smem_layout: cute.Layout):
        tidx, _, _ = cute.arch.thread_idx()
        smem = cutlass.utils.SmemAllocator()
        sX = smem.allocate_tensor(cutlass.Float16, smem_layout, byte_alignment=128)
        gX = cute.local_tile(mX, (ROWS, COLS), (0, None))
        tXsX, tXgX = cpasync.tma_partition(
            atom,
            0,
            cute.make_layout(1),
            cute.group_modes(sX, 0, 2),
            cute.group_modes(gX, 0, 2),
        )
        for t in cutlass.range(cute.size(gX, mode=[2]), unroll=1):
            if cutlass.const_expr(self.drain):
                if tidx == 0:
                    cute.arch.cp_async_bulk_wait_group(0, read=True)
                cute.arch.barrier()
            for i in cutlass.range_constexpr(ROWS * COLS // THREADS):
                e = tidx + i * THREADS
                sX[e // COLS, e % COLS] = cutlass.Float16(1.0)
            cute.arch.fence_proxy("async.shared", space="cta")
            cute.arch.barrier()
            if tidx == 0:
                cute.copy(atom, tXsX, tXgX[None, t])
                cute.arch.cp_async_bulk_commit_group()
        if tidx == 0:
            cute.arch.cp_async_bulk_wait_group(0, read=True)


def run(x: torch.Tensor, drain: bool = True) -> None:
    if x.dim() != 2 or x.shape[0] != ROWS or x.shape[1] % COLS:
        raise ValueError("staging takes a [64, 64 k] tensor")
    m = from_dlpack(x, assumed_align=16)
    cute.compile(Staging(drain), m)(x)


def args(inp: dict):
    x = torch.zeros(ROWS, COLS * inp["tiles"], dtype=torch.float16)
    return [x], {"drain": inp["drain"]}, {}
