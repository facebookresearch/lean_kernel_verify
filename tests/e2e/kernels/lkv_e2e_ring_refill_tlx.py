# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""A producer refills two shared-memory slots in rotation after consumers release them."""

import torch
import triton
import triton.language as tl
import triton.language.extra.tlx as tlx
from triton.tools.tensor_descriptor import TensorDescriptor


@triton.jit
def ring_refill(x_desc, out, TILES: tl.constexpr, FENCE: tl.constexpr):
    buf = tlx.local_alloc((64, 64), tl.float16, 2)
    full = tlx.alloc_barriers(num_barriers=2, arrive_count=1)
    empty = tlx.alloc_warp_barrier(num_barriers=2, num_warps=4)
    with tlx.async_tasks():
        with tlx.async_task("default"):
            acc = tl.zeros((64, 64), tl.float32)
            for t in tl.range(0, TILES):
                slot, phase = t & 1, (t >> 1) & 1
                tlx.barrier_wait(tlx.local_view(full, slot), phase)
                acc += tlx.local_load(tlx.local_view(buf, slot)).to(tl.float32)
                if FENCE == 1:
                    tlx.fence("async_shared")
                tlx.barrier_arrive(tlx.local_view(empty, slot))
                if FENCE == 2:
                    tlx.fence("async_shared")
            rows = tl.program_id(0) * 64 + tl.arange(0, 64)[:, None]
            cols = tl.arange(0, 64)[None, :]
            tl.store(out + rows * 64 + cols, acc)
        with tlx.async_task(num_warps=1):
            for t in tl.range(0, TILES):
                slot, phase = t & 1, (t >> 1) & 1
                if t >= 2:
                    tlx.barrier_wait(tlx.local_view(empty, slot), phase ^ 1)
                barrier = tlx.local_view(full, slot)
                tlx.barrier_expect_bytes(barrier, 64 * 64 * 2)
                tlx.async_descriptor_load(
                    x_desc,
                    tlx.local_view(buf, slot),
                    [tl.program_id(0) * 64, t * 64],
                    barrier,
                )


def run_ring_refill(x, out, fence=0):
    if x.dim() != 2 or x.shape[0] % 64 or x.shape[1] % 64:
        raise ValueError("expected a two-dimensional input of whole tiles")
    if out.shape != (x.shape[0], 64) or out.dtype != torch.float32:
        raise ValueError("expected a float32 output with one tile per row block")
    desc = TensorDescriptor.from_tensor(x, block_shape=[64, 64])
    ring_refill[(x.shape[0] // 64,)](
        desc,
        out,
        TILES=x.shape[1] // 64,
        FENCE=fence,
        disable_all_nv_fence_insertion=True,
    )
