# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""TLX kernels of P1-3 "async-proxy shared-memory accesses ordered" (references/specs.md,
"P1-3"; cases/proxy_fence_tlx.json).

`slot_reuse`: one shared-memory slot that a producer refills with a TMA load per tile and a
consumer reads with generic loads. The producer partition (one warp) waits for the slot to be
free (`empty`), expects the tile's bytes on `full` and issues the TMA load; the default
partition (4 warps) waits on `full`, reads the slot (`tlx.local_load`), adds it into an fp32
accumulator and releases the slot by arriving on `empty`; at the end it stores the
accumulated sum of the tiles. RELEASE 0 releases through a warp barrier every consumer thread
arrives on (`tlx.alloc_warp_barrier`), 1 through a barrier of count 1 that one thread arrives
on after the partition synchronizes (`tlx.barrier_arrive` of a task).

The generic reads and the next TMA load write the same bytes, so a proxy fence must lie
between them (PTX ISA, "Proxies"): FENCE 1 fences on the consumer after its reads, before its
release; 2 on the producer after its wait, before the copy; 0 not at all. With `insert`
(the default) the compiler adds the fence itself where the kernel has none (Triton's fence
insertion); `insert=False` compiles with `disable_all_nv_fence_insertion`, so FENCE 0 is the
race (P1-3 F1 from the second tile on).

`clc_tiles`: a CLC loop (TLX's `clc_producer`, and `clc_consumer` written out): each CTA
stores out[t] = t + 1 for its tile t, then cancels the launch of another CTA and takes its
tile, until no CTA is left (64 KB of shared memory per CTA, so that few CTAs are resident and
the others can be cancelled). The response of each `try_cancel` lands in shared memory through
the async proxy and the CTA reads it with a generic load (`clusterlaunchcontrol.query_cancel`
reads the register the load filled) before releasing it for the next `try_cancel`. FENCE 1
fences after the read, before the release, as `tlx.clc_consumer` does (PASS); 0 does not
(P1-3 F1 from the second `try_cancel` on).

Loaded from this directory like an exported source tree; `run_*` are the cases' host entries.
"""

import torch
import triton
import triton.language as tl
import triton.language.extra.tlx as tlx
from triton.tools.tensor_descriptor import TensorDescriptor


@triton.jit
def slot_reuse(
    x_desc,
    out_ptr,
    ROWS: tl.constexpr,
    COLS: tl.constexpr,
    TILES: tl.constexpr,
    FENCE: tl.constexpr,
    RELEASE: tl.constexpr,
):
    buf = tlx.local_alloc((ROWS, COLS), tl.float16, 1)
    full = tlx.alloc_barriers(num_barriers=1, arrive_count=1)
    if RELEASE == 0:
        empty = tlx.alloc_warp_barrier(num_barriers=1, num_warps=4)
    else:
        empty = tlx.alloc_barriers(num_barriers=1, arrive_count=1)
    with tlx.async_tasks():
        with tlx.async_task("default"):
            row = tl.program_id(0) * ROWS
            acc = tl.zeros((ROWS, COLS), tl.float32)
            for t in tl.range(0, TILES):
                tlx.barrier_wait(full[0], t & 1)
                acc += tlx.local_load(buf[0]).to(tl.float32)
                if FENCE == 1:
                    tlx.fence_async_shared()
                tlx.barrier_arrive(empty[0])
            rows = row + tl.arange(0, ROWS)[:, None]
            cols = tl.arange(0, COLS)[None, :]
            tl.store(out_ptr + rows * COLS + cols, acc)
        with tlx.async_task(num_warps=1):
            row = tl.program_id(0) * ROWS
            for t in tl.range(0, TILES):
                tlx.barrier_wait(empty[0], (t & 1) ^ 1)
                if FENCE == 2:
                    tlx.fence_async_shared()
                tlx.barrier_expect_bytes(full[0], ROWS * COLS * 2)
                tlx.async_descriptor_load(x_desc, buf[0], [row, t * COLS], full[0])


def run_slot_reuse(x, out, fence=1, release=0, insert=True, ROWS=64, COLS=64):
    """x: [blocks * ROWS, TILES * COLS] float16; out: [blocks * ROWS, COLS] float32, per row
    block the sum of its tiles. One program per row block."""
    if x.dim() != 2 or x.shape[0] % ROWS or x.shape[1] % COLS:
        raise ValueError("slot_reuse takes a 2-D tensor of whole tiles")
    if out.shape != (x.shape[0], COLS) or out.dtype != torch.float32:
        raise ValueError("slot_reuse writes a float32 [rows, COLS] sum")
    desc = TensorDescriptor.from_tensor(x, block_shape=[ROWS, COLS])
    slot_reuse[(x.shape[0] // ROWS,)](
        desc,
        out,
        ROWS=ROWS,
        COLS=COLS,
        TILES=x.shape[1] // COLS,
        FENCE=fence,
        RELEASE=release,
        disable_all_nv_fence_insertion=not insert,
    )


@triton.jit
def clc_tiles(out_ptr, FENCE: tl.constexpr):
    # 64 KB of shared memory, so that few CTAs are resident per SM and CLC has CTAs to cancel
    # (written after the loop: the allocator may give it the response's bytes, which then
    # landed, before the loop it would be a generic write the first response overwrites)
    pad = tlx.local_alloc((128, 128), tl.float32, 1)
    ctx = tlx.clc_create_context(num_consumers=1)
    tile = tl.program_id(0)
    p_producer = 1
    p_consumer = 0
    while tile != -1:
        tlx.clc_producer(ctx, p_producer)
        p_producer ^= 1
        tl.store(out_ptr + tile, tile + 1)
        # tlx.clc_consumer, its fence only with FENCE
        tlx.barrier_wait(tlx.local_view(ctx._clc_mbars_full, 0), p_consumer)
        tile = tlx._clc_query(tlx.local_view(ctx._clc_responses, 0))[0]
        if FENCE == 1:
            tlx.fence_async_shared()
        tlx.barrier_arrive(tlx.local_view(ctx._clc_mbars_empty, 0), pred=tile >= 0)
        p_consumer ^= 1
    tlx.local_store(pad[0], tl.zeros((128, 128), tl.float32))


def run_clc_tiles(out, fence=1, insert=True):
    """out: [tiles] int32, out[t] = t + 1. One program per tile; CLC hands the tiles of
    the CTAs it cancels to the running ones."""
    if out.dim() != 1 or out.dtype != torch.int32:
        raise ValueError("clc_tiles writes a 1-D int32 tensor")
    clc_tiles[(out.shape[0],)](
        out, FENCE=fence, disable_all_nv_fence_insertion=not insert
    )
