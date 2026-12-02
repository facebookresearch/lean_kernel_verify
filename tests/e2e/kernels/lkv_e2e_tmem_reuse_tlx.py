# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""TLX kernel of P1-1 "TMEM reuse ordered" (references/specs.md, "P1-1";
cases/tmem_reuse_tlx.json).

`accumulate`: one CTA computes ITEMS 128x64 fp32 tiles A @ B into one TMEM accumulator (A
and B are constant fp16 tiles the MMA warp writes into shared memory once). The MMA
partition (one warp) issues tile t's MMA, which commits to full[t]; the default partition
(4 warps) waits on full[t], loads the accumulator from tensor memory (tcgen05.ld), arrives on
`empty` and stores the tile to columns [64 t, 64 t + 64) of `out`. DRAIN=1: before it
overwrites the accumulator with the next tile the MMA partition waits on `empty` (the TLX
GEMM tutorials' tmem_empty handshake; P1-1 PASS). DRAIN=0 issues every MMA right away, so
tile t + 1's MMA may overwrite the accumulator while the default partition still loads tile
t (P1-1 F1 from the second tile on; with one tile nothing is reused: PASS). Loaded from this
directory like an exported source tree; `run_accumulate` is the case's host entry.
"""

import triton
import triton.language as tl
import triton.language.extra.tlx as tlx


@triton.jit
def accumulate(
    out_ptr,
    ITEMS: tl.constexpr,
    DRAIN: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    a = tlx.local_alloc((BM, BK), tl.float16, 1)
    b = tlx.local_alloc((BK, BN), tl.float16, 1)
    acc = tlx.local_alloc((BM, BN), tl.float32, 1, tlx.storage_kind.tmem)
    full = tlx.alloc_barriers(num_barriers=ITEMS, arrive_count=1)
    empty = tlx.alloc_barriers(num_barriers=1, arrive_count=1)
    with tlx.async_tasks():
        with tlx.async_task("default"):
            rows = tl.arange(0, BM)[:, None]
            cols = tl.arange(0, BN)[None, :]
            for t in tl.range(0, ITEMS):
                tlx.barrier_wait(full[t], 0)
                vals = tlx.local_load(acc[0])
                tlx.barrier_arrive(empty[0], 1)
                tl.store(out_ptr + rows * (ITEMS * BN) + t * BN + cols, vals)
        with tlx.async_task(num_warps=1):
            tlx.local_store(a[0], tl.full((BM, BK), 1.0, tl.float16))
            tlx.local_store(b[0], tl.full((BK, BN), 1.0, tl.float16))
            tlx.fence_async_shared()
            for t in tl.range(0, ITEMS):
                if DRAIN:
                    if t > 0:
                        tlx.barrier_wait(empty[0], (t - 1) & 1)
                tlx.async_dot(
                    a[0],
                    b[0],
                    acc[0],
                    use_acc=False,
                    mBarriers=[full[t]],
                    out_dtype=tl.float32,
                )


def run_accumulate(out, drain=1, BM=128, BN=64, BK=64):
    """out: [BM, ITEMS * BN] float32, one CTA."""
    if out.dim() != 2 or out.shape[0] != BM or out.shape[1] % BN:
        raise ValueError("accumulate takes a [128, 64 k] tensor")
    accumulate[(1,)](
        out, ITEMS=out.shape[1] // BN, DRAIN=drain, BM=BM, BN=BN, BK=BK, num_warps=4
    )
