# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Gather noncontiguous rows twice into the same shared-memory slot."""

import triton
import triton.language as tl
import triton.language.extra.tlx as tlx
from triton.tools.tensor_descriptor import TensorDescriptor


@triton.jit
def gather4(x_desc, out, FENCE: tl.constexpr):
    slot = tlx.local_view(tlx.local_alloc((8, 64), tl.float16, 1), 0)
    full = tlx.local_view(tlx.alloc_barriers(1), 0)
    rows = tl.arange(0, 8)
    cols = tl.arange(0, 64)
    # One warp issues two gather4 messages, with eight offsets broadcast to all lanes.
    gather_layout: tl.constexpr = tlx.layout(shape=((32,), (8,)), stride=((0,), (1,)))
    offsets = tlx.require_layout(rows, gather_layout)
    for phase in tl.static_range(2):
        if phase == 1 and FENCE:
            tlx.fence("async_shared")
        tlx.barrier_expect_bytes(full, 8 * 64 * 2)
        tlx.async_descriptor_gather(x_desc, slot, 5 * offsets + 2 + phase, 64, full)
        tlx.barrier_wait(full, phase)
        values = tlx.local_load(slot)
        tl.store(out + (phase * 8 + rows[:, None]) * 64 + cols[None, :], values)


def run_gather4(x, out, fence):
    desc = TensorDescriptor.from_tensor(x, block_shape=[1, 64])
    gather4[(1,)](
        desc, out, FENCE=fence, num_warps=1, disable_all_nv_fence_insertion=True
    )
