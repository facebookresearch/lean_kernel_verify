# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""CUtensorMap encoding on the CPU host (rawptx driver stand-in).

`encode(...)` is cuTensorMapEncodeTiled: it checks the twelve arguments against the
requirements cuda.h documents (frontend/ttgir/tensormaps.py `_layout_problems`,
`_mode_problems`, the TLX dump's checks: an argument outside them fails the dump, since
what the driver answers there is not modeled) and returns the 128 CUtensorMap bytes in the
tiled layout frontend/ptx/launch.py documents and decodes (measured against the driver on
GB300, driver 13000): every field launch.decode reads is written as the driver writes it,
so `launch.decode(encode(...))` gives back the arguments. Not written: the driver-only
hint words w8 and w9 (launch.decode ignores them; the analysis never reads them), which
stay 0. The encoder flag w1[21] is set as the driver sets it for large tensors (a byte
span of at least 128 KiB, tests/ptx/fixtures/tmaps.py DRIVER); it has no KIR meaning.

`replace_address(raw, address)` is cuTensorMapReplaceAddress: the global address field
w0[4:57] rewritten, every other bit kept (the driver checks the new address's alignment).
"""

from ..ptx import launch as ptx_launch
from ..ttgir import tensormaps as T

# CUtensorMapDataType (cuda.h, host enum) -> (device dtype code w1[7:11], TF32 bit w1[16])
HOST_TO_DEVICE = {
    0: (0, 0), 1: (1, 0), 2: (2, 0), 3: (3, 0), 4: (4, 0), 5: (5, 0), 6: (6, 0),
    7: (7, 0), 8: (9, 0), 9: (10, 0), 10: (8, 0), 11: (7, 1), 12: (8, 1),
    13: (11, 0), 14: (12, 0), 15: (13, 0),
}  # fmt: skip
# CUtensorMapSwizzle -> (swizzle w1[13:15], swizzle atom w1[19:21])
SWIZZLES = {0: (0, 0), 1: (1, 0), 2: (2, 0), 3: (3, 0), 4: (3, 1), 5: (3, 2), 6: (3, 3)}
LARGE = 1 << 17  # bytes: the driver sets the encoder flag w1[21] at or above this span


class EncodeError(RuntimeError):
    """cuTensorMapEncodeTiled / ReplaceAddress arguments the stand-in does not model."""


def check(out, code, rank, address, dims, strides, box, estrides, modes) -> None:
    """EncodeError unless the arguments meet cuda.h's documented requirements."""
    if not 1 <= rank <= 5:
        raise EncodeError(f"cuTensorMapEncodeTiled: tensorRank {rank} (cuda.h: 1 to 5)")
    wide = code in (14, 15) or modes[0] == 2
    bad = T._layout_problems(out, code, address, dims, strides, box, estrides, wide)
    bad += T._mode_problems(code, rank, box, *modes)
    if bad:
        raise EncodeError("cuTensorMapEncodeTiled arguments outside the requirements "
                          "cuda.h documents: " + "; ".join(bad))  # fmt: skip


def encode(code, rank, address, dims, strides, box, estrides, interleave, swizzle, l2,
           oob) -> bytes:  # fmt: skip
    """The 128 bytes of a tiled CUtensorMap (module doc); the arguments are checked."""
    dev, tf32 = HOST_TO_DEVICE[code]
    sw, atom = SWIZZLES[swizzle]
    bits = (address >> 4) << 4
    bits |= (rank - 1) << 68 | dev << 71 | interleave << 75 | sw << 77 | oob << 79
    bits |= tf32 << 80 | l2 << 81 | atom << 83
    elem_bits = T.HOST_DTYPES[code][1]
    span = (dims[0] * elem_bits + 7) // 8 + sum(
        (n - 1) * s for n, s in zip(dims[1:], strides)
    )
    if span >= LARGE:
        bits |= 1 << 85
    for k in range(1, rank):
        s = strides[k - 1] >> 4
        bits |= (s & 0xFFFFFFFF) << (64 + 32 * k)
        bits |= (s >> 32) << (224 + 4 * (k - 1))
    for k in range(rank):
        bits |= (dims[k] - 1) << (256 + 32 * k)
        bits |= (estrides[k] - 1) << (416 + 3 * k)
        bits |= (box[k] - 1) << (440 + 8 * k)
    raw = bits.to_bytes(128, "little")
    got = ptx_launch.decode(raw)  # the decoder reads back exactly the arguments
    want = {"rank": rank, "address": address, "dims": list(dims),
            "strides_bytes": list(strides[: rank - 1]), "box": list(box),
            "estrides": list(estrides)}  # fmt: skip
    if any(got[k] != v for k, v in want.items()):
        raise EncodeError(f"internal: the encoding decodes to {got}, not {want}")
    return raw


def replace_address(raw: bytes, address: int) -> bytes:
    """The CUtensorMap `raw` with its global address replaced."""
    bits = int.from_bytes(raw, "little")
    mask = ((1 << 53) - 1) << 4
    return ((bits & ~mask) | ((address >> 4) << 4)).to_bytes(128, "little")


def address_problem(raw: bytes, address: int) -> str | None:
    """Why cuTensorMapReplaceAddress refuses `address` for `raw` (cuda.h: aligned as
    cuTensorMapEncodeTiled's globalAddress), else None."""
    d = ptx_launch.decode(raw)
    wide = d["interleave"] == "32B" or d["dtype"] in ("16U4_ALIGN16B", "16U6_ALIGN16B")
    unit = 32 if wide else 16
    return (
        f"globalAddress {address:#x} is not {unit}-byte aligned"
        if address % unit
        else None
    )
