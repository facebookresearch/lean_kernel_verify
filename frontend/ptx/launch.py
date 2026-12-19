# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Launch facts the PTX frontend needs from the host: kernel parameters, CUtensorMap
descriptors and the tensors behind global addresses. Pure stdlib.

    ptx_params(ptx_text, entry=None) -> [{i, name, decl, kind, type, size, align}]
    host_bits(type, size, value) -> int  (a Triton launch's scalar parameter bytes)
    kir_value(bits, size, width) -> int  (the KIR param value of parameter bytes)
    record_value(entry, width) -> int    (kir_value of a LaunchRecord's scalar entry)
    decode(raw128) -> {dtype, elem_bits, tf32, rank, address, dims, strides_bytes, box,
                       estrides, interleave, swizzle, swizzle_atom, oob_nan, l2,
                       encoder_variant}
    kir_desc(decoded, elem_bytes) -> {shape, strides, box, elem_bytes, dim0_ratio}
    resolve(address, tensors, desc=None) -> [{tensor, storage, elem_off, match}]
    preferred_cluster(record) -> (preferred, regular) cluster dims | None
    views(spans, named) -> {view: {of, offset}}  (an input's views, kir.md change 31)
    merge_intended(intended, views, rows) -> intended  (named views merged into their roots)

Every refusal raises LaunchError with the reason.

The host adapters (frontend/ttgir, frontend/cute) build one LaunchRecord per launch in
dump.json from these: {kernel, entry, ptx: {file, sha256}, target, grid, block, cluster,
smem_dynamic, attrs, params: [ptx_params() entry + name, value?, fields?, tensormap?],
tensors, flags/config/specialization/sources/hinted/stale as today}. They check the
parameter list they pass against ptx_params (size and alignment of every parameter).

CUtensorMap layout (tiled mode; measured against cuTensorMapEncodeTiled on GB300, driver
13000, and CuTe DSL 4.4.2's software encoder). Little-endian u64 words w0..w15; dims
innermost first; k = dim index:

    w0[4:57]   global address >> 4
    w1[0:4]    encoder variant: 0 driver, 2 CuTe 4.4.2 (no KIR meaning); 1 is im2col
    w1[4:7]    rank - 1          w1[7:11]   device dtype code (_DTYPES)
    w1[11:13]  interleave        w1[13:15]  swizzle          w1[15]  OOB fill NaN
    w1[16]     TF32              w1[17:19]  L2 promotion     w1[19:21] swizzle atom
    w1[21]     encoder flag (set for large extents; no meaning)
    stride k (k = 1..rank-1, bytes >> 4): low 32 bits at bit 64 + 32k (w1[32:], w2,
               w3[:32]), high 4 bits at w3[32 + 4(k-1)]
    w4, w5, w6[0:32]   dims[k] - 1, 32 bits each
    w6[32 + 3k]        element stride[k] - 1, 3 bits
    w6[56:], w7[0:32]  box[k] - 1, 8 bits each
    w8, w9     driver-only hints (box bytes, swizzle); CuTe writes 0
    w10..w15   0
Fields of dims >= rank must be 0, like every bit outside a field: a descriptor with an
unknown bit is refused instead of guessed at.
"""

import math
import re
import struct


class LaunchError(Exception):
    """A parameter list, descriptor or address the frontend cannot represent exactly."""


# PTX fundamental types allowed in .param declarations -> bytes.
_TYPE_BYTES = {
    **{f"{k}8": 1 for k in "bus"}, **{f"{k}16": 2 for k in "bus"},
    **{f"{k}32": 4 for k in "bus"}, **{f"{k}64": 8 for k in "bus"},
    "b128": 16, "f16": 2, "bf16": 2, "f16x2": 4, "bf16x2": 4, "f32": 4, "f64": 8,
}  # fmt: skip

# `.param [.align A] .type [.ptr [.space] [.align P]] name[[N]]`; P is the pointee's
# alignment, not the parameter's.
_PARAM = re.compile(
    r"\.param\s+(?:\.align\s+(?P<align>\d+)\s+)?\.(?P<type>\w+)\s+"
    r"(?P<ptr>\.ptr(?:\s+\.(?:global|shared|const|local))?(?:\s+\.align\s+\d+)?\s+)?"
    r"(?P<name>[\w$%]+)\s*(?:\[\s*(?P<n>\d+)\s*\])?"
)
_ENTRY = re.compile(r"\.entry\s+([\w$%.]+)\s*(?:\(([^)]*)\))?")


def ptx_params(ptx_text: str, entry: str | None = None) -> list:
    """The parameters of a kernel, in order: {i, name, decl (normalized text), kind: 'ptr'
    (`.ptr`) | 'bytes' (an array, e.g. a CUtensorMap or a CuTe struct) | 'scalar', type
    (PTX type without the dot), size and align (bytes, of the parameter itself)}. `entry`
    picks one `.entry` of a module with several."""
    text = re.sub(r"//[^\n]*|/\*.*?\*/", "", ptx_text, flags=re.S)
    entries = {m.group(1): m.group(2) or "" for m in _ENTRY.finditer(text)}
    if entry is None:
        if len(entries) != 1:
            raise LaunchError(
                f"{len(entries)} .entry in the module ({', '.join(entries) or 'none'}): "
                "name one"
            )
        (entry,) = entries
    if entry not in entries:
        raise LaunchError(f"no .entry {entry} (have {', '.join(entries) or 'none'})")
    decls = [d.strip() for d in entries[entry].split(",")]
    return [_param(i, d) for i, d in enumerate(d for d in decls if d)]


def _param(i: int, decl: str) -> dict:
    decl = " ".join(decl.split())
    m = _PARAM.fullmatch(decl)
    if not m or m["type"] not in _TYPE_BYTES or (m["ptr"] and m["n"]):
        raise LaunchError(f"unsupported kernel parameter declaration: {decl}")
    size = _TYPE_BYTES[m["type"]]
    kind = "ptr" if m["ptr"] else "bytes" if m["n"] else "scalar"
    return {
        "i": i,
        "name": m["name"],
        "decl": decl,
        "kind": kind,
        "type": m["type"],
        "size": size * int(m["n"] or 1),
        "align": int(m["align"] or size),
    }


# Triton signature types of scalar parameters (a TTGIR LaunchRecord entry's `type`, whose
# `value` is the host value: frontend/ttgir/capture.py) -> (bytes, float format or None).
HOST_SCALARS = {
    "i1": (1, None), "u1": (1, None),
    **{f"{s}{8 * n}": (n, None) for s in "iu" for n in (1, 2, 4, 8)},
    "fp16": (2, "f16"), "bf16": (2, "bf16"), "fp32": (4, "f32"), "fp64": (8, "f64"),
}  # fmt: skip


def host_bits(ty: str, size: int, value) -> int:
    """The bytes (little-endian, unsigned) of a scalar parameter of Triton signature type
    `ty` and `size` bytes that a launch with host value `value` passes, as Triton's
    launcher packs it (third_party/nvidia/backend/driver.c): an integer's two's
    complement modulo 2^(8 size); fp16 the IEEE half, rounded to nearest even
    (PyFloat_Pack2); bf16 the high 16 bits of the value's float32 (truncated, not
    rounded); fp32 the float32, rounded to nearest even; fp64 the double. LaunchError for
    another type, a size that is not the type's, a float value of an integer type (its
    bits would be a guess), and a value beyond the finite range of fp16, bf16 or fp32
    (the C launcher packs garbage or infinity there, the ctypes one raises)."""
    if ty not in HOST_SCALARS:
        raise LaunchError(f"scalar parameter of type {ty!r}: its bits are unknown")
    want, fmt = HOST_SCALARS[ty]
    if size != want:
        raise LaunchError(f"a {ty} parameter of {size} bytes (a {ty} has {want})")
    if not isinstance(value, (int, float)) or (
        fmt is None and isinstance(value, float)
    ):
        raise LaunchError(f"{value!r} for a {ty} parameter: its bits are unknown")
    if fmt is None:
        return int(value) % (1 << 8 * size)
    try:
        x = float(value)
        if fmt == "f64":
            return struct.unpack("<Q", struct.pack("<d", x))[0]
        if fmt == "f16":
            return struct.unpack("<H", struct.pack("<e", x))[0]
        f32 = struct.unpack("<I", struct.pack("<f", x))[0]
    except OverflowError:
        raise LaunchError(
            f"{value!r} is beyond the range of a {ty} parameter"
        ) from None
    return f32 >> 16 if fmt == "bf16" else f32


def kir_value(bits: int, size: int, width: int) -> int:
    """The value of the KIR param of `width` bits (1, 32 or 64; kir.md: a signed value, an
    i1's 0 or 1) that holds the `size` bytes `bits` (unsigned) a kernel's ld.param reads
    (mem.py): those bits, as a signed value of the param's width; a parameter of fewer
    than 32 bits (an i32 param) zero-extended, the value expr.lower_narrow carries for its
    narrow register; an i1 param's 0 or 1. LaunchError for a parameter wider than the
    param."""
    n = 8 * size
    if not 0 <= bits < 1 << n:
        raise LaunchError(f"{bits:#x} is no {size}-byte parameter value")
    if width == 1 and bits in (0, 1):
        return bits
    if n == width:
        return bits - (1 << width) if bits >> (width - 1) else bits
    if n < 32 and width == 32:
        return bits
    raise LaunchError(f"a {size}-byte parameter value {bits:#x} in an i{width} param")


def record_value(rec: dict, width: int) -> int:
    """kir_value of a scalar entry of a LaunchRecord (a parameter or a struct field): a
    TTGIR entry's host `value` of its Triton `type` packed (host_bits), a CuTe or raw-PTX
    entry's bytes (`bytes`; a field's `value`, unsigned). LaunchError where the bits are
    unknown (a value of another type that is no unsigned integer)."""
    value, ty = rec.get("value"), rec.get("type")
    if "bytes" not in rec and ty in HOST_SCALARS:
        return kir_value(host_bits(ty, rec["size"], value), rec["size"], width)
    if not isinstance(value, int) or isinstance(value, bool) or value < 0:
        raise LaunchError(
            f"{value!r} for a parameter of type {ty!r}: its bits are unknown"
        )
    return kir_value(value, rec["size"], width)


# Device dtype code (w1[7:11]) -> (CUtensorMapDataType name, element bits).
_DTYPES = {
    0: ("UINT8", 8), 1: ("UINT16", 16), 2: ("UINT32", 32), 3: ("INT32", 32),
    4: ("UINT64", 64), 5: ("INT64", 64), 6: ("FLOAT16", 16), 7: ("FLOAT32", 32),
    8: ("FLOAT32_FTZ", 32), 9: ("FLOAT64", 64), 10: ("BFLOAT16", 16),
    11: ("16U4_ALIGN8B", 4), 12: ("16U4_ALIGN16B", 4), 13: ("16U6_ALIGN16B", 6),
}  # fmt: skip
_INTERLEAVE = ("NONE", "16B", "32B")
_SWIZZLE = ("NONE", "32B", "64B", "128B")
# The atoms of the 128B swizzles (host enums 3..6).
_ATOM = ("16B", "32B", "32B_FLIP_8B", "64B")
_L2 = ("NONE", "64B", "128B", "256B")


def decode(raw: bytes) -> dict:
    """The encode parameters of a 128-byte tiled CUtensorMap (layout in the module doc).
    dims and box are in elements of the descriptor's dtype (4- or 6-bit for the packed
    formats), strides_bytes are dims 1..rank-1."""
    if len(raw) != 128:
        raise LaunchError(f"CUtensorMap of {len(raw)} bytes (want 128)")
    bits = int.from_bytes(raw, "little")
    seen = ((1 << 128) - 1) << 512  # w8, w9: driver-only hints, any value

    def field(lo: int, n: int) -> int:
        nonlocal seen
        mask = ((1 << n) - 1) << lo
        seen |= mask
        return (bits & mask) >> lo

    variant = field(64, 4)
    if variant == 1:
        raise LaunchError("im2col CUtensorMap (w1[0:4] = 1)")
    if variant not in (0, 2):
        raise LaunchError(f"unknown CUtensorMap encoder variant w1[0:4] = {variant}")
    rank = field(68, 3) + 1
    code = field(71, 4)
    if rank > 5 or code not in _DTYPES:
        raise LaunchError(f"CUtensorMap with rank {rank}, dtype code {code}")
    dtype, elem_bits = _DTYPES[code]
    interleave, tf32 = field(75, 2), field(80, 1)
    if interleave >= len(_INTERLEAVE) or (
        tf32 and dtype not in ("FLOAT32", "FLOAT32_FTZ")
    ):
        raise LaunchError(
            f"CUtensorMap interleave code {interleave}, TF32 bit on {dtype}"
        )
    out = {
        "dtype": dtype,
        "elem_bits": elem_bits,
        "tf32": bool(tf32),
        "rank": rank,
        "address": field(4, 53) << 4,
        "dims": [field(256 + 32 * k, 32) + 1 for k in range(rank)],
        "strides_bytes": [
            (field(64 + 32 * k, 32) | (field(224 + 4 * (k - 1), 4) << 32)) << 4
            for k in range(1, rank)
        ],
        "box": [field(440 + 8 * k, 8) + 1 for k in range(rank)],
        "estrides": [field(416 + 3 * k, 3) + 1 for k in range(rank)],
        "interleave": _INTERLEAVE[interleave],
        "swizzle": _SWIZZLE[field(77, 2)],
        "swizzle_atom": _ATOM[field(83, 2)],
        "oob_nan": bool(field(79, 1)),
        "l2": _L2[field(81, 2)],
        "encoder_variant": variant,
    }
    field(85, 1)  # encoder flag
    unknown = bits & ~seen
    if unknown:
        words = [(i, (unknown >> 64 * i) & ((1 << 64) - 1)) for i in range(16)]
        raise LaunchError(
            "CUtensorMap with unknown bits: "
            + ", ".join(f"w{i} & {w:#x}" for i, w in words if w)
        )
    return out


def kir_desc(d: dict, elem_bytes: int) -> dict:
    """A decoded descriptor as a KIR `desc` over elements of `elem_bytes` (the base
    tensor's), in KIR order (outermost first): {shape, strides (elements), box, elem_bytes,
    dim0_ratio}. Dim 0 is converted from the descriptor's dtype to KIR elements by
    dim0_ratio = (num, den): x -> x * num / den, exact or refused. That expresses packed
    sub-byte data in bytes (4-bit: (1, 2), 6-bit: (3, 4)) like the CuTe frontend
    (ops_mem.py, `pack`), and a dtype wider than the element in elements (`scale`). The
    transaction bytes of one TMA are prod(box) * elem_bytes: for the packed formats the
    packed global bytes, also for 16U4_ALIGN16B / 16U6_ALIGN16B whose shared-memory copy
    expands (measured: tests/ptx/test_gpu_tma_subbyte.py). Callers convert a dim-0 TMA
    coordinate c the same way, asserting c % den == 0 at runtime (a packed format: the
    coarser multiple the hardware takes, tma._PACKED)."""
    if d["interleave"] != "NONE" or any(e != 1 for e in d["estrides"]):
        raise LaunchError(
            f"TMA descriptor with interleave {d['interleave']}, element strides "
            f"{d['estrides']} (KIR boxes are dense)"
        )
    g = math.gcd(d["elem_bits"], 8 * elem_bytes)
    num, den = d["elem_bits"] // g, 8 * elem_bytes // g

    def dim0(x: int, what: str) -> int:
        if x * num % den:
            raise LaunchError(
                f"TMA {what} {x} x {d['elem_bits']} bits is not a whole number of "
                f"{elem_bytes}-byte elements"
            )
        return x * num // den

    strides = [1]
    for s in d["strides_bytes"]:
        if s % elem_bytes:
            raise LaunchError(f"TMA stride {s} B over {elem_bytes}-byte elements")
        strides.append(s // elem_bytes)
    shape = [dim0(d["dims"][0], "dim-0 extent"), *d["dims"][1:]]
    box = [dim0(d["box"][0], "dim-0 box"), *d["box"][1:]]
    return {
        "shape": shape[::-1],
        "strides": strides[::-1],
        "box": box[::-1],
        "elem_bytes": elem_bytes,
        "dim0_ratio": (num, den),
    }


_MATCH_ORDER = {"exact": 0, "inside": 1, "shifted": 2}


def resolve(address: int, tensors: dict, desc: dict | None = None) -> list:
    """The named tensors a global byte address may point into, best first:
    [{tensor, storage: [lo, hi), elem_off, match}] with elem_off = (address - data_ptr) /
    elem_bytes (signed) and match
      'exact'   the tensor's data pointer (a view starting there),
      'inside'  inside the tensor's storage (an aliasing view, an offset),
      'shifted' below the storage, but the in-extent span of `desc` (decoded descriptor at
                `address`) overlaps it and walks the tensor's strides: a base shifted
                back by whole rows, like a ragged TMA tensor (base - 2^30 rows);
                elem_off is negative.
    `tensors`: {name: {data_ptr, storage: [lo, hi), elem_bytes, shape, strides
    (elements)}}, the capture snapshot. Tensors with empty storage (zero-length tensors,
    data_ptr 0) never match, and an address that is not on an element boundary of a
    tensor does not match it. All candidates are reported: the caller refuses only when an
    annotation depends on the choice."""
    out: list[dict] = []
    for name in sorted(tensors):
        t = tensors[name]
        lo, hi = t["storage"]
        delta = address - t["data_ptr"]
        if hi <= lo or delta % t["elem_bytes"]:
            continue
        if delta == 0:
            match = "exact"
        elif lo <= address < hi:
            match = "inside"
        elif (
            desc is not None
            and address < lo < _span_end(desc)
            and _strides_agree(desc, t)
        ):
            match = "shifted"
        else:
            continue
        out.append(
            {
                "tensor": name,
                "storage": [lo, hi],
                "elem_off": delta // t["elem_bytes"],
                "match": match,
            }
        )
    return sorted(out, key=lambda c: _MATCH_ORDER[c["match"]])


class ViewError(LaunchError):
    """views()'s refusal: `kind` "gap" (written tensors whose memory overlaps in a way P0-3
    cannot count in one tensor) or "error" (a case that names several of them)."""

    def __init__(self, msg: str, kind: str = "gap") -> None:
        super().__init__(msg)
        self.kind = kind


def views(spans: list, named, outputs: set | None = None) -> dict:
    """The `views` of an input (kir.md change 31), from its launch's written tensors:
    `spans` [(name, storage, lo, hi, start, elem_bytes, order)], storage the memory's
    identity (its allocation, or None for one address space), [lo, hi) the bytes its
    elements occupy, start the address of its element 0 and `order` a tie-break. Spans that
    overlap in one storage form groups (transitively); every other member of a group is a
    view of its root: the first by order of the members `named` (the input's
    intended_writes: names, or names to regions) names with a checked region, else of those
    it names, else of all. A member named `unchecked` beside checked ones is left out and
    the rest regroup; it is then a view of the root of the one subgroup it overlaps,
    "unchecked" (P0-3 counts its writes where they land in the root's intended region, and
    checks nothing else of it), or of none if it overlaps only members left out too. A
    view `named` names too merges its region into its root's (merge_intended). Returns
    {view: {"of": root, "offset": its element 0 in the root's elements, "unchecked"?: true}};
    with `outputs` (the members that are output tensors), none for an output whose root is
    no output (a workspace: P0-3 would count the output's writes in a tensor without an
    intended region; the output keeps its own intended_writes entry, which P0-3 requires).
    ViewError: members of different element sizes or at an offset that is no whole
    element, or a member named `unchecked` that overlaps several subgroups."""
    by_storage: dict = {}
    for s in spans:
        by_storage.setdefault(s[1], []).append(s)
    out = {}
    for ss in by_storage.values():
        for g in _overlap_groups(ss):
            if len(g) > 1:
                out |= _group_views(g, named)
    if outputs is None:
        return out
    return {x: v for x, v in out.items() if x not in outputs or v["of"] in outputs}


def _overlap_groups(ss: list) -> list:
    """The spans `ss` (of one storage) in groups that overlap, transitively."""
    groups: list = []
    hi = 0
    for s in sorted(ss, key=lambda s: (s[2], s[6])):
        if groups and s[2] < hi:
            groups[-1].append(s)
            hi = max(hi, s[3])
        else:
            groups.append([s])
            hi = s[3]
    return groups


def _region(named, name: str):
    return named.get(name) if isinstance(named, dict) else None


def _group_views(g: list, named) -> dict:
    marked = [s for s in g if s[0] in named]
    checked = [s for s in marked if _region(named, s[0]) != "unchecked"]
    if checked and len(checked) < len(marked):
        loose = [s for s in marked if _region(named, s[0]) == "unchecked"]
        subs = _overlap_groups([s for s in g if s not in loose])
        out = {}
        for sub in subs:
            if len(sub) > 1:
                out |= _group_views(sub, named)
        for u in loose:
            hit = [sub for sub in subs if any(u[2] < s[3] and s[2] < u[3] for s in sub)]
            if len(hit) > 1:
                names = ", ".join(sorted(_root(sub, named)[0] for sub in hit))
                raise ViewError(f"the written tensor {u[0]} (unchecked) overlaps in memory the "
                                f"written tensors {names}, which do not overlap each other: P0-3 "
                                "cannot count its writes in one tensor")  # fmt: skip
            if hit:
                out[u[0]] = {**_view(u, _root(hit[0], named)), "unchecked": True}
        return out
    root = _root(g, named)
    return {s[0]: _view(s, root) for s in g if s is not root}


def _root(g: list, named):
    marked = [s for s in g if s[0] in named]
    checked = [s for s in marked if _region(named, s[0]) != "unchecked"]
    return min(checked or marked or g, key=lambda s: s[6])


def _view(s, root) -> dict:
    e = root[5]
    if s[5] != e or (s[4] - root[4]) % e:
        why = (
            "different element sizes"
            if s[5] != e
            else "an offset that is no whole element"
        )
        raise ViewError(f"the written tensors {s[0]} and {root[0]} overlap in memory with "
                        f"{why}: P0-3 cannot count their writes in one tensor")  # fmt: skip
    return {"of": root[0], "offset": (s[4] - root[4]) // e}


def merge_intended(intended: dict, views_: dict, rows: dict) -> dict:
    """The input's intended_writes with the entry of each view it names merged into its
    root's (kir.md change 31: a view has no entry; e.g. a tensor named with its TMA
    descriptor, the descriptor's rows the full tiles and the tensor's the tail rows): the
    view's rows become the root's at the view's offset, which `rows` (name -> (row
    stride, inner dims, row count), in elements) must show to be whole rows of the same
    layout, and the root's region is the union; a view's `all` is its own rows. An
    "unchecked" view's `unchecked` entry goes (its writes count in the root's region,
    views). ViewError ("error"): regions that name a row twice (P0-3 counts the writes of
    both in one memory, so each row once in all), a region `all` (of a view without a row
    count), `all_rows_of_segments` or `unchecked` beside another non-empty one, or rows
    that are no whole rows of the root's."""
    out = dict(intended)
    for x in sorted(views_):
        if x not in out:
            continue
        if views_[x].get("unchecked"):
            out.pop(x)
            continue
        y, off = views_[x]["of"], views_[x]["offset"]
        out[y] = _merged(x, out.pop(x), y, out.get(y, []), off, rows)
    return out


def _merged(x: str, rx, y: str, ry, off: int, rows: dict):
    if rx == []:
        return ry
    if rx == "unchecked" and ry in ("unchecked", []):
        return "unchecked"
    lx, ly = _canonical_rows(rows.get(x)), _canonical_rows(rows.get(y))
    if lx is None or lx != ly or off % lx[0]:
        raise ViewError(f"intended_writes names {x} and {y}, whose memory overlaps, and the rows of "
                        f"{x} are no whole rows of {y}'s layout: name one of them", "error")  # fmt: skip
    shift = off // lx[0]
    if rx == "all" and len(rows.get(x) or ()) > 2:  # (the view's rows, not the root's)
        rx = [[0, rows[x][2]]]
    if isinstance(rx, str) or isinstance(ry, str):
        if ry == [] and shift == 0 and rx != "unchecked":
            return rx
        raise ViewError(f"intended_writes names {x} ({rx!r}) and {y} ({ry!r}), whose memory "
                        "overlaps: P0-3 counts the writes of both in one memory, so name one of "
                        "them, or disjoint row ranges", "error")  # fmt: skip
    moved = [[lo + shift, hi + shift] for lo, hi in rx]
    for lo, hi in moved:
        for a, b in ry:
            if max(lo, a) < min(hi, b):
                raise ViewError(f"intended_writes names rows [{max(lo, a)}, {min(hi, b)}) of the "
                                f"memory of both {x} and {y}: P0-3 counts the writes of both in "
                                "one memory, each row once in all", "error")  # fmt: skip
    return sorted(ry + moved)


def _canonical_rows(rows):
    """Rows (row stride, inner dims; a row count after them is ignored) with the inner dims
    of extent 1 dropped and each dim whose stride is the next one's extent times stride
    merged into it: two layouts of the same elements per row compare equal (a tensor
    [N, 2, 128] and its descriptor [N, 256])."""
    if rows is None:
        return None
    stride, inner = rows[0], rows[1]
    out: list = []
    for n, s in reversed([(n, s) for n, s in inner if n != 1]):
        if out and s == out[-1][0] * out[-1][1]:
            m, t = out.pop()
            out.append((n * m, t))
        else:
            out.append((n, s))
    return stride, tuple(reversed(out))


def preferred_cluster(record: dict) -> tuple | None:
    """(preferred, regular) cluster dims of a LaunchRecord whose launch asks for a
    preferred cluster other than its cluster dims (attrs.preferred_cluster, the launch
    attribute cudaLaunchAttributePreferredClusterDimension; regular: its cluster, 1 x 1 x 1
    without one): the device may then run clusters of either size. None otherwise."""
    pref = (record.get("attrs") or {}).get("preferred_cluster")
    regular = tuple(record.get("cluster") or (1, 1, 1))
    return (tuple(pref), regular) if pref and tuple(pref) != regular else None


def _span_end(d: dict) -> int:
    """One past the last byte within the descriptor's extents."""
    row = (d["dims"][0] * d["elem_bits"] + 7) // 8
    return (
        d["address"]
        + row
        + sum((n - 1) * s for n, s in zip(d["dims"][1:], d["strides_bytes"]))
    )


def _strides_agree(d: dict, t: dict) -> bool:
    """The tensor's non-contiguous dims (extent > 1) and the descriptor's dims 1.. walk
    the same set of byte strides (a ragged tensor adds a dim with an existing stride). A
    tensor without such a dim (1-D) is never a shifted candidate."""
    # ponytail: stride sets, not a dim-by-dim match; refine if two named tensors with the
    # same strides overlap one ragged span (both are reported, the caller refuses).
    eb = t["elem_bytes"]
    want = {s * eb for n, s in zip(t["shape"], t["strides"]) if n > 1 and s != 1}
    have = {s for n, s in zip(d["dims"][1:], d["strides_bytes"]) if n > 1 and s != eb}
    return bool(want) and want == have
