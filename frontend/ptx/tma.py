# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""TMA and bulk copies of the PTX frontend: tensor-map descriptors,
the copy instructions and their KIR events.

    PREFIXES                          the event mnemonics mem.Memory.execute routes here
    CLOSE_ALL                         the shared-memory writes that close every staging
                                      buffer
    Tma(mem, records)                 one per kernel variant (mem.Memory.tma); mem.py and
        symbol(name, w)               interp.py route here the address of a descriptor
        cvta_param(tr, i)             parameter, cvta.param, every st.shared (a tensormap
        staging_store(tr, i, maybe)   staging buffer's zeroing), every other write of
        close_staging(tr, a, nbytes)  shared memory, and the cp.async.bulk*,
        execute(tr, i, mnemonic)      cp.reduce.async.bulk* and tensormap.* rows
        facts() -> (descs, values)    after every role: Facts.descs and Facts.values
    desc_base(records, k, leaves, taken) -> tensor | None
                                      the base tensor of a CuTe descriptor parameter
                                      (translate.param_table)
    segment_dims(desc, tensor) -> [dim | None]
                                      the tensor dim each descriptor dim walks, for the
                                      descriptor's segments (family assembly)
    tkinfo_version(cubin) -> str | None
                                      the compiler V-string of a cubin (the ISSUE_PTXAS
                                      gate; CuTe assembly)

Descriptors.
  * Host: a `.param .align 64 .b8 p[128]` (param table kind "tensormap"). Its address is
    `%d:<p>` (`mov` of the symbol, zero-extended, `cvta.param`: generic addressing of the
    parameter space); only TMA operands may use it (mem.py refuses any other access
    through it; ld.param of the bytes is refused too). The KIR desc by policy
    `desc_names`: "param" (TTGIR): named by its jit parameter, shape/strides the kernel's
    own params `<name>.shape.i` (i32) and `<name>.stride.i` (i64) that Triton passes
    after the tensormap, box and elem_bytes from the LaunchRecord's tensordesc value; "tma"
    (CuTe): `tma<k>_<base>` (k: its index among the kernel's tensormap params; base: the
    tensor its address resolves to, param_table "base"), shape/strides synthetic params
    `<name>.shape.i`/`<name>.stride.i` (i64) valued per launch by launch.decode ->
    launch.kir_desc over the base's elements (KIR order; packed sub-byte dim 0 in bytes,
    its coordinate converted by dim0_ratio with an assert that it is byte aligned), and
    `<name>.off` (i64) when a launch's base element offset is not 0 (a shifted, ragged
    base). The box must be the same in every launch. Zero-length (appendix E item 6): a
    descriptor at address 0 is a zero-length tensor's; the encoder's extent - 1 =
    0xFFFFFFFF decodes to 2^32, taken as extent 0, as in the legacy frontend (whose extents
    are the tensor's shape, 0): it has no base and no footprint (no element is inside).
    But the hardware reads the extents 2^32, so a TMA through it would access memory at
    address 0: each TMA instruction on it is a KIR `assert false` per issuing thread (it
    fails wherever the instruction is issued). A descriptor null in some launches only
    has no base in those: refused (_make_host).
  * In-kernel (Triton `tl.make_tensor_descriptor`): a 128-byte shared
    staging buffer zeroed by one full warp (32 lanes x `st.shared.b32 0`, the exception
    to the st.shared drop rule) or filled by it with a template (a constant b32 word per
    lane: Triton packs the fields it knows at compile time, upstream #12689), which is
    decoded as the tiled CUtensorMap it is (launch.decode, its address bits 0; 32 words
    that are none are a plain store, and a replace or cp_fenceproxy of them is refused),
    then filled by `tensormap.replace` (global_address,
    elemtype, box_dim, global_dim, global_stride per dim; rank, which a 1-D descriptor
    leaves at the zeroed 0 = rank 1; element_stride 1, interleave 0; swizzle, fill and
    atomicity have no KIR meaning; a `.global` replace, editing a descriptor in global
    memory, is refused) and copied to global memory by `tensormap.cp_fenceproxy`,
    flow-sensitively: each cp_fenceproxy takes the fields written since its buffer's
    last zeroing (TLX reuses one buffer for dV and dK in a tile). Any other write of
    shared memory by the role closes the open buffers it may overlap (a later replace
    or cp_fenceproxy of one is refused): a st.shared, or a generic st/atom/red at a %S:
    (or %s:) address, the same bytes, unless its bytes are static and outside them; a
    write of a kind in CLOSE_ALL closes them all. The zeroing, the replaces and the
    cp_fenceproxy must be in one KIR statement list (masked branches only: a uniform
    branch or loop between them could skip one), with at least one issuing thread each.
    A TMA instruction whose descriptor address is the very address expression a
    cp_fenceproxy of the role wrote, earlier in the same loop iteration and in an
    enclosing branch, uses that descriptor (each tile writing it again is fine); so does
    one in loops entered since that write (in its iteration of the enclosing loops and in
    an enclosing branch) when none of those loops holds a tensormap.cp_fenceproxy, so no
    iteration of theirs rewrites it before the use (_kept_in_loops: the work item writes
    its descriptors, its tile loop uses them); anything else is refused. Stores and
    reduces through one are a clipped gstore/gatomic on the base
    (frontend/ttgir/to_kir.py _clipped_store; extents zero-extended, byte strides divided
    exactly). A load through one is the clipped gload footprint on the base (the elements
    it reads) plus, for its transaction bytes, a `tma_load` of the box descriptor
    `box_<eb>B_<d0>x<d1>...` on its mbarrier at coordinates 0: a KIR desc whose extents
    are the box (always inside), so its bytes are the box times the element bytes, as the
    hardware's (out-of-bounds fill included); the family assembly declares it (shape and
    strides constants, role input). The descriptor is the one the role wrote; nothing
    checks that another role does not rewrite its slot, or that the role does not rewrite
    it while a load through it is in flight (P1-2 checks the latter for stores only).
  * Bulk (non-tensor cp.async.bulk global -> shared): the 1-D descriptor `bulk_<T>_<n>`
    (box n elements of T) of the CuTe frontend; its shape (T's extent) and strides ([1])
    are the family assembly's (in its own tensor parameter names).

Events, by policy `tma` (frontend/cute/ops_mem.py, frontend/ttgir/to_kir.py):
  "desc" (TTGIR): `tma_load` (with bar, idx), `tma_store`, `tma_reduce` on a host
    descriptor, no base footprint. With the policy's `blocks`, a descriptor whose block
    is several hardware boxes has the block as its KIR box, and the messages Triton cuts
    a block into (the next ones of the first's opcode and descriptor in its basic block,
    before any other event) are one event at the first's coordinates, as the TTGIR
    frontend's: each later one must be at another box of the block under the same mask
    and mbarrier (_message). So is one instruction whose statically known issuing
    threads, one lane in each of several warps, issue exactly the block's boxes once each
    (a load on the role's one mbarrier: one event for all; _threads_block).
  "footprint" (CuTe): `tma_load` plus a `gload` of its footprint on the base (the box
    elements inside the extents: frontend/cute/ops_mem.py _box_footprint); a store or
    reduce is a `gstore`/`gatomic` of its footprint on the base.
  Bulk copies (both): g2s a `gload` of the n elements and a `tma_load` of the bulk
  descriptor (coordinate: the element offset) on the mbarrier; s2g a `gstore`; reduce a
  `gatomic`. commit_group/wait_group are drops (ops.py).
Through a select of descriptor parameters (_desc_leaves: nested up to 8 deep, each
condition one value in the role; LLVM merges `if s == 0: load(A, ..) elif s == 1: load(B,
..) else: load(C, ..)` into one instruction through nested selects of the descriptors'
addresses), a TMA load, store or reduce is, for each arm, the events of the instruction
through the arm's descriptor (coordinates, box, transaction bytes, footprint, landing, P1
events) under the role's mask and the arm's condition, the conjunction of the conditions
on its path: the arms exclude each other and cover every case (_arms). A block's messages
group per arm (_message). Any other select is an unknown provenance, refused, but a store
through one host and one in-kernel descriptor (_mixed_arms).
Issuing threads (measured on sm_100a and sm_103a hardware for every
compiler in ISSUE_PTXAS: tests/ptx/test_gpu_tma_issue.py). An instruction is issued under
the PTX's own predicates and elect.sync; one that at most one lane of each warp executes
(statically) is issued once per executing thread. One that several lanes of
a warp may execute follows ptxas's lowering, the same for every validated version:
  * TMA load and bulk g2s: once per executing lane, never merged (an ELECT loop issues
    each lane's copy with that lane's operands, identical ones too): a tma_load (its
    footprint gload, the bulk gload) per lane, with the lane's coordinates or offset; the
    lanes' complete_tx bytes add up (P0-4), each lane's box as below.
  * TMA reduce and bulk reduce: one gatomic (tma_reduce) per executing lane.
  * TMA store: in each warp, once per distinct run-time value of (descriptor address,
    every coordinate, shared source address) among the executing lanes, issued by the
    lowest lane of each group (ptxas's waterfall loop; equal values in lane-varying
    registers collapse). The L2 cache-policy operand is not part of the key.
  * Bulk s2g: the same waterfall keyed on (global destination, shared source); the size
    is a constant every lane shares (_bulk), so it never splits a group.
Such an instruction is refused (gap) unless the variant's compiler (policy `ptxas`: CuTe
the V-string of its cubin's .note.nv.tkinfo, tkinfo_version; TTGIR the `ptxas --version`
one frontend/ttgir/dump.py records in each LaunchRecord) is in ISSUE_PTXAS: another
ptxas may lower it otherwise; and its target (policy `target`, the PTX .target) in
ISSUE_TARGETS (sm_100, sm_103), or for a compiler measured on some targets only, in its
ISSUE_ONLY entry (issue_targets).
Scope is one warp (the ptxas loops are per warp); the mbarrier of a load must be the
same for every lane, and a load one thread issues may have lane-dependent operands. Not
measured: multicast and cta_group::2 TMA loads and shared::cluster bulk copies, translated
only where one lane of each warp issues them (cluster.py); prefetch is a drop.
Transaction bytes (P0-4): the KIR box x elem_bytes, including out-of-bounds fill; packed
sub-byte formats count their packed global bytes (launch.kir_desc), as the CuTe frontend,
also 16U4_ALIGN16B / 16U6_ALIGN16B whose shared-memory copy is wider, and also into each
CTA of a multicast and (twice) on a cta_group::2 leader's mbarrier (measured on sm_100a and
sm_103a: tests/ptx/test_gpu_tma_subbyte.py). Their footprints are in bytes too; the
hardware traps on a dim-0 coordinate that is not a multiple of 32 (16U4_ALIGN8B) or 128
(the 16-byte aligned formats) elements, on any reduce and on a 16U4_ALIGN16B store: a KIR
assert per issuing thread (_PACKED). A packed Triton or in-kernel descriptor is a gap.
Coordinates: PTX lists them innermost first, KIR outermost first (all of shape, strides,
box, coords reversed); i32, signed. mark_addr (translate.py) marks them like the offsets.
Clusters (cluster.py): a load's destination is the issuing CTA's shared memory; a TMA
load's multicast mask is the tma_load's cta_mask and its pair leader's mbarrier (peer bit
cleared, .cta_group::2) its leader; a shared::cluster bulk copy into another CTA is a
complete_tx there; a multicast bulk copy is refused, as by the CuTe frontend. A CTA-local
2-D gather4 of a Triton FP16/BF16 [1, 64] host box with ordinary 128-byte swizzle reads
four independently clipped rows and lands 512 bytes on one slot. Other gather4 forms,
im2col and scatter4 are refused.
"""

import itertools
import math
import re
import struct
from dataclasses import dataclass, field

from . import bulk, cluster, expr as E, launch, ops
from .interp import _any_elected, Data, Translator

PREFIXES = ("cp.async.bulk", "cp.reduce.async.bulk", "tensormap.")  # mem.py routes here
# The kinds of shared-memory writes (interp.shared_write) that close every open staging
# buffer of their role (mem.Memory.execute, interp.py), all but st.shared, the generic
# st/atom/red and atom/red.shared (compared with the buffers' bytes) and tensormap.replace
# (a buffer's own): stmatrix, cp.async, TMA and bulk copies and bulk reduces into shared
# memory, mbarrier objects (a tcgen05.commit arrives on one), tcgen05.alloc's address, a
# CLC response, st.async/red.async, red.shared::cluster.
CLOSE_ALL = frozenset({"stmatrix", "cp.async", "bulk.load", "bulk.cluster", "st.async",
                       "red.cluster", "tma.load", "clc", "tcgen05.alloc", "mbarrier.inval",
                       "mbarrier"})  # fmt: skip
# The compilers whose TMA / bulk issuing (module doc) was measured on hardware: CuTe DSL
# 4.4.2's embedded nvPTXCompiler, DSL 4.6.1's, Triton's ptxas-blackwell (CUDA 13.3), CUDA
# 13.4, 13.0 and 12.8 ptxas (12.8 on sm_100a only: it cannot target sm_103a).
ISSUE_PTXAS = frozenset(
    {"12.9.83", "13.3.27", "13.3.33", "13.4.92", "13.0.88", "12.8.93"}
)
# ... and the targets it was measured on: GB200 (sm_100a) and GB300 (sm_103a), the same
# counts for every compiler that targets both ...
ISSUE_TARGETS = frozenset({"sm_100", "sm_103"})
# ... but for a compiler measured on some of them only, those (none: 13.4.92 was measured
# on both, a GB300 and a GB200).
ISSUE_ONLY: dict[str, frozenset] = {}


def issue_targets(ptxas: str | None) -> frozenset:
    """The targets on which the TMA / bulk issuing of compiler `ptxas` (one of
    ISSUE_PTXAS) was measured."""
    return ISSUE_ONLY.get(ptxas or "", ISSUE_TARGETS)


# The targets on which a TMA address computation that wraps modulo 2^64 was measured to
# address the wrapped byte (tests/ptx/test_gpu_tma_wrap.py: GB200, sm_100a; GB300,
# sm_103a). A footprint there is the wrapped address (_box_footprint); elsewhere its
# arithmetic is marked "tma" (KIR change 47): where it may wrap, the access's footprint is
# unknown (not decided).
WRAP_TARGETS = frozenset({"sm_100", "sm_103"})


def wrap_of(target: str | None, eb: int) -> int | None:
    """The `wrap` of _box_footprint for a base of `eb`-byte elements on `target`: eb where
    the wrapped address was measured (WRAP_TARGETS) and eb is a power of two, else None."""
    return eb if target in WRAP_TARGETS and eb & (eb - 1) == 0 else None


# The packed sub-byte CUtensorMap formats, as measured on GB200 and GB300 (driver 13000:
# tests/ptx/test_gpu_tma_subbyte.py) -> (the multiple of the format's elements a dim-0 TMA
# coordinate must be, the TMA kinds through such a descriptor). Any other coordinate or
# kind traps (CUDA_ERROR_ILLEGAL_INSTRUCTION): 32 elements are the 16 global bytes every
# format's dim-0 coordinate must be aligned to; the 16-byte-aligned formats need 128 (the
# only box width their encoder accepts); none reduces, and 16U4_ALIGN16B does not store.
# Trust item: a plain format traps too off that 16-byte grid (measured for UINT8 at
# dim-0 coordinates 1, 3 and 17 on GB200), which is not asserted (nor by either legacy
# frontend): such a copy is modeled as performed, its footprint and bytes counted.
# Descriptor element types as PTX types (KIR `red`, references/kir.md change 51): Triton's
# LaunchRecord `host_dtype` (the host CUtensorMapDataType its launcher passes,
# TMA_DTYPE_DEVICE_TO_HOST; 13-15 are the packed formats) and launch.decode's device dtype
# names (CuTe). Only integer against floating point matters to P2-1.
_HOST_DTYPES = {0: "u8", 1: "u16", 2: "u32", 3: "s32", 4: "u64", 5: "s64", 6: "f16",
                7: "f32", 8: "f64", 9: "bf16", 10: "f32", 11: "tf32", 12: "tf32"}  # fmt: skip
_DEVICE_DTYPES = {"UINT8": "u8", "UINT16": "u16", "UINT32": "u32", "INT32": "s32",
                  "UINT64": "u64", "INT64": "s64", "FLOAT16": "f16", "FLOAT32": "f32",
                  "FLOAT32_FTZ": "f32", "FLOAT64": "f64", "BFLOAT16": "bf16"}  # fmt: skip
_PACKED = {
    "16U4_ALIGN8B": (32, ("load", "store")),
    "16U4_ALIGN16B": (128, ("load",)),
    "16U6_ALIGN16B": (128, ("load", "store")),
}
# tensormap.replace elemtype codes (ISA tensormap.replace: .u8 .u16 .u32 .s32 .u64 .s64
# .f16 .f32 .f32.ftz .f64 .bf16 .tf32 .tf32.ftz) -> bytes; 13-15 (packed sub-byte) are
# refused.
_ELEMTYPE_BYTES = {0: 1, 1: 2, 2: 4, 3: 4, 4: 8, 5: 8, 6: 2, 7: 4, 8: 4, 9: 8, 10: 2,
                   11: 4, 12: 4}  # fmt: skip
_REDUCE_BITS = {"f16": 16, "bf16": 16, "f32": 32, "f64": 64, "u32": 32, "s32": 32,
                "u64": 64, "s64": 64, "b32": 32, "b64": 64}  # fmt: skip
# Elemtype may stay at the zeroed buffer's 0
# (CU_TENSOR_MAP_DATA_TYPE_UINT8): Triton writes no elemtype for a uint8 descriptor.
_KERNEL_FIELDS = ("global_address",)  # required besides per-dim ones
# The tensormap.replace elemtype code of a staging template's dtype and TF32 bit as
# launch.decode reads them (13-15, packed sub-byte, are refused as a replace of them is).
_TEMPLATE_ELEMTYPE = {
    ("UINT8", False): 0, ("UINT16", False): 1, ("UINT32", False): 2,
    ("INT32", False): 3, ("UINT64", False): 4, ("INT64", False): 5,
    ("FLOAT16", False): 6, ("FLOAT32", False): 7, ("FLOAT32_FTZ", False): 8,
    ("FLOAT64", False): 9, ("BFLOAT16", False): 10, ("FLOAT32", True): 11,
    ("FLOAT32_FTZ", True): 12, ("16U4_ALIGN8B", False): 13,
    ("16U4_ALIGN16B", False): 14, ("16U6_ALIGN16B", False): 15,
}  # fmt: skip
# launch.decode's interleave names in tensormap.replace's code order.
_INTERLEAVES = ("NONE", "16B", "32B")


@dataclass
class Desc:
    """A descriptor as KIR sees it: the `desc` tensor `name` (shape/strides Exprs in KIR
    order, empty for a bulk one) and, for footprints, the base tensor and the element
    offset of the descriptor's address in it."""

    name: str
    kind: str  # "host" | "kernel" | "bulk"
    base: str | None
    elem_bytes: int
    box: list
    shape: list = field(default_factory=list)
    strides: list = field(default_factory=list)
    off: tuple = E.const(0, 64)
    ratio: tuple = (1, 1)  # dim 0 coordinate -> KIR units: x * num / den
    empty: bool = False  # no element inside its extents in any launch
    packed: str | None = None  # its packed sub-byte CUtensorMap format (_PACKED)
    uses: set = field(default_factory=set)
    msg: list | None = None  # the hardware box when `box` is a block of boxes
    # A host-encoded tensormap in global memory (_make_global): {param, encode}, its KIR
    # desc's `origin`.
    origin: dict | None = None
    dtype: str | None = None  # its element type as a PTX type (KIR `red`), if known
    # Host descriptor with the modeled contiguous shared layout.
    gather4_layout: bool = False


@dataclass
class _Ctx:
    """Where a role is in its translation: the KIR statement list (its identity: one per
    uniform branch and loop body, shared by masked branches), the open If branches and the
    open loops (their identities)."""

    stmts: list
    regions: tuple
    loops: tuple
    # The uniform condition of each open region (None
    # for one that is no uniform If branch), from Translator.region_cond.
    conds: tuple = ()

    @staticmethod
    def of(tr: Translator) -> "_Ctx":
        rc = getattr(tr, "region_cond", {})
        conds = tuple(
            rc.get(r[0]) if isinstance(r, tuple) and isinstance(r[0], int) else None
            for r in tr.regions
        )
        return _Ctx(tr.stmts, tuple(tr.regions), tuple(tr.loops), conds)

    def open_at(self, now: "_Ctx") -> bool:
        """Still current at `now`: the same loop iteration, a branch enclosing `now` (G3
        patch: or a branch, on the same side, of another If on the very same uniform
        condition, e.g. TLX `if is_tail:` writing a tail descriptor and a second
        `if is_tail:` storing through it)."""
        if not (
            len(now.loops) == len(self.loops)
            and all(a is b for a, b in zip(self.loops, now.loops))
        ):
            return False
        if now.regions[: len(self.regions)] == self.regions:
            return True
        if len(now.regions) < len(self.regions) or not self.conds or not now.conds:
            return False
        for k, (a, b) in enumerate(zip(self.regions, now.regions)):
            if a == b:
                continue
            ca, cb = self.conds[k], now.conds[k]
            if ca is None or cb is None or a[1] != b[1] or not (ca is cb or ca == cb):
                return False
        return True


@dataclass
class _Stage:
    fields: dict  # (field, dim) -> Expr
    ctx: _Ctx


class Tma:
    def __init__(self, mem, records: list):
        self.mem, self.records = mem, records
        self.params = list(mem.params.values())  # in kernel order
        self.index = {p["ptx"]: k for k, p in enumerate(self.params)}
        self.tmaps = [p["ptx"] for p in self.params if p["kind"] == "tensormap"]
        self.host: dict = {}  # ptx param -> Desc
        self.bulk: dict = {}  # name -> Desc
        self.values = [{} for _ in records]  # per launch: synthetic param -> value
        self.dyn: dict = {}  # translator -> {"stage": {(sym, off): _Stage}, "descs": {}}
        self.bases: dict | None = (
            None  # param index -> base, aliases assigned (_assign)
        )
        pol = mem.policy
        self.footprint = pol.get("tma") == "footprint"
        self.names = pol.get("desc_names", "param")
        self.ptxas = pol.get("ptxas")  # the compiler's V-string: the ISSUE_PTXAS gate
        self.target = pol.get("target")  # "sm_100" / "sm_103": the ISSUE_TARGETS gate
        self.blocks = pol.get("blocks") or {}  # TTGIR descriptor -> block (_messages)
        self.groups: dict = {}  # (id(first message), arm) -> its block's group (_message)
        self.later: dict = {}  # id(later message) -> id(first message of its block)
        self.pos: dict | None = (
            None  # id(instr) -> (its basic block, its instrs, index)
        )
        # the block sets of the function's natural loops that hold a
        # tensormap.cp_fenceproxy (_kept_in_loops)
        self.fence_loops: list | None = None
        # The in-kernel descriptors the default wrote
        # before its first fork barrier, outside loops (descriptor address -> Desc), the
        # worker uses of one (role, loc) and every other tensormap.cp_fenceproxy (role,
        # loc): _desc, _check_cross
        self.prologue_descs: dict = {}
        self.cross_uses: list = []
        self.late_fences: list = []
        # the kernel's write set (_writes), once `has_written`
        self.written: list | None = None
        self.has_written = False

    # -------------------------------------------------------------- addresses
    def symbol(self, name: str, w: int):
        """The parameter-space address of descriptor parameter `name`."""
        return E.var(f"%d:{name}", w)

    def cvta_param(self, tr: Translator, i) -> None:
        """cvta.param d, a: a descriptor's generic address; any other parameter's is Data
        (a generic access through it is then refused as data)."""
        v = tr.operand_value(i.operands[1], 64)
        d = None if isinstance(v, Data) else _peel(v)
        dst = i.operands[0][1]
        if d is not None and d[0][2].startswith("%d:") and E.is_const(d[1], 0):
            tr.write(dst, E.var(d[0][2], 64))
        else:
            tr.env[dst] = Data(f"generic address of a kernel parameter at {tr.loc(i)}")

    def _smem(self, tr: Translator, i, op, what: str):
        a = tr.as_int(self.mem.address(tr, op), what)
        p = _peel(a)
        if p is None or not p[0][2].startswith("%s:"):
            tr.fail(i, f"{what} is not a shared-memory symbol plus an offset")
        return p[0][2][3:], p[1]

    # --------------------------------------------------------------- dispatch
    def execute(self, tr: Translator, i, mn: str) -> None:
        # No thread of the role executes it, whichever lane elect.sync elects (a part of a
        # role a P1 pass split off, under the other part's lane condition): it has no
        # effect, not even on the staging buffers or the descriptors the role wrote.
        if tr.active(_any_elected(tr.split_mask()[1])) == []:
            return None
        if mn.startswith("tensormap.replace"):
            return self._replace(tr, i, mn)
        if mn.startswith("tensormap.cp_fenceproxy"):
            return self._cp_fenceproxy(tr, i, mn)
        if mn.startswith(("cp.async.bulk.shared::cluster.shared",
                          "cp.reduce.async.bulk.shared::cluster.shared")):  # fmt: skip
            uses = len(tr.barriers)  # (_landed_on: P1-3's destination slot)
            cluster.bulk_s2cluster(tr, i)  # into another CTA
            return self._landed_on(tr, i, uses)
        if "multicast" in mn and not mn.startswith("cp.async.bulk.tensor"):
            tr.fail(i, f"{mn} (gap: a multicast bulk copy, as in the CuTe frontend)")
        if ".tile::gather4" in i.opcode:
            self.close_staging(tr)
            cluster.own_cta(tr, i, 0, "the gather destination")
            return self._gather4(tr, i)
        if ".global.mbarrier" in mn:  # a load: into the issuing CTA (cluster.py)
            cluster.own_cta(tr, i, 0, "the copy destination")
        if mn.startswith("cp.async.bulk.tensor") and ".global.mbarrier" in mn:
            return self._tensor_load(tr, i)
        if mn.startswith(("cp.async.bulk.tensor", "cp.reduce.async.bulk.tensor")):
            return self._tensor_store(tr, i, mn.startswith("cp.reduce"))
        if mn.startswith("cp.async.bulk.shared") and ".global.mbarrier" in mn:
            return self._bulk_load(tr, i)
        if mn == "cp.async.bulk.global.shared.bulk_group":
            return self._bulk_out(tr, i, "gstore")
        if mn.startswith("cp.reduce.async.bulk.global.shared"):
            return self._bulk_out(tr, i, "gatomic")
        tr.fail(i, f"{mn} (gap: no TMA or bulk copy rule)")

    # ------------------------------------------------------------------ TMA
    def _gather4(self, tr: Translator, i) -> None:
        op = i.operands[1]
        arms = self._desc_leaves(tr, op)
        if arms is not None:
            return self._arms(
                tr, i, arms, lambda d, _a, _k: self._gather_through(tr, i, d)
            )
        self._gather_through(tr, i, self._desc(tr, i, op))

    def _gather_through(self, tr: Translator, i, d: Desc) -> None:
        if self.footprint or not d.gather4_layout:
            tr.fail(
                i,
                "gather4 needs a Triton host descriptor with a [1, 64] "
                "16-bit box and ordinary 128-byte swizzle",
            )
        if self.target not in ISSUE_TARGETS or not _one_lane_per_warp(tr):
            tr.fail(i, "gather4 needs Blackwell and at most one issuing lane per warp")
        op = i.operands[1]
        if op[3] is None or op[3][0] != "vec" or op[2] or len(op[3][1]) != 5:
            tr.fail(
                i,
                "gather4 needs [descriptor, {column, row0, row1, row2, row3}]",
                "error",
            )
        col, *rows = [
            E.resize(tr.as_int(tr.operand_value(c, 32), "a gather4 coordinate"), 32)
            for c in op[3][1]
        ]
        sym, off, extra = cluster.load_slot(tr, i)
        if extra:
            tr.fail(
                i, "gather4 with a multicast or pair-leader completion is not modeled"
            )
        nbytes = 4 * math.prod(d.box) * d.elem_bytes
        tr.capture_landing(i, cluster._address(tr, i.operands[0]), nbytes, False)
        if (state := bulk.of(tr)) is not None:
            bulk.landing(state, tr, i, i.operands[0], nbytes, None)
        uses = len(tr.barriers)
        tr.barrier_event(
            "tma_gather4",
            sym,
            off,
            "thread",
            lanes=True,
            desc=d.name,
            coords=[*rows, col],
        )
        self._landed_on(tr, i, uses)
        d.uses.add("tma_load")

    def _tensor_load(self, tr: Translator, i) -> None:
        """cp.async.bulk.tensor.Nd.shared(::cluster).global.tile.mbarrier::complete_tx::bytes
        [dst], [tmap, {coords}], [mbar] {, cache-policy}: through its descriptor, or
        through each arm of a select of descriptor parameters (_arms)."""
        arms = self._desc_leaves(tr, i.operands[1])
        if arms is not None:
            return self._arms(
                tr, i, arms, lambda d, _a, k: self._load_through(tr, i, d, k)
            )
        self._load_through(tr, i, self._desc(tr, i, i.operands[1]))

    def _load_through(self, tr: Translator, i, d: Desc, arm=None) -> None:
        """The events of a TMA load through descriptor d (_tensor_load); `arm`: the key of
        d's arm of a select (_arms), which keeps the block of each arm apart (_message)."""
        coords = self._coords(tr, i, d, i.operands[1])
        sym, off, extra = cluster.load_slot(tr, i)  # its cta_mask and leader
        box = d.msg if d.msg is not None else d.box  # its landing: the hardware box
        # (a packed format's shared-memory copy may be wider than its packed bytes)
        known = not d.packed and box and all(isinstance(x, int) and x > 0 for x in box)
        nb = math.prod(box) * max(1, d.elem_bytes) if known else None
        tr.capture_landing(
            i, cluster._address(tr, i.operands[0]), nb, "cta_mask" in extra
        )
        # P1-2: its landing (in each CTA of a multicast)
        if (p12 := bulk.of(tr)) is not None:
            mask = extra.get("cta_mask")
            bulk.landing(p12, tr, i, i.operands[0], _hw_bytes(tr, i, d), mask)
        lanes = self._lanes(tr, i, "TMA load") or _one_thread(tr)
        uses = len(tr.barriers)  # (_landed_on)
        if d.kind == "kernel":
            self._kernel_load(tr, i, d, coords, (sym, off, extra), lanes)
            return self._landed_on(tr, i, uses)
        origin = None
        if d.msg is not None and not self.footprint:
            origin = self._threads_block(tr, d, d.msg, coords)
        if origin is not None:  # the issuing threads' messages are one block: once
            tr.barrier_event("tma_load", sym, off, "once", desc=d.name, coords=origin,
                             **extra)  # fmt: skip
            self._landed_on(tr, i, uses)
            d.uses.add("tma_load")
            return
        if d.msg is not None and tr.k.p1 is not None and self._split_messages(i, d):
            # In a P1 pass, a block whose
            # messages are issued by warps the P1 pass put in different roles (TLX splits a
            # load's block over warps 0-1, and a thread-0 expect_tx splits warp 0 off): each
            # message on its own, its transaction bytes as a tma_load of the box descriptor
            # of its hardware box at coordinates 0 (as _kernel_load); its landing is
            # bulk.landing's above. P1 needs no footprint.
            name = f"box_{d.elem_bytes}B_{'x'.join(map(str, d.msg))}"
            strides = [math.prod(d.msg[k + 1 :]) for k in range(len(d.msg))]
            b = self.bulk.setdefault(name, Desc(name, "box", None, d.elem_bytes, list(d.msg),
                                                [E.const(x, 64) for x in d.msg],
                                                [E.const(x, 64) for x in strides]))  # fmt: skip
            b.uses.add("tma_load")
            tr.barrier_event("tma_load", sym, off, "thread", lanes=lanes, desc=name,
                             coords=[E.const(0, 32)] * len(d.msg), **extra)  # fmt: skip
            self._landed_on(tr, i, uses)
            return
        if d.msg is not None and not self._message(tr, i, d, d.msg, coords, (sym, off),
                                                   arm):  # fmt: skip
            # a later message of the block: its first stands for it
            return self._later_landed(tr, i, arm)
        tr.barrier_event("tma_load", sym, off, "thread", lanes=lanes, desc=d.name,
                         coords=coords, **extra)  # fmt: skip
        self._landed_on(tr, i, uses)
        d.uses.add("tma_load")
        if p12 is not None and d.msg is not None and len(tr.barriers) == uses + 1:
            # (_later_landed: its statement and mbarrier use)
            g = self.groups[(id(i), arm)]
            g["load"] = (tr.stmts, tr.stmts[-1], tr.barriers[-1])
        if self.footprint:
            self._footprint(tr, i, "gload", d, coords, None)

    def _later_landed(self, tr: Translator, j, arm=None) -> None:
        """In a P1 pass (P1-2, P1-3), the landing of a later message j of a block names the
        block's mbarrier slot, and the statement of the tma_load that carries the block's
        bytes, emitted at the first message, moves after it: so every landing of the block
        precedes that event, as the P1 specs' landing test wants a landing's load (the
        role's next transaction event on its slot, with only the block's other landings
        between: StoreReuse.Core.landingLoad), and the bytes reach every message's issue (a
        message no thread executes leaves the event after the last one that lands)."""
        p12 = bulk.of(tr)
        load = self.groups[(self.later[id(j)], arm)].get("load")
        if p12 is None or load is None:
            return
        stmts, stmt, use = load
        bulk.landed_on(p12, j, use)
        tr.flush()  # (j's landing: a pending per-thread event)
        if stmts is tr.stmts and stmts and stmts[-1] is not stmt:
            k = next((n for n, x in enumerate(stmts) if x is stmt), None)
            if k is not None:
                stmts.append(stmts.pop(k))

    def _tensor_store(self, tr: Translator, i, reduce: bool) -> None:
        """cp.async.bulk.tensor.Nd.global.shared::cta.bulk_group [tmap, {coords}], [src]
        {, cache-policy}; cp.reduce.async.bulk.tensor.Nd.global.shared::cta.<op>.bulk_group
        likewise."""
        ops_ = i.operands
        arms = self._desc_leaves(tr, ops_[0])
        if arms is not None:
            return self._arms(
                tr, i, arms, lambda d, a, k: self._store_through(tr, i, reduce, d, a, k)
            )
        mixed = self._mixed_arms(tr, i, ops_[0])
        if mixed is not None:
            if bulk.of(tr) is not None:
                tr.fail(i, "TMA store through a select of an in-kernel and a host "
                           "descriptor in the P1-2 pass (P0 only)")  # fmt: skip
            saved = tr.mask
            try:
                for cond, d in mixed:
                    tr.mask = E.and1(saved, cond)
                    self._store_through(tr, i, reduce, d)
            finally:
                tr.mask = saved
            return
        d = self._desc(
            tr, i, ops_[0]
        )  # (a host-encoded one is no store's: _make_global)
        self._store_through(tr, i, reduce, d)

    def _mixed_arms(self, tr: Translator, i, op):
        """[(c, D1), (not c, D2)] if the descriptor
        operand is select(c, x, y) with c one value in the role, one arm a descriptor
        parameter and the other an in-kernel descriptor this role wrote in the current
        loop iteration, in the current branch or in one more uniform If branch on the
        arm's very condition (LLVM merges `if is_tail: store(tail_desc) else:
        store(desc)` into one store through a select, after `if is_tail: write
        tail_desc`); else None."""
        v = tr.operand_value(op[1], 64)
        if isinstance(v, Data) or v[0] != "select":
            return None
        c = tr.uniform(v[2])
        if c is None:
            return None
        out = []
        for cond, x in ((c, v[3]), (E.not1(c), v[4])):
            p = _peel(x)
            if p is not None and p[0][2].startswith("%d:") and E.is_const(p[1], 0):
                out.append((cond, self._host(tr, i, p[0][2][3:])))
                continue
            got = self._dyn(tr)["descs"].get(x)
            if got is None or not self._written_under(tr, got[1], cond):
                return None
            out.append((cond, got[0]))
        kinds = sorted(d.kind == "kernel" for _c, d in out)
        return out if kinds == [False, True] else None

    def _written_under(self, tr: Translator, then: "_Ctx", cond) -> bool:
        """The write context `then` is the current one plus at most one uniform If
        branch whose condition (by side) is `cond`."""
        now = _Ctx.of(tr)
        if not (
            len(now.loops) == len(then.loops)
            and all(a is b for a, b in zip(then.loops, now.loops))
            and then.regions[: len(now.regions)] == now.regions
        ):
            return False
        extra = then.regions[len(now.regions) :]
        if not extra:
            return True
        if len(extra) != 1 or len(then.conds) != len(then.regions):
            return False
        cn, side = then.conds[-1], extra[0][1]
        if cn is None:
            return False
        eff = cn if side == 1 else E.not1(cn)
        return eff == cond or E.not1(eff) == E.not1(cond)

    def _store_through(self, tr: Translator, i, reduce: bool, d: "Desc", addr=None,
                       arm=None) -> None:  # fmt: skip
        """The events of a TMA store or reduce through descriptor d (_tensor_store); where
        d is one arm of a select (_arms), `addr` its address (else the operand's) and `arm`
        the arm's key (_message)."""
        ops_ = i.operands
        a = tr.operand_value(ops_[0][1], 64) if addr is None else addr
        coords = self._coords(tr, i, d, ops_[0])
        if (p12 := bulk.of(tr)) is not None:  # P1-2: the store's source
            tmap = a if d.kind == "kernel" else None
            bulk.store(p12, tr, i, "tensor_reduce" if reduce else "tensor",
                       ops_[1], _hw_bytes(tr, i, d), tmap)  # fmt: skip
        if d.packed and ("reduce" if reduce else "store") not in _PACKED[d.packed][1]:
            tr.require(E.const(0, 1), f"TMA {'reduce' if reduce else 'store'} through "
                       f"{d.name}, a {d.packed} descriptor: the hardware traps")  # fmt: skip
            return
        if d.msg is not None:
            ev = "tma_reduce" if reduce else "tma_store"
            origin = self._threads_block(tr, d, d.msg, coords)
            if origin is not None:  # the issuing threads' messages are one block: once
                d.uses.add(ev)
                uni, _var = tr.split_mask()
                tr.flush()
                stmt = {"op": "event", "ev": ev, "desc": d.name, "loc": tr.loc(),
                        "coords": [tr.json(c) for c in origin]}  # fmt: skip
                if reduce and tr.k.det:
                    stmt["red"] = ops.red_op(i.opcode, d.dtype)
                tr.stmts_under(uni, stmt)
                return
            if tr.k.p1 is not None and self._split_messages(i, d):
                # In a P1 pass a block's messages may lie in different bulk groups (a
                # commit_group, a P1-2 event there, between them: TLX's per-subtile
                # stores); the P1 specs read each message's bulk_store above, never the
                # block's tma_store, which the P0 pass emits
                return
            if not self._message(tr, i, d, d.msg, coords, None, arm):
                return  # a later message of a block: its first stands for it
        key = None  # a store several lanes of a warp may execute: the waterfall key
        if self._lanes(tr, i, "TMA reduce" if reduce else "TMA store") and not reduce:
            key = [a, *coords, self.mem.address(tr, ops_[1])]
        red = {"red": ops.red_op(i.opcode, d.dtype)} if reduce and tr.k.det else {}
        if d.kind == "kernel" or self.footprint:
            saved, tr.tags = tr.tags, red
            try:
                self._footprint(
                    tr, i, "gatomic" if reduce else "gstore", d, coords, key, True
                )
            finally:
                tr.tags = saved
            return
        ev = "tma_reduce" if reduce else "tma_store"
        d.uses.add(ev)
        loc = tr.loc()
        self._issue(tr, i, coords, key, lambda v, j: {
            "op": "event", "ev": ev, "desc": d.name, "coords": [j(c) for c in v], "loc": loc,
            **red}, True)  # fmt: skip

    def _desc_leaves(self, tr: Translator, op) -> list | None:
        """[(condition, descriptor parameter)] if the descriptor operand of op is a select,
        nested up to 8 deep, of descriptor parameters' addresses whose conditions are each
        one value in the role: in order, one arm per leaf under the conjunction of the
        conditions on its path, so the arms exclude each other and cover every case
        (mem.py _select_leaves); else None."""
        v = tr.operand_value(op[1], 64)
        out: list = []

        def leaves(e, cond, depth: int) -> bool:
            p = _peel(e)
            if p is not None and p[0][2].startswith("%d:") and E.is_const(p[1], 0):
                out.append((cond, p[0][2][3:]))
                return True
            c = tr.uniform(e[2]) if e[0] == "select" and depth < 8 else None
            return c is not None and all(leaves(x, E.and1(cond, k), depth + 1)
                                         for x, k in ((e[3], c), (e[4], E.not1(c))))  # fmt: skip

        if isinstance(v, Data) or v[0] != "select" or not leaves(v, E.TRUE, 0):
            return None
        return out

    def _arms(self, tr: Translator, i, arms: list, emit) -> None:
        """emit(descriptor, its address, the arm's key) of each arm (condition,
        descriptor parameter) of a select of descriptor parameters (_desc_leaves), under
        the role's mask and the arm's condition: the events of the instruction through the
        descriptor the select picks, and only those. LLVM merges `if s == 0: load(A, ..)
        elif s == 1: load(B, ..) else: load(C, ..)` into one instruction through nested
        selects of the descriptors' addresses, as it merges global accesses (mem.py
        _global_arms)."""
        saved = tr.mask
        try:
            for cond, name in arms:
                tr.flush()
                tr.mask = E.and1(saved, cond)
                emit(self._host_use(tr, i, name), E.var(f"%d:{name}", 64), (cond, name))
        finally:
            tr.flush()
            tr.mask = saved

    def _kernel_load(self, tr: Translator, i, d: Desc, coords, slot, lanes) -> None:
        """A TMA load through an in-kernel descriptor (module doc): the footprint gload of
        its box on the base tensor (clipped at the descriptor's extents, run-time values,
        per issuing thread), and for its transaction bytes a tma_load of the box
        descriptor `box_<eb>B_<dims>` at coordinates 0 on its mbarrier (with the load's
        cta_mask and leader)."""
        self._footprint(tr, i, "gload", d, coords, None)
        name = f"box_{d.elem_bytes}B_{'x'.join(map(str, d.box))}"
        strides = [math.prod(d.box[k + 1 :]) for k in range(len(d.box))]
        b = self.bulk.setdefault(name, Desc(name, "box", None, d.elem_bytes, list(d.box),
                                            [E.const(x, 64) for x in d.box],
                                            [E.const(x, 64) for x in strides]))  # fmt: skip
        b.uses.add("tma_load")
        sym, off, extra = slot
        tr.barrier_event("tma_load", sym, off, "thread", lanes=lanes, desc=name,
                         coords=[E.const(0, 32)] * len(d.box), **extra)  # fmt: skip

    def _coords(self, tr: Translator, i, d: Desc, op) -> list:
        """The coordinates in KIR order and units (i32): reversed, dim 0 (KIR last) times
        num / den of the descriptor's dim0_ratio, asserted a whole number of KIR elements
        when den > 1; for a packed sub-byte format asserted the multiple of its elements
        the hardware takes (_PACKED; it traps on any other), which also makes it whole."""
        if op[3] is None or op[3][0] != "vec" or op[2]:
            tr.fail(i, "TMA tensor operand is not [descriptor, {coordinates}]", "error")
        cs = [E.resize(tr.as_int(tr.operand_value(c, 32), "a TMA coordinate"), 32)
              for c in op[3][1]][::-1]  # fmt: skip
        if len(cs) != len(d.box):
            tr.fail(
                i,
                f"{len(cs)} coordinates for the rank-{len(d.box)} descriptor {d.name}",
                "error",
            )
        num, den = d.ratio
        if d.packed:  # a multiple of den too (kir_desc's den is 2, 4 or at most 32)
            g = _PACKED[d.packed][0]
            tr.require(E.cmp("eq", E.bin("srem", cs[-1], E.const(g, 32)), E.const(0, 32)),
                       f"packed sub-byte TMA coordinate is not a multiple of {g} "
                       f"{d.packed} elements (the hardware traps)")  # fmt: skip
        if num > 1:
            cs[-1] = E.bin("mul", cs[-1], E.const(num, 32))
        if den > 1:
            k = E.const(den, 32)
            if not d.packed:
                tr.require(E.cmp("eq", E.bin("srem", cs[-1], k), E.const(0, 32)),
                           "packed sub-byte TMA coordinate is not byte aligned")  # fmt: skip
            cs[-1] = E.bin("sdiv", cs[-1], k)
        return cs

    def _message(
        self, tr: Translator, i, d: Desc, msg: list, coords: list, bar, arm=None
    ) -> bool:
        """Triton cuts each block of a descriptor into hardware boxes, one message each
        (frontend/ttgir/to_kir.py _tma_block), which the TTGIR frontend's events stand
        for as one: True for the first message of a block, whose event (box: the block)
        stands for them all; False for a later one of the group the first takes from its
        basic block (_later), which must run under the same mask and mbarrier at another
        box of the block, else it is refused. Through a select of descriptors each arm
        (`arm`: its key, _arms) has its own group."""
        first = self.later.get(id(i))
        if first is None:
            left = set(itertools.product(*(range(0, b, m) for b, m in zip(d.box, msg))))
            left.discard((0,) * len(d.box))
            rest = self._later(i, len(left))
            if len(rest) != len(left):
                tr.fail(i, f"{len(rest) + 1} TMA messages of descriptor {d.name} before "
                           f"another event, its block {d.box} has {len(left) + 1}")  # fmt: skip
            self.groups[(id(i), arm)] = {"tr": tr, "mask": tr.mask, "bar": bar,
                                         "coords": coords, "left": left}  # fmt: skip
            self.later.update((id(j), id(i)) for j in rest)
            return True
        g = self.groups.get((first, arm))
        if g is None:
            tr.fail(i, f"TMA message of descriptor {d.name} (box {msg}) whose block's first "
                       "message has no arm on that descriptor and condition")  # fmt: skip
        off = [self.mem.minus(c, c0) for c, c0 in zip(coords, g["coords"])]
        at = tuple(o[2] if E.is_const(o) else _rank_const(tr, o) for o in off)
        if not (g["tr"] is tr and g["mask"] is tr.mask and _same(bar, g["bar"])
                and at in g["left"]):  # fmt: skip
            tr.fail(i, f"TMA message of descriptor {d.name} at {at} (box {msg}) is no "
                       f"other box of its block {d.box} under the same mask and mbarrier")  # fmt: skip
        g["left"].discard(at)
        return False

    def _split_messages(self, i, d: Desc) -> bool:
        """True where _message would refuse the first message of a
        block for too few later messages in its basic block (its other messages are issued
        by other threads: TLX's split of a block over warps)."""
        if self.later.get(id(i)) is not None or d.msg is None:
            return False
        left = set(itertools.product(*(range(0, b, m) for b, m in zip(d.box, d.msg))))
        left.discard((0,) * len(d.box))
        return len(self._later(i, len(left))) != len(left)

    def _threads_block(self, tr: Translator, d: Desc, msg: list, coords: list):
        """The coordinates of the block, if the statically known issuing threads (one lane
        per warp, several warps) of this instruction issue exactly its boxes once each
        (TLX's dQ reduce: warp parity picks the half of the block; TLX splits a load's
        block over warps 0-1 the same way, on one mbarrier), else None."""
        _uni, var = tr.split_mask()
        act = tr.active(var)
        if act is None or len(act) < 2 or not _one_lane_per_warp(tr):
            return None
        tr._check_elected(var, coords)
        inst = [tr.instances(c) for c in coords]
        pts = [[x[t] for x in inst] for t in act]
        offs = []
        for p in pts:
            off = [self.mem.minus(a, b) for a, b in zip(p, pts[0])]
            # Offsets that are one constant for every cluster rank
            at = [o[2] if E.is_const(o) else _rank_const(tr, o) for o in off]
            if any(x is None for x in at):
                return None
            offs.append(tuple(at))
        lo = tuple(map(min, zip(*offs)))
        rel = [tuple(a - b for a, b in zip(o, lo)) for o in offs]
        boxes = itertools.product(*(range(0, b, m) for b, m in zip(d.box, msg)))
        if sorted(rel) != sorted(boxes):
            return None
        return pts[rel.index((0,) * len(lo))]

    def _later(self, i, n: int) -> list:
        """The (up to n) later messages of the block whose first is i: the next ones of i's
        opcode and descriptor operand in its basic block, before any other event
        instruction."""
        _b, instrs, k = self._pos(i)
        t = 1 if "mbarrier" in i.opcode else 0  # its [descriptor, {coords}] operand
        out = []
        for j in instrs[k + 1 :]:
            if len(out) == n:
                break
            if j.opcode == i.opcode and j.operands[t][1] == i.operands[t][1]:
                out.append(j)
            elif ops.classify(j)[0] == "event":
                break
        return out

    def _footprint(
        self, tr: Translator, i, kind: str, d: Desc, coords: list, key, issuer=False
    ) -> None:
        """A gload/gstore/gatomic of the box elements inside the extents, on the base."""
        if d.empty:
            return
        if d.base is None or d.base not in self.mem.tensors:
            tr.fail(i, f"the base of descriptor {d.name} is no tensor of the launch")
        self.mem.tensors[d.base]["uses"].add(kind)
        r = len(coords)
        operands = [E.resize(c, 64) for c in coords] + [
            E.resize(x, 64) for x in d.shape + d.strides] + [d.off]  # fmt: skip
        loc, tags = tr.loc(), dict(tr.tags)
        eb = self.mem.tensors[d.base]["elem_bytes"]
        wrap = wrap_of(self.target, eb)
        self._issue(tr, i, operands, key, lambda v, j: {
            "op": "event", "ev": kind, "tensor": d.base, "loc": loc, **tags,
            **_box_footprint(j, d.box, v[:r], v[r : 2 * r], v[2 * r : 3 * r], v[3 * r],
                             wrap, eb)}, issuer)  # fmt: skip

    def _issue(
        self, tr: Translator, i, operands: list, key, build, issuer=False
    ) -> None:
        """Once per issuing thread, or with a key once per distinct key (_waterfall). With
        `issuer` (a bulk write under policy `det`, kir.md change 51) and no key, the event names
        its issuing thread (Translator.issuer_expr)."""
        if issuer and key is None and tr.k.det:
            n, base = len(operands), build
            operands = [*operands, tr.issuer_expr()]

            def build(v, j):
                return {**base(v[:n], j), "issuer": j(v[n])}

        if key is None:
            tr.thread_event(operands, build)
        else:
            self._waterfall(tr, i, key, lambda: tr.thread_event(operands, build))

    def _lanes(self, tr: Translator, i, what: str) -> bool:
        """True if several lanes of a warp may execute instruction i under the current
        mask; such an instruction is refused unless the variant's compiler is one whose
        issuing was measured (module doc)."""
        if _one_lane_per_warp(tr):
            return False
        if self.ptxas not in ISSUE_PTXAS or self.target not in issue_targets(
            self.ptxas
        ):
            only = "".join(f"ptxas {v} on {', '.join(sorted(t))} only; "
                           for v, t in sorted(ISSUE_ONLY.items()))  # fmt: skip
            tr.fail(i, f"{what} that several lanes of a warp may execute, compiled by ptxas "
                       f"{self.ptxas or '(version unknown)'} for {self.target}: its issuing is "
                       f"measured for ptxas {', '.join(sorted(ISSUE_PTXAS))} on "
                       f"{', '.join(sorted(ISSUE_TARGETS))} only ({only}tma.ISSUE_PTXAS, "
                       "tma.ISSUE_TARGETS, tma.ISSUE_ONLY)")  # fmt: skip
        return True

    def _waterfall(self, tr: Translator, i, key: list, emit) -> None:
        """emit() (events of the issuing threads under tr.mask) once per distinct value of
        `key` among the executing lanes of each warp, by the lowest lane holding it
        (ptxas's waterfall loop; frontend/cute/interp.py waterfall_event). An address
        compares by its offset from its base (one base per address expression: peel).
        Under elect.sync the key and the mask must not depend on which lane is elected
        (Translator._check_elected, H1), as for a load or reduce."""
        keys = []
        for k in key:
            p = None if isinstance(k, Data) or not E.reserved(k) else _peel(k)
            if isinstance(k, Data) or (p is None and E.reserved(k)):
                tr.fail(i, "a store of several lanes with an operand outside the model")
            keys.append(tr.instances(k if p is None else p[1]))
        uni, var = tr.split_mask()
        # H1 before the lane table below hides the elect symbol from thread_event's check
        tr._check_elected(var, key)
        conds = tr.instances(var)
        first = []
        for t, c in enumerate(conds):
            for s in range(t - t % 32, t):
                if E.is_const(c, 0):
                    break
                same = conds[s]
                for k in keys:
                    same = E.and1(same, E.cmp("eq", k[s], k[t]))
                c = E.and1(c, E.not1(same))
            first.append(c)
        saved = tr.mask
        tr.mask = E.and1(uni, tr.lane_table(first, "first"))
        try:
            emit()
        finally:
            tr.mask = saved

    # --------------------------------------------------------- descriptors
    def _desc(self, tr: Translator, i, op) -> Desc:
        """The descriptor a TMA operand [tmap, ...] names (a zero-length tensor's null
        one asserted not issued: module doc)."""
        v = tr.operand_value(op[1], 64)
        if isinstance(v, Data):
            tr.as_int(v, "a TMA descriptor address")
        p = _peel(v)
        if p is not None and p[0][2].startswith("%d:") and E.is_const(p[1], 0):
            return self._host_use(tr, i, p[0][2][3:])
        got = self._dyn(tr)["descs"].get(v)
        if got is not None and (
            got[1].open_at(_Ctx.of(tr)) or self._kept_in_loops(tr, i, got)
        ):
            return got[0]
        # (after the in-kernel lookup: a descriptor this role wrote at a pointer
        # parameter is what the GPU reads there, whatever the host put there first)
        if p is not None and p[0][2].startswith("%g:") and E.is_const(p[1], 0):
            return self._global(tr, i, p[0][2][3:])
        # A worker, past its first fork barrier, using
        # a descriptor the default wrote in its prologue (before that barrier, outside
        # loops; TLX's `tl.make_tensor_descriptor` before `tlx.async_tasks()`, its
        # address a capture). Its extents and strides must be values of the launch (no
        # variable of the default's); the kernel is refused at the end if any other
        # tensormap.cp_fenceproxy runs anywhere (_check_cross): no role rewrites it.
        # As for a role's own descriptor, the tensormap proxy's ordering is not checked.
        pro = self.prologue_descs.get(v)
        if pro is not None and tr.name != "default" and tr.forks >= 1:
            from .interp import _launch_only  # (as _any_elected)

            exprs = [*pro.shape, *pro.strides, pro.off]
            if all(_launch_only(e, self.mem.used_params, tr.created) and not any(
                    not x.startswith("%") and x not in self.mem.used_params
                    for x in E.free_vars(e)) for e in exprs):  # fmt: skip
                self.cross_uses.append((tr.name, f"{tr.loc(i)} (PTX line {i.line})"))
                return pro
        return tr.fail(i, "TMA descriptor address of unknown provenance: neither a "
                          "descriptor parameter nor one this role wrote by "
                          "tensormap.cp_fenceproxy earlier in the iteration"
                          + (" (a select is translated per arm only over descriptor "
                             "parameters, on conditions that are each one value in the "
                             "role)" if v[0] == "select" else ""))  # fmt: skip

    def _kept_in_loops(self, tr: Translator, i, got) -> bool:
        """The in-kernel descriptor got (descriptor, context, its cp_fenceproxy), written
        in the current iteration of the loops around the write and in a branch enclosing
        the TMA instruction i, which loops entered since hold: valid at i if none of those
        loops (the natural loops holding i but not the write) holds a
        tensormap.cp_fenceproxy, so none of their iterations rewrites it before i. A
        cp_fenceproxy between the write and those loops is translated before i and
        replaces the entry of its address."""
        then, now = got[1], _Ctx.of(tr)
        n = len(then.loops)
        if not (
            n < len(now.loops)
            and all(a is b for a, b in zip(then.loops, now.loops))
            and now.regions[: len(then.regions)] == then.regions
        ):
            return False
        cfg = self.mem.cfg
        if self.fence_loops is None:  # once per function
            self.fence_loops = [
                blocks
                for blocks in cfg.loops.values()
                if any(
                    j.opcode.startswith("tensormap.cp_fenceproxy")
                    for b in blocks
                    for j in cfg.blocks[b].instrs
                )
            ]
        bi, bw = ((self._pos(x) or (None,))[0] for x in (i, got[2]))
        return not any(bi in blocks and bw not in blocks for blocks in self.fence_loops)

    def _pos(self, i):
        """(basic block, its instructions, index there) of instruction i, or None (the
        map built once per kernel)."""
        if self.pos is None:
            blocks = self.mem.cfg.blocks.items()
            self.pos = {id(x): (b, blk.instrs, k) for b, blk in blocks
                        for k, x in enumerate(blk.instrs)}  # fmt: skip
        return self.pos.get(id(i))

    def _host(self, tr: Translator, i, ptx: str) -> Desc:
        d = self.host.get(ptx)
        if d is None:
            try:
                d = self._make_host(ptx)
            except (launch.LaunchError, KeyError, TypeError, StopIteration) as e:
                tr.fail(i, f"descriptor parameter {ptx}: {type(e).__name__}: {e}")
            self.host[ptx] = d
        return d

    def _host_use(self, tr: Translator, i, ptx: str) -> Desc:
        """Descriptor parameter `ptx` as a TMA instruction's operand: a zero-length
        tensor's null descriptor asserted not issued (module doc)."""
        d = self._host(tr, i, ptx)
        if d.empty:
            tr.require(E.const(0, 1), f"TMA through {d.name}, a zero-length tensor's "
                       "descriptor (address 0): it accesses address 0")  # fmt: skip
        return d

    def _global(self, tr: Translator, i, name: str) -> Desc:
        """The descriptor a TMA instruction reads through pointer parameter `name`, whose
        bytes hold a tensormap the host encoded (_make_global)."""
        d = self.host.get(f"%g:{name}")
        if d is None:
            try:
                d = self._make_global(name)
            except (launch.LaunchError, KeyError, TypeError) as e:
                tr.fail(i, f"TMA descriptor address {name}: {e}")
            self.host[f"%g:{name}"] = d
        return d

    def _make_global(self, name: str) -> Desc:
        """A host-encoded tensormap in global memory, read through pointer parameter
        `name` (Triton's tl._experimental_reinterpret_tensor_descriptor): in every launch
        the parameter's LaunchRecord entry carries `tensormap`, the record of the
        cuTensorMapEncodeTiled call whose 128 bytes it points to (frontend_ttgir.md,
        patches 15 and 16), and the kernel writes no global memory through the parameter
        nor at an address of unknown origin (_writes: no st/atom/red, bulk or TMA store,
        tensormap.cp_fenceproxy that may change those bytes; a write through another
        pointer into their storage is to_kir's check), so the bytes are the host's at
        every TMA. A host descriptor `<name>.tmap` (apart from a global tensor `<name>`
        the kernel may also read), of a byte data type (a packed sub-byte one is a gap, as
        a packed Triton descriptor), dense (no interleave, element strides 1:
        launch.kir_desc) and 64-byte aligned on the GPU (the tensormap's offset in its
        storage; CUDA allocations are 512-byte aligned), with the same box and data type in
        every launch; its shape and strides synthetic params valued per launch from the
        record (KIR order, in elements), its KIR `origin` the parameter and the host line
        that encoded it."""
        k = next(j for j, p in enumerate(self.params)
                 if p["name"] == name and p["kind"] == "ptr")  # fmt: skip
        recs = [r["params"][k].get("tensormap") for r in self.records]
        if not recs or any(r is None for r in recs):
            raise launch.LaunchError(
                "not a descriptor parameter, and the pointer parameter holds no tensormap "
                "the host encoded (cuTensorMapEncodeTiled) in every launch"
            )
        written = self._writes()
        if written is None:
            raise launch.LaunchError(
                "a global write of the kernel has a target of unknown origin (e.g. a "
                "tensormap.cp_fenceproxy into global memory, or a TMA store or reduce "
                "through a tensormap in global memory): it may rewrite the host-encoded "
                "tensormap"
            )
        if name in written:
            raise launch.LaunchError(
                f"the kernel writes global memory through {name}: it may rewrite the "
                "host-encoded tensormap"
            )
        if any(r["elem_bits"] % 8 for r in recs):
            raise launch.LaunchError("a packed sub-byte tensormap (gap: not supported)")
        if any(r["at"] % 64 for r in recs):
            raise launch.LaunchError("its tensormap is not 64-byte aligned on the GPU")
        eb = recs[0]["elem_bits"] // 8
        kds = [launch.kir_desc(r, eb) for r in recs]
        if len({(tuple(kd["box"]), r["dtype"]) for kd, r in zip(kds, recs)}) != 1:
            raise launch.LaunchError(
                "launches differ in the tensormap's box or data type"
            )
        rank, d = len(kds[0]["box"]), f"{name}.tmap"
        shape = [self._synthetic(f"{d}.shape.{j}", [kd["shape"][j] for kd in kds])
                 for j in range(rank)]  # fmt: skip
        strides = [self._synthetic(f"{d}.stride.{j}", [kd["strides"][j] for kd in kds])
                   for j in range(rank)]  # fmt: skip
        return Desc(d, "host", None, eb, kds[0]["box"], shape, strides,
                    origin={"param": name, "encode": recs[0]["loc"]})  # fmt: skip

    def _writes(self) -> list | None:
        """The tensors the kernel may write (translate.function_writes, stores of shared
        memory only ignored), or None if some global write's address has an unknown
        origin; once per kernel."""
        if not self.has_written:
            from . import translate  # (it imports this module)

            self.written = translate.function_writes(
                self.mem.fn, self.mem.shared, self.params,
                ignore=translate.shared_only, narrow=True,
            )  # fmt: skip
            self.has_written = True
        return self.written

    def _make_host(self, ptx: str) -> Desc:
        k = self.index[ptx]
        p = self.params[k]
        recs = [r["params"][k] for r in self.records]
        if not recs:
            raise launch.LaunchError("no LaunchRecord")
        # TTGIR: the tensordesc value and the kernel's own shape/stride params
        if self.names == "param":
            vals = [r["value"] for r in recs]
            # e.g. fp4_padded (packed sub-byte host dtypes 13-15)
            if any(v.get("host_dtype") in (13, 14, 15) for v in vals):
                raise launch.LaunchError(
                    "a packed sub-byte Triton descriptor (gap: not supported)"
                )
            if len({(tuple(v["box"]), v["elem_size"]) for v in vals}) != 1:
                raise launch.LaunchError("launches differ in the descriptor's box")
            rank = len(vals[0]["box"])
            names = [
                f"{p['name']}.{f}.{j}" for f in ("shape", "stride") for j in range(rank)
            ]
            dims = [self._own_param(n) for n in names]
            box, msg = list(vals[0]["box"]), None
            block = self.blocks.get(p["name"])
            if block is not None and list(block) != box:  # a block of several boxes
                if len(block) != rank or any(b % m for b, m in zip(block, box)):
                    raise launch.LaunchError(
                        f"box {box} does not tile its block {block}"
                    )
                box, msg = list(block), box
            return Desc(p["name"], "host", p["name"], vals[0]["elem_size"], box,
                        dims[:rank], dims[rank:], msg=msg,
                        dtype=_HOST_DTYPES.get(vals[0].get("host_dtype")),
                        gather4_layout=msg is None and box == [1, 64] and all(
                            v.get("host_dtype") in (6, 9) and v.get("elem_size") == 2
                            and v.get("swizzle") == 3 for v in vals))  # fmt: skip
        decs = [_zero_length(r["tensormap"]) for r in recs]
        if self.bases is None:
            self.bases = self._assign()
        base = self.bases.get(k, p.get("base"))
        empty = all(d["address"] == 0 for d in decs)
        if base is None and not empty:
            raise launch.LaunchError(
                "its address resolves to no single tensor of the launch"
            )
        eb = (
            self.mem.tensors[base]["elem_bytes"]
            if base
            else max(1, decs[0]["elem_bits"] // 8)
        )
        kds = [launch.kir_desc(d, eb) for d in decs]
        fmts = {
            (tuple(kd["box"]), kd["dim0_ratio"], d["dtype"]) for kd, d in zip(kds, decs)
        }
        if len(fmts) != 1:
            raise launch.LaunchError(
                "launches differ in the descriptor's box or format"
            )
        name = f"tma{self.tmaps.index(ptx)}" + (f"_{base}" if base else "")
        rank = len(kds[0]["box"])
        shape = [self._synthetic(f"{name}.shape.{j}", [kd["shape"][j] for kd in kds])
                 for j in range(rank)]  # fmt: skip
        strides = [self._synthetic(f"{name}.stride.{j}", [kd["strides"][j] for kd in kds])
                   for j in range(rank)]  # fmt: skip
        offs = [0 if base is None else _elem_off(r["tensormap"], base) for r in recs]
        off = E.const(0, 64) if not any(offs) else self._synthetic(f"{name}.off", offs)
        return Desc(name, "host", base, eb, kds[0]["box"], shape, strides, off,
                    tuple(kds[0]["dim0_ratio"]), empty,
                    decs[0]["dtype"] if decs[0]["dtype"] in _PACKED else None,
                    dtype=_DEVICE_DTYPES.get(decs[0]["dtype"]))  # fmt: skip

    def _assign(self) -> dict:
        """The base of each descriptor whose address aliases several jit names: one
        whose layout (extents and strides, as the policy's tensors give them for the first
        launch) only one free alias has gets it; the others the free ones in jit order
        (param_table's rule). E.g. an accumulator passed as `acc` [2, 49152] and as
        `acc_tma` [768, 128]: a descriptor of extents [768, 128] is over `acc_tma`."""
        groups: dict = {}
        for k, p in enumerate(self.params):
            if p["kind"] == "tensormap" and len(p.get("aliases") or ()) > 1:
                groups.setdefault(tuple(p["aliases"]), []).append(k)
        out = {}
        for names, ks in groups.items():
            fits = {k: [n for n in names if self._fits(k, n)] for k in ks}
            free = list(names)
            for k in ks:
                if len(fits[k]) == 1 and fits[k][0] in free:
                    out[k] = fits[k][0]
                    free.remove(fits[k][0])
            for k in ks:
                if k not in out:
                    out[k] = free.pop(0) if free else None
        return out

    def _fits(self, k: int, name: str) -> bool:
        """Descriptor parameter k walks tensor `name`'s dims in the first launch."""
        t = self.mem.tensors.get(name, {})
        if "shape" not in t or not self.records:
            return False
        try:
            kd = launch.kir_desc(
                _zero_length(self.records[0]["params"][k]["tensormap"]), t["elem_bytes"]
            )
        except launch.LaunchError:
            return False
        return _dims(kd["shape"], kd["strides"]) == _dims(t["shape"], t["strides"])

    def _own_param(self, name: str):
        """A scalar kernel parameter (TTGIR: a descriptor's shape/stride), by KIR name."""
        k = next(
            k
            for k, p in enumerate(self.params)
            if p["name"] == name and p["kind"] == "scalar"
        )
        w = 8 * self.params[k]["size"]
        return self._param(
            name, max(w, 32), [r["params"][k]["value"] for r in self.records]
        )

    def _synthetic(self, name: str, values: list):
        return self._param(name, 64, values)

    def _param(self, name: str, w: int, values: list):
        self.mem.used_params[name] = w
        for vals, v in zip(self.values, values):
            vals[name] = v
        return E.var(name, w)

    # ------------------------------------------------------- in-kernel ones
    def _dyn(self, tr: Translator) -> dict:
        return self.dyn.setdefault(tr, {"stage": {}, "descs": {}})

    def _active(self, tr: Translator, i, what: str) -> list:
        """The issuing threads (threads() indices), statically known and unconditional."""
        uni, var = tr.split_mask()
        act = tr.active(var)
        if not E.is_const(uni, 1) or not act:
            tr.fail(i, f"{what} under a condition that depends on runtime values "
                       "(or that no thread meets)")  # fmt: skip
        return act

    def staging_store(self, tr: Translator, i, maybe: bool = False) -> None:
        """st.shared (a drop): 32 lanes of one warp writing b32 words to the 128 bytes
        from a constant offset open a tensormap staging buffer: zeros (its fields then
        come from tensormap.replace alone), or a constant word per lane, the template in
        which Triton packs the fields it knows at compile time before it replaces the
        others (_template). Any other store that may overlap an open staging buffer
        closes it (a later cp_fenceproxy of it is refused), as does one that `maybe`
        happens (under a data predicate: of the mask's threads)."""
        stage = self._dyn(tr)["stage"]
        val = tr.operand_value(i.operands[1], 32) if len(i.operands) > 1 else None
        word = not maybe and i.opcode.endswith(".b32") and isinstance(val, tuple)
        zero = word and E.is_const(val, 0)
        # A word per lane: a value of the thread index only (a select of constants).
        fv = E.free_vars(val) if word and not zero else ()
        template = bool(fv) and all(map(E.is_thread_var, fv))
        if not zero and not template and not stage:
            return  # (most stores: nothing to check)
        a = self.mem.address(tr, i.operands[0])
        p = None if isinstance(a, Data) else _peel(a)
        span = None if p is None else _span(tr, p)
        if (
            (zero or template)
            and p is not None
            and span is not None
            and (span[2] == list(range(span[1], span[1] + 128, 4)))
        ):
            fields = {} if zero else self._template(tr, p[1], val, span[1])
            if isinstance(fields, dict):
                stage[(span[0], span[1])] = _Stage(fields, _Ctx.of(tr))
                return
            if fields is not None:  # no CUtensorMap: a plain store (_stage's refusal)
                self._dyn(tr).setdefault("templates", {})[(span[0], span[1])] = fields
        _close(stage, span)

    def _template(self, tr: Translator, off, val, first: int) -> dict | str | None:
        """The fields of a staging buffer whose 32 words a warp writes as per-lane
        constants (staging_store): the words decoded as the CUtensorMap they are
        (launch.decode, its address field aside: Triton packs every field it knows at
        compile time, leaves the others' bits 0 and replaces them, the global address
        always), each field as tensormap.replace writes it. None if a word is no constant;
        why not, if the words are no CUtensorMap launch.decode knows (a store of 32 words
        that is no staging buffer: refused only if a replace or cp_fenceproxy uses it)."""
        act = tr.active(tr.split_mask()[1])
        offs, vals = tr.instances(off), tr.instances(val)
        words = {}
        for t in act or ():
            if not (E.is_const(offs[t]) and E.is_const(vals[t])):
                return None
            words[(offs[t][2] - first) // 4] = vals[t][2] & 0xFFFFFFFF
        if sorted(words) != list(range(32)):
            return None
        raw = b"".join(struct.pack("<I", words[k]) for k in range(32))
        try:
            d = launch.decode(raw)
        except launch.LaunchError as e:
            return str(e)
        code = _TEMPLATE_ELEMTYPE.get((d["dtype"], d["tf32"]))
        if code is None or d["address"]:
            return (f"{d['dtype']} (TF32 {d['tf32']}) with address bits "
                    f"{d['address']:#x}")  # fmt: skip
        rank = d["rank"]
        fields: dict[tuple[str, int | None], tuple] = {
            ("rank", None): E.const(rank - 1, 32),
            ("elemtype", None): E.const(code, 32),
            ("interleave_layout", None): E.const(
                _INTERLEAVES.index(d["interleave"]), 32
            ),
        }
        for k in range(rank):
            fields[("box_dim", k)] = E.const(d["box"][k], 32)
            fields[("global_dim", k)] = E.const(d["dims"][k], 32)
            fields[("element_stride", k)] = E.const(d["estrides"][k], 32)
        for k, s in enumerate(d["strides_bytes"]):
            fields[("global_stride", k)] = E.const(s, 64)
        return fields

    def close_staging(self, tr: Translator, a=None, nbytes: int = 16) -> None:
        """A write of shared memory but st.shared, of nbytes per issuing thread at
        address a (%s: or %S:; None: unknown bytes): close the open staging buffers of
        the role it may overlap, all of them if its bytes are not static (module doc)."""
        stage = self._dyn(tr)["stage"]
        if not stage:
            return
        p = None if a is None or isinstance(a, Data) else _peel(a)
        if p is not None and p[0][2].startswith("%S:"):  # generic: the same bytes
            p = E.var("%s:" + p[0][2][3:], E.width(p[0])), p[1]
        _close(stage, None if p is None else _span(tr, p, nbytes))

    def _stage(self, tr: Translator, i, op, what: str) -> tuple:
        sym, off = self._smem(tr, i, op, f"the {what} staging address")
        if not E.is_const(off):
            tr.fail(i, f"{what} of a staging buffer at a non-constant offset")
        key = (sym, off[2])
        st = self._dyn(tr)["stage"].get(key)
        if st is None:
            why = self._dyn(tr).get("templates", {}).get(key)
            if why is not None:
                tr.fail(i, f"{what} of a tensormap staging buffer filled with a template "
                           f"that is no tiled CUtensorMap: {why}")  # fmt: skip
            tr.fail(i, f"{what} of a tensormap staging buffer that was not zeroed by "
                       "one warp first (32 lanes x st.shared.b32 0)")  # fmt: skip
        now = _Ctx.of(tr)
        if (
            st.ctx.stmts is not tr.stmts
            or now.regions[: len(st.ctx.regions)] != st.ctx.regions
        ):
            tr.fail(i, f"{what} in another branch or loop than its staging buffer's "
                       "zeroing (a uniform branch could skip it)")  # fmt: skip
        return key, st

    def _replace(self, tr: Translator, i, mn: str) -> None:
        """tensormap.replace.tile.<field>.shared::cta.b1024.<type> [a], {dim,} value."""
        what = mn.split(".")[2]
        if mn.endswith(".global"):
            tr.fail(i, f"tensormap.replace.{what} of a tensormap in global memory (gap: "
                       "only shared-memory staging buffers are modeled; the fields of a "
                       "descriptor edited in place are not known)")  # fmt: skip
        _key, st = self._stage(tr, i, i.operands[0], f"tensormap.replace.{what}")
        self._active(tr, i, f"tensormap.replace.{what}")
        if (p12 := bulk.of(tr)) is not None:  # P1-2: not an event
            bulk.fixed(p12, tr, self.mem.address(tr, i.operands[0]), 128,
                       "a tensormap staging buffer (tensormap.replace)")  # fmt: skip
        dim = None
        if len(i.operands) == 3:
            if i.operands[1][0] != "imm":
                tr.fail(i, "tensormap.replace with a runtime dimension", "error")
            dim = i.operands[1][1]
        v = tr.operand_value(i.operands[-1], 64 if i.opcode.endswith(".b64") else 32)
        u = tr.uniform(tr.as_int(v, f"the tensormap {what}"))
        if u is None:
            tr.fail(i, f"tensormap {what} varies across the threads of the role")
        st.fields[(what, dim)] = u

    def _cp_fenceproxy(self, tr: Translator, i, mn: str) -> None:
        """tensormap.cp_fenceproxy.global.shared::cta... [dst], [staging], 128: the
        descriptor of the staging buffer's fields is at dst from now on."""
        tr.aligned(mn)
        key, st = self._stage(tr, i, i.operands[1], "tensormap.cp_fenceproxy")
        if tuple(_Ctx.of(tr).regions) != st.ctx.regions:
            tr.fail(
                i,
                "tensormap.cp_fenceproxy in a branch inside its staging buffer's zeroing",
            )
        if i.operands[2] != ("imm", 128):
            tr.fail(i, "tensormap.cp_fenceproxy of other than 128 bytes", "error")
        self._active(tr, i, "tensormap.cp_fenceproxy")
        dst = tr.uniform(
            tr.as_int(
                self.mem.address(tr, i.operands[0]), "the descriptor's global address"
            )
        )
        if dst is None:
            tr.fail(
                i, "tensormap.cp_fenceproxy to an address that varies across the role"
            )
        if (p12 := bulk.of(tr)) is not None:  # P1-2: a tensormap write
            bulk.tmap(p12, tr, i, dst)
        name = f"tmap_{key[0]}_{key[1]}_line{i.line}"
        desc = self._kernel_desc(tr, i, name, st.fields)
        self._dyn(tr)["descs"][dst] = (desc, _Ctx.of(tr), i)
        if (
            tr.k.captures is not None
            and tr.name == "default"
            and not tr.forks
            and not tr.loops
        ):
            self.prologue_descs[dst] = desc  # (_desc)
        else:
            self.late_fences.append((tr.name, f"{tr.loc(i)} (PTX line {i.line})"))

    def _kernel_desc(self, tr: Translator, i, name: str, f: dict) -> Desc:
        missing = [x for x in _KERNEL_FIELDS if (x, None) not in f]
        if missing:
            tr.fail(i, f"in-kernel descriptor without {', '.join(missing)}")
        # The field holds rank - 1; never replaced, it keeps the zeroed buffer's 0: rank
        # 1 (Triton writes no rank for a 1-D descriptor).
        zero = E.const(0, 32)
        rank = _const(tr, i, f.get(("rank", None), zero), "rank") + 1
        need = [(x, k) for k in range(rank) for x in ("box_dim", "global_dim")] + [
            ("global_stride", k) for k in range(rank - 1)]  # fmt: skip
        if any(x not in f for x in need):
            tr.fail(i, f"in-kernel descriptor of rank {rank} without every box_dim, "
                       "global_dim and global_stride")  # fmt: skip
        for (x, _k), v in f.items():
            if (x == "element_stride" and not E.is_const(v, 1)) or (
                x == "interleave_layout" and not E.is_const(v, 0)
            ):
                tr.fail(i, f"in-kernel descriptor with an {x} other than "
                           f"{1 if x == 'element_stride' else 0} (KIR boxes are dense)")  # fmt: skip
        code = _const(tr, i, f.get(("elemtype", None), zero), "elemtype")
        eb = _ELEMTYPE_BYTES.get(code)
        if eb is None:
            tr.fail(
                i,
                f"in-kernel descriptor of elemtype {code} (13-15, packed sub-byte: gap)",
            )
        p = _peel(f[("global_address", None)])
        if (
            p is None
            or not p[0][2].startswith("%g:")
            or p[0][2][3:] not in self.mem.tensors
        ):
            tr.fail(i, "in-kernel descriptor whose global address is no kernel tensor")
        base = p[0][2][3:]
        if eb != self.mem.tensors[base]["elem_bytes"]:
            tr.fail(
                i,
                f"in-kernel descriptor elemtype ({eb} bytes) differs from {base}'s elements",
            )
        off = E.div_exact(E.resize(p[1], 64), eb)
        strides = [
            E.div_exact(E.resize(f[("global_stride", k)], 64), eb)
            for k in range(rank - 1)
        ]
        if off is None or None in strides:
            tr.fail(i, "in-kernel descriptor address or stride not provably a multiple of "
                       "its elements")  # fmt: skip
        box = [_const(tr, i, f[("box_dim", k)], "box_dim") for k in range(rank)]
        shape = [E.resize(f[("global_dim", k)], 64, False) for k in range(rank)]
        return Desc(name, "kernel", base, eb, box[::-1], shape[::-1],
                    ([E.const(1, 64)] + strides)[::-1], off)  # fmt: skip

    # ---------------------------------------------------------- bulk copies
    def _bulk(self, tr: Translator, i, k: int, size_k: int) -> tuple:
        """(tensor, element offset, elements, element bytes) of the global operand k of a
        bulk copy of the constant size operand size_k."""
        g = self.mem._global(tr, i, i.operands[k], 0)
        if g is None:
            tr.fail(i, "bulk copy global operand is a shared-memory address", "error")
        name, off, _n = g
        eb = self.mem.tensors[name]["elem_bytes"]
        n = tr.copy_size(i, size_k)
        if n is None:
            tr.as_int(tr.operand(i, size_k, 32), "the bulk copy size")
        if n is None or n % eb:
            tr.fail(
                i,
                f"bulk copy of a size that is not a constant number of {eb}-byte elements",
            )
        return name, off, n // eb, eb

    def _chunks(self, tr: Translator, i, k: int, size_k: int):
        """A bulk copy whose size operand is no constant but a count of the model times a
        constant chunk of whole elements (`(count, chunk)`: the rows a tile holds times
        its row bytes, each a separate copy of chunk bytes after the last): (tensor,
        element offset, chunk elements, element bytes, count); None otherwise."""
        if tr.copy_size(i, size_k) is not None or len(i.operands) <= size_k:
            return None
        v = tr.operand_value(i.operands[size_k], 32)
        if v is None or isinstance(v, Data) or E.thread_varying(v) \
                or any(x.startswith("%elect") for x in E.free_vars(v)):  # fmt: skip
            return None
        count, chunk = _factor(v)
        g = self.mem._global(tr, i, i.operands[k], 0)
        if g is None or chunk <= 1 or count is None:
            return None
        name, off, _n = g
        eb = self.mem.tensors[name]["elem_bytes"]
        return None if chunk % eb else (name, off, chunk // eb, eb, count)

    def _bulk_load(self, tr: Translator, i) -> None:
        """cp.async.bulk.shared(::cluster).global.mbarrier::complete_tx::bytes [dst], [src],
        size, [mbar] {, cache-policy}: gload of the elements, tma_load of bulk_<T>_<n>; a
        size of count x chunk bytes (_chunks): `count` such copies of chunk bytes, one
        after the other, in a KIR loop (the same bytes read and landing on the mbarrier)."""
        got = self._chunks(tr, i, 1, 2)
        if got is not None:
            return self._bulk_load_chunks(tr, i, *got)
        name, off, n, eb = self._bulk(tr, i, 1, 2)
        lanes = self._lanes(tr, i, "bulk copy") or _one_thread(tr)
        self.mem._event(tr, "gload", name, off, n)
        d = self.bulk.setdefault(
            f"bulk_{name}_{n}", Desc(f"bulk_{name}_{n}", "bulk", name, eb, [n])
        )
        d.uses.add("tma_load")
        sym, boff = self.mem._smem(tr, i, i.operands[3])
        nb = len(tr.barriers)
        tr.barrier_event("tma_load", sym, boff, "thread", lanes=lanes, desc=d.name,
                         coords=[off])  # fmt: skip
        self._landed_on(tr, i, nb)

    def _bulk_load_chunks(self, tr: Translator, i, name, off, n, eb, count) -> None:
        """_bulk_load of `count` copies of n elements at off + j n (j the KIR loop's
        variable), each landing its bytes on the copy's mbarrier."""
        if bulk.of(tr) is not None:
            tr.fail(i, "bulk copy of a size of the model in a P1 pass (gap: its landing's "
                       "bytes per chunk)")  # fmt: skip
        lanes = self._lanes(tr, i, "bulk copy") or _one_thread(tr)
        d = self.bulk.setdefault(
            f"bulk_{name}_{n}", Desc(f"bulk_{name}_{n}", "bulk", name, eb, [n])
        )
        d.uses.add("tma_load")
        sym, boff = self.mem._smem(tr, i, i.operands[3])
        j = tr.fresh("chunk")
        w = E.width(off)
        at = E.bin(
            "add", off, E.bin("mul", E.resize(E.var(j, 32), w, False), E.const(n, w))
        )
        ub = tr.json(E.resize(count, 32, False))  # (bound before the loop)
        tr.flush()
        saved, tr.stmts = tr.stmts, []
        mark = tr.push_scope()
        try:
            self.mem._event(tr, "gload", name, at, n)
            tr.barrier_event("tma_load", sym, boff, "thread", lanes=lanes, desc=d.name,
                             coords=[at])  # fmt: skip
            tr.flush()
        finally:
            tr.pop_scope(mark)
            body, tr.stmts = tr.stmts, saved
        one = {"e": "const", "w": 32, "v": 1}
        tr.stmts.append({"op": "for", "var": j, "lb": {"e": "const", "w": 32, "v": 0},
                         "ub": ub, "step": one, "body": body, "loc": tr.loc()})  # fmt: skip

    @staticmethod
    def _landed_on(tr: Translator, i, nb: int) -> None:
        """P1-2: the mbarrier use of the one tma_load (a shared::cluster bulk copy's
        complete_tx) emitted for the copy at i since the role had `nb` uses, for its
        landing's events (bulk.landed_on)."""
        p12 = bulk.of(tr)
        if p12 is not None and len(tr.barriers) == nb + 1:
            bulk.landed_on(p12, i, tr.barriers[-1])

    def _bulk_out(self, tr: Translator, i, kind: str) -> None:
        """cp.async.bulk.global.shared::cta.bulk_group / cp.reduce.async.bulk.global.
        shared::cta.bulk_group.<op>.<type> [dst], [src], size: gstore/gatomic of the
        elements (a reduce's type must be the tensor's element); a store several lanes
        of a warp may execute, once per distinct (dst, src) (_waterfall)."""
        name, off, n, eb = self._bulk(tr, i, 0, 2)
        if kind == "gatomic" and _reduce_bits(tr, i) != 8 * eb:
            tr.fail(
                i,
                f"bulk reduce of {i.opcode.split('.')[-1]} values into {eb}-byte elements",
            )
        if self._lanes(tr, i, "bulk " + ("reduce" if kind == "gatomic" else "store")) \
                and kind == "gstore":  # fmt: skip
            key = [
                self.mem.address(tr, i.operands[0]),
                self.mem.address(tr, i.operands[1]),
            ]
            self._waterfall(tr, i, key, lambda: self.mem._event(tr, kind, name, off, n))
            return
        tr.bulk_issuer = True  # policy `det`: the events name their issuing thread
        try:
            self.mem._tagged(
                tr,
                i,
                lambda: self.mem._event(tr, kind, name, off, n),
                kind == "gatomic",
            )
        finally:
            tr.bulk_issuer = False

    # ---------------------------------------------------------------- facts
    def _check_cross(self) -> None:
        """A worker used a prologue descriptor of the
        default's (_desc) and some other tensormap.cp_fenceproxy runs: refused (it may
        rewrite that descriptor)."""
        if self.cross_uses and self.late_fences:
            from .interp import Unsupported

            (r, at), (fr, fat) = self.cross_uses[0], self.late_fences[0]
            raise Unsupported(
                "tensormap.cp_fenceproxy", fat, f"a descriptor of the default's "
                f"prologue used by {r} at {at}, and a tensormap.cp_fenceproxy of {fr} "
                "outside that prologue, which may rewrite it")  # fmt: skip

    def facts(self) -> tuple:
        """(descs, values): Facts.descs {name: {kind, base, elem_bytes, box, shape,
        strides, uses}} of the descriptors with KIR events (shape/strides KIR JSON over
        Facts.params; None for a bulk descriptor), and per launch the values of the
        synthetic params."""
        self._check_cross()
        out = {}
        for d in list(self.host.values()) + list(self.bulk.values()):
            if d.uses:
                out[d.name] = {"kind": d.kind, "base": d.base, "elem_bytes": d.elem_bytes,
                               "box": list(d.box), "uses": sorted(d.uses),
                               "shape": [E.to_json(x) for x in d.shape] if d.kind != "bulk" else None,
                               "strides": [E.to_json(x) for x in d.strides] if d.kind != "bulk" else None}  # fmt: skip
                if d.origin is not None:
                    out[d.name]["origin"] = dict(d.origin)
        used = set(self.mem.used_params)
        return out, [
            {n: v for n, v in vals.items() if n in used} for vals in self.values
        ]


# ------------------------------------------------------------------- helpers


# Shared-memory bytes per packed global byte of a packed sub-byte format's box: 16U4_ALIGN16B
# and 16U6_ALIGN16B put each 8 / 12 packed bytes at the start of 16 shared bytes, 16U4_ALIGN8B
# packs them densely (tests/ptx/test_gpu_tma_subbyte.py, "load footprint").
_PACKED_SMEM = {
    "16U4_ALIGN8B": (1, 1),
    "16U4_ALIGN16B": (2, 1),
    "16U6_ALIGN16B": (4, 3),
}
# Packed bytes of 16 elements of a packed sub-byte format.
_PACKED_GROUP = {"16U4_ALIGN8B": 8, "16U4_ALIGN16B": 8, "16U6_ALIGN16B": 12}


def _hw_bytes(tr: Translator, i, d: Desc) -> int:
    """Shared-memory bytes one TMA instruction through d moves (P1-2): its hardware box
    (dense in shared memory: element stride 1, no interleave) times the element bytes, for a
    packed sub-byte format the shared image of its packed bytes (_PACKED_SMEM; the padding
    of each 16 counts as written)."""
    box = d.msg if d.msg is not None else d.box
    n = math.prod(box) * d.elem_bytes
    if d.packed:
        num, den = _PACKED_SMEM[d.packed]
        if (
            box[-1] * d.elem_bytes % _PACKED_GROUP[d.packed]
        ):  # its rows (packed bytes, KIR order)
            tr.fail(i, f"P1-2: TMA through {d.name}, a packed sub-byte descriptor whose box "
                       "is no whole number of 16-element groups")  # fmt: skip
        n = n * num // den
    return n


def _peel(e):
    from .mem import peel  # mem.py imports this module

    return peel(e)


def _span(tr: Translator, p, nbytes: int = 16):
    """(symbol, first byte, sorted per-thread byte offsets, end byte) of a shared store's
    address over its issuing threads, each writing at most nbytes, or None if that is
    not static."""
    if not p[0][2].startswith("%s:"):
        return None
    uni, var = tr.split_mask()
    act = tr.active(var) if E.is_const(uni, 1) else None
    inst = tr.instances(p[1]) if act else []
    offs = [inst[t] for t in act or ()]
    if not offs or not all(E.is_const(o) for o in offs):
        return None
    got = sorted(o[2] for o in offs)
    return p[0][2][3:], got[0], got, got[-1] + nbytes


def _close(stage: dict, span) -> None:
    """Close the open staging buffers of `stage` a store of span (_span; None: unknown
    bytes) may overlap."""
    for s, a0 in list(stage):
        if span is None or span[0] == s and span[1] < a0 + 128 and a0 < span[3]:
            del stage[(s, a0)]


def _same(a, b) -> bool:
    """Two mbarrier addresses (shared symbol, offset), or two None, are the same."""
    return a is b or (a is not None and b is not None and a[0] == b[0] and a[1] is b[1])


def _rank_const(tr: Translator, o) -> int | None:
    """An offset between two TMA messages of one
    block that is the same constant for every cluster rank (LLVM writes `(rank // 2) * 128
    + 64` as `(rank << 6) | 64` next to `(rank << 6) & 0x3f80`), else None. Exact: the
    rank sub-expression takes exactly the values 0 .. cluster size - 1, and nothing else
    may stay symbolic."""
    n = math.prod(tr.k.cluster)
    if n <= 1:
        return None
    rank = tr.sreg("%cluster_ctarank")
    vals = set()
    for r in range(n):
        v = E.subst_node(o, rank, E.const(r, E.width(rank)))
        if not E.is_const(v):
            return None
        vals.add(v[2])
    return vals.pop() if len(vals) == 1 else None


def _const(tr: Translator, i, v, what: str) -> int:
    if not E.is_const(v):
        tr.fail(i, f"in-kernel descriptor {what} is not a constant")
    return v[2]


def _one_lane_per_warp(tr: Translator) -> bool:
    """At most one lane of each warp issues under the current mask (statically)."""
    act = tr.active(tr.split_mask()[1])
    return act is not None and len({t // 32 for t in act}) == len(act)


def _factor(v) -> tuple:
    """(x, c): v as x times the product c of the constants of nested muls by a constant and
    shls by one around x ((None, 1) for a constant v)."""
    if E.is_const(v):
        return None, 1
    c = 1
    while v[0] == "bin":
        if v[2] == "mul" and E.is_const(v[4]) and v[4][2] > 0:
            c, v = c * v[4][2], v[3]
        elif v[2] == "mul" and E.is_const(v[3]) and v[3][2] > 0:
            c, v = c * v[3][2], v[4]
        elif v[2] == "shl" and E.is_const(v[4]) and 0 <= v[4][2] < E.width(v):
            c, v = c << v[4][2], v[3]
        else:
            break
    return v, c


def _one_thread(tr: Translator) -> bool:
    """One thread of the role issues (statically): its operands may be lane-dependent."""
    act = tr.active(tr.split_mask()[1])
    return act is not None and len(act) == 1


def _reduce_bits(tr: Translator, i) -> int:
    t = i.opcode.split(".")[-1]
    if t not in _REDUCE_BITS:
        tr.fail(i, f"bulk reduce of type .{t}", "error")
    return _REDUCE_BITS[t]


def _zero_length(d: dict) -> dict:
    """A zero-length tensor's descriptor (address 0): extents 2^32 are 0 (module doc)."""
    if d["address"] != 0:
        return d
    return {**d, "dims": [0 if n == 1 << 32 else n for n in d["dims"]]}


def _dims(shape: list, strides: list) -> list:
    return sorted((n, s) for n, s in zip(shape, strides) if n != 1)


def _elem_off(tm: dict, base: str) -> int:
    return next(c["elem_off"] for c in tm["base"] if c["tensor"] == base)


def tkinfo_version(cubin: bytes) -> str | None:
    """The compiler version ptxas (or the PTX compiler library a CuTe DSL embeds) records
    in a cubin's .note.nv.tkinfo, e.g. "12.9.83" of "release 12.9, V12.9.83"; None if the
    ELF has no such note."""
    try:
        (shoff,) = struct.unpack_from("<Q", cubin, 0x28)
        size, num, stridx = struct.unpack_from("<HHH", cubin, 0x3A)
        secs = [struct.unpack_from("<IIQQQQIIQQ", cubin, shoff + k * size)
                for k in range(num)]  # fmt: skip
        names = secs[stridx][4]
    except (struct.error, IndexError):
        return None
    for sec in secs:
        if cubin.startswith(b".note.nv.tkinfo\0", names + sec[0]):
            m = re.search(
                rb"release [\d.]+, V([\d.]+)", cubin[sec[4] : sec[4] + sec[5]]
            )
            return m.group(1).decode() if m else None
    return None


def desc_base(records: list, k: int, leaves: list, taken: dict) -> tuple:
    """(base, aliases): the tensor CuTe descriptor parameter k points into in every
    launch, from the record's address candidates (launch.resolve): the best match class
    ('exact', else 'inside', else 'shifted'). Several candidates of one storage are one
    host tensor passed under several jit names (aliases, in `leaves`, the jit argument
    order): the k-th such descriptor gets the k-th name, as param_table names aliased
    pointer fields (`taken` counts them; Tma refines it by layout). No candidate or
    distinct storages: (None, [])."""
    sets = set()
    for r in records:
        cands = (r["params"][k].get("tensormap") or {}).get("base") or []
        best = [c for c in cands if c["match"] == cands[0]["match"]]
        if len({tuple(c["storage"]) for c in best}) > 1:
            return None, []
        sets.add(frozenset(c["tensor"] for c in best))
    if len(sets) != 1:
        return None, []
    (names,) = sets
    if len(names) <= 1:
        return next(iter(names), None), []
    order = [n for n in leaves if n in names]
    if len(order) != len(names):
        return None, []
    j = taken.get(names, 0)
    taken[names] = j + 1
    return (order[j] if j < len(order) else None), order


def segment_dims(desc: list, tensor: list) -> list:
    """For each descriptor dim, the tensor dim it walks (same element stride and extent),
    or None: `desc` and `tensor` are per launch [(shape, strides)] in KIR order (the
    descriptor's values and the base tensor's); a match must be unique in every launch and
    the same in all (a descriptor inherits its base's segments by it)."""
    out = []
    for j in range(len(desc[0][0])):
        got = set()
        for (dsh, dst), (tsh, tst) in zip(desc, tensor):
            m = [
                t
                for t, (n, s) in enumerate(zip(tsh, tst))
                if (n, s) == (dsh[j], dst[j])
            ]
            got.add(m[0] if len(m) == 1 else None)
        out.append(got.pop() if len(got) == 1 else None)
    return out


def _box_footprint(j, box, coords, shape, strides, off, wrap=None, eb=1) -> dict:
    """offsets/mask TExprs of the elements c + i (i in the box) inside [0, shape), at
    off + sum (c + i) * stride (frontend/cute/ops_mem.py _box_footprint, which this copies:
    frontend/ptx is pure stdlib). c + i is computed along its own dim, then broadcast, as
    frontend/ttgir/to_kir.py _clipped_store does: Lean evaluates it over box[d] elements,
    not the whole box (three times: offsets and both bounds).
    That arithmetic is the TMA unit's (module doc, WRAP_TARGETS). On a target where its wrap
    modulo 2^64 was measured, `wrap` is the base's element bytes 2^k: the unit addresses
    byte (base + 2^k x offset) mod 2^64, so the offset is computed modulo 2^64 (no mark: a
    wrap is no violation) and taken modulo 2^(64 - k), unsigned, which is in the tensor
    exactly where that byte is. Elsewhere (`wrap` None) it is marked "tma" (KIR change 47):
    where it may wrap the access's footprint is unknown. The unit computes in bytes from the
    descriptor's address (the base's data pointer plus `off` elements of `eb` bytes), so it
    may wrap where the element arithmetic does not: the byte offset is computed too (the
    offset times eb, marked "tma", divided again), and a negative `off` may put the
    descriptor's address below 0 (no bound on the data pointer is assumed): a "tma" check
    that wraps where `off` < 0 (_below_zero)."""
    full = [b for b in box if b > 1] or [1]
    axes = {d: k for k, d in enumerate(d for d, b in enumerate(box) if b > 1)}

    def lift(x):
        return {"t": "splat", "shape": full, "w": 64, "a": j(x)}

    def node(t, w, **kw):
        return {"t": t, "shape": full, "w": w, **kw}

    tma = {"addr": "tma"} if wrap is None else {"addr": False}

    offsets, mask = None, None
    for d, (c, n, st) in enumerate(zip(coords, shape, strides)):
        pos = lift(c) if d not in axes else None
        if d in axes:
            cur = [box[d]]
            r = {"t": "bin", "shape": [box[d]], "w": 64, "o": "add", **tma,
                 "a": {"t": "splat", "shape": [box[d]], "w": 64, "a": j(c)},
                 "b": {"t": "range", "shape": [box[d]], "w": 64, "start": 0, "end": box[d]}}  # fmt: skip
            for ax in range(len(full)):
                if ax != axes[d]:
                    cur = cur[:ax] + [1] + cur[ax:]
                    r = {"t": "expand", "shape": list(cur), "w": 64, "a": r, "axis": ax}
            for ax in range(len(full)):
                if ax != axes[d]:
                    cur[ax] = full[ax]
                    r = {"t": "bcast", "shape": list(cur), "w": 64, "a": r, "axis": ax}
            pos = r
        term = node("bin", 64, o="mul", a=pos, b=lift(st), **tma)
        offsets = (
            term
            if offsets is None
            else node("bin", 64, o="add", a=offsets, b=term, **tma)
        )
        inside = node("bin", 1, o="and", a=node("cmp", 1, o="sge", a=pos, b=node("full", 64, v=0)),
                      b=node("cmp", 1, o="slt", a=pos, b=lift(n)))  # fmt: skip
        mask = inside if mask is None else node("bin", 1, o="and", a=mask, b=inside)
    if not E.is_const(off, 0):
        offsets = node("bin", 64, o="add", a=lift(off), b=offsets, **tma)
    if wrap is not None and wrap > 1:  # the element of the wrapped byte (docstring)
        bits = 64 - (wrap.bit_length() - 1)
        offsets = node(
            "bin", 64, o="and", a=offsets, b=node("full", 64, v=(1 << bits) - 1)
        )
    if wrap is None and eb > 1:  # the byte offset, which the unit computes (docstring)
        size = node("full", 64, v=eb)
        offsets = node("bin", 64, o="sdiv", b=size,
                       a=node("bin", 64, o="mul", a=offsets, b=size, **tma))  # fmt: skip
    if wrap is None and not E.is_const(
        off, 0
    ):  # (adds 0 x the check: evaluated, no value)
        check = {"t": "splat", "shape": full, "w": 64, "a": _below_zero(j(off))}
        zero = node("bin", 64, o="mul", a=check, b=node("full", 64, v=0), addr=False)
        offsets = node("bin", 64, o="add", a=offsets, b=zero, addr=False)
    return {"offsets": offsets, "mask": mask}


def _below_zero(off: dict) -> dict:
    """The KIR Expr of a check whose "tma" nodes wrap where `off` (a KIR Expr) is negative
    (KIR change 47: the descriptor's address, the data pointer plus `off` elements, may lie
    below 0, where the unit's sum wraps): (min(off, 0) - (2^63 - 1)) - 1 overflows i64
    exactly for a negative minimum."""

    def c(v):
        return {"e": "const", "w": 64, "v": v}

    neg = {"e": "select", "w": 64, "a": off, "b": c(0),
           "c": {"e": "cmp", "w": 1, "o": "slt", "a": off, "b": c(0)}}  # fmt: skip
    inner = {
        "e": "bin",
        "w": 64,
        "o": "sub",
        "a": neg,
        "b": c((1 << 63) - 1),
        "addr": "tma",
    }
    return {"e": "bin", "w": 64, "o": "sub", "a": inner, "b": c(1), "addr": "tma"}
