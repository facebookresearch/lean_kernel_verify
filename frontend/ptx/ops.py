# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""PTX op table of the PTX frontend: every normalized mnemonic -> one class.

    mnemonic(opcode) -> str              classify(instr) -> (class, reason)

Classes:

    event    becomes a KIR event or feeds an event model: global memory, mbarrier, TMA
             and bulk copies, tcgen05, CLC, thread and cluster barriers, in-kernel
             tensormaps, device assert
    value    defines a register the translator evaluates exactly: integer arithmetic,
             comparison, selection, moves, integer conversion, parameter loads, warp
             collectives
    control  ends a basic block: bra, brx.idx, ret
    drop     affects no spec: floating-point data, shared-memory data movement, fences,
             setmaxnreg, group bookkeeping. A dropped result is Data; the slicer rejects
             it if it ever reaches a root, so a wrong `drop` cannot hide an event
    refuse   never translated: the variant stops with the reason

So far the table only classifies; the KIR mapping and issue rules of each row come with
the translator. Rows follow the PTX ISA only (reasons name ISA sections, not table
numbers). A mnemonic without a row raises UnknownInstruction: the table grows by
deciding a row, never by a default.

Normalization (the spellings of LLVM, NVVM 20 and NVVM 23 meet on one mnemonic):
  - integer and bit types (.b32, .u64, .s16, .pred, .b128, .b1024), vector widths (.v4),
    repetition counts (.x16), cache hints (.L2::cache_hint) and spelled-out defaults
    (bra.uni's .uni, the .tile load mode, setp's comparison) are dropped;
  - an arithmetic, comparison, move or conversion op with any floating-point type
    collapses to `<op>.f` (all of them are drop);
  - .shared::cta is .shared and .param::entry is .param; mbarrier's default .sem.scope
    (.release.cta for arrive, .acquire.cta for test/try_wait, .relaxed.cta for
    expect_tx/complete_tx) is dropped, and so is bar/barrier's optional .cta (ISA: it
    does not change the instruction's semantics); tcgen05.mma's .scale_vec::1X/2X/4X is
    .block32/.block32/.block16, and its .collector::a::{fill,use,lastuse,discard} (the
    buffer the tensor core keeps A in between MMAs; tmem.py: every one reads A from its
    operand) is dropped; tcgen05.cp's .warpx* follows the shape;
  - ld/st/atom/red drop memory ordering, scope, .volatile, cache operators and .noftz,
    and put the state space first (_memory_op); strong(opcode) keeps what a load's
    ordering decides (a strong load's value is never a metadata read, mem.py).
E.g. `mbarrier.arrive.release.cta.shared::cta.b64` (NVVM 20), `mbarrier.arrive.shared.b64`
(NVVM 23) and `mbarrier.arrive.shared::cta.b64` (LLVM) are all `mbarrier.arrive.shared`.
"""

import re

CLASSES = ("event", "value", "control", "drop", "refuse")


class UnknownInstruction(Exception):
    pass


_INT_TYPE = re.compile(r"[bsu](?:8|16|32|64|128)|b1024|pred")
_FLOAT_TYPE = re.compile(
    r"(?:b?f16|f32|f64|tf32)(?:x2)?|(?:e4m3|e5m2|e2m1|e2m3|e3m2|ue8m0)x2"
)
_DROPPED = re.compile(r"[vx]\d+|L[12]::\w+|tile")
_CMP = {
    "eq", "ne", "lt", "le", "gt", "ge", "lo", "ls", "hi", "hs",
    "equ", "neu", "ltu", "leu", "gtu", "geu", "num", "nan",
}  # fmt: skip
_ALIAS = {
    "shared::cta": "shared",
    "param::entry": "param",
    "scale_vec::1X": "block32",
    "scale_vec::2X": "block32",
    "scale_vec::4X": "block16",
}
_MBAR_DEFAULT = {
    "arrive": "release.cta",
    "test_wait": "acquire.cta",
    "try_wait": "acquire.cta",
    "expect_tx": "relaxed.cta",
    "complete_tx": "relaxed.cta",
}
# Stronger qualifiers the model reads as the default: an arrive's release and a wait's
# acquire at cluster scope (CUTLASS's ClusterBarrier::arrive(cta_id) on a peer CTA's
# mbarrier, its cluster-scope wait loop) order at least what the default ones do, and the
# model takes every arrive as a release and every completed wait as an acquire.
_MBAR_AS_DEFAULT = {
    "arrive": ("release.cluster",),
    "test_wait": ("acquire.cluster",),
    "try_wait": ("acquire.cluster",),
}
_UNI = ("bra", "brx", "call", "ret")  # .uni: the same transfer, asserted non-divergent
# Ops whose class depends on the type: integer is exact value, float is Data.
FLOAT_OPS = (
    "add", "sub", "mul", "mad", "fma", "div", "rem", "abs", "neg", "min", "max", "setp",
    "set", "selp", "slct", "mov", "cvt", "redux", "testp", "copysign", "rcp", "sqrt",
    "rsqrt", "ex2", "lg2", "sin", "cos", "tanh",
)  # fmt: skip


_MNEMONICS: dict = {}  # opcode -> mnemonic(opcode)


def mnemonic(opcode):
    """The op table's key of an opcode: types, the cta of bar/barrier, default memory
    semantics and other modifiers that do not change the row dropped (memoized: the
    translators ask for it at every instruction they execute)."""
    r = _MNEMONICS.get(opcode)
    if r is None:
        r = _MNEMONICS[opcode] = _mnemonic(opcode)
    return r


def _mnemonic(opcode):
    base, *mods = opcode.split(".")
    if base in FLOAT_OPS and any(_FLOAT_TYPE.fullmatch(t) for t in mods):
        return base + ".f"
    out = [base]
    for t in mods:
        t = _ALIAS.get(t, t)
        if _INT_TYPE.fullmatch(t) or _FLOAT_TYPE.fullmatch(t) or _DROPPED.fullmatch(t):
            continue
        if (base in ("setp", "set") and t in _CMP) or (base in _UNI and t == "uni"):
            continue
        out.append(t)
    if base in ("bar", "barrier") and out[1:2] == ["cta"]:
        del out[1]
    if base == "mbarrier" and len(out) > 1 and out[1] in _MBAR_DEFAULT:
        defaults = (_MBAR_DEFAULT[out[1]],) + _MBAR_AS_DEFAULT.get(out[1], ())
        pairs = [d.split(".") for d in defaults]
        for i in range(2, len(out) - 1):
            if out[i : i + 2] in pairs:
                del out[i : i + 2]
                break
    if base in ("ld", "st", "atom", "red"):
        out = _memory_op(out)
    # tcgen05.mma: .collector::a::* names where A is kept between MMAs, not what it is
    # (so do .ws's .collector::b<k>::* for B).
    if out[:2] == ["tcgen05", "mma"]:
        out = [t for t in out if not t.startswith(("collector::a::", "collector::b"))]
    # tcgen05.cp: LLVM writes .warpx4.32x128b, the ISA (and NVVM) .32x128b.warpx4.
    if out[:2] == ["tcgen05", "cp"]:
        warps = [t for t in out if t.startswith("warpx")]
        out = [t for t in out if not t.startswith("warpx")]
        at = next(
            (i + 1 for i, t in enumerate(out) if re.fullmatch(r"\d+x\d+b", t)), len(out)
        )
        out[at:at] = warps
    return ".".join(out)


# Qualifiers of ld/st/atom/red that change no op table row: memory ordering and its
# scope (the model has no weak memory, as the fence rows; but see strong()), .volatile,
# the cache operators (ISA: Cache Operators: performance hints) and .noftz (subnormals
# of f16/bf16 data, which is Data).
_NO_EFFECT = {
    "weak", "relaxed", "acquire", "release", "acq_rel", "volatile",
    "cta", "cluster", "gpu", "sys", "ca", "cg", "cs", "lu", "cv", "nc", "wb", "wt", "noftz",
}  # fmt: skip
_SPACES = ("global", "shared", "shared::cluster", "local", "param", "const")
# A strong load (ISA: Memory Consistency Model: .volatile, .relaxed and .acquire are
# strong operations), or one through the .cv cache operator (ISA: Cache Operators:
# cached lines are stale, fetch again: a value meant to change): another thread may
# write the location while the kernel runs, so its value is Data, never the
# host-recorded contents of a metadata load. .weak (the default) and the other cache
# operators (.nc among them) keep the metadata read.
_STRONG = {"volatile", "relaxed", "acquire", "cv"}


def strong(opcode: str) -> bool:
    """opcode (as written, before mnemonic drops its ordering) is a strong or .cv ld."""
    base, *mods = opcode.split(".")
    return base == "ld" and not _STRONG.isdisjoint(mods)


# Timer special registers (PTX ISA: they differ between runs): data to the barrier pass
# (nbar.py), nondeterministic sources to the nondet pass (nondet.py, P2-3).
TIMERS = (
    "%clock",
    "%clock_hi",
    "%clock64",
    "%globaltimer",
    "%globaltimer_lo",
    "%globaltimer_hi",
)
_RED_NAMES = ("add", "min", "max", "inc", "dec", "and", "or", "xor", "cas", "exch")
_RED_TYPE = re.compile(r"[usb]\d+|f\d+|bf16|f16x2|bf16x2|tf32")


def red_op(opcode: str, dtype: str | None = None) -> str:
    """KIR `red` of an atom, red or cp.reduce (references/kir.md change 51): "<op>.<type>"
    from the opcode as written, the type from the opcode, else `dtype` (a TMA reduce's
    descriptor), else the op alone ("add": Lean takes its order dependence as unknown)."""
    parts = opcode.split(".")
    op = next((p for p in parts if p in _RED_NAMES), "?")
    ty = next((p for p in parts if _RED_TYPE.fullmatch(p)), dtype)
    return f"{op}.{ty}" if ty else op


def _memory_op(out: list) -> list:
    """ld/st/atom/red: _NO_EFFECT qualifiers dropped, the state space first (after
    .async), as LLVM and inline asm order them differently: `red.relaxed.gpu.global.add`,
    `red.global.gpu.relaxed.add` and `red.global.add` are all `red.global.add`."""
    base, *mods = out
    mods = [t for t in mods if t not in _NO_EFFECT]
    head = (
        [base] + [t for t in mods if t == "async"] + [t for t in mods if t in _SPACES]
    )
    return head + [t for t in mods if t != "async" and t not in _SPACES]


_RED_OPS = ("add", "min", "max", "inc", "dec", "and", "or", "xor")
_CTA = ("cta_group::1", "cta_group::2")
_TMA_LOAD_DST = ("shared", "shared::cluster")
_TMA_LOAD_OPT = (
    "",
    ".multicast::cluster",
    ".cta_group::2",
    ".multicast::cluster.cta_group::2",
    ".cta_group::2.multicast::cluster",  # (TLX's inline asm; ptxas takes either order)
)

# (class, reason, mnemonics): one row per family.
_ROWS = [
    (
        "value",
        "integer arithmetic, logic and shift (ISA: Integer Arithmetic, Logic and Shift "
        "Instructions): exact KIR expressions",
        "add sub mul.lo mul.hi mul.wide mad.lo mad.wide div rem min max neg and or xor not "
        "shl shr popc clz brev bfe bfi prmt lop3 shf.l.wrap shf.r.wrap shf.l.clamp "
        "shf.r.clamp".split(),
    ),
    (
        "value",
        "more integer arithmetic (ISA: Integer Arithmetic Instructions: abs, mad.hi, "
        "max/min .relu, bfind, dp2a, add/sub .sat, mul24, sad; packed .s16x2/.u16x2 "
        "add, sub, min, max, per 16-bit lane; prmt's modes, each a fixed byte selection "
        "per c[1:0]): exact KIR expressions",
        "abs mad.hi max.relu min.relu bfind bfind.shiftamt dp2a.lo dp2a.hi add.sat "
        "sub.sat mul24.lo mul24.hi sad".split()
        + [f"{op}.{t}16x2" for op in ("add", "sub", "min", "max") for t in "su"]
        + ["max.relu.s16x2", "min.relu.s16x2"]
        + [f"prmt.{m}" for m in ("f4e", "b4e", "rc8", "ecl", "ecr", "rc16")],
    ),
    (
        "value",
        "extended-precision arithmetic (ISA: Extended-Precision Integer Arithmetic "
        "Instructions): the carry flag CC.CF is exact within a basic block",
        "add.cc addc addc.cc sub.cc subc subc.cc mad.lo.cc mad.hi.cc madc.lo madc.hi "
        "madc.lo.cc madc.hi.cc".split(),
    ),
    (
        "event",
        "CTA barrier with a reduction (ISA: barrier.red, bar.red): a bar.sync (no P0 "
        "event) whose result is the and/or/popc of a predicate over the block's threads",
        [
            f"{b}.red.{op}{a}"
            for op in ("and", "or", "popc")
            for b, a in (("barrier", ""), ("barrier", ".aligned"), ("bar", ""))
        ],
    ),
    (
        "value",
        "comparison, selection, moves and integer conversion, saturating or not (ISA: "
        "Comparison and Selection, Data Movement and Conversion Instructions)",
        [
            "setp",
            "setp.and",
            "setp.or",
            "setp.xor",
            "set",
            "set.and",
            "set.or",
            "set.xor",
            "selp",
            "mov",
            "cvt",
            "cvt.sat",
            "cvta.param",
            "cvta.global",
            "cvta.to.global",
        ],
    ),
    (
        "value",
        "kernel parameter read (ISA: ld, .param state space): a host value",
        ["ld.param"],
    ),
    (
        "value",
        "warp collectives (ISA: elect.sync, shfl.sync, vote.sync, redux.sync), evaluated "
        "per thread by the thread model",
        ["elect.sync"]
        + [f"shfl.sync.{m}" for m in ("idx", "up", "down", "bfly")]
        + [f"vote.sync.{m}" for m in ("ballot", "any", "all", "uni")]
        + [f"redux.sync.{op}" for op in ("add", "min", "max", "and", "or", "xor")],
    ),
    (
        "value",
        "address of a peer CTA's shared memory (ISA: mapa): the event's cta",
        ["mapa.shared::cluster"],
    ),
    (
        "drop",
        "floating-point data (ISA: Floating-Point, Half Precision and Mixed Precision "
        "Instructions; cvt to or from a float type): the result is Data",
        [f"{op}.f" for op in FLOAT_OPS],
    ),
    (
        "event",
        "global memory access per thread (ISA: ld, st): gload/gstore or a metadata load; "
        "a generic one by its address (shared: Data; local: as ld/st.local)",
        ["ld.global", "ld", "st.global", "st"],
    ),
    (
        "event",
        "global atomics per thread (ISA: atom, red, and red.async .global, which takes no "
        "mbarrier: it completes on none): gatomic (atom.exch: gstore); a generic one on "
        "shared memory is Data (mem.py)",
        [f"atom{s}.{op}" for s in (".global", "") for op in _RED_OPS + ("exch", "cas")]
        + [f"red{s}.{op}" for s in (".global", "") for op in _RED_OPS]
        + ["red.async.global.add"],
    ),
    (
        "event",
        "thread-private local memory (ISA: ld, st on .local; LLVM's __local_depot): no "
        "KIR event; a store must stay inside the depot, a load is the value stored at its "
        "constant offset earlier in its basic block, else Data (mem.py)",
        ["ld.local", "st.local"],
    ),
    (
        "value",
        "address conversion of shared or local memory (ISA: cvta, cvta.to): exact between "
        "a window and the generic address of the same bytes (mem.py)",
        [
            "cvta.shared",
            "cvta.to.shared",
            "cvta.shared::cluster",
            "cvta.to.shared::cluster",
        ]
        + ["cvta.local", "cvta.to.local"],
    ),
    (
        "drop",
        "shared memory data (ISA: ld, st on .shared): the values are Data (the tensormap "
        "staging and CLC response reads are handled by the memory model)",
        ["ld.shared", "st.shared"],
    ),
    (
        "drop",
        "shared memory atomics (ISA: atom, red on .shared): shared memory is no event, "
        "an atom's results are Data; a write of shared memory, as a generic atom/red "
        "on a shared address (mem.py); red on .shared::cluster writes the shared memory "
        "of the CTA its address names (a mapa result: another CTA's), as st.async does "
        "but with no mbarrier (interp.SHARED_WRITERS: red.cluster)",
        [f"atom.shared.{op}" for op in _RED_OPS + ("exch", "cas")]
        + [f"red.shared.{op}" for op in _RED_OPS]
        + [f"red.shared::cluster.{op}" for op in _RED_OPS],
    ),
    (
        "event",
        "mbarrier (ISA: mbarrier.init, mbarrier.arrive, mbarrier.expect_tx, "
        "mbarrier.complete_tx): per-thread counts aggregate to one event",
        [
            "mbarrier.init.shared",
            "mbarrier.arrive.shared",
            "mbarrier.arrive.shared::cluster",
            "mbarrier.arrive.expect_tx.shared",
            "mbarrier.arrive.expect_tx.shared::cluster",
            "mbarrier.expect_tx.shared",
            "mbarrier.complete_tx.shared",
        ],
    ),
    (
        "refuse",
        "try_wait/test_wait outside a recognized wait loop (ISA: mbarrier.test_wait/"
        "mbarrier.try_wait): it may return false spuriously; only the whole loop waits",
        [
            f"mbarrier.{op}{parity}.shared"
            for op in ("try_wait", "test_wait")
            for parity in ("", ".parity")
        ],
    ),
    (
        "refuse",
        "relaxed arrive (ISA: mbarrier.arrive .relaxed): not modeled, as both legacy "
        "frontends refuse it",
        [
            "mbarrier.arrive.relaxed.cta.shared",
            "mbarrier.arrive.expect_tx.relaxed.cta.shared",
        ],
    ),
    (
        "event",
        "invalidation (ISA: mbarrier.inval): the end of a role's private synchronous "
        "cycle on the slot (init, arrivals, wait), whose events sync.py removes; refused "
        "otherwise",
        ["mbarrier.inval.shared"],
    ),
    (
        "event",
        "TMA tensor copy (ISA: cp.async.bulk.tensor, cp.reduce.async.bulk.tensor): "
        "load/reduce per issuing thread, store deduplicated per warp (tma.py, "
        "measured per ptxas version)",
        [
            f"cp.async.bulk.tensor.{d}d.{dst}.global.mbarrier::complete_tx::bytes{opt}"
            for d in range(1, 6)
            for dst in _TMA_LOAD_DST
            for opt in _TMA_LOAD_OPT
        ]
        + [f"cp.async.bulk.tensor.{d}d.global.shared.bulk_group" for d in range(1, 6)]
        + [
            f"cp.reduce.async.bulk.tensor.{d}d.global.shared.{op}.bulk_group"
            for d in range(1, 6)
            for op in _RED_OPS
        ],
    ),
    (
        "event",
        "asynchronous store or reduction into another CTA's shared memory (ISA: "
        "st.async, red.async): a complete_tx of its bytes on the destination CTA's "
        "mbarrier per executing thread (cluster.py); the data is Data",
        ["st.async.shared::cluster.mbarrier::complete_tx::bytes"]
        + [
            f"red.async.shared::cluster.mbarrier::complete_tx::bytes.{op}"
            for op in _RED_OPS
        ],
    ),
    (
        "event",
        "bulk copy (ISA: cp.async.bulk, cp.reduce.async.bulk): g2s/reduce per issuing "
        "thread, s2g deduplicated per warp (tma.py, measured per ptxas version); "
        ".add.noftz (f16/bf16) only keeps subnormals: still an add; a shared::cluster "
        "reduce into another CTA completes its n bytes on that CTA's mbarrier like the "
        "shared::cluster copy (cluster.py)",
        [
            "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes",
            "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes"
            ".multicast::cluster",
            "cp.async.bulk.shared.global.mbarrier::complete_tx::bytes",
            "cp.async.bulk.shared::cluster.shared.mbarrier::complete_tx::bytes",
            "cp.async.bulk.global.shared.bulk_group",
            "cp.reduce.async.bulk.global.shared.bulk_group.add.noftz",
        ]
        + [f"cp.reduce.async.bulk.global.shared.bulk_group.{op}" for op in _RED_OPS]
        + [
            f"cp.reduce.async.bulk.shared::cluster.shared.mbarrier::complete_tx::bytes.{op}"
            for op in _RED_OPS
        ],
    ),
    (
        "drop",
        "async-group bookkeeping (ISA: cp.async.bulk.commit_group/wait_group, "
        "cp.async.commit_group/wait_group): completion is not a spec event",
        [
            "cp.async.bulk.commit_group",
            "cp.async.bulk.wait_group",
            "cp.async.bulk.wait_group.read",
            "cp.async.commit_group",
            "cp.async.wait_group",
            "cp.async.wait_all",
        ],
    ),
    (
        "event",
        "non-bulk async copy global -> shared per thread (ISA: cp.async): gload",
        ["cp.async.ca.shared.global", "cp.async.cg.shared.global"],
    ),
    (
        "refuse",
        "cp.async.mbarrier.arrive.noinc (ISA: cp.async.mbarrier.arrive): the pending "
        "count is not incremented, so the arrival count depends on the copies",
        ["cp.async.mbarrier.arrive.noinc.shared"],
    ),
    (
        "event",
        "tcgen05 (ISA: TensorCore 5th Generation Family Instructions): TMEM allocation, "
        "ld/st/wait, cp, mma and commit are P1 events; commit arrives on an mbarrier",
        [f"tcgen05.alloc.{c}.sync.aligned.shared" for c in _CTA]
        + [f"tcgen05.dealloc.{c}.sync.aligned" for c in _CTA]
        + [f"tcgen05.relinquish_alloc_permit.{c}.sync.aligned" for c in _CTA]
        + [
            f"tcgen05.{op}.sync.aligned.{shape}{pack}"
            for op, packed in (("ld", ".pack::16b"), ("st", ".unpack::16b"))
            for shape in ("32x32b", "16x64b", "16x128b", "16x256b", "16x32bx2")
            for pack in ("", packed)
        ]
        + [
            f"tcgen05.ld.red.sync.aligned.32x32b.{op}{absolute}"
            for op in ("min", "max")
            for absolute in ("", ".abs")
        ]
        + ["tcgen05.wait::ld.sync.aligned", "tcgen05.wait::st.sync.aligned"]
        + [
            f"tcgen05.cp.{c}.{shape}"
            for c in _CTA
            for shape in (
                "128x256b",
                "4x256b",
                "128x128b",
                "64x128b.warpx2::02_13",
                "64x128b.warpx2::01_23",
                "32x128b.warpx4",
            )  # fmt: skip
        ]
        # the weight-stationary tcgen05.mma.ws, which the ISA allows with cta_group::1
        # only: P0 reads it as tcgen05.mma, tmem.py refuses it (R5)
        + [
            f"tcgen05.mma.ws.cta_group::1.kind::{kind}"
            for kind in ("f16", "tf32", "f8f6f4", "i8")
        ]
        + [
            f"tcgen05.mma.{c}.kind::{kind}"
            for c in _CTA
            for kind in (
                "f16",
                "tf32",
                "f8f6f4",
                "i8",
                "mxf8f6f4.block_scale.block32",
                "mxf4.block_scale.block32",
                "mxf4nvf4.block_scale.block32",
                "mxf4nvf4.block_scale.block16",
            )  # fmt: skip
        ]
        + [
            f"tcgen05.commit.{c}.mbarrier::arrive::one.shared::cluster{mc}"
            for c in _CTA
            for mc in ("", ".multicast::cluster")
        ]
        + [f"tcgen05.shift.{c}.down" for c in _CTA],
    ),
    (
        "event",
        "cluster launch control (ISA: clusterlaunchcontrol.try_cancel, "
        "clusterlaunchcontrol.query_cancel): the CLC schedule model",
        [
            "clusterlaunchcontrol.try_cancel.async.shared.mbarrier::complete_tx::bytes",
            "clusterlaunchcontrol.try_cancel.async.shared.mbarrier::complete_tx::bytes"
            ".multicast::cluster::all",
            "clusterlaunchcontrol.query_cancel.is_canceled",
            "clusterlaunchcontrol.query_cancel.get_first_ctaid",
        ]
        + [f"clusterlaunchcontrol.query_cancel.get_first_ctaid::{a}" for a in "xyz"],
    ),
    (
        "event",
        "thread and cluster barriers (ISA: bar/barrier, barrier.cluster): executed by "
        "whole roles; named barriers in P1, the cluster barrier model",
        [
            "bar.sync",
            "bar.arrive",
            "barrier.sync",
            "barrier.sync.aligned",
            "barrier.arrive",
            "barrier.arrive.aligned",
        ]
        + [
            f"barrier.cluster.{op}{a}"
            # .release / .acquire: the default semantics of arrive / wait, spelled out
            for op in (
                "arrive",
                "arrive.release",
                "arrive.relaxed",
                "wait",
                "wait.acquire",
            )
            for a in ("", ".aligned")
        ],
    ),
    (
        "drop",
        "warp convergence only (ISA: bar.warp.sync): no ordering across warps (a P1-2 "
        "pass orders the lanes of a warp by it, bulk.py `warp_sync`)",
        ["bar.warp.sync"],
    ),
    (
        "event",
        "in-kernel tensormap (ISA: tensormap.replace, tensormap.cp_fenceproxy): fields "
        "collected per cp_fenceproxy into a descriptor (a .global replace, a tensormap "
        "edited in global memory, is refused by tma.py)",
        [
            f"tensormap.replace.{field}.{space}"
            for space in ("shared", "global")
            for field in (
                "global_address",
                "rank",
                "box_dim",
                "global_dim",
                "global_stride",
                "element_stride",
                "elemtype",
                "interleave_layout",
                "swizzle_mode",
                "swizzle_atomicity",
                "fill_mode",
            )  # fmt: skip
        ]
        + [
            "tensormap.cp_fenceproxy.global.shared.tensormap::generic.release.gpu.sync.aligned"
        ],
    ),
    (
        "control",
        "control flow (ISA: Control Flow Instructions: bra, brx.idx, ret); brx.idx is "
        "the warp-specialize dispatch or a switch, which cfg.lower_switches rewrites into "
        "a compare chain",
        ["bra", "brx.idx", "ret"],
    ),
    (
        "event",
        "synthetic, not PTX: the outcome of a protocol region the frontend cut out of the "
        "kernel (proto.py; policy protocols): a read of its outcome table",
        ["lkv.outcome"],
    ),
    (
        "drop",
        "argument staging of a call (ISA: st, .param state space, also spelled "
        ".param::func): only calls of __assertfail, vprintf and libdevice are accepted, "
        "their arguments are Data",
        ["st.param", "st.param::func"],
    ),
    (
        "drop",
        "deliberate abort (ISA: trap): not modeled, the run is evaluated as if it were "
        "not reached, as the CuTe frontend does (references/frontend_cute.md)",
        ["trap"],
    ),
]

# (class, reason, prefixes): families whose modifiers never change the class.
_FAMILIES = [
    (
        "drop",
        "memory ordering only (ISA: membar/fence, tcgen05.fence): the model has no weak "
        "memory",
        ["fence", "membar", "tcgen05.fence"],
    ),
    (
        "drop",
        "no effect on any spec (ISA: griddepcontrol, setmaxnreg, prefetch, nanosleep; "
        "cp.async.bulk.prefetch.tensor: a tensor tile prefetched into L2; "
        "cp.async.bulk.prefetch: bytes of global memory prefetched into L2)",
        [
            "griddepcontrol",
            "setmaxnreg",
            "prefetch",
            "nanosleep",
            "cp.async.bulk.prefetch.L2.global",
        ]
        + [f"cp.async.bulk.prefetch.tensor.{d}d.L2.global" for d in range(1, 6)],
    ),
    (
        "drop",
        "L2 cache eviction policy (ISA: createpolicy): an opaque value that only the "
        ".L2::cache_hint operand of a memory instruction takes, which no rule reads",
        ["createpolicy"],
    ),
    (
        "refuse",
        "discard of a global cache line (ISA: discard.global.L2: a weak write of an "
        "indeterminate value to the 128 bytes at the address): not modeled (it needs the "
        "line's bounds in its tensor and the tensor's role, a scratch buffer's)",
        ["discard.global.L2"],
    ),
    (
        "drop",
        "shared memory data (ISA: ldmatrix, stmatrix): the values are Data",
        ["ldmatrix", "stmatrix"],
    ),
    (
        "drop",
        "warp-level matrix multiply on registers (ISA: mma.sync): no memory access, the "
        "results are Data",
        ["mma.sync"],
    ),
]

TABLE = {k: (cls, reason) for cls, reason, keys in _ROWS for k in keys}

_LOAD_MODE = (
    "refuse",
    "TMA im2col/scatter4 modes are not modeled (ISA: cp.async.bulk.tensor)",
)
_WARPID = (
    "refuse",
    "%warpid may change during execution (ISA: Special Registers: %warpid)",
)


_CALL = ("call",)  # _BY_OPCODE: a call, whose callee decides (_call)
_NO_ROW = ("no row",)  # _BY_OPCODE: no row decides the opcode
_BY_OPCODE: dict = {}  # opcode -> what the opcode alone decides (_opcode_class)


def classify(instr):
    """(class, reason) of a parse.Instr; UnknownInstruction if no row decides it. What
    the opcode alone decides is memoized (_opcode_class); a %warpid operand and a call's
    callee are read per instruction."""
    got = _BY_OPCODE.get(instr.opcode)
    if got is None:
        got = _BY_OPCODE[instr.opcode] = _opcode_class(instr.opcode)
    if got is _LOAD_MODE:
        return got
    if ("sreg", "%warpid") in instr.operands:
        return _WARPID
    if got is _CALL:
        return _call(instr)
    if got is _NO_ROW:
        raise UnknownInstruction(
            f"line {instr.line}: no op table row for {mnemonic(instr.opcode)} "
            f"({instr.opcode})"
        )
    return got


def _opcode_class(opcode):
    """classify's answer from the opcode alone: _LOAD_MODE, a row's (class, reason),
    _CALL or _NO_ROW."""
    if "gather4" in opcode:
        parts = opcode.removeprefix("cp.async.bulk.tensor.2d.").split(".")
        mods = set(parts)
        required = {
            "tile::gather4",
            "shared::cta",
            "global",
            "mbarrier::complete_tx::bytes",
        }
        if len(parts) == len(mods) and required <= mods <= required | {
            "cta_group::1",
            "L2::cache_hint",
        }:
            return "event", "CTA-local TMA gather4 load (ISA: cp.async.bulk.tensor)"
        return "refuse", "TMA gather4 modes outside CTA-local 2D loads are not modeled"
    if any(m in opcode for m in ("im2col", "scatter4")):
        return _LOAD_MODE
    key = mnemonic(opcode)
    if key == "call":
        return _CALL
    if key in TABLE:
        return TABLE[key]
    for cls, reason, prefixes in _FAMILIES:
        for p in prefixes:
            if key.startswith(p) and key[len(p) : len(p) + 1] in ("", ".", ":"):
                return cls, reason
    return _NO_ROW


def _call(instr):
    callee = next((op[1] for op in instr.operands if op[0] == "sym"), None)
    if callee == "__assertfail":
        return "event", "device assert (call __assertfail): KIR assert"
    if callee == "vprintf":
        return "drop", "device printf (call vprintf): affects no spec"
    if callee and callee.startswith("__nv_"):
        return "drop", "libdevice call: the result is Data"
    return (
        "refuse",
        f"call of {callee or 'a register'}: only __assertfail, vprintf and libdevice",
    )
