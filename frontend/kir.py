# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""KIR validator: enforces references/kir.md on a parsed JSON object.

    validate(obj) -> list[str]       # empty iff obj is valid KIR; dependency-free
    labels(obj[, input]) -> list[str]  # the specs a valid KIR (one input) is decided for
    sched_refs(obj) -> dict          # P2-2: CLC schedule input -> its reference schedule input

CLI: python3 -I kir.py FILE.json...  (prints errors, exit status 1 if any file is invalid)

Rules of kir.md beyond its field tables, which lean/KV relies on:

* An `event` statement is the Event object itself, inline:
  {"op": "event", "ev": "wait", "bar": ..., "idx": ..., "parity": ..., "loc": ...}.
* Every TExpr node carries "w" like an Expr node (`range` is i32 in TTGIR, `cmp` is 1).
  TExpr `ext` / `trunc` are the elementwise scalar casts (same shape as the operand).
* Integer fields that may depend on runtime values are Exprs: grid entries, tensor
  shape/strides, barrier count/num, event idx/count/bytes/parity/coords, loop bounds,
  conditions, work field values. Static attributes are JSON ints: warps,
  threads_per_issue, elem_bytes, box, arrive n, max_iters, axis, range start/end,
  const/full v, segments dim.
* Defaults: arrive "n" = 1, arrive "per_warp" = false, Expr/TExpr "addr" = false
  ("addr" only has an effect on bin add/sub/mul/shl and on trunc; true, or "tma": change
  47, the TMA unit's address computation, whose wrap makes the access's footprint unknown).
  "loc" is required on events and optional on the other statements.
* `expect_tx` only raises the expected transaction bytes; it is not an arrival. An
  `mbarrier.arrive.expect_tx` is emitted as `expect_tx` followed by `arrive`, in the role
  that arrives for that phase.
* Host-side Exprs (grid, tensor shape/strides, barrier num) may use only params: no pid,
  nprog, load or loop variables. A barrier's count may also use pid and nprog (change 49:
  one value per CTA, e.g. a count that depends on the CTA's rank in its cluster), but no
  load or loop variable.
* A barrier array may carry `place` (change 25): {"sym": its shared-memory symbol, "off":
  the byte offset of slot 0, a multiple of 8}; the arrays of one symbol with a const `num`
  cover disjoint bytes.
* Variables: one mutable environment per role. `let` assigns: it creates a variable or
  overwrites a visible one of the same width (loop-carried values, scf.if results). A
  variable is readable after a `let` in its block or an enclosing block (a name first
  assigned inside a branch or loop body is not readable after it); params and `for`
  variables are read-only.
* `coords`, `box` and `load` indices follow `shape` order (dim 0 first). A metadata
  tensor's contents are a flat buffer: element (i0, i1, ...) is
  contents[i0*strides[0] + i1*strides[1] + ...].
* Segments: "offsets" names a 1-D metadata tensor (segment z is rows
  [offsets[z], offsets[z+1]) of dim "dim"), "per" names the `work` field holding z; some
  `work` event must define that field.
* Case: "name" and a non-empty "inputs" list are required; "elision_flags" (optional) lists
  distinct flag names that select a mask-elided fast path (P0-5 checks P0-1 and P0-3 on the
  inputs that set one). An input need not name every elision flag (absent: not set).
* Input: "name" and "params" (every kernel param; signed values, i1 0/1) are required;
  "grid" (3 ints) overrides the grid Exprs, "shapes" overrides tensor shape Exprs,
  "metadata" must give the contents of every metadata tensor, "intended_writes" values
  are "all_rows_of_segments", "all", [[lo, hi], ...] half-open row ranges, or "unchecked"
  (opt-out). An output tensor missing from "intended_writes" is valid KIR but fails P0-3.
* Optional, informational top-level fields (Layer 2 ignores them): "target" (the GPU
  architecture the IR was compiled for) and "compiler" ({"name", "version"} strings).
* A tensor that a gstore, gatomic, tma_store or tma_reduce writes is not "input": an
  output (which P0-3 checks against intended_writes) or workspace.
* P1 KIR (kir.md, change 10; file suffix .p1.json): a top-level "tmem" {"cols", "base"}
  is present iff some `tmem`, `tmem_wait` or `named_bar` event exists (a P0 KIR has
  none of them). cols is 32, 64, 128, 256 or 512; base "zero" (absolute addresses, the
  fake-zero-base idiom) needs cols 512, else "relative". A `tmem` event has a w=32
  `warp` and non-empty `rects` {"use", "write", "lane", "nlanes", "col", "ncols"}
  (lane/col w=32 Exprs; nlanes 16/32/64/128; 1 <= ncols <= 512): ld only data reads,
  st and cp only data writes, mma exactly one d write, at most one a read and zero or
  two sf reads (or four d writes and zero or four a reads, one per lane quarter: M = 64,
  change 30); a role with a cp or mma event has one warp (the landing rule needs the
  issuing thread). `named_bar` id and count are const Exprs, count a positive multiple
  of 32; `tmem_wait` and `named_bar` flags are booleans; "site" is an optional string.
  An ld/st `tmem` event may carry "maybe" (change 45): true, or "arm" (its completing wait
  follows it in its arm); a `tmem_wait` "maybe": true.
  In a role of several warps every warp issues each mbarrier event (the CuTe P1 pass
  splits roles so); checked here as: an arrive gives at least `warps` arrivals.
* P0-6 KIR (kir.md, change 14; file suffix .nb.json): a top-level "nbar" object (the
  frontend's barrier sites, informational) marks a KIR without barriers, whose tensors are
  all 1-D metadata tensors and whose only events are `named_bar`
  (as in a P1 KIR, without "tmem"), `nb_open` {"kind", "certain", "why", "id", "count",
  "sync"} (kind one of NB_KINDS, certain/sync booleans, why a string, id/count null or a
  const Expr) and `nb_rep` {"begin", "why", "key"} (begin a boolean; key an optional string,
  the region's identity across the roles of one split role); in each role the `nb_rep`
  events nest (every begin has its end, in the same statement list). A KIR without
  "nbar" has neither `nb_open` nor `nb_rep` events. Only a P0-6 KIR's `named_bar` may
  have "all" (a boolean; true only with "sync" true): the instruction names no thread
  count.
* P1-2 (kir.md, change 15): a P1 KIR may name the P1 specs it is decided for in a top-level
  "p1" (a non-empty list of distinct labels "P1-1", "P1-2"; absent: ["P1-1"]); "tmem" is
  present iff "P1-1" is named, `tmem` and `tmem_wait` events need P1-1, `named_bar` either.
  The P1-2 events need P1-2: `bulk_store` (kind tensor | tensor_reduce | bulk |
  bulk_reduce; w=32 `warp`, optional w=32 `lane` (absent: the elected lane); `sym` a string,
  `src` an Expr, `bytes` a positive int; optional `tmap` {"base": string, "addr": Expr}),
  `bulk_commit`, `bulk_wait` (`n` a non-negative int, `read` a boolean), `smem_write` (`sym`,
  `offsets` TExpr of byte offsets, `mask` null, `bytes` a positive int, w=32 `warp`,
  optional w=32 `lane`, optional boolean `sync` (no `lane` with it), optional boolean
  `async` (the landing of an asynchronous copy), optional `cta`, optional `bar` and w=32
  `idx`, both or neither, only with `async` and without `cta`: the mbarrier the copy
  completes its bytes on, in the issuing CTA or, with the optional boolean `leader` (only
  with them), in its pair leader's) and
  `tmap_write` (`base` a string, `addr` an Expr, w=32 `warp`), and `warp_sync` (no
  fields: a full-warp bar.warp.sync or elect.sync of every warp of the role). A P1-2 KIR
  may give
  "cta_threads", the CTA's thread count (a positive multiple of 32, at least the roles'
  threads).
* P1-3 (kir.md, change 24): "p1" may name "P1-3"; a KIR naming P1-2 or P1-3 may carry the
  P1-2 events and "cta_threads". Only a KIR naming P1-3 has the P1-3 events `smem_read`
  (`sym` a string, `offsets` a TExpr of byte offsets, `bytes` a positive int, optional `mask`
  (null or a w=1 TExpr of the offsets' shape), optional w=32 `warp` (absent: some threads of
  the role), optional w=32 `lane` (only with `warp`), optional `cta`) and `proxy_fence`
  (optional w=32 `warp` (absent: every thread of the role) and `lane` (only with `warp`),
  optional boolean `cluster`), and an smem_write's optional `proxy`
  ("async", only with `async`: an async-proxy landing); an smem_write with `proxy` may name
  `bar` and `idx` with `cta` (no `leader`): the mbarrier slot in that CTA, and carry `misses`
  (as a bulk_store's, change 19: the byte runs it must not meet).
* `every` (kir.md, changes 24 and 39): a KIR naming P1-2 or P1-3 may give an arrive the
  optional boolean `every` (once its arrivals happened, every thread of the role passed the
  role's events before it).
* Clusters (kir.md, change 11): an optional top-level "cluster" [x, y, z] of positive ints
  (default [1, 1, 1]). Barrier events may name another CTA of the cluster: "cta" (arrive,
  expect_tx, wait, complete_tx) is a w=32 Expr, its rank in the cluster; "cta_mask"
  (commit_arrive, tma_load, tmem) a w=32 Expr, a set of ranks; tma_load's "leader" (bool,
  default false) completes each destination's bytes on its pair leader's slot. They and the
  `complete_tx` event (bar, idx, bytes) need a cluster of more than one CTA, "leader" an
  even cluster size.
* Handoffs (kir.md, change 17): `handoff_put` {"chan": string, "value": w=32 Expr} and
  `handoff_get` {"chan": string, "var": string, bound at w=32 like a `let`}, each with an
  optional "index" (w=32 Expr: the element of a ring channel, change 22). The roles
  that put a channel are one role or parts of one (the same role "group", an optional
  string); every read channel has a putter. A role may read channels it or another role
  puts (change 28; putters that read each other's channels are a limit Lean reports).
* Global synchronization (kir.md, change 18): a `global` tensor with "sync" {"width": 32|64}
  is a sync tensor: elem_bytes = width / 8, role "workspace", not metadata (but with
  "metadata_written", change 41); only the sync events
  `gsig`, `gwait` and `gclaim` name it (no data event), and those name only sync tensors. Their
  `index` is a w=32 or w=64 Expr (an element offset). `gsig` stores `value` (the word's width;
  "data_lo": on a 64-bit word, its low half is data); `gwait` on a 64-bit word waits until the
  word's tag (its high half) is `target` (w=32) and may bind "var" with "w" 32 (together) to its
  low half; `gclaim` binds "var" (with "w" the word's width) to its claim. `rput` {chan, ord,
  field, value} and `rget` {chan, ord, field, var, w} are a relay slot's write and read. A KIR
  with sync tensors may carry `named_bar` events without a top-level "tmem". Inputs may give
  "capacity" {"ctas": int, "clusters": int (optional)} and "sync_groups" (lists of linear CTA
  indices that synchronize outside the model). A KIR with `gclaim` events has a top-level
  "representative" list naming "claims".
* Views (kir.md, change 31): an input may give "views" {X: {"of": Y, "offset": int}}: the
  written tensor X's element o is the written tensor Y's element o + offset on that input
  (two views of one storage; P0-3 counts both in Y). X and Y are distinct tensors of this KIR
  with one element size, both written; Y is no view itself, and intended_writes does not
  name X on that input. An optional "unchecked": true (the case names X `unchecked`): X's
  writes count in Y's coverage where they land in Y's intended region, its plain stores
  elsewhere are not checked.
* Frontend notes (kir.md, change 27): an optional top-level "notes", a list of {"loc": string,
  "msg": string}: findings of the frontend that are not violations of a spec and block no
  verdict (a .aligned instruction whose lanes reach it on different paths). Layer 2
  ignores them; scripts/lkv.py lists them in the report.
* Metadata the launch may write (kir.md, change 41): a metadata tensor with
  "metadata_written": true (only on a metadata tensor) may also be written by `gstore` and
  `gatomic` events, or be a sync tensor (whose words it then also reads with `gload` events,
  P0-1's, beside its `load`s); without it a write event naming a metadata tensor is
  invalid. On an input where an element a `load` of it read is written or named by a sync event
  of any CTA, no spec is decided (Eval.lean `checkMetaWritten`).
* Store sources without static bounds (kir.md, change 19): a `bulk_store` may carry "misses",
  a non-empty list of byte runs {"lo": int, "hi": int, "what": string} (lo < hi) of its
  `sym` written outside the P1-2 events, `what` naming the writes; on an input where the
  bytes the store reads, [src, src + bytes) with `src` read signed, meet a run, P1-2 is
  undecided (the store's order with those writes is not modeled). Nothing else reads it.
* Spins (kir.md, change 29): a P0 KIR (no "nbar", "tmem" or "p1") may carry "spins", a
  non-empty list of {"role": a role's name, "loc": a string, "line": a positive int}: the
  spins on shared memory the translation dropped, assumed to end (lkv.py reports P0-2 and
  P0-7 undecided on it). Lean does not read it.
* Counters (kir.md, change 35): a P0 KIR may declare "counters", a non-empty list of distinct
  names of shared-memory counter words (one per CTA), which its events `ctr_init` {"ctr"},
  `ctr_add` {"ctr", "n" (w=32), "cta" (optional, w=32: a rank of the cluster)} and `ctr_wait`
  {"ctr", "cmp": "sle" | "slt" | "ule" | "ult", "bound" (w=32)} name; P0-2 decides them.
* P0-6 witness KIR (kir.md, change 23; file suffix .nbw.json): a P0-6 KIR whose "nbar" has
  "witness" true (a boolean) may also declare sync tensors and carry `gsig` and `gclaim` (then
  "representative"), and only it has `gtake` {"tensor", "index", "accept", "var", "w"} (the
  value a spin accepts: "w" the word's width, "accept" a w=1 condition read with "var" bound,
  which the take then binds), `gdirty` {"tensor", "index"} (a write the run does not fix) and
  `unknown` {"var", "w" (1, 32 or 64), "why"} (a value the run does not fix, bound to none).
* Lazy lets (kir.md, change 42): a `let` may carry "lazy" (a boolean): with true, nothing
  happens at the `let`, and the first read of its variable evaluates its expression with the
  values its variables had at the `let` (its events and failure happen at that read).
* Values (kir.md, change 52): a P0 KIR with a top-level "values" (a boolean) true is a V KIR.
  Only it has the value statements `vlet`, `vload`, `vstore`, `vred` and `vshfl` (each with a
  `loc`), and it may carry `named_bar` events without a top-level "tmem". Every TExpr of a value
  statement or VExpr has shape [T], T = 32 x the role's warps: `offsets` w=32 or 64, `mask` and
  `valid` w=1 (or null), `src` w=32. A global access names a global data tensor (no sync
  tensor), a shared one a symbol; vstore and vred write no input (change 6) and a metadata
  tensor only with metadata_written (change 41); the element's format is whole bytes, a global
  tensor's elem_bytes, and a vred's a float or a signed or unsigned integer. Value variables
  are bound like `let`s (vlet, vload, vshfl and a vred's `var`; readable in the block of the
  binding and the blocks it encloses, assigned again only with their format), and no value
  variable has the name of an integer variable or param visible there, nor an integer
  variable a value variable's. A VExpr ("x") has a format "fmt" (a float format, b<w>, s<w>,
  u<w> with 1 <= w <= 64, or pred) and operands of the formats its node needs: `op`, a float
  format and its operand count; `iop`, b, s or u (pred for and, or, xor, not) and its count;
  `cmp`, a pred from one float format (num and nan alone may test one operand); `sel`, a pred
  condition and arms of its format; `cvt`, no b or pred on either side; `bits`, one width;
  `pack`, a non-empty list of parts whose widths sum to its own; `extract`, bits inside its
  operand; `const`, bits that fit; `contract` only on an add, sub or mul without `rnd`.
  Rounding modes as PTX requires its rounding modifiers: an op's `rnd` is required on fma,
  div, sqrt and rcp, optional on add, sub and mul, absent on the others, and never rna; only
  add, sub, mul and fma take `sat`. A cvt's `rnd` is required where the conversion may round
  (cvt_rounding: float to integer, integer to float, float to another float format but for
  the exact widenings of f16, bf16 and f32), optional between equal float formats (an integral
  rounding), absent elsewhere (integer to integer, the exact widenings); an integral rounding
  (to an integer, or between equal formats) is rn, rz, rm or rp.
"""

import json
import re
import sys

WIDTHS = (1, 32, 64)
INT_TYPES = {"i1": 1, "i32": 32, "i64": 64}
BIN_OPS = (
    "add", "sub", "mul", "sdiv", "udiv", "srem", "urem", "shl", "ashr", "lshr",
    "and", "or", "xor", "smin", "smax", "umin", "umax",
)  # fmt: skip
CMP_OPS = ("eq", "ne", "slt", "sle", "sgt", "sge", "ult", "ule", "ugt", "uge")
IRS = ("ttgir", "cute-mlir", "ptx")
TARGETS = ("sm_100", "sm_103")
TENSOR_KINDS = ("global", "desc")
TENSOR_ROLES = ("input", "output", "workspace")
INTENDED_NAMED = ("all_rows_of_segments", "all", "unchecked")

EXPR_FIELDS = {
    "const": {"v"},
    "var": {"name"},
    "pid": {"axis"},
    "nprog": {"axis"},
    "bin": {"o", "a", "b"},
    "cmp": {"o", "a", "b"},
    "select": {"c", "a", "b"},
    "ext": {"signed", "a"},
    "trunc": {"a"},
    "load": {"tensor", "index"},
}
TEXPR_FIELDS = {
    "range": {"start", "end"},
    "splat": {"a"},
    "bcast": {"a", "axis"},
    "expand": {"a", "axis"},
    "bin": {"o", "a", "b"},
    "cmp": {"o", "a", "b"},
    "select": {"c", "a", "b"},
    "full": {"v"},
    "ext": {"signed", "a"},
    "trunc": {"a"},
}
STMT_FIELDS = {
    "let": {"var", "expr"},  # optional "lazy" (STMT_OPTIONAL, change 42)
    "for": {"var", "lb", "ub", "step", "body"},
    "while": {"cond", "body", "max_iters"},
    "if": {"cond", "then", "else"},
    "assert": {"cond", "msg"},
    "assume": {"cond", "msg"},
}
STMT_OPTIONAL = {"let": {"lazy"}}
# The value statements of a V KIR (kir.md change 52): required and optional fields besides "op"
# and "loc" (a global access names a "tensor", a shared one a "sym")
VALUE_STMTS = {
    "vlet": ({"var", "v"}, set()),
    "vload": ({"space", "offsets", "mask", "fmt", "var"}, {"tensor", "sym", "other"}),
    "vstore": ({"space", "offsets", "mask", "v"}, {"tensor", "sym"}),
    "vred": ({"space", "offsets", "mask", "o", "v"}, {"tensor", "sym", "var"}),
    "vshfl": ({"var", "v", "src", "valid"}, set()),
}
# The value expressions (VExpr, tagged "x", each with "fmt"): required and optional fields
VEXPR_FIELDS = {
    "var": ({"name"}, set()),
    "const": ({"bits"}, set()),
    "int": ({"t"}, set()),
    "op": ({"o", "args"}, {"rnd", "ftz", "sat", "contract"}),
    "cvt": ({"a"}, {"rnd", "sat", "relu"}),
    "cmp": ({"o", "a"}, {"b"}),
    "sel": ({"c", "a", "b"}, set()),
    "bits": ({"a"}, set()),
    "iop": ({"o", "args"}, set()),
    "pack": ({"parts"}, set()),
    "extract": ({"a", "lo"}, set()),
    "undef": (set(), set()),
}
# The floating-point value formats and their widths (IR.lean `VFmt`, `VFmt.width`); besides
# them b<w>, s<w> and u<w> (bits, signed and unsigned integers, 1 <= w <= 64) and pred
VFMT_FLOATS = {"f64": 64, "f32": 32, "tf32": 32, "f16": 16, "bf16": 16, "e4m3": 8, "e5m2": 8,
               "e2m3": 6, "e3m2": 6, "e2m1": 4, "ue8m0": 8, "ue4m3": 8}  # fmt: skip
VFMT_INT = re.compile(r"([bsu])([1-9][0-9]?)")
VFMT_EXPECTED = (
    "expected a value format: f64, f32, tf32, f16, bf16, e4m3, e5m2, e2m3, e3m2, e2m1, "
    "ue8m0, ue4m3, b<w>, s<w>, u<w> (1 <= w <= 64) or pred"
)
# `op` (floating-point) and `iop` (integer) instructions and their operand counts, in IR.lean's
# `VOp` and `IOp` order; the iops that also take predicates
VOPS = {"add": 2, "sub": 2, "mul": 2, "fma": 3, "div": 2, "sqrt": 1, "rcp": 1, "min": 2,
        "max": 2, "min_nan": 2, "max_nan": 2, "abs": 1, "neg": 1, "copysign": 2,
        "ex2_approx": 1, "lg2_approx": 1, "rcp_approx": 1, "rsqrt_approx": 1,
        "sqrt_approx": 1, "tanh_approx": 1, "sin_approx": 1, "cos_approx": 1,
        "div_approx": 2, "div_full": 2}  # fmt: skip
IOPS = {"add": 2, "sub": 2, "mul": 2, "mulhi": 2, "mulhi_u": 2, "and": 2, "or": 2, "xor": 2,
        "not": 1, "shl": 2, "lshr": 2, "ashr": 2, "smin": 2, "smax": 2, "umin": 2, "umax": 2}  # fmt: skip
PRED_IOPS = ("and", "or", "xor", "not")
FCMPS = ("eq", "ne", "lt", "le", "gt", "ge", "equ", "neu", "ltu", "leu", "gtu", "geu",
         "num", "nan")  # fmt: skip
RNDS = ("rn", "rz", "rm", "rp", "rna")
# PTX's rounding modifiers on the ops: required (no default) on the IEEE fma, div, sqrt and rcp,
# optional on add, sub and mul (default rn), none on the others; .sat on add, sub, mul, fma only
OP_RND_REQUIRED = ("fma", "div", "sqrt", "rcp")
OP_RND_OPTIONAL = ("add", "sub", "mul")
OP_SAT = ("add", "sub", "mul", "fma")
# The conversions between float formats that never round (cvt_rounding): source, destination
CVT_EXACT = {
    ("f16", "f32"),
    ("f16", "f64"),
    ("bf16", "f32"),
    ("bf16", "f64"),
    ("f32", "f64"),
}
CVT_SATS = ("sat", "satfinite")
VREDS = ("add", "min", "max")
VSPACES = ("global", "shared")
EVENT_FIELDS = {
    "bar_init": ({"bar", "idx", "count"}, set()),
    "inval": ({"bar", "idx"}, {"joined"}),
    "arrive": ({"bar", "idx"}, {"n", "per_warp", "cta", "every", "who"}),
    "commit_arrive": ({"bar", "idx"}, {"cta_mask"}),
    "expect_tx": ({"bar", "idx", "bytes"}, {"cta"}),
    "wait": ({"bar", "idx", "parity"}, {"cta"}),
    "wait_reach": ({"bar", "lo", "hi"}, set()),  # KIR change 37
    "tma_load": ({"desc", "coords", "bar", "idx"}, {"cta_mask", "leader"}),
    "tma_gather4": ({"desc", "coords", "bar", "idx"}, set()),
    "complete_tx": ({"bar", "idx", "bytes", "cta"}, set()),
    "tma_store": ({"desc", "coords"}, {"issuer"}),
    "tma_reduce": ({"desc", "coords"}, {"red", "issuer"}),
    "gload": ({"tensor", "offsets", "mask"}, set()),
    "gstore": (
        {"tensor", "offsets", "mask"},
        {"part", "nondet", "nondet_maybe", "issuer"},
    ),  # part: KIR change 48
    "gatomic": (
        {"tensor", "offsets", "mask"},
        {"red", "nondet", "nondet_maybe", "issuer"},
    ),
    "work": ({"fields"}, set()),
    "tmem": ({"inst", "warp", "rects"}, {"site", "cta_mask", "maybe"}),
    "tmem_wait": ({"ld"}, {"maybe"}),
    "named_bar": ({"id", "count", "sync"}, {"all"}),
    "nb_open": ({"kind", "certain", "why", "id", "count", "sync"}, set()),
    "nb_rep": ({"begin", "why"}, {"key"}),
    "bulk_store": ({"kind", "warp", "sym", "src", "bytes"}, {"lane", "tmap", "misses"}),
    "bulk_commit": (set(), set()),
    "bulk_wait": ({"n", "read"}, set()),
    "smem_write": (
        {"sym", "offsets", "mask", "bytes", "warp"},
        {"lane", "sync", "async", "cta", "bar", "idx", "leader", "proxy", "misses"},
    ),
    "smem_read": ({"sym", "offsets", "bytes"}, {"mask", "warp", "lane", "cta"}),
    "proxy_fence": (set(), {"warp", "lane", "cluster"}),
    "tmap_write": ({"base", "addr", "warp"}, set()),
    "warp_sync": (set(), set()),
    "handoff_put": ({"chan", "value"}, {"index", "cta", "bar", "idx"}),
    "handoff_get": ({"chan", "var"}, {"index"}),
    "gsig": ({"tensor", "index", "value"}, {"data_lo"}),
    "gwait": ({"tensor", "index", "target"}, {"timeout", "var", "w"}),
    "gclaim": ({"tensor", "index", "value", "var", "w"}, set()),
    "rput": ({"chan", "ord", "field", "value"}, set()),
    "rget": ({"chan", "ord", "field", "var", "w"}, set()),
    "gtake": ({"tensor", "index", "accept", "var", "w"}, set()),
    "gdirty": ({"tensor", "index"}, set()),
    "unknown": ({"var", "w", "why"}, set()),
    "ctr_init": ({"ctr"}, set()),
    "ctr_add": ({"ctr", "n"}, {"cta"}),
    "ctr_wait": ({"ctr", "cmp", "bound"}, set()),
}
# The counter events (change 35) and the comparisons of a counter spin
CTR_EVENTS = ("ctr_init", "ctr_add", "ctr_wait")
CTR_CMPS = ("sle", "slt", "ule", "ult")
SYNC_EVENTS = ("gsig", "gwait", "gclaim", "gtake", "gdirty")
# The sync events of a P0-6 witness KIR (change 23), and those only it has
WITNESS_EVENTS = ("gsig", "gclaim", "gtake", "gdirty", "unknown")
WITNESS_ONLY = ("gtake", "gdirty", "unknown")
P1_EVENTS = ("tmem", "tmem_wait", "named_bar")
NB_EVENTS = ("named_bar", "nb_open", "nb_rep")
NB_KINDS = ("lane", "cond", "loop", "operand", "dispatch")
# P1-2 "async store sources reuse ordered" events (kir.md, change 15)
P1_2_EVENTS = (
    "bulk_store",
    "bulk_commit",
    "bulk_wait",
    "smem_write",
    "tmap_write",
    "warp_sync",
)
# P1-3 "async-proxy shared-memory accesses ordered" events (kir.md, change 24); P1-3 also reads
# the P1-2 events (smem_write, bulk_store, warp_sync), which a KIR naming either spec may carry
P1_3_EVENTS = ("smem_read", "proxy_fence")
SMEM_EVENTS = P1_2_EVENTS + P1_3_EVENTS
BULK_KINDS = ("tensor", "tensor_reduce", "bulk", "bulk_reduce")
# The specs (references/specs.md), in report order: label -> (Lean `KV.SpecId`, title).
SPECS = {
    "P0-1": ("bounds", "global accesses in bounds"),
    "P0-2": ("tripCount", "role trip-count agreement"),
    "P0-3": ("coverage", "output coverage exactly once"),
    "P0-4": ("barrier", "mbarrier protocol"),
    "P0-5": ("maskElision", "mask-elision soundness"),
    "P0-6": ("namedBarriers", "named barriers convergent"),
    "P0-7": ("gwait", "global waits reached, co-residency"),
    "P1-1": ("tmemReuse", "TMEM reuse ordered"),
    "P1-2": ("storeReuse", "async store sources reuse ordered"),
    "P1-3": ("proxyFence", "async-proxy shared-memory accesses ordered"),
    "P2-1": ("reduceOrder", "reductions in a fixed order"),
    "P2-2": ("schedInvariant", "CLC schedule invariant writes"),
    "P2-3": ("nondetStore", "no nondeterministic stored values"),
}
P0_LABELS = ["P0-1", "P0-2", "P0-3", "P0-4", "P0-5"]
NB_LABELS = ["P0-6"]
# P0-7: decided after the P0 specs on a P0 KIR with sync tensors (change 18)
GLOBAL_LABELS = ["P0-7"]
P1_LABELS = ("P1-1", "P1-2", "P1-3")
# P2 (determinism, change 51): decided on a P0 KIR with `determinism` after its P0 specs
DET_LABELS = ["P2-1", "P2-2", "P2-3"]
TMEM_INSTS = ("ld", "st", "cp", "mma")
RECT_USES = ("data", "d", "a", "sf")
RECT_FIELDS = {"use", "write", "lane", "nlanes", "col", "ncols"}
TMEM_COLS = (32, 64, 128, 256, 512)
WRITE_EVENTS = ("gstore", "gatomic", "tma_store", "tma_reduce")
RED = re.compile(r"[a-z?]+(\.[a-z0-9]+)?")  # a reduction's `red` (kir.md, change 51)
TOP_FIELDS = {
    "kir_version",
    "kernel",
    "source",
    "ir",
    "grid",
    "params",
    "tensors",
    "barriers",
    "roles",
    "case",
}
TOP_OPTIONAL = {
    "target",
    "compiler",
    "tmem",
    "cluster",
    "nbar",
    "p1",
    "cta_threads",
    "determinism",
}
TOP_OPTIONAL |= {"representative"}  # change 18: the claims' representative schedule
TOP_OPTIONAL |= {"spins"}  # change 29: spins on shared memory translated as nothing
TOP_OPTIONAL |= {"counters"}  # change 35: shared-memory counter words
TOP_OPTIONAL |= {"notes"}  # change 27: findings of the frontend that block no verdict
TOP_OPTIONAL |= {"values"}  # change 52: a V KIR
CLUSTER_FIELDS = ("cta", "cta_mask")
TENSOR_FIELDS = {
    "name",
    "kind",
    "elem_bytes",
    "shape",
    "strides",
    "segments",
    "role",
    "metadata",
}
INPUT_REQUIRED = {"name", "params"}
INPUT_OPTIONAL = {"grid", "metadata", "flags", "shapes", "intended_writes", "capacity",
                  "sync_groups", "views"}  # fmt: skip


def is_int(x):
    return isinstance(x, int) and not isinstance(x, bool)


def tag(obj, key):
    """obj[key] if obj is an object and that value is a string, else None."""
    v = obj.get(key) if isinstance(obj, dict) else None
    return v if isinstance(v, str) else None


def fits(v, w):
    """Two's-complement literal for width w: signed or unsigned spelling."""
    return -(1 << (w - 1)) <= v < (1 << w)


def fits_signed(v, w):
    """Runtime value of an i1 (0/1) or signed iw kernel argument."""
    return v in (0, 1) if w == 1 else -(1 << (w - 1)) <= v < (1 << (w - 1))


def vfmt_width(f):
    """The width in bits of value format `f` (kir.md change 52), None if `f` is none."""
    if not isinstance(f, str):
        return None
    if f in VFMT_FLOATS:
        return VFMT_FLOATS[f]
    if f == "pred":
        return 1
    m = VFMT_INT.fullmatch(f)
    return int(m[2]) if m and int(m[2]) <= 64 else None


def signed_or_unsigned(f) -> bool:
    """`f` is a signed or unsigned integer format (s<w>, u<w>)."""
    m = VFMT_INT.fullmatch(f) if isinstance(f, str) else None
    return m is not None and m[1] in "su"


def cvt_rounding(fa, f) -> str:
    """The rounding mode a cvt from number format `fa` to number format `f` takes, as PTX's
    cvt takes its rounding modifier (kir.md change 52): "round" one it needs (the conversion may
    round: an integer to a float, a float to another float format but for the exact widenings
    CVT_EXACT, PTX requiring the modifier also on its exact conversions from and to tf32 and the
    8-, 6- and 4-bit formats), "integral" an integral rounding it needs (a float to an integer:
    .rni, .rzi, .rmi, .rpi), "same" an optional integral rounding (between equal float formats),
    "none" none (between integer formats, and the exact widenings)."""
    if signed_or_unsigned(f):
        return "none" if signed_or_unsigned(fa) else "integral"
    if signed_or_unsigned(fa):
        return "round"
    if fa == f:
        return "same"
    return "none" if (fa, f) in CVT_EXACT else "round"


class _Checker:
    def __init__(self, errors):
        self.errors = errors
        self.params = {}  # name -> (width, read-only)
        self.tensors = {}  # name -> tensor object
        self.barriers = set()
        self.work_fields = set()
        self.p1_events = 0  # tmem, tmem_wait and named_bar events seen
        self.tmem_events = 0  # tmem and tmem_wait events seen (P1-1)
        self.p1_2_events = 0  # P1-2 events seen
        self.bulk_groups = (
            0  # of them bulk_commit / bulk_wait (also in a P2 KIR: change 51)
        )
        self.p1_3_marks = []  # (path, what): P1-3 events and fields (change 24) seen
        self.p1_2_fields = []  # paths of arrives' `every` (changes 24, 39): P1-2 or P1-3
        self.p1_2_who = []  # paths of arrives' `who` (change 46): P1-2 or P1-3
        self.named_bars = 0  # named_bar events seen
        self.role_warps = None  # warps of the role being checked
        self.role_tpi = None  # threads_per_issue of the role being checked
        self.cluster_size = 1  # CTAs per cluster
        self.few_arrivals = []  # (path, arrivals, warps): arrives no P1 role may have
        self.nbar = False  # a P0-6 KIR (top-level "nbar")
        self.witness = False  # a P0-6 witness KIR ("nbar" {"witness": true}, change 23)
        self.role_index = None  # index of the role being checked
        self.handoffs = []  # (role index, put?, channel, path) of each handoff event
        self.claims = 0  # gclaim events seen
        self.ctr_uses = []  # (path, counter) of each counter event (change 35)
        self.values = False  # a V KIR (top-level "values" true, change 52)

    def err(self, path, msg):
        self.errors.append(f"{path}: {msg}")

    def keys(self, path, obj, required, optional=()):
        if not isinstance(obj, dict):
            self.err(path, f"expected an object, got {type(obj).__name__}")
            return False
        for k in sorted(set(required) - obj.keys()):
            self.err(path, f"missing field '{k}'")
        for k in sorted(obj.keys() - set(required) - set(optional)):
            self.err(path, f"unknown field '{k}'")
        return set(required) <= obj.keys()

    def string(self, path, x):
        if not isinstance(x, str):
            self.err(path, "expected a string")
            return False
        return True

    def place(self, path, p) -> None:
        """Change 25: a barrier array's `place`, its shared-memory symbol and the byte
        offset of its slot 0 (a multiple of 8, an mbarrier's alignment)."""
        if self.keys(path, p, {"sym", "off"}) and self.string(f"{path}.sym", p["sym"]):
            if not p["sym"]:
                self.err(f"{path}.sym", "must not be empty")
            if self.int_field(f"{path}.off", p["off"], lo=0) and p["off"] % 8:
                self.err(
                    f"{path}.off",
                    "must be a multiple of 8 (an mbarrier is 8-byte aligned)",
                )

    def places_disjoint(self, barriers) -> None:
        """Change 25: the arrays of one symbol with a const `num` cover disjoint bytes (an
        index that leaves its array names the slot of the one array holding its address)."""
        spans = []
        for i, b in enumerate(barriers):
            p, n = (
                (b.get("place"), b.get("num")) if isinstance(b, dict) else (None, None)
            )
            if not (
                isinstance(p, dict) and isinstance(n, dict) and n.get("e") == "const"
            ):
                continue
            if (
                isinstance(p.get("sym"), str)
                and is_int(p.get("off"))
                and is_int(n.get("v"))
            ):
                spans.append((p["sym"], p["off"], p["off"] + 8 * n["v"], i))
        spans.sort()
        for (s, _a, end, i), (s2, a2, _e2, j) in zip(spans, spans[1:]):
            if s == s2 and a2 < end:
                self.err(
                    f"$.barriers[{j}].place", f"overlaps the bytes of $.barriers[{i}]"
                )

    def int_field(self, path, x, lo=None):
        if not is_int(x):
            self.err(path, "expected an integer")
            return False
        if lo is not None and x < lo:
            self.err(path, f"must be >= {lo}")
            return False
        return True

    def bool_field(self, path, x):
        if not isinstance(x, bool):
            self.err(path, "expected a boolean")
            return False
        return True

    def addr_field(self, path, x):
        """An `addr` mark: a boolean, or "tma" (change 47: a TMA unit's address)."""
        if not isinstance(x, bool) and x != "tma":
            self.err(path, 'expected a boolean or "tma"')
            return False
        return True

    def list_field(self, path, x):
        if not isinstance(x, list):
            self.err(path, "expected a list")
            return False
        return True

    # ---------------------------------------------------------------- expressions

    def expr(self, path, e, scope, device=True):
        """Check a scalar Expr; return its width or None. `device`: True, a device-side
        Expr; False, a host-side one (params and constants); "cta", a barrier count (those
        and pid, nprog: one value per CTA, change 49)."""
        if not isinstance(e, dict) or tag(e, "e") not in EXPR_FIELDS:
            self.err(path, f"expected an Expr with 'e' in {sorted(EXPR_FIELDS)}")
            return None
        kind = e["e"]
        if not self.keys(path, e, {"e", "w"} | EXPR_FIELDS[kind], {"addr"}):
            return None
        w = e["w"]
        if w not in WIDTHS or isinstance(w, bool):
            self.err(path, f"'w' must be one of {WIDTHS}")
            return None
        if "addr" in e:
            self.addr_field(f"{path}.addr", e["addr"])
        if kind == "const":
            if self.int_field(f"{path}.v", e["v"]) and not fits(e["v"], w):
                self.err(f"{path}.v", f"{e['v']} does not fit in {w} bits")
        elif kind == "var":
            name = e["name"]
            if self.string(f"{path}.name", name):
                if name not in scope:
                    self.err(f"{path}.name", f"unbound variable '{name}'")
                elif scope[name][0] != w:
                    self.err(
                        path,
                        f"variable '{name}' has width {scope[name][0]}, used with w={w}",
                    )
        elif kind in ("pid", "nprog"):
            if not device:
                self.err(path, f"'{kind}' is not allowed in a host-side expression")
            if e["axis"] not in (0, 1, 2) or isinstance(e["axis"], bool):
                self.err(f"{path}.axis", "must be 0, 1 or 2")
        elif kind == "bin":
            if e["o"] not in BIN_OPS:
                self.err(f"{path}.o", f"unknown bin op {e['o']!r}")
            self._same_width(
                path,
                w,
                self.expr(f"{path}.a", e["a"], scope, device),
                self.expr(f"{path}.b", e["b"], scope, device),
            )
        elif kind == "cmp":
            if e["o"] not in CMP_OPS:
                self.err(f"{path}.o", f"unknown cmp op {e['o']!r}")
            if w != 1:
                self.err(path, "cmp result must have w=1")
            wa = self.expr(f"{path}.a", e["a"], scope, device)
            wb = self.expr(f"{path}.b", e["b"], scope, device)
            if wa is not None and wb is not None and wa != wb:
                self.err(path, f"cmp operand widths differ ({wa} vs {wb})")
        elif kind == "select":
            if self.expr(f"{path}.c", e["c"], scope, device) not in (1, None):
                self.err(f"{path}.c", "select condition must have w=1")
            self._same_width(
                path,
                w,
                self.expr(f"{path}.a", e["a"], scope, device),
                self.expr(f"{path}.b", e["b"], scope, device),
            )
        elif kind == "ext":
            self.bool_field(f"{path}.signed", e["signed"])
            wa = self.expr(f"{path}.a", e["a"], scope, device)
            if wa is not None and not wa < w:
                self.err(path, f"ext must widen (operand w={wa}, result w={w})")
        elif kind == "trunc":
            wa = self.expr(f"{path}.a", e["a"], scope, device)
            if wa is not None and not wa > w:
                self.err(path, f"trunc must narrow (operand w={wa}, result w={w})")
        elif kind == "load":
            self._check_load(path, e, scope, device)
        return w

    def expr_w(self, path, e, scope, widths=(32,)):
        """Check an Expr of one of `widths` bits."""
        if self.expr(path, e, scope) not in (*widths, None):
            self.err(path, f"must have w={' or '.join(map(str, widths))}")

    def _same_width(self, path, w, wa, wb):
        for side, wx in (("a", wa), ("b", wb)):
            if wx is not None and wx != w:
                self.err(path, f"operand {side} has w={wx}, node has w={w}")

    def _check_load(self, path: str, e: dict, scope: dict, device) -> None:
        if not device:
            self.err(path, "'load' is not allowed in a host-side expression")
        elif device == "cta":
            self.err(path, "'load' is not allowed in a barrier count (change 49)")
        t = self.tensors.get(e["tensor"]) if isinstance(e["tensor"], str) else None
        if t is None:
            self.err(f"{path}.tensor", f"unknown tensor {e['tensor']!r}")
        elif t.get("metadata") is not True:
            self.err(f"{path}.tensor", f"'{e['tensor']}' is not a metadata tensor")
        if self.list_field(f"{path}.index", e["index"]):
            if (
                t is not None
                and isinstance(t.get("shape"), list)
                and len(e["index"]) != len(t["shape"])
            ):
                self.err(
                    f"{path}.index",
                    f"rank {len(e['index'])} != tensor rank {len(t['shape'])}",
                )
            for i, x in enumerate(e["index"]):
                self.expr(f"{path}.index[{i}]", x, scope, device)

    def texpr(self, path, t, scope):
        """Check a TExpr; return (shape, w) or None."""
        if not isinstance(t, dict) or tag(t, "t") not in TEXPR_FIELDS:
            self.err(path, f"expected a TExpr with 't' in {sorted(TEXPR_FIELDS)}")
            return None
        kind = t["t"]
        if not self.keys(path, t, {"t", "shape", "w"} | TEXPR_FIELDS[kind], {"addr"}):
            return None
        shape, w = t["shape"], t["w"]
        if not (
            isinstance(shape, list)
            and shape
            and all(is_int(d) and d >= 1 for d in shape)
        ):
            self.err(f"{path}.shape", "expected a non-empty list of positive ints")
            return None
        if w not in WIDTHS or isinstance(w, bool):
            self.err(path, f"'w' must be one of {WIDTHS}")
            return None
        if "addr" in t:
            self.addr_field(f"{path}.addr", t["addr"])

        def sub(field):
            return self.texpr(f"{path}.{field}", t[field], scope)

        def expect(cond, msg):
            if not cond:
                self.err(path, msg)

        if kind == "range":
            if self.int_field(f"{path}.start", t["start"]) and self.int_field(
                f"{path}.end", t["end"]
            ):
                expect(
                    shape == [t["end"] - t["start"]],
                    f"range shape must be [{t['end'] - t['start']}]",
                )
        elif kind == "full":
            if self.int_field(f"{path}.v", t["v"]) and not fits(t["v"], w):
                self.err(f"{path}.v", f"{t['v']} does not fit in {w} bits")
        elif kind == "splat":
            wa = self.expr(f"{path}.a", t["a"], scope)
            expect(wa in (w, None), f"splat operand has w={wa}, node has w={w}")
        elif kind in ("ext", "trunc"):
            a = sub("a")
            if kind == "ext":
                self.bool_field(f"{path}.signed", t["signed"])
            if a is not None:
                expect(
                    a[0] == shape, f"operand a has shape {a[0]}, node has shape {shape}"
                )
                if kind == "ext":
                    expect(a[1] < w, f"ext must widen (operand w={a[1]}, result w={w})")
                else:
                    expect(
                        a[1] > w, f"trunc must narrow (operand w={a[1]}, result w={w})"
                    )
        elif kind in ("bcast", "expand"):
            a = sub("a")
            axis = t["axis"]
            if not self.int_field(f"{path}.axis", axis, 0) or a is None:
                return shape, w
            ash, aw = a
            expect(aw == w, f"{kind} operand has w={aw}, node has w={w}")
            if kind == "expand":
                expect(
                    axis <= len(ash) and shape == ash[:axis] + [1] + ash[axis:],
                    f"expand of {ash} at axis {axis} must have shape {ash[:axis] + [1] + ash[axis:]}",
                )
            else:
                ok = axis < len(ash) and ash[axis] == 1 and len(shape) == len(ash)
                ok = ok and all(
                    shape[i] == ash[i] for i in range(len(ash)) if i != axis
                )
                expect(
                    ok, f"bcast of {ash} along axis {axis} cannot give shape {shape}"
                )
        else:
            parts = {f: sub(f) for f in ("c", "a", "b") if f in t}
            for f, r in parts.items():
                if r is not None:
                    expect(
                        r[0] == shape,
                        f"operand {f} has shape {r[0]}, node has shape {shape}",
                    )
            if kind == "bin":
                expect(t["o"] in BIN_OPS, f"unknown bin op {t['o']!r}")
                for f in ("a", "b"):
                    expect(
                        parts[f] is None or parts[f][1] == w,
                        f"operand {f} width differs from node w={w}",
                    )
            elif kind == "cmp":
                expect(t["o"] in CMP_OPS, f"unknown cmp op {t['o']!r}")
                expect(w == 1, "cmp result must have w=1")
                if parts["a"] and parts["b"]:
                    expect(parts["a"][1] == parts["b"][1], "cmp operand widths differ")
            else:
                expect(
                    parts["c"] is None or parts["c"][1] == 1,
                    "select condition must have w=1",
                )
                for f in ("a", "b"):
                    expect(
                        parts[f] is None or parts[f][1] == w,
                        f"operand {f} width differs from node w={w}",
                    )
        return shape, w

    # ----------------------------------------------------------------- statements

    def block(self, path, stmts, scope):
        if not self.list_field(path, stmts):
            return
        scope = dict(scope)
        for i, s in enumerate(stmts):
            op = tag(s, "op")
            if op in VALUE_STMTS:  # change 52
                self.value_stmt(f"{path}[{i}]", op, s, scope)
            else:
                self.stmt(f"{path}[{i}]", s, scope)

    def bind(self, path, name, w, scope, readonly=False):
        if not self.string(path, name):
            return
        if ("v", name) in scope:  # a value variable (change 52: `vbind`)
            self.err(
                path,
                f"'{name}' is a value variable: an integer variable needs a name of its own",
            )
            return
        if name in scope:
            if scope[name][1]:
                self.err(
                    path, f"'{name}' is a param or for variable and cannot be assigned"
                )
            elif w is not None and scope[name][0] != w:
                self.err(
                    path,
                    f"assignment changes the width of '{name}' from {scope[name][0]} to {w}",
                )
            return
        if w is not None:
            scope[name] = (w, readonly)

    def stmt(self, path, s, scope):
        op = tag(s, "op")
        if op == "event":
            self.event(path, s, scope)
            return
        if op not in STMT_FIELDS:
            self.err(
                path,
                f"expected a statement with 'op' in {sorted(STMT_FIELDS) + ['event'] + list(VALUE_STMTS)}",
            )
            return
        if not self.keys(
            path, s, {"op"} | STMT_FIELDS[op], {"loc"} | STMT_OPTIONAL.get(op, set())
        ):
            return
        if "loc" in s:
            self.string(f"{path}.loc", s["loc"])
        if op == "let":
            if "lazy" in s and not isinstance(s["lazy"], bool):  # change 42
                self.err(f"{path}.lazy", "expected a boolean")
            w = self.expr(f"{path}.expr", s["expr"], scope)
            self.bind(f"{path}.var", s["var"], w, scope)
        elif op == "for":
            ws = [self.expr(f"{path}.{f}", s[f], scope) for f in ("lb", "ub", "step")]
            if None not in ws and len(set(ws)) != 1:
                self.err(path, f"lb/ub/step widths differ {ws}")
            inner = dict(scope)
            self.bind(f"{path}.var", s["var"], ws[0], inner, readonly=True)
            self.block(f"{path}.body", s["body"], inner)
        elif op == "while":
            self.cond(f"{path}.cond", s["cond"], scope)
            self.int_field(f"{path}.max_iters", s["max_iters"], 0)
            self.block(f"{path}.body", s["body"], scope)
        elif op == "if":
            self.cond(f"{path}.cond", s["cond"], scope)
            self.block(f"{path}.then", s["then"], scope)
            self.block(f"{path}.else", s["else"], scope)
        elif op in ("assert", "assume"):
            self.cond(f"{path}.cond", s["cond"], scope)
            self.string(f"{path}.msg", s["msg"])

    def cond(self, path, e, scope):
        if self.expr(path, e, scope) not in (1, None):
            self.err(path, "condition must have w=1")

    # --------------------------------------------------------------------- values

    def value_stmt(self, path, op, s, scope):
        """A value statement of a V KIR (kir.md change 52): `vlet`, `vload`, `vstore`, `vred` or
        `vshfl`, its operands checked before the variable it binds."""
        if not self.values:
            self.err(path, f"{op} outside a V KIR (top-level 'values' true, change 52)")
        required, optional = VALUE_STMTS[op]
        if not self.keys(path, s, {"op", "loc"} | required, optional):
            return
        self.string(f"{path}.loc", s["loc"])
        if op in ("vlet", "vshfl"):
            f = self.vexpr(f"{path}.v", s["v"], scope)
            if op == "vshfl":
                self.lanes(f"{path}.src", s["src"], scope, (32,))
                self.lane_mask(f"{path}.valid", s["valid"], scope)
            self.vbind(f"{path}.var", s["var"], f, scope)
        elif op == "vload":
            self.vload(path, s, scope)
        else:
            self.vwrite(path, op, s, scope)

    def vload(self, path, s, scope):
        """A vload: its memory, its element's format (a memory format of the tensor's elements),
        `other` of that format, then the variable it binds."""
        t = self.value_access(path, "vload", s, scope)
        f = s["fmt"] if vfmt_width(s["fmt"]) is not None else None
        if f is None:
            self.err(f"{path}.fmt", VFMT_EXPECTED)
        self.elem_fmt(f"{path}.fmt", f, t)
        if "other" in s:
            fo = self.vexpr(f"{path}.other", s["other"], scope)
            if f is not None and fo not in (f, None):
                self.err(f"{path}.other", f"has format {fo}, the load's is {f}")
        self.vbind(f"{path}.var", s["var"], f, scope)

    def vwrite(self, path, op, s, scope):
        """A vstore or vred: its memory and its value (of a memory format of the tensor's
        elements); a vred's reduction, a format whose reductions are defined, and its `var`."""
        t = self.value_access(path, op, s, scope)
        f = self.vexpr(f"{path}.v", s["v"], scope)
        self.elem_fmt(f"{path}.v", f, t)
        if op != "vred":
            return
        if s["o"] not in VREDS:
            self.err(f"{path}.o", f"must be one of {VREDS}")
        if f is not None and f not in VFMT_FLOATS and not signed_or_unsigned(f):
            self.err(
                f"{path}.v",
                f"a reduction's value is a float or a signed or unsigned integer (min and "
                f"max need its signedness), not {f}",
            )
        if "var" in s:
            self.vbind(f"{path}.var", s["var"], f, scope)

    def value_access(self, path, op, s, scope):
        """The memory of a vload, vstore or vred: `space` with `tensor` (global: a global data
        tensor, element offsets) or `sym` (shared: a symbol, byte offsets), and its `offsets`
        and `mask` per lane. Returns the global tensor, if any."""
        space = s["space"]
        if space not in VSPACES:
            self.err(f"{path}.space", f"must be one of {VSPACES}")
            return None
        key, other = ("tensor", "sym") if space == "global" else ("sym", "tensor")
        if other in s:
            self.err(
                f"{path}.{other}", f"a {space} access names a {key}, not a {other}"
            )
        self.lanes(f"{path}.offsets", s["offsets"], scope, (32, 64))
        self.lane_mask(f"{path}.mask", s["mask"], scope)
        if key not in s:
            self.err(path, f"missing field '{key}' (a {space} access)")
            return None
        if space == "shared":
            if self.string(f"{path}.sym", s["sym"]) and not s["sym"]:
                self.err(f"{path}.sym", "must not be empty")
            return None
        name = s["tensor"]
        t = self.tensors.get(name) if isinstance(name, str) else None
        if t is None or t.get("kind") != "global":
            self.err(f"{path}.tensor", f"{name!r} is not a global tensor")
            return None
        if "sync" in t:
            self.err(
                f"{path}.tensor",
                f"{name!r} is a sync tensor: only sync events access it (change 18)",
            )
        if op != "vload" and t.get("role") == "input":
            self.err(
                path,
                f"{op} writes '{name}', declared role 'input': declare it 'output' or 'workspace' (change 6)",
            )
        elif (
            op != "vload"
            and t.get("metadata") is True
            and t.get("metadata_written") is not True
        ):
            self.err(
                f"{path}.tensor",
                f"{name!r} is a metadata tensor: a write of it needs metadata_written (change 41)",
            )
        return t

    def elem_fmt(self, path, f, t):
        """The format `f` of the element a vload, vstore or vred accesses: whole bytes, those of
        the elements of global tensor `t`."""
        w = vfmt_width(f)
        if w is None:
            return
        if w % 8:
            self.err(
                path,
                f"format {f} ({w} bits) is no memory format: a value in memory is whole bytes",
            )
        elif t is not None and is_int(t.get("elem_bytes")) and 8 * t["elem_bytes"] != w:
            self.err(
                path,
                f"format {f} ({w} bits) is not that of the elements of '{t['name']}' "
                f"(elem_bytes {t['elem_bytes']})",
            )

    def lanes(self, path, t, scope, widths=None):
        """A TExpr of a value statement or VExpr: one value per lane of the role, shape [T] with
        T = 32 x its warps, of a width in `widths` (None: any)."""
        r = self.texpr(path, t, scope)
        if r is None:
            return
        if is_int(self.role_warps) and r[0] != [32 * self.role_warps]:
            self.err(
                path,
                f"shape {r[0]}: a value statement's TExpr has one value per lane of the role, "
                f"shape [{32 * self.role_warps}] (32 x its warps)",
            )
        if widths is not None and r[1] not in widths:
            self.err(path, f"must have w={' or '.join(map(str, widths))}")

    def lane_mask(self, path, m, scope):
        """A value statement's `mask` or `valid`: null (every lane) or a w=1 TExpr per lane."""
        if m is not None:
            self.lanes(path, m, scope, (1,))

    def vbind(self, path, name, f, scope):
        """Bind value variable `name` of format `f` as a `let` binds an integer one: it creates
        the variable or assigns a visible one of the same format; no integer variable or param
        visible there has its name."""
        if not self.string(path, name):
            return
        if name in scope:
            self.err(
                path,
                f"'{name}' is an integer variable or param: a value variable needs a name of its own",
            )
            return
        old = scope.get(("v", name))
        if old is None:
            if f is not None:
                scope[("v", name)] = f
        elif f is not None and old != f:
            self.err(
                path,
                f"assignment changes the format of value variable '{name}' from {old} to {f}",
            )

    def vexpr(self, path, x, scope):
        """Check a VExpr (kir.md change 52); return its format or None."""
        if not isinstance(x, dict) or tag(x, "x") not in VEXPR_FIELDS:
            self.err(path, f"expected a VExpr with 'x' in {sorted(VEXPR_FIELDS)}")
            return None
        kind = x["x"]
        required, optional = VEXPR_FIELDS[kind]
        if not self.keys(path, x, {"x", "fmt"} | required, optional):
            return None
        if vfmt_width(x["fmt"]) is None:
            self.err(f"{path}.fmt", VFMT_EXPECTED)
            return None
        check = {"var": self.vvar, "op": self.vinst, "iop": self.vinst, "cvt": self.vcvt,
                 "cmp": self.vcmp, "sel": self.vsel, "bits": self.vslice,
                 "extract": self.vslice, "pack": self.vpack}  # fmt: skip
        check.get(kind, self.vleaf)(path, kind, x, scope)
        return x["fmt"]

    def vleaf(self, path, kind, x, scope):
        """A VExpr `const` (bits that fit in its width), `int` (a TExpr per lane) or `undef`."""
        w = vfmt_width(x["fmt"])
        if kind == "int":
            self.lanes(f"{path}.t", x["t"], scope)
        elif kind == "const" and self.int_field(f"{path}.bits", x["bits"], 0):
            if x["bits"] >> w:
                self.err(f"{path}.bits", f"{x['bits']} does not fit in {w} bits")

    def vvar(self, path, kind, x, scope):
        """A VExpr `var`: a value variable visible here, of the node's format."""
        name, f = x["name"], x["fmt"]
        if not self.string(f"{path}.name", name):
            return
        old = scope.get(("v", name))
        if old is None:
            why = " (an integer variable: a VExpr reads an integer as `int`)"
            self.err(
                f"{path}.name",
                f"unbound value variable '{name}'{why if name in scope else ''}",
            )
        elif old != f:
            self.err(path, f"value variable '{name}' has format {old}, used as {f}")

    def vslice(self, path, kind, x, scope):
        """A VExpr `bits` (its operand's bits: the same width) or `extract` (bits inside its
        operand)."""
        f, w = x["fmt"], vfmt_width(x["fmt"])
        wa = vfmt_width(self.vexpr(f"{path}.a", x["a"], scope))
        if kind == "bits":
            if wa not in (w, None):
                self.err(
                    path,
                    f"bits reads the {wa} bits of its operand as {f}: the same width",
                )
        elif (
            self.int_field(f"{path}.lo", x["lo"], 0)
            and wa is not None
            and x["lo"] + w > wa
        ):
            self.err(
                path,
                f"bits [{x['lo']}, {x['lo'] + w}) are not inside the {wa} bits of its operand",
            )

    def vpack(self, path, kind, x, scope):
        """A VExpr `pack`: a non-empty list of parts whose widths sum to its own."""
        f, w, parts = x["fmt"], vfmt_width(x["fmt"]), x["parts"]
        if not (isinstance(parts, list) and parts):
            self.err(f"{path}.parts", "expected a non-empty list of VExprs")
            return
        ws = [
            vfmt_width(self.vexpr(f"{path}.parts[{i}]", p, scope))
            for i, p in enumerate(parts)
        ]
        if None not in ws and sum(ws) != w:
            self.err(path, f"the parts have {sum(ws)} bits, the {f} {w}")

    def vinst(self, path, kind, x, scope):
        """A VExpr `op` (a floating-point instruction) or `iop` (an integer one): its operation,
        operand count and operands of its format, and an op's modifiers."""
        f, table, o = x["fmt"], VOPS if kind == "op" else IOPS, tag(x, "o")
        if o not in table:
            self.err(f"{path}.o", f"unknown {kind} {x['o']!r}")
        if kind == "op" and f not in VFMT_FLOATS:
            self.err(path, f"an op computes a floating-point format, not {f}")
        if kind == "iop" and not (
            VFMT_INT.fullmatch(f) or (f == "pred" and o in PRED_IOPS)
        ):
            self.err(
                path,
                f"an iop computes an integer format (b, s or u; pred for {', '.join(PRED_IOPS)}), not {f}",
            )
        if kind == "op":
            self.op_mods(path, x)
        args = x["args"]
        if not self.list_field(f"{path}.args", args):
            return
        if o in table and len(args) != table[o]:
            self.err(
                f"{path}.args", f"{o} takes {table[o]} operand(s), got {len(args)}"
            )
        for i, a in enumerate(args):
            fa = self.vexpr(f"{path}.args[{i}]", a, scope)
            if fa not in (f, None):
                self.err(
                    f"{path}.args[{i}]", f"operand of format {fa}, the {kind}'s is {f}"
                )

    def op_mods(self, path, x):
        """An op's `rnd` (op_rnd), `ftz`, `sat` (add, sub, mul and fma only, as PTX's .sat) and
        `contract` (a mul, add or sub without a rounding modifier, which ptxas may fuse into an
        fma)."""
        o = tag(x, "o")
        self.op_rnd(path, o, x)
        for k in ("ftz", "sat", "contract"):
            if k in x:
                self.bool_field(f"{path}.{k}", x[k])
        if x.get("sat") is True and o in VOPS and o not in OP_SAT:
            self.err(
                f"{path}.sat", f"{o} takes no sat (PTX: .sat on add, sub, mul, fma)"
            )
        if x.get("contract") is True and (o not in OP_RND_OPTIONAL or "rnd" in x):
            self.err(
                f"{path}.contract",
                "only on an add, sub or mul without a rounding modifier",
            )

    def op_rnd(self, path, o, x):
        """An op's `rnd` as PTX's rounding modifiers: required on fma, div, sqrt and rcp (no
        default), optional on add, sub and mul (default rn), absent on the others; PTX has
        .rna on cvt only."""
        if "rnd" in x and x["rnd"] not in RNDS:
            self.err(f"{path}.rnd", f"must be one of {RNDS}")
        elif x.get("rnd") == "rna":
            self.err(
                f"{path}.rnd",
                "an op rounds rn, rz, rm or rp (PTX has .rna on cvt only)",
            )
        if o in OP_RND_REQUIRED and "rnd" not in x:
            self.err(path, f"{o} needs a rounding mode (PTX: no default for {o})")
        elif o in VOPS and o not in OP_RND_REQUIRED + OP_RND_OPTIONAL and "rnd" in x:
            self.err(f"{path}.rnd", f"{o} takes no rounding mode")

    def vsel(self, path, kind, x, scope):
        """A VExpr `sel`: a pred condition, arms of the node's format."""
        fc = self.vexpr(f"{path}.c", x["c"], scope)
        if fc not in ("pred", None):
            self.err(f"{path}.c", f"a sel's condition is a pred, not {fc}")
        for k in ("a", "b"):
            fk = self.vexpr(f"{path}.{k}", x[k], scope)
            if fk not in (x["fmt"], None):
                self.err(f"{path}.{k}", f"arm of format {fk}, the sel's is {x['fmt']}")

    def vcvt(self, path, kind, x, scope):
        """A VExpr `cvt`: a number converted to a number (no b<w> or pred on either side), its
        `rnd` (cvt_rnd), optional `sat` and `relu`."""
        fa = self.vexpr(f"{path}.a", x["a"], scope)
        if "rnd" in x and x["rnd"] not in RNDS:
            self.err(f"{path}.rnd", f"must be one of {RNDS}")
        if "sat" in x and x["sat"] not in CVT_SATS:
            self.err(f"{path}.sat", 'must be "sat" or "satfinite"')
        if "relu" in x:
            self.bool_field(f"{path}.relu", x["relu"])
        numbers = fa is not None
        for g in (x["fmt"], fa):
            if g == "pred" or (
                isinstance(g, str) and g[0] == "b" and VFMT_INT.fullmatch(g)
            ):
                numbers = False
                self.err(
                    path,
                    f"a cvt converts numbers (floats, signed and unsigned integers), not {g}",
                )
        if numbers:
            self.cvt_rnd(path, fa, x["fmt"], x.get("rnd"))

    def cvt_rnd(self, path, fa, f, rnd):
        """A cvt's `rnd` where PTX requires, allows or forbids its rounding modifier
        (cvt_rounding); an integral rounding is rn, rz, rm or rp (PTX .rni, .rzi, .rmi, .rpi)."""
        need = cvt_rounding(fa, f)
        if rnd is None and need in ("round", "integral"):
            self.err(
                path,
                f"a cvt from {fa} to {f} needs a rounding mode (PTX requires the modifier)",
            )
        elif rnd is not None and need == "none":
            self.err(
                f"{path}.rnd",
                f"a cvt from {fa} to {f} does not round: no rounding mode",
            )
        elif rnd == "rna" and need in ("integral", "same"):
            self.err(
                f"{path}.rnd",
                f"a cvt from {fa} to {f} rounds to an integral value: rn, rz, rm or rp "
                "(PTX .rni, .rzi, .rmi, .rpi)",
            )

    def vcmp(self, path, kind, x, scope):
        """A VExpr `cmp`: a pred from operands of one floating-point format, two of them but
        for num and nan."""
        if x["fmt"] != "pred":
            self.err(path, f"a cmp gives a pred, not {x['fmt']}")
        if x["o"] not in FCMPS:
            self.err(f"{path}.o", f"unknown cmp {x['o']!r}")
        fa = self.vexpr(f"{path}.a", x["a"], scope)
        if fa is not None and fa not in VFMT_FLOATS:
            self.err(f"{path}.a", f"a cmp compares floating-point values, not {fa}")
        if "b" in x:
            fb = self.vexpr(f"{path}.b", x["b"], scope)
            if fa is not None and fb not in (fa, None):
                self.err(f"{path}.b", f"operand of format {fb}, the other's is {fa}")
        elif x["o"] not in ("num", "nan"):
            self.err(
                path,
                f"a cmp {x['o']!r} has two operands (num and nan alone may test one)",
            )

    def _check_tma_coords(self, path: str, s: dict, scope: dict) -> None:
        t = self.tensors.get(s["desc"]) if isinstance(s["desc"], str) else None
        if t is None or t.get("kind") != "desc":
            self.err(f"{path}.desc", f"{s['desc']!r} is not a desc tensor")
        if self.list_field(f"{path}.coords", s["coords"]):
            if s["ev"] == "tma_gather4":
                shape = t.get("shape") if t is not None else None
                box = t.get("box") if t is not None else None
                if (len(s["coords"]) != 5 or not isinstance(shape, list) or len(shape) != 2
                        or not isinstance(box, list) or len(box) != 2 or box[0] != 1):  # fmt: skip
                    self.err(
                        f"{path}.coords",
                        "gather4 needs four row coordinates, one column, and a rank-2 one-row descriptor box",
                    )
            elif (
                t is not None
                and isinstance(t.get("shape"), list)
                and len(s["coords"]) != len(t["shape"])
            ):
                self.err(
                    f"{path}.coords",
                    f"rank {len(s['coords'])} != tensor rank {len(t['shape'])}",
                )
            for i, c in enumerate(s["coords"]):
                self.expr(f"{path}.coords[{i}]", c, scope)

    def event(self, path, s, scope):
        ev = tag(s, "ev")
        if ev not in EVENT_FIELDS:
            self.err(path, f"expected 'ev' in {sorted(EVENT_FIELDS)}")
            return
        required, optional = EVENT_FIELDS[ev]
        if not self.keys(path, s, {"op", "ev", "loc"} | required, optional):
            return
        self.string(f"{path}.loc", s["loc"])
        if "bar" in s and not (isinstance(s["bar"], str) and s["bar"] in self.barriers):
            self.err(f"{path}.bar", f"unknown barrier {s['bar']!r}")
        if ev in SMEM_EVENTS:
            (self.p1_2_event if ev in P1_2_EVENTS else self.p1_3_event)(
                path, ev, s, scope
            )
            return
        for f in ("idx", "count", "bytes", "parity"):
            if f in s:
                self.expr(f"{path}.{f}", s[f], scope)
        if ev == "wait_reach":
            for f in ("lo", "hi"):
                self.expr_w(f"{path}.{f}", s[f], scope)
        self._check_cluster_fields(path, ev, s, scope)
        if ev == "arrive":
            self._arrive_fields(path, s, scope)
        if ev == "inval" and "joined" in s:  # (change 44)
            self.bool_field(f"{path}.joined", s["joined"])
        self._check_det_fields(path, s, scope)
        if ev in WRITE_EVENTS:
            name = s.get("desc", s.get("tensor"))
            t = self.tensors.get(name) if isinstance(name, str) else None
            if t is not None and t.get("role") == "input":
                self.err(
                    path,
                    f"{ev} writes '{name}', declared role 'input': declare it 'output' (P0-3 checks it) or 'workspace'",
                )
        if ev in CTR_EVENTS:
            self.ctr_event(path, ev, s, scope)
        elif self._witness_routed(ev):
            self.witness_event(path, ev, s, scope)
        elif self.nbar or ev in ("nb_open", "nb_rep"):
            self.nb_event(path, ev, s, scope)
        elif ev in ("tma_load", "tma_gather4", "tma_store", "tma_reduce"):
            self._check_tma_coords(path, s, scope)
        elif ev in ("gload", "gstore", "gatomic"):
            t = self.tensors.get(s["tensor"]) if isinstance(s["tensor"], str) else None
            if t is None or t.get("kind") != "global":
                self.err(f"{path}.tensor", f"{s['tensor']!r} is not a global tensor")
            elif (
                ev != "gload"
                and t.get("metadata") is True
                and t.get("metadata_written") is not True
            ):
                self.err(
                    f"{path}.tensor",
                    f"{s['tensor']!r} is a metadata tensor: a write of it needs "
                    "metadata_written (change 41)",
                )
            elif "sync" in t and not (
                ev == "gload" and t.get("metadata_written") is True
            ):
                self.err(
                    f"{path}.tensor",
                    f"{s['tensor']!r} is a sync tensor: only sync events access it "
                    "(and gload, on a metadata_written one: change 41)",
                )
            part = s.get("part")
            eb = t.get("elem_bytes") if t is not None else None
            if part is not None and (
                ev != "gstore"
                or not isinstance(part, int)
                or isinstance(part, bool)
                or not isinstance(eb, int)
                or not 1 <= part < eb
                or eb % part
            ):
                self.err(
                    f"{path}.part",
                    "part (change 48) must be a gstore's byte count that is less than "
                    "and divides its tensor's elem_bytes",
                )
            off = self.texpr(f"{path}.offsets", s["offsets"], scope)
            if s["mask"] is not None:
                m = self.texpr(f"{path}.mask", s["mask"], scope)
                if m is not None and m[1] != 1:
                    self.err(f"{path}.mask", "mask must have w=1")
                if m is not None and off is not None and m[0] != off[0]:
                    self.err(
                        f"{path}.mask", f"mask shape {m[0]} != offsets shape {off[0]}"
                    )
        elif ev in P1_EVENTS:
            self.p1_event(path, ev, s, scope)
        elif ev in ("handoff_put", "handoff_get"):
            self.handoff_event(path, ev, s, scope)
        elif ev in SYNC_EVENTS:
            self.sync_event(path, ev, s, scope)
        elif ev in ("rput", "rget"):
            self.string(f"{path}.chan", s["chan"])
            self.expr_w(f"{path}.ord", s["ord"], scope, (32, 64))
            self.int_field(f"{path}.field", s["field"], 0)
            if ev == "rput":
                self.expr(f"{path}.value", s["value"], scope)
            elif s["w"] not in (1, 32, 64):
                self.err(f"{path}.w", "must be 1, 32 or 64")
            else:
                self.bind(f"{path}.var", s["var"], s["w"], scope)
        elif ev == "work":
            if isinstance(s["fields"], dict) and s["fields"]:
                for k, v in s["fields"].items():
                    self.expr(f"{path}.fields.{k}", v, scope)
                    self.work_fields.add(k)
            else:
                self.err(f"{path}.fields", "expected a non-empty object of Exprs")

    def _arrive_fields(self, path: str, s: dict, scope: dict) -> None:
        """An arrive's optional `n`, `per_warp`, `every` (P1-2 and P1-3, changes 24, 39) and
        `who` (P1-2 and P1-3, change 46: {warp, lane} w=32 Exprs, the one thread issuing it; not
        with `per_warp`); in a role of
        several warps, an arrive whose arrivals per issue are fewer than the role's warps
        (few_arrivals)."""
        if "n" in s:
            self.int_field(f"{path}.n", s["n"], 1)
        if "per_warp" in s:
            self.bool_field(f"{path}.per_warp", s["per_warp"])
        if "every" in s:
            self.bool_field(f"{path}.every", s["every"])
            self.p1_2_fields.append(f"{path}.every")
        if "who" in s:
            self._arrive_who(f"{path}.who", s, scope)
        if is_int(self.role_warps) and self.role_warps > 1:
            n, per = s.get("n", 1), s.get("per_warp", False)
            mult = self.role_warps if per is True else self.role_tpi
            if is_int(n) and is_int(mult) and n * mult < self.role_warps:
                self.few_arrivals.append((path, n * mult, self.role_warps))

    def _arrive_who(self, path: str, s: dict, scope: dict) -> None:
        """An arrive's `who` (change 46)."""
        w = s["who"]
        self.p1_2_who.append(path)
        if not isinstance(w, dict) or set(w) != {"warp", "lane"}:
            self.err(
                path, "expected an object with exactly 'warp' and 'lane' (w=32 Exprs)"
            )
            return
        for k in ("warp", "lane"):
            wd = self.expr(f"{path}.{k}", w[k], scope)
            if wd is not None and wd != 32:
                self.err(f"{path}.{k}", f"expected a w=32 Expr, got w={wd}")
        if s.get("per_warp") is True:
            self.err(
                path, "an arrive with 'who' (one issuing thread) cannot be 'per_warp'"
            )

    def handoff_event(self, path, ev, s, scope):
        """handoff_put / handoff_get (kir.md, change 17; `index`, a ring's element: change
        23)."""
        if self.string(f"{path}.chan", s["chan"]):
            self.handoffs.append(
                (self.role_index, ev == "handoff_put", s["chan"], path)
            )
        if "index" in s:
            self.expr_w(f"{path}.index", s["index"], scope)
        if ev == "handoff_get":
            self.bind(f"{path}.var", s["var"], 32, scope)
            return
        self.expr_w(f"{path}.value", s["value"], scope)
        # an asynchronous put (change 36): all three or none (`cta`, `bar` and `idx` are
        # checked as every event's)
        if len([k for k in ("cta", "bar", "idx") if k in s]) not in (0, 3):
            self.err(path, "an asynchronous handoff_put needs `cta`, `bar` and `idx`")

    def check_handoffs(self, roles):
        """The putters of a channel: one role or parts of one (a role "group"); a putter
        for every read (a putter may read channels: change 28)."""

        def group(ri):
            r = roles[ri] if isinstance(roles[ri], dict) else {}
            return r.get("group") or r.get("name")

        putters = {}
        for ri, put, chan, path in self.handoffs:
            if put and group(putters.setdefault(chan, ri)) != group(ri):
                self.err(path, f"handoff channel '{chan}' is put by two roles")
        for _ri, put, chan, path in self.handoffs:
            if not put and chan not in putters:
                self.err(path, f"handoff channel '{chan}' is put by no role")

    def _witness_routed(self, ev) -> bool:
        """`ev` is checked as a witness KIR's event (witness_event): one only a witness KIR
        has, or a sync event of a witness KIR."""
        return ev in WITNESS_ONLY or (self.witness and ev in WITNESS_EVENTS)

    def witness_event(self, path, ev, s, scope):
        """A sync event of a P0-6 witness KIR, `unknown` included; `gtake`, `gdirty` and
        `unknown` outside one are errors (change 23)."""
        if not self.witness:
            self.err(path, f"{ev} outside a P0-6 witness KIR (change 23)")
        elif ev == "gtake":
            self.take_event(path, s, scope)
        elif ev != "unknown":
            self.sync_event(path, ev, s, scope)
        else:
            self.string(f"{path}.why", s["why"])
            if s["w"] not in WIDTHS or isinstance(s["w"], bool):
                self.err(f"{path}.w", f"must be one of {WIDTHS}")
            else:
                self.bind(f"{path}.var", s["var"], s["w"], scope)

    def take_event(self, path, s, scope):
        """A witness KIR's `gtake` (change 23): a word of a sync tensor (sync_word), bound at
        its width, its test a w=1 condition that reads the value as `var`, which the take
        then binds."""
        width = self.sync_word(path, s, scope)
        if s["w"] != width:
            self.err(f"{path}.w", f"must be the sync word's width {width}")
        if self.string(f"{path}.var", s["var"]) and s["w"] in WIDTHS:
            self.cond(
                f"{path}.accept", s["accept"], {**scope, s["var"]: (s["w"], False)}
            )
        self.bind(f"{path}.var", s["var"], s["w"], scope)

    def sync_word(self, path, s, scope):
        """The width of the sync word a sync event names (`tensor` a sync tensor, `index` a
        w=32 or w=64 Expr), None if it names none."""
        t = self.tensors.get(s["tensor"]) if isinstance(s["tensor"], str) else None
        width = (
            t["sync"].get("width")
            if t is not None and isinstance(t.get("sync"), dict)
            else None
        )
        if width is None:
            self.err(f"{path}.tensor", f"{s['tensor']!r} is not a sync tensor")
        if self.expr(f"{path}.index", s["index"], scope) not in (32, 64, None):
            self.err(f"{path}.index", "a sync word index must have w=32 or w=64")
        return width

    def sync_event(self, path, ev, s, scope):
        """gsig / gwait / gclaim (kir.md, change 18), gdirty (change 23; gtake: take_event)."""
        width = self.sync_word(path, s, scope)
        if ev in ("gsig", "gclaim") and self.expr(
            f"{path}.value", s["value"], scope
        ) not in (width, None):
            self.err(f"{path}.value", f"must have the sync word's width {width}")
        if ev == "gsig" and "data_lo" in s:
            self.bool_field(f"{path}.data_lo", s["data_lo"])
            if width != 64:
                self.err(f"{path}.data_lo", "only on a 64-bit sync word")
        if ev == "gwait":
            if width not in (64, None):
                self.err(f"{path}.tensor", "a wait needs a 64-bit (tagged) sync word")
            if self.expr(f"{path}.target", s["target"], scope) not in (32, None):
                self.err(f"{path}.target", "a tag has w=32")
            if "timeout" in s:
                self.bool_field(f"{path}.timeout", s["timeout"])
            if ("var" in s) != ("w" in s):
                self.err(path, "a wait binds 'var' and 'w' together")
            elif "var" in s:
                if s["w"] != 32:
                    self.err(f"{path}.w", "a tagged word's value half has w=32")
                self.bind(f"{path}.var", s["var"], s["w"], scope)
        if ev == "gclaim":
            self.claims += 1
            if s["w"] != width:
                self.err(f"{path}.w", f"must be the sync word's width {width}")
            self.bind(f"{path}.var", s["var"], s["w"], scope)

    def _check_det_fields(self, path: str, s: dict, scope: dict) -> None:
        """`red`, `nondet`, `nondet_maybe` and `issuer` of a write event (kir.md, change 51)."""
        if "issuer" in s:
            self.expr_w(f"{path}.issuer", s["issuer"], scope)
        if "red" in s and not (isinstance(s["red"], str) and RED.fullmatch(s["red"])):
            self.err(f"{path}.red", "must be '<op>' or '<op>.<type>', e.g. 'add.f32'")
        if "nondet" in s and not (isinstance(s["nondet"], str) and s["nondet"]):
            self.err(f"{path}.nondet", "must be a non-empty string")
        if "nondet_maybe" in s:
            self.bool_field(f"{path}.nondet_maybe", s["nondet_maybe"])
            if "nondet" not in s:
                self.err(f"{path}.nondet_maybe", "without nondet")

    def _check_cluster_fields(self, path: str, ev: str, s: dict, scope: dict) -> None:
        """`cta` / `cta_mask` (w=32 Exprs) and tma_load's `leader` (kir.md, change 11)."""
        named = [f for f in CLUSTER_FIELDS if f in s] + (
            ["complete_tx"] if ev == "complete_tx" else []
        )
        if named and self.cluster_size <= 1:
            self.err(path, f"{', '.join(named)} without a cluster of more than one CTA")
        for f in CLUSTER_FIELDS:
            if f in s:
                self.expr_w(f"{path}.{f}", s[f], scope)
        if "leader" in s:
            self.bool_field(f"{path}.leader", s["leader"])
            if s["leader"] is True and self.cluster_size % 2:
                self.err(f"{path}.leader", "a pair leader needs an even cluster size")

    def _check_tmem_rects(self, path: str, rects: list, scope: dict) -> list:
        uses = []
        for i, r in enumerate(rects):
            rp = f"{path}.rects[{i}]"
            if not self.keys(rp, r, RECT_FIELDS):
                continue
            if r["use"] not in RECT_USES:
                self.err(f"{rp}.use", f"must be one of {RECT_USES}")
            self.bool_field(f"{rp}.write", r["write"])
            for f in ("lane", "col"):
                self.expr_w(f"{rp}.{f}", r[f], scope)
            if r["nlanes"] not in (16, 32, 64, 128) or isinstance(r["nlanes"], bool):
                self.err(f"{rp}.nlanes", "must be 16, 32, 64 or 128")
            if not (is_int(r["ncols"]) and 1 <= r["ncols"] <= 512):
                self.err(f"{rp}.ncols", "must be an integer in [1, 512]")
            uses.append((r["use"], r["write"]))
        return uses

    def nb_event(self, path, ev, s, scope):
        """The events of a P0-6 KIR (kir.md, change 14)."""
        if not self.nbar:
            self.err(path, f"{ev} outside a P0-6 KIR (top-level 'nbar')")
            return
        if ev not in NB_EVENTS:
            self.err(path, f"{ev} in a P0-6 KIR (only {', '.join(NB_EVENTS)})")
            return
        if ev == "named_bar":
            self.named_bar(path, s, scope)
            return
        self.string(f"{path}.why", s["why"])
        if ev == "nb_rep":
            self.bool_field(f"{path}.begin", s["begin"])
            if "key" in s:
                self.string(f"{path}.key", s["key"])
            return
        if s["kind"] not in NB_KINDS:
            self.err(f"{path}.kind", f"must be one of {NB_KINDS}")
        self.bool_field(f"{path}.certain", s["certain"])
        self.bool_field(f"{path}.sync", s["sync"])
        for f in ("id", "count"):
            e = s[f]
            if e is not None and not (isinstance(e, dict) and e.get("e") == "const"):
                self.err(f"{path}.{f}", "must be null or a const Expr")
            elif e is not None:
                self.expr(f"{path}.{f}", e, scope)

    def named_bar(self, path, s, scope):
        """A named_bar event (P1 KIR, P0-6 KIR); `all` only in a P0-6 KIR."""
        self.bool_field(f"{path}.sync", s["sync"])
        if "all" in s and not self.nbar:
            self.err(f"{path}.all", "only in a P0-6 KIR (top-level 'nbar')")
        elif "all" in s:
            self.bool_field(f"{path}.all", s["all"])
            if s["all"] is True and s["sync"] is not True:
                self.err(
                    f"{path}.all", "an arrive (sync false) always names a thread count"
                )
        for f in ("id", "count"):
            e = s[f]
            if not (isinstance(e, dict) and e.get("e") == "const"):
                self.err(
                    f"{path}.{f}", "named barrier id and count must be const Exprs"
                )
            else:
                self.expr(f"{path}.{f}", e, scope)
        c = s["count"]
        if isinstance(c, dict) and is_int(c.get("v")) and (c["v"] <= 0 or c["v"] % 32):
            self.err(
                f"{path}.count", "named barrier count must be a positive multiple of 32"
            )

    def nb_nesting(self, path, stmts):
        """The nb_rep events of a statement list nest, each region inside one list."""
        depth = 0
        for i, st in enumerate(stmts if isinstance(stmts, list) else []):
            if not isinstance(st, dict):
                continue
            if st.get("op") == "event" and st.get("ev") == "nb_rep":
                depth += 1 if st.get("begin") is True else -1
                if depth < 0:
                    self.err(f"{path}[{i}]", "nb_rep end without a begin")
                    depth = 0
            for key in ("body", "then", "else"):
                if key in st:
                    self.nb_nesting(f"{path}[{i}].{key}", st[key])
        if depth:
            self.err(path, f"{depth} nb_rep begin(s) without an end")

    def _who(self, path: str, s: dict, scope: dict) -> None:
        """The issuing thread of a P1-2 event: w=32 `warp`, optional w=32 `lane`."""
        for f in ("warp", "lane"):
            if f in s:
                self.expr_w(f"{path}.{f}", s[f], scope)

    def p1_2_event(self, path, ev, s, scope):
        """bulk_store / bulk_commit / bulk_wait / smem_write / tmap_write (kir.md, change 15),
        warp_sync."""
        self.p1_2_events += 1
        self.bulk_groups += ev in ("bulk_commit", "bulk_wait")
        if ev == "bulk_wait":
            self.int_field(f"{path}.n", s["n"], 0)
            self.bool_field(f"{path}.read", s["read"])
            return
        if ev in ("bulk_commit", "warp_sync"):
            return
        self._who(path, s, scope)
        if ev == "tmap_write":
            self.string(f"{path}.base", s["base"])
            self.expr_w(f"{path}.addr", s["addr"], scope, (32, 64))
            return
        self.string(f"{path}.sym", s["sym"])
        self.int_field(f"{path}.bytes", s["bytes"], 1)
        if ev == "bulk_store":
            if s["kind"] not in BULK_KINDS:
                self.err(f"{path}.kind", f"must be one of {BULK_KINDS}")
            self.expr_w(f"{path}.src", s["src"], scope, (32, 64))
            t = s.get("tmap")
            if t is not None and self.keys(f"{path}.tmap", t, {"base", "addr"}):
                self.string(f"{path}.tmap.base", t["base"])
                self.expr_w(f"{path}.tmap.addr", t["addr"], scope, (32, 64))
            self.misses(path, s)
            return
        self._check_cluster_fields(path, ev, s, scope)
        self._landing_fields(path, s, scope)
        if "sync" in s:
            self.bool_field(f"{path}.sync", s["sync"])
            if s["sync"] is True and "lane" in s:
                self.err(f"{path}.lane", "a warp-collective write (sync) has no lane")
        off = self.texpr(f"{path}.offsets", s["offsets"], scope)
        if off is not None and off[1] not in (32, 64):
            self.err(f"{path}.offsets", "byte offsets must have w=32 or 64")
        if s["mask"] is not None:
            self.err(f"{path}.mask", "must be null (Layer 2 reads no smem_write mask)")

    def _landing_fields(self, path: str, s: dict, scope: dict) -> None:
        """An smem_write's optional `async`, `proxy` (change 24: "async", an async-proxy
        landing) and mbarrier slot (`bar` and `idx`, optional `leader`)."""
        if "async" in s:
            self.bool_field(f"{path}.async", s["async"])
        if "proxy" in s:
            self.p1_3_marks.append((f"{path}.proxy", "an smem_write's proxy"))
            if s["proxy"] != "async" or s.get("async") is not True:
                self.err(f"{path}.proxy", 'must be "async", on an async landing')
        if "misses" in s:  # an async-proxy landing's (change 24), as a bulk_store's
            self.p1_3_marks.append((f"{path}.misses", "an smem_write's misses"))
            if "proxy" not in s:
                self.err(f"{path}.misses", "only on an async-proxy landing (proxy)")
            self.misses(path, s)
        if "bar" not in s and "idx" not in s and "leader" not in s:
            return
        # the mbarrier slot of a landing, in the issuing CTA or its pair leader's, or with
        # `cta` in that CTA (an async-proxy landing of a multicast, change 24)
        if (
            not ("bar" in s and "idx" in s)
            or s.get("async") is not True
            or ("cta" in s and ("proxy" not in s or "leader" in s))
        ):
            self.err(
                path,
                "bar and idx name the mbarrier of an async landing in the issuing CTA or "
                "(leader) its pair leader's (both, async, no cta), or with cta and proxy "
                "that CTA's (no leader)",
            )
        else:
            self.expr_w(f"{path}.idx", s["idx"], scope)

    def p1_3_event(self, path: str, ev: str, s: dict, scope: dict) -> None:
        """smem_read / proxy_fence (kir.md, change 24): an optional w=32 `warp` and `lane`
        (`lane` only with `warp`); smem_read's `sym`, `bytes` and `offsets` as smem_write's and
        an optional `cta`; proxy_fence's optional boolean `cluster`."""
        self.p1_3_marks.append((path, ev))
        self._who(path, s, scope)
        if "lane" in s and "warp" not in s:
            self.err(f"{path}.lane", "a lane needs a warp")
        if ev == "proxy_fence":
            if "cluster" in s:
                self.bool_field(f"{path}.cluster", s["cluster"])
            return
        self._check_cluster_fields(path, ev, s, scope)
        self.string(f"{path}.sym", s["sym"])
        self.int_field(f"{path}.bytes", s["bytes"], 1)
        off = self.texpr(f"{path}.offsets", s["offsets"], scope)
        if off is not None and off[1] not in (32, 64):
            self.err(f"{path}.offsets", "byte offsets must have w=32 or 64")
        if s.get("mask") is not None:
            m = self.texpr(f"{path}.mask", s["mask"], scope)
            if m is not None and m[1] != 1:
                self.err(f"{path}.mask", "mask must have w=1")
            if m is not None and off is not None and m[0] != off[0]:
                self.err(f"{path}.mask", f"mask shape {m[0]} != offsets shape {off[0]}")

    def _smem_specs_named(self, specs: list, smem: bool) -> None:
        """The P1-2 events and an arrive's `every` (change 39) need a `p1` naming P1-2 or
        P1-3 (`smem`), the other P1-3 events and fields one naming P1-3 (change 24)."""
        if self.p1_2_events and not smem:
            self.err("$", "P1-2 events in a KIR whose 'p1' names neither P1-2 nor P1-3")
        if not smem:
            for path in self.p1_2_fields:
                self.err(
                    path,
                    "an arrive's every in a KIR whose 'p1' names neither P1-2 nor P1-3",
                )
            for path in self.p1_2_who:
                self.err(
                    path,
                    "an arrive's who in a KIR whose 'p1' names neither P1-2 nor P1-3",
                )
        if "P1-3" not in specs:
            for path, what in self.p1_3_marks:
                self.err(path, f"{what} in a KIR whose 'p1' does not name P1-3")

    def misses(self, path: str, s: dict) -> None:
        """The optional `misses` of bulk_store s (kir.md, change 19) or of an async-proxy smem_write
        (change 24): a non-empty list of byte
        runs {"lo", "hi", "what"}, lo < hi integers, `what` a string."""
        if "misses" not in s:
            return
        path, runs = f"{path}.misses", s["misses"]
        if not (isinstance(runs, list) and runs):
            self.err(path, "expected a non-empty list")
            return
        for i, m in enumerate(runs):
            p = f"{path}[{i}]"
            if not self.keys(p, m, {"lo", "hi", "what"}):
                continue
            self.string(f"{p}.what", m["what"])
            lo_ok = self.int_field(f"{p}.lo", m["lo"])
            if self.int_field(f"{p}.hi", m["hi"]) and lo_ok and m["lo"] >= m["hi"]:
                self.err(p, "a run needs lo < hi")

    def p1_event(self, path, ev, s, scope):
        """tmem / tmem_wait / named_bar events of a P1 KIR (kir.md, change 10)."""
        self.p1_events += 1
        if ev == "named_bar":
            self.named_bars += 1
        else:
            self.tmem_events += 1
        if ev == "tmem_wait":
            self.bool_field(f"{path}.ld", s["ld"])
            if "maybe" in s and s["maybe"] is not True:
                self.err(f"{path}.maybe", "expected true (KIR change 45)")
            return
        if ev == "named_bar":
            self.named_bar(path, s, scope)
            return
        if "site" in s:
            self.string(f"{path}.site", s["site"])
        if "maybe" in s and s["maybe"] is not True and s["maybe"] != "arm":
            self.err(f"{path}.maybe", 'expected true or "arm" (KIR change 45)')
        if "maybe" in s and s["inst"] not in ("ld", "st"):
            self.err(
                f"{path}.maybe", "only a tcgen05.ld or st may be maybe (KIR change 45)"
            )
        inst = s["inst"]
        if inst not in TMEM_INSTS:
            self.err(f"{path}.inst", f"must be one of {TMEM_INSTS}")
            return
        self.expr_w(f"{path}.warp", s["warp"], scope)
        rects = s["rects"]
        if not (isinstance(rects, list) and rects):
            self.err(f"{path}.rects", "expected a non-empty list")
            return
        uses = self._check_tmem_rects(path, rects, scope)
        if inst == "ld" and any(u != ("data", False) for u in uses):
            self.err(path, "an ld has only data reads")
        if inst in ("st", "cp") and any(u != ("data", True) for u in uses):
            self.err(path, f"a {inst} has only data writes")
        if inst == "mma":
            n = {k: sum(u[0] == k for u in uses) for k in RECT_USES}
            # M = 64 (kir.md change 30): d and a are four rects, one per lane quarter
            ok = n["data"] == 0 and (n["d"], n["a"]) in ((1, 0), (1, 1), (4, 0), (4, 4))
            ok = ok and n["sf"] in ((0, 2) if n["d"] == 1 else (0,))
            ok = ok and all(w == (k == "d") for k, w in uses)
            if not ok:
                self.err(
                    path,
                    "an mma has exactly one d write, at most one a read and zero or two sf reads "
                    "(or, M = 64, four d writes and zero or four a reads)",
                )
        if inst in ("cp", "mma") and self.role_warps not in (1, None):
            self.err(
                path,
                f"a {inst} in a role of {self.role_warps} warps (cp/mma roles must be one warp)",
            )

    def p1_specs(self, k):
        """The P1 specs of the KIR (top-level "p1", else ["P1-1"] with a "tmem", else
        none: a P0 KIR), after checking "p1" (kir.md, change 15)."""
        if "p1" not in k:
            return ["P1-1"] if "tmem" in k else []
        p = k["p1"]
        if not (
            isinstance(p, list)
            and p
            and all(x in P1_LABELS for x in p)
            and len(set(p)) == len(p)
        ):
            self.err(
                "$.p1", f"expected a non-empty list of distinct labels of {P1_LABELS}"
            )
            return []
        if ("P1-1" in p) != ("tmem" in k):
            self.err("$.p1", "names P1-1 iff the KIR has a top-level 'tmem'")
        return p

    def _determinism(self, k):
        """The top-level `determinism` (kir.md, change 51): the P2 specs, on a P0 KIR only."""
        if "determinism" not in k:
            return
        self.bool_field("$.determinism", k["determinism"])
        if "p1" in k or "tmem" in k or "nbar" in k:
            self.err("$.determinism", "only in a P0 KIR")

    def _values(self, k):
        """The top-level `values` (kir.md, change 52): a V KIR, which is a P0 KIR."""
        if "values" not in k:
            return
        self.values = self.bool_field("$.values", k["values"]) and k["values"]
        if "p1" in k or "tmem" in k or "nbar" in k:
            self.err("$.values", "only in a P0 KIR (a V KIR, change 52)")

    def tmem_top(self, k):
        self._determinism(k)
        specs = self.p1_specs(k)
        smem = "P1-2" in specs or "P1-3" in specs  # the specs that read the P1-2 events
        # change 51: a P0 KIR with `determinism` may carry bulk_commit / bulk_wait (P2-1)
        groups = k.get("determinism") is True and self.p1_2_events == self.bulk_groups
        self._smem_specs_named(specs, smem or groups)
        if "cta_threads" in k:
            n = k["cta_threads"]
            roles = sum(
                r.get("warps", 0) for r in k.get("roles", []) if is_int(r.get("warps"))
            )
            if not smem:
                self.err("$.cta_threads", "only in a KIR whose 'p1' names P1-2 or P1-3")
            elif not (is_int(n) and n > 0 and n % 32 == 0 and n >= 32 * roles):
                self.err(
                    "$.cta_threads",
                    "expected a positive multiple of 32, at least the roles' threads",
                )
        if specs:
            for path, n, warps in self.few_arrivals:
                self.err(
                    path,
                    f"{n} arrival(s) per arrive in a role of {warps} warps: in a P1 KIR every "
                    "warp of a role issues each mbarrier arrive (split the role by issuing warps)",
                )
        t = k.get("tmem")
        if "p1" in k:
            if self.tmem_events and "P1-1" not in specs:
                self.err(
                    "$",
                    "tmem or tmem_wait events in a KIR whose 'p1' does not name P1-1",
                )
            if t is None:
                return
        elif t is None:
            if self.p1_events == self.named_bars and (
                self.values or any("sync" in x for x in self.tensors.values())
            ):
                return  # named barriers of a V KIR (change 52) or of one with sync tensors (change 18)
            if self.p1_events:
                self.err(
                    "$",
                    "tmem, tmem_wait or named_bar events without a top-level 'tmem' (P1 KIR)",
                )
            return
        elif not self.p1_events:
            self.err(
                "$.tmem",
                "a top-level 'tmem' without tmem, tmem_wait or named_bar events",
            )
        if not self.keys("$.tmem", t, {"cols", "base"}):
            return
        if t["cols"] not in TMEM_COLS or isinstance(t["cols"], bool):
            self.err("$.tmem.cols", f"must be one of {TMEM_COLS}")
        if t["base"] not in ("zero", "relative"):
            self.err("$.tmem.base", "must be 'zero' or 'relative'")
        elif t["base"] == "zero" and t["cols"] != 512:
            self.err(
                "$.tmem.base",
                "'zero' (absolute addresses) needs a 512-column allocation",
            )

    # ------------------------------------------------------------------ top level

    def _check_params(self, k: dict) -> None:
        if self.list_field("$.params", k["params"]):
            for i, p in enumerate(k["params"]):
                path = f"$.params[{i}]"
                if self.keys(path, p, {"name", "type"}) and self.string(
                    f"{path}.name", p["name"]
                ):
                    if tag(p, "type") not in INT_TYPES:
                        self.err(f"{path}.type", f"must be one of {sorted(INT_TYPES)}")
                    elif p["name"] in self.params:
                        self.err(f"{path}.name", f"duplicate param '{p['name']}'")
                    else:
                        self.params[p["name"]] = (INT_TYPES[p["type"]], True)

    def _check_header(self, k: dict) -> None:
        if not (is_int(k["kir_version"]) and k["kir_version"] == 1):
            self.err("$.kir_version", "must be 1")
        if "target" in k and k["target"] not in TARGETS:
            self.err("$.target", f"must be one of {TARGETS}")
        if "compiler" in k and self.keys(
            "$.compiler", k["compiler"], {"name", "version"}
        ):
            for f in ("name", "version"):
                self.string(f"$.compiler.{f}", k["compiler"][f])
        for f in ("kernel", "source"):
            self.string(f"$.{f}", k[f])
        if k["ir"] not in IRS:
            self.err("$.ir", f"must be one of {IRS}")

    def _check_cluster(self, k: dict) -> None:
        c = k.get("cluster", [1, 1, 1])
        if not (
            isinstance(c, list) and len(c) == 3 and all(is_int(x) and x >= 1 for x in c)
        ):
            self.err("$.cluster", "expected 3 positive ints")
            return
        self.cluster_size = c[0] * c[1] * c[2]

    def _witness_flag(self, k) -> bool:
        """The P0-6 KIR's `nbar.witness` (change 23): true only as the boolean true."""
        nbar = k.get("nbar")
        if not isinstance(nbar, dict) or "witness" not in nbar:
            return False
        return (
            self.bool_field("$.nbar.witness", nbar["witness"])
            and nbar["witness"] is True
        )

    def _nb_tensor(self, t) -> bool:
        """A tensor a P0-6 KIR may declare: a 1-D metadata tensor, in a witness KIR also a
        sync tensor (change 23)."""
        if self.witness and "sync" in t:
            return True
        return t.get("metadata") is True and len(t.get("shape") or ()) == 1

    def kernel(self, k):
        if not self.keys("$", k, TOP_FIELDS, TOP_OPTIONAL):
            return
        self.nbar = "nbar" in k
        if self.nbar and not isinstance(k["nbar"], dict):
            self.err("$.nbar", "expected an object")
        self.witness = self._witness_flag(k)
        if self.nbar and ("tmem" in k or "p1" in k):
            self.err("$", "a KIR with both 'nbar' (P0-6) and 'tmem' or 'p1' (P1)")
        self._values(k)
        self._check_header(k)
        self._check_cluster(k)
        self._check_params(k)
        host = dict(self.params)
        if self.list_field("$.grid", k["grid"]):
            if len(k["grid"]) != 3:
                self.err("$.grid", "must have 3 entries")
            for i, g in enumerate(k["grid"]):
                self.expr(f"$.grid[{i}]", g, host, device=False)
        if self.list_field("$.tensors", k["tensors"]):
            for i, t in enumerate(k["tensors"]):
                if isinstance(t, dict) and isinstance(t.get("name"), str):
                    if t["name"] in self.tensors:
                        self.err(
                            f"$.tensors[{i}].name", f"duplicate tensor '{t['name']}'"
                        )
                    self.tensors[t["name"]] = t
            for i, t in enumerate(k["tensors"]):
                self.tensor(f"$.tensors[{i}]", t, host)
                if self.nbar and isinstance(t, dict) and not self._nb_tensor(t):
                    self.err(
                        f"$.tensors[{i}]",
                        "a P0-6 KIR has only 1-D metadata tensors (a witness KIR also "
                        "sync tensors)",
                    )
        if self.list_field("$.barriers", k["barriers"]):
            if self.nbar and k["barriers"]:
                self.err("$.barriers", "a P0-6 KIR declares no barriers")
            for i, b in enumerate(k["barriers"]):
                path = f"$.barriers[{i}]"
                if self.keys(
                    path, b, {"name", "count", "num"}, {"place"}
                ) and self.string(f"{path}.name", b["name"]):
                    if b["name"] in self.barriers:
                        self.err(f"{path}.name", f"duplicate barrier '{b['name']}'")
                    self.barriers.add(b["name"])
                    self.expr(f"{path}.count", b["count"], host, device="cta")
                    self.expr(f"{path}.num", b["num"], host, device=False)
                    if "place" in b:
                        self.place(f"{path}.place", b["place"])
            self.places_disjoint(k["barriers"])
        if self.list_field("$.roles", k["roles"]):
            if not k["roles"]:
                self.err("$.roles", "must not be empty")
            names = set()
            for i, r in enumerate(k["roles"]):
                path = f"$.roles[{i}]"
                if not self.keys(
                    path, r, {"name", "warps", "threads_per_issue", "body"}, {"group"}
                ):
                    continue
                if "group" in r:
                    self.string(f"{path}.group", r["group"])
                if self.string(f"{path}.name", r["name"]):
                    if r["name"] in names:
                        self.err(f"{path}.name", f"duplicate role '{r['name']}'")
                    names.add(r["name"])
                self.int_field(f"{path}.warps", r["warps"], 1)
                self.int_field(f"{path}.threads_per_issue", r["threads_per_issue"], 1)
                self.role_warps = r["warps"] if is_int(r["warps"]) else None
                self.role_tpi, self.role_index = r["threads_per_issue"], i
                self.block(f"{path}.body", r["body"], self.params)
                self.role_warps = self.role_tpi = None
                if self.nbar:
                    self.nb_nesting(f"{path}.body", r["body"])
        if isinstance(k.get("roles"), list):
            self.check_handoffs(k["roles"])
        for name, t in self.tensors.items():
            seg = t.get("segments")
            if (
                isinstance(seg, dict)
                and isinstance(seg.get("per"), str)
                and seg["per"] not in self.work_fields
            ):
                self.err(
                    f"$.tensors[{name}].segments.per",
                    f"no work event defines field '{seg['per']}'",
                )
        self.tmem_top(k)
        rep = k.get("representative", [])
        if not isinstance(rep, list) or any(r != "claims" for r in rep):
            self.err("$.representative", "expected a list of 'claims'")
        elif self.claims and "claims" not in rep:
            self.err("$.representative", "a KIR with gclaim events names 'claims'")
        if "spins" in k:
            self.spins(k)
        self.counters(k)
        notes = k.get("notes", [])
        if not isinstance(notes, list) or not all(
            isinstance(n, dict) and set(n) == {"loc", "msg"}
            and all(isinstance(n[f], str) for f in n)
            for n in notes
        ):  # fmt: skip
            self.err("$.notes", "expected a list of {loc, msg} objects of two strings")
        self.case(k["case"])

    def ctr_event(self, path, ev, s, scope):
        """ctr_init / ctr_add / ctr_wait (kir.md, change 35); `counters` checks the names."""
        self.ctr_uses.append((path, s["ctr"]))
        if ev == "ctr_add":
            self.expr_w(f"{path}.n", s["n"], scope)
        if ev == "ctr_wait":
            if s["cmp"] not in CTR_CMPS:
                self.err(f"{path}.cmp", f"expected one of {list(CTR_CMPS)}")
            self.expr_w(f"{path}.bound", s["bound"], scope)

    def counters(self, k):
        """Change 35: `counters`, a P0 KIR's non-empty list of distinct counter names, one of
        which every counter event names."""
        cs = k.get("counters")
        if cs is None:
            for path, _c in self.ctr_uses:
                self.err(f"{path}.ctr", "a counter event in a KIR without 'counters'")
            return
        if any(f in k for f in ("nbar", "tmem", "p1")):
            self.err("$.counters", "only a P0 KIR has 'counters'")
        if not (isinstance(cs, list) and cs and len(set(map(str, cs))) == len(cs)
                and all(isinstance(c, str) and c for c in cs)):  # fmt: skip
            self.err("$.counters", "expected a non-empty list of distinct names")
            return
        for path, c in self.ctr_uses:
            if c not in cs:
                self.err(f"{path}.ctr", f"unknown counter {c!r}")

    def spins(self, k):
        """Change 29: a P0 KIR's `spins`, a non-empty list of {"role": a role's name, "loc":
        a string, "line": a positive int (the spin's PTX line)}."""
        sp = k["spins"]
        if any(f in k for f in ("nbar", "tmem", "p1")):
            self.err("$.spins", "only a P0 KIR has 'spins'")
        rs = k["roles"] if isinstance(k["roles"], list) else []
        roles = {tag(r, "name") for r in rs} - {None}
        if not isinstance(sp, list) or not sp:
            self.err("$.spins", "expected a non-empty list")
            return
        for j, x in enumerate(sp):
            if not (isinstance(x, dict) and set(x) == {"role", "loc", "line"}
                    and tag(x, "role") in roles and isinstance(x["loc"], str)
                    and is_int(x["line"]) and x["line"] >= 1):  # fmt: skip
                self.err(f"$.spins[{j}]", "expected {role: a role's name, loc: a string, "
                                          "line: a positive int}")  # fmt: skip

    def tensor(self, path, t, host):
        is_desc = isinstance(t, dict) and t.get("kind") == "desc"
        if not self.keys(
            path,
            t,
            TENSOR_FIELDS | ({"box"} if is_desc else set()),
            {"sync", "metadata_written", "alloc"} | ({"origin"} if is_desc else set()),
        ):
            return
        if "alloc" in t:  # change 50: the storage span [lo, hi) around the view's base
            a = t["alloc"]
            if not (isinstance(a, list) and len(a) == 2) or t.get("kind") != "global" \
                    or t.get("metadata") is not False or "sync" in t:  # fmt: skip
                self.err(f"{path}.alloc", "expected [lo, hi] (two w=64 Exprs: the elements "
                                          "[lo, hi) of its storage around its base), only "
                                          "on a global data tensor (change 50)")  # fmt: skip
            else:
                for i, x in enumerate(a):
                    self.expr(f"{path}.alloc[{i}]", x, host, device=False)
                consts = [
                    x.get("v")
                    for x in a
                    if isinstance(x, dict) and x.get("e") == "const"
                ]
                if len(consts) == 2 and not (consts[0] <= 0 < consts[1]):
                    self.err(f"{path}.alloc", "the span [lo, hi) must hold the base: "
                                              "lo <= 0 < hi (change 50)")  # fmt: skip
        if "origin" in t:  # change 21: a host-encoded tensormap in global memory
            o = t["origin"]
            if not (
                isinstance(o, dict)
                and set(o) == {"param", "encode"}
                and all(isinstance(v, str) for v in o.values())
            ):
                self.err(f"{path}.origin", 'expected {"param": str, "encode": str}')
        self.string(f"{path}.name", t["name"])
        if t["kind"] not in TENSOR_KINDS:
            self.err(f"{path}.kind", f"must be one of {TENSOR_KINDS}")
        self.int_field(f"{path}.elem_bytes", t["elem_bytes"], 1)
        rank = None
        if self.list_field(f"{path}.shape", t["shape"]) and self.list_field(
            f"{path}.strides", t["strides"]
        ):
            rank = len(t["shape"])
            if rank == 0 or len(t["strides"]) != rank:
                self.err(
                    path, "shape and strides must be non-empty and of equal length"
                )
            for f in ("shape", "strides"):
                for i, x in enumerate(t[f]):
                    self.expr(f"{path}.{f}[{i}]", x, host, device=False)
        if t["role"] not in TENSOR_ROLES:
            self.err(f"{path}.role", f"must be one of {TENSOR_ROLES}")
        self.bool_field(f"{path}.metadata", t["metadata"])
        if t["metadata"] is True and t["kind"] != "global":
            self.err(f"{path}.metadata", "metadata tensors must be global")
        if "metadata_written" in t and (  # change 41
            t["metadata_written"] is not True or t["metadata"] is not True
        ):
            self.err(
                f"{path}.metadata_written",
                "true, only on a metadata tensor (one the launch may write)",
            )
        if "sync" in t:  # change 18
            sy = t["sync"]
            if not (
                isinstance(sy, dict)
                and set(sy) == {"width"}
                and sy["width"] in (32, 64)
            ):
                self.err(f"{path}.sync", 'expected {"width": 32 | 64}')
            elif t["elem_bytes"] != sy["width"] // 8:
                self.err(
                    f"{path}.elem_bytes", "a sync tensor's elem_bytes is its width / 8"
                )
            if (
                t["kind"] != "global"
                or t["role"] != "workspace"
                or (
                    t["metadata"] is not False and t.get("metadata_written") is not True
                )
            ):
                self.err(
                    f"{path}.sync",
                    "a sync tensor is global, with role 'workspace', not metadata unless "
                    "metadata_written (change 41)",
                )
        if is_desc:
            box = t["box"]
            if not (
                isinstance(box, list)
                and all(is_int(b) and b >= 1 for b in box)
                and len(box) == rank
            ):
                self.err(f"{path}.box", "expected one positive int per dim")
        seg = t["segments"]
        if seg is not None and self.keys(
            f"{path}.segments", seg, {"dim", "offsets", "per"}
        ):
            if not (is_int(seg["dim"]) and rank is not None and 0 <= seg["dim"] < rank):
                self.err(f"{path}.segments.dim", "must be a dim of the tensor")
            off = (
                self.tensors.get(seg["offsets"])
                if isinstance(seg["offsets"], str)
                else None
            )
            if (
                off is None
                or off.get("metadata") is not True
                or len(off.get("shape", [])) != 1
            ):
                self.err(
                    f"{path}.segments.offsets",
                    f"{seg['offsets']!r} is not a 1-D metadata tensor",
                )
            self.string(f"{path}.segments.per", seg["per"])

    def case(self, c):
        if not self.keys("$.case", c, {"name", "inputs"}, {"elision_flags"}):
            return
        self.string("$.case.name", c["name"])
        flags = c.get("elision_flags", [])
        if not (
            isinstance(flags, list)
            and all(isinstance(f, str) and f for f in flags)
            and len(set(flags)) == len(flags)
        ):
            self.err("$.case.elision_flags", "expected a list of distinct flag names")
        if not self.list_field("$.case.inputs", c["inputs"]) or not c["inputs"]:
            self.err("$.case.inputs", "expected a non-empty list")
            return
        names = set()
        for i, inp in enumerate(c["inputs"]):
            path = f"$.case.inputs[{i}]"
            if not self.keys(path, inp, INPUT_REQUIRED, INPUT_OPTIONAL):
                continue
            if self.string(f"{path}.name", inp["name"]):
                if inp["name"] in names:
                    self.err(f"{path}.name", f"duplicate input '{inp['name']}'")
                names.add(inp["name"])
            self.input(path, inp)

    def input(self, path, inp):
        params = inp["params"]
        if isinstance(params, dict):
            for k in sorted(self.params.keys() - params.keys()):
                self.err(f"{path}.params", f"missing param '{k}'")
            for k, v in params.items():
                if k not in self.params:
                    self.err(f"{path}.params.{k}", "not a kernel param")
                elif self.int_field(f"{path}.params.{k}", v) and not fits_signed(
                    v, self.params[k][0]
                ):
                    self.err(
                        f"{path}.params.{k}",
                        f"{v} does not fit in {self.params[k][0]} bits",
                    )
        else:
            self.err(f"{path}.params", "expected an object")
        if "grid" in inp:
            g = inp["grid"]
            if not (
                isinstance(g, list)
                and len(g) == 3
                and all(is_int(x) and x >= 0 for x in g)
            ):
                self.err(f"{path}.grid", "expected 3 non-negative ints")
        meta_names = {n for n, t in self.tensors.items() if t.get("metadata") is True}
        meta = inp.get("metadata", {})
        if isinstance(meta, dict):
            for k in sorted(meta_names - meta.keys()):
                self.err(
                    f"{path}.metadata", f"missing contents of metadata tensor '{k}'"
                )
            for k, v in meta.items():
                if k not in meta_names:
                    self.err(f"{path}.metadata.{k}", "not a metadata tensor")
                elif not (isinstance(v, list) and all(is_int(x) for x in v)):
                    self.err(f"{path}.metadata.{k}", "expected a list of ints")
        else:
            self.err(f"{path}.metadata", "expected an object")
        flags = inp.get("flags", {})
        if not (
            isinstance(flags, dict) and all(isinstance(v, bool) for v in flags.values())
        ):
            self.err(f"{path}.flags", "expected an object of booleans")
        shapes = inp.get("shapes", {})
        if isinstance(shapes, dict):
            for k, v in shapes.items():
                t = self.tensors.get(k)
                if t is None:
                    self.err(f"{path}.shapes.{k}", "unknown tensor")
                elif not (
                    isinstance(v, list)
                    and all(is_int(x) and x >= 0 for x in v)
                    and len(v) == len(t.get("shape", []))
                ):
                    self.err(
                        f"{path}.shapes.{k}", "expected one non-negative int per dim"
                    )
        else:
            self.err(f"{path}.shapes", "expected an object")
        c = inp.get("capacity", {"ctas": 0})
        if self.keys(f"{path}.capacity", c, {"ctas"}, {"clusters"}):
            for f in ("ctas", "clusters"):
                if f in c:
                    self.int_field(f"{path}.capacity.{f}", c[f], 0)
        groups = inp.get("sync_groups", [])
        if not isinstance(groups, list) or not all(
            isinstance(g, list) and all(is_int(x) and x >= 0 for x in g) for g in groups
        ):
            self.err(
                f"{path}.sync_groups",
                "expected lists of non-negative ints (CTA indices)",
            )
        iw = inp.get("intended_writes", {})
        if not isinstance(iw, dict):
            self.err(f"{path}.intended_writes", "expected an object")
            return
        self.views(path, inp.get("views", {}), iw)
        for k, v in iw.items():
            p = f"{path}.intended_writes.{k}"
            t = self.tensors.get(k)
            if t is None or t.get("role") != "output":
                self.err(p, "not an output tensor")
                continue
            if v == "all_rows_of_segments":
                if t.get("segments") is None:
                    self.err(p, "all_rows_of_segments needs a tensor with segments")
            elif v not in INTENDED_NAMED:
                ok = isinstance(v, list) and all(
                    isinstance(r, list)
                    and len(r) == 2
                    and all(is_int(x) and x >= 0 for x in r)
                    and r[0] <= r[1]
                    for r in v
                )
                if not ok:
                    self.err(
                        p,
                        f"expected one of {INTENDED_NAMED} or a list of [lo, hi] row ranges",
                    )

    def views(self, path: str, views, iw: dict) -> None:
        """An input's "views" (kir.md change 31): X -> {"of": Y, "offset": int, "unchecked"?:
        true}, X and Y distinct written tensors of one element size, Y no view (and an output
        if X is one), X not in the input's intended_writes."""
        if not isinstance(views, dict):
            self.err(f"{path}.views", "expected an object")
            return
        for x, v in views.items():
            p = f"{path}.views.{x}"
            if not self.keys(p, v, {"of", "offset"}, {"unchecked"}):
                continue
            tx, ty = self.tensors.get(x), self.tensors.get(v["of"])
            if v.get("unchecked", True) is not True:
                self.err(f"{p}.unchecked", "expected true (or no key)")
            elif not is_int(v["offset"]):
                self.err(f"{p}.offset", "expected an int (elements)")
            elif tx is None or ty is None or x == v["of"]:
                self.err(
                    p,
                    "a view and the tensor it is a view of are two tensors of the KIR",
                )
            elif v["of"] in views:
                self.err(p, f"{v['of']} is a view itself")
            elif tx.get("elem_bytes") != ty.get("elem_bytes"):
                self.err(p, "a view has the element size of the tensor it is a view of")
            elif tx.get("role") == "input" or ty.get("role") == "input":
                self.err(p, "a view and the tensor it is a view of are written")
            elif tx.get("role") == "output" and ty.get("role") != "output":
                self.err(p, "an output tensor is a view of an output tensor only (its writes "
                            "count in that tensor's intended region, which a workspace has not: "
                            "its coverage would go unchecked)")  # fmt: skip
            elif x in iw:
                self.err(
                    p,
                    "a view has no intended_writes of its own (its writes count in its tensor's)",
                )


def labels(k, inp=None):
    """The specs a valid KIR is decided for (on input `inp`, a name; None: on some input): its
    top-level "p1" (kir.md change 15), else P1-1 for a P1 KIR with a "tmem" (change 10), P0-6
    for a P0-6 KIR (change 14), else the P0 specs (a V KIR's too, change 52, whose value
    statements the P0 evaluation passes over), P0-7 for one with sync tensors (change 18)
    and, with `determinism` (change 51), P2-1, P2-2 on a CLC schedule input (sched_refs) and
    P2-3 on a KIR of the PTX translation (the legacy translations record no `nondet`)."""
    if "p1" in k:
        return k["p1"]
    if "tmem" in k:
        return ["P1-1"]
    if "nbar" in k:
        return NB_LABELS
    sync = any(t.get("sync") for t in k.get("tensors", []))
    out = P0_LABELS + (GLOBAL_LABELS if sync else [])
    if k.get("determinism") is True:
        refs = sched_refs(k)
        out += ["P2-1"] + ["P2-2"] * bool(inp in refs if inp is not None else refs)
        out += ["P2-3"] * (k.get("ir") == "ptx")
    return out


def sched_refs(k):
    """P2-2 (change 51): {input name: the name of its reference schedule input, None for the
    reference itself} over the CLC schedule inputs `<name>@clc:<schedule>` of a KIR with
    `determinism`, in groups of one <name> with two schedules or more; the reference is the
    group's first input."""
    if k.get("determinism") is not True:
        return {}
    groups: dict = {}
    for inp in k["case"]["inputs"]:
        base, sep, _ = inp["name"].partition("@clc:")
        if sep:
            groups.setdefault(base, []).append(inp["name"])
    return {n: (None if j == 0 else g[0]) for g in groups.values() if len(g) > 1
            for j, n in enumerate(g)}  # fmt: skip


def nesting(obj) -> int:
    """The deepest nesting of dicts and lists in obj, counted without recursion."""
    depth, stack = 0, [(obj, 1)]
    while stack:
        x, d = stack.pop()
        if isinstance(x, dict):
            x = x.values()
        elif not isinstance(x, list):
            continue
        depth = max(depth, d)
        stack.extend((y, d + 1) for y in x if isinstance(y, (dict, list)))
    return depth


def deep_enough(obj) -> None:
    """Raise Python's recursion limit (never lower it: checkers and emitters may run in several
    threads, and the limit is the interpreter's) so that a recursive walk of obj fits: the
    checker recurses about twice per Expr level, and KIR expressions can be thousands of
    levels deep (a lane's select or add chain). Python frames do not use the C stack, so a
    higher limit costs only memory for the frames a walk actually makes."""
    need = 4 * nesting(obj) + 1000
    if need > sys.getrecursionlimit():
        sys.setrecursionlimit(need)


def validate(obj):
    """Return the list of KIR contract violations in obj (empty iff valid)."""
    errors = []
    deep_enough(obj)
    _Checker(errors).kernel(obj)
    return errors


def main(paths):
    bad = 0
    for path in paths:
        with open(path) as f:
            errors = validate(json.load(f))
        for e in errors:
            print(f"{path}: {e}")
        bad += bool(errors)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
