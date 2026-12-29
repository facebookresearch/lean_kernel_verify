/-
Copyright (c) Meta Platforms, Inc. and affiliates.

This source code is licensed under the MIT license found in the
LICENSE file in the root directory of this source tree.
-/

/-
KIR abstract syntax: one constructor per KIR node of `references/kir.md`, same names
and field order (table fields first, then `w`, then `addr`, then `loc`; the few exceptions
are listed at the top of references/kir.md).
`frontend/emit_lean.py` produces values of these types from KIR JSON; nothing here is
kernel specific. JSON details fixed by `frontend/kir.py` (inline event statements,
`w` on tensor expressions, defaults) are mirrored here. The checker sees one input at a
time, so the case-level `elision_flags` are a field of every `Input`.
-/
namespace KV

/-- IR location `file:line` ("" when the IR has none). -/
abbrev Loc := String

inductive BinOp where
  | add | sub | mul | sdiv | udiv | srem | urem | shl | ashr | lshr
  | and | or | xor | smin | smax | umin | umax
  deriving Repr

/-- KIR spelling of the op. -/
def BinOp.name : BinOp → String
  | .add => "add" | .sub => "sub" | .mul => "mul" | .sdiv => "sdiv" | .udiv => "udiv"
  | .srem => "srem" | .urem => "urem" | .shl => "shl" | .ashr => "ashr" | .lshr => "lshr"
  | .and => "and" | .or => "or" | .xor => "xor" | .smin => "smin" | .smax => "smax"
  | .umin => "umin" | .umax => "umax"

inductive CmpOp where
  | eq | ne | slt | sle | sgt | sge | ult | ule | ugt | uge
  deriving Repr

/-- The `addr` mark of a `bin` or `trunc` node: `no` none; `yes` an address path (its wrap or
lossy truncation is an overflow event, P0-1); `tma` (KIR change 47) an address the TMA unit
computes from a tensor map (coordinates times strides): its wrap stops the role as an
`assume` that does not hold, a model limit (the TMA unit's arithmetic on a wrapped address is
not modeled). -/
inductive Addr where
  | no | yes | tma
  deriving Repr, Inhabited, BEq

/-- The node is marked (`yes` or `tma`). -/
def Addr.on : Addr → Bool
  | .no => false
  | _ => true

/-- Scalar integer expression; `w` is the bit width (1, 32 or 64). `addr` is kept only on
`bin` and `trunc`, the nodes where it has a meaning (overflow events for add/sub/mul/shl
and lossy truncation, `Addr`). -/
inductive Expr where
  | const (v : Int) (w : Nat)
  | var (name : String) (w : Nat)
  | pid (axis : Nat) (w : Nat)
  | nprog (axis : Nat) (w : Nat)
  | bin (o : BinOp) (a b : Expr) (w : Nat) (addr : Addr)
  | cmp (o : CmpOp) (a b : Expr) (w : Nat)
  | select (c a b : Expr) (w : Nat)
  | ext (signed : Bool) (a : Expr) (w : Nat)
  | trunc (a : Expr) (w : Nat) (addr : Addr)
  | load (tensor : String) (index : List Expr) (w : Nat)
  deriving Repr, Inhabited

/-- Tensor-valued index expression (TTGIR), evaluated per coordinate, row-major. -/
inductive TExpr where
  | range (start «end» : Int) (shape : List Nat) (w : Nat)
  | splat (a : Expr) (shape : List Nat) (w : Nat)
  | bcast (a : TExpr) (axis : Nat) (shape : List Nat) (w : Nat)
  | expand (a : TExpr) (axis : Nat) (shape : List Nat) (w : Nat)
  | bin (o : BinOp) (a b : TExpr) (shape : List Nat) (w : Nat) (addr : Addr)
  | cmp (o : CmpOp) (a b : TExpr) (shape : List Nat) (w : Nat)
  | select (c a b : TExpr) (shape : List Nat) (w : Nat)
  | full (v : Int) (shape : List Nat) (w : Nat)
  | ext (signed : Bool) (a : TExpr) (shape : List Nat) (w : Nat)
  | trunc (a : TExpr) (shape : List Nat) (w : Nat) (addr : Addr)
  deriving Repr, Inhabited

/-- A tcgen05 instruction that accesses tensor memory (P1 KIR only, P1-1). -/
inductive TmemInst where
  | ld | st | cp | mma
  deriving Repr, BEq, DecidableEq, Inhabited

/-- What a TMEM rectangle is to its instruction: `data` (ld/st/cp), the MMA accumulator
`d`, the MMA A operand from TMEM `a`, or MMA scale factors `sf`. -/
inductive RectUse where
  | data | d | a | sf
  deriving Repr, BEq, DecidableEq, Inhabited

/-- One TMEM rectangle of an access: lanes `[lane, lane + nlanes)` x 32-bit columns
`[col, col + ncols)`, read or written. -/
structure TmemRect where
  use : RectUse
  write : Bool
  lane : Expr
  nlanes : Nat
  col : Expr
  ncols : Nat
  deriving Repr, Inhabited

/-- KIR change 35: the comparison a counter spin repeats while it holds, the word on the left
(`word cmp bound`: signed or unsigned, at most or below). -/
inductive CtrCmp where
  | sle | slt | ule | ult
  deriving Repr, BEq, DecidableEq, Inhabited

/-- What a bulk asynchronous store reads and writes (P1 KIR, P1-2): a TMA tensor store or
reduce (`cp{.reduce}.async.bulk.tensor`, which also reads its tensormap), or a non-tensor
bulk store or reduce (`cp{.reduce}.async.bulk.global.shared`). -/
inductive BulkKind where
  | tensor | tensor_reduce | bulk | bulk_reduce
  deriving Repr, BEq, DecidableEq, Inhabited

/-- A run `[lo, hi)` of bytes of a shared-memory symbol written outside the P1-2 events
(`what` names the writes, e.g. an mbarrier object or a write under a data predicate), which
a bulk store's source must not meet (`bulk_store`'s `misses`, KIR change 19). -/
structure ByteRun where
  lo : Int
  hi : Int
  what : String
  deriving Repr, Inhabited, BEq

/-- The tensor-memory allocation of a P1 KIR: `cols` columns; `zeroBase`: addresses are
absolute (the fake-zero-base idiom, only with a 512-column allocation), else relative to
the allocation. -/
structure TmemInfo where
  cols : Nat
  zeroBase : Bool
  deriving Repr, Inhabited

/-- Barrier events name a slot of the barrier array `bar` in a CTA of the cluster: `cta` is
its rank in the cluster (`none`: the issuing CTA), `cta_mask` a set of ranks (bit r: rank r;
`none`: the issuing CTA). -/
inductive Event where
  | bar_init (bar : String) (idx count : Expr) (loc : Loc)
  /-- KIR change 26: `mbarrier.inval` of the slot of the issuing CTA, once per role: the slot's
  lifetime ends (a later event of the role on it is a kernel error, a second inval too; a
  `bar_init` of the role starts its next lifetime, KIR change 33). `joined` (KIR change 44):
  every mbarrier event of the CTA's other roles happens before it. -/
  | inval (bar : String) (idx : Expr) (joined : Bool) (loc : Loc)
  /-- `every` (KIR change 24, P1-3 only): when its arrivals happen, every thread of the role
  passed the role's events before it (every thread issues it, or one lane of each warp right
  after a warp sync of the role). `who` (KIR change 46, P1-2): the one thread, (warp, lane),
  that issues each arrival of the event. -/
  | arrive (bar : String) (idx : Expr) (n : Nat) (per_warp : Bool) (cta : Option Expr) (every : Bool)
      (who : Option (Expr × Expr)) (loc : Loc)
  /-- The completion of the role's prior async MMAs arrives once on the slot of every CTA in
  `cta_mask` (tcgen05.commit, multicast with a mask). -/
  | commit_arrive (bar : String) (idx : Expr) (cta_mask : Option Expr) (loc : Loc)
  | expect_tx (bar : String) (idx bytes : Expr) (cta : Option Expr) (loc : Loc)
  | wait (bar : String) (idx parity : Expr) (cta : Option Expr) (loc : Loc)
  /-- KIR change 37 (P0-2): the role's `wait` events on `bar` take indices in `[lo, hi]` in this
  CTA (w=32; the translation puts these at the start of the role, one per range). -/
  | wait_reach (bar : String) (lo hi : Expr) (loc : Loc)
  /-- A TMA load whose box lands in every CTA of `cta_mask` (multicast). Each destination
  CTA's bytes complete on its slot, or with `leader` (cta_group::2) on the slot of the even
  CTA of its pair (rank with bit 0 cleared). -/
  | tma_load (desc : String) (coords : List Expr) (bar : String) (idx : Expr) (cta_mask : Option Expr)
      (leader : Bool) (loc : Loc)
  /-- One TMA transaction of four independently indexed rows into the issuing CTA.
  `coords` is `[row0, row1, row2, row3, col]`; the descriptor box describes one row. -/
  | tma_gather4 (desc : String) (coords : List Expr) (bar : String) (idx : Expr) (loc : Loc)
  /-- `bytes` transaction bytes completing on the slot of CTA `cta`, asynchronously, from a copy
  without a global source (a shared::cluster bulk copy or reduce, st.async or red.async into
  another CTA). -/
  | complete_tx (bar : String) (idx bytes : Expr) (cta : Option Expr) (loc : Loc)
  /-- `issuer` (KIR change 51, P2-1): the issuing thread of an asynchronous bulk write, 64 x
  warp + lane (lane 32: the elected lane of elect.sync); `none`: not named. -/
  | tma_store (desc : String) (coords : List Expr) (issuer : Option Expr) (loc : Loc)
  /-- `red`: the reduction, `<op>.<type>` (KIR change 51; `none`: not recorded). -/
  | tma_reduce (desc : String) (coords : List Expr) (red : Option String) (issuer : Option Expr) (loc : Loc)
  | gload (tensor : String) (offsets : TExpr) (mask : Option TExpr) (loc : Loc)
  /-- `nondet`: the stored value derives from a nondeterministic source, with the origin and
  whether on every path (`true`) or on some (KIR change 51, P2-3). -/
  | gstore (tensor : String) (offsets : TExpr) (mask : Option TExpr) (nondet : Option (String × Bool))
      (issuer : Option Expr) (loc : Loc)
  | gatomic (tensor : String) (offsets : TExpr) (mask : Option TExpr) (red : Option String)
      (nondet : Option (String × Bool)) (issuer : Option Expr) (loc : Loc)
  | work (fields : List (String × Expr)) (loc : Loc)
  /-- A tcgen05.ld/st/cp/mma (P1 KIR): `warp` is the issuing warp (its lane quarter); the
  rectangles are in the TMEM of every CTA in `cta_mask` (a cta_group::2 cp/mma: both CTAs of
  the pair); `site` names the nearest enclosing kernel source line (informational); `maybe`
  (KIR change 45): 0 an access that runs, 1 one in an arm of a branch on data (it may not
  run) whose completing wait is not in its arm, 2 one whose completing wait follows it in
  its arm. -/
  | tmem (inst : TmemInst) (warp : Expr) (rects : List TmemRect) (cta_mask : Option Expr) (site : Loc) (maybe : Nat) (loc : Loc)
  /-- tcgen05.wait::ld (`ld = true`) or wait::st of the role (P1 KIR); `maybe` (KIR change
  45): in an arm of a branch on data (it completes only the maybe accesses of its arm). -/
  | tmem_wait (ld : Bool) (maybe : Bool) (loc : Loc)
  /-- bar.sync or bar.red (`sync = true`) or bar.arrive of the whole role on named barrier
  `id` with `count` threads (P1 KIR, P0-6 KIR); `all` (P0-6 KIR only): the instruction names
  no thread count, a barrier for all threads of the CTA (`count`), which threads that exit
  release (PTX ISA `exit`). -/
  | named_bar (id count : Expr) (sync : Bool) (all : Bool) (loc : Loc)
  /-- A named barrier instruction P0-6 cannot count (P0-6 KIR): reached under a condition
  its participants may not share (`certain`: the model admits participants that certainly
  diverge; `why`). The KIR's `kind`, and its id and count where constant (`id`, `count`,
  `sync`), are for audit: P0-6 does not read them, so they are not here. -/
  | nb_open (certain : Bool) (why : String) (loc : Loc)
  /-- The begin or end of a region of a P0-6 KIR that runs a number of times the model does
  not fix, the same in every warp of the role; `key` (or empty): the region of the role before
  warp splitting whose condition is uniform over that role, the same in its split roles (the
  KIR's `why`, for audit, is not here). -/
  | nb_rep (isBegin : Bool) (key : String) (loc : Loc)
  /-- A bulk asynchronous store (P1 KIR, P1-2) issued by one thread: lane `lane` of warp
  `warp` (`lane = none`: the elected lane of a full-warp elect.sync), reading `bytes` bytes
  of shared memory symbol `sym` from byte offset `src`, and with `tmap = some (base, addr)`
  the 128-byte tensormap at byte offset `addr` of global buffer `base`. It joins its
  thread's open bulk async-group. `misses` (KIR change 19; a source without static bounds):
  the runs of bytes of `sym` written outside the P1-2 events that its source must not meet,
  which P1-2 checks on each input (StoreReuse.lean, U5). -/
  | bulk_store (kind : BulkKind) (warp : Expr) (lane : Option Expr) (sym : String) (src : Expr)
      (bytes : Nat) (tmap : Option (String × Expr)) (misses : List ByteRun) (loc : Loc)
  /-- cp.async.bulk.commit_group of every thread of the role (P1-2). -/
  | bulk_commit (loc : Loc)
  /-- cp.async.bulk.wait_group{.read} `n` of every thread of the role (P1-2 takes a `.read` wait
  and a plain one alike; P2-1 only a plain one completes the writes, KIR change 51). -/
  | bulk_wait (n : Nat) (read : Bool) (loc : Loc)
  /-- A write of shared memory (P1-2, P1-3) by one thread (lane `lane` of warp `warp`, `none`: the
  elected lane), or with `sync` by every lane of warp `warp` in one warp-synchronizing
  instruction (`.sync.aligned`): `bytes` bytes at each byte offset of `offsets` (the KIR's
  `mask` is null) in
  symbol `sym`, in the shared memory of CTA `cta` of the cluster (`none`: the issuing CTA);
  `async`: the landing of an asynchronous copy issued here (it may land later); `slot`: the
  mbarrier (array, index, leader) that the copy completes its bytes on, in the issuing CTA or
  with `leader` in its pair leader's (the even rank of its pair, a cta_group::2 load), its load
  the role's next transaction event on that slot (only global accesses between); with `cta`
  (KIR change 24: a landing in another CTA, a multicast load's or a shared::cluster bulk
  copy's, which only P1-3 orders through its slot) the slot at the same offset in that CTA.
  `aproxy` (KIR change 24, the KIR's `proxy` "async"): a write of the async proxy (the
  landing of a TMA, bulk or DSMEM copy, a CLC response), which only P1-3 reads;
  `misses` (KIR change 24, only with `aproxy`, the frontend's for a landing without static
  bounds): byte runs of `sym` accessed outside the P1-3 events that the landing must not meet
  (P1-3 is undecided, U5, on an input where it does). -/
  | smem_write (sym : String) (offsets : TExpr) (bytes : Nat) (warp : Expr)
      (lane : Option Expr) (sync : Bool) (async : Bool) (cta : Option Expr)
      (slot : Option (String × Expr × Bool)) (aproxy : Bool) (misses : List ByteRun) (loc : Loc)
  /-- A generic-proxy read of shared memory (P1-3, KIR change 24): `bytes` bytes at each byte
  offset of `offsets` where `mask` holds (`none`: every offset) in symbol `sym`, in the shared
  memory of CTA `cta` (`none`: the issuing CTA), by lane `lane` of warp `warp` (`lane = none`:
  the elected lane), or with `warp = none` by some threads of the role (each reading its
  offsets among them; which threads is not said, so only an order of every thread of the role
  orders it). -/
  | smem_read (sym : String) (offsets : TExpr) (bytes : Nat) (mask : Option TExpr) (warp : Option Expr)
      (lane : Option Expr) (cta : Option Expr) (loc : Loc)
  /-- A bi-directional async proxy fence (`fence.proxy.async`, P1-3, KIR change 24) of every
  thread of the role (`warp = none`), or of lane `lane` of warp `warp` (`lane = none`: the
  elected lane); `cluster`: it also orders the shared memory of the cluster's other CTAs
  (`.shared::cluster` or no state space), else only its CTA's (`.shared::cta`). -/
  | proxy_fence (warp : Option Expr) (lane : Option Expr) (cluster : Bool) (loc : Loc)
  /-- A write of the 128-byte tensormap at byte offset `addr` of global buffer `base` by
  every lane of warp `warp` in one warp-synchronizing instruction (`tensormap.cp_fenceproxy`,
  P1-2). -/
  | tmap_write (base : String) (addr : Expr) (warp : Expr) (loc : Loc)
  /-- A full-warp `.sync` instruction (`bar.warp.sync` or `elect.sync` with the full member
  mask) of every warp of the role (P1-2): no lane of a warp leaves it before every lane of
  that warp executed it (PTX ISA, the `.sync` qualifier). -/
  | warp_sync (loc : Loc)
  /-- The role's value of element `index` (absent: 0) of handoff channel `chan` (a
  shared-memory word another role reads; a ring's elements are its words, KIR change 22) is
  now `value` (w=32); each later `arrive` of the role records it for that arrive (KIR change
  17). With `async` = (`cta`, `bar`, `idx`) (KIR change 36) it is an asynchronous put
  (`st.async`) instead: `value` lands in element `index` of the channel in the CTA of rank
  `cta` of the cluster, completing its bytes on slot (`bar`, `idx`) there; it is recorded
  for the put's number on that slot (this role's async puts on it so far, from 0), and the
  role's own value of the element does not change. -/
  | handoff_put (chan : String) (value : Expr) (index : Option Expr)
      (async : Option (Expr × String × Expr)) (loc : Loc)
  /-- `var` (w=32) := the value of element `index` (absent: 0) of handoff channel `chan` at
  the putter role's k-th `arrive` on slot s, where s is the slot of this role's last `wait`
  and that wait its k-th on s (KIR changes 17, 22). -/
  | handoff_get (chan : String) (var : String) (index : Option Expr) (loc : Loc)
  /-- A store of `value` (the word's width) to element `index` of sync tensor `tensor` (KIR
  change 18). On a 64-bit word it carries a tag, its high half; `data`: its low half is data,
  not the integer `value`'s (a take of the tag binds nothing). -/
  | gsig (tensor : String) (index : Expr) (value : Expr) (data : Bool) (loc : Loc)
  /-- A take (KIR change 18): a blocking spin until the 64-bit sync word at `index` carries tag
  `tag` (w=32, its high half); `var` (with its width) binds the low half of the word's store of
  that tag (Eval.lean `Host.puts`: a take whose store is not known stops its role, blocked). -/
  | gwait (tensor : String) (index : Expr) (tag : Expr) (var : Option (String × Nat)) (loc : Loc)
  /-- A claim (KIR change 18): a fetch-add of `value` on a work cursor whose old value the role
  uses as a work index, bound to `var` of width `w`. The CTAs that claim on the word claim in
  turn, in linear order: the k-th claim of the j-th of n claiming CTAs reads `(k x n + j) x
  value` (Eval.lean `claimsFeasible` checks that the values form the chain a fetch-add hands
  out). -/
  | gclaim (tensor : String) (index value : Expr) (var : String) (w : Nat) (loc : Loc)
  /-- A shared-memory relay (KIR change 18): the role stores `value` into field `field` of slot
  `ord` of channel `chan` (a ring of slots in one shared array; each slot of a CTA is written
  once). -/
  | rput (chan : String) (ord : Expr) (field : Nat) (value : Expr) (loc : Loc)
  /-- The role reads field `field` of slot `ord` of channel `chan`, which an earlier role of the
  CTA (or this role, earlier) wrote, into variable `var` of width `w` (trusted: the ring's
  handshake delivers slot `ord`'s write to this read). -/
  | rget (chan : String) (ord : Expr) (field : Nat) (var : String) (w : Nat) (loc : Loc)
  /-- A take of a stored value (P0-6 witness KIR, KIR change 23): a blocking spin until the
  `w`-bit sync word at `index` holds a value its test `accept` (w=1, reading the value as the
  variable `var`) holds for, which `var` then binds: the value of the run's store to the word
  that the test accepts, or the start value 0 if the test accepts it (Eval.lean: none known,
  blocked; several, or a word that is claimed or that a `gdirty` reaches, the run fixes no
  value and the role stops). -/
  | gtake (tensor : String) (index : Expr) (accept : Expr) (var : String) (w : Nat) (loc : Loc)
  /-- A write of the sync word at `index` whose effect the model does not fix (KIR change 23):
  an atomic other than a claim, a reduction, a store of data. A take or claim of a word some
  such write reaches reads no value of the run. -/
  | gdirty (tensor : String) (index : Expr) (loc : Loc)
  /-- A value the witness run does not fix (P0-6 witness KIR, KIR change 23): `var` (width `w`)
  is bound to none, and a role that reads it stops there (`why`); a scalar `select` reads only
  the operand it selects. -/
  | unknown (var : String) (w : Nat) (why : String) (loc : Loc)
  /-- KIR change 35: the issuing CTA's word of counter `ctr` (a 32-bit shared-memory word,
  one per CTA) is set to 0. -/
  | ctr_init (ctr : String) (loc : Loc)
  /-- KIR change 35: an atomic add of `n` (w=32, modulo 2^32) to counter `ctr`'s word in the
  CTA of rank `cta` of the cluster (`none`: the issuing CTA). -/
  | ctr_add (ctr : String) (n : Expr) (cta : Option Expr) (loc : Loc)
  /-- KIR change 35: a spin that reads the issuing CTA's word of counter `ctr` until
  `word cmp bound` (w=32) no longer holds. -/
  | ctr_wait (ctr : String) (cmp : CtrCmp) (bound : Expr) (loc : Loc)
  /-- KIR change 48: a `gstore` with `part`: each lane writes `part` bytes of one element
  (`part` below and dividing the tensor's `elem_bytes`); `offsets` count `part`-byte units
  from the tensor's start, so unit u is bytes [u * part mod elem_bytes, + part) of element
  ⌊u * part / elem_bytes⌋. -/
  | gstore_part (tensor : String) (offsets : TExpr) (mask : Option TExpr) (part : Nat)
      (nondet : Option (String × Bool)) (loc : Loc)
  deriving Repr, Inhabited

/-! ## Values (V KIR, KIR change 52)

A V KIR carries the kernel's data flow besides its control flow: register values as vectors
over the role's threads (lane `l` is thread `l` of the role, as the `range` lanes of the PTX
translation's tensor expressions), the loads and stores of data in global and shared memory,
warp shuffles. Layer 2 evaluates them symbolically (lean/KV/Val/). -/

/-- The format of a value (KIR change 52): a floating-point format, untyped bits `b`, signed
`s` or unsigned `u` integers of a width, or a predicate. -/
inductive VFmt where
  | f64 | f32 | tf32 | f16 | bf16 | e4m3 | e5m2 | e2m3 | e3m2 | e2m1 | ue8m0 | ue4m3
  | b (w : Nat) | s (w : Nat) | u (w : Nat)
  | pred
  deriving Repr, BEq, DecidableEq, Hashable, Inhabited

/-- The width of a value of the format, in bits (a register's or a memory element's). -/
def VFmt.width : VFmt → Nat
  | .f64 => 64 | .f32 | .tf32 => 32 | .f16 | .bf16 => 16
  | .e4m3 | .e5m2 | .ue8m0 | .ue4m3 => 8 | .e2m3 | .e3m2 => 6 | .e2m1 => 4
  | .b w | .s w | .u w => w
  | .pred => 1

/-- A floating-point instruction of a `VExpr.op` (KIR change 52): the IEEE operations with one
rounding (`add` .. `rcp`, `min`/`max` and their `.NaN` forms, `abs`, `neg`, `copysign`: its
second operand with the sign bit of its first, PTX's order) and the approximate ones (`ex2` ..
`divApprox`; `divFull` is `div.full`). -/
inductive VOp where
  | add | sub | mul | fma | div | sqrt | rcp | min | max | minNaN | maxNaN | abs | neg | copysign
  | ex2 | lg2 | rcpApprox | rsqrt | sqrtApprox | tanh | sin | cos | divApprox | divFull
  deriving Repr, BEq, DecidableEq, Hashable, Inhabited

/-- A rounding mode (`rna`: to nearest, ties away from zero). -/
inductive Rnd where
  | rn | rz | rm | rp | rna
  deriving Repr, BEq, DecidableEq, Hashable, Inhabited

/-- Saturation of a `cvt`: none, `.sat` (to [0, 1] for floats, the target range for integers) or
`.satfinite` (to the format's finite range). -/
inductive Sat where
  | none | sat | satfinite
  deriving Repr, BEq, DecidableEq, Hashable, Inhabited

/-- A comparison of `setp` on floats: ordered (`eq` .. `ge`: false if an operand is NaN),
unordered (`equ` .. `geu`: true if one is), `num` (neither is NaN), `nan` (one is). -/
inductive FCmp where
  | eq | ne | lt | le | gt | ge | equ | neu | ltu | leu | gtu | geu | num | nan
  deriving Repr, BEq, DecidableEq, Hashable, Inhabited

/-- An integer instruction on the bits of values (`VExpr.iop`), modulo 2^width of its format;
`mulhi`/`mulhiU`: the high half of the double-width product. -/
inductive IOp where
  | add | sub | mul | mulhi | mulhiU | and | or | xor | not | shl | lshr | ashr
  | smin | smax | umin | umax
  deriving Repr, BEq, DecidableEq, Hashable, Inhabited

/-- A reduction of a `vred` (an atomic or `red` on data). -/
inductive VRed where
  | add | min | max
  deriving Repr, BEq, DecidableEq, Hashable, Inhabited

/-- Where a value access goes: a global tensor (element offsets) or a shared-memory symbol
(byte offsets). -/
inductive VSpace where
  | global | shared
  deriving Repr, BEq, DecidableEq, Hashable, Inhabited

/-- A value expression (KIR change 52): one value per lane of the role; `fmt` is the result's
format. `int` is the integer lanes of a tensor expression as bits of `fmt` (two's complement
in its width); `const` the bits of a constant in every lane; `op` a floating-point
instruction on operands of format `fmt` (`rnd` none: `rn` on an `add`, `sub` or `mul`, no
rounding on the others, references/kir.md "Values"; `contract`: a `mul`, `add` or `sub`
without a rounding modifier, which ptxas may fuse into an `fma`); `cvt` the conversion of `a`
(its own format) to `fmt` (`rnd` none: one that does not round, or between equal formats the
value itself); `cmp` a `pred` from two values of one float format (`b` none: a unary test,
`num`/`nan` of one value); `sel` takes `a` where the `pred` `c` holds, else `b`; `bits`
reinterprets `a`'s bits (same width); `iop` an integer instruction on values of integer format
`fmt`; `pack` concatenates its parts' bits, the first lowest; `extract` bits `[lo, lo + width)`
of `a`; `undef` a value the program never defined. -/
inductive VExpr where
  | var (name : String) (fmt : VFmt)
  | const (bits : Nat) (fmt : VFmt)
  | int (t : TExpr) (fmt : VFmt)
  | op (o : VOp) (args : List VExpr) (rnd : Option Rnd) (ftz : Bool) (sat : Bool) (contract : Bool) (fmt : VFmt)
  | cvt (a : VExpr) (rnd : Option Rnd) (sa : Sat) (relu : Bool) (fmt : VFmt)
  | cmp (o : FCmp) (a : VExpr) (b : Option VExpr) (fmt : VFmt)
  | sel (c a b : VExpr) (fmt : VFmt)
  | bits (a : VExpr) (fmt : VFmt)
  | iop (o : IOp) (args : List VExpr) (fmt : VFmt)
  | pack (parts : List VExpr) (fmt : VFmt)
  | extract (a : VExpr) (lo : Nat) (fmt : VFmt)
  | undef (fmt : VFmt)
  deriving Repr, Inhabited

/-- A value instruction of a V KIR (KIR change 52), each a statement of its own (KIR `op`
`vlet`, `vload`, `vstore`, `vred`, `vshfl`):
* `vlet var v`: every lane's `var` := its value of `v`.
* `vload space name offsets mask fmt var other`: each lane where `mask` holds (none: every lane)
  reads the `fmt` element at its offset (`global`: element offset in tensor `name`; `shared`:
  byte offset in symbol `name`) into `var`; the other lanes take `other` (none: `var`'s value
  before, `undef` if it had none).
* `vstore space name offsets mask v`: each lane where `mask` holds writes its value of `v`.
* `vred space name offsets mask o v var`: each such lane reduces its value of `v` into the
  element (an atomic `o`, PTX's `red`: an `f32` `add` flushes subnormals on global memory,
  references/kir.md "Values"); `var` (if any) receives the element's value before it.
* `vshfl var v src valid`: lane `l` takes `v` of lane `32 ⌊l / 32⌋ + src[l]` of its warp where
  `valid` holds (none: every lane), else its own `v` (`shfl.sync`). -/
inductive VInstr where
  | vlet (var : String) (v : VExpr)
  | vload (space : VSpace) (name : String) (offsets : TExpr) (mask : Option TExpr) (fmt : VFmt)
      (var : String) (other : Option VExpr)
  | vstore (space : VSpace) (name : String) (offsets : TExpr) (mask : Option TExpr) (v : VExpr)
  | vred (space : VSpace) (name : String) (offsets : TExpr) (mask : Option TExpr) (o : VRed) (v : VExpr)
      (var : Option String)
  | vshfl (var : String) (v : VExpr) (src : TExpr) (valid : Option TExpr)
  deriving Repr, Inhabited

inductive Stmt where
  /-- `var := expr`. A lazy one (KIR change 42) has no effect at the `let`: the first read of
  `var` evaluates `expr` with the values its variables had at the `let`, its events and its
  failure happen at that read, and later reads see its value (Eval.lean `forceLazy`). -/
  | «let» (var : String) (expr : Expr) (lazy : Bool) (loc : Loc)
  | «for» (var : String) (lb ub step : Expr) (body : List Stmt) (loc : Loc)
  | «while» (cond : Expr) (body : List Stmt) (max_iters : Nat) (loc : Loc)
  | «if» (cond : Expr) («then» «else» : List Stmt) (loc : Loc)
  | event (ev : Event)
  | assert (cond : Expr) (msg : String) (loc : Loc)
  /-- A model assumption the frontend could not prove statically (KIR change 16): false on
  an input, the role stops there as at an out-of-bounds metadata load (Eval.lean). -/
  | assume (cond : Expr) (msg : String) (loc : Loc)
  /-- A value instruction (V KIR only, KIR change 52). -/
  | val (i : VInstr) (loc : Loc)
  deriving Repr, Inhabited

inductive TensorKind where
  | global | desc
  deriving Repr, BEq, DecidableEq, Inhabited

inductive TensorRole where
  | input | output | workspace
  deriving Repr, DecidableEq, Inhabited

/-- Rows of dim `dim` split into segments `[offsets[z], offsets[z+1])`; the segment of an
access is the value of work field `per` at the time of the access. -/
structure Segments where
  dim : Nat
  offsets : String
  per : String
  deriving Repr, Inhabited

structure Tensor where
  name : String
  kind : TensorKind
  elem_bytes : Nat
  shape : List Expr
  strides : List Expr
  segments : Option Segments
  role : TensorRole
  metadata : Bool
  /-- TMA box extents (`desc` only; `[]` for `global`). -/
  box : List Nat
  /-- A sync tensor's word width in bits (32 or 64; KIR change 18): every element is a sync
  word, accessed only by sync events. `none`: a data tensor. -/
  sync : Option Nat := none
  /-- KIR change 41: a metadata tensor the launch may also write or synchronize on (a sync
  tensor too): the elements its `load`s read must be ones no write or sync event of any CTA
  touches (`checkMetaWritten`), else no spec is decided on the input. -/
  metadataWritten : Bool := false
  /-- KIR change 50: the elements [lo, hi) of the tensor's recorded storage around its base
  (host Exprs). P0-1 takes a read of an element outside the tensor but inside them as in
  bounds (with a note); every other spec keeps the tensor's own elements. -/
  alloc : Option (Expr × Expr) := none
  deriving Repr, Inhabited

structure Barrier where
  name : String
  count : Expr
  num : Expr
  /-- KIR change 25: the shared-memory symbol of the array and the byte offset of its slot 0
  (`none`: not given). An index out of the array's range addresses byte offset `off + 8 i` of
  the symbol: the slot of the array of that symbol that holds it (`slotOf`). -/
  place : Option (String × Nat) := none
  deriving Repr, Inhabited

structure Role where
  name : String
  warps : Nat
  threads_per_issue : Nat
  body : List Stmt
  /-- KIR change 17: the role this one is a part of (the P1 pass splits a role by warps), or
  empty. P0 reads the threads of a role as running in lockstep (references/specs.md, the
  ledger); the handoff checks read the parts of one role so. -/
  group : String := ""
  deriving Repr

inductive IntType where
  | i1 | i32 | i64
  deriving Repr

def IntType.width : IntType → Nat
  | .i1 => 1 | .i32 => 32 | .i64 => 64

structure Param where
  name : String
  type : IntType
  deriving Repr

inductive Ir where
  | ttgir | «cute-mlir» | ptx
  deriving Repr

/-- KIR change 38: every claim variable's aliases (alias, claim variable; a claim variable is
its own alias) and the named barriers private to a role or to the parts of a split role (role
index, id: every event on the id is a `bar.sync` of those roles with a count of their threads). -/
structure TicketInfo where
  aliases : List (String × String)
  privateBars : List (Nat × Int)
  /-- No outcome branch holds an event on another CTA, an mbarrier event or a take of a tagged
  word, so what a CTA's outcome branches do reaches no other CTA and reads nothing another CTA's
  branch stores (the certificate of a P1 KIR needs it). -/
  localOutcomes : Bool := false
  /-- No outcome branch holds a named-barrier event: in a cluster, one would order the CTA's
  roles only when the branch runs, and through remote arrives before and after it another
  CTA's events (the per-CTA certificate of a clustered P1 KIR needs it). -/
  syncFreeOutcomes : Bool := false
  deriving Repr

/-- The KIR top level without `case` (inputs are passed to the checker separately). -/
structure Kernel where
  kir_version : Nat
  kernel : String
  source : String
  ir : Ir
  grid : List Expr
  params : List Param
  tensors : List Tensor
  barriers : List Barrier
  roles : List Role
  /-- The TMEM allocation of a P1 KIR (`none` for a P0 KIR). -/
  tmem : Option TmemInfo := none
  /-- Thread-block cluster dims (x, y, z): consecutive CTAs form a cluster; `[1, 1, 1]`
  without clusters. -/
  cluster : List Nat := [1, 1, 1]
  /-- P1-2 KIRs: the CTA's thread count, idle warps included (KIR change 15). -/
  cta_threads : Option Nat := none
  /-- A P0-6 witness KIR (KIR change 23): one execution the model admits, in which the values
  a spin accepted are those of the stores its test accepts and claims take the representative
  schedule; Eval.lean `evalWitness` evaluates it, and only its certain findings count. -/
  witness : Bool := false
  /-- A P1 KIR (top-level `tmem` or `p1`; KIR changes 10, 15): its evaluation stops at a model
  limit where an `mbarrier.inval` ends a slot another role uses (KIR change 33, Eval.lean
  `sharedLifetime`). -/
  p1 : Bool := false

  /-- KIR change 29: the KIR's `spins` (spins on shared memory the translation dropped) is
  present: synchronization the role traces do not show, so Eval.lean's `claimQuiet` counts
  no claim as quiet. -/
  spins : Bool := false
  /-- KIR change 38: the static part of the ticket certificate (frontend/tickets.py), present
  when every claim of a KIR with representative claims is a ticket whose outcome reaches only
  its own branches; else `ticketsWhy` says why not. -/
  tickets : Option TicketInfo := none
  ticketsWhy : String := ""
  /-- A P0 KIR whose case asks for the P2 determinism specs (KIR change 51). -/
  determinism : Bool := false
  /-- A V KIR (KIR change 52): its roles carry value instructions, and Layer 2 decides the value
  specs on it. -/
  values : Bool := false
  deriving Repr

/-- P0-3 target region of one output tensor: rows of its segment dim (dim 0 without
segments), all other coordinates. `rows` ranges are half-open `[lo, hi)`. `unchecked` is
the explicit opt-out: P0-3 checks nothing for the tensor and reports a note. -/
inductive Intended where
  | all_rows_of_segments
  | all
  | rows (ranges : List (Nat × Nat))
  | unchecked
  deriving Repr

structure Input where
  name : String
  params : List (String × Int)
  grid : Option (List Nat)
  metadata : List (String × Array Int)
  flags : List (String × Bool)
  shapes : List (String × List Nat)
  intended_writes : List (String × Intended)
  /-- The case's `elision_flags`: host-selected flags that select a mask-elided fast path. -/
  elision_flags : List String
  /-- Co-resident CTAs of the launch and, for a cluster launch, co-resident clusters (KIR
  change 18, the occupancy model of the dump); `none`: unknown. -/
  capacity : Option (Nat × Option Nat) := none
  /-- Groups of CTAs (linear indices) that synchronize outside the model, e.g. through a
  protocol region (KIR change 18): each reaches the others (`claimTurnsFeasible`). -/
  syncGroups : List (List Nat) := []
  /-- Written tensors whose bytes are another written tensor's on this input (KIR change 31):
  (view, tensor, k), the view's element o is the tensor's element o + k (P0-3 counts the
  writes of both in the tensor's coverage). -/
  views : List (String × String × Int) := []
  /-- Views the input names `unchecked` (KIR change 31, a view's "unchecked"): their writes
  count where they land in their tensor's intended region, their other writes are not
  checked. -/
  uncheckedViews : List String := []
  /-- P2-2 (KIR change 51): the reference schedule input of a CLC schedule input other than
  its group's first (frontend/kir.py `sched_refs`). -/
  schedRef : Option Input := none
  deriving Repr

/-- The elision flags this input sets, e.g. `["FULL_TILES"]`: if any, the compiled variant
is the mask-elided fast path, and its P0-1/P0-3 violations are P0-5's (references/specs.md). -/
def Input.elisions (i : Input) : List String := i.elision_flags.filter fun f => i.flags.contains (f, true)

end KV
