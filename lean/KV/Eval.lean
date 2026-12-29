/-
Copyright (c) Meta Platforms, Inc. and affiliates.

This source code is licensed under the MIT license found in the
LICENSE file in the root directory of this source tree.
-/

/-
KIR evaluator: runs every role of every program instance (CTA) on one concrete `Input`
and returns one event trace per (CTA, role).

* Integer semantics are exact `BitVec` semantics at the node width. A node marked `addr`
  whose result differs from the result on unbounded integers records an `overflow` event:
  a `bin` add/sub/mul/shl that wraps (signed reading) or a lossy `trunc`; for tensor
  expressions one event per node evaluation (first offending lane). In the offsets of a
  masked global access only the lanes whose value the access uses count (`evalTExprC`): a
  lane the mask turns off, a lane of a `select` arm its condition does not choose, and the
  scalar operand of a `splat` none of whose lanes count (`Ctx.quiet`).
* A metadata `load` whose index lies outside the tensor's extents records a `metaOob`
  event (a P0-1 violation) and stops its role: its later events depend on the unknown value
  read. The other roles and CTAs run to completion (roles share no values). An `assume`
  whose condition is false (KIR change 16: a model assumption the frontend could not prove
  statically, false on this input) stops its role the same way, without an event; the
  trace records why it stopped (`StopWhy`).
* Verdict errors (evaluation stops: every spec's theorem is refuted), each of a kind
  (`ErrKind`, references/specs.md "Evaluation errors"). `kernel`, a certain error of the
  kernel or its host on the input, so every spec FAILs: a failed device `assert`, an mbarrier
  event of a role on a slot it invalidated and has not initialized again (a `bar_init` after the
  inval starts the slot's next lifetime, `Slot.life`, KIR change 33) or a second `inval` of it
  (KIR change 26), a barrier
  index out of range (with a `place`, KIR change 25: whose address no mbarrier array of the
  symbol holds; one that another array holds is that array's slot, `slotOf`), a `for` that
  starts below its upper bound with a step that is not
  positive (it never ends; with no trips it runs nothing), a negative grid dimension, a
  grid the cluster dims do not divide, an event naming a CTA outside the cluster.
  `limit`, a known limit of the model, so no spec is decided and it is not an error: a slot
  some role invalidates that another role also names, if it is initialized more than once or
  in a P1 KIR (`sharedLifetime`, KIR change 33); division or remainder by zero (in a tensor expression on any lane, masked or not; the
  GPU computes an unspecified value, which the kernel may never use). `unexpected`, the
  case or LKV needs a fix, so no spec is decided and it is an ERROR: `while` exceeding
  `max_iters` (a hang of the kernel, or a budget too small for the input), an in-extent
  metadata `load` at a negative offset or one the input gives no value for, a negative
  `expect_tx` or `complete_tx` byte count (PTX transaction counts are unsigned); in the host
  setup a negative barrier `num` and a segmented global tensor whose strides overlap
  (rows of offsets undefined); and IR inconsistencies (width mismatch, unbound variable,
  unknown tensor/barrier) that `frontend/kir.py` should already have rejected.
* Variables: one environment per role, params pre-bound; `let` assigns. A lazy `let` (KIR
  change 42) assigns at the first read of its variable instead: the expression evaluated
  with the values its variables had at the `let` (`forceLazy`), its events (their loc the
  `let`'s) and its failure raised at that read; never read, it has no effect. Host-side Exprs
  (grid, extents, strides, barrier sizes) see only params and record no events (an `addr`
  wrap in them is dropped: `hostInts` keeps only the values).
* Integer readings of event fields, offsets and coordinates are signed for wide values
  and 0/1 for i1 values.
* `work` is dynamic: the fields of the role's last executed `work` event.
* A scalar `select` evaluates its condition, then only the operand it chooses: wraps and
  metadata loads in the other one are dead. The frontends lower a masked scalar load as
  `select(mask, load(T, [select(mask, off, 0)]), other)`, so a disabled load reads nothing;
  the access itself is also a `gload` event, which P0-1 checks. A tensor `select`
  evaluates both operands on every lane.
* Roles run independently; specs only use per-role order and per-CTA (per-cluster) totals,
  so no interleaving is explored. The CTAs are evaluated in parallel, in runs of consecutive
  CTAs (with asynchronous handoff puts: of consecutive clusters), each run in a thread of its
  own on its own copy of the host (`evalAll`, `evalAllAsync`; `parMapDedicated`, whose value is
  `Array.map`'s; `Host.copy`, equal to the host); the first error in CTA order stands, as in a
  loop.
  A run with sync tensors evaluates its passes one after another (`evalSyncPasses`), the CTAs of
  each in parallel: they read only the stores and claimers of the previous pass.
* Cost: the `BitVec` operations are KV/BV.lean's, which do not compute `2 ^ w` per operation
  (each proved equal to the core one: `binBV_eq`, `wraps_eq`, `cmpBV_eq`, `bvInt_eq`), and the
  lane loops of tensor expressions and masks build no per-lane state (`mapBin`, `cmpLanes`,
  `bcastData`, `maskedVals`; tests/lean/fast_paths.lean and KV/SelfCheck.lean compare them
  with the loops they replace, `mapBinRef`, the zips, `bcastDataRef`). The offsets and mask of
  a global access come from their affine form and a box of lanes, without a lane loop per node,
  when they have one whose lanes stay in their widths' signed ranges (`affineOffsets`,
  `maskBox`; KV/SelfCheck.lean compares them with the lane loops).
* Clusters (`Kernel.cluster`): consecutive CTAs form a cluster, a CTA's rank in it is
  `x % cx + (y % cy) * cx + (z % cz) * cx * cy`. A barrier event names a slot of a CTA of its
  cluster by rank (`Slot.cta`); a rank outside the cluster is a kernel error (PTX: undefined),
  and so is a grid that the cluster dims do not divide (the launch fails).
-/
import Std.Data.HashMap
import KV.IR
import KV.BV
import KV.Copy
import KV.Offs

namespace KV

/-! ## Values -/

/-- A KIR scalar: a bit vector together with its width. -/
structure Val where
  w : Nat
  bv : BitVec w

/-- Integer reading: signed for `w ≥ 2`, 0/1 for i1. -/
def bvInt {w : Nat} (b : BitVec w) : Int := if w = 1 then b.toNat else BV.toInt b

theorem bvInt_eq {w : Nat} (b : BitVec w) : bvInt b = if w = 1 then (b.toNat : Int) else b.toInt := by
  simp [bvInt, BV.toInt_eq]

def Val.int (v : Val) : Int := bvInt v.bv

/-- A tensor value: row-major data of shape `shape`. -/
structure TVal where
  w : Nat
  shape : List Nat
  data : Array (BitVec w)

def numel (shape : List Nat) : Nat := shape.foldl (· * ·) 1

/-- `xs.map f` with the elements computed in parallel tasks (`parMap_eq`): independent CTAs,
cluster ledgers, the CTAs of P0-1's decision and issue lists. `Task.spawn fn` is `⟨fn ()⟩`, so
the value is the map's; lean's `-j` bounds the threads (scripts/run_lean_check.sh). -/
def parMap {α β : Type} (f : α → β) (xs : Array α) : Array β :=
  (xs.map fun x => Task.spawn fun _ => f x).map Task.get

theorem parMap_eq {α β : Type} (f : α → β) (xs : Array α) : parMap f xs = xs.map f := by
  simp only [parMap, Array.map_map]
  rfl

/-- `parMap` with a thread of its own per element (`Task.Priority.dedicated`), for a few elements
of long work: `parMap`'s tasks share lean's worker pool, of which only a few workers took them
inside `#lkv_check`. -/
def parMapDedicated {α β : Type} (f : α → β) (xs : Array α) : Array β :=
  (xs.map fun x => Task.spawn (prio := .dedicated) fun _ => f x).map Task.get

theorem parMapDedicated_eq {α β : Type} (f : α → β) (xs : Array α) : parMapDedicated f xs = xs.map f := by
  simp only [parMapDedicated, Array.map_map]
  rfl

/-- `parMap` for elements whose work waits on parallel tasks of its own, more than once: at most
16 elements on threads of their own (`parMapDedicated`), so that no worker of lean's pool waits on
tasks queued behind it; more in the pool (`parMapFew_eq`). -/
def parMapFew {α β : Type} (f : α → β) (xs : Array α) : Array β :=
  if xs.size ≤ 16 then parMapDedicated f xs else parMap f xs

theorem parMapFew_eq {α β : Type} (f : α → β) (xs : Array α) : parMapFew f xs = xs.map f := by
  unfold parMapFew
  split <;> simp only [parMapDedicated_eq, parMap_eq]

theorem decide_forall_mem {α : Type} (xs : Array α) (P : α → Prop) [DecidablePred P] :
    decide (∀ x ∈ xs, P x) = (xs.map fun x => decide (P x)).all id := by
  rw [Array.all_map, Bool.eq_iff_iff, Array.all_eq_true']
  simp

theorem foldl_append_list {β γ : Type} (xs : List β) (F : β → Array γ) (acc : Array γ) :
    xs.foldl (fun acc x => acc ++ F x) acc = acc ++ xs.foldl (fun acc x => acc ++ F x) #[] := by
  induction xs generalizing acc with
  | nil => simp
  | cons x rest ih =>
    simp only [List.foldl_cons]
    rw [ih (acc ++ F x), ih (#[] ++ F x)]
    simp [Array.append_assoc]

/-- An appending fold from `acc` is `acc` followed by the fold from empty. -/
theorem foldl_append {β γ : Type} (xs : Array β) (F : β → Array γ) (acc : Array γ) :
    xs.foldl (fun acc x => acc ++ F x) acc = acc ++ xs.foldl (fun acc x => acc ++ F x) #[] := by
  rw [← Array.foldl_toList, ← Array.foldl_toList]
  exact foldl_append_list xs.toList F acc

/-- `o` with `BitVec` semantics (the core operations: `binBVRef`); `none` on division/remainder
by zero. Shift amounts are clamped to `w`, which leaves the `BitVec` result unchanged and keeps
it cheap. -/
def binBVRef {w : Nat} (o : BinOp) (a b : BitVec w) : Option (BitVec w) :=
  let sh := min b.toNat w
  match o with
  | .add => some (a + b)
  | .sub => some (a - b)
  | .mul => some (a * b)
  | .sdiv => if b = 0 then none else some (a.sdiv b)
  | .udiv => if b = 0 then none else some (a / b)
  | .srem => if b = 0 then none else some (a.srem b)
  | .urem => if b = 0 then none else some (a % b)
  | .shl => some (a <<< sh)
  | .ashr => some (a.sshiftRight sh)
  | .lshr => some (a >>> sh)
  | .and => some (a &&& b)
  | .or => some (a ||| b)
  | .xor => some (a ^^^ b)
  | .smin => some (if a.slt b then a else b)
  | .smax => some (if a.slt b then b else a)
  | .umin => some (if a.ult b then a else b)
  | .umax => some (if a.ult b then b else a)

/-- `binBVRef` without computing `2 ^ w` per operation (KV/BV.lean; `binBV_eq`). Inlined: the
evaluator's loops then build no `Option` per lane. -/
@[inline] def binBV {w : Nat} (o : BinOp) (a b : BitVec w) : Option (BitVec w) :=
  let sh := min b.toNat w
  match o with
  | .add => some (BV.add a b)
  | .sub => some (BV.sub a b)
  | .mul => some (BV.mul a b)
  | .sdiv => if b = 0 then none else some (a.sdiv b)
  | .udiv => if b = 0 then none else some (a / b)
  | .srem => if b = 0 then none else some (a.srem b)
  | .urem => if b = 0 then none else some (a % b)
  | .shl => some (BV.shl a sh)
  | .ashr => some (BV.sshiftRight a sh)
  | .lshr => some (a >>> sh)
  | .and => some (a &&& b)
  | .or => some (a ||| b)
  | .xor => some (a ^^^ b)
  | .smin => some (if BV.slt a b then a else b)
  | .smax => some (if BV.slt a b then b else a)
  | .umin => some (if a.ult b then a else b)
  | .umax => some (if a.ult b then b else a)

theorem binBV_eq {w : Nat} (o : BinOp) (a b : BitVec w) : binBV o a b = binBVRef o a b := by
  cases o <;> simp [binBV, binBVRef, BV.add_eq, BV.sub_eq, BV.mul_eq, BV.shl_eq,
    BV.sshiftRight_eq, BV.slt_eq]

/-! ## Shrunk constants (P0-1 overflow)

LLVM clears the bits of a constant that no use demands: when only the low `d` bits of
`x + c` matter (it is shifted left by `w - d` at width `w`, or multiplied by `2^(w-d)`), a
negative `c` is written as `c mod 2^d`, with bits `d..w-1` clear and bit `d - 1` set, which is
the same value of the shift's result. The shift may then wrap where the source's does not:
`(x + 16776704) << 8` for the source's `(x - 512) * 256`, x = 512. A wrap of such a shift is not
certain if one of the representatives of its operand modulo `2^d` that the shrunk constants
allow shifts without one. The constants are found through the operand's expression and the
`let`s that bind its variables, at any depth of the role's code (a PTX translation binds
`x + c` and the selects of constants LLVM makes for a table of offsets to variables); where
that search needs more than 256 variables followed, the wrap is not certain either. -/

/-- The constant `v` at width `w` looks shrunk to `d` demanded bits: bits `d..w-1` clear and bit
`d - 1` set (`v - 2^d` in the source). -/
def shrunkConst (d w : Nat) (v : Int) : Bool :=
  0 < d && d < w && (let u := v % 2 ^ w; 2 ^ (d - 1) ≤ u && u < 2 ^ d)

/-- The expressions the `let`s of `ss` bind each variable to (each of them, for a variable
several `let`s bind). -/
partial def letDefs (ss : List Stmt) (m : Std.HashMap String (List Expr) := {}) :
    Std.HashMap String (List Expr) :=
  ss.foldl (fun m s => match s with
    | .«let» x e _ _ => m.insert x (e :: m.getD x [])
    | .«for» _ _ _ _ body _ | .«while» _ body _ _ => letDefs body m
    | .«if» _ t e _ => letDefs e (letDefs t m)
    | _ => m) m

/-- `shrunkIn` with a budget (the state: the variables left to follow, and whether one was
left unfollowed for want of it). -/
partial def shrunkInB (d : Nat) (defs : Std.HashMap String (List Expr)) : Expr → StateM (Nat × Bool) Nat
  | .const v w => pure (if shrunkConst d w v then 1 else 0)
  | .var x _ => do
    if (← get).1 = 0 then
      modify fun (n, _) => (n, true)
      return 0
    modify fun (n, out) => (n - 1, out)
    (defs.getD x []).foldlM (fun n e => return max n (← shrunkInB d defs e)) 0
  | .bin .add a b _ _ | .bin .sub a b _ _ => return (← shrunkInB d defs a) + (← shrunkInB d defs b)
  | .select _ a b _ => return max (← shrunkInB d defs a) (← shrunkInB d defs b)
  | _ => pure 0

/-- The most shrunk constants (`shrunkConst d`) that an evaluation of `e` adds into its value,
through `add`, `sub`, the chosen operand of a `select` and the `let`s that bind its variables
(`defs`, the role's `letDefs`: the most of a variable's `let`s), or `none` where that needs more
than 256 variables followed (a constant may lie past them: a wrap is then not certain). -/
def shrunkIn (d : Nat) (e : Expr) (defs : Std.HashMap String (List Expr) := {}) : Option Nat :=
  let (n, _, out) := (shrunkInB d defs e).run (256, false)
  if out then none else some n

/-- `shrunkIn` of a tensor expression (its shape operations are transparent). -/
def tShrunkIn (d : Nat) (defs : Std.HashMap String (List Expr) := {}) : TExpr → Option Nat
  | .full v _ w => some (if shrunkConst d w v then 1 else 0)
  | .splat a _ _ => shrunkIn d a defs
  | .bcast a _ _ _ | .expand a _ _ _ => tShrunkIn d defs a
  | .bin .add a b _ _ _ | .bin .sub a b _ _ _ => return (← tShrunkIn d defs a) + (← tShrunkIn d defs b)
  | .select _ a b _ _ => return max (← tShrunkIn d defs a) (← tShrunkIn d defs b)
  | _ => some 0

/-! ## Zero-extended terms (P0-1 lossy trunc)

Where every use of a value reads only its low `w` bits (LLVM truncates it to `w` bits), LLVM
may widen a `w`-bit term of it with a zero extension although the source's term is signed: the
wide value then carries `2^w` for each such term that is negative, and the truncation drops
exactly that, so it is lossy where the source computes in `w` bits without a wrap (a 64-bit
induction variable plus `zext(base)` for the source's 32-bit `base + i`, `base` negative). A
lossy truncation of such a value is not certain if one of the representatives `x - j 2^w`
that its zero-extended terms allow fits in `w` bits. -/

/-- The width of an expression's value. -/
def Expr.wd : Expr → Nat
  | .const _ w | .var _ w | .pid _ w | .nprog _ w | .bin _ _ _ w _ | .cmp _ _ _ w
  | .select _ _ _ w | .ext _ _ w | .trunc _ w _ | .load _ _ w => w

/-- The width of a tensor expression's lanes. -/
def TExpr.wd : TExpr → Nat
  | .range _ _ _ w | .splat _ _ w | .bcast _ _ _ w | .expand _ _ _ w | .bin _ _ _ _ w _
  | .cmp _ _ _ _ w | .select _ _ _ _ w | .full _ _ w | .ext _ _ _ w | .trunc _ _ w _ => w

/-- The most zero extensions from `w` bits that an evaluation of `e` adds into its value,
through `add` and the chosen operand of a `select`. -/
def zextIn (w : Nat) : Expr → Nat
  | .ext false a _ => if a.wd = w then 1 else 0
  | .bin .add a b _ _ => zextIn w a + zextIn w b
  | .select _ a b _ => max (zextIn w a) (zextIn w b)
  | _ => 0

/-- `zextIn` of a tensor expression (its shape operations are transparent). -/
def tZextIn (w : Nat) : TExpr → Nat
  | .ext false a _ _ => if a.wd = w then 1 else 0
  | .splat a _ _ => zextIn w a
  | .bcast a _ _ _ | .expand a _ _ _ => tZextIn w a
  | .bin .add a b _ _ _ => tZextIn w a + tZextIn w b
  | .select _ a b _ _ => max (tZextIn w a) (tZextIn w b)
  | _ => 0

/-- A lossy truncation to `w` bits of the value `x` (signed reading) that adds `n` zero-extended
`w`-bit terms (`zextIn w`): some representative `x - j 2^w`, `1 ≤ j ≤ n`, fits in `w` bits, so
the source's value may. -/
def zextFits (w n : Nat) (x : Int) : Bool :=
  (List.range n).any fun j =>
    let r := x - (j + 1) * 2 ^ w
    decide (r + 2 ^ (w - 1) ≥ 0) && decide (r < 2 ^ (w - 1))

/-- The shift `k` (`0 < k < w`) of `shl(a, k)` or `mul` by `2^k` with a constant operand, and
whether the shifted operand is the left one. -/
def shiftOf (o : BinOp) (bk ak : Option Int) (w : Nat) : Option (Nat × Bool) :=
  let pow (v : Int) : Option Nat := (List.range w).find? fun k => 0 < k && (2 : Int) ^ k = v
  match o, bk, ak with
  | .shl, some k, _ => if 0 < k && k < w then some (k.toNat, true) else none
  | .mul, some v, _ => (pow v).map (·, true)
  | .mul, none, some v => (pow v).map (·, false)
  | _, _, _ => none

/-- The expression reads the CTA's program id or the grid's size (`pid`, `nprog`): a KIR
barrier count that does has one value per CTA (KIR change 49). -/
def Expr.readsCta : Expr → Bool
  | .pid .. | .nprog .. => true
  | .bin _ a b _ _ | .cmp _ a b _ => a.readsCta || b.readsCta
  | .select c a b _ => c.readsCta || a.readsCta || b.readsCta
  | .ext _ a _ | .trunc a _ _ => a.readsCta
  | .const .. | .var .. | .load .. => false  -- (no barrier count reads a tensor: readsLoad)

/-- The expression reads a metadata tensor (`load`): no KIR barrier count does. -/
def Expr.readsLoad : Expr → Bool
  | .load .. => true
  | .bin _ a b _ _ | .cmp _ a b _ => a.readsLoad || b.readsLoad
  | .select c a b _ => c.readsLoad || a.readsLoad || b.readsLoad
  | .ext _ a _ | .trunc a _ _ => a.readsLoad
  | .const .. | .var .. | .pid .. | .nprog .. => false

/-- The constant of a scalar or tensor constant expression. -/
def Expr.constOf : Expr → Option Int
  | .const v _ => some v
  | _ => none

def TExpr.constOf : TExpr → Option Int
  | .full v _ _ => some v
  | .splat a _ _ => a.constOf
  | _ => none

/-- A wrap of a shift by `k` at width `w` whose operand has value `x` and adds `n` shrunk
constants (`shrunkIn (w - k)`): some representative `x - j 2^(w-k)`, `1 ≤ j ≤ n`, shifts by `k`
without a wrap, so the source may have had none. -/
def shrunkFits (w k n : Nat) (x : Int) : Bool :=
  (List.range n).any fun j =>
    let r := (x - (j + 1) * 2 ^ (w - k)) * 2 ^ k
    decide (r + 2 ^ (w - 1) ≥ 0) && decide (r < 2 ^ (w - 1))

/-- Signed wrap: the `w`-bit result `r` of add/sub/mul/shl differs from the integer result
(a shift by `w` or more bits wraps unless `a = 0`). -/
def wrapsRef {w : Nat} (o : BinOp) (a b r : BitVec w) : Bool :=
  match o with
  -- add / sub by the sign rule (the same test as `r.toInt != a.toInt ± b.toInt`, without the
  -- big integers 2^w that dominated the evaluation of address vectors)
  | .add => a.msb == b.msb && r.msb != a.msb
  | .sub => a.msb != b.msb && r.msb != a.msb
  | .mul => r.toInt != a.toInt * b.toInt
  | .shl => r.toInt != a.toInt * 2 ^ min b.toNat w
  | _ => false

/-- `wrapsRef` without computing `2 ^ w` (KV/BV.lean; `wraps_eq`). -/
@[inline] def wraps {w : Nat} (o : BinOp) (a b r : BitVec w) : Bool :=
  match o with
  | .add => BV.msb a == BV.msb b && BV.msb r != BV.msb a
  | .sub => BV.msb a != BV.msb b && BV.msb r != BV.msb a
  | .mul => BV.toInt r != BV.toInt a * BV.toInt b
  | .shl => BV.toInt r != BV.toInt a * 2 ^ min b.toNat w
  | _ => false

theorem wraps_eq {w : Nat} (o : BinOp) (a b r : BitVec w) : wraps o a b r = wrapsRef o a b r := by
  cases o <;> simp [wraps, wrapsRef, BV.msb_eq, BV.toInt_eq]

/-- Lossy truncation: the `w`-bit value `r = trunc a` reads as a different integer. -/
def truncLoses {v w : Nat} (a : BitVec v) (r : BitVec w) : Bool := bvInt r != bvInt a

/-- `o` on `BitVec`s (signed comparisons through `BV.toInt`: `cmpBV_eq`). -/
@[inline] def cmpBV {w : Nat} (o : CmpOp) (a b : BitVec w) : Bool :=
  match o with
  | .eq => a == b
  | .ne => a != b
  | .slt => BV.slt a b
  | .sle => BV.sle a b
  | .sgt => BV.slt b a
  | .sge => BV.sle b a
  | .ult => a.ult b
  | .ule => a.ule b
  | .ugt => b.ult a
  | .uge => b.ule a

theorem cmpBV_eq {w : Nat} (o : CmpOp) (a b : BitVec w) : cmpBV o a b =
    match o with
    | .eq => a == b | .ne => a != b | .slt => a.slt b | .sle => a.sle b | .sgt => b.slt a
    | .sge => b.sle a | .ult => a.ult b | .ule => a.ule b | .ugt => b.ult a | .uge => b.ule a := by
  cases o <;> simp [cmpBV, BV.slt_eq, BV.sle_eq]

def ofBool (c : Bool) : BitVec 1 := if c then 1 else 0

/-! ## Per-input host state -/

structure TensorInfo where
  decl : Tensor
  /-- Effective extents: `Input.shapes` if given, else the evaluated `shape` Exprs. -/
  shape : Array Int
  strides : Array Int
  /-- Contents of a metadata tensor (flat buffer indexed by `strides`), else `#[]`. -/
  contents : Array Int
  /-- The strides of dims with more than one coordinate that are larger than the row dim's
  (segment dim, else dim 0), largest first; see `TensorInfo.rowOf`. -/
  rowOuter : Array Int
  /-- Dims with more than one coordinate, largest stride first. -/
  order : Array Nat
  /-- The strides do not overlap: every dim of `order` has a positive stride larger than
  the span of the other dims with a smaller or equal stride, so an element offset has
  unique coordinates (`TensorInfo.isElem`). -/
  exact : Bool
  /-- KIR change 50: the elements [lo, hi) of its recorded storage (`Tensor.alloc`
  evaluated), else `none`. -/
  storage : Option (Int × Int) := none
  deriving Inhabited

/-- Lowest and highest element offset of the tensor; `none` if it has no elements. -/
def TensorInfo.span (t : TensorInfo) : Option (Int × Int) :=
  if t.shape.any (· ≤ 0) then none
  else some ((t.shape.zip t.strides).foldl (fun (lo, hi) (n, s) =>
    (lo + min 0 ((n - 1) * s), hi + max 0 ((n - 1) * s))) (0, 0))

/-- `o` is `Σ c_i * strides[i]` for coordinates `0 ≤ c_i < shape[i]`, read off greedily
from the largest stride down; exact when `t.exact`. -/
def TensorInfo.isElem (t : TensorInfo) (o : Int) : Bool := Id.run do
  let mut rem := o
  for d in t.order do
    let s := t.strides[d]!
    let c := rem / s
    if c < 0 || c ≥ t.shape[d]! then return false
    rem := rem - c * s
  return rem == 0

def TensorInfo.rank (t : TensorInfo) : Nat := t.shape.size

structure BarrierInfo where
  decl : Barrier
  count : Int
  num : Nat
  /-- KIR change 49: a count that reads the CTA's program id (`Expr.readsCta`) per CTA, by
  linear index (x fastest); empty: `count` in every CTA (`countAt`). -/
  counts : Array Int := #[]
  deriving Inhabited

/-- The barrier's count in CTA number `ci` (linear, x fastest; KIR change 49). -/
def BarrierInfo.countAt (b : BarrierInfo) (ci : Nat) : Int := b.counts.getD ci b.count

/-- A sync word: element offset `e` of sync tensor number `t` (KIR change 18). -/
structure Word where
  t : Nat
  e : Int
  deriving BEq, Hashable, Inhabited, Repr

structure Host where
  kernel : Kernel
  input : Input
  grid : Nat × Nat × Nat
  /-- Cluster dims (x, y, z); (1, 1, 1) without clusters. -/
  cluster : Nat × Nat × Nat := (1, 1, 1)
  params : Std.HashMap String Val
  tensors : Array TensorInfo
  tensorIdx : Std.HashMap String Nat
  barriers : Array BarrierInfo
  barIdx : Std.HashMap String Nat
  /-- KIR change 18: the tagged words' stores of the previous pass (`evalSyncPasses`): (word,
  tag) -> the value half (`none`: data). -/
  puts : Std.HashMap (Word × Int) (Option Int) := {}
  /-- KIR change 18: per claimed word, the CTAs that claimed on it in the previous pass (linear
  index -> claimer index) and their count. -/
  claimOrder : Std.HashMap Word (Std.HashMap Nat Nat × Nat) := {}
  /-- KIR change 23 (a witness KIR): the distinct values stored to each sync word in the
  previous pass (`gsig`, every width), the words a write the model does not fix reached in it
  (`gdirty`, a store of data), and the words whose claims `evalWitness` leaves out of the
  representative schedule (their claims read no value). -/
  stores : Std.HashMap Word (Array Int) := {}
  dirty : Std.HashSet Word := {}
  excluded : Std.HashSet Word := {}
  /-- KIR change 38: the ticket aliases (alias -> claim variable, `Kernel.tickets`), whose
  eq/ne comparisons the roles record (`RoleTrace.ticketBounds`), and per word the turns a run
  of the ticket certificate pins (CTA linear index -> turn; `pinTurns`). -/
  ticketAlias : Std.HashMap String String := {}
  turnPins : Std.HashMap Word (Std.HashMap Nat Nat) := {}
  /-- The cursor certificate's claim pins (KV/Cursors.lean): (word, CTA linear index, role
  index, k) -> the position p of that role's k-th claim on the word in the word's fetch-add
  order, which reads p x add (the word starts at 0, KIR change 18). With `some`, every claim
  reads its pin, an unpinned claim stops its role there (`RoleTrace.pendingClaim`), and a
  value no role made yet stops the role that uses it (a poisoned variable, as in a witness
  run; a handoff read with no record, `RoleTrace.missing`), so every event of the run is a
  function of the pins alone; `claimOrder` gives no claim its value. `none`: every claim
  reads its representative turn. -/
  cursor : Option (Std.HashMap (Word × Nat × Nat × Nat) Nat) := none

/-- The kernel has sync tensors (global synchronization events, KIR change 18). -/
def Host.hasSync (h : Host) : Bool := h.tensors.any (·.decl.sync.isSome)

/-- Bit width of sync tensor `t`'s words (32 if it is not one). -/
def Host.syncWidth (h : Host) (t : Nat) : Nat := ((h.tensors[t]?.bind (·.decl.sync)).getD 32)

/-! ## Traces -/

/-- One mbarrier: barrier array index into `Host.barriers`, element index, the rank in the
cluster of the CTA whose shared memory holds it (0 without clusters), and its lifetime (KIR
change 33): 0 up to the issuing role's first `mbarrier.inval` of the object, then one more at
each `bar_init` of that role after an inval of it. A later lifetime is a barrier of its own,
with fresh phases, arrivals and transaction bytes. -/
structure Slot where
  bar : Nat
  idx : Nat
  cta : Nat := 0
  life : Nat := 0
  deriving Inhabited, BEq, DecidableEq

/-- A slot as a map key: (barrier array, index, rank of its CTA, lifetime). -/
abbrev SlotKey := Nat × Nat × Nat × Nat

def Slot.key (s : Slot) : SlotKey := (s.bar, s.idx, s.cta, s.life)

/-- The mbarrier object a slot names, whatever its lifetime: (barrier array, index, rank of its
CTA). -/
def Slot.obj (s : Slot) : Nat × Nat × Nat := (s.bar, s.idx, s.cta)

/-- The thread that executes a P1-2 event, in its CTA: lane `lane` of warp `warp`, or with
`lane = none` the elected lane of a full-warp elect.sync in that warp (one lane, the same
for every such election: PTX ISA elect.sync elects deterministically). -/
structure Who where
  warp : Int
  lane : Option Int
  deriving BEq, DecidableEq, Inhabited

/-- KIR change 48: the element that unit `u` of a part store writes (`n`-byte parts of
`eb`-byte elements): ⌊u * n / eb⌋. -/
def partElem (eb n : Nat) (u : Int) : Int := Int.ediv (u * n) eb

/-- KIR change 48: the first byte that unit `u` of a part store writes in its element:
u * n mod eb. -/
def partLo (eb n : Nat) (u : Int) : Nat := (Int.emod (u * n) eb).toNat

/-- An evaluated event. Tensors are indices into `Host.tensors`; arrivals are already
multiplied by the issuing thread count; memory offsets keep masked-in lanes only, a global
access's as arithmetic runs (`Offs`, KV/Offs.lean; `Offs.toList` lists them in lane order). -/
inductive Ev where
  | barInit (s : Slot) (count : Int)
  /-- KIR change 26: `mbarrier.inval` of the slot: its lifetime ends; `joined` (KIR change 44):
  every mbarrier event of the CTA's other roles happens before it. -/
  | inval (s : Slot) (joined : Bool)
  /-- `async`: the arrival happens when the issuing role's prior async MMAs complete
  (`commit_arrive`), at some time after the event; `every` (KIR change 24, P1-3 only): every
  thread of the role issues the arrive (its KIR `every`). -/
  | arrive (s : Slot) (arrivals : Int) (async : Bool) (every : Bool)
  | expectTx (s : Slot) (bytes : Int)
  | wait (s : Slot) (parity : Int)
  /-- KIR change 37: the role's waits on barrier array `bar` take indices in `[lo, hi]` in its
  CTA (`wait_reach`). -/
  | reach (bar : Nat) (lo hi : Int)
  | tmaLoad (t : Nat) (coords : Array Int) (s : Slot) (bytes : Int)
  /-- Transaction bytes completing on a slot with no global access of their own: the copies
  of a multicast TMA load beyond the first destination, `complete_tx`. -/
  | landTx (s : Slot) (bytes : Int)
  | tmaStore (t : Nat) (coords : Array Int)
  | tmaReduce (t : Nat) (coords : Array Int)
  | gload (t : Nat) (offsets : Offs)
  | gstore (t : Nat) (offsets : Offs)
  /-- KIR change 48: a store of `part` bytes per lane, `units` counting `part`-byte units from
  the tensor's start (`partElem`, `partLo`). -/
  | gpart (t : Nat) (units : Offs) (part : Nat)
  | gatomic (t : Nat) (offsets : Offs)
  | work (fields : Array (String × Int))
  /-- An `addr` node `what` (e.g. `mul(2048, 1048576)`) wrapped to `r` at width `w`; not `sure`:
  a shift whose operand adds constants LLVM may have shrunk to the bits the shift keeps
  (`shrunkFits`), so the wrap may be one the source never had. -/
  | overflow (what : String) (r : Int) (w : Nat) (sure : Bool)
  /-- A `load` of metadata tensor `t` at `index`, outside its extents `shape`; the role
  stops here. -/
  | metaOob (t : Nat) (index : Array Int) (shape : Array Int)
  /-- KIR change 47: a global access to tensor `t` (`ev`: its KIR event, `gload`, `gstore` or
  `gatomic`) whose footprint wrapped in the TMA unit's address arithmetic (a `tma` node: `what`
  = `r` in i`w`): LKV does not model the wrapped address, so the access's footprint is unknown
  (P0-1: not decided; P0-3: not decided for a `gstore`; KIR change 41: a write of any element
  of `t`). It replaces the access's event, which every other analysis reads as the access of
  an unknown element of `t`. -/
  | tmaWrap (what : String) (r : Int) (w : Nat) (t : Nat) (ev : String)
  /-- A TMEM access (P1-1): instruction, issuing warp, the ranks of the CTAs whose TMEM it
  accesses, rectangles `(use, write, l0, l1, c0, c1)` with half-open lanes `[l0, l1)` and
  columns `[c0, c1)`, and the informational site. -/
  | tmem (inst : TmemInst) (warp : Int) (ctas : Array Nat) (rects : Array (RectUse × Bool × Int × Int × Int × Int)) (site : Loc) (maybe : Nat)
  /-- tcgen05.wait::ld (`ld`) or wait::st of the role (`maybe`: in an arm of a branch on data,
  KIR change 45). -/
  | tmemWait (ld : Bool) (maybe : Bool)
  /-- bar.sync (`sync`) or bar.arrive on named barrier `id` with `count` threads, by all
  `threads` threads of the role; with `all`, bar.sync or bar.red without a thread count (P0-6
  KIR `named_bar` with `all`): named barrier `id` for all `count` threads of the CTA, which
  threads that exit release. -/
  | namedBar (id count : Int) (sync : Bool) (all : Bool) (threads : Int)
  /-- A named barrier P0-6 cannot count, reached by the role (P0-6 KIR `nb_open`). -/
  | nbOpen (certain : Bool) (why : String)
  /-- The begin or end of a region that runs a number of times the model does not fix
  (P0-6 KIR `nb_rep`; `key`: its identity across the roles of one split role, or empty). -/
  | nbRep (isBegin : Bool) (key : String)
  /-- A bulk asynchronous store (P1-2): its issuing thread, the shared-memory bytes
  `[lo, hi)` of symbol `sym` it reads (in the issuing CTA), the tensormap it reads
  (global buffer, first byte; 128 bytes) if any, and the KIR's `misses` (change 19): runs of
  bytes of `sym` written outside the P1-2 events that `[lo, hi)` must not meet. -/
  | bulkStore (kind : BulkKind) (who : Who) (sym : String) (lo hi : Int) (tmap : Option (String × Int))
      (misses : List ByteRun)
  /-- cp.async.bulk.commit_group of every thread of the role. -/
  | bulkCommit
  /-- cp.async.bulk.wait_group{.read} `n` of every thread of the role. -/
  | bulkWait (n : Int) (read : Bool)
  /-- A shared-memory write (P1-2, P1-3) by `who` (with `sync`: every lane of `who.warp`, one
  warp-synchronizing instruction) of the byte ranges `[lo, hi)` of symbol `sym` in the
  CTA of rank `cta` of the cluster; `async`: an asynchronous copy's landing, `slot` the
  mbarrier slot the copy completes its bytes on, if known, in the issuing CTA (or its pair
  leader); `aproxy` (KIR change 24): an async-proxy write (P1-3); `dslot` (KIR change 24): the
  slot of a landing in another CTA, a multicast load's or a shared::cluster bulk copy's (P1-3
  only; P1-2 reads `slot`);
  `misses` (KIR change 24): the byte runs an async-proxy landing must not meet (P1-3, U5). -/
  | smemWrite (who : Who) (sync : Bool) (async : Bool) (cta : Nat) (sym : String)
      (ranges : Array (Int × Int)) (slot : Option Slot) (aproxy : Bool) (dslot : Option Slot)
      (misses : List ByteRun)
  /-- A generic-proxy read of shared memory (P1-3, KIR change 24) of the byte ranges `[lo, hi)`
  of symbol `sym` in the CTA of rank `cta` of the cluster, by thread `who` (`none`: some threads
  of the role). -/
  | smemRead (who : Option Who) (cta : Nat) (sym : String) (ranges : Array (Int × Int))
  /-- A bi-directional async proxy fence (P1-3, KIR change 24) of thread `who` (`none`: every
  thread of the role); `cluster`: it also orders the cluster's other CTAs' shared memory. -/
  | proxyFence (who : Option Who) (cluster : Bool)
  /-- A tensormap write (P1-2) by every lane of warp `warp` (tensormap.cp_fenceproxy): the
  128 bytes from byte offset `lo` of global buffer `base`. -/
  | tmapWrite (warp : Int) (base : String) (lo : Int)
  /-- A full-warp `.sync` instruction of every warp of the role (P1-2, KIR `warp_sync`). -/
  | warpSync
  /-- The role's value of element `idx` of handoff channel `chan` changed (KIR changes 17
  and 23, `handoff_put`); with `dst`, an asynchronous put into that element of the CTA of
  `dst`, landing on slot `dst` (KIR change 36). -/
  | handoffPut (chan : String) (idx : Int) (dst : Option Slot)
  /-- A `handoff_get` of element `idx` of channel `chan`: the value the putter recorded at its
  `k`-th arrive on slot `s`, the getter's last wait being its `k`-th on `s` (counting from
  0). -/
  | handoff (chan : String) (idx : Int) (s : Slot) (k : Nat)
  /-- A sync event on element `index` of sync tensor `t`, outside the tensor (a P0-1
  violation); the role stops here. -/
  | syncOob (t : Nat) (index : Int)
  /-- KIR change 18: a store of `v` to sync word `w` (on a 64-bit word its high half is a tag),
  a take of tag `tag` of `w`, a claim adding `add` to `w` that read `old` (none: no value, in a
  witness KIR). -/
  | gsig (w : Word) (v : Int)
  | gwait (w : Word) (tag : Int)
  | gclaim (w : Word) (add : Int) (old : Option Int)
  /-- KIR change 23: a take of a stored value of `w` that read `v` (`gtake`; none: it read no
  value and its role stops there), a write of `w` the model does not fix (`gdirty`). -/
  | gtake (w : Word) (v : Option Int)
  | gdirty (w : Word)
  /-- KIR change 35: counter `c`'s word in the CTA of rank `cta` of the cluster is zeroed (the
  issuing CTA's), gets an add of `n` (0 ≤ n < 2^32), or a spin reads it while `word cmp bound`
  holds (0 ≤ bound < 2^32: the 32 bits of the KIR's value; the issuing CTA's word). -/
  | ctrInit (c : String) (cta : Nat)
  | ctrAdd (c : String) (cta : Nat) (n : Int)
  | ctrWait (c : String) (cta : Nat) (cmp : CtrCmp) (bound : Int)
  deriving BEq

structure TEvent where
  ev : Ev
  loc : Loc
  /-- Current work item. -/
  work : Array (String × Int)
  /-- KIR change 46: an arrive's one issuing thread (`who`, its lane exact). -/
  who : Option Who := none
  /-- A reduction's `red` (gatomic, tma_reduce; KIR change 51). -/
  red : Option String := none
  /-- A store's `nondet` (gstore, gatomic; KIR change 51): origin, on every path. -/
  nondet : Option (String × Bool) := none
  /-- An asynchronous bulk write's issuing thread (KIR change 51, P2-1). -/
  issuer : Option Int := none

/-- `l` and `e` are the same `landTx`, `arrive`, `expectTx` or `wait` event, at the same loc in
the same work item (`sameEvent_eq`). -/
def sameEvent (l e : TEvent) : Bool :=
  (match l.ev, e.ev with
    | .landTx s b, .landTx s' b' => decide (s = s' ∧ b = b')
    | .arrive s n a v, .arrive s' n' a' v' => decide (s = s' ∧ n = n' ∧ a = a' ∧ v = v')
    | .expectTx s b, .expectTx s' b' => decide (s = s' ∧ b = b')
    | .wait s p, .wait s' p' => decide (s = s' ∧ p = p')
    | _, _ => false) && decide (l.loc = e.loc) && decide (l.work = e.work) && decide (l.who = e.who) &&
    decide (l.red = e.red) && decide (l.nondet = e.nondet) && decide (l.issuer = e.issuer)

theorem sameEvent_eq {l e : TEvent} (h : sameEvent l e = true) : l = e := by
  obtain ⟨ev, loc, work, who, red, nondet, issuer⟩ := l
  obtain ⟨ev', loc', work', who', red', nondet', issuer'⟩ := e
  simp only [sameEvent, Bool.and_eq_true, decide_eq_true_eq] at h
  obtain ⟨⟨⟨⟨⟨⟨hev, rfl⟩, rfl⟩, rfl⟩, rfl⟩, rfl⟩, rfl⟩ := h
  congr 1
  split at hev <;> simp_all

/-- `tr.push e` (`pushShared_eq`), with the trace's last event pushed again in place of `e`
when they are the same small event (`sameEvent`): the events a loop repeats (e.g. the
`complete_tx` landing of each of a warp group's threads) share one object. -/
@[inline] def pushShared (tr : Array TEvent) (e : TEvent) : Array TEvent :=
  tr.push (match tr.back? with
    | some l => if sameEvent l e then l else e
    | none => e)

theorem pushShared_eq (tr : Array TEvent) (e : TEvent) : pushShared tr e = tr.push e := by
  unfold pushShared
  split
  · split
    · rename_i h; rw [sameEvent_eq h]
    · rfl
  · rfl

/-- Why a role trace stopped before its end: an out-of-bounds metadata `load` (its
`metaOob` event, the trace's last, a P0-1 violation) or an `assume` whose condition is
false on the input (KIR change 16; no event), with the assumption and its loc. -/
inductive StopWhy where
  | metaOob
  | assume (msg : String) (loc : Loc)
  /-- A take of a tagged word at `loc` whose tag no store of the previous pass carries (KIR
  change 18), or of a stored value no store of the previous pass passes the test of (KIR change
  23): blocked there, forever unless a later pass knows the store (`Run.hangs`). -/
  | blocked (loc : Loc)
  deriving Inhabited, BEq

/-- The reason, as the summary lines print it. -/
def StopWhy.text : StopWhy → String
  | .metaOob => "an out-of-bounds metadata load"
  | .assume msg _ => s!"a model assumption that does not hold ({msg})"
  | .blocked _ => "a take of a sync word that no store carries (blocked)"

/-- The reason, as the `not decided` lines print it. -/
def StopWhy.detail : StopWhy → String
  | .metaOob => "an out-of-bounds metadata load (P0-1)"
  | w => w.text

structure RoleTrace where
  role : Nat
  events : Array TEvent
  /-- The role stopped before its end (`why`); later events are unknown. -/
  stopped : Bool
  /-- Why it stopped (meaningful only if `stopped`). -/
  why : StopWhy := .metaOob
  /-- KIR change 18: the role's claims (word, the old value read, the add), its stores of
  tagged words (word, tag, value half; `none`: data) and the words it claimed on; `blocked`:
  it stopped at a take (`stopped` too). -/
  claimed : Array (Word × Int × Int) := #[]
  puts : Array (Word × Int × Option Int) := #[]
  claimWords : Array Word := #[]
  blocked : Bool := false
  /-- KIR change 23: the role's stores (word, value; every width) and the words its writes the
  model does not fix reached (`gdirty`, stores of data). -/
  stores : Array (Word × Int) := #[]
  dirty : Array Word := #[]
  /-- KIR change 25: the barrier indexes the role resolved by their address (St). -/
  placed : Array (Loc × String) := #[]
  /-- KIR change 33: the mbarrier objects of its CTA (`Slot.obj`) the role invalidated, each with
  the loc of its first `mbarrier.inval` and, if the role initialized it again after an inval
  (a second lifetime), of the first such `bar_init`; `checkRun` reads them. -/
  invals : Array ((Nat × Nat × Nat) × Loc × Option Loc) := #[]
  /-- KIR change 41: the elements of `metadata_written` tensors its `load`s read (St). -/
  metaReads : Std.HashMap (Nat × Int) Loc := {}
  /-- Every value the role bound is one the input fixes: no handoff or relay get, take, wait or
  claim of a sync word (`St.imported`), no load of a `metadata_written` tensor; its events are
  then certain whatever the other roles do (`withCertainStop`). -/
  exact : Bool := false
  /-- KIR change 38: the other operand of each ticket comparison the role evaluated, with the
  word of the compared claim (St). -/
  ticketBounds : Array (Word × Int) := #[]
  /-- The cursor certificate (`Host.cursor`): the claim the role stopped at, not pinned (word,
  the role's claim number on it), and the locs of its handoff reads that found no record. -/
  pendingClaim : Option (Word × Nat) := none
  missing : Array Loc := #[]

/-- Where a stopped trace stopped: the `assume`'s or the blocked take's loc, else its last
event's (the `metaOob` event). -/
def RoleTrace.stopLoc (t : RoleTrace) : Loc :=
  match t.why with
  | .assume _ loc | .blocked loc => loc
  | .metaOob => (t.events.back?.map (·.loc)).getD ""

/-- The distinct reasons the stopped traces `ts` stopped, in order (`detail`: the `not
decided` lines' form, else the summaries'). -/
def stopReasons (ts : Array RoleTrace) (detail : Bool := true) : String :=
  let xs := ts.foldl (init := (#[] : Array String)) fun acc t =>
    let s := if detail then t.why.detail else t.why.text
    if acc.contains s then acc else acc.push s
  " and ".intercalate xs.toList

structure CtaTrace where
  pid : Nat × Nat × Nat
  roles : Array RoleTrace
  /-- Rank of the CTA in its cluster (0 without clusters). -/
  rank : Nat := 0

/-- Every role of the CTA ran to its end. -/
def CtaTrace.complete (c : CtaTrace) : Bool := c.roles.all (!·.stopped)

/-- A handoff read that `checkHandoffs`'s pairing does not show (KIR change 17): the read
(`Ev.handoff`) at trace position `pos` of role `role` of CTA `cta` (its index in
`Run.ctas`), of channel element `chan`, at its wait `k` on `slot` (the putters' arrive `k`
on `slot` recorded the value it reads), the channel's putter roles and why the pairing does
not show it. KV/Spec/Handoff.lean decides it from the barrier ledgers (KIR change 32). -/
structure OpenRead where
  cta : Nat
  role : Nat
  pos : Nat
  chan : String × Int
  slot : Slot
  k : Nat
  putters : List Nat
  loc : Loc
  why : String
  deriving Inhabited

structure Run where
  host : Host
  ctas : Array CtaTrace
  /-- The handoff reads the pairing does not show (`checkHandoffs`): no spec holds unless the
  barrier ledgers show them (`Run.handoffsShown`, KIR change 32). -/
  opens : Array OpenRead := #[]

/-- Every role of every CTA ran to its end (no trace stopped: an out-of-bounds metadata
load, an assumption that does not hold). -/
def Run.complete (r : Run) : Bool := r.ctas.all (·.complete)

/-- KIR change 18: some role is blocked at a take of a tag that no store of the run carries,
and every role that stopped is blocked so: the run hangs there, which P0-7 decides; the other
specs are not decided. -/
def Run.hangs (r : Run) : Bool :=
  !r.complete && r.ctas.all (·.roles.all fun t => !t.stopped || t.blocked)

/-- Who must act on an evaluation error (references/specs.md, "Evaluation errors"):
`kernel`, a certain error of the kernel or its host on the input (every spec FAILs);
`limit`, a known limit of the model (no spec is decided; not an error); `unexpected`, the
case or LKV needs a fix (no spec is decided; an ERROR). -/
inductive ErrKind where
  | kernel | limit | unexpected
  deriving BEq, Repr, Inhabited

def ErrKind.label : ErrKind → String
  | .kernel => "kernel error" | .limit => "model limit" | .unexpected => "unexpected"

/-- What an evaluation error of the kind means for the input's specs. -/
def ErrKind.consequence : ErrKind → String
  | .kernel => "a certain error of the kernel on this input: every spec FAILs"
  | .limit => "a limit of the model: no spec is decided on this input; not an error"
  | .unexpected => "the case or LKV needs a fix: no spec is decided on this input"

structure EvalError where
  msg : String
  loc : Loc
  /-- "cta (x,y,z) role r", or "host" for input setup. -/
  context : String
  /-- Raised after a `metaOob` event or by an `assume` that does not hold: ends the role,
  not the evaluation, for the reason `why`. -/
  stop : Bool := false
  why : StopWhy := .metaOob
  kind : ErrKind := .unexpected
  /-- Raised by a take whose store is not known (KIR change 18; `stop` too). -/
  blocked : Bool := false
  /-- Raised by a read of a value the witness run does not fix (KIR change 23; `stop` too): a
  `let` binds its variable to no value instead (the role stops where such a value is used). -/
  poisoned : Bool := false
  /-- A model limit raised after a role stopped at a certain out-of-bounds access: that access
  and the role's context (`withCertainStop`), P0-1's certain counterexample (Check.lean). -/
  certainStop : Option (TEvent × String) := none

/-! ## Evaluation monad -/

structure Ctx where
  host : Host
  pid : Nat × Nat × Nat
  role : Role
  /-- Rank of the CTA in its cluster. -/
  rank : Nat := 0
  /-- `false` for host-side Exprs (grid, shapes, strides, barrier sizes). -/
  device : Bool
  /-- Linear index of the CTA (x fastest). -/
  cta : Nat := 0
  /-- Index of the role in the kernel (the cursor certificate's claim pins, `Host.cursor`). -/
  ri : Nat := 0
  /-- Count expression nodes and statement executions (KV/Profile.lean); no verdict reads them. -/
  prof : Bool := false
  /-- Evaluate the lane loops of tensor expressions and masks with the reference loops their
  fast versions replace (`mapBinRef`, the zipped comparison, `bcastDataRef`, the zipped filter),
  a global access's offsets and mask lane by lane (not `affineOffsets`, `maskBox`), and every
  scalar expression with `evalExpr` (not `evalPure`): KV/SelfCheck.lean compares the two runs; no
  verdict uses this. -/
  ref : Bool := false
  /-- Record no `overflow` events: the scalar operand of a `splat` none of whose lanes an
  access uses (`evalTExprC`). -/
  quiet : Bool := false
  /-- Evaluating a lazy `let`'s expression at the `let` (KIR change 42): a read of another lazy
  variable takes its result and events without forcing it (`forceLazy`). -/
  spec : Bool := false

/-- The handoff records of a CTA (KIR changes 17, 22): ((channel, element), slot key, k) ->
the element's value at its putter role's k-th `arrive` on the slot (counting from 0). -/
abbrev Handoffs := Std.HashMap ((String × Int) × SlotKey × Nat) Int

/-- A channel element's name in messages: the channel's, with `[index]` but for element 0. -/
def elemName (c : String × Int) : String := if c.2 == 0 then c.1 else s!"{c.1}[{c.2}]"

/-- A lazy `let` (KIR change 42) not read yet: its expression's value, or the failure its
evaluation at the `let` raised, the events it recorded there, and the elements of
`metadata_written` tensors its `load`s read there that the role had not read before (KIR
change 41, `St.metaReads`), with their locs (`forceLazy`). -/
structure Lazy where
  result : Except EvalError Val
  events : Array TEvent
  metaReads : Array ((Nat × Int) × Loc) := #[]

structure St where
  env : Std.HashMap String Val
  trace : Array TEvent
  work : Array (String × Int)
  /-- KIR change 17: the role's values of the handoff channels it puts, its `arrive` and
  `wait` events so far per slot, the slot of its last wait, and the CTA's handoff records
  (carried from role to role, `eval`). -/
  chans : Std.HashMap (String × Int) Int := {}
  arrived : Std.HashMap SlotKey Nat := {}
  waited : Std.HashMap SlotKey Nat := {}
  lastWait : Option Slot := none
  /-- KIR change 32: the slots the role waited on, the most recently waited first. -/
  waitOrder : List Slot := []
  records : Handoffs := {}
  /-- KIR change 36: the role's landings (`complete_tx`) so far per destination slot: an
  asynchronous put belongs to the round of the landing right before it. -/
  asyncLand : Std.HashMap SlotKey Nat := {}
  /-- KIR change 18: claims made so far per word (the role instance's claim number), the
  role's claims, tagged stores and claimed words (`RoleTrace`), and the CTA's relay slots
  (carried from role to role, `evalCta`). -/
  claims : Std.HashMap Word Nat := {}
  claimed : Array (Word × Int × Int) := #[]
  puts : Array (Word × Int × Option Int) := #[]
  claimWords : Array Word := #[]
  relay : Std.HashMap (String × Int × Nat) Int := {}
  /-- KIR change 23: the role's stores and the words its writes the model does not fix reached
  (`RoleTrace`). -/
  stores : Array (Word × Int) := #[]
  dirty : Array Word := #[]
  /-- KIR change 25: the barrier indexes the role resolved by their address (`slotOf`), once
  per loc: the loc and what it addressed (`RoleTrace`). -/
  placed : Array (Loc × String) := #[]
  /-- KIR change 41: the (tensor, element offset) pairs the role's `load`s of
  `metadata_written` tensors read, with the loc of the first such read of each (`RoleTrace`). -/
  metaReads : Std.HashMap (Nat × Int) Loc := {}
  /-- The role bound a value the input alone does not fix: a handoff get, a relay get, a take or
  wait of a sync word, a claim (`RoleTrace.exact`). -/
  imported : Bool := false
  /-- KIR change 26: the mbarrier objects of the issuing CTA (`Slot.obj`) the role invalidated
  (`mbarrier.inval`) and has not initialized again since, with the loc of the inval. -/
  invalid : Std.HashMap (Nat × Nat × Nat) Loc := {}
  /-- KIR change 33: per mbarrier object of the issuing CTA, the role's lifetime of it
  (`Slot.life`; absent: 0), and per object it invalidated the locs of `RoleTrace.invals`. -/
  lives : Std.HashMap (Nat × Nat × Nat) Nat := {}
  invals : Array ((Nat × Nat × Nat) × Loc × Option Loc) := #[]
  /-- Variables of `rget`s of slots no role wrote, or of takes whose store is data: reading one
  is a model limit, with its message (in a witness KIR, KIR change 23, also claims of words
  left out of the schedule: reading one stops the role). -/
  poison : Std.HashMap String String := {}
  /-- The role's `letDefs`, made at the first wrap of a shift that needs them. -/
  letDefs : Option (Std.HashMap String (List Expr)) := none
  /-- KIR change 47: the first wrap of a `tma` node since the global access being evaluated
  began (`tmaWrap`, `globalOrWrap`). -/
  tmaWrapped : Option (String × Int × Nat) := none
  /-- KIR change 38: the word of each claim variable's latest claim, and the ticket
  comparisons' other operands per word (`RoleTrace.ticketBounds`). -/
  claimWordOf : Std.HashMap String Word := {}
  ticketBounds : Array (Word × Int) := #[]
  /-- The cursor certificate (`Host.cursor`, `RoleTrace`): the unpinned claim the role stopped
  at and its handoff reads that found no record. -/
  pending : Option (Word × Nat) := none
  missing : Array Loc := #[]
  /-- KIR change 42: the lazy `let`s whose variable has not been read since (`forceLazy`). -/
  lazy : Std.HashMap String Lazy := {}
  /-- Under `Ctx.prof`: expression nodes evaluated, and per statement loc (executions, nodes). -/
  evals : Nat := 0
  profLoc : Std.HashMap String (Nat × Nat) := {}

abbrev M := ReaderT Ctx (EStateM EvalError St)

/-- The role's `letDefs` (`St.letDefs`: made once per role run, at the first wrap of a shift). -/
def roleLetDefs : M (Std.HashMap String (List Expr)) := do
  if let some m := (← get).letDefs then return m
  let m := letDefs (← read).role.body
  modify fun st => { st with letDefs := some m }
  return m

/-- KIR change 18: the relay map's marker that a role putting channel `chan` is blocked at a
take (`evalCta`); no real slot has field 2^20. -/
def blockedKey (chan : String) : String × Int × Nat := (chan, -1, 1048576)

/-- The poison of a relay value its blocked putter never writes. -/
def blockedPrefix : String := "relay (blocked putter) "



/-- Under `Ctx.prof`: one more expression node. -/
@[inline] def tick : M Unit := do
  if (← read).prof then modify fun s => { s with evals := s.evals + 1 }

def throwAt {α : Type} (loc : Loc) (msg : String) : M α :=
  throw { msg, loc, context := "" }

/-- KIR change 47: a wrap of a `tma` node (`Addr`) on a used lane, the TMA unit's address
computation: recorded for the global access being evaluated, whose footprint becomes unknown
(`globalOrWrap`: `Ev.tmaWrap`); the role goes on. -/
def tmaWrap (what : String) (r : Int) (w : Nat) : M Unit :=
  modify fun s => if s.tmaWrapped.isSome then s else { s with tmaWrapped := some (what, r, w) }

/-- An evaluation error of a given kind (`throwAt`: `unexpected`). -/
def throwK {α : Type} (loc : Loc) (kind : ErrKind) (msg : String) : M α :=
  throw { msg, loc, context := "", kind }

/-- Appends the event to the trace (`pushShared`: a repeat of the last event shares its
object), with the P2 fields of a write event (KIR change 51). -/
def emit (loc : Loc) (ev : Ev) (red : Option String := none) (nondet : Option (String × Bool) := none)
    (issuer : Option Int := none) : M Unit :=
  modify fun s => { s with trace := pushShared s.trace { ev, loc, work := s.work, red, nondet, issuer } }

def asW (loc : Loc) (v : Val) (w : Nat) : M (BitVec w) :=
  if h : v.w = w then pure (h ▸ v.bv) else throwAt loc s!"width mismatch: i{v.w} used as i{w}"

def dataW (loc : Loc) (x : TVal) (w : Nat) : M (Array (BitVec w)) :=
  if h : x.w = w then pure (h ▸ x.data) else throwAt loc s!"width mismatch: tensor of i{x.w} used as i{w}"

def axisOf (t : Nat × Nat × Nat) : Nat → Nat
  | 0 => t.1 | 1 => t.2.1 | _ => t.2.2

def tensorOf (loc : Loc) (name : String) : M (Nat × TensorInfo) := do
  let h := (← read).host
  match h.tensorIdx[name]? with
  | some i => match h.tensors[i]? with
    | some t => pure (i, t)
    | none => throwAt loc s!"unknown tensor {name}"
  | none => throwAt loc s!"unknown tensor {name}"

/-- Element `idx` of a metadata tensor. An index outside the extents records a `metaOob`
event and stops the role (`EvalError.stop`). -/
def loadMeta (loc : Loc) (name : String) (idx : List Int) : M Int := do
  unless (← read).device do throwAt loc s!"load of {name} in a host-side expression"
  let (ti, t) ← tensorOf loc name
  unless t.decl.metadata do throwAt loc s!"load from non-metadata tensor {name}"
  let idx := idx.toArray
  unless idx.size = t.rank do throwAt loc s!"load {name}: {idx.size} indices for rank {t.rank}"
  unless (idx.zip t.shape).all fun (i, n) => 0 ≤ i && i < n do
    emit loc (.metaOob ti idx t.shape)
    throw { msg := s!"load {name}{idx.toList} outside the tensor", loc, context := "", stop := true }
  let off := (idx.zip t.strides).foldl (fun (acc : Int) (i, s) => acc + i * s) 0
  if t.decl.metadataWritten then
    modify fun s => if s.metaReads.contains (ti, off) then s
      else { s with metaReads := s.metaReads.insert (ti, off) loc }
  match t.contents[off.toNat]? with
  | some v => if off ≥ 0 then pure v else throwAt loc s!"load {name}{idx.toList}: negative offset {off}"
  | none => throwAt loc s!"load {name}{idx.toList}: offset {off}, but the input gives {t.contents.size} values"

/-- The sync word at element offset `off` of sync tensor `name`. An offset outside the tensor
records a `syncOob` event and stops the role (`EvalError.stop`). -/
def wordOf (loc : Loc) (name : String) (off : Int) : M Word := do
  let (ti, t) ← tensorOf loc name
  unless t.decl.sync.isSome do throwAt loc s!"sync access to {name}, which is not a sync tensor"
  let inside := match t.span with
    | some (lo, hi) => if t.exact then t.isElem off else lo ≤ off && off ≤ hi
    | none => false
  unless inside do
    emit loc (.syncOob ti off)
    throw { msg := s!"sync access {name}[{off}] outside the tensor", loc, context := "", stop := true }
  pure { t := ti, e := off }

/-- KIR change 42: the value of lazy variable `x` at a read: the events its expression recorded
at the `let` (with the `let`'s loc and work item), then its failure, or its value, which later
reads see without the events. Under `Ctx.quiet` (an operand no access lane uses) its wraps are
not recorded, as an inline expression's, and its value leaves `x` unread, so that a later read
records them; so does a read in the evaluation of another lazy `let` (`Ctx.spec`), which takes
the events with the value: a lazy `let` never read has no effect. Every read records the
metadata elements its `load`s read (`St.metaReads`), quiet or not, as an inline expression's
evaluation does; in the evaluation of another lazy `let` they become that `let`'s. -/
def forceLazy (loc : Loc) (x : String) (w : Nat) (lz : Lazy) : M Val := do
  let c ← read
  unless lz.metaReads.isEmpty do
    modify fun s =>
      let add (m : Std.HashMap (Nat × Int) Loc) (r : (Nat × Int) × Loc) :=
        if m.contains r.1 then m else m.insert r.1 r.2
      { s with metaReads := lz.metaReads.foldl add s.metaReads }
  match lz.result with
  | .error err =>
    let keep (e : TEvent) : Bool := !c.quiet || !(e.ev matches .overflow ..)
    modify fun s => { s with trace := s.trace ++ lz.events.filter keep }
    throw err
  | .ok v =>
    unless c.quiet do  -- (its events are wraps: a failure comes with an error)
      modify fun s => { s with trace := s.trace ++ lz.events }
      unless c.spec do
        modify fun s => { s with env := s.env.insert x v, lazy := s.lazy.erase x }
    if v.w = w then pure v else throwAt loc s!"variable {x} is i{v.w}, used as i{w}"

/-! ## Expressions -/

/-- KIR change 38: the claim variable a ticket comparison's operand copies (a variable or an
`ext` of one, frontend/tickets.py), given the aliases. -/
def ticketVar (al : Std.HashMap String String) : Expr → Option String
  | .var x _ => al[x]?
  | .ext _ a _ => ticketVar al a
  | _ => none

mutual
def evalExpr (loc : Loc) : Expr → M Val
  | .const v w => do tick; pure ⟨w, BV.ofInt w v⟩
  | .var x w => do
    tick
    let st ← get
    match st.env[x]? with
    | some v => if v.w = w then pure v else throwAt loc s!"variable {x} is i{v.w}, used as i{w}"
    | none =>
      match st.poison[x]? with
      | some why =>
        if why.startsWith blockedPrefix then  -- its putter is blocked: so is this role
          throw { msg := why, loc, context := "", stop := true, why := .blocked loc, blocked := true,
                  kind := .limit }
        -- the witness run fixes no value here, nor does a cursor run whose producer stopped at a
        -- claim it does not pin (`Host.cursor`): the role stops
        if (← read).host.kernel.witness || (← read).host.cursor.isSome then
          throw { msg := why, loc, context := "", stop := true, why := .assume why loc, poisoned := true }
        throwK loc .limit why
      | none =>
        match st.lazy[x]? with
        | some lz => forceLazy loc x w lz
        | none => throwAt loc s!"unbound variable {x}"
  | .pid a w => do
    tick
    let c ← read
    unless c.device do throwAt loc "pid in a host-side expression"
    pure ⟨w, BV.ofNat w (axisOf c.pid a)⟩
  | .nprog a w => do
    tick
    let c ← read
    unless c.device do throwAt loc "nprog in a host-side expression"
    pure ⟨w, BV.ofNat w (axisOf c.host.grid a)⟩
  | .bin o a b w addr => do
    tick
    let x ← asW loc (← evalExpr loc a) w
    let y ← asW loc (← evalExpr loc b) w
    match binBV o x y with
    | none => throwK loc .limit s!"division by zero: {o.name}({x.toInt}, 0)"
    | some r =>
      if addr == .tma && !(← read).quiet && wraps o x y r then
        tmaWrap s!"{o.name}({x.toInt}, {y.toInt})" r.toInt w
      if addr == .yes && !(← read).quiet && wraps o x y r then
        let defs ← roleLetDefs
        let sure := match shiftOf o b.constOf a.constOf w with
          | some (k, left) =>
            match shrunkIn (w - k) (if left then a else b) defs with
            | some n => !(0 < n && shrunkFits w k n (if left then x else y).toInt)
            | none => false
          | none => true
        emit loc (.overflow s!"{o.name}({x.toInt}, {y.toInt})" r.toInt w sure)
      pure ⟨w, r⟩
  | .cmp o a b w => do
    tick
    unless w = 1 do throwAt loc "cmp result must be i1"
    let x ← evalExpr loc a
    let y ← asW loc (← evalExpr loc b) x.w
    let al := (← read).host.ticketAlias
    if !al.isEmpty && (match o with | .eq | .ne => true | _ => false) then
      -- KIR change 38: a ticket comparison records its other operand with the claim's word
      let st ← get
      let note (c : String) (v : Int) : M Unit := match st.claimWordOf[c]? with
        | some wd => set { st with ticketBounds := st.ticketBounds.push (wd, v) }
        | none => pure ()
      match ticketVar al a, ticketVar al b with
      | some c, none => note c (BitVec.toNat y)
      | none, some c => note c (BitVec.toNat x.bv)
      | _, _ => pure ()
    pure ⟨1, ofBool (cmpBV o x.bv y)⟩
  | .select c a b w => do
    tick
    -- only the chosen operand runs (a masked scalar load reads nothing where its mask is false)
    let x ← if (← asW loc (← evalExpr loc c) 1) = 1 then evalExpr loc a else evalExpr loc b
    pure ⟨w, ← asW loc x w⟩
  | .ext signed a w => do
    tick
    let x ← evalExpr loc a
    unless x.w < w do throwAt loc s!"ext from i{x.w} to i{w}"
    pure ⟨w, if signed then BV.signExtend w x.bv else x.bv.setWidth w⟩
  | .trunc a w addr => do
    tick
    let x ← evalExpr loc a
    unless w < x.w do throwAt loc s!"trunc from i{x.w} to i{w}"
    let r := BV.trunc w x.bv
    if addr == .tma && !(← read).quiet && truncLoses x.bv r then
      tmaWrap s!"trunc({x.int})" (bvInt r) w
    if addr == .yes && !(← read).quiet && truncLoses x.bv r then
      let n := zextIn w a
      emit loc (.overflow s!"trunc({x.int})" (bvInt r) w !(0 < n && zextFits w n x.int))
    pure ⟨w, r⟩
  | .load t index w => do
    tick
    let is ← evalExprs loc index
    pure ⟨w, BV.ofInt w (← loadMeta loc t (is.map Val.int))⟩

def evalExprs (loc : Loc) : List Expr → M (List Val)
  | [] => pure []
  | e :: es => return (← evalExpr loc e) :: (← evalExprs loc es)
end

/-! ## Scalar fast path

Most of a role's evaluation is scalar expressions, a few nodes each: its `let`s and the operands
of its events, many of them in loops over threads. `evalExpr` passes the state through every
node and returns a new result object from each. `evalPure` computes the same values without the
monad, for the nodes on which `evalExpr` has no effect; `evalExprP` uses it where it applies and
`evalExpr` elsewhere. -/

/-- `evalExpr loc e`'s value where evaluating `e` has no effect: `e` made of constants, variables
bound in `env`, program ids and grid extents (on the device), and arithmetic, comparison, select,
extension and truncation nodes with the widths `evalExpr` requires, no division by zero, no wrap
or lossy truncation that `evalExpr` reports (an address node outside `Ctx.quiet`), and no
comparison that may record a ticket's operand (KIR change 38); else `none`. -/
def evalPure (c : Ctx) (env : Std.HashMap String Val) : Expr → Option Val
  | .const v w => some ⟨w, BV.ofInt w v⟩
  | .var x w => match env[x]? with
    | some v => if v.w = w then some v else none
    | none => none
  | .pid a w => if c.device then some ⟨w, BV.ofNat w (axisOf c.pid a)⟩ else none
  | .nprog a w => if c.device then some ⟨w, BV.ofNat w (axisOf c.host.grid a)⟩ else none
  | .bin o a b w addr =>
    match evalPure c env a, evalPure c env b with
    | some x, some y =>
      if hx : x.w = w then
        if hy : y.w = w then
          let x' : BitVec w := hx ▸ x.bv
          let y' : BitVec w := hy ▸ y.bv
          match binBV o x' y' with
          | some r => if addr.on && !c.quiet && wraps o x' y' r then none else some ⟨w, r⟩
          | none => none
        else none
      else none
    | _, _ => none
  | .cmp o a b w =>
    if w != 1 then none
    else if !c.host.ticketAlias.isEmpty && (match o with | .eq | .ne => true | _ => false) then none
    else match evalPure c env a, evalPure c env b with
      | some x, some y => if h : y.w = x.w then some ⟨1, ofBool (cmpBV o x.bv (h ▸ y.bv))⟩ else none
      | _, _ => none
  | .select cnd a b w =>
    match evalPure c env cnd with
    | some k =>
      if h : k.w = 1 then
        let x := if (h ▸ k.bv : BitVec 1) = 1 then evalPure c env a else evalPure c env b
        match x with
        | some x => if x.w = w then some x else none
        | none => none
      else none
    | none => none
  | .ext signed a w =>
    match evalPure c env a with
    | some x => if x.w < w then some ⟨w, if signed then BV.signExtend w x.bv else x.bv.setWidth w⟩ else none
    | none => none
  | .trunc a w addr =>
    match evalPure c env a with
    | some x =>
      if w < x.w then
        let r := BV.trunc w x.bv
        if addr.on && !c.quiet && truncLoses x.bv r then none else some ⟨w, r⟩
      else none
    | none => none
  | .load .. => none

/-- `evalExpr loc e`, through `evalPure` where that has a value; not under `Ctx.prof` (whose
counts it would skip) nor `Ctx.ref` (KV/SelfCheck.lean compares the two). -/
def evalExprP (loc : Loc) (e : Expr) : M Val := do
  let c ← read
  if c.prof || c.ref then return ← evalExpr loc e
  match evalPure c (← get).env e with
  | some v => pure v
  | none => evalExpr loc e

def evalInt (loc : Loc) (e : Expr) : M Int := return (← evalExprP loc e).int

def evalCond (loc : Loc) (e : Expr) : M Bool := return (← asW loc (← evalExprP loc e) 1) = 1

/-- Elementwise `o`; also returns operands and result of the first lane that wraps (if `addr`). -/
def mapBinRef {w : Nat} (o : BinOp) (addr : Bool) (xs ys : Array (BitVec w)) :
    Option (Array (BitVec w) × Option (BitVec w × BitVec w × BitVec w)) := Id.run do
  let mut out := Array.emptyWithCapacity xs.size
  let mut wrap := none
  for i in [0:xs.size] do
    let x := xs[i]!
    let y := ys[i]!
    match binBV o x y with
    | none => return none
    | some r =>
      if addr && wrap.isNone && wraps o x y r then wrap := some (x, y, r)
      out := out.push r
  return some (out, wrap)

/-- `o` cannot fail (no division or remainder). -/
def BinOp.total : BinOp → Bool
  | .sdiv | .udiv | .srem | .urem => false
  | _ => true

/-- `o` can wrap (`wraps` is false for the others). -/
def BinOp.mayWrap : BinOp → Bool
  | .add | .sub | .mul | .shl => true
  | _ => false

/-- `binBV o a b` for an operation that cannot fail (`BinOp.total`). -/
@[inline] def binTotal {w : Nat} (o : BinOp) (a b : BitVec w) : BitVec w :=
  match binBV o a b with
  | some r => r
  | none => a

/-- Lane-wise `binTotal o` (a loop that builds no state per lane). -/
def mapTotal {w : Nat} (o : BinOp) (xs ys : Array (BitVec w)) : Array (BitVec w) :=
  go 0 (Array.emptyWithCapacity xs.size)
where
  go (i : Nat) (acc : Array (BitVec w)) : Array (BitVec w) :=
    if h : i < xs.size then go (i + 1) (acc.push (binTotal o xs[i] ys[i]!)) else acc
  termination_by xs.size - i

/-- Operands and result of the first lane `i` with `wraps o xs[i] ys[i] out[i]`. -/
def firstWrap {w : Nat} (o : BinOp) (xs ys out : Array (BitVec w)) : Option (BitVec w × BitVec w × BitVec w) :=
  go 0
where
  go (i : Nat) : Option (BitVec w × BitVec w × BitVec w) :=
    if h : i < xs.size then
      let x := xs[i]
      let y := ys[i]!
      let r := out[i]!
      if wraps o x y r then some (x, y, r) else go (i + 1)
    else none
  termination_by xs.size - i

/-- `mapBinRef` (lane-wise `binBV`, the first wrapping lane if `addr`) without per-lane state
for the operations that cannot fail (tests/lean/fast_paths.lean). -/
def mapBin {w : Nat} (o : BinOp) (addr : Bool) (xs ys : Array (BitVec w)) :
    Option (Array (BitVec w) × Option (BitVec w × BitVec w × BitVec w)) :=
  if o.total && xs.size == ys.size then
    let out := mapTotal o xs ys
    some (out, if addr && o.mayWrap then firstWrap o xs ys out else none)
  else mapBinRef o addr xs ys

/-- Lane-wise `ofBool (cmpBV o ...)` (the zipped map, without per-lane state; tests/lean/fast_paths.lean). -/
def cmpLanes {w : Nat} (o : CmpOp) (xs ys : Array (BitVec w)) : Array (BitVec 1) :=
  go 0 (Array.emptyWithCapacity xs.size)
where
  go (i : Nat) (acc : Array (BitVec 1)) : Array (BitVec 1) :=
    if h : i < xs.size then go (i + 1) (acc.push (ofBool (cmpBV o xs[i] ys[i]!))) else acc
  termination_by xs.size - i

/-- Lane `i`: `x[i]` where `cs[i] = 1`, else `y[i]` (`select3_eq`: the zipped map). -/
def select3 {w : Nat} (cs : Array (BitVec 1)) (x y : Array (BitVec w)) : Array (BitVec w) :=
  Array.zipWith (fun k (pq : BitVec w × BitVec w) => if k = 1 then pq.1 else pq.2) cs
    (Array.zipWith (fun p q => (p, q)) x y)

theorem select3_eq {w : Nat} (cs : Array (BitVec 1)) (x y : Array (BitVec w)) :
    select3 cs x y = (cs.zip (x.zip y)).map fun (k, p, q) => if k = 1 then p else q := by
  apply Array.ext
  · simp [select3]
  · intro i h1 h2
    simp [select3, Array.getElem_zip]

theorem cmp_zipWith_eq {w : Nat} (o : CmpOp) (x y : Array (BitVec w)) :
    Array.zipWith (fun p q => ofBool (cmpBV o p q)) x y = (x.zip y).map fun (p, q) => ofBool (cmpBV o p q) := by
  apply Array.ext
  · simp
  · intro i h1 h2
    simp [Array.getElem_zip]

/-- Broadcast `xs` (extent 1 along `axis`) to `shape`. -/
def bcastDataRef {α : Type} [Inhabited α] (xs : Array α) (axis : Nat) (shape : List Nat) : Array α :=
  let outer := numel (shape.take axis)
  let n := shape.getD axis 1
  let inner := numel (shape.drop (axis + 1))
  Id.run do
    let mut out := Array.emptyWithCapacity (outer * n * inner)
    for o in [0:outer] do
      for _ in [0:n] do
        for i in [0:inner] do
          out := out.push xs[o * inner + i]!
    return out

/-- `bcastDataRef`: element `j` of the result is `xs[(j / (n * inner)) * inner + j % inner]` (a
loop that builds no state per element; tests/lean/fast_paths.lean). -/
def bcastData {α : Type} [Inhabited α] (xs : Array α) (axis : Nat) (shape : List Nat) : Array α :=
  let n := shape.getD axis 1
  let inner := numel (shape.drop (axis + 1))
  let total := numel (shape.take axis) * n * inner
  let rec go (j : Nat) (acc : Array α) : Array α :=
    if j < total then go (j + 1) (acc.push xs[(j / (n * inner)) * inner + j % inner]!) else acc
  termination_by total - j
  go 0 (Array.emptyWithCapacity total)

/-- The lanes of the operand of `bcast a axis shape` (extent 1 along `axis`) whose value some
lane of the result in `care` reads. -/
def bcastCare (care : Array Bool) (axis : Nat) (shape : List Nat) : Array Bool :=
  let n := shape.getD axis 1
  let inner := numel (shape.drop (axis + 1))
  (Array.range (numel (shape.take axis) * inner)).map fun j =>
    (List.range n).any fun k => care[((j / inner) * n + k) * inner + j % inner]!

/-- `care` and `cs` lane-wise (`neg`: and not `cs`): the lanes of a `select` arm whose value the
select passes on. -/
def selectCare (care : Option (Array Bool)) (cs : Array (BitVec 1)) (neg : Bool) : Array Bool :=
  (Array.range cs.size).map fun i => care.all (·[i]!) && ((cs[i]! = 1) != neg)

/-- A tensor expression's value. `care`: the lanes whose value is used, all of them when `none`;
an addr node's `overflow` (a wrap, a lossy trunc) counts only on those lanes (`globalAccess`
passes the access's mask: the offset of a lane the access does not run is never an address). A
`select` arm's lanes are those its condition chooses among them (as a scalar `select` evaluates
only its chosen operand), and the scalar operand of a `splat` with no such lane records no
overflow (`Ctx.quiet`). -/
def evalTExprC (loc : Loc) (care : Option (Array Bool)) : TExpr → M TVal
  | .range s e shape w =>
    pure ⟨w, shape, (Array.range (e - s).toNat).map fun i => BV.ofInt w (s + Int.ofNat i)⟩
  | .splat a shape w => do
    let v ← if care.any (fun c => !c.any id) then
        withReader (fun c => { c with quiet := true }) (evalExprP loc a)
      else evalExprP loc a
    let b ← asW loc v w
    pure ⟨w, shape, Array.replicate (numel shape) b⟩
  | .bcast a axis shape w => do
    let x ← evalTExprC loc (care.map (bcastCare · axis shape)) a
    let d ← dataW loc x w
    unless x.shape.getD axis 0 = 1 && x.shape.length = shape.length do
      throwAt loc s!"bcast of shape {x.shape} along axis {axis} to {shape}"
    pure ⟨w, shape, if (← read).ref then bcastDataRef d axis shape else bcastData d axis shape⟩
  | .expand a _ shape w => do
    let x ← evalTExprC loc care a
    let d ← dataW loc x w
    unless numel x.shape = numel shape do throwAt loc s!"expand of shape {x.shape} to {shape}"
    pure ⟨w, shape, d⟩
  | .bin o a b shape w addr => do
    let x ← dataW loc (← evalTExprC loc care a) w
    let y ← dataW loc (← evalTExprC loc care b) w
    unless x.size = numel shape && y.size = numel shape do throwAt loc s!"bin operand shapes differ from {shape}"
    match (if (← read).ref then mapBinRef o addr.on x y else mapBin o addr.on x y) with
    | none => throwK loc .limit s!"division by zero in tensor {o.name}"
    | some (r, wrap) =>
      let used (i : Nat) : Bool := care.all (·[i]!)
      -- the first wrapping lane among the used ones (all lanes: `wrap`)
      let first := if care.isNone then wrap else
        (wrap.bind fun _ => (List.range r.size).find? fun i => used i && wraps o x[i]! y[i]! r[i]!).map
          fun i => (x[i]!, y[i]!, r[i]!)
      if let some (p, q, z) := first then
        if addr == .tma && !(← read).quiet then
          tmaWrap s!"{o.name}({p.toInt}, {q.toInt})" z.toInt w
        unless (← read).quiet || addr == .tma do
        -- a shift of an operand with shrunk constants: certain only on a lane none of whose
        -- representatives shifts without a wrap (`shrunkFits`)
        match shiftOf o b.constOf a.constOf w with
        | some (k, left) =>
          let n := tShrunkIn (w - k) (← roleLetDefs) (if left then a else b)
          let sureAt (i : Nat) : Bool := used i && wraps o x[i]! y[i]! r[i]! && match n with
            | some n => !(0 < n && shrunkFits w k n (if left then x[i]! else y[i]!).toInt)
            | none => false
          match (List.range r.size).find? sureAt with
          | some i => emit loc (.overflow s!"{o.name}({x[i]!.toInt}, {y[i]!.toInt})" r[i]!.toInt w true)
          | none => emit loc (.overflow s!"{o.name}({p.toInt}, {q.toInt})" z.toInt w false)
        | none => emit loc (.overflow s!"{o.name}({p.toInt}, {q.toInt})" z.toInt w true)
      pure ⟨w, shape, r⟩
  | .cmp o a b shape w => do
    unless w = 1 do throwAt loc "cmp result must be i1"
    let x ← evalTExprC loc care a
    let y ← dataW loc (← evalTExprC loc care b) x.w
    unless x.data.size = numel shape && y.size = numel shape do throwAt loc s!"cmp operand shapes differ from {shape}"
    pure ⟨1, shape, if (← read).ref then (x.data.zip y).map (fun (p, q) => ofBool (cmpBV o p q))
      else cmpLanes o x.data y⟩
  | .select c a b shape w => do
    let cs ← dataW loc (← evalTExprC loc care c) 1
    let x ← dataW loc (← evalTExprC loc (some (selectCare care cs false)) a) w
    let y ← dataW loc (← evalTExprC loc (some (selectCare care cs true)) b) w
    let n := numel shape
    unless cs.size = n && x.size = n && y.size = n do throwAt loc s!"select operand shapes differ from {shape}"
    pure ⟨w, shape, select3 cs x y⟩
  | .full v shape w => pure ⟨w, shape, Array.replicate (numel shape) (BV.ofInt w v)⟩
  | .ext signed a shape w => do
    let x ← evalTExprC loc care a
    unless x.w < w && x.data.size = numel shape do throwAt loc s!"ext of i{x.w} {x.shape} to i{w} {shape}"
    pure ⟨w, shape, x.data.map fun b => if signed then BV.signExtend w b else b.setWidth w⟩
  | .trunc a shape w addr => do
    let x ← evalTExprC loc care a
    unless w < x.w && x.data.size = numel shape do throwAt loc s!"trunc of i{x.w} {x.shape} to i{w} {shape}"
    let r := x.data.map (BV.trunc w ·)
    if addr.on && !(← read).quiet then
      let lossy (i : Nat) : Bool := care.all (·[i]!) && truncLoses x.data[i]! r[i]!
      if let some i := (Array.range r.size).find? lossy then
        if addr == .tma then
          tmaWrap s!"trunc({bvInt x.data[i]!})" (bvInt r[i]!) w
        else
        -- certain only on a lane none of whose representatives fits (`zextFits`)
        let n := tZextIn w a
        match (Array.range r.size).find? fun j => lossy j && !(0 < n && zextFits w n (bvInt x.data[j]!)) with
        | some j => emit loc (.overflow s!"trunc({bvInt x.data[j]!})" (bvInt r[j]!) w true)
        | none => emit loc (.overflow s!"trunc({bvInt x.data[i]!})" (bvInt r[i]!) w false)
    pure ⟨w, shape, r⟩

def evalTExpr (loc : Loc) (e : TExpr) : M TVal := evalTExprC loc none e

/-! ## Events and statements -/

/-- Number of CTAs in a cluster. -/
def Host.csize (h : Host) : Nat := h.cluster.1 * h.cluster.2.1 * h.cluster.2.2

/-- A cluster rank as a slot owner: `none` is the issuing CTA; a rank outside the cluster is a
kernel error (a remote shared-memory address outside the cluster is undefined in PTX). -/
def ctaOf (loc : Loc) (what : String) (cta : Option Expr) : M Nat := do
  let c ← read
  match cta with
  | none => pure c.rank
  | some e =>
    let r ← evalInt loc e
    if 0 ≤ r && r < c.host.csize then pure r.toNat
    else throwK loc .kernel s!"{what} names CTA rank {r}, outside the cluster of {c.host.csize} CTA(s)"

/-- KIR change 25: the slot of array `b`'s index `i` outside its range, in the array of the
same shared-memory symbol that holds byte offset `off + 8 i` (`b`'s `place` (sym, off)), as
(array, index); none without a place or if no such array holds that offset at a slot's start.
The frontend names an mbarrier by the array that holds the constant part of its address, which
LLVM may take from an adjacent array (`b[i]` at `a + 8 n + 8 i`), so such an index is no error
of the kernel by itself; the address is exact, so the slot that holds it is the one used. -/
def Host.placeSlot (h : Host) (b : Nat) (i : Int) : Option (Nat × Nat) := do
  let (s, o) ← (h.barriers[b]?).bind (·.decl.place)
  let a : Int := o + 8 * i
  h.barriers.zipIdx.findSome? fun (x, b') =>
    match x.decl.place with
    | some (s', o') =>
      if s' == s && (o' : Int) ≤ a && a < o' + 8 * x.num && (a - o') % 8 == 0 then
        some (b', (a - o').toNat / 8)
      else none
    | none => none

def slotAt (loc : Loc) (bar : String) (idx : Expr) (cta : Nat) : M Slot := do
  let h := (← read).host
  let i ← evalInt loc idx
  match h.barIdx[bar]? with
  | none => throwAt loc s!"unknown barrier {bar}"
  | some b =>
    let num := (h.barriers[b]?.map (·.num)).getD 0
    if 0 ≤ i && i < num then pure { bar := b, idx := i.toNat, cta }
    else match h.placeSlot b i with
      | some (b', j) =>
        let what := s!"{bar}[{i}] (num {num}) is {h.barriers[b']!.decl.name}[{j}]"
        modify fun st => if st.placed.any (·.1 == loc) then st else { st with placed := st.placed.push (loc, what) }
        pure { bar := b', idx := j, cta }
      | none =>
        let where_ := match (h.barriers[b]?).bind (·.decl.place) with
          | some (s, o) => s!", at {s}+{(o : Int) + 8 * i}, which no mbarrier array holds"
          | none => ""
        throwK loc .kernel s!"barrier index {bar}[{i}] out of range (num {num}){where_}"

/-- The slot an event names (`slotAt`) in the role's lifetime of it (KIR change 33); an event on
a slot the role invalidated and has not initialized again (KIR change 26) is a kernel error: an
mbarrier operation other than init on an invalidated object is undefined in PTX. -/
def slotOf (loc : Loc) (bar : String) (idx : Expr) (cta : Nat) : M Slot := do
  let s ← slotAt loc bar idx cta
  let st ← get
  if let some l := st.invalid[s.obj]? then
    throwK loc .kernel s!"mbarrier event on {bar}[{s.idx}] after its mbarrier.inval at {l} (no bar_init since; undefined in PTX)"
  pure { s with life := st.lives.getD s.obj 0 }

/-- The ranks of a CTA mask (`none`: the issuing CTA), ascending. A bit at or above the
cluster size is a kernel error. -/
def ctasOf (loc : Loc) (what : String) (mask : Option Expr) : M (Array Nat) := do
  let c ← read
  match mask with
  | none => pure #[c.rank]
  | some e =>
    let m ← evalInt loc e
    let n := c.host.csize
    if m < 0 || m ≥ 2 ^ n then
      throwK loc .kernel s!"{what}: CTA mask {m} names a CTA outside the cluster of {n} CTA(s)"
    pure <| (Array.range n).filter fun r => (m.toNat >>> r) % 2 == 1

/-- `(vals.zip bits).filterMap fun (v, k) => if k = 1 then some v else none`, without the pairs
(tests/lean/fast_paths.lean). -/
def maskedVals (vals : Array Int) (bits : Array (BitVec 1)) : Array Int :=
  go 0 #[]
where
  go (i : Nat) (acc : Array Int) : Array Int :=
    if h : i < vals.size then go (i + 1) (if bits[i]! = 1 then acc.push vals[i] else acc) else acc
  termination_by vals.size - i

/-! ## Affine offsets

The offsets of a TMA footprint or a tile access are mostly an affine function of the lane's
coordinates (a row times a stride plus a column times another), which `evalTExprC` computes node
by node, one array of lanes per node. `affineLanes` computes them from the affine form when every
node's lanes stay in its width's signed range, so that no lane wraps and each `BitVec` operation
is the integer one. -/

/-- An affine tensor value: the lane at coordinates `idx` (row-major in `shape`) holds
`base + Σ d, coefs[d] * idx[d]`. -/
structure Aff where
  base : Int
  coefs : Array Int
  shape : Array Nat

/-- The least and the greatest lane value of `a` (`a.shape` without a zero extent). -/
def Aff.bounds (a : Aff) : Int × Int :=
  (a.coefs.zip a.shape).foldl (init := (a.base, a.base)) fun (lo, hi) (c, n) =>
    let span := c * ((n : Int) - 1)
    if span < 0 then (lo + span, hi) else (lo, hi + span)

/-- Every lane of `a` lies in the signed range of width `w` (at least 2). -/
def Aff.fits (a : Aff) (w : Nat) : Bool :=
  let (lo, hi) := a.bounds
  2 ≤ w && !a.shape.contains 0 && -((BV.half w : Nat) : Int) ≤ lo && hi < ((BV.half w : Nat) : Int)

/-- The lanes of `a`, row-major (the last axis fastest). -/
def Aff.lanes (a : Aff) : Array Int := Id.run do
  let d := a.shape.size
  if d == 0 then return #[a.base]
  let inner := a.shape[d - 1]!
  let ci := a.coefs[d - 1]!
  let rows := a.shape.foldl (· * ·) 1 / inner
  let mut out : Array Int := Array.emptyWithCapacity (rows * inner)
  -- the coordinates of the axes but the last, as an odometer, and the value of the row's lane 0
  let mut idx : Array Nat := Array.replicate (d - 1) 0
  let mut v := a.base
  for _ in [0:rows] do
    let mut x := v
    for _ in [0:inner] do
      out := out.push x
      x := x + ci
    let mut k := d - 1
    let mut carry := true
    while carry && 0 < k do
      k := k - 1
      if idx[k]! + 1 < a.shape[k]! then
        idx := idx.set! k (idx[k]! + 1)
        v := v + a.coefs[k]!
        carry := false
      else
        v := v - a.coefs[k]! * ((a.shape[k]! : Int) - 1)
        idx := idx.set! k 0
  return out

/-- `a` broadcast along `axis` (its extent there 1) to `shape`, as `bcastData` broadcasts its
lanes. -/
def Aff.bcast (a : Aff) (axis : Nat) (shape : List Nat) : Aff :=
  { a with coefs := a.coefs.set! axis 0, shape := shape.toArray }

/-- `a` with extents of 1 inserted or dropped (`bigExtents a.shape.toList = bigExtents shape`):
the same lanes, row-major, in `shape`. -/
def Aff.expand (a : Aff) (shape : List Nat) : Aff :=
  -- the extents other than 1 keep their coefficients, in order
  let big := (a.coefs.zip a.shape).filter (·.2 != 1) |>.map (·.1)
  let (coefs, _) := shape.foldl (init := ((#[] : Array Int), 0)) fun (cs, k) n =>
    if n == 1 then (cs.push 0, k) else (cs.push (big.getD k 0), k + 1)
  { base := a.base, coefs, shape := shape.toArray }

/-- No `range` in `e`: its lanes are equal. -/
def TExpr.uniform : TExpr → Bool
  | .range .. => false
  | .splat .. | .full .. => true
  | .bcast a .. | .expand a .. | .ext _ a .. | .trunc a .. => a.uniform
  | .bin _ a b .. | .cmp _ a b .. => a.uniform && b.uniform
  | .select c a b .. => c.uniform && a.uniform && b.uniform

/-- The extents other than 1. -/
def bigExtents (shape : List Nat) : List Nat := shape.filter (· != 1)

/-- The node's shape (the shape of `evalTExprC`'s result). -/
def TExpr.shapeOf : TExpr → List Nat
  | .range _ _ shape _ | .splat _ shape _ | .bcast _ _ shape _ | .expand _ _ shape _ | .bin _ _ _ shape _ _
  | .cmp _ _ _ shape _ | .select _ _ _ shape _ | .full _ shape _ | .ext _ _ shape _ | .trunc _ shape _ _ => shape

/-- `e` lies in the affine fragment `affEval` evaluates, with the shapes and widths
`evalTExprC` checks: `range` over its one axis, `splat`, `full`, `bcast`, an `expand` that only
inserts or drops extents of 1, `add` and `sub` of two operands, `mul` and `and` of an operand by a
uniform one (`TExpr.uniform`) and `shl` by a uniform amount, each of the result's shape, `ext` and
`trunc` from width at least 2 of the same shape. Then `evalTExprC` throws no shape or width error
on `e`. -/
def TExpr.affine : TExpr → Bool
  | .range s e shape w => 2 ≤ w && shape == [(e - s).toNat]
  | .splat _ _ w | .full _ _ w => 2 ≤ w
  | .bcast a axis shape w => a.affine && a.wd == w && a.shapeOf.length == shape.length &&
      a.shapeOf.getD axis 0 == 1 && (List.range shape.length).all fun d => d == axis || a.shapeOf[d]? == shape[d]?
  | .expand a _ shape w => a.affine && a.wd == w && bigExtents a.shapeOf == bigExtents shape
  | .bin o a b shape w _ =>
    (match o with | .add | .sub => true | .mul | .and => a.uniform || b.uniform | .shl => b.uniform | _ => false) &&
      a.affine && b.affine && a.wd == w && b.wd == w && a.shapeOf == shape && b.shapeOf == shape
  | .ext _ a shape w => a.affine && 2 ≤ a.wd && a.wd < w && a.shapeOf == shape
  | .trunc a shape w _ => a.affine && 2 ≤ w && w < a.wd && a.shapeOf == shape
  | _ => false

/-- `e` (`TExpr.affine`) as an affine tensor, its `splat` operands evaluated as `evalTExprC`
evaluates them, in the same order (`quiet`: under no lane `evalTExprC` cares for); `none` as
soon as a node's lanes may leave its width's signed range (`Aff.fits`), where a lane may wrap. -/
def affEval (loc : Loc) (quiet : Bool) : TExpr → M (Option Aff)
  | .range s _ shape w => pure (ok { base := s, coefs := #[1], shape := shape.toArray } w)
  | .splat a shape w => do
    let v ← if quiet then withReader (fun c => { c with quiet := true }) (evalExprP loc a) else evalExprP loc a
    let b ← asW loc v w
    pure (ok { base := bvInt b, coefs := Array.replicate shape.length 0, shape := shape.toArray } w)
  | .full v shape w => pure (ok { base := v, coefs := Array.replicate shape.length 0, shape := shape.toArray } w)
  | .bcast a axis shape w => do
    let some x ← affEval loc quiet a | return none
    pure (ok (x.bcast axis shape) w)
  | .expand a _ shape w => do
    let some x ← affEval loc quiet a | return none
    pure (ok (x.expand shape) w)
  | .bin o a b shape w _ => do
    let some x ← affEval loc quiet a | return none
    let some y ← affEval loc quiet b | return none
    let sh := shape.toArray
    match o with
    | .add => pure (ok { base := x.base + y.base, coefs := (x.coefs.zip y.coefs).map fun (p, q) => p + q, shape := sh } w)
    | .sub => pure (ok { base := x.base - y.base, coefs := (x.coefs.zip y.coefs).map fun (p, q) => p - q, shape := sh } w)
    | .mul =>
      let (k, z) := if x.coefs.all (· == 0) then (x.base, y) else (y.base, x)
      pure (ok { base := k * z.base, coefs := z.coefs.map (k * ·), shape := sh } w)
    | .and =>
      -- a mask `m` of the low bits (`m + 1` a power of two) keeps lanes that lie in [0, m]
      let (m, z) := if y.coefs.all (· == 0) then (y.base, x) else (x.base, y)
      let (lo, hi) := z.bounds
      if 0 ≤ m && ((m + 1).toNat &&& m.toNat) == 0 && 0 ≤ lo && hi ≤ m then pure (ok { z with shape := sh } w)
      else return none
    | .shl =>
      -- by an amount `c` in [0, w): times 2 ^ c
      if !y.coefs.all (· == 0) || y.base < 0 || y.base ≥ w then return none
      let k : Int := 2 ^ y.base.toNat
      pure (ok { base := k * x.base, coefs := x.coefs.map (k * ·), shape := sh } w)
    | _ => return none
  | .ext signed a shape w => do
    let some x ← affEval loc quiet a | return none
    -- a zero extension keeps the signed value of a non-negative lane only
    if !signed && x.bounds.1 < 0 then return none
    pure (ok { x with shape := shape.toArray } w)
  | .trunc a shape w _ => do
    let some x ← affEval loc quiet a | return none
    pure (ok { x with shape := shape.toArray } w)
  | _ => return none
where
  ok (a : Aff) (w : Nat) : Option Aff := if a.fits w then some a else none

/-- A box of lanes of `shape`: along each axis the coordinates `[lo, hi)`. -/
structure Box where
  lo : Array Nat
  hi : Array Nat
  shape : Array Nat

def Box.full (shape : Array Nat) : Box := { lo := shape.map fun _ => 0, hi := shape, shape }

def Box.empty (shape : Array Nat) : Box := { lo := shape.map fun _ => 0, hi := shape.map fun _ => 0, shape }

/-- No lane is in the box. -/
def Box.isEmpty (b : Box) : Bool := (b.lo.zip b.hi).any fun (l, h) => h ≤ l

/-- The lanes in both boxes. -/
def Box.inter (a b : Box) : Box :=
  { lo := (a.lo.zip b.lo).map fun (x, y) => max x y, hi := (a.hi.zip b.hi).map fun (x, y) => min x y, shape := a.shape }

/-- The lanes of `shape`, row-major, 1 in the box and 0 outside. -/
def Box.bits (b : Box) : Array (BitVec 1) :=
  (Array.range (b.shape.foldl (· * ·) 1)).map fun l => Id.run do
    let mut rem := l
    let mut inBox := true
    for d in (List.range b.shape.size).reverse do
      let c := rem % b.shape[d]!
      rem := rem / b.shape[d]!
      if !(b.lo[d]! ≤ c && c < b.hi[d]!) then inBox := false
    return if inBox then 1 else 0

/-- The lanes of `a` in the box `b` (of `a`'s shape), row-major: the lanes of the affine tensor
`a` restricted to `b`. -/
def Aff.restrict (a : Aff) (b : Box) : Aff :=
  let lo := b.lo.map (Int.ofNat ·)
  { base := a.base + ((a.coefs.zip lo).foldl (fun s (c, l) => s + c * l) 0),
    coefs := a.coefs, shape := (b.hi.zip b.lo).map fun (h, l) => h - l }

/-- The least `i < n` with `p i` (`n` if none), `p` false then true. -/
def firstIdx (n : Nat) (p : Nat → Bool) : Nat := Id.run do
  let mut lo := 0
  let mut hi := n
  for _ in [0:n + 1] do
    if lo ≥ hi then break
    let mid := (lo + hi) / 2
    if p mid then hi := mid else lo := mid + 1
  return lo

/-- The coordinates `[lo, hi)` of `[0, n)` where `p` holds, `p` monotone (true then false, or
false then true). -/
def monoRange (n : Nat) (p : Nat → Bool) : Nat × Nat :=
  if n == 0 then (0, 0)
  else if p 0 == p (n - 1) then (if p 0 then (0, n) else (0, 0))
  else if p 0 then (0, firstIdx n fun i => !p i)
  else (firstIdx n p, n)

/-- The lanes of a mask `e` as a box (`Box`), when `e` is a conjunction (`and`) of comparisons of
an affine operand (`TExpr.affine`) with a uniform one by an order (`slt` ... `uge`), or a `full` or
`splat` mask, with the shapes and widths `evalTExprC` checks. -/
def TExpr.boxed : TExpr → Bool
  | .bin .and a b shape w _ => w == 1 && a.boxed && b.boxed && a.wd == 1 && b.wd == 1 &&
      a.shapeOf == shape && b.shapeOf == shape
  | .cmp o a b shape w => w == 1 && (match o with | .eq | .ne => false | _ => true) &&
      a.affine && b.affine && (a.uniform || b.uniform) && a.wd == b.wd && a.shapeOf == shape && b.shapeOf == shape
  | .full _ _ w | .splat _ _ w => w == 1
  | _ => false

/-- The lanes of `e` (`TExpr.boxed`) that hold 1, as `evalTExprC` evaluates `e` (its operands in
the same order); `none` where an operand's lanes may leave their width's signed range, or an
unsigned comparison meets a negative lane, or the operand that is not uniform varies along more
than one axis. -/
def boxEval (loc : Loc) : TExpr → M (Option Box)
  | .bin .and a b _ _ _ => do
    let some x ← boxEval loc a | return none
    let some y ← boxEval loc b | return none
    return some (x.inter y)
  | .cmp o a b shape _ => do
    let some x ← affEval loc false a | return none
    let some y ← affEval loc false b | return none
    let w := a.wd
    let sh := shape.toArray
    -- the operand that varies, along its one axis `d`, against the uniform one
    let (z, v, swapped) := if y.coefs.all (· == 0) then (x, y.base, false) else (y, x.base, true)
    let unsigned := match o with | .ult | .ule | .ugt | .uge => true | _ => false
    if unsigned && (z.bounds.1 < 0 || v < 0) then return none
    let p (i : Int) : Bool :=
      let zi := BV.ofInt w (z.base + i)
      if swapped then cmpBV o (BV.ofInt w v) zi else cmpBV o zi (BV.ofInt w v)
    match (List.range z.coefs.size).filter (z.coefs[·]! != 0) with
    | [] => return some (if p 0 then Box.full sh else Box.empty sh)
    | [d] =>
      let (lo, hi) := monoRange sh[d]! fun i => p (z.coefs[d]! * i)
      return some { Box.full sh with lo := (Box.full sh).lo.set! d lo, hi := sh.set! d hi }
    | _ => return none
  | .full v shape _ =>
    return some (if (BV.ofInt 1 v).toNat == 1 then Box.full shape.toArray else Box.empty shape.toArray)
  | .splat a shape _ => do
    let b ← asW loc (← evalExpr loc a) 1
    return some (if b.toNat == 1 then Box.full shape.toArray else Box.empty shape.toArray)
  | _ => return none

/-- The lanes of mask `e` that hold 1, as a box (`boxEval`), when `e` is one (`TExpr.boxed`);
else `none`, with the state as before (as `affineLanes`). Not under `Ctx.ref`. -/
def maskBox (loc : Loc) (e : TExpr) : M (Option Box) := do
  if (← read).ref || !e.boxed then return none
  let s0 ← get
  match ← boxEval loc e with
  | some b => return some b
  | none => set s0; return none

/-- Offsets `e` as an affine tensor (`affEval`; its lanes those `evalTExprC` gives, read by
`bvInt` as `activeOffsets` reads them), when `e` is affine (`TExpr.affine`) and no lane leaves
its width's signed range; else `none`, with the state as before (the effects of the `splat`
operands' evaluation undone: `evalTExprC` evaluates them again). `quiet`: under no lane the
access runs on. Not under `Ctx.ref` (the reference lane loops). -/
def affineOffsets (loc : Loc) (quiet : Bool) (e : TExpr) : M (Option Aff) := do
  if (← read).ref || !e.affine then return none
  let s0 ← get
  match ← affEval loc quiet e with
  | some a => return some a
  | none => set s0; return none

/-- Masked-in lanes of an offset tensor. -/
def activeOffsets (loc : Loc) (offs : TVal) (mask : Option TVal) : M (Array Int) := do
  let vals := offs.data.map bvInt
  match mask with
  | none => pure vals
  | some m =>
    let bits ← dataW loc m 1
    unless bits.size = vals.size do throwAt loc s!"mask shape {m.shape} differs from offsets shape {offs.shape}"
    pure <| if (← read).ref then (vals.zip bits).filterMap (fun (v, k) => if k = 1 then some v else none)
      else maskedVals vals bits

def globalAccess (loc : Loc) (tensor : String) (offsets : TExpr) (mask : Option TExpr) :
    M (Nat × Array Int) := do
  let (t, info) ← tensorOf loc tensor
  unless info.decl.kind = .global do throwAt loc s!"pointer access to non-global tensor {tensor}"
  -- a mask whose lanes are a box (`maskBox`): with affine offsets, the lanes in the box
  if let some e := mask then
    if let some b ← maskBox loc e then
      if let some a ← affineOffsets loc b.isEmpty offsets then
        unless b.shape.foldl (· * ·) 1 = a.shape.foldl (· * ·) 1 do
          throwAt loc s!"mask shape {e.shapeOf} differs from offsets shape {offsets.shapeOf}"
        return (t, (a.restrict b).lanes)
      let bits := b.bits
      let offs ← evalTExprC loc (some (bits.map (· == 1))) offsets
      return (t, ← activeOffsets loc offs (some ⟨1, e.shapeOf, bits⟩))
  let m ← match mask with
    | none => pure none
    | some e => some <$> evalTExpr loc e
  -- an address overflow counts only on the lanes the access runs on (`evalTExprC`)
  let care ← m.mapM fun v => return (← dataW loc v 1).map (· == 1)
  if let some a ← affineOffsets loc (care.any fun c => !c.any id) offsets then
    -- the masked-in lanes, as `activeOffsets`
    let vals := a.lanes
    match m with
    | none => return (t, vals)
    | some mv =>
      let bits ← dataW loc mv 1
      unless bits.size = vals.size do
        throwAt loc s!"mask shape {mv.shape} differs from offsets shape {offsets.shapeOf}"
      return (t, maskedVals vals bits)
  let offs ← evalTExprC loc care offsets
  return (t, ← activeOffsets loc offs m)

/-- A gload/gstore/gatomic (`mk`; `ev` its KIR event), or, where its footprint wrapped in the
TMA unit's address arithmetic (KIR change 47, `tmaWrap`), an `Ev.tmaWrap` of its tensor in its
place: the wrapped offsets are no address LKV models. -/
def globalOrWrap (loc : Loc) (tensor : String) (offsets : TExpr) (mask : Option TExpr)
    (ev : String) (mk : Nat → Offs → Ev) (red : Option String := none)
    (nondet : Option (String × Bool) := none) (issuer : Option Int := none) : M Unit := do
  modify fun s => { s with tmaWrapped := none }
  let (t, offs) ← globalAccess loc tensor offsets mask
  match (← get).tmaWrapped with
  | some (what, r, w) =>
    modify fun s => { s with tmaWrapped := none }
    emit loc (.tmaWrap what r w t ev)
  | none => emit loc (mk t (Offs.ofArray offs)) red nondet issuer

def tmaAccess (loc : Loc) (desc : String) (coords : List Expr) : M (Nat × TensorInfo × Array Int) := do
  let (t, info) ← tensorOf loc desc
  unless info.decl.kind = .desc do throwAt loc s!"TMA access to non-descriptor tensor {desc}"
  let cs := ((← evalExprs loc coords).map Val.int).toArray
  unless cs.size = info.rank && info.decl.box.length = info.rank do
    throwAt loc s!"TMA {desc}: {cs.size} coords, box {info.decl.box}, rank {info.rank}"
  return (t, info, cs)

/-- The byte count of an expect_tx or complete_tx. PTX transaction counts are unsigned, so a
negative one does not say what the hardware sees (`unexpected`); the ledger's attribution of
another CTA's bytes also needs them non-negative (Ledger.lean, "Landers"). -/
def txBytes (loc : Loc) (what : String) (e : Expr) : M Int := do
  let n ← evalInt loc e
  if n < 0 then throwAt loc s!"{what}: negative byte count {n} (transaction counts are unsigned)"
  return n

/-- KIR change 36: the handoff channels the statements put asynchronously (into a CTA's slot). -/
partial def stmtsAsyncChans (ss : List Stmt) : List String := ss.foldl (fun acc s => acc ++ match s with
  | .event (.handoff_put c _ _ (some _) _) => [c]
  | .«for» _ _ _ _ b _ => stmtsAsyncChans b
  | .«while» _ b _ _ => stmtsAsyncChans b
  | .«if» _ t e _ => stmtsAsyncChans t ++ stmtsAsyncChans e
  | _ => []) []

def execEvent : Event → M Unit
  | .bar_init bar idx count loc => do
    let s ← slotAt loc bar idx (← read).rank
    let st ← get
    -- KIR change 33: an init of an object the role invalidated starts its next lifetime
    let life := st.lives.getD s.obj 0
    let life ← if !st.invalid.contains s.obj then pure life else do
      set { st with invalid := st.invalid.erase s.obj, lives := st.lives.insert s.obj (life + 1),
                    invals := st.invals.map fun ((o, i, r) : (Nat × Nat × Nat) × Loc × Option Loc) =>
                      if o == s.obj && r.isNone then (o, i, some loc) else (o, i, r) }
      pure (life + 1)
    emit loc (.barInit { s with life } (← evalInt loc count))
  | .inval bar idx joined loc => do
    let s ← slotAt loc bar idx (← read).rank
    let st ← get
    if let some l := st.invalid[s.obj]? then
      throwK loc .kernel s!"mbarrier.inval of {bar}[{s.idx}], already invalidated at {l} (undefined in PTX)"
    emit loc (.inval { s with life := st.lives.getD s.obj 0 } joined)
    modify fun st => { st with invalid := st.invalid.insert s.obj loc,
                               invals := if st.invals.any (·.1 == s.obj) then st.invals
                                 else st.invals.push (s.obj, loc, none) }
  | .arrive bar idx n perWarp cta every who loc => do
    let s ← slotOf loc bar idx (← ctaOf loc "arrive" cta)
    let r := (← read).role
    let ev : Ev := .arrive s (n * (if perWarp then r.warps else r.threads_per_issue)) false every
    match who with
    | none => emit loc ev
    | some (w, l) =>
      let who : Who := { warp := ← evalInt loc w, lane := some (← evalInt loc l) }
      modify fun st => { st with trace := st.trace.push { ev, loc, work := st.work, who := some who } }
    let st ← get
    let k := st.arrived.getD s.key 0
    for (c, v) in st.chans.toList do
      if st.records[(c, s.key, k)]?.any (· != v) then
        throwK loc .limit s!"handoff {elemName c}: its putter roles recorded different values at their arrive {k + 1} on {bar}[{s.idx}] (KIR change 17)"
    set { st with arrived := st.arrived.insert s.key (k + 1),
                  records := st.chans.fold (init := st.records) fun m c v => m.insert (c, s.key, k) v }
  | .commit_arrive bar idx mask loc => do
    for c in ← ctasOf loc "commit_arrive" mask do
      emit loc (.arrive (← slotOf loc bar idx c) 1 true false)
  | .expect_tx bar idx bytes cta loc => do
    emit loc (.expectTx (← slotOf loc bar idx (← ctaOf loc "expect_tx" cta)) (← txBytes loc "expect_tx" bytes))
  | .wait bar idx parity cta loc => do
    let s ← slotOf loc bar idx (← ctaOf loc "wait" cta)
    emit loc (.wait s (← evalInt loc parity))
    modify fun st => { st with waited := st.waited.insert s.key (st.waited.getD s.key 0 + 1),
                               lastWait := some s,
                               waitOrder := s :: st.waitOrder.filter (·.key != s.key) }
  | .wait_reach bar lo hi loc => do
    match (← read).host.barIdx[bar]? with
    | none => throwAt loc s!"unknown barrier {bar}"
    | some b => emit loc (.reach b (← evalInt loc lo) (← evalInt loc hi))
  | .tma_load desc coords bar idx mask leader loc => do
    let (t, info, cs) ← tmaAccess loc desc coords
    let bytes := numel info.decl.box * info.decl.elem_bytes
    -- one global read; every destination's bytes complete on its (pair leader's) slot
    let dests ← ctasOf loc "tma_load" mask
    for (d, k) in dests.zipIdx do
      let s ← slotOf loc bar idx (if leader then d - d % 2 else d)
      emit loc (if k == 0 then .tmaLoad t cs s bytes else .landTx s bytes)
  | .tma_gather4 desc coords bar idx loc => do
    let (t, info) ← tensorOf loc desc
    let cs := ((← evalExprs loc coords).map Val.int).toArray
    unless info.decl.kind = .desc && info.rank == 2 &&
        info.decl.box.length == 2 && info.decl.box.head? == some 1 && cs.size == 5 do
      throwAt loc s!"TMA gather4 {desc}: expected four rows, one column and a rank-2 one-row box"
    let s ← slotOf loc bar idx (← read).rank
    emit loc (.tmaLoad t cs s (4 * numel info.decl.box * info.decl.elem_bytes))
  | .complete_tx bar idx bytes cta loc => do
    let s ← slotOf loc bar idx (← ctaOf loc "complete_tx" cta)
    modify fun st => { st with asyncLand := st.asyncLand.insert s.key (st.asyncLand.getD s.key 0 + 1) }
    emit loc (.landTx s (← txBytes loc "complete_tx" bytes))
  | .tma_store desc coords issuer loc => do
    let (t, _, cs) ← tmaAccess loc desc coords
    emit loc (.tmaStore t cs) (issuer := ← issuer.mapM (evalInt loc))
  | .tma_reduce desc coords red issuer loc => do
    let (t, _, cs) ← tmaAccess loc desc coords
    emit loc (.tmaReduce t cs) red (issuer := ← issuer.mapM (evalInt loc))
  | .gload tensor offsets mask loc => globalOrWrap loc tensor offsets mask "gload" .gload
  | .gstore tensor offsets mask nondet issuer loc => do
    globalOrWrap loc tensor offsets mask "gstore" .gstore (nondet := nondet) (issuer := ← issuer.mapM (evalInt loc))
  | .gstore_part tensor offsets mask part nondet loc => do
    let (t, units) ← globalAccess loc tensor offsets mask
    let eb := (← read).host.tensors[t]!.decl.elem_bytes
    unless 0 < part && part < eb && eb % part == 0 do
      throwAt loc s!"gstore {tensor}: part {part} does not divide its {eb}-byte elements"
    emit loc (.gpart t (Offs.ofArray units) part) (nondet := nondet)
  | .gatomic tensor offsets mask red nondet issuer loc => do
    globalOrWrap loc tensor offsets mask "gatomic" .gatomic red nondet (← issuer.mapM (evalInt loc))
  | .work fields loc => do
    let fs ← fields.toArray.mapM fun (k, e) => return (k, ← evalInt loc e)
    modify fun s => { s with work := fs }
    emit loc (.work fs)
  | .tmem inst warp rects mask site maybe loc => do
    let w ← evalInt loc warp
    let rs ← rects.toArray.mapM fun r => do
      let l ← evalInt loc r.lane
      let c ← evalInt loc r.col
      pure (r.use, r.write, l, l + r.nlanes, c, c + r.ncols)
    emit loc (.tmem inst w (← ctasOf loc "tmem" mask) rs site maybe)
  | .tmem_wait ld maybe loc => emit loc (.tmemWait ld maybe)
  | .named_bar id count sync all loc => do
    let r := (← read).role
    let i ← evalInt loc id
    let c ← evalInt loc count
    emit loc (.namedBar i c sync all (r.warps * 32))
  | .nb_open certain why loc => emit loc (.nbOpen certain why)
  | .nb_rep b key loc => emit loc (.nbRep b key)
  | .bulk_store kind warp lane sym src bytes tmap misses loc => do
    let who : Who := { warp := ← evalInt loc warp, lane := ← lane.mapM (evalInt loc) }
    let lo ← evalInt loc src
    let tm ← tmap.mapM fun (base, a) => return (base, ← evalInt loc a)
    emit loc (.bulkStore kind who sym lo (lo + bytes) tm misses)
  | .bulk_commit loc => emit loc .bulkCommit
  | .bulk_wait n read loc => emit loc (.bulkWait n read)
  | .smem_write sym offsets bytes warp lane sync async cta slot aproxy misses loc => do
    let who : Who := { warp := ← evalInt loc warp, lane := ← lane.mapM (evalInt loc) }
    let offs ← evalTExpr loc offsets
    let os ← activeOffsets loc offs none
    let rank := (← read).rank
    let dst ← ctaOf loc "smem_write" cta
    -- a slot with `cta` (KIR change 24) is the destination CTA's (a multicast or peer landing): P1-3's
    -- `dslot`, never P1-2's `slot` (P1-2 orders such a landing only by its issue)
    let sl ← if cta.isSome then pure none
      else slot.mapM fun (b, i, leader) => slotOf loc b i (if leader then rank - rank % 2 else rank)
    let dsl ← if cta.isNone then pure none else slot.mapM fun (b, i, _) => slotOf loc b i dst
    emit loc (.smemWrite who sync async dst sym (os.map fun o => (o, o + bytes)) sl aproxy dsl misses)
  | .smem_read sym offsets bytes mask warp lane cta loc => do
    let who ← warp.mapM fun w => do pure ({ warp := ← evalInt loc w, lane := ← lane.mapM (evalInt loc) } : Who)
    let offs ← evalTExpr loc offsets
    let os ← activeOffsets loc offs (← mask.mapM (evalTExpr loc))
    emit loc (.smemRead who (← ctaOf loc "smem_read" cta) sym (os.map fun o => (o, o + bytes)))
  | .proxy_fence warp lane cluster loc => do
    let who ← warp.mapM fun w => do pure ({ warp := ← evalInt loc w, lane := ← lane.mapM (evalInt loc) } : Who)
    emit loc (.proxyFence who cluster)
  | .tmap_write base addr warp loc => do
    emit loc (.tmapWrite (← evalInt loc warp) base (← evalInt loc addr))
  | .warp_sync loc => emit loc .warpSync
  | .handoff_put chan value index async loc => do
    let v ← evalInt loc value
    let i := (← (index.mapM (evalInt loc) : M (Option Int))).getD 0
    match async with
    | none =>
      modify fun st => { st with chans := st.chans.insert (chan, i) v }
      emit loc (.handoffPut chan i none)
    | some (cta, bar, idx) =>
      -- KIR change 36: recorded where it lands, for the round of the role's landing on that
      -- slot right before it (the reader's wait of that number on the slot reads it; a ring's
      -- elements share the slot's rounds)
      let s ← slotOf loc bar idx (← ctaOf loc "handoff_put" (some cta))
      let st ← get
      let some n := st.asyncLand[s.key]?
        | throwK loc .limit s!"handoff {elemName (chan, i)}: an async put into {bar}[{s.idx}] of CTA rank {s.cta} before any landing of its role there (KIR change 36)"
      let k := n - 1
      if st.records[((chan, i), s.key, k)]?.any (· != v) then
        throwK loc .limit s!"handoff {elemName (chan, i)}: its putter roles put different values with their async put of round {k + 1} into {bar}[{s.idx}] of CTA rank {s.cta} (KIR change 36)"
      set { st with records := st.records.insert ((chan, i), s.key, k) v }
      emit loc (.handoffPut chan i (some s))
  | .handoff_get chan var index loc => do
    let i := (← (index.mapM (evalInt loc) : M (Option Int))).getD 0
    let st ← get
    let some s := st.lastWait
      | throwK loc .limit s!"handoff {elemName (chan, i)}: a read before any wait of the role (KIR change 17)"
    let k := st.waited.getD s.key 0 - 1
    -- the role's most recent wait whose slot holds a record of the element (KIR change 32)
    let got := st.waitOrder.findSome? fun s' =>
      let k' := st.waited.getD s'.key 0 - 1
      (st.records[((chan, i), s'.key, k')]?).map fun v => (s', k', v)
    match got with
    | some (s', k', v) =>
      set { st with env := st.env.insert var ⟨32, BitVec.ofInt 32 v⟩, imported := true }
      emit loc (.handoff chan i s' k')
    | none =>
      let h := (← read).host
      if h.cursor.isSome then
        -- a cursor run: the putter may not have reached the put (it stopped at a claim the run
        -- does not pin): no value, so a use stops the role (`Host.cursor`), noted for the run
        let why := s!"handoff {elemName (chan, i)}: no record for this read (its putter stopped before the put)"
        set { st with env := st.env.erase var, poison := st.poison.insert var why, missing := st.missing.push loc }
        return
      let bar := ((h.barriers[s.bar]?).map (·.decl.name)).getD "?"
      if h.kernel.roles.any fun r => (stmtsAsyncChans r.body).contains chan then
        throwK loc .limit s!"handoff {elemName (chan, i)}: no asynchronous put into {bar}[{s.idx}] of this CTA is recorded for this role's wait {k + 1} on that slot (KIR change 36)"
      throwK loc .limit s!"handoff {elemName (chan, i)}: its putter role recorded no value at its arrive {k + 1} on {bar}[{s.idx}], which this role's wait {k + 1} on that slot pairs with (KIR change 17)"
  | .gsig tensor idx v data loc => do
    let w ← wordOf loc tensor (← evalInt loc idx)
    let x ← evalInt loc v
    emit loc (.gsig w x)
    let width := (← read).host.syncWidth w.t
    -- a store of a 64-bit word is a tagged store (tag: its high half)
    if width == 64 then
      let u := ((BitVec.ofInt 64 x).toNat : Int)
      modify fun st => { st with puts := st.puts.push (w, u / 2 ^ 32, if data then none else some (u % 2 ^ 32)) }
    -- KIR change 23: in a witness KIR every store, for its takes (a store of data fixes no value)
    if (← read).host.kernel.witness then
      if data then modify fun st => { st with dirty := st.dirty.push w }
      else modify fun st => { st with stores := st.stores.push (w, ((BitVec.ofInt width x).toNat : Int)) }
  | .gwait tensor idx tag var loc => do
    let w ← wordOf loc tensor (← evalInt loc idx)
    let t := ((BitVec.ofInt 32 (← evalInt loc tag)).toNat : Int)
    emit loc (.gwait w t)
    -- the word starts at 0, whose tag is 0: a take of tag 0 reads it, unless a store of the
    -- tag with another value half exists (which of the two it reads depends on the schedule)
    let start : Option (Option Int) := if t == 0 then some (some 0) else none
    let known := match (← read).host.puts[(w, t)]?, start with
      | some p, some s0 => if p == s0 then some p else none
      | some p, none => some p
      | none, s0 => s0
    if ((← read).host.puts[(w, t)]?).isSome && start.isSome && known.isNone then
      throwK loc .limit s!"tagged word {tensor}[{w.e}]: its start value and a store both carry tag {t}, with different values"
    match known, var with
    | some (some v), some (x, wd) => modify fun st => { st with env := st.env.insert x ⟨wd, BitVec.ofInt wd v⟩, imported := true }
    | some none, some (x, _) =>
      let why := s!"tagged word {tensor}[{w.e}]: the store of tag {t} carries data, not the integer this take's value is used as"
      modify fun st => { st with env := st.env.erase x, poison := st.poison.insert x why }
    | some _, none => pure ()
    | none, _ =>
      throw { msg := s!"take of tag {t} of {tensor}[{w.e}]: no store of it is known (blocked)", loc, context := "",
              stop := true, why := .blocked loc, blocked := true, kind := .limit }
  | .gclaim tensor idx v var wd loc => do
    let w ← wordOf loc tensor (← evalInt loc idx)
    let add ← evalInt loc v
    let c ← read
    -- the claims count from the word's start value 0 (KIR change 18); an input that starts it at
    -- another value (the word's metadata contents, KIR change 41) would give them other values
    if let some v0 := (c.host.tensors[w.t]?).bind (·.contents[w.e.toNat]?) then
      if v0 != 0 then
        throwK loc .limit s!"claim on {tensor}[{w.e}]: the input starts the word at {v0}, but the claims count from 0 (KIR change 18)"
    if let some pins := c.host.cursor then
      -- the cursor certificate: the role's k-th claim on the word reads its pinned position;
      -- an unpinned one stops the role there (the certificate's frontier, KV/Cursors.lean)
      let st ← get
      let k := st.claims.getD w 0
      let claimWords := if st.claimWords.contains w then st.claimWords else st.claimWords.push w
      match pins[(w, c.cta, c.ri, k)]? with
      | some p =>
        let old := ((BitVec.ofInt wd ((p : Int) * add)).toNat : Int)
        set { st with claims := st.claims.insert w (k + 1), claimed := st.claimed.push (w, old, add),
                      claimWords, env := st.env.insert var ⟨wd, BitVec.ofInt wd old⟩,
                      poison := st.poison.erase var, claimWordOf := st.claimWordOf.insert var w,
                      imported := true }
        emit loc (.gclaim w add (some old))
      | none =>
        set { st with pending := some (w, k), claimWords }
        let why := s!"claim {k} of this role on {tensor}[{w.e}] is not pinned (the cursor certificate's frontier)"
        throw { msg := why, loc, context := "", stop := true, why := .assume why loc }
      return
    -- KIR change 23: in a witness KIR, a claim of a word left out of the representative
    -- schedule (`evalWitness`) or reached by a write the model does not fix reads no value
    if c.host.kernel.witness && (c.host.excluded.contains w || c.host.dirty.contains w) then
      let why := if c.host.dirty.contains w
        then s!"a claim on {tensor} has no value in the witness run: a write whose value the model does not fix reaches the word"
        else s!"a claim on {tensor} has no value in the witness run: its claims are no outcome of the fetch-adds in the representative schedule, or a store reaches the word"
      modify fun st => { st with env := st.env.erase var, poison := st.poison.insert var why }
      emit loc (.gclaim w add none)
      return
    -- the claimers are the CTAs that claimed on the word in the previous pass, in linear order
    -- (0 of 1 before a pass knows this CTA's turn)
    let turn : Option (Int × Int) := match c.host.claimOrder[w]? with
      | some (m, n) => (m[c.cta]?).map fun k => ((k : Int), (n : Int))
      | none => none
    if turn.isNone && c.host.kernel.witness then
      -- KIR change 23: the witness run's claimer stops at a claim whose turn the pass does not
      -- know (the next pass does: `claimOrderOf`), rather than run on values of another turn
      modify fun st => { st with claimWords := if st.claimWords.contains w then st.claimWords else st.claimWords.push w }
      let why := s!"the turn of this CTA's claims on {tensor}[{w.e}] is known from the next pass"
      throw { msg := why, loc, context := "", stop := true, why := .assume why loc }
    let (i, g) := turn.getD (0, 1)
    let st ← get
    let k := st.claims.getD w 0
    let old := ((BitVec.ofInt wd (((k : Int) * g + i) * add)).toNat : Int)
    set { st with claims := st.claims.insert w (k + 1), claimed := st.claimed.push (w, old, add),
                  claimWords := if st.claimWords.contains w then st.claimWords else st.claimWords.push w,
                  env := st.env.insert var ⟨wd, BitVec.ofInt wd old⟩, poison := st.poison.erase var,
                  claimWordOf := st.claimWordOf.insert var w, imported := true }
    emit loc (.gclaim w add (some old))
  | .rput chan ord field v loc => do
    let o ← evalInt loc ord
    let x ← evalInt loc v
    let st ← get
    match st.relay[(chan, o, field)]? with
    | some y =>
      if y != x then
        throwK loc .limit s!"relay {chan}: slot {o} field {field} written twice with different values ({y}, {x}): not one write per slot"
    | none => set { st with relay := st.relay.insert (chan, o, field) x }
  | .rget chan ord field var wd loc => do
    let o ← evalInt loc ord
    let st ← get
    match st.relay[(chan, o, field)]? with
    | some x => set { st with env := st.env.insert var ⟨wd, BitVec.ofInt wd x⟩, poison := st.poison.erase var,
                              imported := true }
    | none =>
      -- unwritten: an error only where the value is used (a speculated load's is not); a
      -- putter of the channel blocked at a take never writes it: the use blocks this role too
      let why := if st.relay.contains (blockedKey chan) then
          s!"{blockedPrefix}{chan}: slot {o} field {field}, read at {loc}, is one its putter role, blocked at a take, never writes"
        else s!"relay {chan}: the value of slot {o} field {field}, read at {loc} before any write of it by a role of the CTA that puts relay slots, or earlier in this role, is used"
      set { st with env := st.env.erase var, poison := st.poison.insert var why }
  | .gtake tensor idx acc var wd loc => do
    let w ← wordOf loc tensor (← evalInt loc idx)
    let h := (← read).host
    let name := s!"{tensor}[{w.e}]"
    let unknown (why : String) : M Unit := do
      emit loc (.gtake w none)
      throw { msg := s!"take of {name}: {why}", loc, context := "", stop := true,
              why := .assume s!"a take of {tensor} reads no one value in the witness run: {why}" loc }
    if h.dirty.contains w then
      unknown "a write whose value the model does not fix (an atomic, a reduction, a store of data) reaches the word"
    if h.claimOrder.contains w || h.excluded.contains w then
      unknown "the word is claimed too (its fetch-adds change the value a spin reads)"
    -- the values the spin may accept: the word's start value 0 and the stores of the previous
    -- pass, each that the test accepts (evaluated with `var` bound to it)
    let saved := (← get).env[var]?
    let mut hits : Array Int := #[]
    for x in #[(0 : Int)] ++ h.stores.getD w #[] do
      modify fun st => { st with env := st.env.insert var ⟨wd, BitVec.ofInt wd x⟩ }
      if (← evalCond loc acc) && !hits.contains x then hits := hits.push x
    modify fun st => { st with env := match saved with
      | some v => st.env.insert var v
      | none => st.env.erase var }
    match hits.toList with
    | [] =>
      emit loc (.gtake w none)
      throw { msg := s!"take of {name}: no store of it passes the spin's test (blocked)", loc, context := "",
              stop := true, why := .blocked loc, blocked := true, kind := .limit }
    | [x] =>
      emit loc (.gtake w (some x))
      modify fun st => { st with env := st.env.insert var ⟨wd, BitVec.ofInt wd x⟩, poison := st.poison.erase var,
                                 imported := true }
    | _ => unknown "several values pass the spin's test: which one it reads depends on the schedule"
  | .gdirty tensor idx loc => do
    let w ← wordOf loc tensor (← evalInt loc idx)
    emit loc (.gdirty w)
    modify fun st => { st with dirty := st.dirty.push w }
  | .unknown var _ why _ => do
    modify fun st => { st with env := st.env.erase var, poison := st.poison.insert var why }
  | .ctr_init c loc => do emit loc (.ctrInit c (← read).rank)
  | .ctr_add c n cta loc => do
    let r ← ctaOf loc "ctr_add" cta
    emit loc (.ctrAdd c r ((BitVec.ofInt 32 (← evalInt loc n)).toNat : Int))
  | .ctr_wait c cmp bound loc => do
    emit loc (.ctrWait c (← read).rank cmp ((BitVec.ofInt 32 (← evalInt loc bound)).toNat : Int))

def setVar (x : String) (v : Val) : M Unit :=
  modify fun s => { s with env := s.env.insert x v }

/-- Under `Ctx.prof`: `act`, its expression nodes added to the counts of statement loc `key`. -/
@[inline] def profiled {α : Type} (key : String) (act : M α) : M α := do
  if !(← read).prof then return ← act
  let e0 := (← get).evals
  let x ← act
  modify fun s =>
    let (n, k) := s.profLoc.getD key (0, 0)
    { s with profLoc := s.profLoc.insert key (n + 1, k + (s.evals - e0)) }
  return x

/-- The loc of an event (the last field of every constructor). -/
def Event.locOf : Event → Loc
  | .bar_init _ _ _ l | .inval _ _ _ l | .arrive _ _ _ _ _ _ _ l | .commit_arrive _ _ _ l | .expect_tx _ _ _ _ l
  | .wait _ _ _ _ l | .wait_reach _ _ _ l | .tma_load _ _ _ _ _ _ l | .tma_gather4 _ _ _ _ l | .complete_tx _ _ _ _ l | .tma_store _ _ _ l
  | .tma_reduce _ _ _ _ l | .gload _ _ _ l | .gstore _ _ _ _ _ l | .gstore_part _ _ _ _ _ l | .gatomic _ _ _ _ _ _ l
  | .work _ l | .tmem _ _ _ _ _ _ l | .tmem_wait _ _ l
  | .named_bar _ _ _ _ l | .nb_open _ _ l | .nb_rep _ _ l
  | .bulk_store _ _ _ _ _ _ _ _ l | .bulk_commit l | .bulk_wait _ _ l
  | .smem_write _ _ _ _ _ _ _ _ _ _ _ l | .smem_read _ _ _ _ _ _ _ l | .proxy_fence _ _ _ l
  | .tmap_write _ _ _ l | .warp_sync l
  | .handoff_put _ _ _ _ l | .handoff_get _ _ _ l | .gsig _ _ _ _ l | .gwait _ _ _ _ l
  | .gclaim _ _ _ _ _ l | .rput _ _ _ _ l | .rget _ _ _ _ _ l | .gtake _ _ _ _ _ l | .gdirty _ _ l
  | .unknown _ _ _ l | .ctr_init _ l | .ctr_add _ _ _ l | .ctr_wait _ _ _ l => l

mutual
def execStmt : Stmt → M Unit
  | .«let» x e lazy loc => profiled loc do
    if lazy then
      -- KIR change 42: evaluated here, with the values its variables have here, but its events
      -- and failure wait for the first read of `x` (forceLazy): nothing happens here
      -- (only the trace's size is kept, not the state: the trace, not shared, grows and shrinks
      -- in place instead of being copied whole at each lazy `let`)
      let (n, reads0) ← do let st ← get; pure (st.trace.size, st.metaReads)
      let r ← tryCatch (Except.ok <$> withReader (fun c => { c with spec := true }) (evalExpr loc e))
        fun err => pure (Except.error err)
      -- (KIR change 41: the metadata reads of its loads wait for the read too)
      modify fun s =>
        let reads := s.metaReads.toArray.filter fun (k, _) => !reads0.contains k
        let events := s.trace.extract n s.trace.size
        { s with trace := s.trace.shrink n, env := s.env.erase x, poison := s.poison.erase x,
                 metaReads := reads0, lazy := s.lazy.insert x ⟨r, events, reads⟩ }
    -- KIR change 23: in a witness KIR a value made from one the run does not fix has none
    -- either; the role stops only where such a value is used (a condition, an event)
    else if (← read).host.kernel.witness || (← read).host.cursor.isSome then
      tryCatch (do setVar x (← evalExpr loc e)) fun err => do
        unless err.poisoned do throw err
        modify fun st => { st with env := st.env.erase x, poison := st.poison.insert x err.msg }
    else setVar x (← evalExprP loc e)
  | .«for» x lb ub step body loc => do
    let (l, ui, si) ← profiled loc do
      let l ← evalExpr loc lb
      let u ← asW loc (← evalExpr loc ub) l.w
      let s ← asW loc (← evalExpr loc step) l.w
      pure (l, BV.toInt u, BV.toInt s)
    let li := BV.toInt l.bv
    -- A loop with no trips runs nothing whatever its step; one that starts with a step that
    -- is not positive never reaches its upper bound.
    if si ≤ 0 && li < ui then
      throwK loc .kernel s!"for {x}: non-positive step {si} from {li} below {ui}: the loop never ends"
    let trips := if li < ui then ((ui - li + si - 1) / si).toNat else 0
    for k in [0:trips] do
      setVar x ⟨l.w, BV.ofInt l.w (li + k * si)⟩
      execBlock body
  | .«while» c body maxIters loc => do
    let mut exited := false
    for _ in [0:maxIters] do
      if !(← profiled loc (evalCond loc c)) then
        exited := true
        break
      execBlock body
    if !exited && (← evalCond loc c) then
      throwAt loc s!"while loop exceeds max_iters = {maxIters} (a hang of the kernel, or a budget too small for the input)"
  | .«if» c t e loc => do
    if ← profiled loc (evalCond loc c) then execBlock t else execBlock e
  | .event ev => profiled ev.locOf (execEvent ev)
  | .assert c msg loc => profiled loc do
    unless ← evalCond loc c do throwK loc .kernel s!"device assert failed: {msg}"
  | .assume c msg loc => do
    unless ← evalCond loc c do
      throw { msg := s!"assumption does not hold: {msg}", loc, context := "", stop := true,
              why := .assume msg loc }
  -- KIR change 52: value instructions are evaluated by the value layer
  | .val _ _ => pure ()

def execBlock : List Stmt → M Unit
  | [] => pure ()
  | s :: ss => do execStmt s; execBlock ss
end

/-! ## Host setup and the whole run -/

def pidStr (p : Nat × Nat × Nat) : String := s!"({p.1},{p.2.1},{p.2.2})"

/-- The relay slots of a CTA (KIR change 18): (channel, slot, field) -> value. -/
abbrev Relay := Std.HashMap (String × Int × Nat) Int

def runM {α : Type} (h : Host) (pid : Nat × Nat × Nat) (role : Role) (device : Bool) (act : M α)
    (rank : Nat := 0) (records : Handoffs := {}) (cta : Nat := 0) (relay : Relay := {})
    (prof : Bool := false) (ref : Bool := false) (ri : Nat := 0) : EStateM.Result EvalError St α :=
  (act.run { host := h, pid, role, device, rank, cta, prof, ref, ri }).run
    { env := h.params, trace := #[], work := #[], records, relay }

/-- Values of host-side Exprs (params only). -/
def hostInts (h : Host) (es : List Expr) : Except EvalError (Array Int) :=
  let noRole : Role := { name := "host", warps := 1, threads_per_issue := 1, body := [] }
  match runM h (0, 0, 0) noRole false (evalExprs "" es) with
  | .ok vs _ => .ok (vs.map Val.int).toArray
  | .error e _ => .error { e with context := "host" }

/-- Values of Exprs of the launch and the CTA (params, constants, `pid`, `nprog`; KIR change 49)
in CTA `pid`. -/
def ctaInts (h : Host) (pid : Nat × Nat × Nat) (es : List Expr) : Except EvalError (Array Int) :=
  let noRole : Role := { name := "host", warps := 1, threads_per_issue := 1, body := [] }
  match runM h pid noRole true (evalExprs "" es) with
  | .ok vs _ => .ok (vs.map Val.int).toArray
  | .error e _ => .error { e with context := s!"host, cta ({pid.1},{pid.2.1},{pid.2.2})" }

/-- One run of a role (`runRoleRun`): its trace (or error), the CTA's handoff records and relay
slots after it (by an error too), and under `prof` its expression nodes and per-loc statement
counts (KV/Profile.lean). -/
structure RoleRun where
  trace : Except EvalError RoleTrace
  records : Handoffs := {}
  relay : Relay := {}
  evals : Nat := 0
  profLoc : Std.HashMap String (Nat × Nat) := {}

/-- Run role `ri` of CTA `pid` (linear index `cta`) with the CTA's handoff records `records` and
relay slots `relay`; a role that stops (a `metaOob` event, an `assume` that does not hold, a
blocked take) keeps the events up to it and the reason. -/
def runRoleRun (h : Host) (pid : Nat × Nat × Nat) (ri : Nat) (role : Role) (rank : Nat := 0)
    (records : Handoffs := {}) (cta : Nat := 0) (relay : Relay := {}) (prof : Bool := false)
    (ref : Bool := false) : RoleRun :=
  let trace (s : St) (stopped : Bool) (why : StopWhy) (blocked : Bool) : RoleTrace :=
    { role := ri, events := s.trace, stopped, why, claimed := s.claimed, puts := s.puts,
      claimWords := s.claimWords, blocked, stores := s.stores, dirty := s.dirty, placed := s.placed,
      invals := s.invals, metaReads := s.metaReads, ticketBounds := s.ticketBounds,
      exact := !s.imported && s.metaReads.isEmpty, pendingClaim := s.pending,
      missing := s.missing }
  match runM h pid role true (execBlock role.body) rank records cta relay prof ref ri with
  | .ok () s => { trace := .ok (trace s false .metaOob false), records := s.records, relay := s.relay,
                  evals := s.evals, profLoc := s.profLoc }
  | .error e s =>
    { trace := if e.stop then .ok (trace s true e.why e.blocked)
               else .error { e with context := s!"cta {pidStr pid} role {role.name}" },
      records := s.records, relay := s.relay, evals := s.evals, profLoc := s.profLoc }

/-- Trace of role `ri` of CTA `pid` (linear index `cta`), run with the CTA's handoff records
`records` and relay slots `relay`, and those after it (`runRoleRun`); a role that stops (a
`metaOob` event, an `assume` that does not hold, a blocked take) keeps the events up to it and
the reason. -/
def runRole (h : Host) (pid : Nat × Nat × Nat) (ri : Nat) (role : Role) (rank : Nat := 0)
    (records : Handoffs := {}) (cta : Nat := 0) (relay : Relay := {}) :
    Except EvalError (RoleTrace × Handoffs × Relay) :=
  let rr := runRoleRun h pid ri role rank records cta relay
  match rr.trace with
  | .ok t => .ok (t, rr.records, rr.relay)
  | .error e => .error e

def lookup {α : Type} (xs : List (String × α)) (k : String) : Option α :=
  (xs.find? (·.1 == k)).map (·.2)

def hostErr {α : Type} (msg : String) (kind : ErrKind := .unexpected) : Except EvalError α :=
  .error { msg, loc := "", context := "host", kind }

/-- Evaluate params, grid, tensor extents and barrier sizes for one input. -/
def setupHost (k : Kernel) (inp : Input) : Except EvalError Host := do
  let mut params : Std.HashMap String Val := {}
  for p in k.params do
    match lookup inp.params p.name with
    | some v => params := params.insert p.name ⟨p.type.width, BitVec.ofInt p.type.width v⟩
    | none => hostErr s!"input {inp.name} has no value for param {p.name}"
  let h0 : Host := { kernel := k, input := inp, grid := (0, 0, 0), params, tensors := #[],
                     tensorIdx := {}, barriers := #[], barIdx := {} }
  let host := hostInts h0
  let grid ← match inp.grid with
    | some [x, y, z] => pure (x, y, z)
    | some g => hostErr s!"input grid {g} must have 3 entries"
    | none => do
      let g ← host k.grid
      match g.toList with
      | [x, y, z] =>
        if x < 0 || y < 0 || z < 0 then hostErr s!"negative grid {g.toList}" .kernel else pure (x.toNat, y.toNat, z.toNat)
      | _ => hostErr s!"kernel grid {g.toList} must have 3 entries"
  let mut tensors := #[]
  let mut tensorIdx : Std.HashMap String Nat := {}
  for t in k.tensors do
    let shape ← match lookup inp.shapes t.name with
      | some s => pure (s.map Int.ofNat).toArray
      | none => host t.shape
    let strides ← host t.strides
    unless shape.size = strides.size do hostErr s!"tensor {t.name}: shape and strides differ in rank"
    let contents := if t.metadata then (lookup inp.metadata t.name).getD #[] else #[]
    let rowDim := (t.segments.map (·.dim)).getD 0
    let rowStride := strides.getD rowDim 0
    -- Dims with a single coordinate contribute nothing to an offset and are ignored.
    let big := (shape.zip strides).toList.zipIdx.filter fun ((n, _), _) => n > 1
    let rowOuter := ((big.map (·.1.2)).filter (· > rowStride)).toArray.qsort (· > ·)
    let order := (big.toArray.qsort fun ((_, a), _) ((_, b), _) => a > b).map (·.2)
    let spanBelow (j : Nat) (s : Int) : Int :=
      big.foldl (fun acc ((n, si), i) => if i != j && si ≤ s then acc + (n - 1) * si else acc) 0
    let exact := big.all fun ((_, s), j) => 0 < s && spanBelow j s < s
    let storage ← match t.alloc with
      | none => pure none
      | some (a, b) => do
        let ab ← host [a, b]
        let (lo, hi) := (ab[0]!, ab[1]!)
        unless lo ≤ 0 && 0 < hi do
          hostErr s!"tensor {t.name}: storage span [{lo}, {hi}) does not hold its base (KIR change 50)"
        pure (some (lo, hi))
    let info : TensorInfo := { decl := t, shape, strides, contents, rowOuter, order, exact, storage }
    if t.segments.isSome && t.kind == .global && !shape.any (· ≤ 0) && shape.getD rowDim 0 > 1 then
      -- The row of an element offset is read off greedily, dividing by the strides from
      -- the largest down to the row dim's. That is exact only if the row dim's stride and
      -- every larger one exceed the span of all other dims with a smaller or equal stride
      -- (a non-overlapping layout; checked per input, never assumed).
      let rowExact := big.all fun ((_, s), j) =>
        0 ≤ s && ((j != rowDim && s ≤ rowStride) || spanBelow j s < s)
      unless rowExact do
        hostErr s!"segmented tensor {t.name}: strides {strides.toList} for shape {shape.toList} give no unique dim {rowDim} coordinate per offset; rows of offsets are undefined"
    tensorIdx := tensorIdx.insert t.name tensors.size
    tensors := tensors.push info
  let mut barriers := #[]
  let mut barIdx : Std.HashMap String Nat := {}
  let (gx, gy, gz) := grid
  for b in k.barriers do
    if b.count.readsLoad then hostErr s!"barrier {b.name}: its count reads a tensor"
    let num := (← host [b.num]).getD 0 0
    if num < 0 then hostErr s!"barrier {b.name}: negative num {num}"
    -- KIR change 49: a count that reads the CTA's program id, in each CTA (x fastest)
    let counts ← if b.count.readsCta then
        (Array.range (gx * gy * gz)).mapM fun ci => do
          pure ((← ctaInts { h0 with grid } (ci % gx, (ci / gx) % gy, ci / (gx * gy)) [b.count]).getD 0 0)
      else pure #[]
    let count ← if b.count.readsCta then pure (counts.getD 0 0)
      else do pure ((← host [b.count]).getD 0 0)
    barIdx := barIdx.insert b.name barriers.size
    barriers := barriers.push { decl := b, count, num := num.toNat, counts }
  let cluster ← match k.cluster with
    | [x, y, z] =>
      if x = 0 || y = 0 || z = 0 then hostErr s!"cluster dims {k.cluster} must be positive" else pure (x, y, z)
    | c => hostErr s!"cluster dims {c} must have 3 entries"
  let (gx, gy, gz) := grid
  if gx % cluster.1 != 0 || gy % cluster.2.1 != 0 || gz % cluster.2.2 != 0 then
    hostErr s!"grid {pidStr grid} is not a multiple of the cluster dims {pidStr cluster}: the launch fails" .kernel
  pure { h0 with grid, cluster, tensors, tensorIdx, barriers, barIdx }

/-- Linear index (x fastest) of CTA `pid` (`Host.pidAt`'s inverse). -/
def Host.ctaIndex (h : Host) (pid : Nat × Nat × Nat) : Nat :=
  pid.1 + pid.2.1 * h.grid.1 + pid.2.2 * h.grid.1 * h.grid.2.1

/-- Rank of CTA `pid` in its cluster. -/
def Host.rankOf (h : Host) (pid : Nat × Nat × Nat) : Nat :=
  let (cx, cy, cz) := h.cluster
  pid.1 % cx + (pid.2.1 % cy) * cx + (pid.2.2 % cz) * cx * cy

/-- The cluster of CTA `pid` (cluster coordinates). -/
def Host.clusterOf (h : Host) (pid : Nat × Nat × Nat) : Nat × Nat × Nat :=
  (pid.1 / h.cluster.1, pid.2.1 / h.cluster.2.1, pid.2.2 / h.cluster.2.2)

/-! ## Handoffs through shared memory (KIR change 17) -/

mutual
/-- The handoff channels a statement puts (`true`) and gets (`false`). -/
def Stmt.handoffs : Stmt → List (Bool × String)
  | .event (.handoff_put c _ _ _ _) => [(true, c)]
  | .event (.handoff_get c _ _ _) => [(false, c)]
  | .«for» _ _ _ _ b _ => stmtsHandoffs b
  | .«while» _ b _ _ => stmtsHandoffs b
  | .«if» _ t e _ => stmtsHandoffs t ++ stmtsHandoffs e
  | _ => []

def stmtsHandoffs : List Stmt → List (Bool × String)
  | [] => []
  | s :: ss => s.handoffs ++ stmtsHandoffs ss
end

/-- The role group of role `ri` (`Role.group`, else its name). -/
def Kernel.groupOf (k : Kernel) (ri : Nat) : String :=
  match k.roles[ri]? with
  | some r => if r.group.isEmpty then r.name else r.group
  | none => ""

/-- The putter roles of each handoff channel and the order the roles of a CTA run in: the
putters first, so their records exist when another role reads them, and a putter that reads
channels (KIR change 28) after the other putters of those channels, so their records exist
when it reads them (its own channels' records come from its own arrives). Putters of a
channel that are not one role group and a channel no role puts are malformed KIR; putters
that read each other's channels, in a cycle, are a limit (no role can run first). -/
def handoffPlan (k : Kernel) : Except EvalError (Std.HashMap String (List Nat) × List Nat) := do
  let mut putters : Std.HashMap String (List Nat) := {}
  let mut gets : Array (Nat × String) := #[]
  for (r, ri) in k.roles.zipIdx do
    for (put, c) in stmtsHandoffs r.body do
      if !put then
        gets := gets.push (ri, c)
      else
        let ps := putters.getD c []
        if ps.any (k.groupOf · != k.groupOf ri) then
          hostErr s!"handoff channel {c} is put by roles of two groups"
        unless ps.contains ri do putters := putters.insert c (ps ++ [ri])
  let isPutter (ri : Nat) : Bool := putters.toList.any (·.2.contains ri)
  for (ri, c) in gets do
    if !putters.contains c then hostErr s!"handoff channel {c} is read by role {ri} and put by none"
  -- the other putters of the channels a putter reads run before it
  let before (ri : Nat) : List Nat :=
    (gets.toList.filter (·.1 == ri)).flatMap fun (_, c) => (putters.getD c []).filter (· != ri)
  let all := List.range k.roles.length
  let mut done : List Nat := []
  let mut todo := all.filter isPutter
  for _ in all do
    match todo.find? fun ri => (before ri).all done.contains with
    | some ri => done := done ++ [ri]; todo := todo.erase ri
    | none => break
  unless todo.isEmpty do
    hostErr s!"roles {todo} read handoff channels each other puts (a cycle: no role runs first; KIR change 28)" .limit
  pure (putters, done ++ all.filter (!isPutter ·))

/-- What the role traces of a cluster do to the slots of one of its CTAs, per slot key: the
plain `arrive` events of that CTA's roles (role, trace index, arrivals), whether anything
else completes a phase or expects bytes on the slot (an async arrival, transaction bytes, an
arrival from another CTA), and its initial count. -/
structure SlotUse where
  arrives : Array (Nat × Nat × Int) := #[]
  other : Bool := false
  init : Option Int := none

def slotUses (r : Run) (c : CtaTrace) : Std.HashMap SlotKey SlotUse := Id.run do
  let cl := r.host.clusterOf c.pid
  let mut m : Std.HashMap SlotKey SlotUse := {}
  for c' in r.ctas do
    if r.host.clusterOf c'.pid != cl then continue
    for t in c'.roles do
      for (e, p) in t.events.zipIdx do
        let (s, f) : Option Slot × (SlotUse → SlotUse) := match e.ev with
          | .arrive s n false _ =>
            (some s, if c'.pid == c.pid then fun u => { u with arrives := u.arrives.push (t.role, p, n) }
                     else fun u => { u with other := true })
          | .barInit s n => (some s, fun u => { u with init := some n, other := u.other || u.init.any (· != n) })
          | .arrive s _ true _ | .expectTx s _ | .landTx s _ | .tmaLoad _ _ s _ =>
            (some s, fun u => { u with other := true })
          | _ => (none, id)
        if let some s := s then
          if s.cta == c.rank then m := m.insert s.key (f (m.getD s.key {}))
  return m

/-- The phases of a slot (use `u`) and the waits of trace `tw` on it, if every arrival on the
slot is a plain `arrive` of the roles of one group `g` of the CTA, each role arriving with one
count per event and those counts summing to the slot's count, and the waits of `tw` on the
slot wait for parities 0, 1, 0, ... in order. The roles of a group are taken in lockstep, as
P0 takes the threads of one role (references/specs.md): then phase k completes with the k-th
arrive of each role of `g`, and the k-th wait of `tw` returns after that (PTX ISA, mbarrier
phases). Returns `g` and, per wait k of `tw` (while every role of `g` has a k-th arrive), its
trace index and the trace index of the k-th arrive of each role of `g`. -/
def pairing (k : Kernel) (u : SlotUse) (s : Slot) (tw : RoleTrace) :
    Option (String × Array (Nat × Array (Nat × Nat))) := do
  guard !u.other
  let cnt ← u.init
  let (r0, _, _) ← u.arrives[0]?
  let g := k.groupOf r0
  guard (u.arrives.all fun (r, _, _) => k.groupOf r == g)
  let per := (u.arrives.map (·.1)).toList.eraseDups.map fun r => (r, u.arrives.filter (·.1 == r))
  let ns := per.map fun (_, xs) => (xs[0]?.map (·.2.2)).getD 0
  guard ((per.zip ns).all fun ((_, xs), n) => xs.all (·.2.2 == n))
  guard (ns.foldl (· + ·) 0 == cnt)
  let waits := tw.events.zipIdx.filterMap fun (e, p) => match e.ev with
    | .wait s' par => if s'.key == s.key then some (p, par) else none
    | _ => none
  guard (waits.zipIdx.all fun ((_, par), j) => par == ((j % 2 : Nat) : Int))
  let m := (per.map (·.2.size)).foldl min (waits.size)
  return (g, (waits.extract 0 m).zipIdx.map fun ((p, _), j) =>
    (p, per.toArray.map fun (r, xs) => (r, (xs[j]?.map (·.2.1)).getD 0)))

/-- The handoff checks of run `r` (references/kir.md, change 17): each `handoff` read of a
role, its k-th wait on slot s, (1) pairs with the k-th arrive on s of every putter role of the
channel (`pairing`, the putters' group arriving on s), at which the value read was recorded,
so those arrives happened before the read; (2) is not overwritten before it happens: each
putter's next put of the channel after that arrive follows a wait of the putter that pairs
with an arrive of the reading role after the read (`pairing` on that wait's slot, the reading
role's group arriving on it). A read of the reading role's own value (KIR change 28) comes
after that arrive and before its next put of the channel in its trace instead. The reads
either does not show are the run's open reads (`Run.opens`), which KV/Spec/Handoff.lean
decides from the barrier ledgers (KIR change 32). The pairing of each (role, slot) and the puts of each putter are computed once per
CTA. -/
def checkHandoffs (k : Kernel) (r : Run) (putters : Std.HashMap String (List Nat)) :
    Array OpenRead := Id.run do
  let mut out : Array OpenRead := #[]
  for (c, ci) in r.ctas.zipIdx do
    let reads := c.roles.flatMap fun t => t.events.zipIdx.filterMap fun (e, p) => match e.ev with
      | .handoff ch i s j => some (t, p, (ch, i), s, j)
      | _ => none
    if reads.isEmpty then continue
    let uses := slotUses r c
    -- (putter role, channel element) -> the trace indices of its puts, ascending
    let mut puts : Std.HashMap (Nat × String × Int) (Array Nat) := {}
    for t in c.roles do
      for (e, i) in t.events.zipIdx do
        if let .handoffPut ch j none := e.ev then
          puts := puts.insert (t.role, ch, j) ((puts.getD (t.role, ch, j) #[]).push i)
    let mut memo : Std.HashMap (Nat × SlotKey) (Option (String × Array (Nat × Array (Nat × Nat)))) := {}
    for (t, p, ch, s, j) in reads do
      let ps := putters.getD ch.1 []
      let opened (why : String) : OpenRead :=
        { cta := ci, role := t.role, pos := p, chan := ch, slot := s, k := j, putters := ps,
          loc := (t.events[p]?.map (·.loc)).getD "", why }
      let pr ← match memo[(t.role, s.key)]? with
        | some x => pure x
        | none => do
          let x := pairing k (uses.getD s.key {}) s t
          memo := memo.insert (t.role, s.key) x
          pure x
      let some (g, pairs) := pr
        | out := out.push (opened "the waits of the reading role on the slot of its wait do not pair with the arrives on it (another arrival, transaction bytes, counts that do not sum to the slot's, or waits out of parity order)")
      let some (_, arrs) := pairs[j]?
        | out := out.push (opened "its wait has no arrive of every role of the arriving group to pair with")
      unless ps.all (k.groupOf · == g) && ps.all (fun q => arrs.any (·.1 == q)) do
        out := out.push (opened "the arrives its wait pairs with are not those of every putter role")
        continue
      let mut why : Option String := none
      for q in ps do
        let some P := c.roles.find? (·.role == q)
          | why := some "no trace of a putter role"; break
        let a := ((arrs.find? (·.1 == q)).map (·.2)).getD 0
        if q == t.role then
          -- its own value (KIR change 28): read after that arrive, before its next put
          unless a < p do
            why := some "a role reads its own value before the arrive it recorded it at"; break
          if let some n := (puts.getD (q, ch.1, ch.2) #[]).find? (· > a) then
            unless p < n do
              why := some s!"a role reads its own value after its next put of the channel ({(P.events[n]?.map (·.loc)).getD ""})"
              break
          continue
        let some n := (puts.getD (q, ch.1, ch.2) #[]).find? (· > a) | continue
        let mut ordered := false
        for w in [a + 1:n] do
          if let some (.wait d _) := (P.events[w]?.map (·.ev) : Option Ev) then
            let pw ← match memo[(q, d.key)]? with
              | some x => pure x
              | none => do
                let x := pairing k (uses.getD d.key {}) d P
                memo := memo.insert (q, d.key) x
                pure x
            if let some (g', ps') := pw then
              if g' == k.groupOf t.role && ps'.any (fun (w', as') =>
                  w' == w && as'.any fun (q', a') => q' == t.role && a' > p) then
                ordered := true
                break
        unless ordered do
          why := some s!"a putter's next put of the channel ({(P.events[n]?.map (·.loc)).getD ""}) follows no wait that pairs with an arrive of the reading role after this read"
          break
      if let some w := why then out := out.push (opened w)
  return out

/-! ## Relay slots, tagged words and claims (KIR change 18)

The roles of a CTA run in order (`roleOrder`), the CTA's relay slots carried from role to role:
a slot is written once per CTA (trusted), so the order only decides that every get sees it. A
take (`Event.gwait`) reads the value half of the store of its tag, which another CTA makes:
`evalSyncPasses` evaluates the launch in passes, each from the stores of the previous one
(`Host.puts`; none in the first); a take whose store is not known stops its role, blocked. A
claim reads its turn among the CTAs that claimed on the word in the previous pass
(`Host.claimOrder`). The passes end when a pass knows the stores and claimers it started from
(a fixed point): then every take of a role that ran on read the store of its tag, and a role
still blocked waits for a tag no CTA of the launch stores in this run (P0-7's hang,
`Run.hangs`). Trusted, as the relay slots: a tagged word's store of a tag is the one store of
that tag, read by every take of the tag. -/

/-- The relay channels whose slots statements `ss` get (`get`) or put. -/
partial def relayChans (get : Bool) (ss : List Stmt) : List String :=
  ss.foldl (fun acc s => acc ++ match s with
    | .event (.rput chan ..) => if get then [] else [chan]
    | .event (.rget chan ..) => if get then [chan] else []
    | .«for» _ _ _ _ body _ => relayChans get body
    | .«while» _ body _ _ => relayChans get body
    | .«if» _ t e _ => relayChans get t ++ relayChans get e
    | _ => []) []

/-- The order the roles of a CTA run in: the handoff plan's (`handoffPlan`), each role moved
after the roles whose channels it gets, a putter of a relay channel before the roles that get
it and a putter of a handoff channel before the roles that get that (a relay passed on through
a role: the CLC producer's tile ids, read by the consumers, which put their tiles into a
staging channel of the store role); each time the first role in the plan's order all of whose
putters ran, so an order already right is kept. Roles that get each other's channels in a
cycle are a limit (no role can run first). -/
def roleOrder (k : Kernel) (putters : Std.HashMap String (List Nat)) (order : List Nat) :
    Except EvalError (List Nat) := do
  let body (ri : Nat) : List Stmt := (k.roles[ri]?.map (·.body)).getD []
  let hgets (ri : Nat) : List String :=
    (stmtsHandoffs (body ri)).filterMap fun (put, c) => if put then none else some c
  -- a runs before b: b gets a relay or handoff channel a puts
  let dep (a b : Nat) : Bool := a != b &&
    ((relayChans false (body a)).any (relayChans true (body b)).contains ||
     (hgets b).any fun c => (putters.getD c []).contains a)
  let mut rest := order
  let mut out : List Nat := []
  for _ in order do
    match rest.find? fun b => rest.all fun a => !dep a b with
    | some b => out := out ++ [b]; rest := rest.erase b
    | none => break
  unless rest.isEmpty do
    hostErr s!"roles {rest} get relay or handoff channels each other puts (a cycle: no role runs first)" .limit
  pure out

/-- Program id of CTA number `ci` (linear, x fastest). -/
def Host.pidAt (h : Host) (ci : Nat) : Nat × Nat × Nat :=
  let (gx, gy, _) := h.grid
  (ci % gx, (ci / gx) % gy, ci / (gx * gy))

/-- A role that stopped at a certain out-of-bounds access: a `metaOob` or `syncOob` event ends
its trace and every value it bound is one the input fixes (`RoleTrace.exact`), so that access
happens whatever the other roles do. -/
def RoleTrace.certainOob (t : RoleTrace) : Option TEvent :=
  if !(t.stopped && t.exact && t.why == .metaOob) then none else
  t.events.back?.filter fun x => match x.ev with
    | .metaOob .. | .syncOob .. => true
    | _ => false

/-- The model limit `e` raised in a CTA after a role of `traces` (`ctx`: its context) stopped at
a certain out-of-bounds access (`RoleTrace.certainOob`): `e` carrying that access
(`EvalError.certainStop`), which stays P0-1's certain counterexample while the limit leaves the
other specs undecided (Check.lean `report`); any other error as it is. -/
def withCertainStop (traces : Array (RoleTrace × String)) (e : EvalError) : EvalError :=
  if e.kind != .limit || e.certainStop.isSome then e else
  match traces.findSome? fun (t, ctx) => (t.certainOob).map (·, ctx) with
  | some c => { e with certainStop := some c }
  | none => e

/-- Evaluate every role of CTA number `ci` (linear, x fastest), its roles in `order` with the
CTA's handoff records and relay slots carried from role to role, each run made by `run` (role
index, role, the records and relay slots at its start; `runRoleRun` for `evalCta`, a timed one in
KV/Profile.lean); the first error in that order stands. -/
def evalCtaWith {m : Type → Type} [Monad m] (h : Host) (order : List Nat) (ci : Nat)
    (run : Nat → Role → Handoffs → Relay → m RoleRun) : ExceptT EvalError m CtaTrace := do
  let roles := h.kernel.roles.toArray
  let pid := h.pidAt ci
  let mut traces := Array.replicate roles.size ({ role := 0, events := #[], stopped := false } : RoleTrace)
  let mut records : Handoffs := {}
  let mut relay : Relay := {}
  for ri in order do
    if let some role := roles[ri]? then
      let rr ← (run ri role records relay : m RoleRun)
      match rr.trace with
      | .error e =>
        throw (withCertainStop (traces.map fun t => (t, s!"cta {pidStr pid} role {(roles[t.role]?.map (·.name)).getD "?"}")) e)
      | .ok t =>
        traces := traces.set! ri t
        records := rr.records
        -- a putter blocked at a take never writes its later slots
        relay := if t.blocked then (relayChans false role.body).foldl (fun m c => m.insert (blockedKey c) 1) rr.relay
          else rr.relay
  pure { pid, roles := traces, rank := h.rankOf pid }

/-- Evaluate every role of CTA number `ci`, its roles in `order`: `evalCtaWith` with
`runRoleRun`. -/
def evalCta (h : Host) (order : List Nat) (ci : Nat) : Except EvalError CtaTrace :=
  let pid := h.pidAt ci
  let rank := h.rankOf pid
  Id.run (evalCtaWith h order ci fun ri r records relay =>
    pure (runRoleRun h pid ri r rank records ci relay)).run

/-- KIR change 36: the putter roles of a kernel with asynchronous handoff puts (`handoffPlan`),
none for any other kernel. -/
def asyncPutters (k : Kernel) : Option (Nat → Bool) :=
  if k.roles.any (fun r => !(stmtsAsyncChans r.body).isEmpty) then
    match handoffPlan k with
    | .ok (putters, _) => some fun ri => putters.toList.any (·.2.contains ri)
    | .error _ => none
  else none

/-- `h` with new copies of the objects that evaluating a CTA reads (`KV.Copy`): the kernel and
the tensor and barrier tables, a metadata tensor's contents up to 65536 elements (a bigger one
stays shared: every run of `evalAll` would copy it). Equal to `h` (`Host.copy_eq`). -/
def Host.copy (h : Host) : Host :=
  { h with kernel := Copy.kernel h.kernel,
           tensors := h.tensors.map fun t =>
             { t with decl := Copy.tensor t.decl, shape := Copy.ints t.shape, strides := Copy.ints t.strides,
                      contents := if t.contents.size ≤ 65536 then Copy.ints t.contents else t.contents,
                      rowOuter := Copy.ints t.rowOuter, order := t.order.map id },
           barriers := h.barriers.map fun b => { b with decl := Copy.barrier b.decl, counts := Copy.ints b.counts } }

theorem Host.copy_eq (h : Host) : h.copy = h := by
  simp [Host.copy, Copy.kernel_eq, Copy.tensor_eq, Copy.barrier_eq, Copy.ints_eq]

/-- The role puts handoff or relay channels: the CTA's handoff records or relay slots after it
can differ from those before it (`runRoleRun`). A role that puts neither leaves both as they
were (a record is made only of a role's own puts), so no role later in the order depends on it. -/
def Role.writes (role : Role) : Bool :=
  (stmtsHandoffs role.body).any (·.1) || !(relayChans false role.body).isEmpty

/-- A role of a CTA to run (`evalRolesPar`): its CTA's linear index and position in the CTA's
list, its index, and whether it is one of the roles that put handoff or relay channels. -/
structure EvalSlot where
  ci : Nat
  j : Nat
  ri : Nat
  writes : Bool
  deriving Inhabited

/-- The runs of `slots`, a list of roles of some CTAs in the order one after another would run
them, with the handoff records carried across them and each CTA's relay slots from role to role
(`evalCtaWith`, `evalClusterWith`; `records` and `relays` at the list's start): the roles that put
handoff or relay channels (`Role.writes`) one after another on `h`, until the first that fails;
then the others before that one in parallel tasks, each from the records and relay slots at its
place in the list, the first of them on this thread and on `h`, the others in tasks each on a copy
of `h0` of its own (`Host.copy`: `h0` is the host the threads share). Per slot, its run (none
after the first failing writer), and the records and relay slots after the list. -/
def evalRolesPar (h0 h : Host) (slots : Array EvalSlot) (records : Handoffs)
    (relays : Array Relay) : Array (Option RoleRun) × Handoffs × Array Relay := Id.run do
  let roles := h.kernel.roles.toArray
  let mut records := records
  let mut relays := relays
  -- per slot: the writer's run, or the records and relay slots a reader starts from
  let mut plan : Array (Option (Sum RoleRun (Handoffs × Relay))) := Array.replicate slots.size none
  for q in [0:slots.size] do
    let sl := slots[q]!
    let some role := roles[sl.ri]? | continue
    let pid := h.pidAt sl.ci
    if sl.writes then
      let rr := runRoleRun h pid sl.ri role (h.rankOf pid) records sl.ci relays[sl.j]!
      plan := plan.set! q (some (.inl rr))
      match rr.trace with
      | .error _ => break
      | .ok t =>
        records := rr.records
        -- a putter blocked at a take never writes its later slots
        relays := relays.set! sl.j (if t.blocked then
          (relayChans false role.body).foldl (fun m c => m.insert (blockedKey c) 1) rr.relay
          else rr.relay)
    else
      plan := plan.set! q (some (.inr (records, relays[sl.j]!)))
  -- the first of them on this thread, on `h`, while the tasks run
  let first := (Array.range slots.size).find? fun q => match plan[q]! with
    | some (.inr _) => true
    | _ => false
  let tasks := (Array.range slots.size).map fun q => match plan[q]! with
    | some (.inr (recs, rel)) =>
      if first == some q then none else
      let sl := slots[q]!
      some (Task.spawn fun _ =>
        let h' := h0.copy
        let pid := h'.pidAt sl.ci
        (h'.kernel.roles.toArray[sl.ri]?).map fun role => runRoleRun h' pid sl.ri role (h'.rankOf pid) recs sl.ci rel)
    | _ => none
  let here : Option RoleRun := match first with
    | some q => match plan[q]! with
      | some (.inr (recs, rel)) =>
        let sl := slots[q]!
        let pid := h.pidAt sl.ci
        roles[sl.ri]?.map fun role => runRoleRun h pid sl.ri role (h.rankOf pid) recs sl.ci rel
      | _ => none
    | none => none
  let runs := (Array.range slots.size).map fun q => match plan[q]!, tasks[q]! with
    | some (.inl rr), _ => some rr
    | _, some t => t.get
    | some (.inr _), none => here
    | none, none => none
  return (runs, records, relays)

/-- `evalCta h order ci` with the roles that put no handoff or relay channel in parallel tasks
(`evalRolesPar`; `h0`: the host the threads share): the same traces, and the same first error in
`order` (KV/SelfCheck.lean compares the runs). -/
def evalCtaPar (h0 h : Host) (order : List Nat) (ci : Nat) : Except EvalError CtaTrace := Id.run do
  let roles := h.kernel.roles.toArray
  let pid := h.pidAt ci
  let slots : Array EvalSlot := (order.filter (· < roles.size)).toArray.map fun ri =>
    { ci, j := 0, ri, writes := (roles[ri]?.map (·.writes)).getD false }
  let (runs, _, _) := evalRolesPar h0 h slots {} #[{}]
  let mut traces := Array.replicate roles.size ({ role := 0, events := #[], stopped := false } : RoleTrace)
  for q in [0:slots.size] do
    let some rr := runs[q]! | break
    match rr.trace with
    | .error e =>
      return .error (withCertainStop (traces.map fun t =>
        (t, s!"cta {pidStr pid} role {(roles[t.role]?.map (·.name)).getD "?"}")) e)
    | .ok t => traces := traces.set! slots[q]!.ri t
  return .ok { pid, roles := traces, rank := h.rankOf pid }

/-- The CTAs `[lo, hi)` (x-fastest order), one after another, each CTA's roles in `order`, on a
copy of `h` of their own (`Host.copy`); `par`: a CTA's roles that put no handoff or relay channel
in parallel tasks (`evalCtaPar`). -/
def evalCtas (h : Host) (order : List Nat) (lo hi : Nat) (par : Bool := false) : Array (Except EvalError CtaTrace) :=
  let h0 := h
  let h := h.copy
  (Array.range (hi - lo)).map fun j => if par then evalCtaPar h0 h order (lo + j) else evalCta h order (lo + j)

/-- The runs `[lo, hi)` of consecutive CTAs of an `n`-CTA grid that `evalAll`'s threads
evaluate: at most 16, in order, covering `[0, n)`. The threads are outside lean's pool (its
`LKV_LEAN_THREADS` do not bound them), and the cursor certificate evaluates up to 16 nodes at
once (KV/Cursors.lean `chunkSize`), each with runs of its own. -/
def ctaRuns (n : Nat) : Array (Nat × Nat) :=
  let size := (n + 15) / 16
  (Array.range ((n + size - 1) / size)).map fun j => (j * size, min n ((j + 1) * size))

/-- The CTAs of a kernel with asynchronous handoff puts by cluster (KIR change 36): the clusters'
coordinates in the order of their first CTA (x-fastest), and each cluster's CTAs (linear
indexes, ascending). -/
def clusterCtas (h : Host) : Array (Nat × Nat × Nat) × Std.HashMap (Nat × Nat × Nat) (Array Nat) := Id.run do
  let (gx, gy, gz) := h.grid
  let n := gx * gy * gz
  let mut byCluster : Std.HashMap (Nat × Nat × Nat) (Array Nat) := {}
  let mut keys : Array (Nat × Nat × Nat) := #[]
  for ci in [0:n] do
    let cid := h.clusterOf (h.pidAt ci)
    unless byCluster.contains cid do keys := keys.push cid
    byCluster := byCluster.insert cid ((byCluster.getD cid #[]).push ci)
  return (keys, byCluster)

/-- The roles of the CTAs `cs` of one cluster of a kernel with asynchronous handoff puts (KIR
change 36), each run by `run ci ri role records relay`: the putter roles (`isPutter`) of every
CTA of the cluster before any other role of it, so that an asynchronous put's record exists in
the CTA it lands in when that CTA's readers run; the handoff records carried across the
cluster's CTAs (slot keys hold their CTA's rank, so the records of different CTAs do not mix)
and each CTA's relay slots from role to role, as `evalCtaWith`. -/
def evalClusterWith {m : Type → Type} [Monad m] (h : Host) (order : List Nat) (isPutter : Nat → Bool)
    (cs : Array Nat) (run : Nat → Nat → Role → Handoffs → Relay → m RoleRun) :
    ExceptT EvalError m (Array (Nat × CtaTrace)) := do
  let empty : RoleTrace := { role := 0, events := #[], stopped := false }
  let roles := h.kernel.roles.toArray
  let mut traces : Array (Array RoleTrace) := cs.map fun _ => Array.replicate roles.size empty
  let mut relays : Array Relay := cs.map fun _ => {}
  let mut records : Handoffs := {}
  for pass in [true, false] do
    for (ci, j) in cs.zipIdx do
      for ri in order do
        if isPutter ri != pass then continue
        if let some role := roles[ri]? then
          let rr ← (run ci ri role records relays[j]! : m RoleRun)
          match rr.trace with
          | .error e =>
            let named := (traces.zip cs).flatMap fun (ts, c) => ts.map fun t =>
              (t, s!"cta {pidStr (h.pidAt c)} role {(roles[t.role]?.map (·.name)).getD "?"}")
            throw (withCertainStop named e)
          | .ok t =>
            traces := traces.modify j (·.set! ri t)
            records := rr.records
            -- a putter blocked at a take never writes its later slots
            relays := relays.set! j (if t.blocked then
              (relayChans false role.body).foldl (fun m c => m.insert (blockedKey c) 1) rr.relay
              else rr.relay)
  return cs.zipIdx.map fun (ci, j) => (ci, { pid := h.pidAt ci, roles := traces[j]!, rank := h.rankOf (h.pidAt ci) })

/-- The slots of one of `evalClusterWith`'s passes over the CTAs `cs` (`pass`: the putter roles,
`isPutter`, each a writer), in its order. -/
def clusterSlots (h : Host) (order : List Nat) (isPutter : Nat → Bool) (cs : Array Nat) (pass : Bool) :
    Array EvalSlot :=
  let roles := h.kernel.roles.toArray
  (Array.range cs.size).flatMap fun j =>
    (order.filter fun ri => ri < roles.size && isPutter ri == pass).toArray.map fun ri =>
      { ci := cs[j]!, j, ri, writes := pass || (roles[ri]?.map (·.writes)).getD false }

/-- `evalClusterWith`'s putters' pass over the CTAs `cs` of a cluster (`evalRolesPar`, all of them
writers): its runs, and the handoff records and the CTAs' relay slots after it. -/
def clusterPass1 (h0 h : Host) (order : List Nat) (isPutter : Nat → Bool) (cs : Array Nat) :
    Array (Option RoleRun) × Handoffs × Array Relay :=
  evalRolesPar h0 h (clusterSlots h order isPutter cs true) {} (cs.map fun _ => {})

/-- `evalClusterWith h order isPutter cs runRoleRun` from its putters' pass (`p1`,
`clusterPass1`): its other roles (`par`: those that put no handoff or relay channel in parallel
tasks, `evalRolesPar`; else one after another), then the traces and the first error in the order
of the two passes. -/
def clusterPass2 (h0 h : Host) (order : List Nat) (isPutter : Nat → Bool) (cs : Array Nat) (par : Bool)
    (p1 : Array (Option RoleRun) × Handoffs × Array Relay) : Except EvalError (Array (Nat × CtaTrace)) := Id.run do
  let empty : RoleTrace := { role := 0, events := #[], stopped := false }
  let roles := h.kernel.roles.toArray
  let s1 := clusterSlots h order isPutter cs true
  let (runs1, records, relays) := p1
  let pass1Ok := runs1.all fun r => r.any fun rr => rr.trace.isOk
  let s2 := (clusterSlots h order isPutter cs false).map fun sl => { sl with writes := sl.writes || !par }
  let runs2 := if pass1Ok then (evalRolesPar h0 h s2 records relays).1 else #[]
  let mut traces : Array (Array RoleTrace) := cs.map fun _ => Array.replicate roles.size empty
  for (slots, runs) in [(s1, runs1), (s2, runs2)] do
    for q in [0:runs.size] do
      let some rr := runs[q]! | break
      let sl := slots[q]!
      match rr.trace with
      | .error e =>
        let named := (traces.zip cs).flatMap fun (ts, c) => ts.map fun t =>
          (t, s!"cta {pidStr (h.pidAt c)} role {(roles[t.role]?.map (·.name)).getD "?"}")
        return .error (withCertainStop named e)
      | .ok t => traces := traces.modify sl.j (·.set! sl.ri t)
  return .ok ((Array.range cs.size).map fun j =>
    (cs[j]!, { pid := h.pidAt cs[j]!, roles := traces[j]!, rank := h.rankOf (h.pidAt cs[j]!) }))

/-- `evalAll` for a kernel with asynchronous handoff puts (KIR change 36): each cluster's roles
as `evalClusterWith` runs them (`runRoleRun`), the clusters in parallel, as `evalAll` runs CTAs:
in threads of consecutive clusters (`ctaRuns`), each on its own copy of the host (`ref`: a task
per cluster, on `h`); the first error in cluster order (by first CTA), then in run order,
stands. -/
def evalAllAsync (h : Host) (order : List Nat) (isPutter : Nat → Bool) (ref : Bool := false) :
    Except EvalError (Array CtaTrace) := do
  let (gx, gy, gz) := h.grid
  let n := gx * gy * gz
  let (keys, byCluster) := clusterCtas h
  let runCluster (h : Host) (cs : Array Nat) : Except EvalError (Array (Nat × CtaTrace)) :=
    Id.run (evalClusterWith h order isPutter cs fun ci ri role records relay =>
      let pid := h.pidAt ci
      pure (runRoleRun h pid ri role (h.rankOf pid) records ci relay (ref := ref))).run
  -- `ref`: a task per cluster on `h`; else threads of consecutive clusters, each on its own copy
  -- of `h` (`evalAll`'s runs)
  let xs := if ref then parMap (fun cid => runCluster h (byCluster.getD cid #[])) keys
    else
      -- first every cluster's putters' pass; then its other roles, those that put no handoff or
      -- relay channel in parallel tasks in a cluster of a run of few clusters or whose putters'
      -- pass holds at least a 16th of the events of all of them (`clusterPass2`), else one after
      -- another
      let runs := ctaRuns keys.size
      let p1s := (parMapDedicated (fun ((lo, hi) : Nat × Nat) =>
        let h' := h.copy
        (keys.extract lo hi).map fun cid => clusterPass1 h h' order isPutter (byCluster.getD cid #[])) runs).flatten
      let evs : Array Nat := p1s.map fun (rs, _, _) => rs.foldl (init := 0) fun n r => match r with
        | some { trace := .ok t, .. } => n + t.events.size
        | _ => n
      let total := evs.foldl (· + ·) 0
      let par (c : Nat) : Bool := keys.size ≤ 16 || (0 < total && total ≤ 16 * evs[c]!)
      (parMapDedicated (fun ((lo, hi) : Nat × Nat) =>
        let h' := h.copy
        (Array.range (hi - lo)).map fun d =>
          clusterPass2 h h' order isPutter (byCluster.getD keys[lo + d]! #[]) (par (lo + d)) p1s[lo + d]!) runs).flatten
  let mut out : Array (Option CtaTrace) := Array.replicate n none
  for x in xs do
    for (ci, t) in ← x do
      out := out.set! ci (some t)
  return out.filterMap id

/-- Every CTA of the grid (x-fastest order), each CTA's roles in `order`, in parallel threads
(`parMapDedicated`) of consecutive CTAs (`ctaRuns`), each on its own copy of `h` (`evalCtas`:
threads that read the same objects contend for their reference counts); the first error in CTA
order stands, as in a loop that stops there. A kernel with asynchronous handoff puts goes a
cluster at a time (`evalAllAsync`, KIR change 36). -/
def evalAll (h : Host) (order : List Nat) : Except EvalError (Array CtaTrace) := do
  if let some isPutter := asyncPutters h.kernel then return ← evalAllAsync h order isPutter
  let (gx, gy, gz) := h.grid
  let n := gx * gy * gz
  -- (a run of few CTAs: a CTA's roles that put no handoff or relay channel in parallel tasks)
  let xs := (parMapDedicated (fun (lo, hi) => evalCtas h order lo hi (par := n ≤ 16)) (ctaRuns n)).flatten
  let mut ctas := Array.emptyWithCapacity n
  for x in xs do
    ctas := ctas.push (← x)
  pure ctas

/-- The tagged stores of a run: (word, tag) -> value half; two stores of one tag with
different values are a model limit. -/
def putsOf (h : Host) (ctas : Array CtaTrace) : Except EvalError (Std.HashMap (Word × Int) (Option Int)) := do
  let mut m : Std.HashMap (Word × Int) (Option Int) := {}
  for c in ctas do
    for t in c.roles do
      for (w, tag, v) in t.puts do
        match m[(w, tag)]? with
        | some v0 =>
          if v0 != v then
            let name := (h.tensors[w.t]?.map (·.decl.name)).getD "?"
            throw { msg := s!"tagged word {name}[{w.e}]: tag {tag} stored with two values ({v0}, {v})",
                    loc := "", context := "run", kind := .limit }
        | none => m := m.insert (w, tag) v
  return m

/-- The claimers of a run: per word, the CTAs that claimed on it, in linear order. -/
def claimOrderOf (ctas : Array CtaTrace) : Std.HashMap Word (Std.HashMap Nat Nat × Nat) := Id.run do
  let mut by_ : Std.HashMap Word (Array Nat) := {}
  for (c, ci) in ctas.zipIdx do
    for t in c.roles do
      for w in t.claimWords do
        let xs := by_.getD w #[]
        if !xs.contains ci then by_ := by_.insert w (xs.push ci)
  let mut out := {}
  for (w, xs) in by_.toList do
    out := out.insert w (xs.zipIdx.foldl (init := {}) (fun m (ci, k) => m.insert ci k), xs.size)
  return out

/-- KIR change 38: the claim order with the turns `pins` fixes for a word put in place of the
pass's, where the pin names exactly the word's claimers (else the pass's turns stay, which the
ticket certificate sees in the run's order). -/
def pinTurns (claims : Std.HashMap Word (Std.HashMap Nat Nat × Nat))
    (pins : Std.HashMap Word (Std.HashMap Nat Nat)) : Std.HashMap Word (Std.HashMap Nat Nat × Nat) :=
  pins.fold (init := claims) fun acc w m => match acc[w]? with
    | some (old, n) =>
      if old.size == m.size && m.toList.all (fun (c, _) => old.contains c) then acc.insert w (m, n) else acc
    | none => acc

def samePuts (a b : Std.HashMap (Word × Int) (Option Int)) : Bool :=
  a.size == b.size && a.toList.all fun (k, v) => b[k]? == some v

def sameOrder (a b : Std.HashMap Word (Std.HashMap Nat Nat × Nat)) : Bool :=
  a.size == b.size && a.toList.all fun (w, (m, n)) => match b[w]? with
    | some (m', n') => n == n' && m.size == m'.size && m.toList.all fun (k, v) => m'[k]? == some v
    | none => false

/-- KIR change 23: the stores of a run, per word its distinct stored values (every width), and
the words its writes the model does not fix reached (`gdirty`, stores of data). -/
def storesOf (ctas : Array CtaTrace) : Std.HashMap Word (Array Int) × Std.HashSet Word := Id.run do
  let mut m : Std.HashMap Word (Array Int) := {}
  let mut d : Std.HashSet Word := {}
  for c in ctas do
    for t in c.roles do
      for (w, v) in t.stores do
        let xs := m.getD w #[]
        unless xs.contains v do m := m.insert w (xs.push v)
      for w in t.dirty do
        d := d.insert w
  return (m, d)

def sameStores (a b : Std.HashMap Word (Array Int)) : Bool :=
  a.size == b.size && a.toList.all fun (w, xs) => match b[w]? with
    | some ys => xs.size == ys.size && xs.all ys.contains
    | none => false

/-- The passes of a run with sync tensors (module section above), each pass's CTAs evaluated by
`all` (`evalAll`; KV/SelfCheck.lean's reference evaluation passes its sequential loop), and
their number. The CTAs of a pass read only the stores and claimers of the previous one, so a
pass may evaluate them in any order. -/
def evalSyncPassesWith (all : Host → Except EvalError (Array CtaTrace)) (h : Host)
    (maxPasses : Nat := 256) : Except EvalError (Run × Nat) := do
  let mut h := h
  for p in [0:maxPasses] do
    let ctas ← all h
    let puts ← putsOf h ctas
    let claims := pinTurns (claimOrderOf ctas) h.turnPins
    -- (only a witness KIR's roles record stores and dirty words: KIR change 23)
    let (stores, dirty) := storesOf ctas
    if samePuts puts h.puts && sameOrder claims h.claimOrder &&
        (!h.kernel.witness || sameStores stores h.stores && dirty.size == h.dirty.size &&
          dirty.toList.all h.dirty.contains) then
      return ({ host := h, ctas }, p + 1)
    h := { h with puts, claimOrder := claims, stores, dirty }
  throw { msg := s!"tagged words and claims: no pass of {maxPasses} starts from the stores and claimers it ends with",
          loc := "", context := "run", kind := .limit }

/-- The passes of a run with sync tensors (module section above). -/
def evalSyncPasses (h : Host) (order : List Nat) (maxPasses : Nat := 256) : Except EvalError Run :=
  (·.1) <$> evalSyncPassesWith (evalAll · order) h maxPasses

/-- Per claimed word (in the order of its first claim), why its claim assignment is not an
outcome of the fetch-adds: the old values its claims read must be exactly `0, v, …, (T - 1) v`
(T claims of `v`): every claiming CTA claims until its turn runs past the work, so no value is
skipped. -/
def claimChainProblems (r : Run) : Array (Word × String) := Id.run do
  let mut byWord : Std.HashMap Word (Array (Int × Int)) := {}
  let mut order : Array Word := #[]
  for c in r.ctas do
    for t in c.roles do
      for (w, old, add) in t.claimed do
        if !byWord.contains w then order := order.push w
        byWord := byWord.insert w ((byWord.getD w #[]).push (old, add))
  let mut out := #[]
  for w in order do
    let xs := byWord.getD w #[]
    let name := s!"{(r.host.tensors[w.t]?.map (·.decl.name)).getD "?"}[{w.e}]"
    let v := (xs[0]?.map (·.2)).getD 1
    if v == 0 || xs.any (·.2 != v) then
      out := out.push (w, s!"the claims on {name} add different or zero amounts")
      continue
    let m : Int := 2 ^ r.host.syncWidth w.t
    let ds := xs.map fun (o, _) => o % m
    if ds.any (· % v != 0) then
      out := out.push (w, s!"a claim on {name} reads a value off the chain j x {v}")
      continue
    let ks := (ds.map (· / v)).qsort (· < ·)
    if ks.zipIdx.any fun (k, j) => k != (j : Int) then
      out := out.push (w, s!"the {xs.size} claims on {name} read j x {v} for j = {(ks.toList.take 6)}…, not 0..{xs.size - 1} (a CTA stops claiming before its turn runs past the work)")
  return out

/-- The claim assignment is an outcome of the fetch-adds (`claimChainProblems` finds no
word). Why not, else `none`. -/
def claimsFeasible (r : Run) : Option String := (claimChainProblems r)[0]?.map (·.2)

/-- The CTAs each CTA of `r` reaches (KIR change 18): t takes a tag a store of s carries (KIR
change 23: or a stored value of a word s stores to), through any chain of CTAs; the CTAs of one
cluster, and of one `Input.syncGroups` group, reach each other. -/
def reaches (r : Run) : Array (Array Bool) := Id.run do
  let n := r.ctas.size
  let mut storers : Std.HashMap (Word × Int) (Array Nat) := {}
  for (c, ci) in r.ctas.zipIdx do
    for t in c.roles do
      for (w, tag, _) in t.puts do
        let xs := storers.getD (w, tag) #[]
        unless xs.contains ci do storers := storers.insert (w, tag) (xs.push ci)
  -- KIR change 23: every storer of a word reaches each CTA that takes a stored value of it
  let mut wordStorers : Std.HashMap Word (Array Nat) := {}
  for (c, ci) in r.ctas.zipIdx do
    for t in c.roles do
      for (w, _) in t.stores do
        let xs := wordStorers.getD w #[]
        unless xs.contains ci do wordStorers := wordStorers.insert w (xs.push ci)
  let mut succ : Array (Array Nat) := Array.replicate n #[]
  for (c, ci) in r.ctas.zipIdx do
    for t in c.roles do
      for e in t.events do
        let from_ := match e.ev with
          | .gwait w tag => storers.getD (w, tag) #[]
          | .gtake w _ => wordStorers.getD w #[]
          | _ => #[]
        for s in from_ do
          unless s == ci || succ[s]!.contains ci do succ := succ.modify s (·.push ci)
  let mut groups : List (List Nat) := r.host.input.syncGroups
  if r.host.csize > 1 then
    let mut byCluster : Std.HashMap (Nat × Nat × Nat) (List Nat) := {}
    for (c, ci) in r.ctas.zipIdx do
      let k := r.host.clusterOf c.pid
      byCluster := byCluster.insert k (ci :: byCluster.getD k [])
    groups := groups ++ byCluster.toList.map (·.2)
  for g in groups do
    for a in g do
      for b in g do
        if a != b && a < n && b < n && !succ[a]!.contains b then succ := succ.modify a (·.push b)
  let mut out := #[]
  for s in [0:n] do
    let mut seen := Array.replicate n false
    let mut stack := succ[s]!
    while !stack.isEmpty do
      let x := stack.back!
      stack := stack.pop
      unless seen[x]! do
        seen := seen.set! x true
        stack := stack ++ succ[x]!
    out := out.push seen
  return out

/-- Whether event `e` of a role may let another role or CTA synchronize with what the role did
before it (`claimQuiet`), conservatively: every event but a wait, a take, a global load or plain
store, a TMA store or reduction, a handoff record or read, the P1 and P0-6 bookkeeping, a named
barrier event no other role can need (`freeBar`) and a store to a 32-bit sync word no role
takes (`taken`: no take can read it; a claim that reads it is `claimStoreProblems`' concern).
An arrive, transaction bytes, a barrier init or inval, a claim or atomic, a tagged store and
every event kind not listed here (e.g. a later one) may. -/
def mayRelease (freeBar : Int → Bool) (taken : Word → Bool) (wide : Word → Bool) : Ev → Bool
  | .wait .. | .gload .. | .gstore .. | .gpart .. | .tmaStore .. | .tmaReduce .. | .work .. | .overflow ..
  | .metaOob .. | .tmem .. | .tmemWait .. | .nbOpen .. | .nbRep .. | .bulkStore .. | .bulkCommit
  | .bulkWait .. | .smemWrite .. | .smemRead .. | .proxyFence .. | .tmapWrite .. | .warpSync
  | .handoffPut .. | .handoff .. | .syncOob .. | .gwait .. | .gtake .. | .gdirty .. => false
  | .tmaWrap _ _ _ _ ev => ev == "gatomic"  -- (KIR change 47: as the access it replaces)
  | .namedBar id _ _ _ _ => !freeBar id
  | .gsig w _ => wide w || taken w
  | _ => true

/-- Whether role `a`'s named barrier events on `id` after its first `pre` ones are needed by
no other role of CTA trace `c`: no other role uses `id`; or the barrier is a lockstep one, each
of its instances one `bar.sync` of every role that uses it (every event a sync with the same
`count`, each role's with the same thread count, those summing to `count`: a role blocked in
an instance arrives once per instance, so the k-th instance completes on every role's k-th
event), and no other role has more than `pre` events on it (none waits for an instance past
role `a`'s first `pre`). -/
def barFree (c : CtaTrace) (a : Nat) (id : Int) (pre : Nat) : Bool := Id.run do
  let mut evs : Array (Nat × Int × Bool × Int) := #[]  -- (role, count, sync, threads)
  for t in c.roles do
    for e in t.events do
      if let .namedBar id' cnt sync _ th := e.ev then
        if id' == id then evs := evs.push (t.role, cnt, sync, th)
  if evs.all (·.1 == a) then return true
  let some (_, cnt, _, _) := evs[0]? | return true
  let roles := evs.foldl (fun (rs : List Nat) x => if rs.contains x.1 then rs else x.1 :: rs) []
  let thOf := fun r => (evs.find? (·.1 == r)).map (·.2.2.2) |>.getD 0
  let lockstep := evs.all (fun (r, n, sy, th) => n == cnt && sy && th == thOf r) &&
    roles.foldl (fun acc r => acc + thOf r) 0 == cnt
  return lockstep && roles.all fun r => r == a || (evs.filter (·.1 == r)).size ≤ pre

/-- The sync words some role of run `r` takes (`gwait`, `gtake`). -/
def takenWords (r : Run) : Std.HashSet Word := Id.run do
  let mut takes : Std.HashSet Word := {}
  for c in r.ctas do
    for t in c.roles do
      for e in t.events do
        match e.ev with
        | .gwait w _ | .gtake w _ => takes := takes.insert w
        | _ => pure ()
  return takes

/-- Whether every named barrier event on `id` in CTA trace `c` is a `bar.sync` with the same
count, each role's with the same thread count, those of the roles that use it summing to the
count: each instance completes on one sync of every role that uses it (the k-th on every role's
k-th sync), so a role's sync releases the other roles' events after their own sync of that
instance and nothing before it. -/
def lockstepBar (c : CtaTrace) (id : Int) : Bool := Id.run do
  let mut evs : Array (Nat × Int × Bool × Int) := #[]  -- (role, count, sync, threads)
  for t in c.roles do
    for e in t.events do
      if let .namedBar id' cnt sync _ th := e.ev then
        if id' == id then evs := evs.push (t.role, cnt, sync, th)
  let some (_, cnt, _, _) := evs[0]? | return true
  let roles := evs.foldl (fun (rs : List Nat) x => if rs.contains x.1 then rs else x.1 :: rs) []
  let thOf := fun r => (evs.find? (·.1 == r)).map (·.2.2.2) |>.getD 0
  return evs.all (fun (r, n, sy, th) => n == cnt && sy && th == thOf r) &&
    roles.foldl (fun acc r => acc + thOf r) 0 == cnt

/-- The index after role trace `t`'s `k`-th (0-based) named barrier event on `id`, if any. -/
def afterBarInstance (t : RoleTrace) (id : Int) (k : Nat) : Option Nat := Id.run do
  let mut n := 0
  for (e, j) in t.events.zipIdx do
    if let .namedBar id' .. := e.ev then
      if id' == id then
        if n == k then return some (j + 1)
        n := n + 1
  return none

/-- CTA `ci`'s claims on word `w` are quiet: every role of the CTA that claims on `w` makes no
event after its first claim on `w` that may let another role or CTA synchronize with it
(`mayRelease`; `taken`: `takenWords`), its trace did not stop early, the CTA is in no
`Input.syncGroups` group and the KIR drops no spin (KIR change 29: `Kernel.spins`), whose
synchronization the traces do not show. Then no event of
another role or CTA follows such a claim in every execution: the claim can be delayed past any
other CTA's claim, so its turn is free. A claiming role may also sync after the claim on a
lockstep named barrier (`lockstepBar`, e.g. a barrier of the parts of a split role, KIR change
17, or a warp-specialize fork barrier of every role): each role it releases so, from the
instance it releases, and each role those release in turn, is held to the same. -/
def claimQuiet (r : Run) (taken : Std.HashSet Word) (ci : Nat) (w : Word) : Bool := Id.run do
  -- KIR change 29: dropped spins on shared memory synchronize where the traces show nothing
  if r.host.kernel.spins then return false
  if r.host.input.syncGroups.any (fun g => g.length > 1 && g.contains ci) then return false
  let some c := r.ctas[ci]? | return false
  let wide := fun (w' : Word) => r.host.syncWidth w'.t == 64
  let traceOf := fun (ri : Nat) => c.roles.find? (·.role == ri)
  for t in c.roles do
    let some i := t.events.findIdx? (fun e => match e.ev with
      | .gclaim w' _ _ => w' == w
      | _ => false) | continue
    -- per role of the CTA, the first of its events a claim of `t` may precede
    let mut cut : Std.HashMap Nat Nat := ({} : Std.HashMap Nat Nat).insert t.role (i + 1)
    let mut work := [t.role]
    let mut steps := 0
    while !work.isEmpty && steps < 64 * (c.roles.size + 1) do
      steps := steps + 1
      let y := work.head!
      work := work.tail
      let some ty := traceOf y | return false
      let from_ := cut.getD y ty.events.size
      let pre := fun id => ((ty.events.toList.take from_).filter fun e => match e.ev with
        | .namedBar id' .. => id' == id
        | _ => false).length
      let free := fun id => lockstepBar c id || barFree c y id (pre id)
      if ty.stopped || (ty.events.toList.drop from_).any (fun e => mayRelease free taken.contains wide e.ev) then
        return false
      -- the roles this role's syncs on lockstep barriers release, from the instance released
      for (e, j) in ty.events.zipIdx do
        if j < from_ then continue
        if let .namedBar id .. := e.ev then
          if lockstepBar c id then
            let k := ((ty.events.toList.take j).filter fun e' => match e'.ev with
              | .namedBar id' .. => id' == id
              | _ => false).length
            for tx in c.roles do
              let x := tx.role
              if x == y then continue
              if let some pos := afterBarInstance tx id k then
                if cut[x]?.all (pos < ·) then
                  cut := cut.insert x pos
                  work := x :: work
    if !work.isEmpty then return false
  return true

/-- Per claimed word, why the representative claim order (`Event.gclaim`: in each round the
claiming CTAs claim in linear turn order) may contradict the order the run's synchronization
imposes between CTAs, conservatively: where CTA s reaches CTA t (`reaches`), every claim of s on
a word must come before every claim of t on it, i.e. s claims on it once, in an earlier turn;
unless s's claims on the word are quiet (`claimQuiet`): nothing of t then follows them, in any
execution, so they need not come first (e.g. last-arriver tickets of the CTAs of a cluster,
which reach each other, taken after their last synchronization). -/
def claimTurnProblems (r : Run) : Array (Word × String) := Id.run do
  if r.host.claimOrder.isEmpty then return #[]
  let mut count : Std.HashMap (Word × Nat) Nat := {}
  for (c, ci) in r.ctas.zipIdx do
    for t in c.roles do
      for (w, _, _) in t.claimed do
        count := count.insert (w, ci) (count.getD (w, ci) 0 + 1)
  let reach := reaches r
  let taken := takenWords r
  let mut out := #[]
  for (w, (turn, _)) in r.host.claimOrder.toList do
    let name := s!"{(r.host.tensors[w.t]?.map (·.decl.name)).getD "?"}[{w.e}]"
    -- the claiming CTAs whose claims on w are quiet (computed once per word)
    let quiet : Std.HashSet Nat := turn.toList.foldl (init := {}) fun q (s, _) =>
      if claimQuiet r taken s w then q.insert s else q
    let bad := turn.toList.findSome? fun (s, ts) => turn.toList.findSome? fun (t, tt) =>
      let ks := count.getD (w, s) 0
      if s != t && (reach[s]?.bind (·[t]?)).getD false && (ks > 1 || ts ≥ tt) && !quiet.contains s then
        some s!"CTA {s} reaches CTA {t} (tagged words, cluster or protocol region), but claims on {name} {ks} time(s) in turn {ts} against turn {tt}: the turns may contradict that order"
      else none
    if let some why := bad then out := out.push (w, why)
  return out

/-- The representative claim order is consistent with the order the run's synchronization
imposes between CTAs (`claimTurnProblems` finds no word). Why not, else `none`. -/
def claimTurnsFeasible (r : Run) : Option String := (claimTurnProblems r)[0]?.map (·.2)

/-- Per claimed word that a role stores to (`gsig`), why a claim may read that store: the claims
read the representative schedule's turns, which no store changes only if every store on the word
follows its last claim (the one reading the highest value) in the trace of the role that makes
that claim, e.g. a last arriver that resets its ticket word for the next launch. -/
def claimStoreProblems (r : Run) : Array (Word × String) := Id.run do
  let mut top : Std.HashMap Word Int := {}
  for c in r.ctas do
    for t in c.roles do
      for (w, old, _) in t.claimed do
        top := top.insert w (max old (top.getD w old))
  if top.isEmpty then return #[]
  let mut out := #[]
  for c in r.ctas do
    for t in c.roles do
      for e in t.events, j in [0:t.events.size] do
        let .gsig w _ := e.ev | continue
        let some last := top[w]? | continue
        if out.any (·.1 == w) then continue
        let after := (t.events.toList.take j).any fun x => match x.ev with
          | .gclaim w' _ (some old) => w' == w && old == last
          | _ => false
        unless after do
          let name := s!"{(r.host.tensors[w.t]?.map (·.decl.name)).getD "?"}[{w.e}]"
          out := out.push (w, s!"a store to the claimed word {name} at {e.loc} does not follow the word's last claim in the same role, so a claim may read it")
  return out

/-- The mbarrier slot a barrier event acts on (`none` for every other event). -/
def Ev.barSlot? : Ev → Option Slot
  | .barInit s _ | .inval s _ | .arrive s .. | .expectTx s _ | .wait s _ | .tmaLoad _ _ s _ | .landTx s _ => some s
  | _ => none

/-- KIR change 33: the first mbarrier object a role invalidated whose events (barrier events
of any role of its cluster, in any of its CTAs) the model cannot place, because another role
names it too: an object initialized more than once (the inits may be lifetimes apart: which
lifetime each event of another role falls in, or whether another role's bar_init follows an
inval, is not known; Eval.lean tracks the lifetimes of an object in each role's own order),
and with `p1` (a P1 KIR, whose specs rest on the happens-before of every slot) any (which side
of the inval each event of another role falls on is not known). Its loc (the role's `bar_init`
after its inval if any, else the inval), context and message: a model limit (`checkRun`). -/
def sharedLifetime (r : Run) (p1 : Bool) : Option (Loc × String × String) := Id.run do
  if r.ctas.all (·.roles.all (·.invals.isEmpty)) then return none
  let h := r.host
  let name (ri : Nat) : String := (h.kernel.roles[ri]?.map (·.name)).getD s!"#{ri}"
  -- the clusters' CTAs (indices into `r.ctas`), in the order of their first CTA
  let mut byCluster : Std.HashMap (Nat × Nat × Nat) Nat := {}
  let mut clusters : Array (Array Nat) := #[]
  for (c, i) in r.ctas.zipIdx do
    match byCluster[h.clusterOf c.pid]? with
    | some k => clusters := clusters.modify k (·.push i)
    | none =>
      byCluster := byCluster.insert (h.clusterOf c.pid) clusters.size
      clusters := clusters.push #[i]
  for cl in clusters do
    let ctas := cl.filterMap (r.ctas[·]?)
    let objs := ctas.foldl (init := (#[] : Array (Nat × Nat × Nat))) fun acc c =>
      c.roles.foldl (init := acc) fun acc t => t.invals.foldl (init := acc) fun acc x =>
        if acc.contains x.1 then acc else acc.push x.1
    if objs.isEmpty then continue
    -- per invalidated object: the roles naming it (program id, role) and its bar_inits
    let mut uses : Std.HashMap (Nat × Nat × Nat) (Array ((Nat × Nat × Nat) × Nat)) := {}
    let mut inits : Std.HashMap (Nat × Nat × Nat) Nat := {}
    for c in ctas do
      for t in c.roles do
        for e in t.events do
          if let some s := e.ev.barSlot? then
            if objs.contains s.obj then
              let us := uses.getD s.obj #[]
              if !us.contains (c.pid, t.role) then uses := uses.insert s.obj (us.push (c.pid, t.role))
              if e.ev matches .barInit .. then inits := inits.insert s.obj (inits.getD s.obj 0 + 1)
    for c in ctas do
      for t in c.roles do
        for (obj, iloc, rloc) in t.invals do
          let n := inits.getD obj 0
          let others := (uses.getD obj #[]).filter (· != (c.pid, t.role))
          if others.isEmpty || !(p1 || 2 ≤ n) then continue
          let slot := s!"{(h.barriers[obj.1]?.map (·.decl.name)).getD "?"}[{obj.2.1}]"
          let who := ", ".intercalate (others.toList.map fun (pid, ri) =>
            if h.csize ≤ 1 then name ri else s!"{name ri} of cta {pidStr pid}")
          let context := s!"cta {pidStr c.pid} role {name t.role}"
          let why := "(KIR change 33 decides the lifetimes of a slot only its own role uses)"
          return some <|
            if n < 2 then
              (iloc, context, s!"mbarrier.inval of {slot} in a P1 KIR, a slot that role(s) {who} also use: the order of their events and the inval is not modeled, and the P1 specs rest on it {why}")
            else match rloc with
              | some l => (l, context, s!"bar_init of {slot} after its mbarrier.inval at {iloc}: a second lifetime of a slot that role(s) {who} also use, which the model does not track {why}")
              | none => (iloc, context, s!"mbarrier.inval of {slot}, a slot initialized {n} times that role(s) {who} also use: which lifetime each of their events falls in is not modeled {why}")
  return none

/-- The checks of a whole run `r` (`eval`): its mbarrier lifetimes (`sharedLifetime`, with
`Kernel.p1`), its handoffs (`checkHandoffs`; `putters` from `handoffPlan`) and its claims
(`claimsFeasible`, `claimTurnsFeasible`, `claimStoreProblems`). -/
def checkRun (k : Kernel) (r : Run) (putters : Std.HashMap String (List Nat)) (turns : Bool := true) :
    Except EvalError Run := do
  if let some (loc, context, msg) := sharedLifetime r k.p1 then
    throw { msg, loc, context, kind := .limit }
  let r := if putters.isEmpty then r else { r with opens := checkHandoffs k r putters }
  if let some why := claimsFeasible r then
    throw { msg := s!"the claim assignment is not an outcome of the fetch-adds: {why}",
            loc := "", context := "run", kind := .limit }
  if turns then
    if let some why := claimTurnsFeasible r then
      throw { msg := s!"the representative claim order: {why}", loc := "", context := "run", kind := .limit }
  if let some why := (claimStoreProblems r)[0]?.map (·.2) then
    throw { msg := s!"the representative claim order: {why}", loc := "", context := "run", kind := .limit }
  pure r

/-- KIR change 41: no element that a `load` of a `metadata_written` tensor read (in any role
of any CTA) is written by a data event (`gstore`, `gatomic`; a TMA store or reduce of the
tensor meets every element read: its box is not resolved here) or named by a sync event
(`gsig`, `gwait`, `gclaim`, `gtake`, `gdirty`) of any CTA of the run; else a model limit: the
metadata contents the input gives need not be what the kernel read, so no spec is decided. -/
def checkMetaWritten (r : Run) : Except EvalError Unit := do
  let mut reads : Std.HashMap (Nat × Int) Loc := {}
  let mut tensors : Std.HashSet Nat := {}
  for c in r.ctas do
    for t in c.roles do
      for (k, loc) in t.metaReads.toList do
        unless reads.contains k do reads := reads.insert k loc
        tensors := tensors.insert k.1
  if reads.isEmpty then return
  for c in r.ctas do
    for t in c.roles do
      for e in t.events do
        let hit : Option (Nat × Option Int) := match e.ev with
          | .gstore ti offs | .gatomic ti offs =>
            (offs.toList.find? fun o => reads.contains (ti, o)).map fun o => (ti, some o)
          | .gpart ti us n =>
            let eb := r.host.tensors[ti]!.decl.elem_bytes
            ((us.toList.map (partElem eb n)).find? fun o => reads.contains (ti, o)).map fun o => (ti, some o)
          | .tmaStore ti _ | .tmaReduce ti _ => if tensors.contains ti then some (ti, none) else none
          | .tmaWrap _ _ _ ti ev =>  -- (KIR change 47: a write of an unknown element)
            if ev != "gload" && tensors.contains ti then some (ti, none) else none
          | .gsig w _ | .gwait w _ | .gclaim w _ _ | .gtake w _ | .gdirty w =>
            if reads.contains (w.t, w.e) then some (w.t, some w.e) else none
          | _ => none
        if let some (ti, o) := hit then
          let name := (r.host.tensors[ti]?.map (·.decl.name)).getD "?"
          let what := match o with
            | some o => s!"element {o}, which the load at {(reads.get? (ti, o)).getD ""} read,"
            | none => "an element a load read (a TMA write of the tensor, or a write of unknown footprint)"
          throw { msg := s!"metadata tensor {name}: {what} is also written or synchronized on by the launch (KIR change 41)",
                  loc := e.loc, context := s!"cta {pidStr c.pid}", kind := .limit }

/-- The claimed words of a run that some role also stores to (a store the representative
schedule's turns do not account for). -/
def claimedStored (r : Run) : Array Word := Id.run do
  let mut stored : Std.HashSet Word := {}
  for c in r.ctas do
    for t in c.roles do
      for (w, _) in t.stores do stored := stored.insert w
  let mut out : Array Word := #[]
  for c in r.ctas do
    for t in c.roles do
      for w in t.claimWords do
        if stored.contains w && !out.contains w then out := out.push w
  return out

/-- KIR change 23: the run of a witness KIR (`Kernel.witness`) in passes (`evalSyncPassesWith`),
its claims in the representative schedule wherever that is an outcome of the fetch-adds
(`claimChainProblems`) and no role stores to the word (`claimedStored`): every other claimed
word is left out (`Host.excluded`: its claims read no value, which stops the roles that use
one) and the run is evaluated again from its start without it, until no claimed word is left
to fail (each round leaves out at least one more word). A role whose take or claim has no value
in that run stops (an `assume` stop). Each role is evaluated on its own: which of its events
one schedule of the run reaches, the claims in the order of the values they read and the takes
after the stores they read (so turns that contradict the run's cross-CTA order hold the claims
they order: P0-7's `claimTurnProblems` is not needed), is NamedBarriers.lean's `witnessReach`. -/
def evalWitness (all : Host → List Nat → Except EvalError (Array CtaTrace)) (h : Host) (order : List Nat)
    (maxRounds : Nat := 64) : Except EvalError Run := do
  let mut excluded := h.excluded
  for _ in [0:maxRounds] do
    let r ← (·.1) <$> evalSyncPassesWith (all · order) { h with excluded }
    let bad := (claimChainProblems r).map (·.1) ++ (claimedStored r).filter (!excluded.contains ·)
    if bad.isEmpty then return r
    excluded := bad.foldl (fun s w => s.insert w) excluded
  throw { msg := s!"the witness run leaves out claimed words in more than {maxRounds} rounds", loc := "",
          context := "run", kind := .limit }

/-- `eval` with the CTAs of the run (of each pass) evaluated by `all` (host, role order):
`evalAll` for `eval`, the sequential reference loop for KV/SelfCheck.lean's `evalRef`. A witness
KIR (KIR change 23) is evaluated by `evalWitness`. -/
def evalWith (all : Host → List Nat → Except EvalError (Array CtaTrace)) (k : Kernel) (inp : Input)
    (pins : Std.HashMap Word (Std.HashMap Nat Nat) := {}) : Except EvalError Run := do
  let h ← setupHost k inp
  -- KIR change 38: ticket comparisons are recorded only for a KIR the certificate covers
  let ticketAlias := match k.tickets with
    | some t => t.aliases.foldl (fun m (a, c) => m.insert a c) {}
    | none => {}
  let h := { h with ticketAlias, turnPins := pins }
  let (putters, order) ← handoffPlan k
  let order ← roleOrder k putters order
  if k.witness then
    let r ← evalWitness all h order
    let r := if putters.isEmpty then r else { r with opens := checkHandoffs k r putters }
    checkMetaWritten r
    return r
  let r : Run ← if h.hasSync then (·.1) <$> evalSyncPassesWith (all · order) h
    else pure { host := h, ctas := ← all h order }
  let r ← checkRun k r putters
  checkMetaWritten r
  pure r

/-- Evaluate every role of every CTA of `k` on `inp` (`evalAll`; a kernel with sync tensors in
passes, `evalSyncPasses`). -/
def eval (k : Kernel) (inp : Input) : Except EvalError Run := evalWith evalAll k inp

/-- The host, role order and handoff putters of `k` on `inp` for the runs under claim pins of
the cursor certificate (`evalCursor`), made once for all of them. -/
def cursorSetup (k : Kernel) (inp : Input) :
    Except EvalError (Host × List Nat × Std.HashMap String (List Nat)) := do
  let h ← setupHost k inp
  let (putters, order) ← handoffPlan k
  let order ← roleOrder k putters order
  return (h, order, putters)

/-- The run under the cursor certificate's claim pins `pins` (`Host.cursor`) on the host and role
order of `cursorSetup`, with `eval`'s evaluator (`evalAll`: a kernel with asynchronous handoff
puts a cluster at a time, its putters first), not checked (`checkRun`). One pass: the passes of
a run with sync tensors (`evalSyncPasses`) carry the stores of tagged words to the takes, which
no certified run has (a take here reads no store and blocks its role), and the claim turns,
which pinned claims do not read. -/
def evalCursor (h : Host) (order : List Nat) (pins : Std.HashMap (Word × Nat × Nat × Nat) Nat) :
    Except EvalError Run := do
  let h := { h with cursor := some pins }
  let ctas ← evalAll h order
  return { host := { h with claimOrder := claimOrderOf ctas }, ctas }

end KV
