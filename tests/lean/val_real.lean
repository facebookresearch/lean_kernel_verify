/-
Copyright (c) Meta Platforms, Inc. and affiliates.

This source code is licensed under the MIT license found in the
LICENSE file in the root directory of this source tree.
-/

/-
The real-arithmetic normal form of lean/KV/Val (spec E1's equivalence checker) on the rewrites
of attention kernels (tests/lean/run_all.sh, step 8): naive softmax against online softmax with
2, 3 and 8 blocks, the lazy rescale of FlashAttention 4 (a data-dependent branch that skips the
rescale), attention with dot-product scores, `exp2` and the scale `σ · log₂ e`, log-sum-exp and
a backward identity come out `equal`; a missing rescale on one branch, a scale applied twice, a
padded key in the denominator, a dropped block and `log₂` for `ln` in the log-sum-exp come out
`notEqual`. Unit checks of each rule on small expressions, two of them turned into theorems by
`checkEq_sound` and `native_decide`, and a size check (512 keys, 64 dimensions) with timings.
Lean stops with an error at the first `#guard` that fails.
-/
import KV.Val.Sound

open KV.Val

namespace KV.ValTest

section Graphs
open RGraph.Builder

abbrev B := StateM RGraph.Builder

/-- The graph and the node pairs a builder returns. -/
def build (m : B (Array (Nat × Nat))) : RGraph × Array (Nat × Nat) :=
  let (pairs, b) := m.run {}
  (b.nodes, pairs)

/-- The verdicts of `checkPairs` on a builder's pairs. -/
def verdicts (m : B (Array (Nat × Nat))) : Array Verdict :=
  let (g, pairs) := build m
  checkPairs g pairs

def allEqual (m : B (Array (Nat × Nat))) : Bool := (verdicts m).all (· == .equal)
def allNotEqual (m : B (Array (Nat × Nat))) : Bool := (verdicts m).all (· == .notEqual)

/-! ## Softmax pieces -/

/-- `2 ^ x = exp (x · log 2)`. -/
def gexp2 (x : Nat) : B Nat := do mul x (← log (← const 2)) >>= exp

/-- `σ' = σ · log₂ e` with `σ` the positive atom 0 and `log₂ e = 1 / log 2`. -/
def scaleLog2 : B Nat := do mul (← pos 0) (← inv (← log (← const 2)))

/-- `max` of a nonempty list, left to right. -/
def maxL : List Nat → B Nat
  | [] => const 0
  | x :: xs => xs.foldlM max x

/-- The keys of block `b` of `n` keys in blocks of `bs`. -/
def blockKeys (n bs b : Nat) : List Nat := (List.range n).filter fun j => j / bs == b

/-- Variants of the online softmax (each a bug the checker must catch, but `ok`). -/
inductive Bug where
  | ok
  /-- the lazy branch keeps the old max for `l` but not for the accumulator -/
  | missingRescale
  /-- `exp2 (σ' · σ' · (s - m))` -/
  | scaleTwice
  /-- the last block has one more key, padded with score 0, in `l` only -/
  | paddedKey
  /-- the last block skipped -/
  | droppedBlock
  deriving BEq

/-- The softmax-weighted sum `Σ_j p_j v_jk` of one row of scores `s` (nodes) and values `v`
(`v[j][k]`): the reference `Σ exp (σ s_j) v_jk / Σ exp (σ s_j)`, and the kernel's online softmax
in blocks of `bs` with `exp2` and `σ'`, lazy (FA4: keep the old max when the new one is not
larger, boolean atom per block) if `lazy`. Pairs (reference, kernel) per `k`; and the kernel's
`(m, l)` for the log-sum-exp. -/
def onlineRow (s : List Nat) (v : List (List Nat)) (d bs : Nat) (lazy : Bool) (bug : Bug) (cond0 : Nat) :
    B (Array (Nat × Nat) × Nat × Nat) := do
  let n := s.length
  let sigma ← pos 0
  -- reference
  let e ← s.mapM fun x => do exp (← mul sigma x)
  let den ← sum e
  let refs ← (List.range d).mapM fun k => do
    let num ← sum (← (e.zip v).mapM fun (ej, vr) => mul ej vr[k]!)
    div num den
  -- kernel
  let sp ← scaleLog2
  let sp' ← if bug == .scaleTwice then mul sp sp else pure sp
  let nb := (n + bs - 1) / bs
  let nb := if bug == .droppedBlock then nb - 1 else nb
  let mut m := 0
  let mut l := 0
  let mut acc : Array Nat := #[]
  for b in [0:nb] do
    let keys := blockKeys n bs b
    let rm ← maxL (keys.map fun j => s[j]!)
    let p (mm : Nat) (j : Nat) : B Nat := do gexp2 (← mul sp' (← sub s[j]! mm))
    if b == 0 then
      m := rm
      let ps ← keys.mapM (p m)
      l ← sum ps
      acc ← (List.range d).toArray.mapM fun k => do sum (← (ps.zip keys).mapM fun (pj, j) => mul pj v[j]![k]!)
    else
      let mnew ← max m rm
      -- lazy: if the condition holds, keep the old max and skip the rescale
      let c := cond0 + b
      let mcur ← if lazy then ite c m mnew else pure mnew
      let alpha ← gexp2 (← mul sp' (← sub m mcur))
      -- the accumulator's rescale factor: with the bug, rescaled as if the max were updated
      let alphaAcc ← if bug == .missingRescale then gexp2 (← mul sp' (← sub m mnew)) else pure alpha
      let ps ← keys.mapM (p mcur)
      let ps ← if bug == .paddedKey && b + 1 == nb then
          do pure (ps ++ [← gexp2 (← mul sp' (← sub (← const 0) mcur))]) else pure ps
      l ← add (← mul alpha l) (← sum ps)
      let ps := ps.take keys.length
      acc ← (List.range d).toArray.mapM fun k => do
        add (← mul alphaAcc acc[k]!) (← sum (← (ps.zip keys).mapM fun (pj, j) => mul pj v[j]![k]!))
      m := mcur
  let outs ← (List.range d).mapM fun k => do div acc[k]! l
  return ((refs.zip outs).toArray, m, l)

/-- Scores `s_j` (real atoms `j`) and values `v_j` (atoms `100 + j`). -/
def scalarRow (n bs : Nat) (lazy : Bool) (bug : Bug := .ok) : B (Array (Nat × Nat)) := do
  let s ← (List.range n).mapM atom
  let v ← (List.range n).mapM fun j => do pure [← atom (100 + j)]
  return (← onlineRow s v 1 bs lazy bug 0).1

-- naive softmax = online softmax with 2, 3 and 8 blocks, eager and lazy
#guard allEqual (scalarRow 4 2 false)
#guard allEqual (scalarRow 12 4 false)
#guard allEqual (scalarRow 16 2 false)
#guard allEqual (scalarRow 4 2 true)
#guard allEqual (scalarRow 12 4 true)
#guard allEqual (scalarRow 16 2 true)
-- the bugs
#guard allNotEqual (scalarRow 12 4 true .missingRescale)
#guard allNotEqual (scalarRow 12 4 false .scaleTwice)
#guard allNotEqual (scalarRow 12 4 true .paddedKey)
#guard allNotEqual (scalarRow 12 4 false .droppedBlock)

/-! ## The lazy rescale of design figure 4, written out -/

/-- Two blocks of two keys: `m₁ = max(s₀, s₁)`, `l₁`, `a₁`; `m₂ = max(m₁, max(s₂, s₃))`,
`α = 2^(σ'(m₁ - m₂))`; lazy: if `c` then `m₂ ← m₁` and `α ← 1`; `l₂ = α l₁ + ...`,
`a₂ = α a₁ + ...`; `O = a₂ / l₂`. `bug`: the correction warp (`α` on `a₁`) does not see the
lazy decision. -/
def figure4 (bug : Bool) : B (Array (Nat × Nat)) := do
  let s ← (List.range 4).mapM atom
  let v ← (List.range 4).mapM fun j => atom (100 + j)
  let sigma ← pos 0
  let e ← s.mapM fun x => do exp (← mul sigma x)
  let spec ← div (← sum (← (e.zip v).mapM fun (a, b) => mul a b)) (← sum e)
  let sp ← scaleLog2
  let p (m j : Nat) : B Nat := do gexp2 (← mul sp (← sub s[j]! m))
  let m1 ← max s[0]! s[1]!
  let l1 ← sum [← p m1 0, ← p m1 1]
  let a1 ← sum [← mul (← p m1 0) v[0]!, ← mul (← p m1 1) v[1]!]
  let m2 ← max m1 (← max s[2]! s[3]!)
  let alpha ← gexp2 (← mul sp (← sub m1 m2))
  let m2' ← ite 7 m1 m2
  let alpha' ← ite 7 (← const 1) alpha
  let alphaA := if bug then alpha else alpha'
  let l2 ← add (← mul alpha' l1) (← sum [← p m2' 2, ← p m2' 3])
  let a2 ← add (← mul alphaA a1) (← sum [← mul (← p m2' 2) v[2]!, ← mul (← p m2' 3) v[3]!])
  return #[(spec, ← div a2 l2)]

#guard allEqual (figure4 false)
#guard allNotEqual (figure4 true)
-- the symbolic difference of the bug (`explain`, no theorem): terms in exponents of the two guard atoms
#guard let (g, pairs) := build (figure4 true); (explain g pairs[0]!.1 pairs[0]!.2).length > 0

/-! ## Attention, log-sum-exp, backward -/

/-- Attention for `rows` query rows of `Q` (`rows × d`), `K` and `V` (`n × d`), scores
`Σ_k Q_ik K_jk`: the reference and the online kernel per output element; with `lse`, the
log-sum-exp per row instead: reference `log Σ_j exp (σ s_ij)`, kernel
`(σ' m + log₂ l) · ln 2` (`log2For` the bug: no `· ln 2`). -/
def attention (rows n d bs : Nat) (lazy : Bool) (bug : Bug := .ok) (lse : Bool := false) (log2For : Bool := false) :
    B (Array (Nat × Nat)) := do
  let q ← (List.range rows).mapM fun i => (List.range d).mapM fun k => atom (1000 + i * d + k)
  let K ← (List.range n).mapM fun j => (List.range d).mapM fun k => atom (2000 + j * d + k)
  let V ← (List.range n).mapM fun j => (List.range d).mapM fun k => atom (3000 + j * d + k)
  let mut out := #[]
  for i in [0:rows] do
    let s ← K.mapM fun kr => do sum (← (q[i]!.zip kr).mapM fun (a, b) => mul a b)
    let (pairs, m, l) ← onlineRow s V d bs lazy bug (100 * i)
    if lse then
      let sigma ← pos 0
      let ref ← log (← sum (← s.mapM fun x => do exp (← mul sigma x)))
      let lse2 ← add (← mul (← scaleLog2) m) (← mul (← log l) (← scaleLog2 >>= fun sp => do div sp (← pos 0)))
      let ker ← if log2For then pure lse2 else mul lse2 (← log (← const 2))
      out := out.push (ref, ker)
    else out := out ++ pairs
  return out

-- 2 rows, 8 keys, 4 dims, blocks of 4
#guard allEqual (attention 2 8 4 4 false)
#guard allEqual (attention 2 8 4 4 true)
#guard allEqual (attention 2 8 4 4 true (lse := true))
#guard allNotEqual (attention 2 8 4 4 true (lse := true) (log2For := true))
#guard allNotEqual (attention 2 8 4 4 false .scaleTwice)
#guard allNotEqual (attention 2 8 4 4 true .paddedKey)

/-- The backward identity `Σ_k dO_ik O_ik = Σ_j P_ij dP_ij` with `P = softmax (σ S)`,
`O = P V`, `dP = dO Vᵀ`. -/
def backward (rows n d : Nat) : B (Array (Nat × Nat)) := do
  let q ← (List.range rows).mapM fun i => (List.range d).mapM fun k => atom (1000 + i * d + k)
  let K ← (List.range n).mapM fun j => (List.range d).mapM fun k => atom (2000 + j * d + k)
  let V ← (List.range n).mapM fun j => (List.range d).mapM fun k => atom (3000 + j * d + k)
  let dO ← (List.range rows).mapM fun i => (List.range d).mapM fun k => atom (4000 + i * d + k)
  let sigma ← pos 0
  let mut out := #[]
  for i in [0:rows] do
    let s ← K.mapM fun kr => do sum (← (q[i]!.zip kr).mapM fun (a, b) => mul a b)
    let e ← s.mapM fun x => do exp (← mul sigma x)
    let l ← sum e
    let P ← e.mapM fun ej => div ej l
    let O ← (List.range d).mapM fun k => do sum (← (P.zip V).mapM fun (pj, vr) => mul pj vr[k]!)
    let lhs ← sum (← (dO[i]!.zip O).mapM fun (a, b) => mul a b)
    let dP ← V.mapM fun vr => do sum (← (dO[i]!.zip vr).mapM fun (a, b) => mul a b)
    let rhs ← sum (← (P.zip dP).mapM fun (a, b) => mul a b)
    out := out.push (lhs, rhs)
  return out

#guard allEqual (backward 2 8 4)

end Graphs

/-! ## Rules on small expressions -/

namespace E
def x := RExpr.atom 0
def y := RExpr.atom 1
def z := RExpr.atom 2
def p := RExpr.pos 0
def q := RExpr.pos 1
def c (k : Int) : RExpr := .const k
def pow2 (a : RExpr) := RExpr.mul a a
end E

open RExpr E in
def eqCases : List (RExpr × RExpr) := [
  -- ring
  (mul (add x y) (sub x y), sub (pow2 x) (pow2 y)),
  (pow2 (add x (c 1)), add (add (pow2 x) (mul (c 2) x)) (c 1)),
  (div (c 1) (c 3), sub (c 1) (div (c 2) (c 3))),
  -- exp
  (exp (add x y), mul (exp x) (exp y)),
  (mul (exp x) (exp (neg x)), c 1),
  (exp (c 0), c 1),
  (exp (log p), p),
  (exp (mul (c 2) (log (add (exp x) (exp y)))), pow2 (add (exp x) (exp y))),
  (exp2 (add x (c 1)), mul (c 2) (exp2 x)),
  -- log
  (log (exp x), x),
  (log (mul p q), add (log p) (log q)),
  (log (c 6), add (log (c 2)) (log (c 3))),
  (log (div (c 1) (c 2)), neg (log (c 2))),
  (log (mul (exp x) (add (exp y) (exp z))), add x (log (add (exp y) (exp z)))),
  (log (mul (c 3) (add (exp y) (exp z))), add (log (c 3)) (log (add (exp z) (exp y)))),
  (log2 (exp2 x), x),
  (mul log2e (log (c 2)), c 1),
  -- inverses
  (inv (inv x), x),
  (inv (mul (c 2) x), div (inv x) (c 2)),
  (inv (exp x), exp (neg x)),
  (add (div x (add y z)) (div z (add z y)), div (add x z) (add y z)),
  (mul (div (add (exp x) (c 1)) (add (exp y) (c 1))) (add (exp y) (c 1)), add (exp x) (c 1)),
  (div (mul p x) p, x),
  -- max, min
  (max x y, max y x),
  (max (max x y) z, max x (max y z)),
  (max x x, x),
  (min (min x y) (min z x), min (min z y) x),
  (sub (exp (sub x (max x y))) (exp (sub x (max y x))), c 0),
  -- ite
  (ite 0 x x, x),
  (ite 0 (mul (exp x) y) (mul (exp z) y), mul (exp (ite 0 x z)) y),
  (mul (ite 0 (exp x) (exp z)) (exp (neg z)), exp (ite 0 (sub x z) (c 0))),
  (add (ite 0 x y) z, ite 0 (add x z) (add y z)),
  (mul (ite 0 (exp x) (c 0)) y, ite 0 (mul (exp x) y) (c 0))]

open RExpr E in
def neCases : List (RExpr × RExpr) := [
  (x, y),
  (max x y, x),
  (log (add x y), add (log x) (log y)),
  (mul x (inv x), c 1),
  (exp2 x, exp x),
  (log (exp2 x), x),
  (ite 0 x y, ite 1 x y),
  (ite 0 x y, ite 0 y x),
  (div x (add (exp y) (exp z)), div x (add (exp y) (exp x)))]

#guard eqCases.all fun (a, b) => a.checkEq b == .equal
#guard neCases.all fun (a, b) => a.checkEq b == .notEqual
-- cross-multiplication over its budget: unknown, never notEqual
open RExpr E in
#guard (mul (div (add (exp x) (c 1)) (add (exp y) (c 1))) (add (exp y) (c 1))).checkEq (add (exp x) (c 1)) 1 ==
  .unknown "cross-multiplication over its budget"

/-! ## Theorems -/

section Graphs2
open RGraph.Builder

/-- Online softmax with 3 blocks of 4 keys and lazy rescale. -/
def softmax3 : RGraph × Array (Nat × Nat) := build (scalarRow 12 4 true)

theorem softmax3_eq : ∀ {R : Type} [ExpField R] (env : Env R),
    softmax3.1.val env softmax3.2[0]!.1 = softmax3.1.val env softmax3.2[0]!.2 :=
  checkEq_sound _ _ _ 100000 (by native_decide)

end Graphs2

open RExpr E in
theorem logsumexp_shift : ∀ {R : Type} [ExpField R] (env : Env R),
    (log (add (exp x) (exp y))).denote env =
      (add (max x y) (log (add (exp (sub x (max x y))) (exp (sub y (max x y)))))).denote env :=
  RExpr.check_sound _ _ (by native_decide)

/-! ## Size: 512 keys, 64 dimensions -/

section Graphs3
open RGraph.Builder

def timed (label : String) (m : B (Array (Nat × Nat))) : IO Unit := do
  let t0 ← IO.monoMsNow
  let (g, pairs) ← IO.lazyPure fun _ => build m
  let t1 ← IO.monoMsNow
  let vs ← IO.lazyPure fun _ => checkPairs g pairs
  let ok := vs.all (· == .equal)
  let t2 ← IO.monoMsNow
  IO.println s!"VAL {label}: {if ok then "equal" else "NOT EQUAL"} ({g.size} nodes, {pairs.size} outputs; build {t1 - t0} ms, check {t2 - t1} ms)"
  unless ok do throw (IO.userError s!"{label}: not equal")

#eval timed "attention 1 x 512 keys x 64 dims, blocks of 128, lazy" (attention 1 512 64 128 true)

end Graphs3

end KV.ValTest
