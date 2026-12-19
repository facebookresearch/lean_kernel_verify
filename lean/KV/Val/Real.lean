/-
Copyright (c) Meta Platforms, Inc. and affiliates.

This source code is licensed under the MIT license found in the
LICENSE file in the root directory of this source tree.
-/

import Std.Data.HashMap

/-!
Real-valued expressions of a kernel's value semantics (spec E1, lean/KV/Val/Norm.lean decides
their equality).

* `ExpField R`: what the checker needs from the real numbers: an ordered field (core's
  `Lean.Grind.Field` and `Lean.Grind.OrderedRing` over a linear order) with `exp` turning sums
  into products, positive and strictly monotone, `log` its inverse on the positive numbers, and
  `max`/`min` of the order. The real numbers are a model; so is any real closed field with an
  exponential. Division follows the field convention `0⁻¹ = 0`.
* `RExpr`: expressions over real atoms (`atom i`: inputs and opaque values), positive atoms
  (`pos i`: opaque constants known to be positive, such as a softmax scale or `log₂ e`), rational
  constants, `+`, `-`, `*`, `⁻¹`, `exp`, `log`, `max`, `min` and `ite` on boolean atoms (a branch
  that depends on data). `RExpr.denote` is its value in an `Env` (values of the three kinds of
  atoms; a positive atom's value comes with its positivity).
* `RGraph`: the same expressions as an array of nodes whose operands are earlier nodes (a DAG with
  sharing), the form the checker reads; `RGraph.val` is the value of a node. `RGraph.Builder`
  builds one with hash-consing.
-/

namespace KV.Val

open Lean.Grind

/-- The real numbers as far as the equivalence checker uses them (see the module doc). -/
class ExpField (R : Type u) extends Lean.Grind.Field R, LE R, LT R, Max R, Min R where
  [lawfulLT : Std.LawfulOrderLT R]
  [linear : Std.IsLinearOrder R]
  [ordered : Lean.Grind.OrderedRing R]
  exp : R → R
  log : R → R
  exp_add : ∀ a b : R, exp (a + b) = exp a * exp b
  exp_zero : exp 0 = 1
  exp_pos : ∀ a : R, 0 < exp a
  exp_lt_exp : ∀ {a b : R}, a < b → exp a < exp b
  log_exp : ∀ a : R, log (exp a) = a
  exp_log : ∀ {a : R}, 0 < a → exp (log a) = a
  max_eq_left : ∀ {a b : R}, b ≤ a → max a b = a
  max_eq_right : ∀ {a b : R}, a ≤ b → max a b = b
  min_eq_left : ∀ {a b : R}, a ≤ b → min a b = a
  min_eq_right : ∀ {a b : R}, b ≤ a → min a b = b

attribute [instance] ExpField.lawfulLT ExpField.linear ExpField.ordered

section
attribute [local instance] Semiring.natCast Ring.intCast

variable {R : Type u} [ExpField R]

/-! ## Rational constants -/

/-- The value of a rational constant. -/
def ratR (q : Rat) : R := (q.num : R) / (q.den : R)

theorem natCast_ne_zero {n : Nat} (h : n ≠ 0) : (n : R) ≠ 0 :=
  Field.natCast_ne_zero h

theorem ratR_mkRat (n : Int) (d : Nat) (hd : d ≠ 0) : ratR (R := R) (mkRat n d) = (n : R) / (d : R) := by
  unfold ratR
  rw [Rat.num_mkRat, Rat.den_mkRat, ite_eq_right hd, ite_eq_right hd]
  have hg : d.gcd n.natAbs ≠ 0 := Nat.gcd_ne_zero_left hd
  obtain ⟨b, hb⟩ := Nat.gcd_dvd_left d n.natAbs
  have hn : ((d.gcd n.natAbs : Nat) : Int) ∣ n := Int.ofNat_dvd_left.mpr (Nat.gcd_dvd_right d n.natAbs)
  obtain ⟨a, ha⟩ := hn
  have hb0 : b ≠ 0 := by intro h; subst h; simp at hb; exact hd hb
  generalize d.gcd n.natAbs = g at *
  subst hb ha
  rw [Int.mul_ediv_cancel_left _ (by exact_mod_cast hg), Nat.mul_div_cancel_left _ (Nat.pos_of_ne_zero hg)]
  have hg' : (g : R) ≠ 0 := natCast_ne_zero hg
  have hb' : (b : R) ≠ 0 := natCast_ne_zero hb0
  rw [Ring.intCast_mul, Ring.intCast_natCast, Semiring.natCast_mul]
  rw [Field.div_eq_mul_inv, Field.div_eq_mul_inv, Field.inv_mul]
  grind

theorem ratR_zero : ratR (R := R) 0 = 0 := by
  simp [ratR, Ring.intCast_zero, Field.div_eq_mul_inv, Semiring.zero_mul]

theorem ratR_one : ratR (R := R) 1 = 1 := by
  simp only [ratR, Rat.one_num, Rat.one_den, Ring.intCast_one, Semiring.natCast_one, Field.div_eq_mul_inv,
    Field.inv_one, Semiring.mul_one]

theorem ratR_add (p q : Rat) : ratR (R := R) (p + q) = ratR p + ratR q := by
  rw [Rat.add_def', ratR_mkRat _ _ (Nat.mul_ne_zero p.den_nz q.den_nz)]
  unfold ratR
  have hp : (p.den : R) ≠ 0 := natCast_ne_zero p.den_nz
  have hq : (q.den : R) ≠ 0 := natCast_ne_zero q.den_nz
  rw [Ring.intCast_add, Ring.intCast_mul, Ring.intCast_mul, Ring.intCast_natCast, Ring.intCast_natCast,
    Semiring.natCast_mul]
  rw [Field.div_eq_mul_inv, Field.div_eq_mul_inv, Field.div_eq_mul_inv, Field.inv_mul]
  grind

theorem ratR_mul (p q : Rat) : ratR (R := R) (p * q) = ratR p * ratR q := by
  rw [Rat.mul_def', ratR_mkRat _ _ (Nat.mul_ne_zero p.den_nz q.den_nz)]
  unfold ratR
  rw [Ring.intCast_mul, Semiring.natCast_mul]
  rw [Field.div_eq_mul_inv, Field.div_eq_mul_inv, Field.div_eq_mul_inv, Field.inv_mul]
  grind

theorem ratR_neg (q : Rat) : ratR (R := R) (-q) = -ratR q := by
  unfold ratR
  rw [Rat.neg_num, Rat.neg_den, Ring.intCast_neg, Field.div_eq_mul_inv, Field.div_eq_mul_inv]
  grind

theorem ratR_sub (p q : Rat) : ratR (R := R) (p - q) = ratR p - ratR q := by
  rw [Rat.sub_eq_add_neg, ratR_add, ratR_neg]; grind

theorem ratR_eq_zero {q : Rat} : ratR (R := R) q = 0 ↔ q = 0 := by
  constructor
  · intro h
    unfold ratR at h
    rw [Field.div_eq_mul_inv] at h
    have hd : (q.den : R) ≠ 0 := natCast_ne_zero q.den_nz
    have hi : ((q.den : R))⁻¹ ≠ 0 := fun h' => hd (Field.inv_eq_zero_iff.mp h')
    rcases Field.of_mul_eq_zero h with h | h
    · have : q.num = 0 := by
        have := (IsCharP.intCast_eq_zero_iff (α := R) 0 q.num).mp h
        simpa using this
      exact Rat.num_eq_zero.mp this
    · exact absurd h hi
  · intro h; subst h; exact ratR_zero

theorem ratR_inv (q : Rat) : ratR (R := R) q⁻¹ = (ratR q)⁻¹ := by
  by_cases h : q = 0
  · subst h; simp [ratR_zero, Field.inv_zero]
  · apply Field.eq_inv_of_mul_eq_one
    rw [← ratR_mul, Rat.inv_mul_cancel q h, ratR_one]

theorem ratR_pos {q : Rat} (h : 0 < q) : 0 < ratR (R := R) q := by
  unfold ratR
  rw [Field.div_eq_mul_inv]
  have hn : 0 < q.num := by
    have := Rat.num_nonneg.mpr (Rat.le_of_lt h)
    rcases Int.lt_or_eq_of_le this with h' | h'
    · exact h'
    · exact absurd (Rat.num_eq_zero.mp h'.symm) (Rat.ne_of_gt h)
  apply OrderedRing.mul_pos
  · exact OrderedRing.pos_intCast_of_pos _ hn
  · exact Field.IsOrdered.inv_pos_iff.mpr (OrderedRing.pos_natCast_of_pos _ q.den_pos)

theorem ratR_natCast (n : Nat) : ratR (R := R) (n : Rat) = (n : R) := by
  unfold ratR
  rw [Rat.num_natCast, Rat.den_natCast, Ring.intCast_natCast, Semiring.natCast_one, Field.div_eq_mul_inv,
    Field.inv_one, Semiring.mul_one]

/-! ## Order, `exp`, `log` -/

theorem lt_irrefl' (a : R) : ¬ a < a := Preorder.lt_irrefl a

theorem exp_ne_zero (a : R) : ExpField.exp a ≠ 0 := Preorder.ne_of_gt (ExpField.exp_pos a)

theorem exp_neg (a : R) : ExpField.exp (-a) = (ExpField.exp a)⁻¹ := by
  apply Field.eq_inv_of_mul_eq_one
  rw [← ExpField.exp_add]
  have : -a + a = 0 := by grind
  rw [this, ExpField.exp_zero]

theorem exp_sub (a b : R) : ExpField.exp (a - b) = ExpField.exp a * (ExpField.exp b)⁻¹ := by
  rw [Ring.sub_eq_add_neg, ExpField.exp_add, exp_neg]

theorem exp_injective {a b : R} (h : ExpField.exp a = ExpField.exp b) : a = b := by
  rcases LinearOrder.trichotomy a b with h' | h' | h'
  · have := ExpField.exp_lt_exp h'; rw [h] at this; exact absurd this (lt_irrefl' _)
  · exact h'
  · have := ExpField.exp_lt_exp h'; rw [h] at this; exact absurd this (lt_irrefl' _)

theorem exp_le_exp {a b : R} (h : a ≤ b) : ExpField.exp a ≤ ExpField.exp b := by
  rcases PartialOrder.le_iff_lt_or_eq.mp h with h | h
  · exact Preorder.le_of_lt (ExpField.exp_lt_exp h)
  · subst h; exact Std.le_refl _

theorem log_one : ExpField.log (1 : R) = 0 := by
  rw [← ExpField.exp_zero, ExpField.log_exp]

theorem log_mul {a b : R} (ha : 0 < a) (hb : 0 < b) :
    ExpField.log (a * b) = ExpField.log a + ExpField.log b := by
  apply exp_injective
  rw [ExpField.exp_log (OrderedRing.mul_pos ha hb), ExpField.exp_add, ExpField.exp_log ha, ExpField.exp_log hb]

theorem log_inv {a : R} (ha : 0 < a) : ExpField.log a⁻¹ = -ExpField.log a := by
  apply exp_injective
  rw [ExpField.exp_log (Field.IsOrdered.inv_pos_iff.mpr ha), exp_neg, ExpField.exp_log ha]

theorem log_pos {a : R} (h : 1 < a) : 0 < ExpField.log a := by
  have ha : 0 < a := Preorder.lt_trans (OrderedRing.zero_lt_one) h
  rcases LinearOrder.trichotomy 0 (ExpField.log a) with h' | h' | h'
  · exact h'
  · have := ExpField.exp_log ha; rw [← h', ExpField.exp_zero] at this; subst this; exact absurd h (lt_irrefl' _)
  · have := ExpField.exp_lt_exp h'; rw [ExpField.exp_log ha, ExpField.exp_zero] at this
    exact absurd (Preorder.lt_trans this h) (lt_irrefl' _)

/-! ## `max` and `min` of lists -/

theorem max_comm' (a b : R) : max a b = max b a := by
  rcases Std.le_total (a := a) (b := b) with h | h
  · rw [ExpField.max_eq_right h, ExpField.max_eq_left h]
  · rw [ExpField.max_eq_left h, ExpField.max_eq_right h]

theorem max_self' (a : R) : max a a = a := ExpField.max_eq_left (Std.le_refl a)

theorem le_max_left' (a b : R) : a ≤ max a b := by
  rcases Std.le_total (a := a) (b := b) with h | h
  · rw [ExpField.max_eq_right h]; exact h
  · rw [ExpField.max_eq_left h]; exact Std.le_refl a

theorem max_assoc' (a b c : R) : max (max a b) c = max a (max b c) := by
  rcases Std.le_total (a := a) (b := b) with h1 | h1 <;>
  rcases Std.le_total (a := b) (b := c) with h2 | h2 <;>
  rcases Std.le_total (a := a) (b := c) with h3 | h3 <;>
  simp only [ExpField.max_eq_right, ExpField.max_eq_left, h1, h2, h3] <;>
  first
  | rfl
  | (rw [ExpField.max_eq_right h1, ExpField.max_eq_right h2, ExpField.max_eq_right (Std.le_trans h1 h2)])
  | grind [ExpField.max_eq_right, ExpField.max_eq_left, Std.le_antisymm]

theorem min_comm' (a b : R) : min a b = min b a := by
  rcases Std.le_total (a := a) (b := b) with h | h
  · rw [ExpField.min_eq_left h, ExpField.min_eq_right h]
  · rw [ExpField.min_eq_right h, ExpField.min_eq_left h]

theorem min_self' (a : R) : min a a = a := ExpField.min_eq_left (Std.le_refl a)

theorem min_assoc' (a b c : R) : min (min a b) c = min a (min b c) := by
  rcases Std.le_total (a := a) (b := b) with h1 | h1 <;>
  rcases Std.le_total (a := b) (b := c) with h2 | h2 <;>
  rcases Std.le_total (a := a) (b := c) with h3 | h3 <;>
  grind [ExpField.min_eq_right, ExpField.min_eq_left, Std.le_antisymm]

end


/-! ## Expressions -/

/-- Real-valued expressions (module doc). -/
inductive RExpr where
  /-- A real atom: an input element or an opaque value. -/
  | atom (i : Nat)
  /-- A positive atom: an opaque constant known to be positive. -/
  | pos (i : Nat)
  | const (q : Rat)
  | add (a b : RExpr)
  | neg (a : RExpr)
  | mul (a b : RExpr)
  /-- `a⁻¹`, with `0⁻¹ = 0`. -/
  | inv (a : RExpr)
  | exp (a : RExpr)
  /-- `log a`; only `log` of a positive value is constrained (`ExpField.exp_log`). -/
  | log (a : RExpr)
  | max (a b : RExpr)
  | min (a b : RExpr)
  /-- `if c then a else b` on the boolean atom `c`. -/
  | ite (c : Nat) (a b : RExpr)
  deriving Inhabited, Repr, BEq, Hashable

namespace RExpr

def sub (a b : RExpr) : RExpr := .add a (.neg b)
def div (a b : RExpr) : RExpr := .mul a (.inv b)
/-- `2 ^ a = exp (a · log 2)`. -/
def exp2 (a : RExpr) : RExpr := .exp (.mul a (.log (.const 2)))
/-- `log₂ a = log a / log 2`. -/
def log2 (a : RExpr) : RExpr := .mul (.log a) (.inv (.log (.const 2)))
/-- `log₂ e = 1 / log 2`. -/
def log2e : RExpr := .inv (.log (.const 2))
/-- The sum of a list (`0` for the empty list), left to right. -/
def sum : List RExpr → RExpr
  | [] => .const 0
  | a :: as => as.foldl .add a

end RExpr

/-- Values of the atoms: real atoms, positive atoms (with their positivity) and boolean atoms. -/
structure Env (R : Type u) [ExpField R] where
  real : Nat → R
  pos : Nat → R
  pos_pos : ∀ i, 0 < pos i
  bool : Nat → Bool

section
variable {R : Type u} [ExpField R]

/-- The value of an expression. -/
def RExpr.denote (ρ : Env R) : RExpr → R
  | .atom i => ρ.real i
  | .pos i => ρ.pos i
  | .const q => ratR q
  | .add a b => a.denote ρ + b.denote ρ
  | .neg a => -a.denote ρ
  | .mul a b => a.denote ρ * b.denote ρ
  | .inv a => (a.denote ρ)⁻¹
  | .exp a => ExpField.exp (a.denote ρ)
  | .log a => ExpField.log (a.denote ρ)
  | .max a b => Max.max (a.denote ρ) (b.denote ρ)
  | .min a b => Min.min (a.denote ρ) (b.denote ρ)
  | .ite c a b => if ρ.bool c then a.denote ρ else b.denote ρ

end

/-! ## Expression graphs -/

/-- A node of an `RGraph`: an `RExpr` constructor whose operands are earlier nodes (an operand
that is not earlier counts as `0`). -/
inductive RNode where
  | atom (i : Nat)
  | pos (i : Nat)
  | const (q : Rat)
  | add (a b : Nat)
  | neg (a : Nat)
  | mul (a b : Nat)
  | inv (a : Nat)
  | exp (a : Nat)
  | log (a : Nat)
  | max (a b : Nat)
  | min (a b : Nat)
  | ite (c : Nat) (a b : Nat)
  deriving Inhabited, Repr, BEq, Hashable, DecidableEq

/-- Expressions with sharing: node `i` reads only nodes `j < i`. -/
abbrev RGraph := Array RNode

section
variable {R : Type u} [ExpField R]

/-- A node's value from its operands' values `v`. -/
def RNode.eval (ρ : Env R) (v : Nat → R) : RNode → R
  | .atom i => ρ.real i
  | .pos i => ρ.pos i
  | .const q => ratR q
  | .add a b => v a + v b
  | .neg a => -v a
  | .mul a b => v a * v b
  | .inv a => (v a)⁻¹
  | .exp a => ExpField.exp (v a)
  | .log a => ExpField.log (v a)
  | .max a b => Max.max (v a) (v b)
  | .min a b => Min.min (v a) (v b)
  | .ite c a b => if ρ.bool c then v a else v b

/-- The value of node `i` (`0` past the end). -/
def RGraph.val (ρ : Env R) (g : RGraph) (i : Nat) : R :=
  match g[i]? with
  | some n => n.eval ρ (fun j => if j < i then RGraph.val ρ g j else 0)
  | none => 0
termination_by i
decreasing_by assumption

theorem RGraph.val_eq (ρ : Env R) (g : RGraph) (i : Nat) :
    g.val ρ i = match g[i]? with
      | some n => n.eval ρ (fun j => if j < i then g.val ρ j else 0)
      | none => 0 := by
  rw [RGraph.val]

/-- Nodes keep their values in a longer graph. -/
theorem RGraph.val_prefix (ρ : Env R) {g g' : RGraph} (h : ∀ i < g.size, g'[i]? = g[i]?) :
    ∀ i < g.size, g'.val ρ i = g.val ρ i := by
  intro i
  induction i using Nat.strongRecOn with
  | ind i ih =>
    intro hi
    rw [RGraph.val_eq, RGraph.val_eq, h i hi]
    split
    · congr 1
      funext j
      split
      · rename_i hj; exact ih j hj (Nat.lt_trans hj hi)
      · rfl
    · rfl

end

/-- Builds an `RGraph` with hash-consing (a node already in the graph is not added again). -/
structure RGraph.Builder where
  nodes : RGraph := #[]
  ids : Std.HashMap RNode Nat := {}

namespace RGraph.Builder

/-- The id of node `n`, added if new. -/
def node (n : RNode) : StateM Builder Nat := do
  let b ← get
  match b.ids[n]? with
  | some i => pure i
  | none =>
    let i := b.nodes.size
    set { nodes := b.nodes.push n, ids := b.ids.insert n i : Builder }
    pure i

def atom (i : Nat) := node (.atom i)
def pos (i : Nat) := node (.pos i)
def const (q : Rat) := node (.const q)
def add (a b : Nat) := node (.add a b)
def neg (a : Nat) := node (.neg a)
def mul (a b : Nat) := node (.mul a b)
def inv (a : Nat) := node (.inv a)
def exp (a : Nat) := node (.exp a)
def log (a : Nat) := node (.log a)
def max (a b : Nat) := node (.max a b)
def min (a b : Nat) := node (.min a b)
def ite (c a b : Nat) := node (.ite c a b)
def sub (a b : Nat) : StateM Builder Nat := do add a (← neg b)
def div (a b : Nat) : StateM Builder Nat := do mul a (← inv b)
/-- The sum of `xs`, left to right (`0` if empty). -/
def sum (xs : List Nat) : StateM Builder Nat :=
  match xs with
  | [] => const 0
  | x :: xs => xs.foldlM add x
/-- The node of an expression (its subexpressions hash-consed). -/
def expr : RExpr → StateM Builder Nat
  | .atom i => atom i
  | .pos i => pos i
  | .const q => const q
  | .add a b => do add (← expr a) (← expr b)
  | .neg a => do neg (← expr a)
  | .mul a b => do mul (← expr a) (← expr b)
  | .inv a => do inv (← expr a)
  | .exp a => do exp (← expr a)
  | .log a => do log (← expr a)
  | .max a b => do max (← expr a) (← expr b)
  | .min a b => do min (← expr a) (← expr b)
  | .ite c a b => do ite c (← expr a) (← expr b)

end RGraph.Builder

end KV.Val
