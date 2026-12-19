/-
Copyright (c) Meta Platforms, Inc. and affiliates.

This source code is licensed under the MIT license found in the
LICENSE file in the root directory of this source tree.
-/

import KV.Val.Real

/-!
Polynomials with exponential factors, the normal form of lean/KV/Val/Norm.lean, and their
arithmetic, each operation proved to compute the value it should (`*_den` theorems).

Atoms are numbered; an odd id is a positive atom. A term is a rational coefficient times a
monomial `Mono`: a product of atom powers (`PMono`; integer exponents on positive atoms, natural
ones on the others) times one exponential factor `E(P) = exp P` whose exponent `P` is a
polynomial over atom powers (`PPoly`). So `E(P) · E(Q) = E(P + Q)` is the addition of exponents,
and positive atoms and exponential factors may have negative powers (Laurent monomials).
A polynomial `Poly` is a list of terms; the operations keep it sorted by the monomial order
`cmpMono` with distinct monomials and nonzero coefficients, which makes it canonical, but the
theorems do not depend on that: each holds for any lists (a merge whose comparison says two
different monomials are equal keeps both terms).

The monomial order compares exponent vectors lexicographically (`cmpPM`, `cmpPP`), so it is
invariant under multiplication by a monomial: the leading term of `μ · P` is `μ` times the
leading term of `P`, which makes `Poly.unitNorm` (dividing by the leading term's coefficient,
positive atoms and exponential factor) give the same result for `P` and `μ · P`.
-/

namespace KV.Val

open Lean.Grind

attribute [local instance] Semiring.natCast Ring.intCast

/-! ## Data -/

/-- Atom powers `(id, exponent)`, sorted by id; a negative exponent of an even id counts as `0`. -/
abbrev PMono := List (Nat × Int)

/-- A polynomial over atom powers (the exponent of an exponential factor). -/
abbrev PPoly := List (PMono × Rat)

/-- A monomial: atom powers times `exp ex`. -/
structure Mono where
  pm : PMono
  ex : PPoly
  deriving DecidableEq, Hashable, Repr, Inhabited

/-- A polynomial: terms `(monomial, coefficient)`. -/
abbrev Poly := List (Mono × Rat)

/-- The monomial `1`. -/
def Mono.one : Mono := ⟨[], []⟩

/-! ## Orders (canonical forms only; no theorem depends on them) -/

def cmpRat (a b : Rat) : Ordering := if a < b then .lt else if b < a then .gt else .eq

/-- Lexicographic order of exponent vectors (absent ids have exponent `0`). -/
def cmpPM : PMono → PMono → Ordering
  | [], [] => .eq
  | [], (_, f) :: _ => if 0 < f then .lt else .gt
  | (_, e) :: _, [] => if 0 < e then .gt else .lt
  | (i, e) :: a, (j, f) :: b =>
    if i < j then (if 0 < e then .gt else .lt)
    else if j < i then (if 0 < f then .lt else .gt)
    else if e = f then cmpPM a b else if e < f then .lt else .gt

/-- Lexicographic order of coefficient vectors indexed by `PMono`s in `cmpPM` order. -/
def cmpPP : PPoly → PPoly → Ordering
  | [], [] => .eq
  | [], (_, d) :: _ => if 0 < d then .lt else .gt
  | (_, c) :: _, [] => if 0 < c then .gt else .lt
  | (m, c) :: p, (n, d) :: q =>
    match cmpPM m n with
    | .lt => if 0 < c then .gt else .lt
    | .gt => if 0 < d then .lt else .gt
    | .eq => if c = d then cmpPP p q else cmpRat c d

def cmpMono (m n : Mono) : Ordering :=
  match cmpPM m.pm n.pm with
  | .eq => cmpPP m.ex n.ex
  | o => o

/-- An order on polynomials (to sort the arguments of `max`). -/
def cmpPoly : Poly → Poly → Ordering
  | [], [] => .eq
  | [], _ :: _ => .lt
  | _ :: _, [] => .gt
  | (m, c) :: p, (n, d) :: q =>
    match cmpMono m n with
    | .eq => if c = d then cmpPoly p q else cmpRat c d
    | o => o

theorem cmpRat_eq {a b : Rat} (h : cmpRat a b = .eq) : a = b := by
  unfold cmpRat at h
  split at h
  · cases h
  · split at h
    · cases h
    · rename_i h1 h2
      exact Rat.le_antisymm (Rat.not_lt.mp h2) (Rat.not_lt.mp h1)

theorem cmpPM_eq : ∀ {a b : PMono}, cmpPM a b = .eq → a = b
  | [], [], _ => rfl
  | [], (_, f) :: _, h => by simp only [cmpPM] at h; split at h <;> cases h
  | (_, e) :: _, [], h => by simp only [cmpPM] at h; split at h <;> cases h
  | (i, e) :: a, (j, f) :: b, h => by
    simp only [cmpPM] at h
    split at h
    · split at h <;> cases h
    · split at h
      · split at h <;> cases h
      · split at h
        · rename_i h1 h2 h3
          have hij : i = j := by omega
          rw [hij, h3, cmpPM_eq h]
        · split at h <;> cases h

theorem cmpPP_eq : ∀ {p q : PPoly}, cmpPP p q = .eq → p = q
  | [], [], _ => rfl
  | [], (_, d) :: _, h => by simp only [cmpPP] at h; split at h <;> cases h
  | (_, c) :: _, [], h => by simp only [cmpPP] at h; split at h <;> cases h
  | (m, c) :: p, (n, d) :: q, h => by
    simp only [cmpPP] at h
    split at h
    · split at h <;> cases h
    · split at h <;> cases h
    · rename_i hmn
      split at h
      · rename_i hcd
        rw [cmpPM_eq hmn, hcd, cmpPP_eq h]
      · rename_i hcd
        exact absurd (cmpRat_eq h) hcd

theorem cmpMono_eq {m n : Mono} (h : cmpMono m n = .eq) : m = n := by
  obtain ⟨pm, ex⟩ := m
  obtain ⟨pm', ex'⟩ := n
  unfold cmpMono at h
  simp only at h
  cases hc : cmpPM pm pm' <;> rw [hc] at h <;> try cases h
  rw [cmpPM_eq hc, cmpPP_eq h]

theorem cmpPoly_eq : ∀ {p q : Poly}, cmpPoly p q = .eq → p = q
  | [], [], _ => rfl
  | [], _ :: _, h => by simp [cmpPoly] at h
  | _ :: _, [], h => by simp [cmpPoly] at h
  | (m, c) :: p, (n, d) :: q, h => by
    simp only [cmpPoly] at h
    cases hc : cmpMono m n <;> rw [hc] at h <;> simp only at h
    · cases h
    · split at h
      · rename_i hcd
        rw [cmpMono_eq hc, hcd, cmpPoly_eq h]
      · rename_i hcd
        exact absurd (cmpRat_eq h) hcd
    · cases h

/-- Polynomial equality by `cmpPoly` (`cmpPoly_eq`; faster than the derived `DecidableEq`). -/
@[inline] def Poly.eqB (p q : Poly) : Bool := cmpPoly p q == .eq

theorem Poly.eqB_eq {p q : Poly} (h : Poly.eqB p q = true) : p = q :=
  cmpPoly_eq (by simpa [Poly.eqB] using h)

/-! ## Sums of terms -/

section Terms
variable {M : Type}

/-- The sum of two sorted term lists (merge; equal monomials add up, zero terms vanish). -/
@[specialize] def addT (cmp : M → M → Ordering) : List (M × Rat) → List (M × Rat) → List (M × Rat)
  | [], q => q
  | (m, c) :: p, [] => (m, c) :: p
  | (m, c) :: p, (n, d) :: q =>
    match cmp m n with
    | .lt => (m, c) :: addT cmp p ((n, d) :: q)
    | .gt => (n, d) :: addT cmp ((m, c) :: p) q
    | .eq => if c + d = 0 then addT cmp p q else (m, c + d) :: addT cmp p q
termination_by p q => p.length + q.length

/-- `k` times a term list. -/
@[inline] def scaleT (k : Rat) (p : List (M × Rat)) : List (M × Rat) :=
  if k = 0 then [] else p.map fun t => (t.1, t.2 * k)

/-- The term `t` times a term list. -/
@[specialize] def mulMT (mulM : M → M → M) (t : M × Rat) (p : List (M × Rat)) : List (M × Rat) :=
  if t.2 = 0 then [] else p.map fun u => (mulM t.1 u.1, t.2 * u.2)

/-- One merge round: neighbours added. -/
@[specialize] def mergeRows (cmp : M → M → Ordering) : List (List (M × Rat)) → List (List (M × Rat))
  | a :: b :: rest => addT cmp a b :: mergeRows cmp rest
  | l => l

theorem mergeRows_length (cmp : M → M → Ordering) :
    ∀ (l : List (List (M × Rat))), 2 ≤ l.length → (mergeRows cmp l).length < l.length
  | [], h => by simp at h
  | [_], h => by simp at h
  | [_, _], _ => by simp [mergeRows]
  | [_, _, _], _ => by simp [mergeRows]
  | a :: b :: c :: d :: rest, _ => by
    have := mergeRows_length cmp (c :: d :: rest) (by simp)
    simp only [mergeRows, List.length_cons] at this ⊢
    omega

/-- The sum of term lists, merged in rounds (`log` many rounds). -/
@[specialize] def mergeAll (cmp : M → M → Ordering) (rows : List (List (M × Rat))) : List (M × Rat) :=
  match rows with
  | [] => []
  | [r] => r
  | a :: b :: rest => mergeAll cmp (mergeRows cmp (a :: b :: rest))
termination_by rows.length
decreasing_by exact mergeRows_length cmp _ (by simp)

/-- The product of two sorted term lists. -/
@[specialize] def mulT (cmp : M → M → Ordering) (mulM : M → M → M) (p q : List (M × Rat)) :
    List (M × Rat) :=
  mergeAll cmp (p.map fun t => mulMT mulM t q)

/-- Adjacent terms with equal monomials added, zero terms dropped. -/
def combineT [DecidableEq M] : List (M × Rat) → List (M × Rat)
  | [] => []
  | (m, c) :: rest =>
    match combineT rest with
    | (n, d) :: rest' =>
      if m = n then (if c + d = 0 then rest' else (m, c + d) :: rest')
      else if c = 0 then (n, d) :: rest' else (m, c) :: (n, d) :: rest'
    | [] => if c = 0 then [] else [(m, c)]

/-- A term list sorted and combined (`combineT`). -/
@[specialize] def normT [DecidableEq M] (cmp : M → M → Ordering) (p : List (M × Rat)) : List (M × Rat) :=
  combineT (p.mergeSort fun a b => cmp a.1 b.1 != .gt)

variable {R : Type u} [ExpField R]

/-- The value of a term list, given the values `f` of its monomials. -/
def sumT (f : M → R) : List (M × Rat) → R
  | [] => 0
  | (m, c) :: p => ratR c * f m + sumT f p

@[simp] theorem sumT_nil (f : M → R) : sumT f [] = 0 := rfl

@[simp] theorem sumT_cons (f : M → R) (m : M) (c : Rat) (p : List (M × Rat)) :
    sumT f ((m, c) :: p) = ratR c * f m + sumT f p := rfl

theorem sumT_append (f : M → R) (p q : List (M × Rat)) : sumT f (p ++ q) = sumT f p + sumT f q := by
  induction p with
  | nil => simp; grind
  | cons t p ih => obtain ⟨m, c⟩ := t; simp [ih]; grind

theorem ratR_add_eq_zero {c d : Rat} (h : c + d = 0) : ratR (R := R) c + ratR d = 0 := by
  rw [← ratR_add, h, ratR_zero]

theorem sumT_addT (f : M → R) (cmp : M → M → Ordering) (hcmp : ∀ m n, cmp m n = .eq → m = n)
    (p q : List (M × Rat)) : sumT f (addT cmp p q) = sumT f p + sumT f q := by
  fun_induction addT cmp p q
  all_goals simp only [sumT_cons, sumT_nil, *]
  all_goals first
    | grind
    | (rename_i hmn hz _; have := ratR_add_eq_zero (R := R) hz; rw [hcmp _ _ hmn] at *; grind)
    | (rename_i hmn _ _; rw [hcmp _ _ hmn] at *; simp only [ratR_add]; grind)

theorem sumT_map_scale (f : M → R) (k : Rat) (p : List (M × Rat)) :
    sumT f (p.map fun t => (t.1, t.2 * k)) = ratR k * sumT f p := by
  induction p with
  | nil => simp; grind
  | cons t p ih => obtain ⟨m, c⟩ := t; simp [ih, ratR_mul]; grind

theorem sumT_scaleT (f : M → R) (k : Rat) (p : List (M × Rat)) :
    sumT f (scaleT k p) = ratR k * sumT f p := by
  unfold scaleT
  split
  · subst_vars; simp [ratR_zero]; grind
  · exact sumT_map_scale f k p

theorem sumT_mulMT (f : M → R) (mulM : M → M → M) (t : M × Rat) (p : List (M × Rat))
    (h : ∀ n, f (mulM t.1 n) = f t.1 * f n) :
    sumT f (mulMT mulM t p) = ratR t.2 * f t.1 * sumT f p := by
  unfold mulMT
  split
  · rename_i h0; rw [h0, ratR_zero]; simp; grind
  · induction p with
    | nil => simp; grind
    | cons u p ih => obtain ⟨n, d⟩ := u; simp [ih, ratR_mul, h]; grind

theorem sumT_mergeRows (f : M → R) (cmp : M → M → Ordering) (hcmp : ∀ m n, cmp m n = .eq → m = n) :
    ∀ rows : List (List (M × Rat)),
      ((mergeRows cmp rows).map (sumT f)).foldr (· + ·) 0 = (rows.map (sumT f)).foldr (· + ·) 0
  | a :: b :: rest => by
    simp only [mergeRows, List.map_cons, List.foldr_cons, sumT_addT f cmp hcmp, sumT_mergeRows f cmp hcmp rest]
    grind
  | [] => rfl
  | [_] => rfl

theorem sumT_mergeAll (f : M → R) (cmp : M → M → Ordering) (hcmp : ∀ m n, cmp m n = .eq → m = n)
    (rows : List (List (M × Rat))) :
    sumT f (mergeAll cmp rows) = (rows.map (sumT f)).foldr (· + ·) 0 := by
  fun_induction mergeAll cmp rows
  · simp
  · simp; grind
  · rename_i ih; rw [ih, sumT_mergeRows f cmp hcmp]

theorem sumT_mulT (f : M → R) (cmp : M → M → Ordering) (hcmp : ∀ m n, cmp m n = .eq → m = n)
    (mulM : M → M → M) (p q : List (M × Rat)) (h : ∀ m n, f (mulM m n) = f m * f n) :
    sumT f (mulT cmp mulM p q) = sumT f p * sumT f q := by
  unfold mulT
  rw [sumT_mergeAll f cmp hcmp]
  induction p with
  | nil => simp; grind
  | cons t p ih =>
    obtain ⟨m, c⟩ := t
    simp only [List.map_cons, List.foldr_cons, ih, sumT_cons]
    rw [sumT_mulMT f mulM (m, c) q (h m)]
    grind

theorem sumT_perm (f : M → R) {p q : List (M × Rat)} (h : p.Perm q) : sumT f p = sumT f q := by
  induction h with
  | nil => rfl
  | cons t _ ih => obtain ⟨m, c⟩ := t; simp [ih]
  | swap t u l => obtain ⟨m, c⟩ := t; obtain ⟨n, d⟩ := u; simp; grind
  | trans _ _ ih1 ih2 => rw [ih1, ih2]

theorem sumT_combineT [DecidableEq M] (f : M → R) (p : List (M × Rat)) : sumT f (combineT p) = sumT f p := by
  induction p with
  | nil => rfl
  | cons t p ih =>
    obtain ⟨m, c⟩ := t
    simp only [combineT]
    split
    · rename_i n d rest' heq
      rw [heq] at ih
      simp only [sumT_cons] at ih
      split
      · subst_vars
        split
        · rename_i hz
          have : ratR (R := R) c + ratR d = 0 := by rw [← ratR_add, hz, ratR_zero]
          simp; grind
        · simp [ratR_add]; grind
      · split
        · subst_vars; simp [ratR_zero]; grind
        · simp; grind
    · rename_i heq
      rw [heq] at ih
      simp only [sumT_nil] at ih
      split
      · subst_vars; simp [ratR_zero]; grind
      · simp; grind

theorem sumT_normT [DecidableEq M] (f : M → R) (cmp : M → M → Ordering) (p : List (M × Rat)) :
    sumT f (normT cmp p) = sumT f p := by
  unfold normT
  rw [sumT_combineT]
  exact sumT_perm f (List.mergeSort_perm _ _)

theorem sumT_filter (f : M → R) (P : M × Rat → Bool) (p : List (M × Rat)) :
    sumT f p = sumT f (p.filter P) + sumT f (p.filter fun t => !P t) := by
  induction p with
  | nil => simp; grind
  | cons t p ih =>
    obtain ⟨m, c⟩ := t
    by_cases hP : P (m, c) = true
    · simp [hP, ih]; grind
    · simp [hP, ih]; grind

theorem sumT_neg (f : M → R) (p : List (M × Rat)) :
    sumT f (p.map fun t => (t.1, -t.2)) = -sumT f p := by
  induction p with
  | nil => simp; grind
  | cons t p ih => obtain ⟨m, c⟩ := t; simp [ih, ratR_neg]; grind

end Terms

/-! ## Values -/

section Values
variable {R : Type u} [ExpField R]

/-- The value of `ρ i ^ e`: an integer power for a positive (odd) atom, else a natural one. -/
def powA (ρ : Nat → R) (i : Nat) (e : Int) : R := if i % 2 = 1 then ρ i ^ e else ρ i ^ e.toNat

def PMono.den (ρ : Nat → R) : PMono → R
  | [] => 1
  | (i, e) :: m => powA ρ i e * PMono.den ρ m

def PPoly.den (ρ : Nat → R) (p : PPoly) : R := sumT (PMono.den ρ) p

def Mono.den (ρ : Nat → R) (m : Mono) : R := PMono.den ρ m.pm * ExpField.exp (PPoly.den ρ m.ex)

def Poly.den (ρ : Nat → R) (p : Poly) : R := sumT (Mono.den ρ) p

/-- Positive atoms have positive values. -/
def PosAtoms (ρ : Nat → R) : Prop := ∀ i, i % 2 = 1 → 0 < ρ i

end Values

/-! ## Atom powers -/

/-- The exponent of `x ^ e * x ^ f` (natural exponents for an even id). -/
@[inline] def addExp (i : Nat) (e f : Int) : Int :=
  if i % 2 = 1 then e + f else ((e.toNat + f.toNat : Nat) : Int)

def PMono.mul : PMono → PMono → PMono
  | [], b => b
  | (i, e) :: a, [] => (i, e) :: a
  | (i, e) :: a, (j, f) :: b =>
    if i < j then (i, e) :: PMono.mul a ((j, f) :: b)
    else if j < i then (j, f) :: PMono.mul ((i, e) :: a) b
    else
      let s := addExp i e f
      if s = 0 then PMono.mul a b else (i, s) :: PMono.mul a b
termination_by a b => a.length + b.length

/-- Every exponent negated (the inverse of a monomial of positive atoms). -/
def PMono.inv (m : PMono) : PMono := m.map fun t => (t.1, -t.2)

/-- The positive (odd) atoms of a monomial. -/
def PMono.posPart (m : PMono) : PMono := m.filter fun t => t.1 % 2 == 1

def PPoly.add (p q : PPoly) : PPoly := addT cmpPM p q
def PPoly.neg (p : PPoly) : PPoly := p.map fun t => (t.1, -t.2)

def Mono.mul (m n : Mono) : Mono := ⟨PMono.mul m.pm n.pm, PPoly.add m.ex n.ex⟩
/-- The inverse of a monomial of positive atoms and an exponential factor. -/
def Mono.inv (m : Mono) : Mono := ⟨PMono.inv m.pm, PPoly.neg m.ex⟩

section Lemmas
variable {R : Type u} [ExpField R]

theorem powA_add (ρ : Nat → R) (hρ : PosAtoms ρ) (i : Nat) (e f : Int) :
    powA ρ i (addExp i e f) = powA ρ i e * powA ρ i f := by
  unfold powA addExp
  split
  · rename_i h
    exact Field.zpow_add (Preorder.ne_of_gt (hρ i h)) e f
  · simp only [Int.toNat_natCast]
    exact Semiring.pow_add _ _ _

theorem powA_zero (ρ : Nat → R) (i : Nat) : powA ρ i 0 = 1 := by
  unfold powA; split
  · exact Field.zpow_zero _
  · exact Semiring.pow_zero _

theorem PMono.den_mul (ρ : Nat → R) (hρ : PosAtoms ρ) (a b : PMono) :
    PMono.den ρ (PMono.mul a b) = PMono.den ρ a * PMono.den ρ b := by
  fun_induction PMono.mul a b with
  | case1 b => simp [PMono.den]; grind
  | case2 i e a => simp [PMono.den]; grind
  | case3 i e a j f b _ ih => simp only [PMono.den, ih]; grind
  | case4 i e a j f b _ _ ih => simp only [PMono.den, ih]; grind
  | case5 i e a j f b h1 h2 s hs ih =>
    have hij : i = j := by omega
    subst hij
    have := powA_add ρ hρ i e f
    rw [show addExp i e f = s from rfl, hs, powA_zero] at this
    simp only [PMono.den, ih]; grind
  | case6 i e a j f b h1 h2 s hs ih =>
    have hij : i = j := by omega
    subst hij
    have := powA_add ρ hρ i e f
    simp only [PMono.den, ih]
    rw [show s = addExp i e f from rfl, this]; grind

/-- A monomial of positive atoms is not zero, and its inverse is `PMono.inv`. -/
theorem PMono.den_inv (ρ : Nat → R) (hρ : PosAtoms ρ) :
    ∀ m : PMono, (∀ t ∈ m, t.1 % 2 = 1) → PMono.den ρ (PMono.inv m) * PMono.den ρ m = 1
  | [], _ => by simp [PMono.inv, PMono.den]; grind
  | (i, e) :: m, h => by
    have hi : i % 2 = 1 := h (i, e) (by simp)
    have ih := PMono.den_inv ρ hρ m (fun t ht => h t (by simp [ht]))
    simp only [PMono.inv, List.map_cons] at ih ⊢
    simp only [PMono.den]
    have hne : ρ i ≠ 0 := Preorder.ne_of_gt (hρ i hi)
    have e1 : powA ρ i (-e) * powA ρ i e = 1 := by
      unfold powA; rw [ite_eq_left hi, ite_eq_left hi, ← Field.zpow_add hne, show -e + e = 0 by omega, Field.zpow_zero]
    grind

theorem PMono.posPart_odd (m : PMono) : ∀ t ∈ PMono.posPart m, t.1 % 2 = 1 := by
  intro t ht
  simp [PMono.posPart, List.mem_filter] at ht
  exact ht.2

theorem pow_pos' {a : R} (ha : 0 < a) (n : Nat) : 0 < a ^ n := by
  induction n with
  | zero => rw [Semiring.pow_zero]; exact OrderedRing.zero_lt_one
  | succ n ih => rw [Semiring.pow_succ]; exact OrderedRing.mul_pos ih ha

theorem zpow_pos' {a : R} (ha : 0 < a) : ∀ e : Int, 0 < a ^ e
  | (n : Nat) => by rw [Field.zpow_natCast]; exact pow_pos' ha n
  | .negSucc n => by
    rw [Int.negSucc_eq, Field.zpow_neg, show ((n : Int) + 1) = ((n + 1 : Nat) : Int) by omega,
      Field.zpow_natCast]
    exact Field.IsOrdered.inv_pos_iff.mpr (pow_pos' ha _)

theorem PMono.den_pos (ρ : Nat → R) (hρ : PosAtoms ρ) :
    ∀ m : PMono, (∀ t ∈ m, t.1 % 2 = 1) → 0 < PMono.den ρ m
  | [], _ => by simp [PMono.den]; exact OrderedRing.zero_lt_one
  | (i, e) :: m, h => by
    have hi : i % 2 = 1 := h (i, e) (by simp)
    have ih := PMono.den_pos ρ hρ m (fun t ht => h t (by simp [ht]))
    simp only [PMono.den]
    apply OrderedRing.mul_pos _ ih
    unfold powA; rw [ite_eq_left hi]
    exact zpow_pos' (hρ i hi) e

theorem PPoly.den_add (ρ : Nat → R) (p q : PPoly) : PPoly.den ρ (PPoly.add p q) = PPoly.den ρ p + PPoly.den ρ q :=
  sumT_addT _ _ (fun _ _ h => cmpPM_eq h) p q

theorem PPoly.den_neg (ρ : Nat → R) (p : PPoly) : PPoly.den ρ (PPoly.neg p) = -PPoly.den ρ p :=
  sumT_neg _ p

theorem Mono.den_mul (ρ : Nat → R) (hρ : PosAtoms ρ) (m n : Mono) :
    Mono.den ρ (Mono.mul m n) = Mono.den ρ m * Mono.den ρ n := by
  simp only [Mono.den, Mono.mul, PMono.den_mul ρ hρ, PPoly.den_add, ExpField.exp_add]
  grind

theorem Mono.den_one (ρ : Nat → R) : Mono.den ρ Mono.one = 1 := by
  simp [Mono.den, Mono.one, PMono.den, PPoly.den, ExpField.exp_zero]; grind

end Lemmas

section MonoInv
variable {R : Type u} [ExpField R]

theorem Mono.den_inv_mul (ρ : Nat → R) (hρ : PosAtoms ρ) (m : Mono) (hm : ∀ t ∈ m.pm, t.1 % 2 = 1) :
    Mono.den ρ (Mono.inv m) * Mono.den ρ m = 1 := by
  simp only [Mono.den, Mono.inv, PPoly.den_neg]
  have h1 := PMono.den_inv ρ hρ m.pm hm
  have h2 : ExpField.exp (-PPoly.den ρ m.ex) * ExpField.exp (PPoly.den ρ m.ex) = 1 := by
    rw [← ExpField.exp_add]; have : -PPoly.den ρ m.ex + PPoly.den ρ m.ex = 0 := by grind
    rw [this, ExpField.exp_zero]
  grind

theorem Mono.den_pos (ρ : Nat → R) (hρ : PosAtoms ρ) (m : Mono) (hm : ∀ t ∈ m.pm, t.1 % 2 = 1) :
    0 < Mono.den ρ m :=
  OrderedRing.mul_pos (PMono.den_pos ρ hρ m.pm hm) (ExpField.exp_pos _)

end MonoInv

/-! ## Polynomials -/

namespace Poly

def add (p q : Poly) : Poly := addT cmpMono p q
def neg (p : Poly) : Poly := p.map fun t => (t.1, -t.2)
def sub (p q : Poly) : Poly := add p (neg q)
def scale (k : Rat) (p : Poly) : Poly := scaleT k p
def mulMono (t : Mono × Rat) (p : Poly) : Poly := mulMT Mono.mul t p
def mul (p q : Poly) : Poly := mulT cmpMono Mono.mul p q
def const (q : Rat) : Poly := if q = 0 then [] else [(Mono.one, q)]
def one : Poly := [(Mono.one, 1)]
/-- The atom `i` (power 1). -/
def atom (i : Nat) : Poly := [(⟨[(i, 1)], []⟩, 1)]
/-- The exponent `P` as a polynomial (monomials without exponential factor). -/
def ofPPoly (p : PPoly) : Poly := p.map fun t => (⟨t.1, []⟩, t.2)
/-- `p ^ n`. -/
def pow (p : Poly) : Nat → Poly
  | 0 => one
  | n + 1 => mul (pow p n) p

/-- `P = c · u · P̂` with `c` the leading coefficient, `u` the leading monomial's positive atoms
and exponential factor, so that `P̂` has the leading coefficient `1` and the leading monomial
has no positive atoms and no exponential factor; `P̂` is the same for `P` and `μ · P` (module
doc). `(1, 1, P)` for `P = 0` or a zero leading coefficient. -/
def unitNorm (p : Poly) : Rat × Mono × Poly :=
  match p with
  | [] => (1, Mono.one, [])
  | (m, c) :: _ =>
    if c = 0 then (1, Mono.one, p)
    else
      let u : Mono := ⟨PMono.posPart m.pm, m.ex⟩
      (c, u, mulMono (Mono.inv u, c⁻¹) p)

variable {R : Type u} [ExpField R]

theorem den_add (ρ : Nat → R) (p q : Poly) : den ρ (add p q) = den ρ p + den ρ q :=
  sumT_addT _ _ (fun _ _ h => cmpMono_eq h) p q

theorem den_neg (ρ : Nat → R) (p : Poly) : den ρ (neg p) = -den ρ p := sumT_neg _ p

theorem den_sub (ρ : Nat → R) (p q : Poly) : den ρ (sub p q) = den ρ p - den ρ q := by
  simp [sub, den_add, den_neg]; grind

theorem den_scale (ρ : Nat → R) (k : Rat) (p : Poly) : den ρ (scale k p) = ratR k * den ρ p :=
  sumT_scaleT _ k p

theorem den_mulMono (ρ : Nat → R) (hρ : PosAtoms ρ) (t : Mono × Rat) (p : Poly) :
    den ρ (mulMono t p) = ratR t.2 * Mono.den ρ t.1 * den ρ p :=
  sumT_mulMT _ _ t p (fun n => Mono.den_mul ρ hρ t.1 n)

theorem den_mul (ρ : Nat → R) (hρ : PosAtoms ρ) (p q : Poly) : den ρ (mul p q) = den ρ p * den ρ q :=
  sumT_mulT _ _ (fun _ _ h => cmpMono_eq h) _ p q (Mono.den_mul ρ hρ)

theorem den_const (ρ : Nat → R) (q : Rat) : den ρ (const q) = ratR q := by
  unfold const; split
  · subst_vars; simp [den, ratR_zero]
  · simp [den, Mono.den_one]; grind

theorem den_one (ρ : Nat → R) : den ρ one = 1 := by
  simp [one, den, Mono.den_one, ratR_one]; grind

theorem den_atom (ρ : Nat → R) (i : Nat) : den ρ (atom i) = ρ i := by
  simp [atom, den, Mono.den, PMono.den, PPoly.den, ExpField.exp_zero, ratR_one, powA]
  split
  · simp [Field.zpow_one]; grind
  · simp [Semiring.pow_one]; grind

theorem den_ofPPoly (ρ : Nat → R) (p : PPoly) : den ρ (ofPPoly p) = PPoly.den ρ p := by
  induction p with
  | nil => rfl
  | cons t p ih =>
    obtain ⟨m, c⟩ := t
    simp only [ofPPoly, List.map_cons, den, PPoly.den, sumT_cons] at ih ⊢
    rw [ih]; simp [Mono.den, PPoly.den, ExpField.exp_zero]; grind

theorem den_pow (ρ : Nat → R) (hρ : PosAtoms ρ) (p : Poly) (n : Nat) : den ρ (pow p n) = den ρ p ^ n := by
  induction n with
  | zero => simp [pow, den_one, Semiring.pow_zero]
  | succ n ih => simp [pow, den_mul ρ hρ, ih, Semiring.pow_succ]

theorem den_unitNorm (ρ : Nat → R) (hρ : PosAtoms ρ) (p : Poly) :
    den ρ p = ratR (unitNorm p).1 * Mono.den ρ (unitNorm p).2.1 * den ρ (unitNorm p).2.2 := by
  unfold unitNorm
  split
  · simp [den, Mono.den_one, ratR_one]; grind
  · rename_i m c rest
    split
    · simp [Mono.den_one, ratR_one]; grind
    · rename_i hc
      simp only
      rw [den_mulMono ρ hρ]
      have hu := Mono.den_inv_mul ρ hρ ⟨PMono.posPart m.pm, m.ex⟩ (PMono.posPart_odd m.pm)
      have hc' : ratR (R := R) c * ratR c⁻¹ = 1 := by
        rw [← ratR_mul, Rat.mul_inv_cancel c hc, ratR_one]
      simp only at hu ⊢
      grind

theorem unitNorm_unit (p : Poly) : ∀ t ∈ (unitNorm p).2.1.pm, t.1 % 2 = 1 := by
  unfold unitNorm
  split
  · simp [Mono.one]
  · split
    · simp [Mono.one]
    · exact PMono.posPart_odd _

end Poly

end KV.Val
