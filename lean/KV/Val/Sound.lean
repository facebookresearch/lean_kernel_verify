/-
Copyright (c) Meta Platforms, Inc. and affiliates.

This source code is licensed under the MIT license found in the
LICENSE file in the root directory of this source tree.
-/

import KV.Val.Norm

/-!
Soundness of the normalizer (lean/KV/Val/Norm.lean): `checkEq_sound`.

The atoms the normalizer creates stand for values of the expression (`keyVal`: `max` of the
arguments, `log` of a polynomial, ...). A valuation `ρ` of the atom ids *models* a table
(`Models`) if it gives every key's atom the key's value and every odd (positive) id a positive
value. Each step of the normalizer returns a polynomial whose value under every model of the
table it returns is the value it should have (`Res`); a table only grows (`Prefix`), and a model
of a table models its prefixes, so the steps compose without any statement about which atoms a
polynomial mentions. At the end `tableOk` (each key reads only earlier atoms, and an `invPos`
key's polynomial is positive) gives a model (`exists_models`, built by recursion on the id), so
equal normal forms mean equal values.

The hash map of the table is only a hint (`St.intern` compares the key it finds with the table),
and the orders of Poly.lean only make normal forms canonical: neither appears in a theorem.
-/

namespace KV.Val

open Lean.Grind

attribute [local instance] Semiring.natCast Ring.intCast

section
variable {R : Type u} [ExpField R]

/-! ## Values of keys -/

/-- `op` folded over a list (`0` for the empty list). -/
def foldOp (op : R → R → R) : List R → R
  | [] => 0
  | [a] => a
  | a :: l => op a (foldOp op l)

/-- The value of a key's atom under the valuation `ρ` of the atoms. -/
def keyVal (env : Env R) (ρ : Nat → R) : Key → R
  | .real i => env.real i
  | .pos i => env.pos i
  | .logNat n => ExpField.log ((n + 2 : Nat) : R)
  | .logOf id => ExpField.log (ρ id)
  | .expo e => ExpField.exp (PPoly.den ρ e)
  | .inv p => (Poly.den ρ p)⁻¹
  | .invPos p => (Poly.den ρ p)⁻¹
  | .log p => ExpField.log (Poly.den ρ p)
  | .logPos p => ExpField.log (Poly.den ρ p)
  | .max ps => foldOp Max.max (ps.map (Poly.den ρ))
  | .min ps => foldOp Min.min (ps.map (Poly.den ρ))
  | .guard c p => if env.bool c then Poly.den ρ p else 0

/-- `ρ` gives each key's atom the key's value, and positive atoms positive values. -/
structure Models (env : Env R) (ρ : Nat → R) (keys : Array Key) : Prop where
  pos : PosAtoms ρ
  val : ∀ j (h : j < keys.size), ρ (keys[j].idAt j) = keyVal env ρ keys[j]

end

/-- `b` extends `a`. -/
def Prefix (a b : Array Key) : Prop := ∀ j (h : j < a.size), ∃ h' : j < b.size, b[j] = a[j]

theorem Prefix.refl (a : Array Key) : Prefix a a := fun _ h => ⟨h, rfl⟩

theorem Prefix.trans {a b c : Array Key} (h1 : Prefix a b) (h2 : Prefix b c) : Prefix a c := by
  intro j hj
  obtain ⟨hb, eb⟩ := h1 j hj
  obtain ⟨hc, ec⟩ := h2 j hb
  exact ⟨hc, ec.trans eb⟩

theorem Prefix.push (a : Array Key) (k : Key) : Prefix a (a.push k) := by
  intro j hj
  exact ⟨by simp; omega, by simp [Array.getElem_push, hj]⟩

section
variable {R : Type u} [ExpField R]

theorem Models.mono {env : Env R} {ρ : Nat → R} {a b : Array Key} (hp : Prefix a b)
    (h : Models env ρ b) : Models env ρ a := by
  refine ⟨h.pos, fun j hj => ?_⟩
  obtain ⟨hb, eb⟩ := hp j hj
  have := h.val j hb
  rw [eb] at this
  exact this

/-- The result `r` of a step from state `s`: the table grows, and the polynomial has value `v ρ`
under every model of the new table. -/
def Res (env : Env R) (s : St) (r : Poly × St) (v : (Nat → R) → R) : Prop :=
  Prefix s.keys r.2.keys ∧ ∀ ρ, Models env ρ r.2.keys → Poly.den ρ r.1 = v ρ

theorem Res.of_prefix {env : Env R} {s s' : St} {r : Poly × St} {v : (Nat → R) → R}
    (hp : Prefix s.keys s'.keys) (h : Res env s' r v) : Res env s r v :=
  ⟨hp.trans h.1, h.2⟩

/-! ## The table -/

theorem St.push_spec (env : Env R) (s : St) (k : Key) :
    Prefix s.keys (s.push k).2.keys ∧
      ∀ ρ, Models env ρ (s.push k).2.keys → ρ (s.push k).1 = keyVal env ρ k := by
  refine ⟨Prefix.push _ _, fun ρ hm => ?_⟩
  have := hm.val s.keys.size (by simp [St.push])
  simpa [St.push] using this

theorem St.intern_spec (env : Env R) (s : St) (k : Key) :
    Prefix s.keys (s.intern k).2.keys ∧
      ∀ ρ, Models env ρ (s.intern k).2.keys → ρ (s.intern k).1 = keyVal env ρ k := by
  unfold St.intern
  split
  · rename_i j _
    split
    · rename_i hj
      split
      · rename_i he
        refine ⟨Prefix.refl _, fun ρ hm => ?_⟩
        have := hm.val j hj
        rw [he] at this
        exact this
      · exact St.push_spec env s k
    · exact St.push_spec env s k
  · exact St.push_spec env s k

theorem St.keyOf_spec {env : Env R} {ρ : Nat → R} {s : St} {id : Nat} {k : Key}
    (h : s.keyOf id = some k) (hm : Models env ρ s.keys) : ρ id = keyVal env ρ k := by
  unfold St.keyOf at h
  split at h
  · rename_i hj
    split at h
    · rename_i he
      cases h
      have := hm.val (id / 2) hj
      rw [he] at this
      exact this
    · cases h
  · cases h

/-! ## Values only depend on the atoms read -/

theorem PMono.den_congr {ρ ρ' : Nat → R} {n : Nat} :
    ∀ m : PMono, (m.all fun u => u.1 < n) = true → (∀ j < n, ρ j = ρ' j) → PMono.den ρ m = PMono.den ρ' m
  | [], _, _ => rfl
  | (i, e) :: m, hm, h => by
    simp only [List.all_cons, Bool.and_eq_true, decide_eq_true_eq] at hm
    simp only [PMono.den, powA, h i hm.1, PMono.den_congr m hm.2 h]

theorem PPoly.den_congr {ρ ρ' : Nat → R} {n : Nat} (p : PPoly) (hp : PPoly.idsBelow n p = true)
    (h : ∀ j < n, ρ j = ρ' j) : PPoly.den ρ p = PPoly.den ρ' p := by
  induction p with
  | nil => rfl
  | cons t p ih =>
    obtain ⟨m, c⟩ := t
    simp only [PPoly.idsBelow, List.all_cons, Bool.and_eq_true] at hp
    simp only [PPoly.den, sumT_cons] at ih ⊢
    rw [PMono.den_congr m hp.1 h, ih hp.2]

theorem Poly.den_congr {ρ ρ' : Nat → R} {n : Nat} (p : Poly) (hp : Poly.idsBelow n p = true)
    (h : ∀ j < n, ρ j = ρ' j) : Poly.den ρ p = Poly.den ρ' p := by
  induction p with
  | nil => rfl
  | cons t p ih =>
    obtain ⟨m, c⟩ := t
    simp only [Poly.idsBelow, List.all_cons, Bool.and_eq_true] at hp
    simp only [Poly.den, sumT_cons] at ih ⊢
    rw [ih hp.2, Mono.den, Mono.den, PMono.den_congr m.pm hp.1.1 h, PPoly.den_congr m.ex hp.1.2 h]

theorem keyVal_congr (env : Env R) {ρ ρ' : Nat → R} {n : Nat} (k : Key) (hk : k.refsBelow n = true)
    (h : ∀ j < n, ρ j = ρ' j) : keyVal env ρ k = keyVal env ρ' k := by
  have hl : ∀ ps : List Poly, (ps.all (Poly.idsBelow n)) = true →
      ps.map (Poly.den ρ) = ps.map (Poly.den ρ') := by
    intro ps hps
    apply List.map_congr_left
    intro p hp
    exact Poly.den_congr p (List.all_eq_true.mp hps p hp) h
  cases k <;> simp only [Key.refsBelow, decide_eq_true_eq] at hk <;> simp only [keyVal]
  all_goals first
    | rfl
    | rw [h _ hk]
    | rw [PPoly.den_congr _ hk h]
    | rw [Poly.den_congr _ hk h]
    | rw [hl _ hk]

/-! ## Positivity -/

theorem pow_nonneg' {b : R} (hb : 0 ≤ b) : ∀ k : Nat, 0 ≤ b ^ k
  | 0 => by rw [Semiring.pow_zero]; exact OrderedRing.zero_le_one
  | k + 1 => by rw [Semiring.pow_succ]; exact OrderedRing.mul_nonneg (pow_nonneg' hb k) hb

theorem pow_two_mul (a : R) (k : Nat) : a ^ (2 * k) = (a ^ 2) ^ k := by
  induction k with
  | zero => simp [Semiring.pow_zero]
  | succ k ih => rw [show 2 * (k + 1) = 2 * k + 2 by omega, Semiring.pow_add, ih, ← Semiring.pow_succ]

theorem pow_nonneg_even {a : R} {n : Nat} (hn : n % 2 = 0) : 0 ≤ a ^ n := by
  obtain ⟨k, rfl⟩ : ∃ k, n = 2 * k := ⟨n / 2, by omega⟩
  rw [pow_two_mul]
  exact pow_nonneg' OrderedRing.sq_nonneg k

theorem PMono.den_nonneg (ρ : Nat → R) (hρ : PosAtoms ρ) :
    ∀ m : PMono, PMono.nonnegB m = true → 0 ≤ PMono.den ρ m
  | [], _ => by simp [PMono.den]; exact OrderedRing.zero_le_one
  | (i, e) :: m, h => by
    simp only [PMono.nonnegB, List.all_cons, Bool.and_eq_true, Bool.or_eq_true, beq_iff_eq] at h
    simp only [PMono.den]
    apply OrderedRing.mul_nonneg _ (PMono.den_nonneg ρ hρ m h.2)
    unfold powA
    split
    · rename_i hi; exact Preorder.le_of_lt (zpow_pos' (hρ i hi) e)
    · rename_i hi
      rcases h.1 with h1 | h1
      · exact absurd h1 hi
      · apply pow_nonneg_even; omega

theorem PMono.posB_odd {m : PMono} (h : PMono.posB m = true) : ∀ t ∈ m, t.1 % 2 = 1 := by
  intro t ht
  have := List.all_eq_true.mp h t ht
  simpa using this

theorem Poly.posB_den (ρ : Nat → R) (hρ : PosAtoms ρ) (p : Poly) (h : Poly.posB p = true) :
    0 < Poly.den ρ p := by
  simp only [Poly.posB, Bool.and_eq_true] at h
  obtain ⟨hall, hany⟩ := h
  induction p with
  | nil => simp at hany
  | cons t p ih =>
    obtain ⟨m, c⟩ := t
    simp only [List.all_cons, Bool.and_eq_true, decide_eq_true_eq] at hall
    have hc := ratR_pos (R := R) hall.1.1
    have hm : 0 ≤ Mono.den ρ m :=
      OrderedRing.mul_nonneg (PMono.den_nonneg ρ hρ m.pm hall.1.2) (Preorder.le_of_lt (ExpField.exp_pos _))
    have hsum : 0 ≤ Poly.den ρ p := by
      clear ih hany
      induction p with
      | nil => exact Std.le_refl _
      | cons u p ih' =>
        obtain ⟨n, d⟩ := u
        simp only [List.all_cons, Bool.and_eq_true, decide_eq_true_eq] at hall
        simp only [Poly.den, sumT_cons] at ih' ⊢
        have hn : 0 ≤ Mono.den ρ n := by
          unfold Mono.den
          exact OrderedRing.mul_nonneg (PMono.den_nonneg ρ hρ n.pm hall.2.1.2)
            (Preorder.le_of_lt (ExpField.exp_pos (PPoly.den ρ n.ex)))
        have := OrderedRing.mul_nonneg (Preorder.le_of_lt (ratR_pos (R := R) hall.2.1.1)) hn
        have := ih' ⟨hall.1, hall.2.2⟩
        grind
    simp only [List.any_cons, Bool.or_eq_true] at hany
    simp only [Poly.den, sumT_cons]
    rcases hany with h1 | h1
    · have : 0 < Mono.den ρ m := Mono.den_pos ρ hρ m (PMono.posB_odd h1)
      have := OrderedRing.mul_pos hc this
      simp only [Poly.den] at hsum
      grind
    · have := ih hall.2 h1
      have := OrderedRing.mul_nonneg (Preorder.le_of_lt hc) hm
      simp only [Poly.den] at *
      grind

/-! ## A model of a valid table -/

/-- The valuation of a table's atoms, key by key (`1` for an id of no key). -/
noncomputable def modelVal (env : Env R) (keys : Array Key) (id : Nat) : R :=
  if h : id / 2 < keys.size then
    if keys[id / 2].idAt (id / 2) = id then
      keyVal env (fun j => if j < 2 * (id / 2) then modelVal env keys j else 1) keys[id / 2]
    else 1
  else 1
termination_by id
decreasing_by omega

theorem idAt_div (k : Key) (j : Nat) : k.idAt j / 2 = j := by
  unfold Key.idAt; split <;> omega

theorem idAt_odd {k : Key} {j : Nat} (h : k.idAt j % 2 = 1) : k.isPos = true := by
  unfold Key.idAt at h; split at h
  · assumption
  · omega

theorem tableOk_at {keys : Array Key} (h : tableOk keys = true) (j : Nat) (hj : j < keys.size) :
    keys[j].refsBelow (2 * j) = true ∧ keys[j].posOk = true := by
  unfold tableOk at h
  have := List.all_eq_true.mp h j (List.mem_range.mpr hj)
  simp only [Array.getElem?_eq_getElem hj, Bool.and_eq_true] at this
  exact this

theorem keyVal_pos (env : Env R) (ρ : Nat → R) (hρ : PosAtoms ρ) (k : Key) (hk : k.isPos = true)
    (hok : k.posOk = true) : 0 < keyVal env ρ k := by
  cases k with
  | pos i => exact env.pos_pos i
  | logNat n =>
    apply log_pos
    have : ((1 : Nat) : R) < ((n + 2 : Nat) : R) := OrderedRing.natCast_lt_natCast_of_lt _ _ (by omega)
    rwa [Semiring.natCast_one] at this
  | expo e => exact ExpField.exp_pos _
  | invPos p =>
    simp only [Key.posOk] at hok
    exact Field.IsOrdered.inv_pos_iff.mpr (Poly.posB_den ρ hρ _ hok)
  | _ => simp [Key.isPos] at hk

theorem modelVal_pos (env : Env R) (keys : Array Key) (hok : tableOk keys = true) :
    PosAtoms (modelVal env keys) := by
  intro id
  induction id using Nat.strongRecOn with
  | ind id ih =>
    intro hid
    rw [modelVal]
    split
    · rename_i h1
      split
      · rename_i h2
        apply keyVal_pos
        · intro j hj
          show 0 < (if j < 2 * (id / 2) then modelVal env keys j else 1)
          split
          · exact ih j (by omega) hj
          · exact OrderedRing.zero_lt_one
        · exact idAt_odd (h2 ▸ hid)
        · exact (tableOk_at hok _ h1).2
      · exact OrderedRing.zero_lt_one
    · exact OrderedRing.zero_lt_one

theorem exists_models (env : Env R) (keys : Array Key) (hok : tableOk keys = true) :
    ∃ ρ, Models env ρ keys := by
  refine ⟨modelVal env keys, modelVal_pos env keys hok, fun j hj => ?_⟩
  rw [modelVal]
  have hd := idAt_div keys[j] j
  have h1 : keys[j].idAt j / 2 < keys.size := by rw [hd]; exact hj
  rw [dite_eq_left h1]
  have h2 : keys[keys[j].idAt j / 2].idAt (keys[j].idAt j / 2) = keys[j].idAt j := by
    simp only [hd]
  rw [ite_eq_left h2]
  simp only [hd]
  apply keyVal_congr env _ (tableOk_at hok j hj).1
  intro i hi
  simp [hi]


/-! ## Lemmas on `exp`, `log` and powers -/

theorem ratR_of_den_one {k : Rat} (h : k.den = 1) : ratR (R := R) k = (k.num : R) := by
  unfold ratR; rw [h, Semiring.natCast_one, Field.div_eq_mul_inv, Field.inv_one, Semiring.mul_one]

theorem exp_natMul (x : R) : ∀ n : Nat, ExpField.exp ((n : R) * x) = ExpField.exp x ^ n
  | 0 => by rw [Semiring.natCast_zero, Semiring.zero_mul, ExpField.exp_zero, Semiring.pow_zero]
  | n + 1 => by
    rw [Semiring.natCast_succ, Semiring.right_distrib, Semiring.one_mul, ExpField.exp_add, exp_natMul x n,
      Semiring.pow_succ]

theorem exp_intMul (x : R) : ∀ k : Int, ExpField.exp ((k : R) * x) = ExpField.exp x ^ k
  | (n : Nat) => by rw [Ring.intCast_natCast, exp_natMul, Field.zpow_natCast]
  | .negSucc n => by
    have e1 : ((Int.negSucc n : Int) : R) * x = -(((n + 1 : Nat) : R) * x) := by
      rw [Int.negSucc_eq, show -((n : Int) + 1) = -(((n + 1 : Nat) : Int)) by omega, Ring.intCast_neg,
        Ring.intCast_natCast]
      grind
    rw [e1, exp_neg, exp_natMul, Int.negSucc_eq, show -((n : Int) + 1) = -(((n + 1 : Nat) : Int)) by omega,
      Field.zpow_neg, Field.zpow_natCast]

theorem log_zpow {a : R} (ha : 0 < a) (k : Int) : ExpField.log (a ^ k) = (k : R) * ExpField.log a := by
  have := exp_intMul (ExpField.log a) k
  rw [ExpField.exp_log ha] at this
  rw [← this, ExpField.log_exp]

theorem log_pow {a : R} (ha : 0 < a) (n : Nat) : ExpField.log (a ^ n) = (n : R) * ExpField.log a := by
  have := log_zpow ha (n : Int)
  rwa [Field.zpow_natCast, Ring.intCast_natCast] at this

theorem ratR_natCast' (n : Nat) : ratR (R := R) ((n : Int) : Rat) = (n : R) := by
  have : ((n : Int) : Rat) = (n : Rat) := rfl
  rw [this, ratR_natCast]

theorem ratR_intCast (k : Int) : ratR (R := R) (k : Rat) = (k : R) := by
  unfold ratR
  simp only [Rat.num_intCast, Rat.den_intCast, Semiring.natCast_one, Field.div_eq_mul_inv, Field.inv_one,
    Semiring.mul_one]

theorem rat_num_pos {c : Rat} (hc : 0 < c) : 0 < c.num := by
  have := Rat.num_nonneg.mpr (Rat.le_of_lt hc)
  rcases Int.lt_or_eq_of_le this with h' | h'
  · exact h'
  · exact absurd (Rat.num_eq_zero.mp h'.symm) (Rat.ne_of_gt hc)

/-! ## Atom polynomials -/

theorem Poly.asAtom?_spec {p : Poly} {id : Nat} (h : Poly.asAtom? p = some id) : p = Poly.atom id := by
  unfold Poly.asAtom? at h
  split at h
  · cases h; rfl
  · cases h

theorem Mono.den_atomMono (ρ : Nat → R) (id : Nat) : Mono.den ρ (atomMono id) = ρ id := by
  have := Poly.den_atom ρ id
  simp [Poly.atom, Poly.den, ratR_one] at this
  simp only [atomMono]
  grind

theorem intern_atom (env : Env R) (s : St) (k : Key) (v : (Nat → R) → R)
    (hv : ∀ ρ, Models env ρ (s.intern k).2.keys → keyVal env ρ k = v ρ) :
    Res env s (Poly.atom (s.intern k).1, (s.intern k).2) v := by
  obtain ⟨hp, hval⟩ := St.intern_spec env s k
  exact ⟨hp, fun ρ hm => by rw [Poly.den_atom, hval ρ hm, hv ρ hm]⟩

theorem intern_parity (s : St) (k : Key) : (s.intern k).1 % 2 = if k.isPos then 1 else 0 := by
  unfold St.intern St.push
  split
  · split
    · split
      · rename_i h1 h2; subst h2; simp only [Key.idAt]; split <;> omega
      · simp only [Key.idAt]; split <;> omega
    · simp only [Key.idAt]; split <;> omega
  · simp only [Key.idAt]; split <;> omega

theorem inv_pow' (a : R) (n : Nat) : (a⁻¹) ^ n = (a ^ n)⁻¹ := by
  induction n with
  | zero => simp [Semiring.pow_zero, Field.inv_one]
  | succ n ih => rw [Semiring.pow_succ, Semiring.pow_succ, ih, Field.inv_mul]

theorem inv_zpow' (a : R) (e : Int) : (a⁻¹) ^ e = (a ^ e)⁻¹ := by
  match e with
  | (n : Nat) => rw [Field.zpow_natCast, Field.zpow_natCast, inv_pow']
  | .negSucc n =>
    rw [Int.negSucc_eq, Field.zpow_neg, Field.zpow_neg, show (n : Int) + 1 = ((n + 1 : Nat) : Int) by omega,
      Field.zpow_natCast, Field.zpow_natCast, inv_pow']

theorem intern_odd (s : St) (k : Key) (hk : k.isPos = true) : (s.intern k).1 % 2 = 1 := by
  unfold St.intern St.push
  split
  · split
    · split
      · rename_i h1 h2; subst h2; simp [Key.idAt, hk]
      · simp [Key.idAt, hk]
    · simp [Key.idAt, hk]
  · simp [Key.idAt, hk]

/-! ## Inverses -/

theorem invInner_spec {env : Env R} {ρ : Nat → R} {s : St} {q q' : Poly} (h : invInner s q = some q')
    (hm : Models env ρ s.keys) : Poly.den ρ q = (Poly.den ρ q')⁻¹ := by
  unfold invInner at h
  split at h
  · rename_i id hid
    rw [Poly.asAtom?_spec hid, Poly.den_atom]
    split at h
    · rename_i hk; cases h; exact St.keyOf_spec hk hm
    · rename_i hk; cases h; exact St.keyOf_spec hk hm
    · cases h
  · cases h

theorem normInv_general_spec (env : Env R) (s : St) (p : Poly) :
    Res env s (normInv.general s p) (fun ρ => (Poly.den ρ p)⁻¹) := by
  unfold normInv.general
  generalize hu : Poly.unitNorm p = un
  obtain ⟨c, u, q⟩ := un
  have hden : ∀ ρ : Nat → R, PosAtoms ρ → Poly.den ρ p = ratR c * Mono.den ρ u * Poly.den ρ q := by
    intro ρ hρ; have := Poly.den_unitNorm ρ hρ p; rw [hu] at this; exact this
  have hunit : ∀ t ∈ u.pm, t.1 % 2 = 1 := by have := Poly.unitNorm_unit p; rw [hu] at this; exact this
  have hinvu : ∀ ρ : Nat → R, PosAtoms ρ → Mono.den ρ (Mono.inv u) = (Mono.den ρ u)⁻¹ := by
    intro ρ hρ; exact Field.eq_inv_of_mul_eq_one (Mono.den_inv_mul ρ hρ u hunit)
  simp only
  split
  · rename_i q' hinner
    refine ⟨Prefix.refl _, fun ρ hm => ?_⟩
    show Poly.den ρ (Poly.mulMono (Mono.inv u, c⁻¹) q') = (Poly.den ρ p)⁻¹
    rw [Poly.den_mulMono ρ hm.pos, hden ρ hm.pos]
    simp only
    rw [hinvu ρ hm.pos, invInner_spec hinner hm, ratR_inv, Field.inv_mul, Field.inv_mul, Field.inv_inv]
  · obtain ⟨hp, hval⟩ := St.intern_spec env s (if Poly.posB q = true then Key.invPos q else Key.inv q)
    refine ⟨hp, fun ρ hm => ?_⟩
    simp only [Poly.den, sumT_cons, sumT_nil]
    rw [Mono.den_mul ρ hm.pos, Mono.den_atomMono, hval ρ hm, hinvu ρ hm.pos, ← Poly.den, hden ρ hm.pos,
      ratR_inv, Field.inv_mul, Field.inv_mul]
    have : keyVal env ρ (if Poly.posB q = true then Key.invPos q else Key.inv q) = (Poly.den ρ q)⁻¹ := by
      split <;> rfl
    rw [this]
    grind

theorem invAtomPow_spec (env : Env R) (s : St) (id : Nat) (k : Int) :
    Res env s (invAtomPow s id k) (fun ρ => (powA ρ id k)⁻¹) := by
  unfold invAtomPow
  split
  · rename_i hid
    refine ⟨Prefix.refl _, fun ρ hm => ?_⟩
    simp only [Poly.den, sumT_cons, sumT_nil, Mono.den, PMono.den, PPoly.den, powA, ite_eq_left hid,
      ExpField.exp_zero, ratR_one, Field.zpow_neg]
    grind
  · rename_i hid
    have fresh : Res env s (let a := s.intern (.inv (Poly.atom id)); ([(⟨[(a.1, k)], []⟩, 1)], a.2))
        (fun ρ => (powA ρ id k)⁻¹) := by
      obtain ⟨hp, hv⟩ := St.intern_spec env s (.inv (Poly.atom id))
      refine ⟨hp, fun ρ hm => ?_⟩
      have heven : ¬ (s.intern (.inv (Poly.atom id))).1 % 2 = 1 := by rw [intern_parity]; simp [Key.isPos]
      simp only [Poly.den, sumT_cons, sumT_nil, Mono.den, PMono.den, PPoly.den, ExpField.exp_zero, ratR_one]
      unfold powA
      rw [ite_eq_right heven, ite_eq_right hid, hv ρ hm]
      simp only [keyVal, Poly.den_atom]
      rw [inv_pow']; grind
    split
    · rename_i q hk
      split
      · refine ⟨Prefix.refl _, fun ρ hm => ?_⟩
        show Poly.den ρ (Poly.pow q k.toNat) = _
        rw [Poly.den_pow ρ hm.pos]
        dsimp only
        unfold powA
        rw [ite_eq_right hid, St.keyOf_spec hk hm]
        simp only [keyVal]
        rw [inv_pow', Field.inv_inv]
      · exact fresh
    · exact fresh

theorem invPM_spec (env : Env R) (s : St) : ∀ m : PMono,
    Res env s (invPM s m) (fun ρ => (PMono.den ρ m)⁻¹)
  | [] => ⟨Prefix.refl _, fun ρ _ => by simp [invPM, PMono.den, Poly.den_one, Field.inv_one]⟩
  | (id, k) :: m => by
    obtain ⟨hp1, hv1⟩ := invPM_spec env s m
    obtain ⟨hp2, hv2⟩ := invAtomPow_spec env (invPM s m).2 id k
    refine ⟨hp1.trans hp2, fun ρ hm => ?_⟩
    simp only [invPM]
    rw [Poly.den_mul ρ hm.pos, hv2 ρ hm, hv1 ρ (hm.mono hp2)]
    simp only [PMono.den]
    rw [Field.inv_mul]

theorem normInv_spec (env : Env R) (s : St) (p : Poly) :
    Res env s (normInv s p) (fun ρ => (Poly.den ρ p)⁻¹) := by
  unfold normInv
  split
  · exact ⟨Prefix.refl _, fun ρ _ => by simp [Poly.den, Field.inv_zero]⟩
  · rename_i m c
    split
    · rename_i hm
      refine ⟨Prefix.refl _, fun ρ hmod => ?_⟩
      have h1 := Mono.den_inv_mul ρ hmod.pos m (PMono.posB_odd hm)
      have h2 : Mono.den ρ (Mono.inv m) = (Mono.den ρ m)⁻¹ := Field.eq_inv_of_mul_eq_one h1
      simp only [Poly.den, sumT_cons, sumT_nil]
      rw [h2, ratR_inv]
      have : ratR c * Mono.den ρ m + 0 = ratR (R := R) c * Mono.den ρ m := by grind
      rw [this, Field.inv_mul]
      grind
    · obtain ⟨hp, hv⟩ := invPM_spec env s m.pm
      refine ⟨hp, fun ρ hm => ?_⟩
      show Poly.den ρ (Poly.mulMono (⟨[], PPoly.neg m.ex⟩, c⁻¹) (invPM s m.pm).1) = _
      rw [Poly.den_mulMono ρ hm.pos, hv ρ hm]
      simp only [Poly.den, sumT_cons, sumT_nil, Mono.den, PMono.den, PPoly.den_neg, exp_neg, ratR_inv]
      grind
  · exact normInv_general_spec env s _

/-! ## Exponentials -/

theorem toExpo_spec (env : Env R) (s : St) (p : Poly) :
    Prefix s.keys (toExpo s p).2.keys ∧
      ∀ ρ, Models env ρ (toExpo s p).2.keys → PPoly.den ρ (toExpo s p).1 = Poly.den ρ p := by
  induction p generalizing s with
  | nil => exact ⟨Prefix.refl _, fun _ _ => rfl⟩
  | cons t p ih =>
    obtain ⟨m, c⟩ := t
    obtain ⟨hp1, hv1⟩ := ih s
    simp only [toExpo]
    split
    · rename_i hex
      refine ⟨hp1, fun ρ hm => ?_⟩
      simp only [PPoly.den, Poly.den, sumT_cons] at hv1 ⊢
      rw [hv1 ρ hm, Mono.den, List.isEmpty_iff.mp hex]
      simp [PPoly.den, ExpField.exp_zero]; grind
    · obtain ⟨hp2, hv2⟩ := St.intern_spec env (toExpo s p).2 (.expo m.ex)
      refine ⟨hp1.trans hp2, fun ρ hm => ?_⟩
      simp only [PPoly.den, Poly.den, sumT_cons] at hv1 ⊢
      rw [hv1 ρ (hm.mono hp2), PMono.den_mul ρ hm.pos, Mono.den]
      simp only [PMono.den, powA]
      rw [hv2 ρ hm, ite_eq_left (intern_odd _ _ rfl), Field.zpow_one]
      simp only [keyVal]
      grind

theorem ratR_pow (q : Rat) (n : Nat) : ratR (R := R) (q ^ n) = ratR q ^ n := by
  induction n with
  | zero => rw [Rat.pow_zero, ratR_one, Semiring.pow_zero]
  | succ n ih => rw [Rat.pow_succ, ratR_mul, ih, Semiring.pow_succ]

theorem ratR_natPowRat (b : Nat) (k : Int) : ratR (R := R) (natPowRat b k) = ((b : Nat) : R) ^ k := by
  unfold natPowRat
  split
  · rename_i hk
    rw [ratR_pow, ratR_natCast, ← Field.zpow_natCast, Int.toNat_of_nonneg hk]
  · rename_i hk
    rw [ratR_inv, ratR_pow, ratR_natCast, ← Field.zpow_natCast, ← Field.zpow_neg]
    congr 1; omega

theorem logFactor_spec (env : Env R) {s : St} {t : Mono × Rat} {f : Poly × St}
    (h : logFactor s t = some f) :
    Prefix s.keys f.2.keys ∧ ∀ ρ, Models env ρ f.2.keys →
      ExpField.exp (ratR t.2 * Mono.den ρ t.1) = Poly.den ρ f.1 := by
  obtain ⟨m, k⟩ := t
  unfold logFactor at h
  split at h
  · cases h
  · rename_i id hid
    have hmono : m = atomMono id := by
      have := Poly.asAtom?_spec hid
      simp [Poly.atom] at this
      exact this
    subst hmono
    split at h
    · rename_i q hk
      split at h
      · rename_i hc
        obtain ⟨hden, hqpos, _⟩ := hc
        split at h
        · rename_i hk0
          split at h
          · cases h
            refine ⟨Prefix.refl _, fun ρ hm => ?_⟩
            simp only [Mono.den_atomMono]
            rw [St.keyOf_spec hk hm, Poly.den_pow ρ hm.pos, ratR_of_den_one hden]
            have hq := Poly.posB_den ρ hm.pos q hqpos
            have hn : (k.num : R) = ((k.num.toNat : Nat) : R) := by
              rw [← Ring.intCast_natCast, Int.toNat_of_nonneg (Int.le_of_lt hk0)]
            simp only [keyVal]
            rw [hn, exp_natMul, ExpField.exp_log hq]
          · cases h
        · split at h
          · rename_i hneg
            cases h
            obtain ⟨hp, hv⟩ := St.intern_spec env s (.invPos q)
            refine ⟨hp, fun ρ hm => ?_⟩
            simp only [Mono.den_atomMono]
            rw [St.keyOf_spec hk (hm.mono hp), ratR_of_den_one hden]
            have hq := Poly.posB_den ρ hm.pos q hqpos
            simp only [keyVal]
            rw [exp_intMul, ExpField.exp_log hq]
            simp only [Poly.den, sumT_cons, sumT_nil, Mono.den, PMono.den, PPoly.den, powA,
              ite_eq_left (intern_odd s (.invPos q) rfl), hv ρ hm, keyVal, ExpField.exp_zero, ratR_one]
            have hk' : k.num < 0 := by simpa using hneg
            have e : k.num = -((k.num.natAbs : Nat) : Int) := by omega
            rw [e, Field.zpow_neg, inv_zpow']
            grind
          · cases h
      · cases h
    · rename_i y hk
      split at h
      · rename_i hc
        simp only at hc
        cases h
        refine ⟨Prefix.refl _, fun ρ hm => ?_⟩
        simp only [Mono.den_atomMono]
        rw [St.keyOf_spec hk hm, ratR_of_den_one hc.1]
        simp only [keyVal]
        rw [exp_intMul, ExpField.exp_log (hm.pos y hc.2)]
        simp [Poly.den, Mono.den, PMono.den, PPoly.den, powA, hc.2, ExpField.exp_zero, ratR_one]
        grind
      · cases h
    · rename_i n hk
      split at h
      · rename_i hc
        simp only at hc
        cases h
        refine ⟨Prefix.refl _, fun ρ hm => ?_⟩
        simp only [Mono.den_atomMono]
        rw [St.keyOf_spec hk hm, ratR_of_den_one hc.1, Poly.den_const, ratR_natPowRat]
        simp only [keyVal]
        have hpos : (0 : R) < ((n + 2 : Nat) : R) := OrderedRing.pos_natCast_of_pos _ (by omega)
        rw [exp_intMul, ExpField.exp_log hpos]
      · cases h
    · cases h

theorem expTerms_spec (env : Env R) (s : St) : ∀ ts : List (Mono × Rat),
    Prefix s.keys (expTerms s ts).2.2.keys ∧ ∀ ρ, Models env ρ (expTerms s ts).2.2.keys →
      ExpField.exp (sumT (Mono.den ρ) ts) =
        Poly.den ρ (expTerms s ts).1 * ExpField.exp (sumT (Mono.den ρ) (expTerms s ts).2.1)
  | [] => ⟨Prefix.refl _, fun ρ _ => by simp [expTerms, Poly.den_one, ExpField.exp_zero]; grind⟩
  | t :: ts => by
    obtain ⟨m, c⟩ := t
    obtain ⟨hp1, hv1⟩ := expTerms_spec env s ts
    simp only [expTerms]
    split
    · rename_i f hf
      obtain ⟨hp2, hv2⟩ := logFactor_spec env hf
      refine ⟨hp1.trans hp2, fun ρ hm => ?_⟩
      simp only [sumT_cons]
      rw [ExpField.exp_add, hv1 ρ (hm.mono hp2), Poly.den_mul ρ hm.pos, ← hv2 ρ hm]
      grind
    · refine ⟨hp1, fun ρ hm => ?_⟩
      simp only [sumT_cons]
      rw [ExpField.exp_add, hv1 ρ hm, ExpField.exp_add]
      grind

theorem normExp_spec (env : Env R) (s : St) (p : Poly) :
    Res env s (normExp s p) (fun ρ => ExpField.exp (Poly.den ρ p)) := by
  unfold normExp
  simp only
  obtain ⟨hp1, hv1⟩ := expTerms_spec env s p
  obtain ⟨hp2, hv2⟩ := toExpo_spec env (expTerms s p).2.2 (expTerms s p).2.1
  refine ⟨hp1.trans hp2, fun ρ hm => ?_⟩
  rw [Poly.den_mul ρ hm.pos]
  have e1 := hv1 ρ (hm.mono hp2)
  have e2 := hv2 ρ hm
  simp only [Poly.den] at e1 e2 ⊢
  rw [e1]
  simp only [sumT_cons, sumT_nil, Mono.den, PMono.den]
  rw [show PPoly.den ρ (normT cmpPM (toExpo (expTerms s p).2.2 (expTerms s p).2.1).1) =
      PPoly.den ρ (toExpo (expTerms s p).2.2 (expTerms s p).2.1).1 from sumT_normT _ _ _]
  rw [e2, ratR_one]
  grind

theorem splitExpo_spec {env : Env R} {ρ : Nat → R} {s : St} (hm : Models env ρ s.keys) : ∀ m : PMono,
    PMono.den ρ m = PMono.den ρ (splitExpo s m).1 * ExpField.exp (PPoly.den ρ (splitExpo s m).2)
  | [] => by simp [splitExpo, PMono.den, PPoly.den, ExpField.exp_zero]; grind
  | (id, n) :: m => by
    have ih := splitExpo_spec hm m
    simp only [splitExpo]
    split
    · rename_i e hk
      split
      · rename_i hodd
        simp only [PMono.den]
        rw [ih, PPoly.den_add, ExpField.exp_add]
        have : powA ρ id n = ExpField.exp (PPoly.den ρ (scaleT (n : Rat) e)) := by
          unfold powA
          rw [ite_eq_left hodd, St.keyOf_spec hk hm]
          simp only [keyVal]
          unfold PPoly.den
          rw [sumT_scaleT, ratR_intCast, exp_intMul]
        rw [this]; grind
      · simp only [PMono.den]; rw [ih]; grind
    · simp only [PMono.den]; rw [ih]; grind

theorem Poly.den_ofPPolyS {env : Env R} {ρ : Nat → R} {s : St} (hm : Models env ρ s.keys) (p : PPoly) :
    Poly.den ρ (Poly.ofPPolyS s p) = PPoly.den ρ p := by
  unfold Poly.ofPPolyS Poly.den
  rw [sumT_normT]
  induction p with
  | nil => rfl
  | cons t p ih =>
    obtain ⟨m, c⟩ := t
    simp only [List.map_cons, sumT_cons, PPoly.den] at ih ⊢
    rw [ih, Mono.den, ← splitExpo_spec hm m]

/-! ## Logarithms -/

theorem log_prod_factors (fs : List (Nat × Nat)) (h2 : fs.all (fun f => 2 ≤ f.1) = true) :
    ExpField.log ((((fs.map fun f => f.1 ^ f.2).foldr (· * ·) 1 : Nat)) : R) =
      (fs.map fun f => (f.2 : R) * ExpField.log ((f.1 : Nat) : R)).foldr (· + ·) 0 := by
  induction fs with
  | nil => simp [Semiring.natCast_one, log_one]
  | cons f fs ih =>
    simp only [List.all_cons, Bool.and_eq_true, decide_eq_true_eq] at h2
    simp only [List.map_cons, List.foldr_cons]
    rw [Semiring.natCast_mul, log_mul, ih h2.2, Semiring.natCast_pow, log_pow]
    · exact OrderedRing.pos_natCast_of_pos _ (by omega)
    · exact OrderedRing.pos_natCast_of_pos _ (Nat.pow_pos_iff.mpr (Or.inl (by omega)))
    · apply OrderedRing.pos_natCast_of_pos
      exact prod_pos fs h2.2
where
  prod_pos (fs : List (Nat × Nat)) (h : fs.all (fun f => 2 ≤ f.1) = true) :
      0 < (fs.map fun f => f.1 ^ f.2).foldr (· * ·) 1 := by
    induction fs with
    | nil => simp
    | cons f fs ih =>
      simp only [List.all_cons, Bool.and_eq_true, decide_eq_true_eq] at h
      simp only [List.map_cons, List.foldr_cons]
      exact Nat.mul_pos (Nat.pow_pos_iff.mpr (Or.inl (by omega))) (ih h.2)

theorem logFactorsPoly_spec (env : Env R) (s : St) :
    ∀ fs : List (Nat × Nat), fs.all (fun f => 2 ≤ f.1) = true →
      Res env s (logFactorsPoly s fs)
        (fun _ => (fs.map fun f => (f.2 : R) * ExpField.log ((f.1 : Nat) : R)).foldr (· + ·) 0)
  | [], _ => ⟨Prefix.refl _, fun ρ _ => by simp [logFactorsPoly, Poly.den]⟩
  | f :: fs, hfs => by
    simp only [List.all_cons, Bool.and_eq_true, decide_eq_true_eq] at hfs
    obtain ⟨hp1, hv1⟩ := logFactorsPoly_spec env s fs hfs.2
    obtain ⟨hp2, hv2⟩ := St.intern_spec env (logFactorsPoly s fs).2 (.logNat (f.1 - 2))
    refine ⟨hp1.trans hp2, fun ρ hm => ?_⟩
    simp only [logFactorsPoly, List.map_cons, List.foldr_cons]
    rw [Poly.den_add, Poly.den_scale, Poly.den_atom, hv2 ρ hm, hv1 ρ (hm.mono hp2)]
    simp only [keyVal]
    rw [show f.1 - 2 + 2 = f.1 by omega, ratR_natCast]

theorem logNatPoly_spec (env : Env R) (s : St) (n : Nat) (hn : 1 ≤ n) :
    Res env s (logNatPoly s n) (fun _ => ExpField.log ((n : Nat) : R)) := by
  unfold logNatPoly
  split
  · rename_i h1
    have : n = 1 := by omega
    subst this
    exact ⟨Prefix.refl _, fun ρ _ => by simp [Poly.den, Semiring.natCast_one, log_one]⟩
  · rename_i h1
    simp only
    split
    · rename_i hf
      obtain ⟨hall, hprod⟩ := hf
      obtain ⟨hp, hv⟩ := logFactorsPoly_spec env s _ hall
      refine ⟨hp, fun ρ hm => ?_⟩
      rw [hv ρ hm, ← log_prod_factors _ hall, hprod]
    · apply intern_atom
      intro ρ _
      simp only [keyVal]
      rw [show n - 2 + 2 = n by omega]

theorem logRatPoly_spec (env : Env R) (s : St) (c : Rat) (hc : 0 < c) :
    Res env s (logRatPoly s c) (fun _ => ExpField.log (ratR c)) := by
  unfold logRatPoly
  simp only
  have hnum : 0 < c.num := rat_num_pos hc
  obtain ⟨hp1, hv1⟩ := logNatPoly_spec env s c.num.toNat (by omega)
  obtain ⟨hp2, hv2⟩ := logNatPoly_spec env (logNatPoly s c.num.toNat).2 c.den c.den_pos
  refine ⟨hp1.trans hp2, fun ρ hm => ?_⟩
  rw [Poly.den_sub, hv1 ρ (hm.mono hp2), hv2 ρ hm]
  have e : ratR (R := R) c = ((c.num.toNat : Nat) : R) * ((c.den : Nat) : R)⁻¹ := by
    unfold ratR
    rw [Field.div_eq_mul_inv, ← Ring.intCast_natCast c.num.toNat, Int.toNat_of_nonneg (Int.le_of_lt hnum)]
  have h1 : (0 : R) < ((c.num.toNat : Nat) : R) := OrderedRing.pos_natCast_of_pos _ (by omega)
  have h2 : (0 : R) < ((c.den : Nat) : R) := OrderedRing.pos_natCast_of_pos _ c.den_pos
  rw [e, log_mul h1 (Field.IsOrdered.inv_pos_iff.mpr h2), log_inv h2]
  grind

theorem logAtom_spec (env : Env R) (s : St) (id : Nat) (hid : id % 2 = 1) :
    Res env s (logAtom s id) (fun ρ => ExpField.log (ρ id)) := by
  unfold logAtom
  split
  · rename_i e hk
    refine ⟨Prefix.refl _, fun ρ hm => ?_⟩
    show Poly.den ρ (Poly.ofPPolyS s e) = ExpField.log (ρ id)
    rw [Poly.den_ofPPolyS hm, St.keyOf_spec hk hm]
    simp only [keyVal]; rw [ExpField.log_exp]
  · rename_i q hk
    obtain ⟨hp, hv⟩ := St.intern_spec env s (.logPos q)
    refine ⟨hp, fun ρ hm => ?_⟩
    show Poly.den ρ (Poly.neg (Poly.atom (s.intern (.logPos q)).1)) = ExpField.log (ρ id)
    rw [Poly.den_neg, Poly.den_atom, hv ρ hm]
    have hρ := St.keyOf_spec hk (hm.mono hp)
    simp only [keyVal] at hρ ⊢
    have hpos : 0 < ρ id := hm.pos id hid
    rw [hρ] at hpos ⊢
    have hq : 0 < Poly.den ρ q := Field.IsOrdered.pos_of_inv_pos hpos
    rw [log_inv hq]
  · exact intern_atom env s _ _ (fun ρ _ => rfl)

theorem logPM_spec (env : Env R) (s : St) :
    ∀ m : PMono, PMono.posB m = true →
      Res env s (logPM s m) (fun ρ => ExpField.log (PMono.den ρ m))
  | [], _ => ⟨Prefix.refl _, fun ρ _ => by simp [logPM, Poly.den, PMono.den, log_one]⟩
  | (id, e) :: m, h => by
    simp only [PMono.posB, List.all_cons, Bool.and_eq_true, beq_iff_eq] at h
    obtain ⟨hp1, hv1⟩ := logAtom_spec env s id h.1
    obtain ⟨hp2, hv2⟩ := logPM_spec env (logAtom s id).2 m h.2
    refine ⟨hp1.trans hp2, fun ρ hm => ?_⟩
    simp only [logPM]
    rw [Poly.den_add, Poly.den_scale, hv1 ρ (hm.mono hp2), hv2 ρ hm]
    simp only [PMono.den, powA, ite_eq_left h.1]
    have hpos := hm.pos id h.1
    rw [log_mul (zpow_pos' hpos e) (PMono.den_pos ρ hm.pos m (PMono.posB_odd h.2)), log_zpow hpos,
      ratR_intCast]

theorem logRest_spec (env : Env R) (s : St) (q : Poly) :
    Res env s (logRest s q) (fun ρ => ExpField.log (Poly.den ρ q)) := by
  unfold logRest
  split
  · rename_i h; subst h
    refine ⟨Prefix.refl _, fun ρ _ => ?_⟩
    show Poly.den ρ [] = ExpField.log (Poly.den ρ Poly.one)
    rw [Poly.den_one, log_one]; rfl
  · exact intern_atom env s _ _ (fun ρ _ => rfl)

theorem normLog_spec (env : Env R) (s : St) (p : Poly) :
    Res env s (normLog s p) (fun ρ => ExpField.log (Poly.den ρ p)) := by
  unfold normLog
  generalize hu : Poly.unitNorm p = un
  obtain ⟨c, u, q⟩ := un
  have hden : ∀ ρ : Nat → R, PosAtoms ρ → Poly.den ρ p = ratR c * Mono.den ρ u * Poly.den ρ q := by
    intro ρ hρ; have := Poly.den_unitNorm ρ hρ p; rw [hu] at this; exact this
  simp only
  split
  · rename_i hc
    obtain ⟨hcpos, hupos, hq⟩ := hc
    obtain ⟨hp1, hv1⟩ := logRatPoly_spec env s c hcpos
    obtain ⟨hp2, hv2⟩ := logPM_spec env (logRatPoly s c).2 u.pm hupos
    obtain ⟨hp3, hv3⟩ := logRest_spec env (logPM (logRatPoly s c).2 u.pm).2 q
    have hq' : ∀ ρ : Nat → R, PosAtoms ρ → 0 < Poly.den ρ q := by
      intro ρ hρ
      rcases hq with hq | hq
      · rw [hq, Poly.den_one]; exact OrderedRing.zero_lt_one
      · exact Poly.posB_den ρ hρ q hq
    refine ⟨hp1.trans (hp2.trans hp3), fun ρ hm => ?_⟩
    simp only
    rw [Poly.den_add, Poly.den_add, Poly.den_add, hv1 ρ ((hm.mono hp3).mono hp2), hv2 ρ (hm.mono hp3),
      Poly.den_ofPPolyS (hm.mono (hp1.trans (hp2.trans hp3))), hv3 ρ hm, hden ρ hm.pos]
    have hu1 := PMono.den_pos ρ hm.pos u.pm (PMono.posB_odd hupos)
    have hc1 := ratR_pos (R := R) hcpos
    rw [Mono.den, log_mul (OrderedRing.mul_pos hc1 (OrderedRing.mul_pos hu1 (ExpField.exp_pos _)))
      (hq' ρ hm.pos), log_mul hc1 (OrderedRing.mul_pos hu1 (ExpField.exp_pos _)),
      log_mul hu1 (ExpField.exp_pos _), ExpField.log_exp]
    grind
  · exact intern_atom env s _ _ (fun ρ _ => rfl)

/-! ## max and min -/

section FoldOp
variable (op : R → R → R) (comm : ∀ a b, op a b = op b a) (assoc : ∀ a b c, op (op a b) c = op a (op b c))
  (idem : ∀ a, op a a = a)

include assoc in
theorem foldOp_append : ∀ (l₁ l₂ : List R), l₁ ≠ [] → l₂ ≠ [] →
    foldOp op (l₁ ++ l₂) = op (foldOp op l₁) (foldOp op l₂)
  | [], _, h, _ => absurd rfl h
  | [a], l₂, _, h₂ => by
    obtain ⟨b, l, rfl⟩ : ∃ b l, l₂ = b :: l := by cases l₂ with | nil => exact absurd rfl h₂ | cons b l => exact ⟨b, l, rfl⟩
    simp [foldOp]
  | a :: b :: l, l₂, _, h₂ => by
    have ih := foldOp_append (b :: l) l₂ (by simp) h₂
    show op a (foldOp op ((b :: l) ++ l₂)) = op (op a (foldOp op (b :: l))) (foldOp op l₂)
    rw [ih, assoc]

theorem foldOp_cons (a : R) {l : List R} (h : l ≠ []) : foldOp op (a :: l) = op a (foldOp op l) := by
  cases l with
  | nil => exact absurd rfl h
  | cons b l => rfl

include comm assoc in
theorem foldOp_perm {l₁ l₂ : List R} (h : l₁.Perm l₂) : foldOp op l₁ = foldOp op l₂ := by
  induction h with
  | nil => rfl
  | cons a p ih =>
    rename_i l₁ l₂
    by_cases h1 : l₁ = []
    · subst h1; have := List.eq_nil_of_length_eq_zero p.length_eq.symm; subst this; rfl
    · have h2 : l₂ ≠ [] := fun h2 => by subst h2; exact h1 (List.eq_nil_of_length_eq_zero p.length_eq)
      rw [foldOp_cons op a h1, foldOp_cons op a h2, ih]
  | swap a b l =>
    by_cases hl : l = []
    · subst hl; exact comm b a
    · rw [foldOp_cons op b (by simp), foldOp_cons op a hl, foldOp_cons op a (by simp), foldOp_cons op b hl,
        ← assoc, comm b a, assoc]
  | trans _ _ ih1 ih2 => rw [ih1, ih2]

include assoc idem in
theorem foldOp_dedupAdj (f : Poly → R) : ∀ l : List Poly, l ≠ [] →
    foldOp op ((dedupAdj l).map f) = foldOp op (l.map f)
  | [], h => absurd rfl h
  | [a], _ => rfl
  | a :: b :: l, _ => by
    have ih := foldOp_dedupAdj f (b :: l) (by simp)
    simp only [dedupAdj]
    split
    · rename_i hab
      subst hab
      rw [ih]
      cases l with
      | nil => show f a = op (f a) (f a); rw [idem]
      | cons c l =>
        show foldOp op (f a :: (c :: l).map f) = op (f a) (op (f a) (foldOp op ((c :: l).map f)))
        rw [← assoc, idem]; rfl
    · rename_i hab
      have hne : dedupAdj (b :: l) ≠ [] := by
        cases l with
        | nil => simp [dedupAdj]
        | cons c l => simp only [dedupAdj]; split <;> simp_all [dedupAdj_ne_nil]
      show foldOp op (f a :: (dedupAdj (b :: l)).map f) = foldOp op (f a :: f b :: l.map f)
      obtain ⟨d, l', hd⟩ : ∃ d l', (dedupAdj (b :: l)).map f = d :: l' := by
        cases h : (dedupAdj (b :: l)) with
        | nil => exact absurd h hne
        | cons d l' => exact ⟨f d, l'.map f, by simp⟩
      rw [hd]
      show op (f a) (foldOp op (d :: l')) = op (f a) (foldOp op (f b :: l.map f))
      rw [← hd, ih]; rfl
where
  dedupAdj_ne_nil : ∀ l : List Poly, l ≠ [] → dedupAdj l ≠ []
    | [], h => h
    | [_], _ => by simp [dedupAdj]
    | a :: b :: l, _ => by
      simp only [dedupAdj]; split
      · exact dedupAdj_ne_nil (b :: l) (by simp)
      · simp

end FoldOp


/-- `max` or `min`. -/
def mmOp (isMax : Bool) : R → R → R := if isMax then Max.max else Min.min

theorem mmOp_comm (isMax : Bool) (a b : R) : mmOp isMax a b = mmOp isMax b a := by
  cases isMax
  · exact min_comm' a b
  · exact max_comm' a b

theorem mmOp_assoc (isMax : Bool) (a b c : R) : mmOp isMax (mmOp isMax a b) c = mmOp isMax a (mmOp isMax b c) := by
  cases isMax
  · exact min_assoc' a b c
  · exact max_assoc' a b c

theorem mmOp_idem (isMax : Bool) (a : R) : mmOp isMax a a = a := by
  cases isMax
  · exact min_self' a
  · exact max_self' a

theorem flatArgs_spec {env : Env R} {ρ : Nat → R} {s : St} (isMax : Bool) (p : Poly) (hm : Models env ρ s.keys) :
    flatArgs s isMax p ≠ [] ∧ foldOp (mmOp isMax) ((flatArgs s isMax p).map (Poly.den ρ)) = Poly.den ρ p := by
  unfold flatArgs
  split
  · rename_i id hid
    have hp := Poly.asAtom?_spec hid
    split
    · rename_i ps hk
      split
      · exact ⟨by simp, rfl⟩
      · rename_i hne
        refine ⟨fun h => hne (Or.inl (by simp [h])), ?_⟩
        rw [hp, Poly.den_atom, St.keyOf_spec hk hm]; rfl
    · rename_i ps hk
      split
      · exact ⟨by simp, rfl⟩
      · rename_i hne
        refine ⟨fun h => hne (Or.inl (by simp [h])), ?_⟩
        rw [hp, Poly.den_atom, St.keyOf_spec hk hm]; rfl
    · exact ⟨by simp, rfl⟩
  · exact ⟨by simp, rfl⟩

theorem mmAtom_spec (env : Env R) (s : St) (isMax : Bool) (args : List Poly) :
    Res env s (mmAtom s isMax args) (fun ρ => foldOp (mmOp isMax) (args.map (Poly.den ρ))) := by
  unfold mmAtom
  split
  · exact ⟨Prefix.refl _, fun ρ _ => rfl⟩
  · refine intern_atom env s _ _ (fun ρ _ => ?_)
    cases isMax <;> rfl

theorem normMaxMin_spec (env : Env R) (s : St) (isMax : Bool) (a b : Poly) :
    Res env s (normMaxMin s isMax a b) (fun ρ => mmOp isMax (Poly.den ρ a) (Poly.den ρ b)) := by
  unfold normMaxMin
  obtain ⟨hp, hv⟩ := mmAtom_spec env s isMax (dedupAdj ((flatArgs s isMax a ++ flatArgs s isMax b).mergeSort
    fun x y => cmpPoly x y != .gt))
  refine ⟨hp, fun ρ hm => ?_⟩
  rw [hv ρ hm]
  dsimp only
  have hm0 := hm.mono hp
  obtain ⟨ha1, ha2⟩ := flatArgs_spec isMax a hm0
  obtain ⟨hb1, hb2⟩ := flatArgs_spec isMax b hm0
  have hne : (flatArgs s isMax a ++ flatArgs s isMax b).mergeSort (fun x y => cmpPoly x y != .gt) ≠ [] := by
    intro h
    have := (List.mergeSort_perm (flatArgs s isMax a ++ flatArgs s isMax b) (fun x y => cmpPoly x y != .gt)).length_eq
    rw [h] at this
    have h0 : (flatArgs s isMax a).length ≠ 0 := fun h0 => ha1 (List.eq_nil_of_length_eq_zero h0)
    simp only [List.length_nil, List.length_append] at this
    omega
  rw [foldOp_dedupAdj (mmOp isMax) (mmOp_assoc isMax) (mmOp_idem isMax) _ _ hne,
    foldOp_perm (mmOp isMax) (mmOp_comm isMax) (mmOp_assoc isMax) ((List.mergeSort_perm _ _).map _),
    List.map_append, foldOp_append (mmOp isMax) (mmOp_assoc isMax) _ _ (by simpa using ha1) (by simpa using hb1),
    ha2, hb2]

/-! ## ite -/

theorem splitCommon_spec (ρ : Nat → R) (a b : Poly) :
    Poly.den ρ a = Poly.den ρ (splitCommon a b).1 + Poly.den ρ (splitCommon a b).2.1 ∧
      Poly.den ρ b = Poly.den ρ (splitCommon a b).1 + Poly.den ρ (splitCommon a b).2.2 := by
  fun_induction splitCommon a b
  · simp [Poly.den]; grind
  · simp [Poly.den]; grind
  · rename_i ih; obtain ⟨ih1, ih2⟩ := ih
    simp only [Poly.den, sumT_cons] at *; constructor <;> grind
  · rename_i ih; obtain ⟨ih1, ih2⟩ := ih
    simp only [Poly.den, sumT_cons] at *; constructor <;> grind
  · rename_i m c a n d b hmn hcd ih
    obtain ⟨ih1, ih2⟩ := ih
    rw [cmpMono_eq hmn] at *; subst hcd
    simp only [Poly.den, sumT_cons] at *; constructor <;> grind
  · rename_i ih; obtain ⟨ih1, ih2⟩ := ih
    simp only [Poly.den, sumT_cons] at *; constructor <;> grind

theorem PPoly.unitNorm_spec (ρ : Nat → R) (hρ : PosAtoms ρ) (p : PPoly) :
    PPoly.den ρ p = ratR (PPoly.unitNorm p).1 * PMono.den ρ (PPoly.unitNorm p).2.1 *
      PPoly.den ρ (PPoly.unitNorm p).2.2 ∧ ∀ t ∈ (PPoly.unitNorm p).2.1, t.1 % 2 = 1 := by
  unfold PPoly.unitNorm
  split
  · simp [PPoly.den, PMono.den, ratR_one]; grind
  · rename_i m k rest
    split
    · simp [PMono.den, ratR_one]; grind
    · rename_i hk
      refine ⟨?_, PMono.posPart_odd m⟩
      simp only [PPoly.den]
      rw [sumT_mulMT _ _ _ _ (fun n => PMono.den_mul ρ hρ _ n)]
      simp only
      have h1 := PMono.den_inv ρ hρ (PMono.posPart m) (PMono.posPart_odd m)
      have hc : ratR (R := R) k * ratR k⁻¹ = 1 := by rw [← ratR_mul, Rat.mul_inv_cancel k hk, ratR_one]
      grind

theorem guard_even (s : St) (c : Nat) (p : Poly) : ¬ (s.intern (.guard c p)).1 % 2 = 1 := by
  rw [intern_parity]; simp [Key.isPos]

theorem iteUnits_spec (env : Env R) (s : St) (c : Nat) (k : Rat) (u u' : Mono) (h : Poly) :
    Res env s (iteUnits s c k u u' h) (fun ρ =>
      if env.bool c then ratR k * Mono.den ρ u * Poly.den ρ h
      else ratR k * Mono.den ρ ⟨u.pm, u'.ex⟩ * Poly.den ρ h) := by
  unfold iteUnits
  simp only
  generalize hnd : PPoly.unitNorm (PPoly.add u.ex (PPoly.neg u'.ex)) = nd
  obtain ⟨kd, π, dh⟩ := nd
  obtain ⟨hp, hg⟩ := St.intern_spec env s (.guard c (Poly.ofPPoly dh))
  refine ⟨hp, fun ρ hm => ?_⟩
  have hρ := hm.pos
  obtain ⟨hd, _⟩ := PPoly.unitNorm_spec ρ hρ (PPoly.add u.ex (PPoly.neg u'.ex))
  rw [hnd, PPoly.den_add, PPoly.den_neg] at hd
  simp only at hd
  rw [Poly.den_mulMono ρ hρ]
  simp only [Mono.den, PPoly.den_add]
  simp only [PPoly.den, sumT_cons, sumT_nil, PMono.den_mul ρ hρ, PMono.den, powA, ite_eq_right (guard_even s c _),
    hg ρ hm, keyVal, Poly.den_ofPPoly]
  simp only [PPoly.den] at hd
  split
  · rename_i hb
    simp only [Int.toNat_one, Semiring.pow_one]
    have e : sumT (PMono.den ρ) u'.ex + (ratR kd * (PMono.den ρ π * (Poly.den ρ (Poly.ofPPoly dh) * 1)) + 0)
        = sumT (PMono.den ρ) u.ex := by
      rw [Poly.den_ofPPoly]; simp only [PPoly.den]; grind
    rw [Poly.den_ofPPoly] at e
    simp only [PPoly.den] at e
    rw [e]
  · simp only [Int.toNat_one, Semiring.pow_one]
    have e : sumT (PMono.den ρ) u'.ex + (ratR kd * (PMono.den ρ π * ((0 : R) * 1)) + 0) = sumT (PMono.den ρ) u'.ex := by
      grind
    rw [e]

theorem splitContent_spec (ρ : Nat → R) (hρ : PosAtoms ρ) (p : Poly) :
    Poly.den ρ p = Mono.den ρ ⟨(Poly.splitContent p).1, []⟩ * Poly.den ρ (Poly.splitContent p).2 := by
  unfold Poly.splitContent
  dsimp only
  split
  · rename_i h
    have h := Poly.eqB_eq h
    conv => lhs; rw [← h]
    rw [Poly.den_mulMono ρ hρ, ratR_one]
    grind
  · simp [Mono.den, PMono.den, PPoly.den, ExpField.exp_zero]; grind

theorem iteGeneral_spec (env : Env R) (s : St) (c : Nat) (a b : Poly) :
    Res env s (iteGeneral s c a b) (fun ρ => if env.bool c then Poly.den ρ a else Poly.den ρ b) := by
  unfold iteGeneral
  simp only
  obtain ⟨hp, hg⟩ := St.intern_spec env s (.guard c (Poly.splitContent (Poly.unitNorm (Poly.sub a b)).2.2).2)
  refine ⟨hp, fun ρ hm => ?_⟩
  have hd := Poly.den_unitNorm ρ hm.pos (Poly.sub a b)
  rw [Poly.den_sub, splitContent_spec ρ hm.pos (Poly.unitNorm (Poly.sub a b)).2.2] at hd
  rw [Poly.den_add]
  simp only [Poly.den, sumT_cons, sumT_nil, Mono.den_mul ρ hm.pos, Mono.den_atomMono, hg ρ hm, keyVal]
  simp only [Poly.den] at hd
  split
  · grind
  · grind

theorem normIte_spec (env : Env R) (s : St) (c : Nat) (a b : Poly) :
    Res env s (normIte s c a b) (fun ρ => if env.bool c then Poly.den ρ a else Poly.den ρ b) := by
  unfold normIte
  split
  · rename_i h; have h := Poly.eqB_eq h; subst h
    exact ⟨Prefix.refl _, fun ρ _ => by split <;> rfl⟩
  · simp only
    split
    · rename_i hcond
      obtain ⟨_, _, hh, hc, hpm⟩ := hcond
      have hh := Poly.eqB_eq hh
      obtain ⟨hp, hv⟩ := iteUnits_spec env s c (Poly.unitNorm (splitCommon a b).2.1).1
        (Poly.unitNorm (splitCommon a b).2.1).2.1 (Poly.unitNorm (splitCommon a b).2.2).2.1
        (Poly.unitNorm (splitCommon a b).2.1).2.2
      refine ⟨hp, fun ρ hm => ?_⟩
      have hρ := hm.pos
      obtain ⟨hsa, hsb⟩ := splitCommon_spec ρ a b
      have hna := Poly.den_unitNorm ρ hρ (splitCommon a b).2.1
      have hnb := Poly.den_unitNorm ρ hρ (splitCommon a b).2.2
      show Poly.den ρ (Poly.add (splitCommon a b).1 _) = _
      rw [Poly.den_add, hv ρ hm]
      dsimp only
      rw [← hh, ← hc] at hnb
      have hub : Mono.den ρ (Poly.unitNorm (splitCommon a b).2.2).2.1 =
          Mono.den ρ ⟨(Poly.unitNorm (splitCommon a b).2.1).2.1.pm, (Poly.unitNorm (splitCommon a b).2.2).2.1.ex⟩ := by
        simp only [Mono.den, hpm]
      rw [hub] at hnb
      split
      · rw [hsa, hna]
      · rw [hsb, hnb]
    · exact iteGeneral_spec env s c a b


/-! ## Graphs -/

theorem Poly.posLog_pos (ρ : Nat → R) (hρ : PosAtoms ρ) (p : Poly) (h : p.posLog = true) :
    0 < Poly.den ρ p := by
  unfold Poly.posLog at h
  simp only [Bool.and_eq_true, Bool.or_eq_true, decide_eq_true_eq] at h
  obtain ⟨⟨hc, hu⟩, hq⟩ := h
  rw [Poly.den_unitNorm ρ hρ p]
  apply OrderedRing.mul_pos (OrderedRing.mul_pos (ratR_pos hc) (Mono.den_pos ρ hρ _ (PMono.posB_odd hu)))
  rcases hq with hq | hq
  · rw [Poly.eqB_eq hq, Poly.den_one]; exact OrderedRing.zero_lt_one
  · exact Poly.posB_den ρ hρ _ hq

theorem logNodes_spec (env : Env R) (g : RGraph) (nf : Array Poly) (i : Nat) (s0 : St)
    (hnf : ∀ ρ, Models env ρ s0.keys → ∀ j < i, Poly.den ρ (nf.getD j []) = g.val env j) :
    ∀ (fuel a : Nat) (s : St), Prefix s0.keys s.keys →
      Res env s (logNodes g nf i s fuel a) (fun _ => ExpField.log (if a < i then g.val env a else 0)) := by
  have hget : ∀ ρ, Models env ρ s0.keys → ∀ j, Poly.den ρ (getNF nf i j) = if j < i then g.val env j else 0 := by
    intro ρ hm j
    unfold getNF
    split
    · rename_i hj; exact hnf ρ hm j hj
    · rfl
  have base : ∀ (a : Nat) (s : St), Prefix s0.keys s.keys →
      Res env s (normLog s (getNF nf i a)) (fun _ => ExpField.log (if a < i then g.val env a else 0)) := by
    intro a s hs
    obtain ⟨hp, hv⟩ := normLog_spec env s (getNF nf i a)
    refine ⟨hp, fun ρ hm => ?_⟩
    have e := hv ρ hm
    dsimp only at e ⊢
    rw [e, hget ρ ((hm.mono hp).mono hs)]
  intro fuel
  induction fuel with
  | zero => intro a s hs; exact base a s hs
  | succ fuel ih =>
    intro a s hs
    simp only [logNodes]
    split
    · rename_i x y hsplit
      unfold logSplit? at hsplit
      split at hsplit
      · rename_i x' y' hga
        split at hsplit
        · rename_i hc
          cases hsplit
          obtain ⟨hxa, hya, hai, hxp, hyp⟩ := hc
          obtain ⟨hp1, hv1⟩ := ih x s hs
          obtain ⟨hp2, hv2⟩ := ih y (logNodes g nf i s fuel x).2 (hs.trans hp1)
          refine ⟨hp1.trans hp2, fun ρ hm => ?_⟩
          have hm0 : Models env ρ s0.keys := (hm.mono (hp1.trans hp2)).mono hs
          have e1 := hv1 ρ (hm.mono hp2)
          have e2 := hv2 ρ hm
          dsimp only at e1 e2 ⊢
          rw [Poly.den_add, e1, e2]
          have hx := Poly.posLog_pos ρ hm0.pos _ hxp
          have hy := Poly.posLog_pos ρ hm0.pos _ hyp
          rw [hget ρ hm0, ite_eq_left (Nat.lt_trans hxa hai)] at hx
          rw [hget ρ hm0, ite_eq_left (Nat.lt_trans hya hai)] at hy
          rw [ite_eq_left (Nat.lt_trans hxa hai), ite_eq_left (Nat.lt_trans hya hai), ite_eq_left hai,
            RGraph.val_eq env g a, hga]
          simp only [RNode.eval, ite_eq_left hxa, ite_eq_left hya]
          rw [log_mul hx hy]
        · cases hsplit
      · cases hsplit
    · exact base a s hs

theorem normNode_spec (env : Env R) (g : RGraph) (s : St) (nf : Array Poly) (i : Nat) (n : RNode)
    (hnf : ∀ ρ, Models env ρ s.keys → ∀ j < i, Poly.den ρ (nf.getD j []) = g.val env j) :
    Res env s (normNode g s nf i n) (fun _ => n.eval env (fun j => if j < i then g.val env j else 0)) := by
  let vals := g.val env
  have hget : ∀ ρ, Models env ρ s.keys → ∀ j,
      Poly.den ρ (normNode.get nf i j) = if j < i then vals j else 0 := by
    intro ρ hm j
    unfold normNode.get
    split
    · rename_i hj; exact hnf ρ hm j hj
    · rfl
  -- a step from the operands' normal forms
  have lift : ∀ (r : Poly × St) (v : (Nat → R) → R) (w : R), Res env s r v →
      (∀ ρ, Models env ρ s.keys → v ρ = w) → Res env s r (fun _ => w) := by
    intro r v w hr hw
    exact ⟨hr.1, fun ρ hm => by rw [hr.2 ρ hm, hw ρ (hm.mono hr.1)]⟩
  cases n with
  | atom j => exact intern_atom env s _ _ (fun ρ _ => rfl)
  | pos j => exact intern_atom env s _ _ (fun ρ _ => rfl)
  | const q => exact ⟨Prefix.refl _, fun ρ _ => Poly.den_const ρ q⟩
  | add a b =>
    exact ⟨Prefix.refl _, fun ρ hm => by
      show Poly.den ρ (Poly.add _ _) = _
      rw [Poly.den_add, hget ρ hm, hget ρ hm]; rfl⟩
  | neg a =>
    exact ⟨Prefix.refl _, fun ρ hm => by
      show Poly.den ρ (Poly.neg _) = _
      rw [Poly.den_neg, hget ρ hm]; rfl⟩
  | mul a b =>
    exact ⟨Prefix.refl _, fun ρ hm => by
      show Poly.den ρ (Poly.mul _ _) = _
      rw [Poly.den_mul ρ hm.pos, hget ρ hm, hget ρ hm]; rfl⟩
  | inv a => exact lift _ _ _ (normInv_spec env s _) (fun ρ hm => by rw [hget ρ hm]; rfl)
  | exp a => exact lift _ _ _ (normExp_spec env s _) (fun ρ hm => by rw [hget ρ hm]; rfl)
  | log a => exact logNodes_spec env g nf i s hnf 8 a s (Prefix.refl _)
  | max a b => exact lift _ _ _ (normMaxMin_spec env s true _ _) (fun ρ hm => by rw [hget ρ hm, hget ρ hm]; rfl)
  | min a b => exact lift _ _ _ (normMaxMin_spec env s false _ _) (fun ρ hm => by rw [hget ρ hm, hget ρ hm]; rfl)
  | ite c a b => exact lift _ _ _ (normIte_spec env s c _ _) (fun ρ hm => by rw [hget ρ hm, hget ρ hm]; rfl)

theorem normLoop_spec (env : Env R) (g : RGraph) :
    ∀ (nf : Array Poly) (s : St) (i : Nat), nf.size = i → i ≤ g.size →
      (∀ ρ, Models env ρ s.keys → ∀ j < i, Poly.den ρ (nf.getD j []) = g.val env j) →
      (normLoop g nf s i).1.size = g.size ∧
      ∀ ρ, Models env ρ (normLoop g nf s i).2.keys → ∀ j < g.size,
        Poly.den ρ ((normLoop g nf s i).1.getD j []) = g.val env j := by
  intro nf s i
  induction nf, s, i using normLoop.induct g with
  | case1 nf s i hi r ih =>
    intro hsize _ hinv
    rw [normLoop, dite_eq_left hi]
    apply ih (by simp [hsize]) (by omega)
    obtain ⟨hp, hv⟩ := normNode_spec env g s nf i g[i] hinv
    intro ρ hm j hj
    have hm0 := hm.mono hp
    rcases Nat.lt_or_eq_of_le (Nat.le_of_lt_succ hj) with hj | hj
    · have := hinv ρ hm0 j hj
      rw [Array.getD_eq_getD_getElem?] at this ⊢
      rw [Array.getElem?_push, ite_eq_right (by omega)]
      exact this
    · rw [Array.getD_eq_getD_getElem?, Array.getElem?_push, ite_eq_left (by omega)]
      simp only [Option.getD_some]
      rw [hj, hv ρ hm, RGraph.val_eq, Array.getElem?_eq_getElem hi]
  | case2 nf s i hi =>
    intro hsize hle hinv
    rw [normLoop, dite_eq_right hi]
    have : i = g.size := by omega
    subst this
    exact ⟨hsize, hinv⟩

theorem normAll_spec (env : Env R) (g : RGraph) :
    ∀ ρ, Models env ρ (normAll g).2.keys → ∀ j, Poly.den ρ ((normAll g).1.getD j []) = g.val env j := by
  obtain ⟨hsize, hv⟩ := normLoop_spec env g #[] {} 0 rfl (Nat.zero_le _) (fun _ _ j hj => absurd hj (by omega))
  intro ρ hm j
  by_cases hj : j < g.size
  · exact hv ρ hm j hj
  · have h1 : (normAll g).1.getD j [] = [] := by
      unfold normAll
      rw [Array.getD_eq_getD_getElem?, Array.getElem?_eq_none (by omega)]; rfl
    rw [h1, RGraph.val_eq, Array.getElem?_eq_none (by omega)]
    rfl

/-! ## Clearing denominators -/

theorem PMono.den_erase (ρ : Nat → R) (hρ : PosAtoms ρ) (id : Nat) (hid : id % 2 = 1) :
    ∀ m : PMono, PMono.den ρ m = PMono.den ρ (PMono.erase id m) * powA ρ id (PMono.expOf id m)
  | [] => by simp [PMono.den, PMono.erase, PMono.expOf, powA_zero]; grind
  | (j, e) :: m => by
    have ih := PMono.den_erase ρ hρ id hid m
    simp only [PMono.erase, PMono.expOf, List.filter_cons, bne_iff_ne, ne_eq] at ih ⊢
    by_cases h : j = id
    · subst h
      simp only [not_true_eq_false, ite_false, ite_true, PMono.den]
      have := powA_add ρ hρ j e (PMono.expOf j m)
      simp only [addExp, hid, ite_true] at this
      rw [this, ih]
      grind
    · simp only [h, not_false_eq_true, ite_true, ite_false, PMono.den]
      rw [ih]; grind

theorem maxExpOf_ge (id : Nat) (p : Poly) :
    0 ≤ Poly.maxExpOf id p ∧ ∀ t ∈ p, PMono.expOf id t.1.pm ≤ Poly.maxExpOf id p := by
  induction p with
  | nil => simp [Poly.maxExpOf]
  | cons t p ih =>
    simp only [Poly.maxExpOf, List.foldr_cons] at ih ⊢
    refine ⟨by omega, fun u hu => ?_⟩
    simp only [List.mem_cons] at hu
    rcases hu with rfl | hu
    · omega
    · have := ih.2 u hu; omega

theorem clearAtom_spec (ρ : Nat → R) (hρ : PosAtoms ρ) (id : Nat) (hid : id % 2 = 1) (D : Poly)
    (hD : ρ id = (Poly.den ρ D)⁻¹) (hDpos : 0 < Poly.den ρ D) (p : Poly) :
    Poly.den ρ (clearAtom id D p) = Poly.den ρ p * Poly.den ρ D ^ (Poly.maxExpOf id p).toNat := by
  unfold clearAtom
  obtain ⟨hE0, hE⟩ := maxExpOf_ge id p
  generalize Poly.maxExpOf id p = E at hE0 hE ⊢
  have hDne : Poly.den ρ D ≠ 0 := Preorder.ne_of_gt hDpos
  induction p with
  | nil => simp [Poly.den]; grind
  | cons t p ih =>
    obtain ⟨m, c⟩ := t
    simp only [List.foldr_cons]
    rw [Poly.den_add, ih (fun u hu => hE u (by simp [hu])), Poly.den_mulMono ρ hρ, Poly.den_pow ρ hρ]
    have he := hE (m, c) (by simp)
    simp only at he ⊢
    have hm : Mono.den ρ m = Mono.den ρ ⟨PMono.erase id m.pm, m.ex⟩ * powA ρ id (PMono.expOf id m.pm) := by
      simp only [Mono.den]; rw [PMono.den_erase ρ hρ id hid m.pm]; grind
    have hpow : powA ρ id (PMono.expOf id m.pm) * Poly.den ρ D ^ E.toNat =
        Poly.den ρ D ^ (E - PMono.expOf id m.pm).toNat := by
      unfold powA; rw [ite_eq_left hid, hD, inv_zpow', ← Field.zpow_neg, ← Field.zpow_natCast,
        ← Field.zpow_natCast, ← Field.zpow_add hDne]
      congr 1; omega
    simp only [Poly.den, sumT_cons] at hpow ⊢
    rw [hm, ← hpow]
    grind

theorem clearDenoms_spec {env : Env R} {ρ : Nat → R} {s : St} (hm : Models env ρ s.keys) (budget : Nat) :
    ∀ (fuel : Nat) (p : Poly), clearDenoms s budget fuel p = .zero → Poly.den ρ p = 0
  | 0, p, h => by
    unfold clearDenoms at h
    split at h
    · rename_i he; rw [List.isEmpty_iff.mp he]; rfl
    · cases h
  | fuel + 1, p, h => by
    unfold clearDenoms at h
    split at h
    · rename_i he; rw [List.isEmpty_iff.mp he]; rfl
    · split at h
      · cases h
      · rename_i id _
        split at h
        · rename_i D hk
          dsimp only at h
          split at h
          · rename_i hc
            have ih := clearDenoms_spec hm budget fuel _ h
            have hDpos := Poly.posB_den ρ hm.pos D hc.2.1
            have hD : ρ id = (Poly.den ρ D)⁻¹ := St.keyOf_spec hk hm
            rw [clearAtom_spec ρ hm.pos id hc.1 D hD hDpos] at ih
            rcases Field.of_mul_eq_zero ih with h1 | h1
            · exact h1
            · exact absurd (Field.of_pow_eq_zero _ _ h1) (Preorder.ne_of_gt hDpos)
          · cases h
        · cases h

/-! ## The checker -/

theorem verdictOf_spec {env : Env R} {ρ : Nat → R} {nf : Array Poly} {s : St} {budget a b : Nat}
    (hm : Models env ρ s.keys) (h : verdictOf nf s budget a b = .equal) :
    Poly.den ρ (nf.getD a []) = Poly.den ρ (nf.getD b []) := by
  unfold verdictOf at h
  dsimp only at h
  split at h
  · rename_i he; rw [Poly.eqB_eq he]
  · split at h
    · rename_i hz
      have := clearDenoms_spec hm budget 16 _ hz
      rw [Poly.den_sub] at this
      grind
    · split at h <;> cases h
    · cases h

end

/-- **Soundness**: `checkEq` says `equal` only for nodes with equal values in every `ExpField`
(the reals among them) and every environment. -/
theorem checkEq_sound (g : RGraph) (a b budget : Nat) (h : checkEq g a b budget = .equal) :
    ∀ {R : Type u} [ExpField R] (env : Env R), g.val env a = g.val env b := by
  intro R _ env
  unfold checkEq at h
  dsimp only at h
  split at h
  · rename_i hok
    obtain ⟨ρ, hm⟩ := exists_models env _ hok
    rw [← normAll_spec env g ρ hm a, ← normAll_spec env g ρ hm b]
    exact verdictOf_spec hm h
  · cases h

theorem checkPairs_size (g : RGraph) (pairs : Array (Nat × Nat)) (budget : Nat) :
    (checkPairs g pairs budget).size = pairs.size := by
  unfold checkPairs; dsimp only; split <;> simp

/-- `checkPairs` is `checkEq` on each pair. -/
theorem checkPairs_sound (g : RGraph) (pairs : Array (Nat × Nat)) (budget : Nat) (k : Nat)
    (hk : k < pairs.size)
    (h : (checkPairs g pairs budget)[k]'(by rw [checkPairs_size]; exact hk) = .equal) :
    ∀ {R : Type u} [ExpField R] (env : Env R), g.val env pairs[k].1 = g.val env pairs[k].2 := by
  intro R _ env
  unfold checkPairs at h
  dsimp only at h
  split at h
  · rename_i hok
    obtain ⟨ρ, hm⟩ := exists_models env _ hok
    rw [← normAll_spec env g ρ hm, ← normAll_spec env g ρ hm]
    simp only [Array.getElem_map] at h
    exact verdictOf_spec hm h
  · simp at h

section
variable {R : Type u} [ExpField R]

theorem RExpr.toNodes_spec (env : Env R) :
    ∀ (e : RExpr) (g : RGraph),
      (∀ j (hj : j < g.size), ∃ h : j < (e.toNodes g).1.size, (e.toNodes g).1[j] = g[j]'hj) ∧
      (e.toNodes g).2 < (e.toNodes g).1.size ∧
      (e.toNodes g).1.val env (e.toNodes g).2 = e.denote env := by
  have push_pre : ∀ (g : RGraph) (n : RNode), ∀ j (hj : j < g.size), ∃ h : j < (g.push n).size,
      (g.push n)[j] = g[j]'hj :=
    fun g n j hj => ⟨by simp; omega, by simp [Array.getElem_push, hj]⟩
  have trans : ∀ {g₁ g₂ g₃ : RGraph}, (∀ j (hj : j < g₁.size), ∃ h : j < g₂.size, g₂[j] = g₁[j]'hj) →
      (∀ j (hj : j < g₂.size), ∃ h : j < g₃.size, g₃[j] = g₂[j]'hj) →
      ∀ j (hj : j < g₁.size), ∃ h : j < g₃.size, g₃[j] = g₁[j]'hj := by
    intro g₁ g₂ g₃ h1 h2 j hj
    obtain ⟨hj2, e2⟩ := h1 j hj
    obtain ⟨hj3, e3⟩ := h2 j hj2
    exact ⟨hj3, e3.trans e2⟩
  have valpre : ∀ {g g' : RGraph}, (∀ j (hj : j < g.size), ∃ h : j < g'.size, g'[j] = g[j]'hj) →
      ∀ j < g.size, g'.val env j = g.val env j := by
    intro g g' h j hj
    apply RGraph.val_prefix env _ j hj
    intro i hi
    obtain ⟨hi', e⟩ := h i hi
    rw [Array.getElem?_eq_getElem hi', Array.getElem?_eq_getElem hi, e]
  have top : ∀ (g : RGraph) (n : RNode), RGraph.val env (g.push n) g.size =
      n.eval env (fun j => if j < g.size then RGraph.val env (g.push n) j else 0) := by
    intro g n
    rw [RGraph.val_eq]; simp
  intro e
  induction e with
  | atom i => intro g; exact ⟨push_pre g _, by simp [RExpr.toNodes], by simp only [RExpr.toNodes, top, RNode.eval, RExpr.denote]⟩
  | pos i => intro g; exact ⟨push_pre g _, by simp [RExpr.toNodes], by simp only [RExpr.toNodes, top, RNode.eval, RExpr.denote]⟩
  | const q => intro g; exact ⟨push_pre g _, by simp [RExpr.toNodes], by simp only [RExpr.toNodes, top, RNode.eval, RExpr.denote]⟩
  | neg a iha | inv a iha | exp a iha | log a iha =>
    intro g
    obtain ⟨p1, r1, v1⟩ := iha g
    refine ⟨trans p1 (push_pre _ _), by simp [RExpr.toNodes], ?_⟩
    simp only [RExpr.toNodes, top, RNode.eval, RExpr.denote, ite_eq_left r1]
    rw [valpre (push_pre _ _) _ r1, v1]
  | add a b iha ihb | mul a b iha ihb | max a b iha ihb | min a b iha ihb | ite c a b iha ihb =>
    intro g
    obtain ⟨p1, r1, v1⟩ := iha g
    obtain ⟨p2, r2, v2⟩ := ihb (a.toNodes g).1
    have r1' : (a.toNodes g).2 < (b.toNodes (a.toNodes g).1).1.size := by
      obtain ⟨h, _⟩ := p2 _ r1; exact h
    refine ⟨trans (trans p1 p2) (push_pre _ _), by simp [RExpr.toNodes], ?_⟩
    simp only [RExpr.toNodes, top, RNode.eval, RExpr.denote, ite_eq_left r1', ite_eq_left r2]
    rw [valpre (push_pre _ _) _ r1', valpre (push_pre _ _) _ r2, valpre p2 _ r1, v1, v2]

end

/-- **Soundness** for expressions. -/
theorem RExpr.check_sound (e₁ e₂ : RExpr) (h : e₁.check e₂ = true) :
    ∀ {R : Type u} [ExpField R] (env : Env R), e₁.denote env = e₂.denote env := by
  intro R _ env
  unfold RExpr.check RExpr.checkEq at h
  have h' := checkEq_sound _ _ _ _ (by simpa using h) env
  obtain ⟨_, r1, v1⟩ := RExpr.toNodes_spec env e₁ #[]
  obtain ⟨p2, _, v2⟩ := RExpr.toNodes_spec env e₂ (e₁.toNodes #[]).1
  rw [← v1, ← v2]
  rw [← RGraph.val_prefix env (fun i hi => by
    obtain ⟨hi', e⟩ := p2 i hi
    rw [Array.getElem?_eq_getElem hi', Array.getElem?_eq_getElem hi, e]) _ r1]
  exact h'

end KV.Val
