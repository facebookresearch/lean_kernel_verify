/-
Copyright (c) Meta Platforms, Inc. and affiliates.

This source code is licensed under the MIT license found in the
LICENSE file in the root directory of this source tree.
-/

/-!
Sets and multisets of integers as half-open intervals `[lo, hi)` (`Iv`), for P0-3
(KV/Spec/Coverage.lean) on outputs of billions of elements. A list of intervals stands for the
list of their integers in order (`ivsPts`), so for a multiset: the count of `x` is the number of
intervals that hold it. A canonical list (`Canon`: sorted, each interval nonempty and apart from
the next) stands for a set, and it is the only canonical list of that set (`canon_unique`).

* `exactlyOnce ws I` decides whether the intervals `ws` hold every integer of the canonical list
  `I` once and no other integer (`exactlyOnce_iff`): sorted by lower end (`sortIvs`), they must
  merge, where neighbours touch, into `I`, with no two of them overlapping (`mergesTo`, one pass:
  the sweep `mergeAux`, `merge_eq_some_iff`). The cost is a sort of the intervals, not a step per
  integer.
* `canonize` makes any intervals canonical, keeping their integers (`canonize_spec`).
* `ivProd` lists the sums `c₁ * s₁ + c₂ * s₂ + ...` of one coordinate per dim, in the order
  of `sumsOf` (the first dim's coordinate varying slowest), as intervals, from runs of
  coordinates per dim (`pts_ivProd`): one interval per run of the outermost dim when the dims
  inside it fill their strides.
* `runIvs` makes intervals of an arithmetic run of integers (`perm_runIvs`: the same multiset),
  `toRuns` of any list of integers (`pts_toRuns`: the same list).
-/

namespace KV

/-- The half-open interval `[v.1, v.2)` of integers (empty if `v.2 ≤ v.1`). -/
abbrev Iv := Int × Int

/-- The integers of `v`, ascending. -/
def Iv.pts (v : Iv) : List Int := (List.range (v.2 - v.1).toNat).map fun (j : Nat) => v.1 + (j : Int)

/-- The integers of the intervals `vs`, in order. -/
def ivsPts (vs : List Iv) : List Int := vs.flatMap Iv.pts

namespace Iv

theorem mem_pts {v : Iv} {x : Int} : x ∈ v.pts ↔ v.1 ≤ x ∧ x < v.2 := by
  simp only [pts, List.mem_map, List.mem_range]
  constructor
  · rintro ⟨j, hj, rfl⟩; omega
  · intro ⟨h1, h2⟩; exact ⟨(x - v.1).toNat, by omega, by omega⟩

theorem pts_nil {v : Iv} (h : v.2 ≤ v.1) : v.pts = [] := by
  simp only [pts, List.map_eq_nil_iff, List.range_eq_nil]; omega

theorem pts_split {a b c : Int} (h1 : a ≤ b) (h2 : b ≤ c) :
    Iv.pts (a, c) = Iv.pts (a, b) ++ Iv.pts (b, c) := by
  have e : (c - a).toNat = (b - a).toNat + (c - b).toNat := by omega
  simp only [pts, e, List.range_add, List.map_append, List.map_map]
  congr 1
  apply List.map_congr_left; intro j _
  simp only [Function.comp_def]; push_cast; omega

theorem pts_shift (a b k : Int) : Iv.pts (a + k, b + k) = (Iv.pts (a, b)).map (· + k) := by
  simp only [pts, List.map_map]
  have e : (b + k - (a + k)).toNat = (b - a).toNat := by omega
  rw [e]; apply List.map_congr_left; intro j _
  simp only [Function.comp_def]; omega

theorem pts_unit (x : Int) : Iv.pts (x, x + 1) = [x] := by
  have e : (x + 1 - x).toNat = 1 := by omega
  simp [pts, e]

theorem pairwise_pts (v : Iv) : v.pts.Pairwise (· < ·) := by
  simp only [pts, List.pairwise_map]
  exact List.pairwise_lt_range.imp fun h => by omega

end Iv

@[simp] theorem ivsPts_nil : ivsPts [] = [] := rfl

@[simp] theorem ivsPts_cons (v : Iv) (vs : List Iv) : ivsPts (v :: vs) = v.pts ++ ivsPts vs := rfl

@[simp] theorem ivsPts_append (us vs : List Iv) : ivsPts (us ++ vs) = ivsPts us ++ ivsPts vs := by
  simp [ivsPts, List.flatMap_append]

theorem mem_ivsPts {x : Int} {vs : List Iv} : x ∈ ivsPts vs ↔ ∃ v ∈ vs, v.1 ≤ x ∧ x < v.2 := by
  simp [ivsPts, List.mem_flatMap, Iv.mem_pts]

/-! ## Canonical lists -/

/-- Nonempty intervals, each apart from the later ones (sorted, with a gap between
neighbours): a set of integers, which determines the list (`canon_unique`). -/
def Canon (vs : List Iv) : Prop := (∀ v ∈ vs, v.1 < v.2) ∧ vs.Pairwise (fun v w => v.2 < w.1)

theorem Canon.nil : Canon [] := ⟨by simp, List.Pairwise.nil⟩

theorem Canon.tail {v : Iv} {vs : List Iv} (h : Canon (v :: vs)) : Canon vs :=
  ⟨fun w hw => h.1 w (List.mem_cons_of_mem _ hw), (List.pairwise_cons.mp h.2).2⟩

/-- In a canonical list, the integers after the first interval lie above its end. -/
theorem Canon.lt_of_mem {v : Iv} {vs : List Iv} (h : Canon (v :: vs)) {x : Int} (hx : x ∈ ivsPts vs) :
    v.2 < x := by
  obtain ⟨w, hw, h1, _⟩ := mem_ivsPts.mp hx
  have := (List.pairwise_cons.mp h.2).1 w hw
  omega

theorem Canon.pairwise_lt {vs : List Iv} (h : Canon vs) : (ivsPts vs).Pairwise (· < ·) := by
  induction vs with
  | nil => simp
  | cons v vs ih =>
    rw [ivsPts_cons, List.pairwise_append]
    refine ⟨Iv.pairwise_pts v, ih h.tail, fun a ha b hb => ?_⟩
    have := Iv.mem_pts.mp ha
    have := h.lt_of_mem hb
    omega

theorem Canon.nodup {vs : List Iv} (h : Canon vs) : (ivsPts vs).Nodup :=
  h.pairwise_lt.imp fun h => Int.ne_of_lt h

theorem Canon.count {vs : List Iv} (h : Canon vs) (x : Int) :
    (ivsPts vs).count x = if x ∈ ivsPts vs then 1 else 0 :=
  List.Nodup.count h.nodup

/-- Two canonical lists that hold the same integers are equal. -/
theorem canon_unique : ∀ {as bs : List Iv}, Canon as → Canon bs →
    (∀ x, x ∈ ivsPts as ↔ x ∈ ivsPts bs) → as = bs
  | [], [], _, _, _ => rfl
  | [], w :: _, _, hb, he => by
    have := (he w.1).mpr (by
      rw [ivsPts_cons, List.mem_append]; exact Or.inl (Iv.mem_pts.mpr ⟨Int.le_refl _, hb.1 w (by simp)⟩))
    simp at this
  | v :: _, [], ha, _, he => by
    have := (he v.1).mp (by
      rw [ivsPts_cons, List.mem_append]; exact Or.inl (Iv.mem_pts.mpr ⟨Int.le_refl _, ha.1 v (by simp)⟩))
    simp at this
  | v :: as, w :: bs, ha, hb, he => by
    have hv := ha.1 v (by simp)
    have hw := hb.1 w (by simp)
    -- the least integer of each list is its first interval's lower end
    have least (u : Iv) (us : List Iv) (hu : Canon (u :: us)) (x : Int) (hx : x ∈ ivsPts (u :: us)) :
        u.1 ≤ x := by
      rw [ivsPts_cons, List.mem_append] at hx
      rcases hx with hx | hx
      · exact (Iv.mem_pts.mp hx).1
      · have := hu.lt_of_mem hx; have := hu.1 u (by simp); omega
    have h1 : v.1 = w.1 := by
      have a := least w bs hb v.1 ((he v.1).mp (by simp [Iv.mem_pts]; omega))
      have b := least v as ha w.1 ((he w.1).mpr (by simp [Iv.mem_pts]; omega))
      omega
    -- the first interval's end is the least integer above it the list does not hold
    have h2 : v.2 = w.2 := by
      have gap (u : Iv) (us : List Iv) (hu : Canon (u :: us)) : u.2 ∉ ivsPts (u :: us) := by
        rw [ivsPts_cons, List.mem_append, not_or]
        exact ⟨fun h => by have := Iv.mem_pts.mp h; omega, fun h => by have := hu.lt_of_mem h; omega⟩
      rcases Int.lt_trichotomy v.2 w.2 with h | h | h
      · exact absurd ((he v.2).mpr (by simp [Iv.mem_pts]; omega)) (gap v as ha)
      · exact h
      · exact absurd ((he w.2).mp (by simp [Iv.mem_pts]; omega)) (gap w bs hb)
    have hvw : v = w := Prod.ext h1 h2
    subst hvw
    congr 1
    apply canon_unique ha.tail hb.tail
    intro x
    have := he x
    simp only [ivsPts_cons, List.mem_append] at this
    constructor
    · intro hx
      have hx' := ha.lt_of_mem hx
      rcases this.mp (Or.inr hx) with h | h
      · have := Iv.mem_pts.mp h; omega
      · exact h
    · intro hx
      have hx' := hb.lt_of_mem hx
      rcases this.mpr (Or.inr hx) with h | h
      · have := Iv.mem_pts.mp h; omega
      · exact h

/-! ## Merging sorted intervals that hold each integer once -/

/-- Intervals sorted by their lower ends. -/
def Sorted (vs : List Iv) : Prop := vs.Pairwise fun v w => v.1 ≤ w.1

/-- `done`, then `cur` grown by the intervals `ws` (sorted by lower end; empty ones skipped)
that touch it, a new interval at each gap: the canonical list of the integers of
`done ++ cur ++ ws` (`mergeAux_some`), or `none` at the first two intervals that overlap
(`mergeAux_none`: an integer held twice). -/
def mergeAux : List Iv → Option Iv → List Iv → Option (List Iv)
  | [], none, done => some done
  | [], some c, done => some (done ++ [c])
  | w :: ws, cur, done =>
    if w.2 ≤ w.1 then mergeAux ws cur done
    else match cur with
      | none => mergeAux ws (some w) done
      | some c =>
        if w.1 < c.2 then none
        else if w.1 = c.2 then mergeAux ws (some (c.1, w.2)) done
        else mergeAux ws (some w) (done ++ [c])

/-- The integers of an optional interval. -/
def optPts : Option Iv → List Int
  | none => []
  | some c => c.pts

theorem mergeAux_none : ∀ (ws : List Iv) (cur : Option Iv) (done : List Iv),
    Sorted ws → (∀ c ∈ cur, ∀ w ∈ ws, c.1 ≤ w.1) → mergeAux ws cur done = none →
    ∃ x, 2 ≤ (ivsPts done ++ optPts cur ++ ivsPts ws).count x
  | [], none, done, _, _, h => by simp [mergeAux] at h
  | [], some c, done, _, _, h => by simp [mergeAux] at h
  | w :: ws, cur, done, hs, hc, h => by
    have hs' : Sorted ws := (List.pairwise_cons.mp hs).2
    have hw : ∀ w' ∈ ws, w.1 ≤ w'.1 := (List.pairwise_cons.mp hs).1
    unfold mergeAux at h
    split at h
    · rename_i hemp
      obtain ⟨x, hx⟩ := mergeAux_none ws cur done hs'
        (fun c hc' w' hw' => hc c hc' w' (List.mem_cons_of_mem _ hw')) h
      exact ⟨x, by simpa [Iv.pts_nil hemp] using hx⟩
    · rename_i hne
      split at h
      · obtain ⟨x, hx⟩ := mergeAux_none ws (some w) done hs' (fun c hc' w' hw' => by
          simp at hc'; subst hc'; exact hw w' hw') h
        exact ⟨x, by simpa [optPts] using hx⟩
      · rename_i c
        have hcw : c.1 ≤ w.1 := hc c rfl w (by simp)
        split at h
        · -- `w.1` lies in `c` and in `w`
          rename_i hlt
          refine ⟨w.1, ?_⟩
          have h1 : w.1 ∈ c.pts := Iv.mem_pts.mpr ⟨hcw, hlt⟩
          have h2 : w.1 ∈ w.pts := Iv.mem_pts.mpr ⟨Int.le_refl _, by omega⟩
          simp only [optPts, ivsPts_cons, List.count_append]
          have := List.count_pos_iff.mpr h1
          have := List.count_pos_iff.mpr h2
          omega
        · split at h
          · rename_i hlt heq
            obtain ⟨x, hx⟩ := mergeAux_none ws (some (c.1, w.2)) done hs' (fun c' hc' w' hw' => by
              simp at hc'; subst hc'; have := hw w' hw'; simp; omega) h
            refine ⟨x, ?_⟩
            have e : Iv.pts (c.1, w.2) = c.pts ++ w.pts := by
              have := Iv.pts_split (a := c.1) (b := c.2) (c := w.2) (by omega) (by omega)
              rw [this]; congr 1; rw [← heq]
            simpa [optPts, e, List.append_assoc] using hx
          · obtain ⟨x, hx⟩ := mergeAux_none ws (some w) (done ++ [c]) hs' (fun c' hc' w' hw' => by
              simp at hc'; subst hc'; exact hw w' hw') h
            exact ⟨x, by simpa [optPts, List.append_assoc] using hx⟩

theorem mergeAux_some : ∀ (ws : List Iv) (cur : Option Iv) (done : List Iv) (M : List Iv),
    Sorted ws → Canon (done ++ cur.toList) → (cur = none → done = []) →
    mergeAux ws cur done = some M → Canon M ∧ ivsPts M = ivsPts done ++ optPts cur ++ ivsPts ws
  | [], none, done, M, _, hd, _, h => by
    simp [mergeAux] at h; subst h; simpa [optPts] using hd
  | [], some c, done, M, _, hd, _, h => by
    simp [mergeAux] at h; subst h; simpa [optPts] using hd
  | w :: ws, cur, done, M, hs, hd, hn, h => by
    have hs' : Sorted ws := (List.pairwise_cons.mp hs).2
    unfold mergeAux at h
    split at h
    · rename_i hemp
      have := mergeAux_some ws cur done M hs' hd hn h
      simpa [Iv.pts_nil hemp] using this
    · rename_i hne
      have hne : w.1 < w.2 := by omega
      split at h
      · rename_i hcur
        have hdn := hn rfl; subst hdn
        have := mergeAux_some ws (some w) [] M hs' ⟨by simpa using hne, by simp⟩ (by simp) h
        simpa [optPts] using this
      · rename_i c
        split at h
        · simp at h
        · rename_i hge
          -- `c` ends the canonical prefix
          have hc : c.1 < c.2 := hd.1 c (by simp)
          have hpre : ∀ a ∈ done, a.2 < c.1 := by
            have := hd.2
            simp only [Option.toList_some, List.pairwise_append] at this
            exact fun a ha => this.2.2 a ha c (by simp)
          split at h
          · rename_i heq
            have hd' : Canon (done ++ (some (c.1, w.2)).toList) := by
              refine ⟨?_, ?_⟩
              · intro v hv
                simp only [Option.toList_some, List.mem_append, List.mem_singleton] at hv
                rcases hv with hv | hv
                · exact hd.1 v (by simp [hv])
                · subst hv; simp; omega
              · simp only [Option.toList_some, List.pairwise_append]
                have := hd.2
                simp only [Option.toList_some, List.pairwise_append] at this
                exact ⟨this.1, by simp, fun a ha b hb => by simp at hb; subst hb; exact hpre a ha⟩
            have := mergeAux_some ws (some (c.1, w.2)) done M hs' hd' (by simp) h
            refine ⟨this.1, ?_⟩
            rw [this.2]
            have e : Iv.pts (c.1, w.2) = c.pts ++ w.pts := by
              have := Iv.pts_split (a := c.1) (b := c.2) (c := w.2) (by omega) (by omega)
              rw [this]; congr 1; rw [← heq]
            simp [optPts, e, List.append_assoc]
          · rename_i hne'
            have hgap : c.2 < w.1 := by omega
            have hd' : Canon ((done ++ [c]) ++ (some w).toList) := by
              refine ⟨?_, ?_⟩
              · intro v hv
                simp only [Option.toList_some, List.mem_append, List.mem_singleton] at hv
                rcases hv with (hv | hv) | hv
                · exact hd.1 v (by simp [hv])
                · subst hv; exact hc
                · subst hv; exact hne
              · simp only [Option.toList_some, List.pairwise_append]
                have := hd.2
                simp only [Option.toList_some, List.pairwise_append] at this
                refine ⟨⟨this.1, by simp, this.2.2⟩, by simp, fun a ha b hb => ?_⟩
                simp at hb; subst hb
                simp only [List.mem_append, List.mem_singleton] at ha
                rcases ha with ha | ha
                · have := hpre a ha; omega
                · subst ha; exact hgap
            have := mergeAux_some ws (some w) (done ++ [c]) M hs' hd' (by simp) h
            refine ⟨this.1, ?_⟩
            rw [this.2]
            simp [optPts, List.append_assoc]

/-- `merge ws` (sorted by lower end) is `some I`, with `I` canonical, iff the intervals `ws`
hold every integer of `I` once and no other integer. -/
theorem merge_eq_some_iff (ws I : List Iv) (hs : Sorted ws) (hI : Canon I) :
    mergeAux ws none [] = some I ↔ ∀ x, (ivsPts ws).count x = if x ∈ ivsPts I then 1 else 0 := by
  constructor
  · intro h x
    have := (mergeAux_some ws none [] I hs (by simpa using Canon.nil) (fun _ => rfl) h).2
    simp only [ivsPts_nil, optPts, List.nil_append] at this
    rw [← this]; exact hI.count x
  · intro hc
    cases h : mergeAux ws none [] with
    | none =>
      obtain ⟨x, hx⟩ := mergeAux_none ws none [] hs (by simp) h
      simp only [ivsPts_nil, optPts, List.nil_append] at hx
      have := hc x
      split at this <;> omega
    | some M =>
      have hM := mergeAux_some ws none [] M hs (by simpa using Canon.nil) (fun _ => rfl) h
      simp only [ivsPts_nil, optPts, List.nil_append] at hM
      congr 1
      apply canon_unique hM.1 hI
      intro x
      rw [hM.2, ← List.count_pos_iff (α := Int)]
      have := hc x
      constructor
      · intro hp; split at this <;> first | assumption | omega
      · intro hm; simp [hm] at this; omega

/-! ## Canonical form of any intervals -/

/-- `done`, then `cur` grown by the intervals `ws` (sorted by lower end; empty ones skipped)
that overlap or touch it, a new interval at each gap: the canonical list of the integers of
`done ++ cur ++ ws` (`unionAux_canon`, `mem_unionAux`). -/
def unionAux : List Iv → Option Iv → List Iv → List Iv
  | [], none, done => done
  | [], some c, done => done ++ [c]
  | w :: ws, cur, done =>
    if w.2 ≤ w.1 then unionAux ws cur done
    else match cur with
      | none => unionAux ws (some w) done
      | some c =>
        if w.1 ≤ c.2 then unionAux ws (some (c.1, max c.2 w.2)) done
        else unionAux ws (some w) (done ++ [c])

theorem mem_pts_join {c w : Iv} (h1 : c.1 ≤ w.1) (h2 : w.1 ≤ c.2) (x : Int) :
    x ∈ Iv.pts (c.1, max c.2 w.2) ↔ x ∈ c.pts ∨ x ∈ w.pts := by
  rcases Int.le_total c.2 w.2 with hm | hm
  · rw [Int.max_eq_right hm]; simp only [Iv.mem_pts]; constructor <;> intro h <;> omega
  · rw [Int.max_eq_left hm]; simp only [Iv.mem_pts]; constructor <;> intro h <;> omega

theorem unionAux_spec : ∀ (ws : List Iv) (cur : Option Iv) (done : List Iv),
    Sorted ws → Canon (done ++ cur.toList) → (cur = none → done = []) →
    (∀ c ∈ cur, ∀ w ∈ ws, c.1 ≤ w.1) →
    Canon (unionAux ws cur done) ∧
      ∀ x, x ∈ ivsPts (unionAux ws cur done) ↔ x ∈ ivsPts done ∨ x ∈ optPts cur ∨ x ∈ ivsPts ws
  | [], none, done, _, hd, _, _ => by simpa [unionAux, optPts] using hd
  | [], some c, done, _, hd, _, _ => by
    refine ⟨by simpa [unionAux] using hd, fun x => ?_⟩
    simp [unionAux, optPts]
  | w :: ws, cur, done, hs, hd, hn, hc => by
    have hs' : Sorted ws := (List.pairwise_cons.mp hs).2
    have hw : ∀ w' ∈ ws, w.1 ≤ w'.1 := (List.pairwise_cons.mp hs).1
    unfold unionAux
    split
    · rename_i hemp
      have := unionAux_spec ws cur done hs' hd hn (fun c hc' w' hw' => hc c hc' w' (List.mem_cons_of_mem _ hw'))
      refine ⟨this.1, fun x => ?_⟩
      rw [this.2 x]; simp [Iv.pts_nil hemp]
    · rename_i hne
      have hne : w.1 < w.2 := by omega
      split
      · have hdn := hn rfl; subst hdn
        have := unionAux_spec ws (some w) [] hs' ⟨by simpa using hne, by simp⟩ (by simp)
          (fun c hc' w' hw' => by simp at hc'; subst hc'; exact hw w' hw')
        refine ⟨this.1, fun x => ?_⟩
        rw [this.2 x]; simp [optPts]
      · rename_i c
        have hcw : c.1 ≤ w.1 := hc c rfl w (by simp)
        have hcc : c.1 < c.2 := hd.1 c (by simp)
        have hpre : ∀ a ∈ done, a.2 < c.1 := by
          have := hd.2
          simp only [Option.toList_some, List.pairwise_append] at this
          exact fun a ha => this.2.2 a ha c (by simp)
        split
        · rename_i hle
          have hd' : Canon (done ++ (some (c.1, max c.2 w.2)).toList) := by
            refine ⟨?_, ?_⟩
            · intro v hv
              simp only [Option.toList_some, List.mem_append, List.mem_singleton] at hv
              rcases hv with hv | hv
              · exact hd.1 v (by simp [hv])
              · subst hv; simp; omega
            · simp only [Option.toList_some, List.pairwise_append]
              have := hd.2
              simp only [Option.toList_some, List.pairwise_append] at this
              exact ⟨this.1, by simp, fun a ha b hb => by simp at hb; subst hb; exact hpre a ha⟩
          have := unionAux_spec ws (some (c.1, max c.2 w.2)) done hs' hd' (by simp)
            (fun c' hc' w' hw' => by simp at hc'; subst hc'; have := hw w' hw'; simp; omega)
          refine ⟨this.1, fun x => ?_⟩
          rw [this.2 x]
          simp only [optPts, ivsPts_cons, List.mem_append, mem_pts_join hcw hle x]
          constructor
          · rintro (h | (h | h) | h)
            · exact Or.inl h
            · exact Or.inr (Or.inl h)
            · exact Or.inr (Or.inr (Or.inl h))
            · exact Or.inr (Or.inr (Or.inr h))
          · rintro (h | h | h | h)
            · exact Or.inl h
            · exact Or.inr (Or.inl (Or.inl h))
            · exact Or.inr (Or.inl (Or.inr h))
            · exact Or.inr (Or.inr h)
        · rename_i hgt
          have hgap : c.2 < w.1 := by omega
          have hd' : Canon ((done ++ [c]) ++ (some w).toList) := by
            refine ⟨?_, ?_⟩
            · intro v hv
              simp only [Option.toList_some, List.mem_append, List.mem_singleton] at hv
              rcases hv with (hv | hv) | hv
              · exact hd.1 v (by simp [hv])
              · subst hv; exact hcc
              · subst hv; exact hne
            · simp only [Option.toList_some, List.pairwise_append]
              have := hd.2
              simp only [Option.toList_some, List.pairwise_append] at this
              refine ⟨⟨this.1, by simp, this.2.2⟩, by simp, fun a ha b hb => ?_⟩
              simp at hb; subst hb
              simp only [List.mem_append, List.mem_singleton] at ha
              rcases ha with ha | ha
              · have := hpre a ha; omega
              · subst ha; exact hgap
          have := unionAux_spec ws (some w) (done ++ [c]) hs' hd' (by simp)
            (fun c' hc' w' hw' => by simp at hc'; subst hc'; exact hw w' hw')
          refine ⟨this.1, fun x => ?_⟩
          rw [this.2 x]
          simp only [optPts, ivsPts_cons, ivsPts_append, List.mem_append, ivsPts_nil, List.append_nil, or_assoc]

/-! ## Arrays -/

/-- Intervals sorted by their lower ends. -/
def sortIvs (ws : Array Iv) : Array Iv := ws.mergeSort fun a b => decide (a.1 ≤ b.1)

theorem sortIvs_sorted (ws : Array Iv) : Sorted (sortIvs ws).toList := by
  have := Array.pairwise_mergeSort (le := fun (a b : Iv) => decide (a.1 ≤ b.1))
    (fun a b c h1 h2 => by simp at *; omega) (fun a b => by simp; omega) (xs := ws)
  exact this.imp fun h => by simpa using h

theorem sortIvs_perm (ws : Array Iv) : (ivsPts (sortIvs ws).toList).Perm (ivsPts ws.toList) :=
  List.Perm.flatMap_right _ (Array.perm_iff_toList_perm.mp Array.mergeSort_perm)

/-- `mergeAux (ws.toList.drop i) cur done.toList`, by index and in a loop (`mergeLoop_eq`). -/
def mergeLoop (ws : Array Iv) (i : Nat) (cur : Option Iv) (done : Array Iv) : Option (Array Iv) :=
  if h : i < ws.size then
    let w := ws[i]
    if w.2 ≤ w.1 then mergeLoop ws (i + 1) cur done
    else match cur with
      | none => mergeLoop ws (i + 1) (some w) done
      | some c =>
        if w.1 < c.2 then none
        else if w.1 = c.2 then mergeLoop ws (i + 1) (some (c.1, w.2)) done
        else mergeLoop ws (i + 1) (some w) (done.push c)
  else match cur with
    | none => some done
    | some c => some (done.push c)
termination_by ws.size - i

theorem mergeLoop_eq (ws : Array Iv) (i : Nat) (cur : Option Iv) (done : Array Iv) :
    (mergeLoop ws i cur done).map (·.toList) = mergeAux (ws.toList.drop i) cur done.toList := by
  induction i, cur, done using mergeLoop.induct ws with
  | case1 i cur done h w hemp ih =>
    rw [mergeLoop.eq_def]
    simp only [h, ↓reduceDIte]
    rw [List.drop_eq_getElem_cons (by simpa using h)]
    simp only [w] at hemp
    simp only [mergeAux, Array.getElem_toList, hemp, ↓reduceIte, ih]
  | case2 i done h w hemp ih =>
    rw [mergeLoop.eq_def]
    simp only [h, ↓reduceDIte]
    rw [List.drop_eq_getElem_cons (by simpa using h)]
    simp only [w] at hemp ih
    simp only [mergeAux, Array.getElem_toList, hemp, ↓reduceIte, ih]
  | case3 i done h w hemp c hlt =>
    rw [mergeLoop.eq_def]
    simp only [h, ↓reduceDIte]
    rw [List.drop_eq_getElem_cons (by simpa using h)]
    simp only [w] at hemp hlt
    simp only [mergeAux, Array.getElem_toList, hemp, hlt, ↓reduceIte, Option.map_none]
  | case4 i done h w hemp c hlt heq ih =>
    rw [mergeLoop.eq_def]
    simp only [h, ↓reduceDIte]
    rw [List.drop_eq_getElem_cons (by simpa using h)]
    simp only [w] at hemp hlt heq ih
    simp only [mergeAux, Array.getElem_toList, hemp, hlt, ↓reduceIte]
    simp only [heq, ↓reduceIte, ih]
  | case5 i done h w hemp c hlt heq ih =>
    rw [mergeLoop.eq_def]
    simp only [h, ↓reduceDIte]
    rw [List.drop_eq_getElem_cons (by simpa using h)]
    simp only [w] at hemp hlt heq ih
    simp only [mergeAux, Array.getElem_toList, hemp, hlt, ↓reduceIte]
    simp only [heq, ↓reduceIte, ih, Array.toList_push]
  | case6 i done h =>
    rw [mergeLoop.eq_def]
    simp only [h, ↓reduceDIte]
    rw [List.drop_eq_nil_of_le (by simp; omega)]
    simp [mergeAux]
  | case7 i done h c =>
    rw [mergeLoop.eq_def]
    simp only [h, ↓reduceDIte]
    rw [List.drop_eq_nil_of_le (by simp; omega)]
    simp [mergeAux]

/-- The intervals `ws`, sorted by lower end, merged where they touch, are the canonical intervals
`I`, with no two of them overlapping (`mergesTo_iff`): one pass. -/
def mergesTo (ws I : Array Iv) : Bool := decide (mergeLoop ws 0 none #[] = some I)

theorem mergesTo_iff (ws I : Array Iv) (hs : Sorted ws.toList) (hI : Canon I.toList) :
    mergesTo ws I = true ↔ ∀ x, (ivsPts ws.toList).count x = if x ∈ ivsPts I.toList then 1 else 0 := by
  have e : mergeLoop ws 0 none #[] = some I ↔ mergeAux ws.toList none [] = some I.toList := by
    have := mergeLoop_eq ws 0 none #[]
    simp only [List.drop_zero] at this
    rw [← this]
    constructor
    · intro h; rw [h]; rfl
    · intro h
      cases hm : mergeLoop ws 0 none #[] with
      | none => rw [hm] at h; simp at h
      | some M => rw [hm] at h; simp at h; rw [h]
  rw [mergesTo, decide_eq_true_iff, e, merge_eq_some_iff _ _ hs hI]

/-- The intervals `ws` hold every integer of the canonical intervals `I` once and no other
integer (`exactlyOnce_iff`): sorted, they merge to `I` (`mergesTo`). -/
def exactlyOnce (ws I : Array Iv) : Bool := mergesTo (sortIvs ws) I

theorem exactlyOnce_iff (ws I : Array Iv) (hI : Canon I.toList) :
    exactlyOnce ws I = true ↔ ∀ x, (ivsPts ws.toList).count x = if x ∈ ivsPts I.toList then 1 else 0 := by
  rw [exactlyOnce, mergesTo_iff _ _ (sortIvs_sorted ws) hI]
  constructor
  · intro h x; rw [← (sortIvs_perm ws).count_eq x]; exact h x
  · intro h x; rw [(sortIvs_perm ws).count_eq x]; exact h x

/-! ## Building interval lists -/

/-- `acc` with the interval `v` appended (`pts_pushMerge`): merged into `acc`'s last interval
where `v` starts at its end, left out if empty. -/
def pushMerge (acc : Array Iv) (v : Iv) : Array Iv :=
  if v.2 ≤ v.1 then acc
  else match acc.back? with
    | some u => if u.2 = v.1 ∧ u.1 ≤ u.2 then acc.pop.push (u.1, v.2) else acc.push v
    | none => acc.push v

theorem pts_pushMerge (acc : Array Iv) (v : Iv) :
    ivsPts (pushMerge acc v).toList = ivsPts acc.toList ++ v.pts := by
  unfold pushMerge
  split
  · rename_i h; simp [Iv.pts_nil h]
  · rename_i hne
    split
    · rename_i u hb
      obtain ⟨ys, rfl⟩ := Array.back?_eq_some_iff.mp hb
      split
      · rename_i hu
        rw [Array.pop_push]
        have e : Iv.pts (u.1, v.2) = u.pts ++ v.pts := by
          rw [Iv.pts_split (a := u.1) (b := u.2) (c := v.2) hu.2 (by omega)]
          congr 1; rw [hu.1]
        simp [e]
      · simp
    · simp

/-- The integers of `xs` in order, as runs of consecutive integers (`pts_toRuns`). -/
def toRuns (xs : Array Int) : Array Iv := xs.foldl (fun acc x => pushMerge acc (x, x + 1)) #[]

theorem pts_foldl_pushMerge : ∀ (l : List Iv) (acc : Array Iv),
    ivsPts (l.foldl pushMerge acc).toList = ivsPts acc.toList ++ ivsPts l
  | [], acc => by simp [ivsPts]
  | v :: l, acc => by
    rw [List.foldl_cons, pts_foldl_pushMerge l, pts_pushMerge]
    simp [ivsPts, List.append_assoc]

/-- `ws` sorted by lower end, with touching neighbours joined: the same integers in fewer
intervals where they run on (`perm_coalesce`). -/
def coalesce (ws : Array Iv) : Array Iv := (sortIvs ws).foldl pushMerge #[]

theorem perm_coalesce (ws : Array Iv) : (ivsPts (coalesce ws).toList).Perm (ivsPts ws.toList) := by
  unfold coalesce
  rw [← Array.foldl_toList, pts_foldl_pushMerge]
  simpa using sortIvs_perm ws

theorem pts_toRuns (xs : Array Int) : ivsPts (toRuns xs).toList = xs.toList := by
  suffices h : ∀ (l : List Int) (acc : Array Iv),
      ivsPts (l.foldl (fun acc x => pushMerge acc (x, x + 1)) acc).toList = ivsPts acc.toList ++ l by
    simpa [toRuns, ← Array.foldl_toList] using h xs.toList #[]
  intro l
  induction l with
  | nil => simp
  | cons x l ih => intro acc; rw [List.foldl_cons, ih, pts_pushMerge, Iv.pts_unit]; simp

/-- The intervals `vs` are canonical, checked neighbour by neighbour (`isCanon_canon`). -/
def isCanon : List Iv → Bool
  | [] => true
  | [v] => decide (v.1 < v.2)
  | v :: w :: rest => decide (v.1 < v.2) && decide (v.2 < w.1) && isCanon (w :: rest)

theorem isCanon_canon : ∀ {vs : List Iv}, isCanon vs = true → Canon vs
  | [], _ => Canon.nil
  | [v], h => ⟨by simpa [isCanon] using h, by simp⟩
  | v :: w :: rest, h => by
    simp only [isCanon, Bool.and_eq_true, decide_eq_true_eq] at h
    obtain ⟨⟨hv, hvw⟩, hr⟩ := h
    have hc := isCanon_canon hr
    refine ⟨fun u hu => ?_, ?_⟩
    · rcases List.mem_cons.mp hu with rfl | hu
      · exact hv
      · exact hc.1 u hu
    · refine List.Pairwise.cons (fun u hu => ?_) hc.2
      rcases List.mem_cons.mp hu with rfl | hu
      · exact hvw
      · have := (List.pairwise_cons.mp hc.2).1 u hu
        have := hc.1 w (by simp)
        omega

/-- The canonical form of the intervals `J`: `J` if already canonical, else `J` sorted and
merged where they overlap or touch (`canonize_canon`, `mem_canonize`). -/
def canonize (J : Array Iv) : Array Iv :=
  if isCanon J.toList then J else (unionAux (sortIvs J).toList none []).toArray

theorem canonize_spec (J : Array Iv) :
    Canon (canonize J).toList ∧ ∀ x, x ∈ ivsPts (canonize J).toList ↔ x ∈ ivsPts J.toList := by
  unfold canonize
  split
  · rename_i h; exact ⟨isCanon_canon h, fun _ => Iff.rfl⟩
  · have := unionAux_spec (sortIvs J).toList none [] (sortIvs_sorted J) (by simpa using Canon.nil)
      (fun _ => rfl) (by simp)
    refine ⟨by simpa using this.1, fun x => ?_⟩
    rw [List.toList_toArray, this.2 x]
    simp only [ivsPts_nil, List.not_mem_nil, optPts, false_or]
    exact (sortIvs_perm J).mem_iff

/-! ## Products: the sums of coordinates times strides -/

/-- Every sum `c₁ * s₁ + c₂ * s₂ + ...` of one coordinate per dim `(cs, s)` (its coordinates
`cs`, its stride `s`), the first dim's coordinate varying slowest. -/
def sumsOf : List (List Int × Int) → List Int
  | [] => [0]
  | (cs, s) :: rest => cs.flatMap fun c => (sumsOf rest).map (· + c * s)

/-- `acc` with the intervals `J` shifted by `c * s`, then by `(c + 1) * s`, ..., `n` times
(`pts_shiftLoop`). -/
def shiftLoop (J : Array Iv) (s : Int) : Array Iv → Int → Nat → Array Iv
  | acc, _, 0 => acc
  | acc, c, n + 1 => shiftLoop J s (J.foldl (fun acc v => pushMerge acc (v.1 + c * s, v.2 + c * s)) acc) (c + 1) n

theorem pts_shiftOnce (J : Array Iv) (k : Int) (acc : Array Iv) :
    ivsPts (J.foldl (fun acc v => pushMerge acc (v.1 + k, v.2 + k)) acc).toList =
      ivsPts acc.toList ++ (ivsPts J.toList).map (· + k) := by
  suffices h : ∀ (l : List Iv) (acc : Array Iv),
      ivsPts (l.foldl (fun acc v => pushMerge acc (v.1 + k, v.2 + k)) acc).toList =
        ivsPts acc.toList ++ (ivsPts l).map (· + k) by
    simpa [← Array.foldl_toList] using h J.toList acc
  intro l
  induction l with
  | nil => simp
  | cons v l ih =>
    intro acc
    rw [List.foldl_cons, ih, pts_pushMerge, Iv.pts_shift]
    simp [List.map_append]

theorem pts_shiftLoop (J : Array Iv) (s : Int) : ∀ (acc : Array Iv) (c : Int) (n : Nat),
    ivsPts (shiftLoop J s acc c n).toList =
      ivsPts acc.toList ++ ((List.range n).map fun (j : Nat) => c + j).flatMap
        fun c' => (ivsPts J.toList).map (· + c' * s)
  | acc, c, 0 => by simp [shiftLoop]
  | acc, c, n + 1 => by
    rw [shiftLoop, pts_shiftLoop J s _ (c + 1) n, pts_shiftOnce, List.range_succ_eq_map]
    simp only [List.map_cons, List.map_map, List.flatMap_cons, List.append_assoc]
    congr 2
    · simp
    · congr 1
      apply List.map_congr_left; intro j _
      simp only [Function.comp_def]; push_cast; omega

/-- One interval of length `s > 0`, shifted by `c * s` for every integer `c` of `[lo, hi)`:
the shifts touch, so they make one interval. -/
theorem pts_dense (a s lo hi : Int) (hs : 0 < s) :
    Iv.pts (a + lo * s, a + hi * s) = (Iv.pts (lo, hi)).flatMap fun c => (Iv.pts (a, a + s)).map (· + c * s) := by
  have key : ∀ n : Nat, Iv.pts (a + lo * s, a + (lo + n) * s) =
      (Iv.pts (lo, lo + n)).flatMap fun c => (Iv.pts (a, a + s)).map (· + c * s) := by
    intro n
    induction n with
    | zero => simp [Iv.pts_nil]
    | succ n ih =>
      have hn : 0 ≤ (n : Int) * s := Int.mul_nonneg (by omega) (by omega)
      have e1 : (lo + ((n + 1 : Nat) : Int)) * s = (lo + n) * s + s := by
        rw [show lo + ((n + 1 : Nat) : Int) = (lo + n) + 1 by omega, Int.add_mul, Int.one_mul]
      have e2 : (lo + n) * s = lo * s + n * s := Int.add_mul _ _ _
      rw [e1, Iv.pts_split (a := a + lo * s) (b := a + (lo + n) * s) (by omega) (by omega), ih,
        Iv.pts_split (a := lo) (b := lo + n) (c := lo + ((n + 1 : Nat) : Int)) (by omega) (by omega),
        show lo + ((n + 1 : Nat) : Int) = (lo + n) + 1 by omega, Iv.pts_unit, List.flatMap_append]
      congr 1
      simp only [List.flatMap_cons, List.flatMap_nil, List.append_nil]
      rw [show a + ((lo + n) * s + s) = a + s + (lo + n) * s by omega,
        ← Iv.pts_shift]
  by_cases h : hi ≤ lo
  · have : hi * s ≤ lo * s := Int.mul_le_mul_of_nonneg_right h (by omega)
    rw [Iv.pts_nil (v := (a + lo * s, a + hi * s)) (show a + hi * s ≤ a + lo * s by omega),
      Iv.pts_nil (v := (lo, hi)) (show hi ≤ lo from h)]
    rfl
  · have := key (hi - lo).toNat
    rwa [show lo + ((hi - lo).toNat : Int) = hi by omega] at this

/-- `acc` with, for every integer `c` of `r` in order, the intervals `J` shifted by `c * s`, merged
where they touch (`pts_expandRun`): in one step if `J` is one interval of length `s > 0`. -/
def expandRun (J : Array Iv) (s : Int) (acc : Array Iv) (r : Iv) : Array Iv :=
  match J.toList with
  | [v] => if v.2 - v.1 = s ∧ 0 < s then pushMerge acc (v.1 + r.1 * s, v.1 + r.2 * s)
    else shiftLoop J s acc r.1 (r.2 - r.1).toNat
  | _ => shiftLoop J s acc r.1 (r.2 - r.1).toNat

theorem pts_expandRun (J : Array Iv) (s : Int) (acc : Array Iv) (r : Iv) :
    ivsPts (expandRun J s acc r).toList =
      ivsPts acc.toList ++ r.pts.flatMap fun c => (ivsPts J.toList).map (· + c * s) := by
  have loop : ivsPts (shiftLoop J s acc r.1 (r.2 - r.1).toNat).toList =
      ivsPts acc.toList ++ r.pts.flatMap fun c => (ivsPts J.toList).map (· + c * s) := by
    rw [pts_shiftLoop]; rfl
  unfold expandRun
  split
  · rename_i v hv
    split
    · rename_i hd
      rw [pts_pushMerge, hv]
      congr 1
      have := pts_dense v.1 s r.1 r.2 hd.2
      rw [this, show v.1 + s = v.2 by omega]
      simp
    · exact loop
  · exact loop

/-- The intervals `J` expanded by one more dim, outermost: for every coordinate of the runs `rs`
in order, `J` shifted by the coordinate times the stride `s` (`pts_expandDim`). -/
def expandDim (J : Array Iv) (s : Int) (rs : Array Iv) : Array Iv := rs.foldl (expandRun J s) #[]

theorem pts_expandDim (J : Array Iv) (s : Int) (rs : Array Iv) :
    ivsPts (expandDim J s rs).toList = (ivsPts rs.toList).flatMap fun c => (ivsPts J.toList).map (· + c * s) := by
  suffices h : ∀ (l : List Iv) (acc : Array Iv), ivsPts (l.foldl (expandRun J s) acc).toList =
      ivsPts acc.toList ++ (ivsPts l).flatMap fun c => (ivsPts J.toList).map (· + c * s) by
    simpa [expandDim, ← Array.foldl_toList] using h rs.toList #[]
  intro l
  induction l with
  | nil => simp
  | cons r l ih => intro acc; rw [List.foldl_cons, ih, pts_expandRun]; simp [List.flatMap_append]

/-- `sumsOf` over dims given as runs of coordinates `(rs, s)`, as intervals (`pts_ivProd`): the
last dim first, each next dim around the intervals so far, so the sums come in `sumsOf`'s order. -/
def ivProd (dims : List (Array Iv × Int)) : Array Iv :=
  dims.foldr (fun (rs, s) J => expandDim J s rs) #[(0, 1)]

theorem pts_ivProd : ∀ dims : List (Array Iv × Int),
    ivsPts (ivProd dims).toList = sumsOf (dims.map fun (rs, s) => (ivsPts rs.toList, s))
  | [] => by simp [ivProd, sumsOf, Iv.pts]
  | (rs, s) :: dims => by
    simp only [ivProd, List.foldr_cons] at *
    rw [pts_expandDim, show (List.foldr (fun x J => expandDim J x.2 x.1) #[(0, 1)] dims) = ivProd dims from rfl,
      pts_ivProd dims]
    simp [sumsOf]

/-! ## Intervals of a multiset of integers listed as arithmetic runs -/

/-- `acc` with the intervals of the arithmetic run `start, start + step, ...` (`len` of them),
each shifted by `k` (`perm_runIvs`): one interval for a step of 1 or -1, else one per integer. -/
def runIvs (acc : Array Iv) (start step : Int) (len : Nat) (k : Int) : Array Iv :=
  if step = 1 then pushMerge acc (start + k, start + k + len)
  else if step = -1 then pushMerge acc (start + k + 1 - len, start + k + 1)
  else unitLoop acc (start + k) step len
where
  unitLoop : Array Iv → Int → Int → Nat → Array Iv
    | acc, _, _, 0 => acc
    | acc, x, d, n + 1 => unitLoop (pushMerge acc (x, x + 1)) (x + d) d n

theorem pts_unitLoop : ∀ (acc : Array Iv) (x d : Int) (n : Nat),
    ivsPts (runIvs.unitLoop acc x d n).toList =
      ivsPts acc.toList ++ (List.range n).map fun (j : Nat) => x + d * j
  | acc, x, d, 0 => by simp [runIvs.unitLoop]
  | acc, x, d, n + 1 => by
    rw [runIvs.unitLoop, pts_unitLoop, pts_pushMerge, Iv.pts_unit, List.range_succ_eq_map]
    simp only [List.map_cons, List.map_map, List.append_assoc, List.singleton_append]
    congr 2
    · simp
    · apply List.map_congr_left; intro j _
      simp only [Function.comp_def]; push_cast; rw [Int.mul_add]; omega

theorem perm_runIvs (acc : Array Iv) (start step : Int) (len : Nat) (k : Int) :
    (ivsPts (runIvs acc start step len k).toList).Perm
      (ivsPts acc.toList ++ ((List.range len).map fun (j : Nat) => start + step * j).map (· + k)) := by
  unfold runIvs
  split
  · rename_i h1
    subst h1
    rw [pts_pushMerge]
    apply List.Perm.of_eq
    congr 1
    simp only [Iv.pts, List.map_map]
    rw [show (start + k + (len : Int) - (start + k)).toNat = len by omega]
    apply List.map_congr_left; intro j _
    simp only [Function.comp_def]; omega
  · split
    · rename_i _ h2
      subst h2
      rw [pts_pushMerge]
      apply List.Perm.append_left
      -- the run descends: the interval lists it ascending
      have e : Iv.pts (start + k + 1 - len, start + k + 1) =
          (((List.range len).map fun (j : Nat) => start + -1 * j).map (· + k)).reverse := by
        apply List.ext_getElem
        · simp [Iv.pts]; omega
        · intro i h1 h2
          simp only [Iv.pts, List.length_map, List.length_range] at h1
          simp only [Iv.pts, List.getElem_map, List.getElem_range, List.getElem_reverse,
            List.length_map, List.length_range]
          omega
      rw [e]
      exact List.reverse_perm _
    · rw [pts_unitLoop]
      apply List.Perm.of_eq
      congr 1
      simp only [List.map_map]
      apply List.map_congr_left; intro j _
      simp only [Function.comp_def]; omega


/-! ## Clipping to canonical intervals -/

theorem count_pts (v : Iv) (x : Int) : v.pts.count x = if v.1 ≤ x ∧ x < v.2 then 1 else 0 := by
  rw [List.Nodup.count (List.Pairwise.imp (fun h => Int.ne_of_lt h) (Iv.pairwise_pts v))]
  simp only [Iv.mem_pts]

/-- The parts of `w` inside the intervals `I` (`count_clipIv`). -/
def clipIv (I : List Iv) (w : Iv) : List Iv :=
  I.filterMap fun v => if max w.1 v.1 < min w.2 v.2 then some (max w.1 v.1, min w.2 v.2) else none

/-- Clipped to canonical intervals `I`, `w` holds its integers that lie in `I`, each once. -/
theorem count_clipIv : ∀ (I : List Iv), Canon I → ∀ (w : Iv) (x : Int),
    (ivsPts (clipIv I w)).count x = if w.1 ≤ x ∧ x < w.2 ∧ x ∈ ivsPts I then 1 else 0
  | [], _, w, x => by simp [clipIv, ivsPts]
  | v :: I, hI, w, x => by
    have ih := count_clipIv I hI.tail w x
    have hdis : x ∈ ivsPts I → ¬(v.1 ≤ x ∧ x < v.2) := fun hx => by
      have := hI.lt_of_mem hx; omega
    have hhead : (ivsPts (if max w.1 v.1 < min w.2 v.2 then [(max w.1 v.1, min w.2 v.2)] else [])).count x =
        if w.1 ≤ x ∧ x < w.2 ∧ v.1 ≤ x ∧ x < v.2 then 1 else 0 := by
      split
      · simp only [ivsPts, List.flatMap_cons, List.flatMap_nil, List.append_nil, count_pts]
        split <;> split <;> omega
      · simp only [ivsPts, List.flatMap_nil, List.count_nil]
        split <;> omega
    have hsplit : ivsPts (clipIv (v :: I) w) =
        ivsPts (if max w.1 v.1 < min w.2 v.2 then [(max w.1 v.1, min w.2 v.2)] else []) ++ ivsPts (clipIv I w) := by
      by_cases hc : max w.1 v.1 < min w.2 v.2 <;> simp [clipIv, hc, ivsPts]
    rw [hsplit, List.count_append, hhead, ih]
    have hmem : x ∈ ivsPts (v :: I) ↔ (v.1 ≤ x ∧ x < v.2) ∨ x ∈ ivsPts I := by
      simp only [ivsPts, List.flatMap_cons, List.mem_append, Iv.mem_pts]
    simp only [hmem]
    by_cases h1 : x ∈ ivsPts I
    · have h2 := hdis h1
      simp only [h1, or_true, and_true]
      split <;> split <;> omega
    · simp only [h1, or_false, and_false, ↓reduceIte, Nat.add_zero]

/-- Intervals clipped to canonical intervals `I`: the integers of `U` in `I`, as often as in `U`. -/
theorem count_flatMap_clipIv (I : List Iv) (hI : Canon I) (x : Int) : ∀ U : List Iv,
    (ivsPts (U.flatMap (clipIv I))).count x = if x ∈ ivsPts I then (ivsPts U).count x else 0
  | [] => by simp only [ivsPts, List.flatMap_nil, List.count_nil, ite_self]
  | u :: U => by
    have ih := count_flatMap_clipIv I hI x U
    have e1 : ivsPts ((u :: U).flatMap (clipIv I)) = ivsPts (clipIv I u) ++ ivsPts (U.flatMap (clipIv I)) := by
      simp [ivsPts, List.flatMap_append]
    have e2 : ivsPts (u :: U) = u.pts ++ ivsPts U := by simp [ivsPts]
    rw [e1, e2, List.count_append, List.count_append, count_clipIv I hI u x, ih, count_pts]
    by_cases hx : x ∈ ivsPts I <;> simp [hx]

end KV
