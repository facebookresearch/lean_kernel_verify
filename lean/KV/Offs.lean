/-
Copyright (c) Meta Platforms, Inc. and affiliates.

This source code is licensed under the MIT license found in the
LICENSE file in the root directory of this source tree.
-/

/-!
The offsets of a global access's lanes (`Ev.gload`, `gstore`, `gatomic`) as arithmetic runs.
The lanes of a tile access mostly continue a step (a row of a tile, the elements of a vector),
so the trace keeps each maximal run of the offsets as its first offset, step and length instead
of one integer per lane. `Offs.ofArray` cuts the lane offsets greedily into runs; `Offs.toList`
lists them again, the lane offsets in lane order (`toList_ofArray`), and the specs read an
access's offsets only through it (`∈`, `all`, `toArray`).
-/

namespace KV

/-- `len` offsets `start, start + step, ...`. -/
structure ORun where
  start : Int
  step : Int
  len : Nat
  deriving BEq, Inhabited, Repr

def ORun.toList (r : ORun) : List Int := (List.range r.len).map fun (j : Nat) => r.start + r.step * (j : Int)

/-- The `k` offsets `x, x + step, ...` all satisfy `p` (`allFrom_eq`). -/
@[specialize] def allFrom (p : Int → Bool) (step : Int) : Int → Nat → Bool
  | _, 0 => true
  | x, k + 1 => p x && allFrom p step (x + step) k

theorem range_step (x step : Int) (k : Nat) :
    ((List.range (k + 1)).map fun (j : Nat) => x + step * (j : Int)) =
      x :: (List.range k).map fun (j : Nat) => (x + step) + step * (j : Int) := by
  rw [List.range_succ_eq_map, List.map_cons, List.map_map]
  congr 1
  · simp
  · apply List.map_congr_left; intro j _
    simp only [Function.comp_def]
    push_cast
    simp only [Int.mul_add, Int.mul_one, Int.add_assoc]
    ac_rfl

theorem allFrom_eq (p : Int → Bool) (step x : Int) (k : Nat) :
    allFrom p step x k = ((List.range k).map fun (j : Nat) => x + step * (j : Int)).all p := by
  induction k generalizing x with
  | zero => simp [allFrom]
  | succ k ih => rw [allFrom, ih, range_step, List.all_cons]

/-- `r.toList.all p`, without the list (`ORun.all_eq`). -/
@[inline] def ORun.all (r : ORun) (p : Int → Bool) : Bool := allFrom p r.step r.start r.len

theorem ORun.all_eq (r : ORun) (p : Int → Bool) : r.all p = r.toList.all p := by
  simp [ORun.all, ORun.toList, allFrom_eq]

/-- `acc` with the `k` offsets `x, x + step, ...` pushed (`pushRun_eq`). -/
def pushRun (step : Int) : Array Int → Int → Nat → Array Int
  | acc, _, 0 => acc
  | acc, x, k + 1 => pushRun step (acc.push x) (x + step) k

theorem pushRun_eq (step : Int) (acc : Array Int) (x : Int) (k : Nat) :
    pushRun step acc x k = acc ++ ((List.range k).map fun (j : Nat) => x + step * (j : Int)).toArray := by
  induction k generalizing acc x with
  | zero => simp [pushRun]
  | succ k ih =>
    rw [pushRun, ih, range_step, ← Array.toList_inj]
    simp

/-- A global access's lane offsets: the runs in lane order. -/
structure Offs where
  runs : Array ORun
  deriving BEq, Inhabited

namespace Offs

/-- The lane offsets, in lane order. -/
def toList (o : Offs) : List Int := o.runs.toList.flatMap ORun.toList

/-- `o.toList.toArray`, the runs pushed one by one (`toArray_eq`). -/
def toArray (o : Offs) : Array Int := o.runs.foldl (fun acc r => pushRun r.step acc r.start r.len) #[]

theorem toArray_eq (o : Offs) : o.toArray = o.toList.toArray := by
  suffices h : ∀ (rs : List ORun) (acc : Array Int),
      rs.foldl (fun acc r => pushRun r.step acc r.start r.len) acc = acc ++ (rs.flatMap ORun.toList).toArray by
    simpa [toArray, toList, ← Array.foldl_toList] using h o.runs.toList #[]
  intro rs
  induction rs with
  | nil => simp
  | cons r rs ih =>
    intro acc
    rw [List.foldl_cons, ih, pushRun_eq, List.flatMap_cons, ← Array.toList_inj]
    simp [ORun.toList]

/-- `acc` with `f` of each of the `k` offsets `x, x + step, ...` pushed (`pushRunMap_eq`). -/
@[specialize] def pushRunMap {α : Type} (f : Int → α) (step : Int) : Array α → Int → Nat → Array α
  | acc, _, 0 => acc
  | acc, x, k + 1 => pushRunMap f step (acc.push (f x)) (x + step) k

theorem pushRunMap_eq {α : Type} (f : Int → α) (step : Int) (acc : Array α) (x : Int) (k : Nat) :
    pushRunMap f step acc x k = acc ++ (((List.range k).map fun (j : Nat) => x + step * (j : Int)).map f).toArray := by
  induction k generalizing acc x with
  | zero => simp [pushRunMap]
  | succ k ih =>
    rw [pushRunMap, ih, range_step, ← Array.toList_inj]
    simp

/-- `o.toArray.map f` in one pass, without the offsets' array (`mapArray_eq`). -/
@[inline] def mapArray {α : Type} (o : Offs) (f : Int → α) : Array α :=
  o.runs.foldl (fun acc r => pushRunMap f r.step acc r.start r.len) #[]

theorem mapArray_toList {α : Type} (o : Offs) (f : Int → α) : o.mapArray f = (o.toList.map f).toArray := by
  suffices h : ∀ (rs : List ORun) (acc : Array α),
      rs.foldl (fun acc r => pushRunMap f r.step acc r.start r.len) acc = acc ++ ((rs.flatMap ORun.toList).map f).toArray by
    simpa [mapArray, toList, ← Array.foldl_toList] using h o.runs.toList #[]
  intro rs
  induction rs with
  | nil => simp
  | cons r rs ih =>
    intro acc
    rw [List.foldl_cons, ih, pushRunMap_eq, List.flatMap_cons, ← Array.toList_inj]
    simp [ORun.toList]

instance : Membership Int Offs := ⟨fun o x => x ∈ o.toList⟩

theorem mem_def {x : Int} {o : Offs} : x ∈ o ↔ x ∈ o.toList := Iff.rfl

@[simp] theorem mem_toArray {x : Int} {o : Offs} : x ∈ o.toArray ↔ x ∈ o := by
  simp [toArray_eq, mem_def]

@[simp] theorem mapArray_eq {α : Type} (o : Offs) (f : Int → α) : o.mapArray f = o.toArray.map f := by
  rw [mapArray_toList, toArray_eq, ← Array.toList_inj]
  simp

instance (o : Offs) (P : Int → Prop) [DecidablePred P] : Decidable (∀ x ∈ o, P x) :=
  decidable_of_iff (∀ x ∈ o.toList, P x) Iff.rfl

/-- `o.toList.all p`, run by run (`all_eq`). -/
@[inline] def all (o : Offs) (p : Int → Bool) : Bool := o.runs.all (·.all p)

theorem all_eq (o : Offs) (p : Int → Bool) : o.all p = o.toList.all p := by
  simp [all, toList, ORun.all_eq, List.all_flatMap, Array.all_toList]

theorem all_eq_true {o : Offs} {p : Int → Bool} : o.all p = true ↔ ∀ x ∈ o, p x = true := by
  simp [all_eq, mem_def]

/-- How many leading elements of `xs` continue the progression `b + d, b + 2d, ...`. -/
def countRun (b d : Int) : List Int → Nat
  | [] => 0
  | x :: xs => if x = b + d then countRun x d xs + 1 else 0

theorem countRun_le (b d : Int) (xs : List Int) : countRun b d xs ≤ xs.length := by
  induction xs generalizing b with
  | nil => simp [countRun]
  | cons x xs ih => simp only [countRun]; split <;> simp [ih]

theorem countRun_take (b d : Int) (xs : List Int) :
    xs.take (countRun b d xs) = (List.range (countRun b d xs)).map fun j => b + d * (j + 1 : Nat) := by
  induction xs generalizing b with
  | nil => simp [countRun]
  | cons x xs ih =>
    simp only [countRun]
    split
    · rename_i h
      rw [List.take_succ_cons, ih x, List.range_succ_eq_map, List.map_cons, List.map_map]
      congr 1
      · simp [h]
      · apply List.map_congr_left; intro j _
        simp only [Function.comp_def, h]
        push_cast
        simp only [Int.mul_add, Int.mul_one, Int.add_assoc]
        ac_rfl
    · simp

/-- The greedy runs of `xs`: from its first element, as many as continue one step. -/
def runsOfList : List Int → List ORun
  | [] => []
  | [a] => [⟨a, 0, 1⟩]
  | a :: b :: rest =>
    ⟨a, b - a, countRun b (b - a) rest + 2⟩ :: runsOfList (rest.drop (countRun b (b - a) rest))
termination_by xs => xs.length
decreasing_by simp only [List.length_drop, List.length_cons]; omega

theorem runsOfList_toList (xs : List Int) : (runsOfList xs).flatMap ORun.toList = xs := by
  induction xs using runsOfList.induct with
  | case1 => simp [runsOfList]
  | case2 a => simp [runsOfList, ORun.toList]
  | case3 a b rest ih =>
    rw [runsOfList, List.flatMap_cons, ih]
    conv => rhs; rw [← List.take_append_drop (countRun b (b - a) rest) rest]
    simp only [ORun.toList, List.range_succ_eq_map, List.map_cons, List.map_map, List.cons_append]
    congr 1
    · simp
    · congr 1
      · simp; omega
      · congr 1
        rw [countRun_take]; apply List.map_congr_left; intro j _
        simp only [Function.comp_def]
        push_cast
        simp only [Int.mul_add, Int.mul_one, Int.add_assoc, Int.sub_mul]
        omega

/-- `acc + countRun b d (xs.toList.drop i)`, by index and in a loop (`countRunAt_eq`). -/
def countRunAt (xs : Array Int) (b d : Int) (i acc : Nat) : Nat :=
  if h : i < xs.size then
    if xs[i] = b + d then countRunAt xs xs[i] d (i + 1) (acc + 1) else acc
  else acc
termination_by xs.size - i

theorem countRunAt_eq (xs : Array Int) (b d : Int) (i acc : Nat) :
    countRunAt xs b d i acc = acc + countRun b d (xs.toList.drop i) := by
  induction b, i, acc using countRunAt.induct xs d with
  | case1 b i acc h heq ih =>
    rw [countRunAt]
    simp only [h, ↓reduceDIte, heq, ↓reduceIte] at ih ⊢
    rw [ih, List.drop_eq_getElem_cons (i := i) (by simp; omega)]
    simp only [countRun, Array.getElem_toList, heq, ↓reduceIte]
    omega
  | case2 b i acc h heq =>
    rw [countRunAt]
    simp only [h, ↓reduceDIte, heq, ↓reduceIte]
    rw [List.drop_eq_getElem_cons (by simpa using h)]
    simp [countRun, heq]
  | case3 b i acc h =>
    rw [countRunAt]
    simp only [h, ↓reduceDIte]
    rw [List.drop_eq_nil_of_le (by simp; omega)]
    simp [countRun]

/-- `acc` with the runs of `runsOfList (xs.toList.drop i)` pushed, by index and in a loop
(`runsFrom_eq`). -/
def runsFrom (xs : Array Int) (i : Nat) (acc : Array ORun) : Array ORun :=
  if h : i + 1 < xs.size then
    let a := xs[i]
    let b := xs[i + 1]
    let n := countRunAt xs b (b - a) (i + 2) 0
    runsFrom xs (i + 2 + n) (acc.push ⟨a, b - a, n + 2⟩)
  else if h : i < xs.size then acc.push ⟨xs[i], 0, 1⟩
  else acc
termination_by xs.size - i

theorem runsFrom_eq (xs : Array Int) (i : Nat) (acc : Array ORun) :
    (runsFrom xs i acc).toList = acc.toList ++ runsOfList (xs.toList.drop i) := by
  induction i, acc using runsFrom.induct xs with
  | case1 i acc h a b n ih =>
    have hd : xs.toList.drop i = xs[i] :: xs[i + 1] :: xs.toList.drop (i + 2) := by
      rw [List.drop_eq_getElem_cons (by simp; omega), List.drop_eq_getElem_cons (by simp; omega)]
      simp
    rw [runsFrom]
    simp only [h, ↓reduceDIte] at ih ⊢
    rw [ih, hd, runsOfList.eq_3]
    simp only [n, a, b, countRunAt_eq, List.drop_drop, Array.toList_push, List.append_assoc,
      List.singleton_append, Nat.zero_add]
  | case2 i acc h h' =>
    rw [runsFrom]
    simp only [h, h', ↓reduceDIte]
    rw [List.drop_eq_getElem_cons (by simpa using h')]
    have : xs.toList.drop (i + 1) = [] := List.drop_eq_nil_of_le (by simp; omega)
    simp [this, runsOfList]
  | case3 i acc h h' =>
    rw [runsFrom]
    simp only [h, h', ↓reduceDIte]
    rw [List.drop_eq_nil_of_le (by simp; omega)]
    simp [runsOfList]

/-- The runs of `xs` (`toList_ofArray`). -/
def ofArray (xs : Array Int) : Offs := ⟨runsFrom xs 0 #[]⟩

theorem toList_ofArray (xs : Array Int) : (ofArray xs).toList = xs.toList := by
  simp [ofArray, toList, runsFrom_eq, runsOfList_toList]

theorem mem_ofArray {x : Int} {xs : Array Int} : x ∈ ofArray xs ↔ x ∈ xs := by
  simp [mem_def, toList_ofArray]

theorem toArray_ofArray (xs : Array Int) : (ofArray xs).toArray = xs := by
  simp [toArray_eq, toList_ofArray]

end Offs

end KV
