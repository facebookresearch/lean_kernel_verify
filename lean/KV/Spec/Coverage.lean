/-
Copyright (c) Meta Platforms, Inc. and affiliates.

This source code is licensed under the MIT license found in the
LICENSE file in the root directory of this source tree.
-/

/-
P0-3: output coverage exactly once (references/specs.md). A violation is certain in the
extracted model:

* an output tensor that the input's `intended_writes` does not name (`unchecked` is the
  explicit opt-out);
* for every output tensor with an intended region: an intended element that no plain
  store (gstore lane, in-extent tma_store element) writes, or that plain stores write more
  than once; where part stores write it (KIR change 48: a gstore of some bytes of each
  element, `Ledger.once`), one that a plain store writes too, or one of whose bytes part
  stores write more than once or never;
* a plain store to an element outside the intended region.

A plain store whose footprint wrapped in the TMA unit's address arithmetic (KIR change 47,
`Ev.tmaWrap`, `unknownStore`) refutes `Ok` with no certain counterexample of its own: its
tensor's holes and duplicates are left out (`unknownTensors`), with a `not decided` line
(`unknownUndecided`).

Notes (no effect on the verdict): gatomic/tma_reduce elements outside the intended region
(harmless only if the reduced values are zero there) and output tensors opted out with
`unchecked`. Plain writes outside the segment of their work item are P0-1.

P0-3 covers the inputs that set no elision flag (`Input.elisions`); on the others the same
violations and notes are P0-5's (MaskElision).

Elements are identified by their element offset (sum of coordinate x stride), so two
writes collide exactly when they hit the same memory. A written tensor that is a view of
another one on an input (KIR change 31, `Input.views`: a TMA descriptor over the buffer a
pointer argument also writes) counts as that tensor: its element o is the tensor's element
o + k, and it needs no intended region of its own, so "exactly once" holds across both.
A view the input names `unchecked` (`Input.uncheckedViews`) counts the same way where it
writes the tensor's intended region; its plain stores elsewhere are not checked.

On an input with an out-of-bounds metadata load (P0-1) or an assumption that does not
hold (KIR `assume`) some role traces stop early; P0-3 is then undecided (Check.lean) and
only its certain counterexamples are listed (no holes: a stopped role might still write
them).
`Ok` counts per intended element (`targets`, `ledgers`: a map from every intended offset to its
plain-store count). The decision does not: `okIv` takes each target's intended offsets as
canonical intervals (`itargets`, built per dim from runs of coordinates) and the offsets the plain
stores write as intervals (`wIvs`: a pointer store's lane runs, a TMA store's box), and checks
that the written intervals, sorted, merge into the intended ones with no two overlapping
(KV/Ivs.lean `exactlyOnce`), so its cost grows with the number of runs and boxes, not of
elements; a target that part stores write (KIR change 48) is decided per element, alone
(`targetOkElems`). `okIv_eq` proves it decides `Ok`.
-/
import Std.Data.HashSet
import KV.Ivs
import KV.Spec.Common

namespace KV.Coverage

/-- The intended region of one output tensor: (offset, row) of every element, and the set
of offsets. -/
structure Target where
  t : Nat
  elems : Array (Int × Int)
  set : Std.HashSet Int
  deriving Inhabited

/-- Rows of the intended region (`none` for the `unchecked` opt-out). -/
def intendedRows (h : Host) (info : TensorInfo) : Intended → Option (Array Int)
  | .all => some (intRange 0 info.shape[info.rowDim]!)
  | .all_rows_of_segments =>
    let offs := (info.decl.segments.bind fun sg => h.tensorIdx[sg.offsets]?.map (h.tensors[·]!.contents)).getD #[]
    some ((offs.zip (offs.extract 1)).flatMap fun (lo, hi) => intRange lo hi)
  | .rows rs => some (rs.toArray.flatMap fun (lo, hi) => intRange lo hi)
  | .unchecked => none

/-- Targets of every output tensor with an intended region. -/
def targets (h : Host) : Array Target :=
  h.input.intended_writes.toArray.filterMap fun (name, iw) => do
    let t ← h.tensorIdx[name]?
    let info := h.tensors[t]!
    let rows := dedup (← intendedRows h info iw)
    let coords := (Array.range info.rank).map fun d =>
      if d = info.rowDim then rows else intRange 0 info.shape[d]!
    let elems := info.cartesian coords
    pure { t, elems, set := Std.HashSet.ofArray (elems.map (·.1)) }

/-- The tensor `t` is a view of on this input, and the offset of its elements there (KIR
change 31). -/
def viewOf (h : Host) (t : Nat) : Option (Nat × Int) := do
  let (_, y, k) ← h.input.views.find? (·.1 == h.tensors[t]!.decl.name)
  let u ← h.tensorIdx[y]?
  pure (u, k)

/-- The input names output tensor `t` in `intended_writes` (with a region or `unchecked`), or
`t` is a view of another tensor on it (KIR change 31). -/
def HasIntent (h : Host) (t : TensorInfo) : Prop :=
  t.decl.role = .output →
    (h.input.intended_writes.any (·.1 == t.decl.name) || h.input.views.any (·.1 == t.decl.name)) = true

/-- KIR change 47: the tensor (the one it is a view of, KIR change 31, `viewOf`) of a plain store
of unknown footprint (`Ev.tmaWrap` of a `gstore`), whose elements are not known: no coverage
holds while it runs, and its tensor's holes and duplicates are no certain counterexamples
(`unknownTensors`). -/
def unknownStore (h : Host) (e : TEvent) : Option Nat :=
  match e.ev with
  | .tmaWrap _ _ _ t ev => if ev == "gstore" then some (((viewOf h t).map (·.1)).getD t) else none
  | _ => none

/-- Elements one event writes: (tensor, plain store?, (offset, row) pairs), those of a view in
the tensor it is a view of (`viewOf`). -/
def writes (h : Host) (e : TEvent) : Option (Nat × Bool × Array (Int × Int)) :=
  let lanes (t : Nat) (offs : Offs) := offs.mapArray fun o => (o, h.tensors[t]!.rowOf o)
  let moved (t : Nat) (xs : Array (Int × Int)) : Nat × Array (Int × Int) :=
    match viewOf h t with
    | some (u, k) => (u, xs.map fun x => (x.1 + k, h.tensors[u]!.rowOf (x.1 + k)))
    | none => (t, xs)
  match e.ev with
  | .gstore t offs => let m := moved t (lanes t offs); some (m.1, true, m.2)
  | .gpart t us n => let m := moved t (lanes t (h.partOffs t us n)); some (m.1, true, m.2)
  | .tmaStore t cs => let m := moved t (h.tensors[t]!.tmaElems cs); some (m.1, true, m.2)
  | .gatomic t offs => let m := moved t (lanes t offs); some (m.1, false, m.2)
  | .tmaReduce t cs => let m := moved t (h.tensors[t]!.tmaElems cs); some (m.1, false, m.2)
  | _ => none

/-- A plain store writes only intended elements of its tensor (if that has a target). -/
def WriteOk₀ (h : Host) (tgs : Array Target) (e : TEvent) : Prop :=
  match writes h e with
  | some (t, true, xs) =>
    match tgs.find? (·.t == t) with
    | some g => ∀ x ∈ xs, x.1 ∈ g.set
    | none => True
  | _ => True

instance (h : Host) (tgs : Array Target) (e : TEvent) : Decidable (WriteOk₀ h tgs e) := by
  unfold WriteOk₀
  split
  · split <;> infer_instance
  · infer_instance

/-- The plain store `e` (a part store too, KIR change 48) writes through a view the input
names `unchecked` (KIR change 31, `Input.uncheckedViews`). -/
def throughUncheckedView (h : Host) (e : TEvent) : Bool :=
  match e.ev with
  | .gstore v _ | .gpart v _ _ | .tmaStore v _ =>
    h.input.uncheckedViews.contains h.tensors[v]!.decl.name
  | _ => false

/-- A plain store writes only intended elements of its tensor (if that has a target), unless
it writes through a view the input names `unchecked`. -/
def WriteOk (h : Host) (tgs : Array Target) (e : TEvent) : Prop :=
  throughUncheckedView h e = true ∨ WriteOk₀ h tgs e

instance (h : Host) (tgs : Array Target) (e : TEvent) : Decidable (WriteOk h tgs e) := by
  unfold WriteOk; infer_instance

/-- Plain-store count of one intended element. -/
structure Count where
  plain : Nat
  /-- The first two writers, for messages. -/
  writers : Array String

structure Ledger where
  target : Target
  counts : Std.HashMap Int Count
  /-- KIR change 48: per intended element that part stores write, how often each of its
  bytes is written (an array of its `elem_bytes` counts); empty for a target no part store
  writes. -/
  parts : Std.HashMap Int (Array Nat) := {}

def Ledger.plain (L : Ledger) (x : Int) : Nat := (L.counts[x]?.map (·.plain)).getD 0

/-- Intended element `x` is written exactly once: by one plain store, or, where part stores
write it (KIR change 48), by no plain store and each of its bytes by exactly one part
store. -/
def Ledger.once (L : Ledger) (x : Int) : Prop :=
  match L.parts[x]? with
  | some bs => L.plain x = 0 ∧ ∀ b ∈ bs, b = 1
  | none => L.plain x = 1

instance (L : Ledger) (x : Int) : Decidable (L.once x) := by
  unfold Ledger.once; split <;> infer_instance

/-- `decide (L.once x)` (`onceB_iff`). -/
def Ledger.onceB (L : Ledger) (x : Int) : Bool :=
  match L.parts[x]? with
  | some bs => L.plain x == 0 && bs.all (· == 1)
  | none => L.plain x == 1

theorem Ledger.onceB_iff (L : Ledger) (x : Int) : L.onceB x = true ↔ L.once x := by
  unfold Ledger.onceB Ledger.once
  split <;> simp only [Bool.and_eq_true, beq_iff_eq, Array.all_eq_true']

/-- KIR change 48: per target, the byte counts of its intended elements that part stores
write, over all CTAs and roles (empty unless a part store writes the target's tensor). -/
def partCounts (r : Run) (tgs : Array Target) : Array (Std.HashMap Int (Array Nat)) :=
  r.forEvents (tgs.map fun _ => ({} : Std.HashMap Int (Array Nat))) fun acc _ _ e =>
    match e.ev, writes r.host e with
    | .gpart t0 us n, some (t, _, xs) =>
      match tgs.findIdx? (·.t == t) with
      | some i =>
        let g := tgs[i]!
        let eb := r.host.tensors[t0]!.decl.elem_bytes
        acc.modify i fun m => (us.toList.zip xs.toList).foldl (init := m) fun m (u, (o, _)) =>
          if !g.set.contains o then m
          else
            let lo := partLo eb n u
            let bs := m.getD o (Array.replicate eb 0)
            m.insert o ((List.range n).foldl (init := bs) fun bs j => bs.modify (lo + j) (· + 1))
      | none => acc
    | _, _ => acc

/-- Plain-store counts of the intended elements of every target, over all CTAs and roles
(part stores apart: `partCounts`). -/
def ledgers (r : Run) (tgs : Array Target) : Array Ledger :=
  let counts := r.forEvents (tgs.map fun _ => ({} : Std.HashMap Int Count)) fun acc pid role e =>
    match writes r.host e with
    | some (t, true, xs) =>
      if e.ev matches .gpart .. then acc else
      match tgs.findIdx? (·.t == t) with
      | some i =>
        let g := tgs[i]!
        let who := s!"{if e.loc.isEmpty then "?" else e.loc} ({r.host.roleCtx pid role})"
        acc.modify i fun m => xs.foldl (init := m) fun m (o, _) =>
          if !g.set.contains o then m
          else
            let c := m.getD o { plain := 0, writers := #[] }
            m.insert o { plain := c.plain + 1, writers := if c.writers.size < 2 then c.writers.push who else c.writers }
      | none => acc
    | _ => acc
  let parts := partCounts r tgs
  tgs.zipWith (fun target (counts, parts) => { target, counts, parts }) (counts.zip parts)

def OkWith (tgs : Array Target) (Ls : Array Ledger) (r : Run) : Prop :=
  (∀ t ∈ r.host.tensors, HasIntent r.host t) ∧
  (∀ L ∈ Ls, ∀ x ∈ L.target.elems, L.once x.1) ∧
  (∀ c ∈ r.ctas, ∀ t ∈ c.roles, ∀ e ∈ t.events, WriteOk r.host tgs e) ∧
  ∀ c ∈ r.ctas, ∀ t ∈ c.roles, ∀ e ∈ t.events, unknownStore r.host e = none

instance (tgs : Array Target) (Ls : Array Ledger) (r : Run) : Decidable (OkWith tgs Ls r) := by
  unfold OkWith HasIntent; infer_instance

/-- The coverage conditions on one run: P0-3's, or P0-5's on an input that sets an elision
flag. -/
def Ok (r : Run) : Prop :=
  let tgs := targets r.host
  OkWith tgs (ledgers r tgs) r

/-- Decides `Ok` computing the targets once. -/
def decideWith (tgs : Array Target) (r : Run) : Decidable (OkWith tgs (ledgers r tgs) r) := inferInstance

instance (r : Run) : Decidable (Ok r) := decideWith (targets r.host) r

/-- P0-3 on one run. -/
def Holds (r : Run) : Prop := r.elided = false → Ok r

instance (r : Run) : Decidable (Holds r) := by unfold Holds; infer_instance

instance (h : Host) (t : TensorInfo) : Decidable (HasIntent h t) := by
  unfold HasIntent; infer_instance

theorem decide_holds (r : Run) : decide (Holds r) = (r.elided || decide (Ok r)) := by
  rw [Bool.eq_iff_iff, decide_eq_true_iff]
  unfold Holds
  by_cases h : r.elided = true <;> simp [h]

/-! ## The intended offsets as intervals -/

/-- `TensorInfo.cartesian`'s offsets from the runs of coordinates `rs` of each dim, as intervals
(`pts_ivCartesian`). -/
def _root_.KV.TensorInfo.ivCartesian (t : TensorInfo) (rs : Array (Array Iv)) : Array Iv :=
  ivProd (rs.toList.zipIdx.map fun (r, d) => (r, t.strides[d]!))

theorem cartesian_fst (t : TensorInfo) : ∀ (L : List (Array Int × Nat)) (acc : Array (Int × Int)),
    (L.foldl (fun acc (cs, d) =>
        let s := t.strides[d]!
        acc.flatMap fun (off, row) => cs.map fun c => (off + c * s, if d = t.rowDim then c else row))
      acc).toList.map Prod.fst =
      (acc.toList.map Prod.fst).flatMap fun off =>
        (sumsOf (L.map fun (cs, d) => (cs.toList, t.strides[d]!))).map (off + ·)
  | [], acc => by simp [sumsOf]
  | (cs, d) :: L, acc => by
    rw [List.foldl_cons, cartesian_fst t L]
    simp only [Array.toList_flatMap, List.map_flatMap, Array.toList_map, List.map_map, List.flatMap_map,
      List.flatMap_assoc, List.map_cons, sumsOf]
    congr 1; funext x
    congr 1; funext c
    apply List.map_congr_left; intro y _
    simp only [Function.comp_def]
    omega

theorem pts_ivCartesian (t : TensorInfo) (rs : Array (Array Iv)) (cs : Array (Array Int))
    (hsz : rs.size = cs.size) (hrc : ∀ d (h1 : d < rs.size) (h2 : d < cs.size), ivsPts rs[d].toList = cs[d].toList) :
    ivsPts (t.ivCartesian rs).toList = (t.cartesian cs).toList.map Prod.fst := by
  rw [TensorInfo.ivCartesian, pts_ivProd, TensorInfo.cartesian, ← Array.foldl_toList, Array.toList_zipIdx,
    cartesian_fst]
  simp only [List.map_cons, List.map_nil, List.flatMap_cons, List.flatMap_nil, List.append_nil, Int.zero_add,
    List.map_id', List.map_map]
  congr 1
  apply List.ext_getElem
  · simp [hsz]
  · intro i h1 h2
    simp only [List.length_map, List.length_zipIdx, Array.length_toList] at h1 h2
    simp only [List.getElem_map, List.getElem_zipIdx, Function.comp_def, Array.getElem_toList]
    rw [hrc i h1 h2]

/-- Runs of `targets`' coordinates of each dim: the intended rows' runs on the row dim, else
`[0, extent)`. -/
def coordRuns (info : TensorInfo) (rows : Array Int) : Array (Array Iv) :=
  (Array.range info.rank).map fun d => if d = info.rowDim then toRuns rows else #[(0, info.shape[d]!)]

theorem pts_intRange (lo hi : Int) : (intRange lo hi).toList = Iv.pts (lo, hi) := by
  simp [intRange, Iv.pts]

/-- What `targets` reads off an `intended_writes` entry: the tensor, its info and its intended
rows (`targets_eq`). -/
def intent (h : Host) (x : String × Intended) : Option (Nat × TensorInfo × Array Int) := do
  let t ← h.tensorIdx[x.1]?
  let info := h.tensors[t]!
  let rows := dedup (← intendedRows h info x.2)
  pure (t, info, rows)

/-- The intents of the `intended_writes` entries that have a region, in order. -/
def intents (h : Host) : Array (Nat × TensorInfo × Array Int) := h.input.intended_writes.toArray.filterMap (intent h)

/-- `targets`' coordinates of each dim of an intent's tensor. -/
def intentCoords (b : Nat × TensorInfo × Array Int) : Array (Array Int) :=
  let (_, info, rows) := b
  (Array.range info.rank).map fun d => if d = info.rowDim then rows else intRange 0 info.shape[d]!

/-- `targets`' elements (offset, row) of an intent's tensor. -/
def intentElems (b : Nat × TensorInfo × Array Int) : Array (Int × Int) := b.2.1.cartesian (intentCoords b)

/-- `targets`' target of an intent. -/
def Target.ofIntent (b : Nat × TensorInfo × Array Int) : Target :=
  let elems := intentElems b
  { t := b.1, elems, set := Std.HashSet.ofArray (elems.map (·.1)) }

theorem targets_eq (h : Host) : targets h = (intents h).map Target.ofIntent := by
  rw [intents, Array.map_filterMap, targets]
  congr 1; funext x; obtain ⟨name, iw⟩ := x
  simp only [intent]
  cases h.tensorIdx[name]? <;> simp
  cases intendedRows _ _ _ <;> simp [Target.ofIntent, intentElems, intentCoords]

/-- The intended offsets of one output tensor as canonical intervals (`ITarget`s parallel
`targets`: `itargets_spec`). -/
structure ITarget where
  t : Nat
  ivs : Array Iv
  deriving Inhabited

/-- `Target.ofIntent`'s offsets as canonical intervals: per dim, the intended rows' runs or the
whole extent. -/
def ITarget.ofIntent (b : Nat × TensorInfo × Array Int) : ITarget :=
  let (t, info, rows) := b
  { t, ivs := canonize (info.ivCartesian (coordRuns info rows)) }

/-- The `ITarget` of every output tensor with an intended region. -/
def itargets (h : Host) : Array ITarget := (intents h).map ITarget.ofIntent

theorem ITarget.ofIntent_spec (b : Nat × TensorInfo × Array Int) :
    (ITarget.ofIntent b).t = (Target.ofIntent b).t ∧ Canon (ITarget.ofIntent b).ivs.toList ∧
      ∀ x, x ∈ ivsPts (ITarget.ofIntent b).ivs.toList ↔ x ∈ (Target.ofIntent b).set := by
  obtain ⟨t, info, rows⟩ := b
  refine ⟨rfl, (canonize_spec _).1, fun x => ?_⟩
  simp only [ITarget.ofIntent, Target.ofIntent, intentElems]
  rw [(canonize_spec _).2, Std.HashSet.mem_iff_contains, Std.HashSet.ofArray_eq_ofList,
    Std.HashSet.contains_ofList, List.contains_iff_mem, Array.toList_map,
    pts_ivCartesian info _ (intentCoords (t, info, rows)) (by simp [coordRuns, intentCoords])]
  intro d h1 h2
  simp only [coordRuns, intentCoords, Array.getElem_map, Array.getElem_range]
  split
  · exact pts_toRuns rows
  · simp [pts_intRange]

/-- The `ITarget`s parallel the targets: the same tensors, each with the canonical intervals of
the target's intended offsets. -/
theorem itargets_spec (h : Host) :
    (itargets h).size = (targets h).size ∧ ∀ i (h1 : i < (itargets h).size) (h2 : i < (targets h).size),
      (itargets h)[i].t = (targets h)[i].t ∧ Canon (itargets h)[i].ivs.toList ∧
        ∀ x, x ∈ ivsPts (itargets h)[i].ivs.toList ↔ x ∈ (targets h)[i].set := by
  refine ⟨by simp [targets_eq, itargets], fun i h1 h2 => ?_⟩
  have hb : i < (intents h).size := by simpa [itargets] using h1
  have e1 : (itargets h)[i] = ITarget.ofIntent ((intents h)[i]'hb) := by simp [itargets]
  have e2 : (targets h)[i] = Target.ofIntent ((intents h)[i]'hb) := by simp [targets_eq]
  rw [e1, e2]
  exact ITarget.ofIntent_spec _

/-! ## The plain stores' offsets as intervals -/

/-- `TensorInfo.boxCoords` as one run per dim. -/
def _root_.KV.TensorInfo.boxRuns (t : TensorInfo) (cs : Array Int) : Array (Array Iv) :=
  (cs.zip (t.shape.zip t.decl.box.toArray)).map fun (c, n, b) => #[(max 0 c, min n (c + b))]

theorem pts_tmaElems (t : TensorInfo) (cs : Array Int) :
    ivsPts (t.ivCartesian (t.boxRuns cs)).toList = (t.tmaElems cs).toList.map Prod.fst := by
  apply pts_ivCartesian
  · simp [TensorInfo.boxRuns, TensorInfo.boxCoords]
  · intro d h1 h2
    simp only [TensorInfo.boxRuns, TensorInfo.boxCoords, Array.getElem_map]
    simp [pts_intRange]

/-- The offsets the plain store `e` writes (`writes`) if its tensor, or the one it is a view of,
has the target of index `i` in `tgs`. -/
def evWritten (h : Host) (tgs : Array Target) (i : Nat) (e : TEvent) : List Int :=
  match writes h e with
  | some (t, true, xs) => if tgs.findIdx? (·.t == t) = some i then (xs.map (·.1)).toList else []
  | _ => []

/-- The event is a part store (KIR change 48). -/
def isPart (e : TEvent) : Bool := match e.ev with
  | .gpart .. => true
  | _ => false

/-- `evWritten` but for part stores (KIR change 48): the offsets `ledgers`' plain counts count. -/
def evPlain (h : Host) (tgs : Array Target) (i : Nat) (e : TEvent) : List Int :=
  if isPart e then [] else evWritten h tgs i e

/-- `acc` with the intervals of the offsets the plain store `e` writes if its tensor, or the one
it is a view of, is `itgs[i]`'s (`perm_evIvs₀`; part stores have none). -/
def evIvs₀ (h : Host) (itgs : Array ITarget) (i : Nat) (acc : Array Iv) (e : TEvent) : Array Iv :=
  match e.ev with
  | .gstore t offs =>
    let (u, k) := (viewOf h t).getD (t, 0)
    if itgs.findIdx? (·.t == u) = some i then offs.runs.foldl (fun acc r => runIvs acc r.start r.step r.len k) acc
    else acc
  | .tmaStore t cs =>
    let (u, k) := (viewOf h t).getD (t, 0)
    if itgs.findIdx? (·.t == u) = some i then
      let info := h.tensors[t]!
      (info.ivCartesian (info.boxRuns cs)).foldl (fun acc v => pushMerge acc (v.1 + k, v.2 + k)) acc
    else acc
  | _ => acc

theorem perm_offsIvs (offs : Offs) (k : Int) (acc : Array Iv) :
    (ivsPts (offs.runs.foldl (fun acc r => runIvs acc r.start r.step r.len k) acc).toList).Perm
      (ivsPts acc.toList ++ offs.toList.map (· + k)) := by
  suffices h : ∀ (l : List ORun) (acc : Array Iv),
      (ivsPts (l.foldl (fun acc r => runIvs acc r.start r.step r.len k) acc).toList).Perm
        (ivsPts acc.toList ++ (l.flatMap ORun.toList).map (· + k)) by
    simpa [← Array.foldl_toList, Offs.toList] using h offs.runs.toList acc
  intro l
  induction l with
  | nil => intro acc; simp
  | cons r l ih =>
    intro acc
    rw [List.foldl_cons]
    refine (ih _).trans ?_
    have := perm_runIvs acc r.start r.step r.len k
    simp only [List.flatMap_cons, List.map_append, ← List.append_assoc]
    exact List.Perm.append_right _ (by simpa [ORun.toList] using this)

theorem findIdx?_t_eq {itgs : Array ITarget} {tgs : Array Target} (ht : itgs.map (·.t) = tgs.map (·.t)) (u : Nat) :
    itgs.findIdx? (·.t == u) = tgs.findIdx? (·.t == u) := by
  have := congrArg (fun xs => xs.findIdx? (· == u)) ht
  simpa [Array.findIdx?_map, Function.comp_def] using this

theorem perm_evIvs₀ (h : Host) (itgs : Array ITarget) (tgs : Array Target) (ht : itgs.map (·.t) = tgs.map (·.t))
    (i : Nat) (acc : Array Iv) (e : TEvent) :
    (ivsPts (evIvs₀ h itgs i acc e).toList).Perm (ivsPts acc.toList ++ evPlain h tgs i e) := by
  obtain ⟨ev, loc, work⟩ := e
  cases ev <;> simp only [evIvs₀, evPlain, isPart, evWritten, writes] <;> try simp
  · -- tmaStore
    rename_i t cs
    rcases hv : viewOf h t with _ | ⟨u, k⟩ <;> simp only [Option.getD_none, Option.getD_some]
    · rw [findIdx?_t_eq ht]
      split
      · apply List.Perm.of_eq
        rw [pts_shiftOnce, pts_tmaElems]; simp
      · simp
    · rw [findIdx?_t_eq ht]
      split
      · apply List.Perm.of_eq
        rw [pts_shiftOnce, pts_tmaElems]; simp [Array.toList_map, List.map_map, Function.comp_def]
      · simp
  · -- gstore
    rename_i t offs
    rcases hv : viewOf h t with _ | ⟨u, k⟩ <;> simp only [Option.getD_none, Option.getD_some]
    · rw [findIdx?_t_eq ht]
      split
      · refine (perm_offsIvs offs 0 acc).trans (List.Perm.of_eq ?_)
        simp [Offs.toArray_eq, List.map_map, Function.comp_def]
      · simp
    · rw [findIdx?_t_eq ht]
      split
      · refine (perm_offsIvs offs k acc).trans (List.Perm.of_eq ?_)
        simp [Offs.toArray_eq, List.map_map, Function.comp_def]
      · simp

/-- `acc` with the intervals of the offsets the plain store `e` writes that count toward the
target `itgs[i]` (`perm_evIvs`): all of them, but for a store through an unchecked view (KIR
change 31) only their parts inside the target's intended intervals (`clipIv`). -/
def evIvs (h : Host) (itgs : Array ITarget) (i : Nat) (acc : Array Iv) (e : TEvent) : Array Iv :=
  if throughUncheckedView h e then
    (evIvs₀ h itgs i #[] e).foldl (fun acc w => acc ++ (clipIv itgs[i]!.ivs.toList w).toArray) acc
  else evIvs₀ h itgs i acc e

/-- The offsets of `evPlain` that count toward target `i`: a store through an unchecked view's
only where they lie in `S`, the intended set. -/
def evCounted (h : Host) (tgs : Array Target) (S : Int → Bool) (i : Nat) (e : TEvent) : List Int :=
  if throughUncheckedView h e then (evPlain h tgs i e).filter S else evPlain h tgs i e

theorem perm_evIvs (h : Host) (itgs : Array ITarget) (tgs : Array Target) (ht : itgs.map (·.t) = tgs.map (·.t))
    (i : Nat) (hI : Canon itgs[i]!.ivs.toList) (acc : Array Iv) (e : TEvent) :
    (ivsPts (evIvs h itgs i acc e).toList).Perm
      (ivsPts acc.toList ++ evCounted h tgs (fun x => decide (x ∈ ivsPts itgs[i]!.ivs.toList)) i e) := by
  unfold evIvs evCounted
  by_cases hu : throughUncheckedView h e = true
  · simp only [hu, ↓reduceIte]
    have hcat : ∀ (L : List Iv) (acc : Array Iv),
        (L.foldl (fun acc w => acc ++ (clipIv itgs[i]!.ivs.toList w).toArray) acc).toList =
          acc.toList ++ L.flatMap (clipIv itgs[i]!.ivs.toList) := by
      intro L
      induction L with
      | nil => intro acc; simp
      | cons w L ih => intro acc; rw [List.foldl_cons, ih]; simp
    rw [← Array.foldl_toList, hcat]
    have p0 := perm_evIvs₀ h itgs tgs ht i #[] e
    rw [List.perm_iff_count]
    intro x
    have h1 : (ivsPts (acc.toList ++ (evIvs₀ h itgs i #[] e).toList.flatMap (clipIv itgs[i]!.ivs.toList))).count x =
        (ivsPts acc.toList).count x + (if x ∈ ivsPts itgs[i]!.ivs.toList then
          (ivsPts (evIvs₀ h itgs i #[] e).toList).count x else 0) := by
      rw [show ivsPts (acc.toList ++ (evIvs₀ h itgs i #[] e).toList.flatMap (clipIv itgs[i]!.ivs.toList)) =
          ivsPts acc.toList ++ ivsPts ((evIvs₀ h itgs i #[] e).toList.flatMap (clipIv itgs[i]!.ivs.toList)) by
            simp [ivsPts], List.count_append, count_flatMap_clipIv _ hI]
    have h2 : (ivsPts (evIvs₀ h itgs i #[] e).toList).count x = (evPlain h tgs i e).count x := by
      have := p0.count_eq x
      simpa [ivsPts] using this
    rw [h1, h2, List.count_append]
    by_cases hx : x ∈ ivsPts itgs[i]!.ivs.toList
    · simp only [hx, ↓reduceIte]
      rw [List.count_filter (by simpa using hx)]
    · simp only [hx, ↓reduceIte]
      have h0 : ((evPlain h tgs i e).filter fun x => decide (x ∈ ivsPts itgs[i]!.ivs.toList)).count x = 0 :=
        List.count_eq_zero.mpr fun hm => hx (by simpa using (List.mem_filter.mp hm).2)
      rw [h0]
  · simp only [hu, Bool.false_eq_true, ↓reduceIte]
    exact perm_evIvs₀ h itgs tgs ht i acc e

/-- The events of `r`, CTA by CTA, role by role, in trace order (`Run.forEvents`' order). -/
def evList (r : Run) : List TEvent := r.ctas.toList.flatMap fun c => c.roles.toList.flatMap fun t => t.events.toList

/-- Every offset a plain store of `r` writes in the target of index `i` of `tgs`, with repeats. -/
def written (r : Run) (tgs : Array Target) (i : Nat) : List Int := (evList r).flatMap (evWritten r.host tgs i)

/-- `written` but for part stores (KIR change 48). -/
def writtenPlain (r : Run) (tgs : Array Target) (i : Nat) : List Int := (evList r).flatMap (evPlain r.host tgs i)

/-- The offsets that count toward target `i`'s coverage (`evCounted`), with repeats. -/
def counted (r : Run) (tgs : Array Target) (S : Int → Bool) (i : Nat) : List Int :=
  (evList r).flatMap (evCounted r.host tgs S i)

theorem perm_foldl_evIvs (h : Host) (itgs : Array ITarget) (tgs : Array Target)
    (ht : itgs.map (·.t) = tgs.map (·.t)) (i : Nat) (hI : Canon itgs[i]!.ivs.toList) : ∀ (l : List TEvent) (acc : Array Iv),
    (ivsPts (l.foldl (evIvs h itgs i) acc).toList).Perm
      (ivsPts acc.toList ++ l.flatMap (evCounted h tgs (fun x => decide (x ∈ ivsPts itgs[i]!.ivs.toList)) i))
  | [], acc => by simp
  | e :: l, acc => by
    rw [List.foldl_cons]
    refine (perm_foldl_evIvs h itgs tgs ht i hI l _).trans ?_
    rw [List.flatMap_cons, ← List.append_assoc]
    exact List.Perm.append_right _ (perm_evIvs h itgs tgs ht i hI acc e)

/-- The intervals of the offsets the plain stores of CTA `c` write in the target `itgs[i]`, sorted
with touching neighbours joined (`coalesce`): a CTA's stores often tile whole rows and row blocks
in pieces no event writes alone, so the run's sort and sweeps see few intervals. -/
def ctaIvs (h : Host) (itgs : Array ITarget) (i : Nat) (c : CtaTrace) : Array Iv :=
  coalesce (c.roles.foldl (fun acc t => t.events.foldl (evIvs h itgs i) acc) #[])

/-- The intervals of the offsets the plain stores of `r` write in the target `itgs[i]`, the CTAs
in parallel (`perm_wIvs`). -/
def wIvs (r : Run) (itgs : Array ITarget) (i : Nat) : Array Iv :=
  (parMap (ctaIvs r.host itgs i) r.ctas).foldl (· ++ ·) #[]

theorem perm_flatMap {α β : Type} {f g : α → List β} : ∀ {l : List α}, (∀ a ∈ l, (f a).Perm (g a)) →
    (l.flatMap f).Perm (l.flatMap g)
  | [], _ => List.Perm.refl _
  | a :: l, h => by
    simp only [List.flatMap_cons]
    exact List.Perm.append (h a (by simp)) (perm_flatMap fun b hb => h b (List.mem_cons_of_mem _ hb))

theorem perm_wIvs (r : Run) (itgs : Array ITarget) (tgs : Array Target) (ht : itgs.map (·.t) = tgs.map (·.t))
    (i : Nat) (hI : Canon itgs[i]!.ivs.toList) :
    (ivsPts (wIvs r itgs i).toList).Perm (counted r tgs (fun x => decide (x ∈ ivsPts itgs[i]!.ivs.toList)) i) := by
  have cat : ∀ (l : List (Array Iv)) (acc : Array Iv),
      (l.foldl (· ++ ·) acc).toList = acc.toList ++ l.flatMap Array.toList := by
    intro l; induction l with
    | nil => intro acc; simp
    | cons a l ih => intro acc; rw [List.foldl_cons, ih]; simp
  have e1 : ivsPts (wIvs r itgs i).toList = r.ctas.toList.flatMap fun c => ivsPts (ctaIvs r.host itgs i c).toList := by
    rw [wIvs, parMap_eq, ← Array.foldl_toList, cat, Array.toList_map]
    simp [ivsPts, List.flatMap_assoc, List.flatMap_map]
  have e2 : counted r tgs (fun x => decide (x ∈ ivsPts itgs[i]!.ivs.toList)) i = r.ctas.toList.flatMap fun c =>
      (c.roles.toList.flatMap fun t => t.events.toList).flatMap
        (evCounted r.host tgs (fun x => decide (x ∈ ivsPts itgs[i]!.ivs.toList)) i) := by
    simp [counted, evList, List.flatMap_assoc]
  rw [e1, e2]
  refine perm_flatMap fun c _ => ?_
  have := perm_foldl_evIvs r.host itgs tgs ht i hI (c.roles.toList.flatMap fun t => t.events.toList) #[]
  simp only [List.foldl_flatMap, Array.foldl_toList, ivsPts_nil, List.nil_append] at this
  refine (perm_coalesce _).trans ?_
  simpa [← Array.foldl_toList] using this

/-! ## The plain-store ledgers count the written offsets -/

/-- `Ledger.plain` of a ledger's map. -/
def plainOf (m : Std.HashMap Int Count) (x : Int) : Nat := (m[x]?.map (·.plain)).getD 0

/-- The triples `Run.forEvents` folds over: each event of `evList r` with its CTA and role. -/
def evTriples (r : Run) : List ((Nat × Nat × Nat) × Nat × TEvent) :=
  r.ctas.toList.flatMap fun c => c.roles.toList.flatMap fun t => t.events.toList.map fun e => (c.pid, t.role, e)

theorem forEvents_eq {α : Type} (r : Run) (init : α) (f : α → Nat × Nat × Nat → Nat → TEvent → α) :
    r.forEvents init f = (evTriples r).foldl (fun acc x => f acc x.1 x.2.1 x.2.2) init := by
  simp [Run.forEvents, evTriples, List.foldl_flatMap, List.foldl_map, ← Array.foldl_toList]

/-- Component `i` of a fold whose steps change component `i` only through `g`. -/
theorem forEvents_component {β : Type} [Inhabited β] (r : Run) (init : Array β)
    (f : Array β → Nat × Nat × Nat → Nat → TEvent → Array β) (g : β → Nat × Nat × Nat → Nat → TEvent → β)
    (i : Nat) (hi : i < init.size)
    (hf : ∀ acc pid role e, i < acc.size → (f acc pid role e).size = acc.size ∧ (f acc pid role e)[i]! = g acc[i]! pid role e) :
    (r.forEvents init f)[i]! = r.forEvents init[i]! g := by
  rw [forEvents_eq, forEvents_eq]
  suffices h : ∀ (L : List ((Nat × Nat × Nat) × Nat × TEvent)) (acc : Array β), i < acc.size →
      (L.foldl (fun acc x => f acc x.1 x.2.1 x.2.2) acc)[i]! = L.foldl (fun m x => g m x.1 x.2.1 x.2.2) acc[i]! from
    h _ init hi
  intro L
  induction L with
  | nil => intro acc _; rfl
  | cons x L ih =>
    intro acc hacc
    rw [List.foldl_cons, List.foldl_cons, ih _ (by rw [(hf acc _ _ _ hacc).1]; exact hacc), (hf acc _ _ _ hacc).2]

/-- An invariant of `Run.forEvents`' accumulator over the events folded so far. -/
theorem forEvents_inv {α : Type} (r : Run) (init : α) (f : α → Nat × Nat × Nat → Nat → TEvent → α)
    (P : α → List TEvent → Prop) (h0 : P init [])
    (hstep : ∀ acc pre pid role e, P acc pre → P (f acc pid role e) (pre ++ [e])) :
    P (r.forEvents init f) (evList r) := by
  have key : ∀ (L : List ((Nat × Nat × Nat) × Nat × TEvent)) (acc : α) (pre : List TEvent), P acc pre →
      P (L.foldl (fun acc x => f acc x.1 x.2.1 x.2.2) acc) (pre ++ L.map (·.2.2)) := by
    intro L
    induction L with
    | nil => intro acc pre hp; simpa using hp
    | cons x L ih =>
      intro acc pre hp
      rw [List.foldl_cons]
      have := ih _ _ (hstep acc pre x.1 x.2.1 x.2.2 hp)
      simpa using this
  have e1 := forEvents_eq r init f
  have e2 : (evTriples r).map (·.2.2) = evList r := by
    simp [evTriples, evList, List.map_flatMap, List.map_map, Function.comp_def]
  rw [e1, ← e2]
  simpa using key (evTriples r) init [] h0

theorem ledger_inner (set : Std.HashSet Int) (who : String) (x : Int) (hx : set.contains x = true) :
    ∀ (l : List (Int × Int)) (m : Std.HashMap Int Count),
      plainOf (l.foldl (fun m (y : Int × Int) =>
          if !set.contains y.1 then m
          else
            let c := m.getD y.1 { plain := 0, writers := #[] }
            m.insert y.1 { plain := c.plain + 1, writers := if c.writers.size < 2 then c.writers.push who else c.writers }) m) x =
        plainOf m x + (l.map (·.1)).count x
  | [], m => by simp
  | (o, row) :: l, m => by
    rw [List.foldl_cons, ledger_inner set who x hx l]
    simp only [List.map_cons, List.count_cons]
    by_cases ho : set.contains o = true
    · simp only [ho, Bool.not_true, Bool.false_eq_true, ↓reduceIte]
      by_cases hox : o = x
      · subst hox
        simp only [plainOf, Std.HashMap.getElem?_insert, beq_self_eq_true, ↓reduceIte, Option.map_some,
          Option.getD_some, Std.HashMap.getD_eq_getD_getElem?]
        cases m[o]? <;> simp <;> omega
      · have : (o == x) = false := by simpa using hox
        simp only [plainOf, Std.HashMap.getElem?_insert, this, Bool.false_eq_true, ↓reduceIte]
        simp
    · have hox : o ≠ x := fun e => ho (e ▸ hx)
      have : (o == x) = false := by simpa using hox
      simp only [Bool.not_eq_true] at ho
      simp [ho, this]

/-- `ledgers`' plain-count step (`ledgers_eq`). -/
def ledgerStep (r : Run) (tgs : Array Target) (acc : Array (Std.HashMap Int Count)) (pid : Nat × Nat × Nat)
    (role : Nat) (e : TEvent) : Array (Std.HashMap Int Count) :=
  match writes r.host e with
  | some (t, true, xs) =>
    if isPart e then acc else
    match tgs.findIdx? (·.t == t) with
    | some i =>
      let g := tgs[i]!
      let who := s!"{if e.loc.isEmpty then "?" else e.loc} ({r.host.roleCtx pid role})"
      acc.modify i fun m => xs.foldl (init := m) fun m (o, _) =>
        if !g.set.contains o then m
        else
          let c := m.getD o { plain := 0, writers := #[] }
          m.insert o { plain := c.plain + 1, writers := if c.writers.size < 2 then c.writers.push who else c.writers }
    | none => acc
  | _ => acc

/-- `partCounts`' step (`partCounts_eq`). -/
def partStep (r : Run) (tgs : Array Target) (acc : Array (Std.HashMap Int (Array Nat))) (_pid : Nat × Nat × Nat)
    (_role : Nat) (e : TEvent) : Array (Std.HashMap Int (Array Nat)) :=
  match e.ev, writes r.host e with
  | .gpart t0 us n, some (t, _, xs) =>
    match tgs.findIdx? (·.t == t) with
    | some i =>
      let g := tgs[i]!
      let eb := r.host.tensors[t0]!.decl.elem_bytes
      acc.modify i fun m => (us.toList.zip xs.toList).foldl (init := m) fun m (u, (o, _)) =>
        if !g.set.contains o then m
        else
          let lo := partLo eb n u
          let bs := m.getD o (Array.replicate eb 0)
          m.insert o ((List.range n).foldl (init := bs) fun bs j => bs.modify (lo + j) (· + 1))
    | none => acc
  | _, _ => acc

theorem partCounts_eq (r : Run) (tgs : Array Target) :
    partCounts r tgs = r.forEvents (tgs.map fun _ => ({} : Std.HashMap Int (Array Nat))) (partStep r tgs) := rfl

theorem ledgers_eq (r : Run) (tgs : Array Target) :
    ledgers r tgs = tgs.zipWith (fun target (counts, parts) => { target, counts, parts })
      ((r.forEvents (tgs.map fun _ => ({} : Std.HashMap Int Count)) (ledgerStep r tgs)).zip (partCounts r tgs)) := rfl

instance : Inhabited Ledger := ⟨{ target := default, counts := {} }⟩

theorem countsFold_size (r : Run) (tgs : Array Target) :
    (r.forEvents (tgs.map fun _ => ({} : Std.HashMap Int Count)) (ledgerStep r tgs)).size = tgs.size := by
  let Q : Array (Std.HashMap Int Count) → List TEvent → Prop := fun acc _ => acc.size = tgs.size
  have : Q (r.forEvents (tgs.map fun _ => ({} : Std.HashMap Int Count)) (ledgerStep r tgs)) (evList r) := by
    apply forEvents_inv
    · show (tgs.map _).size = tgs.size; simp
    · intro acc pre pid role e hq
      show (ledgerStep r tgs acc pid role e).size = tgs.size
      unfold ledgerStep
      split
      · split
        · exact hq
        · split
          · simp only [Array.size_modify]; exact hq
          · exact hq
      · exact hq
  exact this

theorem partCounts_size (r : Run) (tgs : Array Target) : (partCounts r tgs).size = tgs.size := by
  let Q : Array (Std.HashMap Int (Array Nat)) → List TEvent → Prop := fun acc _ => acc.size = tgs.size
  have : Q (r.forEvents (tgs.map fun _ => ({} : Std.HashMap Int (Array Nat))) (partStep r tgs)) (evList r) := by
    apply forEvents_inv
    · show (tgs.map _).size = tgs.size; simp
    · intro acc pre pid role e hq
      show (partStep r tgs acc pid role e).size = tgs.size
      unfold partStep
      split
      · split
        · simp only [Array.size_modify]; exact hq
        · exact hq
      · exact hq
  exact this

/-- The plain-store ledgers count every written offset of their target (part stores apart):
`Ledger.plain` is the offset's count in `writtenPlain`; their byte counts are `partCounts`'. -/
theorem ledgers_spec (r : Run) (tgs : Array Target) :
    (ledgers r tgs).size = tgs.size ∧ ∀ i (h1 : i < (ledgers r tgs).size) (h2 : i < tgs.size),
      (ledgers r tgs)[i].target = tgs[i] ∧ (ledgers r tgs)[i].parts = (partCounts r tgs)[i]! ∧
        ∀ x, tgs[i].set.contains x = true → (ledgers r tgs)[i].plain x = (writtenPlain r tgs i).count x := by
  let P : Array (Std.HashMap Int Count) → List TEvent → Prop := fun acc pre =>
    acc.size = tgs.size ∧ ∀ i (hi : i < tgs.size) x, tgs[i].set.contains x = true →
      plainOf acc[i]! x = (pre.flatMap (evPlain r.host tgs i)).count x
  have hP : P (r.forEvents (tgs.map fun _ => ({} : Std.HashMap Int Count)) (ledgerStep r tgs)) (evList r) := by
    apply forEvents_inv
    · refine ⟨by simp, fun i hi x _ => ?_⟩
      simp [plainOf, getElem!_pos (tgs.map fun _ => ({} : Std.HashMap Int Count)) i (by simpa using hi)]
    · intro acc pre pid role e ⟨hs, hc⟩
      show (ledgerStep r tgs acc pid role e).size = tgs.size ∧ ∀ i (hi : i < tgs.size) x,
        tgs[i].set.contains x = true →
          plainOf (ledgerStep r tgs acc pid role e)[i]! x = ((pre ++ [e]).flatMap (evPlain r.host tgs i)).count x
      simp only [List.flatMap_append, List.flatMap_cons, List.flatMap_nil, List.append_nil, List.count_append]
      have hnone : ∀ i, (∀ t xs, writes r.host e = some (t, true, xs) → isPart e = true ∨
          tgs.findIdx? (·.t == t) ≠ some i) → evPlain r.host tgs i e = [] := by
        intro i H
        unfold evPlain
        by_cases hg : isPart e = true
        · simp [hg]
        · simp only [hg, Bool.false_eq_true, ↓reduceIte]
          unfold evWritten
          split
          · rename_i t xs hw
            rcases H t xs hw with h | h
            · exact absurd h hg
            · simp [h]
          · rfl
      unfold ledgerStep
      split
      · rename_i t xs hw
        split
        · rename_i hg
          refine ⟨hs, fun i hi x hx => ?_⟩
          rw [hc i hi x hx, hnone i (fun t' xs' hw' => Or.inl hg)]
          simp
        · rename_i hg
          split
          · rename_i j hj
            have hjs : j < tgs.size := (Array.findIdx?_eq_some_iff_getElem.mp hj).1
            refine ⟨by simp [hs], fun i hi x hx => ?_⟩
            have hia : i < acc.size := by omega
            rw [getElem!_pos _ i (by simpa using hia), Array.getElem_modify]
            by_cases hji : j = i
            · subst hji
              simp only [↓reduceIte]
              have e1 : tgs[j]! = tgs[j] := getElem!_pos tgs j hjs
              simp only [e1]
              have := ledger_inner tgs[j].set
                s!"{if e.loc.isEmpty then "?" else e.loc} ({r.host.roleCtx pid role})" x hx xs.toList acc[j]
              simp only [Array.foldl_toList] at this
              rw [this, ← getElem!_pos acc j hia, hc j hi x hx]
              simp [evPlain, hg, evWritten, hw, hj]
            · simp only [hji, ↓reduceIte]
              rw [← getElem!_pos acc i hia, hc i hi x hx]
              simp [evPlain, hg, evWritten, hw, hj, hji]
          · rename_i hj
            refine ⟨hs, fun i hi x hx => ?_⟩
            rw [hc i hi x hx, hnone i (fun t' xs' hw' => by rw [hw] at hw'; cases hw'; exact Or.inr (by simp [hj]))]
            simp
      · rename_i hw
        refine ⟨hs, fun i hi x hx => ?_⟩
        rw [hc i hi x hx, hnone i (fun t xs hw' => absurd hw' (hw t xs))]
        simp
  obtain ⟨hs, hc⟩ := hP
  rw [ledgers_eq]
  have hps := partCounts_size r tgs
  refine ⟨by simp [Array.size_zipWith, hs, hps], fun i h1 h2 => ⟨by simp, ?_, fun x hx => ?_⟩⟩
  · simp only [Array.getElem_zipWith, Array.getElem_zip]
    rw [getElem!_pos _ i (by omega)]
  · have := hc i h2 x hx
    simp only [Array.getElem_zipWith, Array.getElem_zip, Ledger.plain]
    rw [show writtenPlain r tgs i = (evList r).flatMap (evPlain r.host tgs i) from rfl, ← this, plainOf,
      getElem!_pos _ i (by omega)]

/-! ## Targets without part stores (KIR change 48) -/

/-- The target index of a part store `e`'s tensor (or the tensor it is a view of) in `tgs`. -/
def partTarget (h : Host) (tgs : Array Target) (e : TEvent) : Option Nat :=
  match e.ev, writes h e with
  | .gpart .., some (t, _, _) => tgs.findIdx? (·.t == t)
  | _, _ => none

/-- A target no part store writes has no byte counts. -/
theorem partCounts_empty (r : Run) (tgs : Array Target) (i : Nat) (hi : i < tgs.size)
    (hfree : ∀ e ∈ evList r, partTarget r.host tgs e ≠ some i) :
    (partCounts r tgs)[i]! = {} := by
  let Q : Array (Std.HashMap Int (Array Nat)) → List TEvent → Prop := fun acc pre =>
    (∀ e ∈ pre, partTarget r.host tgs e ≠ some i) → acc.size = tgs.size ∧ acc[i]! = {}
  have : Q (r.forEvents (tgs.map fun _ => ({} : Std.HashMap Int (Array Nat))) (partStep r tgs)) (evList r) := by
    apply forEvents_inv
    · intro _
      refine ⟨by simp, ?_⟩
      rw [getElem!_pos _ i (by simpa using hi)]; simp
    · intro acc pre pid role e hq hpre
      obtain ⟨hs, hc⟩ := hq fun e' he' => hpre e' (List.mem_append_left _ he')
      have he : partTarget r.host tgs e ≠ some i := hpre e (by simp)
      show (partStep r tgs acc pid role e).size = tgs.size ∧ (partStep r tgs acc pid role e)[i]! = {}
      unfold partStep
      split
      · rename_i t0 us n t b xs hev hw
        split
        · rename_i j hj
          have hji : j ≠ i := by
            intro hji; subst hji; apply he; simp [partTarget, hev, hw, hj]
          refine ⟨by simp [hs], ?_⟩
          rw [getElem!_pos _ i (by simp; omega), Array.getElem_modify]
          simp only [hji, ↓reduceIte]
          rw [← getElem!_pos acc i (by omega), hc]
        · exact ⟨hs, hc⟩
      · exact ⟨hs, hc⟩
  rw [partCounts_eq]
  exact (this hfree).2

/-- A plain store writes a target no part store writes as it writes it with full elements. -/
theorem evWritten_eq_evPlain (h : Host) (tgs : Array Target) (i : Nat) (e : TEvent)
    (he : partTarget h tgs e ≠ some i) : evWritten h tgs i e = evPlain h tgs i e := by
  unfold evPlain
  split
  · rename_i hg
    unfold evWritten
    split
    · rename_i t xs hw
      have : tgs.findIdx? (·.t == t) ≠ some i := by
        intro hf; apply he
        obtain ⟨ev, loc, work⟩ := e
        cases ev <;> simp_all [partTarget, isPart]
      simp [this]
    · rfl
  · rfl

/-! ## One target's ledger (KIR change 48: targets with part stores) -/

/-- `ledgerStep`'s change of target `i`'s map, with `tgt` (`tgs[i]`) and `itgs` for the indices. -/
def countStepAt (h : Host) (itgs : Array ITarget) (tgt : Target) (i : Nat) (m : Std.HashMap Int Count)
    (pid : Nat × Nat × Nat) (role : Nat) (e : TEvent) : Std.HashMap Int Count :=
  match writes h e with
  | some (t, true, xs) =>
    if isPart e then m else
    if itgs.findIdx? (·.t == t) = some i then
      let who := s!"{if e.loc.isEmpty then "?" else e.loc} ({h.roleCtx pid role})"
      xs.foldl (init := m) fun m (o, _) =>
        if !tgt.set.contains o then m
        else
          let c := m.getD o { plain := 0, writers := #[] }
          m.insert o { plain := c.plain + 1, writers := if c.writers.size < 2 then c.writers.push who else c.writers }
    else m
  | _ => m

/-- `partStep`'s change of target `i`'s map, with `tgt` (`tgs[i]`) and `itgs` for the indices. -/
def partStepAt (h : Host) (itgs : Array ITarget) (tgt : Target) (i : Nat) (m : Std.HashMap Int (Array Nat))
    (_pid : Nat × Nat × Nat) (_role : Nat) (e : TEvent) : Std.HashMap Int (Array Nat) :=
  match e.ev, writes h e with
  | .gpart t0 us n, some (t, _, xs) =>
    if itgs.findIdx? (·.t == t) = some i then
      let eb := h.tensors[t0]!.decl.elem_bytes
      (us.toList.zip xs.toList).foldl (init := m) fun m (u, (o, _)) =>
        if !tgt.set.contains o then m
        else
          let lo := partLo eb n u
          let bs := m.getD o (Array.replicate eb 0)
          m.insert o ((List.range n).foldl (init := bs) fun bs j => bs.modify (lo + j) (· + 1))
    else m
  | _, _ => m

/-- The ledger of target `tgt` (index `i`) alone, as `ledgers` computes it (`ledgerAt_eq`). -/
def ledgerAt (r : Run) (itgs : Array ITarget) (tgt : Target) (i : Nat) : Ledger :=
  { target := tgt, counts := r.forEvents {} (countStepAt r.host itgs tgt i),
    parts := r.forEvents {} (partStepAt r.host itgs tgt i) }

theorem ledgerAt_eq (r : Run) (itgs : Array ITarget) (tgs : Array Target) (ht : itgs.map (·.t) = tgs.map (·.t))
    (i : Nat) (hi : i < tgs.size) : ledgerAt r itgs tgs[i] i = (ledgers r tgs)[i]! := by
  have hc : (r.forEvents (tgs.map fun _ => ({} : Std.HashMap Int Count)) (ledgerStep r tgs))[i]! =
      r.forEvents {} (countStepAt r.host itgs tgs[i] i) := by
    have := forEvents_component r (tgs.map fun _ => ({} : Std.HashMap Int Count)) (ledgerStep r tgs)
      (countStepAt r.host itgs tgs[i] i) i (by simpa using hi) (fun acc pid role e hacc => by
        unfold ledgerStep countStepAt
        simp only [findIdx?_t_eq ht]
        split
        · rename_i t xs hw
          split
          · exact ⟨rfl, rfl⟩
          · split
            · rename_i j hj
              have hjs : j < tgs.size := (Array.findIdx?_eq_some_iff_getElem.mp hj).1
              refine ⟨by simp, ?_⟩
              rw [getElem!_pos _ i (by simpa using hacc), Array.getElem_modify, getElem!_pos acc i hacc]
              by_cases hji : j = i
              · subst hji; simp [getElem!_pos tgs j hjs, hj]
              · simp [hji, hj]
            · rename_i hj; simp [hj]
        · exact ⟨rfl, rfl⟩)
    rw [this, getElem!_pos _ i (by simpa using hi)]; simp
  have hp : (partCounts r tgs)[i]! = r.forEvents {} (partStepAt r.host itgs tgs[i] i) := by
    have := forEvents_component r (tgs.map fun _ => ({} : Std.HashMap Int (Array Nat))) (partStep r tgs)
      (partStepAt r.host itgs tgs[i] i) i (by simpa using hi) (fun acc pid role e hacc => by
        unfold partStep partStepAt
        simp only [findIdx?_t_eq ht]
        split
        · split
          · rename_i j hj
            have hjs : j < tgs.size := (Array.findIdx?_eq_some_iff_getElem.mp hj).1
            refine ⟨by simp, ?_⟩
            rw [getElem!_pos _ i (by simpa using hacc), Array.getElem_modify, getElem!_pos acc i hacc]
            by_cases hji : j = i
            · subst hji; simp [getElem!_pos tgs j hjs, hj]
            · simp [hji, hj]
          · rename_i hj; simp [hj]
        · exact ⟨rfl, rfl⟩)
    rw [partCounts_eq, this, getElem!_pos _ i (by simpa using hi)]; simp
  have hcs := countsFold_size r tgs
  have hps := partCounts_size r tgs
  have hs := (ledgers_spec r tgs).1
  have e : (ledgers r tgs)[i]! = ⟨tgs[i],
      (r.forEvents (tgs.map fun _ => ({} : Std.HashMap Int Count)) (ledgerStep r tgs))[i]!,
      (partCounts r tgs)[i]!⟩ := by
    rw [getElem!_pos _ i (by omega), getElem!_pos _ i (by omega), getElem!_pos (partCounts r tgs) i (by omega)]
    simp only [ledgers_eq, Array.getElem_zipWith, Array.getElem_zip]
  rw [e, hc, hp]
  rfl

/-! ## `Ok` over intervals -/

theorem find?_eq_some_iff_findIdx? {xs : Array Target} {p : Target → Bool} {g : Target} :
    xs.find? p = some g ↔ ∃ i, ∃ h : i < xs.size, xs.findIdx? p = some i ∧ xs[i] = g := by
  rw [Array.find?_eq_some_iff_getElem]
  constructor
  · rintro ⟨hp, i, h, rfl, hj⟩
    exact ⟨i, h, Array.findIdx?_eq_some_iff_getElem.mpr ⟨h, hp, fun j hji => by simpa using hj j hji⟩, rfl⟩
  · rintro ⟨i, h, hi, rfl⟩
    obtain ⟨_, hp, hj⟩ := Array.findIdx?_eq_some_iff_getElem.mp hi
    exact ⟨hp, i, h, rfl, fun j hji => by simpa using hj j hji⟩

/-- A plain store writes only intended elements iff each offset it writes in a target lies in
that target. -/
theorem writeOk₀_iff (h : Host) (tgs : Array Target) (e : TEvent) :
    WriteOk₀ h tgs e ↔ ∀ i (hi : i < tgs.size), ∀ x ∈ evWritten h tgs i e, x ∈ tgs[i].set := by
  unfold WriteOk₀ evWritten
  rcases hw : writes h e with _ | ⟨t, _ | _, xs⟩
  · simp
  · simp
  · simp only []
    cases hf : tgs.find? (·.t == t) with
    | none =>
      simp only [true_iff]
      intro i hi x hx
      split at hx
      · rename_i hfi
        have := find?_eq_some_iff_findIdx?.mpr ⟨i, hi, hfi, rfl⟩
        rw [hf] at this; simp at this
      · simp at hx
    | some g =>
      obtain ⟨j, hj, hfj, rfl⟩ := find?_eq_some_iff_findIdx?.mp hf
      constructor
      · intro H i hi x hx
        split at hx
        · rename_i hfi
          rw [hfj] at hfi; cases hfi
          simp only [Array.toList_map, List.mem_map, Array.mem_toList_iff] at hx
          obtain ⟨y, hy, rfl⟩ := hx
          exact H y hy
        · simp at hx
      · intro H y hy
        exact H j hj y.1 (by
          simp only [hfj, ↓reduceIte, Array.toList_map, List.mem_map, Array.mem_toList_iff]; exact ⟨y, hy, rfl⟩)

/-- The offsets a plain store `e` writes in target `i` that must lie in its intended region:
none for a store through an unchecked view (KIR change 31). -/
def evChecked (h : Host) (tgs : Array Target) (i : Nat) (e : TEvent) : List Int :=
  if throughUncheckedView h e then [] else evWritten h tgs i e

theorem writeOk_iff (h : Host) (tgs : Array Target) (e : TEvent) :
    WriteOk h tgs e ↔ ∀ i (hi : i < tgs.size), ∀ x ∈ evChecked h tgs i e, x ∈ tgs[i].set := by
  unfold WriteOk evChecked
  by_cases hu : throughUncheckedView h e = true
  · simp [hu]
  · simp only [hu, Bool.false_eq_true, false_or, ↓reduceIte]
    exact writeOk₀_iff h tgs e

/-- Every offset of target `i` that a plain store of `r` must write inside its intended region
(`evChecked`), with repeats. -/
def checked (r : Run) (tgs : Array Target) (i : Nat) : List Int := (evList r).flatMap (evChecked r.host tgs i)

theorem mem_evList {r : Run} {e : TEvent} : e ∈ evList r ↔ ∃ c ∈ r.ctas, ∃ t ∈ c.roles, e ∈ t.events := by
  simp [evList, List.mem_flatMap]

theorem writeOks_iff (r : Run) (tgs : Array Target) :
    (∀ c ∈ r.ctas, ∀ t ∈ c.roles, ∀ e ∈ t.events, WriteOk r.host tgs e) ↔
      ∀ i (hi : i < tgs.size), ∀ x ∈ checked r tgs i, x ∈ tgs[i].set := by
  constructor
  · intro H i hi x hx
    obtain ⟨e, he, hx⟩ := List.mem_flatMap.mp hx
    obtain ⟨c, hc, t, ht, he⟩ := mem_evList.mp he
    exact (writeOk_iff r.host tgs e).mp (H c hc t ht e he) i hi x hx
  · intro H c hc t ht e he
    exact (writeOk_iff r.host tgs e).mpr fun i hi x hx =>
      H i hi x (List.mem_flatMap.mpr ⟨e, mem_evList.mpr ⟨c, hc, t, ht, he⟩, hx⟩)

theorem mem_set_targets (h : Host) (i : Nat) (hi : i < (targets h).size) (x : Int) :
    x ∈ (targets h)[i].set ↔ ∃ y ∈ (targets h)[i].elems, y.1 = x := by
  have hb : i < (intents h).size := by simpa [targets_eq] using hi
  have e : (targets h)[i] = Target.ofIntent ((intents h)[i]'hb) := by simp [targets_eq]
  rw [e]
  generalize (intents h)[i]'hb = b
  simp only [Target.ofIntent]
  rw [Std.HashSet.mem_iff_contains, Std.HashSet.ofArray_eq_ofList, Std.HashSet.contains_ofList,
    List.contains_iff_mem]
  simp [Array.toList_map, List.mem_map]

/-- `Ok` per target: every intended offset is written exactly once (`Ledger.once`) and no other
offset is written but through unchecked views (`writeOks_iff`). -/
theorem ok_iff (r : Run) : Ok r ↔ (∀ t ∈ r.host.tensors, HasIntent r.host t) ∧
    (∀ i (hi : i < (targets r.host).size), (∀ x ∈ (targets r.host)[i].set, (ledgers r (targets r.host))[i]!.once x) ∧
      ∀ x ∈ checked r (targets r.host) i, x ∈ (targets r.host)[i].set) ∧
    ∀ c ∈ r.ctas, ∀ t ∈ c.roles, ∀ e ∈ t.events, unknownStore r.host e = none := by
  obtain ⟨hLs, hL⟩ := ledgers_spec r (targets r.host)
  show OkWith (targets r.host) (ledgers r (targets r.host)) r ↔ _
  unfold OkWith
  rw [writeOks_iff]
  apply and_congr Iff.rfl
  rw [← and_assoc]
  apply and_congr _ Iff.rfl
  constructor
  · rintro ⟨H2, H3⟩ i hi
    have hi1 : i < (ledgers r (targets r.host)).size := by omega
    refine ⟨fun x hx => ?_, H3 i hi⟩
    obtain ⟨y, hy, rfl⟩ := (mem_set_targets r.host i hi x).mp hx
    rw [getElem!_pos _ i hi1]
    exact H2 _ (Array.getElem_mem hi1) y (by rw [(hL i hi1 hi).1]; exact hy)
  · intro H
    refine ⟨fun L hL' y hy => ?_, fun i hi => (H i hi).2⟩
    obtain ⟨i, hi1, rfl⟩ := Array.getElem_of_mem hL'
    have hi2 : i < (targets r.host).size := by omega
    rw [(hL i hi1 hi2).1] at hy
    have := (H i hi2).1 y.1 ((mem_set_targets r.host i hi2 y.1).mpr ⟨y, hy, rfl⟩)
    rwa [getElem!_pos _ i hi1] at this

/-- `evWritten` with the targets' intervals `itgs` for the indices (`evWrittenI_eq`). -/
def evWrittenI (h : Host) (itgs : Array ITarget) (i : Nat) (e : TEvent) : List Int :=
  match writes h e with
  | some (t, true, xs) => if itgs.findIdx? (·.t == t) = some i then (xs.map (·.1)).toList else []
  | _ => []

theorem evWrittenI_eq (h : Host) (itgs : Array ITarget) (tgs : Array Target) (ht : itgs.map (·.t) = tgs.map (·.t))
    (i : Nat) (e : TEvent) : evWrittenI h itgs i e = evWritten h tgs i e := by
  unfold evWrittenI evWritten
  simp only [findIdx?_t_eq ht]

/-- `partTarget` with the targets' intervals `itgs` for the indices, read off the part store's
tensor without listing its elements (`partTargetI_eq`). -/
def partTargetI (h : Host) (itgs : Array ITarget) (e : TEvent) : Option Nat :=
  match e.ev with
  | .gpart t _ _ => itgs.findIdx? (·.t == ((viewOf h t).getD (t, 0)).1)
  | _ => none

theorem partTargetI_eq (h : Host) (itgs : Array ITarget) (tgs : Array Target) (ht : itgs.map (·.t) = tgs.map (·.t))
    (e : TEvent) : partTargetI h itgs e = partTarget h tgs e := by
  unfold partTargetI partTarget
  obtain ⟨ev, loc, work⟩ := e
  cases ev <;> simp only [writes]
  rename_i t us n
  rcases hv : viewOf h t with _ | ⟨u, k⟩ <;> simp [findIdx?_t_eq ht]

/-- `p` holds for every event of `r`, the CTAs in parallel (`allEvents_eq`). Specialized at each
call site, so that the CTAs' tasks make no closure per event. -/
@[specialize] def allEvents (r : Run) (p : TEvent → Bool) : Bool :=
  (parMap (fun c => c.roles.all fun rt => rt.events.all p) r.ctas).all id

theorem allEvents_eq (r : Run) (p : TEvent → Bool) :
    allEvents r p = r.ctas.all fun c => c.roles.all fun rt => rt.events.all p := by
  simp only [allEvents, parMap_eq, Array.all_map]
  rfl

/-- Target `i` of `r` as `ok_iff` states it, decided per element: the part of `Ok` for a target a
part store writes (KIR change 48), computed for that target alone (`ledgerAt`). -/
def targetOkElems (r : Run) (itgs : Array ITarget) (i : Nat) : Bool :=
  let tgt := Target.ofIntent (intents r.host)[i]!
  let L := ledgerAt r itgs tgt i
  tgt.elems.all (fun y => L.onceB y.1) &&
    allEvents r fun e => throughUncheckedView r.host e || (evWrittenI r.host itgs i e).all tgt.set.contains

/-- No part store writes target `i` (KIR change 48). -/
def partFree (r : Run) (itgs : Array ITarget) (i : Nat) : Bool :=
  allEvents r fun e => partTargetI r.host itgs e != some i

/-- Some event of `r` is a part store (KIR change 48). -/
def anyPart (r : Run) : Bool := !allEvents r fun e => !isPart e

/-- `partFree` of every target of `itgs` (`partFrees_eq`): all of them, without a pass per target,
when no event is a part store. -/
def partFrees (r : Run) (itgs : Array ITarget) : Array Bool :=
  if anyPart r then (Array.range itgs.size).map (partFree r itgs) else Array.replicate itgs.size true

/-- Per target `i` of `itgs`, the intervals of the offsets the plain stores of `r` write in it,
sorted by lower end. -/
def sortedWs (r : Run) (itgs : Array ITarget) : Array (Array Iv) :=
  (Array.range itgs.size).map fun i => sortIvs (wIvs r itgs i)

/-- `okIv` from the targets' intervals `itgs` (`itargets r.host`), the sorted written intervals
`ws` (`sortedWs r itgs`) and the targets no part store writes (`partFrees r itgs`), which the
report shares. -/
def okIvWith (itgs : Array ITarget) (ws : Array (Array Iv)) (pf : Array Bool) (r : Run) : Bool :=
  (r.host.tensors.all fun t => decide (HasIntent r.host t)) &&
    ((Array.range itgs.size).all fun i =>
      if pf[i]! then mergesTo ws[i]! itgs[i]!.ivs else targetOkElems r itgs i) &&
    allEvents r fun e => (unknownStore r.host e).isNone

/-- `decide (Ok r)` over intervals (`okIv_eq`): every output tensor has an intent, and for each
target the intervals of the offsets the plain stores write hold every intended offset once and no
other offset (`exactlyOnce`): a pass over the events and a sort of the intervals per target
instead of a count per intended element; a target that part stores write (KIR change 48) per
element (`targetOkElems`). -/
def okIv (r : Run) : Bool :=
  let itgs := itargets r.host
  okIvWith itgs (sortedWs r itgs) (partFrees r itgs) r

theorem all_events_iff (r : Run) (p : TEvent → Bool) :
    (r.ctas.all fun c => c.roles.all fun rt => rt.events.all p) = true ↔ ∀ e ∈ evList r, p e = true := by
  simp only [Array.all_eq_true', mem_evList]
  constructor
  · rintro H e ⟨c, hc, t, ht, he⟩; exact H c hc t ht e he
  · intro H c hc t ht e he; exact H e ⟨c, hc, t, ht, he⟩

theorem allEvents_iff (r : Run) (p : TEvent → Bool) : allEvents r p = true ↔ ∀ e ∈ evList r, p e = true := by
  rw [allEvents_eq, all_events_iff]

theorem partFrees_eq (r : Run) (itgs : Array ITarget) (i : Nat) (hi : i < itgs.size) :
    (partFrees r itgs)[i]! = partFree r itgs i := by
  unfold partFrees
  split
  · rw [getElem!_pos _ i (by simpa using hi)]
    simp
  · rename_i hp
    rw [getElem!_pos _ i (by simpa using hi), Array.getElem_replicate]
    symm
    rw [partFree, allEvents_iff]
    intro e he
    have := (allEvents_iff r _).mp (by simpa [anyPart] using hp) e he
    obtain ⟨ev, loc, work, who⟩ := e
    cases ev <;> simp_all [partTargetI, isPart]

theorem flatMap_congr_mem {α β : Type} {f g : α → List β} : ∀ {l : List α}, (∀ a ∈ l, f a = g a) →
    l.flatMap f = l.flatMap g
  | [], _ => rfl
  | a :: l, h => by
    simp only [List.flatMap_cons]
    rw [h a (by simp), flatMap_congr_mem fun b hb => h b (List.mem_cons_of_mem _ hb)]

theorem count_flatMap_congr {α : Type} {f g : α → List Int} (x : Int) : ∀ {l : List α},
    (∀ a ∈ l, (f a).count x = (g a).count x) → (l.flatMap f).count x = (l.flatMap g).count x
  | [], _ => rfl
  | a :: l, h => by
    simp only [List.flatMap_cons, List.count_append]
    rw [h a (by simp), count_flatMap_congr x fun b hb => h b (List.mem_cons_of_mem _ hb)]

/-- Every element of `S` once in `l` and nothing else in `l`: each count is `S`'s indicator. -/
theorem exactly_iff (l : List Int) (S : Int → Prop) [DecidablePred S] :
    ((∀ x, S x → l.count x = 1) ∧ ∀ x ∈ l, S x) ↔ ∀ x, l.count x = if S x then 1 else 0 := by
  constructor
  · rintro ⟨h1, h2⟩ x
    split
    · exact h1 x (by assumption)
    · rename_i hx; exact List.count_eq_zero.mpr fun hm => hx (h2 x hm)
  · intro h
    refine ⟨fun x hx => by simpa [hx] using h x, fun x hm => ?_⟩
    have := h x
    refine Classical.byContradiction fun hn => ?_
    simp only [hn, ↓reduceIte] at this
    have := List.count_pos_iff.mpr hm
    omega

theorem okIv_eq (r : Run) : okIv r = decide (Ok r) := by
  rw [Bool.eq_iff_iff, decide_eq_true_iff, ok_iff]
  obtain ⟨hsz, hspec⟩ := itargets_spec r.host
  have ht : (itargets r.host).map (·.t) = (targets r.host).map (·.t) := by
    apply Array.ext (by simp [hsz])
    intro i h1 h2
    simp only [Array.getElem_map]
    exact (hspec i (by simpa using h1) (by simpa using h2)).1
  have hw : ∀ i (hi : i < (itargets r.host).size),
      (sortedWs r (itargets r.host))[i]! = sortIvs (wIvs r (itargets r.host) i) := by
    intro i hi
    rw [getElem!_pos _ i (by simpa [sortedWs] using hi)]
    simp [sortedWs]
  have hpf : ∀ i (hi : i < (itargets r.host).size),
      (partFrees r (itargets r.host))[i]! = partFree r (itargets r.host) i := fun i hi =>
    partFrees_eq r _ i hi
  obtain ⟨hLs, hL⟩ := ledgers_spec r (targets r.host)
  -- one target: over intervals if no part store writes it, else per element
  have key : ∀ i (hi : i < (itargets r.host).size) (hi' : i < (targets r.host).size),
      (if partFree r (itargets r.host) i then mergesTo (sortedWs r (itargets r.host))[i]! (itargets r.host)[i]!.ivs
        else targetOkElems r (itargets r.host) i) = true ↔
      (∀ x ∈ (targets r.host)[i].set, (ledgers r (targets r.host))[i]!.once x) ∧
        ∀ x ∈ checked r (targets r.host) i, x ∈ (targets r.host)[i].set := by
    intro i hi hi'
    have hi1 : i < (ledgers r (targets r.host)).size := by omega
    have hI : Canon (itargets r.host)[i]!.ivs.toList := by
      rw [getElem!_pos _ i hi]; exact (hspec i hi hi').2.1
    have hS : ∀ x, x ∈ ivsPts (itargets r.host)[i]!.ivs.toList ↔ x ∈ (targets r.host)[i].set := by
      intro x; rw [getElem!_pos _ i hi]; exact (hspec i hi hi').2.2 x
    split
    · rename_i hpf
      have hfree : ∀ e ∈ evList r, partTarget r.host (targets r.host) e ≠ some i := by
        intro e he
        have := (allEvents_iff r _).mp hpf e he
        rw [partTargetI_eq _ _ _ ht] at this
        simpa using this
      have hpart : (ledgers r (targets r.host))[i]!.parts = {} := by
        rw [getElem!_pos _ i hi1, (hL i hi1 hi').2.1, partCounts_empty r _ i hi' hfree]
      have hin : ∀ x ∈ (targets r.host)[i].set,
          (counted r (targets r.host) (fun x => decide (x ∈ ivsPts (itargets r.host)[i]!.ivs.toList)) i).count x =
            (writtenPlain r (targets r.host) i).count x := by
        intro x hx
        have hm : x ∈ ivsPts (itargets r.host)[i]!.ivs.toList := (hS x).mpr hx
        refine count_flatMap_congr x fun e _ => ?_
        unfold evCounted
        by_cases hu : throughUncheckedView r.host e = true
        · simp only [hu, ↓reduceIte]
          exact List.count_filter (by simpa using hm)
        · simp only [hu, Bool.false_eq_true, ↓reduceIte]
      have hout : ∀ x, x ∉ (targets r.host)[i].set →
          (counted r (targets r.host) (fun x => decide (x ∈ ivsPts (itargets r.host)[i]!.ivs.toList)) i).count x =
            (checked r (targets r.host) i).count x := by
        intro x hx
        have hn : x ∉ ivsPts (itargets r.host)[i]!.ivs.toList := fun h => hx ((hS x).mp h)
        refine count_flatMap_congr x fun e he => ?_
        unfold evCounted evChecked
        by_cases hu : throughUncheckedView r.host e = true
        · simp only [hu, ↓reduceIte, List.count_nil]
          exact List.count_eq_zero.mpr fun hm => hn (by simpa using (List.mem_filter.mp hm).2)
        · simp only [hu, Bool.false_eq_true, ↓reduceIte]
          rw [evWritten_eq_evPlain _ _ _ _ (hfree e he)]
      have honce : ∀ x ∈ (targets r.host)[i].set, (ledgers r (targets r.host))[i]!.once x ↔
          (writtenPlain r (targets r.host) i).count x = 1 := by
        intro x hx
        simp only [Ledger.once, hpart, Std.HashMap.getElem?_empty]
        rw [getElem!_pos _ i hi1, (hL i hi1 hi').2.2 x (Std.HashSet.mem_iff_contains.mp hx)]
      have hperm := perm_wIvs r _ _ ht i hI
      rw [hw i hi, ← exactlyOnce, exactlyOnce_iff _ _ hI]
      constructor
      · intro H
        refine ⟨fun x hx => (honce x hx).mpr ?_, fun x hx => ?_⟩
        · rw [← hin x hx, ← hperm.count_eq x, H x]; simp [(hS x).mpr hx]
        · refine Classical.byContradiction fun hn => ?_
          have hn' : x ∉ ivsPts (itargets r.host)[i]!.ivs.toList := fun h => hn ((hS x).mp h)
          have h0 := H x
          rw [hperm.count_eq x, hout x hn] at h0
          simp only [hn', ↓reduceIte] at h0
          have := List.count_pos_iff.mpr hx
          omega
      · rintro ⟨h1, h2⟩ x
        rw [hperm.count_eq x]
        by_cases hx : x ∈ (targets r.host)[i].set
        · rw [hin x hx, (honce x hx).mp (h1 x hx)]; simp [(hS x).mpr hx]
        · have hn' : x ∉ ivsPts (itargets r.host)[i]!.ivs.toList := fun h => hx ((hS x).mp h)
          rw [hout x hx, List.count_eq_zero.mpr fun hm => hx (h2 x hm)]
          simp only [hn', ↓reduceIte]
    · have hb : i < (intents r.host).size := by simpa [itargets] using hi
      have htg : Target.ofIntent (intents r.host)[i]! = (targets r.host)[i] := by
        rw [getElem!_pos _ i hb]; simp [targets_eq]
      have hle : ledgerAt r (itargets r.host) (targets r.host)[i] i = (ledgers r (targets r.host))[i]! :=
        ledgerAt_eq r _ _ ht i hi'
      unfold targetOkElems
      simp only [htg, hle, Bool.and_eq_true]
      rw [allEvents_iff]
      apply and_congr
      · rw [Array.all_eq_true']
        constructor
        · intro H x hx
          obtain ⟨y, hy, rfl⟩ := (mem_set_targets r.host i hi' x).mp hx
          exact (Ledger.onceB_iff _ _).mp (H y hy)
        · intro H y hy
          exact (Ledger.onceB_iff _ _).mpr (H y.1 ((mem_set_targets r.host i hi' y.1).mpr ⟨y, hy, rfl⟩))
      · constructor
        · intro H x hx
          obtain ⟨e, he, hx⟩ := List.mem_flatMap.mp hx
          have H' := H e he
          unfold evChecked at hx
          by_cases hu : throughUncheckedView r.host e = true
          · simp [hu] at hx
          · simp only [hu, Bool.false_eq_true, ↓reduceIte] at hx
            simp only [hu, Bool.false_or, evWrittenI_eq _ _ _ ht, List.all_eq_true] at H'
            exact Std.HashSet.mem_iff_contains.mpr (H' x hx)
        · intro H e he
          by_cases hu : throughUncheckedView r.host e = true
          · simp [hu]
          · simp only [hu, Bool.false_or, evWrittenI_eq _ _ _ ht, List.all_eq_true]
            intro x hx
            exact Std.HashSet.mem_iff_contains.mp
              (H x (List.mem_flatMap.mpr ⟨e, he, by simp only [evChecked, hu, Bool.false_eq_true, ↓reduceIte]; exact hx⟩))
  unfold okIv okIvWith
  simp only [Bool.and_eq_true, and_assoc]
  apply and_congr
  · rw [Array.all_eq_true]
    simp only [decide_eq_true_eq]
    constructor
    · intro H t ht'
      obtain ⟨i, hi, rfl⟩ := Array.getElem_of_mem ht'
      exact H i hi
    · intro H i hi
      exact H _ (Array.getElem_mem hi)
  apply and_congr
  · rw [Array.all_eq_true]
    simp only [Array.size_range, Array.getElem_range]
    constructor
    · intro H i hi
      have := H i (by omega)
      rw [hpf i (by omega)] at this
      exact (key i (by omega) hi).mp this
    · intro H i hi
      rw [hpf i hi]
      exact (key i hi (by omega)).mpr (H i (by omega))
  · rw [allEvents_eq]
    simp only [Array.all_eq_true', Option.isNone_iff_eq_none]

/-! ## Counterexamples and notes -/

/-- Output tensors the input's `intended_writes` does not name (and that are no view). -/
def intentIssues (h : Host) : Array Issue :=
  (h.tensors.filter fun t => t.decl.role = .output && !h.input.intended_writes.any (·.1 == t.decl.name)
      && !h.input.views.any (·.1 == t.decl.name)).map fun t =>
    { loc := "", context := s!"tensor {t.decl.name}",
      msg := "output tensor without an intended_writes entry in this input: give its intended region, or \"unchecked\" to opt out of the coverage check" }

/-- The line of `n` intended elements of tensor `t` no plain store writes, in the rows `rows`. -/
def holeIssue (h : Host) (t n : Nat) (rows : String) : Issue :=
  { loc := "", context := s!"tensor {h.tensorName t}",
    msg := s!"{n} intended element(s) never written by a plain store: rows {rows}" }

/-- The line of `n` elements of tensor `t` written more than once, in the rows `rows`; the first
(offset `o`, row `row`) written `times` times, first by `writers`. -/
def dupIssue (h : Host) (t n : Nat) (rows : String) (o row : Int) (times : Nat) (writers : Array String) : Issue :=
  { loc := "", context := s!"tensor {h.tensorName t}",
    msg := s!"{n} element(s) written more than once by plain stores (rows {rows}); e.g. offset {o} (row {row}) {times} times, by {" and ".intercalate writers.toList}" }

/-- Intended elements no plain store writes (nor a part store: `partHoleIssues`). -/
def holeIssues (h : Host) (Ls : Array Ledger) : Array Issue :=
  Ls.filterMap fun L =>
    let miss := L.target.elems.filter fun (o, _) => L.plain o == 0 && !L.parts.contains o
    if miss.isEmpty then none
    else some (holeIssue h L.target.t miss.size (runs (dedup (miss.map (·.2)))))

/-- Intended elements written more than once. -/
def dupIssues (h : Host) (Ls : Array Ledger) : Array Issue :=
  Ls.filterMap fun L =>
    let dups := L.target.elems.filter fun (o, _) => L.plain o ≥ 2
    match dups[0]? with
    | none => none
    | some (o, row) =>
      let c := L.counts.getD o { plain := 0, writers := #[] }
      some (dupIssue h L.target.t dups.size (runs (dedup (dups.map (·.2)))) o row c.plain c.writers)

/-- KIR change 48: intended elements that part stores write with a byte they never write. -/
def partHoleIssues (h : Host) (Ls : Array Ledger) : Array Issue :=
  Ls.filterMap fun L =>
    let miss := L.target.elems.filter fun (o, _) =>
      L.plain o == 0 && ((L.parts[o]?.map (·.any (· == 0))).getD false)
    match miss[0]? with
    | none => none
    | some (o, row) =>
      let bs := L.parts.getD o #[]
      let never := ((List.range bs.size).filter fun j => bs[j]! == 0)
      some { loc := "", context := s!"tensor {h.tensorName L.target.t}",
             msg := s!"{miss.size} intended element(s) written in parts with byte(s) no store writes (rows {runs (dedup (miss.map (·.2)))}); e.g. offset {o} (row {row}): bytes {never} never written" }

/-- KIR change 48: intended elements that part stores write and a plain store writes too, or
one of whose bytes part stores write more than once. -/
def partDupIssues (h : Host) (Ls : Array Ledger) : Array Issue :=
  Ls.filterMap fun L =>
    let dups := L.target.elems.filter fun (o, _) =>
      match L.parts[o]? with
      | some bs => L.plain o ≥ 1 || bs.any (· ≥ 2)
      | none => false
    match dups[0]? with
    | none => none
    | some (o, row) =>
      let bs := L.parts.getD o #[]
      let twice := ((List.range bs.size).filter fun j => bs[j]! ≥ 2)
      let why := if L.plain o ≥ 1 then s!"written by {L.plain o} plain store(s) and by part stores"
        else s!"bytes {twice} written more than once by part stores"
      some { loc := "", context := s!"tensor {h.tensorName L.target.t}",
             msg := s!"{dups.size} element(s) written in parts more than once (rows {runs (dedup (dups.map (·.2)))}); e.g. offset {o} (row {row}) {why}" }

/-- Whether the event `e` writes with plain stores (`true`), reductions (`false`) or not at all. -/
def writeKind (e : TEvent) : Option Bool :=
  match e.ev with
  | .gstore .. | .gpart .. | .tmaStore .. => some true
  | .gatomic .. | .tmaReduce .. => some false
  | _ => none

/-- `outsideWrites` with `inside t`, the membership test of the intended region of tensor `t`
(`none`: no target). -/
def outsideWritesBy (h : Host) (inside : Nat → Option (Int → Bool)) (plain : Bool) (e : TEvent) : Array String :=
  if writeKind e != some plain || (plain && throughUncheckedView h e) then #[] else
  match writes h e with
  | some (t, p, xs) =>
    match inside t with
    | some mem =>
      let outside := xs.filter fun (o, _) => !mem o
      if p != plain || outside.isEmpty then #[]
      else
        -- (a view's write names the view and the tensor it is a view of, KIR change 31)
        let own := match e.ev with
          | .gstore v _ | .gpart v _ _ | .tmaStore v _ | .gatomic v _ | .tmaReduce v _ => v
          | _ => t
        let what := if own == t then h.tensorName t else s!"{h.tensorName own} (a view of {h.tensorName t})"
        -- a part store's lanes may write one element several times: its elements counted once
        let count := if e.ev matches .gpart .. then (dedup (outside.map (·.1))).size else outside.size
        let msg := s!"{e.ev.opName} {what}: {count} element(s) outside the intended region (rows {runs (dedup (outside.map (·.2)))})"
        #[if plain then msg else msg ++ "; harmless only if the reduction leaves the values there unchanged (e.g. it adds zero)"]
    | none => #[]
  | none => #[]

/-- Elements of the write event `e` outside the intended region of its tensor: plain stores
(`plain = true`, violations) or reductions (`plain = false`, notes). An event of the other kind
gives none (tested first: `writes` and the filter are per lane). -/
def outsideWrites (h : Host) (tgs : Array Target) (plain : Bool) (e : TEvent) : Array String :=
  outsideWritesBy h (fun t => (tgs.find? (·.t == t)).map fun g => g.set.contains) plain e

/-- `unknownTensors`' tensors of one CTA. -/
def unknownCta (h : Host) (c : CtaTrace) : Std.HashSet Nat :=
  c.roles.foldl (init := {}) fun s t => t.events.foldl (init := s) fun s e =>
    match unknownStore h e with
    | some u => s.insert u
    | none => s

/-- KIR change 47: the tensors plain stores of unknown footprint write (`unknownStore`), the CTAs in
parallel. -/
def unknownTensors (r : Run) : Std.HashSet Nat :=
  (parMap (unknownCta r.host) r.ctas).foldl (init := {}) fun s u => u.fold (init := s) fun s t => s.insert t

/-- The `not decided` lines of the tensors plain stores of unknown footprint write (KIR change
47), whose holes and duplicates the issues leave out. -/
def unknownUndecided (r : Run) : Array Issue :=
  ((unknownTensors r).toArray.qsort (· < ·)).map fun t =>
    { loc := "", context := s!"tensor {r.host.tensorName t}",
      msg := "not decided on this input: a plain store of this tensor has an unknown footprint (a TMA address computation wraps, KIR change 47), so which intended elements are written, and how often, is not known; the lines of this spec that are not `not decided` lines are certain counterexamples" }

/-- Why `OkWith tgs Ls r` fails (holes only if every role trace is complete; none of a tensor a
plain store of unknown footprint writes, `unknownTensors`). -/
def okIssuesWith (tgs : Array Target) (Ls : Array Ledger) (r : Run) : Array Issue :=
  let unk := unknownTensors r
  let Ls := Ls.filter fun L => !unk.contains L.target.t
  intentIssues r.host ++ (if r.complete then holeIssues r.host Ls ++ partHoleIssues r.host Ls else #[]) ++
    dupIssues r.host Ls ++ partDupIssues r.host Ls ++ r.collect (outsideWrites r.host tgs true)

/-- Why `Ok r` fails (holes only if every role trace is complete). -/
def okIssues (r : Run) : Array Issue :=
  let tgs := targets r.host
  okIssuesWith tgs (ledgers r tgs) r

/-- `collect` gives no line where `f` gives none for any event. -/
theorem collect_empty (r : Run) (f : TEvent → Array String) (H : ∀ e ∈ evList r, f e = #[]) :
    r.collect f = #[] := by
  rw [Run.collect_eq, Run.collectRef]
  let P : Array Issue → List TEvent → Prop := fun acc pre => (∀ e ∈ pre, f e = #[]) → acc = #[]
  have : P (r.forEvents #[] fun acc pid role e =>
      acc ++ (f e).map fun m => { loc := e.loc, context := r.host.roleCtx pid role, msg := m }) (evList r) :=
    forEvents_inv r #[] (fun acc pid role e =>
      acc ++ (f e).map fun m => { loc := e.loc, context := r.host.roleCtx pid role, msg := m }) P
      (fun _ => rfl) (fun acc pre pid role e hp hpre => by
        have h1 := hp fun e' he' => hpre e' (List.mem_append_left _ he')
        have h2 := hpre e (by simp)
        rw [h1, h2]; simp)
  exact this H

/-- A plain store that writes only intended elements (or writes through an unchecked view) has
no line outside the intended region. -/
theorem outsideWrites_of_writeOk (h : Host) (tgs : Array Target) (e : TEvent) (H : WriteOk h tgs e) :
    outsideWrites h tgs true e = #[] := by
  unfold outsideWrites outsideWritesBy
  rcases H with hu | H
  · simp [hu]
  · split
    · rfl
    · unfold WriteOk₀ at H
      split
      · rename_i t p xs hw
        rw [hw] at H
        split
        · rename_i mem hm
          rw [Option.map_eq_some_iff] at hm
          obtain ⟨g, hg, rfl⟩ := hm
          cases p with
          | false => simp
          | true =>
            simp only [hg] at H
            have : (xs.filter fun (x : Int × Int) => !g.set.contains x.1) = #[] := by
              rw [Array.filter_eq_empty_iff]
              intro x hx
              simp [Std.HashSet.mem_iff_contains.mp (H x hx)]
            simp [this]
        · rfl
      · rfl

/-- Where `OkWith tgs Ls r` holds, it has no counterexample line: the report leaves them out where
the shared decision holds (`SpecId.resultWith`), the same lines. -/
theorem okIssuesWith_of_ok (tgs : Array Target) (Ls : Array Ledger) (r : Run) (H : OkWith tgs Ls r) :
    okIssuesWith tgs Ls r = #[] := by
  obtain ⟨hI, hL, hW, _⟩ := H
  have hint : intentIssues r.host = #[] := by
    unfold intentIssues
    rw [Array.map_eq_empty_iff, Array.filter_eq_empty_iff]
    intro t ht
    have := hI t ht
    unfold HasIntent at this
    by_cases hr : t.decl.role = .output
    · have h2 := this hr
      simp only [Bool.or_eq_true] at h2
      rcases h2 with h2 | h2 <;> simp [hr, h2]
    · simp [hr]
  -- every ledger the lines read (those of `Ls`, some left out) writes its elements once
  have honce : ∀ L ∈ Ls, ∀ x ∈ L.target.elems, L.once x.1 := hL
  have hfilt : ∀ (Ls' : Array Ledger), (∀ L ∈ Ls', L ∈ Ls) →
      holeIssues r.host Ls' = #[] ∧ partHoleIssues r.host Ls' = #[] ∧ dupIssues r.host Ls' = #[] ∧
        partDupIssues r.host Ls' = #[] := by
    intro Ls' hsub
    have hx : ∀ L ∈ Ls', ∀ x ∈ L.target.elems, (match L.parts[x.1]? with
        | some bs => L.plain x.1 = 0 ∧ ∀ b ∈ bs, b = 1
        | none => L.plain x.1 = 1) := fun L hL x hx => honce L (hsub L hL) x hx
    refine ⟨?_, ?_, ?_, ?_⟩ <;>
      simp only [holeIssues, partHoleIssues, dupIssues, partDupIssues, Array.filterMap_eq_empty_iff] <;>
      intro L hL'
    · have : (L.target.elems.filter fun (o, _) => L.plain o == 0 && !L.parts.contains o) = #[] := by
        rw [Array.filter_eq_empty_iff]
        intro x hxe
        have := hx L hL' x hxe
        split at this
        · rename_i bs hb
          have : L.parts.contains x.1 = true := by
            rw [Std.HashMap.contains_eq_isSome_getElem?, hb]; rfl
          simp [this]
        · simp [this]
      simp [this]
    · have : (L.target.elems.filter fun (o, _) =>
          L.plain o == 0 && ((L.parts[o]?.map (·.any (· == 0))).getD false)) = #[] := by
        rw [Array.filter_eq_empty_iff]
        intro x hxe
        have := hx L hL' x hxe
        split at this
        · rename_i bs hb
          obtain ⟨_, hall⟩ := this
          have : bs.any (· == 0) = false := by
            rw [Array.any_eq_false]
            intro i hi
            simp [hall bs[i] (Array.getElem_mem hi)]
          simp [hb, this]
        · rename_i hb
          simp [hb]
      simp [this]
    · have : (L.target.elems.filter fun (o, _) => decide (L.plain o ≥ 2)) = #[] := by
        rw [Array.filter_eq_empty_iff]
        intro x hxe
        have := hx L hL' x hxe
        split at this
        · simp [this.1]
        · simp [this]
      simp [this]
    · have : (L.target.elems.filter fun (o, _) =>
          match L.parts[o]? with
          | some bs => decide (L.plain o ≥ 1) || bs.any (· ≥ 2)
          | none => false) = #[] := by
        rw [Array.filter_eq_empty_iff]
        intro x hxe
        have := hx L hL' x hxe
        split at this
        · rename_i bs hb
          obtain ⟨h0, hall⟩ := this
          have : bs.any (· ≥ 2) = false := by
            rw [Array.any_eq_false]
            intro i hi
            simp [hall bs[i] (Array.getElem_mem hi)]
          simp [hb, h0, this]
        · rename_i hb
          simp [hb]
      simp [this]
  obtain ⟨h1, h2, h3, h4⟩ := hfilt (Ls.filter fun L => !(unknownTensors r).contains L.target.t)
    (fun L hL => (Array.mem_filter.mp hL).1)
  have hout : r.collect (outsideWrites r.host tgs true) = #[] :=
    collect_empty r _ fun e he => by
      obtain ⟨c, hc, t, ht, he⟩ := mem_evList.mp he
      exact outsideWrites_of_writeOk r.host tgs e (hW c hc t ht e he)
  unfold okIssuesWith
  simp only [hint, h1, h2, h3, h4, hout]
  split <;> rfl

/-- Where `Ok r` holds, it has no counterexample line (`okIssuesWith_of_ok`). -/
theorem okIssues_of_ok (r : Run) (H : Ok r) : okIssues r = #[] :=
  okIssuesWith_of_ok _ _ r H

/-- Tensors opted out with `unchecked`, and reductions that leave the intended regions `tgs`
(`targets r.host`). -/
def okNotesWith (tgs : Array Target) (r : Run) : Array Issue :=
  let unchecked := r.host.input.intended_writes.toArray.filterMap fun (name, iw) =>
    if let .unchecked := iw then
      some { loc := "", context := s!"tensor {name}", msg := "intended_writes is \"unchecked\": its coverage is not checked" }
    else none
  unchecked ++ r.collect (outsideWrites r.host tgs false)

/-- Tensors opted out with `unchecked`, and reductions that leave the intended region. -/
def okNotes (r : Run) : Array Issue := okNotesWith (targets r.host) r

/-- Counterexamples of P0-3. -/
def issues (r : Run) : Array Issue := if r.elided then #[] else okIssues r

/-- Notes of P0-3. -/
def notes (r : Run) : Array Issue := if r.elided then #[] else okNotes r

/-! ## Counterexamples and notes from intervals

The report's lines of `okIssuesWith` / `okNotesWith` from the targets' intervals and the sorted
written intervals the decision computed (`Shared`), so a large output costs no per-element
structure there either. The self-check compares them with the per-element lines on every
fixture (lean/KV/SelfCheck.lean). A target's counts and rows are read off its intervals where
every intended offset is one element's (`ivLayout`); elsewhere its elements are listed. -/

/-- `x` lies in one of the canonical intervals `I` (binary search). -/
def memIvs (I : Array Iv) (x : Int) : Bool :=
  let k := go 0 I.size
  k > 0 && x < I[k - 1]!.2
where
  /-- The number of intervals whose lower end is at most `x`, searched in `[lo, hi)`. -/
  go (lo hi : Nat) : Nat :=
    if lo < hi then
      let mid := (lo + hi) / 2
      if I[mid]!.1 ≤ x then go (mid + 1) hi else go lo mid
    else lo
  termination_by hi - lo

/-- The integers `[lo, hi)` (nonempty) lie in one interval of the canonical intervals `I`. -/
def coveredIvs (I : Array Iv) (lo hi : Int) : Bool :=
  let k := memIvs.go I lo 0 I.size
  k > 0 && lo < I[k - 1]!.2 && hi ≤ I[k - 1]!.2

/-- `acc` with `v` appended, merged into the last interval if they overlap or touch (`acc`
canonical, `v` nonempty and starting at or after the last one's lower end). -/
def pushUnion (acc : Array Iv) (v : Iv) : Array Iv :=
  match acc.back? with
  | some (a, b) => if v.1 ≤ b then acc.pop.push (a, max b v.2) else acc.push v
  | none => acc.push v

/-- The union of the intervals `ws` (sorted by lower end), canonical. -/
def unionSorted (ws : Array Iv) : Array Iv :=
  ws.foldl (init := #[]) fun acc w => if w.2 ≤ w.1 then acc else pushUnion acc w

/-- The integers two or more of the intervals `ws` (sorted by lower end) hold, canonical: the
part of each interval below the furthest end of the ones before it. -/
def multi2 (ws : Array Iv) : Array Iv := Id.run do
  let mut out : Array Iv := #[]
  let mut reach : Option Int := none
  for w in ws do
    if w.1 < w.2 then
      match reach with
      | some m =>
        if w.1 < m then out := pushUnion out (w.1, min w.2 m)
        reach := some (max m w.2)
      | none => reach := some w.2
  return out

/-- `A ∩ B` of canonical intervals, canonical. -/
def interIvs (A B : Array Iv) : Array Iv := Id.run do
  let mut out : Array Iv := #[]
  let mut i := 0
  let mut j := 0
  while i < A.size && j < B.size do
    let (a, b) := A[i]!
    let (c, d) := B[j]!
    let lo := max a c
    let hi := min b d
    if lo < hi then out := out.push (lo, hi)
    if b ≤ d then i := i + 1 else j := j + 1
  return out

/-- `A \ U` of canonical intervals, canonical. -/
def diffIvs (A U : Array Iv) : Array Iv := Id.run do
  let mut out : Array Iv := #[]
  let mut j := 0
  for (a, b) in A do
    while j < U.size && U[j]!.2 ≤ a do j := j + 1
    let mut lo := a
    let mut k := j
    while k < U.size && U[k]!.1 < b do
      let (c, d) := U[k]!
      if lo < c then out := out.push (lo, c)
      lo := max lo d
      k := k + 1
    if lo < b then out := out.push (lo, b)
  return out

/-- The number of integers of the canonical intervals `A`. -/
def measure (A : Array Iv) : Nat := A.foldl (fun n (a, b) => n + (b - a).toNat) 0

/-- `runs` of the integers of the canonical intervals `rows`: their maximal runs are the
intervals. -/
def runsIv (rows : Array Iv) (max : Nat := 4) : String :=
  let shown := (rows.toList.take max).map fun (lo, hi) => s!"[{lo}, {hi})"
  " ".intercalate shown ++ (if rows.size > max then s!" ... ({rows.size} runs)" else "")

/-- What the report reads off a target's layout: its intended offsets apart from the row
coordinate (`others`, canonical: every sum over the other dims), the row stride and extent; `none`
unless every intended offset is one element's: the strides do not overlap (`TensorInfo.exact`) and
the intended rows lie inside the row extent. -/
structure IvLayout where
  others : Array Iv
  stride : Int
  extent : Int
  /-- The coordinate order of `cartesian` (dims in index order, the last fastest) is the order
  of the offsets: the strides of the dims with more than one coordinate decrease. -/
  ordered : Bool

def ivLayout (info : TensorInfo) (rows : Array Int) : Option IvLayout :=
  let n := info.shape[info.rowDim]!
  if info.exact && rows.all (fun r => 0 ≤ r && r < n) then
    let rs := (coordRuns info rows).set! info.rowDim #[(0, 1)]
    let big := ((info.shape.zip info.strides).filter (·.1 > 1)).map (·.2)
    let ordered := (big.zip (big.extract 1)).all fun (a, b) => a > b
    some { others := canonize (info.ivCartesian rs), stride := info.strides[info.rowDim]!, extent := n, ordered }
  else none

/-- The rows of the elements at the intended offsets `H` (canonical) of a target with layout `L`,
canonical; `none` if that takes more than `cap` interval pairs. -/
def IvLayout.rows (L : IvLayout) (H : Array Iv) (cap : Nat := 4000000) : Option (Array Iv) :=
  if H.isEmpty then some #[]
  else if L.extent ≤ 1 then some #[(0, 1)]
  else if H.size * L.others.size > cap then none
  else
    let s := L.stride
    let rs := H.foldl (init := #[]) fun acc (a, b) => L.others.foldl (init := acc) fun acc (q0, q1) =>
      -- the rows c with [c * s + q0, c * s + q1) meeting [a, b)
      let lo := max 0 ((a - q1) / s + 1)
      let hi := min L.extent ((b - q0 - 1) / s + 1)
      if lo < hi then acc.push (lo, hi) else acc
    some (canonize rs)

/-- How many times the plain store `e` writes offset `x` in target `itgs[i]`. -/
def hits (h : Host) (itgs : Array ITarget) (i : Nat) (x : Int) (e : TEvent) : Nat :=
  let pick (t : Nat) : Option Int :=
    let (u, k) := (viewOf h t).getD (t, 0)
    if itgs.findIdx? (·.t == u) = some i then some k else none
  match e.ev with
  | .gstore t offs =>
    match pick t with
    | some k => offs.runs.foldl (init := 0) fun n r =>
      let d := x - k - r.start
      if r.step == 0 then (if d == 0 then n + r.len else n)
      else if d % r.step == 0 && 0 ≤ d / r.step && d / r.step < r.len then n + 1 else n
    | none => 0
  | .tmaStore t cs =>
    match pick t with
    | some k =>
      let info := h.tensors[t]!
      (info.ivCartesian (info.boxRuns cs)).foldl (init := 0) fun n v =>
        if v.1 + k ≤ x && x < v.2 + k then n + 1 else n
    | none => 0
  | _ => 0

/-- The first two writes of offset `x` in target `itgs[i]`, as `ledgers` records them. -/
def firstWriters (r : Run) (itgs : Array ITarget) (i : Nat) (x : Int) : Array String := Id.run do
  let mut out : Array String := #[]
  for c in r.ctas do
    for t in c.roles do
      for e in t.events do
        let n := hits r.host itgs i x e
        if n > 0 then
          let who := s!"{if e.loc.isEmpty then "?" else e.loc} ({r.host.roleCtx c.pid t.role})"
          for _ in [0:n] do
            if out.size < 2 then out := out.push who
          if out.size ≥ 2 then return out
  return out

/-- The ledger of target `i` alone (`ledgerAt`), for the lines of a target part stores write. -/
def ledgerOf (r : Run) (itgs : Array ITarget) (i : Nat) : Ledger :=
  ledgerAt r itgs (Target.ofIntent (intents r.host)[i]!) i

/-- `holeIssues` from the targets' intervals `itgs` and the sorted written intervals `ws` (per
element for a target part stores write, KIR change 48). -/
def holeIssuesIv (r : Run) (itgs : Array ITarget) (ws : Array (Array Iv)) (pf : Array Bool) : Array Issue :=
  let its := intents r.host
  (Array.range itgs.size).filterMap fun i =>
    let g := itgs[i]!
    let H := diffIvs g.ivs (unionSorted ws[i]!)
    if !pf[i]! then (holeIssues r.host #[ledgerOf r itgs i])[0]?
    else if H.isEmpty then none
    else
      let (_, info, rows) := its[i]!
      let line : Nat × String :=
        match (ivLayout info rows).bind (·.rows H) with
        | some rs => (measure H, runsIv rs)
        | none =>
          let miss := (intentElems its[i]!).filter fun (o, _) => memIvs H o
          (miss.size, runs (dedup (miss.map (·.2))))
      some (holeIssue r.host g.t line.1 line.2)

/-- `dupIssues` from the targets' intervals `itgs` and the sorted written intervals `ws` (per
element for a target part stores write, KIR change 48). -/
def dupIssuesIv (r : Run) (itgs : Array ITarget) (ws : Array (Array Iv)) (pf : Array Bool) : Array Issue :=
  let its := intents r.host
  (Array.range itgs.size).filterMap fun i =>
    let g := itgs[i]!
    let w := ws[i]!
    let D := interIvs (multi2 w) g.ivs
    if !pf[i]! then (dupIssues r.host #[ledgerOf r itgs i])[0]?
    else if D.isEmpty then none
    else
      let (_, info, rows) := its[i]!
      let layout := ivLayout info rows
      -- the count, the rows, and the first element (in `cartesian` order) written twice
      let line : Option (Nat × String × Int × Int) := do
        let L ← layout
        if !L.ordered then none
        let rs ← L.rows D
        let o := D[0]!.1
        let row ← (L.rows #[(o, o + 1)]).bind (·[0]?)
        pure (measure D, runsIv rs, o, row.1)
      let (n, rowsStr, o, row) := line.getD <|
        let dups := (intentElems its[i]!).filter fun (o, _) => memIvs D o
        let (o, row) := dups[0]!
        (dups.size, runs (dedup (dups.map (·.2))), o, row)
      let times := w.foldl (init := 0) fun k v => if v.1 ≤ o && o < v.2 then k + 1 else k
      some (dupIssue r.host g.t n rowsStr o row times (firstWriters r itgs i o))

/-- The intended intervals of the target of tensor `t` (that of the tensor it is a view of) and the
view's offset, if it has one. -/
def ivTarget (h : Host) (itgs : Array ITarget) (t : Nat) : Option (Array Iv × Int) :=
  let (u, k) := (viewOf h t).getD (t, 0)
  (itgs.find? (·.t == u)).map fun g => (g.ivs, k)

/-- Every offset of `o` in tensor `t` lies in the intended intervals of its target (or it has
none). -/
def offsInside (h : Host) (itgs : Array ITarget) (t : Nat) (o : Offs) : Bool :=
  match ivTarget h itgs t with
  | some (I, k) => o.runs.all fun r =>
    if r.len == 0 then true
    else if r.step == 1 then coveredIvs I (r.start + k) (r.start + k + r.len)
    else if r.step == -1 then coveredIvs I (r.start + k + 1 - r.len) (r.start + k + 1)
    else r.all fun x => memIvs I (x + k)
  | none => true

/-- Every element of the TMA box at `cs` of tensor `t` lies in the intended intervals of its
target (or it has none). -/
def boxInside (h : Host) (itgs : Array ITarget) (t : Nat) (cs : Array Int) : Bool :=
  match ivTarget h itgs t with
  | some (I, k) =>
    let info := h.tensors[t]!
    (info.ivCartesian (info.boxRuns cs)).all fun v => v.2 ≤ v.1 || coveredIvs I (v.1 + k) (v.2 + k)
  | none => true

/-- Every offset the write event `e` writes lies in the intended intervals of its target (or it
has none). -/
def insideIv (h : Host) (itgs : Array ITarget) (e : TEvent) : Bool :=
  match e.ev with
  | .gstore t o | .gatomic t o => offsInside h itgs t o
  | .gpart t us n => offsInside h itgs t (h.partOffs t us n)
  | .tmaStore t cs | .tmaReduce t cs => boxInside h itgs t cs
  | _ => true

/-- `outsideWrites` with the targets' intervals `itgs`. -/
def outsideWritesIv (h : Host) (itgs : Array ITarget) (plain : Bool) (e : TEvent) : Array String :=
  if writeKind e != some plain || insideIv h itgs e then #[]
  else outsideWritesBy h (fun t => (itgs.find? (·.t == t)).map fun g => memIvs g.ivs) plain e

/-- `partHoleIssues` and `partDupIssues` (KIR change 48) of the targets part stores write, each
from its ledger alone. -/
def partIssuesIv (r : Run) (itgs : Array ITarget) (pf : Array Bool) (holes : Bool) : Array Issue :=
  (Array.range itgs.size).filterMap fun i =>
    if pf[i]! then none
    else
      let L := ledgerOf r itgs i
      (if holes then partHoleIssues r.host #[L] else partDupIssues r.host #[L])[0]?

/-- `okIssuesWith` from the targets' intervals and the sorted written intervals. -/
def okIssuesIv (itgs : Array ITarget) (ws : Array (Array Iv)) (pf : Array Bool) (r : Run) : Array Issue :=
  let unk := unknownTensors r
  let known (is : Array Issue) : Array Issue :=  -- (KIR change 47: `okIssuesWith`)
    if unk.isEmpty then is
    else is.filter fun i => !unk.toArray.any fun t => i.context == s!"tensor {r.host.tensorName t}"
  intentIssues r.host ++ known ((if r.complete then holeIssuesIv r itgs ws pf ++ partIssuesIv r itgs pf true else #[]) ++
    dupIssuesIv r itgs ws pf ++ partIssuesIv r itgs pf false) ++
    -- (the event's kind tested here, where `collect` is specialized: the other events make no call)
    r.collect fun e => if writeKind e == some true then outsideWritesIv r.host itgs true e else #[]

/-- `okIssues` over intervals. -/
def okIssuesFast (r : Run) : Array Issue :=
  let itgs := itargets r.host
  okIssuesIv itgs (sortedWs r itgs) (partFrees r itgs) r

/-- `okNotesWith` from the targets' intervals. -/
def okNotesIv (itgs : Array ITarget) (r : Run) : Array Issue :=
  let unchecked := r.host.input.intended_writes.toArray.filterMap fun (name, iw) =>
    if let .unchecked := iw then
      some { loc := "", context := s!"tensor {name}", msg := "intended_writes is \"unchecked\": its coverage is not checked" }
    else none
  unchecked ++ r.collect fun e => if writeKind e == some false then outsideWritesIv r.host itgs false e else #[]

end KV.Coverage
