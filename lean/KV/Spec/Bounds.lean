/-
Copyright (c) Meta Platforms, Inc. and affiliates.

This source code is licensed under the MIT license found in the
LICENSE file in the root directory of this source tree.
-/

/-
P0-1: global accesses in bounds (references/specs.md). A violation is certain in the
extracted model, whatever the data values:

* gload/gstore/gatomic: a masked-in lane outside the tensor's allocation (`inAlloc`: no
  element of the tensor when its strides do not overlap, else outside the allocation span);
  a gload lane inside the tensor's recorded storage (KIR change 50, `inStorage`) is in
  bounds, with a note ("inside the storage, outside the view");
* plain writes (gstore lanes, tma_store in-extent rows) outside the segment owned by the
  current work item; a work item that does not name the segment field owns no segment.
  TMA clips at the descriptor extents (zero fill on load, dropped on store), so a TMA box
  never leaves the descriptor and only its in-extent rows count;
* `tmaWrap` events (KIR change 47): a global access whose footprint wrapped in the TMA
  unit's address arithmetic, which LKV models only where measured: its footprint is unknown,
  a `not decided` line;
* `overflow` events: an `addr` add/sub/mul/shl wrapped or an `addr` trunc lost bits (one
  that is not `sure`, a shift whose operand adds constants LLVM may have shrunk to the bits
  the shift keeps, Eval.lean "Shrunk constants", or a trunc of a value that adds
  zero-extended terms of its width, "Zero-extended terms", is a `not decided` line,
  `undecided`: the spec is refuted without a certain counterexample). Only the lanes of a
  global access's offsets that its mask turns on count (Eval.lean `evalTExprC`);
* `metaOob` events: a metadata `load` outside the tensor's extents (its role stops there,
  Eval.lean).

Notes (no effect on the verdict): reads (gload lanes inside the allocation, tma_load
rows) outside the work item's segment ("read spill"), and gatomic/tma_reduce rows outside
it ("reduce spill"). They are harmless only if the values read are masked before use, or
the reduction leaves the values there unchanged (e.g. it adds zero); that is value-level
and not checked by P0.

P0-1 covers the inputs that set no elision flag (`Input.elisions`); on the others the same
violations and notes are P0-5's (MaskElision), except `metaOob` events, which are P0-1's on
every input: a scalar metadata read is not a masked access, and it leaves the other specs
undecided.
-/
import KV.Spec.Common

namespace KV.Bounds

def LanesInAlloc (t : TensorInfo) (offs : Offs) : Prop := ∀ o ∈ offs, t.inAlloc o = true
/-- A read's lanes: in the allocation, or (KIR change 50) in the tensor's recorded storage. -/
def LanesReadable (t : TensorInfo) (offs : Offs) : Prop :=
  ∀ o ∈ offs, t.inAlloc o = true ∨ t.inStorage o = true

def EventOk (h : Host) (e : TEvent) : Prop :=
  match e.ev with
  | .overflow .. | .tmaWrap .. => False
  | .gload t offs => LanesReadable h.tensors[t]! offs
  | .gatomic t offs => LanesInAlloc h.tensors[t]! offs
  | .gstore t offs =>
    LanesInAlloc h.tensors[t]! offs ∧ ∀ o ∈ offs, RowInSegment (h.segOf t e.work) (h.tensors[t]!.rowOf o)
  | .gpart t us n =>
    LanesInAlloc h.tensors[t]! (h.partOffs t us n) ∧
      ∀ o ∈ h.partOffs t us n, RowInSegment (h.segOf t e.work) (h.tensors[t]!.rowOf o)
  | .tmaStore t cs => ∀ r ∈ h.tensors[t]!.tmaRows cs, RowInSegment (h.segOf t e.work) r
  | _ => True

instance (h : Host) (e : TEvent) : Decidable (EventOk h e) := by
  unfold EventOk LanesInAlloc LanesReadable; split <;> infer_instance

/-- Every event satisfies `EventOk`: P0-1's condition, or P0-5's on an input that sets an
elision flag. -/
def EventsOk (r : Run) : Prop := ∀ c ∈ r.ctas, ∀ t ∈ c.roles, ∀ e ∈ t.events, EventOk r.host e

instance (r : Run) : Decidable (EventsOk r) := by unfold EventsOk; infer_instance

/-- No metadata load outside its tensor. -/
def NoMetaOob (r : Run) : Prop := ∀ c ∈ r.ctas, ∀ t ∈ c.roles, ∀ e ∈ t.events, e.ev.isMetaOob = false

instance (r : Run) : Decidable (NoMetaOob r) := by unfold NoMetaOob; infer_instance

/-- P0-1 on one run. -/
def Holds (r : Run) : Prop := (r.elided = false → EventsOk r) ∧ NoMetaOob r

instance (r : Run) : Decidable (Holds r) := by unfold Holds; infer_instance

/-- `decide (LanesInAlloc t offs)`, the tensor's span computed once (`lanesInAllocB_iff`). -/
def lanesInAllocB (t : TensorInfo) (offs : Offs) : Bool :=
  let sp := t.span
  offs.all (t.inAllocWith sp)

theorem lanesInAllocB_iff (t : TensorInfo) (offs : Offs) :
    lanesInAllocB t offs = true ↔ LanesInAlloc t offs := by
  simp only [lanesInAllocB, LanesInAlloc, Offs.all_eq_true, TensorInfo.inAlloc_eq_with]

/-- `decide (LanesReadable t offs)`, the tensor's span computed once (`lanesReadableB_iff`). -/
def lanesReadableB (t : TensorInfo) (offs : Offs) : Bool :=
  let sp := t.span
  offs.all fun o => t.inAllocWith sp o || t.inStorage o
theorem lanesReadableB_iff (t : TensorInfo) (offs : Offs) :
    lanesReadableB t offs = true ↔ LanesReadable t offs := by
  simp only [lanesReadableB, LanesReadable, Offs.all_eq_true, Bool.or_eq_true,
    TensorInfo.inAlloc_eq_with]

/-- `decide (EventOk h e)`, with the tensor's span and the segment of the event's work item
computed once per event instead of once per lane (`eventOkB_eq`). -/
def eventOkB (h : Host) (e : TEvent) : Bool :=
  match e.ev with
  | .overflow .. | .tmaWrap .. => false
  | .gload t offs => lanesReadableB h.tensors[t]! offs
  | .gatomic t offs => lanesInAllocB h.tensors[t]! offs
  | .gstore t offs =>
    let ti := h.tensors[t]!
    let c := h.segOf t e.work
    lanesInAllocB ti offs && offs.all fun o => decide (RowInSegment c (ti.rowOf o))
  | .gpart t us n =>
    let ti := h.tensors[t]!
    let c := h.segOf t e.work
    let offs := h.partOffs t us n
    lanesInAllocB ti offs && offs.all fun o => decide (RowInSegment c (ti.rowOf o))
  | .tmaStore t cs =>
    let c := h.segOf t e.work
    (h.tensors[t]!.tmaRows cs).all fun r => decide (RowInSegment c r)
  | _ => true

theorem eventOkB_iff (h : Host) (e : TEvent) : eventOkB h e = true ↔ EventOk h e := by
  cases hev : e.ev <;>
    simp only [eventOkB, EventOk, hev, lanesInAllocB_iff, lanesReadableB_iff, Array.all_eq_true',
      Offs.all_eq_true, decide_eq_true_eq, Bool.and_eq_true] <;> simp

theorem eventOkB_eq (h : Host) (e : TEvent) : eventOkB h e = decide (EventOk h e) := by
  rw [Bool.eq_iff_iff, decide_eq_true_iff]; exact eventOkB_iff h e

/-- `decide (EventsOk r)`, the CTAs checked in parallel, each event by `eventOkB`
(`eventsOkPar_eq`). -/
def eventsOkPar (r : Run) : Bool :=
  (parMap (fun c => c.roles.all fun t => t.events.all (eventOkB r.host)) r.ctas).all id

theorem eventsOkPar_eq (r : Run) : eventsOkPar r = decide (EventsOk r) := by
  rw [Bool.eq_iff_iff, decide_eq_true_iff]
  unfold eventsOkPar EventsOk
  simp only [parMap_eq, Array.all_map, Array.all_eq_true', Function.comp_def, id, eventOkB_iff]

/-- `decide (NoMetaOob r)`, the CTAs checked in parallel (`noMetaOobPar_eq`). -/
def noMetaOobPar (r : Run) : Bool :=
  (parMap (fun c => c.roles.all fun t => t.events.all fun e => !e.ev.isMetaOob) r.ctas).all id

theorem noMetaOobPar_eq (r : Run) : noMetaOobPar r = decide (NoMetaOob r) := by
  rw [Bool.eq_iff_iff, decide_eq_true_iff]
  unfold noMetaOobPar NoMetaOob
  simp only [parMap_eq, Array.all_map, Array.all_eq_true', Function.comp_def, id, Bool.not_eq_true']

/-- `decide (Holds r)`, its two parts computed per CTA in parallel (`holdsPar_eq`). -/
def holdsPar (r : Run) : Bool := (r.elided || eventsOkPar r) && noMetaOobPar r

theorem holdsPar_eq (r : Run) : holdsPar r = decide (Holds r) := by
  rw [holdsPar, eventsOkPar_eq, noMetaOobPar_eq, Bool.eq_iff_iff, decide_eq_true_iff]
  unfold Holds
  by_cases h : r.elided = true <;> simp [h]

def what (h : Host) (e : TEvent) (t : Nat) : String := s!"{e.ev.opName} {h.tensorName t}"

def boxWhat (h : Host) (e : TEvent) (t : Nat) (cs : Array Int) : String :=
  s!"{what h e t} box at {cs.toList} (box {h.tensors[t]!.decl.box})"

/-- Lanes of a pointer access outside the allocation, as messages. -/
def allocIssues (h : Host) (e : TEvent) (t : Nat) (lanes : Offs) (read : Bool := false) :
    Array String :=
  if (if read then lanesReadableB h.tensors[t]! lanes else lanesInAllocB h.tensors[t]! lanes) then #[] else
  let offs := lanes.toArray
  let info := h.tensors[t]!
  let sp := info.span
  -- a read inside the recorded storage is in bounds (KIR change 50; a note)
  let outside := offs.filter fun o => !info.inAllocWith sp o && !(read && info.inStorage o)
  match sp with
  | none => if outside.isEmpty then #[] else #[s!"{what h e t}: {outside.size} lane(s) on an empty tensor"]
  | some (lo, hi) =>
    let beyond := outside.filter fun o => o < lo || o > hi
    let holes := outside.filter fun o => lo ≤ o && o ≤ hi
    let store := match info.storage with
      | some (a, b) => if read then s!" and its recorded storage [{a}, {b})" else s!" (a write: its recorded storage [{a}, {b}) does not count, KIR change 50)"
      | none => ""
    (if beyond.isEmpty then #[]
     else #[s!"{what h e t}: {beyond.size} lane(s) outside allocation [{lo}, {hi}]{store}: offsets {runs beyond}"]) ++
    (if holes.isEmpty then #[]
     else #[s!"{what h e t}: {holes.size} lane(s) inside [{lo}, {hi}] but at no element of shape {info.shape.toList} strides {info.strides.toList} (a coordinate outside its extent): offsets {runs holes}"])

/-- `eventIssues` as it was (SelfCheck.lean compares the two): its helpers closures made for every
event. -/
def eventIssuesRef (h : Host) (e : TEvent) : Array String :=
  let storeIssues (t : Nat) (offs : Offs) : Array String :=
    let info := h.tensors[t]!
    let sp := info.span
    let c := h.segOf t e.work
    -- every row is in an unsegmented tensor's segment (`segIssue` finds none)
    let rows := if c matches .unsegmented then #[] else (offs.toArray.filter (info.inAllocWith sp)).map info.rowOf
    allocIssues h e t offs ++ ((segIssue c rows).map (s!"{what h e t}: " ++ ·)).toArray
  match e.ev with
  | .overflow what r w true => #[s!"i{w} wrap in address arithmetic: {what} = {r}"]
  | .gload t offs => allocIssues h e t offs (read := true)
  | .gatomic t offs => allocIssues h e t offs
  | .gstore t offs => storeIssues t offs
  | .gpart t us n => storeIssues t (h.partOffs t us n)
  | .tmaStore t cs =>
    ((segIssue (h.segOf t e.work) (h.tensors[t]!.tmaRows cs)).map (s!"{boxWhat h e t cs}: " ++ ·)).toArray
  | _ => #[]

/-- `eventNotes` as it was (SelfCheck.lean compares the two): its helpers closures made for every
event, a spill's prefix made before the tensor is known segmented. -/
def eventNotesRef (h : Host) (e : TEvent) : Array String :=
  -- `rows` only for a segmented tensor: every row is in an unsegmented tensor's segment
  -- (`segIssue` finds none)
  let spill (pre : String) (t : Nat) (rows : Unit → Array Int) (read : Bool) :=
    let c := h.segOf t e.work
    if c matches .unsegmented then #[] else
    let (kind, why) := if read then ("read spill", "harmless only if the values are masked before use (value-level, not checked by P0)")
      else ("reduce spill", "harmless only if the reduction leaves the values there unchanged (e.g. it adds zero)")
    ((segIssue c (rows ())).map fun m => s!"{pre}: {kind}: {m}; {why}").toArray
  let laneRows (t : Nat) (offs : Offs) (_ : Unit) :=
    let ti := h.tensors[t]!
    let sp := ti.span
    (offs.toArray.filter (ti.inAllocWith sp)).map ti.rowOf
  -- KIR change 50: a read's lanes outside the tensor but inside its recorded storage
  let storageNote (t : Nat) (offs : Offs) : Array String :=
    let ti := h.tensors[t]!
    if ti.storage.isNone then #[] else
    let sp := ti.span
    let lanes := offs.toArray.filter fun o => !ti.inAllocWith sp o && ti.inStorage o
    if lanes.isEmpty then #[] else
    #[s!"{what h e t}: {lanes.size} lane(s) inside the storage, outside the view: offsets {runs lanes} (in bounds of its recorded storage, KIR change 50; another view of the storage may own them)"]
  match e.ev with
  | .gload t offs => storageNote t offs ++ spill (what h e t) t (laneRows t offs) true
  | .gatomic t offs => spill (what h e t) t (laneRows t offs) false
  | .tmaLoad t cs _ _ => spill (boxWhat h e t cs) t (fun _ => h.tensors[t]!.tmaRows cs) true
  | .tmaReduce t cs => spill (boxWhat h e t cs) t (fun _ => h.tensors[t]!.tmaRows cs) false
  | _ => #[]

/-- The rows of a pointer access's lanes inside the tensor's allocation. -/
def laneRows (ti : TensorInfo) (offs : Offs) : Array Int :=
  let sp := ti.span
  (offs.toArray.filter (ti.inAllocWith sp)).map ti.rowOf

/-- Why a plain write's lanes (gstore, gpart) fail `EventOk`: outside the allocation, or rows outside
the segment of the work item. -/
def storeIssues (h : Host) (e : TEvent) (t : Nat) (offs : Offs) : Array String :=
  let c := h.segOf t e.work
  -- every row is in an unsegmented tensor's segment (`segIssue` finds none)
  let rows := if c matches .unsegmented then #[] else laneRows h.tensors[t]! offs
  allocIssues h e t offs ++ ((segIssue c rows).map (s!"{what h e t}: " ++ ·)).toArray

/-- Why `EventOk h e` fails (empty iff it holds). An event of another kind makes nothing: the
CTAs' tasks share the host, whose reference count every closure made per event would touch. -/
def eventIssues (h : Host) (e : TEvent) : Array String :=
  match e.ev with
  | .overflow what r w true => #[s!"i{w} wrap in address arithmetic: {what} = {r}"]
  | .gload t offs => allocIssues h e t offs (read := true)
  | .gatomic t offs => allocIssues h e t offs
  | .gstore t offs => storeIssues h e t offs
  | .gpart t us n => storeIssues h e t (h.partOffs t us n)
  | .tmaStore t cs =>
    ((segIssue (h.segOf t e.work) (h.tensors[t]!.tmaRows cs)).map (s!"{boxWhat h e t cs}: " ++ ·)).toArray
  | _ => #[]

/-- The spill note (a read's or a reduction's) of `rows` outside the segment `c`, none if every row
is in it. -/
def spillNotes (c : SegCtx) (pre : String) (rows : Array Int) (read : Bool) : Array String :=
  let (kind, why) := if read then ("read spill", "harmless only if the values are masked before use (value-level, not checked by P0)")
    else ("reduce spill", "harmless only if the reduction leaves the values there unchanged (e.g. it adds zero)")
  ((segIssue c rows).map fun m => s!"{pre}: {kind}: {m}; {why}").toArray

/-- KIR change 50: a read's lanes outside the tensor but inside its recorded storage. -/
def storageNote (h : Host) (e : TEvent) (t : Nat) (offs : Offs) : Array String :=
  let ti := h.tensors[t]!
  if ti.storage.isNone then #[] else
  let sp := ti.span
  let lanes := offs.toArray.filter fun o => !ti.inAllocWith sp o && ti.inStorage o
  if lanes.isEmpty then #[] else
  #[s!"{what h e t}: {lanes.size} lane(s) inside the storage, outside the view: offsets {runs lanes} (in bounds of its recorded storage, KIR change 50; another view of the storage may own them)"]

/-- Segment spills of reads and reductions (notes; they never fail P0-1). The rows and the
prefix only for a segmented tensor (every row is in an unsegmented tensor's segment, `segIssue`
finds none); no closure per event (`eventIssues`). -/
def eventNotes (h : Host) (e : TEvent) : Array String :=
  match e.ev with
  | .gload t offs =>
    let c := h.segOf t e.work
    storageNote h e t offs ++
      (if c matches .unsegmented then #[] else spillNotes c (what h e t) (laneRows h.tensors[t]! offs) true)
  | .gatomic t offs =>
    let c := h.segOf t e.work
    if c matches .unsegmented then #[] else spillNotes c (what h e t) (laneRows h.tensors[t]! offs) false
  | .tmaLoad t cs _ _ =>
    let c := h.segOf t e.work
    if c matches .unsegmented then #[] else spillNotes c (boxWhat h e t cs) (h.tensors[t]!.tmaRows cs) true
  | .tmaReduce t cs =>
    let c := h.segOf t e.work
    if c matches .unsegmented then #[] else spillNotes c (boxWhat h e t cs) (h.tensors[t]!.tmaRows cs) false
  | _ => #[]

/-- Why `e.ev.isMetaOob = false` fails (empty iff it holds). -/
def oobIssues (h : Host) (e : TEvent) : Array String :=
  match e.ev with
  | .metaOob t idx shape =>
    #[s!"load {h.tensorName t}{idx.toList} outside the metadata tensor (shape {shape.toList}): an out-of-bounds global read; the role's later events depend on the value read, so its evaluation stops here and the other specs are not decided on this input"]
  | .syncOob t idx =>
    #[s!"sync access {h.tensorName t}[{idx}] outside the sync tensor (shape {h.tensors[t]!.shape.toList}): an out-of-bounds global access; the role's evaluation stops here and the other specs are not decided on this input"]
  | _ => #[]

/-- The `not decided` line of a wrap that is not certain (`Ev.overflow` not `sure`): a shift of
an operand that adds constants LLVM may have shrunk to the bits the shift keeps (Eval.lean,
"Shrunk constants"), or a trunc of a value that adds zero-extended terms of its width
("Zero-extended terms"). -/
def eventUndecided (h : Host) (e : TEvent) : Array String :=
  match e.ev with
  | .tmaWrap what r w t ev =>
    #[s!"not decided on this input: {ev} {h.tensorName t}: a TMA address computation wraps in i{w} ({what} = {r}), and LKV does not model how the TMA unit computes a wrapped address on this target, so the access's footprint is unknown; the lines of this spec that are not `not decided` lines are certain counterexamples"]
  | .overflow what r w false =>
    if what.startsWith "trunc(" then
      #[s!"not decided on this input: i{w} wrap in address arithmetic: {what} = {r}, but the truncated value adds a zero-extended i{w} term, as LLVM widens a term whose high bits no use demands, and with that term read as signed the value fits in i{w}; an overflow only if the source's value is the wide one; the lines of this spec that are not `not decided` lines are certain counterexamples"]
    else
      #[s!"not decided on this input: i{w} wrap in address arithmetic: {what} = {r}, but the shifted operand adds a constant whose bits above those the shift keeps are clear, as LLVM writes a negative constant whose high bits no use demands, and with it negative the shift does not wrap; an overflow only if the source adds that constant as written; the lines of this spec that are not `not decided` lines are certain counterexamples"]
  | _ => #[]

/-- Why `EventsOk r` fails, but for the wraps that are not certain (`eventsUndecided`). -/
def eventsIssues (r : Run) : Array Issue := r.collect (eventIssues r.host)

/-- The `not decided` lines of the wraps that are not certain (`eventUndecided`). -/
def eventsUndecided (r : Run) : Array Issue := r.collect (eventUndecided r.host)

/-- Segment spills of the run's reads and reductions. -/
def eventsNotes (r : Run) : Array Issue := r.collect (eventNotes r.host)

/-- Counterexamples of P0-1. -/
def issues (r : Run) : Array Issue :=
  (if r.elided then #[] else eventsIssues r) ++ r.collect (oobIssues r.host)

/-- `not decided` lines of P0-1 (`eventsUndecided`). -/
def undecided (r : Run) : Array Issue := if r.elided then #[] else eventsUndecided r

/-- Notes of P0-1. -/
def notes (r : Run) : Array Issue := if r.elided then #[] else eventsNotes r

/-- `segIssue c rows` is none where every row is in the segment. -/
theorem segIssue_none (c : SegCtx) (rows : Array Int) (h : ∀ x ∈ rows, RowInSegment c x) :
    segIssue c rows = none := by
  unfold segIssue
  have : rows.filter (fun r => !decide (RowInSegment c r)) = #[] := by
    apply Array.filter_eq_empty_iff.mpr
    intro x hx
    simp [h x hx]
  simp [this]

theorem storeIssues_of_ok (h : Host) (e : TEvent) (t : Nat) (offs : Offs)
    (ha : lanesInAllocB h.tensors[t]! offs = true)
    (hs : (offs.all fun o => decide (RowInSegment (h.segOf t e.work) (h.tensors[t]!.rowOf o))) = true) :
    storeIssues h e t offs = #[] := by
  unfold storeIssues
  have h1 : allocIssues h e t offs = #[] := by
    unfold allocIssues; simp [ha]
  have hl : ∀ x ∈ laneRows h.tensors[t]! offs, RowInSegment (h.segOf t e.work) x := by
    intro x hx
    simp only [laneRows, Array.mem_map, Array.mem_filter, Offs.mem_toArray] at hx
    obtain ⟨o, ⟨ho, _⟩, rfl⟩ := hx
    simpa using Offs.all_eq_true.mp hs o ho
  dsimp only
  rw [h1]
  split
  · rw [segIssue_none _ _ (by simp)]; rfl
  · simp only [Bool.false_eq_true, ↓reduceIte]
    rw [segIssue_none _ _ hl]; rfl

/-- An event `eventOkB` accepts has no counterexample line. -/
theorem eventIssues_of_ok (h : Host) (e : TEvent) (hok : eventOkB h e = true) : eventIssues h e = #[] := by
  unfold eventIssues
  cases hev : e.ev with
  | overflow what r w sure => simp [eventOkB, hev] at hok
  | gload t offs =>
    simp only [eventOkB, hev] at hok
    unfold allocIssues; simp [hok]
  | gatomic t offs =>
    simp only [eventOkB, hev] at hok
    unfold allocIssues; simp [hok]
  | gstore t offs =>
    simp only [eventOkB, hev, Bool.and_eq_true] at hok
    exact storeIssues_of_ok h e t offs hok.1 hok.2
  | gpart t us n =>
    simp only [eventOkB, hev, Bool.and_eq_true] at hok
    exact storeIssues_of_ok h e t _ hok.1 hok.2
  | tmaStore t cs =>
    simp only [eventOkB, hev] at hok
    have : segIssue (h.segOf t e.work) (h.tensors[t]!.tmaRows cs) = none := by
      apply segIssue_none
      intro x hx
      have := Array.all_eq_true'.mp hok x hx
      simpa using this
    dsimp only
    rw [this]; rfl
  | _ => rfl

/-- `xs.foldl f b = b` where every element leaves `b` alone. -/
theorem foldl_fix {α β : Type} (xs : Array α) (f : β → α → β) (b : β) (h : ∀ x ∈ xs, f b x = b) :
    xs.foldl f b = b := by
  rw [← Array.foldl_toList]
  have h' : ∀ x ∈ xs.toList, f b x = b := fun x hx => h x (by simpa using hx)
  generalize xs.toList = l at h' ⊢
  induction l with
  | nil => rfl
  | cons y ys ih =>
    rw [List.foldl_cons, h' y (by simp)]
    exact ih (fun x hx => h' x (by simp [hx]))

/-- Where the decision accepts every event (`eventsOkPar`), no event has a counterexample line. -/
theorem eventsIssues_of_ok (r : Run) (hok : eventsOkPar r = true) : eventsIssues r = #[] := by
  have hall : EventsOk r := by
    rw [eventsOkPar_eq] at hok; exact of_decide_eq_true hok
  unfold eventsIssues
  rw [Run.collect_eq]
  unfold Run.collectRef Run.forEvents
  apply foldl_fix
  intro c hc
  apply foldl_fix
  intro t ht
  apply foldl_fix
  intro e he
  show #[] ++ (eventIssues r.host e).map _ = #[]
  rw [eventIssues_of_ok r.host e ((eventOkB_iff r.host e).mpr (hall c hc t ht e he))]
  simp

/-- `issues r`, its event lines skipped where `ok`, the decision's `eventsOkPar r` (`issuesWith_eq`). -/
def issuesWith (ok : Bool) (r : Run) : Array Issue :=
  (if r.elided || ok then #[] else eventsIssues r) ++ r.collect (oobIssues r.host)

theorem issuesWith_eq (ok : Bool) (r : Run) (h : ok = true → eventsOkPar r = true) :
    issuesWith ok r = issues r := by
  unfold issuesWith issues
  cases hok : ok
  · simp
  · rw [eventsIssues_of_ok r (h hok)]; simp

/-- `eventsIssues` as it was (SelfCheck.lean): `eventIssuesRef` on every event, CTA after CTA. -/
def eventsIssuesRef (r : Run) : Array Issue := r.collectRef (eventIssuesRef r.host)

/-- `eventsNotes` as it was (SelfCheck.lean). -/
def eventsNotesRef (r : Run) : Array Issue := r.collectRef (eventNotesRef r.host)

/-- `issues` as it was (SelfCheck.lean). -/
def issuesRef (r : Run) : Array Issue :=
  (if r.elided then #[] else eventsIssuesRef r) ++ r.collectRef (oobIssues r.host)

/-- `undecided` as it was (SelfCheck.lean). -/
def undecidedRef (r : Run) : Array Issue := if r.elided then #[] else r.collectRef (eventUndecided r.host)

/-- `notes` as it was (SelfCheck.lean). -/
def notesRef (r : Run) : Array Issue := if r.elided then #[] else eventsNotesRef r

end KV.Bounds
