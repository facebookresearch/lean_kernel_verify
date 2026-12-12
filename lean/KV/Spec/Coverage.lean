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
`Ev.tmaWrap`) leaves its tensor's coverage not decided (`Ledger.unknown`: no holes or
duplicates listed for it).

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
-/
import Std.Data.HashSet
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
  /-- KIR change 47: a plain store of the target's tensor has an unknown footprint
  (`Ev.tmaWrap`): its coverage is not decided. -/
  unknown : Bool := false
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
  let counts := r.forEvents (tgs.map fun _ => (({} : Std.HashMap Int Count), false)) fun acc pid role e =>
    match writes r.host e with
    | some (t, true, xs) =>
      if e.ev matches .gpart .. then acc else
      match tgs.findIdx? (·.t == t) with
      | some i =>
        let g := tgs[i]!
        let who := s!"{if e.loc.isEmpty then "?" else e.loc} ({r.host.roleCtx pid role})"
        acc.modify i fun (m, u) => (xs.foldl (init := m) fun m (o, _) =>
          if !g.set.contains o then m
          else
            let c := m.getD o { plain := 0, writers := #[] }
            m.insert o { plain := c.plain + 1, writers := if c.writers.size < 2 then c.writers.push who else c.writers }, u)
      | none => acc
    | _ =>
      match e.ev with
      | .tmaWrap _ _ _ t "gstore" =>  -- (KIR change 47: a plain store of unknown footprint)
        match tgs.findIdx? (·.t == ((viewOf r.host t).map (·.1)).getD t) with
        | some i => acc.modify i fun (m, _) => (m, true)
        | none => acc
      | _ => acc
  let parts := partCounts r tgs
  tgs.zipWith (fun target ((counts, unknown), parts) => { target, counts, unknown, parts })
    (counts.zip parts)

def OkWith (tgs : Array Target) (Ls : Array Ledger) (r : Run) : Prop :=
  (∀ t ∈ r.host.tensors, HasIntent r.host t) ∧
  (∀ L ∈ Ls, L.unknown = false) ∧
  (∀ L ∈ Ls, ∀ x ∈ L.target.elems, L.once x.1) ∧
  ∀ c ∈ r.ctas, ∀ t ∈ c.roles, ∀ e ∈ t.events, WriteOk r.host tgs e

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

/-- `decide (WriteOk₀ h tgs e)` from the written offsets alone, without the rows `writes` pairs
them with (`writeOkB₀_iff`). -/
def writeOkB₀ (h : Host) (tgs : Array Target) (e : TEvent) : Bool :=
  let within (t : Nat) (all : (Int → Bool) → Bool) : Bool :=
    let (u, k) := (viewOf h t).getD (t, 0)
    match tgs.find? (·.t == u) with
    | some g => all fun o => g.set.contains (o + k)
    | none => true
  match e.ev with
  | .gstore t offs => within t offs.all
  | .gpart t us n => within t (h.partOffs t us n).all
  | .tmaStore t cs => within t ((h.tensors[t]!.tmaElems cs).map (·.1)).all
  | _ => true

theorem writeOkB₀_iff (h : Host) (tgs : Array Target) (e : TEvent) :
    writeOkB₀ h tgs e = true ↔ WriteOk₀ h tgs e := by
  cases hev : e.ev
  case gpart t us n =>
    simp only [writeOkB₀, WriteOk₀, writes, hev]
    rcases hv : viewOf h t with _ | ⟨u, k⟩ <;> simp only [Option.getD_none, Option.getD_some] <;>
      (try split) <;> (try simp only [Array.all_eq_true', Offs.all_eq_true]) <;> simp <;>
      (try (constructor
            · intro H _ _ _ hm he _; subst he; exact H _ hm
            · intro H x hm; exact H _ _ x hm rfl rfl))
  all_goals
  simp only [writeOkB₀, WriteOk₀, writes, hev] <;>
    (try (rename_i t _
          rcases hv : viewOf h t with _ | ⟨u, k⟩ <;>
            simp only [Option.getD_none, Option.getD_some])) <;>
    (try split) <;> (try simp only [Array.all_eq_true', Offs.all_eq_true]) <;> simp <;>
    (try (constructor
          · intro H _ _ _ hm he _; subst he; exact H _ hm
          · intro H x hm; exact H _ _ x hm rfl rfl)) <;>
    (try (constructor
          · intro H _ _ _ _ hm he _; subst he; exact H _ _ hm
          · intro H x y hm; exact H _ _ x y hm rfl rfl))

/-- `decide (WriteOk h tgs e)` (`writeOkB_iff`). -/
def writeOkB (h : Host) (tgs : Array Target) (e : TEvent) : Bool :=
  throughUncheckedView h e || writeOkB₀ h tgs e

theorem writeOkB_iff (h : Host) (tgs : Array Target) (e : TEvent) :
    writeOkB h tgs e = true ↔ WriteOk h tgs e := by
  simp only [writeOkB, WriteOk, Bool.or_eq_true, writeOkB₀_iff]

instance (h : Host) (t : TensorInfo) : Decidable (HasIntent h t) := by
  unfold HasIntent; infer_instance

/-- `decide (OkWith tgs Ls r)`, the events' writes checked per CTA in parallel by `writeOkB`
(`okWithB_iff`). -/
def okWithB (tgs : Array Target) (Ls : Array Ledger) (r : Run) : Bool :=
  (r.host.tensors.all fun t => decide (HasIntent r.host t)) &&
    (Ls.all fun L => !L.unknown) &&
    (Ls.all fun L => L.target.elems.all fun x => L.onceB x.1) &&
    (parMap (fun c => c.roles.all fun t => t.events.all (writeOkB r.host tgs)) r.ctas).all id

theorem okWithB_iff (tgs : Array Target) (Ls : Array Ledger) (r : Run) :
    okWithB tgs Ls r = true ↔ OkWith tgs Ls r := by
  unfold okWithB OkWith
  simp only [parMap_eq, Array.all_map, Array.all_eq_true', Function.comp_def, id, writeOkB_iff,
    Bool.and_eq_true, decide_eq_true_eq, beq_iff_eq, and_assoc, Bool.not_eq_true', Ledger.onceB_iff]

/-- `decide (Ok r)` from its targets `tgs = targets r.host` and their ledgers
`Ls = ledgers r tgs`, computed once and shared with the report (`okB_eq`). -/
theorem okB_eq (r : Run) :
    okWithB (targets r.host) (ledgers r (targets r.host)) r = decide (Ok r) := by
  rw [Bool.eq_iff_iff, decide_eq_true_iff, okWithB_iff]; rfl

theorem decide_holds (r : Run) : decide (Holds r) = (r.elided || decide (Ok r)) := by
  rw [Bool.eq_iff_iff, decide_eq_true_iff]
  unfold Holds
  by_cases h : r.elided = true <;> simp [h]

/-! ## Counterexamples and notes -/

/-- Output tensors the input's `intended_writes` does not name (and that are no view). -/
def intentIssues (h : Host) : Array Issue :=
  (h.tensors.filter fun t => t.decl.role = .output && !h.input.intended_writes.any (·.1 == t.decl.name)
      && !h.input.views.any (·.1 == t.decl.name)).map fun t =>
    { loc := "", context := s!"tensor {t.decl.name}",
      msg := "output tensor without an intended_writes entry in this input: give its intended region, or \"unchecked\" to opt out of the coverage check" }

/-- Intended elements no plain store writes (nor a part store: `partHoleIssues`). -/
def holeIssues (h : Host) (Ls : Array Ledger) : Array Issue :=
  Ls.filterMap fun L => if L.unknown then none else
    let miss := L.target.elems.filter fun (o, _) => L.plain o == 0 && !L.parts.contains o
    if miss.isEmpty then none
    else some { loc := "", context := s!"tensor {h.tensorName L.target.t}",
                msg := s!"{miss.size} intended element(s) never written by a plain store: rows {runs (dedup (miss.map (·.2)))}" }

/-- Intended elements written more than once. -/
def dupIssues (h : Host) (Ls : Array Ledger) : Array Issue :=
  Ls.filterMap fun L => if L.unknown then none else
    let dups := L.target.elems.filter fun (o, _) => L.plain o ≥ 2
    match dups[0]? with
    | none => none
    | some (o, row) =>
      let c := L.counts.getD o { plain := 0, writers := #[] }
      some { loc := "", context := s!"tensor {h.tensorName L.target.t}",
             msg := s!"{dups.size} element(s) written more than once by plain stores (rows {runs (dedup (dups.map (·.2)))}); e.g. offset {o} (row {row}) {c.plain} times, by {" and ".intercalate c.writers.toList}" }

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

/-- Elements of the write event `e` outside the intended region of its tensor: plain stores
(`plain = true`, violations) or reductions (`plain = false`, notes). An event of the other kind
gives none (tested first: `writes` and the filter are per lane). -/
def outsideWrites (h : Host) (tgs : Array Target) (plain : Bool) (e : TEvent) : Array String :=
  let kind := match e.ev with
    | .gstore .. | .gpart .. | .tmaStore .. => some true
    | .gatomic .. | .tmaReduce .. => some false
    | _ => none
  if kind != some plain || (plain && throughUncheckedView h e) then #[] else
  match writes h e with
  | some (t, p, xs) =>
    match tgs.find? (·.t == t) with
    | some g =>
      let outside := xs.filter fun (o, _) => !g.set.contains o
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

/-- Why `OkWith tgs Ls r` fails (holes only if every role trace is complete). -/
def okIssuesWith (tgs : Array Target) (Ls : Array Ledger) (r : Run) : Array Issue :=
  intentIssues r.host ++ (if r.complete then holeIssues r.host Ls ++ partHoleIssues r.host Ls else #[]) ++
    dupIssues r.host Ls ++ partDupIssues r.host Ls ++ r.collect (outsideWrites r.host tgs true)

/-- The `not decided` lines of the targets a plain store of unknown footprint writes (KIR
change 47, `Ev.tmaWrap`), whose holes and duplicates `holeIssues` and `dupIssues` leave out. -/
def unknownUndecided (h : Host) (Ls : Array Ledger) : Array Issue :=
  Ls.filterMap fun L => if !L.unknown then none else
    some { loc := "", context := s!"tensor {h.tensorName L.target.t}",
           msg := "not decided on this input: a plain store of this tensor has an unknown footprint (a TMA address computation wraps, KIR change 47), so which intended elements are written, and how often, is not known; the lines of this spec that are not `not decided` lines are certain counterexamples" }

/-- Why `Ok r` fails (holes only if every role trace is complete). -/
def okIssues (r : Run) : Array Issue :=
  let tgs := targets r.host
  okIssuesWith tgs (ledgers r tgs) r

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

end KV.Coverage
