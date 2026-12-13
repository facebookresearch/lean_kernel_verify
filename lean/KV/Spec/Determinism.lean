/-
Copyright (c) Meta Platforms, Inc. and affiliates.

This source code is licensed under the MIT license found in the
LICENSE file in the root directory of this source tree.
-/

/-
P2 determinism specs (references/specs.md "P2-1", "P2-2", "P2-3"), decided per input on a P0
KIR whose case asks for them (KIR `determinism`, change 51). They say that the order of the
writes to each element, and the values stored, do not depend on timing: run to run the
same writes land in the same order with values from the same computation. They do not say
the values are bitwise equal (the KIR has no data), nor anything about races on data the
kernel reads (shared memory, TMEM, global memory another CTA writes: not checked).

P2-1 reductions in a fixed order. The writes to each element of every tensor: plain stores
(gstore lanes, in-extent tma_store elements) and reductions (gatomic lanes, in-extent
tma_reduce elements) of the class of their `red`:
* order-free: and, or, xor of any type; add, min, max of an integer type (the same result
  in every order), but only with writes of the same operation (`freeKey`: add of one width,
  and, or, xor of one width, min or max of one type): an order-free write whose operation
  differs from the element's first order-free write's counts as order-sensitive (an integer
  add and an integer max do not commute);
* order-sensitive: add of a floating-point type (rounding depends on the order), cas,
  inc, dec, exch;
* unknown: any other `red` (e.g. a floating-point min or max: signed zeros), and a
  reduction without one.
An element has a conflict if it gets two or more writes, not all order-free. FAIL: a
conflict with two writes x, y of known class, at least one not order-free, from CTAs of
different clusters (different CTAs without clusters), that nothing the extracted model
admits orders: CTAs of different clusters share no barrier, and outside global
synchronization (KIR change 18) the frontends refuse a branch on a value loaded from memory,
so no global flag can order them. In a KIR with sync tensors, the tagged words may order x
before y only if a release (`gsig`, `gclaim`, `gdirty`) may follow x in its cluster and an
acquire (`gwait`, `gtake`, `gclaim`) may precede y in its cluster (an event of another role
trace of the cluster may, of its own trace if it comes after x, resp. before y); a pair
neither order allows stays certain (`Cell.certain`). Undecided: every other conflict: inside
one cluster the kernel's barriers may order the writes, the tagged words may, or a write of
unknown class takes part. One thread's asynchronous bulk writes (KIR `issuer`: TMA and bulk
stores and reduces) are performed when a `cp.async.bulk.wait_group` (not `.read`) of that thread
completes their bulk async-group (`bulkDone`; the frontend emits a role's `bulk_commit` and
`bulk_wait` only when every thread of the role runs them): an element whose writes are all one
issuer's bulk writes, each issued after the previous one's group completed, has no conflict;
two consecutive bulk writes of one issuer, the later issued before the earlier completed, of
known class and one not order-free, are a certain conflict (nothing orders them, even in one
CTA).

P2-2 CLC schedule invariant writes (per CLC schedule input `<name>@clc:<schedule>` of a group
of two or more, `Input.schedRef`): the run's write signature, the multiset of (tensor,
element, kind) of its writes, kind `store` or the reduction's `red`, is the reference
schedule's (the group's first input). Which CTA writes, and at which source line, is not
part of it: a tile may move between CTAs, a peeled first tile or a drain epilogue may write
it at another line (a note says so). FAIL: both runs complete and differ (with the CLC
schedule the elements written, how often or how, change). Undecided: either run fails to
evaluate or stops early. The reference input itself holds when its run is complete. The
schedules are three samples of the hardware's (frontend_ttgir.md, "Cluster Launch Control"),
not all of them.

P2-3 no nondeterministic stored values. FAIL: an executed gstore or gatomic (at least one
masked-in lane) whose value derives from a nondeterministic source on every path (`nondet`,
the PTX translation's nondet pass: an atomic's result, a timer, %smid, %gridid, a
performance counter, %ctaid in a kernel with CLC). Undecided: one whose value derives from
it on some path only (`nondet_maybe`). Decided on KIRs of the PTX translation only
(frontend/kir.py `labels`).
-/
import Std.Data.HashMap
import KV.Spec.Coverage

namespace KV.Determinism

/-! ## P2-1 -/

inductive RClass where
  | plain | free | sensitive | unknown
  deriving BEq, Inhabited

/-- Integer PTX type (`u32`, `s64`, `b32`; not `bf16`). -/
def intType (ty : String) : Bool :=
  ty.startsWith "u" || ty.startsWith "s" || (ty.startsWith "b" && !ty.startsWith "bf")

def floatType (ty : String) : Bool :=
  ty.startsWith "f" || ty.startsWith "bf" || ty == "tf32"

/-- Order class of a reduction's `red` (module doc). -/
def redClass : Option String → RClass
  | none => .unknown
  | some s =>
    let op := (s.splitOn ".").headD ""
    let ty := ((s.splitOn ".").drop 1).headD ""
    if ["and", "or", "xor"].contains op then .free
    else if ["add", "min", "max"].contains op && intType ty then .free
    else if op == "add" && floatType ty then .sensitive
    else if ["cas", "inc", "dec", "exch"].contains op then .sensitive
    else .unknown

/-- Order-free reductions commute only with reductions of the same operation: add of one
width (either signedness), and, or, xor of one width, min or max of one type. Their key. -/
def freeKey (red : Option String) : String :=
  let s := red.getD ""
  let op := (s.splitOn ".").headD ""
  let ty := ((s.splitOn ".").drop 1).headD ""
  if ["add", "and", "or", "xor"].contains op then s!"{op}.{String.ofList (ty.toList.filter Char.isDigit)}" else s

/-- The clusters of a set of writes: the first one and whether there are others. -/
structure Seen where
  first : Option (Nat × Nat × Nat) := none
  multi : Bool := false
  deriving Inhabited

def Seen.add (s : Seen) (cl : Nat × Nat × Nat) (yes : Bool := true) : Seen :=
  if !yes then s else
  match s.first with
  | none => { s with first := some cl }
  | some x => { s with multi := s.multi || x != cl }

/-- Some write of `a` and some write of `b` come from different clusters. -/
def Seen.cross (a b : Seen) : Bool :=
  match a.first, b.first with
  | some x, some y => a.multi || b.multi || x != y
  | _, _ => false

/-- The writes to one element so far: their number, whether all are order-free, the
`freeKey` of the first order-free one, and the clusters of the writes of known class
(`known`) and of those not order-free (`fixed`), in all and by what the tagged words may
order (module doc): neither a release after nor an acquire before (`…U`), a release after
only (`…R`), an acquire before only (`…A`). -/
structure Cell where
  n : Nat := 0
  allFree : Bool := true
  freeKey : Option String := none
  known : Seen := {}
  fixed : Seen := {}
  knownU : Seen := {}
  fixedU : Seen := {}
  knownR : Seen := {}
  fixedR : Seen := {}
  knownA : Seen := {}
  fixedA : Seen := {}
  row : Int := 0
  /-- The first two writers, for messages. -/
  writers : Array String := #[]
  /-- The last write if it is a bulk write with an issuer: its issuer (CTA, role, thread), the
  position where its group completes (`bulkDone`) and its class. -/
  last : Option (((Nat × Nat × Nat) × Nat × Int) × Nat × RClass) := none
  /-- Every write is a bulk write of one issuer, each issued after the previous one's group
  completed (module doc). -/
  chain : Bool := true
  /-- Two consecutive bulk writes of one issuer, the later issued before the earlier's group
  completed, of known class, one not order-free (module doc). -/
  sameUnordered : Bool := false
  deriving Inhabited

/-- A bulk write's issuer (CTA, role, thread), trace position and completion position. -/
abbrev Bulk := ((Nat × Nat × Nat) × Nat × Int) × Nat × Nat

/-- Adds a write of class `k0` (`freeKey` `key`) from cluster `cl`, `rel`/`acq`: a release
may follow it, an acquire may precede it in its cluster; `b`: a bulk write's issuer. -/
def Cell.add (c : Cell) (cl : Nat × Nat × Nat) (k0 : RClass) (key : String) (rel acq : Bool)
    (row : Int) (who : String) (b : Option Bulk := none) : Cell :=
  let k : RClass := if k0 == .free && c.freeKey.any (· != key) then .sensitive else k0
  let kn := k != .unknown
  let fx := k == .plain || k == .sensitive
  let (chain, same) := match b, c.last with
    | some (iss, pos, _), some (liss, ldone, lk) =>
      if iss != liss then (false, c.sameUnordered)
      else (c.chain && ldone < pos, c.sameUnordered ||
        (pos ≤ ldone && kn && lk != RClass.unknown && (fx || lk == RClass.plain || lk == RClass.sensitive)))
    | some _, none => (c.chain && c.n == 0, c.sameUnordered)
    | none, _ => (false, c.sameUnordered)
  { n := c.n + 1, allFree := c.allFree && k == .free, chain, sameUnordered := same,
    last := b.map fun (iss, _, done) => (iss, done, k),
    freeKey := if k0 == .free && c.freeKey.isNone then some key else c.freeKey,
    known := c.known.add cl kn, fixed := c.fixed.add cl fx,
    knownU := c.knownU.add cl (kn && !rel && !acq), fixedU := c.fixedU.add cl (fx && !rel && !acq),
    knownR := c.knownR.add cl (kn && rel && !acq), fixedR := c.fixedR.add cl (fx && rel && !acq),
    knownA := c.knownA.add cl (kn && !rel && acq), fixedA := c.fixedA.add cl (fx && !rel && acq),
    row, writers := if c.writers.size < 2 then c.writers.push who else c.writers }

def Cell.conflict (c : Cell) : Bool := c.n ≥ 2 && !c.allFree && !c.chain

/-- Two writes of known class from different clusters, one not order-free, that the tagged
words cannot order either way (module doc): one with neither a release after nor an acquire
before, or both with a release after only, or both with an acquire before only. -/
def Cell.crossCertain (c : Cell) : Bool :=
  c.fixedU.cross c.known || c.fixed.cross c.knownU || c.fixedR.cross c.knownR || c.fixedA.cross c.knownA

/-- A certain conflict: across clusters, or two of one thread's bulk writes no wait orders. -/
def Cell.certain (c : Cell) : Bool := c.crossCertain || c.sameUnordered

def kindName (k : RClass) (red : Option String) : String :=
  match k with
  | .plain => "store"
  | _ => red.getD "reduction (operation not recorded)"

def isRelease : Ev → Bool
  | .gsig .. | .gclaim .. | .gdirty .. => true
  | _ => false

def isAcquire : Ev → Bool
  | .gwait .. | .gtake .. | .gclaim .. => true
  | _ => false

abbrev Cells := Std.HashMap (Nat × Int) Cell

/-- Per trace position of a role trace, where the bulk async-group of a bulk write issued there
completes: the first non-`.read` bulk_wait n after at least n + 1 of the role's bulk_commits
after it (the trace size: never). A commit closes each thread's open group and `wait_group n`
returns once all but the n most recent committed groups completed (PTX ISA,
cp.async.bulk.wait_group). -/
def bulkDone (t : RoleTrace) : Array Nat := Id.run do
  let n := t.events.size
  let mut out := Array.replicate n n
  let mut commits : Nat := 0
  -- bulk writes waiting for their group: (position, commits before it), in order
  let mut pending : Array (Nat × Nat) := #[]
  let mut first := 0
  for (e, pos) in t.events.zipIdx do
    match e.ev with
    | .bulkCommit => commits := commits + 1
    | .bulkWait w false =>
      while first < pending.size && pending[first]!.2 + w.toNat + 1 ≤ commits do
        out := out.set! pending[first]!.1 pos
        first := first + 1
    | _ => if e.issuer.isSome then pending := pending.push (pos, commits)
  return out

/-- Every written element of the run, (tensor, offset) -> its writes (module doc). -/
def cells (r : Run) : Cells := Id.run do
  let sync := r.host.hasSync
  -- per cluster, the role traces with a release, with an acquire (sync tensors only)
  let mut rels : Std.HashMap (Nat × Nat × Nat) Nat := {}
  let mut acqs : Std.HashMap (Nat × Nat × Nat) Nat := {}
  if sync then
    for c in r.ctas do
      let cl := r.host.clusterOf c.pid
      for t in c.roles do
        if t.events.any (isRelease ·.ev) then rels := rels.insert cl (rels.getD cl 0 + 1)
        if t.events.any (isAcquire ·.ev) then acqs := acqs.insert cl (acqs.getD cl 0 + 1)
  let mut m : Cells := {}
  for c in r.ctas do
    let cl := r.host.clusterOf c.pid
    for t in c.roles do
      let mut lastRel : Option Nat := none
      let mut firstAcq : Option Nat := none
      if sync then
        for (e, p) in t.events.zipIdx do
          if isRelease e.ev then lastRel := some p
          if isAcquire e.ev && firstAcq.isNone then firstAcq := some p
      let otherRel := rels.getD cl 0 > (if lastRel.isSome then 1 else 0)
      let otherAcq := acqs.getD cl 0 > (if firstAcq.isSome then 1 else 0)
      let done := if t.events.any (·.issuer.isSome) then bulkDone t else #[]
      for (e, p) in t.events.zipIdx do
        if let some (tn, plain, xs) := Coverage.writes r.host e then
          let k := if plain then .plain else redClass e.red
          let rel := otherRel || lastRel.any (· > p)
          let acq := otherAcq || firstAcq.any (· < p)
          let who := s!"{kindName k e.red} at {if e.loc.isEmpty then "?" else e.loc} ({r.host.roleCtx c.pid t.role})"
          let key := freeKey e.red
          let b : Option Bulk := e.issuer.map fun i => ((c.pid, t.role, i), p, done[p]!)
          m := xs.foldl (init := m) fun m (o, row) =>
            m.insert (tn, o) ((m.getD (tn, o) {}).add cl k key rel acq row who b)
  return m

/-- No element has a conflict. -/
def noConflict (m : Cells) : Bool := m.fold (fun ok _ c => ok && !c.conflict) true

def Holds (r : Run) : Prop := noConflict (cells r) = true

instance (r : Run) : Decidable (Holds r) := by unfold Holds; infer_instance

/-- One line per tensor over `xs` (offset order). -/
def perTensor (h : Host) (xs : Array ((Nat × Int) × Cell)) (what : String) : Array Issue :=
  let xs := xs.qsort fun a b => a.1.1 < b.1.1 || (a.1.1 == b.1.1 && a.1.2 < b.1.2)
  let ts := xs.foldl (init := (#[] : Array Nat)) fun acc x => if acc.contains x.1.1 then acc else acc.push x.1.1
  ts.map fun t =>
    let ys := xs.filter (·.1.1 == t)
    let ((_, o), c) := ys[0]!
    { loc := "", context := s!"tensor {h.tensorName t}",
      msg := s!"{ys.size} element(s) {what} (rows {runs (dedup (ys.map (·.2.row)))}); e.g. offset {o} (row {c.row}) gets {c.n} writes, by {" and ".intercalate c.writers.toList}" }

/-- Certain conflicts of the cells `m` (FAIL). -/
def issuesOf (h : Host) (m : Cells) : Array Issue :=
  let xs := m.toArray.filter fun (_, c) => c.conflict && c.certain
  perTensor h (xs.filter (·.2.crossCertain))
    s!"get writes from different {if h.csize ≤ 1 then "CTAs" else "clusters"} whose order the kernel does not fix and whose result may depend on it" ++
  perTensor h (xs.filter (!·.2.crossCertain))
    "get asynchronous bulk writes of one thread whose order the kernel does not fix and whose result may depend on it: the later is issued before a cp.async.bulk.wait_group (not .read) completes the earlier"

/-- The other conflicts of the cells `m` (not decided). -/
def undecidedOf (h : Host) (m : Cells) : Array Issue :=
  perTensor h (m.toArray.filter fun (_, c) => c.conflict && !c.certain)
    "get writes whose order matters, not decided on this input: inside one cluster (CTA) the kernel's barriers may order them, global synchronization (a release after one write, an acquire before the other) may, or a reduction's operation is unknown"

/-! ## P2-2 -/

/-- A write signature: (tensor, element offset, kind) -> number of writes. -/
abbrev Sig := Std.HashMap (Nat × Int × String) Nat

/-- The write signature of a run (module doc); with `loc` each kind names its source line. -/
def signature (r : Run) (loc : Bool := false) : Sig :=
  r.forEvents {} fun m _ _ e =>
    match Coverage.writes r.host e with
    | some (t, plain, ys) =>
      let kind := (if plain then "store" else e.red.getD "reduction") ++ (if loc then s!" at {e.loc}" else "")
      ys.foldl (init := m) fun m (o, _) => m.insert (t, o, kind) (m.getD (t, o, kind) 0 + 1)
    | none => m

def sigEq (a b : Sig) : Bool := a.size == b.size && a.fold (fun ok x n => ok && b.getD x 0 == n) true

/-- The run of the reference schedule of `r`'s input (`none`: `r`'s input is no other
schedule's). -/
def refRun (r : Run) : Option (Except EvalError Run) := r.host.input.schedRef.map (eval r.host.kernel)

/-- P2-2's decision with the reference run `ref` (`refRun r`), `r` complete. -/
def schedOk (r : Run) (ref : Option (Except EvalError Run)) : Bool :=
  match ref with
  | none => true
  | some (.ok r') => r'.complete && sigEq (signature r) (signature r')
  | some (.error _) => false

def SchedHolds (r : Run) : Prop := schedOk r (refRun r) = true

instance (r : Run) : Decidable (SchedHolds r) := by unfold SchedHolds; infer_instance

/-- The smallest (tensor, element, kind) whose count differs between `a` (under `na`) and `b`,
as a message, in one pass over each. -/
def sigDiff (h : Host) (a b : Sig) (na nb : String) : String :=
  let d := a.fold (init := #[]) fun acc x n => if b.getD x 0 != n then acc.push (x, n, b.getD x 0) else acc
  let d := b.fold (init := d) fun acc x n => if a.contains x then acc else acc.push (x, 0, n)
  let lt (x y : Nat × Int × String) : Bool :=
    x.1 < y.1 || (x.1 == y.1 && (x.2.1 < y.2.1 || (x.2.1 == y.2.1 && x.2.2 < y.2.2)))
  let total (s : Sig) := s.fold (fun acc _ n => acc + n) 0
  match d.foldl (init := none) fun best z => match best with
      | some y => if lt z.1 y.1 then some z else some y
      | none => some z with
  | none => "the same writes"
  | some ((t, o, kind), n, m) =>
    s!"tensor {h.tensorName t} offset {o}: {kind} {n} time(s) under {na}, {m} under {nb} " ++
      s!"({d.size} (element, kind) pair(s) differ; {total a} writes against {total b})"

/-- P2-2's counterexamples, undecided lines and notes on `r` with the reference run `ref`. -/
def schedLines (r : Run) (ref : Option (Except EvalError Run)) : Array Issue × Array Issue × Array Issue :=
  let me := r.host.input.name
  let refName := (r.host.input.schedRef.map (·.name)).getD ""
  let at_ (msg : String) : Array Issue := #[⟨"", s!"input {me}", msg⟩]
  match ref with
  | none => (#[], #[], #[])
  | some (.error e) =>
    (#[], at_ s!"not decided on this input: the run of its reference schedule {refName} stops ({e.kind.label}: {e.msg})", #[])
  | some (.ok r') =>
    if !r'.complete then
      (#[], at_ s!"not decided on this input: a role trace of its reference schedule {refName} stops early", #[])
    else if !r.complete then (#[], #[], #[])
    else
      let a := signature r
      let b := signature r'
      if !sigEq a b then
        (at_ s!"the writes differ from its reference CLC schedule's: {sigDiff r.host a b me refName}", #[], #[])
      else
        let la := signature r true
        let lb := signature r' true
        if sigEq la lb then (#[], #[], #[])
        else (#[], #[], at_ s!"the same writes as its reference CLC schedule {refName}, some at other source lines: {sigDiff r.host la lb me refName}")

/-! ## P2-3 -/

/-- An executed store event (a masked-in lane) whose value derives from a nondeterministic
source: `some (origin, on every path)`. -/
def nondetOf (e : TEvent) : Option (String × Bool) :=
  match e.ev with
  | .gstore _ offs | .gatomic _ offs | .gpart _ offs _ => if offs.runs.all (·.len == 0) then none else e.nondet
  | _ => none

def NondetHolds (r : Run) : Prop := ∀ c ∈ r.ctas, ∀ t ∈ c.roles, ∀ e ∈ t.events, nondetOf e = none

instance (r : Run) : Decidable (NondetHolds r) := by unfold NondetHolds; infer_instance

def nondetLines (r : Run) (certain : Bool) : Array Issue :=
  r.collect fun e =>
    match nondetOf e, e.ev with
    | some (origin, every), .gstore t _ | some (origin, every), .gatomic t _
    | some (origin, every), .gpart t _ _ =>
      let what := s!"{e.ev.opName} {r.host.tensorName t}: stores a value derived from {origin}"
      if every != certain then #[]
      else if every then #[s!"{what}, which may differ between runs"]
      else #[s!"not decided on this input: {what} on some paths"]
    | _, _ => #[]

end KV.Determinism
