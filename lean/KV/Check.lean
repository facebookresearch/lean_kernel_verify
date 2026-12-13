/-
Copyright (c) Meta Platforms, Inc. and affiliates.

This source code is licensed under the MIT license found in the
LICENSE file in the root directory of this source tree.
-/

/-
Entry points.

* `runCase k i : Report` evaluates kernel `k` on input `i` and decides the five P0 specs;
  `#eval runCase k i` prints the verdicts, counterexamples and notes (with IR loc, every
  distinct loc at least once), then `VERDICT <input> <P0-n> PASS|FAIL` lines,
  `NOTES <input> <P0-n> <count>` lines (specs with notes only) and
  `UNDECIDED <input> <P0-n>` lines for scripts. Notes never affect a verdict.
* `Holds s k i : Prop` is spec `s` for `k` on `i` (false if evaluation fails), decidable,
  so `theorem _ : Holds .bounds k i := by native_decide` is the verdict as a theorem
  (trusts the Lean compiler).
* A refuted spec is a certain violation only if it has a certain counterexample
  (`SpecResult.certain`). Without one it is undecided, and an `UNDECIDED` line says so:
  on an evaluation error of kind `limit` or `unexpected` (every spec; a `kernel` error is
  certain), after a role trace stopped (below), for P0-2 and P0-4 on a cluster
  whose barrier ledger does not converge (Ledger.lean, `unconverged`), for P0-2 on a slot
  that a static waiter misses while another role waits on it (TripCount.lean, `undecided`:
  a missing wait or slots split between roles by design) or a counter word whose adds may
  wrap its test (Counters.lean, KIR change 35), for P0-4 on a slot
  whose transaction bytes break it only through landers' landings (roles that land bytes on
  it without arriving or expecting there) that may complete
  a later phase than their issue order shows (Ledger.lean, "Landers"), for P0-6 on an
  `nb_open` not marked certain or a pairing it cannot decide (NamedBarriers.lean), or for
  P1-1..P1-3 pairs that only the lockstep reading, named barriers used with two counts
  in no fixed per-phase pattern or another round of a ledger that does not converge might
  order, P1-1..P1-3 pairs after a wait the P1 ledger finds blocked, P1-2's and P1-3's other
  undecided pairs and P1-2's stores whose bytes meet shared bytes written outside its events
  (KIR change 19; TmemReuse.lean, StoreReuse.lean, ProxyFence.lean). The evaluation-error
  line names the kind (Eval.lean `ErrKind`).
* A role that loads metadata outside the tensor stops there (Eval.lean): P0-1 fails with
  that load, and P0-2..P0-6 and P1-1..P1-3 hold only on runs where every role trace is
  complete. On other runs they are false, listed with the counterexamples that are
  certain anyway: P0-2/P0-4 (P1-1..P1-3) on the clusters whose roles all completed,
  P0-3/P0-5 on the events evaluated (no coverage holes), P0-6 on the CTAs whose roles all
  completed and the single events that ran. A spec without such a counterexample is
  undecided. A role whose `assume` does not hold (KIR change 16) stops the same way,
  without a P0-1 finding, and P0-1 then holds only on complete runs too. The other roles
  of its cluster (its CTA without clusters) may have used a value the broken assumption
  made wrong (a warp-specialize capture), so P0-1, P0-3 and P0-5 list only the
  counterexamples of the clusters where no trace stopped at an `assume`
  (`Run.certainPart`); the `not decided` line and the summary name the assumption.
* On an input that sets an elision flag of the case (`Input.elisions`), the P0-1 and P0-3
  checks are P0-5's (MaskElision.lean); the summary line says so.
* A P0 KIR with `determinism` (KIR change 51) also lists the P2 specs (Determinism.lean) per
  input: P2-1, P2-2 on a CLC schedule input (its run against its reference schedule's, which
  the input names: one more evaluation, shared by the report and the decision) and P2-3.
-/
import KV.Spec.Bounds
import KV.Spec.TripCount
import KV.Spec.Coverage
import KV.Spec.Barrier
import KV.Spec.MaskElision
import KV.Spec.TmemReuse
import KV.Spec.NamedBarriers
import KV.Spec.StoreReuse
import KV.Spec.ProxyFence
import KV.Spec.Global
import KV.Spec.Handoff
import KV.Spec.Counters
import KV.Spec.Determinism

namespace KV

def SpecId.Holds : SpecId → Run → Prop
  | .bounds, r => r.complete ∧ Bounds.Holds r
  | .tripCount, r => r.complete ∧ TripCount.Holds r ∧ Counters.Holds r = true
  | .coverage, r => r.complete ∧ Coverage.Holds r
  | .barrier, r => r.complete ∧ Barrier.Holds r
  | .maskElision, r => r.complete ∧ MaskElision.Holds r
  | .namedBarriers, r => r.complete ∧ NamedBarriers.Holds r
  | .tmemReuse, r => r.complete ∧ TmemReuse.Holds r
  | .storeReuse, r => r.complete ∧ StoreReuse.Holds r
  | .proxyFence, r => r.complete ∧ ProxyFence.Holds r
  | .gwait, r => Global.Holds r = true
  | .reduceOrder, r => r.complete ∧ Determinism.Holds r
  | .schedInvariant, r => r.complete ∧ Determinism.SchedHolds r
  | .nondetStore, r => r.complete ∧ Determinism.NondetHolds r

/-- The decision of `s.Holds r`, by an `if` chain: only the asked spec runs (a `match` on the
enum compiles to code that evaluates every arm before the switch, so each spec's theorem ran
every spec). -/
def SpecId.holdsB (s : SpecId) (r : Run) : Bool :=
  if s matches .bounds then r.complete && decide (Bounds.Holds r)
  else if s matches .tripCount then r.complete && decide (TripCount.Holds r) && Counters.Holds r
  else if s matches .coverage then r.complete && decide (Coverage.Holds r)
  else if s matches .barrier then r.complete && decide (Barrier.Holds r)
  else if s matches .maskElision then r.complete && decide (MaskElision.Holds r)
  else if s matches .namedBarriers then r.complete && decide (NamedBarriers.Holds r)
  else if s matches .tmemReuse then r.complete && decide (TmemReuse.Holds r)
  else if s matches .storeReuse then r.complete && decide (StoreReuse.Holds r)
  else if s matches .proxyFence then r.complete && decide (ProxyFence.Holds r)
  else if s matches .reduceOrder then r.complete && Determinism.noConflict (Determinism.cells r)
  else if s matches .schedInvariant then r.complete && Determinism.schedOk r (Determinism.refRun r)
  else if s matches .nondetStore then r.complete && decide (Determinism.NondetHolds r)
  else Global.Holds r

instance (s : SpecId) (r : Run) : Decidable (s.Holds r) :=
  decidable_of_iff (s.holdsB r = true)
    (by cases s <;> simp [SpecId.holdsB, SpecId.Holds, and_assoc, Determinism.Holds, Determinism.SchedHolds])

/-- Spec `s` holds on the evaluation `x`: a run whose open handoff reads its barrier ledgers
show (`Run.handoffsShown`, KIR change 32; a read they do not show is a limit of the model, as
an evaluation error) and on which `s` holds. -/
def RunHolds (s : SpecId) : Except EvalError Run → Prop
  | .ok r => r.handoffsShown (Thunk.mk fun _ => r.ledgers) = true ∧ s.Holds r
  | .error _ => False

instance (s : SpecId) : (x : Except EvalError Run) → Decidable (RunHolds s x)
  | .ok r => inferInstanceAs (Decidable (r.handoffsShown (Thunk.mk fun _ => r.ledgers) = true ∧ s.Holds r))
  | .error _ => isFalse id

/-- Spec `s` holds for kernel `k` on input `i`. -/
def Holds (s : SpecId) (k : Kernel) (i : Input) : Prop := RunHolds s (eval k i)

instance (s : SpecId) (k : Kernel) (i : Input) : Decidable (Holds s k i) :=
  inferInstanceAs (Decidable (RunHolds s (eval k i)))

/-- The analyses of one run that its report and its decisions share (`checkAll`, Command.lean):
each is computed when first read, at most once (before, the report and every decision computed
their own: three barrier-ledger computations per P0 input, two P1-ledger computations per P1
spec, P0-1's, P0-3's and P0-5's decisions twice and P0-3's targets three times, P0-6's analysis,
P1-1's, P1-2's and P1-3's pair searches twice, and a P0 input with sync tensors its barrier ledgers once
more and P0-7's analysis twice). -/
structure Shared where
  ledgers : Thunk Ledgers
  ledgersP1 : Thunk Ledgers
  /-- `decide (Bounds.EventsOk r)` and `decide (Bounds.NoMetaOob r)` (P0-1, P0-5). -/
  eventsOk : Thunk Bool
  noMetaOob : Thunk Bool
  /-- P0-3's targets as intervals and the sorted intervals the plain stores write in each, and
  `decide (Coverage.Ok r)` from them (`Coverage.okIv_eq`; P0-3, P0-5). -/
  covIvs : Thunk (Array Coverage.ITarget)
  covWritten : Thunk (Array (Array Iv))
  covPartFree : Thunk (Array Bool)
  covOk : Thunk Bool
  named : Thunk NamedBarriers.Out
  /-- The P1 CTAs (P1-1) with the aggregates of their conflicting pairs, and the contexts (P1-2)
  with their conflicting pairs (and the tensormap pairs of two clusters). -/
  tmem : Thunk (Array (TmemReuse.P1Cta × TmemReuse.PairAgg))
  store : Thunk (Array StoreReuse.Out)
  /-- The P1-3 contexts with their conflicting pairs. -/
  proxy : Thunk (Array ProxyFence.Out)
  /-- P0-7's analysis (`Global.analyze` with the barrier ledgers). -/
  global : Thunk Global.Outcome
  /-- P0-2's counter rules (`Counters.analyze` with the barrier ledgers, KIR change 35). -/
  counters : Thunk Counters.Outcome
  /-- P2-1's writes per element, and P2-2's run of the reference schedule (KIR change 51). -/
  cells : Thunk Determinism.Cells
  sched : Thunk (Option (Except EvalError Run))

/-- The shared analyses of `r` with its barrier ledgers `Ls` (`r.ledgers`) and P1 ledgers `L1`
(`r.ledgersP1`). -/
def Shared.ofLedgers (r : Run) (Ls : Thunk Ledgers) (L1 : Thunk Ledgers := Thunk.mk fun _ => r.ledgersP1Par) :
    Shared :=
  let ti : Thunk (Array Coverage.ITarget) := Thunk.mk fun _ => Coverage.itargets r.host
  let tw : Thunk (Array (Array Iv)) := Thunk.mk fun _ => Coverage.sortedWs r ti.get
  let tp : Thunk (Array Bool) := Thunk.mk fun _ => Coverage.partFrees r ti.get
  { ledgers := Ls, ledgersP1 := L1,
    eventsOk := Thunk.mk fun _ => Bounds.eventsOkPar r,
    noMetaOob := Thunk.mk fun _ => Bounds.noMetaOobPar r,
    covIvs := ti, covWritten := tw, covPartFree := tp,
    covOk := Thunk.mk fun _ => Coverage.okIvWith ti.get tw.get tp.get r,
    named := Thunk.mk fun _ => NamedBarriers.analyze r,
    tmem := Thunk.mk fun _ => TmemReuse.withPairs (TmemReuse.cols r) (TmemReuse.p1Ctas r L1.get),
    store := Thunk.mk fun _ => StoreReuse.withPairs r L1.get,
    proxy := Thunk.mk fun _ => ProxyFence.withPairs r L1.get,
    global := Thunk.mk fun _ => Global.analyze r Ls.get,
    counters := Thunk.mk fun _ => Counters.analyze r Ls.get,
    cells := Thunk.mk fun _ => Determinism.cells r,
    sched := Thunk.mk fun _ => Determinism.refRun r }

def Shared.of (r : Run) : Shared := Shared.ofLedgers r (Thunk.mk fun _ => r.ledgersPar)

/-- P0-1's decision from the shared analyses (`Bounds.holdsPar`). -/
def Shared.bounds (sh : Shared) (r : Run) : Bool := (r.elided || sh.eventsOk.get) && sh.noMetaOob.get

/-- P0-3's decision from the shared analyses (`Coverage.decide_holds`). -/
def Shared.coverage (sh : Shared) (r : Run) : Bool := r.elided || sh.covOk.get

/-- P0-5's decision from the shared analyses (`MaskElision.decide_holds`). -/
def Shared.maskElision (sh : Shared) (r : Run) : Bool := !r.elided || (sh.eventsOk.get && sh.covOk.get)

/-- `s.holdsB r` from the shared analyses `sh = Shared.of r` (`holdsWith_of`). -/
def SpecId.holdsWith (s : SpecId) (r : Run) (sh : Shared) : Bool :=
  if s matches .bounds then r.complete && sh.bounds r
  else if s matches .tripCount then r.complete && decide (TripCount.HoldsWith sh.ledgers.get) && sh.counters.get.ok
  else if s matches .coverage then r.complete && sh.coverage r
  else if s matches .barrier then r.complete && decide (Barrier.HoldsWith sh.ledgers.get)
  else if s matches .maskElision then r.complete && sh.maskElision r
  else if s matches .namedBarriers then r.complete && sh.named.get.ok
  else if s matches .tmemReuse then r.complete && TmemReuse.holdsB (TmemReuse.cols r) sh.tmem.get
  else if s matches .storeReuse then r.complete && StoreReuse.holdsOnB sh.store.get
  else if s matches .proxyFence then r.complete && ProxyFence.holdsOnB sh.proxy.get
  else if s matches .reduceOrder then r.complete && Determinism.noConflict sh.cells.get
  else if s matches .schedInvariant then r.complete && Determinism.schedOk r sh.sched.get
  else if s matches .nondetStore then r.complete && decide (Determinism.NondetHolds r)
  else r.complete && sh.global.get.ok

theorem NamedBarriers.decide_holds (r : Run) :
    decide (NamedBarriers.Holds r) = (NamedBarriers.analyze r).ok := by
  rw [Bool.eq_iff_iff, decide_eq_true_iff]; rfl

theorem holdsWith_of (s : SpecId) (r : Run) : s.holdsWith r (Shared.of r) = s.holdsB r := by
  have hb : (Shared.of r).bounds r = decide (Bounds.Holds r) := by
    rw [← Bounds.holdsPar_eq]; rfl
  have hc : (Shared.of r).coverage r = decide (Coverage.Holds r) := by
    rw [Coverage.decide_holds, ← Coverage.okIv_eq]; rfl
  have hm : (Shared.of r).maskElision r = decide (MaskElision.Holds r) := by
    rw [MaskElision.decide_holds, ← Coverage.okIv_eq, ← Bounds.eventsOkPar_eq]; rfl
  have ht : TmemReuse.holdsB (TmemReuse.cols r) (Shared.of r).tmem.get = decide (TmemReuse.Holds r) := by
    show TmemReuse.holdsB (TmemReuse.cols r)
      (TmemReuse.withPairs (TmemReuse.cols r) (TmemReuse.p1Ctas r r.ledgersP1Par)) = _
    rw [Run.ledgersP1Par_eq]; exact TmemReuse.holdsB_eq _ _
  have hs : StoreReuse.holdsOnB (Shared.of r).store.get = decide (StoreReuse.Holds r) := by
    show StoreReuse.holdsOnB (StoreReuse.withPairs r r.ledgersP1Par) = _
    rw [Run.ledgersP1Par_eq]; exact StoreReuse.holdsOnB_eq r _
  have hp : ProxyFence.holdsOnB (Shared.of r).proxy.get = decide (ProxyFence.Holds r) := by
    show ProxyFence.holdsOnB (ProxyFence.withPairs r r.ledgersP1Par) = _
    rw [Run.ledgersP1Par_eq]; exact ProxyFence.holdsOnB_eq r _
  have hl : (Shared.of r).ledgers.get = r.ledgers := Run.ledgersPar_eq r
  have hn : (Shared.of r).named.get = NamedBarriers.analyze r := rfl
  have hg : (Shared.of r).global.get = Global.analyze r r.ledgers := by
    show Global.analyze r r.ledgersPar = _
    rw [Run.ledgersPar_eq]
  have hk : (Shared.of r).counters.get = Counters.analyze r r.ledgers := by
    show Counters.analyze r r.ledgersPar = _
    rw [Run.ledgersPar_eq]
  have hd : (Shared.of r).cells.get = Determinism.cells r := rfl
  have hr : (Shared.of r).sched.get = Determinism.refRun r := rfl
  cases s <;> cases h : r.complete <;>
    simp [SpecId.holdsWith, SpecId.holdsB, h, hb, hc, hm, ht, hs, hp, hl, hn, hg, hk, hd, hr, TripCount.Holds,
      Barrier.Holds, NamedBarriers.decide_holds, Global.Holds, Counters.Holds]

theorem decide_holds (s : SpecId) (r : Run) : decide (s.Holds r) = s.holdsB r := by
  have e : s.Holds r ↔ s.holdsB r = true := by
    cases s <;> simp [SpecId.holdsB, SpecId.Holds, and_assoc, Determinism.Holds, Determinism.SchedHolds]
  rw [Bool.eq_iff_iff, decide_eq_true_iff]
  exact e

structure SpecResult where
  spec : SpecId
  holds : Bool
  issues : Array Issue
  /-- Findings that do not affect the verdict (references/specs.md). -/
  notes : Array Issue
  /-- Some issue is a certain counterexample (a `not decided` line is not one). A spec that
  does not hold without one is undecided on the input; on an input whose evaluation fails
  every spec is certain iff the error is a `kernel` error. -/
  certain : Bool

/-- The trace stopped at an `assume` that does not hold. -/
def RoleTrace.assumeStop (t : RoleTrace) : Bool :=
  t.stopped && match t.why with
    | .assume .. => true
    | .metaOob | .blocked .. => false

/-- Some role trace of `r` stopped at an `assume` that does not hold. -/
def Run.assumeStopped (r : Run) : Bool := r.ctas.any (·.roles.any (·.assumeStop))

/-- `r` with every role trace of each cluster (each CTA without clusters) in which some
trace stopped at an `assume` emptied and marked stopped: the events there may rest on a
value the broken assumption made wrong (a warp-specialize capture another role read), so
none of them is a certain counterexample. -/
def Run.certainPart (r : Run) : Run :=
  let bad := (r.ctas.filter (·.roles.any (·.assumeStop))).map (r.host.clusterOf ·.pid)
  { r with ctas := r.ctas.map fun c =>
      if bad.contains (r.host.clusterOf c.pid) then
        { c with roles := c.roles.map fun t => { t with events := #[], stopped := true } }
      else c }

/-- Without a trace stopped at an `assume`, `r.certainPart` is `r` (the report then takes
P0-3's and P0-5's lines from the shared intervals, `SpecId.resultWith`). -/
theorem Run.certainPart_eq_self (r : Run) (h : r.assumeStopped = false) : r.certainPart = r := by
  have hbad : (r.ctas.filter (·.roles.any (·.assumeStop))) = #[] := by
    simp only [Run.assumeStopped, Array.any_eq_false] at h
    apply Array.filter_eq_empty_iff.mpr
    intro a ha
    obtain ⟨i, hi, rfl⟩ := Array.getElem_of_mem ha
    exact h i hi
  unfold Run.certainPart
  simp [hbad]

/-- Spec `s`'s result with verdict `holds` and its part of the P1 summary line (P1-1: accesses,
conflicting pairs, those after a blocked wait if any, named barriers, blocked waits; P1-2: bulk
stores, writes, unordered pairs; P1-3: generic and async-proxy accesses, proxy fences, unordered
pairs), from one analysis of the shared pair searches `sh` (`s` is `.tmemReuse`, `.storeReuse`
or `.proxyFence`). -/
def SpecId.p1Part (s : SpecId) (r : Run) (sh : Shared) (holds : Bool) : SpecResult × String :=
  let slots (named : Nat) (incons : Array Int) (blocked : Nat) : String :=
    s!"{named} named-barrier slot(s)" ++
      (if incons.isEmpty then "" else s!" (inconsistent: ids {incons.toList})") ++ s!", {blocked} blocked wait(s)"
  if s matches .tmemReuse then
    let o := TmemReuse.analyze.analyzeWith r sh.tmem.get
    ({ spec := s, holds, issues := o.issues, notes := o.notes, certain := o.certain },
     s!"{o.accesses} TMEM accesses, {o.pairs} conflicting pair(s) classified ({o.lockOnly} ordered only under the lockstep contents" ++
       (if o.afterBlocked == 0 then "" else s!", {o.afterBlocked} unordered after a blocked wait") ++ "), " ++
       slots o.named o.inconsistent o.blocked)
  else if s matches .storeReuse then
    let o := StoreReuse.analyze.analyzeWith r sh.store.get
    ({ spec := s, holds, issues := o.issues, notes := o.notes, certain := o.certain },
     s!"P1-2: {o.stores} bulk store(s){if o.met = 0 then "" else s!" ({o.met} meeting shared bytes written outside the events)"}, " ++
       s!"{o.writes} write(s), {o.pairs} unordered conflicting pair(s) ({o.undecided} undecided), " ++
       slots o.named o.inconsistent o.blocked)
  else
    let o := ProxyFence.analyze.analyzeWith r sh.proxy.get
    ({ spec := s, holds, issues := o.issues, notes := o.notes, certain := o.certain },
     s!"P1-3: {o.gens} generic and {o.asys} async-proxy shared-memory access(es) ({o.landings} landing(s)" ++
       (if o.met = 0 then "" else s!", {o.met} meeting shared bytes accessed outside the events") ++ "), " ++
       s!"{o.fences} proxy fence(s), {o.pairs} unordered conflicting pair(s) ({o.undecided} undecided), " ++
       slots o.named o.inconsistent o.blocked)

/-- Verdict, counterexamples and notes of spec `s` on run `r` from the shared analyses `sh`
(`Shared.of r`); the verdict is the decision `s.holdsWith r sh` (`holdsWith_of`: `s.Holds r`'s). -/
def SpecId.resultWith (s : SpecId) (r : Run) (sh : Shared) : SpecResult :=
  let holds := s.holdsWith r sh
  let un := undecided r
  -- `un` and `undec` (P0-2, P0-4: clusters whose ledger did not converge; P0-2: a static
  -- waiter that misses a data-ready slot another role waits on; P0-4: slots whose landers'
  -- bytes balance only if a landing completes a later phase than its issue order shows) are
  -- the only issues of a P0 spec that are not certain counterexamples.
  let p0 (own nts : Array Issue) (undec : Array Issue := #[]) : SpecResult :=
    { spec := s, holds, issues := un ++ undec ++ own, notes := nts, certain := !own.isEmpty }
  match s with
  | .bounds =>
    -- `Bounds.issues r.certainPart`, without its event lines where the shared decision accepted
    -- every event (`Bounds.issuesWith_eq`; `r.certainPart` is `r` without an `assume` stop)
    let own := if r.assumeStopped then Bounds.issues r.certainPart else Bounds.issuesWith sh.eventsOk.get r
    { spec := s, holds, issues := (if r.assumeStopped || r.hangs then un else #[]) ++ Bounds.undecided r.certainPart ++ own,
      notes := Bounds.notes r, certain := !own.isEmpty }
  | .tripCount =>
    let Ls := sh.ledgers.get
    let o := sh.counters.get
    p0 (TripCount.issues r.host Ls ++ o.fails) (TripCount.notes r.host Ls ++ o.notes)
      (unconverged r.host Ls ++ TripCount.undecided r.host Ls ++ o.undec)
  | .coverage =>
    -- `Coverage.issues r.certainPart` and `Coverage.notes r` from the shared intervals:
    -- `r.certainPart` is `r` unless a trace stopped at an `assume` (`Run.certainPart_eq_self`);
    -- then its written intervals differ and are computed apart; none where the shared decision
    -- holds, as `Ok r` leaves none (`Coverage.okIssues_of_ok`, `Coverage.okIv_eq`)
    let issues := if r.elided then #[]
      else if r.assumeStopped then Coverage.okIssuesFast r.certainPart
      else if sh.covOk.get then #[]
      else Coverage.okIssuesIv sh.covIvs.get sh.covWritten.get sh.covPartFree.get r
    let notes := if r.elided then #[] else Coverage.okNotesIv sh.covIvs.get r
    p0 issues notes (if r.elided then #[] else Coverage.unknownUndecided r)
  | .barrier =>
    let Ls := sh.ledgers.get
    p0 (Barrier.issues r.host Ls) (Barrier.notes r.host Ls ++ Barrier.placedNotes r)
      (unconverged r.host Ls ++ Barrier.undecided r.host Ls)
  | .maskElision =>
    -- `MaskElision.issues r.certainPart` and `MaskElision.notes r` from the shared intervals, as
    -- for P0-3
    let issues := if !r.elided then #[]
      else if r.assumeStopped then Bounds.eventsIssues r.certainPart ++ Coverage.okIssuesFast r.certainPart
      else Bounds.eventsIssues r ++ (if sh.covOk.get then #[] else Coverage.okIssuesIv sh.covIvs.get sh.covWritten.get sh.covPartFree.get r)
    let notes := if !r.elided then #[] else Bounds.eventsNotes r ++ Coverage.okNotesIv sh.covIvs.get r
    p0 issues notes (if !r.elided then #[] else
      Bounds.eventsUndecided r.certainPart ++ Coverage.unknownUndecided r)
  | .namedBarriers =>
    let o := sh.named.get
    { spec := s, holds, issues := un ++ o.certain ++ o.undecided, notes := #[], certain := !o.certain.isEmpty }
  | .tmemReuse | .storeReuse | .proxyFence => (s.p1Part r sh holds).1
  | .gwait =>
    let o := sh.global.get
    { spec := s, holds, issues := o.issues, notes := #[], certain := o.certain }
  | .reduceOrder =>
    -- certain conflicts of `r.certainPart`'s cells: the shared ones unless a trace stopped at
    -- an `assume` (`Run.certainPart_eq_self`)
    let cs := if r.assumeStopped then Determinism.cells r.certainPart else sh.cells.get
    p0 (Determinism.issuesOf r.host cs) #[] (Determinism.undecidedOf r.host sh.cells.get)
  | .schedInvariant =>
    let (own, undec, nts) := Determinism.schedLines r sh.sched.get
    p0 own nts undec
  | .nondetStore => p0 (Determinism.nondetLines r.certainPart true) #[] (Determinism.nondetLines r false)


structure Report where
  kernel : String
  input : Input
  error : Option EvalError
  summary : String
  results : List SpecResult

/-- " in clusters (2,1,1)" for a cluster launch, else "". -/
def clusterStr (h : Host) : String := if h.csize ≤ 1 then "" else s!" in clusters {pidStr h.cluster}"

/-- The report of kind `kind` (0 the P0 report, 1 the P1 report, 2 the P0-6 report) on the
specs `ss` (those the KIR is decided for, frontend/kir.py `labels`: the P0 specs `SpecId.all`
and with sync tensors P0-7, the P1 specs its `p1` names, or `SpecId.nb`) of kernel `k` on input
`i` from its evaluation `x` (`eval k i`; `checkAll` shares
one evaluation and its analyses between the report and the theorems, Command.lean): the summary
line, then each spec's verdict, counterexamples and notes. The summary line names the grid, the
CTAs and the roles, then
* P0: the events, the role traces that stop (blocked forever at a take, `Run.hangs`), the
  elision flags the input sets, and with sync tensors the stores, takes and claims
  (`Global.summary`);
* P1 (references/specs.md, "P1-1", "P1-2", "P1-3"): the events, per P1 spec its counts (`SpecId.p1Part`),
  the role traces that stop;
* P0-6 (references/specs.md, "P0-6"): named barrier operations, `nb_open` events, `nb_rep` regions
  reached, the arrivals the warp-ahead reading holds. -/
def report (kind : Nat) (ss : List SpecId) (k : Kernel) (i : Input) (x : Except EvalError Run) : Report :=
  match x with
  | .error e => failed ss k i e
  | .ok r =>
    let sh := Shared.of r
    match r.handoffError sh.ledgers with
    | some e => failed ss k i e
    | none => reportRun kind ss k i r sh
where
  /-- The report of an evaluation error (or an open handoff read the ledgers do not show,
  `Run.handoffError`): no spec holds. -/
  failed (ss : List SpecId) (k : Kernel) (i : Input) (e : EvalError) : Report :=
    { kernel := k.kernel, input := i, error := some e, summary := "",
      results := ss.map fun s =>
        match s, e.certainStop with
        | .bounds, some (ev, ctx) =>
          -- a role's certain out-of-bounds access before the limit (`withCertainStop`)
          { spec := s, holds := false, issues := #[stopIssue k ev ctx], notes := #[], certain := true }
        | _, _ => { spec := s, holds := false, issues := #[], notes := #[], certain := e.kind == .kernel } }
  /-- The P0-1 counterexample of a certain out-of-bounds access `ev` that stopped a role
  (`EvalError.certainStop`), as `Bounds.oobIssues` words it. -/
  stopIssue (k : Kernel) (ev : TEvent) (ctx : String) : Issue :=
    let name (t : Nat) : String := ((k.tensors[t]?).map (·.name)).getD "?"
    let msg := match ev.ev with
      | .metaOob t idx shape =>
        s!"load {name t}{idx.toList} outside the metadata tensor (shape {shape.toList}): an out-of-bounds global read, by a role whose values the input fixes, so certain; the role stops there, so a later limit of the model leaves the other specs undecided"
      | .syncOob t idx =>
        s!"sync access {name t}[{idx}] outside the sync tensor: an out-of-bounds global access, by a role whose values the input fixes, so certain; the role stops there, so a later limit of the model leaves the other specs undecided"
      | _ => "an out-of-bounds access"
    { loc := ev.loc, context := ctx, msg }
  /-- The report of a run from the shared analyses `sh` (`Shared.of r`). -/
  reportRun (kind : Nat) (specs : List SpecId) (k : Kernel) (i : Input) (r : Run) (sh : Shared) : Report :=
    let stops := r.stops
    let stopped (what : String) : String :=
      if stops.isEmpty then "" else s!"; {stops.size} role trace(s) stop at {stopReasons stops (detail := false)}, so {what} not decided"
    let head := s!"grid {pidStr r.host.grid}{clusterStr r.host}: {r.ctas.size} CTA(s) x {k.roles.length} role(s)"
    let (summary, results) :=
      if kind = 1 then
        let parts := specs.map fun s => s.p1Part r sh (s.holdsWith r sh)
        (s!"{head}, {r.events} events; P1: " ++ "; ".intercalate (parts.map (·.2)) ++
           stopped s!"{", ".intercalate (specs.map (·.label))} {if specs.length = 1 then "is" else "are"}",
         parts.map (·.1))
      else if kind = 2 then
        let (ops, opens, reps) := NamedBarriers.counts r
        let held := sh.named.get.held
        let heldStr := if held == 0 then "" else s!", {held} arrival(s) held under the warp-ahead reading"
        (s!"{head}; P0-6: {ops} named barrier operation(s), {opens} not counted (nb_open), {reps} repeated region(s) reached{heldStr}",
         specs.map (·.resultWith r sh))
      else
        (s!"{head}, {r.events} events" ++
           (if !stops.isEmpty && r.hangs then
              s!"; {stops.size} role trace(s) are blocked forever at a take of a tagged word, so P0-1..P0-5 are not decided"
            else stopped s!"{if r.assumeStopped then "P0-1" else "P0-2"}..P0-5 are") ++
           (match i.elisions with
            | [] => ""
            | fs => s!"; elision flag(s) {", ".intercalate fs} set: the P0-1 and P0-3 checks of this input are reported under P0-5") ++
           (if r.host.hasSync then s!"; global sync: {Global.summary r}" else ""),
         specs.map (·.resultWith r sh))
    { kernel := k.kernel, input := i, error := none, summary, results }

/-- The P0 report of the specs `ss` of a P0 KIR (P0-1..P0-5, and P0-7 with sync tensors:
frontend/kir.py `labels`). -/
def runCase (k : Kernel) (i : Input) (ss : List SpecId := SpecId.all) : Report :=
  report 0 ss k i (eval k i)

/-- The P1 report of the P1 specs `ss` of a P1 KIR. -/
def runP1 (k : Kernel) (i : Input) (ss : List SpecId) : Report := report 1 ss k i (eval k i)

def runNb (k : Kernel) (i : Input) : Report := report 2 SpecId.nb k i (eval k i)

/-- Counterexample lines, and note lines, printed per spec beyond one per loc. -/
def maxShown : Nat := 12

/-- Lines `pre ++ line`: the first issue at every distinct loc (so a report names every
source line involved), then the others in order up to `maxShown` lines in all, then a
count of the rest. -/
def shown (pre : String) (xs : Array Issue) : Array String := Id.run do
  let mut locs : Array Loc := #[]
  let mut firsts := #[]
  let mut rest := #[]
  for x in xs do
    if locs.contains x.loc then
      rest := rest.push x
    else
      locs := locs.push x.loc
      firsts := firsts.push x
  let pick := firsts ++ rest.extract 0 (maxShown - firsts.size)
  return pick.map (s!"  {pre}" ++ ·.render) ++
    (if xs.size > pick.size then #[s!"  {pre}... {xs.size - pick.size} more"] else #[])

def Report.render (rep : Report) : String := Id.run do
  let flags := rep.input.flags.map fun (k, v) => s!"{k}={v}"
  let mut out := #[s!"== {rep.kernel} / input {rep.input.name}" ++
    (if flags.isEmpty then "" else s!" (flags {", ".intercalate flags})")]
  match rep.error with
  | some e =>
    let consequence := if e.kind == .limit && e.certainStop.isSome
      then "a limit of the model: no spec but P0-1 is decided on this input, whose certain counterexample an earlier role's out-of-bounds access gives"
      else e.kind.consequence
    out := out.push s!"evaluation error ({e.kind.label}): {if e.loc.isEmpty then "?" else e.loc}: {e.context}: {e.msg} ({consequence})"
  | none => out := out.push rep.summary
  let mut verdicts := #[]
  let mut noteCounts := #[]
  let mut undecided := #[]
  for res in rep.results do
    -- The verdict comes from the decision procedure; the finder only explains it.
    let consistent := rep.error.isSome || res.holds == res.issues.isEmpty
    let v := if !consistent then "INCONSISTENT" else if res.holds then "PASS" else "FAIL"
    out := out.push s!"{res.spec.label} {res.spec.title}: {v}"
    out := out ++ shown "" res.issues
    if !consistent then
      out := out.push "  internal error: the decision procedure and the counterexample finder disagree"
    out := out ++ shown "note: " res.notes
    verdicts := verdicts.push s!"VERDICT {rep.input.name} {res.spec.label} {v}"
    if !res.notes.isEmpty then
      noteCounts := noteCounts.push s!"NOTES {rep.input.name} {res.spec.label} {res.notes.size}"
    -- A refuted spec without a certain counterexample: neither proved nor violated.
    if consistent && !res.holds && !res.certain then
      undecided := undecided.push s!"UNDECIDED {rep.input.name} {res.spec.label}"
  return "\n".intercalate (out ++ verdicts ++ noteCounts ++ undecided).toList

instance : ToString Report := ⟨Report.render⟩

end KV
