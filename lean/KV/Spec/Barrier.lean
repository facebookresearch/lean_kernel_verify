/-
Copyright (c) Meta Platforms, Inc. and affiliates.

This source code is licensed under the MIT license found in the
LICENSE file in the root directory of this source tree.
-/

/-
P0-4: mbarrier protocol (references/specs.md), per CTA and mbarrier slot. A violation is
certain in the extracted model:

* a wait parity other than 0 or 1;
* a stale wait: a repeated parity that the phase classification (Ledger.lean) justifies
  neither as a re-check nor as a skip, not even as a skip presumed under the lockstep
  credit, so it can return at once or wait for a later phase depending on timing (a role that changes parity on every wait alternates p0, 1-p0, ...
  from its start convention, p0 = 0 consumer, 1 producer);
* on a slot that receives TMA bytes, a role whose first wait synchronizes with phase 0
  (parity 1 on the fresh barrier): it passes before any byte lands;
* in a phase some role waits for (at most the highest phase a role's waits need):
  expect_tx bytes != tma_load bytes landing in it;
* TMA bytes landing in a phase nobody waits for, or on a slot nobody waits on: no wait
  ever synchronizes with that load (phase K + 1 is the last phase, so every such load is
  in a phase up to K + 1);
* a tma_load of a role that arrives or expects on the slot not covered by earlier expect_tx
  bytes of its role in its phase (or by no expect_tx of its role at all), or transaction
  bytes whose phase is unknown (Ledger.lean, lockstep phase contents);
* KIR change 26, on a slot an `mbarrier.inval` ends and only the invalidating role uses: a
  `commit_arrive` in a phase none of its waits observes (all precede the inval), so its
  MMAs may complete after the inval. Its TMA bytes are covered by the clauses above (none
  may land in a phase nobody waits for), and an event after the inval is a kernel error
  (Eval.lean) until a `bar_init` of the role starts the slot's next lifetime (KIR change 33),
  a slot of its own here;
* KIR change 44, on a slot an `mbarrier.inval` ends that other roles use too: an event of
  another role on it that surely happens after the inval (Ledger.lean, "Invalidation");
  where happens-before does not order each of their events on it before the inval, or the
  slot's asynchronous arrivals and landed bytes are not shown complete before it, the slot
  is not decided (`invalUndecided`; with a second lifetime, or in a P1 KIR, the evaluation
  stops at a model limit instead, Eval.lean `sharedLifetime`).

The transaction clauses (the last three, `SlotLedger.TxOk`) fail only if they fail under
every share assignment that fits the lockstep contents (Ledger.lean; the counterexamples
show the attribution under the representative one). Bytes a role lands on the slot without
arriving or expecting there (a lander: another CTA's role, or a loader of the slot's CTA
whose slot another role arms) are put in the first phase they can complete by its issue
order; if the clauses
fail under some share assignment only because such a landing may complete a later phase,
the slot is not decided and lists only the `not decided` line for them (`undecided`,
Ledger.lean "Landers").

Notes (no effect on the verdict): laps (a wait after the role's first one on the slot that
synchronizes with phase k+2 or later instead of the phase k after its previous wait,
because phase k+1 surely completed before it: intended if the role skips phases on
purpose, a wrong phase if not); expect_tx bytes with no load in a phase nobody waits for
(transaction bytes pending after the last wait, e.g. CUTLASS producer_tail's trailing
arrive_and_expect_tx), expect_tx bytes on a slot nobody waits on, and barrier indexes outside
their array that the evaluation took to the slot their address holds (KIR change 25,
`placedNotes`: intended where the compiler folds one array's offset into another's, a bug of
the kernel if its source indexes the array out of range).

P0-4 is decided on the CTAs whose roles all ran to their end; an input with a stopped
role trace (an out-of-bounds metadata load, P0-1, or an assumption that does not hold)
leaves it undecided (Check.lean), and so does a cluster whose barrier ledger does not
converge (Ledger.lean, `unconverged`).
-/
import KV.Spec.Ledger

namespace KV.Barrier

def WaitOk (w : WaitRec) : Prop := (w.parity = 0 ∨ w.parity = 1) ∧ w.stale = none

/-- Phase the role's first wait on the slot synchronizes with. -/
def firstPhase (rs : RoleSlot) : Option Int := rs.waits[0]?.map (·.phase)

def RoleOk (L : SlotLedger) (rs : RoleSlot) : Prop :=
  (∀ w ∈ rs.waits, WaitOk w) ∧ (0 < L.tmaBytes → firstPhase rs ≠ some 0)

/-- The waits are well formed and the transaction bytes, attributed under the first fitting
share assignment that explains them (Ledger.lean), satisfy the transaction clauses. -/
def SlotOk (L : SlotLedger) : Prop := L.converged ∧ (∀ rs ∈ L.roles, RoleOk L rs) ∧ L.TxOk ∧ L.InvalOk

instance (L : SlotLedger) : Decidable (SlotOk L) := by
  unfold SlotOk RoleOk WaitOk SlotLedger.InvalOk; infer_instance

def HoldsWith (Ls : Ledgers) : Prop := ∀ c ∈ Ls, ∀ L ∈ c.2, SlotOk L

instance (Ls : Ledgers) : Decidable (HoldsWith Ls) := by unfold HoldsWith; infer_instance

/-- P0-4 on one run (its complete CTAs). -/
def Holds (r : Run) : Prop := HoldsWith r.ledgers

instance (r : Run) : Decidable (Holds r) := by unfold Holds; infer_instance

def ctx (h : Host) (pid : Nat × Nat × Nat) (L : SlotLedger) (role : Option Nat) : String :=
  h.slotCtx pid L.slot ++ ((role.map fun r => s!" role {h.gRoleName pid r}").getD "")

def bytesMsg (p : TxPhase) : String := s!"phase {p.phase}: expect_tx {p.expect} bytes != tma_load {p.landed} bytes"

def uncoveredMsg (u : Uncovered) : String :=
  match u.phase with
  | some p => s!"tma_load not covered by an earlier expect_tx of this role in phase {p} ({u.bytes} bytes uncovered)"
  | none => "tma_load not covered by an earlier expect_tx of this role (it issued none on the slot before it)"

/-- How a phase surely completed before a wait. -/
def evidenceMsg (h : Host) (cid : Nat × Nat × Nat) (e : Evidence) : String :=
  if e.wait then s!"role {h.gRoleName cid e.role}'s wait at {e.loc} needs it and surely returned before"
  else s!"the arrivals that surely precede it reach the phase at role {h.gRoleName cid e.role}'s arrive at {e.loc}"

def slotIssues (h : Host) (pid : Nat × Nat × Nat) (L : SlotLedger) : Array Issue := Id.run do
  let mut out := #[]
  for rs in L.roles do
    let ps := (rs.waits.map (·.parity)).toList.take 8
    let conv := if rs.firstParity = 1 then "producer" else "consumer"
    for w in rs.waits do
      if w.parity != 0 && w.parity != 1 then
        out := out.push { loc := w.loc, context := ctx h pid L rs.role, msg := s!"wait parity {w.parity} (only 0 and 1 exist)" }
    if let some (i, w, before, need) := (rs.waits.zipIdx.findSome? fun (w, i) => w.stale.map fun (b, n) => (i, w, b, n)) then
      out := out.push { loc := w.loc, context := ctx h pid L rs.role,
                        msg := s!"wait #{i} has parity {w.parity}, expected {1 - w.parity} ({conv} convention, sequence {ps}): it repeats the previous parity, but {before} arrival(s) may precede it and {need} complete the next phase, which is not sure to complete first either, so it can return at once or wait for a later phase" }
    if 0 < L.tmaBytes && firstPhase rs = some 0 then
      if let some w := rs.waits[0]? then
        out := out.push { loc := w.loc, context := ctx h pid L rs.role,
                          msg := s!"first wait has parity 1 on a slot that receives TMA bytes: it passes on the fresh barrier, before any byte lands (a consumer of the data starts at parity 0)" }
  for p in L.txPhases do
    if p.phase ≤ L.waited && p.expect != p.landed && !L.txUndecided then
      out := out.push { loc := p.loc, context := ctx h pid L none, msg := s!"{bytesMsg p} landing in it" }
    if L.waited < p.phase && p.landed != 0 then
      out := out.push { loc := p.loc, context := ctx h pid L none,
                        msg := s!"phase {p.phase}: {p.landed} TMA bytes land in it, but the waits observe phases up to {L.waited}: no wait synchronizes with the load (its data is read unsynchronized or never, and it may still write shared memory after the CTA exits; e.g. an arrive before its expect_tx or an extra completion shifts the waits against the data)" }
  if L.waited ≤ 0 && L.tmaBytes != 0 then
    out := out.push { loc := L.firstLoc, context := ctx h pid L none,
                      msg := s!"{L.tmaBytes} TMA bytes land on the slot, but nobody waits on it: no wait synchronizes with the loads" }
  for u in L.uncovered do
    out := out.push { loc := u.loc, context := ctx h pid L u.role, msg := uncoveredMsg u }
  if let some (r, _, iloc) := L.invals[0]? then
    for (c, loc) in L.unobservedCommits do
      out := out.push { loc, context := ctx h pid L none,
                        msg := s!"the commit_arrive arrives in phase {(c + L.count - 1) / L.count} when its MMAs complete, but the waits on the slot observe phases up to {L.waited} before its mbarrier.inval at {iloc}: the MMAs may complete after the inval (an mbarrier invalidated with a pending arrival: undefined in PTX)" }
    for (o, loc) in L.invalOrder.after do
      out := out.push { loc, context := ctx h pid L (some o),
                        msg := s!"this event on the slot surely happens after its mbarrier.inval at {iloc} (role {h.gRoleName pid r}): an mbarrier operation on an invalidated object (undefined in PTX)" }
  if let some (r, loc) := L.unattributed[0]? then
    let why := if L.contents.isNone then "the arriving roles have no lockstep contents (P0-2)"
      else "the role does not arrive on the slot in every waited phase (an expect_tx and the arrive of its phase must be in the same role)"
    out := out.push { loc, context := ctx h pid L (some r),
                      msg := s!"{L.unattributed.size} transaction event(s) cannot be attributed to a phase: {why}" }
  return out

def slotNotes (h : Host) (pid : Nat × Nat × Nat) (L : SlotLedger) : Array Issue := Id.run do
  let mut out := #[]
  for rs in L.roles do
    let conv := if rs.firstParity = 1 then "producer" else "consumer"
    for (w, i) in rs.waits.zipIdx do
      if let some (k, e) := w.lapped then
        if 0 < i then
          out := out.push { loc := w.loc, context := ctx h pid L rs.role,
                            msg := s!"wait #{i} (parity {w.parity}, {conv} convention) synchronizes with phase {w.minPhase}, not phase {k} after its previous wait: phase {k + 1} surely completed before it ({evidenceMsg h pid e}); intended if the role skips phases (e.g. it waits once per tile on a slot that completes an odd number of phases per tile), else it observes the wrong phase" }
  if L.waited ≤ 0 && L.tmaBytes = 0 && L.expectBytes != 0 then
    out := out.push { loc := L.firstLoc, context := ctx h pid L none,
                      msg := s!"expect_tx {L.expectBytes} bytes != tma_load 0 bytes, and nobody waits on the slot" }
  for p in L.txPhases do
    if L.waited < p.phase && p.landed = 0 && p.expect != 0 then
      out := out.push { loc := p.loc, context := ctx h pid L none,
                        msg := s!"{bytesMsg p}, and nobody waits for this phase (transaction bytes pending after the last wait)" }
  return out

/-- The `not decided` line of a slot whose transaction bytes break P0-4 only through the
lower bounds of a lander's phases (Ledger.lean, "Landers"). -/
def undecidedSlot (h : Host) (pid : Nat × Nat × Nat) (L : SlotLedger) : Array Issue :=
  if !L.txUndecided then #[] else
  match L.txPhases.find? fun p => p.phase ≤ L.waited && p.expect != p.landed with
  | none => #[]
  | some p =>
    let who := ", ".intercalate ((L.roles.filter (·.lander)).map (h.gRoleName pid ·.role)).toList
    #[{ loc := p.loc, context := ctx h pid L none,
        msg := s!"not decided on this input: role(s) {who} land transaction bytes on the slot without arriving or expecting bytes there, and the barrier events do not show which phase each landing completes: with each put in the first phase it can complete by its issue order (after the phases that surely completed before it is issued), phase {p.phase} receives {p.landed} bytes for expect_tx {p.expect} bytes while the waited phases receive the bytes they expect in all, so a landing may complete a later phase instead, depending on an order the ledger does not see (e.g. a named barrier, which P0 does not model, or an order carried only by transaction bytes); the lines of this spec that are not `not decided` lines are certain counterexamples" }]

/-- Notes of P0-4 on run `r`: each barrier index that left its array and that the evaluation
took to the slot its address holds (KIR change 25, Eval.lean `slotOf`), once per loc. -/
def placedNotes (r : Run) : Array Issue := Id.run do
  let mut out : Array Issue := #[]
  for c in r.ctas do
    for t in c.roles do
      for (loc, what) in t.placed do
        unless out.any (·.loc == loc) do
          out := out.push { loc, context := s!"cta {pidStr c.pid} role {r.host.roleName t.role}",
                            msg := s!"barrier index {what}, by its address (KIR change 25): intended where the compiler folds one barrier array's offset into another's (e.g. strength-reduced induction variables), a bug of the kernel if its source indexes the array out of range" }
  return out

/-- KIR changes 26 and 44: the `not decided` line of a slot an `mbarrier.inval` ends while other
roles use it, where happens-before does not show the inval after each of their events on it
(none surely follows it: a certain counterexample, `slotIssues`) or the slot's asynchronous
arrivals and landed bytes complete before the inval (`SlotLedger.InvalOk`). -/
def invalUndecided (h : Host) (pid : Nat × Nat × Nat) (L : SlotLedger) : Array Issue :=
  match L.invals[0]? with
  | some (r, _, loc) =>
    let o := L.invalOrder
    if L.invalOthers.isEmpty || decide L.InvalOk || !o.after.isEmpty then #[] else
    let who := ", ".intercalate (L.invalOthers.map (h.gRoleName pid ·)).toList
    let joined := if L.invalJoined then " and the events of the CTA's other roles before it (KIR change 44)" else ""
    let why := if !o.unordered.isEmpty then
        let evs := o.unordered.toList.map fun (x, l) => s!"{h.gRoleName pid x}'s last event on it at {l}"
        s!"{", ".intercalate evs} {if o.unordered.size = 1 then "is" else "are"} not shown to happen before it (happens-before from the mbarrier waits and arrivals{joined})"
      else
        let late := (L.txPhases.find? fun p => p.landed != 0 && p.phase > o.phases).map fun p =>
          s!", and {p.landed} transaction bytes land in phase {p.phase}"
        s!"its asynchronous arrivals (a commit_arrive, an arrive of another CTA) or landed transaction bytes are not shown to complete before the inval: phases up to {o.phases} surely completed before it, and the slot has {L.arrivals} arrival(s) for a count of {L.count}{late.getD ""}"
    #[{ loc, context := ctx h pid L none,
        msg := s!"not decided on this input: role {h.gRoleName pid r} invalidates the slot (mbarrier.inval), which role(s) {who} also use: {why}; the lines of this spec that are not `not decided` lines are certain counterexamples" }]
  | none => #[]

/-- `not decided` lines of P0-4 on the ledgers `Ls` (`undecidedSlot`, `invalUndecided`). -/
def undecided (h : Host) (Ls : Ledgers) : Array Issue :=
  forSlots Ls fun pid L => undecidedSlot h pid L ++ invalUndecided h pid L

/-- Counterexamples of P0-4 on the ledgers `Ls` of a run on host `h`. -/
def issues (h : Host) (Ls : Ledgers) : Array Issue := forSlots Ls (slotIssues h)

/-- Notes of P0-4 on the ledgers `Ls` of a run on host `h`. -/
def notes (h : Host) (Ls : Ledgers) : Array Issue := forSlots Ls (slotNotes h)

end KV.Barrier
