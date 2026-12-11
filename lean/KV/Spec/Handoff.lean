/-
Copyright (c) Meta Platforms, Inc. and affiliates.

This source code is licensed under the MIT license found in the
LICENSE file in the root directory of this source tree.
-/
import KV.Spec.Ledger

/-!
# Handoff reads the barrier ledgers show (KIR change 32)

`checkHandoffs` (Eval.lean) shows a handoff read handed off when the waits involved pair with
the arrives of one role group in parity order. A read it does not show is open
(`Run.opens`): for each putter role P of the channel, with A its arrive the read's record was
made at (the k-th plain `arrive` of P on the read's slot s, k the index of the reader's wait W
on s), it is shown here when, in the barrier ledger of its cluster (`ledger`, converged):

1. the read follows A: W's phase lower bound L (`WaitRec.minPhase`, L ≥ 1) cannot complete
   from the arrivals that may precede A (`arrivalsMayPrecede` at A, fewer than L x count):
   W returns only once phase L of s completed, so after an arrival that A precedes, and the
   read follows W in its role's program order;
2. P's next put N of the element after A follows the read: some wait W' of P between A and N
   in P's program order has a phase lower bound L' ≥ 1 that the arrivals that may precede
   the read cannot complete (`arrivalsMayPrecede` at the read, fewer than L' x count on W''s
   slot): W' returns after the read, and N follows W'.

So the read happens after A and before N in every run, and reads the value P put last before
A, which A recorded. The ordering is the ledger's happens-before (module doc of Ledger.lean:
an mbarrier phase completes only after its arrivals, a wait returns only after the phase it
synchronizes with completed, both ordered as release and acquire); a read of the reading
role's own value is not shown here (Eval.lean orders it in program order), nor a read whose
cluster has a role trace that stopped (no ledger) or whose ledger did not converge.
-/

namespace KV
namespace Handoff

/-- Why the ledger `L` of the cluster `cl` does not show the open read `o` of CTA `c`, or
none (module doc). `bounds`: the cluster roles' waits with their phase lower bounds
(`waitBounds` with `minPhase`); `sizes`: their trace lengths; `n`: the kernel's roles. -/
def unshown (L : Array SlotLedger) (bounds : Array (Array WaitPos)) (sizes : Array Nat)
    (roles : Array RoleTrace) (n : Nat) (c : CtaTrace) (o : OpenRead) : Option String := Id.run do
  let g := c.rank * n + o.role
  let some sw := L.findIdx? (·.slot == o.slot)
    | return some "its slot has no ledger"
  let some w := (L[sw]!.roles.find? (·.role == g)).bind (·.waits[o.k]?)
    | return some "its wait is not in the ledger"
  let need := w.minPhase * L[sw]!.count
  if w.minPhase ≤ 0 then
    return some "the phase its wait synchronizes with may complete with no arrival"
  for q in o.putters do
    if q == o.role then return some "it reads its own value"
    let gp := c.rank * n + q
    let some P := roles[gp]? | return some "no trace of a putter role"
    -- A: the putter's k-th plain arrive on the slot
    let arrives := P.events.zipIdx.filterMap fun (e, p) => match e.ev with
      | .arrive s _ false _ => if s.key == o.slot.key then some p else none
      | _ => none
    let some a := arrives[o.k]?
      | return some "the putter has no arrive on the slot for its wait"
    if need ≤ arrivalsMayPrecede L bounds sizes gp a sw need then
      return some s!"the phase its wait synchronizes with may complete before the putter's arrive ({(P.events[a]?.map (·.loc)).getD ""})"
    -- N: the putter's next put of the element after A
    let next := (P.events.zipIdx.find? fun (e, p) => a < p && match e.ev with
      | .handoffPut ch j => ch == o.chan.1 && j == o.chan.2
      | _ => false).map (·.2)
    let some nx := next | continue
    let ordered := (bounds[gp]?.getD #[]).any fun (p, s', k) =>
      a < p && p < nx && 0 < k &&
        arrivalsMayPrecede L bounds sizes g o.pos s' (k * L[s']!.count) < k * L[s']!.count
    unless ordered do
      return some s!"the putter's next put of the channel ({(P.events[nx]?.map (·.loc)).getD ""}) follows no wait whose phase cannot complete before the read"
  return none

/-- The evaluation error (a limit of the model) of the first open read of `r` that the barrier
ledgers `Ls` (`r.ledgers`) do not show, or none if they show every one (module doc). -/
def problem (r : Run) (Ls : Ledgers) : Option EvalError := Id.run do
  if r.opens.isEmpty then return none
  let n := r.host.kernel.roles.length
  let clusters := r.clusters
  for o in r.opens do
    let some c := r.ctas[o.cta]? | return some { msg := "handoff: an open read of no CTA", loc := o.loc, context := "", kind := .unexpected }
    let cid := r.host.clusterOf c.pid
    let fail (why : String) : Option EvalError := some
      { msg := s!"handoff {elemName o.chan}: {o.why}, nor do the barrier ledgers show it: {why} (KIR changes 17, 32)",
        loc := o.loc, context := s!"cta {pidStr c.pid}", kind := .limit }
    let some cl := clusters.find? (·.cid == cid)
      | return fail "its cluster has a role trace that stopped"
    let some (_, L) := Ls.find? (·.1 == cid)
      | return fail "its cluster has no barrier ledger"
    unless L.all (·.converged) do return fail "its cluster's barrier ledger did not converge"
    let roles := cl.roles n
    let sizes := roles.map (·.events.size)
    let bounds := waitBounds L roles.size (·.minPhase)
    if let some why := unshown L bounds sizes roles n c o then return fail why
  return none

end Handoff

/-- The evaluation error of the first open handoff read of `r` (`Run.opens`) that its barrier
ledgers (`Ls`, `r.ledgers`) do not show (`Handoff.problem`), or none; without open reads the
ledgers are not computed. -/
def Run.handoffError (r : Run) (Ls : Thunk Ledgers) : Option EvalError :=
  if r.opens.isEmpty then none else Handoff.problem r Ls.get

/-- The open handoff reads of `r` are shown by its barrier ledgers `Ls` (`r.ledgers`). -/
def Run.handoffsShown (r : Run) (Ls : Thunk Ledgers) : Bool := (r.handoffError Ls).isNone

theorem Run.handoffError_congr (r : Run) {Ls Ls' : Thunk Ledgers} (h : Ls.get = Ls'.get) :
    r.handoffError Ls = r.handoffError Ls' := by
  unfold Run.handoffError; rw [h]

end KV
