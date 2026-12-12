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

/-- KIR change 36: why the ledger `L` does not show the open read `o` (its wait `w` on slot
ledger `sw`, of cluster role `g`) of the asynchronous put of the putter's round `o.k` into its
slot (after its landing number `o.k + 1` there), made at trace position `a` of cluster role
`gp` (a putter role of any CTA of the cluster), or none:

1. the put landed before the read: the wait's phase lower bound L is at least `o.k + 1`, and
   the slot's phases are the putter's alone, one round each: no other role arrives or moves
   bytes on the slot; each of the putter's arrives brings the slot's count; its transaction
   events alternate an expect_tx and a landing of the same bytes, the j-th expect_tx before
   its j-th arrive and the j-th landing before its (j+1)-th; and its landing of round
   `o.k + 1` is the put's (in its trace, only puts of the instruction's other words lie
   between them). Then phase j needs exactly the bytes of the j-th landing, so phase
   L ≥ o.k + 1 completed only after the put landed;
2. nothing overwrites it before the read: the putter's next event on the slot after the put
   (the next round's) and its next put of the element into that CTA each follow a wait of the
   putter whose phase cannot complete from the arrivals that may precede the read
   (`arrivalsMayPrecede`), or the read itself in the putter's program order where the
   putter reads its own put, so no later round lands or expects bytes on the slot, and the
   element keeps the put's value, until the read happened. -/
def asyncUnshownRef (L : Array SlotLedger) (bounds : Array (Array WaitPos)) (sizes : Array Nat)
    (roles : Array RoleTrace) (g sw : Nat) (w : WaitRec) (o : OpenRead) (gp a : Nat) : Option String := Id.run do
  let R := L[sw]!
  if w.minPhase < o.k + 1 then
    return some s!"its wait's phase lower bound {w.minPhase} does not reach the round of the async put ({o.k + 1})"
  if R.roles.any (fun rs => rs.role != gp && (!rs.arrivals.isEmpty || !rs.tx.isEmpty)) then
    return some "another role arrives or moves bytes on its slot than the async putter"
  let some P := R.roles.find? (·.role == gp)
    | return some "the async putter has no events on its slot"
  let steps := P.arrivals.zipIdx.map fun ((_, tot), j) => tot - (if j == 0 then 0 else P.arrivals[j - 1]!.2)
  unless steps.all (· == R.count) do
    return some "an arrive of the async putter does not bring the slot's count"
  let n := P.tx.size / 2
  let paired := P.tx.size % 2 == 0 && (List.range n).all fun j =>
    let e := P.tx[2 * j]!
    let l := P.tx[2 * j + 1]!
    !e.load && l.load && e.bytes == l.bytes && e.arrivedBefore == j * R.count && l.arrivedBefore ≤ (j + 1) * R.count
  unless paired do
    return some "the async putter's transaction events on its slot are not one expect_tx and one landing of the same bytes per round"
  let some land := P.tx[2 * o.k + 1]?
    | return some "the async putter has no landing on its slot for the round of its put"
  let some Pt := roles[gp]? | return some "no trace of the async putter"
  -- the landing and the put are one instruction's: only its other words' puts between them
  let (lo, hi) := if land.pos < a then (land.pos, a) else (a, land.pos)
  let apart := lo == hi || (List.range (hi - lo - 1)).any fun j =>
    match (Pt.events[lo + 1 + j]?.map (·.ev) : Option Ev) with
    | some (.handoffPut _ _ (some _)) => false
    | _ => true
  if apart then
    return some "the async putter's landing of the put's round is not the put's"
  -- 2: the next round on the slot and the next put of the element into the CTA follow the read
  let nextSlot := (P.tx.map (·.pos) ++ P.arrivals.map (·.1)).foldl (fun m q => if a < q && q < m then q else m) sizes[gp]!
  let nextPut := ((Pt.events.zipIdx.find? fun (e, q) => a < q && match e.ev with
    | .handoffPut ch j (some d) => ch == o.chan.1 && j == o.chan.2 && d.cta == o.slot.cta
    | _ => false).map (·.2)).getD sizes[gp]!
  for nx in [nextSlot, nextPut] do
    if nx < sizes[gp]! then
      -- the putter reading its own put: its program order, else a wait of it after the put
      let ordered := if gp == g then o.pos < nx else (bounds[gp]?.getD #[]).any fun (q, s', k) =>
        a < q && q < nx && 0 < k &&
          arrivalsMayPrecede L bounds sizes g o.pos s' (k * L[s']!.count) < k * L[s']!.count
      unless ordered do
        return some s!"the async putter's next {if nx == nextSlot then "round on its slot" else "put of the channel into its CTA"} ({(Pt.events[nx]?.map (·.loc)).getD ""}) follows no wait whose phase cannot complete before the read"
  return none

/-- Why the ledger `L` of the cluster `cl` does not show the open read `o` of CTA `c`, or
none (module doc). `bounds`: the cluster roles' waits with their phase lower bounds
(`waitBounds` with `minPhase`); `sizes`: their trace lengths; `n`: the kernel's roles. -/
def unshownRef (L : Array SlotLedger) (bounds : Array (Array WaitPos)) (sizes : Array Nat)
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
    -- KIR change 36: the asynchronous put of the element into the read's slot in round o.k
    -- (after the putter's landing number o.k + 1 there: a ring's elements share the slot's
    -- rounds, Eval.lean `asyncLand`), by putter role q of any CTA of the cluster (also the
    -- reading role itself: it lands through the slot)
    let async := Id.run do
      for (P, gp) in roles.zipIdx do
        if gp % n != q then continue
        let mut land := 0
        for (e, p) in P.events.zipIdx do
          match e.ev with
          | .landTx s _ => if s.key == o.slot.key then land := land + 1
          | .handoffPut ch j (some d) =>
            if ch == o.chan.1 && j == o.chan.2 && d.key == o.slot.key && land == o.k + 1 then
              return some (gp, p)
          | _ => pure ()
      return none
    if let some (gp, a) := async then
      if let some why := asyncUnshownRef L bounds sizes roles g sw w o gp a then return some why
      continue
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
      | .handoffPut ch j none => ch == o.chan.1 && j == o.chan.2
      | _ => false).map (·.2)
    let some nx := next | continue
    let ordered := (bounds[gp]?.getD #[]).any fun (p, s', k) =>
      a < p && p < nx && 0 < k &&
        arrivalsMayPrecede L bounds sizes g o.pos s' (k * L[s']!.count) < k * L[s']!.count
    unless ordered do
      return some s!"the putter's next put of the channel ({(P.events[nx]?.map (·.loc)).getD ""}) follows no wait whose phase cannot complete before the read"
  return none

/-- `problem` as it was: per open read, its cluster found by a scan, its ledger's waits
(`waitBounds`) computed again, its putters' events scanned and `arrivalsMayPrecede` run from the
start (the self-check's reference, SelfCheck.lean). -/
def problemRef (r : Run) (Ls : Ledgers) : Option EvalError := Id.run do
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
    if let some why := unshownRef L bounds sizes roles n c o then return fail why
  return none

/-- `m` with `p` appended to the entry at `key`. -/
def pushAt {κ : Type} [BEq κ] [Hashable κ] (m : Std.HashMap κ (Array Nat)) (key : κ) (p : Nat) : Std.HashMap κ (Array Nat) :=
  if m.contains key then m.modify key (·.push p) else m.insert key #[p]

/-- The first entry of `xs` (ascending) above `a`. -/
def firstAbove (xs : Array Nat) (a : Nat) : Option Nat := Id.run do
  let mut lo := 0
  let mut hi := xs.size
  while lo < hi do
    let mid := (lo + hi) / 2
    if xs[mid]! ≤ a then lo := mid + 1 else hi := mid
  return xs[lo]?

/-- A cluster's context for `problem`, built once for all its open reads: its ledger `L`, its
roles' waits with their phase lower bounds (`waitBounds` with `minPhase`), trace lengths and
traces, the events `unshown` looks up indexed by what it looks them up by, and for every (role,
position) it asks `arrivalsMayPrecede` at, the cuts at their least fixpoint
(`mayPrecedeCuts`, warm-started over the role's positions in ascending order). -/
structure Ctx where
  L : Array SlotLedger
  bounds : Array (Array WaitPos)
  sizes : Array Nat
  roles : Array RoleTrace
  /-- (role mod n, channel, slot, landings on the slot before it) → the first asynchronous put
  of the channel into the slot after that many landings there: (cluster role, position), in
  cluster-role then program order. -/
  asyncPut : Std.HashMap (Nat × (String × Int) × SlotKey × Nat) (Nat × Nat) := {}
  /-- (cluster role, slot) → its plain arrives on the slot (positions, ascending). -/
  arrives : Std.HashMap (Nat × SlotKey) (Array Nat) := {}
  /-- (cluster role, channel) → its plain puts of the channel (positions, ascending). -/
  puts : Std.HashMap (Nat × (String × Int)) (Array Nat) := {}
  /-- (cluster role, channel, destination CTA) → its asynchronous puts of the channel into that
  CTA (positions, ascending). -/
  asyncTo : Std.HashMap (Nat × (String × Int) × Nat) (Array Nat) := {}
  /-- (slot ledger, putter role) → whether its arrives each bring the slot's count, whether its
  transaction events are one expect_tx and one landing of the same bytes per round, and the
  positions of its transaction events and arrives (ascending). -/
  asyncShape : Std.HashMap (Nat × Nat) (Bool × Bool × Array Nat) := {}
  /-- (cluster role, position) → `arrivalsMayPrecede`'s cuts at their least fixpoint there. -/
  cuts : Std.HashMap (Nat × Nat) (Array Nat) := {}

/-- `arrivalsMayPrecede`'s cuts at their least fixpoint before position `pos` of role `role`;
`arrivalsMayPrecede L bounds sizes role pos s need` is less than `need` exactly when
`L[s].arrivedBefore` of these cuts is (the docstring of `mayPrecedeCuts`). -/
def Ctx.cutsAt (X : Ctx) (role pos : Nat) : Array Nat :=
  match X.cuts[(role, pos)]? with
  | some cs => cs
  | none => ((mayPrecedeCuts X.L X.bounds X.sizes role #[pos])[0]?).getD #[]

/-- The context of cluster `cl` (ledger `L`, converged) for its open reads `os` (each with its
CTA). -/
def Ctx.build (cl : ClusterTrace) (n : Nat) (L : Array SlotLedger) (os : Array (CtaTrace × OpenRead)) : Ctx := Id.run do
  let roles := cl.roles n
  let sizes := roles.map (·.events.size)
  let bounds := waitBounds L roles.size (·.minPhase)
  let mut asyncPut : Std.HashMap (Nat × (String × Int) × SlotKey × Nat) (Nat × Nat) := {}
  let mut arrives : Std.HashMap (Nat × SlotKey) (Array Nat) := {}
  let mut puts : Std.HashMap (Nat × (String × Int)) (Array Nat) := {}
  let mut asyncTo : Std.HashMap (Nat × (String × Int) × Nat) (Array Nat) := {}
  for (P, gp) in roles.zipIdx do
    let mut land : Std.HashMap SlotKey Nat := {}
    for (e, p) in P.events.zipIdx do
      match e.ev with
      | .landTx s _ => land := land.insert s.key (land.getD s.key 0 + 1)
      | .arrive s _ false _ => arrives := pushAt arrives (gp, s.key) p
      | .handoffPut ch j none => puts := pushAt puts (gp, (ch, j)) p
      | .handoffPut ch j (some d) =>
        let key := (gp % n, (ch, j), d.key, land.getD d.key 0)
        unless asyncPut.contains key do asyncPut := asyncPut.insert key (gp, p)
        asyncTo := pushAt asyncTo (gp, (ch, j), d.cta) p
      | _ => pure ()
  let mut asyncShape : Std.HashMap (Nat × Nat) (Bool × Bool × Array Nat) := {}
  for (R, sw) in L.zipIdx do
    for P in R.roles do
      let steps := P.arrivals.zipIdx.map fun ((_, tot), j) => tot - (if j == 0 then 0 else P.arrivals[j - 1]!.2)
      let k := P.tx.size / 2
      let paired := P.tx.size % 2 == 0 && (List.range k).all fun j =>
        let e := P.tx[2 * j]!
        let l := P.tx[2 * j + 1]!
        !e.load && l.load && e.bytes == l.bytes && e.arrivedBefore == j * R.count && l.arrivedBefore ≤ (j + 1) * R.count
      let ps := (P.tx.map (·.pos) ++ P.arrivals.map (·.1)).mergeSort fun a b => decide (a ≤ b)
      asyncShape := asyncShape.insert (sw, P.role) (steps.all (· == R.count), paired, ps)
  -- the (role, position) pairs `unshown` asks `arrivalsMayPrecede` at
  let mut at_ : Std.HashMap Nat (Array Nat) := {}
  for (c, o) in os do
    let g := c.rank * n + o.role
    at_ := pushAt at_ g o.pos
    for q in o.putters do
      if asyncPut.contains (q, o.chan, o.slot.key, o.k + 1) || q == o.role then continue
      let gp := c.rank * n + q
      if let some a := (arrives.getD (gp, o.slot.key) #[])[o.k]? then at_ := pushAt at_ gp a
  let mut cuts : Std.HashMap (Nat × Nat) (Array Nat) := {}
  for (role, ps) in at_.toArray do
    let sorted := ps.mergeSort fun a b => decide (a ≤ b)
    let ps := sorted.zipIdx.filterMap fun (p, i) => if i > 0 && sorted[i - 1]! == p then none else some p
    for (pos, cs) in ps.zip (mayPrecedeCuts L bounds sizes role ps) do
      cuts := cuts.insert (role, pos) cs
  return { L, bounds, sizes, roles, asyncPut, arrives, puts, asyncTo, asyncShape, cuts }

/-- `asyncUnshownRef` (its conditions, in its order) with the context's indexes and cuts. -/
def asyncUnshown (X : Ctx) (g sw : Nat) (w : WaitRec) (o : OpenRead) (gp a : Nat) : Option String := Id.run do
  let L := X.L
  let R := L[sw]!
  if w.minPhase < o.k + 1 then
    return some s!"its wait's phase lower bound {w.minPhase} does not reach the round of the async put ({o.k + 1})"
  if R.roles.any (fun rs => rs.role != gp && (!rs.arrivals.isEmpty || !rs.tx.isEmpty)) then
    return some "another role arrives or moves bytes on its slot than the async putter"
  let some P := R.roles.find? (·.role == gp)
    | return some "the async putter has no events on its slot"
  let (stepsOk, paired, ps) := X.asyncShape.getD (sw, gp) (false, false, #[])
  unless stepsOk do
    return some "an arrive of the async putter does not bring the slot's count"
  unless paired do
    return some "the async putter's transaction events on its slot are not one expect_tx and one landing of the same bytes per round"
  let some land := P.tx[2 * o.k + 1]?
    | return some "the async putter has no landing on its slot for the round of its put"
  let some Pt := X.roles[gp]? | return some "no trace of the async putter"
  let (lo, hi) := if land.pos < a then (land.pos, a) else (a, land.pos)
  let apart := lo == hi || (List.range (hi - lo - 1)).any fun j =>
    match (Pt.events[lo + 1 + j]?.map (·.ev) : Option Ev) with
    | some (.handoffPut _ _ (some _)) => false
    | _ => true
  if apart then
    return some "the async putter's landing of the put's round is not the put's"
  let nextSlot := (firstAbove ps a).getD X.sizes[gp]!
  let nextSlot := min nextSlot X.sizes[gp]!
  let nextPut := (firstAbove (X.asyncTo.getD (gp, o.chan, o.slot.cta) #[]) a).getD X.sizes[gp]!
  for nx in [nextSlot, nextPut] do
    if nx < X.sizes[gp]! then
      let ordered := if gp == g then o.pos < nx else (X.bounds[gp]?.getD #[]).any fun (q, s', k) =>
        a < q && q < nx && 0 < k && L[s']!.arrivedBefore (X.cutsAt g o.pos) < k * L[s']!.count
      unless ordered do
        return some s!"the async putter's next {if nx == nextSlot then "round on its slot" else "put of the channel into its CTA"} ({(Pt.events[nx]?.map (·.loc)).getD ""}) follows no wait whose phase cannot complete before the read"
  return none

/-- `unshownRef` (its conditions, in its order) with the context's indexes and cuts. -/
def unshown (X : Ctx) (n : Nat) (c : CtaTrace) (o : OpenRead) : Option String := Id.run do
  let L := X.L
  let g := c.rank * n + o.role
  let some sw := L.findIdx? (·.slot == o.slot)
    | return some "its slot has no ledger"
  let some w := (L[sw]!.roles.find? (·.role == g)).bind (·.waits[o.k]?)
    | return some "its wait is not in the ledger"
  let need := w.minPhase * L[sw]!.count
  if w.minPhase ≤ 0 then
    return some "the phase its wait synchronizes with may complete with no arrival"
  for q in o.putters do
    if let some (gp, a) := X.asyncPut[(q, o.chan, o.slot.key, o.k + 1)]? then
      if let some why := asyncUnshown X g sw w o gp a then return some why
      continue
    if q == o.role then return some "it reads its own value"
    let gp := c.rank * n + q
    let some P := X.roles[gp]? | return some "no trace of a putter role"
    let some a := (X.arrives.getD (gp, o.slot.key) #[])[o.k]?
      | return some "the putter has no arrive on the slot for its wait"
    if need ≤ L[sw]!.arrivedBefore (X.cutsAt gp a) then
      return some s!"the phase its wait synchronizes with may complete before the putter's arrive ({(P.events[a]?.map (·.loc)).getD ""})"
    let some nx := firstAbove (X.puts.getD (gp, o.chan) #[]) a | continue
    let ordered := (X.bounds[gp]?.getD #[]).any fun (p, s', k) =>
      a < p && p < nx && 0 < k && L[s']!.arrivedBefore (X.cutsAt g o.pos) < k * L[s']!.count
    unless ordered do
      return some s!"the putter's next put of the channel ({(P.events[nx]?.map (·.loc)).getD ""}) follows no wait whose phase cannot complete before the read"
  return none

/-- The evaluation error (a limit of the model) of the first open read of `r` that the barrier
ledgers `Ls` (`r.ledgers`) do not show, or none if they show every one (module doc). As
`problemRef`, with each cluster's context (`Ctx`) built once for its open reads: its waits, its
events indexed, `arrivalsMayPrecede`'s fixpoints warm-started over each role's positions. -/
def problem (r : Run) (Ls : Ledgers) : Option EvalError := Id.run do
  if r.opens.isEmpty then return none
  let n := r.host.kernel.roles.length
  let clusters := r.clusters
  let clIdx := clusters.zipIdx.foldl (init := ({} : Std.HashMap (Nat × Nat × Nat) Nat)) fun m (cl, i) =>
    if m.contains cl.cid then m else m.insert cl.cid i
  let lsIdx := Ls.zipIdx.foldl (init := ({} : Std.HashMap (Nat × Nat × Nat) Nat)) fun m ((cid, _), i) =>
    if m.contains cid then m else m.insert cid i
  -- the open reads of each cluster, with their CTAs
  let mut byCluster : Std.HashMap (Nat × Nat × Nat) (Array (CtaTrace × OpenRead)) := {}
  for o in r.opens do
    if let some c := r.ctas[o.cta]? then
      let cid := r.host.clusterOf c.pid
      byCluster := if byCluster.contains cid then byCluster.modify cid (·.push (c, o)) else byCluster.insert cid #[(c, o)]
  let mut ctxs : Std.HashMap (Nat × Nat × Nat) Ctx := {}
  for o in r.opens do
    let some c := r.ctas[o.cta]? | return some { msg := "handoff: an open read of no CTA", loc := o.loc, context := "", kind := .unexpected }
    let cid := r.host.clusterOf c.pid
    let fail (why : String) : Option EvalError := some
      { msg := s!"handoff {elemName o.chan}: {o.why}, nor do the barrier ledgers show it: {why} (KIR changes 17, 32)",
        loc := o.loc, context := s!"cta {pidStr c.pid}", kind := .limit }
    let some cl := (clIdx[cid]?).bind (clusters[·]?)
      | return fail "its cluster has a role trace that stopped"
    let some li := lsIdx[cid]?
      | return fail "its cluster has no barrier ledger"
    let L := Ls[li]!.2
    unless L.all (·.converged) do return fail "its cluster's barrier ledger did not converge"
    let X := match ctxs[cid]? with
      | some X => X
      | none => Ctx.build cl n L (byCluster.getD cid #[])
    ctxs := ctxs.insert cid X
    if let some why := unshown X n c o then return fail why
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
