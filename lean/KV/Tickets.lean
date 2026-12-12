/-
Copyright (c) Meta Platforms, Inc. and affiliates.

This source code is licensed under the MIT license found in the
LICENSE file in the root directory of this source tree.
-/

/-
KIR change 38: the ticket certificate. A KIR whose `representative` names "claims" was evaluated
on one feasible schedule (the claiming CTAs claim in turn), so scripts/lkv.py reports its
PASSes as UNDECIDED. When every claim is a ticket (frontend/tickets.py, `Kernel.tickets`: a
claimed value is only compared, eq/ne, with a value no claim reaches, and each such outcome
reaches only its own branches, in the iteration of its claim), a run depends on a word's
claims only through which claimer holds the compared value (the "last" one). `certify`
evaluates the run once more per other claimer of each word, that claimer pinned to the
compared value (`Host.turnPins`), and certifies the input when every such run matches the
representative run: per role instance the same sequence of protocol events (every event but
the global data accesses, the claims' values, the stores to claimed words and the role-private
named barriers), over the grid the same multiset of global data accesses, and every spec that
holds on the representative run holds on it too.

Why that covers every schedule: an event depends on the outcome of one claim of one word at
most (tickets.py, S2), so the events of any choice of last claimers are the representative
run's events outside every outcome branch plus, per word, the events of its own choice's
branches, a function of that choice alone; a word's variation that matches the representative
run shows that its branches give the same protocol traces and data accesses whichever claimer
holds the value, so every combination does, and every spec reads the same verdict. Feasibility:
a variation's turns must pass the run's claim-order checks (`claimTurnsFeasible`), else it is an
evaluation error and the input is not certified.
-/
import KV.Check

namespace KV.Tickets

/-- The global data-access events a run's multiset comparison reads, keyed with their loc and
work item (P0-1 reads the work item's segment); `none` for a protocol event. A store to a
claimed word (the last claimer's reset) counts as a data access. -/
def dataKey (claimed : Std.HashSet Word) (e : TEvent) : Option String :=
  let k : Option String := match e.ev with
    | .gload t offs => some s!"gload {t} {offs.toList}"
    | .gstore t offs => some s!"gstore {t} {offs.toList}"
    | .gatomic t offs => some s!"gatomic {t} {offs.toList}"
    | .tmaStore t cs => some s!"tmaStore {t} {cs}"
    | .tmaReduce t cs => some s!"tmaReduce {t} {cs}"
    | .overflow what r w sure => some s!"overflow {what} {r} {w} {sure}"
    | .tmaWrap what r w t ev => some s!"tmaWrap {ev} {t} {what} {r} {w}"
    | .metaOob t idx shape => some s!"metaOob {t} {idx} {shape}"
    | .syncOob t idx => some s!"syncOob {t} {idx}"
    | .gsig w v => if claimed.contains w then some s!"gsig {w.t} {w.e} {v}" else none
    | _ => none
  k.map fun s => s!"{s} @{e.loc} #{e.work}"

/-- The protocol events of role trace `t` (`dataKey` none), its role-private named barriers
(`TicketInfo.privateBars`) left out and its claims without the values they read. -/
def protocol (claimed : Std.HashSet Word) (priv : List (Nat × Int)) (t : RoleTrace) :
    Array (Ev × Loc) :=
  t.events.filterMap fun e =>
    if (dataKey claimed e).isSome then none
    else match e.ev with
      | .namedBar id _ _ _ _ => if priv.contains (t.role, id) then none else some (e.ev, e.loc)
      | .gclaim w add _ => some (.gclaim w add none, e.loc)
      | ev => some (ev, e.loc)

/-- The sorted multiset of the data-access keys (`dataKey`) of the run's CTAs `cs` (all with
`none`). -/
def dataKeys (claimed : Std.HashSet Word) (r : Run) (cs : Option (List Nat) := none) : Array String :=
  let ks := r.ctas.zipIdx.foldl (init := #[]) fun acc (c, ci) =>
    if cs.any (!·.contains ci) then acc else
    c.roles.foldl (init := acc) fun acc t => t.events.foldl (init := acc) fun acc e =>
      match dataKey claimed e with
      | some k => acc.push k
      | none => acc
  ks.qsort (· < ·)

/-- Where run `r` differs from the representative run `r0` (`none`: it matches): the roles'
stops, protocol sequences and the data-access multiset; with `cs`, of those CTAs only (the
others' traces are `r0`'s, `pinnedRun`). -/
def differs (claimed : Std.HashSet Word) (priv : List (Nat × Int)) (r0 r : Run) (keys0 : Array String)
    (cs : Option (List Nat) := none) : Option String := Id.run do
  if r0.ctas.size != r.ctas.size then return some "the grid differs"
  for ((c0, c), ci) in (r0.ctas.zip r.ctas).zipIdx do
    if cs.any (!·.contains ci) then continue
    if c0.roles.size != c.roles.size then return some s!"cta {pidStr c0.pid}: the roles differ"
    for (t0, t) in c0.roles.zip c.roles do
      if t0.stopped != t.stopped then
        return some s!"cta {pidStr c0.pid} role {t0.role}: it stops in one run only"
      let p0 := protocol claimed priv t0
      let p := protocol claimed priv t
      if p0.size != p.size then
        return some s!"cta {pidStr c0.pid} role {t0.role}: {p0.size} protocol events, {p.size} in the other run"
      for ((e0, l0), (e, l)) in p0.zip p do
        if !(e0 == e) || l0 != l then
          return some s!"cta {pidStr c0.pid} role {t0.role}: protocol events differ at {l0} / {l}"
  let keys := dataKeys claimed r cs
  let keys0 := if cs.isSome then dataKeys claimed r0 cs else keys0
  if keys != keys0 then
    return some s!"the global data accesses differ ({keys0.size} and {keys.size} events)"
  return none

/-- The outcome of the certificate: certified, the runs evaluated (the representative one
included), why not. -/
structure Cert where
  input : String
  ok : Bool
  runs : Nat
  why : String
  deriving Inhabited

/-- Per claimed word of `r0`: (word, claimers' turns, number of claimers, the compared values its
ticket comparisons read, every claimer claiming once with add 1). -/
def words (r0 : Run) : Array (Word × Std.HashMap Nat Nat × Nat × Array Int × Bool) := Id.run do
  let mut out := #[]
  for (w, (m, n)) in r0.host.claimOrder.toList do
    let mut perCta : Std.HashMap Nat Nat := {}
    let mut once := true
    let mut bounds : Array Int := #[]
    for (c, ci) in r0.ctas.zipIdx do
      for t in c.roles do
        for (w', _, add) in t.claimed do
          if w' == w then
            perCta := perCta.insert ci (perCta.getD ci 0 + 1)
            if add != 1 then once := false
        for (w', b) in t.ticketBounds do
          if w' == w && !bounds.contains b then bounds := bounds.push b
    if perCta.toList.any (·.2 != 1) || perCta.size != n then once := false
    out := out.push (w, m, n, bounds, once)
  return out

/-- Whether no CTA of run `r` reads what another CTA stores (no take, no tagged store): then a
CTA's trace depends only on the host and its own turns (each CTA is evaluated on its own:
`evalCta`), so a run whose turns differ only for some CTAs differs from `r` only in those CTAs'
traces. -/
def noTakes (r : Run) : Bool :=
  r.host.puts.isEmpty && r.ctas.all (·.roles.all (·.events.all fun e => match e.ev with
    | .gwait .. | .gtake .. => false
    | _ => true))

/-- The run of `k` on `i` with the turns `pins` fixes for word `w`: on a run `r0` without takes
(`noTakes`), `r0` with the traces of the CTAs whose turns change, `changed`, evaluated again
under those turns and checked as `eval` checks a run (`checkRun`): the passes of a run without
takes evaluate every other CTA on the same turns as `r0`'s, and the claimers do not depend on
the claims' values (tickets.py S2: no claim under an outcome), so this is the run `eval` gives;
else (and for a P0-6 witness KIR) evaluated anew. -/
def pinnedRun (k : Kernel) (i : Input) (r0 : Run) (w : Word) (pin : Std.HashMap Nat Nat)
    (changed : List Nat) : Except EvalError (Run × Option (List Nat)) := do
  let pins := ({} : Std.HashMap Word (Std.HashMap Nat Nat)).insert w pin
  if k.witness || !noTakes r0 then return (← evalWith evalAll k i pins, none)
  let h := { r0.host with claimOrder := pinTurns r0.host.claimOrder pins, turnPins := pins }
  let (putters, order) ← handoffPlan k
  let order ← roleOrder k putters order
  let mut ctas := r0.ctas
  for ci in changed do
    ctas := ctas.set! ci (← evalCta h order ci)
  return (← checkRun k { r0 with host := h, ctas, opens := #[] } putters, some changed)

/-- Why the run with claimer `c` of word `w` (named `name`) holding the compared value (the turns
`pin`, swapping `c`'s turn with `holder`'s) does not match the representative run `r0` (`none`:
it matches), checking the specs `holds0` that hold on `r0`. -/
def variation (k : Kernel) (i : Input) (priv : List (Nat × Int)) (claimed : Std.HashSet Word)
    (r0 : Run) (keys0 : Array String) (holds0 : List SpecId)
    (w : Word) (name : String) (c holder : Nat) (pin : Std.HashMap Nat Nat) : Option String := Id.run do
  let .ok (r, cs) := pinnedRun k i r0 w pin [c, holder]
    | return some s!"the run with claimer {c} of {name} last fails (e.g. its claim order contradicts the run's cross-CTA order)"
  if (r.host.claimOrder[w]?.map (·.1.toList.all fun (x, y) => pin[x]? == some y)) != some true then
    return some s!"the turns of {name} could not be pinned (its claimers differ)"
  if let some d := differs claimed priv r0 r keys0 cs then
    return some s!"with claimer {c} of {name} last: {d}"
  let sh := Shared.of r
  if (r.handoffError sh.ledgers).isSome then
    return some s!"with claimer {c} of {name} last: an open handoff read"
  if let some s := holds0.find? (!·.holdsWith r sh) then
    return some s!"with claimer {c} of {name} last: {s.label} does not hold"
  return none

/-- Runs of `variation` evaluated at once (in parallel tasks, `parMap`); the chunks run one after
another, which bounds the memory the runs' traces take. -/
def chunkSize : Nat := 8

/-- KIR change 38: the ticket certificate of `k` on `i` for the specs `ss` (module doc). -/
def certify (ss : List SpecId) (k : Kernel) (i : Input) : Cert := Id.run do
  let some info := k.tickets
    | return { input := i.name, ok := false, runs := 0, why := if k.ticketsWhy.isEmpty then "no ticket analysis" else k.ticketsWhy }
  let .ok r0 := eval k i
    | return { input := i.name, ok := false, runs := 1, why := "the representative run fails" }
  let sh0 := Shared.of r0
  if (r0.handoffError sh0.ledgers).isSome then
    return { input := i.name, ok := false, runs := 1, why := "the representative run has an open handoff read" }
  -- the specs that may read the events the comparison leaves out (the role-private named
  -- barriers: P0-2's hangs, P0-6, P0-7's progress, the P1 specs); the others read only events
  -- it holds equal, so they decide as on `r0`
  let reread : SpecId → Bool
    | .tripCount | .namedBarriers | .gwait | .tmemReuse | .storeReuse | .proxyFence => true
    | _ => false
  let holds0 := ss.filter fun s => reread s && s.holdsWith r0 sh0
  let claimed : Std.HashSet Word := r0.host.claimOrder.fold (init := {}) fun s w _ => s.insert w
  let keys0 := dataKeys claimed r0
  -- every variation: (word, its name, the claimer pinned to the compared value, the turns)
  let mut vars : Array (Word × String × Nat × Nat × Std.HashMap Nat Nat) := #[]
  for (w, m, n, bounds, once) in words r0 do
    let name := s!"{(r0.host.tensors[w.t]?.map (·.decl.name)).getD "?"}[{w.e}]"
    if !once then
      return { input := i.name, ok := false, runs := 1, why := s!"a claimer of {name} claims it more than once or adds other than 1" }
    match bounds with
    | #[] => continue  -- no ticket comparison read a claim of the word: its value reaches nothing
    | #[b] =>
      if b < 0 || n ≤ b.toNat then continue  -- no claimer holds the compared value: one outcome
      let some holder := m.toList.find? (·.2 == b.toNat)
        | return { input := i.name, ok := false, runs := 1, why := s!"no claimer of {name} holds turn {b}" }
      for (c, tc) in m.toList do
        if c != holder.1 then vars := vars.push (w, name, c, holder.1, (m.insert c b.toNat).insert holder.1 tc)
    | _ => return { input := i.name, ok := false, runs := 1, why := s!"the ticket comparisons of {name} read different values {bounds.toList.take 4}" }
  let mut runs := 1
  let mut start := 0
  while start < vars.size do
    let chunk := vars.extract start (start + chunkSize)
    start := start + chunkSize
    let res := parMap (fun (w, name, c, holder, pin) =>
      variation k i info.privateBars claimed r0 keys0 holds0 w name c holder pin) chunk
    runs := runs + chunk.size
    if let some why := res.findSome? id then
      return { input := i.name, ok := false, runs, why }
  return { input := i.name, ok := true, runs, why := "" }

end KV.Tickets
