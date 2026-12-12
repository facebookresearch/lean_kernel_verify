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
    | .gpart t us n => some s!"gpart {t} {us.toList} {n}"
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
def pinnedRun (k : Kernel) (i : Input) (r0 : Run) (pins : Std.HashMap Word (Std.HashMap Nat Nat))
    (changed : List Nat) : Except EvalError (Run × Option (List Nat)) := do
  if k.witness || !noTakes r0 then return (← evalWith evalAll k i pins, none)
  let h := { r0.host with claimOrder := pinTurns r0.host.claimOrder pins, turnPins := pins }
  let (putters, order) ← handoffPlan k
  let order ← roleOrder k putters order
  let mut ctas := r0.ctas
  for ci in changed do
    ctas := ctas.set! ci (← evalCta h order ci)
  return (← checkRun k { r0 with host := h, ctas, opens := #[] } putters, some changed)

/-- Whether run `r`'s turns for word `w` are `pin`'s. -/
def pinned (r : Run) (w : Word) (pin : Std.HashMap Nat Nat) : Bool :=
  (r.host.claimOrder[w]?.map (·.1.toList.all fun (x, y) => pin[x]? == some y)) == some true

/-- Why the run with claimer `c` of word `w` (named `name`) holding the compared value (the turns
`pin`, swapping `c`'s turn with `holder`'s) does not match the representative run `r0` (`none`:
it matches), checking the specs `holds0` that hold on `r0`. -/
def variation (k : Kernel) (i : Input) (priv : List (Nat × Int)) (claimed : Std.HashSet Word)
    (r0 : Run) (keys0 : Array String) (holds0 : List SpecId)
    (w : Word) (name : String) (c holder : Nat) (pin : Std.HashMap Nat Nat) : Option String := Id.run do
  let .ok (r, cs) := pinnedRun k i r0 (({} : Std.HashMap Word (Std.HashMap Nat Nat)).insert w pin) [c, holder]
    | return some s!"the run with claimer {c} of {name} last fails (e.g. its claim order contradicts the run's cross-CTA order)"
  if !pinned r w pin then
    return some s!"the turns of {name} could not be pinned (its claimers differ)"
  if let some d := differs claimed priv r0 r keys0 cs then
    return some s!"with claimer {c} of {name} last: {d}"
  let sh := Shared.of r
  if (r.handoffError sh.ledgers).isSome then
    return some s!"with claimer {c} of {name} last: an open handoff read"
  if let some s := holds0.find? (!·.holdsWith r sh) then
    return some s!"with claimer {c} of {name} last: {s.label} does not hold"
  return none

/-- Runs evaluated at once (in parallel tasks, `parMap`; a run shares the representative run's
unchanged traces): `variation`'s, and the cheaper P1 runs of `certifyP1` whose cost is their P1
specs; the chunks run one after another, which bounds the memory the runs take. -/
def chunkSize : Nat := 16
def chunkSizeP1 : Nat := 32

/-- The most runs the certificate of a P1 KIR evaluates (`certifyP1`); above, not certified. -/
def p1Cap : Nat := 256

/-- The certificate of a P1 KIR (`certify` with a P1 spec): a P1 spec pairs events of one CTA
(and of its cluster), so a CTA that is the last claimer of several words at once is a case of
its own. Every CTA's trace depends only on its own turns (`noTakes`, on the representative run
and on every run here: `pinnedRun` evaluates no CTA's take of another's store, and a take in an
outcome branch, which `localOutcomes` also excludes, would read a store another CTA's branch may
make on another schedule), and what its outcome branches do reaches no other CTA
(`TicketInfo.localOutcomes`; in a cluster also
`TicketInfo.syncFreeOutcomes`: a named barrier in a branch orders the CTA's roles only when the
branch runs, which through remote arrives before and after it can order another CTA's events;
the rest of every trace does not depend on the outcomes, tickets.py S2), so the P1 verdicts of
a schedule are those of each CTA
`x` with the words it is the last claimer of, a subset S of the words it claims: per CTA and
per such S other than the representative run's, a run where `x` holds the compared value of
exactly the words of S (each turn swapped with the holder's, or for a word `x` holds in `r0` and
S leaves out, with another claimer's), every P1 spec of `holds0` holding on each. -/
def certifyP1 (k : Kernel) (i : Input) (info : TicketInfo) (r0 : Run) (holds0 : List SpecId)
    (ws : Array (Word × Std.HashMap Nat Nat × Nat × Array Int × Bool)) : Cert := Id.run do
  let fail (runs : Nat) (why : String) : Cert := { input := i.name, ok := false, runs, why }
  if !info.localOutcomes then return fail 1 "a P1 KIR's outcome branches reach other CTAs (an event on another CTA, an mbarrier event or a take)"
  if k.witness || !noTakes r0 then return fail 1 "a P1 KIR whose CTAs read each other's stores (takes)"
  -- in a cluster, a named barrier in one CTA's outcome branch orders that CTA's roles only when
  -- the branch runs, and through remote arrives before and after it the events of another CTA
  -- whose own outcomes vary: per-CTA subsets do not cover that combination
  if k.cluster.foldl (· * ·) 1 > 1 && !info.syncFreeOutcomes then
    return fail 1 "a clustered P1 KIR's outcome branches hold named barriers, which may order another CTA's events"
  -- the words with an outcome: (word, turns, compared turn, holder)
  let mut outs : Array (Word × Std.HashMap Nat Nat × Nat × Nat) := #[]
  for (w, m, n, bounds, once) in ws do
    let name := s!"{(r0.host.tensors[w.t]?.map (·.decl.name)).getD "?"}[{w.e}]"
    if !once then return fail 1 s!"a claimer of {name} claims it more than once or adds other than 1"
    match bounds with
    | #[] => continue
    | #[b] =>
      if b < 0 || n ≤ b.toNat then continue
      let some (h, _) := m.toList.find? (·.2 == b.toNat) | return fail 1 s!"no claimer of {name} holds turn {b}"
      outs := outs.push (w, m, b.toNat, h)
    | _ => return fail 1 s!"the ticket comparisons of {name} read different values {bounds.toList.take 4}"
  -- per CTA, its words with an outcome; per subset other than r0's, the pins and changed CTAs
  let mut jobs : Array (Nat × Std.HashMap Word (Std.HashMap Nat Nat) × List Nat) := #[]
  for ci in [0:r0.ctas.size] do
    let mine := outs.filter fun (_, m, _, _) => m.contains ci
    if mine.size > 12 then return fail 1 s!"CTA {ci} claims {mine.size} words with an outcome (too many subsets)"
    for bits in [0:2 ^ mine.size] do
      let mut pins : Std.HashMap Word (Std.HashMap Nat Nat) := {}
      let mut changed : List Nat := [ci]
      let mut same := true
      for ((w, m, b, h), j) in mine.zipIdx do
        let last := (bits >>> j) % 2 == 1
        if last == (h == ci) then continue
        same := false
        -- the CTA that trades turns with `ci`: the holder, or (giving the turn away) another claimer
        let some (o, to) := (if last then some (h, b) else (m.toList.find? (·.1 != ci)))
          | return fail 1 "a word with one claimer"
        let tc := m.getD ci 0
        pins := pins.insert w ((m.insert ci (if last then b else to)).insert o (if last then tc else b))
        unless changed.contains o do changed := o :: changed
      unless same do jobs := jobs.push (ci, pins, changed)
  if jobs.size + 1 > p1Cap then
    return fail 1 s!"a P1 KIR needs {jobs.size} runs, above the cap {p1Cap}"
  let mut runs := 1
  let mut start := 0
  while start < jobs.size do
    let chunk := jobs.extract start (start + chunkSizeP1)
    start := start + chunkSizeP1
    let res := parMap (fun (ci, pins, changed) => Id.run do
      let .ok (r, _) := pinnedRun k i r0 pins changed
        | return some s!"the run with CTA {ci}'s outcomes changed fails (e.g. its claim order contradicts the run's cross-CTA order)"
      if pins.toList.any fun (w, pin) => !pinned r w pin then
        return some s!"the turns of CTA {ci}'s words could not be pinned"
      if !noTakes r then
        return some s!"with CTA {ci}'s outcomes changed: a take of a tagged word, which these runs do not evaluate across CTAs"
      let sh := Shared.of r
      if (r.handoffError sh.ledgers).isSome then
        return some s!"with CTA {ci}'s outcomes changed: an open handoff read"
      if let some s := holds0.find? (!·.holdsWith r sh) then
        return some s!"with CTA {ci}'s outcomes changed: {s.label} does not hold"
      return none) chunk
    runs := runs + chunk.size
    if let some why := res.findSome? id then return fail runs why
  return { input := i.name, ok := true, runs, why := "" }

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
  let isP1 : SpecId → Bool
    | .tmemReuse | .storeReuse | .proxyFence => true
    | _ => false
  if ss.any isP1 then return certifyP1 k i info r0 holds0 (words r0)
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
