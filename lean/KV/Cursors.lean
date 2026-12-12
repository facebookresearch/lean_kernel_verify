/-
Copyright (c) Meta Platforms, Inc. and affiliates.

This source code is licensed under the MIT license found in the
LICENSE file in the root directory of this source tree.
-/

/-
The cursor certificate. A KIR whose `representative` names "claims" was evaluated on one
feasible schedule (the claiming CTAs claim in turn), so scripts/lkv.py reports its PASSes as
UNDECIDED. The ticket certificate (KV/Tickets.lean) covers claims whose values are only
compared; this one covers work-index claims ("cursors": a claimed value picks the next work
item, and a claimer stops claiming once its item is past the end) by enumerating every order
of the fetch-adds exactly, under a cap.

Pins. A run under claim pins (`Host.cursor`): the k-th claim of a role (CTA linear index, role
index) on a word reads its pinned position p, as p x add (the word starts at 0, KIR change 18;
wrapped at the word's width); a claim with no pin stops its role there (its instance is the
role's `pendingClaim`), and a value no role made yet stops the role that uses it (a poisoned
variable, a handoff read with no record), so every event of the run is a function of the pins
alone: adding a pin changes nothing before the newly pinned claim.

Enumeration. A node is a pin map, evaluated with `eval`'s evaluator (`evalCursor`: a kernel with
asynchronous handoff puts a cluster at a time, its putters first; one pass, as no certified run
has takes). Its frontier is every role stopped at an unpinned claim; its children pin one frontier
claim, on any word, to the next position of its word (the pins on that word so far). Nodes are
deduplicated by their pin map: the evaluation is a function of the pins alone, so two orders of
pinning that give the same map give the same run. A node with no frontier is a complete run (a
leaf). The root is the empty map.

Why the leaves cover every execution. The fetch-adds on one word are totally ordered (coherence
order), consistently with each thread's program order and with happens-before, and the i-th of
them reads i x add. Take an execution and a linearization of its claims that is a topological
order of happens-before restricted to them (one exists: happens-before is acyclic) and keeps
each word's coherence order. Walking it, a claim is its role's first claim not yet pinned (the
role's earlier claims come before it), and everything its role read before it was made by
happens-before-earlier events, whose claims are pinned already: so the evaluation of the node
made of the claims before it reaches the claim (it is in that node's frontier), and pins it to
its word's next position, the value it reads in the execution. So every execution's claim values
are one leaf. Leaves may include orders no execution has (happens-before the evaluator does not
enforce, e.g. between the CTAs of a cluster): a superset, which only costs runs.

Certified: every leaf is complete (no role stopped, every handoff read found its record), every
claim of it read a pin and every pin was read once, no claimed word of it is written otherwise,
its claims read exactly 0, v, ..., (N - 1) v per word (`claimChainProblems`), it passes
`checkRun`'s other checks (but the representative turn order, which a leaf does not follow) and
`checkMetaWritten`, has no open handoff read and no takes or tagged stores, and it holds every
spec that holds on the representative run (`eval`), each checked anew (the leaves differ in
their data accesses, work items and coverage). Then the representative run's PASSes hold on
every schedule; its FAILs stay as they are (witnessed by a feasible schedule). A spec that fails
on a leaf only leaves the input not certified (the leaf need not be feasible).

Not certified, with the reason: a P0-6 witness KIR; a representative run that fails or has an
open handoff read (no upgrade of its UNDECIDEDs); takes or tagged stores (values one CTA reads
from another's sync-word stores); a claimed word that is also written otherwise (a store, or a
write the model does not fix, in the representative run or a leaf), or whose start value the
input gives as other than 0; no spec holding on the representative run (nothing to keep); a
failing leaf; more claim
orders than `cap` estimated from the representative run (`estimate`: per word the multinomial
of its claimers' claim counts, before any node is evaluated; a heuristic, since the counts
depend on the order, but refusing is always sound: it only loses a certificate); and more than
`cap` node evaluations (each costs about a full run; counted before each chunk is evaluated,
never "certified on the part explored"; every prefix of a claim order is one node, so L
complete runs take up to about 3 L evaluations).

Trusted, as for the ticket certificate: `#lkv_cursors` adds an axiom from this evaluation
(deterministic evaluation given the claim values, the enumeration code, the cap). The walk above
also trusts the KIR to make a role read a value of another role only after its own
synchronization with the writer, as the frontends translate them: a `handoff_get` is a load of
the whole role after the role's own wait on the slot, an `rget` follows a barrier of the whole
role; a hand-written KIR whose role read with one warp what another warp's synchronization
ordered, and claimed with the other, could make the enumeration miss orders. The certificate
command evaluates the representative run again (`eval`, as `#lkv_check` did).
-/
import KV.Tickets

namespace KV.Cursors

/-- Claim pins (`Host.cursor`): (word, CTA linear index, role index, the role's claim number on
the word) -> position. -/
abbrev Pins := Std.HashMap (Word × Nat × Nat × Nat) Nat

/-- A claim instance: word, CTA linear index, role index, the role's claim number on the word. -/
abbrev Inst := Word × Nat × Nat × Nat

/-- The most node evaluations the certificate makes (each about the cost of a full run); above,
not certified. -/
def cap : Nat := 512

/-- C(n, k). -/
def binom (n k : Nat) : Nat := Id.run do
  let k := min k (n - k)
  let mut res := 1
  for j in [0:k] do
    res := res * (n - j) / (j + 1)
  return res

/-- The orders of the claims of run `r` if each claimer (CTA, role) made on each word the claims
it makes in `r`: per word the multinomial N! / (c_1! ... c_k!) of its claimers' claim counts,
multiplied over the words. A heuristic estimate of the complete runs (the claim counts depend on
the order), used only to refuse early (`certify`); refusing is always sound. -/
def estimate (r : Run) : Nat := Id.run do
  let mut counts : Std.HashMap Word (Std.HashMap (Nat × Nat) Nat) := {}
  for (c, ci) in r.ctas.zipIdx do
    for t in c.roles do
      for (w, _, _) in t.claimed do
        let m := counts.getD w {}
        counts := counts.insert w (m.insert (ci, t.role) (m.getD (ci, t.role) 0 + 1))
  let mut est := 1
  for (_, m) in counts.toList do
    let mut n := 0
    for (_, c) in m.toList do
      n := n + c
      est := est * binom n c
  return est

/-- Node evaluations made at once (parallel tasks, `parMap`); the chunks run one after another,
which bounds the memory the runs take. -/
def chunkSize : Nat := 16

/-- The canonical text of a pin map (the deduplication key; `#eval dump`'s lines): its entries
`t.e:cta.role.k=p`, sorted. -/
def key (p : Pins) : String :=
  let xs := p.toList.map fun ((w, c, r, k), v) => s!"{w.t}.{w.e}:{c}.{r}.{k}={v}"
  " ".intercalate (xs.toArray.qsort (· < ·)).toList

/-- The schedule of a pin map, as messages show it: per word, the claimers (CTA, role) in the
order of their positions. -/
def schedule (h : Host) (p : Pins) : String :=
  let byWord : Std.HashMap Word (Array (Nat × String)) := p.fold (init := {}) fun m (w, c, r, _) v =>
    m.insert w ((m.getD w #[]).push (v, s!"cta {pidStr (h.pidAt c)} role {r}"))
  let parts := byWord.toList.map fun (w, xs) =>
    let name := s!"{(h.tensors[w.t]?.map (·.decl.name)).getD "?"}[{w.e}]"
    s!"{name}: {", ".intercalate ((xs.qsort (·.1 < ·.1)).toList.map (·.2))}"
  if parts.isEmpty then "no claim pinned" else "; ".intercalate (parts.toArray.qsort (· < ·)).toList

/-- The frontier of a run under pins: the instance of each role stopped at an unpinned claim. -/
def frontier (r : Run) : Array Inst :=
  r.ctas.zipIdx.foldl (init := #[]) fun acc (c, ci) =>
    c.roles.foldl (init := acc) fun acc t => match t.pendingClaim with
      | some (w, k) => acc.push (w, ci, t.role, k)
      | none => acc

/-- The next position of word `w` under pins `p`: the pins on it so far. -/
def next (p : Pins) (w : Word) : Nat :=
  p.fold (init := 0) fun n (w', _, _, _) _ => if w' == w then n + 1 else n

/-- Why the claims of complete run `r` are not exactly the pins `p` (`none`: they are): every
claim of a role read the pin of its instance, as its position times its add, and every pin was
read once. -/
def pinsRead (r : Run) (p : Pins) : Option String := Id.run do
  let mut n := 0
  for (c, ci) in r.ctas.zipIdx do
    for t in c.roles do
      let mut count : Std.HashMap Word Nat := {}
      for (w, old, add) in t.claimed do
        let k := count.getD w 0
        count := count.insert w (k + 1)
        n := n + 1
        let some pos := p[(w, ci, t.role, k)]?
          | return some s!"cta {pidStr c.pid} role {t.role}: its claim {k} has no pin"
        let m : Int := 2 ^ r.host.syncWidth w.t
        if old % m != ((pos : Int) * add) % m then
          return some s!"cta {pidStr c.pid} role {t.role}: its claim {k} read {old}, not its pin {pos} x {add}"
  if n != p.size then return some s!"{p.size} pins, {n} claims read them"
  return none

/-- A claimed word of run `r` that a role also writes otherwise (a store, `gsig`, or a write the
model does not fix, `gdirty`): its claims would not read 0, v, 2 v, ... (`none`: no such word). -/
def storedClaimed (r : Run) : Option Word := Id.run do
  let claimed : Std.HashSet Word := r.ctas.foldl (init := {}) fun s c =>
    c.roles.foldl (init := s) fun s t => t.claimed.foldl (init := s) fun s (w, _, _) => s.insert w
  for c in r.ctas do
    for t in c.roles do
      for e in t.events do
        match e.ev with
        | .gsig w _ | .gdirty w => if claimed.contains w then return some w
        | _ => pure ()
  return none

/-- A claimed word of run `r` whose start value the input gives (its metadata contents, KIR
change 41) as other than 0, with that value: the claims are counted from 0 (KIR change 18). -/
def startNonZero (r : Run) : Option (Word × Int) := Id.run do
  for c in r.ctas do
    for t in c.roles do
      for (w, _, _) in t.claimed do
        if let some v := (r.host.tensors[w.t]?.bind (·.contents[w.e.toNat]?)) then
          if v != 0 then return some (w, v)
  return none

/-- Why complete run `r` (a leaf, under pins `p`) does not certify the specs `holds0` (`none`:
it does): a stopped role or a handoff read with no record (an incomplete run), its claims and
pins (`pinsRead`), a claimed word written otherwise (`storedClaimed`), `checkRun`'s checks but
the representative turn order, `checkMetaWritten`, an
open handoff read, and every spec of `holds0`, checked on the run. -/
def leafProblem (k : Kernel) (holds0 : List SpecId) (r : Run)
    (putters : Std.HashMap String (List Nat)) (p : Pins) : Option String := Id.run do
  for c in r.ctas do
    for t in c.roles do
      if t.stopped then return some s!"cta {pidStr c.pid} role {t.role} stops: {t.why.detail}"
      if let some l := t.missing[0]? then
        return some s!"cta {pidStr c.pid} role {t.role}: the handoff read at {l} has no record"
  if let some why := pinsRead r p then return some why
  if !Tickets.noTakes r then
    return some "a CTA reads what another stores to a sync word (takes or tagged stores)"
  if let some w := storedClaimed r then
    return some s!"the claimed word {(r.host.tensors[w.t]?.map (·.decl.name)).getD "?"}[{w.e}] is also stored to"
  match checkRun k r putters (turns := false) with
  | .error e => return some e.msg
  | .ok r =>
    match checkMetaWritten r with
    | .error e => return some e.msg
    | .ok () =>
      let sh := Shared.of r
      if (r.handoffError sh.ledgers).isSome then return some "an open handoff read"
      if let some s := holds0.find? (!·.holdsWith r sh) then return some s!"{s.label} does not hold"
      return none

/-- One node: the run of `k` under pins `p` on the host and role order `setup` (`cursorSetup`,
`evalCursor`): its frontier, or for a leaf `none` when it certifies `holds0` (`leafProblem`; with
`check` false, any complete run), else why not, with the node's schedule. -/
def node (k : Kernel) (setup : Host × List Nat × Std.HashMap String (List Nat))
    (holds0 : List SpecId) (check : Bool) (p : Pins) : Except String (Option (Array Inst)) :=
  let (h, order, putters) := setup
  match evalCursor h order p with
  | .error e => .error s!"the run under claim pins fails ({e.msg})"
  | .ok r =>
    let fr := frontier r
    if !fr.isEmpty then .ok (some fr)
    else if !check then .ok none
    else match leafProblem k holds0 r putters p with
      | none => .ok none
      | some why => .error s!"in the claim order {schedule r.host p}: {why}"

/-- The enumeration (module doc): from the empty pin map, every node's children, deduplicated by
their pin maps, under `cap`. The leaves' pin maps, the node evaluations, or why not certified. -/
def explore (k : Kernel) (i : Input) (holds0 : List SpecId) (check : Bool) :
    Except String (Array Pins × Nat) := Id.run do
  let setup ← match cursorSetup k i with
    | .ok s => pure s
    | .error e => return .error s!"the setup of the runs fails ({e.msg})"
  let mut seen : Std.HashSet String := ({} : Std.HashSet String).insert (key {})
  let mut level : Array Pins := #[{}]
  let mut evals := 0
  let mut leaves : Array Pins := #[]
  while !level.isEmpty do
    let mut nextLevel : Array Pins := #[]
    let mut start := 0
    while start < level.size do
      let chunk := level.extract start (start + chunkSize)
      if evals + chunk.size > cap then
        return .error s!"the claim orders need more than {cap} node evaluations ({evals} made, {level.size - start + nextLevel.size} more nodes found)"
      start := start + chunkSize
      evals := evals + chunk.size
      let res := parMap (node k setup holds0 check) chunk
      for (p, out) in chunk.zip res do
        match out with
        | .error why => return .error why
        | .ok none => leaves := leaves.push p
        | .ok (some fr) =>
          for inst in fr do
            let child := p.insert inst (next p inst.1)
            let kk := key child
            unless seen.contains kk do
              seen := seen.insert kk
              nextLevel := nextLevel.push child
    level := nextLevel
  return .ok (leaves, evals)

/-- The cursor certificate of `k` on `i` for the specs `ss` (module doc): certified when every
leaf certifies the specs of `ss` that hold on the representative run; `runs` counts the leaves
(complete runs), and a certified one's `why` the node evaluations. -/
def certify (ss : List SpecId) (k : Kernel) (i : Input) : Tickets.Cert := Id.run do
  let fail (runs : Nat) (why : String) : Tickets.Cert := { input := i.name, ok := false, runs, why }
  if k.witness then return fail 0 "a P0-6 witness KIR (its claims follow the witness run's rules)"
  let res := eval k i
  if let .error e := res then return fail 1 s!"the representative run fails ({e.msg})"
  let .ok r0 := res | return fail 1 "the representative run fails"
  let sh0 := Shared.of r0
  if (r0.handoffError sh0.ledgers).isSome then
    return fail 1 "the representative run has an open handoff read"
  if !Tickets.noTakes r0 then
    return fail 1 "a CTA reads what another stores to a sync word (takes or tagged stores)"
  if let some w := storedClaimed r0 then
    let name := s!"{(r0.host.tensors[w.t]?.map (·.decl.name)).getD "?"}[{w.e}]"
    return fail 1 s!"the claimed word {name} is also stored to"
  if r0.host.claimOrder.isEmpty then return fail 1 "the representative run claims nothing"
  if let some (w, v) := startNonZero r0 then
    let name := s!"{(r0.host.tensors[w.t]?.map (·.decl.name)).getD "?"}[{w.e}]"
    return fail 1 s!"the claimed word {name} starts at {v}, not 0 (the input's metadata contents)"
  let est := estimate r0
  if est > cap then
    let shown := if est > 10 ^ 12 then "more than 10^12" else toString est
    return fail 1 s!"the claim orders need more than {cap} runs: at least {shown} orders estimated from the representative run"
  let holds0 := ss.filter (·.holdsWith r0 sh0)
  if holds0.isEmpty then return fail 1 "no spec holds on the representative run: nothing to keep"
  match explore k i holds0 true with
  | .error why => return fail 1 why
  | .ok (leaves, evals) =>
    return { input := i.name, ok := true, runs := leaves.size, why := s!"{evals} node evaluations" }

/-- The leaves of the enumeration of `k` on `i` without spec checks (tests/lean/cursors compares
them with a brute-force enumeration): one `CURSOR_RUN <input> <pins>` line per leaf (`key`),
sorted, then `CURSOR_NODES <input> <node evaluations>`, or `CURSOR_ERROR <input> <why>`. -/
def dump (k : Kernel) (i : Input) : String :=
  match explore k i [] false with
  | .error why => s!"CURSOR_ERROR {i.name} {why}"
  | .ok (leaves, evals) =>
    let lines := (leaves.map key).qsort (· < ·)
    "\n".intercalate ((lines.map (s!"CURSOR_RUN {i.name} " ++ ·)).toList ++ [s!"CURSOR_NODES {i.name} {evals}"])

/-- `leafProblem` on the first complete run of `k` on `i` evaluated again with one more pin, for
an instance no role reaches (tests/lean/cursors/enumerate.py checks that a pin no claim reads is
caught): `CURSOR_EXTRA_PIN <input> <why>`. -/
def extraPin (k : Kernel) (i : Input) : String :=
  let why := match cursorSetup k i, explore k i [] false with
    | .ok (h, order, putters), .ok (leaves, _) =>
      match leaves[0]?, (leaves[0]?.bind (·.toList.head?)) with
      | some p, some ((w, _, _, _), _) =>
        let p' := p.insert (w, h.grid.1 * h.grid.2.1 * h.grid.2.2, 0, 0) 0
        match evalCursor h order p' with
        | .ok r => (leafProblem k [] r putters p').getD "none"
        | .error e => s!"error: {e.msg}"
      | _, _ => "no complete run"
    | _, _ => "no enumeration"
  s!"CURSOR_EXTRA_PIN {i.name} {why}"

/-- The roles of the first complete run of `k` on `i` that claimed and are `exact` all the same
(tests/lean/cursors/enumerate.py checks there are none: a claim binds a value the input alone does
not fix, `St.imported`, so no access of a role after its claim is certain on every execution):
`CURSOR_EXACT <input> <n>`. -/
def exactClaimers (k : Kernel) (i : Input) : String :=
  let n := match cursorSetup k i, explore k i [] false with
    | .ok (h, order, _), .ok (leaves, _) =>
      match leaves[0]? with
      | some p =>
        match evalCursor h order p with
        | .ok r => toString (r.ctas.foldl (init := 0) fun n (c : CtaTrace) =>
            c.roles.foldl (init := n) fun n (t : RoleTrace) => if !t.claimed.isEmpty && t.exact then n + 1 else n)
        | .error e => s!"error: {e.msg}"
      | none => "no complete run"
    | _, _ => "no enumeration"
  s!"CURSOR_EXACT {i.name} {n}"

end KV.Cursors
