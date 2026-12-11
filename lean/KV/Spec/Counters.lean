/-
Copyright (c) Meta Platforms, Inc. and affiliates.

This source code is licensed under the MIT license found in the
LICENSE file in the root directory of this source tree.
-/

/-
P0-2's counter rules (references/specs.md, "P0-2", counters; KIR change 35), per counter word: a
32-bit shared-memory word of one CTA (the KIR's counter in the CTA of some rank of the cluster),
which `ctr_init` zeroes, `ctr_add` adds to (atomic, modulo 2^32) and `ctr_wait` reads in a spin
while `word cmp bound` holds. A counter wait does not stop its role trace (Eval.lean runs on past
it, as past an mbarrier wait), so the rules below decide whether it returns. On a run with
complete role traces and the barrier ledgers `Ls` of its clusters:

FAIL (counterexamples certain in the model, as P0-2's others: relative to the ledger and to
P0-7's optimistic progress):
* a hang: a counter wait still blocked when no role instance can move in the optimistic progress
  of Global.lean (`G.progress`: every add takes effect when its event is reached; mbarrier waits,
  named barriers and takes block as for P0-7). The adds reached then bound those of any
  execution that reaches the wait, so the word never fails the test: the spin never ends;
* a word never zeroed: a word with an add or a wait but no `ctr_init` in its CTA (its start
  value is unknown);
* an add or a wait not ordered after the zeroing: one that sound happens-before (Ledger.lean
  `surelyBeforeAll`, without the lockstep credit) does not put after the `ctr_init` of its word
  (its one zeroing): the zero store may erase the add, or the spin may read the word before it
  is zeroed.

UNDECIDED: such an add or wait of a word zeroed more than once (a reset of the word on purpose,
which the model does not follow: it sums every add); the adds of a word, summed as integers,
reach 2^31 while a signed test reads it, or 2^32: the word may wrap, so a test that failed need not stay failed and the hang rule does not
apply (the progress argument needs a word that only grows and a test that stays released once
released); a counter word whose CTA has no barrier ledger; a ledger that does not converge or a
progress analysis without fixpoint (as P0-7).

Notes (no effect on the verdict): adds beyond what the word's waits need. P0-2 does not decide
which add releases which wait: with one adding thread the word passes its values in that
thread's order, so no wait is released before the adds that precede it there.
-/
import KV.Spec.Global

namespace KV.Counters

open Global

structure Outcome where
  fails : Array Issue := #[]
  undec : Array Issue := #[]
  notes : Array Issue := #[]
  deriving Inhabited

def Outcome.ok (o : Outcome) : Bool := o.fails.isEmpty && o.undec.isEmpty

def cmpText : CtrCmp → String
  | .sle => "<= (signed)" | .slt => "< (signed)" | .ule => "<= (unsigned)" | .ult => "< (unsigned)"

/-- The least total of adds (from 0, without wrapping) that releases a spin while
`word cmp bound`, or none if no total below 2^32 does. -/
def need (cmp : CtrCmp) (bound : Int) : Option Int :=
  let s := if bound ≥ 2 ^ 31 then bound - 2 ^ 32 else bound
  match cmp with
  | .sle => some (max 0 (s + 1))
  | .slt => some (max 0 s)
  | .ule => if bound + 1 < 2 ^ 32 then some (bound + 1) else none
  | .ult => some bound

/-- Whether `r` names a counter (its traces hold a counter event). -/
def hasCounters (r : Run) : Bool :=
  r.ctas.any fun c => c.roles.any fun t => t.events.any fun e =>
    match e.ev with
    | .ctrInit .. | .ctrAdd .. | .ctrWait .. => true
    | _ => false

/-- The cluster role (rank x roles + role) of instance `g` in cluster `ci` of `G`, if its CTA is
a member. -/
def clusterRole (G : G) (ci : Nat) (g : Nat) : Option Nat :=
  (G.clusters[ci]!.ctas.findIdx? (· == G.ctaOf g)).map fun rk => rk * G.nr + g % G.nr

/-- The counter rules on run `r` with its barrier ledgers `Ls` (module doc). -/
def analyze (r : Run) (Ls : Ledgers) : Outcome := Id.run do
  if !hasCounters r then return {}
  let G := build r Ls
  let P := G.progress
  let iss (g p : Nat) := issueAt G g p
  let mut fails : Array Issue := #[]
  let mut undec : Array Issue := #[]
  let mut notes : Array Issue := #[]
  -- per word: its adds summed, whether a signed test reads it
  let tot : Array Int := G.cadds.foldl (init := Array.replicate G.ckeys.size 0) fun a x => a.modify x.key (· + x.n)
  let signed : Array Bool := G.cwaits.foldl (init := Array.replicate G.ckeys.size false) fun a w =>
    a.modify w.key (· || w.cmp matches .sle | .slt)
  let wraps (k : Nat) : Bool := tot[k]! ≥ 2 ^ 32 || (signed[k]! && tot[k]! ≥ 2 ^ 31)
  for k in [0:G.ckeys.size] do
    if wraps k then
      let w? := (G.cwaits.find? (·.key == k)).map fun w => (w.g, w.pos)
      let (g, p) := w?.getD ((G.cadds.find? (·.key == k)).map (fun a => (a.g, a.pos))).get!
      undec := undec.push (iss g p s!"not decided: the adds to {G.ctrName k} total {tot[k]!}: the word may wrap past its test's range ({if signed[k]! then "2^31, a signed test" else "2^32"}), so a spin released once need not stay released")
  -- hangs (on words that cannot wrap)
  for g in [0:G.n] do
    if let some b := P.stuck[g]! then
      if b.kind == 3 then
        let W := G.cwaits[b.a]!
        if !wraps W.key then
          let n := (G.cadds.filter (·.key == W.key)).size
          fails := fails.push (iss g b.pos s!"counter wait never returns (hang): it spins while {G.ctrName W.key} {cmpText W.cmp} {W.bound}, and the adds reached on the word total {P.ctrTot[W.key]!} when no role instance can move ({n} add event(s) of the launch target it)")
  -- zeroing: present, and before every add and wait of its word (sound happens-before)
  for k in [0:G.ckeys.size] do
    let inits := G.cinits.filter (·.key == k)
    let uses : Array (Nat × Nat × String) :=
      (G.cadds.filter (·.key == k)).map (fun a => (a.g, a.pos, "add")) ++
      (G.cwaits.filter (·.key == k)).map (fun w => (w.g, w.pos, "wait"))
    if uses.isEmpty then continue
    if inits.isEmpty then
      let (g, p, _) := uses[0]!
      fails := fails.push (iss g p s!"{G.ctrName k} is used (an add or a wait) but never zeroed in its CTA: no ctr_init, so its start value is unknown")
      continue
    let some ci := G.clusterOf[G.ckeys[k]!.1]!
      | do
        let (g, p, _) := uses[0]!
        undec := undec.push (iss g p s!"not decided: the CTA of {G.ctrName k} has no barrier ledger, so the order of its zeroing is not checked")
        continue
    let L := G.clusters[ci]!.L
    let nroles := G.clusters[ci]!.ctas.size * G.nr
    let bounds := waitBounds L nroles (·.minPhase)
    -- per instance, its uses in program order: the prefixes surely before each, incrementally
    let insts := (uses.map (·.1)).toList.eraseDups.toArray
    let mut bad : Array (Nat × Nat × String × CInit) := #[]
    for g in insts do
      let some cr := clusterRole G ci g | continue
      let mine := (uses.filter (·.1 == g)).qsort (·.2.1 < ·.2.1)
      let pre := surelyBeforeAll L bounds false cr (mine.map (·.2.1))
      for ((_, p, what), (before, _)) in mine.zip pre do
        if let some I := inits.find? fun I => !((clusterRole G ci I.g).any (I.pos < before.getD · 0)) then
          bad := bad.push (g, p, what, I)
    -- one line per kind of use, at its first unordered event; with several zeroings the
    -- word may be reset on purpose, which the model does not follow: not decided
    for what in #["add", "wait"] do
      let mine := bad.filter (·.2.2.1 == what)
      if let some (g, p, _, I) := mine[0]? then
        let more := if mine.size > 1 then s!" ({mine.size} {what} events of the word are not)" else ""
        let line := s!"this counter {what} on {G.ctrName k} is not ordered after the word's zeroing at {G.locAt I.g I.pos} ({G.instName I.g}) by happens-before{more}"
        if inits.size == 1 then
          fails := fails.push (iss g p s!"{line}: {if what == "add" then "the zero store may erase the add" else "the spin may read the word before it is zeroed"}")
        else
          undec := undec.push (iss g p s!"not decided: {line}, and the word is zeroed {inits.size} times: a reset of the word is not modeled")
  -- adds beyond what the waits need (notes)
  for k in [0:G.ckeys.size] do
    if wraps k then continue
    let ws := G.cwaits.filter (·.key == k)
    let needs := ws.filterMap fun w => need w.cmp w.bound
    if ws.isEmpty || needs.size < ws.size then continue
    let top := needs.foldl max 0
    if tot[k]! > top then
      let a := (G.cadds.filter (·.key == k)).back!
      notes := notes.push (iss a.g a.pos s!"the adds to {G.ctrName k} total {tot[k]!}, {tot[k]! - top} more than its waits need (the last needs {top}): those units release no wait")
  -- the hang and order rules rest on the converged ledgers (assumed phases, sound bounds) and
  -- on a progress fixpoint
  let why? : Option String :=
    if !Ls.all (·.2.all (·.converged)) then some "a barrier ledger of the run does not converge"
    else if !P.fixpoint then some "the progress analysis reached no fixpoint" else none
  if let some why := why? then
    if !fails.isEmpty then
      undec := undec ++ fails.map (fun i => { i with msg := s!"not decided ({why}): {i.msg}" })
      fails := #[]
  return { fails, undec, notes }

end KV.Counters

namespace KV

/-- P0-2's counter rules hold on `r` (`Counters.analyze`; trivially without counters). -/
@[noinline] def Counters.Holds (r : Run) : Bool := (Counters.analyze r r.ledgers).ok

end KV
