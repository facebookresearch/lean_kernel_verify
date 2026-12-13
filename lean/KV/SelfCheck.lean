/-
Copyright (c) Meta Platforms, Inc. and affiliates.

This source code is licensed under the MIT license found in the
LICENSE file in the root directory of this source tree.
-/

/-
Self-checks of the evaluator's shortcuts (tests/lean/run_all.sh). No theorem, verdict or report
uses this module, and KV.lean does not import it (scripts/build_lean.sh compiles it into
libKV.so, as every module under lean/). `frontend/emit_lean.py --selfcheck` writes, instead of
`#lkv_check`,

  #eval KV.SelfCheck.run kernel input SPECS

(SPECS: the specs `#lkv_check` decides for the KIR, e.g. `[.storeReuse]`), which checks on that
input:

1. the evaluation, twice, the two runs compared event by event:
   * `KV.eval`: the CTAs in parallel threads, each run of CTAs on its own copy of the host
     (`evalAll`, `parMapDedicated`, `Host.copy`), the lane loops of tensor
     expressions and masks without per-lane state (`mapBin`, `cmpLanes`, `bcastData`,
     `maskedVals`), a global access's affine offsets and box masks (`affineOffsets`,
     `maskBox`);
   * `evalRef`: the CTAs one after another in a loop that stops at the first error, as `eval`
     did before (`evalAllRef`: each CTA's roles in the plan's order, its handoff records and relay
     slots carried from role to role), and the reference lane loops those replace (`Ctx.ref`:
     `mapBinRef`, the zipped comparison, `bcastDataRef`, the zipped filter, offsets and masks
     lane by lane); in every pass of a
     run with sync tensors, with the same handoff and claim checks (`evalWith`, which `eval` is
     with `evalAll`), so the passes, their stores and claimers (`Host.puts`, `Host.claimOrder`)
     are compared too;
2. every spec's result in the report (verdict, certainty, every counterexample and note line)
   as `SpecId.resultWith` computes it from the shared analyses (`Shared`: P0-3's intervals for
   the decision and the lines, the pair searches of P1-1..P1-3 for the decision and the
   report, P0-1's per-event checks, P0-7's analysis with the shared ledgers) against
   `resultRef`, which computes each from scratch with the decisions `decide (s.Holds r)`, as the
   report did before (P0-3: per intended element, its targets and plain-store ledgers; P0-1 and
   P0-5: every event's lines by `Bounds.eventIssuesRef` and `eventNotesRef`, CTA after CTA
   (`Run.collectRef`), P0-1's event lines also where the decision accepted every event);
3. if SPECS has P1-1, P1-2 or P1-3, the pairs of that spec's search the decision and the report
   use (`Shared`: `TmemReuse.pairs`, the window search; `StoreReuse.pairs`, the cursor search;
   `ProxyFence.pairs`, the hull search with shared landing cuts) against a search that tries
   every pair (`tmemPairsRef`: every pair of accesses of a column group, the search the window
   search replaced; `storePairsRef`: every (store, write) pair, by `StoreReuse.pairs`'
   definition; `proxyPairsRef`: every (generic access, async access) pair, by
   `ProxyFence.pairs`' definition), in every cluster: the same pairs in the same order. P1-1's
   decision and report read `TmemReuse.pairAgg`, the window search tallying its pairs, which
   must be the aggregate of `TmemReuse.pairs`' list (`PairAgg.ofPairs`); P1-3's read
   `ProxyFence.pairAgg`, the hull search tallying its pairs with one kind per class of plain
   access (`ProxyFence.breakpoints`), which must be the aggregate of `ProxyFence.pairs`' list
   (`ProxyFence.PairAgg.ofPairs`); P1-2's and P1-3's reports read each cluster's summary
   (`StoreReuse.withPairs`, `ProxyFence.withPairs`), which 2. compares with the report computed
   from every cluster's view and pairs (`StoreReuse.analyze`, `ProxyFence.analyze`);

4. every complete cluster's barrier ledger, P0's and the P1 specs' (`Run.ledgers`,
   `Run.ledgersP1`; their arrivals bisected as scalars, `ArrIx`, in `saturate`, `groupStep` and
   `mayBeforeReturn`; every role's closures at once, `surelyBeforeAllRoles`; the landers'
   attribution with hash maps, `SlotLedger.attributeWith`; merge sorts), its landing runs one
   landing each (`RoleSlot.expandTx`), against the ledger computed with the reference helpers and
   without landing runs (`ledger` with `ref`: `RoleSlot.arrivals` and `creditArrivals` for the
   arrivals; each role's closures by `surelyBeforeAll`; `SlotLedger.attributeWithRef`;
   `Array.qsort`; `mayBeforeReturnRef`, one `returnCuts` per wait in sequence; `completedIn` and
   `completedUpTo`, which scan the waits; `arrivalsMayPrecede` with a copy of the cuts per wait
   checked; a closure per landing), slot by slot, and on a slot left not decided the candidate
   phases of its landings (`roundPuts`), landing by landing;
5. if SPECS has P1-1, P1-2 or P1-3, every complete cluster's closures of that spec, sound and
   lock (`TmemReuse.closures`, `StoreReuse.closures`: `closuresScc`, one value per wait for all
   roles at once, P1-2's and P1-3's credits bisecting the arrivals as scalars, `ArrIx`), against
   those of the reference (`closuresWith` with the spec's saturation, role by role, the credits
   bisecting `RoleSlot.arrivals`), `thr` as a map (`StoreReuse.Hb.same`: its list order follows the order of the
   credits);

6. on a run with open handoff reads, the first one the barrier ledgers do not show
   (`Handoff.problem`: each cluster's context built once, its events indexed,
   `arrivalsMayPrecede`'s fixpoints warm-started by `mayPrecedeCuts`) against
   `Handoff.problemRef` (per read, a scan for its cluster, its waits again, its putters' events
   scanned, `arrivalsMayPrecede` from the start);
7. if SPECS has P0-6, its findings in every CTA (`NamedBarriers.analyze`: the pairing with each
   role's operations per barrier indexed once, `NamedBarriers.pair`) against the pairing that
   scans each role's remaining operations for each question (`NamedBarriers.pairRef`:
   `usesLater`, `potential`);

then prints `SELFCHECK <input> OK <counts>` (with 3., `same pairs as the reference searches:`
and per search its clusters and pairs; with 5., `same closures as the reference in <n>
cluster(s)`; with 7., `same P0-6 pairing as the reference in <n> CTA(s)`), or
`SELFCHECK <input> DIFF <what>` at the first difference. tests/lean/fast_paths.lean checks the same lane loops on synthetic operands (every
operation and width, edge values). The reference searches are quadratic in a cluster's accesses
(P1-2: stores times writes), so tests/lean/run_all.sh runs its fixture sized for the window
search's cost (p1/s2t_drain_scale) without self-checks.

The `BitVec` operations (KV/BV.lean), `binBV`, `wraps`, `cmpBV`, `select3`, the parallel maps
(`parMap_eq`, `Run.ledgersPar_eq`, `Run.ledgersP1Par_eq`, `Run.collect_eq`), the fast decisions
(`Bounds.eventOkB_eq`, `Bounds.holdsPar_eq`, `Coverage.okIv_eq`, `TmemReuse.holdsB_eq`,
`StoreReuse.holdsOnB_eq`, `ProxyFence.holdsOnB_eq`) and the decisions
from the shared analyses (`holdsWith_of`, `checkAll_snd`) are proved equal to what they replace;
2. checks the report lines, which no theorem covers, and 3. the pair searches:
`TmemReuse.Holds`, `StoreReuse.Holds` and `ProxyFence.Holds` are stated over them, and that
they miss no pair is argued in their docstrings, not proved.
-/
import KV.Check

namespace KV.SelfCheck

/-- `evalAll` as it was: every CTA in x-fastest order, one after another, each CTA's roles in
`order` with its handoff records and relay slots carried from role to role, each role run with
the reference lane loops (`Ctx.ref`); the first error stops the loop. -/
def evalAllRef (h : Host) (order : List Nat) : Except EvalError (Array CtaTrace) := do
  -- KIR change 36: asynchronous puts land in other CTAs, so a cluster at a time
  if let some isPutter := asyncPutters h.kernel then return ← evalAllAsync h order isPutter (ref := true)
  let roles := h.kernel.roles.toArray
  let (gx, gy, gz) := h.grid
  let mut ctas := Array.emptyWithCapacity (gx * gy * gz)
  for z in [0:gz] do
    for y in [0:gy] do
      for x in [0:gx] do
        let rank := h.rankOf (x, y, z)
        let cta := x + gx * (y + gy * z)
        let mut traces := Array.replicate roles.size ({ role := 0, events := #[], stopped := false } : RoleTrace)
        let mut records : Handoffs := {}
        let mut relay : Relay := {}
        for ri in order do
          if let some role := roles[ri]? then
            let rr := runRoleRun h (x, y, z) ri role rank records cta relay (ref := true)
            let t ← match rr.trace with
              | .ok t => pure t
              | .error e => throw (withCertainStop (traces.map fun t =>
                  (t, s!"cta {pidStr (x, y, z)} role {(roles[t.role]?.map (·.name)).getD "?"}")) e)
            traces := traces.set! ri t
            records := rr.records
            -- a putter blocked at a take never writes its later slots
            relay := if t.blocked then (relayChans false role.body).foldl (fun m c => m.insert (blockedKey c) 1) rr.relay
              else rr.relay
        ctas := ctas.push { pid := (x, y, z), roles := traces, rank }
  pure ctas

/-- `eval` as it was: `evalWith` (the role order, the passes of a run with sync tensors, the
handoff and claim checks) with `evalAllRef`. -/
def evalRef (k : Kernel) (inp : Input) : Except EvalError Run := evalWith evalAllRef k inp

/-- The parts of two role traces a spec (or a pass of `evalSyncPasses`) reads. -/
def sameTrace (a b : RoleTrace) : Bool :=
  a.role == b.role && a.stopped == b.stopped && a.why == b.why && a.events.size == b.events.size &&
  (a.events.zip b.events).all (fun (x, y) => x.ev == y.ev && x.loc == y.loc && x.work == y.work &&
    x.red == y.red && x.nondet == y.nondet && x.issuer == y.issuer) &&
  a.blocked == b.blocked && a.claimed == b.claimed && a.puts == b.puts && a.claimWords == b.claimWords

def sameCta (a b : CtaTrace) : Bool :=
  a.pid == b.pid && a.rank == b.rank && a.roles.size == b.roles.size &&
  (a.roles.zip b.roles).all fun (x, y) => sameTrace x y

def sameError (x y : EvalError) : Bool :=
  x.msg == y.msg && x.loc == y.loc && x.context == y.context && x.kind == y.kind &&
  x.stop == y.stop && x.why == y.why && x.blocked == y.blocked &&
  (x.certainStop.map fun (e, c) => (e.loc, c)) == (y.certainStop.map fun (e, c) => (e.loc, c))

/-- Spec `s`'s result on `r` as the report computed it before the shared analyses: every
analysis from scratch, the verdict by `decide (s.Holds r)`. -/
def resultRef (s : SpecId) (r : Run) : SpecResult :=
  let Ls := r.ledgers
  let un := undecided r
  let p0 (holds : Bool) (own nts : Array Issue) (undec : Array Issue := #[]) : SpecResult :=
    { spec := s, holds := holds, issues := un ++ undec ++ own, notes := nts, certain := !own.isEmpty }
  match s with
  | .bounds =>
    let own := Bounds.issuesRef r.certainPart
    { spec := s, holds := r.complete && decide (Bounds.Holds r),
      issues := (if r.assumeStopped || r.hangs then un else #[]) ++ Bounds.undecidedRef r.certainPart ++ own,
      notes := Bounds.notesRef r, certain := !own.isEmpty }
  | .tripCount =>
    let o := Counters.analyze r Ls
    p0 (r.complete && decide (TripCount.HoldsWith Ls) && o.ok) (TripCount.issues r.host Ls ++ o.fails)
      (TripCount.notes r.host Ls ++ o.notes) (unconverged r.host Ls ++ TripCount.undecided r.host Ls ++ o.undec)
  | .coverage =>
    let unknown := Coverage.unknownUndecided r
    p0 (r.complete && decide (Coverage.Holds r)) (Coverage.issues r.certainPart) (Coverage.notes r)
      (if r.elided then #[] else unknown)
  | .barrier => p0 (r.complete && decide (Barrier.HoldsWith Ls)) (Barrier.issues r.host Ls)
      (Barrier.notes r.host Ls ++ Barrier.placedNotes r) (unconverged r.host Ls ++ Barrier.undecided r.host Ls)
  | .maskElision =>
    let c := r.certainPart
    p0 (r.complete && decide (MaskElision.Holds r))
      (if c.elided then Bounds.eventsIssuesRef c ++ Coverage.okIssues c else #[])
      (if r.elided then Bounds.eventsNotesRef r ++ Coverage.okNotes r else #[])
      (if r.elided then c.collectRef (Bounds.eventUndecided c.host) ++ Coverage.unknownUndecided r else #[])
  | .namedBarriers =>
    let o := NamedBarriers.analyze r
    { spec := s, holds := r.complete && decide (NamedBarriers.Holds r), issues := un ++ o.certain ++ o.undecided,
      notes := #[], certain := !o.certain.isEmpty }
  | .tmemReuse =>
    let o := TmemReuse.analyze r r.ledgersP1
    { spec := s, holds := r.complete && decide (TmemReuse.Holds r), issues := o.issues, notes := o.notes,
      certain := o.certain }
  | .storeReuse =>
    let o := StoreReuse.analyze r r.ledgersP1
    { spec := s, holds := r.complete && decide (StoreReuse.Holds r), issues := o.issues, notes := o.notes,
      certain := o.certain }
  | .proxyFence =>
    let o := ProxyFence.analyze r r.ledgersP1
    { spec := s, holds := r.complete && decide (ProxyFence.Holds r), issues := o.issues, notes := o.notes,
      certain := o.certain }
  | .gwait =>
    let o := Global.analyze r Ls
    { spec := s, holds := r.complete && decide (s.Holds r), issues := o.issues, notes := #[],
      certain := o.certain }
  | .reduceOrder =>
    p0 (r.complete && decide (Determinism.Holds r)) (Determinism.issuesOf r.host (Determinism.cells r.certainPart))
      #[] (Determinism.undecidedOf r.host (Determinism.cells r))
  | .schedInvariant =>
    let ref := Determinism.refRun r
    let (own, undec, nts) := Determinism.schedLines r ref
    p0 (r.complete && decide (Determinism.SchedHolds r)) own nts undec
  | .nondetStore => p0 (r.complete && decide (Determinism.NondetHolds r))
      (Determinism.nondetLines r.certainPart true) #[] (Determinism.nondetLines r false)

def sameResult (a b : SpecResult) : Bool :=
  a.holds == b.holds && a.certain == b.certain &&
  a.issues.map (·.render) == b.issues.map (·.render) && a.notes.map (·.render) == b.notes.map (·.render)

open TmemReuse in
/-- `TmemReuse.pairs` as it was before its window search: every pair (i, j), i < j, of the
accesses of a column group tried, tested in the group of its first conflict and classified as
`TmemReuse.pairs`' docstring states. -/
def tmemPairsRef (C : P1Cta) (cols : Nat) : Array (Nat × Nat × PairKind) := Id.run do
  let nb := max 1 ((cols + 31) / 32)
  let mut buckets : Array (Array Nat) := Array.replicate nb #[]
  for (a, i) in C.accesses.zipIdx do
    let mut gs : Array Nat := #[]
    for x in a.rects do
      for g in [group nb x.c0 : group nb (x.c1 - 1) + 1] do
        if !gs.contains g then gs := gs.push g
    for g in gs do
      buckets := buckets.modify g (·.push i)
  let mut out := #[]
  for g in [0:nb] do
    let bs := buckets[g]!
    for u in [0:bs.size] do
      for v in [u + 1:bs.size] do
        let i := bs[u]!
        let j := bs[v]!
        let a := C.accesses[i]!
        let b := C.accesses[j]!
        if !a.shareCta b then
          pure ()
        else if a.role != b.role then
          if firstConflict nb a b (fun _ _ => false) == some g then
            let ord (H : Array Hb) := completes a H[j]! || completes b H[i]!
            let blocked := a.pos > C.firstBlocked[a.role]! || b.pos > C.firstBlocked[b.role]!
            if !ord C.sound then
              let ordAny := completesAny a C.lock.get[j]! || completesAny b C.lock.get[i]!
              out := out.push (i, j, if ord C.lock.get then .lockOnly else if blocked then .blocked
                else if a.maybe || b.maybe || ordAny then .maybe else .fail)
        else
          -- one role: a is issued first (i < j, and `C.accesses` is role-major with positions
          -- strictly increasing within a role), so the old search's swap of a and b is gone
          if a.warp != b.warp && !a.async && !b.async then
            if firstConflict nb a b (fun _ _ => false) == some g
                && !(a.done < b.pos && syncBetween C a.role a.done b.pos) then
              out := out.push (i, j, .crossWarp)
          else if a.async || b.async then
            if firstConflict nb a b (pipelined a · b ·) == some g && !completes a C.sound[j]! then
              out := out.push (i, j, .sameRole)
  return out

/-- `StoreReuse.pairs` by its definition: every (store, write) pair with
`conflicts s x && !ordered C C.sound s x`, by store then write, with its `pairKind`. -/
def storePairsRef (C : StoreReuse.Ctx) : Array (Nat × Nat × StoreReuse.PairKind) := Id.run do
  let mut out := #[]
  for (s, i) in C.stores.zipIdx do
    for (x, j) in C.writes.zipIdx do
      if StoreReuse.conflicts s x && !StoreReuse.ordered C C.sound s x then
        out := out.push (i, j, StoreReuse.pairKind C s x)
  return out

/-- `ProxyFence.pairs` by its definition: every (generic access, async access) pair with
`conflicts g a` and a `classify` kind, by async access then generic access. -/
def proxyPairsRef (C : ProxyFence.Ctx) : Array (Nat × Nat × ProxyFence.PairKind) := Id.run do
  let mut out := #[]
  for (a, i) in C.asys.zipIdx do
    let load := ProxyFence.landingLoadOf C a
    for (g, j) in C.gens.zipIdx do
      if ProxyFence.conflicts g a then
        if let some k := ProxyFence.classify C g a load then
          out := out.push (j, i, k)
  return out

/-- Pairs `ps` against the reference search's `ref`: their sizes and their first difference
(index, (i, j) on each side, `another kind` if only the kinds differ). -/
def pairsDiff {κ : Type} [BEq κ] (ps ref : Array (Nat × Nat × κ)) : String :=
  let k := ((List.range (max ps.size ref.size)).find? fun k => ps[k]? != ref[k]?).getD 0
  let ij (x : Option (Nat × Nat × κ)) := x.map fun (i, j, _) => (i, j)
  let at_ (x : Option (Nat × Nat × κ)) : String := ((ij x).map fun (i, j) => s!"({i}, {j})").getD "none"
  s!"{ps.size} pair(s), the reference search {ref.size}; at index {k} {at_ ps[k]?}, the reference {at_ ref[k]?}" ++
    (if ij ps[k]? == ij ref[k]? then " (another kind)" else "")

/-- 3.: the pairs of the P1 specs' searches in `sh` (those of the specs `ss`) against the
reference searches, in every cluster, each reference computed once; per search compared, its
name with the clusters and pairs, or the first cluster where they differ. -/
def pairSearches (r : Run) (sh : Shared) (ss : List SpecId) : Except String (Array String) := do
  let mut out := #[]
  if ss.contains .tmemReuse then
    -- the decision and the report read the aggregates (`pairAgg`); `pairs` makes the list
    let cps := sh.tmem.get
    let mut n := 0
    for (C, agg) in cps do
      let ps := TmemReuse.pairs C (TmemReuse.cols r)
      let ref := tmemPairsRef C (TmemReuse.cols r)
      if ps.toArray != ref then
        throw s!"TmemReuse.pairs in cluster {pidStr C.pid}: {pairsDiff ps.toArray ref}"
      if TmemReuse.PairAgg.ofPairs C ps != agg then
        throw s!"TmemReuse.pairAgg in cluster {pidStr C.pid}: not the aggregate of TmemReuse.pairs ({ps.size} pair(s), the aggregate counts {agg.counts.foldl (· + ·) 0})"
      n := n + ps.size
    out := out.push s!"TmemReuse.pairs ({cps.size} cluster(s), {n} pair(s))"
  if ss.contains .storeReuse then
    -- the decision and the report read each cluster's summary (`withPairs`), from `pairs`
    let Cs := StoreReuse.ctxs r r.ledgersP1
    let mut n := 0
    for C in Cs do
      let ps := StoreReuse.pairs C
      let ref := storePairsRef C
      if ps != ref then
        throw s!"StoreReuse.pairs in cluster {pidStr C.pid}: {pairsDiff ps ref}"
      n := n + ps.size
    out := out.push s!"StoreReuse.pairs ({Cs.size} cluster(s), {n} pair(s))"
  if ss.contains .proxyFence then
    -- each landing's showing waits (`withShown`) as with one `returnCutsLeast` per wait
    let Cs := ProxyFence.ctxs r r.ledgersP1
    let fast := Cs.map (·.asys.map (·.shown))
    let reference := (ProxyFence.ctxs r r.ledgersP1 (ref := true)).map (·.asys.map (·.shown))
    if fast != reference then
      throw "ProxyFence.withShown: the waits that show a landing complete differ from the reference's"
    -- the decision and the report read the aggregates (`pairAgg`); `pairs` makes the list
    let mut n := 0
    for C in Cs do
      let ps := ProxyFence.pairs C
      let ref := proxyPairsRef C
      if ps != ref then
        throw s!"ProxyFence.pairs in cluster {pidStr C.pid}: {pairsDiff ps ref}"
      let agg := ProxyFence.pairAgg C
      if ProxyFence.PairAgg.ofPairs C ps != agg then
        throw s!"ProxyFence.pairAgg in cluster {pidStr C.pid}: not the aggregate of ProxyFence.pairs ({ps.size} pair(s), the aggregate counts {agg.total})"
      n := n + ps.size
    out := out.push s!"ProxyFence.pairs ({Cs.size} cluster(s), {n} pair(s))"
  return out

/-- 4.: every complete cluster's barrier ledger, P0's and the P1 specs' (`precise`), against the
ledger of the reference helpers (`ledger` with `ref`: `mayBeforeReturnRef`, `completedIn`,
`arrivalsMayPrecede` with its reference arrivals); the number of clusters compared, or the first
that differs. -/
def sameLedgers (r : Run) : Except String Nat := do
  let cs := r.clusters
  -- per entry of a slot's `roles`, the candidate phase of each landing (`roundPuts`)
  let perLanding (segs : Array (Array (Array (Int × Nat)))) : Array (Array Int) :=
    segs.map (·.flatMap (·.flatMap fun (g, u) => Array.replicate u g))
  for c in cs do
    for precise in [false, true] do
      let what := s!"{if precise then "P1" else "P0"} barrier ledger of cluster {pidStr c.cid}"
      let fast := ledger r.host c precise
      let reference := ledger r.host c precise (ref := true)
      if fast.map (fun l => { l with roles := l.roles.map (·.expandTx) }) != reference then
        throw s!"{what} differs from the reference helpers'"
      -- the candidate phases of the slots not decided, landing by landing (landing runs split)
      for (a, b) in fast.zip reference do
        if a.txUndecided && perLanding a.roundPuts != perLanding b.roundPuts then
          throw s!"{what}: the candidate phases of slot {a.slot.bar}[{a.slot.idx}] differ from the reference helpers'"
  return cs.size

/-- 5.: every complete cluster's closures of the P1 specs of `ss`, sound and lock (P1-1:
`TmemReuse.build`'s; P1-2 and P1-3: `StoreReuse.Core.build`'s, through `StoreReuse.ctxs` and
`ProxyFence.ctxs`, which ask for the closures of different roles), against those of the
reference (`ref`: `closuresWith`); the number of (spec, cluster) pairs compared, or the first
that differs. -/
def sameClosures (r : Run) (ss : List SpecId) : Except String Nat := do
  let Ls := r.ledgersP1
  let same (a b : Array (Array StoreReuse.Hb)) : Bool :=
    a.size == b.size && (a.zip b).all fun (x, y) => x.size == y.size && (x.zip y).all fun (u, v) => u.same v
  let mut n := 0
  if ss.contains .tmemReuse then
    for (C, D) in (TmemReuse.p1Ctas r Ls).zip (TmemReuse.p1Ctas r Ls (ref := true)) do
      if C.sound != D.sound || C.lock.get != D.lock.get then
        throw s!"TmemReuse closures of cluster {pidStr C.pid} differ from the reference's"
      n := n + 1
  if ss.contains .storeReuse then
    for (C, D) in (StoreReuse.ctxs r Ls).zip (StoreReuse.ctxs r Ls (ref := true)) do
      if !same C.sound D.sound || !same C.lock.get D.lock.get then
        throw s!"StoreReuse closures of cluster {pidStr C.pid} differ from the reference's"
      n := n + 1
  if ss.contains .proxyFence then
    for (C, D) in (ProxyFence.ctxs r Ls).zip (ProxyFence.ctxs r Ls (ref := true)) do
      if !same C.sound D.sound || !same C.lock.get D.lock.get then
        throw s!"ProxyFence closures of cluster {pidStr C.pid} differ from the reference's"
      n := n + 1
  return n

/-- 6.: the first open handoff read the ledgers do not show, against the reference; the number
of open reads, or the difference. -/
def sameHandoffs (r : Run) : Except String Nat := do
  if r.opens.isEmpty then return 0
  let Ls := r.ledgers
  let same : Option EvalError → Option EvalError → Bool
    | none, none => true
    | some e, some e' => e.msg == e'.msg && e.loc == e'.loc && e.context == e'.context
    | _, _ => false
  unless same (Handoff.problem r Ls) (Handoff.problemRef r Ls) do
    throw "the open handoff reads the barrier ledgers show differ from the reference's"
  return r.opens.size

/-- 7.: P0-6's findings against the pairing with the reference scans; the number of CTAs, or
the difference. -/
def sameNamedBarriers (r : Run) (ss : List SpecId) : Except String Nat := do
  if !ss.contains .namedBarriers then return 0
  let a := NamedBarriers.analyze r
  let b := NamedBarriers.analyze r (ref := true)
  unless a.certain.map (·.render) == b.certain.map (·.render) &&
      a.undecided.map (·.render) == b.undecided.map (·.render) && a.held == b.held do
    throw "the P0-6 findings differ from the reference pairing's (NamedBarriers.pairRef)"
  return r.ctas.size

def run (k : Kernel) (i : Input) (ss : List SpecId := SpecId.all) : IO Unit := do
  let say (s : String) : IO Unit := IO.println s!"SELFCHECK {i.name} {s}"
  match eval k i, evalRef k i with
  | .error e, .error e' =>
    if sameError e e' then say s!"OK (evaluation error: {e.msg.take 80})"
    else say s!"DIFF evaluation errors: {e.msg.take 80} / {e'.msg.take 80}"
  | .ok _, .error e' => say s!"DIFF only the reference evaluation fails: {e'.msg.take 80}"
  | .error e, .ok _ => say s!"DIFF only the evaluation fails: {e.msg.take 80}"
  | .ok r, .ok r' =>
    if r.ctas.size != r'.ctas.size then
      say s!"DIFF {r.ctas.size} CTAs, {r'.ctas.size} in the reference evaluation"
      return
    for (c, c') in r.ctas.zip r'.ctas do
      if !sameCta c c' then
        say s!"DIFF CTA {pidStr c.pid}"
        return
    if !(samePuts r.host.puts r'.host.puts && sameOrder r.host.claimOrder r'.host.claimOrder) then
      say "DIFF the stores or claimers of the last pass"
      return
    let sh := Shared.of r
    let mut lines := 0
    for s in ss do
      let a := s.resultWith r sh
      if !sameResult a (resultRef s r) then
        say s!"DIFF {s.label} result from the shared analyses"
        return
      lines := lines + a.issues.size + a.notes.size
    -- P0-1's decision in chunks (`Bounds.eventsOkChunks`), which `chunksFor` takes only for a
    -- trace larger than any fixture's, cut in 2 and 3 chunks against the plain loop
    if ss.contains .bounds then
      for c in r.ctas do
        for t in c.roles do
          let seq := t.events.all (Bounds.eventOkB r.host)
          if Bounds.eventsOkChunks r.host t.events 2 != seq || Bounds.eventsOkChunks r.host t.events 3 != seq then
            say s!"DIFF P0-1's chunked decision in CTA {pidStr c.pid} role {t.role}"
            return
    match pairSearches r sh ss with
    | .error e => say s!"DIFF {e}"
    | .ok xs =>
      match sameLedgers r, sameClosures r ss, sameHandoffs r, sameNamedBarriers r ss with
      | .error e, _, _, _ | _, .error e, _, _ | _, _, .error e, _ | _, _, _, .error e => say s!"DIFF {e}"
      | .ok n, .ok m, .ok _, .ok c =>
        let same := if xs.isEmpty then "" else s!"; same pairs as the reference searches: {", ".intercalate xs.toList}"
        let p1 := ss.any fun s => s matches .tmemReuse | .storeReuse | .proxyFence
        let closures := if p1 then s!"; same closures as the reference in {m} cluster(s)" else ""
        let named := if ss.contains .namedBarriers then s!"; same P0-6 pairing as the reference in {c} CTA(s)" else ""
        say s!"OK ({r.ctas.size} CTAs, {r.events} events, {lines} report lines{same}; same barrier ledgers as the reference helpers in {n} cluster(s){closures}{named})"

end KV.SelfCheck
