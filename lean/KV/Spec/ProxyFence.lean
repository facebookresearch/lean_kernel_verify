/-
Copyright (c) Meta Platforms, Inc. and affiliates.

This source code is licensed under the MIT license found in the
LICENSE file in the root directory of this source tree.
-/

/-
P1-3: async-proxy shared-memory accesses ordered (references/specs.md, "P1-3"), decided on a P1
KIR whose `p1` names it, per cluster (a CTA without clusters) whose role traces are all complete.

Model (PTX ISA, "Memory Consistency Model", "Proxies" and "Proxy-preserved base causality
order"; "cp.async.bulk"; "fence.proxy"). Memory accesses through different proxies to the same
location need a cross-proxy fence to be ordered: the async proxy's (bulk asynchronous copies,
TMA, `clusterlaunchcontrol.try_cancel`'s response write) are ordered with a generic-proxy access
of the same shared memory only through `fence.proxy.async` on a path between them. A generic
access G (`smem_read`; an `smem_write` that is not an async-proxy write: `st.shared`,
`stmatrix`, a shared atomic, also the generic-proxy landings of `cp.async`, `st.async` and
`red.async`) and a later async-proxy access A of overlapping bytes of the same CTA's shared
memory, at least one a write, conflict (A: an async-proxy landing, KIR `smem_write` with
`proxy` "async"; or a bulk store's source read, `bulk_store`). The pair is ordered if:

- A's landing completed before G (the reverse direction, which needs no fence: the completion
  of a bulk copy observed through its mbarrier is followed by an implicit generic-async proxy
  fence): P1-2's landing test toward G's point (`landedAt`: the bytes of A's mbarrier slot
  show A's load complete before a wait that surely returned before G, every such wait tried),
  with the events that surely follow that wait's return computed from below
  (`returnCutsLeast`), or that wait's phase bound reaching the phase A's landing is put in on
  a slot whose lander attribution is proven (`Core.landedByPhase`: a lander's landing lands in
  its phase, which completed before the wait returned), or
- G happens before A is issued (`genBefore`) with a proxy fence F such that G happens before F
  and F before A (`fenced`), F ordering the shared memory of G's CTA (`.shared::cta` in that
  CTA; `.shared::cluster` or no state space anywhere in the cluster). F is a fence of every
  thread of its role or of one thread (`Fence.who`), and is found in three places: in G's
  threads after G (reader side: the fix that puts `fence.proxy.async` before the release
  arrive), its every thread passing F before A is issued (or F and A in one thread, or a warp
  sync of the warp between them); in A's issuing thread before A (issuer side: the fence after
  the wait, before the copy), G happening before F in that thread; or in any role, G happening
  before F in every thread of F's role and F happening before A (every thread's F before A, or
  for a fence of every thread of its role, some thread's).

A bulk store whose source G writes is P1-3's only when G surely happens before the store is
issued (then the pair needs the fence); an unordered pair, or the store's read before G, is
P1-2's (the store's completion through `cp.async.bulk.wait_group.read`), so no pair is
reported twice.

Happens-before is P1-2's (StoreReuse.lean, module doc; `Core`): per role the trace prefix some
thread surely passed (`done`) and the one every thread surely passed (`all`), from the P1
ledger's waits, the exact named barriers and the warp syncs; an mbarrier arrival raises its
role's `all` only if every thread of the role issues the arrive event that holds it, which
both take from the KIR's `every` on the arrive (KIR changes 24 and 39: every thread of the role
passed the role's events before it, as when every thread issues it, TLX's `alloc_warp_barrier`
releases, or one lane of each warp issues it right after a warp sync, TLX's per-warp arrive) as
well as from P1-2's role-wide rule (`StoreReuse.everyAt`). Within a
role: G's thread's program order orders G before a later point of that thread (a
warp-synchronizing write of a warp: before a later point of a lane of that warp, P1-2's trust
item on `.sync`), and a warp sync orders the accesses of a warp's lanes before the warp's later
points. An `smem_read` without `warp` is some threads' of its role: only an order of every
thread of the role (`all`) orders it with a point, and only a fence of every thread of its role
is in each of its threads. A generic write that lands later (`async` without `proxy`) is never
shown performed before a point.

Lock reading (FAIL vs undecided), as P1-2's: waits at `lockPhase`, every credited arrival taken
as every thread's of its role, bytes carry order.

Cost. A cluster of a large kernel has hundreds of millions of conflicting pairs (every landing
against the generic accesses of a window that grows with the trace), so the decision and the
report never list them: the search tallies them per (kind, generic access line, async access
line) with the first pair and the number of the others (`pairAgg`; `pairs` lists them for the
self-check), classifies each class of plain access once per async access (`breakpoints`), and
each cluster's view is let go of once the cluster's decision and part of the report are taken
from it (`summarize`, `withPairs`).

Decision. P1-3 holds iff every conflicting pair is ordered in the sound reading. FAIL:
F1 (unfenced) G happens before A is issued (in the sound reading, or for a landing at least in
the lock reading, A's landing not preceding G even there) and no proxy fence lies on a path
between them even in the lock reading; F2 (race) a landing whose load the KIR names (a slot and
its transaction event, `landingLoadOf`) and G unordered both ways even in the lock reading.
Undecided: U1 a pair ordered only in the lock reading; U2 a pair that would be
ordered if G were executed by A's issuing thread (an elected lane and a fixed lane of one warp,
or another lane, which a warp-synchronizing instruction the KIR does not keep, such as
`shfl.sync`, may order as a warp sync does); U3 a landing issued before G (sound or lock
reading) that is not shown complete before it (its mbarrier's bytes do not show it, or it names
no slot), a landing whose load the KIR does not name and G unordered both ways (its completion
is not modeled, so the bytes that order a landing before a wait's return cannot show its
order: no race is certain), or a generic write that lands later issued before A; U4 a pair unordered even in the
lock reading whose G or A follows a wait the P1 ledger finds blocked (`firstBlocked`); U5 an
async-proxy access whose bytes meet on the input a run of its KIR `misses` (a landing's, change
21, or a store's, change 19: shared bytes accessed outside the P1-3 events, such as an mbarrier
object, that the frontend could not keep off an access without static bounds), whose order with
it is not modeled; an F pair in a cluster with a named barrier used with two counts that is not
chunk-exact or whose ledger does not converge; a stopped role trace. Notes: N1 waits the P1
ledger finds blocked.
-/
import KV.Spec.StoreReuse

namespace KV.ProxyFence

open TmemReuse (locAt ctxName groupPairs twoCounts failsUndecided blockedNote withUndecided)
open StoreReuse (Hb Core everyThread everyAt anyEveryOf kindName whoName overlaps)

/-- A generic-proxy access of shared memory: an `smem_read`, or an `smem_write` that is not an
async-proxy write. -/
structure Gen where
  role : Nat
  pos : Nat
  /-- The executing thread (with `sync`: every lane of its warp); `none`: some threads of the
  role (an `smem_read` without `warp`). -/
  who : Option Who
  /-- Every lane of `who.warp` in one warp-synchronizing instruction. -/
  sync : Bool
  write : Bool
  /-- A write that lands later (a `cp.async`, `st.async` or `red.async` issued at `pos`). -/
  timed : Bool
  /-- Rank of the CTA whose shared memory it accesses. -/
  cta : Nat
  sym : String
  ranges : Array (Int × Int)
  loc : Loc
  deriving Inhabited

/-- An async-proxy access of shared memory: a landing (an `smem_write` with `aproxy`) or a bulk
store's source read. -/
structure Asy where
  role : Nat
  pos : Nat
  /-- The issuing thread. -/
  who : Who
  /-- A landing: an async-proxy write issued at `pos` that lands later; else a store's read. -/
  landing : Bool
  /-- The store's kind (a source read). -/
  kind : BulkKind
  /-- Rank of the CTA whose shared memory it accesses. -/
  cta : Nat
  sym : String
  ranges : Array (Int × Int)
  /-- A landing's mbarrier slot (`smem_write`'s `slot`, or a landing's in another CTA, `dslot`). -/
  slot : Option Slot
  /-- `slot` is a landing's in another CTA (`dslot`: a multicast load's, or a shared::cluster
  bulk copy's, whose load is its `landTx` there): the other destinations' landings and the
  load's other transaction events may lie between the landing and its load. -/
  multicast : Bool
  /-- The runs of the KIR's `misses` (a landing's, change 24; a store's, change 19) that its
  bytes meet on this input (U5). -/
  meets : List ByteRun := []
  /-- A landing's waits that show it complete: per role, its first wait on the landing's slot
  that does (`shownBy`, filled in by `withShown`; `landedAt`). -/
  shown : Array (Nat × Nat) := #[]
  loc : Loc
  deriving Inhabited

/-- A proxy fence of every thread of its role (`who = none`) or of one thread. -/
structure Fence where
  role : Nat
  pos : Nat
  who : Option Who
  /-- It also orders the cluster's other CTAs' shared memory. -/
  cluster : Bool
  loc : Loc
  deriving Inhabited

/-- The generic and async-proxy accesses and the proxy fences of a cluster's roles; role `g`
runs in the CTA of rank `g / nr`. -/
def accessesOf (croles : Array RoleTrace) (nr : Nat) : Array Gen × Array Asy × Array Fence := Id.run do
  let mut gens : Array Gen := #[]
  let mut asys : Array Asy := #[]
  let mut fences : Array Fence := #[]
  for rt in croles do
    let r := rt.role
    -- (with its index alongside: `zipIdx` would copy the trace into pairs)
    for e in rt.events, pos in [0:rt.events.size] do
      match e.ev with
      | .smemRead who cta sym ranges =>
        gens := gens.push { role := r, pos, who, sync := false, write := false, timed := false, cta, sym, ranges,
                            loc := e.loc }
      | .smemWrite who sync async cta sym ranges slot aproxy dslot misses =>
        if aproxy then
          let meets := misses.filter fun m => ranges.any fun (lo, hi) => max lo m.lo < min hi m.hi
          asys := asys.push { role := r, pos, who, landing := true, kind := .bulk, cta, sym, ranges,
                              slot := slot <|> dslot, multicast := slot.isNone && dslot.isSome, meets,
                              loc := e.loc }
        else
          gens := gens.push { role := r, pos, who := some who, sync, write := true, timed := async, cta, sym, ranges,
                              loc := e.loc }
      | .bulkStore kind who sym lo hi _ misses =>
        asys := asys.push { role := r, pos, who, landing := false, kind, cta := r / nr, sym, ranges := #[(lo, hi)],
                            slot := none, multicast := false, meets := StoreReuse.metRuns lo hi misses,
                            loc := e.loc }
      | .proxyFence who cluster => fences := fences.push { role := r, pos, who, cluster, loc := e.loc }
      | _ => pure ()
  return (gens, asys, fences)

structure Ctx extends Core where
  gens : Array Gen
  asys : Array Asy
  fences : Array Fence
  /-- Per role, the indices of its fences in `fences`, in program order. -/
  byRole : Array (Array Nat)
  /-- Per role, its warps. -/
  warps : Array Nat
  /-- Roles per CTA. -/
  nr : Nat
  /-- Per role, in program order, its mbarrier waits with their sound phase bounds and its
  bar.syncs of exact named barriers with their phases (position, named?, ledger or named slot,
  bound; `returnCutsLeast`). -/
  mwaits : Array (Array (Nat × Bool × Nat × Int))
  deriving Inhabited

/-- The P1-3 view of cluster `cl` with its P1 ledger `L` (`kroles`: the kernel's roles): the
closures are computed for the roles with an access or a fence, only if the cluster has both a
generic and an async-proxy access; `ref`: the closures by the reference (`StoreReuse.closures`). -/
def build (cl : ClusterTrace) (L : Array SlotLedger) (kroles : Array Role) (ctaThreads : Option Nat)
    (ref : Bool := false) : Ctx :=
  let nr := max 1 kroles.size
  let croles := cl.roles nr
  let n := croles.size
  let every := (Array.range n).map fun g => (kroles[g % nr]?.map everyThread).getD false
  let anyEvery := anyEveryOf croles every
  let (gens, asys, fences) := accessesOf croles nr
  let both := !gens.isEmpty && !asys.isEmpty
  -- the roles with an access or a fence, in one pass over each array
  let wanted : Array Bool := if !both then Array.replicate n false else Id.run do
    let mut out := Array.replicate n false
    for g in gens do out := out.set! g.role true
    for a in asys do out := out.set! a.role true
    for f in fences do out := out.set! f.role true
    return out
  -- the arrivals that may precede a return also where a role whose arrives are every thread's
  -- arrives alone (`saturate`)
  let core := Core.build cl croles L kroles ctaThreads (everyAt croles every)
    (fun l => l.roles.any fun rs => !rs.arrivals.isEmpty && anyEvery[rs.role]!) wanted ref
  let byRole := (Array.range n).map fun r => (fences.zipIdx.filter (·.1.role == r)).map (·.2)
  let warps := (Array.range n).map fun g => (kroles[g % nr]?.map (·.warps)).getD 0
  let mwaits := core.waits.map (·.filterMap fun (p, named, s, k, _) =>
    if !named then some (p, false, s, k)
    else if s < core.named.size && core.exact[s]! then some (p, true, s, k) else none)
  { core with gens, asys, fences, byRole, warps, nr, mwaits }

/-! ## Order -/

/-- Every thread executing `g` lies in warp `w` of its role. -/
def Gen.inWarp (C : Ctx) (g : Gen) (w : Int) : Bool :=
  match g.who with
  | some a => a.warp == w
  | none => C.warps[g.role]! == 1

/-- `g` is executed by thread `w` alone. -/
def Gen.isThread (g : Gen) (w : Who) : Bool := !g.sync && g.who == some w

/-- `g` is issued before the point at position `q` of role `r` in thread `w` (`none`: in every
thread of `r`) under the closures `H`: every thread of `g`'s role passed it before the point,
or within the role `w`'s program order (`g` `w`'s own, or a warp-synchronizing write of `w`'s
warp) or a warp sync of `w`'s warp between them (`g` in that warp). -/
def genIssuedBefore (C : Ctx) (H : Array (Array Hb)) (g : Gen) (r q : Nat) (w : Option Who) : Bool :=
  (C.before H r q).all[g.role]! > g.pos ||
    (g.role == r && g.pos < q && match w with
      | some b => g.isThread b || (g.sync && g.who.any (·.warp == b.warp)) ||
          (g.inWarp C b.warp && C.warpSyncBetween r g.pos q)
      | none => false)

/-- `g` is performed before that point: issued before it, and not a write that lands later. -/
def genBefore (C : Ctx) (H : Array (Array Hb)) (g : Gen) (r q : Nat) (w : Option Who) : Bool :=
  !g.timed && genIssuedBefore C H g r q w

/-- `a` is issued before `g` in some thread executing `g` (U3 vs F2: a maybe-order counts):
every thread of `a`'s role passed it before `g`, or `g` follows it in `a`'s role and may be
executed in `a`'s warp (some threads of the role: maybe `a`'s). -/
def asyIssuedBefore (C : Ctx) (H : Array (Array Hb)) (a : Asy) (g : Gen) : Bool :=
  (C.before H g.role g.pos).all[a.role]! > a.pos ||
    (a.role == g.role && a.pos < g.pos && (g.who.isNone || g.inWarp C a.who.warp))

/-- `f` orders the shared memory of the CTA of rank `cta`. -/
def Fence.covers (C : Ctx) (f : Fence) (cta : Nat) : Bool := f.cluster || f.role / C.nr == cta

/-- `f` is executed by thread `w`. -/
def Fence.runsIn (f : Fence) (w : Who) : Bool := f.who.isNone || f.who == some w

/-- Some proxy fence that orders `g`'s shared memory lies on a happens-before path from `g` to
the issue of `a` under the closures `H` (module doc): the first fence of `g`'s threads after `g`
(reader side), the last of `a`'s thread before `a` (issuer side), or per role the last fence
before what surely happened before `a` (any role). Each is the best of its place: the closure
before a point grows with the point, and so does the prefix of warp syncs before it. -/
def fenced (C : Ctx) (H : Array (Array Hb)) (g : Gen) (a : Asy) : Bool := Id.run do
  let ba := C.before H a.role a.pos
  -- reader side: the first fence of g's role after g that every thread executing g executes
  let fs := C.byRole[g.role]!
  let single := !g.sync && g.who.isSome
  for k in [searchFirst fs (fun k => C.fences[k]!.pos > g.pos):fs.size] do
    let f := C.fences[fs[k]!]!
    if !f.covers C g.cta || !(f.who.isNone || (single && f.who == g.who)) then continue
    if ba.all[g.role]! > f.pos then return true
    if a.role == g.role && f.pos < a.pos then
      if single && g.who == some a.who then return true
      if g.inWarp C a.who.warp && C.warpSyncBetween a.role f.pos a.pos then return true
    break
  -- issuer side: the last fence of a's thread before a
  let fa := C.byRole[a.role]!
  let mut k := searchFirst fa (fun k => C.fences[k]!.pos ≥ a.pos)
  while k > 0 do
    k := k - 1
    let f := C.fences[fa[k]!]!
    if !f.covers C g.cta || !f.runsIn a.who then continue
    if genBefore C H g a.role f.pos (some a.who) then return true
    break
  -- any role: g before every thread's fence, a fence before a
  for rf in [0:C.byRole.size] do
    let fr := C.byRole[rf]!
    if fr.isEmpty then continue
    -- the last fence of every thread of rf before `done`, and the last fence before `all`
    let mut k1 := searchFirst fr (fun k => C.fences[k]!.pos ≥ ba.done[rf]!)
    while k1 > 0 do
      k1 := k1 - 1
      let f := C.fences[fr[k1]!]!
      if f.who.isSome || !f.covers C g.cta then continue
      if genBefore C H g rf f.pos none then return true
      break
    let mut k2 := searchFirst fr (fun k => C.fences[k]!.pos ≥ ba.all[rf]!)
    while k2 > 0 do
      k2 := k2 - 1
      let f := C.fences[fr[k2]!]!
      if !f.covers C g.cta then continue
      if genBefore C H g rf f.pos none then return true
      break
  return false

/-- Per role, the first trace position from which every event surely follows the return of the
wait at position `pos` of `role` (as `returnCuts`), computed from below: each other role's cut
starts at its first wait (`mw`: per role its mbarrier waits and its bar.syncs of exact named
barriers in program order, with their phase bounds) and moves to its next wait while that wait
can return before the cuts: an mbarrier wait while the arrivals on its slot before the cuts can
complete its phase bound and (with the slots' `TxIndex` `ix`) the bytes of the loads and
landings before the cuts can fill the expect_tx bytes that phase needs (Ledger.lean module doc,
"Bytes carry order": a role whose waits its own arrivals pass, a CTA re-arming its slot for a
peer's multicast, runs no further than the landings it waits for); the k-th bar.sync of an exact
named barrier
(`NamedSlot.exact`, whose phase k completes only with the k-th bar.sync of every
participant) while every participant reaches its own k-th bar.sync by its cut (at it or
before: a role blocked at a bar.sync arrived there). It stops when every cut is at a wait that
cannot return so (or at its role's end). Sound by induction over time: were the first of those
waits to return before the given one to return, every role would still be at or before its cut,
so the wait's phase would lack arrivals or bytes (a load lands after the event that issues it),
or a participant of the named barrier would not have reached its bar.sync. A named barrier that is not exact never stops a cut: threads outside the
roles may take part. It is never above `returnCuts`' cuts (their greatest fixpoint), and lower
where roles wait on each other in a cycle (a producer whose release needs two CTAs' consumers,
each waiting for the producer's next tile) or through a named barrier (a consumer of 1 warp that
releases a slot for itself and the 3 warps of another role after their common bar.sync: the
other role's read of the next phase cannot be overtaken). Each round but the last moves some
cut by one wait, so `waits + 1` rounds reach it. -/
def returnCutsLeast (L : Array SlotLedger) (named : Array TmemReuse.NamedSlot) (mw : Array (Array (Nat × Bool × Nat × Int)))
    (sizes : Array Nat) (role pos : Nat) (ix : Array TxIndex := #[]) : Array Nat := Id.run do
  let n := sizes.size
  let cutsOf (at_ : Array Nat) : Array Nat := (Array.range n).map fun r =>
    if r == role then pos else match mw[r]![at_[r]!]? with
      | some (p, _, _, _) => p
      | none => sizes[r]!
  let mut at_ : Array Nat := Array.replicate n 0
  for _ in [0:mw.foldl (fun k ws => k + ws.size) 1] do
    let cuts := cutsOf at_
    let mut changed := false
    for r in [0:n] do
      if r == role then continue
      let mut i := at_[r]!
      while i < mw[r]!.size do
        let (_, isNamed, s, k) := mw[r]![i]!
        if isNamed then
          if !(named[s]!.roles.all fun nr => match nr.syncs[(k - 1).toNat]? with
              | some q => q ≤ cuts[nr.role]!
              | none => false) then break
        else if 0 < k && L[s]!.arrivedBefore cuts < k * L[s]!.count then break
        -- nor while the bytes landing on it before the cuts cannot fill those its phase needs
        else if 0 < k && L[s]!.expectBytes > 0 && s < ix.size
            && L[s]!.landedBefore ix[s]! cuts < L[s]!.bytesNeeded ix[s]! k then break
        i := i + 1
      if i != at_[r]! then
        at_ := at_.set! r i
        changed := true
    if !changed then break
  return cutsOf at_

/-- `returnCutsLeast L named mw sizes role p` for each position `p` of `ps` (positions of `role`'s
waits, ascending). Its rounds raise the other roles' cuts from the trace starts to the least
fixpoint, which grows with `p` (more of `role`'s events lie before its cut, the other roles pass
more waits), so the rounds for a position start from the fixpoint of the one before and reach
the same fixpoint (iterating the monotone rounds from below it), and each role passes each of its
waits once for all of `ps` instead of once per position. -/
def returnCutsLeastChain (L : Array SlotLedger) (named : Array TmemReuse.NamedSlot)
    (mw : Array (Array (Nat × Bool × Nat × Int))) (sizes : Array Nat) (role : Nat) (ps : Array Nat)
    (ix : Array TxIndex := #[]) (ai : ArrIx := default) : Array (Array Nat) := Id.run do
  -- (`ai`: `SlotLedger.arrivedBefore` by `ArrIx.slotBefore`)
  let n := sizes.size
  let mut at_ : Array Nat := Array.replicate n 0
  let mut out : Array (Array Nat) := Array.emptyWithCapacity ps.size
  for pos in ps do
    let cutsOf (at_ : Array Nat) : Array Nat := (Array.range n).map fun r =>
      if r == role then pos else match mw[r]![at_[r]!]? with
        | some (p, _, _, _) => p
        | none => sizes[r]!
    for _ in [0:mw.foldl (fun k ws => k + ws.size) 1] do
      let cuts := cutsOf at_
      let mut changed := false
      for r in [0:n] do
        if r == role then continue
        let mut i := at_[r]!
        while i < mw[r]!.size do
          let (_, isNamed, s, k) := mw[r]![i]!
          if isNamed then
            if !(named[s]!.roles.all fun nr => match nr.syncs[(k - 1).toNat]? with
                | some q => q ≤ cuts[nr.role]!
                | none => false) then break
          else if 0 < k && (if ai.slotBase.isEmpty then L[s]!.arrivedBefore cuts else ai.slotBefore s cuts)
              < k * L[s]!.count then break
          else if 0 < k && L[s]!.expectBytes > 0 && s < ix.size
              && L[s]!.landedBefore ix[s]! cuts < L[s]!.bytesNeeded ix[s]! k then break
          i := i + 1
        if i != at_[r]! then
          at_ := at_.set! r i
          changed := true
      if !changed then break
    out := out.push (cutsOf at_)
  return out

/-- P1-2's `Core.landingWait` with the cuts from below (`returnCutsLeast`, or `cuts` if given):
the wait at position `p` of role `r` on ledger slot `si`, with phase bound `k`, shows the loads
that may land before its return complete. -/
def landingWait (C : Ctx) (si r p : Nat) (k : Int) (cuts : Option (Array Nat) := none) : Array Nat × Bool :=
  let L := C.ledger[si]!
  let cuts := cuts.getD (returnCutsLeast C.ledger C.named C.mwaits C.sizes r p C.ix)
  (cuts, 0 < k && L.landedBefore C.ix[si]! cuts ≤ StoreReuse.bytesIn L C.ix[si]! k)

/-- `a`'s landing (load `load`) completed before `g` under `H`: some wait on its slot that surely
returned before `g` shows it complete (`landingWait`: its load before the return's cuts, and the
loads that may land before that return bring no more bytes than its phase bound surely needs).
Every such wait is tried, not only each role's last (P1-2's `landedAt`), so the test holds at
every later point of `g`'s role once it holds (`pairs`' landing cut, `landCut`). -/
def landedAt (C : Ctx) (H : Array (Array Hb)) (g : Gen) (a : Asy) (load : Option (Nat × Nat)) : Bool :=
  -- a wait shows the landing complete independently of `H`, and a role's later waits surely
  -- returned before `g` only if its first such wait did (`Asy.shown`)
  load.isSome && (let hb := C.before H g.role g.pos; a.shown.any fun (r', p) => p < hb.done[r']!)

/-- The load of landing `a` (`Core.landingLoad`; a landing's in another CTA may follow the
other destinations' landings and its other transaction events). -/
def landingLoadOf (C : Ctx) (a : Asy) : Option (Nat × Nat) :=
  if !a.landing then none
  else if a.multicast then
    C.toCore.landingLoad a.role a.pos a.slot fun e => match e with
      | .gload _ _ | .smemWrite .. | .tmaLoad .. | .landTx .. => true
      | .tmaWrap _ _ _ _ ev => ev == "gload"  -- (KIR change 47: a gload of unknown footprint)
      | _ => false
  else C.toCore.landingLoad a.role a.pos a.slot

/-- `g` and `a` are ordered under the closures `H` (module doc): `a`'s landing (load `load`)
completed before `g`, or `g` happens before `a` is issued with a proxy fence between them. -/
def ordered (C : Ctx) (H : Array (Array Hb)) (g : Gen) (a : Asy) (load : Option (Nat × Nat)) : Bool :=
  (a.landing && landedAt C H g a load) ||
    (genBefore C H g a.role a.pos (some a.who) && fenced C H g a)

/-- `g` happens before `a` is issued with a proxy fence between them under `H`. -/
def fencedBefore (C : Ctx) (H : Array (Array Hb)) (g : Gen) (a : Asy) : Bool :=
  genBefore C H g a.role a.pos (some a.who) && fenced C H g a

/-- `g` and `a` would be ordered by a fenced order in the lock reading if a thread the KIR does
not pin down were another (U2): `g` executed by `a`'s issuing thread (`g`'s threads in `a`'s
warp), or by the thread of a fence of one thread of `g`'s role after it (in `g`'s warp; any
warp for some threads of the role), or `a` issued by the thread of a fence of one thread of its
warp before it (an elected lane and a fixed lane of one warp may be one thread; another lane may
be ordered by a warp-synchronizing instruction the KIR does not keep, such as `shfl.sync`, as a
warp sync does). -/
def maybeOrdered (C : Ctx) (g : Gen) (a : Asy) : Bool :=
  let L := C.lock.get
  let asA : Array Who :=
    if g.role == a.role && g.pos < a.pos && g.inWarp C a.who.warp && !g.isThread a.who then #[a.who] else #[]
  let asFence : Array Who := C.byRole[g.role]!.filterMap fun k =>
    let f := C.fences[k]!
    match f.who with
    | some w => if f.pos > g.pos && g.who.all (·.warp == w.warp) && !g.isThread w then some w else none
    | none => none
  let aAs : Array Who := C.byRole[a.role]!.filterMap fun k =>
    let f := C.fences[k]!
    match f.who with
    | some w => if f.pos < a.pos && w.warp == a.who.warp && w != a.who then some w else none
    | none => none
  (asA ++ asFence).any (fun w => fencedBefore C L { g with who := some w, sync := false } a) ||
    aAs.any fun w => fencedBefore C L g { a with who := w }

inductive PairKind where
  /-- F1: no proxy fence on any path from the generic access to the async one, which it
  precedes, even in the lock reading. -/
  | unfenced
  /-- F2: a landing whose load the KIR names and a generic access unordered both ways, even in
  the lock reading. -/
  | race
  /-- U1: ordered only in the lock reading. -/
  | lockOnly
  /-- U2: ordered if the generic access were the async access's issuing thread's. -/
  | maybeSame
  /-- U3: a landing issued before the generic access not shown complete before it, a landing
  whose load the KIR does not name unordered with it, or a generic write that lands later issued
  before the async access. -/
  | landing
  /-- U4: unordered in the lock reading after a wait the ledger finds blocked. -/
  | blocked
  deriving BEq, Inhabited

/-- The kind of an unordered conflicting pair once neither the sound landing test nor a
fenced order holds (`soundBefore`: `g` happens before `a` is issued in the sound reading). -/
def pairKind (C : Ctx) (g : Gen) (a : Asy) (load : Option (Nat × Nat)) (soundBefore : Bool) : PairKind :=
  let L := C.lock.get
  let blocked := g.pos > C.firstBlocked[g.role]! || a.pos > C.firstBlocked[a.role]!
  if soundBefore then
    if fenced C L g a then .lockOnly
    else if maybeOrdered C g a then .maybeSame
    else if blocked then .blocked
    else .unfenced
  else if asyIssuedBefore C C.sound a g || (g.timed && genIssuedBefore C C.sound g a.role a.pos (some a.who)) then
    .landing
  else if ordered C L g a load then .lockOnly
  else if asyIssuedBefore C L a g || (g.timed && genIssuedBefore C L g a.role a.pos (some a.who)) then .landing
  else if maybeOrdered C g a then .maybeSame
  else if blocked then .blocked
  else if genBefore C L g a.role a.pos (some a.who) then .unfenced
  -- a landing whose load the KIR does not name: the bytes that carry the order of a landing
  -- before a wait's return do not show its order with `g` either way (U3, not certain)
  else if a.landing && load.isNone then .landing
  else .race

/-- `g` and `a` conflict: overlapping bytes of one CTA's shared memory, one of them a write. -/
def conflicts (g : Gen) (a : Asy) : Bool :=
  (g.write || a.landing) && g.cta == a.cta && g.sym == a.sym && a.ranges.any fun (lo, hi) => overlaps lo hi g.ranges

/-- The P1-3 kind of the conflicting pair `g`, `a` whose landing (if `a` is one) is not shown
complete before `g` in the sound reading (`load`: `a`'s, `landingLoadOf`): none if a fenced
order holds in the sound reading or it is a bulk store's pair that is P1-2's (module doc). -/
def classifyRest (C : Ctx) (g : Gen) (a : Asy) (load : Option (Nat × Nat)) : Option PairKind :=
  let before := genBefore C C.sound g a.role a.pos (some a.who)
  if before && fenced C C.sound g a then none
  else if !a.landing && !before then none
  else some (pairKind C g a load before)

/-- The P1-3 kind of the conflicting pair `g`, `a`: none if it is ordered in the sound reading
(`a`'s landing complete before `g`, `landedAt`; else `classifyRest`). -/
def classify (C : Ctx) (g : Gen) (a : Asy) (load : Option (Nat × Nat)) : Option PairKind :=
  if a.landing && landedAt C C.sound g a load then none
  else classifyRest C g a load

/-- The byte hull `[lo, hi)` of `rs` (`(0, 0)` if empty). -/
def hull (rs : Array (Int × Int)) : Int × Int :=
  if rs.size == 1 then rs[0]! else
  match rs[0]? with
  | none => (0, 0)
  | some (a, b) => rs.foldl (init := (a, b)) fun (lo, hi) (x, y) => (min lo x, max hi y)

/-- The position of the last proxy fence of every thread of role `r` (no `who`) that orders the
shared memory of CTA `cta` and that every thread of `r` passed before the point whose closure is
`hb` (below `hb.all[r]`), or 0. An access of `r` to that CTA before it that lands no later (not
`timed`) happens before the point with that fence between (`fenced`'s reader side), so it is
ordered with an async access issued there (`pairs`' fence cut). -/
def fenceCut (C : Ctx) (hb : Hb) (r cta : Nat) : Nat := Id.run do
  let fs := C.byRole[r]!
  let mut k := searchFirst fs fun k => C.fences[k]!.pos ≥ hb.all[r]!
  while k > 0 do
    k := k - 1
    let f := C.fences[fs[k]!]!
    if f.who.isNone && f.covers C cta then
      return f.pos
  return 0

/-- Per role `r'`, the position of its first wait on slot `si` that shows the landing of the
load at position `t` of role `ar` complete (by its phase, `Core.landedByPhase`, or by the bytes
that may land before its return, `landingWait`), the waits' byte results memoized in `memo`. The
landing's phase is looked up once (`Core.landingPhaseOf`; `ref`: `Core.landedByPhase` at each
wait, the reference). -/
def shownBy (C : Ctx) (si t ar : Nat) (memo : Std.HashMap (Nat × Nat) (Array Nat × Bool))
    (least : Std.HashMap (Nat × Nat) (Array Nat) := {}) (ref : Bool := false) :
    Array (Nat × Nat) × Std.HashMap (Nat × Nat) (Array Nat × Bool) := Id.run do
  let mut memo := memo
  let mut out := #[]
  let phase := C.toCore.landingPhaseOf si t ar
  for r' in [0:C.ws.size] do
    for (s', xs) in C.ws[r']! do
      if s' != si then continue
      for (p, k) in xs do
        if (if ref then C.toCore.landedByPhase si t ar k else phase.any (· ≤ k)) then
          out := out.push (r', p)
          break
        let w ← match memo.get? (r', p) with
          | some w => pure w
          | none =>
            let w := landingWait C si r' p k least[(r', p)]?
            memo := memo.insert (r', p) w
            pure w
        if t < w.1[ar]! && w.2 then
          out := out.push (r', p)
          break
  return (out, memo)

/-- The first trace position of role `r` from which a landing is shown complete (`landedAt`),
given per role the first wait that shows it (`shown`, `shownBy`): the position of the `k`-th
wait of `r` (an access after it lies past `k` waits), `k` the least closure index of `r` whose
`done` passes one of them (0: every access of `r`); none if no closure of `r` does. -/
def landCut (C : Ctx) (r : Nat) (shown : Array (Nat × Nat)) : Option Nat := Id.run do
  let hs := C.sound[r]!
  let mut best : Option Nat := none
  for (r', p) in shown do
    let k := searchFirst hs fun h => h.done[r']! > p
    if k < hs.size then
      best := some (match best with | some b => min b k | none => k)
  return best.map fun k => if k == 0 then 0 else (C.waits[r]!)[k - 1]!.1

/-- The generic accesses of one (CTA, symbol) and role, in program order: their index in
`C.gens`, their position and their byte hull, each in an array of its own. The inner loop of
the search reads them as scalars, where one array of tuples costs a heap object per access
(a cluster of a large kernel holds millions of them). -/
structure GenRun where
  idx : Array Nat := #[]
  pos : Array Nat := #[]
  lo : Array Int := #[]
  hi : Array Int := #[]
  deriving Inhabited

def GenRun.push (g : GenRun) (j p : Nat) (lo hi : Int) : GenRun :=
  { idx := g.idx.push j, pos := g.pos.push p, lo := g.lo.push lo, hi := g.hi.push hi }

def GenRun.size (g : GenRun) : Nat := g.pos.size

/-- The conflicting pairs not ordered in the sound reading, (generic access, async access,
kind), by async access then generic access: those `classify` gives a kind (the reference
search tries every pair, `KV.SelfCheck.proxyPairsRef`). Per async access `a` and role `r`, the
generic accesses of `a`'s CTA and symbol in `r` (in program order, byte hulls meeting `a`'s),
within a window of `r`'s trace whose outside `classify` orders: below the fence cut
(`fenceCut`: before a fence of every thread of `r` that surely precedes `a`'s issue, and so
before `a` with a fence between, unless the access lands later, `timed`, which is checked
anyway); for a bulk store from the point on where an access is no longer issued before `a`
(`all`; for `a`'s own role also `a`'s position: its thread's program order), whose pairs are
P1-2's; for a landing from the landing cut on (`landCut`: shown complete by a wait, the waits'
results shared over all pairs). Inside, `classifyRest` (a landing is not shown complete there).
The windows are about one tile of the trace, where the hull search they replace tried every
access of the symbol (all tiles) for every async access. -/
def pairs (C : Ctx) : Array (Nat × Nat × PairKind) := Id.run do
  if C.gens.isEmpty || C.asys.isEmpty then return #[]
  let n := C.roles.size
  -- The (CTA, symbol) of the async accesses, with the bytes they touch as `blocks` blocks of
  -- the hull of each key's accesses: a generic access of another key, or outside every block
  -- of its key, overlaps no async access of the cluster, so it enters no bucket below (the
  -- search would drop it at its byte test; a kernel's generic accesses outnumber its async
  -- ones by orders of magnitude).
  let blocks := 64
  let mut keys : Array (Nat × String) := #[]
  let mut at_ : Std.HashMap (Nat × String) Nat := {}
  let mut span : Array (Int × Int) := #[]
  for a in C.asys do
    let (lo, hi) := hull a.ranges
    match at_[(a.cta, a.sym)]? with
    | some b => span := span.modify b fun (x, y) => (min x lo, max y hi)
    | none =>
      at_ := at_.insert (a.cta, a.sym) keys.size
      keys := keys.push (a.cta, a.sym)
      span := span.push (lo, hi)
  let blockOf (b : Nat) (x : Int) : Nat :=
    let (lo, hi) := span[b]!
    if hi ≤ lo then 0 else min (blocks - 1) (((max 0 (x - lo)) * blocks / (hi - lo)).toNat)
  let mut mask : Array UInt64 := Array.replicate keys.size 0
  for a in C.asys do
    let b := at_[(a.cta, a.sym)]!
    for (lo, hi) in a.ranges do
      if lo < hi then
        for g in [blockOf b lo : blockOf b (hi - 1) + 1] do
          mask := mask.modify b (· ||| (1 <<< (UInt64.ofNat g)))
  -- The generic accesses by (CTA, symbol), role and block of the bytes they touch, in program
  -- order (index, position, hull); those that land later (`timed`) also on their own. An async
  -- access reads only the blocks of its own bytes, where a role's accesses to a symbol are one
  -- list in program order and almost all of them lie outside the bytes of a given async access.
  let slot (b r blk : Nat) : Nat := (b * n + r) * blocks + blk
  let mut buckets : Array GenRun := Array.replicate (keys.size * n * blocks) {}
  let mut timed : Array GenRun := Array.replicate (keys.size * n * blocks) {}
  for (g, j) in C.gens.zipIdx do
    let some b := at_[(g.cta, g.sym)]? | continue
    let (lo, hi) := hull g.ranges
    let (slo, shi) := span[b]!
    if hi ≤ slo || shi ≤ lo then continue
    let m := mask[b]!
    let gl := blockOf b (max lo slo)
    let gh := blockOf b (min hi shi - 1)
    if (m >>> (UInt64.ofNat gl)) &&& ((1 <<< (UInt64.ofNat (gh - gl + 1))) - 1) == 0 && gh - gl + 1 < 64 then continue
    for blk in [gl:gh + 1] do
      buckets := buckets.modify (slot b g.role blk) (·.push j g.pos lo hi)
      if g.timed then
        timed := timed.modify (slot b g.role blk) (·.push j g.pos lo hi)
  let mut out : Array (Nat × Nat × PairKind) := #[]
  for (a, i) in C.asys.zipIdx do
    let some b := at_[(a.cta, a.sym)]? | continue
    let (alo, ahi) := hull a.ranges
    let load := landingLoadOf C a
    let ba := C.before C.sound a.role a.pos
    let shown := a.shown
    let (sl, sh) := span[b]!
    let al := blockOf b (max alo sl)
    let ah := blockOf b (min ahi sh - 1)
    let mut found : Array (Nat × Nat × PairKind) := #[]
    for r in [0:n] do
      let lo := fenceCut C ba r a.cta
      let hi := if a.landing then (landCut C r shown).getD (C.sizes[r]! + 1)
        else if r == a.role then max ba.all[r]! a.pos else ba.all[r]!
      for blk in [al:ah + 1] do
        let gs := buckets[slot b r blk]!
        if gs.size == 0 then continue
        -- below the fence cut only the accesses that land later (a landing's pairs), then the window
        let ts := if a.landing then timed[slot b r blk]! else {}
        let nt := searchFirst ts.pos (· ≥ lo)
        let start := searchFirst gs.pos (· ≥ lo)
        for k in [0:nt + (gs.size - start)] do
          let early := k < nt
          let u := if early then k else start + (k - nt)
          let p := if early then ts.pos[u]! else gs.pos[u]!
          if p ≥ hi then break
          let glo := if early then ts.lo[u]! else gs.lo[u]!
          let ghi := if early then ts.hi[u]! else gs.hi[u]!
          if max glo alo ≥ min ghi ahi then continue
          -- the pair is this block's if the first byte where the two hulls meet is in it
          if blockOf b (max glo alo) != blk then continue
          let j := if early then ts.idx[u]! else gs.idx[u]!
          let g := C.gens[j]!
          if !conflicts g a then continue
          if let some kd := classifyRest C g a load then
            found := found.push (j, i, kd)
    out := out ++ found.qsort fun x y => x.1 < y.1
  return out

/-- The code of a kind (`PairAgg.counts`). -/
def PairKind.code : PairKind → Nat
  | .unfenced => 0 | .race => 1 | .lockOnly => 2 | .maybeSame => 3 | .landing => 4 | .blocked => 5

/-- The kind of a code (`PairKind.code`). -/
def PairKind.ofCode : Nat → PairKind
  | 0 => .unfenced | 1 => .race | 2 => .lockOnly | 3 => .maybeSame | 4 => .landing | _ => .blocked

/-- What P1-3's decision and report read of a cluster's classified pairs (`pairs`): per kind
(`PairKind.code`) the number of pairs, and per key (kind, generic access line, async access
line), in the order of the key's first pair in `pairs`' order (by async access, then generic
access), that pair (generic access, async access, kind) and the number of the key's other
pairs. -/
structure PairAgg where
  counts : Array Nat := Array.replicate 6 0
  firsts : Array (Nat × Nat × PairKind) := #[]
  extra : Array Nat := #[]
  deriving BEq, Inhabited

/-- The pairs counted in `a`. -/
def PairAgg.total (a : PairAgg) : Nat := a.counts.foldl (· + ·) 0

/-- The aggregate of the pairs `ps` of `C` (`PairAgg`), in one pass over them: the reference
`pairAgg` is compared with (KV/SelfCheck.lean). -/
def PairAgg.ofPairs (C : Ctx) (ps : Array (Nat × Nat × PairKind)) : PairAgg := Id.run do
  let mut at_ : Std.HashMap (Nat × Loc × Loc) Nat := {}
  let mut a : PairAgg := {}
  for (j, i, k) in ps do
    a := { a with counts := a.counts.modify k.code (· + 1) }
    let key := (k.code, C.gens[j]!.loc, C.asys[i]!.loc)
    match at_[key]? with
    | some t => a := { a with extra := a.extra.modify t (· + 1) }
    | none =>
      at_ := at_.insert key a.firsts.size
      a := { a with firsts := a.firsts.push (j, i, k), extra := a.extra.push 0 }
  return a

/-- Per role, the trace positions of its events other than plain generic accesses (an
`smem_read`, or an `smem_write` that is no async-proxy write, no warp-synchronizing write and no
write that lands later). `classifyRest` reads a plain access's position only against these
(its role's waits and bar.syncs, by which its closures are indexed; the positions its closures
hold, each just past an arrive, a wait or a bar.sync; its warp syncs and proxy fences; the async
access itself; the role's first blocked wait) and the access's role, thread, warp-synchronizing
write, write, landing later and CTA, so two plain accesses alike in those between the same two
of these positions get one kind with each async access (`pairAgg`). -/
def breakpoints (C : Ctx) : Array (Array Nat) :=
  C.roles.map fun rt => Id.run do
    let mut out : Array Nat := #[]
    for e in rt.events, p in [0:rt.events.size] do
      let plain := match e.ev with
        | .smemRead .. => true
        | .smemWrite _ sync async _ _ _ _ aproxy _ _ => !aproxy && !sync && !async
        | _ => false
      if !plain then out := out.push p
    return out

/-- `PairAgg.ofPairs C (pairs C)`, without the list of pairs (a cluster of a large kernel has
hundreds of millions: their number grows with the square of the trace, every landing against the
accesses of a window that grows with it): `pairs`' search (its body is the reference this one is
compared with, KV/SelfCheck.lean), each pair it finds tallied per async access under its key
(kind and generic access line) with the least generic access, then the keys in that order. A
pair's kind is computed once per class of plain access (`breakpoints`: role, the positions of the
role's other events around it, thread, write, landing later, CTA) and async access, and taken
for the class's other accesses of that async access; for an access of another role than the
async access's whose role has no proxy fence of one thread, once per class without the thread
(the kind reads the access's thread only within the async access's role, `genIssuedBefore`,
`asyIssuedBefore`, and against proxy fences of one thread, `fenced`, `maybeOrdered`). -/
def pairAgg (C : Ctx) (m : ArrayMap := .seq) : PairAgg := Id.run do
  if C.gens.isEmpty || C.asys.isEmpty then return {}
  let n := C.roles.size
  -- The (CTA, symbol) of the async accesses, with the bytes they touch as `blocks` blocks of
  -- the hull of each key's accesses: a generic access of another key, or outside every block
  -- of its key, overlaps no async access of the cluster, so it enters no bucket below (the
  -- search would drop it at its byte test; a kernel's generic accesses outnumber its async
  -- ones by orders of magnitude).
  let blocks := 64
  let mut keys : Array (Nat × String) := #[]
  let mut at_ : Std.HashMap (Nat × String) Nat := {}
  let mut span : Array (Int × Int) := #[]
  for a in C.asys do
    let (lo, hi) := hull a.ranges
    match at_[(a.cta, a.sym)]? with
    | some b => span := span.modify b fun (x, y) => (min x lo, max y hi)
    | none =>
      at_ := at_.insert (a.cta, a.sym) keys.size
      keys := keys.push (a.cta, a.sym)
      span := span.push (lo, hi)
  let blockOf (b : Nat) (x : Int) : Nat :=
    let (lo, hi) := span[b]!
    if hi ≤ lo then 0 else min (blocks - 1) (((max 0 (x - lo)) * blocks / (hi - lo)).toNat)
  let mut mask : Array UInt64 := Array.replicate keys.size 0
  for a in C.asys do
    let b := at_[(a.cta, a.sym)]!
    for (lo, hi) in a.ranges do
      if lo < hi then
        for g in [blockOf b lo : blockOf b (hi - 1) + 1] do
          mask := mask.modify b (· ||| (1 <<< (UInt64.ofNat g)))
  -- The generic accesses by (CTA, symbol), role and block of the bytes they touch, in program
  -- order (index, position, hull); those that land later (`timed`) also on their own. An async
  -- access reads only the blocks of its own bytes, where a role's accesses to a symbol are one
  -- list in program order and almost all of them lie outside the bytes of a given async access.
  let slot (b r blk : Nat) : Nat := (b * n + r) * blocks + blk
  let mut buckets : Array GenRun := Array.replicate (keys.size * n * blocks) {}
  let mut timed : Array GenRun := Array.replicate (keys.size * n * blocks) {}
  -- (the last (CTA, symbol) looked up and its key: consecutive accesses mostly share one)
  let mut lastCta := 0
  let mut lastSym := ""
  let mut lastB : Option Nat := none
  for g in C.gens, j in [0:C.gens.size] do
    let b? := if g.cta == lastCta && g.sym == lastSym then lastB else at_[(g.cta, g.sym)]?
    lastCta := g.cta
    lastSym := g.sym
    lastB := b?
    let some b := b? | continue
    let (lo, hi) := hull g.ranges
    let (slo, shi) := span[b]!
    if hi ≤ slo || shi ≤ lo then continue
    let m := mask[b]!
    let gl := blockOf b (max lo slo)
    let gh := blockOf b (min hi shi - 1)
    if (m >>> (UInt64.ofNat gl)) &&& ((1 <<< (UInt64.ofNat (gh - gl + 1))) - 1) == 0 && gh - gl + 1 < 64 then continue
    for blk in [gl:gh + 1] do
      buckets := buckets.modify (slot b g.role blk) (·.push j g.pos lo hi)
      if g.timed then
        timed := timed.modify (slot b g.role blk) (·.push j g.pos lo hi)
  -- per generic access of a pair the search classifies, computed then: its class (`breakpoints`:
  -- one kind per class with an async access), its coarse class (without its thread: the class of
  -- an access of another role than the async access's, whose role has no proxy fence of one
  -- thread, `coarse`) and its line. The coarse class and the line as dense ids; the class as its
  -- coarse class and thread: the thread's warp + 1 and lane + 2, below 2^16, packed with the
  -- coarse class into one number, else 2^62 plus a dense id of the three. (On a large kernel
  -- most accesses enter a bucket and few, if any, reach a classification.)
  let oneThread := (Array.range n).map fun r => C.byRole[r]!.any fun k => C.fences[k]!.who.isSome
  -- The async accesses in at most 64 chunks of consecutive ones, each chunk with its own ids and
  -- mapped by `m` (in parallel in a large cluster, `ArrayMap.forCluster`): per async access, its
  -- pairs' (kind, line of the generic access) keys with the least generic access and the number
  -- of pairs of each, in the order of their least generic access. First without the breakpoints
  -- and the lockstep closures (`C.lock`, a thunk that the chunks would wait on together, every one
  -- but the one computing it spinning): a chunk stops (`none`) at its first pair to classify; then
  -- those chunks again with both computed (`ready`).
  let na := C.asys.size
  let nch := min 64 na
  let chunk (ready : Option (Array (Array Nat) × Ctx)) (t : Nat) : Option (Array (Array ((Nat × Loc) × (Nat × Nat)))) := Id.run do
    let mut idsOf : Std.HashMap Nat (Nat × Nat × Nat) := {}
    let mut coarseIds : Std.HashMap (Nat × Nat × Nat × Nat) Nat := {}
    let mut classWide : Std.HashMap (Nat × Int × Int) Nat := {}
    let mut lineIds : Std.HashMap Loc Nat := {}
    let mut lineLoc : Array Loc := #[]
    let mut res : Array (Array ((Nat × Loc) × (Nat × Nat))) := #[]
    for i in [t * na / nch:(t + 1) * na / nch] do
      let a := C.asys[i]!
      let some b := at_[(a.cta, a.sym)]? | res := res.push #[]; continue
      let (alo, ahi) := hull a.ranges
      let load := landingLoadOf C a
      let ba := C.before C.sound a.role a.pos
      let shown := a.shown
      let (sl, sh) := span[b]!
      let al := blockOf b (max alo sl)
      let ah := blockOf b (min ahi sh - 1)
      -- with this async access: the kind of each class and of each coarse class met, and per
      -- (kind, line) its least generic access and its number of pairs, the keys in the order met
      let mut kinds : Std.HashMap Nat (Option PairKind) := {}
      let mut kindsC : Std.HashMap Nat (Option PairKind) := {}
      let mut tally : Std.HashMap (Nat × Nat) (Nat × Nat) := {}
      let mut met : Array (Nat × Nat) := #[]
      for r in [0:n] do
        let lo := fenceCut C ba r a.cta
        let hi := if a.landing then (landCut C r shown).getD (C.sizes[r]! + 1)
          else if r == a.role then max ba.all[r]! a.pos else ba.all[r]!
        for blk in [al:ah + 1] do
          let gs := buckets[slot b r blk]!
          if gs.size == 0 then continue
          -- below the fence cut only the accesses that land later (a landing's pairs), then the window
          let ts := if a.landing then timed[slot b r blk]! else {}
          let nt := searchFirst ts.pos (· ≥ lo)
          let start := searchFirst gs.pos (· ≥ lo)
          for k in [0:nt + (gs.size - start)] do
            let early := k < nt
            let u := if early then k else start + (k - nt)
            let p := if early then ts.pos[u]! else gs.pos[u]!
            if p ≥ hi then break
            let glo := if early then ts.lo[u]! else gs.lo[u]!
            let ghi := if early then ts.hi[u]! else gs.hi[u]!
            if max glo alo ≥ min ghi ahi then continue
            -- the pair is this block's if the first byte where the two hulls meet is in it
            if blockOf b (max glo alo) != blk then continue
            let j := if early then ts.idx[u]! else gs.idx[u]!
            let g := C.gens[j]!
            if !conflicts g a then continue
            let some (bps, CL) := ready | return none
            let (cls, cc, line) ← match idsOf[j]? with
                | some x => pure x
                | none => do
                  let seg := searchFirst bps[g.role]! (· ≥ g.pos)
                  let flags := (if g.sync then 1 else 0) + (if g.write then 2 else 0) + (if g.timed then 4 else 0)
                  let ck := (g.role, seg, flags, g.cta)
                  let cc ← match coarseIds[ck]? with
                    | some c => pure c
                    | none => do
                      coarseIds := coarseIds.insert ck coarseIds.size
                      pure (coarseIds.size - 1)
                  let wp : Int := match g.who with | some w => w.warp + 1 | none => 0
                  let ln : Int := match g.who with | some w => w.lane.getD (-1) + 2 | none => 0
                  let cls ← if 0 ≤ wp && wp < 65536 && 0 ≤ ln && ln < 65536 && cc < 2 ^ 30 then
                      pure ((cc * 65536 + wp.toNat) * 65536 + ln.toNat)
                    else match classWide[(cc, wp, ln)]? with
                      | some c => pure (2 ^ 62 + c)
                      | none => do
                        classWide := classWide.insert (cc, wp, ln) classWide.size
                        pure (2 ^ 62 + classWide.size - 1)
                  let line ← match lineIds[g.loc]? with
                    | some l => pure l
                    | none => do
                      lineIds := lineIds.insert g.loc lineIds.size
                      lineLoc := lineLoc.push g.loc
                      pure (lineIds.size - 1)
                  idsOf := idsOf.insert j (cls, cc, line)
                  pure (cls, cc, line)
            let kind ← if g.role != a.role && !oneThread[g.role]! then
                match kindsC[cc]? with
                | some v => pure v
                | none => do
                  let v := classifyRest CL g a load
                  kindsC := kindsC.insert cc v
                  pure v
              else
                match kinds[cls]? with
                | some v => pure v
                | none => do
                  let v := classifyRest CL g a load
                  kinds := kinds.insert cls v
                  pure v
            if let some kd := kind then
              let t := (kd.code, line)
              match tally[t]? with
              | some (l, c) => tally := tally.insert t (min l j, c + 1)
              | none =>
                tally := tally.insert t (j, 1)
                met := met.push t
      -- `pairs`' order: by async access, then generic access; a key first met here comes in the
      -- order of its least generic access
      let found := (met.map fun t => (t, tally[t]!)).qsort fun x y => x.2.1 < y.2.1
      res := res.push (found.map fun ((code, line), jc) => ((code, lineLoc[line]!), jc))
    return some res
  let first := m.run (chunk none) (Array.range nch)
  let byChunk := if first.all (·.isSome) then first.map (·.getD #[]) else
    let ready := (breakpoints C, { C with lock := Thunk.pure C.lock.get })
    m.run (fun ((t, r) : Nat × Option (Array (Array ((Nat × Loc) × (Nat × Nat))))) =>
      r.getD (((chunk (some ready)) t).getD #[])) ((Array.range nch).zip first)
  -- the chunks' tallies in the order of the async accesses
  let mut agg : PairAgg := {}
  let mut keyAt : Std.HashMap (Nat × Loc × Loc) Nat := {}
  for t in [0:nch] do
    let lo := t * na / nch
    let rs := byChunk[t]!
    for di in [0:rs.size] do
      let i := lo + di
      let aloc := C.asys[i]!.loc
      for ((code, gloc), (j, c)) in rs[di]! do
        agg := { agg with counts := agg.counts.modify code (· + c) }
        let key := (code, gloc, aloc)
        match keyAt[key]? with
        | some u => agg := { agg with extra := agg.extra.modify u (· + c) }
        | none =>
          keyAt := keyAt.insert key agg.firsts.size
          agg := { agg with firsts := agg.firsts.push (j, i, PairKind.ofCode code), extra := agg.extra.push (c - 1) }
  return agg

/-- `pairAgg` gives the same with every `ArrayMap`. -/
theorem pairAgg_arrayMap (C : Ctx) (m : ArrayMap) : pairAgg C m = pairAgg C := by
  rw [Subsingleton.elim m ArrayMap.seq]


/-! ## Decision -/

/-- `C` with each landing's `shown` (`shownBy`), the waits' results shared over the landings; the
cuts from below of every wait on a landing's slot computed per role in one chain
(`returnCutsLeastChain`, the roles in parallel; `ref`: one `returnCutsLeast` per wait, and
`shownBy`'s reference). -/
def withShown (C : Ctx) (ref : Bool := false) : Ctx := Id.run do
  let slots : Std.HashSet Nat := C.asys.foldl (init := {}) fun s a =>
    match landingLoadOf C a with
    | some (si, _) => s.insert si
    | none => s
  let least : Std.HashMap (Nat × Nat) (Array Nat) := if ref then {} else
    let ai := ArrIx.of C.ledger
    let per := parMap (fun r' =>
      let ps := ((C.ws[r']!.filter fun (s', _) => slots.contains s').flatMap (·.2.map (·.1))).qsort (· < ·)
      (ps.zip (returnCutsLeastChain C.ledger C.named C.mwaits C.sizes r' ps C.ix ai)).map fun (p, c) => ((r', p), c))
      (Array.range C.ws.size)
    per.foldl (init := {}) fun m xs => xs.foldl (init := m) fun m (key, c) => m.insert key c
  let mut memo : Std.HashMap (Nat × Nat) (Array Nat × Bool) := {}
  let mut asys := #[]
  for a in C.asys do
    match landingLoadOf C a with
    | some (si, t) =>
      let (sw, memo') := shownBy C si t a.role memo least ref
      memo := memo'
      asys := asys.push { a with shown := sw }
    | none => asys := asys.push a
  return { C with asys }

/-- The P1-3 view of every complete cluster, the clusters in parallel (`ref`: the closures and
the waits that show a landing complete by the references, `StoreReuse.closures` and
`withShown`). -/
def ctxs (r : Run) (Ls : Ledgers) (ref : Bool := false) : Array Ctx :=
  let kroles := r.host.kernel.roles.toArray
  parMap (fun (c, (_, L)) => withShown (build c L kroles r.host.kernel.cta_threads ref) ref) (r.clusters.zip Ls)

/-- Cluster `C` holds P1-3: no conflicting pair is unordered in the sound reading (`pairAgg`
counts none: it tallies `pairs`' pairs) and no async-proxy access meets a run of its `misses`
(U5). -/
def ctxOk (C : Ctx) : Bool := (pairAgg C).total == 0 && C.asys.all (·.meets.isEmpty)

/-- Every cluster of `Cs` holds P1-3 (`ctxOk`). -/
def HoldsOn (Cs : Array Ctx) : Prop := ∀ c ∈ Cs, ctxOk c = true

instance (Cs : Array Ctx) : Decidable (HoldsOn Cs) := by unfold HoldsOn; infer_instance

/-- P1-3 on one run, over its complete clusters and P1 ledgers. -/
def Holds (r : Run) : Prop := HoldsOn (ctxs r r.ledgersP1)

instance (r : Run) : Decidable (Holds r) := by unfold Holds; infer_instance

/-! ## Counterexamples and notes -/

/-- The distinct byte ranges `rs` of `sym` (the first two, and their count), as a report
names them (threads that read the same bytes give one range). -/
def rangesText (sym : String) (rs0 : Array (Int × Int)) : String := Id.run do
  let mut seen : Std.HashSet (Int × Int) := {}
  let mut rs : Array (Int × Int) := #[]
  for r in rs0 do
    if !seen.contains r then
      seen := seen.insert r
      rs := rs.push r
  let shown := (rs.toList.take 2).map fun (a, b) => s!"[{a}, {b})"
  return s!"{sym} {" ".intercalate shown}{if rs.size > 2 then s!" ... ({rs.size} ranges)" else ""}"

def Gen.describe (h : Host) (C : Ctx) (g : Gen) : String :=
  let who := match g.who with
    | some w => if g.sync then s!"every lane of warp {w.warp}" else whoName w
    | none => "threads of the role"
  let what := if !g.write then "reads" else if g.timed then "writes (landing later)" else "writes"
  s!"the generic {if g.write then "write" else "read"} at {g.loc} (role {h.gRoleName C.pid g.role}, {who}) {what} {rangesText g.sym g.ranges}"

def Asy.describe (h : Host) (C : Ctx) (a : Asy) : String :=
  let role := h.gRoleName C.pid a.role
  if a.landing then
    s!"the async-proxy copy issued at {a.loc} (role {role}, {whoName a.who}) landing in {rangesText a.sym a.ranges}"
  else s!"the {kindName a.kind} at {a.loc} (role {role}, {whoName a.who}) reading {rangesText a.sym a.ranges}"

/-- The latest event of `g`'s role surely before `a` is issued in every thread, under `H`. -/
def priorText (C : Ctx) (h : Host) (H : Array (Array Hb)) (g : Gen) (a : Asy) : String :=
  let n := (C.before H a.role a.pos).all[g.role]!
  let prior := if n = 0 then "none" else s!"at {locAt C.roles g.role (n - 1)}"
  s!"the latest event of role {h.gRoleName C.pid g.role} surely before the async access in every thread is {prior}"

def pairIssue (h : Host) (C : Ctx) (j i : Nat) (k : PairKind) (extra : Nat) : Issue :=
  let g := C.gens[j]!
  let a := C.asys[i]!
  let both := s!"{g.describe h C} and {a.describe h C}"
  let more := if extra = 0 then "" else s!" ({extra} more pair(s) at these two lines in this {if h.csize ≤ 1 then "CTA" else "cluster"})"
  let effect := if a.landing then "the copy may overwrite the bytes before the generic access is performed"
    else "the store may read the bytes before the generic write reaches the async proxy"
  let msg := match k with
    | .unfenced => s!"F1: {both}: the generic access happens before the async one is issued, but no fence.proxy.async on any happens-before path orders them, even under the lockstep reading: {effect}"
    | .race => s!"F2: {both}: unordered in both directions, even under the lockstep reading ({priorText C h C.lock.get g a})"
    | .lockOnly => s!"{both}: ordered (the landing complete before the generic access, or a proxy fence between them) only under the lockstep reading, not by sound happens-before ({priorText C h C.sound g a})"
    | .maybeSame => s!"{both}: ordered only if the async access's issuing thread itself executes the generic access in program order, or a warp-synchronizing instruction the KIR does not keep (such as shfl.sync; it keeps bar.warp.sync and elect.sync) orders them"
    | .landing => if g.timed then
        s!"{both}: the generic write is a copy that lands at some time after its issue (cp.async, st.async or red.async), and nothing shows it landed before the async access"
      else if (landingLoadOf C a).isNone then
        s!"{both}: the KIR names no load of the asynchronous write (no mbarrier slot, or no transaction event of its role on that slot right after it), so its completion is not modeled and its order with the generic access is not shown"
      else s!"{both}: the asynchronous write is issued before the other access but may land after it (its mbarrier's bytes do not show it complete before it)"
    | .blocked => s!"{both}: unordered even under the lockstep reading, but {if a.pos > C.firstBlocked[a.role]! then "the async access" else "the generic access"} follows a wait the P1 ledger finds blocked (it never returns in the lockstep model: P0-2), so the pair may never run"
  let tag := if k == .unfenced || k == .race then "" else "not decided on this input: "
  { loc := g.loc, context := s!"{ctxName h C.pid} roles {h.gRoleName C.pid g.role} / {h.gRoleName C.pid a.role}",
    msg := tag ++ msg ++ more }

/-- The pairs of kind `k` of the aggregate `agg` (`pairAgg`), one line per distinct (generic
access line, async access line) with the number of the others, in the order of their first pairs
(`groupPairs`' lines of `pairs`' list). -/
def pairIssues (h : Host) (C : Ctx) (agg : PairAgg) (k : PairKind) : Array Issue :=
  (agg.firsts.zip agg.extra).filterMap fun ((j, i, k'), e) => if k' == k then some (pairIssue h C j i k e) else none

/-- U5: one `not decided` line per (async access line, run) of the async-proxy accesses of `C`
whose bytes meet a run of their KIR `misses` (`Asy.meets`), with the number of the others. -/
def metIssues (h : Host) (C : Ctx) : Array Issue := Id.run do
  -- (access line, run, the first such access, the others)
  let mut keys : Array (Loc × ByteRun × Nat × Nat) := #[]
  for (a, i) in C.asys.zipIdx do
    for m in a.meets do
      match keys.findIdx? fun (l, m', _, _) => l == a.loc && m' == m with
      | some t => keys := keys.modify t fun (l, m', i', e) => (l, m', i', e + 1)
      | none => keys := keys.push (a.loc, m, i, 0)
  return keys.map fun (_, m, i, e) =>
    let a := C.asys[i]!
    let more := if e = 0 then "" else s!" ({e} more at this line in this {if h.csize ≤ 1 then "CTA" else "cluster"})"
    { loc := a.loc, context := s!"{ctxName h C.pid} role {h.gRoleName C.pid a.role}",
      msg := s!"not decided on this input: {a.describe h C} meets {a.sym} [{m.lo}, {m.hi}), bytes accessed outside the P1-3 events ({m.what}): their order with it is not modeled{more}" }

structure P3Out where
  issues : Array Issue
  notes : Array Issue
  /-- Some issue is a certain counterexample. -/
  certain : Bool
  gens : Nat
  asys : Nat
  landings : Nat
  fences : Nat
  pairs : Nat
  undecided : Nat
  /-- Async-proxy accesses whose bytes meet a run of their `misses` (U5). -/
  met : Nat
  named : Nat
  inconsistent : Array Int
  blocked : Nat

/-- What P1-3's decision and report keep of one cluster (`summarize`): its decision (`ctxOk`)
and its part of the report, computed while its view (`Ctx`, which holds every generic access of
its traces) is at hand, so that the clusters' views are not all held at once (`withPairs`). -/
structure Out where
  ok : Bool
  /-- The certain F1/F2 lines, and `failsUndecided`'s reason they are not certain and its head
  line. -/
  fails : Array Issue
  why : Option String
  und : Array Issue
  /-- The U1-U5 lines. -/
  undec : Array Issue
  undecided : Nat
  met : Nat
  notes : Array Issue
  gens : Nat
  asys : Nat
  landings : Nat
  fences : Nat
  pairs : Nat
  named : Nat
  inconsistent : Array Int
  blocked : Nat
  deriving Inhabited

/-- Cluster `C`'s decision and part of the report from the aggregate `agg` of its pairs. -/
def summarize (h : Host) (C : Ctx) (agg : PairAgg) : Out :=
  let fails := pairIssues h C agg .unfenced ++ pairIssues h C agg .race
  let (why, und) := failsUndecided h C.pid C.named C.exact C.ledger fails
    "the lockstep reading the pairs below are judged under is one round's, not a fixpoint's"
  { ok := agg.total == 0 && C.asys.all (·.meets.isEmpty), fails, why, und,
    undec := pairIssues h C agg .lockOnly ++ pairIssues h C agg .maybeSame ++ pairIssues h C agg .landing ++
      pairIssues h C agg .blocked ++ metIssues h C,
    undecided := agg.total - agg.counts.getD PairKind.unfenced.code 0 - agg.counts.getD PairKind.race.code 0,
    met := (C.asys.filter (!·.meets.isEmpty)).size, notes := blockedNote h C.pid C.blocked "P1-3",
    gens := C.gens.size, asys := C.asys.size, landings := (C.asys.filter (·.landing)).size,
    fences := C.fences.size, pairs := agg.total, named := C.named.size,
    inconsistent := twoCounts C.named C.exact, blocked := C.blocked.size }

/-- Every complete cluster's decision and part of the report (`summarize`), the clusters in
parallel, each building its view (as `ctxs` does), tallying its pairs (`pairAgg`) and letting go
of the view; the decision and the report (`analyze.analyzeWith`) share them (`holdsOnB_eq`). -/
def withPairs (r : Run) (Ls : Ledgers) : Array Out :=
  let kroles := r.host.kernel.roles.toArray
  let total := r.clusters.foldl (· + ·.events) 0
  parMap (fun (c, (_, L)) =>
    let C := withShown (build c L kroles r.host.kernel.cta_threads)
    summarize r.host C (pairAgg C (.forCluster r.clusters.size total c))) (r.clusters.zip Ls)

/-- `decide (HoldsOn (ctxs r Ls))` from `withPairs r Ls` (`holdsOnB_eq`). -/
def holdsOnB (os : Array Out) : Bool := os.all (·.ok)

theorem holdsOnB_eq (r : Run) (Ls : Ledgers) : holdsOnB (withPairs r Ls) = decide (HoldsOn (ctxs r Ls)) := by
  rw [Bool.eq_iff_iff, decide_eq_true_iff]
  unfold holdsOnB withPairs HoldsOn ctxs
  simp only [parMap_eq, Array.all_map, Function.comp_def, Array.all_eq_true', Array.mem_map, pairAgg_arrayMap]
  constructor
  · rintro h c ⟨x, hx, rfl⟩
    exact h x hx
  · intro h x hx
    exact h _ ⟨x, hx, rfl⟩

/-- P1-3's verdict lines and notes on run `r` with its P1 ledgers `Ls` (module doc): a
stopped-trace line, then per cluster its certain F1/F2 lines (or, with a named barrier used
with two counts that is not chunk-exact or a ledger that does not converge, a `not decided`
line and them), then the U1-U5 lines (each a `not decided` line), after a `not decided` head
line if nothing is certain. From scratch: every cluster's pairs listed (`pairs`) and their
aggregate taken (`PairAgg.ofPairs`), the reference the shared analyses are compared with
(KV/SelfCheck.lean). -/
def analyze (r : Run) (Ls : Ledgers) : P3Out :=
  analyzeWith r ((ctxs r Ls).map fun C => summarize r.host C (PairAgg.ofPairs C (pairs C)))
where
  /-- `analyze` from the clusters' decisions and parts of the report (`withPairs`, shared with
  the decision). -/
  analyzeWith (r : Run) (os : Array Out) : P3Out := Id.run do
  let mut issues : Array Issue := #[]
  let mut certain := false
  let mut undec : Array Issue := #[]
  let mut nund := 0
  let mut notes : Array Issue := #[]
  let mut ng := 0
  let mut na := 0
  let mut nl := 0
  let mut nf := 0
  let mut npairs := 0
  let mut nmet := 0
  let mut nnamed := 0
  let mut incons : Array Int := #[]
  let mut nblocked := 0
  for o in os do
    certain := certain || (o.why.isNone && !o.fails.isEmpty)
    issues := issues ++ o.und ++ o.fails
    undec := undec ++ o.undec
    nund := nund + o.undecided
    nmet := nmet + o.met
    notes := notes ++ o.notes
    ng := ng + o.gens
    na := na + o.asys
    nl := nl + o.landings
    nf := nf + o.fences
    npairs := npairs + o.pairs
    nnamed := nnamed + o.named
    incons := incons ++ o.inconsistent
    nblocked := nblocked + o.blocked
  let unordered := s!"{nund} conflicting pair(s) of a generic-proxy and an async-proxy access of shared memory are ordered only under the lockstep reading, by a same-thread order the KIR does not pin down, or after a landing not shown complete"
  let metMsg := s!"{nmet} async-proxy access(es) meet shared bytes accessed outside the P1-3 events, in an order with those accesses the KIR does not give"
  let proof := "sound happens-before orders every pair, with a proxy fence where the generic access comes first"
  issues := withUndecided issues certain undec <|
    if nmet = 0 then s!"{unordered}; P1-3 is proved only if {proof}"
    else if nund = 0 then s!"{metMsg}; P1-3 is proved only if no such access meets those bytes"
    else s!"{unordered}; {metMsg}; P1-3 is proved only if {proof} and no such access meets those bytes"
  return { issues := undecided r ++ issues, notes, certain, gens := ng, asys := na, landings := nl, fences := nf,
           pairs := npairs, undecided := nund, met := nmet, named := nnamed, inconsistent := incons,
           blocked := nblocked }

end KV.ProxyFence
