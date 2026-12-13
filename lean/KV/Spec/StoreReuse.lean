/-
Copyright (c) Meta Platforms, Inc. and affiliates.

This source code is licensed under the MIT license found in the
LICENSE file in the root directory of this source tree.
-/

/-
P1-2: async store sources reuse ordered (references/specs.md, "P1-2"), decided on a P1 KIR
whose `p1` names it, per cluster (a CTA without clusters) whose role traces are all complete.

Model (PTX ISA, "Completion Mechanisms for Asynchronous Copy Operations",
"cp.async.bulk.commit_group", "cp.async.bulk.wait_group"). Once a bulk asynchronous copy is
initiated, modifying its source or its tensor descriptor before it completes is undefined
behavior. A bulk store S (a TMA tensor store or reduce, or a non-tensor bulk store or reduce
from shared memory) is issued by one thread t and joins t's open bulk async-group, which t's
next cp.async.bulk.commit_group closes. t's cp.async.bulk.wait_group{.read} N returns once all
but the N most recent of t's committed groups completed (a thread's groups complete in commit
order); with .read, once their operations completed reading the tensormap and their source
locations, which is what P1-2 needs. So S completes at the first wait W of t after S that
follows at least N + 1 of t's commits after S (`Store.done`), or never. The frontend checks
that every issuing thread of a role's bulk stores executes each commit and wait event of the
role, so t's are the role's.

Conflicts. A write X conflicts with S if it writes shared memory of S's CTA overlapping S's
source bytes (F1), or the 128-byte tensormap S reads (F2). The pair is ordered if S completes
before X (W happens before X in every thread executing X) or X happens before S is issued.

Happens-before over the cluster's role traces (`Hb`): per role the trace prefix some thread
surely passed (`done`) and the one every thread surely passed (`all`). The frontend gives each
mbarrier wait and named barrier of a P1-2 role to every thread of the role, so a thread that
passed a position passed the waits before it, and they returned. A wait that returned for
phase k (the P1 ledger's sound phase bounds, `Run.ledgersP1`) needs, of each arriving role,
`k x count` minus the other roles' arrivals that may precede its return
(`SlotLedger.needsWith`); some thread of that role issued the arrive event holding the last
needed arrival (no thread issued more than the events before it otherwise), which raises its
`done`. Its `all` rises only if every thread of the role issues each of its arrives
(`Ctx.every`: `threads_per_issue` is 32 x the role's warps and no arrive of it is `per_warp`),
or the arrive event holding the last needed arrival carries the KIR's `every` (changes 24
and 39: every thread of the role passed the role's events before it once its arrivals
happened, e.g. an arrive every thread of a role the KIR gives per thread issues, `n` the
warp's arrivals; `everyAt`, shared with P1-3), and the phase needs every arrival of the
role that may precede the wait's return (`may`, the
arrivals of its events before `returnCuts`' cut, from which every event surely follows the
return: no slack): then all of those arrivals happened, each event's from every thread, so
every thread issued the last of those events and passed what precedes it in its program order.
Otherwise the KIR does not say which threads issued the arrivals, unless the arrive event
names its one issuing thread (KIR change 46, `who`, its lane exact): then that thread issued
it and passed what precedes it in its program order (`Hb.thr`). A store that thread issued
and whose completing wait precedes the arrive completed before that arrive, so before the
credited wait returned (`completesBefore`; an arrive by another lane, or by an elected one,
says nothing of the store's issuer). Landings carry order: on a
slot whose lander attribution is proven (`SlotLedger.landersProven`: Ledger.lean "Landers",
"Landers across rounds"; each landing of a lander lands in the phase it is put in,
`landingPhase`), phase k completed only after every landing put in phases 1..k landed, so a
wait that returned for phase k raises each lander's `done` past its last such landing
(`landsCover`), never its `all` (one thread issues a copy). A named barrier whose
participants all use bar.sync with one count, their threads summing to it or its count the
CTA's thread count (KIR `cta_threads`: every thread of the CTA takes part, idle warps the KIR
has no role for included), or whose count changes per phase in a pattern every participant
follows (`NamedSlot.chunkExact`) (`exact`), completes its k-th phase with exactly the k-th
bar.sync of every participating thread (a thread blocks until the phase of its arrival
completes), so a bar.sync that returned raises every participant's `all` to its k-th
bar.sync. Another named barrier orders nothing in the sound reading: threads outside the
roles may take part (the idle warps of a Triton warp-specialized kernel join its start and
end barrier), so what a phase needs of a role is unknown. Within a role,
t's program order orders W before X if X is t's own (`Who` equal: the same lane, or both the
elected lane of the warp), and X before S if X is t's own or a warp-synchronizing instruction
(`.sync.aligned`) of t's warp, which t leaves only after every lane executed it.

Warp syncs (KIR `warp_sync`: a `bar.warp.sync` or `elect.sync` with the full member mask,
executed by every lane of every warp of the role; trust item, the PTX ISA's `.sync`
qualifier: no lane of a warp leaves such an instruction before every lane of that warp
executed it, an order of execution as the other orders here are; bar.warp.sync is also
documented to order the lanes' memory accesses, elect.sync is not). A warp sync between W
and X orders W before X if X is in t's warp, and one between X and S orders X before S
(`warpSyncBetween`): a lane leaving it follows every lane's arrival, t's included. In a role
of one warp, a thread past a warp sync shows that every thread of the role issued it, so the
role's warp syncs are an exact named barrier of the role alone (`warpSlots`: count 32, phase
k its k-th warp sync), which raises the role's `all` in the closures of every role, through
the role's arrives too (an elected lane's arrive after `elect.sync` shows every lane passed
what precedes the elect).

Lock reading (FAIL vs undecided): waits at `lockPhase` and needs of at least the largest
fitting lockstep share (`SlotLedger.lockNeeds`), as P1-1, a named barrier that is not exact
needing of each role what the other roles' arrivals leave of its count (`NamedSlot.needs`),
bytes carry order (a wait that returned for phase k saw the bytes of phases 1..k land, so the
loads that brought them were issued before it returned: each role's loads on the slot up to
its lockstep share of those bytes, its load bytes spread evenly over the slot's completed
phases, `loadsCoverLock`), and every credited arrival or load taken as every thread's of its
role (`all`). A pair it cannot order is unordered under every fitting share assignment,
whatever threads issue the arrives, with each role's loads bringing its share of each
phase's bytes.

Decision. P1-2 holds iff every conflicting pair is ordered in the sound reading. FAIL (F1, F2):
a pair unordered even in the lock reading that no same-thread order the KIR cannot pin down
might order: not when X is a fixed lane of t's warp and t its elected lane (or the reverse) and
t's program order would order them, nor when X is another fixed lane of t's warp that would be
ordered were it t's own (a warp-synchronizing instruction the KIR does not keep, such as
`shfl.sync`, may order them as a warp sync does), nor when X is a warp-synchronizing write of
t's warp after W (U2); F2
also a tensormap that a store of one cluster reads and another cluster writes (no
happens-before across clusters). Undecided: U1 a pair ordered only in the lock reading; U2;
U3 an asynchronous write (a load's landing) issued before the store in the sound reading, or
in the lock reading (its landing may then complete before the store reads), whose landing is
not known to precede the store's issue (below); U4 a pair unordered even in the lock reading
(also a tensormap pair of two clusters) whose store or write follows a wait the P1 ledger
finds blocked in its role (`firstBlocked`: in the lockstep model that event never runs, so the
pair may never run; P1-1's U2); U5 a store whose bytes meet, on the input, a run of its KIR `misses`
(change 19: shared bytes written outside the P1-2 events, e.g. an mbarrier object or a write
under a data predicate, that the frontend could not keep off a source without static
bounds): their order with the store's read is not modeled (`Store.meets`; the role's trace
goes on, so this decides nothing else); an F pair in a
cluster with a named barrier used with two counts that is not chunk-exact (`twoCounts`) or
whose ledger does not converge; a stopped role trace.

Landings (`landed`). A load's landing X issued before S is ordered before S if the bytes of
its mbarrier slot (in X's CTA, or for a cta_group::2 load in its pair leader's) show it
complete before S is issued: X's load t (the role's next
transaction event on X's slot, only global accesses and other landings on that slot between:
the messages of one Triton TMA block, whose one `tma_load` carries their bytes after the last)
is among the loads that may
land before the return of a wait W on that slot that surely returned before S is issued
(`returnCuts`: positions from which every event surely follows W's return), and those loads
bring no more bytes than the expect_tx bytes phases 1..k surely hold, k W's phase bound
(`bytesIn`: each role's expect_tx before the last of its arrivals those phases surely hold,
`k x count` minus what the other roles can contribute, a role contributing no arrival after
its own wait for phase k or later). Phases 1..k completed when W returned, each with as
many bytes landed as expected, so at least that many bytes landed before W returned, all
of them from those loads: every byte of them landed, X's included (however a copy splits
its complete_tx). Otherwise the landing may follow the store's read (a load running ahead
of its phase, bytes the ledger cannot place). Notes: N1 a bulk store no wait of its issuer completes before
its role ends; N2 waits the P1 ledger finds blocked (happens-before after them is vacuous).

Cost. Each cluster's view (`Ctx`: every write of its traces, its closures) is let go of once the
cluster's decision and part of the report are taken from it (`summarize`, `withPairs`); the
tensormap pairs of two clusters read only each cluster's stores that read a tensormap and its
tensormap writes (`TmInfo`).
-/
import KV.Spec.TmemReuse

namespace KV.StoreReuse

open TmemReuse (NamedRole NamedSlot PWait namedOf mergedWaits blockedWaits firstBlockedOf saturateWith closuresWith closuresScc
  locAt ctxName groupPairs twoCounts failsUndecided blockedNote withUndecided)

structure Store where
  role : Nat
  pos : Nat
  who : Who
  /-- Rank of the issuing CTA in its cluster (whose shared memory it reads). -/
  cta : Nat
  kind : BulkKind
  sym : String
  lo : Int
  hi : Int
  tmap : Option (String × Int)
  loc : Loc
  /-- Trace position of the wait of its issuer that completes it (the trace size: none). -/
  done : Nat
  /-- The runs of the KIR's `misses` (change 19) that `[lo, hi)` meets on this input (U5). -/
  meets : List ByteRun := []
  deriving Inhabited

structure Write where
  role : Nat
  pos : Nat
  who : Who
  /-- Every lane of `who.warp` in one warp-synchronizing instruction. -/
  sync : Bool
  /-- The landing of an asynchronous copy issued at `pos`: it may land later. -/
  async : Bool := false
  /-- The mbarrier slot the landing's copy completes its bytes on, if known. -/
  slot : Option Slot := none
  /-- A tensormap write (F2: `sym` is the global buffer), else a shared-memory one (F1). -/
  tmap : Bool
  /-- Rank of the CTA whose shared memory it writes (for a tensormap: the issuing CTA). -/
  cta : Nat
  sym : String
  ranges : Array (Int × Int)
  loc : Loc
  deriving Inhabited

def kindName : BulkKind → String
  | .tensor => "TMA store" | .tensor_reduce => "TMA reduce" | .bulk => "bulk store"
  | .bulk_reduce => "bulk reduce"

def whoName (w : Who) : String :=
  match w.lane with
  | some l => s!"lane {l} of warp {w.warp}"
  | none => s!"the elected lane of warp {w.warp}"

/-- Per role, the trace prefixes that surely happened before a point: in some thread of the
role (`done`), in every thread (`all`); and (role, thread, prefix): the prefix that one
thread of the role surely passed (`thr`, KIR change 46: an arrive it alone issues, credited). -/
structure Hb where
  done : Array Nat
  all : Array Nat
  thr : List (Nat × Who × Nat) := []
  deriving Inhabited

/-- `t` with thread `w` of role `r` past prefix `p`. -/
def raiseThr (t : List (Nat × Who × Nat)) (r : Nat) (w : Who) (p : Nat) : List (Nat × Who × Nat) :=
  if t.any fun (r', w', p') => r' == r && w' == w && p' ≥ p then t
  else (r, w, p) :: t.filter fun (r', w', _) => !(r' == r && w' == w)

/-- Thread `w` (its lane exact) of role `r` surely passed position `p` in `h`. -/
def Hb.passed (h : Hb) (r : Nat) (w : Who) (p : Nat) : Bool :=
  w.lane.isSome && h.thr.any fun (r', w', p') => r' == r && w' == w && p' > p

/-- The one issuing thread of the arrive at position `p` of role `r` (KIR change 46), if the
KIR names it. -/
def whoAt (croles : Array RoleTrace) (r p : Nat) : Option Who :=
  (croles[r]?.bind (·.events[p]?)).bind (·.who)

/-- The happens-before view of a cluster that P1-2 and P1-3 (ProxyFence.lean) share: its roles,
P1 ledger, named barriers and the closures before every point of the roles they ask for. -/
structure Core where
  pid : Nat × Nat × Nat
  roles : Array RoleTrace
  ledger : Array SlotLedger
  named : Array NamedSlot
  /-- Per named slot, `NamedSlot.exact`: bar.sync only, one count, the participating
  threads summing to it or the count the CTA's (`cta_threads`). -/
  exact : Array Bool
  /-- Per role, its waits at their sound phase lower bounds, merged with its bar.syncs (the
  arrivals that may precede their returns also on the slots an `every` role arrives on alone). -/
  waits : Array (Array PWait)
  /-- Per role, its mbarrier waits by ledger slot at their sound phase lower bounds. -/
  ws : WaitsBySlot
  /-- Per ledger slot, its `TxIndex` (`landingWait`). -/
  ix : Array TxIndex
  /-- Per ledger slot, its lander attribution is proven (`SlotLedger.landersProven`). -/
  proven : Array Bool
  sizes : Array Nat
  /-- Per role, the trace positions of its warp syncs (ascending). -/
  wsyncs : Array (Array Nat)
  /-- Waits the ledger finds blocked: (role, loc). -/
  blocked : Array (Nat × Loc)
  /-- Per role, the trace position of its first wait the ledger finds blocked (its trace
  size if none; `firstBlockedOf`): the role's later events do not run in the lockstep model. -/
  firstBlocked : Array Nat
  /-- Per role, the closure before its point after k of its waits, k = 0, 1, ...
  (sound reading; computed only for the roles the spec asks for). -/
  sound : Array (Array Hb)
  /-- The same in the lock reading (computed only if some pair is unordered soundly). -/
  lock : Thunk (Array (Array Hb))
  deriving Inhabited

structure Ctx extends Core where
  /-- Per role, every thread of it issues each of its arrives (`everyThread`). -/
  every : Array Bool
  stores : Array Store
  writes : Array Write
  deriving Inhabited

/-- Arrivals of `rs` that can count toward phases 1..k of its slot: those before its first
wait on the slot whose sound phase bound is at least k (it returns only after phase k
completed, and so do the role's events after it), else all. -/
def contrib (rs : RoleSlot) (k : Int) : Int :=
  match rs.waits.find? (·.minPhase ≥ k) with
  | some w => rs.arrivedBefore w.pos
  | none => rs.total

/-- Expect_tx bytes that phases 1..k of the slot surely hold: each role's expect_tx issued
before the last of its arrivals those phases surely hold, which are `k x count` minus what
the other roles can contribute to them (`contrib`), or `SlotLedger.needs` if larger (an
expect_tx applies to the phase current at its issue, at most its role's next arrival's;
`SlotLedger.bytesNeeded` with that raised need, through the slot's `TxIndex` `ix`). -/
def bytesIn (L : SlotLedger) (ix : TxIndex) (k : Int) : Int :=
  L.bytesBefore ix fun i =>
    let others := L.roles.zipIdx.foldl (init := 0) fun n (o, j) => if j == i then n else n + contrib o k
    max (k * L.count - others) (L.needs i k false)

/-- Lock reading, bytes carry order (module doc): the trace position after the load of `rs`
on slot `L` that completes its lockstep share of the bytes of phases 1..k, its load bytes
spread evenly over the slot's completed phases (after its last load if the share needs them
all; 0 if it has no load or no phase completes). -/
def loadsCoverLock (L : SlotLedger) (rs : RoleSlot) (k : Int) : Nat := Id.run do
  let K := L.completions
  if K ≤ 0 || k ≤ 0 then return 0
  let total : Int := rs.tx.foldl (fun n x => if x.load then n + x.bytes * x.count else n) 0
  if total ≤ 0 then return 0
  let kk := min k K
  let mut acc : Int := 0
  let mut last := 0
  for x in rs.tx do
    if x.load then
      -- a landing run's landings one by one
      for u in [0:x.count] do
        acc := acc + x.bytes
        last := x.pos + u + 1
        if acc * K ≥ kk * total then return last
  return last

/-- Landings carry order (module doc): the trace position after the last landing of the lander
`rs` on the proven slot `L` that phases 1..k need (put in a phase up to k, bytes > 0); 0 if
none. A landing run (`TxRec.count`, Ledger.lean module doc, "Landing runs") goes to one phase
and counts whole, as in `loadsCoverLock`: its span holds only this role's landings on the slot,
so the position after its last landing orders the same accesses as the one after its first. -/
def landsCover (L : SlotLedger) (rs : RoleSlot) (k : Int) : Nat :=
  rs.tx.foldl (init := 0) fun q x =>
    if x.load && 0 < x.bytes && L.landingPhase x ≤ k then max q (x.pos + x.count) else q

/-- What a returned wait shows (the credit `saturate` applies to `h`; module doc; `everyAt r p`:
every thread of role `r` issues its arrive at trace position `p`; P1-2: `Ctx.every`, role by role;
`proven`: per ledger slot, `SlotLedger.landersProven`; `whoAt r p`: the one thread that issues it,
KIR change 46). Each bound depends on the wait only, and `h` only rises to it. -/
def credit (named : Array NamedSlot) (exact : Array Bool) (ledger : Array SlotLedger) (everyAt : Nat → Nat → Bool)
    (proven : Array Bool) (whoAt : Nat → Nat → Option Who) (lockstep : Bool) (ai : Option ArrIx) (h : Hb) : PWait → Hb
  | (_, isNamed, s, k, may) => Id.run do
    let mut done := h.done
    let mut all := h.all
    let mut thr := h.thr
    if isNamed then
      let ns := named[s]!
      if exact[s]! then
        -- phase k is the k-th bar.sync of every participating thread
        (done, all) := ns.exactCredit k done all
      else if ns.consistent && lockstep then
        for (nr, j) in ns.roles.zipIdx do
          -- not exact: threads outside the roles may take part (the idle warps of a
          -- Triton warp-specialized kernel join its start and end barrier), so the
          -- arrivals a phase needs from a role are unknown: the lock reading only
          let (one, _) := creditArrivals nr.arrivals 1 (fun _ => 1) (ns.needs j k)
          done := done.modify nr.role (max · one)
          all := all.modify nr.role (max · one)
    else
      let l := ledger[s]!
      for j in [0:l.roles.size] do
        let m := l.needsWith j k false may
        let m := if lockstep then max m (l.lockNeeds j k) else m
        -- (`ai`: the slot's arrivals bisected as scalars, `ArrIx.credit`)
        let (q, one) := match ai with
          | some x => let e := x.slotBase[s]! + j; (x.role[e]!, (x.credit e 1 (fun _ => 1) m).1)
          | none => let rs := l.roles[j]!; (rs.role, (creditArrivals rs.arrivals 1 (fun _ => 1) m).1)
        done := done.modify q (max · one)
        -- the arrive event at `one - 1` holds a needed arrival: if one thread alone issues it,
        -- that thread passed what precedes it (module doc)
        if one > 0 then
          if let some w := whoAt q (one - 1) then
            thr := raiseThr thr q w one
        -- with no slack (module doc): every thread of the role issued the arrivals up to `one`
        -- (the arrive event at `one - 1` holds the last of them)
        if lockstep || (everyAt q (one - 1) && may.size == l.roles.size && may[j]! ≤ m) then
          all := all.modify q (max · one)
      -- landings carry order (module doc): phases 1..k of a proven slot received every landing
      -- put in them, so each was issued before the wait returned
      if 0 < k && proven[s]! then
        for rs in l.roles do
          if rs.lander then
            let q := landsCover l rs k
            if q > 0 then done := done.modify rs.role (max · q)
      if lockstep then
        -- bytes carry order (module doc, "Lock reading"): the loads that brought the
        -- bytes of phases 1..k were issued before the wait returned
        for rs in l.roles do
          let q := loadsCoverLock l rs k
          if q > 0 then
            done := done.modify rs.role (max · q)
            all := all.modify rs.role (max · q)
    return { done, all, thr }

/-- Grow `h` to a fixpoint over the waits inside its `done` prefixes, each credited by
`credit`. -/
def saturate (named : Array NamedSlot) (exact : Array Bool) (ledger : Array SlotLedger) (everyAt : Nat → Nat → Bool)
    (proven : Array Bool) (whoAt : Nat → Nat → Option Who) (waits : Array (Array PWait)) (lockstep : Bool) (h : Hb)
    (applied : Array Nat) :
    Hb × Array Nat :=
  saturateWith (·.done) (credit named exact ledger everyAt proven whoAt lockstep none) waits h applied

/-- Per role the larger prefixes of `a` and `b`, and each thread of either past the farther of
its prefixes (`closuresScc`'s join). -/
def Hb.join (a b : Hb) : Hb :=
  { done := Array.zipWith max a.done b.done, all := Array.zipWith max a.all b.all,
    thr := b.thr.foldr (fun (r, w, p) t => raiseThr t r w p) a.thr }

/-- The same prefixes and the same thread prefixes (`thr`, a map whose list order depends on the
order of the credits; KV/SelfCheck.lean). -/
def Hb.same (a b : Hb) : Bool :=
  a.done == b.done && a.all == b.all && a.thr.length == b.thr.length &&
    a.thr.all fun x => b.thr.contains x

/-- Per role in `wanted`, the closures before a point of the role after k of its waits,
k = 0 .. its waits (`closuresScc`; `ref`: by `closuresWith` with `saturate`, incrementally, each
from the one before, the reference). -/
def closures (named : Array NamedSlot) (exact : Array Bool) (ledger : Array SlotLedger) (everyAt : Nat → Nat → Bool)
    (proven : Array Bool) (whoAt : Nat → Nat → Option Who) (waits : Array (Array PWait)) (lockstep : Bool)
    (wanted : Array Bool) (ref : Bool := false) (ai : Option ArrIx := none) : Array (Array Hb) :=
  let bot : Hb := { done := Array.replicate waits.size 0, all := Array.replicate waits.size 0 }
  let raise (h : Hb) (r p : Nat) : Hb := { h with done := h.done.modify r (max · p) }
  if ref then
    closuresWith bot (fun h r p applied =>
      saturate named exact ledger everyAt proven whoAt waits lockstep (raise h r p) applied) waits wanted
  else closuresScc bot (credit named exact ledger everyAt proven whoAt lockstep ai) Hb.join (·.done) raise waits wanted

/-- The closure before position `q` of role `r`: after the role's waits before `q`. -/
def Core.before (C : Core) (H : Array (Array Hb)) (r q : Nat) : Hb := TmemReuse.before C.waits H r q

/-- The closure before position `q` of role `r`: after the role's waits before `q`. -/
def before (C : Ctx) (H : Array (Array Hb)) (r q : Nat) : Hb := C.toCore.before H r q

/-- The runs of `misses` that the bytes `[lo, hi)` meet (offsets read signed, as every offset:
a source at `-8` meets a run at `0`). -/
def metRuns (lo hi : Int) (misses : List ByteRun) : List ByteRun :=
  misses.filter fun m => max lo m.lo < min hi m.hi

/-- The stores (with their completing waits and the runs of their `misses` they meet) and
writes of a cluster's roles; role `g` runs in the CTA of rank `g / nr`. -/
def accessesOf (croles : Array RoleTrace) (nr : Nat) : Array Store × Array Write := Id.run do
  let mut stores : Array Store := #[]
  let mut writes : Array Write := #[]
  for rt in croles do
    let r := rt.role
    let rank := r / nr
    -- this role's stores not completed yet: (index in `stores`, commits before them)
    let mut pending : Array (Nat × Nat) := #[]
    let mut commits : Nat := 0
    for pos in [0:rt.events.size] do
      let some e := rt.events[pos]? | continue
      match e.ev with
      | .bulkStore kind who sym lo hi tmap misses =>
        pending := pending.push (stores.size, commits)
        stores := stores.push { role := r, pos, who, cta := rank, kind, sym, lo, hi, tmap, loc := e.loc,
                                done := rt.events.size, meets := metRuns lo hi misses }
      | .bulkCommit => commits := commits + 1
      | .bulkWait n _ =>
        -- the groups of all but the n most recent commits are complete
        let keep := pending.filter fun (_, c) => (commits : Int) - c < n + 1
        for (i, c) in pending do
          if (commits : Int) - c ≥ n + 1 then stores := stores.modify i ({ · with done := pos })
        pending := keep
      | .smemWrite who sync async cta sym ranges slot _ _ _ =>
        writes := writes.push { role := r, pos, who, sync, async, slot, tmap := false, cta, sym, ranges,
                                loc := e.loc }
      | .tmapWrite warp base lo =>
        writes := writes.push { role := r, pos, who := { warp, lane := none }, sync := true, tmap := true,
                                cta := rank, sym := base, ranges := #[(lo, lo + 128)], loc := e.loc }
      | _ => pure ()
  return (stores, writes)

mutual
/-- Some `arrive` of the statement (in any branch or loop body) is `per_warp`. -/
def Stmt.perWarpArrive : Stmt → Bool
  | .event (.arrive _ _ _ perWarp _ _ _ _) => perWarp
  | .«for» _ _ _ _ body _ => perWarpArrives body
  | .«while» _ body _ _ => perWarpArrives body
  | .«if» _ t e _ => perWarpArrives t || perWarpArrives e
  | _ => false

def perWarpArrives : List Stmt → Bool
  | [] => false
  | s :: ss => Stmt.perWarpArrive s || perWarpArrives ss
end

/-- Every thread of kernel role `r` issues each of its arrives (KIR `threads_per_issue`: how
many threads of the role execute each event, 32 x its warps when every thread does; a
`per_warp` arrive is one thread's per warp). -/
def everyThread (r : Role) : Bool := r.threads_per_issue == 32 * r.warps && !perWarpArrives r.body

/-- Every thread of role `r` issues its arrive at trace position `p`: the arrive's KIR `every`
(changes 24 and 39), or every arrive of the role (`every`, `everyThread`). P1-2 and P1-3. -/
def everyAt (croles : Array RoleTrace) (every : Array Bool) (r p : Nat) : Bool :=
  every[r]! || match croles[r]? with
    | some rt => match rt.events[p]? with
      | some e => match e.ev with
        | Ev.arrive _ _ _ ev => ev
        | _ => false
      | none => false
    | none => false

/-- Per role, `every` or some arrive of it with the KIR's `every` (the roles whose arrivals
`Core.build` keeps `may` for, so that `saturate` can test for slack). -/
def anyEveryOf (croles : Array RoleTrace) (every : Array Bool) : Array Bool :=
  (Array.range every.size).map fun r => every[r]! ||
    ((croles[r]?.map fun rt => rt.events.any fun e => match e.ev with | Ev.arrive _ _ _ ev => ev | _ => false).getD false)

/-- The warp syncs `wsyncs` (per role, trace positions) of each role of one warp (`warps`) as
an exact named barrier of that role alone (module doc, "Warp syncs"): count 32, its k-th phase
the role's k-th warp sync. The slots, indexed from `base` on, and per role its waits on them
(trace position, slot, phase). -/
def warpSlots (wsyncs : Array (Array Nat)) (warps : Array Nat) (base : Nat) : Array NamedSlot × Array (Array PWait) :=
  Id.run do
  let mut slots : Array NamedSlot := #[]
  let mut waits : Array (Array PWait) := Array.replicate wsyncs.size #[]
  for (qs, r) in wsyncs.zipIdx do
    if warps[r]! != 1 || qs.isEmpty then continue
    let si := base + slots.size
    let ks := qs.zipIdx.map fun (q, i) => (q, ((i + 1 : Nat) : Int))
    slots := slots.push { id := -1, count := 32, consistent := true,
                          roles := #[{ role := r, arrivals := ks.map fun (q, k) => (q, 32 * k), threads := 32,
                                       syncOnly := true, ops := qs.map fun _ => (32, true), syncs := qs }] }
    waits := waits.set! r (ks.map fun (q, k) => ((q, true, si, k, #[]) : PWait))
  return (slots, waits)

/-- The shared view of cluster `cl` (its roles `croles`, `cl.roles`) with its P1 ledger `L`
(`kroles`: the kernel's roles; `ctaThreads`: the KIR's `cta_threads`): its named barriers (and the
warp syncs of each role of one warp as an exact named barrier of its own, `warpSlots`), its
waits, and the sound and lock closures of the roles `wanted` asks for, with the `all` credit of
the arrives `everyAt` names (`saturate`) and the arrivals that may precede a wait's return also on
the slots `keep` names (`mergedWaits`; the lock reading's waits never need them); `ref`: the
closures by the reference (`closures`). -/
def Core.build (cl : ClusterTrace) (croles : Array RoleTrace) (L : Array SlotLedger) (kroles : Array Role)
    (ctaThreads : Option Nat) (everyAt : Nat → Nat → Bool) (keep : SlotLedger → Bool) (wanted : Array Bool)
    (ref : Bool := false) : Core :=
  let nr := max 1 kroles.size
  let n := croles.size
  let (named, nwaits) := namedOf croles nr
  let exact := named.map (·.exact ctaThreads)
  let sizes := croles.map (·.events.size)
  let wsyncs := croles.map fun rt => Id.run do
    let mut out : Array Nat := #[]
    for p in [0:rt.events.size] do
      if (rt.events[p]?.map (·.ev)).any (· matches .warpSync) then out := out.push p
    return out
  -- the closures see the warp syncs of one-warp roles as named slots of their own
  let (wslots, wwaits) := warpSlots wsyncs ((Array.range n).map fun g => (kroles[g % nr]?.map (·.warps)).getD 0)
    named.size
  let nwaits := (nwaits.zip wwaits).map fun (a, b) => a ++ b
  let (named', exact') := (named ++ wslots, exact ++ wslots.map fun _ => true)
  let mbar := waitBounds L n (·.minPhase)
  -- the arrivals that may precede a wait's return, on a slot with several arriving roles also
  -- bounded by the bytes its phase needs (Ledger.lean module doc, "Bytes carry order": a peer's
  -- release of round k + 1 follows the landing of round k + 1's bytes, issued only after the
  -- wait for round k returned), as the P1 ledger kept them (`keptMay`); on the slots only
  -- `keep` adds, by arrivals alone
  let waits := mergedWaits L sizes nwaits mbar keep (known := some (keptMay L).get)
  let proven := L.map (·.landersProven)
  -- (the closures' arrivals bisected as scalars, `ArrIx`; the reference's as `RoleSlot.arrivals`)
  let ai := if ref then none else some (ArrIx.of L)
  { pid := cl.cid, roles := croles, ledger := L, named, exact, waits, ws := WaitsBySlot.of mbar, ix := L.map (·.txIndex),
    proven, sizes, wsyncs, blocked := blockedWaits L, firstBlocked := firstBlockedOf L sizes,
    sound := closures named' exact' L everyAt proven (whoAt croles) waits false wanted ref ai,
    lock := Thunk.mk fun _ =>
      closures named' exact' L everyAt proven (whoAt croles) (mergedWaits L sizes nwaits (waitBounds L n (·.lockPhase))) true
        wanted ref ai }

/-- The P1-2 view of cluster `cl` with its P1 ledger `L` (`kroles`: the kernel's roles; `ref`: the
closures by the reference). -/
def build (cl : ClusterTrace) (L : Array SlotLedger) (kroles : Array Role) (ctaThreads : Option Nat)
    (ref : Bool := false) : Ctx :=
  let nr := max 1 kroles.size
  let croles := cl.roles nr
  let n := croles.size
  let every := (Array.range n).map fun g => (kroles[g % nr]?.map everyThread).getD false
  let (stores, writes) := accessesOf croles nr
  let wanted := Id.run do
    let mut out := Array.replicate n false
    for x in stores do out := out.set! x.role true
    for x in writes do out := out.set! x.role true
    return out
  let anyEvery := anyEveryOf croles every
  -- the arrivals that may precede a return also where a role with `every` arrives arrives
  -- alone (`saturate`)
  let core := Core.build cl croles L kroles ctaThreads (everyAt croles every)
    (fun l => l.roles.any fun rs => !rs.arrivals.isEmpty && anyEvery[rs.role]!) wanted ref
  { core with every, stores, writes }

/-! ## Pairs -/

/-- Whether write `x` is surely, maybe or surely not executed by the thread that issued `s`
(a warp-synchronizing write of `s`'s warp: `lanes`, every lane, the issuer's included;
another fixed lane of `s`'s warp: `otherLane`). -/
inductive Same where
  | sure | maybe | no | lanes | otherLane
  deriving BEq, Inhabited

def same (s : Store) (x : Write) : Same :=
  if s.role != x.role || s.who.warp != x.who.warp then .no
  else if x.sync then .lanes
  else match s.who.lane, x.who.lane with
    | some a, some b => if a == b then .sure else .otherLane
    | none, none => .sure
    | _, _ => .maybe

def overlaps (lo hi : Int) (rs : Array (Int × Int)) : Bool :=
  rs.any fun (a, b) => max lo a < min hi b

/-- `x` conflicts with `s`: a write of `s`'s shared-memory source bytes in `s`'s CTA, or of the
tensormap `s` reads. -/
def conflicts (s : Store) (x : Write) : Bool :=
  if x.tmap then
    match s.tmap with
    | some (base, a) => base == x.sym && overlaps a (a + 128) x.ranges
    | none => false
  else x.cta == s.cta && x.sym == s.sym && overlaps s.lo s.hi x.ranges

/-- A warp sync of role `r` lies strictly between positions `lo` and `hi`. -/
def Core.warpSyncBetween (C : Core) (r lo hi : Nat) : Bool :=
  let qs := C.wsyncs[r]!
  let i := searchFirst qs (· > lo)
  i < qs.size && qs[i]! < hi

/-- A warp sync of role `r` lies strictly between positions `lo` and `hi`. -/
def Ctx.warpSyncBetween (C : Ctx) (r lo hi : Nat) : Bool := C.toCore.warpSyncBetween r lo hi

/-- `s` completes before `x`: its completing wait happened in every thread executing `x`
(`bx`: the closure before `x`; `sm`: `same s x`), or in its issuer, which passed an arrive after
it (`Hb.passed`, KIR change 46), or `x` runs in the issuer's warp after a warp sync that follows
the wait (module doc, "Warp syncs"). -/
def completesBefore (C : Ctx) (bx : Hb) (sm : Same) (s : Store) (x : Write) : Bool :=
  s.done < C.sizes[s.role]! && (bx.all[s.role]! > s.done || bx.passed s.role s.who s.done ||
    (sm == .sure && s.done < x.pos) || (sm != .no && C.warpSyncBetween s.role s.done x.pos))

/-- `x` is issued before `s` (`bs`: the closure before `s`; `sm`: `same s x`), counting the
issuer's own program order as `Same` allows, and a warp sync of the issuer's warp between
them. -/
def issuedBeforeWith (C : Ctx) (bs : Hb) (sm : Same) (s : Store) (x : Write) : Bool :=
  bs.all[x.role]! > x.pos || ((sm == .sure || sm == .lanes) && x.pos < s.pos) ||
    (sm != .no && C.warpSyncBetween s.role x.pos s.pos)

/-- `x` is issued before `s` under the closures `H`, counting the issuer's own program order
as `Same` allows. -/
def issuedBefore (C : Ctx) (H : Array (Array Hb)) (s : Store) (x : Write) : Bool :=
  issuedBeforeWith C (before C H s.role s.pos) (same s x) s x

/-- The ledger slot of the landing of the write at position `pos` of role `role` that names slot
`slot`, and the position of its load: the first transaction event of the role on that slot after
it, with only events `between` admits between (P1-2: global accesses only; module doc,
"Landings") or other landings on that slot (the messages of one Triton TMA block, whose one
`tma_load` carries the block's bytes after its last message); none if it names no slot or no
such load. -/
def Core.landingLoad (C : Core) (role pos : Nat) (slot : Option Slot)
    (between : Ev → Bool := fun e => match e with
      | .gload _ _ => true | .tmaWrap _ _ _ _ ev => ev == "gload" | _ => false) : Option (Nat × Nat) := Id.run do
  let some sl := slot | return none
  let some si := C.ledger.findIdx? fun l => l.slot.key == sl.key
    | return none
  let L := C.ledger[si]!
  let some rs := L.roles.find? (·.role == role) | return none
  -- the first load after `pos` (in a landing run, its first landing after `pos`)
  let some t := rs.tx.find? fun t => t.load && t.pos + t.count - 1 > pos | return none
  let q := max t.pos (pos + 1)
  let evs := (C.roles[role]?.map (·.events)).getD #[]
  let sameSlot (e : Ev) : Bool := match e with
    | .smemWrite _ _ true _ _ _ (some s) _ _ _ => s == sl
    | _ => false
  let ok := (List.range (q - pos - 1)).all fun d =>
    match evs[pos + 1 + d]? with
    | some e => between e.ev || sameSlot e.ev
    | none => false
  return if ok then some (si, q) else none

/-- The ledger slot of the landing `x` and the position of its load: the first transaction
event of `x`'s role on `x`'s slot after it, with only global accesses and other landings on that
slot between (module doc, "Landings"); none if `x` names no slot or no such load. -/
def landingLoad (C : Ctx) (x : Write) : Option (Nat × Nat) := C.toCore.landingLoad x.role x.pos x.slot

/-- The wait at position `p` of role `r` on ledger slot `si`, with phase bound `k`, shows the
loads that may land before its return complete (module doc, "Landings"): `returnCuts` of its
return, and whether the loads before those cuts bring no more bytes than phases 1..k surely
hold. -/
def Core.landingWait (C : Core) (si r p : Nat) (k : Int) : Array Nat × Bool :=
  let L := C.ledger[si]!
  let cuts := returnCuts C.ledger C.ws C.sizes r p
  (cuts, 0 < k && L.landedBefore C.ix[si]! cuts ≤ bytesIn L C.ix[si]! k)

/-- `Core.landingWait` of P1-2's view. -/
def landingWait (C : Ctx) (si r p : Nat) (k : Int) : Array Nat × Bool := C.toCore.landingWait si r p k

/-- The waits on ledger slot `si` that the landing test before a point tries (`hb`: the closure
before the point): per role, its last wait on the slot that surely returned before the point, as
(role, position, phase bound). -/
def Core.landingWaits (C : Core) (si : Nat) (hb : Hb) : Array (Nat × Nat × Int) := Id.run do
  let mut out := #[]
  for r in [0:C.ws.size] do
    for (s', xs) in C.ws[r]! do
      if s' != si then continue
      if let some (p, k) := (xs.filter fun (p, _) => p < hb.done[r]!).back? then
        out := out.push (r, p, k)
  return out

/-- `Core.landingWaits` of P1-2's view (`hb`: the closure before the store). -/
def landingWaits (C : Ctx) (si : Nat) (hb : Hb) : Array (Nat × Nat × Int) := C.toCore.landingWaits si hb

/-- The landing whose load is at position `t` of role `xrole` on ledger slot `si` completed before
a wait on that slot returned for phase `k` (P1-3's landing test, ProxyFence.lean `shownBy`): a
lander's landing of bytes on a slot whose lander attribution is proven, put in a phase up to `k`
(the phase completed only after every landing put in it landed). -/
def Core.landedByPhase (C : Core) (si t xrole : Nat) (k : Int) : Bool :=
  let L := C.ledger[si]!
  C.proven[si]! && (L.roles.find? (·.role == xrole)).any fun rs =>
    rs.lander && (rs.tx.find? (·.pos == t)).any fun x => x.load && 0 < x.bytes && L.landingPhase x ≤ k

/-- The phase that landing is put in, if `Core.landedByPhase` can show it (on a proven slot, a
lander's landing of bytes): `C.landedByPhase si t xrole k` is `(C.landingPhaseOf si t xrole).any
(· ≤ k)`, without scanning the slot's records for each `k`. -/
def Core.landingPhaseOf (C : Core) (si t xrole : Nat) : Option Int := Id.run do
  let L := C.ledger[si]!
  if !C.proven[si]! then return none
  let some rs := L.roles.find? (·.role == xrole) | return none
  if !rs.lander then return none
  let some x := rs.tx.find? (·.pos == t) | return none
  return if x.load && 0 < x.bytes then some (L.landingPhase x) else none

/-- The landing of role `xrole` whose load is `load` (`Core.landingLoad`) completed before the
point at position `q` of role `r` under the closures `H` (module doc, "Landings"): its load may
land before the return of a wait on that slot that surely returned before the point (the last
such wait of each role is tried), and the loads that may land before that return bring no more
bytes than its phase bound surely needs (`landingWait`). -/
def Core.landedAt (C : Core) (H : Array (Array Hb)) (r q xrole : Nat) (load : Option (Nat × Nat)) : Bool := Id.run do
  let some (si, t) := load | return false
  for (r', p, k) in C.landingWaits si (C.before H r q) do
    let (cuts, bytes) := C.landingWait si r' p k
    if t < cuts[xrole]! && bytes then
      return true
  return false

/-- The landing `x` completed before `s` is issued under the closures `H` (`Core.landedAt` at the
store). -/
def landed (C : Ctx) (H : Array (Array Hb)) (s : Store) (x : Write) : Bool :=
  C.toCore.landedAt H s.role s.pos x.role (landingLoad C x)

/-- `s` and `x` are ordered under the closures `H` (module doc), counting the issuer's own
program order as `Same` allows. -/
def ordered (C : Ctx) (H : Array (Array Hb)) (s : Store) (x : Write) : Bool :=
  -- s completes before x, or x happens before s is issued (an asynchronous write: its
  -- landing, `landed`)
  completesBefore C (before C H x.role x.pos) (same s x) s x ||
    (!x.async && issuedBefore C H s x) || (x.async && landed C H s x)

/-- The issuer's own program order might order the pair, which the KIR cannot pin down (U2):
the write may be the issuer's (`maybe`), or it is another lane's of the issuer's warp, which a
warp-synchronizing instruction the KIR does not keep (`shfl.sync`, `vote.sync`, ...) may order
as a warp sync does (`otherLane`). -/
def maybeOrdered (C : Ctx) (s : Store) (x : Write) : Bool :=
  match same s x with
  | .maybe | .otherLane => (s.done < C.sizes[s.role]! && s.done < x.pos) || x.pos < s.pos
  | .lanes => s.done < C.sizes[s.role]! && s.done < x.pos
  | _ => false

inductive PairKind where
  /-- F1 / F2: unordered even in the lock reading. -/
  | fail
  /-- U1: ordered only in the lock reading. -/
  | lockOnly
  /-- U2: unordered in the lock reading, but maybe ordered by the issuer's own program order
  (for another lane's write: by a warp-synchronizing instruction the KIR does not keep). -/
  | maybeSame
  /-- U3: an asynchronous write issued before the store (sound reading) that may land after
  the store reads: its landing is not known to precede the store's issue (`landed`). -/
  | landing
  /-- U4: unordered in the lock reading, but the store or the write follows a wait the
  ledger finds blocked in its role (`Ctx.firstBlocked`): in the lockstep model it never runs. -/
  | blocked
  deriving BEq, Inhabited

/-- The kind of an unordered conflicting pair (`PairKind`). -/
def pairKind (C : Ctx) (s : Store) (x : Write) : PairKind :=
  if x.async && issuedBefore C C.sound s x then .landing
  else if ordered C C.lock.get s x then .lockOnly
  else if x.async && issuedBefore C C.lock.get s x then .landing
  else if maybeOrdered C s x then .maybeSame
  else if s.pos > C.firstBlocked[s.role]! || x.pos > C.firstBlocked[x.role]! then .blocked
  else .fail

/-- Per symbol, the union `[lo, hi)` of the byte ranges `xs` (symbol, lo, hi). -/
def unionBySym (xs : Array (String × Int × Int)) : Array (String × Int × Int) :=
  xs.foldl (init := #[]) fun acc (sym, lo, hi) =>
    match acc.findIdx? (·.1 == sym) with
    | some j => acc.modify j fun (s', a, b) => (s', min a lo, max b hi)
    | none => acc.push (sym, lo, hi)

def Same.index : Same → Nat
  | .sure => 0 | .maybe => 1 | .no => 2 | .lanes => 3 | .otherLane => 4

/-- The conflicting pairs not ordered in the sound reading, (store, write, kind), by store
then write: the pairs with `conflicts s x && !ordered C C.sound s x`, found without trying
every pair. The stores of one role and issuing thread form a group, in program order, on
which `same s x` is constant for a write `x`. On a group, the stores that complete before `x`
(`completesBefore`) are a prefix: `Store.done` does not decrease in program order (a wait
that completes a store's group completes every earlier group of its thread; a warp sync
after a store's wait follows every earlier store's). For a non-asynchronous `x`, those `x` is
issued before (`issuedBeforeWith`) are a suffix: the closure before a point grows with the
point (`closures`), and a warp sync before a store precedes every later one. So only the
stores between the two bounds are tried. The writes come role by role in program order, and
both bounds only grow with the write's position (a later write has a larger closure before
it and more warp syncs before it, and fewer stores are issued after it), so they are cursors
per group and `same` value, reset at each role; a
group none of whose stores can conflict with `x` (its CTA, symbols and byte ranges, or its
tensormaps) is skipped. A landing tries every store after the prefix, its `landed` test
sharing the cuts of each wait it tries (`landingWait`) over all pairs. -/
def pairs (C : Ctx) (m : ArrayMap := .seq) : Array (Nat × Nat × PairKind) := Id.run do
  let H := C.sound
  let mut keys : Array (Nat × Who) := #[]
  let mut groups : Array (Array Nat) := #[]
  for (s, i) in C.stores.zipIdx do
    match keys.findIdx? (· == (s.role, s.who)) with
    | some g => groups := groups.modify g (·.push i)
    | none =>
      keys := keys.push (s.role, s.who)
      groups := groups.push #[i]
  let bs : Array Hb := C.stores.map fun s => before C H s.role s.pos
  -- per group: its CTA, the union of its sources per symbol, of its tensormaps per buffer
  let gcta : Array Nat := groups.map fun g => C.stores[g[0]!]!.cta
  let gsrc : Array (Array (String × Int × Int)) :=
    groups.map fun g => unionBySym (g.map fun i => let s := C.stores[i]!; (s.sym, s.lo, s.hi))
  let gtm : Array (Array (String × Int × Int)) :=
    groups.map fun g => unionBySym (g.filterMap fun i => (C.stores[i]!.tmap).map fun (b, a) => (b, a, a + 128))
  let may (gi : Nat) (x : Write) : Bool :=
    if x.tmap then gtm[gi]!.any fun (b, lo, hi) => b == x.sym && overlaps lo hi x.ranges
    else gcta[gi]! == x.cta && gsrc[gi]!.any fun (sym, lo, hi) => sym == x.sym && overlaps lo hi x.ranges
  -- every group's sources per CTA and symbol, and tensormaps per buffer, in one hull: a write
  -- outside them is outside every group's (`may`), and is skipped (most writes of a large kernel)
  let allSrc : Array (Nat × String × Int × Int) := (gcta.zip gsrc).foldl (init := #[]) fun acc (c, ss) =>
    ss.foldl (init := acc) fun acc (sym, lo, hi) =>
      match acc.findIdx? fun (c', s', _, _) => c' == c && s' == sym with
      | some k => acc.modify k fun (c', s', a, b) => (c', s', min a lo, max b hi)
      | none => acc.push (c, sym, lo, hi)
  let allTm : Array (String × Int × Int) := unionBySym gtm.flatten
  let anyMay (x : Write) : Bool :=
    if x.tmap then allTm.any fun (b, lo, hi) => b == x.sym && overlaps lo hi x.ranges
    else allSrc.any fun (c, sym, lo, hi) => c == x.cta && sym == x.sym && overlaps lo hi x.ranges
  -- the writes `anyMay` lets through, then those in at most 64 chunks of consecutive ones, each
  -- from fresh cursors (a cursor only grows within a role, from where the search before it stopped
  -- or from the role's start alike); both mapped by `m` (in parallel in a large cluster,
  -- `ArrayMap.forCluster`). The pairs' kinds after the chunks: `pairKind` reads the lockstep
  -- closures (`C.lock`), a thunk that the chunks would wait on together, every one but the one
  -- computing it spinning.
  let fresh : Array (Nat × Nat) := Array.replicate (5 * groups.size) (0, 0)
  let nw := C.writes.size
  let parts := min 64 nw
  let cands : Array Nat := (m.run (fun t => ((Array.range ((t + 1) * nw / parts - t * nw / parts)).map
    (t * nw / parts + ·)).filter fun j => anyMay C.writes[j]!) (Array.range parts)).flatten
  let nc := cands.size
  let nch := min 64 nc
  let chunk (t : Nat) : Array (Nat × Nat) := Id.run do
    let mut cur := fresh
    let mut role := C.roles.size
    let mut wk := 0
    let mut memo : Std.HashMap (Nat × Nat) (Array Nat × Bool) := {}
    let mut out : Array (Nat × Nat) := #[]
    for q in [t * nc / nch:(t + 1) * nc / nch] do
      let j := cands[q]!
      let x := C.writes[j]!
      if x.role != role then
        role := x.role
        cur := fresh
        wk := 0
      -- the closure before x (`before`): after the role's waits before it
      let ws := C.waits[x.role]!
      while wk < ws.size && ws[wk]!.1 < x.pos do
        wk := wk + 1
      let bx := H[x.role]![wk]!
      let load := if x.async then landingLoad C x else none
      for gi in [0:groups.size] do
        if !may gi x then continue
        let g := groups[gi]!
        let sm := same C.stores[g[0]!]! x
        let ci := 5 * gi + sm.index
        let (lo0, hi0) := cur[ci]!
        let mut lo := lo0
        while lo < g.size && completesBefore C bx sm C.stores[g[lo]!]! x do
          lo := lo + 1
        let mut hi := hi0
        while hi < g.size && !issuedBeforeWith C bs[g[hi]!]! sm C.stores[g[hi]!]! x do
          hi := hi + 1
        cur := cur.set! ci (lo, hi)
        let last := if x.async then g.size else hi
        for k in [lo:last] do
          let i := g[k]!
          let s := C.stores[i]!
          if !conflicts s x then continue
          -- `ordered C H s x`: the prefix and suffix are out of [lo, last); a landing's test
          let mut ord := false
          if let some (si, t) := load then
            for (r, p, kb) in landingWaits C si bs[i]! do
              let w ← match memo.get? (r, p) with
                | some w => pure w
                | none =>
                  let w := landingWait C si r p kb
                  memo := memo.insert (r, p) w
                  pure w
              if t < w.1[x.role]! && w.2 then
                ord := true
                break
          if !ord then
            out := out.push (i, j)
    return out
  let out := (m.run chunk (Array.range nch)).flatten.map fun (i, j) =>
    (i, j, pairKind C C.stores[i]! C.writes[j]!)
  return out.qsort fun a b => a.1 < b.1 || (a.1 == b.1 && a.2.1 < b.2.1)

/-- `pairs` gives the same with every `ArrayMap`. -/
theorem pairs_arrayMap (C : Ctx) (m : ArrayMap) : pairs C m = pairs C := by
  rw [Subsingleton.elim m ArrayMap.seq]

/-- What the tensormap pairs of two clusters read of a cluster (`crossPairs`): its coordinates,
its roles' first blocked waits, its stores that read a tensormap and its tensormap writes (few),
each in order. -/
structure TmInfo where
  pid : Nat × Nat × Nat
  firstBlocked : Array Nat
  stores : Array Store
  writes : Array Write
  deriving Inhabited

def TmInfo.of (C : Ctx) : TmInfo :=
  { pid := C.pid, firstBlocked := C.firstBlocked, stores := C.stores.filter (·.tmap.isSome),
    writes := C.writes.filter (·.tmap) }

/-- The tensormap pairs of two clusters (no happens-before across clusters), from each cluster's
stores that read a tensormap and its tensormap writes (`TmInfo`): (cluster, its store, other
cluster, its write), indexes into `TmInfo.stores` and `TmInfo.writes`. -/
def crossPairs (Ts : Array TmInfo) : Array (Nat × Nat × Nat × Nat) := Id.run do
  let mut out := #[]
  for (C, a) in Ts.zipIdx do
    for (s, i) in C.stores.zipIdx do
      for (D, b) in Ts.zipIdx do
        if a != b then
          for (x, j) in D.writes.zipIdx do
            if conflicts s x then out := out.push (a, i, b, j)
  return out

/-! ## Decision -/

/-- The P1-2 view of every complete cluster, the clusters in parallel tasks (`ref`: the closures
by the reference). -/
def ctxs (r : Run) (Ls : Ledgers) (ref : Bool := false) : Array Ctx :=
  let kroles := r.host.kernel.roles.toArray
  parMap (fun x => build x.1 x.2.2 kroles r.host.kernel.cta_threads ref) (r.clusters.zip Ls)

/-- Cluster `C`'s part of P1-2: every conflicting pair is ordered in the sound reading and no
store's bytes meet a run of its `misses` (U5). -/
def ctxOk (C : Ctx) : Bool := (pairs C).isEmpty && C.stores.all (·.meets.isEmpty)

/-- In every cluster of `Cs` every conflicting pair is ordered in the sound reading and no
store's bytes meet a run of its `misses` (U5), and no tensormap a store of one cluster reads is
written by another cluster. -/
def HoldsOn (Cs : Array Ctx) : Prop :=
  (∀ c ∈ Cs, ctxOk c = true) ∧ (crossPairs (Cs.map TmInfo.of)).isEmpty = true

instance (Cs : Array Ctx) : Decidable (HoldsOn Cs) := by unfold HoldsOn; infer_instance

/-- P1-2 on one run, over its complete clusters and P1 ledgers. -/
def Holds (r : Run) : Prop := HoldsOn (ctxs r r.ledgersP1)

instance (r : Run) : Decidable (Holds r) := by unfold Holds; infer_instance


/-! ## Counterexamples and notes -/

def Store.describe (h : Host) (pid : Nat × Nat × Nat) (s : Store) : String :=
  let tm := match s.tmap with
    | some (b, a) => s!" and the tensormap at {b}+{a}"
    | none => ""
  s!"{kindName s.kind} at {s.loc} (role {h.gRoleName pid s.role}, {whoName s.who}) reading {s.sym}[{s.lo}, {s.hi}){tm}"

def Write.describe (h : Host) (pid : Nat × Nat × Nat) (x : Write) : String :=
  let who := if x.sync then s!"every lane of warp {x.who.warp}" else whoName x.who
  let rs := (x.ranges.toList.take 2).map fun (a, b) => s!"[{a}, {b})"
  let what := if x.tmap then s!"writes the tensormap at {x.sym}+{(x.ranges[0]?.map (·.1)).getD 0}"
    else if x.async then s!"lands in {x.sym} {" ".intercalate rs}{if x.ranges.size > 2 then s!" ... ({x.ranges.size} ranges)" else ""}"
    else s!"writes {x.sym} {" ".intercalate rs}{if x.ranges.size > 2 then s!" ... ({x.ranges.size} ranges)" else ""}"
  s!"the write at {x.loc} (role {h.gRoleName pid x.role}, {who}) {what}"

/-- Why neither direction is ordered under `H`. -/
def whyNot (h : Host) (C : Ctx) (H : Array (Array Hb)) (s : Store) (x : Write) : String :=
  let rs := h.gRoleName C.pid s.role
  let comp := if s.done < C.sizes[s.role]! then
      s!"it completes at the wait at {locAt C.roles s.role s.done}, which is not surely before the write in every thread executing it"
    else s!"no cp.async.bulk.wait_group of {rs} completes it"
  let a := (before C H s.role s.pos).all[x.role]!
  let prior := if a = 0 then "none" else s!"at {locAt C.roles x.role (a - 1)}"
  s!"{comp}; the latest event of role {h.gRoleName C.pid x.role} surely before the store in every thread is {prior}"

def pairIssue (h : Host) (C : Ctx) (i j : Nat) (k : PairKind) (extra : Nat) : Issue :=
  let s := C.stores[i]!
  let x := C.writes[j]!
  let spec := if x.tmap then "F2" else "F1"
  let more := if extra = 0 then "" else s!" ({extra} more pair(s) at these two lines in this {if h.csize ≤ 1 then "CTA" else "cluster"})"
  let msg := match k with
    | .fail => s!"{spec}: {x.describe h C.pid} while the {s.describe h C.pid} may still read it: unordered, even under the lockstep reading ({whyNot h C C.lock.get s x})"
    | .lockOnly => s!"{x.describe h C.pid} and the {s.describe h C.pid}: ordered only under the lockstep reading (the ledger's lockstep contents, or mbarrier arrivals taken as every thread's), not by sound happens-before ({whyNot h C C.sound s x})"
    | .maybeSame => if same s x == .otherLane then
        s!"{x.describe h C.pid} and the {s.describe h C.pid}: ordered only if a warp-synchronizing instruction of their warp that the KIR does not keep (such as shfl.sync; it keeps bar.warp.sync and elect.sync) orders the write with the store's issuing thread (another lane of its warp)"
      else s!"{x.describe h C.pid} and the {s.describe h C.pid}: ordered only if the store's issuing thread itself executes the write in program order, which the KIR does not pin down (an elected lane and a fixed lane of one warp, or a warp-collective write after the completing wait)"
    | .landing => s!"{x.describe h C.pid} and the {s.describe h C.pid}: the asynchronous copy is issued before the store, but may land after the store reads (its mbarrier's bytes do not show it complete before the store is issued)"
    | .blocked => s!"{x.describe h C.pid} and the {s.describe h C.pid}: unordered even under the lockstep reading, but {if s.pos > C.firstBlocked[s.role]! then "the store" else "the write"} follows a wait the P1 ledger finds blocked (it never returns in the lockstep model: P0-2), so the pair may never run"
  -- an undecided pair is no counterexample, also beside certain ones (a FAIL's lines)
  let tag := if k == .fail then "" else "not decided on this input: "
  { loc := x.loc, context := s!"{ctxName h C.pid} roles {h.gRoleName C.pid s.role} / {h.gRoleName C.pid x.role}", msg := tag ++ msg ++ more }

/-- U5: one `not decided` line per (store line, run) of the stores of `C` whose bytes meet a run
of their KIR `misses` (`Store.meets`), with the number of the others. -/
def metIssues (h : Host) (C : Ctx) : Array Issue := Id.run do
  -- (store line, run, the first such store, the others)
  let mut keys : Array (Loc × ByteRun × Nat × Nat) := #[]
  for (s, i) in C.stores.zipIdx do
    for m in s.meets do
      match keys.findIdx? fun (l, m', _, _) => l == s.loc && m' == m with
      | some t => keys := keys.modify t fun (l, m', i', e) => (l, m', i', e + 1)
      | none => keys := keys.push (s.loc, m, i, 0)
  return keys.map fun (_, m, i, e) =>
    let s := C.stores[i]!
    let more := if e = 0 then "" else s!" ({e} more store(s) at this line in this {if h.csize ≤ 1 then "CTA" else "cluster"})"
    { loc := s.loc, context := s!"{ctxName h C.pid} role {h.gRoleName C.pid s.role}",
      msg := s!"not decided on this input: the {s.describe h C.pid} meets {s.sym} [{m.lo}, {m.hi}), bytes written outside the P1-2 events ({m.what}): their order with the store's read is not modeled{more}" }

/-- Pairs of kind `k`, one line per distinct (write line, store line) with a count. -/
def pairIssues (h : Host) (C : Ctx) (ps : Array (Nat × Nat × PairKind)) (k : PairKind) : Array Issue :=
  groupPairs ps k (fun i j => (C.writes[j]!.loc, C.stores[i]!.loc)) fun i j e => pairIssue h C i j k e

structure P2Out where
  issues : Array Issue
  notes : Array Issue
  /-- Some issue is a certain counterexample. -/
  certain : Bool
  stores : Nat
  writes : Nat
  pairs : Nat
  undecided : Nat
  /-- Stores whose bytes meet a run of their `misses` (U5). -/
  met : Nat
  named : Nat
  inconsistent : Array Int
  blocked : Nat

/-- What P1-2's decision and report keep of one cluster (`summarize`): its decision (`ctxOk`),
its part of the report and what the tensormap pairs of two clusters read of it (`TmInfo`),
computed while its view (`Ctx`, which holds every write of its traces) is at hand, so that the
clusters' views are not all held at once (`withPairs`). -/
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
  stores : Nat
  writes : Nat
  pairs : Nat
  named : Nat
  inconsistent : Array Int
  blocked : Nat
  tm : TmInfo
  deriving Inhabited

/-- Cluster `C`'s decision and part of the report from its pairs `ps` (`pairs`). -/
def summarize (h : Host) (C : Ctx) (ps : Array (Nat × Nat × PairKind)) : Out :=
  let fails := pairIssues h C ps .fail
  let (why, und) := failsUndecided h C.pid C.named C.exact C.ledger fails
    "the lockstep reading the pairs below are judged under is one round's, not a fixpoint's"
  -- N1: stores never completed; N2: blocked waits
  let never := C.stores.filterMap fun s =>
    if s.done ≥ C.sizes[s.role]! then
      some { loc := s.loc, context := s!"{ctxName h C.pid} role {h.gRoleName C.pid s.role}",
             msg := s!"the {s.describe h C.pid} is never completed by a cp.async.bulk.wait_group of its issuing thread before its role ends" }
    else none
  { ok := ps.isEmpty && C.stores.all (·.meets.isEmpty), fails, why, und,
    undec := pairIssues h C ps .lockOnly ++ pairIssues h C ps .maybeSame ++ pairIssues h C ps .landing ++
      pairIssues h C ps .blocked ++ metIssues h C,
    undecided := (ps.filter (·.2.2 != .fail)).size, met := (C.stores.filter (!·.meets.isEmpty)).size,
    notes := never ++ blockedNote h C.pid C.blocked "P1-2",
    stores := C.stores.size, writes := C.writes.size, pairs := ps.size, named := C.named.size,
    inconsistent := twoCounts C.named C.exact, blocked := C.blocked.size, tm := TmInfo.of C }

/-- Cluster `c`'s decision and part of the report (`summarize`) from its view (`build`, as `ctxs`
builds it) with its P1 ledger `L` and its pairs (`pairs`); the decision's fields given here as
well, so that `holdsOnB_eq` reads them without `summarize`. -/
def outOf (h : Host) (kroles : Array Role) (cta : Option Nat) (c : ClusterTrace) (L : Array SlotLedger)
    (m : ArrayMap := .seq) : Out :=
  let C := build c L kroles cta
  let ps := pairs C m
  let o := summarize h C ps
  -- (`ctxOk C`, from the pairs searched once)
  { o with ok := ps.isEmpty && C.stores.all (·.meets.isEmpty), tm := TmInfo.of C }

theorem outOf_ok (h : Host) (kroles : Array Role) (cta : Option Nat) (c : ClusterTrace) (L : Array SlotLedger)
    (m : ArrayMap) : (outOf h kroles cta c L m).ok = ctxOk (build c L kroles cta) := by
  simp only [outOf, ctxOk, pairs_arrayMap]

theorem outOf_tm (h : Host) (kroles : Array Role) (cta : Option Nat) (c : ClusterTrace) (L : Array SlotLedger)
    (m : ArrayMap) : (outOf h kroles cta c L m).tm = TmInfo.of (build c L kroles cta) := by
  simp only [outOf]

/-- How `withPairs` maps the chunks of a cluster's pair search (`pairs`): in parallel only where the
cluster holds at least half of the run's events. With several clusters of comparable size their
own tasks keep the threads busy, and chunk tasks only add the cost of sharing the cluster's view
between threads. -/
def pairsMap (total : Nat) (c : ClusterTrace) : ArrayMap :=
  if 2 * c.events ≥ total then .par else .seq

/-- Every complete cluster's decision and part of the report (`outOf`), the clusters in parallel,
each letting go of its view once summarized; the decision and the report (`analyze.analyzeWith`)
share them (`holdsOnB_eq`). -/
def withPairs (r : Run) (Ls : Ledgers) : Array Out :=
  let kroles := r.host.kernel.roles.toArray
  let total := r.clusters.foldl (· + ·.events) 0
  parMap (fun x => outOf r.host kroles r.host.kernel.cta_threads x.1 x.2.2 (pairsMap total x.1)) (r.clusters.zip Ls)

/-- `decide (HoldsOn (ctxs r Ls))` from `withPairs r Ls` (`holdsOnB_eq`). -/
def holdsOnB (os : Array Out) : Bool := os.all (·.ok) && (crossPairs (os.map (·.tm))).isEmpty

theorem holdsOnB_eq (r : Run) (Ls : Ledgers) : holdsOnB (withPairs r Ls) = decide (HoldsOn (ctxs r Ls)) := by
  have hok : (withPairs r Ls).all (·.ok) = (ctxs r Ls).all ctxOk := by
    unfold withPairs ctxs
    simp only [parMap_eq, Array.all_map, Function.comp_def, outOf_ok]
  have htm : (withPairs r Ls).map (·.tm) = (ctxs r Ls).map TmInfo.of := by
    unfold withPairs ctxs
    simp only [parMap_eq, Array.map_map, Function.comp_def, outOf_tm]
  unfold holdsOnB
  rw [hok, htm, Bool.eq_iff_iff, decide_eq_true_iff]
  unfold HoldsOn
  rw [Bool.and_eq_true, Array.all_eq_true']

/-- P1-2's verdict lines and notes on run `r` with its P1 ledgers `Ls` (module doc): a
stopped-trace line, then per cluster its certain F1/F2 lines (or, with a named barrier used
with two counts that is not chunk-exact or a ledger that does not converge, a `not decided`
line and them), the
cross-cluster F2 lines, then the U1-U5 lines (each a `not decided` line), after a
`not decided` head line if nothing is certain. -/
def analyze (r : Run) (Ls : Ledgers) : P2Out :=
  analyzeWith r ((ctxs r Ls).map fun C => summarize r.host C (pairs C))
where
  /-- `analyze` from the clusters' decisions and parts of the report (`withPairs`, shared with
  the decision). -/
  analyzeWith (r : Run) (os : Array Out) : P2Out := Id.run do
  let h := r.host
  let mut issues : Array Issue := #[]
  let mut certain := false
  let mut undec : Array Issue := #[]
  let mut nund := 0
  let mut notes : Array Issue := #[]
  let mut nst := 0
  let mut nwr := 0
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
    nst := nst + o.stores
    nwr := nwr + o.writes
    npairs := npairs + o.pairs
    nnamed := nnamed + o.named
    incons := incons ++ o.inconsistent
    nblocked := nblocked + o.blocked
  -- tensormaps shared by two clusters: no happens-before at all (certain, but U4 after a
  -- blocked wait)
  let Ts := os.map (·.tm)
  for (a, i, b, j) in crossPairs Ts do
    let C := Ts[a]!
    let D := Ts[b]!
    let s := C.stores[i]!
    let x := D.writes[j]!
    npairs := npairs + 1
    let context := s!"{ctxName h C.pid} / {ctxName h D.pid}"
    let pair := s!"{x.describe h D.pid} (in {ctxName h D.pid}) while the {s.describe h C.pid} (in {ctxName h C.pid}) may still read it: no happens-before across clusters"
    if s.pos > C.firstBlocked[s.role]! || x.pos > D.firstBlocked[x.role]! then
      nund := nund + 1
      undec := undec.push { loc := x.loc, context,
                            msg := s!"not decided on this input: {pair}, but {if s.pos > C.firstBlocked[s.role]! then "the store" else "the write"} follows a wait the P1 ledger finds blocked (it never returns in the lockstep model: P0-2), so the pair may never run" }
    else
      certain := true
      issues := issues.push { loc := x.loc, context, msg := s!"F2: {pair}" }
  let unordered := s!"{nund} conflicting pair(s) of a bulk store and a write are ordered only under the lockstep reading or by a same-thread program order the KIR does not pin down"
  let metMsg := s!"{nmet} bulk store(s) read shared bytes written outside the P1-2 events, in an order with those writes the KIR does not give"
  issues := withUndecided issues certain undec <|
    if nmet = 0 then s!"{unordered}; P1-2 is proved only if sound happens-before orders every pair"
    else if nund = 0 then s!"{metMsg}; P1-2 is proved only if no store's source meets such bytes"
    else s!"{unordered}; {metMsg}; P1-2 is proved only if sound happens-before orders every pair and no store's source meets such bytes"
  return { issues := undecided r ++ issues, notes, certain, stores := nst, writes := nwr, pairs := npairs, undecided := nund,
           met := nmet, named := nnamed, inconsistent := incons, blocked := nblocked }

end KV.StoreReuse
