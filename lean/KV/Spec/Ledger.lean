/-
Copyright (c) Meta Platforms, Inc. and affiliates.

This source code is licensed under the MIT license found in the
LICENSE file in the root directory of this source tree.
-/

/-
Per-CTA barrier ledger: for every mbarrier slot touched in a CTA, what P0-2 and P0-4 are
stated over: arrivals, per role its waits with the phase each one synchronizes with, the
lockstep phase contents, and the transaction bytes per phase.

Phases. Phase k of a slot completes when its arrivals reach k x count and, on a slot with
transaction bytes, the bytes of the phase have landed. A wait with parity p returns once
the number of completed phases has parity 1-p. A role's first wait on a slot synchronizes
with phase 1 (parity 0, consumer convention) or phase 0 (parity 1, producer convention: it
passes on the fresh barrier). A wait whose parity differs from the role's previous wait on
the slot moves to the next phase. A wait that repeats the previous parity (previous phase
c) is
* a re-check of phase c if phase c+1 cannot complete before the wait runs (too few
  arrivals may precede it);
* a skip to phase c+2 if phase c+1 surely completed before the wait runs;
* a presumed skip if phase c+1 surely completed before it only with the lockstep credit
  (below): it counts as phase c+2 with lower bound c, is no P0-4 violation, and the hang
  checks of P0-2 count it at c+2 (`assumedPhase`);
* stale otherwise: it can return at once or wait for phase c+2, depending on timing. It
  counts as phase c+1, the one the role presumably meant, with lower bound c.
A first wait, a wait with a new parity or a skip that would synchronize with phase k while
phase k+1 surely completed before it returns at phase k+2 or later, so it synchronizes
with k+2 (repeated while that holds). After the role's first wait this is a lap
(`WaitRec.lapped`, a P0-4 note): parity does not say which phase a role means, so it can
be intended (a role that waits once per tile on a slot completing an odd number of phases
per tile) or not.

Happens-before. "Cannot complete before" (`arrivalsMayPrecede`) and "surely completed
before" (`saturate`, `completedIn`) are arguments over the CTA's role traces that treat
each role as one thread of control (its threads run in lockstep). Phase k cannot complete
before an event if the arrivals that may precede it number fewer than k x count: the
event's own role's arrivals before it, and every other role's up to where it can run, from
its start past each wait whose phase bound the arrivals so far can complete (a least
fixpoint: roles that each wait for an arrival the other issues only after its wait, e.g.
two consumers whose next release needs both, stop at those waits). Phase k surely completed
before an event if a wait on the slot for phase k or later surely returned before it or,
on a slot whose phases complete by arrivals that land at their events (no transaction
bytes, no commit arrivals, no remote arrivals: `SlotLedger.byArrivals`), k x count arrivals
surely precede it. A remote arrival (a role of another CTA of the cluster on the slot)
travels to the slot's CTA and lands some time after its event, so its event preceding e
does not show that it landed before e. Arrivals are necessary for a phase to
complete, not sufficient: the phase may still wait for bytes, and a commit arrives when its
MMAs complete, some time after the event that issues it. An event surely precedes another
if it precedes it in its role, or precedes an arrival that a wait which surely returned
before the other needs: phase k needs k x count minus all other roles' arrivals over the
run (`SlotLedger.needs`). Every wait is credited with a lower bound of its phase
(re-checks, stale waits and presumed skips at c, skips at c+2). Classifying the repeated
parities can raise these bounds and change the contents, so classification is repeated
until a round changes neither the bounds, the contents nor any wait's classification, for
at most (the CTA's waits + 2) rounds. Classification and contents justify each other only
at that fixpoint: a CTA that does not reach it (also one whose round brings back the state
of two rounds before, a cycle that never ends) leaves P0-2 and P0-4 not decided
(`SlotLedger.converged`, `unconverged`). The soundness of these arguments against mbarrier
semantics is argued here, not proved, so P0-2 and P0-4 verdicts are relative to this
algorithm (references/design.md, trust base).

Lockstep credit. A second closure also credits phase k with each arriving role's least
share of the lockstep contents (below) over phases up to k. The contents are an
assumption (fixed shares per phase), not a certainty: a slot whose real phases are not
uniform can still fit uniform shares. So the credited closure is used for one decision
only: a repeated parity that the sound closure calls stale is a presumed skip if phase
c+1 surely completed before it with the credit. Its phase lower bound stays c, so
happens-before never uses the credit; the hang checks of P0-2 count it at c+2
(`WaitRec.assumedPhase`): if the contents are right the role needs that phase, and if not
the wait is stale, so a hang found that way is a violation either way. The credit thus
replaces a stale FAIL by the verdict under the contents, and never fails an input that
passes without it.

Lockstep phase contents. Each arriving role contributes the same share of arrivals to
every waited complete phase, made of whole arrive events (`lockstepShares`); failing that,
an initialization arrival forms phase 1 by itself and the shares cover the phases after it
(`lockstepContents`). A role with arrivals takes share 0 only if they all surely follow the
last waited phase. An initialization arrival is the first count arrivals of one role,
reached at one of its arrive events, such that nothing else can land in phase 1: every
other role's first arrival on the slot surely follows phase 1's completion, or the
initialization arrivals are plain (no commit among them, and their role's CTA holds the
slot: a remote arrival travels) and surely precede every other role's first arrive event
(a commit lands after its event, so it is later still; a wait before them just blocks
until they land). This evidence uses happens-before credit only
from slots whose contents need none (every arriving role has a positive least share, no
initialization arrival) and never from the slot itself, so it does not justify itself.
Transaction bytes are attributed through the issuing role's own arrivals: an expect_tx
belongs to the phase its role's next arrival falls in, a tma_load to the phase of its
role's latest expect_tx. Phase K + 1 (K the completions) is the last phase: it never
completes, so bytes issued after phase K land in it. Several share assignments can fit the
arrivals; bytes are attributed under each of them (the representative first, at most
`maxShareVectors` in all) until one satisfies P0-4's transaction clauses
(`SlotLedger.TxOk`), so P0-4 fails only if none does.

Precise needs (P1-1, P1-2: `ledger` with `precise`, `Run.ledgersP1`; P0-4 only for landers'
lower bounds, below; P0-2 and the classification of P0-4 use the default). Subtracting the other roles' arrivals over the whole run says nothing about a
role whose co-arrivers have later arrivals: with compute warps split into roles of 1 and
3 warps on one count-4 slot, phase k needs `4k - 3K` of the 1-warp role (K the run's
phases), at most 0 for k < K. A wait that returned for phase k saw `k x count` arrivals
that precede its return, and an arrival of role o can precede it only if o issues it
before `returnCuts`' cut of o: the first position from which o's events surely follow the
return (o's events after a wait of o that cannot return first, because the arrivals that
may precede the return cannot complete its phase bound; a fixpoint of cuts that only move
down, each move sound given the cuts before it). So role r issued at least `k x count` minus the other roles' arrivals before their
cuts (`SlotLedger.needsWith`, `mayBeforeReturn`): in a pipeline, exactly its share. These
needs are as sound as the run-total ones and at least as large; the classification uses
them too (more laps and skips proved). Each wait also gets `lockPhase`, its phase lower
bound under the lockstep reading: `assumedPhase`, at least the previous wait's
`lockPhase` (+1 after a parity change), raised by the laps the lockstep credit shows. P1-1
and P1-2 use it, with each role's largest fitting share (`SlotLedger.lockNeeds`), only to
tell a certain race from an undecided pair, never to prove ordering.

Partial credit (P1 only, `precise`). The warps of a P1 role all issue its mbarrier
events (the P1 passes split roles so) but need not be at one point. A need of m
arrivals of a role of several warps shows that some warp issued the arrive event holding
the m-th arrival, and that every warp issued it only if m takes more of its arrivals than
all warps but one give (each warp at least one; an equal part under the lockstep credit);
otherwise every warp issued the role's previous arrive event (`creditArrivals`). The
closures keep both prefixes (`saturate` with `warps`): a wait in the first returned (its
phase completed), arrivals count toward a phase only in the second, and a wait's own role
is in the second up to it only if it is one warp. A warp running so far ahead of another
that its arrivals stand in for the other's is not modeled.

Optimistic progress (`deadlocks`). Every role runs as far as its waits allow when each
arrival takes effect as soon as its event is reached and transaction bytes are ignored; a
wait passes once the arrivals on its slot reach its `assumedPhase` x count. A wait still
blocked when nothing can move never returns in the lockstep model (unless a presumed skip
it depends on is stale): a hang or a cross-role wait cycle.

Lifetimes (KIR change 33). A `bar_init` of a slot by the role that invalidated it starts the
slot's next lifetime (Eval.lean `Slot.life`), a barrier of its own: each later lifetime has a
ledger of its own (after the first lifetimes', in CTA rank, barrier, index and lifetime order),
with its own count, inits, arrivals, transaction bytes, waits and inval, so P0-2, P0-4 and the
P1 specs decide it as any slot, and happens-before treats it as one more slot. That is the
mbarrier semantics: `mbarrier.init` sets the phase, the pending count and the transaction count
afresh, and the role's events of a lifetime all precede its inval, which precedes the next
`bar_init` in its program order. Each role counts lifetimes in its own order, so the ledger
needs every event of the slot to be the invalidating role's: Eval.lean's `sharedLifetime` stops
the evaluation (a model limit) where another role names a slot initialized more than once, or,
in a P1 KIR, any slot an inval ends.

Clusters. The ledger is per cluster (one CTA without clusters): its roles are the roles of
every CTA of the cluster (`ClusterTrace`, role `g` is role `g % n` of the CTA of rank `g / n`)
and its slots the barrier slots of every CTA, so an arrival, commit or transaction event a
role issues on another CTA's slot (a remote arrive, a multicast commit, a TMA load completing
on the pair leader's barrier, a bulk copy into another CTA) counts on that slot like a local
one, and happens-before runs over all of them.

Landers. A role whose only events on a slot are transaction landings (a TMA load or
`complete_tx`, no arrival, no expect_tx) lands bytes another role expects: the other CTA of a
pair loading into the leader's barrier, a peer copying into this CTA, or a loader of the
slot's own CTA filling a slot another role arms (TLX multicast pipelines: each CTA's MMA
issuer arms its own slot k, which the rank-k CTA's loader fills in every CTA, its own
included). (A role that arrives or expects on the slot keeps the rule above: its loads must
be covered by its own expect_tx.) Its bytes are attributed by its issue order: a landing belongs to phase f + 1 (at
most K + 1), f the highest phase of the slot that surely completed before the landing is
issued (sound happens-before with the precise needs above, whose cuts also use the bytes a
phase needs, "Bytes carry order" below, and are computed from below, `returnCutsBelow`:
CTAs that exchange partial sums, each sending a round only after the peers acknowledged
reading the last one, whose acknowledgements need the bytes of the sender's own later copies;
`TxRec.floor`; e.g. the other CTA
of a pair loads iteration k after its wait on its own empty slot, which the leader's MMA
releases only after it waited for phase k - 1; in a multicast pipeline that empty slot has
an arriving role per CTA, which the run totals never order). That is a lower bound: the
landing cannot complete an earlier phase, but it may land in a later one if the phase it is
put in completes without it. The bytes per phase need not be uniform (a prologue that also
loads K into the first phase), but they are not negative (a negative transaction count is an
evaluation error, Eval.lean `txBytes`).
* `TxOk` under it proves the attribution: by induction over the phases, phase g can only
  receive the landings put in g (later ones are issued after g completed, earlier ones
  landed in their own phases), and needs all of them, so each lands where it was put.
* A failure is certain if it does not depend on the lower bounds: a landing put in a phase
  nobody waits for, a clause of the slot's own roles, or a first unbalanced waited phase
  that receives fewer bytes than it expects (no later landing can make up for it), or
  waited phases whose bytes differ from their expect_tx bytes in all (the excess lands in
  an unwaited phase, or a phase lacks bytes).
* Otherwise the first unbalanced phase receives more bytes than it expects while the
  totals match: a landing may complete a later phase instead, depending on timing the
  model does not order (a named barrier, a happens-before chain the closure does not
  find). P0-4 is then not decided on the slot (`SlotLedger.txUndecided`), never a PASS or
  a certain FAIL; with several fitting share assignments, it is not decided as soon as
  one of them fails only so (none being `TxOk`), and the slot's lines are that
  assignment's.

Landers across rounds (`ledger`, `SlotLedger.roundPuts`). The floors above miss an order that
only the landings' own bytes carry: CTAs of a cluster that exchange partial sums each round
arm their own slot for both peers' copies, copy into both peers' slots, and wait, so a peer's
copy of round r + 2 into this CTA's buffer follows the peer's wait for round r + 1, which needs
this CTA's copy of round r + 1, issued after this CTA's wait for round r there; the bytes rule
below cannot see it (with two peers, the other's later copies could fill the phase as far as
the totals tell). A slot left not decided (`txUndecided`) gets candidate phases instead that
balance it (`roundPuts`), and the ledger proves them, for every such slot of the cluster at
once: happens-before also holds that a wait for phase k of a slot returns only after every
landing put in a phase up to k there was issued (`saturate` with `lands`, which also carries
the phases of the slots whose attribution already holds; landings of 0 bytes, which no phase
needs, order nothing), the floors are recomputed under it,
and the candidates stand if every landing's floor reaches the phase before its own and every
candidate slot's transaction clauses hold (`TxOk`); a candidate slot that fails is dropped
(its edges with it) and the rest are proved again. Why that is sound: suppose some phase
completion of such a slot did not receive exactly the landings put in it, and take the first
in time, phase g at time T. A landing put in a later phase g' that landed in g was issued
before T, after phase g' - 1 >= g completed by its floor, whose happens-before chain uses only
waits that returned before that issue, whose phases therefore completed correctly before T:
a contradiction. A landing put in an earlier phase landed in its own (completed before T,
correctly). So phase g received only landings put in it, and needs all of them (`TxOk`), so it
received exactly those. P1-2 and P1-3 use a proven attribution (`landersProven`) the same way:
a wait for phase k returns only after every landing put in a phase up to k there landed
(StoreReuse.lean `landsCover`, `Core.landedByPhase`).

Landing runs (`TxRec.count`). A loop's per-thread `complete_tx` (each thread of a warp group
lands its own bytes on one slot, often of another CTA of the cluster) gives a lander many equal
landings in a row. The ledger keeps them as one record: a lander's landings on one slot with
equal bytes and loc at consecutive positions of its trace, so no other event of the role lies
between them. Nothing the ledger computes tells them apart but their positions, which it
counts landing by landing: they have one floor (no wait or arrival of the role between them
changes what surely completed before them, the closure before each is the same but for the
role's own landings), so they go to one phase; the bytes landed before a cut count the landings
of a run before it (`TxIndex.landed`); a phase's bytes are the run's bytes times its landings;
`lands` holds a run's last landing; the candidate phases take a run's landings one by one, as
they would take the events, and may split it (`roundPuts`, `RoleSlot.splitTx`). Every other
role keeps one record per event (`RoleSlot.expandTx`). The self-check compares the ledger, runs
expanded, and the candidate phases of every slot left not decided, landing by landing, with the
ledger without runs (`ledger` with `ref`).

Invalidation (P0-4, KIR changes 26 and 44; `invalOrderOf`, `SlotLedger.InvalOk`). An
`mbarrier.inval` of a slot other roles use too is valid if every mbarrier operation on the slot
is performed before it. Their events on it (waits, arrivals, transaction events: each executed
by a thread) must happen before the inval: sound happens-before (as above, with the precise
needs of the cuts from below, `returnCutsBelow`, without the lockstep credit), grown from the
inval's role up to the inval and, if the inval is `joined` (change 44: the frontend shows that
every other role of its CTA reached a CTA-wide barrier after its last mbarrier event, whose
phase the inval's role passed before it), from every event of the other roles of its CTA. An
asynchronous arrival (a `commit_arrive`, which arrives when its MMAs complete; an arrive of
another CTA's role, which travels) and a landing complete after their events, so the inval also
needs them complete: with K the highest phase that surely completed before it (a wait in that
prefix returned for it), phase K completed with exactly the first `K x count` arrivals, so
every arrival of the run arrived before it if they number at most `K x count`; otherwise the
slot must have no asynchronous arrival (a synchronous arrive event before the inval arrived
before it). Bytes land before the completion of the phase they are attributed to (`TxOk`), so
none may land in a phase after K. An event of another role on the slot that surely follows the
inval (the inval lies in what surely happened before it) is a certain violation; anything else
not shown is not decided.

Sequential contents (P0-2, `SlotLedger.sequentialWith`). A slot whose arrivals have no
lockstep contents can still have certain ones: when happens-before (sound, with the precise
needs, as for the landers' floors) orders its arrive events totally, every interleaving of the
run puts them on the slot in that order, so each phase holds the arrivals of that order up to
its count. If every waited phase also ends at the end of an arrive event, no waited phase
completes early or inside an event, and P0-2's contents clause holds (`sequential`). Only
for plain arrivals of the slot's own CTA: a commit arrival lands after its event and a remote
arrival travels, so the order of their events is no order of their arrivals. E.g. a
ring slot that one consumer releases for some fills and another for the rest, each release
ordered after the previous one through the producer's wait and the next fill (TLX epilogue
rings whose output store role recycles the slots of one pass).

Phase-ordered contents (P0-2, `SlotLedger.phasedWith`). Nor need the arrive events of one
phase be ordered: role groups that take the phases of a slot in turn have certain contents when
each group's arrivals come only after the phase before theirs completed. Put each arrive event e
in phase f(e) + 1, f(e) the highest phase of the slot that surely completed before e is issued
(sound happens-before with the precise needs, as above: a wait on the slot for that phase or a
later one surely returned before e or, on a plain slot without remote arrivals, that many
phases' arrivals surely precede e; `completedIn`). If for every waited complete phase k the
events put in phase k bring exactly count arrivals, every run gives phase k exactly those
arrivals. By induction over k: an event put in a later phase is issued after phase k completed,
and its arrivals land no earlier than its issue (a commit's when its MMAs complete, a remote
arrival after it travels). So when the slot's arrivals reach k x count, all of them come from
the events put in phases up to k, which bring exactly k x count: every one of those arrivals has
landed, and those of phases up to k - 1 had landed by phase k - 1. Neither the order of the
events within a phase nor when an arrival lands after its event matters, so commit and remote
arrivals qualify too (only the arrivals route to f needs plain arrivals of the slot's own CTA,
which land at their events). E.g. two warp groups that release a slot for the S of the first
two heads of each tile and two others for the third: the projection warp waits for each release
before its next Q overwrites the S, and the next S, which the next readers wait for, is issued
only after that Q.
The landers' attribution adds order (`ledger`, after it): a slot left without contents is
checked again with happens-before that also holds that a wait for phase k of a slot whose
landings' phases are proved (`TxOk` under the floors or the candidate phases, "Landers" and
"Landers across rounds") returned only after every landing put in a phase up to k was issued
(`saturate` with `lands`). E.g. a cta_group::2 pipeline whose peer CTA's empty slot the
leader's MMA releases with a multicast commit: the commit follows the leader's wait on its full
slot, which needs the peer's TMA landing there, issued after the peer's wait for the phase
before.

Bytes carry order (the landers' floors, and the arrivals that may precede a wait's return in
the P1-2 and P1-3 closures: `returnCuts` with `bytes`, which the P1 ledger computes once and
keeps per wait, `WaitRec.may`, `keptMay`; P1-3's landing test computes its cuts from below the
same way, `ProxyFence.returnCutsLeast`). A phase completes
only when its transaction count is back to 0, so when phase k of a slot completes, the bytes
landed on it equal the expect_tx bytes issued on it, every one of which applies to the phase
current at its issue. Those include each expect_tx that precedes, in its role, an arrival
of that role phase k needs (`SlotLedger.needs`, run totals: e.g. with one arriving role of
count 1, its first k arrive.expect_tx): `SlotLedger.bytesNeeded`. A landing lands after the
event that issues it, so a wait for phase k cannot return while the loads and landings
issued before the cuts bring fewer bytes than that (`SlotLedger.landedBefore`): it joins the
cuts like a wait whose arrivals cannot complete its phase. On a slot with a lander the loads
counted are also only those the wait's own return does not surely precede (the cuts of its
own return, arrivals only, `meetCuts`): a load issued after the wait returned lands after
its phase completed. E.g. a cta_group::2 pipeline whose empty slot counts the MMA's commit
and an arrive of a role that waits for the MMA's other commit: the leader's own producer
can issue phase k + 1's load once phase k is consumed, and its bytes must not stand in for
the peer's phase k bytes. E.g. TLX's CLC with clusters: the
rank-0 CTA's k-th try_cancel multicasts the response into the other CTA, whose roles' k-th
waits on their response barrier need its bytes, so their k-th releases of the rank-0 CTA's
empty slot cannot precede the rank-0 CTA's next wait there, and its next try_cancel follows
their (k-1)-th waits. The same bytes keep a CTA that re-arms its own response slot (TLX's
`clc_producer` outside rank 0: its arrivals there never block it) from running ahead of the
responses, so the rank-0 CTA's next try_cancel also follows the other CTA's reads of the
previous response (P1-3, `tests/lean/p1_3` `clc_relay`). `returnCuts` asks for both bounds at
many cuts and phases: through a per-slot `TxIndex` (bisection over prefix sums); a slot without
expect_tx bytes needs none.
-/
import KV.Spec.Common

namespace KV

/-- First index of `xs` satisfying the monotone predicate `p` (`xs.size` if none). -/
@[specialize] def searchFirst {α : Type} [Inhabited α] (xs : Array α) (p : α → Bool) : Nat := Id.run do
  let mut lo := 0
  let mut hi := xs.size
  for _ in [0:xs.size + 1] do
    if lo ≥ hi then break
    let mid := (lo + hi) / 2
    if p xs[mid]! then hi := mid else lo := mid + 1
  return lo

/-- What a need of `m` arrivals of a role of `warps` warps shows about its arrive events on
a slot or named barrier (`arrivals`: (trace position, arrivals so far)), as trace prefixes
(an arrive event's position + 1; 0: none): `(some warp, every warp)` of the role surely
issued it (P1-1, module doc "Partial credit"). The `m`-th arrival is part of event `a`,
the first reaching `m`, so some warp issued `a`. Every warp did if the need takes more of
`a`'s `n` arrivals than all warps but one can give, each giving at least `share n`:
`m - before > n - share n`. Otherwise every warp issued the event before `a`. With one warp
(`warps ≤ 1`) both are `a`: the credit P0-2 and P0-4 use. -/
def creditArrivals (arrivals : Array (Nat × Int)) (warps : Nat) (share : Int → Int) (m : Int) : Nat × Nat :=
  let a := searchFirst arrivals (·.2 ≥ m)
  if m ≤ 0 || a ≥ arrivals.size then (0, 0) else
  let before := if a = 0 then 0 else arrivals[a - 1]!.2
  let n := arrivals[a]!.2 - before
  let reached := arrivals[a]!.1 + 1
  if warps ≤ 1 || m - before > n - share n then (reached, reached)
  else (reached, if a = 0 then 0 else arrivals[a - 1]!.1 + 1)

/-- The arrivals of an mbarrier arrive event bringing `n` that `creditArrivals` counts on
from each warp of a role of `warps` warps: one in sound happens-before (every warp of a P1
role issues every arrive, with at least one thread); an equal part under the `lockstep`
reading (the most each warp can surely give). -/
def warpShare (warps : Nat) (lockstep : Bool) (n : Int) : Int :=
  if lockstep then n / ((max warps 1 : Nat) : Int) else 1

/-- The event that shows a phase completed before another event: a wait for that phase or
a later one that surely returned before it (`wait = true`), or the arrive event that brings
the arrivals that surely precede it to the phase. -/
structure Evidence where
  role : Nat
  loc : Loc
  wait : Bool
  deriving BEq, Inhabited

structure WaitRec where
  parity : Int
  loc : Loc
  /-- Position of the wait in its role's trace. -/
  pos : Nat
  /-- Lower bound of the phase the wait synchronizes with (module doc). -/
  minPhase : Int
  /-- The same lower bound with every presumed skip counted at c+2: the phase the wait
  needs at least if the lockstep contents are right (if not, a presumed skip is stale). -/
  assumedPhase : Int
  /-- Phase the wait synchronizes with (stale waits and presumed skips: the one presumably
  meant). -/
  phase : Int
  /-- A presumed skip (module doc). -/
  presumed : Bool
  /-- A stale repeated parity: (arrivals that may precede the wait, arrivals that complete
  the next phase). -/
  stale : Option (Int × Int)
  /-- A lap (module doc): the phase k the wait would synchronize with after its role's
  previous wait, and the event showing that phase k+1 surely completed before it. -/
  lapped : Option (Int × Evidence)
  /-- A wait that never returns in the optimistic progress pass: (arrivals that reach the
  slot before it, arrivals its `assumedPhase` needs). -/
  blocked : Option (Int × Int)
  /-- The phase lower bound under the lockstep reading (P1 only, `ledger` with `precise`;
  else `assumedPhase`): `assumedPhase`, at least the role's previous `lockPhase` on the slot
  (+1 after a parity change), raised by the laps that the lockstep credit shows. -/
  lockPhase : Int := 0
  /-- Per entry of the slot's `roles`, its arrivals that may precede the wait's return (P1
  only, `ledger` with `precise`: `mayBeforeReturn` with `bytes`, for the P1-2 and P1-3
  closures; empty on a slot with at most one arriving role). -/
  may : Array Int := #[]
  deriving BEq, Inhabited

/-- An expect_tx (`load = false`) or a tma_load of one role on one slot; a lander's `count` equal
landings at consecutive positions `pos`, ..., `pos + count - 1` of its trace (a loop's per-thread
`complete_tx`, "Landing runs" in the module doc; 1 for every other event). -/
structure TxRec where
  load : Bool
  bytes : Int
  loc : Loc
  /-- The role's arrivals on the slot before this event. -/
  arrivedBefore : Int
  /-- Position of the event in its role's trace. -/
  pos : Nat
  /-- A lander's landing (module doc, "Landers"): the highest phase of the slot that surely
  completed before it is issued (`ledger`, sound happens-before with the precise needs). -/
  floor : Int := 0
  count : Nat := 1
  deriving Inhabited, BEq

/-- The events of `x` one by one (`count` 1 each). -/
def TxRec.units (x : TxRec) : Array TxRec :=
  (Array.range x.count).map fun j => { x with pos := x.pos + j, count := 1 }

structure RoleSlot where
  role : Nat
  /-- This role's waits on the slot, in program order. -/
  waits : Array WaitRec
  /-- This role's arrivals on the slot: (position in the role trace, arrivals so far). -/
  arrivals : Array (Nat × Int)
  /-- This role's expect_tx and tma_load events on the slot, in program order. -/
  tx : Array TxRec
  /-- Index in `arrivals` of this role's first `commit_arrive` on the slot. -/
  firstCommit : Option Nat
  /-- The role runs in another CTA of the cluster than the one holding the slot. -/
  remote : Bool := false
  /-- KIR change 26: this role's `commit_arrive`s on the slot: its arrivals so far after each
  (as in `arrivals`), and its loc. -/
  commits : Array (Int × Loc) := #[]
  deriving Inhabited, BEq

def RoleSlot.firstParity (rs : RoleSlot) : Int := (rs.waits[0]?.map (·.parity)).getD 0

/-- This role's arrivals on the slot over the whole run. -/
def RoleSlot.total (rs : RoleSlot) : Int := (rs.arrivals.back?.map (·.2)).getD 0

/-- The trace position of this role's last wait, arrival or transaction event on the slot (of a
landing run, `TxRec.count`, its last landing). `invalOrderOf` reads the same order from a run's
first landing: its landings lie at consecutive positions of the role's trace, so no wait lies
between them, and the prefix it tests against (`saturate` without landings) ends at an arrive
event, at the inval or at the trace's end, never inside a run. -/
def RoleSlot.lastEvent (rs : RoleSlot) : Option Nat :=
  let ps := rs.waits.map (·.pos) ++ rs.arrivals.map (·.1) ++ rs.tx.map fun x => x.pos + x.count - 1
  ps.foldl (fun m p => some (max p (m.getD p))) none

/-- Completions this role's waits need: the phase of its last wait (stale waits and
presumed skips counted at the phase the role presumably meant). -/
def RoleSlot.required (rs : RoleSlot) : Int := (rs.waits.back?.map (·.phase)).getD 0

/-- Completions this role's waits need unless one of its presumed skips is stale (a parity
bug then): the `assumedPhase` of its last wait (the largest). -/
def RoleSlot.needed (rs : RoleSlot) : Int := (rs.waits.back?.map (·.assumedPhase)).getD 0

/-- A lander (module doc): a role whose only events on the slot are transaction landings (no
arrival, no expect_tx), of another CTA or of the slot's own. -/
def RoleSlot.lander (rs : RoleSlot) : Bool :=
  rs.arrivals.isEmpty && !rs.tx.isEmpty && rs.tx.all (·.load)

/-- `rs` with its transaction events one by one (`TxRec.units`). -/
def RoleSlot.expandTx (rs : RoleSlot) : RoleSlot :=
  if rs.tx.all (·.count == 1) then rs else { rs with tx := rs.tx.flatMap (·.units) }

/-- Index of the first entry of `rs.arrivals` satisfying the monotone predicate `p`
(`rs.arrivals.size` if none). -/
@[inline] def RoleSlot.firstArrival (rs : RoleSlot) (p : Nat × Int → Bool) : Nat := searchFirst rs.arrivals p

/-- This role's arrivals on the slot at trace positions before `cut`. -/
def RoleSlot.arrivedBefore (rs : RoleSlot) (cut : Nat) : Int :=
  match rs.firstArrival (·.1 ≥ cut) with
  | 0 => 0
  | i => rs.arrivals[i - 1]!.2

/-- This role's arrivals on the slot reach exactly `n` at one of its arrive events. -/
def RoleSlot.reaches (rs : RoleSlot) (n : Int) : Bool :=
  let i := rs.firstArrival (·.2 ≥ n)
  i < rs.arrivals.size && rs.arrivals[i]!.2 == n

/-- Bytes of one phase of a slot, over all roles. -/
structure TxPhase where
  phase : Int
  expect : Int
  landed : Int
  /-- First transaction event of the phase. -/
  loc : Loc
  deriving Inhabited, BEq

/-- A tma_load not covered by earlier expect_tx bytes of its role in its phase; `phase =
none`: its role issued no expect_tx on the slot before it. -/
structure Uncovered where
  role : Nat
  phase : Option Int
  bytes : Int
  loc : Loc
  deriving Inhabited, BEq

/-- Lockstep contents of the waited complete phases (module doc): per entry of the slot's
`roles`, an arrival share per phase; with `init = some i`, phase 1 is the first `count`
arrivals of `roles[i]` and the shares cover the phases after it. Several share assignments
can fit the arrivals (e.g. 2+2+4 and 1+1+6 for count 8): `shares` is a representative one
(the most participating roles), `feasible` each role's shares over all of them whose zero
shares are evidenced: the assignments under which bytes may be attributed, and the least
share the lockstep credit counts. -/
structure Contents where
  shares : Array Int
  feasible : Array (Array Int)
  init : Option Nat
  deriving BEq, Inhabited

/-- Least share of `roles[i]` over the fitting assignments. -/
def Contents.least (c : Contents) (i : Nat) : Int := c.feasible[i]!.foldl min (c.feasible[i]!.getD 0 0)

/-- KIR change 44: what sound happens-before shows of a slot's first `mbarrier.inval` and the
other roles' events on the slot (`SlotLedger.invalOthers`; `ledger`, module doc "Invalidation"). -/
structure InvalOrder where
  /-- The other roles' last events on the slot that are not shown to happen before the inval
  and do not surely follow it: (role, loc). -/
  unordered : Array (Nat × Loc) := #[]
  /-- Their events on the slot that surely follow the inval: (role, loc). -/
  after : Array (Nat × Loc) := #[]
  /-- The highest phase of the slot that surely completed before the inval. -/
  phases : Int := 0
  deriving Inhabited, BEq

structure SlotLedger where
  slot : Slot
  /-- Declared arrival count of the barrier. -/
  count : Int
  used : Bool
  firstLoc : Loc
  inits : Array (Int × Loc)
  /-- KIR change 26: the `mbarrier.inval`s of the slot: role, position in its trace, loc. -/
  invals : Array (Nat × Nat × Loc) := #[]
  /-- KIR change 44: the first inval is `joined`: every event of the other roles of its CTA
  happens before it. -/
  invalJoined : Bool := false
  /-- KIR change 44: the order of the first inval and the other roles' events (`ledger`). -/
  invalOrder : InvalOrder := {}
  arrivals : Int
  /-- Some arrival is a `commit_arrive` (asynchronous). -/
  async : Bool
  expectBytes : Int
  tmaBytes : Int
  /-- One entry per role that touched the slot, in role order. -/
  roles : Array RoleSlot
  /-- Roles whose code waits on this barrier array, or that waited on one of its slots in
  their CTA in this run (an index that leaves its array: KIR change 25); a role with
  `wait_reach` events on the array (KIR change 37) only where one of them it ran in the slot's
  CTA holds the slot's index (none ran there: no slot, see `skippedWaiters`), unless a wait of
  the role in the run left them or came before them (`reachOk`). -/
  staticWaiters : Array Nat
  /-- Roles whose code bounds their waits on this barrier array (`wait_reach`, KIR change 37)
  but that ran none of those bounds in the slot's CTA, so that none of their waits on it ran
  there either: no static waiters of the slot, but P0-2 is not decided where such a role
  misses a slot that completes, receives TMA bytes and no role waits on
  (`TripCount.MissedSkipped`): a missing wait, or waits the role skips there by design. -/
  skippedWaiters : Array Nat := #[]
  /-- Some role's code initializes this barrier array: the slot needs exactly one
  `bar_init` in its CTA (an array no `bar_init` names, as in hand-written fixtures, is taken
  as initialized once before the roles start). -/
  initDeclared : Bool
  /-- Lockstep contents of the `lockstep` waited complete phases; `none` if none exist or no
  complete phase is waited for. -/
  contents : Option Contents
  /-- Transaction bytes per phase, sorted by phase (`attribute`). -/
  txPhases : Array TxPhase
  uncovered : Array Uncovered
  /-- Transaction events (role, loc) whose phase is unknown. -/
  unattributed : Array (Nat × Loc)
  /-- The cluster's classification reached a fixpoint (`ledger`); if not, P0-2 and P0-4 are
  not decided on the cluster (`unconverged`). -/
  converged : Bool := true
  /-- `TxOk` fails, but only because a lander's landings may complete later phases than
  their lower bounds (module doc, "Landers"): P0-4 is not decided on the slot. -/
  txUndecided : Bool := false
  /-- No lockstep contents, but the slot's arrive events are totally ordered by happens-before
  and every waited phase ends at the end of one (module doc, "Sequential contents";
  `SlotLedger.sequentialWith`): the contents of each waited phase are those of that order. -/
  sequential : Bool := false
  /-- No lockstep contents and not `sequential`, but each waited phase gets exactly the arrive
  events that surely follow the completion of the phase before it and not its own (module doc,
  "Phase-ordered contents"; `SlotLedger.phasedWith`). -/
  phased : Bool := false
  deriving Inhabited, BEq

def SlotLedger.completions (L : SlotLedger) : Int := L.arrivals / L.count

/-- Highest phase some role waits for (0 if none). -/
def SlotLedger.waited (L : SlotLedger) : Int := L.roles.foldl (fun m rs => max m rs.required) 0

/-- The complete phases some role waits for, whose arrivals must have lockstep contents. -/
def SlotLedger.lockstep (L : SlotLedger) : Int := min L.waited L.completions

/-- Phases complete by arrivals alone: no transaction bytes and no commit arrivals. -/
def SlotLedger.plain (L : SlotLedger) : Bool := !L.async && L.expectBytes == 0 && L.tmaBytes == 0

/-- Phases complete by arrivals alone that land at their events: `plain`, and no remote
arrivals (a remote arrival travels to the slot's CTA: module doc, "Happens-before"). -/
def SlotLedger.byArrivals (L : SlotLedger) : Bool :=
  L.plain && !L.roles.any (fun rs => rs.remote && 0 < rs.total)

/-- `role` waits, arrives or issues transaction bytes on the slot (a `bar_init` does not
count; a role that only arrives or issues bytes on it is one of its producers). -/
def SlotLedger.touches (L : SlotLedger) (role : Nat) : Bool :=
  L.roles.any fun rs => rs.role == role && !(rs.waits.isEmpty && rs.arrivals.isEmpty && rs.tx.isEmpty)

/-- Some role waits on the slot (P0-2: a static waiter that misses it may then be one of
several roles that split the array's slots between them by design). -/
def SlotLedger.waitedOn (L : SlotLedger) : Bool := L.roles.any (!·.waits.isEmpty)

/-- KIR change 26: the roles other than the one that invalidates the slot (its first
`mbarrier.inval`) that wait, arrive or issue transaction bytes on it. -/
def SlotLedger.invalOthers (L : SlotLedger) : Array Nat :=
  match L.invals[0]? with
  | none => #[]
  | some (r, _, _) => (L.roles.filter fun rs => rs.role != r && L.touches rs.role).map (·.role)

/-- KIR change 26: on a slot an `mbarrier.inval` ends and only the invalidating role uses, its
`commit_arrive`s whose phase none of its waits observes (all of them precede the inval: an
event after it is a kernel error, Eval.lean): their MMAs may complete after the inval. With
one arriving role, the commit with `c` arrivals so far arrives in phase ⌈c / count⌉. -/
def SlotLedger.unobservedCommits (L : SlotLedger) : Array (Int × Loc) :=
  if L.invals.isEmpty || !L.invalOthers.isEmpty || L.count ≤ 0 then #[] else
  L.roles.foldl (init := #[]) fun acc rs =>
    acc ++ rs.commits.filter fun (c, _) => (c + L.count - 1) / L.count > L.waited

/-- KIR change 44: the slot's asynchronous arrivals (a `commit_arrive`, an arrive of another CTA's
role) and the transaction bytes landing on it complete before its first inval: phase
`invalOrder.phases` surely completed before the inval, and the slot has no asynchronous arrival or
no arrival beyond that phase (phase k completes with exactly the first `k x count` arrivals), and
no bytes land in a later phase (module doc, "Invalidation"). -/
def SlotLedger.asyncBeforeInval (L : SlotLedger) : Bool :=
  let k := L.invalOrder.phases
  let async := L.roles.any fun rs => !rs.commits.isEmpty || (rs.remote && 0 < rs.total)
  (!async || L.arrivals ≤ k * L.count) && L.txPhases.all fun p => p.landed == 0 || p.phase ≤ k

/-- KIR change 26: no `mbarrier.inval` ends the slot, or only the invalidating role uses it and
each of its asynchronous arrivals is observed before the inval (its TMA bytes are by `TxOk`:
none lands in a phase no wait observes); KIR change 44: or other roles use it too, each of
their events on it happens before the inval, and the slot's asynchronous arrivals and landed
bytes complete before it (`asyncBeforeInval`). -/
def SlotLedger.InvalOk (L : SlotLedger) : Prop :=
  L.invals.size = 0 ∨ (L.invalOthers.size = 0 ∧ L.unobservedCommits.size = 0) ∨
    (L.invalOthers.size ≠ 0 ∧ L.invalOrder.unordered.size = 0 ∧ L.invalOrder.after.size = 0 ∧
      L.asyncBeforeInval = true)

instance (L : SlotLedger) : Decidable L.InvalOk := by unfold SlotLedger.InvalOk; infer_instance

/-- Arrivals on the slot at trace positions before `cuts[role]`, over all roles. -/
def SlotLedger.arrivedBefore (L : SlotLedger) (cuts : Array Nat) : Int :=
  L.roles.foldl (fun n rs => n + rs.arrivedBefore cuts[rs.role]!) 0

/-- `L.arrivedBefore (cuts.modify r fun _ => c)` without copying `cuts`: role `r`'s cut moved to
`c` (`arrivalsMayPrecede` tries a role's cut at each of its waits). -/
def SlotLedger.arrivedBeforeWith (L : SlotLedger) (cuts : Array Nat) (r c : Nat) : Int :=
  L.roles.foldl (fun n rs => n + rs.arrivedBefore (if rs.role == r && r < cuts.size then c else cuts[rs.role]!)) 0

/-- Arrivals of `roles[i]` that the completion of phase `k` needs: `k x count` minus all
other roles' arrivals over the run and, with `lockstep` (the lockstep credit, module doc),
at least its least share of the phases up to min(k, lockstep) of the lockstep contents. -/
def SlotLedger.needs (L : SlotLedger) (i : Nat) (k : Int) (lockstep : Bool) : Int :=
  let anyway := k * L.count - (L.arrivals - L.roles[i]!.total)
  match L.contents, lockstep with
  | some c, true =>
    let k := min k L.lockstep
    let credit := if k ≤ 0 then 0 else match c.init with
      | some j => (if j = i then L.count else 0) + (k - 1) * c.least i
      | none => k * c.least i
    max anyway credit
  | _, _ => anyway

/-- Per entry of a slot's `roles`: the trace positions of its loads and landings (ascending,
program order) with the prefix sums of their bytes, and the `arrivedBefore` of its
expect_tx events (non-decreasing in program order) with the prefix sums of theirs; for
`SlotLedger.landedBefore` and `SlotLedger.bytesBefore` by bisection (`returnCuts` asks them
for many cuts and phases). -/
structure TxIndex where
  loadPos : Array (Array Nat)
  loadPre : Array (Array Int)
  expectAt : Array (Array Int)
  expectPre : Array (Array Int)
  /-- Per load record, its `count` and its `bytes` (a landing run's per landing). -/
  loadCnt : Array (Array Nat) := #[]
  loadUnit : Array (Array Int) := #[]
  deriving Inhabited

private def prefixSums (xs : Array Int) : Array Int :=
  xs.foldl (init := #[0]) fun acc x => acc.push (acc.back! + x)

def SlotLedger.txIndex (L : SlotLedger) : TxIndex :=
  let loads := L.roles.map fun rs => rs.tx.filter (·.load)
  let expects := L.roles.map fun rs => rs.tx.filter (!·.load)
  { loadPos := loads.map (·.map (·.pos)), loadPre := loads.map fun xs => prefixSums (xs.map fun x => x.bytes * x.count),
    expectAt := expects.map (·.map (·.arrivedBefore)),
    expectPre := expects.map fun xs => prefixSums (xs.map (·.bytes)),
    loadCnt := loads.map (·.map (·.count)), loadUnit := loads.map (·.map (·.bytes)) }

/-- Bytes of entry `j`'s loads and landings at trace positions before `c`: the records that start
before `c`, the last of them only for its landings before `c` (a landing run). -/
def TxIndex.landed (ix : TxIndex) (j c : Nat) : Int :=
  let k := searchFirst ix.loadPos[j]! (· ≥ c)
  if k == 0 then 0 else
    ix.loadPre[j]![k - 1]! + ((min ix.loadCnt[j]![k - 1]! (c - ix.loadPos[j]![k - 1]!) : Nat) : Int) * ix.loadUnit[j]![k - 1]!

/-- Bytes of the loads and landings on the slot at trace positions before `cuts[role]`, over
all roles (through the slot's `TxIndex` `ix`). -/
def SlotLedger.landedBefore (L : SlotLedger) (ix : TxIndex) (cuts : Array Nat) : Int :=
  L.roles.zipIdx.foldl (init := 0) fun acc (rs, j) => acc + ix.landed j cuts[rs.role]!

/-- `L.landedBefore ix (meetCuts cuts own)` without building the met cuts (`groupStep`'s
scan of a lander's slot asks it for every wait before the first one that blocks). -/
def SlotLedger.landedBeforeMeet (L : SlotLedger) (ix : TxIndex) (cuts own : Array Nat) : Int := Id.run do
  let mut acc : Int := 0
  for j in [0:L.roles.size] do
    let a := cuts[L.roles[j]!.role]!
    let c := if own.isEmpty then a else min a (own.getD L.roles[j]!.role a)
    acc := acc + ix.landed j c
  return acc

/-- The expect_tx bytes of each entry `j` of the slot's `roles` issued before its arrivals reach
`need j` (through the slot's `TxIndex` `ix`), over all roles. -/
def SlotLedger.bytesBefore (L : SlotLedger) (ix : TxIndex) (need : Nat → Int) : Int :=
  L.roles.zipIdx.foldl (init := 0) fun acc (_, j) =>
    acc + ix.expectPre[j]![searchFirst ix.expectAt[j]! (· ≥ need j)]!

/-- The expect_tx bytes on the slot that surely precede the completion of phase `k` (module
doc, "Bytes carry order"): each role's expect_tx issued before the last of its arrivals that
phase `k` needs (`needs`, run totals, no lockstep credit). -/
def SlotLedger.bytesNeeded (L : SlotLedger) (ix : TxIndex) (k : Int) : Int := L.bytesBefore ix (L.needs · k false)

/-- Per role the lower of two cut positions (`b` empty: `a`). -/
def meetCuts (a b : Array Nat) : Array Nat :=
  if b.isEmpty then a else (Array.range a.size).map fun j => min a[j]! (b.getD j a[j]!)

/-- `needs`, raised by `may` (P1-1, `precise`): per entry of `roles`, its arrivals that may
precede the return of the wait (`mayBeforeReturn`). The completion of phase `k` before the
wait returned needs `k x count` arrivals that precede the return, so `roles[i]` issued at
least `k x count` minus the other roles' arrivals that may precede it. `may` empty: `needs`. -/
def SlotLedger.needsWith (L : SlotLedger) (i : Nat) (k : Int) (lockstep : Bool) (may : Array Int) : Int :=
  let n := L.needs i k lockstep
  if may.size != L.roles.size then n else max n (k * L.count - (may.foldl (· + ·) 0 - may[i]!))

/-- Largest share of `roles[i]` over the fitting assignments. -/
def Contents.most (c : Contents) (i : Nat) : Int := c.feasible[i]!.foldl max (c.feasible[i]!.getD 0 0)

/-- The arrivals of `roles[i]` that phase `k` contains under the lockstep reading at its most
generous (P1-1, F1): its largest fitting share of every phase up to `k`, capped at the
completed phases, after the initialization arrival if any. Mixing the largest shares of
several assignments over-approximates every one of them, so a pair this cannot order is
unordered under each fitting assignment. -/
def SlotLedger.lockNeeds (L : SlotLedger) (i : Nat) (k : Int) : Int :=
  match L.contents with
  | none => 0
  | some c =>
    let k := min k L.completions
    if k ≤ 0 then 0 else match c.init with
      | some j => (if j = i then L.count else 0) + (k - 1) * c.most i
      | none => k * c.most i

/-- Phase in which the next arrival of `roles[i]` falls after its first `a` arrivals, under
the lockstep contents with the share assignment `shares` (at most K + 1); every byte
belongs to phase 1 if no phase completes. -/
def SlotLedger.phaseOf (L : SlotLedger) (shares : Array Int) (i : Nat) (a : Int) : Option Int :=
  if L.completions ≤ 0 then some 1
  else match L.contents with
    | none => none
    | some c =>
      let (a, first) := match c.init with
        | some j => (if j = i then a - L.count else a, 2)
        | none => (a, 1)
      let sh := shares[i]!
      if a < 0 then some 1
      else if sh ≤ 0 then none
      else some (min (a / sh + first) (L.completions + 1))

/-- Apply `f` to the entry of `role` (created on the role's first event on the slot), then
`g` to the ledger. Each structure is consumed once, so array pushes stay in place. -/
def SlotLedger.record (L : SlotLedger) (loc : Loc) (role : Nat) (f : RoleSlot → RoleSlot)
    (g : SlotLedger → SlotLedger) : SlotLedger :=
  let L := if L.used then L else { L with used := true, firstLoc := loc }
  let fresh : RoleSlot := { role, waits := #[], arrivals := #[], tx := #[], firstCommit := none }
  let mine := match L.roles.back? with
    | some rs => rs.role == role
    | none => false
  g (if mine then { L with roles := L.roles.modify (L.roles.size - 1) f }
     else { L with roles := L.roles.push (f fresh) })

/-- `record` on slot number `i` of the ledger array. -/
def bump (L : Array SlotLedger) (i : Nat) (loc : Loc) (role : Nat) (f : RoleSlot → RoleSlot)
    (g : SlotLedger → SlotLedger) : Array SlotLedger :=
  L.modify i (·.record loc role f g)

/-! ## Happens-before -/

/-- A wait in its role's program order: (trace position, ledger slot, phase lower bound). -/
abbrev WaitPos := Nat × Nat × Int

/-- Arrivals on ledger slot `slot` that may happen before the event at position `pos` of
role `role`, or some number at least `need` once that is established. Per role, `cuts` is
the first position from which every event is definitely after that event: `role`'s own
position, and for every other role how far it can run (a least fixpoint, from its start):
past each of its waits whose phase bound the arrivals before the cuts can complete (the
other roles' runs so far and `role`'s events before `pos`), up to the first it cannot pass.
In an execution in which the event happens, every other role is at most at its cut when it
does (each wait a role passed returned on arrivals issued before it, so before the cuts,
by induction over the execution), so the arrivals before the cuts bound those that may
precede the event; an arrival counts at the event that issues it, which is not later than
the arrival itself. A role that waits on a phase only arrivals after its own cut complete
(two roles each waiting for the other's later arrivals) stops there. Each round advances
some cut past a wait, so `waits + roles + 1` rounds reach the fixpoint. -/
def arrivalsMayPrecede (L : Array SlotLedger) (waits : Array (Array WaitPos)) (sizes : Array Nat)
    (role pos slot : Nat) (need : Int) (ref : Bool := false) : Int := Id.run do
  let mut cuts := (Array.replicate sizes.size 0).modify role fun _ => pos
  let mut next := Array.replicate waits.size 0  -- per role, the first wait not yet passed
  for _ in [0:waits.foldl (· + ·.size) (sizes.size + 1)] do
    let mut changed := false
    for r in [0:waits.size] do
      if r == role then continue
      let ws := waits[r]!
      let mut j := next[r]!
      let mut c := cuts[r]!
      while j < ws.size do
        let (p, s, k) := ws[j]!
        c := max c p
        -- (`ref`: the arrivals with a copy of the cuts, as they were computed before)
        let before := if ref then L[s]!.arrivedBefore (cuts.modify r fun _ => c) else L[s]!.arrivedBeforeWith cuts r c
        if 0 < k && before < k * L[s]!.count then break
        j := j + 1
      if j == ws.size then c := max c sizes[r]!
      if c != cuts[r]! || j != next[r]! then
        cuts := cuts.modify r fun _ => c
        next := next.modify r fun _ => j
        changed := true
    if need ≤ L[slot]!.arrivedBefore cuts then break
    if !changed then break
  return L[slot]!.arrivedBefore cuts

/-- `arrivalsMayPrecede`'s cuts at their least fixpoint (its rounds run until nothing changes,
with no early exit at `need`) before each position of `ps` (ascending) of role `role`. The
fixpoint grows with the position (the role's cut is its position, and more arrivals before the
cuts let the other roles pass more waits), so the rounds for a position start from the
fixpoint of the one before, each other role from its first wait not passed there, and reach the
fixpoint the rounds from the start would: each role's cut is passed over a wait at most once
for all of `ps`, where `arrivalsMayPrecede` passes over each again per position.
`arrivalsMayPrecede` returns less than `need` exactly when the arrivals on its slot before these
cuts are less than `need`: its rounds raise the cuts toward this fixpoint, return early only once
the arrivals reach `need`, and reach the fixpoint within their bound (`classify` reads the exact
early return only for a stale wait's line). -/
def mayPrecedeCuts (L : Array SlotLedger) (waits : Array (Array WaitPos)) (sizes : Array Nat)
    (role : Nat) (ps : Array Nat) : Array (Array Nat) := Id.run do
  let mut cuts := Array.replicate sizes.size 0
  let mut next := Array.replicate waits.size 0  -- per role, the first wait not yet passed
  let mut out := Array.emptyWithCapacity ps.size
  for pos in ps do
    cuts := cuts.modify role fun _ => pos
    for _ in [0:waits.foldl (· + ·.size) (sizes.size + 1)] do
      let mut changed := false
      for r in [0:waits.size] do
        if r == role then continue
        let ws := waits[r]!
        let mut j := next[r]!
        let mut c := cuts[r]!
        for _ in [next[r]!:ws.size] do
          let (p, s, k) := ws[j]!
          c := max c p
          if 0 < k && L[s]!.arrivedBeforeWith cuts r c < k * L[s]!.count then break
          j := j + 1
        if j == ws.size then c := max c sizes[r]!
        if c != cuts[r]! || j != next[r]! then
          cuts := cuts.modify r fun _ => c
          next := next.modify r fun _ => j
          changed := true
      if !changed then break
    out := out.push cuts
  return out

/-- Per role, its waits grouped by ledger slot: (slot, (trace position, phase bound) in
program order). -/
abbrev WaitsBySlot := Array (Array (Nat × Array (Nat × Int)))

def WaitsBySlot.of (waits : Array (Array WaitPos)) : WaitsBySlot :=
  waits.map fun ws => (ws.foldl (init := ((#[] : Array (Nat × Array (Nat × Int))), ({} : Std.HashMap Nat Nat)))
    fun (acc, at_) (p, s, k) =>
      match at_[s]? with
      | some j => (acc.modify j fun (s, xs) => (s, xs.push (p, k)), at_)
      | none => (acc.push (s, #[(p, k)]), at_.insert s acc.size)).1

/-- First index `i < n` satisfying `p`, by `searchFirst`'s bisection (the same probes:
`searchFirst xs q` is `searchFirstIdx xs.size (q xs[·]!)`). -/
@[specialize] def searchFirstIdx (n : Nat) (p : Nat → Bool) : Nat := Id.run do
  let mut lo := 0
  let mut hi := n
  for _ in [0:n + 1] do
    if lo ≥ hi then break
    let mid := (lo + hi) / 2
    if p mid then hi := mid else lo := mid + 1
  return lo

/-- The arrivals of every entry of every slot's `roles` (`RoleSlot.arrivals`), as flat arrays of
scalars: a bisection of `RoleSlot.arrivals` reads a pair, a heap object, at every probe, and
counts its references, which the threads that share a ledger contend for. Entry `j` of slot `s`
is flat entry `e = slotBase[s] + j`, of role `role[e]`; its arrivals' trace positions and running
totals are `pos` and `tot` from `start[e]` up to `start[e + 1]`. Built once per ledger by `of`
for the bisections of `saturate`, `groupStep` and `mayBeforeReturn` (`ArrIx.before`,
`ArrIx.credit`), which give `RoleSlot.arrivedBefore`'s and `creditArrivals`' answers with the
same probes. -/
structure ArrIx where
  slotBase : Array Nat
  start : Array Nat
  role : Array Nat
  pos : Array Nat
  tot : Array Int
  deriving Inhabited

def ArrIx.of (L : Array SlotLedger) : ArrIx := Id.run do
  let mut slotBase : Array Nat := Array.emptyWithCapacity (L.size + 1)
  let mut start : Array Nat := #[]
  let mut role : Array Nat := #[]
  let mut pos : Array Nat := #[]
  let mut tot : Array Int := #[]
  for l in L do
    slotBase := slotBase.push role.size
    for rs in l.roles do
      start := start.push pos.size
      role := role.push rs.role
      for a in rs.arrivals do
        pos := pos.push a.1
        tot := tot.push a.2
  slotBase := slotBase.push role.size
  start := start.push pos.size
  return { slotBase, start, role, pos, tot }

/-- `(L[s]!.roles[j]!).arrivedBefore cut` for flat entry `e` of `ArrIx.of L` (`slotBase[s] + j`). -/
@[inline] def ArrIx.before (x : ArrIx) (e cut : Nat) : Int :=
  let lo := x.start[e]!
  match searchFirstIdx (x.start[e + 1]! - lo) fun i => x.pos[lo + i]! ≥ cut with
  | 0 => 0
  | i => x.tot[lo + i - 1]!

/-- `L[s]!.arrivedBefore cuts` for `x = ArrIx.of L`. -/
def ArrIx.slotBefore (x : ArrIx) (s : Nat) (cuts : Array Nat) : Int := Id.run do
  let mut n : Int := 0
  for e in [x.slotBase[s]!:x.slotBase[s + 1]!] do
    n := n + x.before e cuts[x.role[e]!]!
  return n

/-- `creditArrivals (L[s]!.roles[j]!).arrivals warps share m` for flat entry `e` of
`x = ArrIx.of L`. -/
@[inline] def ArrIx.credit (x : ArrIx) (e : Nat) (warps : Nat) (share : Int → Int) (m : Int) : Nat × Nat :=
  let lo := x.start[e]!
  let size := x.start[e + 1]! - lo
  let a := searchFirstIdx size fun i => x.tot[lo + i]! ≥ m
  if m ≤ 0 || a ≥ size then (0, 0) else
  let before := if a = 0 then 0 else x.tot[lo + a - 1]!
  let n := x.tot[lo + a]! - before
  let reached := x.pos[lo + a]! + 1
  if warps ≤ 1 || m - before > n - share n then (reached, reached)
  else (reached, if a = 0 then 0 else x.pos[lo + a - 1]! + 1)

/-- `arrivalsMayPrecede`'s cuts at their fixpoint for the return of the wait at position
`pos` of `role` (P1-1, `precise`): per role, the first trace position from which every
event surely follows that return. Initially `role`'s own suffix from the wait; a wait of a
role joins (with the rest of its role) when the arrivals on its slot before the cuts cannot
complete its phase bound, or (`bytes`) the bytes landing on it before the cuts cannot fill
the expect_tx bytes that phase needs (module doc, "Bytes carry order"; through the slots'
`TxIndex` `ix`), since it cannot return before the wait does. The phase bounds of
a role's waits on one slot do not decrease in program order, so the first such wait per
(role, slot) is found by binary search. Each round but the last lowers some cut to an
earlier wait, so `waits + 1` rounds reach the fixpoint (stopping earlier would only leave
cuts higher, which is still sound). -/
def returnCuts (L : Array SlotLedger) (ws : WaitsBySlot) (sizes : Array Nat) (role pos : Nat)
    (bytes : Bool := false) (own : Nat → Nat → Array Nat := fun _ _ => #[])
    (ix : Array TxIndex := #[]) : Array Nat := Id.run do
  let mut cuts := sizes.modify role fun _ => pos
  for _ in [0:ws.foldl (fun n r => r.foldl (fun n x => n + x.2.size) n) 1] do
    let mut changed := false
    for r in [0:ws.size] do
      for (s, xs) in ws[r]! do
        let l := L[s]!
        let before := l.arrivedBefore cuts
        -- with `bytes`: nor the bytes its phase needs (module doc, "Bytes carry order");
        -- both bounds grow with the phase, so the first wait is still found by bisection (a
        -- slot without expect_tx bytes needs none)
        let bytes := bytes && l.expectBytes > 0
        let landed := if bytes then l.landedBefore ix[s]! cuts else 0
        let first := searchFirst xs fun (_, k) => before < k * l.count || (bytes && landed < l.bytesNeeded ix[s]! k)
        let i := if !(bytes && l.roles.any (·.lander)) then first else
            -- a lander's slot: only loads that the wait's own return does not surely
            -- precede (`own`) can fill its phase; no longer monotone, so a scan, but only
            -- of the waits before `first` (own cuts only lower the landed bytes)
            ((xs.extract 0 first).findIdx? fun (p, k) =>
              l.landedBefore ix[s]! (meetCuts cuts (own r p)) < l.bytesNeeded ix[s]! k).getD first
        match xs[i]? with
        | some (p, _) =>
          if p < cuts[r]! then
            cuts := cuts.modify r fun _ => p
            changed := true
        | none => pure ()
    if !changed then break
  return cuts

/-- `returnCuts`' cuts computed from below (a least fixpoint): the event at position `pos` of
`role` is its own cut, and every other role's cut starts at its first wait (`waits`: per role
its waits in program order with their phase bounds) and moves to its next wait while the
arrivals on the wait's slot before the cuts, and (`bytes`) the bytes landing on it before them
(module doc, "Bytes carry order"; on a lander's slot only the loads its own return does not
surely precede, `own`), can complete the wait's phase bound, until every cut is at a wait they
cannot complete (or at its role's end). Sound by induction over time: were the first of those
waits to return before the event to happen, every role would still be before its cut, so its
phase would lack arrivals or bytes. Never above `returnCuts` (the greatest fixpoint), and lower
where roles wait on each other in a cycle: CTAs that exchange partial sums each round, each
sending only after its own empty slot collected the others' releases, whose waits for a round
need the bytes of the waiting role's own later copies, so `returnCuts` lets the others run
ahead of it. Each round but the last moves some cut by one wait, so `waits + 1` rounds reach
it. -/
def returnCutsBelow (L : Array SlotLedger) (waits : Array (Array WaitPos)) (sizes : Array Nat) (role pos : Nat)
    (bytes : Bool := false) (own : Nat → Nat → Array Nat := fun _ _ => #[]) (ix : Array TxIndex := #[]) :
    Array Nat := Id.run do
  -- the conditions of the loop below are mirrored in `returnCutsBelowChain`: change both
  let n := sizes.size
  let cutsOf (at_ : Array Nat) : Array Nat := (Array.range n).map fun r =>
    if r == role then pos else match waits[r]![at_[r]!]? with
      | some (p, _, _) => p
      | none => sizes[r]!
  let mut at_ : Array Nat := Array.replicate n 0
  for _ in [0:waits.foldl (fun k ws => k + ws.size) 1] do
    let cuts := cutsOf at_
    let mut changed := false
    for r in [0:n] do
      if r == role then continue
      let mut i := at_[r]!
      while i < waits[r]!.size do
        let (p, s, k) := waits[r]![i]!
        let l := L[s]!
        if 0 < k && l.arrivedBefore cuts < k * l.count then break
        if bytes && 0 < k then
          let c := if l.roles.any (·.lander) then meetCuts cuts (own r p) else cuts
          if l.landedBefore ix[s]! c < l.bytesNeeded ix[s]! k then break
        i := i + 1
      if i != at_[r]! then
        at_ := at_.set! r i
        changed := true
    if !changed then break
  return cutsOf at_

/-- Per role `q`, the roles of `ws` that wait on a slot `q` has an entry of (arrivals or
landings), whose step in `returnCutsBelowChain` reads `q`'s cut, each once. -/
def roleReaders (L : Array SlotLedger) (ws : WaitsBySlot) (n : Nat) : Array (Array Nat) := Id.run do
  let mut out : Array (Array Nat) := Array.replicate n #[]
  for g in ws, r in [0:ws.size] do
    for (s, _) in g do
      for rs in L[s]!.roles do
        if rs.role < n && (out[rs.role]!.back? != some r) then out := out.modify rs.role (·.push r)
  return out

/-- `returnCutsBelow L waits sizes role p bytes own ix` for each position `p` of `ps`, the
positions of some of `role`'s waits in ascending order.

`returnCutsBelow` raises the other roles' cuts from the first wait of each role, `x ↦ x ⊔ G x`
for the monotone `G` of its rounds (more events before the cuts let more waits return), round
by round until nothing changes: the least fixpoint above its start. That fixpoint grows with
`p` (the asking role's cut is `p` itself), so the fixpoint for `p` is also the least one above
the fixpoint of the position before it in `ps`, and the steps from there reach it. So each
position starts from the previous fixpoint instead of from the first waits, and each role
passes each of its waits once for all of `ps`.

A step moves one role past the waits that return under the current cuts. Each step from a state
below the least fixpoint stays below it, and a state in which no role can pass is a fixpoint
above the start, so any order of steps that tries a role again after a cut it reads moved
reaches the same fixpoint as the rounds. A role's step reads the cuts of the roles with an entry
(arrivals or landings) on the slots it waits on (`roleReaders`), so each round tries only the
readers of the roles that moved in the round before, where the rounds try every role in every
round. -/
def returnCutsBelowChain (L : Array SlotLedger) (waits : Array (Array WaitPos)) (sizes : Array Nat)
    (role : Nat) (ps : Array Nat) (bytes : Bool := false) (own : Nat → Nat → Array Nat := fun _ _ => #[])
    (ix : Array TxIndex := #[]) (ai : ArrIx := default) (ownW : Array (Array (Array Nat)) := #[])
    (needW : Array (Array Int) := #[]) (readersOf : Array (Array Nat) := #[]) : Array (Array Nat) := Id.run do
  -- (`ownW`, `needW`: per role and wait index, `own r p` on a lander's slot (empty elsewhere) and
  -- the bytes the wait's phase needs (`SlotLedger.bytesNeeded`), computed once for every chain)
  -- the conditions of a step are mirrored from `returnCutsBelow`'s loop: change both
  let n := sizes.size
  -- (`ai`: `SlotLedger.arrivedBefore` by `ArrIx.slotBefore`; per slot whether a lander lands on it)
  let lander := L.map (·.roles.any (·.lander))
  -- per role `q`, the roles whose step reads `q`'s cut (`roleReaders`; `readersOf` if given)
  let rd : Array (Array Nat) := if readersOf.isEmpty then roleReaders L (WaitsBySlot.of waits) n else readersOf
  let cutAt (r i : Nat) : Nat := match waits[r]![i]? with
    | some (p, _, _) => p
    | none => sizes[r]!
  let mut at_ : Array Nat := Array.replicate n 0
  let mut cuts : Array Nat := (Array.range n).map fun r => cutAt r 0
  let mut marked : Array Bool := Array.replicate n false
  let mut out : Array (Array Nat) := Array.emptyWithCapacity ps.size
  -- every round but the last passes a wait
  let rounds := waits.foldl (fun k ws => k + ws.size) 1
  for pos in ps do
    cuts := cuts.set! role pos
    -- the roles to try in this round: every role at the first position, then the readers of the
    -- roles that moved (the asking role at each later position, then those the round moved)
    let mut dirty : Array Nat := if out.isEmpty then Array.range n else rd[role]!
    for _ in [0:rounds] do
      if dirty.isEmpty then break
      let mut next : Array Nat := #[]
      for r in dirty do
        if r == role then continue
        let mut i := at_[r]!
        while i < waits[r]!.size do
          let (p, s, k) := waits[r]![i]!
          let l := L[s]!
          if 0 < k && (if ai.slotBase.isEmpty then l.arrivedBefore cuts else ai.slotBefore s cuts) < k * l.count then break
          if bytes && 0 < k then
            let o := if !lander[s]! then #[] else if ownW.isEmpty then own r p else ownW[r]![i]!
            let need := if needW.isEmpty then l.bytesNeeded ix[s]! k else needW[r]![i]!
            -- (`landedBeforeMeet`: `landedBefore` of the met cuts without building them)
            if l.landedBeforeMeet ix[s]! cuts o < need then break
          i := i + 1
          cuts := cuts.set! r (cutAt r i)
        if i != at_[r]! then
          at_ := at_.set! r i
          for r' in rd[r]! do
            if !marked[r']! then
              marked := marked.set! r' true
              next := next.push r'
      for r in next do
        marked := marked.set! r false
      dirty := next
    out := out.push cuts
  return out

/-- `mayBeforeReturn` as it was computed before `returnCutsChain`, one `returnCuts` (`below`: `returnCutsBelow`) per
wait in sequence (KV/SelfCheck.lean compares the two). -/
def mayBeforeReturnRef (L : Array SlotLedger) (waits : Array (Array WaitPos)) (sizes : Array Nat)
    (bytes : Bool := false) (keep : SlotLedger → Bool := fun _ => false) (below : Bool := false)
    (known : Option (Nat → Nat → Array Int) := none) : Array (Array (Array Int)) :=
  let ws := WaitsBySlot.of waits
  let several (l : SlotLedger) : Bool := (l.roles.filter (!·.arrivals.isEmpty)).size > 1
  -- the waits computed here: on a slot with several arriving roles unless `known` gives
  -- theirs (role, trace position), and on the slots `keep` names
  let todo (l : SlotLedger) : Bool := if several l then known.isNone else keep l
  let any := waits.any (·.any fun (_, s, _) => todo L[s]!)
  -- with `bytes`: the cuts of each wait's own return on a lander's slot (arrivals only)
  let own : Std.HashMap (Nat × Nat) (Array Nat) := if !bytes || !any then {} else
    waits.zipIdx.foldl (init := {}) fun m (xs, r) => xs.foldl (init := m) fun m (p, s, _) =>
      if L[s]!.roles.any (·.lander) then m.insert (r, p) (returnCuts L ws sizes r p) else m
  let ix := if bytes && any then L.map (·.txIndex) else #[]
  waits.mapIdx fun r xs => xs.map fun (p, s, _) =>
    let l := L[s]!
    if !todo l then (if several l then (known.map (· r p)).getD #[] else #[]) else
    let cuts := if below then returnCutsBelow L waits sizes r p bytes (fun r p => own.getD (r, p) #[]) ix
      else returnCuts L ws sizes r p bytes (fun r p => own.getD (r, p) #[]) ix
    l.roles.map fun rs => rs.arrivedBefore cuts[rs.role]!

/-- What `returnCuts` reads about the waits of `WaitsBySlot` `ws` and does not depend on the
cuts, computed once for every wait of `mayBeforeReturn`: per role `r`, per slot group `g`
(`ws[r][g] = (s, xs)`), per wait `i` of `xs` with phase bound `k`: `k x count` (`arrivals`) and,
with `bytes`, the expect_tx bytes that phase needs (`needed`: `SlotLedger.bytesNeeded`) and,
on a slot a lander lands on, the cuts of the wait's own return (`own`: `returnCuts` without
`bytes`), and per slot whether a lander lands on it and its `TxIndex`. -/
structure ReturnPrep where
  arrivals : Array (Array (Array Int))
  needed : Array (Array (Array Int)) := #[]
  own : Array (Array (Array (Array Nat))) := #[]
  lander : Array Bool := #[]
  ix : Array TxIndex := #[]
  /-- Per group on a lander's slot (`groupStep`'s scan), whether every role's cut in the own
  cuts does not decrease from wait to wait, and the waits `i` (ascending) whose phase needs more
  bytes than land before their own cuts alone (`landedBeforeMeet` without `cuts`). -/
  ownMono : Array (Array Bool) := #[]
  short : Array (Array (Array Nat)) := #[]
  /-- The slots' arrivals as scalars (`ArrIx.of L`; empty: `SlotLedger.arrivedBefore`). -/
  ai : ArrIx := default

/-- One step of `returnCuts` for slot group `g` of role `r` (`ws[r][g] = (s, xs)`), from what `prep`
precomputed of `ws` (`own r p` is `prep.own[r][g][i]` for the wait `i` of the group, `ix` is
`prep.ix`): the position of the first of the group's waits that may block under `cuts` (with
`bytes`, the first one on a lander's slot whose bytes may be missing), if any. The bytes each
wait's phase needs and its own return's cuts are computed once per wait instead of at each
probe, and the scan of a lander's slot reads them in place, without meeting the cuts. -/
def groupStep (L : Array SlotLedger) (ws : WaitsBySlot) (prep : ReturnPrep) (cuts : Array Nat) (bytes : Bool)
    (r g : Nat) : Option Nat :=
  let (s, xs) := ws[r]![g]!
  let l := L[s]!
  let before := if prep.ai.slotBase.isEmpty then l.arrivedBefore cuts else prep.ai.slotBefore s cuts
  let landed := if bytes then l.landedBeforeMeet prep.ix[s]! cuts #[] else 0
  let ka := prep.arrivals[r]![g]!
  let kb := if bytes then prep.needed[r]![g]! else #[]
  let first := searchFirstIdx xs.size fun i => before < ka[i]! || (bytes && landed < kb[i]!)
  let i := if !(bytes && prep.lander[s]!) then first else Id.run do
    let own := prep.own[r]![g]!
    let ix := prep.ix[s]!
    let scan (lo hi : Nat) : Option Nat := Id.run do
      for i in [lo:hi] do
        if l.landedBeforeMeet ix cuts own[i]! < kb[i]! then return some i
      return none
    if !prep.ownMono[r]![g]! then return (scan 0 first).getD first
    -- Per role j landing on the slot, the first wait from which its own cut is at least its cut:
    -- before every such wait, the met cuts are the own cuts (`short` decides the wait); from the
    -- last one on, they are `cuts`, whose landed bytes cover every wait before `first`.
    let ts := (Array.range l.roles.size).filterMap fun j =>
      if ix.loadPos[j]!.isEmpty then none else
        let q := l.roles[j]!.role
        some (searchFirstIdx first fun i => own[i]![q]! ≥ cuts[q]!)
    let lo := ts.foldl min first
    let hi := ts.foldl max 0
    match prep.short[r]![g]![0]? with
    | some i => if i < lo then return i
    | none => pure ()
    return (scan lo (min hi first)).getD first
  xs[i]?.map (·.1)

/-- Per role `q`, the slot groups `(r, g)` of `ws` whose `groupStep` reads `q`'s cut: those on a
slot `q` has an entry of (arrivals or landings). -/
def readers (L : Array SlotLedger) (ws : WaitsBySlot) (n : Nat) : Array (Array (Nat × Nat)) := Id.run do
  let mut out := Array.replicate n #[]
  for r in [0:ws.size] do
    for g in [0:ws[r]!.size] do
      for rs in L[ws[r]![g]!.1]!.roles do
        out := out.modify rs.role (·.push (r, g))
  return out

/-- `returnCuts L ws sizes role p bytes own ix` (`groupStep`'s `prep`) for each position `p` of
`ps`, the positions of some of `role`'s waits in descending order: per role, the first trace
position from which every event surely follows the return of the wait at `p`.

`returnCuts` lowers the cuts from `sizes` with `role` at `p`, `x ↦ x ⊓ G x` for the
monotone `G` of `groupStep` (fewer events before the cuts block earlier waits), round by round
until nothing changes: the greatest fixpoint below its start. That fixpoint grows with `p`, so
the fixpoint for `p` is also the greatest one below the fixpoint of the position after it in
`ps` met with `role` at `p` (which lies between them), and any order of steps that repeats a
group's step after a cut it reads changed reaches it. So each position starts from the
previous fixpoint and repeats only the steps of the groups that read a lowered cut
(`readers`), where `returnCuts` repeats every group's step in every round from the start. -/
def returnCutsChain (L : Array SlotLedger) (ws : WaitsBySlot) (sizes : Array Nat) (prep : ReturnPrep)
    (rd : Array (Array (Nat × Nat))) (role : Nat) (ps : Array Nat) (bytes : Bool := false) :
    Array (Array Nat) := Id.run do
  -- flat ids of the groups, for the queue's membership
  let base : Array Nat := ws.foldl (init := #[0]) fun acc gs => acc.push (acc.back! + gs.size)
  let total := base.back!
  let all : Array (Nat × Nat) := (Array.range ws.size).flatMap fun r => (Array.range ws[r]!.size).map (r, ·)
  let mut prev := sizes
  let mut out : Array (Array Nat) := Array.emptyWithCapacity ps.size
  -- the queue's membership, all false between positions (each position empties its queue)
  let mut queued : Array Bool := Array.replicate total false
  for pos in ps do
    let mut cuts := prev.modify role fun c => min c pos
    let mut queue : Array (Nat × Nat) :=
      if out.isEmpty then all else if cuts[role]! < prev[role]! then rd[role]! else #[]
    for (r, g) in queue do
      queued := queued.set! (base[r]! + g) true
    let mut head := 0
    -- every step lowers a cut to one of its role's wait positions or queues nothing
    for _ in [0:total * (ws.foldl (fun n gs => gs.foldl (fun n x => n + x.2.size) n) 1) + 1] do
      if head ≥ queue.size then break
      let (r, g) := queue[head]!
      head := head + 1
      queued := queued.set! (base[r]! + g) false
      if let some p := groupStep L ws prep cuts bytes r g then
        if p < cuts[r]! then
          cuts := cuts.modify r fun _ => p
          for (r', g') in rd[r]! do
            if !queued[base[r']! + g']! then
              queued := queued.set! (base[r']! + g') true
              queue := queue.push (r', g')
    -- (a queue the step bound left non-empty: its members back to false)
    for j in [head:queue.size] do
      let (r, g) := queue[j]!
      queued := queued.set! (base[r]! + g) false
    prev := cuts
    out := out.push cuts
  return out

/-- A map over an array that equals `Array.map` (`eq`), run as `run`: `parMap`'s tasks or a plain
loop. Every two are equal (`Subsingleton`), so what a function computes with one it computes with
any: the choice is its cost only. `Run.ledgersPar` maps the clusters in parallel and a cluster's
roles in parallel only in a large cluster (`ArrayMap.forCluster`): tasks that spawn tasks and
wait for them make lean's worker pool start a thread per waiting task, which with thousands of
small clusters costs far more than their roles' work. -/
structure ArrayMap where
  run : {α β : Type} → (α → β) → Array α → Array β
  eq : ∀ {α β : Type} (f : α → β) (xs : Array α), run f xs = xs.map f

/-- `parMap`: the elements in parallel tasks. -/
def ArrayMap.par : ArrayMap := ⟨parMap, parMap_eq⟩

/-- `Array.map`: the elements one after another. -/
def ArrayMap.seq : ArrayMap := ⟨Array.map, fun _ _ => rfl⟩

instance : Subsingleton ArrayMap where
  allEq a b := by
    cases a with
    | mk ra ea =>
      cases b with
      | mk rb eb =>
        have h : (@ra) = (@rb) := by
          funext α β f xs
          rw [ea, eb]
        subst h
        rfl

/-- Per wait of `waits` (indexed alike), the arrivals of each entry of its slot's `roles`
that may precede its return (`returnCuts`), for `SlotLedger.needsWith`; empty on a slot
with at most one arriving role, where they add nothing to `needs`, unless `keep` holds for
the slot (P1-2's `all` credit reads them there too). Each wait's cuts are `returnCutsChain`'s,
from one `ReturnPrep`, a chain per role (its waits in descending position), the roles in
parallel tasks (`below`: the cuts from below, `returnCutsBelowChain`, its waits in ascending
position); `known` gives the arrivals of the waits on a slot with several arriving roles, which
are then not computed here; `ref`: `mayBeforeReturnRef`. -/
def mayBeforeReturn (L : Array SlotLedger) (waits : Array (Array WaitPos)) (sizes : Array Nat)
    (bytes : Bool := false) (keep : SlotLedger → Bool := fun _ => false) (ref : Bool := false)
    (below : Bool := false) (known : Option (Nat → Nat → Array Int) := none) (m : ArrayMap := .par) :
    Array (Array (Array Int)) :=
  if ref then mayBeforeReturnRef L waits sizes bytes keep below known else
  let ws := WaitsBySlot.of waits
  let lander := L.map (·.roles.any (·.lander))
  let ix := if bytes then L.map (·.txIndex) else #[]
  let ai := ArrIx.of L
  let prep0 : ReturnPrep :=
    { arrivals := ws.map (·.map fun (s, xs) => xs.map fun (_, k) => k * L[s]!.count), lander, ix, ai,
      needed := if !bytes then #[] else ws.map (·.map fun (s, xs) => xs.map fun (_, k) => L[s]!.bytesNeeded ix[s]! k) }
  let rd := readers L ws sizes.size
  -- per role, the cuts after the given waits `(slot group, index in it, position)`, by
  -- `returnCutsChain` in descending position, the roles in parallel
  let chains (prep : ReturnPrep) (bytes : Bool) (sel : Array (Array (Nat × Nat × Nat))) :
      Array (Array ((Nat × Nat × Nat) × Array Nat)) :=
    m.run (fun r =>
      let xs := sel[r]!.mergeSort (fun a b => a.2.2 ≥ b.2.2)
      xs.zip (returnCutsChain L ws sizes prep rd r (xs.map (·.2.2)) bytes)) (Array.range sel.size)
  -- the cuts of each wait's own return on a lander's slot (without bytes)
  let own : Array (Array (Array (Array Nat))) := if !bytes then #[] else
    let sel := ws.map fun groups => groups.zipIdx.flatMap fun ((s, xs), g) =>
      if lander[s]! then xs.zipIdx.map fun ((p, _), i) => (g, i, p) else #[]
    Id.run do
      let mut out := ws.map (·.map fun (s, xs) => if lander[s]! then Array.replicate xs.size #[] else #[])
      for (cs, r) in (chains prep0 false sel).zipIdx do
        for ((g, i, _), c) in cs do
          out := out.modify r (·.modify g (·.set! i c))
      return out
  -- per lander group, whether the own cuts grow from wait to wait, and the waits whose bytes
  -- fall short already before their own cuts
  let ownMono := if !bytes then #[] else ws.mapIdx fun r groups => groups.mapIdx fun g (s, xs) =>
    lander[s]! && (List.range (xs.size - 1)).all fun i =>
      let (a, b) := (own[r]![g]![i]!, own[r]![g]![i + 1]!)
      (List.range a.size).all fun q => a[q]! ≤ b[q]!
  let short := if !bytes then #[] else ws.mapIdx fun r groups => groups.mapIdx fun g (s, xs) =>
    if !lander[s]! then #[] else
      let l := L[s]!
      let kb := prep0.needed[r]![g]!
      (Array.range xs.size).filter fun i =>
        let o := own[r]![g]![i]!
        l.landedBeforeMeet ix[s]! o o < kb[i]!
  let prep := { prep0 with own, ownMono, short }
  -- the waits whose slot has two arriving roles (or `keep`), by role: (group, index, position)
  let gidx : Array (Std.HashMap Nat Nat) := ws.map fun gs => gs.zipIdx.foldl (init := {}) fun m ((s, _), g) => m.insert s g
  let sel := waits.zipIdx.map fun (xs, r) => Id.run do
    let mut out := #[]
    let mut seen : Array Nat := Array.replicate ws[r]!.size 0  -- per group, waits so far
    for (p, s, _) in xs do
      let g := gidx[r]![s]!
      let l := L[s]!
      -- as `mayBeforeReturnRef`: with `known`, only the slots `keep` names are computed here
      if (if (l.roles.filter (!·.arrivals.isEmpty)).size > 1 then known.isNone else keep l) then
        out := out.push (g, seen[g]!, p)
      seen := seen.modify g (· + 1)
    return out
  -- per role and wait index: its own cuts on a lander's slot, and the bytes its phase needs
  let (ownW, needW) : Array (Array (Array Nat)) × Array (Array Int) := if !bytes || !below then (#[], #[]) else
    (waits.mapIdx fun r xs => Id.run do
      let mut out : Array (Array Nat) := Array.emptyWithCapacity xs.size
      let mut seen : Array Nat := Array.replicate ws[r]!.size 0
      for (_, s, _) in xs do
        let g := gidx[r]![s]!
        out := out.push (if lander[s]! then own[r]![g]![seen[g]!]! else #[])
        seen := seen.modify g (· + 1)
      return out,
     waits.map (·.map fun (_, s, k) => if 0 < k then L[s]!.bytesNeeded ix[s]! k else 0))
  let rdB := if below then roleReaders L ws sizes.size else #[]
  let chainsBelow (sel : Array (Array (Nat × Nat × Nat))) : Array (Array ((Nat × Nat × Nat) × Array Nat)) :=
    m.run (fun r =>
      let xs := sel[r]!.mergeSort (fun a b => a.2.2 ≤ b.2.2)
      xs.zip (returnCutsBelowChain L waits sizes r (xs.map (·.2.2)) bytes
        (fun _ _ => #[]) ix ai ownW needW rdB)) (Array.range sel.size)
  let cutsAt : Array (Std.HashMap Nat (Array Nat)) :=
    (if below then chainsBelow sel else chains prep bytes sel).map fun cs =>
      cs.foldl (init := {}) fun m ((_, _, p), c) => m.insert p c
  waits.zipIdx.map fun (xs, r) => xs.map fun (p, s, _) =>
    match cutsAt[r]![p]? with
    | some cuts => (Array.range L[s]!.roles.size).map fun j =>
      let e := ai.slotBase[s]! + j
      ai.before e cuts[ai.role[e]!]!
    | none =>
      if (L[s]!.roles.filter (!·.arrivals.isEmpty)).size > 1 then (known.map (· r p)).getD #[] else #[]

/-- The arrivals that may precede each wait's return that `ledger` with `precise` kept
(`WaitRec.may`), by (role, trace position) (`keptMay`), for `mayBeforeReturn`'s `known`
(`KeptMay.get`). -/
structure KeptMay where
  /-- One `Nat` key per (role, position) (`KeptMay.key`), where a pair would be a heap object per
  wait of the cluster, built and looked up for every one of them. -/
  map : Std.HashMap Nat (Array Int)

def KeptMay.key (r p : Nat) : Nat := (r <<< 40) + p

/-- A map, built once per call: a definition whose value is a function is compiled with that
function's arguments as its own, so a map bound before a `fun r p => ...` would be built again at
every lookup. -/
def keptMay (L : Array SlotLedger) : KeptMay :=
  { map := L.foldl (init := {}) fun m l => l.roles.foldl (init := m) fun m rs => rs.waits.foldl (init := m) fun m w =>
      if w.may.isEmpty then m else m.insert (KeptMay.key rs.role w.pos) w.may }

def KeptMay.get (m : KeptMay) (r p : Nat) : Array Int := m.map.getD (KeptMay.key r p) #[]

/-- Grow per-role trace prefixes `done` that surely happened before some event to a
fixpoint: a wait inside them returned, so its slot completed its phase bound k, and every
arriving role issued the arrivals phase k needs (`SlotLedger.needs`, with the lockstep
credit if `lockstep`; `needsWith` and the wait's entry of `may` if given), which puts its
prefix up to the last of them in `done`. Returns `(done, applied, every)`. With `warps`
(P1-1, `precise`: per role its warps), `done` is the prefix some warp of the role surely
issued (its waits there returned) and `every` the prefix every warp of it surely issued
(its arrivals there happened; `creditArrivals`, module doc "Partial credit"), grown from
the given `every`. Without `warps` (P0-2, P0-4), a role's arrive event counts as all its
warps' and `every` is `done`. `applied` counts, per role, the waits already applied (a
prefix of its waits). Each round applies at least one new wait, so `waits + 1` rounds
suffice. -/
def saturate (L : Array SlotLedger) (waits : Array (Array WaitPos)) (lockstep : Bool) (done applied : Array Nat)
    (may : Array (Array (Array Int)) := #[]) (warps : Array Nat := #[]) (every : Array Nat := #[])
    (lands : Array (Array (Array (Int × Nat))) := #[]) (ai : Option ArrIx := none) :
    Array Nat × Array Nat × Array Nat := Id.run do
  let mut done := done
  let mut every := if every.isEmpty then Array.replicate done.size 0 else every
  let mut applied := applied
  for _ in [0:waits.foldl (· + ·.size) 1] do
    let mut changed := false
    for r in [0:waits.size] do
      for i in [applied[r]!:waits[r]!.size] do
        let (p, s, k) := waits[r]![i]!
        if p ≥ done[r]! then break
        applied := applied.modify r (· + 1)
        changed := true
        let l := L[s]!
        let mw := (may[r]?.bind (·[i]?)).getD #[]
        match ai with
        | some x =>
          -- (as below, the arrivals bisected as scalars, `ArrIx`)
          let base := x.slotBase[s]!
          for j in [0:l.roles.size] do
            let e := base + j
            let q := x.role[e]!
            let w := warps.getD q 1
            let (one, all) := x.credit e w (warpShare w lockstep) (l.needsWith j k lockstep mw)
            done := done.modify q (max · one)
            every := every.modify q (max · all)
            if !lands.isEmpty then
              let xs := (lands[s]?.bind (·[j]?)).getD #[]
              let c := searchFirst xs (·.1 > k)
              if c > 0 then done := done.modify q (max · (xs[c - 1]!.2 + 1))
        | none =>
          for (rs, j) in l.roles.zipIdx do
            let w := warps.getD rs.role 1
            let (one, all) := creditArrivals rs.arrivals w (warpShare w lockstep) (l.needsWith j k lockstep mw)
            done := done.modify rs.role (max · one)
            every := every.modify rs.role (max · all)
            -- `lands` (module doc, "Landers across rounds"): the landings of a lander put in
            -- phases up to `k` were issued before phase `k` completed
            let xs := (lands[s]?.bind (·[j]?)).getD #[]
            let c := searchFirst xs (·.1 > k)
            if c > 0 then done := done.modify rs.role (max · (xs[c - 1]!.2 + 1))
    if !changed then break
  return (done, applied, if warps.isEmpty then done else every)

/-- Per role, the length of its trace prefix that surely happened before the event at
position `pos` of role `role`, with the lockstep credit: the evidence for zero shares and
initialization arrivals (`decompose`), which can only make lockstep contents exist. -/
def surelyBefore (L : Array SlotLedger) (waits : Array (Array WaitPos)) (role pos : Nat) : Array Nat :=
  (saturate L waits true ((Array.replicate waits.size 0).modify role fun _ => pos) (Array.replicate waits.size 0)).1

/-- `saturate` before every position of `ps` (ascending) of role `role`, incrementally:
the prefixes before a later event of the role contain those before an earlier one. Per
position `(done, every)` (`saturate`); the event's own role is in `every` up to it only if
it is one warp. -/
def surelyBeforeAll (L : Array SlotLedger) (waits : Array (Array WaitPos)) (lockstep : Bool) (role : Nat)
    (ps : Array Nat) (may : Array (Array (Array Int)) := #[]) (warps : Array Nat := #[])
    (lands : Array (Array (Array (Int × Nat))) := #[]) (ai : Option ArrIx := none) :
    Array (Array Nat × Array Nat) := Id.run do
  let mut done := Array.replicate waits.size 0
  let mut every := Array.replicate waits.size 0
  let mut applied := Array.replicate waits.size 0
  let mut out := Array.emptyWithCapacity ps.size
  for p in ps do
    let own := if warps.getD role 1 ≤ 1 then every.modify role (max · p) else every
    let (d, a, e) := saturate L waits lockstep (done.modify role (max · p)) applied may warps own lands ai
    done := d
    applied := a
    every := e
    out := out.push (done, every)
  return out

/-- Per role `q`, `surelyBeforeAll L waits lockstep q (ps[q]) may warps lands (some x)` (`x`:
`ArrIx.of L`), for every role at once.

`saturate`'s credit of a wait depends on the wait only and joins (`max`) into the prefixes, and a
wait applies once its role's `done` passes its position, so the closure of a set of facts is the
join of the closures of each fact (as `TmemReuse.closuresScc`). The closure after the first
`i + 1` waits of role `q`, V(q, i + 1), is then the least solution of V(q, 0) = 0 and, for
w = `waits[q][i]` and f its credit (the `one`, `all` and landings of `saturate`, with `done[q]`
past w's position),

  V(q, i + 1) = f ⊔ V(q, i) ⊔ V(q', c q') for each role q',

`c q'` the number of waits of q' before f's `done[q']`. The nodes of a strongly connected component
share one value; Tarjan's components come each after every component it reaches. The closure
before position `p` of `q` is V(q, i) for the `i` waits of `q` before `p`, with `done[q]` (and, in a
role of one warp, `every[q]`) raised to `p`: raising it applies no other wait. One credit per wait,
where each role's `surelyBeforeAll` applies every wait its closures hold again. Without `warps`,
each `every` is its `done`, as `saturate` returns it. -/
def surelyBeforeAllRoles (L : Array SlotLedger) (waits : Array (Array WaitPos)) (lockstep : Bool)
    (ps : Array (Array Nat)) (x : ArrIx) (may : Array (Array (Array Int)) := #[]) (warps : Array Nat := #[])
    (lands : Array (Array (Array (Int × Nat))) := #[]) : Array (Array (Array Nat × Array Nat)) := Id.run do
  -- the credit mirrors `saturate`'s (and the edges its test that a wait applies once `done` passes
  -- its position): change them alike
  let n := waits.size
  let split := !warps.isEmpty
  let oneWarp (q : Nat) : Bool := warps.getD q 1 ≤ 1
  -- node `base[q] + i` is V(q, i + 1)
  let base : Array Nat := waits.foldl (init := #[0]) fun acc ws => acc.push (acc.back! + ws.size)
  let total := base.back!
  -- per node, its credit as updates (role, done, every), and its successors
  let mut cst : Array (Array (Nat × Nat × Nat)) := Array.emptyWithCapacity total
  let mut succ : Array (Array Nat) := Array.emptyWithCapacity total
  let mut edges := 0
  for q in [0:n] do
    let ws := waits[q]!
    for i in [0:ws.size] do
      let (p, s, k) := ws[i]!
      let l := L[s]!
      let mw := (may[q]?.bind (·[i]?)).getD #[]
      let eb := x.slotBase[s]!
      let mut ups : Array (Nat × Nat × Nat) := Array.emptyWithCapacity (l.roles.size + 1)
      let mut out : Array Nat := if i == 0 then #[] else #[base[q]! + i - 1]
      for j in [0:l.roles.size] do
        let e := eb + j
        let q' := x.role[e]!
        let w := warps.getD q' 1
        let (one, all) := x.credit e w (warpShare w lockstep) (l.needsWith j k lockstep mw)
        let mut d := one
        if !lands.isEmpty then
          let xs := (lands[s]?.bind (·[j]?)).getD #[]
          let c := searchFirst xs (·.1 > k)
          if c > 0 then d := max d (xs[c - 1]!.2 + 1)
        ups := ups.push (q', d, all)
        -- the waits of q' before position d; on q's own chain only a later node adds anything
        if d > 0 then
          let c := searchFirst waits[q']! (·.1 ≥ d)
          if c > 0 && !(q' == q && c ≤ i + 1) then out := out.push (base[q']! + c - 1)
      ups := ups.push (q, p + 1, 0)
      cst := cst.push ups
      edges := edges + out.size
      succ := succ.push out
  -- Tarjan's components, iteratively (as `TmemReuse.closuresScc`)
  let bot : Array Nat := Array.replicate n 0
  let mut index : Array Nat := Array.replicate total total
  let mut low : Array Nat := Array.replicate total 0
  let mut onStack : Array Bool := Array.replicate total false
  let mut comp : Array Nat := Array.replicate total total
  let mut stack : Array Nat := #[]
  let mut path : Array (Nat × Nat) := #[]
  let mut vals : Array (Array Nat) := Array.replicate total bot
  let mut valsE : Array (Array Nat) := if split then Array.replicate total bot else #[]
  let mut counter := 0
  let mut comps := 0
  for v0 in [0:total] do
    if index[v0]! != total then continue
    index := index.set! v0 counter
    low := low.set! v0 counter
    counter := counter + 1
    stack := stack.push v0
    onStack := onStack.set! v0 true
    path := path.push (v0, 0)
    -- each step moves a node past one of its successors or finishes it
    for _ in [0:total + edges + 1] do
      let some (v, k) := path.back? | break
      let sv := succ[v]!
      if k < sv.size then
        path := path.set! (path.size - 1) (v, k + 1)
        let u := sv[k]!
        if index[u]! == total then
          index := index.set! u counter
          low := low.set! u counter
          counter := counter + 1
          stack := stack.push u
          onStack := onStack.set! u true
          path := path.push (u, 0)
        else if onStack[u]! then
          low := low.set! v (min low[v]! index[u]!)
      else
        path := path.pop
        if let some (p, _) := path.back? then
          low := low.set! p (min low[p]! low[v]!)
        if low[v]! == index[v]! then
          let mut members : Array Nat := #[]
          for _ in [0:stack.size] do
            let y := stack.back!
            stack := stack.pop
            onStack := onStack.set! y false
            comp := comp.set! y comps
            members := members.push y
            if y == v then break
          let mut val := bot
          let mut valE := bot
          for y in members do
            for (q', d, a) in cst[y]! do
              val := val.modify q' (max · d)
              if split then valE := valE.modify q' (max · a)
            for u in succ[y]! do
              if comp[u]! != comps then
                let vu := vals[u]!
                val := (Array.range n).map fun j => max val[j]! vu[j]!
                if split then
                  let eu := valsE[u]!
                  valE := (Array.range n).map fun j => max valE[j]! eu[j]!
          for y in members do
            vals := vals.set! y val
            if split then valsE := valsE.set! y valE
          comps := comps + 1
  -- the closures before the asked positions
  let mut res : Array (Array (Array Nat × Array Nat)) := Array.emptyWithCapacity n
  for q in [0:n] do
    let qs := ps.getD q #[]
    let mut out : Array (Array Nat × Array Nat) := Array.emptyWithCapacity qs.size
    for p in qs do
      let i := searchFirst waits[q]! (·.1 ≥ p)
      let d := (if i == 0 then bot else vals[base[q]! + i - 1]!).modify q (max · p)
      let e := if !split then d else
        let e0 := if i == 0 then bot else valsE[base[q]! + i - 1]!
        if oneWarp q then e0.modify q (max · p) else e0
      out := out.push (d, e)
    res := res.push out
  return res

/-- The arrivals part of `completedIn`: if `byArrivals`, the arrive event at which the prefixes
`every` (`done` if empty) hold `phase x count` arrivals on ledger slot `slot`. -/
def completedByArrivals (L : Array SlotLedger) (locAt : Nat → Nat → Loc) (done : Array Nat) (slot : Nat)
    (phase : Int) (byArrivals : Bool) (every : Array Nat) : Option Evidence :=
  let l := L[slot]!
  let need := phase * l.count
  let every := if every.isEmpty then done else every
  if !byArrivals || need ≤ 0 || l.arrivedBefore every < need then none else
  -- the arrive event, in the role with the most arrivals in `every`, at which they reach `need`
  let ins : Array Int := l.roles.map fun rs => rs.arrivedBefore every[rs.role]!
  let all := ins.foldl (· + ·) 0
  let best := (Array.range ins.size).foldl (fun (b j : Nat) => if ins[j]! > ins[b]! then j else b) 0
  let rs := l.roles[best]!
  let a := rs.firstArrival (·.2 ≥ need - (all - ins[best]!))
  rs.arrivals[a]?.map fun (p, _) => { role := rs.role, loc := locAt rs.role p, wait := false }

/-- Phase `phase` of ledger slot `slot` completed within the prefixes `done` (which surely
happened before some event): a wait on the slot in them has a phase bound of at least
`phase`, or, if `byArrivals` (the slot's phases complete by arrivals alone), the prefixes
`every` (`done` if empty; `saturate`) hold `phase x count` arrivals. Returns the event
that shows it. -/
def completedIn (L : Array SlotLedger) (waits : Array (Array WaitPos)) (locAt : Nat → Nat → Loc)
    (done : Array Nat) (slot : Nat) (phase : Int) (byArrivals : Bool) (every : Array Nat := #[]) :
    Option Evidence := Id.run do
  for r in [0:waits.size] do
    for (p, s, k) in waits[r]! do
      if p ≥ done[r]! then break
      if s == slot && k ≥ phase then return some { role := r, loc := locAt r p, wait := true }
  return completedByArrivals L locAt done slot phase byArrivals every

/-- The waits of `waits` per role and slot, for `completedInIx`: per role, the slot of each of its
groups (`WaitsBySlot.of waits`), and whether the group's phase bounds do not decrease in program
order. -/
structure WaitIndex where
  groups : WaitsBySlot
  slotGroup : Array (Std.HashMap Nat Nat)
  mono : Array (Array Bool)

def WaitIndex.of (waits : Array (Array WaitPos)) : WaitIndex :=
  let groups := WaitsBySlot.of waits
  { groups,
    slotGroup := groups.map fun gs => gs.zipIdx.foldl (init := {}) fun m ((s, _), g) => m.insert s g,
    mono := groups.map (·.map fun (_, xs) => (List.range (xs.size - 1)).all fun i => xs[i]!.2 ≤ xs[i + 1]!.2) }

/-- `completedIn L waits locAt done slot phase byArrivals every` (`ix = WaitIndex.of waits`): the
first role whose waits before `done` include one on `slot` with a phase bound of at least
`phase`, that role's first such wait. A role's waits on one slot in program order with
non-decreasing bounds (`ix.mono`, the case of the bounds `waitBounds` makes of a
classification) are bisected: the first with a bound of at least `phase` is the wait, if it lies
before `done`, else none of them is; the other groups are scanned as `completedIn` does. -/
def completedInIx (L : Array SlotLedger) (ix : WaitIndex) (locAt : Nat → Nat → Loc)
    (done : Array Nat) (slot : Nat) (phase : Int) (byArrivals : Bool) (every : Array Nat := #[]) :
    Option Evidence := Id.run do
  for r in [0:ix.groups.size] do
    let some g := ix.slotGroup[r]![slot]? | continue
    let xs := ix.groups[r]![g]!.2
    if ix.mono[r]![g]! then
      if let some (p, _) := xs[searchFirst xs (·.2 ≥ phase)]? then
        if p < done[r]! then return some { role := r, loc := locAt r p, wait := true }
    else
      for (p, k) in xs do
        if p ≥ done[r]! then break
        if k ≥ phase then return some { role := r, loc := locAt r p, wait := true }
  return completedByArrivals L locAt done slot phase byArrivals every

/-- The highest phase bound of a wait on ledger slot `slot` within the prefixes `done` (0 if
none): on a slot with transaction bytes, the phases that surely completed before the event
the prefixes precede (`completedIn`). -/
def completedUpTo (waits : Array (Array WaitPos)) (done : Array Nat) (slot : Nat) : Int := Id.run do
  let mut k : Int := 0
  for r in [0:waits.size] do
    for (p, s, b) in waits[r]! do
      if p ≥ done[r]! then break
      if s == slot then k := max k b
  return k

/-- `completedUpTo waits` through an index of `waits` (`UpToIndex.of`): per role, its waits on
each slot in program order (`WaitIndex`) with the running maximum of their phase bounds, so the
waits of a role before `done[r]` on the slot are a prefix found by bisection. -/
structure UpToIndex where
  ix : WaitIndex
  /-- Per role, per group of `ix.groups`, the maximum phase bound of its first `i + 1` waits. -/
  maxes : Array (Array (Array Int))

def UpToIndex.of (waits : Array (Array WaitPos)) : UpToIndex :=
  let ix := WaitIndex.of waits
  { ix, maxes := ix.groups.map (·.map fun (_, xs) => (xs.foldl (init := (#[], (0 : Int))) fun (acc, m) (_, b) =>
      let m := max m b
      (acc.push m, m)).1) }

/-- `completedUpTo waits done slot` (`u = UpToIndex.of waits`). -/
def UpToIndex.completed (u : UpToIndex) (done : Array Nat) (slot : Nat) : Int := Id.run do
  let mut k : Int := 0
  for r in [0:u.ix.groups.size] do
    let some g := u.ix.slotGroup[r]![slot]? | continue
    let xs := u.ix.groups[r]![g]!.2
    let n := searchFirst xs (·.1 ≥ done[r]!)
    if 0 < n then k := max k u.maxes[r]![g]![n - 1]!
  return k

/-! ## Phase classification -/

/-- One classification round (module doc): the phase of every wait from the phase lower
bounds `bounds` of the previous round and the happens-before prefixes before each wait,
computed over them: `hb role pos` without and `hbCredited role pos` with the lockstep
credit, each `(done, every)` (`saturate`). The slots are classified in parallel tasks; a
completion is looked up through a `WaitIndex` of `bounds` (`completedInIx`; `ref`:
`completedIn`, and `arrivalsMayPrecede` with its reference arrivals). -/
def classify (L : Array SlotLedger) (bounds : Array (Array WaitPos)) (sizes : Array Nat)
    (hb hbCredited : Nat → Nat → Array Nat × Array Nat) (locAt : Nat → Nat → Loc) (precise : Bool := false)
    (ref : Bool := false) (m : ArrayMap := .par) : Array SlotLedger :=
  let ix := WaitIndex.of bounds
  let completed (d : Array Nat) (i : Nat) (k : Int) (plain : Bool) (e : Array Nat) : Option Evidence :=
    if ref then completedIn L bounds locAt d i k plain e else completedInIx L ix locAt d i k plain e
  -- per role, the least-fixpoint cuts before each of its waits that repeats the parity of its
  -- previous wait on the slot (the waits `arrivalsMayPrecede` is asked about; `mayPrecedeCuts`),
  -- the roles in parallel
  let repeats : Array (Array Nat) := L.foldl (init := Array.replicate sizes.size #[]) fun acc l =>
    if !l.used then acc else l.roles.foldl (init := acc) fun acc rs =>
      (List.range rs.waits.size).foldl (init := acc) fun acc j =>
        if 0 < j && rs.waits[j]!.parity == rs.waits[j - 1]!.parity then acc.modify rs.role (·.push rs.waits[j]!.pos)
        else acc
  let cutsAt : Array (Std.HashMap Nat (Array Nat)) := if ref then #[] else
    m.run (fun r =>
      -- (a role's waits slot after slot: a merge sort, which `Array.qsort` degrades on)
      let ps := repeats[r]!.mergeSort (· ≤ ·)
      ((mayPrecedeCuts L bounds sizes r ps).zip ps).foldl (init := {}) fun m (c, p) => m.insert p c)
      (Array.range sizes.size)
  m.run (fun (l, i) => if !l.used then l else
    { l with roles := l.roles.map fun rs => Id.run do
      let surely (w : WaitRec) (k : Int) : Option Evidence :=
        let (d, e) := hb rs.role w.pos
        completed d i k l.byArrivals e
      -- with the lockstep credit: only turns a stale wait into a presumed skip
      let presumably (w : WaitRec) (k : Int) : Bool :=
        let (d, e) := hbCredited rs.role w.pos
        (completed d i k l.byArrivals e).isSome
      -- (k', lap): the first of k, k+2, ... whose next phase is not sure to complete before
      -- the wait, which therefore returns at k' or later; lap: (k, why phase k+1 did)
      let settle (w : WaitRec) (k : Int) : Int × Option (Int × Evidence) := Id.run do
        let mut k' := k
        let mut lap := none
        for _ in [0:l.completions.toNat / 2 + 1] do
          match surely w (k' + 1) with
          | some e =>
            k' := k' + 2
            lap := lap.orElse fun _ => some (k, e)
          | none => break
        return (k', lap)
      -- P1-1 (`precise`): the phase lower bound under the lockstep reading, from the role's
      -- previous one on the slot (+1 after a parity change), with the laps the credit shows
      let lock (w : WaitRec) (prev : Option WaitRec) : Int := Id.run do
        if !precise then return w.assumedPhase
        let mut k := match prev with
          | some p => max w.assumedPhase (p.lockPhase + (if p.parity != w.parity then 1 else 0))
          | none => w.assumedPhase
        for _ in [0:l.completions.toNat / 2 + 1] do
          if presumably w (k + 1) then k := k + 2 else break
        return k
      let mut ws : Array WaitRec := #[]
      for w in rs.waits do
        let w : WaitRec := { w with presumed := false, stale := none, lapped := none, blocked := none }
        let w' : WaitRec := match ws.back? with
        | none =>
          let (k, _) := settle w (if w.parity = 1 then 0 else 1)
          { w with minPhase := k, assumedPhase := k, phase := k }
        | some prev =>
          if w.parity != prev.parity then
            let (k, why) := settle w (prev.minPhase + 1)
            { w with minPhase := k, assumedPhase := max (prev.assumedPhase + 1) k,
                     phase := max (prev.phase + 1) k, lapped := why }
          else
            let need := (prev.minPhase + 1) * l.count
            let may (_ : Unit) : Int := arrivalsMayPrecede L bounds sizes rs.role w.pos i need ref
            -- (`arrivalsMayPrecede` returns less than `need` iff the arrivals before the
            -- least-fixpoint cuts are; its exact value is read for a stale wait's line only)
            let found : Option (Array Nat) := if ref then none else cutsAt[rs.role]![w.pos]?
            let below : Bool := match found with
              | some cuts => decide (l.arrivedBefore cuts < need)
              | none => decide (may () < need)
            if below then
              { w with minPhase := prev.minPhase, assumedPhase := prev.assumedPhase, phase := prev.phase }
            else if (surely w (prev.minPhase + 1)).isSome then
              let (k, why) := settle w (prev.minPhase + 2)
              { w with minPhase := k, assumedPhase := max (prev.assumedPhase + 2) k, phase := max (prev.phase + 2) k,
                       lapped := why }
            else if presumably w (prev.minPhase + 1) then
              { w with minPhase := prev.minPhase, assumedPhase := prev.assumedPhase + 2, phase := prev.phase + 2,
                       presumed := true }
            else
              { w with minPhase := prev.minPhase, assumedPhase := prev.assumedPhase, phase := prev.phase + 1,
                       stale := some (may (), need) }
        ws := ws.push { w' with lockPhase := lock w' ws.back? }
      return { rs with waits := ws } }) L.zipIdx

/-- Phase bounds `bound` (`minPhase` or `assumedPhase`) of every role's waits, in program
order. A role's waits arrive slot by slot, each slot's in program order: a merge sort keeps that
O(n log n) where `Array.qsort` degrades to quadratic time on such runs (a role with 10^5 waits on
the slots of a ring); a role's waits have distinct positions, so the order is the same. -/
def waitBounds (L : Array SlotLedger) (roles : Nat) (bound : WaitRec → Int) : Array (Array WaitPos) := Id.run do
  let mut out := Array.replicate roles #[]
  for (l, i) in L.zipIdx do
    for rs in l.roles do
      for w in rs.waits do
        out := out.modify rs.role (·.push (w.pos, i, bound w))
  return out.map (·.mergeSort fun a b => decide (a.1 ≤ b.1))

/-! ## Lockstep contents and transaction bytes per phase -/

/-- Share candidates of a role over `W ≥ 1` waited phases: arrival counts `v ≤ C` that the
role's arrivals reach exactly at its arrive events after `v, 2v, ..., W*v`; and 0. -/
def RoleSlot.shareCandidates (rs : RoleSlot) (C W : Int) : Array Int :=
  let fits (v : Int) := v ≤ C && W * v ≤ rs.total && (List.range W.toNat).all fun j => rs.reaches ((j + 1) * v)
  ((rs.arrivals.map (·.2)).filter fits).push 0

/-- `sums[i]`: the distinct share sums (at most `C`, ascending) of roles i..n-1 over their
admissible shares `cands`. -/
def suffixSums (cands : Array (Array Int)) (C : Int) : Array (Array Int) := Id.run do
  let n := cands.size
  let mut sums := Array.replicate (n + 1) #[(0 : Int)]
  for j in [0:n] do
    let i := n - 1 - j
    sums := sums.set! i (dedup ((sums[i + 1]!.flatMap fun t => cands[i]!.map (· + t)).filter (· ≤ C)))
  return sums

/-- One share per role from `cands` (its admissible shares, all in `[0, C]`) that sum to
`C`, among several one with the most participating roles. -/
def chooseShares (cands : Array (Array Int)) (C : Int) : Option (Array Int) := Id.run do
  -- reachable share sum -> (participating roles, shares so far)
  let mut reach : Array (Int × Nat × Array Int) := #[(0, 0, #[])]
  for cs in cands do
    let mut next : Array (Int × Nat × Array Int) := #[]
    for (sum, n, sh) in reach do
      for v in cs do
        let s := sum + v
        let m := if v > 0 then n + 1 else n
        if s ≤ C then
          match next.findIdx? (·.1 == s) with
          | some j => if m > next[j]!.2.1 then next := next.set! j (s, m, sh.push v)
          | none => next := next.push (s, m, sh.push v)
    reach := next
  return (reach.find? (·.1 == C)).map (·.2.2)

/-- Per role, its shares from `cands` that take part in some choice of one share per role
summing to `C`. -/
def feasibleShares (cands : Array (Array Int)) (C : Int) : Array (Array Int) := Id.run do
  let rest := suffixSums cands C
  -- the share sums of the roles before the current one
  let mut before : Array Int := #[0]
  let mut out := Array.emptyWithCapacity cands.size
  for (cs, i) in cands.zipIdx do
    out := out.push (cs.filter fun v => before.any fun s => rest[i + 1]!.contains (C - s - v))
    before := dedup ((before.flatMap fun s => cs.map (s + ·)).filter (· ≤ C))
  return out

/-- At most this many share assignments are tried to attribute a slot's transaction bytes
(`SlotLedger.attribute`). -/
def maxShareVectors : Nat := 64

/-- The choices of one share per role from `feasible` that sum to `C`, distinct on the roles
marked in `keep` (the other roles' entries are 0), at most `max` of them. -/
def shareVectors (feasible : Array (Array Int)) (C : Int) (keep : Array Bool) (max : Nat) :
    Array (Array Int) := Id.run do
  let rest := suffixSums feasible C
  -- (share sum of the roles so far, their kept shares), each completing to `C`
  let mut states : Array (Int × Array Int) := #[(0, #[])]
  for (cs, i) in feasible.zipIdx do
    let mut next : Array (Int × Array Int) := #[]
    let mut kept : Array (Array Int) := #[]
    for (s, sh) in states do
      for v in cs do
        let sh := sh.push (if keep[i]! then v else 0)
        if rest[i + 1]!.contains (C - s - v) && !next.contains (s + v, sh) && (kept.contains sh || kept.size < max) then
          kept := if kept.contains sh then kept else kept.push sh
          next := next.push (s + v, sh)
    states := next
  return states.map (·.2)

/-- Lockstep shares over `W ≥ 1` waited phases: a representative choice (`chooseShares`) and
each role's feasible shares (`feasibleShares`). Roles without arrivals take share 0; a role
with arrivals takes share 0 only if `zeroOk` holds for it, in the representative only if no
choice without such zeros exists. -/
def lockstepShares (roles : Array RoleSlot) (C W : Int) (zeroOk : RoleSlot → Bool) :
    Option (Array Int × Array (Array Int)) := do
  let cands (zero : RoleSlot → Bool) := roles.map fun rs => (rs.shareCandidates C W).filter (· != 0 || zero rs)
  let evidenced := cands fun rs => rs.arrivals.isEmpty || zeroOk rs
  let shares ← (chooseShares (cands (·.arrivals.isEmpty)) C).orElse fun _ => chooseShares evidenced C
  return (shares, feasibleShares evidenced C)

/-- Lockstep contents of `l` over `W ≥ 1` waited phases (module doc). `surely role pos k`:
phase `k` of the slot surely completed before the event at `pos` of `role`; `before a b`:
the event `a` (role, position) surely precedes the event `b`. The initialization arrival is
tried only if no shares fit all waited phases. -/
def lockstepContents (l : SlotLedger) (W : Int) (surely : Nat → Nat → Int → Bool)
    (before : Nat × Nat → Nat × Nat → Bool) : Option Contents := Id.run do
  let zeroOk (rs : RoleSlot) : Bool := match rs.arrivals[0]? with
    | some (p, _) => surely rs.role p W
    | none => true
  if let some (shares, feasible) := lockstepShares l.roles l.count W zeroOk then
    return some { shares, feasible, init := none }
  for (rs, i) in l.roles.zipIdx do
    let a := rs.firstArrival (·.2 ≥ l.count)
    if a < rs.arrivals.size && rs.arrivals[a]!.2 == l.count then
      let e := (rs.role, rs.arrivals[a]!.1)
      -- (a commit lands after its event, a remote arrival travels: neither at its event)
      let plain := !rs.remote && rs.firstCommit.all (a < ·)
      let alone := l.roles.all fun o => o.role == rs.role || match o.arrivals[0]? with
        | some (p, _) => surely o.role p 1 || (plain && before e (o.role, p))
        | none => true
      if alone then
        let rest := l.roles.modify i fun rs =>
          { rs with arrivals := (rs.arrivals.extract (a + 1) rs.arrivals.size).map fun (p, n) => (p, n - l.count) }
        let sh := if W = 1 then some (rest.map fun _ => 0, rest.map fun _ => #[0])
          else lockstepShares rest l.count (W - 1) zeroOk
        if let some (shares, feasible) := sh then return some { shares, feasible, init := some i }
  return none

/-- Lockstep contents of every used slot from the waited phases of `L`'s classification.
Their evidence is taken over `bounds`, with credit only from slots whose contents need none
and never from the slot itself (module doc). -/
def decompose (L : Array SlotLedger) (bounds : Array (Array WaitPos)) (locAt : Nat → Nat → Loc) :
    Array SlotLedger :=
  let assumed := L.map fun l => match l.contents with
    | some c =>
      if c.init.isNone && l.roles.zipIdx.all (fun (rs, j) => 0 < c.least j || rs.arrivals.isEmpty) then l
      else { l with contents := none }
    | none => l
  L.mapIdx fun i l =>
    let W := l.lockstep
    if !l.used || W ≤ 0 then { l with contents := none } else
    let E := assumed.modify i ({ · with contents := none })
    let surely (role pos : Nat) (k : Int) : Bool :=
      (completedIn E bounds locAt (surelyBefore E bounds role pos) i k l.byArrivals).isSome
    let before (a b : Nat × Nat) : Bool := (surelyBefore E bounds b.1 b.2)[a.1]! > a.2
    { l with contents := lockstepContents l W surely before }

/-- Add bytes to phase `p` of a per-phase table. -/
def addTx (ps : Array TxPhase) (p expect landed : Int) (loc : Loc) : Array TxPhase :=
  match ps.findIdx? (·.phase == p) with
  | some j => ps.modify j fun x => { x with expect := x.expect + expect, landed := x.landed + landed }
  | none => ps.push { phase := p, expect, landed, loc }

/-- The phase a lander's landing `x` is put in (module doc, "Landers"): the phase after its
floor, at most K + 1. -/
def SlotLedger.landingPhase (L : SlotLedger) (x : TxRec) : Int := min (x.floor + 1) (L.completions + 1)

/-- Attribute the slot's transaction bytes to phases under the share assignment `shares`
(module doc, `SlotLedger.phaseOf`) and the landers' lower bounds (module doc, "Landers");
nothing is attributed on a slot nobody waits on. -/
def SlotLedger.attributeWithRef (L : SlotLedger) (shares : Array Int) : SlotLedger := Id.run do
  -- `attributeWith` computes the same with its phases and balances in hash maps: change both
  if L.waited ≤ 0 then return L
  let mut phases : Array TxPhase := #[]
  let mut uncovered : Array Uncovered := #[]
  let mut unattributed : Array (Nat × Loc) := #[]
  for (rs, i) in L.roles.zipIdx do
    if rs.lander then
      -- a lander: the first phase its landing can complete (module doc)
      for x in rs.tx do
        phases := addTx phases (L.landingPhase x) 0 (x.bytes * x.count) x.loc
      continue
    -- phase of the role's latest expect_tx (`some none`: unattributed)
    let mut cur : Option (Option Int) := none
    -- per phase: this role's expect_tx bytes minus its tma_load bytes so far
    let mut bal : Array (Int × Int) := #[]
    for x in rs.tx do
      let ph := if x.load then cur else some (L.phaseOf shares i x.arrivedBefore)
      match ph with
      | none => uncovered := uncovered.push { role := rs.role, phase := none, bytes := x.bytes, loc := x.loc }
      | some none => unattributed := unattributed.push (rs.role, x.loc)
      | some (some p) =>
        let b := ((bal.find? (·.1 == p)).map (·.2)).getD 0 + (if x.load then -x.bytes else x.bytes)
        bal := (bal.filter (·.1 != p)).push (p, b)
        if x.load then
          phases := addTx phases p 0 x.bytes x.loc
          if b < 0 then uncovered := uncovered.push { role := rs.role, phase := some p, bytes := -b, loc := x.loc }
        else
          phases := addTx phases p x.bytes 0 x.loc
      if !x.load then cur := ph
  return { L with txPhases := phases.qsort (·.phase < ·.phase), uncovered, unattributed }

/-- `SlotLedger.attributeWithRef`, the reference (KV/SelfCheck.lean compares the ledgers, and
tests/lean/fast_paths.lean the two), with each phase's entry in `phases` and each role's balance
per phase found through hash maps, where `addTx` and the balances' list scan them for every
transaction event (quadratic in a slot's phases), and the phases sorted by a merge sort (their
phases are distinct; the roles' runs of phases come one after another). -/
def SlotLedger.attributeWith (L : SlotLedger) (shares : Array Int) : SlotLedger := Id.run do
  if L.waited ≤ 0 then return L
  let mut phases : Array TxPhase := #[]
  let mut at_ : Std.HashMap Int Nat := {}
  let mut uncovered : Array Uncovered := #[]
  let mut unattributed : Array (Nat × Loc) := #[]
  for rs in L.roles, i in [0:L.roles.size] do
    if rs.lander then
      -- a lander: the first phase its landing can complete (module doc)
      for x in rs.tx do
        let p := L.landingPhase x
        match at_[p]? with
        | some j => phases := phases.modify j fun y => { y with landed := y.landed + x.bytes * x.count }
        | none =>
          at_ := at_.insert p phases.size
          phases := phases.push { phase := p, expect := 0, landed := x.bytes * x.count, loc := x.loc }
      continue
    -- phase of the role's latest expect_tx (`some none`: unattributed)
    let mut cur : Option (Option Int) := none
    -- per phase: this role's expect_tx bytes minus its tma_load bytes so far
    let mut bal : Std.HashMap Int Int := {}
    for x in rs.tx do
      let ph := if x.load then cur else some (L.phaseOf shares i x.arrivedBefore)
      match ph with
      | none => uncovered := uncovered.push { role := rs.role, phase := none, bytes := x.bytes, loc := x.loc }
      | some none => unattributed := unattributed.push (rs.role, x.loc)
      | some (some p) =>
        let b := bal.getD p 0 + (if x.load then -x.bytes else x.bytes)
        bal := bal.insert p b
        let (e, l) := if x.load then (0, x.bytes) else (x.bytes, 0)
        match at_[p]? with
        | some j => phases := phases.modify j fun y => { y with expect := y.expect + e, landed := y.landed + l }
        | none =>
          at_ := at_.insert p phases.size
          phases := phases.push { phase := p, expect := e, landed := l, loc := x.loc }
        if x.load && b < 0 then uncovered := uncovered.push { role := rs.role, phase := some p, bytes := -b, loc := x.loc }
      if !x.load then cur := ph
  return { L with txPhases := phases.mergeSort (·.phase ≤ ·.phase), uncovered, unattributed }

/-- P0-4's transaction clauses (Barrier.lean) on the attributed bytes: in every waited phase
the expect_tx bytes equal the TMA bytes landing in it, no TMA bytes land in a phase nobody
waits for or on a slot nobody waits on, every load is covered by an earlier expect_tx of
its role and every transaction event has a phase. -/
def SlotLedger.TxOk (L : SlotLedger) : Prop :=
  (∀ p ∈ L.txPhases, p.phase ≤ L.waited → p.expect = p.landed) ∧
  (∀ p ∈ L.txPhases, L.waited < p.phase → p.landed = 0) ∧
  (L.waited ≤ 0 → L.tmaBytes = 0) ∧ L.uncovered.size = 0 ∧ L.unattributed.size = 0

instance (L : SlotLedger) : Decidable L.TxOk := by unfold SlotLedger.TxOk; infer_instance

/-- The slot's lander attribution is proven (module doc, "Landers", "Landers across rounds"): it
has a lander, its ledger converged and its transaction clauses hold under the attribution
(`TxOk`), so every landing of a lander lands in the phase it is put in (`landingPhase`). -/
def SlotLedger.landersProven (L : SlotLedger) : Bool :=
  L.converged && L.roles.any (·.lander) && decide L.TxOk

/-- `TxOk` fails under this attribution only through landers' bytes, whose phases are lower
bounds (module doc, "Landers"): no clause of the slot's own roles fails, no byte is put in a
phase nobody waits for, the waited phases receive the bytes they expect in all, and the
first unbalanced one receives more. -/
def SlotLedger.landerUnsure (L : SlotLedger) : Bool :=
  let w := L.txPhases.filter (·.phase ≤ L.waited)
  let total (f : TxPhase → Int) := w.foldl (· + f ·) 0
  L.roles.any (·.lander) && L.uncovered.isEmpty && L.unattributed.isEmpty &&
    L.txPhases.all (fun p => p.phase ≤ L.waited || p.landed == 0) && total (·.expect) == total (·.landed) &&
    (w.find? fun p => p.expect != p.landed).any fun p => p.landed > p.expect

/-- The slot's arrive events (role, trace position, arrivals) are totally ordered by
happens-before, and every waited phase ends at the end of one of them (module doc, "Sequential
contents"). `hb role pos`: per role, the prefix that surely happened before the event at `pos`
of `role` (sound happens-before with the precise needs). -/
def SlotLedger.sequentialWith (L : SlotLedger) (hb : Nat → Nat → Array Nat) : Bool := Id.run do
  -- a commit lands after its event, a remote arrival travels: event order is no arrival order
  if L.async || L.roles.any (fun rs => rs.remote && 0 < rs.total) then return false
  let mut evs : Array (Nat × Nat × Int) := #[]
  for rs in L.roles do
    let mut prev : Int := 0
    for (p, tot) in rs.arrivals do
      evs := evs.push (rs.role, p, tot - prev)
      prev := tot
  let before (a b : Nat × Nat × Int) : Bool :=
    if a.1 == b.1 then a.2.1 < b.2.1 else ((hb b.1 b.2.1)[a.1]?.getD 0) > a.2.1
  -- a total order ranks every event by the events before it
  let sorted := (evs.map fun e => ((evs.filter (before · e)).size, e)).qsort (·.1 < ·.1)
  for i in [1:sorted.size] do
    if !before sorted[i - 1]!.2 sorted[i]!.2 then return false
  let mut ends : Array Int := #[]
  let mut acc : Int := 0
  for (_, e) in sorted do
    acc := acc + e.2.2
    ends := ends.push acc
  return (List.range L.lockstep.toNat).all fun k => ends.contains (((k : Int) + 1) * L.count)

/-- Each waited phase gets exactly the arrive events put in it (module doc, "Phase-ordered
contents"): with `floor role pos` the highest phase of the slot that surely completed before
the arrive event at `pos` of `role`, the events of floor `k - 1` bring exactly `count`
arrivals, for every waited complete phase `k`. -/
def SlotLedger.phasedWith (L : SlotLedger) (floor : Nat → Nat → Int) : Bool := Id.run do
  let mut sums : Array Int := Array.replicate L.lockstep.toNat 0
  for rs in L.roles do
    let mut prev : Int := 0
    for (p, tot) in rs.arrivals do
      let k := (floor rs.role p).toNat
      if k < sums.size then sums := sums.modify k (· + (tot - prev))
      prev := tot
  return sums.all (· == L.count)

/-- Candidate phases for the landings on the slot `L`, attributed and not decided
(`txUndecided`; module doc, "Landers across rounds"): per entry of `roles`, per transaction
record, its landings' phases in order as (phase, landings) (none for a role that is not a
lander; a landing run's landings are taken one by one, as the run's events would be). The waited phases are filled in order
with the bytes their expect_tx bytes need beyond the loads of the slot's own roles, from the
landers in turn, one landing each per turn, each lander in program order and never before
the phase after its floor; the landings left over go to the phase after their floor, never
before their role's last phase. -/
def SlotLedger.roundPuts (L : SlotLedger) : Array (Array (Array (Int × Nat))) := Id.run do
  let lim := L.completions + 1
  let put (x : TxRec) : Int := min (x.floor + 1) lim
  let n := L.waited.toNat
  -- the bytes the landers bring to each waited phase: expect_tx minus the own roles' loads
  let mut need : Array Int := (Array.range n).map fun (g : Nat) =>
    match L.txPhases.find? (·.phase == (g : Int) + 1) with
    | some p => p.expect - p.landed
    | none => 0
  for rs in L.roles do
    if rs.lander then
      for x in rs.tx do
        let g := put x
        if 1 ≤ g && g ≤ n then need := need.modify (g - 1).toNat (· + x.bytes * x.count)
  -- per entry of `roles`, per record, its landings' phases as (phase, landings) in order
  let push (ss : Array (Int × Nat)) (g : Int) (u : Nat) : Array (Int × Nat) :=
    match ss.back? with
    | some (h, v) => if h == g then ss.pop.push (h, v + u) else ss.push (g, u)
    | none => ss.push (g, u)
  let mut out : Array (Array (Array (Int × Nat))) := L.roles.map fun rs => rs.tx.map fun _ => #[]
  -- per entry, its next landing: (record, landing in it)
  let mut next : Array (Nat × Nat) := L.roles.map fun _ => (0, 0)
  let mut last : Array Int := L.roles.map fun _ => 1
  let events := L.roles.foldl (fun m rs => rs.tx.foldl (· + ·.count) m) 0
  for gi in [0:n] do
    let g : Int := gi + 1
    let mut left := need[gi]!
    for _ in [0:events + 1] do
      if left ≤ 0 then break
      let mut moved := false
      for (rs, j) in L.roles.zipIdx do
        if !rs.lander || left ≤ 0 then continue
        let (k, u) := next[j]!
        let some x := rs.tx[k]? | continue
        if put x ≤ g && x.bytes ≤ left then
          out := out.modify j (·.modify k (push · g 1))
          next := next.set! j (if u + 1 < x.count then (k, u + 1) else (k + 1, 0))
          last := last.set! j g
          left := left - x.bytes
          moved := true
      if !moved then break
  for (rs, j) in L.roles.zipIdx do
    if rs.lander then
      let (k0, u0) := next[j]!
      for k in [k0:rs.tx.size] do
        let x := rs.tx[k]!
        let g := max (put x) last[j]!
        out := out.modify j (·.modify k (push · g (if k == k0 then x.count - u0 else x.count)))
        last := last.set! j g
  return out

/-- `rs` with each record `k` split into the records of its landings' phases `segs[k]` (in order,
`roundPuts`), and those phases. -/
def RoleSlot.splitTx (rs : RoleSlot) (segs : Array (Array (Int × Nat))) : RoleSlot × Array Int := Id.run do
  let mut tx := #[]
  let mut phases := #[]
  for (x, k) in rs.tx.zipIdx do
    let mut off := 0
    for (g, u) in segs.getD k #[] do
      tx := tx.push { x with pos := x.pos + off, count := u }
      phases := phases.push g
      off := off + u
  return ({ rs with tx }, phases)

/-- Attribute the slot's transaction bytes under the representative shares or, if that
violates `TxOk`, under the first other fitting assignment that does not (module doc). If none
does, the slot is not decided (`txUndecided`) under the first assignment that fails only
through landers' lower bounds (`landerUnsure`), so it lists none of the transaction lines
that some assignment does not certainly fail; failing that, the bytes stay attributed under
the representative one (a certain failure). -/
def SlotLedger.attribute (L : SlotLedger) (ref : Bool := false) : SlotLedger := Id.run do
  let arrivals : Array (Array Int) := match L.contents with
    | none => #[#[]]
    | some c =>
      #[c.shares] ++ (shareVectors c.feasible L.count (L.roles.map (!·.tx.isEmpty)) maxShareVectors)
  -- (`ref`: `attributeWithRef`)
  let with_ (sh : Array Int) : SlotLedger := if ref then L.attributeWithRef sh else L.attributeWith sh
  let first := with_ (arrivals.getD 0 #[])
  if decide first.TxOk then return first
  let mut unsure : Option SlotLedger := if first.landerUnsure then some first else none
  for sh in arrivals.extract 1 arrivals.size do
    let x := with_ sh
    if decide x.TxOk then return x
    if unsure.isNone && x.landerUnsure then unsure := some x
  return match unsure with
    | some u => { u with txUndecided := true }
    | none => first

/-! ## Optimistic progress -/

/-- Waits that never return (module doc) for the per-role phase bounds `bounds`: per role
still blocked when nothing can move, (role, wait position, arrivals that reached its slot,
arrivals its phase bound needs). Each round moves some role past a wait, so `waits + 1` rounds suffice. -/
def deadlocks (L : Array SlotLedger) (bounds : Array (Array WaitPos)) (sizes : Array Nat) :
    Array (Nat × Nat × Int × Int) := Id.run do
  let n := bounds.size
  let cuts (next : Array Nat) : Array Nat :=
    (Array.range n).map fun r => (bounds[r]![next[r]!]?.map (·.1)).getD sizes[r]!
  let mut next := Array.replicate n 0
  for _ in [0:bounds.foldl (· + ·.size) 1] do
    let mut moved := false
    for r in [0:n] do
      for _ in [0:bounds[r]!.size] do
        match bounds[r]![next[r]!]? with
        | some (_, s, k) =>
          if L[s]!.arrivedBefore (cuts next) < k * L[s]!.count then break
          next := next.modify r (· + 1)
          moved := true
        | none => break
    if !moved then break
  let c := cuts next
  return (Array.range n).filterMap fun r =>
    bounds[r]![next[r]!]?.map fun (p, s, k) => (r, p, L[s]!.arrivedBefore c, k * L[s]!.count)

/-- The highest phase of slot `L` (ledger slot `i`) that surely completed before the event at
`pos` of `role`, `hb role pos` the trace prefixes surely before it (module doc, "Phase-ordered
contents"; `completedIn`): a wait for that phase or a later one in them or, on a plain slot
without remote arrivals, that many phases' arrivals. -/
def SlotLedger.floorIn (L : SlotLedger) (bounds : Array (Array WaitPos)) (i : Nat)
    (hb : Nat → Nat → Array Nat) (role pos : Nat) : Int :=
  let done := hb role pos
  let byArrivals := L.byArrivals && 0 < L.count
  max (completedUpTo bounds done i) (if byArrivals then L.arrivedBefore done / L.count else 0)

/-! ## The ledger -/

mutual
/-- Names of the barriers a statement waits on, or with `init` initializes (in any branch or
loop body). -/
def Stmt.bars (init : Bool) : Stmt → List String
  | .event (.wait bar _ _ _ _) => if init then [] else [bar]
  | .event (.bar_init bar _ _ _) => if init then [bar] else []
  | .«for» _ _ _ _ body _ => barsOf init body
  | .«while» _ body _ _ => barsOf init body
  | .«if» _ t e _ => barsOf init t ++ barsOf init e
  | _ => []

def barsOf (init : Bool) : List Stmt → List String
  | [] => []
  | s :: ss => s.bars init ++ barsOf init ss
end

mutual
/-- Names of the barriers a statement's `wait_reach` events bound (in any branch or loop
body, KIR change 37). -/
def Stmt.reachBars : Stmt → List String
  | .event (.wait_reach bar _ _ _) => [bar]
  | .«for» _ _ _ _ body _ => reachBarsOf body
  | .«while» _ body _ _ => reachBarsOf body
  | .«if» _ t e _ => reachBarsOf t ++ reachBarsOf e
  | _ => []

def reachBarsOf : List Stmt → List String
  | [] => []
  | s :: ss => s.reachBars ++ reachBarsOf ss
end

/-- Per barrier array of the host, the roles whose code waits on it. -/
def staticWaiters (h : Host) : Array (Array Nat) :=
  let bars := h.kernel.roles.toArray.map (barsOf false ·.body)
  h.barriers.map fun b => (Array.range bars.size).filter fun r => bars[r]!.contains b.decl.name

/-- Per barrier array of the host, the roles whose code bounds their waits on it
(`wait_reach`, KIR change 37). -/
def reachRoles (h : Host) : Array (Array Nat) :=
  let bars := h.kernel.roles.toArray.map (reachBarsOf ·.body)
  h.barriers.map fun b => (Array.range bars.size).filter fun r => bars[r]!.contains b.decl.name

/-- Per barrier array of the host, whether some role's code initializes it. -/
def initDeclared (h : Host) : Array Bool :=
  let bars := h.kernel.roles.flatMap (barsOf true ·.body)
  h.barriers.map (bars.contains ·.decl.name)

/-- KIR change 44: the `InvalOrder` of ledger slot `i` (module doc, "Invalidation"): sound
happens-before (`saturate`, no lockstep credit; `may`: the arrivals that may precede each wait's
return) before the slot's first inval, grown from its role's events before it and, with
`invalJoined`, from every event of the other roles of its CTA (`nr` roles per CTA). Another role's
last event on the slot outside that prefix surely follows the inval if the inval lies in what
surely happened before that event; `locAt r p`: the loc of the event at position `p` of role `r`. -/
def invalOrderOf (L : Array SlotLedger) (bounds : Array (Array WaitPos)) (sizes : Array Nat) (nr : Nat)
    (may : Array (Array (Array Int))) (locAt : Nat → Nat → Loc) (i : Nat) : InvalOrder := Id.run do
  let l := L[i]!
  let some (r, q, _) := l.invals[0]? | return {}
  let n := sizes.size
  let done0 := (Array.range n).map fun o =>
    if o == r then q else if l.invalJoined && o / nr == r / nr then sizes[o]! else 0
  let (done, _, _) := saturate L bounds false done0 (Array.replicate n 0) may
  let mut open_ : Array (Nat × Loc) := #[]
  let mut after : Array (Nat × Loc) := #[]
  for o in l.invalOthers do
    let some p := (l.roles.find? (·.role == o)).bind (·.lastEvent) | continue
    if p < done[o]! then continue
    let hb := surelyBeforeAll L bounds false o #[p] may
    if ((hb[0]?.map (·.1)).getD #[]).getD r 0 > q then after := after.push (o, locAt o p)
    else open_ := open_.push (o, locAt o p)
  return { unordered := open_, after, phases := completedUpTo bounds done i }

/-- The CTAs of one cluster, by rank, as one trace (module doc, "Clusters"): role `g` of the
cluster is role `g % n` (n: the kernel's roles) of the CTA of rank `g / n`. -/
structure ClusterTrace where
  /-- Cluster coordinates (the CTA's program id without clusters). -/
  cid : Nat × Nat × Nat
  /-- The member CTAs, `ctas[r].rank = r`. -/
  ctas : Array CtaTrace

/-- The roles of every CTA of the cluster, renumbered `rank x n + role`. -/
def ClusterTrace.roles (c : ClusterTrace) (n : Nat) : Array RoleTrace :=
  c.ctas.flatMap fun ct => ct.roles.map fun rt => { rt with role := ct.rank * n + rt.role }

/-- Ledger of every slot touched in cluster `c`, in (CTA rank, barrier, index) order. With
`precise` (P1-1, P1-2; P0-2 and P0-4 use the default), happens-before also uses `needsWith`
(the other roles' arrivals that may precede a wait's return instead of their totals over the
run) and every wait gets its `lockPhase`. The landers' lower bounds (`TxRec.floor`) use
`needsWith` either way (module doc, "Landers"). -/
def ledger (h : Host) (c : ClusterTrace) (precise : Bool := false) (ref : Bool := false) (m : ArrayMap := .par) :
    Array SlotLedger := Id.run do
  let nr := h.kernel.roles.length
  let nb := h.barriers.size
  let roles := c.roles nr
  let mut base : Array Nat := #[]
  let mut L : Array SlotLedger := #[]
  -- KIR change 49: each CTA's own count
  let ci (rank : Nat) : Nat := (c.ctas[rank]?.map (h.ctaIndex ·.pid)).getD 0
  for rank in [0:c.ctas.size] do
    for (b, bi) in h.barriers.zipIdx do
      base := base.push L.size
      for i in [0:b.num] do
        L := L.push { slot := { bar := bi, idx := i, cta := rank }, count := b.countAt (ci rank), used := false,
                      firstLoc := "", inits := #[], arrivals := 0, async := false, expectBytes := 0,
                      tmaBytes := 0, roles := #[], staticWaiters := #[], initDeclared := false,
                      contents := none, txPhases := #[], uncovered := #[], unattributed := #[] }
  -- KIR change 33: every later lifetime of a slot (a bar_init of its role after an inval) is a
  -- barrier of its own, after the first lifetimes' slots in (CTA rank, barrier, index,
  -- lifetime) order
  let mut later : Std.HashMap SlotKey Nat := {}
  if roles.any (·.invals.any (·.2.2.isSome)) then
    let mut keys : Array (Nat × Nat × Nat × Nat) := #[]
    for rt in roles do
      for e in rt.events do
        if let some s := e.ev.barSlot? then
          if 0 < s.life && !later.contains s.key then
            later := later.insert s.key 0
            keys := keys.push (s.cta, s.bar, s.idx, s.life)
    let lt (a b : Nat × Nat × Nat × Nat) : Bool :=
      a.1 < b.1 || (a.1 == b.1 && (a.2.1 < b.2.1 || (a.2.1 == b.2.1 &&
        (a.2.2.1 < b.2.2.1 || (a.2.2.1 == b.2.2.1 && a.2.2.2 < b.2.2.2)))))
    later := {}
    for (cta, bi, i, life) in keys.qsort lt do
      let s : Slot := { bar := bi, idx := i, cta, life }
      later := later.insert s.key L.size
      L := L.push { slot := s, count := (h.barriers[bi]?.map (·.countAt (ci cta))).getD 0, used := false,
                    firstLoc := "", inits := #[], arrivals := 0, async := false, expectBytes := 0,
                    tmaBytes := 0, roles := #[], staticWaiters := #[], initDeclared := false,
                    contents := none, txPhases := #[], uncovered := #[], unattributed := #[] }
  let slot (s : Slot) : Nat := if s.life == 0 then base[s.cta * nb + s.bar]! + s.idx else later.getD s.key 0
  -- a landing equal to the role's last one on the slot, right after it in its trace, joins its
  -- record (module doc, "Landing runs"; not with `ref`)
  let tx (load : Bool) (n : Int) (loc : Loc) (pos : Nat) (rs : RoleSlot) : RoleSlot :=
    match rs.tx.back? with
    | some x =>
      if !ref && load && x.load && x.bytes == n && x.loc == loc && x.pos + x.count == pos then
        { rs with tx := rs.tx.pop.push { x with count := x.count + 1 } }
      else { rs with tx := rs.tx.push { load, bytes := n, loc, arrivedBefore := rs.total, pos } }
    | none => { rs with tx := rs.tx.push { load, bytes := n, loc, arrivedBefore := rs.total, pos } }
  -- per barrier array, the kernel's roles that waited on one of its slots in their own CTA in
  -- this cluster: a static waiter too (an index that leaves its array waits on another array's
  -- slot, KIR change 25; otherwise the role's code names the array anyway)
  let mut waited : Array (Array Nat) := Array.replicate nb #[]
  -- KIR change 37: per (role, array) the index ranges of the role's waits in its CTA, and
  -- the pairs where a wait of the run left them or came before any of them, or a range's
  -- evaluated `lo` exceeds its `hi` (those ranges are then not used)
  let mut reaches : Std.HashMap (Nat × Nat) (Array (Int × Int)) := {}
  let mut leftReach : Std.HashSet (Nat × Nat) := {}
  let bounded := reachRoles h
  for rt in roles do
    let r := rt.role
    for (e, pos) in rt.events.zipIdx do
      match e.ev with
      | .reach b lo hi =>
        -- an evaluated range that holds no index: the role's bounds on `b` are not used
        if hi < lo then leftReach := leftReach.insert (r, b)
        else reaches := reaches.insert (r, b) ((reaches.getD (r, b) #[]).push (lo, hi))
      | .barInit s n => L := bump L (slot s) e.loc r id fun l => { l with inits := l.inits.push (n, e.loc) }
      | .inval s j => L := bump L (slot s) e.loc r id fun l =>
          { l with invals := l.invals.push (r, pos, e.loc), invalJoined := l.invalJoined || (l.invals.isEmpty && j) }
      | .arrive s n async _ =>
        L := bump L (slot s) e.loc r
          (fun rs =>
            -- (the arrivals' size and total read before the push, which then consumes the array:
            -- a closure holding it would make every push copy it)
            let k := rs.arrivals.size
            let t := rs.total + n
            { rs with arrivals := rs.arrivals.push (pos, t),
                      firstCommit := if rs.firstCommit.isSome then rs.firstCommit else if async then some k else none,
                      commits := if async then rs.commits.push (t, e.loc) else rs.commits })
          fun l => { l with arrivals := l.arrivals + n, async := l.async || async }
      | .expectTx s n =>
        L := bump L (slot s) e.loc r (tx false n e.loc pos) fun l => { l with expectBytes := l.expectBytes + n }
      | .wait s p =>
        let w : WaitRec := { parity := p, loc := e.loc, pos, minPhase := 0, assumedPhase := 0, phase := 0,
                             presumed := false, stale := none, lapped := none, blocked := none }
        L := bump L (slot s) e.loc r (fun rs => { rs with waits := rs.waits.push w }) id
        if s.cta == r / nr && !waited[s.bar]!.contains (r % nr) then
          waited := waited.modify s.bar (·.push (r % nr))
        if s.cta == r / nr then
          match reaches[(r, s.bar)]? with
          | some rs =>
            if !rs.any (fun (lo, hi) => lo ≤ s.idx ∧ (s.idx : Int) ≤ hi) then
              leftReach := leftReach.insert (r, s.bar)
          | none =>
            if (bounded[s.bar]?.getD #[]).contains (r % nr) then
              leftReach := leftReach.insert (r, s.bar)
      | .tmaLoad _ _ s n | .landTx s n =>
        L := bump L (slot s) e.loc r (tx true n e.loc pos) fun l => { l with tmaBytes := l.tmaBytes + n }
      | _ => pure ()
  -- landing runs only for landers: every other role's records one event each
  L := L.map fun l => { l with roles := l.roles.map fun rs => if rs.lander then rs else rs.expandTx }
  -- Round 0 knows no other waits and no contents, so only each role's own events order
  -- anything; its bounds are sound, and every later round uses the bounds and contents of
  -- the round before.
  let n := roles.size
  let sizes := roles.map (·.events.size)
  let locAt (r p : Nat) : Loc := ((roles[r]?.bind (·.events[p]?)).map (·.loc)).getD ""
  -- P1-1: partial credit of a multi-warp role's arrive events (module doc)
  let warps := if precise then (Array.range n).map fun g => (h.kernel.roles[g % nr]?.map (·.warps)).getD 1 else #[]
  let positions := (waitBounds L n (·.minPhase)).map (·.map (·.1))
  -- what a round reads of the round before: the bounds, every slot's contents and waits
  let state (b : Array (Array WaitPos)) (L : Array SlotLedger) := (b, L.map fun l => (l.contents, l.roles.map (·.waits)))
  let mut bounds : Array (Array WaitPos) := Array.replicate n #[]
  -- (remote: a role of another CTA than the slot's, whose arrivals travel)
  let mut cur := L.map fun l => { l with roles := l.roles.map fun rs => { rs with remote := rs.role / nr != l.slot.cta } }
  let mut prev := state bounds cur
  let mut converged := false
  for _ in [0:positions.foldl (· + ·.size) 2] do
    -- per role and wait position, the prefixes surely before it, without and with the credit
    let may := if precise then mayBeforeReturn cur bounds sizes (ref := ref) (m := m) else #[]
    -- the sound (`lockstep` false) and the credited closure of every role, in parallel
    let ai := if ref then none else some (ArrIx.of cur)
    let before (hbs : Array (Array (Array Nat × Array Nat))) (r p : Nat) : Array Nat × Array Nat :=
      hbs[r]![searchFirst positions[r]! (· ≥ p)]!
    let classified := match ai with
      | none =>
        -- (`ref`: each role's closures by `surelyBeforeAll`)
        let closures := m.run (fun j => surelyBeforeAll cur bounds (n ≤ j) (j % n) positions[j % n]! may warps)
          (Array.range (2 * n))
        let (sound, credited) := (closures.extract 0 n, closures.extract n (2 * n))
        classify cur bounds sizes (before sound) (before credited) locAt precise ref m
      | some x =>
        -- every role's closures at once (`surelyBeforeAllRoles`), the sound and the credited ones
        -- in parallel; P0 reads the credited ones only for a wait that neither the sound closure
        -- nor the arrivals before the least-fixpoint cuts decide (`classify`'s `presumably`), so
        -- there they are computed when first read (no task spawns inside, so a task that waits for
        -- another task's thunk waits for plain work)
        if precise then
          let both := m.run (fun ls => surelyBeforeAllRoles cur bounds ls positions x may warps) #[false, true]
          classify cur bounds sizes (before both[0]!) (before both[1]!) locAt precise ref m
        else
          let sound := surelyBeforeAllRoles cur bounds false positions x may warps
          let credited := Thunk.mk fun _ => surelyBeforeAllRoles cur bounds true positions x may warps
          classify cur bounds sizes (before sound) (fun r p => before credited.get r p) locAt precise ref m
    let next := waitBounds classified n (·.minPhase)
    let decomposed := decompose classified next locAt
    let (here, after) := (state bounds cur, state next decomposed)
    converged := after == here
    -- back to the state of two rounds before: a 2-cycle, which never converges
    let cycle := after == prev
    prev := here
    bounds := next
    cur := decomposed
    if converged || cycle then break
  let blocked := deadlocks cur (waitBounds cur n (·.assumedPhase)) sizes
  let sw := (staticWaiters h).zipIdx.map fun (rs, b) =>
    rs ++ (waited[b]?.getD #[]).filter (!rs.contains ·)
  -- KIR change 37: role `g` of the cluster is a static waiter of slot `i` of array `b` in its
  -- CTA only where one of the `wait_reach` ranges on `b` it ran there holds `i`; where it ran
  -- none, of no slot if its code has some (they run on every path to its waits on `b`: it
  -- ran none of those waits there; it is then a skipped waiter, `skippedWaiters`), else of
  -- every slot
  let skipped (g b : Nat) : Bool := !leftReach.contains (g, b) && (reaches[(g, b)]?).isNone &&
    (bounded[b]?.getD #[]).contains (g % nr)
  let reachOk (g b i : Nat) : Bool := leftReach.contains (g, b) ||
    match reaches[(g, b)]? with
    | none => !skipped g b
    | some rs => rs.any fun (lo, hi) => lo ≤ i ∧ (i : Int) ≤ hi
  let inited := initDeclared h
  let mark (rs : RoleSlot) : RoleSlot := { rs with waits := rs.waits.map fun w =>
    { w with blocked := (blocked.find? fun (r, p, _) => r == rs.role && p == w.pos).map (·.2.2) } }
  let fin := cur.map fun l => { l with roles := l.roles.map mark }
  -- Landers (module doc): per role the positions of its landings, ascending, and the
  -- prefixes that surely happened before each (sound happens-before, precise needs)
  let landings := fin.foldl (init := Array.replicate n #[]) fun acc l =>
    l.roles.foldl (init := acc) fun acc rs => if rs.lander then acc.modify rs.role (· ++ rs.tx.map (·.pos)) else acc
  -- (each role's landings slot after slot: a merge sort, `ref`: `Array.qsort`, which degrades
  -- on such runs; the positions are distinct)
  let landings := landings.map fun ps => if ref then ps.qsort (· < ·) else ps.mergeSort (· ≤ ·)
  -- One closure per run of a role's landings with no wait or arrive event of the role between
  -- them, at its first landing (`ref`: one per landing): the closures before them differ only in
  -- the role's own prefix, which holds the same waits and arrivals, so every slot completed the
  -- same phases before them (`completedUpTo`), and every landing of the run has the same floor.
  let syncAt (r p : Nat) : Bool :=
    match ((roles[r]?.bind (·.events[p]?)).map (·.ev) : Option Ev) with
    | some (Ev.wait ..) | some (Ev.arrive ..) => true
    | _ => false
  let runStarts (r : Nat) (ps : Array Nat) : Array Nat := Id.run do
    let mut out : Array Nat := Array.emptyWithCapacity ps.size
    let mut last : Option Nat := none
    for p in ps do
      match last with
      | none => out := out.push p
      | some q =>
        if Nat.any (p - (q + 1)) (fun d _ => syncAt r (q + 1 + d)) then out := out.push p
      last := some p
    return out
  let reps : Array (Array Nat) :=
    if ref then landings else (Array.range n).map fun r => runStarts r landings[r]!
  -- the closure of the run of the landing at position `p` of role `r` (its last rep at or before `p`)
  let runOf (r p : Nat) : Nat := searchFirst reps[r]! (· > p) - 1
  -- Sequential and phase-ordered contents (module doc) of the slots without lockstep contents
  let unsplit := fin.zipIdx.filter fun (l, _) => l.used && 0 < l.lockstep && l.contents.isNone
  let mayS := if unsplit.isEmpty && !precise then #[] else
    mayBeforeReturn fin bounds sizes (bytes := true) (ref := ref) (m := m)
  -- P1 (`precise`): each wait keeps them for the P1-2 and P1-3 closures (`keptMay`)
  let fin := if !precise then fin else
    let byPos : Std.HashMap (Nat × Nat) (Array Int) := bounds.zipIdx.foldl (init := {}) fun m (ws, r) =>
      ws.zipIdx.foldl (init := m) fun m ((p, _, _), i) =>
        match mayS[r]?.bind (·[i]?) with
        | some a => if a.isEmpty then m else m.insert (r, p) a
        | none => m
    fin.map fun l => { l with roles := l.roles.map fun rs => { rs with waits := rs.waits.map fun w =>
      match byPos[(rs.role, w.pos)]? with
      | some a => { w with may := a }
      | none => w } }
  let fin := if unsplit.isEmpty then fin else Id.run do
    let arrives := unsplit.foldl (init := Array.replicate n #[]) fun acc (l, _) =>
      l.roles.foldl (init := acc) fun acc rs => acc.modify rs.role (· ++ rs.arrivals.map (·.1))
    let arrives := arrives.map fun ps =>
      (if ref then ps.qsort (· < ·) else ps.mergeSort (· ≤ ·)).toList.eraseDups.toArray
    let hbA := if ref then m.run (fun r =>
        if arrives[r]!.isEmpty then #[] else surelyBeforeAll fin bounds false r arrives[r]! mayS) (Array.range n)
      else surelyBeforeAllRoles fin bounds false arrives (ArrIx.of fin) mayS
    let hbAt (r p : Nat) : Array Nat := ((hbA[r]?.bind (·[searchFirst arrives[r]! (· ≥ p)]?)).map (·.1)).getD #[]
    return unsplit.foldl (init := fin) fun f (l, i) =>
      let sequential := l.sequentialWith hbAt
      f.set! i { l with sequential, phased := !sequential && l.phasedWith (l.floorIn bounds i hbAt) }
  -- (the landers' floors: the cuts from below, `returnCutsBelow`)
  let mayF := if landings.all (·.isEmpty) then #[] else
    mayBeforeReturn fin bounds sizes (bytes := true) (ref := ref) (below := true) (m := m)
  let aiF := if ref then none else some (ArrIx.of fin)
  let hb : Array (Array (Array Nat × Array Nat)) := match aiF with
    | none => m.run (fun r => if (reps[r]!).isEmpty then #[] else surelyBeforeAll fin bounds false r reps[r]! mayF)
      (Array.range n)
    | some x => surelyBeforeAllRoles fin bounds false reps x mayF
  -- `f r p` for every landing of `rs`, once per run of landings (`f` is constant on runs)
  let perRun (f : Nat → Nat → Int) (rs : RoleSlot) : Array Int := Id.run do
    let mut out := Array.emptyWithCapacity rs.tx.size
    let mut last : Option (Nat × Int) := none
    for x in rs.tx do
      let k := runOf rs.role x.pos
      let v := match last with
        | some (k', v) => if k' == k then v else f rs.role x.pos
        | none => f rs.role x.pos
      last := some (k, v)
      out := out.push v
    return out
  let upTo := UpToIndex.of bounds
  -- (`ref`: `completedUpTo`, which scans the waits)
  let upToAt (done : Array Nat) (i : Nat) : Int := if ref then completedUpTo bounds done i else upTo.completed done i
  let floor (i r p : Nat) : Int := upToAt (hb[r]![runOf r p]!).1 i
  let used := (fin.zipIdx.filter (·.1.used)).map (·.2)
  -- slot `i` with every lander's landings given the floors `fl rs` (one per landing)
  let attributedOf (l : SlotLedger) (fl : RoleSlot → Array Int) : SlotLedger :=
    SlotLedger.attribute { l with staticWaiters := ((sw[l.slot.bar]!).map (· + l.slot.cta * nr)).filter
                                    (reachOk · l.slot.bar l.slot.idx),
                                  skippedWaiters := ((sw[l.slot.bar]!).map (· + l.slot.cta * nr)).filter
                                    (skipped · l.slot.bar),
                                  initDeclared := inited[l.slot.bar]!, converged,
                                  roles := l.roles.map fun rs => if !rs.lander then rs else
                                    { rs with tx := rs.tx.zipWith (fun x f => { x with floor := f }) (fl rs) } } ref
  -- Phase-ordered contents through landings (module doc): the slots still without contents,
  -- with the order of the landings whose phases the landers' attribution in `out` proved (P0-2
  -- only: the P1 specs do not read `phased`)
  let throughLandings (out : Array SlotLedger) : Array SlotLedger := Id.run do
    let open_ (l : SlotLedger) : Bool := 0 < l.lockstep && l.contents.isNone && !l.sequential && !l.phased
    if precise || !out.any open_ then return out
    let mut lands : Array (Array (Array (Int × Nat))) := fin.map fun _ => #[]
    for (a, i) in out.zip used do
      if a.roles.any (·.lander) && decide a.TxOk then
        lands := lands.set! i (a.roles.map fun rs => if !rs.lander then #[] else
          (rs.tx.filter (·.bytes > 0)).map fun x => (min (x.floor + 1) (a.completions + 1), x.pos + x.count - 1))
    if lands.all (·.all (·.isEmpty)) then return out
    let arrives := out.foldl (init := Array.replicate n #[]) fun acc l => if !open_ l then acc else
      l.roles.foldl (init := acc) fun acc rs => acc.modify rs.role (· ++ rs.arrivals.map (·.1))
    let arrives := arrives.map fun ps =>
      (if ref then ps.qsort (· < ·) else ps.mergeSort (· ≤ ·)).toList.eraseDups.toArray
    let hbL : Array (Array (Array Nat × Array Nat)) := match aiF with
      | none => (Array.range n).map fun r =>
        if (arrives[r]!).isEmpty then #[] else surelyBeforeAll fin bounds false r arrives[r]! mayS (lands := lands)
      | some x => surelyBeforeAllRoles fin bounds false arrives x mayS (lands := lands)
    let hbAt (r p : Nat) : Array Nat := ((hbL[r]?.bind (·[searchFirst arrives[r]! (· ≥ p)]?)).map (·.1)).getD #[]
    return (out.zip used).map fun (l, i) => if !open_ l then l else { l with phased := l.phasedWith (l.floorIn bounds i hbAt) }
  -- Invalidation (module doc): the order of each slot's first inval and the other roles' events
  let invaled := used.any fun i => !fin[i]!.invals.isEmpty && !fin[i]!.invalOthers.isEmpty
  let mayI := if !invaled then #[] else if !mayF.isEmpty then mayF
    else mayBeforeReturn fin bounds sizes (bytes := true) (ref := ref) (below := true) (m := m)
  let withInvals (res : Array SlotLedger) : Array SlotLedger := if !invaled then res else
    (res.zip used).map fun (l, i) =>
      if l.invals.isEmpty || l.invalOthers.isEmpty then l
      else { l with invalOrder := invalOrderOf fin bounds sizes nr mayI locAt i }
  let first := used.map fun i => attributedOf fin[i]! (perRun (floor i))
  if !first.any (·.txUndecided) then return withInvals (throughLandings first)
  -- Landers across rounds (module doc): candidate phases for the slots not decided, the
  -- happens-before they induce with the phases of the slots whose attribution holds, and
  -- the check that every landing's floor under it reaches the phase before its own
  -- per landing record (the slots of `cand` split by their candidate phases, `RoleSlot.splitTx`),
  -- its phase
  let mut puts : Std.HashMap (Nat × Nat × Nat) Int := {}
  let mut cand : Array Nat := #[]
  let mut known : Array Nat := #[]
  let mut fin := fin
  for (a, i) in first.zip used do
    if !a.roles.any (·.lander) then continue
    if a.txUndecided then
      cand := cand.push i
      let segs := a.roundPuts
      let mut roles := #[]
      for (rs, j) in fin[i]!.roles.zipIdx do
        if !rs.lander then
          roles := roles.push rs
          continue
        let (rs', phases) := rs.splitTx (segs.getD j #[])
        roles := roles.push rs'
        for (x, g) in rs'.tx.zip phases do
          puts := puts.insert (i, rs.role, x.pos) g
      fin := fin.set! i { fin[i]! with roles }
    else if decide a.TxOk then
      known := known.push i
      for rs in a.roles do
        if rs.lander then
          for x in rs.tx do
            puts := puts.insert (i, rs.role, x.pos) (min (x.floor + 1) (a.completions + 1))
  let mut out := first
  for _ in [0:cand.size + 1] do
    if cand.isEmpty then break
    let on := known ++ cand
    -- only landings with bytes: a phase needs each of them, so none can land later
    let lands : Array (Array (Array (Int × Nat))) := fin.mapIdx fun i l => l.roles.map fun rs =>
      if !rs.lander || !on.contains i then #[] else
        (rs.tx.filter (·.bytes > 0)).map fun x => (puts.getD (i, rs.role, x.pos) 0, x.pos + x.count - 1)
    let hb2 := if ref then m.run (fun r =>
        if reps[r]!.isEmpty then #[] else surelyBeforeAll fin bounds false r reps[r]! mayF (lands := lands))
        (Array.range n)
      else surelyBeforeAllRoles fin bounds false reps (ArrIx.of fin) mayF (lands := lands)
    let floor2 (i r p : Nat) : Int := upToAt (hb2[r]![runOf r p]!).1 i
    let holds (i : Nat) : Bool := fin[i]!.roles.all fun rs => !rs.lander ||
      (rs.tx.zip (perRun (floor2 i) rs)).all fun (x, f) => f ≥ puts.getD (i, rs.role, x.pos) 0 - 1
    if !known.all holds then break
    let second := cand.map fun i => (i, attributedOf fin[i]! fun rs => rs.tx.map fun x => puts.getD (i, rs.role, x.pos) 1 - 1)
    let bad := second.filter fun (i, a) => !holds i || !decide a.TxOk
    if bad.isEmpty then
      out := used.zipIdx.map fun (i, j) => ((second.find? (·.1 == i)).map (·.2)).getD first[j]!
      break
    cand := cand.filter fun i => !bad.any (·.1 == i)
  return withInvals (throughLandings out)

/-- The clusters of the run whose roles all ran to their end (a trace cut short, at an
out-of-bounds metadata load or an assumption that does not hold, has no meaningful ledger),
in the order of their first CTA, each with its CTAs by rank. -/
def Run.clusters (r : Run) : Array ClusterTrace := Id.run do
  let n := r.host.csize
  let mut idx : Std.HashMap (Nat × Nat × Nat) Nat := {}
  let mut out : Array ClusterTrace := #[]
  for c in r.ctas do
    let cid := r.host.clusterOf c.pid
    match idx[cid]? with
    | some i => out := out.modify i fun cl => { cl with ctas := cl.ctas.push c }
    | none =>
      idx := idx.insert cid out.size
      out := out.push { cid, ctas := #[c] }
  return (out.map fun cl => { cl with ctas := cl.ctas.qsort (·.rank < ·.rank) }).filter fun cl =>
    cl.ctas.size == n && cl.ctas.all (·.complete) && (cl.ctas.zipIdx.all fun (c, i) => c.rank == i)

/-- Barrier ledgers of the complete clusters (`Run.clusters`), with the cluster's coordinates
(the CTA's program id without clusters). -/
abbrev Ledgers := Array ((Nat × Nat × Nat) × Array SlotLedger)

def Run.ledgers (r : Run) : Ledgers := r.clusters.map fun c => (c.cid, ledger r.host c)

/-- The events of cluster `c`'s traces. -/
def ClusterTrace.events (c : ClusterTrace) : Nat :=
  c.ctas.foldl (fun n t => t.roles.foldl (fun n rt => n + rt.events.size) n) 0

/-- How `Run.ledgersPar` maps a cluster's roles (`ArrayMap`): in parallel where the run has few
clusters, or the cluster holds at least a 32nd of the run's events (it would otherwise keep one
worker busy long after the others finished), else one after another, the clusters already
filling the worker pool. -/
def ArrayMap.forCluster (clusters total : Nat) (c : ClusterTrace) : ArrayMap :=
  if clusters < 32 || 32 * c.events ≥ total then .par else .seq

/-- `ledger` computes the same with every `ArrayMap`. -/
theorem ledger_arrayMap (h : Host) (c : ClusterTrace) (precise ref : Bool) (m : ArrayMap) :
    ledger h c precise ref m = ledger h c precise ref := by
  rw [Subsingleton.elim m ArrayMap.par]

/-- `r.ledgers`, the clusters in parallel, a cluster's roles in parallel in a large cluster
(`ArrayMap.forCluster`; `ledgersPar_eq`). -/
def Run.ledgersPar (r : Run) : Ledgers :=
  let cs := r.clusters
  let total := cs.foldl (· + ·.events) 0
  parMap (fun c => (c.cid, ledger r.host c (m := .forCluster cs.size total c))) cs

theorem Run.ledgersPar_eq (r : Run) : r.ledgersPar = r.ledgers := by
  simp only [Run.ledgersPar, Run.ledgers, parMap_eq, ledger_arrayMap]

/-- The ledgers the P1 specs (P1-1, P1-2) use (`ledger` with `precise`). -/
def Run.ledgersP1 (r : Run) : Ledgers := r.clusters.map fun c => (c.cid, ledger r.host c true)

/-- `r.ledgersP1`, the clusters in parallel, a cluster's roles in parallel in a large cluster
(`ArrayMap.forCluster`; `ledgersP1Par_eq`). -/
def Run.ledgersP1Par (r : Run) : Ledgers :=
  let cs := r.clusters
  let total := cs.foldl (· + ·.events) 0
  parMap (fun c => (c.cid, ledger r.host c true (m := .forCluster cs.size total c))) cs

theorem Run.ledgersP1Par_eq (r : Run) : r.ledgersP1Par = r.ledgersP1 := by
  simp only [Run.ledgersP1Par, Run.ledgersP1, parMap_eq, ledger_arrayMap]

/-- `f`'s lines about every slot ledger of every cluster in `Ls` whose ledger converged (the
others get an `unconverged` line instead). -/
def forSlots (Ls : Ledgers) (f : Nat × Nat × Nat → SlotLedger → Array Issue) : Array Issue :=
  Ls.foldl (init := #[]) fun acc (pid, ls) => ls.foldl (init := acc) fun acc L =>
    if L.converged then acc ++ f pid L else acc

/-- The `not decided` line of P0-2 and P0-4 for each cluster in `Ls` whose ledger did not
converge. -/
def unconverged (h : Host) (Ls : Ledgers) : Array Issue :=
  Ls.filterMap fun (pid, ls) => if ls.all (·.converged) then none else
    some { loc := "", context := s!"{if h.csize ≤ 1 then "cta" else "cluster"} {pidStr pid}",
           msg := s!"not decided on this input: the barrier ledger of this {if h.csize ≤ 1 then "CTA" else "cluster"} does not converge (its last round still changes the phase classification or the lockstep contents), so its {ls.size} slot(s) are not checked; the lines of this spec that are not `not decided` lines are certain counterexamples" }

end KV
