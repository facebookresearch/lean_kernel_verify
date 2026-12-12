/-
Copyright (c) Meta Platforms, Inc. and affiliates.

This source code is licensed under the MIT license found in the
LICENSE file in the root directory of this source tree.
-/

/-
P1-1: TMEM reuse ordered (references/specs.md, "P1-1"), decided on a P1 KIR per cluster (a
CTA without clusters) whose role traces are all complete.

Model. A cell is (CTA, lane, 32-bit column) of a CTA's tensor-memory allocation. Every
tcgen05.ld/st/cp/mma is one access with exact lane x column rectangles, each read or
written, in the TMEM of one or more CTAs of the cluster (`Ev.tmem`; a cta_group::2 cp/mma
issued by one CTA accesses the TMEM of both CTAs of its pair). Two accesses of different roles
conflict when they access a common CTA's TMEM and some pair of their rectangles overlaps in
lanes and in columns and one of the two writes. Roles are the cluster's (Ledger.lean,
`ClusterTrace`); named barriers are per CTA.

Completion (PTX ISA, tcgen05 memory consistency): an ld/st completes at its role's next
`tcgen05.wait::ld/st` of the matching kind (never, if none follows); a cp/mma completes when
a later `tcgen05.commit` of the same thread has landed. A landing is seen only through a
wait that surely returned and needed it: if a wait needs m arrivals of role r on an
mbarrier slot on which every arrival of r is a commit, then the m-th commit event of r, or
a later one, has landed (m landed arrivals come from m distinct commit events), so every
cp/mma of r before the m-th commit event has completed. Roles that issue cp/mma must be
one warp (the frontend refuses others); a role with more warps gets no landing credit.
Maybe accesses (KIR change 45): ld/st and waits in an arm of a branch on data the frontend
ran as if taken. One whose completing wait follows it in its arm (`maybe` 2) completes at
the next wait of its kind (its arm's: the arm's events are contiguous); any other access
only at a wait that is not maybe. A maybe wait thus completes nothing outside its arm, so
the completions of the other accesses do not depend on whether an arm runs, and an arm that
does not run only removes accesses: P1-1 decided with them present holds without them. A
violation is certain only if it holds on every execution: one with a maybe access, or one a
maybe wait would remove had its arm run (`completesAny`), is U3.

Happens-before is the ledger's (Ledger.lean, `ledger` with `precise`, `Run.ledgersP1`),
plus named barriers, over role traces. The frontend gives a role of several warps only
mbarrier events all its warps issue (it splits roles otherwise; specs.md, "P1-1"), but its
warps need not be at one point. Partial credit (`creditArrivals`, Ledger.lean): if a wait
returned and its phase needs m arrivals of a role, some warp of the role issued the arrive
event that holds the m-th arrival (`Hb.done`: that warp passed the role's waits before it,
whose phases therefore completed), and every warp issued it only if the phase needs more
of its arrivals than all warps but one give (`Hb.every`; else every warp issued the
role's previous arrive event). Each warp gives one arrival of an mbarrier arrive in
`sound`, an equal part of it in `lock`, and 32 threads of a named-barrier arrival. An
ld/st completes only within `every`. A warp of a role running so far ahead of another
that its arrivals on a slot stand in for the other's is not modeled. Two closures are
computed before every access:
* `sound`: the waits at their sound phase lower bounds (`WaitRec.minPhase`); a wait that
  returned for phase k needs, of each arriving role, `k x count` minus the other roles'
  arrivals that may precede its return (`SlotLedger.needsWith`, `mayBeforeReturn`). No
  lockstep contents. A PASS rests on this closure only.
* `lock`, the lockstep reading at its most generous: the waits at `WaitRec.lockPhase`
  (presumed skips at c+2, laps the lockstep credit shows) and, on top of `sound`'s needs,
  each role's largest fitting lockstep share of every completed phase
  (`SlotLedger.lockNeeds`). A pair it cannot order is unordered under every fitting share
  assignment.
Named barriers: the j-th bar.sync of a role on id b waits for phase j of b, and phase k
needs `k x count - sum over the other roles o of cap_o(k)` arrivals of a role, with
`cap_o(k) = min(total_o, k x threads_o)` if o only uses bar.sync on b (a thread blocked in
bar.sync arrives at most once per phase) and `total_o` otherwise. That count assumes every
arriving thread is a role's; a KIR with `cta_threads` above its roles' threads has idle
warps (a Triton kernel's padding warps), which may arrive on a CTA-wide barrier. So, as
P1-2's: a named barrier whose participants all use bar.sync with one count, their threads
summing to it or its count `cta_threads`, completes its k-th phase with exactly the k-th
bar.sync of every participant (the same credit as the count above when no idle warp takes
part), and so does one whose count changes per phase in a pattern every participant follows
(`NamedSlot.chunkExact`: CuTe's epilogue, `bar.sync id, 128` of four warps, then
`bar.arrive id, 160` of the storing warp and `bar.sync id, 160` of the four)
(`NamedSlot.exact`); another one, with idle warps, orders only in `lock`. A named barrier
used with two counts otherwise orders nothing.

Decision. A conflicting cross-role pair (a, b) is ordered under a closure when a completes
before b is issued or b before a. P1-1 holds iff every such pair is ordered under `sound`
and every access is in range. FAIL: a pair not ordered even under `lock` (F1) whose
accesses both precede their roles' first waits the P1 ledger finds blocked; an access
outside lanes [0, 128) or the allocation's columns (F2); an ld/st outside the lane quarter
of its warp (F3). Undecided (the theorem is refuted, the report says `not decided`), when
no certain counterexample exists: U1 a pair ordered under `lock` but not under `sound`; U2
a pair not ordered even under `lock` one of whose accesses follows a wait the P1 ledger
finds blocked in its role (`P1Cta.firstBlocked`: in the lockstep model that access never
runs, so the pair may never run; P0-2 reports the hang), as P1-2's U4; U3 such a pair one of
whose accesses is maybe (it may never run), and an F2 or F3 access that is maybe. Undecided too: an
F1 pair in a cluster with a named barrier used with two counts that is not chunk-exact
(`twoCounts`), or whose ledger does not converge (its lockstep contents, and so `lock`, are
one round's: Ledger.lean).
Notes (no effect on the verdict): N1 a same-role pair involving a cp/mma that conflicts, is
not a PTX pipelined pair and is not separated by a completion; N2 an intra-role cross-warp
ld/st pair with no bar.sync of the role between the first one's completion and the second;
N3 a wait the ledger finds blocked (happens-before after it is vacuous).
-/
import KV.Spec.Ledger

namespace KV.TmemReuse

structure Rect where
  use : RectUse
  write : Bool
  l0 : Int
  l1 : Int
  c0 : Int
  c1 : Int
  deriving Inhabited, BEq

def Rect.overlaps (a b : Rect) : Bool :=
  max a.l0 b.l0 < min a.l1 b.l1 && max a.c0 b.c0 < min a.c1 b.c1

def Rect.conflicts (a b : Rect) : Bool := (a.write || b.write) && a.overlaps b

def Rect.show (r : Rect) : String :=
  s!"lanes [{r.l0},{r.l1}) x cols [{r.c0},{r.c1})"

def useName : RectUse → String
  | .data => "" | .d => "D " | .a => "A " | .sf => "SF "

structure Access where
  role : Nat
  warp : Int
  pos : Nat
  inst : TmemInst
  /-- Ranks of the CTAs whose TMEM it accesses. -/
  ctas : Array Nat
  rects : Array Rect
  loc : Loc
  site : Loc
  /-- ld/st: position of the role's next tcgen05.wait of the matching kind (the trace size
  if none: it never completes); cp/mma: unused. A maybe access (KIR change 45) whose arm
  holds its completing wait completes there; any other access only at a wait that is not
  maybe (an arm that may not run completes nothing outside it). -/
  done : Nat
  /-- In an arm of a branch on data (KIR change 45): it may not run. -/
  maybe : Bool := false
  /-- Its completing wait is its arm's (`maybe` 2): `done` is the next wait of its kind, maybe
  or not. Such accesses form runs of their own in `pairs` (`done` stays monotone in a run). -/
  arm : Bool := false
  /-- ld/st: the role's next tcgen05.wait of its kind, maybe or not: where it completes if every
  arm of a branch on data ran (`completesAny`). -/
  anyDone : Nat := 0
  deriving Inhabited

def Access.async (a : Access) : Bool := a.inst == .cp || a.inst == .mma

def instName : TmemInst → String
  | .ld => "tcgen05.ld" | .st => "tcgen05.st" | .cp => "tcgen05.cp" | .mma => "tcgen05.mma"

def Access.where_ (a : Access) : String :=
  if a.site.isEmpty || a.site == a.loc then a.loc else s!"{a.loc} (near {a.site})"

/-- The two accesses use the TMEM of a common CTA. -/
def Access.shareCta (a b : Access) : Bool := a.ctas.any (b.ctas.contains ·)

def Access.describe (h : Host) (cid : Nat × Nat × Nat) (a : Access) : String :=
  let rs := a.rects.toList.map fun r => s!"{if r.write then "writes" else "reads"} {useName r.use}{r.show}"
  let tm := if h.csize ≤ 1 then "" else
    s!" in the TMEM of {", ".intercalate (a.ctas.toList.map fun c => s!"cta {pidStr (h.pidOf cid c)}")}"
  s!"{instName a.inst} at {a.where_} (role {h.gRoleName cid a.role}, warp {a.warp}){tm} {", ".intercalate rs}"

/-- One role's events on a named barrier: (trace position, arrivals so far). -/
structure NamedRole where
  role : Nat
  arrivals : Array (Nat × Int)
  threads : Int
  syncOnly : Bool
  /-- Per event, in program order: (count, bar.sync?). -/
  ops : Array (Int × Bool)
  /-- The trace positions of its bar.syncs. -/
  syncs : Array Nat
  deriving Inhabited

def NamedRole.total (nr : NamedRole) : Int := (nr.arrivals.back?.map (·.2)).getD 0

/-- Arrivals of `o` that can count toward phases 1..k: a role that only uses bar.sync
arrives at most once per phase with its threads. -/
def NamedRole.cap (o : NamedRole) (k : Int) : Int :=
  if o.syncOnly then min o.total (k * o.threads) else o.total

structure NamedSlot where
  id : Int
  count : Int
  /-- Every event on the id uses one count. -/
  consistent : Bool
  roles : Array NamedRole
  deriving Inhabited

/-- Arrivals of `roles[j]` that phase k of the named barrier needs. -/
def NamedSlot.needs (s : NamedSlot) (j : Nat) (k : Int) : Int :=
  k * s.count - s.roles.zipIdx.foldl (fun acc (o, i) => if i == j then acc else acc + o.cap k) 0

/-- `nr`'s events on the id split into chunks, each some bar.arrives and then one bar.sync,
all of one count: per chunk (count, events); `none` if they do not (a bar.arrive after the
last bar.sync, or two counts in one chunk). -/
def NamedRole.chunks (nr : NamedRole) : Option (Array (Int × Nat)) := Id.run do
  let mut out : Array (Int × Nat) := #[]
  let mut cur : Option (Int × Nat) := none
  for (count, sync) in nr.ops do
    let (c, n) := cur.getD (count, 0)
    if c != count then return none
    cur := if sync then none else some (c, n + 1)
    if sync then out := out.push (c, n + 1)
  return if cur.isSome then none else some out

/-- The count changes per phase in a pattern every participant follows: each participant's
events split into chunks (`NamedRole.chunks`), as many per participant; chunk j names one count
c_j in every participant; the participants' threads make exactly c_j in their chunks j (each
event is every thread of its role arriving once); and no c_j is the CTA's thread count
(`ctaThreads`: idle warps the KIR has no role for may take part in a CTA-wide barrier). Then
phase j of the barrier is exactly the chunks j: once phases 1..j-1 completed with the chunks
1..j-1, a thread arrives in phase j only with its chunk j, since it reaches its chunk j+1 only
after the bar.sync ending its chunk j returned, when phase j completed; and phase j needs c_j
arrivals, exactly the chunks j's. So a participant's k-th bar.sync returned only after every
participant issued its chunk k, through its k-th bar.sync: `exact`'s credit (`exactCredit`).
This rests on `exact`'s trust item: the participants are the roles' threads. -/
def NamedSlot.chunkExact (ns : NamedSlot) (ctaThreads : Option Nat) : Bool :=
  match ns.roles.mapM (·.chunks) with
  | none => false
  | some cs =>
    let m := (cs[0]?.map (·.size)).getD 0
    0 < m && cs.all (·.size == m) && (List.range m).all fun j =>
      let c := cs[0]![j]!.1
      cs.all (·[j]!.1 == c) && ctaThreads.map Int.ofNat != some c &&
        (ns.roles.zip cs).foldl (fun a (nr, ch) => a + nr.threads * ch[j]!.2) 0 == c

/-- Every participating thread syncs once per phase: bar.sync only, one count, the
participating roles' threads making the count, or the count the CTA's (`ctaThreads`, KIR
`cta_threads`: every thread of it takes part, idle warps the KIR has no role for included),
so phase k completes with exactly the k-th bar.sync of every participant; or the count
changes per phase in a pattern every participant follows (`chunkExact`), with the same
credit. -/
def NamedSlot.exact (ns : NamedSlot) (ctaThreads : Option Nat) : Bool :=
  (ns.consistent && ns.roles.all (·.syncOnly) &&
    (ns.roles.foldl (· + ·.threads) 0 == ns.count || ctaThreads.map Int.ofNat == some ns.count)) ||
  ns.chunkExact ctaThreads

/-- A wait in its role's program order: (trace position, named barrier?, slot index in the
ledger or in the named slots, phase lower bound, per entry of the ledger slot's `roles` the
arrivals that may precede its return (`mayBeforeReturn`; empty: none known)). -/
abbrev PWait := Nat × Bool × Nat × Int × Array Int

/-! ## The P1 core: what P1-1 and P1-2 (StoreReuse.lean) share -/

/-- Named-barrier slots of a cluster's roles (`nr` kernel roles; named barriers are per CTA),
with each role's bar.sync waits (trace position, slot, phase). -/
def namedOf (croles : Array RoleTrace) (nr : Nat) : Array NamedSlot × Array (Array PWait) := Id.run do
  let mut named : Array NamedSlot := #[]
  -- the (CTA rank, id) of each entry of `named`: named barriers are per CTA
  let mut key : Array (Nat × Int) := #[]
  let mut nwaits : Array (Array PWait) := Array.replicate croles.size #[]
  for rt in croles do
    let r := rt.role
    let mut syncCount : Array (Int × Nat) := #[]
    for (e, pos) in rt.events.zipIdx do
      match e.ev with
      | .namedBar id count sync _ threads =>
        let k := (r / nr, id)
        let si := (key.findIdx? (· == k)).getD named.size
        if si == named.size then
          named := named.push { id, count, consistent := true, roles := #[] }
          key := key.push k
        named := named.modify si fun ns =>
          let ns := if ns.count != count then { ns with consistent := false } else ns
          let syncs := if sync then #[pos] else #[]
          match ns.roles.findIdx? (·.role == r) with
          | some j => { ns with roles := ns.roles.modify j fun x =>
              { x with arrivals := x.arrivals.push (pos, x.total + threads), syncOnly := x.syncOnly && sync,
                       ops := x.ops.push (count, sync), syncs := x.syncs ++ syncs } }
          | none => { ns with roles := ns.roles.push { role := r, arrivals := #[(pos, threads)], threads, syncOnly := sync,
                                                       ops := #[(count, sync)], syncs } }
        if sync then
          let j := ((syncCount.find? (·.1 == id)).map (·.2)).getD 0 + 1
          syncCount := (syncCount.filter (·.1 != id)).push (id, j)
          nwaits := nwaits.modify r (·.push (pos, true, si, (j : Int), #[]))
      | _ => pure ()
  return (named, nwaits)

/-- Per role, its mbarrier waits at the phase bounds `mbar` with the arrivals that may precede
their returns (`mayBeforeReturn`, also on the slots `keep` names; `known`: those the ledger
kept, `keptMay`, where it kept them), merged with its bar.sync waits `nwaits`, in program
order. -/
def mergedWaits (L : Array SlotLedger) (sizes : Array Nat) (nwaits : Array (Array PWait))
    (mbar : Array (Array WaitPos)) (keep : SlotLedger → Bool := fun _ => false)
    (known : Option (Nat → Nat → Array Int) := none) : Array (Array PWait) :=
  let may := mayBeforeReturn L mbar sizes (keep := keep) (known := known)
  (Array.range sizes.size).map fun r =>
    let mine : Array (Array Int) := may[r]!
    ((mbar[r]!.zipIdx.map fun (xi : WaitPos × Nat) =>
        let ((p, s, k), i) := xi
        ((p, false, s, k, mine[i]!) : PWait)) ++ nwaits[r]!).qsort (·.1 < ·.1)

/-- Waits the ledger finds blocked in the optimistic progress pass: (role, loc). -/
def blockedWaits (L : Array SlotLedger) : Array (Nat × Loc) :=
  L.foldl (init := #[]) fun acc l => l.roles.foldl (init := acc) fun acc rs =>
    rs.waits.foldl (init := acc) fun acc w => if w.blocked.isSome then acc.push (rs.role, w.loc) else acc

/-- Per role, the trace position of its first wait the ledger finds blocked (its trace size,
`sizes`, if none): in the lockstep model the role's later events never run. -/
def firstBlockedOf (L : Array SlotLedger) (sizes : Array Nat) : Array Nat :=
  L.foldl (init := sizes) fun acc l => l.roles.foldl (init := acc) fun acc rs =>
    rs.waits.foldl (init := acc) fun acc w => if w.blocked.isSome then acc.modify rs.role (min · w.pos) else acc

/-- Grow `h` to a fixpoint (Ledger.saturate's) over the waits inside the prefixes `done h`, each
credited by the spec's rule `apply`; `applied` counts per role the waits already applied. With
`closuresWith`, the reference for `closuresScc`, which computes the same closures (change them
alike). -/
@[specialize] def saturateWith {σ : Type} (done : σ → Array Nat) (apply : σ → PWait → σ)
    (waits : Array (Array PWait)) (h : σ) (applied : Array Nat) : σ × Array Nat := Id.run do
  -- `closuresScc` reads these conditions as its graph's edges: change both alike
  let mut h := h
  let mut applied := applied
  for _ in [0:waits.foldl (· + ·.size) 1] do
    let mut changed := false
    for r in [0:waits.size] do
      let ws := waits[r]!
      for i in [applied[r]!:ws.size] do
        let w := ws[i]!
        if w.1 ≥ (done h)[r]! then break
        applied := applied.modify r (· + 1)
        changed := true
        h := apply h w
    if !changed then break
  return (h, applied)

/-- A returned bar.sync for phase `k` of an exact named slot (`NamedSlot.exact`): every
participant passed its k-th bar.sync, in some and in every thread (`done`, `every`). -/
def NamedSlot.exactCredit (ns : NamedSlot) (k : Int) (done every : Array Nat) : Array Nat × Array Nat := Id.run do
  let mut done := done
  let mut every := every
  for nr in ns.roles do
    match nr.syncs[(k - 1).toNat]? with
    | some q =>
      done := done.modify nr.role (max · (q + 1))
      every := every.modify nr.role (max · (q + 1))
    | none => pure ()
  return (done, every)

/-- Per role in `wanted`, the closures before a point of the role after k of its waits, k = 0 ..
its waits, each from the one before: `sat h r p applied` saturates `h` with role `r` at `p`. The
reference for `closuresScc` (KV/SelfCheck.lean and tests/lean/fast_paths.lean compare them). -/
def closuresWith {σ : Type} (init : σ) (sat : σ → Nat → Nat → Array Nat → σ × Array Nat)
    (waits : Array (Array PWait)) (wanted : Array Bool) : Array (Array σ) := Id.run do
  -- `closuresScc` computes the same closures (its nodes are these points): change both alike
  let n := waits.size
  let mut out : Array (Array σ) := Array.replicate n #[]
  for r in [0:n] do
    if !wanted.getD r false then continue
    let mut h := init
    let mut applied := Array.replicate n 0
    let mut hs : Array σ := #[]
    for k in [0:waits[r]!.size + 1] do
      let start := if k = 0 then 0 else waits[r]![k - 1]!.1 + 1
      (h, applied) := sat h r start applied
      hs := hs.push h
    out := out.set! r hs
  return out

/-- `closuresWith` for the saturation `saturateWith done apply` from `bot` (with `sat h r p` the
saturation of `raise h r p`), for all roles at once instead of one role of `wanted` after
another; `closuresWith` stays the reference (KV/SelfCheck.lean and tests/lean/fast_paths.lean
compare the two). It rests on each spec's credit being a join that depends on the wait only,
`apply h w = join h (apply bot w)`, and on a wait applying once its role's `done` passes its
position (`saturateWith`): then the closure of a set of facts is the join of the closures of
each fact. So the closure before the point after k waits of role q, V(q, k), is the least
solution of V(q, 0) = `bot` and, for w = `waits[q][i]` and f = `apply bot w`,

  V(q, i + 1) = raise f q (w's position + 1) ⊔ V(q, i) ⊔ V(q', c q') for each role q',

`c q'` the number of waits of q' before `(done f)[q']` (those f lets q' pass): the join of the
constants (the first term) of the nodes (q, i + 1) reachable along the other terms. The nodes
of a strongly connected component reach the same nodes (the participants of a named barrier's
phase wait on each other), so they share one value: the components come in Tarjan's order, each
after every component it reaches, each with the join of its nodes' constants and of the values
of the components they reach. One `apply` per wait, where `closuresWith` applies every wait
again for each role it is asked for. -/
def closuresScc {σ : Type} [Inhabited σ] (bot : σ) (apply : σ → PWait → σ) (join : σ → σ → σ)
    (done : σ → Array Nat) (raise : σ → Nat → Nat → σ) (waits : Array (Array PWait))
    (wanted : Array Bool) : Array (Array σ) := Id.run do
  -- the edges mirror `saturateWith`'s test (a wait applies once `done` passes its position) and
  -- the nodes `closuresWith`'s points: change them alike
  let n := waits.size
  -- node `base[q] + i` is V(q, i + 1)
  let base : Array Nat := waits.foldl (init := #[0]) fun acc ws => acc.push (acc.back! + ws.size)
  let total := base.back!
  let mut cst : Array σ := Array.emptyWithCapacity total
  let mut succ : Array (Array Nat) := Array.emptyWithCapacity total
  let mut edges := 0
  for q in [0:n] do
    let ws := waits[q]!
    for i in [0:ws.size] do
      let w := ws[i]!
      let f := apply bot w
      let d := done f
      let mut out : Array Nat := if i == 0 then #[] else #[base[q]! + i - 1]
      for q' in [0:n] do
        let x := d.getD q' 0
        if x == 0 then continue
        -- the waits of q' before position x; on q's own chain only a later node adds anything
        let c := searchFirst waits[q']! (·.1 ≥ x)
        if c == 0 || (q' == q && c ≤ i + 1) then continue
        out := out.push (base[q']! + c - 1)
      cst := cst.push (raise f q (w.1 + 1))
      edges := edges + out.size
      succ := succ.push out
  -- Tarjan's components, iteratively: `index` (`total`: not visited yet) and `low` per node,
  -- the stack of nodes in unfinished components, the DFS path with each node's next successor
  let mut index : Array Nat := Array.replicate total total
  let mut low : Array Nat := Array.replicate total 0
  let mut onStack : Array Bool := Array.replicate total false
  let mut comp : Array Nat := Array.replicate total total
  let mut stack : Array Nat := #[]
  let mut path : Array (Nat × Nat) := #[]
  let mut vals : Array σ := Array.replicate total bot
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
          -- v's component, the stack down to v; every node it reaches outside it has its value
          let mut members : Array Nat := #[]
          for _ in [0:stack.size] do
            let x := stack.back!
            stack := stack.pop
            onStack := onStack.set! x false
            comp := comp.set! x comps
            members := members.push x
            if x == v then break
          let mut val := bot
          for x in members do
            val := join val cst[x]!
            for u in succ[x]! do
              if comp[u]! != comps then val := join val vals[u]!
          for x in members do
            vals := vals.set! x val
          comps := comps + 1
  let mut out : Array (Array σ) := Array.replicate n #[]
  for q in [0:n] do
    if !wanted.getD q false then continue
    out := out.set! q (#[bot] ++ vals.extract base[q]! base[q + 1]!)
  return out

/-- The closure of `closuresWith` before position `q` of role `r`. -/
def before {σ : Type} [Inhabited σ] (waits : Array (Array PWait)) (H : Array (Array σ)) (r q : Nat) : σ :=
  (H[r]!)[searchFirst waits[r]! (·.1 ≥ q)]!

/-- The loc of the event at position `p` of role `r`. -/
def locAt (roles : Array RoleTrace) (r p : Nat) : Loc := ((roles[r]?.bind (·.events[p]?)).map (·.loc)).getD "?"

/-- "cta (x,y,z)", or "cluster (x,y,z)" in a cluster launch. -/
def ctxName (h : Host) (pid : Nat × Nat × Nat) : String :=
  if h.csize ≤ 1 then s!"cta {pidStr pid}" else s!"cluster {pidStr pid}"

/-- One line per distinct `key i j` of the pairs `(i, j)` that `pick` takes from `xs`: `line i j e`
of the first, `e` the number of the others. -/
def groupPairsWith {α : Type} (xs : Array α) (pick : α → Option (Nat × Nat)) (key : Nat → Nat → Loc × Loc)
    (line : Nat → Nat → Nat → Issue) : Array Issue := Id.run do
  let mut keys : Array (Nat × Nat × Nat) := #[]  -- (first pair i j, extra), by first occurrence
  let mut at_ : Std.HashMap (Loc × Loc) Nat := {}  -- each key's index in `keys`
  for x in xs do
    if let some (i, j) := pick x then
      let xy := key i j
      match at_[xy]? with
      | some t => keys := keys.modify t fun (i', j', e) => (i', j', e + 1)
      | none =>
        at_ := at_.insert xy keys.size
        keys := keys.push (i, j, 0)
  return keys.map fun (i, j, e) => line i j e

/-- `groupPairsWith` of the pairs of `ps` of kind `k`. -/
def groupPairs {κ : Type} [BEq κ] (ps : Array (Nat × Nat × κ)) (k : κ) (key : Nat → Nat → Loc × Loc)
    (line : Nat → Nat → Nat → Issue) : Array Issue :=
  groupPairsWith ps (fun (i, j, k') => if k' == k then some (i, j) else none) key line

/-- The ids of the named slots used with two counts that are not exact (`exact`: per slot,
`NamedSlot.exact`): they order nothing. -/
def twoCounts (named : Array NamedSlot) (exact : Array Bool) : Array Int :=
  (named.zip exact).filterMap fun (ns, e) => if ns.consistent || e then none else some ns.id

/-- Why the F lines `fails` of cluster `pid` are not certain (a named barrier used with two counts
in no fixed per-phase pattern, `twoCounts`, or a ledger that does not converge: `unconverged`, in
the spec's words), and the `not decided` line that heads them. -/
def failsUndecided (h : Host) (pid : Nat × Nat × Nat) (named : Array NamedSlot) (exact : Array Bool)
    (ledger : Array SlotLedger) (fails : Array Issue) (unconverged : String) : Option String × Array Issue :=
  let bad := twoCounts named exact
  let why : Option String :=
    if !bad.isEmpty then
      some s!"named barrier(s) {bad.toList} are used with two counts, in no per-phase pattern every participant follows, so they order nothing; the unordered pairs below may be ordered by them"
    else if !ledger.all (·.converged) then
      some s!"the barrier ledger of this {if h.csize ≤ 1 then "CTA" else "cluster"} does not converge, so {unconverged}"
    else none
  (why, match why with
    | some w => if fails.isEmpty then #[] else #[{ loc := "", context := ctxName h pid, msg := s!"not decided on this input: {w}" }]
    | none => #[])

/-- The note of spec `label` on the blocked waits (role, loc) of cluster `pid`. -/
def blockedNote (h : Host) (pid : Nat × Nat × Nat) (blocked : Array (Nat × Loc)) (label : String) : Array Issue :=
  match blocked[0]? with
  | some (role, loc) =>
    #[{ loc, context := s!"{ctxName h pid} role {h.gRoleName pid role}",
        msg := s!"the P1 ledger finds {blocked.size} wait(s) that never return in the lockstep model (P0-2): happens-before after them is vacuous, so other {label} lines may be their consequences" }]
  | none => #[]

/-- `issues`, then the undecided pair lines `undec`, after a `not decided` line `msg` (at the first
of them) if nothing is `certain`. -/
def withUndecided (issues : Array Issue) (certain : Bool) (undec : Array Issue) (msg : String) : Array Issue :=
  if undec.isEmpty then issues else
    let first := undec[0]?
    let head : Array Issue := if certain then #[] else
      #[{ loc := (first.map (·.loc)).getD "", context := (first.map (·.context)).getD "",
          msg := s!"not decided on this input: {msg}" }]
    issues ++ head ++ undec

/-- Per role: the trace prefix that surely happened in some warp of the role (`done`: the
waits there returned), the one that surely happened in every warp (`every`: an ld/st there
completed if its tcgen05.wait is in it too; module doc, "Partial credit") and the position
before which every cp/mma surely completed (`landed`). -/
structure Hb where
  done : Array Nat
  every : Array Nat
  landed : Array Nat
  deriving Inhabited, BEq

/-- Per role the larger prefix of `a` and `b` (`closuresScc`'s join). -/
def Hb.join (a b : Hb) : Hb :=
  { done := Array.zipWith max a.done b.done, every := Array.zipWith max a.every b.every,
    landed := Array.zipWith max a.landed b.landed }

structure P1Cta where
  /-- The cluster's coordinates (the CTA's program id without clusters). -/
  pid : Nat × Nat × Nat
  /-- The cluster's roles (`ClusterTrace.roles`). -/
  roles : Array RoleTrace
  ledger : Array SlotLedger
  named : Array NamedSlot
  /-- Per named slot, `NamedSlot.exact`. -/
  exact : Array Bool
  /-- The CTA has threads outside the KIR's roles (KIR `cta_threads`): idle warps. -/
  idle : Bool
  /-- Per ledger slot and entry of its `roles`: every arrival of that role is a commit. -/
  commitOnly : Array (Array Bool)
  /-- Per role, its waits at their sound phase lower bounds (`sound`). -/
  waits : Array (Array PWait)
  warps : Array Nat
  sizes : Array Nat
  /-- Per role, the positions of its bar.sync events. -/
  syncs : Array (Array Nat)
  /-- Role-major, ascending positions. -/
  accesses : Array Access
  sound : Array Hb
  /-- The `lock` closures (waits at `lockPhase`), computed only if some conflicting pair is
  unordered under `sound`. -/
  lock : Thunk (Array Hb)
  /-- Waits the ledger finds blocked in the optimistic progress pass: (role, loc). -/
  blocked : Array (Nat × Loc)
  /-- Per role, the trace position of its first wait the ledger finds blocked (its trace
  size if none; `firstBlockedOf`): the role's later events do not run in the lockstep model. -/
  firstBlocked : Array Nat
  deriving Inhabited

/-- What a returned wait `w` shows (the credit `saturateP1` applies to `h`), with the waits at
`lockPhase` and their lockstep needs if `lockstep`: a wait inside the prefix some warp of its
role surely passed (`Hb.done`) returned, so each arriving role issued the arrivals its phase
needs (`SlotLedger.needsWith`; with `lockstep` at least `SlotLedger.lockNeeds`), credited by
`creditArrivals` (module doc, "Partial credit"), and on a commit-only slot of a one-warp role
the needed commit landed. Each bound depends on `w` only, and `h` only rises to it. -/
def creditP1 (C : P1Cta) (lockstep : Bool) (h : Hb) : PWait → Hb
  | (_, named, s, k, may) => Id.run do
    let mut done := h.done
    let mut every := h.every
    let mut landed := h.landed
    if named then
      let ns := C.named[s]!
      if C.exact[s]! then
        -- phase k is the k-th bar.sync of every participating thread
        (done, every) := ns.exactCredit k done every
      else if ns.consistent && (!C.idle || lockstep) then
        -- with idle warps, threads outside the roles may arrive: the lock reading only
        for (nr, j) in ns.roles.zipIdx do
          -- every thread of the role arrives: 32 per warp
          let w := C.warps[nr.role]!
          let (one, all) := creditArrivals nr.arrivals w (· / ((max w 1 : Nat) : Int)) (ns.needs j k)
          done := done.modify nr.role (max · one)
          every := every.modify nr.role (max · all)
    else
      let l := C.ledger[s]!
      for (rs, j) in l.roles.zipIdx do
        let m := l.needsWith j k false may
        let m := if lockstep then max m (l.lockNeeds j k) else m
        let w := C.warps[rs.role]!
        let (one, all) := creditArrivals rs.arrivals w (warpShare w lockstep) m
        done := done.modify rs.role (max · one)
        every := every.modify rs.role (max · all)
        -- the needed commit event (one warp) is at position `one - 1`
        if 0 < one && (C.commitOnly[s]!.getD j false) && w == 1 then
          landed := landed.modify rs.role (max · (one - 1))
    return { done, every, landed }

/-- Grow `h` to a fixpoint (Ledger.saturate with named barriers and commit landing) over
the waits `waits` (`C.waits`, or those at `lockPhase`), each credited by `creditP1`.
`applied` counts per role the waits already applied. -/
def saturateP1 (C : P1Cta) (waits : Array (Array PWait)) (lockstep : Bool) (h : Hb) (applied : Array Nat) :
    Hb × Array Nat :=
  saturateWith (·.done) (creditP1 C lockstep) waits h applied

/-- The closure before every access (indexed like `C.accesses`): the one before its position
of its role (`closuresScc`, `before`; the start state before a point at position q of role r
is `done[r] = q`: its warp passed the role's earlier events; `ref`: by `closuresWith` with
`saturateP1`, the reference). -/
def closures (C : P1Cta) (waits : Array (Array PWait)) (lockstep : Bool) (ref : Bool := false) : Array Hb :=
  let n := C.sizes.size
  let bot : Hb := { done := Array.replicate n 0, every := Array.replicate n 0, landed := Array.replicate n 0 }
  let raise (h : Hb) (r p : Nat) : Hb := { h with done := h.done.modify r (max · p) }
  let wanted := C.accesses.foldl (init := Array.replicate n false) fun w a => w.set! a.role true
  let H := if ref then
      closuresWith bot (fun h r p applied => saturateP1 C waits lockstep (raise h r p) applied) waits wanted
    else closuresScc bot (creditP1 C lockstep) Hb.join (·.done) raise waits wanted
  C.accesses.map fun a => before waits H a.role a.pos

/-- `a` surely completed within `h` (an ld/st: in every warp of its role, since a phase
may complete without the issuing warp's arrival). -/
def completes (a : Access) (h : Hb) : Bool :=
  if a.async then a.pos < h.landed[a.role]! else a.done < h.every[a.role]!

/-- `completes` had every arm of a branch on data run, its waits too (`Access.anyDone`): a pair
unordered under `completes` but ordered so is not certain (U3, KIR change 45). -/
def completesAny (a : Access) (h : Hb) : Bool :=
  if a.async then a.pos < h.landed[a.role]! else a.anyDone < h.every[a.role]!

/-- The P1 view of cluster `cl` with its barrier ledger `L` (Ledger.lean); `roleWarps` per
kernel role; `ctaThreads` the KIR's `cta_threads`; `ref`: the closures by the reference
(`closures`). -/
def build (cl : ClusterTrace) (L : Array SlotLedger) (roleWarps : Array Nat) (ctaThreads : Option Nat := none)
    (ref : Bool := false) : P1Cta := Id.run do
  let nr := max 1 roleWarps.size
  let croles := cl.roles nr
  let n := croles.size
  let (named, nwaits) := namedOf croles nr
  let mut accesses : Array Access := #[]
  let mut plain : Array (Array SlotKey) := Array.replicate n #[]
  for rt in croles do
    let r := rt.role
    let evs := rt.events
    -- the role's next tcgen05.wait::ld / ::st after each access: a wait that is not maybe
    -- (KIR change 45), or any one for a maybe access whose arm holds its wait (`maybe` 2:
    -- the next one of its kind is its arm's, the arm's events being contiguous)
    let mut nextLd := evs.size
    let mut nextSt := evs.size
    let mut anyLd := evs.size
    let mut anySt := evs.size
    let mut doneAt : Array Nat := Array.replicate evs.size evs.size
    let mut anyAt : Array Nat := Array.replicate evs.size evs.size
    for k in [0:evs.size] do
      let i := evs.size - 1 - k
      match evs[i]?.map (·.ev) with
      | some (Ev.tmemWait ld m) =>
        if ld then anyLd := i else anySt := i
        if !m then if ld then nextLd := i else nextSt := i
      | some (Ev.tmem inst _ _ _ _ m) =>
        doneAt := doneAt.set! i (if inst == .ld then (if m == 2 then anyLd else nextLd)
          else if m == 2 then anySt else nextSt)
        anyAt := anyAt.set! i (if inst == .ld then anyLd else anySt)
      | _ => pure ()
    for (e, pos) in evs.zipIdx do
      match e.ev with
      | .tmem inst w ctas rects site m =>
        let rs := rects.map fun (use, write, l0, l1, c0, c1) => ({ use, write, l0, l1, c0, c1 } : Rect)
        accesses := accesses.push { role := r, warp := w, pos, inst, ctas, rects := rs, loc := e.loc, site,
                                    done := doneAt[pos]!, maybe := m != 0, arm := m == 2,
                                    anyDone := anyAt[pos]! }
      | .arrive s _ false _ =>
        if !(plain[r]!.contains s.key) then plain := plain.modify r (·.push s.key)
      | _ => pure ()
  let sizes := croles.map (·.events.size)
  let commitOnly := L.map fun l => l.roles.map fun rs =>
    !rs.arrivals.isEmpty && !(plain[rs.role]!.contains l.slot.key)
  let warps := (Array.range n).map fun g => roleWarps.getD (g % nr) 1
  let exact := named.map (·.exact ctaThreads)
  let idle := ctaThreads.any (· > 32 * roleWarps.foldl (· + ·) 0)
  let C : P1Cta := { pid := cl.cid, roles := croles, ledger := L, named, exact, idle, commitOnly,
                     waits := mergedWaits L sizes nwaits (waitBounds L n (·.minPhase)),
                     warps, sizes, syncs := nwaits.map (·.map (·.1)), accesses, sound := #[], lock := Thunk.pure #[],
                     blocked := blockedWaits L, firstBlocked := firstBlockedOf L sizes }
  let C := { C with sound := closures C C.waits false ref }
  return { C with lock := Thunk.mk fun _ => closures C (mergedWaits L sizes nwaits (waitBounds L n (·.lockPhase))) true ref }

/-! ## Pairs -/

/-- PTX pipelined pairs (same warp, `x` issued before `y`): the ISA orders them without a
wait (mma A/SF reads -> mma D, mma A/SF reads -> cp, mma D -> mma D at the same address and
shape, cp -> mma A/SF reads at the same address, and ld/st -> ld/st). -/
def pipelined (a : Access) (x : Rect) (b : Access) (y : Rect) : Bool :=
  match a.inst, b.inst with
  | .mma, .mma => ((x.use == .a || x.use == .sf) && y.use == .d) || (x.use == .d && y.use == .d && x == y)
  | .mma, .cp => x.use == .a || x.use == .sf
  | .cp, .mma => (y.use == .a || y.use == .sf) && x.c0 == y.c0 && x.l0 == y.l0
  | .ld, .ld | .ld, .st | .st, .ld | .st, .st => true
  | _, _ => false

inductive PairKind where
  /-- F1: a cross-role pair not ordered even under the lockstep reading (`lock`). -/
  | fail
  /-- U1: a cross-role pair ordered under `lock` but not under `sound`. -/
  | lockOnly
  /-- N1: a same-role hazard involving a cp/mma. -/
  | sameRole
  /-- N2: an intra-role cross-warp ld/st pair not separated by a bar.sync of the role. -/
  | crossWarp
  /-- U2: a cross-role pair not ordered even under `lock`, one of whose accesses follows a
  wait the ledger finds blocked in its role (`P1Cta.afterBlocked`): in the lockstep model
  that access never runs (P1-2's U4). -/
  | blocked
  /-- U3 (KIR change 45): a cross-role pair not ordered even under `lock`, one of whose
  accesses is a maybe access (in an arm of a branch on data): the pair may never run; or one
  that would be ordered under `lock` had every such arm run, its waits too (`completesAny`):
  ordered on the executions that take the arms. -/
  | maybe
  deriving BEq, Inhabited

def PairKind.code : PairKind → Nat
  | .fail => 0 | .lockOnly => 1 | .sameRole => 2 | .crossWarp => 3 | .blocked => 4 | .maybe => 5

def PairKind.ofCode : Nat → PairKind
  | 0 => .fail | 1 => .lockOnly | 2 => .sameRole | 3 => .crossWarp | 4 => .blocked | _ => .maybe

/-- Classified pairs `(i, j, kind)` packed one per `Nat`, `(i x base + j) x 8 + kind.code` with
every index below `base`: below 2^63 (for fewer than 2^29 accesses) a packed pair is a scalar,
where a triple would be three heap objects (a CTA can have tens of millions of pairs). -/
structure Pairs where
  base : Nat
  data : Array Nat
  deriving Inhabited

def Pairs.size (ps : Pairs) : Nat := ps.data.size

def Pairs.kindAt (p : Nat) : PairKind := PairKind.ofCode (p % 8)

def Pairs.decode (ps : Pairs) (p : Nat) : Nat × Nat × PairKind :=
  (p / 8 / ps.base, p / 8 % ps.base, Pairs.kindAt p)

def Pairs.toArray (ps : Pairs) : Array (Nat × Nat × PairKind) := ps.data.map ps.decode

/-- The pairs of kind `k`. -/
def Pairs.count (ps : Pairs) (k : PairKind) : Nat := ps.data.foldl (fun n p => if p % 8 == k.code then n + 1 else n) 0

/-- Per access of `C`, an id of its line, one per distinct line, and the number of lines. -/
def locIds (C : P1Cta) : Array Nat × Nat := Id.run do
  let mut ids : Std.HashMap Loc Nat := {}
  let mut locId : Array Nat := Array.emptyWithCapacity C.accesses.size
  for a in C.accesses do
    match ids[a.loc]? with
    | some k => locId := locId.push k
    | none =>
      locId := locId.push ids.size
      ids := ids.insert a.loc ids.size
  return (locId, ids.size)

/-- What P1-1's decision and report read of a CTA's classified pairs (`pairs`): per kind code the
number of pairs, and per key (the unordered pair of the two accesses' lines, `locIds`, and the
kind), in the order of the key's first pair in `pairs`' order, that pair `(kind, i, j)` and the
number of the key's other pairs. -/
structure PairAgg where
  counts : Array Nat
  firsts : Array (Nat × Nat × Nat)
  extra : Array Nat
  deriving BEq, Inhabited

/-- The aggregate of the pairs `ps` of `C` (`PairAgg`), in one pass over them: the reference
`pairAgg`'s result is compared with (KV/SelfCheck.lean), on `pairs`' list. A table holds every
key when there are few lines, else a map. -/
def PairAgg.ofPairs (C : P1Cta) (ps : Pairs) : PairAgg := Id.run do
  let (locId, n) := locIds C
  let nl := max 1 n
  let dense := nl * nl * 8 ≤ 16777216
  -- per key, 1 + its index in `firsts` (0: not seen yet)
  let mut table : Array Nat := if dense then Array.replicate (nl * nl * 8) 0 else #[]
  let mut map : Std.HashMap Nat Nat := {}
  let mut firsts : Array (Nat × Nat × Nat) := #[]
  let mut extra : Array Nat := #[]
  let mut counts : Array Nat := Array.replicate 8 0
  for p in ps.data do
    let k := p % 8
    let i := p / 8 / ps.base
    let j := p / 8 % ps.base
    let (x, y) := (locId[i]!, locId[j]!)
    let key := ((min x y) * nl + max x y) * 8 + k
    counts := counts.modify k (· + 1)
    let t := if dense then table[key]! else map.getD key 0
    if t == 0 then
      if dense then table := table.set! key (firsts.size + 1) else map := map.insert key (firsts.size + 1)
      firsts := firsts.push (k, i, j)
      extra := extra.push 0
    else extra := extra.modify (t - 1) (· + 1)
  return { counts, firsts, extra }

/-- One task's tally in `pairAgg`: per key met (`index`: key -> its slot), its least packed pair
and its number of pairs. -/
structure GroupTally where
  index : Std.HashMap Nat Nat := {}
  keys : Array Nat := #[]
  least : Array Nat := #[]
  count : Array Nat := #[]

/-- `t` with `n` pairs of key `key`, the least of them packed as `p`. -/
@[inline] def GroupTally.add (t : GroupTally) (key p : Nat) (n : Nat := 1) : GroupTally :=
  match t.index[key]? with
  | some s => { t with least := t.least.modify s (min · p), count := t.count.modify s (· + n) }
  | none => { index := t.index.insert key t.keys.size, keys := t.keys.push key, least := t.least.push p,
              count := t.count.push n }

/-- What decides whether an access conflicts with another in a group (`firstConflictIs`, with
or without `pipelined`) and the key of the pair (`locIds`): its line's id, its instruction and its
rectangles. Accesses of a run with the same class conflict with an access alike. -/
def classKey (lineId : Nat) (a : Access) : Nat × Nat × Array (Nat × Bool × Int × Int × Int × Int) :=
  (lineId, (match a.inst with | .ld => 0 | .st => 1 | .cp => 2 | .mma => 3),
   a.rects.map fun r => ((match r.use with | .data => 0 | .d => 1 | .a => 2 | .sf => 3), r.write, r.l0, r.l1, r.c0, r.c1))

/-- Per key met: its least packed pair, the key and its number of pairs. -/
def GroupTally.entries (t : GroupTally) : Array (Nat × Nat × Nat) :=
  (t.keys.zip (t.least.zip t.count)).map fun (key, (l, c)) => (l, key, c)

/-- `a` follows its role's first wait the ledger finds blocked (`P1Cta.firstBlocked`). -/
def P1Cta.afterBlocked (C : P1Cta) (a : Access) : Bool := a.pos > C.firstBlocked[a.role]!

/-- Column group of a column (groups of 32, clamped to `[0, nb)`). -/
def group (nb : Nat) (c : Int) : Nat := min (nb - 1) (if c < 0 then 0 else (c / 32).toNat)

/-- The column group of the first conflicting rectangle pair of `a` and `b` (or of a
non-pipelined one, `samePipe`), where the pair is tested exactly once. -/
def firstConflict (nb : Nat) (a b : Access) (skip : Rect → Rect → Bool) : Option Nat := Id.run do
  let mut best : Option Nat := none
  for x in a.rects do
    for y in b.rects do
      if x.conflicts y && !skip x y then
        let g := group nb (max x.c0 y.c0)
        best := some (match best with | some g' => min g g' | none => g)
  return best

/-- `firstConflict nb a b skip == some g`, the pair search's test, without building the option:
some conflicting rectangle pair lies in group `g` and none in a group below it (stopping at the
first such). -/
def firstConflictIs (nb : Nat) (a b : Access) (skip : Rect → Rect → Bool) (g : Nat) : Bool := Id.run do
  let mut found := false
  for x in a.rects do
    for y in b.rects do
      if x.conflicts y && !skip x y then
        let g' := group nb (max x.c0 y.c0)
        if g' < g then return false
        if g' == g then found := true
  return found

/-- A bar.sync of the role lies strictly between positions `lo` and `hi`. -/
def syncBetween (C : P1Cta) (r : Nat) (lo hi : Nat) : Bool :=
  C.syncs[r]!.any fun p => lo < p && p < hi

/-- How an access completes (`completes`): 0 a tcgen05.ld and 1 a tcgen05.st (at the role's
next wait of the kind, `Access.done`), 2 a cp or mma (when a later commit has landed). -/
def Access.kind (a : Access) : Nat := match a.inst with | .ld => 0 | .st => 1 | _ => 2

/-- The classified conflicting pairs of the CTA (indices into `C.accesses`, first issued
first within a role), each once, by column group of the first conflict (`firstConflict`),
then by index: every pair (i, j), i < j, sharing a CTA's TMEM, that
* across roles conflicts and is not ordered under `sound` (`completes a C.sound[j]` or
  `completes b C.sound[i]`): U1 if ordered under `lock`, else U2 if one of the two follows
  a wait the ledger finds blocked in its role (`P1Cta.afterBlocked`), else F1;
* in one role (i issued first), ld/st of two warps, conflicts and has no bar.sync of the role
  between i's completion and j: N2;
* in one role with a cp or mma, conflicts in a pair the ISA does not pipeline (`pipelined`)
  and i does not complete before j (`completes a C.sound[j]`): N1;
found without trying every pair. Within a column group (accesses touching its 32 columns), the
accesses of one role, warp and `Access.kind` form a run in program order, on which, for a
later access b:
* those that complete before b is issued (`completes _ C.sound[j]`) are a prefix: `done`
  does not decrease within a kind and a cp/mma's position increases;
* those before which b completes (`completes b C.sound[i]`) are a suffix: the closure before a
  point grows with the point (`closures`);
* those with a bar.sync of the role between their completion and b (`syncBetween`) are a
  prefix: those whose `done` lies before the role's last bar.sync before b.
So only the accesses between the two bounds (binary search) are tried; a run of b's own warp's
ld/st, which the ISA pipelines with b's ld/st, is skipped. The column groups are searched in
parallel tasks, each sorting its own pairs (a pair is found in one group only), and their pairs
are concatenated in group order. -/
def pairs (C : P1Cta) (cols : Nat) : Pairs := Id.run do
  let nb := max 1 ((cols + 31) / 32)
  -- per column group: its accesses (ascending index) and their runs (role, warp, kind, CTAs): a
  -- run's accesses share a CTA with an access exactly when its CTAs do, so the search skips the
  -- runs of other CTAs (a run's window is its part of the window of its role, warp and kind)
  let mut all : Array (Array Nat) := Array.replicate nb #[]
  let mut keys : Array (Array (Nat × Int × Nat × Array Nat)) := Array.replicate nb #[]
  let mut runs : Array (Array (Array Nat)) := Array.replicate nb #[]
  for (a, i) in C.accesses.zipIdx do
    let mut gs : Array Nat := #[]
    for x in a.rects do
      for g in [group nb x.c0 : group nb (x.c1 - 1) + 1] do
        if !gs.contains g then gs := gs.push g
    -- an "arm" access completes at its arm's wait, earlier than a plain one before it may:
    -- runs of their own keep `done` monotone in a run (the searches below rely on it)
    let key := (a.role, a.warp, a.kind + (if a.arm then 4 else 0), a.ctas)
    for g in gs do
      all := all.modify g (·.push i)
      match keys[g]!.findIdx? (· == key) with
      | some t => runs := runs.modify g (·.modify t (·.push i))
      | none =>
        keys := keys.modify g (·.push key)
        runs := runs.modify g (·.push #[i])
  let H := C.sound
  -- each pair of a group as `(i x B + j) x 8 + kind`, sorted: by i, then j
  let B := max 1 C.accesses.size
  let pack (i j : Nat) (k : PairKind) : Nat := (i * B + j) * 8 + k.code
  let search (g : Nat) : Array Nat := Id.run do
    let mut out : Array Nat := #[]
    for j in all[g]! do
      let b := C.accesses[j]!
      -- the role's last bar.sync before b (N2)
      let ss := C.syncs[b.role]!
      let k := searchFirst ss (· ≥ b.pos)
      let lastSync := if k == 0 then none else ss[k - 1]?
      -- (a run's accesses have its CTAs: they share one with b, `Access.shareCta`)
      for ((r, w, kind, cs), run) in keys[g]!.zip runs[g]! do
        if r > b.role || !cs.any (b.ctas.contains ·) then continue
        if r < b.role then
          -- across roles: neither completes before the other is issued under `sound`
          let lo := searchFirst run fun i => !completes C.accesses[i]! H[j]!
          let hi := searchFirst run fun i => completes b H[i]!
          for u in [lo:hi] do
            let i := run[u]!
            let a := C.accesses[i]!
            if firstConflictIs nb a b (fun _ _ => false) g then
              let ord (H : Array Hb) := completes a H[j]! || completes b H[i]!
              let ordAny := completesAny a C.lock.get[j]! || completesAny b C.lock.get[i]!
              out := out.push (pack i j (if ord C.lock.get then .lockOnly
                else if C.afterBlocked a || C.afterBlocked b then .blocked
                else if a.maybe || b.maybe || ordAny then .maybe else .fail))
        else
          -- one role: a issued before b
          let hi := searchFirst run (· ≥ j)
          if !b.async && kind != 2 then
            -- ld/st pairs: of b's warp the ISA pipelines; of another warp, N2
            if w == b.warp then continue
            let lo := match lastSync with
              | some p => searchFirst run fun i => C.accesses[i]!.done ≥ p
              | none => 0
            for u in [lo:hi] do
              let i := run[u]!
              let a := C.accesses[i]!
              if firstConflictIs nb a b (fun _ _ => false) g then
                out := out.push (pack i j .crossWarp)
          else
            let lo := searchFirst run fun i => !completes C.accesses[i]! H[j]!
            for u in [lo:hi] do
              let i := run[u]!
              let a := C.accesses[i]!
              if firstConflictIs nb a b (pipelined a · b ·) g then
                out := out.push (pack i j .sameRole)
    -- a pair is found once (in its first conflicting group): the packed values are distinct
    -- (`pairAgg` repeats this search, tallying where this one pushes)
    return out.qsort (· < ·)
  return { base := B, data := (parMap search (Array.range nb)).flatten }

/-- `searchFirst xs p` (the first index of `xs` whose element `p` holds of, `p` false then true
along `xs`), searched outward from `hint` (doubling steps, then halving) instead of over all of
`xs`; the same for every `hint` (tests/lean/fast_paths.lean). `pairAgg`'s window bounds move
little from one later access to the next. -/
@[specialize] def searchFirstFrom {α : Type} [Inhabited α] (xs : Array α) (p : α → Bool) (hint : Nat) :
    Nat := Id.run do
  let n := xs.size
  let h := min hint n
  -- the answer lies in [lo, hi]
  let mut lo := 0
  let mut hi := n
  if h < n && !p xs[h]! then
    -- above h: the first probe h + 2^k that `p` holds of, or n
    lo := h + 1
    let mut step := 1
    for _ in [0:64] do
      let q := h + step
      if q ≥ n then break
      if p xs[q]! then
        hi := q
        break
      lo := q + 1
      step := 2 * step
  else
    -- at or below h: the last probe h - 2^k that `p` fails on, or 0
    hi := h
    let mut step := 1
    for _ in [0:64] do
      if step > h then break
      let q := h - step
      if !p xs[q]! then
        lo := q + 1
        break
      hi := q
      step := 2 * step
  for _ in [0:n + 1] do
    if lo ≥ hi then break
    let mid := (lo + hi) / 2
    if p xs[mid]! then hi := mid else lo := mid + 1
  return lo

/-- `PairAgg.ofPairs C (pairs C cols)`, without the list of pairs: `pairs`' search (its body is
the reference this one is compared with, KV/SelfCheck.lean), where each pair it finds is
tallied under its key (`locIds`) instead of pushed. Parallel tasks of at most 2048 later
accesses of a column group (a group's work is uneven), each keeping per key its least packed
pair and its number of pairs (`GroupTally`); then the groups in order, each group's tallies
combined, its keys by least pair (`pairs` concatenates the groups' sorted pairs so). In one role,
the accesses of a run's window are tried per class (`classKey`: line, instruction and
rectangles), each class's first one for all of them: they conflict with the later access alike,
and its pairs' key and least pair are theirs. The lockstep closures (`C.lock`) are computed only
if a pair across roles is found, as in `pairs`, but before the tasks that need them run. -/
def pairAgg (C : P1Cta) (cols : Nat) : PairAgg := Id.run do
  let nb := max 1 ((cols + 31) / 32)
  -- per column group: its accesses (ascending index) and their runs (role, warp, kind, CTAs): a
  -- run's accesses share a CTA with an access exactly when its CTAs do, so the search skips the
  -- runs of other CTAs (a run's window is its part of the window of its role, warp and kind)
  let mut all : Array (Array Nat) := Array.replicate nb #[]
  let mut keys : Array (Array (Nat × Int × Nat × Array Nat)) := Array.replicate nb #[]
  let mut runs : Array (Array (Array Nat)) := Array.replicate nb #[]
  for (a, i) in C.accesses.zipIdx do
    let mut gs : Array Nat := #[]
    for x in a.rects do
      for g in [group nb x.c0 : group nb (x.c1 - 1) + 1] do
        if !gs.contains g then gs := gs.push g
    -- an "arm" access completes at its arm's wait, earlier than a plain one before it may:
    -- runs of their own keep `done` monotone in a run (the searches below rely on it)
    let key := (a.role, a.warp, a.kind + (if a.arm then 4 else 0), a.ctas)
    for g in gs do
      all := all.modify g (·.push i)
      match keys[g]!.findIdx? (· == key) with
      | some t => runs := runs.modify g (·.modify t (·.push i))
      | none =>
        keys := keys.modify g (·.push key)
        runs := runs.modify g (·.push #[i])
  let H := C.sound
  -- each pair of a group as `(i x B + j) x 8 + kind`, sorted: by i, then j
  let B := max 1 C.accesses.size
  let pack (i j : Nat) (k : PairKind) : Nat := (i * B + j) * 8 + k.code
  let (locId, n) := locIds C
  let nl := max 1 n
  -- per group, per run: its accesses' classes (`classKey`), each as the positions in the run of
  -- its accesses, ascending
  let classes : Array (Array (Array (Array Nat))) := runs.map fun rs => rs.map fun run => Id.run do
    let mut at_ : Std.HashMap (Nat × Nat × Array (Nat × Bool × Int × Int × Int × Int)) Nat := {}
    let mut out : Array (Array Nat) := #[]
    for (i, u) in run.zipIdx do
      let key := classKey locId[i]! C.accesses[i]!
      match at_[key]? with
      | some t => out := out.modify t (·.push u)
      | none =>
        at_ := at_.insert key out.size
        out := out.push #[u]
    return out
  -- a pair's key: its two accesses' lines (unordered) and its kind
  let keyOf (i j : Nat) (k : PairKind) : Nat :=
    let (x, y) := (locId[i]!, locId[j]!)
    ((min x y) * nl + max x y) * 8 + k.code
  -- the accesses `[lo, hi)` of group `g`'s list as the later access of their pairs; `HL` the
  -- closures under the lockstep reading (`C.lock`), and without them (`none`) the task stops at
  -- the first pair across roles, which needs them (`none`)
  let search (HL : Option (Array Hb)) (task : Nat × Nat × Nat) : Option (Array (Nat × Nat × Nat)) := Id.run do
    let (g, lo, hi) := task
    -- the group's runs copied for the task: the tasks of a group read them all the time, and
    -- shared, the reads update the same reference counts at once
    let kr := (keys[g]!.zip (runs[g]!.map (·.map id))).zip (classes[g]!.map (·.map (·.map id)))
    let mut tally : GroupTally := {}
    -- each window bound's last value per run, and per class of a run, where its next search
    -- starts (`searchFirstFrom`)
    let mut crossLo : Array Nat := Array.replicate kr.size 0
    let mut crossHi : Array Nat := Array.replicate kr.size 0
    let mut sameLo : Array Nat := Array.replicate kr.size 0
    let mut sameHi : Array Nat := Array.replicate kr.size 0
    let mut clsLo : Array (Array Nat) := kr.map fun (_, cls) => Array.replicate cls.size 0
    let mut clsHi : Array (Array Nat) := kr.map fun (_, cls) => Array.replicate cls.size 0
    for j in all[g]!.extract lo hi do
      let b := C.accesses[j]!
      -- the role's last bar.sync before b (N2)
      let ss := C.syncs[b.role]!
      let k := searchFirst ss (· ≥ b.pos)
      let lastSync := if k == 0 then none else ss[k - 1]?
      -- (a run's accesses have its CTAs: they share one with b, `Access.shareCta`)
      for t in [0:kr.size] do
        let (((r, w, kind, cs), run), cls) := kr[t]!
        if r > b.role || !cs.any (b.ctas.contains ·) then continue
        if r < b.role then
          -- across roles: neither completes before the other is issued under `sound`
          let lo := searchFirstFrom run (fun i => !completes C.accesses[i]! H[j]!) crossLo[t]!
          let hi := searchFirstFrom run (fun i => completes b H[i]!) crossHi[t]!
          crossLo := crossLo.set! t lo
          crossHi := crossHi.set! t hi
          for u in [lo:hi] do
            let i := run[u]!
            let a := C.accesses[i]!
            if firstConflictIs nb a b (fun _ _ => false) g then
              let some HL := HL | return none
              let ord (H : Array Hb) := completes a H[j]! || completes b H[i]!
              let ordAny := completesAny a HL[j]! || completesAny b HL[i]!
              let k : PairKind := if ord HL then .lockOnly
                else if C.afterBlocked a || C.afterBlocked b then .blocked
                else if a.maybe || b.maybe || ordAny then .maybe else .fail
              tally := tally.add (keyOf i j k) (pack i j k)
        else
          -- one role: a issued before b
          let hi := searchFirstFrom run (· ≥ j) sameHi[t]!
          sameHi := sameHi.set! t hi
          if !b.async && kind != 2 then
            -- ld/st pairs: of b's warp the ISA pipelines; of another warp, N2
            if w == b.warp then continue
            let lo := match lastSync with
              | some p => searchFirstFrom run (fun i => C.accesses[i]!.done ≥ p) sameLo[t]!
              | none => 0
            sameLo := sameLo.set! t lo
            -- per class, its accesses in the window all conflict with b or none does: the class's
            -- first one is tested, and the pairs of all of them are counted (where `pairs` tries
            -- each); a class all of whose accesses lie outside the window has none in it
            if hi ≤ lo then continue
            for c in [0:cls.size] do
              let ms := cls[c]!
              if ms.back! < lo || hi ≤ ms[0]! then continue
              let f := searchFirstFrom ms (· ≥ lo) clsLo[t]![c]!
              let e := searchFirstFrom ms (· ≥ hi) clsHi[t]![c]!
              clsLo := clsLo.modify t (·.set! c f)
              clsHi := clsHi.modify t (·.set! c e)
              if f < e then
                let i := run[ms[f]!]!
                if firstConflictIs nb C.accesses[i]! b (fun _ _ => false) g then
                  tally := tally.add (keyOf i j .crossWarp) (pack i j .crossWarp) (e - f)
          else
            let lo := searchFirstFrom run (fun i => !completes C.accesses[i]! H[j]!) sameLo[t]!
            sameLo := sameLo.set! t lo
            if hi ≤ lo then continue
            for c in [0:cls.size] do
              let ms := cls[c]!
              if ms.back! < lo || hi ≤ ms[0]! then continue
              let f := searchFirstFrom ms (· ≥ lo) clsLo[t]![c]!
              let e := searchFirstFrom ms (· ≥ hi) clsHi[t]![c]!
              clsLo := clsLo.modify t (·.set! c f)
              clsHi := clsHi.modify t (·.set! c e)
              if f < e then
                let i := run[ms[f]!]!
                let a := C.accesses[i]!
                if firstConflictIs nb a b (pipelined a · b ·) g then
                  tally := tally.add (keyOf i j .sameRole) (pack i j .sameRole) (e - f)
    return some tally.entries
  -- tasks of at most 2048 later accesses of one group (a group's work is uneven), in order
  let tasks := (Array.range nb).flatMap fun g =>
    (Array.range ((all[g]!.size + 2047) / 2048)).map fun t => (g, t * 2048, (t + 1) * 2048)
  -- first without the lockstep closures (a thunk that the tasks would wait on together, every
  -- one but the one computing it spinning); if a task met a pair across roles, it again with them
  let first := parMap (search none) tasks
  let tallies := if first.all (·.isSome) then first.map (·.getD #[]) else
    let HL := C.lock.get
    parMap (fun ((t, r) : (Nat × Nat × Nat) × Option (Array (Nat × Nat × Nat))) =>
      r.getD ((search (some HL) t).getD #[])) (tasks.zip first)
  -- the groups in order: a key's first pair is its least in the first group that has it
  let mut at_ : Std.HashMap Nat Nat := {}
  let mut firsts : Array (Nat × Nat × Nat) := #[]
  let mut extra : Array Nat := #[]
  let mut counts : Array Nat := Array.replicate 8 0
  let mut ti := 0
  for g in [0:nb] do
    -- the group's tasks' tallies combined: per key its least pair and its number of pairs
    let mut byKey : Std.HashMap Nat (Nat × Nat) := {}
    while ti < tasks.size && tasks[ti]!.1 == g do
      for (p, key, c) in tallies[ti]! do
        byKey := byKey.insert key (match byKey[key]? with | some (l, c') => (min l p, c' + c) | none => (p, c))
      ti := ti + 1
    let es := (byKey.toArray.map fun (key, (p, c)) => (p, key, c)).qsort (·.1 < ·.1)
    for (p, key, c) in es do
      counts := counts.modify (key % 8) (· + c)
      match at_[key]? with
      | some t => extra := extra.modify t (· + c)
      | none =>
        at_ := at_.insert key firsts.size
        firsts := firsts.push (key % 8, p / 8 / B, p / 8 % B)
        extra := extra.push (c - 1)
  return { counts, firsts, extra }

/-! ## Decision -/

def allocCols (t : Option TmemInfo) : Nat := (t.map (·.cols)).getD 512

/-- F2: every rectangle inside lanes [0, 128) and the allocation's columns. -/
def Access.inRange (cols : Nat) (a : Access) : Bool :=
  a.rects.all fun r => 0 ≤ r.l0 && r.l1 ≤ 128 && r.l0 < r.l1 && 0 ≤ r.c0 && r.c1 ≤ cols && r.c0 < r.c1

/-- F3: an ld/st accesses only the lane quarter of its warp. -/
def Access.inQuarter (a : Access) : Bool :=
  a.async || a.rects.all fun r => 32 * (a.warp % 4) ≤ r.l0 && r.l1 ≤ 32 * (a.warp % 4) + 32

/-- Every access is in range and the aggregate `a` (`pairAgg C cols`) counts no F1, U1, U2 or U3
pair. -/
def ctaOkAgg (cols : Nat) (C : P1Cta) (a : PairAgg) : Bool :=
  C.accesses.all (fun a => a.inRange cols && a.inQuarter) &&
    [PairKind.fail, .lockOnly, .blocked, .maybe].all fun k => a.counts.getD k.code 0 == 0

/-- Every access is in range and every conflicting cross-role pair is ordered under `sound`
(`pairAgg`, the classified pairs of `pairs` tallied). -/
def ctaOk (cols : Nat) (C : P1Cta) : Bool := ctaOkAgg cols C (pairAgg C cols)

/-- The P1-1 view of every complete cluster, the clusters in parallel tasks (`ref`: the closures by
the reference). -/
def p1Ctas (r : Run) (Ls : Ledgers) (ref : Bool := false) : Array P1Cta :=
  let warps := r.host.kernel.roles.toArray.map (·.warps)
  parMap (fun (c, (_, L)) => build c L warps r.host.kernel.cta_threads ref) (r.clusters.zip Ls)

def cols (r : Run) : Nat := allocCols r.host.kernel.tmem

/-- P1-1 on one run: in every complete CTA every access is in range and every conflicting
cross-role pair is ordered under sound happens-before (over the P1 ledgers). -/
def Holds (r : Run) : Prop := ∀ c ∈ p1Ctas r r.ledgersP1, ctaOk (cols r) c = true

instance (r : Run) : Decidable (Holds r) := by unfold Holds; infer_instance

/-- Every CTA with the aggregate of its conflicting pairs (`pairAgg`), the CTAs in parallel
(`parMapFew`: a few on threads of their own, as each waits on the tasks of its search twice); the
decision and the report (`analyzeWith`) share them (`holdsB_eq`). -/
def withPairs (cols : Nat) (Cs : Array P1Cta) : Array (P1Cta × PairAgg) :=
  parMapFew (fun C => (C, pairAgg C cols)) Cs

/-- `decide (∀ c ∈ Cs, ctaOk cols c = true)` from `withPairs cols Cs` (`holdsB_eq`). -/
def holdsB (cols : Nat) (cps : Array (P1Cta × PairAgg)) : Bool :=
  cps.all fun (C, a) => ctaOkAgg cols C a

theorem holdsB_eq (cols : Nat) (Cs : Array P1Cta) :
    holdsB cols (withPairs cols Cs) = decide (∀ c ∈ Cs, ctaOk cols c = true) := by
  rw [Bool.eq_iff_iff, decide_eq_true_iff]
  unfold holdsB withPairs ctaOk
  simp only [parMapFew_eq, Array.all_map, Function.comp_def, Array.all_eq_true']

/-! ## Counterexamples and notes -/

def ctx (h : Host) (C : P1Cta) (a b : Access) : String :=
  if h.csize ≤ 1 then s!"cta {pidStr C.pid} roles {h.roleName a.role} / {h.roleName b.role}"
  else s!"cluster {pidStr C.pid} roles {h.gRoleName C.pid a.role} / {h.gRoleName C.pid b.role}"

/-- Why `a` does not complete before `b` is issued under `H` (the closure before b). -/
def whyNot (h : Host) (C : P1Cta) (a b : Access) (H : Hb) : String :=
  let rn := h.gRoleName C.pid a.role
  if a.async then
    let l := H.landed[a.role]!
    s!"{instName a.inst} completes only when a later commit of {rn} lands, and the latest commit whose landing the waits before {instName b.inst} need is " ++
      (if l == 0 then "none" else s!"at {locAt C.roles a.role l}")
  else
    let d := H.every[a.role]!
    let one := H.done[a.role]!
    (if a.done ≥ (C.roles[a.role]?.map (·.events.size)).getD 0 then s!"{instName a.inst} never completes (no tcgen05.wait::{if a.inst == .ld then "ld" else "st"} follows it in {rn})"
     else s!"{instName a.inst} completes at the tcgen05.wait at {locAt C.roles a.role a.done}") ++
    s!", and the latest {rn} event surely before {instName b.inst} is " ++
      (if d == 0 then "none" else s!"at {locAt C.roles a.role (d - 1)}") ++
      (if one ≤ d then "" else
        s!" in every warp (some warp of {rn} surely reached {locAt C.roles a.role (one - 1)}, but the waits need only part of the arrivals there)")

def pairIssue (h : Host) (C : P1Cta) (i j : Nat) (k : PairKind) (extra : Nat) : Issue :=
  let a := C.accesses[i]!
  let b := C.accesses[j]!
  -- the line is the non-MMA access that writes (else the other one)
  let swap := if a.inst == .mma && b.inst != .mma then true
    else if b.inst == .mma && a.inst != .mma then false
    else !(a.rects.any (·.write) && !b.rects.any (·.write))
  let (pi, qi) := if swap then (j, i) else (i, j)
  let p := C.accesses[pi]!
  let q := C.accesses[qi]!
  let more := if extra = 0 then "" else s!" ({extra} more pair(s) at these two lines in this {if h.csize ≤ 1 then "CTA" else "cluster"})"
  let d (x : Access) := x.describe h C.pid
  let msg := match k with
    | .fail => s!"{d p}; {d q}: unordered, even under the lockstep reading. {whyNot h C q p C.lock.get[pi]!}. {whyNot h C p q C.lock.get[qi]!}"
    | .lockOnly => s!"{d p}; {d q}: ordered only under the lockstep contents of the ledger, an assumption (no sound happens-before edge: {whyNot h C q p C.sound[pi]!}; {whyNot h C p q C.sound[qi]!})"
    | .sameRole => s!"{d a}, then {d b}: same-role hazard (not a PTX pipelined pair, and no completion of the first lies between them)"
    | .crossWarp => s!"{d a}, then {d b}: intra-role cross-warp pair ordered only by the lockstep reading of the role (no bar.sync of the role after the first one completes)"
    | .blocked =>
      let x := if C.afterBlocked p then p else q
      s!"{d p}; {d q}: unordered, even under the lockstep reading, but the {instName x.inst} at {x.where_} follows a wait the P1 ledger finds blocked (it never returns in the lockstep model: P0-2), so the pair may never run"
    | .maybe =>
      if p.maybe || q.maybe then
        let x := if p.maybe then p else q
        s!"{d p}; {d q}: unordered, even under the lockstep reading, but the {instName x.inst} at {x.where_} lies in an arm of a branch on data (KIR change 45), so the pair may never run. {whyNot h C q p C.lock.get[pi]!}. {whyNot h C p q C.lock.get[qi]!}"
      else
        s!"{d p}; {d q}: unordered unless an arm of a branch on data runs (KIR change 45): a tcgen05.wait in such an arm would complete one of them, so the violation is not certain. {whyNot h C q p C.lock.get[pi]!}. {whyNot h C p q C.lock.get[qi]!}"
  { loc := p.loc, context := ctx h C a b, msg := msg ++ more }

/-- Pairs of kind `k`, one line per distinct (line, partner line) with a count. -/
def pairIssues (h : Host) (C : P1Cta) (ps : Pairs) (k : PairKind) : Array Issue :=
  groupPairsWith ps.data (fun p => if p % 8 == k.code then some (p / 8 / ps.base, p / 8 % ps.base) else none) (fun i j =>
      let a := C.accesses[i]!
      let b := C.accesses[j]!
      if a.loc ≤ b.loc then (a.loc, b.loc) else (b.loc, a.loc))
    fun i j e => pairIssue h C i j k e

/-- The pair lines of every kind (as `pairIssues` makes them from the list of pairs, the
reference) and the counts of every kind, indexed by `PairKind.code`, from the aggregate `a` of
`C`'s pairs. -/
def PairAgg.lines (a : PairAgg) (h : Host) (C : P1Cta) : Array (Array Issue) × Array Nat :=
  ((Array.range 6).map fun k => ((a.firsts.zip a.extra).filter (·.1.1 == k)).map fun ((_, i, j), e) =>
    pairIssue h C i j (PairKind.ofCode k) e, a.counts)

/-- F2 and F3 lines of the accesses that run (`maybe` false), or of the maybe accesses
(`maybe`: KIR change 45, not certain). -/
def rangeIssues (h : Host) (cols : Nat) (C : P1Cta) (maybe : Bool := false) : Array Issue :=
  let tail := if maybe then " (it lies in an arm of a branch on data, KIR change 45: it may not run)" else ""
  C.accesses.filterMap fun a =>
    let cx := if h.csize ≤ 1 then s!"cta {pidStr C.pid} role {h.roleName a.role}"
      else s!"cluster {pidStr C.pid} role {h.gRoleName C.pid a.role}"
    if a.maybe != maybe then none
    else if !a.inRange cols then some { loc := a.loc, context := cx, msg := s!"{a.describe h C.pid}: outside lanes [0,128) x cols [0,{cols}) of the allocation{tail}" }
    else if !a.inQuarter then some { loc := a.loc, context := cx, msg := s!"{a.describe h C.pid}: outside lanes [{(32 : Int) * (a.warp % 4)},{(32 : Int) * (a.warp % 4) + 32}), the lane quarter of warp {a.warp}{tail}" }
    else none

structure P1Out where
  issues : Array Issue
  notes : Array Issue
  /-- Some issue is a certain counterexample: F2, F3, or F1 in a cluster whose named barriers
  each have one count or are chunk-exact and whose ledger converged. A refuted P1-1 without
  one is undecided on the input. -/
  certain : Bool
  accesses : Nat
  pairs : Nat
  /-- U1 pairs (ordered only under the lockstep reading). -/
  lockOnly : Nat
  /-- U2 pairs (unordered, one access after a wait the ledger finds blocked). -/
  afterBlocked : Nat
  /-- U3 pairs (unordered, one access in an arm of a branch on data). -/
  maybePairs : Nat := 0
  named : Nat
  /-- The named barriers used with two counts that are not chunk-exact (`twoCounts`). -/
  inconsistent : Array Int
  blocked : Nat

/-- P1-1's verdict lines and notes on run `r` with its P1 ledgers `Ls = r.ledgersP1`. Issue
order: a stopped-trace line, then per CTA the certain counterexamples (F2, F3, and F1 where
every named barrier has one count or is chunk-exact and the ledger converged) or, with another
named barrier (`twoCounts`) or a ledger that does not converge, a `not decided` line and its
F1 lines; then the
U1 and U2 lines of each CTA, after a `not decided` line if nothing above is certain. -/
def analyze (r : Run) (Ls : Ledgers) : P1Out :=
  analyzeLines r ((p1Ctas r Ls).map fun C =>
    let ps := pairs C (cols r)
    (C, ((Array.range 6).map fun k => pairIssues r.host C ps (PairKind.ofCode k),
      (Array.range 6).map fun k => ps.count (PairKind.ofCode k))))
where
  /-- `analyze` from every CTA with its pair lines and counts of every kind (`PairAgg.lines`;
  `analyze` makes them from `pairs`' list with `pairIssues` and `Pairs.count`, the reference). -/
  analyzeLines (r : Run) (cls : Array (P1Cta × Array (Array Issue) × Array Nat)) : P1Out := Id.run do
  let h := r.host
  let mut issues : Array Issue := #[]
  let mut certain := false
  let mut undec : Array Issue := #[]
  let mut nlock := 0
  let mut nafter := 0
  let mut nmaybe := 0
  let mut notes : Array Issue := #[]
  let mut nacc := 0
  let mut npairs := 0
  let mut nnamed := 0
  let mut incons : Array Int := #[]
  let mut nblocked := 0
  for (C, (ls, ns)) in cls do
    let fails := ls[PairKind.fail.code]!
    let ranges := rangeIssues h (cols r) C
    -- F1 is certain only if the named barriers each have one count and the cluster's ledger
    -- converged (else the lockstep contents behind `lock` are one round's, not a fixpoint's)
    let (why, und) := failsUndecided h C.pid C.named C.exact C.ledger fails
      "the lockstep contents the pairs below are judged under are one round's, not a fixpoint's; they may be ordered under another round's"
    certain := certain || !ranges.isEmpty || (why.isNone && !fails.isEmpty)
    issues := issues ++ ranges ++ und ++ fails
    let mranges := rangeIssues h (cols r) C true
    undec := undec ++ mranges ++ ls[PairKind.lockOnly.code]! ++ ls[PairKind.blocked.code]! ++
      ls[PairKind.maybe.code]!
    nmaybe := nmaybe + mranges.size
    nlock := nlock + ns[PairKind.lockOnly.code]!
    nafter := nafter + ns[PairKind.blocked.code]!
    nmaybe := nmaybe + ns[PairKind.maybe.code]!
    notes := notes ++ ls[PairKind.sameRole.code]! ++ ls[PairKind.crossWarp.code]! ++ blockedNote h C.pid C.blocked "P1-1"
    nacc := nacc + C.accesses.size
    npairs := npairs + ns.foldl (· + ·) 0
    nnamed := nnamed + C.named.size
    incons := incons ++ twoCounts C.named C.exact
    nblocked := nblocked + C.blocked.size
  -- U1, U2, U3: not certain; the input is undecided unless a certain counterexample exists
  let lockMsg := s!"{nlock} conflicting pair(s) of TMEM accesses are ordered only under the ledger's lockstep contents (an assumption), not by sound happens-before"
  let afterMsg := s!"{nafter} conflicting pair(s) of TMEM accesses are unordered, but one access of each follows a wait the P1 ledger finds blocked (it never returns in the lockstep model: P0-2), so they may never run"
  let maybeMsg := s!"{nmaybe} conflicting pair(s) or out-of-range access(es) of TMEM are not certain: an access of each lies in an arm of a branch on data, or a wait in such an arm would order the pair (KIR change 45)"
  let msgs := (if nlock == 0 then [] else [lockMsg]) ++ (if nafter == 0 then [] else [afterMsg]) ++
    (if nmaybe == 0 then [] else [maybeMsg])
  issues := withUndecided issues certain undec <|
    "; ".intercalate (if msgs.isEmpty then [lockMsg] else msgs) ++
      "; P1-1 is proved only if sound happens-before orders every pair"
  -- a stopped role trace leaves P1-1 undecided (as P0-2..P0-5)
  return { issues := undecided r ++ issues, notes, certain, accesses := nacc, pairs := npairs, lockOnly := nlock,
           afterBlocked := nafter, maybePairs := nmaybe, named := nnamed, inconsistent := incons,
           blocked := nblocked }
  /-- `analyze` from the CTAs with their pair aggregates (`withPairs`, shared with the decision):
  each CTA's lines from its aggregate (`PairAgg.lines`), the CTAs in parallel. -/
  analyzeWith (r : Run) (cps : Array (P1Cta × PairAgg)) : P1Out :=
    analyzeLines r (parMap (fun ((C, a) : P1Cta × PairAgg) => (C, a.lines r.host C)) cps)

end KV.TmemReuse
