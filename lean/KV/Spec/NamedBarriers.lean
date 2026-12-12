/-
Copyright (c) Meta Platforms, Inc. and affiliates.

This source code is licensed under the MIT license found in the
LICENSE file in the root directory of this source tree.
-/

/-
P0-6: named barriers convergent (references/specs.md), decided on the P0-6 KIR of a
variant (top-level `nbar`, file suffix .nb.json; frontend/ptx/nbar.py), per CTA. Every
event is executed by every warp of its role (the frontend splits roles so):
`named_bar` (an aligned barrier instruction with constant id and count: each warp arrives
with its 32 threads; with `all`, one that names no thread count: a barrier for all threads
of the CTA, which threads that exit release, PTX ISA `exit`), `nb_open` (one the frontend
cannot count: reached under a condition its participants may not share) and `nb_rep` (the
begin and end of a region repeated a number of times the model does not fix, the same in
every warp of the role).

A violation is certain in the extracted model:

* a reached `nb_open` marked certain, outside every repeated region: the model admits
  participants that diverge (thread-index constants that differ; warps that read
  different values of a strong load or an atomic, or leave a spin loop in different
  iterations);
* a count no set of warps meets, outside every repeated region: not a positive multiple of
  32, or above the CTA's threads;
* while only `sync` operations have run (each warp blocks in each one, so every instance
  holds exactly one operation of each warp that completes it), an instance whose
  operations name different counts, or roles that wait forever in the pairing below, each
  outside every repeated region (a count above the threads that arrive, a different number
  of syncs per warp, or a cycle between two barriers).

Pairing: one operation of each role in turn (lockstep); an instance of barrier b opens
with the count of its first operation, collects the arriving roles' threads and completes
at its count, releasing the roles that wait on it (`sync`, `red`); `arrive` does not wait.
An instance whose operations all name no thread count also completes when every role
outside it has ended (its threads exited). The warps of a role arrive independently, so an
instance that roles complete while a role outside it still uses the barrier could have
been completed by other warps: the pairing stops there undecided. A region between
`nb_rep` events is paired once. A barrier that several roles use may lie in such a region
only if every region around each use has a key (a key names a region of the role before
warp splitting whose condition is uniform over that role, so the roles split from it
repeat it alike), and every instance must be formed by operations inside the same nest of
regions (or all outside): then pairing one pass pairs every pass.

A role that arrives again on an open instance it already arrived on (an `arrive`, then
another operation on the same barrier): if the other roles cannot complete the instance
without it (their threads that may still arrive before they block on it, each role up to
its first `sync` on the barrier, do not reach the count), its arrival joins the instance,
whatever the timing. Otherwise it is held until the instance completes and then arrives
on the next one: the warp-ahead reading, an assumption (references/specs.md "P0-6"): no
role runs a whole instance ahead of the others on a named barrier (the kernel's other
synchronization keeps it from arriving twice on one instance). The lockstep order may
complete such an instance before the role's next operation, so the pairing counts every
`arrive` after which its role uses the barrier again while the others could complete the
instance without it: the arrivals the reading holds or may hold.

P0-6 is not decided (UNDECIDED) on an `nb_open` not marked certain or inside a repeated
region, on a bad count inside a repeated region, on a barrier several roles use inside a
region without a key, on an instance mixing operations of different region nests, on more
arrivals than the count, on an instance completed while a role outside it uses the barrier
later, on an instance an `arrive` leaves incomplete when every role has ended, and on a
count mismatch or a wait that never returns after an `arrive` ran, inside a repeated
region (it may run no pass; a wait also while another blocked role waits inside one), with
a role held by the warp-ahead reading, or with an instance whose operations partly name no
thread count and whose other roles all ended. A CTA with a stopped role trace (an
out-of-bounds metadata load, an `assume` that does not hold) is not paired (its later
events are unknown; Check.lean's `not decided` line covers it): only the single-event
checks above apply to the events that ran.

A witness KIR (`Kernel.witness`, KIR change 23; references/specs.md "P0-6", witness run) is one
execution of a P0-6 KIR's model whose role traces Eval.lean evaluates each on its own, a take
reading the store its test accepts whatever the order. Its only certain violations are the
certain `nb_open`s, outside every repeated region, that its roles reach in one schedule of the
run (`witnessReach`): every other finding of it is not decided.
-/
import KV.Spec.Common

namespace KV.NamedBarriers

/-- One named barrier operation of a role's P0-6 trace, with the keys of the repeated
regions around it (innermost first; "" a region without a key); `all`: it names no thread
count (`count` is the CTA's threads). -/
structure Op where
  id : Int
  count : Int
  sync : Bool
  all : Bool
  loc : Loc
  nest : List String
  deriving Inhabited

/-- An open instance of a named barrier in the pairing: its roles so far, the roles that
wait for it, where it opened, in which nest of regions, and whether every (`all`) or some
(`anyAll`) operation in it names no thread count. -/
structure Inst where
  id : Int
  count : Int
  arrived : Int
  roles : Array Nat
  waiting : Array Nat
  loc : Loc
  nest : List String
  all : Bool
  anyAll : Bool

/-- Findings of one CTA (or a run): certain violations, and the findings that leave P0-6
undecided; and the arrivals the warp-ahead reading holds or may hold in the pairing of the CTAs
whose traces are complete (`pair`; the summary line). -/
structure Out where
  certain : Array Issue := #[]
  undecided : Array Issue := #[]
  held : Nat := 0

def Out.ok (o : Out) : Bool := o.certain.isEmpty && o.undecided.isEmpty

def Out.add (o : Out) (cert : Bool) (i : Issue) : Out :=
  if cert then { o with certain := o.certain.push i } else { o with undecided := o.undecided.push i }

def Out.append (a b : Out) : Out :=
  { certain := a.certain ++ b.certain, undecided := a.undecided ++ b.undecided, held := a.held + b.held }

def items (t : RoleTrace) : Array Op := Id.run do
  let mut out : Array Op := #[]
  let mut nest : List String := []
  for e in t.events do
    match e.ev with
    | .namedBar id count sync all _ => out := out.push { id, count, sync, all, loc := e.loc, nest }
    | .nbRep b k => nest := if b then k :: nest else nest.drop 1
    | _ => pure ()
  return out

def undecidedMsg (m : String) : String := s!"not decided on this input: {m}"

/-- The threads of kernel role `r`: 32 per warp. -/
def roleThreads (h : Host) (r : Nat) : Int := 32 * (((h.kernel.roles[r]?).map (·.warps)).getD 0 : Nat)

/-- The barriers several roles use inside a repeated region without a key (`ops`: the `items`
of each role of CTA `c`): (role, barrier, loc, other role), once per (role, barrier). -/
def sharedRepeated (c : CtaTrace) (ops : Array (Array Op)) : Array (Nat × Int × Loc × Nat) := Id.run do
  let ops := (c.roles.map (·.role)).zip ops
  let mut out : Array (Nat × Int × Loc × Nat) := #[]
  for (r, os) in ops do
    for o in os do
      if o.nest.any (· == "") && !(out.any fun (r', i, _, _) => r' == r && i == o.id) then
        if let some (s, _) := ops.find? fun (s, os') => s != r && os'.any (·.id == o.id) then
          out := out.push (r, o.id, o.loc, s)
  return out

/-- The threads role `j` may still add to an open instance of barrier `id` before it
blocks on it (module doc): 0 if it waits on the instance, else its threads for each of its
remaining operations on the barrier up to and including the first `sync`. -/
def potential (h : Host) (roleOf : Array Nat) (ops : Array (Array Op)) (pos : Array Nat)
    (inst : Inst) (j : Nat) : Int := Id.run do
  if inst.waiting.contains j then return 0
  let mut n : Int := 0
  for o in (ops[j]!).extract pos[j]! (ops[j]!).size do
    if o.id == inst.id then
      n := n + 1
      if o.sync then break
  return n * roleThreads h roleOf[j]!

/-- Role `j` has an operation on barrier `id` at or after its position. -/
def usesLater (ops : Array (Array Op)) (pos : Array Nat) (j : Nat) (id : Int) : Bool :=
  ((ops[j]!).extract pos[j]! (ops[j]!).size).any (·.id == id)

/-- The roles other than `k` of `n` could complete `inst` without it: its arrivals and the
threads they may still add before they block on it (`pot`: `potential`, `Uses.potential`) reach
its count. -/
def othersCompleteWith (pot : Array Nat → Inst → Nat → Int) (n : Nat) (pos : Array Nat) (inst : Inst)
    (k : Nat) : Bool :=
  inst.arrived + ((List.range n).filter (· != k)).foldl (fun a j => a + pot pos inst j) 0 ≥ inst.count

/-- First index of the ascending `xs` whose entry is at least `p` (`xs.size` if none). -/
def firstAtLeast (xs : Array Nat) (p : Nat) : Nat := Id.run do
  let mut lo := 0
  let mut hi := xs.size
  for _ in [0:xs.size + 1] do
    if lo ≥ hi then break
    let mid := (lo + hi) / 2
    if xs[mid]! ≥ p then hi := mid else lo := mid + 1
  return lo

/-- Each role's operations on each barrier it uses (`ops`: the `items` of each role), for the
pairing's questions about a role's remaining operations without scanning them (`pair`;
`usesLater` and `potential` scan them, `pairRef`). Per role: the barriers it uses (`ids`), and
per barrier the positions of its operations on it in ascending order (`at_`) and, per such
operation, the index in that list of the first `sync` one at or after it, the list's size if none
(`sync`). -/
structure Uses where
  ids : Array (Array Int)
  at_ : Array (Array (Array Nat))
  sync : Array (Array (Array Nat))

def Uses.of (ops : Array (Array Op)) : Uses := Id.run do
  let mut u : Uses := { ids := #[], at_ := #[], sync := #[] }
  for os in ops do
    let mut ids : Array Int := #[]
    let mut at_ : Array (Array Nat) := #[]
    for (o, p) in os.zipIdx do
      match ids.findIdx? (· == o.id) with
      | some b => at_ := at_.modify b (·.push p)
      | none =>
        ids := ids.push o.id
        at_ := at_.push #[p]
    let sync := at_.map fun ps => Id.run do
      let mut out := Array.replicate ps.size ps.size
      let mut nxt := ps.size
      for i' in [0:ps.size] do
        let i := ps.size - 1 - i'
        if (os[ps[i]!]!).sync then nxt := i
        out := out.set! i nxt
      return out
    u := { ids := u.ids.push ids, at_ := u.at_.push at_, sync := u.sync.push sync }
  return u

/-- `usesLater ops pos j id`: role `j`'s last operation on barrier `id` is at or after its
position. -/
def Uses.later (u : Uses) (pos : Array Nat) (j : Nat) (id : Int) : Bool :=
  match (u.ids[j]!).findIdx? (· == id) with
  | some b => ((u.at_[j]!)[b]!).back?.any (· ≥ pos[j]!)
  | none => false

/-- `potential h roleOf ops pos inst j`: role `j`'s operations on the instance's barrier from its
position up to and including the first `sync` one, in threads. -/
def Uses.potential (u : Uses) (h : Host) (roleOf : Array Nat) (pos : Array Nat) (inst : Inst)
    (j : Nat) : Int :=
  if inst.waiting.contains j then 0
  else match (u.ids[j]!).findIdx? (· == inst.id) with
    | none => 0
    | some b =>
      let ps := (u.at_[j]!)[b]!
      let i0 := firstAtLeast ps pos[j]!
      if i0 ≥ ps.size then 0
      else
        let s := ((u.sync[j]!)[b]!)[i0]!
        ((min (s + 1) ps.size - i0 : Nat) : Int) * roleThreads h roleOf[j]!

/-- The pairing (module doc) of the roles of CTA `c` (`ops`: the `items` of each): the finding
that stops it, if any, with whether it is certain, and how many arrivals the warp-ahead reading
holds or may hold. `later pos j id`: role `j` has an operation on barrier `id` at or after its
position (`usesLater`); `pot pos inst j`: the threads role `j` may still add to `inst`
(`potential`). -/
def pairWith (h : Host) (c : CtaTrace) (ops : Array (Array Op)) (later : Array Nat → Nat → Int → Bool)
    (pot : Array Nat → Inst → Nat → Int) : Option (Bool × Issue) × Nat := Id.run do
  let roleOf : Array Nat := c.roles.map (·.role)
  let n := ops.size
  let ctx (k : Nat) : String := h.roleCtx c.pid roleOf[k]!
  let name (k : Nat) : String := h.roleName roleOf[k]!
  -- role `j` has ended: neither blocked nor held, every operation paired
  let ended (blocked held : Array (Option Int)) (pos : Array Nat) (j : Nat) : Bool :=
    blocked[j]!.isNone && held[j]!.isNone && pos[j]! ≥ (ops[j]!).size
  let mut pos : Array Nat := Array.replicate n 0
  let mut blocked : Array (Option Int) := Array.replicate n none
  let mut held : Array (Option Int) := Array.replicate n none
  let mut waitLoc : Array Loc := Array.replicate n ""
  let mut waitNest : Array (List String) := Array.replicate n []
  let mut insts : Array Inst := #[]
  let mut nheld : Nat := 0
  let mut arrives := false  -- an `arrive` ran: the pairing so far may depend on timing
  let fuel := 2 * ops.foldl (fun a o => a + o.size) 1
  for _ in [0:fuel] do
    let mut progress := false
    for k in [0:n] do
      if blocked[k]!.isSome || held[k]!.isSome then continue
      let p := pos[k]!
      match ops[k]![p]? with
      | none => pure ()
      | some o =>
        let w := roleThreads h roleOf[k]!
        let arr := arrives || !o.sync
        let certain (nests : List (List String)) : Bool := !arr && nests.all (·.isEmpty)
        -- the open instance of the barrier, else a new one (no roles yet)
        let inst := (insts.find? (·.id == o.id)).getD
          { id := o.id, count := o.count, arrived := 0, roles := #[], waiting := #[], loc := o.loc, nest := o.nest,
            all := true, anyAll := false }
        if inst.nest != o.nest then
          return (some (false, { loc := o.loc, context := ctx k, msg := undecidedMsg s!"barrier {o.id}: role {name k} joins an instance opened at {inst.loc} from another nest of repeated regions ({o.nest} vs {inst.nest}): how the instances pair over the regions' passes is not known" }), nheld)
        if inst.count != o.count then
          let m := s!"barrier {o.id}: role {name k} arrives with count {o.count} on an instance that roles {inst.roles.toList.map name} opened with count {inst.count} at {inst.loc}: the counts differ between warps that meet"
          let cert := certain [o.nest, inst.nest]
          return (some (cert, { loc := o.loc, context := ctx k, msg := if cert then m else undecidedMsg m }), nheld)
        if inst.roles.contains k && othersCompleteWith pot n pos inst k then
          held := held.set! k (some o.id)  -- the warp-ahead reading (module doc)
          continue
        pos := pos.set! k (p + 1)
        progress := true
        arrives := arr
        let a := inst.arrived + w
        if a > o.count then
          let m := if inst.roles.isEmpty then s!"barrier {o.id}: role {name k} arrives with {w} threads on an instance of count {o.count}: which warps complete each instance depends on timing"
            else s!"barrier {o.id}: {a} threads arrive on an instance of count {o.count} (opened at {inst.loc}): which warps complete it depends on timing"
          return (some (false, { loc := o.loc, context := ctx k, msg := undecidedMsg m }), nheld)
        if a == o.count then
          let roles := inst.roles.push k
          if let some j := (List.range n).find? fun j => !roles.contains j && later pos j o.id then
            let m := if inst.roles.isEmpty then s!"barrier {o.id}: role {name k} completes an instance of count {o.count} alone, and role {name j} uses the barrier too: which warps complete each instance depends on timing"
              else s!"barrier {o.id}: roles {(roles.toList.map name).eraseDups} complete an instance of count {o.count} (opened at {inst.loc}), and role {name j} uses the barrier too: which warps complete each instance depends on timing"
            return (some (false, { loc := o.loc, context := ctx k, msg := undecidedMsg m }), nheld)
          for x in inst.waiting do
            blocked := blocked.set! x none
          held := held.map fun hb => if hb == some o.id then none else hb
          insts := insts.filter (·.id != o.id)
        else
          let inst := { inst with arrived := a, roles := inst.roles.push k,
                                  waiting := if o.sync then inst.waiting.push k else inst.waiting,
                                  all := inst.all && o.all, anyAll := inst.anyAll || o.all }
          insts := match insts.findIdx? (·.id == o.id) with
            | some t => insts.set! t inst
            | none => insts.push inst
          if o.sync then
            blocked := blocked.set! k (some o.id)
            waitLoc := waitLoc.set! k o.loc
            waitNest := waitNest.set! k o.nest
          else if later pos k o.id && othersCompleteWith pot n pos inst k then
            nheld := nheld + 1  -- the warp-ahead reading decides where its next operation lands
    if !progress then
      -- threads that exit release an instance whose operations all name no thread count
      match insts.find? fun i => i.all && (List.range n).all fun j => i.roles.contains j || ended blocked held pos j with
      | some i =>
        for x in i.waiting do
          blocked := blocked.set! x none
        insts := insts.filter (·.id != i.id)
      | none => break
  let anyHeld := held.any (·.isSome)
  if let some k := (List.range n).find? fun j => blocked[j]!.isNone && held[j]!.isNone && !ended blocked held pos j then
    return (some (false, { loc := "", context := ctx k, msg := undecidedMsg "the pairing did not finish" }), nheld)
  -- every blocked role waits outside the repeated regions, and no instance that names no
  -- thread count in some operations (threads that exit may release it) waits only for roles that ended
  let outside := (List.range n).all fun j => blocked[j]!.isNone || waitNest[j]!.isEmpty
  let exitMay := insts.any fun i => i.anyAll && (List.range n).all fun j => i.roles.contains j || ended blocked held pos j
  for k in [0:n] do
    if let some id := blocked[k]! then
      let inst := insts.find? (·.id == id)
      let got := (inst.map (·.arrived)).getD 0
      let cnt := (inst.map (·.count)).getD 0
      let who := (inst.map (·.roles.toList.map name)).getD []
      let m := s!"barrier {id}: role {name k} waits forever: {got} of the {cnt} threads arrive on its instance (roles {who}) and every other role has ended or waits too (a count above the threads that reach it, a different number of operations per warp, or a cycle between barriers)"
      let cert := !arrives && !anyHeld && outside && !exitMay
      return (some (cert, { loc := waitLoc[k]!, context := ctx k, msg := if cert then m else undecidedMsg m }), nheld)
  for k in [0:n] do
    if let some id := held[k]! then
      let o := ops[k]![pos[k]!]!
      return (some (false, { loc := o.loc, context := ctx k, msg := undecidedMsg s!"barrier {id}: role {name k} arrives again on an open instance that the others could complete, so under the warp-ahead reading it waits for the next one, which never opens" }), nheld)
  if let some inst := insts[0]? then
    return (some (false, { loc := inst.loc, context := ctx inst.roles[0]!,
                           msg := undecidedMsg s!"barrier {inst.id}: an instance of count {inst.count} ends the CTA with {inst.arrived} threads arrived (an arrive no operation completes)" }), nheld)
  return (none, nheld)

/-- `pairWith` with each role's operations per barrier indexed once (`Uses`). -/
def pair (h : Host) (c : CtaTrace) (ops : Array (Array Op)) : Option (Bool × Issue) × Nat :=
  let u := Uses.of ops
  pairWith h c ops u.later (u.potential h (c.roles.map (·.role)))

/-- `pairWith` with the scans `usesLater` and `potential`: the reference of `pair`
(SelfCheck.lean). -/
def pairRef (h : Host) (c : CtaTrace) (ops : Array (Array Op)) : Option (Bool × Issue) × Nat :=
  pairWith h c ops (usesLater ops) (potential h (c.roles.map (·.role)) ops)

/-! ## The witness run's schedule (KIR change 23) -/

/-- A step of a witness run's role trace that may hold the trace (`witnessReach`). -/
inductive WStep where
  /-- A take that read the stored value `v` of word `w` (none: it read none). -/
  | take (w : Word) (v : Option Int)
  /-- The trace's `j`-th operation (from 1) on barrier `b` (an index of `witnessReach`'s
  barriers); `sync`: it waits for its instance. -/
  | bar (b : Nat) (j : Nat) (sync : Bool)
  /-- The trace's `i`-th claim (from 0) of word `w`, which read `old` (none: no value). -/
  | claim (w : Word) (old : Option Int) (i : Nat)
  /-- An event the trace does not get past: an `nb_open` (a barrier P0-6 cannot count). -/
  | stop
  deriving Inhabited

/-- A named barrier of one CTA of a witness run: the count of its first operation, whether every
operation names that count outside every repeated region, the role traces that use it and the
sum of their threads. -/
structure WBar where
  count : Int
  regular : Bool
  users : Array Nat
  threads : Int
  deriving Inhabited

/-- The barrier's instances are made of one operation of each trace that uses it, in the order
of each trace's operations, when its operations are regular and those traces' threads make up
its count. -/
def WBar.exact (b : WBar) : Bool := b.regular && b.threads == b.count

/-- The role traces of a witness run, in CTA and trace order (`witnessReach`'s traces): the steps
of each with their positions, its CTA's index and cluster, and its size; the barriers they use,
the stores (trace, position) of each word and value (an unsigned integer of the word's width),
the words some trace stores to, and per claimed word its claims that read a value (old value,
trace, position). -/
structure WSteps where
  steps : Array (Array (Nat × WStep)) := #[]
  cta : Array Nat := #[]
  cluster : Array (Nat × Nat × Nat) := #[]
  size : Array Nat := #[]
  bars : Array WBar := #[]
  stores : Std.HashMap (Word × Int) (Array (Nat × Nat)) := {}
  stored : Std.HashSet Word := {}
  claims : Std.HashMap Word (Array (Int × Nat × Nat)) := {}

def witnessSteps (r : Run) : WSteps := Id.run do
  let mut bars : Array WBar := #[]
  let mut barKey : Std.HashMap (Nat × Int) Nat := {}
  let mut steps : Array (Array (Nat × WStep)) := #[]
  let mut ctaOf : Array Nat := #[]
  let mut clusterOf : Array (Nat × Nat × Nat) := #[]
  let mut sizes : Array Nat := #[]
  let mut stores : Std.HashMap (Word × Int) (Array (Nat × Nat)) := {}
  let mut stored : Std.HashSet Word := {}
  let mut claims : Std.HashMap Word (Array (Int × Nat × Nat)) := {}
  for (c, ci) in r.ctas.zipIdx do
    for t in c.roles do
      let g := steps.size
      ctaOf := ctaOf.push ci
      clusterOf := clusterOf.push (r.host.clusterOf c.pid)
      sizes := sizes.push t.events.size
      let mut depth : Nat := 0
      let mut ops : Std.HashMap Nat Nat := {}
      let mut nclaims : Std.HashMap Word Nat := {}
      let mut out : Array (Nat × WStep) := #[]
      for (e, p) in t.events.zipIdx do
        match e.ev with
        | .nbRep b _ => depth := if b then depth + 1 else depth - 1
        | .nbOpen .. => out := out.push (p, .stop)
        | .namedBar id count sync _ threads =>
          let b := barKey.getD (ci, id) bars.size
          if b == bars.size then
            bars := bars.push { count, regular := true, users := #[], threads := 0 }
            barKey := barKey.insert (ci, id) b
          let x := bars[b]!
          let fresh := !x.users.contains g
          bars := bars.set! b { x with regular := x.regular && x.count == count && depth == 0,
                                       users := if fresh then x.users.push g else x.users,
                                       threads := if fresh then x.threads + threads else x.threads }
          let j := ops.getD b 0 + 1
          ops := ops.insert b j
          out := out.push (p, .bar b j sync)
        | .gsig w v =>
          let u := ((BitVec.ofInt (r.host.syncWidth w.t) v).toNat : Int)
          stores := stores.insert (w, u) ((stores.getD (w, u) #[]).push (g, p))
          stored := stored.insert w
        | .gtake w v => out := out.push (p, .take w v)
        | .gclaim w _ old =>
          let i := nclaims.getD w 0
          nclaims := nclaims.insert w (i + 1)
          if let some o := old then claims := claims.insert w ((claims.getD w #[]).push (o, g, p))
          out := out.push (p, .claim w old i)
        | _ => pure ()
      steps := steps.push out
  return { steps, cta := ctaOf, cluster := clusterOf, size := sizes, bars, stores, stored, claims }

/-- KIR change 23: how far each role trace of a witness run gets in one schedule of the run
(references/specs.md "P0-6", witness run), every trace running as far as its steps let it:
* a take that read value `v` of its word returns once a store of `v` to the word has run (by a
  trace of its cluster, or of any CTA when the input's capacity holds every CTA of the launch at
  once, and every cluster of a cluster launch: P0-7's co-residency); one that read the word's
  start value 0, only where no trace stores to the word; one that read no value, never;
* a claim runs once every claim of its word that read a smaller value has run, the trace's
  second and later claims of a word only when the capacity holds every CTA (the turns of the
  representative schedule need the claiming CTAs resident at once); one that read no value
  never runs;
* a trace's `j`-th operation on a barrier whose instances are made of one operation of each
  trace that uses it (`WBar.exact`) runs once every such trace has run its `(j-1)`-th one, and
  a `sync` returns once every such trace has run its `j`-th one (instance `j` is complete); a
  `sync` on any other barrier never returns, an `arrive` on it runs;
* an `nb_open` holds its trace.
In such a schedule each step happens as it does in the traces (a claim reads the value it read,
a take the store it read, an instance is made of the operations that the traces' order puts in
it), so the events before the positions reached run in one execution of the model the witness
KIR fixes. Per CTA (index of `r.ctas`) and role trace (index of its `roles`): the position of the
first step the trace does not get past (its size if none). -/
def witnessReach (r : Run) : Array (Array Nat) := Id.run do
  let h := r.host
  let W := witnessSteps r
  let (steps, bars, stores, stored, claims, sizes) := (W.steps, W.bars, W.stores, W.stored, W.claims, W.size)
  let n := steps.size
  -- every CTA of the launch (and every cluster) resident at once (P0-7's capacity, Global.lean)
  let ctas := r.ctas.size
  let coResident : Bool := match h.input.capacity with
    | some (cap, ccap) => ctas ≤ cap && (h.csize ≤ 1 || ccap.any (ctas / h.csize ≤ ·))
    | none => false
  let clusterOf (g : Nat) : Nat × Nat × Nat := W.cluster.getD g (0, 0, 0)
  -- the rank of each claim among its word's claims that read a value, by the value read
  let mut rank : Std.HashMap (Nat × Nat) Nat := {}
  for (_, xs) in claims.toList do
    for ((_, g, p), k) in (xs.qsort (·.1 < ·.1)).zipIdx do
      rank := rank.insert (g, p) k
  let mut next : Array Nat := Array.replicate n 0
  let mut issued : Std.HashMap (Nat × Nat) Nat := {}
  let mut claimed : Std.HashMap Word Nat := {}
  let total := steps.foldl (· + ·.size) 0
  for _ in [0:2 * total + 1] do
    let mut moved := false
    for g in [0:n] do
      let mut go := true
      while go do
        match steps[g]![next[g]!]? with
        | none => go := false
        | some (p, st) =>
          let reached (g' p' : Nat) : Bool :=
            p' < ((steps[g']![next[g']!]?.map (·.1)).getD sizes[g']!)
          let mut ok := false
          match st with
          | .stop | .take _ none | .claim _ none _ => ok := false
          | .take w (some v) =>
            ok := if v == 0 then !stored.contains w
              else (stores.getD (w, v) #[]).any fun (g', p') =>
                reached g' p' && (coResident || clusterOf g' == clusterOf g)
          | .claim w (some _) i =>
            ok := (i == 0 || coResident) && claimed.getD w 0 ≥ rank.getD (g, p) 0
            if ok then claimed := claimed.insert w (claimed.getD w 0 + 1)
          | .bar b j sync =>
            let x := bars[b]!
            if !x.exact then ok := !sync
            else
              if issued.getD (b, g) 0 < j && x.users.all (fun u => issued.getD (b, u) 0 + 1 ≥ j) then
                issued := issued.insert (b, g) j
                moved := true
              ok := issued.getD (b, g) 0 ≥ j && (!sync || x.users.all fun u => issued.getD (b, u) 0 ≥ j)
          if ok then
            next := next.modify g (· + 1)
            moved := true
          else go := false
    if !moved then break
  let mut out : Array (Array Nat) := r.ctas.map fun _ => #[]
  for g in [0:n] do
    out := out.modify (W.cta.getD g 0) (·.push ((steps[g]![next[g]!]?.map (·.1)).getD sizes[g]!))
  return out

/-- P0-6 findings of one CTA. A finding inside a repeated region (`nb_rep`; it may run no
pass) is not certain. In a CTA with a role trace cut short (an out-of-bounds
metadata load, an `assume` that does not hold; `CtaTrace.complete` false) only the checks
of single events that ran (certain whatever comes later): the repeated regions and the
pairing need every role's whole trace, so they are not evaluated there (Check.lean's
`not decided` line covers the CTA), as the ledger specs skip such clusters
(`Run.clusters`). A complete CTA is paired, its held arrivals counted (`Out.held`), even when
a finding before the pairing decides it. `reach` (a witness run, KIR change 23): per role trace
the position `witnessReach` gives; then a certain `nb_open` outside every repeated region is
certain only at or before it, and every other finding is not decided (a count, the pairing:
they rest on role traces whose takes may read stores that no execution orders before them). -/
def ctaOut (h : Host) (c : CtaTrace) (reach : Option (Array Nat) := none) (ref : Bool := false) : Out := Id.run do
  let mut out : Out := {}
  let threads : Int := c.roles.foldl (fun a t => a + roleThreads h t.role) 0
  for (t, ti) in c.roles.zipIdx do
    let ctx := h.roleCtx c.pid t.role
    let mut seen : Array (Loc × String) := #[]  -- each nb_open once per role (loops repeat it)
    let mut depth : Nat := 0  -- the repeated regions around the event
    for (e, p) in t.events.zipIdx do
      match e.ev with
      | .nbRep b _ => depth := if b then depth + 1 else depth - 1
      | .nbOpen cert why =>
        unless seen.contains (e.loc, why) do
          seen := seen.push (e.loc, why)
          let ran := match reach with
            | some rs => p ≤ rs.getD ti 0
            | none => true
          let cert := cert && depth == 0 && ran
          let why := if ran || cert then why
            else s!"{why} (not reached in a schedule of the witness run's takes, claims and named barriers)"
          out := out.add cert { loc := e.loc, context := ctx, msg := if cert then why else undecidedMsg why }
      | .namedBar id count _ _ _ =>
        -- frontend/kir.py rejects a count that is not a positive multiple of 32 (the barrier
        -- pass makes such a site an `nb_open`), so on a valid KIR only the second check fires;
        -- the decision keeps both
        let bad := if count ≤ 0 || count % 32 != 0 then
            some s!"barrier {id}: count {count} is not a positive multiple of 32: no set of warps meets it"
          else if count > threads then
            some s!"barrier {id}: count {count} exceeds the CTA's {threads} threads: no instance completes"
          else none
        if let some m := bad then
          let cert := depth == 0 && reach.isNone
          out := out.add cert { loc := e.loc, context := ctx, msg := if cert then m else undecidedMsg m }
      | _ => pure ()
  if !c.complete then return out
  let ops := c.roles.map items
  let (found, held) := if ref then pairRef h c ops else pair h c ops
  out := { out with held }
  if !out.ok then return out
  for (r, id, loc, s) in sharedRepeated c ops do
    out := out.add false { loc, context := h.roleCtx c.pid r,
                           msg := undecidedMsg s!"barrier {id}: role {h.roleName r} uses it in a region repeated a number of times the model does not fix, and role {h.roleName s} uses it too: how many instances each takes part in is not known" }
  if !out.ok then return out
  match found with
  | some (cert, i) =>
    if cert && reach.isSome then return out.add false { i with msg := undecidedMsg s!"{i.msg} (in a witness run)" }
    return out.add cert i
  | none => return out

/-- P0-6 findings of a run (of a witness run: `ctaOut` with `witnessReach`), the CTAs in
parallel tasks (`parMap`); `ref`: with `pairRef` (SelfCheck.lean). -/
def analyze (r : Run) (ref : Bool := false) : Out :=
  if r.host.kernel.witness then
    let reach := witnessReach r
    (parMap (fun (c, ci) => ctaOut r.host c (some (reach.getD ci #[])) ref) r.ctas.zipIdx).foldl Out.append {}
  else (parMap (fun c => ctaOut r.host c none ref) r.ctas).foldl Out.append {}

/-- P0-6 on one run. -/
def Holds (r : Run) : Prop := (analyze r).ok = true

instance (r : Run) : Decidable (Holds r) := by unfold Holds; infer_instance

/-- Operations, open and repeated-region events of a run (the summary line). -/
def counts (r : Run) : Nat × Nat × Nat :=
  r.forEvents (0, 0, 0) fun (a, b, c) _ _ e => match e.ev with
    | .namedBar .. => (a + 1, b, c)
    | .nbOpen .. => (a, b + 1, c)
    | .nbRep true _ => (a, b, c + 1)
    | _ => (a, b, c)

end KV.NamedBarriers
