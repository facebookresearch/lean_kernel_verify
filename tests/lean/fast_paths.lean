/-
Copyright (c) Meta Platforms, Inc. and affiliates.

This source code is licensed under the MIT license found in the
LICENSE file in the root directory of this source tree.
-/

/-
The evaluator's loops that replace a zip or a lane-state loop give what they replace
(tests/lean/run_all.sh, step 6): `mapBin` / `mapBinRef` (every operation, every KIR width, edge
values, shift amounts around the width), `cmpLanes` / the zipped comparison, `bcastData` /
`bcastDataRef`, `maskedVals` / the zipped filter. Lean stops with an error at the first `#guard` that fails.
The P1 closures `TmemReuse.closuresScc` against the reference `closuresWith` on synthetic waits.
The affine form of offsets (`Aff`: its lanes, bounds, `expand` and `bcast`) against the lanes
one by one and `bcastData`, and boxes of lanes (`Box`, `Aff.restrict`, `monoRange`) against
every lane.
The scalar arrivals of the barrier ledgers (`ArrIx`) against `RoleSlot.arrivals`' bisections and
`creditArrivals`, and `saturate`'s closures with them against those without.
The landers' attribution with hash maps (`SlotLedger.attributeWith`) against `attributeWithRef`.
Every role's closures at once (`surelyBeforeAllRoles`) against each role's `surelyBeforeAll`.
Also P0-3's interval helpers for the report (lean/KV/Spec/Coverage.lean), which no theorem covers,
against the sets of integers they stand for: union, cover counts of two or more, intersection,
difference, membership, runs and the rows of a layout (`IvLayout.rows`, also over its cap).
-/
import KV

open KV

namespace KV.FastPaths

/-- A deterministic pseudo-random stream (a 64-bit LCG). -/
def next (s : Nat) : Nat := (s * 6364136223846793005 + 1442695040888963407) % 2 ^ 64

/-- `n` values of width `w`: edge values, small numbers (shift amounts around `w`) and
pseudo-random ones. -/
def values (w n seed : Nat) : Array (BitVec w) := Id.run do
  let edge : List Nat := [0, 1, 2, 3, 2 ^ w - 1, 2 ^ w - 2, 2 ^ (w - 1), 2 ^ (w - 1) - 1, 2 ^ (w - 1) + 1,
    w - 1, w, w + 1, 2 ^ w / 3]
  let mut out : Array (BitVec w) := edge.toArray.map (BitVec.ofNat w ·)
  let mut s := seed + 1
  while out.size < n do
    s := next s
    out := out.push (BitVec.ofNat w (if s % 3 == 0 then s / 2 ^ 40 % (w + 3) else s / 7))
  return out

def allOps : List BinOp :=
  [.add, .sub, .mul, .sdiv, .udiv, .srem, .urem, .shl, .ashr, .lshr, .and, .or, .xor, .smin, .smax, .umin, .umax]

/-- `mapBin` and `mapBinRef` agree on `xs` against a rotation of `xs` (every pair of edge
values meets once over the rotations). -/
def binAgrees (w : Nat) (o : BinOp) (addr : Bool) (seed : Nat) : Bool :=
  let xs := values w 64 seed
  (List.range 13).all fun r =>
    let ys := (xs.extract r xs.size) ++ xs.extract 0 r
    mapBin o addr xs ys == mapBinRef o addr xs ys

#guard allOps.all fun o => [1, 8, 16, 32, 64].all fun w => [true, false].all fun addr =>
  (List.range 3).all fun seed => binAgrees w o addr seed

-- operands of different sizes take `mapBinRef`
#guard mapBin .add true (values 32 5 0) (values 32 4 1) == mapBinRef .add true (values 32 5 0) (values 32 4 1)

def allCmps : List CmpOp := [.eq, .ne, .slt, .sle, .sgt, .sge, .ult, .ule, .ugt, .uge]

/-- `cmpLanes` and the zipped map agree on `xs` against its rotations. -/
def cmpAgrees (w : Nat) (o : CmpOp) (seed : Nat) : Bool :=
  let xs := values w 64 seed
  (List.range 13).all fun r =>
    let ys := (xs.extract r xs.size) ++ xs.extract 0 r
    cmpLanes o xs ys == Array.zipWith (fun p q => ofBool (cmpBV o p q)) xs ys

#guard allCmps.all fun o => [1, 8, 16, 32, 64].all fun w => (List.range 3).all fun seed => cmpAgrees w o seed

/-- `bcastData` and `bcastDataRef` agree for `shape` along `axis`. -/
def bcastAgrees (shape : List Nat) (axis : Nat) : Bool :=
  let src := shape.set axis 1
  let xs : Array Nat := Array.range (numel src)
  bcastData xs axis shape == bcastDataRef xs axis shape

#guard bcastAgrees [3, 5, 4] 1 && bcastAgrees [6, 7] 0 && bcastAgrees [5, 3] 1 && bcastAgrees [2, 3, 4, 5] 2 &&
  bcastAgrees [1, 1] 0 && bcastAgrees [4] 0 && bcastAgrees [32, 2048] 0 && bcastAgrees [32, 2048] 1

/-- `maskedVals` and the zipped filter agree. -/
def maskAgrees (n seed : Nat) : Bool :=
  let vals : Array Int := (values 64 n seed).map (·.toInt)
  let bits : Array (BitVec 1) := (values 64 n (seed + 7)).map fun b => BitVec.ofNat 1 (b.toNat % 2)
  maskedVals vals bits == (vals.zip bits).filterMap fun (v, k) => if k = 1 then some v else none

#guard (List.range 5).all fun seed => maskAgrees (20 + 37 * seed) seed

/-! ## The barrier ledger's fast paths

`mayBeforeReturn` (the cuts of every wait's return, by one `ReturnPrep` and a warm-started
chain per role, with the scan of a lander's slot) against `mayBeforeReturnRef` (one
`returnCuts` fixpoint per wait, scanning every wait of a group), on synthetic slot ledgers:
random arrivals, waits, expectations and landing runs, which reach the cases of the scan that
the kernels of the fixtures do not (a wait that the bytes of its own return's cuts leave short,
a cut inside a landing run). `keep` holds, so a slot with one arriving role is compared too. -/

/-- `n` pseudo-random naturals below `m`. -/
def nats (n m seed : Nat) : Array Nat := Id.run do
  let mut out := #[]
  let mut s := next (seed + 1)
  for _ in [0:n] do
    out := out.push (if m == 0 then 0 else s % m)
    s := next s
  return out

/-- A wait of phase `phase` at position `pos`. -/
def wr (pos : Nat) (phase : Int) : WaitRec :=
  { (default : WaitRec) with pos := pos, phase := phase, minPhase := phase, assumedPhase := phase, parity := (phase - 1) % 2, lockPhase := phase }

/-- Two synthetic slot ledgers of `nr` roles and the waits on them, from `seed`: on the first
slot each role either lands (runs of up to three landings at consecutive positions, before and
after the middle of its trace: a lander, which neither arrives nor waits there) or arrives,
expects bytes and waits of growing phase; on the second slot the landers wait in the middle of
their trace and the other roles arrive right after each of their waits, so that a landing role's
cut is the one its own wait on the second slot gives (the release of a waiter), and the bytes
of its later runs lie behind the return of the waits that need them. -/
def slotsOf (nr size count seed : Nat) : Array SlotLedger × Array (Array (Nat × Nat × Int)) := Id.run do
  let mid := size / 2
  let mut roles : Array RoleSlot := #[]
  let mut rel : Array RoleSlot := #[]
  let mut waits : Array (Array (Nat × Nat × Int)) := Array.replicate nr #[]
  let mut arrivals : Int := 0
  let mut relArrivals : Int := 0
  for r in [0:nr] do
    let pick := nats 8 size (seed + 13 * r)
    let lander := pick[0]! % 3 == 0
    let mut as : Array (Nat × Int) := #[]
    let mut ws : Array WaitRec := #[]
    let mut tx : Array TxRec := #[]
    let mut relAs : Array (Nat × Int) := #[]
    let mut relWs : Array WaitRec := #[]
    let mut n : Int := 0
    let mut rn : Int := 0
    let mut phase : Int := 1
    for p in [0:size] do
      let k := pick[p % 8]! % 5
      if lander then
        -- a run of 1 to 3 landings of equal bytes at consecutive positions, none over the middle
        if k < 2 && p + 3 < size && (p + 3 ≤ mid || mid < p) then
          tx := tx.push { load := true, bytes := 16 * (1 + (k : Int)), loc := "f:1", arrivedBefore := 0, pos := p, count := 1 + k % 3 }
      else if k < 2 then
        as := as.push (p, n + 1)
        n := n + 1
      else if k == 2 then
        tx := tx.push { load := false, bytes := 32 * (1 + ((p % 3 : Nat) : Int)), loc := "f:2", arrivedBefore := n, pos := p }
      else if k == 3 && !ws.any (·.pos + 1 == p) && p + 1 < size then
        ws := ws.push (wr p phase)
        waits := waits.modify r (·.push (p, 0, phase))
        phase := phase + 1
        -- the release of the landers, right after the wait
        relAs := relAs.push (p + 1, rn + 1)
        rn := rn + 1
    if lander then
      -- the lander's wait for that release, between its runs
      relWs := relWs.push (wr mid 1)
      waits := waits.modify r (·.push (mid, 1, 1))
    arrivals := arrivals + n
    relArrivals := relArrivals + rn
    roles := roles.push { role := r, waits := ws, arrivals := as, tx := tx, firstCommit := none }
    rel := rel.push { role := r, waits := relWs, arrivals := relAs, tx := #[], firstCommit := none }
  let mk (rs : Array RoleSlot) (cnt arr : Int) : SlotLedger := Id.run do
    let expectBytes := rs.foldl (init := (0 : Int)) fun a x => a + (x.tx.filter (!·.load)).foldl (fun b y => b + y.bytes) 0
    let tmaBytes := rs.foldl (init := (0 : Int)) fun a x => a + (x.tx.filter (·.load)).foldl (fun b y => b + y.bytes * (y.count : Int)) 0
    return { (default : SlotLedger) with count := cnt, used := true, arrivals := arr, roles := rs, expectBytes := expectBytes, tmaBytes := tmaBytes }
  return (#[mk roles (count : Int) arrivals, mk rel 1 relArrivals], waits)

/-- The fast cuts and the reference's agree on the synthetic ledger of `seed`. -/
def cutsAgree (nr size count seed : Nat) : Bool :=
  let (Ls, waits) := slotsOf nr size count seed
  let sizes : Array Nat := Array.replicate nr size
  let keep : SlotLedger → Bool := fun _ => true
  -- the cuts from above and from below, and with the arrivals of the slots with several
  -- arriving roles given (`known`, where only the slots `keep` names are computed)
  let known : Option (Nat → Nat → Array Int) := some fun r p => #[(r : Int), (p : Int)]
  [(false, none), (true, none), (false, known), (true, known)].all fun (below, known) =>
    mayBeforeReturn Ls waits sizes true keep false below known
      == mayBeforeReturnRef Ls waits sizes true keep below known

#guard (List.range 40).all fun seed => cutsAgree 3 10 2 seed
#guard (List.range 40).all fun seed => cutsAgree 4 12 1 (seed + 100)
#guard (List.range 20).all fun seed => cutsAgree 2 14 3 (seed + 200)
-- counts the arrivals of every role are needed for: the waits whose phase the bytes of their
-- own return's cuts leave short, which the scan of a lander's slot reads off `short`
#guard (List.range 40).all fun seed => cutsAgree 3 10 6 (seed + 300)
#guard (List.range 40).all fun seed => cutsAgree 4 12 8 (seed + 400)
#guard (List.range 40).all fun seed => cutsAgree 2 16 4 (seed + 500)

/-- `slotsOf`'s ledgers with arrive events that bring 1 to 3 arrivals each (the running totals
recomputed), so that a multi-warp role's partial credit (`creditArrivals`' `every`) takes both
branches. -/
def slotsVaried (nr size count seed : Nat) : Array SlotLedger × Array (Array (Nat × Nat × Int)) :=
  let (Ls, waits) := slotsOf nr size count seed
  let vary (rs : RoleSlot) : RoleSlot := Id.run do
    let mut as : Array (Nat × Int) := #[]
    let mut n : Int := 0
    for (p, _) in rs.arrivals do
      n := n + 1 + ((p % 3 : Nat) : Int)
      as := as.push (p, n)
    return { rs with arrivals := as }
  (Ls.map fun l =>
    let roles := l.roles.map vary
    { l with roles, arrivals := roles.foldl (fun a rs => a + rs.total) 0 }, waits)

/-- `ArrIx` gives `RoleSlot.arrivedBefore`, `SlotLedger.arrivedBefore` and `creditArrivals`' answers
on the ledgers of `seed`, for every entry, cut, need, warp count and share; and `saturate`,
`surelyBeforeAll` with it give what they give with `RoleSlot.arrivals`, sound and lockstep, with
and without warps. -/
def arrIxAgrees (seed : Nat) : Bool :=
  let (Ls, waits) := slotsVaried 3 10 2 seed
  let x := ArrIx.of Ls
  let entries := (List.range Ls.size).all fun s =>
    let l := Ls[s]!
    (List.range l.roles.size).all fun j =>
      let rs := l.roles[j]!
      let e := x.slotBase[s]! + j
      x.role[e]! == rs.role &&
        ((List.range 14).all fun cut => x.before e cut == rs.arrivedBefore cut) &&
        ((List.range 24).all fun m => [1, 2, 3, 4].all fun w => [true, false].all fun ls =>
          x.credit e w (warpShare w ls) ((m : Int) - 2) == creditArrivals rs.arrivals w (warpShare w ls) ((m : Int) - 2))
  let slots := (List.range Ls.size).all fun s => (List.range 12).all fun c =>
    let cuts := nats 3 14 (seed + 31 * c)
    x.slotBefore s cuts == Ls[s]!.arrivedBefore cuts
  let n := waits.size
  let closures := [(#[] : Array Nat), #[1, 2, 4]].all fun warps => [false, true].all fun ls => (List.range n).all fun r =>
    let ps := ((waits[r]!.map fun (w : Nat × Nat × Int) => w.1) ++ #[3, 9]).qsort (· < ·)
    surelyBeforeAll Ls waits ls r ps (warps := warps) (ai := some x) == surelyBeforeAll Ls waits ls r ps (warps := warps)
  entries && slots && closures

#guard (List.range 40).all fun seed => arrIxAgrees (seed + 600)

/-- `SlotLedger.attributeWith` (hash maps, merge sort) gives `attributeWithRef`'s attribution on
the ledgers of `seed` with lockstep contents of several share vectors, the landings' floors
varied, and on slots of many phases. -/
def attributeAgrees (seed : Nat) : Bool :=
  let (Ls, _) := slotsVaried 3 12 2 seed
  let same (a b : SlotLedger) : Bool :=
    a.txPhases.map (fun p => (p.phase, p.expect, p.landed, p.loc)) == b.txPhases.map (fun p => (p.phase, p.expect, p.landed, p.loc)) &&
    a.uncovered.map (fun u => (u.role, u.phase, u.bytes, u.loc)) == b.uncovered.map (fun u => (u.role, u.phase, u.bytes, u.loc)) &&
    a.unattributed == b.unattributed
  Ls.all fun l0 => (List.range 4).all fun f =>
    let roles := l0.roles.map fun rs =>
      { rs with waits := rs.waits.map (fun w => { w with phase := w.phase + 40 }),
                tx := rs.tx.mapIdx (fun i x => { x with floor := ((i * (f + 1)) % 7 : Nat) }) }
    let c : Contents := { shares := l0.roles.map (fun _ => ((1 + f : Nat) : Int)), feasible := l0.roles.map (fun _ => #[1, 2]), init := none }
    let l : SlotLedger := { l0 with roles, arrivals := l0.arrivals * 30, count := max 1 (l0.count / 2), contents := some c }
    -- (share vectors of one entry per role, as `attribute` passes them with lockstep contents)
    [c.shares, l.roles.map (fun _ => (1 : Int)), l.roles.map (fun rs => (((rs.role + f) % 3 : Nat) : Int))].all fun sh =>
      same (l.attributeWith sh) (l.attributeWithRef sh) &&
      same ({ l with contents := none }.attributeWith #[]) ({ l with contents := none }.attributeWithRef #[])

#guard (List.range 60).all fun seed => attributeAgrees (seed + 900)

/-- `surelyBeforeAllRoles` (every role at once, from the components of the waits' credits) gives
each role's `surelyBeforeAll` on the ledgers of `seed`, at every wait and some positions between,
sound and lockstep, with and without warps, `may` and landings. -/
def rolesAgree (seed : Nat) : Bool :=
  let (Ls, waits) := slotsVaried 3 10 2 seed
  let x := ArrIx.of Ls
  let n := waits.size
  let ps : Array (Array Nat) := (Array.range n).map fun r =>
    (((waits[r]!.map fun (w : Nat × Nat × Int) => w.1) ++ #[0, 3, 9, 11]).qsort (· < ·)).toList.eraseDups.toArray
  let may : Array (Array (Array Int)) := waits.mapIdx fun r ws => ws.mapIdx fun i _ =>
    if (r + i) % 3 == 0 then #[] else (Ls[0]!.roles.map fun _ => ((r + 2 * i) % 4 : Nat))
  let lands : Array (Array (Array (Int × Nat))) := Ls.mapIdx fun s l => l.roles.mapIdx fun j _ =>
    if (s + j) % 2 == 0 then #[] else #[(1, 2 + j), (2, 5 + j)]
  [(#[] : Array Nat), #[1, 2, 4]].all fun warps => [false, true].all fun ls =>
    [(#[] : Array (Array (Array Int))), may].all fun mw => [(#[] : Array (Array (Array (Int × Nat)))), lands].all fun ld =>
      let all := surelyBeforeAllRoles Ls waits ls ps x mw warps ld
      (List.range n).all fun r => all[r]! == surelyBeforeAll Ls waits ls r ps[r]! mw warps ld

#guard (List.range 40).all fun seed => rolesAgree (seed + 700)
#guard (List.range 20).all fun seed =>
  let (Ls, waits) := slotsVaried 4 14 3 (seed + 800)
  let ps := waits.map fun ws => ws.map fun (w : Nat × Nat × Int) => w.1
  let all := surelyBeforeAllRoles Ls waits false ps (ArrIx.of Ls)
  (List.range waits.size).all fun r => all[r]! == surelyBeforeAll Ls waits false r ps[r]!


/-- `TxIndex.landed` of a landing run gives, at every position, the bytes of the landings of
the run before it: the same as the index of the expanded records (`TxRec.units`, one landing
each), whose runs are of one landing. -/
def landedAgrees (seed : Nat) : Bool :=
  let L := (slotsOf 3 10 2 seed).1[0]!
  let ix := L.txIndex
  let ex := ({ L with roles := L.roles.map (·.expandTx) } : SlotLedger).txIndex
  (List.range L.roles.size).all fun j => (List.range 16).all fun p => ix.landed j p == ex.landed j p

#guard (List.range 40).all fun seed => landedAgrees seed

/-- `StoreReuse.Core.landedByPhase` is `Core.landingPhaseOf`'s phase compared with the bound
(P1-3's `shownBy` looks the phase up once per landing), on the synthetic slot ledgers of `seed`
with the landings' floors varied, for every role, landing position and bound, the slots proven
or not. -/
def landingPhaseAgrees (seed : Nat) : Bool :=
  let Ls := (slotsOf 3 10 2 seed).1.map fun l =>
    { l with roles := l.roles.map fun rs => { rs with tx := rs.tx.map fun x => { x with floor := (x.pos % 4 : Nat) } } }
  [true, false].all fun pr =>
    let C : StoreReuse.Core := { (default : StoreReuse.Core) with ledger := Ls, proven := Ls.map fun _ => pr }
    (List.range Ls.size).all fun si => (List.range 4).all fun r => (List.range 16).all fun t =>
      (List.range 7).all fun k => C.landedByPhase si t r k == (C.landingPhaseOf si t r).any (· ≤ (k : Int))

#guard (List.range 40).all landingPhaseAgrees

/-- `ctaRuns n`, the runs of CTAs `evalAll`'s threads evaluate, are at most 16 and list the CTAs
`[0, n)` in order. -/
def ctaRunsCover (n : Nat) : Bool :=
  let rs := ctaRuns n
  rs.size ≤ 16 && (rs.toList.flatMap fun (lo, hi) => (List.range (hi - lo)).map (lo + ·)) == List.range n

#guard (List.range 3000).all ctaRunsCover

/-! ## The P1 closures

`TmemReuse.closuresScc` (one value per wait, all roles at once) against the reference
`closuresWith` with `saturateWith` (role by role), on synthetic waits whose credits raise
arbitrary prefixes: components of every shape occur (a wait whose credit passes a later wait of
its own role, roles that need each other's later waits, as in a hang, and none at all). -/

/-- Waits of `n` roles, at most `m` per role at distinct positions below `size`, each naming in
its `slot` field its entry of the table: the (role, `done`, `every`) its credit raises, with up
to 3 entries per wait and `every` at most `done`. -/
def closureCase (n m size seed : Nat) : Array (Array TmemReuse.PWait) × Array (Array (Nat × Nat × Nat)) := Id.run do
  let mut waits : Array (Array TmemReuse.PWait) := #[]
  let mut table : Array (Array (Nat × Nat × Nat)) := #[]
  let mut s := next (seed + 7)
  for r in [0:n] do
    let ps := (nats m size (seed + 31 * r)).qsort (· < ·)
    let ps := ps.foldl (init := #[]) fun acc p => if acc.back? == some p then acc else acc.push p
    let mut ws : Array TmemReuse.PWait := #[]
    for p in ps do
      s := next s
      let mut cr : Array (Nat × Nat × Nat) := #[]
      for _ in [0:s / 5 % 4] do
        s := next s
        let x := s / 11 % (size + 2)
        cr := cr.push (s / 7 % n, x, s / 13 % (x + 1))
      ws := ws.push (p, false, table.size, 0, #[])
      table := table.push cr
    waits := waits.push ws
  return (waits, table)

/-- The closures agree on the waits of `seed`, for every role and for some, as `TmemReuse.Hb`s
and as `StoreReuse.Hb`s whose credit also raises a thread's prefix (`thr`, compared as a map). -/
def closuresAgree (n m size seed : Nat) : Bool :=
  let (waits, table) := closureCase n m size seed
  let wanteds := [Array.replicate n true, (Array.range n).map (· % 2 == 0)]
  let bot : TmemReuse.Hb := { done := Array.replicate n 0, every := Array.replicate n 0, landed := Array.replicate n 0 }
  let credit (h : TmemReuse.Hb) (w : TmemReuse.PWait) : TmemReuse.Hb :=
    table[w.2.2.1]!.foldl (init := h) fun h (q, x, e) =>
      { h with done := h.done.modify q (max · x), every := h.every.modify q (max · e) }
  let raise (h : TmemReuse.Hb) (r p : Nat) : TmemReuse.Hb := { h with done := h.done.modify r (max · p) }
  let bot' : StoreReuse.Hb := { done := Array.replicate n 0, all := Array.replicate n 0 }
  let credit' (h : StoreReuse.Hb) (w : TmemReuse.PWait) : StoreReuse.Hb :=
    table[w.2.2.1]!.foldl (init := h) fun h (q, x, e) =>
      { h with done := h.done.modify q (max · x), all := h.all.modify q (max · e),
               thr := StoreReuse.raiseThr h.thr q { warp := (e % 2 : Nat), lane := some 0 } x }
  let raise' (h : StoreReuse.Hb) (r p : Nat) : StoreReuse.Hb := { h with done := h.done.modify r (max · p) }
  let same (a b : Array (Array StoreReuse.Hb)) : Bool :=
    a.size == b.size && (a.zip b).all fun (x, y) => x.size == y.size && (x.zip y).all fun (u, v) => u.same v
  wanteds.all fun wanted =>
    TmemReuse.closuresScc bot credit TmemReuse.Hb.join (·.done) raise waits wanted ==
      TmemReuse.closuresWith bot (fun h r p applied => TmemReuse.saturateWith (·.done) credit waits (raise h r p) applied)
        waits wanted &&
    same (TmemReuse.closuresScc bot' credit' StoreReuse.Hb.join (·.done) raise' waits wanted)
      (TmemReuse.closuresWith bot' (fun h r p applied => TmemReuse.saturateWith (·.done) credit' waits (raise' h r p) applied)
        waits wanted)

#guard (List.range 60).all fun seed => closuresAgree 3 6 12 seed
#guard (List.range 60).all fun seed => closuresAgree 5 8 20 (seed + 100)
#guard (List.range 30).all fun seed => closuresAgree 2 12 16 (seed + 200)
#guard (List.range 30).all fun seed => closuresAgree 1 6 8 (seed + 300)

/-! ## P0-3's interval helpers -/

/-- The integers of `[-24, 24)`. -/
def smallInts : List Int := (List.range 48).map fun (i : Nat) => (i : Int) - 24

/-- How many of the intervals `vs` hold `x`. -/
def countOf (vs : Array Iv) (x : Int) : Nat := (vs.filter fun v => v.1 ≤ x && x < v.2).size

/-- The integers of `[-24, 24)` the intervals `vs` hold, ascending. -/
def setOf (vs : Array Iv) : List Int := smallInts.filter fun x => countOf vs x ≥ 1

/-- `n` pseudo-random intervals inside `[-20, 23)`, some of them empty. -/
def randIvs (n seed : Nat) : Array Iv := Id.run do
  let mut out : Array Iv := #[]
  let mut s := seed + 11
  for _ in [0:n] do
    s := next s
    let a : Int := ((s / 2 ^ 20 % 36 : Nat) : Int) - 20
    s := next s
    out := out.push (a, a + (((s / 2 ^ 20 % 9 : Nat) : Int) - 1))
  return out

/-- The helpers agree with the sets on the intervals of `seed`. -/
def ivHelpersAgree (seed : Nat) : Bool :=
  let ws := sortIvs (randIvs (seed % 9) seed)
  let us := sortIvs (randIvs (seed % 6) (seed + 1000))
  let A := Coverage.unionSorted ws
  let B := Coverage.unionSorted us
  let M := Coverage.multi2 ws
  let I := Coverage.interIvs A B
  let D := Coverage.diffIvs A B
  let (sA, sB, sM, sI, sD) := (setOf A, setOf B, setOf M, setOf I, setOf D)
  let canon (vs : Array Iv) := isCanon vs.toList
  canon A && canon B && canon M && canon I && canon D &&
    smallInts.all (fun x =>
      (sA.contains x == (countOf ws x ≥ 1)) && (sM.contains x == (countOf ws x ≥ 2)) &&
      (sI.contains x == (sA.contains x && sB.contains x)) && (sD.contains x == (sA.contains x && !sB.contains x)) &&
      (Coverage.memIvs A x == sA.contains x)) &&
    Coverage.measure A == sA.length && Coverage.runsIv A == runs sA.toArray &&
    (List.range 12).all fun lo => (List.range 6).all fun len =>
      let lo : Int := (lo : Int) * 3 - 18
      Coverage.coveredIvs A lo (lo + len + 1) == ((List.range (len + 1)).all fun j => sA.contains (lo + j))

#guard (List.range 200).all ivHelpersAgree

-- offsets 1..5 of rows of stride 4 (columns 0..3): rows 0 and 1; over its cap, no rows
#guard ({ others := #[(0, 4)], stride := 4, extent := 8, ordered := true } : Coverage.IvLayout).rows #[(1, 6)] ==
  some #[(0, 2)]
#guard ({ others := #[(0, 4)], stride := 4, extent := 8, ordered := true } : Coverage.IvLayout).rows #[(1, 6)]
  (cap := 0) == none

/-! ## Affine offsets -/

/-- A pseudo-random affine tensor (`Aff`) of seed `seed`: up to 3 axes, some of extent 1,
coefficients and base in [-20, 20). -/
def affOf (seed : Nat) : Aff :=
  let p := nats 8 100 seed
  let d := p[0]! % 4
  let shape := (Array.range d).map fun k => if p[k + 1]! % 4 == 0 then 1 else 1 + p[k + 1]! % 5
  let coefs := (Array.range d).map fun k => ((p[k + 4]! % 40 : Nat) : Int) - 20
  { base := ((p[7]! % 40 : Nat) : Int) - 20, coefs, shape }

/-- The lanes of `a` one by one, each lane's coordinates decoded from its index. -/
def affLanesRef (a : Aff) : Array Int :=
  (Array.range (a.shape.foldl (· * ·) 1)).map fun l => Id.run do
    let mut rem := l
    let mut v := a.base
    for k in (List.range a.shape.size).reverse do
      v := v + a.coefs[k]! * ((rem % a.shape[k]! : Nat) : Int)
      rem := rem / a.shape[k]!
    return v

/-- On the affine tensor of `seed`: `Aff.lanes` lists its lanes, `Aff.bounds` gives their least
and greatest, `Aff.expand` (extents of 1 inserted around the others) keeps them, and
`Aff.bcast` along an axis of extent 1 gives what `bcastData` makes of them. -/
def affAgrees (seed : Nat) : Bool :=
  let a := affOf seed
  let ls := affLanesRef a
  let q := nats 6 3 (seed + 7)
  let expanded := (a.shape.toList.filter (· != 1)).zipIdx.flatMap (fun (n, k) => List.replicate q[k % 5]! 1 ++ [n]) ++
    List.replicate q[5]! 1
  let bcastOk := match (List.range a.shape.size).find? (a.shape[·]! == 1) with
    | some ax =>
      let shape := a.shape.toList.set ax (2 + seed % 3)
      (a.bcast ax shape).lanes == bcastData ls ax shape
    | none => true
  a.lanes == ls && a.bounds == (ls.foldl min ls[0]!, ls.foldl max ls[0]!) &&
    (a.expand expanded).lanes == ls && bcastOk

#guard (List.range 400).all affAgrees

/-- A pseudo-random box in `shape` of seed `seed`. -/
def boxOf (shape : Array Nat) (seed : Nat) : Box :=
  let q := nats 8 7 seed
  let lo := (Array.range shape.size).map fun d => q[d]! % (shape[d]! + 1)
  { lo, hi := (Array.range shape.size).map fun d => max lo[d]! (shape[d]! - q[d + 4]! % (shape[d]! + 1)), shape }

/-- On the affine tensor of `seed` and two boxes in its shape: `Aff.restrict` lists the lanes
that `Box.bits` marks, in order, and `Box.inter` marks those both mark. -/
def boxAgrees (seed : Nat) : Bool :=
  let a := affOf seed
  let b := boxOf a.shape (seed + 3)
  let b' := boxOf a.shape (seed + 4)
  let marked := ((affLanesRef a).zip b.bits).filterMap fun (v, k) => if k == 1 then some v else none
  (a.restrict b).lanes == marked && b.isEmpty == !b.bits.any (· == 1) &&
    (b.inter b').bits == (b.bits.zip b'.bits).map fun (x, y) => x &&& y

#guard (List.range 400).all boxAgrees

/-- `monoRange` against every coordinate, on the comparisons of `base + c i` with `v`. -/
def monoAgrees (seed : Nat) : Bool :=
  let p := nats 4 40 (seed + 5)
  let (base, c, v) := ((p[0]! : Int) - 20, (p[1]! % 9 : Int) - 4, (p[2]! : Int) - 20)
  let n := p[3]! % 12
  [CmpOp.slt, .sle, .sgt, .sge].all fun o =>
    let q (i : Nat) : Bool := cmpBV o (BV.ofInt 32 (base + c * i)) (BV.ofInt 32 v)
    let (lo, hi) := monoRange n q
    (List.range n).all fun i => q i == (lo ≤ i && i < hi)

#guard (List.range 400).all monoAgrees

/-- `TmemReuse.searchFirstFrom` against `searchFirst` from every hint, on a pseudo-random sorted
array of seed `seed` (up to 40 elements in [0, 30)) and every threshold. -/
def searchFromAgrees (seed : Nat) : Bool :=
  let p := nats 41 30 (seed + 11)
  let xs := ((List.range (p[40]! % 41)).map (p[·]!)).toArray.qsort (· < ·)
  (List.range 32).all fun v => (List.range (xs.size + 3)).all fun h =>
    TmemReuse.searchFirstFrom xs (· ≥ v) h == searchFirst xs (· ≥ v)

#guard (List.range 200).all searchFromAgrees

end KV.FastPaths
