/-
Copyright (c) Meta Platforms, Inc. and affiliates.

This source code is licensed under the MIT license found in the
LICENSE file in the root directory of this source tree.
-/

/-
KIR data: the kernel and the inputs of a KIR as compact text that Lean decodes, instead of
Lean terms it elaborates. `frontend/emit_lean.py` writes one data file per kernel
(`<variant>.kernel.lkvd`) and per input (`<variant>.input<i>.lkvd`) and defines

  def kernel : KV.Kernel := lkv_kernel% "<variant>.kernel.lkvd"
  def input0_x : KV.Input := lkv_input% "<variant>.input0.lkvd"

The term elaborators (KV/Command.lean) read the file next to the Lean file, check that it
decodes, and elaborate to `KV.Load.kernel "<the file's text>"` (`KV.Load.input`): the
definition holds the text as a string literal, and its value is what the total decoder below
makes of it, so every theorem about `kernel` is about the decoded KIR, as it was about the
elaborated terms before. The compiled evaluation runs the same decoder on the same literal
(the trust of `native_decide`, item T1 of the trust base). Elaborating a KIR's terms took time
and memory that grow fast with its size (hours and ~100 GB for a KIR with a few hundred
million metadata values); decoding is linear.

Format (all ASCII but the strings' bytes; tokens separated by whitespace). A file starts with
`LKVD1 K` (a kernel) or `LKVD1 I` (an input), then
* the string table: a count, then each string as `<bytes>:<UTF-8 bytes>`;
* (a kernel only) the expression table: a count, then each `Expr` node, then the tensor
  expression table: a count, then each `TExpr` node, then the value expression table (KIR change
  52): a count, then each `VExpr` node. A node is a constructor tag (its index in KV/IR.lean's
  declaration order) and its fields in declaration order; an operand is the index of an earlier
  node of its table (a `TExpr`'s scalar operand: an index into the `Expr` table; a `VExpr`
  `int`'s tensor expression: an index into the `TExpr` table), so a subterm that recurs is
  decoded once and shared;
* the payload: the `Kernel` or `Input` fields in declaration order.
Fields: a `Nat` in decimal, an `Int` in decimal with a leading `-` if negative, a `Bool` 0 or 1,
an enum its constructor's index, a `String` its index in the string table, an `Option` 0 (none)
or 1 and the value, a `List` or `Array` its length and the elements, a `VFmt` its constructor's
index and, for `b`, `s` and `u`, the width. A `Stmt` is inline: its tag and fields (a `val`'s
`VInstr` its tag and fields too), a block a list of them. `frontend/emit_data.py` (`Data`)
writes it; anything else in a file (a bad tag, an index out of range, a forward reference,
trailing data) fails to decode, and the elaborator rejects the file.

The format follows KV/IR.lean field by field, so the decoder builds every IR structure with an
anonymous constructor, its fields in declaration order (`⟨...⟩`, never `{ f := ... }`, which
would give a field it does not read its default), and every constructor of `Expr`, `TExpr`,
`VExpr`, `VInstr` and `Stmt` by positional application: a field added to IR.lean is a compile
error here until the format carries it. `tests/lean/load_roundtrip.py` checks the writer side:
every KIR key the Lean terms read (`emit_lean.py --text`) is in the data files too, on every
fixture.
-/
import KV.IR

namespace KV

instance : Inhabited Role := ⟨{ name := "", warps := 0, threads_per_issue := 0, body := [] }⟩

instance : Inhabited Kernel :=
  ⟨{ kir_version := 0, kernel := "", source := "", ir := .ptx, grid := [], params := [], tensors := [],
     barriers := [], roles := [] }⟩

instance : Inhabited Input :=
  ⟨{ name := "", params := [], grid := none, metadata := [], flags := [], shapes := [],
     intended_writes := [], elision_flags := [] }⟩

namespace Load

/-- A decoder: the position in the data, the data, and a decoding error. -/
abbrev P := StateT Nat (ReaderT ByteArray (Except String))

def isWs (b : UInt8) : Bool := b == 32 || b == 10 || b == 13 || b == 9

/-- The first position at or after `i` that is not whitespace. -/
def skipWs (bs : ByteArray) (i : Nat) : Nat := go i (bs.size - i)
where
  go (i : Nat) : Nat → Nat
    | 0 => i
    | f + 1 => match bs[i]? with
      | some b => if isWs b then go (i + 1) f else i
      | none => i

/-- The decimal digits from `i` read onto `acc`, and the position after them. -/
def digits (bs : ByteArray) (i acc : Nat) : Nat × Nat := go i acc (bs.size - i)
where
  go (i acc : Nat) : Nat → Nat × Nat
    | 0 => (acc, i)
    | f + 1 => match bs[i]? with
      | some b => if 48 ≤ b && b ≤ 57 then go (i + 1) (acc * 10 + (b - 48).toNat) f else (acc, i)
      | none => (acc, i)

/-- A `Nat` token at or after `i` (leading whitespace skipped), and the position after it. -/
def natAt (bs : ByteArray) (i : Nat) : Except String (Nat × Nat) :=
  let i := skipWs bs i
  let (n, j) := digits bs i 0
  if j == i then .error s!"LKVD: a number expected at byte {i}" else .ok (n, j)

/-- An `Int` token at or after `i`, and the position after it. -/
def intAt (bs : ByteArray) (i : Nat) : Except String (Int × Nat) :=
  let i := skipWs bs i
  if bs[i]? == some 45 then
    let (n, j) := digits bs (i + 1) 0
    if j == i + 1 then .error s!"LKVD: a number expected at byte {i}" else .ok (-(n : Int), j)
  else
    match natAt bs i with
    | .ok (n, j) => .ok ((n : Int), j)
    | .error e => .error e

def nat : P Nat := do
  match natAt (← read) (← get) with
  | .ok (n, j) => set j; pure n
  | .error e => throw e

def int : P Int := do
  match intAt (← read) (← get) with
  | .ok (n, j) => set j; pure n
  | .error e => throw e

def bool : P Bool := do
  match ← nat with
  | 0 => pure false
  | 1 => pure true
  | n => throw s!"LKVD: a Bool expected, got {n}"

/-- An `addr` mark (`Addr`, KIR change 47): 0 none, 1 an address path, 2 a TMA address. -/
def addr : P Addr := do
  match ← nat with
  | 0 => pure .no
  | 1 => pure .yes
  | 2 => pure .tma
  | n => throw s!"LKVD: an addr mark expected, got {n}"

def list {α : Type} (p : P α) : P (List α) := do
  let n ← nat
  let mut out : Array α := Array.emptyWithCapacity n
  for _ in [0:n] do
    out := out.push (← p)
  return out.toList

def opt {α : Type} (p : P α) : P (Option α) := do
  if ← bool then return some (← p) else return none

/-- An array of `Int`s: its length, then the elements (one loop, no monadic step per element:
metadata tensors can have hundreds of millions of values). -/
def intArray : P (Array Int) := do
  let bs ← read
  let n ← nat
  let rec go (i : Nat) (acc : Array Int) : Nat → Except String (Array Int × Nat)
    | 0 => .ok (acc, i)
    | k + 1 => match intAt bs i with
      | .ok (v, j) => go j (acc.push v) k
      | .error e => .error e
  match go (← get) (Array.emptyWithCapacity n) n with
  | .ok (a, j) => set j; pure a
  | .error e => throw e

/-- The string table: a count, then each string as `<bytes>:<UTF-8 bytes>`. -/
def strTable : P (Array String) := do
  let n ← nat
  let mut out : Array String := Array.emptyWithCapacity n
  for _ in [0:n] do
    let len ← nat
    let bs ← read
    let i ← get
    unless bs[i]? == some 58 do throw s!"LKVD: ':' expected at byte {i}"
    unless i + 1 + len ≤ bs.size do throw s!"LKVD: a string of {len} bytes at byte {i} runs past the end"
    match String.fromUTF8? (bs.extract (i + 1) (i + 1 + len)) with
    | some s => out := out.push s
    | none => throw s!"LKVD: invalid UTF-8 at byte {i + 1}"
    set (i + 1 + len)
  return out

/-- Element `i` of a table (`what` names it in the error). -/
def ref {α : Type} (xs : Array α) (what : String) : P α := do
  let i ← nat
  match xs[i]? with
  | some x => pure x
  | none => throw s!"LKVD: {what} {i} out of range (table of {xs.size})"

/-- The literal `s` (the header's magic and kind). -/
def expect (s : String) : P Unit := do
  let bs ← read
  let i := skipWs bs (← get)
  let t := s.toUTF8
  unless bs.extract i (i + t.size) == t do throw s!"LKVD: `{s}` expected at byte {i}"
  set (i + t.size)

/-- Nothing but whitespace is left. -/
def finish : P Unit := do
  let bs ← read
  let i := skipWs bs (← get)
  unless i == bs.size do throw s!"LKVD: trailing data at byte {i}"

def binOp : P BinOp := do
  match ← nat with
  | 0 => pure .add | 1 => pure .sub | 2 => pure .mul | 3 => pure .sdiv | 4 => pure .udiv
  | 5 => pure .srem | 6 => pure .urem | 7 => pure .shl | 8 => pure .ashr | 9 => pure .lshr
  | 10 => pure .and | 11 => pure .or | 12 => pure .xor | 13 => pure .smin | 14 => pure .smax
  | 15 => pure .umin | 16 => pure .umax
  | t => throw s!"LKVD: BinOp tag {t}"

def cmpOp : P CmpOp := do
  match ← nat with
  | 0 => pure .eq | 1 => pure .ne | 2 => pure .slt | 3 => pure .sle | 4 => pure .sgt
  | 5 => pure .sge | 6 => pure .ult | 7 => pure .ule | 8 => pure .ugt | 9 => pure .uge
  | t => throw s!"LKVD: CmpOp tag {t}"

/-- One `Expr` node; its operands are nodes of `E` (the nodes before it). -/
def exprNode (S : Array String) (E : Array Expr) : P Expr := do
  let e := ref E "Expr"
  match ← nat with
  | 0 => return .const (← int) (← nat)
  | 1 => return .var (← ref S "string") (← nat)
  | 2 => return .pid (← nat) (← nat)
  | 3 => return .nprog (← nat) (← nat)
  | 4 => return .bin (← binOp) (← e) (← e) (← nat) (← addr)
  | 5 => return .cmp (← cmpOp) (← e) (← e) (← nat)
  | 6 => return .select (← e) (← e) (← e) (← nat)
  | 7 => return .ext (← bool) (← e) (← nat)
  | 8 => return .trunc (← e) (← nat) (← addr)
  | 9 => return .load (← ref S "string") (← list e) (← nat)
  | t => throw s!"LKVD: Expr tag {t}"

/-- One `TExpr` node; its operands are nodes of `T` (the nodes before it) and of `E`. -/
def texprNode (E : Array Expr) (T : Array TExpr) : P TExpr := do
  let t := ref T "TExpr"
  let shape := list nat
  match ← nat with
  | 0 => return .range (← int) (← int) (← shape) (← nat)
  | 1 => return .splat (← ref E "Expr") (← shape) (← nat)
  | 2 => return .bcast (← t) (← nat) (← shape) (← nat)
  | 3 => return .expand (← t) (← nat) (← shape) (← nat)
  | 4 => return .bin (← binOp) (← t) (← t) (← shape) (← nat) (← addr)
  | 5 => return .cmp (← cmpOp) (← t) (← t) (← shape) (← nat)
  | 6 => return .select (← t) (← t) (← t) (← shape) (← nat)
  | 7 => return .full (← int) (← shape) (← nat)
  | 8 => return .ext (← bool) (← t) (← shape) (← nat)
  | 9 => return .trunc (← t) (← shape) (← nat) (← addr)
  | k => throw s!"LKVD: TExpr tag {k}"

/-! Values (KIR change 52) -/

/-- A value format: its constructor's index, then the width of `b`, `s` and `u`. -/
def vfmt : P VFmt := do
  match ← nat with
  | 0 => pure .f64 | 1 => pure .f32 | 2 => pure .tf32 | 3 => pure .f16 | 4 => pure .bf16
  | 5 => pure .e4m3 | 6 => pure .e5m2 | 7 => pure .e2m3 | 8 => pure .e3m2 | 9 => pure .e2m1
  | 10 => pure .ue8m0 | 11 => pure .ue4m3
  | 12 => return .b (← nat) | 13 => return .s (← nat) | 14 => return .u (← nat)
  | 15 => pure .pred
  | t => throw s!"LKVD: VFmt tag {t}"

def vop : P VOp := do
  match ← nat with
  | 0 => pure .add | 1 => pure .sub | 2 => pure .mul | 3 => pure .fma | 4 => pure .div
  | 5 => pure .sqrt | 6 => pure .rcp | 7 => pure .min | 8 => pure .max | 9 => pure .minNaN
  | 10 => pure .maxNaN | 11 => pure .abs | 12 => pure .neg | 13 => pure .copysign | 14 => pure .ex2
  | 15 => pure .lg2 | 16 => pure .rcpApprox | 17 => pure .rsqrt | 18 => pure .sqrtApprox
  | 19 => pure .tanh | 20 => pure .sin | 21 => pure .cos | 22 => pure .divApprox | 23 => pure .divFull
  | t => throw s!"LKVD: VOp tag {t}"

def iop : P IOp := do
  match ← nat with
  | 0 => pure .add | 1 => pure .sub | 2 => pure .mul | 3 => pure .mulhi | 4 => pure .mulhiU
  | 5 => pure .and | 6 => pure .or | 7 => pure .xor | 8 => pure .not | 9 => pure .shl
  | 10 => pure .lshr | 11 => pure .ashr | 12 => pure .smin | 13 => pure .smax | 14 => pure .umin
  | 15 => pure .umax
  | t => throw s!"LKVD: IOp tag {t}"

def fcmp : P FCmp := do
  match ← nat with
  | 0 => pure .eq | 1 => pure .ne | 2 => pure .lt | 3 => pure .le | 4 => pure .gt | 5 => pure .ge
  | 6 => pure .equ | 7 => pure .neu | 8 => pure .ltu | 9 => pure .leu | 10 => pure .gtu
  | 11 => pure .geu | 12 => pure .num | 13 => pure .nan
  | t => throw s!"LKVD: FCmp tag {t}"

def rnd : P Rnd := do
  match ← nat with
  | 0 => pure .rn | 1 => pure .rz | 2 => pure .rm | 3 => pure .rp | 4 => pure .rna
  | t => throw s!"LKVD: Rnd tag {t}"

def sat : P Sat := do
  match ← nat with
  | 0 => pure .none | 1 => pure .sat | 2 => pure .satfinite
  | t => throw s!"LKVD: Sat tag {t}"

def vredOp : P VRed := do
  match ← nat with
  | 0 => pure .add | 1 => pure .min | 2 => pure .max
  | t => throw s!"LKVD: VRed tag {t}"

def vspace : P VSpace := do
  match ← nat with
  | 0 => pure .global | 1 => pure .shared
  | t => throw s!"LKVD: VSpace tag {t}"

/-- One `VExpr` node; its operands are nodes of `V` (the nodes before it), an `int`'s tensor
expression a node of `T`. -/
def vexprNode (S : Array String) (T : Array TExpr) (V : Array VExpr) : P VExpr := do
  let v := ref V "VExpr"
  match ← nat with
  | 0 => return .var (← ref S "string") (← vfmt)
  | 1 => return .const (← nat) (← vfmt)
  | 2 => return .int (← ref T "TExpr") (← vfmt)
  | 3 => return .op (← vop) (← list v) (← opt rnd) (← bool) (← bool) (← bool) (← vfmt)
  | 4 => return .cvt (← v) (← opt rnd) (← sat) (← bool) (← vfmt)
  | 5 => return .cmp (← fcmp) (← v) (← opt v) (← vfmt)
  | 6 => return .sel (← v) (← v) (← v) (← vfmt)
  | 7 => return .bits (← v) (← vfmt)
  | 8 => return .iop (← iop) (← list v) (← vfmt)
  | 9 => return .pack (← list v) (← vfmt)
  | 10 => return .extract (← v) (← nat) (← vfmt)
  | 11 => return .undef (← vfmt)
  | t => throw s!"LKVD: VExpr tag {t}"

/-- A node table: a count, then the nodes, each read by `node` from the nodes before it. -/
def table {α : Type} (node : Array α → P α) : P (Array α) := do
  let n ← nat
  let mut out : Array α := Array.emptyWithCapacity n
  for _ in [0:n] do
    out := out.push (← node out)
  return out

/-- The tables a kernel's payload refers to. -/
structure Tables where
  S : Array String
  E : Array Expr
  T : Array TExpr
  V : Array VExpr

def Tables.str (t : Tables) : P String := ref t.S "string"
def Tables.expr (t : Tables) : P Expr := ref t.E "Expr"
def Tables.texpr (t : Tables) : P TExpr := ref t.T "TExpr"
def Tables.vexpr (t : Tables) : P VExpr := ref t.V "VExpr"

def byteRun (t : Tables) : P ByteRun := do return ⟨← int, ← int, ← t.str⟩

def tmemRect (t : Tables) : P TmemRect := do
  let use ← match ← nat with
    | 0 => pure RectUse.data | 1 => pure .d | 2 => pure .a | 3 => pure .sf
    | k => throw s!"LKVD: RectUse tag {k}"
  return ⟨use, ← bool, ← t.expr, ← nat, ← t.expr, ← nat⟩

def event (t : Tables) : P Event := do
  let s := t.str
  let e := t.expr
  let x := t.texpr
  let oe := opt t.expr
  -- a store's `nondet` (KIR change 51): origin, on every path
  let nd : P (String × Bool) := do return (← s, ← bool)
  match ← nat with
  | 0 => return .bar_init (← s) (← e) (← e) (← s)
  | 1 => return .inval (← s) (← e) (← bool) (← s)
  | 2 => return .arrive (← s) (← e) (← nat) (← bool) (← oe) (← bool) (← opt (do return (← e, ← e))) (← s)
  | 3 => return .commit_arrive (← s) (← e) (← oe) (← s)
  | 4 => return .expect_tx (← s) (← e) (← e) (← oe) (← s)
  | 5 => return .wait (← s) (← e) (← e) (← oe) (← s)
  | 6 => return .tma_load (← s) (← list e) (← s) (← e) (← oe) (← bool) (← s)
  | 7 => return .complete_tx (← s) (← e) (← e) (← oe) (← s)
  | 8 => return .tma_store (← s) (← list e) (← oe) (← s)
  | 9 => return .tma_reduce (← s) (← list e) (← opt s) (← oe) (← s)
  | 10 => return .gload (← s) (← x) (← opt x) (← s)
  | 11 => return .gstore (← s) (← x) (← opt x) (← opt nd) (← oe) (← s)
  | 12 => return .gatomic (← s) (← x) (← opt x) (← opt s) (← opt nd) (← oe) (← s)
  | 13 => return .work (← list (do return (← s, ← e))) (← s)
  | 14 =>
    let inst ← match ← nat with
      | 0 => pure TmemInst.ld | 1 => pure .st | 2 => pure .cp | 3 => pure .mma
      | k => throw s!"LKVD: TmemInst tag {k}"
    return .tmem inst (← e) (← list (tmemRect t)) (← oe) (← s) (← nat) (← s)
  | 15 => return .tmem_wait (← bool) (← bool) (← s)
  | 16 => return .named_bar (← e) (← e) (← bool) (← bool) (← s)
  | 17 => return .nb_open (← bool) (← s) (← s)
  | 18 => return .nb_rep (← bool) (← s) (← s)
  | 19 =>
    let kind ← match ← nat with
      | 0 => pure BulkKind.tensor | 1 => pure .tensor_reduce | 2 => pure .bulk | 3 => pure .bulk_reduce
      | k => throw s!"LKVD: BulkKind tag {k}"
    return (.bulk_store kind (← e) (← oe) (← s) (← e) (← nat) (← opt (do return (← s, ← e)))
      (← list (byteRun t)) (← s))
  | 20 => return .bulk_commit (← s)
  | 21 => return .bulk_wait (← nat) (← bool) (← s)
  | 22 => return (.smem_write (← s) (← x) (← nat) (← e) (← oe) (← bool) (← bool) (← oe)
      (← opt (do return (← s, ← e, ← bool))) (← bool) (← list (byteRun t)) (← s))
  | 23 => return .smem_read (← s) (← x) (← nat) (← opt x) (← oe) (← oe) (← oe) (← s)
  | 24 => return .proxy_fence (← oe) (← oe) (← bool) (← s)
  | 25 => return .tmap_write (← s) (← e) (← e) (← s)
  | 26 => return .warp_sync (← s)
  | 27 => return .handoff_put (← s) (← e) (← oe) (← opt (do return (← e, ← s, ← e))) (← s)
  | 28 => return .handoff_get (← s) (← s) (← oe) (← s)
  | 29 => return .gsig (← s) (← e) (← e) (← bool) (← s)
  | 30 => return .gwait (← s) (← e) (← e) (← opt (do return (← s, ← nat))) (← s)
  | 31 => return .gclaim (← s) (← e) (← e) (← s) (← nat) (← s)
  | 32 => return .rput (← s) (← e) (← nat) (← e) (← s)
  | 33 => return .rget (← s) (← e) (← nat) (← s) (← nat) (← s)
  | 34 => return .gtake (← s) (← e) (← e) (← s) (← nat) (← s)
  | 35 => return .gdirty (← s) (← e) (← s)
  | 36 => return .unknown (← s) (← nat) (← s) (← s)
  | 37 => return .wait_reach (← s) (← e) (← e) (← s)
  | 38 => return .ctr_init (← s) (← s)
  | 39 => return .ctr_add (← s) (← e) (← oe) (← s)
  | 40 =>
    let ctr ← s
    let cmp ← match ← nat with
      | 0 => pure CtrCmp.sle | 1 => pure .slt | 2 => pure .ule | 3 => pure .ult
      | k => throw s!"LKVD: CtrCmp tag {k}"
    return .ctr_wait ctr cmp (← e) (← s)
  | 41 => return .gstore_part (← s) (← x) (← opt x) (← nat) (← opt nd) (← s)
  | 42 => return .tma_gather4 (← s) (← list e) (← s) (← e) (← s)
  | k => throw s!"LKVD: Event tag {k}"

/-- A value instruction (KIR change 52; its `Stmt.val`'s loc follows it). -/
def vinstr (t : Tables) : P VInstr := do
  let s := t.str
  let x := t.texpr
  let v := t.vexpr
  match ← nat with
  | 0 => return .vlet (← s) (← v)
  | 1 => return .vload (← vspace) (← s) (← x) (← opt x) (← vfmt) (← s) (← opt v)
  | 2 => return .vstore (← vspace) (← s) (← x) (← opt x) (← v)
  | 3 => return .vred (← vspace) (← s) (← x) (← opt x) (← vredOp) (← v) (← opt s)
  | 4 => return .vshfl (← s) (← v) (← x) (← opt x)
  | k => throw s!"LKVD: VInstr tag {k}"

/-- A block of statements, nested at most `fuel` deep (`kernelP` passes the data's size, which
no nesting reaches: every statement takes at least one byte). -/
def block (t : Tables) : Nat → P (List Stmt)
  | 0 => throw "LKVD: statements nested deeper than the data is long"
  | f + 1 => do
    let n ← nat
    let mut out : Array Stmt := Array.emptyWithCapacity n
    for _ in [0:n] do
      let tag ← nat
      let st ← (do
        match tag with
        | 0 => return Stmt.«let» (← t.str) (← t.expr) (← bool) (← t.str)
        | 1 => return Stmt.«for» (← t.str) (← t.expr) (← t.expr) (← t.expr) (← block t f) (← t.str)
        | 2 => return Stmt.«while» (← t.expr) (← block t f) (← nat) (← t.str)
        | 3 => return Stmt.«if» (← t.expr) (← block t f) (← block t f) (← t.str)
        | 4 => return Stmt.event (← event t)
        | 5 => return Stmt.assert (← t.expr) (← t.str) (← t.str)
        | 6 => return Stmt.assume (← t.expr) (← t.str) (← t.str)
        | 7 => return Stmt.val (← vinstr t) (← t.str)
        | k => throw s!"LKVD: Stmt tag {k}" : P Stmt)
      out := out.push st
    return out.toList

def tensor (t : Tables) : P Tensor := do
  let name ← t.str
  let kind ← match ← nat with
    | 0 => pure TensorKind.global | 1 => pure .desc
    | k => throw s!"LKVD: TensorKind tag {k}"
  let elem_bytes ← nat
  let shape ← list t.expr
  let strides ← list t.expr
  let segments : Option Segments ← opt (do return ⟨← nat, ← t.str, ← t.str⟩)
  let role ← match ← nat with
    | 0 => pure TensorRole.input | 1 => pure .output | 2 => pure .workspace
    | k => throw s!"LKVD: TensorRole tag {k}"
  return ⟨name, kind, elem_bytes, shape, strides, segments, role, ← bool, ← list nat, ← opt nat, ← bool,
    ← opt (do return (← t.expr, ← t.expr))⟩

def barrier (t : Tables) : P Barrier := do
  return ⟨← t.str, ← t.expr, ← t.expr, ← opt (do return (← t.str, ← nat))⟩

def role (t : Tables) (fuel : Nat) : P Role := do
  return ⟨← t.str, ← nat, ← nat, ← block t fuel, ← t.str⟩

def param (t : Tables) : P Param := do
  let name ← t.str
  let type ← match ← nat with
    | 0 => pure IntType.i1 | 1 => pure .i32 | 2 => pure .i64
    | k => throw s!"LKVD: IntType tag {k}"
  return ⟨name, type⟩

def kernelP (fuel : Nat) : P Kernel := do
  expect "LKVD1"
  expect "K"
  let S ← strTable
  let E ← table (exprNode S)
  let T ← table (texprNode E)
  let V ← table (vexprNode S T)
  let t : Tables := { S, E, T, V }
  let kir_version ← nat
  let kernel ← t.str
  let source ← t.str
  let ir ← match ← nat with
    | 0 => pure Ir.ttgir | 1 => pure .«cute-mlir» | 2 => pure .ptx
    | k => throw s!"LKVD: Ir tag {k}"
  let grid ← list t.expr
  let params ← list (param t)
  let tensors ← list (tensor t)
  let barriers ← list (barrier t)
  let roles ← list (role t fuel)
  let tmem : Option TmemInfo ← opt (do return ⟨← nat, ← bool⟩)
  let cluster ← list nat
  let cta_threads ← opt nat
  let witness ← bool
  let p1 ← bool
  let spins ← bool
  let tickets : Option TicketInfo ← opt (do
    return ⟨← list (do return (← t.str, ← t.str)), ← list (do return (← nat, ← int)), ← bool, ← bool⟩)
  let ticketsWhy ← t.str
  let determinism ← bool
  let values ← bool
  finish
  return ⟨kir_version, kernel, source, ir, grid, params, tensors, barriers, roles, tmem, cluster,
          cta_threads, witness, p1, spins, tickets, ticketsWhy, determinism, values⟩

def intended : P Intended := do
  match ← nat with
  | 0 => pure .all_rows_of_segments
  | 1 => pure .all
  | 2 => return .rows (← list (do return (← nat, ← nat)))
  | 3 => pure .unchecked
  | k => throw s!"LKVD: Intended tag {k}"

/-- An input's fields; its `schedRef` (KIR change 51) an input inline, nested at most `fuel`
deep (`inputP` passes 2: a reference input names none). -/
def inputFields (t : Tables) : Nat → P Input
  | 0 => throw "LKVD: a reference schedule input nested in another"
  | f + 1 => do
    let name ← t.str
    let params ← list (do return (← t.str, ← int))
    let grid ← opt (list nat)
    let metadata ← list (do return (← t.str, ← intArray))
    let flags ← list (do return (← t.str, ← bool))
    let shapes ← list (do return (← t.str, ← list nat))
    let intended_writes ← list (do return (← t.str, ← intended))
    let elision_flags ← list t.str
    let capacity ← opt (do return (← nat, ← opt nat))
    let syncGroups ← list (list nat)
    let views ← list (do return (← t.str, ← t.str, ← int))
    let uncheckedViews ← list t.str
    let schedRef ← opt (inputFields t f)
    return ⟨name, params, grid, metadata, flags, shapes, intended_writes, elision_flags, capacity,
            syncGroups, views, uncheckedViews, schedRef⟩

def inputP : P Input := do
  expect "LKVD1"
  expect "I"
  let t : Tables := { S := ← strTable, E := #[], T := #[], V := #[] }
  let i ← inputFields t 2
  finish
  return i

/-- The kernel the data `s` holds, or why it does not decode. -/
def kernelE (s : String) : Except String Kernel :=
  let bs := s.toUTF8
  ((kernelP (bs.size + 1)).run 0 |>.run bs).map (·.1)

/-- The input the data `s` holds, or why it does not decode. -/
def inputE (s : String) : Except String Input :=
  let bs := s.toUTF8
  (inputP.run 0 |>.run bs).map (·.1)

/-- The kernel the data `s` holds (`lkv_kernel%` elaborates only data that decodes; the default
kernel otherwise). -/
def kernel (s : String) : Kernel :=
  match kernelE s with
  | .ok k => k
  | .error _ => default

/-- The input the data `s` holds (`lkv_input%` elaborates only data that decodes). -/
def input (s : String) : Input :=
  match inputE s with
  | .ok i => i
  | .error _ => default

end Load
end KV
