/-
Copyright (c) Meta Platforms, Inc. and affiliates.

This source code is licensed under the MIT license found in the
LICENSE file in the root directory of this source tree.
-/

import KV.Fp

/-!
Test support for `KV.Fp` (tests/lean/fp): the vectors of tests/lean/fp/fp_gen.py, computed by
its reference fp_ref.py, evaluated here in compiled code. The operation, format, mode and
modifier codes are those of fp_gen.py (`OPS`, `fp_ref.FORMATS`, `fp_ref.MODES`, the flag bits).

* `runRecords`: records of 40 bytes, an operation with its operands and the expected code.
* `table` / `runDigests`: every code (kind 1) or every pair of codes (kind 2) of a format through
  one operation, each result in `width` little-endian bytes, against the FNV-1a 64 digest of the
  reference's table (tests/lean/fp/tables.txt); `runTables` against the full tables.
* `badClamps`: `.sat` and `.relu` against their definitions, without the reference.

The module is here, not with the tests, so that the tests run it as native code (libKV.so):
scripts/build_lean.sh compiles it and `KV.Fp` into every build of lean/KV, about 3 s of wall time
and 10 s of CPU on a fresh build (most of it elaborating `KV.Fp`'s proofs).
-/

namespace KV.Fp.Vectors

open KV.Fp

def formats : Array Fmt := #[f32, f16, bf16, tf32, f64, e4m3, e5m2, e2m1, e2m3, e3m2, ue8m0, ue4m3, ue5m3]
def modes : Array Mode := #[.rn, .rna, .rz, .rm, .rp]
def cmps : Array Cmp := #[.eq, .ne, .lt, .le, .gt, .ge, .equ, .neu, .ltu, .leu, .gtu, .geu, .num, .nan]
def tests : Array TestP := #[.finite, .infinite, .number, .notanumber, .normal, .subnormal]
/-- Integer types: bits, signed. -/
def ints : Array (Nat × Bool) :=
  #[(8, true), (16, true), (32, true), (64, true), (8, false), (16, false), (32, false), (64, false)]

@[inline] def bit (flags i : Nat) : Bool := (flags >>> i) % 2 == 1

def opts (mode flags : Nat) : Opts :=
  { mode := modes[mode]!, ftz := bit flags 0, sat := bit flags 1, satfinite := bit flags 2,
    relu := bit flags 3, pzo := bit flags 4 }

def minMax (flags : Nat) : MinMax :=
  { ftz := bit flags 0, nanOut := bit flags 5, abs := bit flags 6, xorsign := bit flags 7 }

/-- The result of an operation (a code, or a predicate as 0 or 1; `setpall` and `testpall`: every
comparison or property as one bit). -/
def eval (op fa fb mode flags a b c : Nat) : Nat :=
  let f := formats[fa]!
  let o := opts mode flags
  match op with
  | 0 => add f o a b
  | 1 => sub f o a b
  | 2 => mul f o a b
  | 3 => fma f o a b c
  | 4 => div f o a b
  | 5 => rcp f o a
  | 6 => sqrt f o a
  | 7 => minmax f false (minMax flags) a b
  | 8 => minmax f true (minMax flags) a b
  | 9 => abs f o.ftz a
  | 10 => neg f o.ftz a
  | 11 => copysign f a b
  | 12 => if setp f cmps[fb]! o.ftz a b then 1 else 0
  | 13 => if testp f tests[fb]! a then 1 else 0
  | 14 => cvt f formats[fb]! o a
  | 15 => cvtRoundInt f o.mode o.ftz a
  | 16 => let (bits, signed) := ints[fb]!; cvtF2I f bits signed o.mode o.ftz a
  | 17 => let (bits, signed) := ints[fa]!; cvtI2F bits signed formats[fb]! o a
  | 18 => minmax3 f false (minMax flags) a b c
  | 19 => minmax3 f true (minMax flags) a b c
  | 20 => (List.range cmps.size).foldl (fun acc i => acc + if setp f cmps[i]! o.ftz a b then pow2 i else 0) 0
  | 21 => (List.range tests.size).foldl (fun acc i => acc + if testp f tests[i]! a then pow2 i else 0) 0
  | _ => 0

/-- The little-endian number of `n` bytes at `i`. -/
def le (d : ByteArray) (i n : Nat) : Nat := Id.run do
  let mut x := 0
  for k in [0:n] do
    x := x + (d.get! (i + k)).toNat <<< (8 * k)
  return x

/-- The number of records of `d` and a line for each of the first 20 whose result differs. -/
def runRecords (d : ByteArray) : Nat × Array String := Id.run do
  let n := d.size / 40
  let mut bad : Array String := #[]
  let mut nbad := 0
  for r in [0:n] do
    let i := 40 * r
    let op := le d i 1
    let fa := le d (i + 1) 1
    let fb := le d (i + 2) 1
    let mode := le d (i + 3) 1
    let flags := le d (i + 4) 2
    let a := le d (i + 8) 8
    let b := le d (i + 16) 8
    let c := le d (i + 24) 8
    let want := le d (i + 32) 8
    let got := eval op fa fb mode flags a b c
    if got != want then
      nbad := nbad + 1
      if bad.size < 20 then
        bad := bad.push s!"record {r}: op {op} fa {fa} fb {fb} mode {mode} flags {flags} a {a} b {b} c {c}: got {got}, expected {want}"
  if nbad > bad.size then bad := bad.push s!"... {nbad} records differ"
  return (n, bad)

/-- Bytes of a table entry (fp_gen.py `result_width`). -/
def width (op fb : Nat) : Nat :=
  if op == 16 then (ints[fb]!).1 / 8
  else if op == 14 then ((formats[fb]!).width + 7) / 8
  else 2

/-- The table of an operation: kind 1, every code of format `fa`; kind 2, every pair (the first
operand major). -/
def table (op fa fb mode flags kind : Nat) : ByteArray := Id.run do
  let f := formats[fa]!
  let n := pow2 (f.width - f.pad)
  let w := width op fb
  let mut out := ByteArray.emptyWithCapacity (w * (if kind == 1 then n else n * n))
  for x in [0:n] do
    if kind == 1 then
      let r := eval op fa fb mode flags (x <<< f.pad) 0 0
      for k in [0:w] do out := out.push (r >>> (8 * k)).toUInt8
    else
      for y in [0:n] do
        let r := eval op fa fb mode flags (x <<< f.pad) (y <<< f.pad) 0
        for k in [0:w] do out := out.push (r >>> (8 * k)).toUInt8
  return out

/-- FNV-1a 64 of `d`. -/
def fnv1a (d : ByteArray) : UInt64 := Id.run do
  let mut h : UInt64 := 0xcbf29ce484222325
  for b in d do
    h := (h ^^^ b.toUInt64) * 0x100000001b3
  return h

/-- Hexadecimal, 16 digits. -/
def hex16 (x : UInt64) : String :=
  let s := String.ofList (Nat.toDigits 16 x.toNat)
  String.ofList (List.replicate (16 - s.length) '0') ++ s

/-- The check of one line `op fa fb mode flags kind entries digest` of tests/lean/fp/tables.txt:
the entries of its table, and a message if it differs. -/
def digestLine (line : String) : Nat × Option String :=
  match line.splitOn " " with
  | [op, fa, fb, mode, flags, kind, entries, digest] =>
    let v := [op, fa, fb, mode, flags, kind, entries].map String.toNat!
    let t := table v[0]! v[1]! v[2]! v[3]! v[4]! v[5]!
    let n := t.size / width v[0]! v[2]!
    let h := hex16 (fnv1a t)
    (n, if n != v[6]! || h != digest then some s!"table {line}: {n} entries, digest {h}" else none)
  | _ => (0, some s!"bad line: {line}")

/-- The tables of the lines of `spec` (tests/lean/fp/tables.txt), each in a task of its own: the
number of tables and entries, and a line for each table whose digest differs. -/
def runDigests (spec : String) : Nat × Nat × Array String :=
  let lines := (spec.splitOn "\n").filter fun l => !l.isEmpty && !l.startsWith "#"
  let rs := (lines.map fun l => Task.spawn fun _ => digestLine l).map Task.get
  (rs.length, (rs.map (·.1)).foldl (· + ·) 0, (rs.filterMap (·.2)).toArray)

/-- The full tables of `d` (fp_gen.py --tables): each block `op fa fb mode flags kind width size`
(u8 x 4, u16, u8, u8, u32) and its entries; a line for each of the first 20 entries that differ. -/
def runTables (d : ByteArray) : Nat × Array String := Id.run do
  let mut i := 0
  let mut nt := 0
  let mut bad : Array String := #[]
  while i + 12 ≤ d.size do
    let op := le d i 1
    let fa := le d (i + 1) 1
    let fb := le d (i + 2) 1
    let mode := le d (i + 3) 1
    let flags := le d (i + 4) 2
    let kind := le d (i + 6) 1
    let w := le d (i + 7) 1
    let size := le d (i + 8) 4
    let t := table op fa fb mode flags kind
    nt := nt + 1
    for k in [0:size / w] do
      if bad.size < 20 && le t (w * k) w != le d (i + 12 + w * k) w then
        bad := bad.push s!"table op {op} fa {fa} fb {fb} mode {mode} flags {flags} kind {kind}: entry {k}: got {le t (w * k) w}, expected {le d (i + 12 + w * k) w}"
    i := i + 12 + size
  return (nt, bad)

/-- The codes of `f` (below `2 ^ width`, padding bits zero) that are not NaN and that `pack` does
not give back from their value. -/
def badRoundTrips (f : Fmt) : Nat := Id.run do
  let mut n := 0
  for x in [0:pow2 (f.width - f.pad)] do
    let c := x <<< f.pad
    if decode f c != .nan && pack f (decode f c) != c then n := n + 1
  return n

/-- `.sat` and `.relu` against their definitions, with the values of every bf16 code (NaN, both
infinities, values past every narrower format's range, subnormals) rounded to `f` in mode `md`:
`.sat` gives `+0` (the least value in a format without zero) for NaN and negative values, 1 from 1
up, else the value rounded without it; `.relu` gives NaN (its rounding to `f`) for NaN, `+0` for
negative values, else the value rounded without it. The number of (code, modifier) that differ. -/
def badClampsIn (f : Fmt) (md : Mode) : Nat := Id.run do
  let mut n := 0
  for x in [0:65536] do
    let v := decode bf16 x
    let neg : Bool := match v with | .inf true | .fin true _ _ => true | _ => false
    let geOne : Bool := match v with
      | .inf false => true
      | .fin false m e => m != 0 && magCmp m e 1 0 != .lt
      | _ => false
    let plain := round f { mode := md } v
    let s := round f { mode := md, sat := true } v
    let wantS := if v == .nan || neg then zero f false else if geOne then .fin false 1 0 else plain
    let r := round f { mode := md, relu := true } v
    let wantR := if neg then zero f false else plain
    if pack f s != pack f wantS then n := n + 1
    if pack f r != pack f wantR then n := n + 1
  return n

/-- `badClampsIn` of each format of `fs` in every mode, each (format, mode) in a task of its own:
per format, the number of results that differ. -/
def badClamps (fs : Array Fmt) : Array Nat :=
  let tasks := fs.map fun f => modes.map fun md => Task.spawn fun _ => badClampsIn f md
  tasks.map fun ts => ts.foldl (fun acc t => acc + t.get) 0

end KV.Fp.Vectors
