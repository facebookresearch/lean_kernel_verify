/-
Copyright (c) Meta Platforms, Inc. and affiliates.

This source code is licensed under the MIT license found in the
LICENSE file in the root directory of this source tree.
-/

/-!
A bit-exact model of the floating-point formats and operations of PTX kernels on Blackwell
(sm_100, sm_103), with integers only (no `Float`).

* Formats (`Fmt`) are data: exponent and mantissa widths, bias, sign bit, which specials exist,
  padding. `f32`, `f16`, `bf16`, `tf32`, `f64`, `e4m3`, `e5m2`, `e2m1`, `e2m3`, `e3m2`, `ue8m0`,
  `ue4m3`, `ue5m3`.
* Values (`Val`): NaN, signed infinities, and finite values `(-1)^neg * m * 2^e` (`m = 0`: a
  signed zero), exact.
* `decode f x` reads a code; `round f o v` rounds an exact value to `f` under the options `o`
  (mode `rn`, `rna`, `rz`, `rm`, `rp`; `.ftz`, `.sat`, `.satfinite`, `.relu`, `.pzo`);
  `pack f v` writes a value of `f` as its code, the canonical NaN for NaN; `encode f v` is
  `pack f (round f {} v)`.
* Operations on codes, each the exact result rounded once: `add`, `sub`, `mul`, `fma`, `div`,
  `rcp`, `sqrt`, `minmax`, `abs`, `neg`, `copysign`, `setp`, `testp`, `cvt` (float to float),
  `cvtRoundInt` (to an integral value of the same format), `cvtF2I`, `cvtI2F`; the `...V`
  functions are the same on values, for operands and results of different formats. A packed
  instruction (`.f16x2`, `.bf16x2`, `.f32x2`, `.e4m3x2`, ...) applies the scalar operation to
  each lane (`lane`, `pack2`).

The semantics follow the PTX ISA (9.5): "Floating-Point Instructions", "Half Precision
Floating-Point Instructions", "Alternate Floating-Point Data Formats", `cvt`, `setp`, `testp`.
Choices where the ISA leaves the result open, each in one place:

* NaN results are the format's canonical NaN, all bits but the sign set (f32 `0x7fffffff`, f16
  and bf16 `0x7fff`, e4m3 and e5m2 `0x7f`, ue8m0 `0xff`); NaN payloads (which f64 instructions
  propagate) are not modeled. `abs`, `neg` of a NaN give the canonical NaN.
* `.ftz` flushes a result to a signed zero when it is tiny after rounding to the format's
  precision with an unbounded exponent range (`tiny`, IEEE 754's tininess after rounding). Read
  literally, PTX flushes the results that are subnormal; the two differ on a narrow band of values
  that are tiny by this rule but round to `2^emin` in the format, which the model flushes:
  `[2^emin - 2^(qmin-1), 2^emin - 2^(qmin-2))` in rn and rna (f32: `[2^-126 - 2^-150,
  2^-126 - 2^-151)`, e.g. `cvt.rn.ftz.f32.f64` of `0x380FFFFFE0080000` gives 0, not `0x00800000`),
  `(2^emin - 2^qmin, 2^emin - 2^(qmin-1)]` in magnitude where rp or rm rounds away from zero.
  Tininess before rounding would also flush the values just below `2^emin` that both round up to
  `2^emin` (`mul.rn.ftz.f32` of `0x1E918E00`, `0x21612000`: `2^-126 - 2^-151`, which gives
  `0x00800000`).
* `.sat` and `.relu` apply to the exact result, before rounding (`clampIn`): in the formats with
  infinities, the only ones PTX gives `.sat`, that rounds like applying them to the rounded result;
  in the others an overflow under `.sat` is 1 and a NaN `+0`. Both turn a negative zero into `+0`
  like any negative result.
* Unsigned formats (`ue8m0`, `ue4m3`, `ue5m3`) take the magnitude of a negative input. With
  `.relu` (PTX `cvt.{rp,rz}{.satfinite}.relu.ue8m0x2.bf16x2`) a negative input becomes `+0` first,
  which is ue8m0's least value `0x00` (`2^-127`).
* `ue8m0` has no zero and no subnormals: results below `2^-127` become `2^-127`.
* `tf32` is the f32 layout with its 13 low mantissa bits don't-care: `decode` ignores them and
  `pack` writes them as zeros (the ISA calls the layout implementation defined).
* Formats without infinities: an overflow is NaN where the format has one (PTX: e4m3 results
  beyond the largest value without `.satfinite` are NaN), else the largest value; a NaN is the
  positive largest value in a format without NaN (PTX `.satfinite` for e2m1, e2m3, e3m2).
* An overflow in `rn` is `∞` in every format with infinities, f16 included (the ISA's scalar
  conversion notes speak of about 131,000 for f16).
* `rn` breaks a tie toward the even multiple of the quantum: toward the larger magnitude in a format
  of precision 1 (ue8m0, which PTX converts to in `rz` and `rp` only).
* Without a rounding suffix, PTX lets ptxas fuse `mul` and `add`: these functions are the
  operations with the rounding they are given; the fusion belongs to the instruction table.

For the choices above that hardware can settle, `probes()` in tests/lean/fp/fp_ref.py gives an
instruction, operands, the model's result and the results of the other readings.

Proved (section "Proofs"), for every format with at least two exponent bits whose infinities go
with IEEE NaNs (`Fmt.WF`, all formats above: `formats_wf`):

* `encode_decode`: decoding a code that is not NaN, then encoding its value, gives the code back
  (`pack_decode`: packing gives it back; `pack_round_decode`: rounding it, in any mode, keeps it).
* `rmag_exact`: rounding a value of the format's grid (`N * 2^t`, `N < 2 ^ prec`, at least the
  least quantum) gives it back, in every mode.
* `rmag_mono`: rounding magnitudes is monotone, in every mode and for either sign.
* `rmag_error_near`, `rmag_error`: a magnitude `x ≥ 2^emin` rounds within `2 ^ -prec * x` in
  `rn` and `rna`, within `2 ^ (1 - prec) * x` in the directed modes.

These are about the rounding at the quantum (`rmag`: `rq` at `qexp`, which `roundFin` returns below
overflow, `roundFin_eq`); the overflow, `.ftz`, `.sat`, `.relu` and special-value rules, the
operations' exact results and the division and square-root proxies are tested against
tests/lean/fp/fp_ref.py, not proved.

Efficiency: shifts, `Nat.log2`, no power `2 ^ e` of an exponent from the data (`rq` and `tail`
only shift the mantissa; the overflow test compares exponents first). Operands decoded from a
format have bounded exponents, so the exact sums (`addExact`) shift by at most a few thousand
bits (f64). Division and square root round a proxy: a dyadic that rounds like the exact quotient
or root at the target precision (`quotProxy`, `sqrtProxy`).
-/

namespace KV.Fp

/-- `2 ^ n` as a shift. -/
@[inline] def pow2 (n : Nat) : Nat := 1 <<< n

theorem pow2_eq (n : Nat) : pow2 n = 2 ^ n := Nat.one_shiftLeft n

/-! ## Formats -/

/-- How a format encodes NaN. -/
inductive NaNEnc where
  /-- exponent field all ones and a nonzero mantissa (IEEE 754) -/
  | ieee
  /-- exponent and mantissa fields all ones only (e4m3 `S.1111.111`, ue8m0 `0xff`) -/
  | ones
  /-- no NaN -/
  | none
  deriving Repr, DecidableEq, Inhabited

/-- A binary floating-point format: from the least significant bit, `pad` don't-care bits,
`mbits` mantissa bits, `ebits` exponent bits, then a sign bit if `signed`. A normal value is
`1.mantissa * 2^(field - bias)`; with `sub`, the field `0` holds the subnormals
`0.mantissa * 2^(1 - bias)` and the zeros, else (ue8m0) it is a normal binade and the format has
no zero. -/
structure Fmt where
  ebits : Nat
  mbits : Nat
  bias : Nat
  signed : Bool := true
  /-- infinities: exponent field all ones, mantissa zero -/
  inf : Bool := true
  nan : NaNEnc := .ieee
  sub : Bool := true
  pad : Nat := 0
  deriving Repr, DecidableEq, Inhabited

def f32 : Fmt := { ebits := 8, mbits := 23, bias := 127 }
def f16 : Fmt := { ebits := 5, mbits := 10, bias := 15 }
def bf16 : Fmt := { ebits := 8, mbits := 7, bias := 127 }
/-- The tensor-core tf32 in a 32-bit register: the f32 layout, 10 mantissa bits used. -/
def tf32 : Fmt := { ebits := 8, mbits := 10, bias := 127, pad := 13 }
def f64 : Fmt := { ebits := 11, mbits := 52, bias := 1023 }
/-- OCP E4M3FN: no infinities, NaN `S.1111.111`, largest value 448. -/
def e4m3 : Fmt := { ebits := 4, mbits := 3, bias := 7, inf := false, nan := .ones }
def e5m2 : Fmt := { ebits := 5, mbits := 2, bias := 15 }
/-- FP4: no infinities or NaN, largest value 6. -/
def e2m1 : Fmt := { ebits := 2, mbits := 1, bias := 1, inf := false, nan := .none }
def e2m3 : Fmt := { ebits := 2, mbits := 3, bias := 1, inf := false, nan := .none }
def e3m2 : Fmt := { ebits := 3, mbits := 2, bias := 3, inf := false, nan := .none }
/-- Unsigned power-of-two scale `2^(code - 127)`, NaN `0xff`. -/
def ue8m0 : Fmt := { ebits := 8, mbits := 0, bias := 127, signed := false, inf := false, nan := .ones, sub := false }
/-- Unsigned e4m3 (NVFP4 block scales), NaN `0x7f`. -/
def ue4m3 : Fmt := { ebits := 4, mbits := 3, bias := 7, signed := false, inf := false, nan := .ones }
def ue5m3 : Fmt := { ebits := 5, mbits := 3, bias := 15, signed := false, inf := false, nan := .ones }

namespace Fmt

/-- Precision in bits, the leading bit included. -/
@[inline] def prec (f : Fmt) : Nat := f.mbits + 1
/-- Bits of a code. -/
def width (f : Fmt) : Nat := (if f.signed then 1 else 0) + f.ebits + f.mbits + f.pad
/-- Exponent of the least normal binade. -/
@[inline] def emin (f : Fmt) : Int := (if f.sub then 1 else 0 : Int) - f.bias
/-- Exponent of the least quantum (the ulp of the subnormals). -/
@[inline] def qmin (f : Fmt) : Int := f.emin - f.mbits
/-- Magnitude code (exponent and mantissa fields) of the greatest finite value. -/
@[inline] def maxCode (f : Fmt) : Nat :=
  pow2 (f.ebits + f.mbits) - 1 -
    (if f.inf || f.nan == .ieee then pow2 f.mbits else if f.nan == .ones then 1 else 0)
/-- Exponent of the greatest finite binade. -/
@[inline] def emax (f : Fmt) : Int := ((f.maxCode >>> f.mbits : Nat) : Int) - f.bias
/-- The quantum exponent of the greatest finite binade. -/
@[inline] def qtop (f : Fmt) : Int := f.emax - f.mbits
/-- The greatest finite value is `maxM * 2^qtop`. -/
@[inline] def maxM (f : Fmt) : Nat := f.maxCode % pow2 f.mbits + pow2 f.mbits
/-- The code of `(-1)^neg * ` the magnitude code `mag`. -/
@[inline] def code (f : Fmt) (neg : Bool) (mag : Nat) : Nat :=
  ((if neg && f.signed then pow2 (f.ebits + f.mbits) else 0) + mag) <<< f.pad
/-- The canonical NaN; the positive greatest value in a format without NaN. -/
def nanCode (f : Fmt) : Nat :=
  if f.nan == .none then f.code false f.maxCode else (pow2 (f.ebits + f.mbits) - 1) <<< f.pad

end Fmt

/-! ## Values -/

/-- An exact value: NaN, `±∞`, or `(-1)^neg * m * 2^e` (a signed zero for `m = 0`). -/
inductive Val where
  | nan
  | inf (neg : Bool)
  | fin (neg : Bool) (m : Nat) (e : Int)
  deriving Repr, DecidableEq, Inhabited

/-- Whether the exponent field `fld` and the mantissa field `mant` encode NaN. -/
@[inline] def isNaNField (f : Fmt) (fld mant : Nat) : Bool :=
  fld + 1 == pow2 f.ebits && match f.nan with
    | .ieee => mant != 0
    | .ones => mant + 1 == pow2 f.mbits
    | .none => false

/-- The value of the code `x` (bits above the code's width are ignored). -/
def decode (f : Fmt) (x : Nat) : Val :=
  let y := x >>> f.pad
  let mant := y % pow2 f.mbits
  let fld := (y >>> f.mbits) % pow2 f.ebits
  let neg := f.signed && (y >>> (f.mbits + f.ebits)) % 2 == 1
  if isNaNField f fld mant then .nan
  else if fld + 1 == pow2 f.ebits && f.inf && mant == 0 then .inf neg
  else if f.sub && fld == 0 then .fin neg mant f.qmin
  else .fin neg (mant + pow2 f.mbits) ((fld : Int) - f.bias - f.mbits)

/-- `m * 2^e` as a multiple of `2^j` (exact when it is one). -/
@[inline] def shiftTo (m : Nat) (e j : Int) : Nat :=
  if j ≤ e then m <<< (e - j).toNat else m >>> (j - e).toNat

/-- The magnitude code of `m * 2^e`, a value of `f`. -/
def magCode (f : Fmt) (m : Nat) (e : Int) : Nat :=
  if m = 0 then 0
  else
    let L := (Nat.log2 m : Int) + e
    if f.sub && L < f.emin then shiftTo m e f.qmin
    else ((L - f.emin + (if f.sub then 1 else 0)).toNat <<< f.mbits) + (shiftTo m e (L - f.mbits) - pow2 f.mbits)

/-- The code of `v`, a value of `f`: the canonical NaN for NaN; an infinity in a format without
infinities is NaN, or the greatest value without NaN. -/
def pack (f : Fmt) : Val → Nat
  | .nan => f.nanCode
  | .inf neg =>
    if f.inf then f.code neg ((pow2 f.ebits - 1) <<< f.mbits)
    else if f.nan == .none then f.code neg f.maxCode else f.nanCode
  | .fin neg m e => f.code neg (magCode f m e)

/-! ## Rounding -/

/-- Rounding modes (PTX `.rn`, `.rna`, `.rz`, `.rm`, `.rp`). -/
inductive Mode where
  | rn | rna | rz | rm | rp
  deriving Repr, DecidableEq, Inhabited

/-- Rounding options: the mode and the PTX modifiers `.ftz` (flush subnormal results to a signed
zero; the operations also flush their inputs), `.sat` (clamp to `[0, 1]`, NaN to `+0`),
`.satfinite` (clamp to the greatest finite value), `.relu` (negative results to `+0`), `.pzo`
(no negative zero). -/
structure Opts where
  mode : Mode := .rn
  ftz : Bool := false
  sat : Bool := false
  satfinite : Bool := false
  relu : Bool := false
  pzo : Bool := false
  deriving Repr, DecidableEq, Inhabited

/-- What the bits of a magnitude below a rounding point hold. -/
inductive Tail where
  | exact | lo | half | hi
  deriving Repr, DecidableEq, Inhabited

/-- The bits of `m` below bit `s`: none set, less than half of `2^s`, half, more. -/
@[inline] def tail (m s : Nat) : Tail :=
  if s = 0 then .exact
  else
    let h := m >>> (s - 1)
    let low := m - (h <<< (s - 1))
    if h % 2 = 0 then (if low = 0 then .exact else .lo) else (if low = 0 then .half else .hi)

/-- Whether a magnitude whose truncation is `n` and whose tail is `t` rounds up; `neg`: the value
is negative. -/
@[inline] def up (mode : Mode) (neg : Bool) (n : Nat) : Tail → Bool
  | .exact => false
  | .lo => match mode with | .rm => neg | .rp => !neg | _ => false
  | .half => match mode with | .rn => n % 2 == 1 | .rna => true | .rz => false | .rm => neg | .rp => !neg
  | .hi => match mode with | .rz => false | .rm => neg | .rp => !neg | _ => true

/-- `m * 2^e` rounded to a multiple of `2^j`, as the multiple. -/
@[inline] def rq (mode : Mode) (neg : Bool) (m : Nat) (e j : Int) : Nat :=
  if j ≤ e then m <<< (e - j).toNat
  else
    let s := (j - e).toNat
    let n := m >>> s
    if up mode neg n (tail m s) then n + 1 else n

/-- Whether the nonzero `m * 2^e` is tiny for `.ftz`: below `2^emin` after rounding to the
format's precision with an unbounded exponent range. -/
def tiny (f : Fmt) (mode : Mode) (neg : Bool) (m : Nat) (e : Int) : Bool :=
  let L := (Nat.log2 m : Int) + e
  if L + 1 < f.emin then true
  else if L + 1 = f.emin then rq mode neg m e (L - f.mbits) < pow2 f.prec
  else false

/-- Whether `n * 2^j` exceeds the greatest finite value. -/
@[inline] def over (f : Fmt) (n : Nat) (j : Int) : Bool :=
  if j < f.qtop then false
  else
    let s := (j - f.qtop).toNat
    if s > f.prec then n != 0 else n <<< s > f.maxM

/-- The greatest finite value of sign `neg`. -/
@[inline] def maxVal (f : Fmt) (neg : Bool) : Val := .fin (neg && f.signed) f.maxM f.qtop

/-- The least value of a format without zero (`2^emin`). -/
@[inline] def least (f : Fmt) : Val := .fin false (pow2 f.mbits) f.qmin

/-- A zero of sign `neg`, or the least value of a format without zero. -/
@[inline] def zero (f : Fmt) (neg : Bool) : Val := if f.sub then .fin (neg && f.signed) 0 0 else least f

/-- An overflow past the greatest finite value: `∞`, else NaN, else the greatest value. -/
@[inline] def beyond (f : Fmt) (neg : Bool) : Val :=
  if f.inf then .inf neg else if f.nan == .none then maxVal f neg else .nan

/-- The result of a finite value of sign `neg` rounding past the greatest finite value. -/
def overflow (f : Fmt) (o : Opts) (neg : Bool) : Val :=
  let toMax := o.satfinite || match o.mode with
    | .rz => true
    | .rm => !neg
    | .rp => neg
    | _ => false
  if toMax then maxVal f neg else beyond f neg

/-- Whether `m * 2^e > 1`. -/
@[inline] def gtOne (m : Nat) (e : Int) : Bool :=
  m != 0 && (let L := (Nat.log2 m : Int) + e; L > 0 || (L == 0 && m != pow2 (Nat.log2 m)))

/-- `.pzo` on a rounded result. -/
def post (o : Opts) (v : Val) : Val :=
  match v with
  | .fin true 0 _ => if o.pzo then .fin false 0 0 else v
  | _ => v

/-- `.relu` and `.sat` on the exact result, before rounding (`.relu`: negative values to `+0`;
`.sat`: NaN and negative values to `+0`, values above 1 to 1). In a format with infinities this
rounds like applying them to the rounded result (0 and 1 are values of every format, rounding is
monotone); in one without, it keeps an overflow or a NaN from turning into NaN or the greatest
value before them. -/
def clampIn (o : Opts) (v : Val) : Val :=
  let v := if o.relu then (match v with | .inf true | .fin true _ _ => .fin false 0 0 | _ => v) else v
  if o.sat then
    match v with
    | .nan => .fin false 0 0
    | .inf neg => if neg then .fin false 0 0 else .fin false 1 0
    | .fin neg m e => if neg then .fin false 0 0 else if gtOne m e then .fin false 1 0 else v
  else v

/-- The exponent of the quantum of the nonzero `m * 2^e` in `f`: the ulp of its binade, or of the
subnormals. -/
@[inline] def qexp (f : Fmt) (m : Nat) (e : Int) : Int := max ((Nat.log2 m : Int) + e - f.mbits) f.qmin

/-- `(-1)^neg * m * 2^e` rounded to `f` under `o`. -/
def roundFin (f : Fmt) (o : Opts) (neg0 : Bool) (m : Nat) (e : Int) : Val :=
  let neg := neg0 && f.signed
  if m = 0 then post o (zero f neg)
  else if o.ftz && f.sub && tiny f o.mode neg m e then post o (zero f neg)
  else
    let j := qexp f m e
    let n := rq o.mode neg m e j
    if !f.sub && j == f.qmin && n < pow2 f.mbits then post o (least f)
    else if over f n j then post o (overflow f o neg)
    else post o (.fin neg n j)

/-- NaN in `f`: the positive greatest value in a format without NaN. -/
@[inline] def nanOf (f : Fmt) : Val := if f.nan == .none then maxVal f false else .nan

/-- `v` rounded to `f` under `o`, without `.relu` and `.sat`. -/
def roundCore (f : Fmt) (o : Opts) : Val → Val
  | .nan => post o (nanOf f)
  | .inf neg =>
    let neg := neg && f.signed
    post o (if o.satfinite then maxVal f neg else beyond f neg)
  | .fin neg m e => roundFin f o neg m e

/-- `v` rounded to `f` under `o`. -/
def round (f : Fmt) (o : Opts) (v : Val) : Val := roundCore f o (clampIn o v)

/-- The code of `v` rounded to nearest even. -/
def encode (f : Fmt) (v : Val) : Nat := pack f (round f {} v)

/-! ## Exact arithmetic -/

/-- Subnormals to signed zeros. -/
def flush (f : Fmt) : Val → Val
  | .fin neg m e => if f.sub && m != 0 && (Nat.log2 m : Int) + e < f.emin then .fin neg 0 0 else .fin neg m e
  | v => v

/-- The operand `x` of an instruction of format `f` with `.ftz` if `ftz`. -/
@[inline] def input (f : Fmt) (ftz : Bool) (x : Nat) : Val :=
  if ftz then flush f (decode f x) else decode f x

/-- The exact sum of `(-1)^n1 * m1 * 2^e1` and `(-1)^n2 * m2 * 2^e2`. -/
@[inline] def addExact (n1 : Bool) (m1 : Nat) (e1 : Int) (n2 : Bool) (m2 : Nat) (e2 : Int) :
    Bool × Nat × Int :=
  let e := min e1 e2
  let a := m1 <<< (e1 - e).toNat
  let b := m2 <<< (e2 - e).toNat
  if n1 == n2 then (n1, a + b, e) else if b ≤ a then (n1, a - b, e) else (n2, b - a, e)

/-- `x + y` rounded once (IEEE 754: an exact zero sum of opposite signs is `+0`, `-0` under
`rm`). -/
def addV (f : Fmt) (o : Opts) (x y : Val) : Val :=
  match x, y with
  | .nan, _ | _, .nan => round f o .nan
  | .inf n1, .inf n2 => if n1 == n2 then round f o (.inf n1) else round f o .nan
  | .inf n, .fin .. | .fin .., .inf n => round f o (.inf n)
  | .fin n1 m1 e1, .fin n2 m2 e2 =>
    let (n, m, e) := addExact n1 m1 e1 n2 m2 e2
    let n := if m == 0 then (if n1 == n2 then n1 else o.mode == .rm) else n
    round f o (.fin n m e)

/-- `-v`. -/
@[inline] def Val.neg : Val → Val
  | .nan => .nan
  | .inf n => .inf !n
  | .fin n m e => .fin (!n) m e

/-- `|v|`. -/
@[inline] def Val.abs : Val → Val
  | .nan => .nan
  | .inf _ => .inf false
  | .fin _ m e => .fin false m e

/-- The exact product (NaN for `0 * ∞`). -/
@[inline] def mulExact : Val → Val → Val
  | .nan, _ | _, .nan => .nan
  | .inf n1, .inf n2 => .inf (n1 != n2)
  | .inf n1, .fin n2 m _ | .fin n2 m _, .inf n1 => if m == 0 then .nan else .inf (n1 != n2)
  | .fin n1 m1 e1, .fin n2 m2 e2 => .fin (n1 != n2) (m1 * m2) (e1 + e2)

/-- `x * y` rounded once. -/
def mulV (f : Fmt) (o : Opts) (x y : Val) : Val := round f o (mulExact x y)

/-- `x * y + z` with one rounding. -/
def fmaV (f : Fmt) (o : Opts) (x y z : Val) : Val :=
  match mulExact x y, z with
  | .nan, _ | _, .nan => round f o .nan
  | p, z => addV f o p z

/-- A dyadic that rounds like `a / b` (`a`, `b > 0`) at every precision up to `p`: the quotient
with at least `p + 2` bits, with a set bit below it when the division is inexact (the true
quotient lies strictly between two consecutive integers, and every rounding point and midpoint of
a precision of at most `p` is an even multiple of the proxy's last bit). -/
def quotProxy (p a : Nat) (ea : Int) (b : Nat) (eb : Int) : Nat × Int :=
  let k := p + 2 + Nat.log2 b - Nat.log2 a
  let n := a <<< k
  let q := n / b
  if n % b == 0 then (q, ea - eb - k) else (2 * q + 1, ea - eb - k - 1)

/-- `x / y` rounded once. -/
def divV (f : Fmt) (o : Opts) (x y : Val) : Val :=
  match x, y with
  | .nan, _ | _, .nan | .inf _, .inf _ => round f o .nan
  | .inf n1, .fin n2 .. => round f o (.inf (n1 != n2))
  | .fin n1 .., .inf n2 => round f o (.fin (n1 != n2) 0 0)
  | .fin n1 m1 e1, .fin n2 m2 e2 =>
    if m2 == 0 then round f o (if m1 == 0 then .nan else .inf (n1 != n2))
    else if m1 == 0 then round f o (.fin (n1 != n2) 0 0)
    else
      let (m, e) := quotProxy f.prec m1 e1 m2 e2
      round f o (.fin (n1 != n2) m e)

/-- Newton's iteration for `⌊√n⌋` from `x ≥ ⌊√n⌋`. -/
def isqrtIter (n x : Nat) : Nat :=
  let y := (x + n / x) / 2
  if y < x then isqrtIter n y else x
termination_by x

/-- `⌊√n⌋`. -/
def isqrt (n : Nat) : Nat :=
  if n < 2 then n else isqrtIter n (pow2 (Nat.log2 n / 2 + 1))

/-- A dyadic that rounds like `√(m * 2^e)` (`m > 0`) at every precision up to `p`: the root with
at least `p + 2` bits, with a set bit below it when the root is inexact (as `quotProxy`). -/
def sqrtProxy (p m : Nat) (e : Int) : Nat × Int :=
  let (m, e) := if e % 2 == 0 then (m, e) else (2 * m, e - 1)
  let k := (2 * p + 5 - Nat.log2 m) / 2
  let n := m <<< (2 * k)
  let s := isqrt n
  let e' := (e - 2 * k) / 2
  if s * s == n then (s, e') else (2 * s + 1, e' - 1)

/-- `√v` rounded once (`√-0 = -0`). -/
def sqrtV (f : Fmt) (o : Opts) : Val → Val
  | .nan | .inf true => round f o .nan
  | .inf false => round f o (.inf false)
  | .fin neg m e =>
    if m == 0 then round f o (.fin neg 0 0)
    else if neg then round f o .nan
    else let (s, e') := sqrtProxy f.prec m e; round f o (.fin false s e')

/-! ## Comparisons -/

/-- Compares `m1 * 2^e1` with `m2 * 2^e2`. -/
def magCmp (m1 : Nat) (e1 : Int) (m2 : Nat) (e2 : Int) : Ordering :=
  if m1 == 0 then (if m2 == 0 then .eq else .lt)
  else if m2 == 0 then .gt
  else
    let L1 := (Nat.log2 m1 : Int) + e1
    let L2 := (Nat.log2 m2 : Int) + e2
    if L1 != L2 then compare L1 L2
    else
      let e := min e1 e2
      compare (m1 <<< (e1 - e).toNat) (m2 <<< (e2 - e).toNat)

/-- Numeric comparison (`-0 = +0`); `none` with a NaN. -/
def Val.cmp : Val → Val → Option Ordering
  | .nan, _ | _, .nan => none
  | .inf n1, .inf n2 => some (if n1 == n2 then .eq else if n1 then .lt else .gt)
  | .inf n, .fin .. => some (if n then .lt else .gt)
  | .fin .., .inf n => some (if n then .gt else .lt)
  | .fin n1 m1 e1, .fin n2 m2 e2 =>
    if m1 == 0 && m2 == 0 then some .eq
    else if n1 != n2 then some (if n1 then .lt else .gt)
    else
      let c := magCmp m1 e1 m2 e2
      some (if n1 then c.swap else c)

/-- `setp` comparison operators. -/
inductive Cmp where
  | eq | ne | lt | le | gt | ge | equ | neu | ltu | leu | gtu | geu | num | nan
  deriving Repr, DecidableEq, Inhabited

/-- PTX `setp`: the ordered comparisons are false with a NaN operand, the unordered ones true. -/
def cmpV (c : Cmp) (x y : Val) : Bool :=
  match x.cmp y with
  | none => match c with
    | .equ | .neu | .ltu | .leu | .gtu | .geu | .nan => true
    | _ => false
  | some o => match c with
    | .eq | .equ => o == .eq
    | .ne | .neu => o != .eq
    | .lt | .ltu => o == .lt
    | .le | .leu => o != .gt
    | .gt | .gtu => o == .gt
    | .ge | .geu => o != .lt
    | .num => true
    | .nan => false

/-- `testp` properties. -/
inductive TestP where
  | finite | infinite | number | notanumber | normal | subnormal
  deriving Repr, DecidableEq, Inhabited

/-- PTX `testp` (the zeros count as normal). -/
def testV (f : Fmt) (t : TestP) (v : Val) : Bool :=
  let sub := match v with
    | .fin _ m e => m != 0 && (Nat.log2 m : Int) + e < f.emin
    | _ => false
  match t, v with
  | .finite, .fin .. => true
  | .infinite, .inf _ => true
  | .number, .inf _ | .number, .fin .. => true
  | .notanumber, .nan => true
  | .normal, .fin .. => !sub
  | .subnormal, .fin .. => sub
  | _, _ => false

/-- The order of `min` and `max` on numbers: `-0 < +0`. -/
def ltMM (x y : Val) : Bool :=
  match x, y with
  | .fin n1 0 _, .fin n2 0 _ => n1 && !n2
  | _, _ => x.cmp y == some .lt

/-- Modifiers of `min` and `max`: `.NaN` (a NaN operand gives NaN), `.abs`, `.xorsign` (the sign of
a non-NaN result is the XOR of the operands' signs, taken before `.abs`). -/
structure MinMax where
  ftz : Bool := false
  nanOut : Bool := false
  abs : Bool := false
  xorsign : Bool := false
  deriving Repr, DecidableEq, Inhabited

/-- PTX `min` (`isMax = false`) and `max` of two operands, as values; `s1`, `s2` are the sign bits of
the operands' codes (for `.xorsign`). -/
def minmaxV (isMax : Bool) (m : MinMax) (x y : Val) (s1 s2 : Bool) : Val :=
  let x := if m.abs then x.abs else x
  let y := if m.abs then y.abs else y
  let r := match x, y with
    | .nan, .nan => Val.nan
    | .nan, v | v, .nan => if m.nanOut then .nan else v
    | _, _ => if (if isMax then ltMM y x else ltMM x y) then x else y
  match r with
  | .nan => .nan
  | .inf _ => if m.xorsign then .inf (s1 != s2) else r
  | .fin n mm e => if m.xorsign then .fin (s1 != s2) mm e else .fin n mm e

/-! ## Operations on codes -/

/-- The sign bit of the code `x`. -/
@[inline] def signBit (f : Fmt) (x : Nat) : Bool := f.signed && (x >>> (f.pad + f.mbits + f.ebits)) % 2 == 1

def add (f : Fmt) (o : Opts) (x y : Nat) : Nat := pack f (addV f o (input f o.ftz x) (input f o.ftz y))
def sub (f : Fmt) (o : Opts) (x y : Nat) : Nat := pack f (addV f o (input f o.ftz x) (input f o.ftz y).neg)
def mul (f : Fmt) (o : Opts) (x y : Nat) : Nat := pack f (mulV f o (input f o.ftz x) (input f o.ftz y))
def fma (f : Fmt) (o : Opts) (x y z : Nat) : Nat :=
  pack f (fmaV f o (input f o.ftz x) (input f o.ftz y) (input f o.ftz z))
def div (f : Fmt) (o : Opts) (x y : Nat) : Nat := pack f (divV f o (input f o.ftz x) (input f o.ftz y))
/-- `rcp.rnd`: `1 / x` rounded once. -/
def rcp (f : Fmt) (o : Opts) (x : Nat) : Nat := pack f (divV f o (.fin false 1 0) (input f o.ftz x))
def sqrt (f : Fmt) (o : Opts) (x : Nat) : Nat := pack f (sqrtV f o (input f o.ftz x))

/-- `abs` (`.ftz`: a subnormal operand gives a zero). -/
def abs (f : Fmt) (ftz : Bool) (x : Nat) : Nat := pack f (input f ftz x).abs
def neg (f : Fmt) (ftz : Bool) (x : Nat) : Nat := pack f (input f ftz x).neg
/-- `copysign`: `y` with the sign bit of `x` (a bit operation). -/
def copysign (f : Fmt) (x y : Nat) : Nat :=
  let s := pow2 (f.pad + f.mbits + f.ebits)
  y - (if signBit f y then s else 0) + (if signBit f x then s else 0)

/-- `min` / `max` of two codes. -/
def minmax (f : Fmt) (isMax : Bool) (m : MinMax) (x y : Nat) : Nat :=
  pack f (flushIf (minmaxV isMax m (input f m.ftz x) (input f m.ftz y) (signBit f x) (signBit f y)))
where flushIf (v : Val) : Val := if m.ftz then flush f v else v

/-- `min` / `max` of three codes (sm_100; no `.xorsign`). -/
def minmax3 (f : Fmt) (isMax : Bool) (m : MinMax) (x y z : Nat) : Nat :=
  let m := { m with xorsign := false }
  let r := minmaxV isMax m (minmaxV isMax m (input f m.ftz x) (input f m.ftz y) false false)
    (input f m.ftz z) false false
  pack f r

def setp (f : Fmt) (c : Cmp) (ftz : Bool) (x y : Nat) : Bool := cmpV c (input f ftz x) (input f ftz y)
def testp (f : Fmt) (t : TestP) (x : Nat) : Bool := testV f t (decode f x)

/-- `cvt` between float formats. `o.ftz` (PTX `.ftz`) flushes an f32 operand and an f32 result
only. -/
def cvt (src dst : Fmt) (o : Opts) (x : Nat) : Nat :=
  let v := input src (o.ftz && src == f32) x
  pack dst (round dst { o with ftz := o.ftz && dst == f32 } v)

/-- `x` rounded to an integral value of `f` in mode `mode` (`cvt.rni.f32.f32` and the like, the
mode standing for `.rni`, `.rzi`, `.rmi`, `.rpi`). -/
def cvtRoundInt (f : Fmt) (mode : Mode) (ftz : Bool) (x : Nat) : Nat :=
  match input f (ftz && f == f32) x with
  | .fin neg m e =>
    if e ≥ 0 then pack f (.fin neg m e) else pack f (round f { mode } (.fin neg (rq mode neg m e 0) 0))
  | .nan => f.nanCode
  | v => pack f v

/-- `cvt` from float to an integer of `bits` bits, signed or not, in mode `mode` (`.rni`, `.rzi`,
`.rmi`, `.rpi`), clamped to the integer range; NaN gives 0, except from f64 or to a 64-bit integer:
`2^(bits - 1)`. The result is the integer's two's complement code. -/
def cvtF2I (src : Fmt) (bits : Nat) (signed : Bool) (mode : Mode) (ftz : Bool) (x : Nat) : Nat :=
  let hi : Int := if signed then (pow2 (bits - 1) : Int) - 1 else (pow2 bits : Int) - 1
  let lo : Int := if signed then -(pow2 (bits - 1) : Int) else 0
  let z : Int := match input src (ftz && src == f32) x with
    | .nan => if src == f64 || bits == 64 then (pow2 (bits - 1) : Int) else 0
    | .inf neg => if neg then lo else hi
    | .fin neg m e =>
      if m == 0 then 0
      else if (Nat.log2 m : Int) + e ≥ bits then (if neg then lo else hi)
      else let n : Int := rq mode neg m e 0; max lo (min hi (if neg then -n else n))
  if z < 0 then (z + pow2 bits).toNat else z.toNat

/-- `cvt` from an integer of `bits` bits (the low bits of `x`), signed or not, to float. -/
def cvtI2F (bits : Nat) (signed : Bool) (dst : Fmt) (o : Opts) (x : Nat) : Nat :=
  let x := x % pow2 bits
  let v := if signed && x ≥ pow2 (bits - 1) then Val.fin true (pow2 bits - x) 0 else .fin false x 0
  pack dst (round dst { o with ftz := o.ftz && dst == f32 } v)

/-! ## Packed lanes -/

/-- Lane `i` of width `w` of `x` (lane 0 in the low bits). -/
@[inline] def lane (w i x : Nat) : Nat := (x >>> (w * i)) % pow2 w

/-- Two lanes of width `w`, `lo` in the low bits. -/
@[inline] def pack2 (w hi lo : Nat) : Nat := (hi % pow2 w) <<< w + lo % pow2 w

/-! ## Proofs -/

/-- The formats the theorems are about: at least two exponent bits, infinities exactly with the
IEEE NaN encoding. -/
def Fmt.WF (f : Fmt) : Prop := 2 ≤ f.ebits ∧ (f.inf = true ↔ f.nan = .ieee)

theorem formats_wf : f32.WF ∧ f16.WF ∧ bf16.WF ∧ tf32.WF ∧ f64.WF ∧ e4m3.WF ∧ e5m2.WF ∧ e2m1.WF ∧
    e2m3.WF ∧ e3m2.WF ∧ ue8m0.WF ∧ ue4m3.WF ∧ ue5m3.WF := by
  simp [Fmt.WF, f32, f16, bf16, tf32, f64, e4m3, e5m2, e2m1, e2m3, e3m2, ue8m0, ue4m3, ue5m3]

/-- The tail of a remainder `r` of a division by `2 ^ s`. -/
def tailOf (s r : Nat) : Tail :=
  if r = 0 then .exact else if r < 2 ^ (s - 1) then .lo else if r = 2 ^ (s - 1) then .half else .hi

theorem tail_eq (m s : Nat) : tail m s = tailOf s (m % 2 ^ s) := by
  unfold tail tailOf
  by_cases hs : s = 0
  · subst hs; simp [Nat.mod_one]
  · simp only [hs, ite_false, Nat.shiftRight_eq_div_pow, Nat.shiftLeft_eq]
    have hmod : m % 2 ^ s = m % 2 ^ (s - 1) + 2 ^ (s - 1) * (m / 2 ^ (s - 1) % 2) := by
      have e : 2 ^ s = 2 ^ (s - 1) * 2 := by rw [← Nat.pow_succ]; congr 1; omega
      rw [e]; exact Nat.mod_mul
    have hdm := Nat.mod_add_div m (2 ^ (s - 1))
    have hlt := Nat.mod_lt m (Nat.two_pow_pos (s - 1))
    have hpos := Nat.two_pow_pos (s - 1)
    rw [hmod]
    generalize m / 2 ^ (s - 1) = q at *
    generalize m % 2 ^ (s - 1) = low at *
    generalize 2 ^ (s - 1) = H at *
    have hlow : m - q * H = low := by rw [Nat.mul_comm]; omega
    rw [hlow]
    rcases Nat.mod_two_eq_zero_or_one q with h | h <;>
      simp only [h, Nat.mul_zero, Nat.mul_one, Nat.add_zero] <;>
      by_cases hl : low = 0 <;> simp [hl] <;> omega

/-- The order of tails. -/
def Tail.rank : Tail → Nat
  | .exact => 0 | .lo => 1 | .half => 2 | .hi => 3

theorem tailOf_mono (s : Nat) {r1 r2 : Nat} (h : r1 ≤ r2) : (tailOf s r1).rank ≤ (tailOf s r2).rank := by
  unfold tailOf
  repeat' split
  all_goals simp only [Tail.rank]; omega

theorem up_mono (mode : Mode) (neg : Bool) (n : Nat) {t1 t2 : Tail} (h : t1.rank ≤ t2.rank)
    (hu : up mode neg n t1 = true) : up mode neg n t2 = true := by
  cases t1 <;> cases t2 <;> cases mode <;> simp_all [up, Tail.rank]


/-- `m` rounded to a multiple of `2 ^ s`, as the multiple. -/
def rqd (mode : Mode) (neg : Bool) (m s : Nat) : Nat :=
  m / 2 ^ s + if up mode neg (m / 2 ^ s) (tailOf s (m % 2 ^ s)) then 1 else 0

theorem rq_eq {mode : Mode} {neg : Bool} {m : Nat} {e j : Int} (h : e ≤ j) :
    rq mode neg m e j = rqd mode neg m (j - e).toNat := by
  unfold rq rqd
  by_cases hj : j ≤ e
  · have : j = e := by omega
    subst this; simp [tailOf, up, Nat.mod_one]
  · simp only [hj, ite_false, Nat.shiftRight_eq_div_pow, tail_eq]; split <;> simp_all

theorem rqd_exact {mode : Mode} {neg : Bool} {m s : Nat} (hr : m % 2 ^ s = 0) :
    rqd mode neg m s = m / 2 ^ s := by
  simp [rqd, tailOf, hr, up]

theorem rqd_ge (mode : Mode) (neg : Bool) (m s : Nat) : m / 2 ^ s ≤ rqd mode neg m s := by
  unfold rqd; split <;> omega

theorem rqd_le (mode : Mode) (neg : Bool) (m s : Nat) : rqd mode neg m s ≤ m / 2 ^ s + 1 := by
  unfold rqd; split <;> omega

theorem rqd_le_grid {mode : Mode} {neg : Bool} {m s g : Nat} (hG : m ≤ 2 ^ s * g) :
    rqd mode neg m s * 2 ^ s ≤ 2 ^ s * g := by
  have hp := Nat.two_pow_pos s
  have hq : m / 2 ^ s ≤ g := Nat.div_le_of_le_mul hG
  rcases Nat.lt_or_eq_of_le hq with hlt | heq
  · have h1 := rqd_le mode neg m s
    rw [Nat.mul_comm (2 ^ s) g]
    exact Nat.mul_le_mul_right _ (by omega)
  · have hdm := Nat.div_mul_le_self m (2 ^ s)
    rw [heq] at hdm
    have hm : m = 2 ^ s * g := by rw [Nat.mul_comm] at hdm; omega
    have hr : m % 2 ^ s = 0 := by rw [hm]; exact Nat.mul_mod_right _ _
    rw [rqd_exact hr, heq, Nat.mul_comm]; exact Nat.le_refl _

theorem rqd_ge_grid {mode : Mode} {neg : Bool} {m s g : Nat} (hG : 2 ^ s * g ≤ m) :
    2 ^ s * g ≤ rqd mode neg m s * 2 ^ s := by
  have hp := Nat.two_pow_pos s
  have hq : g ≤ m / 2 ^ s := (Nat.le_div_iff_mul_le hp).2 (by rw [Nat.mul_comm]; exact hG)
  rw [Nat.mul_comm]
  exact Nat.mul_le_mul_right _ (Nat.le_trans hq (rqd_ge mode neg m s))

theorem rqd_mono (mode : Mode) (neg : Bool) (s : Nat) {m1 m2 : Nat} (h : m1 ≤ m2) :
    rqd mode neg m1 s ≤ rqd mode neg m2 s := by
  have hq : m1 / 2 ^ s ≤ m2 / 2 ^ s := Nat.div_le_div_right h
  rcases Nat.lt_or_eq_of_le hq with hlt | heq
  · have := rqd_le mode neg m1 s; have := rqd_ge mode neg m2 s; omega
  · have hr : m1 % 2 ^ s ≤ m2 % 2 ^ s := by
      have h1 := Nat.mod_add_div m1 (2 ^ s); have h2 := Nat.mod_add_div m2 (2 ^ s)
      rw [heq] at h1; omega
    have hu := up_mono mode neg (m2 / 2 ^ s) (tailOf_mono s hr)
    unfold rqd; rw [heq]
    split <;> split <;> simp_all

theorem tailOf_scale {s r : Nat} (k : Nat) (hr : r < 2 ^ s) : tailOf (s + k) (r * 2 ^ k) = tailOf s r := by
  have hk := Nat.two_pow_pos k
  by_cases hs : s = 0
  · subst hs; have : r = 0 := by simp at hr; omega
    subst this; simp [tailOf]
  · have e : 2 ^ (s + k - 1) = 2 ^ (s - 1) * 2 ^ k := by rw [← Nat.pow_add]; congr 1; omega
    unfold tailOf
    rw [e]
    have z : r * 2 ^ k = 0 ↔ r = 0 := by constructor <;> intro h <;> simp_all [Nat.mul_eq_zero]
    have l : r * 2 ^ k < 2 ^ (s - 1) * 2 ^ k ↔ r < 2 ^ (s - 1) := Nat.mul_lt_mul_right hk
    have q : r * 2 ^ k = 2 ^ (s - 1) * 2 ^ k ↔ r = 2 ^ (s - 1) :=
      ⟨Nat.eq_of_mul_eq_mul_right hk, fun h => by rw [h]⟩
    simp only [z, l, q]

theorem rqd_scale (mode : Mode) (neg : Bool) (m s k : Nat) :
    rqd mode neg (m * 2 ^ k) (s + k) = rqd mode neg m s := by
  unfold rqd
  have h1 : m * 2 ^ k / 2 ^ (s + k) = m / 2 ^ s := by
    rw [Nat.pow_add, Nat.mul_div_mul_right _ _ (Nat.two_pow_pos k)]
  have h2 : m * 2 ^ k % 2 ^ (s + k) = m % 2 ^ s * 2 ^ k := by rw [Nat.pow_add, Nat.mul_mod_mul_right]
  rw [h1, h2, tailOf_scale k (Nat.mod_lt _ (Nat.two_pow_pos s))]


theorem log2_mul_pow {m : Nat} (hm : m ≠ 0) (k : Nat) : Nat.log2 (m * 2 ^ k) = Nat.log2 m + k := by
  have hmk : m * 2 ^ k ≠ 0 := Nat.mul_ne_zero hm (Nat.pos_iff_ne_zero.mp (Nat.two_pow_pos k))
  apply Nat.le_antisymm
  · have := (Nat.log2_lt hmk).2 (show m * 2 ^ k < 2 ^ (Nat.log2 m + k + 1) by
      rw [show Nat.log2 m + k + 1 = (Nat.log2 m + 1) + k by omega, Nat.pow_add]
      exact Nat.mul_lt_mul_of_pos_right Nat.lt_log2_self (Nat.two_pow_pos k))
    omega
  · exact (Nat.le_log2 hmk).2 (by rw [Nat.pow_add]; exact Nat.mul_le_mul_right _ (Nat.log2_self_le hm))

theorem log2_mono {a b : Nat} (h : a ≤ b) : Nat.log2 a ≤ Nat.log2 b := by
  by_cases ha : a = 0
  · subst ha; simp [Nat.log2_zero]
  · exact (Nat.le_log2 (by omega)).2 (Nat.le_trans (Nat.log2_self_le ha) h)

theorem qexp_scale (f : Fmt) {m : Nat} (hm : m ≠ 0) (e : Int) (k : Nat) :
    qexp f (m * 2 ^ k) e = qexp f m (e + k) := by
  unfold qexp; rw [log2_mul_pow hm]; push_cast; congr 1; omega

theorem rq_zero (mode : Mode) (neg : Bool) (e j : Int) : rq mode neg 0 e j = 0 := by
  unfold rq; split
  · simp
  · simp [tail_eq, tailOf, up]

theorem rq_scale (mode : Mode) (neg : Bool) (m : Nat) (e j : Int) (k : Nat) :
    rq mode neg (m * 2 ^ k) e j = rq mode neg m (e + k) j := by
  by_cases h1 : j ≤ e
  · unfold rq
    simp only [h1, ite_true, show j ≤ e + k by omega, Nat.shiftLeft_eq, Nat.mul_assoc, ← Nat.pow_add]
    congr 2; omega
  · by_cases h2 : j ≤ e + k
    · rw [rq_eq (show e ≤ j by omega)]
      unfold rq; simp only [h2, ite_true]
      have hm : m * 2 ^ k = m * 2 ^ (e + k - j).toNat * 2 ^ (j - e).toNat := by
        rw [Nat.mul_assoc, ← Nat.pow_add]; congr 2; omega
      rw [hm, rqd_exact (by simp), Nat.mul_div_cancel _ (Nat.two_pow_pos _), Nat.shiftLeft_eq]
    · rw [rq_eq (show e ≤ j by omega), rq_eq (show e + k ≤ j by omega)]
      have : (j - e).toNat = (j - (e + k)).toNat + k := by omega
      rw [this, rqd_scale]

/-- The magnitude `round` gives `m * 2^e` (before overflow), in units of `2 ^ c`. -/
def rmag (f : Fmt) (mode : Mode) (neg : Bool) (m : Nat) (e c : Int) : Nat :=
  rq mode neg m e (qexp f m e) * 2 ^ (qexp f m e - c).toNat

theorem rmag_scale (f : Fmt) (mode : Mode) (neg : Bool) (m : Nat) (e c : Int) (k : Nat) :
    rmag f mode neg (m * 2 ^ k) e c = rmag f mode neg m (e + k) c := by
  by_cases hm : m = 0
  · subst hm; simp [rmag, rq_zero]
  · unfold rmag; rw [qexp_scale f hm, rq_scale]

theorem qexp_ge (f : Fmt) (m : Nat) (e : Int) : f.qmin ≤ qexp f m e := Int.le_max_right _ _

/-- Rounding magnitudes is monotone, on magnitudes in units of `2 ^ c`, `c ≤ qmin`. -/
theorem rmag_mono_at (f : Fmt) (mode : Mode) (neg : Bool) {c : Int} (hc : c ≤ f.qmin) {m1 m2 : Nat}
    (h : m1 ≤ m2) : rmag f mode neg m1 c c ≤ rmag f mode neg m2 c c := by
  by_cases h1 : m1 = 0
  · subst h1; simp [rmag, rq_zero]
  have h2 : m2 ≠ 0 := by omega
  unfold rmag
  have hq1 := qexp_ge f m1 c
  have hq2 := qexp_ge f m2 c
  rw [rq_eq (by omega : c ≤ qexp f m1 c), rq_eq (by omega : c ≤ qexp f m2 c)]
  have hl := log2_mono h
  have hd1 : qexp f m1 c = max ((Nat.log2 m1 : Int) + c - f.mbits) f.qmin := rfl
  have hd2 : qexp f m2 c = max ((Nat.log2 m2 : Int) + c - f.mbits) f.qmin := rfl
  generalize hs1 : (qexp f m1 c - c).toNat = s1
  generalize hs2 : (qexp f m2 c - c).toNat = s2
  have hle : s1 ≤ s2 := by omega
  rcases Nat.lt_or_eq_of_le hle with hlt | heq
  · have hb : s2 + f.mbits = Nat.log2 m2 := by omega
    have hG2 : 2 ^ (s2 + f.mbits) ≤ m2 := by rw [hb]; exact Nat.log2_self_le h2
    have hG1 : m1 ≤ 2 ^ (s2 + f.mbits) := by
      have : Nat.log2 m1 < s2 + f.mbits := by omega
      exact Nat.le_of_lt (Nat.lt_of_lt_of_le Nat.lt_log2_self (Nat.pow_le_pow_right (by decide) this))
    have e1 : 2 ^ (s2 + f.mbits) = 2 ^ s1 * 2 ^ (s2 + f.mbits - s1) := by
      rw [← Nat.pow_add]; congr 1; omega
    have e2 : 2 ^ (s2 + f.mbits) = 2 ^ s2 * 2 ^ f.mbits := Nat.pow_add ..
    have r1 := rqd_le_grid (mode := mode) (neg := neg) (s := s1) (g := 2 ^ (s2 + f.mbits - s1))
      (by rw [← e1]; exact hG1)
    have r2 := rqd_ge_grid (mode := mode) (neg := neg) (s := s2) (g := 2 ^ f.mbits) (by rw [← e2]; exact hG2)
    rw [← e1] at r1; rw [← e2] at r2
    omega
  · subst heq; exact Nat.mul_le_mul_right _ (rqd_mono mode neg s1 h)

/-- **Rounding is monotone** (in every mode, for either sign, before overflow): magnitudes
`m1 * 2^e1 ≤ m2 * 2^e2` round to magnitudes in the same order (all in units of `2 ^ c`). -/
theorem rmag_mono (f : Fmt) (mode : Mode) (neg : Bool) {c : Int} (hc : c ≤ f.qmin) {m1 m2 : Nat}
    {e1 e2 : Int} (h1 : c ≤ e1) (h2 : c ≤ e2) (h : m1 * 2 ^ (e1 - c).toNat ≤ m2 * 2 ^ (e2 - c).toNat) :
    rmag f mode neg m1 e1 c ≤ rmag f mode neg m2 e2 c := by
  have k1 := rmag_scale f mode neg m1 c c (e1 - c).toNat
  have k2 := rmag_scale f mode neg m2 c c (e2 - c).toNat
  rw [show c + ((e1 - c).toNat : Int) = e1 by omega] at k1
  rw [show c + ((e2 - c).toNat : Int) = e2 by omega] at k2
  rw [← k1, ← k2]
  exact rmag_mono_at f mode neg hc h

/-- **Rounding a representable magnitude gives it back** (every mode, before overflow): a multiple
`N * 2^t` (in units of `2 ^ c`) with `N < 2 ^ prec` and `2^(c + t)` at least the least quantum. -/
theorem rmag_exact (f : Fmt) (mode : Mode) (neg : Bool) {c : Int} (hc : c ≤ f.qmin) {m N t : Nat}
    (hN : N < 2 ^ f.prec)
    (ht : f.qmin ≤ c + t) (hm : m = N * 2 ^ t) : rmag f mode neg m c c = m := by
  by_cases h0 : m = 0
  · subst h0; simp [rmag, rq_zero]
  unfold rmag
  have hq := qexp_ge f m c
  rw [rq_eq (by omega : c ≤ qexp f m c)]
  have hlt : Nat.log2 m < f.prec + t := by
    apply (Nat.log2_lt h0).2
    rw [hm, Nat.pow_add]; exact Nat.mul_lt_mul_of_pos_right hN (Nat.two_pow_pos t)
  have hdq : qexp f m c = max ((Nat.log2 m : Int) + c - f.mbits) f.qmin := rfl
  have hs : (qexp f m c - c).toNat ≤ t := by simp only [Fmt.prec] at hlt; omega
  have hd : 2 ^ (qexp f m c - c).toNat ∣ m :=
    Nat.dvd_trans (Nat.pow_dvd_pow 2 hs) (hm ▸ Nat.dvd_mul_left _ _)
  rw [rqd_exact (Nat.mod_eq_zero_of_dvd hd)]
  exact Nat.div_mul_cancel hd


/-- In any mode, `rqd` is the multiple of `2 ^ s` just below `m` or just above. -/
theorem rqd_dist (mode : Mode) (neg : Bool) (m s : Nat) :
    rqd mode neg m s * 2 ^ s - m ≤ 2 ^ s ∧ m - rqd mode neg m s * 2 ^ s ≤ 2 ^ s := by
  have h1 := rqd_ge mode neg m s
  have h2 := rqd_le mode neg m s
  have hd := Nat.div_mul_le_self m (2 ^ s)
  have hl := Nat.lt_div_mul_add (a := m) (Nat.two_pow_pos s)
  have a1 : m / 2 ^ s * 2 ^ s ≤ rqd mode neg m s * 2 ^ s := Nat.mul_le_mul_right _ h1
  have a2 : rqd mode neg m s * 2 ^ s ≤ (m / 2 ^ s + 1) * 2 ^ s := Nat.mul_le_mul_right _ h2
  rw [Nat.add_mul, Nat.one_mul] at a2
  omega

theorem tailOf_lo {s r : Nat} (h : tailOf s r = .lo) : r < 2 ^ (s - 1) := by
  unfold tailOf at h; repeat' split at h
  all_goals first | contradiction | assumption

theorem tailOf_half {s r : Nat} (h : tailOf s r = .half) : r = 2 ^ (s - 1) := by
  unfold tailOf at h; repeat' split at h
  all_goals first | contradiction | assumption

theorem tailOf_hi {s r : Nat} (h : tailOf s r = .hi) : 2 ^ (s - 1) < r := by
  unfold tailOf at h; repeat' split at h
  all_goals first | contradiction | omega

theorem tailOf_exact {s r : Nat} (h : tailOf s r = .exact) : r = 0 := by
  unfold tailOf at h; repeat' split at h
  all_goals first | contradiction | assumption

/-- In `rn` and `rna`, `rqd` is a nearest multiple of `2 ^ s`: at most half of `2 ^ s` away. -/
theorem rqd_near (mode : Mode) (neg : Bool) (m s : Nat) (hmode : mode = .rn ∨ mode = .rna) :
    2 * (rqd mode neg m s * 2 ^ s - m) ≤ 2 ^ s ∧ 2 * (m - rqd mode neg m s * 2 ^ s) ≤ 2 ^ s := by
  have hdm := Nat.mod_add_div m (2 ^ s)
  have hlt := Nat.mod_lt m (Nat.two_pow_pos s)
  by_cases hs : s = 0
  · subst hs; rw [rqd_exact (Nat.mod_one m)]; simp
  have e : 2 ^ s = 2 * 2 ^ (s - 1) := by rw [← Nat.pow_succ']; congr 1; omega
  -- stays at the multiple below with a remainder of at most half, or goes up with at least half
  have key : (rqd mode neg m s = m / 2 ^ s ∧ 2 * (m % 2 ^ s) ≤ 2 ^ s) ∨
      (rqd mode neg m s = m / 2 ^ s + 1 ∧ 2 ^ s ≤ 2 * (m % 2 ^ s)) := by
    unfold rqd
    generalize ht : tailOf s (m % 2 ^ s) = t
    cases t
    · have := tailOf_exact ht; left; simp [up]; omega
    · have := tailOf_lo ht; left; rcases hmode with rfl | rfl <;> simp [up] <;> omega
    · have := tailOf_half ht; by_cases hu : up mode neg (m / 2 ^ s) .half = true
      · right; simp [hu]; omega
      · left; simp [hu]; omega
    · have := tailOf_hi ht; right; rcases hmode with rfl | rfl <;> simp [up] <;> omega
  rw [Nat.mul_comm (2 ^ s) (m / 2 ^ s)] at hdm
  rcases key with ⟨h1, h2⟩ | ⟨h1, h2⟩ <;> rw [h1]
  · omega
  · rw [Nat.add_mul, Nat.one_mul]; omega

/-- **The standard error bound** in `rn` and `rna`: a magnitude `m` (in units of `2 ^ c`) of at
least `2 ^ emin` rounds within `2 ^ -prec * m`, the unit roundoff `u = 2 ^ -prec` times it. -/
theorem rmag_error_near (f : Fmt) (mode : Mode) (neg : Bool) (hmode : mode = .rn ∨ mode = .rna)
    {c : Int} (hc : c ≤ f.qmin) {m : Nat} (hn : f.emin ≤ (Nat.log2 m : Int) + c) :
    2 ^ f.prec * (rmag f mode neg m c c - m) ≤ m ∧ 2 ^ f.prec * (m - rmag f mode neg m c c) ≤ m := by
  by_cases hm : m = 0
  · subst hm; simp [rmag, rq_zero]
  unfold rmag
  have hq := qexp_ge f m c
  rw [rq_eq (by omega : c ≤ qexp f m c)]
  have hdq : qexp f m c = max ((Nat.log2 m : Int) + c - f.mbits) f.qmin := rfl
  have hs : (qexp f m c - c).toNat + f.mbits = Nat.log2 m := by simp only [Fmt.qmin] at hdq hc; omega
  have hb : 2 ^ (qexp f m c - c).toNat * 2 ^ f.mbits ≤ m := by rw [← Nat.pow_add, hs]; exact Nat.log2_self_le hm
  have ⟨n1, n2⟩ := rqd_near mode neg m (qexp f m c - c).toNat hmode
  generalize rqd mode neg m (qexp f m c - c).toNat * 2 ^ (qexp f m c - c).toNat = R at *
  generalize 2 ^ (qexp f m c - c).toNat = P at *
  have e : 2 ^ f.prec = 2 ^ f.mbits * 2 := by simp [Fmt.prec, Nat.pow_succ]
  rw [e, Nat.mul_assoc, Nat.mul_assoc]
  constructor
  · exact Nat.le_trans (Nat.mul_le_mul_left _ n1) (by rw [Nat.mul_comm]; exact hb)
  · exact Nat.le_trans (Nat.mul_le_mul_left _ n2) (by rw [Nat.mul_comm]; exact hb)

/-- The error bound in the directed modes: within `2 ^ (1 - prec) * m`. -/
theorem rmag_error (f : Fmt) (mode : Mode) (neg : Bool) {c : Int} (hc : c ≤ f.qmin) {m : Nat}
    (hn : f.emin ≤ (Nat.log2 m : Int) + c) :
    2 ^ f.mbits * (rmag f mode neg m c c - m) ≤ m ∧ 2 ^ f.mbits * (m - rmag f mode neg m c c) ≤ m := by
  by_cases hm : m = 0
  · subst hm; simp [rmag, rq_zero]
  unfold rmag
  have hq := qexp_ge f m c
  rw [rq_eq (by omega : c ≤ qexp f m c)]
  have hdq : qexp f m c = max ((Nat.log2 m : Int) + c - f.mbits) f.qmin := rfl
  have hs : (qexp f m c - c).toNat + f.mbits = Nat.log2 m := by simp only [Fmt.qmin] at hdq hc; omega
  have hb : 2 ^ (qexp f m c - c).toNat * 2 ^ f.mbits ≤ m := by rw [← Nat.pow_add, hs]; exact Nat.log2_self_le hm
  have ⟨n1, n2⟩ := rqd_dist mode neg m (qexp f m c - c).toNat
  generalize rqd mode neg m (qexp f m c - c).toNat * 2 ^ (qexp f m c - c).toNat = R at *
  generalize 2 ^ (qexp f m c - c).toNat = P at *
  constructor
  · exact Nat.le_trans (Nat.mul_le_mul_left _ n1) (by rw [Nat.mul_comm]; exact hb)
  · exact Nat.le_trans (Nat.mul_le_mul_left _ n2) (by rw [Nat.mul_comm]; exact hb)



theorem log2_two_pow_add {m a : Nat} (h : a < 2 ^ m) : Nat.log2 (a + 2 ^ m) = m := by
  have hne : a + 2 ^ m ≠ 0 := by have := Nat.two_pow_pos m; omega
  apply Nat.le_antisymm
  · have := (Nat.log2_lt hne).2 (show a + 2 ^ m < 2 ^ (m + 1) by rw [Nat.pow_succ]; omega)
    omega
  · exact (Nat.le_log2 hne).2 (by omega)

/-- A code without padding bits set, below `2 ^ width`, is its sign, exponent field and mantissa
field. -/
theorem code_split (f : Fmt) (x : Nat) (hx : x < 2 ^ f.width) (hp : x % 2 ^ f.pad = 0) :
    x = ((if f.signed && (x >>> f.pad >>> (f.mbits + f.ebits)) % 2 == 1 then 2 ^ (f.ebits + f.mbits) else 0) +
      (x >>> f.pad >>> f.mbits) % 2 ^ f.ebits * 2 ^ f.mbits + (x >>> f.pad) % 2 ^ f.mbits) * 2 ^ f.pad := by
  simp only [Nat.shiftRight_eq_div_pow]
  have hy : x = x / 2 ^ f.pad * 2 ^ f.pad := by
    have := Nat.mod_add_div x (2 ^ f.pad); rw [hp, Nat.mul_comm] at this; omega
  generalize hY : x / 2 ^ f.pad = y
  rw [hY] at hy
  have h1 := Nat.mod_add_div y (2 ^ (f.mbits + f.ebits))
  have h2 : y % 2 ^ (f.mbits + f.ebits) = y % 2 ^ f.mbits + 2 ^ f.mbits * (y / 2 ^ f.mbits % 2 ^ f.ebits) := by
    rw [Nat.pow_add]; exact Nat.mod_mul
  have hyw : y < 2 ^ (f.mbits + f.ebits) * 2 ^ (if f.signed then 1 else 0) := by
    have : x < 2 ^ (f.mbits + f.ebits) * 2 ^ (if f.signed then 1 else 0) * 2 ^ f.pad := by
      rw [← Nat.pow_add, ← Nat.pow_add]
      have e : f.mbits + f.ebits + (if f.signed then 1 else 0) + f.pad = f.width := by
        unfold Fmt.width; generalize (if f.signed then 1 else 0) = sb; omega
      rw [e]; exact hx
    rw [hy] at this; exact Nat.lt_of_mul_lt_mul_right this
  rw [hy]; congr 1
  rw [Nat.mul_comm (y / 2 ^ f.mbits % 2 ^ f.ebits), show f.ebits + f.mbits = f.mbits + f.ebits from Nat.add_comm ..]
  cases hsg : f.signed
  · simp only [hsg, Bool.false_eq_true, ↓reduceIte, Nat.pow_zero, Nat.mul_one] at hyw
    have h0 : y / 2 ^ (f.mbits + f.ebits) = 0 := Nat.div_eq_of_lt hyw
    rw [h0] at h1 ⊢; simp; omega
  · simp only [hsg, ↓reduceIte, Nat.pow_one] at hyw
    have hs : y / 2 ^ (f.mbits + f.ebits) < 2 := Nat.div_lt_of_lt_mul hyw
    generalize y / 2 ^ (f.mbits + f.ebits) = q at *
    have hq : q = 0 ∨ q = 1 := by omega
    rcases hq with h | h <;> rw [h] at h1 ⊢ <;> simp <;> omega


theorem magCode_sub (f : Fmt) {mant : Nat} (hm : mant < 2 ^ f.mbits) (hs : f.sub = true) :
    magCode f mant f.qmin = mant := by
  unfold magCode
  by_cases h0 : mant = 0
  · simp [h0]
  · have hl : Nat.log2 mant < f.mbits := (Nat.log2_lt h0).2 hm
    have : (Nat.log2 mant : Int) + f.qmin < f.emin := by simp only [Fmt.qmin]; omega
    simp [h0, hs, this, shiftTo]

theorem magCode_norm (f : Fmt) {mant fld : Nat} (hm : mant < 2 ^ f.mbits) (hf : f.sub = true → 1 ≤ fld) :
    magCode f (mant + pow2 f.mbits) ((fld : Int) - f.bias - f.mbits) = (fld <<< f.mbits) + mant := by
  unfold magCode
  rw [pow2_eq] at *
  have h0 : mant + 2 ^ f.mbits ≠ 0 := by have := Nat.two_pow_pos f.mbits; omega
  rw [log2_two_pow_add hm]
  have hL : ¬ (f.sub = true ∧ (f.mbits : Int) + (fld - f.bias - f.mbits) < f.emin) := by
    intro ⟨hs, h⟩; have := hf hs; simp only [Fmt.emin, hs, ite_true] at h; omega
  simp only [h0, ite_false, Bool.and_eq_true, decide_eq_true_eq, hL, shiftTo]
  have e1 : ((f.mbits : Int) + (fld - f.bias - f.mbits) - f.emin + (if f.sub = true then 1 else 0)).toNat = fld := by
    simp only [Fmt.emin]; split <;> omega
  have e2 : (f.mbits : Int) + (fld - f.bias - f.mbits) - f.mbits ≤ fld - f.bias - f.mbits := by omega
  have e3 : ((fld : Int) - f.bias - f.mbits - ((f.mbits : Int) + (fld - f.bias - f.mbits) - f.mbits)).toNat = 0 := by omega
  rw [e1]; simp only [e2, ↓reduceIte]; rw [e3]
  simp

/-- **Decoding then packing** gives back every code (below `2 ^ width`, padding bits zero) that is
not a NaN. -/
theorem pack_decode (f : Fmt) {x : Nat} (hx : x < 2 ^ f.width) (hp : x % 2 ^ f.pad = 0)
    (hn : decode f x ≠ .nan) : pack f (decode f x) = x := by
  have hsplit := code_split f x hx hp
  have hmlt : (x >>> f.pad) % 2 ^ f.mbits < 2 ^ f.mbits := Nat.mod_lt _ (Nat.two_pow_pos _)
  have hflt : (x >>> f.pad >>> f.mbits) % 2 ^ f.ebits < 2 ^ f.ebits := Nat.mod_lt _ (Nat.two_pow_pos _)
  unfold decode at hn ⊢
  simp only [pow2_eq] at hn ⊢
  generalize (x >>> f.pad) % 2 ^ f.mbits = mant at *
  generalize (x >>> f.pad >>> f.mbits) % 2 ^ f.ebits = fld at *
  generalize isNaNField f fld mant = isN at *
  generalize ((x >>> f.pad >>> (f.mbits + f.ebits)) % 2 == 1) = sb at *
  cases isN
  · simp only [Bool.false_eq_true, ite_false] at hn ⊢
    by_cases hi : (fld + 1 == 2 ^ f.ebits && f.inf && mant == 0) = true
    · simp only [hi, ite_true]
      simp only [Bool.and_eq_true, beq_iff_eq] at hi
      obtain ⟨⟨htop, hfi⟩, hm0⟩ := hi
      simp only [pack, hfi, ite_true, Fmt.code, pow2_eq, Nat.shiftLeft_eq]
      rw [hsplit, hm0]
      have : fld = 2 ^ f.ebits - 1 := by omega
      rw [this]; cases f.signed <;> simp
    · simp only [hi, Bool.false_eq_true, ite_false]
      by_cases hs : (f.sub && fld == 0) = true
      · simp only [hs, ite_true]
        simp only [Bool.and_eq_true, beq_iff_eq] at hs
        simp only [pack, Fmt.code, pow2_eq, magCode_sub f hmlt hs.1, Nat.shiftLeft_eq]
        rw [hsplit, hs.2]; cases f.signed <;> simp
      · simp only [hs, Bool.false_eq_true, ite_false]
        simp only [pack, Fmt.code]
        rw [← pow2_eq, magCode_norm f hmlt (by intro h; simp [h] at hs; omega), pow2_eq,
          Nat.shiftLeft_eq, Nat.shiftLeft_eq]
        rw [hsplit]; cases f.signed <;> simp [Nat.add_assoc]
  · simp at hn



theorem post_plain (md : Mode) (v : Val) : post { mode := md } v = v := by
  unfold post; cases v <;> simp
  split <;> simp

theorem clampIn_plain (md : Mode) (v : Val) : clampIn { mode := md } v = v := by
  simp [clampIn]

theorem maxCode_inf (f : Fmt) (h : f.inf = true) : f.maxCode = 2 ^ f.ebits * 2 ^ f.mbits - 1 - 2 ^ f.mbits := by
  simp [Fmt.maxCode, h, pow2_eq, Nat.pow_add]

theorem maxCode_ones (f : Fmt) (hi : f.inf = false) (hn : f.nan = .ones) :
    f.maxCode = 2 ^ f.ebits * 2 ^ f.mbits - 1 - 1 := by
  simp [Fmt.maxCode, hi, hn, pow2_eq, Nat.pow_add]

theorem maxCode_none (f : Fmt) (hi : f.inf = false) (hn : f.nan = .none) :
    f.maxCode = 2 ^ f.ebits * 2 ^ f.mbits - 1 := by
  simp [Fmt.maxCode, hi, hn, pow2_eq, Nat.pow_add]

/-- A finite code's magnitude fields are at most the greatest finite value's. -/
theorem mag_le_max (f : Fmt) (hf : f.WF) {fld mant : Nat} (hfl : fld < 2 ^ f.ebits) (hm : mant < 2 ^ f.mbits)
    (hn : isNaNField f fld mant = false) (hi : (fld + 1 == 2 ^ f.ebits && f.inf && mant == 0) = false) :
    fld * 2 ^ f.mbits + mant ≤ f.maxCode := by
  obtain ⟨he, hinf⟩ := hf
  unfold isNaNField at hn
  simp only [pow2_eq] at hn
  have hm1 := Nat.two_pow_pos f.mbits
  have h4 : 4 ≤ 2 ^ f.ebits := by
    have := Nat.pow_le_pow_right (show 0 < 2 by decide) he; simpa using this
  have hfle : fld ≤ 2 ^ f.ebits - 1 := by omega
  have k1 : fld * 2 ^ f.mbits ≤ (2 ^ f.ebits - 1) * 2 ^ f.mbits := Nat.mul_le_mul_right _ hfle
  rw [Nat.sub_mul, Nat.one_mul] at k1
  have k0 : 4 * 2 ^ f.mbits ≤ 2 ^ f.ebits * 2 ^ f.mbits := Nat.mul_le_mul_right _ h4
  cases hnan : f.nan <;> simp only [hnan] at hn hinf
  · -- ieee: infinities, the top field is NaN or infinite
    have hfi : f.inf = true := hinf.mpr trivial
    rw [maxCode_inf f hfi]
    simp only [hfi, Bool.and_true, Bool.and_eq_false_iff, bne_eq_false_iff_eq, beq_eq_false_iff_ne] at hn hi
    have htop : fld + 1 ≠ 2 ^ f.ebits := by
      intro h; rcases hn with hn | hn <;> rcases hi with hi | hi <;> simp_all
    have k2 : fld * 2 ^ f.mbits ≤ (2 ^ f.ebits - 2) * 2 ^ f.mbits := Nat.mul_le_mul_right _ (by omega)
    rw [Nat.sub_mul] at k2
    omega
  · -- ones: no infinities, only both fields all ones are NaN
    have hfi : f.inf = false := by cases h : f.inf <;> simp_all
    rw [maxCode_ones f hfi hnan]
    simp only [Bool.and_eq_false_iff, beq_eq_false_iff_ne] at hn
    by_cases ht : fld + 1 = 2 ^ f.ebits
    · have : mant + 1 ≠ 2 ^ f.mbits := by rcases hn with hn | hn <;> simp_all
      have : fld = 2 ^ f.ebits - 1 := by omega
      subst this; omega
    · have k2 : fld * 2 ^ f.mbits ≤ (2 ^ f.ebits - 2) * 2 ^ f.mbits := Nat.mul_le_mul_right _ (by omega)
      rw [Nat.sub_mul] at k2
      omega
  · have hfi : f.inf = false := by cases h : f.inf <;> simp_all
    rw [maxCode_none f hfi hnan]
    omega


theorem maxCode_ge (f : Fmt) (hf : f.WF) : 2 * 2 ^ f.mbits ≤ f.maxCode := by
  obtain ⟨he, hinf⟩ := hf
  have hm1 := Nat.two_pow_pos f.mbits
  have h4 : 4 ≤ 2 ^ f.ebits := by
    have := Nat.pow_le_pow_right (show 0 < 2 by decide) he; simpa using this
  have k0 : 4 * 2 ^ f.mbits ≤ 2 ^ f.ebits * 2 ^ f.mbits := Nat.mul_le_mul_right _ h4
  cases hi : f.inf
  · cases hnan : f.nan
    · simp_all
    · rw [maxCode_ones f hi hnan]; omega
    · rw [maxCode_none f hi hnan]; omega
  · rw [maxCode_inf f hi]; omega

theorem over_sub (f : Fmt) (hf : f.WF) (hs : f.sub = true) (n : Nat) : over f n f.qmin = false := by
  have h2 : 2 ≤ f.maxCode / 2 ^ f.mbits :=
    (Nat.le_div_iff_mul_le (Nat.two_pow_pos _)).2 (maxCode_ge f hf)
  have : f.qmin < f.qtop := by
    simp only [Fmt.qmin, Fmt.qtop, Fmt.emax, Fmt.emin, hs, ite_true, Nat.shiftRight_eq_div_pow]; omega
  simp [over, this]

theorem over_norm (f : Fmt) {fld mant : Nat} (hle : fld * 2 ^ f.mbits + mant ≤ f.maxCode) :
    over f (mant + pow2 f.mbits) ((fld : Int) - f.bias - f.mbits) = false := by
  have hp := Nat.two_pow_pos f.mbits
  have hq : fld ≤ f.maxCode / 2 ^ f.mbits := by
    apply (Nat.le_div_iff_mul_le hp).2; omega
  have hd := Nat.mod_add_div f.maxCode (2 ^ f.mbits)
  unfold over
  simp only [Fmt.qtop, Fmt.emax, Fmt.maxM, Nat.shiftRight_eq_div_pow, pow2_eq]
  generalize hT : f.maxCode / 2 ^ f.mbits = T at *
  split
  · rfl
  · rename_i hge
    have heq : fld = T := by omega
    have h0 : ((fld : Int) - f.bias - f.mbits - ((T : Int) - f.bias - f.mbits)).toNat = 0 := by omega
    rw [h0]
    have : mant ≤ f.maxCode % 2 ^ f.mbits := by
      rw [← heq] at hd; rw [Nat.mul_comm] at hd; omega
    simp [Fmt.prec]; omega

theorem rq_self (mode : Mode) (neg : Bool) (m : Nat) (e : Int) : rq mode neg m e e = m := by
  simp [rq]

theorem roundFin_plain (f : Fmt) (md : Mode) (neg : Bool) {M : Nat} {E : Int} (hM : M ≠ 0)
    (hq : qexp f M E = E) (hcl : (!f.sub && E == f.qmin && M < pow2 f.mbits) = false) (ho : over f M E = false) :
    roundFin f { mode := md } neg M E = .fin (neg && f.signed) M E := by
  unfold roundFin
  simp only [hM, ite_false, Bool.false_and, Bool.false_eq_true, hq, rq_self]
  simp only [hcl, ho, Bool.false_eq_true, ite_false, post_plain]

/-- **Rounding a value of the format gives it back** in every mode: the value of a code that is not
a NaN rounds to a value with the same code. -/
theorem pack_round_decode (f : Fmt) (hf : f.WF) (md : Mode) {x : Nat} (hn : decode f x ≠ .nan) :
    pack f (round f { mode := md } (decode f x)) = pack f (decode f x) := by
  have hmlt : (x >>> f.pad) % 2 ^ f.mbits < 2 ^ f.mbits := Nat.mod_lt _ (Nat.two_pow_pos _)
  have hflt : (x >>> f.pad >>> f.mbits) % 2 ^ f.ebits < 2 ^ f.ebits := Nat.mod_lt _ (Nat.two_pow_pos _)
  unfold decode at hn ⊢
  simp only [pow2_eq] at hn ⊢
  generalize (x >>> f.pad) % 2 ^ f.mbits = mant at *
  generalize (x >>> f.pad >>> f.mbits) % 2 ^ f.ebits = fld at *
  generalize hN : isNaNField f fld mant = isN at *
  generalize ((x >>> f.pad >>> (f.mbits + f.ebits)) % 2 == 1) = sb at *
  have hneg : ((f.signed && sb) && f.signed) = (f.signed && sb) := by cases f.signed <;> simp
  cases isN
  · simp only [Bool.false_eq_true, ite_false] at hn ⊢
    by_cases hi : (fld + 1 == 2 ^ f.ebits && f.inf && mant == 0) = true
    · simp only [hi, ite_true]
      have hfi : f.inf = true := by simp only [Bool.and_eq_true] at hi; exact hi.1.2
      simp [round, clampIn_plain, roundCore, beyond, hfi, hneg, post_plain]
    · simp only [hi, Bool.false_eq_true, ite_false]
      by_cases hs : (f.sub && fld == 0) = true
      · simp only [hs, ite_true]
        simp only [Bool.and_eq_true, beq_iff_eq] at hs
        by_cases h0 : mant = 0
        · subst h0; simp [round, clampIn_plain, roundCore, roundFin, zero, hs.1, post_plain, pack, magCode, hneg]
        · have hq : qexp f mant f.qmin = f.qmin := by
            have hl : Nat.log2 mant < f.mbits := (Nat.log2_lt h0).2 hmlt
            unfold qexp; omega
          rw [round, clampIn_plain, roundCore, roundFin_plain f md _ h0 hq (by simp [hs.1]) (over_sub f hf hs.1 _), hneg]
      · simp only [hs, Bool.false_eq_true, ite_false]
        have hM : mant + 2 ^ f.mbits ≠ 0 := by have := Nat.two_pow_pos f.mbits; omega
        have hq : qexp f (mant + 2 ^ f.mbits) ((fld : Int) - f.bias - f.mbits) = (fld : Int) - f.bias - f.mbits := by
          unfold qexp; rw [log2_two_pow_add hmlt]
          simp only [Fmt.qmin, Fmt.emin]
          simp only [Bool.and_eq_true, beq_iff_eq, not_and] at hs
          split <;> rename_i hsub
          · have := hs hsub; omega
          · omega
        have hle := mag_le_max f hf hflt hmlt hN (by simpa using hi)
        have hcl : (!f.sub && ((fld : Int) - f.bias - f.mbits) == f.qmin && mant + 2 ^ f.mbits < pow2 f.mbits) = false := by
          simp [pow2_eq]
        have ho := over_norm f hle
        rw [pow2_eq] at ho
        rw [round, clampIn_plain, roundCore, roundFin_plain f md _ hM hq hcl ho, hneg]
  · simp at hn

/-- **Decode then encode** gives back every code (below `2 ^ width`, padding bits zero) that is not
a NaN, in every format the model is for. -/
theorem encode_decode (f : Fmt) (hf : f.WF) {x : Nat} (hx : x < 2 ^ f.width) (hp : x % 2 ^ f.pad = 0)
    (hn : decode f x ≠ .nan) : encode f (decode f x) = x := by
  rw [encode, pack_round_decode f hf .rn hn, pack_decode f hx hp hn]


/-- Below overflow, without `.ftz`, and not below `2 ^ emin` in a format without subnormals,
`roundFin` gives `rq` at the quantum `qexp` (whose magnitude is `rmag`), before `.pzo` (`.relu` and
`.sat` apply before `roundFin`, `clampIn`). -/
theorem roundFin_eq (f : Fmt) (o : Opts) (neg : Bool) {m : Nat} {e : Int} (hm : m ≠ 0) (hftz : o.ftz = false)
    (hcl : (!f.sub && qexp f m e == f.qmin && rq o.mode (neg && f.signed) m e (qexp f m e) < pow2 f.mbits) = false)
    (ho : over f (rq o.mode (neg && f.signed) m e (qexp f m e)) (qexp f m e) = false) :
    roundFin f o neg m e =
      post o (.fin (neg && f.signed) (rq o.mode (neg && f.signed) m e (qexp f m e)) (qexp f m e)) := by
  unfold roundFin
  simp only [hm, ite_false, hftz, Bool.false_and, Bool.false_eq_true, hcl, ho]

end KV.Fp
