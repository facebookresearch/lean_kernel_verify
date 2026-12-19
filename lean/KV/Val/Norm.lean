/-
Copyright (c) Meta Platforms, Inc. and affiliates.

This source code is licensed under the MIT license found in the
LICENSE file in the root directory of this source tree.
-/

import KV.Val.Poly
import Std.Data.HashMap

/-!
The equivalence checker of spec E1: whether two real-valued expressions are equal as functions.
`checkEq g a b` normalizes every node of the expression graph `g` (lean/KV/Val/Real.lean) once,
in order, then compares the normal forms of nodes `a` and `b`; `checkPairs` compares many pairs
after one normalization. `checkEq_sound` (lean/KV/Val/Sound.lean) proves that `equal` means equal
values in every `ExpField`, the reals among them, for all values of the atoms.

## Normal form

A node's normal form is a polynomial (`Poly`, lean/KV/Val/Poly.lean): a sorted sum of terms
`c · Π xᵢ ^ kᵢ · E(P)`, `c` rational, `E(P) = exp P` with the exponent `P` a sorted polynomial
over atom powers, so `E(P) · E(Q) = E(P + Q)` adds exponents. Odd atom ids are positive atoms:
they, like `E(P)`, may have negative powers. An atom is an entry of the atom table (`St`, a
`Key` per atom, hash-consed by its normalized arguments):

* positive: `pos i` (a positive atom of the expression), `logNat n` (`log (n + 2)`), `expo e` (an
  exponential factor inside an exponent), `invPos p` (`p⁻¹` of a positive `p`);
* any sign: `real i` (a real atom of the expression), `inv p` (`p⁻¹`), `log p`, `logPos p`,
  `logOf x` (`log` of a positive atom), `max ps`, `min ps`, `guard c p` (`if c then p else 0`).

The rules (each proved in Sound.lean):

* `+`, `-`, `*`: polynomial arithmetic.
* `p⁻¹`: of a single term, atom by atom (`(a · b)⁻¹ = a⁻¹ · b⁻¹` holds with `0⁻¹ = 0`): a positive
  atom gets a negative power, the atom of `q⁻¹` gives `q` back, another atom `x` becomes the atom of
  `x⁻¹`. Else `p = c · u · p̂` (`Poly.unitNorm`: `c` the leading coefficient, `u` the leading
  monomial's positive atoms and exponential factor, so `p̂` is the same for `p` and `μ · p` for any
  such unit `μ`) and `p⁻¹ = c⁻¹ · u⁻¹ · [p̂⁻¹]`, the atom `invPos p̂` if `p̂` is positive by
  `Poly.posB` (positive coefficients, every factor positive or an even power, one term of positive
  factors), else `inv p̂`; `[q⁻¹]⁻¹ = q`. A quotient `N / D` is `N · c⁻¹ u⁻¹ · [D̂⁻¹]`:
  denominators that differ by a unit, as a softmax denominator does after a rescale by
  `exp (m_old - m_new)`, give the same atom, and the unit cancels against the numerator's (the
  monomial quotient test).
* `exp p`: `E(p)`, except that terms `k · log q` (`q` positive, `k` an integer, `0 < |k| ≤ 64`;
  `q ^ k` within `powTerms` terms, and for `k < 0` the atom of `q⁻¹` to the power `-k`, the same
  atom `1 / q` gives), `k · log x` (`x` a positive atom) and `k · log n` (`k` an integer) leave the
  exponent as factors `q ^ k`, `x ^ k`, `n ^ k`: so `exp (s - lse) = exp s / l` for
  `lse = log l`. `exp2 x = exp (x · log 2)`, and `log₂ e · log 2 = 1` is `[log 2]⁻¹ · [log 2]`.
* `log p`: for `p = c · u · p̂` with `c > 0` and `p̂` positive (or `1`),
  `log c + Σ k · log x + P_u + [log p̂]` (`log c` over the prime factors of its numerator and
  denominator, by trial division up to 1000; `log (exp e) = e`, an exponential inside `e` turned
  back into one (`log (exp (exp x)) = exp x`); `log x⁻¹ = -log x`): the `log (μ X) = log μ + log X`
  of a log-sum-exp. A `log` node whose operand is a product node of two positive operands is
  `log` of one plus `log` of the other, down to 8 levels (`log (A · B) = log A + log B` without
  factoring polynomials). Else the atom `log p`.
* `max`, `min`: an atom of the arguments flattened (up to `maxFlat`), sorted, without duplicates.
* `if c then a else b`: `a` if `a = b`. Else the common terms go outside; if what is left of the
  arms is `k · u · h` and `k · u' · h` (one polynomial `h`, units `u = π · E(e)` and `u' = π · E(e')`
  with the same atoms `π`), the result is `k · π · E(e' + δ) · h` with `δ = ite (c, e - e', 0)` a
  `guard` atom times its unit: `ite (c, a · Y, b · Y) = ite (c, a, b) · Y` and
  `ite (c, exp u, exp v) = exp (ite (c, u, v))`. Else `b + μ · [guard c d̂]` with `a - b = μ · d̂`,
  `μ` the unit and the common atom factor. No assignment of the boolean atoms is enumerated: in
  online softmax with FA4's lazy rescale the running max is `m + g` with one guard atom per
  block, every later term carries `E(-σ g)`, and it cancels in `O = acc / l` like any unit.

## Verdicts

`equal`: the normal forms are equal, or their difference is `0` once multiplied by the
denominators `D` of its `invPos` atoms (cross-multiplication, `clearDenoms`, within `budget`
terms). Only `equal` is a theorem. Otherwise the difference `d` left after the cross-multiplication
is a nonzero polynomial, and the verdict is `notEqual` only if `d` is inside the complete fragment
below (`fragmentWhy?`), where a nonzero normal form is a nonzero function; else `unknown`, with why
(`outside the complete fragment: a max`, `... a branch on boolean atom 3`, ...). `unknown` also when
the cross-multiplication goes over its budget, or the atom table is not valid (`tableOk`, which the
normalizer never produces). So `notEqual` never stands for a completeness gap; a caller that reports
a difference should still confirm it with a concrete input.

## What is complete

The fragment (`fragmentWhy?`) where a nonzero difference `d` is a nonzero function over the reals:

* the atoms of `d` are inputs (real atoms, and positive atoms with integer powers), constant logs
  `log n`, and logs at the top level only: of positive inputs (any number of them) and of at most
  one positive polynomial `q` (more than one term after unit normalization), whose own atoms are
  inputs and constant logs;
* every exponent (in `d` and in `q`) is a polynomial in the inputs whose coefficients may contain
  the constant log, with a rational constant term: no term made of constant logs only, no other
  atom;
* at most one constant log occurs (logs of two primes could be algebraically dependent as far as
  anyone has proved);
* the constant coefficients decide: grouping the terms of `d` by their part that depends on the
  inputs, some group has one term, or its terms differ only in the power of the constant log
  (`log n` is transcendental), or only in the exponent's rational constant
  (Lindemann–Weierstrass).

Why: monomials times exponentials of distinct polynomials without constant term are linearly
independent functions, and `log q` for a positive exponential polynomial `q` that is not a monomial,
like the log of a positive input, is algebraically independent over them (Ax's theorem, the
functional Schanuel conjecture); so `d` is zero only if each group's constant coefficient is.

So `notEqual` is reported for polynomials and exponential polynomials in the inputs, quotients by
positive denominators (cross-multiplied away), one log-sum-exp, `exp2`, `log₂` and `log₂ e`.
Outside it (`unknown`), even when the normal forms tell the functions apart only by a completeness
gap: `max`, `min` and branch (`guard`) atoms that do not cancel (identities such as
`max (a + c, b + c) = max (a, b) + c`, `max + min = a + b`, relations between boolean atoms such as
a warp vote that implies a row's condition); inverses of polynomials not known positive (`x · x⁻¹`
differs from `1` at `0`, but `(q · r)⁻¹` and `q⁻¹ · r⁻¹` are equal); `log` of a polynomial not known
positive; logs of two positive polynomials (`log (q · r)` expanded is not `log q + log r`); logs
inside exponents (`v · exp (-½ log v)` is `exp (½ log v)`); exponentials inside exponents.

## Cost

Each node is normalized once. Polynomials are lists sorted by a monomial order invariant under
multiplication (Poly.lean), so a sum is a merge, a product a merge of its rows in rounds, and a
comparison of two monomials usually stops at the first atom; atom keys are hash-consed. A sum of
`n` terms built one term at a time costs `O(n²)` when each new term sorts after all earlier ones
(`O(n)` when before).
-/

namespace KV.Val

open Lean.Grind

/-! ## Atoms -/

/-- What an atom stands for. The atom of the key at index `j` of the table has id `2 j + 1` if
the key is positive (`Key.isPos`), else `2 j`. -/
inductive Key where
  /-- the real atom `i` of the expression -/
  | real (i : Nat)
  /-- the positive atom `i` of the expression -/
  | pos (i : Nat)
  /-- `log (n + 2)` (positive) -/
  | logNat (n : Nat)
  /-- `log` of the (positive) atom `id` -/
  | logOf (id : Nat)
  /-- `exp e`, an exponential factor inside an exponent (positive) -/
  | expo (e : PPoly)
  /-- `p⁻¹` -/
  | inv (p : Poly)
  /-- `p⁻¹` for `p` positive by `Poly.posB` (positive) -/
  | invPos (p : Poly)
  /-- `log p` -/
  | log (p : Poly)
  /-- `log p` for `p` positive by `Poly.posB` -/
  | logPos (p : Poly)
  /-- `max` of the list (at least two elements) -/
  | max (ps : List Poly)
  /-- `min` of the list (at least two elements) -/
  | min (ps : List Poly)
  /-- `if c then p else 0` on the boolean atom `c` -/
  | guard (c : Nat) (p : Poly)
  deriving DecidableEq, Hashable, Repr, Inhabited

def Key.isPos : Key → Bool
  | .pos _ | .logNat _ | .expo _ | .invPos _ => true
  | _ => false

/-- The atom id of key `k` at table index `j`. -/
@[inline] def Key.idAt (k : Key) (j : Nat) : Nat := 2 * j + (if k.isPos then 1 else 0)

/-- The atom table: keys in creation order, and an index to find a key (only a hint: a key it
names is compared with the table's). -/
structure St where
  keys : Array Key := #[]
  index : Std.HashMap Key Nat := {}

/-- Add key `k` to the table. -/
def St.push (s : St) (k : Key) : Nat × St :=
  let n := s.keys.size
  (k.idAt n, { keys := s.keys.push k, index := s.index.insert k n })

/-- The atom of key `k`, added if new. -/
def St.intern (s : St) (k : Key) : Nat × St :=
  match s.index[k]? with
  | some j =>
    if h : j < s.keys.size then
      if s.keys[j] = k then (k.idAt j, s) else s.push k
    else s.push k
  | none => s.push k

/-- The key of atom `id`, if it is in the table. -/
def St.keyOf (s : St) (id : Nat) : Option Key :=
  if h : id / 2 < s.keys.size then
    if s.keys[id / 2].idAt (id / 2) = id then some s.keys[id / 2] else none
  else none

/-- The monomial of atom `id` (power 1). -/
@[inline] def atomMono (id : Nat) : Mono := ⟨[(id, 1)], []⟩

/-- The atom whose polynomial `p` is, if `p` is one atom to the power 1. -/
def Poly.asAtom? : Poly → Option Nat
  | [(⟨[(id, 1)], []⟩, 1)] => some id
  | _ => none

/-! ## Positivity -/

def PMono.nonnegB (m : PMono) : Bool := m.all fun t => t.1 % 2 == 1 || t.2 % 2 == 0
def PMono.posB (m : PMono) : Bool := m.all fun t => t.1 % 2 == 1

/-- `p` is positive: positive coefficients, factors that are positive or even powers, and one
term of positive factors only. -/
def Poly.posB (p : Poly) : Bool :=
  p.all (fun t => decide (0 < t.2) && PMono.nonnegB t.1.pm) && p.any (fun t => PMono.posB t.1.pm)

/-! ## Exponents -/

/-- `Δ = k · π · Δ̂` with `k` the leading coefficient and `π` the leading monomial's positive
atoms (the exponent-level `Poly.unitNorm`). -/
def PPoly.unitNorm (p : PPoly) : Rat × PMono × PPoly :=
  match p with
  | [] => (1, [], [])
  | (m, k) :: _ =>
    if k = 0 then (1, [], p)
    else
      let π := PMono.posPart m
      (k, π, mulMT PMono.mul (PMono.inv π, k⁻¹) p)

/-- A polynomial as an exponent: an exponential factor inside it becomes an `expo` atom. -/
def toExpo (s : St) : Poly → PPoly × St
  | [] => ([], s)
  | (m, c) :: p =>
    let r := toExpo s p
    if m.ex.isEmpty then ((m.pm, c) :: r.1, r.2)
    else
      let a := r.2.intern (.expo m.ex)
      ((PMono.mul m.pm [(a.1, 1)], c) :: r.1, a.2)

/-- `b ^ k` as a rational. -/
def natPowRat (b : Nat) (k : Int) : Rat :=
  if 0 ≤ k then (b : Rat) ^ k.toNat else ((b : Rat) ^ k.natAbs)⁻¹

/-- The largest `|k|` for which `exp (k · log q)` is turned into `q ^ k`. -/
def maxLogPow : Nat := 64

/-- The most terms `q ^ k` of a `q` of several terms may need (`q.length ^ k`) for
`exp (k · log q)` to be expanded. -/
def powTerms : Nat := 65536

/-- `exp (c · atom)` as a polynomial when the atom is a `log` that `exp` undoes: `log q` of a
positive `q` with an integer `c`, `0 < |c| ≤ maxLogPow` (`q ^ c`, within `powTerms`; for `c < 0`
the atom of `q⁻¹` to the power `-c`), `log` of a positive atom with an integer `c`, or `log n`
with an integer `c`, `|c| ≤ 64`. -/
def logFactor (s : St) (t : Mono × Rat) : Option (Poly × St) :=
  match Poly.asAtom? [(t.1, 1)] with
  | none => none
  | some id =>
    match s.keyOf id with
    | some (.logPos p) =>
      if t.2.den = 1 ∧ Poly.posB p ∧ t.2.num.natAbs ≤ maxLogPow then
        if 0 < t.2.num then
          if p.length = 1 ∨ p.length ^ t.2.num.toNat ≤ powTerms then some (Poly.pow p t.2.num.toNat, s)
          else none
        else if t.2.num < 0 then
          let a := s.intern (.invPos p)
          some ([(⟨[(a.1, (t.2.num.natAbs : Int))], []⟩, 1)], a.2)
        else none
      else none
    | some (.logOf y) =>
      if t.2.den = 1 ∧ y % 2 = 1 then some ([(⟨[(y, t.2.num)], []⟩, 1)], s) else none
    | some (.logNat n) =>
      if t.2.den = 1 ∧ t.2.num.natAbs ≤ 64 then some (Poly.const (natPowRat (n + 2) t.2.num), s) else none
    | _ => none

/-- `exp` of the sum of the terms: the factors `exp` undoes (`logFactor`) multiplied out, and the
terms left for the exponent. -/
def expTerms (s : St) : List (Mono × Rat) → Poly × Poly × St
  | [] => (Poly.one, [], s)
  | t :: ts =>
    let r := expTerms s ts
    match logFactor r.2.2 t with
    | some f => (Poly.mul f.1 r.1, r.2.1, f.2)
    | none => (r.1, t :: r.2.1, r.2.2)

/-- `exp p`. -/
def normExp (s : St) (p : Poly) : Poly × St :=
  let r := expTerms s p
  let e := toExpo r.2.2 r.2.1
  (Poly.mul r.1 [(⟨[], normT cmpPM e.1⟩, 1)], e.2)

/-- Atom powers split into the other atoms and the exponent their `expo` atoms stand for
(`(exp e) ^ n = exp (n · e)`). -/
def splitExpo (s : St) : PMono → PMono × PPoly
  | [] => ([], [])
  | (id, n) :: m =>
    let r := splitExpo s m
    match s.keyOf id with
    | some (.expo e) => if id % 2 = 1 then (r.1, PPoly.add (scaleT (n : Rat) e) r.2) else ((id, n) :: r.1, r.2)
    | _ => ((id, n) :: r.1, r.2)

/-- An exponent as a polynomial, with its `expo` atoms turned back into exponential factors (so
`log (exp (exp x)) = exp x`). -/
def Poly.ofPPolyS (s : St) (p : PPoly) : Poly :=
  normT cmpMono (p.map fun t => let r := splitExpo s t.1; ((⟨r.1, r.2⟩ : Mono), t.2))

/-! ## Inverses -/

/-- `q'` if `q` is the atom of `q'⁻¹`. -/
def invInner (s : St) (q : Poly) : Option Poly :=
  match Poly.asAtom? q with
  | some id => match s.keyOf id with
    | some (.inv q') => some q'
    | some (.invPos q') => some q'
    | _ => none
  | none => none

/-- `(x ^ k)⁻¹` for the atom `x` of id `id`: `x ^ -k` for a positive atom, `q ^ k` for the atom
of `q⁻¹` (within `powTerms`), else the atom of `x⁻¹` to the power `k`. -/
def invAtomPow (s : St) (id : Nat) (k : Int) : Poly × St :=
  if id % 2 = 1 then ([(⟨[(id, -k)], []⟩, 1)], s)
  else match s.keyOf id with
    | some (.inv q) =>
      if q.length = 1 ∨ q.length ^ k.toNat ≤ powTerms then (Poly.pow q k.toNat, s)
      else let a := s.intern (.inv (Poly.atom id)); ([(⟨[(a.1, k)], []⟩, 1)], a.2)
    | _ => let a := s.intern (.inv (Poly.atom id)); ([(⟨[(a.1, k)], []⟩, 1)], a.2)

/-- The inverse of atom powers, atom by atom (`(a · b)⁻¹ = a⁻¹ · b⁻¹` in a field with `0⁻¹ = 0`). -/
def invPM (s : St) : PMono → Poly × St
  | [] => (Poly.one, s)
  | (id, k) :: m =>
    let r := invPM s m
    let a := invAtomPow r.2 id k
    (Poly.mul a.1 r.1, a.2)

/-- `p⁻¹`. -/
def normInv (s : St) (p : Poly) : Poly × St :=
  match p with
  | [] => ([], s)
  | [(m, c)] =>
    if PMono.posB m.pm then ([(Mono.inv m, c⁻¹)], s)
    else
      let r := invPM s m.pm
      (Poly.mulMono (⟨[], PPoly.neg m.ex⟩, c⁻¹) r.1, r.2)
  | _ => general
where
  general : Poly × St :=
    let un := Poly.unitNorm p
    match invInner s un.2.2 with
    | some q' => (Poly.mulMono (Mono.inv un.2.1, un.1⁻¹) q', s)
    | none =>
      let a := s.intern (if Poly.posB un.2.2 then .invPos un.2.2 else .inv un.2.2)
      ([(Mono.mul (Mono.inv un.2.1) (atomMono a.1), un.1⁻¹)], a.2)

/-! ## Logarithms -/

/-- Trial division of `n` by `d, d + 1, ...` up to `1000`: `(prime, exponent)` pairs, and the
cofactor left (`1` or a factor without divisors up to `1000`). -/
def factorNat (n : Nat) : List (Nat × Nat) :=
  go n 2 1000
where
  go (n d : Nat) : Nat → List (Nat × Nat)
    | 0 => if n > 1 then [(n, 1)] else []
    | fuel + 1 =>
      if n ≤ 1 then []
      else if d * d > n then [(n, 1)]
      else if n % d = 0 then
        let k := count n d 64
        (d, k) :: go (n / d ^ k) (d + 1) fuel
      else go n (d + 1) fuel
  count (n d : Nat) : Nat → Nat
    | 0 => 0
    | fuel + 1 => if d ≥ 2 ∧ n % d = 0 then count (n / d) d fuel + 1 else 0

/-- `Σ k · log p` over the factors `(p, k)`. -/
def logFactorsPoly (s : St) : List (Nat × Nat) → Poly × St
  | [] => ([], s)
  | f :: fs =>
    let r := logFactorsPoly s fs
    let a := r.2.intern (.logNat (f.1 - 2))
    (Poly.add (Poly.scale (f.2 : Rat) (Poly.atom a.1)) r.1, a.2)

/-- `log n` for `n ≥ 1`: `Σ k · log p` over `n = Π p ^ k` (checked; else `log n` itself). -/
def logNatPoly (s : St) (n : Nat) : Poly × St :=
  if n ≤ 1 then ([], s)
  else
    let fs := factorNat n
    if fs.all (fun f => 2 ≤ f.1) ∧ (fs.map fun f => f.1 ^ f.2).foldr (· * ·) 1 = n then logFactorsPoly s fs
    else
      let a := s.intern (.logNat (n - 2))
      (Poly.atom a.1, a.2)

/-- `log` of a positive rational. -/
def logRatPoly (s : St) (c : Rat) : Poly × St :=
  let a := logNatPoly s c.num.toNat
  let b := logNatPoly a.2 c.den
  (Poly.sub a.1 b.1, b.2)

/-- `log` of the positive atom `id`. -/
def logAtom (s : St) (id : Nat) : Poly × St :=
  match s.keyOf id with
  | some (.expo e) => (Poly.ofPPolyS s e, s)
  | some (.invPos q) =>
    let a := s.intern (.logPos q)
    (Poly.neg (Poly.atom a.1), a.2)
  | _ =>
    let a := s.intern (.logOf id)
    (Poly.atom a.1, a.2)

/-- `log` of a monomial of positive atoms (`Σ e · log x`). -/
def logPM (s : St) : PMono → Poly × St
  | [] => ([], s)
  | (id, e) :: m =>
    let a := logAtom s id
    let b := logPM a.2 m
    (Poly.add (Poly.scale (e : Rat) a.1) b.1, b.2)

/-- `log q` of the positive part `q` of `normLog` (`0` for `q = 1`). -/
def logRest (s : St) (q : Poly) : Poly × St :=
  if q = Poly.one then ([], s)
  else
    let a := s.intern (.logPos q)
    (Poly.atom a.1, a.2)

/-- `log p`. -/
def normLog (s : St) (p : Poly) : Poly × St :=
  let un := Poly.unitNorm p
  if 0 < un.1 ∧ PMono.posB un.2.1.pm ∧ (un.2.2 = Poly.one ∨ Poly.posB un.2.2) then
    let lc := logRatPoly s un.1
    let lu := logPM lc.2 un.2.1.pm
    let lq := logRest lu.2 un.2.2
    (Poly.add lc.1 (Poly.add lu.1 (Poly.add (Poly.ofPPolyS s un.2.1.ex) lq.1)), lq.2)
  else
    let a := s.intern (.log p)
    (Poly.atom a.1, a.2)

/-! ## max and min -/

/-- Adjacent duplicates removed. -/
def dedupAdj : List Poly → List Poly
  | a :: b :: l => if a = b then dedupAdj (b :: l) else a :: dedupAdj (b :: l)
  | l => l

/-- The most arguments a flattened `max` or `min` atom gets: a longer chain keeps the inner atom
as an argument (sound; `max` identities beyond it are not decided), so a chain of `n` maxima
costs `O(n)`, not `O(n²)`. -/
def maxFlat : Nat := 16

/-- The arguments of a `max` (`isMax`) or `min` atom `p` is (at most `maxFlat`), else `[p]`. -/
def flatArgs (s : St) (isMax : Bool) (p : Poly) : List Poly :=
  match Poly.asAtom? p with
  | some id => match s.keyOf id, isMax with
    | some (.max ps), true => if ps.isEmpty ∨ maxFlat < ps.length then [p] else ps
    | some (.min ps), false => if ps.isEmpty ∨ maxFlat < ps.length then [p] else ps
    | _, _ => [p]
  | none => [p]

/-- The `max` (`isMax`) or `min` of `args`: the argument itself for one argument, else an atom. -/
def mmAtom (s : St) (isMax : Bool) (args : List Poly) : Poly × St :=
  match args with
  | [x] => (x, s)
  | _ =>
    let a := s.intern (if isMax then .max args else .min args)
    (Poly.atom a.1, a.2)

/-- `max a b` (`isMax`) or `min a b`: an atom keyed by the arguments, flattened, sorted and
without duplicates. -/
def normMaxMin (s : St) (isMax : Bool) (a b : Poly) : Poly × St :=
  mmAtom s isMax (dedupAdj ((flatArgs s isMax a ++ flatArgs s isMax b).mergeSort
    fun x y => cmpPoly x y != .gt))

/-! ## ite -/

/-- `(C, a', b')` with `a = C + a'`, `b = C + b'`: `C` the terms common to `a` and `b`. -/
def splitCommon : Poly → Poly → Poly × Poly × Poly
  | [], b => ([], [], b)
  | a, [] => ([], a, [])
  | (m, c) :: a, (n, d) :: b =>
    match cmpMono m n with
    | .lt => let r := splitCommon a ((n, d) :: b); (r.1, (m, c) :: r.2.1, r.2.2)
    | .gt => let r := splitCommon ((m, c) :: a) b; (r.1, r.2.1, (n, d) :: r.2.2)
    | .eq =>
      let r := splitCommon a b
      if c = d then ((m, c) :: r.1, r.2.1, r.2.2) else (r.1, (m, c) :: r.2.1, (n, d) :: r.2.2)
termination_by a b => a.length + b.length

/-- `if c then k · u · h else k · u' · h` for monomials `u = (π, e)`, `u' = (π, e')` with the same
atom powers: `k · π · E(e' + ite (c, e - e', 0)) · h`, the `ite` of exponents an atom (`guard`). -/
def iteUnits (s : St) (c : Nat) (k : Rat) (u u' : Mono) (h : Poly) : Poly × St :=
  let nd := PPoly.unitNorm (PPoly.add u.ex (PPoly.neg u'.ex))
  let g := s.intern (.guard c (Poly.ofPPoly nd.2.2))
  (Poly.mulMono (⟨u.pm, PPoly.add u'.ex [(PMono.mul nd.2.1 [(g.1, 1)], nd.1)]⟩, k) h, g.2)

/-- The atoms of a monomial `a` that are in `b`, even, with the smaller (positive) exponent. -/
def PMono.gcdEven : PMono → PMono → PMono
  | [], _ => []
  | (_, _) :: _, [] => []
  | (i, e) :: a, (j, f) :: b =>
    if i < j then PMono.gcdEven a ((j, f) :: b)
    else if j < i then PMono.gcdEven ((i, e) :: a) b
    else if i % 2 = 0 ∧ 0 < Min.min e f then (i, Min.min e f) :: PMono.gcdEven a b else PMono.gcdEven a b
termination_by a b => a.length + b.length

/-- The common factor of the monomials' even atoms. -/
def Poly.content : Poly → PMono
  | [] => []
  | t :: p => p.foldl (fun acc u => PMono.gcdEven acc u.1.pm) (t.1.pm.filter fun u => u.1 % 2 == 0 && 0 < u.2)

/-- `a / b` for a monomial `b` that divides `a` (exponents subtracted). -/
def PMono.divBy : PMono → PMono → PMono
  | a, [] => a
  | [], (_, _) :: _ => []
  | (i, e) :: a, (j, f) :: b =>
    if i < j then (i, e) :: PMono.divBy a ((j, f) :: b)
    else if j < i then PMono.divBy ((i, e) :: a) b
    else if e = f then PMono.divBy a b else (i, e - f) :: PMono.divBy a b
termination_by a b => a.length + b.length

/-- `p = μ · q` with `μ` the common factor of the even atoms (`(1, p)` if the division does not
check). -/
def Poly.splitContent (p : Poly) : PMono × Poly :=
  let μ := Poly.content p
  let q := p.map fun t => ((⟨PMono.divBy t.1.pm μ, t.1.ex⟩ : Mono), t.2)
  if Poly.eqB (Poly.mulMono (⟨μ, []⟩, 1) q) p then (μ, q) else ([], p)

/-- `if c then a else b = b + ite (c, a - b, 0)`, the `ite` an atom (`guard`) of `a - b` without
its unit and common atom factor (so `ite (c, x · Y, 0) = ite (c, x, 0) · Y` for a monomial `Y`). -/
def iteGeneral (s : St) (c : Nat) (a b : Poly) : Poly × St :=
  let nd := Poly.unitNorm (Poly.sub a b)
  let sc := Poly.splitContent nd.2.2
  let g := s.intern (.guard c sc.2)
  (Poly.add b [(Mono.mul (Mono.mul nd.2.1 ⟨sc.1, []⟩) (atomMono g.1), nd.1)], g.2)

/-- `if c then a else b`: the common terms outside; arms that are unit multiples of one
polynomial (`iteUnits`, the lazy rescale of online softmax), else `iteGeneral`. -/
def normIte (s : St) (c : Nat) (a b : Poly) : Poly × St :=
  if Poly.eqB a b then (a, s)
  else
    let sp := splitCommon a b
    let na := Poly.unitNorm sp.2.1
    let nb := Poly.unitNorm sp.2.2
    if ¬sp.2.1.isEmpty ∧ ¬sp.2.2.isEmpty ∧ Poly.eqB na.2.2 nb.2.2 ∧ na.1 = nb.1 ∧ na.2.1.pm = nb.2.1.pm then
      let r := iteUnits s c na.1 na.2.1 nb.2.1 na.2.2
      (Poly.add sp.1 r.1, r.2)
    else iteGeneral s c a b

/-! ## Graphs -/

/-- The normal form of node `j` (`[]` unless `j < i`). -/
@[inline] def getNF (nf : Array Poly) (i j : Nat) : Poly := if j < i then nf.getD j [] else []

/-- `p` is positive by its unit normalization (the case where `normLog` gives `log` termwise). -/
def Poly.posLog (p : Poly) : Bool :=
  let un := Poly.unitNorm p
  decide (0 < un.1) && PMono.posB un.2.1.pm && (Poly.eqB un.2.2 Poly.one || Poly.posB un.2.2)

/-- The operands of node `a` if it is a product of two earlier nodes, both positive. -/
def logSplit? (g : RGraph) (nf : Array Poly) (i a : Nat) : Option (Nat × Nat) :=
  match g[a]? with
  | some (.mul x y) =>
    if x < a ∧ y < a ∧ a < i ∧ (getNF nf i x).posLog ∧ (getNF nf i y).posLog then some (x, y) else none
  | _ => none

/-- `log` of node `a`: `log (x · y) = log x + log y` down the products of positive nodes (at most
`fuel` deep), so `log (A · B) = log A + log B` without factoring polynomials. -/
def logNodes (g : RGraph) (nf : Array Poly) (i : Nat) (s : St) : Nat → Nat → Poly × St
  | 0, a => normLog s (getNF nf i a)
  | fuel + 1, a =>
    match logSplit? g nf i a with
    | some (x, y) =>
      let r1 := logNodes g nf i s fuel x
      let r2 := logNodes g nf i r1.2 fuel y
      (Poly.add r1.1 r2.1, r2.2)
    | none => normLog s (getNF nf i a)

/-- The normal form of a node, from those of the earlier nodes `nf` (`nf.size = i`). -/
def normNode (g : RGraph) (s : St) (nf : Array Poly) (i : Nat) : RNode → Poly × St
  | .atom j => let a := s.intern (.real j); (Poly.atom a.1, a.2)
  | .pos j => let a := s.intern (.pos j); (Poly.atom a.1, a.2)
  | .const q => (Poly.const q, s)
  | .add a b => (Poly.add (get a) (get b), s)
  | .neg a => (Poly.neg (get a), s)
  | .mul a b => (Poly.mul (get a) (get b), s)
  | .inv a => normInv s (get a)
  | .exp a => normExp s (get a)
  | .log a => logNodes g nf i s 8 a
  | .max a b => normMaxMin s true (get a) (get b)
  | .min a b => normMaxMin s false (get a) (get b)
  | .ite c a b => normIte s c (get a) (get b)
where
  get (j : Nat) : Poly := if j < i then nf.getD j [] else []

/-- The normal forms of nodes `i, i + 1, ...`. -/
def normLoop (g : RGraph) (nf : Array Poly) (s : St) (i : Nat) : Array Poly × St :=
  if h : i < g.size then
    let r := normNode g s nf i g[i]
    normLoop g (nf.push r.1) r.2 (i + 1)
  else (nf, s)
termination_by g.size - i

/-- The normal form of every node, and the atom table. -/
def normAll (g : RGraph) : Array Poly × St := normLoop g #[] {} 0

/-! ## Clearing denominators -/

/-- The sum of atom `id`'s exponents in a monomial. -/
def PMono.expOf (id : Nat) : PMono → Int
  | [] => 0
  | (j, e) :: m => if j = id then e + PMono.expOf id m else PMono.expOf id m

/-- The monomial without atom `id`. -/
def PMono.erase (id : Nat) (m : PMono) : PMono := m.filter fun t => t.1 != id

/-- The largest exponent of atom `id` in `p`, at least `0`. -/
def Poly.maxExpOf (id : Nat) (p : Poly) : Int :=
  p.foldr (fun t acc => Max.max (PMono.expOf id t.1.pm) acc) 0

/-- `p · D ^ E` for the atom `id = D⁻¹`, computed without the atom: each power `id ^ e` becomes
`D ^ (E - e)`, with `E = Poly.maxExpOf id p`. -/
def clearAtom (id : Nat) (D : Poly) (p : Poly) : Poly :=
  let E := Poly.maxExpOf id p
  p.foldr (fun t acc =>
    Poly.add (Poly.mulMono (⟨PMono.erase id t.1.pm, t.1.ex⟩, t.2) (Poly.pow D (E - PMono.expOf id t.1.pm).toNat))
      acc) []

/-- The largest atom id in `p` whose key is `invPos`. -/
def invPosAtom? (s : St) (p : Poly) : Option Nat :=
  p.foldr (fun t acc => t.1.pm.foldr (fun u acc =>
    match s.keyOf u.1 with
    | some (.invPos _) => match acc with
      | some j => some (Max.max j u.1)
      | none => some u.1
    | _ => acc) acc) none

inductive Cleared where
  | zero
  /-- not zero: the polynomial left, without top-level `invPos` atoms -/
  | nonzero (p : Poly)
  | overBudget
  deriving Repr, DecidableEq

/-- Whether `p = 0` after multiplying it by the denominators of its positive inverse atoms
(cross-multiplication), at most `fuel` atoms, each product at most `budget` terms. -/
def clearDenoms (s : St) (budget : Nat) : Nat → Poly → Cleared
  | 0, p => if p.isEmpty then .zero else .overBudget
  | fuel + 1, p =>
    if p.isEmpty then .zero
    else match invPosAtom? s p with
      | none => .nonzero p
      | some id => match s.keyOf id with
        | some (.invPos D) =>
          let E := Poly.maxExpOf id p
          if id % 2 = 1 ∧ Poly.posB D ∧ E ≤ 8 ∧ p.length * D.length ^ E.toNat ≤ budget then
            clearDenoms s budget fuel (clearAtom id D p)
          else .overBudget
        | _ => .overBudget

/-! ## Check -/

def PPoly.idsBelow (n : Nat) (p : PPoly) : Bool := p.all fun t => t.1.all fun u => u.1 < n
def Poly.idsBelow (n : Nat) (p : Poly) : Bool :=
  p.all fun t => t.1.pm.all (fun u => u.1 < n) && PPoly.idsBelow n t.1.ex

/-- The key reads only atoms below `n`. -/
def Key.refsBelow (n : Nat) : Key → Bool
  | .real _ | .pos _ | .logNat _ => true
  | .logOf id => id < n
  | .expo e => PPoly.idsBelow n e
  | .inv p | .invPos p | .log p | .logPos p | .guard _ p => Poly.idsBelow n p
  | .max ps | .min ps => ps.all (Poly.idsBelow n)

def Key.posOk : Key → Bool
  | .invPos p => Poly.posB p
  | _ => true

/-- Every key reads only earlier atoms, and an `invPos` key's polynomial is positive: the table
has a model (`exists_models`). -/
def tableOk (keys : Array Key) : Bool :=
  (List.range keys.size).all fun j => match keys[j]? with
    | some k => k.refsBelow (2 * j) && k.posOk
    | none => true

/-! ## The complete fragment (no theorem: module doc, "What is complete") -/

/-- What atom `id` is for the complete fragment: `0` an input (real or positive), `1` a constant
`log n`, `2` a `log` that may stand at the top level (of a positive polynomial, or of a positive
input), `3` anything else. -/
def atomKind (s : St) (id : Nat) : Nat :=
  match s.keyOf id with
  | some (.real _) | some (.pos _) => 0
  | some (.logNat _) => 1
  | some (.logPos _) => 2
  | some (.logOf y) => match s.keyOf y with
    | some (.pos _) => 2
    | _ => 3
  | _ => 3

/-- Why atom `id` leaves the complete fragment. -/
def atomWhy (s : St) (id : Nat) : String :=
  match s.keyOf id with
  | some (.max _) => "a max"
  | some (.min _) => "a min"
  | some (.guard c _) => s!"a branch on boolean atom {c}"
  | some (.inv _) => "the inverse of a polynomial not known positive"
  | some (.invPos _) => "an inverse left after cross-multiplication"
  | some (.log _) => "the log of a polynomial not known positive"
  | some (.logOf _) => "the log of a positive value that is not an input"
  | some (.expo _) => "an exponential inside an exponent"
  | some (.logPos _) | some (.logNat _) => "a log inside an exponent"
  | _ => "an unknown atom"

/-- `none` if exponent `e` is in the fragment: its atoms are inputs and constant logs, and each
term is a rational constant or has an input atom. -/
def expoWhy? (s : St) (e : PPoly) : Option String :=
  e.findSome? fun t =>
    match t.1.find? (fun u => atomKind s u.1 > 1) with
    | some u => some (atomWhy s u.1)
    | none =>
      if !t.1.isEmpty && t.1.all (fun u => atomKind s u.1 == 1) then some "a constant log in an exponent"
      else none

/-- `none` if the top level of polynomial `p` is in the fragment (inputs, constant logs and the
logs of kind 2, exponents by `expoWhy?`), with the kind-2 atoms it has added to `logs`. -/
def topWhy? (s : St) (p : Poly) (logs : List Nat) : Option String × List Nat :=
  p.foldl (fun (acc : Option String × List Nat) t =>
    match acc.1 with
    | some w => (some w, acc.2)
    | none =>
      match t.1.pm.find? (fun u => atomKind s u.1 > 2) with
      | some u => (some (atomWhy s u.1), acc.2)
      | none =>
        match expoWhy? s t.1.ex with
        | some w => (some w, acc.2)
        | none =>
          (none, t.1.pm.foldl (fun l u => if atomKind s u.1 == 2 && !l.contains u.1 then u.1 :: l else l) acc.2))
    (none, logs)

/-- The constant-log atoms of `p` (top level and exponents). -/
def constLogs (s : St) (p : Poly) : List Nat :=
  p.foldl (fun l t =>
    let l := t.1.pm.foldl (fun l u => if atomKind s u.1 == 1 && !l.contains u.1 then u.1 :: l else l) l
    t.1.ex.foldl (fun l e => e.1.foldl (fun l u => if atomKind s u.1 == 1 && !l.contains u.1 then u.1 :: l else l) l) l) []

/-- A term's part that is a function of the inputs (its monomial without constant logs and its
exponent without its rational constant), and its constants: the power of the constant log and the
exponent's rational constant. -/
def freePart (s : St) (m : Mono) : Mono × Int × Rat :=
  let pm := m.pm.filter fun u => atomKind s u.1 != 1
  let k := m.pm.foldl (fun k u => if atomKind s u.1 == 1 then k + u.2 else k) 0
  let r := (m.ex.find? fun e => e.1.isEmpty).map (·.2) |>.getD 0
  (⟨pm, m.ex.filter fun e => !e.1.isEmpty⟩, k, r)

/-- `none` if the difference `d` (nonzero, after cross-multiplication) is a nonzero function by the
module doc's argument, else why that is not known. -/
def fragmentWhy? (s : St) (d : Poly) : Option String :=
  match topWhy? s d [] with
  | (some w, _) => some w
  | (none, logs) =>
    let logPosAtoms := logs.filter fun id => match s.keyOf id with
      | some (.logPos _) => true
      | _ => false
    if logPosAtoms.length > 1 then some "logs of two positive polynomials"
    else
      let args : List Poly := logPosAtoms.filterMap fun id => match s.keyOf id with
        | some (.logPos q) => some q
        | _ => none
      match args.findSome? (fun q => (topWhy? s q []).1) with
      | some w => some s!"{w} in the argument of a log"
      | none =>
        if args.any (fun q => !(topWhy? s q []).2.isEmpty) then some "a log in the argument of a log"
        else if (constLogs s (d ++ args.flatten)).length > 1 then some "two constant logs (log of two primes)"
        else
          let groups : Std.HashMap Mono (List (Int × Rat)) := d.foldl (fun m t =>
            let f := freePart s t.1
            m.alter f.1 fun o => some ((f.2.1, f.2.2) :: o.getD [])) {}
          let decided := groups.fold (fun acc _ cs => acc || match cs with
            | [] => false
            | c :: rest => rest.isEmpty || rest.all (·.2 == c.2) || rest.all (·.1 == c.1)) false
          if decided then none else some "constant coefficients mixing log n and exp of rationals"

/-- The verdict of `checkEq`. Only `equal` is a theorem (`checkEq_sound`); `notEqual` says the
normal forms differ, which for the expressions the normal form is complete for (Norm module doc)
means they differ as functions over the reals. -/
inductive Verdict where
  | equal
  | notEqual
  | unknown (why : String)
  deriving Repr, DecidableEq, Inhabited

/-- The verdict for nodes `a` and `b` of normal forms `nf` with atom table `s`. -/
def verdictOf (nf : Array Poly) (s : St) (budget : Nat) (a b : Nat) : Verdict :=
  let pa := nf.getD a []
  let pb := nf.getD b []
  if Poly.eqB pa pb then .equal
  else match clearDenoms s budget 16 (Poly.sub pa pb) with
    | .zero => .equal
    | .nonzero d => match fragmentWhy? s d with
      | none => .notEqual
      | some why => .unknown s!"outside the complete fragment: {why}"
    | .overBudget => .unknown "cross-multiplication over its budget"

/-- Whether nodes `a` and `b` of `g` have the same value in every `ExpField` and environment. -/
def checkEq (g : RGraph) (a b : Nat) (budget : Nat := 100000) : Verdict :=
  let r := normAll g
  if tableOk r.2.keys then verdictOf r.1 r.2 budget a b else .unknown "atom table"

/-- `checkEq` for many pairs, normalizing the graph once. -/
def checkPairs (g : RGraph) (pairs : Array (Nat × Nat)) (budget : Nat := 100000) : Array Verdict :=
  let r := normAll g
  if tableOk r.2.keys then pairs.map fun ab => verdictOf r.1 r.2 budget ab.1 ab.2
  else pairs.map fun _ => .unknown "atom table"


/-! ## Diagnostics (no theorem) -/

/-- A rational as text. -/
def ratStr (q : Rat) : String := if q.den = 1 then toString q.num else s!"{q.num}/{q.den}"

mutual
/-- An atom as text (`x<i>`, `p<i>`, `b<c>` the expression's atoms), `depth` levels deep. -/
def atomStr (s : St) : Nat → Nat → String
  | 0, _ => "…"
  | depth + 1, id =>
    match s.keyOf id with
    | some (.real i) => s!"x{i}"
    | some (.pos i) => s!"p{i}"
    | some (.logNat n) => s!"log {n + 2}"
    | some (.logOf y) => s!"log {atomStr s depth y}"
    | some (.expo e) => s!"exp({ppolyStr s depth e})"
    | some (.inv p) | some (.invPos p) => s!"({polyStr s depth p})⁻¹"
    | some (.log p) | some (.logPos p) => s!"log({polyStr s depth p})"
    | some (.max ps) => s!"max({", ".intercalate (ps.map (polyStr s depth))})"
    | some (.min ps) => s!"min({", ".intercalate (ps.map (polyStr s depth))})"
    | some (.guard c p) => s!"ite(b{c}, {polyStr s depth p}, 0)"
    | none => s!"a{id}"
/-- Atom powers as text. -/
def pmonoStr (s : St) : Nat → PMono → String
  | _, [] => "1"
  | depth, m => "·".intercalate (m.map fun t =>
      if t.2 = 1 then atomStr s depth t.1 else s!"{atomStr s depth t.1}^{t.2}")
/-- An exponent as text (at most 8 terms). -/
def ppolyStr (s : St) : Nat → PPoly → String
  | _, [] => "0"
  | depth, p =>
    let ts := (p.take 8).map fun t => s!"{ratStr t.2}·{pmonoStr s depth t.1}"
    " + ".intercalate ts ++ (if p.length > 8 then s!" + … ({p.length} terms)" else "")
/-- A polynomial as text (at most 8 terms). -/
def polyStr (s : St) : Nat → Poly → String
  | _, [] => "0"
  | depth, p =>
    let ts := (p.take 8).map fun t =>
      let e := if t.1.ex.isEmpty then "" else s!"·E({ppolyStr s depth t.1.ex})"
      s!"{ratStr t.2}·{pmonoStr s depth t.1.pm}{e}"
    " + ".intercalate ts ++ (if p.length > 8 then s!" + … ({p.length} terms)" else "")
end

/-- The normal forms of nodes `a` and `b` and their difference, as text. -/
def explain (g : RGraph) (a b : Nat) : String :=
  let r := normAll g
  let pa := r.1.getD a []
  let pb := r.1.getD b []
  s!"left: {polyStr r.2 3 pa}\nright: {polyStr r.2 3 pb}\nleft - right: {polyStr r.2 3 (Poly.sub pa pb)}"

/-- The nodes of an expression added to `g` (no sharing), and the node of its value. -/
def RExpr.toNodes (g : RGraph) : RExpr → RGraph × Nat
  | .atom i => (g.push (.atom i), g.size)
  | .pos i => (g.push (.pos i), g.size)
  | .const q => (g.push (.const q), g.size)
  | .add a b =>
    let ra := a.toNodes g
    let rb := b.toNodes ra.1
    (rb.1.push (.add ra.2 rb.2), rb.1.size)
  | .neg a => let ra := a.toNodes g; (ra.1.push (.neg ra.2), ra.1.size)
  | .mul a b =>
    let ra := a.toNodes g
    let rb := b.toNodes ra.1
    (rb.1.push (.mul ra.2 rb.2), rb.1.size)
  | .inv a => let ra := a.toNodes g; (ra.1.push (.inv ra.2), ra.1.size)
  | .exp a => let ra := a.toNodes g; (ra.1.push (.exp ra.2), ra.1.size)
  | .log a => let ra := a.toNodes g; (ra.1.push (.log ra.2), ra.1.size)
  | .max a b =>
    let ra := a.toNodes g
    let rb := b.toNodes ra.1
    (rb.1.push (.max ra.2 rb.2), rb.1.size)
  | .min a b =>
    let ra := a.toNodes g
    let rb := b.toNodes ra.1
    (rb.1.push (.min ra.2 rb.2), rb.1.size)
  | .ite c a b =>
    let ra := a.toNodes g
    let rb := b.toNodes ra.1
    (rb.1.push (.ite c ra.2 rb.2), rb.1.size)

/-- `checkEq` on two expressions (in one graph, without sharing: for large expressions with
shared subexpressions build an `RGraph`, e.g. with `RGraph.Builder`). -/
def RExpr.checkEq (e₁ e₂ : RExpr) (budget : Nat := 100000) : Verdict :=
  let r₁ := e₁.toNodes #[]
  let r₂ := e₂.toNodes r₁.1
  KV.Val.checkEq r₂.1 r₁.2 r₂.2 budget

/-- Whether two expressions have the same value in every `ExpField` and environment
(`RExpr.check_sound`). -/
def RExpr.check (e₁ e₂ : RExpr) : Bool := RExpr.checkEq e₁ e₂ == .equal

end KV.Val
