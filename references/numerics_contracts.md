# Hardware numeric contracts of the approximate instructions

The PTX ISA defines its IEEE-rounded floating-point operations exactly, but gives the
approximate ones (`ex2.approx`, `lg2.approx`, `rcp.approx`, `rsqrt.approx`,
`sqrt.approx`, `tanh.approx`, `sin.approx`, `cos.approx`) only loose bounds, some per
input range, some with "no defined error guarantees" outside it. A verifier of kernel
numerics needs, for each such instruction, rules it may take as axioms: for every input
x of a domain, the result y relates to the exact value f(x) in a stated way. This file
gives those rules for the MUFU (special function unit) instructions on Blackwell
(sm_100a (B200)), each measured on **every input** (all 2^32 f32 codes, all 2^16 codes of a
16-bit format, all 2^32 input pairs of an x2 form) for each compiler that builds the
families' kernels, the way `tma.ISSUE_PTXAS` gates the TMA issuing rules (`ir_ops_ptx.md`,
"Issuing threads"). No spec uses them yet: the P0 to P2 passes drop floating-point values
(`ir_ops_ptx.md`, "Drop and refuse").

- The table: `frontend/ptx/numeric_contracts.json` (rules and measured maxima, no raw
  sweeps). `frontend/ptx/numeric_contracts.py` looks an entry up by (instruction, target,
  ptxas version) and gives None for a pair not measured, where a spec that needs the
  contract is undecided; `check_table` lists what makes a table inconsistent
  (`tests/ptx/test_numeric_contracts.py` runs it without a GPU).
- The measurement: `tests/ptx/test_gpu_numerics.py`, a GPU test (it skips without a GPU)
  that re-measures every rule and claim on every input and fails when a maximum, a result
  (the fingerprint) or the compiler and target pair differs from the table.

## Table format

`ops` maps an instruction (its PTX mnemonic, e.g. `ex2.approx.ftz.f32`) to a list of
entries; an entry holds for the (target, ptxas version) pairs in its `on` and has:

| key | meaning |
|---|---|
| `on` | `[target, ptxas]` pairs measured: the PTX `.target`, `sm_100a` or `sm_103a`, and the ptxas version as its cubin's `.note.nv.tkinfo` records it (`tma.tkinfo_version`), with default ptxas options. Only an arch-specific target names the chip: code for `sm_100` or `sm_100f` may run on a later chip, whose results can differ, so there is no contract for it |
| `fn` | the exact function: `exp2`, `log2`, `rcp`, `rsqrt`, `sqrt`, `tanh`, `sin`, `cos` |
| `format` | `f32`, `f16` or `bf16` (input and result) |
| `fingerprint` | 64 bits of all (input, result) pairs: equal fingerprints mean the same function, in all but a 2^-64 chance |
| `monotone` | `increasing` or `decreasing` between any two non-NaN inputs of the same sign (−0 with the negatives) whose results are not NaN, measured on every pair of neighboring codes; across zero the rules of ±0 tell |
| `symmetry` | `odd`: y(−x) = −y(x); `even`: y(−x) = y(x); bit for bit for every non-NaN input (two NaN results agree). The rules of such an instruction are stated for x ≥ +0 only |
| `same_as` | the whole entry of an x2 form (with `on`): for every pair of inputs, each lane's result is the scalar instruction's on that lane's input, bit for bit; `contract` gives the scalar instruction's entry |
| `rules` | the contract |

A rule is a domain `x` and one claim. The domain is `"nan"` (every NaN code) or `[lo, hi]`:
the inputs from lo to hi inclusive in the IEEE total order, where −0 < +0 and NaNs lie
outside, so `["-0x0p+0", "-0x0p+0"]` is −0 alone and `["-inf", "inf"]` every non-NaN input.
Numbers are C99 hexadecimal floats (exact; `inf`, `-inf`). With f(x) the exact real value
and ulp(v) = 2^(max(⌊log2 |v|⌋, emin) − p + 1) the format's spacing at |v| (p = 24 and
emin = −126 for f32; 11 and −14 for f16; 8 and −126 for bf16), the claims are:

| claim | holds when |
|---|---|
| `"rel": b` | \|y − f(x)\| ≤ b · \|f(x)\| |
| `"abs": b` | \|y − f(x)\| ≤ b |
| `"ulp": b` | \|y − f(x)\| ≤ b · ulp(f(x)) |
| `"steps": k` | y is at most k representable values away from the correctly rounded f(x) |
| `"faithful": true` | y is f(x) rounded down or rounded up (IEEE: above the largest finite value, up is infinity) |
| `"eq": v` | y is v, bit for bit (`"nan"`: y is a NaN; `"x"`: y is the input) |
| `"range": [a, b]` | a ≤ y ≤ b |

A finite f(x) with an infinite or NaN y fails every metric claim. `max`, on a metric
claim, is the measured maximum over the domain (rounded up to an f32), never above the
bound. The bounds are simple (powers of two) with room above the maximum; the maximum is
for whoever needs a tighter bound for exactly this set of (target, ptxas) pairs. Rules
may overlap; each holds on its whole domain.

## How it is measured

One sweep kernel per instruction (hand-written PTX, compiled for the GPU's `sm_100a` or
`sm_103a` by the ptxas under test, or by a CuTe DSL's embedded PTX compiler through the
DSL's own pass pipeline) runs it on every input code, 16 consecutive codes per thread,
and compares each result with a double-precision reference of f(x) computed in the same
thread:

- `rcp`, `sqrt`, `rsqrt`: `div.rn.f64` and `sqrt.rn.f64`; faithful rounding is decided
  exactly from residuals (1 − x·y, x − y², 1 − x·y², whose operands are exact in double
  precision and whose fused multiply-add has the exact sign), for y and for its neighbor
  toward f(x).
- `exp2`, `log2`, `tanh`, `sin`, `cos`: Taylor polynomials after exact range reductions
  (2^x: x − rint(x) and e^t; log2: x = m 2^e with m in (2^−1/2, 2^1/2] and
  2 atanh((m − 1)/(m + 1)); tanh: (e^2|x| − 1)/(e^2|x| + 1), with e^y − 1 by its series for
  2|x| ≤ 1; sin, cos: x − k π/2 in double-double with π/2 in four parts, for |x| ≤ 2^20).
  `test_references` checks each against Python's `decimal` module at 110 digits on about
  10^4 inputs per function (powers of two and their neighbors, the inputs where a
  reduction is delicate, random codes): all within 2^−51.4 of the exact value, where the
  contract assumes 2^−48 (`DELTA`). Where |x| > 2^20 there is no sin or cos reference,
  and every metric or faithful rule fails there.

`DELTA` rests on this error analysis, not on a proof: `div.rn.f64` and `sqrt.rn.f64` are
correctly rounded (2^−53; `rsqrt` = 1/sqrt, two roundings); the range reductions are exact
(x − rint(x) for an f32 x, the exponent split of log2, the first Cody-Waite step) or carried
in double-double (sin, cos); each polynomial's truncation error is below 2^−60 on its
reduced range; a Horner evaluation of n terms adds about n roundings of 2^−53 relative to
a sum dominated by its first terms, and the final scalings by 2^n are exact. That gives a few
units of 2^−53, as measured (2^−51.4); `DELTA` is 8 times the measured maximum.

Every metric is an upper bound of the error against the exact f(x) given that accuracy:
the distance to the reference rounded up plus 2·DELTA·|r|, divided by the least |f(x)| it
allows; steps from the correctly rounded value count from both ends of the interval
r (1 ∓ 2·DELTA); faithfulness of an inexact reference holds only where that interval
contains no f32 value, or y is the one it contains. A measured maximum may thus exceed the
true one by about 2^−47 relative, never fall below it; a value whose correct rounding is an
exact tie (2^−150 in f32) counts one step.

Per rule the kernel keeps the largest value of its metric over the inputs of its domain
(and the largest input code that has it), plus counts of monotonicity violations between
neighboring codes, of symmetry violations (y(−x) against y(x) for positive x), and a
fingerprint (two 32-bit sums of splitmix64(code · 2^32 + result)). A second sweep, of the
fingerprint alone, in the opposite chunk order with another block size, must give the same
fingerprint (the instructions are deterministic). The 16-bit instructions run on all 2^16
codes, twice, and are compared on the host against `decimal` references with the same
metrics; an x2 form runs on all 2^32 input pairs, each lane against the scalar form's
results. `test_contracts` takes about 25 s for four compilers on a B200.

## Lowering

The SASS ptxas emits for each instruction (`cuobjdump -sass` of one-instruction kernels,
the same for CUDA 12.8 and 13.4 ptxas on sm_100a and 13.0, 13.3 and 13.4 on sm_103a;
inspected, not checked by the test):

| instruction | SASS |
|---|---|
| `ex2.approx.ftz.f32` | `MUFU.EX2` |
| `ex2.approx.f32` | x < −126: `MUFU.EX2` of x/2, squared (`FMUL`); else as `.ftz` |
| `lg2.approx.ftz.f32` | `MUFU.LG2` |
| `lg2.approx.f32` | \|x\| < 2^−126: `MUFU.LG2` of x · 2^24, minus 24 (`FADD`); else as `.ftz` |
| `rcp.approx.ftz.f32` | `MUFU.RCP` |
| `rcp.approx.f32` | s · `MUFU.RCP`(x · s), s = 2^24 for \|x\| < 2^−126, 1/4 for \|x\| > 2^126, else 1 |
| `rsqrt.approx.ftz.f32` | `MUFU.RSQ` |
| `rsqrt.approx.f32` | \|x\| < 2^−126: `MUFU.RSQ` of x · 2^24, times 2^12; else as `.ftz` |
| `sqrt.approx.ftz.f32` | `MUFU.SQRT` |
| `sqrt.approx.f32` | \|x\| < 2^−126: `MUFU.SQRT` of x · 2^24, times 2^−12; else as `.ftz` |
| `tanh.approx.f32` | `MUFU.TANH` |
| `sin.approx.ftz.f32`, `cos.approx.ftz.f32` | `FMUL.RZ` by 1/(2π) (`0x3e22f983`), `MUFU.SIN` / `MUFU.COS` |
| `ex2.approx.f16`, `ex2.approx.ftz.bf16` | `MUFU.EX2.F16`, `MUFU.EX2.BF16` |
| `ex2.approx.f16x2`, `ex2.approx.ftz.bf16x2` | sm_103a: `MUFU.EX2.F16x2`, `MUFU.EX2.BF16x2` (one instruction for both lanes); sm_100a: the scalar instruction per lane |
| `tanh.approx.f16`, `tanh.approx.bf16` (and x2: per lane) | `MUFU.TANH.F16`, `MUFU.TANH.BF16` |

## The contracts

Measured maxima, rounded; the table has them exactly. "Steps from RN": representable
values away from the correctly rounded result.

`ex2.approx.ftz.f32` (monotone increasing):

| x | claim | max |
|---|---|---|
| NaN | NaN |  |
| all | +0 ≤ y ≤ ∞ |  |
| x < −126 | y = +0 |  |
| −126 ≤ x < 128 | rel ≤ 2^-22 | 1.458e-07 (2^-22.71) |
| −126 ≤ x < 128 | ≤ 2 steps from RN | 2 |
| \|x\| < 2^-23 | y = 1 |  |
| 128 ≤ x | y = ∞ |  |

`ex2.approx.f32` (monotone increasing):

| x | claim | max |
|---|---|---|
| NaN | NaN |  |
| all | +0 ≤ y ≤ ∞ |  |
| x ≤ −150 | y = +0 |  |
| −126 ≤ x < 128 | rel ≤ 2^-22 | 1.458e-07 (2^-22.71) |
| −150 < x < 128 | ≤ 2 steps from RN | 2 |
| \|x\| < 2^-23 | y = 1 |  |
| 128 ≤ x | y = ∞ |  |

`lg2.approx.ftz.f32` (monotone increasing):

| x | claim | max |
|---|---|---|
| NaN | NaN |  |
| x ≤ −2^-126 | NaN |  |
| \|x\| < 2^-126 | y = −∞ |  |
| 2^-126 ≤ x ≤ 2^-1 | rel ≤ 2^-22 | 2.292e-07 (2^-22.06) |
| 2^-1 ≤ x ≤ 2 | abs ≤ 2^-22 | 2.152e-07 (2^-22.15) |
| 2 ≤ x < ∞ | rel ≤ 2^-22 | 1.52e-07 (2^-22.65) |
| x = 1 | y = +0 |  |
| x = ∞ | y = ∞ |  |

`lg2.approx.f32` (monotone increasing):

| x | claim | max |
|---|---|---|
| NaN | NaN |  |
| x ≤ −2^-149 | NaN |  |
| x = ±0 | y = −∞ |  |
| 2^-149 ≤ x ≤ 2^-1 | rel ≤ 2^-22 | 2.292e-07 (2^-22.06) |
| 2^-1 ≤ x ≤ 2 | abs ≤ 2^-22 | 2.152e-07 (2^-22.15) |
| 2 ≤ x < ∞ | rel ≤ 2^-22 | 1.52e-07 (2^-22.65) |
| x = 1 | y = +0 |  |
| x = ∞ | y = ∞ |  |

`rcp.approx.ftz.f32` (monotone decreasing, odd (rules for x ≥ +0)):

| x | claim | max |
|---|---|---|
| NaN | NaN |  |
| +0 ≤ x < 2^-126 | y = ∞ |  |
| 2^-126 ≤ x ≤ 2^126 | faithful |  |
| 2^-126 ≤ x ≤ 2^126 | rel ≤ 2^-23 | 9.829e-08 (2^-23.28) |
| 2^126 < x | y = +0 |  |

`rcp.approx.f32` (monotone decreasing, odd (rules for x ≥ +0)):

| x | claim | max |
|---|---|---|
| NaN | NaN |  |
| x = +0 | y = ∞ |  |
| 2^-149 ≤ x < ∞ | faithful |  |
| 2^-126 ≤ x ≤ 2^126 | rel ≤ 2^-23 | 9.829e-08 (2^-23.28) |
| x = ∞ | y = +0 |  |

`rsqrt.approx.ftz.f32` (monotone decreasing):

| x | claim | max |
|---|---|---|
| NaN | NaN |  |
| x ≤ −2^-126 | NaN |  |
| −2^-126 < x ≤ −0 | y = −∞ |  |
| +0 ≤ x < 2^-126 | y = ∞ |  |
| 2^-126 ≤ x < ∞ | rel ≤ 2^-22 | 1.247e-07 (2^-22.94) |
| 2^-126 ≤ x < ∞ | ≤ 2 steps from RN | 2 |
| x = ∞ | y = +0 |  |

`rsqrt.approx.f32` (monotone decreasing):

| x | claim | max |
|---|---|---|
| NaN | NaN |  |
| x ≤ −2^-149 | NaN |  |
| x = −0 | y = −∞ |  |
| x = +0 | y = ∞ |  |
| 2^-149 ≤ x < ∞ | rel ≤ 2^-22 | 1.247e-07 (2^-22.94) |
| 2^-149 ≤ x < ∞ | ≤ 2 steps from RN | 2 |
| x = ∞ | y = +0 |  |

`sqrt.approx.ftz.f32`:

| x | claim | max |
|---|---|---|
| NaN | NaN |  |
| x ≤ −2^-126 | NaN |  |
| −2^-126 < x ≤ −0 | y = −0 |  |
| +0 ≤ x < 2^-126 | y = +0 |  |
| 2^-126 ≤ x < ∞ | faithful |  |
| 2^-126 ≤ x < ∞ | rel ≤ 2^-23 | 1e-07 (2^-23.25) |
| x = ∞ | y = ∞ |  |

`sqrt.approx.f32`:

| x | claim | max |
|---|---|---|
| NaN | NaN |  |
| x ≤ −2^-149 | NaN |  |
| x = −0 | y = −0 |  |
| x = +0 | y = +0 |  |
| 2^-149 ≤ x < ∞ | faithful |  |
| 2^-149 ≤ x < ∞ | rel ≤ 2^-23 | 1e-07 (2^-23.25) |
| x = ∞ | y = ∞ |  |

`tanh.approx.f32` (odd (rules for x ≥ +0)):

| x | claim | max |
|---|---|---|
| NaN | NaN |  |
| +0 ≤ x < 2^-8 | y = x |  |
| 2^-149 ≤ x < 8 | rel ≤ 2^-16 | 1.113e-05 (2^-16.46) |
| +0 ≤ x | abs ≤ 2^-16 | 7.984e-06 (2^-16.93) |
| 8 ≤ x | y = 1 |  |
| +0 ≤ x | +0 ≤ y ≤ 1 |  |

`sin.approx.ftz.f32` (odd (rules for x ≥ +0)):

| x | claim | max |
|---|---|---|
| NaN | NaN |  |
| +0 ≤ x < 2^-23 | y = +0 |  |
| +0 ≤ x ≤ 6.28318501 | abs ≤ 2^-20 | 6.505e-07 (2^-20.55) |
| +0 ≤ x ≤ 314.159241 | abs ≤ 2^-14 | 3.654e-05 (2^-14.74) |
| +0 ≤ x ≤ 4096 | abs ≤ 2^-10 | 0.0005484 (2^-10.83) |
| +0 ≤ x ≤ 2^20 | abs ≤ 2^-2 | 0.14 (2^-2.84) |
| +0 ≤ x < ∞ | −1 ≤ y ≤ 1 |  |
| 2^25 ≤ x < ∞ | −0 ≤ y ≤ +0 |  |
| x = ∞ | NaN |  |

`cos.approx.ftz.f32` (even (rules for x ≥ +0)):

| x | claim | max |
|---|---|---|
| NaN | NaN |  |
| +0 ≤ x < 2^-20 | y = 1 |  |
| +0 ≤ x ≤ 6.28318501 | abs ≤ 2^-20 | 7.095e-07 (2^-20.43) |
| +0 ≤ x ≤ 314.159241 | abs ≤ 2^-14 | 3.66e-05 (2^-14.74) |
| +0 ≤ x ≤ 4096 | abs ≤ 2^-10 | 0.0005483 (2^-10.83) |
| +0 ≤ x ≤ 2^20 | abs ≤ 2^-2 | 0.14 (2^-2.84) |
| +0 ≤ x < ∞ | −1 ≤ y ≤ 1 |  |
| 2^26 ≤ x < ∞ | y = 1 |  |
| x = ∞ | NaN |  |

`ex2.approx.f16` (monotone increasing):

| x | claim | max |
|---|---|---|
| NaN | NaN |  |
| all | faithful |  |
| −14 ≤ x < 16 | rel ≤ 2^-10 | 0.0009752 (2^-10.00) |
| 16 ≤ x | y = ∞ |  |

`ex2.approx.ftz.bf16` (monotone increasing):

| x | claim | max |
|---|---|---|
| NaN | NaN |  |
| x < −126 | y = +0 |  |
| −126 ≤ x | faithful |  |
| −126 ≤ x < 128 | rel ≤ 2^-7 | 0.007712 (2^-7.02) |
| 128 ≤ x | y = ∞ |  |

`tanh.approx.f16` (monotone increasing, odd (rules for x ≥ +0)):

| x | claim | max |
|---|---|---|
| NaN | NaN |  |
| +0 ≤ x < 2^-8 | y = x |  |
| +0 ≤ x | ≤ 1 step from RN | 1 |
| +0 ≤ x | abs ≤ 2^-10 | 0.0004926 (2^-10.99) |
| 8 ≤ x | y = 1 |  |

`tanh.approx.bf16` (monotone increasing, odd (rules for x ≥ +0)):

| x | claim | max |
|---|---|---|
| NaN | NaN |  |
| +0 ≤ x < 2^-8 | y = x |  |
| +0 ≤ x | ≤ 1 step from RN | 1 |
| +0 ≤ x | abs ≤ 2^-7 | 0.003907 (2^-8.00) |
| 8 ≤ x | y = 1 |  |

`ex2.approx.f16x2`: each lane is `ex2.approx.f16` bit for bit.

`ex2.approx.ftz.bf16x2`: each lane is `ex2.approx.ftz.bf16` bit for bit.

`tanh.approx.f16x2`: each lane is `tanh.approx.f16` bit for bit.

`tanh.approx.bf16x2`: each lane is `tanh.approx.bf16` bit for bit.

## Compared with the PTX ISA

The ISA's bounds (PTX ISA 9.5, sections "Floating Point Instructions" and "Half Precision
Floating Point Instructions") against the maxima measured on sm_100a:

| instruction | ISA bound | measured | |
|---|---|---|---|
| `ex2.approx{.ftz}.f32` | 2 ulp from the correctly rounded result, full range | 2 steps (attained), relative 2^−22.71, wherever the result is not flushed (`.ftz`: x < −126) or out of range | holds |
| `lg2.approx{.ftz}.f32` | absolute 2^−22 on (0.5, 2), relative 2^−22 elsewhere | absolute 2^−22.15 on [0.5, 2]; relative 2^−22.06 on (0, 0.5], 2^−22.65 on [2, ∞) | holds |
| `rcp.approx{.ftz}.f32` | 1 ulp | faithful (`.f32`: every finite nonzero x, subnormals included); relative 2^−23.28 | holds, stronger |
| `sqrt.approx{.ftz}.f32` | relative 2^−23 | faithful; relative 2^−23.25 | holds, stronger |
| `rsqrt.approx{.ftz}.f32` | relative 2^−22.9 | relative 2^−22.94, 2 steps | holds |
| `tanh.approx.f32` | relative 2^−11 | relative 2^−16.46, absolute 2^−16.93; y = x for \|x\| < 2^−8, ±1 for \|x\| ≥ 8 | holds, far below |
| `sin.approx.ftz.f32` | absolute 2^−20.5 on [−2π, 2π], 2^−14.7 on [−100π, 100π] | 2^−20.55, 2^−14.74 | holds |
| `cos.approx.ftz.f32` | absolute 2^−20.4 on [−2π, 2π], 2^−14.7 on [−100π, 100π] | 2^−20.43, 2^−14.74 | holds |
| `ex2.approx.f16` | relative 2^−9.9 | faithful for every input; relative 2^−10.00 | holds, stronger |
| `ex2.approx.ftz.bf16` | relative 2^−7 | faithful for x ≥ −126 (flushed below); relative 2^−7.02 | holds |
| `tanh.approx.f16` | absolute 2^−10.987 | absolute 2^−10.9873 (4.926e−4 at x = ±1.5341796875; the bound is 4.927e−4) | holds, at the bound |
| `tanh.approx.bf16` | absolute 2^−8 | absolute 2^−7.99992 at x = ±0.74609375 (y = ±0.62890625, tanh x = 0.63281275...); every other input within 2^−8 | **exceeds it**, by 2.5e−7 |

Not in the ISA: `sqrt.approx` and `tanh.approx.f32` are not monotone (508 and 52480
pairs of neighboring inputs whose results decrease: a faithful, not correctly rounded,
result may fall on either side); `sin.approx` returns ±0 for |x| < 2^−23 and for
|x| ≥ 2^25, `cos.approx` 1 for |x| < 2^−20 and for |x| ≥ 2^26 (there the f32 product
x · 1/(2π) is a multiple of 1/2, resp. an integer), and their absolute error grows as about
1.34e−7 · |x| beyond 2π (the rounding of that product), to 0.14 at |x| = 2^20.

## Measured pairs

- `sm_100a` (B200): 12.8.93 (CUDA 12.8 ptxas); 12.9.83 (CuTe DSL 4.4.2's embedded compiler); 13.0.88 (CUDA 13.0 ptxas); 13.3.27 (CuTe DSL 4.6.1's embedded compiler); 13.3.33 (CUDA 13.3 ptxas, Triton's ptxas-blackwell); 13.4.92 (CUDA 13.4 ptxas).
- `sm_103a` (GB300): not measured yet.

In the table, every instruction has one entry: every compiler and target measured gives the same function. CUDA 12.8's ptxas cannot target sm_103a.

## Not covered

- `div.approx{.ftz}.f32` and `div.full{.ftz}.f32` (two inputs, not swept): ptxas emits
  `MUFU.RCP` of b and one `FMUL` by a (`FMUL.FTZ` in the `.ftz` forms), after scaling both
  operands by 2^24 for a subnormal b (`div.approx.f32`, `div.full.f32`) and by 1/4 for
  \|b\| > 2^126 (`div.full`): the reciprocal of a normal b is `rcp.approx.ftz.f32` on
  [2^−126, 2^126], then one rounding.
- `sin.approx.2pi`, `cos.approx.2pi` (PTX ISA 9.5, input in turns): no compiler in
  `tma.ISSUE_PTXAS` accepts PTX 9.5 (CUDA 13.5's ptxas does, and emits `MUFU.SIN` alone,
  without the `FMUL.RZ`).
- Tensor-core accumulation (`tcgen05.mma` kinds, `wgmma`, `mma.sync`).

## Extending

A new ptxas or target: run the test on the GPU with the compiler in `LKV_PTXAS` (or
`LKV_NUMERICS_CUTE=1` with a CuTe DSL) and `LKV_NUMERICS_UPDATE=1`: it prints, per
instruction, the fingerprint, the maximum of every rule, the violations of each
monotonicity and symmetry claim and, for an x2 form, the lanes that differ from the scalar
form. Where the fingerprint is an entry's, add the pair to that entry's `on`; otherwise add
an entry (the rules that still hold, the new maxima). A new instruction needs its row in
`numeric_contracts.py` (`F32`, `H16`, `X2`), a reference in the test, and rules chosen from
its errors per binade.
