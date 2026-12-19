# Hardware numeric contracts

The PTX ISA defines its IEEE-rounded floating-point operations exactly, but gives the
approximate ones (`ex2.approx`, `lg2.approx`, `rcp.approx`, `rsqrt.approx`,
`sqrt.approx`, `tanh.approx`, `sin.approx`, `cos.approx`) only loose bounds, some per
input range, some with "no defined error guarantees" outside it. A verifier of kernel
numerics needs, for each such instruction, rules it may take as axioms: for every input
x of a domain, the result y relates to the exact value f(x) in a stated way. This file
gives those rules for the MUFU (special function unit) instructions on Blackwell
(sm_100a (B200) and sm_103a (GB300)), each measured on **every input** (all 2^32 f32
codes, all 2^16 codes of a 16-bit format, all 2^32 input pairs of an x2 form) for each
compiler that builds the families' kernels, the way `tma.ISSUE_PTXAS` gates the TMA
issuing rules (`ir_ops_ptx.md`, "Issuing threads"). No spec uses them yet: the P0 to P2
passes drop floating-point values (`ir_ops_ptx.md`, "Drop and refuse").

- The table: `frontend/ptx/numeric_contracts.json` (rules and measured maxima, no raw
  sweeps). `frontend/ptx/numeric_contracts.py` looks an entry up by (instruction, target,
  ptxas version) and gives None for a pair not measured, where a spec that needs the
  contract is undecided; `check_table` lists what makes a table inconsistent
  (`tests/ptx/test_numeric_contracts.py` runs it without a GPU).
- The measurement: `tests/ptx/test_gpu_numerics.py`, a GPU test (it skips without a GPU)
  that re-measures every rule and claim on every input and fails when a maximum, a result
  (the fingerprint) or the compiler and target pair differs from the table.

The tensor-core MMA (`tcgen05.mma`) has a contract of another kind, a bit-exact model of
what one instruction computes: "Tensor-core MMA (`tcgen05.mma`)" at the end.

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
  reduction is delicate, random codes): all within about 2^−51 of the exact value
  (2^−51.4 on these inputs), where the contract assumes 2^−48 (`DELTA`). Where
  |x| > 2^20 there is no sin or cos reference, and every metric or faithful rule fails
  there.

`DELTA` rests on this error analysis, not on a proof: `div.rn.f64` and `sqrt.rn.f64` are
correctly rounded (2^−53; `rsqrt` = 1/sqrt, two roundings); the range reductions are exact
(x − rint(x) for an f32 x, the exponent split of log2, the first Cody-Waite step) or carried
in double-double (sin, cos); each polynomial's truncation error is below 2^−60 on its
reduced range; a Horner evaluation of n terms adds about n roundings of 2^−53 relative to
a sum dominated by its first terms, and the final scalings by 2^n are exact. That gives a
few units of 2^−53, about 2^−51 as measured; `DELTA` is about 8 times that.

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
results. `test_contracts` takes about 25 s for four compilers on a B200 and
35 s for three on a GB300.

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
Floating Point Instructions") against the measured maxima (the same on every target and
compiler in the table):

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

- `sm_100a` (B200): 12.8.93 (CUDA 12.8 ptxas); 12.9.83 (CuTe DSL 4.4.2's embedded
  compiler); 13.0.88 (CUDA 13.0 ptxas); 13.3.27 (CuTe DSL 4.6.1's embedded compiler);
  13.3.33 (CUDA 13.3 ptxas, Triton's ptxas-blackwell); 13.4.92 (CUDA 13.4 ptxas).
- `sm_103a` (GB300): 12.9.83 (CuTe DSL 4.4.2's embedded compiler); 13.0.88 (CUDA 13.0
  ptxas); 13.3.27 (CuTe DSL 4.6.1's embedded compiler); 13.3.33 (CUDA 13.3 ptxas, Triton's
  ptxas-blackwell); 13.4.92 (CUDA 13.4 ptxas).

In the table, every instruction has one entry: every compiler and target measured gives
the same function. CUDA 12.8's ptxas cannot target sm_103a.

## Not covered

- `div.approx{.ftz}.f32` and `div.full{.ftz}.f32` (two inputs, not swept): ptxas emits
  `MUFU.RCP` of b and one `FMUL` by a (`FMUL.FTZ` in the `.ftz` forms), after scaling both
  operands by 2^24 for a subnormal b (`div.approx.f32`, `div.full.f32`) and by 1/4 for
  \|b\| > 2^126 (`div.full`): the reciprocal of a normal b is `rcp.approx.ftz.f32` on
  [2^−126, 2^126], then one rounding.
- `sin.approx.2pi`, `cos.approx.2pi` (PTX ISA 9.5, input in turns): no compiler in
  `tma.ISSUE_PTXAS` accepts PTX 9.5 (CUDA 13.5's ptxas does, and emits `MUFU.SIN` alone,
  without the `FMUL.RZ`).
- Tensor-core accumulation: `tcgen05.mma` in its own section below; `wgmma` and `mma.sync`
  not measured.

## Extending

A new ptxas or target: run the test on the GPU with the compiler in `LKV_PTXAS` (or
`LKV_NUMERICS_CUTE=1` with a CuTe DSL) and `LKV_NUMERICS_UPDATE=1`: it prints, per
instruction, the fingerprint, the maximum of every rule, the violations of each
monotonicity and symmetry claim and, for an x2 form, the lanes that differ from the scalar
form. Where the fingerprint is an entry's, add the pair to that entry's `on`; otherwise add
an entry (the rules that still hold, the new maxima). A new instruction needs its row in
`numeric_contracts.py` (`F32`, `H16`, `X2`), a reference in the test, and rules chosen from
its errors per binade.

## Tensor-core MMA (`tcgen05.mma`)

How a tensor-core MMA aligns, truncates and rounds its products is not in the PTX ISA. Its
contract is a bit-exact model of one instruction, with rules per kind measured on the
hardware: with it a verifier can evaluate an MMA bit for bit on concrete inputs
(counterexamples, bitwise equivalence) and bound its rounding error ("Error bound" below).

- The table: `frontend/ptx/numeric_contracts_mma.json`, keyed as the table above: a rule
  holds for the `[target, ptxas]` pairs in its `on` (arch-specific targets only).
  `numeric_contracts.mma_contract(kind, a, b, d, target, ptxas, k=, m=, n=, form=,
  scale=, vec=)` gives the rule of one instruction, or None for anything not measured: a
  pair not in the rule's `on`, a shape, scale format or elements per scale not in the
  rule, a form outside the table's `scope`, or a form that is no instruction
  (`unsupported`). A spec that needs the contract is then undecided. `check_mma_table`
  lists what makes the table inconsistent.
- The model: `tests/ptx/mma_model.py`. `rule` turns the contract of a configuration into
  the model's parameters, `step` computes one D element of one instruction and `chain`
  the D of accumulating instructions; stdlib only, integer arithmetic.
- The measurement: `tests/ptx/test_gpu_mma_numerics.py` (hand-written PTX through the
  driver API, compiled by each ptxas of `LKV_PTXAS`; it skips without a GPU) and
  `tests/ptx/test_mma_model.py` (the model, the table and the probes without a GPU, and the
  model against the D words a B200 gave on the targeted vectors,
  `tests/ptx/fixtures/mma_targeted.json`).

Each PTX instruction is one SASS instruction: `UTCHMMA` (kind::f16, kind::tf32),
`UTCQMMA` (kind::f8f6f4, kind::mxf8f6f4), `UTCIMMA` (kind::i8), `UTCOMMA` (kind::mxf4,
kind::mxf4nvf4 block32) and `UTCOMMA.4X` (kind::mxf4nvf4 block16; ptxas emits
`UTCOMMA.BLOCK16` for sm_103a).

### Table format

`scope` is the instruction form every rule was measured in: for each key of
`numeric_contracts.MMA_FORM`, the list of values measured, and a form value matches only a
value of its own type (`true` is not 1). The keys:

| key | measured | meaning |
|---|---|---|
| `cta_group` | 1 | `.cta_group::1` |
| `a_from` | `smem` | A in shared memory (`tmem`: in tensor memory) |
| `a_major`, `b_major` | `k` | A, B K-major in the instruction descriptor (`mn`: MN-major) |
| `a_swizzle`, `b_swizzle` | `none` | the swizzle of A's, B's shared-memory descriptor |
| `sparse` | false | `.sp` |
| `ws` | false | `.ws` |
| `a_negate`, `b_negate` | false | A, B negated by the instruction descriptor |
| `ashift` | false | `.ashift` |
| `scale_input_d` | 0 | the scale-input-d operand (0: none, the accumulator not scaled) |
| `collector` | `discard` | `.collector::a::discard` or no collector qualifier (`fill`, `use`, `lastuse`) |
| `disable_output_lane` | `none` | no disable-output-lane operand (an all-zero mask is not measured) |
| `a_sf_id`, `b_sf_id` | 0 | the scale-factor ids of the instruction descriptor (0 for the kinds without scales) |

enable_input_d may be true or false. `rules` is a list of rules. A rule holds for the
configurations of its kind and formats on the pairs in its `on`; no configuration and pair
is in two rules, and none is in `unsupported`.

| key | meaning |
|---|---|
| `on` | `[target, ptxas]` pairs measured, as `on` in the table above |
| `kind` | the PTX `.kind`: `f16`, `tf32`, `f8f6f4`, `i8`, `mxf8f6f4`, `mxf4`, `mxf4nvf4` |
| `a`, `b`, `d` | the A, B and D formats covered: every A with every B and D, each pair measured |
| `k` | K of one instruction |
| `m`, `n` | the shapes measured (M 64 and 128, M 128 alone for the block-scaled kinds; N 64, 128 and 256) |
| `scales` | block-scaled kinds: the `[scale format, elements per scale]` pairs measured (mxf8f6f4 and mxf4: ue8m0 per 32; mxf4nvf4: ue8m0 per 32 and 16, ue4m3 per 16) |
| `group` | the products added in one sum (K: all of one instruction) |
| `unit` | the FP4 kinds: the products added exactly before their scales apply (16) |
| `frac` | the bits kept below the alignment exponent |
| `align` | the alignment exponent of a term: `fields`, the sum of its operands' (and scales') exponent fields; `scales`, the sum of its unit's scale exponent fields |
| `acc` | `in`: the accumulator is one of the aligned terms |
| `trunc` | `rz`: the terms are truncated toward zero |
| `round` | the rounding to D, per D format: `rz` (toward zero) or `rne` (to nearest even) |
| `int` | kind::i8: its integer rule |
| `sass` | the SASS instruction (documentation) |

`special` holds the special-value rules (the NaN words, zeros, subnormals, overflow) and
`unsupported` the forms that are no instruction.

### The model of one instruction

One D element is a function of the K element codes of its A row and B column, its
accumulator word (none without enable_input_d) and, for the block-scaled kinds, the scale
codes of its K blocks:

1. Every element is decoded exactly: a finite value is (-1)^s M 2^(A - mb) with M the
   integer significand (hidden bit included) and A its *alignment exponent*, the unbiased
   exponent field (1 - bias for a subnormal or zero). A tf32 operand is the top 19 bits of
   its 32-bit word.
2. Terms. Each product a_k b_k, exact, with alignment exponent A_a + A_b; under block
   scaling times its block's scales sa sb (exact), with A_sa + A_sb added. For kind::mxf4
   and kind::mxf4nvf4 the products of each *unit* of 16 consecutive K elements are added
   exactly first, the sum is multiplied by the unit's sa sb, and the unit's alignment
   exponent is A_sa + A_sb alone (the products' exponents take no part). A product or unit
   none of whose products times its scales is nonzero is no term (a zero operand, a zero
   ue4m3 scale); a unit whose products cancel is a term of value 0. The accumulator is a
   term with its own alignment exponent (-126 if subnormal, -14 for a subnormal f16); a
   zero accumulator is none.
3. emax is the largest alignment exponent of the terms. Every term is truncated toward zero
   to a multiple of Q = 2^(emax - frac), frac = 25 (35 for the FP4 kinds), and the
   truncated terms are added exactly: one fixed-point sum, so the order of the terms does
   not matter.
4. The sum is rounded once to D: toward zero to f32 (every kind with an f32 D), to nearest
   even to f16 (an f16 D). Zero results are +0; subnormal results are kept; a rounded
   magnitude of 2^128 (f32) or 65520 (f16) or more is the signed infinity, also under
   round toward zero (which gives FLT_MAX just below 2^128).

Special values: a NaN operand, accumulator or scale (ue8m0 0xff, ue4m3 0x7f), Inf * 0, or
infinite terms of both signs give 0x7fffffff (f32 D) / 0x7fff (f16 D), whatever the NaN
inputs' signs and payloads; otherwise an infinite product or accumulator gives that
infinity. kind::i8 adds exactly and wraps modulo 2^32, or with the idesc saturate bit
clamps the final sum to s32.

| kind | A, B | D | K | terms | frac | D rounding |
|---|---|---|---|---|---|---|
| f16 | f16 x f16 | f32, f16 | 16 | 16 products + C | 25 | RZ, RNE |
| f16 | bf16 x bf16 | f32 | 16 | 16 products + C | 25 | RZ |
| tf32 | tf32 x tf32 | f32 | 8 | 8 products + C | 25 | RZ |
| f8f6f4 | e4m3, e5m2, e2m3, e3m2, e2m1 (any pair) | f32, f16 | 32 | 32 products + C | 25 | RZ, RNE |
| mxf8f6f4 | as f8f6f4, ue8m0 per 32 | f32 | 32 | 32 scaled products + C | 25 | RZ |
| mxf4, mxf4nvf4 block32 | e2m1, ue8m0 per 32 | f32 | 64 | 4 units of 16 + C | 35 (scales) | RZ |
| mxf4nvf4 block16 | e2m1, ue8m0 or ue4m3 per 16 | f32 | 64 | 4 units of 16 + C | 35 (scales) | RZ |
| i8 | s8, u8 (any pair) | s32 | 32 | exact | - | wrap / saturate |

Not an instruction: kind::f16 with bf16 operands and an f16 D (illegal instruction at run
time); kind::i8 for sm_103a (ptxas: not supported on sm_103a).

### The questions, answered

- Products are exact (no truncation of a product before the alignment).
- One block per instruction: all K products and the accumulator are aligned together (no
  internal block of 4 or 8; the FP4 kinds add their 16-element units exactly before the one
  alignment). The result is normalized and rounded once per instruction; between
  instructions the accumulator is exactly its f32 (f16) word in tensor memory.
- Alignment is to the largest *field* exponent sum, not to the leading bit of the largest
  product: a product of significand 2 or more (1.5 x 1.5) aligns one binade below its
  value, and a subnormal operand at 1 - bias. Terms keep frac = 25 bits below that
  exponent (two bits below the f32 LSB of a term at it, plus the product's carry bit
  above) and are truncated toward zero (sign-magnitude); there are no guard or sticky
  bits: bits below Q are lost, also for the f16 D's round-to-nearest (a tiny term below Q
  does not break a tie).
- The accumulator is one of the aligned terms, not added after the products: products
  below 2^(emax - 25) are lost next to a large accumulator, and a large scaled product
  truncates a small accumulator.
- Subnormals are not flushed anywhere: operands, accumulators and results.
- Scales: under mxf8f6f4 the block's sa sb multiply every product exactly (one scale pair
  per instruction, so the scales shift the products against the accumulator only). Under
  the FP4 kinds they multiply each 16-element unit's exact sum exactly (all four bits of a
  ue4m3 scale), and the alignment uses only the scale exponent fields of the live units.
- A zero accumulator of either sign, like enable_input_d false, is no term: it does not
  set the alignment exponent (16 products of 2^-153 with C = +0 or -0 add up to 2^-149).
  A subnormal accumulator aligns at its exponent field, -126 (f16: -14), not at its
  leading bit.
- The results do not depend on M (64 or 128), N (64, 128 or 256), the CTA, the launch or
  the compiler (the cubins of every measured ptxas give the same words).

### Error bound (for N3)

For one instruction with terms t_1..t_n (n - 1 products or units and the accumulator) and
exact sum T: a term at the alignment exponent emax is a multiple of Q (its significand has
at most 22 bits below its alignment exponent for the 16-bit kinds, 11 + 3 + 3 + 2 for the
FP4 units, 24 for the accumulator), every other term loses less than Q, so the truncated
sum S satisfies |S - T| < (n - n_max) Q <= (n - 1) Q. The rounding adds less than one ulp
of S under RZ (half an ulp under RNE): |D - S| < 2^-23 |S| for a normal f32 result, less
than 2^-149 for a subnormal one. When the term at emax has normal operands (and nonzero
ue4m3 scales), |t_max| >= 2^emax (2^(emax - 2) for an FP4 unit), so Q <= 2^-25 sum |t_i|
(2^-33 for the FP4 kinds) and

    |D - T| < (n - 1) 2^-25 sum |t_i| + 2^-23 (|T| + (n - 1) 2^-25 sum |t_i|),

about 5 f32 ulps of sum |t_i| for kind::f16 (n = 17) and 9 for kind::f8f6f4 (n = 33).
With a subnormal operand at emax the relative form fails (|t_max| may be far below
2^emax); the absolute form (n - 1) 2^(emax - 25) holds with emax from the exponent fields.

### How it was measured

Every configuration of `configs` in the test is measured: each A x B pair of the formats of
kind::f8f6f4 (25 pairs, f32 and f16 D), kind::mxf8f6f4 (25) and kind::i8 (4, with and
without the saturate bit), kind::f16 with f16 (f32 and f16 D) and with bf16 (f32 D),
kind::tf32, kind::mxf4 and the three scale forms of kind::mxf4nvf4: 91 on sm_100a, 83
on sm_103a (no kind::i8).

The method of Fasi, Higham, Mikaitis and Pranesh ("Numerical behavior of NVIDIA tensor
cores", PeerJ CS 2021): inputs chosen so that one rule parameter decides the D word. One
probe launch runs one CTA per job; a job holds up to 128 targeted vectors on the diagonal
of a 128 x 128 tile (vector i in A row i and B row i), so its off-diagonal outputs are 16K
more cross combinations, which the model must also give. The vector families
(`targeted`, `targeted_scaled`, `targeted_int`):
- `cancel/*`: x and -x set emax and add nothing, the accumulator has every significand
  bit set at a chosen offset below emax: D shows where the truncation cuts (frac, the
  alignment exponent of 1.5 x 1.5, of the largest significands, of a subnormal A or B
  operand, of a zero times the largest value), for both D formats;
- `frac/*`, `round/*`, `accin`, `trunc/*`: a tiny negative term next to the largest one
  (it pulls the sum below a power of two, where the f32 result shows it), quarter-ulp
  sums, accumulator-in-group sums, negative terms below Q (truncation toward zero, not
  toward minus infinity);
- `f16/*`: for an f16 D, a tie term half an f16 ulp above the largest term and a tiny term
  that breaks the tie only if it survives the truncation (also next to a product of a
  subnormal A or B operand, which aligns above its leading bit);
- `group/*`: tiny terms before or after the large one, and four half-ulp terms split over
  two halves or quarters of K (one group of K adds them to one ulp, groups of K/2 or K/4
  rounded in turn lose them);
- `align/*`, `sub/*`, `zero/*`, `ovf/*`, `nan/*`, `inf/*`, `tf32/*`: the alignment
  exponent of a product, subnormal operands, accumulators and results, signed zeros,
  overflow at the f32 limit, every NaN code of the 8-bit formats and a sample of the
  16-bit ones, infinities, tf32 words with nonzero low bits;
- `scale/*`, `unit/*`, `ue4m3/*`, `ue8m0/*`: scales against the accumulator, the units'
  frac and alignment, dead units (zero products under a large scale), cancelling units,
  two units far apart in scale, ue4m3 significands and subnormal and zero scales, ue8m0
  0, 1, 254 and NaN scales, overflow through the scales;
- `accalign/*`: the alignment exponent of a zero and of a subnormal accumulator: tiny
  products (bf16, tf32, or scaled down by the mxf8f6f4 scales) that survive only where the
  accumulator does not set the alignment; for the FP4 kinds with ue8m0 scales, which keep 35
  bits, a unit scaled to 2^-149 and one more than 35 bits below -126 (2^-163, 2^-170); for
  an f16 D, half an ulp of 2^-24 and a tiny term that breaks the tie where it survives;
- `i8/*`: extreme products and accumulators at the s32 limits, with and without the
  saturate bit.

Besides: exact jobs (small values whose sums every rule gets exactly: the layouts of A,
B, C, D and the scales, M = 64, chains, enable_input_d), random chains of 3 MMAs over four
input distributions (normal, wide exponent range with subnormal accumulators, uniformly
random codes, nearly cancelling pairs), and a determinism check (the same job in five
CTAs, a second launch, N = 64 and M = 64 against the full tile). `test_mma_model.py`
checks without a GPU that for every configuration each rule one parameter away from the
measured one (frac +-3, the other rounding, truncation toward minus infinity, the
accumulator added after the products, alignment at the products' leading bits or the
operands' leading bits, groups of K/2 and K/4, units of 1 for the FP4 kinds, and where an
input can show it a subnormal accumulator aligned at its leading bit or a zero one taking
part in the alignment) gives some targeted vector another D word; the GPU run matches the
measured rule on all of them, so it rules each neighbour out. `LKV_MMA_EXPLORE=1` prints
that report per configuration (`LKVMMA` lines), with each neighbour's score on the GPU's
words and the digests of the targeted vectors' D words, which
`tests/ptx/fixtures/mma_targeted.json` records for each target: `test_mma_model.py` checks
the model against them without a GPU.

### Measured pairs

- `sm_100a` (B200): 12.8.93, 13.0.88, 13.3.33, 13.4.92, 13.5.37 (CUDA 12.8, 13.0, 13.3,
  13.4 and 13.5 ptxas); every compiler gives the same D words on every probe.
- `sm_103a` (GB300): 13.0.88, 13.3.33, 13.4.92, 13.5.37; every rule but kind::i8's, the
  same as on sm_100a, and every compiler gives the same D words on every probe (CUDA
  12.8's ptxas does not know sm_103a). Every targeted vector's D word equals sm_100a's.

The CuTe DSLs' embedded compilers (12.9.83, 13.3.27) are not measured: the MMAs of a CuTe
DSL kernel have no contract yet.

### Not covered

No rule (so no contract) for any form value outside `scope` (cta_group::2, A from tensor
memory, MN-major or swizzled operands, whose layout should not change the arithmetic but is
not measured here; sparse MMAs, `.ws`, `.ashift`, a scale-input-d operand, negation,
`.collector::a` reuse, a disable-output-lane operand, scale-factor ids other than 0), for N
other than 64, 128 and 256, kind::f16 with f16 and bf16 operands mixed, kind::mxf4nvf4 with
ue4m3 scales per 32 or with K = 96 (sm_103a), other compilers or targets, and the other
tensor-core instructions (`wgmma`, `mma.sync`). Within the scope
the measured behavior is a function: no output was outside the model and every
neighbouring rule is ruled out for every configuration, so the contract needs no result
sets.

### Extending

A new ptxas or target: run `tests/ptx/test_gpu_mma_numerics.py` on the GPU with the
compiler in `LKV_PTXAS` and `LKV_MMA_EXPLORE=1`. Where the report has no mismatch, no
neighbour that matches every targeted vector, the other compilers' words equal and the
digests the recorded ones, add the pair to every rule's `on` (and, for a new target, its
digests to the fixture); otherwise the target needs rules of its own. A new shape or form
needs probes in that form first. After a change of the probes, record the new digests from
the report.
