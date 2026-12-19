/-
Copyright (c) Meta Platforms, Inc. and affiliates.

This source code is licensed under the MIT license found in the
LICENSE file in the root directory of this source tree.
-/

/-
Tests of lean/KV/Fp.lean (tests/lean/run_all.sh): the vectors of fp_gen.py in $LKV_FP_DIR
(vectors.bin), the exhaustive tables against the digests of $LKV_FP_SPEC (tables.txt), with
LKV_FP_TABLES the full tables of `fp_gen.py --tables`, `.sat` and `.relu` against their
definitions (`badClamps`, not through fp_ref.py), and decode then pack on every code. Each check
prints one `FP ... OK` line or stops with an error.
-/
import KV.Fp.Vectors

open KV.Fp KV.Fp.Vectors

def env (v : String) : IO String := do
  match ← IO.getEnv v with
  | some s => pure s
  | none => throw (IO.userError s!"{v} is not set")

#eval show IO Unit from do
  let d ← IO.FS.readBinFile ((← env "LKV_FP_DIR") ++ "/vectors.bin")
  let t0 ← IO.monoMsNow
  let (n, bad) := runRecords d
  let t1 ← IO.monoMsNow
  for l in bad do IO.println l
  unless bad.isEmpty do throw (IO.userError s!"FP vectors: {bad.size} line(s) above")
  IO.println s!"FP vectors OK: {n} records as fp_ref.py computes them ({t1 - t0} ms)"

#eval show IO Unit from do
  let spec ← IO.FS.readFile (← env "LKV_FP_SPEC")
  let (nt, ne, bad) := runDigests spec
  for l in bad do IO.println l
  unless bad.isEmpty do
    throw (IO.userError s!"FP tables: {bad.size} table(s) differ from fp_ref.py (fp_gen.py --tables DIR, then LKV_FP_TABLES=DIR/tables.bin)")
  IO.println s!"FP tables OK: {nt} exhaustive tables, {ne} entries, digests as fp_ref.py computes them"

#eval show IO Unit from do
  if let some path ← IO.getEnv "LKV_FP_TABLES" then
    let (nt, bad) := runTables (← IO.FS.readBinFile path)
    for l in bad do IO.println l
    unless bad.isEmpty do throw (IO.userError s!"FP full tables: entries differ")
    IO.println s!"FP full tables OK: {nt} tables, every entry as fp_ref.py computes it"

-- `.sat` and `.relu` against their definitions on every format (without fp_ref.py)
#eval show IO Unit from do
  for (f, n) in formats.zip (badClamps formats) do
    unless n == 0 do throw (IO.userError s!"FP clamps: {n} results of {repr f} differ")
  IO.println "FP clamps OK"

-- formats without NaN or infinities: `.sat` maps NaN to +0 and an overflow to 1
#guard pack e2m1 (round e2m1 { sat := true } .nan) == 0
#guard pack e4m3 (round e4m3 { sat := true } (.inf false)) == 0x38
#guard pack e4m3 (round e4m3 { sat := true } (.fin false 1000 0)) == 0x38
#guard pack e4m3 (round e4m3 { relu := true } (.fin true 1000 0)) == 0

-- `.ftz` flushes a result that is tiny after rounding to the precision with an unbounded exponent
-- range (fp_ref.probes(): ftz-after-rounding, ftz-tie-f32, ftz-tie-f16): 2^-126 - 2^-150 + 2^-160
-- rounds to 2^-126 in f32 but is tiny; 2^-126 - 2^-151 and 2^-14 - 2^-26 round up at the precision
#guard cvt f64 f32 { ftz := true } 0x380FFFFFE0080000 == 0
#guard cvt f64 f32 {} 0x380FFFFFE0080000 == 0x00800000
#guard mul f32 { ftz := true } 0x1E918E00 0x21612000 == 0x00800000
#guard mul f16 { ftz := true } 0x1FE0 0x2010 == 0x0400
-- in rp and rm the band lies where the rounding goes away from zero (ftz-after-rounding-rp, -rm,
-- ftz-literal-rp, -rm): 2^-126 - 2^-150 + 2^-160 rounds up to 2^-126 at the precision (not tiny);
-- 0x1FFFF000 x 0x20000800 = 2^-126 - 2^-150 is a value at the precision below 2^-126 (tiny), which
-- rp rounds to 2^-126 in f32
#guard cvt f64 f32 { mode := .rp, ftz := true } 0x380FFFFFE0080000 == 0x00800000
#guard cvt f64 f32 { mode := .rm, ftz := true } 0xB80FFFFFE0080000 == 0x80800000
#guard mul f32 { mode := .rp, ftz := true } 0x1FFFF000 0x20000800 == 0
#guard mul f32 { mode := .rm, ftz := true } 0x9FFFF000 0x20000800 == 0x80000000
#guard mul f32 { mode := .rp } 0x1FFFF000 0x20000800 == 0x00800000

-- packed instructions apply the scalar one per lane: `add.rn.f16x2` (lane 0 in the low half) and
-- `cvt.rn.satfinite.e4m3x2.f32 d, a, b` (a in the upper byte)
#guard lane 16 0 0x3C004000 == 0x4000 && lane 16 1 0x3C004000 == 0x3C00
#guard pack2 16 (add f16 {} (lane 16 1 0x3C004000) (lane 16 1 0x3C003C00))
  (add f16 {} (lane 16 0 0x3C004000) (lane 16 0 0x3C003C00)) == 0x40004200
#guard pack2 8 (cvt f32 e4m3 { satfinite := true } 0x3F800000)
  (cvt f32 e4m3 { satfinite := true } 0x44600000) == 0x387E

-- decode, then pack, gives back every code but the NaNs, on every format of at most 16 bits
#eval show IO Unit from do
  for f in formats do
    if f.width ≤ 16 then
      let n := badRoundTrips f
      unless n == 0 do throw (IO.userError s!"FP round trip: {n} codes of {repr f}")
  IO.println "FP round trip OK"
