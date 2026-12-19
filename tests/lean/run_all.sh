#!/usr/bin/env bash
# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

# run_all.sh: Layer-2 test suite (KIR validator, Lean evaluator, P0 and P1 specs).
#
# Usage: tests/lean/run_all.sh     exit 0 iff every check below passes
#
# 1. kir_negative.py: invalid KIR variants are rejected by frontend/kir.py; ticket_rules.py:
#    the ticket certificate's static conditions (frontend/tickets.py, kir.md change 38).
# 2. For every tests/lean/*.kir.json fixture: emit_lean.py validates it (frontend/kir.py) and
#    turns it into Lean, scripts/run_lean_check.sh checks that file, and
#    * the VERDICT lines printed by KV.runCase equal expected.txt (every input, every spec;
#      a FAIL for which Lean also prints `UNDECIDED <input> <spec>`, a refuted spec without a
#      certain counterexample, is UNDECIDED there);
#    * the THEOREM lines of #lkv_check (lean/KV/Command.lean: `KV.Holds` proved for a PASS,
#      its negation for a FAIL or UNDECIDED) equal the same verdicts, there are no Lean
#      errors, and lean exits 0;
#    * the report contains the counterexample and note text listed in
#      expected_messages.txt (notes are printed as "note: ..." lines and never change a
#      verdict, so a PASS row with an expected note checks that a finding stays a note);
#    * the report contains every line of report_checks.txt for the fixture, and none of its
#      `!`-prefixed ones (texts that must be absent, and lines other than counterexamples
#      and notes, e.g. summaries and NOTES counts).
#    The same for every tests/lean/p0_2 fixture (P0-2 phase contents; written by
#    p0_2/make_fixtures.py into $LKV_TEST_OUT/gen/p0_2) against p0_2/expected.txt (P0-1..P0-5)
#    and p0_2/expected_messages.txt.
# 3. The same for every tests/lean/p1 fixture (P1 KIR, P1-1 TMEM reuse ordered;
#    written by p1/make_fixtures.py into $LKV_TEST_OUT/gen/p1; its P1-1 lines, the KIR may
#    name P1-2 too) against p1/expected.txt (one P1-1 column),
#    p1/expected_messages.txt and p1/report_checks.txt, and for every
#    tests/lean/p1_2 fixture (P1-2 async store sources reuse ordered; written by
#    p1_2/make_fixtures.py into $LKV_TEST_OUT/gen/p1_2) against p1_2/expected.txt (one P1-2
#    column) and its message files, and for every tests/lean/p1_3 fixture (P1-3 async-proxy
#    shared-memory accesses ordered; written by p1_3/make_fixtures.py into
#    $LKV_TEST_OUT/gen/p1_3) against p1_3/expected.txt (one P1-3 column) and its message files.
# 4. The same for every tests/lean/nb fixture (P0-6 KIR, named barriers convergent; written
#    by nb/make_fixtures.py into $LKV_TEST_OUT/gen/nb) against nb/expected.txt (one P0-6
#    column), nb/expected_messages.txt and nb/report_checks.txt.
# 5. The same for every tests/lean/gsync fixture (global synchronization, kir.md change 18;
#    written by gsync/make_fixtures.py into $LKV_TEST_OUT/gen/gsync) against gsync/expected.txt
#    (P0-1..P0-5 and P0-7) and gsync/expected_messages.txt, and for every tests/lean/counters
#    fixture (cluster counters, kir.md change 35; counters/make_fixtures.py) against
#    counters/expected.txt (P0-1..P0-5) and counters/expected_messages.txt, and for every
#    tests/lean/det fixture (P0 KIR with `determinism`, the P2 specs, kir.md change 51; written
#    by det/make_fixtures.py) against det/expected.txt (the P0 specs, P0-7, P2-1..P2-3; a "-"
#    cell: not decided on that input) and its message files.
# 6. The same for every tests/lean/handoff fixture (handoffs through shared memory, kir.md
#    changes 17, 22, 28, 32, 36; written by handoff/make_fixtures.py into $LKV_TEST_OUT/gen/handoff)
#    against handoff/expected.txt (P0-1..P0-5) and handoff/expected_messages.txt.
# 7. The same for every tests/lean/lazy fixture (lazy lets, kir.md change 42;
#    lazy/make_fixtures.py) against lazy/expected.txt (P0-1..P0-5) and lazy/expected_messages.txt,
#    and for every tests/lean/cursors fixture (the cursor certificate, lean/KV/Cursors.lean;
#    cursors/make_fixtures.py) against cursors/expected.txt (P0-1..P0-5 and P0-7) and
#    cursors/expected_messages.txt (its CURSORS lines); cursors/enumerate.py compares the
#    certificate's enumeration of fetch-add orders with a brute force; and for every
#    tests/lean/values fixture (V KIRs, kir.md change 52, whose value statements the P0
#    evaluation passes over; values/make_fixtures.py) against values/expected.txt (P0-1..P0-5)
#    and its message files.
# 8. fast_paths.lean: the evaluator's lane loops give what the zips and lane-state loops they
#    replace give, on synthetic operands, and the barrier ledger's cuts (`mayBeforeReturn`: the
#    warm-started chains and the scan of a lander's slot) and `TxIndex.landed` over landing runs
#    give what their reference helpers give, on synthetic slot ledgers, and the P1 closures
#    (`closuresScc`) what the reference `closuresWith` gives, on synthetic waits. Self-checks
#    (lean/KV/SelfCheck.lean, written after the checks by emit_lean.py --with-selfcheck, so in
#    the same Lean run) on every fixture of 2.-6.: on every input, the evaluation (CTAs in
#    parallel tasks, the fast lane loops) gives the same run, event by event, as the sequential
#    one with the reference loops, every spec's result in the report (from the shared analyses)
#    is the one computed from scratch, and in every cluster of a P1 KIR the pair searches find
#    the pairs of a search that tries every pair, in the same order (TmemReuse.pairs, the window
#    search, on every input of a p1 fixture, where TmemReuse.pairAgg, the tally P1-1 decides on,
#    is the aggregate of its list; StoreReuse.pairs, the cursor search, on every input
#    of a p1_2 fixture, ProxyFence.pairs on every input of a p1_3 fixture, and each wherever the
#    KIR names its spec) and the closures of its specs are those of the reference
#    (`closuresWith`), and on every input that evaluates, every cluster's barrier ledgers (P0's
#    and P1's) are those of the ledger with the reference helpers; one `SELFCHECK <input> OK`
#    line per input. The fixtures of NO_SELFCHECK below have none. emit_shared.py: the
#    emitted Lean's shared terms (`sx<n>`, emit_lean.py --text) are defined before their uses
#    and emits from several threads equal the serial ones. val_real.lean: the equivalence
#    checker of lean/KV/Val decides online softmax (eager and lazy rescale), attention,
#    log-sum-exp and a backward identity equal to their references and catches their bugs,
#    and proves two of them; its size check prints a `VAL` line with timings.
# 9. rand_ledger.py: random cluster kernels of landings, arrivals and waits, each checked with
#    the self-checks on, so that every cluster's barrier ledger is the one the reference helpers
#    give (no expected verdicts: the reference ledger is the oracle).
# 10. load_roundtrip.py: the Lean files above read each fixture's kernel and inputs from data
#    files (frontend/emit_data.py, lean/KV/Load.lean); for every fixture (tests/lean and every
#    generated set) the data files read every KIR key the fixture's Lean terms read
#    (emit_lean.py --text), and the values decoded from them equal the values Lean elaborates
#    from those terms; data the decoder must reject is rejected.
# 11. lean/KV/Fp.lean (the floating-point model): fp/fp_gen.py checks its reference fp/fp_ref.py
#    (against Python floats and a search among the values of each format of at most 16 bits) and
#    writes vectors of every operation x format x mode (edge cases, ties, overflow boundaries,
#    random operands, and the GPU probes of the model's open choices, fp_ref.probes(), whose results
#    it pins) with the codes the reference computes; fp/fp_vectors.lean evaluates them with KV.Fp,
#    computes the exhaustive tables of fp/tables.txt (every pair of e4m3, e5m2 and e2m1
#    codes through the binary operations, every code of the formats of at most 16 bits through
#    the unary ones and cvt) against the reference's digests, checks `.sat` and `.relu` against
#    their definitions, and decode then pack on every code of at most 16 bits.
#
# Generated fixtures, Lean files and outputs are kept in $LKV_TEST_OUT (default ${TMPDIR:-/tmp}/lkv_lean_tests_$USER).
set -uo pipefail

T="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
S="$(cd "$T/../.." && pwd)"
OUT="${LKV_TEST_OUT:-${TMPDIR:-/tmp}/lkv_lean_tests_$(id -un)}"
mkdir -p "$OUT"

failures=0
bad() { echo "run_all: FAIL: $*"; failures=$((failures + 1)); }

# check_theorems NAME OUT WANT STATUS LABELS: the THEOREM lines of OUT of the specs LABELS
# (an extended regular expression) are the VERDICT lines WANT (one theorem per input and spec,
# the negation for a FAIL or UNDECIDED), no Lean error, exit status 0.
check_theorems() {
  local want_thm got_thm nerr
  # shellcheck disable=SC2001  # a per-line anchor
  want_thm="$(sed 's/^VERDICT /THEOREM /; s/ UNDECIDED$/ FAIL/' <<<"$3" | sort)"
  got_thm="$(grep -E "^THEOREM [^ ]* $5 " "$2" | sort)"
  nerr="$(grep -c ': error' "$2")"
  if [[ "$want_thm" != "$got_thm" ]] || (( nerr != 0 )); then
    bad "$1: theorems differ from the expected verdicts, or Lean errors ($nerr errors; see $2)"
    diff <(echo "$want_thm") <(echo "$got_thm") | grep '^[<>]' | sed 's/^/    /'
  fi
  if (( $4 != 0 )); then
    bad "$1: lean exit status $4"
  fi
}

# check_self NAME LEAN OUT [SEARCH]: one `SELFCHECK <input> OK` line in OUT per self-check of
# LEAN (emit_lean.py --with-selfcheck), no DIFF line, each that is not an evaluation error's
# compared the barrier ledgers (lean/KV/SelfCheck.lean 4.), and with SEARCH (TmemReuse,
# StoreReuse, ProxyFence)
# every one of them compared SEARCH.pairs with its reference search (lean/KV/SelfCheck.lean 3.),
# but those of the inputs whose evaluation stops with an error (no pairs to search).
nself=0
npairs=0
nledgers=0
nclosures=0
check_self() {
  local want got n evaluated e
  want="$(grep -c '^#eval KV.SelfCheck.run' "$2")"
  got="$(grep -c '^SELFCHECK .* OK' "$3")"
  if (( want != got )) || grep -q '^SELFCHECK .* DIFF' "$3"; then
    bad "$1: self-check: $got of $want OK (output in $3)"
    grep '^SELFCHECK .* DIFF' "$3" | sed 's/^/    /'
  fi
  evaluated="$(grep '^SELFCHECK .* OK' "$3" | grep -vc ' OK (evaluation error: ')"
  n="$(grep -c '^SELFCHECK .* OK .*same barrier ledgers as the reference helpers in [0-9]* cluster' "$3")"
  (( n == evaluated )) || bad "$1: barrier ledgers not compared with the reference helpers' on $((evaluated - n)) of $evaluated inputs (output in $3)"
  nledgers=$((nledgers + $(grep -oE 'reference helpers in [0-9]+ cluster' "$3" | awk '{s += $4} END {print s + 0}')))
  if [[ -n "${4:-}" ]]; then
    n="$(grep -c "^SELFCHECK .* OK .*$4\.pairs (" "$3")"
    e="$(grep -c '^SELFCHECK .* OK (evaluation error: ' "$3")"
    (( n + e == got )) || bad "$1: $4.pairs not compared with its reference search on $((got - n - e)) of $((got - e)) inputs evaluated (output in $3)"
    n="$(grep -c '^SELFCHECK .* OK .*same closures as the reference in [0-9]* cluster' "$3")"
    (( n + e == got )) || bad "$1: closures not compared with the reference's on $((got - n - e)) of $((got - e)) inputs evaluated (output in $3)"
  fi
  nclosures=$((nclosures + $(grep -oE 'closures as the reference in [0-9]+ cluster' "$3" | awk '{s += $6} END {print s + 0}')))
  nself=$((nself + want))
  npairs=$((npairs + $(grep '^SELFCHECK .* OK' "$3" | grep -oE '(Reuse|Fence)\.pairs \(' | wc -l)))
}

# Fixtures emitted without the self-checks: p1/s2t_drain_scale, 13998 TMEM accesses in one CTA
# for the cost of TmemReuse.pairs (about 2 s; with the reference search, which tries every pair,
# about 12 s more); coverage_scale, outputs of 268M and 1M elements for the cost of P0-3's intervals
# (about 2 s; its per-element reference would take minutes and tens of GB).
NO_SELFCHECK=(p1/s2t_drain_scale coverage_scale)

python3 -I "$T/kir_negative.py" || bad "kir_negative.py"
python3 -I "$T/ticket_rules.py" || bad "ticket_rules.py"
python3 -I "$T/emit_shared.py" || bad "emit_shared.py"
"$S/scripts/build_lean.sh" >/dev/null || { bad "scripts/build_lean.sh"; exit 1; }

# Each check_fixtures call emits and checks the Lean files of its fixtures LKV_TEST_JOBS at a
# time (default: the CPUs, at most 16), each Lean check on LKV_LEAN_THREADS threads (default 2
# here), then compares their outputs one fixture after another.
JOBS="${LKV_TEST_JOBS:-$(n="$(nproc)"; echo $(( n < 16 ? n : 16 )))}"
export S FIXTURE_THREADS="${LKV_LEAN_THREADS:-2}"

# fixture_job KIR LEAN OUT [FLAG]: `emit_lean.py KIR [FLAG] -o LEAN`, then LEAN's Lean check with
# its output in OUT; OUT.status gets Lean's exit status, or `emit` if emit_lean.py failed (its
# output in OUT.emit).
fixture_job() {
  if python3 -I "$S/frontend/emit_lean.py" "$1" ${4:+"$4"} -o "$2" >"$3.emit" 2>&1; then
    LKV_LEAN_THREADS="$FIXTURE_THREADS" "$S/scripts/run_lean_check.sh" "$2" >"$3" 2>&1
    echo $? >"$3.status"
  else
    echo emit >"$3.status"
  fi
}
export -f fixture_job

# check_fixtures SUB KIRS LABEL...: every fixture KIRS/<fixture>.kir.json against the tables of
# tests/lean/SUB (tests/lean itself for an empty SUB): its VERDICT and THEOREM lines of the specs
# LABEL... against expected.txt (one column per LABEL), its report against expected_messages.txt
# and report_checks.txt (if SUB has one), its self-checks; Lean file and output
# $OUT/[SUB_]<fixture>.lean, .out.
nfix=0
nverdicts=0
check_fixtures() {
  local sub="$1" kirs="$2"
  shift 2
  local dir="$T${sub:+/$sub}" labels="$*" re f n name lean out status want got fx line self search
  re="(${labels// /|})"
  case "$sub" in p1) search=TmemReuse ;; p1_2) search=StoreReuse ;; p1_3) search=ProxyFence ;; *) search= ;; esac
  local checks=("$dir/expected_messages.txt")
  [[ -f "$dir/report_checks.txt" ]] && checks+=("$dir/report_checks.txt")
  # every fixture's Lean file emitted and checked, JOBS at a time (fixture_job)
  for f in "$kirs"/*.kir.json; do
    n="$(basename "$f" .kir.json)"
    self=--with-selfcheck
    [[ " ${NO_SELFCHECK[*]} " == *" ${sub:+$sub/}$n "* ]] && self=
    rm -f "$OUT/${sub:+${sub}_}$n.out.status"
    printf '%s\0' "$f" "$OUT/${sub:+${sub}_}$n.lean" "$OUT/${sub:+${sub}_}$n.out" "$self"
  done | xargs -0 -n 4 -P "$JOBS" bash -c 'fixture_job "$@"' _
  for f in "$kirs"/*.kir.json; do
    n="$(basename "$f" .kir.json)"
    name="${sub:+$sub/}$n"
    lean="$OUT/${sub:+${sub}_}$n.lean"
    out="$OUT/${sub:+${sub}_}$n.out"
    nfix=$((nfix + 1))
    status="$(cat "$out.status" 2>/dev/null)"
    if [[ "$status" == emit ]]; then
      cat "$out.emit"
      bad "$name: invalid KIR or emit_lean.py failed (its errors above)"
      continue
    elif [[ -z "$status" ]]; then
      bad "$name: its Lean check did not run"
      continue
    fi

    want="$(awk -v f="$n" -v labels="$labels" 'BEGIN { k = split(labels, L, " ") }
      $1 == f { for (i = 1; i <= k; i++) if ($(i + 2) != "-") printf "VERDICT %s %s %s\n", $2, L[i], $(i + 2) }' \
      "$dir/expected.txt" | sort)"
    # The VERDICT lines of the specs LABEL..., UNDECIDED where Lean printed an UNDECIDED line.
    got="$(awk -v re="^$re\$" '$1 == "UNDECIDED" { u[$2 " " $3] = 1 }
      $1 == "VERDICT" && $3 ~ re { k[++n] = $2 " " $3; v[n] = $4 }
      END { for (i = 1; i <= n; i++) print "VERDICT " k[i] " " ((k[i] in u) ? "UNDECIDED" : v[i]) }' \
      "$out" | sort)"
    if [[ -z "$want" ]]; then
      bad "$name: no rows in ${sub:+$sub/}expected.txt"
      continue
    fi
    if [[ "$want" != "$got" ]]; then
      bad "$name: verdicts differ from ${sub:+$sub/}expected.txt (< expected, > got; output in $out)"
      diff <(echo "$want") <(echo "$got") | grep '^[<>]' | sed 's/^/    /'
    fi
    nverdicts=$((nverdicts + $(grep -c . <<<"$want")))

    check_theorems "$name" "$out" "$want" "$status" "$re"
    check_self "$name" "$lean" "$out" "$search"

    while IFS=' ' read -r fx line; do
      [[ "$fx" == "$n" ]] || continue
      if [[ "$line" == '!'* ]]; then
        if grep -qF -- "${line:1}" "$out"; then bad "$name: report contains: ${line:1}"; fi
      else
        grep -qF -- "$line" "$out" || bad "$name: report lacks: $line"
      fi
    done < <(grep -hv '^#' "${checks[@]}")
  done
}

for sub in p0_2 p1 p1_2 p1_3 nb gsync handoff counters lazy cursors det values; do
  python3 -I "$T/$sub/make_fixtures.py" "$OUT/gen/$sub" || bad "$sub/make_fixtures.py"
done
check_fixtures "" "$T" P0-1 P0-2 P0-3 P0-4 P0-5
# P0-2 fixtures generated at test time: the five P0 verdicts per input against p0_2/expected.txt.
check_fixtures p0_2 "$OUT/gen/p0_2" P0-1 P0-2 P0-3 P0-4 P0-5
# P1 fixtures: one P1-1 verdict per input (KV.runP1, theorem KV.Holds .tmemReuse); every
# self-check compares TmemReuse.pairs with its reference search.
check_fixtures p1 "$OUT/gen/p1" P1-1
# P1-2 fixtures: one P1-2 verdict per input (#lkv_check_p1, theorem KV.Holds .storeReuse); every
# self-check compares StoreReuse.pairs with its reference search.
check_fixtures p1_2 "$OUT/gen/p1_2" P1-2
# P1-3 fixtures: one P1-3 verdict per input (#lkv_check_p1, theorem KV.Holds .proxyFence); every
# self-check compares ProxyFence.pairs with its reference search.
check_fixtures p1_3 "$OUT/gen/p1_3" P1-3
# P0-6 fixtures: one P0-6 verdict per input (#lkv_check_nb, theorem KV.Holds .namedBarriers).
check_fixtures nb "$OUT/gen/nb" P0-6

# Global-synchronization fixtures (kir.md change 18; written by gsync/make_fixtures.py): the five
# P0 verdicts, then P0-7, per input against gsync/expected.txt.
check_fixtures gsync "$OUT/gen/gsync" P0-1 P0-2 P0-3 P0-4 P0-5 P0-7
# Counter fixtures (kir.md change 35; written by counters/make_fixtures.py): the five P0
# verdicts per input against counters/expected.txt.
check_fixtures counters "$OUT/gen/counters" P0-1 P0-2 P0-3 P0-4 P0-5
# Lazy-let fixtures (kir.md change 42; written by lazy/make_fixtures.py): the five P0
# verdicts per input against lazy/expected.txt.
check_fixtures lazy "$OUT/gen/lazy" P0-1 P0-2 P0-3 P0-4 P0-5
# Cursor-certificate fixtures (lean/KV/Cursors.lean; written by cursors/make_fixtures.py): the
# P0 verdicts and P0-7 per input against cursors/expected.txt, the CURSORS lines against
# cursors/expected_messages.txt, and the enumerations against a brute force (enumerate.py).
check_fixtures cursors "$OUT/gen/cursors" P0-1 P0-2 P0-3 P0-4 P0-5 P0-7
python3 -I "$T/cursors/enumerate.py" >"$OUT/cursors_enumerate.out" 2>&1 ||
  bad "cursors/enumerate.py (output in $OUT/cursors_enumerate.out)"
# V KIR fixtures (kir.md change 52; written by values/make_fixtures.py): the five P0 verdicts per
# input against values/expected.txt, the value statements passed over.
check_fixtures values "$OUT/gen/values" P0-1 P0-2 P0-3 P0-4 P0-5

# Handoff fixtures (kir.md changes 17, 22, 28, 32, 36; written by handoff/make_fixtures.py): the five P0
# verdicts per input against handoff/expected.txt.
check_fixtures handoff "$OUT/gen/handoff" P0-1 P0-2 P0-3 P0-4 P0-5

# KV.Profile on a kernel with asynchronous handoff puts (async_relay's first input, t3): a
# cluster at a time, its putters first, every CTA and every phase after the CTA loop.
python3 -I - "$OUT/gen/handoff/async_relay.kir.json" "$OUT/profile_async.kir.json" <<'PY' || bad "profile: no async_relay fixture"
import json, sys
k = json.load(open(sys.argv[1]))
k["case"]["inputs"] = k["case"]["inputs"][:1]
json.dump(k, open(sys.argv[2], "w"))
PY
rm -f "$OUT/profile_async.log"
python3 -I "$S/frontend/emit_lean.py" "$OUT/profile_async.kir.json" --profile "$OUT/profile_async.log" \
  -o "$OUT/profile_async.lean" && "$S/scripts/run_lean_check.sh" "$OUT/profile_async.lean" >"$OUT/profile_async.out" 2>&1 ||
  bad "profile of async_relay: lean failed (output in $OUT/profile_async.out)"
grep -q '^PHASE ctas .* (2 of 2) rss=' "$OUT/profile_async.log" && grep -q '^PHASE decide.P0-5 ' "$OUT/profile_async.log" &&
  ! grep -q '^ERROR' "$OUT/profile_async.log" ||
  bad "profile of async_relay: not every CTA and phase (log in $OUT/profile_async.log)"

# P2 fixtures (kir.md change 51; written by det/make_fixtures.py): P0 KIRs with `determinism`, the
# P0 verdicts, P0-7 with sync tensors, P2-1, P2-2 on CLC schedule inputs and P2-3 per input
# against det/expected.txt ("-": not decided on the input).
check_fixtures det "$OUT/gen/det" P0-1 P0-2 P0-3 P0-4 P0-5 P0-7 P2-1 P2-2 P2-3

# 8. self-checks
"$S/scripts/run_lean_check.sh" "$T/fast_paths.lean" >"$OUT/fast_paths.out" 2>&1 || bad "fast_paths.lean (output in $OUT/fast_paths.out)"
grep -q "error" "$OUT/fast_paths.out" && bad "fast_paths.lean: errors (output in $OUT/fast_paths.out)"
"$S/scripts/run_lean_check.sh" "$T/val_real.lean" >"$OUT/val_real.out" 2>&1 || bad "val_real.lean (output in $OUT/val_real.out)"
grep -q "error" "$OUT/val_real.out" && bad "val_real.lean: errors (output in $OUT/val_real.out)"

# 9. random cluster kernels
python3 -I "$T/rand_ledger.py" "$OUT/rand" || bad "rand_ledger.py"

# 10. KIR data files
python3 -I "$T/load_roundtrip.py" "$OUT/roundtrip" "$T" "$OUT"/gen/*/ || bad "load_roundtrip.py"

# 11. the floating-point model
python3 -I "$T/fp/fp_gen.py" "$OUT/fp" >"$OUT/fp_gen.out" 2>&1 || bad "fp/fp_gen.py (output in $OUT/fp_gen.out)"
LKV_FP_DIR="$OUT/fp" LKV_FP_SPEC="$T/fp/tables.txt" "$S/scripts/run_lean_check.sh" "$T/fp/fp_vectors.lean" \
  >"$OUT/fp_vectors.out" 2>&1 || bad "fp/fp_vectors.lean (output in $OUT/fp_vectors.out)"
for check in vectors tables clamps 'round trip'; do
  grep -q "^FP $check OK" "$OUT/fp_vectors.out" || bad "fp/fp_vectors.lean: no FP $check OK line (output in $OUT/fp_vectors.out)"
done

if (( failures )); then
  echo "run_all: $failures check(s) failed ($nfix fixtures, outputs in $OUT)"
  exit 1
fi
echo "run_all: OK: $nfix fixtures, $nverdicts (input, spec) verdicts as expected, theorems match, counterexample, note and report-check texts as expected; $nself self-checked inputs, the barrier ledgers of $nledgers clusters, the pair searches (TmemReuse.pairs, StoreReuse.pairs, ProxyFence.pairs) on $npairs, the P1 closures of $nclosures (spec, cluster) pairs"
