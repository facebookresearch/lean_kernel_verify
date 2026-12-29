# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""End-to-end tests of scripts/lkv.py: frontends, KIR contract, Lean checks, reports.

    python3 -I tests/e2e/test_e2e.py [-k NAME]      (about 2 minutes; buck2 + Lean, no GPU)

* Unit (no buck2, no Lean, a second): lkv.py's reading of Lean output, its report and
  its command line. Notes are never counterexamples and never change a verdict; a PASS
  needs a proved theorem (Lean's exit status, its errors and the refuted theorems must
  agree); every note count is accounted for; notes are grouped by source line; a refuted
  spec is FAIL unless Lean marks it `UNDECIDED` (no certain counterexample: a role trace
  stopped at an out-of-bounds metadata load, P1-1 U1 pairs, an evaluation error that is
  not a kernel error); an evaluation error's kind decides its specs (kernel error: FAIL,
  model limit: UNDECIDED, unexpected: ERROR), and an INCONSISTENT verdict is an ERROR; a
  variant without verdicts is UNDECIDED if the frontend refuses it by design, else an
  ERROR (a refused all-preferred cluster geometry `<spec>@cluster<dims>` for the inputs
  of its spec; once a checked KIR has sync tensors, for P0-7 too); both frontends'
  report.json are read alike (to_kir's gives a result it
  did not reach as an error), and a frontend that wrote none failed; the outcome
  and exit status are FAIL (1) on
  any FAIL, else ERROR (2) on any failure, else UNDECIDED (0) on anything a known limit
  leaves open, else PASS (0); the P1 specs' ERRORs always count, their FAIL and
  UNDECIDED only with --p1-strict; a preferred geometry's P1-2 KIR
  (`<spec>@cluster<dims>.p1.json`) is a P1 variant of its own; inputs the host rejects
  count as none; an export's revision marker names the analyzed revision;
  --target reaches the TTGIR dump and is refused for CuTe cases (exit status 2, never 1);
  --no-p1 reaches the frontends (LKV_P1=0 for the TTGIR to_kir, --no-p1 for the CuTe
  binary), and without it the TTGIR to_kir gets LKV_P1=1 whatever the shell's value;
  `run` translates with --frontend, else $LKV_FRONTEND, else ptx (both families);
  the report renders the frontend's environment record and the TLX/Triton dump's compile
  settings (report.json `compile`) and generated sources (`generated_sources`, whose
  lines the report reads in the dump's copy), and there marks the source lines of the CuTe DSL 4.4.2
  PTX translation (LKV_FRONTEND=ptx) best effort (report.json `loc_quality`; a legacy
  report has no such key).
* lean_fixtures: `lkv.py check` on tests/lean/*.kir.json gives the verdicts of
  tests/lean/expected.txt (FAIL where it says UNDECIDED), and lkv files every text of
  tests/lean/expected_messages.txt under the right kind: a `note: ` text among the notes
  and never among the counterexamples, any other text among the counterexamples or the
  evaluation error. Every evaluation error has the kind tests/lean/eval_errors and
  segmented_gload bad_layout pin, and every spec of its input that kind's outcome; the
  UNDECIDED outcomes are exactly the specs expected.txt marks UNDECIDED, less those of an
  unexpected evaluation error (ERROR), and those no evaluation error stopped (inputs whose
  assumption does not hold, KIR change 16, or with an out-of-bounds metadata load, a barrier
  ledger that does not converge, another CTA's bytes that balance only if a landing
  completes a later phase than its issue order shows) list nothing but the `not decided`
  line (the certain counterexamples of a CTA where no trace stopped stay FAILs).
* probe_tlx / probe_cute: the probe kernels of kernels/ through the real TTGIR and CuTe
  frontends (`lkv.py run`), with degenerate inputs (an empty tensor, fewer elements than
  one block). The seeded bugs (a floor grid; threads past the end) must be the only FAILs.
  An input the host rejects (a `raise` in its validation) and, for TLX, one it makes no
  launch for are listed as rejected with the reason; the other inputs still get verdicts.
  The shell sets a TRITON_* and a CUTE_DSL_* variable: the frontend must drop both and
  the report must list them as ignored shell values. Each probe runs twice, by default
  and in the other translation: probe_tlx in the PTX translation (KIR `ir` "ptx") and with
  `--frontend legacy` (KIR `ir` "ttgir"), probe_cute in the PTX translation (KIR `ir`
  "ptx") and with `--frontend legacy` (KIR `ir` "cute-mlir"), with the same verdicts; the
  report names the translation.

Outputs: $LKV_E2E_OUT (default ${TMPDIR:-/tmp}/lkv_e2e_$USER), one directory per test.
"""

from __future__ import annotations

import argparse
import getpass
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.dont_write_bytecode = True  # keep the skill tree free of __pycache__
HERE = Path(__file__).resolve().parent
SKILL = HERE.parents[1]
LKV = SKILL / "scripts" / "lkv.py"
OUT = Path(
    os.environ.get(
        "LKV_E2E_OUT", f"{tempfile.gettempdir()}/lkv_e2e_{getpass.getuser()}"
    )
)
SPECS = [f"P0-{n}" for n in range(1, 6)]

_spec = importlib.util.spec_from_file_location("lkv", LKV)
lkv_py = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(lkv_py)


def lkv(cmd: str, name: str, *args: str, env: dict | None = None) -> dict:
    """Run `lkv.py cmd args` into OUT/name, with `env` added to the environment (less a
    shell LKV_FRONTEND: `run` takes the default translation unless args say otherwise);
    return its report.json, whose result gives the exit status (0, 1 and 2 all write one)."""
    out = OUT / name
    shell = {k: v for k, v in os.environ.items() if k != "LKV_FRONTEND"}
    r = subprocess.run(
        [sys.executable, "-I", str(LKV), cmd, *args, "--out", str(out)],
        env={**shell, **(env or {})},
    )
    if r.returncode not in (0, 1, 2) or not (out / "report.json").exists():
        raise AssertionError(f"lkv.py {cmd} exited {r.returncode}; see {out}")
    report = json.loads((out / "report.json").read_text())
    assert report["result"]["exit_status"] == r.returncode, (report["result"], r)
    return report


def runs(report: dict) -> dict:
    """{(variant, input): {spec: verdict}} over every checked variant; no unchecked ones."""
    assert not report["frontend_failures"], report["frontend_failures"]
    out = {}
    for v in report["variants"]:
        assert v["status"] == "checked", (v["variant"], v["status"], v.get("error"))
        for i in v["inputs"]:
            out[(v["variant"], i["name"])] = {
                s: i["specs"][s]["verdict"] for s in SPECS
            }
    return out


def failing(verdicts: dict) -> set:
    return {s for s, v in verdicts.items() if v != "PASS"}


def kir_irs(report: dict) -> set:
    """The `ir` of every KIR a report's variants were checked from."""
    return {json.loads(Path(v["kir"]).read_text())["ir"] for v in report["variants"]}


def runs_of_report(report: dict) -> list:
    """(variant, input) pairs of a report's checked variants."""
    return [(v, i) for v in report["variants"] for i in v.get("inputs", [])]


# The first line Lean lists for a spec an input does not decide (lean/KV/Check.lean).
NOT_DECIDED_HEAD = "not decided on this input"
# The kind of every evaluation error of tests/lean (lean/KV/Eval.lean `ErrKind`).
EVAL_ERROR_KINDS = {
    ("eval_errors", "assert_fail"): "kernel",
    ("eval_errors", "barrier_index"): "kernel",
    ("barrier_place", "outside"): "kernel",
    ("inval_lifetime", "wait_after"): "kernel",
    ("inval_lifetime", "inval_twice"): "kernel",
    ("inval_reinit", "wait_after_inval"): "kernel",
    ("inval_reinit", "other_role"): "limit",
    ("inval_reinit", "other_init"): "limit",
    ("eval_errors", "for_step_zero"): "kernel",
    ("eval_errors", "negative_grid"): "kernel",
    ("eval_errors", "div_zero"): "limit",
    ("eval_errors", "tensor_div_zero_masked"): "limit",
    ("eval_errors", "while_bound"): "unexpected",
    ("eval_errors", "meta_missing_value"): "unexpected",
    ("eval_errors", "meta_negative_offset"): "unexpected",
    ("eval_errors", "negative_barrier_num"): "unexpected",
    ("segmented_gload", "bad_layout"): "unexpected",
    ("cluster_launch", "grid3"): "kernel",
    ("cluster_remote_arrive", "rank_outside_cluster"): "kernel",
    ("cluster_dsmem_relay", "negative_bytes"): "unexpected",
    ("handoff", "overwritten"): "limit",
    ("handoff", "other_arrival"): "limit",
    ("handoff", "read_before_wait"): "limit",
    ("handoff", "no_value"): "limit",
    ("handoff", "parity_order"): "limit",
    ("handoff_group", "parts_differ"): "limit",
    ("handoff_ring", "wrap_unordered"): "limit",
    ("handoff_ring", "wrong_element"): "limit",
    ("metadata_written", "same_cta"): "limit",
    ("metadata_written", "other_cta"): "limit",
    ("tma_wrap_meta", "wrap"): "limit",
}


def render(f: dict) -> str:
    return f"{f['loc']}: {f['context']}: {f['msg']}"


def markdown(report: dict) -> str:
    """report.md of `report` (lkv.py markdown), with the result write_report gives it."""
    return lkv_py.markdown({**report, "result": lkv_py.result(report)})


def env_section(md: str) -> str:
    """The 'Environment of the frontend run' section of a report.md."""
    return md.split("## Environment of the frontend run")[1].split("\n## ")[0]


# Compiler switches in the shell of a probe run: the frontend must not use them.
SHELL_ENV = {"TRITON_LKV_E2E_SHELL": "ignored", "CUTE_DSL_LKV_E2E_SHELL": "ignored"}


# Lean output as lean/KV/Check.lean prints it, for input "a" of a one-input KIR: P0-1
# passes with notes (5 notes, 2 printed), P0-3 fails (its theorem is refuted) and has a
# note.
P0_3_FAIL = """\
P0-3 output coverage exactly once: FAIL
  k.py:9: cta (0,0,0) role r: gstore y: 1 element(s) outside the intended region (rows [7, 8))
  ... 2 more
"""
REFUTATION = """\
/tmp/k.lean:40:1: error: Tactic `native_decide` evaluated that the proposition
  KV.Holds KV.SpecId.coverage kernel input0_a
is false
"""
LEAN_OUT = (
    """\
== k / input a
grid (1,1,1): 1 CTA(s) x 1 role(s), 3 events
P0-1 global accesses in bounds: PASS
  note: k.py:5: cta (0,0,0) role r: gload x: read spill: rows [8, 9) outside segment batch=0 is rows [0, 8)
  note: k.py:7: cta (0,0,0) role r: gload x: read spill: rows [8, 9) outside segment batch=0 is rows [0, 8)
  note: ... 3 more
P0-2 role trip-count agreement: PASS
"""
    + P0_3_FAIL
    + """\
  note: ?: tensor z: intended_writes is "unchecked": P0-3 checks nothing for this tensor
P0-4 mbarrier protocol: PASS
P0-5 mask-elision soundness: PASS
VERDICT a P0-1 PASS
VERDICT a P0-2 PASS
VERDICT a P0-3 FAIL
VERDICT a P0-4 PASS
VERDICT a P0-5 PASS
NOTES a P0-1 5
NOTES a P0-3 1
"""
    + REFUTATION
)
ONE_INPUT = {"case": {"inputs": [{"name": "a"}]}}

# Input "a" stops at an out-of-bounds metadata load (tests/lean/meta_oob_load): P0-1
# fails with the load, P0-3 fails with a certain double write, and P0-2, P0-4 and P0-5,
# with nothing certain, are undecided.
NOT_DECIDED = (
    "oob.py:5: cta (1,0,0) role default: not decided on this input: 1 role trace(s) stop "
    "at an out-of-bounds metadata load (P0-1), so their later events are unknown; the "
    "lines of this spec that are not `not decided` lines are certain counterexamples"
)
UNDECIDED_OUT = (
    f"""\
== k / input a
grid (2,1,1): 2 CTA(s) x 1 role(s), 3 events; 1 role trace(s) stop at an out-of-bounds metadata load, so P0-2..P0-5 are not decided
P0-1 global accesses in bounds: FAIL
  oob.py:5: cta (1,0,0) role default: load meta[1] outside the metadata tensor (shape [1]): an out-of-bounds global read
P0-2 role trip-count agreement: FAIL
  {NOT_DECIDED}
P0-3 output coverage exactly once: FAIL
  {NOT_DECIDED}
  ?: tensor out: 1 element(s) written more than once by plain stores (rows [0, 1))
P0-4 mbarrier protocol: FAIL
  {NOT_DECIDED}
P0-5 mask-elision soundness: FAIL
  {NOT_DECIDED}
"""
    + "".join(f"VERDICT a {label} FAIL\n" for label in SPECS)
    + "".join(f"UNDECIDED a {label}\n" for label in ("P0-2", "P0-4", "P0-5"))
    + "".join(
        REFUTATION.replace("coverage", spec)
        for spec in ("bounds", "tripCount", "coverage", "barrier", "maskElision")
    )
)


def eval_error_out(kind: str, msg: str, consequence: str) -> str:
    """Lean's output for input "a" stopped by an evaluation error of `kind`: every theorem
    is refuted; only a kernel error is certain (no `UNDECIDED` lines)."""
    return (
        f"== k / input a\nevaluation error ({kind}): k.py:6: cta (0,0,0) role r: {msg} "
        f"({consequence})\n"
        + "".join(f"{label} {lkv_py.TITLES[label]}: FAIL\n" for label in SPECS)
        + "".join(f"VERDICT a {label} FAIL\n" for label in SPECS)
        + (
            ""
            if kind == "kernel error"
            else "".join(f"UNDECIDED a {label}\n" for label in SPECS)
        )
        + "".join(
            REFUTATION.replace("coverage", spec)
            for spec in ("bounds", "tripCount", "coverage", "barrier", "maskElision")
        )
    )


EVAL_ERRORS = {
    "kernel error": eval_error_out(
        "kernel error",
        "device assert failed: X must not be 7",
        "a certain error of the kernel on this input: every spec FAILs",
    ),
    "model limit": eval_error_out(
        "model limit",
        "division by zero: sdiv(100, 0)",
        "a limit of the model: no spec is decided on this input; not an error",
    ),
    "unexpected": eval_error_out(
        "unexpected",
        "while loop exceeds max_iters = 10",
        "the case or LKV needs a fix: no spec is decided on this input",
    ),
}
# A model limit after a role's certain out-of-bounds load (Lean `EvalError.certainStop`):
# P0-1 FAILs with the load, the other specs are undecided.
CERTAIN_STOP = (
    "== k / input a\nevaluation error (model limit): k.py:9: cta (0,0,0) role c: handoff A: its "
    "putter role recorded no value at its arrive 1 on full[0] (a limit of the model: no spec but "
    "P0-1 is decided on this input, whose certain counterexample an earlier role's out-of-bounds "
    "access gives)\n"
    + "".join(f"{label} {lkv_py.TITLES[label]}: FAIL\n" for label in SPECS).replace(
        "in bounds: FAIL\n",
        "in bounds: FAIL\n  k.py:5: cta (0,0,0) role p: load m[4] outside the metadata tensor "
        "(shape [4]): an out-of-bounds global read, by a role whose values the input fixes, "
        "so certain\n",
    )
    + "".join(f"VERDICT a {label} FAIL\n" for label in SPECS)
    + "".join(f"UNDECIDED a {label}\n" for label in SPECS if label != "P0-1")
    + "".join(
        REFUTATION.replace("coverage", spec)
        for spec in ("bounds", "tripCount", "coverage", "barrier", "maskElision")
    )
)
# LEAN_OUT as `#lkv_check` prints it (lean/KV/Command.lean): no refuted theorem, one THEOREM
# line per spec (the negation of P0-3's `KV.Holds` is proved), exit status 0.
THEOREMS = "".join(
    f"THEOREM a {label} {'FAIL' if label == 'P0-3' else 'PASS'}\n" for label in SPECS
)
LKV_CHECK_OUT = LEAN_OUT.replace(REFUTATION, "") + THEOREMS
# LEAN_OUT with every spec proved.
PASSING = (
    LEAN_OUT.replace(REFUTATION, "")
    .replace(P0_3_FAIL, "P0-3 output coverage exactly once: PASS\n")
    .replace("VERDICT a P0-3 FAIL", "VERDICT a P0-3 PASS")
)
# dump.json "env" of a TTGIR dump (frontend/ttgir/host_env.py).
ENV = {
    "case": {"FLASH_ATTENTION_ARCH": "sm_100"},
    "own": {"TRITON_CACHE_DIR": "/tmp/c"},
    "unset": {"TRITON_X": "1"},
    "read_by_sources": ["FA_CLC", "FLASH_ATTENTION_ARCH"],
    "effective": {"FLASH_ATTENTION_ARCH": "sm_100", "TRITON_CACHE_DIR": "/tmp/c"},
    "triton_cache_invalidating": {},
}


class Unit(unittest.TestCase):
    def test_rawptx_case(self):
        # a case with "frontend": "rawptx" runs the raw-PTX frontend, its report target
        # from its `arch`; the others keep theirs
        raw = {"frontend": "rawptx", "arch": "sm_103a"}
        self.assertEqual(lkv_py.frontend_of(raw), "rawptx")
        self.assertEqual(lkv_py.frontend_of({"builder": "b.py:f"}), "cute")
        self.assertEqual(lkv_py.frontend_of({"module": "m"}), "ttgir")
        self.assertEqual(lkv_py._arch_target(raw), "sm_103")
        self.assertEqual(lkv_py._arch_target({**raw, "arch": "sm_100a"}), "sm_100")
        self.assertIsNone(lkv_py._arch_target({"arch": "sm_103a"}))
        self.assertEqual(
            lkv_py.translation_of(raw), os.environ.get("LKV_FRONTEND") or "ptx"
        )

    def test_rawptx_locations_are_ptx_lines(self):
        # a KIR location `<kernel dir>/<spec>.ptx:<line>` names a line of the PTX the dump
        # wrote, with the `.loc` file:line in effect there
        with tempfile.TemporaryDirectory() as d:
            fe = Path(d)
            (fe / "k0_k").mkdir()
            (fe / "k0_k" / "s.ptx").write_text(
                '.file 1 "/src/a/k.py"\n.loc 1 7 0\n    st.global.b32 [%rd1], %r1;\n'
                ".loc 1 0 0\n    ret;\n"
            )
            src = lkv_py.Sources(None, None, fe)
            self.assertEqual(src.resolve("k0_k/s.ptx:3"),
                             (f"{fe}/k0_k/s.ptx:3", "st.global.b32 [%rd1], %r1;    [.loc k.py:7]"))  # fmt: skip
            self.assertEqual(
                src.resolve("k0_k/s.ptx:5"), (f"{fe}/k0_k/s.ptx:5", "ret;")
            )
            self.assertEqual(src.resolve("k0_k/t.ptx:1"), (None, None))
            # without the frontend directory a .ptx location resolves as a source file
            self.assertEqual(lkv_py.Sources(None).resolve("k0_k/s.ptx:3"), (None, None))

    def test_notes_are_not_counterexamples(self):
        (inp,) = lkv_py.parse_lean(LEAN_OUT, ONE_INPUT, 1)
        bounds, coverage = inp["specs"]["P0-1"], inp["specs"]["P0-3"]
        self.assertEqual(bounds["verdict"], "PASS")
        self.assertEqual(bounds["counterexamples"], [])
        self.assertEqual([n["loc"] for n in bounds["notes"]], ["k.py:5", "k.py:7"])
        self.assertEqual((bounds["notes_more"], bounds["note_count"]), (3, 5))
        self.assertTrue(bounds["notes"][0]["msg"].startswith("gload x: read spill"))
        self.assertEqual(coverage["verdict"], "FAIL")
        self.assertEqual([c["loc"] for c in coverage["counterexamples"]], ["k.py:9"])
        self.assertEqual(coverage["more"], 2)
        self.assertEqual(
            [(n["loc"], n["context"]) for n in coverage["notes"]], [("?", "tensor z")]
        )
        others = {s["verdict"] for label, s in inp["specs"].items() if label != "P0-3"}
        self.assertEqual(others, {"PASS"})

    def test_every_note_is_accounted_for(self):
        text = LEAN_OUT.replace("NOTES a P0-1 5", "NOTES a P0-1 6")
        with self.assertRaisesRegex(RuntimeError, "NOTES gives 6 notes"):
            lkv_py.parse_lean(text, ONE_INPUT, 1)
        text = LEAN_OUT.replace("NOTES a P0-3 1\n", "")
        with self.assertRaisesRegex(RuntimeError, "NOTES gives 0 notes"):
            lkv_py.parse_lean(text, ONE_INPUT, 1)

    def test_pass_needs_a_proved_theorem(self):
        # Lean failed or was killed after printing the #eval report: no verdicts at all.
        unproved = LEAN_OUT.replace(REFUTATION, "")
        for status in (1, -9):
            with self.assertRaisesRegex(RuntimeError, f"exited with status {status}"):
                lkv_py.parse_lean(unproved, ONE_INPUT, status)
        with self.assertRaisesRegex(RuntimeError, "exited with status 0"):
            lkv_py.parse_lean(LEAN_OUT, ONE_INPUT, 0)
        other_error = LEAN_OUT + "/tmp/k.lean:9:0: error: unknown identifier\n"
        with self.assertRaisesRegex(RuntimeError, "1 error"):
            lkv_py.parse_lean(other_error, ONE_INPUT, 1)
        # The #eval report says FAIL but the theorem was proved: not a PASS either.
        (inp,) = lkv_py.parse_lean(unproved, ONE_INPUT, 0)
        self.assertEqual(inp["specs"]["P0-3"]["verdict"], "INCONSISTENT")
        self.assertEqual(inp["specs"]["P0-3"]["outcome"], "ERROR")
        self.assertEqual(inp["specs"]["P0-1"]["verdict"], "PASS")
        self.assertEqual(inp["specs"]["P0-1"]["outcome"], "PASS")
        # Lean never marks a proved theorem undecided.
        with self.assertRaisesRegex(RuntimeError, "UNDECIDED, but proved"):
            lkv_py.parse_lean(LEAN_OUT + "UNDECIDED a P0-1\n", ONE_INPUT, 1)

    def test_representative_schedule_pass_is_undecided(self):
        # kir.md change 18: on the representative claim schedule every PASS is undecided (a
        # spec may depend on which work a CTA claims); a FAIL stays, noted.
        k = {**ONE_INPUT, "representative": ["claims"]}
        (inp,) = lkv_py.parse_lean(LEAN_OUT, k, 1)
        outcomes = {label: s["outcome"] for label, s in inp["specs"].items()}
        self.assertEqual(outcomes, {"P0-1": "UNDECIDED", "P0-2": "UNDECIDED", "P0-3": "FAIL",
                                    "P0-4": "UNDECIDED", "P0-5": "UNDECIDED"})  # fmt: skip
        self.assertIn("PASS on one feasible schedule only",
                      inp["specs"]["P0-1"]["counterexamples"][-1]["msg"])  # fmt: skip
        self.assertIn(
            "witnessed by a feasible schedule", inp["specs"]["P0-3"]["notes"][-1]["msg"]
        )

    def test_ticket_certificate_keeps_the_verdicts(self):
        # kir.md change 38: an input whose ticket certificate Lean proved keeps its verdicts,
        # noted; one it could not certify is undecided as before, with the reason.
        k = {**ONE_INPUT, "representative": ["claims"]}
        (inp,) = lkv_py.parse_lean(LEAN_OUT + "SCHEDULES a certified (4 runs)\n", k, 1)
        outcomes = {label: s["outcome"] for label, s in inp["specs"].items()}
        self.assertEqual(outcomes, {"P0-1": "PASS", "P0-2": "PASS", "P0-3": "FAIL",
                                    "P0-4": "PASS", "P0-5": "PASS"})  # fmt: skip
        self.assertIn("ticket certificate evaluated 4 run(s)",
                      inp["specs"]["P0-1"]["notes"][-1]["msg"])  # fmt: skip
        (inp,) = lkv_py.parse_lean(
            LEAN_OUT + "SCHEDULES a not certified: the data accesses differ\n", k, 1
        )
        self.assertEqual(inp["specs"]["P0-1"]["outcome"], "UNDECIDED")
        self.assertIn("ticket certificate: the data accesses differ",
                      inp["specs"]["P0-1"]["counterexamples"][-1]["msg"])  # fmt: skip
        # another input's certificate leaves this one undecided
        (inp,) = lkv_py.parse_lean(LEAN_OUT + "SCHEDULES b certified (4 runs)\n", k, 1)
        self.assertEqual(inp["specs"]["P0-1"]["outcome"], "UNDECIDED")

    def test_cursor_certificate_keeps_the_passes(self):
        # lean/KV/Cursors.lean: an input whose cursor certificate Lean proved keeps its PASSes,
        # noted; its FAIL stays witnessed by the representative schedule (never certified); one
        # it could not certify is undecided as before, with the reason; either certificate
        # suffices, the ticket one read first.
        k = {**ONE_INPUT, "representative": ["claims"]}
        (inp,) = lkv_py.parse_lean(
            LEAN_OUT + "CURSORS a certified (4 runs, 11 node evaluations)\n", k, 1
        )
        outcomes = {label: s["outcome"] for label, s in inp["specs"].items()}
        self.assertEqual(outcomes, {"P0-1": "PASS", "P0-2": "PASS", "P0-3": "FAIL",
                                    "P0-4": "PASS", "P0-5": "PASS"})  # fmt: skip
        self.assertIn("cursor certificate evaluated every order of the fetch-adds (4 complete run(s))",
                      inp["specs"]["P0-1"]["notes"][-1]["msg"])  # fmt: skip
        self.assertIn(
            "witnessed by a feasible schedule", inp["specs"]["P0-3"]["notes"][-1]["msg"]
        )
        why = "the claim orders need more than 512 runs: at least 924 orders estimated from the representative run"
        (inp,) = lkv_py.parse_lean(LEAN_OUT + f"CURSORS a not certified: {why}\n", k, 1)
        self.assertEqual(inp["specs"]["P0-1"]["outcome"], "UNDECIDED")
        self.assertIn(f"cursor certificate: {why}",
                      inp["specs"]["P0-1"]["counterexamples"][-1]["msg"])  # fmt: skip
        both = "SCHEDULES a not certified: w: a claim value is used\nCURSORS a certified (4 runs, 11 node evaluations)\n"
        (inp,) = lkv_py.parse_lean(LEAN_OUT + both, k, 1)
        self.assertEqual(inp["specs"]["P0-1"]["outcome"], "PASS")
        both = "SCHEDULES a certified (2 runs)\nCURSORS a not certified: the claimed word w is also stored to\n"
        (inp,) = lkv_py.parse_lean(LEAN_OUT + both, k, 1)
        self.assertEqual(inp["specs"]["P0-1"]["outcome"], "PASS")
        self.assertIn("ticket certificate evaluated 2 run(s)",
                      inp["specs"]["P0-1"]["notes"][-1]["msg"])  # fmt: skip
        # another input's certificate leaves this one undecided
        (inp,) = lkv_py.parse_lean(
            LEAN_OUT + "CURSORS b certified (4 runs, 11 node evaluations)\n", k, 1
        )
        self.assertEqual(inp["specs"]["P0-1"]["outcome"], "UNDECIDED")

    def test_certificate_file_failure_leaves_inputs_uncertified(self):
        # lkv.py runs the certificate commands in a Lean file of their own (`run_certs`): its
        # timeout or failure gives each certificate of each input without a line a "not
        # certified" one (`certificate_text`), so the input's PASSes are UNDECIDED with the
        # reason and its FAILs stay; the lines the file did print are kept.
        k = {**ONE_INPUT, "representative": ["claims"]}

        def kinds(k):
            return ["SCHEDULES", "CURSORS"]

        with mock.patch.object(lkv_py.emit_lean, "certificate_kinds", kinds):
            late = lkv_py.certificate_text(
                k, "", "the certificate file timed out after 5 s"
            )
            kept = lkv_py.certificate_text(
                k, "CURSORS a certified (4 runs, 11 node evaluations)\n", "it failed"
            )
        self.assertEqual(
            late,
            "SCHEDULES a not certified: the certificate file timed out after 5 s\n"
            "CURSORS a not certified: the certificate file timed out after 5 s\n",
        )
        (inp,) = lkv_py.parse_lean(LEAN_OUT + late, k, 1)
        self.assertEqual(inp["specs"]["P0-1"]["outcome"], "UNDECIDED")
        self.assertEqual(inp["specs"]["P0-1"]["verdict"], "PASS")
        self.assertIn("cursor certificate: the certificate file timed out after 5 s",
                      inp["specs"]["P0-1"]["counterexamples"][-1]["msg"])  # fmt: skip
        self.assertEqual(inp["specs"]["P0-3"]["outcome"], "FAIL")
        (inp,) = lkv_py.parse_lean(LEAN_OUT + kept, k, 1)
        self.assertEqual(inp["specs"]["P0-1"]["outcome"], "PASS")

    def test_certificate_lines_follow_an_unterminated_output(self):
        # lkv.py appends the certificate file's lines to the checks' output (`run_lean`,
        # `with_certs`): an output that does not end in a newline must not swallow the first
        # of them.
        k = {**ONE_INPUT, "representative": ["claims"]}
        cert = "CURSORS a certified (4 runs, 11 node evaluations)\n"
        text = lkv_py.with_certs(LEAN_OUT.rstrip("\n"), cert)
        self.assertIn("\n" + cert, text)
        (inp,) = lkv_py.parse_lean(text, k, 1)
        self.assertEqual(inp["specs"]["P0-1"]["outcome"], "PASS")
        self.assertEqual(lkv_py.with_certs(LEAN_OUT, ""), LEAN_OUT)

    def test_spins_leave_hangs_undecided(self):
        # kir.md change 29: on a P0 KIR with `spins` (spins on shared memory translated as
        # nothing, assumed to end) a P0-2 PASS is undecided and a P0-2 FAIL stays, noted;
        # the other specs are left as they are
        k = {**ONE_INPUT, "spins": [{"role": "r", "loc": "k.py:4", "line": 40}]}
        (inp,) = lkv_py.parse_lean(LEAN_OUT, k, 1)
        outcomes = {label: s["outcome"] for label, s in inp["specs"].items()}
        self.assertEqual(outcomes, {"P0-1": "PASS", "P0-2": "UNDECIDED", "P0-3": "FAIL",
                                    "P0-4": "PASS", "P0-5": "PASS"})  # fmt: skip
        (c,) = inp["specs"]["P0-2"]["counterexamples"]
        self.assertEqual(c["loc"], "k.py:4")
        self.assertTrue(c["msg"].startswith("not decided: 1 spin(s) on shared memory"))
        self.assertIn("r at k.py:4 (PTX line 40)", c["msg"])
        hang = LEAN_OUT.replace(
            "P0-2 role trip-count agreement: PASS\n",
            "P0-2 role trip-count agreement: FAIL\n"
            "  k.py:9: cta (0,0,0) role r: wait never returns (hang)\n",
        ).replace("VERDICT a P0-2 PASS", "VERDICT a P0-2 FAIL") + REFUTATION.replace(
            "coverage", "tripCount"
        )
        (inp,) = lkv_py.parse_lean(hang, k, 1)
        s = inp["specs"]["P0-2"]
        self.assertEqual(
            (s["outcome"], s["note_count"], len(s["notes"])), ("FAIL", 1, 1)
        )
        self.assertIn(
            "assumes that the spin(s) on shared memory end", s["notes"][0]["msg"]
        )
        (inp,) = lkv_py.parse_lean(LEAN_OUT, ONE_INPUT, 1)  # no spins: P0-2 passes
        self.assertEqual(inp["specs"]["P0-2"]["outcome"], "PASS")
        # with sync tensors P0-7 too
        k = {**k, "tensors": [{"name": "w", "sync": {"width": 64}}]}
        text = (
            LKV_CHECK_OUT.replace(
                "VERDICT a P0-1 PASS",
                "P0-7 global waits reached, co-residency: PASS\nVERDICT a P0-1 PASS",
            ).replace("VERDICT a P0-5 PASS", "VERDICT a P0-5 PASS\nVERDICT a P0-7 PASS")
            + "THEOREM a P0-7 PASS\n"
        )
        (inp,) = lkv_py.parse_lean(text, k, 0)
        self.assertEqual({lb: inp["specs"][lb]["outcome"] for lb in ("P0-1", "P0-2", "P0-7")},
                         {"P0-1": "PASS", "P0-2": "UNDECIDED", "P0-7": "UNDECIDED"})  # fmt: skip

    def test_witness_fail_decides_an_undecided_input(self):
        # kir.md change 23: a P0-6 witness KIR (`<v>.nbw`) is one execution of its P0-6 KIR's
        # model: its FAIL of an input replaces that input's UNDECIDED (noted with what it
        # rests on), disagrees with a PASS (ERROR); its other verdicts and its entry go, its
        # Lean seconds stay; a witness that does not check leaves the P0-6 KIR's verdicts and
        # says why; a witness without its P0-6 KIR keeps its FAILs and makes its PASSes
        # UNDECIDED.
        def spec(outcome):
            return {"outcome": outcome, "verdict": "PASS" if outcome == "PASS" else "FAIL",
                    "counterexamples": [], "notes": [], "more": 0, "notes_more": 0,
                    "note_count": 0}  # fmt: skip

        def entry(variant, *outcomes, status="checked"):
            return {"variant": variant, "kir": f"/k/{variant}.json", "status": status,
                    "seconds": 1.5,
                    "inputs": [{"name": f"i{n}", "specs": {"P0-6": spec(o)}}
                               for n, o in enumerate(outcomes)]}  # fmt: skip

        base = entry("v.nb", "UNDECIDED", "UNDECIDED", "PASS", "FAIL")
        wit = entry("v.nbw", "FAIL", "PASS", "FAIL", "UNDECIDED")
        wit["witness"] = {"taken": ["sync"], "claimed": ["sync"], "unseen": {"sync": 3, "z": 1},
                          "start_assumed": {"sync": "launch 0 of k0 writes it"}}  # fmt: skip
        wit["inputs"][0]["specs"]["P0-6"]["counterexamples"] = [{"loc": "k.py:7"}]
        out = lkv_py.merge_witness([base, entry("u.nb", "UNDECIDED"), wit])
        self.assertEqual([e["variant"] for e in out], ["v.nb", "u.nb"])
        got = [i["specs"]["P0-6"] for i in out[0]["inputs"]]
        self.assertEqual(
            [s["outcome"] for s in got], ["FAIL", "UNDECIDED", "ERROR", "FAIL"]
        )
        self.assertEqual(got[0]["counterexamples"], [{"loc": "k.py:7"}])
        self.assertTrue(got[0]["witness"])
        (note,) = got[0]["notes"]
        self.assertEqual(got[0]["note_count"], 1)
        self.assertIn("published-value reading", note["msg"])
        self.assertIn("mbarrier order", note["msg"])
        self.assertIn("representative claim schedule of sync", note["msg"])
        self.assertIn("nbar.unseen: 3 of sync)", note["msg"])  # z is taken by no take
        self.assertIn(
            "start value 0 of the words of sync (launch 0 of k0 writes it)", note["msg"]
        )
        self.assertIn(
            "fails where the P0-6 KIR passes", got[2]["counterexamples"][-1]["msg"]
        )
        self.assertEqual((out[0]["nb_witness"], out[0]["nb_witness_seconds"]),
                         ("/k/v.nbw.json", 1.5))  # fmt: skip
        self.assertEqual(out[1]["inputs"][0]["specs"]["P0-6"]["outcome"], "UNDECIDED")
        plain = lkv_py.witness_note(
            {"taken": ["sync"], "claimed": [], "unseen": {"z": 2}}
        )
        self.assertNotIn("claim", plain)
        self.assertNotIn("unseen", plain)
        bad = entry("v.nbw", status="lean_error")
        bad["error"] = "Lean timed out"
        (merged,) = lkv_py.merge_witness([entry("v.nb", "UNDECIDED"), bad])
        self.assertEqual(merged["status"], "checked")
        self.assertEqual(merged["inputs"][0]["specs"]["P0-6"]["outcome"], "UNDECIDED")
        self.assertIn("did not check: Lean timed out", merged["nb_witness_why"])
        (lone,) = lkv_py.merge_witness([entry("w.nbw", "FAIL", "PASS")])
        self.assertEqual([i["specs"]["P0-6"]["outcome"] for i in lone["inputs"]],
                         ["FAIL", "UNDECIDED"])  # fmt: skip
        self.assertEqual(lone["inputs"][0]["specs"]["P0-6"]["note_count"], 1)
        self.assertIn("holds for one execution",
                      lone["inputs"][1]["specs"]["P0-6"]["counterexamples"][-1]["msg"])  # fmt: skip

    def test_witness_info_and_table(self):
        # witness_info reads what a witness KIR's FAILs rest on; md_witness lists the P0-6
        # variants with a witness KIR (Lean seconds, inputs witnessed) or why there is none
        take = {"op": "event", "ev": "gtake", "tensor": "s"}
        claim = {"op": "event", "ev": "gclaim", "tensor": "c"}
        k = {"nbar": {"witness": True, "unseen": {"s": 2}},
             "roles": [{"body": [{"op": "if", "then": [take], "else": [claim]}]}]}  # fmt: skip
        self.assertEqual(lkv_py.witness_info(k),
                         {"taken": ["s"], "claimed": ["c"], "unseen": {"s": 2},
                          "start_assumed": {}})  # fmt: skip
        self.assertIsNone(lkv_py.witness_info({"nbar": {}, "roles": []}))
        fail = {"name": "a", "specs": {"P0-6": {"outcome": "FAIL", "witness": True}}}
        report = {"variants_nb": [
            {"variant": "v.nb", "nb_witness": "/o/v.nbw.json", "nb_witness_seconds": 3.5,
             "inputs": [fail]},
            {"variant": "u.nb", "nb_witness_why": "the witness run reaches no certain nb_open",
             "inputs": []},
            {"variant": "x.nb", "inputs": []}]}  # fmt: skip
        rows = [x for x in lkv_py.md_witness(report) if x.startswith("| `")]
        self.assertEqual(rows, ["| `v.nb` | `v.nbw.json` | 3.5 | `a` |",
                                "| `u.nb` | none | - | the witness run reaches no certain nb_open |"])  # fmt: skip

    def test_lkv_check_theorems_are_the_verdicts(self):
        (inp,) = lkv_py.parse_lean(LKV_CHECK_OUT, ONE_INPUT, 0)
        (legacy,) = lkv_py.parse_lean(LEAN_OUT, ONE_INPUT, 1)
        self.assertEqual(inp, legacy)
        self.assertEqual(inp["specs"]["P0-3"]["verdict"], "FAIL")
        self.assertEqual(inp["specs"]["P0-1"]["verdict"], "PASS")
        # Any Lean error or a non-zero exit status: no verdicts.
        with self.assertRaisesRegex(RuntimeError, "exited with status 1"):
            lkv_py.parse_lean(LKV_CHECK_OUT, ONE_INPUT, 1)
        other_error = LKV_CHECK_OUT + "/tmp/k.lean:9:0: error: unknown identifier\n"
        with self.assertRaisesRegex(RuntimeError, "1 error"):
            lkv_py.parse_lean(other_error, ONE_INPUT, 1)
        # Every (input, spec) needs its theorem.
        missing = LKV_CHECK_OUT.replace("THEOREM a P0-5 PASS\n", "")
        with self.assertRaisesRegex(RuntimeError, "no theorem for 1"):
            lkv_py.parse_lean(missing, ONE_INPUT, 0)
        # The report says FAIL but `KV.Holds` was proved: INCONSISTENT, an ERROR.
        proved = LKV_CHECK_OUT.replace("THEOREM a P0-3 FAIL", "THEOREM a P0-3 PASS")
        (inp,) = lkv_py.parse_lean(proved, ONE_INPUT, 0)
        self.assertEqual(inp["specs"]["P0-3"]["verdict"], "INCONSISTENT")
        self.assertEqual(inp["specs"]["P0-3"]["outcome"], "ERROR")
        with self.assertRaisesRegex(RuntimeError, "UNDECIDED, but proved"):
            lkv_py.parse_lean(LKV_CHECK_OUT + "UNDECIDED a P0-1\n", ONE_INPUT, 0)

    def test_lkv_check_p0_7_theorem(self):
        # kir.md change 18: a KIR with sync tensors also decides P0-7 (`gwait`) in the input's
        # one evaluation; its THEOREM line is required like every other spec's.
        k = {**ONE_INPUT, "tensors": [{"name": "w", "sync": {"width": 64}}]}
        text = (
            LKV_CHECK_OUT.replace(
                "VERDICT a P0-1 PASS",
                "P0-7 global waits reached, co-residency: PASS\nVERDICT a P0-1 PASS",
            ).replace("VERDICT a P0-5 PASS", "VERDICT a P0-5 PASS\nVERDICT a P0-7 PASS")
            + "THEOREM a P0-7 PASS\n"
        )
        (inp,) = lkv_py.parse_lean(text, k, 0)
        self.assertEqual(inp["specs"]["P0-7"]["verdict"], "PASS")
        self.assertEqual(inp["specs"]["P0-7"]["outcome"], "PASS")
        with self.assertRaisesRegex(RuntimeError, r"no theorem for 1 .*'P0-7'"):
            lkv_py.parse_lean(text.replace("THEOREM a P0-7 PASS\n", ""), k, 0)

    def report(self, text, status, **extra):
        """A report of two variants that both printed `text`."""
        inputs = lkv_py.parse_lean(text, ONE_INPUT, status)
        for s in inputs[0]["specs"].values():
            for f in s["counterexamples"] + s["notes"]:
                f["source"], f["line_text"] = None, None
        variants = [
            {"variant": v, "kernel": "k", "status": "checked", "inputs": inputs}
            for v in ("k__1", "k__2")
        ]
        report = {
            "case": "unit",
            "host_rejected": [],
            "frontend_failures": [],
            "variants": variants,
            **extra,
        }
        report["totals"] = lkv_py.totals(variants)
        return report

    def test_report_lists_notes_by_source_line(self):
        report = self.report(LEAN_OUT, 1)
        md = markdown(report)
        self.assertIn(
            "| k | `a` | PASS; notes (2/2) | PASS | **FAIL** (2/2); notes (2/2) | PASS | PASS |",
            md,
        )
        fails, notes = md.split("## Notes by spec and source line")
        self.assertIn("- `k.py:9`: 2 run(s)", fails)
        self.assertNotIn("k.py:5", fails)
        for where in ("`k.py:5`", "`k.py:7`", "(no IR location) tensor z"):
            self.assertIn(f"- {where}: 2 run(s)", notes)
        self.assertEqual(
            report["totals"]["P0-1"],
            {
                "PASS": 2,
                "FAIL": 0,
                "ERROR": 0,
                "UNDECIDED": 0,
                "INCONSISTENT": 0,
                "with_notes": 2,
            },
        )
        self.assertEqual(lkv_py.exit_status(report), 1)
        self.assertIn("## Result: FAIL (exit status 1)", md)
        self.assertIn("- FAIL: 2 certain violation(s) (P0-3: 2)", md)
        self.assertNotIn("## ERROR", md)
        self.assertNotIn("## UNDECIDED", md)

    def test_refuted_specs_are_fail_or_undecided(self):
        (inp,) = lkv_py.parse_lean(UNDECIDED_OUT, ONE_INPUT, 1)
        self.assertEqual(
            {label: (s["verdict"], s["outcome"]) for label, s in inp["specs"].items()},
            {
                "P0-1": ("FAIL", "FAIL"),
                "P0-2": ("FAIL", "UNDECIDED"),
                "P0-3": ("FAIL", "FAIL"),  # the double write is certain
                "P0-4": ("FAIL", "UNDECIDED"),
                "P0-5": ("FAIL", "UNDECIDED"),
            },
        )
        locs = [c["loc"] for c in inp["specs"]["P0-3"]["counterexamples"]]
        self.assertEqual(locs, ["oob.py:5", "?"])
        # A FAIL without an UNDECIDED line is certain.
        (decided,) = lkv_py.parse_lean(LEAN_OUT, ONE_INPUT, 1)
        self.assertEqual(decided["specs"]["P0-3"]["outcome"], "FAIL")
        report = self.report(UNDECIDED_OUT, 1)
        self.assertEqual(
            {
                label: (t["FAIL"], t["UNDECIDED"])
                for label, t in report["totals"].items()
            },
            {
                "P0-1": (2, 0),
                "P0-2": (0, 2),
                "P0-3": (2, 0),
                "P0-4": (0, 2),
                "P0-5": (0, 2),
            },
        )
        # Certain violations decide the outcome, whatever else is undecided.
        self.assertEqual(lkv_py.exit_status(report), 1)
        md = markdown(report)
        self.assertIn("## Result: FAIL (exit status 1)", md)
        self.assertIn("- FAIL: 4 certain violation(s) (P0-1: 2, P0-3: 2)", md)
        self.assertIn(
            "- not decided (known limit): 6 spec(s) refuted without a certain "
            "counterexample (P0-2: 2, P0-4: 2, P0-5: 2)",
            md,
        )
        self.assertIn("| P0-2 role trip-count agreement | 0 | 0 | 0 | 2 | 0 |", md)
        self.assertIn(
            "| k | `a` | **FAIL** (2/2) | UNDECIDED (2/2) | **FAIL** (2/2) | UNDECIDED (2/2) "
            "| UNDECIDED (2/2) |",
            md,
        )
        # Each spec sits in the section of its outcome.
        fails = md.split("## FAIL\n")[1].split("\n## ")[0]
        undecided = md.split("## UNDECIDED\n")[1].split("\n## ")[0]
        self.assertIn("#### P0-3 output coverage exactly once", fails)
        self.assertNotIn("P0-2", fails)
        self.assertIn("#### P0-2 role trip-count agreement", undecided)
        self.assertNotIn("P0-3", undecided)
        self.assertNotIn("## ERROR", md)

    def test_evaluation_errors_by_kind(self):
        # A kernel error FAILs every spec of the input, a model limit leaves them UNDECIDED
        # (not an error), an unexpected error makes them ERRORs.
        want = {
            "kernel error": ("FAIL", 1, "**FAIL** (2/2)"),
            "model limit": ("UNDECIDED", 0, "UNDECIDED (2/2)"),
            "unexpected": ("ERROR", 2, "**ERROR** (2/2)"),
        }
        for kind, (outcome, status, cell) in want.items():
            (inp,) = lkv_py.parse_lean(EVAL_ERRORS[kind], ONE_INPUT, 1)
            self.assertEqual(inp["eval_kind"], lkv_py.EVAL_KINDS[kind])
            self.assertTrue(
                inp["eval_error"].startswith("k.py:6: cta (0,0,0) role r: ")
            )
            self.assertNotIn("this input", inp["eval_error"])  # the heading says it
            self.assertEqual({s["outcome"] for s in inp["specs"].values()}, {outcome})
            report = self.report(EVAL_ERRORS[kind], 1)
            self.assertEqual(lkv_py.exit_status(report), status, kind)
            md = markdown(report)
            self.assertIn(f"## Result: {outcome} (exit status {status})", md)
            self.assertIn("| k | `a` | " + " | ".join([cell] * 5) + " |", md)
            section = md.split(f"## {outcome}\n")[1].split("\n## ")[0]
            self.assertIn(
                "- k `a` (2 variant(s)): k.py:6: cta (0,0,0) role r: ", section
            )
            for other in {"FAIL", "ERROR", "UNDECIDED"} - {outcome}:
                self.assertNotIn(f"## {other}\n", md)
        self.assertEqual(
            lkv_py.result(self.report(EVAL_ERRORS["kernel error"], 1))["fail"],
            ["2 (variant, input) run(s) stopped at a certain error of the kernel"],
        )
        self.assertEqual(
            lkv_py.result(self.report(EVAL_ERRORS["model limit"], 1))["undecided"],
            [
                "2 (variant, input) run(s) whose evaluation stopped at a limit of the "
                "model"
            ],
        )
        self.assertEqual(
            lkv_py.result(self.report(EVAL_ERRORS["unexpected"], 1))["error"],
            [
                "2 (variant, input) run(s) whose evaluation stopped unexpectedly (the "
                "case or LKV needs a fix)"
            ],
        )

    def test_certain_access_before_a_limit_fails_p0_1(self):
        # a model limit whose input keeps P0-1's certain counterexample: P0-1 FAIL (counted
        # and listed as a certain violation), the other specs UNDECIDED, exit status 1
        (inp,) = lkv_py.parse_lean(CERTAIN_STOP, ONE_INPUT, 1)
        self.assertEqual(inp["eval_kind"], "limit")
        self.assertEqual({k: s["outcome"] for k, s in inp["specs"].items()},
                         {"P0-1": "FAIL", **{k: "UNDECIDED" for k in SPECS if k != "P0-1"}})  # fmt: skip
        report = self.report(CERTAIN_STOP, 1)
        self.assertEqual(lkv_py.exit_status(report), 1)
        res = lkv_py.result(report)
        self.assertEqual(res["fail"], ["2 certain violation(s) (P0-1: 2)"])
        md = markdown(report)
        self.assertIn("## Result: FAIL (exit status 1)", md)
        fail = md.split("## FAIL\n")[1].split("\n## ")[0]
        self.assertIn("load m[4] outside the metadata tensor", fail)

    def test_report_shows_the_frontend_environment(self):
        env = env_section(markdown(self.report(LEAN_OUT, 1, env=ENV)))
        for line in (
            "- case `env`: `FLASH_ATTENTION_ARCH=sm_100`",
            "- shell values ignored (unset before the compiler and kernel imports): `TRITON_X=1`",
            "- read by the exported sources (unset unless effective): `FA_CLC`, `FLASH_ATTENTION_ARCH`",
            "- read through computed keys or aliases, unset in the environment (decided at "
            "run time): none",
            "- effective (variables the exported sources read, compiler switches): "
            "`FLASH_ATTENTION_ARCH=sm_100`, `TRITON_CACHE_DIR=/tmp/c`",
            "- Triton cache-invalidating variables: none",
        ):
            self.assertIn(line, env)
        computed = {**ENV, "read_at_runtime": {"FA_SPLIT": "/src/k.py:3"}}
        self.assertIn(
            "- read through computed keys or aliases, unset in the environment (decided at "
            "run time): `FA_SPLIT`",
            env_section(markdown(self.report(LEAN_OUT, 1, env=computed))),
        )
        cute = {k: v for k, v in ENV.items() if k != "triton_cache_invalidating"}
        self.assertNotIn(
            "Triton", env_section(markdown(self.report(LEAN_OUT, 1, env=cute)))
        )
        # `check` runs no frontend: no environment section.
        self.assertNotIn("## Environment", markdown(self.report(LEAN_OUT, 1)))

    def test_report_lists_the_compile_settings(self):
        hook = {"function": "m.ptx_hook", "source": "fbcode/m.py:3"}
        dump = {
            "specs": {
                "k__1": {
                    "compile": {
                        "knobs": {"nvidia.use_meta_ws": True},
                        "env": {"TRITON_USE_META_WS": "1"},
                        "stages_hook": {"hook": hook, "key": "h", "replaced": ["ptx"]},
                    }
                },
                "k__2": {"compile": {"unmodeled": ["a jit_cache_hook is installed"]}},
                "k__3": {},
                "k__4": {
                    "compile": {"same_as_default": {"env": {"TRITON_USE_META_WS": "0"}}}
                },
            }
        }
        dump["inputs"] = [
            {"name": "a", "launches": [{"spec": "k__1", "via": "driver"}, {"spec": "k__3"}],
             "host_queries": [{"call": "cuOccupancyMaxActiveClusters", "kernel": "k",
                               "loc": "m.py:9", "block": 128, "cluster": [2, 1, 1],
                               "dynamic_smem": 1024, "answer": 4,
                               "model": {"num_sms": 8, "target": "sm_100", "ctas_per_sm": 1,
                                         "limited_by": "smem", "registers": 96,
                                         "smem_per_cta": 2048}}]},
        ]  # fmt: skip
        settings = lkv_py.compile_settings(dump)
        self.assertEqual(sorted(settings["compile"]), ["k__1", "k__2", "k__4"])
        self.assertEqual(settings["launched_by_host"], {"k__1": ["driver"]})
        self.assertEqual(settings["host_queries"][0]["input"], "a")
        env = env_section(markdown(self.report(LEAN_OUT, 1, env=ENV, **settings)))
        self.assertIn(
            "- `k__1` compiled at its launch under: `nvidia.use_meta_ws=true`; "
            "`TRITON_USE_META_WS=1`; `compile-stage hook m.ptx_hook (fbcode/m.py:3): "
            "replaced ['ptx']`",
            env,
        )
        self.assertIn(
            "- `k__2` compiled at its launch under: -; NOT reproduced (every variant "
            "refused): a jit_cache_hook is installed",
            env,
        )
        self.assertIn(
            "- `k__4` compiled at its launch under: -; set to values that compile it as the "
            "defaults do (no setting): `TRITON_USE_META_WS=0`",
            env,
        )
        self.assertIn(
            "- input `a`: `cuOccupancyMaxActiveClusters` of `k` at m.py:9 (block 128, cluster "
            "[2, 1, 1], 1024 bytes of dynamic shared memory) answered 4 for the modeled GPU (8 "
            "SMs of sm_100, 1 CTAs per SM, limited by smem; 96 registers per thread)",
            env,
        )
        self.assertIn("- `k__1` launched by host code itself (driver)", env)
        # no specialization compiled under host settings: no record, no lines
        self.assertEqual(lkv_py.compile_settings({"specs": {"k__3": {}}}), {})
        self.assertNotIn(
            "compiled at its launch",
            env_section(markdown(self.report(LEAN_OUT, 1, env=ENV))),
        )

    def test_report_reads_and_lists_generated_sources(self):
        name = "<unroll_varargs-k-0>"
        with tempfile.TemporaryDirectory() as d:
            copy = Path(d) / "generated" / "unroll_varargs-k-0.py"
            copy.parent.mkdir()
            copy.write_text("def k(p, x):\n    tl.store(p, x)\n")
            src = lkv_py.Sources(None, {name: copy})
            self.assertEqual(src.resolve(f"{name}:2"), (f"{copy}:2", "tl.store(p, x)"))
            # a generated source names no exported file, and no other name is one
            self.assertEqual(src.resolve("<unroll_varargs-k-1>:2"), (None, None))
        entry = {
            "file": name,
            "path": "generated/unroll_varargs-k-0.py",
            "sha256": "0" * 64,
            "lines": 2,
            "functions": [{"function": "k", "line": 1}],
            "origin": {
                "module": "m",
                "function": "k",
                "file": "fbcode/m.py",
                "line": 7,
            },
        }
        dump = {
            "specs": {"k__1": {"compile": {"sources": [name]}}},
            "generated_sources": {name: entry},
        }
        settings = lkv_py.compile_settings(dump)
        self.assertEqual(settings["generated_sources"], {name: entry})
        env = env_section(markdown(self.report(LEAN_OUT, 1, env=ENV, **settings)))
        self.assertIn(
            "- `k__1` compiled at its launch under: `generated source <unroll_varargs-k-0>`",
            env,
        )
        self.assertIn(
            "- generated source `<unroll_varargs-k-0>` (2 lines, copy "
            "`frontend/generated/unroll_varargs-k-0.py`): made in module `m` "
            "(fbcode/m.py:7), function `k`",
            env,
        )

    def test_report_lists_library_sources(self):
        # A library kernel's files (frontend/ttgir/compiles.py "Library kernels").
        name = "<triton/tlx/ops/kernels/mm/sm100.py>"
        entry = {
            "file": "/x/triton/tlx/ops/kernels/mm/sm100.py",
            "path": "library/triton/tlx/ops/kernels/mm/sm100.py",
            "sha256": "0" * 64,
            "lines": 1580,
            "functions": [{"function": "matmul_kernel_tma_ws_blackwell", "line": 1170}],
            "origin": {"library": "triton", "module": "triton.tlx.ops.kernels.mm.sm100",
                       "file": "triton/tlx/ops/kernels/mm/sm100.py"},
            "kind": "library",
        }  # fmt: skip
        dump = {
            "specs": {"k__1": {"compile": {"sources": [name]}}},
            "generated_sources": {name: entry},
        }
        settings = lkv_py.compile_settings(dump)
        env = env_section(markdown(self.report(LEAN_OUT, 1, env=ENV, **settings)))
        self.assertIn(
            f"- `k__1` compiled at its launch under: `library source {name}`", env
        )
        self.assertIn(
            f"- library source `{name}` (1580 lines, copy "
            "`frontend/library/triton/tlx/ops/kernels/mm/sm100.py`): a file of the Triton "
            "package (module `triton.tlx.ops.kernels.mm.sm100`), function "
            "`matmul_kernel_tma_ws_blackwell`",
            env,
        )

    def test_report_lists_frontend_notes(self):
        # KIR change 27: a KIR's top-level `notes` reach its report entry (check_kir; here
        # through an invalid KIR, which returns before Lean) and report.md lists each once
        # with the variants whose KIRs carry it (a P0 and a P1 KIR of one variant: one name).
        note = {"loc": "k.py:3", "msg": "an .aligned instruction on 2 paths"}
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "k__1.p1.json"
            path.write_text(json.dumps({"kir_version": 1, "notes": [note]}))
            entry = lkv_py.check_kir(path, Path(d), None, 60)
        self.assertEqual(
            (entry["status"], entry["frontend_notes"]), ("invalid_kir", [note])
        )
        report = self.report(LEAN_OUT, 1)
        self.assertNotIn("## Frontend notes", markdown(report))
        report["variants"][0]["frontend_notes"] = [note]
        report["variants_p1"] = [dict(entry, p1_specs=["P1-1"])]
        notes = markdown(report).split("## Frontend notes")[1].split("\n## ")[0]
        self.assertIn("they change no", notes)
        self.assertEqual(
            [ln for ln in notes.splitlines() if ln.startswith("- ")],
            ["- `k.py:3`: an .aligned instruction on 2 paths (`k__1`)"],
        )

    def test_report_lists_entries_that_apply_to_no_tensor(self):
        # A TLX/Triton case entry whose parameter is None or a scalar in a variant.
        absent = {"k__2": {"stat_ptr": "None", "n": "i32"}}
        md = markdown(self.report(LEAN_OUT, 1, not_tensors=absent))
        variants = md.split("## Variants")[1]
        self.assertIn("apply to no tensor of a variant", variants)
        self.assertIn("- `k__2`: `n` (i32), `stat_ptr` (None)", variants)
        self.assertNotIn("apply to no tensor", markdown(self.report(LEAN_OUT, 1)))

    def test_cute_ptx_locations_are_best_effort(self):
        # The CuTe binary stands in as its to_kir alone, on the recorded DSL 4.4.2
        # probe_cute dump of tests/ptx (the legacy translation finds no stage there).
        fixtures, kernels = SKILL / "tests/ptx/fixtures", HERE / "kernels"
        if sys.version_info < (3, 10) or not fixtures.is_dir():
            self.skipTest(
                "needs the frontends (Python 3.10+, not in the CI's Lean tree)"
            )

        def buck_run(target, args, log_path):
            if args[0] == "dump":  # the recorded dump stands in
                return 0
            to_kir = SKILL / "frontend/cute/to_kir.py"
            out = args[args.index("--out") + 1]
            cmd = [sys.executable, "-I", str(to_kir), str(args[1]), "--out", str(out)]
            with open(log_path, "w") as f:
                return subprocess.run(cmd, stdout=f, stderr=f).returncode

        real, lkv_py.buck_run = lkv_py.buck_run, buck_run
        self.addCleanup(setattr, lkv_py, "buck_run", real)
        self.addCleanup(lkv_py.P1_NOT_CHECKED.clear)
        self.addCleanup(lkv_py.LOC_QUALITY.clear)
        line = "- source locations are best effort in `host__02200b3bc0acee10`: "
        with tempfile.TemporaryDirectory() as d:
            fe = Path(d)
            text = (fixtures / "probe_cute.ptx").read_text()
            (fe / "probe_cute.ptx").write_text(text.replace("@SRC@", str(kernels)))
            text = (fixtures / "probe_cute.dump.json").read_text()
            dump = json.loads(text.replace("@SRC@", str(kernels)))
            for c in dump["compiles"]:
                c["ptx"]["file"] = str(fe / "probe_cute.ptx")
            (fe / "dump.json").write_text(json.dumps(dump))
            for mode, want in (
                ("legacy", {}),
                ("ptx", {"host__02200b3bc0acee10": "line_only"}),
            ):
                lkv_py.LOC_QUALITY.clear()
                with mock.patch.dict(os.environ, {"LKV_FRONTEND": mode}):
                    case = HERE / "cases/probe_cute.json"
                    lkv_py.run_cute(case, {}, kernels, fe, fe, [])
                self.assertEqual(lkv_py.LOC_QUALITY, want)
                with mock.patch.object(lkv_py, "log"):  # quiet
                    lkv_py.write_report(self.report(PASSING, 0, env=ENV), fe)
                report = json.loads((fe / "report.json").read_text())
                md = env_section((fe / "report.md").read_text())
                if want:
                    self.assertEqual(report["loc_quality"], want)
                    self.assertIn(line, md)
                else:  # the legacy report: no key, no line
                    self.assertNotIn("loc_quality", report)
                    self.assertNotIn("best effort", md)

    def test_notes_and_host_rejected_inputs_keep_exit_status_0(self):
        rejected = [{"input": "b", "error": "the host rejected input b: ValueError"}]
        report = self.report(PASSING, 0, host_rejected=rejected)
        self.assertEqual(lkv_py.exit_status(report), 0)
        md = markdown(report)
        self.assertIn("## Result: PASS (exit status 0)", md)
        self.assertIn("## Inputs the host code rejected", md)

    def test_frontend_reports(self):
        # Both frontends' report.json, one entry per variant, are read alike: the KIRs, a
        # P0 failure with the inputs of its variant, the P0-6 and P1 results without a
        # KIR (to_kir writes a result it did not reach as an error), each P1 result with
        # the P1 specs it concerns (a P1 KIR deciding one spec, the other refused); a
        # frontend that wrote no report.json failed (a pipeline error).
        def stub(entries):
            def buck_run(target, args, log_path):
                Path(log_path).write_text("[to_kir] ...\n")
                if target == "frontend/ttgir:to_kir" and entries is not None:
                    fe = Path(str(args[args.index("--dump") + 1])).parent
                    (fe / "report.json").write_text(json.dumps(entries))
                return 0 if target == "frontend/ttgir:dump" else 1

            return buck_run

        def p1(status, why, specs=("P1-1", "P1-2")):
            return {"status": status, "error": why, "specs": list(specs)}

        stopped = "to_kir stopped before the P0-6 pass of this variant ended"
        ttgir = [
            {"variant": "s", "kernel": "k", "inputs": ["a", "b"], "kir": "s.kir.json",
             "nb": {"status": "checked", "kir": "s.nb.json"},
             "p1": [{"status": "checked", "kir": "s.p1.json", "specs": ["P1-2"]},
                    p1("refused", "R1: a data TMEM address", ["P1-1"])]},
            {"variant": "s@cluster4x1x1", "kernel": "k", "inputs": ["a", "b"],
             "kir": "s@cluster4x1x1.kir.json", "nb": {"status": "error", "error": stopped},
             "p1": [p1("refused", "a gap")]},
            {"variant": "t", "kernel": "k", "inputs": ["c"], "error": "x", "kind": "error",
             "not_tensors": {"stat_ptr": "None"}, "nb": {"status": "refused", "error": "y"},
             "p1": [p1("not_applicable", "no TMEM", ["P1-1"]),
                    p1("not_applicable", "no bulk store", ["P1-2"])]},
            {"variant": "t@cluster", "kernel": "k", "inputs": ["c"], "kind": "gap",
             "error": "launches differ", "nb": {"status": "refused", "error": "launches differ"},
             "p1": [p1("refused", "launches differ")]},
        ]  # fmt: skip
        with tempfile.TemporaryDirectory() as d, \
                mock.patch.object(lkv_py, "buck_run", stub(ttgir)), \
                mock.patch.object(lkv_py, "NB_NOT_CHECKED", []) as nb, \
                mock.patch.object(lkv_py, "P1_NOT_CHECKED", []) as nc, \
                mock.patch.object(lkv_py, "NOT_TENSORS", {}) as absent:  # fmt: skip
            (Path(d) / "report.json").write_text("[]")  # a stale one goes first
            kirs, failures = lkv_py.run_ttgir(Path(d) / "c.json", Path(d), Path(d),
                                              Path(d), [], "sm_100")  # fmt: skip
        self.assertEqual(absent, {"t": {"stat_ptr": "None"}})
        self.assertEqual([k.name for k in kirs], ["s.kir.json", "s.nb.json", "s.p1.json",
                                                  "s@cluster4x1x1.kir.json"])  # fmt: skip
        self.assertEqual([(f["variant"], f["inputs"], f["kind"]) for f in failures],
                         [("t", ["c"], "error"), ("t@cluster", ["c"], "gap")])  # fmt: skip
        self.assertEqual(
            [(x["variant"], x["inputs"], x["kind"], x["error"]) for x in nb],
            [("s@cluster4x1x1.nb", ["a", "b"], "error", stopped),
             ("t.nb", ["c"], "gap", "y"), ("t@cluster.nb", ["c"], "gap", "launches differ")],
        )  # fmt: skip
        self.assertEqual(
            [
                u["outcome"]
                for u in lkv_py.no_verdicts({"nb_not_checked": nb}, ["P0-6"])
            ],
            ["ERROR", "UNDECIDED", "UNDECIDED"],
        )
        both = ["P1-1", "P1-2"]
        self.assertEqual(
            [(x["variant"], x["status"], x["specs"], x.get("inputs")) for x in nc],
            [("s", "refused", ["P1-1"], ["a", "b"]),
             ("s@cluster4x1x1", "refused", both, ["a", "b"]),
             ("t", "not_applicable", ["P1-1"], ["c"]),
             ("t", "not_applicable", ["P1-2"], ["c"]),
             ("t@cluster", "refused", both, ["c"])],
        )  # fmt: skip
        # The CuTe frontend's names its variants by kernel and digest; a `(host)` entry
        # is a rejected input (dump.json has those).
        cute = [
            {"kernel": "K", "digest": "d1", "inputs": ["a"], "kir": "K__d1.json",
             "loc_quality": "line_only", "nb": {"status": "checked", "kir": "K__d1.nb.json"},
             "p1": [p1("refused", "R5", ["P1-1"]), p1("not_applicable", "no bulk store", ["P1-2"])]},
            {"kernel": "K", "digest": "d2", "inputs": ["b"], "error": "z", "kind": "gap",
             "nb": {"status": "error", "error": "w"}},
            {"kernel": "(host)", "digest": "-", "inputs": ["r"], "error": "rejected"},
        ]  # fmt: skip
        with tempfile.TemporaryDirectory() as d, \
                mock.patch.object(lkv_py, "NB_NOT_CHECKED", []) as nb, \
                mock.patch.object(lkv_py, "P1_NOT_CHECKED", []) as nc, \
                mock.patch.object(lkv_py, "LOC_QUALITY", {}) as quality:  # fmt: skip
            (Path(d) / "report.json").write_text(json.dumps(cute))
            kirs, failures = lkv_py.frontend_report(Path(d) / "report.json", None, "x")
        self.assertEqual([k.name for k in kirs], ["K__d1.json", "K__d1.nb.json"])
        self.assertEqual(failures, [{"variant": "K__d2", "kernel": "K", "inputs": ["b"],
                                     "kind": "gap", "error": "z"}])  # fmt: skip
        self.assertEqual(nb, [{"variant": "K__d2.nb", "kernel": "K", "inputs": ["b"],
                               "kind": "error", "error": "w"}])  # fmt: skip
        self.assertEqual(nc, [{"variant": "K__d1", "kernel": "K", "inputs": ["a"],
                               "status": "refused", "error": "R5", "specs": ["P1-1"]},
                              {"variant": "K__d1", "kernel": "K", "inputs": ["a"],
                               "status": "not_applicable", "error": "no bulk store",
                               "specs": ["P1-2"]}])  # fmt: skip
        self.assertEqual(quality, {"K__d1": "line_only"})
        # No report.json: to_kir stopped before it wrote one (a stale one is gone).
        with tempfile.TemporaryDirectory() as d, \
                mock.patch.object(lkv_py, "buck_run", stub(None)):  # fmt: skip
            (Path(d) / "report.json").write_text(json.dumps(ttgir))
            with self.assertRaisesRegex(RuntimeError, "TTGIR to_kir failed"):
                lkv_py.run_ttgir(Path(d) / "c.json", Path(d), Path(d), Path(d), [],
                                 "sm_100")  # fmt: skip

    def test_variants_without_verdicts_by_kind(self):
        refused = {
            "variant": "k__3",
            "kernel": "k",
            "inputs": ["a", "c"],
            "kind": "gap",
            "error": "refused",
        }
        report = self.report(PASSING, 0, frontend_failures=[refused])
        self.assertEqual(lkv_py.exit_status(report), 0)  # a known limit, not an error
        report["totals"] = lkv_py.totals(
            report["variants"], lkv_py.LABELS, lkv_py.no_verdicts(report, lkv_py.LABELS)
        )
        self.assertEqual(
            report["totals"]["P0-1"],
            {
                "PASS": 2,
                "FAIL": 0,
                "ERROR": 0,
                "UNDECIDED": 2,
                "INCONSISTENT": 0,
                "with_notes": 2,
            },
        )
        md = markdown(report)
        self.assertIn("## Result: UNDECIDED (exit status 0)", md)
        self.assertIn(
            "- not decided (known limit): 1 variant(s) the frontend refuses by design: "
            "`k__3`",
            md,
        )
        self.assertIn(
            "- `k__3` (inputs `a`, `c`): frontend refused: refused",
            md.split("### Variants the frontend refuses by design")[1],
        )
        # Its inputs count as UNDECIDED for every spec, beside the variants that ran them.
        self.assertIn(
            "| k | `a` | UNDECIDED (1/3); notes (2/3) | UNDECIDED (1/3) "
            "| UNDECIDED (1/3); notes (2/3) | UNDECIDED (1/3) | UNDECIDED (1/3) |",
            md,
        )
        self.assertIn("| k | `c` | " + " | ".join(["UNDECIDED (1/1)"] * 5) + " |", md)
        # A frontend failure, or a KIR whose check did not finish, is an ERROR.
        failed = {
            **refused,
            "kind": "error",
            "error": "invalid KIR (frontend/kir.py): x",
        }
        report = self.report(PASSING, 0, frontend_failures=[failed])
        self.assertEqual(lkv_py.exit_status(report), 2)
        md = markdown(report)
        self.assertIn("## Result: ERROR (exit status 2)", md)
        self.assertIn(
            "- ERROR: 1 variant(s) that failed to translate or check: `k__3`", md
        )
        self.assertIn(
            "- `k__3` (inputs `a`, `c`): frontend error: invalid KIR (frontend/kir.py): x",
            md.split("### Variants that failed to translate or check")[1],
        )
        self.assertIn("| k | `c` | " + " | ".join(["**ERROR** (1/1)"] * 5) + " |", md)
        report = self.report(PASSING, 0)
        report["variants"].append(
            {
                "variant": "k__4",
                "kernel": "k",
                "status": "lean_error",
                "error": "timeout",
            }
        )
        self.assertEqual(lkv_py.exit_status(report), 2)
        # A certain violation decides the outcome, whatever else failed.
        report = self.report(LEAN_OUT, 1, frontend_failures=[refused, failed])
        self.assertEqual(lkv_py.exit_status(report), 1)
        # A pipeline error is an ERROR; so is a run without any KIR. One whose every
        # variant the frontend refuses by design is not.
        report = self.report(PASSING, 0, error="CuTe frontend failed")
        self.assertEqual(lkv_py.exit_status(report), 2)
        report = self.report(PASSING, 0)
        report["variants"] = []
        self.assertEqual(
            lkv_py.result(report)["error"],
            [
                "no variant reached the Lean checks: the frontend made no KIR (see the "
                "inputs the host rejected)"
            ],
        )
        report["frontend_failures"] = [refused]
        self.assertEqual(lkv_py.exit_status(report), 0)
        self.assertIn(
            "no variant reached the Lean checks: the frontend refuses every variant by "
            "design",
            lkv_py.result(report)["undecided"],
        )

    def test_p0_7_counts_the_variants_without_verdicts(self):
        # kir.md change 18: once a checked KIR has sync tensors (P0-7), a P0 variant without
        # verdicts counts for P0-7 too, as for P0-1..P0-5: in its record, the totals and
        # report.md's table, on its inputs (a KIR's: one per outcome of a protocol region;
        # a frontend failure's: the launch inputs); a PASS on the representative claim
        # schedule is UNDECIDED there, with its reason.
        sync = {**ONE_INPUT, "tensors": [{"name": "w", "sync": {"width": 64}}]}
        text = PASSING.replace(
            "P0-5 mask-elision soundness: PASS\n",
            "P0-5 mask-elision soundness: PASS\n"
            "P0-7 global waits reached, co-residency: PASS\n",
        ).replace("VERDICT a P0-5 PASS\n", "VERDICT a P0-5 PASS\nVERDICT a P0-7 PASS\n")
        variants = []
        for name, k in (
            ("k__1", sync),
            ("k__2", {**sync, "representative": ["claims"]}),
        ):
            inputs = lkv_py.parse_lean(text, k, 0)
            for s in inputs[0]["specs"].values():
                for f in s["counterexamples"] + s["notes"]:
                    f["source"], f["line_text"] = None, None
            variants.append({"variant": name, "kernel": "k", "status": "checked",
                             "inputs": inputs, "global": True})  # fmt: skip
        refused = {"variant": "k__3", "kernel": "k", "inputs": ["c"], "kind": "gap",
                   "error": "refused"}  # fmt: skip
        timeout = {"variant": "k__4", "kernel": "k", "status": "lean_error", "error": "timeout",
                   "input_names": ["c@proto:team:100", "c@proto:team:111"], "global": True}  # fmt: skip
        report = {"case": "unit", "host_rejected": [], "frontend_failures": [refused],
                  "variants": [*variants, timeout]}  # fmt: skip
        self.addCleanup(lkv_py.GLOBAL_ON.clear)
        with tempfile.TemporaryDirectory() as d, \
                mock.patch.object(lkv_py, "NB_NOT_CHECKED", []), \
                mock.patch.object(lkv_py, "P1_NOT_CHECKED", []):  # fmt: skip
            self.assertEqual(lkv_py.write_report(report, Path(d)), 2)
            md = (Path(d) / "report.md").read_text()
        self.assertEqual(
            [(u["variant"], u["inputs"], u["outcome"], u["labels"])
             for u in lkv_py.no_verdicts(report, ["P0-7"])],
            [("k__4", timeout["input_names"], "ERROR", lkv_py.LABELS + ["P0-7"]),
             ("k__3", ["c"], "UNDECIDED", lkv_py.LABELS + ["P0-7"])],
        )  # fmt: skip
        self.assertEqual({o: report["totals"]["P0-7"][o] for o in lkv_py.OUTCOMES},
                         {"PASS": 1, "FAIL": 0, "ERROR": 2, "UNDECIDED": 2})  # fmt: skip
        self.assertIn(
            "| kernel | input | P0-1 | P0-2 | P0-3 | P0-4 | P0-5 | P0-6 | P0-7 |", md
        )
        self.assertIn("| k | `c` | " + " | ".join(["UNDECIDED (1/1)"] * 5)
                      + " | - | UNDECIDED (1/1) |", md)  # fmt: skip
        self.assertIn("| k | `c@proto:team:111` | " + " | ".join(["**ERROR** (1/1)"] * 5)
                      + " | - | **ERROR** (1/1) |", md)  # fmt: skip
        self.assertIn(
            "not decided: PASS on one feasible schedule only (the claiming CTAs claim in "
            "turn)",
            md.split("## UNDECIDED")[1],
        )

    def test_p2_counts_the_variants_without_verdicts(self):
        # kir.md change 51: in a case with `determinism`, a P0 variant without verdicts counts
        # for the P2 specs too: P2-2 on the inputs of a group of CLC schedule inputs only,
        # P2-3 not on a legacy translation (it records no nondet facts).
        refused = {"variant": "k__3", "kernel": "k", "kind": "gap", "error": "refused",
                   "inputs": ["a@clc:none", "a@clc:greedy", "b"]}  # fmt: skip
        report = {"case": "unit", "host_rejected": [], "frontend_failures": [refused],
                  "variants": [], "determinism": True, "translation": "ptx"}  # fmt: skip
        self.addCleanup(lkv_py.P2_ON.clear)
        lkv_py.P2_ON[:] = [True]
        p0 = lkv_py.LABELS
        self.assertEqual(
            [(u["inputs"], u["labels"]) for u in lkv_py.no_verdicts(report, lkv_py.LABELS_P2)],
            [(["a@clc:none", "a@clc:greedy"], p0 + ["P2-1", "P2-2", "P2-3"]),
             (["b"], p0 + ["P2-1", "P2-3"])],
        )  # fmt: skip
        report["translation"] = "legacy"
        self.assertEqual(
            [u["labels"][-1] for u in lkv_py.no_verdicts(report, lkv_py.LABELS_P2)],
            ["P2-2", "P2-1"],
        )
        t = lkv_py.totals(
            [], lkv_py.labels_p0(), lkv_py.no_verdicts(report, lkv_py.LABELS)
        )
        self.assertEqual((t["P2-1"]["UNDECIDED"], t["P2-2"]["UNDECIDED"], t["P2-3"]["UNDECIDED"]),
                         (3, 2, 0))  # fmt: skip

    def test_p1_verdicts_are_reported_apart_and_keep_the_exit_status(self):
        text = (
            "== k / input a\ngrid (1,1,1): 1 CTA(s) x 2 role(s), 9 events; P1: 3 TMEM accesses\n"
            "P1-1 TMEM reuse ordered: FAIL\n"
            "  x.py:15: cta (0,0,0) roles mma / compute: tcgen05.cp at x.py:15 ...: unordered.\n"
            "VERDICT a P1-1 FAIL\n"
            "k.lean:9:9: error: Tactic `native_decide` evaluated that the proposition\n"
            "  KV.Holds KV.SpecId.tmemReuse kernel input0_a\nis false\n"
        )
        p1_kir = {**ONE_INPUT, "tmem": {"cols": 512, "base": "zero"}}
        inputs = lkv_py.parse_lean(text, p1_kir, 1)
        self.assertEqual(list(inputs[0]["specs"]), ["P1-1"])
        self.assertEqual(inputs[0]["specs"]["P1-1"]["verdict"], "FAIL")
        self.assertEqual(inputs[0]["specs"]["P1-1"]["outcome"], "FAIL")

        def with_p1(p1_inputs):
            report = self.report(PASSING, 0)
            for s in p1_inputs[0]["specs"].values():
                for f in s["counterexamples"]:
                    f["source"], f["line_text"] = None, None
            report["variants_p1"] = [
                {
                    "variant": "k__1.p1",
                    "kernel": "k",
                    "status": "checked",
                    "inputs": p1_inputs,
                }
            ]
            report["totals_p1"] = lkv_py.totals(report["variants_p1"], lkv_py.LABELS_P1)
            return report

        report = with_p1(inputs)
        self.assertEqual(lkv_py.exit_status(report), 0)  # P1-1 is not part of it
        md = markdown(report)
        self.assertIn(
            "## P1-1 TMEM reuse ordered (P1; PTX translation; legacy translations: CuTe "
            "only; its FAIL and UNDECIDED are not part of the outcome, its ERRORs are)",
            md,
        )
        self.assertIn("`x.py:15`: 1 run(s)", md)
        self.assertEqual(md.count("| kernel | input | P0-1 |"), 1)
        report["p1_strict"] = True
        self.assertEqual(lkv_py.exit_status(report), 1)
        self.assertEqual(
            lkv_py.result(report)["fail"], ["P1-1: 1 certain violation(s) (P1-1: 1)"]
        )
        # U1: a pair ordered only under the lockstep contents leaves the input undecided.
        undecided = text.replace(
            "  x.py:15: cta (0,0,0) roles mma / compute: tcgen05.cp at x.py:15 ...: unordered.\n",
            "  x.py:15: cta (0,0,0) roles mma / compute: not decided on this input: 1 conflicting"
            " pair(s) of TMEM accesses are ordered only under the ledger's lockstep contents\n"
            "  x.py:15: cta (0,0,0) roles mma / compute: tcgen05.cp at x.py:15 ...: ordered only"
            " under the lockstep contents of the ledger, an assumption\n",
        ).replace("VERDICT a P1-1 FAIL\n", "VERDICT a P1-1 FAIL\nUNDECIDED a P1-1\n")
        (u,) = lkv_py.parse_lean(undecided, p1_kir, 1)
        self.assertEqual(u["specs"]["P1-1"]["outcome"], "UNDECIDED")
        t = lkv_py.totals([{"variant": "k__1.p1", "inputs": [u]}], lkv_py.LABELS_P1)
        self.assertEqual((t["P1-1"]["FAIL"], t["P1-1"]["UNDECIDED"]), (0, 1))
        report = with_p1([u])
        self.assertEqual(lkv_py.result(report)["undecided"], [])
        report["p1_strict"] = True
        self.assertEqual(lkv_py.result(report)["outcome"], "UNDECIDED")
        self.assertEqual(lkv_py.exit_status(report), 0)
        md = markdown(report)
        p1 = md.split("## P1-1 TMEM reuse ordered")[1]
        self.assertIn("| k | `a` | UNDECIDED (1/1) |", p1)
        self.assertIn("### P1-1 UNDECIDED", p1)
        self.assertNotIn("### P1-1 FAIL", p1)
        # With --p1-strict a refused P1 translation is not decided either.
        report = self.report(PASSING, 0, p1_strict=True)
        report["p1_not_checked"] = [
            {"variant": "k__1", "status": "refused", "error": "R4: inline PTX"},
            {"variant": "k__2", "status": "not_applicable", "error": "no TMEM"},
        ]
        self.assertEqual(lkv_py.result(report)["outcome"], "UNDECIDED")
        self.assertEqual(
            lkv_py.result(report)["undecided"],
            ["P1-1: 1 variant(s) the frontend refuses by design: `k__1`"],
        )
        # Its section renders though no input names it (no per-input table: that used to
        # stop report.md with StopIteration).
        self.assertIn(
            "- `k__1`: P1 translation refused: R4: inline PTX", markdown(report)
        )
        # A failed P1 translation is an ERROR, with or without --p1-strict.
        report = self.report(PASSING, 0)
        report["p1_not_checked"] = [
            {"variant": "k__1", "status": "error", "error": "P1 pass internal error: X"}
        ]
        self.assertEqual(lkv_py.exit_status(report), 2)
        self.assertEqual(
            lkv_py.result(report)["error"],
            ["P1-1: 1 variant(s) that failed to translate or check: `k__1`"],
        )

    def test_a_check_of_p1_kirs_only(self):
        # `lkv.py check` of P1 KIRs alone: no P0 or P0-6 KIR, so its outcome is the P1
        # specs' (their FAIL and UNDECIDED only with --p1-strict, their ERRORs always), not
        # "the frontend made no KIR".
        head = "== k / input a\ngrid (1,1,1): 1 CTA(s) x 2 role(s), 9 events; P1: 3 TMEM accesses\n"
        text = head + "P1-1 TMEM reuse ordered: PASS\nVERDICT a P1-1 PASS\n"
        undecided = (
            head + "P1-1 TMEM reuse ordered: FAIL\n"
            "  x.py:15: cta (0,0,0) roles mma / compute: not decided on this input: 1 "
            "conflicting pair(s) of TMEM accesses are ordered only under the ledger's "
            "lockstep contents\n"
            "VERDICT a P1-1 FAIL\nUNDECIDED a P1-1\n"
            "k.lean:9:9: error: Tactic `native_decide` evaluated that the proposition\n"
            "  KV.Holds KV.SpecId.tmemReuse kernel input0_a\nis false\n"
        )
        p1_kir = {**ONE_INPUT, "tmem": {"cols": 512, "base": "zero"}}

        def only_p1(entry):
            for i in entry.get("inputs", []):
                for s in i["specs"].values():
                    for f in s["counterexamples"] + s["notes"]:
                        f["source"], f["line_text"] = None, None
            report = {"case": "unit", "host_rejected": [], "frontend_failures": [],
                      "variants": [], "variants_nb": [], "variants_p1": [entry],
                      "p1_not_checked": [], "nb_not_checked": []}  # fmt: skip
            report["totals"] = lkv_py.totals([], lkv_py.labels_p0(nb=True))
            report["totals_p1"] = lkv_py.totals(
                report["variants_p1"], lkv_py.LABELS_P1,
                lkv_py.no_verdicts(report, lkv_py.LABELS_P1),
            )  # fmt: skip
            return report

        def checked(text, status):
            inputs = lkv_py.parse_lean(text, p1_kir, status)
            return {"variant": "k__1.p1", "kernel": "k", "status": "checked", "p1": True,
                    "input_names": ["a"], "inputs": inputs}  # fmt: skip

        report = only_p1(checked(text, 0))
        r = lkv_py.result(report)
        self.assertEqual((r["outcome"], r["error"], r["undecided"]), ("PASS", [], []))
        md = markdown(report)
        self.assertNotIn("no variant reached the Lean checks", md.lower())
        self.assertIn(
            "No P0 or P0-6 KIR was checked; the P1 checks below have no ERROR", md
        )
        self.assertIn(
            "No P0 or P0-6 KIR reached the Lean checks; the P1 sections below have the "
            "P1 verdicts.",
            md,
        )
        self.assertIn("| k | `a` | PASS |", md.split("## P1-1 TMEM reuse ordered")[1])
        report = only_p1(checked(undecided, 1))
        self.assertEqual(lkv_py.result(report)["outcome"], "PASS")
        report["p1_strict"] = True
        self.assertEqual(lkv_py.result(report)["outcome"], "UNDECIDED")
        self.assertEqual(
            lkv_py.result(report)["undecided"],
            ["P1-1: 1 spec(s) refuted without a certain counterexample (P1-1: 1)"],
        )
        report = only_p1({"variant": "k__1.p1", "kernel": "k", "status": "lean_error",
                          "error": "Lean timed out after 5 s", "p1": True,
                          "input_names": ["a"]})  # fmt: skip
        self.assertEqual(lkv_py.exit_status(report), 2)
        self.assertEqual(
            lkv_py.result(report)["error"],
            ["P1-1: 1 variant(s) that failed to translate or check: `k__1.p1`"],
        )

    def test_p1_2_verdicts_are_labelled_per_spec(self):
        text = (
            "== k / input a\ngrid (1,1,1): 1 CTA(s) x 1 role(s), 9 events; P1: P1-2: 1 bulk store(s)\n"
            "P1-2 async store sources reuse ordered: FAIL\n"
            "  x.py:7: cta (0,0,0) roles w / w: F1: the write at x.py:7 ...: unordered.\n"
            "VERDICT a P1-2 FAIL\n"
            "k.lean:9:9: error: Tactic `native_decide` evaluated that the proposition\n"
            "  KV.Holds KV.SpecId.storeReuse kernel input0_a\nis false\n"
        )
        kir = {**ONE_INPUT, "p1": ["P1-2"]}
        (i,) = lkv_py.parse_lean(text, kir, 1)
        self.assertEqual(list(i["specs"]), ["P1-2"])
        self.assertEqual(i["specs"]["P1-2"]["outcome"], "FAIL")
        for f in i["specs"]["P1-2"]["counterexamples"]:
            f["source"], f["line_text"] = None, None
        report = self.report(PASSING, 0, p1_strict=True)
        report["variants_p1"] = [{"variant": "s.p1", "kernel": "k", "status": "checked",
                                  "p1_specs": ["P1-2"], "inputs": [i]}]  # fmt: skip
        report["p1_not_checked"] = [{"variant": "s", "status": "not_checked", "error": "x",
                                     "specs": ["P1-1"]}]  # fmt: skip
        report["totals_p1"] = lkv_py.totals(
            report["variants_p1"],
            lkv_py.LABELS_P1,
            lkv_py.no_verdicts(report, lkv_py.LABELS_P1),
        )
        self.assertEqual(
            lkv_py.result(report)["fail"], ["P1-2: 1 certain violation(s) (P1-2: 1)"]
        )
        self.assertEqual(report["totals_p1"]["P1-1"]["FAIL"], 0)
        md = markdown(report)
        self.assertIn(
            "## P1-2 async store sources reuse ordered (P1; PTX translation;", md
        )

    def test_export_marker_names_the_revision(self):
        case = {"source": "k.py", "src_root": "src", "rev": "aaaaaaaaaaaa"}
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            self.assertEqual(lkv_py.source_rev(case, root, None), "aaaaaaaaaaaa")
            self.assertIsNone(lkv_py.source_rev(case, root, d))
            mark = root / lkv_py.EXPORT_MARK
            mark.write_text('{"rev": "bbbbbbbbbbbb", "paths": []}')
            self.assertEqual(lkv_py.source_rev(case, root, d), "bbbbbbbbbbbb")

    def test_lean_files_per_input_for_large_kirs(self):
        # --lean-files auto (the default): one Lean file per input from SPLIT_BYTES on
        split = lkv_py.SPLIT_BYTES
        self.assertEqual(lkv_py.lean_groups(3, "auto", split - 1), [[0, 1, 2]])
        self.assertEqual(lkv_py.lean_groups(3, "auto", split), [[0], [1], [2]])
        self.assertEqual(lkv_py.lean_groups(1, "auto", 10**9), [[0]])
        self.assertEqual(lkv_py.lean_groups(0, "auto", 10**9), [[]])
        self.assertEqual(lkv_py.lean_groups(3, "input", 1), [[0], [1], [2]])
        self.assertEqual(lkv_py.lean_groups(3, "kir", 10**9), [[0, 1, 2]])
        fixtures = sorted((SKILL / "tests/lean").glob("*.kir.json"))
        self.assertLess(max(f.stat().st_size for f in fixtures), split)

    def test_check_refuses_two_kir_files_with_one_name(self):
        # Both would be checked as out/lean/k.lean: one file's verdicts for both.
        with tempfile.TemporaryDirectory() as d:
            kirs = [Path(d) / s / "k.kir.json" for s in ("base", "fix")]
            with self.assertRaisesRegex(RuntimeError, "same name: k "):
                lkv_py.layer2(kirs, Path(d) / "out", None, 1, 1)
            self.assertFalse((Path(d) / "out").exists())

    def test_target_reaches_the_ttgir_dump(self):
        calls = []

        def buck_run(target, args, log_path):
            calls.append((target, list(map(str, args))))
            Path(log_path).write_text("stub")
            return 1

        real, lkv_py.buck_run = lkv_py.buck_run, buck_run
        try:
            with tempfile.TemporaryDirectory() as d:
                with self.assertRaisesRegex(RuntimeError, "TTGIR dump failed"):
                    lkv_py.run_frontend(
                        Path(d) / "c.json", {}, Path(d), Path(d), None, "sm_103"
                    )
        finally:
            lkv_py.buck_run = real
        ((target, args),) = calls
        self.assertEqual(target, "frontend/ttgir:dump")
        self.assertEqual(args[args.index("--target") + 1], "sm_103")

    def test_no_p1_reaches_the_frontends(self):
        # run --no-p1: the frontends skip their P1 pass (LKV_P1=0 for the TTGIR to_kir,
        # --no-p1 for the CuTe to_kir, which also gets --jobs and runs after the dump);
        # without it LKV_P1=1 even if the shell has LKV_P1=0 (which made every TLX P1-2 an
        # ERROR: to_kir wrote no P1 line)
        seen, calls = [], []

        def run_frontend(case_path, case, root, out, inputs, target, jobs=1, p1=True):
            seen.append((os.environ.get("LKV_P1"), p1))
            raise RuntimeError("stop")

        def buck_run(target, args, log_path):
            calls.append(list(map(str, args)))
            Path(log_path).write_text("stub")
            return 0 if args[0] == "dump" else 1

        with tempfile.TemporaryDirectory() as d:
            case = Path(d) / "c.json"
            case.write_text(json.dumps({"name": "c", "src_root": "."}))
            for p1 in (False, True):
                args = argparse.Namespace(case=str(case), out=d, src=None, inputs=None,
                                          target="sm_100", frontend="ptx", jobs=1, timeout=1,
                                          p1_strict=False, p1=p1)  # fmt: skip
                with mock.patch.dict(os.environ, {"LKV_P1": "0"}), \
                        mock.patch.object(lkv_py, "run_frontend", run_frontend), \
                        mock.patch.object(lkv_py, "write_report", lambda r, o: 2), \
                        mock.patch.object(lkv_py, "FBCODE", Path(d)), \
                        mock.patch.object(lkv_py, "log"):  # fmt: skip
                    lkv_py.cmd_run(args)
            with mock.patch.object(lkv_py, "buck_run", buck_run):
                for p1 in (False, True):
                    with self.assertRaisesRegex(RuntimeError, "CuTe to_kir failed"):
                        lkv_py.run_frontend(case, {"builder": "b"}, Path(d), Path(d), None,
                                            "sm_100", 3, p1)  # fmt: skip
        self.assertEqual(seen, [("0", False), ("1", True)])
        self.assertEqual([a[0] for a in calls], ["dump", "to_kir"] * 2)
        self.assertEqual([("--no-p1" in a) for a in calls], [False, True, False, False])
        self.assertEqual(calls[1][-3:], ["--jobs", "3", "--no-p1"])

    def test_run_outside_a_checkout_is_an_error(self):
        # A copy of the skill outside an fbsource checkout cannot build the frontend.
        with tempfile.TemporaryDirectory() as d:
            copy = Path(d) / "lean-kernel-verify"
            shutil.copytree(
                SKILL, copy, ignore=shutil.ignore_patterns("tests", "__pycache__")
            )
            r = subprocess.run(
                [sys.executable, "-I", str(copy / "scripts/lkv.py"), "run"]
                + [str(HERE / "cases/probe_cute.json"), "--out", str(Path(d) / "out")],
                capture_output=True,
                text=True,
            )
        self.assertEqual(r.returncode, 2, r.stderr)  # an ERROR; 1 would mean a FAIL
        self.assertIn("must be inside an fbsource checkout", r.stderr)

    def test_default_translation_per_family(self):
        # --frontend, else $LKV_FRONTEND, else ptx for both families
        ttgir, cute = {"src_root": "src"}, {"builder": "b.py"}
        with mock.patch.dict(os.environ):
            os.environ.pop("LKV_FRONTEND", None)
            self.assertEqual(lkv_py.translation_of(ttgir), "ptx")
            self.assertEqual(lkv_py.translation_of(cute), "ptx")
            self.assertEqual(lkv_py.translation_of(ttgir, "legacy"), "legacy")
            self.assertEqual(lkv_py.translation_of(cute, "legacy"), "legacy")
            os.environ["LKV_FRONTEND"] = "legacy"
            self.assertEqual(lkv_py.translation_of(ttgir), "legacy")
            self.assertEqual(lkv_py.translation_of(cute), "legacy")
            self.assertEqual(lkv_py.translation_of(ttgir, "ptx"), "ptx")
            os.environ["LKV_FRONTEND"] = ""  # empty: unset
            self.assertEqual(lkv_py.translation_of(ttgir), "ptx")

    def test_cute_cases_compile_for_the_target(self):
        # the CuTe dump compiles for the run's target (its CUTE_DSL_ARCH: dump.py)
        calls = []

        def buck_run(target, args, log_path):
            calls.append(args)
            Path(log_path).write_text("stub\n")
            return 1  # (stops after the dump)

        case = HERE / "cases/probe_cute.json"
        with mock.patch.object(lkv_py, "buck_run", buck_run):
            for target in ("sm_100", "sm_103"):
                with self.subTest(target=target), tempfile.TemporaryDirectory() as d:
                    with self.assertRaises(RuntimeError):
                        lkv_py.run_cute(
                            case, {}, d, Path(d), Path(d), [], target=target
                        )
                    args = calls[-1]
                    self.assertEqual(args[0], "dump")
                    self.assertEqual(args[args.index("--target") + 1], target)

    def test_case_target(self):
        # a case's "target" is the default of --target (the GPU its kernels need, e.g.
        # tcgen05.ld.red on sm_103); a target outside sm_100/sm_103 is a usage error
        case = json.loads((HERE / "cases/probe_cute.json").read_text())
        text = "case target 'sm_90': expected sm_100 or sm_103"
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "probe_cute.json"
            path.write_text(json.dumps({**case, "target": "sm_90"}))
            r = subprocess.run([sys.executable, "-I", str(LKV), "run", str(path)],
                               capture_output=True, text=True)  # fmt: skip
            self.assertEqual(r.returncode, 2)  # an ERROR (usage); 1 would mean a FAIL
            self.assertIn(text, r.stderr)


class EndToEnd(unittest.TestCase):
    def test_proxy_fence_ring_reuse(self):
        fixture = SKILL / "tests/lean/p1_3/make_fixtures.py"
        with tempfile.TemporaryDirectory() as d:
            subprocess.run([sys.executable, "-I", str(fixture), d], check=True)
            report = lkv(
                "check",
                "proxy_fence_ring_reuse",
                "--p1-strict",
                str(Path(d) / "ring_reuse.kir.json"),
            )
        self.assert_proxy_fence_ring(
            report, "cluster_fence_after_release", "ring_reuse.py:11"
        )

    def test_proxy_fence_ring_tlx(self):
        case = HERE / "cases/proxy_fence_ring_tlx.json"
        report = lkv("run", case.stem, str(case), "--target", "sm_103", "--p1-strict")
        self.assertEqual(report["translation"], "ptx")
        self.assertFalse(report["host_rejected"], report["host_rejected"])
        self.assertFalse(report["frontend_failures"], report["frontend_failures"])
        self.assert_proxy_fence_ring(
            report, "fence_after_release", "lkv_e2e_ring_refill_tlx.py:"
        )

    def test_gather4_tlx(self):
        case = HERE / "cases/gather4_tlx.json"
        report = lkv("run", case.stem, str(case), "--target", "sm_103", "--p1-strict")
        self.assertFalse(report["host_rejected"], report["host_rejected"])
        self.assertFalse(report["frontend_failures"], report["frontend_failures"])
        self.assertEqual(report["result"]["exit_status"], 1)
        self.assertEqual(
            {name: results["P0-4"] for (_, name), results in runs(report).items()},
            {"unfenced_reuse": "PASS", "fenced_reuse": "PASS"},
        )
        results = {
            item["name"]: item["specs"]["P1-3"]
            for variant in report["variants_p1"]
            for item in variant["inputs"]
        }
        self.assertEqual(
            {name: spec["outcome"] for name, spec in results.items()},
            {"unfenced_reuse": "FAIL", "fenced_reuse": "PASS"},
        )
        failures = results["unfenced_reuse"]["counterexamples"]
        self.assertTrue(
            any(item["msg"].startswith("F1:") for item in failures), failures
        )

    def assert_proxy_fence_ring(self, report, late_fence, loc):
        self.assertEqual(report["result"]["exit_status"], 1)
        results = {}
        for variant in report["variants_p1"]:
            self.assertEqual(variant["status"], "checked", variant)
            for case_input in variant["inputs"]:
                name = case_input["name"]
                self.assertNotIn(name, results)
                results[name] = case_input["specs"]["P1-3"]
        self.assertEqual(
            {name: spec["outcome"] for name, spec in results.items()},
            {
                "no_refill": "PASS",
                "unfenced_refill": "FAIL",
                "fence_before_release": "PASS",
                late_fence: "FAIL",
            },
        )
        for name in ("unfenced_refill", late_fence):
            with self.subTest(input=name):
                self.assertTrue(
                    any(
                        loc in item["loc"]
                        and item["msg"].startswith("F1:")
                        and "no fence.proxy.async" in item["msg"]
                        for item in results[name]["counterexamples"]
                    ),
                    results[name],
                )

    def test_certificate_file_timeout(self):
        # The certificate commands of a KIR with representative claims run in a Lean file of
        # their own (`<variant>.cert.lean`, lkv.py `run_certs`), not in the checks' file: its
        # timeout leaves the inputs not certified (PASS outcomes UNDECIDED, with the reason)
        # and keeps the checks' verdicts.
        spec = importlib.util.spec_from_file_location(
            "cursor_fixtures", SKILL / "tests/lean/cursors/make_fixtures.py"
        )
        fixtures = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(fixtures)
        real = subprocess.run

        def cert_times_out(cmd, *args, **kw):
            if str(cmd[-1]).endswith(".cert.lean"):
                raise subprocess.TimeoutExpired(cmd, kw.get("timeout"))
            return real(cmd, *args, **kw)

        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "words.kir.json"
            path.write_text(json.dumps(fixtures.fixtures()["words"]))
            ok = lkv_py.check_kir(path, Path(d), lkv_py.Sources(None), 600)
            with mock.patch.object(lkv_py.subprocess, "run", cert_times_out):
                late = lkv_py.check_kir(path, Path(d), lkv_py.Sources(None), 600)
            self.assertNotIn("#lkv_cursors", (Path(d) / "words.lean").read_text())
            self.assertIn("#lkv_cursors", (Path(d) / "words.cert.lean").read_text())
        self.assertEqual((ok["status"], late["status"]), ("checked", "checked"))
        p01 = ok["inputs"][0]["specs"]["P0-1"]
        self.assertEqual((p01["verdict"], p01["outcome"]), ("PASS", "PASS"))
        for s in late["inputs"][0]["specs"].values():
            self.assertEqual((s["verdict"], s["outcome"]), ("PASS", "UNDECIDED"))
        self.assertIn("cursor certificate: the certificate file timed out after 600 s",
                      late["inputs"][0]["specs"]["P0-1"]["counterexamples"][-1]["msg"])  # fmt: skip

    def test_a_timed_out_input_keeps_the_other_inputs_verdicts(self):
        # One Lean file per input (--lean-files input; auto for a KIR of SPLIT_BYTES): a
        # timeout of one file is an ERROR of its input only (`lean_errors`); the inputs of the
        # other files keep their verdicts, a PASS and a certain FAIL here, which decides the
        # outcome. A variant none of whose files checks stays `lean_error`.
        real = subprocess.run

        def times_out(*stems):
            def run(cmd, *args, **kw):
                if str(cmd[-1]).endswith(stems):
                    raise subprocess.TimeoutExpired(cmd, kw.get("timeout"))
                return real(cmd, *args, **kw)

            return run

        fixture = SKILL / "tests/lean/i32_offset_overflow.kir.json"
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / fixture.name
            path.write_text(fixture.read_text())

            def check():
                return lkv_py.check_kir(
                    path, Path(d), lkv_py.Sources(None), 600, lean_files="input"
                )

            ok = check()
            with mock.patch.object(lkv_py.subprocess, "run", times_out(".in1.lean")):
                late = check()
            with mock.patch.object(
                lkv_py.subprocess, "run", times_out(".in1.lean", ".in2.lean")
            ):
                two = check()
            with mock.patch.object(lkv_py.subprocess, "run", times_out(".lean")):
                none = check()
            out = Path(d) / "out"
            out.mkdir()
            report = {"case": "unit", "host_rejected": [], "frontend_failures": [],
                      "variants": [late]}  # fmt: skip
            with mock.patch.object(lkv_py, "NB_NOT_CHECKED", []), \
                    mock.patch.object(lkv_py, "P1_NOT_CHECKED", []):  # fmt: skip
                status = lkv_py.write_report(report, out)
            md = (out / "report.md").read_text()
        names = ["fits", "wraps", "wraps_in_bounds"]
        self.assertEqual([i["name"] for i in ok["inputs"]], names)
        self.assertEqual(late["status"], "checked")
        self.assertEqual(late["inputs"], [ok["inputs"][0], ok["inputs"][2]])
        self.assertEqual(
            late["lean_errors"],
            [{"inputs": ["wraps"], "error": "Lean timed out after 600 s"}],
        )
        p01 = {i["name"]: i["specs"]["P0-1"]["outcome"] for i in late["inputs"]}
        self.assertEqual(p01, {"fits": "PASS", "wraps_in_bounds": "FAIL"})
        self.assertEqual((none["status"], none["error"]),
                         ("lean_error", "Lean timed out after 600 s"))  # fmt: skip
        # two files of one variant that did not check: one variant, both inputs named
        self.assertEqual(
            lkv_py.result({"variants": [two], "host_rejected": [], "frontend_failures": []})["error"],
            ["1 variant(s) that failed to translate or check: `i32_offset_overflow` "
             "(inputs `wraps`, `wraps_in_bounds`)"],
        )  # fmt: skip
        self.assertEqual(status, 1)
        self.assertEqual(
            {o: report["totals"]["P0-1"][o] for o in lkv_py.OUTCOMES},
            {"PASS": 1, "FAIL": 1, "ERROR": 1, "UNDECIDED": 0},
        )
        self.assertEqual(
            report["result"]["error"],
            ["1 variant(s) that failed to translate or check: `i32_offset_overflow` "
             "(inputs `wraps`)"],
        )  # fmt: skip
        self.assertIn(
            "- `i32_offset_overflow` (inputs `wraps`): lean_error: Lean timed out after "
            "600 s",
            md,
        )
        kernel = json.loads(fixture.read_text())["kernel"]
        self.assertIn(
            f"| {kernel} | `wraps` | " + " | ".join(["**ERROR** (1/1)"] * 5) + " |", md
        )
        self.assertIn(f"| {kernel} | `fits` | " + " | ".join(["PASS"] * 5) + " |", md)
        self.assertIn("| 2 (+1 not checked) |", md)

    def test_lean_fixtures(self):
        fixtures = sorted(str(p) for p in (SKILL / "tests/lean").glob("*.kir.json"))
        report = lkv("check", "lean_fixtures", *fixtures, "--name", "lean_fixtures")
        want, undecided = {}, set()
        for line in (SKILL / "tests/lean/expected.txt").read_text().splitlines():
            f = line.split()
            if f and not f[0].startswith("#"):
                row = dict(zip(SPECS, f[2:7]))
                undecided |= {(*f[:2], s) for s, v in row.items() if v == "UNDECIDED"}
                want[(f[0], f[1])] = {
                    s: "FAIL" if v == "UNDECIDED" else v for s, v in row.items()
                }
        self.assertEqual(runs(report), want)
        self.assert_outcomes(report, undecided)
        self.assertEqual(report["result"]["outcome"], "FAIL")
        found = {}  # fixture -> {"notes": [...], "fails": [...]}, rendered findings
        for v in report["variants"]:
            kinds = found.setdefault(v["variant"], {"notes": [], "fails": []})
            for i in v["inputs"]:
                kinds["fails"] += [i["eval_error"]] if i["eval_error"] else []
                for s in i["specs"].values():
                    kinds["notes"] += map(render, s["notes"])
                    kinds["fails"] += map(render, s["counterexamples"])
        messages = SKILL / "tests/lean/expected_messages.txt"
        for line in messages.read_text().splitlines():
            if not line or line.startswith("#"):
                continue
            fixture, text = line.split(" ", 1)
            kinds = found[fixture]
            if text.startswith("note: "):
                text = text.removeprefix("note: ")
                self.assertTrue(any(text in n for n in kinds["notes"]), (fixture, text))
                self.assertFalse(
                    any(text in c for c in kinds["fails"]), (fixture, text)
                )
            else:
                self.assertTrue(any(text in c for c in kinds["fails"]), (fixture, text))

    def test_lean_files_per_input_and_per_kir_agree(self):
        """One Lean file per case input (--lean-files input) and one per KIR (the default for
        these small fixtures) give the same results, input by input, and with --lean-files
        input a KIR with several inputs gets one Lean file per input."""
        fixtures = [
            str(SKILL / "tests/lean" / f"{n}.kir.json")
            for n in ("handoff", "eval_errors", "pipeline_ok")
        ]
        a = lkv("check", "lean_files_input", *fixtures, "--name", "lean_files",
                "--lean-files", "input")  # fmt: skip
        b = lkv("check", "lean_files_auto", *fixtures, "--name", "lean_files")
        self.assertEqual(runs(a), runs(b))
        self.assertEqual({v["variant"]: v["inputs"] for v in a["variants"]},
                         {v["variant"]: v["inputs"] for v in b["variants"]})  # fmt: skip
        for v in a["variants"]:
            self.assertEqual([Path(f).name for f in v["lean_files"]],
                             [f"{v['variant']}.in{i}.lean" for i in range(len(v["input_names"]))])  # fmt: skip
        self.assertTrue(all("lean_files" not in v for v in b["variants"]))

    def assert_outcomes(self, report, undecided):
        """Every evaluation error has the kind EVAL_ERROR_KINDS pins, and every spec of its
        input that kind's outcome; the UNDECIDED outcomes are the specs expected.txt marks
        UNDECIDED (`undecided`), less the ERRORs of an unexpected evaluation error, and those
        no evaluation error stopped are exactly the specs that list nothing but the
        `not decided` line (its other lines are certain counterexamples); there is no other
        ERROR."""
        outcomes, evals, only_marker = {}, {}, set()
        for v, i in runs_of_report(report):
            if i["eval_error"]:
                evals[(v["variant"], i["name"])] = i["eval_kind"]
            for label, s in i["specs"].items():
                run = (v["variant"], i["name"], label)
                outcomes.setdefault(s["outcome"], set()).add(run)
                msgs = [c["msg"] for c in s["counterexamples"]]
                if (
                    msgs
                    and not s["more"]
                    and all(m.startswith(NOT_DECIDED_HEAD) for m in msgs)
                ):
                    only_marker.add(run)
        self.assertEqual(evals, EVAL_ERROR_KINDS)

        def of_kind(kind):
            return {
                (*x, label)
                for x, k in EVAL_ERROR_KINDS.items()
                if k == kind
                for label in SPECS
            }

        self.assertTrue(of_kind("kernel") <= outcomes["FAIL"])
        self.assertEqual(outcomes["ERROR"], of_kind("unexpected"))
        self.assertEqual(outcomes["UNDECIDED"], undecided - outcomes["ERROR"])
        self.assertEqual(outcomes["UNDECIDED"] - of_kind("limit"), only_marker)

    def assert_shell_env_ignored(self, name, report):
        """The frontend dropped SHELL_ENV and the report lists the dropped values."""
        env = report["env"]
        self.assertEqual(env["case"], {})
        md = env_section((OUT / name / "report.md").read_text())
        for k, v in SHELL_ENV.items():
            self.assertEqual(env["unset"].get(k), v)
            self.assertNotIn(k, env["effective"])
            self.assertIn(f"`{k}={v}`", md)

    def assert_rejected(self, name, report, want):
        """report.json and report.md list exactly the inputs of `want` as rejected by the
        host, each with an error matching its pattern."""
        got = {r["input"]: r["error"] for r in report["host_rejected"]}
        self.assertEqual(set(got), set(want))
        md = (OUT / name / "report.md").read_text()
        rejected = md.split("## Inputs the host code rejected")[1].split("\n## ")[0]
        for inp, pattern in want.items():
            self.assertRegex(got[inp], pattern)
            self.assertIn(f"- `{inp}`: {got[inp]}", rejected)

    def test_probe_tlx(self):
        report = self.probe_tlx("probe_tlx")
        self.assertEqual(report["translation"], "ptx")  # the TLX/Triton default
        self.assertEqual(kir_irs(report), {"ptx"})

    def test_probe_tlx_legacy(self):
        report = self.probe_tlx("probe_tlx_legacy", "--frontend", "legacy")
        self.assertEqual(report["translation"], "legacy")
        self.assertEqual(kir_irs(report), {"ttgir"})
        md = (OUT / "probe_tlx_legacy/report.md").read_text()
        self.assertIn("- translation: `legacy`", md)

    def probe_tlx(self, out, *args):
        """`lkv.py run` of probe_tlx into OUT/out (args: lkv.py options) and its checks;
        returns the report."""
        case = str(HERE / "cases/probe_tlx.json")
        report = lkv("run", out, case, *args, env=SHELL_ENV)
        self.assert_shell_env_ignored(out, report)
        self.assertEqual(report["result"]["outcome"], "FAIL")  # the seeded bug
        got = runs(report)
        self.assertEqual(
            sorted(i for _, i in got),
            [
                "aligned",
                "below_block",
                "below_block_floor",
                "empty",
                "partial",
                "partial_floor",
            ],
        )
        for (_, name), verdicts in got.items():
            # A floor grid leaves the tail unwritten: P0-3 holes.
            want = {"P0-3"} if name.endswith("_floor") else set()
            self.assertEqual(failing(verdicts), want, name)
        self.assert_rejected(
            out,
            report,
            {
                "two_dim": r"^ValueError: probe takes a 1-D tensor at lkv_e2e_probe_tlx\.py:\d+$",
                "empty_skipped": r"^no launch of probe \(the host launched: nothing\)$",
            },
        )
        return report

    def test_probe_cute(self):
        report = self.probe_cute("probe_cute")
        self.assertEqual(report["translation"], "ptx")  # the default
        self.assertEqual(kir_irs(report), {"ptx"})
        md = (OUT / "probe_cute/report.md").read_text()
        self.assertIn("- translation: `ptx`", md)

    def test_probe_cute_legacy(self):
        report = self.probe_cute("probe_cute_legacy", "--frontend", "legacy")
        self.assertEqual(report["translation"], "legacy")
        self.assertEqual(kir_irs(report), {"cute-mlir"})
        md = (OUT / "probe_cute_legacy/report.md").read_text()
        self.assertIn("- translation: `legacy`", md)

    def probe_cute(self, out, *args):
        """`lkv.py run` of probe_cute into OUT/out (args: lkv.py options) and its checks;
        returns the report."""
        case = str(HERE / "cases/probe_cute.json")
        report = lkv("run", out, case, *args, env=SHELL_ENV)
        self.assert_shell_env_ignored(out, report)
        self.assertEqual(report["result"]["outcome"], "FAIL")  # the seeded bug
        got = runs(report)
        self.assertEqual(sorted(i for _, i in got), ["n0", "n100", "n128"])
        for (_, name), verdicts in got.items():
            # n100 / n0: 28 / 128 threads read and write past the end (P0-1), and those
            # writes leave the intended region (P0-3).
            want = {"P0-1", "P0-3"} if name != "n128" else set()
            self.assertEqual(failing(verdicts), want, name)
        self.assert_rejected(
            out,
            report,
            {
                "n200": r"^ValueError: probe takes at most 128 elements at lkv_e2e_probe_cute\.py:\d+$"
            },
        )
        # The probe has no tensor memory, no bulk store and no async-proxy access of shared
        # memory: no P1 spec applies (the legacy translation checks neither P1-2 nor P1-3),
        # and nothing else changes.
        self.assertEqual(report["variants_p1"], [])
        p12 = "not_checked" if report["translation"] == "legacy" else "not_applicable"
        self.assertEqual(
            sorted((x["status"], tuple(x["specs"])) for x in report["p1_not_checked"]),
            [("not_applicable", ("P1-1",)), (p12, ("P1-2",)), (p12, ("P1-3",))],
        )
        return report


if __name__ == "__main__":
    unittest.main()
