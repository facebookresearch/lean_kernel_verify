# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""lkv: lean-kernel-verify end to end, one command per case.

    python3 -I lkv.py run CASE.json [--src DIR] [--out DIR] [--inputs a,b]
                                    [--target sm_100|sm_103] [--frontend legacy|ptx]
                                    [--jobs N] [--timeout S] [--no-p1] [--p1-strict]
    python3 -I lkv.py check KIR.json... --out DIR [--name NAME] [--src DIR] [--jobs N]
                                    [--timeout S] [--p1-strict]
    python3 -I lkv.py export REV OUT_DIR PATH... [--package-root R]

run    dump with the case's frontend (a buck2 binary: CuTe DSL if the case has a
       "builder", the binary of its `dsl`; the raw-PTX frontend for `"frontend":
       "rawptx"`, host code that embeds PTX (references/frontend_rawptx.md: PTX
       translation only, the target from the case's `arch`); else TTGIR for TLX/Triton;
       TTGIR and the CuTe DSL compile for the target, sm_100 or sm_103) -> to_kir ->
       frontend/kir.py -> frontend/emit_lean.py -> scripts/run_lean_check.sh, then
       <out>/report.json and <out>/report.md. Default out:
       /tmp/lkv_runs/<case dir name>/<case name>. Both frontends list what to_kir made,
       per variant, in a report.json (TTGIR: next to dump.json, CuTe: kir/report.json),
       which run reads: a frontend that wrote none failed. The case's `env` reaches the
       frontend with the case file; the frontend pins the environment to it before
       importing the compiler and the kernel (frontend/ttgir/host_env.py) and the report
       repeats its record (dump.json "env": the case's env, the shell values it ignored,
       the effective values, Triton's cache-invalidating variables).
       --frontend selects to_kir's Layer-1 translation (default $LKV_FRONTEND, else ptx):
       legacy translates the TTGIR / CuTe DSL MLIR, ptx the kernel's PTX
       (references/frontend_ptx.md); run
       sets LKV_FRONTEND for the frontend, and the report names the translation
       (report.json "translation"). The PTX translation also checks a TTGIR variant whose
       launches prefer other cluster dims in its all-preferred geometry, as a variant of
       its own (`<spec>@cluster<dims>`, on the inputs of its specialization; a failed one
       counts for them). Both frontends dump and translate in two processes
       (logs/dump.log, logs/to_kir.log); to_kir runs the passes of the variants (P0, P0-6,
       P1) in up to --jobs processes.
check  the Layer-2 half of `run` on existing KIR files (e.g. tests/lean fixtures).
       Both write one Lean file per case input of a KIR of at least 64 KiB
       (`<variant>.in<i>.lean`) and one `<variant>.lean` for a smaller KIR or a KIR with one
       input (--lean-files input|kir: per input or per KIR for all), all reading the KIR's
       data files, and run --jobs Lean files at a time (default min(8, CPUs)), over the
       inputs of every KIR; a variant's Lean seconds are its files' sum. A Lean error or
       timeout of one of its files is an ERROR of that file's inputs only (report.json
       `lean_errors`; the report names them with the error, e.g. "Lean timed out after
       S s"): its other files' inputs keep their verdicts, as each file checks its own
       inputs; a variant none of whose files checks (one with one file) is `lean_error`.
       A KIR with representative claims also
       gets `<variant>.cert.lean`, its certificate commands (ticket, cursor) for all inputs,
       run beside the others: a timeout or failure of that file leaves the inputs not
       certified (their PASSes UNDECIDED, as on any uncertified input) and never touches
       the verdicts. Each Lean process
       evaluates independent parts of an input (CTAs, cluster ledgers) in parallel tasks on
       LKV_LEAN_THREADS threads, default max(2, CPUs // jobs): the CPUs shared among the
       files, and at least two, as lean's elaboration uses a second thread.
export write fbsource PATHs at REV under OUT_DIR with read-only `sl files`/`sl cat`: a
       file with the first-party modules it imports at OUT_DIR/<path below fbcode/>
       (TLX/Triton cases), a directory as a package at OUT_DIR/<basename>/ (CuTe cases),
       or with --package-root R at OUT_DIR/<path below R>/ (a package that imports
       itself by its full path).
       OUT_DIR/LKV_EXPORT.json records the revision; `run --src OUT_DIR` reports it.

P2 specs (opt-in, a case with `determinism`: references/specs.md "P2"): decided per input on
the P0 KIR, P2-2 on the CLC schedule inputs (`<name>@clc:<schedule>`) against their group's
first, P2-3 on the PTX translation only (the legacy translations record no nondet facts: "not
checked"); reported with the P0 specs and part of the outcome.

P1 specs: P1-1 (TMEM reuse ordered), P1-2 (async store sources reuse ordered) and P1-3
(async-proxy shared-memory accesses ordered), each for both families in the PTX
translation (the legacy translations: P1-1 of CuTe kernels only). Both frontends also
write a P1 KIR per variant that allocates TMEM, has a bulk async store or another
async-proxy access of shared memory (CuTe `<kernel>__<digest>.p1.json`, TTGIR `<spec>.p1.json` and for a
preferred cluster geometry `<spec>@cluster<dims>.p1.json`, as P0), deciding the P1 specs
that translate (its top-level "p1", or P1-1 alone for one with a "tmem" and no "p1"); run
checks it like a P0 KIR (unless --no-p1, with which the frontends skip their P1 pass: run
sets LKV_P1=0 for the TTGIR to_kir and passes --no-p1 to the CuTe to_kir, and sets
LKV_P1=1 otherwise, whatever the shell's value) and reports its verdicts in a section of
their own and in report.json "variants_p1" / "totals_p1" / "p1_not_checked" (each P1 spec
a variant's P1 KIR does not decide: refused, failed, not applicable or, in the legacy
translations, not checked, with the specs it concerns). The P1 specs' FAIL and UNDECIDED
verdicts count toward the outcome only with --p1-strict; their ERRORs always do (they are
failures of LKV). So a `check` of P1 KIRs alone (no P0 or P0-6 KIR) has the P1 specs'
outcome: ERROR if one of them is an ERROR, else PASS (with --p1-strict their FAIL or
UNDECIDED, as in a run).

P0-6 (named barriers convergent, both families): to_kir also writes a P0-6 KIR per variant
from its PTX, whatever the translation and also where the P0 translation refuses the
variant (`<spec>.nb.json`, `<kernel>__<digest>.nb.json`; frontend/ptx/nbar.py), and per
TTGIR variant whose launches prefer other cluster dims one for that all-preferred
geometry (`<spec>@cluster<dims>.nb.json`, as the PTX translation's P0 KIR). run checks
it like a P0 KIR; its verdicts are P0 verdicts (the per-input table, the summary, the
findings, the outcome and exit status) and report.json keeps them in "variants_nb" (with
the frontend's classification of every barrier site, "nb_sites", and "nb_held", the most
arrivals the warp-ahead reading holds or may hold on one input) and "nb_not_checked"
(variants whose barrier pass refused, failed or did not finish);
report.md lists the variants whose P0-6 verdicts rest on the warp-ahead reading and the
barrier sites the pass could not count.

A verdict is per (KIR variant, input, spec), and it has one of four outcomes:
  PASS       the theorem `KV.Holds` was proved (lean/KV/Command.lean: one evaluation of the
             input decides every spec, with the trust of native_decide; a variant gets
             verdicts only if Lean reports no error and every (input, spec) has its theorem);
  FAIL       a violation certain in the extracted model: the negation of `KV.Holds` was
             proved, with a certain counterexample (each IR loc resolved to the line of the exported
             source), or the input's evaluation stopped at a certain error of the kernel
             (Lean's `evaluation error (kernel error)`: a failed device assert, a barrier
             index out of range, a loop that never ends, a negative grid);
  ERROR      LKV, the case or the environment failed and must be fixed: an INCONSISTENT
             verdict (Lean's finder and decision procedure disagree: a Layer 2 bug), an
             `evaluation error (unexpected)` (e.g. a `while` over `max_iters`, an IR
             inconsistency), or a variant that failed to translate or check (a frontend
             error, invalid KIR, a Lean error or timeout: every spec of each of its inputs);
  UNDECIDED  not decided where LKV has a known limit, and not an error: the negation was
             proved without a certain counterexample (Lean prints
             `UNDECIDED <input> <spec>`: an `evaluation error (model limit)` such as a
             division by zero, a role trace stopped at an out-of-bounds metadata load
             or a model assumption (KIR `assume`) that does not hold, with nothing
             certain found (for an assumption, in the clusters where no trace stopped
             at one), a cluster whose barrier ledger does not
             converge (P0-2, P0-4), another CTA's TMA bytes that balance only if a
             landing completes a later phase than its issue order shows (P0-4), a named
             barrier P0-6 cannot count or pair for certain, P1-1 pairs that only the
             lockstep contents or named barriers used with two counts (in no fixed
             per-phase pattern) might order or
             that follow a wait that never returns in the lockstep model, or
             P1-2 pairs that only the lockstep reading or an issuing thread's program
             order the KIR does not pin down might order, that involve a load's landing
             not known to complete before the store is issued, or that follow a wait
             that never returns in the lockstep model, and P1-2 stores whose bytes meet
             shared bytes written outside its events (KIR `misses`), or P1-3 pairs of a
             generic and an async-proxy access that only the lockstep reading or a lane
             identity the KIR does not pin down orders, with a landing not shown
             complete, or after a wait that never returns in the lockstep model), or the variant is
             a construct the frontend refuses by design (every spec of its inputs).
Notes are findings that are not certain violations (references/specs.md); they are listed
per spec and source line and never change a verdict. Verdicts cover only the case's
inputs.

Inputs the case's host code rejects are listed in the report, and the other inputs still
run (both frontends): the exported sources raised for the input (a validation `raise` or
`assert`, or a failed torch check such as `torch._assert_async`; the report gives the
exception and its source line, and launches made before it are still checked), or the host
made no launch (TTGIR: of the case's `kernel`). Any other exception of the host call fails
the frontend.

Outcome of a run (report.md "Result", report.json "result") and exit status, from the P0
verdicts (P0-6 included), the P1 specs' ERRORs, and their FAIL and UNDECIDED with
--p1-strict:
  1 FAIL       some verdict FAILs: a certain violation, whatever else failed;
  2 ERROR      no FAIL, but something failed: an ERROR verdict, a variant that failed to
               translate or check, a pipeline error, or no KIR at all;
  0 UNDECIDED  no FAIL and no ERROR, but something is not decided by a known limit (also a
               case whose every variant the frontend refuses by design);
  0 PASS       every spec is proved on every input of every variant.
Rejected inputs count as none of these. lkv.py's own errors (usage, export, an exception)
also exit 2, so exit status 1 always means a certain violation and 0 means nothing needs a
fix. report.json's keys and counts: references/specs.md, "report.json".
"""

import argparse
import concurrent.futures
import importlib.util
import json
import os
import re
import subprocess
import sys
import threading
import time
import traceback
from collections import Counter, defaultdict
from pathlib import Path

sys.dont_write_bytecode = True  # keep the skill tree free of __pycache__
SKILL = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SKILL / "frontend"))
import emit_lean  # noqa: E402
import kir  # noqa: E402

# The fbcode directory of the checkout holding the skill: `run` builds the frontends there
# with buck2. None for a copy outside a checkout, where only `check` works.
FBCODE = next((p for p in SKILL.parents if p.name == "fbcode"), None)
TARGETS = f"fbcode//{SKILL.relative_to(FBCODE)}" if FBCODE else None
# The specs: their labels by Lean `KV.SpecId` name, their titles (frontend/kir.py `SPECS`).
SPECS = {name: label for label, (name, _) in kir.SPECS.items()}
EXPORT_MARK = "LKV_EXPORT.json"
TITLES = {label: title for label, (_, title) in kir.SPECS.items()}
LABELS = kir.P0_LABELS
# P1 specs: decided on the P1 KIR (`<kernel>__<digest>.p1.json`, `<spec>.p1.json`) and
# reported in their own section; their FAIL and UNDECIDED change the exit status only with
# --p1-strict, their ERRORs always.
LABELS_P1 = list(kir.P1_LABELS)
# P0-6: decided on the P0-6 KIR (`.nb.json`) of every variant, reported with the P0 specs.
LABELS_NB = kir.NB_LABELS
# P0-7: decided on a P0 KIR with sync tensors (kir.md change 18), reported with the P0 specs
# (their columns appear once a checked KIR has sync tensors: labels_p0).
LABELS_GLOBAL = kir.GLOBAL_LABELS
GLOBAL_ON: list = []
# P2: decided on a P0 KIR with `determinism` (kir.md change 51), reported with the P0 specs
# (their columns appear once the case or a checked KIR asks for them: labels_p0).
LABELS_P2 = kir.DET_LABELS
P2_ON: list = []
# kir.md change 18: a KIR whose top-level `representative` names "claims" (the claiming CTAs
# claim in turn) was evaluated on one feasible schedule: every spec may depend on which work
# a CTA claims, so a PASS is UNDECIDED (a FAIL is witnessed by that schedule and stays a FAIL;
# Eval.lean `claimTurnsFeasible` refuses a schedule the run's cross-CTA order may contradict).
SCHEDULE_SPECS = {
    "claims": tuple(LABELS + LABELS_NB + LABELS_GLOBAL + LABELS_P1 + LABELS_P2)
}
SCHEDULE_WHY = {"claims": "the claiming CTAs claim in turn"}
# kir.md change 29: the specs of hangs, which a KIR's `spins` (spins on shared memory the
# translation dropped, assumed to end) leave undecided where they pass (_spins)
SPIN_SPECS = ("P0-2", "P0-7")


def labels_p0(nb=False):
    """The P0 columns: P0-1..P0-5, with `nb` P0-6, P0-7 when a checked KIR has sync
    tensors, and P2-1..P2-3 when the case or a checked KIR asks for determinism."""
    return (LABELS + (LABELS_NB if nb else []) + (LABELS_GLOBAL if GLOBAL_ON else [])
            + (LABELS_P2 if P2_ON else []))  # fmt: skip


def has_sync(k):
    """The KIR has sync tensors (kir.md change 18): P0-7 applies."""
    return any(t.get("sync") for t in k.get("tensors", []))


def witness_info(k):
    """What a P0-6 witness KIR's FAILs rest on besides P0-6's trust items (kir.md change 23;
    merge_witness's note): the tensors its takes read, the words it claims on (the
    representative claim schedule), the writes of sync tensors its frontend did not see
    (`nbar.unseen`, per tensor) and the sync tensors whose start value 0 its frontend could
    not check (`nbar.start_assumed`, with why), or None for any other KIR."""
    nb = k.get("nbar")
    if not isinstance(nb, dict) or nb.get("witness") is not True:
        return None
    taken, claimed = set(), set()
    stack = [s for r in k.get("roles", []) for s in r.get("body", [])]
    while stack:
        st = stack.pop()
        if st.get("ev") == "gtake":
            taken.add(st["tensor"])
        elif st.get("ev") == "gclaim":
            claimed.add(st["tensor"])
        stack += [x for key in ("body", "then", "else") for x in st.get(key, [])]
    return {"taken": sorted(taken), "claimed": sorted(claimed),
            "unseen": dict(nb.get("unseen") or {}),
            "start_assumed": dict(nb.get("start_assumed") or {})}  # fmt: skip


# Outcomes of a verdict and of a run (module doc), and the run's exit status.
OUTCOMES = ("PASS", "FAIL", "ERROR", "UNDECIDED")
EXIT_STATUS = {"PASS": 0, "UNDECIDED": 0, "FAIL": 1, "ERROR": 2}


def log(msg):
    print(f"[lkv] {msg}", file=sys.stderr, flush=True)


def lean_threads(jobs):
    """Threads of each Lean process (scripts/run_lean_check.sh's -j): $LKV_LEAN_THREADS if
    set, else the CPUs this process may use shared among `jobs` Lean files at a time, and at
    least 2 (lean elaborates on a second thread: with one, elaboration is slower than lean's
    default, which starts a worker per CPU in every process)."""
    if os.environ.get("LKV_LEAN_THREADS", "").isdigit():
        return max(1, int(os.environ["LKV_LEAN_THREADS"]))
    cpus = (
        len(os.sched_getaffinity(0))
        if hasattr(os, "sched_getaffinity")
        else os.cpu_count() or 1
    )
    return max(2, cpus // max(1, jobs))


def die(msg):
    """Stop without verdicts: exit status 2 (ERROR, a failure to fix), never 1 (a FAIL)."""
    print(msg, file=sys.stderr, flush=True)
    sys.exit(EXIT_STATUS["ERROR"])


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# ------------------------------------------------------------------- export


def export(rev, out, paths, package_root=None):
    root = Path(
        subprocess.run(
            ["sl", "root"], cwd=SKILL, capture_output=True, text=True, check=True
        ).stdout.strip()
    )
    node = subprocess.run(
        ["sl", "log", "-r", rev, "-l", "1", "-T", "{node|short}"],
        cwd=root,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    mark = out / EXPORT_MARK
    done = (
        json.loads(mark.read_text()) if mark.is_file() else {"rev": node, "paths": []}
    )
    if done["rev"] != node:
        die(f"export: {out} holds an export of {done['rev']}, not {node}")
    export_src = load_module("lkv_export_src", SKILL / "frontend/ttgir/export_src.py")
    cute_main = load_module("lkv_cute_main", SKILL / "frontend/cute/main.py")
    os.chdir(root)  # export_src runs `sl cat` in the current directory
    for path in (p.strip("/") for p in paths):
        listing = subprocess.run(
            ["sl", "files", "-r", rev, "--include", f"path:{path}"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.split()
        if any(f.startswith(path + "/") for f in listing):
            dest = out
            if package_root:  # keep the package path below the root (absolute imports)
                rel = Path(path).relative_to(package_root.strip("/"))
                dest = out / rel.parent
                dest.mkdir(parents=True, exist_ok=True)
            cute_main.export(rev, path, dest, root)
        elif path in listing:
            for rel in export_src.export(rev, out, [path]):
                print(out / rel)
        else:
            die(f"export: {path} does not exist at {rev}")
        done["paths"] = sorted({*done["paths"], path})
        mark.write_text(json.dumps(done, indent=1))


# ----------------------------------------------------------------- frontends


def buck_run(target, args, log_path):
    """Run a frontend binary; its output goes to log_path. Returns the exit status."""
    cmd = [
        "buck2",
        "run",
        "--client-metadata=id=lean_kernel_verify",
        f"{TARGETS}/{target}",
        "--",
        *map(str, args),
    ]
    log(f"{' '.join(cmd)}  (log: {log_path})")
    with open(log_path, "w") as f:
        return subprocess.run(
            cmd, cwd=FBCODE, stdout=f, stderr=subprocess.STDOUT
        ).returncode


def tail(path, n=15):
    return "\n".join(Path(path).read_text(errors="replace").splitlines()[-n:])


def frontend_of(case):
    """The case's frontend: CuTe DSL if it has a "builder", the raw-PTX frontend
    (references/frontend_rawptx.md) if it says `"frontend": "rawptx"`, else TTGIR."""
    if "builder" in case:
        return "cute"
    return "rawptx" if case.get("frontend") == "rawptx" else "ttgir"


# The Layer-1 translation of each family when neither --frontend nor $LKV_FRONTEND names
# one (references/frontend_ptx.md): the PTX translation for all (the raw-PTX frontend has
# no other).
DEFAULT_TRANSLATION = {"ttgir": "ptx", "cute": "ptx", "rawptx": "ptx"}


def translation_of(case, chosen=None):
    """The translation `run` uses for `case`: --frontend (`chosen`), else
    $LKV_FRONTEND, else the family's default (DEFAULT_TRANSLATION)."""
    env = os.environ.get("LKV_FRONTEND")
    return chosen or env or DEFAULT_TRANSLATION[frontend_of(case)]


def src_root(case_path, case, src):
    """The exported source tree: --src, else the case's, relative to the case file."""
    if src:
        return Path(src).resolve()
    given = case["source"]["src"] if frontend_of(case) == "cute" else case["src_root"]
    return (case_path.parent / given).resolve()


def source_rev(case, root, src):
    """The revision of the analyzed sources: the one `export` recorded in the tree, else
    the case's when its own tree is analyzed, else unknown (None)."""
    mark = root / EXPORT_MARK
    if mark.is_file():
        return json.loads(mark.read_text())["rev"]
    if src:
        return None
    return case["source"].get("rev") if frontend_of(case) == "cute" else case.get("rev")


def run_frontend(case_path, case, root, out, inputs, target, jobs=1, p1=True):
    """Dump and translate; returns ([KIR paths], [{"variant", "kernel", "inputs", "kind",
    "error"}] for the variants without a KIR, [{"input", "error"}] for the inputs the host
    code rejected: the dump's `host_error`, an exception the exported sources raised or no
    launch, in either frontend). Raises RuntimeError if the frontend itself failed.
    Without `p1` the CuTe to_kir skips its P1 pass (--no-p1; the TTGIR to_kir reads
    LKV_P1, which cmd_run sets)."""
    fe = out / "frontend"
    logs = out / "logs"
    fe.mkdir(parents=True, exist_ok=True)
    logs.mkdir(parents=True, exist_ok=True)
    sel = ["--inputs", inputs] if inputs else []
    if frontend_of(case) == "cute":
        kirs, failures = run_cute(
            case_path, case, root, fe, logs, sel, jobs, p1, target
        )
    elif frontend_of(case) == "rawptx":
        kirs, failures = run_rawptx(case_path, case, root, fe, logs, sel, jobs)
    else:
        kirs, failures = run_ttgir(case_path, root, fe, logs, sel, target, jobs)
    rejected = [
        {"input": i["name"], "error": i["host_error"]}
        for i in json.loads((fe / "dump.json").read_text())["inputs"]
        if "host_error" in i
    ]
    return kirs, failures, rejected


# The CuTe frontend binary of each DSL a case may name (`dsl`, default 4.4.2).
CUTE_BINARIES = {
    "4.4.2": "frontend/cute:lkv_cute",
    "4.6.1": "frontend/cute:lkv_cute_461",
}


def run_cute(case_path, case, root, fe, logs, sel, jobs=1, p1=True, target="sm_100"):
    """The CuTe frontend binary's dump (`sel`: its --inputs; compiled for `target`), then
    its to_kir in a process of its own (--jobs processes for the passes of the variants;
    --no-p1 without `p1`): frontend_report of its kir/report.json."""
    dsl = case.get("dsl", "4.4.2")
    if dsl not in CUTE_BINARIES:
        raise RuntimeError(
            f"the case names CuTe DSL {dsl}; supported: {sorted(CUTE_BINARIES)}"
        )
    status = buck_run(
        CUTE_BINARIES[dsl],
        ["dump", case_path, "--src", root, "--out", fe, "--target", target, *sel],
        logs / "dump.log",
    )
    if status != 0:
        raise RuntimeError(f"CuTe dump failed:\n{tail(logs / 'dump.log')}")
    status = buck_run(
        CUTE_BINARIES[dsl],
        ["to_kir", case_path, "--out", fe, "--jobs", jobs]
        + ([] if p1 else ["--no-p1"]),
        logs / "to_kir.log",
    )
    return frontend_report(
        fe / "kir" / "report.json", logs / "to_kir.log", "CuTe to_kir", status != 0
    )


def frontend_report(report, log, what, failed=False):
    """([KIR paths], [{variant, kernel, inputs, kind, error}] for the variants without a
    P0 KIR, kind "gap" or "error") from a frontend's report.json (`log`: its log): one
    entry per variant (the TTGIR to_kir's names it, `variant`; the CuTe frontend's
    kir/report.json by `kernel` and `digest`, plus a `(host)` entry per rejected input,
    which dump.json gives) with the inputs that launched it, its P0 KIR (`kir`) or why it
    has none (`error`, `kind`), and its P0-6 and P1 results (`nb`: {status, kir | error};
    `p1`: [{status, kir | error, specs}], each P1 spec in one entry). Fills NB_NOT_CHECKED,
    P1_NOT_CHECKED and LOC_QUALITY. RuntimeError if the frontend `failed` or wrote no
    report.json."""
    if failed or not report.exists():
        raise RuntimeError(f"{what} failed:\n{tail(log)}")
    kirs, failures = [], []
    for e in json.loads(report.read_text()):
        if e["kernel"] == "(host)":  # a rejected input, read from dump.json
            continue
        name = e.get("variant") or f"{e['kernel']}__{e['digest']}"
        base = {"variant": name, "kernel": e["kernel"], "inputs": e.get("inputs", [])}
        if e.get("not_tensors"):
            NOT_TENSORS[name] = e["not_tensors"]
        if "kir" in e:
            kirs.append(Path(e["kir"]))
            if "loc_quality" in e:
                LOC_QUALITY[name] = e["loc_quality"]
        elif "error" in e:
            failures.append({**base, "kind": e.get("kind", "gap"), "error": e["error"]})
        nb = e.get("nb")
        if nb and nb["status"] == "checked":
            kirs.append(Path(nb["kir"]))
            if nb.get("witness"):  # its witness KIR (merge_witness)
                kirs.append(Path(nb["witness"]))
        elif nb:
            kind = "error" if nb["status"] == "error" else "gap"
            NB_NOT_CHECKED.append({**base, "variant": f"{name}.nb", "kind": kind,
                                   "error": nb.get("error", "")})  # fmt: skip
        for p1 in e.get("p1") or []:
            if p1["status"] == "checked":
                kirs.append(Path(p1["kir"]))
            else:
                P1_NOT_CHECKED.append({**base, "status": p1["status"],
                                       "error": p1.get("error", ""), "specs": p1["specs"]})  # fmt: skip
    return kirs, failures


# P1 translations without a P1 KIR (refused, failed: "error", not applicable), filled by
# the frontends.
P1_NOT_CHECKED = []
# Variants without a P0-6 KIR ({variant, kernel, inputs, kind: "gap" | "error", error}),
# filled by the frontends.
NB_NOT_CHECKED = []
# KIRs whose source lines are best effort, {variant: "line_only"}, filled by run_cute:
# the CuTe frontend's PTX translation (LKV_FRONTEND=ptx) under DSL 4.4.2, whose PTX
# attributes code to the wrong source files, takes only the line numbers, in the
# kernel's own source file. Empty for the legacy translation: no report key.
LOC_QUALITY = {}
# The parameters a TLX/Triton case's `tensors` or `intended_writes` name that are no
# tensors in a variant (None or a scalar there: the entry does not apply),
# {variant: {name: what it is}}, filled from the frontend's report (to_kir not_tensors).
NOT_TENSORS = {}


def run_ttgir(case_path, root, fe, logs, sel, target, jobs=1):
    """The TTGIR frontend (dump, then to_kir): frontend_report of to_kir's report.json
    (frontend/ttgir/to_kir.py `Report`)."""
    status = buck_run(
        "frontend/ttgir:dump",
        ["--case", case_path, "--src", root, "--out", fe, "--target", target, *sel],
        logs / "dump.log",
    )
    if status != 0:
        raise RuntimeError(f"TTGIR dump failed:\n{tail(logs / 'dump.log')}")
    for old in [*fe.glob("*.kir.json"), *fe.glob("*.nb.json"), *fe.glob("*.nbw.json"),
                *fe.glob("*.p1.json"), *fe.glob("report.json")]:  # fmt: skip
        old.unlink()
    # Its exit status says only whether some P0 KIR failed: report.json has the rest.
    buck_run(
        "frontend/ttgir:to_kir",
        ["--dump", fe / "dump.json", "--case", case_path, "--jobs", jobs],
        logs / "to_kir.log",
    )
    return frontend_report(fe / "report.json", logs / "to_kir.log", "TTGIR to_kir")


def run_rawptx(case_path, case, root, fe, logs, sel, jobs=1):
    """The raw-PTX frontend (references/frontend_rawptx.md): its dump, then its to_kir
    (which reads LKV_P1, as the TTGIR one): frontend_report of the report.json of each
    kernel directory the dump wrote (the case's `analyze` prefixes only, if it has them)."""
    for old in fe.glob("k*/*.json"):
        old.unlink()
    status = buck_run(
        "frontend/rawptx:rawptx",
        ["dump", "--case", case_path, "--src", root, "--out", fe, *sel],
        logs / "dump.log",
    )
    if status != 0:
        raise RuntimeError(f"rawptx dump failed:\n{tail(logs / 'dump.log')}")
    buck_run(
        "frontend/rawptx:rawptx",
        ["to_kir", "--dump-root", fe, "--case", case_path, "--jobs", jobs],
        logs / "to_kir.log",
    )
    kirs, failures = [], []
    for k in json.loads((fe / "dump.json").read_text())["kernels"]:
        if case.get("analyze") and not any(
            k["entry"].startswith(a) for a in case["analyze"]
        ):
            continue
        got = frontend_report(
            fe / k["dir"] / "report.json",
            logs / "to_kir.log",
            f"rawptx to_kir ({k['dir']})",
        )
        kirs += got[0]
        failures += got[1]
    return kirs, failures


# ------------------------------------------------------------------- Layer 2


class Sources:
    """IR loc `path:line` -> (exported file:line, text of that line); a generated source's
    loc `<name>:line` (`generated`: {name: path of the dump's copy}) -> that copy's line;
    with `fe` (the raw-PTX frontend's directory), a PTX line `<kernel dir>/<spec>.ptx:line`
    -> that line of the PTX the dump wrote, with the `.loc` file:line in effect there."""

    def __init__(self, root, generated=None, fe=None):
        self.root = root
        self.generated = generated or {}
        self.files = {}
        self.fe = fe
        self.locs = {}

    def resolve(self, loc):
        path, _, line = loc.rpartition(":")
        if self.fe is not None and path.endswith(".ptx") and line.isdigit():
            return self._ptx_line(path, int(line))
        if not line.isdigit() or (self.root is None and path not in self.generated):
            return None, None
        cands = (
            (self.generated[path],)
            if path in self.generated
            else (self.root / path, self.root / path.removeprefix("fbcode/"))
        )
        for cand in cands:
            if cand.is_file():
                if cand not in self.files:
                    self.files[cand] = cand.read_text(errors="replace").splitlines()
                lines = self.files[cand]
                text = (
                    lines[int(line) - 1].strip()
                    if 0 < int(line) <= len(lines)
                    else None
                )
                return f"{cand}:{line}", text
        return None, None

    def _ptx_line(self, path, n):
        f = self.fe / path
        if not f.is_file():
            return None, None
        if f not in self.files:
            self.files[f] = f.read_text(errors="replace").splitlines()
            self.locs[f] = _loc_lines(self.files[f])
        lines = self.files[f]
        text = lines[n - 1].strip() if 0 < n <= len(lines) else None
        src = self.locs[f].get(n)
        return f"{f}:{n}", (f"{text}    [.loc {src}]" if src and text else text)


def _loc_lines(lines):
    """{PTX line: `file:line` of the .loc in effect there}, from the `.file` table."""
    files = {}
    for s in lines:
        m = re.match(r'\s*\.file\s+(\d+)\s+"([^"]+)"', s)
        if m:
            files[m[1]] = m[2].rsplit("/", 1)[-1]
    out, cur = {}, None
    for n, s in enumerate(lines, 1):
        m = re.match(r"\s*\.loc\s+(\d+)\s+(\d+)\s+\d+", s)
        if m:
            cur = None if m[2] == "0" else f"{files.get(m[1], m[1])}:{m[2]}"
        elif cur:
            out[n] = cur
    return out


REPORT_HEAD = re.compile(r"== .* / input (\S+)( \(flags .*\))?$")
SPEC_LINE = re.compile(r"(P[012]-\d) .*: (PASS|FAIL|INCONSISTENT)$")
NOTES_LINE = re.compile(r"NOTES (\S+) (P[012]-\d) (\d+)$")
# A refuted spec without a certain counterexample (lean/KV/Check.lean `Report.render`).
UNDECIDED_LINE = re.compile(r"UNDECIDED (\S+) (P[012]-\d)$")
# An input whose evaluation stopped, with the error's kind (lean/KV/Eval.lean `ErrKind`).
EVAL_ERROR_LINE = re.compile(
    r"evaluation error \((kernel error|model limit|unexpected)\): (.*)$"
)
EVAL_KINDS = {
    "kernel error": "kernel",
    "model limit": "limit",
    "unexpected": "unexpected",
}
# What the error means for the input's specs, as Lean appends it (`ErrKind.consequence`);
# the report's section headings say it instead.
EVAL_CONSEQUENCE = re.compile(
    r" \((a certain error of the kernel|a limit of the model|the case or LKV needs a fix)"
    r"[^()]*\)$"
)
MORE = re.compile(r"\.\.\. (\d+) more$")
# The theorem `#lkv_check` proved for a spec (lean/KV/Command.lean): `KV.Holds` (PASS) or its
# negation (FAIL), from the input's one evaluation.
THEOREM_LINE = re.compile(r"^THEOREM (\S+) (P[012]-\d) (PASS|FAIL)$", re.M)
# kir.md change 38: the ticket certificate `#lkv_schedules` proved (`KV.TicketsCertified`, its
# runs) or could not prove (why) for an input of a KIR with representative claims.
SCHEDULES_LINE = re.compile(
    r"^SCHEDULES (\S+) (?:certified \((\d+) runs\)|not certified: (.*))$", re.M
)
# the cursor certificate `#lkv_cursors` proved (`KV.CursorsCertified`, lean/KV/Cursors.lean):
# every order of the fetch-adds of a KIR whose claims the ticket analysis refuses
CURSORS_LINE = re.compile(
    r"^CURSORS (\S+) (?:certified \((\d+) runs, \d+ node evaluations\)|not certified: (.*))$",
    re.M,
)
# A refuted per-spec native_decide theorem (the --legacy-theorems form of emit_lean.py).
REFUTED = re.compile(
    r"error: Tactic `native_decide` evaluated that the proposition\s+"
    r"KV\.Holds KV\.SpecId\.(\w+) kernel input(\d+)_\S*\s+is false"
)


def new_spec(report=None):
    return {
        "report": report,
        "counterexamples": [],
        "more": 0,
        "notes": [],
        "notes_more": 0,
        "note_count": 0,
        "lean_undecided": False,
    }


def add_line(spec, body):
    """One indented line under a spec: a counterexample `loc: context: message`, a note
    `note: loc: context: message`, or a count of the unprinted ones, `[note: ]... N more`."""
    kind, more = "counterexamples", "more"
    if body.startswith("note: "):
        kind, more, body = "notes", "notes_more", body.removeprefix("note: ")
    if m := MORE.match(body):
        spec[more] = int(m.group(1))
    elif not body.startswith("internal error"):
        loc, context, msg = (body.split(": ", 2) + ["", ""])[:3]
        spec[kind].append({"loc": loc, "context": context, "msg": msg})


def parse_report(text, names):
    """Per input, the `#eval KV.runCase` report (lean/KV/Check.lean `Report.render`)."""
    inputs = {
        n: {"name": n, "eval_error": None, "eval_kind": None, "specs": {}}
        for n in names
    }
    cur = spec = None
    for line in text.splitlines():
        if m := REPORT_HEAD.match(line):
            cur, spec = inputs.get(m.group(1)), None
        elif (m := NOTES_LINE.match(line)) and m.group(1) in inputs:
            specs = inputs[m.group(1)]["specs"]
            specs.setdefault(m.group(2), new_spec())["note_count"] = int(m.group(3))
        elif (m := UNDECIDED_LINE.match(line)) and m.group(1) in inputs:
            specs = inputs[m.group(1)]["specs"]
            specs.setdefault(m.group(2), new_spec())["lean_undecided"] = True
        elif cur is None or line.startswith("VERDICT "):
            cur = spec = None
        elif m := EVAL_ERROR_LINE.match(line):
            cur["eval_kind"] = EVAL_KINDS[m.group(1)]
            cur["eval_error"] = EVAL_CONSEQUENCE.sub("", m.group(2))
        elif m := SPEC_LINE.match(line):
            spec = cur["specs"][m.group(1)] = new_spec(m.group(2))
        elif spec is not None and line.startswith("  "):
            add_line(spec, line[2:])
    return inputs


def theorem_verdicts(text, names, labels, status):
    """(input, label) -> PASS | FAIL: the theorem Lean proved for the spec. `#lkv_check` output
    (THEOREM lines): `KV.Holds` or its negation for every spec of every input (`labels`: input
    -> its specs), no Lean error, exit status 0. The --legacy-theorems form (no THEOREM line):
    FAIL iff the spec's native_decide theorem is refuted, no other Lean error, exit status 1
    iff one is."""
    errors = len(re.findall(r"^\S+:\d+:\d+: error", text, re.M))
    proved = THEOREM_LINE.findall(text)
    if proved:
        if errors:
            raise RuntimeError(f"Lean reported {errors} error(s)")
        if status != 0:
            raise RuntimeError(f"Lean exited with status {status}")
        got = {(n, label): v for n, label, v in proved}
        missing = [(n, lb) for n in names for lb in labels[n] if (n, lb) not in got]
        if missing:
            raise RuntimeError(
                f"no theorem for {len(missing)} (input, spec) pair(s), e.g. {missing[0]}"
            )
        return got
    refuted = {(names[int(i)], SPECS[spec]) for spec, i in REFUTED.findall(text)}
    if errors != len(refuted):
        raise RuntimeError(
            f"Lean reported {errors - len(refuted)} error(s) besides refuted theorems"
        )
    if status != (1 if refuted else 0):
        raise RuntimeError(
            f"Lean exited with status {status} and {len(refuted)} refuted theorem(s)"
        )
    return {
        (n, lb): "FAIL" if (n, lb) in refuted else "PASS"
        for n in names
        for lb in labels[n]
    }


def parse_lean(text, k, status):
    """Per input of KIR `k`: every spec's verdict (its theorem: `KV.Holds` proved, PASS, or its
    negation, FAIL; `theorem_verdicts`), its outcome (PASS; FAIL for a FAIL theorem Lean does
    not mark `UNDECIDED`: a certain counterexample or a kernel error; ERROR for an
    INCONSISTENT verdict and, after an unexpected evaluation error, for an `UNDECIDED` one;
    else UNDECIDED: a known limit), the report's counterexamples and notes. Raises
    RuntimeError on any other Lean error, on an exit status that disagrees with the theorems
    (e.g. Lean killed before checking them all), on a missing theorem, on a note count the
    report does not list and on an `UNDECIDED` proved theorem."""
    names = [i["name"] for i in k["case"]["inputs"]]
    inputs = parse_report(text, names)
    labels = {n: kir.labels(k, n) for n in names}
    theorems = theorem_verdicts(text, names, labels, status)
    sched = {
        n: (bool(runs), runs or why) for n, runs, why in SCHEDULES_LINE.findall(text)
    }
    cursors = {
        n: (bool(runs), runs or why) for n, runs, why in CURSORS_LINE.findall(text)
    }
    for n, inp in inputs.items():
        for label in labels[n]:
            s = inp["specs"].setdefault(label, new_spec())
            theorem = theorems[(n, label)]
            # The theorem is the verdict; the #eval report must agree with it.
            s["verdict"] = theorem if s.pop("report") == theorem else "INCONSISTENT"
            undecided = s.pop("lean_undecided")
            if undecided and theorem == "PASS":
                raise RuntimeError(f"input {n} {label}: UNDECIDED, but proved")
            if s["verdict"] in ("PASS", "INCONSISTENT"):
                s["outcome"] = "PASS" if s["verdict"] == "PASS" else "ERROR"
            elif not undecided:
                s["outcome"] = "FAIL"  # a certain counterexample or kernel error
            elif inp["eval_kind"] == "unexpected":
                s["outcome"] = "ERROR"
            else:
                s["outcome"] = "UNDECIDED"  # a model limit, or a known limit of a spec
            if s["note_count"] != len(s["notes"]) + s["notes_more"]:
                raise RuntimeError(
                    f"input {n} {label}: NOTES gives {s['note_count']} notes, the "
                    f"report lists {len(s['notes']) + s['notes_more']}"
                )
            _representative(k, label, s, sched.get(n), cursors.get(n))
            _spins(k, label, s)
    return [inputs[n] for n in names]


def _spins(k, label, s):
    """SPIN_SPECS on a KIR with `spins` (kir.md change 29): a PASS is UNDECIDED, as whether
    each spin ends is not checked; a FAIL stays (a hang in every run where the spins end,
    and one where a spin does not hangs there), noted."""
    spins = k.get("spins") or ()
    if label not in SPIN_SPECS or not spins:
        return
    where = ", ".join(
        f"{x['role']} at {x['loc']} (PTX line {x['line']})" for x in spins
    )
    if s["outcome"] == "PASS":
        s["outcome"] = "UNDECIDED"
        s["counterexamples"].append({"loc": spins[0]["loc"], "context": "spin on shared memory",
                                     "msg": f"not decided: {len(spins)} spin(s) on shared memory "
                                            f"translated as nothing, assumed to end ({where}): "
                                            "whether each ends is not checked"})  # fmt: skip
    elif s["outcome"] == "FAIL":
        s["notes"].append({"loc": spins[0]["loc"], "context": "spin on shared memory",
                           "msg": f"the FAIL assumes that the spin(s) on shared memory end "
                                  f"({where}); one that does not hangs there"})  # fmt: skip
        s["note_count"] += 1


def _representative(k, label, s, cert=None, cursors=None):
    """SCHEDULE_SPECS: a PASS of a schedule-dependent spec on a representative schedule is
    UNDECIDED; a FAIL stays, noted as witnessed by that schedule. `cert`: the input's ticket
    certificate (kir.md change 38), (True, runs) when Lean proved that every schedule decides
    as the representative one (the verdict stands, noted), (False, why) when it could not.
    `cursors`: its cursor certificate (lean/KV/Cursors.lean), likewise: (True, runs) when every
    order of the fetch-adds holds every spec the representative run holds, so its PASSes stand
    (noted); its FAILs stay witnessed by the representative schedule. The ticket certificate
    is read first; either one certifies the input."""
    rep = [
        r for r in k.get("representative") or () if label in SCHEDULE_SPECS.get(r, ())
    ]
    if not rep:
        return
    if cert is not None and cert[0] and rep == ["claims"]:
        s["notes"].append({"loc": "", "context": "all schedules",
                           "msg": f"decided on every claim schedule: the ticket certificate evaluated {cert[1]} run(s), "
                                  "one per possible last claimer of each claimed word, each matching the representative run"})  # fmt: skip
        s["note_count"] += 1
        return
    if (
        cursors is not None
        and cursors[0]
        and rep == ["claims"]
        and s["outcome"] != "FAIL"
    ):
        if s["outcome"] == "PASS":
            s["notes"].append({"loc": "", "context": "all schedules",
                               "msg": f"decided on every claim schedule: the cursor certificate evaluated every order of the "
                                      f"fetch-adds ({cursors[1]} complete run(s)), each holding every spec the representative run holds"})  # fmt: skip
            s["note_count"] += 1
        return
    sched = "; ".join(SCHEDULE_WHY[r] for r in rep)
    if cert is not None and not cert[0]:
        sched += f"; ticket certificate: {cert[1]}"
    if cursors is not None and not cursors[0]:
        sched += f"; cursor certificate: {cursors[1]}"
    if s["outcome"] == "PASS":
        s["outcome"] = "UNDECIDED"
        s["counterexamples"].append({"loc": "", "context": "representative schedule",
                                     "msg": f"not decided: PASS on one feasible schedule only ({sched})"})  # fmt: skip
    elif s["outcome"] == "FAIL":
        s["notes"].append({"loc": "", "context": "representative schedule",
                           "msg": f"the FAIL is witnessed by a feasible schedule ({sched})"})  # fmt: skip
        s["note_count"] += 1


def variant_name(path):
    return path.name.removesuffix(".json").removesuffix(".kir")


# `--lean-files auto` gives a KIR of at least this many bytes one Lean file per case input. A
# Lean process costs about 0.4 s to start (import KV, load libKV), more than all the inputs of
# a small KIR take to check (the fixtures of tests/lean are under 16 KiB); the KIR of a real
# kernel is hundreds of KiB, and its inputs take seconds to hours each.
SPLIT_BYTES = 64 * 1024


def lean_groups(n, mode, size):
    """The case inputs each Lean file checks, of a KIR with `n` inputs and `size` bytes: one
    input per file with `mode` "input", or "auto" and at least SPLIT_BYTES; else (`mode` "kir",
    or "auto" and a smaller KIR) all in one file. A KIR with one input has one file either way."""
    split = mode == "input" or (mode == "auto" and size >= SPLIT_BYTES)
    return [[i] for i in range(n)] if split and n > 1 else [list(range(n))]


def certificate_text(k, text, failure=None):
    """The certificate lines (SCHEDULES_LINE, CURSORS_LINE) of KIR `k`'s certificate file
    output `text`, and for each certificate (`emit_lean.certificate_kinds`) and input with no
    line there, one that says it is not certified because of `failure` (the file timed out or
    failed), so that its verdicts are downgraded as for any certificate that does not hold."""
    lines = [m[0] for m in re.finditer(r"^(?:SCHEDULES|CURSORS) \S+ .*$", text, re.M)]
    got = {tuple(ln.split(" ", 2)[:2]) for ln in lines}
    for kind in emit_lean.certificate_kinds(k):
        for inp in k["case"]["inputs"]:
            if (kind, inp["name"]) not in got:
                lines.append(
                    f"{kind} {inp['name']} not certified: {failure or 'no line in the certificate file'}"
                )
    return "".join(ln + "\n" for ln in lines)


def with_certs(text, certs):
    """A Lean file's output `text` with the certificate lines `certs` (`certificate_text`) after
    it, each on a line of its own even when `text` does not end in a newline."""
    if certs and text and not text.endswith("\n"):
        text += "\n"
    return text + certs


def run_certs(k, src, lean_dir, stem, timeout, threads, slots):
    """Write and check the certificate file of KIR `k` (`<stem>.cert.lean`: the certificate
    commands of all its inputs, `emit_lean.emit` with `certs="only"`; the data files are
    written already) as `run_lean` checks a Lean file, apart from the verdicts: a timeout or a
    failure of this file only leaves the inputs not certified (`certificate_text`). Returns
    the certificate lines, the file, its output and its seconds."""
    lean = lean_dir / f"{stem}.cert.lean"
    lean.write_text(emit_lean.emit(k, src, data=stem, certs="only"))
    res = {"lean": lean}
    with slots:
        start = time.time()
        try:
            r = subprocess.run(
                [SKILL / "scripts/run_lean_check.sh", lean],
                capture_output=True,
                text=True,
                timeout=timeout,
                env=dict(os.environ, LKV_LEAN_THREADS=str(threads)),
            )
        except subprocess.TimeoutExpired:
            res["text"] = certificate_text(
                k, "", f"the certificate file timed out after {timeout} s"
            )
            return res
        res["seconds"] = time.time() - start
    out = lean.with_suffix(".out")
    out.write_text(r.stdout + r.stderr)
    failure = (
        None
        if r.returncode == 0
        else f"the certificate file failed (exit status {r.returncode}; see {out})"
    )
    res.update(out=out, text=certificate_text(k, r.stdout + r.stderr, failure))
    return res


def run_lean(k, src, lean_dir, stem, group, split, timeout, threads, slots, cert=None):
    """Write and check the Lean file of KIR `k`'s inputs `group` (`<stem>.lean`, with `split`
    `<stem>.in<i>.lean`; the data files `<stem>.*.lkvd` are written already), lean with `threads`
    threads once one of `slots` is free. Returns its inputs' results (`parse_lean`, with the
    certificate lines of `cert`, the future of `run_certs`, if any) or the error, its output,
    its seconds, its Lean file and the names of its inputs."""
    lean = lean_dir / (f"{stem}.in{group[0]}.lean" if split else f"{stem}.lean")
    lean.write_text(emit_lean.emit(k, src, data=stem, inputs=group, certs="none"))
    sub = {
        **k,
        "case": {**k["case"], "inputs": [k["case"]["inputs"][i] for i in group]},
    }
    names = [i.get("name") for i in sub["case"]["inputs"]]
    with slots:
        start = time.time()
        try:
            r = subprocess.run(
                [SKILL / "scripts/run_lean_check.sh", lean],
                capture_output=True,
                text=True,
                timeout=timeout,
                env=dict(os.environ, LKV_LEAN_THREADS=str(threads)),
            )
        except subprocess.TimeoutExpired:
            return {
                "error": f"Lean timed out after {timeout} s",
                "lean": lean,
                "names": names,
            }
        seconds = time.time() - start
    out = lean.with_suffix(".out")
    out.write_text(r.stdout + r.stderr)
    res = {"lean": lean, "out": out, "seconds": seconds, "stdout": r.stdout,
           "names": names}  # fmt: skip
    certs = ""
    if cert is not None:
        res["cert"] = cert.result()
        certs = res["cert"]["text"]
    try:
        res["inputs"] = parse_lean(
            with_certs(r.stdout + r.stderr, certs), sub, r.returncode
        )
    except RuntimeError as e:
        res["error"] = f"{e}; see {out}"
    return res


def run_inputs(k, path, lean_dir, lean_files, timeout, threads, slots):
    """Write the data files of KIR `k` (from `path`) and check its inputs in one Lean file or one
    per input (`lean_groups` with mode `lean_files`, `run_lean`), each lean with `threads`
    threads once one of `slots` (a semaphore bounding the run's Lean processes) is free; the
    runs of its Lean files, in case order."""
    stem = variant_name(path)
    # the kernel's and the inputs' data files (lean/KV/Load.lean), which every Lean file reads
    emit_lean.write_data(k, lean_dir, stem)
    groups = lean_groups(len(k["case"]["inputs"]), lean_files, path.stat().st_size)
    # the certificate commands (`run_certs`) run in a Lean file of their own, beside the checks
    certs = bool(emit_lean.certificate_kinds(k))
    slots = slots or threading.Semaphore(len(groups) + certs)
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(groups) + certs) as pool:
        cert = (
            pool.submit(
                run_certs, k, path.name, lean_dir, stem, timeout, threads, slots
            )
            if certs
            else None
        )
        return list(pool.map(lambda g: run_lean(k, path.name, lean_dir, stem, g, len(groups) > 1,
                                                timeout, threads, slots, cert), groups))  # fmt: skip


def resolve_locs(inputs, sources):
    """Each counterexample's and note's source file and line text, from its loc."""
    for inp in inputs:
        for s in inp["specs"].values():
            for f in s["counterexamples"] + s["notes"]:
                f["source"], f["line_text"] = sources.resolve(f["loc"])


def check_kir(
    path, lean_dir, sources, timeout, threads=2, lean_files="auto", slots=None
):
    """Validate, emit and check one KIR file (`run_inputs`). Returns its report entry: the
    inputs' results in case order, the sum of its Lean files' seconds. A Lean error or timeout
    of one of its files is an ERROR of that file's inputs only (`lean_errors`: their names and
    the error); the inputs of its other files keep their verdicts, as each file checks its own
    inputs. A variant none of whose files checks is `lean_error`, as is one with one file."""
    entry = {"variant": variant_name(path), "kir": str(path)}
    k = json.loads(path.read_text())
    entry.update(
        kernel=k.get("kernel"),
        flags=k.get("case", {}).get("inputs", [{}])[0].get("flags", {}),
        p1="tmem" in k or "p1" in k,
        nb="nbar" in k,
        **(
            {"global": True}
            if has_sync(k) and not ("tmem" in k or "p1" in k or "nbar" in k)
            else {}
        ),
        input_names=[i.get("name") for i in k.get("case", {}).get("inputs", [])],
        **(
            {"frontend_notes": k["notes"]} if k.get("notes") else {}
        ),  # kir.md change 27
        # kir.md change 51: P2-3 is decided on the PTX translation only
        **(
            {"determinism": True, "p2_not_checked": ["P2-3"] * (k.get("ir") != "ptx")}
            if k.get("determinism") is True
            else {}
        ),  # fmt: skip
    )
    if entry["p1"]:
        entry["p1_specs"] = kir.labels(k)
    if "nbar" in k and isinstance(k["nbar"], dict):
        entry["nb_sites"] = k["nbar"].get("sites", [])
        if (info := witness_info(k)) is not None:
            entry["witness"] = info
        elif k["nbar"].get("witness_why"):
            entry["nb_witness_why"] = k["nbar"]["witness_why"]
    errors = kir.validate(k)
    if errors:
        return dict(entry, status="invalid_kir", error="; ".join(errors[:10]))
    runs = run_inputs(k, path, lean_dir, lean_files, timeout, threads, slots)
    if ran := [x for x in runs if "out" in x]:
        entry.update(lean=str(ran[0]["lean"]), lean_output=str(ran[0]["out"]),
                     seconds=round(sum(x["seconds"] for x in ran), 1))  # fmt: skip
    if len(runs) > 1:
        entry.update(lean_files=[str(x["lean"]) for x in runs])
    if cert := next((x["cert"] for x in runs if "cert" in x), None):
        entry.update(cert_lean=str(cert["lean"]), cert_seconds=round(cert.get("seconds", 0.0), 1),
                     **({"cert_output": str(cert["out"])} if "out" in cert else {}))  # fmt: skip
    failed = [x for x in runs if "error" in x]
    if len(failed) == len(runs):
        return dict(entry, status="lean_error", error=failed[0]["error"])
    checked = [x for x in runs if "error" not in x]
    if failed:
        entry["lean_errors"] = [
            {"inputs": x["names"], "error": x["error"]} for x in failed
        ]
    inputs = [inp for x in checked for inp in x["inputs"]]
    resolve_locs(inputs, sources)
    if entry[
        "nb"
    ]:  # P0-6 verdicts that rest on the warp-ahead reading (specs.md "P0-6")
        held = re.findall(
            r"(\d+) arrival\(s\) held under the warp-ahead reading",
            "".join(x["stdout"] for x in checked),
        )
        entry["nb_held"] = max((int(x) for x in held), default=0)
    return dict(entry, status="checked", inputs=inputs)


def layer2(kirs, out, sources, jobs, timeout, lean_files="auto"):
    # Each variant gets out/lean/<variant>.lean: two KIR files with one name would overwrite
    # each other's Lean file and verdicts.
    dup = sorted(n for n, c in Counter(map(variant_name, kirs)).items() if c > 1)
    if dup:
        raise RuntimeError(
            f"KIR files with the same name: {', '.join(dup)} (check them in separate runs)"
        )
    lean_dir = out / "lean"
    lean_dir.mkdir(parents=True, exist_ok=True)
    for old in [
        *lean_dir.glob("*.lean"),
        *lean_dir.glob("*.out"),
        *lean_dir.glob("*.lkvd"),
    ]:
        old.unlink()
    build = subprocess.run(
        [SKILL / "scripts/build_lean.sh"], capture_output=True, text=True
    )
    if build.returncode != 0:
        raise RuntimeError(f"scripts/build_lean.sh failed:\n{build.stderr[-2000:]}")
    results = []
    threads = lean_threads(jobs)
    per = {"auto": f"per input of a KIR of at least {SPLIT_BYTES // 1024} KiB, else per KIR",
           "input": "per input", "kir": "per KIR"}[lean_files]  # fmt: skip
    log(f"lean: {jobs} file(s) at a time, {threads} thread(s) each, one file {per}")
    # Lean processes at a time, over the inputs of every KIR
    slots = threading.Semaphore(jobs)
    with concurrent.futures.ThreadPoolExecutor(max_workers=jobs) as pool:
        futures = {
            pool.submit(
                check_kir, p, lean_dir, sources, timeout, threads, lean_files, slots
            ): p
            for p in kirs
        }
        for n, f in enumerate(concurrent.futures.as_completed(futures), 1):
            e = f.result()
            specs = [s for i in e.get("inputs", []) for s in i["specs"].values()]
            count = Counter(s["outcome"] for s in specs)
            notes = sum(s["note_count"] for s in specs)
            state = (
                f"{count['FAIL']} FAIL, {count['ERROR']} ERROR, {count['UNDECIDED']} "
                f"UNDECIDED, {notes} notes"
                if e["status"] == "checked"
                else e["status"]
            )
            if bad := e.get("lean_errors"):
                state += (
                    f"; {sum(len(g['inputs']) for g in bad)} input(s) not checked "
                    f"({bad[0]['error']})"
                )
            log(
                f"lean {n}/{len(kirs)} {e['variant']}: {state} ({e.get('seconds', '-')} s)"
            )
            results.append(e)
    return merge_witness(sorted(results, key=lambda e: e["variant"]))


def merge_witness(results):
    """The P0-6 witness KIRs' verdicts (kir.md change 23; variant `<v>.nbw`, of the P0-6
    KIR `<v>.nb`): a witness KIR is one execution of its P0-6 KIR's model, so its FAIL of an
    input (a certain nb_open that the execution's schedule reaches) replaces the P0-6 KIR's
    UNDECIDED verdict of that input, with a note of what it rests on (witness_note), and
    where the P0-6 KIR proves PASS the two disagree (ERROR, an LKV bug); its other verdicts
    say nothing and are dropped with its entry. The P0-6 KIR's entry keeps the witness KIR
    (`nb_witness`) and its Lean seconds (`nb_witness_seconds`; md_witness). A witness KIR that
    does not check (invalid, a Lean error) leaves the P0-6 KIR's verdicts as they are and says
    why (`nb_witness_why`). A witness KIR without its P0-6 KIR (`lkv.py check` of a lone
    `.nbw.json`) keeps its FAILs (noted) and makes its PASSes UNDECIDED."""
    by = {e["variant"]: e for e in results}
    out = []
    for e in results:
        if not e["variant"].endswith(".nbw"):
            out.append(e)
            continue
        base = by.get(e["variant"].removesuffix(".nbw") + ".nb")
        if base is None:
            out.append(_lone_witness(e))
            continue
        base.update(nb_witness=e["kir"], nb_witness_seconds=e.get("seconds"))
        if e["status"] != "checked":
            base["nb_witness_why"] = (
                f"its witness KIR did not check: {e.get('error', e['status'])}"
            )
            continue
        if e.get("lean_errors"):
            base["nb_witness_why"] = "its witness KIR did not check on " + "; ".join(
                f"{', '.join(g['inputs'])}: {g['error']}" for g in e["lean_errors"]
            )
        if base["status"] == "checked":
            _adopt_witness(base, e)
    return out


def _adopt_witness(base, e):
    """merge_witness for a checked P0-6 KIR entry `base` and its checked witness entry `e`."""
    witnessed = {i["name"]: i for i in e["inputs"]}
    for inp in base["inputs"]:
        w = witnessed.get(inp["name"], {"specs": {}})
        for label in LABELS_NB:
            ws, s = w["specs"].get(label), inp["specs"].get(label)
            if ws is None or s is None or ws["outcome"] != "FAIL":
                continue
            if s["outcome"] == "UNDECIDED":
                inp["specs"][label] = _noted(dict(ws, witness=True), e)
            elif s["outcome"] == "PASS":
                s["outcome"] = "ERROR"
                s["counterexamples"].append(
                    {"loc": "", "context": "P0-6 witness run", "source": None,
                     "line_text": None,
                     "msg": "the witness KIR fails where the P0-6 KIR passes"})  # fmt: skip


def _lone_witness(e):
    """merge_witness for a witness entry without its P0-6 KIR: its FAILs noted, its PASSes
    UNDECIDED (one execution of the model shows no PASS)."""
    for inp in e.get("inputs", []):
        for label in LABELS_NB:
            s = inp["specs"].get(label)
            if s is None:
                continue
            if s["outcome"] == "FAIL":
                _noted(s, e)
            elif s["outcome"] == "PASS":
                s["outcome"] = "UNDECIDED"
                s["counterexamples"].append(
                    {"loc": "", "context": "P0-6 witness run", "source": None,
                     "line_text": None,
                     "msg": "not decided: a witness KIR's PASS holds for one execution of the "
                            "model only"})  # fmt: skip
    return e


def witness_note(info):
    """What a FAIL of a witness KIR with `witness_info` `info` rests on (merge_witness)."""
    rests = ["the published-value reading of the words its takes read (each take reads the "
             "one store its test accepts, and no store or mbarrier order that the P0-6 KIR "
             "does not carry keeps that store from it)"]  # fmt: skip
    start = {t: why for t, why in info.get("start_assumed", {}).items()
             if t in info.get("taken", ())}  # fmt: skip
    if start:
        rests.append("the start value 0 of the words of "
                     + ", ".join(f"{t} ({why})" for t, why in sorted(start.items())))  # fmt: skip
    if info.get("claimed"):
        rests.append(
            f"the representative claim schedule of {', '.join(info['claimed'])}"
        )
    unseen = {
        t: n for t, n in info.get("unseen", {}).items() if t in info.get("taken", ())
    }
    if unseen:
        rests.append(
            "the writes of sync words its frontend does not see (nbar.unseen: "
            + ", ".join(f"{n} of {t}" for t, n in sorted(unseen.items()))
            + ") supplying no value its takes accept"
        )
    return ("witnessed by one schedule of the P0-6 witness run (kir.md change 23); it rests "
            "on " + "; ".join(rests))  # fmt: skip


def _noted(s, e):
    """Spec result `s` of witness entry `e` with witness_note added."""
    s["notes"].append({"loc": "", "context": "P0-6 witness run", "source": None,
                       "line_text": None, "msg": witness_note(e.get("witness") or {})})  # fmt: skip
    s["note_count"] += 1
    return s


# ------------------------------------------------------------------- reports


def parts():
    """Per part of a report (no_verdicts): the key of its checked variants and of its
    frontends' entries of variants without a KIR, the prefix of a failed check's reason, how
    an entry's failure and refusal read, and the specs of its entries (the P0 part's: the
    P0 columns, labels_p0, with P0-7 once a checked KIR has sync tensors; None: the
    entry's)."""
    return (
        ("variants", "frontend_failures", "", "frontend error", "frontend refused",
         labels_p0()),
        ("variants_nb", "nb_not_checked", "P0-6 ", "P0-6 barrier pass error",
         "P0-6 barrier pass refused", LABELS_NB),
        ("variants_p1", "p1_not_checked", "", "P1 translation failed",
         "P1 translation refused", None),
    )  # fmt: skip


def p1_specs(x):
    """The P1 specs a P1 variant (`p1_specs`, its KIR's) or a `p1_not_checked` entry
    (`specs`) concerns: P1-1 if it names none."""
    return x.get("p1_specs") or x.get("specs") or ["P1-1"]


def spec_labels(v):
    """The specs of a variant Lean checked or tried to: a P1 KIR's P1 specs, P0-6 for a
    P0-6 KIR, else the P0 columns (labels_p0)."""
    if v.get("p1"):
        return p1_specs(v)
    return (
        LABELS_NB
        if v.get("nb")
        else [x for x in labels_p0() if x not in v.get("p2_not_checked", ())]
    )


def no_verdicts(report, labels):
    """The variants without verdicts of the specs `labels`, each {variant, kernel, inputs,
    why, outcome, labels}, in the order of parts(): ERROR for a KIR whose check did not
    finish and for a frontend failure (kind "error"; a P1 entry: status "error"), UNDECIDED
    for a construct the frontend refuses by design (kind "gap"; a P1 entry: status
    "refused"); a P1 entry not applicable or not checked has no outcome. `inputs` names the
    inputs that launched the variant, if the frontend says; every spec of each of them has
    the variant's outcome. A checked KIR some of whose Lean files did not finish
    (`lean_errors`, check_kir) gives one ERROR record per such file, of its inputs only
    (`part` true)."""
    out = []
    for key, entries, prefix, failed, refused, part_labels in parts():
        out += [
            {
                "variant": v["variant"],
                "kernel": v.get("kernel"),
                "inputs": v.get("input_names", []),
                "why": f"{prefix}{v['status']}: {v.get('error', '')}",
                "outcome": "ERROR",
                "labels": spec_labels(v),
            }
            for v in report.get(key, [])
            if v["status"] != "checked"
        ]
        out += [
            {
                "variant": v["variant"],
                "kernel": v.get("kernel"),
                "inputs": g["inputs"],
                "why": f"{prefix}lean_error: {g['error']}",
                "outcome": "ERROR",
                "labels": spec_labels(v),
                "part": True,
            }
            for v in report.get(key, [])
            if v["status"] == "checked"
            for g in v.get("lean_errors", [])
        ]
        for x in report.get(entries, []):
            if part_labels is None and x["status"] not in ("refused", "error"):
                continue  # a P1 translation not applicable or not checked
            err = (x.get("kind") if part_labels else x["status"]) == "error"
            out.append(
                {
                    "variant": x["variant"],
                    "kernel": x.get("kernel") or x["variant"].split("__")[0],
                    "inputs": x.get("inputs", []),
                    "why": f"{failed if err else refused}: {x['error']}",
                    "outcome": "ERROR" if err else "UNDECIDED",
                    "labels": part_labels or p1_specs(x),
                }
            )
    legacy = report.get("translation") == "legacy"
    out = [x for u in out for x in _p2_split(u, legacy)]
    return [u for u in out if set(u["labels"]) & set(labels)]


def _p2_split(u, legacy):
    """A no-verdicts entry with its P2 specs per input (kir.md change 51): P2-2 for the inputs
    of a group of CLC schedule inputs only (kir.sched_refs), P2-3 not on a legacy
    translation."""
    if "P2-1" not in u["labels"]:
        return [u]
    labels = [x for x in u["labels"] if not (legacy and x == "P2-3")]
    groups = Counter(n.partition("@clc:")[0] for n in u["inputs"] if "@clc:" in n)
    sched = [
        n
        for n in u["inputs"]
        if groups.get(n.partition("@clc:")[0], 0) > 1 and "@clc:" in n
    ]
    other = [n for n in u["inputs"] if n not in sched]
    return ([{**u, "inputs": sched, "labels": labels}] * bool(sched)
            + [{**u, "inputs": other, "labels": [x for x in labels if x != "P2-2"]}]
            * bool(other or not sched))  # fmt: skip


def totals(variants, labels=None, no_verdicts=()):
    """Per spec, over (variant, input) runs: the outcomes (every spec of each input of a
    variant in `no_verdicts` has the variant's outcome), the INCONSISTENT verdicts among the
    ERROR ones, and the runs with notes."""
    labels = labels or labels_p0()
    t = {
        label: {**dict.fromkeys(OUTCOMES, 0), "INCONSISTENT": 0, "with_notes": 0}
        for label in labels
    }
    for v in variants:
        for inp in v.get("inputs", []):
            for label, s in inp["specs"].items():
                t[label][s["outcome"]] += 1
                t[label]["INCONSISTENT"] += s["verdict"] == "INCONSISTENT"
                t[label]["with_notes"] += s["note_count"] > 0
    for u in no_verdicts:
        for label in u["labels"]:
            if label in t:
                t[label][u["outcome"]] += len(u["inputs"])
    return t


def tally(variants):
    """Over the checked variants' runs: certain violations per spec (counterexamples), runs
    whose evaluation stopped, per error kind, INCONSISTENT verdicts, and the specs refuted
    without a certain counterexample per spec (UNDECIDED, no evaluation error)."""
    fails, evals, refuted = Counter(), Counter(), Counter()
    inconsistent = 0
    for v in variants:
        for inp in v.get("inputs", []):
            if inp["eval_error"]:
                evals[inp["eval_kind"]] += 1
                # a model limit after a role's certain out-of-bounds access keeps that
                # access as P0-1's certain violation (Lean `EvalError.certainStop`)
                if inp["eval_kind"] == "limit":
                    for label, s in inp["specs"].items():
                        if s["outcome"] == "FAIL":
                            fails[label] += 1
                continue
            for label, s in inp["specs"].items():
                if s["verdict"] == "INCONSISTENT":
                    inconsistent += 1
                elif s["outcome"] == "FAIL":
                    fails[label] += 1
                elif s["outcome"] == "UNDECIDED":
                    refuted[label] += 1
    return fails, evals, inconsistent, refuted


def per_spec(counts):
    return ", ".join(f"{label}: {n}" for label, n in sorted(counts.items()))


def names(us):
    return ", ".join(code(u["variant"]) for u in us)


def failed_names(us):
    """The variants of the ERROR records `us` (no_verdicts), each once; one that failed on
    some of its inputs only (records with `part`) with those inputs."""
    by = defaultdict(list)
    for u in us:
        by[u["variant"]].append(u)
    out = []
    for v, rs in by.items():
        part = (
            [i for r in rs for i in r["inputs"]]
            if all(r.get("part") for r in rs)
            else []
        )
        out.append(
            code(v) + (f" (inputs {', '.join(map(code, part))})" if part else "")
        )
    return len(by), ", ".join(out)


def reasons(prefix, variants, no_verdicts, counts):
    """{outcome: report lines} of one part of a run (P0, or with `prefix` P0-6 or one P1
    spec): its failures (ERROR) always, its certain violations and known limits only if
    `counts`."""
    fails, evals, inconsistent, refuted = tally(variants)
    errs, gaps = (
        [u for u in no_verdicts if u["outcome"] == o] for o in ("ERROR", "UNDECIDED")
    )
    n_failed, failed = failed_names(errs)
    lines = {
        "FAIL": [
            (fails, f"{sum(fails.values())} certain violation(s) ({per_spec(fails)})"),
            (
                evals["kernel"],
                f"{evals['kernel']} (variant, input) run(s) stopped at a certain error "
                "of the kernel",
            ),
        ],
        "ERROR": [
            (
                errs,
                f"{n_failed} variant(s) that failed to translate or check: {failed}",
            ),
            (
                evals["unexpected"],
                f"{evals['unexpected']} (variant, input) run(s) whose evaluation stopped "
                "unexpectedly (the case or LKV needs a fix)",
            ),
            (inconsistent, f"{inconsistent} INCONSISTENT verdict(s) (a Layer 2 bug)"),
        ],
        "UNDECIDED": [
            (
                gaps,
                f"{len(gaps)} variant(s) the frontend refuses by design: {names(gaps)}",
            ),
            (
                evals["limit"],
                f"{evals['limit']} (variant, input) run(s) whose evaluation stopped at a "
                "limit of the model",
            ),
            (
                refuted,
                f"{sum(refuted.values())} spec(s) refuted without a certain "
                f"counterexample ({per_spec(refuted)})",
            ),
        ],
    }
    return {
        o: [prefix + text for cond, text in ls if cond and (counts or o == "ERROR")]
        for o, ls in lines.items()
    }


def run_reason(report):
    """(outcome, report line) for a run whose pipeline failed or in which no variant
    reached the Lean checks, unless its variants' own reasons say it all; else None."""
    if report.get("error"):
        return "ERROR", f"pipeline error: {report['error'].splitlines()[0]}"
    kirs = [v for key in ("variants", "variants_nb", "variants_p1")
            for v in report.get(key, [])]  # fmt: skip
    if any(v["status"] == "checked" for v in kirs):
        return None  # the variants' own reasons say why the others have no verdicts
    missing = no_verdicts(report, LABELS)
    if not missing and not kirs:
        return "ERROR", (
            "no variant reached the Lean checks: the frontend made no KIR (see the "
            "inputs the host rejected)"
        )
    if missing and all(u["outcome"] == "UNDECIDED" for u in missing):
        return "UNDECIDED", (
            "no variant reached the Lean checks: the frontend refuses every variant by "
            "design"
        )
    return None


def result(report):
    """The run's outcome (module doc), its exit status and why, as report lines: "fail"
    (certain violations), "error" (failures to fix) and "undecided" (known limits, not
    errors). The P1 specs' FAIL and UNDECIDED count only with --p1-strict
    (report["p1_strict"]); their errors always do: they are failures of LKV."""
    lines = {"FAIL": [], "ERROR": [], "UNDECIDED": []}
    strict = bool(report.get("p1_strict"))
    parts = [
        ("", report["variants"], LABELS, True),
        ("P0-6: ", report.get("variants_nb", []), LABELS_NB, True),
    ] + [(f"{lb}: ", p1_variants(report, lb), [lb], strict) for lb in LABELS_P1]
    for prefix, variants, labels, counts in parts:
        nv = no_verdicts(report, labels)
        for o, ls in reasons(prefix, variants, nv, counts).items():
            lines[o] += ls
    if extra := run_reason(report):
        lines[extra[0]].append(extra[1])
    outcome = next((o for o in ("FAIL", "ERROR", "UNDECIDED") if lines[o]), "PASS")
    return {
        "outcome": outcome,
        "exit_status": EXIT_STATUS[outcome],
        "fail": lines["FAIL"],
        "error": lines["ERROR"],
        "undecided": lines["UNDECIDED"],
    }


def p1_variants(report, label):
    """The P1 variants that decide P1 spec `label`, their inputs' verdicts of it only."""
    return [
        {**v, "inputs": [{**i, "specs": {k: s for k, s in i["specs"].items() if k == label}}
                         for i in v.get("inputs", [])]}
        for v in report.get("variants_p1", [])
        if label in p1_specs(v)
    ]  # fmt: skip


def exit_status(report):
    return result(report)["exit_status"]


def code(s):
    return "`" + s.replace("`", "'") + "`"


def runs_of(variants):
    """(variant, input) pairs of the checked variants."""
    return [(v, i) for v in variants for i in v.get("inputs", [])]


def has_runs(totals):
    """Whether totals (`totals`) count any (variant, input) run."""
    return any(x[o] for x in totals.values() for o in OUTCOMES)


def md_result(report):
    r = report["result"]
    out = [f"## Result: {r['outcome']} (exit status {r['exit_status']})", ""]
    p1_only = not has_runs(report.get("totals", {})) and has_runs(
        report.get("totals_p1", {})
    )
    out.append(
        {
            "PASS": "No P0 or P0-6 KIR was checked; the P1 checks below have no ERROR (their "
            "FAIL and UNDECIDED count toward the outcome only with --p1-strict)."
            if p1_only
            else "Every spec is proved on every input of every compiled variant.",
            "FAIL": "Certain violations in the extracted model: confirm them in the source.",
            "ERROR": "No certain violation, but something failed: fix the case, LKV or the "
            "environment.",
            "UNDECIDED": "No certain violation and no failure; not decided where LKV has "
            "known limits (not an error):",
        }[r["outcome"]]
    )
    out += [f"- FAIL: {x}" for x in r["fail"]]
    out += [f"- ERROR: {x}" for x in r["error"]]
    out += [f"- not decided (known limit): {x}" for x in r["undecided"]]
    return out


def md_summary(report):
    t = report["totals"]
    if not has_runs(t):
        if has_runs(report.get("totals_p1", {})):
            return ["## Summary", "", "No P0 or P0-6 KIR reached the Lean checks; the P1 "
                    "sections below have the P1 verdicts."]  # fmt: skip
        return ["## Summary", "", "No variant reached the Lean checks (see below)."]
    out = [
        "## Summary over (variant, input) runs",
        "",
        "| spec | PASS | FAIL | ERROR | UNDECIDED | runs with notes |",
        "|---|---|---|---|---|---|",
    ]
    for label, x in t.items():
        bad = f" ({x['INCONSISTENT']} inconsistent)" if x["INCONSISTENT"] else ""
        out.append(
            f"| {label} {TITLES[label]} | {x['PASS']} | {x['FAIL']} | {x['ERROR']}{bad} "
            f"| {x['UNDECIDED']} | {x['with_notes']} |"
        )
    if nc := p2_not_checked(report):
        out += ["", f"P2-3 not checked on {nc} variant(s) of a legacy translation, which records "
                    "no nondet facts (references/specs.md \"P2-3\"; `-` in the tables)."]  # fmt: skip
    return out


def p2_not_checked(report):
    """The checked P0 variants of a case with determinism whose KIR does not decide P2-3."""
    return sum("P2-3" in v.get("p2_not_checked", ()) for v in report["variants"])


def md_per_input(variants, no_verdicts=(), labels=None, intro=True):
    """The verdicts per (kernel, input) and spec of `labels`: the table, after its heading
    and legend if `intro`; nothing if no variant ran an input."""
    labels = labels or labels_p0()
    cells = defaultdict(lambda: defaultdict(list))  # (kernel, input) -> spec -> [s]
    for v, inp in runs_of(variants):
        for label, s in inp["specs"].items():
            cells[(v["kernel"], inp["name"])][label].append(
                (s["outcome"], s["note_count"] > 0)
            )
    for u in no_verdicts:
        for name in u["inputs"]:
            for label in u["labels"]:
                cells[(u["kernel"], name)][label].append((u["outcome"], False))
    if not cells:
        return []
    out = [
        "## Verdicts per input",
        "",
        "Over the n compiled variants of the kernel that ran the input: **FAIL** (k/n) if k",
        "of them have a certain violation, **ERROR** (e/n) if e of them failed to decide it,",
        "UNDECIDED (u/n) if u of them hit a known limit (a variant without verdicts counts",
        "for every spec), else PASS; notes (j/n): j of them have notes for the spec.",
        "",
    ] if intro else []  # fmt: skip
    out += [
        "| kernel | input | " + " | ".join(labels) + " |",
        "|---|---|" + "---|" * len(labels),
    ]
    for (kernel, name), specs in cells.items():
        row = []
        for label in labels:
            n = len(specs[label])
            count = Counter(o for o, _ in specs[label])
            noted = sum(x for _, x in specs[label])
            if not n:
                row.append("-")
                continue
            parts = [f"**FAIL** ({count['FAIL']}/{n})"] if count["FAIL"] else []
            parts += [f"**ERROR** ({count['ERROR']}/{n})"] if count["ERROR"] else []
            parts += (
                [f"UNDECIDED ({count['UNDECIDED']}/{n})"] if count["UNDECIDED"] else []
            )
            cell = ", ".join(parts) or "PASS"
            row.append(cell + (f"; notes ({noted}/{n})" if noted else ""))
        out.append(f"| {kernel} | {code(name)} | " + " | ".join(row) + " |")
    return out


def md_findings(variants, kind, title, intro, labels=None, keep=None, level="###"):
    """Findings of `kind` ("counterexamples" or "notes") of the specs `keep(input, spec)`
    selects, grouped by spec and source line (IR loc; findings without one, such as
    coverage holes, by their context): per group the resolved source line, one example
    and the runs it occurs in."""
    groups = defaultdict(lambda: {"runs": [], "example": None})  # (spec, where)
    for v, inp in runs_of(variants):
        for label, s in inp["specs"].items():
            if keep and not keep(inp, s):
                continue
            for f in s[kind]:
                where = (
                    code(f["loc"])
                    if f["loc"] != "?"
                    else f"(no IR location) {f['context']}"
                )
                g = groups[(label, where)]
                run = f"{inp['name']} [{v['variant']}]"
                if run not in g["runs"]:
                    g["runs"].append(run)
                g["example"] = g["example"] or f
    if not groups:
        return []
    out = [title, "", *intro, ""]
    labels = labels or labels_p0()
    for label in labels:
        mine = [(where, g) for (lb, where), g in groups.items() if lb == label]
        if mine and len(labels) > 1:
            out += [f"{level} {label} {TITLES[label]}", ""]
        for where, g in sorted(mine, key=lambda x: -len(x[1]["runs"])):
            f = g["example"]
            src = f" ({code(f['source'])})" if f["source"] else ""
            out.append(f"- {where}{src}: {len(g['runs'])} run(s)")
            if f["line_text"]:
                out.append(f"  - source: {code(f['line_text'])}")
            out.append(f"  - e.g. {f['context']}: {f['msg']}")
            more = f" and {len(g['runs']) - 6} more" if len(g["runs"]) > 6 else ""
            out.append(f"  - runs: {', '.join(map(code, g['runs'][:6]))}{more}")
        if mine:
            out.append("")
    return out


def failing(inp, s):
    """A certain violation: a FAIL with no evaluation error, or with a model limit after a
    role's certain out-of-bounds access (P0-1, Lean `EvalError.certainStop`)."""
    return s["outcome"] == "FAIL" and inp["eval_kind"] in (None, "limit")


def refuted_open(inp, s):
    """UNDECIDED: refuted without a certain counterexample, by no evaluation error."""
    return s["outcome"] == "UNDECIDED" and not inp["eval_error"]


def eval_errors(variants, kind):
    """`- kernel input (n variant(s)): error` lines of the runs whose evaluation stopped
    with an error of `kind`."""
    errors = defaultdict(list)  # (kernel, input, error) -> variants
    for v, inp in runs_of(variants):
        if inp["eval_error"] and inp["eval_kind"] == kind:
            errors[(v["kernel"], inp["name"], inp["eval_error"])].append(v["variant"])
    return [
        f"- {kernel} {code(name)} ({len(vs)} variant(s)): {e}"
        for (kernel, name, e), vs in errors.items()
    ]


def md_fail(variants, labels=None, title="## FAIL", sub="###"):
    """Certain violations: counterexamples by spec and source line, and the runs whose
    evaluation stopped at a certain error of the kernel."""
    out = md_findings(
        variants,
        "counterexamples",
        f"{sub} Counterexamples by spec and source line",
        [
            "Certain violations in the extracted model (references/specs.md): confirm each in",
            "the source. A `not decided on this input` line is not a violation: it says which",
            "part of that spec is not decided, and why.",
        ],
        labels,
        keep=failing,
        level=sub + "#",
    )
    kernel = eval_errors(variants, "kernel")
    if kernel:
        out += [
            f"{sub} Evaluation stopped at a certain error of the kernel",
            "",
            "Every spec of the input FAILs: the kernel or its host certainly fails on it.",
            "",
            *kernel,
            "",
        ]
    return [title, ""] + out if out else []


def md_errors(variants, no_verdicts, labels=None, title="## ERROR", sub="###"):
    """Failures of LKV, the case or the environment: variants without verdicts by a
    failure, unexpected evaluation errors, INCONSISTENT verdicts."""
    out = []
    errs = [u for u in no_verdicts if u["outcome"] == "ERROR"]
    if errs:
        out += [f"{sub} Variants that failed to translate or check", ""]
        for u in errs:
            ins = (
                f" (inputs {', '.join(map(code, u['inputs']))})" if u["inputs"] else ""
            )
            out.append(f"- {code(u['variant'])}{ins}: {u['why']}")
        out.append("")
    unexpected = eval_errors(variants, "unexpected")
    if unexpected:
        out += [
            f"{sub} Evaluation errors",
            "",
            "The evaluation stopped at something the case or LKV must fix; no spec of the",
            "input is decided.",
            "",
            *unexpected,
            "",
        ]
    inconsistent = [
        f"- {v['kernel']} {code(inp['name'])} {label} ({code(v['variant'])})"
        for v, inp in runs_of(variants)
        for label, s in inp["specs"].items()
        if s["verdict"] == "INCONSISTENT"
    ]
    if inconsistent:
        out += [
            f"{sub} INCONSISTENT verdicts",
            "",
            "The counterexample finder and the decision procedure disagree: a Layer 2 bug.",
            "",
            *inconsistent,
            "",
        ]
    if not out:
        return []
    intro = "Failures to fix in the case, LKV or the environment; none of it is a pass."
    return [title, "", intro, ""] + out


def md_gaps(variants, no_verdicts, labels=None, title="## UNDECIDED", sub="###"):
    """Known limits of LKV (not errors): variants the frontend refuses by design, model
    limits of the evaluation, specs refuted without a certain counterexample."""
    out = []
    gaps = [u for u in no_verdicts if u["outcome"] == "UNDECIDED"]
    if gaps:
        out += [f"{sub} Variants the frontend refuses by design", ""]
        for u in gaps:
            ins = (
                f" (inputs {', '.join(map(code, u['inputs']))})" if u["inputs"] else ""
            )
            out.append(f"- {code(u['variant'])}{ins}: {u['why']}")
        out.append("")
    limit = eval_errors(variants, "limit")
    if limit:
        out += [
            f"{sub} Evaluation stopped at a limit of the model",
            "",
            "No spec of the input is decided (e.g. a division by zero: the GPU computes an",
            "unspecified value, which the kernel may never use), but P0-1 where a role stopped",
            "at a certain out-of-bounds access before the limit (listed under FAIL).",
            "",
            *limit,
            "",
        ]
    out += md_findings(
        variants,
        "counterexamples",
        f"{sub} Specs refuted without a certain counterexample, by source line",
        [
            "A `not decided on this input` line says why each is not decided; nothing listed",
            "here is a certain violation (references/specs.md).",
        ],
        labels,
        keep=refuted_open,
        level=sub + "#",
    )
    if not out:
        return []
    intro = "Not decided where LKV has a known limit: not errors, and not a pass."
    return [title, "", intro, ""] + out


def md_notes(report):
    return md_findings(
        report["variants"],
        "notes",
        "## Notes by spec and source line",
        [
            "Not violations: findings that can be harmless depending on data values or on",
            "how the kernel uses the result. They never change a verdict.",
        ],
    )


def md_frontend_notes(report):
    """The KIRs' frontend notes (kir.md change 27), once per finding with the variants
    whose KIRs carry it."""
    seen: dict = {}
    for v in (
        report["variants"]
        + report.get("variants_nb", [])
        + report.get("variants_p1", [])
    ):
        for n in v.get("frontend_notes", []):
            name = re.sub(r"\.(nb|nbw|p1)$", "", v["variant"])
            seen.setdefault((n["loc"], n["msg"]), set()).add(name)
    if not seen:
        return []
    out = [
        "## Frontend notes",
        "",
        "Findings of the translation that are not violations of a spec: they change no",
        "verdict.",
        "",
    ]
    for (loc, msg), names in sorted(seen.items()):
        out.append(f"- {code(loc)}: {msg} ({', '.join(map(code, sorted(names)))})")
    return out


def md_variants(report):
    out = []
    if report["host_rejected"]:
        out += ["## Inputs the host code rejected", ""]
        out += [f"- {code(r['input'])}: {r['error']}" for r in report["host_rejected"]]
        out.append("")
    if report["variants"]:
        out += [
            "## Variants",
            "",
            "| variant | kernel | flags on (others off) | inputs | Lean s |",
            "|---|---|---|---|---|",
        ]
        for v in report["variants"]:
            flags = ", ".join(k for k, b in v.get("flags", {}).items() if b)
            late = sum(len(g["inputs"]) for g in v.get("lean_errors", []))
            out.append(
                f"| {code(v['variant'])} | {v.get('kernel')} | {flags} "
                f"| {len(v.get('inputs', []))}{f' (+{late} not checked)' if late else ''} "
                f"| {v.get('seconds', '-')} |"
            )
        if report.get("not_tensors"):
            out += [
                "",
                "Case `tensors` and `intended_writes` entries that apply to no tensor of a "
                "variant (the parameter is None or a scalar there, so the variant has no "
                "tensor of that name):",
                "",
            ]
            out += [
                f"- {code(v)}: "
                + ", ".join(f"{code(n)} ({w})" for n, w in sorted(names.items()))
                for v, names in sorted(report["not_tensors"].items())
            ]
    return out


def compile_settings(dump):
    """report.json's `compile` (the TLX/Triton dump's per-specialization compile records:
    the host's compiler settings at the launch, generated sources, unmodeled settings,
    dump.json `specs[key].compile`), `generated_sources`, `host_queries` (the occupancy
    queries host code made, answered for the modeled GPU) and `launched_by_host` (the
    specializations host code launched itself, not through JITFunction.run), where there
    are some."""
    out = {}
    records = {
        k: s["compile"] for k, s in dump.get("specs", {}).items() if s.get("compile")
    }
    if records:
        out["compile"] = records
    if dump.get("generated_sources"):
        out["generated_sources"] = dump["generated_sources"]
    queries = [
        {"input": i["name"], **q}
        for i in dump.get("inputs", [])
        for q in i.get("host_queries", [])
    ]
    if queries:
        out["host_queries"] = queries
    via = {}
    for i in dump.get("inputs", []):
        for la in i.get("launches", []):
            if la.get("via"):
                via.setdefault(la["spec"], set()).add(la["via"])
    if via:
        out["launched_by_host"] = {k: sorted(v) for k, v in sorted(via.items())}
    return out


def md_compile(report):
    """The report.md lines of compile_settings: what each specialization was compiled
    under, besides the frontend's own settings, and the generated sources."""
    out = []
    for key, rec in sorted(report.get("compile", {}).items()):
        parts = [f"{k}={json.dumps(v)}" for k, v in rec.get("knobs", {}).items()]
        parts += [f"{k}={v}" for k, v in rec.get("env", {}).items()]
        hook = rec.get("stages_hook")
        if hook:
            fn = hook["hook"]
            name = (
                f"{fn['function']} ({fn['source']})"
                if isinstance(fn, dict) and "function" in fn
                else str(fn)
            )
            what = ", ".join(
                f"{k} {hook[k]}"
                for k in ("replaced", "added", "removed")
                if hook.get(k)
            )
            parts.append(f"compile-stage hook {name}: {what or 'no stage changed'}")
        kinds = {n: g.get("kind", "generated")
                 for n, g in report.get("generated_sources", {}).items()}  # fmt: skip
        parts += [
            f"{kinds.get(n, 'generated')} source {n}" for n in rec.get("sources", [])
        ]
        line = f"- `{key}` compiled at its launch under: " + (
            "; ".join(map(code, parts)) or "-"
        )
        if rec.get("unmodeled"):
            line += "; NOT reproduced (every variant refused): " + "; ".join(
                rec["unmodeled"]
            )
        same = (rec.get("same_as_default") or {}).get("env")
        if same:
            line += (
                "; set to values that compile it as the defaults do (no setting): "
                + ", ".join(code(f"{k}={v}") for k, v in same.items())
            )
        out.append(line)
    for q in report.get("host_queries", []):
        m = q["model"]
        cluster = f", cluster {q['cluster']}" if q.get("cluster") else ""
        out.append(
            f"- input {code(q['input'])}: {code(q['call'])} of {code(q['kernel'])} at "
            f"{q['loc']} (block {q['block']}{cluster}, {q['dynamic_smem']} bytes of dynamic "
            f"shared memory) answered {q['answer']} for the modeled GPU ({m['num_sms']} SMs "
            f"of {m['target']}, {m['ctas_per_sm']} CTAs per SM, limited by "
            f"{m['limited_by']}; {m['registers']} registers per thread)"
        )
    for key, vias in report.get("launched_by_host", {}).items():
        out.append(
            f"- `{key}` launched by host code itself ({', '.join(vias)}): recorded as the same "
            "launch through JITFunction.run, its parameters checked against Triton's launcher"
        )
    for name, g in sorted(report.get("generated_sources", {}).items()):
        o = g.get("origin") or {}
        if g.get("kind") == "library":  # compiles.py "Library kernels"
            out.append(
                f"- library source {code(name)} ({g['lines']} lines, copy "
                f"`frontend/{g['path']}`): a file of the Triton package (module "
                f"{code(str(o.get('module')))}), function{'s' if len(g['functions']) > 1 else ''} "
                + ", ".join(code(f["function"]) for f in g["functions"])
            )
            continue
        where = f"{o.get('file')}:{o['line']}" if o.get("line") else o.get("file")
        out.append(
            f"- generated source {code(name)} ({g['lines']} lines, copy "
            f"`frontend/{g['path']}`): made in module {code(str(o.get('module')))} "
            f"({where}), function{'s' if len(g['functions']) > 1 else ''} "
            + ", ".join(code(f["function"]) for f in g["functions"])
        )
    return out


def md_env(report):
    """The environment the frontend ran with (dump.json "env",
    frontend/ttgir/host_env.py), and the variants whose source lines are best effort
    (`loc_quality`, LOC_QUALITY)."""
    env = report.get("env")
    if not env:
        return []

    def pairs(d):
        return ", ".join(code(f"{k}={v}") for k, v in d.items()) or "none"

    out = [
        "## Environment of the frontend run",
        "",
        f"- case `env`: {pairs(env['case'])}",
        f"- shell values ignored (unset before the compiler and kernel imports): {pairs(env['unset'])}",
        f"- read by the exported sources (unset unless effective): {', '.join(map(code, env['read_by_sources'])) or 'none'}",
        f"- read through computed keys or aliases, unset in the environment (decided at run time): {', '.join(map(code, env.get('read_at_runtime') or {})) or 'none'}",
        f"- effective (variables the exported sources read, compiler switches): {pairs(env['effective'])}",
    ]
    if "triton_cache_invalidating" in env:
        out.append(
            f"- Triton cache-invalidating variables: {pairs(env['triton_cache_invalidating'])}"
        )
    out += md_compile(report)
    if report.get("loc_quality"):
        out.append(
            "- source locations are best effort in "
            + ", ".join(map(code, sorted(report["loc_quality"])))
            + ": the CuTe DSL 4.4.2 PTX names wrong source files, so its line numbers "
            "are read in the kernel's own source file (a line may belong to another "
            "file)"
        )
    return out


P1_TEXT = {
    "P1-1": (
        "PTX translation; legacy translations: CuTe only",
        [
            "Decided on the P1 KIR (`.p1.json`) of each variant: every pair of TMEM accesses of",
            "different roles that touch a common cell, one of them writing, must be ordered (one",
            "completes before the other is issued) under sound mbarrier and named-barrier",
            'happens-before (references/specs.md, "P1-1"). A FAIL is a pair unordered even under',
            "the most generous lockstep reading of the ledger: confirm it in the source before",
            "calling it a race. An UNDECIDED input has pairs only the lockstep contents order,",
            "or pairs after a wait that never returns in the lockstep model.",
        ],
        [
            "N1 same-role hazards; N2 intra-role cross-warp pairs; N3 a blocked wait makes",
            "happens-before vacuous.",
        ],
    ),
    "P1-2": (
        "PTX translation",
        [
            "Decided on the P1 KIR (`.p1.json`) of each variant: every write of shared memory",
            "that overlaps the source of a bulk async store, and every write of the tensormap a",
            "store reads, must happen before the store is issued or after a cp.async.bulk",
            "wait_group of its issuing thread completed its group, under sound happens-before",
            '(references/specs.md, "P1-2"). A FAIL is a pair unordered even under the most',
            "generous reading; an UNDECIDED input has pairs only the lockstep reading, or a",
            "program order of the issuing thread the KIR does not pin down, orders, pairs with",
            "a load landing not known to complete before the store is issued, or pairs after",
            "a wait that never returns in the lockstep model.",
        ],
        [
            "N1 a bulk store its issuing thread never waits for; N2 a blocked wait makes",
            "happens-before vacuous.",
        ],
    ),
    "P1-3": (
        "PTX translation",
        [
            "Decided on the P1 KIR (`.p1.json`) of each variant: every generic-proxy access",
            "of shared memory (ld/st.shared, ldmatrix, stmatrix, shared atomics) and every",
            "async-proxy access of the same bytes (a TMA, bulk copy or CLC response landing,",
            "a bulk store's source read), one of them a write, must be ordered: the landing",
            "complete before the generic access, or the generic access before the async one",
            "with a fence.proxy.async on a happens-before path between them (references/",
            'specs.md, "P1-3"). A FAIL is a pair with no fence on any path even under the most',
            "generous reading (F1), or a landing and a generic access unordered both ways (F2);",
            "an UNDECIDED input has pairs only the lockstep reading, or a thread identity the",
            "KIR does not pin down, orders, a landing not shown complete, or pairs after a",
            "wait that never returns in the lockstep model.",
        ],
        ["N1 a blocked wait makes happens-before vacuous."],
    ),
}


def md_p1(report):
    """The P1 section: per P1 spec with verdicts or unchecked variants, its verdicts per
    input, FAIL, ERROR and UNDECIDED findings, notes by source line; the P1 variants and
    the variants the P1 specs do not check."""
    variants = report.get("variants_p1", [])
    nc = report.get("p1_not_checked", [])
    if not variants and not nc:
        return []
    out = []
    for label in LABELS_P1:
        vs, nv = p1_variants(report, label), no_verdicts(report, [label])
        if vs or nv or any(label in p1_specs(x) for x in nc):
            out += md_p1_spec(report, label, vs, nv)
    if variants:
        out += [
            "### P1 variants",
            "",
            "| variant | kernel | status | inputs | Lean s |",
            "|---|---|---|---|---|",
        ]
        for v in variants:
            out.append(
                f"| {code(v['variant'])} | {v.get('kernel')} | {v['status']}"
                f"{(': ' + v['error']) if v.get('error') else ''} | {len(v.get('inputs', []))} | {v.get('seconds', '-')} |"
            )
        out.append("")
    others = [x for x in nc if x["status"] not in ("refused", "error")]
    if others:
        labels = sorted({s for x in others for s in p1_specs(x)})
        out += [f"### Variants {' / '.join(labels)} does not check", ""]
        out += [f"- {code(x['variant'])}: {x['status']}: {x['error']}" for x in others]
    return out


def md_p1_spec(report, label, variants, no_verdicts):
    """md_p1's part of one P1 spec."""
    strict = report.get("p1_strict")
    scope, intro, notes = P1_TEXT[label]
    out = [
        f"## {label} {TITLES[label]} (P1; {scope}; "
        + (
            "part of the outcome: --p1-strict)"
            if strict
            else "its FAIL and UNDECIDED are not part of the outcome, its ERRORs are)"
        ),
        "",
        *intro,
        "",
    ]
    labels = [label]
    if variants or no_verdicts:
        t = totals(variants, labels, no_verdicts)[label]
        bad = f" ({t['INCONSISTENT']} inconsistent)" if t["INCONSISTENT"] else ""
        out += [
            f"{label} over (variant, input) runs: {t['PASS']} PASS, {t['FAIL']} FAIL, "
            f"{t['ERROR']} ERROR{bad}, {t['UNDECIDED']} UNDECIDED, {t['with_notes']} with "
            "notes.",
            "",
        ]
        out += md_per_input(variants, no_verdicts, labels, intro=False)
        out.append("")
        out += md_fail(variants, labels, f"### {label} FAIL", "####")
        out += md_errors(variants, no_verdicts, labels, f"### {label} ERROR", "####")
        out += md_gaps(variants, no_verdicts, labels, f"### {label} UNDECIDED", "####")
        out += md_findings(
            variants, "notes", f"### {label} notes by source line", notes, labels
        )
    return out


def md_witness(report):
    """P0-6 witness runs (kir.md change 23, merge_witness): per P0-6 variant with a witness
    KIR, its Lean seconds, the inputs whose P0-6 FAIL it witnesses, or why it decides none."""
    vs = [v for v in report.get("variants_nb", [])
          if v.get("nb_witness") or v.get("nb_witness_why")]  # fmt: skip
    if not vs:
        return []
    out = ["## P0-6 witness runs", "",
           "A witness KIR is one execution of its P0-6 KIR's model in which values that come",
           "through global memory are fixed (references/specs.md \"P0-6\", witness run); only",
           "its FAILs count.", "",
           "| variant | witness KIR | Lean s | FAILs witnessed |", "|---|---|---|---|"]  # fmt: skip
    for v in vs:
        got = [i["name"] for i in v.get("inputs", [])
               if any(s.get("witness") for s in i["specs"].values())]  # fmt: skip
        what = ", ".join(map(code, got)) or v.get("nb_witness_why") or "none"
        name = code(Path(v["nb_witness"]).name) if v.get("nb_witness") else "none"
        out.append(f"| {code(v['variant'])} | {name} "
                   f"| {v.get('nb_witness_seconds', '-')} | {what} |")  # fmt: skip
    return out


def md_nb_sites(report):
    """P0-6: what the barrier pass found at each named barrier site it could not count
    (nb_open), from the P0-6 KIRs ("nbar"), and the variants whose pairing rests on the
    warp-ahead reading."""
    out = []
    held = [v for v in report.get("variants_nb", []) if v.get("nb_held")]
    if held:
        out = ["## P0-6 under the warp-ahead reading", "",
               "The P0-6 verdicts of these variants rest on the warp-ahead reading",
               "(references/specs.md \"P0-6\"): no role runs a whole instance ahead of the others",
               "on a named barrier. The reading holds, or may hold, that many arrivals (most over",
               "the inputs) for the next instance: an arrive after which its role uses the barrier",
               "again while the other roles could complete the instance without it.", ""]  # fmt: skip
        out += [f"- {code(v['variant'])}: {v['nb_held']} arrival(s)" for v in held]
        out.append("")
    sites = []
    for v in report.get("variants_nb", []):
        opens = [x for x in v.get("nb_sites", []) if x["status"] == "open"]
        if not opens:
            continue
        if not sites:
            sites = ["## P0-6 barrier sites not counted", "",
                     "Named barrier instructions the barrier pass (frontend/ptx/nbar.py) could not",
                     "count; each is an `nb_open` event: a reached one is a certain violation",
                     "(certain) or leaves P0-6 undecided.", ""]  # fmt: skip
        sites.append(f"- {code(v['variant'])}:")
        seen = set()
        for x in opens:
            key = (x["role"], x["ptx_line"])
            if key in seen:
                continue
            seen.add(key)
            cert = "certain" if x["certain"] else "not certain"
            sites.append(
                f"  - role {x['role']}, {code(x['loc'])} ({x['kind']}, {cert}): {x['why']}"
            )
    return out + sites


def markdown(report):
    out = [f"# lkv report: {report['case']}", ""]
    for key in ("case_file", "frontend", "translation", "target", "rev", "src", "out"):
        if report.get(key):
            out.append(f"- {key.replace('_', ' ')}: {code(str(report[key]))}")
    if report.get("error"):
        out += ["", f"Pipeline error: {report['error']}"]
    out += [""] + md_result(report) + [""]
    out += [
        "Each verdict is per compiled variant, concrete input and spec, for that input only",
        "(not all shapes). PASS: its theorem `KV.Holds` is proved (one native evaluation per input). FAIL:",
        "a violation certain in the extracted model (a counterexample, or a certain error of",
        "the kernel that stops the evaluation). ERROR: LKV, the case or the environment",
        "failed (a frontend or Lean failure, an INCONSISTENT verdict, an unexpected",
        "evaluation error). UNDECIDED: not decided where LKV has a known limit (a construct",
        "the frontend refuses by design, an out-of-bounds metadata load or an assumption",
        "that does not hold, a division by zero,",
        "a barrier ledger that does not converge, a named barrier P0-6 cannot count or pair",
        "for certain, P1 pairs neither proved ordered nor certainly unordered: each P1 section",
        "says why); not an error. Exit status: 1 FAIL, 2 ERROR, else 0. Notes are findings that",
        "are not violations; they never change a verdict (references/specs.md).",
        "",
    ]
    # The variants with P0 verdicts: the P0 KIRs' and the P0-6 KIRs'.
    p0 = report["variants"] + report.get("variants_nb", [])
    labels = labels_p0(nb=True)
    nv = no_verdicts(report, labels)
    for section in (
        md_env,
        md_summary,
        lambda r: md_per_input(p0, nv, labels),
        lambda r: md_fail(p0, labels),
        lambda r: md_errors(p0, nv, labels),
        lambda r: md_gaps(p0, nv, labels),
        md_notes,
        md_frontend_notes,
        md_variants,
        md_witness,
        md_nb_sites,
        md_p1,
    ):
        lines = section(report)
        out += lines + ([""] if lines and lines[-1] else [])
    return "\n".join(out)


def write_report(report, out):
    GLOBAL_ON[:] = [True] if any(v.get("global") for v in report["variants"]) else []
    det = report.get("determinism") or any(
        v.get("determinism") for v in report["variants"]
    )
    P2_ON[:] = [True] if det else []
    report["variants_p1"] = [v for v in report["variants"] if v.get("p1")]
    report["variants_nb"] = [v for v in report["variants"] if v.get("nb")]
    report["variants"] = [
        v for v in report["variants"] if not v.get("p1") and not v.get("nb")
    ]
    report["p1_not_checked"] = list(P1_NOT_CHECKED)
    report["nb_not_checked"] = list(NB_NOT_CHECKED)
    if LOC_QUALITY:
        report["loc_quality"] = dict(LOC_QUALITY)
    if NOT_TENSORS:
        report["not_tensors"] = dict(NOT_TENSORS)
    report["totals"] = totals(
        report["variants"] + report["variants_nb"],
        labels_p0(nb=True),
        no_verdicts(report, labels_p0(nb=True)),
    )
    report["totals_p1"] = totals(
        report["variants_p1"], LABELS_P1, no_verdicts(report, LABELS_P1)
    )
    report["result"] = result(report)
    (out / "report.json").write_text(json.dumps(report, indent=1))
    (out / "report.md").write_text(markdown(report))
    t = report["totals"]
    log(
        "verdicts: "
        + ", ".join(
            f"{label} {t[label]['PASS']} PASS / {t[label]['FAIL']} FAIL / "
            f"{t[label]['ERROR']} ERROR / {t[label]['UNDECIDED']} UNDECIDED "
            f"({t[label]['with_notes']} with notes)"
            for label in labels_p0(nb=True)
        )
        + (
            f"; P2-3 not checked on {p2_not_checked(report)} legacy variant(s)"
            if p2_not_checked(report)
            else ""
        )  # fmt: skip
    )
    for label in LABELS_P1:
        if not report["variants_p1"] and not report["p1_not_checked"]:
            break
        t = report["totals_p1"][label]
        nc = [x for x in report["p1_not_checked"] if label in p1_specs(x)]
        if not nc and not sum(t[o] for o in OUTCOMES):
            continue
        log(
            f"{label} ({'part of the outcome: --p1-strict' if report.get('p1_strict') else 'only its ERRORs count'}): "
            f"{t['PASS']} PASS / {t['FAIL']} FAIL / {t['ERROR']} ERROR / {t['UNDECIDED']} "
            f"UNDECIDED ({t['with_notes']} with notes), {len(nc)} "
            "variant(s) not checked"
        )
    r = report["result"]
    log(
        f"result: {r['outcome']} (exit status {r['exit_status']})"
        + "".join(f"; FAIL: {x}" for x in r["fail"])
        + "".join(f"; ERROR: {x}" for x in r["error"])
        + "".join(f"; not decided: {x}" for x in r["undecided"])
    )
    log(f"report: {out / 'report.md'} and {out / 'report.json'}")
    return r["exit_status"]


# ---------------------------------------------------------------------- main


def cmd_run(args):
    case_path = Path(args.case).resolve()
    case = json.loads(case_path.read_text())
    target = args.target or case.get("target") or _arch_target(case) or "sm_100"
    if target not in ("sm_100", "sm_103"):
        die(f"lkv: case target {target!r}: expected sm_100 or sm_103")
    translation = translation_of(case, args.frontend)
    if translation not in ("legacy", "ptx"):  # from $LKV_FRONTEND
        die(f"lkv: LKV_FRONTEND={translation!r}: expected legacy or ptx")
    if frontend_of(case) == "rawptx" and translation != "ptx":
        die("lkv: the raw-PTX frontend has the PTX translation only")
    if FBCODE is None:
        die(
            f"lkv: run builds the frontend with buck2, so the skill must be inside an "
            f"fbsource checkout ({SKILL} is not); check runs anywhere"
        )
    out = Path(
        args.out or f"/tmp/lkv_runs/{case_path.parent.name}/{case['name']}"
    ).resolve()
    out.mkdir(parents=True, exist_ok=True)
    root = src_root(case_path, case, args.src)
    os.environ["LKV_FRONTEND"] = translation  # read by both frontends' to_kir
    os.environ["LKV_P1"] = "1" if args.p1 else "0"  # read by the TTGIR to_kir
    report = {
        "case": case["name"],
        "case_file": str(case_path),
        "frontend": frontend_of(case),
        "translation": translation,
        "target": target,
        "rev": source_rev(case, root, args.src),
        "src": str(root),
        "out": str(out),
        "host_rejected": [],
        "frontend_failures": [],
        "variants": [],
        "p1_strict": args.p1_strict,
        "determinism": case.get("determinism") is True,
    }
    try:
        kirs, report["frontend_failures"], report["host_rejected"] = run_frontend(
            case_path, case, root, out, args.inputs, target, args.jobs, args.p1
        )
        if not args.p1:
            kirs = [k for k in kirs if not k.name.endswith(".p1.json")]
            P1_NOT_CHECKED.clear()
        dump = json.loads((out / "frontend" / "dump.json").read_text())
        report["env"] = dump["env"]
        report.update(compile_settings(dump))
        generated = {
            n: out / "frontend" / g["path"]
            for n, g in report.get("generated_sources", {}).items()
        }
        fe = out / "frontend" if frontend_of(case) == "rawptx" else None
        report["variants"] = layer2(
            kirs,
            out,
            Sources(root, generated, fe),
            args.jobs,
            args.timeout,
            args.lean_files,
        )
    except RuntimeError as e:
        log(str(e))
        report["error"] = str(e)
    return write_report(report, out)


def _arch_target(case):
    """The report target of a raw-PTX case: its `arch` (sm_100a -> sm_100, sm_103a ->
    sm_103); None for other cases or another arch."""
    if frontend_of(case) != "rawptx":
        return None
    m = re.fullmatch(r"sm_(10[03])a?", case.get("arch", ""))
    return f"sm_{m[1]}" if m else None


def cmd_check(args):
    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    root = Path(args.src).resolve() if args.src else None
    report = {
        "case": args.name,
        "src": str(root) if root else None,
        "out": str(out),
        "host_rejected": [],
        "frontend_failures": [],
        "variants": [],
        "p1_strict": args.p1_strict,
    }
    try:
        kirs = [Path(p).resolve() for p in args.kir]
        report["variants"] = layer2(
            kirs, out, Sources(root), args.jobs, args.timeout, args.lean_files
        )
    except RuntimeError as e:
        log(str(e))
        report["error"] = str(e)
    return write_report(report, out)


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("run", "check"):
        p = sub.add_parser(name)
        if name == "run":
            p.add_argument("case", help="case file (references/cases.md)")
            p.add_argument("--out", help="output directory")
            p.add_argument(
                "--inputs", help="comma-separated subset of the case's inputs"
            )
            p.add_argument(
                "--target",
                choices=("sm_100", "sm_103"),
                help="GPU the TTGIR and CuTe frontends compile for (default: the "
                "case's `target`, else sm_100)",
            )
            p.add_argument(
                "--frontend",
                choices=("legacy", "ptx"),
                help="Layer-1 translation: legacy (TTGIR / CuTe DSL MLIR) or ptx (the "
                "kernel's PTX); default $LKV_FRONTEND, else ptx",
            )
        else:
            p.add_argument(
                "kir", nargs="+", help="KIR JSON files (distinct file names)"
            )
            p.add_argument("--out", required=True, help="output directory")
            p.add_argument("--name", default="kir", help="report title")
        p.add_argument(
            "--src",
            help="exported source tree (run: default the case's; check: none, so findings "
            "keep their IR locs)",
        )
        p.add_argument(
            "--jobs",
            type=int,
            default=min(8, os.cpu_count() or 1),
            help="Lean files at a time; also each frontend's to_kir processes (its P0, "
            "P0-6 and P1 translations); each Lean file gets LKV_LEAN_THREADS threads, "
            "default max(2, CPUs // jobs)",
        )
        p.add_argument(
            "--timeout", type=int, default=3600, help="seconds per Lean file"
        )
        p.add_argument(
            "--lean-files",
            choices=("auto", "input", "kir"),
            default="auto",
            help="one Lean file per case input of a KIR, run in parallel (input), one per KIR "
            "(kir), or per input for a KIR of at least 64 KiB and per KIR for a smaller one "
            "(auto, the default)",
        )
        p.add_argument(
            "--p1-strict",
            action="store_true",
            help="the P1 specs' FAIL and UNDECIDED also count toward the outcome and exit "
            "status (their ERRORs always do)",
        )
        if name == "run":
            p.add_argument(
                "--p1",
                dest="p1",
                action="store_true",
                default=True,
                help="also check the P1 KIRs (default; P1-1, P1-2 and P1-3, in the "
                "legacy translations P1-1 of CuTe kernels only)",
            )
            p.add_argument(
                "--no-p1",
                dest="p1",
                action="store_false",
                help="skip the P1 checks (and the frontends' P1 pass)",
            )
    p = sub.add_parser("export")
    p.add_argument("rev")
    p.add_argument("out", type=Path)
    p.add_argument("paths", nargs="+", help="fbsource-relative files or directories")
    p.add_argument(
        "--package-root",
        help="export a directory at OUT_DIR/<its path below this fbsource directory> "
        "(e.g. fbcode, for a package that imports itself by its full path)",
    )
    args = ap.parse_args()
    if args.cmd == "export":
        export(args.rev, args.out.resolve(), args.paths, args.package_root)
        return 0
    return cmd_run(args) if args.cmd == "run" else cmd_check(args)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception:  # an error of lkv.py is an ERROR: exit 2, never 1 (a FAIL)
        traceback.print_exc()
        sys.exit(EXIT_STATUS["ERROR"])
