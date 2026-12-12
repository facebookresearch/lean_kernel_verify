# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""End-to-end tests of the CuTe frontend on the tiny kernels of kernels.py.

Each test writes a case file, runs the real host path (dump.run: compile on the CPU,
record the launches, lower to the analyzed stage) and translates it with the legacy
translation (to_kir.run under LKV_FRONTEND=legacy, which validates every KIR with
frontend/kir.py; the CuTe default is the PTX translation, tested in tests/ptx and
tests/e2e). Needs the CuTe DSL (no GPU): buck targets
:test_frontend and :test_frontend_461, one per DSL of the op table (ops.DSL_NATIVE). The TMA,
inline-PTX and strided-metadata tests also check the Lean verdicts of their KIR
(frontend/emit_lean.py, scripts/run_lean_check.sh) when the Lean toolchain is installed.
"""

import ctypes
import importlib.metadata
import importlib.util
import json
import os
import platform
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from ...frontend.cute import dump, ops, to_kir
from ...frontend.ttgir import host_env

HERE = Path(__file__).resolve().parent
SKILL = HERE.parents[1]
DSL = importlib.metadata.version("nvidia-cutlass-dsl")  # this test binary's
# test_issuing_threads_match_the_ptx: the elect.sync count of each kernel's PTX (bulk_g2s:
# with 4.4.2; the kernel elects its init and arrive.expect_tx, 4.6.1 also the copy)
ELECTS = {
    "tma_load": 2,
    "tma_store": 0,
    "tma_reduce": 1,
    "bulk_g2s": 2,
    "umma": 5,
    "umma_bs": 7,
}


def run_case(
    name: str,
    entry: str,
    builder: str,
    inputs: list,
    kernels: dict | None = None,
    env: dict | None = None,
    dsl: str = DSL,
):
    """dump + to_kir for one case; returns (report, {kernel class: KIR}, dump.json)."""
    tmp = Path(tempfile.mkdtemp(prefix=f"lkv_cute_test_{name}_"))
    case = {
        "name": name,
        "source": {"package": "kernels.py", "src": str(HERE)},
        "env": env or {},
        "entry": f"kernels:{entry}",
        "builder": f"{HERE / 'kernels.py'}:{builder}",
        "num_sms": 2,
        "dsl": dsl,
        "kernels": kernels or {},
        "inputs": inputs,
    }
    path = tmp / f"{name}.json"
    path.write_text(json.dumps(case))
    recorded = dump.run(path, tmp / "out")
    with mock.patch.dict(os.environ, {"LKV_FRONTEND": "legacy"}):
        to_kir.run(path, tmp / "out")
    report = json.loads((tmp / "out" / "kir" / "report.json").read_text())
    kirs = {
        e["kernel"]: json.loads(Path(e["kir"]).read_text())
        for e in report
        if "kir" in e
    }
    return report, kirs, recorded


def lean_check(test, kir_path: str) -> tuple:
    """({(input, "P0-n"): "PASS" | "FAIL"}, the checker's output) from the Lean checker;
    skips the test when no Lean toolchain is installed."""
    lean_file = Path(kir_path).with_suffix(".lean")
    subprocess.run(
        [
            "python3",
            "-I",
            str(SKILL / "frontend/emit_lean.py"),
            kir_path,
            "-o",
            str(lean_file),
        ],
        check=True,
    )
    run = subprocess.run(
        [str(SKILL / "scripts/run_lean_check.sh"), str(lean_file)],
        capture_output=True,
        text=True,
    )
    if run.returncode == 127:
        test.skipTest(f"no Lean toolchain: {run.stderr.strip()[:200]}")
    verdicts = {
        (m[0], m[1]): m[2]
        for m in re.findall(r"^VERDICT (\S+) (P0-\d) (PASS|FAIL)$", run.stdout, re.M)
    }
    return verdicts, run.stdout


def lean_verdicts(test, kir_path: str) -> dict:
    return lean_check(test, kir_path)[0]


def events(stmts, out=None):
    """Events in program order, descending into if/for/while bodies."""
    out = [] if out is None else out
    for s in stmts:
        if s["op"] == "event":
            out.append(s)
        for k in ("then", "else", "body"):
            if k in s:
                events(s[k], out)
    return out


def loops(stmts, out=None):
    out = [] if out is None else out
    for s in stmts:
        if s["op"] in ("for", "while"):
            out.append(s)
        for k in ("then", "else", "body"):
            if k in s:
                loops(s[k], out)
    return out


_BLOCK_START = re.compile(r"\s*([$\w]+:|\.(visible|entry|func)\b)")  # label, function
_ELECT = re.compile(r"\s*elect\.sync\s+\S*\|(%\w+),\s*-1;")  # its predicate


def elected(ptx: str, instr: str) -> list:
    """Per `instr` instruction of the PTX (predicated or not): whether only the elected
    lane of a warp reaches it: a full-mask `elect.sync %r|%p, -1` precedes it with no label
    or function start in between, and either the instruction is predicated on %p, or a
    branch between them on the negation of %p skips it (the DSL's `elect.sync; not.pred %q,
    %p; @%q bra`, or `@!%p bra`)."""
    at = re.compile(r"\s*(?:@(!?%\w+)\s+)?" + re.escape(instr))
    lines, out = ptx.splitlines(), []
    for i, line in enumerate(lines):
        m = at.match(line)
        if m:
            j = i - 1
            while j >= 0 and not (
                _BLOCK_START.match(lines[j]) or _ELECT.match(lines[j])
            ):
                j -= 1
            e = _ELECT.match(lines[j]) if j >= 0 else None
            if e is None:
                out.append(False)
                continue
            p, nots, skips = e.group(1), {"!" + e.group(1)}, False
            for x in lines[j + 1 : i]:
                n = re.match(r"\s*not\.pred\s+(%\w+),\s*(%\w+);", x)
                if n and n.group(2) == p:
                    nots.add(n.group(1))
                b = re.match(r"\s*@(!?%\w+)\s+bra\b", x)
                skips = skips or bool(b and b.group(1) in nots)
            out.append(m.group(1) == p or skips)
    return out


def skip_unless_cute_dsl_loads(test: unittest.TestCase) -> None:
    """Skip a case that loads the CuTe DSL where its native MLIR library cannot load:
    the aarch64 build of DSL 4.4.2 links libcuda.so.1, which CPU-only hosts lack."""
    if platform.machine() == "x86_64":
        return
    spec = importlib.util.find_spec("cutlass")
    packages = (spec.submodule_search_locations if spec else None) or []
    try:
        for package in packages:
            for library in Path(package).glob("_mlir/_mlir_libs/_cutlass_ir*.so"):
                ctypes.CDLL(str(library))
    except OSError as error:
        test.skipTest(str(error))


class NbWitnessTest(unittest.TestCase):
    """translate_nb's witness KIR (KIR change 23): its sync tensors are indexed flat."""

    def test_flat_len(self) -> None:
        self.assertEqual(to_kir._flat_len({"t": {"data": [1, 2, 3]}}, "t"), 3)
        flat = {"t": {"shape": [2, 4], "stride": [4, 1]}}
        self.assertEqual(to_kir._flat_len(flat, "t"), 8)
        unit = {
            "t": {"shape": [1, 4], "stride": [99, 1]}
        }  # a unit dim's stride is free
        self.assertEqual(to_kir._flat_len(unit, "t"), 4)
        with self.assertRaisesRegex(
            to_kir.Unsupported, "sync tensor t is not contiguous"
        ):
            to_kir._flat_len({"t": {"shape": [2, 4], "stride": [8, 1]}}, "t")


class ElectedTest(unittest.TestCase):
    def test_only_a_guard_on_the_elect_predicate_counts(self):
        elect = "elect.sync %r1|%p1, -1;\n"
        cp = "cp.async.bulk.tensor.2d [%r3], [%rd1, {%r4, %r5}], [%r2];\n"
        for body, want in (
            ("not.pred %p2, %p1;\n@%p2 bra $L;\n" + cp + "$L:\n", True),  # the DSL's
            ("@!%p1 bra $L;\n" + cp + "$L:\n", True),
            ("@%p1 " + cp, True),
            ("@%p1 mbarrier.arrive.b64 _, [%r2];\n" + cp, False),  # every lane issues
            ("@!%p1 " + cp, False),
            ("@%p3 bra $L;\n" + cp + "$L:\n", False),
            ("not.pred %p2, %p1;\n@%p2 bra $L;\n$M:\n" + cp + "$L:\n", False),
        ):
            with self.subTest(body):
                self.assertEqual(elected(elect + body, "cp.async.bulk.tensor"), [want])
        self.assertEqual(elected(cp, "cp.async.bulk.tensor"), [False])


class CuteFrontendTest(unittest.TestCase):
    def assert_valid(self, report):
        for e in report:  # a variant has a KIR file only if frontend/kir.py accepted it
            self.assertNotIn("error", e, e)
            self.assertIn("kir", e, e)

    def test_a_case_for_another_dsl_is_refused(self):
        with self.assertRaisesRegex(
            SystemExit, f"for CuTe DSL 0.0, this binary has {DSL}"
        ):
            run_case("other_dsl", "run_tma_pipeline", "args_tma_pipeline", [{"name": "rows100", "rows": 100}],
                     dsl="0.0")  # fmt: skip

    def test_tma_producer_consumer(self):
        skip_unless_cute_dsl_loads(self)
        report, kirs, recorded = run_case("tma", "run_tma_pipeline", "args_tma_pipeline", [{"name": "rows100", "rows": 100}],
                                          {"host": {"intended_writes": {"mOut": "all"}}})  # fmt: skip
        self.assert_valid(report)
        # The dump records the DSL it loaded, one the op table was checked against.
        self.assertEqual(recorded["dsl"]["version"], DSL)
        self.assertIn(DSL, ops.DSL_NATIVE)
        self.assertTrue(recorded["dsl"]["native"])
        (k,) = kirs.values()
        self.assertEqual(
            (k["target"], k["compiler"]),
            ("sm_100", {"name": "nvidia-cutlass-dsl", "version": DSL}),
        )
        roles = {r["name"]: r for r in k["roles"]}
        self.assertEqual(sorted(roles), ["warps0_0", "warps1_1"])
        prod = events(roles["warps0_0"]["body"])
        self.assertEqual(
            [e["ev"] for e in prod],
            ["bar_init", "expect_tx", "arrive", "tma_load", "gload"],
        )
        # The TMA load's footprint on the tensor behind the descriptor: the box, masked to
        # the descriptor's extents.
        self.assertEqual(
            (prod[4]["tensor"], prod[4]["offsets"]["shape"], prod[4]["mask"]["t"]),
            ("mA", [64, 64], "bin"),
        )
        self.assertEqual(roles["warps0_0"]["threads_per_issue"], 1)
        self.assertNotIn("n", prod[2])  # one elected lane arrives once
        self.assertEqual(prod[1]["bytes"], {"e": "const", "w": 32, "v": 64 * 64 * 2})
        desc = next(t for t in k["tensors"] if t["name"] == prod[3]["desc"])
        self.assertEqual(
            (desc["kind"], desc["box"], desc["elem_bytes"]), ("desc", [64, 64], 2)
        )
        self.assertEqual(k["barriers"], [{"name": prod[0]["bar"], "count": {"e": "const", "w": 32, "v": 1},
                                          "num": {"e": "const", "w": 32, "v": 1}}])  # fmt: skip
        cons = events(roles["warps1_1"]["body"])
        self.assertEqual([e["ev"] for e in cons], ["wait", "gstore"])
        self.assertEqual(cons[0]["parity"], {"e": "const", "w": 32, "v": 0})
        # The per-row stores run in a loop over the 32 lanes of warp 1, under the row mask.
        thread_loop = [
            s
            for s in loops(roles["warps1_1"]["body"])
            if s["ub"] == {"e": "const", "w": 32, "v": 32}
        ]
        self.assertTrue(thread_loop)
        self.assertEqual(k["case"]["inputs"][0]["params"]["mOut_shape0"], 100)
        verdicts = lean_verdicts(self, report[0]["kir"])
        self.assertEqual(
            verdicts, {("rows100", f"P0-{i}"): "PASS" for i in range(1, 6)}
        )

    def test_unelected_producer_arrives_on_every_lane(self):
        skip_unless_cute_dsl_loads(self)
        report, kirs, _ = run_case("tma_no_elect", "run_tma_pipeline", "args_tma_pipeline",
                                   [{"name": "rows64", "rows": 64, "elect_producer": False}],
                                   {"host": {"intended_writes": {"mOut": "all"}}})  # fmt: skip
        self.assert_valid(report)
        (k,) = kirs.values()
        role = next(r for r in k["roles"] if r["name"] == "warps0_0")
        evs = events(role["body"])
        arrive = next(e for e in evs if e["ev"] == "arrive")
        self.assertEqual(
            arrive.get("n", 1) * role["threads_per_issue"], 32
        )  # 32 arrivals per phase
        # expect_tx runs once per lane: a loop over 32 issuers around one event.
        issuer_loop = next(
            s
            for s in loops(role["body"])
            if events(s["body"]) and events(s["body"])[0]["ev"] == "expect_tx"
        )
        self.assertEqual(issuer_loop["ub"], {"e": "const", "w": 32, "v": 32})
        # The TMA copy is still issued once: its lowering elects one lane per warp.
        self.assertEqual(sum(e["ev"] == "tma_load" for e in evs), 1)
        # Lean: 32 arrivals complete the count-1 barrier 32 times for one wait (P0-2) and
        # the expected bytes are 32 x the bytes the copy lands (P0-4).
        verdicts = lean_verdicts(self, report[0]["kir"])
        want = {f"P0-{i}": "PASS" for i in range(1, 6)} | {
            "P0-2": "FAIL",
            "P0-4": "FAIL",
        }
        self.assertEqual(verdicts, {("rows64", p): v for p, v in want.items()})

    def test_tma_load_through_an_oversized_view_fails_bounds(self):
        # The descriptor claims 64 rows past the 100-row tensor; the second tile's load reads
        # rows 100..127 of it.
        skip_unless_cute_dsl_loads(self)
        report, kirs, _ = run_case("tma_oversized", "run_tma_pipeline", "args_tma_pipeline",
                                   [{"name": "rows100", "rows": 100, "extra_rows": 64}],
                                   {"host": {"intended_writes": {"mOut": "all"}}})  # fmt: skip
        self.assert_valid(report)
        (k,) = kirs.values()
        desc = next(t for t in k["tensors"] if t["kind"] == "desc")
        self.assertEqual(desc["box"], [64, 64])
        verdicts = lean_verdicts(self, report[0]["kir"])
        want = {f"P0-{i}": "PASS" for i in range(1, 6)} | {"P0-1": "FAIL"}
        self.assertEqual(verdicts, {("rows100", p): v for p, v in want.items()})

    def test_tma_load_from_part_of_a_warp_is_refused(self):
        # The lowering's full-mask elect.sync with 16 active lanes.
        skip_unless_cute_dsl_loads(self)
        report, kirs, _ = run_case("tma_half_warp", "run_tma_pipeline", "args_tma_pipeline",
                                   [{"name": "rows64", "rows": 64, "copy_lanes": 16}],
                                   {"host": {"intended_writes": {"mOut": "all"}}})  # fmt: skip
        self.assertEqual(kirs, {})
        self.assertIn(
            "TMA load (lowered to elect.sync) with only part of warp(s) [0] active",
            report[0]["error"],
        )

    def test_bulk_copy_issuing_threads_follow_the_dsl(self):
        # cute.copy with a CopyBulkG2SOp atom: every executing lane issues cp.async.bulk
        # with DSL 4.4.2; 4.6.1 lowers it behind a full-mask elect.sync (PTX checked,
        # ops.BULK_G2S_ELECTS), so a warp issues it once and needs every lane active.
        skip_unless_cute_dsl_loads(self)
        notes = {"host": {"intended_writes": {"mOut": "all"}}}
        elects = DSL in ops.BULK_G2S_ELECTS
        partial = (
            "bulk copy (lowered to elect.sync) with only part of warp(s) [0] active"
        )
        for mode, issuers in (("warp", 1 if elects else 32), ("elect", None if elects else 1),
                              ("half", None if elects else 16)):  # fmt: skip
            with self.subTest(mode=mode):
                report, kirs, _ = run_case(f"bulk_{mode}", "run_bulk_g2s", "args_bulk_g2s",
                                           [{"name": "i", "rows": 64, "mode": mode}], notes)  # fmt: skip
                if issuers is None:
                    self.assertEqual(kirs, {})
                    self.assertIn(partial, report[0]["error"])
                    continue
                self.assert_valid(report)
                (k,) = kirs.values()
                role = next(r for r in k["roles"] if r["name"] == "warps0_0")
                bulk = [
                    s
                    for s in loops(role["body"])
                    if any(e["ev"] == "tma_load" for e in events(s["body"]))
                ]
                # a loop over the issuers, or one event
                got = bulk[0]["ub"]["v"] if bulk else 1
                self.assertEqual(got, issuers)
                verdicts = lean_verdicts(self, report[0]["kir"])
                if verdicts:  # with the Lean toolchain installed
                    self.assertEqual(
                        verdicts[("i", "P0-4")], "PASS" if issuers == 1 else "FAIL"
                    )

    def test_strided_metadata_is_recorded_by_offset(self):
        # `load` indices are element offsets from the data pointer.
        skip_unless_cute_dsl_loads(self)
        for strided, contents in (
            (True, [0, 99, 10, 99, 30, 99, 60]),
            (False, [0, 10, 30, 60]),
        ):
            with self.subTest(strided=strided):
                report, kirs, _ = run_case(f"first_segment_{strided}", "run_first_segment", "args_first_segment",
                                           [{"name": "seg0", "strided": strided}],
                                           {"_first_segment_host": {"intended_writes": {"mY": [[0, 10]]}}})  # fmt: skip
                self.assert_valid(report)
                (k,) = kirs.values()
                self.assertEqual(k["case"]["inputs"][0]["metadata"]["mCu"], contents)
                verdicts = lean_verdicts(self, report[0]["kir"])
                self.assertEqual(
                    verdicts, {("seg0", f"P0-{i}"): "PASS" for i in range(1, 6)}
                )

    def test_host_read_of_a_skipped_write_is_refused(self):
        # The host sizes the fill grid with cnt[0].item(), which the skipped count launch
        # writes; src is only read by it. Also through the shape of repeat_interleave(), and
        # when the count launch passes CuTe runtime tensors (they are the torch tensors they
        # wrap).
        skip_unless_cute_dsl_loads(self)
        notes = {
            "_count_host": {"intended_writes": {"mCnt": "all"}},
            "_fill_host": {"intended_writes": {"mOut": "all"}},
        }
        for how, op, cute_args in (("item", "TensorBase.item", False), ("repeat_interleave", "aten.repeat_interleave.Tensor", False),
                                   ("item", "TensorBase.item", True)):  # fmt: skip
            with self.subTest(how=how, cute_args=cute_args):
                inp = {"name": "n4", "how": how, "cute_args": cute_args}
                report, kirs, recorded = run_case(f"host_reads_cnt_{how}_{cute_args}", "run_host_reads", "args_host_reads",
                                                  [{**inp, "read": "cnt"}], notes)  # fmt: skip
                fill = next(e for e in report if e["kernel"] == "_fill_host")
                self.assertRegex(
                    fill["error"],
                    rf"input n4: before launch 1 the host reads data \({op} at "
                    r"kernels.py:\d+\) that launch 0 \(kernels._count_host\) may write",
                )
                self.assertIn(
                    "_count_host", kirs
                )  # translated: its runtime-tensor arguments are tensors
                self.assertEqual(recorded["inputs"][0]["host_reads"][0]["after"], 1)
                report, kirs, _ = run_case(f"host_reads_src_{how}_{cute_args}", "run_host_reads", "args_host_reads",
                                           [{**inp, "read": "src"}], notes)  # fmt: skip
                self.assert_valid(report)
                self.assertEqual(
                    kirs["_fill_host"]["case"]["inputs"][0]["params"]["num_tiles"], 4
                )

    def test_data_cached_from_an_earlier_input_is_checked(self):
        # The inputs share the process; the second input (its own fill variant: f16) sizes its
        # grid with a count a skipped launch of the first input wrote (refused), or one the
        # host computed (accepted).
        skip_unless_cute_dsl_loads(self)
        notes = {
            "_count_host": {"intended_writes": {"mCnt": "all"}},
            "_fill_host": {"intended_writes": {"mOut": "all"}},
        }
        for cache in ("kernel", "host"):
            with self.subTest(cache=cache):
                report, kirs, _ = run_case(f"cached_{cache}", "run_cached", "args_cached",
                                           [{"name": "first", "dtype": "float32", "cache": cache},
                                            {"name": "second", "dtype": "float16", "cache": cache}], notes)  # fmt: skip
                fills = {
                    e["inputs"][0]: e for e in report if e["kernel"] == "_fill_host"
                }
                if cache == "host":
                    self.assert_valid(report)
                    continue
                self.assertRegex(
                    fills["second"]["error"],
                    r"input second: before launch 2 the host reads data "
                    r"\(TensorBase.item at kernels.py:\d+\) that launch 0 "
                    r"\(kernels._count_host\) may write",
                )

    def test_writes_through_an_address_argument_are_tracked(self):
        # An untranslated kernel (unknown write set) gets the address of the offsets in an
        # int64 pointer table, then they steer the first-segment kernel.
        skip_unless_cute_dsl_loads(self)
        notes = {"_first_segment_host": {"intended_writes": {"mY": [[0, 10]]}}}
        report, _, recorded = run_case(
            "ptr_table_cu",
            "run_ptr_table",
            "args_ptr_table",
            [{"name": "t", "target": "cu"}],
            notes,
        )
        segment = next(e for e in report if e["kernel"] == "_first_segment_host")
        self.assertEqual(
            segment["error"],
            "metadata tensor mCu of input t may hold data that launch 0 "
            "(kernels._ptr_table_host) writes (directly or through host computation), "
            "but the CPU host skipped that launch",
        )
        cu = recorded["inputs"][0]["launches"][1]["args"][1]["storage"][0]
        self.assertEqual(recorded["inputs"][0]["launches"][0]["hinted"], [cu])
        report, kirs, _ = run_case(
            "ptr_table_other",
            "run_ptr_table",
            "args_ptr_table",
            [{"name": "t", "target": "other"}],
            notes,
        )
        self.assertIn("_first_segment_host", kirs)

    def test_metadata_contents_of_a_skipped_write(self):
        # mCu may hold what the untranslated _ptr_table_host writes (the CPU run skipped
        # it): the P0 KIR is refused and the P0-6 KIR reads mCu as data (its named barrier
        # depends on it); with the contents the case gives (metadata_contents) both read
        # those.
        skip_unless_cute_dsl_loads(self)
        notes = {"_segment_barrier_host": {"intended_writes": {"mY": [[0, 10]]}}}

        def segment(inputs):
            report, kirs, _ = run_case(
                "given_cu", "run_ptr_table_bar", "args_ptr_table", inputs, notes
            )
            entry = next(e for e in report if e["kernel"] == "_segment_barrier_host")
            nb = json.loads(Path(entry["nb"]["kir"]).read_text())
            nb_meta = [t["name"] for t in nb["tensors"] if t.get("metadata")]
            return (
                entry,
                kirs.get("_segment_barrier_host"),
                nb_meta,
                nb["case"]["inputs"],
            )

        entry, kir, nb_meta, _ = segment([{"name": "t", "target": "cu"}])
        self.assertIn("metadata tensor mCu of input t may hold data", entry["error"])
        self.assertIsNone(kir)
        self.assertEqual(nb_meta, [])
        given = [
            0,
            10,
            20,
        ]  # not the recorded [0, 10, 30, 60]: the KIRs read the case's
        entry, kir, nb_meta, nb_inputs = segment(
            [{"name": "t", "target": "cu", "metadata_contents": {"mCu": given}}]
        )
        self.assertNotIn("error", entry)
        self.assertEqual(kir["case"]["inputs"][0]["metadata"]["mCu"], given + [0])
        self.assertEqual(nb_meta, ["mCu"])
        self.assertEqual(nb_inputs[0]["metadata"]["mCu"], given + [0])

    def test_failures_outside_the_host_sources_fail_the_dump(self):
        # Only an exception the exported sources raise (or a failed torch check) is the host
        # refusing the input; a direct @cute.jit call (no cute.compile) or a CUDA call on the
        # CPU-only host is a failure of the dump, not a rejected input.
        skip_unless_cute_dsl_loads(self)
        notes = {"_fill_host": {"intended_writes": {"mOut": "all"}}}
        with self.assertRaises(Exception) as direct:  # noqa: B017
            run_case("direct", "run_direct", "args_out", [{"name": "n128"}], notes)
        # host_patches is not imported here: the DSL must be imported after the dump pins the environment.
        self.assertEqual(
            type(direct.exception).__name__, "_Captured"
        )  # raised by the patched compile_and_cache (P5)
        # The CUDA call fails only where no GPU is visible (a GPU host just synchronizes).
        import torch  # noqa: PLC0415 - as kernels.py: after this module's imports

        if not torch.cuda.is_available():  # the real one: dump patches it during a run
            with self.assertRaisesRegex(RuntimeError, "NVIDIA driver|No CUDA GPUs"):
                run_case("sync", "run_sync", "args_out", [{"name": "n128"}], notes)

    def test_launch_argument_over_untracked_memory_fails_the_dump(self):
        # A runtime tensor is tracked as the torch tensor it wraps; one over other memory
        # (numpy) cannot be.
        skip_unless_cute_dsl_loads(self)
        with self.assertRaisesRegex(
            RuntimeError,
            "a launch argument is a CuTe runtime tensor that wraps no torch tensor",
        ):
            run_case(
                "numpy_arg",
                "run_numpy_arg",
                "args_out",
                [{"name": "n128"}],
                {"_fill_host": {"intended_writes": {"mOut": "all"}}},
            )

    def test_elision_flags_reach_the_kir(self):
        # Cases name the variant switches that elide masks; the KIR case carries them, and
        # P0-5 takes the P0-1 and P0-3 checks of the inputs that set one.
        skip_unless_cute_dsl_loads(self)
        for flags, p01, p05 in (([], "FAIL", "PASS"), (["full_tiles"], "PASS", "FAIL")):
            with self.subTest(flags=flags):
                notes = {
                    "_FillTiles": {
                        "intended_writes": {"mOut": "all"},
                        "elision_flags": flags,
                    }
                }
                report, kirs, _ = run_case(f"fill_tiles_{bool(flags)}", "run_fill_tiles", "args_fill_tiles",
                                           [{"name": "partial", "n": 100}], notes)  # fmt: skip
                self.assert_valid(report)
                case = kirs["_FillTiles"]["case"]
                self.assertEqual(
                    (case.get("elision_flags", []), case["inputs"][0]["flags"]),
                    (flags, {"full_tiles": True}),
                )
                verdicts = lean_verdicts(self, report[0]["kir"])
                self.assertEqual(
                    (verdicts[("partial", "P0-1")], verdicts[("partial", "P0-5")]),
                    (p01, p05),
                )
        notes = {
            "_FillTiles": {
                "intended_writes": {"mOut": "all"},
                "elision_flags": ["full_tile"],
            }
        }
        report, _, _ = run_case(
            "fill_tiles_typo",
            "run_fill_tiles",
            "args_fill_tiles",
            [{"name": "partial", "n": 100}],
            notes,
        )
        self.assertIn(
            "_FillTiles: elision_flags ['full_tile'] are not flags of the variant (['full_tiles'])",
            report[0]["error"],
        )

    def test_environment_is_pinned_to_the_case(self):
        # Shell values are ignored and recorded; the case's env applies.
        skip_unless_cute_dsl_loads(self)
        saved = dict(os.environ)
        try:
            for env, tiles in (({}, 2), ({"LKV_CUTE_TEST_TILES": "4"}, 4)):
                with self.subTest(env=env):
                    os.environ.update(
                        {"LKV_CUTE_TEST_TILES": "1", "CUTE_DSL_LKV_TEST": "1"}
                    )  # the shell's
                    report, kirs, recorded = run_case(f"env_{tiles}", "run_env_fill", "args_env_fill", [{"name": "i"}],
                                                      {"_fill_host": {"intended_writes": {"mOut": "all"}}}, env)  # fmt: skip
                    self.assert_valid(report)
                    self.assertEqual(
                        kirs["_fill_host"]["case"]["inputs"][0]["params"]["num_tiles"],
                        tiles,
                    )
                    rec = recorded["env"]
                    self.assertEqual(rec["case"], env)
                    self.assertEqual(rec["unset"].get("CUTE_DSL_LKV_TEST"), "1")
                    self.assertEqual("LKV_CUTE_TEST_TILES" in rec["unset"], not env)
                    self.assertEqual(rec["effective"]["CUTE_DSL_ARCH"], "sm_100a")
        finally:
            os.environ.clear()
            os.environ.update(saved)

    def test_target_selects_the_dsl_architecture(self):
        # `lkv.py run --target sm_103` (or a case's `target`) compiles for sm_103a
        saved = dict(os.environ)
        try:
            for target, arch in (("sm_100", "sm_100a"), ("sm_103", "sm_103a")):
                with self.subTest(target=target):
                    try:
                        rec = dump._pin_env({"dsl": DSL}, [HERE / "kernels.py"], target)
                        self.assertEqual(rec["own"]["CUTE_DSL_ARCH"], arch)
                        self.assertEqual(os.environ["CUTE_DSL_ARCH"], arch)
                    finally:
                        host_env.release()
            with self.assertRaises(SystemExit):
                dump._pin_env({"dsl": DSL}, [HERE / "kernels.py"], "sm_90")
        finally:
            os.environ.clear()
            os.environ.update(saved)

    def test_environment_reads_the_scan_cannot_see_are_decided_at_runtime(self):
        # The case builder reads a variable through an alias of os.environ, which the scan
        # cannot name. Absent from the process environment, it reads as unset: what pinning
        # gives a variable read by name, and so for every reader of the environment (the
        # DSL compiler included), recorded with its reader. Set (by the shell or host code),
        # its value would come from outside the case: EnvError.
        skip_unless_cute_dsl_loads(self)
        kernels = {"_fill_host": {"intended_writes": {"mOut": "all"}}}
        # (a key the scan cannot name: this file is under the case's source root, and a
        # read of the variable by name here would pin it)
        alias = "LKV_CUTE_TEST_" + "ALIAS"
        saved = dict(os.environ)
        try:
            os.environ.pop(alias, None)
            report, _, recorded = run_case("env_alias", "run_env_fill", "args_env_alias",
                                           [{"name": "i"}], kernels)  # fmt: skip
            self.assert_valid(report)
            self.assertRegex(
                recorded["env"]["read_at_runtime"]["LKV_CUTE_TEST_ALIAS"],
                r"kernels.py:\d+$",
            )
            os.environ[alias] = "64"
            with self.assertRaisesRegex(
                host_env.EnvError,
                r"kernels.py:\d+ reads environment variable LKV_CUTE_TEST_ALIAS, which the "
                r"source scan did not find \(a computed key or an alias\) and which is set",
            ):
                run_case("env_alias_set", "run_env_fill", "args_env_alias",
                         [{"name": "i"}], kernels)  # fmt: skip
        finally:
            os.environ.clear()
            os.environ.update(saved)

    def test_metadata_bounded_copies(self):
        skip_unless_cute_dsl_loads(self)
        report, kirs, _ = run_case(
            "segment_copy",
            "run_segment_copy",
            "args_segment_copy",
            [{"name": "mixed", "lens": [200, 0, 37]}],
        )
        self.assert_valid(report)
        (k,) = kirs.values()
        cu = next(t for t in k["tensors"] if t["name"] == "mCu")
        self.assertTrue(cu["metadata"])
        self.assertEqual(k["case"]["inputs"][0]["metadata"]["mCu"], [0, 200, 200, 237])
        self.assertEqual(
            {e["ev"] for e in events(k["roles"][0]["body"])}, {"gload", "gstore"}
        )
        # The trip count ceil_div(n, 128) is read from metadata: a KIR for over a let.
        self.assertTrue(
            any(
                s["op"] == "for" and s["ub"]["e"] == "var"
                for s in loops(k["roles"][0]["body"])
            )
        )

    def test_input_the_host_rejects_is_reported(self):
        skip_unless_cute_dsl_loads(self)
        report, kirs, recorded = run_case("host_rejects", "run_segment_copy_no_empty", "args_segment_copy",
                                          [{"name": "has_empty", "lens": [10, 0]}, {"name": "ok", "lens": [10, 5]}])  # fmt: skip
        self.assertEqual(
            ["host_error" in i for i in recorded["inputs"]], [True, False]
        )  # the next input still runs
        (host,) = [e for e in report if e["kernel"] == "(host)"]
        self.assertEqual(host["inputs"], ["has_empty"])
        self.assertRegex(
            host["error"],
            r"the host rejected input has_empty: ValueError: empty segments are not supported at kernels\.py:\d+",
        )
        (k,) = kirs.values()
        self.assertEqual([i["name"] for i in k["case"]["inputs"]], ["ok"])
        # An input for which the host launches nothing is recorded the same way.
        report, kirs, recorded = run_case("host_skips", "run_segment_copy_skip_empty", "args_segment_copy",
                                          [{"name": "no_rows", "lens": [0, 0]}, {"name": "ok", "lens": [10, 5]}])  # fmt: skip
        self.assertEqual(
            [i.get("host_error") for i in recorded["inputs"]], ["no launch", None]
        )
        (host,) = [e for e in report if e["kernel"] == "(host)"]
        self.assertEqual(
            (host["inputs"], host["error"]),
            (["no_rows"], "the host rejected input no_rows: no launch"),
        )
        (k,) = kirs.values()
        self.assertEqual([i["name"] for i in k["case"]["inputs"]], ["ok"])

    def test_warp_cooperative_search(self):
        skip_unless_cute_dsl_loads(self)
        report, kirs, _ = run_case(
            "warp_search",
            "run_warp_search",
            "args_warp_search",
            [{"name": "jagged", "lens": [40, 0, 70, 5]}],
        )
        self.assert_valid(report)
        (k,) = kirs.values()
        (role,) = k[
            "roles"
        ]  # `tidx < 32 and row < end` is one per-thread mask: no warp split
        self.assertEqual((role["name"], role["warps"]), ("warps0_1", 2))
        # The per-lane cu_seqlens loads feed shuffles and a ballot: they are bound once per
        # lane (a lane table), not copied into every use.
        per_lane = [
            s
            for s in role["body"]
            if s["op"] == "let" and '"tensor": "mCu"' in json.dumps(s["expr"])
        ]
        self.assertGreaterEqual(len(per_lane), 32)
        self.assertEqual({e["ev"] for e in events(role["body"])}, {"gload", "gstore"})
        store_loop = next(
            s
            for s in loops(role["body"])
            if any(e["ev"] == "gstore" for e in events(s["body"]))
        )
        self.assertEqual(store_loop["ub"], {"e": "const", "w": 32, "v": 64})
        self.assertEqual(store_loop["body"][-1]["op"], "if")  # the per-thread row mask
        self.assertEqual(k["case"]["inputs"][0]["params"]["num_tiles"], 6)

    def test_seeded_data_dependency_is_rejected(self):
        skip_unless_cute_dsl_loads(self)
        report, kirs, _ = run_case(
            "data_branch", "run_data_branch", "args_data_branch", [{"name": "one"}]
        )
        self.assertEqual(kirs, {})
        (entry,) = report
        self.assertIn("slice soundness", entry["error"])
        self.assertIn("arith.cmpf", entry["error"])
        self.assertIn("kernels.py:", entry["error"])

    def test_warp_wide_tma_store_is_issued_once_per_distinct_operands(self):
        # ptxas issues a warp's cp.async.bulk.tensor store once per distinct (coordinates,
        # shared-memory source) among its lanes (a waterfall loop; SASS checked, see
        # ir_ops_cute.md "Issuing threads"). Warp-uniform operands: one store, as with
        # elect_one. Lanes 16-31 storing the CTA's next tile: two stores, every element
        # written once. Lanes 16-31 storing a second buffer to the same tile: two stores
        # of the same elements, each written twice.
        skip_unless_cute_dsl_loads(self)
        notes = {"host": {"intended_writes": {"mC": "all"}}}
        for mode, rows, p03 in (("warp", 128, "PASS"), ("elect", 128, "PASS"), ("lane_coords", 256, "PASS"),
                                ("lane_smem", 128, "FAIL")):  # fmt: skip
            with self.subTest(mode=mode):
                report, kirs, _ = run_case(f"tma_store_{mode}", "run_tma_store", "args_tma_store",
                                           [{"name": "i", "rows": rows, "mode": mode}], notes)  # fmt: skip
                self.assert_valid(report)
                (k,) = kirs.values()
                (role,) = [r for r in k["roles"] if events(r["body"])]
                (store,) = events(role["body"])
                self.assertEqual(store["ev"], "gstore")
                lane_loops = [
                    s
                    for s in loops(role["body"])
                    if s["ub"] == {"e": "const", "w": 32, "v": 32}
                ]
                if mode.startswith(
                    "lane"
                ):  # a loop over the lanes, issuing on the first lane of each tuple
                    (loop,) = lane_loops
                    self.assertEqual(loop["body"][-1]["op"], "if")
                else:  # one event, no loop over the lanes
                    self.assertEqual(lane_loops, [])
                verdicts, out = lean_check(self, report[0]["kir"])
                self.assertEqual(verdicts[("i", "P0-3")], p03)
                if p03 == "FAIL":
                    self.assertRegex(
                        out,
                        r"tensor mC: 8192 element\(s\) written more than once .* 2 times",
                    )

    def test_warp_wide_tma_reduce_is_issued_once_per_warp(self):
        # The DSL lowers cp.reduce.async.bulk.tensor behind a full-mask elect.sync, so a
        # warp issues it once, as under elect_one, even with every lane executing the copy
        # (PTX and SASS checked, see ir_ops_cute.md "Issuing threads"; on hardware, a
        # reduce once per executing lane: tests/ptx/test_gpu_tma_issue.py). From both warps
        # of the CTA: twice.
        skip_unless_cute_dsl_loads(self)
        notes = {
            "host": {
                "intended_writes": {"mC": "unchecked"},
                "why": "written by reduce-adds only",
            }
        }
        for mode, threads in (("reduce", 32), ("reduce_2warps", 64)):
            with self.subTest(mode=mode):
                report, kirs, _ = run_case(f"tma_{mode}", "run_tma_store", "args_tma_store",
                                           [{"name": "i", "rows": 128, "mode": mode}], notes)  # fmt: skip
                self.assert_valid(report)
                (k,) = kirs.values()
                (role,) = [r for r in k["roles"] if events(r["body"])]
                self.assertEqual(role["warps"], threads // 32)
                (red,) = events(role["body"])
                self.assertEqual(red["ev"], "gatomic")
                thread_loops = [
                    s
                    for s in loops(role["body"])
                    if s["ub"] == {"e": "const", "w": 32, "v": threads}
                ]
                if threads == 32:  # one event, no loop over the lanes
                    self.assertEqual(thread_loops, [])
                else:  # a loop over the role's threads, issuing on one lane per warp
                    (loop,) = thread_loops
                    self.assertEqual(loop["body"][-1]["op"], "if")

    def test_issuing_threads_match_the_ptx(self):
        # ir_ops_cute.md "Issuing threads" against the PTX the DSL's own compile makes (the
        # dump keeps it: host_patches.py P5) of kernels that run each op on every lane of a
        # warp, without elect_one. What the table issues once per warp (TMA load and reduce,
        # with 4.6.1 the bulk copy; P1: tcgen05.mma and .cp) is behind the lowering's
        # full-mask elect.sync; what it issues per lane (arrive.expect_tx, with 4.4.2 the
        # bulk copy, tcgen05.commit; TMA store, per distinct operands by ptxas; P1:
        # tcgen05.ld/st, .sync.aligned) reaches PTX on every lane. The count of elect.sync
        # in any spelling (also in inline asm, or guarding a block placed elsewhere) catches
        # an election the per-instruction check would miss.
        skip_unless_cute_dsl_loads(self)
        bulk = DSL in ops.BULK_G2S_ELECTS
        for name, entry, builder, inp, want, elects in (
            ("tma_load", "run_tma_pipeline", "args_tma_pipeline", {"rows": 64, "elect_producer": False},
             {"cp.async.bulk.tensor": [True], "mbarrier.arrive.expect_tx": [False]}, ELECTS["tma_load"]),
            ("tma_store", "run_tma_store", "args_tma_store", {"rows": 128, "mode": "warp"},
             {"cp.async.bulk.tensor": [False]}, ELECTS["tma_store"]),
            ("tma_reduce", "run_tma_store", "args_tma_store", {"rows": 128, "mode": "reduce"},
             {"cp.reduce.async.bulk.tensor": [True]}, ELECTS["tma_reduce"]),
            ("bulk_g2s", "run_bulk_g2s", "args_bulk_g2s", {"rows": 64, "mode": "warp"},
             {"cp.async.bulk.shared": [bulk]}, ELECTS["bulk_g2s"] + bulk),
            ("umma", "run_umma", "args_umma", {"block_scaled": False},
             {"tcgen05.mma": [True] * 4, "tcgen05.commit": [False], "tcgen05.ld": [False], "tcgen05.st": [False]},
             ELECTS["umma"]),
            ("umma_bs", "run_umma", "args_umma", {"block_scaled": True},
             {"tcgen05.cp": [True] * 2, "tcgen05.mma": [True] * 4, "tcgen05.commit": [False]}, ELECTS["umma_bs"]),
        ):  # fmt: skip
            with self.subTest(name):
                _, _, recorded = run_case(
                    f"ptx_{name}", entry, builder, [{"name": "i", **inp}]
                )
                (c,) = recorded["compiles"]
                ptx = Path(c["ptx"]["file"]).read_text()
                got = {m: elected(ptx, m) for m in want}
                self.assertEqual(
                    (got, len(re.findall(r"\belect\.sync\b", ptx))), (want, elects)
                )

    def test_tma_reduce_needs_a_full_warp_and_lane_uniform_operands(self):
        # The lowering's full-mask elect.sync reached by 16 lanes, or by the one lane of an
        # enclosing elect_one; and coordinates that depend on which lane it elects.
        skip_unless_cute_dsl_loads(self)
        notes = {
            "host": {
                "intended_writes": {"mC": "unchecked"},
                "why": "written by reduce-adds only",
            }
        }
        partial = (
            "TMA reduce (lowered to elect.sync) with only part of warp(s) [0] active"
        )
        for mode, rows, error in (
            ("reduce_half", 128, partial),
            ("reduce_elect", 128, partial),
            ("reduce_lane_coords", 256, "an operand under elect.sync depends on which lane is elected"),
        ):  # fmt: skip
            with self.subTest(mode=mode):
                report, kirs, _ = run_case(f"tma_{mode}", "run_tma_store", "args_tma_store",
                                           [{"name": "i", "rows": rows, "mode": mode}], notes)  # fmt: skip
                self.assertEqual(kirs, {})
                self.assertIn(error, report[0]["error"])

    def test_inline_ptx_global_store_is_a_gstore(self):
        skip_unless_cute_dsl_loads(self)
        report, kirs, _ = run_case("sf_store", "run_sf_store", "args_sf_store", [{"name": "rows200", "rows": 200}],
                                   {"host": {"intended_writes": {"mSF": "all"}}})  # fmt: skip
        self.assert_valid(report)
        (k,) = kirs.values()
        (store,) = events(k["roles"][0]["body"])
        self.assertEqual(
            (store["ev"], store["tensor"], store["offsets"]["shape"]),
            ("gstore", "mSF", [2]),
        )
        self.assertIn("kernels.py:", store["loc"])
        verdicts = lean_verdicts(self, report[0]["kir"])
        self.assertEqual(
            verdicts, {("rows200", f"P0-{i}"): "PASS" for i in range(1, 6)}
        )

    def test_inline_ptx_global_reduction_is_refused(self):
        skip_unless_cute_dsl_loads(self)
        report, kirs, _ = run_case(
            "sf_red",
            "run_sf_store",
            "args_sf_store",
            [{"name": "rows64", "rows": 64, "use_red": True}],
        )
        self.assertEqual(kirs, {})
        self.assertIn("llvm.inline_asm at kernels.py:", report[0]["error"])
        self.assertIn("red.global.add.u32", report[0]["error"])

    def test_metadata_written_by_the_kernel_is_refused(self):
        skip_unless_cute_dsl_loads(self)
        report, kirs, _ = run_case(
            "cu_self_write",
            "run_cu_self_write",
            "args_cu_self_write",
            [{"name": "two", "lens": [100, 30]}],
        )
        self.assertEqual(kirs, {})
        self.assertIn("writes its metadata tensors ['mCu']", report[0]["error"])

    def test_cluster_of_two_ctas(self):
        # Cluster dims from the launch, the cluster rank register, the cluster barrier and a
        # remote mbarrier arrive (mapa) reach the KIR; rank 1 arriving on its own barrier
        # instead leaves rank 0's wait hanging (P0-2).
        skip_unless_cute_dsl_loads(self)
        inputs = [
            {"name": "ok", "rows": 64},
            {"name": "local", "rows": 64, "remote": False},
        ]
        for inp in inputs:
            report, kirs, _ = run_case("cluster", "run_cluster_ready", "args_cluster_ready", [inp],
                                       {"host": {"intended_writes": {"mOut": "all"}}})  # fmt: skip
            self.assert_valid(report)
            (k,) = kirs.values()
            self.assertEqual(k["cluster"], [2, 1, 1])
            self.assertIn({"name": "cluster_barrier", "count": {"e": "const", "w": 32, "v": 128},
                           "num": {"e": "const", "w": 32, "v": 1}}, k["barriers"])  # fmt: skip
            remote = [e for r in k["roles"] for e in events(r["body"])
                      if e["ev"] == "arrive" and e["bar"] != "cluster_barrier" and "cta" in e]  # fmt: skip
            self.assertEqual(len(remote), 1 if inp.get("remote", True) else 0)
            verdicts = lean_verdicts(self, report[0]["kir"])
            want = "FAIL" if inp["name"] == "local" else "PASS"
            self.assertEqual(verdicts[(inp["name"], "P0-2")], want, verdicts)
            self.assertEqual(verdicts[(inp["name"], "P0-4")], "PASS", verdicts)


SEEDED = """
import random

import torch


def run():
    pass


def draw(inp):
    return (), {}, {"draws": [random.random(), torch.randint(0, 1 << 30, (4,)).tolist()]}


def churn():
    random.random()
    torch.rand(3)
"""


class SeededInputs(unittest.TestCase):
    """The dump resets the default random generators before each input's builder
    (host_env.seed_rngs): a builder that draws its input at random draws the same values for
    every input and in every run, whatever was drawn before."""

    def test_each_input_draws_the_same_values(self):
        with tempfile.TemporaryDirectory() as d:
            src = Path(d)
            (src / "lkv_seeded_cute.py").write_text(SEEDED)
            case = {"name": "seeded", "source": {"package": "lkv_seeded_cute.py", "src": d},
                    "env": {}, "entry": "lkv_seeded_cute:run",
                    "builder": f"{src / 'lkv_seeded_cute.py'}:draw", "num_sms": 2, "dsl": DSL,
                    "kernels": {}, "inputs": [{"name": "a"}, {"name": "b"}]}  # fmt: skip
            path = src / "seeded.json"
            path.write_text(json.dumps(case))
            ab = dump.run(path, src / "ab")
            sys.modules[
                "lkv_seeded_cute"
            ].churn()  # the generators move on between the runs
            b = dump.run(path, src / "b", only=["b"])
        draws = [i["meta"]["draws"] for i in ab["inputs"] + b["inputs"]]
        self.assertEqual(len(draws), 3)
        self.assertEqual(draws[1], draws[0])  # b after a
        self.assertEqual(draws[2], draws[0])  # b alone, in a later run


if __name__ == "__main__":
    unittest.main()
