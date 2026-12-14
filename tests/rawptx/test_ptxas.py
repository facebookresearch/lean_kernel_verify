# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Tests of the ptxas stand-in's command line (rawptx/ptxas.py)."""

import tempfile
import unittest
from pathlib import Path

from ...frontend.rawptx import driver, ptxas

PTX = """.version 8.7
.target sm_100a
.address_size 64
.visible .entry k() { ret; }
"""


class Model:
    def __init__(self) -> None:
        self.images = {}


class PtxasCommandLine(unittest.TestCase):
    def setUp(self) -> None:
        self.dir = tempfile.TemporaryDirectory()
        self.src = Path(self.dir.name) / "k.ptx"
        self.src.write_text(PTX)
        self.out = Path(self.dir.name) / "k.cubin"
        self.ptxas = ptxas.Ptxas(Model(), "13.0.88")

    def tearDown(self) -> None:
        self.dir.cleanup()

    def run_ptxas(self, *args: object) -> tuple[dict, dict]:
        status, stdout, stderr = self.ptxas.run(["/x/ptxas", *map(str, args)])
        self.assertEqual((status, stdout, stderr), (0, "", ""))
        rec = driver.parse_cubin(self.out.read_bytes())
        self.assertEqual(rec["ptx"], PTX)
        return self.ptxas.runs[-1], rec

    def test_value_after_flag_long_options(self) -> None:
        # ptxas -lineinfo -v --register-usage-level 10 --gpu-name=sm_103a in -o out
        run, rec = self.run_ptxas("-lineinfo", "-v", "--register-usage-level", "10",
                                  "--gpu-name=sm_103a", self.src, "-o", self.out)  # fmt: skip
        self.assertEqual(run["target"], "sm_103a")
        self.assertEqual(
            run["flags"], ["-lineinfo", "-v", "--register-usage-level", "10"]
        )
        self.assertEqual(rec["gpu_name"], "sm_103a")

    def test_value_after_flag_short_options(self) -> None:
        # ptxas -O3 -arch sm_100a -dlcm cg in -o out
        run, _rec = self.run_ptxas("-O3", "-arch", "sm_100a", "-dlcm", "cg", self.src, "-o",
                                   self.out)  # fmt: skip
        self.assertEqual(run["target"], "sm_100a")
        self.assertEqual(run["flags"], ["-O3", "-dlcm", "cg"])

    def test_attached_values(self) -> None:
        run, _ = self.run_ptxas("--maxrregcount=128", "-arch=sm_100a", f"-o{self.out}",
                                "--opt-level", "2", self.src)  # fmt: skip
        self.assertEqual(run["flags"], ["--maxrregcount=128", "--opt-level", "2"])
        self.assertEqual(run["target"], "sm_100a")

    def test_options_file(self) -> None:
        opts = Path(self.dir.name) / "opts"
        opts.write_text(f"-lineinfo --gpu-name sm_100a\n-o '{self.out}'\n")
        run, _ = self.run_ptxas("-optf", opts, self.src)
        self.assertEqual(run["flags"], ["-lineinfo"])
        self.assertEqual(run["target"], "sm_100a")

    def test_input_as_string(self) -> None:
        run, rec = self.run_ptxas("-arch", "sm_100a", "-ias", PTX, "-o", self.out)
        self.assertEqual(run["target"], "sm_100a")
        self.assertNotIn("entries", rec)

    def test_entry_is_recorded(self) -> None:
        _run, rec = self.run_ptxas(
            "-arch", "sm_100a", "-e", "k", self.src, "-o", self.out
        )
        self.assertEqual(rec["entries"], ["k"])

    def test_two_inputs_refused(self) -> None:
        with self.assertRaises(driver.Unmodeled):
            self.ptxas.run(
                ["ptxas", "-arch", "sm_100a", "cg", str(self.src), "-o", "x"]
            )

    def test_relocatable_refused(self) -> None:
        with self.assertRaises(driver.Unmodeled):
            self.ptxas.run(
                ["ptxas", "-c", "-arch", "sm_100a", str(self.src), "-o", "x"]
            )

    def test_missing_value_refused(self) -> None:
        with self.assertRaises(driver.Unmodeled):
            self.ptxas.run(
                ["ptxas", "-arch", "sm_100a", str(self.src), "-o", "x", "-dlcm"]
            )

    def test_version(self) -> None:
        status, out, _ = self.ptxas.run(["ptxas", "--version"])
        self.assertEqual(status, 0)
        self.assertIn("V13.0.88", out)
