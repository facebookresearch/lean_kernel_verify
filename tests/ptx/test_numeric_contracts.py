# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""The numeric contract table (frontend/ptx/numeric_contracts.json) without a GPU: its
consistency (numeric_contracts.check_table) and the lookup. tests/ptx/test_gpu_numerics.py
measures the rules on the hardware.

    python3 -I tests/ptx/test_numeric_contracts.py
"""

import copy
import sys
import unittest
from pathlib import Path
from types import ModuleType

if __package__ in (None, ""):
    sys.dont_write_bytecode = True
    _root = ModuleType("lkv_root")
    _root.__path__ = [str(Path(__file__).resolve().parents[2])]
    sys.modules["lkv_root"] = _root
    __package__ = "lkv_root.tests.ptx"  # noqa: A001

from ...frontend.ptx import numeric_contracts as nc  # noqa: E402


def _entry(t: dict, op: str) -> dict:
    return t["ops"][op][0]


def _rule(t: dict, op: str, claim: str) -> dict:
    return next(r for r in _entry(t, op)["rules"] if claim in r)


class NumericContractsTest(unittest.TestCase):
    def setUp(self) -> None:
        self.t = copy.deepcopy(nc.table())

    def problems(self) -> list:
        return nc.check_table(self.t)

    def assertProblem(self, text: str) -> None:
        self.assertTrue(any(text in p for p in self.problems()), self.problems())

    def test_table_consistent(self) -> None:
        self.assertEqual(self.problems(), [])

    def test_every_instruction_measured_on_one_pair_at_least(self) -> None:
        for op, entries in self.t["ops"].items():
            self.assertTrue(any(e["on"] for e in entries), op)

    def test_bound_below_max(self) -> None:
        _rule(self.t, "rcp.approx.f32", "rel")["rel"] = "0x1p-24"
        self.assertProblem("above the bound 0x1p-24")
        _rule(self.t, "ex2.approx.f32", "steps")["steps"] = 1
        self.assertProblem("max 2 above the bound 1")

    def test_entry_keys(self) -> None:
        del _entry(self.t, "rsqrt.approx.f32")["rules"]
        self.assertProblem("rsqrt.approx.f32 entry 0: keys")
        self.t = copy.deepcopy(nc.table())
        del _entry(self.t, "ex2.approx.f16x2")["on"]
        self.assertProblem("an x2 entry is")

    def test_claim_values(self) -> None:
        _rule(self.t, "ex2.approx.f32", "steps")["steps"] = True
        self.assertProblem("steps and its max are integers")
        _rule(self.t, "ex2.approx.f32", "steps")["steps"] = 2
        _rule(self.t, "sqrt.approx.f32", "faithful")["faithful"] = False
        self.assertProblem("faithful is true")

    def test_metric_rule_without_max(self) -> None:
        del _rule(self.t, "lg2.approx.f32", "abs")["max"]
        self.assertProblem("no measured max")

    def test_max_on_a_yes_no_rule(self) -> None:
        _rule(self.t, "rcp.approx.f32", "faithful")["max"] = 0
        self.assertProblem("a max on a faithful rule")

    def test_one_claim_per_rule(self) -> None:
        _rule(self.t, "sqrt.approx.f32", "faithful")["rel"] = "0x1p-23"
        self.assertProblem("one claim of")
        _rule(self.t, "sqrt.approx.f32", "faithful").pop("rel")
        _rule(self.t, "sqrt.approx.f32", "faithful")["ulps"] = "0x1p+0"
        self.assertProblem("one claim of")

    def test_pair_in_two_entries(self) -> None:
        entries = self.t["ops"]["tanh.approx.f32"]
        entries.append(copy.deepcopy(entries[0]))
        self.assertProblem("in two entries")

    def test_unknown_target(self) -> None:
        _entry(self.t, "ex2.approx.f16")["on"].append(["sm_100", "13.4.92"])
        self.assertProblem("pair ['sm_100', '13.4.92']")

    def test_x2_form_without_its_scalar_pair(self) -> None:
        _entry(self.t, "ex2.approx.f16")["on"].pop()
        self.assertProblem("ex2.approx.f16x2: pairs")

    def test_x2_form_of_another_scalar(self) -> None:
        _entry(self.t, "tanh.approx.f16x2")["same_as"] = "tanh.approx.bf16"
        self.assertProblem("an x2 entry is")

    def test_instruction_set(self) -> None:
        self.t["ops"]["ex2.approx.bf16"] = self.t["ops"].pop("ex2.approx.ftz.bf16")
        self.assertProblem("not in both the table and F32 / H16 / X2")

    def test_empty_domain(self) -> None:
        _rule(self.t, "lg2.approx.f32", "abs")["x"] = ["0x1p+1", "0x1p-1"]
        self.assertProblem("empty domain")

    def test_domain_not_in_the_format(self) -> None:
        _rule(self.t, "tanh.approx.bf16", "abs")["x"] = ["0x0p+0", "0x1.ffcp-9"]
        self.assertProblem("not all bf16 values")

    def test_symmetric_rule_below_zero(self) -> None:
        _rule(self.t, "rcp.approx.f32", "faithful")["x"] = ["-0x1p+0", "0x1p+0"]
        self.assertProblem("below +0 in a odd instruction")

    def test_trig_metric_beyond_the_reference(self) -> None:
        rule = next(r for r in _entry(self.t, "sin.approx.ftz.f32")["rules"]
                    if r.get("abs") == "0x1p-2")  # fmt: skip
        rule["x"] = ["0x0p+0", "0x1p+21"]
        self.assertProblem("beyond the sin / cos reference")

    def test_unknown_claims(self) -> None:
        _entry(self.t, "ex2.approx.f32")["monotone"] = "nondecreasing"
        self.assertProblem("monotone 'nondecreasing'")
        _entry(self.t, "ex2.approx.f32")["monotone"] = "increasing"
        _entry(self.t, "tanh.approx.f32")["symmetry"] = "antisymmetric"
        self.assertProblem("symmetry 'antisymmetric'")

    def test_fn_and_format(self) -> None:
        _entry(self.t, "lg2.approx.f32")["fn"] = "log"
        self.assertProblem("fn / format log / f32, not log2 / f32")

    def test_contract_lookup(self):
        on = _entry(self.t, "ex2.approx.ftz.f32")["on"][0]
        e = nc.contract("ex2.approx.ftz.f32", *on)
        self.assertEqual(e["fn"], "exp2")
        e["rules"].clear()  # a copy: the table is unchanged
        self.assertTrue(nc.contract("ex2.approx.ftz.f32", *on)["rules"])
        self.assertIsNone(nc.contract("ex2.approx.ftz.f32", on[0], "0.0.0"))
        self.assertIsNone(
            nc.contract("ex2.approx.ftz.f32", on[0].removesuffix("a"), on[1])
        )
        self.assertIsNone(nc.contract("ex2.approx.ftz.f32", on[0][:-1] + "f", on[1]))

    def test_x2_lookup_is_the_scalar_contract(self) -> None:
        on = _entry(self.t, "tanh.approx.bf16x2")["on"][0]
        self.assertEqual(nc.contract("tanh.approx.bf16x2", *on),
                         nc.contract("tanh.approx.bf16", *on))  # fmt: skip


if __name__ == "__main__":
    unittest.main()
