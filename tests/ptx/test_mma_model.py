# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""The tcgen05.mma reference model (tests/ptx/mma_model.py) and its contract table
(frontend/ptx/numeric_contracts_mma.json) without a GPU: the formats, hand-computed steps,
the table's consistency and lookup, and that the targeted vectors of
test_gpu_mma_numerics.py decide every rule parameter (each rule one parameter away from a
measured one gives some targeted vector another D word, so a GPU run that matches the
measured rule on all of them rules it out).

    python3 -I tests/ptx/test_mma_model.py
"""

import copy
import struct
import sys
import unittest
from fractions import Fraction
from pathlib import Path
from types import ModuleType

if __package__ in (None, ""):
    sys.dont_write_bytecode = True
    _root = ModuleType("lkv_root")
    _root.__path__ = [str(Path(__file__).resolve().parents[2])]
    sys.modules["lkv_root"] = _root
    __package__ = "lkv_root.tests.ptx"  # noqa: A001

from ...frontend.ptx import numeric_contracts as nc  # noqa: E402
from . import mma_model as M, test_gpu_mma_numerics as G  # noqa: E402


def f32(x: float) -> int:
    return struct.unpack("<I", struct.pack("<f", x))[0]


class FormatsTest(unittest.TestCase):
    def test_values_of_every_small_format(self):
        cases = {
            "e4m3": {0x7E: 448, 0x01: Fraction(1, 512), 0x38: 1, 0xB8: -1},
            "e5m2": {0x7B: 57344, 0x01: Fraction(1, 65536), 0x3C: 1},
            "e2m3": {0x1F: Fraction(15, 2), 0x01: Fraction(1, 8), 0x08: 1},
            "e3m2": {0x1F: 28, 0x01: Fraction(1, 16), 0x0C: 1},
            "e2m1": {0x7: 6, 0x1: Fraction(1, 2), 0x2: 1, 0xF: -6},
            "ue4m3": {0x7E: 448, 0x01: Fraction(1, 512), 0x38: 1},
            "ue8m0": {0: Fraction(1, 2**127), 127: 1, 254: 2**127},
            "bf16": {0x3F80: 1, 0x0001: Fraction(1, 2**133)},
            "f16": {0x3C00: 1, 0x0001: Fraction(1, 2**24), 0x7BFF: 65504},
        }
        for fmt, vals in cases.items():
            for code, v in vals.items():
                self.assertEqual(M.value(fmt, code), v, (fmt, hex(code)))
        nan = {
            "e4m3": (0x7F, 0xFF),
            "ue4m3": (0x7F,),
            "ue8m0": (0xFF,),
            "e5m2": (0x7D, 0xFE),
        }
        for fmt, codes in nan.items():
            for code in codes:
                self.assertEqual(M.decode(fmt, code)[0], M.NAN, (fmt, hex(code)))
        self.assertEqual(M.decode("e5m2", 0x7C)[0], M.INF)
        self.assertEqual(
            M.decode("tf32", 0x3F801FFF)[2:4], (1 << 10, 0)
        )  # low 13 bits dropped

    def test_encode_rounds_and_overflows(self):
        self.assertEqual(M.encode("f32", 0, (1 << 25) - 1, -24, "rz"), f32(2.0) - 1)
        self.assertEqual(M.encode("f32", 0, (1 << 25) - 1, -24, "rne"), f32(2.0))
        self.assertEqual(M.encode("f32", 1, 1, 128, "rz"), 0xFF800000)  # 2^128: Inf
        self.assertEqual(M.encode("f32", 0, (1 << 26) - 1, 102, "rz"), 0x7F7FFFFF)
        self.assertEqual(M.encode("f32", 1, 1, -150, "rz"), 0)  # underflow: +0
        self.assertEqual(M.encode("f32", 1, 3, -150, "rz"), 0x80000001)
        self.assertEqual(M.encode("f16", 0, 65520, 0, "rne"), 0x7C00)
        self.assertEqual(M.encode("f16", 0, 65519, 0, "rne"), 0x7BFF)


class StepTest(unittest.TestCase):
    def rule(self, **kw):
        r = dict(M.DEFAULTS, a="bf16", b="bf16", d="f32", k=16, group=16)
        r.update(kw)
        return r

    def test_truncation_below_the_largest_term(self):
        one, k = 0x3F80, 16
        tiny = lambda e: (f32(2.0**e) >> 16)  # noqa: E731
        a = [one, tiny(-30) | 0x8000] + [0] * (k - 2)
        b = [one, one] + [0] * (k - 2)
        self.assertEqual(M.step(self.rule(), a, b, None), f32(1.0))  # -2^-30 dropped
        self.assertEqual(M.step(self.rule(trunc="rd"), a, b, None), f32(1.0) - 1)
        a[1] = tiny(-25) | 0x8000  # kept 25 bits below: 1 - 2^-25, rounded toward zero
        self.assertEqual(M.step(self.rule(), a, b, None), f32(1.0) - 1)
        self.assertEqual(M.step(self.rule(frac=24), a, b, None), f32(1.0))
        self.assertEqual(M.step(self.rule(round="rne"), a, b, None), f32(1.0))

    def test_alignment_exponent_is_the_fields_sum(self):
        a = [0x3FC0, 0xB300] + [0] * 14  # 1.5, -2^-25
        b = [0x3FC0, 0x3F80] + [0] * 14  # 1.5, 1: 2.25 has fields exponent 0
        self.assertEqual(
            M.value("f32", M.step(self.rule(), a, b, None)),
            Fraction(9, 4) - Fraction(1, 2**22),
        )
        self.assertEqual(
            M.value("f32", M.step(self.rule(align="value"), a, b, None)), Fraction(9, 4)
        )

    def test_specials(self):
        r = self.rule()
        z = [0] * 15
        self.assertEqual(M.step(r, [0x7F80] + z, [0] + z, None), 0x7FFFFFFF)  # Inf * 0
        self.assertEqual(
            M.step(r, [0x7F80, 0xFF80] + z[1:], [0x3F80, 0x3F80] + z[1:], None),
            0x7FFFFFFF,
        )
        self.assertEqual(M.step(r, [0xFF80] + z, [0x3F80] + z, f32(1.0)), 0xFF800000)
        self.assertEqual(
            M.step(r, [0x8000] + z, [0x3F80] + z, 0x80000000), 0
        )  # zeros: +0
        self.assertEqual(M.step(r, [0x7FC1] + z, [0] + z, None), 0x7FFFFFFF)

    def test_fp4_units(self):
        r = dict(M.DEFAULTS, a="e2m1", b="e2m1", d="f32", k=64, unit=16, frac=35,
                 align="scales", vec=16, scale="ue8m0")  # fmt: skip
        a = [0x7] + [0] * 63  # 6 x 6 = 36 in unit 0 (scale 1)
        c = f32(-(2.0**-35))
        self.assertEqual(
            M.value("f32", M.step(r, a, a, c, [127] * 4, [127] * 4)),
            36 - Fraction(1, 2**18),
        )
        sfa = [127, 127 + 30, 127, 127]  # a dead unit's scale takes no part
        self.assertEqual(
            M.value("f32", M.step(r, a, a, c, sfa, [127] * 4)), 36 - Fraction(1, 2**18)
        )

    def test_refuses_other_shapes(self):
        """step takes exactly the rule's K elements and one scale per `vec` of them."""
        r = self.rule()
        with self.assertRaises(ValueError):
            M.step(r, [0x3F80] * 32, [0x3F80] * 32, None)  # K = 32 for a K = 16 rule
        with self.assertRaises(ValueError):
            M.step(
                r, [0x3F80] * 16, [0x3F80] * 16, None, [127], [127]
            )  # scales, no vec
        fp4 = dict(M.DEFAULTS, a="e2m1", b="e2m1", d="f32", k=64, unit=16, frac=35,
                   align="scales", vec=16, scale="ue8m0")  # fmt: skip
        with self.assertRaises(ValueError):
            M.step(
                fp4, [2] * 64, [2] * 64, None, [127] * 2, [127] * 2
            )  # vec 32's scales

    def test_accumulator_alignment(self):
        """A zero accumulator is no term; a subnormal one aligns at -126 (variants:
        zero_acc, acc_align)."""
        r = self.rule()
        prods = [f32(2.0**-77) >> 16] * 16  # 16 products 2^-153 (2^-77 2^-76)
        other = [f32(2.0**-76) >> 16] * 16
        for c in (None, 0, 0x80000000):
            self.assertEqual(M.step(r, prods, other, c), 1)  # 2^-149
            self.assertEqual(
                M.step(dict(r, zero_acc="aligns"), prods, other, c),
                1 if c is None else 0,
            )
        self.assertEqual(
            M.step(r, prods, other, 1), 1
        )  # C = 2^-149 sets 2^-126: dropped
        self.assertEqual(M.step(dict(r, acc_align="value"), prods, other, 1), 2)

    def test_int(self):
        r = dict(M.DEFAULTS, d="s32", a="s8", b="s8", k=32, sat=False)
        self.assertEqual(
            M.step(r, [0x80] * 32, [0x80] * 32, 0x7FFFFFFF),
            (0x7FFFFFFF + 32 * 16384) & 0xFFFFFFFF,
        )
        self.assertEqual(
            M.step(dict(r, sat=True), [0x80] * 32, [0x80] * 32, 0x7FFFFFFF), 0x7FFFFFFF
        )


class ContractTest(unittest.TestCase):
    def setUp(self):
        self.form = dict(G.PROBE_FORM)

    def contract(self, kind="f16", a="bf16", b="bf16", d="f32", target="sm_100a", ptxas="13.4.92",
                 k=16, m=128, n=128, scale=None, vec=None, **form):  # fmt: skip
        return nc.mma_contract(kind, a, b, d, target, ptxas, k=k, m=m, n=n, scale=scale, vec=vec,
                               form=dict(self.form, **form))  # fmt: skip

    def test_table_is_consistent(self):
        self.assertEqual(nc.check_mma_table(nc.mma_table()), [])

    def test_inconsistent_tables(self):
        t = copy.deepcopy(nc.mma_table())
        t["rules"][1]["on"].append(["sm_100", "13.4.92"])  # a plain target
        t["rules"][2]["frac"] = 0
        t["rules"][3]["round"] = {"f32": "rz"}  # no rounding of the f16 D
        t["rules"][5]["scales"].append(["ue4m3", 16])  # not an mxf8f6f4 form
        t["rules"].append(copy.deepcopy(t["rules"][0]))  # its pairs in two rules
        t["rules"][1]["d"].append("f16")  # bf16 x bf16 -> f16: unsupported
        found = "\n".join(nc.check_mma_table(t))
        for what in ("pair ['sm_100', '13.4.92']", "frac 0", "round {'f32': 'rz'}",
                     "scales [('ue4m3', 16), ('ue8m0', 32)]", "also in rule 0", "is unsupported"):  # fmt: skip
            self.assertIn(what, found)

    def test_measured_forms_have_a_rule(self):
        self.assertEqual(self.contract()["kind"], "f16")
        self.assertEqual(self.contract(m=64, n=256)["frac"], 25)
        nvf4 = {"kind": "mxf4nvf4", "a": "e2m1", "b": "e2m1", "k": 64}
        self.assertIsNotNone(self.contract(**nvf4, scale="ue4m3", vec=16))
        self.assertIsNotNone(self.contract(**nvf4, scale="ue8m0", vec=32))

    def test_everything_else_has_none(self):
        """No rule for an unmeasured pair (plain and family targets, another chip, another
        compiler), shape, scale or form, nor for a form that is no instruction."""
        nvf4 = {"kind": "mxf4nvf4", "a": "e2m1", "b": "e2m1", "k": 64}
        cases = {
            "plain target": {"target": "sm_100"}, "family target": {"target": "sm_100f"},
            "sm_103a, ptxas 12.8": {"target": "sm_103a", "ptxas": "12.8.93"}, "another chip": {"target": "sm_110a"}, "unmeasured ptxas": {"ptxas": "13.3.27"},
            "no ptxas": {"ptxas": None}, "K = 32": {"k": 32}, "M = 256": {"m": 256},
            "N = 32": {"n": 32}, "scales on f16": {"scale": "ue8m0", "vec": 32},
            "bf16 x bf16 -> f16": {"d": "f16"},
            "f8f6f4 K = 96": {"kind": "f8f6f4", "a": "e4m3", "b": "e4m3", "k": 96},
            "mxf8f6f4 without scales": {"kind": "mxf8f6f4", "a": "e4m3", "b": "e4m3", "k": 32},
            "mxf8f6f4 ue4m3": {"kind": "mxf8f6f4", "a": "e4m3", "b": "e4m3", "k": 32, "scale": "ue4m3", "vec": 16},
            "mxf4nvf4 ue4m3 per 32": {**nvf4, "scale": "ue4m3", "vec": 32},
            "mxf4nvf4 M = 64": {**nvf4, "scale": "ue8m0", "vec": 32, "m": 64},
            "i8 on sm_103a": {"kind": "i8", "a": "s8", "b": "s8", "d": "s32", "k": 32, "target": "sm_103a"},
            "cta_group::2": {"cta_group": 2}, "A from TMEM": {"a_from": "tmem"},
            "A MN-major": {"a_major": "mn"}, "B MN-major": {"b_major": "mn"},
            "A swizzled": {"a_swizzle": "128B"}, "B swizzled": {"b_swizzle": "128B"},
            "sparse": {"sparse": True}, ".ws": {"ws": True}, "A negated": {"a_negate": True},
            "B negated": {"b_negate": True}, ".ashift": {"ashift": True},
            "scale_input_d": {"scale_input_d": 3}, "collector": {"collector": "fill"},
            "disable-output-lane": {"disable_output_lane": "mask"}, "SFA id 1": {"a_sf_id": 1},
            "SFB id 2": {"b_sf_id": 2},
            "cta_group True (not 1)": {"cta_group": True}, "sparse 0 (not False)": {"sparse": 0},
            "scale_input_d False (not 0)": {"scale_input_d": False}, "a_sf_id 0.0": {"a_sf_id": 0.0},
        }  # fmt: skip
        for name, kw in cases.items():
            with self.subTest(name):
                self.assertIsNone(self.contract(**kw))
        with self.assertRaises(ValueError):  # a form without all of MMA_FORM
            nc.mma_contract("f16", "bf16", "bf16", "f32", "sm_100a", "13.4.92", k=16, m=128, n=128,
                            form={"cta_group": 1})  # fmt: skip

    def test_every_configuration_has_a_rule_on_its_targets(self):
        measured = {"sm_100a": ("12.8.93", "13.0.88", "13.3.33", "13.4.92", "13.5.37"),
                    "sm_103a": ("13.0.88", "13.3.33", "13.4.92", "13.5.37")}  # fmt: skip
        for target, versions in measured.items():
            for cfg in G.configs(int(target[3:6])):
                for ver in versions:
                    self.assertIsNotNone(
                        G.contract_for(cfg, target, ver), (target, G.cfg_name(cfg), ver)
                    )

    def test_targeted_vectors_decide_every_parameter(self):
        """Each neighbour of a measured rule (one parameter changed) gives some targeted
        vector of its configuration another D word."""
        cfgs = G.configs(100) + [c for c in G.configs(103) if c not in G.configs(100)]
        for cfg in cfgs:
            if cfg["variant"] == "i8":
                continue
            rule, vecs = G.rule_for(cfg), G.vectors(cfg)
            for name, nb in G.neighbours(rule, G.VARIANTS[cfg["variant"]][1]).items():
                with self.subTest(cfg=G.cfg_name(cfg), neighbour=name):
                    self.assertTrue(
                        any(
                            M.step(rule, v.a, v.b, v.c, v.sfa, v.sfb)
                            != M.step(nb, v.a, v.b, v.c, v.sfa, v.sfb)
                            for v in vecs
                        )
                    )

    def test_model_gives_the_recorded_words(self):
        """The model gives the D words the GPUs gave on every targeted vector: the digests of
        fixtures/mma_targeted.json, per target, configuration and family."""
        targets = {k: v for k, v in G.fixture().items() if k != "doc"}
        self.assertIn("sm_100a", targets)
        for target, recorded in targets.items():
            cfgs = G.configs(int(target[3:6]))
            self.assertEqual(set(recorded), {G.cfg_name(c) for c in cfgs}, target)
            for cfg in cfgs:
                with self.subTest(target=target, cfg=G.cfg_name(cfg)):
                    jobs, rule = G.jobs_of(cfg, G.vectors(cfg)), G.rule_for(cfg)
                    got = G.targeted_digests(
                        jobs,
                        lambda ji, i, jobs=jobs, rule=rule: jobs[ji].expect(rule, i, i),
                    )
                    self.assertEqual(got, recorded[G.cfg_name(cfg)])


if __name__ == "__main__":
    unittest.main()
