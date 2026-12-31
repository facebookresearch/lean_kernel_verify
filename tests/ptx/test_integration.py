# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Tests of the PTX frontend inside the family assembly (LKV_FRONTEND=ptx), no Lean.

    python3 -I tests/ptx/test_integration.py      (or the buck target :test_integration)

The e2e probes (tests/e2e/cases/probe_{tlx,cute}.json) from their recorded dumps
(fixtures/probe_*.dump.json and .ptx: the frontends' output trimmed to what the assembly
reads, source paths as @SRC@): frontend/ttgir/to_kir.py translate and
frontend/cute/to_kir.py run produce KIR that frontend/kir.py accepts, with `ir` "ptx", the
legacy names (roles, barriers, tensors, params, inputs), every launch's params and grid,
and the families' locations. Also the PTX write set the CuTe stale-data checks use for a
refused variant (translate.writes; a call or a loaded pointer leaves it unknown), the
P1 pass of the CuTe assembly (to_kir step 6, translate_p1_ptx: one KIR for P1-1 and P1-2,
checked, refused, skipped by --no-p1, run on a PTX with tcgen05 instructions or a bulk
store only; report.json's `p1` entries, also of a variant whose P0 KIR is invalid or whose
inputs are refused) and the switch's values. CuTe assembly (frontend/cute/to_kir.py): reroll
(LLVM's unrolled blocks back into a `for`, the same trace; runs it must
keep), the jit_params naming of pointers and descriptor bases, and the KIR desc tensors
of Facts.descs (a segmented base's segments on the walking dim; a bulk descriptor's
extent). TTGIR assembly (frontend/ttgir/to_kir.py build_ptx): host descriptor blocks
(equal in every launch), the KIR desc tensors of Facts.descs (annotations, role) and the
CLC tables; translate_nb in forked processes (the sequential results) and its
all-preferred `<spec>@cluster<dims>` P0-6 KIR, translate_p1's P1 KIR per geometry (each P1
spec's result; a kernel with tcgen05 instructions or a bulk store translated, its KIR with
the top-level fields of the specs it decides), the inputs' scalar params (the bits the
PTX reads: a float parameter's as Triton's launcher packs it, so a branch on it goes the
GPU's way; to_kir._input, translate.py --kir), and
to_kir's report.json (the variants, their inputs and results; what a to_kir that stops
leaves; the legacy translation's).
"""

import contextlib
import io
import json
import math
import os
import re
import shutil
import sys
import tempfile
import types
import unittest
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest import mock

if __package__ in (None, ""):
    sys.dont_write_bytecode = True
    _root = ModuleType("lkv_root")
    _root.__path__ = [str(Path(__file__).resolve().parents[2])]
    sys.modules["lkv_root"] = _root
    __package__ = "lkv_root.tests.ptx"  # noqa: A001

from ...frontend import kir  # noqa: E402
from ...frontend.cute import to_kir as cute_to_kir  # noqa: E402
from ...frontend.ptx import nbar, p1specs, parse, translate as T  # noqa: E402
from ...frontend.ttgir import to_kir as ttgir_to_kir  # noqa: E402
from ...frontend.ttgir.slicing import SliceError  # noqa: E402
from .fixtures.kernels import evaluate, kernel, run  # noqa: E402

# P1-3's entry where a kernel has no async-proxy access of shared memory
NO_ASYNC = {
    "status": "not_applicable",
    "error": p1specs.NONE["P1-3"],
    "specs": ["P1-3"],
}
# The source tree (buck runs link trees: resolve() leads back to it, as tests/cute does).
SKILL = Path(__file__).resolve().parents[2]
FIXTURES = Path(__file__).resolve().parent / "fixtures"
KERNELS = SKILL / "tests/e2e/kernels"
PTX_MODE = {"LKV_FRONTEND": "ptx"}


def events(stmts):
    for s in stmts:
        if s["op"] == "event":
            yield s
        for k in ("then", "else", "body"):
            yield from events(s.get(k, []))


def fixture(name: str, where: Path) -> Path:
    """fixtures/<name> written to `where` with the probe sources' directory for @SRC@."""
    path = where / name
    path.write_text((FIXTURES / name).read_text().replace("@SRC@", str(KERNELS)))
    return path


class GivenContents(unittest.TestCase):
    def test_float_contents_as_bits(self):
        """A float tensor's metadata_contents are numbers of its dtype, given as their
        bits (exactly representable, else an error); {"at": {index: value}} gives the
        elements at those indices, the others zero; the policy marks a float tensor whose
        contents any input gives (float_meta)."""
        given = ttgir_to_kir._given_contents
        inp = {"name": "a"}

        def case(v):
            return {"inputs": [{"name": "a", "metadata_contents": {"t": v}}]}

        self.assertEqual(given(case([1.0, -0.0]), inp, "t", [4], "bfloat16"),
                         [0x3F80, 0x8000, 0, 0])  # fmt: skip
        self.assertEqual(given(case([0.5, float("inf")]), inp, "t", [2], "float32"),
                         [0x3F000000, 0x7F800000])  # fmt: skip
        self.assertEqual(given(case([1.0]), inp, "t", [1], "float16"), [0x3C00])
        self.assertEqual(given(case({"at": {"2": 1.0}}), inp, "t", [4], "bfloat16"),
                         [0, 0, 0x3F80, 0])  # fmt: skip
        self.assertEqual(
            given(case({"at": {"1": 7}}), inp, "t", [3], "int32"), [0, 7, 0]
        )
        for v, dtype in (([1.1], "bfloat16"), ([1e-50], "float32"), ({"at": {"4": 1}}, "int32"),
                         ({"at": {}, "every": 2}, "int32"), ([1.0], "float8_e4m3fn")):  # fmt: skip
            with (
                self.subTest(v=v, dtype=dtype),
                self.assertRaises(ttgir_to_kir.KirError),
            ):
                given(case(v), inp, "t", [4], dtype)
        self.assertEqual(ttgir_to_kir.float_tensor(case([1.0]), "t", "bfloat16"),
                         {"float": True, "float_meta": True})  # fmt: skip
        self.assertEqual(ttgir_to_kir.float_tensor(case([1.0]), "u", "float32"),
                         {"float": True, "float_meta": False})  # fmt: skip
        self.assertEqual(
            ttgir_to_kir.float_tensor(case([1]), "t", "int32"), {"float": False}
        )


class PreferredGeometryRules(unittest.TestCase):
    """preferred_geometry refuses (gap) launches that break a rule CUDA states for the
    preferred cluster attribute: no regular cluster (cluster dims 1 x 1 x 1 and no
    REQUIRED_CLUSTER), a preferred x or y that is no multiple of the regular one or a z
    that differs from it, a grid the preferred dims do not divide."""

    @staticmethod
    def dump(*launches) -> dict:
        return {"specs": {"s": {}},
                "inputs": [{"name": f"i{k}", "launches": [{"spec": "s", "launch": la}]}
                           for k, la in enumerate(launches)]}  # fmt: skip

    @staticmethod
    def launch(cluster, pref, grid, required=None) -> dict:
        attrs = {"preferred_cluster": pref}
        if required is not None:
            attrs["func_attributes"] = {"required_cluster": required}
        return {"cluster": cluster, "grid": grid, "attrs": attrs}

    def test_rules(self):
        la, geo = self.launch, ttgir_to_kir.preferred_geometry
        self.assertEqual(
            geo(self.dump(la([2, 1, 1], [4, 2, 1], [8, 4, 1])), "s"), (4, 2, 1)
        )
        required = la([1, 1, 1], [3, 1, 1], [6, 1, 1], required=[1, 1, 1])
        self.assertEqual(geo(self.dump(required), "s"), (3, 1, 1))
        cases = [
            ("without a regular cluster", [la([1, 1, 1], [2, 1, 1], [4, 1, 1])]),
            ("without a regular cluster", [la([1, 1, 1], [3, 1, 1], [6, 1, 1]), required]),
            ("no multiple of the regular (2, 1, 1)", [la([2, 1, 1], [3, 1, 1], [6, 1, 1])]),
            ("no multiple of the regular (2, 1, 1)", [la([2, 1, 1], [2, 1, 2], [2, 1, 2])]),
            ("do not divide the grid of input(s) i1, i2",
             [la([1, 1, 1], [2, 1, 1], [g, 1, 1], required=[1, 1, 1]) for g in (4, 3, 1)]),
        ]  # fmt: skip
        for msg, launches in cases:
            with self.subTest(msg):
                with self.assertRaises(ttgir_to_kir.KirError) as e:
                    geo(self.dump(*launches), "s")
                self.assertIn(msg, str(e.exception))
                self.assertEqual(ttgir_to_kir.failure_kind(e.exception), "gap")


class Geometries(unittest.TestCase):
    """geometries: the variants the P0 translation of the PTX, P0-6 and P1-2 check alike,
    decided before anything is translated: the regular cluster dims, the all-preferred
    geometry or the refused `<spec>@cluster`, each refused with a launch's required
    cluster that differs from its cluster dims (a refused `@cluster` keeps its reason)."""

    dump = staticmethod(PreferredGeometryRules.dump)
    launch = staticmethod(PreferredGeometryRules.launch)

    def variants(self, *launches) -> list:
        got = ttgir_to_kir.geometries(self.dump(*launches), "s")
        return [(n, g, r if r is None else (ttgir_to_kir.failure_kind(r), str(r)))
                for n, g, r in got]  # fmt: skip

    def test_variants(self):
        la = self.launch
        self.assertEqual(
            self.variants(la([2, 1, 1], None, [8, 1, 1])), [("s", None, None)]
        )
        self.assertEqual(self.variants(la([2, 1, 1], [4, 1, 1], [8, 1, 1])),
                         [("s", None, None), ("s@cluster4x1x1", (4, 1, 1), None)])  # fmt: skip
        regular, refused = self.variants(
            la([2, 1, 1], [4, 1, 1], [8, 1, 1]), la([2, 1, 1], [8, 1, 1], [8, 1, 1])
        )
        self.assertEqual(regular, ("s", None, None))
        self.assertEqual(refused[:2], ("s@cluster", None))
        self.assertEqual(refused[2][0], "gap")
        self.assertIn("differ in their (preferred) cluster dims", refused[2][1])

    def test_required_cluster_refuses_every_geometry(self):
        la = self.launch
        required = (
            "function's required cluster (cuFuncSetAttribute REQUIRED_CLUSTER) is"
        )
        got = self.variants(la([1, 1, 1], [2, 1, 1], [4, 1, 1], required=[2, 1, 1]))
        self.assertEqual([(n, g) for n, g, _ in got],
                         [("s", None), ("s@cluster2x1x1", (2, 1, 1))])  # fmt: skip
        for _n, _g, (kind, msg) in got:
            self.assertEqual(kind, "gap")
            self.assertIn(required, msg)
        regular, refused = self.variants(
            la([1, 1, 1], [2, 1, 1], [4, 1, 1], required=[2, 1, 1]),
            la([1, 1, 1], [4, 1, 1], [4, 1, 1], required=[2, 1, 1]),
        )
        self.assertIn(required, regular[2][1])
        self.assertEqual(refused[0], "s@cluster")
        self.assertIn("differ in their (preferred) cluster dims", refused[2][1])


class TtgirProbe(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp)
        fixture("probe_tlx.ptx", self.tmp)
        self.dump = fixture("probe_tlx.dump.json", self.tmp)
        self.case = json.loads((SKILL / "tests/e2e/cases/probe_tlx.json").read_text())

    def test_rawptx_determinism(self):
        from ...frontend.rawptx import assemble

        # Give the probe's pointer the resolution recorded by raw PTX.
        dump = json.loads(self.dump.read_text())
        key = dump["inputs"][0]["launches"][0]["spec"]
        for _, launch in ttgir_to_kir._launches(dump, key):
            launch["launch"]["params"][0]["resolved"] = {"tensor": "x_ptr", "elem_off": 0}  # fmt: skip
        for enabled in (False, True):
            case = dict(self.case, determinism=enabled)
            with (
                self.subTest(enabled=enabled),
                mock.patch.object(T, "_locs", assemble._locs),
                mock.patch.object(T.nondet, "analyze", wraps=T.nondet.analyze) as analyze,
            ):  # fmt: skip
                doc = assemble.build_ptx(self.tmp, dump, key, case)
                self.assertEqual("P2-3" in kir.labels(doc), enabled)
                self.assertEqual(analyze.called, enabled)

    def test_kir(self):
        with mock.patch.dict(os.environ, PTX_MODE):
            results = ttgir_to_kir.translate(self.dump, self.case)
        inputs = {}
        for key, k in results.items():
            self.assertIsInstance(k, dict, f"{key}: {k}")
            self.assertEqual(kir.validate(k), [])
            self.assertEqual(json.loads((self.tmp / f"{key}.kir.json").read_text()), k)
            self.assertEqual(
                (k["ir"], k["kernel"], k["target"]), ("ptx", "probe", "sm_100")
            )
            self.assertEqual([(r["name"], r["warps"], r["threads_per_issue"]) for r in k["roles"]],
                             [("default", 4, 1), ("partition0", 1, 1)])  # fmt: skip
            self.assertEqual(
                [(b["name"], b["count"]["v"], b["num"]["v"]) for b in k["barriers"]],
                [("bars", 1, 1)],  # the alloc_barriers assignment target
            )
            self.assertEqual(
                [(t["name"], t["role"]) for t in k["tensors"]], [("x_ptr", "output")]
            )
            self.assertEqual(
                {p["name"] for p in k["params"]},
                {"n", "x_ptr.shape.0", "x_ptr.stride.0"},
            )
            evs = [e for r in k["roles"] for e in events(r["body"])]
            self.assertEqual(  # partition0's wait_reach (KIR change 37) starts its body
                [e["ev"] for e in evs],
                ["bar_init", "gload", "gstore", "arrive", "wait_reach", "wait"],
            )
            self.assertTrue(
                all(e["loc"].startswith("fbcode/lkv_e2e_probe_tlx.py:") for e in evs)
            )
            for inp in k["case"]["inputs"]:
                inputs[inp["name"]] = (inp["grid"][0], inp["params"])
        self.assertEqual(
            {n: (g, p["n"], p["x_ptr.shape.0"]) for n, (g, p) in inputs.items()},
            {"aligned": (2, 256, 256), "empty": (0, 0, 0), "partial": (3, 300, 300),
             "partial_floor": (2, 300, 300), "below_block": (1, 100, 100),
             "below_block_floor": (0, 100, 100)},
        )  # fmt: skip

    def test_preferred_without_regular_cluster(self):
        """A preferred cluster beside no regular one (cluster dims 1 x 1 x 1, no
        REQUIRED_CLUSTER): CUDA uses it only with one, so no all-preferred KIR is written,
        each specialization has the refused `<spec>@cluster` (a gap) and keeps its
        regular KIR."""
        dump = json.loads(self.dump.read_text())
        for inp in dump["inputs"]:
            for la in inp["launches"]:
                la["launch"]["attrs"]["preferred_cluster"] = [2, 1, 1]
        self.dump.write_text(json.dumps(dump))
        with mock.patch.dict(os.environ, PTX_MODE):
            got = ttgir_to_kir.translate(self.dump, self.case)
        self.assertEqual(list(got), ["1691f771b8a0", "1691f771b8a0@cluster",
                                     "6614c8dcb51d", "6614c8dcb51d@cluster"])  # fmt: skip
        for key in ("1691f771b8a0", "6614c8dcb51d"):
            self.assertIsInstance(got[key], dict)
            e = got[key + "@cluster"]
            self.assertIsInstance(e, ttgir_to_kir.KirError)
            self.assertEqual(ttgir_to_kir.failure_kind(e), "gap")
            self.assertIn("(2, 1, 1) without a regular cluster", str(e))
        self.assertEqual(list(self.tmp.glob("*@*.kir.json")), [])

    def test_preferred_geometry_two_launches(self):
        """An input with several launches of one specialization and a preferred cluster:
        the all-preferred KIR names them as the regular KIR does, `<input>#<i>` by their
        order in the input (the other specialization, a grid of whose launches the
        preferred dims do not divide, has the refused `<spec>@cluster` instead),
        and every KIR translates (a copy with the preferred dims used to be looked up by
        equality, a ValueError that stopped the whole translation); the P0-6 KIRs too."""
        dump = json.loads(self.dump.read_text())
        for inp in dump["inputs"]:
            for la in inp["launches"]:
                la["launch"]["attrs"]["preferred_cluster"] = [2, 1, 1]
                la["launch"]["attrs"]["func_attributes"] = {
                    "required_cluster": [1, 1, 1]
                }
        (inp,) = [i for i in dump["inputs"] if i["name"] == "aligned"]
        for grid, index in (([4, 1, 1], 6), ([2, 1, 1], 7)):
            la = json.loads(json.dumps(inp["launches"][0]))
            la["index"], la["grid"], la["launch"]["grid"] = index, grid, grid
            inp["launches"].append(la)
        self.dump.write_text(json.dumps(dump))
        with mock.patch.dict(os.environ, PTX_MODE):
            got = ttgir_to_kir.translate(self.dump, self.case)
        self.assertEqual(list(got), ["1691f771b8a0", "1691f771b8a0@cluster2x1x1",
                                     "6614c8dcb51d", "6614c8dcb51d@cluster"])  # fmt: skip
        e = got["6614c8dcb51d@cluster"]
        self.assertIn("do not divide the grid of input(s) below_block, partial", str(e))
        for name, k in got.items():
            if k is not e:
                self.assertIsInstance(k, dict, f"{name}: {k}")
                self.assertEqual(kir.validate(k), [], name)
        self.assertEqual(
            [i["name"] for i in got["1691f771b8a0"]["case"]["inputs"]],
            ["aligned#0", "aligned#1", "aligned#2", "empty"],
        )  # fmt: skip
        self.assertEqual(
            [i["name"] for i in got["1691f771b8a0@cluster2x1x1"]["case"]["inputs"]],
            ["aligned#0", "aligned#1", "aligned#2", "empty"],
        )
        nb = ttgir_to_kir.translate_nb(self.dump, self.case)  # the P0-6 KIRs alike
        self.assertEqual(list(nb), list(got))
        self.assertEqual(str(nb.pop("6614c8dcb51d@cluster")), str(e))
        for name, k in nb.items():
            self.assertIsInstance(k, dict, f"{name}: {k}")
            self.assertEqual([i["name"] for i in k["case"]["inputs"]],
                             [i["name"] for i in got[name]["case"]["inputs"]])  # fmt: skip

    def test_nb_parallel(self):
        """translate_nb's forked workers (--jobs) give the sequential results: the same
        P0-6 KIRs, files and order."""
        seq = ttgir_to_kir.translate_nb(self.dump, self.case)
        files = {k: (self.tmp / f"{k}.nb.json").read_bytes() for k in seq}
        for f in self.tmp.glob("*.nb.json"):
            f.unlink()
        par = ttgir_to_kir.translate_nb(self.dump, self.case, jobs=2)
        self.assertEqual(list(par), list(seq))
        self.assertEqual(par, seq)
        self.assertTrue(all(isinstance(k, dict) for k in par.values()), par)
        self.assertEqual(
            {k: (self.tmp / f"{k}.nb.json").read_bytes() for k in par}, files
        )

    def test_nb_preferred_geometry(self):
        """A launch with a preferred cluster gets a second P0-6 KIR per specialization,
        `<spec>@cluster<dims>`, in the all-preferred geometry (its cluster dims), next to
        the regular one, which does not change; a specialization with a launch whose grid
        the preferred dims do not divide has the refused `<spec>@cluster` instead."""
        regular = ttgir_to_kir.translate_nb(self.dump, self.case)
        dump = json.loads(self.dump.read_text())
        for inp in dump["inputs"]:
            for la in inp["launches"]:
                la["launch"]["attrs"]["preferred_cluster"] = [2, 1, 1]
                la["launch"]["attrs"]["func_attributes"] = {
                    "required_cluster": [1, 1, 1]
                }
        self.dump.write_text(json.dumps(dump))
        got = ttgir_to_kir.translate_nb(self.dump, self.case, jobs=2)
        names = ["1691f771b8a0", "1691f771b8a0@cluster2x1x1",
                 "6614c8dcb51d", "6614c8dcb51d@cluster"]  # fmt: skip
        self.assertEqual(list(got), names)
        for key in regular:
            self.assertEqual(got[key], regular[key])
        e = got["6614c8dcb51d@cluster"]
        self.assertEqual(ttgir_to_kir.failure_kind(e), "gap")
        self.assertIn("do not divide the grid of input(s) below_block, partial", str(e))
        self.assertEqual(list(self.tmp.glob("6614c8dcb51d@*.nb.json")), [])
        name = "1691f771b8a0@cluster2x1x1"
        k = got[name]
        self.assertEqual(kir.validate(k), [])
        self.assertEqual(json.loads((self.tmp / f"{name}.nb.json").read_text()), k)
        self.assertEqual(
            [c["v"] for c in k["cluster"]]
            if isinstance(k["cluster"][0], dict)
            else k["cluster"],
            [2, 1, 1],
        )
        self.assertEqual([i["name"] for i in k["case"]["inputs"]], ["aligned", "empty"])
        self.assertTrue(k["case"]["name"].endswith(name))

    def test_preferred_dims_disagree(self):
        """Launches of a specialization that disagree on the preferred cluster dims: its
        regular KIR is kept and written, and the all-preferred geometry is the refused
        variant `<spec>@cluster` (a gap, no dims known); the other specialization's
        geometries are unaffected. The P0-6 KIRs alike."""
        dump = json.loads(self.dump.read_text())
        for inp in dump["inputs"]:
            for la in inp["launches"]:
                pref = [4, 1, 1] if inp["name"] == "partial" else [2, 1, 1]
                la["launch"]["attrs"]["preferred_cluster"] = pref
                la["launch"]["attrs"]["func_attributes"] = {
                    "required_cluster": [1, 1, 1]
                }
        self.dump.write_text(json.dumps(dump))
        with mock.patch.dict(os.environ, PTX_MODE):
            got = ttgir_to_kir.translate(self.dump, self.case)
        self.assertEqual(list(got), ["1691f771b8a0", "1691f771b8a0@cluster2x1x1",
                                     "6614c8dcb51d", "6614c8dcb51d@cluster"])  # fmt: skip
        k = got["6614c8dcb51d"]
        self.assertIsInstance(k, dict)
        self.assertEqual(
            json.loads((self.tmp / "6614c8dcb51d.kir.json").read_text()), k
        )
        e = got["6614c8dcb51d@cluster"]
        self.assertIsInstance(e, ttgir_to_kir.KirError)
        self.assertEqual(ttgir_to_kir.failure_kind(e), "gap")
        self.assertIn("differ in their (preferred) cluster dims", str(e))
        self.assertEqual(list(self.tmp.glob("6614c8dcb51d@*.kir.json")), [])
        nb = ttgir_to_kir.translate_nb(self.dump, self.case)  # the P0-6 KIRs alike
        self.assertEqual(list(nb), list(got))
        self.assertIsInstance(nb["6614c8dcb51d"], dict)
        self.assertEqual(str(nb["6614c8dcb51d@cluster"]), str(e))

    def test_nb_required_cluster(self):
        """A launch whose function's required cluster differs from its cluster dims
        refuses the P0-6 KIR too (gap), with the P0 KIR's reason: neither checks a
        geometry that may not be the one that runs."""
        dump = json.loads(self.dump.read_text())
        for inp in dump["inputs"]:
            for la in inp["launches"]:
                la["launch"]["attrs"]["func_attributes"] = {
                    "required_cluster": [2, 1, 1]
                }
        self.dump.write_text(json.dumps(dump))
        with mock.patch.dict(os.environ, PTX_MODE):
            p0 = ttgir_to_kir.translate(self.dump, self.case)
        got = ttgir_to_kir.translate_nb(self.dump, self.case)
        self.assertEqual(list(got), list(p0))
        for key, e in got.items():
            self.assertIsInstance(e, ttgir_to_kir.KirError, key)
            self.assertEqual(ttgir_to_kir.failure_kind(e), "gap")
            self.assertIn("function's required cluster", str(e))
            self.assertEqual(str(e), str(p0[key]))
        self.assertEqual(list(self.tmp.glob("*.nb.json")), [])

    def test_required_cluster_in_every_pass(self):
        """A launch whose function's required cluster differs from its cluster dims
        refuses each geometry of its specialization, the same variants with the same
        reasons in the P0, P0-6 and P1-2 passes (a refused `<spec>@cluster` keeps its
        own); no KIR is written."""
        dump = json.loads(self.dump.read_text())
        for inp in dump["inputs"]:
            for la in inp["launches"]:
                la["launch"]["attrs"]["preferred_cluster"] = [2, 1, 1]
                la["launch"]["attrs"]["func_attributes"] = {
                    "required_cluster": [2, 1, 1]
                }
        self.dump.write_text(json.dumps(dump))
        with mock.patch.dict(os.environ, PTX_MODE):
            p0 = ttgir_to_kir.translate(self.dump, self.case)
        nb = ttgir_to_kir.translate_nb(self.dump, self.case)
        p1 = ttgir_to_kir.translate_p1(self.dump, self.case)
        self.assertEqual(list(p0), ["1691f771b8a0", "1691f771b8a0@cluster2x1x1",
                                    "6614c8dcb51d", "6614c8dcb51d@cluster"])  # fmt: skip
        for got in (p0, nb, p1):
            self.assertEqual({k: (ttgir_to_kir.failure_kind(e), str(e)) for k, e in got.items()},
                             {k: ("gap", str(e)) for k, e in p0.items()})  # fmt: skip
        for key, e in p0.items():
            want = (
                "do not divide the grid"
                if key == "6614c8dcb51d@cluster"
                else "function's required cluster"
            )
            self.assertIn(want, str(e))
        kirs = [p for s in ("kir", "nb", "p1") for p in self.tmp.glob(f"*.{s}.json")]
        self.assertEqual(kirs, [])

    def test_tasks_in_forked_processes(self):
        """to_kir's tasks (P0, P0-6 and P1 of every specialization) in forked processes
        (--jobs) give the sequential results: the same exit status, log lines, files and
        report.json; the lines in task order, the P0 ones, then the P0-6 and the P1
        ones."""
        case = SKILL / "tests/e2e/cases/probe_tlx.json"

        def to_kir(jobs: int):
            for f in self.tmp.glob("*.*.json"):
                if f.name.endswith((".kir.json", ".nb.json", ".p1.json")):
                    f.unlink()
            err = io.StringIO()
            argv = [
                "to_kir",
                "--dump",
                str(self.dump),
                "--case",
                str(case),
                "--jobs",
                str(jobs),
            ]
            with (
                mock.patch.dict(os.environ, {**PTX_MODE, "LKV_P1": "1"}),
                mock.patch.object(sys, "argv", argv),
                contextlib.redirect_stderr(err),
                self.assertRaises(SystemExit) as stop,
            ):
                ttgir_to_kir.main()
            files = {f.name: f.read_bytes() for f in sorted(self.tmp.glob("*.json"))
                     if f.name.endswith((".kir.json", ".nb.json", ".p1.json"))
                     or f.name == "report.json"}  # fmt: skip
            return stop.exception.code, err.getvalue().splitlines(), files

        seq = to_kir(1)
        self.assertEqual(to_kir(3), seq)
        code, lines, files = seq
        self.assertEqual(code, 0)
        self.assertEqual(lines[0], "[to_kir] LKV_FRONTEND=ptx: translating the PTX")
        self.assertEqual(
            [x.split(": ", 1)[1].split(" ")[0] for x in lines[1:]],
            [
                "1691f771b8a0.kir.json",
                "6614c8dcb51d.kir.json",
                "P0-6",
                "P0-6",
                "P1-1",
                "P1-2",
                "P1-3",
                "P1-1",
                "P1-2",
                "P1-3",
            ],
        )
        self.assertTrue(
            lines[-1].endswith(f": P1-3 not_applicable: {p1specs.NONE['P1-3']}")
        )
        self.assertEqual(len(files), 5)  # the P0 and P0-6 KIRs, report.json
        not_applicable = [
            {"status": "not_applicable", "specs": ["P1-1"],
             "error": "the kernel allocates and accesses no tensor memory"},
            {"status": "not_applicable", "specs": ["P1-2"],
             "error": "the kernel has no bulk async store"},
            NO_ASYNC,
        ]  # fmt: skip
        self.assertEqual(
            json.loads(files["report.json"]),
            [{"variant": k, "kernel": "probe", "inputs": inputs,
              "kir": str(self.tmp / f"{k}.kir.json"),
              "nb": {"status": "checked", "kir": str(self.tmp / f"{k}.nb.json")},
              "p1": not_applicable}
             for k, inputs in (("1691f771b8a0", ["aligned", "empty"]),
                               ("6614c8dcb51d", ["partial", "partial_floor", "below_block",
                                                 "below_block_floor"]))],
        )  # fmt: skip

    def test_p1_without_a_bulk_store_before_any_translation(self):
        """A kernel without tcgen05 instructions and bulk stores has no P1 KIR, decided
        on its parsed PTX before it is translated, so also where the translation would
        fail (that used to be P1-2 refused or error instead of not applicable)."""

        def translate(*args, **kw):
            raise AssertionError("translated")

        with mock.patch.object(T, "translate", translate):
            got = ttgir_to_kir.translate_p1(self.dump, self.case)
        self.assertEqual(got, {"1691f771b8a0": None, "6614c8dcb51d": None})

    def test_p1_of_either_spec(self):
        """A kernel with a tcgen05 instruction or a bulk store (either P1 spec's subject)
        goes through the P1 pass; its P1 KIR has the top-level fields of the specs the
        Facts decide (translate.p1_top: `tmem` for P1-1, `p1` and `cta_threads` with
        P1-2). A stand-in P1 pass decides both on the Facts of a P1 pass of the probe."""
        ptx = self.tmp / "probe_tlx.ptx"
        text, real = ptx.read_text(), T.translate
        at = "\tmov.b32 \t%r14, global_smem;\n"  # in the default's code
        fence = "\ttcgen05.fence::before_thread_sync;\n"
        tmem = {"cols": 128, "base": "relative"}

        def translate_p1(_text, entry, records, pol, module=None):
            f = real(
                text.replace(at, at + fence), entry, records, {**pol, "p1": ["P1-1"]}
            )
            f.tmem, f.p1, f.cta_threads = tmem, ["P1-1", "P1-2"], math.prod(f.block)
            return f, {"P1-1": ("kir", ""), "P1-2": ("kir", "")}

        store = "\tcp.async.bulk.global.shared::cta.bulk_group [%rd1], [%r14], 16;\n"
        for extra in (fence, store):
            ptx.write_text(text.replace(at, at + extra))
            with (
                self.subTest(extra=extra),
                mock.patch.dict(os.environ, PTX_MODE),
                mock.patch.object(T, "translate_p1", translate_p1),
            ):
                got = ttgir_to_kir.translate_p1(self.dump, self.case)
                self.assertEqual(list(got), ["1691f771b8a0", "6614c8dcb51d"])
                for k in got.values():
                    self.assertIsInstance(k, dict)
                    self.assertEqual(kir.validate(k), [])
                    self.assertEqual((k["tmem"], k["p1"], k["cta_threads"]),
                                     (tmem, ["P1-1", "P1-2"], 256))  # fmt: skip

    def test_ptx_parsed_once_per_task(self):
        """Each P0 and P0-6 KIR parses its PTX once: the core translates the parsed module
        (it used to parse it again)."""
        real, texts = parse.parse, []

        def counted(text, *args, **kw):
            texts.append(text)
            return real(text, *args, **kw)

        with (
            mock.patch.dict(os.environ, PTX_MODE),
            mock.patch.object(parse, "parse", counted),
        ):
            p0 = ttgir_to_kir.translate(self.dump, self.case)
            nb = ttgir_to_kir.translate_nb(self.dump, self.case)
        self.assertTrue(all(isinstance(k, dict) for k in [*p0.values(), *nb.values()]))
        self.assertEqual(len(texts), 4)

    def test_ptx_parsed_once_per_task_with_gsync(self):
        """With the case's `gsync` too: gsync.py's census and every round of the
        translation read the task's parsed module (each parsed the PTX again); the probe
        has no sync tensor, so its KIRs are those without `gsync`."""
        real, texts = parse.parse, []

        def counted(text, *args, **kw):
            texts.append(text)
            return real(text, *args, **kw)

        with mock.patch.dict(os.environ, PTX_MODE):
            want = ttgir_to_kir.translate(self.dump, self.case)
            with mock.patch.object(parse, "parse", counted):
                got = ttgir_to_kir.translate(self.dump, {**self.case, "gsync": True})
        self.assertEqual(got, want)
        self.assertTrue(all(isinstance(k, dict) for k in got.values()))
        self.assertEqual(len(texts), 2)

    def test_nb_metadata_checked_before_the_pass(self):
        """A 1-D tensor with recorded contents that a launch cannot hold as metadata
        (_metadata_problem: here it shares storage with a written tensor, itself) is left
        out of the barrier pass's metadata before the pass, which runs once per P0-6 KIR
        (it used to run again for each tensor _input rejected), with the write set it
        would compute itself (nb_written)."""
        dump = json.loads(self.dump.read_text())
        for inp in dump["inputs"]:
            for la in inp["launches"]:
                la["args"]["x_ptr"]["values"] = [0] * la["args"]["x_ptr"]["shape"][0]
        self.dump.write_text(json.dumps(dump))
        real, pols = nbar.translate, []

        def spy(text, entry, records, pol, module=None):
            pols.append(pol)
            self.assertIsNotNone(module)
            return real(text, entry, records, pol, module)

        with mock.patch.object(nbar, "translate", spy):
            got = ttgir_to_kir.translate_nb(self.dump, self.case)
        self.assertTrue(all(isinstance(k, dict) for k in got.values()), got)
        self.assertEqual([(p["nb_meta"], p["nb_written"]) for p in pols],
                         [(frozenset(), ["x_ptr"])] * 2)  # fmt: skip

    def test_nb_write_set_from_the_p0_translation(self):
        """Where nbar.writes cannot tell the write set (here mocked unknown: a store
        through a pointer read back from shared memory is one), the P0 translation's
        event-based one stands for it (to_kir.p0_written), and the metadata checks are
        made with it; where that translation refuses too, the write set stays unknown,
        which makes no tensor metadata."""
        dump = json.loads(self.dump.read_text())
        for inp in dump["inputs"]:
            for la in inp["launches"]:
                la["args"]["x_ptr"]["values"] = [0] * la["args"]["x_ptr"]["shape"][0]
        self.dump.write_text(json.dumps(dump))
        real, pols = nbar.translate, []

        def spy(text, entry, records, pol, module=None):
            pols.append(pol)
            return real(text, entry, records, pol, module)

        with mock.patch.object(nbar, "translate", spy), \
                mock.patch.object(nbar, "writes", lambda *a, **kw: None):  # fmt: skip
            got = ttgir_to_kir.translate_nb(self.dump, self.case)
        self.assertTrue(all(isinstance(k, dict) for k in got.values()), got)
        self.assertEqual([(p["nb_meta"], p["nb_written"]) for p in pols],
                         [(frozenset(), ["x_ptr"])] * 2)  # fmt: skip
        pols.clear()

        def refused(*a, **kw):
            raise ttgir_to_kir.KirError("refused")

        with mock.patch.object(nbar, "translate", spy), \
                mock.patch.object(nbar, "writes", lambda *a, **kw: None), \
                mock.patch.object(ttgir_to_kir, "build_ptx", refused):  # fmt: skip
            ttgir_to_kir.translate_nb(self.dump, self.case)
        self.assertEqual([p["nb_written"] for p in pols], [None] * 2)

    def test_nb_metadata_contents_given_by_the_case(self):
        """A tensor whose contents the case gives (`metadata_contents`: an earlier launch
        writes them, so the recorded ones are stale) is not checked for the inputs it
        gives them for, as _input does not check it: it stays in the barrier pass's
        metadata where _metadata_problem would leave it out (the test above), and is
        checked for the other inputs."""
        dump = json.loads(self.dump.read_text())
        for inp in dump["inputs"]:
            for la in inp["launches"]:
                la["args"]["x_ptr"]["values"] = [0] * la["args"]["x_ptr"]["shape"][0]
        self.dump.write_text(json.dumps(dump))
        real, pols = nbar.translate, []

        def spy(text, entry, records, pol, module=None):
            pols.append(pol)
            return real(text, entry, records, pol, module)

        # `partial` gives them, the other inputs of its specialization do not
        one = {**self.case, "inputs": [{**i, "metadata_contents": {"x_ptr": []}}
                                       if i["name"] == "partial" else i
                                       for i in self.case["inputs"]]}  # fmt: skip
        with mock.patch.object(nbar, "translate", spy):
            every = ttgir_to_kir.translate_nb(
                self.dump, {**self.case, "metadata_contents": {"x_ptr": []}}
            )
            some = ttgir_to_kir.translate_nb(self.dump, one)
        self.assertTrue(
            all(isinstance(k, dict) for k in [*every.values(), *some.values()])
        )
        self.assertEqual([p["nb_meta"] for p in pols],
                         [frozenset({"x_ptr"})] * 2 + [frozenset()] * 2)  # fmt: skip

    def test_nb_metadata_contents_given_without_records(self):
        """A tensor the dump recorded no contents of (a float tensor's never are) is a
        metadata tensor of the barrier pass where the case gives its contents for every
        input of the specialization, and is not where it gives them for some only."""
        dump = json.loads(self.dump.read_text())
        for inp in dump["inputs"]:
            for la in inp["launches"]:
                la["args"]["x_ptr"].pop("values", None)
        self.dump.write_text(json.dumps(dump))
        real, pols = nbar.translate, []

        def spy(text, entry, records, pol, module=None):
            pols.append(pol)
            return real(text, entry, records, pol, module)

        one = {**self.case, "inputs": [{**i, "metadata_contents": {"x_ptr": []}}
                                       if i["name"] == "partial" else i
                                       for i in self.case["inputs"]]}  # fmt: skip
        with mock.patch.object(nbar, "translate", spy):
            ttgir_to_kir.translate_nb(
                self.dump, {**self.case, "metadata_contents": {"x_ptr": []}}
            )
            ttgir_to_kir.translate_nb(self.dump, one)
        self.assertEqual([p["nb_meta"] for p in pols],
                         [frozenset({"x_ptr"})] * 2 + [frozenset()] * 2)  # fmt: skip

    def test_nb_write_set_plain_tensors_from_given_contents(self):
        """The P0-6 write set's plain tensors (translate.plain_tensors): a stale tensor is
        not plain, unless the case gives its contents (metadata_contents, trusted as in the
        P0 translation), which are then judged instead of the recorded ones."""
        dump = json.loads(self.dump.read_text())
        for inp in dump["inputs"]:
            for la in inp["launches"]:
                la["args"]["x_ptr"]["values"] = [0] * la["args"]["x_ptr"]["shape"][0]
                la["stale"] = {"x_ptr": [{"launch": 0, "kernel": "w", "param": "out"}]}
        self.dump.write_text(json.dumps(dump))
        real, plains = nbar.writes, []

        def spy(text, entry, params, module=None, plain=frozenset()):
            plains.append(plain)
            return real(text, entry, params, module, plain)

        with mock.patch.object(nbar, "writes", spy):
            ttgir_to_kir.translate_nb(self.dump, self.case)
            ttgir_to_kir.translate_nb(
                self.dump, {**self.case, "metadata_contents": {"x_ptr": [3, 1]}}
            )
        self.assertEqual(plains, [frozenset()] * 2 + [frozenset({"x_ptr"})] * 2)

    def test_flatten_metadata(self):
        """A contiguous multi-dim metadata tensor at storage offset 0 is seen as the 1-D
        tensor of its elements; others are left as they are."""

        def rec(shape, strides, off=0):
            return {"kind": "tensor", "shape": shape, "strides": strides,
                    "storage_offset": off}  # fmt: skip

        args = {"t": rec([3, 2], [2, 1]), "col": rec([3, 2], [1, 3]),
                "view": rec([3, 2], [2, 1], off=4), "one": rec([5], [1]),
                "bcast": rec([1, 4], [9, 1])}  # fmt: skip
        launches = [({"name": "i"}, {"args": args})]
        ttgir_to_kir._flatten_metadata(launches, set(args))
        self.assertEqual({n: (a["shape"], a["strides"]) for n, a in args.items()},
                         {"t": ([6], [1]), "col": ([3, 2], [1, 3]), "view": ([3, 2], [2, 1]),
                          "one": ([5], [1]), "bcast": ([1, 4], [9, 1])})  # fmt: skip


class MetadataProblems(unittest.TestCase):
    """_metadata_problem: why a launch's tensor cannot be a metadata tensor, with the
    message _input raises after the input's name (build_nb asks it before the pass)."""

    REC = {"kind": "tensor", "shape": [4], "strides": [1], "storage_offset": 0,
           "storage": [0, 16], "values": [0, 1, 2, 3]}  # fmt: skip
    OUT = {"kind": "tensor", "shape": [4], "strides": [1], "storage_offset": 0,
           "storage": [64, 80]}  # fmt: skip

    def problem(self, written=("o",), stale=None, **rec):
        launch = {
            "args": {"m": {**self.REC, **rec}, "o": self.OUT},
            "stale": stale or {},
        }
        return ttgir_to_kir._metadata_problem("m", launch, set(written))

    def test_problems(self):
        self.assertIsNone(self.problem())
        # a view: its recorded contents are its elements, read from its data pointer
        self.assertIsNone(self.problem(storage_offset=3))
        self.assertIn("metadata tensor m has strides [2]",
                      self.problem(storage_offset=3, strides=[2]))  # fmt: skip
        self.assertIn("shares storage with o",
                      self.problem(storage_offset=3, storage=[60, 76]))  # fmt: skip
        self.assertIn("metadata tensor m has strides [2]", self.problem(strides=[2]))
        writer = [{"launch": 0, "kernel": "w", "param": "out"}]
        self.assertIn("metadata tensor m may hold data that launch 0 of w (argument out)",
                      self.problem(stale={"m": writer}))  # fmt: skip
        self.assertEqual(self.problem(storage=[60, 76]),
                         "metadata tensor m shares storage with o, which the analyzed kernel writes")  # fmt: skip
        self.assertIsNone(self.problem(written=(), storage=[60, 76]))
        rec = dict(self.REC)
        del rec["values"]
        launch = {"args": {"m": rec, "o": self.OUT}, "stale": {}}
        self.assertEqual(ttgir_to_kir._metadata_problem("m", launch, set()),
                         "metadata tensor m contents were not recorded")  # fmt: skip


class TtgirP1Geometry(unittest.TestCase):
    """translate_p1: with a preferred cluster geometry also the all-preferred P1 KIR,
    `<spec>@cluster<dims>.p1.json` (as translate's P0 KIRs)."""

    # what to_kir's summary of a KIR reads, for a stand-in build_ptx's KIR
    BARE = {"roles": [], "tensors": [], "barriers": [], "case": {"inputs": []}}
    # a stand-in build_ptx's P1 results: P1-2 decided, P1-1 with nothing to check
    RESULTS = {
        "P1-1": ("none", "the kernel allocates and accesses no tensor memory"),
        "P1-2": ("kir", ""),
    }

    def test_p1_kir_per_geometry(self):
        tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, tmp)
        rec = {"cluster": [2, 1, 1], "grid": [8, 1, 1],
               "attrs": {"preferred_cluster": [4, 1, 1]}}  # fmt: skip
        dump = {"specs": {"s": {}},
                "inputs": [{"name": "i", "launches": [{"spec": "s", "launch": rec}]}]}  # fmt: skip
        (tmp / "dump.json").write_text(json.dumps(dump))
        calls = []

        def build(where, d, key, case, geometry=None, p1=False):
            calls.append((key, geometry, p1))
            return {"p1": ["P1-2"], "geometry": geometry, **self.BARE}, self.RESULTS

        with (
            mock.patch.object(ttgir_to_kir, "build_ptx", build),
            mock.patch.object(ttgir_to_kir.kir_contract, "validate", lambda k: []),
        ):
            results = ttgir_to_kir.translate_p1(tmp / "dump.json", {})
        self.assertEqual(calls, [("s", None, True), ("s", (4, 1, 1), True)])
        self.assertEqual(sorted(results), ["s", "s@cluster4x1x1"])
        written = json.loads((tmp / "s@cluster4x1x1.p1.json").read_text())
        self.assertEqual(written["geometry"], [4, 1, 1])

    def test_p1_preferred_dims_disagree(self):
        # launches that disagree on the preferred dims: the regular P1 KIR is checked and
        # the all-preferred one is a refused entry, `<spec>@cluster` (gap), as P0's is
        tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, tmp)
        recs = [{"cluster": [2, 1, 1], "grid": [8, 1, 1], "attrs": {"preferred_cluster": p}}
                for p in ([4, 1, 1], [8, 1, 1])]  # fmt: skip
        dump = {"specs": {"s": {}},
                "inputs": [{"name": f"i{k}", "launches": [{"spec": "s", "launch": r}]}
                           for k, r in enumerate(recs)]}  # fmt: skip
        (tmp / "dump.json").write_text(json.dumps(dump))
        calls = []

        def build(where, d, key, case, geometry=None, p1=False):
            calls.append((key, geometry, p1))
            return {"p1": ["P1-2"], "geometry": geometry, **self.BARE}, self.RESULTS

        with (
            mock.patch.object(ttgir_to_kir, "build_ptx", build),
            mock.patch.object(ttgir_to_kir.kir_contract, "validate", lambda k: []),
        ):
            results = ttgir_to_kir.translate_p1(tmp / "dump.json", {})
        self.assertEqual(calls, [("s", None, True)])
        self.assertEqual(list(results), ["s", "s@cluster"])
        self.assertEqual(results["s"], {"p1": ["P1-2"], "geometry": None, **self.BARE})
        e = results["s@cluster"]
        self.assertIsInstance(e, ttgir_to_kir.KirError)
        self.assertEqual(ttgir_to_kir.failure_kind(e), "gap")
        self.assertIn("differ", str(e))
        self.assertEqual(sorted(p.name for p in tmp.glob("*.p1.json")), ["s.p1.json"])


class TtgirPassGeometries(unittest.TestCase):
    """The P0 translation checks the variants geometries decides, as P0-6 and P1-2 do: the
    all-preferred KIR also where the regular one does not translate (translate gives back
    the exception that stopped it, of its class)."""

    def test_all_preferred_kir_without_the_regular_one(self):
        tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, tmp)
        rec = {"cluster": [2, 1, 1], "grid": [8, 1, 1],
               "attrs": {"preferred_cluster": [4, 1, 1]}}  # fmt: skip
        dump = {"specs": {"s": {}},
                "inputs": [{"name": "i", "launches": [{"spec": "s", "launch": rec}]}]}  # fmt: skip
        (tmp / "dump.json").write_text(json.dumps(dump))

        def build(where, d, key, case, geometry=None, p1=False):
            if geometry is None:
                raise SliceError("a construct of the regular geometry")
            return {"geometry": geometry, **TtgirP1Geometry.BARE}

        with (
            mock.patch.dict(os.environ, PTX_MODE),
            mock.patch.object(ttgir_to_kir, "build_ptx", build),
            mock.patch.object(ttgir_to_kir.kir_contract, "validate", lambda k: []),
        ):
            got = ttgir_to_kir.translate(tmp / "dump.json", {})
        self.assertEqual(list(got), ["s", "s@cluster4x1x1"])
        self.assertIsInstance(got["s"], SliceError)
        self.assertEqual(str(got["s"]), "a construct of the regular geometry")
        self.assertEqual(ttgir_to_kir.failure_kind(got["s"]), "gap")
        self.assertEqual(got["s@cluster4x1x1"]["geometry"], [4, 1, 1])


class TtgirReport(unittest.TestCase):
    """to_kir's report.json (Report), what lkv.py reads: one entry per variant in spec
    order (each specialization's regular variant first) with the inputs of its
    specialization and every pass's result; written before the first task with every
    result still to come an error, so a to_kir that stops leaves the results it logged;
    in the legacy translation, P1-2 not checked on its P0 variants (it has no P1 pass)."""

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp)
        rec = {"cluster": [2, 1, 1], "grid": [8, 1, 1],
               "attrs": {"preferred_cluster": [4, 1, 1]}}  # fmt: skip
        self.dump = self.tmp / "dump.json"
        self.dump.write_text(json.dumps({
            "kernel": "k", "specs": {"t": {"ttgir": "t.ttgir"}, "s": {"ttgir": "s.ttgir"}},
            "inputs": [{"name": "a", "launches": [{"spec": "s", "launch": rec},
                                                  {"spec": "t", "launch": {}}]},
                       {"name": "b", "launches": [{"spec": "s", "launch": rec}]},
                       {"name": "r", "host_error": "rejected", "launches": []}]}))  # fmt: skip
        for key in ("s", "t"):
            (self.tmp / f"{key}.ttgir").write_text("")
        (self.tmp / "case.json").write_text("{}")

    def to_kir(self, env, stop=None):
        """to_kir's main on the dump with stand-in translations (the P0-6 KIR of
        s@cluster4x1x1 refused, no bulk store in t); `stop`: the task at which to_kir
        stops. report.json."""

        def kir(where, dump, key, case, geometry=None, p1=False):
            if not p1:
                return dict(TtgirP1Geometry.BARE)
            if key == "t":
                return None, {
                    "P1-1": (
                        "none",
                        "the kernel allocates and accesses no tensor memory",
                    ),
                    "P1-2": ("none", "the kernel has no bulk async store"),
                }
            return dict(TtgirP1Geometry.BARE, p1=["P1-2"]), TtgirP1Geometry.RESULTS

        def nb(where, dump, key, case, geometry=None):
            if geometry:
                raise ttgir_to_kir.KirError("a refusal")
            return TtgirP1Geometry.BARE

        real, calls = ttgir_to_kir._task, []

        def task(*args):
            calls.append(args)
            if len(calls) == stop:
                raise KeyboardInterrupt
            return real(*args)

        argv = [
            "to_kir",
            "--dump",
            str(self.dump),
            "--case",
            str(self.tmp / "case.json"),
        ]
        with (
            mock.patch.dict(os.environ, env),
            mock.patch.object(sys, "argv", argv),
            mock.patch.object(ttgir_to_kir, "build_ptx", kir),
            mock.patch.object(
                ttgir_to_kir, "build", lambda t, d, key, case: kir(0, d, key, case)
            ),
            mock.patch.object(ttgir_to_kir, "build_nb", nb),
            mock.patch.object(ttgir_to_kir, "_task", task),
            mock.patch.object(ttgir_to_kir.kir_contract, "validate", lambda k: []),
            contextlib.redirect_stderr(io.StringIO()),
            self.assertRaises(KeyboardInterrupt if stop else SystemExit),
        ):
            ttgir_to_kir.main()
        return json.loads((self.tmp / "report.json").read_text())

    def kir(self, name, suffix=".kir.json"):
        return str(self.tmp / f"{name}{suffix}")

    def test_ptx(self):
        got = self.to_kir({"LKV_FRONTEND": "ptx", "LKV_P1": "1"})
        p1 = {"status": "checked", "kir": self.kir("s", ".p1.json"), "specs": ["P1-2"]}
        no_tmem = {
            "status": "not_applicable",
            "error": "the kernel allocates and accesses no tensor memory",
            "specs": ["P1-1"],
        }
        self.assertEqual(got, [
            {"variant": "t", "kernel": "k", "inputs": ["a"], "kir": self.kir("t"),
             "nb": {"status": "checked", "kir": self.kir("t", ".nb.json")},
             "p1": [no_tmem, {"status": "not_applicable", "error": "the kernel has no bulk async store",
                              "specs": ["P1-2"]}]},
            {"variant": "s", "kernel": "k", "inputs": ["a", "b"], "kir": self.kir("s"),
             "nb": {"status": "checked", "kir": self.kir("s", ".nb.json")}, "p1": [p1, no_tmem]},
            {"variant": "s@cluster4x1x1", "kernel": "k", "inputs": ["a", "b"],
             "kir": self.kir("s@cluster4x1x1"),
             "nb": {"status": "refused", "error": "a refusal"},
             "p1": [{**p1, "kir": self.kir("s@cluster4x1x1", ".p1.json")}, no_tmem]},
        ])  # fmt: skip
        # LKV_P1=0: no P1 results
        got = self.to_kir({"LKV_FRONTEND": "ptx", "LKV_P1": "0"})
        self.assertEqual([("p1" in e) for e in got], [False, False, False])

    def test_stopped(self):
        # stopped at the 4th task, the first P0-6 one: the 3 P0 results stay, the rest
        # are errors
        got = self.to_kir({"LKV_FRONTEND": "ptx", "LKV_P1": "1"}, stop=4)
        self.assertEqual([e.get("kir") for e in got],
                         [self.kir("t"), self.kir("s"), self.kir("s@cluster4x1x1")])  # fmt: skip
        for e in got:
            for pas, what in (("nb", "P0-6 pass"), ("p1", "P1 pass")):
                r = e[pas][0] if pas == "p1" else e[pas]
                self.assertEqual(r["status"], "error")
                self.assertEqual(r["error"],
                                 f"to_kir stopped before the {what} of this variant ended")  # fmt: skip
            self.assertEqual([r["specs"] for r in e["p1"]], [["P1-1", "P1-2", "P1-3"]])

    def test_legacy(self):
        # one geometry per P0 variant, the P1 specs not checked on them; the P0-6 pass
        # checks both
        got = self.to_kir({"LKV_FRONTEND": "legacy", "LKV_P1": "1"})
        not_checked = [{"status": "not_checked", "specs": ["P1-1", "P1-2", "P1-3"],
                        "error": "P1-1, P1-2 and P1-3 not checked: the legacy TTGIR "
                                 "translation has no P1 pass"}]  # fmt: skip
        self.assertEqual(
            [(e["variant"], e.get("kir"), e["nb"]["status"], e.get("p1")) for e in got],
            [("t", self.kir("t"), "checked", not_checked),
             ("s", self.kir("s"), "checked", not_checked),
             ("s@cluster4x1x1", None, "refused", None)],
        )  # fmt: skip
        self.assertNotIn("error", got[2])


class CuteProbe(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp)
        ptx = fixture("probe_cute.ptx", self.tmp)
        dump = json.loads(fixture("probe_cute.dump.json", self.tmp).read_text())
        for c in dump["compiles"]:
            c["ptx"]["file"] = str(ptx)
        (self.tmp / "dump.json").write_text(json.dumps(dump))

    def run_kir(self):
        with mock.patch.dict(os.environ, PTX_MODE):
            cute_to_kir.run(SKILL / "tests/e2e/cases/probe_cute.json", self.tmp)
        return json.loads((self.tmp / "kir/report.json").read_text())

    def test_kir(self):
        variant, host = self.run_kir()
        self.assertEqual(
            (variant["kernel"], variant["inputs"]), ("host", ["n128", "n100", "n0"])
        )
        self.assertEqual(variant["roles"], [["warps0_3", 4, 1]])
        self.assertEqual(variant["p1"], [
            {"status": "not_applicable", "error": "the kernel allocates and accesses no tensor memory", "specs": ["P1-1"]},
            {"status": "not_applicable", "error": "the kernel has no bulk async store", "specs": ["P1-2"]},
            NO_ASYNC,
        ])  # fmt: skip
        self.assertEqual((host["kernel"], host["inputs"]), ("(host)", ["n200"]))
        k = json.loads(Path(variant["kir"]).read_text())
        self.assertEqual(kir.validate(k), [])
        self.assertEqual((k["ir"], k["kernel"], k["target"]), ("ptx", "host", "sm_100"))
        self.assertEqual(
            [(t["name"], t["role"], t["metadata"]) for t in k["tensors"]],
            [("m", "output", False)],
        )
        self.assertEqual(
            [(i["name"], i["grid"], i["params"]["m_shape0"], i["params"]["m_stride0"],
              i["intended_writes"]) for i in k["case"]["inputs"]],
            [("n128", [1, 1, 1], 128, 1, {"m": "all"}), ("n100", [1, 1, 1], 100, 1, {"m": "all"}),
             ("n0", [1, 1, 1], 0, 1, {"m": "all"})],
        )  # fmt: skip
        evs = list(events(k["roles"][0]["body"]))
        self.assertEqual([e["ev"] for e in evs], ["gload", "gstore"])
        # DSL 4.4.2: lines only, the library line 847 (a float add) leaves no trace
        self.assertEqual({e["loc"] for e in evs}, {"lkv_e2e_probe_cute.py:23"})

    def test_preferred_cluster_refuses_p0_6(self):
        # a launch with a preferred cluster other than its cluster: the P0-6 KIR is
        # refused as the P0 one is (gap, the same reason), not checked in one geometry
        dump = json.loads((self.tmp / "dump.json").read_text())
        for inp in dump["inputs"]:
            for la in inp["launches"]:
                for r in la["launch_records"]:
                    r["attrs"]["preferred_cluster"] = [2, 1, 1]
        (self.tmp / "dump.json").write_text(json.dumps(dump))
        variant, _host = self.run_kir()
        self.assertNotIn("kir", variant)
        self.assertEqual(variant["kind"], "gap")
        self.assertIn(
            "a preferred cluster (2, 1, 1) beside the cluster dims", variant["error"]
        )
        self.assertEqual(
            variant["nb"], {"status": "refused", "error": variant["error"]}
        )
        self.assertEqual(list((self.tmp / "kir").glob("*.nb.json")), [])

    def test_ptx_parsed_once_per_pass(self):
        # the P0 translation and the P0-6 pass each parse the variant's PTX once
        # (_ptx_variant) and translate that module; the barrier pass runs once (its
        # metadata tensors are chosen before it); the P1 pass parses nothing here (no
        # tcgen05)
        real_parse, real_nb, texts, modules = parse.parse, nbar.translate, [], []

        def counted(text, *args, **kw):
            texts.append(text)
            return real_parse(text, *args, **kw)

        def spy(text, entry, records, pol, module=None):
            modules.append(module)
            return real_nb(text, entry, records, pol, module)

        with mock.patch.object(parse, "parse", counted), \
                mock.patch.object(nbar, "translate", spy):  # fmt: skip
            variant, _host = self.run_kir()
        self.assertIn("kir", variant)
        self.assertEqual(variant["nb"]["status"], "checked")
        self.assertEqual(len(texts), 2)
        self.assertEqual(len(modules), 1)
        self.assertIsNotNone(modules[0])

    def test_clc(self):
        # a CLC query as the CuTe DSL kernels write it (inline asm: the response read as two
        # b64 halves, get_first_ctaid unpredicated and used where it was canceled): the KIR
        # declares the CLC tables and has one input per schedule; n128 runs 4 CTAs, of
        # which 2 SMs hold 2 at once (200000 bytes of shared memory each)
        ptx = self.tmp / "probe_cute.ptx"
        text = ptx.read_text()
        clc = """\t.reg .pred \t%p<4>;
\t.reg .b32 \t%q<8>;
\tmov.u32 \t%q1, clc_buf;
\tmov.u32 \t%q5, %tid.x;
\tsetp.eq.s32 \t%p1, %q5, 0;
\t@%p1 mbarrier.init.shared::cta.b64 [%q1], 1;
\tbar.sync \t0;
\t@%p1 mbarrier.arrive.expect_tx.shared::cta.b64 _, [%q1], 16;
\t@%p1 clusterlaunchcontrol.try_cancel.async.shared::cta.mbarrier::complete_tx::bytes.multicast::cluster::all.b128 [%q1+16], [%q1];
$L_WAIT:
\tmbarrier.try_wait.parity.shared::cta.b64 %p2, [%q1], 0;
\t@!%p2 bra.uni \t$L_WAIT;
\t{
\t.reg .b64 lo, hi;
\t.reg .b128 r;
\t.reg .pred p;
\tld.shared.v2.b64 {lo, hi}, [%q1+16];
\tmov.b128 r, {lo, hi};
\tclusterlaunchcontrol.query_cancel.is_canceled.pred.b128 p, r;
\tselp.u32 %q3, 1, 0, p;
\tclusterlaunchcontrol.query_cancel.get_first_ctaid::x.b32.b128 %q4, r;
\t}
\tsetp.eq.s32 \t%p3, %q3, 0;
\tselp.b32 \t%q6, 0, %q4, %p3;
"""
        anchor = "\tld.param.u64 \t%rd1"
        self.assertIn(anchor, text)
        text = text.replace(anchor, clc + anchor, 1)
        text = text.replace(
            ".visible .entry",
            ".shared .align 16 .b8 clc_buf[32];\n\n.visible .entry",
            1,
        )
        ptx.write_text(text)
        dump = json.loads((self.tmp / "dump.json").read_text())
        rec = dump["inputs"][0]["launches"][0]["launch_records"][0]
        rec["grid"], rec["smem_dynamic"] = [4, 1, 1], 200000
        (self.tmp / "dump.json").write_text(json.dumps(dump))
        variant, _host = self.run_kir()
        self.assertIn("kir", variant, variant.get("error"))
        k = json.loads(Path(variant["kir"]).read_text())
        self.assertEqual(kir.validate(k), [])
        self.assertEqual([t["name"] for t in k["tensors"]],
                         ["m", "__clc_response", "__clc_schedule", "__clc_launched"])  # fmt: skip
        self.assertTrue({"__clc_schedule.shape.1", "__clc_launched.stride.0"}
                        <= {p["name"] for p in k["params"]})  # fmt: skip
        inputs = {i["name"]: i for i in k["case"]["inputs"]}
        self.assertEqual(list(inputs), [f"{n}@clc:{s}" for n in ("n128", "n100", "n0")
                                        for s in ("none", "round_robin", "greedy")])  # fmt: skip
        rr = inputs["n128@clc:round_robin"]
        self.assertEqual((rr["metadata"]["__clc_launched"], rr["metadata"]["__clc_schedule"]),
                         ([1, 1, 0, 0], [2, -1, 3, -1, -1, -1, -1, -1]))  # fmt: skip
        self.assertEqual(inputs["n100@clc:greedy"]["metadata"]["__clc_schedule"], [-1])
        # the case's clc_schedules; a 2-D grid whose clusters span its y extent: one column
        # of 3 CTAs per x, 6 resident CTAs (2 SMs, 3 CTAs each by shared memory) make 2
        stub = types.SimpleNamespace(
            case={"clc_schedules": ["greedy"]}, dump_sms=2, params={}
        )
        base = {"name": "a", "grid": [4, 3, 1], "params": {}, "metadata": {}}
        (out,) = cute_to_kir.PtxVariant._clc_inputs(
            stub, [base], [{"smem_dynamic": 70000}], (1, 3, 1)
        )
        self.assertEqual((out["name"], out["metadata"]["__clc_launched"], out["metadata"]["__clc_schedule"]),
                         ("a@clc:greedy", [1, 1, 0, 0], [2, 3, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1]))  # fmt: skip
        self.assertEqual(stub.params["__clc_schedule.shape.0"], 64)
        with self.assertRaisesRegex(
            cute_to_kir.Unsupported, "do not span its y and z extents"
        ):
            cute_to_kir.PtxVariant._clc_inputs(stub, [base], [{}], (1, 1, 1))

    def test_claims(self):
        # a variant the core translates with claims under the representative schedule
        # (translate.translate's retry, kir.md change 18): its sync tensors are KIR workspace
        # tensors with their word width, the KIR says `representative`, and a launch whose
        # shared memory fits one CTA per SM gets P0-7's co-resident capacity
        dump = json.loads((self.tmp / "dump.json").read_text())
        rec = dump["inputs"][0]["launches"][0]["launch_records"][0]
        rec["smem_dynamic"] = 200000
        (self.tmp / "dump.json").write_text(json.dumps(dump))
        real = T.translate

        def claims(*args, **kw):
            facts = real(*args, **kw)
            facts.sync, facts.representative = {"m": 32}, ["claims"]
            return facts

        docs, prepared = [], cute_to_kir._prepared

        def keep(doc, *args, **kw):
            docs.append(doc)
            return prepared(doc, *args, **kw)

        with mock.patch.object(T, "translate", claims), \
                mock.patch.object(cute_to_kir, "_prepared", keep):  # fmt: skip
            variant, _host = self.run_kir()
        # (the probe's plain loads and stores of m make the injected sync tensor invalid KIR:
        # "only sync events access it")
        self.assertIn("'m' is a sync tensor", variant["error"])
        k = docs[0]
        (m,) = k["tensors"]
        self.assertEqual((m["role"], m["elem_bytes"], m["sync"], m["metadata"]),
                         ("workspace", 4, {"width": 32}, False))  # fmt: skip
        self.assertEqual(k["representative"], ["claims"])
        self.assertEqual([i.get("capacity") for i in k["case"]["inputs"]],
                         [{"ctas": 2}, None, None])  # fmt: skip
        # a workspace has no intended writes (the case's `m: all` is dropped)
        self.assertEqual(
            [i.get("intended_writes") for i in k["case"]["inputs"]], [{}] * 3
        )

    def test_claim_only_counter(self):
        # a sync tensor that only claims name (a work counter no data event touches, not read
        # as metadata: translate.py gives it no data use) is a KIR tensor all the same, as the
        # TTGIR assembly declares every sync tensor: a workspace with its word width
        real = T.translate

        def counter(*args, **kw):
            facts = real(*args, **kw)
            facts.sync, facts.representative = {"m": 32}, ["claims"]
            facts.tensors["m"] = {"uses": [], "elem_bytes": 4, "metadata": False}
            c32 = lambda v: {"e": "const", "v": v, "w": 32}  # noqa: E731
            facts.roles[0]["body"] = [
                {"op": "event", "ev": "gclaim", "tensor": "m", "index": c32(0), "value": c32(1),
                 "var": "claim1", "w": 32, "loc": "lkv_e2e_probe_cute.py:23"}]  # fmt: skip
            facts.written = []
            return facts

        with mock.patch.object(T, "translate", counter):
            variant, _host = self.run_kir()
        self.assertNotIn("error", variant)
        k = json.loads(Path(variant["kir"]).read_text())
        self.assertEqual(kir.validate(k), [])
        (m,) = k["tensors"]
        self.assertEqual(
            (m["name"], m["kind"], m["role"], m["elem_bytes"], m["sync"], m["metadata"], m["segments"]),
            ("m", "global", "workspace", 4, {"width": 32}, False, None),
        )  # fmt: skip
        self.assertEqual(k["representative"], ["claims"])

    def test_write_set(self):
        dump = json.loads((self.tmp / "dump.json").read_text())
        records = [dump["inputs"][0]["launches"][0]["launch_records"][0]]
        text = Path(dump["compiles"][0]["ptx"]["file"]).read_text()
        fn = parse.parse(text).function(records[0]["entry"])
        self.assertEqual(
            T.writes(text, fn.name, T.param_table(records, "cute", fn, ["m"])), ["m"]
        )


class Views(unittest.TestCase):
    """kir.md change 31: ttgir_to_kir._views, the written tensors of a launch whose bytes
    overlap another written tensor's, each a view of its group's first (a global one first)."""

    DKP = {"name": "DKP", "kind": "global", "elem_bytes": 2}
    DESC = {"name": "desc_dko", "kind": "desc", "elem_bytes": 2}

    @staticmethod
    def launch(**args):
        return {"args": args, "launch": {"params": []}}

    @staticmethod
    def tensor(ptr, shape=(128, 16), strides=(16, 1), elem=2):
        return {"kind": "tensor", "data_ptr": ptr, "shape": list(shape), "strides": list(strides),
                "elem_bytes": elem}  # fmt: skip

    def desc(self, ptr, shape=(64, 16)):
        return {
            "kind": "desc",
            "base": self.tensor(ptr),
            "shape": list(shape),
            "strides": [16, 1],
        }

    def views(self, tensors, written, named=(), **args):
        return ttgir_to_kir._views(
            "i", self.launch(**args), tensors, written, {}, {}, set(named)
        )[0]

    def test_overlapping_views(self):
        both = {"DKP", "desc_dko"}
        cases = [
            (1000, {"desc_dko": {"of": "DKP", "offset": 0}}),  # the same base
            (
                1000 + 64 * 16 * 2,
                {"desc_dko": {"of": "DKP", "offset": 1024}},
            ),  # at row 64
            (1000 + 128 * 16 * 2, {}),  # past DKP's last element: disjoint
        ]
        for base, want in cases:
            with self.subTest(base=base):
                got = self.views(
                    [self.DKP, self.DESC],
                    both,
                    DKP=self.tensor(1000),
                    desc_dko=self.desc(base),
                )
                self.assertEqual(got, want)
        # only written tensors are views (a descriptor the kernel only loads through is none)
        self.assertEqual(self.views([self.DKP, self.DESC], {"DKP"}, DKP=self.tensor(1000),
                                    desc_dko=self.desc(1000)), {})  # fmt: skip
        # two written pointer arguments into one buffer: the later name a view of the first
        q = {"name": "Q", "kind": "global", "elem_bytes": 2}
        self.assertEqual(self.views([self.DKP, q], {"DKP", "Q"}, DKP=self.tensor(1000), Q=self.tensor(1000)),
                         {"Q": {"of": "DKP", "offset": 0}})  # fmt: skip

    def test_no_output_view_of_a_workspace(self):
        # a written tensor the case annotates as a workspace: an output over its memory is no
        # view of it (it needs its own intended_writes entry, which P0-3 requires), while a
        # workspace over an output's memory is a view of the output
        ws = {**self.DKP, "role": "workspace"}
        out = {**self.DESC, "role": "output"}
        args = {"DKP": self.tensor(1000), "desc_dko": self.desc(1000)}
        self.assertEqual(self.views([ws, out], {"DKP", "desc_dko"}, **args), {})
        self.assertEqual(
            self.views([{**self.DKP, "role": "output"}, {**self.DESC, "role": "workspace"}],
                       {"DKP", "desc_dko"}, **args),
            {"desc_dko": {"of": "DKP", "offset": 0}},
        )  # fmt: skip

    def test_input_views(self):
        # _input: the input's `views`, and a case that gives the view its own region refused
        c = {"e": "const", "v": 1, "w": 32}
        tensors = [{**self.DKP, "shape": [c, c], "strides": [c, c], "metadata": False},
                   {**self.DESC, "shape": [c, c], "strides": [c, c], "metadata": False}]  # fmt: skip
        launch = {**self.launch(DKP=self.tensor(1000), desc_dko=self.desc(1000 + 2048)),
                  "grid": [1, 1, 1], "index": 0, "stale": {}}  # fmt: skip

        def run(iw):
            case = {"inputs": [{"name": "i", "intended_writes": iw}]}
            return ttgir_to_kir._input("i", {"name": "i", "stale_reads": []}, launch, [], tensors,
                                       {"constexprs": {}}, case, {"DKP", "desc_dko"}, {})  # fmt: skip

        got = run({"DKP": "all"})
        self.assertEqual(got["views"], {"desc_dko": {"of": "DKP", "offset": 1024}})
        self.assertEqual(got["intended_writes"], {"DKP": "all"})
        # the member the case names is the root: here the descriptor, DKP a view of it
        got = run({"desc_dko": [[0, 64]]})
        self.assertEqual(got["views"], {"DKP": {"of": "desc_dko", "offset": -1024}})
        # both named: the descriptor's rows (at DKP's row 64) merge into DKP's region
        got = run({"DKP": [[0, 64]], "desc_dko": [[0, 64]]})
        self.assertEqual(got["views"], {"desc_dko": {"of": "DKP", "offset": 1024}})
        self.assertEqual(got["intended_writes"], {"DKP": [[0, 64], [64, 128]]})
        # a row of DKP's memory named twice, or `all` beside a row list: refused
        for iw, want in (({"DKP": [[0, 65]], "desc_dko": [[0, 64]]}, "rows [64, 65) of the memory of both"),
                         ({"DKP": "all", "desc_dko": [[0, 64]]}, "whose memory overlaps: P0-3 counts")):  # fmt: skip
            with (
                self.subTest(iw=iw),
                self.assertRaisesRegex(ttgir_to_kir.KirError, re.escape(want)) as e,
            ):
                run(iw)
            self.assertEqual(e.exception.kind, "error")

    def test_refusals(self):
        both = {"DKP", "desc_dko"}
        wide = {"name": "desc_dko", "kind": "desc", "elem_bytes": 4}
        for tensors, base, want in (
            ([self.DKP, wide], 1000, "overlap in memory with different element sizes"),
            (
                [self.DKP, self.DESC],
                1001,
                "overlap in memory with an offset that is no whole element",
            ),
        ):
            with (
                self.subTest(want=want),
                self.assertRaisesRegex(ttgir_to_kir.KirError, want),
            ):
                self.views(
                    tensors, both, DKP=self.tensor(1000), desc_dko=self.desc(base)
                )


class FrontendNotes(unittest.TestCase):
    """kir.md change 27: the PTX translation's notes (Facts.notes, injected here) reach the
    P0 KIR of each family's writer: TTGIR build_ptx and the CuTe assembly."""

    NOTE = {"loc": "k.py:1", "msg": "an .aligned instruction on 2 paths"}

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp)
        real = T._translate_once

        def once(*args, **kwargs):
            facts = real(*args, **kwargs)
            if not facts.refusals:
                facts.notes = [dict(self.NOTE)]
            return facts

        patch = mock.patch.object(T, "_translate_once", once)
        patch.start()
        self.addCleanup(patch.stop)

    def test_ttgir(self):
        fixture("probe_tlx.ptx", self.tmp)
        dump = fixture("probe_tlx.dump.json", self.tmp)
        case = json.loads((SKILL / "tests/e2e/cases/probe_tlx.json").read_text())
        with mock.patch.dict(os.environ, PTX_MODE):
            results = ttgir_to_kir.translate(dump, case)
        self.assertTrue(results)
        for key, k in results.items():
            self.assertEqual((k["notes"], kir.validate(k)), ([self.NOTE], []), key)

    def test_cute(self):
        ptx = fixture("probe_cute.ptx", self.tmp)
        dump = json.loads(fixture("probe_cute.dump.json", self.tmp).read_text())
        for c in dump["compiles"]:
            c["ptx"]["file"] = str(ptx)
        (self.tmp / "dump.json").write_text(json.dumps(dump))
        with mock.patch.dict(os.environ, PTX_MODE):
            cute_to_kir.run(SKILL / "tests/e2e/cases/probe_cute.json", self.tmp)
        variant = json.loads((self.tmp / "kir/report.json").read_text())[0]
        k = json.loads(Path(variant["kir"]).read_text())
        self.assertEqual((k["notes"], kir.validate(k)), ([self.NOTE], []))


class CuteP1(unittest.TestCase):
    """to_kir step 6 under LKV_FRONTEND=ptx (translate_p1_ptx): the probe with a TMEM
    allocation by warp 0 and a tcgen05.ld of every warp's lane quarter (or one in a shape
    the P1 pass refuses), the entries legacy writes for each outcome."""

    tmp: Path
    setUp, run_kir = CuteProbe.setUp, CuteProbe.run_kir

    TMEM = """
    shr.u32 %r2, %r1, 5;
    setp.eq.s32 %p1, %r2, 0;
    mov.u32 %r3, tmem_holder;
    mov.b32 %r4, 512;
    @%p1 tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%r3], %r4;
    shl.b32 %r5, %r2, 21;
    tcgen05.ld.sync.aligned.SHAPE.x1.b32 {%r6}, [%r5];
    tcgen05.wait::ld.sync.aligned;"""

    def with_tmem(self, shape: str) -> None:
        ptx = self.tmp / "probe_cute.ptx"
        text = ptx.read_text().replace("%r<2>;", "%r<7>;\n\t.reg .pred \t%p<2>;")
        text = text.replace(
            ".address_size 64",
            ".address_size 64\n\n.shared .align 16 .b8 tmem_holder[16];",
        )
        text = text.replace("%r1, %tid.x;", "%r1, %tid.x;" + self.TMEM.replace("SHAPE", shape))  # fmt: skip
        ptx.write_text(text)

    def test_checked(self):
        self.with_tmem("32x32b")
        variant = self.run_kir()[0]
        p1, other, other3 = variant["p1"]
        self.assertEqual((p1["status"], p1["roles"], p1["specs"]),
                         ("checked", [["warps0_3", 4, 1]], ["P1-1"]))  # fmt: skip
        self.assertEqual(other, {"status": "not_applicable", "error": "the kernel has no bulk async store",
                                 "specs": ["P1-2"]})  # fmt: skip
        self.assertEqual(other3, NO_ASYNC)
        k1 = json.loads(Path(p1["kir"]).read_text())
        self.assertEqual(kir.validate(k1), [])
        self.assertEqual(k1["tmem"], {"cols": 512, "base": "zero"})
        self.assertEqual([e["ev"] for e in events(k1["roles"][0]["body"])],
                         ["tmem", "tmem_wait", "gload", "gstore"])  # fmt: skip
        k = json.loads(Path(variant["kir"]).read_text())  # P0: unchanged by the P1 pass
        self.assertNotIn("tmem", k)
        self.assertEqual(
            [e["ev"] for e in events(k["roles"][0]["body"])], ["gload", "gstore"]
        )

    def test_jobs(self):
        # The passes in forked processes (_Passes.start) write the same files as one after
        # another; a pass that raises there stops run as it would here.
        self.with_tmem("32x32b")  # a P1 KIR too
        got = {}
        for jobs in (1, 3):
            with mock.patch.dict(os.environ, PTX_MODE):
                cute_to_kir.run(SKILL / "tests/e2e/cases/probe_cute.json", self.tmp,
                                jobs=jobs)  # fmt: skip
            got[jobs] = {
                p.name: p.read_bytes() for p in (self.tmp / "kir").glob("*.json")
            }
        self.assertEqual(got[1], got[3])
        self.assertEqual(
            len([n for n in got[3] if n.endswith((".nb.json", ".p1.json"))]), 2
        )
        with mock.patch.dict(os.environ, PTX_MODE), \
                mock.patch.object(cute_to_kir, "_p0", side_effect=ValueError("boom")):  # fmt: skip
            with self.assertRaisesRegex(ValueError, "boom"):
                cute_to_kir.run(SKILL / "tests/e2e/cases/probe_cute.json", self.tmp)
            with self.assertRaisesRegex(
                RuntimeError, "(?s)the p0 pass of .*ValueError: boom"
            ):
                cute_to_kir.run(SKILL / "tests/e2e/cases/probe_cute.json", self.tmp,
                                jobs=3)  # fmt: skip

    def test_refused(self):
        self.with_tmem("32x32b")  # a TMEM address read back from shared memory: R1
        ptx = self.tmp / "probe_cute.ptx"
        ptx.write_text(
            ptx.read_text().replace(
                "shl.b32 %r5, %r2, 21;", "ld.shared.b32 %r5, [%r3+8];"
            )
        )
        variant = self.run_kir()[0]
        refused, other, other3 = variant["p1"]
        self.assertEqual((refused["status"], refused["specs"]), ("refused", ["P1-1"]))
        self.assertIn("R1", refused["error"])
        self.assertEqual(
            (other["status"], other["specs"]), ("not_applicable", ["P1-2"])
        )
        self.assertEqual(other3, NO_ASYNC)
        self.assertTrue(Path(variant["kir"]).exists())
        self.assertEqual(list((self.tmp / "kir").glob("*.p1.json")), [])

    def test_no_p1(self):
        self.with_tmem("32x32b")
        with mock.patch.dict(os.environ, PTX_MODE):
            cute_to_kir.run(
                SKILL / "tests/e2e/cases/probe_cute.json", self.tmp, p1=False
            )
        variant = json.loads((self.tmp / "kir/report.json").read_text())[0]
        self.assertNotIn("p1", variant)
        self.assertTrue(Path(variant["kir"]).exists())

    def test_p0_kir_failed(self):
        # a variant whose P0 KIR fails keeps its P1 entries: after an invalid P0 KIR its
        # P1 KIR is checked on its own; where its inputs are refused (_check_provenance:
        # data of a skipped launch), the specs its P1 KIR decides are refused with them
        self.with_tmem("32x32b")
        no_store = {"status": "not_applicable", "error": "the kernel has no bulk async store",
                    "specs": ["P1-2"]}  # fmt: skip

        def invalid(path, kir, entry):
            entry["error"], entry["kind"] = "invalid KIR (frontend/kir.py): x", "error"
            return False

        with mock.patch.object(cute_to_kir, "_write", invalid):
            variant = self.run_kir()[0]
        self.assertEqual((variant["error"], "kir" in variant),
                         ("invalid KIR (frontend/kir.py): x", False))  # fmt: skip
        p1, other, other3 = variant["p1"]
        self.assertEqual(
            (p1["status"], p1["specs"], other, other3),
            ("checked", ["P1-1"], no_store, NO_ASYNC),
        )
        self.assertTrue(Path(p1["kir"]).exists())
        stale = "metadata tensor m of input n128 may hold data that k writes"

        def refuse(dump, by_digest, results, writers=None, case=None):
            for _v, _kir, entry in results.values():
                entry["error"], entry["kind"] = stale, "gap"
            return []  # no launch writes anything (the P0-6 metadata stays)

        with mock.patch.object(cute_to_kir, "_check_provenance", refuse):
            variant = self.run_kir()[0]
        self.assertEqual(variant["p1"], [
            {"status": "refused", "error": stale, "specs": ["P1-1"]}, no_store, NO_ASYNC])  # fmt: skip
        self.assertEqual(list((self.tmp / "kir").glob("*.p1.json")), [])

    def test_translated_with_either_specs_subject(self):
        # translate_p1_ptx translates a PTX again only if it has tcgen05 instructions or a
        # bulk store (P1-1's or P1-2's subject); the others' specs have nothing to check
        ptx = self.tmp / "probe_cute.ptx"
        text, recs = ptx.read_text(), [{"ptx": {"file": str(ptx)}}]

        class Translated(Exception):
            pass

        for extra in ("", "tcgen05.fence::before_thread_sync;",
                      "cp.async.bulk.global.shared::cta.bulk_group [%rd1], [%r1], 16;"):  # fmt: skip
            ptx.write_text(text.replace("\tret;", f"\t{extra}\n\tret;"))
            with (
                self.subTest(extra=extra),
                mock.patch.object(cute_to_kir, "_ptx_pass", side_effect=Translated),
            ):
                if extra:
                    with self.assertRaises(Translated):
                        cute_to_kir.translate_p1_ptx({}, {}, recs, [], [])
                else:
                    self.assertEqual(cute_to_kir.translate_p1_ptx({}, {}, recs, [], []), (
                        None, {s: ("none", p1specs.NONE[s]) for s in p1specs.SPECS}))  # fmt: skip


def c(v, w=32):
    return {"e": "const", "w": w, "v": v}


def var(n, w=32):
    return {"e": "var", "w": w, "name": n}


def add(a, b, w=32):
    return {"e": "bin", "w": w, "o": "add", "a": a, "b": b}


def let(n, e):
    return {"op": "let", "var": n, "expr": e, "loc": "k.py:1"}


def store(off):
    """A gstore of x at element offset `off` (an i32 Expr)."""
    e = {"e": "ext", "w": 64, "signed": True, "a": off}
    return {"op": "event", "ev": "gstore", "tensor": "x", "mask": None, "loc": "k.py:2",
            "offsets": {"t": "splat", "shape": [1], "w": 64, "a": e}}  # fmt: skip


def thread_loop(t, body):
    return {"op": "for", "var": t, "lb": c(0), "ub": c(4), "step": c(1), "body": body,
            "loc": "k.py:2"}  # fmt: skip


def trace(body, params=None):
    facts = SimpleNamespace(roles=[{"body": body}])
    return evaluate(facts, params or {"n": 3})


class Reroll(unittest.TestCase):
    """cute/to_kir.py reroll: LLVM's unrolled blocks back into a `for`."""

    def unrolled(self, offsets):
        body = [let("v0", var("n"))]
        for k, off in enumerate(offsets):
            body += [let(f"a{k}", add(var("v0"), c(off))),
                     thread_loop(f"t{k}", [store(add(var(f"t{k}"), var(f"a{k}")))])]  # fmt: skip
        return body

    def test_rolls_the_same_trace(self):
        body = self.unrolled([0, 16, 32, 48])
        got = cute_to_kir.reroll(body)
        self.assertEqual([s["op"] for s in got], ["let", "for"])
        self.assertEqual((got[1]["ub"]["v"], len(got[1]["body"])), (4, 2))
        self.assertEqual(trace(got), trace(body))
        self.assertEqual(len([e for e in trace(body) if e[0] == "gstore"]), 16)

    def test_kept(self):
        # Constants out of progression roll only the run that is one (0, 16; then 64).
        body = self.unrolled([0, 16, 64])
        got = cute_to_kir.reroll(body)
        self.assertEqual([s["op"] for s in got], ["let", "for", "let", "for"])
        self.assertEqual(trace(got), trace(body))
        # A name the run defines read after it (here a1 by the last store).
        body = self.unrolled([0, 16]) + [store(var("a1"))]
        self.assertEqual(cute_to_kir.reroll(body), body)
        # Blocks reassigning different outer variables (each reads its own first).
        body = [let("c1", c(0)), let("c2", c(0))]
        for k in (1, 2):
            body += [let(f"w{k}", add(var(f"c{k}"), c(1))), let(f"c{k}", var(f"w{k}"))]
        body += [store(add(var("c1"), var("c2")))]
        self.assertEqual(cute_to_kir.reroll(body), body)

    def test_reassigned_variable(self):
        # Every block reassigns the same visible variable: rolled, it ends as the last
        # block left it.
        body = [let("s", c(0))]
        for k in range(3):
            body += [let("s", add(var("s"), c(4 * k + 1))), store(var("s"))]
        body += [store(var("s"))]
        got = cute_to_kir.reroll(body)
        self.assertEqual([s["op"] for s in got], ["let", "for", "event"])
        self.assertEqual(trace(got), trace(body))


class JitNames(unittest.TestCase):
    """cute/to_kir.py _jit_named: the LaunchRecords' jit_params (host_patches.py P11)."""

    def table(self):
        return [
            {"ptx": "p0", "kind": "aggregate", "name": "param0", "size": 16,
             "fields": {0: {"size": 8, "kind": "ptr", "name": "mA2"},
                        8: {"size": 4, "kind": "scalar", "name": "param0_8"}}},
            {"ptx": "p1", "kind": "tensormap", "name": "param1", "size": 128, "fields": {},
             "base": "mB2", "aliases": ["mB", "mB2"]},
            {"ptx": "p2", "kind": "aggregate", "name": "param2", "size": 16,
             "fields": {0: {"size": 8, "kind": "ptr", "name": None}}},
            {"ptx": "p3", "kind": "ptr", "name": "param3", "size": 8, "fields": {}},
        ]  # fmt: skip

    def records(self, jit):
        two = [
            {"tensor": n, "match": "exact", "storage": [1, 9]} for n in ("mA", "mA2")
        ]
        view = [
            {"tensor": n, "match": "exact", "storage": [1, 9]} for n in ("mB", "mB2")
        ]
        return [{"params": [
            {"fields": [{"off": 0, "tensor": two}, {"off": 8}]},
            {"tensormap": {"base": view}, "fields": []},
            {"fields": [{"off": 0, "tensor": view}]},
            {"fields": []},
        ], "jit_params": jit}]  # fmt: skip

    def test_names(self):
        jit = [{"arg": "mA", "leaf": "mA"}, {"from": ["mB"]}, {"from": ["mB2", "mQ"]},
               {"arg": "e", "leaf": "e"}]  # fmt: skip
        tensors = dict.fromkeys(["mA", "mA2", "mB", "mB2", "e"])
        got = cute_to_kir._jit_named(self.table(), self.records(jit), tensors)
        # passed through: by its leaf, whatever its address (an alias; e: zero-length,
        # no address candidate); computed: the one candidate it is computed from
        self.assertEqual(got[0]["fields"][0]["name"], "mA")
        self.assertEqual((got[1]["base"], got[1]["aliases"]), ("mB", []))
        self.assertEqual(got[2]["fields"][0]["name"], "mB2")
        self.assertEqual(got[3]["name"], "e")
        self.assertEqual(got[0]["fields"][8]["name"], "param0_8")
        # No jit_params (an older dump, or the trace failed): the address naming stays.
        for recs in (
            self.records(None),
            self.records(jit) + self.records(jit[:2] + jit[3:]),
        ):
            self.assertEqual(
                cute_to_kir._jit_named(self.table(), recs, tensors), self.table()
            )

    def test_view_inside_a_tensor(self):
        # A computed pointer field left unnamed (no tensor starts at its address) that
        # points inside the one tensor it is computed from, in every record: named after
        # it with an element offset param, each record's own (_record_values). Inside
        # two of its tensors, or null in a record (no candidate), it stays unnamed.
        def records(*offs):
            return [{"params": [{"fields": [{"off": 0, "value": 0 if o is None else 4096 + o, "tensor": [
                {"tensor": "mB", "match": "inside" if o else "exact", "storage": [4096, 8192], "elem_off": o},
                {"tensor": "mB32", "match": "inside" if o else "exact", "storage": [4096, 8192], "elem_off": o // 4},
            ] if o is not None else None}]}], "jit_params": [{"from": ["mB"]}]} for o in offs]  # fmt: skip

        table = lambda: [{"ptx": "p0", "kind": "aggregate", "name": "param0", "size": 8,  # noqa: E731
                          "fields": {0: {"size": 8, "kind": "ptr", "name": "param0_0"}}}]  # fmt: skip
        tensors = dict.fromkeys(["mB", "mB32"])
        recs = records(384, 0, 1024)
        got = cute_to_kir._jit_named(table(), recs, tensors)
        self.assertEqual(got[0]["fields"][0], {"size": 8, "kind": "ptr", "name": "mB",
                                               "off_param": "param0_0.off"})  # fmt: skip
        self.assertEqual(
            [cute_to_kir._record_values(got, r, {"param0_0.off": 64}) for r in recs],
            [{"param0_0.off": 384}, {"param0_0.off": 0}, {"param0_0.off": 1024}],
        )
        for recs in (records(384, None), [{**r, "jit_params": [{"from": ["mB", "mB32"]}]}
                                          for r in records(384)]):  # fmt: skip
            self.assertEqual(cute_to_kir._jit_named(table(), recs, tensors), table())

    def test_stream_not_last(self):
        """A TVM-FFI launch passes nothing for its environment stream, wherever the jit
        function has it (a 2-CTA backward kernel: `..., stream, mCuSeqlensDKV,
        mGlobalScales`): the arguments after it bind to the parameters after it, as the
        jit_params agree, and a LaunchRecord candidate naming them shifted is an error."""

        def tensor(ptr, dtype="int32"):
            return {"kind": "tensor", "dtype": dtype, "shape": [3], "stride": [1],
                    "storage": [ptr, 12], "byte_offset": 0}  # fmt: skip

        names = ["n", "stream", "mCuSeqlensDKV", "mGlobalScales"]
        rec = {
            "params": [{"name": n, "constexpr": False, "leaves": [n]} for n in names]
        }
        args = [
            {"kind": "scalar", "type": "int", "value": 7},
            tensor(4096),
            tensor(8192, "float32"),
        ]
        cands = [
            [{"tensor": "mCuSeqlensDKV", "storage": [4096, 4108], "match": "exact"}],
            [{"tensor": "mGlobalScales", "storage": [8192, 8204], "match": "exact"}],
        ]
        record = {"params": [{"kind": "scalar", "size": 4, "value": 7}] + [
            {"kind": "aggregate", "fields": [{"off": 0, "kind": "ptr", "value": v, "tensor": c}]}
            for v, c in zip((4096, 8192), cands)],
            "jit_params": [{"arg": n, "leaf": n} for n in ("n", "mCuSeqlensDKV", "mGlobalScales")]}  # fmt: skip
        launched = cute_to_kir._launch_params(rec, [("a", args)], [record])
        self.assertEqual(
            [p["name"] for p in launched], ["n", "mCuSeqlensDKV", "mGlobalScales"]
        )
        named = dict(cute_to_kir._named_args(launched, args))
        self.assertEqual(named["mCuSeqlensDKV"]["storage"][0], 4096)
        self.assertEqual(named["mGlobalScales"]["dtype"], "float32")
        cute_to_kir._check_candidates(list(named.items()), record)
        # host_patches naming the arguments shifted (the scales as mCuSeqlensDKV)
        record["params"][2]["fields"][0]["tensor"] = [
            {**cands[0][0], "storage": [8192, 8204]}
        ]
        with self.assertRaisesRegex(cute_to_kir.Unsupported, "another tensor"):
            cute_to_kir._check_candidates(list(named.items()), record)
        # no choice of the skipped parameter agrees with the records (n is 7, not 8)
        record["params"][0]["value"] = 8
        with self.assertRaisesRegex(cute_to_kir.Unsupported, "no choice"):
            cute_to_kir._launch_params(rec, [("a", args)], [record])

    def test_constexpr_parameters_not_passed(self):
        # A compiled function takes the runtime values only: `cute.compile(run, x_ptr,
        # mnk, clusters, stream)`, launched as `compiled(x_ptr, stream)`; the explicit
        # stream (last) takes no launch value. A record that does not agree is no choice.
        params = [{"name": n, "constexpr": n in ("mnk", "clusters"), "leaves": [n]}
                  for n in ("x_ptr", "mnk", "clusters", "stream")]  # fmt: skip
        t = {"kind": "tensor", "dtype": "int32", "shape": [3], "stride": [1],
             "storage": [4096, 12], "byte_offset": 0}  # fmt: skip
        args = [t, {"kind": "opaque", "type": "CUstream"}]
        record = {"params": [{"kind": "ptr", "value": 4096, "fields": []}],
                  "jit_params": [{"arg": "x_ptr", "leaf": "x_ptr"}]}  # fmt: skip
        launched = cute_to_kir._launch_params(
            {"params": params}, [("a", args)], [record]
        )
        self.assertEqual([p["name"] for p in launched], ["x_ptr", "stream"])
        self.assertEqual(
            [n for n, _ in cute_to_kir._named_args(launched, args)], ["x_ptr"]
        )
        record["params"][0]["value"] = 8192
        with self.assertRaisesRegex(cute_to_kir.Unsupported, "no choice"):
            cute_to_kir._launch_params({"params": params}, [("a", args)], [record])

    def test_environment_stream_in_the_middle(self):
        # A launch passes no value for the TVM-FFI environment stream (host_patches marks
        # it env_stream). Unmarked, skipping it or the descriptor after it fits the
        # records alike (several choices); skipping mA shifts mA's value onto `opt`
        # (compiled as None, no leaves), which is no choice (it used to stop the search).
        params = [{"name": n, "constexpr": False, "leaves": [] if n == "opt" else [n]}
                  for n in ("mA", "opt", "stream", "mDesc", "mS")]  # fmt: skip
        t = {"kind": "tensor", "dtype": "int32", "shape": [3], "stride": [1],
             "storage": [4096, 12], "byte_offset": 0}  # fmt: skip
        args = [
            {**t, "storage": [1024, 12]},
            {"kind": "none"},
            t,
            {**t, "storage": [8192, 12]},
        ]
        record = {"params": [{"kind": "ptr", "value": 1024, "fields": []},
                             {"kind": "tensormap", "fields": []},
                             {"kind": "ptr", "value": 8192, "fields": []}],
                  "jit_params": [{"arg": "mA", "leaf": "mA"}, {"from": ["mDesc"]},
                                 {"arg": "mS", "leaf": "mS"}]}  # fmt: skip
        with self.assertRaisesRegex(cute_to_kir.Unsupported, "several choices"):
            cute_to_kir._launch_params({"params": params}, [("a", args)], [record])
        params[2]["env_stream"] = True
        launched = cute_to_kir._launch_params(
            {"params": params}, [("a", args)], [record]
        )
        self.assertEqual([p["name"] for p in launched], ["mA", "opt", "mDesc", "mS"])

    def test_leaves_bound_by_position(self):
        # quack 0.3.11's GemmDefaultSm100 launch: the compile's
        # arguments tuples hold Python constants (EpilogueArguments.add_to_output and
        # rounding_mode, SchedulerArguments.raster_order: leaves of the compile) that the
        # launch passes as None, so the launch has fewer values than the leaves; with the
        # leaves' positions ("paths", host_patches._leaves_at) each launch value binds to
        # the leaf at its position. The environment stream takes no launch value.
        def tensor(ptr):
            return {"kind": "tensor", "dtype": "bfloat16", "shape": [64, 64],
                    "stride": [64, 1], "storage": [ptr, 8192], "byte_offset": 0}  # fmt: skip

        none = {"kind": "none"}
        leaves = {"mA": ([["mA"], [[]]]), "mB": ([["mB"], [[]]]), "mD": ([["mD"], [[]]]),
                  "mC": ([[], []]),
                  "epi": ([["epi_mRow", "epi_add", "epi_round"], [[2], [4], [5]]]),
                  "sched": ([["sched_max", "sched_raster", "sched_swz"], [[0], [1], [2]]]),
                  "varlen": ([[], []]), "stream": ([["stream"], [[]]]),
                  "mSFA": ([[], []]), "trace": ([[], []])}  # fmt: skip
        params = [{"name": n, "constexpr": False, "leaves": lv, "paths": ps}
                  for n, (lv, ps) in leaves.items()]  # fmt: skip
        params[7]["env_stream"] = True
        args = [tensor(4096), tensor(16384), tensor(32768), none,
                {"kind": "tuple", "items": [none, none, tensor(65536), none, none, none, none]},
                {"kind": "tuple", "items": [{"kind": "scalar", "type": "int", "value": 4}, none,
                                            {"kind": "scalar", "type": "int", "value": 8}, none]},
                none, none, none]  # fmt: skip
        record = {"params": [{"kind": "ptr", "value": v, "fields": []}
                             for v in (4096, 16384, 32768, 65536)]
                            + [{"kind": "scalar", "size": 4, "value": 8}],
                  "jit_params": [{"arg": "mA", "leaf": "mA"}, {"arg": "mB", "leaf": "mB"},
                                 {"arg": "mD", "leaf": "mD"},
                                 {"arg": "epi", "leaf": "epi_mRow"},
                                 {"arg": "sched", "leaf": "sched_swz"}]}  # fmt: skip
        launched = cute_to_kir._launch_params(
            {"params": params}, [("a", args)], [record]
        )
        self.assertEqual(
            [p["name"] for p in launched],
            ["mA", "mB", "mD", "mC", "epi", "sched", "varlen", "mSFA", "trace"],
        )
        named = cute_to_kir._named_args(launched, args)
        self.assertEqual(
            [n for n, _ in named],
            ["mA", "mB", "mD", "epi_mRow", "sched_max", "sched_swz"],
        )
        self.assertEqual(dict(named)["epi_mRow"]["storage"][0], 65536)
        self.assertEqual(dict(named)["sched_swz"]["value"], 8)
        # without the positions (an older dump) the counts differ: no choice
        bare = [{k: v for k, v in p.items() if k != "paths"} for p in params]
        with self.assertRaisesRegex(cute_to_kir.Unsupported, "no choice"):
            cute_to_kir._launch_params({"params": bare}, [("a", args)], [record])
        # a launch value where the compile argument has no leaf
        odd = [
            *args[:4],
            {**args[4], "items": [none, none, tensor(65536), tensor(1 << 20), none]},
            *args[5:],
        ]
        with self.assertRaisesRegex(
            cute_to_kir.Unsupported, "where its compile argument has no leaf"
        ):
            cute_to_kir._named_args(launched, odd)
        with self.assertRaisesRegex(cute_to_kir.Unsupported, "no choice"):
            cute_to_kir._launch_params({"params": params}, [("a", odd)], [record])
        # a kernel parameter passing through a leaf the launch has no value for
        record["jit_params"][3] = {"arg": "epi", "leaf": "epi_add"}
        with self.assertRaisesRegex(cute_to_kir.Unsupported, "no choice"):
            cute_to_kir._launch_params({"params": params}, [("a", args)], [record])


class MultiKernelLaunches(unittest.TestCase):
    """A jit function launching several kernels: one variant per
    kernel (_split_kernels) with its own case notes (_entry_notes)."""

    def test_split_and_notes(self):
        def la(*entries):
            return {"args": [], "launch_records": [{"entry": e} for e in entries]}

        ents = ("kernel_cutlass_det_kernel_x_0", "kernel_cutlass_reduce1_kernel_x_0")
        las = [la(*ents), la(*ents)]
        got = cute_to_kir._split_kernels("abc", ["rec"], [("a", []), ("b", [])], las)
        self.assertEqual([d for d, *_ in got], ["abc_k0", "abc_k1"])
        self.assertEqual(
            [[r["entry"] for x in g[3] for r in x["launch_records"]] for g in got],
            [[ents[0]] * 2, [ents[1]] * 2],
        )
        # one record per launch, or launches that disagree: unchanged
        one = [la(ents[0])]
        self.assertEqual(cute_to_kir._split_kernels("abc", [], [], one)[0][0], "abc")
        odd = [la(*ents), la(ents[1], ents[0])]
        self.assertEqual(cute_to_kir._split_kernels("abc", [], [], odd)[0][0], "abc")
        self.assertEqual(
            cute_to_kir._sub_digests({"abc_k0": 1, "abc_k1": 2, "x": 3}, "abc"),
            ["abc_k0", "abc_k1"],
        )
        notes = {"why": "w", "entries": {"det_kernel": {"intended_writes": {"mDX": "all"}},
                                         "reduce1_kernel": {"intended_writes": {"mP2": "all"}}}}  # fmt: skip
        self.assertEqual(
            cute_to_kir._entry_notes(notes, ents[0]),
            {"why": "w", "intended_writes": {"mDX": "all"}},
        )
        self.assertEqual(cute_to_kir._entry_notes({"a": 1}, ents[0]), {"a": 1})
        with self.assertRaisesRegex(
            cute_to_kir.Unsupported, "0 of the class's entries"
        ):
            cute_to_kir._entry_notes(notes, "kernel_cutlass_reduce2_kernel_x_0")


class Descriptors(unittest.TestCase):
    """PtxVariant's KIR desc tensors from Facts.descs (tma.py), as Variant.tensors."""

    def test_desc_tensors(self):
        case = {
            "name": "c",
            "kernels": {
                "K": {
                    "tensors": {
                        "mQ": {
                            "segments": {"dim": 0, "offsets": "cu", "per": "batch"},
                            "role": "input",
                        }
                    }
                }
            },
        }
        rec = {
            "callable": "m.K",
            "flags": [],
            "params": [{"name": "mQ", "constexpr": False, "leaves": ["mQ"]}],
        }
        arg = {
            "kind": "tensor",
            "dtype": "bfloat16",
            "shape": [256, 2, 64],
            "stride": [128, 64, 1],
        }
        v = cute_to_kir.PtxVariant(
            case, {"dsl": {"version": "4.4.2"}}, rec, rec["params"], [arg]
        )
        dims = [
            var(f"tma0_mQ.{f}.{j}", 64) for f in ("shape", "stride") for j in range(3)
        ]
        v.descs = {
            "tma0_mQ": {"kind": "host", "base": "mQ", "elem_bytes": 2, "box": [1, 128, 64],
                        "shape": dims[:3], "strides": dims[3:], "uses": ["tma_load"]},
            "bulk_mQ_64": {"kind": "bulk", "base": "mQ", "elem_bytes": 2, "box": [64],
                           "shape": None, "strides": None, "uses": ["tma_load"]},
        }  # fmt: skip
        # the descriptor walks (heads, rows, cols): rows are the segmented tensor dim 0
        v.values = [dict(zip([d["name"] for d in dims], [2, 256, 64, 64, 128, 1]))]
        v.dims = [{"mQ": (arg["shape"], arg["stride"])}]
        host, bulk = [t for t in v.tensors() if t["kind"] == "desc"]
        # innermost first, as the legacy CuTe frontend: (cols, rows, heads)
        self.assertEqual((host["name"], host["segments"]["dim"], host["role"], host["box"]),
                         ("tma0_mQ", 1, "input", [64, 128, 1]))  # fmt: skip
        self.assertEqual([x["name"] for x in host["shape"]],
                         [f"tma0_mQ.shape.{j}" for j in (2, 1, 0)])  # fmt: skip
        self.assertEqual((bulk["segments"], bulk["strides"], len(bulk["shape"])),
                         (None, [c(1, 64)], 1))  # fmt: skip
        v.values[0]["tma0_mQ.stride.1"] = 64  # no unique match: no segments
        self.assertIsNone(v.tensors()[-2]["segments"])
        v.values[0]["tma0_mQ.stride.1"] = (
            128  # (heads, rows, cols) -> (rows, cols) desc
        )
        body = [{"op": "event", "ev": "tma_load", "desc": d, "coords": [c(0), c(1), c(2)][: len(b)],
                 "bar": "mbar_0", "idx": c(0), "loc": "k.py:1"}
                for d, b in (("tma0_mQ", [1, 128, 64]), ("bulk_mQ_64", [64]))]  # fmt: skip
        got = cute_to_kir._innermost_first(body, {"tma0_mQ"})
        self.assertEqual([[x["v"] for x in e["coords"]] for e in got], [[2, 1, 0], [0]])


# A store through a parameter pointer, a generic store into shared memory and a store
# through a pointer loaded from memory (any tensor).
WRITES = kernel(
    """
    ld.param.u64 %rd1, [k_param_0];
    ld.param.u64 %rd2, [k_param_1];
    mov.u32 %r1, %tid.x;
    mul.wide.u32 %rd3, %r1, 4;
    add.s64 %rd4, %rd1, %rd3;
    st.global.b32 [%rd4], %r1;
    mov.u64 %rd5, smem;
    st.b32 [%rd5+8], %r1;
    LOADED
    ret;
""",
    ptrs=("x", "y"),
    scalars=(),
)
PARAMS = [{"ptx": f"k_param_{i}", "kind": "ptr", "name": n, "size": 8, "fields": {}}
          for i, n in enumerate("xy")]  # fmt: skip


class WriteSet(unittest.TestCase):
    def test_named_pointers_only(self):
        self.assertEqual(T.writes(WRITES.replace("LOADED", ""), "k", PARAMS), ["x"])

    def test_loaded_pointer_is_unknown(self):
        loaded = "ld.global.u64 %rd7, [%rd2];\n    st.global.b32 [%rd7], %r1;"
        self.assertIsNone(T.writes(WRITES.replace("LOADED", loaded), "k", PARAMS))

    def test_offset_loaded_from_a_plain_tensor(self):
        # x + y[0] * 4 with y int64 offsets (TLX `tokens = tl.load(Cu + seq)`): a value
        # loaded from a plain tensor (plain_tensors) is no pointer, the store's base is x
        offset = ("ld.global.b64 %rd7, [%rd2];\n    shl.b64 %rd8, %rd7, 2;\n"
                  "    add.s64 %rd9, %rd1, %rd8;\n    st.global.b32 [%rd9], %r1;")  # fmt: skip
        text = WRITES.replace("LOADED", offset)
        self.assertIsNone(T.writes(text, "k", PARAMS))
        self.assertEqual(T.writes(text, "k", PARAMS, plain={"y"}), ["x"])
        # a plain tensor the kernel may write is not (its contents are not the recorded
        # ones): here a store through x + y[0] * 4 may write y too, once y is not plain
        self.assertEqual(T.writes(text, "k", PARAMS, plain={"x", "y"}), ["x"])
        both = offset + "\n    st.global.b32 [%rd2+8], %r1;"
        self.assertIsNone(T.writes(WRITES.replace("LOADED", both), "k", PARAMS,
                                   plain={"y"}))  # fmt: skip

    def test_plain_tensors(self):
        def t(lo, values=None, dtype="int64"):
            a = {"kind": "tensor", "dtype": dtype, "storage": [lo, lo + 64]}
            return a if values is None else {**a, "values": values}

        base = 1 << 40
        snap = {"cu": t(base, [0, 328, 656, -1]),  # offsets and a sentinel
                "tab": t(base + 64, [base + 8]),  # an address of cu's storage
                "big": t(base + 128, [1 << 33]),  # an address of the CPU run's heap
                "f": t(base + 192, dtype="float32"),  # contents not recorded
                "w": t(base + 256, [[1, 2], [3, 4]])}  # fmt: skip
        self.assertEqual(T.plain_tensors([snap]), {"cu", "w"})
        # stale in a launch (an earlier launch writes it), or another launch's contents
        # hold an address: not plain
        self.assertEqual(T.plain_tensors([snap, snap], [set(), {"cu"}]), {"w"})
        other = {**snap, "w": t(base + 256, [base + 300])}
        self.assertEqual(T.plain_tensors([snap, other]), {"cu"})
        # storages that overlap (one inside another's), below 2^32 so only the spans decide:
        # a value in the outer storage past the inner one's end is an address
        nest = {"outer": {"kind": "tensor", "dtype": "int64", "storage": [4096, 65536]},
                "inner": {"kind": "tensor", "dtype": "int64", "storage": [8192, 8256]},
                "p": t(65536, [16384]), "q": t(65600, [100])}  # fmt: skip
        self.assertEqual(T.plain_tensors([nest]), {"q"})

    def test_call_is_unknown(self):
        # A called device function may store anywhere (the op table refuses the call),
        # here into y, which the entry itself never writes.
        func = """
.func store_it(.param .b64 store_it_param_0)
{
    .reg .b32 %r<2>;
    .reg .b64 %rd<2>;
    ld.param.b64 %rd1, [store_it_param_0];
    st.global.b32 [%rd1], %r1;
    ret;
}
"""
        call = """{
    .param .b64 param0;
    st.param.b64 [param0], %rd2;
    call.uni store_it, (param0);
    }"""
        text = WRITES.replace("LOADED", call).replace(
            ".visible .entry", func + ".visible .entry"
        )
        self.assertIsNone(T.writes(text, "k", PARAMS))


# Work fields under the TTGIR gate: `batch` is the shr's result; `head` runs at the same
# place but no instruction holds its value (anchors.py "novalue", e.g. an unused off_h).
GATED = """
    mov.u32 %r1, %tid.x;
    ld.param.u64 %rd1, [k_param_0];
    mov.u32 %r2, %ctaid.y;
    shr.u32 %r3, %r2, 1;
    mul.wide.u32 %rd2, %r3, 4;
    add.s64 %rd3, %rd1, %rd2;
    setp.eq.s32 %p1, %r1, 0;
    @%p1 st.global.b32 [%rd3], %r1;
    ret;
"""


class NoValueAnchor(unittest.TestCase):
    def facts(self, per):
        fn = parse.parse(kernel(GATED, scalars=())).function("k")
        k = next(j for j, i in enumerate(fn.instructions()) if i.text.startswith("shr"))
        at = ("k", k, fn.instructions()[k].line)
        sites = [{"field": "batch", "kind": "assign", "instr": at, "detail": {"reg": "%r3"}},
                 {"field": "head", "kind": "novalue", "instr": at, "detail": {"var": "off_h"}}]  # fmt: skip
        work = {"fields": ["batch", "head"], "mode": "gate", "per": per, "sites": sites}
        return run(GATED, scalars=(), work=work)

    def test_defined_without_value(self):
        # Also where `head` names the segments of a tensor the role does not access.
        for per in ({}, {"head": ["y"]}, {"batch": ["x"]}):
            with self.subTest(per=per):
                f = self.facts(per)
                self.assertEqual(f.refusals, [])
                (w,) = [
                    e for r in f.roles for e in events(r["body"]) if e["ev"] == "work"
                ]
                self.assertEqual(w["fields"]["head"], {"e": "const", "w": 64, "v": -1})
                self.assertEqual(w["fields"]["batch"]["e"], "var")

    def test_refused_where_an_access_needs_its_segment(self):
        (refusal,) = self.facts({"head": ["x"]}).refusals
        self.assertEqual(refusal["kind"], "error")
        self.assertIn("no instruction holds its value", refusal["msg"])
        self.assertIn("the role accesses x", refusal["msg"])


class TtgirAssembly(unittest.TestCase):
    """frontend/ttgir/to_kir.py build_ptx's parts for TMA descriptors and CLC."""

    def test_desc_blocks(self):
        def launch(block):
            return {"args": {"d": {"kind": "desc", "block_shape": block},
                             "x": {"kind": "tensor"}}}  # fmt: skip

        two = [({"name": "a"}, launch([128, 128])), ({"name": "b"}, launch([128, 128]))]
        self.assertEqual(ttgir_to_kir._desc_blocks(two), {"d": [128, 128]})
        two[1] = ({"name": "b"}, launch([128, 64]))
        with self.assertRaisesRegex(
            ttgir_to_kir.KirError, "input b: host descriptor d"
        ):
            ttgir_to_kir._desc_blocks(two)

    def test_desc_tensors(self):
        shape = [{"e": "var", "w": 32, "name": "d.shape.0"}]
        stride = [{"e": "var", "w": 64, "name": "d.stride.0"}]
        descs = {"d": {"kind": "host", "base": "d", "elem_bytes": 2, "box": [64],
                       "shape": shape, "strides": stride, "uses": ["tma_store"]}}  # fmt: skip
        seg = {"dim": 0, "offsets": "off", "per": "batch"}
        (t,) = ttgir_to_kir._desc_tensors(descs, {"d": {"segments": seg}}, {"d"})
        self.assertEqual(
            (t["kind"], t["box"], t["shape"], t["strides"], t["role"], t["segments"]),
            ("desc", [64], shape, stride, "output", seg),
        )
        descs["d"]["kind"] = "bulk"
        with self.assertRaisesRegex(ttgir_to_kir.KirError, "not in the Triton family"):
            ttgir_to_kir._desc_tensors(descs, {}, set())

    def test_clc_tables(self):
        tensors, params = [], []
        ttgir_to_kir._add_clc(tensors, params)
        self.assertEqual([(t["name"], t["kind"], t["metadata"]) for t in tensors],
                         [("__clc_response", "desc", False), ("__clc_schedule", "global", True),
                          ("__clc_launched", "global", True)])  # fmt: skip
        self.assertEqual(len(params), 6)  # shape and stride of 2 + 1 dims


class FloatScalarParams(unittest.TestCase):
    """A scalar parameter the PTX reads with ld.param is a KIR param holding the bits it
    reads (mem.py), and a float compare of it compares those bits
    (interp._float_compare): the TTGIR assembly's inputs (to_kir._input) carry them as
    the launcher packs the host value, so a branch on a float parameter takes the path
    the GPU takes."""

    # `if scale != 0.0: y[tid] = tid` (LLVM reads an f32 parameter into a .b32 register)
    NONZERO = """
    mov.u32 %r1, %tid.x;
    ld.param.u64 %rd1, [k_param_0];
    ld.param.b32 %r9, [k_param_1];
    setp.neu.f32 %p1, %r9, 0f00000000;
    @!%p1 bra $SKIP;
    mul.wide.u32 %rd2, %r1, 4;
    add.s64 %rd3, %rd1, %rd2;
    st.global.b32 [%rd3], %r1;
$SKIP:
    ret;
"""

    @staticmethod
    def values(rec: dict, width: int = 32, arg=None) -> dict:
        """to_kir._input's params of a launch with one scalar parameter `p` (its launch
        record entry `rec`, its argument snapshot's value `arg`, the record's by default)
        of a KIR param of `width` bits."""
        p = {"name": "p", "kind": "scalar", **rec}
        launch = {"index": 0, "grid": [1, 1, 1], "launch": {"params": [p]},
                  "args": {"p": {"kind": "scalar", "value": rec["value"] if arg is None else arg}}}  # fmt: skip
        inp = {"name": "i", "stale_reads": [], "launches": [launch]}
        return ttgir_to_kir._input("i", inp, launch, [{"name": "p", "type": f"i{width}"}],
                                   [], {"constexprs": {}}, {"inputs": []}, set(), {})["params"]  # fmt: skip

    def test_f32_compare_takes_the_gpu_path(self):
        f = run(self.NONZERO, ptrs=("y",), scalars=("p",))
        self.assertEqual(f.refusals, [])
        for value, stores in ((0.18, True), (0.0, False), (-0.0, False), (-2.5, True),
                              (1e-40, True), (float("nan"), True), (float("-inf"), True),
                              (3, True), (True, True), (False, False)):  # fmt: skip
            with self.subTest(value=value):
                params = self.values({"type": "fp32", "size": 4, "value": value})
                trace = evaluate(f, params)
                self.assertEqual(any(t[0] == "gstore" for t in trace), stores)

    def test_16_bit_compares_take_the_gpu_path(self):
        # a .b16 parameter's register is narrow: its i32 param holds the 16 bits
        # zero-extended (expr.lower_narrow); `scale != 0.0` in fp16, `scale == 1.0` in
        # bf16 (whose launcher truncates the float32: 1.006 is 1.0 there)
        for ty, op, const, cases in (
            ("fp16", "neu.f16", 0, ((3e-8, True), (1e-8, False), (-0.0, False),
                                    (-65504, True), (float("nan"), True))),
            ("bf16", "eq.bf16", 0x3F80, ((1.0, True), (1.006, True), (1.0078125, False),
                                         (-1.0, False), (0.18, False))),
        ):  # fmt: skip
            body = self.NONZERO.replace(
                "    ld.param.b32 %r9, [k_param_1];\n    setp.neu.f32 %p1, %r9, 0f00000000;",
                f"    ld.param.b16 %rs1, [k_param_1];\n    mov.b16 %rs2, {const};\n"
                f"    setp.{op} %p1, %rs1, %rs2;",
            )
            f = run(body, ptrs=("y",), scalars=("p",), sizes={"p": 2})
            self.assertEqual((f.refusals, f.params["p"]), ([], 32))
            for value, stores in cases:
                with self.subTest(ty=ty, value=value):
                    params = self.values({"type": ty, "size": 2, "value": value})
                    self.assertTrue(0 <= params["p"] < 1 << 16)
                    trace = evaluate(f, params)
                    self.assertEqual(any(t[0] == "gstore" for t in trace), stores)

    def test_input_values(self):
        for rec, width, want in (
            ({"type": "fp32", "size": 4, "value": 0.18}, 32, 0x3E3851EC),
            ({"type": "fp32", "size": 4, "value": -0.5}, 32, 0xBF000000 - 2**32),
            ({"type": "fp64", "size": 8, "value": 0.18}, 64, 0x3FC70A3D70A3D70A),
            ({"type": "fp64", "size": 8, "value": -0.18}, 64, 0xBFC70A3D70A3D70A - 2**64),
            ({"type": "fp16", "size": 2, "value": -2.0}, 32, 0xC000),
            ({"type": "i32", "size": 4, "value": -7}, 32, -7),
            ({"type": "u32", "size": 4, "value": 3_000_000_000}, 32, 3_000_000_000 - 2**32),
            ({"type": "i16", "size": 2, "value": -1}, 32, 0xFFFF),
            ({"type": "u1", "size": 1, "value": True}, 32, 1),
            ({"type": "u1", "size": 1, "value": True}, 1, 1),  # the legacy translation's i1
            ({"type": "i64", "size": 8, "value": -(2**40)}, 64, -(2**40)),
        ):  # fmt: skip
            with self.subTest(rec=rec, width=width):
                self.assertEqual(self.values(rec, width), {"p": want})
        # a raw-PTX launch: the argument is the parameter's bytes already, signed
        # (frontend/rawptx/dump.py); its record's PTX type does not repack it
        raw = {"type": "f32", "size": 4, "bytes": "000000bf", "value": 0xBF000000}
        self.assertEqual(
            self.values(raw, arg=0xBF000000 - 2**32), {"p": 0xBF000000 - 2**32}
        )
        # no record entry (a dump without launch records): an integer as it is
        p = {"name": "p", "type": "i32"}
        self.assertEqual(ttgir_to_kir._scalar_value("i", p, 5, None), 5)
        # bits LKV does not know: refused, not guessed
        for rec, why in (({"type": "fp16", "size": 2, "value": 1e6}, "beyond the range"),
                         ({"type": "i32", "size": 4, "value": 0.5}, "bits are unknown"),
                         ({"type": "fp8e4nv", "size": 1, "value": 1.0}, "bits are unknown")):  # fmt: skip
            with (
                self.subTest(rec=rec),
                self.assertRaisesRegex(ttgir_to_kir.KirError, f"input i: scalar parameter p: .*{why}"),
            ):  # fmt: skip
                self.values(rec)
        with self.assertRaisesRegex(
            ttgir_to_kir.KirError, "0.5 without a recorded type"
        ):
            ttgir_to_kir._scalar_value("i", p, 0.5, None)

    def test_minimal_kir_values(self):
        # translate.py --kir's KIR: a TTGIR record's host value and a CuTe one's bytes
        f = run(self.NONZERO, ptrs=("y",), scalars=("p",))
        table = [{"ptx": "k_param_0", "kind": "ptr", "name": "y", "size": 8, "fields": {}},
                 {"ptx": "k_param_1", "kind": "scalar", "name": "p", "size": 4, "fields": {}}]  # fmt: skip
        for rec, want in (({"type": "fp32", "size": 4, "value": 0.18}, 0x3E3851EC),
                          ({"type": "b32", "size": 4, "bytes": "000000bf",
                            "value": 0xBF000000}, 0xBF000000 - 2**32)):  # fmt: skip
            record = {"grid": [1, 1, 1], "params": [{"kind": "ptr", "value": 0}, rec]}
            obj = T._minimal_kir(f, "k", record, {}, table)
            self.assertEqual(obj["case"]["inputs"][0]["params"], {"p": want})
            self.assertEqual(T._validate(obj), [])


class Switch(unittest.TestCase):
    def test_values(self):
        # unset or empty: ptx, the default of both families
        for to_kir, default in ((ttgir_to_kir, "ptx"), (cute_to_kir, "ptx")):
            for value, want in (("", default), ("legacy", "legacy"), ("ptx", "ptx")):
                with mock.patch.dict(os.environ, {"LKV_FRONTEND": value}):
                    self.assertEqual(to_kir.frontend(), want)
            with mock.patch.dict(os.environ):
                os.environ.pop("LKV_FRONTEND", None)
                self.assertEqual(to_kir.frontend(), default)
            with mock.patch.dict(os.environ, {"LKV_FRONTEND": "mlir"}):
                self.assertRaises(SystemExit, to_kir.frontend)


if __name__ == "__main__":
    unittest.main()
