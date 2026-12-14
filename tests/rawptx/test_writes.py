# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Tests of rawptx's write sets of translated launches (assemble.kir_writes, refine_stale)."""

import json
import shutil
import tempfile
import unittest
from collections.abc import Iterable
from pathlib import Path
from types import SimpleNamespace

from ...frontend.rawptx import assemble


def _tensor(storage: int) -> dict:
    return {"kind": "tensor", "storage": [storage, storage + 64], "shape": [16],
            "strides": [1], "storage_offset": 0, "elem_bytes": 4, "data_ptr": storage}  # fmt: skip


def _launch(
    spec: str, index: int, names: list, scratch: str = "", stale: dict | None = None
) -> dict:
    params = [{"i": k, "kind": "ptr", "name": n, "resolved": {"tensor": n, "elem_off": 0}}
              for k, n in enumerate(names)]  # fmt: skip
    if scratch:
        params.append({"i": len(names), "kind": "ptr", "name": scratch, "scratch": True,
                       "resolved": {"tensor": scratch, "elem_off": 0}})  # fmt: skip
    storages = {"o": 100, "m": 200, "s": 300, "y": 400}
    args = {n: _tensor(storages[n]) for n in [*names, *([scratch] if scratch else [])]}
    args["param9"] = {"kind": "scalar", "value": 7}  # an address hint's integer
    return {"spec": spec, "index": index, "args": args, "launch": {"params": params},
            "stale": stale or {}}  # fmt: skip


def _writer(launch: int, param: str) -> dict:
    return {"launch": launch, "kernel": "k0", "param": param}


class RefineStale(unittest.TestCase):
    """Launch 0 (kernel k0) writes o, has the scratch s and reads m and y; launch 1
    (kernel k1) reads m (metadata), o and s, and the host reads y before it. dump.py could
    not bound launch 0's write set, so each of these may hold what launch 0 writes through
    the argument on its storage or through its address hint (param9)."""

    def setUp(self) -> None:
        self.root = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.root)
        k0 = {"specs": {"a": {}}, "inputs": [
            {"name": "i", "launches": [_launch("a", 0, ["o", "m", "y"], scratch="s")]}]}  # fmt: skip
        stale = {"m": [_writer(0, "m"), _writer(0, "param9")], "o": [_writer(0, "o")],
                 "s": [_writer(0, "s")]}  # fmt: skip
        k1 = {"specs": {"b": {}}, "inputs": [
            {"name": "i", "launches": [_launch("b", 1, ["m", "o", "s"], stale=stale)],
             "stale_reads": [{"op": "item", "loc": "h.py:3", "after": 1,
                              "writers": [_writer(0, "y"), _writer(0, "param9")]}]}]}  # fmt: skip
        self.kernels = [{"dir": "k0", "entry": "k0"}, {"dir": "k1", "entry": "k1"}]
        for name, dump in (("k0", k0), ("k1", k1)):
            (self.root / name).mkdir()
            (self.root / name / "dump.json").write_text(json.dumps(dump))
        self.kir(["o"])

    def kir(
        self,
        outputs: list,
        kind: str = "global",
        more: Iterable[tuple[str, str]] = (),
        roles: Iterable[dict] = (),
    ) -> None:
        tensors = [{"name": n, "kind": kind, "role": "output"} for n in outputs]
        tensors.append({"name": "m", "kind": "global", "role": "input"})
        tensors += [{"name": n, "kind": "global", "role": r} for n, r in more]
        (self.root / "k0" / "a.kir.json").write_text(json.dumps({"tensors": tensors,
                                                                  "roles": list(roles)}))  # fmt: skip

    def stale(self) -> tuple:
        k1 = json.loads((self.root / "k1" / "dump.json").read_text())
        inp = k1["inputs"][0]
        la = inp["launches"][0]
        return ({n: [e["param"] for e in es] for n, es in la["stale"].items()},
                [[e["param"] for e in r["writers"]] for r in inp["stale_reads"]])  # fmt: skip

    def test_translated_launch_writes_its_outputs_and_scratch(self) -> None:
        # launch 0's P0 KIR writes o: the entries of o and of the scratch s stand; those
        # of m, y and the address hint go (m is no longer stale, nor is the host read)
        got = {"k0": {("p0", "a"): SimpleNamespace(kind="kir")}}
        self.assertEqual(assemble.refine_stale(self.root, self.kernels, got), {"k1"})
        self.assertEqual(self.stale(), ({"o": ["o"], "s": ["s"]}, []))
        # a second round changes nothing
        self.assertEqual(assemble.refine_stale(self.root, self.kernels, got), set())

    def test_claims_and_workspaces_are_writes(self) -> None:
        # launch 0 also claims on m (a gclaim on a tensor the case calls input) and has the
        # workspace y: their entries stand (their storages may hold what launch 0 wrote), so
        # launch 1 does not read m's CPU snapshot as metadata; only the hint's goes
        claim = {"op": "event", "ev": "gclaim", "tensor": "m", "loc": "k.py:1"}
        body = [{"op": "for", "var": "i", "body": [claim]}]
        self.kir(["o"], more=[("y", "workspace")], roles=[{"name": "r", "body": body}])
        got = {"k0": {("p0", "a"): SimpleNamespace(kind="kir")}}
        self.assertEqual(assemble.refine_stale(self.root, self.kernels, got), {"k1"})
        self.assertEqual(self.stale(), ({"m": ["m"], "o": ["o"], "s": ["s"]}, [["y"]]))

    def test_untranslated_launch_keeps_every_entry(self) -> None:
        want = ({"m": ["m", "param9"], "o": ["o"], "s": ["s"]}, [["y", "param9"]])
        for got in ({}, {"k0": {("p0", "a"): SimpleNamespace(kind="gap")}}):
            self.assertEqual(assemble.refine_stale(self.root, self.kernels, got), set())
            self.assertEqual(self.stale(), want)

    def test_written_descriptor_keeps_every_entry(self) -> None:
        # a KIR desc tensor names no base: such a launch's write set stays unknown
        self.kir(["d"], kind="desc")
        got = {"k0": {("p0", "a"): SimpleNamespace(kind="kir")}}
        self.assertEqual(assemble.kir_writes(self.root, "k0", json.loads(
            (self.root / "k0" / "dump.json").read_text()), got["k0"]), {})  # fmt: skip
        self.assertEqual(assemble.refine_stale(self.root, self.kernels, got), set())

    def test_launch_without_an_output_keeps_every_entry(self) -> None:
        # an output the launch has no tensor argument for: its write set stays unknown
        self.kir(["o", "z"])
        got = {"k0": {("p0", "a"): SimpleNamespace(kind="kir")}}
        self.assertEqual(assemble.refine_stale(self.root, self.kernels, got), set())
