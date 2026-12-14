# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Tests of rawptx's tensor naming (host.py) and the per-spec launch rewrites (assemble.py)."""

import unittest

from ...frontend.rawptx import assemble, host


def _comprehension(tables: list[object]) -> list[object]:
    return [t for t in tables]


def _loop(xs: list[int]) -> int:
    out = 0
    for t in xs:
        out += t
    return out


class Naming(unittest.TestCase):
    def test_loop_and_comprehension_targets(self) -> None:
        self.assertIn("t", host._loop_vars(_comprehension.__code__))
        self.assertIn("t", host._loop_vars(_loop.__code__))
        self.assertNotIn("out", host._loop_vars(_loop.__code__))

    def test_bindings_rank_loop_variables_last(self) -> None:
        t = object()
        # `for t in (scr, wscr, plan)`: wscr itself, before the loop variable t
        names = host._bindings(
            {"t": t, "wscr": t, "plan": object()}, t, frozenset({"t"})
        )
        self.assertEqual(names, ["wscr", "t"])
        # `[t.data_ptr() for t in tables]`: the element of tables, before t
        names = host._bindings({"t": t, "tables": [object(), t]}, t, frozenset({"t"}))
        self.assertEqual(names, ["tables_1", "t"])
        # public names before private ones (cleaned of their underscores)
        names = host._bindings({"_y": t, "x": t}, t)
        self.assertEqual(names, ["x", "y"])


def _launch(names: list, args: dict) -> dict:
    params = [{"i": k, "kind": "ptr", "name": n, "resolved": {"tensor": n, "elem_off": 0},
               "tensor": [{"tensor": n}]} for k, n in enumerate(names)]  # fmt: skip
    return {"launch": {"params": params}, "args": args, "stale": {}}


def _tensor(storage: int, **kw) -> dict:
    return {"kind": "tensor", "storage": [storage, storage + 64], "shape": [4],
            "strides": [1], "storage_offset": 0, "elem_bytes": 4, "data_ptr": storage, **kw}  # fmt: skip


class LaunchRewrites(unittest.TestCase):
    def test_names_unified_by_position(self) -> None:
        # the second launch passes other tensors, which its host variables name otherwise
        first = _launch(["beta", "cu"], {"beta": _tensor(0), "cu": _tensor(64)})
        second = _launch(["beta_u", "cu"], {"beta_u": _tensor(128), "cu": _tensor(64)})
        second["stale"] = {"beta_u": [{"launch": 0}]}
        out = assemble.unify_names([({"name": "a"}, first), ({"name": "b"}, second)])
        la = out[1][1]
        self.assertEqual(la["launch"]["params"][0]["resolved"]["tensor"], "beta")
        self.assertEqual(la["launch"]["params"][0]["name"], "beta")
        self.assertIs(la["args"]["beta"], la["args"]["beta_u"])
        self.assertEqual(la["stale"]["beta"], [{"launch": 0}])
        self.assertEqual(second["launch"]["params"][0]["name"], "beta_u")  # a copy

    def test_name_of_another_tensor_is_kept(self) -> None:
        first = _launch(["x", "y"], {"x": _tensor(0), "y": _tensor(64)})
        second = _launch(["y", "x"], {"x": _tensor(0), "y": _tensor(64)})
        out = assemble.unify_names([({"name": "a"}, first), ({"name": "b"}, second)])
        names = [p["resolved"]["tensor"] for p in out[1][1]["launch"]["params"]]
        self.assertEqual(names, ["y", "x"])  # param_table leaves both unnamed

    def test_recorded_view_is_its_own_allocation(self) -> None:
        view = _tensor(0, storage_offset=3, data_ptr=12, values=[1, 2, 3, 4])
        plain = _tensor(64, values=[5, 6, 7, 8])
        floats = _tensor(128, storage_offset=2, data_ptr=136)  # no recorded contents
        la = {"launch": {"params": []}, "args": {"v": view, "p": plain, "f": floats}}
        ((_, out),) = assemble.views_as_allocations([({"name": "a"}, la)])
        self.assertEqual((out["args"]["v"]["storage_offset"], out["args"]["v"]["storage"]),
                         (0, [12, 28]))  # fmt: skip
        self.assertEqual(
            out["args"]["v"]["view_of"], {"storage": [0, 64], "storage_offset": 3}
        )
        self.assertEqual(out["args"]["p"], plain)
        self.assertEqual(out["args"]["f"]["storage_offset"], 2)
        self.assertEqual(view["storage_offset"], 3)  # a copy
