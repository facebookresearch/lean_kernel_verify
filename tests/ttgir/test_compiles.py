# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""The TTGIR dump compiles each launch under the compiler settings the host has in effect
at the launch (frontend/ttgir/compiles.py).

    buck2 test fbcode//lean_kernel_verify/tests/ttgir:test_compiles

Each test writes a kernel module plus its host functions into a temporary source tree,
runs the real dump (CPU host run, launch capture, compile for sm_100) and checks dump.json
and what to_kir makes of it, in the PTX translation and in the legacy TTGIR one:

* a knob the host sets around a launch (`knobs.nvidia.use_meta_ws`, which the NVIDIA
  backend reads when it builds the TTGIR pipeline) is the compile's, and recorded; a later
  launch of the same kernel-cache entry runs that kernel, also in a later input, as
  Triton's cache gives it on the GPU;
* a compile-stage hook installed around a launch (here one that rewrites the PTX stage)
  is applied, and recorded with the stages it replaced; a launch after it is removed is a
  specialization of its own; a warmup under the hook gives the launches of its entry its
  kernel; the legacy translation refuses the hooked specialization (its TTGIR is not
  what runs), the PTX translation translates it;
* settings whose effect LKV does not reproduce (a hook that replaces the cubin stage, a
  jit_cache_hook) refuse every variant of the specialization, naming the setting.
"""

import os
import shutil
import sys
import tempfile
import textwrap
import unittest
from pathlib import Path
from types import ModuleType
from unittest import mock

if __package__ in (None, ""):
    # Run as a script (with torch and Triton importable): the project root becomes the
    # package `lkv_root`, so the relative imports below resolve as in the buck target.
    sys.dont_write_bytecode = True
    _root = ModuleType("lkv_root")
    _root.__path__ = [str(Path(__file__).resolve().parents[2])]
    sys.modules["lkv_root"] = _root
    __package__ = "lkv_root.tests.ttgir"  # noqa: A001

from ...frontend.ttgir import dump, to_kir

MODULE = "lkv_host_compile"

KERNELS = """
import contextlib
import functools

import triton
import triton.language as tl
from triton import knobs


@triton.jit
def probe(x_ptr, n, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    v = tl.load(x_ptr + offs, mask=offs < n)
    tl.store(x_ptr + offs, v + 1, mask=offs < n)


def _grid(x, block=128):
    return (triton.cdiv(x.numel(), block),)


@triton.jit
def ws_probe(x_ptr, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    for i in tl.range(0, 2, warp_specialize=True):
        offs = (pid * 2 + i) * BLOCK + tl.arange(0, BLOCK)
        tl.store(x_ptr + offs, tl.load(x_ptr + offs, mask=offs < n) + 1, mask=offs < n)


def run_meta_ws(x, again=False, knob=True):
    # the NVIDIA backend reads use_meta_ws when it builds the TTGIR pipeline (module
    # attribute ttg.use_meta_ws); `again`: the same launch once more after the scope;
    # `knob` None: no knob set
    with knobs.nvidia.scope():
        if knob is not None:
            knobs.nvidia.use_meta_ws = knob
        ws_probe[_grid(x, 256)](x, x.numel(), BLOCK=128)
    if again:
        ws_probe[_grid(x, 256)](x, x.numel(), BLOCK=128)


def _marked(make_ptx, src, metadata):
    return make_ptx(src, metadata).replace(".target", "// lkv-hooked\\n.target", 1)


def ptx_hook(*args):
    if not args:
        return "lkv-ptx-hook", "lkv-ptx-hook"
    args[1]["ptx"] = functools.partial(_marked, args[1]["ptx"])


def cubin_hook(*args):
    if not args:
        return "lkv-cubin-hook", "lkv-cubin-hook"
    make_cubin = args[1]["cubin"]
    args[1]["cubin"] = lambda src, metadata: make_cubin(src, metadata)


@contextlib.contextmanager
def stage_hook(hook):
    prev = knobs.runtime.add_stages_inspection_hook
    knobs.runtime.add_stages_inspection_hook = hook
    try:
        yield
    finally:
        knobs.runtime.add_stages_inspection_hook = prev


def run_hooked(x, hook="ptx", warmup=False):
    with stage_hook({"ptx": ptx_hook, "cubin": cubin_hook}[hook]):
        if warmup:
            probe.warmup(x, x.numel(), BLOCK=128, grid=_grid(x))
        probe[_grid(x)](x, x.numel(), BLOCK=128)
    probe[_grid(x)](x, x.numel(), BLOCK=128)  # after the hook: a key of its own


def run_cache_hook(x):
    prev = knobs.runtime.jit_cache_hook
    knobs.runtime.jit_cache_hook = lambda **kwargs: False
    try:
        probe[_grid(x)](x, x.numel(), BLOCK=128)
    finally:
        knobs.runtime.jit_cache_hook = prev
"""

X = {"dtype": "float32", "shape": [300]}


def case(root: Path, entry: str, kernel: str, n_inputs: int = 1, **extra) -> dict:
    return {
        "name": f"test_compiles_{entry}",
        "src_root": str(root),
        "module": MODULE,
        "entry": entry,
        "kernel": kernel,
        "num_sms": 2,
        "intended_writes": {"x_ptr": "all"},
        "inputs": [{"name": f"in{i}", "args": {"x": X}} for i in range(n_inputs)],
        **extra,
    }


def events(stmts):
    for s in stmts:
        if s["op"] == "event":
            yield s
        for k in ("then", "else", "body"):
            yield from events(s.get(k, []))


def locs(kir: dict, kinds=("gload", "gstore")) -> set:
    return {
        e["loc"] for r in kir["roles"] for e in events(r["body"]) if e["ev"] in kinds
    }


class CompilesTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.root = Path(tempfile.mkdtemp(prefix="lkv_compiles_src_"))
        cls.out = Path(tempfile.mkdtemp(prefix="lkv_compiles_out_"))
        (cls.root / f"{MODULE}.py").write_text(textwrap.dedent(KERNELS))
        cls.lines = (cls.root / f"{MODULE}.py").read_text().splitlines()

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.root)
        shutil.rmtree(cls.out)

    def line_of(self, text: str) -> int:
        return next(i for i, s in enumerate(self.lines, 1) if s.startswith(text))

    def dump(self, c: dict, **args) -> dict:
        for inp in c["inputs"]:
            inp["args"].update(args)
        return dump.run(c, self.out / c["name"])

    def translate(self, c: dict, frontend: str) -> dict:
        with mock.patch.dict(os.environ, {"LKV_FRONTEND": frontend}):
            return to_kir.translate(self.out / c["name"] / "dump.json", c)

    def test_knobs_set_around_the_launch_are_the_compiles(self):
        c = case(self.root, "run_meta_ws", "ws_probe", n_inputs=2)
        c["inputs"][0]["args"]["again"] = True
        c["inputs"][1]["args"]["knob"] = None
        d = dump.run(c, self.out / c["name"])
        (key,) = d["specs"]
        self.assertEqual(
            d["specs"][key]["compile"],
            {"knobs": {"nvidia.use_meta_ws": True}, "env": {"TRITON_USE_META_WS": "1"}},
        )
        ttgir = (self.out / c["name"] / d["specs"][key]["ttgir"]).read_text()
        self.assertIn("ttg.use_meta_ws = true", ttgir)
        # the launch after the scope, and the next input's without the knob, have the first
        # launch's kernel-cache entry: they run its kernel (Triton's cache hit)
        self.assertEqual(
            [[la["spec"] for la in i["launches"]] for i in d["inputs"]],
            [[key, key], [key]],
        )
        (kir,) = self.translate(c, "ptx").values()
        self.assertIsInstance(kir, dict)
        # the same launches without the knob: the defaults, no record, another key
        c = case(self.root, "run_meta_ws", "ws_probe")
        c["name"] += "_without"
        d = self.dump(c, knob=None)
        (plain,) = d["specs"]
        self.assertNotEqual(plain, key)
        self.assertNotIn("compile", d["specs"][plain])
        ttgir = (self.out / c["name"] / d["specs"][plain]["ttgir"]).read_text()
        self.assertIn("ttg.use_meta_ws = false", ttgir)

    def test_compile_stage_hook_at_the_launch_is_applied(self):
        c = case(self.root, "run_hooked", "probe")
        d = dump.run(c, self.out / c["name"])
        (inp,) = d["inputs"]
        hooked, plain = (la["spec"] for la in inp["launches"])
        self.assertNotEqual(hooked, plain)
        rec = d["specs"][hooked]["compile"]
        self.assertEqual(
            rec,
            {
                "stages_hook": {
                    "hook": {
                        "function": f"{MODULE}.ptx_hook",
                        "source": f"fbcode/{MODULE}.py:{self.line_of('def ptx_hook')}",
                    },
                    "key": ["lkv-ptx-hook", "lkv-ptx-hook"],
                    "replaced": ["ptx"],
                    "added": [],
                    "removed": [],
                }
            },
        )
        self.assertNotIn("compile", d["specs"][plain])
        ptx = {
            k: (self.out / c["name"] / s["ptx"]).read_text()
            for k, s in d["specs"].items()
        }
        self.assertIn("// lkv-hooked", ptx[hooked])
        self.assertNotIn("// lkv-hooked", ptx[plain])
        # the PTX translation reads the hooked PTX; the TTGIR translation refuses it
        kirs = self.translate(c, "ptx")
        self.assertIsInstance(kirs[hooked], dict)
        self.assertIsInstance(kirs[plain], dict)
        legacy = self.translate(c, "legacy")
        self.assertIsInstance(legacy[plain], dict)
        self.assertIsInstance(legacy[hooked], to_kir.KirError)
        self.assertEqual(legacy[hooked].kind, "gap")
        self.assertRegex(
            str(legacy[hooked]), r"replaced the \['ptx'\] stage.*TTGIR is not what runs"
        )

    def test_warmup_under_a_hook_gives_its_launches_its_kernel(self):
        c = case(self.root, "run_hooked", "probe")
        c["name"] += "_warmup"
        d = self.dump(c, warmup=True)
        hooked, _plain = (la["spec"] for la in d["inputs"][0]["launches"])
        self.assertIn("stages_hook", d["specs"][hooked]["compile"])
        ptx = (self.out / c["name"] / d["specs"][hooked]["ptx"]).read_text()
        self.assertIn("// lkv-hooked", ptx)

    def test_settings_lkv_does_not_reproduce_refuse_every_variant(self):
        for entry, args, why in (
            (
                "run_hooked",
                {"hook": "cubin"},
                r"hook .*cubin_hook.* changes the stages after `ptx`",
            ),
            ("run_cache_hook", {}, r"a jit_cache_hook .* is installed"),
        ):
            with self.subTest(entry=entry):
                c = case(self.root, entry, "probe")
                c["name"] += "_unmodeled"
                d = self.dump(c, **args)
                key = d["inputs"][0]["launches"][0]["spec"]
                (reason,) = d["specs"][key]["compile"]["unmodeled"]
                self.assertRegex(reason, why)
                for frontend in ("ptx", "legacy"):
                    err = self.translate(c, frontend)[key]
                    self.assertIsInstance(err, to_kir.KirError, frontend)
                    self.assertEqual(err.kind, "gap")
                    self.assertRegex(str(err), "does not reproduce.*" + why)
                with mock.patch.dict(os.environ, {"LKV_FRONTEND": "ptx"}):
                    nb = to_kir.translate_nb(self.out / c["name"] / "dump.json", c)
                self.assertIsInstance(nb[key], to_kir.KirError)


if __name__ == "__main__":
    unittest.main()
