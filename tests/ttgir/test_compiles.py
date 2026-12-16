# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""The TTGIR dump compiles each launch under the compiler settings the host has in effect
at the launch, and records generated sources (frontend/ttgir/compiles.py).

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
* a knob set to its default, and a variable that compiles the kernel as the default value
  does (here TRITON_USE_META_WS=0 and DISABLE_MMA_V5=0, which native code reads as
  unset), are no setting: the key of the default compile, recorded as same_as_default;
  DISABLE_MMA_V5=1 changes the TTGIR, a setting with a key of its own;
* settings whose effect LKV does not reproduce (a hook that replaces the cubin stage, a
  jit_cache_hook) refuse every variant of the specialization, naming the setting;
* a jit function the host makes from text it generated (an `unroll_varargs`-style exec
  under a `<...>` file name with linecache patched) is a generated source: its text and
  origin are recorded, a copy is written next to dump.json, and both translations give
  its locations as `<name>:line` (work anchors read the copy); a text that is not the one
  the function was compiled from (replaced since, or an exported function whose source was
  replaced) refuses the specialization; two texts under one file name are two sources and
  two specializations;
* a kernel of the library Triton ships (`triton.tlx.ops`' softmax) is a library source with
  the helper of its subpackage it calls, both copied and named `<triton/...>`, both
  translations locate every event on their lines.
"""

import os
import shutil
import sys
import tempfile
import textwrap
import unittest
from collections.abc import Container, Iterable, Iterator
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

KERNELS = '''
import contextlib
import functools
import os
import linecache

import triton
import triton.language as tl
from triton import knobs
from triton.tlx.ops.kernels.norm._common import _stage_load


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


@triton.jit
def dot_probe(a_ptr, c_ptr, BLOCK: tl.constexpr):
    offs = tl.arange(0, BLOCK)
    a = tl.load(a_ptr + offs[:, None] * BLOCK + offs[None, :])
    tl.store(c_ptr + offs[:, None] * BLOCK + offs[None, :], tl.dot(a, a))


def run_dot(a, c, mma_v5=None):
    # DISABLE_MMA_V5 is read by Triton's native code only (no knob): "1" lowers the dot
    # without tcgen05, "0" reads as unset
    if mma_v5 is not None:
        os.environ["DISABLE_MMA_V5"] = mma_v5
    try:
        dot_probe[(1,)](a, c, BLOCK=64)
    finally:
        os.environ.pop("DISABLE_MMA_V5", None)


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


@triton.jit
def gen_copy(x_ptr, n, BLOCK: tl.constexpr):  # the original the generator copies
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    tl.store(x_ptr + offs, tl.load(x_ptr + offs, mask=offs < n), mask=offs < n)


GEN = """def gen_copy(x_ptr, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    v = tl.load(x_ptr + offs, mask=offs < n)
    tl.store(x_ptr + offs, v + 2, mask=offs < n)
"""
GEN_FILE = "<lkv-gen-copy-1>"
_TEXTS = {}
_getlines = linecache.getlines


def _patched_getlines(filename, module_globals=None):
    if filename in _TEXTS:
        return _TEXTS[filename]
    return _getlines(filename, module_globals)


def make_generated(text=GEN):
    # as unroll_varargs does: compile the text under a made-up file name whose lines
    # linecache returns, exec it in this module's globals, jit the function
    _TEXTS[GEN_FILE] = text.splitlines(keepends=True)
    linecache.getlines = _patched_getlines
    scope = {}
    exec(compile(text, GEN_FILE, "exec"), globals(), scope)
    return triton.jit(scope["gen_copy"])


def run_generated(x, variant=False, stale=False):
    kernel = make_generated(GEN.replace("v + 2", "v + 3") if variant else GEN)
    if stale:  # the file name gets another text after the function was made
        _TEXTS[GEN_FILE] = ("# replaced\\n" + GEN).splitlines(keepends=True)
    kernel[_grid(x)](x, x.numel(), BLOCK=128)


@triton.jit
def edited(x_ptr, n, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    tl.store(x_ptr + offs, tl.load(x_ptr + offs, mask=offs < n) + 1, mask=offs < n)


def run_edited(x):
    edited._unsafe_update_src(edited.src.replace("+ 1", "+ 5"))
    edited[_grid(x)](x, x.numel(), BLOCK=128)


@triton.jit
def calls_library(x_ptr, y_ptr):
    # an exported kernel that loads through the library's helper
    rows = tl.arange(0, 8)
    cols = tl.arange(0, 64)
    idx = rows[:, None] * 64 + cols[None, :]
    x = _stage_load(x_ptr, idx, idx < 512, 8, 64, DIRECT=True, NW=4, TPR=16, V=4)
    tl.store(y_ptr + idx, x, mask=idx < 512)


def run_calls_library(x, y):
    calls_library[(1,)](x, y, num_warps=4)


def run_library(x, y):
    # a kernel of the library Triton ships, launched as its own host code does (an 8 x 64
    # softmax: one CTA of 8 rows, a 16-thread row, vectors of 4)
    from triton.tlx.ops.kernels.norm._softmax import _softmax

    m, n = x.shape
    _softmax[(1,)](x, None, y, m, n, x.stride(), (0, 0), y.stride(), 8, 64, 4, 16, 4, 1,
                   False, num_warps=4, enable_fp_fusion=False)
'''

X = {"dtype": "float32", "shape": [300]}


def case(
    root: Path, entry: str, kernel: str, n_inputs: int = 1, **extra: object
) -> dict:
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


def events(stmts: Iterable[dict]) -> Iterator[dict]:
    for s in stmts:
        if s["op"] == "event":
            yield s
        for k in ("then", "else", "body"):
            yield from events(s.get(k, []))


def locs(kir: dict, kinds: Container[str] = ("gload", "gstore")) -> set:
    return {
        e["loc"] for r in kir["roles"] for e in events(r["body"]) if e["ev"] in kinds
    }


class CompilesTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.root = Path(tempfile.mkdtemp(prefix="lkv_compiles_src_"))
        cls.out = Path(tempfile.mkdtemp(prefix="lkv_compiles_out_"))
        (cls.root / f"{MODULE}.py").write_text(textwrap.dedent(KERNELS))
        cls.lines = (cls.root / f"{MODULE}.py").read_text().splitlines()

    @classmethod
    def tearDownClass(cls) -> None:
        shutil.rmtree(cls.root)
        shutil.rmtree(cls.out)

    def line_of(self, text: str) -> int:
        return next(i for i, s in enumerate(self.lines, 1) if s.startswith(text))

    def dump(self, c: dict, **args: object) -> dict:
        for inp in c["inputs"]:
            inp["args"].update(args)
        return dump.run(c, self.out / c["name"])

    def translate(self, c: dict, frontend: str) -> dict:
        with mock.patch.dict(os.environ, {"LKV_FRONTEND": frontend}):
            return to_kir.translate(self.out / c["name"] / "dump.json", c)

    def test_knobs_set_around_the_launch_are_the_compiles(self) -> None:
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

    def test_settings_that_compile_as_the_defaults_are_none(self) -> None:
        # knobs.nvidia.use_meta_ws = False writes TRITON_USE_META_WS=0: the knob reads as
        # its default and the kernel compiles as without it: the same key, no setting
        plain = self.dump(case(self.root, "run_meta_ws", "ws_probe"), knob=None)
        c = case(self.root, "run_meta_ws", "ws_probe")
        c["name"] += "_false"
        d = self.dump(c, knob=False)
        self.assertEqual(list(d["specs"]), list(plain["specs"]))
        (spec,) = d["specs"].values()
        self.assertEqual(
            spec["compile"], {"same_as_default": {"env": {"TRITON_USE_META_WS": "0"}}}
        )
        # a switch only native code reads: "0" reads as unset (no setting), "1" changes
        # the TTGIR (a setting, a key of its own)
        dot = {"a": {"dtype": "float16", "shape": [64, 64]}, "c": {"dtype": "float16", "shape": [64, 64]}}  # fmt: skip
        keys, records, ttgir = {}, {}, {}
        for value in (None, "0", "1"):
            c = case(self.root, "run_dot", "dot_probe")
            c["name"] += f"_{value}"
            c["inputs"][0]["args"] = {**dot, "mma_v5": value}
            c["intended_writes"] = {"c_ptr": "all"}
            d = dump.run(c, self.out / c["name"])
            ((key, spec),) = d["specs"].items()
            keys[value], records[value] = key, spec.get("compile")
            ttgir[value] = (self.out / c["name"] / spec["ttgir"]).read_text()
        self.assertEqual(keys["0"], keys[None])
        self.assertEqual(
            records["0"], {"same_as_default": {"env": {"DISABLE_MMA_V5": "0"}}}
        )
        self.assertIsNone(records[None])
        self.assertNotEqual(keys["1"], keys[None])
        self.assertEqual(records["1"], {"env": {"DISABLE_MMA_V5": "1"}})
        self.assertNotEqual(ttgir["1"], ttgir[None])

    def test_compile_stage_hook_at_the_launch_is_applied(self) -> None:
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

    def test_warmup_under_a_hook_gives_its_launches_its_kernel(self) -> None:
        c = case(self.root, "run_hooked", "probe")
        c["name"] += "_warmup"
        d = self.dump(c, warmup=True)
        hooked, _plain = (la["spec"] for la in d["inputs"][0]["launches"])
        self.assertIn("stages_hook", d["specs"][hooked]["compile"])
        ptx = (self.out / c["name"] / d["specs"][hooked]["ptx"]).read_text()
        self.assertIn("// lkv-hooked", ptx)

    def test_settings_lkv_does_not_reproduce_refuse_every_variant(self) -> None:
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

    def test_generated_sources_are_sources(self) -> None:
        c = case(self.root, "run_generated", "gen_copy", work={"block": "pid"})
        d = dump.run(c, self.out / c["name"])
        name = "<lkv-gen-copy-1>"
        (key,) = d["specs"]
        self.assertEqual(d["specs"][key]["compile"], {"sources": [name]})
        gen = d["generated_sources"][name]
        self.assertEqual(
            {k: gen[k] for k in ("file", "path", "lines", "functions", "origin")},
            {
                "file": name,
                "path": "generated/lkv-gen-copy-1.py",
                "lines": 5,
                "functions": [{"function": "gen_copy", "line": 1}],
                "origin": {
                    "module": MODULE,
                    "function": "gen_copy",
                    "file": f"fbcode/{MODULE}.py",
                    "line": self.line_of("def gen_copy"),
                },
            },
        )
        copy = (self.out / c["name"] / gen["path"]).read_text()
        self.assertEqual(copy, sys.modules[MODULE].GEN)
        # both translations name the generated lines (load at 4, store at 5, the work
        # field `pid` at 2: the anchors read the copy)
        for frontend in ("ptx", "legacy"):
            with self.subTest(frontend=frontend):
                (kir,) = self.translate(c, frontend).values()
                self.assertIsInstance(kir, dict)
                self.assertEqual(locs(kir), {f"{name}:4", f"{name}:5"})
                every = locs(kir, kinds={e for r in kir["roles"] for e in
                                         (x["ev"] for x in events(r["body"]))})  # fmt: skip
                self.assertTrue(all(loc.startswith(f"{name}:") for loc in every), every)
                self.assertIn(
                    "work", {x["ev"] for r in kir["roles"] for x in events(r["body"])}
                )
        with mock.patch.dict(os.environ, {"LKV_FRONTEND": "ptx"}):
            (nb,) = to_kir.translate_nb(self.out / c["name"] / "dump.json", c).values()
        self.assertIsInstance(nb, dict)

    def test_library_kernels_are_their_own_sources(self) -> None:
        # The kernel and its helper of the same Triton subpackage (triton/tlx/) are library
        # sources; the language's helpers (tl.max, tl.sum: triton/language/) are none, the
        # instructions inlined from them located at their callers' lines.
        lib = "triton/tlx/ops/kernels/norm"
        c = case(self.root, "run_library", "_softmax", intended_writes={"Y": "all"})
        c["inputs"] = [{"name": "i", "args": {"x": {"dtype": "float32", "shape": [8, 64]},
                                              "y": {"dtype": "float32", "shape": [8, 64]}}}]  # fmt: skip
        d = dump.run(c, self.out / c["name"])
        names = [f"<{lib}/_softmax.py>", f"<{lib}/_common.py>"]
        (key,) = d["specs"]
        self.assertEqual(d["specs"][key]["compile"], {"sources": names})
        for name in names:
            gen = d["generated_sources"][name]
            self.assertEqual(
                (gen["kind"], gen["path"]), ("library", f"library/{name[1:-1]}")
            )
            self.assertEqual(gen["origin"]["file"], name[1:-1])
            text = (self.out / c["name"] / gen["path"]).read_text()
            self.assertEqual(len(text.splitlines()), gen["lines"])
        for frontend in ("ptx", "legacy"):
            with self.subTest(frontend=frontend):
                (kir,) = self.translate(c, frontend).values()
                self.assertIsInstance(kir, dict, kir)
                every = locs(kir, kinds={e for r in kir["roles"] for e in
                                         (x["ev"] for x in events(r["body"]))})  # fmt: skip
                self.assertTrue(every)
                self.assertTrue(all(loc.split(":")[0] in names for loc in every), every)
                # the load comes from the helper (_stage_load), the store from the kernel
                self.assertEqual({loc.split(":")[0] for loc in locs(kir)}, set(names))
        # a kernel of the export that calls a library jit function keeps it no source (as
        # before): the load the helper makes is located at the caller's line
        c = case(
            self.root,
            "run_calls_library",
            "calls_library",
            intended_writes={"y_ptr": "all"},
        )
        c["inputs"] = [{"name": "i", "args": {"x": {"dtype": "float32", "shape": [512]},
                                              "y": {"dtype": "float32", "shape": [512]}}}]  # fmt: skip
        d = dump.run(c, self.out / c["name"])
        (key,) = d["specs"]
        self.assertNotIn("compile", d["specs"][key])
        self.assertNotIn("generated_sources", d)
        (kir,) = self.translate(c, "ptx").values()
        self.assertIsInstance(kir, dict, kir)
        self.assertEqual(
            {loc.split(":")[0] for loc in locs(kir)}, {f"fbcode/{MODULE}.py"}
        )

    def test_texts_that_are_not_the_compiled_ones_are_refused(self) -> None:
        for entry, kernel, args, why in (
            ("run_generated", "gen_copy", {"stale": True},
             r"gen_copy comes from <lkv-gen-copy-1>, which is no file, and the text"),
            ("run_edited", "edited", {},
             rf"edited was compiled from a text that is not its file's \(fbcode/{MODULE}.py:"),
        ):  # fmt: skip
            with self.subTest(entry=entry):
                c = case(self.root, entry, kernel)
                c["name"] += "_stale"
                d = self.dump(c, **args)
                (key,) = d["specs"]
                (reason,) = d["specs"][key]["compile"]["unmodeled"]
                self.assertRegex(reason, why)
                err = self.translate(c, "ptx")[key]
                self.assertIsInstance(err, to_kir.KirError)
                self.assertEqual(err.kind, "gap")

    def test_two_texts_under_one_file_name_are_two_sources(self) -> None:
        c = case(self.root, "run_generated", "gen_copy", n_inputs=2)
        c["name"] += "_two"
        c["inputs"][1]["args"]["variant"] = True
        d = dump.run(c, self.out / c["name"])
        first, second = (i["launches"][0]["spec"] for i in d["inputs"])
        self.assertNotEqual(first, second)
        names = [d["specs"][k]["compile"]["sources"] for k in (first, second)]
        self.assertEqual(names[0], ["<lkv-gen-copy-1>"])
        self.assertRegex(names[1][0], r"^<lkv-gen-copy-1@[0-9a-f]{8}>$")
        self.assertEqual(
            {g["file"] for g in d["generated_sources"].values()}, {"<lkv-gen-copy-1>"}
        )
        kirs = self.translate(c, "ptx")
        self.assertEqual(locs(kirs[second]), {f"{names[1][0]}:4", f"{names[1][0]}:5"})


if __name__ == "__main__":
    unittest.main()
