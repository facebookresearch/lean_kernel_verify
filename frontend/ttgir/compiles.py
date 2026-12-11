# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""The compiles of the TLX/Triton dump: each launched specialization is compiled at its
launch, under the compiler settings the host has in effect there, and the dump records
what Triton compiled it from (references/frontend_ttgir.md, patch 6, "Compiler settings
at the launch" and "Generated sources").

Triton compiles a launch inside `JITFunction.run` (`_do_compile`), while the host code that
launched is running, and part of what it compiles under is read at that moment, not from
the launch's options: the knobs (`triton.knobs.*`, e.g. `knobs.nvidia.use_meta_ws`, which
the NVIDIA backend reads when it builds the TTGIR pipeline), the environment and an
installed compile-stage hook (`knobs.runtime.add_stages_inspection_hook`, which may replace
stages, e.g. rewrite the PTX). Host code sets them around a launch (`with
knobs.nvidia.scope(): ...`), so capture.py compiles each launch there, once per
kernel-cache entry, as Triton does: a later launch with the same entry runs the kernel
compiled for the first one, whatever the settings are then (Triton's in-memory cache key
holds the specialization, the options and the hook's hash, not the knobs).

`Compiles.compile` returns the compiled kernel and its record (dump.json
`specs[...].compile`), with only the non-empty fields of:

  knobs        knob values that differ from the dump's own (the baseline, taken before
               the kernel module is imported, so a module that sets a knob at import
               counts), as {"group.name": value};
  env          compiler switches (host_env.is_compiler_switch, every knob's variable and the
               variables Triton's native code reads) whose values differ from the
               baseline's, {name: value, or None if unset};
  stages_hook  the installed hook: its function and source line, the key it gave Triton
               and the stages it replaced, added or removed (observed around Triton's own
               calls of the hook);
  same_as_default  {"env": switches} whose values differ from the baseline's while every
               knob reads the same (e.g. TRITON_USE_META_WS=0, which setting
               knobs.nvidia.use_meta_ws = False writes) and that compile the kernel as the
               baseline values do (compiled once more under those to check: TTGIR, PTX
               and metadata the same): no setting, so not part of the key;
  sources      the generated and library sources the kernel was compiled from (below), by
               KIR name;
  unmodeled    settings whose effect the analysis does not reproduce, each with the
               reason (to_kir refuses every variant of such a spec, a gap): a hook that
               changes the stage list or the `cubin` stage (the GPU's binary need not come
               from the analyzed PTX), Triton's IR override (TRITON_KERNEL_OVERRIDE or an
               `ir_override` option: stages read from files the export does not hold), a
               `jit_cache_hook` (on the GPU it runs first and may skip the compile and the
               launch), a function compiled from a text that is not its file's.

Generated sources. Triton compiles each jit function from its source text
(`JITCallable.src`, derived from the lines `inspect` gives for the function) and names its
locations by the function's file and line. Host code may make a jit function at run time
from text it generated: `unroll_varargs` compiles an unrolled copy of a kernel under the
file name `<unroll_varargs-NAME-N>`, with `linecache.getlines` patched so that `inspect`
finds the text. While a launch compiles, every jit function Triton parses is recorded. One
whose file is under the export root must have been compiled from that file: its lines when
the JITFunction was made are the file's lines at that position, and its `src` is what Triton
derives from them (checked, else unmodeled). One whose file does not exist is a generated
source: the text Python's linecache holds for the file name is recorded, after the same
check against it, with its origin (the module whose globals it was made in, that module's
file and the line of a function of the same name there, the original a generator such as
unroll_varargs copies). Functions in other files (the Triton library, other packages) are
no analyzed sources, as before. dump.py writes each generated source to
<out>/generated/<name>.py and lists it in dump.json `generated_sources`; the translations
read it as a source, its KIR locations `<name>:line` (to_kir.py, generated_files).

Library kernels. A kernel that is itself defined in the Triton package (host code launches
a kernel of the library Triton ships, e.g. `triton.tlx.ops.kernels.mm.sm100`'s
`matmul_kernel_tma_ws_blackwell`) has no line in the export, so none of its locations
would name an analyzed source. Its file, and the file of every jit function it calls in the
same top-level subpackage of `triton` (`triton/tlx/` there), are then library sources,
recorded as generated sources are (the same check that the function was compiled from the
file's text; `kind` "library", KIR name `<triton/...>` by the module path as imported, a
copy under <out>/library/). The functions of other subpackages, the language's own helpers
(`triton/language/`) among them, stay no sources: an instruction inlined from one is
located at its caller's line, as for an exported kernel.
"""

import ast
import contextlib
import functools
import hashlib
import linecache
import os
import re
import tempfile
import textwrap
import time
import tokenize
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, cast

import triton
from triton import knobs

# triton._C.libtriton is Triton's native extension module; it ships no type stubs.
# pyrefly: ignore [missing-import]
from triton._C.libtriton import get_cache_invalidating_env_vars
from triton.compiler import ASTSource, compile as triton_compile
from triton.runtime.jit import JITCallable, JITFunction

from . import gpu_free
from .host_env import is_compiler_switch

# The NVIDIA backend's stages in order (CUDABackend.add_stages). A hook may replace those up
# to `ptx`: the analyzed PTX is then the replaced stage's output, the text ptxas assembles.
STAGES = ("ttir", "ttgir", "llir", "ptx", "cubin")
PTX_STAGES = STAGES[:4]
# Stages after `ttgir`: replaced, the TTGIR the legacy translation reads is not what runs.
AFTER_TTGIR = ("llir", "ptx")

_MISSING = object()


def _groups() -> dict:
    """The knob groups (`triton.knobs.nvidia`, ...), by name."""
    return {n: o for n, o in vars(knobs).items() if isinstance(o, knobs.base_knobs)}


def knob_state() -> dict:
    """The value of every knob ({"group.name": value}): the knobs a group declares and
    any set on it, as the compiler reads them (from the group, else its environment
    variable, else the default). A tool path (`knobs.nvidia.ptxas`, ...) is its setting,
    not the tool it resolves to (resolving runs the tool)."""
    out = {}
    for g, o in _groups().items():
        cls = type(o)
        try:
            names = set(getattr(cls, "__annotations__", {}))
        except Exception:  # noqa: BLE001 - annotations that do not evaluate: none
            names = set()
        names |= set(vars(o))
        for k in sorted(names):
            d = cls.__dict__.get(k)
            if isinstance(d, knobs.env_nvidia_tool):
                out[f"{g}.{k}"] = vars(o).get(k, os.environ.get(d.key))
                continue
            if (
                k.startswith("_")
                or isinstance(d, property)
                or (callable(d) and not isinstance(d, knobs.env_base))
            ):
                continue
            try:
                out[f"{g}.{k}"] = getattr(o, k)
            except Exception as e:  # noqa: BLE001 - a knob whose value cannot be read
                out[f"{g}.{k}"] = f"<unreadable: {type(e).__name__}>"
    return out


def _knob_variables() -> frozenset:
    return frozenset(
        d.key for o in _groups().values() for d in o.knob_descriptors.values()
    )


def env_state() -> dict:
    """The compiler switches of the process environment: host_env's (TRITON_*, ...), every
    knob's variable (e.g. CC) and every variable Triton's native code reads that is set
    (libtriton's cache-invalidating ones, e.g. DISABLE_MMA_V5)."""
    names = _knob_variables() | set(get_cache_invalidating_env_vars())
    return {k: v for k, v in os.environ.items() if is_compiler_switch(k) or k in names}


def _same(a, b) -> bool:
    if a is b:
        return True
    try:
        return type(a) is type(b) and bool(a == b)
    except Exception:  # noqa: BLE001 - a value without a usable ==: not the same
        return False


def describe(v, root: Path | None = None):
    """A JSON value for a knob value: plain values as they are, a function by name and
    source line (`fbcode/<path below root>:line` for a file under the export root), anything
    else by its repr."""
    if v is None or isinstance(v, (bool, int, float, str)):
        return v
    if isinstance(v, (list, tuple)):
        return [describe(x, root) for x in v]
    if isinstance(v, functools.partial):
        return {"partial": describe(v.func, root)}
    code = getattr(v, "__code__", None)
    if code is not None:
        name = f"{getattr(v, '__module__', '?')}.{getattr(v, '__qualname__', '?')}"
        path = Path(code.co_filename)
        where = _rel(path.resolve(), root) if root and path.is_file() else str(path)
        return {"function": name, "source": f"{where}:{code.co_firstlineno}"}
    return repr(v)[:200]


def named(desc) -> str:
    """A described value (describe) for a message: a function as `module.name (file:line)`."""
    if isinstance(desc, dict) and "function" in desc:
        return f"{desc['function']} ({desc['source']})"
    if isinstance(desc, dict) and "partial" in desc:
        return f"partial({named(desc['partial'])})"
    return str(desc)


@dataclass
class Generated:
    """A generated source: `file`, Triton's name of it (the PTX `.file`, the TTGIR
    location), `name`, its name in KIR locations, its text, and where it was made."""

    file: str
    name: str
    text: str
    origin: dict
    functions: list = field(default_factory=list)  # [{"function", "line"}]
    kind: str = "generated"  # or "library": a file of the Triton package (module doc)

    @property
    def sha256(self) -> str:
        return hashlib.sha256(self.text.encode()).hexdigest()

    def path(self) -> str:
        """Its file below the dump's output directory."""
        if self.kind == "library":  # <triton/...>: its module path
            return f"library/{self.name.strip('<>')}"
        stem = re.sub(r"[^\w.@-]", "_", self.name.strip("<>")) or "source"
        return f"generated/{stem}.py"

    def entry(self) -> dict:
        return {
            "file": self.file,
            "path": self.path(),
            "sha256": self.sha256,
            "lines": len(self.text.splitlines()),
            "functions": self.functions,
            "origin": self.origin,
            **({"kind": self.kind} if self.kind != "generated" else {}),
        }


def _derived_src(raw: list) -> str | None:
    """The source JITCallable derives from the lines inspect gave for its function: dedented,
    from the `def` on."""
    src = textwrap.dedent("".join(raw))
    m = re.search(r"^def\s+\w+\s*\(", src, re.MULTILINE)
    return src[m.start() :] if m else None


def _compiled_from(fn, lines: list) -> bool:
    """fn was compiled from `lines` (a file's text, line by line with line ends): the lines
    inspect gave when the JITFunction was made are at that position there, and its source is
    what Triton derives from them (not replaced since, e.g. by `_unsafe_update_src`)."""
    raw, start = list(fn.raw_src), fn.starting_line_number
    return lines[start - 1 : start - 1 + len(raw)] == raw and fn.src == _derived_src(
        raw
    )


def _rel(path: Path, root: Path) -> str:
    return (
        f"fbcode/{path.relative_to(root)}" if path.is_relative_to(root) else str(path)
    )


def _file_lines(path: Path) -> list:
    """A file's lines as linecache reads them for inspect (its encoding, universal newlines,
    a final line end added)."""
    with tokenize.open(path) as f:
        lines = f.readlines()
    if lines and not lines[-1].endswith("\n"):
        lines[-1] += "\n"
    return lines


class Compiles:
    """The compiles of one dump (target: a gpu_free.TARGETS key; root: the export). Make it
    after gpu_free.install (the frontend's own knob settings are the baseline) and before
    the kernel module is imported."""

    def __init__(self, root: Path, target: str):
        self.root = Path(root).resolve()
        self.target = target
        self.knobs0 = knob_state()
        self.env0 = env_state()
        self.triton_dir = Path(triton.__file__).resolve().parent
        # (as imported: a link tree may map files from elsewhere into the package)
        self.triton_pkg = Path(triton.__file__).parent
        self.generated: dict = {}  # KIR name -> Generated, the run's
        # Kernel-cache entry (id(jit), device key, cache key) -> (jit, kernel, record) of
        # the run's launch compiles (capture.Capture.kernel), for every input: the inputs
        # run like consecutive calls of one process, whose cache Triton keeps. The jit is
        # kept so that its id is not reused.
        self.by_entry: dict = {}

    def compile(self, jit, signature, constexprs, attrs, options: dict) -> tuple:
        """The compile JITFunction makes for a launch on the target GPU, now, under the
        settings now in effect: (CompiledKernel, record, seconds)."""
        record: dict = {"knobs": self._knobs(), "env": self._env(), "unmodeled": []}
        self._jit_hooks(record)
        if knobs.compilation.override:
            record["unmodeled"].append(
                "TRITON_KERNEL_OVERRIDE (knobs.compilation.override) replaces stages with "
                "files of the override directory, which the export does not hold"
            )
        if options.get("ir_override"):
            record["unmodeled"].append(
                f"the option ir_override={options['ir_override']!r} replaces a stage with "
                "a file the export does not hold"
            )
        parsed: list = []
        t0 = time.time()
        with _parses(parsed), _observed_hook(record, self.root):
            kernel = triton_compile(
                ASTSource(jit, signature, constexprs, attrs),
                target=gpu_free.TARGETS[self.target],
                options=options,
            )
        seconds = time.time() - t0
        self._sources(parsed, record, jit)
        record = {k: v for k, v in record.items() if v}
        if record.get("env") and not set(record) & {
            "knobs",
            "stages_hook",
            "unmodeled",
        }:
            # Only switches differ, the knobs read the same: compiled under the
            # frontend's values as well, the same kernel makes them no setting.
            same = self._same_under(record["env"], kernel, jit, signature, constexprs, attrs, options)  # fmt: skip
            if same:
                record["same_as_default"] = {"env": record.pop("env")}
        return kernel, record, seconds

    def _same_under(self, env: dict, kernel, jit, signature, constexprs, attrs, options) -> bool:  # fmt: skip
        """Whether compiling the specialization with the switches `env` set to the baseline's
        values gives `kernel`'s TTGIR, PTX and metadata (other than its hash and the copies
        of those switches). A compile that fails is not the same."""
        saved = {k: os.environ.get(k) for k in env}
        try:
            _set_env({k: self.env0.get(k) for k in env})
            base = triton_compile(
                ASTSource(jit, signature, constexprs, attrs),
                target=gpu_free.TARGETS[self.target],
                options=options,
            )
        except Exception:  # noqa: BLE001 - another outcome than `kernel`'s: not the same
            return False
        finally:
            _set_env(saved)
        return all(
            kernel.asm[s] == base.asm[s] for s in ("ttgir", "ptx")
        ) and _metadata(kernel, env) == _metadata(base, env)

    def _knobs(self) -> dict:
        now = knob_state()
        out = {
            k: describe(now.get(k), self.root)
            for k in sorted(set(now) | set(self.knobs0))
            if not _same(self.knobs0.get(k, _MISSING), now.get(k, _MISSING))
        }
        out.pop("runtime.add_stages_inspection_hook", None)  # stages_hook says more
        return out

    def _env(self) -> dict:
        now = env_state()
        return {
            k: now.get(k)
            for k in sorted(set(now) | set(self.env0))
            if now.get(k) != self.env0.get(k)
        }

    def _jit_hooks(self, record: dict) -> None:
        if knobs.runtime.jit_cache_hook is not None:
            record["unmodeled"].append(
                f"a jit_cache_hook ({named(describe(knobs.runtime.jit_cache_hook, self.root))}) "
                "is installed: "
                "on the GPU it runs before the compile and may skip the compile and the launch"
            )

    def _sources(self, parsed: list, record: dict, kernel) -> None:
        """Classify every jit function the compile of `kernel` parsed (module doc): exported
        ones checked, generated ones recorded, and for a library kernel the library ones
        (record["sources"])."""
        names, seen, files = [], set(), {}
        own = self._module_path(Path(kernel.file_name))
        library = own.split("/")[1] if own and own.count("/") > 1 else None
        for fn in parsed:
            if id(fn) in seen:
                continue
            seen.add(id(fn))
            path = Path(fn.file_name)
            if path.is_file():
                module = self._module_path(path)
                if module is not None:
                    if library is not None and module.split("/")[1] == library:
                        gen = self._library(fn, path, module, record)
                        if gen is not None and gen.name not in names:
                            names.append(gen.name)
                    continue
                resolved = path.resolve()
                if not resolved.is_relative_to(self.root) and resolved.is_relative_to(
                    Path(tempfile.gettempdir()).resolve()
                ):
                    # A jit function a host compiled from text it wrote to a temporary
                    # file (a host that rewrites a kernel's source before compiling it)
                    # is recorded like a generated source, from the text Python holds
                    # for the file.
                    gen = self._generated(fn, record)
                    if gen is not None and gen.name not in names:
                        names.append(gen.name)
                    continue
                if resolved not in files and resolved.is_relative_to(self.root):
                    files[resolved] = _file_lines(resolved)
                if resolved in files and not _compiled_from(fn, files[resolved]):
                    record["unmodeled"].append(
                        f"jit function {fn.__qualname__} was compiled from a text that is not "
                        f"its file's ({_rel(resolved, self.root)}:{fn.def_file_line_number}): its "
                        "locations would name lines of another text"
                    )
                continue
            gen = self._generated(fn, record)
            if gen is not None and gen.name not in names:
                names.append(gen.name)
        record["sources"] = names

    def _module_path(self, path: Path) -> str | None:
        """`triton/...`, the path in the Triton package of a file of it (as imported, or
        resolved), else None."""
        if path.is_relative_to(self.triton_pkg):
            return f"triton/{path.relative_to(self.triton_pkg)}"
        resolved = path.resolve()
        if resolved.is_relative_to(self.triton_dir):
            return f"triton/{resolved.relative_to(self.triton_dir)}"
        return None

    def _library(self, fn, path: Path, module: str, record: dict) -> Generated | None:
        """The library source (module doc) of jit function fn, defined in the Triton
        package's file `path` (`module`: its path there), or None (unmodeled: not compiled
        from that file's text)."""
        lines = _file_lines(path)
        if not _compiled_from(fn, lines):
            record["unmodeled"].append(
                f"jit function {fn.__qualname__} was compiled from a text that is not its "
                f"file's ({module}:{fn.def_file_line_number}): its locations would name "
                "lines of another text"
            )
            return None
        name = f"<{module}>"
        gen = self.generated.get(name)
        if gen is None:
            gen = Generated(fn.file_name, name, "".join(lines),
                            {"library": "triton", "module": fn.__module__, "file": module},
                            kind="library")  # fmt: skip
            self.generated[name] = gen
        entry = {"function": fn.__qualname__, "line": fn.def_file_line_number}
        if entry not in gen.functions:
            gen.functions.append(entry)
        return gen

    def _generated(self, fn, record: dict) -> Generated | None:
        lines = linecache.getlines(fn.file_name)
        if not lines or not _compiled_from(fn, lines):
            record["unmodeled"].append(
                f"jit function {fn.__qualname__} comes from {fn.file_name}, which is no file, "
                "and the text Python holds for that name is not the text it was compiled "
                "from"
            )
            return None
        text = "".join(lines)
        same = [g for g in self.generated.values() if g.file == fn.file_name]
        gen = next((g for g in same if g.text == text), None)
        if gen is None:
            gen = Generated(fn.file_name, self._name(fn.file_name, text), text,
                            self._origin(fn))  # fmt: skip
            self.generated[gen.name] = gen
        entry = {"function": fn.__qualname__, "line": fn.def_file_line_number}
        if entry not in gen.functions:
            gen.functions.append(entry)
        return gen

    def _name(self, file: str, text: str) -> str:
        """The KIR name of a generated source: Triton's name if it is a `<...>` name, else
        `<basename>`; `@<sha256 prefix>` added where another text of the run has it."""
        base = (
            file
            if file.startswith("<") and file.endswith(">")
            else f"<{Path(file).name}>"
        )
        if base not in self.generated:
            return base
        return f"{base[:-1]}@{hashlib.sha256(text.encode()).hexdigest()[:8]}>"

    def _origin(self, fn) -> dict:
        """The module the generated function was made in (its globals), the module's file and
        the line of the function of the same name there, if any."""
        module = fn.__globals__.get("__name__") or fn.__module__
        file = fn.__globals__.get("__file__")
        out: dict = {
            "module": module,
            "function": fn.__name__,
            "file": None,
            "line": None,
        }
        if not file:
            return out
        path = Path(file).resolve()
        out["file"] = _rel(path, self.root)
        try:
            tree = ast.parse(path.read_text())
        except (OSError, SyntaxError, ValueError):
            return out
        lines = [
            n.lineno
            for n in ast.walk(tree)
            if isinstance(n, ast.FunctionDef) and n.name == fn.__name__
        ]
        out["line"] = lines[0] if len(lines) == 1 else None
        return out


@contextlib.contextmanager
def _parses(parsed: list):
    """Record every jit function Triton parses (the kernel and every jit function it calls:
    CodeGenerator calls JITCallable.parse for each)."""
    orig = JITCallable.parse

    def parse(self):
        if isinstance(self, JITFunction):
            parsed.append(self)
        return orig(self)

    JITCallable.parse = parse
    try:
        yield
    finally:
        JITCallable.parse = orig


@contextlib.contextmanager
def _observed_hook(record: dict, root: Path):
    """While Triton compiles, the installed compile-stage hook is called through an observer
    that records what it does: the key it returns (compile's call without arguments) and the
    stages it replaces, adds or removes (CUDABackend.add_stages' call)."""
    hook = knobs.runtime.add_stages_inspection_hook
    if hook is None:
        yield
        return
    seen: dict = {
        "hook": describe(hook, root),
        "replaced": [],
        "added": [],
        "removed": [],
    }

    def observer(*args):
        if not args:
            key = hook()
            seen["key"] = describe(key)
            return key
        stages = args[1]
        before = dict(stages)
        out = hook(*args)
        seen["replaced"] = [
            s for s in stages if s in before and stages[s] is not before[s]
        ]
        seen["added"] = [s for s in stages if s not in before]
        seen["removed"] = [s for s in before if s not in stages]
        if list(stages) != [s for s in before if s in stages] + seen["added"]:
            seen["reordered"] = True
        return out

    # (the knob's declared type is the hook protocol; observer is one)
    knobs.runtime.add_stages_inspection_hook = cast(Any, observer)
    try:
        yield
    finally:
        knobs.runtime.add_stages_inspection_hook = hook
    record["stages_hook"] = seen
    changed = [s for s in seen["replaced"] if s not in PTX_STAGES]
    if seen["added"] or seen["removed"] or seen.get("reordered") or changed:
        record["unmodeled"].append(
            f"the compile-stage hook {named(seen['hook'])} changes the stages after `ptx` or the "
            f"stage list (replaced {seen['replaced']}, added {seen['added']}, removed "
            f"{seen['removed']}): the GPU's binary need not come from the analyzed PTX"
        )


def _set_env(values: dict) -> None:
    for k, v in values.items():
        if v is None:
            os.environ.pop(k, None)
        else:
            os.environ[k] = v


def _metadata(kernel, env: dict) -> dict:
    """A compiled kernel's metadata but its hash and the values of the variables `env`
    names (Triton copies the cache-invalidating variables into the metadata)."""
    md = kernel.metadata
    items = md._asdict().items() if hasattr(md, "_asdict") else vars(md).items()
    return {k: v for k, v in items if k != "hash" and k not in env}


def replaced_after_ttgir(record: dict | None) -> list:
    """The stages after `ttgir` a compile's stage hook replaced: the TTGIR is not what runs."""
    hook = (record or {}).get("stages_hook") or {}
    return [s for s in hook.get("replaced", []) if s in AFTER_TTGIR]
