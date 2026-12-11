# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""The ptxas the embedded-PTX host code runs, on the CPU host (rawptx dump).

The host code assembles its PTX at first use with a ptxas it looks for (sys.path, the
Triton package, environment variables, PATH, fixed paths) and runs it with `subprocess`.
While the dump runs host code, `subprocess.Popen` (which `run`, `check_output`, `call` and
`check_call` use) is replaced: a command whose program's file name starts with `ptxas`
is answered by the stand-in, any other command fails the dump (Unmodeled).

* `ptxas --version` prints the banner of the deployment's ptxas, the case's `ptxas`
  version (e.g. "13.0.88": `Cuda compilation tools, release 13.0, V13.0.88`), the release
  the host pins; a case with `"ptxas": null` models a host without ptxas (every run fails
  with FileNotFoundError, as for a missing executable); a case without the key fails the
  dump at the first run (the deployment's ptxas is the case's to state).
* `ptxas [flags] --gpu-name=<target> <in.ptx> -o <out.cubin>` (also `-arch <t>`,
  `--gpu-name <t>`, `-o<file>`, `--output-file`) reads the PTX the host wrote, records it
  with its flags and target, and writes a stand-in cubin to the output file
  (driver.make_cubin: a marker, the record, the PTX), which the driver stand-in's
  cuModuleLoadData maps back to that PTX, also from a host's on-disk cubin cache.
  Nothing is assembled: the analyzed code is the PTX text; the version recorded gates the
  PTX translation's TMA issuing rules (frontend/ptx/tma.py ISSUE_PTXAS). Exit status 0,
  empty output (no host reads ptxas's -v report).

The file system is the host's own: a candidate path the host checks with os.path.isfile
exists or not as it does on this machine (the LKV binary's link tree has Triton's
ptxas-blackwell), and a host that compares a candidate's sha256 with a pinned one reads
the real file.
"""

import hashlib
import io
import os
import subprocess
from pathlib import Path
from typing import Any, cast

from .driver import make_cubin, Unmodeled


def banner(version: str) -> str:
    major, minor = version.split(".")[:2]
    return (
        "ptxas: NVIDIA (R) Ptx optimizing assembler\n"
        "Copyright (c) 2005-2025 NVIDIA Corporation\n"
        "Built on (LKV rawptx stand-in)\n"
        f"Cuda compilation tools, release {major}.{minor}, V{version}\n"
        f"Build cuda_{major}.{minor}.r{major}.{minor}/compiler.0_0\n"
    )


class Ptxas:
    """The stand-in's state: the deployment's version (None: no ptxas, absent: unknown),
    the PTX it assembled (sha256 -> record, shared with the driver model's `images`)."""

    UNSET = object()

    def __init__(self, model, version=UNSET):
        self.model, self.version = model, version
        self.runs: list = []

    def run(self, argv: list) -> tuple:
        """(exit status, stdout, stderr) of one ptxas command."""
        if self.version is Ptxas.UNSET:
            raise Unmodeled(
                f"the host runs {argv[0]}, and the case names no `ptxas` version (the "
                'deployment\'s ptxas: e.g. "13.0.88", or null for a host without one)'
            )
        if self.version is None:
            raise FileNotFoundError(
                2, "No such file or directory (case: no ptxas)", argv[0]
            )
        args = [str(a) for a in argv[1:]]
        if args in (["--version"], ["-V"]):
            self.runs.append({"argv": [str(argv[0]), *args], "version": self.version})
            return 0, banner(self.version), ""
        args = _expand_option_files(args)
        src, out, target, flags, entries = None, None, None, [], None
        k = 0
        while k < len(args):
            a = args[k]
            name, eq, attached = a.partition("=")
            if name in VALUE_OPTIONS and not eq:
                if k + 1 >= len(args):
                    raise Unmodeled(f"ptxas option {a} without its value: {argv}")
                value, k = args[k + 1], k + 2
            elif name in VALUE_OPTIONS:
                value, k = attached, k + 1
            elif a.startswith("-o") and len(a) > 2 and not a.startswith("--"):
                name, value, k = "-o", a[2:], k + 1  # -o<file>
            else:
                name, value, k = a, None, k + 1
            if name in ("-o", "--output-file"):
                out = value
            elif name in ("--gpu-name", "-arch"):
                target = value
            elif name in ("--input-as-string", "-ias"):
                src = _one_input(src, ("string", value))
            elif name in ("--entry", "-e"):
                if value is None:
                    raise Unmodeled(f"ptxas {name} without a value: {argv}")
                entries = (entries or []) + value.split(",")
                flags += [name, value]
            elif name in REFUSED:
                raise Unmodeled(f"ptxas {name} ({REFUSED[name]}): {argv}")
            elif value is not None:
                flags += [name, value] if not eq else [a]
            elif not a.startswith("-"):
                src = _one_input(src, ("file", a))
            else:
                flags.append(a)
        if src is None or out is None or target is None:
            raise Unmodeled(f"ptxas command {argv} (no input, output or --gpu-name)")
        ptx = Path(src[1]).read_text() if src[0] == "file" else src[1]
        sha = hashlib.sha256(ptx.encode()).hexdigest()
        rec = {"ptx": ptx, "version": self.version, "flags": flags, "gpu_name": target,
               "path": str(argv[0])}  # fmt: skip
        if entries is not None:  # --entry: the cubin holds those entries only
            rec["entries"] = entries
        self.model.images[sha] = rec
        self.runs.append({"argv": [str(argv[0]), *args], "version": self.version,
                          "sha256": sha, "target": target, "flags": flags})  # fmt: skip
        Path(out).write_bytes(make_cubin(rec))
        return 0, "", ""


# ptxas options that take a value (ptxas --help of 12.8-13.4: `--name <value>` / `-short
# <value>`, also `--name=<value>`); the value of every option but -o/--output-file,
# --gpu-name/-arch, --input-as-string and --options-file is kept in the recorded flags.
# The cache-modifier options take one too (`-dlcm cg`) though --help prints no <value>.
VALUE_OPTIONS = frozenset({
    "--Ofast-compile", "-Ofc", "--allow-expensive-optimizations",
    "-allow-expensive-optimizations", "--def-load-cache", "-dlcm", "--def-store-cache",
    "-dscm", "--force-load-cache", "-flcm", "--force-store-cache", "-fscm",
    "--device-function-maxrregcount", "-func-maxrregcount", "--device-stack-protector",
    "-device-stack-protector", "--enable-func-clone-sc", "-enable-func-clone-sc",
    "--entry", "-e", "--fmad", "-fmad", "--gpu-name", "-arch", "--input-as-string", "-ias",
    "--machine", "-m", "--maxntid", "-maxntid", "--maxrregcount", "-maxrregcount",
    "--minnctapersm", "-minnctapersm", "--opt-level", "-O", "--options-file", "-optf",
    "--output-file", "-o", "--position-independent-code", "-pic", "--register-usage-level",
    "-regUsageLevel", "--sanitize", "-sanitize", "--split-compile", "-split-compile",
    "--regAllocOptLevel",
})  # fmt: skip

# Options whose output is no loadable whole-program cubin of the PTX (not modeled).
REFUSED = {
    "--compile-only": "relocatable code for a later link", "-c": "relocatable code",
    "--extensible-whole-program": "relocatable code", "-ewp": "relocatable code",
    "--compile-as-tools-patch": "a tools patch", "-astoolspatch": "a tools patch",
}  # fmt: skip


def _expand_option_files(args: list) -> list:
    """The arguments with every --options-file/-optf <file>,... replaced by the options
    the files hold (whitespace-separated, shell quoting), as ptxas reads them."""
    import shlex  # noqa: PLC0415

    out, k = [], 0
    while k < len(args):
        name, eq, attached = args[k].partition("=")
        if name in ("--options-file", "-optf"):
            files = attached if eq else (args[k + 1] if k + 1 < len(args) else "")
            k += 1 if eq else 2
            for f in filter(None, files.split(",")):
                out += _expand_option_files(shlex.split(Path(f).read_text()))
            continue
        out.append(args[k])
        k += 1
    return out


def _one_input(src, new):
    if src is not None:
        raise Unmodeled(f"ptxas with two inputs {src[1][:80]!r}, {new[1][:80]!r}")
    return new


def _is_ptxas(argv) -> bool:
    return bool(argv) and os.path.basename(str(argv[0])).startswith("ptxas")


class FakePopen:
    """subprocess.Popen for ptxas commands (module doc); other commands are Unmodeled."""

    stand_in: Ptxas | None = None

    def __init__(self, args, bufsize=-1, executable=None, stdin=None, stdout=None,
                 stderr=None, preexec_fn=None, close_fds=True, shell=False, cwd=None,
                 env=None, universal_newlines=None, startupinfo=None, creationflags=0,
                 restore_signals=True, start_new_session=False, pass_fds=(), *,
                 group=None, extra_groups=None, user=None, umask=-1, encoding=None,
                 errors=None, text=None, pipesize=-1, process_group=None):  # fmt: skip
        argv = [args] if isinstance(args, (str, bytes, os.PathLike)) else list(args)
        if shell or not _is_ptxas(argv):
            raise Unmodeled(f"the host runs {args!r}: only ptxas is modeled")
        self.args = args
        self.pid = 0
        self._text = bool(text or universal_newlines or encoding or errors)
        status, out, err = FakePopen.stand_in.run(argv)
        self.returncode = None
        self._status = status
        if stderr == subprocess.STDOUT:
            out, err = out + err, ""
        self._out = out if stdout == subprocess.PIPE else None
        self._err = err if stderr == subprocess.PIPE else None
        self.stdin = None
        self.stdout = self._stream(self._out)
        self.stderr = self._stream(self._err)

    def _stream(self, s):
        if s is None:
            return None
        return io.StringIO(s) if self._text else io.BytesIO(s.encode())

    def _value(self, s):
        if s is None:
            return None
        return s if self._text else s.encode()

    def communicate(self, input=None, timeout=None):
        self.returncode = self._status
        return self._value(self._out), self._value(self._err)

    def wait(self, timeout=None):
        self.returncode = self._status
        return self._status

    def poll(self):
        self.returncode = self._status
        return self._status

    def kill(self):
        pass

    terminate = kill

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.returncode = self._status
        return False


def install(stand_in: Ptxas):
    """Replace subprocess.Popen (and os.system / os.popen, which fail: Unmodeled);
    returns a function that restores them."""
    saved = (subprocess.Popen, os.system, os.popen)
    FakePopen.stand_in = stand_in
    subprocess.Popen = cast(Any, FakePopen)

    def refuse(*a, **k):
        raise Unmodeled(f"the host runs a shell command {a!r}: not modeled")

    os.system = refuse
    os.popen = refuse

    def restore():
        subprocess.Popen, os.system, os.popen = saved

    return restore
