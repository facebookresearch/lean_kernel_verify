# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Case-driven TTGIR dump: run the real host code on CPU, capture the launch, compile.

    dump --case CASE.json [--out /tmp/lkv_out/tlx/<case>] [--inputs a,b]
         [--src DIR] [--target sm_100|sm_103]   (default: the case's `target`, else sm_100)

The environment is pinned first (host_env.py): variables the exported sources read and
compiler switches come from the case's `env` only. Then Triton and the kernel module are
imported. For every input of the case the host entry point is called on CPU tensors
(gpu_free.py answers device queries for the target, capture.py intercepts launches).
Every launch is recorded with its bound arguments, constexprs, specialization, options
and grid, and compiled at the launch with
`triton.compile(ASTSource(fn, signature, constexprs, attrs), target=<target>,
options=...)`, the call JITFunction makes on a cache miss on that GPU, under the compiler
settings the host has in effect there (knobs, environment, a compile-stage hook), once per
kernel-cache entry (capture.py, compiles.py). A specialization's key also covers the
settings that differ from the dump's own and the generated sources it was compiled from;
dump.json `specs[key].compile` records them, and `generated_sources` the generated texts
(written to <out>/generated/).

An input the host refuses (host_errors.py: a `raise` or `assert` statement of the
exported sources raises, or a torch check they call fails) keeps the launches made before the exception and records the exception
and its innermost source line as "host_error"; so does, with "no launch of <kernel>", an
input for which the host makes no launch of the case's kernel. The next inputs still run.
Any other exception raised by the host call fails the dump.

Every launch is skipped, so a launch's write set (provenance.py, from its TTGIR; if it is
unknown, every tensor argument and every storage its address hints point into) says which
storages hold stale CPU contents afterwards. The inputs run in one process like
consecutive calls, so a launch of one input may write what a later input reads (a
module-level cache): sources, launch indices and write sets span the whole run. Per
launch of the case's kernel, dump.json lists the earlier launches of the run (of any
kernel, the case's included) that may have written each tensor argument's data
(`stale`, directly or through host computation), and per input the host reads made so
far in the run of data an earlier launch may have written (`stale_reads`,
host_reads.py). to_kir refuses metadata and inputs that depend on them.

Writes <out>/<spec>.ttgir and <out>/<spec>.ptx per specialization of the case's kernel and
<out>/dump.json (see references/frontend_ttgir.md for its format). For the PTX frontend
dump.json also has, per spec, the PTX file and its sha256, the compiled
kernel's tensordesc_meta, global scratch and profile scratch sizes and the ptxas that
assembled it, and per launch of the case's kernel a LaunchRecord (`launch`,
capture.launch_record): grid, block, cluster and dynamic shared memory as launched and
the device parameters, checked against the PTX's `.entry`, and the full version
(V-string, e.g. 13.3.33) `ptxas --version` prints (`ptxas`; the spec's ptxas `version`
is Triton's release, 13.3), which gates the PTX frontend's TMA issuing rules
(frontend/ptx/tma.py ISSUE_PTXAS). The PTX keeps the source paths
(TRITON_PRESERVE_PTX_SOURCE_PATHS, a setting of the dump like TRITON_CACHE_DIR).
"""

import argparse
import atexit
import hashlib
import importlib
import json
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from . import host_env

DEFAULT_OUT = Path("/tmp/lkv_out/tlx")


def check_exported(root: Path) -> None:
    """Every loaded module of a package the export provides was loaded from the export.

    A module missing from the export (or shadowed by an earlier sys.path entry) would
    otherwise be analyzed from wherever Python finds it."""
    root = root.resolve()
    tops = {p.name for p in root.iterdir() if p.is_dir()} | {
        p.stem for p in root.glob("*.py")
    }
    for name, mod in list(sys.modules.items()):
        if mod is None or name.split(".")[0] not in tops:
            continue
        paths = (
            [mod.__file__]
            if getattr(mod, "__file__", None)
            else list(getattr(mod, "__path__", []))
        )
        for path in paths:
            if not Path(path).resolve().is_relative_to(root):
                raise RuntimeError(
                    f"module {name} was loaded from {path}, not from the export {root}"
                )


def load_entry(case: dict, mode):
    """Import the kernel module from the exported source tree; return (module, entry)."""
    root = Path(case["src_root"])
    if not (root / (case["module"].replace(".", "/") + ".py")).is_file():
        raise RuntimeError(
            f"{case['module']} not found under {root} (export it with export_src.py)"
        )
    sys.path.insert(0, str(root))
    sys.dont_write_bytecode = True  # keep the exported source tree free of __pycache__
    with mode:
        module = importlib.import_module(case["module"])
    check_exported(root)
    for name, value in case.get("module_overrides", {}).items():
        if not hasattr(module, name):
            raise RuntimeError(
                f"module_overrides: {case['module']} has no attribute {name}"
            )
        setattr(module, name, value)
    entry = getattr(module, case["entry"])
    # torch.library.custom_op wraps the Python function; call it directly so the
    # dispatcher does not run fake-tensor/alias checks on the (None) launch result.
    if hasattr(entry, "_init_fn"):
        entry = entry._init_fn
    return module, entry


def spec_key(launch, kernels: dict) -> str:
    """A launch's specialization key (capture.Launch.key), told apart by its PTX's digest
    where an earlier specialization with that key (in `kernels`) compiled to another PTX
    (two jit functions of one name and signature, e.g. generated from different texts)."""
    key = launch.key()
    other = kernels.get(key)
    if other is None or other is launch.compiled:
        return key
    ptx = launch.compiled.asm["ptx"]
    if other.asm["ptx"] == ptx:
        return key
    return launch.key(hashlib.sha256(ptx.encode()).hexdigest())


def _matches_kernel(name: str, spec: object) -> bool:
    """Whether launched kernel `name` matches the case's `kernel` selector (`"*"`,
    a single kernel name, or a list of kernel names)."""
    if spec == "*":
        return True
    if isinstance(spec, (list, tuple, set)):
        return "*" in spec or name in spec
    return name == spec


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--case", required=True, type=Path)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--inputs", help="comma-separated subset of input names")
    ap.add_argument(
        "--src", type=Path, help="exported source root (overrides the case's src_root)"
    )
    ap.add_argument(
        "--target",
        choices=("sm_100", "sm_103"),
        help="GPU the launch is captured and compiled for (gpu_free.TARGETS; default: "
        "the case's `target`, else sm_100)",
    )
    ap.add_argument(
        "--disable-all-nv-fence-insertion",
        action="store_true",
        help="pass disable_all_nv_fence_insertion=True to Triton compilation when "
        "supported, so compiler-inserted proxy fences do not hide missing source fences",
    )
    args = ap.parse_args()
    case = json.loads(args.case.read_text())
    if args.src:
        case["src_root"] = str(args.src.resolve())
    if args.disable_all_nv_fence_insertion:
        case["disable_all_nv_fence_insertion"] = True
    out = args.out or DEFAULT_OUT / case["name"]
    target = args.target or case.get("target", "sm_100")
    if target not in ("sm_100", "sm_103"):
        ap.error(f"case target {target!r}: expected sm_100 or sm_103")
    run(case, out, set(args.inputs.split(",")) if args.inputs else None, target)


def run(
    case: dict, out: Path, wanted: set | None = None, target: str = "sm_100"
) -> dict:
    """Pin the environment, capture every input's launches, compile each specialization,
    write <out>."""
    try:
        return _run(case, out, wanted, target)
    finally:
        host_env.release()


def _run(case: dict, out: Path, wanted: set | None, target: str) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    root = Path(case["src_root"])
    # Triton writes every compile to its cache directory (always_compile, gpu_free.py,
    # keeps it from serving one): a process scratch directory, the frontend's own setting.
    cache = tempfile.mkdtemp(prefix="lkv_triton_cache_")
    atexit.register(shutil.rmtree, cache, ignore_errors=True)
    # Triton rewrites every PTX `.file` to `<source>/<basename>` unless told to keep the
    # path, which the PTX frontend needs to map locations to the export.
    own = {"TRITON_CACHE_DIR": cache, "TRITON_PRESERVE_PTX_SOURCE_PATHS": "1"}
    pinned = host_env.pin(case.get("env", {}), [root], own)
    # Imported only now: Triton reads its environment at import (and load_entry imports
    # the kernel module).
    import triton  # noqa: PLC0415

    # triton._C.libtriton is Triton's native extension module; it ships no type stubs.
    # pyrefly: ignore [missing-import]
    from triton._C import libtriton  # noqa: PLC0415
    from triton.backends.nvidia.compiler import get_ptxas  # noqa: PLC0415

    from . import (  # noqa: PLC0415
        capture,
        case_args,
        compiles as compiles_mod,
        gpu_free,
        provenance,
        tensormaps,
    )
    from .host_errors import host_rejection  # noqa: PLC0415
    from .host_reads import HostReads  # noqa: PLC0415

    # Every variable libtriton's passes read is on its cache-invalidating list; those the
    # shell set and the case does not are dropped too (libtriton reads them at compile time).
    host_env.drop(pinned, libtriton.get_cache_invalidating_env_vars())
    mode = gpu_free.install(case["num_sms"], target)
    # The baseline of the compiler settings: the frontend's own, before the kernel module
    # (which may set knobs at import) is loaded.
    compiles = compiles_mod.Compiles(root, target)
    module, entry = load_entry(case, mode)
    ptxas_v = ptxas_version(get_ptxas(int(gpu_free.TARGETS[target].arch)).path)

    specs: dict = {}  # key -> first launch of the case's kernel with that specialization
    kernels: dict = {}  # key -> compiled kernel, for every launched specialization
    records: dict = {}  # key -> its compile record (compiles.py)
    write_sets: dict = {}  # key -> params it may write (None: any pointer argument)
    inputs = []
    tracker = HostReads(
        root
    )  # one for the run: data may reach a later input (module-level caches)
    writes = []  # per launch of the run: storage -> the params that may write it
    # The run's warmup kernels and host-encoded tensormaps: host code keeps them in
    # module-level caches.
    functions = capture.Functions()
    tmaps = tensormaps.TensorMaps(tracker.storage, tracker.location)
    disable_fences_requested = bool(case.get("disable_all_nv_fence_insertion", False))
    disable_fences = (
        disable_fences_requested and capture.supports_disable_all_nv_fence_insertion()
    )
    if disable_fences_requested and not disable_fences:
        print(
            "warning: disable_all_nv_fence_insertion requested but not supported by "
            "this Triton build's CUDAOptions; compiler fences remain enabled",
            file=sys.stderr,
        )
    for inp in case["inputs"]:
        if wanted is not None and inp["name"] not in wanted:
            continue
        rejected = None
        host_env.seed_rngs()
        with (
            mode,
            capture.Capture(
                tracker,
                compiles,
                functions,
                tmaps,
                disable_all_nv_fence_insertion=disable_fences,
            ) as cap,
        ):
            call = case_args.build_call(case, inp, module)
            try:
                entry(**call)
            except Exception as e:  # noqa: BLE001 - the host refusing an input is a result
                if (rejected := host_rejection(e, root)) is None:
                    raise
        launches: list[dict] = []
        cpu_copies: list[dict] = []
        for launch in cap.launches:
            k = len(writes)
            key = spec_key(launch, kernels)
            if key not in kernels:
                kernels[key], records[key] = launch.compiled, launch.compile_record
                # A stage hook that replaced a stage after ttgir: the TTGIR's write set
                # need not be the kernel's (unknown: every pointer argument)
                write_sets[key] = (
                    None
                    if compiles_mod.replaced_after_ttgir(launch.compile_record)
                    else provenance.written_params(kernels[key].asm["ttgir"])
                )
                print(
                    f"[dump] compiled {launch.kernel} {key} in {launch.compile_seconds:.1f}s"
                    + (f" (compile: {sorted(records[key])})" if records[key] else ""),
                    file=sys.stderr,
                )
            if _matches_kernel(launch.kernel, case["kernel"]):
                specs.setdefault(key, launch)
                stale = {
                    p: w
                    for p, src in launch.sources.items()
                    if (w := writers(src, writes))
                }
                launches.append(
                    {
                        "spec": key,
                        "index": k,
                        "grid": list(launch.grid),
                        "config": launch.config,
                        "args": launch.args,
                        "stale": stale,
                        "launch": {
                            **capture.launch_record(launch, kernels[key]),
                            "ptxas": ptxas_v,
                        },
                        # a warmup kernel host code launched itself (capture.py)
                        **({"via": launch.via} if launch.via != "jit" else {}),
                    }
                )
            if launch.cpu_copy is not None:  # ran on the CPU: its writes are not stale
                cpu_copies.append(
                    {"index": k, "kernel": launch.kernel, **launch.cpu_copy}
                )
            writes.append(
                {} if launch.cpu_copy else written_storages(launch, write_sets[key])
            )
        others = sorted(
            {
                la.kernel
                for la in cap.launches
                if not _matches_kernel(la.kernel, case["kernel"])
            }
        )
        if rejected is None and not launches:
            rejected = f"no launch of {case['kernel']} (the host launched: {', '.join(others) or 'nothing'})"
        # Stale reads of the run so far: one in an earlier input may have filled a cache.
        reads = [
            {"op": r["op"], "loc": r["loc"], "after": r["after"], "writers": w}
            for r in tracker.reads
            if (w := writers(r["sources"], writes))
        ]
        record = {
            "name": inp["name"],
            "launches": launches,
            "other_launches": others,
            "stale_reads": reads,
            # occupancy queries answered for the modeled GPU (capture.py)
            **({"host_queries": cap.queries} if cap.queries else {}),
        }
        if cpu_copies:
            record["cpu_copies"] = cpu_copies
        if rejected is not None:
            record["host_error"] = rejected
            print(
                f"[dump] the host rejected input {inp['name']}: {rejected}",
                file=sys.stderr,
            )
        inputs.append(record)
        print(
            f"[dump] {inp['name']}: {len(launches)} launch(es) -> "
            f"{sorted({la['spec'] for la in launches})}",
            file=sys.stderr,
        )
    check_exported(root)  # host code may import lazily

    compiled = {}
    ptxas = get_ptxas(int(gpu_free.TARGETS[target].arch))  # a CUDA target: an int
    for key, launch in specs.items():
        kernel = kernels[key]
        md = kernel.metadata
        (out / f"{key}.ttgir").write_text(kernel.asm["ttgir"])
        (out / f"{key}.ptx").write_text(kernel.asm["ptx"])
        compiled[key] = {
            "kernel": launch.kernel,
            "ttgir": f"{key}.ttgir",
            "signature": launch.signature,
            "constexprs": launch.constexprs,
            "attrs": launch.attrs,
            "specialization": launch.specialization,
            "options": launch.options,
            "shared_bytes": md.shared,
            "ptx": f"{key}.ptx",
            "ptx_sha256": hashlib.sha256(kernel.asm["ptx"].encode()).hexdigest(),
            "tensordesc_meta": getattr(md, "tensordesc_meta", None),
            "global_scratch": {
                "size": md.global_scratch_size,
                "align": md.global_scratch_align,
            },
            "profile_scratch_size": md.profile_scratch_size,
            "ptxas": {"path": ptxas.path, "version": ptxas.version},
        }
        if records[key]:
            compiled[key]["compile"] = records[key]
    generated = {
        name: compiles.generated[name]
        for rec in (records[k] for k in compiled)
        for name in rec.get("sources", [])
    }
    for gen in generated.values():
        (out / gen.path()).parent.mkdir(parents=True, exist_ok=True)
        (out / gen.path()).write_text(gen.text)

    dump = {
        "case": case["name"],
        "kernel": case["kernel"],
        "source": case.get("source", module.__file__),
        "src_root": case["src_root"],
        "num_sms": case["num_sms"],
        "target": {
            "name": target,
            "arch": gpu_free.TARGETS[target].arch,
            "max_shared_mem": gpu_free.MAX_SHARED_MEM,
        },
        "compiler": {
            "name": "triton",
            "version": triton.__version__,
            "libtriton_sha256": hashlib.sha256(
                Path(libtriton.__file__).read_bytes()
            ).hexdigest(),
            **(
                {"disable_all_nv_fence_insertion": disable_fences}
                if disable_fences_requested
                else {}
            ),
        },
        "env": {
            **host_env.record(pinned),
            "triton_cache_invalidating": libtriton.get_cache_invalidating_env_vars(),
        },
        "specs": compiled,
        "inputs": inputs,
    }
    if generated:
        dump["generated_sources"] = {n: g.entry() for n, g in sorted(generated.items())}
    (out / "dump.json").write_text(json.dumps(dump, indent=1))
    rejected = sum("host_error" in i for i in inputs)
    print(
        f"[dump] wrote {out}/dump.json ({len(inputs)} inputs, {rejected} rejected by the host, "
        f"{len(compiled)} specs; Triton {triton.__version__}; case env {dump['env']['case']}; shell "
        f"values ignored: {sorted(dump['env']['unset'])})",
        file=sys.stderr,
    )
    return dump


def ptxas_version(path: str) -> str | None:
    """The full version `ptxas --version` prints ("V13.3.33" -> "13.3.33"), None if it
    cannot be read."""
    try:
        out = subprocess.run(
            [path, "--version"], capture_output=True, text=True, check=True
        ).stdout
    except (OSError, subprocess.SubprocessError):
        return None
    m = re.search(r"\bV(\d+(?:\.\d+)+)", out)
    return m.group(1) if m else None


def written_storages(launch, written: set | None) -> dict:
    """Storage -> the launch's params that may write it (if the write set is unknown, every
    tensor and descriptor argument, and every integer argument for the storages its values
    point into)."""
    out: dict = {}
    for name, rec in launch.args.items():
        base = rec.get("base") if rec["kind"] == "desc" else rec
        if (
            base is None
            or base["kind"] != "tensor"
            or (written is not None and name not in written)
        ):
            continue
        out.setdefault(base["storage"][0], []).append(
            {"kernel": launch.kernel, "param": name}
        )
    if written is None:
        for name, storages in launch.hinted.items():
            for storage in storages:
                out.setdefault(storage, []).append(
                    {"kernel": launch.kernel, "param": name}
                )
    return out


def writers(sources: list, writes: list) -> list:
    """The earlier launches that may have written data with these sources: (storage, t)
    is stale if one of the first t launches may write the storage."""
    return [
        {"launch": k, **w}
        for storage, t in sources
        for k in range(t)
        for w in writes[k].get(storage, [])
    ]


if __name__ == "__main__":
    main()
