# TLX/Triton frontend (`frontend/ttgir/`): Layer 1

The frontend turns a TLX/Triton kernel plus a case file into KIR (`kir.md`) with no
hand-written model of the kernel. The real host code runs on CPU, the real compiler
produces TTGIR for the target GPU (sm_100 by default, or sm_103) and its PTX, and
`to_kir` translates the PTX by default (the PTX translation, "PTX translation" below) or,
with `LKV_FRONTEND=legacy` (`lkv.py run --frontend legacy`), the TTGIR with a fixed op
table (`ir_ops.md`), as most of this page describes.
Code: `frontend/ttgir/`. Tests: `tests/ttgir/`; a minimal case: `tests/e2e/cases/probe_tlx.json`.

```
export_src.py   the kernel + the first-party modules it imports (also relative imports), at a revision
dump            pin the environment (host_env), host code on CPU, launch capture, triton.compile
                -> <spec>.ttgir, <spec>.ptx, dump.json
to_kir          LKV_FRONTEND=legacy: TTGIR -> parse (mlir_text) -> slice (slicing) -> KIR
                (op_table) -> <spec>.kir.json; ptx (the default): the PTX translation
                -> <spec>.kir.json, <spec>.p1.json (P1-1, P1-2); both: the PTX's barrier pass
                (frontend/ptx/nbar.py) -> <spec>.nb.json (P0-6); every KIR made from the
                PTX also as <spec>@cluster<dims> for a preferred cluster geometry
```

`host_env.py` (environment pinning), `host_reads.py` (host-read tracking) and
`host_errors.py` (which exceptions of a host call reject the input) form the host
library shared with the CuTe frontend.

## Running

```bash
# dump (frontend/ttgir/dump.py --case CASE [--inputs a,b] [--out DIR] [--src DIR] [--target ...]):
#   host run + capture + compile; writes dump.json and one <spec>.ttgir and <spec>.ptx per
#   specialization
# to_kir (frontend/ttgir/to_kir.py --dump DIR/dump.json --case CASE [--jobs N]): per
#   compiled specialization (and cluster geometry) its KIR, its P0-6 KIR and (PTX
#   translation, a kernel with tcgen05 or bulk stores) its P1 KIR (P1-1 and P1-2), and
#   report.json, next to dump.json; --jobs: processes for these translations (one KIR each)
python3 -I scripts/lkv.py run CASE.json --src DIR [--inputs a,b] [--target sm_100|sm_103]
# tests (CPU): tests/ttgir/test_translate.py (translation of handwritten TTGIR),
# tests/ttgir/test_ttgir.py (dump + to_kir on small TLX kernels, LKV_FRONTEND=legacy pinned;
# the PTX translation is tested in tests/ptx) and tests/ttgir/test_ptx_capture.py (the
# dump's PTX and LaunchRecords); tests/ttgir/test_gpu_parity.py: CPU-dumped TTGIR == TTGIR
# of a real launch (needs a Blackwell GPU)
```

`scripts/lkv.py run <case>` runs both steps, then the Lean checks, and writes the
report. `--src` analyzes another export with the same case file; `--target` is passed to
`dump`, `--jobs` to `to_kir`. `to_kir` exits non-zero if the P0 translation of any
variant fails (`<spec>`, `<spec>@cluster<dims>` or a refused `<spec>@cluster`); the
message (`[to_kir] <spec>: FAILED (<kind>): ...`) names the op (PTX translation: the
instruction), its source `file:line` and its TTGIR line (PTX line), and its kind: `gap`
for a construct the frontend refuses by design (slice and op-table refusals and the other
unsupported constructs: UNDECIDED, not an error), `error` for what the case or LKV must
fix (a TTGIR or PTX text the parser cannot read, a KIR contract violation, an internal
error, a case annotation error, a target or location mismatch: an ERROR). Whatever the
translation, `to_kir` also writes each specialization's P0-6 KIR `<spec>.nb.json` from
its PTX (`frontend_ptx.md`, "The P0-6 barrier pass") or logs
`[to_kir] <spec>: P0-6 FAILED (<kind>): ...` (P0-6 UNDECIDED or ERROR); like the PTX
translation's P1 KIRs ("PTX translation") it never changes the exit status. Every KIR
it writes has passed `frontend/kir.py`. The P0, P0-6 and P1 translations of each
specialization and geometry are independent tasks (`translate_all`): with `--jobs` N > 1
up to N (at most the task and CPU counts) run at a time, each in a process forked for
it, which sends back only its log line's contents (a KIR's summary, a failure's kind and
message); with 1, the default, they run one after another in to_kir's process. The lines
come in task order (the P0 lines, then the P0-6 and the P1 ones, each in spec order),
each as soon as the tasks before it ended. The lines are for humans: `lkv.py` reads
`report.json`, which `to_kir` writes next to dump.json, one entry per variant (`<spec>`,
`<spec>@cluster<dims>`, `<spec>@cluster`; in spec order, each specialization's regular
variant first) as in the CuTe frontend's `kir/report.json`: the inputs with a launch of
its specialization, its P0 KIR (`kir`) or why it has none (`error`, `kind`; neither on a
legacy `<spec>@cluster...` entry: that translation checks one geometry), its P0-6 result
(`nb`: `{status, kir | error}`) and its P1 results (`p1`, absent with `LKV_P1=0` and on
a legacy `<spec>@cluster...` entry: a list of `{status, kir | error, specs}`, each P1
spec in one entry, the KIR's first; status `checked`, `refused`, `error`,
`not_applicable` or, in the legacy translation, which has no P1 pass, `not_checked` for
both specs).
It is written before the first task, with every result still to come an
`error` (to_kir stopped before it), and again as each line is logged: a `to_kir` that
stops leaves the results it logged, and one that wrote no `report.json` fails the run (a
pipeline error).

The inputs run in order in one process. If the host refuses an input (`host_errors.py`:
the innermost frame of the exception is under `src_root` and a `raise` or `assert`
statement there raised it, not the evaluation of its operands, or a torch check the sources call fails, e.g. `torch._assert_async`), dump.json
records the exception and its innermost source line as the input's `host_error`, keeps the
launches made before it, and the next inputs still run. An input for which the host makes
no launch of `kernel` gets `host_error` "no launch of <kernel> (the host launched: ...)".
`lkv.py run` lists both under the inputs the host code rejected, so a fix whose host now
refuses some trigger inputs is checked on the others in the same run. Any other exception
of the host call fails the dump: a failing torch op or builtin, a device call or property
the patches below do not answer, an error of Triton or of the frontend.

## Case file

```json
{
  "name": "attn_bwd_1cta",
  "description": "free text",
  "rev": "<commit>",                             // revision the export was made from
  "src_root": "/tmp/lkv_src/base",               // export root; module must resolve here
  "source": "kernels/attn.py",                    // repo path, copied to KIR "source"
  "module": "kernels.attn",
  "entry": "attention_backward",                         // host function (custom ops ok)
  "kernel": "_attn_bwd_ws",                      // launches of this JITFunction are analyzed
  "num_sms": 2,                                  // SM count the host and CLC schedules see
  "target": "sm_103",                            // optional: sm_100 (default) or sm_103
  "env": {"VAR": "value"},                       // optional: the run's environment (below)
  "module_overrides": {"USE_2CTA": true},        // optional host A/B switches
  "defaults": {"sm_scale": 0.088},               // args shared by every input
  "setup": [{"call": "fn", "args": {...}, "bind": ["a", "b"]}],  // optional host helpers
  "tensors": {"desc_k": {"segments": {"dim": 0, "offsets": "K_offsets", "per": "batch"},
                         "role": "output"}},     // optional KIR annotations per kernel arg
  "intended_writes": {"dK": "all_rows_of_segments", "desc_dq": "unchecked"},
  "work": {"batch": "off_z", "head": "off_h", "block": "pid"},   // work-item fields
  "elision_flags": ["FULL_TILES"],               // optional: constexprs that elide masks
  "clc_schedules": ["none", "round_robin", "greedy"],             // optional, default all
  "inputs": [{"name": "partial_lb", "args": {...}, "setup": [...],  // per-input setup too
              "tensors": {...}, "intended_writes": {...}}]       // override the case's
}
```

* Arguments: JSON scalars pass through; `{"dtype", "shape"}` is a zero-filled CPU tensor,
  `{"dtype", "values"}` a tensor with those values, each standing for a tensor on CUDA
  device 0 (its placement queries answer cuda:0, patch 3) or, with `"device": "cpu"`, for
  a host tensor; with `"storage_offset": k` (elements) either is a contiguous view k
  elements into a storage k elements longer, so that its data pointer is misaligned by k
  elements from the (16-byte aligned) allocation, as a caller's slice is: the host's
  alignment checks and Triton's `tt.divisibility` specialization then take the path such
  a tensor takes (the storage's other elements are zeros, outside the tensor);
  `{"ref": name}` a value bound by a setup step. Tensor *values* only matter for integer metadata; floating-point data is
  never read by the analysis.
* `setup` steps run real host helpers (e.g. tile-table precomputation) before the entry
  point; `call` is an attribute of the kernel module or a dotted path into the export.
* `tensors` and `intended_writes` must name parameters of the kernel (checked: another
  name is an error). An entry applies only to the specializations where its parameter is
  a pointer or descriptor: where a launch passes it as `None` (a constexpr) or a scalar,
  the kernel has no tensor of that name and the entry is dropped from that variant's KIR
  (report.json `not_tensors` and report.md's "Variants" list such entries), so one entry
  serves a host that launches a kernel with an optional output and without it.
  `segments.offsets` tensors become KIR metadata (their contents are recorded per input)
  even when the kernel itself never reads them.
* `intended_writes` must cover every tensor the kernel writes (a missing output fails
  P0-3): a region (`all_rows_of_segments`, `all`, `[[lo, hi], ...]` rows) or `unchecked`
  for outputs with no exactly-once contract (e.g. dQ accumulated by TMA reduce-add).
  Stores through an in-kernel descriptor are writes of its base pointer argument, so
  that argument is the one named (e.g. `dK` for a descriptor `desc_dk` created over it).
  In the PTX translation, written tensors whose memory overlaps in a launch (a host
  `TensorDescriptor` over the buffer a pointer argument also writes, two pointer
  arguments into one buffer) are views of one of them on that input (kir.md change 31):
  of the one `intended_writes` names, whose region then counts the writes of all, else of
  a pointer argument first, then the lowest address. Naming several of them merges their regions into the root's (`launch.merge_intended`;
  the root is the first named one by that order): a view's rows become the root's at the
  view's offset, which must be whole rows of the same layout, e.g. a descriptor's full
  tiles beside the tensor's tail rows; a view's `all` is its own rows. A row named by two
  of them, `all` (without the view's rows), `all_rows_of_segments` or `unchecked` beside
  another non-empty region, or rows that are no whole rows of the root's are an error. A
  member named `unchecked` beside checked ones is an "unchecked" view of the root of the
  checked members it overlaps (kir.md change 31): P0-3 counts its writes where they land
  in the root's region (each element once in all) and checks nothing else of it. One that
  overlaps checked members that do not overlap each other is refused. An output is never
  a view of a written tensor the case annotates as a workspace (it keeps needing its own
  entry). Overlapping written tensors of different element sizes, or at an offset that is
  no whole element, are refused.
* `work` names, per KIR work field, the Python variable holding it: the TTGIR
  translation finds it by its TTGIR NameLoc, the PTX translation by its assignments in
  the kernel's source and the PTX `.loc` frames, and also accepts load anchors
  `[{"load": T, "where": text}]` (`frontend_ptx.md`, "Work anchors"). A `work` event is
  emitted in every block (PTX: region) that defines all fields, right after the last
  definition; roles that never compute some field get none.
* `target` is the GPU the dump compiles for when `--target` (dump.py, lkv.py, run_cases.py)
  does not name one: `sm_103` for a kernel that needs it (e.g. `tcgen05.ld.red`, which
  ptxas accepts only for sm_103a).
* `elision_flags` names the boolean constexprs that select a mask-elided fast path (e.g.
  `FULL_TILES`). Each must be a boolean constexpr of every specialization
  (checked); the list becomes the KIR `case.elision_flags`, and on the inputs whose
  specialization sets one of them the P0-1 and P0-3 checks are P0-5's (`kir.md`,
  `specs.md`).

### Global synchronization

Opt-in case keys for kernels that synchronize CTAs through global memory (the PTX
translation only; `frontend_ptx.md`, "Global synchronization"; kir.md change 18, P0-7):

* `gsync: true` turns spin waits on tagged words, stores to sync words and (with `claims:
  "representative"`) work-cursor claims and last-arriver tickets into sync events;
  `sync_tensors` adds sync tensors the census does not find; `relay_channels: [{"symbol",
  "start", "slots", "stride", "name"?}]` declares shared-memory claim rings. Without the
  key, a variant refused because a data value reaches a root whose kernel has such a claim
  or ticket is translated again with `gsync` and `claims: "representative"`
  (`frontend_ptx.md`, "Global synchronization"); `gsync: false` keeps it refused.
* `protocols: [{"tensor", "start"?}]` names the words of small atomic team protocols (proto.py):
  each input becomes one input per reachable outcome of the teams
  (`<input>@proto:<tensor>:<vector>`).
* `metadata_contents: {tensor: [int]}` (case or input) gives the contents of a metadata
  tensor that an earlier launch of the run writes (the dump's CPU run skips that launch, so
  its recorded contents are stale; trusted): the leading elements (the rest zero), or
  `{"at": {"<index>": value}}`, the elements at those indices. A floating-point tensor's
  contents (numbers its dtype holds exactly: float32, float16, bfloat16), which the dump
  never records, make it a metadata tensor too, whose element bits a float comparison
  with a constant reads (`frontend_ptx.md`, "Global memory"); every input of the case
  must then give them.
* A launch with sync tensors whose shared memory leaves room for only one CTA per SM
  (`max_shared_mem // shared_bytes` = 1) gets the input `capacity` `{"ctas": num_sms}`;
  otherwise none (P0-7 leaves a cross-CTA take undecided).

## Environment

Variant selection (e.g. a kernel's load-balancing or autotune-set switch) and
compiler passes (e.g. `TRITON_PROMOTE_MBAR_TO_NAMED_BARRIER`) read environment variables.
Before Triton and the kernel module are imported, dump pins the environment
(`host_env.py`): it unsets every variable the exported sources read by name
(`os.environ.get(K)`, `os.getenv(K)`, `os.environ[K]`, `K in os.environ`,
`os.environ.pop/setdefault(K)`, K a string literal or a module-level string constant)
and every compiler switch: the `TRITON_*`, `CUTE_DSL_*`, `MLIR_*`, `LLVM_*` and `NVPTX_*` variables and the
`triton.knobs` variables outside those prefixes (`USE_IR_LOC`, which points every TTGIR
location at the IR file, `USE_PTX_LOC`, `DISABLE_PTXAS_OPT`, `PTXAS_OPTIONS`,
`ENABLE_TILE`; `tests/ttgir` checks that every knob is covered), except those the case's
`env` sets; then it applies the case's `env` and the frontend's own settings, which a case
may not set: `TRITON_CACHE_DIR` (a process scratch directory: every compile runs, the
cache is never read) and `TRITON_PRESERVE_PTX_SOURCE_PATHS=1` (Triton keeps each PTX
`.file` path, which the PTX translation maps to the export). Once Triton is
imported, the variables of libtriton's cache-invalidating list that the shell set (the
ones its passes read, e.g. `DISABLE_MMA_V5`, `ALLOW_LHS_TMEM_LAYOUT_CONVERSION`) are
dropped too. Until the dump ends, a read by the exported sources of any other variable (a
computed key such as `os.environ.get(name)` in a helper, or a read through an alias of
`os` or `os.environ`) is decided when it happens: if the process environment does not
hold the variable, it reads as unset, exactly what pinning gives a variable read by name
(it is unset for every reader, the compiler included), and dump.json
`env.read_at_runtime` records it with its first reader's line; if the environment holds
it (the shell set it, or host code did), it raises `EnvError` with the source line, since
that value would come from the shell. Any enumeration of the environment from them
(`dict(os.environ)`) raises `EnvError`. `env.computed_reads` lists the reads the scan
could not name. dump.json `"env"` records the case's `env`, the
frontend's own settings (`own`), the shell values it dropped (`unset`), the variables the
sources read, the effective values at the end of the run (variables the sources read and
compiler switches, including the knobs dump sets, e.g. `TRITON_ALWAYS_COMPILE`) and
`triton_cache_invalidating` (`libtriton.get_cache_invalidating_env_vars()`, the variables
Triton's own cache key includes: the frontend's `TRITON_PRESERVE_PTX_SOURCE_PATHS` and any
the case sets). `lkv.py run` copies the record into its report. A compiler switch or knob
that host code sets while it runs applies to the compiles of the launches it makes then
("Compiler settings at the launch").

Before each input's setup (the case's arguments or builder, then the host), every dump
(TTGIR, CuTe and raw-PTX) resets the random generators drawn from without a generator of
their own, Python's `random`, NumPy's and torch's default ones, to a fixed seed
(`host_env.seed_rngs`): an input whose setup draws values (a random permutation, random
segment lengths) gets the same values in every run, whichever inputs run with it. A limit:
a generator the setup makes itself without a seed (`numpy.random.default_rng()`,
`random.Random()`, a `torch.Generator` seeded from entropy) is not reset, so its draws, and
the input's values, may differ between runs; give it a seed in the case's setup.

## Compiler settings at the launch

Triton reads part of what it compiles under when it compiles, not from the launch's
options: the knobs (`triton.knobs.*`, e.g. `knobs.nvidia.use_meta_ws`, which the NVIDIA
backend reads when it builds the TTGIR pipeline, or `knobs.language.allow_npot`), the
compiler switches of the environment (a knob's setter also sets its variable) and a
compile-stage hook (`knobs.runtime.add_stages_inspection_hook`: Triton calls it for a key
and with the stage table, which it may change, e.g. replace the `ptx` stage by a rewrite of
its output). Host code sets them around a launch (`with knobs.nvidia.scope():
knobs.nvidia.use_meta_ws = True` and the launch inside). So the dump compiles every launch at
the launch (patch 6), inside the host's call, as Triton does on a cache miss: under the
settings in effect there, once per kernel-cache entry (jit function, device, cache key). A
later launch with the same entry runs that kernel, as Triton's in-memory cache returns it
on the GPU whatever the settings are then (its key holds the specialization, the options
and a hook's hash, not knob values). A warmup compiles alike (patch 13), and the launches of
its entry get its kernel. Like the GPU's, the dump is one process: a switch the compiler's
native code reads once per process (e.g. `TRITON_ALLOW_NPOT`, which Triton's IR verifiers
read into a static at their first use) has the value of the process's first compile that
reads it, in the dump as in a fresh process running the case's inputs.

dump.json `specs[<key>].compile` records, where they are not empty: `knobs`, the knob values
that differ from the frontend's own (taken before the kernel module is imported, so a
module that sets one at import counts), `{"group.name": value}`; `env`, the compiler
switches whose values differ from the pinned environment's (also the variables Triton's
native code reads, e.g. `DISABLE_MMA_V5`); `same_as_default` (below); `stages_hook`, the hook's
function and source line, the key it gave Triton and the stages it `replaced`, `added` or
`removed` (observed around Triton's own calls of it); `sources`, the generated and library
sources the kernel was compiled from ("Generated sources"); and `unmodeled` (below). They are part of
the specialization's key: launches of one kernel compiled under different settings, or from
different generated texts, are different variants. report.md lists them in its environment section, report.json under
`compile`.

A setting is a value, not how it was made: a knob set to the value it has anyway (e.g.
`knobs.nvidia.use_meta_ws = False`) is no knob setting. Such a knob's setter also writes its
variable (`TRITON_USE_META_WS=0`), which native code may read differently from unset (a
variable it reads as a string, or a boolean whose knob default is true). So where only
variables differ and every knob reads as in the frontend's own settings, the dump compiles
the specialization once more with those variables at the frontend's values: if the TTGIR,
the PTX and the metadata are the same (the metadata's copy of the variables and its hash
aside), the variables are recorded under `same_as_default` and are no part of the key (no
variant of their own); else they are a setting (`env`).

The compiled kernel is the one the GPU runs as long as the stages a hook replaced are
`ptx` or earlier ones. Where that does not hold, or another setting has an effect the
analysis does not reproduce, `unmodeled` names it and to_kir refuses every variant of the
specialization (P0, P0-6 and P1; a gap: UNDECIDED, with that reason):

* a hook that replaces the `cubin` stage, or adds, removes or reorders stages: the GPU's
  binary need not come from the analyzed PTX;
* Triton's IR override (`TRITON_KERNEL_OVERRIDE`, `knobs.compilation.override`, or an
  `ir_override` option): stages read from files the export does not hold;
* a `knobs.runtime.jit_cache_hook`: on the GPU it runs before the compile and may skip the
  compile and the launch;
* a jit function compiled from a text that is not the one the dump can attest: one in an
  exported file whose source was replaced (e.g. `_unsafe_update_src`), or a generated one
  whose file name holds another text by now ("Generated sources").

A hook that replaces a stage after `ttgir` (`llir`, `ptx`) leaves the PTX the one that runs:
the PTX translation translates it, but the legacy TTGIR translation refuses the
specialization (a gap: its TTGIR is not what runs), and the dump takes the kernel's write
set as unknown (every pointer argument) instead of reading it from the TTGIR. A
`jit_post_compile_hook`, which `_do_compile` calls after the compile to observe it, is not
called (it changes nothing that is compiled); it is recorded if the host installs one.

## Generated sources

Triton compiles a jit function from its source text (`JITCallable.src`, derived from the
lines `inspect` gives for it when the JITFunction is made) and names its locations by the
function's file and line. Host code may make a jit function at run time from text it
generated: `unroll_varargs` (an xformers helper that kernel libraries copy) parses a kernel, unrolls
its variadic loops, and compiles the result under a made-up file name such as
`<unroll_varargs-NAME-N>`, patching `linecache.getlines` so that `inspect`
finds the text. Its TTGIR and PTX locations name no exported file.

While a launch compiles, the dump records every jit function Triton parses (the kernel and
every jit function it calls). One whose file is under the export root must have been
compiled from that file: the lines `inspect` gave for it are the file's lines at that
position now, and its source is what Triton derives from them (checked). One whose file
does not exist is a generated source: the text Python's `linecache` holds for that file
name is recorded, after the same check against it. Either check failing makes the
specialization `unmodeled` (refused, "Compiler settings at the launch"). Jit functions in
other files (the Triton library, other packages) are no analyzed sources, as before.

dump.py writes each generated source next to dump.json, `generated/<name>.py`, and lists it
in dump.json `generated_sources` under its name in KIR locations: the file name if it has
the `<...>` form, else `<basename>`, with `@` and a sha256 prefix of the text added where
another text of the run has that name (two texts under one file name are two sources, and
their kernels two variants). An entry has the `file` name Triton used, the copy's `path`, the
text's `sha256` and `lines`, the `functions` defined from it (name, `def` line) and its
`origin`: the module whose globals the function was made in, that module's file and the line
of a function of the same name there (the original that a generator such as
`unroll_varargs` copies), if there is one. Both translations read the copy as a source file
(the PTX translation through a `.file` map, the TTGIR translation through its location
table): KIR locations in it are `<name>:line`, work anchors and barrier names read its
text, and report.md shows its lines and lists the generated sources with their origins.

**Library kernels.** Host code may launch a kernel of the library Triton ships (e.g.
`triton.tlx.ops.kernels.mm.sm100`'s `matmul_kernel_tma_ws_blackwell`, which a kernel
module may wrap in its own autotuner): every location of it lies in the Triton package, none in the
export. Where the launched kernel itself is defined in the Triton package (by its module
path as imported: a link tree may map the files from elsewhere), its file and the file of
every jit function it calls in the same top-level subpackage of `triton` (`triton/tlx/`
there) are library sources: recorded as generated sources are (the same check that each
function was compiled from its file's text), with `kind` "library", the KIR name
`<triton/...>` by the module path, the copy at `library/triton/...`, and an `origin` naming
the module. The functions of other subpackages, the language's own helpers
(`triton/language/`) among them, stay no sources, so an instruction inlined from one is
located at its caller's line, as for an exported kernel; and a kernel of the export that
calls a library jit function keeps that function no source (as before).

## Occupancy queries

Host code may ask the driver how many CTAs or clusters of a kernel fit on the GPU at once
and pick a path by the answer, e.g. a persistent cooperative grid that needs every CTA
co-resident, with a slower fallback (patch 18). The dump answers for the GPU it models:
`num_sms` SMs (the case's) of the target architecture, all in one GPC, so a cluster may
take any SMs and CTAs of one cluster may share one. One SM holds as many CTAs of the
kernel as CUDA's occupancy rules for the architecture's per-SM limits allow
(`occupancy.LIMITS`: 2048 threads, 32 CTAs, 64K registers allocated per warp in units of
256, 228 KB of shared memory with 1 KB reserved per CTA, allocated in 128-byte units)
with the kernel's threads, registers per thread and static shared memory as ptxas
compiled them (the cubin's resource usage, `cuobjdump -res-usage`) and the query's
dynamic shared memory; the clusters are the SMs' CTAs divided by the cluster size. A
kernel whose resources cannot be read, another launch attribute, or a block or cluster
the kernel's compiled one contradicts is not modeled (the dump fails). Each query is
recorded with its answer and how it was reached (dump.json `inputs[...].host_queries`:
`call`, `kernel`, `loc`, `block`, `dynamic_smem`, `cluster`, `model` {num_sms, target,
ctas_per_sm, limited_by, registers, smem_per_cta}, `answer`); report.md lists them in
its environment section, report.json under `host_queries`. A real GPU splits its SMs
into GPCs a cluster may not span, so it may answer less than the model for the same SM
count: the verdicts are for the modeled GPU, as for every other host decision that
depends on the SM count.

## What dump runs, and what it monkeypatches (trust base)

Only device *queries*, device *placement*, the launch itself and the driver side of
compiled kernels (a warmup's function handle and attributes, 13; a host descriptor's
CUtensorMap encoding, 14; a CUtensorMap the host encodes itself, 15, and its copy to the
device, 16) are replaced. Every host computation (tile tables, grids, flag
selection, descriptor shapes, autotune pruning and pre-hooks, heuristics) is the real code
at the analyzed revision.

| # | Patch (gpu_free.py, capture.py, dump.py) | Why it is faithful |
|---|---|---|
| 1 | `triton.runtime.driver.active` = `CpuOnlyCudaDriver`: device 0, stream 0, target `GPUTarget("cuda", 100 or 103, 32)` (`--target`), `get_active_torch_device()` = cpu, `utils.get_device_properties()` = {multiprocessor_count: num_sms, max_shared_mem: 232448}; any other attribute raises | the launch-time target JITFunction compiles for; 232448 is the opt-in shared memory of sm_100 and sm_103 (Triton's own offline table) |
| 2 | `torch.cuda.is_available` -> True, `device_count` -> 1, `current_device` -> 0, `get_device_capability` -> (10, 0) or (10, 3), `get_device_properties` -> {multi_processor_count: num_sms, major 10, minor 0 or 3, name "cpu-only sm_10x stand-in", shared_memory_per_block_optin: 232448} | host code sizes grids and schedules from these; `num_sms` is the case's |
| 3 | `CudaOnCpu` TorchFunctionMode during import and the host call: any `device="cuda"`/`torch.device("cuda")` argument, and a device index (`device=0`, `.to(0)`: torch's CUDA device 0), becomes cpu; `Tensor.pin_memory()` returns the tensor; `pin_memory=` kwargs are dropped. Placement queries (`Tensor.is_cuda`, `is_cpu`, `device`, `get_device()`) of a tensor that stands for a CUDA tensor answer CUDA device 0: the case's tensor arguments (unless the case gives `"device": "cpu"`), what a CUDA placement request created or moved, and what a torch call made from such a tensor without a placement request (views, results, `*_like` tensors); `.cpu()`/`.to(<host>)` of one and `.cuda()`/`.to("cuda")` of a host tensor return a new view of the same storage with the other placement; `torch.device("cuda")` itself stays a CUDA device (requests made with it are rewritten) | values are unchanged; only placement differs, and what host code reads of it: a CUDA tensor's queries answer cuda:0 as on the GPU (host code validates placement, e.g. routers raise on CPU tensors, and sizes allocations with `device=x.device`), torch puts an op's result on its inputs' device, and torch's own code inside a call sees the CPU tensors (the mode is off there). Where the GPU would copy (a move between host and device) the CPU run returns a view of the same storage, so a later write to it is refused (`HostReads`, below) |
| 4 | `triton.knobs.nvidia.enable_c_cache = False` (before the kernel module is imported) | the C launch fast path would bypass `JITFunction.run`; no effect on the IR |
| 5 | `triton.knobs.compilation.always_compile = True` | the compile cache is keyed by content, not path: a hit would return TTGIR whose locs name another export |
| 6 | `JITFunction.run` wrapped to record `(args, kwargs, grid)`; `JITFunction._do_compile` replaced by a recorder that compiles the launch's specialization there, as `_do_compile` would (once per kernel-cache entry, under the compiler settings in effect at the launch: "Compiler settings at the launch"), records the launch and returns the compiled kernel, with a stand-in function handle as a warmup's (a `warmup` compile, e.g. `kernel.warmup(...)`, is not recorded: it does not launch, and returns the compiled kernel, 13) | `run` reaches `_do_compile` only after the real binder and `_pack_args` computed signature, constexprs, divisibility attrs and options, inside the host's call, so the compile sees the knobs, environment and compile-stage hook the host has in effect, as Triton's does on the GPU; `run` returns before launching, with the compiled kernel as on the GPU, so host code that keeps it to launch through it later without the JIT (a bound launcher: `kernel[grid](...)`, or `kernel.run(...)` after `kernel._init_handles()`) does; launching through a CompiledKernel the capture returned (a launch's or a warmup's, 13) is recorded as the same launch through `run` (17), whose arguments must specialize the kernel as the first launch did. The grid is evaluated on the binder's bound arguments, as `run` would; a grid callable is host code, and its reads are tracked like any other |
| 7 | `Autotuner.run` replaced: for every config of `prune_configs()` (after `early_config_prune` / `perf_model`): if the tuner would benchmark (several configs, or `ir_config_prune`), zero the `reset_to_zero` arguments (`pre_hook(..., reset_only=True)`); set `best_config` to the config; call the config's `pre_hook`; then `fn.run(..., **config.all_kwargs())` | that is what `Autotuner.run` does for the config it selects on a cold tuning cache; analyzing every candidate covers whichever one benchmarking would pick. Host code that runs after the autotuned launch sees `best_config` = the last candidate. `include_npot` autotuners are refused |
| 8 | a `torch.library.custom_op` entry point is called through its `_init_fn` | the Python body is the op; the dispatcher would only add fake-tensor checks |
| 9 | the case's `env` (pinned, above) and `module_overrides` | explicit host configuration of the analyzed run; reported with the case |
| 10 | `HostReads` TorchFunctionMode (with a TorchDispatchMode for aten ops) during the host calls, one for the whole run (`host_reads.py`) | observes torch calls (it calls each one unchanged) to track which data comes from launch arguments; see below |
| 11 | `torch.cuda.current_stream(device)` -> one stand-in for device 0's default stream whose only attribute is the handle `cuda_stream` = 0; any other attribute raises, and so does any device but 0 (a `cpu` device stands for device 0: patch 3 placed its tensors on the CPU) | the CPU run creates no stream, so the current stream is the default one, and 0 is the handle patch 1 reports to the launch path; host code reads it, e.g. to key per-stream buffers |
| 12 | `torch.cuda.device(device)` -> a context that changes nothing for device 0 (a `cpu` device stands for it, as in 11) and for -1 (torch's "no device"); any other device raises | device 0 is already the current device (2: `device_count` 1, `current_device` 0), so making it current is a no-op; placement only, like 3 |
| 13 | `kernel.warmup(...)` (`_do_compile` with `warmup`) compiles the specialization the launch would compile (as a launch does, 6) and returns that CompiledKernel; a second warmup, or a launch, of the same kernel-cache entry gets the same one (and a warmup after a launch of the entry the launch's). Its `_init_handles()` loads nothing, sets `function` to a stand-in CUfunction handle and `run` to a stand-in of its CudaLauncher (17). During the host run `ctypes.CDLL("libcuda.so[.1]")` and `ctypes.cdll.LoadLibrary("libcuda.so[.1]")` return a stand-in with only `cuFuncSetAttribute` (and `cuTensorMapEncodeTiled`, 15, and the occupancy queries, 18), on such a handle only, for `CU_FUNC_ATTRIBUTE_REQUIRED_CLUSTER_{WIDTH,HEIGHT,DEPTH}` only (any other driver function, attribute or handle raises): it returns `CUDA_ERROR_NOT_PERMITTED` (800) for a kernel whose PTX fixes its cluster dims (`.reqnctapercluster`), else 0 after recording the value; every later launch with that kernel-cache entry carries the attributes set so far in its LaunchRecord, `attrs.func_attributes`, and a launch of a kernel whose handle the host loaded (`_init_handles()`) and used in no call the stand-in answered (an attribute, an occupancy query, a driver launch) fails the dump | warmup compiles without launching on the GPU too, and later launches with that entry run the compiled kernel it cached, so attributes set on its function apply to them (not to other specializations, e.g. other constexprs); the driver documents the return codes (cluster dims set at compile time cannot be set at run time) and checks the values only at launch, so they are recorded as given (unset dims 0, the driver's default); a loaded handle may also reach a driver call the CPU run does not see (a library loaded before the host call, cuda-python), so a launch whose handle never reached the stand-in is not modeled |
| 14 | while dump builds a launch's LaunchRecord, after the host call (`capture.launch_record`), the driver stand-in's `utils.fill_tma_descriptor_tiled` (`gpu_free.recorded_tma_fills`) returns its arguments (address, CUtensorMap data type, element size, box, shape, strides, swizzle, padding) instead of encoding a CUtensorMap; during a host call it returns them wrapped in a stand-in CUtensorMap that host code may only pass to a launch (17); at any other time it is absent (host code calling it raises, 1), and the other descriptor fills (im2col, 1-D/2-D) always raise | Triton's own launcher code (`wrap_handle_tensordesc`, `make_tensordesc_arg`) derives each host descriptor's device parameter from the bound arguments, so the record is what the driver would be asked to encode; the parameter list is checked against the PTX `.entry` (count, kind, size, alignment) and block and cluster against `.reqntid` / `.reqnctapercluster`, any difference failing the dump; no host code runs while it is installed |
| 15 | the libcuda stand-in's `cuTensorMapEncodeTiled` (`tensormaps.TensorMaps.encode`) checks its twelve arguments against the requirements cuda.h documents for the function (tensormap address 64-byte aligned, data type and rank 1-5, global address 16-byte aligned (32-byte with interleave 32B or a packed 16-byte format), extents in [1, 2^32], strides multiples of 16 (32 likewise) below 2^40, box in [1, 256] with an inner extent a multiple of 16 bytes within the swizzle span, element strides in [1, 8], the interleave, swizzle, L2 promotion and OOB-fill enums and their documented combinations) and raises on any argument outside them, failing the dump; otherwise it records the encoding (data type, rank, global address and the host storage it lies in, extents, strides, box, element strides, interleave, swizzle, L2 promotion, OOB fill, the calling source line) and writes, where the driver writes the 128-byte CUtensorMap, a blob naming the record (`tensormaps.MAGIC`, the record's index and the sha256 of its JSON; no CUtensorMap starts with `MAGIC`), returning `CUDA_SUCCESS`. A launch argument whose first 128 bytes are a recorded blob carries the record (dump.json, the LaunchRecord parameter's `tensormap`, with `at`, the blob's offset in its storage, and `storage` resolved at the launch: the storage of its global address that a live tensor holds then, else null, which to_kir refuses); bytes that start with `MAGIC` but are no recorded blob fail the dump | for arguments the driver accepts, the CUtensorMap encodes exactly these fields (the driver's undocumented fields, e.g. its L2 hints, are not read by the analysis), and the PTX translation reads the descriptor from the record, not from bytes (frontend_ptx.md, "TMA descriptors"); the blob is what the host copies around, so a tensormap reaches the kernel only through data that holds the whole blob, unchanged |
| 16 | a one-program launch (grid (1, 1, 1)) of a kernel whose parameters are two pointers and constexprs, whose compiled TTGIR is exactly a 1-D copy of N elements from one pointer parameter to the other (`tensormaps.copy_kernel`: `tt.make_range {start = 0, end = N}`, one splat and one `tt.addptr` per pointer, one unmasked `tt.load`, one unmasked `tt.store` of the loaded value (a `ttg.convert_layout` of it allowed), `tt.return`, nothing else), runs on the CPU (`capture.Capture.carry`) when the N elements' bytes are 128, lie in the source's storage, are exactly a recorded blob (15) and have no launched source (HostReads: no launch may have written them), and the destination bytes lie in their storage, apart from the source's: the bytes are copied (dump.json `cpu_copies`), the launch's writes are not stale, and any other launch is skipped as every launch is | TTGIR's `tt.load`/`tt.store` of a tensor of pointers without a mask move every element, so on the GPU the destination holds the source's N elements after the launch; the source bytes are the host's own (no launch wrote them), so the GPU's copy reads the same bytes, provided the host neither changes nor frees the source before the GPU runs the asynchronous copy (assumed, not checked: e.g. a host that keeps its pinned sources in a list it clears every 16 encodings frees the oldest only after later launches on the stream, which run after the copy) |
| 17 | a launch of a warmup kernel that host code makes itself: through its launcher stand-in (`kernel.run(...)`, `kernel[grid](...)`; the stand-in has the CudaLauncher attributes host code reads: the cooperative and PDL flags, scratch sizes, auto-TMA recipes, and opaque argument annotations and signature metadata), or through the driver's C launcher (`driver.active.utils.launch`, the stand-in present during a host call) with the flat parameter list host code built (`make_tensordesc_arg` for a descriptor: a stand-in CUtensorMap, 14). It is recorded as the same launch through JITFunction.run (6) records it, `via` `compiled_kernel` or `driver`: each pointer passed as an address is the CUDA tensor whose `data_ptr()` host code read as it (unique up to dtype, shape, strides and offset, and alive), each CUtensorMap the TensorDescriptor it encodes (its base the tensor its address is the data pointer of, the block shape the descriptor type's), each constexpr its compiled value. The launch fails the dump unless the binder specializes these arguments as the warmup did (signature, constexprs, divisibility attrs), the driver launch's packed metadata, flags, argument annotations and signature metadata are the kernel's own launcher's and it passes no scratch buffer, and every parameter it passes is the one Triton's launcher builds for those arguments (a CUtensorMap's fill arguments included: `_device_params`) | the launch the GPU runs is the compiled kernel with the parameters passed; when these are exactly what Triton's own launcher would pass for the recovered arguments, the launch is the JIT one, so its LaunchRecord, snapshots and host-read tracking are those of patch 6. An address no tensor's pointer was read as (e.g. computed by host arithmetic), a pointer two different tensors share, a CUtensorMap the stand-in did not make, or parameters that differ in any way leave the launch unknown, so the dump fails rather than guess |
| 18 | the libcuda stand-in's occupancy queries, on a warmup kernel's handle: `cuOccupancyMaxActiveClusters` (the `CUlaunchConfig`'s block, dynamic shared memory and cluster dimension, its only modeled launch attribute; the kernel's `.reqnctapercluster` if it sets none) and `cuOccupancyMaxActiveBlocksPerMultiprocessor`, answered for the modeled GPU ("Occupancy queries") and recorded (dump.json `inputs[...].host_queries`) | host code reads the answer to pick a path (e.g. a cooperative grid that must be co-resident); the dump models a GPU of `num_sms` SMs, so it answers what that GPU would, from the architecture's per-SM limits and the kernel's compiled resources |

Consequences that are checked, not assumed:

* Every launch is skipped (but patch 16's copies of a recorded tensormap, which run on the
  CPU), so data a launch writes keeps its CPU contents afterwards.
  dump compiles every launched specialization, the analyzed kernel's included, and reads
  its TTGIR write set (`provenance.py`; side-effecting inline asm writes through its
  pointer operands when each of its instructions writes no memory and no input register,
  or is a shared-memory st/red/atom (no parameter) or a st/red/atom whose address is
  `[$k]` or `[$k +- n]` of one (`$k` numbered as Triton packs the operands, no tied
  constraints), else anywhere; if a store target is not
  traceable, e.g. an address loaded from a pointer array, or the asm may write anywhere,
  the write set is unknown: every pointer argument, and every storage its address hints
  point into). The inputs run in one process like consecutive calls, so a launch of one input
  may write what a later input reads (a module-level cache): one `HostReads` tracks the
  whole run, and launch indices, sources and write sets are run-wide. It tracks where
  host data comes from: every storage passed to a launch is a possible source from then
  on, and so is every storage an integer argument of the launch points into (an address
  hint: an integer scalar, or an element of the recorded contents of an int64 tensor,
  inside a storage some torch call touched); a torch call with such an input makes
  everything it writes derived from the same sources (copies, reductions, arithmetic,
  `.cpu()`, in-place ops, `__setitem__`); a call that turns such data into a Python value
  (`item`, `tolist`, `int()`, `bool()`, `numpy`, printing, ...; not shapes, strides or
  pointers) is a host read, and so is an aten op whose result shape or Python value
  depends on such data (`nonzero`, boolean indexing, `masked_select`, `unique`,
  `repeat_interleave`, `bincount`, `torch.empty(t)`, `arange(t)`: the
  `dynamic_output_shape` and `data_dependent_output` tags), one read per call; the grid
  callable's reads count. A source is stale if an earlier launch's write set covers its
  storage. dump.json lists per launch of the analyzed kernel the earlier writers of each
  tensor argument's data (`stale`) and per input the host reads of stale data made so
  far in the run (`stale_reads`: one in an earlier input may have filled a cache).
  to_kir refuses a KIR whose metadata tensor has a stale writer (e.g. a later launch of
  the same kernel reading what an earlier one wrote, or a host copy of it, or rows a
  kernel wrote into a pointer array's target), and a KIR with an input in which the host
  read stale data before the analyzed launch: the host may branch on it or size the
  launch with it (e.g. `fill[(int(cnt.item()),)]` after a kernel computed `cnt`). Either
  way the whole specialization is refused (a gap), not only that input; whether the
  host's control flow really depends on the read is not decided.
* A move between host and device (`.cpu()`, `.cuda()`, `.to(device)`, `pin_memory()`,
  `as_tensor(device=)`) copies on the GPU unless the data is already there, but on the
  CPU host it returns its input. A later write (any aten op's mutable argument) to a
  storage such a move returned would change both tensors on the CPU and one on the GPU,
  so it fails the dump with `HostAliasError` naming both lines (e.g. `shifted =
  meta.cpu(); shifted -= 2` before a launch reading `meta`).
* Arguments are snapshotted at capture time (later pre-hooks mutate descriptors).
* The specialization compiled is the one the launch would compile on the GPU: same
  `ASTSource` signature, constexprs and attrs, same options, same target, and the
  compiler settings in effect at the launch ("Compiler settings at the launch"). Triton derives
  `tt.divisibility = 16` from `data_ptr % 16` of pointers and from int values (and turns
  ints equal to 1 into constexprs); the values are the GPU's, and so are the pointer
  residues because every tensor's storage base is checked to be 16-byte aligned (CUDA
  caching-allocator blocks are 512-byte aligned; a misaligned CPU storage is an error).
  dump.json records the binder's specialization per parameter. `test_gpu_parity`
  compares the CPU-dumped TTGIR with a real launch on a GB300 (or B200) host.
* Every loaded module of a package present in the export was loaded from the export
  (checked after the import and after the host calls); a missing module cannot silently
  come from elsewhere.

## dump.json

```json
{"case": "...", "kernel": "...", "source": "...", "src_root": "...", "num_sms": 2,
 "target": {"name": "sm_100", "arch": 100, "max_shared_mem": 232448},
 "compiler": {"name": "triton", "version": "...", "libtriton_sha256": "..."},
 "env": {"case", "own", "unset", "read_by_sources", "computed_reads", "effective",
         "read_at_runtime", "triton_cache_invalidating"},
 "specs": {"<key>": {"kernel", "ttgir": "<key>.ttgir", "signature", "constexprs",
                     "attrs", "specialization": {param: [type, key]}, "options",
                     "shared_bytes",
                     "compile": {"knobs", "env", "same_as_default", "stages_hook",
                                 "sources", "unmodeled"}}},              // if any
 "inputs": [{"name", "other_launches": [kernel names],
             "stale_reads": [{"op", "loc", "after": launches before it, "writers": [writer]}],
             "launches": [{"spec": "<key>", "index": position among all launches of the run,
                           "grid": [x, y, z], "config": {...} | null,
                           "args": {param: snapshot}, "stale": {param: [writer]},
                           "via": "compiled_kernel" | "driver"}],  // via: host code
                                          // launched a warmup kernel itself (patch 17)
             "cpu_copies": [{"index", "kernel", "src", "dst", "bytes", "tensormap"}],
             "host_error": "...",         // only on an input the host rejected (above)
             "host_queries": [...]}]}     // only if host code asked for occupancy (patch 18)
 "generated_sources": {"<name>": {"file", "path", "sha256", "lines", "functions",
                                  "origin": {"module", "function", "file", "line"}}}
                                          // if any ("Generated sources")
```

`cpu_copies` (only when there are some) lists the launches patch 16 ran on the CPU: the
launch's position in the run, its kernel, its source and destination parameters, the bytes
copied and the index of the recorded tensormap they hold.

A writer is `{"launch": k, "kernel", "param"}`: launch k of the run may write the storage
the data comes from (`param`: the argument it writes through, or the integer argument
whose address hint points into the storage).

`specialization` is the binder's per-parameter result, e.g. `["*fp16", "D"]` (pointer
16-byte divisible), `["i32", ""]`, `["constexpr", 128]`. A snapshot is
`{"kind": "scalar", "value"}`, `{"kind": "tensor", dtype, elem_bytes, shape, strides,
storage_offset, storage: [lo, hi) bytes of the whole storage, data_ptr, values (integer
tensors)}` or `{"kind": "desc", dtype, elem_bytes, shape, strides, block_shape, padding,
base}`.
`<key>` hashes kernel, signature, constexprs, attrs and options, and the `compile` record's
settings where it has some ("Compiler settings at the launch").

Whichever translation runs (the PTX translation, `frontend_ptx.md`, and the P0-6 barrier
pass read them), a spec also has `ptx`, `ptx_sha256`, `tensordesc_meta`, `global_scratch`
(`size`, `align`), `profile_scratch_size` and `ptxas` (`path`, `version`: the release
Triton reads, e.g. 13.3), and each launch of `kernel` a LaunchRecord `launch` (`entry`,
the PTX entry name, `grid`, `block`, `cluster`, `smem_dynamic`, `attrs`, `params`) with
`ptxas`, the full version `ptxas --version` prints (e.g. 13.3.33), which gates the TMA
issuing rules.
Its `attrs` are the kernel's launch options, `pdl`, `cooperative` and
`preferred_cluster` (TLX `preferred_ctas_per_cga`, or null), plus `func_attributes` if
the host set function attributes on the launched kernel before the launch (patch 13):
`{"required_cluster": [x, y, z]}`, the values of
`CU_FUNC_ATTRIBUTE_REQUIRED_CLUSTER_{WIDTH,HEIGHT,DEPTH}`, 0 where unset (e.g. a kernel
launched with a preferred cluster of 3 that may fall back to single CTAs has
`[1, 1, 1]`). Its `params` follow Triton's launcher, with one tensor-descriptor ABI per
kernel: with the kernel's `tensordesc_meta` a host descriptor is its CUtensorMap record
(patch 14) plus `<d>.shape.i` / `<d>.stride.i`, without it decomposed into `<d>.<j>` (a
kernel mixing the two fails the dump). A tuple argument's leaves are parameters named as
the TTGIR names them (`<arg>.i`, `<arg>.<field>` of a named tuple), a descriptor among
them expanded in place as the launcher does (`<arg>.i.shape.0` ...); a launch through a
CompiledKernel or the driver (patch 17) passes a tuple argument as one value holding its
leaves'. A pointer parameter whose argument's first 128
bytes are a host-encoded tensormap's blob at the launch (patch 15) has `tensormap`: the
record (patch 15's fields, `index`, `loc`, `storage`) and `at`, the blob's byte offset in
its storage.

## KIR produced

This section is the TTGIR translation's (`LKV_FRONTEND=legacy`). The PTX translation
keeps the KIR per specialization, `case.inputs`, `target`, `compiler`, `grid`, `flags`,
`case.elision_flags`, the tensor and param names, the roles `default` / `partitionN`
with `threads_per_issue` 1 and the `loc` form; its statements, variables and barrier
names come from the PTX ("PTX translation" below; `frontend_ptx.md`, "Family
conventions").

* One KIR per specialization; `case.inputs` are the launches that compiled to it. The
  KIR `target` is the dump's (`sm_100` / `sm_103`), `compiler` its Triton version.
  Integer specialization attrs (divisibility by 16) split specializations, so inputs
  with different lengths can land in different KIR files.
* `params`: the TTGIR integer kernel arguments, including the per-descriptor arguments
  the host expands (`desc.shape.i` i32, `desc.stride.i` i64), plus `T.shape.i` /
  `T.stride.i` (i64) for every pointer tensor `T` the KIR declares; all valued from the
  host tensors. `inputs[].shapes` repeats the shapes. `T` has the most dims any launch of
  the specialization passes it with: one compiled kernel may take tensors of several ranks
  (a flat-indexed kernel that sums a `[S, R, C]` and an `[S, R]` buffer), and a launch with
  fewer dims is seen with leading dims of extent 1, as `unsqueeze(0)` adds them (stride
  `shape[0] * strides[0]`), which hold the same elements. A metadata tensor must be 1-D in
  every launch, and a tensor whose rank differs between launches may not be annotated by
  rows (`segments`, row ranges or `all_rows_of_segments` in `intended_writes`): which rows
  they name would depend on the launch, an error that says to split the case.
* `grid`: each input carries its own grid; the top-level grid is the first input's.
* `flags`: the boolean constexprs of the specialization (host-selected flags such as
  `ENABLE_LB`, `BROADCAST_Q`, `FULL_TILES`). Integer constexprs are compiled in.
  `case.elision_flags`: the case's `elision_flags`, if any.
* Tensors: pointer arguments the kernel accesses are `global`; host
  `TensorDescriptor` arguments are `desc` with `box` = the block of the `!tt.tensordesc`
  type (TMA block, `ir_ops.md`); metadata tensors are 1-D (a `load` index is the flat
  element offset). Role is `output` iff the kernel writes it
  (gstore/gatomic/tma_store/tma_reduce), unless the case says otherwise. Every output
  needs an `intended_writes` entry in every input (or the opt-out `unchecked`), so P0-3
  never passes by omission.
* Roles: `default` (the kernel's `num-warps`) and `partitionN` (partition region N, from
  0, with its `num_warps(W)` warps) of `ttg.warp_specialize`; a kernel without it
  has one `default` role. The code before and after the warp_specialize (barrier inits,
  shared values) runs in `default`; partition
  captures are rebuilt from kernel arguments and bound with `let` at role entry.
  `threads_per_issue` is 1: every TTGIR barrier/TMA/MMA op is a single-thread (leader)
  operation; a `perThread` arrive is emitted with `n = count x warps x 32`.
* Statements: `let` assigns (kir.py's mutable role environment). Loop-carried values are
  assigned before the loop and reassigned through `<name>.next` temporaries at the end
  of each iteration (parallel assignment); `scf.if` results are declared (0) before the
  if and assigned in both branches; an `scf.while` before-region is emitted before the
  loop and again at the end of the body; `max_iters` is a fuel of 65536 (the frontend
  does not prove loop bounds; exceeding it is a verdict error, never a pass). An early
  `return` (acyclic `cf` blocks without arguments) becomes nested `if`s.
* Variables: each integer SSA value on the slice that the translation binds (constants
  are inlined, kernel arguments are params) is one KIR variable, named by its printed SSA
  name (`%tile_id_34` -> `tile_id_34`; its temporaries add `.next`, `.in`, ...). The
  printer numbers sibling regions alike: an `scf.while`'s before and after regions, the
  branches of an `scf.if` and consecutive loop bodies restart at the same `%N`, `%argN`
  and `name_N`. The statements above also assign some values outside their region (an
  `scf.while` before region and its arguments, loop-carried values, the default
  partition's values at the role's top level). So values with one printed name can meet.
  They share the variable only where that is exact: neither is live (read before its own
  next assignment) where the other is assigned, and wherever both are visible (kir.md
  scoping) they have the same width and neither is a `for` variable. For example, a
  while's after-arguments share its before-arguments' variables, because the carry
  reassigns those before any read. Otherwise the value first assigned later is named
  `<name>@<TTGIR line>`, the line that defines it (`frontend/ttgir/var_names.py`).
* `addr` is set on every add/sub/mul/shl and trunc on an address path: the value flows
  into a pointer offset, a TMA coordinate, a descriptor's global address or a metadata
  load index through operands that carry it (not through comparisons, select/if
  conditions or masks).
* `loc` is `fbcode/<path relative to src_root>:line` of the innermost location in the
  kernel's source tree (the call site, for lines inside the Triton library), or
  `<name>:line` in a generated or library source the dump recorded ("Generated sources"). An event
  whose location is not such a line is an error (a compiler switch such as `USE_IR_LOC`
  rewrote the locations).
* Constexpr branches are resolved at compile time, so the mask-free variant a flag
  selects is its own KIR, checked on the inputs that select it; the case's
  `elision_flags` say which flags make it one (P0-5).

### Cluster Launch Control (CLC)

`clc_try_cancel` fetches, asynchronously, the id of a pending CTA the running CTA may
take over (or failure). Which CTAs launch and what each query returns is a property of
the hardware schedule, so it is input data: per input, to_kir emits one KIR input per
schedule, `<input>@clc:<schedule>`, with metadata tensors `__clc_launched[cta]` (1 if the
CTA starts) and `__clc_schedule[cta, k]` (the k-th query result, -1 = no more work).
`resident = min(grid, num_sms x CTAs-per-SM by shared memory)` CTAs start at once:

* `none`: every try_cancel fails; every CTA launches and runs only its own tile;
* `round_robin`: pending CTAs are stolen in order, cycling over the resident CTAs;
* `greedy`: CTA 0 steals every pending CTA.

Every role body is `let __clc_k = 0; if __clc_launched[pid.x] != 0 { ... }`, and the
k-th CLC query of a role (`ttng.clc_query_cancel`, PTX
`clusterlaunchcontrol.query_cancel`) reads `__clc_schedule[pid.x, k]`. That every role
reads the same response at its k-th query relies on the response barrier protocol, which
P0-4 checks on the same trace.

With clusters of c CTAs along x that span the grid's y and z extents (the PTX
translation, `frontend_ptx.md`; a 1-D grid's cluster `(c, 1, 1)`, or a `(c, gy, gz)`
cluster of a `(gx, gy, gz)` grid, e.g. a CuTe kernel's `(1, 3, 1)` column of CTAs) the
unit is the cluster: `max(1, resident // (c gy gz))` clusters start, a
try_cancel (`.multicast::cluster::all`) cancels a whole pending cluster, and every CTA of
the asking cluster receives the response, whose first CTA id is the cancelled cluster's
first CTA, `(x, 0, 0)` (TLX's `multi_ctas` adds the CTA's own rank). The schedules steal
whole clusters (round_robin cycles over the resident clusters, greedy gives every pending
cluster to cluster 0), and both tables stay per CTA x index, equal within a cluster: a
CTA launches iff its cluster does, and its k-th entry is the first x of the k-th cluster
its cluster steals (`ptx/sync.py` `with_clc`, shared by both families). Other cluster
shapes of a multi-dimensional grid are refused (gap).

### Encodings (the TTGIR translation; the PTX one's: `frontend_ptx.md`, "TMA descriptors")

* TExpr `ext` / `trunc` where `tt.addptr` sign-extends an i32 tensor offset that is added
  to another offset term (an i64 scalar base, or a second tensor addptr): the hardware
  sums the terms in 64 bits, so the i32 part keeps its own width (and its wrap check)
  and is extended per element. A single tensor term over the base pointer is emitted in
  its own width (offsets are read as signed). Used e.g. by row-statistics (`M`/`D`)
  loads and partial-tile dK/dV stores.

* A descriptor created in the kernel (`tl.make_tensor_descriptor` ->
  `ttng.tensormap_create`): every store/reduce through it is a `gstore`/`gatomic` of its
  base pointer argument with exactly the TMA footprint: element offsets
  `sum((coords + i) * strides)` (i64) and mask `0 <= coords + i < shape` in every dim,
  `i` ranging over the block. So P0-1 checks the stores against the base allocation and
  `intended_writes` names the base pointer (e.g. `c_ptr` of the tutorial GEMM). Loads
  through it are `tma_load`s of a `desc` tensor named after the scratch buffer, whose
  shape/strides are the extents, if those are host-side expressions; with runtime
  extents (dK/dV bounded by the segment end `end_k`) the extents are bound by `let`
  where the descriptor is created (stores must be in that role) and loads are refused.
  Extents are unsigned: the tensormap `global_dim` is a b32 that TMA reads unsigned (an
  extent of -64 is 2^32 - 64 elements, not an empty descriptor), so the KIR uses the i32
  extent zero-extended to i64, in the footprint mask and as a `desc` shape.
* The CLC response transaction is a `tma_load` of the constant 16-byte descriptor
  `__clc_response` on the response barrier.

## Soundness checks (every failure is a hard error with op and loc)

The TTGIR translation makes all of these. The PTX translation (the default) makes the
host-side ones too (metadata provenance and host reads, metadata written in the analyzed
launch, metadata layout, host descriptor extents, event locations, the case's names and
`elision_flags`, CLC on 1-D grids only, the cluster); for the op table, slicing, TMA, the
module and unsupported constructs it has its own rules and refusals (`frontend_ptx.md`,
"Refusals"; `ir_ops_ptx.md`).

* Every op is classified by the op table; unknown ops anywhere in the kernel are errors
  (they could hide events), not only those on the kept slice.
* Slicing: the backward closure of event operands and control operands of live
  structured ops must consist of value ops; a dropped or unsupported defining op aborts
  with both locs (`slice error: %x is defined by dropped op arith.mulf at ... but
  reaches the kept slice (mask of tt.load at ...)`).
* Metadata provenance and host reads against skipped launches (above).
* Metadata written in the analyzed launch: a metadata tensor whose storage (per input)
  overlaps another written tensor's or a written descriptor's base is refused: its
  recorded contents need not be what the kernel reads. One the kernel itself writes is
  marked `metadata_written` in the PTX translation's KIR (kir.md change 41): Lean leaves
  an input undecided where a write meets an element a load read.
* Metadata layout: contents are recorded in index order and `load` indices are element
  offsets from the tensor's data pointer, so a metadata tensor must be contiguous (stride
  1; a view at a storage offset too, whose recorded contents are its own elements), with
  recorded contents (integer tensors of at most 65536 elements).
* TMA descriptor extents: Layer 2 checks TMA accesses against the descriptor's extents
  (TMA clips there), so per input every in-extent element of a host descriptor, and of
  an in-kernel descriptor with host-side extents that a TMA load reads, must be an
  element of the base tensor's allocation (`kir.md`; the descriptor's element offsets
  `sum c_i x strides_i` from the base's data pointer, checked run by run).
* TMA: the block-tiling conditions of `ir_ops.md` (shared-memory tile = block, same
  NVMMA encoding, message box = tensormap box dividing the block), no `fp4Padded`,
  tensormap `elem_type` byte-sized and of the base pointer's element size, host
  descriptors with the block shape and element size of their type.
* Module: `ttg.num-warps` present, `ttg.threads-per-warp` 32, `ttg.target` = the dump's
  target.
* Cluster: a launch whose function's required cluster (`attrs.func_attributes`, patch 13)
  differs from its `cluster` is refused (a gap: which of the two the hardware uses is not
  modeled; `check_required_cluster`), its P0-6 KIRs too (each geometry's, `geometries`).
  So is one with a preferred cluster (`attrs.preferred_cluster`) other than its
  `cluster`, after the translation's own refusals (a gap: this translation checks one
  geometry; `check_preferred_cluster`).
* Unsupported constructs: cross-CTA barriers/arrives (`map_to_remote_buffer`,
  `ctaMask`, 2-CTA/multicast MMA, paired-MMA modules, `num-ctas > 1`), CLC with
  clusters or multi-dimensional grids, multicast/two_cta/im2col TMA, tensor-valued
  integer loads on the slice, unstructured loops or block arguments, non-i32 or
  unsigned (`unsignedCmp`) `scf.for` bounds, pointers or tensors carried by loops or
  yielded by `scf.if` (the `ptrs += BLOCK` / `offs += BLOCK` idioms: compute them from
  the loop index instead), pointers to sub-byte element types, side-effecting inline
  asm, two `tensormap_create` into one scratch buffer, two mbarrier arrays (or two
  loaded in-kernel descriptors) printed with one SSA name in sibling regions such as two
  partitions (KIR barrier and tensor names are kernel-wide).
* Malformed op text the translation does not expect is a `KirError` naming the op and
  its loc, never a crash.
* Event locations: every event's `loc` is a line of the exported sources or of a
  generated source the dump recorded.
* Case: `elision_flags` are boolean constexprs of the kernel.

## PTX translation

By default (`LKV_FRONTEND` unset, empty or `ptx`; `lkv.py run --frontend ptx`) `to_kir`
translates the PTX `dump` writes next to each TTGIR (`<spec>.ptx`) instead of the TTGIR,
with the shared PTX translation of both frontends and its op table: `frontend_ptx.md` and
`ir_ops_ptx.md` (TMA and bulk copies, clusters, CLC, refusals). The KIR has `ir` `"ptx"`
and, for launches in clusters, `cluster` (`kir.md` change 11). It also writes the P1
KIR for P1-1 and P1-2, one per specialization with tcgen05 instructions or a bulk store
(`<spec>.p1.json`, `frontend_ptx.md`, "P1 pass"; `LKV_P1=0` skips the pass:
`lkv.py run --no-p1` sets it, and `LKV_P1=1` otherwise). A specialization whose
launches prefer other cluster dims (`attrs.preferred_cluster`) is
also checked in the all-preferred geometry, `<spec>@cluster<dims>`, on every input
(refused where the launches break a rule CUDA states for the preferred dims): a P0 KIR
(whether or not the regular one translates) and a P1 KIR, both refused with CLC, and,
whatever the translation, a P0-6 KIR, the same geometries for each (`geometries`;
`frontend_ptx.md`, "Clusters, tcgen05, CLC", also for its limits). The case file, the
dump, the variant, tensor and param names, the inputs, the host-side checks ("Soundness
checks") and the `[to_kir] ... FAILED` lines stay; barrier and variable names are the PTX
translation's (`frontend_ptx.md`, "Family conventions"). `--frontend legacy`
(`LKV_FRONTEND=legacy`) selects the TTGIR translation above: it decides some constructs
the PTX translation refuses, refuses 2-CTA kernels and launches with a preferred cluster,
and checks neither P1 spec (P0-6, whose KIR comes from the PTX, is checked under both).

A scalar param's value in an input is the bits the PTX reads of the parameter
(`frontend_ptx.md`, "Launch records"; kir.md, `params`): the launch's argument packed as
Triton's launcher packs the LaunchRecord's signature `type` (`launch.host_bits`: an
integer's two's complement in the parameter's bytes, fp16 the IEEE half rounded to
nearest even, bf16 the float32's high 16 bits truncated, fp32 the float32 rounded to
nearest even, fp64 the double), as the signed value of the param's width, one of fewer
than 32 bits zero-extended into its `i32` param (`to_kir._scalar_value`, every pass: P0,
P0-6, P1). An fp32 argument 0.18 is 0x3E3851EC, so a branch on `scale != 0.0` takes the
path the GPU takes. A float argument of no recorded type, or a value its type cannot hold
(beyond the fp16, bf16 or fp32 range), refuses the input (error).

## Limitations

* Occupancy queries (patch 18) are answered for the modeled GPU: the case's `num_sms` SMs
  in one GPC. Verdicts that rest on such an answer hold for that GPU; a real GPU, whose
  clusters cannot span GPCs, may answer less for the same SM count and take another path
  ("Occupancy queries").
* A verdict covers the case inputs and the analyzed specializations only. Variants the
  host selects only for huge inputs (e.g. `USE_I64_IDX` for >= 2^31 elements) or through
  non-default environment switches are checked only where a case selects them (`env`).
* The TTGIR translation checks nothing below TTGIR (layouts, register allocation, PTX),
  the PTX translation (the default) nothing below PTX (ptxas, SASS) except the TMA
  issuing rules measured on hardware (`ir_ops_ptx.md`); P0-6 reads the PTX under both.
* A pointer tensor and a host descriptor over the same allocation (e.g. dK pointer
  stores and `desc_dk` TMA stores) are separate KIR tensors; KIR v1 has no way
  to say they alias.
* A descriptor whose extents exceed its base tensor refuses the specialization even if
  no access reaches the excess (accesses are checked against the extents).
* Host reads are tracked through torch calls only (`__torch_function__` and aten ops):
  reading a storage object or a data pointer's memory directly (`ctypes`,
  `numpy.from_dlpack`) escapes it. Address hints come only from integer scalars and the
  recorded contents of int64 tensors (not from pointers split into int32 halves, nor from
  tensors too large to record). Sources are whole storages, and any host read of stale
  data before the analyzed launch, in the input or an earlier one, refuses the
  specialization (every input of it), so the checks are conservative (a later `zero_()`
  does not make data fresh).
* A write to a tensor a move between host and device returned fails the dump even where
  the GPU would not have copied (the data already on the target device): the CPU run
  does not know where the data would live.
* A launch host code makes itself (17) is modeled only through a warmup kernel's own
  launcher or the driver stand-in's `utils.launch` during a host call; a launcher or
  module the host obtained otherwise (e.g. compiled before the dump, or a cuda-python
  launch) is not seen. A pointer argument is resolved by the tensors host code read data
  pointers of: a pointer a host computes (`t.data_ptr() + offset`) or one read from a
  temporary view no longer alive at the launch fails the dump.
* The libcuda stand-in (13) answers only `ctypes.CDLL` and `ctypes.cdll` called during a
  host call with a file named `libcuda.so` or `libcuda.so.1`: a host that loads the
  driver otherwise (a `CDLL` or `cdll` bound before the call, e.g. at import, a versioned
  file name, cuda-python) gets the real library, if there is one, which receives a
  stand-in handle, and the attributes it sets are not recorded. A launch of a kernel
  whose handle the host loaded fails the dump unless the stand-in recorded an attribute
  for it; a host that sets some attributes through the stand-in and others through the
  real library gets only the former recorded.
* A host-encoded tensormap (15) reaches the kernel only through a copy launch patch 16
  recognizes, or as the host's own bytes passed to the launch: a copy by any other kernel,
  through cuda-python or a `cudaMemcpy` the CPU run does not see, or a blob the host changes,
  leaves the pointer without a record (the PTX translation then refuses the TMA through
  it), and only `cuTensorMapEncodeTiled` is modeled (im2col and the other encode functions
  raise, 13). The PTX translation translates loads and prefetches through such a tensormap,
  not stores or reduces (`frontend_ptx.md`, "TMA descriptors").
* Environment variables read by name in the exported sources are pinned, as are
  compiler switches; variables read by libraries outside those prefixes (torch,
  torchao) are not.
* A jit function made from generated text is a generated source only where its file name
  is no file: text a host writes to a real file outside the export (e.g. a temporary
  directory) is not an analyzed source, so its lines fall back to the export's call sites,
  or the locations are refused where it has none.
* A specialization is compiled under the settings of the first launch (or warmup) of its
  kernel-cache entry in the dump's run, the case's inputs in order in one process; a
  production process may have compiled the entry earlier, under other settings (Triton's
  cache keeps no knob values).
* `test_gpu_parity` needs a GB300 (or B200) host. Without a GPU it skips.
* CLC is analyzed under three schedules, not every schedule the hardware may produce.
* 2-CTA (cluster) kernels need cross-CTA events (target CTA of an arrive, DSMEM copies)
  that the TTGIR translation does not emit: the PTX translation (the default,
  `frontend_ptx.md`) checks them.
* The TTGIR translation refuses a launch with a preferred cluster
  (`attrs.preferred_cluster`) other than its cluster dims, as it checks one geometry;
  P0-6 and the PTX translation check both ("PTX translation").
