# lean_kernel_verify (LKV)

LKV checks Blackwell GPU kernels for hangs, out-of-bounds or wrapped addresses, missing
or duplicate output writes, mbarrier protocol errors, named barriers that not all their
warps reach alike, unordered reuse of tensor memory (TMEM) or of the shared memory and
tensormaps a TMA store may still read, and generic and TMA accesses of the same shared
memory with no proxy fence between them; on request also for waits on global memory that
another CTA may never satisfy, and for nondeterministic writes. Every check is decided in
Lean 4, with no GPU and no hand-written model of the kernel: the kernel's real host code
and compiler run on a CPU-only machine and produce its PTX and its launches, a mechanical
translator turns the PTX into a small kernel IR (KIR), and Lean evaluates every role of
every CTA on the concrete inputs of a case file and proves each spec or its negation from
one native evaluation per input (the trust of `native_decide`).

LKV reads PTX, which Triton, the CuTe DSL and nvcc all hand to `ptxas`, so one translator
and one op table serve every kernel language; only the host adapter, which runs a
kernel's host code and records its PTX and launches, depends on how the kernel is built
and launched. LKV has adapters for TLX/Triton, the CuTe DSL and host code that embeds
PTX text, assembles it at run time and launches it through the
CUDA driver (raw PTX); CUDA C++ kernels compile to PTX as well but need an
adapter LKV does not have yet.

Verdicts cover the inputs of the case file, not every shape. LKV does not check
numerics, performance, or race and deadlock freedom in general ([Limits](#limits)).

## Status

- Runs anywhere (Linux, Lean 4.34.0, Python 3.12 or newer): `scripts/lkv.py check`,
  the Lean layer on KIR files, and the tests listed under [Tests](#tests).
- `scripts/lkv.py run`, from a case file to a report, still builds its host adapters and
  translator with Buck2 inside the monorepo LKV is developed in, and
  `scripts/lkv.py export` reads kernel sources from that monorepo; from a clone of this
  repository both stop with an error. A runner for plain Python environments is planned.

## What it checks

| Spec                               | FAIL: a violation certain in the extracted model                                                                                                                          |
| ---------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| P0-1 global accesses in bounds     | a masked-in access outside its allocation, a plain write outside its work item's segment, an i32/i64 wrap on an address path, or a metadata load outside its tensor       |
| P0-2 role trip-count agreement     | a wait for a barrier completion that never comes, a wait cycle or a spin on a shared-memory counter that cannot end (a hang), or arrivals that do not split into one fixed share per arriving role and that happens-before does not put in their phases |
| P0-3 output coverage exactly once  | an intended output element that plain stores write zero times or more than once, or a plain store outside the intended region                                             |
| P0-4 mbarrier protocol             | a parity other than 0 or 1 or a stale one, expect_tx bytes that differ from the TMA bytes landing in a waited phase, TMA bytes landing where nobody waits, or an `mbarrier.inval` before a wait observes a commit on its slot, or before another role's last use of the slot |
| P0-5 mask-elision soundness        | an input on a host-selected mask-free fast path that violates P0-1 or P0-3                                                                                                |
| P0-6 named barriers convergent     | a named-barrier instance (`bar.sync`, `bar.arrive`) that the warps its count names do not all reach with one count, or a wait on one that never ends                      |
| P0-7 global waits reached (opt-in) | a take of a tagged global word that waits forever, or a take of another CTA's store on a grid over the co-resident capacity (CTAs that synchronize through global memory) |
| P2-1 reductions in a fixed order (opt-in) | floating-point atomic or TMA reduce-adds (or a store and a reduction) to one element from CTAs of different clusters, whose order nothing fixes |
| P2-2 CLC schedule invariant writes (opt-in) | an element written a different number of times, or by another kind of write, under another of the CLC schedules |
| P2-3 no nondeterministic stored values (opt-in, PTX translation) | a global store of a value derived on every path from an atomic's result, a timer, %smid or a performance counter |
| P1-1 TMEM reuse ordered            | two tcgen05 ld/st/cp/mma accesses of different roles to a common TMEM cell, one of them a write, that the kernel's barriers and waits do not order                        |
| P1-3 async-proxy shared-memory accesses ordered | a generic access of shared memory (`ld.shared`, `st.shared`, ...) and a TMA or bulk copy landing, a bulk store or a CLC response on the same bytes, one of them a write, that neither a `fence.proxy.async` on a happens-before path between them nor the landing's mbarrier orders |
| P1-2 async store sources reuse ordered | a write to the shared memory or the tensormap a TMA or bulk store may still read (before a `cp.async.bulk.wait_group{.read}` of its issuing thread completed its group: `.read` covers both) that the kernel's barriers and waits do not order after that read |

Each (compiled variant, input, spec) gets one of four verdicts: **PASS** (the theorem
is proved), **FAIL** (a certain counterexample, reported at the kernel's source line),
**ERROR** (LKV, the case or the environment failed and must be fixed) or **UNDECIDED**
(a known limit, such as a construct the translator refuses by design). Findings that can
be harmless are notes and never change a verdict. A run exits with 1 if a verdict
FAILs, else 2 on any ERROR, else 0 (a P1 spec's FAILs count only with `--p1-strict`, its
ERRORs always). P0-7 runs where CTAs synchronize through global memory (the case key
`gsync`, which work claims and tickets turn on by themselves where the translation would
refuse them), the P2 specs for a case with `"determinism": true`; both count like the P0
specs. Where CTAs claim work through atomic counters, Lean evaluates one representative
order of the claims and keeps its PASSes only on the inputs a certificate covers (the
ticket certificate for last-arriver tickets, the cursor certificate, up to a cap, for work
cursors: every order of the claims passes what the representative order passes);
elsewhere they are UNDECIDED. The exact definitions are in
[references/specs.md](references/specs.md).

## How it works

```
kernel sources + case file (public host entry point, config, small concrete inputs)
  |  host adapter (frontend/ttgir/: TLX/Triton, frontend/cute/: CuTe DSL, frontend/rawptx/:
  |  host code that embeds PTX): the real host code and compiler on a CPU, device queries
  |  patched (raw PTX: against a model of the CUDA driver and ptxas), launches recorded
  v
the PTX of every compiled kernel + every launch (grid, block, cluster, parameters,
decoded TMA descriptors)
  |  frontend/ptx/: one PTX op table and program slicing for every kernel language; an
  |  instruction it has no row for, or cannot translate exactly, stops the variant
  v
KIR (JSON): roles, structured control flow, exact-width integer expressions, events; per
variant a P0 KIR, a P0-6 KIR (named barriers) and, with TMEM or asynchronous copies, a
P1 KIR
  |  frontend/kir.py checks the contract; frontend/emit_lean.py writes Lean and data files
  v
lean/KV: every role of every CTA evaluated per input into event traces, then per spec
  |  the theorem KV.Holds .<spec> kernel input or its negation
  v
report.md / report.json: a verdict per (variant, input, spec), findings at source file:line
```

The translator keeps only the instructions that define control flow, addresses, masks,
barrier operands or events, and refuses a variant, naming the PTX instruction and its
source line, if a value it drops (floating-point data, tensor memory contents, a data
load, shared memory it cannot trace to the store that wrote it) reaches one of them. A
verdict rests on the PTX it translates (nothing below it is checked; the op table's TMA
issuing rules are measured on Blackwell hardware for each `ptxas` version), the host
adapter's patches, the op table, `native_decide`, for P0-2, P0-4 and the P1 specs a
phase-ledger algorithm that is argued sound but not proved (for the P1 specs also pair
searches argued to miss no pair, and tested against searches of every pair), for P0-6
the barrier pass's uniformity rules and, for arrive-based protocols, the warp-ahead
reading, and the further items of the trust base. The translation is in
[references/frontend_ptx.md](references/frontend_ptx.md), the architecture and the trust
base in [references/design.md](references/design.md).

`lkv.py run --frontend legacy` translates the compiler IR (TTGIR for TLX/Triton, MLIR for
the CuTe DSL) instead: an older translator, kept for constructs the PTX translator still
refuses; it refuses others (e.g. TLX/Triton cluster kernels) and does not check P1-2,
P1-3 or P2-3 (for TLX/Triton, no P1 spec at all). Raw-PTX cases have only the PTX
translation.

## Requirements

- Linux.
- Lean 4.34.0, core Lean and Std only (no Mathlib, no Lake): set `LEAN_TOOLCHAIN_DIR`
  to a toolchain directory with `bin/lean` and `lib/lean` (an unpacked Lean release),
  or put its `lean` on `PATH` (e.g. `elan default leanprover/lean4:v4.34.0`).
- Python 3.12 or newer. `lkv.py check`, the Lean layer and the PTX translator use the
  standard library only.
- For `lkv.py run`, the kernel's own Python stack: a Triton with TLX and PyTorch for
  TLX/Triton kernels, `nvidia-cutlass-dsl` 4.4.2 or 4.6.1 exactly (the release the case
  names) and PyTorch for CuTe DSL kernels, or PyTorch, `cuda-python` and Triton (for its
  bundled `ptxas`) for raw-PTX host code. No GPU.

## Quick start

```bash
git clone https://github.com/facebookresearch/lean_kernel_verify
cd lean_kernel_verify
export LEAN_TOOLCHAIN_DIR=/path/to/lean-4.34.0-linux   # or Lean 4.34.0's lean on PATH

python3 -I scripts/lkv.py check tests/lean/pipeline_ok.kir.json \
  tests/lean/floor_tile_tail.kir.json --out /tmp/lkv_check
```

The first run builds `lean/KV` and its native library `libKV.so` in
`/tmp/lkv_lean_build_$USER/<hash>`, one directory per `lean/` sources and toolchain
(`LKV_LEAN_BUILD` overrides the directory). Lean evaluates independent parts of an input
(cluster ledgers, pair searches) in parallel tasks on `LKV_LEAN_THREADS` threads (`lkv.py`:
the CPUs divided by `--jobs`, at least 2), and the CTAs in runs of consecutive CTAs, each in a
thread of its own (at most 16). `pipeline_ok`
passes every spec; `floor_tile_tail` launches `N // 64` programs of 64 rows, so for
N = 100 and N = 40 the rows after the last full tile are never written:

```
[lkv] lean 1/2 pipeline_ok: 0 FAIL, 0 ERROR, 0 UNDECIDED, 15 notes (0.4 s)
[lkv] lean 2/2 floor_tile_tail: 2 FAIL, 0 ERROR, 0 UNDECIDED, 0 notes (0.5 s)
...
[lkv] result: FAIL (exit status 1); FAIL: 2 certain violation(s) (P0-3: 2)
```

`/tmp/lkv_check/report.md` gives the verdict per input and spec and the counterexample
(`tensor out: 576 intended element(s) never written by a plain store: rows [64, 100)`);
`report.json` has the same data for scripts.

Where `lkv.py run` works (see [Status](#status)), a case runs end to end with
`python3 -I scripts/lkv.py run CASE.json --src DIR`, `DIR` holding the kernel sources at
the revision to check. [SKILL.md](SKILL.md), "Run a case", has the options and how to
check a fix against its base.

## Write a case

A case file names the kernel's source, its public host entry point, small concrete
inputs and the annotations the specs need: segments, work items, intended output
regions and mask-elision flags. The annotations name values; they never model behavior.
Because verdicts cover only the case's inputs, choose the shapes and conditions the
kernel's callers produce: partial last tiles, more work items than SMs with odd and even
tile counts, and every host-selected variant they reach. Leave out very unlikely inputs
(an empty query, a window of 2^31 - 1, misuse the docs rule out) unless they are asked
for. Minimal cases:
[tests/e2e/cases/probe_tlx.json](tests/e2e/cases/probe_tlx.json) (TLX/Triton) and
[tests/e2e/cases/probe_cute.json](tests/e2e/cases/probe_cute.json) (CuTe DSL);
`tests/e2e/cases/` also has small cases with racy and fixed inputs for P1-1, P1-2 and
P1-3. How to write one: [references/cases.md](references/cases.md), and for host code
that embeds PTX [references/frontend_rawptx.md](references/frontend_rawptx.md).

## Tests

```bash
tests/lean/run_all.sh                    # Lean layer: verdicts, counterexamples and notes of every KIR fixture
python3 -I tests/ptx/test_translate.py   # PTX translator, pure Python (also the other tests/ptx/test_*.py but test_gpu_*)
python3 -I tests/cute/test_core.py       # legacy CuTe DSL translation, pure Python
python3 -I tests/e2e/test_e2e.py Unit    # lkv.py's reading of Lean's output, its report and command line
```

`run_all.sh` also self-checks the evaluator on the fixtures' inputs (the parallel
evaluation, the shared analyses and the pair searches against reference implementations)
and tests `lean/KV/Fp.lean` against a Python reference and `lean/KV/Val` on
`tests/lean/val_real.lean` (see [Planned features](#planned-features)).

The host adapters' tests need the kernel's stack: `tests/ttgir/test_ptx_capture.py`
(Triton with TLX) and `tests/cute/test_ptx_capture.py` (CuTe DSL) check the PTX and the
launch records they capture, `tests/ttgir/test_compiles.py` and `test_driver_launch.py`
more of the TLX/Triton dump (compiler settings at the launch, generated sources, launches
the host makes itself), `tests/rawptx/` the raw-PTX adapter (its driver and ptxas models,
recordings, write sets), and the probe tests of `tests/e2e/test_e2e.py EndToEnd` run
`lkv.py run` (its `test_lean_fixtures` runs `lkv.py check` and needs only Lean). On a
Blackwell GPU, `tests/ptx/test_gpu_*.py` check the TMA issuing rules, packed sub-byte TMA,
the TMA descriptor decoder, the TMA unit's address wrap and the numeric contracts of the
approximate instructions and of `tcgen05.mma` against the hardware, and
`tests/ttgir/test_gpu_parity.py` and `tests/cute/test_gpu_parity.py` that the CPU-only
run compiles what a real launch compiles. The other tests in `tests/ttgir/` and
`tests/cute/` mostly cover the legacy IR translators.

## Repository layout

```
SKILL.md       the same workflow as an Agent Skill, for coding agents
frontend/      Layer 1: ptx/ (the PTX translator, one for every kernel language),
               ttgir/ (TLX/Triton), cute/ (CuTe DSL) and rawptx/ (host code that embeds
               PTX): the host adapters and their KIR assembly, with the legacy IR
               translators of TLX/Triton and the CuTe DSL; kir.py (the KIR contract),
               emit_lean.py and emit_data.py (KIR to Lean)
lean/KV/       Layer 2: the KIR AST, the evaluator and the specs (Spec/); Fp.lean and Val/
               for the planned value specs
scripts/       lkv.py (run, check, export) and the Lean build and check scripts
references/    the documentation below
tests/         lean/ (Lean layer), ptx/ (PTX translator), ttgir/, cute/ and rawptx/ (host
               adapters), e2e/ (lkv.py end to end)
```

## Documentation

| Document                                                                                                      | Covers                                                               |
| ------------------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------- |
| [SKILL.md](SKILL.md)                                                                                          | running LKV and reporting its verdicts, written for coding agents    |
| [references/design.md](references/design.md)                                                                  | the architecture and the trust base                                  |
| [references/specs.md](references/specs.md)                                                                    | each spec's definition, notes and verdicts, `report.json`, limits    |
| [references/frontend_ptx.md](references/frontend_ptx.md), [ir_ops_ptx.md](references/ir_ops_ptx.md)           | Layer 1: how the PTX becomes KIR, refusals; the PTX op table         |
| [references/numerics_contracts.md](references/numerics_contracts.md)                                          | the measured numeric contracts of the approximate PTX instructions and of `tcgen05.mma` |
| [references/kir.md](references/kir.md)                                                                        | KIR, the JSON contract between the layers                            |
| [references/frontend_ttgir.md](references/frontend_ttgir.md), [frontend_cute.md](references/frontend_cute.md) | the host adapters (TLX/Triton, CuTe DSL): case formats, host patches |
| [references/frontend_rawptx.md](references/frontend_rawptx.md)                                                | the raw-PTX adapter: case format, driver and ptxas models            |
| [references/cases.md](references/cases.md)                                                                    | writing a case file                                                  |
| [references/bug_taxonomy.md](references/bug_taxonomy.md)                                                      | which bug classes are checked, and why                               |

## Limits

- Verdicts cover only the case's inputs and the compiled variants they select.
- Kernel languages: TLX/Triton (warp-specialized kernels in both dispatch forms Triton
  emits, from TLX or upstream Triton) and the CuTe DSL (`nvidia-cutlass-dsl` 4.4.2 and
  4.6.1), each for sm_100 and sm_103, and host code that embeds PTX; not yet CUDA C++.
- Clusters: 2-CTA and other cluster kernels get the P0 specs (remote barriers, multicast
  and `cta_group::2` TMA loads and commits, distributed shared-memory bulk copies,
  `st.async` and `red.async` into another CTA, the cluster barrier, cluster launch
  control), and P1-1, P1-2 and P1-3 run per cluster (a `cta_group::2` MMA or copy accesses
  the TMEM of both CTAs of its pair). A TLX/Triton launch with a preferred cluster is
  checked with every cluster regular and with every cluster preferred; a CuTe DSL launch
  with one is refused.
- Refused, with a message naming the PTX instruction and its source line: constructs the
  translator cannot translate exactly, among them im2col TMA
  ([references/frontend_ptx.md](references/frontend_ptx.md), "Refusals").
- A spin on shared memory (a loop waiting for another thread's write) is assumed to end,
  so P0-2 and P0-7 do not pass on its variant, unless it waits on a counter P0-2 decides.
- P2 (opt-in) checks the order of writes and the sources of stored values, not bitwise
  reproducibility: races on data the kernel reads, floating-point order inside a role and
  grid invariance are not checked, and writes inside one cluster are undecided.
- Not checked: anything below the PTX (`ptxas`, SASS), numerics
  ([Planned features](#planned-features)), tcgen05 fences, TMEM lifetime, the proxy order
  of MMAs' shared-memory operands (P1-3 has no event for them). A P0-2 or P0-4 PASS means
  the phase ledger found no violation, not that the kernel is free of deadlocks or races.

The full list is in [SKILL.md](SKILL.md) ("Limits") and
[references/specs.md](references/specs.md) ("Limits").

## Planned features

Numeric verification is in progress and not usable yet. It adds one pass to the same PTX
translation, opt-in per case through its `numerics` key, and value specs that Lean decides
by the same rules as the specs above: Lean core and Std only, a FAIL only with a concrete
witness (otherwise UNDECIDED), verdicts only for the case's shapes and inputs. Parts
marked "in the repository" exist already; no spec uses them yet.

- A value pass turns the PTX into a V KIR: the P0 KIR plus value statements for the
  kernel's data (loads, arithmetic with PTX's rounding and flush-to-zero semantics, stores
  and reductions; later the values of asynchronous TMA and tcgen05 copies and of MMAs).
  The V KIR format is in the repository ([references/kir.md](references/kir.md), change
  52); the pass is not.
- E0: outputs depend on no undefined value. N2: outputs are determined by the inputs (no
  value race or unordered floating-point reduction decides one).
- E1: each output equals a reference expression in real arithmetic, decided by the
  real-arithmetic equivalence checker `lean/KV/Val` (in the repository, proved sound in
  Lean; in `tests/lean/val_real.lean` online softmax, with and without FlashAttention 4's
  lazy rescale, attention and log-sum-exp equal their naive references, and a scale applied
  twice, a padded key or a dropped block are told apart). E2: outputs equal another
  program's, bit for bit, on the same inputs.
- N1: no NaN, infinity or saturation on a declared input domain. N3: outputs within an
  error bound (absolute, relative or in ulps) of the real-arithmetic reference.
- Floating point bit for bit: `lean/KV/Fp.lean`, a model of PTX's floating-point formats
  and operations (in the repository), and numeric contracts measured on Blackwell (in the
  repository, [references/numerics_contracts.md](references/numerics_contracts.md)): the
  error of PTX's approximate (MUFU) instructions, measured on all their inputs (sm_100a),
  and how `tcgen05.mma` aligns, truncates and rounds (sm_100a and sm_103a).
- Tensor dtypes from the launch records.

Also planned: a runner for `lkv.py run` in plain Python environments ([Status](#status)).

## Contributing

See the [CONTRIBUTING](CONTRIBUTING.md) file for how to help out.

## License

lean_kernel_verify is MIT licensed, as found in the [LICENSE](LICENSE) file.
