---
name: lean-kernel-verify
description:
  'Mechanical safety checks of Blackwell GPU kernels (TLX/Triton, CuTe DSL)
  in Lean 4 with no hand-written kernel model: on a CPU-only machine the real
  host code and compiler produce the PTX and IR, a sliced op-table frontend
  turns one of them into KIR (the PTX by default), and Lean decides
  per case input, as native_decide does,
  P0-1 bounds and address wrap, P0-2 role trip counts (hangs), P0-3 output
  coverage exactly once, P0-4 mbarrier protocol (parity, expect_tx bytes),
  P0-5 mask elision on host-selected fast paths and P0-6 named barriers
  convergent, P0-7 global waits reached (opt-in, TLX/Triton CTAs that
  synchronize through global memory), plus, reported apart, P1-1 TMEM reuse
  ordering, P1-2 async store sources reuse ordering (a TMA store source or
  tensormap rewritten too early) and P1-3 async-proxy shared-memory accesses
  ordered (a missing fence.proxy.async between generic and TMA accesses). For
  checking a kernel revision or a fix for hangs, out-of-bounds or wrapped
  addresses, missing or duplicate writes, barrier bugs and reuse races on the
  shapes callers use (partial tiles, multi-wave grids), or writing a case file for a
  new kernel; verdicts cover the case inputs only.'
---

# lean-kernel-verify: compiler output to Lean verdicts for seven P0 specs and P1-1..P1-3

The skill checks a TLX/Triton or CuTe DSL kernel at a given revision against
seven P0 safety specs (P0-7 opt-in; and, reported apart, three P1 specs), on the
concrete inputs of a case file, with no model of the kernel: the real host code
and compiler produce the PTX and IR on a CPU-only machine, a mechanical frontend
turns one of them into KIR (the PTX by default, else the IR), and Lean proves or
refutes each verdict as a theorem (one native evaluation per input decides every
spec, with the trust of `native_decide`).

**Use it** to formally check a Blackwell kernel, or a fix against its base, for
hangs, out-of-bounds or wrapped addresses, missing or duplicate output writes,
mbarrier parity or expect_tx bugs, named barriers not all their warps reach alike
(P0-6), unordered TMEM reuse across warps (P1-1, e.g. a scale-factor copy
into a TMEM region that another warp is still loading) and shared memory or a
tensormap rewritten while a TMA store may still read it (P1-2), generic shared-memory
accesses and TMA copies or stores of the same bytes with no `fence.proxy.async` between
them (P1-3, e.g. a slot refilled by TMA while other warps still read it with `ld.shared`),
especially on partial and multi-wave shapes, including 2-CTA (cluster) kernels
for the P0 specs (CuTe; TLX/Triton in the PTX translation, also with cluster
launch control); or to add a case for a new kernel.
**Do not use it** for numerics, performance, CUDA C++ kernels, or general
race/deadlock freedom (see Limits).

```bash
S=/path/to/lean_kernel_verify   # the directory of this file
```

## Pipeline

```
kernel sources exported at REV + case file (host entry point, config, small concrete inputs)
  | Layer 1: CPU only, real code (frontend/)
  |   the real host code runs on CPU tensors; device queries are patched; launch intercepted
  |   TLX/Triton: triton.compile -> TTGIR and PTX (sm_100 or sm_103)  frontend/ttgir/dump.py
  |   CuTe DSL:   cute.compile -> MLIR stages and PTX (sm_100/sm_103) frontend/cute/main.py
  |   to_kir: the PTX translation (frontend/ptx/, one core for both families), the
  |   default: op table + program slicing (refuses on anything unknown);
  |   --frontend legacy translates the TTGIR / CuTe DSL MLIR (analyzed stage) instead
  v
KIR JSON per compiled flag set: roles, structured control flow, exact-width integer exprs,
  |   events, inputs; frontend/kir.py (contract check) -> frontend/emit_lean.py
  |   every variant, whatever the translation: the barrier pass (frontend/ptx/nbar.py)
  |   writes the P0-6 KIR <spec>.nb.json / <kernel>__<digest>.nb.json from its PTX
  |   TLX/Triton, a launch with a preferred cluster: also <spec>@cluster<dims> KIRs, every
  |   cluster of the preferred size (P0-6; P0 and P1 in the PTX translation)
  |   PTX translation, either family: a second pass writes the P1 KIR <spec>.p1.json /
  |   <kernel>__<digest>.p1.json for P1-1 (+ TMEM and tcgen05.wait events), P1-2
  |   (+ bulk store, group, shared-memory and tensormap write events) and P1-3 (+
  |   shared-memory reads, async-proxy landings, proxy fences), with named barriers;
  |   the P0 KIR does not change (legacy CuTe translation: P1-1 only)
  v
Layer 2: lean/KV evaluates every role of every CTA per input -> event traces
  |   #lkv_check kernel input <specs>: one evaluation per input, then per spec the theorem
  |   KV.Holds .<spec> kernel input or its negation (P0 KIR: P0-1..P0-5, with sync tensors
  |   also P0-7 .gwait; P0-6 KIR #lkv_check_nb: .namedBarriers; P1 KIR #lkv_check_p1:
  |   .tmemReuse / .storeReuse / .proxyFence)
  v
report.md / report.json: verdict per (variant, input, spec), findings at source file:line;
  P0-6 with the P0 specs; P1-1, P1-2 and P1-3 each in a section of its own
```

## Setup (no GPU needed)

- **Lean 4.34.0**, core Lean + Std only (no Mathlib; do not use `lake`).
  `scripts/lean.sh` takes the toolchain from `LEAN_TOOLCHAIN_DIR` (a directory with
  `bin/lean` and `lib/lean`), else the `lean` on `PATH` (e.g. from elan);
  `scripts/build_lean.sh` compiles `lean/KV` and the native `libKV.so` into
  `/tmp/lkv_lean_build_$USER/<hash>`, one directory per `lean/` sources and toolchain
  (`LKV_LEAN_BUILD` overrides it), and `lkv.py` runs it when needed. Lean runs with
  `LKV_LEAN_THREADS` threads (`scripts/run_lean_check.sh`: default min(8, CPUs); `lkv.py`
  sets max(2, CPUs // `--jobs`)): the evaluator computes cluster ledgers, P0-1's and P0-3's
  per-CTA checks and the P1 pair searches in parallel tasks on them, and evaluates the CTAs
  in runs of consecutive CTAs, each in a thread of its own (at most 16 threads).
- **The frontends run the kernel's real host code**, so they need its Python stack:
  a Triton with TLX and torch (TLX/Triton frontend, `frontend/ttgir/`), or
  nvidia-cutlass-dsl 4.4.2 or 4.6.1 exactly (the releases the CuTe op table was
  checked against; a CuTe case names its release in `dsl`, default 4.4.2) and torch
  (CuTe frontend, `frontend/cute/`), plus whatever the kernel package imports. At
  this revision `lkv.py run` builds and runs the frontends with Buck2 inside the
  monorepo that holds the skill; `lkv.py check` (Layer 2 on KIR files) runs anywhere.

## Run a case: scripts/lkv.py

```bash
# 1. SRC: a directory holding the kernel sources at the revision to check, from which the
#    case's `module` (TLX/Triton) or `source.package` (CuTe) imports.
# 2. Run: dump -> to_kir -> kir.py -> emit_lean -> Lean -> report.
python3 -I $S/scripts/lkv.py run CASE.json --src SRC
# 3. Read /tmp/lkv_runs/<case dir>/<case name>/report.md (or --out DIR).
python3 -I $S/scripts/lkv.py check K.kir.json... --out DIR   # Layer 2 alone on KIR files (distinct names)
```

- The frontend is CuTe if the case has a `builder`, the raw-PTX frontend if it says
  `"frontend": "rawptx"` (host code that embeds PTX and launches it through the CUDA
  driver, `frontend/rawptx/`, [frontend_rawptx.md](references/frontend_rawptx.md)), else
  TLX/Triton (`frontend/ttgir/`, report.json `frontend` "ttgir"). `run` options: `--inputs a,b`, `--target sm_103`
  (TLX/Triton and CuTe), `--jobs N` (Lean files at a time and each frontend's to_kir
  processes, one per P0, P0-6 or P1 KIR; default min(8, CPUs); each Lean file gets
  `LKV_LEAN_THREADS` threads, default max(2, CPUs // N)), `--lean-files auto|input|kir` (one
  Lean file per case input of a KIR of at least 64 KiB and one per smaller KIR, the default;
  per input; per KIR),
  `--timeout S` (per Lean file, default 3600: a timeout is an ERROR of that file's inputs
  only, the others keep their verdicts; the certificate commands of a KIR with
  representative claims run in a file of their own, whose timeout only leaves its inputs not
  certified), `--src DIR` (default: the case's
  `src_root` / `source.src`), `--frontend ptx|legacy` (the Layer-1 translation: `ptx`
  translates the kernel's PTX with one core shared by both frontends, `frontend_ptx.md`;
  `legacy` its TTGIR / CuTe DSL MLIR; default `$LKV_FRONTEND` when set, else `ptx`;
  report.json `translation` says which ran).
- **Check a fix:** put base and fix in two source directories, run the same cases
  with each `--src`, and compare FAIL locations. Done when every confirmed
  root's FAIL is gone and no new FAIL appears; inputs the fixed host now rejects
  are listed apart and the others still run. A fix that moves writes between a
  TMA descriptor and a pointer over the same output needs `intended_writes` per
  revision: KIR v1 cannot alias the two tensors.
- Every verdict, per (variant, input, spec), is one of four: **PASS** (its
  theorem is proved); **FAIL** (a violation certain in the extracted model: a
  certain counterexample, or a certain error of the kernel that stops the
  evaluation: a failed device assert, an mbarrier event after its inval, a barrier index out of range whose address no
  mbarrier array holds, a loop that
  never ends, a negative grid); **ERROR** (LKV, the case or the environment
  failed and a human must fix it: a frontend error, invalid KIR, a DSL version
  mismatch, a Lean error or timeout, an `INCONSISTENT` verdict, an unexpected
  evaluation error such as a `while` over `max_iters` or a case annotation
  error); **UNDECIDED** (not decided where LKV has a known limit, not an error:
  a construct the frontend refuses by design, a role trace stopped at an
  out-of-bounds metadata load (itself a P0-1 FAIL) or at a model assumption that
  does not hold (KIR `assume`) when nothing certain is found for that spec (for an
  assumption, in the clusters where no role trace stopped at one), a
  division by zero, a barrier ledger that does not converge (P0-2, P0-4), a static
  waiter missing a data-ready slot another role waits on (P0-2), an address shift that
  wraps only with a constant LLVM may have shrunk from a negative one or an address trunc
  that loses bits only through a term LLVM zero-extended (P0-1), an mbarrier.inval of a
  slot other roles use (P0-4; if it is initialized more than once, or in a P1 KIR, a model
  limit: no spec decided), another
  CTA's TMA bytes that balance only if a landing completes a later phase than its
  issue order shows (P0-4), a P0-2 or P0-7 PASS on a variant with a spin on shared memory
  (assumed to end; not on a counter word), a counter word whose adds may wrap its test
  (P0-2), a named barrier P0-6 cannot count or pair for certain
  (an `nb_open` not marked certain, or in a repeated region the witness run does not
  decide, a pairing that may depend on timing), P1-1
  pairs only the lockstep contents (U1) or a named barrier used with two counts in
  no fixed per-phase pattern might order and unordered pairs after a wait the ledger
  finds blocked (U2), P1-2's undecided pairs U1-U4 and stores whose source meets
  shared bytes written outside its events, U5, P1-3's undecided pairs U1-U4 and accesses
  that meet shared bytes accessed outside its events, U5). A variant
  without verdicts gives every spec of each of its inputs its outcome (UNDECIDED if
  refused by design, else ERROR).
- Outcome and exit status of a run (the P0 specs, P0-6 and P0-7 included, and the P1
  specs' ERRORs; the FAIL and UNDECIDED of P1-1, P1-2 and P1-3 only with `--p1-strict`;
  `--no-p1` skips them):
  **1 FAIL** = some verdict FAILs, whatever else failed; **2 ERROR** = no FAIL, but
  something failed (also a pipeline error, no KIR at all, and any error of lkv.py
  itself, so 1 always means a certain violation); **0 UNDECIDED** = no FAIL and no
  ERROR, but a known limit leaves something open; **0 PASS** = every spec is
  proved on every input of every variant. Host-rejected inputs count as none:
  the exported sources raised for the input (a `raise` or `assert`, a failed
  torch check such as `torch._assert_async`) or launched nothing.
- `report.md`: header (case file, frontend, translation, target, rev, src, out),
  the result (outcome, exit status and why), the frontend's environment, PASS /
  FAIL / ERROR / UNDECIDED totals per spec (P0-6 with the P0 specs), verdicts per
  input (`FAIL (k/n)` = k of the n compiled variants that ran it have a certain
  violation, `ERROR (e/n)` = e of them failed, `UNDECIDED (u/n)` = u of them hit
  a known limit), a FAIL section (counterexamples by spec and source line, kernel
  errors), an ERROR section (variants that failed to translate or check,
  unexpected evaluation errors, INCONSISTENT verdicts), an UNDECIDED section
  (variants refused by design, model limits, specs refuted without a certain
  counterexample), notes, host-rejected inputs, the variants table (flags, Lean
  time), the P0-6 variants that rest on the warp-ahead reading and the barrier
  sites the barrier pass could not count, then a section per P1 spec (totals,
  verdicts per input, FAIL, ERROR, UNDECIDED, notes), the P1 variants and the
  variants the P1 specs do not check. Artifacts: `frontend/`, `lean/`, `logs/`.
- `report.json`: the same data, for scripts. CI reads `result.outcome` (or the exit
  status); every key and count: [references/specs.md](references/specs.md),
  "report.json".

## Cases

A case file names the kernel source, its public host entry point, small concrete
inputs and the annotations the specs need; its `description` says what the inputs
trigger. Cases for public kernels go in `cases/`; `tests/e2e/cases/` has a small
probe case per frontend and synthetic P1 cases with racy and fixed inputs
(`store_reuse_staging_tlx`, `store_reuse_rebuild_tlx` and `store_reuse_staging_cute` for
P1-2, `tmem_reuse_tlx` for P1-1, `proxy_fence_tlx` for P1-3). [references/cases.md](references/cases.md) says how to
write a new case (source and public host entry point, inputs, annotations).
**Choose common inputs**, because verdicts cover only the case inputs: the shapes and
conditions the kernel's callers produce (partial last tiles, more work items than SMs
with odd and even tile counts, the callers' head counts and dtypes, the head dims the
host accepts, every host-selected variant the callers reach) and one aligned control
input. **Leave out very unlikely inputs unless the user asks for them**: an empty Q
(e.g. `q_len = 0` in flash attention) or another empty segment, a window of 2^31 - 1 or
a negative one, head counts the callers rule out, misuse that the docs or the public
wrapper rule out, and opt-in modes nobody uses.

## The P0 specs

| P0  | Spec                         | FAIL (violation certain in the extracted model)                                                                                                                                                                                                                                                                                                                                                                                    | NOTE (may be harmless; never a FAIL)                                                                                                 |
| --- | ---------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------ |
| 1   | Global accesses in bounds    | a masked-in access outside its allocation (TMA boxes clipped per dim); a plain write outside its work item's segment; an i32/i64 wrap on an address path, on the lanes an access uses (add/sub/mul/shl, lossy trunc; UNDECIDED for a shift that wraps only with a constant LLVM may have shrunk from a negative one, or a trunc that loses bits only through a term LLVM zero-extended); a metadata load outside its tensor (on every input)                                                                                                                                                                                       | a read or reduction inside the allocation but outside the segment                                                                    |
| 2   | Role trip-count agreement    | a malformed barrier; a wait that needs a completion that never comes, or a wait cycle in the lockstep model (hang); waited phases whose arrivals do not split into one fixed share per arriving role summing to the count (or follow one initialization arrival), unless happens-before puts every arrival in its phase (sequential or phase-ordered contents); a static waiter of a barrier array with no event on a slot that completes and receives TMA bytes and that no role waits on (UNDECIDED where another role waits on it: a missing wait or slots split between roles by design)                                                                 | completions after the last wait (`producer_tail`); a trailing partial phase; a missing waiter on a completing slot without TMA bytes |
| 3   | Output coverage exactly once | an output without `intended_writes`; an intended element that plain stores write 0 times or 2+ times (over all CTAs); a plain store outside the intended region                                                                                                                                                                                                                                                                    | reductions outside the region; `unchecked` opt-outs                                                                                  |
| 4   | mbarrier protocol            | a parity other than 0/1; a stale repeated parity; a first wait that synchronizes with phase 0 on a TMA slot (parity 1 on the fresh barrier, unless a late join moves it); in a waited phase, expect_tx bytes != landing bytes; TMA bytes landing in a phase or on a slot nobody waits on; a load of a role that arrives or expects on the slot not covered by its earlier expect_tx (in its phase, or at all; a role that only loads into a slot another role arms is a lander, attributed by issue order); transaction bytes that cannot be attributed to a phase; on a slot an mbarrier.inval ends (only its role using it), a commit_arrive in a phase its waits do not observe (each lifetime a slot of its own: a bar_init after the inval starts the next) | laps; expect_tx bytes pending in a phase nobody waits for, or on a slot nobody waits on; a barrier index outside its array taken to the slot its address holds                                              |
| 5   | Mask-elision soundness       | an elided input (it sets one of the case's `elision_flags`) violates P0-1 or P0-3 on the variant the host selected; those findings are reported under P0-5 instead                                                                                                                                                                                                                                                                 | the P0-1/P0-3 notes of an elided input                                                                                               |
| 6   | Named barriers convergent    | (decided on the P0-6 KIR, `.nb.json`, made from every variant's PTX whatever the translation; `references/specs.md` "P0-6") a named barrier (`bar.sync`/`bar.arrive`/`bar.red`) reached under a condition its participants may not share: thread-index values that differ (F1), a loop whose exit differs, e.g. a spin loop on a strong load (F2); a count no warps meet, ids or counts that differ between the warps that meet, a sync that waits forever in the pairing (F3); UNDECIDED where uniformity or the pairing is not decided (arrive-based pairings rest on the warp-ahead reading) | none                                                                                                                                 |
| 7   | Global waits reached         | (opt-in, TLX/Triton case `gsync`, PTX translation: kernels whose CTAs synchronize through global memory; `references/specs.md` "P0-7") a take of a tagged word that waits forever (no store of the launch carries its tag, or the stores are never reached), or a take of another CTA's store in a grid over the co-resident capacity; UNDECIDED without a capacity | none |

### P1-1 TMEM reuse ordered (`references/specs.md`, "P1-1")

| P1  | Spec                                                                                                                                                                                                                                                                                                                                                                                                                                                                         | FAIL / undecided                                                                                                                                                                                                                                                                     | NOTE                                                                                                                          |
| --- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ | ----------------------------------------------------------------------------------------------------------------------------- |
| 1   | TMEM reuse ordered: every pair of tcgen05 ld/st/cp/mma accesses of different roles that touch a common TMEM cell (lane x 32-bit column), one writing, is ordered: one completes (ld/st at the role's next `tcgen05.wait::ld/st`, cp/mma at a landed later commit of the same warp) before the other is issued, under sound mbarrier and named-barrier happens-before between roles (trust item 6, with partial credit of a multi-warp role's arrivals; no lockstep contents) | F1 a conflicting cross-role pair unordered even under the most generous lockstep reading, neither access after a wait the ledger finds blocked; F2 an access outside the allocation; F3 an ld/st outside its warp's lane quarter; undecided, with no certain counterexample: U1 a pair ordered only under the ledger's lockstep contents, U2 an unordered pair with an access after a wait the ledger finds blocked (in the lockstep model it never runs; P1-2's U4), F1 pairs while a named barrier id is used with two counts in no fixed per-phase pattern (one in a fixed pattern, e.g. CuTe's epilogue: 128, then 160, orders like one count) or the cluster's ledger does not converge | N1 same-role hazards that are not PTX pipelined pairs; N2 intra-role cross-warp pairs no `bar.sync` orders; N3 a blocked wait (unordered pairs after it: U2) |

Decided on the P1 KIR, reported in its own report section and `report.json`
`variants_p1`. In the PTX translation (the default) both frontends make one P1 KIR per
variant that uses TMEM or has a bulk async store or another async-proxy access of shared
memory, for P1-1, P1-2 and P1-3 (`frontend_ptx.md`,
"P1 pass"): TMEM addresses are absolute (CuTe's, from column 0 of a 512-column
allocation) or relative to the allocation (read back from `tcgen05.alloc`'s
shared-memory slot, as Triton does). A refused P1-1
translation (R1-R3, R5-R7 and R10, `frontend_ptx.md`; R1-R9 in the legacy CuTe translation,
`frontend_cute.md`) is UNDECIDED on every input of its variant (a failed one an ERROR)
and leaves P1-2 and P1-3 to be decided without it; the legacy TTGIR translation has no P1-1 pass
("not checked"). A PASS rests on sound
happens-before between roles (trust item 6): a wait that returned for phase k
needs, of each arriving role, k x count minus the other roles' arrivals that may
precede its return (P1 ledger, `SlotLedger.needsWith`), and those show every warp
of a role issued an arrive only if they take more of its arrivals than all warps
but one give (partial credit). The P1 pass splits a role whose warps issue an
mbarrier wait, arrive or commit only in part (a thread-0 arrive or wait), so each
such event of a role is issued by all its warps.

### P1-2 async store sources reuse ordered (PTX translation; `references/specs.md`, "P1-2")

| P1  | Spec | FAIL / undecided | NOTE |
| --- | ---- | ---------------- | ---- |
| 2   | Async store sources reuse ordered: every write of shared memory overlapping the source of a bulk async store (`cp.async.bulk.tensor` / `cp.reduce.async.bulk.tensor` / `cp{.reduce}.async.bulk` global <- shared::cta, bulk_group), and every write of the tensormap of an in-kernel descriptor it reads (`tensormap.cp_fenceproxy`), is ordered: issued after a `cp.async.bulk.wait_group{.read}` of the store's issuing thread completed its group (`.read` covers the tensormap read: PTX ISA, `wait_group`) and that wait happens before it (mbarrier and exact named-barrier happens-before, the issuer's program order, warp syncs), or happens before the store is issued | F1 a shared-memory write, F2 a tensormap write (also one by another cluster), unordered even in the lockstep reading; undecided: U1 ordered only in the lockstep reading (an mbarrier arrival orders every thread of its role only where every thread issues each of the role's arrives and the phase needs them all), U2 by an issuer program order the KIR does not pin down (for another lane of a fixed-lane issuer's warp with no warp sync between: by a warp-synchronizing instruction the KIR does not keep, e.g. `shfl.sync`; a full-mask `bar.warp.sync` or `elect.sync` of every lane of the role is a KIR `warp_sync`, which orders the lanes of each warp, and in a one-warp role the role's threads), U3 a load's landing issued before the store that its mbarrier's bytes do not show landed before the store is issued (trust item 8), U4 a store or write after a wait the ledger finds blocked; U5 a store whose source meets, on the input, shared bytes written outside the P1-2 events (mbarrier objects, `tcgen05.alloc`'s slot, tensormap staging buffers, CLC responses, writes under a data predicate) that the frontend lists for a source without static bounds (KIR `misses`); also F pairs while a named barrier id is used with two counts in no fixed per-phase pattern or the cluster's ledger does not converge | N1 a store its issuer never waits for; N2 a blocked wait |

Decided on the P1 KIR either frontend writes in the PTX translation (the default) for
a variant with a bulk store, the one P1-1 is decided on (`<spec>.p1.json` TLX/Triton, for a
launch with a preferred cluster also `<spec>@cluster<dims>.p1.json`, all clusters
preferred; `<kernel>__<digest>.p1.json` CuTe; `frontend_ptx.md`, "P1-2 pass"; top-level
`p1` names it), reported in a section of its own after P1-1's (FAIL and UNDECIDED count
only with `--p1-strict`). A refused P1-2 translation is UNDECIDED on every input of its
variant, with its reason (a failed one an ERROR), and leaves P1-1 to be decided without
it; a variant without a bulk store is "not applicable", and the legacy translations do
not check P1-2 ("not checked").

### P1-3 async-proxy shared-memory accesses ordered (PTX translation; `references/specs.md`, "P1-3")

| P1  | Spec | FAIL / undecided | NOTE |
| --- | ---- | ---------------- | ---- |
| 3   | Async-proxy shared-memory accesses ordered: every generic-proxy access of shared memory (`ld.shared`, `ldmatrix`, `st.shared`, `stmatrix`, shared atomics, generic accesses of a shared address; the landings of `cp.async`, `st.async`, `red.async`) and every async-proxy access of overlapping bytes (the landing of a TMA or bulk copy or of a CLC response, the source read of a bulk store), one of them a write, are ordered: the landing complete before the generic access (its mbarrier's bytes, P1-2's landing test), or the generic access before the async one is issued with a bi-directional `fence.proxy.async` (no state space, `.shared::cta` in the accessed CTA, `.shared::cluster`) on a happens-before path between them: on the generic side before its release, or on the issuer after its wait (trust item 11) | F1 the generic access happens before the async one is issued and no proxy fence lies on any happens-before path, even in the lockstep reading; F2 a landing whose load the KIR names and a generic access unordered both ways even there; undecided: U1 ordered only in the lockstep reading, U2 by a lane identity the KIR does not pin down, U3 a landing (or a generic copy that lands later) not shown complete before the other access, or one whose load the KIR does not name unordered with it, U4 after a wait the ledger finds blocked, U5 an access without static bounds that meets on the input shared bytes accessed outside the P1-3 events (mbarrier objects, `tcgen05.alloc`'s slot, accesses under a data predicate) its KIR `misses` lists; also F pairs while a named barrier id is used with two counts in no fixed per-phase pattern or the cluster's ledger does not converge | N1 a blocked wait |

Decided on the same P1 KIR (top-level `p1` names it) for a variant with an async-proxy
access of shared memory (a TMA or bulk copy into it, a bulk store, a CLC response);
reported in a section of its own after P1-2's (FAIL and UNDECIDED count only with
`--p1-strict`). A generic write before a bulk store needs the fence (P1-3); a store's read
before a later write, or a pair unordered both ways, stays P1-2's. A refused P1-3
translation (`P1-3: ...`, `frontend_ptx.md` "P1-3 pass") is UNDECIDED on every input of
its variant and leaves P1-1 and P1-2 to be decided without it; the legacy translations do
not check P1-3. Not covered: the shared-memory operands of `tcgen05.mma`, `tcgen05.cp` and
`wgmma` (async proxy; no footprint without the matrix descriptors). Triton inserts the
cross-task proxy fences itself unless `disable_all_nv_fence_insertion` is set (it cannot
where a copy's destination comes out of an `if`, a loop carrying different allocations, or
another CTA's buffer).

### P2 determinism (opt-in: case `"determinism": true`; `references/specs.md`, "P2")

| P2  | Spec | FAIL | undecided |
| --- | ---- | ---- | --------- |
| 1   | Reductions in a fixed order: the writes to each element (plain stores, reductions with their KIR `red`) are all order-free reductions of one operation (and, or, xor; integer add, min, max), or ordered | an order-sensitive write (floating-point add, cas, inc, dec, exch, a store, an order-free one of another operation) and another write of known class to one element from CTAs of different clusters that no release after the one and acquire before the other (sync tensors) may order | such writes inside one cluster (the kernel's barriers may order them), or that a release and an acquire may order, or a reduction whose operation is unknown |
| 2   | CLC schedule invariant writes: per CLC schedule input `<name>@clc:<s>`, the multiset of (tensor, element, kind) of the writes is its group's first input's (a note for writes at other lines) | both runs complete and differ | either run fails or stops early |
| 3   | No nondeterministic stored values: no executed global store or reduction writes a value derived from an atomic's result, a timer, %smid, %gridid, a performance counter or, with CLC, %ctaid (`frontend/ptx/nondet.py`; PTX translation only, else not checked) | on every path | on some path only |

Decided on the P0 KIR (top-level `determinism`, `kir.md` change 51) and reported with
the P0 specs; part of the outcome and exit status. Only for kernels meant to be
deterministic: a kernel that adds floating-point values atomically on purpose fails
P2-1.

**How a verdict is decided.** Each host flag set compiles to its own KIR
variant, paired with the inputs that select it. For each (variant, input, spec),
lkv proves `KV.Holds .<spec> kernel input` or its negation from one native evaluation
of the input (lean/KV/Command.lean: the trust of `native_decide`), over
an exact `BitVec` evaluation of the KIR: PASS iff the theorem is proved; a
proved negation is a FAIL if Lean lists a certain counterexample for it (or the
evaluation stopped at a certain kernel error), an ERROR if LKV failed to decide
it, else UNDECIDED (a known limit). Roles are not interleaved: P0-2 and P0-4 are
stated over the phase ledger of each cluster (of each CTA without clusters;
`lean/KV/Spec/Ledger.lean`).

## Trust base and reporting

A verdict depends on exactly these items (`design.md`, "Trust base"):

1. **The compiler output** for the analyzed config, produced by the real host code at
   REV under the frontend's host patches (device queries, device placement,
   compile/launch interception, the case's `env`, a CUtensorMap the host encodes itself
   (its arguments checked against cuda.h, recorded) and its copy to the device by an exact
   copy kernel, tabled in the frontend docs; TLX/Triton compiles each launch at the launch,
   under the knobs, compiler switches and compile-stage hook in effect there, and refuses
   a variant compiled under a setting whose effect it does not reproduce,
   frontend_ttgir.md "Compiler settings at the launch"; a jit function the host makes from
   generated text is compiled from the text the dump records, checked, "Generated
   sources"; occupancy queries are answered for the modeled GPU of `num_sms` SMs,
   "Occupancy queries"): the
   kernel's PTX in the PTX translation (the default), else (`--frontend legacy`) its IR:
   TTGIR for `GPUTarget("cuda", 100|103)` or the CuTe `cute-to-nvvm` prefix stage at
   `sm_100a` or `sm_103a`; CuTe with the case's nvidia-cutlass-dsl (4.4.2 or 4.6.1). Nothing below it
   is checked.
2. **The op tables**: `ir_ops_ptx.md` in the PTX translation (its TMA and bulk-copy
   issuing rules are measured on hardware per compiler version), else `ir_ops.md` /
   `ir_ops_cute.md`: one meaning per op, the same for every kernel. Unknown ops are
   hard errors, and so are data values that reach an address, a mask or a barrier
   operand (slice soundness). A delay loop (integer computation in which every register
   derives from a timer it reads, `while clock64() - t0 < d: pass`) is translated as
   nothing: assumed, not checked, to end. So is a spin on shared memory (a loop that waits
   for another thread's write of a shared-memory word, `while ld.acquire(counter) <= done:
   pass`): assumed to end, so P0-2 and P0-7 do not pass on its variant (UNDECIDED), unless
   its word is a counter word (zeroed once, then only added to) and its test a counter
   wait's: then P0-2 decides that it ends (kir.md change 35). Issue
   counts follow what ptxas emits: a CuTe TMA store
   executed by a whole warp is one write per distinct (coordinates, shared-memory
   source) among its lanes (ptxas issues it in a waterfall loop; DSL 4.4.2 compiles
   with its embedded ptxas 12.9.83); a TMA load or reduce is one per executing lane,
   which is one per warp because the DSL emits it behind `elect.sync`. A TMA load
   through an in-kernel descriptor (PTX translation) reads the descriptor its role's
   `tensormap.cp_fenceproxy` wrote: assumed, not checked, that no other role rewrites
   that slot and that its role does not while a load through it is in flight (P1-2
   checks that for stores). A TMA load through a pointer parameter holding a
   host-encoded tensormap reads the encoding the host recorded (frontend_ttgir.md patch
   15): checked that no global write of the kernel may reach its bytes and no launch the
   CPU run skipped wrote them; assumed, not checked, that the host neither changes nor
   frees the source of its copy to the device before the GPU runs it (patch 16).
3. **`native_decide` (T1)**: the Lean compiler and runtime (its tasks run independent
   parts of the evaluation in parallel) and the native `libKV.so` (`#lkv_check`
   adds, per input, the axiom that the compiled evaluation's decisions are what it
   computed, as `native_decide` adds `e = true`). The kernel and inputs are what the
   total decoder `lean/KV/Load.lean` makes of the KIR's data files.
4. **The ledger algorithm** for P0-2 and P0-4, argued sound in Ledger.lean but
   not proved: a PASS there means "the ledger found no violation".
5. **P1-1 only:** the P1 op-table rows (TMEM footprints, the scale-factor
   footprints of the CuTe DSL's TMEM SF layouts, cp/mma issued by one elected lane,
   checked in the DSL's PTX, and their commit by the same lane, which the kernel's
   `elect_one` or a whole-warp commit gives: not checked) and the PTX completion rules
   it encodes; for addresses relative to the allocation, that the load of
   `tcgen05.alloc`'s slot (in its basic block, after an unguarded barrier sync without
   a thread count or with a constant one of at least the role's threads before it is
   split by warps, with no shared-memory write and no write of the alloc's address
   register between; or in another block or role after the first sync of a named
   barrier that exactly its count of threads run, each role's first one of it a sync,
   the allocating warp's first one after its allocation too: checked) reads the allocation's address, i.e. that no
   other role writes the slot and that the sync orders the allocation's write of it
   before the load as it orders a store (not checked).
6. **P1-1 (and P1-2, item 8):** the P1 ledger (the ledger of item 4 with per-wait needs from
   the arrivals that may precede a wait's return, argued sound in Ledger.lean,
   not proved), named-barrier semantics, and the reading of a role of several
   warps on which every PASS rests. The P1 pass makes every warp of a role issue
   each of its mbarrier waits, arrives and commits (a role whose warps issue one
   only in part, e.g. a thread-0 arrive or wait, is split by issuing warps; one
   under a runtime lane condition is refused, R7; any lane issues for its warp),
   but its warps need not be at one point. Partial credit: a phase that needs m
   arrivals of such a role shows that some warp issued the arrive holding the
   m-th one (so the role's waits before it returned), and that every warp issued
   it only if m takes more of its arrivals than all warps but one give (each
   warp gives at least one mbarrier arrival, 32 threads of a named-barrier
   arrival); otherwise every warp issued only the role's previous arrive, and an
   ld/st completes only once every warp passed its wait. What stays assumed: no
   warp of a role runs so far ahead that its own arrivals on a slot stand in for
   another warp's earlier ones (a phase completes on a count). Intra-role
   cross-warp pairs are notes. The ledger's lockstep contents never decide a
   PASS: they only separate F1 from undecided. tcgen05 fences and TMEM
   allocation lifetime are not checked (the kernels checked so far have no tcgen05
   fences). `TmemReuse.Holds`, `StoreReuse.Holds` and `ProxyFence.Holds` are stated over
   the pair searches (the window search, the cursor search, the bucketed search); that
   they miss no pair is argued
   in their docstrings and tested against all-pairs references (the self-checks of
   `tests/lean/run_all.sh`), not proved.
7. **P0-6 only:** the barrier pass's uniformity rules (`specs.md` "P0-6": exact
   thread-index instances; weak shared-memory loads at a uniform address written
   before a synchronization every reader passed; the value a spin loop accepted, as
   loaded, published once by its producer; weak loads of tensors the kernel never
   writes, told apart by name: no other tensor argument shares a written one's
   storage), its node
   splitting (copies of PTX blocks), the recorded contents of metadata tensors, and
   for arrive-based protocols the warp-ahead reading (no role runs a whole instance
   of a named barrier ahead of the others; the report counts the arrivals it holds or
   may hold), and the PTX ISA's rule that threads that exit release a barrier without a
   thread count (`bar.sync a`). A P0-6 FAIL that the witness run decides (an `nb_open`
   in a region on a value that comes through global memory; `specs.md` "P0-6", witness
   run; report.json marks the verdict `witness` and its note names what it rests on) also
   rests on: the published-value reading of the words it takes (a spin accepts the one
   store its test accepts, and no order the P0-6 KIR does not carry, such as an mbarrier
   wait between the take and that store, keeps the store from it: the run's schedule
   orders takes, claims and named barriers only); the start value 0 of the sync words
   (checked against the recorded contents where no earlier launch writes the tensor,
   assumed where one does, e.g. a kernel that zeroes it); P0-7's representative claim
   schedule where it claims (checked to be an outcome of the fetch-adds that agrees with
   the run's order; second claims and cross-cluster takes only with a co-resident capacity
   of every CTA, as P0-7 derives it); and, where the witness pass does not see some writes
   of a tensor the run takes (`nbar.unseen`), on those writes supplying no value a take
   accepts.
8. **P1-2 only:** the P1 ledger and the role splitting of item 6; the PTX ISA
   reading that `cp.async.bulk.wait_group.read` also covers the store's tensormap
   read; `elect.sync` electing the same lane for the same membermask (a store and a
   write of one elected lane are one thread's); the `.sync` qualifier read as an order
   of the lanes of a warp (no lane leaves a full-mask `bar.warp.sync` or `elect.sync`
   before every lane of its warp executed it; only `bar.warp.sync` is documented to
   order their memory accesses too); the frontend's write set (every PTX
   instruction that writes shared memory is a `smem_write`, refused, or disjoint from
   every store source, provably from one with static bounds and on each input from
   one without, U5 where they meet; and every global write of a buffer that holds a
   store's tensormap a `tmap_write` or refused, `frontend_ptx.md` "P1-2 pass"); and the
   participants of a named barrier being its roles' threads, all of the CTA's for a
   barrier whose count is the CTA's (idle warps included); a role's KIR
   `threads_per_issue` of 32 x its warps meaning that every thread of it issues each of
   its arrives (the P1 pass: for CuTe the gcd of the threads that issue them, for
   TLX/Triton 1), on which the order given by an arrival every thread of its role
   issues rests. A bulk store several lanes
   of a warp execute (a CuTe TMA store, which ptxas issues in a waterfall loop) is one
   store per lane, each lane's commit and wait groups its own (a sound over-reading of
   the waterfall's fewer stores). A load's landing issued
   before the store is ordered only through its mbarrier's bytes (a phase completes
   only with its expected bytes landed, an `expect_tx` applies to the phase current at
   its issue: `StoreReuse.landed`), else undecided (U3).
9. **Handoffs only** (kir.md changes 17, 22): the parts of one role (a role split by warps)
   arriving in lockstep, as P0 takes the threads of one role; the frontend's write set
   for a channel (every other shared write that may touch its bytes is refused, or
   assumed to miss them where its offsets have no static bounds: a KIR `assume`); for a
   ring, the static bounds of the putter's offsets from the basic induction variables
   (one `add r, r, c` per loop, each back edge checked to add c, values bounded by the
   trip budget).
10. **P0-7 only** (kir.md change 18): the optimistic progress of `specs.md` "P0-7"; a
    tagged word's store of a tag being the one store every take of that tag reads (not
    overwritten before them); relay slots written once per slot and CTA and delivered to
    their reads by the ring's handshake; the representative claim schedule (the claiming
    CTAs claim in turn; checked to be an outcome of the fetch-adds and, conservatively, to
    agree with the order tagged words, clusters and protocol teams impose between CTAs; a
    PASS on it is reported UNDECIDED, a FAIL is witnessed by it); the occupancy model behind
    `capacity`; and for protocol regions the single-transaction warp accesses of proto.py's
    automata.
11. **P1-3 only** (kir.md change 24): item 8's happens-before and landing test (the
    positions that surely follow a wait's return computed from below,
    `ProxyFence.returnCutsLeast`) and a pair search tested against an all-pairs reference;
    the PTX ISA's proxy rules as `specs.md` "P1-3" reads them (TMA and bulk copies and the
    CLC response are async-proxy accesses, `cp.async`/`st.async`/`red.async` generic ones; a
    bi-directional `fence.proxy.async` on a happens-before path orders a generic access
    before an async-proxy one, `.shared::cta` only in its CTA; a completion observed
    through an mbarrier needs no fence); the frontend's access sets (every generic read or
    write of shared memory that may meet an async-proxy access is an event or refused, every
    bi-directional proxy fence an event, the uni-directional ones refused, the bytes accessed
    outside the events disjoint from every async-proxy access with static bounds and listed
    in the `misses` of those without, `frontend_ptx.md` "P1-3 pass"); and an arrive's KIR
    `every` (every thread of the role
    issues it, or one lane per warp right after a role-wide warp sync) meaning that every
    thread passed what precedes it. Not covered: `tcgen05.mma`/`tcgen05.cp`/`wgmma`
    shared-memory operands.
12. **P2 only:** the order classes of the `red` operations, the nondet pass's sources and
    flow rules (registers and resolved shared-memory cells), the three CLC schedules
    (P2-2), and that CTAs of different clusters share no ordering but through the tagged
    words' releases and acquires (P2-1).

The case file decides what is checked: its inputs, and annotations that name
segments, work items, intended regions and elision flags. Review them like code.

When you report:

- Write "P0-n holds for case C, inputs I, at REV, target T". Never write "the
  kernel is verified": verdicts cover only the case inputs.
- A FAIL is a certain violation in the extracted model on an input the real host
  accepted. Before calling it a bug, confirm the root in the source (line,
  input, host acceptance) and check whether the config runs in production. The
  model's symptom can differ from the GPU's (an evaluation error where the GPU
  hangs).
- Notes are hazards, not bugs; an UNDECIDED verdict is neither a pass nor a bug:
  say what is not decided and why (the report's UNDECIDED section); an ERROR is
  a failure of LKV, the case or the environment: fix it (the report's ERROR
  section) before reading the run as a pass;
  P0-2/P0-4 PASS is not deadlock or race freedom. A P1-1 FAIL is an unordered
  pair in the model: confirm the missing edge in the source; a P1-1 UNDECIDED
  input names pairs only the lockstep contents order (check whether a role's
  arrivals can run ahead, e.g. credits arriving without a wait) or unordered
  pairs after a wait that never returns in the lockstep model (U2: see the hang
  P0-2 reports); a P1-1 PASS covers TMEM ordering only, on the case inputs, and
  assumes no warp of a role runs so far ahead that its arrivals stand in for
  another warp's (trust item 6). A P0-6 FAIL names the barrier and the condition,
  loop or count its warps do not share: confirm it in the source; a P0-6 PASS of
  a variant report.md lists under "P0-6 under the warp-ahead reading" assumes no
  role runs a whole instance of a named barrier ahead of the others (trust item
  7). A P1-2 FAIL is a write of
  a bulk store's source (F1) or tensormap (F2) that no
  `cp.async.bulk.wait_group{.read}` of the store's thread orders in the model:
  confirm the missing wait or barrier in the source; a P1-2 PASS covers
  store-source reuse only (trust item 8). A P1-3 FAIL is a generic access and a TMA,
  bulk or CLC access of the same shared bytes with no `fence.proxy.async` between them
  in the model: confirm the missing fence (and whether the compiler would insert one) in
  the PTX and the source; a P1-3 PASS covers the proxy order of the case's accesses
  only, not MMA operands (trust item 11). A P2 PASS covers the order of writes and
  the sources of stored values on the case inputs, not bitwise reproducibility (races
  on data the kernel reads are not checked; trust item 12). Without a GPU run, say "not
  reproduced on hardware".

## Limits

Clusters (CuTe, and TLX/Triton in the PTX translation, also with cluster launch control):
remote mbarrier arrives, multicast commits, cta_group::2 and multicast TMA loads, DSMEM
bulk copies, `st.async`/`red.async` into another CTA and the cluster barrier are
checked with one barrier ledger per cluster, and P1-1..P1-3 run per cluster (CuTe: a
cta_group::2 MMA or copy accesses the TMEM of both CTAs of its pair); which CTA's data a
copy carries is not checked. A TLX/Triton launch with a preferred cluster is checked in
both geometries (all regular, all preferred: P0, P0-6 and P1 KIRs each; the legacy
TTGIR translation refuses its P0 KIR, checking one geometry); not covered: P0-3 of a
launch that mixes them and P1-2's tensormap check across clusters of the two
geometries. Refused: the all-preferred P0 and P1 KIRs of a kernel with CLC, the
all-preferred KIRs of launches that disagree on their preferred cluster or whose preferred
cluster breaks a rule CUDA states for it
(no regular cluster, a preferred x or y that is no multiple of the regular one or another
z, dims that do not divide the grid), a CuTe launch with a preferred cluster and a TLX
launch whose function's required cluster differs from its cluster (both with their P0-6
KIRs). A
warp-specialize capture (a value passed to the partitions through shared memory) is
forwarded (also to the P0-6 KIR) only where every thread of the default stores it and no
shared write may overwrite it before the partitions read it
(a strength-reduced offset: assumed per input by a KIR `assume`, which leaves the input
undecided where it does not hold). A TMA load through an in-kernel descriptor assumes
that no other role rewrites the descriptor's slot and that its role does not while the
load is in flight (trust item 2). The PTX translation refuses some kernels and
constructs the legacy translations handle (`frontend_ptx.md`, "Refusals", "Limitations");
`--frontend legacy` runs the TTGIR or CuTe DSL MLIR translation instead.
Refused in every translation: im2col TMA and CLC with a multi-dimensional grid whose
clusters do not span its y and z extents; CLC in the legacy CuTe translation;
in the legacy TTGIR translation: 2-CTA kernels (remote barriers, DSMEM, multi-CTA
layouts), launches with a preferred cluster, loop-carried pointers, side-effecting
inline asm and a per-CTA tile count the partitions capture from an `scf.if`; in the
legacy CuTe translation: a loop-carried value changing structure (e.g. a pointer into
another tensor; the PTX translation: a loop-carried or merged address that changes its
base) and a value that reaches an event through register memory.
Not covered: completion/wait
work-item correspondence, P1 bug classes other than P1-1..P1-3 (P1-1..P1-3 in
the legacy TTGIR translation, P1-2 and P1-3 in the legacy CuTe one, the source of a DSMEM
copy into another CTA, the async proxy of MMA operands (P1-3),
TMEM lifetime, tcgen05 fences, a warp of one role running ahead so that its
arrivals stand in for another's), inputs and variants no case selects. CuTe
supports sm_100 with DSL 4.4.2 and 4.6.1. Details and the spec-model limits:
[references/specs.md](references/specs.md), "Limits".

## References

The references detail the pipeline above, one piece each
([references/design.md](references/design.md) is the architecture they detail; the
table says when to read each):

- case file: [cases.md](references/cases.md) (how to write one; examples in
  `tests/e2e/cases/`), with
  its fields per frontend in [frontend_ttgir.md](references/frontend_ttgir.md) "Case
  file", [frontend_cute.md](references/frontend_cute.md) "Case files" and
  [frontend_rawptx.md](references/frontend_rawptx.md) "Writing a case";
- Layer 1, PTX (or IR) to KIR: the shared PTX translation (the default of both
  frontends) [frontend_ptx.md](references/frontend_ptx.md) and its op table
  [ir_ops_ptx.md](references/ir_ops_ptx.md); the host adapters (the dump, host patches)
  and the legacy IR translations and their refusals in
  [frontend_ttgir.md](references/frontend_ttgir.md) and
  [frontend_cute.md](references/frontend_cute.md), with the legacy op tables
  [ir_ops.md](references/ir_ops.md) (TTGIR) and [ir_ops_cute.md](references/ir_ops_cute.md)
  (CuTe): which IR op becomes which KIR event or value;
- KIR: [kir.md](references/kir.md), the JSON contract between the layers;
- Layer 2 and the report: [specs.md](references/specs.md) (each spec's Prop, notes,
  outcomes, evaluation errors, Lean's report lines, report.json, limits);
- why these specs: [bug_taxonomy.md](references/bug_taxonomy.md) (evidence, priorities,
  P1/P2, test-side complements).

| File                                                                                      | Read when                                                                                                                     |
| ----------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------- |
| [references/design.md](references/design.md)                                              | changing either layer, or explaining the architecture and trust base                                                          |
| [references/specs.md](references/specs.md)                                                | interpreting a FAIL, a note or an undecided spec, reading report.json, or before reporting: exact Props, shared notions, evaluation errors, report.json keys, limits |
| [references/kir.md](references/kir.md)                                                    | changing a frontend, writing a `tests/lean` fixture, or debugging `invalid_kir`                                               |
| [references/frontend_ttgir.md](references/frontend_ttgir.md)                              | writing a TLX/Triton case, or its dump fails or the legacy TTGIR translation refuses (case format, environment pinning, host patches, CLC)                |
| [references/frontend_cute.md](references/frontend_cute.md)                                | writing a CuTe case or builder, or its dump fails or the legacy CuTe DSL MLIR translation refuses (work anchors, analyzed stage, DSL pin)                          |
| [references/frontend_rawptx.md](references/frontend_rawptx.md)                            | writing a case for host code that embeds PTX (ptxas at load, the CUDA driver), or its dump fails (the driver and ptxas models, parameter names, limits) |
| [references/ir_ops.md](references/ir_ops.md), [ir_ops_cute.md](references/ir_ops_cute.md) | in the legacy translations: an op is unknown or refused, or you need the events an op produces and which threads issue them                               |
| [references/frontend_ptx.md](references/frontend_ptx.md)                                  | a run in the PTX translation (the default): how the PTX becomes roles and events, work anchors, how to read a refusal                     |
| [references/ir_ops_ptx.md](references/ir_ops_ptx.md)                                      | in the PTX translation: an instruction is unknown or refused, its events and issuing threads (TMA, sub-byte)                  |
| [references/cases.md](references/cases.md)                                                | choosing a case for a kernel, or writing a new case (fields, annotations, which inputs to choose)                             |
| [references/bug_taxonomy.md](references/bug_taxonomy.md)                                  | someone asks what is covered and why, or which spec to add next (evidence, P1/P2, test-side complements)                      |

## Tests

```bash
$S/tests/lean/run_all.sh                    # Layer 2: positive/negative controls per spec (tests/lean/p0_2: P0-2, p1: P1-1, p1_2: P1-2, p1_3: P1-3, nb: P0-6, gsync: P0-7), the evaluator's self-checks (also of the P1 pair searches)
python3 -I $S/tests/e2e/test_e2e.py         # lkv.py end to end, ~2 min (frontends + Lean, no GPU)
python3 -I $S/tests/cute/test_core.py       # legacy CuTe DSL MLIR translation and to_kir checks, pure Python
python3 -I $S/tests/ptx/test_translate.py   # PTX translation, pure Python (and the other tests/ptx/test_*.py but test_gpu_*)
# Frontend tests: tests/ttgir/test_translate.py, test_ttgir.py, test_ptx_capture.py (Triton)
# and tests/cute/test_frontend.py (CuTe DSL, run once per supported DSL release),
# test_ptx_capture.py; tests/ttgir/test_gpu_parity.py and
# tests/cute/test_gpu_parity.py: CPU-dumped TTGIR / CuTe MLIR == real launch (need a Blackwell GPU)
```
