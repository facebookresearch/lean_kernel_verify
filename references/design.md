# Design: kernel IR -> Lean program -> P0 specs (+ P1-1, P1-2, P1-3)

Two layers, no hand-written per-kernel model anywhere. This document is the
architecture; the other references detail its pieces, and SKILL.md "References" maps
each piece to its document.

```
kernel source (TLX/Triton or CuTe DSL) + case file (config, small concrete inputs)
   |  frontend/*/dump.py     host code + compile on CPU with the real compiler (no GPU)
   v
compiler output: the PTX (by default; frontend/ptx/, frontend_ptx.md) or the IR
(--frontend legacy: TTGIR for TLX/Triton, CuTe DSL MLIR for CuTe)
   |  frontend/*/to_kir.py   Layer 1: op table + program slicing -> KIR (JSON)
   v
KIR program (roles, structured control flow, integer expressions, events)
   |  frontend/emit_lean.py  KIR -> Lean file + data files (frontend/emit_data.py)
   v
Lean: KV.Kernel value + KV.Input values, decoded from the data files (lean/KV/Load.lean)
   |  lean/KV                Layer 2: evaluator -> per-role event traces -> P0 and P1 specs
   v
verdict per spec (theorem or counterexample with IR loc -> source file:line)
```

`scripts/lkv.py run <case.json>` drives every step for one case (the frontend,
`frontend/kir.py`, `emit_lean`, `scripts/run_lean_check.sh`) and
writes `report.md` / `report.json`: the run's outcome and exit status (FAIL, 1,
if some verdict FAILs; else ERROR, 2, if something failed; else UNDECIDED, 0, if
a known limit leaves something open; else PASS, 0); the environment the frontend
ran with; per compiled variant, input and spec the verdict (PASS when its
theorem is proved; FAIL when it is refuted with a certain counterexample or the
evaluation stopped at a certain kernel error; ERROR when LKV, the case or the
environment failed: a frontend error, invalid KIR, a Lean error, an
INCONSISTENT verdict, an unexpected evaluation error; UNDECIDED at a known
limit: a construct the frontend refuses by design, a model limit such as a
division by zero, an out-of-bounds metadata load or a model assumption (KIR
`assume`) that does not hold with nothing certain (for an assumption, outside its
cluster), a barrier ledger that does not converge, another CTA's TMA bytes whose phases
only lower bounds give, a named barrier P0-6 cannot count or pair for certain, a
P1 pair only the lockstep reading orders (P1-2: also its other undecided pairs and its
stores whose source meets shared bytes written outside its events; P1-3: also its other
undecided pairs));
then the FAIL, ERROR and UNDECIDED findings and the notes, grouped by spec and
source line, the P0-6 sections (variants that rest on the warp-ahead reading, barrier
sites not counted) and a section per P1 spec. `lkv.py export` exports sources at a
revision and records it in the tree, so `run --src` reports the analyzed
revision; `lkv.py check` runs Layer 2 on existing KIR. End-to-end tests:
`tests/e2e/test_e2e.py`.

## Layer 1: the Lean AST compiler

### Frontends

- **TLX / Triton**:
  `triton.compile(ASTSource(fn, signature, constexprs), target=GPUTarget("cuda", 100, 32))`
  (103 with `--target sm_103`) runs on a CPU-only machine; the dump keeps each
  specialization's `asm["ttgir"]` (after warp specialization) and `asm["ptx"]`. The
  PTX translation (the default, `frontend_ptx.md`) takes the roles from the PTX's
  warp-specialize dispatch (`default`, `partition<k>`) and the barriers from its
  mbarrier instructions; the TTGIR translation (`--frontend legacy`) takes the
  `default` and `partitionN` regions of `ttg.warp_specialize` and the
  `ttng.*_barrier` ops. Every op carries a `loc` that resolves to a Python source
  line.
- **CuTe DSL**: the kernel package's real host code (the case's entry point) runs on
  a CPU-only machine on real CPU tensors that the case's builder makes. Only
  device-dependent calls are patched (`frontend/cute/host_patches.py` lists them:
  device queries, device typing, pinned memory, the compile and the CUDA runtime
  under the launches): the host sees one SM100 device with the case's SM count, the
  DLPack capsules `cute.runtime.from_dlpack` makes report a CUDA device (so the DSL
  types the tensors as global memory, as for CUDA tensors), `cute.compile` records
  the initial MLIR (arch sm_100a) and its pass pipeline, then lets the DSL compile
  it to PTX and a cubin, and calling the compiled kernel records the launch
  arguments and runs the DSL's JIT host code, whose kernel launches are recorded
  (LaunchRecords) instead of launched. The PTX translation (the default) reads that
  PTX; the legacy one (`--frontend legacy`) analyzes the prefix of the DSL's own
  `cute-to-nvvm` pipeline in which every Python construct (`const_expr`, helper
  inlining, pipeline classes) is resolved, layouts are folded into index arithmetic
  and copy atoms are expanded, while `scf` loops are still structured. Roles are
  warp ranges, split where a warp-uniform branch separates warps
  (`references/frontend_ptx.md`, `references/frontend_cute.md`).

Kernel sources are loaded from a path given in the case file, so any revision
can be analyzed: export it at the revision first. The frontend never
imports the kernel from the build graph.

### KIR (contract between layers)

JSON, specified in `kir.md` (the contract `frontend/kir.py` checks) and emitted
one to one as the constructors of `lean/KV/IR.lean`. In short:

- Top level: `kir_version`, `kernel`, `source`, `ir`, optional `target`,
  `compiler` and `cluster` (the thread-block cluster dims), `grid`, `params` (scalar
  kernel arguments), `tensors` (global tensors and TMA descriptors, with segments,
  role and metadata flag), `barriers`, `roles`, and `case` (the concrete inputs and
  the `elision_flags`); a P1 KIR adds `tmem` where it decides P1-1 and `p1` and
  `cta_threads` where it decides P1-2 or P1-3, a P0-6 KIR `nbar`, a P0 KIR whose claims take
  the representative schedule `representative` (change 18).
- `Role = {name, warps, threads_per_issue, body}` (optional `group`: the role a part
  belongs to, change 17); statements are `let`, `for`, `while` (with a `max_iters`
  budget), `if`, `assert`, `assume` (a model assumption: false on an input, the role
  stops there and the input is undecided) and `event`.
- Expressions are integer and boolean ops of explicit width (1, 32 or 64 bits)
  with exact `BitVec` semantics, program ids, grid sizes and `load` of integer
  metadata (seqlens, tile tables); tensor-valued index expressions (`TExpr`) are
  evaluated per coordinate.
- Events: `bar_init`, `arrive`, `commit_arrive` (the asynchronous completion of
  the role's prior MMAs), `expect_tx`, `wait`, `tma_load`, `complete_tx` (transaction
  bytes completing on another CTA's slot), `tma_store` / `tma_reduce`, `gload` /
  `gstore` / `gatomic`, `work` (the work item a role is processing), `handoff_put` /
  `handoff_get` (a value handed off through shared memory, change 17) and, with sync
  tensors, `gsig`, `gwait`, `gclaim`, `rput`, `rget` and `named_bar` (change 18).
- Every statement and event keeps the IR `loc` for reporting.
- A P1 KIR (`.p1.json`) comes from a second translation pass, so P0 KIRs do not
  change; in the PTX translation either frontend's decides P1-1, P1-2 and P1-3 together.
  For P1-1 it adds the TMEM events `tmem` (ld/st/cp/mma with exact lane x column
  rectangles), `tmem_wait` and `named_bar`, and the top-level `tmem` allocation
  (`kir.md` change 10); for P1-2 `bulk_store`, `bulk_commit`, `bulk_wait`,
  `smem_write`, `tmap_write` and `named_bar`, and the top-level `p1` and
  `cta_threads` (change 15), and `warp_sync` (change 20); for P1-3 those writes,
  landings (an async-proxy landing with `proxy`), stores and warp syncs, `smem_read`,
  `proxy_fence` and an arrive's `every` (change 24). The legacy CuTe translation's decides
  P1-1 only.
- A P0-6 KIR (`.nb.json`, from every variant's PTX whatever the translation) has the
  events `named_bar`, `nb_open` and `nb_rep` and the top-level `nbar` (change 14).
- Determinism (`kir.md` change 51): for a case with `determinism` (the P0 KIR's top-level
  `determinism`), write events carry `red` (a reduction's operation and type) and, in the
  PTX translation, `nondet` (the stored value derives from a nondeterministic source:
  `frontend/ptx/nondet.py`), and Layer 2 also decides the P2 specs; other KIRs are as
  before.
- Host-selected flags (constexprs such as FULL_TILES) are resolved at compile
  time: each flag set is its own KIR, paired with the inputs that select it. The
  case names the flags that select a mask-elided fast path
  (`case.elision_flags`); P0-5 checks those inputs.

### Program slicing rule

Only ops that define control flow, addresses, masks, barrier operands or events
are kept; floating-point data ops, MMA math and layout conversions are dropped.
Before dropping an op the frontend checks that none of its results reaches a
kept op. If one does, extraction fails with the op and its `loc`. It never
guesses. Integer values loaded from memory become `Load` on concrete input
tensors supplied by the case file.

Unknown ops anywhere in the kernel (they could hide events) and unsupported
constructs (e.g. lane-divergent barrier ops, indirect calls) are hard errors: the
variant gets no KIR, never a guess (a construct refused by design is a gap, its specs
UNDECIDED; an instruction without a row of the PTX op table is an error, ERROR).

## Layer 2: Lean evaluator and P0 specs

`lean/KV` (core Lean + Std only, no Mathlib):

- `IR.lean`: KIR AST.
- `Eval.lean`: evaluates each role of each CTA on concrete inputs and produces
  an event trace (a global access keeps its lanes' offsets as arithmetic runs, `Offs.lean`:
  `Offs.ofArray` cuts them greedily, `Offs.toList` lists them again, proved to give the
  offsets back (`toList_ofArray`), and the specs read them only through it; a repeat of the
  last `landTx`, `arrive`, `expectTx` or `wait` event shares its object, `pushShared_eq`). Integer semantics use `BitVec`; a wrap on an address path (an
  `addr` add/sub/mul/shl that wraps or `addr` trunc that loses bits) is itself
  recorded as an event, and so is a metadata `load` outside its tensor, after
  which that role stops (later events depend on the unknown value; P0-1 fails,
  P0-2..P0-6 and P1-1..P1-3 are undecided and list only their certain
  counterexamples, P0-7 is undecided); a false `assume` stops its role the same way,
  without a P0-1 finding, and leaves P0-1 undecided too, with no counterexample from
  its cluster (its other roles may have used a value the assumption made wrong). A
  scalar `select` evaluates only the operand it chooses, so a masked scalar load
  reads nothing where its mask is false. With thread-block clusters (KIR
  `cluster`) a barrier slot belongs to one CTA, named by its rank in the
  cluster: a remote arrive, a multicast commit or TMA load, a cta_group::2 load
  completing on the pair leader's barrier and a DSMEM copy (`complete_tx`) are
  events on another CTA's slot, and P0-2/P0-4 build one barrier ledger per
  cluster (the roles of all its CTAs; transaction bytes another CTA lands are
  attributed by its issue order, each landing to the first phase it can
  complete, and P0-4 is undecided where only those lower bounds break it).
- `Val/` (not used by a spec yet): a decision procedure for the equality of real-valued
  expressions (sums of monomials with exponential factors, quotients by positive denominators,
  `log`, `max`/`min`, branches on boolean atoms), the checker of a planned spec on the kernel's
  values: `Val/Sound.lean` `checkEq_sound` proves that `equal` means equal values in every
  `ExpField` (an ordered field with `exp` and `log`; the reals are one), and `Val/Norm.lean`
  documents the normal form and what it decides completely.
- `Spec/*.lean`: the seven P0 specs (P0-7, `Global.lean`, only on a P0 KIR with sync
  tensors, kir.md change 18) and the two P1 specs (`TmemReuse.lean`, `StoreReuse.lean`) as
  `Prop`s over traces, each with a `Decidable` instance, plus a counterexample extractor
  and a note extractor for reporting.
- Evaluation cost. The evaluation computes exactly what the definitions say, with
  shortcuts that are proved or checked to give the same values: `BitVec` operations
  without the power `2 ^ w` per operation (`BV.lean`, each proved equal to the core one;
  `binBV_eq`, `wraps_eq`, `cmpBV_eq`, `bvInt_eq`); lane loops of tensor expressions and
  masks without per-lane state (`mapBin`, `cmpLanes`, `bcastData`, `maskedVals`, checked
  against the loops they replace by `tests/lean/fast_paths.lean` and the self-check
  below); a global access's offsets and mask from their affine form and box of lanes
  (`affineOffsets`, `maskBox`: when no lane of a node leaves its width's signed range, so no
  lane wraps; checked against the lane loops by the self-check); the analyses the report and the decisions share (the run's barrier ledgers and
  P1 ledgers, P0-1's, P0-3's and P0-5's decisions, P0-3's intervals,
  P0-6's analysis, P1-1's, P1-2's and P1-3's pair searches, P0-7's analysis) computed once per input
  (`Check.lean` `Shared`; `checkAll_snd` proves the decisions are the specs' decisions); P0-1's
  decision computes a tensor's span and the segment of the work item once per access, not
  per lane (`Bounds.eventOkB_eq`), and P0-3's works on intervals of offsets, not on
  elements (`Coverage.okIv_eq`, lean/KV/Ivs.lean; an output that part stores write, per element),
  its passes over every event per CTA in parallel (`Coverage.allEvents`, `allEvents_eq`);
  independent CTAs (with sync tensors, the CTAs
  of one pass: they read only the previous pass's stores and claimers; the passes run one after
  another), cluster ledgers, P0-1's per-CTA checks, P0-3's per-CTA written intervals, both
  specs' per-CTA lines and the per-CTA (P1-1) or per-cluster (P1-2, P1-3) pair
  searches in parallel Lean tasks (`parMap`, proved equal to `Array.map`;
  `scripts/run_lean_check.sh` gives lean `LKV_LEAN_THREADS` threads, which `lkv.py` sets to
  its CPUs divided by `--jobs`, at least 2). The evaluation runs its CTAs in runs of
  consecutive CTAs (a kernel with asynchronous handoff puts: of consecutive clusters; at most
  16 runs), each in a thread of its own, outside that bound
  (`parMapDedicated`, proved equal to `Array.map`), on its own copy of the host (`Host.copy`,
  proved equal to the host): in lean's worker pool only a few of its tasks ran at once, and
  threads that read one host contend for the reference counts of its objects. The barrier ledger (`Ledger.lean`) computes what
  its rounds state with shortcuts the self-check compares with the plain computation: the
  return cuts of a role's waits in one chain in descending position, each from the greatest
  fixpoint of the next one, repeating only the steps of the slot groups whose cuts changed
  (`returnCutsChain`; the scan of a lander's slot for missing bytes reads tables of what does
  not depend on the cuts, `groupStep`), the arrivals that may precede a wait that repeats a
  parity from least-fixpoint cuts grown position by position (`mayPrecedeCuts`), completions
  looked up per role and slot (`completedInIx`, `UpToIndex`), one closure per run of a role's
  landings with no wait or arrive event between them (the same floor), a lander's equal
  landings in a row as one record (`TxRec.count`, Ledger.lean "Landing runs"), and the slots
  and closures of a round and the roles' chains in parallel tasks.
  `lean/KV/SelfCheck.lean` (`emit_lean.py
  --selfcheck`, `tests/lean/run_all.sh` step 6) compares, on every fixture input, the
  evaluation with the sequential one that uses the reference loops (the same role order,
  handoff records, relay slots, passes and checks), event by event,
  every spec's result in the report (verdict, every line) with the one computed from
  scratch, as before the shared analyses, and the pairs of the P1 specs' searches (P1-1's
  window search `TmemReuse.pairs`, P1-2's cursor search `StoreReuse.pairs`, P1-3's bucketed
  search `ProxyFence.pairs`) with those of the references that try every pair
  (`tmemPairsRef`, `storePairsRef`, `proxyPairsRef`) on every cluster:
  the same pairs in the same order (and P1-1's tally `TmemReuse.pairAgg`, which its decision
  and report read, against the aggregate of `TmemReuse.pairs`' list), and every cluster's
  barrier ledgers, P0's and P1's, landing runs expanded, with those of the ledger with the
  reference helpers and without landing runs
  (`ledger` with `ref`: one `returnCuts` per wait, `arrivalsMayPrecede` per wait from the start,
  `completedIn` and `completedUpTo` scanning the waits, a closure per landing), slot by slot,
  and the candidate phases of every slot left not decided, landing by landing (`p1/s2t_drain_scale`, sized for the window search's
  cost, runs without self-checks: the references are quadratic); `lean/KV/Profile.lean`
  (debug only, `emit_lean.py --profile LOG[:N]`) times the phases of one evaluation, or
  dumps every issue and note of every spec. Lean does not elaborate a KIR: the Lean file
  `frontend/emit_lean.py` writes reads the kernel and each input from a data file
  (`lkv_kernel%`, `lkv_input%`; `frontend/emit_data.py` writes a string table, the Expr and
  TExpr nodes in tables, each distinct node once, then the fields), which the total decoder
  `lean/KV/Load.lean` turns into the values, so loading is linear in the KIR and a recurring
  subterm is decoded once and shared (`emit_lean.py --text` writes the Lean terms instead,
  with an Expr or TExpr whose text is longer than 256 characters once as a definition
  `sx<n>`; `tests/lean/load_roundtrip.py` checks that both give the same values).
  `lkv.py` writes one Lean file per case input of a KIR of at least 64 KiB
  (`<variant>.in<i>.lean`, all reading the KIR's data files; `--lean-files input|kir`: per
  input or per KIR for all), so the inputs of a large KIR are checked in parallel processes,
  each holding one input's evaluation, under `--jobs` processes in all; a smaller KIR keeps one
  file, as a Lean process costs about 0.4 s to start. The certificate commands of a KIR with
  representative claims (`#lkv_schedules`, `#lkv_cursors`; `emit_lean.certificate_kinds`) go
  to one more file, `<variant>.cert.lean`, run beside those: a certificate may evaluate
  hundreds of runs, and its timeout or failure only leaves the inputs not certified (lkv.py
  `run_certs`, `certificate_text`), never the verdicts' file. `emit_lean.py` itself keeps them
  after the checks in one file (`certs` "inline", as tests/lean/run_all.sh reads them).
- Verdicts are theorems for each concrete input in the case file (T1: trusts the Lean
  compiler). `#lkv_check` (lean/KV/Command.lean) evaluates the kernel on the input once,
  compiled as `native_decide` compiles its decision, adds the axiom that the evaluation's
  decisions of the specs are the values it computed (Lean 4.34's `native_decide` adds
  `e = true` the same way), and derives per spec `KV.Holds` or its negation from it in the
  kernel; before, each spec's `native_decide` theorem evaluated the input again. There are no symbolic obligations:
  integer semantics, wraparound included, are evaluated exactly on the concrete
  inputs.
- A spec FAILs only on a violation that is certain in the extracted model,
  whatever the data values. Findings that can be harmless depending on data or
  on how the kernel uses the result (a read past the work item's segment that is
  masked later, completions nobody waits for, transaction bytes pending after
  the last wait) are notes: reported, outside the theorems.
- A refuted theorem without a certain counterexample is not a FAIL
  (`SpecResult.certain`; Lean prints `UNDECIDED <input> <spec>`): every spec of an
  input whose evaluation stops with an error that is not a kernel error, a spec of an
  input with an out-of-bounds metadata load or an `assume` that does not hold that
  finds nothing certain on the evaluated events (after an `assume`, outside its
  cluster), P0-2 and P0-4 with nothing certain outside a cluster whose barrier ledger
  does not converge, P0-4 with nothing certain
  outside a slot whose bytes from another CTA balance only if a landing completes a
  later phase than its issue order shows, P0-6 with only `nb_open`s not marked certain
  or inside a repeated region, or pairings that may depend on timing (an `arrive` ran,
  a repeated region, an arrival the warp-ahead reading held, an instance that a role
  outside it could have joined), P1-1 with only pairs that the lockstep
  contents, named barriers used with two counts in no fixed per-phase pattern or another
  round of a ledger that does not converge might order, or unordered pairs after a wait
  the P1 ledger finds blocked (U2), and P1-2 with only pairs it cannot decide (U1-U4,
  and F pairs in a cluster with such a named barrier or a ledger that does not
  converge) or stores whose source meets shared bytes written outside its events
  (U5; `specs.md` "P1-2"), and P1-3 with only pairs it cannot decide (U1-U4, and such F
  pairs) or async-proxy accesses that meet shared bytes accessed outside its events (U5;
  `specs.md` "P1-3"). `lkv.py` reports it as UNDECIDED (a known limit),
  or as an ERROR when the evaluation error is unexpected (`Eval.lean` `ErrKind`: the
  case or LKV needs a fix).

### The P0 specs

| P0  | Spec                      | FAIL                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                           | Note                                                                                                                                                                                                        |
| --- | ------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| 1   | Global accesses in bounds | on an input that is not elided: an access outside its allocation (TMA boxes clipped per dim); a plain write outside the segment owned by its work item; an i32/i64 wrap on an address path, on the lanes an access uses (add, sub, mul, shl, lossy trunc; undecided for a shift that wraps only with a constant LLVM may have shrunk from a negative one, or a trunc that loses bits only through a term LLVM zero-extended); on every input: a metadata load outside its tensor                                                                                                                                                                                                                                                                                                                                                               | a read or reduction inside the allocation but outside the work item's segment                                                                                                                               |
| 2   | Role trip-count agreement | a malformed barrier (count <= 0, bar_init count != declared, a used slot of an initialized array without exactly one bar_init in its CTA); a wait that needs a completion the kernel never produces (a stale wait counted at its lower bound), or that never returns when every arrival comes as early as the roles' waits allow (a wait cycle in the lockstep model); waited phases without lockstep contents (no fixed share per arriving role summing to the count, nor an initialization arrival forming phase 1; a role with no share whose arrivals may land in a waited phase); a role whose code waits on a barrier array having no wait, arrival or transaction event on a completing slot that receives TMA bytes and that no role waits on (undecided where another role waits on it: a missing wait or slots split by design) | completions after a role's last wait (R < K, e.g. producer_tail, an empty barrier's final releases); a trailing partial phase nobody waits for; a static waiter missing a completing slot without TMA bytes |
| 3   | Output coverage           | on an input that is not elided: an output tensor without an `intended_writes` entry; an intended element written zero times or twice by plain stores; a plain store outside the intended region                                                                                                                                                                                                                                                                                                                                                                                                                                                | a reduction outside the intended region; an `unchecked` opt-out                                                                                                                                             |
| 4   | mbarrier protocol         | a parity other than 0/1; a stale parity (a repeated parity that neither provably re-checks the previous phase nor provably skips one, nor skips one under the lockstep credit); a first wait at phase 0 (parity 1 on the fresh barrier) on a slot that receives TMA bytes; under every fitting share assignment: in a waited phase, expect_tx bytes != bytes landing in it, TMA bytes landing in a phase nobody waits for or on a slot nobody waits on, a load of a role that arrives or expects on the slot not covered by an earlier expect_tx of its role in its phase (or by none at all; a role that only loads is a lander, attributed by issue order); on a slot an mbarrier.inval ends that only its role uses, a commit_arrive in a phase its waits do not observe (kir.md change 26; each lifetime a slot of its own, change 33; other roles using it: undecided), or transaction bytes that cannot be attributed to a phase                                     | a lap (a wait synchronizing with a later phase than the one after its previous wait); expect_tx bytes pending in a phase nobody waits for, or on a slot nobody waits on                                     |
| 5   | Mask-elision soundness    | an elided input (it sets one of the case's `elision_flags`, e.g. FULL_TILES) violates P0-1 or P0-3: its P0-1/P0-3 violations are reported here, not there                                                                                                                                                                                                                                                                                                                                                                                                                                                                                      | the P0-1/P0-3 notes of an elided input                                                                                                                                                                      |

**P0-6 named barriers convergent** (`lean/KV/Spec/NamedBarriers.lean`, P0-6 KIR only:
`frontend/ptx/nbar.py` makes it from every variant's PTX, both families, whatever the
translation, and for a TLX/Triton launch with a preferred cluster also from its
all-preferred geometry): holds iff no `nb_open` event is reached (a named barrier the
frontend cannot count because a deciding condition may differ between its participants)
and, per CTA, the lockstep pairing of the roles' named-barrier operations completes
every instance with matching counts and no role waiting forever. FAIL on a reached
certain `nb_open` (thread-index divergence, a spin loop on a strong load), on a count no
warps meet, and on a mismatch or a wait forever reached before any `arrive` ran in the
pairing, outside every repeated region (for a wait forever, every blocked role) and (a
wait forever) with no arrival held by the warp-ahead reading (the pairing up to it is
then forced: it stops undecided at an instance that a role outside it could have joined;
an instance of a barrier without a thread count also completes once the roles outside it
have ended, PTX ISA `exit`); UNDECIDED otherwise
(`specs.md`, "P0-6"). A CTA with a stopped role trace is not paired. A P0 spec: part of
the outcome and exit status; its own KIR, so P0-1..P0-5 KIRs and verdicts do not change.

**P1-1 TMEM reuse ordered** (`lean/KV/Spec/TmemReuse.lean`, P1 KIR only): holds
iff every pair of TMEM accesses of different roles that touch a common cell, one
writing, has one completing before the other is issued under sound mbarrier and
named-barrier happens-before between roles (the P1 ledger's phase lower bounds
and per-wait needs from the arrivals that may precede the wait's return, partial
credit of a multi-warp role's arrivals, plus commit landing; trust item 6), and
every access is inside the allocation and its warp's lane quarter; the Prop is stated
over the window search, tallied (`TmemReuse.pairAgg`: per kind the number of pairs, per pair
of lines and kind the first pair, as the report reads them; the self-check compares it with the
aggregate of the search's list, `TmemReuse.pairs`), which finds those pairs without trying
every pair (per column group, runs of one role, warp, completion kind and CTA set, the runs
of other CTAs skipped; the pairs packed one per `Nat`, `TmemReuse.Pairs`): that it misses
none is argued in its docstring and tested against the all-pairs reference (the self-check
above), not proved (trust item 6). FAIL (F1) on
a pair unordered even under the most generous lockstep reading, neither access after a
wait the P1 ledger finds blocked; undecided on a pair only that reading orders (U1) or
an unordered one with an access after such a wait (U2, as P1-2's U4); notes for
same-role hazards, intra-role cross-warp pairs and blocked waits (`specs.md`, "P1-1").
Reported apart; its FAIL and UNDECIDED are part of the outcome and exit status only with
`--p1-strict`, its ERRORs (a failed P1 translation, a Lean error) always.

**P1-2 async store sources reuse ordered** (`lean/KV/Spec/StoreReuse.lean`, P1 KIR
whose `p1` names it: the PTX translation of either family writes one per variant with a
bulk async store, and a TLX/Triton one also per all-preferred cluster geometry): holds
iff every write of shared memory that overlaps the source of a TMA or bulk store, and
every write of the tensormap the store reads, is ordered with it: issued after a
`cp.async.bulk.wait_group{.read}` of the store's issuing thread completed the store's
group and that wait happens before the write (the P1 ledger's sound happens-before,
exact named barriers, the issuer's program order, warp syncs), or it happens before the
store is issued, and no store's source meets on the input the shared bytes written
outside the P1-2 events that its KIR `misses` lists (a source without static bounds); the
Prop is stated over the cursor search (`StoreReuse.pairs`), argued and tested as P1-1's
window search, not proved (trust item 8). FAIL (F1 shared memory, F2 tensormap) on a write
unordered even in the lockstep reading; undecided (U1-U4) where only that reading or an
issuer order the KIR does not pin down orders it, for a load's landing its mbarrier's
bytes do not order and after a blocked wait, and (U5) for a store whose source meets
such bytes; notes for a store its issuer never waits for and for blocked
waits (`specs.md`, "P1-2"). Reported apart, like P1-1.

**P1-3 async-proxy shared-memory accesses ordered** (`lean/KV/Spec/ProxyFence.lean`, P1
KIR whose `p1` names it: the PTX translation of either family writes one per variant with
an async-proxy access of shared memory, a TMA or bulk copy into it, a bulk store or a CLC
response): holds iff every generic-proxy access of shared memory (`smem_read`, a generic
`smem_write`) and every async-proxy access of overlapping bytes (a landing with `proxy`
`"async"`, a bulk store's source read), one of them a write, are ordered: the landing
complete before the generic access by its mbarrier's bytes (P1-2's landing test, with the
return cuts computed from below), or the generic access before the async one is issued
with a bi-directional `fence.proxy.async` of the right scope on a happens-before path
between them (P1-2's happens-before, `StoreReuse.Core`, plus the arrives a KIR `every`
marks as every thread's). A generic write before a bulk store needs the fence (P1-3); a
store's read before the write, or a pair unordered both ways, stays P1-2's. The Prop is
stated over the bucketed pair search (`ProxyFence.pairs`: per (CTA, symbol), role and block
of the symbol's async bytes, so an async access reads the blocks of its own bytes and takes a
pair in the block where the two byte hulls first meet), argued and tested as P1-2's
(trust item 10). FAIL F1 (unfenced: the generic access happens before, no fence on any
path even in the lockstep reading) and F2 (a landing whose load the KIR names and a generic
access unordered both ways even there); undecided U1 (only the lockstep reading orders), U2 (a
lane identity the KIR does not pin down), U3 (a landing, or a generic copy that lands later,
not shown complete, or one whose load the KIR does not name unordered with the access), U4 (after a blocked wait) and U5 (an access without static bounds that meets on
the input the bytes accessed outside the events its KIR `misses` lists); notes for blocked
waits (`specs.md`, "P1-3").
Reported apart, like P1-1.

All specs are checked on every input of the case file. The case file picks the shapes
and conditions the kernel's callers produce (partial last tiles, more work items than
SMs with a small SM count, every host-selected flag combination the callers reach) and
leaves out very unlikely ones such as empty segments (`cases.md`, "Choose the inputs");
it names in `elision_flags` the flags that select a mask-elided fast path.

**P2 determinism** (`lean/KV/Spec/Determinism.lean`, a P0 KIR with `determinism` only;
`specs.md`, "P2"): P2-1 reductions in a fixed order (FAIL on order-sensitive writes to one
element from different clusters that no release and acquire may order; undecided inside
one cluster or for an unknown reduction), P2-2 CLC schedule invariant writes (the multiset
of (tensor, element, kind) of an input's writes is its reference schedule's, the first CLC
schedule input of its case input; per input) and P2-3 no nondeterministic stored values
(an executed store tagged `nondet`; the PTX translation only). They check the order of writes and the sources of stored values, not
bitwise reproducibility. Part of the outcome and exit status; no P0 verdict changes.

## Trust base

1. The compiler output for the analyzed config (lowering below it is not checked):
   the kernel's PTX in the PTX translation (the default), else its IR
   (`--frontend legacy`), produced by the real host code under the
   frontend's host patches (`frontend_ttgir.md`, `frontend_cute.md`). Among them, a
   CUtensorMap the host encodes itself (`cuTensorMapEncodeTiled`) is recorded, not
   encoded, after its arguments are checked against cuda.h's requirements, and its copy
   to the device runs on the CPU only for a launch whose TTGIR is exactly a 1-D copy of a
   recorded blob no launch wrote (`frontend_ttgir.md` patches 15 and 16): assumed, not
   checked, that the driver encodes exactly the recorded fields for such arguments and
   that the host neither changes nor frees the copy's source before the GPU runs it.
   The PTX translation's rewrites of the control flow (`cfg.py`: a switch into its compare
   chain, a loop's exits into one, node splitting of a cycle entered at several blocks:
   copies of PTX blocks, the same instructions) keep every path's instructions and order,
   argued in its module doc and tested, not proved.
2. The op table: one Lean-facing meaning per op, written from the PTX ISA and
   the TLX/CuTe docs (`references/ir_ops_ptx.md` for the PTX translation, else
   `references/ir_ops.md`, `references/ir_ops_cute.md`), identical for every kernel. In
   the PTX table a TMA or bulk copy that several lanes of a warp execute is issued as
   ptxas lowers it, measured on hardware for every compiler in `tma.ISSUE_PTXAS` (other
   compilers and targets are refused; `ir_ops_ptx.md`, "Issuing threads";
   `tests/ptx/test_gpu_tma_issue.py`), and two rows are no ISA facts: the Triton
   warp-specialize dispatch protocol and the cta_group::2 peer-bit address pattern. A
   delay loop of the PTX translation (integer computation in which every register derives
   from a timer it reads) is translated as nothing, assumed to end
   (`frontend_ptx.md`, "Control flow"); so is a spin on shared memory (a loop that waits
   for another thread's write of a shared-memory word), on whose variant P0-2 and P0-7 then
   do not pass (`specs.md`, "Undecided specs: spins on shared memory"), unless its word is a
   counter word, whose zeroing, adds and spin P0-2 decides (kir.md change 35; the spin
   ends by P0-7's optimistic progress, relative to that algorithm). The
   legacy CuTe table's rows for TMA stores follow the waterfall loop ptxas emits, and
   those for TMA loads and reduces the `elect.sync` the DSL emits (`ir_ops_cute.md`,
   "Issuing threads"; `tests/cute` checks the PTX). A TMA load
   through an in-kernel descriptor reads the descriptor its role's
   `tensormap.cp_fenceproxy` wrote: assumed, not checked, that no other role rewrites
   that slot and that its role does not while a load through it is in flight
   (`frontend_ptx.md`, "TMA descriptors"). A TMA load through a pointer parameter holding
   a host-encoded tensormap reads the recorded encoding, checked to be what the kernel
   reads: no global write of the kernel may reach its bytes (the PTX write set; another
   pointer into their storage: to_kir) and no launch the CPU run skipped wrote them.
3. `native_decide`'s trust (Lean compiler; one compiled evaluation per input) for
   whole-trace verdicts, including the Lean runtime's tasks, which run independent parts
   of the evaluation in parallel (`parMap`, `parMapDedicated`, whose values are
   `Array.map`'s). The kernel and
   inputs a theorem is about are what the total decoder `lean/KV/Load.lean` makes of the
   text of the KIR's data files (`frontend/emit_data.py` writes them from the KIR's JSON),
   as they were the Lean terms `emit_lean.py --text` writes.
4. The phase ledger (`lean/KV/Spec/Ledger.lean`) for P0-2 and P0-4: its
   classification of waits (happens-before over the role traces, each role taken
   as one thread in lockstep), its lockstep phase contents (fixed per-role
   shares or an initialization arrival; an assumption, so the lockstep credit,
   each role's least share over all fitting assignments, only turns stale
   repeated parities into presumed skips, judged under the contents, and never
   raises a phase lower bound), its optimistic progress pass and its attribution
   of transaction bytes to phases (under every fitting share assignment until
   one satisfies P0-4; another CTA's landings by its issue order, with the
   induction argument in the module doc, which needs non-negative transaction
   counts: the evaluator rejects negative ones; a wait for phase k returns only
   after loads bringing the expect_tx bytes that surely precede that phase's
   completion were issued, "Bytes carry order"), iterated to a fixpoint (a cluster
   without one leaves P0-2 and P0-4 undecided). The Props are stated over the
   ledger's output, and the ledger's soundness against mbarrier semantics is
   argued informally in its module doc, not proved. A P0-2/P0-4 verdict therefore
   says the ledger found no violation.
5. For P1-1 only: the P1 op-table rows (TMEM footprints, the SF footprints of the CuTe
   DSL's TMEM SF layouts: SFA 4 columns, SFB 4 per 128 rows of N; the issuing threads:
   a cp/mma is issued by one thread of a one-warp role, read off the PTX, not SASS; the
   commits that complete it by the same thread: checked in the PTX translation (R10: a
   role's cp/mma and commits all by the elected lane of a full-warp `elect.sync`, which
   elects the same lane each time, or all by one fixed thread); in the legacy CuTe
   translation the DSL does not elect a commit (checked), so this rests on the kernel's
   `elect_one` around it or on a whole-warp commit, not checked) and the PTX completion
   rules it encodes (ld/st complete at `tcgen05.wait`, cp/mma at a landed later commit
   of the same thread); for addresses relative to the allocation, that the slot
   `tcgen05.alloc` wrote, read back in its basic block after a barrier sync that orders
   the allocating warp with every thread of the role (unguarded, with no thread count or a
   constant one of at least the role's threads before it is split by warps) with no
   shared-memory write and no write of the alloc's address register between (checked),
   holds the allocation's address: no other role writes it (not checked).
6. For P1-1 only: the P1 ledger (`Run.ledgersP1`: item 4's ledger whose
   happens-before also uses per-wait needs, `k x count` minus the other roles'
   arrivals that may precede the wait's return, `SlotLedger.needsWith`; argued
   sound in Ledger.lean, not proved), named-barrier semantics (a thread blocked
   in `bar.sync` arrives once per phase) and the reading of a role of several
   warps on which every P1-1 PASS rests. The P1 pass makes every warp of a
   role issue each of its mbarrier waits, arrives and commits (it splits a role
   whose warps issue one only in part, e.g. a thread-0 arrive or wait, and
   refuses one under a runtime lane condition, R7). Its warps need not be at one
   point: an arrive counts as every warp's only if the phase needs more of its
   arrivals than all warps but one give, else only the role's previous arrive
   does (partial credit, `creditArrivals`), and the role's waits before the
   arrive holding the needed arrival returned. A warp of a role running so far
   ahead of another that its arrivals stand in for the other's is not modeled.
   Intra-role cross-warp pairs are notes. A P1-1 PASS uses no lockstep contents;
   they only tell F1 from undecided. tcgen05 fences and TMEM lifetime are not
   checked. The pair searches: `TmemReuse.Holds` is stated over the window search
   (`TmemReuse.pairAgg`, its pairs tallied; `TmemReuse.pairs` lists them) and
   `StoreReuse.Holds` (item 8) over the cursor search
   (`StoreReuse.pairs`), which find the conflicting pairs without trying every pair;
   that the searches miss no pair is argued in their docstrings and tested against the
   all-pairs references (`KV.SelfCheck.tmemPairsRef`, `storePairsRef`) on every P1
   fixture input but those of `p1/s2t_drain_scale` (the self-check, "Layer 2"), not
   proved.
7. For P0-6 only: the barrier pass's uniformity rules (`frontend/ptx/nbar.py`,
   `specs.md` "P0-6": exact thread-index instances; shared-memory data at a
   uniform address assumed written before a synchronization every reader passed;
   a value a spin loop accepted assumed published once by its producer; weak loads
   of tensors the kernel never writes), the recorded contents of metadata tensors (as for P0), and
   for arrive-based protocols the lockstep pairing of barrier instances with the
   warp-ahead reading (no role runs a whole instance ahead of the others on a named
   barrier; the summary line counts the arrivals that reading holds or may hold), and
   the PTX ISA's rule that exited threads release a barrier without a thread count. A
   FAIL that needs no arrive is a forced pairing (no `arrive` ran before it in the
   pairing, outside every repeated region), or a certain divergence the model admits
   (strong loads may differ between threads; spin loops end in different iterations).
   A FAIL of the witness run (kir.md change 23, `specs.md` "P0-6", witness run: a certain
   `nb_open` that one schedule of the run's takes, claims and named barriers reaches)
   also rests on: the published-value reading of the words it takes (a spin accepts the
   one store its test accepts, and no order the P0-6 KIR does not carry, such as an
   mbarrier wait between the take and that store, keeps the store from it); the start
   value 0 of the sync words (checked against the recorded contents where no earlier
   launch writes the tensor, else assumed and noted); item 10's representative claim
   schedule and co-resident capacity where the run claims twice or takes a store of
   another cluster; and, where the witness pass does not see some writes of a tensor the
   run takes (`nbar.unseen`), on those writes supplying no value a take accepts.
8. For P1-2 only (`specs.md`, "P1-2"): item 6's P1 ledger, role splitting and pair
   search (the cursor search); the PTX ISA reading that `cp.async.bulk.wait_group.read`
   also waits for the reads of the store's tensormap (its `.read` text lists them);
   `elect.sync` electing the same lane for the same membermask; the `.sync` qualifier
   read as an order of the lanes of a warp (no lane leaves a `warp_sync` before every
   lane of its warp executed it; only `bar.warp.sync` is documented to order their
   memory accesses too, `elect.sync` is not); the write set of the
   P1-2 pass (every PTX instruction that writes shared memory is a `smem_write`,
   refused, or disjoint from every store source: statically from one with static
   bounds, checked on each input against one without, whose `bulk_store` lists those
   bytes in its KIR `misses`, U5 where they meet; and every global write of a buffer
   that holds a store's tensormap a `tmap_write` or refused; `frontend_ptx.md`, "P1-2
   pass"); the participants of a named barrier being its roles' threads, every thread
   of the CTA for a barrier whose count is the CTA's (`cta_threads`); a role's
   `threads_per_issue` of 32 x its warps meaning that every thread of it issues each of
   its arrives (the P1 pass: for CuTe the gcd of the threads that issue them, for
   TLX/Triton 1), on which the order given by an arrival every thread of its role issues
   rests. A load's landing issued before the store is ordered only through its
   mbarrier's bytes (a phase completes only with its expected bytes landed, an
   `expect_tx` applies to the phase current at its issue: `StoreReuse.landed`), else
   undecided (U3).
9. Handoffs through shared memory (kir.md change 17, `frontend_ptx.md` "Handoffs"):
   the pairing of a getter's k-th wait with the k-th arrive of each role of the
   arriving group (mbarrier phases; the parts of a role the P1 pass split taken in
   lockstep, as item 4 takes the threads of a role), and the frontend's write set of
   the channels (every shared write that may touch one refused, or assumed to miss
   it by a KIR `assume`). For a ring (kir.md change 22) also its bytes: the static
   bounds of the putter's offsets, from the basic induction variables (one
   `add r, r, c` per loop, every back edge checked to add c; the trip budget bounding
   their values), and each element's own pairing (a put of one element is ordered only
   against gets of it).
10. For P0-7 only (kir.md change 18, `specs.md` "P0-7"): its optimistic progress; a
    tagged word's store of a tag being the one store every take of that tag reads (not
    overwritten before them); relay slots written once per slot and CTA and delivered to
    their reads by the ring's handshake; the representative claim schedule (the claiming
    CTAs claim in turn; checked to be an outcome of the fetch-adds and, conservatively, to
    agree with the order tagged words, clusters and protocol teams impose between CTAs; a
    PASS on it is reported UNDECIDED, a FAIL is witnessed by it); the occupancy model
    behind `capacity`; and for protocol regions the single-transaction warp accesses of
    proto.py's automata.
11. For P1-3 only (`specs.md`, "P1-3"): item 8's happens-before (the P1 ledger, role
    splitting, `elect.sync`, the `.sync` order, the named-barrier participants) and its
    landing test, with the positions that surely follow a wait's return computed as a
    least fixpoint (`ProxyFence.returnCutsLeast`); the pair search (the bucketed search,
    tested against the all-pairs reference); the PTX ISA's proxy rules as read in
    `specs.md` "P1-3" (TMA and bulk copies and the CLC response are async-proxy accesses,
    `cp.async`, `st.async` and `red.async` generic ones; a bi-directional
    `fence.proxy.async` on a happens-before path orders a generic access before an
    async-proxy one, `.shared::cta` only in its CTA; a completion observed through an
    mbarrier needs no fence); the access sets of the P1-3 pass (every generic read or
    write of shared memory that may meet an async-proxy access is an event or refused,
    every async-proxy access of shared memory the translation supports is an event, every
    bi-directional proxy fence an event and every other proxy fence no event or refused; the
   shared bytes accessed outside the events disjoint from every async-proxy access with
   static bounds and listed in the `misses` of those without, U5 where they meet;
    `frontend_ptx.md`, "P1-3 pass"); and a KIR `every` meaning that every thread of the
    role passed what precedes the arrive (the P1 pass: every thread issues it, or one lane
    per warp right after a role-wide warp sync). Not covered: the shared-memory operands of
    `tcgen05.mma`, `tcgen05.cp` and `wgmma` (no event).
12. For P2 only (`specs.md`, "P2"): the order classes of the `red` operations, the nondet
    pass's sources and flow rules (registers and resolved shared-memory cells; a guarded
    shared store taken to set its cell), the three CLC schedules (P2-2), and that CTAs of
    different clusters share no ordering but through the tagged words' releases and
    acquires (P2-1: outside global synchronization the frontends refuse a branch or an
    address on a value loaded from memory); for one thread's bulk writes, that only its
    non-`.read` `cp.async.bulk.wait_group` completes them (PTX ISA), and the frontend's
    issuers and group events (emitted only when every thread of the role runs the groups).

A verdict covers the inputs in the case file, not all shapes. The report says
so.
