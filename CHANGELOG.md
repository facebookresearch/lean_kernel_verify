# Changelog

All notable changes to this project are documented in this file.

## Unreleased

First public release.

- Model CTA-local Blackwell `tile::gather4` loads for Triton FP16/BF16 one-row 128-byte
  swizzled descriptors. The four independently clipped source rows share one transaction
  and one async-proxy landing, whose completion is tied to the instruction's mbarrier.
- Recognize the matched four-fork two-CTA warp-specialization teardown and switch loops
  whose out-of-range state takes a verified terminal exit.

- `lean/KV/Val`: a decision procedure for the equality of real-valued expressions (sums of
  monomials with exponential factors, quotients by positive denominators, `log`, `max`/`min`,
  branches on boolean atoms), proved sound in Lean for every ordered field with `exp` and `log`,
  the reals among them. It decides that online softmax, with or without FlashAttention 4's lazy
  rescale, attention, log-sum-exp and a backward identity equal their naive references, and
  catches a missing rescale, a scale applied twice, a padded key, a dropped block and `log₂` for
  `ln` (`tests/lean/val_real.lean`). Not used by a spec yet. `notEqual` is reported only for
  differences inside the fragment the normal form is complete for (else `unknown`, with why);
  `exp (k · log q)` for negative `k`, `log` of products of positive nodes, `log (exp e)` with
  exponentials in `e` and inverses of monomials are normalized, so FlashAttention backward's `P`
  from the log-sum-exp and the split-KV combine come out `equal`.
- PTX translation of Triton's direct warp-specialize dispatch as upstream Triton emits it
  for any single warp_specialize that dominates the return (#12664), not only for
  `tlx.async_tasks(exclusive=True)`: the default and the workers meet at a join barrier
  after their regions (n fork barriers in the default, 3 with captures and 2 without, and
  n - 1 in each region); a warp-id test may be on a value computed from the warp id (a
  warpgroup test `wid & -4`, a range, a bit test, or a jump table on `wid - k`, whose
  index the interpreter bounds in each warp of a role); a register group's link may set its
  `setmaxnreg`; the padding warps of one target that are not consecutive get a role per
  run; and a dispatch whose worker warps all run one partition (no warp-id test after the
  worker side's fork barrier) is recognized, where it was translated as one role. Before,
  such kernels were refused (`warps (4, 5, 7) are not contiguous`, `the default reaches
  ret after 3 fork barriers, not 2`) or, with register groups or a single partition,
  translated as one role.
- In-kernel descriptors whose staging buffer a warp fills with a CUtensorMap template, a
  constant word per lane (upstream Triton #12689 packs the fields it knows at compile time
  and replaces only the others): the template is decoded with `launch.decode`, the
  decoder of host CUtensorMaps, and the replaces apply on top. Before, the replaces of
  such a buffer were refused (`not zeroed by one warp first`).
- Work anchor sites are resolved before switches are lowered: a switch before an anchored
  instruction no longer shifts its index (`work at line N: anchor site K is at line M`).

- Barrier ledgers: the closures before every role's waits (and before the landings and arrive
  events the ledger asks about) are computed for every role at once (`surelyBeforeAllRoles`): one
  credit per wait and the strongly connected components of the waits' credits, as the P1-2/P1-3
  closures already were (`TmemReuse.closuresScc`). Before, each role's `surelyBeforeAll` applied
  again every wait its closures hold. Also:
  - P0 computes the credited closures only when a wait needs them (a repeated parity that
    neither the sound closure nor the arrivals before the least-fixpoint cuts decide);
  - `returnCutsBelowChain` tries in each round only the readers of the roles that moved, and
    reads each wait's needed bytes and own cuts from tables built once per `mayBeforeReturn`;
  - the landed bytes before met cuts no longer build the met cuts (`landedBeforeMeet`).
  Verdicts and reports are unchanged. The reference ledger (`ledger` with `ref`) keeps each role's
  `surelyBeforeAll`, and tests/lean/fast_paths.lean compares the two (sound and lockstep, with and
  without warps, `may` and landings).
- Barrier ledgers: no step is quadratic in a slot's phases or in a role's events any more, which
  decided the time of a cluster that holds most of a kernel's work (a greedy tile schedule):
  - the landers' attribution (`SlotLedger.attributeWith`) finds each phase's entry and each
    role's balance per phase through hash maps, where it scanned them for every transaction
    event;
  - an arrive event's entry is pushed in place, where a closure holding the role's arrivals
    made every push copy them;
  - the sorts of positions gathered slot after slot (each role's landings, waits and arrive
    events) are merge sorts, on which `Array.qsort` degrades.
  Verdicts and reports are unchanged. The reference ledger (`ledger` with `ref`) keeps the
  scanning attribution (`attributeWithRef`) and `Array.qsort`, the self-check compares the two
  ledgers, and tests/lean/fast_paths.lean the two attributions.
- Barrier ledgers and the P1-2/P1-3 views: the arrivals of every slot's roles are also kept as flat
  arrays of scalars (`ArrIx`), which the bisections of `saturate`, `groupStep`,
  `returnCutsBelowChain`, `mayBeforeReturn`, the P1-2/P1-3 credits and P1-3's
  `returnCutsLeastChain` read. `RoleSlot.arrivals` holds pairs, heap objects that each probe
  dereferences and reference-counts, which the threads sharing a ledger contend for. Also:
  - `returnCutsChain` reuses its queue's membership array across positions;
  - P1-3's `accessesOf` no longer copies each trace into pairs (`zipIdx`), and its roles with
    an access are found in one pass.
  Verdicts and reports are unchanged. The references (`ledger` with `ref`, the closures by
  `closuresWith`, `withShown` with `ref`) keep `RoleSlot.arrivals`, and
  tests/lean/fast_paths.lean compares `ArrIx` with them.
- P0-6: the named-barrier pairing indexes each role's operations per barrier once
  (`NamedBarriers.Uses`). Before, every instance that completed scanned, and copied, the
  remaining operations of every other role to ask whether it uses the barrier later, and
  `potential` scanned them again. The pairing was therefore quadratic in a role's operations: a
  kernel with tens of thousands of named-barrier operations per role in each of 138 CTAs took
  most of an hour. The CTAs are now also paired in parallel tasks. The verdicts are unchanged.
  The pairing with the scans stays as the self-check's reference (`NamedBarriers.pairRef`,
  SelfCheck.lean 7.).
- `lkv.py check` of P1 KIRs alone (no P0 or P0-6 KIR) has the P1 specs' outcome: their
  ERRORs count, and their FAIL and UNDECIDED count only with `--p1-strict`, as in a `run`. It
  no longer reports "ERROR: no variant reached the Lean checks: the frontend made no KIR",
  with exit status 2, when every P1 check finished. That line now needs a run without any KIR.
  report.md says that no P0 or P0-6 KIR was checked, in its result and summary.
- `lkv.py`: a Lean file of a KIR checked one file per input (`--lean-files`, by default from
  64 KiB on) that fails or times out is an ERROR of its inputs only. The inputs of the KIR's
  other files keep their verdicts, PASS and FAIL; the variant's report entry lists the files
  that did not check (`lean_errors`: their inputs and the error, e.g. "Lean timed out after
  S s"), and the report names those inputs. Before, one file's timeout made every input of
  the KIR an ERROR, dropping the verdicts of the inputs that finished. A variant none of
  whose files checks stays `lean_error`.
- PTX translation: a wait whose slot is the signed remainder of a sum of two loop counters
  without bounds (LLVM's running count: a loop's counter plus the trips of the loops before
  it) now gets its `wait_reach` bound (`kir.md` change 37). The bound took each counter in
  [0, 2^30], so the sum could reach 2^31, wrap, and give a remainder of -1 outside the array:
  no bound, and P0-2 counted the role as a waiter of every slot of the array. n counters of
  one index are now each taken in [0, 2^30 / n] (`sync._counter_cap`), checked by the same
  `assume` before the wait.
- PTX translation: an `ldmatrix .m8n8.x{1,2,4}.shared.b16` read of exchanged shared memory
  gives each lane its words, as a `ld.shared` of them would (frontend_ptx.md, "Exchanges"):
  lane l of each warp gets, for each matrix j, word l % 4 of the row lane 8j + l / 4
  addresses. Before, its result was data, so a predicate or address computed from it
  refused the variant; a kernel whose only shared-memory reads are `ldmatrix` is now also
  translated again with the exchanges. A `.trans` form, a warp that runs it in part and a
  row address that is not a constant 16-byte-aligned offset per thread stay data.
- PTX translation: a shared-memory address swizzled by a term with one value per thread
  (read through the thread's warp and lane only, e.g. a tile row from the warp index through
  LLVM's `x srem 8` idiom) is exact when every thread's value has no bit at or above the
  symbol's alignment (`bulk._per_thread_below`). Before, such an address was data, so a P1-3
  read through it was refused.
- Raw-PTX frontend: `rawptx record`, run once on the case's GPU, records the contents that
  each launch reads stale (data an earlier launch of the host call writes, which the CPU run
  skips). It runs the CPU dump and its plan, then the real host twice on the GPU with the
  CPU run's arguments and checks each launch against the CPU run's. A case's `recorded`
  replays them: those tensors are no longer stale, so their loads are metadata loads
  (`references/frontend_rawptx.md`, "Recordings"). The recording names each launch's PTX
  (sha256) and scalar parameters, and a replay whose launch differs fails the dump.

- Raw-PTX frontend: a case's `regions` lays out byte ranges of one tensor (a scratch buffer
  holding counts, prefix sums and records) as tensors of their own, `<tensor>_<name>`: each
  pointer into the tensor points at the region holding it, a 1-D tensor of the region's
  dtype, so P0-1 checks the accesses through it against its region and the other checks
  see one tensor per region; an earlier write of any region makes all of them stale.
- P1-2: an arrive may name its one issuing thread (KIR change 46, `who`; the PTX translation
  emits it for an arrive one thread issues without `elect.sync`). When a returned wait needs
  that arrive, a bulk store that same thread issued, and completed by a wait before the
  arrive, completed before the wait returned. Before, such a store counted as complete only
  once every thread of its role was known to have passed its completing wait, so a buffer
  that one lane stores and releases (a producer loop under `if lane == 0:`) was decided only
  under the lockstep reading (`tests/lean/p1_2` `issuer_release`; an arrive by another lane,
  or with an elected-lane store, still is: `issuer_release_other_lane`,
  `issuer_release_elected`).

- PTX translation (P1-2, P1-3): an arrive whose issuers include every thread that issued an
  event or synchronization since the role's last rendezvous (a full-mask warp sync, or a
  cluster wait after every thread's cluster arrive, on every path) is `every`: the other
  threads passed all their events at that rendezvous. Inside a loop, the whole loop body
  counts. Before, only an arrive of every thread, or of one lane per warp right after a warp
  sync, was.

- PTX translation (P1-2, P1-3): an mbarrier wait executed by a fixed set of lanes (e.g. a
  producer loop under `if lane == 0:`) is checked when no other thread of the role issues an
  event or synchronization before the role meets those lanes again: at a full-mask warp sync,
  or at a cluster barrier every thread arrives at after the wait, on every path. Before,
  every wait by part of a warp was refused. A wait whose lanes depend on a runtime value
  (e.g. `lane < n`), or that `elect.sync` picks, is now refused; before, a role of one warp
  took one under a runtime condition as every thread's (`references/frontend_ptx.md`,
  "Partial waits").

- PTX translation (P1-2, P1-3): an arrive of one lane of each warp right after a warp sync
  gets `every` also when the `let`s of its fields (e.g. a remote arrive's CTA rank) lie
  between them: they are no events. Before, such an arrive (CUTLASS's elected release to the
  pair leader's barrier) had no `every`, so a role of several warps released a buffer only
  under the lockstep reading (`tests/lean/p1_3` `elected_release_2w`).

- PTX translation (P1-2, P1-3): a landing whose load computes its mbarrier slot index right
  after the landing keeps its slot: when only `let`s and `gload`s lie between them, the
  landing moves past the `let`s that bind the index (no event crosses it). Before, it named
  no slot, so its completion was not modeled and every pair with it was undecided (U3): e.g.
  the first of a CuTe pipeline stage's TMA loads, whose shared slot index the KIR binds just
  before that load.

- P1-2: an arrive's KIR `every` (every thread of the role passed the role's events before it)
  now also orders P1-2 pairs, with P1-2's no-slack rule, as it does P1-3's (KIR change 39:
  `every` in a KIR whose `p1` names P1-2 or P1-3; `StoreReuse.everyAt`, shared with P1-3).
  Before, P1-2 credited every thread of a role only when its `threads_per_issue` said every
  thread issues each arrive, so a CuTe epilogue whose every thread arrives on the buffer's
  empty barrier after writing its part, in a role the P1 KIR gives per thread, was ordered
  only under the lockstep reading (UNDECIDED). The PTX translation emits `every` also in a
  KIR that names P1-2 alone (`tests/lean/p1_2` `every_lane_flag`: PASS; its slack input and
  `every_lane_tpi1`, an arrive without `every`, stay undecided).
- PTX translation (views, P0-3): a case may name several written tensors whose memory
  overlaps, e.g. a tensor and its TMA descriptor, the descriptor's rows the full tiles and
  the tensor's the tail rows. Their regions merge into the root's, the rows of each at its
  offset in whole rows of one layout. Before, naming two of them was an error, which turned
  cases written before views into errors. A row named twice, a whole-tensor region beside
  another, or rows that are no whole rows of the root's stay errors. A tensor named
  `unchecked` beside checked ones is an "unchecked" view of the checked root it overlaps
  (KIR change 31, `"unchecked": true`): its writes count where they land in the root's
  region, and nothing else of it is checked. A view's `all` is its own rows.

- Opt-in P2 determinism specs (a case with `"determinism": true`; references/specs.md
  "P2"): reductions in a fixed order (P2-1), CLC schedule invariant writes (P2-2, each
  CLC schedule input against its case input's first) and no nondeterministic stored values
  (P2-3, the PTX translation). KIR change 51: write events' `red`, `nondet` and
  `nondet_maybe`, the top-level `determinism`, recorded only for such a case (the PTX
  translation: `frontend/ptx/nondet.py`; the legacy CuTe translation: `red`). Tests:
  `tests/lean/det` (generated by `det/make_fixtures.py`), `tests/ptx/test_det.py`.

- V KIR (KIR change 52, a P0 KIR with `"values": true`): value statements (`vlet`, `vload`,
  `vstore`, `vred`, `vshfl`) over value expressions (floating-point formats from `f64` to
  `e2m1` and the scale formats, bits, signed and unsigned integers and predicates; IEEE,
  approximate and integer instructions, conversions, comparisons, selects, bit casts, packs and
  extracts) carry a kernel's data flow beside its control flow, for value specs to come.
  `frontend/kir.py` checks them (rounding modes where PTX requires a rounding modifier, none
  where it takes none), the data files and the Lean terms carry them (IR.lean `VExpr`,
  `VInstr`, `Stmt.val`, `Kernel.values`), and the P0 evaluation passes over them, so a V KIR's
  P0 verdicts are those of its events. Tests: `tests/lean/values` (generated by
  `values/make_fixtures.py`: a row softmax, an rmsnorm row reduced across warps through shared
  memory, an elementwise cast with an exp2 emulation on float bits, every node and
  instruction), `kir_negative.py`, `load_roundtrip.py`.

- Six P0 safety specs, decided in Lean 4.34.0 by `native_decide` on the concrete inputs
  of a case file: global accesses in bounds (P0-1), role trip-count agreement (P0-2),
  output coverage exactly once (P0-3), mbarrier protocol (P0-4), mask-elision
  soundness (P0-5) and named barriers convergent (P0-6, decided on the kernel's PTX in
  both families). In the PTX translation of both families, also TMEM reuse ordered
  (P1-1) and async store sources reuse ordered (P1-2); the legacy CuTe DSL MLIR
  translation decides P1-1.
- Frontends for TLX/Triton (TTGIR) and the CuTe DSL (`nvidia-cutlass-dsl` 4.4.2 and
  4.6.1, the release a case names) that run the kernel's real host code and compiler
  on a CPU and translate the IR to KIR with a fixed op table.
- A raw-PTX frontend (`frontend/rawptx/`, `references/frontend_rawptx.md`) for host code
  that embeds PTX, assembles it with ptxas and launches it through the CUDA driver
  (`cuda.bindings` or ctypes `libcuda`): the host runs on a CPU against a model of the
  driver and of ptxas, and its launches go through the PTX translation.
- Every dump (TTGIR, CuTe, raw-PTX) resets Python's, NumPy's and torch's default random
  generators to a fixed seed before each input's setup (`host_env.seed_rngs`), so inputs
  that a case's setup draws at random are the same in every run.
- `scripts/lkv.py`: `run` (case file to report), `check` (the Lean layer on KIR files)
  and `export`; `run` and `export` still need the monorepo LKV is developed in (see the
  README's Status section).
- Tests: the Lean layer's KIR fixtures (`tests/lean`), the frontends' tests, the PTX
  translation's tests (`tests/ptx`) and the end-to-end tests of `lkv.py`.
- KIR `ir` accepts `"ptx"` (KIR translated from PTX; references/kir.md change 12).
- KIR change 37 (event `wait_reach`): the PTX translation bounds, per role and CTA, the
  indices of a barrier array the role's waits take, and P0-2 counts a role as a static
  waiter only of the slots those bounds hold, so one array's slots split between roles
  by design (each role's own constant slots, a group the CTA's rank selects) is decided
  instead of not decided.
- KIR change 37, wait reaches where the waits run: the PTX translation emits a role's
  `wait_reach` events before the outermost loop around each wait, in the block holding it
  (before, at the role's start), and bounds a counting loop's counter by its latch test
  (a `while` stepping c by s from c0 while `c + s != N`: c in [c0, N - s] in its body);
  P0-2 counts a role that ran none of its bounds on an array in a CTA as a waiter of no
  slot of it there (its waits on it do not run there), but is not decided on a slot there
  that completes, receives TMA bytes and no role waits on (a missing wait, or waits the
  role skips there by design), and counts one whose wait comes before its bounds as a
  waiter of every slot. So a role whose waits run only in some CTAs (TLX's
  per-rank roles) or on the stages of a counted loop is no static waiter of the other
  slots (`tests/ptx/test_sync.py` `CountedWhiles`, `tests/ptx/test_mem.py`,
  `tests/lean/wait_reach` `gate`, `early`, `third`).
- KIR change 37, remainders: a wait's slot bound also uses the PTX translation's bounds of
  LLVM's signed remainders by a constant (by a power of two in (-2^k, 2^k) for any
  dividend; by another constant through a mul.hi magic number, in [0, d) for a dividend
  >= 0), through the constant shifts and divisions around them; a counter without bounds
  is taken nonnegative (at most 2^30) where that bounds the index (or bounds it
  narrower), checked by a KIR
  `assume` before the wait (`tests/ptx/test_sync.py` `Remainders`, `tests/ptx/test_mem.py`).
- KIR change 37, offsets beside counters: in a `while` whose latch steps a byte offset p by
  k s and a counter i by s with p = k i + c0 on entry (LLVM's strength reduction), a wait's
  index reads p as k i + c0, and a quotient by 2^k of a sum with factors that are multiples
  of 2^k is the reduced sum where that fits in 32 bits, in which x minus 2^m times LLVM's
  truncated quotient of x by 2^m is x's remainder: `(p - 16 trunc(i / 2)) / 8` with p = 8 i
  is in [0, 1] for i >= 0 (assumed). Before, such a wait had no bound, so P0-2 counted its
  role as a waiter of every slot (`tests/ptx/test_sync.py` `SteppingTogether`,
  `tests/ptx/test_mem.py` `test_wait_reach_through_an_offset_beside_its_counter`).
- KIR changes 14 (the P0-6 KIR: top-level `nbar`, events `named_bar`, `nb_open`,
  `nb_rep`), 15 (P1-2: top-level `p1` and `cta_threads`, events `bulk_store`,
  `bulk_commit`, `bulk_wait`, `smem_write`, `tmap_write`), 16 (the statement
  `assume`, a model assumption: false on an input, its role stops there and the input
  is undecided) and 19 (`bulk_store` `misses`: the byte runs a store source without
  static bounds must miss on each input, checked by P1-2 alone, U5 where it meets one).
- The PTX translation reads 8- and 16-bit integer metadata loads (the low bits of the recorded
  element, extended as the load type says; before, their values were data), and binds a value
  computed in 8- or 16-bit registers by a `let` at its instruction like any other value
  (before, such values were copied into every expression that read them).
- Lazy lets (KIR change 42): a `let` with `"lazy": true` takes effect at the first read of
  its variable, evaluated with the values its variables had at the `let`; its events and
  failures happen at that read, and one never read has no effect. The PTX translation binds
  a value evaluated only inside select arms (a predicated result, a `selp` operand) that an
  instruction computed, or that its roots share, once by such a `let`, instead of copying
  it into every expression that reads it. `addr` marks and the address copies of lazy
  `let`s are made per role (one name in two roles is two variables).
- Lazy lets and `metadata_written` tensors (KIR changes 41 and 42): the metadata elements
  a lazy `let`'s loads read count from its first read, as an inline expression's, not at
  the `let`. Before, a lazy `let` never read still recorded them, so the KIR change 41
  check could stop an input at its limit (UNDECIDED) where the load inlined there would
  not (`tests/lean/lazy` `lazy_meta_written` and its inline twin, which give the same
  verdicts).
- P0-6 witness run (KIR change 23): where an `nb_open` is certain but for a repeated
  region around it, the barrier pass also writes a witness KIR (`.nbw.json`), one
  execution of the model in which claims take their turn in the representative
  schedule, spins take the one stored value their test accepts (events `gtake`,
  `gdirty`, `unknown`; `nbar.witness`), so the region becomes exact control; Lean
  schedules the run's takes, claims and named barriers and its certain `nb_open`s that
  schedule reaches decide the P0-6 KIR's undecided inputs as FAILs.
  `lkv.py` reports P0-6 with the P0 specs (report.json `variants_nb`,
  `nb_not_checked`; report.md "P0-6 under the warp-ahead reading" and "P0-6 barrier
  sites not counted") and each P1 spec in a section of its own; `--p1-strict` and
  `--no-p1` apply to both P1 specs.
- The PTX translation (the default of both families; `--frontend legacy` translates the
  TTGIR or the CuTe DSL MLIR; `$LKV_FRONTEND` sets the translation of every run without
  `--frontend`) makes both frontends
  translate the kernel's PTX instead of their IR, with one shared core (`frontend/ptx/`)
  and one PTX op table (references/frontend_ptx.md, ir_ops_ptx.md), into KIR with `ir`
  `"ptx"`: global and metadata accesses, mbarriers, TMA and bulk copies (packed sub-byte
  formats too), tcgen05 commits, CLC (TLX, also in clusters), clusters and 2-CTA kernels
  of both families (a preferred cluster geometry as a second, all-preferred KIR, for
  P0-6 and P1-2 too; its P0 and P1-2 KIRs are refused with CLC, and all three where the
  launches break a rule CUDA states for the preferred dims) and one P1 pass deciding
  P1-1 and P1-2 in one P1 KIR per variant, where one spec's refusal leaves the other's
  verdict (TMEM addresses absolute or relative to the allocation, as Triton reads it
  back from `tcgen05.alloc`'s slot; a store several lanes of a warp execute, as a CuTe
  TMA store, one store per lane; swizzled shared-memory addresses; the shared image of
  packed sub-byte TMA; a multicast TMA load's landing in each CTA of its constant mask;
  a store source without static bounds checked on each input, by P1-2 alone, against the
  shared bytes written outside the events and the writes under a data predicate:
  `bulk_store` `misses`, KIR change 19, undecided where a store meets them). The
  frontends' report.json `p1` is a list with one entry per P1
  outcome. Refusals name the PTX instruction, its source line and its PTX line.
  report.json `translation` and a line of report.md name the translation of a run. With
  CuTe DSL 4.4.2 the source locations are best effort, as report.json `loc_quality` and
  report.md say.
- PTX translation: a TMA or bulk copy that several lanes of a warp may execute follows
  the issuing rules measured on Blackwell hardware for each PTX compiler the frontends
  use (`tests/ptx/test_gpu_tma_issue.py`): loads and reduces once per lane with that
  lane's operands, TMA stores once per distinct (descriptor, coordinates, shared source)
  and bulk stores once per distinct (global address, shared source) in each warp, the
  cache policy not part of the key. It is translated only if the kernel's compiler (CuTe:
  its cubin's `.note.nv.tkinfo`; TTGIR: the `ptxas` the dump now records in every
  LaunchRecord) is one of `frontend/ptx/tma.py` `ISSUE_PTXAS` and the kernel targets
  sm_100 or sm_103 (`ISSUE_TARGETS`, measured on a GB200 and a GB300), else refused.
  A store whose copies would depend on the lane `elect.sync` picks is refused, as a load
  or reduce is.
- PTX translation, coverage: `ld`/`st`/`atom`/`red` with any memory ordering, scope,
  `.volatile` or cache operator (the model has no weak memory, but the value of a strong
  load, `.volatile`, `.relaxed` or `.acquire`, or of a `.cv` one is Data, never a
  metadata read: another thread may write it), generic and vector atomics, shared-memory
  atomics (`atom`/`red.shared`: no event, Data results), `red.async.global`; `cvta`
  between the shared or local windows and generic addresses; thread-local memory
  (`__local_depot`); integer `abs`, `mad.hi`, `.relu`, `bfind`, `dp2a`, `add`/`sub.sat`,
  `mul24`, `sad`, packed `.s16x2`/`.u16x2`, the `prmt` modes, saturating `cvt`, the
  carry and borrow chains (`add.cc`, `addc`, `sub.cc`, `subc`, `mad*.cc`) and 16- and
  64-bit `mul.hi` (a division by a constant as `udiv`); `redux.sync`, `barrier.red` and
  `bar.red`; `.add.noftz` bulk reduces; CLC `get_first_ctaid::{x,y,z}`; `createpolicy`
  and `mma.sync` (drops); Triton's `tl.device_assert` (`st.param::func`, a `trap` ending
  its block); the Triton warp-specialize dispatch as a compare chain (at most 3 worker
  states) and with a state table of vector immediates; in-kernel descriptors without a
  rank (1-D) or zeroed through a register known to be 0; `mbarrier.inval` that ends a
  private synchronous cycle (the cycle is removed). An integer `cvt` into a wider
  register now extends a signed type by its sign, and bits that `brev`, `bfi`, `prmt`,
  `shf`, ballots, lane masks or register packing move into the sign bit are no longer
  reported as address wraps (P0-1). Refused: a shared write that may overlap an open
  tensormap staging buffer before its copy (also under a data predicate), a
  `tensormap.replace` in global memory, a generic shared write or a shared atomic in a
  TLX warp-specialized kernel, a carry-flag instruction under a predicate, an
  `mbarrier.inval` outside such a cycle; an explicit `.global` access through a shared
  address is an error.
- PTX translation, more forms translated (each was refused): Triton's direct
  warp-specialize dispatch (`tlx.async_tasks(exclusive=True)`: no state bytes, roles
  `default` and `partition<k>` by first warp); a `brx.idx` jump table that is no
  dispatch, as a compare chain whose index must be provably in range (in the P0-6
  barrier pass too); values the default passes to the partitions through shared memory
  (warp-specialize captures, forwarded only where every thread of the default stores
  them and no shared write may overwrite them);
  `ld.param` through a select of parameter addresses, and global accesses through a
  select of two tensors; TMA loads through TLX in-kernel descriptors; `st.async`,
  `red.async` and the `shared::cluster` bulk reduce into another CTA of the cluster;
  mbarrier addresses through an induction variable or a select between two arrays;
  work fields LLVM hoists out of the work loop.
- A CuTe launch with a preferred cluster (both CuTe translations) and a TLX/Triton
  launch whose function's required cluster (`cuFuncSetAttribute`) differs from its
  cluster dims (both TTGIR translations) are refused: the geometry LKV would check may
  not be the one the hardware runs (their P0-6 KIRs too). The legacy TTGIR translation
  refuses a launch with a preferred cluster: it checks one geometry.
- CuTe dump: the LaunchRecord address candidates of a launch whose TVM-FFI environment
  stream is not the jit function's last parameter are no longer shifted by one
  parameter.
- CuTe frontend: `addr` marks follow the `let`s of one role only (each role numbers its
  variables independently), so a value that bounds a loop in one role is no longer
  marked as an address because another role's variable of the same name reaches one
  (false P0-1 wraps). The CPU device stand-in reports `shared_memory_per_block_optin`.
- Both frontends: an input counts as rejected by the host only if the exception comes
  from a `raise` or `assert` statement of the kernel's sources or from a torch check they
  call; any other exception at a source line (a failing builtin, a device property the
  CPU stand-in lacks, also in an assert's condition or a raise's message) fails the dump
  instead of silently dropping the input.
- `lkv.py check` refuses two KIR files of one name (one would overwrite the other's Lean
  file and verdicts). `scripts/build_lean.sh` builds into one directory per `lean/`
  sources and toolchain (its staleness check compares modification times only).
- P0-2/P0-4: the phase ledger must reach a fixpoint: a round that changes neither the
  phase bounds, any wait's classification nor the lockstep contents. A cluster whose
  ledger does not converge (also a 2-cycle) is no longer judged by its last round, whose
  verdict could depend on the parity of an unrelated role's trip count: P0-2 and P0-4
  list one `not decided` line for it and are UNDECIDED unless another cluster has a
  certain counterexample; P1-1's F1 pairs there are not certain either
  (`tests/lean/ledger_cycle`, `ledger_confirm`, `p1/ledger_cycle`).
- P0-4: transaction bytes that another CTA of the cluster lands on a slot (the other CTA
  of a cta_group::2 pair loading into the leader's barrier, a multicast destination, a
  DSMEM copy) are attributed by that role's issue order: each landing goes to the first
  phase it can complete (one after the highest phase of the slot that surely completed
  before it is issued), no longer to a fixed byte share per phase. A 2-CTA pipeline whose
  first phase also carries a prologue load (per-phase peer bytes 49152, 16384, 16384, ...)
  was a certain FAIL with 3 or more phases on a slot; it now PASSes when every phase
  balances. A failure is certain when a phase lacks bytes, the totals differ or a landing
  can only land in a phase nobody waits for; when only the lower bounds fail (a phase
  receives more bytes than it expects while the totals match), P0-4 is UNDECIDED with a
  `not decided` line (`tests/lean/cluster_pair_prologue`). So are copies ordered after the
  phases before them only by a named barrier, which P0 does not model (e.g. a relay warp
  exchanging DSMEM copies with its peer CTA), or only by transaction bytes (a multicast
  pipeline over more than 2 CTAs), which the byte share used to PASS. "Surely completed"
  uses the precise needs of P1-1, so a multicast pipeline over 2 CTAs, whose empty slots
  two consumers release, PASSes (`tests/lean/cluster_multicast_pipeline`). With several
  fitting arrival share assignments, a slot is not decided as soon as one of them fails
  only through the lower bounds, and lists no transaction line as certain
  (`tests/lean/cluster_lander_shares`).
- P0-4, another CTA's landings: a wait for phase k returns only after the loads and
  landings that bring the expect_tx bytes surely preceding phase k's completion were
  issued, counting only loads the wait's own return does not surely precede
  (`lean/KV/Spec/Ledger.lean`, "Bytes carry order"; the landers' floors only). TLX CLC
  in 2-CTA clusters (each try_cancel response multicast into the other CTA) and
  cta_group::2 pipelines whose empty slot a second role also releases now PASS where
  P0-4 was UNDECIDED (`tests/lean/cluster_clc_response`, `cluster_pair_two_release`).
- A negative `expect_tx` or `complete_tx` byte count is an evaluation error (`unexpected`):
  PTX transaction counts are unsigned, and P0-4's attribution by issue order needs them
  non-negative (`tests/lean/cluster_dsmem_relay` `negative_bytes`).
- P0-2: on a barrier array that some role's code initializes, each slot a CTA uses needs
  exactly one executed `bar_init` there; a slot used without one or initialized twice is
  a malformed barrier (references/kir.md change 13; `tests/lean/bar_init_once`).
- CuTe frontend: `shfl.sync`, `vote.sync` and `make_warp_uniform` on the slice need every
  lane of each warp that reaches them, as `elect.sync` does (a full-mask collective
  executed by part of a warp is undefined in PTX).
- TTGIR frontend: two mbarrier arrays, or two in-kernel descriptors, printed with one SSA
  name in sibling regions are refused instead of merged into one KIR name.
- TTGIR frontend: `tt.approx_divf` (a float division newer Triton builds emit) is float
  math like `tt.precise_divf`, dropped and kept off the slice.
- TTGIR frontend: SSA values that print with one name (MLIR's printer numbers sibling
  regions alike: an `scf.while`'s before and after regions, the branches of an `scf.if`,
  consecutive loop bodies) share a KIR variable only where that is exact
  (`frontend/ttgir/var_names.py`); otherwise the later one is named `<name>@<TTGIR line>`.
  Such a pair of different widths was a KIR contract error ("assignment changes the width
  of ..."). KIR with no such pair is unchanged.
- TTGIR frontend: an `scf.while` that carries no values (printed `scf.while : () -> () {`,
  e.g. a spin loop on a flag) is parsed; it was a parse error.
- TTGIR dump: `torch.cuda.current_stream()` answers device 0's default stream (handle 0),
  the stream of every launch of the CPU run; any other use of the stream API still fails
  the dump.
- TTGIR dump: `with torch.cuda.device(device):` is a no-op for device 0 (and its CPU
  stand-in); another device fails the dump.
- TTGIR dump: `kernel.warmup(...)` returns the compiled kernel (with a stand-in function
  handle) instead of None, still without counting as a launch, and host code may set the
  required cluster dims of that kernel through `cuFuncSetAttribute` of
  `ctypes.CDLL("libcuda.so.1")` or `ctypes.cdll.LoadLibrary("libcuda.so.1")` (other
  driver calls and attributes fail the dump): later launches of the kernel record them in
  their LaunchRecord, `attrs.func_attributes` (`{"required_cluster": [x, y, z]}`). A
  launch of a kernel whose handle the host loaded without setting an attribute that way
  fails the dump.
- PTX translation: a TLX work field the compiler folded away in a role (no register
  holds its value there) is refused only in a role that accesses a tensor whose segments
  it names, the only accesses whose check reads it; elsewhere it is -1.
- Docs: CuTe DSL 4.4.2 compiles with the PTX compiler it embeds (12.9.83), not CUDA
  13.0's ptxas; a TMA reduce is once per warp only behind the DSL's `elect.sync`.
- PTX translation: a TLX/Triton warp-specialize dispatch whose default may run no round
  (it decides once whether to store the state table or only the exit state before one
  fork barrier, e.g. an early exit when no work is left) is translated: each worker's
  region runs under the default's decision, which must be a value of the launch
  (frontend_ptx.md). It was refused ("the fork barriers ... depend on the path").
- PTX translation: a warp-specialize capture the default stores in a branch on a
  uniform runtime condition or in a loop is no longer forwarded to the workers as if it
  always ran (it may not); the workers' loads of it are data.
- Lean: one evaluation per input. emit_lean.py writes one `#lkv_check kernel <input>
  <spec>...` per input (lean/KV/Command.lean): the compiled evaluator runs the input once,
  prints the report and proves, per spec, `KV.Holds` or its negation from that one run,
  with the trust of `native_decide` (which evaluates its decision the same way); before,
  each spec's `native_decide` theorem evaluated the input again. `emit_lean.py
  --legacy-theorems` keeps the earlier form and lkv.py reads both (THEOREM lines, or
  refuted theorems). A spec's decision runs only that spec (`SpecId.holdsB`), the signed
  overflow test of `wraps` uses the sign rule instead of big integers, and the heartbeat
  limit is lifted for large KIRs. Verdicts are unchanged.
- Lean: faster evaluation, same verdicts and reports. `BitVec` operations without a
  big-number power per operation (`lean/KV/BV.lean`, each proved equal to the core one),
  lane loops without per-lane state, one computation of the analyses the report and the
  decisions share (barrier and P1 ledgers, P0-1's, P0-3's and P0-5's decisions, P0-6's
  and P0-7's analyses; `checkAll_snd` is a proof), and parallel Lean tasks for independent
  CTAs (with sync tensors, the CTAs of each pass), cluster ledgers and P0-1's per-CTA checks
  (`LKV_LEAN_THREADS`; lkv.py: its CPUs divided by `--jobs`, at least 2).
  `tests/lean/run_all.sh` checks the lane loops against the loops they replace
  (`tests/lean/fast_paths.lean`) and, on every fixture input, the evaluation against the
  sequential one with those loops (`lean/KV/SelfCheck.lean`, `emit_lean.py --selfcheck`);
  `lean/KV/Profile.lean` (`emit_lean.py --profile`) times the phases of an evaluation.
- emit_lean.py writes an Expr or TExpr whose Lean text is longer than 256 characters once,
  as a definition `sx<n>` used at every place it recurs (a large repeated subterm is
  elaborated once; the values, and so the verdicts, are the same).
- Lean reads a KIR's kernel and inputs from data files instead of elaborating them as Lean
  terms: emit_lean.py (with `-o`, and lkv.py) writes `<variant>.kernel.lkvd` and one
  `<variant>.input<i>.lkvd` per input (`frontend/emit_data.py`: a string table, the
  expression nodes in tables, each distinct node once, then the fields), and the Lean file
  defines `kernel := lkv_kernel% "..."` and each input `:= lkv_input% "..."`, which read the
  file, check that it decodes and elaborate to `KV.Load.kernel "<its text>"`
  (`KV.Load.input`; `lean/KV/Load.lean`, a total decoder). The theorems are about the
  decoded values, the compiled evaluation decodes the same literal, and loading grows
  linearly with the KIR: a KIR whose inputs hold 190M metadata values (755 MB of JSON) loads
  in seconds; elaborating its 1.4 GB of Lean terms had not finished after hours. Verdicts and
  reports are unchanged. `emit_lean.py --text` writes the Lean-terms form;
  `tests/lean/load_roundtrip.py` (run_all.sh) checks on every fixture that both forms give
  the same values, and that malformed data is rejected.
- The barrier ledger is faster, with the same ledgers: a wait's return cuts are computed from
  tables of what does not depend on the cuts (the bytes each wait's phase needs, the cuts of
  its own return), once per ledger instead of at every probe (`returnCutsWith`); the arrivals
  that may precede a wait that repeats a parity come from least-fixpoint cuts grown position by
  position per role (`mayPrecedeCuts`), the exact early-exit value only for a stale wait's
  line; completions are looked up per role and slot (`completedInIx`); the waits, slots and
  closures of a round run in parallel tasks. The self-check compares every cluster's P0 and P1
  ledgers with the ledger of the reference helpers (`ledger` with `ref`).
- `lkv.py` writes one Lean file per case input of a KIR of at least 64 KiB
  (`<variant>.in<i>.lean`, reading the KIR's data files), run in parallel within `--jobs` Lean
  processes in all; a smaller KIR, or one with one input, keeps `<variant>.lean` (a Lean
  process costs about 0.4 s to start). `--lean-files input|kir` writes one file per input or
  per KIR for all. Results are the same; a variant's Lean seconds are its files' sum, and a
  Lean error or timeout of one of its files is the variant's.
- Smaller traces, the same values: an event that repeats the trace's last `landTx`, `arrive`,
  `expectTx` or `wait` at the same loc and work item shares its object (`pushShared`,
  `pushShared_eq`; e.g. a `complete_tx` per thread of a warp group), and a global access keeps
  its lanes' offsets as arithmetic runs (`lean/KV/Offs.lean`: `Offs.ofArray` cuts them
  greedily, `Offs.toList` gives them back in lane order, `toList_ofArray`; P0-1 and P0-3 read
  them through `toList`, `∈` and `Offs.all`).
- The barrier ledger scales to clusters with hundreds of thousands of waits, with the same
  ledgers: each role's waits get their return cuts in one chain in descending position, each
  from the greatest fixpoint of the next one (the fixpoint grows with the position), with a
  worklist that repeats only the steps of the slot groups whose cuts changed
  (`returnCutsChain`); the scan of a lander's slot for missing bytes bisects for the waits
  where the cuts bind and reads the others from a table (`groupStep`); the landings of a role
  between which it has no wait or arrive event share one closure and one floor. The
  self-check's reference ledger uses the plain computations (`ledger` with `ref`).
- The barrier ledger keeps a lander's equal landings in a row as one record (`TxRec.count`,
  Ledger.lean "Landing runs": a loop's per-thread `complete_tx`, e.g. 128 landings of 16 bytes
  per `st.async` of a warp group), with the same ledgers: one floor and one phase per run, the
  bytes landed before a cut counted landing by landing (`TxIndex.landed`), the candidate phases
  taking a run's landings one by one (`roundPuts`, which may split it, `RoleSlot.splitTx`);
  every other role keeps one record per event. Completions up to a prefix come from prefix
  maxima (`UpToIndex`). The self-check compares the ledgers, runs expanded, and the candidate
  phases with the ledger without runs; `tests/lean/cluster_landing_runs` has runs, landings that
  form none (alternating slots or sizes, a predicated half of the threads) and a run the
  candidate phases split.
- P1 at scale, the same pairs and reports: P1-1's window search keeps its runs per CTA set too
  and skips the runs of CTAs an access does not share, and packs each classified pair as one
  `Nat` (`TmemReuse.Pairs`; a backward-attention kernel's P1 KIR has 81M pairs per cluster,
  mostly N1 notes); the pair lines group through a hash map (`groupPairsWith`); P1-3's
  landing waits get their cuts from below per role in one least-fixpoint chain
  (`returnCutsLeastChain`), the clusters' contexts in parallel. The self-check compares the
  landing waits with one `returnCutsLeast` per wait (`withShown` with `ref`). P1-3's pair
  search keeps a role's generic accesses to a symbol per block of the bytes they touch and
  reads only the blocks of the async access's own bytes, and keeps their indices, positions
  and byte hulls in arrays of scalars (the same kernel has 15M generic accesses per cluster
  against 27K async ones).
- Lean: P0-1's decision computes a tensor's span and the work item's segment once per
  access instead of once per lane (`Bounds.eventOkB_eq`); P1-1's and P1-2's pair
  searches run per CTA or cluster in parallel and serve the decision and the report alike
  (`TmemReuse.holdsB_eq`, `StoreReuse.holdsOnB_eq`). The self-check also compares every
  spec's report lines with the ones computed from scratch. Same verdicts and reports.
- Lean: P0-3 is decided over intervals of offsets (`Coverage.okIv`, lean/KV/Ivs.lean), proved
  to decide the per-element definition `Coverage.Ok`, which stays the spec (`okIv_eq`): each
  output's intended region as canonical intervals, the offsets its plain stores write as
  intervals (lane runs, TMA boxes), which, sorted, must merge into the intended ones with no
  two overlapping; an output that part stores write (KIR change 48) per element, on its own.
  The report's lines (holes, elements written twice, writes outside the intended region) come
  from the same intervals; the per-element computation is the self-check's reference. Cost
  grows with the intervals, not with the elements of an output. Same verdicts and reports.
- Lean: P1-1's pair search (`TmemReuse.pairs`) tries, per column group, only the accesses of
  each run of one role, warp and kind that lie between two bounds found by binary search
  (those completing before the later access, those before which it completes, and for two
  warps of a role those a bar.sync orders), as P1-2's cursor search does, instead of every
  pair of the group; it skips the ld/st of the later access's own warp. Same pairs, in the
  same order: the self-check compares it, and P1-2's cursor search, with the all-pairs
  searches (`KV.SelfCheck.tmemPairsRef`, `storePairsRef`, compiled into libKV) on every
  cluster of every P1 fixture input; `p1/ldst_runs` and `p1/cross_warp_mbar` pin the run
  keys, `p1/s2t_drain_scale` (14000 accesses) its cost. A P1 KIR with 40000 to 73000 TMEM
  accesses per cluster, most of them mma of one warp, checks in a quarter of the time.
- TTGIR to_kir: the P0, P0-6 and P1-2 translations of every specialization and cluster
  geometry are tasks of one fork pool, up to `--jobs` processes (one KIR each; `lkv.py
  run --jobs`), so the specializations of a kernel translate in parallel; each process
  sends back only its log line's contents. The three passes check the same geometries,
  decided before anything is translated (`to_kir.geometries`): the P0 pass also
  translates the all-preferred geometry where the regular P0 KIR fails (its own line,
  `<spec>@cluster<dims>`, or the refused `<spec>@cluster`), and a launch whose function's
  required cluster differs from its cluster dims refuses each geometry's P0 KIR, as it
  did the P0-6 and P1-2 ones. Each translation parses its PTX once. KIRs and verdicts
  are unchanged; the log lines come in task order.
- CuTe PTX translation: a TVM-FFI launch's values bind past its environment stream
  wherever the jit function has it (the dump marks the stream's compile parameter,
  `env_stream`; the binding refused the FA4 backward and forward kernels whose stream
  sits mid-parameters), and a host-computed pointer inside the one tensor it is computed
  from (a view at a per-launch element offset, e.g. the scale columns of a combined
  quantized buffer) names that tensor with its offset as a KIR param (an access through
  it was refused). Variants translated before translate as before.
- CuTe to_kir: the P0, P0-6 and P1 translations of the variants run in up to `--jobs`
  forked processes (`lkv_cute to_kir --jobs`, `lkv.py run --jobs`), and `lkv.py run` runs
  the CuTe dump and to_kir as two steps, as for TLX/Triton (`logs/dump.log`,
  `logs/to_kir.log`; `lkv_cute run` still does both in one process, its passes one after
  another). The PTX assembly rerolls LLVM's unrolled blocks from per-statement keys
  computed once. KIRs and verdicts are unchanged.
- TTGIR to_kir: the P1-2 pass of a kernel without a bulk store is `not_applicable` as
  soon as its PTX is parsed, also where its translation would fail (that was a P1-2
  `refused` or `error`). `lkv.py run --no-p1` makes the frontends skip their P1 pass
  (`LKV_P1=0` for the TTGIR to_kir, `--no-p1` for the CuTe binary) and sets `LKV_P1=1`
  otherwise: an `LKV_P1=0` in the shell made every TLX/Triton P1-2 an ERROR.
- P0-6 (both frontends): the metadata tensors of the barrier pass are chosen before it
  runs, with its write set (`nbar.writes`), so it runs once per P0-6 KIR, on the PTX
  parsed once; it ran again for each tensor the input checks rejected. KIRs are
  unchanged.
- TTGIR to_kir writes `report.json` next to dump.json: one entry per variant (also each
  cluster geometry) with the inputs of its specialization and its P0, P0-6 and P1-2
  results, as the CuTe frontend's `kir/report.json`, and `lkv.py` reads both frontends'
  alike instead of to_kir's log lines (which stay, for humans). It is written before the
  first task, every result still to come an error, and again with each line, so a to_kir
  that stops leaves the results it logged (a stop failed the whole run, unless a P0 KIR
  had failed, and could leave a geometry's P1-2 neither checked nor listed); no
  `report.json` is a pipeline error.
- PTX translation: `tcgen05.mma`'s `.collector::a::{fill,use,lastuse,discard}` (where the
  tensor core keeps A between MMAs) has the row of the MMA without it; today's Triton
  writes `fill`/`lastuse` pairs, which the op table refused (every PTX variant of such a
  kernel an ERROR). `use` and `lastuse` read the copy of A an earlier `fill` kept: P1-1
  takes them as reads of A's operand (more reads than the hardware makes).
- P1-1: a conflicting cross-role pair unordered even under the lockstep reading, one of
  whose accesses follows a wait the P1 ledger finds blocked in its role, is undecided
  (U2), as P1-2's U4, no longer a certain FAIL (F1): in the lockstep model that access
  never runs (P0-2 reports the hang), so the pair may never run. Its line names that
  access; the U2 lines follow the U1 lines under one `not decided on this input` head
  line that counts both, and the summary's P1-1 part adds `M unordered after a blocked
  wait` where M > 0 (`tests/lean/p1/hang_vacuous`, `lockstep_only` `credit_and_blocked`;
  `partial_sync` `credit_one` and `hang_vacuous` `blocked`, FAIL before, are UNDECIDED).
- P1-1 and P1-2: a named barrier whose count changes per phase in a pattern every
  participant follows orders like one of one count (chunk-exact, `NamedSlot.chunkExact`):
  each participant's events on the id are chunks of bar.arrives and one bar.sync of one
  count, as many in every participant, chunk j of one count in all of them, which their
  threads make, and no chunk of the CTA's thread count (`cta_threads`), so phase j is
  exactly the chunks j. E.g. CuTe's epilogue, `bar.sync id, 128` of four warps, then
  `bar.arrive id, 160` of the storing warp and `bar.sync id, 160` of the four, made
  every F pair of its cluster undecided; only an id used with two counts in no such
  pattern does now (its `not decided` line says so, and the summary lists only such ids
  as inconsistent) (`tests/lean/p1/named_chunks`, `tests/lean/p1_2/epilogue`,
  `epilogue_idle`).
- P1-2: an mbarrier arrival shows that every thread of its role passed what precedes it
  (`all`) where every thread of the role issues each of its arrives (`threads_per_issue`
  warps x 32, no `per_warp` arrive) and the phase needs every arrival of the role that
  may precede the wait's return; before, it showed only that some thread did. In its P1
  KIRs the CuTe PTX translation sets `threads_per_issue` to the gcd of the threads that
  issue a role's arrives, not of its arrivals (an elected lane's arrive with count 32 gave
  32 for a one-warp role; kir.md change 5); arrival totals and the P0 and P0-6 KIRs are
  unchanged (`tests/lean/p1_2/every_lane`, `every_lane_mixed`; `tests/ptx/test_bulk.py`
  `ThreadsPerIssue`).
- P1-2, KIR change 20: the P1-2 pass keeps a `bar.warp.sync` or `elect.sync` with the
  constant full member mask that every lane of every warp of its role executes, not under
  a data predicate, as a `warp_sync` event (no fields; only in a P1 KIR whose `p1` names
  P1-2; the P0 KIR still drops `bar.warp.sync`), and drops those of a role left with no
  store and no write. P1-2 orders by it the lanes of a warp: a store's completing wait
  before a later write of the store's warp, a write (a landing: its issue) before a later
  store of its warp; and it takes the warp syncs of a one-warp role as an exact named
  barrier of that role, so an elected lane's arrive after `elect.sync` shows that every
  lane passed what precedes it. That reads the PTX ISA's `.sync` qualifier as an order
  (only `bar.warp.sync` is documented to order memory too). Such pairs were undecided
  (U2, U1); a pair that only a warp-synchronizing instruction the KIR does not keep
  (`shfl.sync`, `vote.sync`, ...) might order stays U2 (`tests/lean/p1_2/warp_syncs`,
  `same_thread` `lane0_sync_lane5`; `tests/ptx/test_bulk.py` `WarpSync`;
  `tests/lean/kir_negative.py`).
- TLX/Triton dump, host patches 15 and 16 (frontend_ttgir.md): host code that encodes a
  CUtensorMap itself (`ctypes.CDLL("libcuda.so.1").cuTensorMapEncodeTiled`) gets a stand-in
  that checks the twelve arguments against cuda.h's documented requirements (any other
  argument fails the dump), records the encoding and writes a 128-byte blob naming the
  record; a one-program launch whose compiled TTGIR is exactly a 1-D copy between its two
  pointer parameters and whose source bytes are a recorded blob no launch wrote runs on the
  CPU (dump.json `cpu_copies`), and a launch argument holding a recorded blob carries the
  record (LaunchRecord parameter `tensormap`). Before, such a dump failed (the libcuda
  stand-in had only `cuFuncSetAttribute`) (`tests/ttgir/test_tensormaps.py`,
  `tests/ttgir/test_ptx_capture.py` `test_host_encoded_tensormap`).
- PTX translation, KIR change 21: a TMA load or prefetch through a pointer parameter
  holding a host-encoded tensormap (`tl._experimental_reinterpret_tensor_descriptor`),
  where no in-kernel descriptor of the role is at that address and the kernel writes no
  global memory through the parameter or at an address of unknown origin, is a host
  descriptor `<param>.tmap`, valued per launch from the record, its KIR `origin` the
  parameter and the encoding line; to_kir checks its extents against the storage its
  global address lies in at the launch (a live one) and refuses one an earlier skipped
  launch may have written or that lies in a written tensor's storage; packed formats
  and misaligned tensormaps are refused (`tests/ptx/test_tma.py` `GlobalTensormap`,
  `tests/ttgir/test_tensormaps.py` `GlobalTensormapCheck`).
- PTX translation, KIR change 22: handoff rings. A uniform 32-bit store at a dynamic
  offset with static bounds (a queue indexed by a loop counter modulo its length) makes a
  ring channel of words; its puts and gets carry the element `index`, a get after a KIR
  `assume` that its index is an element; Lean keys a ring's values and arrive records by
  element, so a put of one element needs no order with a read of another. Basic induction
  variables (one `add r, r, imm` per loop, every back edge checked) bound those offsets,
  with two of one loop related and LLVM's truncated remainders, and also P1-2's objects
  written outside the events (CLC responses in a ring a strength-reduced pointer indexes,
  which were refused) (`tests/ptx/test_handoffs.py`, `tests/ptx/test_interp.py`
  `InductionBounds`, `tests/ptx/test_bulk.py` `ClcResponseRing`,
  `tests/lean/handoff_ring`).
- P1-1: with a 512-column allocation (address 0) absolute TMEM addresses may mix with
  addresses relative to the allocation (was R3) (`tests/ptx/test_tmem.py`).
- PTX op table: `tcgen05.ld.red` (sm_103: the load's event, its reduction register Data)
  and `cp.async.bulk.prefetch.L2.global` (drop). A case's optional `target` (`sm_100` or
  `sm_103`) is the default of `--target` for the dump, `lkv.py run` and run_cases.py
  (`tests/e2e/test_e2e.py` `test_case_target`).
- P0-2/P0-4: what may precede a repeated parity's wait (`arrivalsMayPrecede`) is a least
  fixpoint: every other role runs from its start past each wait whose phase bound the
  arrivals so far can complete. The greatest fixpoint before (cuts lowered from the
  traces' ends) let two roles justify each other's later arrivals: a consumer that waits
  twice on one phase, while the producer's next arrive needs the release of both
  consumers, was stale (P0-4 FAIL) because the other consumer's next release, which needs
  that very next arrive, counted as possibly before the second wait. Such a re-check is
  now proved (`tests/lean/double_wait`).
- P1-3 "async-proxy shared-memory accesses ordered", KIR change 24: a new P1 spec,
  decided on the P1 KIR of every variant with an async-proxy access of shared memory (a
  TMA or bulk copy into it, a bulk store, a CLC response) in the PTX translation of both
  families. Every generic-proxy access of shared memory and every async-proxy access of
  overlapping bytes, one a write, must be ordered: the landing complete before the generic
  access (P1-2's landing test through the mbarrier's bytes), or the generic access before
  the async one is issued with a bi-directional `fence.proxy.async` of the right scope on
  a happens-before path between them (PTX ISA, "Proxies"). FAIL F1 (unfenced) and F2 (a
  landing whose load the KIR names and a generic access unordered both ways; one whose load
  it does not name is undecided, U3: its completion is not modeled); undecided U1-U4. In a
  P1 KIR every message of a Triton TMA block now lands naming the block's mbarrier slot,
  and the block's one `tma_load` follows the last of them, so P1-2's landing test reaches
  every message (a later message named no slot before: P1-2 left a pair with it undecided,
  U3). A generic write before a bulk store needs the fence, the other store pairs stay P1-2's. New KIR events
  `smem_read` (generic reads: `ld.shared`, `ldmatrix`, generic `ld` of a shared address)
  and `proxy_fence`, and fields `smem_write` `proxy` (an async-proxy landing; a multicast
  landing may name its destination CTA's slot), `arrive` `every` (every thread of the role
  passed what precedes the arrive: every thread issues it, or one lane per warp right
  after a warp sync), `smem_write` `misses` (as a `bulk_store`'s: the bytes accessed
  outside the events that an async-proxy landing without static bounds must not meet; P1-3
  also reads a store's, undecided, U5, where an access meets a run). P1-2 shares its happens-before (`StoreReuse.Core`) and keeps its
  verdicts (every P1-2 fixture's output unchanged). Not covered: the shared-memory
  operands of `tcgen05.mma`, `tcgen05.cp` and `wgmma`. The pair search looks, per async
  access and role, only at the window between the last fence of every thread of the role
  before the access's issue and the point from which the access is ordered (about one tile),
  checked against an all-pairs reference. `lkv.py` reports P1-3 in a section
  of its own (report.json `totals_p1["P1-3"]`); `--p1-strict` and `--no-p1` apply to it;
  the legacy translations do not check it (`tests/lean/p1_3`, `tests/ptx/test_proxy.py`,
  `tests/e2e/cases/proxy_fence_tlx.json`).
- P0-2: a static waiter of a barrier array that has no event on a slot which completes and
  receives TMA bytes is a certain violation only where no role waits on that slot (the bytes
  land unobserved, which P0-4 reports too). Where another role waits on it, the barrier
  events cannot tell a missing wait from the array's slots split between roles by design
  (replicated or ping-pong consumers, each waiting on its own slots): P0-2 is undecided
  there, with a `not decided` line per static waiter and slot (`TripCount.undecided`;
  `tests/lean/split_slots`). Such kernels failed P0-2 before.
- PTX translation and Lean, KIR change 25: every barrier array carries its `place`, its
  shared-memory symbol and the byte offset of its slot 0. The translation names an mbarrier
  by the array that holds the constant part of its address, which LLVM may take from an
  adjacent array (`B[i]` addressed as `A + 8 n + 8 i`, A the n slots before B), so an index
  may leave its array: Lean now takes such an index to the slot of the array that holds its
  address (`Host.placeSlot`) and reports a kernel error only where no array holds it. A
  barrier index out of range was a kernel error before, which failed every spec of such a
  kernel although it waits on a valid mbarrier. An address whose constant part lies in no
  array (the padding between two arrays) is named nominally by an array of its symbol and
  resolved the same way (refused before), a role whose wait resolves to another array is
  that array's static waiter in the run (P0-2), and P0-4 notes each such index once per loc
  (a source index out of range looks the same in the PTX: such a kernel now fails only
  through the effects of the misdirected event, e.g. a hang) (`tests/lean/barrier_place`,
  `barrier_place_waiter`, `tests/ptx/test_sync.py` `test_index_leaving_its_array`).
- P0-4: a role whose only events on a slot are transaction landings is a lander also when it
  runs in the slot's own CTA, not only in another CTA: its bytes are attributed by its issue
  order (each landing put in the first phase it can complete, `Ledger.lean` "Landers"), with
  the same certain and undecided cases. Before, such a role's loads were "not covered by an
  earlier expect_tx of this role" and the arming role's phases lacked their bytes, a certain
  FAIL although PTX lets any role arm a slot: e.g. TLX multicast pipelines, where each CTA's
  MMA issuer arms its own slot k and the rank-k CTA's loader multicasts into slot k of every
  CTA, its own included (`tests/lean/cross_role_arming`, `cluster_multicast_arming`). The
  `not decided` line of a lander no longer says "another CTA of the cluster".
- PTX translation: a register merged at an `if`'s join in a variable (a value the branch
  computes) keeps the trailing zeros both arms' values share, as loop-carried variables do.
  Triton's software-pipelined `tl.dot` loops guard the loop with an `if` and wait on the MMA
  barrier after it, at the loop's last address or its entry address; that offset was "not
  provably a multiple of 8 bytes from its array" and the variant refused
  (`tests/ptx/test_sync.py` `test_index_after_a_guarded_loop`).
- KIR change 26, `inval`: `mbarrier.inval` of a slot of the issuing CTA, once per role. The PTX
  translation emits it for an inval of a constant slot with no runtime condition that ends no
  private synchronous cycle (those are still elided); it refused them before. The slot's
  lifetime ends there: a later event of the role on it, or a second inval, is a kernel error;
  a `bar_init` after it (a second lifetime) is a model limit. P0-4 decides the inval of a slot
  only its own role uses: each `commit_arrive` must arrive in a phase its waits observe, else
  the MMAs may complete after the inval (FAIL); another role using the slot leaves P0-4 not
  decided there. E.g. Triton's software-pipelined `tl.dot` loops: the MMA barrier is
  initialized before the loop, committed and waited per iteration, waited once more after it
  and invalidated (`tests/lean/inval_lifetime`, `tests/ptx/test_sync.py`
  `test_other_invals_are_events`).
- P0-1: the wrap of an address shift by a constant k (`shl`, or `mul` by `2^k`) is not decided,
  rather than a certain overflow, when its operand adds constants with their bits above the
  `w - k` the shift keeps clear and the next bit set, and the operand with one of them read as
  negative shifts without a wrap: LLVM writes a negative constant whose high bits no use
  demands that way (the source's `(within - 512) * 256` as `(within + 16776704) << 8`, which
  wraps for `within = 512` to the right offset 0), and the PTX cannot tell it from that
  constant as written. A plain constant, a shift that wraps either way, or one lane that does
  stays a FAIL (`tests/lean/shrunk_shift`).
- PTX op table: `set` with an integer destination type (all ones where the comparison, combined
  as `setp`'s, holds, else 0; Triton writes `(a < b).to(int32)` as `set.lt.u32.u32`; a float
  destination or source is Data). It had no row, an error. `discard.global.L2` (a weak write of
  an indeterminate value to a 128-byte line, which kernels issue on scratch lines they have read)
  is refused by design rather than an error (`tests/ptx/test_interp.py` `SetInstruction`).
- PTX translation: the per-lane values of a lane table (warp-cooperative code: a value computed
  from per-lane loads or shuffles) keep the trailing zeros of what they hold, and a shift right
  by a constant keeps the known zeros above it (LLVM's `(sext(i) << 32) >> 31` for `2 i`). A
  global store whose byte offset went through either was "not provably a multiple of its
  elements" and the variant refused (`tests/ptx/test_mem.py`
  `test_offsets_through_a_right_shift_and_a_lane_table`).
- PTX translation: a delay loop is translated as nothing: a natural loop that reads a timer
  special register (`%clock*`, `%globaltimer*`), holds only branches, `nanosleep` and integer
  value rows, and in which every register written and every branch condition derives from a
  timer read in it (TLX's staggered starts, `while clock64() - t0 < d: pass`). The timer value
  is data, so such a loop's exit refused the variant (slice soundness). Its registers are Data
  after it; it is trusted to end (SKILL.md trust item 2). Any other loop reading a timer is
  translated as before (`tests/ptx/test_interp.py` `DelayLoops`).
- P0-1: an address overflow (an `addr` wrap or lossy trunc) counts only on the lanes whose value
  is used. In a global access's offsets, a lane the mask turns off counts no overflow, nor does
  the scalar operand of a `splat` none of whose lanes the access uses, nor a tensor `select`
  operand on the lanes that do not choose it (Eval.lean `evalTExprC`, `Ctx.quiet`). Before, a
  lane whose load was predicated off made a certain FAIL: Triton computes every lane's address
  and masks the load. A lossy trunc of a value that adds zero-extended terms of the trunc's
  width is not decided when, with such a term read as signed, the value fits. LLVM widens a
  32-bit term that way where every use reads only its low bits: a 64-bit induction variable
  plus `zext(base)` for the source's `base + i` with `base` negative. A wrap in a `let`, or a
  trunc on a used lane that fits no representative, stays a certain FAIL
  (`tests/lean/masked_overflow`).
- `frontend/emit_lean.py` emits expressions with an explicit stack instead of recursion (the
  same text and shared definitions), and `frontend/kir.py` raises Python's recursion limit to
  what the KIR's nesting needs before validating it (never lowering it). A KIR with an
  expression deeper than about 500 levels (a lane's add or select chain) stopped `lkv.py check`
  with "maximum recursion depth exceeded"; such KIRs now check up to the nesting Python's JSON
  decoder reads, about 9000 levels (`tests/lean/emit_shared.py`).
- PTX translation: last-arriver tickets (a fetch-add whose old value is compared with N - 1,
  or its remainder with k - 1: the CTA whose turn is last finishes a reduction) are claims
  under the policy `claims: "representative"`, like work cursors: one claim per CTA, so the
  last claiming CTA in linear order is the last arriver. A TLX/Triton variant refused
  because a data value reaches a root, whose kernel has such a claim or ticket, is now
  translated again with `gsync` and representative claims unless its case sets `gsync`
  false: its PASSes are reported UNDECIDED (one feasible schedule) and its FAILs are
  witnessed by that schedule. A fetch-add whose old value is only stored (Triton broadcasts a
  scalar atomic's result to the block through shared memory) is a claim too, and an
  `atom.exch` of a sync word a store of its operand (`gsig`, its old value Data): the last
  arriver's reset of its ticket word. The evaluation checks that a store to a claimed word
  follows the word's last claim in the role that makes it (`claimStoreProblems`; else a
  limit) (`tests/ptx/test_proto.py` `Tickets`, `tests/lean/gsync` `tickets`).
- P0-4: a slot whose landings' issue order leaves it not decided gets candidate phases that
  balance it, which the ledger proves: a wait for phase k returns only after every landing
  put in a phase up to k on its slot was issued, and under that order every landing's floor
  must reach the phase before its own and every such slot's transaction clauses must hold
  (`Ledger.lean`, "Landers across rounds"; induction over the phase completions in time). CTAs
  of a cluster that exchange partial sums each round through two buffers are now PASS, not
  undecided; through one buffer a peer may copy the next round before a third CTA's copy for
  this one lands, which stays undecided (`tests/lean/cluster_peer_rounds`).
- PTX translation: a timed poll is translated as nothing, like a delay loop (Triton's
  `while (seen < target) & (timer() < deadline): seen = atomic_add(cnt, 0)`, a rendezvous that
  only times the kernel): a loop that also reads global words with strong loads at addresses
  from before it and broadcasts them in the warp, every register deriving from a timer read,
  such a load or a constant, whose one exit is taken once its timer passes a deadline from
  before it (`regions._poll`). Its registers are Data after it, and the branch that skips it
  controls no event. Each load must repeat an access of the role before the loop, with one
  address for every thread, in the same statement list and by threads that surely run, so its
  bounds are checked there (`Translator._polled`); else the variant is refused
  (`tests/ptx/test_interp.py` `TimedPolls`).
- TLX/Triton dump: each launch is compiled at the launch, as Triton's `_do_compile` would,
  under the compiler settings the host has in effect there: knobs (e.g.
  `knobs.nvidia.use_meta_ws`, `knobs.language.allow_npot`), compiler switches and a
  compile-stage hook (`knobs.runtime.add_stages_inspection_hook`), once per kernel-cache
  entry (a later launch of the entry runs that kernel, as on the GPU). Before, the dump
  compiled after the host call under its own settings, so settings made around a launch
  were lost (and a launch under a stage hook failed the capture). dump.json
  `specs[...].compile`, report.json `compile` and report.md record the settings that differ
  from the frontend's own; they are part of the specialization key. A setting whose effect
  LKV does not reproduce (a hook that replaces the `cubin` stage or changes the stage list,
  Triton's IR override, a `jit_cache_hook`) refuses every variant of the specialization
  (UNDECIDED); a hook that replaces the `llir` or `ptx` stage is translated from the hooked
  PTX and refused by the legacy TTGIR translation (`tests/ttgir/test_compiles.py`).
- TLX/Triton dump: jit functions the host makes at run time from text it generated (e.g. an
  `unroll_varargs` helper, which compiles an unrolled copy of a kernel under a file name
  such as `<unroll_varargs-NAME-N>`) are generated sources: the dump records the text Triton
  compiled them from (checked against the function), with its origin (module, file, the
  line of the function of the same name), writes a copy next to dump.json
  (`generated_sources`), and both translations read it as a source, its KIR locations
  `<name>:line`. Before, every location of such a kernel pointed outside the export and
  to_kir failed ("location 'unknown'"). A jit function compiled from a text that is not
  its file's (a replaced source, a generated file name that holds another text by now)
  refuses its variants; two texts under one file name are two sources and two variants.
  report.md lists the generated sources and shows their lines (`tests/ttgir/test_compiles.py`).
- TLX/Triton cases: an `intended_writes` or `tensors` entry applies only to the
  specializations where its parameter is a tensor. A host that launches one kernel with an
  optional output as a tensor and as `None` (a constexpr) needed an entry for the tensor
  variants (else P0-3 failed there, "output tensor without an intended_writes entry"),
  which the other variants rejected as naming no pointer argument (ERROR). The entry is
  now dropped where the parameter is `None` or a scalar, and report.json `not_tensors`
  and report.md's "Variants" list where; a name that is no parameter of the kernel stays
  an error (`tests/ttgir/test_ttgir.py`, `tests/ttgir/test_translate.py`).
- TLX/Triton dump: a compiler setting is a value, not how it was made. A knob the host sets to
  the value it has anyway (e.g. `knobs.nvidia.use_meta_ws = False`) is no setting, and the
  variable its setter writes (`TRITON_USE_META_WS=0`) is compared by effect: the dump
  compiles the specialization once more with such variables at the frontend's values and,
  where the TTGIR, PTX and metadata are the same, records them under `same_as_default`, no
  part of the key (no variant of their own). The compile record now also covers the
  variables only Triton's native code reads (libtriton's cache-invalidating ones, e.g.
  `DISABLE_MMA_V5`), which host code setting them around a launch changed unrecorded.
- TLX/Triton dump: host code that compiles a kernel with `warmup` and launches it itself is
  covered. A launch through the kernel's launcher (`kernel.run`, `kernel[grid]`) or the
  driver's C launcher (`driver.active.utils.launch`, with descriptors encoded by
  `make_tensordesc_arg`) is recorded as the same launch through JITFunction.run: pointers
  passed as addresses are the CUDA tensors host code read those data pointers of,
  CUtensorMaps the descriptors they encode, and the launch fails the dump unless the
  binder specializes the arguments as the warmup did and every parameter is the one
  Triton's launcher would pass (dump.json launch `via`, report.json `launched_by_host`).
  The libcuda stand-in answers `cuOccupancyMaxActiveClusters` and
  `cuOccupancyMaxActiveBlocksPerMultiprocessor` for the modeled GPU (`num_sms` SMs of the
  target, the kernel's registers and shared memory from its cubin; dump.json
  `host_queries`, report.json `host_queries`). Before, such a host failed the dump at the
  query or the launch. A placement request by device index (`device=0`) is a CUDA one,
  as in torch (`tests/ttgir/test_driver_launch.py`).
- PTX translation: the exit state of a Triton warp-specialize dispatch may target a `ret`
  block that also holds bulk async-group waits (`cp.async.bulk.wait_group{.read} N`, as a
  compile-stage hook puts before the `ret` so that the epilogue's bulk stores finish
  reading shared memory before the CTA exits). Every role runs them last, as on the GPU:
  a `bulk_wait` event of each role in the P1 passes, nothing in P0. Before, such a
  kernel was refused ("the exit stores write states [...], not the one state whose target
  is the block holding only ret") (`tests/ptx/test_cfg.py`, `tests/ptx/test_translate.py`).
- PTX translation: a loop that leaves to several blocks, e.g. a `break` on one condition
  plus the loop's own test, is translated instead of refused ("only exits to one block are
  supported"). `cfg.lower_loop_exits` rewrites it, before the shape check, into one leaving
  to one block: each block that leaves the loop sets an exit index right before its
  branch and goes to a selector chain that branches to the exit block of that index; the
  index is carried out of the loop like any register and the selector is an `if` on it.
  A block that leaves a loop other than through one arm of a conditional branch (a jump
  table) is refused (`tests/ptx/test_cfg.py`, `tests/ptx/test_interp.py`: the code after
  the loop follows the exit taken).
- PTX translation: an mbarrier offset inside a uniform `if` arm under `(x & (2^k - 1)) == 0`,
  or under the negation of `!= 0`, knows the variable x as a multiple of 2^k (the arm runs
  only there: `if i % 4 == 0: wait(bars + 2 * i)`). Such an offset was "not provably a
  multiple of 8 bytes from its array" and the variant refused (`tests/ptx/test_mem.py`
  `test_offset_aligned_by_the_arm_condition`).
- PTX translation: a TMA load whose block one instruction issues as several boxes, one by
  the elected lane of each of several warps (TLX splits a block over warps 0-1 by the warp
  index), is one `tma_load` of the block at its origin on the role's mbarrier, as a TMA
  store or reduce split that way already was. Before, it was refused ("1 TMA messages of
  descriptor ... before another event, its block ... has 2") (`tests/ptx/test_tma.py`).
- PTX translation: a TMA store or reduce through a select of two descriptor parameters on
  a condition that is one value in the role (LLVM merges two stores of an if/else into one)
  is the store on each descriptor under its side of the condition. Before, it was refused
  ("TMA descriptor address of unknown provenance"). Only whole-box host descriptors issued
  by one lane per warp, and not in the P1-2 pass (`tests/ptx/test_tma.py`).
- P0-2: a slot whose arrivals have no lockstep contents (no fixed share per role and phase) no
  longer fails when happens-before orders its arrive events totally and every waited phase ends
  at the end of one: every run then puts the arrivals on the slot in that order, so each phase
  holds exactly the arrivals the order gives it (`SlotLedger.sequential`, `Ledger.lean`
  "Sequential contents"). E.g. a TLX epilogue ring whose slots one consumer releases for some
  fills and an output store role for the rest, each release ordered after the previous one
  through the producer's wait and the next fill (`tests/lean/alternating_release`).
- TLX/Triton dump: a kernel the host launches from the library Triton ships (e.g.
  `triton.tlx.ops.kernels.mm.sm100`'s `matmul_kernel_tma_ws_blackwell`) is analyzed with its
  own files as sources: the kernel's file and the files of the jit functions it calls in the
  same subpackage of `triton` are library sources, recorded and copied as generated sources
  are (dump.json `generated_sources` entries of `kind` "library", KIR locations
  `<triton/...>:line`). Before, every location of such a kernel lay outside the export and
  each variant was refused ("bar_init in role default has location 'unknown'"). The
  language's helpers stay no sources (their instructions located at the caller's line), and
  exported kernels are unchanged (`tests/ttgir/test_compiles.py`
  `test_library_kernels_are_their_own_sources`).
- TLX/Triton translations (both): one specialization launched with a pointer argument's
  tensor of another rank in some launches (a flat-indexed kernel that sums a `[S, R, C]` and
  an `[S, R]` partials buffer) is one KIR whose tensor has the most dims of any launch; a
  launch with fewer is seen with leading dims of extent 1 (`unsqueeze(0)` strides), which
  hold the same elements. Before, the KIR took the first launch's rank and the translation
  stopped with an internal error (IndexError) at a later launch of fewer dims. Such a tensor
  annotated by rows (`segments`, row ranges, `all_rows_of_segments`) is an error naming the
  launches' shapes (`tests/ttgir/test_ttgir.py`
  `test_launches_of_a_kernel_with_tensors_of_two_ranks`).
- CuTe frontend: a case may give the contents of metadata that an earlier launch of the run
  writes (`metadata_contents`, for one input or for every input), which the CPU host's skipped
  launches leave stale; the P0-6 KIR of a variant whose metadata an earlier launch writes is
  translated again with those tensors as data unless the case gives them
  (`tests/cute/test_core.py`).
- PTX translation: a warp-specialize capture is read through a select of its constant
  offsets, after an asynchronous write that a KIR assume shows misses it, and under loose
  bounds where every thread stores the same bytes (`tests/ptx/test_captures.py`).
- PTX P1-1: every `tcgen05.ld`/`tcgen05.st` shape (16x64b, 16x128b, 16x256b, 32x32b,
  16x32bx2, with `.pack::16b`/`.unpack::16b`), and TMEM addresses through 64-bit arithmetic
  (`tests/ptx/test_tmem.py`).
- PTX translation: Cluster Launch Control in CuTe DSL kernels (the DSL's own query and
  inline-asm try_cancel/query; a response read as two 64-bit halves and packed by `mov.b128`;
  an unpredicated `get_first_ctaid` used only where is_canceled holds), and CLC schedules for
  clusters spanning the grid's y and z extents (`tests/ptx/test_sync.py` `Clc`,
  `tests/ptx/test_integration.py` `CuteProbe.test_clc`).
- P1-3: a role released after a common `bar.sync` of an exact named barrier that every
  participant reached counts as released for the landing test
  (`ProxyFence.returnCutsLeast`; `tests/lean/p1_3` `named_release`).
- PTX translation: a CLC try_cancel without `.multicast::cluster::all` in a cluster, issued by
  one fixed CTA of each cluster and queried only there; a peer that waits for a response that
  never lands fails P0-4 (`tests/ptx/test_sync.py`, `tests/lean/cluster_clc_local`).
- PTX translation: the claims retry (claims under the representative schedule, KIR change
  18) for CuTe kernels too, whose assembly emits the sync tensors (also a counter that only
  claims touch), `representative` and P0-7's `capacity` (`tests/ptx/test_proto.py`,
  `tests/ptx/test_integration.py` `CuteProbe.test_claims`, `test_claim_only_counter`).
- PTX translation: the `let`s nothing reads are dropped before the metadata tensors are
  collected, so a loop slot of an integer load that only reaches data makes no metadata
  tensor (`tests/ptx/test_mem.py` `test_loop_slot_of_a_data_load`).
- PTX translation: handoff records of several words. A record put (`st.shared.v{2,4}` of one
  value per word, or a `stmatrix.m8n8.x1` whose lanes all address one 16-byte row) at a
  constant offset or one with static bounds makes a ring candidate of its bytes, one element
  per word; its reads (`ld.shared.v{2,4}`, an `ldmatrix.m8n8.x1` of the row, a 32-bit load of
  one word) are ring loads. In the translation with channels it is one `handoff_put` and
  `handoff_get` per word with the element's `index` (KIR changes 17, 22 unchanged). Before,
  such values stayed Data to the reader (`tests/ptx/test_handoffs.py` `Records`).
- PTX translation: handoff ring bounds from remainders by any constant. Where the induction
  variables give a ring store no bounds, `affine_bounds` relates loop slots whatever their
  entries (strength-reduced pointers stepped beside a counter, a counter written by a `mov` of
  its increment) and pairs a x with -a d q, q LLVM's quotient of x by d: unsigned magic
  division (exact for every x, Granlund and Montgomery), signed division by 2^j or by another
  constant (taking x >= 0 where x's bounds do not show it: then each put and read of the
  ring assumes it lies in the ring). A ring of 3 records indexed modulo 3 was refused
  (`tests/ptx/test_handoffs.py` `RingBounds`, `Remainders`).
- Handoffs, KIR change 28: a role may read handoff channels it puts itself or that another
  role puts, also when it puts channels. Lean runs a putter that reads channels after their
  other putters (putters that read each other's channels, a cycle, are a limit) and shows a
  read of the role's own value when it follows the arrive that recorded it and precedes its
  next put of the element; the PTX translation translates a variant again while a round
  finds new channels (a role that read one puts another), at most 4 times. Before, a putter's
  read was invalid KIR (`tests/lean/handoff` `chain`, `own`, `cycle`;
  `tests/ptx/test_handoffs.py` `Chains`).
- Handoffs, KIR change 32: a `handoff_get` reads the record of the getter's most recent wait
  whose slot holds one for the element (a header read after a later wait on another barrier),
  and a read the pairing check does not show (several role groups arriving on a slot, other
  arrivals or transaction bytes, waits out of parity order) is shown from the barrier ledger's
  happens-before: the phase the getter's wait synchronizes with cannot complete before the
  putter's recording arrive, and the putter's next put of the element follows a wait whose
  phase cannot complete before the read. A read neither shows is a limit of the model, as
  before (`KV/Spec/Handoff.lean`, `Run.handoffsShown`; `tests/lean/handoff` `multi`, `later`).
- PTX translation: handoff rings in the CTA's own words of a sync tensor (`gring.py`). A
  scheduler that hands its claimed work item to the other roles through global words only its
  CTA uses (`A + B pid + x`, x in [0, W), W <= B, a one-row grid) between a pair of mbarriers
  had its readers refused (a read of a sync tensor outside a spin wait); such a store is now
  also a `handoff_put` and the read a `handoff_get` of the element x (KIR changes 17, 22),
  any other write that may reach the words refused (`tests/ptx/test_handoffs.py`
  `GlobalRings`).
- PTX translation: a cycle with several entry blocks (an irreducible loop: quack's tile
  scheduler, a loop entered both at its header and in its body) is made reducible by node
  splitting before structuring (`cfg.build_split`, shared by the P0 and P1 passes, within a
  budget of copied instructions). Such a loop was refused (`tests/ptx/test_cfg.py`
  `test_build_split`, `tests/ptx/test_translate.py` `IrreducibleCycles`).
- PTX translation: a peek (a try_wait outside a wait loop whose result only decides whether a
  later wait runs, as CUTLASS's `consumer_try_wait` / `producer_try_acquire` emit) whose flag
  reaches the branch through predicate moves (`mov.pred`, `not.pred`) is modeled: per flag, the
  peeked (slot, phase) and whether it succeeded, with the wait it skips assumed to observe the
  same phase. It was refused (`tests/ptx/test_sync.py` `Peeks`).
- PTX translation: handoff channels between the runs of warps of a CuTe kernel's roles, each
  run its own putter or getter, and a put by one lane (`if lane == 0`) of a value uniform in
  the warp; footprints of shared writes in a translation with channels use the induction
  variables' bounds and the swizzle-exact addresses (`tests/ptx/test_handoffs.py`
  `CuteRoles`).
- PTX translation: a shared address `(sym + off) & M`, M keeping every bit the symbol's
  alignment does not fix (an and with `~0xF` of a 1024-aligned buffer's address), is
  `sym + (off & M)`: exact, rather than data (`tests/ptx/test_sync.py` `AlignedMasks`).
- PTX translation: a swizzle term computed apart from the address (a loop counter's bits
  `c << 5` XORed into a staging buffer's address) is undone like CuTe's address-derived
  swizzles when its bits stay below the symbol's alignment, each induction variable masked to
  its bounds; a counted loop's `for` variable is a basic induction variable too
  (`tests/ptx/test_handoffs.py` `test_swizzle_by_a_counter_below_the_alignment`).
- PTX translation: an `mbarrier.init` whose address varies over its issuing threads, each
  initializing its own slot of an array, the threads following from the thread index alone,
  is one init per slot (two threads naming one slot stay refused); Triton's wait loop through
  an integer (`selp.u32 r, 1, 0, p; setp.eq.b32 q, r, 0; @q bra L`) is a blocking wait and
  its first try a peek (`tests/ptx/test_sync.py` `PerThreadInits`,
  `test_triton_wait_loop_through_an_integer`).
- P1-2/P1-3: the shared bytes written outside the events (mbarrier objects, tcgen05.alloc's
  slot, CLC responses) are checked against the bulk store sources and landings with their
  footprints over the induction variables' bounds met with their own (a staging buffer
  indexed by LLVM's `t srem 2^j` of a loop counter misses the alloc slot); the pruning keeps
  the sources' own bounds (`tests/ptx/test_bulk.py` `InductionBoundsOfSources`).
- PTX translation: a `while` loop whose latch test is `c != ub` (ub - lb a multiple of the
  step) or `c <u ub` bounds its counter by its trips for swizzle terms (`Translator.iv_range`);
  the loop's translation is unchanged (`tests/ptx/test_handoffs.py`
  `test_swizzle_by_a_counter_below_the_alignment`).
- P1 pass: a TMA store block whose messages a P1 role split leaves in different roles (TLX's
  epilogue: warps 0 and 1 each store one box) keeps each message's `bulk_store` and emits no
  block `tma_store`, which only the P0 specs read; it was refused as an incomplete block
  (`tests/ptx/test_tma.py` `test_block_split_over_warps_in_a_p1_pass`).
- P1-2/P1-3: a generic shared write whose executing lanes depend on runtime values (a bias
  staged by the threads `t < 28` with `8 t < n - 224 tile`) is checked as a write under a
  data predicate over the bytes of every thread its mask's static conjuncts allow (through
  LLVM's `not (a or b)`); it was refused (`tests/ptx/test_bulk.py` `RuntimeLanes`).
- KIR change 36: asynchronous handoff puts. A `handoff_put` with `cta`, `bar` and `idx` is an
  `st.async` relay of a value into a channel element of another CTA of the cluster, landing on
  that CTA's slot. Lean records it in the destination CTA, evaluates a KIR with such puts a
  cluster at a time (its putters first), and shows each read from the cluster's barrier ledger:
  the put landed before the read (the slot's phases are the putter's rounds), and the putter's
  next round and next put follow the read (`KV/Spec/Handoff.lean` `asyncUnshown`;
  `tests/lean/handoff` `async_relay`, `async_relay_own`).
- PTX translation: a TMA load, store or reduce through a select of descriptor parameters,
  nested up to 8 deep (LLVM merges `if s == 0: load(A, ..) elif s == 1: load(B, ..) else:
  load(C, ..)` into one instruction through nested selects of the descriptors'
  addresses), whose conditions are each one value in the role, is for each arm the
  instruction's events through the arm's descriptor under the conjunction of the
  conditions on its path: its coordinates, box and transaction bytes, footprint, landing
  and P1 events, a block's messages grouped per arm, in both families. Before, a load
  through a select was refused ("TMA descriptor address of unknown provenance"), and a
  store or reduce was translated only through two whole-box TTGIR descriptors issued by one
  lane per warp, and refused in the P1-2 pass (`tests/ptx/test_tma.py` `Selects`).
- P0-6: the barrier pass reads TLX/Triton warp-specialize captures by the P0 translation's
  rules: a worker's `ld.shared` of capture bytes the default stored before its first fork
  barrier, a value of the launch (parameters, program id, a metadata load), holds that
  exact value, so the loops and branches the workers decide on it (e.g. a per-cluster plan
  read from a metadata tensor) are exact KIR control. Before, every capture was
  shared-memory data (uniform): a loop it bounded was translated by classes, where a
  strength-reduced pointer into a metadata tensor lost its tensor and the loads through it
  were data that may differ, so the barriers under conditions computed from them were
  undecided `nb_open`s. The pass's own paths keep the capture rules sound: a store in an
  arm of a branch on data or of a repeated region records no capture, nor does a default
  split by warps; a TMA load, and an instruction without an op table row or refused with a
  memory operand, may write any byte; an mbarrier object's events (also the completion of
  a bulk copy, `st.async` or CLC request on it) write its 8 bytes asynchronously; a write
  without static bounds gets the P0 translation's KIR `assume`s, in a thread loop where
  they differ per thread. A write that may overwrite a capture a worker read, a refusal of
  a kernel with a dispatch, or assumes no forwarded capture needs make the pass translate
  the variant again without captures (KIR change 34: `nbar.captured`,
  `nbar.captures_why`; `tests/ptx/test_nbar.py` `CaptureTest`, `tests/lean/nb`
  `assume_stop`). The witness pass shares this code: before, it recorded a capture stored
  in an arm of a branch on data and emitted no assume for a write without static bounds.
- P0-6: a register an exact loop carries whose value holds a class symbol (a uniform value
  the pass holds as a symbol, which no KIR expression reads) is carried as a fresh symbol
  of its own instead of a KIR slot, so the loop stays exact: where its entry value is one
  value over the role, every back edge leaves it so (else it is carried as data), it is
  dead after the loop, and no branch or mask around a barrier, nor an exit of a loop
  holding one, is computed from it (else the loop is translated by classes, as before).
  The symbol is one value over the role before warp splitting too where its entry value
  is and each back edge leaves it so (else the loop is translated again with it not so),
  as a class loop's symbols are, so the parts of a split role share the keys of the
  regions it reaches. Before, such a register (e.g. a TMEM address an epilogue loop steps, computed from the
  read-back of the `tcgen05.alloc` slot) made the loop a class loop, whose `nb_rep`
  regions the parts of a role split by warps key apart, leaving their shared barrier
  undecided (`tests/ptx/test_nbar.py` `CarriedSymbolTest`).
- P0-7, the representative claim order: a CTA's claims on a word are quiet when every role of
  the CTA that claims on it makes no event after its first claim on it that another role or
  CTA may synchronize on (an arrive, transaction bytes, a claim or atomic, a tagged store, a
  store to a taken word, a named barrier event another role may need, any event kind not known
  to be harmless), its trace is complete and the CTA is in no `sync_groups` group; such claims can be
  delayed past any other CTA's, so the turn check (`claimTurnProblems`) no longer requires them
  to come first. The CTAs of a cluster reach each other, so a ticket word claimed by several
  CTAs of one cluster was always a limit of the model (`tests/lean/gsync` `cluster_tickets`).
- PTX translation: a spin on shared memory is translated as nothing: a loop of one block (or
  of one and a `bra` back to it) of integer value rows, `nanosleep` and strong loads
  (`.relaxed`, `.acquire`, `.volatile`) of shared-memory words at addresses the same on every
  trip, whose exit test derives from those loads, such as a CuTe thread 0's `while
  ld.acquire(counter) <= done: pass` on a counter another CTA bumps. Before, such a loop
  refused the variant (a loop under a thread-varying condition, or its exit on data). Its
  registers are Data after it, its exit test must be the same in every thread that runs it,
  and its end is assumed, not checked: the P0 KIR lists it in its top-level `spins`
  (references/kir.md change 29), on which `lkv.py` reports a PASS of P0-2 and P0-7 as
  UNDECIDED and notes a FAIL. In the P1 pass its loads are `smem_read`s (P1-3)
  (`tests/ptx/test_interp.py` `SharedSpins`, `tests/ptx/test_proxy.py`,
  `tests/e2e/test_e2e.py` `test_spins_leave_hangs_undecided`).
- PTX translation: `red.shared::cluster.<op>` (a reduction into the shared memory of the CTA
  its address names, e.g. through `mapa` another CTA's, with no mbarrier) has an op-table
  row: no P0 event, and in the P1 pass an `async` `smem_write` (`cta` through a mapa address),
  as `st.async`. It had no row, an error (`tests/ptx/test_bulk.py`, `test_captures.py`).
- P0-2, PTX translation: counter words (references/kir.md change 35). A spin on a shared-memory
  word that is zeroed once (`st.shared` of 0) and otherwise only added to (`red.shared::cluster
  .add.u32` through `mapa`, or a local `red`/`atom.shared.add.u32`) is no longer assumed to
  end: the P0 KIR has the events `ctr_init`, `ctr_add` and `ctr_wait` (a spin while `word cmp
  bound`, cmp `sle`, `slt`, `ule` or `ult`, exactly as the PTX tests it) and the top-level
  `counters`. P0-2 FAILs on a counter wait blocked at P0-7's optimistic progress fixpoint (a
  missing add, a cycle through the spin), a word never zeroed, and an add or wait that
  happens-before does not order after the word's one zeroing; it is undecided where the adds
  may wrap the test or a word zeroed again is used out of that order (a reset); adds beyond
  the waits' need are a note. P0-7's progress blocks at counter waits.
  A word with any other write keeps its spins translated as nothing (`tests/lean/counters`,
  `tests/ptx/test_interp.py` `Counters`, `tests/lean/kir_negative.py`).
- PTX translation: a mask's thread-uniform and thread-varying parts are also split through a
  negated `or` with no elect symbol (De Morgan: `not(a | b)` = `not a & not b`), the mask that
  LLVM's `@p bra` past the body of `if (tid == 0 && n > 0)` leaves with
  `p = or.pred(tid != 0, n <= 0)`. Before, the whole mask was thread-varying, and an event
  whose issuing threads must be known statically (a shared-memory write in the P1-2 or P1-3
  pass, a proxy fence, a tcgen05 issue) was refused under "a lane condition that depends on
  runtime values"; now thread 0 issues it under a KIR `if` on `n > 0`. A disjunction, a
  negated conjunction and a negated `or` with elect.sync stay one part
  (`tests/ptx/test_interp.py` `MaskConjuncts`, `tests/ptx/test_bulk.py` `LaneConditions`).
- P1-1, PTX translation (R10): a commit or cp/mma under the negation of an elect.sync's
  predicate (the warp's other lanes) is issued by a kind of thread of its own, no longer by
  "the elected lane": an elected lane's MMA with such a commit is refused by R10 (P1-1 takes a
  commit as covering the same thread's earlier cp/mma). Before, `tmem._issuer` read any
  elect conjunct, negated or not, as the elected lane, so the pair passed R10 and P1-1 took
  the other lanes' commit as completing the MMA (`tests/ptx/test_tmem.py`
  `test_commit_issuers`).
- PTX translation: a warp-collective `.aligned` instruction without a P0 event
  (`tcgen05.alloc`, `dealloc`, `relinquish_alloc_permit`) that the lanes of a warp reach
  on several paths, as after LLVM's jump threading of `if (tid == 0) { init } if (warp ==
  0) { tcgen05.alloc }`, is judged once the role is translated, with all its executions
  (`Translator.check_aligned_paths`): accepted when their masks are pairwise disjoint and
  their union is the same in all lanes of each warp (it runs once in every thread of whole
  warps), else refused as before. The model then takes one execution per warp, and P1-1
  counts one allocation per warp. PTX leaves such an instruction undefined unless the warp
  executes it convergently, so the translation records a frontend note.
- KIR change 27, frontend notes: an optional top-level `notes`, a list of {`loc`, `msg`},
  findings of the frontend that are no violation of a spec and block no verdict.
  `frontend/kir.py` checks it, Layer 2 ignores it, and the PTX-translated KIRs of all
  three frontends carry it (`translate.notes_top`). `lkv.py` copies it into each KIR's
  report entry (`frontend_notes`) and lists each note once in report.md ("Frontend
  notes").
- P1 pass: each tcgen05.ld/st shape accepts at most the PTX ISA's repetition count
  (`.x128` for `.32x32b`, `.16x64b` and `.16x32bx2`, `.x64` for `.16x128b`, `.x32` for
  `.16x256b`; a larger one is refused, R5), and MMAs with M = 64 (`tcgen05.mma.cta_group::1`,
  refused before) are modeled: D is written in the 16 lanes [L + 32q, L + 32q + 16) of
  each lane quarter q, L the address's lane, and an A in TMEM is read in the same lanes.
  KIR change 30: a P1 `mma` event may carry four `d` rects (and zero or four `a` rects)
  of 16 lanes; `frontend/kir.py` accepts exactly these counts, and Layer 2 compares them
  pair by pair as before.
- KIR change 33, mbarrier lifetimes: a `bar_init` of a slot by the role that invalidated it
  starts the slot's next lifetime, a barrier of its own with fresh phases, arrivals and
  transaction bytes, which P0-2, P0-4 and the P1 specs decide as a slot (reports name it
  `mbar[i] (lifetime n)`); before, it stopped the evaluation (a model limit, every spec
  undecided). A commit or TMA bytes pending at the inval of any lifetime, and a wait that
  carries its parity over from the lifetime before, FAIL P0-4; two inits in one lifetime, or
  one of another count, FAIL P0-2; an event of the role between the inval and its next
  `bar_init` stays a kernel error. A slot some role invalidates whose events another role
  also issues stops the evaluation at a model limit where those events cannot be placed: if
  the slot is initialized more than once (before, two inits a lifetime apart were a certain
  P0-2 FAIL) and, in a P1 KIR, always. E.g. Triton's software-pipelined `tl.dot` loops inside
  a persistent loop, which initialize and invalidate their MMA barrier once per instance
  (`tests/lean/inval_reinit`; P1-3 and P0-7 over lifetimes: `tests/lean/p1_3/reinit_slot`,
  `tests/lean/gsync/lifetimes`). The PTX translation's P1 pass emits `mbarrier.inval` (it
  refused it) and keeps the private synchronous cycles the P0 pass removes (TLX's
  `tlx.async_dot` without mBarriers), whose commits and waits order the role's tcgen05 ops
  for P1-1 (`tests/lean/p1/sync_cycle`, `tests/ptx/test_sync.py`
  `test_p1_pass_keeps_the_cycle`); P1-2 and P1-3 take the inval's 8 bytes as written outside
  their events (`tests/ptx/test_bulk.py` `test_inval_object`).
- P0-2: a slot whose phases role groups take in turn no longer fails when happens-before
  shows each group's arrivals issued only after the phase before them completed: each arrive
  event goes in the phase after the highest one that surely completed before it, and if the
  events of every waited phase bring exactly the count, every run gives each phase exactly
  those arrivals, whatever their order within the phase (`SlotLedger.phased`, `Ledger.lean`
  "Phase-ordered contents"). E.g. a fused attention kernel whose LayerNorm warp groups read
  the S of the first two heads of each tile from one accumulator and its compute warp groups
  that of the third, the projection warp waiting for each release before the next Q
  overwrites it (`tests/lean/p0_2/phase_groups`). Commit and remote arrivals qualify, since
  their arrivals land no earlier than their events: a ring slot one of whose releases is a
  commit, ordered through the producer's waits, passes (`tests/lean/alternating_release`
  `commit_release`, before: FAIL); a commit that only an event order puts before the next
  release still fails (`tests/lean/p0_2/commit_handoff`). Arrivals show a phase complete only
  on a plain slot without remote arrivals (`tests/lean/p0_2/remote_phases`).
- P0-2: phase-ordered contents also take the order that landings carry: a slot left without
  contents is checked again with happens-before in which a wait for phase k of a slot whose
  landings' phases the landers' attribution proved returned only after every landing put in a
  phase up to k was issued (`saturate` with `lands`, as for landers across rounds). E.g. a
  cta_group::2 pipeline whose peer CTA's empty slot the leader's MMA releases with a multicast
  commit after its wait on the leader's full slot, which needs the peer's TMA landing, issued
  after the peer's wait for the phase before (`tests/lean/p0_2/pair_release`). Landings whose
  phases are only lower bounds order nothing (`tests/lean/p0_2/unproven_landing`).
- P0-2, P0-4: a remote arrival (a role of another CTA of the cluster on the slot) travels to
  the slot's CTA, so its event shows nothing about when it lands, in every argument of the
  ledger. Before, the phase classification and the lockstep contents took a slot's arrivals
  to land at their events when the slot had no transaction bytes and no commit arrivals, also
  remote ones: a repeated parity after a signal that followed remote arrivals was a skip,
  and remote initialization arrivals formed phase 1 by themselves. Now arrivals show a phase
  complete only on a slot without remote arrivals (`SlotLedger.byArrivals`, as phase-ordered
  contents already required), and an initialization arrival must be the slot CTA's own. Such
  waits are now stale (P0-4 FAIL) and such contents absent (P0-2 FAIL), as under traveling
  arrivals they are (`tests/lean/p0_2/remote_skip`, `remote_init`).
- PTX translation: the bits of an address under bit operations (`interp.AddrBits`, before
  kept only in P1-2 passes for shared-memory swizzles) are carried in every pass, through
  shifts, `and`/`or`/`xor`, integer `cvt`, `mov` packs and the warp-specialize captures,
  and give the address back where they all come back to their places (`expr.unsplit`, an
  identity of the BitVec arithmetic). A pointer the default role passes to the partitions
  at a capture offset that is no multiple of 8, which LLVM stores as two 32-bit halves (the
  high one `shr.u64` of the address) that the worker loads and joins with `shl` and `or`,
  is that pointer in the worker: e.g. the address of a TMA descriptor the kernel builds in
  global memory before the warp-specialize region. Before, the high half was data and a
  TMA store through the joined address was refused ("data value from ld.shared.b32 ...
  reaches a TMA descriptor address"). Every other use of such bits is data, as before
  (`tests/ptx/test_captures.py` `AddressHalves`).
- Raw-PTX frontend: the stale-data records take an earlier launch's write set from its P0
  KIR once it is translated (`assemble.kir_writes`, `refine_stale`): its output tensors and
  its scratch, instead of every argument and address hint where its PTX alone does not
  bound the write set; a kernel whose records change is translated again, until nothing
  changes. Before, a launch whose TMA store goes through a descriptor address read back
  from the warp-specialize captures made every argument of every later launch stale, and
  a later kernel's metadata was refused ("metadata tensor ... may hold data that launch
  ... writes") (`tests/rawptx/test_writes.py`).
- PTX translation: a lane-varying address held in a per-thread table (one tensor base plus
  an offset per thread, e.g. `x + 4 * prefix - 4` with `prefix` from a `shfl.sync.up` scan)
  is an address `mem.peel` takes apart, not a transformed one. Before, it was data and the
  access refused ("data value from an address transformed by ...")
  (`tests/ptx/test_interp.py` `test_address_from_a_scanned_offset`).
- PTX translation: integer values that the threads of one role exchange through shared
  memory (a layout conversion, a cross-warp reduction or scan, one thread's scalar broadcast)
  are followed thread by thread in a variant refused for data (`frontend/ptx/xchg.py`,
  `references/frontend_ptx.md` "Exchanges"): a `ld.shared` gets, in each thread, the value a
  `st.shared` of the role wrote there before a barrier of the role (or by that thread), and
  a register a predicated write set on some threads only stays undefined on the others
  rather than data. A race, two values stored in one element, a write of the bytes by
  another role or an asynchronous copy (one without static bounds is assumed, in a KIR
  assume, to miss them), or a barrier whose id is also used with an arrive, another count
  or by another role leaves the variant refused. Before, every such load was data, and a
  value it reached in an address, a branch or a predicate was refused
  (`tests/ptx/test_xchg.py`, `tests/ptx/test_exchange.py`). A branch on data the translation
  tries as one path writes, for those checks, every byte at the fork barrier counts of the
  branch (`State.havoc`), so a fork barrier orders it with another role's exchange only if
  it does so at each of them (`tests/ptx/test_exchange.py` `test_write_in_a_branch_on_data`).
- PTX translation: a warp-specialize dispatch under nested `if`s (`if a: if b:` around
  `tlx.async_tasks()`, each with its own early exit) is a chain of decisions: the workers
  run their region where the default takes the round's side of each (a later decision
  evaluated only where the earlier ones hold), in the P0 and the P0-6 translations.
  Before, its fork barrier count depended on the path and the kernel was refused
  (`tests/ptx/test_cfg.py` `test_nested_zero_rounds`, `tests/ptx/test_nbar.py`
  `test_nested_decisions`).
- P0-6 pass: a variant whose barrier pass is refused for a warp-specialize decision on
  data, which the shared-memory exchanges carry in the P0 translation, is translated
  again with the exchanges: the P0 translation runs first, and the pass reads through an
  exchange only bytes that translation read where its check passed
  (`tests/ptx/test_nbar.py` `test_decision_through_an_exchange`, `tests/ptx/test_xchg.py`
  `P0_6`).
- PTX translation: a CLC try_cancel under a condition on the cluster's index in the grid
  (`%clusterid`), which selects clusters, not CTAs; and response halves read at the symbol plus
  an immediate (`tests/ptx/test_sync.py` `Clc`).
- PTX translation: a cluster scheduler's st.async relay to the CTAs of its cluster (lanes
  0 .. n-1 each into the CTA of its own rank, as quack's CLC scheduler) is a handoff of
  asynchronous puts (KIR change 36): remote arrives, expect_tx and landings whose CTA varies
  across the lanes are one per thread, in a thread loop, each lane's puts right after its
  landing; an st.async of a record is a ring channel candidate when its lanes name distinct
  destination CTAs and its words are values of the model; any other st.async or red.async
  that may touch a channel is refused (`tests/ptx/test_handoffs.py` `AsyncPuts`,
  `tests/ptx/test_cluster.py` `test_a_rank_per_lane_arrives_per_thread`).
- P1-1: the TMEM allocation's address read back from tcgen05.alloc's slot in another block
  or role after the named barrier that publishes it (CuTe's TmemAllocator: warp 0 allocates,
  then every warp syncs a named barrier and reads the slot): checked once every role is
  translated (the barrier's syncs, each role's first of it, exactly its count of threads,
  the allocating warp's first after its allocation); it was data, R1
  (`tests/ptx/test_tmem.py` `PublishedSlot`).
- PTX translation: a translation that splits the warp-specialize default into runs of warps
  (the P1 pass at a thread-0 arrive, wait or commit; policy gsync; the P0-6 passes) forwards
  its captures. Each part translates from the capture state the abandoned translation of the
  whole started from, and a later part keeps a byte an earlier part stored where it stores
  the same value there (the earlier part's later writes made the byte unknown or assume they
  miss it). Before, the abandoned translation's and the earlier parts' later writes made the
  later part's stores unknown, so a worker's read of a capture was data and the P1 pass
  refused such a kernel ("data value from ld.shared ... reaches a branch condition"); and a
  later part's store of another value replaced the earlier part's, a value the workers might
  not read: now unknown, as the parts' stores are not ordered (`tests/ptx/test_captures.py`
  `test_parts_of_a_split_default`, `test_abandoned_translation_leaves_no_capture_state`).
- P0-6 pass: where the PTX alone cannot tell the kernel's write set (a store through a
  pointer read back from shared memory), the P0 translation's, from its events, is the
  pass's write set (TTGIR, CuTe and raw-PTX hooks), and its metadata checks are made
  with it. Before, no tensor could be metadata there, and a warp-specialize decision
  over a metadata tensor was data (`tests/ptx/test_integration.py`
  `test_nb_write_set_from_the_p0_translation`).
- CuTe frontend: `lkv.py run --target sm_103` (or a case `target`) compiles for sm_103a
  (`CUTE_DSL_ARCH`), recorded in dump.json and the KIR's `target`; it was refused
  (`tests/cute/test_frontend.py` `test_target_selects_the_dsl_architecture`,
  `tests/e2e/test_e2e.py` `test_cute_cases_compile_for_the_target`).
- TLX/Triton cases: a tensor argument may carry `"storage_offset": k`, a contiguous view k
  elements into a longer storage, whose data pointer is misaligned (a caller's slice), so the
  host's alignment checks and Triton's `tt.divisibility` specialization take that path
  (`tests/ttgir/test_translate.py` `CaseArgsTest`).
- Lean, relay and handoff channels: a CTA's roles run in an order where every putter of a relay
  or handoff channel precedes the roles that get it (`roleOrder`, a stable topological sort of
  the handoff plan's order). A relay passed on through a role (a CLC producer's tile ids, which
  the consumers read and hand on to a store role, through relay slots or a handoff channel)
  was read before its put whenever the consumers came first in role order, and every input was
  not decided, or, where the consumers put a handoff channel, the KIR was refused as "a role
  that puts handoff channels after a role that puts relay slots" (`tests/lean/gsync`
  `relay_chain`, `tests/lean/handoff_relay`).
- TLX/Triton translations (both, and the P0-6 pass): a metadata tensor may be a view (a
  1-D contiguous integer tensor at a storage offset, e.g. a slice of a range's offsets):
  its recorded contents are its own elements in index order, which the kernel reads at
  element offsets from its data pointer, so its loads are exact metadata `load`s as any
  metadata tensor's (the storage it shares with a written tensor is still judged whole).
  Before, `metadata tensor X is a view` refused the input in the P0 translation, and the
  P0-6 pass took its loads as uniform data, whose loops it translated by classes
  (`tests/ptx/test_integration.py` `MetadataProblems`).
- Float metadata: the case may give the contents of a floating-point tensor
  (`metadata_contents`, also as `{"at": {index: value}}`). A scalar load of one of its
  16- or 32-bit elements then reads the element's bits, and a float `setp`
  (`eq`/`ne`/`equ`/`neu`) of them against a constant is the exact comparison on the bits
  (NaN, signed zeros, `.ftz`), in the P0 translation and the P0-6 pass. A branch or trip
  count on such a flag (`tl.load(flag) == 1.0`) was data before
  (`tests/ptx/test_interp.py` `FloatMetadata`, `tests/ptx/test_nbar.py`
  `test_float_metadata_flag_is_exact`, `tests/ptx/test_integration.py` `GivenContents`,
  `test_nb_metadata_contents_given_without_records`).
- KIR change 41, metadata the launch writes: a metadata tensor may carry
  `"metadata_written": true` and then also be written (`gstore`, `gatomic`) or be a sync
  tensor. Lean records the elements its `load`s read, and on an input where a write or sync
  event of any CTA names one of them no spec is decided (`Eval.lean` `checkMetaWritten`, a
  model limit). The PTX translation marks a metadata tensor the kernel writes; before, the
  TTGIR and raw-PTX assembly refused the input, and under the gsync policy such a tensor
  became a sync tensor whose loads were refused outside a spin wait (`tests/lean`
  `metadata_written`, `gsync/meta_sync`; `kir_negative.py`; `tests/ptx/test_proto.py`
  `test_metadata_the_kernel_writes`).
- PTX translation, relay channels: a ring slot written as C's `%` by a constant that is no
  power of two (`i % 3`, which LLVM writes as `i - 3 q` with q a magic multiply) is keyed by
  the counter, as one by a power of two is: one key per lap. It was keyed by the remainder, so
  the second lap's write of a slot was a second write of one key, and the input not decided.
  A signed remainder needs the counter not negative: its bounds where they show it, else a KIR
  assume (`tests/ptx/test_proto.py` `RelayRing`, `RingRemainder`).
- PTX translation, handoff rings of several putters: a ring load that may read rings of one
  putter each that follow one another (consumer groups that each fill their part of a staging
  array a store role reads with one index) makes each of them a channel and is a get of the one
  holding its element, under a KIR assume that it holds one; a putter's store at an offset
  without bounds (the slot of a counter after its loop) is a put into its ring under a KIR
  assume that it writes one of its elements. Before, only the first ring was a channel, the
  read assumed it stayed there, and the other putters' writes assumed they missed it, so an
  input that reached the other rings was not decided (`tests/ptx/test_handoffs.py`
  `test_rings_of_two_putters_read_as_one_array`).
- P0-4: the landers' floors (the phase a landing of another role's slot is put in, by its issue
  order) use happens-before cuts computed from below (`Ledger.returnCutsBelow`, a least
  fixpoint over the arrivals and the transaction bytes before the cuts; P1-3's
  `returnCutsLeast` is its arrivals-only instance). Computed from above, CTAs that exchange
  partial sums each round, sending only after their empty slot collected the peers'
  acknowledgements of the last round, had the acknowledgements credited to nobody when the
  sender arms no slot: its copies were put a phase early and P0-4 was not decided ("phase 1
  receives 3072 bytes for expect_tx 2048"). A sender that does not wait for the
  acknowledgements stays not decided (`tests/lean/cluster_ack_rounds`).
- TLX dump: a tensor descriptor inside a tuple kernel argument is a leaf `<arg>.i`, expanded
  in place as Triton's launcher does (its CUtensorMap record, then `<arg>.i.shape.k` and
  `<arg>.i.stride.k`), and a launch through a CompiledKernel or the driver binds tuple
  arguments (`capture._device_params`, `_direct_values`). Both were refused
  (`tests/ttgir/test_ptx_capture.py` `test_tuple_with_a_descriptor`,
  `test_bound_launcher_of_tuple_arguments`).
- P1-2, P1-3: landings carry order on a slot whose lander attribution is proven (P0-4's
  transaction clauses hold under it, `SlotLedger.landersProven`: each landing of a lander,
  such as a peer CTA's shared::cluster copy, lands in the phase it is put in). A wait that
  returned for phase k saw every landing put in phases 1..k land, so happens-before raises
  each lander's `done` past them (`StoreReuse.landsCover`; a warp sync before the copy then
  orders the role's other lanes), and P1-3 shows such a landing complete before a generic
  access after that wait (`Core.landedByPhase`). Before, only the lock reading carried
  these orders, so CTAs that exchange partial sums through a ring of receive slots had their
  reads and the peers' copies into those slots ordered only in the lock reading (U1, U3:
  undecided); a peer that issues later rounds' copies before its waits keeps the race (the
  attribution does not hold; `tests/lean/p1_3` `peer_rounds`, `tests/lean/p1_2`
  `lander_handoff`).
- P1-2, P1-3: the arrivals that may precede a wait's return (the closures' `may`) and P1-3's
  landing test (`ProxyFence.returnCutsLeast`) also use the bytes a phase needs ("Bytes carry
  order", so far only for the landers' floors): a CTA that re-arms its own slot for a peer's
  multicast, as TLX's cluster launch control outside rank 0, runs no further than the
  responses it waits for. Its readers' releases of the previous response, and so the reads,
  now order the next try_cancel's landing, and the rank-0 CTA's own responses are shown
  landed before its reads; both were not decided (`tests/lean/p1_3` `clc_relay`).
- PTX translation: a CuTe work field may be read from a handoff record (get anchors,
  `{"get": text, "word": n}`): word n of the shared-memory read on a matching line, the
  variable its handoff get binds, as a scheduler relays a work item's batch index to the
  roles that use it (`tests/ptx/test_anchors.py` `test_get_anchors`,
  `tests/ptx/test_handoffs.py` `GetAnchors`).
- PTX translation: a global `ld`, `st`, `atom` or `red` through a select of two tensors'
  bases whose condition varies over the role's threads (not per warp in a CuTe role, which
  splits the role) is one access per tensor, each masked per thread by its arm's condition;
  nested selects give exclusive arms and the loaded values are each thread's own arm's.
  Before, such an access (a hand-written PTX prologue picking each thread's source tensor
  by `tid / 48`) was refused for an address without tensor provenance
  (`tests/ptx/test_mem.py` `test_select_between_tensors`,
  `test_thread_varying_nested_selects_between_tensors`).
- PTX translation: a global load of a part of one element (an `ld` of fewer bytes than the
  element, a divisor of its power-of-two size, at a byte offset provably a multiple of the
  load's size) reads the element floor(offset / element size) for P0-1, an element before the
  tensor for a negative offset; its value is data. Before, every sub-element access was
  refused (a host's byte-wise copy of an int32 tensor); a sub-element store, atomic or copy
  still is (`tests/ptx/test_mem.py` `test_sub_element_loads`).
- PTX translation: a TMA or bulk copy several lanes of a warp may execute is translated for
  CUDA 13.4's ptxas (13.4.92), whose issuing `tests/ptx/test_gpu_tma_issue.py` measured on a
  GB300 (sm_103a) and a GB200 (sm_100a); `tma.ISSUE_ONLY` names the targets of a compiler
  measured on some targets only (none now) (`tests/ptx/test_tma.py`
  `test_unvalidated_target_refused`).
- PTX translation: a CLC response ring whose stages lie apart (a struct of per-stage areas:
  each stage's response slot and mbarrier at a stride of its own, not TLX's contiguous
  arrays): the strides come from the sites' scaled offsets, the slot count from the
  mbarriers initialized at that stride; it was refused ("the ring's mbarrier array has one
  slot") (`tests/ptx/test_sync.py` `ClcRingApart`).
- KIR change 38, the ticket certificate: on a KIR whose claims are all last-arriver tickets
  (frontend/tickets.py), Lean evaluates the run once more per possible last claimer of each
  claimed word and, when every run matches the representative one (protocol traces, data
  accesses, verdicts), proves that the verdicts hold on every claim schedule
  (`#lkv_schedules`, `KV.TicketsCertified`); scripts/lkv.py then keeps those verdicts instead
  of reporting PASS as UNDECIDED. Fixtures: tests/lean/gsync `ticket_cert*`.
- P0-7, the representative claim order: a claim followed by syncs on lockstep named barriers
  (the parts of a split role, a warp-specialize fork barrier) is quiet when every role those
  syncs release, from the released instance on, is quiet too (`lockstepBar`, `claimQuiet` in
  Eval.lean; `tests/lean/gsync` `cluster_tickets_parts`, `cluster_tickets`).
- PTX translation, exchanges: a `cp.async` of integer tensor elements into shared memory, by
  every thread that may run it at a constant offset in each, is a write of the elements'
  values (`load(T, [index])`, 0 under ignore-src) that lands at the thread's
  `cp.async.wait_group` covering its group (or `cp.async.wait_all`); read back through an
  exchange after the wait and a barrier, the values are known (the tensor becomes metadata
  where they reach a root), unless another thread wrote those bytes since the last barrier
  (no value). Until it lands its bytes are unknown and a write of them races it; a copy in
  flight across a loop trip whose bytes the body reads through the model refuses the
  variant, and another role's exchange reads of those bytes are refused. Floating-point and
  1- or 2-byte elements stay asynchronous writes; the P0-6 pass lands copies the same way.
  Before, every `cp.async` was an
  unordered asynchronous write: a reduction over metadata a kernel stages with `cp.async` was
  data, and a branch on it refused the variant (`tests/ptx/test_exchange.py` `CpAsync`).
- PTX translation, exchanges across a role split by warps: each part of a CuTe role split by
  warps took no value another part's threads stored, so a thread-0 setup record broadcast
  through shared memory before the warps branch apart was data in the other parts. Now a
  part takes the whole role's values for the loads it ran before the split (the same run:
  once there and in the part, outside loop bodies, by threads that ran it there) and, at
  the split point, the elements the whole role knew there (written by other parts'
  threads: ordered by a later barrier of the role or the CTA). A later write of those bytes
  by another part still refuses the variant (`xchg.Split`, `seed`, `check`). Also: a branch
  the translation tries as one path makes only the bytes its arms' shared writes may touch
  unknown (it made every byte unknown); only a read the exchanges gave a value counts for
  the race checks; a loop body's write that an assume keeps off the read bytes does not
  race the previous trip's reads of them; and the previous trip's accesses are ordered with
  the next trip's head writes only when all of them are one thread's (writes of several
  threads joined in one footprint were taken as ordered with a reader among them)
  (`tests/ptx/test_xchg.py` `Splits`, `Trials`, `test_race_on_a_read_without_a_value`,
  `test_writes_of_the_previous_trip`, `test_write_without_static_bytes_in_a_loop`;
  `tests/ptx/test_exchange.py` `test_landing_after_a_read_without_a_value`,
  `test_in_flight_across_trips`). A limit: a replayed read whose value nothing needs still
  refuses another part's later write of its bytes.
- PTX translation: a mask `(a | b) == 0` (LLVM's integer test of `a == 0 && b == 0`, a CuTe
  scheduler's `cta_rank == 0 and lane == 0`) is split into `a == 0` and `b == 0`, so its
  CTA-uniform and lane parts separate. Before, an event under it was refused for a lane
  condition that depends on runtime values (`tests/ptx/test_interp.py` `MaskConjuncts`).
- PTX translation, claims: a claim under a thread-uniform condition of the mask (a CuTe
  scheduler's `if cta_rank == 0`, an `@p atom` of some CTAs) is a `gclaim` in a KIR `if` on
  that condition, its value bound to 0 before the `if`. Lean's claimers are the CTAs that
  claim. Before, it was refused "under a uniform mask" (`tests/ptx/test_proto.py`
  `test_claim_under_a_cta_uniform_condition`).
- PTX translation: a masked if's arm that holds a loop and that exactly one thread may run
  (a CuTe scheduler's `if lane == 0` loop) is translated as that thread: its values are
  uniform, so its loop is no divergent loop and may hold synchronization events (waits,
  arrivals, claims, asynchronous puts). Elect-dependent values stay elect-dependent, a
  value that reads the thread index again keeps the whole mask in its guards, and its
  `while` loops start only where the thread runs the arm. Before, such a loop's values were
  per-lane tables and it was refused as a divergent loop that synchronizes
  (`tests/ptx/test_interp.py` `OneThreadArms`).
- PTX handoffs, asynchronous puts (KIR change 36): an st.async of a word at a dynamic offset
  with bounds (a scheduler's ring of work slots, `slot = round % 2`) is a put into the ring
  its bounds give, at element (offset - lo) / 4, and a put under a thread-uniform condition
  without an elect symbol (a scheduler in CTA rank 0 only) is one of the CTAs where it holds.
  Before, only an st.async at a constant offset under a lane condition alone was a put
  (`tests/ptx/test_handoffs.py` `AsyncPuts.test_puts_into_a_ring`).
- P1-1 (R1): tcgen05.alloc's address read back after a full cluster barrier (CuTe's 2-CTA
  TmemAllocator: `barrier.cluster.arrive.release` and `barrier.cluster.wait.acquire` of
  every thread between the allocation and the read) is the allocation's address, as after a
  publishing named barrier: the allocating role's first cluster arrive follows its
  allocation, the reader's wait is its role's first, and every role's first cluster
  barrier operation is an arrive of every thread outside loops. Before, the read was data
  and its TMEM addresses refused (`tests/ptx/test_tmem.py` `PublishedByClusterBarrier`).
- PTX translation: a difference of two addresses of one tensor or shared symbol (a `sub`
  whose linear sum cancels each base, `(x + 16 tid) - x`) is the difference of their
  offsets, a plain integer. An inline asm that computes a shared offset from a global
  pointer (`smem + trunc(p - x)`, also shifted) then reads an exact shared address. Before,
  P1-3 refused it ("an address that is no shared-memory symbol plus an offset") and the
  P0 pass read it as data (`tests/ptx/test_proxy.py`
  `test_shared_offset_from_a_pointer_difference`).
- PTX translation: a masked arm that one thread runs keeps the elect symbols of the values it
  specializes to that thread. Before, a value computed by an elect.sync before the arm (its
  predicate) was taken as if lane 0 were the elected lane, so a store under it in thread 0's
  arm was issued unconditionally. Now it stays elect-dependent and the elected lane's rules
  refuse it (`tests/ptx/test_interp.py` `OneThreadArms.test_elected_lane_before_the_arm`).
- P1-1 (R10): a commit by another kind of thread than its role's cp/mma (thread 0's commit
  where the cp/mma are the elected lane's; the other lanes of an elect.sync) is a plain
  `arrive` at the commit, with a note, instead of a refusal of the role: it covers the
  cp/mma only if its thread is theirs, and which lane elect.sync elects is unspecified.
  As an arrive it is what it is where the threads differ, and earlier than where they are
  one thread, which only removes orders. Still refused: cp/mma by several kinds of thread,
  and such a commit to another CTA or by threads that depend on runtime values
  (`tests/ptx/test_tmem.py` `CpMma.test_commit_issuers`).
- P1-1 (R10): the plain arrive a commit becomes is counted once per issuing thread, as the
  commit was. The conversion ran after the role's arrivals were counted, so in a role whose
  other arrives are by all 32 lanes (threads_per_issue 32) thread 0's arrive counted 32
  arrivals and could complete 32 phases of a count-1 barrier: a consumer's later wait was
  taken as satisfied early and P1-1 reported a race the hardware cannot have (a false
  FAIL). The conversion now comes before the counting (`tmem.P1.r10`), so such a role has
  threads_per_issue 1 and its all-lanes arrive n = 32 (`tests/ptx/test_tmem.py`
  `CpMma.test_commit_by_another_thread_counts_once`, the Lean fixture
  `tests/lean/p1` `r10_plain_arrive`; the refusals: `test_other_thread_commit_refusals`).
- P0-4, KIR change 44: an `mbarrier.inval` of a slot other roles use too is decided. Each of
  their events on the slot must happen before the inval by sound happens-before (the ledger's,
  with the precise needs of the cuts from below; for an inval marked `joined`, also from every
  event of the other roles of its CTA), and the slot's asynchronous arrivals and landed bytes
  must complete in phases that surely completed before it (all arrivals within `K x count`, K
  the highest such phase, or none asynchronous; no bytes landing after phase K); an event that
  surely follows the inval is a FAIL, anything else not decided as before (with the reason). The
  PTX translation marks `joined` an inval of the warp-specialize default that follows every
  worker's fork barrier after its last mbarrier event (Triton invalidates its barriers after the
  dispatch's join). Before, any such slot was not decided (`tests/lean/inval_shared`,
  `inval_lifetime` `other_role` now PASS; `tests/ptx/test_captures.py`, `test_translate.py`
  `JoinedInval`).
- KIR change 47, TMA address arithmetic: `addr` may also be `"tma"`, the TMA unit's own
  address computation (a footprint's box positions times a tensor map's strides, their sum
  and base offset); where such a node wraps on a used lane, the global access's footprint is
  unknown (`Ev.tmaWrap`: a `not decided` P0-1 line, and its tensor's P0-3 coverage not
  decided), a model limit, instead of a certain P0-1 FAIL; the role goes on (`Eval.lean`
  `tmaWrap`, `globalOrWrap`; `Coverage.lean` `unknownStore`, `unknownTensors`,
  `unknownUndecided`; IR.lean's `addr` is `Addr`).
  CuTe's ragged descriptors shift the base back by 2^30 rows, so a coordinate times a large
  stride wraps modulo 2^64. `tests/ptx/test_gpu_tma_wrap.py` measured that the unit
  addresses the wrapped byte on a GB200 (sm_100a) and a GB300 (sm_103a); there the PTX
  translation models the wrapped address exactly (the offset modulo 2^64, then modulo
  2^(64 - k) for 2^k-byte elements: `tma.WRAP_TARGETS`) and P0-1 checks its bounds;
  elsewhere it marks the footprint's arithmetic `"tma"`, in bytes too, with a check of a
  negative base offset. Every analysis reads the `Ev.tmaWrap` as the access of an unknown
  element of its tensor: a write of any element for KIR change 41's metadata check, the
  access's own kind for the claims' release test and the P1 landing searches
  (`tests/lean` `tma_wrap`, `tma_wrap_exact`, `tma_wrap_forms`, `tma_wrap_meta`;
  `kir_negative.py`; `tests/ptx/test_tma.py` `test_footprint_marks`,
  `test_wrapped_address_targets`, `test_footprint_of_a_wrapped_address`).
- KIR change 45, TMEM accesses in an arm of a branch on data: the PTX P1 pass runs an arm of a
  branch on data of tcgen05.ld/st/wait and register arithmetic only (straight-line, as a lazy
  rescale's `if min(a) < 1.0:` of a TMEM accumulator) as if taken, its `tmem` events marked
  `maybe` (`"arm"` when an unpredicated wait of the access's kind follows it in its arm) and
  its waits `maybe`, instead of refusing the branch; the registers the arms set are data at
  the join (`Translator._maybe_arms`). P1-1: an `"arm"` access completes at the role's next
  wait of its kind, any other access only at a wait that is not maybe, so the decision with
  the maybe accesses present also holds when an arm does not run; a pair unordered even
  under `lock` with a maybe access (U3) and an out-of-range maybe access are undecided,
  never FAIL, and so is one a maybe wait would order had its arm run (`completesAny`: a plain
  access completed only by a maybe wait). `pairs` keys the `"arm"` accesses' runs apart
  (their `done` may precede a plain access's before them) (`TmemReuse.lean`, `SelfCheck.lean`;
  `tests/lean/p1` `maybe_arm`, `maybe_arm_mixed_cf/_mf`; `kir_negative.py`;
  `tests/ptx/test_tmem.py` `MaybeArms`).
- P1-1 (KIR change 45): a test pins that every wait an `"arm"` TMEM access may complete at
  runs whenever it is in the trace: a predicated wait in the arm is emitted under its
  predicate's `if`, and one on data refuses the branch (`tests/ptx/test_tmem.py`
  `MaybeArms.test_predicated_wait_in_an_arm`; `_maybe_marks` documents it).
- PTX exchanges: a `cp.async` that `xchg.cp_async` does not follow (floating-point data or
  1- or 2-byte elements, no constant offset per thread) is in flight until a
  `cp.async.wait_group` that covers its group lands it, as its threads' write of unknown
  values over its footprint (`xchg._copy_in_flight`, `State.pending`), instead of an
  unordered write that refuses any exchange whose bytes it may touch: a write of its bytes
  while it is in flight races it, and a copy in flight at the end of a loop trip refuses the
  variant where the next trip reads its bytes with a value. After a join that loses the place
  of a committed group, `cp.async.wait_group 0` lands its copies (`State.merged`). Tests:
  `tests/ptx/test_exchange.py` `CpAsync`.
- P0-6 pass: a symbol an exact loop carries is one value over the role before warp splitting
  too where its entry value is and each back edge leaves it so (else the loop is translated
  again with it not so), as a class loop's symbols are. Before, it never was, so a decision
  computed from it counted as a part's own, the parts of a split role signed the keys of
  the repeated regions it reached apart (`#n`), and Lean could not pair a barrier they
  share there: P0-6 undecided where it was decided before the carried symbols
  (`tests/ptx/test_nbar.py`
  `CarriedSymbolTest.test_symbol_one_value_over_the_role_before_splitting`).
- PTX translation: a value one part of a role split by warps stores and another part reads
  after a barrier of the role (a last-arriver ticket that thread 0 broadcasts in a role the
  P1 pass splits at thread 0's mbarrier arrive) is relayed: the variant refused for data is
  translated again with KIR `rput`/`rget` of the element at that barrier, its slot the
  part's count of arrivals there (`frontend/ptx/xchg.py` "Relays", `references/frontend_ptx.md`
  "Exchanges"). Only where every use of the barrier's id is a sync of the role's threads
  that orders them; a part arriving at another instance reads an unwritten slot (Lean: a
  limit). A part's own read of an element it relays is ordered with the writes of a part
  that reads the relay there, which no other exchange orders. Before, the reading part's
  value was data (`tests/ptx/test_xchg.py` `Relays`).
- KIR change 38, the ticket certificate of P1 KIRs: an outcome may cross to another part of a
  split role through a relay; on a run without takes whose outcome branches stay in their CTA,
  every CTA is evaluated as the last claimer of every subset of the words it claims, and each
  such run must hold the P1 specs the representative run holds (`certifyP1`, capped; in a
  cluster only when no outcome branch holds a named barrier); named barriers private to the
  parts of a split role count as private (`tests/lean/p1` `ticket_tmem*`,
  `tests/lean/ticket_rules.py`).
- The ticket certificate of P1 KIRs (KIR change 38) refuses an outcome branch that holds a take
  of a tagged word (`gwait`, `gtake`), and every run it evaluates must hold no take (`noTakes`):
  its runs re-evaluate the CTAs whose turns change from the representative run's stores, so a
  take of a store another CTA's branch makes on another schedule would read the start value
  instead (`tests/lean/p1` `ticket_take_branch`, `tests/lean/ticket_rules.py`).
- KIR change 48, part stores: a `gstore` may carry `part`, a byte count below and dividing
  its tensor's element size. Its offsets then count `part`-byte units, so each lane writes
  bytes [u * part mod elem_bytes, + part) of element floor(u * part / elem_bytes). P0-1
  checks that element. P0-3 counts the bytes of the elements part stores write
  (`Coverage.Ledger.parts`, `once`): each byte exactly once and no plain store of the
  element. A byte written twice or never, or a plain store as well, fails it. The PTX
  translation emits a part store for a plain `st` of part of an element at a byte offset
  provably a multiple of its size, which was refused before as a sub-element access
  (`tests/lean/part_stores.kir.json`, `tests/ptx/test_mem.py`
  `test_sub_element_stores`).
- PTX translation, mbarriers: an `mbarrier.init` count that is no value of the launch (it
  depends on the CTA, a tensor's contents or a value the kernel computes, e.g. CuTe's 2-CTA
  GEMM's `130 ^ 2 * (ctaid.x & 1)`) refuses the variant. Before, the KIR barrier's count
  named a role's value, and `frontend/kir.py` rejected the KIR as an error
  (`tests/ptx/test_mem.py` `Barriers.test_init_counts_of_the_launch`).
- PTX translation: a plain read of a sync word outside a spin wait (a whole word at a constant
  offset, no handoff ring's get) is a metadata load of the word's launch-time contents, as
  FlashAttention's scheduler reads `mSchedCounter[1]` beside its claims of `mSchedCounter[0]`:
  the tensor is metadata and `metadata_written` (KIR change 41, whose `gload` of such a word
  frontend/kir.py now accepts), and the read is refused where a sync event of the translation
  may name its word. It was refused (`tests/ptx/test_proto.py` `SyncWordReads`,
  `tests/lean/kir_negative.py`).
  CUDA 13.4's ptxas (13.4.92), whose issuing `tests/ptx/test_gpu_tma_issue.py` measured on a
  GB300 (sm_103a) and a GB200 (sm_100a); `tma.ISSUE_ONLY` names the targets of a compiler
  measured on some targets only (none now) (`tests/ptx/test_tma.py`
  `test_unvalidated_target_refused`).
- PTX translation, P1-2/P1-3: the induction variables' bounds only narrow a bulk store
  source's or an async-proxy landing's static bounds (`bulk._range_iv`). A source without
  static bounds stays checked on each input (`misses`). Before, its induction footprint
  stood in as a static bound, and that footprint can be as wide as the counters' types
  allow: a variant was refused where it covered an mbarrier object or tcgen05.alloc's slot
  that no input reaches (`tests/ptx/test_bulk.py` `InductionBoundsOfSources`).
- P0-6 pass: a class loop's fixed point starts a register its header writes before any read
  on every path (a copy of the loop counter) as uniform rather than at its value before
  the loop, which reaches no read: a branch after a loop whose exit is uniform on that
  copy (LLVM's overflow guard `count > 2^31 - 2` behind a CLC loop) is an `nb_rep`
  region. Before, the copy took the class of whatever the register held before the loop
  (each thread's value, or none), and the branch's barriers were `nb_open`
  (`tests/ptx/test_nbar.py` `test_header_copy_of_a_uniform_loop_counter`).
  such run must hold the P1 specs the representative run holds (`certifyP1`, capped; in a
  cluster only when no outcome branch holds a named barrier); named barriers private to the
  parts of a split role count as private (`tests/lean/p1` `ticket_tmem*`,
  `tests/lean/ticket_rules.py`).
- Per-CTA barrier counts (KIR change 49): a barrier's `count` may read `pid` and `nprog`, one
  value per CTA, which P0-2, P0-4 and the P1 ledgers use for that CTA's slots
  (`BarrierInfo.countAt`). The PTX translation gives a barrier its `mbarrier.init` count
  inline where that reads only params, constants and the CTA's ids, e.g. CuTe's 2-CTA GEMM's
  `(2 * (ctaid.x & 1)) ^ 130`, which it refused before; a count that reads a tensor or a value
  the kernel computes is still refused (`tests/ptx/test_mem.py`
  `Barriers.test_init_counts_of_the_launch`; `tests/lean/p0_2` `cta_counts`,
  `cta_counts_decl`, `cta_counts_tx`).
- KIR change 36, asynchronous puts into a ring and by an elected lane: Lean records an
  asynchronous put for the round of its role's landing on the slot right before it, not for
  its number among the puts of its element, so the elements of a ring that share one slot are
  read in the round they were put (they were a limit: `tests/lean/handoff` `async_relay_ring`).
  The PTX translation takes an st.async by the lane `elect.sync` picks in a role of one warp
  as a put (one issuer, constant destination CTAs, values the same in every lane, read with
  its elect predicate true), as a CuTe scheduler relays its work item to each CTA of the
  cluster; it was a write of the channel (`tests/ptx/test_handoffs.py` `AsyncPuts`).
- KIR change 50, storage spans: a global data tensor may carry `alloc`, the elements of its
  recorded storage around its base. P0-1 takes a read inside them but outside the tensor
  as in bounds, with a note ("inside the storage, outside the view"); writes and the other
  specs keep the tensor's elements. The CuTe PTX translation emits it from the storage and
  byte offset the dump records, where the storage extends past the view: a read of data
  the host packs right behind a tensor in the same allocation was a P0-1 FAIL
  (`tests/lean/storage_span.kir.json`, `tests/lean/kir_negative.py`, `tests/cute/test_core.py`
  `StorageSpanTest`).
- PTX translation: handoff rings of a stage struct (each stage's fields a constant stride
  after the last stage's, beside other data): a ring's elements are the words its stage
  stride apart, so the fields are ring channels of their own, a load reads the field at its
  residue, and a write beside them (per-lane data in the same stage) touches a field only
  where its bytes may meet the field's words modulo the stride; a get or put whose offset is
  not the field's word plus multiples of the stride by its form assumes it is one. Before,
  the fields' rings overlapped as intervals and none was a channel
  (`tests/ptx/test_handoffs.py` `Records.test_rings_of_a_stage_struct`,
  `Records.test_strided_ring_accesses_assume_its_elements`).
- PTX translation: a bulk copy (global -> shared) of a size of the model, a count times a
  constant chunk of whole elements (the rows a tile holds times its row bytes), is that
  many copies of the chunk in a KIR loop; beside handoff channels it misses them under a
  KIR assume. It was refused (`tests/ptx/test_tma.py` `Bulk.test_g2s_of_chunks`).
- Lean: a model limit no longer hides a certain out-of-bounds access. When a role stopped at
  an out-of-bounds metadata load or sync access, having bound only values the input fixes
  (`RoleTrace.exact`), a later limit in its CTA (a reader's handoff get the stopped putter
  never recorded) keeps P0-1's FAIL with that access as its counterexample; the other specs
  stay undecided as before (`references/specs.md` "Evaluation errors";
  `tests/lean/handoff` `putter_oob`, `putter_oob_get`).
- The cursor certificate (`lean/KV/Cursors.lean`): on a KIR with representative claims that
  the ticket analysis refuses, as work-index claims whose value picks the next work item (a
  persistent scheduler's cursor), `#lkv_cursors` evaluates every order of the fetch-adds:
  each run pins the claims made so far to positions in their word's order, a claim with no pin
  stops its role, and each role stopped so gives a run with its claim pinned to its word's next
  position, deduplicated by pin map, under a cap of 512 runs (one per prefix of an order; an
  input whose representative claim counts already give more orders than that is refused before
  any run). It certifies the input when every complete run reads exactly 0..N-1 per word and
  holds every spec the representative run holds;
  `scripts/lkv.py` then keeps its PASSes (the ticket certificate is read first; a FAIL stays
  witnessed by the representative schedule). A representative run that fails, e.g. a claimer
  stopping before its turn runs past the work, still gives no certificate (`tests/lean/cursors`;
  `tests/lean/cursors/enumerate.py` against a brute force; `tests/e2e/test_e2e.py`
  `test_cursor_certificate_keeps_the_passes`).
- `scripts/lkv.py` runs the certificate commands of a KIR with representative claims (the
  ticket certificate's `#lkv_schedules`, the cursor certificate's `#lkv_cursors`) in a Lean
  file of their own, `<variant>.cert.lean`, beside the checks' files: a certificate may
  evaluate hundreds of runs, and a timeout or failure of its file now only leaves the inputs
  not certified (their PASSes UNDECIDED, with the reason) instead of turning every verdict of
  the checks' file into an ERROR. `emit_lean.py` keeps them inline by default (`certs`)
  (`tests/e2e/test_e2e.py` `test_certificate_file_failure_leaves_inputs_uncertified`,
  `EndToEnd.test_certificate_file_timeout`).
- The cursor certificate's pinned claims bind an imported value (`St.imported`), as the
  representative claims do, so no role's access after its claim counts as certain on every
  execution (`RoleTrace.exact`); the certificate keeps no verdict of a run that stops or fails,
  so its results are unchanged (`tests/lean/cursors/enumerate.py`, `Cursors.exactClaimers`).
- A claim on a sync word that the input starts at another value than 0 (its metadata contents,
  KIR change 41) is a limit of the model: the claims count from 0 (KIR change 18), so such an
  input's verdicts could rest on other claim values than the launch's (`tests/lean/cursors`
  `start_value`).
- Handoff reads the barrier ledgers show (KIR change 32) are checked with each cluster's context
  built once (`Handoff.Ctx`): its roles' waits, the putters' arrives and puts indexed, and the
  arrivals that may precede each read and arrive from `mayPrecedeCuts`' fixpoints, warm-started
  over a role's positions, instead of per read a scan for its cluster, its waits again, its
  putters' traces scanned and `arrivalsMayPrecede` from the start; `waitBounds` sorts a role's
  waits with a merge sort (`Array.qsort` is quadratic on a role's slot-by-slot runs). Same
  verdicts and lines; the self-check compares `Handoff.problem` with the reference
  (`problemRef`).
- `KV.Profile.run` evaluates a kernel with asynchronous handoff puts (KIR change 36) a cluster
  at a time, its putter roles first, as `evalAllAsync` does (`evalClusterWith`, which both
  share), where its readers of another CTA's puts stopped at the second CTA, and prints the
  resident memory after each phase.
- P1-2 and P1-3 in bounded memory: P1-3's pair search tallies its pairs per (kind, generic
  access line, async access line), with the first pair and the number of the others, instead of
  listing them (`ProxyFence.pairAgg`; a cluster of a large kernel has hundreds of millions,
  their number growing with the square of the trace), and classifies each class of plain
  generic access (its role, its position among the role's other events, its thread, CTA and
  kind of write) once per async access (`ProxyFence.breakpoints`); P1-2 and P1-3 let go of each
  cluster's view once its decision and part of the report are taken from it (`withPairs`,
  `summarize`), where they held every cluster's view until the report. The verdicts and report
  lines are those of the pair lists, which the self-check compares (`KV/SelfCheck.lean`).
- The barrier ledgers of a run's clusters (`Run.ledgersPar`, `Run.ledgersP1Par`) map a
  cluster's roles in parallel only where the run has fewer than 32 clusters or the cluster holds
  at least a 32nd of the run's events (`ArrayMap.forCluster`), else one after another: tasks
  that spawn tasks and wait for them made lean's worker pool start a thread per waiting task
  (thousands with thousands of small clusters). `ledger`, `classify` and `mayBeforeReturn` take
  the map to use (`ArrayMap`, a map with its proof that it equals `Array.map`); every two are
  equal, so the ledgers are the same (`ledger_arrayMap`, `Run.ledgersPar_eq`).
- Evaluation: the closed form of a global access's affine offsets (`affEval`) also takes an
  `and` with a uniform mask of the low bits, where every lane lies under the mask, and a `shl`
  by a uniform amount below the width, where no lane wraps. Raw-PTX tile loads whose address
  ends in such a mask (`& 0x7fffffffffffffff`) took the lane-by-lane evaluation before. The
  traces are the same (the self-check compares the lane-by-lane run, `Ctx.ref`).
- `Run.collect` (a spec's lines about every event, the CTAs in parallel) is specialized at each
  call site (`@[specialize]`: there the per-event function is a direct call) and makes no closure
  for an event without lines (`pushLines`). The CTAs' tasks called one shared closure per event
  and made one capturing the run per event, whose reference counts, touched from every task,
  made the parallel collection several times slower than a sequential one. `Run.collect_eq`
  still equates it with `collectRef`.
- P0-1's report: an event's counterexample and note lines (`Bounds.eventIssues`, `eventNotes`)
  make no closure per event, and a spill note's text only for a segmented tensor. Where the
  decision accepted every event (`eventsOkPar`), the report skips the event lines
  (`Bounds.issuesWith`), which are then empty (`Bounds.eventsIssues_of_ok`, from
  `eventIssues_of_ok`: an event `eventOkB` accepts has none), so a passing run's lanes are checked
  once. The self-check compares the report with the lines computed as before (`eventIssuesRef`,
  `eventNotesRef`, CTA after CTA).
- P1-3 and P1-2: a large cluster's pair search runs in chunks, in parallel tasks where the
  cluster is large (`ProxyFence.pairAgg`: the async accesses; `StoreReuse.pairs`: the writes),
  merged in the order of one pass; a kernel whose one large cluster held most of the P1 time ran
  that search on one thread. The results are the same (`pairAgg_arrayMap`, `pairs_arrayMap`;
  the self-check compares both with their references).
- Evaluation: the roles of a CTA that put no handoff or relay channel run in parallel tasks, from
  the CTA's records and relay slots at their place in the role order, in a run of at most 16 CTAs
  or clusters and in a cluster whose putters' pass holds at least a 16th of the run's (KIR change
  36); the roles that put channels run one after another as before (`evalRolesPar`). A run whose
  work is in one cluster or in few CTAs left most threads idle. The traces are the same (the
  self-check compares the run of one pass, `evalAllRef`).
- P0-1's decision (`Bounds.eventsOkPar`) cuts a role trace of a CTA that holds at least a 32nd of
  the run's events into 32 chunks checked in parallel tasks, each on a host copy of its own,
  where the trace's work (an event and each lane of a global access, `eventWork`) is at least
  2^20 (`chunksFor`, `eventsOkChunks`). With a greedy CLC schedule one CTA runs almost every
  tile, and its events were checked one after another in a single task. The chunks give the
  plain loop's result (`eventsOkChunks_eq`), so `eventsOkPar_eq` is proved as before; the
  self-check compares 2 and 3 chunks with the plain loop on every trace.
- P0-3 (and P0-5's coverage part): the passes over every event run per CTA in parallel and make
  no closure per event: whether no store has an unknown footprint (`Coverage.allEvents`, proved
  equal to the sequential pass, `allEvents_eq`), whether part stores exist at all (`anyPart`: if
  none, every target is decided over intervals without a pass per target, `partFrees_eq`), which
  tensors stores of unknown footprint write, and the outside-region lines and notes, where an
  event's kind is tested before any call. A CTA's written intervals are sorted with touching
  neighbours joined (`coalesce`, the same integers: `perm_coalesce`), so the sort and sweeps of
  the run see fewer. Where the shared decision holds, the report skips the counterexample lines,
  which are then none (`Coverage.okIssues_of_ok`). `Coverage.okIv_eq` still proves the decision.
  Same verdicts and reports.
