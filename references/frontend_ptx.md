# PTX translation (Layer 1, both families; the default)

The PTX translation turns the kernel's PTX, the code its compiler hands to ptxas, into KIR
(`kir.md`) instead of the compiler IR, with one core shared by both frontends and no
hand-written model of the kernel. It is the default of both families; `--frontend legacy`
translates the compiler IR instead: the TTGIR of a TLX/Triton kernel
(`frontend_ttgir.md`), the CuTe DSL MLIR of a CuTe one (`frontend_cute.md`). It still
refuses some kernels and constructs the legacy translations handle and has known gaps
("Refusals", "Limitations"). `run` passes the choice to `to_kir` as `LKV_FRONTEND`
(`legacy` or `ptx`; unset or empty is the family's default, `ptx` for both; any other
value an error), which also selects it when set in the environment of `run` (the default
of `--frontend`) or of a frontend's `to_kir` run by hand.

Everything around the translation stays: the case files, the dump (it records the PTX and
the launch records below whichever translation runs), the variant names (plus
`<spec>@cluster<dims>` for a TLX launch's all-preferred cluster geometry),
`kir/report.json`, the family's checks and the report. The KIR has `ir` `"ptx"`, the
frontend's log shows `[to_kir] LKV_FRONTEND=ptx: translating the PTX`
(`logs/to_kir.log`), and report.json `translation` (report.md:
the `translation` line at the top) names the translation of the run. The PTX translated
is the one the dump writes: TLX `<spec>.ptx` next to each `<spec>.ttgir`, CuTe
`ptx/NN_<digest>.ptx` per variant.

The host adapter of each family (its dump) runs the real host code on a CPU and records
the PTX of every compiled kernel and the facts of every launch (TLX/Triton:
`frontend_ttgir.md`; CuTe DSL: `frontend_cute.md`, which also give the case formats).
The core (`frontend/ptx/`, pure Python stdlib) turns one kernel's PTX and launches into
Facts: roles with their KIR bodies, barriers, the tensors touched and written, the scalar
params read, the TMA descriptors. The family's `to_kir` assembles them into KIR with its
own names, inputs and checks. The op table is `ir_ops_ptx.md`. Tests: `tests/ptx/`
(stdlib, also the GPU tests, which skip without a GPU).

```
case file + exported sources
  | dump (host adapter): host code on CPU, launches intercepted, the real compiler down to PTX
  v
dump.json: per compiled kernel its PTX; per launch a LaunchRecord (grid, block, cluster, parameters)
  | frontend/ptx/translate.py
  |   parse.py     PTX text -> functions, instructions, .loc chains, inline-asm scopes
  |   cfg.py       basic blocks, the shape check, roles (the Triton warp-specialize dispatch)
  |   regions.py   region tree: ifs, loops, the blocking mbarrier wait
  |   interp.py    thread model, slicing, partition refinement: KIR statements per role
  |   ops.py       op table; event rules in mem.py, tma.py, sync.py, cluster.py, tmem.py (P1),
  |                bulk.py (P1-2, P1-3) and proxy.py (P1-3)
  |   anchors.py   the case's work anchors
  |   p1specs.py   the P1 specs, why one has nothing to check, report.json's statuses and "p1"
  |                entries: shared by both frontends' to_kir, their legacy translations too
  v
Facts (or the refusal that stopped the variant)
  | frontend/ttgir/to_kir.py build_ptx | frontend/cute/to_kir.py PtxVariant.assemble
  v
KIR, `ir` "ptx", written only if frontend/kir.py accepts it; a P1 KIR from a second pass
(P1-1, P1-2 and P1-3, both families); the P0-6 KIR from a pass of its own (nbar.py, both
families, either translation); each again for a TLX launch's all-preferred geometry
```

## Launch records

Both dumps add to dump.json, per launch, a LaunchRecord (`frontend/ptx/launch.py`): the
PTX entry, grid, block, cluster, dynamic shared memory, launch attributes and every kernel
parameter (kind `ptr`, `scalar`, `tensormap` or `aggregate`, size, alignment, name,
value; struct fields; a decoded CUtensorMap and the tensor its address lies in). CuTe
records also name the kernel, its PTX file and the target, which the TLX dump keeps with
the specialization. The parameter list is checked against the PTX `.entry` (count, kind,
size, alignment of every parameter); any difference fails the dump. The launch attributes
are `pdl`, `cooperative` and `preferred_cluster`; a TLX record also has
`func_attributes` when the host set function attributes on the launched kernel before
the launch: `{"required_cluster": [x, y, z]}` (frontend_ttgir.md, dump.json and patch
13). A launch whose `required_cluster` differs from its `cluster` is refused (a gap:
which of the two the hardware uses is not modeled, so the geometry LKV would check may
not be the one that runs; `to_kir.check_required_cluster`, both TTGIR translations, the
P0-6 and the P1 pass); an absent attribute is the launch's cluster.

Parameters are named by position, never by guessing from addresses: TLX by the jit
argument names in Triton's own parameter packing (a host descriptor expands to its
tensormap and its shape and stride arguments; two scratch pointers come last); CuTe by the
trace (`jit_params`): a parameter that passes a jit argument through names that tensor,
also when it is empty (data pointer 0) or passed under two names, and a computed one (a
descriptor, a view, a struct of pointers) names the tensor its address resolves to among
the arguments it is computed from; a computed pointer inside that one tensor (a view at
an element offset, which may differ per launch) names it with the KIR param
`param<i>_<off>.off`, its element offset in each launch. A TVM-FFI launch passes no value
for the environment stream: the dump marks that compile parameter (`env_stream`) and the
launch's values bind to the other parameters in order, wherever the stream sits (a dump
without the mark: the trailing parameters if they agree with the `jit_params`, else the
one choice that does). A pointer no tensor can be named for exactly is
unnamed: its value is Data, so an access through it is refused (slice soundness).

A scalar parameter (or struct field) that `ld.param` reads is a KIR param holding the
bits it reads, whatever its type (`mem.Memory._param_value`; one of 8 or 16 bits is an
`i32` param with them zero-extended, as `expr.lower_narrow` carries a narrow register):
an integer instruction on it computes on those bits, a float `setp` of it against a
constant is the same comparison on them (`interp._float_compare`, as for float metadata,
"Memory"), and any other float instruction on it gives Data. So an input's value of such
a param is those bits (kir.md, `params`): the recorded bytes of a CuTe or raw-PTX launch,
and for a TLX/Triton launch its host value packed as Triton's launcher packs the
parameter's signature type (`launch.host_bits`, `launch.record_value`;
`frontend_ttgir.md`, "PTX translation"): an fp32 scale of 0.18 is the param value
0x3E3851EC, not 0, so `if scale != 0.0` takes the branch the GPU takes. An argument whose
bits are not known (a float of no recorded type, a value its type cannot hold) refuses
the input instead of a guess.

CuTe host code encodes its TMA descriptors in software; the decoder reads the tiled
CUtensorMap layout (checked against the driver's `cuTensorMapEncodeTiled`,
`tests/ptx/test_gpu_tmap.py`) and refuses any unknown bit. CuTe DSL 4.4.2's encoder
writes 2 where the driver writes 0 in `w1[0:4]` (no KIR meaning; the test checks the two
encodings otherwise agree); DSL 4.6.1's writes only `w0`-`w7`, so the adapter zeroes
`w8`-`w15` and records them as `unwritten_words`. Element strides other than 1,
interleave and im2col are refused. TLX descriptors are not decoded: the record carries
what Triton's launcher would encode (base, shape, strides) and the box, swizzle and
element type of the kernel's `tensordesc_meta`.

## Locations

KIR `loc` is `path:line` of the innermost `.loc` frame (along the `inlined_at` chain) in
the exported sources; an instruction without a `.loc`, or with line 0, keeps the previous
one.

* TLX: `fbcode/<path below src_root>:line` (the dump keeps the PTX's source paths with
  `TRITON_PRESERVE_PTX_SOURCE_PATHS=1`), or `<name>:line` in a generated source the dump
  recorded (frontend_ttgir.md, "Generated sources": the `.file` that names it is mapped to
  the dump's copy, a source like the files below src_root); an event without such a line
  is an error (a compiler switch rewrote the locations).
* CuTe DSL 4.6.1: `<path below the source root>:line`; the instructions of an inline asm
  block take the location where the block starts (the DSL gives them synthetic ones).
* CuTe DSL 4.4.2: its PTX names the wrong source files (one `.file`, the kernel's, for
  lines of DSL library modules too), so only line numbers are used, read in the kernel's
  own source file; a `.loc` on a blank or comment position, or past the line's end, is
  skipped. A line can still belong to another file, so these locations are **best
  effort**: the variant's `kir/report.json` entry has `"loc_quality": "line_only"`,
  report.json `loc_quality` lists it, report.md's environment section says so, and a
  `where` work anchor matches by line.

P1 `tmem` events of an MMA carry `site`: the closest preceding line in another file than
the DSL helper the MMA is located in (a heuristic, for the report only).

## Control flow

`cfg.py` splits the PTX into basic blocks and admits only the shapes real kernels have:
reducible flow, every exit edge of a natural loop leaving to one block, exactly one
`ret`/`exit`. A `brx.idx` is the Triton dispatch (below; its index is the state byte, an
8-bit `ld.shared`) or a switch (LLVM's jump table of a select chain or `switch`), which
`cfg.lower_switches` rewrites into the compare chain `@(i == k) bra T_k` (the last target
when no case matched); the interpreter requires the index to be provably in range (its
interval, or in each warp of a role or warp split for an index of the warp id, as in a
dispatch switch; out of range is undefined in PTX), for a table of one target too, and a kernel
that already has a register or label named like the chain's (`%__sw<line>_<k>`,
`$__sw<line>_<k>`) is refused. A natural loop whose exit edges leave to several blocks
(a `break` on one condition and the loop's own test) is first rewritten into one leaving
to one block (`cfg.lower_loop_exits`): each block that leaves the loop, through one arm
of its conditional branch, sets a new register to the index of that arm's exit block right
before its branch and goes to a selector chain instead (`@(idx == k) bra X_k`, the last
exit block when no index matched), which goes on to the exit block of the index the
leaving block set: the same paths. The index is carried out of the loop like any
register, and the selector is an `if` on it after the loop. A block that leaves a loop
otherwise (a jump table) and a kernel that already has the selector's names
(`%__lx<line>_<k>`, `$__lx<line>_<k>`) are refused. A cycle entered other than at its
header is made reducible by node splitting (`cfg.build_split`, every translation): its
entries in reverse postorder, the first the header; for each other entry the blocks of the
cycle it reaches without passing the header are copied (`<block>~<k>`, the same
instructions) and its predecessors outside the cycle enter the copy, so every path runs
the same instructions in the same order. LLVM makes such cycles when it merges identical
blocks: CUTLASS pipelines' `try_wait` before a loop and at the end of each iteration
(quack's GEMMs), the exits of two inlined spin loops. A loop that then exits to several
blocks, one of them the start of a path that only returns to its header (a test LLVM rotated
into one path), gets a copy of that path inside it. More than 64 rounds are refused.
Anything else (a guarded `ret`) is refused naming the lines. An unguarded `trap`
ends its block, which goes on at the other successor of its one predecessor, a
conditional branch, as if the trap were not reached: Triton places a
`tl.device_assert`'s failing path after the `ret` (`call __assertfail; trap;`, a KIR
`assert false` under the failing threads' mask), CuTe writes `if x: trap()`. A trap
reached otherwise is refused.

`regions.py` builds a tree per role: an if runs from its branch to the immediate
post-dominator; a loop has a header, one iteration as its body and one exit block (several
exit edges to it join through an exit flag; after the rewrite above, the selector); a block reached on two paths that meet only
later is emitted on each path. `interp.py` translates it:

* An if with a condition uniform over the role is a KIR `if`; registers that differ at the
  join become `select`s (or variables assigned in both arms, which keep the trailing zeros
  both arms' values share: an mbarrier address after a guarded loop, its exit value or its
  entry value, keeps an exact index). A thread-varying condition
  is a mask: both arms are translated in place, events carry the mask, registers merge by
  `select`, and a divisor or metadata-load index under the mask is replaced where the mask
  is false, so a path not taken never stops the evaluation. A predicated instruction is a
  one-instruction masked region. A branch whose arms only set registers controls no event,
  so its condition may be data (e.g. `if tmem_addr != 0: trap()`).
* A loop is a KIR `for` only if it is an exact signed i32 counted loop with constant
  bounds; any other loop is a `while` on its exit flag with a budget, `max_iters` (TLX
  65536, CuTe the case's `max_iters`, default 4096). Exceeding the budget is an
  evaluation error (ERROR), never a pass. The registers a loop carries are variables
  assigned in parallel on every back and exit edge, their kinds widened to a fixed point.
  The specs read traces, not loop shapes: a `for` is only cheaper to evaluate.
* A loop under a thread-varying condition (inside a masked if's arm) runs for the threads
  of the mask: its events carry the mask, and its registers merge at the if's join as
  any. A loop one of whose back or exit edges is taken by some of the threads that run it
  (a grid-stride or per-thread strided loop, `for i in range(tid, n, threads)`; an exit
  on a thread's own data) is a divergent loop: a `while` that runs while some thread does,
  with a per-thread family `act` (the thread runs this iteration), each register in a
  per-thread family, the body's events under `act`. An edge commits its registers on the
  threads that take it alone (`select`), and those threads stop running the iteration (at
  a back edge, until the next one; at an exit edge, the loop), as the threads of a warp
  run apart on the GPU; after the loop each thread's registers are the values at its own
  exit. Its body may not hold a synchronization event (an mbarrier operation, a barrier,
  TMA, tensor memory, a handoff, a global synchronization): refused, as such an event
  needs every thread of the role or a protocol the per-thread iterations do not model.
* A masked if's arm that holds a loop and no elect.sync, and that exactly one thread t of
  the role may run (the mask's thread-varying part is false in every other thread: a CuTe
  scheduler's `if lane == 0` loop), runs as t (`Translator._run_masked_arm`): every
  register holds its value in t (its elect symbols kept: which lane elect.sync elects is
  unspecified, so a value that depends on it stays elect-dependent and keeps the elected
  lane's rules; a register the arm does not write keeps its value from before the arm),
  its mask is the thread-uniform part and t's condition there (thread-uniform: e.g. the
  lane's activity in an enclosing divergent loop), with `%warp == w and %lane == l`
  keeping its events to t's, and the thread-uniform values it computes are guarded
  without that thread condition (`value_mask`): they are t's, read by t alone, as the
  if's join selects them by the arm's condition, which only t meets. A thread-varying
  value there (the arm reads `%tid` again) keeps the whole mask in its guards, so other
  lanes evaluate none of its loads. Its loops are then uniform (no per-lane family, no
  divergent loop), so they may synchronize; a `while` among them starts only where t
  runs the arm (its `go` slot starts as the mask's uniform part). Two or more threads
  that may run it keep the rules above.
* After a loop, a register that every back and exit edge leaves at one loop-invariant
  value is that value (LLVM rematerializes `mov r, 0` or `mov r, %tid.x` in a loop body
  and reads it after the loop).
* The carry flag of `add.cc`/`addc` and `sub.cc`/`subc` lives within a basic block
  (`ir_ops_ptx.md`, "Values").
* The blocking wait loop around `mbarrier.try_wait.parity` is one `wait`
  (`ir_ops_ptx.md`, "mbarriers").
* A peek (`regions._peeks`) is a `try_wait.parity p, [a], ph` (acquire) outside a wait
  loop whose result only decides whether a later wait runs, as CUTLASS's
  `consumer_try_wait` / `producer_try_acquire` and Triton's first try before its wait loop
  emit. Its result flows through flags: p, and the registers an unguarded `mov.pred d, f`,
  `not.pred d, f`, `selp.u32 d, 1, 0, f` (or 0, 1) or `setp.{ne,eq}.b32 d, f, 0` of a flag f
  writes, each holding "the peek succeeded" or its negation on every path; any other writer
  of a flag
  sets a constant (`mov.pred d, imm`, or a move of a register that only such movs write).
  A flag is read only by those moves and by branches `@f bra T` / `@!f bra T` that are
  taken exactly when the peek succeeded, each ending its block, whose fall-through runs
  register computation only (op table class value; no register it writes is live at T)
  into the header of a wait loop whose exit leads to T through empty blocks. A peek that
  succeeded saw the phase complete, so the wait it skips would return at once if it waits
  on the same mbarrier and phase: the peek is translated as failing (p false), role
  variables follow per flag the mbarrier offset and phase of the peek whose result it
  holds (or that it holds a constant), and each such wait gets a KIR `assume` that its
  flag holds a constant or the result of a peek of the wait's mbarrier and phase (an input
  where it does not is undecided). The model's wait is later than the hardware's
  successful peek, so it orders less. Any other `try_wait` outside a wait loop is refused.
* A delay loop is translated as nothing (`regions.Delay`): a natural loop that reads a
  timer special register (`%clock`, `%clock_hi`, `%clock64`, `%globaltimer`,
  `%globaltimer_lo`, `%globaltimer_hi`), holds only branches, `nanosleep` and integer value
  rows (no memory access, event or warp collective), and in which every register written
  and every branch condition derives from a timer read in it, so nothing but the time
  changes from one trip to the next (TLX's staggered starts, `while clock64() - t0 < d:
  pass`). The model has no time and the loop no other effect; its registers are Data after
  it, and it is trusted to end (its exits compare the advancing timer with values from
  before it). Any other loop that reads a timer is a loop as above, where the timer value
  is data (a branch on it refuses the variant).
* A timed poll is translated as nothing too (`regions._poll`, a Delay with `loads`):
  Triton's `while (seen < target) & (timer() < deadline): seen = atomic_add(cnt, 0)`, the
  add of 0 compiled to a relaxed load, a rendezvous that only times the kernel. Besides
  what a delay loop holds it reads global memory with strong loads (`.relaxed`,
  `.acquire`, `.volatile`) at addresses it does not compute, and broadcasts what they read
  in the warp (`shfl`, `vote`); every register it writes derives from a timer read in it,
  such a load or a constant; and its one exit edge, at the end of every trip, is taken once
  the timer passes a deadline from before the loop (`@!p bra` with p = t & x, or `@p bra`
  with p = t' | x, t a timer read `setp.lt` the deadline). Its registers are Data after it,
  and the branch that skips it on the first test controls no event (`Translator._inert`).
  Each load's address must have one value for every thread and be one that an access of
  the role before the loop, in the same statement list and by threads that surely run,
  has (`Translator._polled`), so its bounds are checked there; else the variant is refused.
  Its convergence is trusted like the delay loop's end: every lane leaves it after the same
  number of trips.
* A spin on shared memory is translated as nothing too (`regions.Spin`,
  `Translator.run_spin`): a natural loop of one block, or of one and a block of just `bra`
  back to it, holding only integer value rows, `nanosleep` and unguarded scalar strong
  loads (`.relaxed`, `.acquire`, `.volatile`) of shared memory (`ld...shared{::cta}`),
  each at an address that is the same on every trip (a symbol, a register the loop never
  writes, or one the trip writes before the load from such registers alone), with no warp
  collective, timer or performance counter, and whose exit test derives from those loads:
  only another thread's write of the words ends it (`while ld.acquire(counter) <= done:
  pass` on a counter another CTA bumps with `red.release.cluster.shared::cluster.add`).
  The model has no shared-memory values, so its registers are Data after it (a root they
  reach refuses the variant), and its end is assumed, not checked: each spin's role, loc
  and PTX line are in the P0 KIR's top-level `spins` (kir.md change 29), on which lkv.py
  reports a P0-2 or P0-7 PASS as UNDECIDED (`specs.md`, "Undecided specs"). Its exit test,
  each load an unknown value (the same in every thread and trip), must be the same in
  every thread that runs it (thread 0 alone under a thread condition, or several threads
  with one test), on every trip until the loop's registers repeat (at most 4); else, or
  where it reads data from before the loop, the variant is refused. Nothing orders other
  roles after it (no event: the specs' happens-before never rests on it). In the P1 pass
  each load is the `smem_read` of its word (P1-3), issued where the spin is. Any other
  loop with such loads is a loop as above, whose exit on data refuses the variant.
* Counter words (KIR change 35): a P0 pass whose spins on shared memory load one 32-bit
  word each, at an address the same constant in every thread (symbol plus offset), is
  translated again with those words as counters (translate.py `_with_counters`). A word
  stays one where every write that may touch its 4 bytes (`_footprint`, every kind of
  `interp.SHARED_WRITERS`, mbarrier arrays; in this translation a CuTe swizzle of an address
  below its symbol's alignment stays exact, `bulk.unswizzle`, as in a P1-2 pass, and a write
  whose offsets have no static bounds is assumed, a KIR assume on each input, to miss the
  words of its region) is its zeroing, a scalar 32-bit `st.shared` of 0 under no data
  predicate (`ctr_init`), or an add of a value that is no data:
  `red.shared::cluster.add.u32` through a mapa address (`ctr_add` with `cta`, the rank),
  or a local `red`/`atom.shared.add.u32` (`ctr_add`); any other write drops the word
  (`interp.CounterBreak`) and the rest is translated again, so a word whose writes do not
  all follow the pattern keeps its spins translated as nothing. A spin on a counter word
  whose loop goes on exactly while `word cmp bound` (sle, slt, ule, ult; the comparison as
  setp wrote it, operands in either order or negated, for both loop forms) with a bound
  that reads no loaded value and is the same on every trip is a `ctr_wait`, and no
  `spins` entry; any other test keeps the spin translated as nothing. P0-2 decides the
  counter events (specs.md "P0-2"). The P1 pass has no counters.

## Threads and roles

Within a role, a thread-varying value is an integer expression over LANE, WARP and the
elect symbols; a value is uniform if substituting every thread of the role gives one
result (exact BitVec folding plus exact intervals). Shuffles, ballots and warp
reductions substitute lanes, and a value computed from per-lane loads and shuffles is a table of 32 per-lane
values, so warp-cooperative code (a varlen tile scheduler's per-lane `cu_seqlens` loads,
prefix sums and ballots) is exact. Each bound entry keeps the trailing zeros of its value,
so an address offset read through the table stays a provable multiple of its elements. The block must be (32k, 1, 1), and every launch of a
variant must have the same block and cluster. A mask is split into its thread-uniform and
thread-varying conjuncts (`interp._conjuncts`): the operands of its `and`s, by De Morgan
the negated operands of a negated `or`, and `(a | b) == 0` as `a == 0` and `b == 0` (LLVM's
integer test of `a == 0 && b == 0`, a CuTe scheduler's `cta_rank == 0 and lane == 0`).

* **TLX/Triton.** A kernel without a warp-specialize dispatch (the switch loop's `brx.idx`
  or compare chain, or the direct dispatch, below; a switch `brx.idx`, "Control flow", is
  none) is one role, `default`. A warp-specialized
  kernel's dispatch must match Triton's protocol item by item, on the CFG and reaching
  definitions (not on adjacent instructions): `wid = shfl.sync.idx(%tid.x >> 5, 0)` and a
  branch on `wid < D` of either polarity; the worker switch loop (optional `setmaxnreg`,
  `barrier.sync 1`, `ld.shared.b8 s, [smem + wid + K]`, then the out-of-range bypass and
  `brx.idx s`, or, with at most 3 worker states, the chain of `s == v` branches LLVM
  lowers the switch to); the default role's immediate stores (a vector of immediates
  too) of every worker's state before its first fork barrier and of the exit state
  before its last; a fork-barrier count that no path changes (a fork barrier: barrier 1
  without a thread count, as `barrier.sync`, `barrier.sync.aligned` or `bar.sync`). Each
  branch condition must be the only result of its `setp`. A generic write of shared
  memory (through `cvta.shared`) or an `atom`/`red.shared` in such a kernel is refused:
  the state bytes are checked against `st.shared` only (the direct dispatch below has no
  state bytes and refuses neither). Each worker runs the switch loop twice, into its
  state and into exit, so state k's role `partition<k>` is the code before the dispatch,
  one pass of the loop header and the region from target k back to the header, then
  `ret`; `default` is warps 0..D-1. The exit state's target is the block of the `ret`,
  holding nothing else but bulk async-group waits (`cp.async.bulk.wait_group{.read} N`,
  N an immediate: a compile-stage hook may put one before the `ret` so that the bulk
  stores finish reading shared memory before the CTA exits); every role runs them last,
  as on the GPU: a `bulk_wait` of each role in the P1 passes (P1-2 completes the role's
  bulk groups with it), nothing in P0. A state whose region only synchronizes (padding)
  has a role only if its translation emits an event (a cluster kernel's padding warps
  arrive on the cluster barrier, "Clusters, tcgen05, CLC"). A failing item refuses the
  kernel and names the item. A branch on the warp inside a role is a mask.
  A dispatch may run no round (item rounds, cfg.py): the default decides once, at a
  branch outside every loop, on every path and before any fork barrier, whose two sides
  meet only at `ret`; one side runs the protocol above, the other stores the exit state
  for every worker before its one fork barrier and returns (a TLX kernel with an early
  exit when no work is left). Nested `if`s around the warp_specialize (`if expert < 8:`
  then `if n_steps > 0:`) make a chain of such decisions, each before the next on every
  path, each with its own zero-round side (LLVM's merged exit sequence is copied for
  each branch to it). Its workers then pass the header
  once, read the exit state and return. The default's branch condition is the decision
  (with a chain, the round's side of each, a later one evaluated only where the earlier
  ones take theirs: a KIR select): it must be one value of the launch (parameters,
  program id, metadata: a weak integer load of a tensor), else the variant is refused
  (data, or a value that differs between the default's threads: the workers learn it
  from the state bytes only). Each worker's
  region is a KIR `if` on it (the code before, the header's first pass included, runs in
  either case), so on an input where the default takes the zero-round side no worker
  event runs; the P0-6 pass does the same (and refuses a decision that is data).
  The direct dispatch (no state bytes, no switch loop) is matched too. Triton emits it
  for a module with one warp_specialize (`tlx.async_tasks(exclusive=True)`, the
  single-warp-specialize lowering: every region ends in `ret` after the barrier that
  follows its captures' loads) and, since upstream #12664, for any single warp_specialize
  that dominates the return (the default and the workers meet at a join barrier after
  their regions; the captures' barrier comes first only if there are captures). Items:
  the entry as above; the worker side's first block with
  a fork barrier (outside every loop; `barrier.sync 1`, optional `setmaxnreg`, pure
  instructions) ends in the first link of a chain of branches whose conditions compare
  wid, or a value computed from it by `mov` and integer `add`, `sub`, `and`, `or`, `xor`,
  `shl`, `shr` with immediates (LLVM's switch lowering: a warpgroup test `wid & -4`, a
  range `wid - k`, a bit `1 << wid`, or a jump table on `wid - k` behind a range check,
  which `cfg.lower_switches` makes such a chain), with an immediate (any comparison and type; each
  later link pure but for the `setmaxnreg` of a register group, with the previous one as
  its only predecessor); each
  worker warp follows the comparisons, evaluated at its warp id, to its partition's
  first block (warps that reach one block through different links are refused, unless it
  only synchronizes: that padding block has a role per path, and per run of consecutive
  warps, as when the empty regions of several padding partitions all branch to their
  join). Every partition region has n - 1 fork barriers on every path to `ret`, the
  default n = 2 or 3 (3: captures and a join), and the regions share no
  block with the default, the dispatch or the code before it but the `ret` block. When
  every worker warp runs one partition no test follows the worker side's fork barrier:
  that partition is the worker side from its first fork barrier, n on every path to
  `ret`. Roles:
  `default`, then `partition<k>` numbered by first warp, the partitions that do more
  than synchronize first, padding last (Triton gives larger partitions the lower warps,
  so k is the TTGIR partition index where the warp counts do not grow in TTGIR order).
  Captures: Triton passes the values a partition captures through shared memory: the
  default stores them before its first fork barrier, each worker loads them between its
  first and second one (both protocols). A worker's `ld.shared` there of bytes the
  default stored gets the stored value (byte by byte, so a capture split into bytes is
  put back together) if every thread of the default runs the store (no predicate or
  thread condition, branch on a uniform condition or loop around it, but the decision of
  a dispatch that may run no round, on its round side, under which the workers load it:
  a store of only some threads may land before another thread's earlier store of the
  bytes, or not happen) and its value is one value in every thread that
  depends on nothing but the launch (parameters, program id, shared symbols, metadata;
  also an address's bits: LLVM stores a pointer at an offset that is no multiple of 8 as
  two 32-bit halves, the high one shifted out of the address, and a worker that loads
  both and puts them together gets the address, "Values and slicing");
  otherwise the load is Data as any shared load (so is a worker's load before its region
  in a dispatch that may run no round). A load whose address picks one of up to 8
  constant offsets by conditions the same in every thread of the worker (LLVM's select
  of a capture slot by the CTA's cluster rank) gets the select, by those conditions, of
  the values stored at each, if every byte of each is such a capture (each counts as
  read). Every other write of shared memory
  reports the bytes it may touch, over the threads that may execute it, whichever lane
  `elect.sync` elects (the bounds of its offsets plus its size; any byte where an offset
  depends on the elected lane): `st.shared` (an unknown address, a condition, a value of a
  role, a worker's, the default's after its first fork barrier), `stmatrix` (a 16-byte
  row per address-giving lane), `atom`/`red.shared`, generic `st`/`atom`/`red` through
  `cvta.shared` (a direct dispatch does not refuse them) or a data address (any byte),
  the landings of TMA loads (the
  hardware box; any byte through a packed sub-byte descriptor, whose shared-memory copy
  may be wider than its packed bytes), bulk copies and `cp.async`, a CLC response (16 bytes),
  `st.async`/`red.async`, `tcgen05.alloc`'s address slot, `tensormap.replace` of a
  staging buffer and `mbarrier.inval` (the op-table rows that write shared memory are
  interp.SHARED_WRITERS, by kind, the table every model of those writes dispatches on:
  the captures, the P1-2 pass and the tensormap staging buffers; tests/ptx/test_captures.py
  checks the table against them, and that each reaches a capture hook and a P1-2 rule). The bounds come from interval arithmetic, including masks and the ring-buffer
  index `x % k` as LLVM writes it for any x (`x - ((x + b) & -k)`, `x - q k` with q a
  multiply-high quotient, its multiplier a 32-bit one): bounds on the arithmetic, no
  claim about the quotient, and none where the arithmetic may wrap at its width. Such a
  write before the workers' loads makes the captured bytes it may touch unknown (all of
  them if its address is no shared symbol plus an offset); roles are translated one
  after the other, the default first, so such a write of a byte another role already
  read refuses the kernel, unless its bounds come from a varying offset (not a constant,
  nor one that varies by lane under `elect.sync`): it is then assumed to miss the known
  captures, as a write
  without static bounds below (a ring of DSMEM slots ending where the captures begin has
  bounds that cover them). A write after its role's second fork barrier (counted on its
  path: each arm of an `if` from the count before it) follows every worker's loads,
  unless it lands in another CTA's shared memory (`st.async`,
  `red.async`, a shared::cluster bulk copy or reduce, a multicast TMA, bulk copy or CLC
  response): no barrier of the CTA orders that one, so it counts wherever it is issued.
  An asynchronous write (a landing, a CLC response) may land after a later store: the
  default records no capture over bytes an earlier asynchronous or remote write may
  touch, but those it was assumed to miss (below; per instruction and role, the role's
  last translation counting). A write whose offsets have no static bounds (an offset LLVM carries
  strength-reduced through a loop, unrelated to the counter it was derived from) keeps
  the captures under KIR `assume`s (kir.md change 16; `a shared write misses the
  warp-specialize captures [lo, hi)`, per executing thread) that its bytes miss each
  run of known captures, evaluated on every input. Such a write over a capture is no
  certain violation (it may land after the workers read it), so where the assumption
  does not hold the role stops there: the input is undecided, not a FAIL (P0-1..P0-5,
  P1-1, P1-2: `specs.md`, "Undecided specs"; P0-6 too: the P0-6 pass reads the captures by
  these rules, "The P0-6 barrier pass"), and the report
  names the assumption. An mbarrier object changes at all its events but waits (some
  asynchronous, some from another CTA, at an index that may be loop-carried): after
  every role, each mbarrier array's bytes (a PASS needs every index in range) must miss
  every capture a worker read, else the kernel is refused. A translation that splits the
  default into runs of warps (an interp.SplitWarps: the P1 pass at an mbarrier event that
  part of it issues, "P1 pass", "Roles"; policy gsync at a global synchronization event;
  the P0-6 passes) translates each part from the top, each from the capture state the
  abandoned translation of the whole started from, in warp order: a part's store
  (every thread of the part) keeps a byte an earlier part stored only if it stores the
  same value there and its own earlier asynchronous writes miss it (the earlier part's
  later writes made the byte unknown or assume they miss it); another value, or a byte an
  earlier part left unknown, is unknown, as the parts' stores are not ordered.
* **CuTe DSL.** Partition refinement: a role starts as every warp of the block; a branch
  condition, mbarrier address, remote CTA rank, named-barrier id or count, or a select
  between two tensors that is uniform within each warp but differs between warps of the
  role splits it into warp ranges, each translated again. Roles are `warps<a>_<b>`; code
  before the dispatch belongs to every role that runs it.

## Values and slicing

PTX is not SSA: registers are mutable slots, a `mov` on a loop latch is the loop-carried
copy. A register holds an exact integer expression or Data: a value the model drops
(floating point, shared- and tensor-memory contents, data loads, an address transformed
by bit operations). A shared address under a constant mask that keeps every bit its
symbol's declared alignment 2^k does not fix, (sym + off) & M with M's bits k and up all
one, is exact: sym + (off & M) (`cluster.masked`; LLVM folds an offset into the address
before an alignment mask, e.g. (sym + 184995) & -352 with sym aligned to 1024 is sym +
184992). An address's bits are data that keeps its exact expression
(`interp.AddrBits`): shifts, `and`/`or`/`xor`, integer `cvt` and `mov` packs carry it, and
where the bits all come back to their places in one address (`expr.unsplit`: an i64
address stored as two i32 halves and put together again, `(hi << 32) | lo`, an identity of
the BitVec arithmetic) the value is that address again. A difference of two addresses of
one base (a `sub` whose linear sum has, for each tensor or symbol, coefficients that sum to
0: `(x + 16 tid) - x`) is the difference of their offsets, a plain integer
(`mem.difference`): an inline asm that computes a shared offset from a global pointer,
`smem + trunc(p - x)` (even shifted), reads an exact shared address. A difference of two
bases' addresses stays an address (their distance is not known). Nothing is emitted for a value until
a root needs it: an event operand, a branch condition, an address, a predicate, a barrier
field, a work anchor (a loop slot's `let`s are bound at every back and exit edge; those
nothing reads are dropped once the role is translated, translate.py `_drop_dead_lets`).
Then each thread-uniform subexpression is bound by a `let` at its instruction's location
(a value of 8 or 16 bits, which KIR carries as its zero-extended i32 value,
`expr.lower_narrow`, in that form).
Data that reaches a root refuses the variant (`data value from <origin> reaches <use>
(slice soundness)`): the frontend never guesses a dropped value (a value handed off
through shared memory: "Handoffs"; one exchanged between the threads of a role:
"Exchanges"). A node evaluated only inside a `select` arm (a
predicated instruction's result, a `selp` operand: where the arm is not chosen, its
metadata load or division must not stop the evaluation, nor its wrap be reported) is never
bound ahead of that arm by a plain `let`; one that an instruction computed, or that the
roots use twice, is bound by a lazy `let` (`kir.md` change 42), evaluated at the first read
of its variable, so only where its arm is chosen.

`addr` (P0-1's wrap check): after translation every add, sub, mul, shl and trunc whose
value reaches a global offset, a TMA coordinate or a metadata-load index through any
chain of `let`s (loop-carried induction variables included) is marked. A lazy `let`
such a value reads is copied into one named `<var>_a`, which those reads name and which
alone is marked (unless only they read it: then the `let` itself is), so that its other
reads record no wrap, as the expression inlined there would not. Each role is marked on
its own: roles number their variables apart, so one name in two roles is two variables (a
lazy `let` bound twice in a role, or in two roles' bodies, is refused as an error). Not marked: the
nodes of a `mul.hi` expansion (magic-number division) and of a sign extension or signed
bit field. The other expansions are built so that no marked node wraps where the
instruction does not: bits that `brev`, `bfi`, `prmt`, `shf`, `vote.ballot`,
`%lanemask_*` or a `mov` packing registers move into the sign bit come from shifts of
sign-extended fields (or logical shifts), and 64-bit `mul.hi`, `.sat`, `sad` and the
carry flag are computed where nothing wraps. In `(x + c) << k` LLVM keeps only the low
bits of `c` that survive the shift (`(n - 2) << 7` may become `(n + 0x1FFFFFE) << 7`),
so the intermediate wrap is judged on the constant closest to 0 with those low bits: the
rewrite reports no wrap the source does not have (and a hand-written such address with a
huge `c` is not reported either).

## Handoffs

A value one role stores in shared memory and another reads after an mbarrier wait (a
mailbox: a work header) is Data to the reader, so a branch on it refuses the variant. When
the translation is refused that way, the stores of every role are looked at
(`Kernel.handoff_cands`). A role here is a TLX/Triton partition, or in a CuTe kernel one run
of warps of a role (`warps<w0>_<w1>`, `Translator.hname`: CuTe's roles are ranges of warps
split where their code branches on the warp); the first translation of a CuTe role goes on
past such a refusal in one run of warps to the later runs (`split_role`'s `keep_going`),
whose stores may put the value, and then refuses with the first. A candidate is a 32-bit
store of one value, the same in every thread of the role, under no mask or under a condition
on the thread index alone that holds for some thread of the role (a one-lane store, CuTe's
`if lane == 0`: `Translator._put_mask`; no elect symbol, data or parameter in it), whose
bytes are the same in every warp of the role
(`st.shared.{b,u,s}32` at an address the same in every thread; `stmatrix
.m8n8.x{1,2,4}.shared.b16`, not `.trans`, whose lanes 0 .. 8x-1 address 16-byte rows that
are one run of bytes). Bytes stored that way by one role only, overlapping no other such
bytes, are a channel, named `<region>+<offset>` (`%extern+219392`: the region of the
`.extern` variables, which all start at the dynamic shared memory, is `%extern`), and the
variant is translated again with them (translate.py):

* such a store of exactly a channel's bytes by its putter is a `handoff_put` of the stored
  value (kir.md change 17). Any other write that may touch a channel (the shared writes
  the warp-specialize captures follow, `st.shared` and `stmatrix` included, and the
  mbarrier arrays) refuses the variant; one whose offsets have no static bounds gets a
  KIR `assume` that its bytes miss the channel. For these footprints a swizzle of an
  address below its symbol's alignment keeps the address exact (`bulk.unswizzle`, as in a
  P1-2 pass: CuTe's swizzled staging buffers, x ^ ((x >> S) & mask)), and a footprint that
  may touch a channel or has no static bounds is taken again with the basic induction
  variables' bounds (`Translator._handoff_footprint`, `iv_bounds`; an arithmetic shift
  right by a constant keeps its operand's bounds floored, so LLVM's sign bias of an
  x >= 0 is 0);
* a 32-bit load under no mask of words of a channel after an mbarrier wait of the loading
  role (`ld.shared.{b,u,s}32` at an address the same in every thread, `ldmatrix` by the
  `stmatrix` rule) is a `handoff_get`: its destinations hold the value it binds. The
  loading role may put that channel itself or others (kir.md change 28): a role that reads
  one channel and puts another (a relay of a header from a loader through a second role)
  lets the translation with channels find new candidates, and the variant is translated
  again with the larger set while a round adds channels, at most 4 times
  (`translate._HANDOFF_ROUNDS`; past that the round's refusal stands).

A **ring** (a queue of words a putter fills one at a time, e.g. a work queue indexed by a
loop counter modulo its length): a `st.shared.{b,u,s}32` by the putter rule at an offset the
same in every thread but no constant, whose offsets have static bounds [lo, hi - 4] with
every offset lo + 4k (exact), is a candidate of the bytes [lo, hi) (`Kernel.handoff_rings`);
its bounds may use the basic induction variables (below, `Translator.iv_bounds`: a loop
counter i >= 0 makes LLVM's i srem n an element index in [0, n)), and where those give
none, the loop variables and remainders by any constant (below, `affine_bounds`); bounds
that rest on a signed remainder's dividend being >= 0 make every put and read of the ring
assume that it lies in the ring (a KIR `assume`: an input where it does not is undecided). Its loads are the
`ld.shared.{b,u,s}32` by the load rule at an offset the same in every thread but no
constant, by the constant of the offset's top-level sum (with a strength-reduced pointer's
constant part, which a loop slot keeps outside: the element it starts at) when a ring's
bytes hold it (`Kernel.handoff_ring_loads`). Such bytes put by one role only and read by
another make a ring channel of (hi - lo) / 4 elements; in the second translation a ring
store of exactly its bytes by its putter is a `handoff_put` with `index` (offset - lo) / 4
(kir.md change 22), and a ring load a `handoff_get` with that `index` after a KIR `assume`
that it lies in [0, n) (a read outside the ring stops the role: UNDECIDED). Lean keys a
ring's values by element, so a put of one element needs no order with a read of another.

*Strided rings* (a stage struct: each stage's fields `stride` bytes after the last stage's,
the fields of one stage side by side, with other data beside them): a ring store's offset
whose one non-constant term is a stage index times a constant S > 4 (a multiple of 4; the
nested product, as `sync._scale`) gives its ring that stage stride
(`Kernel.handoff_ring_steps`, None where its puts disagree): its elements are the words
lo + k S only (a store whose constant lies at another residue gives its ring none). Two
such rings of one region with the same stride whose starts differ modulo S never meet
(translate.py `_strided_apart`), so each field of the struct is a ring channel of its own
(the channel keeps n = (hi - lo) / 4, element (offset - lo) / 4); a load counts for it and
gets from it only with its constant at lo modulo S (`Channels.steps`). A get or put of it
whose offset is not lo plus multiples of S by its form (its terms that are no multiples of
S sum to lo modulo S) carries a KIR assume that (offset - lo) is a multiple of S
(`Translator._stride_assume`: a dense offset with an aligned constant may name a word
between the elements, which no put of the channel holds and which other writes may touch;
an input where it does stops there, undecided). A record read or put of several words, and
an asynchronous put of several, are never its gets or puts (its words are not adjacent), a
chain of rings read as one array (below) never includes one, and another write of its
region touches it only where its bytes in some
thread, without its terms that are multiples of S, may meet [lo mod S, + 4) modulo S
(`Translator._misses_ring_words`: each thread's remaining offset bounded, no wider than
S); anything else keeps the interval rules.

Rings of **several putters read as one array** (the staging rings of consumer groups, each
filling its own part of one array a store role reads with one index): a ring load may also
read the rings of one putter each that follow one another (each starting where the last
ends) from the one holding the start of its bounds, inside them, or, where its offset has no
bounds, from the one holding the constant of its offset (`Kernel.handoff_ring_spans`,
`handoff_ring_open`). Each of them is then a channel, and in the second translation the load
is the `handoff_get` of the channel holding its element (offset - lo) / 4 of their bytes,
under the condition that it does, after a KIR `assume` that the element is one of theirs; the
value is bound before the gets (`Translator._ring_chain`). A putter's store of one value at an
offset without bounds (a ring slot of a counter after the loop that stepped it, merged with
its entry) is a `handoff_put` into its role's ring, when the role puts exactly one ring of
that region, after a KIR `assume` that it writes one of its elements
(`Translator._unbounded_put`).

A **record** (several words a putter writes together, e.g. a tile's coordinates; a ring of
records): `st.shared.v{2,4}.{b,u,s}32` at an offset the same in every thread whose source
registers each hold one value over the role, or a `stmatrix.m8n8.x1.shared.b16` (not
`.trans`) whose lanes all address one 16-byte row and whose lanes 4k + w (k = 0 .. 7)
hold one value v_w in every warp (lane t's register is word t % 4 of row t / 4: all eight
rows are those words), by the putter rule otherwise (`Translator._record_put`). At a
constant offset its bytes, at a dynamic offset with static bounds [lo, hi - 4W] and every
offset lo + 4W k (W words), the bytes [lo, hi), are a ring candidate. Its reads are
`ld.shared.v{2,4}.{b,u,s}32` and `ldmatrix.m8n8.x1.shared.b16` (lane t gets word t % 4 of
its one row) at an offset the same in every thread, by the load rule, found by the
constant of the offset's top-level sum as ring loads (`Translator._record_get`), and the
32-bit loads of one word at a constant offset (a `handoff_get` with that element's
constant `index`). In the
second translation a record put of exactly a ring channel's bytes by its putter is one
`handoff_put` per word, word w with `index` (offset - lo) / 4 + w, and a record read one
`handoff_get` per word, after a KIR `assume` that its words are elements of the ring
unless the offset's static bounds show it.

**Basic induction variables** (`Translator.iv_steps`): the variable of a loop translated
as a KIR `for` (lb + step x t on trip t < trips), and a loop-carried register that one
unguarded `add r, r, c` of the loop writes (c an immediate) and that enters the loop with a
constant value (an integer, or an offset from a slot's base), which holds entry + c x t at
the start of trip t; every back edge must show exactly that step, else it is no induction
variable (and the loop is translated again if a bound rested on it, dropping the handoff
candidates its aborted attempt recorded). Within the trip budget
(a `while`'s max_iters, past which Lean errs, a `for`'s trips) its bounds are those of
entry + c x t when they stay inside its signed width; after the loop its slot holds an exit
value, at most one step further (a ring's last put after the loop, at the counter).
Two of one loop with steps a and b, a dividing b, keep v = ev + (b / a)(u - eu), which
`iv_bounds` substitutes before taking bounds (LLVM's `base + b * i` strength-reduced into a
pointer stepped beside the counter i), and a x - (a 2^j) (x / 2^j) (the quotient
truncated, LLVM's signed division) of an x >= 0 lies in [0, a (2^j - 1)]. These bounds
serve only the rings above, P1-2's objects written outside the events and the store
sources and landings checked against them (`P1-2 pass`), and the footprints of the shared
writes in a translation with channels (above); other footprints keep `bounds`.

Where they give a ring none, `affine_bounds` (`Translator._ring_bounds`) takes every
uniform loop-carried slot whose back edges add a constant (`Translator.iv_affine`: one
`add r, r, c` writes it in the loop, or a `mov r, t` of one `add t, r, c`, LLVM's counter
whose next value the loop also tests; every back edge must show the step, as above),
whatever its entry. Two of one loop with steps a and b, a dividing b, keep
v = ev + (b / a)(u - eu), whose entries cancel when v's entry is b / a times u's plus a
constant (LLVM's pointer `base + 16 i` stepped beside the counter i from a value the
loop does not know); u is tried as each variable of the loop. In the linear form of the
result a term a x beside a term -a d q, q the quotient of x by a constant d (LLVM's
`mul.hi` division: unsigned, `(x M) >> (32 + s)`, d = ceil(2^(32+s) / M) when
M d - 2^(32+s) times 2^32 - 1 stays below 2^(32+s), so that q is x / d for every x
(Granlund and Montgomery); signed by 2^j, `(x + bias) >>s j`, the quotient truncated;
signed by another d, `mul.hi.s32` plus its sign bit, whose remainder x - d q `_rem_magic`
bounds for x's bounds), is a times the remainder: [0, d - 1] for the unsigned division,
and for the signed ones, x >= 0 taken when x's bounds do not show it (the bounds are then
not exact: the accesses assume the ring). A constant entry gives a
variable entry + step x t over the trips.

*Rings in the CTA's own words of a sync tensor* (frontend/ptx/gring.py): a scheduler role
may hand its claimed work item to the others through a few words of global memory only its
CTA uses (the claim cursor `WorkCtr[0]` makes the tensor a sync tensor, whose reads outside a
spin wait are refused, "Global synchronization"), e.g. `WorkCtr[1 + 2 pid + k % 2]` stored
between a pair of mbarriers. A ring's words have the element offset `A + B pid + x`, x in
[0, W) by its bounds, W <= B, pid the CTA's index on x (every launch's grid one row of
CTAs), the extension of a 32-bit sum taken term by term only where no term or sum wraps; no
two CTAs then share a word. A 32-bit store of one value the same in every storing thread,
by threads known at translation time and at least one, is a candidate put of its words
besides its `gsig` (which keeps the store's bounds checked); a 32-bit load of such words by
every thread of a role after a wait of its own a candidate get, which without its channel
raises a DataRoot (the later roles are translated for their puts, then the variant again).
With the channel (one putter role, another role reads, no other candidate in the tensor),
the put is a `handoff_put` and the get a `handoff_get` of the element x, the channel named
`%g:<tensor>+<A>`; any other write of the tensor (a store, an atomic) that may reach the
rings' words (at or above A) is refused. A get that finds a value reads a word a put of
the same window in the same CTA stored, so its bounds are those of that put.

**Asynchronous puts** (KIR change 36). A cluster's scheduler often relays the work item it
decodes to every CTA of the cluster: lanes 0 .. n-1 of one warp each expect the record's
bytes on, and `st.async ... mbarrier::complete_tx::bytes` it into, the CTA of their own rank
(`mapa` by the lane index; quack's CLC scheduler, a claim scheduler). Such an st.async of a
32-bit word or a vector of them, at an offset the same in every thread, under a condition on
the thread index alone (and a thread-uniform one without an elect symbol: the put of the
CTAs where it holds, a scheduler's `if cta_rank == 0`; its events are emitted under it),
whose words are values of the model (no Data, no elect symbol), is a candidate as well; so
is one by the lane `elect.sync` picks in a role of one warp (one bare elect conjunct in its
condition: one issuer, which puts to constant CTAs values the same in every lane of the
warp, e.g. a CuTe scheduler's relay unrolled over the cluster's CTAs; its other conjuncts
the same in every lane of the warp, as `_check_elected` requires of any event under
elect.sync: the elected lane is unspecified, so a guard on the lane might not hold for it;
in a role of several warps, or with a destination, a value or another conjunct that
depends on the lane, it is no put)
(`Translator.async_handoff`; a vector's bytes a ring of its words, as a record's; a word at
a dynamic offset with bounds the ring they bound, `_ring_bounds`, put at element
(offset - lo) / 4, under a KIR assume that it is one of the ring's where the bounds rest on
a signed remainder's dividend being >= 0: a scheduler's ring of work slots), each issuing
thread putting its own values into its own destination CTA. A
remote arrive or expect_tx whose CTA varies across the issuing threads is one per thread
in a thread loop, each thread's own CTA (`cluster._remote_arrive`); so is the st.async's
landing (`complete_tx`, `cluster.async_store`), and in the translation with channels each
thread's asynchronous `handoff_put`s (`cta`, `bar`, `idx`: the landing's slot, which
translate.py copies once the barriers are resolved; a ring's word w as element w) follow
its landing in that loop. Any other st.async or red.async that may touch a channel is a
shared write of its role (`_handoff_clobber`). Lean records each put in its destination CTA
for the round of the putter's landing right before it (a ring's elements share their slot's
rounds) and decides from the cluster's barrier ledger that it landed before the read and that
the putter's next round follows it (kir.md change 36).

A variant the translations with channels refuse too keeps the first refusal, with the last
one's reason. Whether the value was handed off is decided per input in Lean (kir.md changes 17, 32):
the get reads the putter's value at the arrive its most recent recorded wait pairs with, and
a run where neither that pairing nor the barrier ledger shows the get after that arrive and
before the putter's next put is a limit of the model. In the P1 pass a partition split by
warps names its parts' group (KIR `group`), whose arrivals Lean takes in lockstep, as the P0
ledger takes the threads of one role.

## Exchanges

TLX and Triton move integer values between the threads of one role through shared memory:
a layout conversion stores each thread's registers and loads them back in other threads
after a barrier, a reduction or scan across warps (`tl.sum`, `tl.max`, `tl.cumsum`) stores
each warp's partial result, and one thread broadcasts a scalar (an atomic's result). A
variant refused because a data value reaches a root (or a warp-specialize decision depends
on data) whose entry has an integer `ld.shared` is translated again with the exchanges
(translate.py; after the retry with claims, and with them if both apply: the first
refusal stays, with why each retry did not carry it). They follow each role's shared
memory thread by thread (`xchg.py`):

* a `st.shared` of b/u/s 8- to 64-bit elements (scalar or vector) records, in each thread
  that surely runs it (its mask a constant there) at a constant offset of a shared symbol,
  each element's value in that thread and the thread. Two threads that store one element
  since the role's last barrier must store the same value (the same operands of one chain
  of add, mul, and, or, xor, min or max, in any order and grouping, through the role's
  `let`s: the lanes of a shuffle reduction), else the element is unknown. A thread that
  may run it, a float or data value, a store under a data predicate and every other
  shared write of the role (stmatrix, atomics, a generic store, `cp.async`, bulk and TMA
  copies, remote writes, CLC responses) make the bytes they may touch unknown: those of
  each thread where the offset is a constant per thread (a stmatrix: the rows its first
  8, 16 or 32 lanes address, written by its warp), else every byte the offsets' bounds
  allow, and such a synchronous write gets a KIR assume (per thread) that it misses the
  bytes the role read since its last barrier (else the read could see it: the role stops
  there, undecided; in a loop body the assume holds on every trip, so the next trip's
  write does not race the previous trip's reads of those bytes either). A branch on data
  or on the warp that the translation tries as one path (its arms set registers only,
  `Translator._inert`) runs its arms' shared writes without following them: afterwards
  each makes the bytes it may touch unknown, as any write above (its address as the arm
  computed it, every thread of the branch's mask; if a shared write of the arms did not
  run in the trial, every byte). A remote write (to a `mapa` address) may touch the bytes its address
  in the target CTA bounds: every CTA of the cluster runs the same code, so the copies
  the others make land at those offsets here (and the KIR assume below, on each CTA's
  own copies, covers the copies every CTA receives);
* a `cp.async` (global -> shared, per thread) of integer elements of a tensor, by every
  thread of the role that may run it, to a constant offset of a shared symbol in each:
  each element is that thread's write of `load(T, [index])` (an integer `ld.global`'s
  value: the tensor becomes metadata where it reaches a root), 0 where ignore-src holds
  or src-size is 0, that lands at the latest at the thread's `cp.async.wait_group N`
  that leaves its group out of the N most recent committed ones (`cp.async.wait_all`:
  every copy); until then its bytes are unknown, a write of them races it (both values
  unknown: either may land last). It lands that value only over bytes no other thread
  wrote since the last barrier (an unordered or unknown write may land after it: no
  value). A copy still in flight at the end of a loop trip whose bytes the body reads
  through the model refuses the variant (the body was translated with no copy in flight
  at its start; a write of them there may race it, a value no read of the body takes, and
  after the loop every element is unknown). Another role's reads of those bytes through
  an exchange are refused, as for an asynchronous write (no fork barrier orders the
  landing). Any other `cp.async` into this CTA with a footprint (floating-point data or
  1- or 2-byte elements, no KIR `load` of their width; no constant offset; or a thread
  that may run it: `xchg._copy_in_flight`) makes its bytes unknown from its issue on and is
  in flight the same way, landing at such a wait as its threads' write of unknown values
  over its footprint: a write of its bytes while it is in flight races it, and one in
  flight at the end of a loop trip whose bytes the body reads through the model refuses
  the variant (Triton's pipelines leave copies in flight across trips into buffers apart
  from the exchanged bytes). After a join that loses the place of a committed group (the
  arms committed different groups), `cp.async.wait_group 0` still lands it (it waits for
  every committed group); one without a footprint is an asynchronous write as before. The
  P0-6 pass lands copies the same way (`nbar`);
* a `bar.sync` / `barrier.sync` (with a reduction too) with a constant id that every
  thread of the role runs, without a thread count or with the role's (before a split by
  warps) or the CTA's, is a barrier of the role: it orders every write before it before
  every access after it. After all roles, its id must be used nowhere with an arrive, as a
  reduction where it is a sync (or the reverse), with another count or with an id that is
  no constant, nor, with the role's count, by another role (an instance could complete
  without all of the role's threads; P0-6's convergence does not say which threads take
  part), else the variant is refused;
* a weak `ld.shared` of b/u/s 8- to 64-bit elements at a constant offset per thread gives, in
  each thread that may run it, what the elements recorded over its bytes hold (one of its
  width, part of a wider one, or narrower ones in a row: little-endian), written by that
  thread or before a barrier of the role: one expression if every thread reads the same,
  else a table over the lanes or threads (a shuffle's form). Else its destination is
  data, as before. An `ldmatrix.sync.aligned.m8n8.x{1,2,4}.shared.b16` (not `.trans`)
  reads the same way in lane l of each warp, for matrix j, the 32-bit word 4 (l % 4)
  bytes into the 16-byte row lane 8j + l / 4 of the warp addresses (PTX ISA, ldmatrix:
  lane l holds elements 2 (l % 4) and 2 (l % 4) + 1 of row l / 4), provided every lane of
  each warp runs it or none does (it is .aligned; a warp that runs it in part is undefined)
  and every such row address is a constant 16-byte-aligned offset per thread;
* a write of an element another thread read since the last barrier (a write-after-read
  race) refuses the variant; only a read the exchanges gave a value counts (a racing
  write cannot make data wrong);
* a uniform `if` and a warp-specialize worker's gated region keep what both paths agree
  on; a loop body starts with every value unknown, its writes before its first barrier
  must not race the reads and writes after its last one (the previous trip's: refused
  otherwise, unless all of them are one thread's; a write after the last barrier only
  where the body reads its bytes with a value), and after the loop every element is
  unknown and the bytes it wrote are unordered until a barrier. A value naming a `let`
  whose scope ends is unknown after it;
* a role split by warps (CuTe, `translate.split_role`) translates each part from the top
  without the other parts' threads. Each part takes from the translation of the whole
  role (`xchg.Split`) the values it read before the split: a load that ran once there
  outside loop bodies and runs once in the part, by threads that ran it there (the same
  run), gets the whole role's values, its bindings expanded (a value reading a loop slot
  or another role-made variable is not taken). At the instruction where the role was
  split (reached outside loop bodies, by threads that ran it there), the part also takes
  over every element the whole role knew there and the part does not, written by threads
  of other parts (outside the part: ordered with its threads by a barrier of the role or
  the CTA after the split, not before). After all roles, a part's read of such an element,
  or of a value it took, must miss every other part's write of those bytes but one that
  ran exactly once in the whole role before that read or split, in the code before the
  split, by threads that ran it there. That holds for every such read, also one whose value
  no address or condition needs (a limit: such a write refuses the variant).

A predicated write of a register no instruction set before (the partial results of a
cross-warp reduction, loaded by the lanes that hold one) leaves the register undefined
on the other threads (`E.UNDEF`, any value), as does a loop header for a register
undefined on entry, instead of making it data: a shuffle or a store of the threads that set
it keeps their values, and an undefined value that reaches KIR refuses the variant (`a
register value that a predicated write left unset on some threads reaches a root`).

After all roles, the bytes some role read through an exchange must miss every shared
write of every other role (but one that a fork barrier of the warp-specialize dispatch,
of every thread of the CTA, orders before the role's latest store of those bytes, the
one the read sees, or after the read: a worker's region and the default's code after the
round), the role's own asynchronous and remote writes (they may land after a later
store) and the mbarrier arrays; else the variant is refused (naming the write and its
PTX line). Where only such writes whose offsets are no constant per thread may meet them
(their bounds or `dyn` footprint does: a TMA ring's landings, an offset strength-reduced
through a loop or computed from a parameter), the kernel is translated again once with
each of those writes under a KIR assume (per thread) that it misses the bytes (`a shared
write misses the exchanged bytes [lo, hi)`: where it does not hold on an input, the
writer's role stops there, undecided); a write at constant offsets per thread touches
exactly its bytes. The barriers order the role's threads only where they are convergent,
which P0-6 decides.

The P0-6 pass (`nbar.py`) follows the exchanges the same way where its translation is
refused for a reason they may carry (a warp-specialize decision on data): the P0
translation with the exchanges runs first, and the pass, translated again with them,
reads through an exchange only bytes that translation read for the same warps where its
check passed (`Facts.xchg_used`, `xchg.check_used`): no asynchronous write (a TMA
landing included, which the pass does not execute) or other role's write touches those
anywhere. A branch it takes as a repeated region keeps what both arms agree on, and no
exchange is read in, or across, a loop it translates by classes.

*Relays between the parts of a split role.* A role split by warps (the P1 pass splits one
whose mbarrier wait, arrive or commit only some warps issue, "P1 pass") is translated
part by part, each with its own exchange state, so a scalar one part stores and another
reads after a barrier of the role (a last-arriver ticket thread 0 broadcasts) is data in
the reading part. Where a part reads an element its own threads did not write since its
barrier before its last one, and that last barrier is a sync of the role's threads that
every thread of the part ran, the variant (refused for data) is translated again with
that element relayed (policy `xchg_relays`, at most 3 rounds): at that barrier each part
whose threads wrote the element since their barrier before, all one known value, emits
the KIR `rput` of it (kir.md change 18; channel `exchange <region>+<byte> at PTX line
<the barrier's>`), and the reading part emits the `rget` of it. Lean trusts a relay slot
for order (written once per CTA, every get just reads it), so the order is the frontend's
argument, made from the role-private barrier instances: the slot (`ord`) is the part's
count of its arrivals at the barrier's id and count (a register every loop carries), and
where every use of that id in the kernel is a sync of the role's threads with the role's
thread count that orders them (none by another role, none with an arrive, a reduction,
another count or an id that is no constant, none under a condition of some warps or
lanes: refused otherwise), an instance completes only when every thread of the role
arrived, each once, so a thread's k-th arrival there is in the k-th instance. A part that
arrives at another instance at that barrier (an arrival more on its way, an instance it
skips) gets a slot no part put: Lean takes the use of its value as a limit of the model,
undecided, never a value. The put follows the putter's own write, and no write of its
part may touch the element until its next barrier (a race, refused); the reading part
wrote none of the element's bytes since its barrier before its last one (its earlier
writes precede its arrival at a barrier of the role that the putter passed before its
write: no part reaches a barrier's next instance before every other part reached it),
and its later ones before its next barrier race its own threads' reads. A relayed
element must miss the writes of other roles and of other parts from the fork barrier
before the put on (as an exchange's), and the mbarrier arrays. A part that reads, once
and outside loops, an element it put itself is ordered with the synchronous writes of a
part that relays it at that barrier once, outside loops and conditions (the shared
scratch of a cross-warp reduction that earlier instances reuse).

## Family conventions

The core takes a policy per family, so that each family's KIR keeps its names and output
contract:

| | TLX/Triton | CuTe DSL |
|---|---|---|
| roles | `default`, `partition<k>` | `warps<a>_<b>` |
| a global access by several threads | one event whose offsets range over the issuing threads (closed forms over the thread index) | one event per issuing thread, in a KIR `for` over the role's threads |
| `threads_per_issue` | 1; an arrive's `n` is the issuing threads times its count | the gcd of the role's arrive counts (issuing threads times count), in the P1 pass of their issuing threads (warps x 32 only where every thread of the role issues every arrive: kir.md, "Roles and statements"); an arrive's `n` is its arrivals over it |
| scalar params | the jit argument names | `param<i>`, struct fields `param<i>_<off>` |
| tensor shape params (i64) | `T.shape.i`, `T.stride.i` | `T_shape<i>`, `T_stride<i>` |
| barrier arrays | one per init run (a TLX `alloc_barriers`) | init runs split by the slots their dynamic uses take |
| barrier counts | the init's count, a value of the launch (parameters and constants: a KIR barrier count is host-side); a count that depends on the CTA, a tensor's contents or a value the kernel computes refuses the variant | as TLX/Triton |
| barrier names | the assignment target of the init's source line (`k_fulls`), else `mbar_<offset>` | `mbar_<offset>` |
| TMA | `tma_load` / `tma_store` / `tma_reduce` on the host descriptor; through an in-kernel descriptor footprint `gload` / `gstore` / `gatomic` on its base, a load also a `tma_load` of its box descriptor | `tma_load` plus its footprint `gload` on the base tensor; stores and reduces as footprint `gstore` / `gatomic` on the base |
| descriptor dims | outermost first | innermost first |
| locations | `fbcode/<path>:line` | `<path>:line` (DSL 4.4.2: best effort) |
| `while` budget | 65536 | the case's `max_iters` |
| work events | gated (below) | at every anchor |
| also | CLC (with clusters too), clusters, the all-preferred cluster geometry | clusters |

## Memory

Addresses are expressions over reserved bases: a kernel tensor's address (its pointer
parameter, or the pointer field of a struct parameter), a shared symbol's and a local
variable's (LLVM's `__local_depot`), and the generic addresses of the same shared and
local bytes, which only `cvta` makes (so a generic address is never taken for a window
one). A global access (`ld`/`st.global`, generic `ld`/`st`/`atom`/`red` on a global
address, `atom`/`red.global`, `red.async`, `cp.async`) peels its address into (tensor,
byte offset) through adds, subtracts and selects; a select between two tensors takes the
arm the role's condition picks (CuTe: a condition uniform per warp splits the role), and
one whose condition is not known in the role (one value in the role, e.g. a program id
or parameter test, or one that varies over its threads, e.g. a source tensor picked by
`tid / 48`) becomes one access per tensor under the condition and its negation, masked
per thread where it varies, so each thread makes the one access its address names (not
for a `cp.async` or bulk copy, nor a generic access through a select between a shared
and a global address: refused); the bases may come from `ld.param` through a select of
two parameter addresses. The element offset is the byte offset over
the element size, provably exact, else the access is refused, but for an access of fewer
bytes than an element that divide it, at a byte offset provably a multiple of them
(`mem.Memory._sub_element`): a load reads the element floor(offset / element size) (its
value Data), and a plain `st` is a part store (kir.md change 48: `part` bytes, its
offsets the byte offset over them; P0-3 then counts the element's bytes); an atomic stays
refused. An integer global load of
the register's width whose value reaches a root is a metadata read,
KIR `load(T, [index])`, and T is a metadata tensor whose recorded contents the input
carries (a loop slot carries every register live at the loop's header or exit, so a role's
`let`s that nothing reads are dropped first: no event, condition, loop bound, assert or
assume, nor a `let` they read, reads them; e.g. a pipelined loop's integer load of packed
floats issued an iteration early makes no metadata tensor); not a strong load (`.volatile`, `.relaxed`, `.acquire`, also `.cv`), whose
location another thread may write while the kernel runs, nor a load of a floating-point
tensor (TTGIR: its recorded dtype), whose contents are never recorded: its value is Data.
Where the case gives such a tensor's contents (`metadata_contents`, policy `float_meta`),
a scalar load of one 16- or 32-bit element reads its bits (`load`; a 16-bit element the
low half of a 32-bit one), and a float `setp` of them against a constant
(`eq`/`ne`/`equ`/`neu`, `.f32`/`.f16`/`.bf16`, `.ftz`) is the same comparison on the bits,
exact: a NaN is unordered, -0 equals +0, `.ftz` flushes subnormal inputs
(`interp._float_compare`); any other operation on them is Data. The family
assembly checks that the contents are those the kernel reads (`frontend_ttgir.md`,
`frontend_cute.md`). A generic access of shared memory is data, as `ld`/`st.shared` and
`atom`/`red.shared` (an explicitly global one there is an error); local memory is the
thread's own: no event, a store kept inside its variable by a KIR assert, a load exact
only where the same thread stored those bytes at a constant offset earlier in the basic
block (`ir_ops_ptx.md`, "Global memory").

**mbarriers.** An mbarrier address is a shared symbol plus a byte offset, the same for
every thread of the role. Arrays are runs of adjacent 8-byte slots initialized with one
count, in one guarding region, at one `.loc` chain, by one role. TLX keeps each run whole
(one `alloc_barriers` is one array); CuTe splits a run by the slots each dynamic use may
take (a stage index `i = i + 1 == S ? 0 : i + 1` gets the range its assignments allow),
except slots that only constant offsets name and the same roles use alike (the unrolled
stages of one pipeline stay one array, as P0-2's static-waiter rule expects). A use's
array is the one holding the constant part of its offset (a loop-carried address keeps
that constant outside the carried slot), its index `(offset - start) / 8`, exact by
structure or known trailing zeros (of loop-carried and if-merged variables and lane-table entries too,
and, for an mbarrier offset, of a variable x inside an open uniform If arm under
`(x & (2^k - 1)) == 0` or under the negation of `!= 0`, which runs only where x is a
multiple of 2^k: `if i % 4 == 0: wait(bars + 2 * i)`); if the index is not exact the use is refused (an
if-chain over candidate arrays would make unreachable waits static waiters). The constant
need not lie in the slot's own array: LLVM may fold another array's offset into it
(`B[i]` at `A + 8 n + 8 i`, A the n slots before B, e.g. TLX's `smem_empty_bars[(c - 1) %
N]` after a loop that steps an induction variable for `smem_full_bars`), so the index may
leave its array. Every KIR array carries its `place`, its symbol and start (`kir.md` change
25), and Lean takes an index outside its array's range to the slot of the array that holds
its address (`slotOf`), a kernel error only where no array holds it. Two forms LLVM makes
of a static choice are resolved when the offset's own constant is no mbarrier:
* an induction variable: a uniform integer loop slot to which every edge of its loop
  adds a constant (strength reduction of `start + 8 * i` into a counter that starts at
  `start + 8 * i0` and steps by 8; checked at every edge, else the loop is translated
  again without it) keeps the constant part of its entry value as the array's start: the
  array is the one holding the offset's constant plus those entry constants, the index
  the rest minus them over 8, exact as above. A step that is not a constant, or a slot
  that is not a plain integer, is refused as before;
* a select on a thread-uniform condition in the offset's top-level sum whose two arms
  each hold an mbarrier (`if c: wait(A[i]) else: wait(B[j])` if-converted into one wait
  on a selected address): the event becomes `if c { event on A } else { event on B }`,
  the TTGIR's own branch; any other select is refused.
When no reading's constants lie in arrays (the constant in the padding between two arrays,
the rest reaching the next one), an array of the symbol names the use nominally (the last
one starting at or below the constant, at a multiple of 8 bytes from it, else the first above
it: `mem._nominal`), and Lean resolves its index by the places as above (an address no array
holds, e.g. a data buffer's, is a kernel error there); a symbol without an array refuses the
use.

Per role and array its waits name, `wait_reach` events (`kir.md` change 37) bound the
indices those waits take in each CTA, for P0-2's static waiters (`sync.wait_reaches`): each
before the outermost loop around its wait, in the block that holds that loop, or before the
wait outside loops (`sync._anchors`), so a CTA that does not reach a role's waits runs
none of its bounds either (P0-2 then counts the role as a waiter of no slot there, and is
not decided on a slot there that receives TMA bytes and no role waits on). A
wait's bound is its index's top-level sum, with the lets its variables are assigned once
by inlined: the terms that read only constants, `pid`, `nprog` and kernel parameters (and
divide only by nonzero constants) stay expressions, which each CTA evaluates where the
bound runs, and every other term contributes its bounds over the role's variable ranges
(the ranges of stage slots above, flow-insensitive), a counting loop's counter with its
values inside the loop: a `while` whose body ends in the latch test of `c + s` against a
constant N (s a constant > 0; one arm goes on with `c = c + s`, the other also sets the
exit flag), from a constant c0, holds c in [c0, N - s] in its body where it goes on while
`c + s != N` (N - c0 a multiple of s), in [c0, N - 1] while `c + s < N` and [c0, N] while
`c + s <= N` (signed or unsigned, where the sum does not wrap; `sync._counted_whiles`,
`_counter`), a stage counter LLVM turned into such a loop (c = 1 .. 5 while c + 1 != 6,
the stage `umin(c, c - 3)`). Two variables a, b of a `while` that step together, LLVM's
strength-reduced byte offset beside its counter, read as a = k b + c0 in the body: the
body binds them only in its latch (an `if` of lets), each arm steps a by k s and b by s
(constants), and the lets before the loop in its block leave a = k b + c0 on entry (b's
value shifted or multiplied by k, or both constants), so a = k b + c0 (mod 2^32) whenever
the body starts (`sync._linked_whiles`, `_links`). A quotient by 2^k (`sdiv`, `ashr`) of a
sum of terms with constant factors whose factors and constant are multiples of 2^k is the
reduced sum, where its bounds times 2^k fit in 32 bits (`sync._quotient`), and in that sum
a term x with LLVM's truncated quotient of x by 2^m at -2^m times x's factor is that factor
times x's remainder by 2^m, `x & (2^m - 1)` for x >= 0 (`sync._parts`): a CuTe pipeline's
`(p - 16 trunc(i / 2)) / 8` with p = 8 i is i srem 2. The
ranges also hold an expression's value at every combination of its variables' values in
their ranges (at most 4096; 64 within the fixed point, the lets read inlined so that
`umin(c, c - 3)`, LLVM's `c >= 3 ? c - 3 : c`, keeps its correlation), or of the low k bits
of its variables where the expression reads only those under a mask `& (2^k - 1)` (TLX's
`(c & 255) % 3` of an 8-bit counter, LLVM's `c - ((c & 255) * 171 >> 9) * 3`); `urem` by a
positive constant and `and` with a nonnegative operand bound whatever the other operand is.
An array gets the events only if every wait of the role on it has a bound, and each
wait's bound over every CTA lies in the array (an index LLVM took into another array, as
above, keeps the role a static waiter of every slot).
A term's bounds are also the translation's (`interp.bounds_with` on the term, `sync._e_bounds`),
which bound LLVM's signed remainders by a constant, `x - ((x + bias) & -2^k)` and
`x - d (mulhi(x, M) >> s + sign)` (`interp._rem_pow2`, `_rem_magic`), carried through the
constant shifts, scales and divisions around them (`_bounds_of`); a top-level sum that splits
a remainder into unbounded terms is bounded whole. Where an index lies in its array only
for nonnegative values of variables without a range (a remainder of a counter of a loop
whose trips are not bounded: in (-d, d), in [0, d) for x >= 0), or lies in a narrower
range for them, the bound takes those
variables in [0, 2^30], n of them each in [0, 2^30 / n] (`sync._counter_cap`: their sum stays
at most 2^30, where two counters taken in [0, 2^30] add up to 2^31 and wrap), and a KIR
`assume` right before the wait checks it (an input where one of them is outside is undecided,
never bounded wrongly).

Counts must be host values. A private synchronous cycle that `mbarrier.inval` ends (TLX's `tlx.async_dot`
without mBarriers) is removed from the P0 KIR (the P1 pass keeps it: its commit and wait
order the role's tcgen05 ops); any other inval of a constant slot with no runtime condition,
and in the P1 pass every one, is an `inval` event (`kir.md` change 26), decided in Lean, a
`bar_init` of the role after it starting the slot's next lifetime (change 33), and one at a
dynamic slot or under a runtime condition is refused (`ir_ops_ptx.md`, "mbarriers").

Invalidation (`kir.md` change 44; `sync._joined`). In a warp-specialized TLX/Triton kernel
an `inval` of the default is `joined` (every mbarrier event of the other roles of the CTA
happens before it) where the default's fork-barrier count at the inval is at least w + 1
for every worker, w the worker's count at its last mbarrier event, and the worker's own
count reaches w + 1 (its paths all do: the dispatch check makes the counts path
independent, "Threads and roles"). A fork barrier is barrier 1 without a thread count, so
every thread of the CTA arrives at it and its phase k completes only after every
thread's k-th arrival: the default passes its (w + 1)-th fork barrier only after the
worker's (w + 1)-th arrival, which follows the worker's last mbarrier event in its
threads (`bar.sync` orders the memory operations of the threads it synchronizes). Triton
invalidates its barriers after the dispatch's join (the default's third fork barrier, the
phase of each worker's region end), so those invals are joined; a worker that returns
without a fork barrier after its last mbarrier event (the direct dispatch's workers end at
`ret`) makes none joined.

## TMA descriptors

* **TLX host descriptor**: the jit argument; its shape and strides are the kernel's own
  params `<d>.shape.i` (i32) and `<d>.stride.i` (i64), valued from the host descriptor;
  its box is the descriptor's block, the same in every launch. Triton cuts a block into
  hardware boxes, one copy each; the copies of one block (the next ones of the first's
  opcode and descriptor, at the block's other boxes, under the same mask and mbarrier) are
  one event at the first's coordinates. So is one copy instruction whose statically known
  issuing threads, the elected lane of each of several warps, copy exactly the block's
  boxes once each (TLX splits a block over warps 0-1 by the warp index, on the role's one
  mbarrier for a load): one event at the block's origin, its transaction bytes the
  block's.
* **A select of descriptor parameters**: LLVM merges TMA copies that differ in the
  descriptor (and the coordinates) into one instruction through selects of the
  descriptors' addresses, nested for an if/elif chain (`if s == 0: load(A, ..) elif s ==
  1: load(B, ..) else: load(C, ..)`). A select, nested up to 8 deep, of descriptor
  parameters' addresses (either family) whose conditions are each one value in the role
  is one arm per leaf, under the conjunction of the conditions on its path, so the arms
  exclude each other and cover every case (as a global access through selects of tensors,
  "Memory"). A load, store or reduce through it is, for each arm, the instruction's
  events through the arm's descriptor (its coordinates, box and transaction bytes,
  footprint, landing and P1 events, the issuing rules) under the role's mask and the
  arm's condition; the messages of a block are grouped per arm. Any other select (a
  thread-varying condition, an arm that is no descriptor parameter) is an unknown
  provenance, refused, but a TMA store's select of one host and one in-kernel descriptor
  (`tma._mixed_arms`, P0 only).
* **CuTe host descriptor**: `tma<k>_<base>` (k: its index among the kernel's tensormap
  parameters; base: the tensor its address lies in), with synthetic params
  `<d>.shape.i`, `<d>.stride.i` valued per launch from the decoded CUtensorMap in the
  base's elements, and `<d>.off` when the address is offset from the base's data pointer
  (a ragged TMA tensor shifted back by 2^30 rows). A footprint's own arithmetic (the box
  positions times the strides, their sum and `<d>.off`) is the TMA unit's, which may wrap
  modulo 2^64 (a 2^30-row shift times a stride of 2^34 elements). On sm_100 and sm_103 the
  unit was measured to address the wrapped byte (`tma.WRAP_TARGETS`,
  `tests/ptx/test_gpu_tma_wrap.py` on a GB200 and a GB300): the footprint is that address
  exactly, its offset computed modulo 2^64 and taken modulo 2^(64 - k) (unsigned) for the
  base's 2^k-byte elements, which is in the tensor exactly where the byte is, so P0-1
  checks it; its nodes carry `"addr": false`, so `mark_addr` leaves them. On other targets
  (`wrap_of` None) the arithmetic is marked `"addr": "tma"` (KIR change 47,
  `tma._box_footprint`), in bytes too (the unit adds byte offsets to the descriptor's
  address: the element offset times the element bytes, marked, divided again), and a
  negative `<d>.off` may put the descriptor's address below 0, so a check that wraps where
  it is negative (`_below_zero`) joins them; no bound on the data pointer is assumed. Where
  one wraps on a used lane, the access's footprint is unknown (P0-1 and its tensor's P0-3
  not decided). The coordinates' own arithmetic is an address path as before
  (`translate.mark_addr`). The box must be the same in every
  launch. It inherits the base's segments on the dim that walks the segmented tensor dim
  in every launch (same extent and byte stride), else none. A zero-length tensor's
  descriptor (address 0) has extent 0 and no footprint; every TMA instruction through it
  is a KIR `assert false` (the hardware reads its extents as 2^32 at address 0).
* **In-kernel descriptor** (`tl.make_tensor_descriptor`): a 128-byte shared staging
  buffer zeroed by a full warp (`st.shared.b32 0`, also of a register known to be 0), or
  filled by it with a template, a constant word per lane (since upstream #12689 Triton
  packs the fields it knows at compile time and replaces only the others), which is
  decoded as the tiled CUtensorMap it is (`launch.decode`; a replace or copy of 32 words
  that are none, with a bit outside its fields or address bits, is refused),
  filled by `tensormap.replace` and copied to global memory by
  `tensormap.cp_fenceproxy`. Each cp_fenceproxy takes the fields written since its
  buffer's last zeroing (one buffer may serve two descriptors in a tile); a rank never
  replaced keeps the zeroed 0, rank 1 (Triton writes none for a 1-D descriptor). Any
  other write of shared memory by the role that may overlap an open buffer closes it (a
  later replace or copy of it is refused): a `st.shared` or an `atom`/`red.shared` (also
  under a data predicate), a generic `st`/`atom`/`red` on those bytes, and `stmatrix`,
  `cp.async`, TMA and bulk copies or reduces into shared memory, `st.async`/`red.async`,
  mbarrier and `tcgen05.alloc`/`commit` and CLC writes whatever their bytes. The zeroing,
  the replaces and the copy must be in one statement list; a `tensormap.replace` of a
  descriptor in global memory is refused. A TMA instruction uses the descriptor a
  cp_fenceproxy of its role wrote at the same address earlier in the same loop
  iteration, on an enclosing path, or in that iteration before loops it entered since
  when none of those loops holds a `tensormap.cp_fenceproxy` (a work item writes its
  descriptors, its tile loop uses them); anything else is refused. Stores and reduces
  through it are `gstore` / `gatomic` of its base pointer with exactly the TMA footprint
  (extents read unsigned: the tensormap's `global_dim` is a b32), so `intended_writes`
  names the base pointer. A load through it is the `gload` of that footprint on the base
  plus, for its transaction bytes, a `tma_load` on its mbarrier of the box descriptor
  `box_<eb>B_<d0>x<d1>...` at coordinates 0: a KIR desc whose extents are the box
  (constants, role input), so its bytes are the box times the element bytes, as the
  hardware's (out-of-bounds fill included). Assumed, not checked: no other role
  rewrites the descriptor's slot, and its role does not rewrite it while a load through
  it is in flight (P1-2 checks that for stores).
* **Host-encoded tensormap in global memory** (`tl._experimental_reinterpret_tensor_descriptor`
  over a pointer: the host encoded the CUtensorMap itself, `frontend_ttgir.md` patches 15
  and 16): a TMA load or prefetch whose tensormap address is a pointer parameter (offset 0)
  that is no in-kernel descriptor of the role there (those come first: a descriptor the
  role wrote at that address by `tensormap.cp_fenceproxy` is what the GPU reads) and
  whose LaunchRecord entry carries `tensormap` in every launch, in a kernel that writes no
  global memory through that parameter nor at an address of unknown origin (the PTX
  write set, `translate.function_writes`: a cp_fenceproxy into global memory, or a TMA
  store or reduce through such a tensormap, is one of unknown origin), is a host
  descriptor `<param>.tmap` (e.g. `XMap.tmap`, apart from a global tensor `XMap` the
  kernel may also read), its box and data type from the record (the same in every
  launch), its shape and strides synthetic params `<d>.shape.i`, `<d>.stride.i` valued
  per launch from the record (KIR order, elements), and its KIR `origin` (kir.md change
  22) the parameter and the host line that encoded it. to_kir checks its extents against
  the storage its global address lies in at the launch, as a host descriptor's against
  its base, and refuses it where that storage is not live, where a launch the CPU run
  skipped may have written the tensormap, or where the tensormap lies in the storage of
  a tensor the kernel writes (another pointer into it). Refused too: a pointer without a
  record in some launch (no descriptor of known provenance), a packed sub-byte format, a
  tensormap not 64-byte aligned on the GPU (its offset in its storage) and launches
  differing in box or data type.
* **Bulk copies** (non-tensor `cp.async.bulk` global -> shared): the 1-D descriptor
  `bulk_<T>_<n>` over T's storage (box n elements), for the transaction bytes, plus the
  footprint `gload`. A size that is no constant but a count of the model times a constant
  chunk of whole elements (`tma._chunks`: the rows a tile holds times its row bytes) is
  `count` such copies of the chunk, one after the other, in a KIR `for` (each a `gload`
  and a `tma_load` of `bulk_<T>_<chunk>` at chunk j past the start: the same bytes read
  and landing on the mbarrier); in the translation with handoff channels such a copy
  misses each channel of its region under a KIR assume (`_sized_footprint`). Not in a P1
  pass (refused: its landing's bytes per chunk).

Coordinates, footprints, transaction bytes, issuing threads, sub-byte formats:
`ir_ops_ptx.md`, "TMA and bulk copies".

## Clusters, tcgen05, CLC

* **Clusters (CuTe and TLX).** The cluster dims come from the LaunchRecords and are the
  KIR `cluster` (`kir.md` change 11); remote arrives (`cta`), multicast TMA loads and
  commits (`cta_mask`), cta_group::2 loads completing on the pair leader's mbarrier
  (`leader`: CuTe's peer-bit mask, TLX's `mapa` of `rank & 254`), `st.async` /
  `red.async` into another CTA (`complete_tx` per executing thread), shared::cluster bulk
  copies and reduces (`complete_tx`) and the cluster barrier follow `ir_ops_ptx.md`, "Thread barriers
  and clusters". P0-2 and P0-4 decide one barrier ledger per cluster. Which CTA's data a
  copy carries is not checked. TLX 2-CTA kernels: the cluster barrier is reached by every
  role, the worker regions arrive on it at their end (the padding warps too, which
  therefore keep a role, "Threads and roles"); `fence.mbarrier_init.release.cluster`
  emits nothing.
* **Preferred cluster geometry.** A launch with a preferred cluster (Triton's
  `preferred_ctas_per_cga`, the launch attribute
  `cudaLaunchAttributePreferredClusterDimension`; LaunchRecord `attrs.preferred_cluster`,
  a multiple of the regular dims, `cluster`) may get clusters of either size: the device
  groups CTAs into preferred clusters where it can and into regular ones elsewhere, a
  preferred cluster replacing the regular clusters of an aligned group of CTAs, and each
  kind numbered as if the grid held only its kind (CUDA runtime API, the attribute's
  documentation). So every CTA of such a launch runs as in one of two geometries: all
  clusters regular (the variant's KIR, `<spec>`) or all preferred (a second KIR,
  `<spec>@cluster<dims>`, with every input of the specialization), and the
  report names the geometry of each verdict. The P0-6 barrier pass writes both
  geometries too (`<spec>.nb.json`, `<spec>@cluster<dims>.nb.json`, whatever the
  translation): the rank and the cluster special registers may decide which warps reach a
  barrier (a `rank == 0` branch), and they differ by geometry. A mixed launch's clusters
  are each a cluster of one of them, with the same CTAs, ranks and special registers, so
  P0-1, P0-2, P0-4, P0-5 and P0-6 (per access, per cluster ledger, per CTA) hold for every
  mix if they hold in both;
  P0-3 counts writes over the whole grid and holds for a mix only if every aligned group
  of CTAs writes the same elements in both geometries, which is not checked
  ("Limitations"). There is a P1 KIR per geometry too (`<spec>@cluster<dims>.p1.json`,
  P1-1..P1-3); the P1 specs decide each cluster on its own except a tensormap that one
  cluster's stores read and another cluster writes (P1-2's F2 across clusters), so they
  hold for every mix if they hold in both, except that cross-cluster check, which pairs
  only clusters of one geometry ("Limitations"). With CLC the all-preferred P0 and P1
  KIRs are refused (`CLC with a preferred cluster geometry`, a gap: which clusters a
  try_cancel may cancel when the sizes mix is not modeled); the regular ones and both P0-6
  KIRs are still checked. If
  the launches disagree on the preferred dims, or break a rule CUDA states for them
  (`preferred_geometry`: every launch has a regular cluster, i.e. cluster dims other than
  1 x 1 x 1 or the function's REQUIRED_CLUSTER, as a bare `.reqnctapercluster 1, 1, 1` is
  not in the LaunchRecord; the preferred x and y are multiples of the regular ones and z
  is the regular z; the preferred dims divide every launch's grid), the P0, P0-6 and
  P1 passes report the failure `<spec>@cluster` for the all-preferred geometry (a gap
  for every input of the specialization: what the device runs for such a launch is not
  modeled); their regular KIRs are still checked. The three passes check the same
  geometries (`to_kir.geometries`), decided before anything is translated: an
  all-preferred KIR is translated whether or not the regular one translates, and a
  launch whose function's required cluster differs from its cluster dims refuses each
  geometry of its specialization (`check_required_cluster`, "Launch records"; a refused
  `<spec>@cluster` keeps its own reason). A CuTe launch with a preferred
  cluster other than its cluster is refused, its P0-6 KIR too, and it gets no P1 KIR (gap:
  the CuTe frontend checks one geometry; `cute/to_kir.preferred_cluster_gap`).
* **tcgen05 in P0.** No event except `tcgen05.commit`, an asynchronous `commit_arrive` on
  its mbarrier; the P0 specs do not see tensor memory.
* **CLC (both families).** `try_cancel` and its queries follow the schedule model of
  `frontend_ttgir.md`, "Cluster Launch Control": every role becomes
  `let __clc_k = 0; if __clc_launched[pid.x] != 0 { ... }` and its k-th query reads
  `__clc_schedule[pid.x, k]`; each family's assembly declares the tables and makes one
  input per schedule (the case's `clc_schedules`). With clusters the schedule steals whole
  clusters, and a try_cancel either multicasts its response (`.multicast::cluster::all`: a
  `tma_load` with `cta_mask` over the cluster) or is issued by one fixed CTA of each
  cluster (by its rank, e.g. quack's scheduler warp of rank 0), whose response lands there
  alone and which alone may query it (a query in another CTA is refused; a CTA that waits
  for the response without asking never gets its bytes: P0-4). A condition on the cluster's
  index in the grid (`%clusterid`: quack's scheduler loop, skipped by a cluster with no
  first tile) selects clusters, not CTAs: the asker stays one fixed CTA, and a query must
  run under every such condition of the try_cancels it reads. The response may be read as one
  `ld.shared.b128` (TLX) or as two 64-bit halves packed by `mov.b128` before a query
  (`ld.shared.v2.b64`, or two `ld.shared.u64` at the response and 8 bytes past it, whatever
  the widths of their offsets and the try_cancel's (the symbol plus an immediate): the
  CuTe DSL kernels and their inline asm; a response packed again from queried halves is
  the same response, its is_canceled the same entry). An unpredicated `get_first_ctaid`,
  ISA-undefined for a response that is not canceled, is defined only where is_canceled
  holds: its value is read where the use runs only under that predicate (a uniform If
  arm or guard that implies it, a `selp` that picks it only then), and is data elsewhere
  (`interp.Conditional`). A response ring (TLX `clc_create_context` with several stages,
  claim k at stage k mod S; or stages laid out apart, as a struct of per-stage areas, each
  stage's response slot and mbarrier at a stride of its own) holds the k-th try_cancel and
  the k-th query of each role to stage k mod S (KIR assumes, false on an input where they
  differ: the role stops there, undecided), and a try_cancel's response slot to its
  mbarrier's stage (`sync.py` `_ring_site`, `_ring`). The strides come from the sites'
  offsets (a stage index times a constant: B between response slots, at least 16, and M
  between mbarriers, at least 8; 16 and 8 in TLX's arrays); S is the run of mbarriers
  initialized with one count from the ring's first one on at stride M (of one source line
  where M is 8).

## Determinism facts (P2)

Under policy `det` (the P0 translation of a case with `determinism`; both to_kir set it)
the translation records, on the write events (`kir.md` change 51, `specs.md` "P2"): a
reduction's `red` (`ops.red_op`: the op and type of an `atom`, `red` or bulk reduce opcode;
a TMA reduce's type from its descriptor, `tma.Desc.dtype`: Triton's `host_dtype`, the host
CUtensorMapDataType, or the decoded CUtensorMap dtype; without one, the op alone), and a
store's `nondet` / `nondet_maybe` from the nondet pass (`nondet.py`): a forward dataflow
over the function's CFG, run once per variant before the roles, that follows values
derived from an `atom`'s result, a timer (`ops.TIMERS`, shared with the barrier pass),
%smid, %gridid, %pm0..%pm7 (and `_64`), and with CLC %ctaid (on every path only), to the
value operands of global `st`, `red` and `atom` instructions, with "on every path" (must:
intersection at joins; a `selp` only if both arms or its condition are; a value computed
under guard g is must for instructions under the same g) against "on some path" (may),
through registers and the shared-memory cells (symbol, constant offset) of `st.shared` /
`ld.shared` whose address it resolves (a write it does not resolve drops every cell's
must). A bulk write (TMA or bulk store or reduce) issued by one thread names it (`issuer`,
`Translator.issuer_expr`), and `cp.async.bulk.commit_group` / `wait_group{.read}` become the
role's `bulk_commit` / `bulk_wait` events when every thread of the role runs them; otherwise
the role's issuers and group events are dropped (`translate._strip_issuers`). Without the
policy neither the pass nor the fields run, so the KIR is unchanged.

## Work anchors

A case's `work` names, per work field, where its value comes from
(`frontend/ptx/anchors.py`). A site names an instruction by its index in the entry
function as parsed; `translate.py` resolves the sites before it lowers switches, whose
compare chains would shift the indices:

* **Assignment anchor** (TLX: `{"batch": "off_z"}`): each assignment of the variable in
  the kernel function's Python source is an occurrence; its instructions are those whose
  kernel-file `.loc` frame lies in the assignment's span, and the variable is the one
  result that leaves that span (a register read outside it). An element of a tuple target
  narrows to the instructions computing that element. No result, or several, is a case
  error naming the candidates. A field the compiler folded away (its assignment runs, no
  register holds its value) is defined from there on with no value: -1, refused in a
  role that accesses a tensor whose segments `per` names it (only those accesses read
  it).
* **Load anchor** (`[{"load": "T", "where": "text"}]`; CuTe, and TLX in this translation
  only): `where` matches a source line as a substring of the line or of
  `<relpath>:<line>`; every global load of T located on a matching line is an anchor (DSL
  4.4.2: by line number only), and the field becomes the load's element index. A `where`
  that matches no line is a case error.
* **Get anchor** (`[{"get": "text", "word": n}]`, CuTe only; a list may mix load and get
  entries): every shared-memory read (`ld.shared*`) on a line `get` matches is an anchor,
  and the field becomes word `n` of what it reads, its n-th destination register: in the
  translation with handoff channels, the variable the read's `handoff_get` binds ("Handoffs"),
  the value the putter recorded (a scheduler's relayed work record: its batch index, say).
  Before that translation the word is data, a data root, so the channels are looked for; a
  word the read does not have is a case error.

Gating: TLX emits a `work` event in each region that defines every field, after the last
definition; a role that never defines some field gets none, and no region defining all of
them is a case error. A loop body starts with the fields the enclosing region defined
that have no anchor inside the loop (LLVM hoists a loop-invariant field, e.g. a TLX
megakernel's `off_h = cluster_cta_rank % H`, out of the work loop TTGIR defines it in;
every iteration sees that value); a field with an anchor in the loop starts undefined
there, as TTGIR's blocks. CuTe emits one at every anchor; fields are role variables, -1 until
set, and under a lane condition that depends on runtime values only the part of the
condition that is uniform per warp sets them (the work item is the role's).

## P1 pass (both families)

In the PTX translation (LKV_FRONTEND=ptx, the default) both frontends translate a
variant's PTX a second time with the P1 rules into one P1 KIR for P1-1, P1-2 and P1-3
(TLX/Triton: every specialization and geometry, also where its P0 translation is refused;
CuTe: every variant its P0 pass translates, its P0 KIR valid or not, unless the provenance
check refuses its inputs: `to_kir.run`, `frontend_cute.md` report.json `p1`): CuTe
`kir/<Kernel>__<digest>.p1.json`, TTGIR `<spec>.p1.json` (with a preferred cluster
geometry also `<spec>@cluster<dims>.p1.json`, all clusters preferred: "Clusters,
tcgen05, CLC"). It holds the P0 events, `named_bar` events and the events of the specs it
decides: for P1-1 `tmem` and `tmem_wait` events and the top-level `tmem` (`kir.md`
change 10; `frontend/ptx/tmem.py`, `ir_ops_ptx.md`, "tcgen05"), for P1-2 the bulk store,
group, write and warp-sync events below and the top-level `p1` and `cta_threads`, the
block's threads (`kir.md` changes 15 and 20; `frontend/ptx/bulk.py`, `ir_ops_ptx.md`,
"P1-2"), for P1-3 the same writes, landings, stores and warp syncs with the reads and
proxy fences below (`kir.md` change 24; `frontend/ptx/proxy.py`, "P1-3 pass"). The
top-level `p1` names the specs the KIR decides; a KIR with `tmem` and no
`p1` decides P1-1 alone (so a CuTe P1 KIR without a bulk store is the one the CuTe pass
always made).

One pass decides every spec (`translate.translate_p1`), and one spec's refusal never
takes another's verdict: a refusal tagged by one spec's rules (R1-R3, R5, R6 and R10
below for P1-1, `P1-2: ...` for P1-2, `P1-3: ...` for P1-3) leaves that spec refused and
the pass runs again for the others; one that no spec's rules make (R7, a
branch on data, the P0 rules, and a refusal of an event both P1-2 and P1-3 read while both
are decided) runs each spec alone. A variant without tcgen05 instructions has no P1-1, one
without a bulk store no P1-2, one without an async-proxy access of shared memory (a TMA or
bulk copy into it, a bulk store, a CLC `try_cancel`) no P1-3 (`not_applicable`), each seen
in its parsed PTX before anything is translated (also where the translation would be
refused). The
frontend's report.json `p1` lists one entry per outcome, each naming its `specs`: the KIR
(`checked`) first, then the specs refused (`refused`), failed (`error`, an internal
failure) or not applicable, with their reasons (the TLX/Triton `to_kir` also logs them,
as `<spec> refused|error|not_applicable: <why>`); a refused or failed spec is "not
checked" in the report. The P0 KIR and its verdicts never change (`lkv.py run --no-p1`
skips the pass: it sets `LKV_P1=0` for the TTGIR `to_kir`, which reads it, and passes
`--no-p1` to the CuTe `to_kir`; without it `LKV_P1=1`).

Roles. A role whose warps issue an mbarrier wait, arrive or commit only in part (a
thread-0 arrive or wait) is split into runs of issuing and non-issuing warps (a TTGIR
partition's parts are named `<partition>_w<first>_<last>`), because the P1 specs take a
role's mbarrier event as every warp's; the P0 KIR keeps its roles. A split default's parts
forward the warp-specialize captures as the whole default does where they store the same
values ("Threads and roles"). Where the pass decides
P1-2 (`bulk.finish`), the `let`s nothing reads are dropped from the P1 KIR (a P1 KIR of
P1-1 alone keeps them): a part of one warp binds per-lane values of its
lane-only loads (the thread model's tables) that only data reads, and those loads would
make their tensors metadata, whose contents the dump records only where P0 needs them;
the P1 specs read only events, so a dead `let` matters only where it fails on its own
(P0-1). A CuTe role's `threads_per_issue` is here the gcd of the threads that issue its
arrives ("Family conventions"), so that P1-2 can tell an arrive every thread of the role
issues (`specs.md` "P1-2"; a TLX/Triton role's is 1: P1-2 takes none of its arrives as
every thread's). P1-3 reads the arrive's own `every` instead (P1-3 pass).

### P1-1 pass

TMEM addresses are absolute or relative to the allocation. Absolute: the CuTe DSL's
fake-zero-base idiom (constants and integer arithmetic on them), `tmem.base` `zero` with
a 512-column allocation (whose address is 0, lane 0 and column 0: there a relative address
is the absolute one, so a kernel may mix both, e.g. a TLX kernel's own column constants
beside the allocation's address). Relative (`tmem.base` `relative`, any column count): an
`ld.shared.{b,u,s}32` of the slot of a `tcgen05.alloc` earlier in its basic block, with a
barrier sync between them that orders the allocating warp with every thread of the role
and nothing there that may write shared memory or the alloc's address register (as any
destination, a vector's or pair's too), whichever threads execute it (Triton: alloc,
barrier, the load, barrier), reads the allocation's address, the base `%T:tmem` (`mem.py`).
That sync is an unguarded `bar.sync` / `barrier.sync` or `bar.red` / `barrier.red` with no
thread count, or with a constant one (in a register: its value where the barrier reads it,
unknown if the register is written again before the load) of at least the threads of the
role before any split into runs of warps (a P1 split, "Roles" above, or CuTe's partition
refinement; `tmem.py` `_orders`). So does such a load in another block or role that a named
barrier B publishes (CuTe's TmemAllocator: warp 0 allocates in a block of its own, then
every warp of the epilogue and the MMA warp runs `bar.sync 2, 160` and loads the slot):
every path to the load runs a sync of B, outside loops, with no shared write after it
(back through each block's one predecessor); the allocation runs on every run of its warp,
no runtime condition around it, and the first named barrier after it on its path, before
any shared write, is a sync of B; both syncs are their roles' first named barriers of B;
every named barrier of B any role runs has one count, each role's first one is a sync
outside loops, and exactly that many threads run B (`tmem.P1._published`, checked once
every role is translated; quack's MMA warp later arrives on the same barrier). B's first
phase then holds every thread's first sync of B, the allocating warp's after its
allocation (a sync blocks until its phase completes, so no thread's later arrive or sync
can count toward the first). Else it is refused (R1, "tcgen05.alloc's address read back after a named
barrier: ..."). A full cluster barrier publishes the slot the same way (CuTe's 2-CTA
TmemAllocator: warp 0 allocates, then every thread runs `tcgen05.fence::before_thread_sync`,
`barrier.cluster.arrive.release` and `barrier.cluster.wait.acquire`,
`tcgen05.fence::after_thread_sync`, and loads the slot): every path to the load runs an
unguarded `barrier.cluster.wait` outside loops with no shared write after it; the first
barrier after the allocation on its path is an unguarded `barrier.cluster.arrive` that
releases (not `.relaxed`), the allocating role's first cluster arrive; the reader's wait is
its role's first cluster wait; and every role's first cluster barrier operation is an
arrive of every thread, outside loops (`tmem.P1._published_cluster`). A thread arrives once
per phase of the cluster barrier, so a role's first wait waits for the first phase, which
completes only once every thread of the cluster made its first arrive, the allocating
warp's after its allocation. Else refused (R1, "... after a cluster barrier: ...").
After only a `bar.arrive`, a guarded barrier or a smaller count, or with
the alloc's address register written in between, the load is a plain shared load: a TMEM
address from it is data (R1). A TMEM address is that base plus an offset,
carried through loop-carried slots like any address and forwarded whole through
warp-specialize captures; a 32-bit address LLVM computes with 64-bit arithmetic on it,
`trunc(zext(base + o) + p)`, is read as `base + o + trunc(p)` (the same 32 bits:
truncation distributes over sums, differences and products). That the slot holds the address is trust (no other role writes
it; `SKILL.md` trust item 5). In a P1-1 pass a shuffle that broadcasts one source lane
gives that lane's value, an expression of the warp (a TMEM address of each warp's lane
quarter stays a uniform loop slot plus its warp part), where the P0 pass keeps a lane
table. The tags are the legacy CuTe P1 pass's where the reason is the same
(`frontend_cute.md`); R10 is new:

| # | Refused |
|---|---|
| R1 | a TMEM address that is data (e.g. read back from shared memory other than as above), a memory address, or an address that is no offset from the allocation's |
| R2 | not exactly one allocation, one in a loop or under a runtime lane condition, or with a non-constant or unsupported column count |
| R3 | absolute addresses with an allocation under 512 columns, also mixed with relative ones |
| R5 | shapes and kinds outside `ir_ops_ptx.md`, an unknown M or N, an M other than 128 (cta_group::1) or 128 / 256 (cta_group::2), an N outside [8, 256], cta_group::2 without a cluster of CTA pairs |
| R6 | an ld/st with part of a warp active, a lane-varying address or under a runtime lane condition; a cp/mma in a role of several warps, under a runtime lane condition, issued by several threads or with a lane-varying operand |
| R7 | a named barrier or `tcgen05.wait` reached by part of the role, a named-barrier id or count that is not constant (one uniform per warp splits the role), a count that is not a positive multiple of 32; an mbarrier wait, arrive or commit under a runtime lane condition in a role of several warps |
| R10 | a role whose cp/mma are not all issued alike (an elected lane, or one fixed thread; the other lanes of an elect.sync, under its negation, are a kind of their own), or a commit by another kind of thread than its role's cp/mma to another CTA or under a lane condition that depends on runtime values: P1-1 takes a commit to cover the same thread's earlier cp/mma. Another commit by another kind of thread (thread 0's, where the cp/mma are the elected lane's: which lane elect.sync elects is unspecified) is a plain `arrive` at the commit, noted: what it is where the threads differ; where they are one thread it arrives later, which only adds orders (`tmem._r10`). It is made before the role's arrivals are counted (`tmem.P1.r10`, then `mem._issue_counts`), so it arrives once per issuing thread, as the commit did |

A branch on data whose arms are straight-line code that sets registers and accesses
tensor memory only (tcgen05.ld/st/wait and register instructions: a lazy rescale's
`if min(a) < 1.0:` of a TMEM accumulator) is no root in a P1 pass
(`Translator._maybe_arms`, KIR change 45): each arm runs as if taken, under the enclosing
mask, its tcgen05 events marked `maybe` (an ld/st `"arm"` when an unpredicated wait of
its kind follows it in the arm), and the registers the arms set differently are data at
the join. P1-1 decides with those accesses present, and a violation that needs one of
them is not certain (specs.md, U3). An arm with any other instruction than register
arithmetic (`_MAYBE_ALU`: no barrier, mbarrier operation, memory access or bulk wait,
which another P1 model could read) or with control flow keeps the branch a root, refused
as before; the P0 pass runs such arms as before (`Translator._inert`).

### P1-2 pass

Events. A bulk store (TMA or non-tensor, store or reduce) is a `bulk_store` per
issuing thread: its warp, its lane (absent for the elected lane of a full-warp
`elect.sync`), the shared source (symbol, byte offset, bytes: a TMA store's hardware box
times the element bytes, for a packed sub-byte format its shared image, as below; a bulk
store's size) and, through an in-kernel descriptor, the 128-byte tensormap it reads
(`tmap`: Triton's scratch and the slot's byte offset). A store several lanes of a warp
execute (a CuTe TMA store by a whole warp, which ptxas issues in a waterfall loop, one
copy per distinct operands) is a `bulk_store` per executing lane with that lane's
operands: as many stores as ptxas may issue, or more, and each lane must execute its
commit and wait groups.
`cp.async.bulk.commit_group` and `cp.async.bulk.wait_group{.read} N` are `bulk_commit`
and `bulk_wait` events of the role. Writes of shared memory (the rows of
interp.SHARED_WRITERS, as for the captures, "Threads and roles") are `smem_write` events per
executing thread (in a thread loop): st.shared and generic st to a shared address
(vector width times element size), atom and red on shared memory, stmatrix (m8n8
.x1/.x2/.x4: each address-providing lane writes a 16-byte row; `sync`: one
warp-synchronizing instruction), and with `async` the landings of TMA loads (the
hardware box), bulk g2s copies (their size) and cp.async (its copy size), and of
writes into another CTA (st.async, red.async, shared::cluster bulk copies and reduces
through a mapa address: `async` with `cta`, the destination's rank; a multicast TMA load
lands in each CTA its constant CTA mask names, at the same offset: one such event per
CTA). The landing of a
TMA or bulk load names its load's mbarrier (`bar`, `idx`: the slot of the one
`tma_load` the translation emits for it, right after it in the role's trace with only
its footprint `gload` between; through a select of descriptors, its arm's, both under the
arm's condition), which lets P1-2 order the landing before a later store
through that mbarrier's bytes (`specs.md` P1-2); a cta_group::2 load completing on its
pair leader's mbarrier names that slot with `leader`, as its `tma_load` does. The messages
Triton cuts a block into ("TMA descriptors" above) have one `tma_load`, which carries the block's
bytes: each later message's landing names the block's slot too, and the `tma_load`, emitted
at the first message, moves after the latest landing of the block (P1 KIR only; the P0 KIR
keeps it at the first message), so that every landing of the block lies before its load
with only the block's other landings between (`tma._later_landed`). A block one
instruction copies through the elected lanes of several warps is one `tma_load` right
after that instruction's landings (a P1 pass that splits the role per warp leaves each
role part of the block's boxes: refused, as any incomplete block). Where the load computes
the slot index only after the landing and only `let`s and `gload`s lie between the landing
and the `let`s the index reads, the landing moves right after those `let`s
(`bulk._past_lets`) and names the slot. A multicast load, one whose mbarrier is a select
between arrays or one whose index is computed after another statement names none (P1-3
takes the order of such a landing with a generic access as undecided, U3, never a race:
`specs.md` "P1-3"). A TMA store is one `bulk_store` per
message, with that message's source; where a P1 pass leaves a role only some messages of a
block (TLX's epilogue: warps 0 and 1 each store one box of the block, and a thread-0 arrive
splits warp 0 off), that role gets its messages' `bulk_store`s and no `tma_store` of the
block, which only the P0 specs read and the P0 pass emits (`tma._store_through`).
`tensormap.cp_fenceproxy` is a `tmap_write` of each executing warp. A `bar.warp.sync` or
`elect.sync` with the constant full member mask (-1) that every lane of every warp of the
role executes, not under a data predicate, is a `warp_sync` of the role (`kir.md` change
20; `bulk.warp_sync`); with another or a runtime mask, under a lane condition, executed by
part of the role or under a data predicate it is no event, which only leaves an order out
(the P0 pass drops `bar.warp.sync`, and `elect.sync` is no event there). The other `.sync`
warp instructions (`shfl.sync`, `vote.sync`, `redux.sync`, `match.sync`) synchronize the
same way but are no event: P1-2 leaves a pair they might order undecided (U2), not FAIL.
Shared symbols: every `.extern .shared` variable starts at the dynamic shared memory, so
all of them are the first one.

Partial waits (P1-2 and P1-3, `tmem.py` "Partial waits"). Both specs take a role's mbarrier
wait as every thread's: a thread that passed a position passed the waits before it, and
they returned (`specs.md` "P1-2", happens-before). A wait executed by a fixed set S of
lanes keeps that reading when no other thread of the role can pass its position before S
did. The usual shape is a producer loop under `if lane == 0:`, with all lanes meeting
at a cluster barrier after it.
* S is fixed: neither a runtime value nor `elect.sync` decides which lanes it holds.
* From the wait on, no thread outside S may issue an instruction that may be an event of
  P1-2 or P1-3 or order one. That covers loads, stores and atomics other than of global,
  local, param or const memory, bulk copies, barriers, fences, tcgen05 and warp-level
  synchronization.
* That holds until a rendezvous of the role: a full-mask `bar.warp.sync` or `elect.sync`,
  or a `barrier.cluster.wait` after a `barrier.cluster.arrive` since the wait.
* The rendezvous must be executed by every thread of the role, outside every loop and
  uniform branch, so that it follows the wait on every path.
* Its kind must be one that no subset of the role's threads executed alone. These
  rendezvous pair by count, so an earlier one of S alone would pair with the other
  threads' later one.
* Before the rendezvous, an every-thread `barrier.cluster.arrive` is allowed: a phase
  completes only once S's threads arrived too, after the wait. So is `tcgen05.fence::*`,
  which P1-2 and P1-3 do not model.
* A wait inside a loop also needs every instruction of the loop body before it to be S's,
  since the next iteration runs them after the wait.

Pruning and disjointness. The byte interval each write, store and fixed object covers
is bounded statically over its executing threads (`expr.interval`, plus urem and srem
by a positive constant, the ring index of a loop-carried counter, LLVM's x srem 2^j
(also shifted left, its mask cut to the bits that reach the result), and x ^ m for
x >= 0 inside [lo & ~M, hi | M], [lo, hi] x's bounds and M every bit up to the highest
one m may set, no bound where M holds the sign bit (e.g. ~x); no bound where a value
may wrap its width, as in `expr.interval`; P0 keeps `expr.interval`).
A shared-memory address swizzled as the CuTe DSL's layouts are, (base + off) ^
g(base + off) with g reading and setting only bits below the symbol's alignment, is
base + (off ^ g(off)), and so is (base + off) ^ g for a g that holds no address and has
no bit at or above the alignment (a swizzle term computed apart, e.g. a loop counter's
`c << 5`; its bits from `expr._ones`, each induction variable masked to its bounds over
its loop's trips, which a `while`'s latch test `c != 4` or `c <u 4` bounds as a counted
loop's would: `bulk._below`, `Translator.iv_range`, `_latch_count`) (`bulk.unswizzle`,
P1-2 passes and translations with handoff channels only: elsewhere such an address is
data). A TMA through a packed sub-byte descriptor covers its shared image: 16U4_ALIGN16B
and 16U6_ALIGN16B put each 8 / 12 packed bytes at the start of 16 shared bytes,
16U4_ALIGN8B packs them (measured: `tests/ptx/test_gpu_tma_subbyte.py`). A
`smem_write` that cannot meet any store source of its symbol is dropped, and so are the
`warp_sync`s of a role left with no store and no write (they order only its own) and the
loops and ifs they leave empty (a loop left with `let`s stays: they may carry values out
of it). Shared bytes written outside the events must not meet a store source: the
mbarrier objects (8 bytes per initialized slot, and per slot an `mbarrier.inval` names),
tensormap staging buffers
(`tensormap.replace`, 128 bytes), tcgen05.alloc's address slot (4 bytes) and CLC
responses (16 bytes); a write under a predicate that depends on data must not meet one
either (it is no event), and neither may a generic write whose lanes depend on runtime
values (CuTe's bias staging by the threads `t < 28` with `8 t < n - 224 tile`), checked
as one over the bytes of every thread its mask's static conjuncts allow (through LLVM's
`not (a or b)`; `bulk._lane_maybe`). Such an object's bytes take the basic induction variables'
bounds where its offset has none of its own ("Handoffs" above: CLC responses in a ring
that a pointer stepped beside the loop counter indexes), and the store sources and the
async-proxy landings they are checked against take them too, met with their own
(`bulk._range_iv`: a loop counter i >= 0 makes LLVM's i srem 2^j lie in [0, 2^j), so an
epilogue staging buffer indexed by the tile counter misses tcgen05.alloc's slot; the
pruning keeps the sources' own bounds; they only narrow static bounds: a source or
landing without static bounds of its own stays checked per input, below, whatever its
induction footprint). Against a store source with
static bounds that is checked statically; one without static bounds (an offset from a loop-carried slot or a
parameter, as in the CuTe NVFP4 backward's epilogue) is checked on each input, by P1-2
alone: its `bulk_store` lists those bytes of its symbol in `misses` (`kir.md` change
19), one run per stretch of adjacent bytes naming what writes them (set by
`bulk.finish` once every role is pruned, so with every role's data-predicated writes),
and on an input where the bytes it reads (its source read signed, as every offset) meet
a run, P1-2 is undecided there (U5, `specs.md` "P1-2"; never a PASS). The role's trace
goes on (no KIR `assume`), so P1-1, decided on the same P1 KIR, is unaffected. Such
bytes without static bounds of their own meet every store source. (The pruning compares
offsets across CTAs: every CTA has the same shared-memory layout.)

Refusals (`P1-2: ...`; P0 is unaffected): a store, write or group under a lane condition
that depends on runtime values, or that depends on which lane `elect.sync` elects (as
every event: a lane condition beside `elect.sync`, an operand that differs between the
lanes of a warp) or runs under a negated `elect.sync`; a commit or wait under a
predicate that depends on data; a global store or atomic into a buffer that holds the tensormaps
of bulk stores (only `tensormap.cp_fenceproxy` is a tensormap write); a commit or wait
that a bulk store issuer of its role does not execute (warp 0 alone executing one covers
its elected lane, as Triton emits around a descriptor copy);
`wait_group.sync_restrict::proxy::async`; an mbarrier wait under a lane condition that
depends on runtime values or under `elect.sync`, or one by part of a warp that "Partial
waits" above does not allow (another thread's instruction or another lane's partial wait
before the rendezvous, a loop body with other threads' instructions);
an address that is no shared symbol plus an offset, a tensormap address of unknown
provenance; a bulk copy whose size is no positive constant; a packed sub-byte box that
is no whole number of 16-element groups; a multicast TMA load whose CTA mask is not a
constant or names a CTA outside the cluster; stmatrix shapes other than m8n8; the fixed
objects and data-predicated writes above that may meet a store source with static bounds,
or have no static bounds themselves.
Tagged `R7:` as in the P1-1 pass (the `named_bar` events, the role split): a named
barrier reached by part of the role, a named-barrier id or count that is not constant
(one uniform per warp splits the role), a count that is not a positive multiple of 32,
an mbarrier wait, arrive or commit under a runtime lane condition in a role of several
warps. `mbarrier.inval` is an `inval` event in the P1 pass too (`kir.md` change 33; it was
refused, untagged): a private synchronous cycle stays in the P1 KIR, whose Lean evaluation
stops at a model limit where another role uses an invalidated slot (e.g. the warps a role
split off that wait on its cycle's slot).

### P1-3 pass

Events (`kir.md` change 24; `proxy.py`, and `bulk.py` for what P1-2 reads too). The
async-proxy accesses are bulk.py's: a TMA or bulk g2s load's landing, a shared::cluster
bulk copy's landing in another CTA, and a CLC response (`clusterlaunchcontrol.try_cancel`,
16 bytes: an `smem_write` naming the mbarrier of the CLC `tma_load`; with
`.multicast::cluster::all` one per CTA of the cluster) are `smem_write`s with `async` and
`proxy` `"async"`; a bulk store's source is its `bulk_store`. A multicast TMA load's landing
names its destination CTA's slot (`bar`/`idx` with `cta`), the slot each destination's
bytes complete on, where its load has a CTA mask and no `leader`; a shared::cluster bulk
copy's landing names the slot of its `complete_tx` (its load) in the destination CTA. A TMA
or bulk load whose destination is a shared::cluster address of the issuing CTA (a mapa to its
own rank; the P0 rule refuses another destination) names its load's slot: in a cluster of one
CTA as a local landing does, for P1-2 too, and in a cluster of several CTAs as the slot in
that CTA (`bar`/`idx` with `cta`, P1-3 only). The landings of `cp.async`,
`st.async` and `red.async` are generic-proxy writes (no `proxy`; PTX ISA: those copies
access memory through the generic proxy), as are bulk.py's plain writes of shared memory.
Generic reads of shared memory are `smem_read`s: `ld.shared` and a generic `ld` of a shared
address (the vector width times the element size), `ldmatrix` (m8n8 .x1/.x2/.x4, m16n16
.x1/.x2: each of the first 8 or 16 rows' lanes gives the address of a 16-byte row, ISA
`ldmatrix`), one event of the threads of the role that execute the instruction, its offsets
a tensor over the role's threads (the `%t` axis of `interp.mem_event`) with a `mask` of the
executing ones (absent: every thread), or one per executing thread (`warp`, `lane`; absent:
the elected lane) where one thread executes it or no tensor expression carries its offset.
A read through a mapa address names that CTA (`cta`); `ld.shared::cluster` has no op-table
row, so every pass refuses it. A bi-directional `fence.proxy.async` with no state space,
`.shared::cta` or `.shared::cluster` (and `membar.proxy.async`, its synonym) is a
`proxy_fence`: of the whole role (no `warp`) where every thread of the role executes it, else
per executing thread; `cluster` for no state space and `.shared::cluster`.
`fence.proxy.async.global`, `fence.proxy.alias`, `fence.proxy.tensormap`, `fence.{sc,acq_rel}`
and `fence.mbarrier_init` order no async-proxy shared-memory access and are no event (the P0
pass drops every fence). An arrive is `every` (`tmem.P1.every`) where every thread of the
role issues it (TLX's `alloc_warp_barrier` release), or one lane of each warp right after a
`warp_sync` of the role (TLX's per-warp arrive: `bar.warp.sync -1` then lane 0's arrive),
or, with fixed lanes, when its issuers include every thread that issued an instruction that
may be or order a P1-2 or P1-3 event since the role's last rendezvous ("Partial waits"; the
other threads passed all their events at it). Inside a loop that counts the whole loop body,
whose instructions after the arrive run before it in the next iteration.
P1-3 then takes the arrive as one every thread of its role passed. An arrive that one thread
issues under a mask with no `elect.sync` names it (`who`, `kir.md` change 46): P1-2 then
takes a store of that thread whose completing wait precedes the arrive as complete once a
wait needs that arrive.

Pruning. An `smem_read` that cannot meet an async-proxy landing of its symbol is dropped (a
read conflicts only with a write; a bulk store's source read is a read); a generic write is
kept where it may meet a landing or a store source, a landing where it may meet a generic
access (and, as before, a write where it may meet a store source for P1-2). The fixed
objects (mbarrier objects, tensormap staging buffers, tcgen05.alloc's slot; a CLC response is
an event, not a fixed object, in a P1-3 pass) and the reads and writes under a data predicate
(no events) must not meet an async-proxy access, as for P1-2's store sources: checked
statically against an access with static bounds (refused where they may meet it), and on
each input against one without (a TMA or bulk load whose destination offset comes from a
loop-carried slot or a parameter, e.g. a bulk copy into the stage of a ring buffer): its
`smem_write` (`bulk_store`) lists those bytes of its symbol in `misses` (`kir.md` change 24;
a store's as P1-2's, change 19), one run per stretch naming what accesses them (a landing's
also the data-predicated reads), and on an input where the access meets a run, P1-3 is
undecided there (U5, `specs.md` "P1-3").

Refusals (`P1-3: ...`; P0, P1-1 and P1-2 are unaffected): a read at an address that is no
shared symbol plus an offset, of no known size, or through a pair's peer address; an
ldmatrix shape other than the above; a read under a predicate that depends on data that may
meet an async-proxy landing with static bounds, and so a write any async-proxy access (above:
against one without, a run of its `misses`; dropped where it can meet none); a proxy fence under a
predicate that depends on data or a lane condition that depends on runtime values; a
uni-directional proxy fence (`fence.proxy.async::generic.{release,acquire}.sync_restrict`,
`membar.proxy.async::...`: not modeled); a fixed object that may meet an async-proxy access
with static bounds, or one without static bounds itself.
bulk.py's refusals of events both specs read (a bulk copy of unknown size, a write into
another CTA at an address that is no shared symbol plus an offset, a stmatrix shape, a
multicast mask that is not a constant or names a CTA outside the cluster, an mbarrier wait
of part of a warp) are tagged with the one spec decided, and untagged where both are, so that
each runs alone (`translate.translate_p1`).

## The P0-6 barrier pass (both families)

`frontend/ptx/nbar.py` translates every variant's PTX once more, for P0-6 "named
barriers convergent" (`specs.md` "P0-6"), into the P0-6 KIR (`<spec>.nb.json` next to
the TTGIR dump, also `<spec>@cluster<dims>.nb.json` for a preferred cluster geometry,
`<Kernel>__<digest>.nb.json` in the CuTe `kir/`; `kir.md` change 14):
in both families, whatever `LKV_FRONTEND` selects (also `legacy`), and also for variants
whose P0 translation is refused, but for a cluster geometry LKV does not check ("Launch
records", "Clusters, tcgen05, CLC"). It reuses this frontend's parser, CFG, regions, roles,
driver (translate.py: refusals, a role translated per run of warps) and exact interpreter
(`interp.Translator` subclassed), and emits no P0 event: its slice is the control flow,
the named barriers and the values that decide them.

- **Roles.** The roles above, a padding state's role included whether or not it emits
  an event (its warps run the code before the dispatch too); split into warp ranges (SplitWarps) at every
  barrier-deciding condition that is uniform within each warp but differs over the role
  (`partition1:w12-12`, `warps4_7`). The dispatch's fork barriers (`barrier.sync 1`
  without a count, in any spelling) are skipped: cfg.py checks their protocol.
- **Values.** Exact expressions as above; data carries a class over the role's threads,
  `u` (one value), `l` (per lane, the same in every warp), `w` (per warp), `t` (any),
  `nondet` (strong loads, atomics, timers, test/try_wait outside the wait idiom) and the
  strong loads it comes from. Class-`u` data without a strong load becomes a fresh
  uniform symbol, so arithmetic on it stays exact (an address keeps its base tensor, a
  condition on it its comparison); a KIR expression never reads one (a branch on it is
  an `nb_rep` region). Loads by address class: shared memory (a weak `ld.shared`,
  generic, `ldmatrix`: per lane; `ld.shared::cluster` has no op table row, so `t`; a
  strong `ld.shared` is a strong load), weak loads of tensors the kernel never writes
  (by name);
  collectives (`redux`, `vote`, `shfl.idx` from one lane) of per-lane data are uniform.
  A weak integer load of a 1-D tensor whose contents the dump recorded and the kernel
  never writes is an exact metadata `load` (mem.py, as in the P0 translation): the TTGIR
  hook declares such tensors with their `<t>.shape.0`/`<t>.stride.0` params and
  `_input`'s checks (`_metadata_problem`: recorded, contiguous (a view too: its recorded
  contents are its own elements, read from its data pointer), not stale, no storage
  shared with a written tensor; none for an input whose contents the case gives,
  `metadata_contents`), the CuTe hook as flat buffers of `<t>.nb_len`
  elements (every launch recorded the contents or the case gives them,
  `metadata_contents`; 1-D contiguous, no storage shared with a written tensor). Both make
  those checks before the pass, with its write set (`nbar.writes`, policy `nb_written`),
  so a tensor that fails them is uniform data and the pass runs once, on the PTX parsed
  once; CuTe checks staleness after the P0 translations (their write sets), translating
  the variant again without a stale tensor whose contents the case does not give
  (`frontend_cute.md`). Where the PTX alone cannot tell that write set (a store through a
  pointer read back from shared memory, which `translate._Bases` does not follow), the P0
  translation's, from its events, stands for it if that translation does not refuse
  (`to_kir.p0_written`); else it stays unknown, and no tensor is metadata.
  A spin loop's accepted value (every source a strong load of a uniform address its exit
  test accepted; also LLVM's rotated `if accept(v0) skip; else spin`) is published
  (`u`) in the register that holds it as loaded (or a copy) at every exit; a value
  computed from it in the loop is `t`, not nondet. An instruction without an op table
  row computes `t` data unless it may be a barrier or a branch (error). An instruction
  under a data predicate leaves its destinations, and the carry flag a `.cc` instruction
  writes, merged with their earlier values (the classes joined).
- **Captures.** A TLX/Triton dispatch's warp-specialize captures ("Threads and roles")
  are forwarded by the P0 translation's rules (interp.py; the default translated first):
  a worker's `ld.shared` of capture bytes holds the default's value of the launch, exact
  (e.g. a per-cluster plan read from a metadata tensor, so the workers' loops over it are
  exact KIR loops), and its registers of other bytes are shared-memory data. The pass's
  own paths keep those rules sound: a capture store inside an arm of a branch on data or
  of an `nb_rep` region, or in a divergent region, records none; a default split by warps
  records none; a TMA load (no box here) and an instruction without an op table row, or
  one it refuses, that has a memory operand may write any byte (the latter of any CTA); an
  mbarrier event and the mbarrier operand of a bulk copy, `st.async` or CLC request write
  its object's 8 bytes asynchronously (per event: the P0 translation instead refuses a
  kernel whose forwarded capture lies in an mbarrier array, `check_capture_barriers`); a
  write whose offsets have no static bounds gets the P0 translation's KIR `assume`s (a
  thread loop where they differ per thread), unless one would read a symbol of a loop
  translated by classes: then the captures it may touch are unknown. A write that may
  overwrite a capture a worker read (also where a loop's exact attempt caught the
  refusal), a refusal of a kernel with a dispatch, and a translation that forwarded
  nothing but assumed such misses make the pass translate the variant again without
  captures; the KIR's `nbar.captured` counts the capture bytes forwarded and
  `nbar.captures_why` says why there are none (kir.md change 34).
- **Control flow.** An If deciding no barrier runs both arms for their values; one
  deciding a barrier is a KIR `if` (exact uniform), a split (per warp), two `nb_rep`
  regions (class-u data or a symbol), or divergent: both arms translated with every
  barrier in them an `nb_open`, certain if every enclosing divergent condition is (for
  a barrier without `.aligned`, none of them by lanes alone) and it lies in no `nb_rep`
  region, with the innermost reason, else with the innermost condition that is not
  certain. A loop is exact (KIR `for`/`while`) if interp's `run_loop` takes it, else
  iterated to a class fixed point (at most 8 rounds) and translated once more: an
  `nb_rep` region if its exit is uniform, divergent (`nb_open` kind `loop`) if not. A
  register the loop's header writes before any read on every path (a copy of its counter
  that LLVM reads after the loop, e.g. an overflow guard `count > 2^31 - 2` behind a CLC
  loop) starts the fixed point as uniform: its value before the loop reaches no read. Each
  class also records whether the value is uniform over the role before warp splitting
  (thread-index instances over all its warps; symbols and loads inherit it); an `nb_rep`
  region whose condition is gets the key `<role>@<PTX line>`, the same in every split
  role, so Lean may pair a barrier the split roles share in it (`specs.md` "P0-6"),
  unless the regions' path signatures differ: a split role records what each register
  is computed from and under which decisions it resolved to one arm (or held as its own
  warps' instance), and `_sign` appends `#<n>` to a key whose split roles' signatures
  differ.
  Classes also record whether a value is alike in corresponding lanes of every warp of
  that role, so a warp collective (`vote`, `redux`, `shfl.idx` from one lane) of such
  per-lane data (e.g. a varlen tile scheduler's warp scan of sequence lengths) keys too.
  A barrier-free If on an exact condition uniform over the role around a loop is
  interp's KIR `if` (else its arms run under the mask), so the loop can be exact.
  An exact loop carries a register whose value holds a symbol (a class-u value, which no
  KIR expression reads) without a slot, as a fresh symbol of its own
  (`carried_symbol`), where its entry value is one value over the role and it is dead
  after the loop: each back edge must leave it one value too (else it is carried as data,
  as interp carries a register the body turns into data). It is one value over the role
  before warp splitting too where its entry value is and each back edge leaves it so
  (else the loop is translated again with it not so), as a class loop's symbols are, so
  the parts of a split role share the keys of the regions whose conditions it reaches.
  A branch or mask around a
  barrier, or an exit of a loop holding one, computed from it, and such a register live
  after the loop, make the loop translated by classes, as before (e.g. a TMEM address an
  epilogue loop steps, from the read-back of `tcgen05.alloc`'s slot: before, a class loop
  whose `nb_rep` regions the parts of a split role key apart).
- **Shape.** As in the P0 translation, irreducible flow is made reducible by node
  splitting and a loop with exits to several blocks gets a copy of a path that only
  returns to its header (`cfg.build_split`, "Control flow"); the copies are counted in the
  KIR's `nbar.split_blocks`.
- **Refusals** (P0-6 UNDECIDED for the variant, `nb_not_checked`): what cfg.py and
  regions.py still refuse (several dispatches, a loop with exits to two blocks, several
  rets; a switch `brx.idx` is `cfg.lower_switches`' compare chain as in the P0
  translation, refused only if its index is not provably in range), a call, roles that
  are not warp ranges; failures are ERRORs (`kind` `error`), among them a parameter the
  launches do not give (`P0-6 pass: ...`).
- **Audit.** The KIR's `nbar.sites` (copied into report.json `variants_nb[].nb_sites`)
  lists every barrier instruction reached with its role, PTX line, loc, status
  (`counted` or `open`), kind, certainty and reason.
- **Cost.** Classifying a value enumerates its thread-index instances, so the pass
  classifies only what can decide a barrier: a class fixed point classifies the registers
  live at the loop's header or after its exit (regions.py liveness; a register the loop
  writes and nothing reads later reaches no decision) and a weak load's address only if
  the loaded value's class depends on it (shared memory, a tensor the kernel never
  writes). The substitutions are memoized per translator across
  expressions, as in every pass (interp's `memo`; the values of a role share their
  thread-dependent subexpressions). Inside an enclosing loop's fixed-point round, whose
  statements are dropped, a loop's final pass (its `nb_rep` or divergent region) is
  skipped: discarded work leaves no trace (interp's `restore` forgets it, the variable
  names it made included), so the KIR does not change. The TTGIR hook makes its P0-6
  KIRs (one per specialization and cluster geometry) as tasks of `to_kir`'s fork pool,
  with its P0 and P1 KIRs: up to `--jobs` forked processes, one KIR each (`lkv.py run`
  passes `to_kir --jobs`; the results and files are the same in any order).

### The witness pass

Where the barrier pass emits an `nb_open` that is certain but for a repeated region
around it (`Facts.rep_blocked`), `nbar.translate` translates the PTX once more with
`frontend/ptx/nbwit.py`'s memory and translator classes into a witness KIR (`kir.md`
change 23; `<spec>.nbw.json` next to the `.nb.json`, `<Kernel>__<digest>.nbw.json` in the
CuTe `kir/`, recorded as the variant's `nb.witness`; `specs.md` "P0-6", witness run). It
is the barrier pass's translation with values fixed where the run fixes the control: no
divergent or repeated region, no loop translated by classes, no arm of a branch on data and
no data predicate around the instruction ("exact" below).

- **Sync tensors**: the 4- or 8-byte tensors an atomic or a strong load of the barrier
  pass accesses, declared as P0-7's (role `workspace`, `sync` width; CuTe: flat, a
  non-contiguous one refuses the witness KIR alone). Their words start at 0 (Lean's takes):
  a launch whose recorded contents, or the case's `metadata_contents`, hold a nonzero word
  refuses the witness KIR; where an earlier launch writes the tensor (the dump's CPU run
  skips it, so the recorded contents are stale) or nothing was recorded, `nbar.start_assumed`
  says so (the FAIL note names it). The TTGIR inputs carry P0-7's co-resident capacity
  (`_capacity`; CuTe none).
- **Claims.** An exact `atom.add` of a sync word whose result register is written, by one
  thread of the role (the mask's thread-varying part; `(tid | rank) == 0` is split into
  its conjuncts), with an index and add uniform over the role, by at most one CTA of a
  cluster (a condition `%cluster_ctarank == k` of the mask or of an open uniform branch;
  none needed without clusters): a `gclaim`, its old value a fresh variable (under a
  uniform condition, a variable declared before the `if` that the claim's arm sets); the
  top level says `representative: ["claims"]`.
- **Stores.** An exact store of one value, the same word and value in every thread that
  executes it (`{ %r }` operands of inline asm included): a `gsig`.
- **Writes the run does not fix**: every other atomic, reduction or store of a sync word,
  any under control the run does not fix, and each word of a write of several (a vector or
  wider store). Where its word is a value of the launch alone (parameters, constants, the
  program id) it is a `gdirty` at the start of the role (Lean reads no value of that word);
  elsewhere it is not seen (`nbar.unseen` counts them per tensor; the witness run's
  assumption, `specs.md`, where the run takes that tensor). An access of part of a sync word
  refuses the witness KIR.
- **Takes.** The value a spin loop publishes (the barrier pass's published value: a class
  loop or a rotated spin on one strong load at a uniform address) is, where the run fixes
  the control and the address is one sync word, a `gtake` of that word whose `accept` is
  the loop's exit condition as a function of the loaded value: the loop body's straight-line
  code before its one controlling branch, from the load on, holds only value
  instructions, executed again with the loaded register bound to the take's variable.
  The registers the spin publishes read that variable.
- **Captures.** The warp-specialize capture forwarding of the barrier pass runs here too,
  where a value made from takes of words of the launch alone also reaches a worker, which
  takes the same words with the same tests (the published value, again); a conflict with
  a capture a worker read refuses the witness KIR.
- **Partly fixed conditions.** `and.pred` / `or.pred` of an exact predicate `a` and a data
  one is data except where `a` decides it (false for `and`, true for `or`); a branch on it
  around barriers or sync accesses, where the run fixes the control, is a KIR `if` on that
  value of `a` whose other side is an `assume` false (the role stops: the run does not fix
  that branch). A branch on data whose arms may leave a loop translated exactly stops the
  role likewise where a uniform condition of the loop body guards it (another CTA's path,
  e.g. a non-leader's); where none does, every CTA running the loop would stop, and the
  loop is translated by classes instead (its writes of sync words unknown, the role going
  on after it).
- **Fork barriers.** The warp-specialize dispatch's fork barriers, which the barrier pass
  skips, are `named_bar` events of the whole CTA (`all`, the block's threads) where the run
  fixes the control, so that Lean's schedule of the run (`witnessReach`) runs each worker's
  region after the default's fork; elsewhere a fork is an `nb_open` that is not certain.
- **Unknown values.** A KIR `if` on a uniform condition whose arms leave a register one
  exact value and one of data (also the merge of a branch on such a condition translated
  under a mask) binds an `unknown` variable for the data one, so the merge is a select:
  where the exact arm ran the register stays exact (Lean reads only the operand a select
  takes), elsewhere a role that uses it stops. `uniform` reads an expression under the
  open uniform conditions, so a select on one of them simplifies in its arms.

A witness pass that refuses the variant, fails (an internal error), or whose run reaches no
certain `nb_open`, and a witness KIR that cannot be made or is invalid, leave no witness KIR:
`nbar.witness_why` in the P0-6 KIR says why, and the P0-6 KIR stands (report.md "P0-6
witness runs"). Lean's `evalWitness` evaluates the witness KIR and `witnessReach` schedules
it (`kir.md` change 23); lkv.py's `merge_witness` keeps its P0-6 FAILs only, with a note of
what each rests on.

## Global synchronization (policy `gsync`, gsev.py)

With the policy key `gsync` set to `True` (the TTGIR case key `gsync: true`), synchronization
through global memory becomes KIR events (kir.md change 18) instead of Data at a root. A
variant with no sync construct translates as without it, and so does every variant when the
key is off.

- *Sync tensors.* Seeded from gsync.py's census of the entry (spin waits, fetch-adds whose old
  value is used) through the parameter table, then grown by translating again
  (`gsev.Restart`) when a sync site appears; the case may add `sync_tensors`. Every access of
  a sync tensor is a sync event, with one exception: a plain read of a whole word at a
  constant offset outside a spin wait that no handoff ring's get covers (mem.py
  `_sync_read`; FlashAttention's `mSchedCounter[1]`, the count its claims of
  `mSchedCounter[0]` are bounded by) is a metadata load of the word's launch-time contents,
  with its `gload`. The tensor is then also metadata, marked `metadata_written` (kir.md
  change 41: Lean leaves an input undecided where a sync event of any CTA names a word such a
  load read), and the translation is refused where a sync event of it may name that word
  (an index that is not another constant, translate.py `_check_sync_reads`). Any other load
  of a sync word (outside a spin) is refused. A tensor the variant reads as metadata and also
  writes stays a metadata tensor, marked `metadata_written` (kir.md change 41: Lean leaves an
  input undecided where a write or sync event meets an element a load read).
- *Tagged words.* A spin loop of one block whose strong 64-bit loads of sync words feed only
  comparisons of their high halves (`mov.b64 {v, t}, d; setp.ne t, T`; tl.inline_asm spins
  such as `ld.relaxed.gpu.global.b64` / `@p bra`) for equality with targets that no load reads,
  and whose exit condition is true exactly when every loaded word carries its target (checked
  on all 2^n truth assignments of those comparisons), is a take of each word (gsev.py
  `tag_spin`): one `gwait` per word, binding the value half to a variable when every thread
  that runs the spin takes the same word and tag (else one per thread, the value half Data).
  After the loop a register the header computes from a loaded word holds its value on the last
  trip (the tag the target, the value half the variable; anything else that reads the word is
  Data). A trap-on-timeout exit sets `timeout` (taken to be never taken); other spin shapes
  are refused. A store to a sync word is a `gsig`; one whose value is Data but whose inline asm
  block packs it from an integer tag (`mov.b64 d, {data, tag}`) is a `gsig` of `tag << 32`
  with `data_lo` (fp32 partials).
- *Claims* (case `claims: "representative"`): a fetch-add whose old value the census
  classifies as a claim (it indexes memory or bounds a loop: a work cursor) or as a
  last-arriver ticket (`old == N - 1`, `old % k == k - 1`: the CTA whose turn is last
  finishes a reduction; one claim per CTA, so under the representative turns the last
  claiming CTA in linear order is the last arriver) is a `gclaim`, its old value a fresh
  variable; the KIR's top level then says `representative: ["claims"]`. A claim under a
  thread-uniform condition of the mask without an elect symbol (a CuTe scheduler's CTA
  rank, an `@p atom` of some CTAs) is a `gclaim` in a KIR `if` on it, its value a variable
  bound to 0 before the `if` (only code under the same condition reads it): Lean's claimers
  are the CTAs that claim. Any other atomic on a sync word is refused, and so is a claim
  without the case key.
- *Exchanges*: an `atom.exch` of a sync word is a store of its operand (`gsig`), its old
  value Data (Triton's last arriver resets its ticket word with `tl.atomic_xchg(cnt, 0)`;
  the evaluation checks that the store follows the word's last claim, specs.md "P0-7").
- *Automatic claims* (both families, `translate.translate`): a variant refused because a
  data value reaches a root, translated without the policy key `gsync` (and not with `gsync`
  false), whose entry has a fetch-add the census classifies as a claim or a ticket, is
  translated again with `gsync` and `claims: "representative"`; it keeps that translation if
  it is not refused, else its first refusal with the second's reason. Every PASS of such a
  KIR is reported UNDECIDED (`PASS on one feasible schedule only`), every FAIL is
  witnessed by the representative schedule (specs.md "P0-7"). A CuTe variant's KIR gets its
  sync tensors as workspace tensors (no `intended_writes` entry; also a counter that only
  claims touch, as the TTGIR assembly declares every sync tensor), `representative`, and
  P0-7's `capacity` where the launch's dynamic shared memory fits one CTA per SM
  (`cute/to_kir.PtxVariant.assemble`, also for its P1 KIR); protocol regions in a CuTe
  kernel are refused (gap).
- *Relay channels* (case `relay_channels: [{symbol, start, slots, stride, name?}]`): a shared
  array region (`symbol` a regex of the shared symbol, from byte `start`) of `slots` slots of
  `stride` bytes, written once per slot and CTA (a claim ring): a st.shared to slot k is an
  `rput`, an ld.shared an `rget`. The slot is the constant one, or X for an offset
  `stride x (X mod slots)` (also C's `%` by a power of two, `X - ((X + bias) & -slots)`, and
  by another constant, `X - slots q` with q LLVM's quotient by a magic multiply: unsigned for
  any X, signed for an X >= 0, by its bounds where they show it, else under a KIR assume
  that the counter is not negative, `gsev._ring_rem_magic`).
- *Other events*: `named_bar` for bar.sync / bar.arrive / barrier.sync in the P0 KIR (P0-7's
  progress).
- *Roles*: a sync event issued by part of a role's warps splits the role (as the P1 pass
  does), except a store right after a named barrier of the whole role with nothing but lets
  emitted since: the barrier already orders the other warps' earlier accesses.

### Protocol regions

Case `protocols: [{"tensor": T, "start": s?}]` (policy `protocols`, frontend/ptx/proto.py): T's
word is a small atomic protocol of a fixed group of CTAs (a team join: registrations by fetch-
add, polls, a timeout that sets an abort bit by CAS). Before the CFG shape check (proto.py works
on `cfg.build(check_exits=False)`), the accesses of T (any global access whose address may come
from T's pointer parameter) must lie in one region of one role: the blocks from the first access
(the start of its inline asm block) to the last, plus the pure blocks entered only from them at
which a register the region computed is live (the decision where to go on); entered only at its
start; holding only integer computation, `shfl.sync.idx`, nanosleep, branches and the word's
accesses, each an atomic or a strong (.relaxed/.acquire/.release/.volatile) load or store of
scope gpu or sys, at one address register the region does not write. Exits: the region's edges
out (through trampoline blocks). The region is cut out: `lkv.outcome %r, k, 0, <live-ins>`
(a synthetic instruction, ops.py) reads the CTA's exit from the metadata table `__proto<k>`
(row: the CTA's linear index; column j > 0: live-out j) and branches to that exit; the rewritten
function passes the shape check. The translation records at it the live-in registers' values
and the conditions of the uniform branches around it (closed expressions: params, CTA index,
metadata loads), refuses it inside a loop, under a thread-varying condition, or in a role of
several warps, and issues the word's footprint (a `gatomic` by lane 0: P0-1). T is then no
sync tensor.

Per input, the family's assembly evaluates the record per CTA (proto.py `agents`: the CTAs that
reach the region, grouped by their word) and explores each group (`explore`): every CTA runs the
region as an automaton of one warp (32 lanes; exact integer semantics; branches must be uniform
over the warp; an atomic is executed by one lane, a store by lanes storing one value, a load by
lanes of one address read one value, trusted: one transaction), and every interleaving of the
group's accesses of the word is explored from its start value (`start`, default 0: the value the
launch begins with, which the case asserts). Sound and complete for the word: the accesses are
morally strong with each other (same GPU, scope gpu or wider), so the PTX memory model's
SC-per-location axiom makes them an interleaving consistent with program order, each read
returning the latest write (aligned 32/64-bit accesses are single-copy atomic); timing is not
modeled (a nanosleep or a poll count is just computation): any CTA may be delayed by any amount,
so every timeout outcome is among the interleavings; nothing else reads or writes the word
(checked: one region, KIR v1 tensors do not alias). States are the word and each agent's
position and live registers, up to the permutation of agents with the same start (symmetry); an
outcome is a terminal state: per agent its exit and live-out values, expanded over the
permutations. Refused (the input is not built): more than `MAX_STATES` (3e6) states, an agent
that runs 1e5 instructions without an access, a cycle through distinct states (fair termination
is not decided), a state in which every agent only repeats an access that changes nothing (the
protocol hangs by itself). The inputs are the product over groups and protocols of the reachable
outcome vectors, named `<input>@proto:<tensor>:<vector>`, the vector each group's exits (digits
in linear CTA order, groups by first CTA, separated by `-`): the report shows which outcome
fails.

## Refusals

A construct the frontend cannot translate exactly stops its variant with a message naming
the instruction, its source line, its PTX line and the reason:

```
[to_kir] 946e2014bc4d: FAILED (gap): bra at fbcode/k.py:118 (PTX line 9861): data value from setp of data at fbcode/k.py:117 reaches a branch condition (slice soundness)
```

TLX writes these lines to `logs/to_kir.log` and records them in to_kir's `report.json`
(`frontend_ttgir.md`, "Running"); CuTe records them in `kir/report.json`
(`"error"` prefixed `PTX at <file>.ptx: `, and `"kind"`). Both reach report.md and
report.json `frontend_failures`. `gap` is a construct refused by design: every spec of the
variant's inputs is UNDECIDED, not an error. `error` is something the case, the dump or
LKV must fix (an unknown instruction, a case annotation error, invalid KIR, a PTX the
parser cannot read, an internal error): ERROR. Common reasons:

| Message | Meaning |
|---|---|
| `data value from ... reaches ... (slice soundness)` | a dropped value (float, shared or tensor memory contents, a data load) decides an event, a branch, an address or a predicate; the origin names the instruction and line that produced it |
| `... (translated again with shared-memory exchanges: ...)`, `a shared write of byte B of R may race a read ...`, `... shared write may touch byte B of R, which role ... reads through an exchange`, `barrier B (count C) that orders its threads is also used ...` | the exchanges did not carry the value ("Exchanges"): no barrier of the role between the store and the load, two values stored, a race, another role's or an asynchronous write over the bytes, or a barrier whose id is used elsewhere with an arrive, another kind or count, or by another role |
| `... (translated again with the relays of N element(s): ...)`, `... may race a relay of it to another part of the role ...`, `... which role ... reads through a relay`, `a barrier that orders the threads of a part of the role is also used without ordering them ...` | the relays between the parts of a split role did not carry the value ("Exchanges", relays): a write of the putter's part after the put, another role's or part's write over the element, or a barrier of the role used under a condition, with an arrive or a reduction |
| `irreducible control flow beyond the node splitting budget`, `the loop at ... exit edges`, `N ret/exit`, `guarded ret`, `trap at line N is not reached by one conditional branch` | a control-flow shape outside the supported ones |
| `a loop exits or continues under a thread-varying condition (divergent loop) and its body has [...] events, which need every thread of the role`, `a spin on shared memory whose exit test differs between the threads that run it (divergent loop)` | a divergent loop ("Control flow") whose body synchronizes, or a spin on shared memory ("Control flow") whose threads do not share one exit test; also `a loop under a thread-varying condition (divergent loop)` for a loop under elect.sync's lane |
| `warp-specialize dispatch (<item>): ...` | a TLX dispatch that does not match the protocol (a Triton change of its lowering) |
| `a generic write of shared memory in a warp-specialized kernel`, `atom.shared... in a warp-specialized kernel` | a TLX kernel with a switch-loop dispatch (state bytes) that writes shared memory through `cvta.shared` or a shared atomic (a direct dispatch refuses neither) |
| `mbarrier.inval of a slot that is not a constant offset, or under a condition ...` | an inval at a dynamic slot, or under a runtime condition (any other is an `inval` event, kir.md change 26) |
| `no op table row for ...` (error) | an instruction without a row: `ir_ops_ptx.md` and `ops.py` need one |
| `... that several lanes of a warp may execute, compiled by ptxas X for sm_N: its issuing is measured for ...` | a multi-lane TMA or bulk copy from a compiler or target whose issuing was not measured |
| `a global access whose address has no tensor provenance` | an address from a loaded pointer or an integer (through an unnamed pointer parameter, whose value is Data: the slice soundness message; through a parameter's own address: `a global access through the address of the parameter ... (only ld.param reads it)`; through a descriptor's or the scratch's: `a global access through ... (only TMA instructions)`) |
| `... (sub-element access)`, `byte offset ... not provably a multiple ...`, `... may straddle two elements` | an access that is not whole elements of its tensor (an atomic, or a load or store across two elements) |
| `mbarrier address is not a shared-memory symbol plus an offset`, an unresolved array or index | a barrier the arrays cannot place |
| `TMA load completing on an mbarrier of another CTA (a mapa result) ...`, `... in a cluster of N CTAs without .multicast::cluster::all, issued by other than one fixed CTA ...`, `a CLC query in a CTA of the cluster that a try_cancel without .multicast::cluster::all does not answer ...` | a cluster idiom outside the supported ones (a load completing on neither the issuing CTA's nor its pair leader's barrier; a CLC response that only the asking CTA receives, asked by several CTAs of a cluster or queried by another) |
| `... with only part of warp(s) [...] active (undefined in PTX)`, `... under a condition that differs between the lanes of a warp` | a full-mask collective under a partial warp; a `.aligned` instruction under a mask that differs between the lanes of a warp (the TMEM allocation's ops: unless all their executions, on the paths regions.py emits a block on, are disjoint and together uniform per warp, which a frontend note records instead: kir.md change 27) |
| `brx.idx at line N over K targets: its index is not provably in [0, K) ...`, `brx.idx at line N: the names of its compare chain ... are taken` | a switch whose index the interpreter cannot bound, or whose compare chain's names the kernel already uses ("Control flow") |
| `a shared write that may overwrite a warp-specialize capture another role read ...`, `the warp-specialize capture at byte ... lies in an mbarrier array ...` | a shared write that may touch a known capture after a worker read one; a capture a worker read inside an mbarrier array ("Threads and roles") |
| `... that several lanes of a warp may execute: its issuing is not measured ...` | a multicast or cta_group::2 TMA load or a shared::cluster bulk copy or reduce that more than one lane of a warp may issue |
| `CLC with a preferred cluster geometry ...`, `... required cluster (cuFuncSetAttribute REQUIRED_CLUSTER) is ...`, `cuda.launch_ex: a preferred cluster ...`, `launches differ in their (preferred) cluster dims ...`, `preferred cluster dims ... without a regular cluster ...`, `... are no multiple of the regular ...`, `... do not divide the grid of input(s) ...` | a cluster geometry LKV does not check ("Launch records", "Clusters, tcgen05, CLC") |
| ``case `work`: ...``, metadata and stale-data messages | the case or the host run (`frontend_ttgir.md`, `frontend_cute.md`) |

To try a new case, run one input (`lkv.py run --inputs`), read the refusal, and open the
source line it names; the PTX it quotes is in the run's `frontend/` directory.

## Cost

Lean dominates a run (`specs.md`, "Limits"). The KIR size it scales with comes from the
events per access site (CuTe: a thread loop per site; TLX: one event over the threads),
lane tables of warp-cooperative code (32 values per step in every role that runs it),
roles split per warp range, `while` loops (only constant-bound counted loops are
`for`s), and exact expansions whose thread-dependent operands cannot be bound by a `let`
(a 64-bit `mul.hi` that is no division by a constant: a tree of 16-bit limbs). The translator keeps it down: only the slice is emitted, subexpressions are
shared through `let`s, thread offsets fold into closed forms over the thread index (TLX),
adjacent accesses of one source line merge into one multi-lane event, and the CuTe
assembly rerolls LLVM's unrolled blocks into `for` loops (the same trace).

Each variant gives Lean more than one KIR, each checked on its own: the P0 KIR, the P0-6
barrier pass's (both families, whatever the translation), the P1 pass's (P1-1, P1-2 and
P1-3, both families) and, for a TLX launch with a preferred cluster, each of them again in
the all-preferred geometry.

## Limitations

* Known gaps: the translation refuses some kernels and constructs that the legacy
  translations handle ("Refusals"); `--frontend legacy` runs the TTGIR translation of a
  TLX/Triton kernel and the CuTe DSL MLIR one of a CuTe kernel.
* A verdict covers the case inputs, the compiled variants they select and `max_iters`.
* Below PTX nothing is checked (ptxas, SASS), except the TMA issuing rules measured on
  hardware (`ir_ops_ptx.md`).
* Shared memory, TMEM, MMA math, named barriers and fences are outside the P0 slice:
  named barriers are P0-6's (its own pass, both families) and `named_bar` events of the
  P1 pass (with policy `gsync`, of the P0 KIR too, for P0-7); TMEM accesses and
  `tcgen05.wait` are P1-1 events, shared-memory writes and bulk stores P1-2 events, and
  shared-memory reads, async-proxy landings and proxy fences P1-3 events (the P1 pass,
  both families); the other fences and TMEM lifetime are not checked.
* Preferred cluster geometries (TLX/Triton) are checked all-preferred and all-regular (P0-6
  and the P1 KIR too); P0-3 of a launch that mixes them is covered only where both geometries
  write the same elements per preferred-size group of CTAs, which is not checked, and
  P1-2's tensormap check across clusters only between clusters of one geometry ("Clusters,
  tcgen05, CLC"). A CuTe launch with a preferred cluster is refused (gap), as is a TLX
  launch whose function's required cluster (cuFuncSetAttribute) differs from its cluster
  dims, their P0-6 and P1 KIRs too. The all-preferred KIRs of TLX launches that break a rule
  CUDA states for the preferred dims (no regular cluster, a preferred x or y that is no
  multiple of the regular one or another z, dims that do not divide the grid) are
  refused (gap): what the device runs then is not modeled.
* Refused by design: TMEM addresses relative to the allocation other than its
  address read from `tcgen05.alloc`'s slot in the alloc's basic block after a role-wide
  barrier or after a named barrier that publishes it (P1-1, "P1-1 pass"), multicast bulk copies, multicast or cta_group::2 TMA loads
  and shared::cluster bulk copies and reduces that several lanes of a warp may execute
  (issuing not measured, `ir_ops_ptx.md`), im2col TMA, packed sub-byte TLX descriptors,
  descriptors edited in global memory, `mbarrier.inval` at a dynamic slot or under a
  runtime condition (in the P1 pass, any), carry-flag instructions under a predicate, generic writes
  of shared memory and shared atomics in TLX kernels with a switch-loop dispatch, CLC
  with a preferred cluster geometry (the all-preferred KIRs), the control-flow shapes
  above, and anything whose value would have to come from Data.
* A value one role stores to shared memory and another role reads after an mbarrier
  wait (a mailbox) is Data unless it is a handoff channel ("Handoffs": TLX/Triton, a
  32-bit value one role stores alike in every thread and warp, read by another role
  after a wait of its own), so a branch, loop exit or address on any other such value is
  refused (in a CuTe kernel, on every one); so is one on a value a role reads back from
  its own store. A channel's value is taken only where the run shows the handoff (kir.md
  change 17); elsewhere the input is a limit of the model (every spec undecided). For a
  ring (change 22) that shows only a putter's next put of the element a get read: a ring
  that wraps (a put into an element that an earlier get read) is shown only where a wait
  of the putter pairs with an arrive of the getter after the get, not where they are
  ordered through a third role or a chain of slots; a ring's words whose offsets have no
  static bounds (even with the basic induction variables) make no ring.
* A spin on shared memory ("Control flow") is assumed to end: P0-2 and P0-7 are not
  decided on a variant with one (lkv.py), and its wait orders nothing in the model.
* Memory ordering is not modeled: `.volatile`, `.relaxed`/`.acquire` and scopes change
  no event. A weak integer global load reads the input's recorded contents; a strong one
  (`.volatile`, `.relaxed`, `.acquire`) or a `.cv` one is Data, as another thread may
  write it.
* The elected lane of `elect.sync` is unspecified: operands under it must not depend on
  it, and a value that does is refused where it matters.
