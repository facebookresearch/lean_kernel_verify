# KIR: the kernel IR shared by the frontends and the Lean library

KIR is the only interface between Layer 1 (frontends) and Layer 2 (Lean).
Frontends emit it as JSON; `frontend/kir.py` checks it against this contract
(also inside the frontends, before a KIR file is written) and
`frontend/emit_lean.py` turns it into the values of `lean/KV/IR.lean` (data files
`lean/KV/Load.lean` decodes, or with `--text` Lean constructor terms) one
to one (same names, same field order: table fields, then `w`, then `addr`, then
`loc`; except a TExpr's `shape` before its `w`, `tmem`'s `cta_mask` before
`site`, `nb_rep`'s `begin` as `isBegin`, `smem_write`'s `bar`, `idx` and `leader`
as one `slot` triple, `bulk_store`'s `tmap` object as a pair, `gsig`'s `data_lo` as
`data`, `gwait`'s `target` as `tag` and its `var` and `w` as one optional pair, a
tensor's `sync` object as its width, `case.elision_flags` as a field of every input,
an input's `capacity` as a pair and `sync_groups` as `syncGroups`, the top-level
`tmem.base` as `zeroBase`, a top-level `tmem` or `p1` (a P1 KIR) as the flag `p1` (change 33),
a value statement (change 52) as `Stmt.val` of its `VInstr` and its `loc`, a `vload`'s,
`vstore`'s or `vred`'s `tensor` or `sym` as `name` (its `space` says which), a VExpr's `fmt` as
its last field (as a node's `w`) and a format as a `VFmt` (`b32` as `.b 32`), a `cvt`'s `sat` as
`sa` (absent: `.none`), the `op`s `min_nan`, `max_nan`, `ex2_approx`, `lg2_approx`,
`rcp_approx`, `rsqrt_approx`, `sqrt_approx`, `tanh_approx`, `sin_approx`, `cos_approx`,
`div_approx` and `div_full` as `minNaN`, `maxNaN`, `ex2`, `lg2`, `rcpApprox`, `rsqrt`,
`sqrtApprox`, `tanh`, `sin`, `cos`, `divApprox` and `divFull`, the `iop` `mulhi_u` as `mulhiU`,
and the fields no spec reads, which IR.lean omits:
`nb_open`'s `kind`, `id`, `count` and `sync`, `nb_rep`'s `why` (for audit),
`bulk_wait`'s `read`, `gwait`'s `timeout` and `smem_write`'s `mask`, always null).
A change that adds a field writes it in both forms, `emit_data.py` and the `--text` terms, and
reads it in `Load.lean`: Load.lean builds each IR structure with an anonymous constructor, so it
does not compile without the field, and `tests/lean/load_roundtrip.py` fails on a fixture key
the Lean terms read that the data files leave out.

## Changes

Changes since the first KIR v1 contract (`kir_version` stays 1). Frontends must
follow items 1 to 3, 6 and 8.

1. **`addr` on `shl` and `trunc`.** `addr` now also has an effect on `bin` `shl`
   and on `trunc`, scalar and tensor (IR.lean's `trunc` constructors gained the
   field): an `addr` shl that wraps, or an `addr` trunc that loses bits, is an
   overflow (P0-1 FAIL). Set `addr` on every shl and trunc whose value reaches
   an address, a TMA coordinate or a metadata index, as on add/sub/mul. Old KIR
   stays valid, but such wraps then go unnoticed.
2. **Every output tensor needs an `intended_writes` entry (incompatible).** An
   input that does not name a `role: "output"` tensor fails P0-3. The new value
   `"unchecked"` opts a tensor out explicitly (P0-3 then reports a note). The
   KIR stays valid; only the verdict changes.
3. **`expect_tx` in the arriving role.** Transaction bytes are matched to phases
   through the arrivals of the role that issues them: an `expect_tx` must be
   issued by the role that arrives for its phase (`mbarrier.arrive.expect_tx` is
   `expect_tx` then `arrive` in one role), and a `tma_load` by a role that
   issued an `expect_tx` on the slot before it. Both frontends already emit
   this; other shapes fail P0-4.
4. **Optional `target` and `compiler`.** Informational top-level fields (below);
   both frontends write both.
5. **Lean only, no JSON change.** `commit_arrive` arrives asynchronously, when
   the MMAs complete; `threads_per_issue` is the number of threads that run each
   event (warps x 32 when every thread of the role runs it); a global tensor's
   allocation is its elements (coordinates inside the extents) when its strides
   do not overlap, so row padding is outside it. Amended: P1-2 reads
   `threads_per_issue` as those threads, not only as a factor of the arrivals: warps x
   32, with no `per_warp` arrive, says that every thread of the role issues each of its
   arrives ("Roles and statements"). The PTX translation's P1 KIRs give warps x 32 only
   then (CuTe: the gcd of the threads that issue a role's arrives, no longer of its
   arrivals; TLX/Triton: 1).
6. **Written tensors are not inputs (incompatible).** `frontend/kir.py` rejects
   a `gstore`, `gatomic`, `tma_store` or `tma_reduce` on a tensor with
   `role: "input"`: declare it `output` (P0-3 then needs an `intended_writes`
   entry) or `workspace`. Before, P0-3 skipped such a tensor silently.
7. **Lean only, no JSON change.** A metadata `load` whose index lies outside the
   tensor's extents is a P0-1 violation, not an evaluation error: its role stops
   there and the other specs are undecided on that input (references/specs.md). A
   `bar_init` does not count as an event of its role on the slot for P0-2's
   static-waiter rule.
8. **`case.elision_flags` replaces the `region` event (incompatible).** The
   frontends compile each host-selected flag set separately, so no IR has a
   branch on such a flag and no frontend emitted `region`; it is removed
   (`frontend/kir.py` rejects it). P0-5 is now per input: `case.elision_flags`
   lists the flags that select a mask-elided fast path, and an input that sets
   one has its P0-1 and P0-3 checks reported under P0-5 (references/specs.md).
   The frontends fill it from the case file's annotations (`frontend_ttgir.md`,
   `frontend_cute.md`).
9. **Lean only, no JSON change.** A scalar `select` evaluates only the operand
   it chooses (a masked scalar load reads nothing where its mask is false;
   ir_ops.md). P0-2's hang rules count a stale wait at its phase lower bound (it
   may return at once), the lockstep contents only turn stale repeated parities
   into presumed skips, and P0-4's transaction clauses are judged under every
   fitting share assignment (references/specs.md).
10. **P1 KIR (P1-1 TMEM reuse ordered).** A P1 KIR (file suffix `.p1.json`,
    written next to the P0 KIR by a frontend's second translation pass: either
    frontend's in the PTX translation, the CuTe one's in the legacy translations;
    with a top-level `p1` it decides the specs `p1` names, change 15) is a full KIR
    plus a top-level `tmem` and the `tmem`,
    `tmem_wait` and `named_bar` events below. A P0 KIR contains none of them, so
    P0 KIRs and verdicts do not change. `emit_lean.py` emits
    `tmem := some {...}` and per input `#lkv_check_p1 kernel <input> tmemReuse`
    (the `KV.runP1` report and the theorem `KV.Holds .tmemReuse` or its negation;
    with `--legacy-theorems` `#eval KV.runP1` and a `native_decide` theorem) for a
    P1 KIR, and the P0 output for a P0 KIR byte for byte. In a P1 KIR every
    `wait`, `arrive` and `commit_arrive` of a role of several warps is issued by
    all its warps (P1-1 takes such an event as every warp's and credits arrivals
    per warp; the P1 pass splits a role whose warps issue one only in part);
    `frontend/kir.py` checks that an `arrive` of such a role gives at least
    `warps` arrivals.
11. **Thread-block clusters.** An optional top-level `cluster` (default
    `[1, 1, 1]`) and optional fields naming another CTA of the cluster on the
    barrier events: `cta` (the CTA's rank in the cluster) on `arrive`,
    `expect_tx` and `wait`, `cta_mask` (a set of ranks) on `commit_arrive`,
    `tma_load` and `tmem`, and `leader` on `tma_load` (cta_group::2), plus the
    `complete_tx` event (transaction bytes of a copy into another CTA's shared
    memory). Without them nothing changes: IR.lean's constructors gained the
    fields and `emit_lean.py` emits `none` / `false` for them. P0-2 and P0-4
    decide one ledger per cluster (references/specs.md, shared notions and P0-4).
12. **`ir: "ptx"`.** `ir` gains the value `"ptx"`, for KIR translated from the
    kernel's PTX instead of TTGIR or CuTe DSL MLIR (the PTX translation:
    frontend_ptx.md); IR.lean's `Ir`
    gained the constructor `ptx`. Layer 2 does not read `ir`, so nothing else
    changes.
13. **Lean only, no JSON change.** A barrier array that some `bar_init` names
    needs exactly one executed `bar_init` on each slot that its CTA uses: a slot
    used without one, or initialized twice, is a malformed barrier (P0-2 FAIL),
    so an init under a runtime guard or a loop over fewer slots than `num` is
    checked per CTA. An array no `bar_init` names (hand-written fixtures, a
    frontend-made slot such as the cluster barrier) is taken as initialized once
    before the roles start.
14. **P0-6 KIR (named barriers convergent; both families).** A P0-6 KIR (file suffix
    `.nb.json`, written next to the P0 KIR for every variant, whatever the
    translation, by the PTX frontend's barrier pass `frontend/ptx/nbar.py`; for a
    TTGIR variant whose launches prefer other cluster dims also for that all-preferred
    geometry, `<spec>@cluster<dims>.nb.json`, change 11) has a
    top-level `nbar` (the pass's classification of every barrier site, for audit;
    Layer 2 ignores it), no barriers, as tensors only metadata tensors (1-D flat
    buffers the conditions read with `load`; their contents per input), and only the
    `named_bar`, `nb_open` and `nb_rep` events below (`named_bar` without `tmem`). A
    KIR without `nbar` has no `nb_open` or `nb_rep`, so P0 and P1 KIRs and verdicts
    do not change. `emit_lean.py` emits per input `#lkv_check_nb kernel <input>
    namedBarriers` (the `KV.runNb` report and the theorem `KV.Holds .namedBarriers`
    or its negation; with `--legacy-theorems` `#eval KV.runNb` and a `native_decide`
    theorem); `frontend/kir.py` rejects a P0-6 KIR with a
    barrier, a tensor that is not a 1-D metadata tensor or any other event (memory
    events such as `gload`, `gstore`, `gatomic` and TMA included), and checks that
    `nb_rep` events nest in each statement list. Every event of a P0-6 KIR is
    executed by every warp of its role (the pass splits roles so). Amended: a P0-6
    KIR's `named_bar` may say `all` (true only with `sync`): the instruction names no
    thread count, a barrier for all threads of the CTA (`count` is their number), which
    threads that exit release (PTX ISA `exit`); IR.lean's `named_bar` gained the flag
    (false in every other KIR).
15. **P1-2 (async store sources reuse ordered).** A P1 KIR may name the P1 specs
    it is decided for in a top-level `p1` (the PTX translation writes `["P1-1",
    "P1-2"]` or `["P1-2"]` for a KIR that decides P1-2; absent: `["P1-1"]`,
    change 10, so a P1 KIR deciding P1-1 alone does not change): `tmem` is present
    iff `p1` names P1-1, the `tmem` and
    `tmem_wait` events need P1-1 and `named_bar` either. P1-2 adds the events
    `bulk_store`, `bulk_commit`, `bulk_wait`, `smem_write` and `tmap_write`
    (below) and an optional top-level `cta_threads`, the CTA's thread count (idle
    warps without a role included; a named barrier of that count has every
    thread of the CTA). Change 10's rule holds for a P1 KIR deciding P1-2 too (every
    `wait`, `arrive` and `commit_arrive` of a role of several warps is issued by all its
    warps; the PTX translation splits roles so, a split TTGIR partition's parts
    named `<partition>_w<first>_<last>`). `emit_lean.py` emits
    `cta_threads := some n` and the theorems of the named specs
    (`KV.Holds .storeReuse` for P1-2), the specs it passes to `#lkv_check_p1`
    (`frontend/kir.py` `labels`); a P0 KIR and a P1 KIR without `p1` emit as
    before. Amended: a landing `smem_write` may name the mbarrier slot of its pair
    leader with `leader` (a cta_group::2 load; IR.lean's `slot` gained the flag);
    without it nothing changes. Amended: `smem_write`'s `mask` must be null (no
    frontend writes one, and Layer 2 reads none: IR.lean's `smem_write` has no mask).
16. **`assume` (a model assumption).** A new statement `assume` {`cond`, `msg`}: a
    condition the frontend relies on but could not prove statically (e.g. that a
    write misses the bytes of a warp-specialize capture or of a handoff channel,
    frontend_ptx.md). Where it is false on an input, that is not a certain violation
    of the kernel: the role stops there as at an out-of-bounds metadata load (change
    7), its later events unknown, so every spec, P0-1 included, is undecided on that
    input and only the findings that are certain anyway are listed: none of the
    stopped trace's cluster (CTA without clusters), whose other roles may have used a
    value the broken assumption made wrong (P0-1, P0-3 and P0-5 on the other clusters'
    events, P0-2/P0-4 and P1-1/P1-2 on complete clusters); the `not decided` lines and
    the summary name the assumption (`a model assumption that does not hold (msg)`).
    It records no event and changes nothing where it holds; IR.lean's `Stmt` gained
    the constructor `assume`. A device `assert` (a certain error where false: every
    spec FAILs) is unchanged.
17. **Handoffs through shared memory.** Two events pass a 32-bit value one role
    stores in shared memory (or in words of global memory only its CTA uses: the PTX
    translation's rings of a sync tensor, frontend_ptx.md "Handoffs"; the events and
    their meaning are the same) to another role that reads it after an mbarrier wait
    (frontend_ptx.md, "Handoffs"): `handoff_put` {`chan`, `value`}, the putter's new
    value of channel `chan`, and `handoff_get` {`chan`, `var`}, which binds `var`
    (w=32, like a `let`) to the value the channel had at the putter's k-th `arrive`
    on slot s, s the slot of the getter's last `wait` (change 32: its most recent wait
    whose slot holds a record) and that wait its k-th on s
    (counting from 0). Lean runs the putters of a CTA before its other roles; the
    roles that put a channel are one role or parts of one, and a role that puts a
    channel reads none (another part of its role may; change 28 lifts this). An
    optional role field `group` names the role a part belongs to (the P1 pass
    splits a role by warps). The value is only taken where the run shows it was
    handed off, else the input is a limit of the model (an evaluation error, every
    spec undecided): every arrival on s is a plain `arrive` of one role group, each
    of its roles arriving with one count per event and those counts summing to the
    slot's, the getter's waits on s alternate parities 0, 1, 0, ..., and each
    putter's next put of the channel after its k-th arrive follows a wait of it that
    pairs, the same way, with an arrive of the getter after the get (the roles of a
    group taken in lockstep, as the P0 ledger takes the threads of a role). A get
    with no value recorded, or putters that recorded different values, are limits
    too. IR.lean's `Event` gained `handoff_put` and `handoff_get`, `Role` the field
    `group`.
18. **Global synchronization.** A `global` tensor with `"sync": {"width": 32 | 64}` is a
    *sync tensor* (`elem_bytes` = width / 8, role `workspace`, not metadata): its elements
    are sync words, which only the sync events name. `gsig` stores a value to a word; on a
    64-bit word the value's high half is a *tag* (`data_lo`: its low half is data). `gwait`
    is a *take*: a spin until a 64-bit word carries the tag `target`, binding its low half
    to `var`. `gclaim` is a claim of a work item from a cursor word (a fetch-add whose old
    value the role uses). `rput` / `rget` write and read field `field` of slot `ord` of a
    shared-memory relay channel `chan` (one write per slot and CTA; Lean runs a CTA's roles
    in an order where every putter of a relay or handoff channel precedes the roles that get
    it, so a relay passed on through a role, a CLC producer's tile ids that consumers read
    and hand to a store role, is seen: `roleOrder`). A KIR with sync
    tensors may carry `named_bar` events without a top-level `tmem`; inputs may give
    `capacity` and `sync_groups`, the top level `representative`. Decided by P0-7
    (specs.md); IR.lean's `Event` gained the five events, `Tensor` the field `sync`,
    `Input` the fields `capacity` and `syncGroups`.
19. **Store sources without static bounds (P1-2).** A `bulk_store` may carry `misses`, a
    non-empty list of byte runs {`lo`, `hi`, `what`} of its `sym`, integers with
    `lo < hi` and a string naming the writes: bytes written outside the P1-2 events that
    the store's source must not meet (the PTX translation lists them on a store whose
    source has no static bounds, frontend_ptx.md "P1-2 pass"). Only P1-2 reads it, on
    each input: where the bytes the store reads, `[src, src + bytes)` with `src` read
    signed, meet a run, P1-2 is undecided (U5, specs.md "P1-2": the order of those writes
    with the store's read is not modeled); the role's trace goes on, so nothing else
    changes. `frontend/kir.py` rejects a `misses` that is no non-empty list, a run with a
    missing or unknown field, bounds that are no integers or with `lo >= hi`, and a
    `what` that is no string. IR.lean's `bulk_store` gained the field (a list of
    `ByteRun`), which `emit_lean.py` emits empty for a store without it: old KIR stays
    valid and is decided as before.
20. **Warp syncs (P1-2).** A new event `warp_sync` (no fields): a full-warp `.sync`
    instruction, `bar.warp.sync` or `elect.sync` with the full member mask, that every
    lane of every warp of its role executes (PTX ISA, the `.sync` qualifier: no lane of
    a warp leaves it before every lane of that warp executed it). `frontend/kir.py`
    allows it only in a P1 KIR whose `p1` names P1-2, as change 15's events, and rejects
    any field on it; IR.lean's `Event` gained `warp_sync`. Only P1-2 reads it (specs.md
    "P1-2", happens-before): a warp sync between a store's completing wait and a later
    write of the store's warp orders the store first, one between a write of its warp
    and a later store the write first (a landing only by its issue), and in a role of
    one warp its warp syncs are an exact named barrier of that role alone, so a thread
    past one shows that every lane passed what precedes it. The PTX translation's P1-2
    pass writes it (frontend_ptx.md "P1-2 pass"); a KIR without it is decided as before
    (a missing `warp_sync` leaves an order out, never adds one).
21. **Descriptor origin (informational).** A `desc` tensor may carry `origin`
    {`param`, `encode`} (two strings): the descriptor is a CUtensorMap the host encoded
    itself and passed in global memory through pointer parameter `param`, encoded at
    host source line `encode` (frontend_ttgir.md patches 15 and 16, frontend_ptx.md "TMA
    descriptors"). `frontend/kir.py` rejects an `origin` that is no object of exactly
    these two string fields; Layer 2 ignores it (`emit_lean.py` emits nothing for it):
    the descriptor is checked as any other.
22. **Handoff rings.** `handoff_put` and `handoff_get` may carry `index` (w=32 Expr): the
    element of the channel they put or get, a channel's elements being words of a ring
    each with a value of its own (frontend_ptx.md "Handoffs"); absent, it is element 0.
    Lean keys the putter's current values and the records of its arrives by (channel,
    element): a get reads the element its index names as recorded at the arrive its last
    wait pairs with, and change 17's order between a putter's next put and the get
    concerns puts of that element only. Puts and gets of one channel name its elements
    alike (the PTX translation: the word's offset from the ring's start / 4, a get after a
    KIR `assume` that its index is an element). `frontend/kir.py` checks `index` as a
    w=32 Expr; IR.lean's `handoff_put` and `handoff_get` gained the optional field,
    which `emit_lean.py` emits as `none` when absent: old KIR stays valid and is decided
    as before.
23. **P0-6 witness KIR.** A P0-6 KIR whose `nbar` says `"witness": true` (file suffix
    `.nbw.json`, written by the barrier pass next to its variant's `.nb.json` where an
    `nb_open` is certain but for a repeated region around it; frontend_ptx.md "The witness
    pass") is one execution of that P0-6 KIR's model (specs.md "P0-6", witness run).
    Besides change 14's tensors and events it may declare sync tensors (change 18), its
    inputs a `capacity` (change 18), and it may carry `gsig`, `gclaim` (with the top-level
    `representative` `["claims"]`), a warp-specialize kernel's fork barriers as `named_bar`
    events with `all` (a barrier of the whole CTA, which the P0-6 KIR leaves out), and three
    events only it has: `gtake` {`tensor`, `index`, `accept`, `var`, `w`}, the value a spin
    on the word accepts: `var` (the word's width) is bound to the one value, of the word's
    start value 0 and the values stored to it, for which the w=1 condition `accept`, read
    with `var` bound to that value, holds; `gdirty` {`tensor`, `index`}, a write of the
    word whose value the run does not fix; `unknown` {`var`, `w` (1, 32 or 64), `why`}, a
    value the run does not fix. Lean (`Eval.lean` `evalWitness`) runs passes as for P0-7
    until the stores and claimers repeat: a claim whose turn a pass does not know yet stops
    its role (the next pass knows it); a word whose claims are no outcome of the fetch-adds
    in the representative schedule (`claimsFeasible`, `claimTurnsFeasible`), that a
    `gdirty` reaches or that a role also stores to gives its claims no value; a take of a
    word a `gdirty` reaches, of a claimed word, or that several values pass, stops its
    role, and one that no value passes blocks it; a
    role that reads a variable bound to no value (an `unknown`, a claim without value)
    stops there, but a `let` of such a value binds none without stopping, and a scalar
    `select` reads only the operand it selects (change 9). P0-6 (`NamedBarriers.lean`
    `witnessReach`) then schedules the roles' traces (a take after a store of the value it
    read, claims in the order of the values they read, a barrier's operations instance by
    instance, an `nb_open` holding its role; the input's `capacity` for the cross-cluster
    steps that need every CTA resident) and counts only the certain `nb_open`s that
    schedule reaches; every other finding of a witness KIR is not decided. lkv.py counts
    only the witness KIR's P0-6 FAILs: each replaces the UNDECIDED P0-6 verdict of that
    input of its P0-6 KIR, noted with what it rests on (a PASS there: ERROR, the two
    disagree); its other verdicts are dropped (checked without its P0-6 KIR, its PASSes
    are UNDECIDED).
    `frontend/kir.py` rejects the three events outside a witness KIR, a `gtake` whose `w`
    is not its word's width or whose `accept` is no w=1 condition, and an `unknown` of
    another width. IR.lean's `Event` gained the three events, `Kernel` the flag `witness`.
24. **Async-proxy accesses and proxy fences (P1-3).** `p1` may name `"P1-3"` (specs.md
    "P1-3"); a KIR naming P1-2 or P1-3 may carry change 15's and change 20's events and
    `cta_threads`. Two new events, only in a P1 KIR whose `p1` names P1-3: `smem_read`, a
    generic-proxy read of shared memory (`sym`, `offsets` a TExpr of byte offsets, `bytes`
    a positive int read at each offset, optional `mask` null or a w=1 TExpr of the offsets'
    shape (the offsets read where it holds), optional `warp` and `lane` as `smem_write`'s
    (`warp` absent: the reads of some threads of the role, one offset per thread, so only an
    order of every thread of the role orders it), optional `cta`); and `proxy_fence`, a
    bi-directional `fence.proxy.async` (optional `warp` and `lane`, absent: every thread of
    the role; optional bool `cluster`: with no state space or `.shared::cluster`, ordering
    the shared memory of every CTA of the cluster, else `.shared::cta`, its own CTA's). Two
    new fields: an `smem_write` with `async` may carry `proxy` `"async"`, an async-proxy
    landing (a TMA or bulk copy, a CLC response; absent: a generic-proxy write, `cp.async`'s
    landing among them), which with `proxy` and without `leader` may name `bar` and `idx`
    together with `cta`, the mbarrier slot of that CTA it completes its bytes on (each
    destination of a multicast load; the destination of a shared::cluster bulk copy, whose
    `complete_tx` there is its load), and with `proxy` may carry `misses`, as a
    `bulk_store`'s (change 19: shared bytes accessed outside the P1-3 events that a landing
    without static bounds must not meet; P1-3 is undecided, U5, on an input where it does);
    and an `arrive` may carry `every` (bool): when its
    arrivals happen, every thread of the role passed the role's events before it (every
    thread issues it, one lane of each warp right after a `warp_sync`, or threads that
    include every thread that ran an event since the role's last rendezvous). `frontend/kir.py`
    rejects these events and fields in a KIR whose `p1` does not name P1-3, a `mask` of
    another shape or width, a `lane` without `warp`, a `proxy` other than `"async"` or
    without `async`, a slot with `cta` without `proxy` or with `leader`, and `misses` on an
    `smem_write` without `proxy` (or malformed, as a `bulk_store`'s). Only P1-3 reads them:
    P1-1 and P1-2 skip both events and ignore `every` (P1-2 reads it since change 39), `proxy`, a landing's `misses` and a
    slot with `cta` (P1-2 still checks a landing with `proxy` as before); P1-3 also reads a
    `bulk_store`'s `misses` (U5 where its source meets a run). IR.lean's `Event` gained
    `smem_read` and `proxy_fence`, `arrive` the field `every` and `smem_write` the fields
    `aproxy` and `misses`, which `emit_lean.py` emits false and empty where absent: old KIR
    stays valid and is decided as before. In a P1 KIR every message of a Triton TMA block
    lands naming the block's slot, and the block's one `tma_load` follows the latest of those
    landings: a landing's load (change 15's `bar`/`idx`, the role's next transaction event on
    the slot) may have other landings on its slot between it and the load (P1-2's landing test
    reads that too).
25. **Barrier array places (PTX translation).** A barrier array may carry `place`
    (`{"sym", "off"}`: its shared-memory symbol and the byte offset of its slot 0, a multiple
    of 8; `frontend/kir.py` checks the shape and that the arrays of one symbol with a const
    `num` cover disjoint bytes). An event's index outside its array's range is then the
    address `off + 8 idx` of the symbol: the slot of the array of that symbol that holds it
    (Eval.lean `slotOf`, `Host.placeSlot`), and a kernel error only if no array holds it at a
    slot's start; without a place it stays a kernel error. The PTX translation gives every
    array its place and names an mbarrier by the array that holds the constant part of its
    address, which LLVM may take from an adjacent array (`B[i]` addressed as `A + 8 n + 8 i`
    for the n slots of A before B), or nominally by an array of the symbol when no array
    holds that constant (`frontend_ptx.md`, "Memory"). A role whose wait resolves so to
    another array counts as that array's static waiter in the run (P0-2, `Ledger.lean`), and
    P0-4 notes each resolution (`Barrier.placedNotes`): a source index out of range looks the
    same in the PTX.
    IR.lean's `Barrier` gained `place`, which `emit_lean.py` emits as `none` where absent:
    old KIR stays valid and is decided as before.
26. **mbarrier invalidation.** A new event `inval` {`bar`, `idx`}: `mbarrier.inval` of the
    slot in the issuing CTA, once per role (like `bar_init`). The slot's lifetime ends there:
    a later event of the role on the slot is a kernel error (an mbarrier operation other
    than init on an invalidated object is undefined in PTX), and so is a second `inval`; a
    `bar_init` after it would start a second lifetime, which the model does not track (a
    model limit: no spec is decided on the input). P0-4 decides the inval of a slot that only
    the invalidating role uses: every `commit_arrive` of it must arrive in a phase its waits
    observe (they all precede the inval), else the MMAs may complete after the inval (FAIL);
    its TMA bytes fall under the rule for bytes in a phase nobody waits for. Another role
    using the slot leaves P0-4 not decided there (`Barrier.invalUndecided`). The PTX
    translation emits it for an `mbarrier.inval` of a constant slot, with no runtime
    condition, that ends no private synchronous cycle (`ir_ops_ptx.md`, "mbarriers"; those
    are still elided); the P1 pass still refuses it. Amended (change 33): a `bar_init` of the
    role after the inval starts the slot's next lifetime, and the P1 pass emits `inval` too.
27. **Frontend notes (informational).** An optional top-level `notes`: a list of {`loc`,
    `msg`} (two strings), findings of the frontend that are not violations of a spec and
    block no verdict. The PTX translation notes a `.aligned` instruction that emits no
    event and that the lanes of a warp reach on several paths whose conditions differ
    between them, each lane on one (`tcgen05.alloc` after LLVM's jump threading:
    `ir_ops_ptx.md`, "tcgen05"): PTX leaves it undefined unless the warp executes it
    convergently, and the model takes one execution per warp. `frontend/kir.py` rejects
    `notes` that are no such list; Layer 2 ignores them (`emit_lean.py` emits nothing for
    them); `scripts/lkv.py` copies them into the KIR's report entry (`frontend_notes`) and
    lists them in report.md ("Frontend notes").
28. **Chained and own handoffs.** A role may read handoff channels (change 17) that it
    puts itself or that another role puts, also when it puts channels: a get of its own
    channel reads the value of its own k-th `arrive` on s, shown handed off when the get
    follows that arrive and precedes its next put of the element in its trace (a limit
    otherwise). Lean runs a putter that reads channels after the other putters of those
    channels (`Eval.lean` `handoffPlan`); putters that read each other's channels, a cycle
    no role can run first in, are a limit. `frontend/kir.py` no longer refuses a putter's
    read; the PTX translation finds such channels in further translations (frontend_ptx.md,
    "Handoffs").
29. **Spins on shared memory.** A P0 KIR may carry a top-level `spins`, a non-empty list
    of `{"role", "loc", "line"}`: per spin on shared memory the translation dropped
    (frontend_ptx.md "Control flow": a loop that waits until another thread's write of a
    shared-memory word passes its exit test), the role that runs it, its loc and the PTX
    line of its first instruction. Such a spin is assumed to end. Lean reads only whether
    the field is present (`emit_lean.py` emits `spins := true`, IR.lean's `Kernel.spins`):
    a dropped spin synchronizes where the role traces show nothing, so the representative
    claim order counts no claim as quiet (Eval.lean `claimQuiet`, specs.md "P0-7");
    `scripts/lkv.py` reports a PASS of P0-2 and
    of P0-7 on the KIR as UNDECIDED, naming each spin, and notes on a FAIL that it assumes
    they end (specs.md "Undecided specs: spins on shared memory"). `frontend/kir.py` rejects
    it in a P0-6 or P1 KIR, a value that is no non-empty list, and an entry that is no
    object of exactly those fields with `role` a role of the KIR, `loc` a string and `line`
    a positive int. Old KIR stays valid and is decided as before.
30. **M = 64 MMAs and the 16-lane ld/st shapes (P1).** A `tmem` mma event may carry four
    `d` rects (and four `a` rects when A is in TMEM) of 16 lanes each instead of one of 128:
    a `tcgen05.mma.cta_group::1` with M = 64 accesses lanes [L + 32q, L + 32q + 16) of each
    lane quarter q (`ir_ops_ptx.md`, "tcgen05"). ld/st rects of 16 lanes (the .16xNb
    shapes) were already valid. Layer 2 needs no change: P1-1 compares rects pair by pair
    (`TmemReuse.pipelined`: an M = 64 MMA's D rects meet the next one's at the same rects).
31. **Views (P0-3).** An input may give `views` {X: {`of`: Y, `offset`: int}}: the written
    tensors X and Y of this KIR overlap in memory on that input, X's element o is Y's element
    o + offset (both counted in elements of their one size). P0-3 counts X's writes in Y's
    coverage, so "exactly once" holds across both, and X needs no `intended_writes` entry
    on that input (`frontend/kir.py` rejects one, and a view of a view, distinct element
    sizes, a view of an input tensor, or an output view of a tensor that is no output: a
    workspace has no intended region, so the output's writes would go unchecked). The PTX
    translation's TTGIR assembly (also the raw-PTX frontend's) emits them from the launch's
    addresses (`frontend_ttgir.md`; `launch.views`: overlapping written tensors are a group,
    the others views of the one the input's intended_writes names, else of the first; a
    case that names several gets their regions merged into the root's,
    `launch.merge_intended`; an output whose group's root is a workspace is no view and
    keeps needing its own entry), and so does the CuTe PTX translation for its jit tensors
    (`frontend_cute.md`). A view may carry
    `"unchecked": true` (the case names X `unchecked` beside a checked Y): X's writes
    still count in Y's coverage where they land in Y's intended region (so a row both
    write is written twice), and X's plain stores elsewhere, part stores included, are no
    violation (Lean `Input.uncheckedViews`).
32. **Handoff reads at the most recent recorded wait, shown by the barrier ledgers.** A
    `handoff_get` (change 17) reads the value recorded at the putters' k-th `arrive` on s for
    the getter's most recent wait (its k-th on s) whose slot s holds a record of the element,
    not only its last wait (a header read after a later wait on another barrier). A read
    whose waits change 17's pairing does not show (arrivals of several role groups, other
    arrivals or transaction bytes, waits out of parity order) is shown from the barrier
    ledger of its cluster instead (`KV/Spec/Handoff.lean`, with the ledger's sound
    happens-before, `arrivalsMayPrecede`): the phase the getter's wait synchronizes with
    (its lower bound `minPhase` ≥ 1) cannot complete from the arrivals that may precede
    the putter's recording `arrive`, and the putter's next put of the element follows a wait
    of the putter whose phase cannot complete from the arrivals that may precede the read.
    A read neither shows is a limit of the model (no spec holds: `Run.handoffsShown` in
    `Check.lean`), as is one whose cluster has a stopped role trace or whose ledger did not
    converge; a read of the getter's own value (change 28) is ordered in its trace only.
    No KIR field changes.
33. **mbarrier lifetimes.** A `bar_init` of a slot by a role that invalidated it (change 26)
    starts the slot's next lifetime: a barrier of its own, with fresh phases (its first wait
    takes parity 0 or 1 as on a fresh barrier), arrivals and transaction bytes, and an
    `inval` of its own; an event of the role on the slot between the inval and that
    `bar_init` stays a kernel error. Lean counts a slot's lifetimes in each role's own order
    (Eval.lean `Slot.life`) and gives every later lifetime a ledger of its own, after the
    first lifetimes' slots: P0-2, P0-4 and the P1 specs decide each lifetime as a slot (P0-2:
    exactly one `bar_init` per lifetime, of the declared count; P0-4: change 26's rule per
    lifetime, so a commit, or TMA bytes, pending in a phase its lifetime's waits do not observe
    at the inval FAIL), and the reports name a later lifetime `mbar[i] (lifetime n)`. Where
    another role's events on the slot cannot be placed, the evaluation stops at a model limit
    (no spec is decided on the input; Eval.lean `sharedLifetime`): a slot some role
    invalidates that another role of its cluster also names (any barrier event, `bar_init`
    included), if the slot is initialized more than once (its inits may be lifetimes apart:
    which lifetime each of the other role's events falls in is not known) or in a P1 KIR
    (which side of the inval they fall on is not known, and the P1 specs' happens-before
    rests on every slot). A P0 KIR's slot with one `bar_init` keeps change 26's rule there
    (P0-4 not decided on the slot). The PTX translation's P1 pass emits `inval` instead of
    refusing it, and keeps the private synchronous cycles the P0 pass removes (TLX's
    `tlx.async_dot` without mBarriers: `init; commit; wait; inval` per iteration), so their
    commits and waits order the role's tcgen05 ops (P1-1: a landed commit completes the
    earlier cp/mma). IR.lean's `Kernel` gained the flag `p1`, which `emit_lean.py` sets for
    a P1 KIR; no JSON change: old KIR stays valid and is decided as before, but a second
    lifetime no longer stops the evaluation.
34. **P0-6 capture fields (informational).** A P0-6 KIR's `nbar` may carry `captured` (an
    integer: the warp-specialize capture bytes the barrier pass forwarded to a worker as
    known values, frontend_ptx.md "The P0-6 barrier pass"; absent: none) and
    `captures_why` (a string: why the pass translated the variant again without
    captures). Audit only: Layer 2 ignores both and `emit_lean.py` emits nothing for them.
35. **Counters.** A P0 KIR may declare `counters`, a non-empty list of distinct names of
    counter words: a 32-bit shared-memory word per CTA that threads zero, add to and spin
    on (frontend_ptx.md "Control flow": CuTe's pair counter, `while ld.acquire(counter) <=
    done`, bumped from the other CTA with `red.release.cluster.shared::cluster.add`). Three
    events name one: `ctr_init` {`ctr`}: the issuing CTA's word is set to 0; `ctr_add`
    {`ctr`, `n` (w=32), `cta` (optional w=32 Expr, a rank of the cluster; absent: the issuing
    CTA)}: an atomic add of `n` modulo 2^32 to that CTA's word; `ctr_wait` {`ctr`, `cmp` (one
    of `sle`, `slt`, `ule`, `ult`), `bound` (w=32)}: a spin that reads the issuing CTA's word
    until `word cmp bound` no longer holds. P0-2 decides them (specs.md "P0-2", counters: a
    hang, a word never zeroed, an add or wait not ordered after its one zeroing), and P0-7's
    progress blocks at a counter wait as at an mbarrier wait. `frontend/kir.py` rejects
    `counters` in a P0-6 or P1 KIR, a value that is no non-empty list of distinct names, a
    counter event in a KIR without `counters` or of a counter it does not declare, a `cmp`
    outside the four and an `n` or `bound` of another width. IR.lean's `Event` gained the
    three events (`CtrCmp`); old KIR stays valid and is decided as before.
36. **Asynchronous handoff puts.** A `handoff_put` may carry `cta` (w=32 Expr), `bar` and
    `idx` (all three or none): an asynchronous put (`st.async` with
    `mbarrier::complete_tx`) of `value` into element `index` of channel `chan` in the CTA
    of rank `cta` of the cluster, whose bytes complete on slot (`bar`, `idx`) of that CTA
    (the KIR has that landing as a `complete_tx` of the putter role next to the put, or
    next to the puts of the instruction's words). Lean records the value for the put's
    round on that slot (the putter role's landings on it so far, the put's own included,
    minus one: the elements of a ring share the slot's rounds; a put before any landing of
    its role on the slot is a limit), in the destination CTA; a `handoff_get` whose most
    recent recorded wait (change 32) is the reader's k-th on that slot reads the put of round
    k. The
    putter role's own value of the element does not change. A kernel with asynchronous
    puts is evaluated a cluster at a time, the putter roles of every CTA of the cluster
    before its other roles. The read is shown from the cluster's barrier ledger
    (`KV/Spec/Handoff.lean`, `asyncUnshown`) when (1) the put landed before the read: the
    reader's wait synchronizes with phase k + 1 or later (`minPhase`), and the slot's phases
    are the putter's rounds alone (no other role arrives or moves bytes on the slot; each of
    the putter's arrives brings the slot's count; its transaction events alternate an
    `expect_tx` and a landing of the same bytes, the j-th `expect_tx` before its j-th arrive
    and the j-th landing before its (j+1)-th; the landing of round k + 1 is the put's: only
    puts of the instruction's other words lie between them in the putter's trace), so
    phase k + 1 needs the put's bytes; and (2) nothing overwrites it before the read: the
    putter's next event on the slot and its next put of the element into that CTA each
    follow a wait of the putter whose phase cannot complete from the arrivals that may
    precede the read. A read not shown, or one whose slot no put reaches, is a limit of the
    model (no spec holds); so is a putter that reads what another CTA's putter puts
    asynchronously (the putters run before any record of the other's exists). IR.lean's
    `handoff_put` gained the field `async`.
37. **Wait reach (P0-2).** A new event `wait_reach` {`bar`, `lo`, `hi`} (w=32 Exprs): the
    role's `wait` events on barrier array `bar` take indices in `[lo, hi]` in this CTA
    (several events: the union of their ranges), and a role runs one on every path to
    each of its waits on `bar`, before the wait. P0-2 counts a role whose code has
    `wait_reach` events on an array as a static waiter of a slot of it only where one of
    them it ran in the slot's CTA holds the slot's index, and of no slot where it ran none
    there (it ran none of its waits on the array there) (`Ledger.lean`, `reachOk`), but a
    slot that completes, receives TMA bytes and no role waits on is then not decided where
    such a role misses it (a missing wait, or waits skipped there by design:
    `TripCount.MissedSkipped`); a role
    without them in its code counts for every slot, as before, and so does one whose wait
    in the run takes an index outside the ones it ran before it, or comes before any of
    them, or whose evaluated `lo` exceeds `hi` (the bounds are then not used for that role
    and array). No other spec reads them. The PTX translation emits them, for an array
    every `wait` of the role on which has an index it bounds in each CTA, before the
    outermost loop around each wait, in the block that holds that loop (an `if` arm or
    the role's body), or before the wait outside loops (`sync.wait_reaches`,
    `frontend_ptx.md`, "Memory"), with an `assume` right before the wait where a bound
    takes a counter without bounds as nonnegative (also one that a byte offset stepping
    beside it stands for); `frontend/kir.py` checks the fields.
38. **Ticket certificate.** No new KIR field: for a KIR whose `representative` is
    `["claims"]`, `emit_lean` runs frontend/tickets.py and emits `Kernel.tickets` (the claim
    variables' aliases and the role-private named barriers) when every claim is a ticket
    (its variable is assigned by one `gclaim`, each alias by one `let` copy or `ext`, and they
    are read only by such `let`s and as an operand of a scalar `eq`/`ne` comparison whose
    other operand reads no claim; each outcome variable, a `let` holding such a comparison or
    reading an outcome variable, is read only by later outcome `let`s and `if` conditions of
    its block, a ticket comparison sits only there and compares a claim variable or alias
    claimed or copied earlier in that block, and each such `if` follows its claim in that
    block, holds no claim, ticket comparison or value put (`handoff_put`, `rput`) and defines
    no variable read outside it), else
    `Kernel.ticketsWhy`, and one `#lkv_schedules` per input (`scripts/lkv.py` runs these in
    a Lean file of their own, `<variant>.cert.lean`). Lean (`KV/Tickets.lean`)
    evaluates the run again per other claimer of each claimed word, that claimer pinned to the
    compared value, and prints `SCHEDULES <input> certified (<n> runs)` once it has proved
    `KV.TicketsCertified` (every run matches the representative run: specs.md "P0-7"), else
    `SCHEDULES <input> not certified: <why>`; `scripts/lkv.py` then keeps the input's
    verdicts instead of reporting its PASSes UNDECIDED. In a P1 KIR an outcome may cross to
    another part of a split role (change 17 `group`) through a relay channel only those parts
    get (an `rput` of it; the getter's `rget` binds an outcome variable, its branch after the
    `rget` in that block); `Kernel.tickets.localOutcomes` says whether no outcome branch holds
    an mbarrier event, an event on another CTA (`cta`, `cta_mask`) or a take (`gwait`,
    `gtake`: it may read a store another CTA's branch makes), which the per-CTA
    certificate of a P1 KIR needs (specs.md "P0-7"), and `syncFreeOutcomes` whether none
    holds a named-barrier event, which it needs too in a cluster; named barriers private to
    the parts of a split role count as private. Old KIR stays valid and is decided as before.
    No KIR field changes.
39. **`every` for P1-2.** An arrive's `every` (change 24) may appear in a KIR whose `p1`
    names P1-2 or P1-3 (before: P1-3 only), with the same meaning: once its arrivals
    happened, every thread of the role passed the role's events before it (every thread
    issues it, or one lane of each warp right after a `warp_sync`). P1-2 reads it as P1-3
    does (`StoreReuse.everyAt`): the arrive event holding a returned wait's last needed
    arrival raises its role's `all` if it carries `every` and the phase needs every arrival
    of the role that may precede the return (no slack), as for a role whose
    `threads_per_issue` says every thread issues each arrive. E.g. a CuTe epilogue whose
    every thread arrives once on the buffer's empty barrier after writing its part, in a
    role the P1 KIR gives per thread (`threads_per_issue` 1, `n` 32 per warp). The PTX
    translation now also emits it in a KIR that names P1-2 but not P1-3. A KIR without it
    is decided as before.
40. **Unused.** No KIR change has this number.
41. **Metadata the launch writes.** A metadata tensor may carry `"metadata_written": true`
    (only on a metadata tensor): the launch may also write it (`gstore`, `gatomic`) or
    synchronize on it (it may be a sync tensor, change 18, whose words its sync events name,
    and whose words it then also reads with `gload` events, P0-1's, beside its `load`s),
    and its `load`s read the contents the input gives, as for any metadata tensor. Without
    the flag a write event naming a metadata tensor is invalid (`frontend/kir.py`), and a
    sync tensor is not metadata. Lean records the elements the `load`s of such a tensor read,
    in every role of every CTA, and on an input where a write event (`gstore`, `gatomic`) or
    a sync event (`gsig`, `gwait`, `gclaim`, `gtake`, `gdirty`) of any CTA names one of them,
    no spec is decided (a model limit, Eval.lean `checkMetaWritten`: the contents need not
    be what the kernel read there); elements nothing writes keep their contents, so the
    verdicts stand. TMA writes name descriptor tensors, never a metadata tensor: a frontend
    keeps any other tensor over a metadata tensor's storage from being written (TTGIR
    `_metadata_problem`). The PTX translation marks a metadata tensor the kernel writes
    (before, the TTGIR and raw-PTX assembly refused the input, and under the gsync policy
    such a tensor became a sync tensor, whose loads it refused outside a spin wait).
    IR.lean's `Tensor` gained `metadataWritten`, which `emit_lean.py` emits only where true:
    old KIR stays valid and is decided as before.
42. **Lazy lets.** A `let` may carry `"lazy": true`: nothing happens at the `let`; the first
    read of `var` evaluates `expr` with the values its variables had at the `let`, and its
    events (an `addr` wrap) and failures (a metadata load out of bounds, a division by zero, a
    poisoned value) happen at that read, with the `let`'s loc; later reads see its value. So
    do the elements of `metadata_written` tensors its loads read (change 41): they count from
    every read, one where no lane of the access runs included, as an inline expression's. A
    lazy `let` never read has no effect, so a read behaves as the expression inlined there.
    A memory access is an event of its own and does not move: the PTX translation's `gload`
    of a metadata load stays at the instruction, whether or not its value is read. The PTX
    translation binds a value evaluated only inside select arms (a predicated instruction's
    result, a `selp` operand) that an instruction computed, or that its roots use twice, by
    such a `let`, instead of copying it into every expression that reads it
    (`frontend_ptx.md`, "Values and slicing"). IR.lean's `Stmt.let` gained `lazy` (no
    default: a decoder that drops it does not compile), which `emit_lean.py` emits as
    `false` where absent: old KIR stays valid and is decided as before.
43. **Unused.** No KIR change has this number.
44. **Invalidation of a shared slot.** `inval` gains an optional `joined` (bool, default
    false): every mbarrier event of the other roles of the issuing CTA happens before the
    inval. The PTX translation sets it on an inval of a TLX/Triton warp-specialize default
    whose fork-barrier count at the inval is at least each worker's count at its last
    mbarrier event plus one, where the worker reaches that further fork barrier (barrier 1
    over the whole CTA: its phase k completes only after every thread's k-th arrival), so the
    worker's events precede the default's crossing of that phase, and that crossing precedes
    the inval (`frontend_ptx.md`, "Invalidation"); e.g. Triton's invalidation of its barriers
    after the dispatch's join. P0-4 now decides an inval of a slot other roles use too
    (`specs.md` P0-4, `Ledger.lean` "Invalidation"): each of their events on the slot must
    happen before the inval by sound happens-before (from the mbarrier waits and arrivals,
    and with `joined` from every event of the CTA's other roles), and the slot's asynchronous
    arrivals and landed bytes must complete in phases that surely completed before it; an
    event of another role that surely follows the inval is a FAIL; the rest is not decided,
    as before. IR.lean's `inval` gained the field, which `emit_lean.py` emits false where
    absent: old KIR stays valid (an inval of a slot other roles use is decided from its
    mbarrier order alone).
45. **TMEM accesses in an arm of a branch on data.** A `tmem` ld/st event may carry
    `"maybe"`: true, or `"arm"`; a `tmem_wait` `"maybe": true`. The frontend runs an arm of
    a branch on data whose only events are tcgen05.ld/st/wait as if taken (a lazy
    rescale's `if min(a) < 1.0:` of a TMEM accumulator), its events maybe; `"arm"`: an
    unpredicated wait of the access's kind follows it in its arm. P1-1 (specs.md): an
    `"arm"` access completes at the role's next wait of its kind, every other access only
    at a wait that is not maybe; a pair unordered even under `lock` with a maybe access is
    U3 and an out-of-range maybe access undecided, never FAIL; the theorem counts the maybe
    accesses. IR.lean's `tmem` carries `maybe : Nat` (0 absent, 1 true, 2 `"arm"`) and
    `tmem_wait` `maybe : Bool`.
46. **An arrive's issuing thread.** An `arrive` may carry `who` (`{warp, lane}`, w=32
    Exprs) in a KIR whose `p1` names P1-2 or P1-3: one thread, lane `lane` of warp `warp` of
    its CTA, issues each arrival of the event (not with `per_warp`). P1-2 reads it
    (`StoreReuse.Hb.thr`): when a returned wait needs an arrival of that event, that thread
    issued it and passed what precedes it in its program order. A bulk store that thread
    issued (its `lane` equal, not the elected lane) and whose completing wait precedes the
    arrive completed before the wait returned. E.g. a producer loop run by lane 0 alone
    that releases its staging buffer by an arrive after its `wait_group.read`. P1-3 ignores
    it. The PTX translation emits it for an arrive one thread issues under a mask with no
    `elect.sync`. A KIR without it is decided as before.
47. **TMA address arithmetic.** `addr` on `bin` and `trunc` (scalar and tensor) may also be
    `"tma"`: the node is part of the address computation the TMA unit performs from a
    tensor map (a footprint's box positions times its strides, their sum and the base
    offset). Where such a node wraps (or a trunc loses bits) on a lane whose value is used
    while a global access's offsets or mask are evaluated, the access's footprint is
    unknown: an `Ev.tmaWrap` of its tensor replaces its event (Eval.lean `tmaWrap`,
    `globalOrWrap`), a model limit, since LKV does not model how the TMA unit computes a
    wrapped address there. P0-1 reports it as a `not decided` line; a plain store's refutes
    P0-3 with no certain counterexample of its own (Coverage.lean `unknownStore`, a conjunct
    of `OkWith`): its tensor's holes and duplicates are left out (`unknownTensors`), with a
    `not decided` line (`unknownUndecided`). The role goes on, so the other specs, and the
    certain violations elsewhere, are decided as before; every other analysis reads the
    event as the access of an unknown element of its tensor (`Ev.tmaWrap`'s `ev`: change
    41's metadata check counts a write of any element, the claims and the P1 landing
    searches its kind). An `addr: true` wrap stays an overflow event (a P0-1 FAIL unless not
    certain). IR.lean's `bin`/`trunc` `addr` field is `Addr` (`no`,
    `yes`, `tma`); `emit_lean.py` and `emit_data.py` emit it, `frontend/kir.py` accepts a
    boolean or `"tma"`. Old KIR stays valid and is decided as before. The PTX translation
    models the wrapped address exactly on the targets where the unit's wrap was measured
    (sm_100, sm_103: CuTe's ragged descriptors shift the base back by 2^30 rows, so a
    coordinate times a large stride wraps), without a mark; elsewhere it marks a TMA
    footprint's own arithmetic `"tma"`, in bytes too, with a check of a negative base offset
    (`frontend_ptx.md`, "TMA").
48. **Part stores.** A `gstore` may carry `part` (an integer, 1 <= `part` < the tensor's
    `elem_bytes`, dividing it): each lane writes `part` bytes of one element, and `offsets`
    count `part`-byte units from the tensor's start instead of elements. Lane unit u writes
    bytes [u * part mod elem_bytes, + part) of element floor(u * part / elem_bytes)
    (`KV.Ev.gpart`, `partElem`, `partLo`). P0-1 checks that element as any store's. P0-3
    counts each byte of the elements part stores write (`Coverage.Ledger.parts`): such an
    intended element is written exactly once when no plain store writes it and each of its
    bytes is written by exactly one part store (`Coverage.Ledger.once`). One a plain store
    writes too, a byte written twice, or a byte no store writes is a violation. Change 41
    counts a part store as a write of its element. The PTX translation emits it for a
    plain `st` of fewer bytes than an element at a byte offset provably a multiple of its
    size (a byte-wise copy into an int32 buffer). A KIR without it is decided as before.
49. **Per-CTA barrier counts.** A barrier's `count` may read `pid` and `nprog` besides the
    params and constants (no `load`, no role's variable): its value in each CTA is that
    CTA's count, for the slots of the CTA (CuTe's 2-CTA GEMM initializes its pipeline
    barriers with `(2 * (ctaid.x & 1)) ^ 130`: 130 in even CTAs, 128 in odd ones). P0-2's
    phase counting and its check of each `bar_init` against the declared count, P0-4's
    arrival and transaction accounting, and the P1 ledgers use each CTA's own count (Eval.lean
    `BarrierInfo.countAt`, Ledger.lean `ledger`). A cluster rank is `pid` arithmetic (the
    frontends' `%cluster_ctarank`: the sum of `pid.a urem cluster[a]` times the lower
    dims). No new field: IR.lean's `Barrier.count` and its encoders (`emit_lean.py`,
    `emit_data.py`, `Load.lean`) carry any Expr; `frontend/kir.py` accepts `pid`/`nprog`
    in a count only. Old KIR stays valid and is decided as before. The PTX translation
    gives a barrier the count of its `mbarrier.init` inline (no role's `let`) where that
    reads only params, constants and the CTA's ids, and still refuses one that reads a
    tensor or a value the kernel computes (`mem.Memory.barriers`).
50. **Storage spans (P0-1).** A global data tensor may carry `alloc` [lo, hi] (w=64 Exprs):
    the elements [lo, hi) of its recorded storage around its base, lo <= 0 < hi (frontend/
    kir.py; Lean: a span that does not hold the base is an evaluation error). P0-1 takes a
    `gload` lane outside the tensor's elements but inside the span as in bounds, with a
    note ("inside the storage, outside the view"); a lane past the span fails as before,
    and so does any write (gstore, gatomic, part stores) outside the elements, whose bytes
    may belong to another view of the storage that P0-3 counts apart. Every other spec
    keeps the tensor's own elements. The CuTe PTX translation emits it, with per-input
    params `<t>_alloc_lo`/`<t>_alloc_hi` from the storage and byte offset the dump records
    for each tensor argument, only where the storage extends past the view in some launch
    (a kernel reading data its host packs behind a tensor in the same allocation, as
    FlashAttention-style code reads scale codes behind a payload). A KIR without it is
    decided as before. IR.lean's `Tensor` gained `alloc`; the data files carry it.

51. **Determinism facts and the P2 specs.** Optional fields of write events: `red` on
    `gatomic` and `tma_reduce` (string `<op>` or `<op>.<type>`, e.g. `add.f32`: the
    reduction, from the PTX opcode and, for a TMA reduce, the descriptor's element type; the
    legacy CuTe translation: `add.<type>` of its TMA and bulk reduces; absent where a
    translation does not record it), and `nondet` (non-empty string, the origin) with
    optional `nondet_maybe` (bool, default false) on `gstore` and `gatomic`: the stored
    value derives from a nondeterministic source (frontend_ptx.md, "Determinism facts") on
    every path, or with `nondet_maybe` on some; and `issuer` (w=32 Expr: 64 x warp + lane,
    lane 32 the elected lane of `elect.sync`) on `tma_store`, `tma_reduce`, `gstore` and
    `gatomic`: the issuing thread of an asynchronous bulk write, with the role's
    `bulk_commit` / `bulk_wait` events (change 15, now also in a P0 KIR with `determinism`;
    the PTX translation emits both only when every thread of the role runs the role's
    commit/wait_group instructions) for P2-1's one-thread order (specs.md "P2-1"). An
    optional top-level `determinism` (bool, a
    P0 KIR only; from the case's `determinism`) asks for the P2 specs (specs.md "P2"),
    decided per input after the P0 specs (frontend/kir.py `labels`): P2-1; P2-2 on the
    inputs `<name>@clc:<schedule>` of one name (at least two: a group, `sched_refs`), each
    compared with the group's first, its reference schedule (IR.lean `Input.schedRef`, which
    `emit_lean.py` sets on the group's other inputs); P2-3 on a KIR with `ir` `"ptx"` only
    (the legacy translations record no `nondet`). The frontends record the fields only for
    a case with `determinism`, so other KIRs stay as before. The fields change no P0
    verdict; IR.lean's `gstore`, `gatomic`, `tma_store` and `tma_reduce` gained them
    (`gstore_part`, change 48, its `nondet`), `bulk_wait` its `read` (P1-2 still takes both
    waits alike), `Kernel` the field `determinism` and `Input` the field `schedRef`; the data
    files (`lkv_kernel%` / `lkv_input%`: frontend/emit_data.py, lean/KV/Load.lean)
    carry them, a reference schedule input inline in its group's other inputs' files.

52. **Values (V KIR).** A V KIR (file suffix `.v.json`, from the value pass (planned) of the PTX
    translation) carries the kernel's data flow besides its control flow, for the value specs
    (which Layer 2 does not decide yet): an optional top-level `values` (bool, a P0 KIR only)
    marks it, and only its roles hold the value statements `vlet`, `vload`, `vstore`, `vred` and
    `vshfl` (section "Values"), whose operands are value expressions (`VExpr`, tagged `"x"`).
    Everything else is a P0 KIR's: the value pass keeps the variant's control flow, `let`s and
    events and emits the role's barrier syncs as `named_bar` events (change 14; a V KIR has them
    without a top-level `tmem`), the order the value layer reads. Values are vectors over the
    role's threads, lane l being thread l of the role, as the `range` lanes of the PTX
    translation's tensor expressions: every TExpr of a value statement has the shape [T], T = 32
    x the role's `warps`. IR.lean: `VFmt`, `VOp`, `Rnd`, `Sat`, `FCmp`, `IOp`, `VRed`, `VSpace`,
    `VExpr`, `VInstr`, the statement `Stmt.val` and the field `Kernel.values`; the data files
    carry them (`frontend/emit_data.py`, `lean/KV/Load.lean`: a third node table, of `VExpr`s,
    after the `TExpr` one, `Stmt` tag 7, `values` after `determinism`), and `emit_lean.py`
    emits `values := true` only where it is set. P0, P0-6 and P1 KIRs carry none of it and are
    decided as before. A V KIR is decided for the P0 specs (frontend/kir.py `labels`); their
    evaluation passes over the value statements, which are no events.

## Top level

```json
{
  "kir_version": 1,
  "kernel": "name",
  "source": "path/to/kernel.py",
  "ir": "ttgir | cute-mlir | ptx",
  "target": "sm_100 | sm_103",
  "compiler": {"name": "nvidia-cutlass-dsl", "version": "4.4.2"},
  "grid": [Expr, Expr, Expr],
  "cluster": [2, 1, 1],
  "params": [{"name": "N_CTX", "type": "i32"}],
  "tensors": [Tensor],
  "barriers": [Barrier],
  "roles": [Role],
  "case": {"name": "...", "inputs": [Input], "elision_flags": ["FULL_TILES"]},
  "determinism": true
}
```

- `source`: the kernel's source file, informational (the TLX/Triton frontend copies
  the case's `source`, the CuTe frontend names the jit class's module; a
  hand-written `tests/lean` fixture names its own file).
- `target` (optional): the GPU architecture the IR was compiled for (TTGIR
  `ttg.target`; the PTX translation: the PTX `.target` without its `a`; the CuTe
  frontend compiles for sm_100). `compiler` (optional): the compiler release that
  produced the IR, two strings (TTGIR: `triton` and its version; CuTe: the
  `nvidia-cutlass-dsl` distribution the dump loaded). Both are informational:
  Layer 2 ignores them and `emit_lean` does not emit them.
- `params`: scalar kernel arguments (runtime ints). Values come from
  `case.inputs`. A param holds its argument's bits as the kernel reads them, as the
  signed value of the param's width: an integer's two's complement, a floating-point
  argument's IEEE encoding in the parameter's format (f16 and bf16 16 bits, f32 32, f64
  64), not its numeric value; the PTX translation types a parameter of fewer than 32 bits
  `i32` and carries its bits zero-extended (`expr.lower_narrow`). Layer 2 reads a value as
  the bit-vector of the param's width, so the float compares the PTX translation writes on
  a parameter's bits (`frontend_ptx.md`, "Launch records") decide as the GPU does. A
  frontend refuses an input whose argument bits it does not know.
- `representative` (optional, change 18): `["claims"]` when the KIR's claims take the
  representative schedule (the claiming CTAs claim in turn, specs.md "P0-7"); required
  with `gclaim` events. `scripts/lkv.py` reports every PASS of such a KIR UNDECIDED, except
  on an input with the ticket certificate (change 38) or the cursor certificate (specs.md
  "P0-7", `lean/KV/Cursors.lean`).
- `counters` (optional, change 35, a P0 KIR only): the names of its counter words, which its
  `ctr_init`, `ctr_add` and `ctr_wait` events name.
- `spins` (optional, change 29, a P0 KIR only): the spins on shared memory the translation
  dropped, `[{"role", "loc", "line"}]`, assumed to end. `scripts/lkv.py` reports a PASS of
  P0-2 and of P0-7 on such a KIR UNDECIDED.
  with `gclaim` events. `scripts/lkv.py` reports every PASS of such a KIR UNDECIDED.
- `determinism` (optional, change 51; a P0 KIR only): decide the P2 specs too.
- `values` (optional, change 52; a P0 KIR only): a V KIR, whose roles may hold the value
  statements (section "Values").
- `cluster` (optional, change 11): the thread-block cluster dims, three
  positive ints (default `[1, 1, 1]`, no clusters). Consecutive CTAs form a
  cluster: CTA `(x, y, z)` is in cluster `(x / cx, y / cy, z / cz)` with rank
  `x % cx + (y % cy) * cx + (z % cz) * cx * cy`. A grid the cluster dims do not
  divide does not launch (a kernel error: every spec FAILs on that input).
  Barrier slots are per CTA; an event's `cta` / `cta_mask` names the CTA(s)
  whose slot it uses (`tmem`: whose TMEM it accesses; `smem_write`: whose shared
  memory it writes), by rank (absent: the issuing CTA). A rank outside the
  cluster, or a mask bit at or above the cluster size, is a kernel error. The
  `cta`, `cta_mask` and `complete_tx` forms need a cluster of more than one CTA,
  `leader` an even cluster size.
- Host-side Exprs (`grid`, tensor `shape`/`strides`, barrier `num`) may use only
  params and constants (no `pid`, `nprog`, `load` or loop variables). A barrier's
  `count` may also use `pid` and `nprog` (change 49): one value per CTA.
  They wrap like role Exprs but record no events: an `addr` wrap in them is not
  reported.
- `Tensor = {"name", "kind": "global" | "desc", "elem_bytes", "shape": [Expr], "strides": [Expr], "segments": Segments | null, "role": "input" | "output" | "workspace", "metadata": bool}`.
  A tensor that a write or reduction event names is `output` or `workspace`.
  - `kind = "desc"`: a TMA descriptor; `shape`/`strides` are the descriptor's
    global extents (the bounds TMA clips at), plus `"box": [int]` and
    `"elem_bytes"`, and optionally `origin` {`param`, `encode`} (change 21).
  - `kind = "global"`: P0-1 takes its elements as the allocation (every
    coordinate inside its extent) when the strides do not overlap, else the
    offset span. Padding between rows is therefore outside the tensor.
  - `alloc` (optional, change 50): `[lo, hi]`, two w=64 Exprs: the elements [lo, hi) of
    the tensor's recorded storage around its base (lo <= 0 < hi), on a global data tensor
    whose storage extends past its view. P0-1 only: a `gload` lane inside it is in bounds
    (a note, "inside the storage, outside the view"); writes and every other spec keep
    the tensor's own elements.
  - `metadata = true`: an integer tensor whose contents the kernel reads to
    steer control flow or addresses (cu_seqlens, tile tables). Its contents are
    given per input.
  - `sync` (optional, change 18): `{"width": 32 | 64}`, a sync tensor: every
    element is a sync word that starts at 0 and only the sync events access.
  - `segments`: how the row dimension `dim` splits into logical segments, e.g.
    `{"dim": 0, "offsets": "cu_seqlens_k", "per": "batch"}`: segment z is rows
    `[offsets[z], offsets[z+1])` of the 1-D metadata tensor `offsets`, and z is
    the current value of the `work` field `per` (some `work` event must define
    it). P0-1 jagged bounds and P0-3 ownership use it. Any dim may be the row
    dim (e.g. dim 1 of an `[H, tokens]` tensor); for pointer accesses the
    strides must not overlap, so that an element offset has a unique row
    (checked per input).
- `Barrier = {"name", "count": Expr, "num": Expr}` (an array of `num`
  mbarriers), optionally with `place` (change 25): `{"sym": str, "off": int}`, the
  shared-memory symbol the array lies in and the byte offset of its slot 0 (a multiple of
  8); the arrays of one symbol with a const `num` cover disjoint bytes.
- `tmem` (P1 KIR only, change 10):
  `{"cols": 32 | 64 | 128 | 256 | 512, "base": "zero" | "relative"}`, the CTA's
  TMEM allocation. `zero`: addresses are absolute (the fake-zero-base idiom,
  `cute.inttoptr(0)`), allowed only with 512 columns; `relative`: relative to
  the allocation (the PTX translation: its address read back from `tcgen05.alloc`'s
  slot, frontend_ptx.md "P1-1 pass"; the legacy CuTe one: `retrieve_tmem_ptr`).
  Present iff some `tmem`, `tmem_wait` or `named_bar` event exists (in a KIR without
  `p1` or `nbar`; with `p1`, iff it names P1-1; never in a P0-6 KIR, whose `named_bar`
  events need none, nor for the `named_bar` events of a KIR with sync tensors, change 18).
- `p1` (P1 KIR only, change 15): the P1 specs the KIR is decided for, a
  non-empty list of distinct labels `"P1-1"`, `"P1-2"`, `"P1-3"` (change 24); absent:
  `["P1-1"]`.
- `cta_threads` (a P1 KIR deciding P1-2 or P1-3 only, changes 15 and 24): the CTA's thread count, a
  positive multiple of 32 at least the roles' threads (warps no role has, such as the
  idle warps of a Triton warp-specialized kernel, included).
- `nbar` (P0-6 KIR only, change 14): an object, the barrier pass's record for
  audit, which Layer 2 ignores and `emit_lean` does not emit: `block` (the CTA's
  thread dims), `dispatch` (whether the kernel has a warp-specialize dispatch),
  `split_blocks` (blocks copied by node splitting) and `sites` (every named
  barrier instruction reached,
  `{role, op, id, count, loc, ptx_line, status, kind, certain, rep, why}`,
  `status` `counted` or `open`; report.json `nb_sites`); optional `witness_why` (why
  the witness pass gave no witness KIR, change 23), `captured` and `captures_why` (the
  warp-specialize captures of the barrier pass, change 34). Not in a KIR with `tmem` or
  `p1`.
  In a witness KIR (change 23) `witness` is `true` (the one field Layer 2 reads:
  `emit_lean` emits it as `Kernel.witness`), `unseen` counts per sync tensor the writes of
  its words the witness pass does not see, and the optional `start_assumed` names the sync
  tensors whose start value 0 the frontend could not check against recorded contents,
  with why (lkv.py's note of a witness FAIL names both).

## Roles and statements

```json
{"name": "load", "warps": 1, "threads_per_issue": 1, "body": [Stmt]}
```

Optional `group` (change 17): the role this one is a part of, when the P1 pass split
a role by warps.

`threads_per_issue`: how many threads of the role execute each event (1 for
`elect_one`/lane-0 code, warps x 32 when every thread of the role runs it).
Arrival counts are multiplied by it unless the event says `"per_warp": true`
(then by `warps`). P1-2 also reads it as those threads (change 5): a role whose
`threads_per_issue` is warps x 32 and none of whose arrives is `per_warp` issues each
arrive from every thread, so a wait whose phase needs every arrival of the role that
may precede its return shows that every thread of the role issued them (specs.md
"P1-2", `StoreReuse.everyThread`). The PTX translation's P1 KIRs never overstate it:
for CuTe it is the gcd of the threads that issue the role's arrives (`n` the arrivals
over it: an elected lane's arrive with count 32 is `threads_per_issue` 1, `n` 32), where
a CuTe P0 KIR, whose arrivals alone count, takes the gcd of the arrivals; for TLX/Triton
it is 1 (an arrive's `n` is its arrivals), so P1-2 takes no arrive as every thread's
(frontend_ptx.md, "Family conventions"). P1-2 and P1-3 also take an arrive with `every`
(changes 24, 39) as one every thread of its role passed, whatever `threads_per_issue` says.

`Stmt` (tagged by `"op"`):

| op       | fields                                                                                                        |
| -------- | ------------------------------------------------------------------------------------------------------------- |
| `let`    | `var`, `expr`; optional `lazy` (change 42: evaluated at the first read of `var`)                              |
| `for`    | `var`, `lb`, `ub`, `step`, `body` (signed i32 semantics; `ub` exclusive)                                      |
| `while`  | `cond`, `body`, `max_iters` (frontend-proven bound; exceeding it is a verdict error)                          |
| `if`     | `cond`, `then`, `else`                                                                                        |
| `event`  | the Event's fields inline: `{"op": "event", "ev": "wait", "bar": ..., "idx": ..., "parity": ..., "loc": ...}` |
| `assert` | `cond`, `msg` (device-side assert in the IR)                                                                  |
| `assume` | `cond`, `msg` (a model assumption, change 16: false on an input, the role stops there, undecided)             |
| `vlet`, `vload`, `vstore`, `vred`, `vshfl` | a V KIR's value statements (change 52, section "Values")                   |

Every Stmt carries `"loc": "file:line"` when the IR has one; events and value statements always
do.

Variables: one mutable environment per role, with the params pre-bound. `let`
assigns: it creates a variable or overwrites a visible one of the same width
(loop-carried values, `scf.if` results). A variable is readable after a `let` in
its block or an enclosing block (a name first assigned inside a branch or loop
body is not readable after it). Params and `for` variables are read-only. A lazy
`let` (change 42) takes effect at the first read of its variable. Conditions are `w`=1
Exprs.

## Expressions

`Expr` is a JSON object tagged by `"e"`; every node has `"w"` = 1, 32 or 64 (bit
width).

| e        | fields            | semantics                                                                                                                                                            |
| -------- | ----------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `const`  | `v`               | integer literal (two's complement in `w` bits)                                                                                                                       |
| `var`    | `name`            | let/loop variable or scalar param                                                                                                                                    |
| `pid`    | `axis`            | program id                                                                                                                                                           |
| `nprog`  | `axis`            | grid size                                                                                                                                                            |
| `bin`    | `o`, `a`, `b`     | `o` in add, sub, mul, sdiv, udiv, srem, urem, shl, ashr, lshr, and, or, xor, smin, smax, umin, umax (wrapping BitVec semantics; division by zero is a `model limit`) |
| `cmp`    | `o`, `a`, `b`     | `o` in eq, ne, slt, sle, sgt, sge, ult, ule, ugt, uge; result `w`=1                                                                                                  |
| `select` | `c`, `a`, `b`     |                                                                                                                                                                      |
| `ext`    | `signed`, `a`     | sign/zero extend to `w`                                                                                                                                              |
| `trunc`  | `a`               | truncate to `w` (may carry `addr`)                                                                                                                                   |
| `load`   | `tensor`, `index` | element of a metadata tensor (`index` is a list of Exprs); an index outside the extents is a P0-1 violation and stops the role                                       |

Wrapping is exact. The evaluator also records an overflow at the node's loc
whenever a node marked `"addr": true` differs from the same operation on
unbounded integers: a `bin` add/sub/mul/shl whose signed result wraps, or a
`trunc` that changes the value. Frontends set `addr` on every
add/sub/mul/shl/trunc that feeds an address, a TMA coordinate or a metadata
index. A node marked `"addr": "tma"` (change 47) is the TMA unit's own address
computation (a footprint's box positions times a tensor map's strides, their sum and
base offset): where it wraps (or a trunc loses bits) on a used lane, the footprint of the
global access being evaluated is unknown (`Ev.tmaWrap`: P0-1 and its tensor's P0-3 not
decided).

### Tensor-valued expressions (TTGIR)

`TExpr` = `{"t": ..., "shape": [int], "w": ..., ...}` (every node carries `w`
like an Expr, and `bin` and `trunc` may carry `addr`):

| t                        | fields                                                                                                                                          |
| ------------------------ | ----------------------------------------------------------------------------------------------------------------------------------------------- |
| `range`                  | `start`, `end` (`tt.make_range`, 1-D)                                                                                                           |
| `splat`                  | `a` (scalar Expr)                                                                                                                               |
| `bcast` / `expand`       | `a`, `axis`                                                                                                                                     |
| `bin` / `cmp` / `select` | as for scalars, elementwise                                                                                                                     |
| `ext` / `trunc`          | as for scalars, elementwise (same shape as `a`), e.g. the i32 -> i64 extension `tt.addptr` applies to a tensor offset; `trunc` may carry `addr` |
| `full`                   | `v`                                                                                                                                             |

A footprint is evaluated per coordinate. Evaluators may use interval/affine
shortcuts only when they are exact.

## Events

Tagged by `"ev"`; all carry `loc`.

| ev                             | fields                                                                                                                                                                                                                                                                                                                                                                                                                                                                            |
| ------------------------------ | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `inval`                        | `bar`, `idx` (change 26: `mbarrier.inval` of the issuing CTA's slot, once per role: its lifetime ends; a `bar_init` of the role after it starts the next, change 33), `joined` (optional bool, change 44: every mbarrier event of the CTA's other roles happens before it) |
| `bar_init`                     | `bar`, `idx`, `count`                                                                                                                                                                                                                                                                                                                                                                                                                                                             |
| `arrive`                       | `bar`, `idx`, `n` (arrivals per issuing thread, default 1), `per_warp` (default false), `cta` (optional w=32 Expr: the slot's CTA, by rank; a remote arrive), `every` (optional bool, P1-2 and P1-3, changes 24 and 39: when its arrivals happen every thread of the role passed the role's events before it), `who` (optional `{warp, lane}` w=32 Exprs, P1-2 and P1-3, change 46: the one thread issuing each of its arrivals) |
| `commit_arrive`                | `bar`, `idx` (completion of the issuing role's prior async MMAs arrives once, asynchronously: some time after the event), `cta_mask` (optional w=32 Expr: arrives once on the slot of every CTA in the mask, bit r = rank r)                                                                                                                                                                                                                                                       |
| `expect_tx`                    | `bar`, `idx`, `bytes` (raises the expected transaction bytes; a negative count is an evaluation error; not an arrival: `mbarrier.arrive.expect_tx` is `expect_tx` then `arrive`, in the role that arrives for that phase), `cta` (optional)                                                                                                                                                                                                                                       |
| `wait`                         | `bar`, `idx`, `parity`, `cta` (optional: the frontend-made cluster barrier)                                                                                                                                                                                                                                                                                                                                                                                                       |
| `tma_load`                     | `desc`, `coords` [Expr], `bar`, `idx` (bytes = box product x elem_bytes), `cta_mask` (optional: a multicast load, its box lands in every CTA in the mask, each destination's bytes completing on its slot), `leader` (optional bool, default false: cta_group::2, each destination's bytes complete on the slot of the even CTA of its pair, rank with bit 0 cleared)                                                                                                                |
| `tma_gather4`                  | `desc`, `coords` = `[row0, row1, row2, row3, col]` [Expr], `bar`, `idx`. A rank-2 descriptor's box is one row; the source footprint consists of four independently clipped boxes with the same column. One transaction of four box sizes completes on the issuing CTA's slot. |
| `complete_tx`                  | `bar`, `idx`, `bytes`, `cta` (transaction bytes completing on the slot of CTA `cta`, asynchronously: a shared::cluster bulk copy or reduce, st.async or red.async into another CTA; reads and writes no global memory; a negative count is an evaluation error)                                                                                                                                                                                                                  |
| `tma_store` / `tma_reduce`     | `desc`, `coords` [Expr]; optional `issuer`; `tma_reduce`: optional `red` (change 51)
| `gload` / `gstore` / `gatomic` | `tensor`, `offsets` TExpr (element offsets), `mask` TExpr or null, `part` (`gstore` only, change 48: offsets in `part`-byte units of elements, a part store); `gatomic`: optional `red`; `gstore`, `gatomic`: optional `nondet`, `nondet_maybe`, `issuer` (change 51)
| `work`                         | `fields`: {name: Expr} (the work item the role is processing, e.g. batch, head, n-block; used for ownership in P0-1/P0-3)                                                                                                                                                                                                                                                                                                                                                         |
| `tmem` (P1)                    | `inst` (`ld`, `st`, `cp`, `mma`), `warp` (w=32 Expr: the issuing warp, whose lane quarter an ld/st must stay in), `rects` [{`use` (`data`, `d`, `a`, `sf`), `write` bool, `lane` w=32 Expr, `nlanes` (16, 32, 64 or 128), `col` w=32 Expr, `ncols` (1..512)}], optional `site` (the kernel line that reached a DSL helper), optional `cta_mask` (the CTAs whose TMEM it accesses; a cta_group::2 cp or mma). ld: data reads only; st, cp: data writes only; mma: one `d` write, at most one `a` read, zero or two `sf` reads, or (M = 64, change 30) four `d` writes and zero or four `a` reads, the lanes of each lane quarter it accesses. A role with a cp or mma has one warp; optional `maybe` (change 45, an ld or st only): true, or `"arm"` when its completing wait follows it in its arm: the access lies in an arm of a branch on data and may not run |
| `tmem_wait` (P1)               | `ld` bool: `tcgen05.wait::ld` (true) or `::st` of the whole role; completes the role's earlier ld (st); optional `maybe` true (change 45: in an arm of a branch on data; it completes only that arm's `"arm"` accesses) |
| `named_bar` (P1, P0-6)         | `id`, `count` (const Exprs; count a positive multiple of 32), `sync` bool: `bar.sync` or `bar.red` (true) or `bar.arrive` (false) of every thread of the role, each warp arriving with its 32 threads, on named barrier `id` (CuTe `nvvm.barrier`: id 0, count = the block's threads); `all` (optional bool, P0-6 KIR only, true only with `sync`): the instruction names no thread count, so threads that exit release it (PTX ISA `exit`) |
| `nb_open` (P0-6)               | `kind` (`lane`, `cond`, `loop`, `operand`, `dispatch`), `certain` bool, `why` string, `id`, `count` (const Exprs or null), `sync` bool: a named barrier instruction the barrier pass cannot count (references/specs.md "P0-6"): reached by the role under a condition its participants may not share (`lane`, `cond`, `loop`), with an id or count that is not a constant or that no set of warps meets (`operand`), or barrier 1 of a warp-specialize dispatch used otherwise (`dispatch`); reached and certain: a certain P0-6 violation, else P0-6 is undecided |
| `nb_rep` (P0-6)                | `begin` bool, `why` string, `key` (optional string, default empty): the begin (true) or end of a region that runs a number of times the model does not fix, the same in every warp of the role; begins and ends nest within one statement list; a non-empty key names the region of the role before warp splitting whose condition is uniform over that whole role (its split roles repeat it alike); Lean reads the key of a begin only (the P0-6 pass leaves an end's key without the `#<n>` its begin may get) |
| `bulk_store` (P1-2)            | `kind` (`tensor`, `tensor_reduce`, `bulk`, `bulk_reduce`), `warp` (w=32 Expr) and optional `lane` (w=32 Expr; absent: the elected lane of an `elect.sync` of the full warp): the issuing thread; `sym` (shared symbol) and `src` (Expr: byte offset in it) with `bytes` (positive int): the shared-memory bytes the store reads; optional `tmap` {`base` (global buffer), `addr` (Expr: byte offset)}: the 128-byte tensormap of an in-kernel descriptor it reads; optional `misses` (change 19): a non-empty list of runs {`lo`, `hi` (ints, `lo < hi`), `what` (string)} of bytes of `sym` written outside the P1-2 events that the source must not meet (P1-2 is undecided, U5, on an input where `[src, src + bytes)` meets one). Joins the issuing thread's open bulk async-group |
| `bulk_commit` (P1-2)           | (no field) `cp.async.bulk.commit_group` of the role (every issuing thread of the role's bulk stores executes it)                                                                                                                                                                                                                                                                                                                                                                   |
| `bulk_wait` (P1-2)             | `n` (non-negative int), `read` bool: `cp.async.bulk.wait_group{.read} n` of the role: completes the groups of all but the `n` most recent commits                                                                                                                                                                                                                                                                                                                                 |
| `smem_write` (P1-2)            | `sym`, `offsets` TExpr (byte offsets), `mask` null (change 15), `bytes` (positive int: bytes at each offset), `warp`, optional `lane` (as `bulk_store`'s), optional `sync` bool (a warp-synchronizing write of every lane of `warp`, no `lane`), optional `async` bool (the landing of an asynchronous copy issued here), optional `cta` (w=32 Expr: the rank of the CTA whose shared memory it writes, absent: the issuing CTA; a write into another CTA, or each landing of a multicast TMA load, the issuing CTA's included), optional `bar` and `idx` (both or neither, only with `async` and without `cta`: the mbarrier slot the copy completes its bytes on, in the issuing CTA or, with the optional bool `leader`, in its pair leader's (a cta_group::2 load, as `tma_load`'s `leader`); its load is the role's next transaction event on that slot, only `gload`s and other landings on that slot between (the messages of one Triton TMA block: in a P1 KIR the block's one `tma_load` follows the last, change 24); with `proxy` and without `leader` also with `cta`: the slot of CTA `cta`, P1-3 only, change 24), optional `proxy` (`"async"`, only with `async`, P1-3 only: an async-proxy landing, change 24), optional `misses` (only with `proxy`, as `bulk_store`'s: runs a landing without static bounds must not meet, P1-3 U5, change 24) |
| `tmap_write` (P1-2)            | `base` (global buffer), `addr` (Expr: byte offset), `warp` (w=32 Expr): the 128-byte tensormap written by every lane of `warp` in one warp-synchronizing instruction (`tensormap.cp_fenceproxy`)                                                                                                                                                                                                                                                                                 |
| `warp_sync` (P1-2)             | (no field) a full-warp `.sync` instruction of every lane of every warp of the role: `bar.warp.sync` or `elect.sync` with the full member mask, which no lane of a warp leaves before every lane of that warp executed it (change 20)                                                                                                                                                                                                                                             |
| `smem_read` (P1-3)             | `sym`, `offsets` TExpr (byte offsets), `bytes` (positive int: bytes at each offset), optional `mask` (null or a w=1 TExpr of the offsets' shape), optional `warp` and `lane` (as `smem_write`'s; `warp` absent: the reads of some threads of the role), optional `cta`: a generic-proxy read of shared memory (change 24) |
| `proxy_fence` (P1-3)           | optional `warp` and `lane` (absent: every thread of the role), optional `cluster` bool: a bi-directional `fence.proxy.async`, with no state space or `.shared::cluster` (`cluster`: orders the shared memory of every CTA of the cluster) or `.shared::cta` (its own CTA's) (change 24) |
| `handoff_put`                  | `chan` (string), `value` (w=32 Expr), optional `index` (w=32 Expr, default 0): the role's new value of element `index` of handoff channel `chan` (changes 17, 22); optional `cta` (w=32 Expr), `bar`, `idx` (all three or none): an asynchronous put into that element of the CTA of rank `cta`, landing on slot (`bar`, `idx`) there (change 36) |
| `handoff_get`                  | `chan` (string), `var` (string, bound at w=32), optional `index` (w=32 Expr, default 0): the value of element `index` of `chan` at the putter's arrive that this role's last wait pairs with (changes 17, 22) |
| `gsig`                         | `tensor` (a sync tensor), `index` (w=32/64 Expr: element offset), `value` (the word's width), `data_lo` (optional bool, 64-bit words): a store of `value` to the word (change 18) |
| `gwait`                        | `tensor` (a 64-bit sync tensor), `index`, `target` (w=32), optional `var` and `w` (32) together, optional `timeout` bool (the spin has a trap-on-timeout exit, taken to be never taken; for audit, IR.lean omits it): a take, which returns once the word's tag is `target` and binds `var` to the value half of that tag's store (change 18) |
| `gclaim`                       | `tensor`, `index`, `value` (the add), `var` and `w` (the word's width): a claim, `var` its old value (change 18) |
| `gtake` (P0-6 witness)         | `tensor`, `index`, `accept` (w=1 condition that reads `var`), `var` and `w` (the word's width): the value a spin on the word accepts, the one stored value (or 0) `accept` passes (change 23) |
| `gdirty` (P0-6 witness)        | `tensor`, `index`: a write of the word whose value the run does not fix (change 23) |
| `unknown` (P0-6 witness)       | `var`, `w` (1, 32 or 64), `why` (string): `var` is a value the run does not fix; a role that reads it stops (change 23) |
| `rput`                         | `chan` (string), `ord` (w=32/64 Expr: the slot), `field` (int >= 0), `value` (Expr): the role writes field `field` of slot `ord` of relay channel `chan` (change 18) |
| `ctr_init`                     | `ctr` (a declared counter): the issuing CTA's word of the counter is set to 0 (change 35) |
| `ctr_add`                      | `ctr`, `n` (w=32), optional `cta` (w=32: a rank of the cluster): an atomic add of `n` modulo 2^32 to the counter's word in that CTA (absent: the issuing CTA's) (change 35) |
| `ctr_wait`                     | `ctr`, `cmp` (`sle`, `slt`, `ule` or `ult`), `bound` (w=32): a spin that reads the issuing CTA's word of the counter until `word cmp bound` no longer holds (change 35) |
| `rget`                         | `chan`, `ord`, `field`, `var`, `w` (1, 32 or 64): `var` := that field of the slot, written by an earlier role of the CTA or earlier in this role (change 18) |

## Values (V KIR, change 52)

A V KIR (`values: true`) adds statements for the kernel's data: register values, their loads
and stores in global and shared memory, warp shuffles. Every value statement has a `loc`. A
value is a vector over the role's threads (T = 32 x `warps` lanes, lane l = thread l of the
role); every TExpr of a value statement or of a VExpr has shape [T] (offsets and masks per lane,
as the PTX translation's TLX/Triton convention); every `VExpr` evaluates to one value per lane.

| op | fields |
| --- | --- |
| `vlet` | `var`, `v` (VExpr): every lane's `var` := its value of `v` |
| `vload` | `space` (`"global"` or `"shared"`), `tensor` (global: element offsets in this tensor) or `sym` (shared: byte offsets in this symbol, the PTX translation's shared symbols), `offsets` (w=32 or 64 TExpr), `mask` (w=1 TExpr or null: every lane), `fmt` (the element's format), `var`, optional `other` (VExpr of format `fmt`: the value of the lanes outside the mask; absent: `var`'s value before, `undef` where it had none) |
| `vstore` | `space`, `tensor` or `sym`, `offsets`, `mask`, `v` (VExpr): each lane in the mask writes its value of `v` (the element's format is `v`'s) |
| `vred` | `space`, `tensor` or `sym`, `offsets`, `mask`, `o` (`add`, `min`, `max`), `v` (of a floating-point format or `s<w>` or `u<w>`: `min` and `max` read its signedness), optional `var`: each lane in the mask reduces its value of `v` into the element, atomically (`red`, `atom`); `var`, if present, receives the element's value before the lane's reduction, in `v`'s format |
| `vshfl` | `var`, `v`, `src` (w=32 TExpr: per lane, the source lane in its warp, 0..31 where `valid` holds), `valid` (w=1 TExpr or null: every lane): lane l takes `v` of lane 32 floor(l / 32) + `src`[l] where `valid` holds, else its own value of `v` (`shfl.sync` with the full member mask; a shuffle down or up leaves `valid` false where its source lane leaves the warp) |

Value variables are bound by `vlet`, `vload`, `vshfl` and a `vred`'s `var` and are readable as a
`let`'s are: after the binding in its block or an enclosing block (a name first bound inside a
branch or loop body is not readable after it); a binding of a visible value variable keeps its
format. No value variable is bound under the name of a visible integer variable (a param, a
`let`'s, a `for`'s or an event's), nor an integer variable under a visible value variable's: a
VExpr reads an integer only as `int` of a TExpr.

A global access names a global data tensor, not a sync tensor (only sync events access those,
change 18); `vstore` and `vred` write no `input` tensor (change 6), and a metadata tensor only
with `metadata_written` (change 41). A global element read by `vload` of a tensor no `vstore` or
`vred` of the KIR writes is the input's element: a symbol of its own, `tensor[offset]`, for the
value specs. A value in memory is whole bytes, and a global tensor's `elem_bytes` is the byte
width of the formats its value statements access it with.

`VExpr` is a JSON object tagged by `"x"`; every node has `fmt`: a floating-point format
(`f64`, `f32`, `tf32`, `f16`, `bf16`, `e4m3`, `e5m2`, `e2m3`, `e3m2`, `e2m1`, `ue8m0`,
`ue4m3`), bits `b<w>`, a signed `s<w>` or unsigned `u<w>` integer (1 <= w <= 64), or `pred`.
The width of a format is its register width in bits (`VFmt.width`: 64, 32 for `f32` and
`tf32`, 16, 8 for the 8-bit formats and the scale formats, 6 for `e2m3`/`e3m2`, 4 for `e2m1`,
w, 1 for `pred`).

| x | fields | value per lane |
| --- | --- | --- |
| `var` | `name` | the value variable's value (`fmt` its format) |
| `const` | `bits` | the constant whose bits (an integer, 0 <= bits < 2^width) are given, in every lane |
| `int` | `t` (TExpr) | the lane's integer value of `t` (signed, 0 or 1 for w=1, as KIR reads integers) as `fmt` bits (two's complement, the low width bits): an integer the input fixes |
| `op` | `o`, `args`, `rnd` (`rn`, `rz`, `rm` or `rp`: required, optional or absent by the instruction, "Rounding" below), `ftz`, `sat` (`add`, `sub`, `mul` and `fma` only), `contract` (bools, default false) | a floating-point instruction on operands of the floating-point format `fmt`: `add`, `sub`, `mul`, `fma`, `div`, `sqrt`, `rcp` (IEEE, one rounding), `min`, `max`, `min_nan`, `max_nan` (the `.NaN` forms), `abs`, `neg`, `copysign`, and the approximate `ex2_approx`, `lg2_approx`, `rcp_approx`, `rsqrt_approx`, `sqrt_approx`, `tanh_approx`, `sin_approx`, `cos_approx`, `div_approx`, `div_full`; `contract`: a `mul`, `add` or `sub` without a rounding modifier in the PTX (so without `rnd`), which ptxas may fuse into an `fma` |
| `cvt` | `a`, `rnd` (required, optional or absent by the conversion, "Rounding" below), optional `sat` (`"sat"` or `"satfinite"`), optional `relu` (bool) | `a` (of its own format) converted to `fmt`, neither of them `b<w>` or `pred`; `rnd` on a conversion to an integer format or between equal floating-point formats rounds to an integral value (PTX `.rni`, `.rzi`, `.rmi`, `.rpi`; `cvt.rmi.f32.f32` is a floor) |
| `cmp` | `o`, `a`, optional `b` | `fmt` `pred`: `a o b` for `o` in `eq`, `ne`, `lt`, `le`, `gt`, `ge` (ordered: false if an operand is NaN), `equ`, `neu`, `ltu`, `leu`, `gtu`, `geu` (unordered: true if one is), `num` (no operand NaN), `nan` (some operand NaN), on operands of one floating-point format; without `b` only `num`/`nan` (a test of `a`) |
| `sel` | `c` (`pred`), `a`, `b` | `a` where `c` holds, else `b` |
| `bits` | `a` | `a`'s bits read as `fmt` (same width) |
| `iop` | `o`, `args` | an integer instruction on values of the format `fmt`, modulo 2^width: `b<w>`, `s<w>` or `u<w>`, or `pred` for `and`, `or`, `xor` and `not`; `add`, `sub`, `mul`, `mulhi`, `mulhi_u` (the high half of the double-width product, signed or unsigned), `and`, `or`, `xor`, `not`, `shl`, `lshr`, `ashr`, `smin`, `smax`, `umin`, `umax` |
| `pack` | `parts` | the parts' bits concatenated, the first part lowest (width = the parts' widths' sum) |
| `extract` | `a`, `lo` | bits [lo, lo + width) of `a` |
| `undef` | | a value the program never defined (an unwritten register, shared or tensor memory) |

Operand counts: `fma` 3; `add`, `sub`, `mul`, `div`, `min`, `max`, `min_nan`, `max_nan`,
`copysign`, `div_approx`, `div_full` 2; the other `op`s 1; `iop` `not` 1, the others 2.

Rounding (`rnd`), as PTX requires its rounding modifiers, so that every value has one
definite rounding:

- `op`: `fma`, `div`, `sqrt` and `rcp` need `rnd` (PTX has no default for them); `add`, `sub`
  and `mul` may have one (absent: `rn`, PTX's default, and with `contract` ptxas may fuse the
  instruction into an `fma`); the other `op`s (`min` to `copysign`, and the approximate ones)
  have none. No `op` rounds `rna` (PTX has `.rna` only on `cvt`).
- `cvt` needs `rnd` where the conversion may round: from a floating-point format to an integer
  format, from an integer format to a floating-point format, and between two different
  floating-point formats, but for the exact widenings (`f16` or `bf16` to `f32` or `f64`, `f32`
  to `f64`), which take none. A conversion from or to `tf32` or an 8-, 6- or 4-bit format needs
  `rnd` also where it is exact, as PTX requires the modifier there (`cvt.rn.f16x2.e4m3x2`). A
  conversion between integer formats takes none (it truncates or extends, or with `sat`
  clamps). Between equal
  floating-point formats `rnd` is optional: absent, the value itself, with `sat` and `relu`;
  present, the value rounded to an integral value. A rounding to an integral value (to an
  integer format, or between equal formats: PTX `.rni`, `.rzi`, `.rmi`, `.rpi`) is `rn`, `rz`,
  `rm` or `rp`.

`frontend/kir.py` checks the fields, the formats (`op` and `iop` operands of format `fmt`,
`cmp` operands of one floating-point format, a `pred` `sel` condition and `sel` arms of `fmt`,
`bits` of the same width, `pack` parts of `fmt`'s width, `extract` inside its operand, `const`
bits inside the width, `cvt` and `vred` formats, `other` of the load's format, memory formats),
the counts, the rounding modes, `sat` and `contract` as above, the TExpr shapes and widths, the
tensors and symbols the statements access, and the value variables' bindings and names.

Two instructions mean what PTX's mean (PTX ISA 9.5), where their names say too little:

- `copysign` takes the sign from its first operand and every other bit from its second: it is
  `args[1]` with the sign bit of `args[0]`, PTX's `copysign d, a, b` ("copy sign bit of `a`
  into value of `b`") with the operands in PTX's order. C's `copysign(x, y)`, the magnitude of
  `x` with the sign of `y`, is `copysign` of `[y, x]`.
- A `vred` is PTX's `red` (with `var`, `atom`). Its `add` of floating-point values rounds to
  nearest even. Of `f32` it is `red.add.f32` without `.noftz`: on `global` memory it flushes
  subnormal inputs and results to sign-preserving zero, on `shared` memory it keeps them. Of
  `f64` (`.noftz` by default), `f16` and `bf16` (PTX requires `.noftz` there) it keeps them. Its
  `min` and `max` of floating-point values are the `op`s `min` and `max` (not the `.NaN` forms),
  performed atomically, keeping subnormals (PTX has them on `f16` and `bf16` elements, with
  `.noftz`, and on no other floating-point format). Of integers, `add` wraps modulo
  2^width, `min` and `max` compare signed for `s<w>` and unsigned for `u<w>`.

V KIR cannot express yet: `.ftz` on `cvt` and on `cmp` (`setp`); unary tests other than `num`
and `nan` (`testp.finite`, `.infinite`, `.normal`, `.subnormal`); comparisons of integer
values (a `setp` on `s<w>`, `u<w>` or `b<w>` data); `.relu` on an `op` (`fma.rn.relu` of
`bf16` and `f16`); stochastic rounding (`cvt.rs`); the format `ue5m3`; an `f32` reduction that
keeps subnormals on global memory (`red.add.noftz.f32`, `atom.add.noftz.f32`, PTX ISA 9.4). A
translation refuses an instruction it cannot express rather than approximate it.

## Inputs

```json
{
  "name": "partial_tiles",
  "params": {"N_CTX": 300},
  "grid": [4, 1, 1],
  "metadata": {"cu_seqlens_k": [0, 128, 300]},
  "flags": {"FULL_TILES": false},
  "shapes": {"k": [300, 2, 128]},
  "intended_writes": {"dk": "all_rows_of_segments"}
}
```

- Each input is one concrete run. `name` and `params` (every kernel param,
  signed values of its width, i1 as 0/1; a float argument's bits: `params` above) are
  required. `grid` overrides the grid Exprs,
  `shapes` the tensor shape Exprs; `metadata` gives the contents of every
  metadata tensor as a flat buffer (element (i0, i1, ...) is
  `contents[i0*strides[0] + i1*strides[1] + ...]`).
- `flags` are the host-selected constexprs for that input (the frontend compiles
  one KIR per distinct flag set and pairs it with the inputs that select it).
- `case.elision_flags` (optional, distinct names): the flags that select a
  mask-elided fast path, e.g. `FULL_TILES` or `EVEN_N` (a variant without masks
  or tail handling). An input is elided if its `flags` set one of them to `true`
  (a flag an input does not name is not set); P0-5 then requires P0-1 and P0-3
  of it and reports their violations and notes in their place. The case file
  names them (the frontends check that they are flags of the variant); nothing
  infers them from the IR.
- `capacity` (optional, change 18): `{"ctas": int, "clusters": int (optional)}`, how
  many CTAs (and clusters) of the launch can be resident at once (the occupancy of the
  variant on the target). P0-7 needs it when a take needs a store of another CTA.
- `sync_groups` (optional, change 18): lists of linear CTA indices that synchronize outside
  the model (the teams of a protocol region): the claims' turns must agree with it
  (specs.md "P0-7", `claimTurnsFeasible`).
- `intended_writes` names, per output tensor, the region P0-3 expects to be
  covered exactly once: `all_rows_of_segments` (every row of every segment, all
  columns), `all`, an explicit list of row ranges, or `unchecked` (explicit
  opt-out: P0-3 reports a note and checks nothing for the tensor). Every output
  tensor must be named; a missing one fails P0-3. Rows are not clipped to the
  tensor's row extent (`frontend/kir.py` checks a listed range only for
  `0 <= lo <= hi`): rows past it name elements outside the tensor, which P0-3
  reports as never written.
