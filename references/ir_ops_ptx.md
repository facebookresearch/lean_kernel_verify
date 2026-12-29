# PTX op table (the PTX translation)

One meaning per PTX instruction, identical for every kernel and for both families
(TLX/Triton and CuTe DSL). It is the op table of the PTX translation (the default of
both families; `frontend_ptx.md`), where it takes the place of the
IR op tables `ir_ops.md` and `ir_ops_cute.md` (trust base item 2, `design.md`). The rows
follow the PTX ISA (sections named, not table numbers); the only compiler behavior they
encode is how ptxas issues a TMA or bulk copy that several lanes of a warp execute
("Issuing threads", measured on hardware, gated by compiler version and target). Two
more trust items are not ISA facts: the Triton warp-specialize dispatch protocol
(`frontend_ptx.md`, "Threads and roles") and the cta_group::2 peer-bit address pattern
("Thread barriers and clusters" below). How the translator around the table works
(control flow, roles, slicing, assembly per family): `frontend_ptx.md`.

Executable form: `frontend/ptx/ops.py` (normalization and classes), `interp.py` (values,
collectives, special registers), `mem.py` (global memory, parameters, mbarriers),
`tma.py` (TMA, bulk copies, tensormaps), `sync.py` (tcgen05 in P0, CLC), `cluster.py`
(cluster scope), `tmem.py` (the P1 pass, P1-1 events), `bulk.py` (its P1-2 events, and
P1-3's writes, landings and stores) and `proxy.py` (P1-3's reads and proxy fences); keep
them in sync with this file.
`python3 -I frontend/ptx/coverage.py PTX...` classifies every instruction of PTX files and
lists the mnemonics without a row.

## Normalization

The spellings of LLVM (Triton), NVVM 20 (CuTe DSL 4.4.2) and NVVM 23 (4.6.1) meet on one
mnemonic: integer and bit types (`.b32`, `.u64`, `.pred`, `.b128`), vector widths
(`.v4`), repetition counts (`.x16`), cache hints (`.L2::cache_hint`) and spelled-out
defaults (`bra.uni`, the `.tile` load mode, setp's comparison) are dropped; an
arithmetic, comparison, move or conversion op on any floating-point type is `<op>.f`;
`.shared::cta` is `.shared`, `.param::entry` is `.param`; mbarrier's default
`.sem.scope` is dropped (`.release.cta` for arrive, `.acquire.cta` for
try_wait/test_wait, `.relaxed.cta` for expect_tx/complete_tx), and so is
`bar`/`barrier`'s optional `.cta` (it does not change the instruction); tcgen05.mma's
`.scale_vec::1X/2X/4X` is `.block32/.block32/.block16` and its
`.collector::a::{fill,use,lastuse,discard}` is dropped (the row below); `ld`, `st`, `atom` and `red`
drop memory ordering and scope (`.weak .relaxed .acquire .release .acq_rel .volatile`,
`.cta .cluster .gpu .sys`: the model has no weak memory, as the fence rows; but a strong
or `.cv` load's value is Data, "Global memory"), cache operators (`.ca .cg .cs .lu .cv
.nc .wb .wt`: hints) and `.noftz`, and put the state space first. So
`mbarrier.arrive.release.cta.shared::cta.b64`, `mbarrier.arrive.shared.b64` and
`mbarrier.arrive.shared::cta.b64` are all `mbarrier.arrive.shared` (an arrive's
`.release.cluster` and a wait's `.acquire.cluster`, at least the defaults' ordering, too:
the model takes every arrive as a release and every completed wait as an acquire;
`.relaxed` stays apart and is refused), and
`red.relaxed.gpu.global.add.s32` and `red.global.gpu.relaxed.add.s32` are
`red.global.add`.

## Classes

Every normalized mnemonic has exactly one class. A mnemonic without a row is an `error`
(`no op table row for ...`: the table grows by deciding a row, never by a default):

* **event**: becomes KIR events or feeds an event model (below);
* **value**: an integer value the translator evaluates exactly;
* **control**: `bra` (guarded: the branch of an if or loop), `brx.idx` (the Triton
  warp-specialize dispatch, or a switch: rewritten into a compare chain whose index must
  be provably in range, `frontend_ptx.md` "Control flow"), `ret` (exactly one per
  kernel; `cfg.py` also takes an `exit` as it, but `exit` has no row, so the PTX write
  set of such a kernel, `translate.writes`, is unknown: the stale-data checks of a
  refused CuTe variant then take every tensor it may address as written, and P0-6 reads
  no weak global load as uniform or as metadata);
* **drop**: no P0 event (the P1-2 pass reads some, "TMA and bulk copies"); its results
  are Data (exceptions: "Drop and refuse"), and Data that reaches a root (an event
  operand, a branch condition, an address, a predicate, a barrier field, a work anchor)
  is the slice soundness refusal naming its origin, so a wrong drop cannot hide an event;
* **refuse**: the variant is refused (a gap) with the row's reason.

Notation. `mask` is the per-thread condition of the enclosing thread-varying branches
and of the instruction's own `@p` guard; its thread-uniform part becomes a KIR `if`
around the event. Its parts are its conjuncts: the operands of its `and`s and, by De
Morgan, the negated operands of a negated `or` with no elect symbol (`not(a | b)` =
`not a & not b`, the mask LLVM's `@p bra` past the body of `if (a && b)` leaves with
`p = or.pred(!a, !b)`); any other condition is one part (`interp._conjuncts`). An instruction's issuing threads are the threads of the role with
`mask` true. LANE, WARP and the elect symbols (true on the lane an `elect.sync` picks)
are the thread model (`frontend_ptx.md`, "Threads and roles"). Per issuing thread means:
one event if one thread issues it; else, for a global access, the TLX family emits one
event whose offsets range over the issuing threads, and the CuTe family a KIR `for` over
the role's threads with the thread's mask as an `if` (`frontend_ptx.md`, "Family
conventions"); any other event is that thread loop in both families (an mbarrier event
whose operands are uniform: a `for` over its statically known issuers).

## Values

| Instruction | Value |
|---|---|
| `add sub mul.lo div rem min max neg abs and or xor not shl shr` | KIR `bin` (div/rem `sdiv/udiv/srem/urem` by type, shr `ashr/lshr`, abs a `select`); a divisor under a mask is replaced where the mask is false |
| `mad.lo`, `mul.wide`, `mad.wide`, `mul.hi`, `mad.hi` | mul + add; ext + mul (+ add); mul.hi: 32-bit operands the 64-bit product, `lshr 32`, trunc; 16-bit the product at 64 bits shifted; 64-bit (KIR has no i128) `(x << k) udiv d` where that is provably the same (LLVM's division by a constant: x's interval known and nonnegative, m constant), else an exact product of 16-bit limbs (a large tree) |
| `max.relu`, `min.relu` (signed), `bfind{.shiftamt}`, `dp2a.{lo,hi}`, `add.sat`, `sub.sat` (`.s32`), `mul24.{lo,hi}`, `sad` | exact expansions (ISA: Integer Arithmetic Instructions); `.sat` clamps the exact sum, `mul24` multiplies the low 24 bits (sign-extended by `.s32`) |
| `add sub min max{.relu}` on `.s16x2`/`.u16x2` | per 16-bit lane, wrapping within the lane, the lanes repacked |
| `add.cc`, `addc{.cc}`, `mad.{lo,hi}.cc`, `madc.{lo,hi}{.cc}` | the sum with the carry flag CC.CF, exact within a basic block: a flag not written earlier in the block is Data; refused under a predicate |
| `sub.cc`, `subc{.cc}` | `a - (b + CC.CF)` (CC.CF read by `subc`), `.cc` writing the borrow out (`b + CC.CF > a`) to CC.CF; the flag as for `add.cc` |
| `popc clz brev bfe bfi prmt lop3 shf.{l,r}.{wrap,clamp}` | exact expansions; bfe/bfi positions, lop3 truth table and shf amount must be constants (else refused); prmt's selector may be a runtime value (each result byte picked from `{b, a}` by its nibble of the selector); `prmt.{f4e,b4e,rc8,ecl,ecr,rc16}`: the mode's byte selection for `c & 3` (a runtime c is a select over the four) |
| `setp` (with `.and/.or/.xor`), `selp`, `mov`, `cvt` (integer), `cvt.sat` (integer), `cvta.global` | `cmp` (and the combine), `select`, copy, `ext`/`trunc` (`.sat`: clamped to the destination type's range; rounding integer cvt: refused; a destination register wider than the type gets the value extended by the type's signedness, as ptxas does for `cvt.s8.s32`), identity |
| `set.CmpOp{.BoolOp}.dtype.stype` with an integer dtype | `select(cmp, all ones, 0)` at the dtype's width, the comparison at the source type (and the combine, as `setp`); a float dtype or source: Data |
| `cvta.shared{::cluster}`, `cvta.to.shared{::cluster}`, `cvta.local`, `cvta.to.local` | between a window address and the generic address of the same bytes (the offset kept); of any other value, Data ("Global memory") |
| 8- and 16-bit integers | their zero-extended i32 (signed ops on the sign extension) |
| `ld.param` | a kernel parameter: a scalar is the KIR param of the parameter (or struct field) at its width, extended by the load type; a pointer is its tensor's base address (`frontend_ptx.md`, "Memory"); the bytes of a descriptor parameter: refused. Through a register: the address must be a select (nested) of parameter addresses plus constants whose conditions depend on no thread index (no lane, warp or `elect.sync` value; LLVM merging `if c: f(a) else: f(b)`), read as the select of the values; any other computed address: an error (`ld.param from a computed address`) |
| `cvta.param` | the address of a descriptor parameter (only TMA instructions may use it) |
| `%tid.x`, `%tid.y/z`, `%ntid` | `32*WARP + LANE`, 0 (the block must be (32k, 1, 1)), the launch's block |
| `%laneid`, `%lanemask_{eq,lt,le,gt,ge}` | LANE and its masks |
| `%ctaid`, `%nctaid` | `pid`, `nprog` |
| `%cluster_ctarank`, `%cluster_nctarank`, `%clusterid`, `%nclusterid`, `%cluster_ctaid`, `%cluster_nctaid`, `%is_explicit_cluster` | from the LaunchRecord's cluster dims c: `x % cx + (y % cy) cx + (z % cz) cx cy` over `pid`, its product, `pid / c`, `nprog / c`, `pid % c`, `c`, `c != (1, 1, 1)` |
| `%warpid` | refused (ISA: it may change during execution) |
| other special registers (`%clock`, ...) | Data (`%clock*`, `%globaltimer*`, `%smid`, `%gridid`, `%pm*`: also nondeterministic sources of the nondet pass, `frontend_ptx.md` "Determinism facts") |
| `elect.sync d\|p, -1` | p: a fresh elect symbol (one lane of each warp, which one the ISA does not say); d: Data; in the P1-2 pass also a `warp_sync` ("TMA and bulk copies", P1-2) |
| `shfl.sync.{idx,up,down,bfly} d\|p, a, b, c, -1` | lane l gets `a` at source lane j(l) with the ISA's rule (`bval = b[4:0]`, `segmask = c[12:8]`, minLane/maxLane), its own `a` where j(l) is out of range, p telling which: a table over the lanes |
| `vote.sync.{ballot,any,all,uni} d, p, -1` | from p at each lane; on Data, a value uniform per warp (a branch on it keeps each warp together) |
| `redux.sync.{add,min,max,and,or,xor} d, a, -1` (integer) | every lane gets the op over the 32 lanes' a (from a at each lane, as vote.sync); on Data, a value uniform per warp; on floats: drop |
| `barrier.red.{and,or,popc}`, `bar.red.*` `d, id{, count}, p` | a `bar.sync` ("Thread barriers and clusters") whose d is the and, or or count of p over its threads: exact when they are the role's threads and all of the block's, every one executing it; else Data uniform per warp |
| `mapa.shared::cluster d, a, r` | the shared address `a` in the CTA of rank r ("Thread barriers and clusters") |

The full-mask collectives (`elect/shfl/vote/redux.sync` with member mask -1; another
mask is refused) need every lane of each executing warp active (undefined in PTX otherwise):
refused when that is statically false; asserted per warp in the KIR (a FAIL on the input
where it does not hold) when it depends on runtime values. An event under an elect symbol
must have lane-independent operands and no other lane-dependent conjunct in its mask; a
value that depends on which lane `elect.sync` picks is never taken as uniform, and is
refused where an event or a per-thread slot needs it.

## Global memory

| Instruction | KIR | Rule |
|---|---|---|
| `ld.global`, generic `ld` on a global address | `gload(T, offsets, mask)` per issuing thread | `.v2/.v4`: consecutive elements (a `range`). An integer load of an element of its own width (8, 16, 32 or 64 bits) also yields the value `load(T, [index])` (8 and 16 bits: its low bits, `trunc(load(T, [index]) at i32, w)`, which the destination register gets zero- or sign-extended as the load type says): T becomes metadata if the value reaches a root; where the mask is false the index is 0 and the register keeps its old value. A strong load (`.volatile`, `.relaxed.<scope>`, `.acquire.<scope>`) or a `.cv` one yields Data instead (below) |
| `st.global`, generic `st` on a global address | `gstore` per issuing thread | the stored value is data |
| `atom.global.{add,min,max,inc,dec,and,or,xor,exch,cas}`, `red.global.*`, generic `atom`/`red` on a global address, `red.async.global.add` | `gatomic` per issuing thread, of the vector's elements, with `red` `<op>.<type>` from the opcode for a case with `determinism` (kir.md change 51) | `atom.exch` is a `gstore`; atom results are Data; red.async names no mbarrier (no completion to model) |
| `cp.async.{ca,cg}.shared.global [d], [s], n{, src-size \| ignore-src}` | `gload` of n bytes at s per issuing thread | constant n; a src-size of 0 (or a true ignore-src) reads nothing, any other src-size must be n (a KIR assert); commit/wait groups are drops |
| `discard.global.L2 [a], 128` | refused | a weak write of an indeterminate value to the 128-byte line (ISA: discard): its model would need the line's bounds in its tensor and a role for the tensor whose bytes it destroys (a scratch buffer) |
| generic `ld`/`st`/`atom`/`red` on a shared address, `atom.shared.*`, `red.shared.*` (`.shared::cta` too), `red.shared::cluster.*` (the shared memory of the CTA its address names: through a mapa address another CTA's) | none | Data (refused, if it writes, in a TLX kernel with a switch-loop dispatch: its state bytes are checked against `st.shared` only; a direct dispatch has none); through `ld`/`st`/`atom`/`red.global` or `red.async`: an error (the hardware faults) |
| `ld.local`/`st.local`, generic `ld`/`st` on a local address | none | the thread's own local memory (LLVM's `__local_depot`): a store must stay inside its variable (a KIR assert per thread); a load is the value the same thread stored at the same constant offset and width earlier in the basic block, unpredicated, else Data |

An address is a tensor's base (a pointer parameter, or a pointer field of a struct
parameter, named by the host adapter) plus a byte offset, through adds, subtracts, a
select of two offsets of one base and per-lane tables of one base; a select between two
tensors takes the arm the role's condition picks (CuTe: a condition uniform per warp
splits the role); where that condition is not known, one value in the role (e.g. it
depends on the program id or a parameter) or one per thread (nested selects: exclusive
arms, in order), an `ld`, `st`, `atom` or `red` becomes one access per tensor, each masked
by its arm's condition (a load's value: each thread's own arm's, through a select; a
`cp.async` or bulk copy through it, or a generic access through a select between a shared
and a global address, is refused). Any other address is
refused. The element offset is the byte offset
divided by the element size, which must be provably exact (known trailing zeros, also of
loop-carried and if-merged variables and lane-table entries, and those of a value shifted
right by a constant above the shift, LLVM's `(sext(i) << 32) >> 31` for `2 i`;
factorization), else the access is refused (a sub-element access). A generic address is
made only by `cvta` (shared and local memory; a global one is its own generic address).
Ordering, scope and `.volatile` change no event (Normalization). A weak integer load of
global memory (no ordering, `.weak`, a cache operator but `.cv`, `.nc` among them) is a
metadata read of the input's recorded contents; a strong one (`.volatile`, `.relaxed`,
`.acquire`, through a global or a generic address), or one through `.cv` (cached lines
are stale: fetch again), reads what another thread may write while the kernel runs, so
its value is Data: refused where it reaches an address, a bound or a branch, as any data
value.

## mbarriers

| Instruction | KIR | Issuing |
|---|---|---|
| `mbarrier.init.shared [a], n` | `bar_init(bar(a), n)` | once per role; n a host value |
| `mbarrier.arrive.shared [a]{, n}` | `arrive(bar(a))` | per issuing thread, counted (below); n a positive constant |
| `mbarrier.arrive.expect_tx.shared [a], b` | `expect_tx(bar(a), b)` + `arrive(bar(a))` | as arrive |
| `mbarrier.expect_tx.shared [a], b` | `expect_tx(bar(a), b)` | per issuing thread |
| the wait pseudo-instruction | `wait(bar(a), parity)` | once per role |
| `mbarrier.arrive(.expect_tx).shared::cluster`, `mbarrier.complete_tx` | "Thread barriers and clusters" | |
| `mbarrier.try_wait.parity` as a peek | none (its result false) | `frontend_ptx.md`, "Control flow": the wait it may skip runs, under an assume |
| `mbarrier.try_wait`, `mbarrier.test_wait` (any other use) | refused | they may return false spuriously; only the whole loop waits |
| `mbarrier.inval.shared [a]` | `inval` (kir.md changes 26, 33); in the P0 pass the events of the private synchronous cycle it ends are removed instead | below; a dynamic slot or a runtime condition: refused |
| `mbarrier.arrive.relaxed`, `cp.async.mbarrier.arrive.noinc` | refused | not modeled |

`bar(a)`: `a` must peel to a shared symbol plus a byte offset that is the same for every
thread of the role (CuTe: one uniform per warp splits the role); its array and index:
`frontend_ptx.md`, "mbarriers". An `mbarrier.init` whose address varies over its issuing
threads, each initializing its own slot (TLX: `@(t < 4) mbarrier.init [base + 8 t], 65`),
is one init per issuing thread's slot, when the issuing threads follow from the thread
index alone and no two of them name one slot (`Translator._inits_per_thread`). The wait
pseudo-instruction is a loop that is exactly
`L: mbarrier.try_wait.parity p, [a], ph{, hint}; @!p bra L` or
`L: ...; @p bra D; bra L; D:` (inline asm, also inside an MMA asm block), or Triton's
`L: try_wait p, ...; selp.u32 r, 1, 0, p; setp.eq.b32 q, r, 0; @q bra L` (the predicate
through an integer, any polarity: `regions._wait_through_flags`), with p (and r, q) read
nowhere else: try_wait may return false spuriously, so only the whole loop is a blocking
wait (ISA mbarrier.test_wait / mbarrier.try_wait). Arrivals: TLX `threads_per_issue` is
1 and an arrive's `n` is the issuing threads times the count; CuTe `threads_per_issue`
is the gcd of the role's arrive counts (in a P1 pass of their issuing threads:
`frontend_ptx.md`, "Family conventions") and `n` the count over it.

`mbarrier.inval` of a constant slot with no runtime condition is an `inval` event (kir.md
change 26), which Lean decides (P0-4 and the evaluation: a TMA load's cycle, Triton's
pipelined `tl.dot` loops waiting for their last MMAs after the loop, a barrier used after
its inval), `joined` (change 44) where the warp-specialize default invalidates after every
worker's last fork barrier (`frontend_ptx.md`, "Invalidation"); a `bar_init` of its role
after it starts the slot's next lifetime, a barrier of its own (kir.md change 33: Triton's
pipelined loops inside a persistent loop initialize and invalidate their barriers once per
instance); a dynamic slot or a runtime condition is refused. The P0 pass elides a private synchronous cycle of its role on a constant slot
instead (TLX's `tlx.async_dot` without mBarriers: `init(n); tcgen05.commit; wait(parity 0);
inval` in each iteration): since the slot's last init, of a constant count n, arrivals of the
issuing CTA (arrive, commit_arrive, each issued once or by statically known threads)
adding up to exactly n, then one wait of parity 0, all of them and the inval in one KIR
statement list (no branch or loop between them, a counted loop included); any other event on
that slot in the kernel is then refused. The P1 pass keeps the cycle, whose commit and wait
order the role's tcgen05 ops (P1-1).

## TMA and bulk copies

| Instruction | KIR (TLX / CuTe) |
|---|---|
| `cp.async.bulk.tensor.{1-5}d.shared{::cluster}.global.mbarrier::complete_tx::bytes{.multicast::cluster}{.cta_group::2} [dst], [tmap, {c}], [mbar]` (the two modifiers in either order: TLX writes `.cta_group::2.multicast::cluster`) | `tma_load(desc, coords, bar)` / plus the footprint `gload` on the base tensor; through a TLX in-kernel descriptor: the footprint `gload` on its base plus `tma_load` of the box descriptor `box_<eb>B_<dims>` at coordinates 0 (`frontend_ptx.md`, "TMA descriptors"); through a pointer parameter holding a host-encoded tensormap: `tma_load` of the host descriptor named after the parameter (stores and reduces through one: refused) |
| `cp.async.bulk.tensor.{1-5}d.global.shared.bulk_group [tmap, {c}], [src]` | `tma_store` / footprint `gstore` |
| `cp.reduce.async.bulk.tensor.{1-5}d.global.shared.<op>.bulk_group` | `tma_reduce` / footprint `gatomic` |
| `cp.async.bulk.shared{::cluster}.global.mbarrier::complete_tx::bytes [dst], [g], n, [mbar]` | `gload` of the n bytes + `tma_load` of the 1-D descriptor `bulk_<T>_<n>` on mbar |
| `cp.async.bulk.global.shared.bulk_group [g], [src], n` | `gstore` of the n bytes |
| `cp.reduce.async.bulk.global.shared.bulk_group.<op> [g], [src], n` | `gatomic` of the n bytes (`.add.noftz` on f16/bf16 too: still an add) |
| `cp{.reduce}.async.bulk.shared::cluster.shared.mbarrier::complete_tx::bytes{.<op>}` | `complete_tx` in another CTA ("Thread barriers and clusters") |
| 2-D `cp.async.bulk.tensor...tile::gather4` into the issuing CTA | `tma_gather4` with `[row0, row1, row2, row3, col]` from PTX `{col, row0, row1, row2, row3}`. One 512-byte completion and, in P1, a 512-byte landing for a Triton FP16/BF16 `[1, 64]` host box with ordinary 128-byte swizzle. Requires at most one issuing lane per warp. |
| multicast bulk g2s, im2col / scatter4, other gather4 forms | refused |
| `tensormap.replace.*.shared`, `tensormap.cp_fenceproxy` | an in-kernel descriptor (`frontend_ptx.md`, "TMA descriptors") |
| `tensormap.replace.*.global` | refused (a descriptor edited in global memory: its other fields are not known) |
| `prefetch.tensormap`, commit/wait groups | drop (P1-2: `bulk_commit`, `bulk_wait`, below) |
| `cp.async.bulk.prefetch.tensor.<d>d.L2.global` | drop (a tile prefetched into L2: no effect on any spec) |
| `cp.async.bulk.prefetch.L2.global [g], n` | drop (n bytes of global memory prefetched into L2: no effect on any spec) |

Descriptors, coordinates and footprints: `frontend_ptx.md`, "TMA descriptors" (a tensor
copy through a select of descriptor parameters: each arm's events under its condition).
PTX lists coordinates innermost first. A footprint is exactly the elements the copy moves:
element `off + sum (c + i) * stride` for each box index i, masked to `0 <= c + i < extent`
in every dim (TMA clips there). Transaction bytes: the box times the element bytes,
out-of-bounds fill included, completing on the mbarrier.

**Issuing threads.** A copy executes on the threads the PTX's own predicates, branches and
`elect.sync` admit. One that at most one lane of each warp executes (statically: under
`elect.sync`, a lane test) is issued once per executing thread. One that several lanes of
a warp may execute is issued the way ptxas lowers it, measured on sm_100a and sm_103a
hardware (a GB200, a GB300) for every compiler the families use
(`tests/ptx/test_gpu_tma_issue.py`: 12.8.93, sm_100a only, 12.9.83 = CuTe DSL 4.4.2's
embedded compiler, 13.0.88, 13.3.27 = DSL 4.6.1's, 13.3.33 = Triton's ptxas, 13.4.92 =
CUDA 13.4's), which all issue them alike where measured:

* TMA load and bulk g2s: once per executing lane, with that lane's operands, also where
  the lanes' operands are equal (an elect loop issues each lane's copy); the lanes'
  transaction bytes add up.
* TMA reduce and bulk reduce: once per executing lane (every add lands once per lane).
* TMA store: in each warp, once per distinct run-time value of (descriptor address,
  coordinates, shared source address) among the executing lanes, by the lowest lane
  holding it (ptxas's waterfall loop: one `UTMASTG` for warp-uniform operands).
* Bulk s2g: the same, keyed on (global destination, shared source).

The L2 cache-policy operand is never part of a key. Gates: such a copy is translated only
if the variant's compiler is in `tma.ISSUE_PTXAS` (CuTe: the version its cubin's
`.note.nv.tkinfo` records; TLX: the `ptxas --version` the dump records in each
LaunchRecord, refused for a dump without it) and the PTX target in `tma.ISSUE_TARGETS`
(sm_100 and sm_103, measured on a GB200 and a GB300), or, for a compiler measured on
some of them only, in its `tma.ISSUE_ONLY` entry (none: 13.4.92 was measured on both), else
it is refused:
another compiler, or the same one on another target, may lower it otherwise. A new compiler
release needs that test run and its version added. The mbarrier of a multi-lane load must be the same for every lane. Not measured,
so translated only where at most one lane of each warp executes them: multicast and
cta_group::2 TMA loads and shared::cluster bulk copies and reduces.

**Packed sub-byte formats** (CUtensorMap `16U4_ALIGN8B`, `16U4_ALIGN16B`,
`16U6_ALIGN16B`; measured on GB200 and GB300, `tests/ptx/test_gpu_tma_subbyte.py`): the
KIR descriptor counts dim 0 in bytes (its extent, box and stride; a coordinate is converted,
with an assert that it is byte aligned), and the transaction bytes are the packed global
bytes, also for the two 16-byte-aligned formats whose shared-memory copy is wider, into
each CTA of a multicast and twice on the pair leader's mbarrier with cta_group::2. The
hardware traps on a dim-0 coordinate that is not a multiple of 32 elements
(16U4_ALIGN8B) or 128 (the 16-byte-aligned formats), on any reduce and on a
16U4_ALIGN16B store: each is a KIR assert per issuing thread (a FAIL where it is
reached). A packed TLX host or in-kernel descriptor is refused. A byte format traps too
at a dim-0 coordinate off its 16-byte grid (measured); that is not asserted: such a copy
is modeled as performed.

P1-2 (`frontend_ptx.md`, "P1-2 pass"): the same instructions, and the writes of
shared memory, also give these events in the P1 KIR:

| Instruction | P1-2 event |
|---|---|
| `cp.async.bulk.tensor...global.shared.bulk_group`, `cp.reduce.async.bulk.tensor...` | `bulk_store` (`tensor`, `tensor_reduce`) of the hardware box from `[src]` (a packed sub-byte format: its shared image); `tmap` through an in-kernel descriptor |
| `cp.async.bulk.global.shared.bulk_group`, `cp.reduce.async.bulk.global.shared.bulk_group.<op>` | `bulk_store` (`bulk`, `bulk_reduce`) of n bytes from `[src]` |
| `cp.async.bulk.commit_group` | `bulk_commit` |
| `cp.async.bulk.wait_group{.read} N` | `bulk_wait` (n, read); `.sync_restrict::proxy::async` refused |
| `st.shared`, generic `st`/`atom`/`red` on a shared address, `atom.shared`, `red.shared` | `smem_write` per thread |
| `stmatrix.sync.aligned.m8n8.x{1,2,4}{.trans}.shared.b16` | `smem_write` (`sync`) of 16 bytes per address-providing lane |
| TMA load, bulk g2s, `cp.async.{ca,cg}` | `smem_write` (`async`) of the landing (a TMA load's hardware box, a packed format's shared image; `bar`, `idx` and `leader` of its `tma_load`'s slot where it has one); a multicast TMA load: one per CTA of its constant mask (`cta`), no slot |
| `tensormap.cp_fenceproxy` | `tmap_write` per executing warp |
| `bar.warp.sync -1`, `elect.sync d\|p, -1` (the constant full member mask) executed by every lane of every warp of the role, not under a data predicate | `warp_sync` of the role (kir.md change 20), dropped from a role left with no store and no write; any other mask, a lane condition, part of the role or a data predicate: no event (an order left out) |
| `st.async`, `red.async`, `red.shared::cluster`, `cp{.reduce}.async.bulk.shared::cluster.shared` into another CTA | `smem_write` (`async`, `cta`: the destination's rank) |
| `mbarrier.*` (an `mbarrier.inval` too: the 8 bytes of its object), `tensormap.replace.*.shared`, `tcgen05.alloc`, `clusterlaunchcontrol.try_cancel` | no event: their bytes must miss every store source: checked statically against a source with static bounds, per input by P1-2 against one without (the store's `misses`, kir.md change 19: undecided, U5, where they meet) |
| a global store or atomic (`gstore`, `gatomic`: `st`, `atom`, `red`, a non-tensor bulk store or reduce) into a buffer that holds a bulk store's tensormap | refused |

P1-3 (`frontend_ptx.md`, "P1-3 pass", kir.md change 24): the events above (the bulk stores'
source reads and the async-proxy landings, the generic writes, the warp syncs), and:

| Instruction | P1-3 event |
|---|---|
| TMA load, bulk g2s, `cp{.reduce}.async.bulk.shared::cluster.shared` into another CTA | their `smem_write`s with `proxy` `"async"`; a multicast TMA load's (no `leader`): each with its destination CTA's slot (`bar`, `idx`, `cta`) |
| `clusterlaunchcontrol.try_cancel...` | `smem_write` (`async`, `proxy` `"async"`) of the 16-byte response at `[resp]`, naming the CLC `tma_load`'s slot; with `.multicast::cluster::all` in a cluster, one per CTA (`cta`, its slot) |
| `cp.async.{ca,cg}`, `st.async`, `red.async`, `red.shared::cluster` | their `smem_write`s, no `proxy` (generic proxy) |
| `ld.shared`, generic `ld` of a shared address | `smem_read` of the vector width times the element size: one event of the executing threads (offsets over the role's threads, `mask`), or per thread |
| `ldmatrix.sync.aligned.m8n8.x{1,2,4}`, `.m16n16.x{1,2}` | `smem_read` of 16 bytes per address-providing lane (the first 8 or 16 rows' lanes); other shapes refused |
| `fence.proxy.async`, `.shared::cta`, `.shared::cluster`, `membar.proxy.async{...}` | `proxy_fence` (`cluster` for no state space and `.shared::cluster`): of the role where every thread executes it, else per thread; under a data predicate or a runtime lane condition refused |
| `fence.proxy.async::generic.{release,acquire}.sync_restrict::...` | refused (uni-directional, not modeled) |
| `fence.proxy.async.global`, `fence.proxy.alias`, `fence.proxy.tensormap::generic.*`, `fence.{sc,acq_rel}`, `fence.mbarrier_init` | no event (no async-proxy access of shared memory) |
| an `mbarrier.arrive` every thread of the role issues, or one lane of each warp right after a role-wide `bar.warp.sync -1`/`elect.sync` | `every` on its `arrive` |
| `mbarrier.*` objects, `tensormap.replace.*.shared` staging, `tcgen05.alloc`'s slot, and reads and writes under a data predicate | no event: their bytes must miss every async-proxy access with static bounds (refused) and are runs of the `misses` of those without (kir.md change 24: undecided, U5, where they meet); the objects' bytes (static bounds) are also runs of the `misses` of a landing with static bounds they meet, checked per input instead of refused |
| `tcgen05.mma`, `tcgen05.cp`, `wgmma` shared-memory operands | no event (async proxy, not covered: `specs.md` "P1-3") |

## Thread barriers and clusters

| Instruction | P0 | P1 |
|---|---|---|
| `bar.sync`, `bar.arrive`, `barrier.sync{.aligned}`, `barrier.arrive{.aligned}` `id{, count}` | no event (with policy `gsync` and a sync tensor: the P1 column's `named_bar`, for P0-7); the aligned forms need a mask uniform per warp | `named_bar` of the whole role: id and count constants (one uniform per warp but not per role splits the role), count a positive multiple of 32, absent: the block's threads |
| `barrier.red.{and,or,popc}{.aligned}`, `bar.red.*` `d, id{, count}, p` | as `bar.sync`; d: "Values" | as `bar.sync` |
| `bar.warp.sync` | drop | drop; in the P1-2 pass a `warp_sync` with the full member mask, executed by every lane of every warp of the role ("TMA and bulk copies", P1-2), else no event (P1-2: a pair it may order, of a fixed-lane store issuer and another lane of its warp, is undecided, U2) |
| `barrier.cluster.arrive{.relaxed}{.aligned}` / `.wait{.aligned}` | `arrive` of every thread of the role / `wait` on `cluster_barrier` | as P0 |

P0-6 (`frontend_ptx.md` "The P0-6 barrier pass") counts a `barrier.sync`/`barrier.arrive`
without `.aligned` that every lane of a warp reaches alike as the warp's arrival, as the
aligned forms; lanes of a warp that diverge at one leave P0-6 undecided (each thread
arrives on its own, which it does not count).

Clusters (both families):

* `mapa.shared::cluster d, a, r` makes a remote address (a in the CTA of rank r). A
  32-bit `add` of an integer to it (either order) or `sub` of one from it moves it within
  that CTA (mapa(a) + k = mapa(a + k), as a memory operand's immediate offset: a CTA's
  shared memory is one contiguous range of its shared::cluster window; the slot it names
  must be a known mbarrier slot of the symbol); any other arithmetic on it makes it Data.
  An `mbarrier.arrive{.expect_tx}.shared::cluster`
  through one gets the event's `cta` (uniform over the role; one uniform per warp splits
  the role); through a local address it is the issuing CTA's slot.
* The peer bit: `a & 0xFEFFFFF8` (or a mask LLVM narrowed by bits it knows are zero) of a
  shared address clears bit 24 of its shared::cluster window address and names the even
  CTA of the issuing CTA's pair (CUTLASS's peer-bit mask; the ISA does not document the
  bit: a trust item). It is accepted only as the mbarrier of a `.cta_group::2` TMA load,
  which then has KIR `leader`; a cta_group::2 load on a local mbarrier completes on the
  issuing CTA's own slot.
* A TMA load's mbarrier given by `mapa` (TLX: `mapa d, a, %cluster_ctarank & 254`) is
  decided per rank: the rank operand, a function of the CTA's rank alone (`%crank`
  terms, constants), evaluated for every rank of the cluster, is either the issuing
  CTA's own rank in every CTA (its own slot) or, for a `.cta_group::2` load, the even
  rank of its pair in every CTA (`leader`); anything else is refused.
* A multicast TMA load's mask operand is the `tma_load`'s `cta_mask` (its box lands in
  every CTA of the mask); a multicast `tcgen05.commit`'s is the `commit_arrive`'s.
* `cp.async.bulk.shared::cluster.shared...complete_tx::bytes [dst], [src], n, [mbar]`
  and the reduce `cp.reduce.async.bulk.shared::cluster.shared...complete_tx::bytes.<op>`
  (ISA cp.reduce.async.bulk: the source combined into the destination, complete-tx of
  the size; `<op>` and, or, xor, add, inc, dec, min, max) with dst and mbar mapa'd into
  one CTA: `complete_tx(bar, n, cta)` per issuing thread (the data is not modeled).
* `st.async` and `red.async` `.shared::cluster.mbarrier::complete_tx::bytes [dst], v,
  [mbar]` (ISA st.async, red.async: each executing thread's store or reduction into
  another CTA's shared memory, signalling complete-tx on the mbarrier of the destination
  CTA) with dst and mbar mapa'd into one CTA: `complete_tx(bar, bytes, cta)` per
  executing thread, bytes the access's (vector width x element size; the data is not
  modeled). Outside a cluster of several CTAs, or through addresses that are not mapa
  results: refused. `mbarrier.complete_tx` and any other use of a mapa address: refused;
  `ld`, `st` and `atom` on `.shared::cluster` have no row (an error, "Drop and refuse").
* `red.shared::cluster.<op> [a], v` (ISA red: a reduction into the shared memory of the
  CTA the shared::cluster address names, with no mbarrier, e.g. a counter of another CTA
  bumped by `red.release.cluster.shared::cluster.add.u32` through a mapa address): no P0
  event, as `red.shared`; in the P1 pass an `smem_write` of the access's bytes (`async`,
  and `cta` through a mapa address), as `st.async`.
* Counter words (KIR change 35, frontend_ptx.md "Control flow"): in the P0 translation with
  counter words, `red.shared::cluster.add.u32` through a mapa address and `red`/`atom`
  `.shared.add.u32` at a counter word are `ctr_add` events (per executing thread; `cta`: the
  mapa rank), a scalar 32-bit `st.shared` of 0 there is a `ctr_init`, and a spin on it of
  the counter shape a `ctr_wait`.
* `barrier.cluster`: an arrive of every thread on `cluster_barrier`, a frontend-made
  barrier of one slot in the CTA of rank 0 counting one arrival per thread of the cluster;
  the role's j-th wait waits for phase j (`cluster_barrier_parity`, flipped after each
  wait). Reached by part of a role, or under a lane condition that depends on runtime
  values: refused (threads that exit early count as arrived in PTX; not modeled).
* A load must write the issuing CTA's shared memory unless it multicasts; cta_group::2
  instructions need a cluster of an even number of CTAs, `cta`, `cta_mask` and
  `complete_tx` a cluster of several CTAs.

## tcgen05

P0: `tcgen05.alloc`, `dealloc`, `relinquish_alloc_permit`, `ld`, `st`, `wait::ld/st`,
`cp`, `shift`, `mma` emit nothing (the P0 specs do not see TMEM); their `.sync.aligned`
forms need a mask uniform per warp (`alloc`, `dealloc` and `relinquish_alloc_permit`
outside loops: a block reached on several paths whose masks are disjoint and together
uniform per warp, LLVM's jump threading of an alloc into the arms of an earlier branch,
runs once per warp, and a frontend note, kir.md change 27, records the PTX-level
divergence), and tcgen05.ld results are Data
(`tcgen05.ld.red`'s reduction register too). `tcgen05.commit`
(`.cta_group::{1,2}.mbarrier::arrive::one`, optionally `.multicast::cluster` with a mask
m) `[a]` is a `commit_arrive(bar(a))` per issuing thread (it arrives once the issuing
thread's prior async tcgen05 operations complete), with `cta_mask` m when multicast.
`tcgen05.fence::*` is a drop.

P1-1 (`frontend_ptx.md`, "P1-1 pass"): the same instructions also give these events;
a TMEM address is absolute or the allocation's address (an `ld.shared.{b,u,s}32` of
`tcgen05.alloc`'s slot in its basic block after a role-wide barrier) plus an offset.

| Instruction | P1 event | Issuing |
|---|---|---|
| `tcgen05.ld/st.sync.aligned.32x32b.xN [taddr]` | `tmem` ld/st, `data` lanes [L, L+32) x columns [C, C+N) | one per issuing warp: every lane active, taddr the same in all lanes |
| `tcgen05.ld/st.sync.aligned.{16x64b, 16x128b, 16x256b}.xN [taddr]` | `tmem` ld/st, `data` lanes [L, L+16) x columns [C, C+2N), [C, C+4N), [C, C+8N) | as 32x32b |
| `tcgen05.ld/st.sync.aligned.16x32bx2.xN [taddr], imm` | `tmem` ld/st, two `data` rectangles of lanes [L, L+16) x N columns, the first at taddr, the second at taddr + imm | as 32x32b |
| the shapes above with `.pack::16b` (ld) or `.unpack::16b` (st) | as without it, with twice the columns (two 16-bit elements of adjacent columns per register) | as 32x32b |
| `tcgen05.ld/st.sync.aligned.{16x64b, 16x128b, 16x256b}.xN [taddr]`, `.16x32bx2.xN [taddr], S` (`.pack::16b` / `.unpack::16b` too) | `tmem` ld/st, `data` lanes [L, L+16) x columns [C, C+kN), k = 2, 4, 8; `.16x32bx2`: [C, C+N) and [C+S, C+S+N) (the data path lanes and bits of CUTLASS's SM100 TMEM copy layouts) | as `.32x32b`; N up to 128 (64 for `16x128b`, 32 for `16x256b`), else R5; a `.16x32bx2` without its immediate S: R5 |
| `tcgen05.ld.red.sync.aligned.32x32b.xN.{min,max}{.abs}.f32 {d}, {r}, [taddr]` (sm_103) | as `tcgen05.ld` (the cells it loads; `r`, the reduction of each thread's N values, is Data) | as `tcgen05.ld` |
| `tcgen05.cp.cta_group::{1,2}.{128x256b, 128x128b, 64x128b.warpx2::01_23/02_13, 32x128b.warpx4} [taddr], desc` | `tmem` cp, `data` write, lanes [0, 128) x 8 columns (256b) or 4 | one thread of a one-warp role (an elected lane or one fixed thread) |
| `tcgen05.shift.cta_group::{1,2}.down [taddr]` | as a cp writing lanes [0, 128) x [C, C+8) (an over-approximation) | as cp |
| `tcgen05.mma.cta_group::{1,2}.kind::* [d], a, b, idesc, ...` | `tmem` mma: `d` write 128 lanes x N columns (N / 2 for M = 128 with cta_group::2; for M = 64 with cta_group::1 the 16 lanes [L + 32q, L + 32q + 16) of each lane quarter q, four rects: kir.md change 30); `a` read 8 columns when A is in TMEM (M = 64: the same four lane groups) (also under `.collector::a::use`/`::lastuse`, which read the copy of A an earlier `::fill` kept: an over-approximation of A's reads); block-scaled kinds: `sf` reads SFA 4 columns, SFB 4 per 128 rows of N | as cp; M and N from the known bits of idesc (N >> 3 at bits 17-22; M >> 4 at bits 24-28, block-scaled M >> 7 at bits 27-28) |
| `tcgen05.wait::ld` / `::st` | `tmem_wait` of the whole role | every thread of the role |
| `tcgen05.alloc` | the KIR `tmem` allocation | one per issuing warp (the lanes of all its executions, whole warps), once per kernel |
| `tcgen05.dealloc`, `relinquish_alloc_permit`, `fence::*` | none (lifetime and fences are not checked) | |

A cta_group::2 cp or mma accesses the same rectangles in both CTAs of the pair
(`cta_mask` `3 << (rank & ~1)`). The SF widths are those of the CuTe DSL's TMEM SF
layouts, which are wider than the ISA's (the max of the two is taken). An SF address's
bits 30-31 (the byte the descriptor's SF id selects) are dropped: the column is what
counts.

## Cluster launch control (TLX only)

| Instruction | KIR |
|---|---|
| `clusterlaunchcontrol.try_cancel.async.shared...complete_tx::bytes{.multicast::cluster::all} [resp], [mbar]` | `tma_load(__clc_response, [0], bar(mbar))` per issuing thread: the 16-byte response completes 16 transaction bytes; in a cluster of n > 1 CTAs it needs `.multicast::cluster::all` and has `cta_mask` `(1 << n) - 1` (the response lands at the same offsets in every CTA of the cluster); without it, refused |
| `ld.shared.b128 r, [resp]` | r is the response token: read from a try_cancel's response address, after a wait of the reading role on that try_cancel's mbarrier |
| `clusterlaunchcontrol.query_cancel.is_canceled p, r` | one query of the whole role: `let clc<k> = load(__clc_schedule, [pid.x, __clc_k])`, `__clc_k += 1`; p is `clc<k> != -1` |
| `clusterlaunchcontrol.query_cancel.get_first_ctaid.v4 {x, y, z, _}, r` (predicated by p) | x = `clc<k>`, y, z = `clc<k> == -1 ? -1 : 0` |
| `...get_first_ctaid::{x,y,z} d, r` (CuTe DSL 4.6.1's per-axis forms, predicated by p) | that one component |

Any other use of a response is refused; so is CLC in a CuTe kernel. The schedules the
tables hold, also with clusters (the tables are per CTA, equal within a cluster, and an
entry is the stolen cluster's first CTA, to which TLX adds `%cluster_ctarank`):
`frontend_ttgir.md`, "Cluster Launch Control".

## Drop and refuse

Drop (no P0 event; results are Data; the P1-2 pass reads the shared-memory writes,
`stmatrix`, `bar.warp.sync` and the `cp.async.bulk` commit/wait groups, the P1-3 pass also
`ld.shared`, `ldmatrix` and the proxy fences: "TMA and bulk copies"):
floating-point arithmetic, comparison, moves
and conversions (`<op>.f`), `ld.shared`/`st.shared`, `atom`/`red.shared` and `red.shared::cluster` (except the
tensormap staging buffer's zeroing, the CLC response read and a TLX worker's load of a
warp-specialize capture the default stored, `frontend_ptx.md`, "Threads and roles"; a
shared write still closes the staging buffers it may overlap, `frontend_ptx.md`, "TMA
descriptors"),
`ldmatrix`, `stmatrix` (these and 32-bit `ld`/`st.shared` except the puts and gets of a
handoff channel, `frontend_ptx.md`, "Handoffs"), `mma.sync` (register MMA), `createpolicy` (an L2 policy only
`.L2::cache_hint` operands take), `fence.*`, `membar`, `tcgen05.fence`,
`griddepcontrol`, `setmaxnreg` (no consistency check across a warpgroup: real kernels
run it at different points per warp), `prefetch`, `cp.async.bulk.prefetch.tensor.*`, `cp.async.bulk.prefetch.L2.global`, `nanosleep` (a scheduling hint), `bar.warp.sync`, the commit/wait
groups of `cp.async` and `cp.async.bulk`, `st.param` and `st.param::func` (call
staging), `trap` (the run is evaluated as if it were not reached: an unguarded trap ends
its block, which goes on at the other side of the conditional branch that reached it,
`frontend_ptx.md`, "Control flow"), `call vprintf` and calls of libdevice (`__nv_*`).

The approximate instructions among the dropped floating-point ones (`ex2`, `lg2`, `rcp`,
`rsqrt`, `sqrt`, `tanh`, `sin`, `cos` with `.approx`) have numeric contracts measured on
the hardware per compiler and target, for a numerics layer: `numerics_contracts.md`. So
has the arithmetic of `tcgen05.mma` (a bit-exact model of one instruction).

`lkv.outcome` is synthetic, not PTX: the outcome of a protocol region the frontend cut out
of the kernel (policy protocols, `frontend_ptx.md`, "Protocol regions"), a read of its
outcome table `__proto<k>`.

Refuse (a gap naming the instruction): `try_wait`/`test_wait` outside a wait loop (but a
peek), relaxed arrives, `mbarrier.inval` at a dynamic slot or under a runtime condition,
`cp.async.mbarrier.arrive.noinc`, TMA im2col and scatter4 (and gather4 forms outside the
supported CTA-local loads above), `tensormap.replace` in
global memory, a carry-flag instruction under a predicate, `%warpid`, and a `call` of
anything but `__assertfail` (a KIR `assert false` where it is reached: Triton's
`tl.device_assert`), `vprintf` and libdevice. Instructions without a row (e.g.
`atom.shared::cluster`, `ld.mmio`) are errors, as above.
