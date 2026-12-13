# Specs: definitions, violations, notes, proof method, limits

Layer 2 (`lean/KV`, core Lean + Std) evaluates a KIR program
(`references/kir.md`) on the concrete inputs of its case file and decides five
P0 specs per input, on the P0-6 KIR of every variant (both families) the sixth P0
spec P0-6 "named barriers convergent" (section "P0-6" below), and on a P1 KIR the
P1 specs it names: P1-1 "TMEM reuse ordered" (section "P1-1" below), P1-2
"async store sources reuse ordered" (section "P1-2" below) and P1-3 "async-proxy
shared-memory accesses ordered" (section "P1-3" below), each for both families in
the PTX translation (the default; the legacy translations: P1-1 of CuTe kernels only).
On a P0 KIR with sync tensors (kir.md change 18) it also decides
P0-7 "global waits reached, co-residency" (section "P0-7" below). On a P0 KIR with `determinism` (the case asks for it; kir.md change 51) it
also decides the P2 determinism specs P2-1, P2-2 and P2-3 (section "P2" below). This file is
the reference for what each verdict means. The Lean definitions are the authority; each
section names them.

## What a verdict covers

- One kernel (one KIR of one compiled flag set: its P0, P0-6 or P1 KIR, for a launch
  with a preferred cluster also per cluster geometry) on one concrete `Input`. No
  other shapes, no symbolic parameters.
- KIR semantics as implemented by `KV.eval` (`lean/KV/Eval.lean`): exact
  `BitVec` arithmetic at each node's width; every role of every CTA runs to
  completion independently (a role stops early only at an out-of-bounds metadata
  load, which leaves every spec but P0-1 (its FAIL) undecided unless it finds
  something certain on the evaluated events, or at an `assume` that does not hold,
  which leaves every spec undecided unless it finds something certain in a cluster
  where no role stopped at one); one event trace per (CTA, role).
- **FAIL means a violation that is certain in the extracted model**, whatever
  the data values. Findings that can be harmless depending on data or on how the
  kernel uses the result are **notes**: printed with the report, never a FAIL.
  The theorems prove exactly the FAIL-free Props, so notes do not affect them.
- **Four outcomes.** PASS: the theorem is proved. FAIL: its negation is proved and
  the report lists a certain counterexample (`SpecResult.certain`), or the input's
  evaluation stopped at a certain error of the kernel ("Evaluation errors",
  kind `kernel error`). Refuted without either, a spec is neither proved nor
  violated (its negation holds of the model, with nothing certain behind it), and Lean prints `UNDECIDED <input> <spec>`: every spec of an input
  whose evaluation stops with a `model limit` or an `unexpected` error, a spec
  that finds nothing certain on an input with an out-of-bounds metadata load or
  an `assume` that does not hold ("Undecided specs"), P0-2 and P0-4 with nothing
  certain outside a cluster whose barrier ledger does not converge, P0-4 with
  nothing certain outside a slot whose bytes from another CTA balance only if a
  landing completes a later phase than its issue order shows (P0-4) or a slot an
  `mbarrier.inval` ends while other roles use it, where happens-before does not show
  their events on it before the inval or its asynchronous arrivals and landed bytes
  complete before it (P0-4), P0-6 with
  only `nb_open`s not marked certain or a pairing it cannot decide (one that
  depends on timing, or on repeated regions; P0-6), P1-1 with only U1 pairs, U2
  pairs (unordered, one access after a wait the P1 ledger finds blocked) or F1 pairs
  that a named barrier used with two counts in no fixed per-phase pattern, or another
  round of a ledger that does not converge, might order, P1-2 with only U1-U4 pairs,
  U5 stores (a source that meets shared bytes written outside its events) or F pairs
  such a named barrier or ledger might order, and P1-3 with only U1-U4 pairs, U5 accesses
  (one without static bounds that meets shared bytes accessed outside its events) or F pairs
  such a named barrier or ledger might order. `lkv.py` reports such a spec as
  ERROR after an `unexpected` evaluation error (the case or LKV must be fixed),
  else as UNDECIDED (a known limit, not an error); it also reports an
  `INCONSISTENT` verdict as an ERROR, and every spec of each input of a variant
  without verdicts as UNDECIDED if the frontend refuses the variant by design,
  else as an ERROR. A run's outcome and exit status ("Reports") is FAIL (1) on
  any FAIL, else ERROR (2) on any failure, else UNDECIDED (0) on anything a
  known limit leaves open, else PASS (0).
- Roles are not interleaved. P0-2 and P0-4 are stated over each role's own event
  order, per-cluster totals (per CTA without clusters) and the phase ledger of
  `lean/KV/Spec/Ledger.lean`; they are not a race check, and they catch only the
  deadlocks certain in the lockstep model (the others are P1 bugs that no spec
  checks: Limits).
- **P0-2 and P0-4 are relative to the ledger algorithm.** Their Props quantify
  over the ledger's classification of waits (re-check, skip, presumed skip,
  stale, late join, lap), its lockstep phase contents, its optimistic progress
  pass and its attribution of transaction bytes to phases. The soundness of that
  algorithm against mbarrier semantics is argued in Ledger.lean, not proved in
  Lean: a P0-2/P0-4 theorem says "the ledger finds no violation", not "no
  interleaving violates the protocol" (references/design.md, trust base).
- Proof: `#lkv_check kernel input <specs>` (lean/KV/Command.lean) evaluates the
  kernel on the input once, compiled and run as `native_decide` runs its decision,
  adds the axiom that the evaluation's decisions are what it computed (Lean 4.34's
  `native_decide` adds `e = true` the same way) and proves, per spec, the theorem
  `KV.Holds .<spec> kernel input` (PASS) or its negation (FAIL, UNDECIDED) from it:
  one evaluation per input whatever the number of specs, its analyses (barrier and P1
  ledgers, P0-1's, P0-3's and P0-5's decisions, P0-3's intervals, P0-6's
  analysis, P1-1's, P1-2's and P1-3's pair searches, P0-7's analysis) computed once for the report and every
  decision (`Check.lean` `Shared`; `checkAll_snd` proves the decisions computed from them
  are the specs' decisions) (the form with one
  `native_decide` theorem per spec, which evaluates the input once per spec, is
  `emit_lean.py --legacy-theorems`). This trusts the Lean compiler and the native
  `libKV.so` built from the same sources (T1). The evaluator is total (no `partial`), so the theorem
  statement has its intended meaning inside Lean's logic.

## Shared notions

| Notion                                    | Definition                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                      |
| ----------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| CTA                                       | one program instance `(x, y, z)` of the effective grid (`Input.grid`, else the grid Exprs). With `cluster` dims `(cx, cy, cz)` consecutive CTAs form a cluster; the CTA's rank in it is `x % cx + (y % cy) * cx + (z % cz) * cx * cy`                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                      |
| slot                                      | one mbarrier of one CTA: barrier array name and element index `idx` (`0 <= idx < num`); an event's `cta` / `cta_mask` names the CTA(s) of its cluster, by rank (default: the issuing CTA); a `bar_init` of a role after its `mbarrier.inval` of the slot starts the slot's next lifetime, a slot of its own (fresh phases, arrivals and bytes; kir.md change 33), which the reports name `mbar[i] (lifetime n)` |
| arrivals                                  | `arrive`: `n x threads_per_issue` (`n x warps` if `per_warp`); `commit_arrive`: 1 per CTA of its mask, asynchronous (it arrives when the MMAs complete, some time after the event). `expect_tx`, `tma_load` and `complete_tx` are not arrivals                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                     |
| completions K                             | arrivals / count (integer division), per CTA and slot                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                           |
| first parity `p0`                         | parity of a role's first wait on a slot; `p0 = 0` consumer convention, `p0 = 1` producer convention (passes on the fresh barrier)                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                               |
| phase of a wait                           | phase k of a slot completes when its arrivals reach k x count and, on a slot with transaction bytes, its bytes have landed; a wait with parity p returns once the number of completed phases has parity 1-p. A role's first wait on a slot synchronizes with phase 1 (`p0 = 0`) or 0 (`p0 = 1`); a wait whose parity differs from the role's previous wait on the slot, with the next phase. A wait that repeats the previous parity (previous phase c) re-checks phase c if phase c+1 cannot complete before it, skips to phase c+2 if phase c+1 surely completed before it, is a presumed skip if phase c+1 surely completed before it only with the lockstep credit (it counts as phase c+2 with lower bound c; it is no P0-4 violation, and P0-2's hang checks count it at c+2), and is stale otherwise (it counts as phase c+1 with lower bound c). A first wait, a wait with a new parity or a skip that would synchronize with phase k while phase k+1 surely completed before it returns at k+2 or later, so it synchronizes with k+2 (repeated while that holds): a first wait so moved joins late; a later one is a lap (P0-4 note)                                                                                                                                                                                                                   |
| cannot complete / surely completed before | happens-before over the role traces of the cluster's CTAs (one CTA without clusters) (`KV.arrivalsMayPrecede`, `KV.saturate`, `KV.completedIn`), each role taken as one thread of control. Phase k cannot complete before an event e if fewer than k x count arrivals may precede e: those of e's role before it, and each other role's up to where it can run, from its start past each wait whose phase bound the arrivals that may precede e so far can complete (a least fixpoint: roles that each wait for an arrival the other issues only later stop at those waits). Phase k surely completed before an event if a wait on the slot for phase k or later surely returned before it, or, on a slot whose phases complete by arrivals that land at their events (no expect_tx/tma_load bytes, no commit arrivals, no remote arrivals: a remote arrival travels to the slot's CTA), k x count arrivals surely precede it: arrivals are necessary for a phase to complete, not sufficient. An event surely precedes another if it precedes it in its role, or precedes an arrival that a wait which surely returned before the other needs: phase k needs k x count minus all other roles' arrivals over the run. Waits are credited with lower bounds of their phases (re-checks, stale waits and presumed skips at c, skips at c+2), refined until a round changes neither them, the classification nor the lockstep contents, for at most (the cluster's waits + 2) rounds (`KV.ledger`); a cluster without that fixpoint leaves P0-2 and P0-4 undecided ("Undecided specs")                                                                                                                                                                                    |
| lockstep credit                           | a second happens-before closure (`saturate` with `lockstep = true`) in which phase k also needs each arriving role's least share, over all fitting assignments, of the phases up to min(k, lockstep) of the lockstep contents. The contents are an assumption (one fixed share per role and phase), not a certainty, so this closure decides only whether a repeated parity is a presumed skip instead of stale, and serves as evidence for zero shares and initialization arrivals (it can only make contents exist). Phase lower bounds (and with them happens-before) never use it. A presumed skip counts at c+2 for the hang checks of P0-2 (its `assumedPhase`): if the contents are right the role needs that phase, and if not the wait is stale, so a hang found that way is a violation either way. The credit thus replaces a stale FAIL by the verdict under the contents, and never fails an input that passes without it                                                                                                                                                                                                                                                                                                                                                                                                                          |
| waited phases                             | phases up to R* = the highest phase some role's waits need on the slot                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                          |
| lockstep contents                         | over the waited complete phases (the first min(R*, K)): each arriving role contributes the same number of arrivals s_r to every one of them, ending exactly at one of its arrive events after each, and the s_r sum to the count (`KV.lockstepShares`); or, if no such shares exist, an initialization arrival forms phase 1 by itself and shares cover the phases after it (`KV.lockstepContents`). A role with arrivals takes s_r = 0 only if its first arrival surely follows the last waited phase. An initialization arrival is the first `count` arrivals of one role, reached at one of its arrive events, such that nothing else lands in phase 1: every other role's first arrival on the slot surely follows phase 1's completion, or the initialization arrivals contain no commit, are their slot's CTA's own and surely precede every other role's first arrive event (a commit lands after its event, a remote arrival travels). E.g. FA4's dQ ring: warp 4 pre-arrives once at init, the store warp makes every later release; the releases may be commits. Evidence for a zero share or an initialization arrival uses happens-before credit only from slots whose contents need none, never from the slot itself. Several share assignments can fit (count 8 as 2+2+4 or 1+1+6): the representative one has the most participating roles; the fitting ones are those whose zero shares are evidenced |
| bytes of a phase                          | an `expect_tx` belongs to the phase its role's next arrival falls in under a fitting share assignment; a `tma_load` to the phase of its role's latest `expect_tx` on the slot. A role whose only events on the slot are transaction landings (`tma_load`, `complete_tx`; no arrival, no `expect_tx`; a lander: the other CTA of a cta_group::2 pair, a multicast destination, a DSMEM copy, or a loader of the slot's own CTA filling a slot another role arms) is attributed by its issue order: a landing belongs to phase f + 1 (at most K + 1), f the highest phase of the slot that surely completed before it is issued (sound happens-before with the precise needs of P1-1, whose cuts here also use the bytes a phase needs, P0-4, `Ledger.lean` "Bytes carry order", and are computed from below, `returnCutsBelow`; `TxRec.floor`), its first possible phase; the bytes per phase need not be equal, but none is negative (a negative `expect_tx` or `complete_tx` count is an evaluation error). Phase K + 1 is the last one: it never completes, so bytes issued after phase K land in it (with K = 0 every byte belongs to phase 1). Bytes of a role with share 0 cannot be attributed. The bytes are attributed under the representative assignment and, if that breaks a transaction clause of P0-4, under the other fitting ones (distinct on the roles with transaction events, at most 64 in all, `KV.maxShareVectors`) until one keeps them all; if none does, P0-4 shows the first attribution that breaks them only through a lander's lower bounds as not decided (P0-4), else the representative one |
| optimistic progress                       | every role runs as far as its waits allow when every arrival takes effect as soon as its event is reached and transaction bytes are ignored; a wait passes once the arrivals on its slot reach its phase lower bound x count, presumed skips counted at c+2 (`KV.deadlocks`, `assumedPhase`). A wait still blocked when nothing can move never returns in the lockstep model (or a presumed skip it depends on is stale)                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                        |
| static waiter                             | a role whose code (any branch or loop body) waits on the barrier array, or that waited on one of its slots in its CTA in the run (an index that left the array its code names: kir.md change 25); with `wait_reach` events of the role on the array (kir.md change 37), only of the slots whose index one of them it ran in the slot's CTA holds (of none where it ran none there; P0-2 is then not decided on a slot that completes, receives TMA bytes and no role waits on, which it misses), unless a wait of the role in the run left them or came before them. It is expected to observe every slot of the array on which it has no wait, arrival or transaction event (a `bar_init` does not count: TLX/Triton kernels initialize every barrier in the `default` role); a role with an arrival or transaction bytes on a slot is one of the slot's producers (one array can hold several logical barriers: the CuTe frontend emits each pipeline's full and empty barriers as one array)                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                              |
| complete trace                            | a role's event trace that ran to its end; a role whose metadata `load` index lies outside the tensor stops there (its later events depend on the value read), as does one whose `assume` does not hold. P0-2, P0-4, P1-1, P1-2 and P1-3 use the clusters (CTAs without clusters) whose role traces are all complete; P0-6 pairs only such CTAs; after an `assume` stop, P0-1, P0-3 and P0-5 use only the clusters where no trace stopped at one                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                       |
| elided input                              | an input that sets (`true` in its `flags`) one of the case's `elision_flags`: the host selected a mask-elided fast path, compiled as a variant of its own (`Input.elisions`)                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                    |
| work item                                 | fields of the role's last executed `work` event (dynamic)                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                       |
| segment `z`                               | rows `[offsets[z], offsets[z+1])` of `segments.dim`; `z` is the current work item's field `segments.per`. A work item that does not name the field, or names no segment, owns no segment                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                        |
| allocation                                | of a global tensor: its elements (offsets `sum c_i x s_i` with every coordinate `0 <= c_i < n_i`) when the strides do not overlap (every dim with more than one coordinate has a positive stride larger than the span of the dims with a smaller or equal stride), else the span `[sum min(0,(n_i-1)s_i), sum max(0,(n_i-1)s_i)]`; empty if some `n_i <= 0`. Extents `n_i` are `Input.shapes`, else the shape Exprs                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                             |
| row of an offset                          | for a segmented global tensor, the coordinate along the segment dim: remove the dims of larger stride greedily (largest first), then divide by the row stride. The evaluator first checks, per input, that this is exact: the row stride and every larger one exceed the span of all other dims with a smaller or equal stride (dims with one coordinate are ignored; else evaluation error)                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                    |
| TMA box                                   | coordinates `coords[i] + [0, box[i])` per dim; TMA clips each dim at the descriptor extents (zero fill on load, dropped on store), so only in-extent coordinates are accessed and a box never leaves the descriptor                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                             |
| element                                   | an element offset (`sum coord_i x stride_i`); two writes collide iff they hit the same offset                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                   |
| plain write                               | `gstore` (masked-in lanes) or `tma_store` (in-extent box elements)                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                              |

## P0-1 global accesses in bounds (`KV.Bounds.Holds`)

FAIL, on an input that is not elided (on an elided input these are P0-5's), for
any event (`Bounds.EventOk`):

- `gload` / `gstore` / `gatomic`: a masked-in lane outside the tensor's
  allocation;
- plain writes: a written row (gstore lane, in-extent tma_store row) outside the
  segment owned by the issuing work item;
- an `overflow` event: an `addr` add/sub/mul/shl whose signed result wraps, or
  an `addr` trunc that changes the value, at the node's width (any width; the
  frontends set `addr` only on address paths, which are i32 or i64), on a lane
  whose value is used: not on a lane of a global access's offsets that its mask
  turns off, nor in the scalar operand of a `splat` none of whose lanes the
  access uses, nor in an operand of a `select` on the lanes that do not choose
  it (a scalar `select` does not evaluate it; Eval.lean `evalTExprC`). A wrap in
  a `let` counts on every lane. Host-side Exprs record no events, so a wrap in a
  grid, extent, stride or barrier Expr is not reported (Limits). A wrap of an
  `"addr": "tma"` node (KIR change 47, the TMA unit's address computation) is no
  overflow event: the global access being evaluated gets an unknown footprint
  (`Ev.tmaWrap`, a `not decided` line; a model limit: the TMA unit's arithmetic on a
  wrapped address is not modeled on that target), and a plain store's leaves its
  tensor's P0-3 coverage not decided; the role goes on.

UNDECIDED (a `not decided` line, Bounds.lean `undecided`): the wrap of an `addr`
shift by a constant k (`shl`, or `mul` by `2^k`) at width w whose operand adds
constants with bits `w-k..w-1` clear and bit `w-k-1` set, through add, sub and
select operands and the `let`s that bind its variables (a variable several `let`s
bind counts the most of them), when the operand less `j·2^(w-k)` for some j up to
their number shifts without a wrap (on every lane that wraps). LLVM writes a negative constant
whose high bits no use demands that way (`x - 512` before `* 256` at i32 as
`x + 16776704`): the PTX cannot tell it from the constant as written, which would
wrap (Eval.lean, "Shrunk constants"). Also a lossy `addr` trunc to width w of a value
that adds zero extensions from w bits, through add and select operands, when the value
less `j·2^w` for some j up to their number fits in w bits (on every lane that loses
bits): LLVM widens a term with `zext` where every use reads only the low w bits, and the
wide value then carries `2^w` for each negative such term (a 64-bit induction variable
plus `zext(base)` for the source's 32-bit `base + i`; Eval.lean, "Zero-extended
terms").

FAIL, on every input (elided or not): a metadata `load` whose index lies outside
the tensor's extents (an out-of-bounds global read), with its loc and index. The
role stops there; the other roles and CTAs are still evaluated, and P0-1 lists
their violations as well. The other specs are undecided on such an input
(below).

Notes (`Bounds.notes`; on an elided input P0-5's):

- read spill: `gload` lanes inside the allocation, or in-extent `tma_load` rows,
  outside the work item's segment. Harmless only if the values are masked before
  use; that is value-level and not checked by P0;
- reduce spill: `gatomic` lanes / in-extent `tma_reduce` rows outside the
  segment. Harmless only if the reduction leaves the values there unchanged
  (e.g. it adds zero; KIR `gatomic` does not record the operation, so an
  exchange or compare-and-swap there overwrites).

## P0-2 role trip-count agreement (`KV.TripCount.Holds`)

Per cluster (a CTA without clusters; with complete role traces) and slot touched by
any event (`TripCount.SlotOk`), with C the declared count and R the phase lower bound of a
waiting role's last wait, with presumed skips counted at the phase they skip to
(`RoleSlot.needed`). FAIL:

1. a malformed barrier: C <= 0, a `bar_init` of the slot with another count, or,
   on an array that some role's code initializes (`SlotLedger.initDeclared`), a
   slot without exactly one `bar_init` in its CTA (used uninitialized, or
   re-initialized: undefined in PTX; per lifetime, kir.md change 33: an init after the
   role's `mbarrier.inval` of the slot starts its next lifetime instead);
2. a hang: some role needs R > K completions, or a wait never returns in the
   optimistic progress pass (a cross-role wait cycle in the lockstep model, e.g.
   a producer waiting on its empty barrier with the consumer's parity);
3. arrivals of the waited complete phases without lockstep contents: a waited
   phase completes early, inside an arrive event (the count does not match the
   arrivals per phase), without some role's share (the arriving roles disagree
   on their per-phase share), or with arrivals of a role that has no share and
   no evidence that they follow the waited phases (e.g. count 1 where two roles
   each arrive once per tile). Unless the contents are sequential
   (`SlotLedger.sequential`, `Ledger.lean` "Sequential contents"): happens-before
   (sound, with the precise needs) orders the slot's arrive events totally and
   every waited phase ends at the end of one, so every run puts the arrivals on the
   slot in that order and each phase holds exactly the arrivals that order gives it
   (e.g. a ring slot that one consumer releases for some fills and another for the
   rest, each release ordered after the previous one through the producer's wait
   and the next fill: `tests/lean/alternating_release` `ordered`, PASS; a release
   that waits for nothing: `unordered`, FAIL). Only for plain arrivals of the slot's
   own CTA: a commit lands after its event and a remote arrival travels, so their
   events do not order their arrivals (`tests/lean/p0_2/commit_handoff` `commit`,
   FAIL).
   Or unless the contents are phase-ordered (`SlotLedger.phased`, `Ledger.lean`
   "Phase-ordered contents"): with each arrive event put in the phase after the
   highest phase that surely completed before it is issued (sound happens-before
   with the precise needs: a wait for that phase or a later one surely returned
   before it, or, on a plain slot without remote arrivals, that many phases'
   arrivals surely precede it), the events put in each waited phase bring exactly
   the count. Every run then gives each waited phase exactly those arrivals,
   whatever their order within the phase: an event put in a later phase is issued
   after the phase completed, and its arrivals, commits and remote arrivals
   included, land no earlier. E.g. role groups that take the phases of a slot in
   turn, each group's arrivals issued only after the phase before them was observed
   complete (`tests/lean/p0_2/phase_groups` `chained`, `p_ready_order` and
   `commit_groups`, PASS; a group that can release two phases before the other
   releases one: `unchained`, FAIL; a commit release that only an event order, not
   a phase completion, puts before the next releases: `commit_order`, FAIL), or a
   ring slot one of whose releases is a commit (`alternating_release`
   `commit_release`, PASS). A remote arrival travels, so its event shows no phase
   complete (`tests/lean/p0_2/remote_phases`: `local`, PASS; `remote`, FAIL). The
   order landings carry counts too: a wait for phase k of a slot whose landings'
   phases the landers' attribution proved (P0-4, `Ledger.lean` "Landers") returned
   only after every landing put in a phase up to k was issued, so a slot left without
   contents is checked again with that order (e.g. a cta_group::2 peer whose empty
   slot the leader's MMA releases after its wait on the full slot the peer's load
   lands on: `tests/lean/p0_2/pair_release` `wait_then_load`, PASS; a peer that
   loads before its wait: `load_then_wait`, FAIL). Only proved landings count: a
   landing put in a phase as a lower bound may complete a later one
   (`tests/lean/p0_2/unproven_landing`: `one_lander`, PASS; `two_landers`, FAIL);
4. a missing wait on a data-ready slot: a static waiter with no wait, arrival or
   transaction event on a slot that completes and receives TMA bytes, and that no role
   waits on (the bytes land unobserved; P0-4 reports them too).

Counter words (KIR change 35, `Counters.analyze`): per 32-bit shared-memory word of a CTA
that `ctr_init` zeroes, `ctr_add` adds to (atomic, modulo 2^32) and `ctr_wait` spins on while
`word cmp bound` holds (a counter wait does not stop its role trace). FAIL:

5. a hang: a counter wait still blocked when no role instance can move in P0-7's optimistic
   progress (`Global.G.progress`: every add takes effect when its event is reached; mbarrier
   waits, named barriers and takes block as for P0-7), e.g. one add too few, or an add that
   waits for what the spinning role does after its spin. The adds reached then bound those
   of every execution that reaches the wait, and the word only grows, so the spin never ends;
6. a word never zeroed: an add or a wait of a word with no `ctr_init` in its CTA;
7. an add or a wait that sound happens-before (Ledger.lean `surelyBeforeAll`, without the
   lockstep credit) does not order after the `ctr_init` of its word, zeroed once (the zero
   store may erase the add; the spin may read the word before it is zeroed), e.g. an add
   before the cluster barrier that follows the zeroing.

UNDECIDED: such an add or wait of a word zeroed more than once (a reset on purpose, which the
model does not follow: it sums every add); a word whose adds, summed as integers, reach 2^31
while a signed test reads it, or 2^32 (it may wrap, so a released spin need not stay
released); and, as for P0-7, a
cluster whose barrier ledger does not converge or a progress analysis without fixpoint (the
hang and order lines become `not decided`). Notes: adds beyond what the word's waits need.
P0-2 does not decide which add releases which wait: with one adding thread the word takes
its values in that thread's order.

UNDECIDED (`TripCount.undecided`, a `not decided on this input` line per static waiter and
slot): a static waiter with no wait, arrival or transaction event on a slot that completes
and receives TMA bytes, while another role waits on the slot. The barrier events cannot tell
a missing wait of that role from the slots of one array split between roles by design
(replicated or ping-pong consumers, each waiting on its own slots), so P0-2 is refuted
without a certain counterexample there; the other rules' lines stay certain. On a P0 KIR
with `spins` (spins on shared memory the translation dropped, assumed to end) lkv.py
reports a PASS as UNDECIDED ("Undecided specs: spins on shared memory").

Notes (`TripCount.notes`), with the slot and loc: phases that complete after the
phase a role's last wait needs (e.g. CUTLASS `producer_tail`'s trailing
`arrive_and_expect_tx`, an empty barrier's final releases, a role that consumes
fewer tiles than produced), a trailing partial phase nobody waits for (arrivals
not a multiple of C), and a static waiter with no wait, arrival or transaction
event on a completing slot without TMA bytes.

Rule 2 rationale: a first wait with parity 1 passes on the fresh barrier, so it
needs no completion. A repeated parity that provably re-checks the phase it
already passed (e.g. two users of one shared buffer guarded by the same wait)
needs no new completion, and one that provably skips a phase (a role that waits
only inside its loop body, ordered by other waits) needs two. A stale wait may
return at once (a re-check) or wait for a later phase, depending on timing, so
it counts at its lower bound c: a hang after it is a FAIL only if certain, and
its parity bug is P0-4's certain FAIL. A presumed skip counts at c+2: that is
the phase it waits for if the lockstep contents are right, and if they are not
it is stale, so the hang is a violation either way; the message then names the
presumed skip. For the waited phases and the notes (R < K, lockstep contents,
bytes of a phase) both count at the phase the role presumably meant (c+1 or
c+2). A wait whose next phase surely completed before it needs the phase after
that: a role joining late with parity 0 after phase 2 surely completed needs
phase 3, and a lap past the last completion hangs. The optimistic progress pass
uses the same bounds, so every wait it reports blocked needs arrivals that no
execution of the lockstep model can provide before it (or a presumed skip it
depends on is stale).

## P0-3 output coverage exactly once (`KV.Coverage.Holds`)

FAIL:

- an output tensor (`role: "output"`) that the input's `intended_writes` does
  not name;
- for every output tensor with an intended region (rows of every segment / all
  rows / the listed row ranges, all other coordinates): an intended element no
  plain write writes, or that plain writes write more than once;
- an intended element that part stores write (kir.md change 48: a `gstore` of some
  bytes of each element) and a plain write writes too, or one of whose bytes part
  stores write more than once or never (`Coverage.Ledger.once`: the element is written
  exactly once when each of its bytes is);
- a plain write to an element outside the intended region (a part store's element
  included).

These are checked on inputs that are not elided (`Coverage.Ok`; on an elided
input they are P0-5's). Counts are over all CTAs and roles, so two CTAs writing
one element is a violation. `Coverage.Ok` counts the plain writes of every intended
element; the decision works on intervals of offsets instead (`Coverage.okIv`, proved
to decide `Coverage.Ok`: `okIv_eq`): the intended region as canonical intervals, built
per dim from runs of coordinates, and the offsets the plain writes reach as intervals
(a pointer store's lane runs, a TMA store's box), which, sorted, must merge into the
intended intervals with no two overlapping (lean/KV/Ivs.lean `exactlyOnce`). Its
cost grows with the intervals (lane runs, boxes, runs of intended rows), not with the
elements, and so does the report's: its lines come from the same intervals, listing a
tensor's elements only where its strides overlap or intended rows lie past the row
extent; a tensor that part stores write (kir.md change 48) is decided and reported per
element, on its own (`Coverage.targetOkElems`). A CTA's intervals are sorted with touching
neighbours joined before the run's are (`coalesce`), and where the decision holds the report
has no counterexample line to compute (`Coverage.okIssues_of_ok`). Writes outside the segment of their work item are
P0-1. Two written tensors whose memory overlaps on an input are counted in one: the
input's `views` (kir.md change 31) make one a view of the other, its element o the
other's element o + offset (`Coverage.viewOf`), so an element written once through
each counts twice, and the view needs no intended region of its own (the tensor's
covers both). A view the input names unchecked (its `"unchecked": true`,
`Input.uncheckedViews`) counts the same way where it writes the tensor's intended region;
its plain stores elsewhere are no violation (`Coverage.throughUncheckedView`). The interval
decision adds only the parts of such a store's intervals inside the intended intervals
(`clipIv`).

Intended rows are taken as given, not clipped to the tensor's row extent
(`Coverage.intendedRows`; `frontend/kir.py` checks a listed range only for
`0 <= lo <= hi`). A range or segment that reaches past the extent names elements
outside the tensor: P0-3 reports those no store writes as never written (a TMA
store is clipped at the extent), and a pointer store to one is a P0-1 FAIL.

Notes (`Coverage.notes`; on an elided input P0-5's): `gatomic`/`tma_reduce`
elements outside the intended region (harmless only if the reduction leaves the
values there unchanged), and tensors opted out with
`intended_writes: "unchecked"`.

## P0-4 mbarrier protocol (`KV.Barrier.Holds`)

Per cluster (a CTA without clusters; with complete role traces) and slot (`Barrier.SlotOk`). FAIL:

- a wait parity other than 0 or 1;
- a stale wait: a repeated parity that is neither a provable re-check nor a
  provable or presumed skip (shared notions); a role that changes parity on
  every wait alternates `p0, 1-p0, p0, ...`;
- on a slot that receives TMA bytes, a role whose first wait synchronizes with
  phase 0 (parity 1 on the fresh barrier): it passes before any byte lands. A
  first wait with parity 1 that joins late (phase 1 surely completed before it)
  synchronizes with phase 2 or later and is not one;
- in a waited phase: `expect_tx` bytes != the bytes of the `tma_load`s landing
  in it (`box product x elem_bytes`, clipped or not);
- TMA bytes landing in a phase nobody waits for (beyond the highest waited phase
  R*), or on a slot nobody waits on: no wait synchronizes with that load, so its
  data is read unsynchronized or never, and it may still write shared memory
  after the CTA exits. Typical causes: an arrive before its `expect_tx` (every
  wait returns one phase before its data), an extra completion that shifts the
  waits against the data, a consumer that waits for fewer tiles than are loaded;
- a `tma_load` of a role that arrives or expects on the slot, not covered by
  earlier `expect_tx` bytes of its role in its phase, or whose role issued no
  `expect_tx` on the slot before it (stricter than PTX, which lets the
  transaction count go below zero while a phase is pending; the frontends emit
  `arrive.expect_tx` before the copies), or bytes that cannot be attributed to a
  phase. A lander (a role whose only events on the slot are landings, of
  another CTA or of the slot's own: shared notions) issues no `expect_tx`: its
  bytes need not be covered, the role that arms the slot expects them;
- on a slot an `mbarrier.inval` ends (kir.md change 26) that only the
  invalidating role uses: a `commit_arrive` in a phase none of its waits
  observes (they all precede the inval, `SlotLedger.InvalOk`): its MMAs may
  complete after the inval, undefined in PTX (an mbarrier must have no pending
  arrival when it is invalidated). Its TMA bytes fall under the unwaited-phase
  clause above, and a later event of the role on the slot, or a second inval,
  is a kernel error ("Evaluation errors"), until a `bar_init` of the role starts
  the slot's next lifetime (kir.md change 33), which these clauses decide as a slot
  of its own: a commit or TMA bytes pending at the inval of any lifetime FAIL, and
  so does a wait that carries its parity over from the lifetime before (its phase
  starts again at 0);
- on a slot an `mbarrier.inval` ends that other roles use too (kir.md change
  44), initialized once (a slot initialized more than once stops the evaluation
  at a model limit instead, as does such an inval in a P1 KIR: "Evaluation
  errors"): an event of another role on the slot that surely happens after the
  inval (the inval lies in what sound happens-before puts before that event):
  an mbarrier operation on an invalidated object. P0-4 holds there if every
  event of the other roles on the slot happens before the inval by sound
  happens-before (the ledger's, from the mbarrier waits and arrivals, without
  the lockstep credit, grown from the inval's role up to it and, for an inval
  marked `joined`, from every event of the other roles of its CTA: the frontend
  shows they all reached a CTA-wide barrier after their last mbarrier event
  whose phase the inval's role passed first), and its asynchronous arrivals (a
  `commit_arrive`, an arrive of another CTA) and landed bytes complete before it:
  with K the highest phase that surely completed before the inval, either the
  slot's arrivals number at most `K x count` (phase K completed with exactly the
  first `K x count`) or none is asynchronous, and no bytes land after phase K
  (`Ledger.lean`, "Invalidation"). Anything else is not decided there
  (`Barrier.invalUndecided`), never a FAIL: a commit no wait observes before the
  inval is a FAIL only on a slot its role uses alone (above), where no other
  role's wait can observe it; elsewhere a later commit of its role observed
  before the inval shows its MMAs complete, but the PTX ISA does not order the
  two commits' arrivals (`tests/lean/inval_shared`).

The transaction clauses (`SlotLedger.TxOk`) are judged on the bytes of a phase
(shared notions): they fail only if they fail under every fitting share
assignment tried, because the lockstep model admits each of them.

A lander's phase is a lower bound: the landing cannot complete an earlier phase,
but it can complete a later one if the phase it is put in completes without it.
So (`Ledger.lean`, "Landers"):

- the clauses holding under that attribution prove it: by induction over the
  phases, phase g can only receive the landings put in g (later ones are issued
  after g completed, earlier ones landed in their own phases) and needs all of
  them, so every landing lands where it was put (PASS);
- a failure is certain if it does not rest on the lower bounds: a clause of the
  slot's own roles, a landing whose first possible phase nobody waits for, a
  first unbalanced waited phase that receives fewer bytes than it expects (no
  later landing can reach it), or waited phases whose bytes differ from their
  `expect_tx` bytes in all;
- otherwise (the first unbalanced phase receives more bytes than it expects
  while the totals match) a landing may complete a later phase, depending on
  timing the ledger does not order: P0-4 lists one `not decided on this input`
  line for the slot (`SlotLedger.txUndecided`, `Barrier.undecided`) instead of
  its transaction lines, and is UNDECIDED unless something else is certain. E.g.
  a peer that issues its loads without waiting for the phases before
  (`tests/lean/cluster_pair_prologue` `peer_unordered`). With several fitting
  share assignments the slot is not decided as soon as one of them fails only
  so (`tests/lean/cluster_lander_shares`): a transaction clause fails only if it
  fails certainly under every assignment.

Before a slot is left not decided so, its landings get candidate phases that
balance it (`SlotLedger.roundPuts`: the waited phases filled in order from the
landers in turn, each in issue order, none before the phase after its floor),
and the ledger proves them (`Ledger.lean`, "Landers across rounds"): it adds to
happens-before that a wait for phase k returns only after every landing put in a
phase up to k on its slot was issued, recomputes the floors with it, and keeps
the candidates if every landing's floor reaches the phase before its own and
every such slot's transaction clauses hold. Every such slot of the cluster is
proved at once (the attribution then holds by induction over the run's phase
completions in time: the first one that did not receive exactly its landings
would contradict the floor of a landing issued before it); a slot whose
candidates fail is dropped and the rest proved again; a dropped slot stays not
decided. E.g. CTAs of a cluster that exchange partial sums each round through
two buffers: a peer's next copy into a buffer follows its wait for its own
buffer, which needs this CTA's copy issued after its own wait on that buffer's
previous phase, an order only the copies' bytes carry
(`tests/lean/cluster_peer_rounds` `two_buffers`, PASS; with one buffer a peer may
copy the next round before a third CTA's copy for this one lands: `one_buffer`,
not decided).

"Surely completed before" uses the precise needs (`Ledger.lean`, the arrivals
of other roles that may precede a wait's return instead of their run totals):
in a multicast pipeline every CTA's consumer arrives on every CTA's empty slot,
and the run totals of two such arriving roles order nothing
(`tests/lean/cluster_multicast_pipeline`). Their cuts also use transaction bytes
(`Ledger.lean`, "Bytes carry order"): a phase completes only when its
transaction count is back to 0, so a wait for phase k cannot return before
loads and landings bringing the `expect_tx` bytes that surely precede phase k's
completion were issued (those of each role issued before the arrivals of it that
phase k needs, `SlotLedger.bytesNeeded`). E.g. TLX's cluster launch control:
the rank-0 CTA multicasts each try_cancel response into the other CTA, whose
roles' waits for it are ordered after the try_cancel only by its bytes
(`tests/lean/cluster_clc_response`; before, P0-4 was not decided there). On a
slot with a lander only loads that the wait's own return does not surely
precede count (a load issued after the wait returned lands after its phase
completed): in a cta_group::2 pipeline whose empty slot also counts a second
role's release, the leader's own producer may load the next phase meanwhile,
and those bytes must not stand in for the peer's
(`tests/lean/cluster_pair_two_release`). The cuts are computed from below
(`Ledger.returnCutsBelow`, a least fixpoint): every other role starts at its first
wait and passes a wait only once the arrivals and bytes before the cuts can complete
its phase, sound by induction over time (the first wait past its cut to return would
lack them). Computed from above, a role whose later waits need the waiting role's own
later bytes could still run ahead: CTAs that exchange partial sums each round, each
sending only after its empty slot collected the peers' acknowledgements of the last
round, and each acknowledging only after its own wait for the round's bytes; a sender
that arms no slot then had the peers' acknowledgements credited to nobody, and its
copies were put a phase early (`tests/lean/cluster_ack_rounds` `acked_4`; a sender
that does not wait for the acknowledgements stays not decided: `b_unacked_4`). The
induction needs every landing's bytes to be non-negative: PTX transaction counts are unsigned, and a negative
`expect_tx` or `complete_tx` count stops the evaluation (`unexpected`).

The attribution follows the kernel's issue order whatever the bytes per phase: a
cta_group::2 backward whose prologue also loads K into the first phase (peer
bytes 49152, 16384, 16384, ... on the leader's barrier) balances phase by phase.
Before, a lander had to land the same bytes in every waited phase; no share fit
3 or more such phases, and P0-4 reported a certain FAIL.

The unwaited-phase rule has no bound below K + 1 because none is needed: phases
beyond K + 1 cannot start (phase K + 1 never completes), so every byte lands in
a phase up to K + 1; a load in a completing phase above R* (<= K) and one in the
never-completing phase K + 1 are both loads no wait observes. Only loads count:
`expect_tx` bytes with no load in an unwaited phase are CUTLASS
`producer_tail`'s pending transaction and stay a note.

Notes (`Barrier.notes`): laps, `expect_tx` bytes with no load in a phase nobody
waits for (transaction bytes pending after the last wait, e.g. CUTLASS
`producer_tail`), `expect_tx` bytes on a slot nobody waits on, and each barrier index
outside its array that the evaluation took to the slot its address holds (kir.md change 25,
`Barrier.placedNotes`, once per loc: intended where the compiler folds one array's offset
into another's, a bug of the kernel if its source indexes the array out of range, which the
PTX cannot tell apart). A lap is a
wait after the role's first one on the slot that synchronizes with phase k+2 or
later instead of the phase k after its previous wait, because phase k+1 surely
completed before it; the note names the event that shows it (a wait for that
phase, or the arrive that completes it). It is not a FAIL: parity does not say
which phase a role means. E.g. an MMA warp that waits once per tile on a drain
barrier's empty phase while the compute roles complete three phases per tile
means phases 2, 5, 8 (its parity toggles because three is odd): a lap FAIL would
reject that correct protocol. P0-2 sees the moved phase, so a lap
that waits past the last completion fails there.

## P0-5 mask-elision soundness (`KV.MaskElision.Holds`)

The frontends compile each host-selected flag set separately (constexpr branches
are resolved at compile time), so a mask-elided fast path, e.g. the variant
without masks and tail handling that the host picks for `FULL_TILES=True`, is a
KIR of its own, paired with the inputs whose flags select it. The case names the
flags that select such a path (`case.elision_flags`, `references/kir.md`); an
input that sets one is elided. P0-5: an elided input must satisfy P0-1 and P0-3
(`Bounds.EventOk` on every event and `Coverage.Ok`): the variant the host
selected for it handles it. Inputs that are not elided pass vacuously.

P0-1, P0-3 and P0-5 partition the bounds and coverage violations by input: on an
elided input they, and the P0-1/P0-3 notes, are reported under P0-5 only (the
report's summary line names the elision flags set), so a P0-5 FAIL says the host
selected the elided variant for an input it does not handle (e.g. a partial last
tile: an access past the end, or rows nobody writes), while P0-1 and P0-3
describe the inputs on general variants. An out-of-bounds metadata load is
P0-1's on every input (a scalar read, not an elided mask; it leaves P0-2..P0-5
undecided).

## P0-6 named barriers convergent (`KV.NamedBarriers.Holds`)

A CTA-level named barrier (`bar.sync`/`barrier.sync[.aligned] a{, b}`,
`bar.arrive`/`barrier.arrive a, b`, `bar.red`, also spelled `bar.cta`/`barrier.cta`; PTX
ISA "bar, barrier") completes an instance when `b` threads arrived (no `b`: every thread
of the CTA, and threads that exit
release it, PTX ISA `exit`); `sync` and `red` wait for the completion, `arrive` does not,
and an aligned
barrier is executed by all threads of a warp together, so a warp arrives
with its 32
threads (without `.aligned` each thread arrives on its own: P0-6 counts a warp whose
lanes all reach it alike as one arrival of 32 threads, and lanes that diverge at it are
undecided). P0-6: every named barrier is reached by the warps that take part in
it the same number of times, with the same id and count, every condition deciding that (a
branch around it, a loop exit of a loop holding it, its predicate, id or count) uniform
over them. Violations:

- **F1** a barrier reached under a condition that differs between its participants
  (warps, or the lanes of a warp). E.g. a TLX partition barrier (`bar.sync 3, 128`
  before an async MMA in a 4-warp partition) inside `if (tid & 127) < 32`: one warp
  arrives, the instance never completes.
- **F2** a barrier inside a loop whose trip count may differ between its participants,
  e.g. a spin loop re-reading a strong load: the warps leave it in different iterations
  and pair instances across iterations.
- **F3** a count no participants meet: not a positive multiple of 32, above the CTA's
  threads, or other than 32 x the warps that meet; or ids or counts that differ between
  the warps that meet.

**Pipeline.** The P0-6 KIR (`<spec>.nb.json`, `<kernel>__<digest>.nb.json`; kir.md
change 14) is made from the variant's PTX by the barrier pass of the PTX frontend
(`frontend/ptx/nbar.py`, frontend_ptx.md "The P0-6 barrier pass"), for every variant of
both families, whatever the Layer-1 translation (`--frontend legacy` too) and also where
the P0 translation refuses the variant (e.g. the global-memory synchronization of a
Triton kernel across CTAs), but not for a cluster geometry LKV does not check (below).
Its roles are the warp-specialize roles (TLX/Triton with a
warp-specialize dispatch: `default`, `partition<k>`, padding states' roles included,
in a dispatch that may run no round each worker's region under the default's decision,
`frontend_ptx.md`; CuTe and Triton without one: one role of the whole block), split into
warp ranges wherever a deciding condition is uniform within each warp but not over the
role, so every event is executed by every warp of its role:

- `named_bar` (id, count, sync): a barrier instruction with constant id and count, under
  conditions uniform over its role (exact KIR `if`/`for`/`while` where the frontend has
  exact values); `all` when it names no thread count (`count` is the block's threads);
- `nb_open` (kind, certain, why): one the pass cannot count, reached under a condition
  its participants may not share: `lane` (thread-index values that differ between the
  lanes of a warp), `cond` (a branch or predicate on data that may differ), `loop` (a
  loop whose exit may differ), `operand` (an id or count that is not a constant, or a
  count no warps meet), `dispatch` (barrier 1, the warp-specialize dispatch's fork
  barrier, used otherwise). `certain` when the model admits participants that diverge:
  thread-index constants that differ (an elect.sync leader), or nondet data (a strong
  load, an atomic's result, %clock: warps may read different values, and a spin loop's
  warps leave it in different iterations), for every divergent condition around it, and
  it lies in no repeated region (which may run no pass); lanes of a warp that diverge at
  a barrier without `.aligned` are never certain;
- `nb_rep` (begin/end, key): a region repeated a number of times the model does not fix,
  the same in every warp of the role (a loop, or an arm of a branch, on uniform data the
  KIR does not carry); its key (`<role>@<PTX line>`) is non-empty when the condition is
  uniform over the role before warp splitting too. A role split from one role translates
  only its own warps' path (each branch or predicate whose condition is one constant
  over them takes one arm; some values are held as their instances), so each keyed
  region also has a path signature: the decisions on the paths of the values its
  condition is computed from (data and control dependence, a loop's exits for the
  registers it writes; a value held as the role's own instance is a decision no other
  role shares). Where the signatures of one key differ between the roles split from one
  role, the key (of the begin event; an end event's key is not read) gets `#<n>`, and
  regions whose conditions came by different paths never pair.

**Decision** (per input and CTA; `KV.runNb`, theorem `KV.Holds .namedBarriers`):

- a reached `nb_open` marked certain is a certain violation (F1/F2), one not marked
  certain leaves P0-6 UNDECIDED, and so does one inside a repeated region (it may run no
  pass), unless the witness run below reaches it certain;
- a count that is not a positive multiple of 32 or exceeds the CTA's threads is a
  certain violation (F3; the frontend reports those as certain `nb_open`s, and
  `frontend/kir.py` rejects a `named_bar` whose count is not a positive multiple of 32, so
  on a valid KIR only the second check can fire; the decision keeps both), UNDECIDED
  inside a repeated region;
- the pairing: one operation of each role in turn (lockstep); an instance of barrier b
  opens with the count of its first operation, collects the arriving roles' threads and
  completes at its count, releasing the roles that wait on it; an instance whose
  operations all name no thread count also completes once every role outside it has ended
  (its threads exited). The warps of a role arrive independently, so an instance that
  roles complete (also a role alone at its count) while a role outside it still uses the
  barrier could have been completed by other warps: P0-6 is UNDECIDED there. While only
  `sync` operations have run, each warp blocks in each one, so every instance holds
  exactly one operation of each warp that completes it; with that stop the pairing is
  forced: a count mismatch (F3) or roles that wait forever (a count above the threads
  that reach it, a different number of syncs per warp, a cycle between two barriers)
  found before any `arrive` ran is a certain violation (an `arrive` the CTA would reach
  only later changes nothing: `tests/lean/nb` `short_arrive_after`), unless a blocked
  role waits inside a repeated region or on an instance whose operations only partly name
  no thread count and whose other roles all ended (UNDECIDED).
  Producer `arrive`s pair with consumer `sync`s across roles (CuTe/CUTLASS warp-group
  barriers). A role that arrives again on an open instance it already arrived on (an
  `arrive`, then another operation on the same barrier) joins that instance when the
  other roles cannot complete it without it: their threads that may still arrive before
  they block on it (each role up to its first `sync` on the barrier; none for a role that
  waits on it) do not reach the count, so its arrival lands there whatever the timing
  (e.g. a warp that arrives and then syncs on one 160-thread instance with three other
  warps, `tests/lean/nb` `arrive_double`). Otherwise it is held until the instance
  completes and arrives on the next one: the **warp-ahead reading**, an assumption
  (below). The summary line counts the arrivals the reading holds or may hold: every
  `arrive` after which its role uses the barrier again while the other roles could
  complete the instance without it (the lockstep order may complete the instance before
  that next operation and so hide the reliance). A pairing that may still depend
  on timing leaves P0-6 UNDECIDED: more arrivals than the count, an instance an arrive
  leaves incomplete when every role has ended, a role held for an instance that never
  completes, or a mismatch or wait forever after an `arrive` ran (a wait forever also
  while an arrival is held);
- an `nb_rep` region is paired once (it may run any number of passes, also none). A
  barrier that only one role uses may lie in one (repeating it repeats complete instances
  of that role alone). A barrier several roles use may lie in one only if every region
  around each use has a key (a region of the role before warp splitting whose condition
  is uniform over that whole role, so the roles split from it repeat it alike), and every
  instance must be formed by operations of one nest of regions, or all outside every
  region: then one pass pairs every pass. Otherwise P0-6 is UNDECIDED. A mismatch or a
  wait forever inside a repeated region is UNDECIDED, not FAIL (the region may run no
  pass), and so is a wait forever while any blocked role waits inside one;
- a CTA with a stopped role trace (an out-of-bounds metadata load, an `assume` that does
  not hold) is not paired, and its repeated regions are not judged (both need every
  role's whole trace): only the checks of single events that ran (a reached certain
  `nb_open`, a count) apply there (the "Undecided specs" sections).

P0-6 is the same on every input of a variant unless input-dependent control (exact KIR
`if`/loops on params, CTA ids and recorded metadata contents) decides reach. A TLX/Triton
launch with a preferred cluster geometry is checked in both geometries (`<spec>` and
`<spec>@cluster<dims>`, whatever the translation): the cluster rank can decide reach. A
CuTe launch with a preferred cluster and a TLX/Triton launch whose function's required
cluster differs from its cluster dims are refused for P0-6 too, as for P0 and P1. It
counts toward the outcome and the exit status like the other P0 specs.

**Uniformity: what a PASS rests on** (trust base; frontend_ptx.md "The P0-6 barrier
pass" has the rules). A value is uniform over a role when it is equal in all its threads:
an exact expression whose thread-index instances fold to one value over the role, or
data the pass classifies as uniform:

1. kernel parameters, constants, ctaid, cluster rank (exact), and what a worker reads from
   the default's warp-specialize captures where the P0 translation's rules forward it (a
   value of the launch every thread of the default stores before its first fork barrier
   that no shared write may overwrite before the workers read it; a write without static
   bounds is assumed per input to miss it, a KIR `assume` that leaves the input undecided
   where it does not hold; frontend_ptx.md "The P0-6 barrier pass"): exact, so loops it
   bounds are exact KIR loops;
2. a weak global load, at an address uniform over the role, of a tensor the kernel never
   writes (`translate.writes`, ignoring stores of shared memory only; a value loaded with a
   type of 32 bits or less is **assumed** to be no pointer, so an index read from memory
   does not make every tensor a possible store target; tensors are told apart by name:
   that no other tensor argument shares the storage of a written tensor is **assumed**,
   only metadata tensors are checked for it). Where the dump recorded the
   tensor's contents (a 1-D contiguous integer tensor, a view included, that holds no
   stale data and shares no storage with a written tensor) the load is exact, a metadata
   `load` Lean evaluates on each input's contents, as in the P0 translation (the same trust:
   the recorded contents are what the kernel reads); then loops bounded by such data are
   exact and Lean counts their passes;
3. shared-memory data at a uniform address (a weak `ld.shared`, a generic load of a
   shared address; `ldmatrix` at a uniform address is the same in every warp, per lane;
   a worker's read of a warp-specialize capture item 1 does not forward too),
   and the CLC response: **assumed** written before a synchronization every reader
   passed, so every reader sees the same value;
4. **published values**: the value a spin loop accepted (the loop re-reads a location
   with strong loads at an address uniform over the role until its exit test accepts
   the value; a loop LLVM rotated, `if accept(v0) skip; else spin`, counts when the If's
   test is the loop's acceptance test on a strong load of the same address): **assumed**
   published once by its producer (a write-once slot, a tagged word whose tag is written
   once), so every reader accepts the same value. Published is the register that holds
   the accepted value as loaded (or a copy of it) at every exit of the loop; a value
   computed from it inside the loop (e.g. combined with the lane index) is data that
   decides no certain divergence. The spin loop itself repeats a number of times that
   differs between readers (F2 if it holds a barrier). A producer that changes an
   accepted value (e.g. a counter compared with `>=` and then used) breaks this
   assumption;
5. a warp collective over lanes: `redux`/`vote` of data the same in every warp per lane
   (or uniform) is uniform; `shfl.sync.idx` from one lane is uniform over the warp (each
   class also records whether the value is alike in corresponding lanes of every warp of
   the role before warp splitting, so such a collective keys the split roles' regions);
6. values in a loop translated by classes: a register uniform at every entry and back
   edge is a fresh uniform symbol (its exact uses stay exact; no KIR expression reads
   it); so is, in a loop translated exactly, a register uniform at every entry and back
   edge whose value holds such a symbol, if it is dead after the loop and no branch or
   mask around a barrier, nor an exit of a loop holding one, is computed from it (else
   that loop is translated by classes; frontend_ptx.md "The P0-6 barrier pass").

Not uniform: strong loads (`.volatile`, `.relaxed`, `.acquire`, `.cv`) of global or
shared memory, atomics' results, `%clock`/`%globaltimer`, `mbarrier.test_wait`/`try_wait`
results outside the blocking wait idiom, vote/shfl of values that differ between warps,
thread-index values that differ over the role, and any other data (UNDECIDED, never
PASS).

**What a PASS means.** Every reached named barrier of every CTA pairs into complete
instances under the lockstep pairing, every deciding condition uniform over its
participants under the rules above. A PASS rests on assumptions 2 (recorded metadata) to
4, and, where the summary line counts held arrivals, on the **warp-ahead reading**: no
role runs a whole instance ahead of the others on a named barrier, i.e. a role that has
arrived on an open instance does not arrive on that barrier again before the instance
completes unless no other role could complete it first. This is the analogue of P1-1's
reading of a role of several warps: P0-6 has no mbarriers, and in the kernels checked the
mbarrier waits between a producer's arrives (it waits for its consumers to release a
buffer) are what keeps it from running ahead; a kernel without such an order would pair
instances depending on timing, which P0-6 then does not see. Where an instance of a
barrier without a thread count completes because the roles outside it ended, a PASS
rests on the PTX ISA's rule that exited threads release such a barrier (and on those
roles reaching their end: P0-6 sees no other waits). A PASS says nothing about
mbarriers (P0-2, P0-4), memory ordering or which data the barriers protect.

**Witness run** (kir.md change 23). An `nb_open` that would be certain but lies in a
repeated region is often there because the region's condition is a value that comes
through global memory: a spin loop accepted the value another role or CTA stored, which
that one computed from a fetch-add (a ticket, a claimed work item). For a variant with
such an `nb_open` the barrier pass translates the PTX once more into a witness KIR
(`<spec>.nbw.json`; frontend_ptx.md "The witness pass"), one execution the model
admits, in which those values are fixed: a claim (a fetch-add whose result is used,
issued by one thread of the role and at most one CTA of a cluster, under control the run
fixes) reads its turn in the representative claim schedule of P0-7 (the claiming CTAs
claim in turn; a word whose claims are no outcome of the fetch-adds there, that a write
the run does not fix reaches or that a role also stores to gives its claims no value); a
store of one fixed value to a sync word is recorded; the value a spin accepts is the one
stored value its exit test accepts (the start value 0 included; none: the take blocks;
several, a claimed word or a word a write the run does not fix reaches: the role stops),
and a warp-specialize capture of it reaches the workers (after the fork barriers, which
the witness KIR keeps as barriers of the whole CTA); a branch on `a & d` or `a | d` with
`a` fixed is decided where `a` decides it; a register merged from a fixed and an unfixed
value keeps the fixed one where its arm ran. Where the run does not fix a value that
decides control, the role stops there (its later events are unknown), so a region on
fixed values becomes exact KIR control. Lean evaluates each role of the witness KIR on its
own, as P0-7 evaluates sync tensors (passes until the stores and claimers repeat), and
then decides which events one schedule of the run reaches (NamedBarriers.lean
`witnessReach`), every role running as far as these steps let it:

- a take that read value `v` returns once a store of `v` to its word has run, by a role of
  its cluster or, where the input's co-resident capacity (P0-7's) holds every CTA and every
  cluster of the launch, of any CTA; a take of the start value 0 returns only where no role
  stores to the word;
- a claim runs once every claim of its word that read a smaller value has run, a role's
  second and later claims of a word only where the capacity holds every CTA (the turns of
  the representative schedule need the claiming CTAs resident at once);
- a role's `j`-th operation on a barrier whose operations name one count, outside every
  repeated region, that the threads of the roles using it make up, runs once each of those
  roles has run its `(j-1)`-th one, and a `sync` returns once each has run its `j`-th
  (instance `j` is one operation of each role: the order the warp-ahead reading takes); a
  `sync` on any other barrier never returns;
- an `nb_open` holds its role.

Each step happens in that schedule as it does in the role traces, so the events before the
positions reached run in one execution of the model the witness KIR fixes. A witness KIR's
P0-6 FAILs are its certain `nb_open`s outside every repeated region that this schedule
reaches; every other finding of it is not decided (a count or a pairing finding rests on
traces whose takes may read stores no execution orders before them: `tests/lean/nb`
`wit_cycle`). lkv.py takes only its **FAIL**s: each replaces the UNDECIDED P0-6 verdict of
that input, with a note of what it rests on; a witness FAIL where the P0-6 KIR proves PASS
is an ERROR (the two disagree), and its other verdicts say nothing (a witness KIR checked
without its P0-6 KIR: its PASSes are UNDECIDED). A witness FAIL is a certain violation of
the extracted model under assumption 4 (the taken word is published once: the value a spin
accepts is the one store its test accepts, and no order the P0-6 KIR does not carry, such
as an mbarrier wait between the take and that store, keeps the store from the take), the
start value 0 of every sync word (checked against the recorded contents where no earlier
launch writes the tensor; assumed, and noted, where one does, such as a kernel that zeroes
it), the representative claim schedule where the run claims, and, where the witness pass
does not see some writes of a tensor the run takes (atomics other than claims, reductions
and stores of values it does not fix, at a word that is no value of the launch alone:
`nbar.unseen`; those at a word of the launch alone are seen and leave the word without
value), that those writes supply no value a take accepts; everything else in the run is
what the barrier pass makes it, or stops the role.

**Evidence.** The fixtures in `tests/lean/nb` (`tests/lean/nb/expected.txt`) cover each
rule: uniform and per-input reach (one or two CTAs), the short barrier and the cycle
(FAIL), count mismatches, certain and uncertain `nb_open`s, private, shared and keyed
repeated regions, producer arrives paired with consumer syncs (`pairing`, `forced_pair`,
`arrive_double`), the warp-ahead reading (`arrive_ahead`, `held_cycle`; `pairing` counts
one arrival), a wait forever before any `arrive` ran (`short_arrive_after`: FAIL),
stopped traces (`meta_stop`, `meta_stop_two_roles`: UNDECIDED), instances a role outside
them could have joined (`mix_alone`, `mix_counts`, `mix_groups`: UNDECIDED), a wait
forever while another role waits in a repeated region, in either role order
(`wait_after_rep`, `wait_after_rep_swapped`: UNDECIDED), findings inside repeated regions
(`rep_open_certain`, `rep_bad_count`: UNDECIDED) and barriers without a thread count
(`all_exit`, `all_exit_two`: PASS; `all_counted`, `all_cycle`: FAIL; `all_mixed`:
UNDECIDED) and witness KIRs: a claimed ticket taken back and a store another CTA takes
deciding a certain `nb_open` (`wit_ticket`, `wit_cross`: FAIL, `wit_cross` UNDECIDED without
a co-resident capacity), a take whose store comes only after a barrier the taker reaches
after the take (`wit_cycle`: UNDECIDED; `wit_nocycle`: FAIL), claims against the cross-CTA
order and second claims without a capacity (`wit_turns`, `wit_rr`: UNDECIDED; `wit_rr` FAIL
with one), the first pass's stop at claims of unknown turn (`wit_turn_stop`: FAIL), an
arrive that may complete an instance early and a barrier three roles share
(`wit_arrive_ahead`, `wit_bar_shared`: UNDECIDED), takes of the start value 0
(`wit_take_zero`: FAIL where no role stores to the word, else UNDECIDED), a take no store passes,
two stores pass, a dirty word or a claimed one (`wit_blocked`, `wit_two`, `wit_dirty`,
`wit_take_claimed`: UNDECIDED), claims of a dirty word, of a word a role stores to, or
that are no outcome of the fetch-adds (`wit_dirty_claim`, `wit_claim_stored`,
`wit_excluded`: UNDECIDED) and a select of an unknown value (`wit_unknown`: FAIL where it
selects the known operand, UNDECIDED where a branch reads the unknown one).

**Fails closed** (P0-6 UNDECIDED for the variant, `nb_not_checked`, kind `gap`): control
flow outside cfg.py/regions.py (a loop exiting to two blocks, several rets, several
dispatches; a switch `brx.idx` is lowered to its compare chain as in the P0 translation,
refused only if its index is not provably in range), a call of a device function, roles
that are not warp ranges. Irreducible flow (LLVM tail-merges identical blocks, e.g. the
exits of two inlined spin loops) is made reducible by node splitting, and a loop whose
rotated test leaves the natural loop on one path back to its header gets that path copied
into the loop, as in the P0 translation (`frontend_ptx.md`, "Control flow"); the copies are
counted in `nbar.split_blocks`. An instruction without an op table
row that may be a barrier or a branch is an ERROR (any other only computes data).

## P1-1 TMEM reuse ordered (`KV.TmemReuse.Holds`)

Decided on a P1 KIR with a top-level `tmem` (`kir.md` change 10; written by either
frontend's second translation pass in the PTX translation, `<spec>.p1.json` TTGIR, also
`<spec>@cluster<dims>.p1.json` for a preferred cluster geometry, and
`<kernel>__<digest>.p1.json` CuTe, the KIR P1-2 is decided on, `frontend_ptx.md` "P1
pass"; in the legacy translations by the CuTe frontend only) per input, over the clusters
(a CTA without clusters) whose role traces are all complete.
`#lkv_check_p1 kernel input tmemReuse` prints the report (`KV.runP1 kernel input
[.tmemReuse]`); the theorem is `KV.Holds .tmemReuse kernel input`. P1-1 never changes a
P0 verdict, is reported in its own section of report.md, and does not affect
`lkv.py`'s outcome and exit status with its FAIL and UNDECIDED verdicts unless
`--p1-strict` (then a P1 translation refused by design counts as UNDECIDED); its
ERRORs always count (a failed P1 translation: an internal error of the P1 pass
or invalid P1 KIR; a Lean error; an INCONSISTENT verdict). Variants of the legacy
TTGIR translation are "not checked" (no TMEM events); a refused P1-1 translation is
UNDECIDED with the reason (`frontend_ptx.md` "P1-1 pass", refusals R1-R3, R5-R7 and
R10; legacy CuTe: frontend_cute.md, R1-R9), counted in `totals_p1`.

**Model.** A cell is (CTA, lane, 32-bit column), lane in [0, 128), column in [0,
cols) of the CTA's single allocation (KIR `tmem.cols`). Addresses are absolute
(`tmem.base` `zero`, the CuTe DSL's fake-zero-base idiom: the allocation must be all
512 columns) or relative to the allocation (`tmem.base` `relative`, TLX/Triton: the
base read back from `tcgen05.alloc`'s shared-memory slot plus an offset; any column
count). Every tcgen05.ld/st/cp/mma is one access with exact rectangles, each read or
written (PTX translation: `ir_ops_ptx.md`, "tcgen05"; legacy CuTe: `ir_ops_cute.md`,
"P1 slice"): ld/st 32x32b.xN: lanes [L, L+32) x [C, C+N) of the issuing warp, 16x64b,
16x128b, 16x256b: lanes [L, L+16) x 2N, 4N, 8N columns, 16x32bx2: two rectangles of
lanes [L, L+16) x N columns, at the address and at the address plus its immediate, twice
the columns with .pack::16b / .unpack::16b (PTX translation only; legacy CuTe: 32x32b.xN); cp
(write) 128x256b: lanes [0, 128) x [C, C+8), 128x128b, 64x128b.warpx2, 32x128b.warpx4:
lanes [0, 128) x [C, C+4) (legacy CuTe: 32x128b.warpx4 only); shift: a cp writing lanes
[0, 128) x [C, C+8); mma (M and N from the instruction descriptor, legacy CuTe: f32
only; cta_group::2: in each CTA of the pair, M = 256 or, with N / 2 columns, M = 128):
D lanes [0, 128) x [C, C+N) (always a write), A from TMEM [C, C+8) (read; K x bits =
256 per instruction), and the scale factors (read, all 128 lanes, from the floored SF
column): SFA 4 columns, SFB 4 columns per 128 rows of N (8 for N = 192 or 256), the
CuTe DSL's TMEM SF layouts.

**Completion** (PTX ISA, tcgen05 memory consistency). An ld/st completes at its
role's next `tcgen05.wait::ld/st` of the matching kind (never if none follows; a
register dependency does not prevent a WAR hazard). A cp/mma completes when a
later `tcgen05.commit` of the same thread has landed; a landing is seen only
through a wait that surely returned and needed it: if a wait needs m arrivals of
role r on an mbarrier slot on which every arrival of r is a commit, the m-th
commit event of r or a later one landed, so every cp/mma of r before the m-th
commit event completed (m landed arrivals come from m distinct commit events). A
plain arrive after a commit, a slot on which r also arrives plainly, and
`tcgen05.wait::st` after a cp complete nothing. cp/mma roles are one warp (trust
item: the commit is issued by the lane the cp/mma lowering elects).
Maybe accesses (KIR change 45): an ld/st or wait in an arm of a branch on data, which
the frontend runs as if taken (the arm holds no other event), is `maybe`. A maybe
access whose completing wait follows it in its arm (`"arm"`) completes at the role's
next wait of its kind (the arm's: its events are contiguous); every other access
completes only at a wait that is not maybe. So a maybe wait completes nothing outside
its arm, and the completions of the accesses that surely run are the same whether or
not an arm runs: the theorem, decided with the maybe accesses present, also holds
when an arm does not run (it removes accesses only). `pairs` keys the `"arm"` accesses'
runs apart from the others' (an `"arm"` access may complete before a plain one before it,
and the searches need `done` monotone in a run).

**Happens-before** uses the P1 ledger (`Run.ledgersP1`: Ledger.lean's `ledger`
with `precise`; P0-2 and P0-4 keep the default) and named barriers, over role
traces. Every mbarrier wait, arrive and commit of a role of several warps is
issued by every warp of the role. The P1 pass makes that so (the PTX translation
for both families, frontend/ptx `SplitWarps`; the legacy CuTe translation,
`interp.Translator._p1_split_by_issuers`): a role whose warps issue such an
event only in part (a thread-0 arrive or wait) is split into runs of issuing and
non-issuing warps, each translated again as a role of its own, and one issued
under a runtime lane condition is refused (R7). Any lane issues for its warp
(warp granularity, like the warp-collective tcgen05 ops); frontend/kir.py
rejects a P1 KIR whose arrive gives fewer arrivals than its role has warps.

The warps of a role need not be at one point, so a role's arrive event is
credited per warp (**partial credit**, `KV.creditArrivals`). If a phase needs m
arrivals of a role of several warps, the m-th one belongs to some arrive event e
of the role: some warp issued e, so the role's waits before e returned and their
phases completed. Every warp issued e only if m takes more of e's n arrivals
than all warps but one can give, `m - (arrivals before e) > n - s`, with s the
least arrivals each warp gives: 1 for an mbarrier arrive in `sound` (every warp
issues it), n / warps in `lock`, and 32 for a named-barrier arrival (every
thread arrives). Otherwise every warp issued only the role's previous arrive
event. An ld/st completes only when every warp of its role passed its wait
(`Hb.every`); the cp/mma landing rule is for one-warp roles anyway. The P1
ledger's own classification (skips, laps) credits arrivals the same way, and
counts a waiting role's own earlier arrivals as surely before its wait only if
the role is one warp. A `bar.sync` of the role before each arrival does not
change this: the phase may still complete without one warp's arrival. E.g. one
8-warp compute role arriving 8 per event on a count-8 slot, and compute roles split
into 1 + 3 warps on a count-4 slot (each needed for its exact share by
`needsWith`), are credited whole. Two closures are computed before
every access, incrementally per role (`TmemReuse.saturateP1`):

- `sound` decides PASS. Waits count at their sound phase lower bounds
  (`minPhase`: re-checks, stale waits and presumed skips at c, skips at c+2,
  laps and late joins at the moved phase). A wait that returned for phase k
  needs, of each arriving role r, `k x count` minus the other roles' arrivals
  that may precede its return (`SlotLedger.needsWith`, `mayBeforeReturn`), not
  minus their arrivals over the whole run (`needs`, which P0 uses): an arrival
  of role o may precede the return only if o issues it before `returnCuts`' cut
  of o, the first event of o that surely follows the return (o's own events
  after a wait of o that cannot return first, because the arrivals that may
  precede the return cannot complete its phase bound; a fixpoint of cuts that
  only move down). The P1 ledger classifies waits with this closure too,
  so it finds more laps and skips than the P0 ledger. Where several roles arrive
  on one slot in a pipeline (e.g. compute warps split into roles of 1 and 3
  warps), this gives each role's exact share without assuming one.
- `lock`, the lockstep reading at its most generous, separates F1 from
  undecided. Waits count at `lockPhase` (presumed skips at c+2; at least the
  previous wait's `lockPhase`, +1 after a parity change; laps the lockstep
  credit shows), and a role's need is at least its largest fitting lockstep
  share of every completed phase up to k (`SlotLedger.lockNeeds`). Taking each
  role's largest share mixes the fitting assignments, so a pair `lock` cannot
  order is unordered under every one of them. Partial credit counts each warp's
  equal part of an arrive (the most it surely gives). A stale wait keeps its
  lower bound c (it may return at once).

Named barriers: the j-th `bar.sync` of a role on id b waits for phase j of b,
and phase k needs `k x count - sum over the other roles o of cap_o(k)` arrivals
of a role, with `cap_o(k) = min(total_o, k x threads_o)` if o only uses bar.sync
on b (a thread blocked in bar.sync arrives at most once per phase) and `total_o`
if o uses bar.arrive. That count assumes every arriving thread is a role's. A
P1 KIR with `cta_threads` above its roles' threads (a TLX/Triton kernel's idle
padding warps, which join a CTA-wide barrier) uses P1-2's rule: a named barrier
whose participants all use bar.sync with one count, their threads summing to it
or the count `cta_threads`, completes phase k with exactly the k-th bar.sync of
every participant (`NamedSlot.exact`; a P1 KIR of either family has `cta_threads`
only where it also decides P1-2: without it, the same credit as the count above);
another one orders only under `lock`. A named barrier whose count changes per phase in
a fixed pattern is exact too (`NamedSlot.chunkExact`): each participant's events on the
id split into chunks, some bar.arrives and then one bar.sync of one count (no bar.arrive
after its last bar.sync), as many chunks in every participant; chunk j names one count
c_j in every participant, the participants' arrivals in their chunks j (one per thread
of the role and event) make exactly c_j, and no c_j is `cta_threads` (idle warps may
take part in a barrier of the CTA's count). Phase j is then exactly the chunks j (a
thread reaches its chunk j+1 only after the bar.sync ending its chunk j returned, and
phase j needs exactly the chunks j's arrivals), so a returned k-th bar.sync shows that
every participant issued its chunk k, up to its k-th bar.sync. E.g. CuTe's epilogue:
`bar.sync id, 128` of four warps, then `bar.arrive id, 160` of the storing warp and
`bar.sync id, 160` of the four. A named barrier id used with two counts in no such
pattern orders nothing.

**Decision.** Two accesses of different roles conflict when some pair of their
rectangles overlaps in lanes and columns and one of them writes. A conflicting
pair is ordered under a closure when one completes before the other is issued
(completion before issue: warps never pipeline each other's tcgen05 ops).

P1-1 holds (the theorem) iff every access is in range and every conflicting
cross-role pair is ordered under `sound`.

| Kind      | Condition                                                                                                                                                                                                                                                                                                                                                                                                                                            |
| --------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| FAIL F1   | a conflicting cross-role pair not ordered even under `lock`, neither of whose accesses follows a wait the P1 ledger finds blocked in its role (else U2): a timing-dependent TMEM race in the model under every fitting reading of the lockstep contents                                                                                                                                                                                              |
| FAIL F2   | a rectangle outside lanes [0, 128) or columns [0, cols)                                                                                                                                                                                                                                                                                                                                                                                              |
| FAIL F3   | an ld/st outside lanes [32 (w mod 4), +32) of its warp w                                                                                                                                                                                                                                                                                                                                                                                             |
| undecided | a role trace stopped (an out-of-bounds metadata load, an assumption that does not hold); F1 pairs while a named barrier id is used with two counts in no fixed per-phase pattern (not chunk-exact, above), or in a cluster whose ledger does not converge; or (U1) cross-role pairs ordered under `lock` but not under `sound`, or U2 pairs (below), when no certain counterexample (F1 with consistent named barriers, F2, F3) exists. First line `not decided on this input`; U1 and U2 pairs are listed as counterexamples (U1: `ordered only under the lockstep contents of the ledger`) also when the input FAILs anyway |
| undecided | U2 a conflicting cross-role pair not ordered even under `lock`, one of whose accesses follows a wait the P1 ledger finds blocked in its role (`P1Cta.firstBlocked`): in the lockstep model that access never runs, so the pair may never run (P0-2 reports the hang); P1-2's U4. Its line names that access (`... but the <inst> at <loc> follows a wait the P1 ledger finds blocked`)                                                               |
| undecided | U3 (KIR change 45) a conflicting cross-role pair not ordered even under `lock` (and not U2), one of whose accesses is maybe (above): it may never run (`... but the <inst> at <loc> lies in an arm of a branch on data`); or one that would be ordered under `lock` had every such arm run, its waits too (`completesAny`: a plain access completed only by a maybe wait), which holds on the executions that take the arms (`... unordered unless an arm of a branch on data runs`). An F2 or F3 access that is maybe is undecided too (`... (it lies in an arm of a branch on data ...)`)                                                                                                  |
| NOTE N1   | a same-role pair involving a cp/mma that conflicts, is not a PTX pipelined pair (mma A/SF read -> mma D or cp; mma D -> mma D at the same address and shape; cp -> mma A/SF read at the same address; ld/st -> ld/st) and is not separated by a completion of the first                                                                                                                                                                              |
| NOTE N2   | an intra-role cross-warp ld/st pair with no bar.sync of the role between the first one's completion and the second (only the lockstep reading of a role orders it)                                                                                                                                                                                                                                                                                   |
| NOTE N3   | the P1 ledger finds a blocked wait: happens-before after it is vacuous; a pair unordered even under `lock` with an access after it is U2, not F1                                                                                                                                                                                                                                                                                                     |

Lines are located at the non-MMA access that writes (else the other), with the partner,
both rectangles and why neither direction is ordered (a U2 line names the access that
follows the blocked wait instead); one line per (line, partner line) and cluster (a CTA
without clusters) with a count of the other pairs there. An MMA access is located where
its line info puts it (in a CuTe DSL kernel, the DSL helper that emits it); its `site`
is the closest preceding location in another file, the kernel line that reached the
helper (none under DSL 4.4.2, whose PTX names one file). The U1, then the U2 lines of
each cluster come after every F1, F2 and F3 line; with nothing certain, one `not decided
on this input` head line before them counts the U1 pairs (`N conflicting pair(s) of TMEM
accesses are ordered only under the ledger's lockstep contents ...`), the U2 pairs (`...
are unordered, but one access of each follows a wait the P1 ledger finds blocked ...`)
or both, and ends with `P1-1 is proved only if sound happens-before orders every pair`.
The summary's P1-1 part (`N TMEM accesses, M conflicting pair(s) classified (K ordered
only under the lockstep contents), ...`) adds `, J unordered after a blocked wait` in
the parentheses where J > 0.

**What a PASS means**: every pair of TMEM accesses of different roles in the
extracted model that touch a common cell, one writing, is ordered under mbarrier
and named-barrier happens-before over the role traces, with the P1 ledger's
sound phase lower bounds and needs (never its lockstep contents). Each mbarrier
wait, arrive and commit of a role is issued by all its warps (the P1 pass splits
roles so, above), and an arrive counts as every warp's only when the phase needs
more of its arrivals than all warps but one give (partial credit, above).
`TmemReuse.Holds` is stated over the window search (`TmemReuse.pairAgg`, which tallies the
pairs `TmemReuse.pairs` lists): that it misses
no pair is argued in its docstring and tested against the all-pairs reference
(`KV.SelfCheck.tmemPairsRef`) on every input of the fixtures that decide P1-1 but
`p1/s2t_drain_scale` (the self-check, `design.md` "Layer 2"), not proved. What
stays assumed is that no warp of a role runs so far ahead that its own later
arrivals on a slot stand in for another warp's earlier ones (a phase completes
on a count, whoever arrives); it is not checked. Also assumed, not checked: for
addresses relative to the allocation, that `tcgen05.alloc`'s slot holds the
allocation's address when it is read back (no other role writes it), and, in a P1
KIR without `cta_threads`, that every thread arriving on a named barrier is a KIR
role's. Intra-role cross-warp TMEM pairs are notes (N2). It does not check tcgen05
fences (the kernels checked so far have none; the ISA's canonical cross-thread pattern
needs `fence::before_thread_sync` / `after_thread_sync`), TMEM allocation lifetime
(access before the alloc or after the dealloc), same-role hazards (notes), or
shared-memory reuse. Write "P1-1 holds for case C, inputs I, at REV".

**Evidence.** The fixtures in `tests/lean/p1` model the pattern P1-1 was written for, a
block-scaled attention backward in which the MMA warp's scale-factor copy into a TMEM
region races the compute warps' load of that region: `s2t_race` (no barrier orders
them: FAIL from the second m-block on), `s2t_drain` (a drain barrier orders them:
PASS), the persistent-handoff and split-role variants around them, `ranges_relative`
(addresses relative to a 256-column allocation), `named_chunks` (a named barrier with
counts 128 and 160 in turn, as in CuTe's epilogue: chunk-exact, it orders the pairs,
FAIL for a copy between the 160 arrive and sync) and `hang_vacuous` (an unordered copy
and load: undecided, U2, where one of them follows a wait nothing arrives on; FAIL where
neither does) (`tests/lean/p1/expected.txt`). The
end-to-end TLX case `tests/e2e/cases/tmem_reuse_tlx.json` (an MMA warp overwriting a
TMEM accumulator the default partition still loads, with and without the drain
barrier) runs the race through the real frontend.

## P1-2 async store sources reuse ordered (`KV.StoreReuse.Holds`)

Decided on a P1 KIR whose top-level `p1` names P1-2 (`kir.md` change 15; either
frontend writes it in the PTX translation, its default, for every variant with a bulk
store: `<spec>.p1.json` TTGIR, also `<spec>@cluster<dims>.p1.json` for a preferred
cluster geometry, and `<kernel>__<digest>.p1.json` CuTe, the KIR P1-1 is decided on,
`frontend_ptx.md` "P1-2 pass") per input, over
the clusters (a CTA without clusters) whose role traces are all complete.
`#lkv_check_p1 kernel input storeReuse` prints the report (`KV.runP1 kernel input
[.storeReuse]`); the theorem is `KV.Holds .storeReuse kernel input`. Like P1-1 it never changes a P0 verdict, is
reported in its own section, and counts toward `lkv.py`'s outcome only with
`--p1-strict` (its ERRORs always count). The legacy translations do not check it
(their variants are `not_checked` for P1-2).

**Model** (PTX ISA 8.7 to 9.5, identical wording; sections "Completion Mechanisms
for Asynchronous Copy Operations", "Bulk async-group completion mechanism",
`cp.async.bulk.commit_group`, `cp.async.bulk.wait_group`). Once a bulk
asynchronous copy is initiated, modifying its source or its tensor descriptor
before it completes is undefined behavior. A bulk store S is a
`cp.async.bulk.tensor.Nd.global.shared::cta.bulk_group` or
`cp.reduce.async.bulk.tensor` (TMA store or reduce) or a non-tensor
`cp{.reduce}.async.bulk.global.shared::cta.bulk_group`, issued by one thread t
(`bulk_store`: t's warp and lane, or the elected lane of an `elect.sync`; a store
several lanes of a warp execute, e.g. a CuTe DSL TMA store by a whole warp, which ptxas
issues once per distinct operands, is one `bulk_store` per executing lane with its
operands, each completing at its own lane's waits: more stores to order, never fewer). S
joins t's open bulk async-group, which t's next `cp.async.bulk.commit_group`
closes (groups are per thread and complete in commit order). t's
`cp.async.bulk.wait_group{.read} N` returns once all but the N most recent of t's
committed groups completed; with `.read`, once their operations "completed
reading from their source locations" and the ISA's `.read` text also lists
"reading from the tensormap" (`wait_group` section). So both the source and the
tensormap of S are free at the first wait W of t after S that follows at least
N + 1 of t's commits after S (`Store.done`, `.read` or not), or never. The
frontend checks that every issuing thread of a role's bulk stores executes each
commit and wait event of the role (a wait or commit of warp 0 only covers its
elected lane, as Triton emits around a descriptor copy), so t's events are the
role's; `wait_group.sync_restrict::proxy::async` (PTX 9.5: orders only
async-proxy accesses) is refused.

**Conflicts.** A write X conflicts with S if it writes shared memory of S's CTA that
overlaps S's source bytes (F1: `smem_write`, the bytes of st.shared, stmatrix,
atom/red on shared memory, generic stores to it, the landing of a TMA, bulk or
cp.async load, and st.async, red.async or a shared::cluster bulk copy or reduce from
another CTA of the cluster), or writes the 128-byte tensormap S reads (F2:
`tmap_write`, the warp-collective `tensormap.cp_fenceproxy` into the global slot of
an in-kernel descriptor; a host descriptor lives in param space, which the kernel
cannot write; the frontend refuses a global store or atomic into a buffer that holds
the tensormaps of bulk stores). The pair is ordered if S completes before X (W
happens before X in every thread executing X) or X happens before S is issued. An
asynchronous write X (a load's landing) happens before S is issued only if the bytes
of its mbarrier show it complete (`StoreReuse.landed`): X's load t (the role's next
transaction event on the slot X names, `smem_write`'s `bar`/`idx`, in X's CTA or
with `leader` in its pair leader's, only gload footprints and other landings on that slot
between: the messages of one Triton TMA block, whose one `tma_load` carries their bytes after
the last) may land before
the return of a wait W on that slot that surely returned before S is issued
(`returnCuts`: positions from which every event surely follows that return), and the
loads that may land before that return bring no more bytes than the `expect_tx`
bytes phases 1..k surely hold, k W's phase bound (`bytesIn`: each role's `expect_tx`
before the last of its arrivals those phases surely hold, `k x count` minus what the
other roles can contribute, a role contributing no arrival after its own wait for
phase k or later). A phase completes only with as many bytes landed as expected (PTX
ISA, mbarrier tx-count), so every byte of those loads landed before W returned, X's
included, however the copy splits its complete-tx. Otherwise X may land after S
reads (U3).

**Happens-before** over the cluster's role traces, per role the trace prefix some
thread surely passed (`done`) and the one every thread surely passed (`all`),
saturated from the waits before a point (`StoreReuse.saturate`, the P1 ledger
`Run.ledgersP1` as P1-1's). Every mbarrier wait and named barrier of a P1-2 role is
executed by every thread of it (the frontend splits a role whose warps issue an
mbarrier event in part), or a wait by a fixed set of lanes is passed by the role's other
threads only after a rendezvous with those lanes (the frontend refuses any other wait of
part of a warp: references/frontend_ptx.md, "Partial waits"). So a thread that passed a
position passed the waits before it, or a rendezvous with the threads that did, and
they returned. A wait that returned
for phase k (sound lower bound) needs of each arriving role `k x count` minus the
other roles' arrivals that may precede its return (`needsWith`); the arrive event
holding the last needed arrival was issued by some thread: it raises that role's
`done`. It raises the role's `all` only if every thread of the role issues each of its
arrives (`StoreReuse.everyThread`: `threads_per_issue` is 32 x the role's warps and no
arrive of it is `per_warp`) or that arrive event carries the KIR's `every` (kir.md changes
24 and 39: every thread of the role passed the role's events before it, e.g. every thread
of a role the KIR gives per thread arrives; `StoreReuse.everyAt`, as P1-3), and the phase
needs every arrival of the role that may
precede the wait's return (`may`, its arrivals before `returnCuts`' cut, from which
every event surely follows the return, the cuts also using the bytes a phase needs,
`Ledger.lean` "Bytes carry order": no slack; also on a slot the role arrives on
alone): then all of those arrivals happened, each event's from every thread, so every
thread issued the last of them and passed what precedes it, its own `wait_group`
included. Otherwise the KIR does not say which threads issued the arrivals, unless the
arrive event names its one issuing thread (kir.md change 46, `who`): then that thread
passed what precedes the arrive in its program order (`StoreReuse.Hb.thr`), and a bulk
store it issued (the same lane, not the elected lane) whose completing wait precedes the
arrive completed before the wait returned (`completesBefore`). A named
barrier is exact if every participant uses bar.sync with one count and their threads
sum to it, or its count is the CTA's thread count (`cta_threads`: every thread takes
part, idle warps without a role included), or if its count changes per phase in a
pattern every participant follows (chunk-exact, `NamedSlot.chunkExact`: section
"P1-1", named barriers); its k-th phase is then exactly the k-th bar.sync of every
participating thread (for a chunk-exact one, with its chunk k: the bar.arrives before
it), which raises every participant's `all` to its k-th bar.sync. Another named barrier
orders nothing in the sound reading (threads outside the roles may take part, so what
a phase needs of a role is unknown). The issuing thread's own program order orders W
before X if X is t's own write (the same lane, or both the elected lane of the warp:
`elect.sync` elects the same leader for the same membermask), and X before S if X is
t's own or a warp-synchronizing write of t's warp (stmatrix, the warp-collective
cp_fenceproxy: t leaves it only after every lane executed it). Warp syncs (KIR
`warp_sync`, kir.md change 20: a `bar.warp.sync` or `elect.sync` with the full member
mask that every lane of every warp of the role executes) order the lanes of a warp: no
lane leaves one before every lane of its warp executed it. So a warp sync of t's role
strictly between W and X orders W before X, and one strictly between X and S orders X
before S (a landing X only by its issue, which still needs its mbarrier's bytes), if X
is a write of t's warp, whichever of its lanes (`Ctx.warpSyncBetween`). In a role of one
warp a thread past a warp sync shows that every thread of the role executed it: the
role's warp syncs are an exact named barrier of that role alone (`warpSlots`: count 32,
phase k its k-th warp sync; not reported or counted with the named barriers), which
raises the role's `all` in every role's closure, also through its arrives (an elected
lane's arrive after `elect.sync` shows that every lane passed what precedes the
`elect.sync`, its `wait_group` included). In a role of several warps a warp sync orders
the lanes of each warp, not the warps. Landings carry order too: on a slot whose lander
attribution is proven (section "P0-4": every landing of a lander lands in the phase it is
put in), a wait that returned for phase k saw every landing put in phases 1..k land, so its
issuing thread had issued it before: that raises the lander role's `done` past its last such
landing (`StoreReuse.landsCover`; never `all`, as one thread issues a copy; in a role of one
warp a warp sync before the copy then raises `all` as above), as the ledger's own floors use
it (`Ledger.lean`, "Landers across rounds"). E.g. a peer CTA's next copy into a buffer
follows this CTA's reads of it when the peer issued it after a wait that needed this CTA's
later copy (`tests/lean/p1_3` `peer_rounds`), or a role that only loads into a slot another
role arms wrote a store source before its load (`tests/lean/p1_2` `lander_handoff`). A write of another fixed lane of t's warp that
t's program order would order, with no warp sync between, is undecided (U2), not a FAIL:
a warp-synchronizing instruction the KIR does not keep (`shfl.sync`, `vote.sync`,
`redux.sync`, `match.sync`) may order it.

The lock reading separates FAIL from undecided as P1-1's: waits at `lockPhase`,
needs of at least the largest fitting lockstep share, named barriers that are
not exact needing what the other roles' arrivals leave of the count, and every
credited arrival taken as every thread's of its role; also bytes carry order: a
wait that returned for phase k saw the bytes of phases 1..k land, so the loads
that brought them were issued before it returned, each role's loads on the slot
up to its lockstep share of those bytes (its load bytes spread evenly over the
slot's completed phases, `StoreReuse.loadsCoverLock`), taken as every thread's.
A landing issued before the store in the lock reading is undecided (U3), not a
FAIL: it may complete before the store reads.

**Decision.** P1-2 holds (the theorem) iff every conflicting pair is ordered in
the sound reading, no store's bytes meet a run of its KIR `misses` (U5 below) and no
tensormap a store of one cluster reads is written by another cluster.

| Kind      | Condition |
| --------- | --------- |
| FAIL F1   | a shared-memory write overlapping a store's source, unordered even in the lock reading and not undecided by U2-U4 below (no same-thread order the KIR cannot pin down might order it, it is no landing issued before the store in the lock reading, and neither event follows a blocked wait) |
| FAIL F2   | the same for a write of the tensormap a store reads; also a tensormap that a store of one cluster reads and another cluster writes (no happens-before across clusters), unless the store or the write follows a blocked wait (U4) |
| undecided | U1 a pair ordered only in the lock reading; U2 a pair the issuing thread's own program order might order, which the KIR cannot pin down (a fixed lane of the issuer's warp and the elected issuer, a warp-synchronizing write of its warp after the completing wait, or another fixed lane of a fixed-lane issuer's warp with no warp sync between, which a warp-synchronizing instruction the KIR does not keep, such as `shfl.sync`, may order); U3 a load's landing issued before the store (in the sound or the lock reading) that its mbarrier's bytes do not show complete before the store is issued; U4 a pair unordered even in the lock reading (a tensormap pair of two clusters too) whose store or write follows a wait the P1 ledger finds blocked in its role (in the lockstep model it never runs: the pair may never run; P0-2 reports the hang; P1-1's U2); U5 a store whose bytes, `[src, src + bytes)` with `src` read signed, meet on the input a run of its KIR `misses` (kir.md change 19: shared bytes written outside the P1-2 events, e.g. an mbarrier object or a write under a data predicate, that the frontend could not keep off a source without static bounds): their order with the store's read is not modeled (the role's trace goes on, so this decides nothing else); F pairs while a named barrier id is used with two counts in no fixed per-phase pattern (not chunk-exact) or in a cluster whose ledger does not converge; a stopped role trace. First line `not decided on this input` |
| NOTE N1   | a bulk store no wait of its issuing thread completes before its role ends |
| NOTE N2   | the P1 ledger finds a blocked wait: happens-before after it is vacuous |

Lines are located at the write, with the store, its source bytes (and
tensormap), the issuing thread and why neither direction is ordered; one line
per (write line, store line) and cluster (a CTA without clusters) with a count of
the other pairs there. A U5 line is located at the store, one per (store line, run) and
cluster with a count of the other stores there: `not decided on this input: the <store>
meets <sym> [lo, hi), bytes written outside the P1-2 events (<what>): their order with
the store's read is not modeled`. With nothing certain, the `not decided on this input`
head line counts the undecided pairs, the U5 stores (`N bulk store(s) read shared bytes
written outside the P1-2 events, in an order with those writes the KIR does not give`)
or both, and ends with what a proof needs (`P1-2 is proved only if sound happens-before
orders every pair and no store's source meets such bytes`, each part where it applies).
The summary's P1-2 part (`P1-2: N bulk store(s), ...`) adds `(M meeting shared bytes
written outside the events)` to the stores where M > 0.

**What a PASS means**: in the extracted model every write of shared memory that
overlaps the source of a bulk store, and every write of the tensormap it reads, is
issued after a `cp.async.bulk.wait_group{.read}` of the store's issuing thread
completed its group and that wait happens before the write (mbarrier and exact
named-barrier happens-before, the issuing thread's program order, warp syncs), or
happens before the store is issued, and no store's source meets the shared bytes
written outside the events that its KIR `misses` lists. `StoreReuse.Holds` is stated
over the cursor search (`StoreReuse.pairs`): that it misses no pair is argued in its
docstring and tested against the all-pairs reference (`KV.SelfCheck.storePairsRef`) on
every input of the fixtures that decide P1-2 (the self-check, `design.md` "Layer 2"),
not proved. Trust items: the `.read` reading above (a reading of the ISA text,
`wait_group` section: if a `.read` wait did not cover the tensormap read, a fix that
waits with `.read` before a descriptor rebuild would PASS wrongly); `elect.sync`
electing the same lane for the same membermask (ISA `elect.sync`); the PTX ISA's `.sync`
qualifier read as an order (no lane of a warp leaves a warp sync before every lane of
the warp executed it): an order of execution, as P1-2's other orders are, though only
`bar.warp.sync` is documented to order the lanes' memory accesses too, `elect.sync` is
not; the frontend's write set (`frontend_ptx.md`, "P1-2 pass":
every instruction that writes shared memory is an event, refused, or disjoint from every
store source: provably from one with static bounds, on each input from one without (the
bytes its store's `misses` lists, U5 where they meet); and every global write of a buffer
that holds a store's tensormap is a `tensormap.cp_fenceproxy` or refused); the shared image
of a TMA through a packed sub-byte descriptor (measured on hardware,
`tests/ptx/test_gpu_tma_subbyte.py`); the named-barrier participants being the KIR
roles' threads, idle warps only in a CTA-wide barrier; a role's `threads_per_issue` of
32 x its warps meaning that every thread of it issues each of its arrives (kir.md,
"Roles and statements"; the PTX translation's P1 KIRs: for CuTe the gcd of the threads
that issue the role's arrives, for TLX/Triton 1), which the `all` credit of an arrival
every thread issues reads. Not checked: the source of a
`cp{.reduce}.async.bulk.shared::cluster.shared` copy or reduce into another CTA
(completed through the destination's mbarrier, not a bulk group), the tensormap a
TMA load through an in-kernel descriptor reads (a load completes through its
mbarrier, not a bulk group), the data-ready (RAW) side of an asynchronous write. A
multicast TMA load lands in every CTA of its constant mask, each landing ordered only by
its issue (as a landing that names no mbarrier slot). Write "P1-2 holds for case C, inputs
I, at REV".

**Evidence.** The fixtures in `tests/lean/p1_2` model the patterns P1-2 was written
for: `staging` (an epilogue writing a staging buffer and storing it with TMA, single
and double buffered, with and without the `.read` wait and the named barrier;
`staging_wide`: its CTA-wide barrier without `cta_threads`, undecided), `epilogue` (the
CuTe DSL's store epilogue, one named barrier with counts 128 and 160 in turn: PASS
chunk-exact, FAIL F1 with the `.read` wait after the 160 sync; counts the chunks'
threads do not make, the syncs in another order, a trailing arrive or an extra chunk:
undecided; `epilogue_idle`, an idle warp in the CTA: undecided),
`tmap_rebuild` (a descriptor rebuilt in its scratch slot per work item: unfixed FAIL
F2, fixed with `wait_group 0` + bar.sync PASS, a shared slot across CTAs FAIL),
`handoff` (cross-role through mbarriers: undecided; through a named barrier: PASS),
`every_lane` (a handoff whose storing role's every lane stores, waits and arrives:
PASS; with slack, another role's arrival, undecided; `every_lane_tpi1`,
`every_lane_per_warp`: arrivals the KIR does not show every thread issues, undecided;
`every_lane_mixed`: only the pairs of such a role undecided), `same_thread` (the
issuing thread's program order; writes of the other lanes of a fixed-lane issuer's
warp: undecided, U2, PASS after a `bar.warp.sync`), `warp_syncs` (one-warp roles whose
elected lane arrives after `elect.sync`: PASS, undecided without the warp syncs or with
the storing role's before its `wait_group`; the lanes of one warp of a two-warp role
ordered by its warp syncs: PASS, undecided without the second one, FAIL F1 for writes
of its other warp), `landing` (a TMA load landing in a store
source: complete before the store by its mbarrier's bytes PASS; a store before the
wait, a second load without its own `expect_tx`, or a landing without its slot:
undecided, U3), `pair_chain` (the same in a 2-CTA pair whose loads complete on the
pair leader's mbarrier: PASS with the `leader` slot, undecided without a slot, FAIL
F1 for a store before the last wait), `blocked` (a write after a wait nothing
arrives on: undecided, U4; `blocked_cross`: a tensormap write in another CTA after
such a wait, likewise), `cluster_remote` (an st.async into the other CTA's store
source: FAIL F1), `assume_stop` (an `assume` that does not hold: undecided) and `misses`
(a source without static bounds next to, one byte into and, at a negative offset, over a
run of its `misses`: PASS next to one, else undecided, U5; with a racy write FAIL F1,
beside the U5 line where it meets a run) (`tests/lean/p1_2/expected.txt`; `p1/misses_p1`:
P1-1, decided on the same P1 KIR, stays decided where its store meets a run). The
end-to-end cases `tests/e2e/cases/store_reuse_{staging,rebuild}_tlx.json` (TLX) and
`store_reuse_staging_cute.json` (the staging race in the CuTe DSL) run the same races
through the real frontends.

## P1-3 async-proxy shared-memory accesses ordered (`KV.ProxyFence.Holds`)

Decided on a P1 KIR whose top-level `p1` names P1-3 (`kir.md` change 24; either frontend
writes it in the PTX translation, its default, for every variant with an async-proxy access
of shared memory: a TMA or bulk copy into shared memory, a bulk store, a CLC response; the
KIR P1-1 and P1-2 are decided on, `frontend_ptx.md` "P1-3 pass") per input, over the
clusters (a CTA without clusters) whose role traces are all complete. `#lkv_check_p1 kernel
input proxyFence` prints the report; the theorem is `KV.Holds .proxyFence kernel input`. Like
P1-1 and P1-2 it never changes a P0 verdict, is reported in its own section, and counts
toward `lkv.py`'s outcome only with `--p1-strict` (its ERRORs always count). The legacy
translations do not check it (their variants are `not_checked` for P1-3).

**Model** (PTX ISA 9.5, "Memory Consistency Model": "Proxies", "Proxy-preserved base
causality order"; `cp.async.bulk`, `clusterlaunchcontrol.try_cancel`, `membar`/`fence`).
Memory accesses through different proxies to the same location are ordered only with a
cross-proxy fence: "accessing the same memory location across multiple proxies needs a
cross-proxy fence. For the async proxy, `fence.proxy.async` should be used" (`cp.async.bulk`).
The async-proxy accesses of shared memory are the bulk asynchronous copies: TMA loads and
non-tensor bulk copies into it (their landing), bulk stores and reduces from it (their
source read), a shared::cluster bulk copy into another CTA; and the response that
`clusterlaunchcontrol.try_cancel` writes ("weak async-proxy writes"). `cp.async`, `st.async`
and `red.async` access memory through the generic proxy. A bi-directional `fence.proxy.async`
orders the generic- and async-proxy accesses of its state space around it in its thread, and
composes with the other forms of synchronization: with no state space or `.shared::cluster`
it covers shared memory of every CTA of the cluster, with `.shared::cta` its own CTA's, with
`.global` no shared memory (no event); `membar.proxy` is a synonym. The completion of a bulk
copy observed through its mbarrier (complete-tx) or its bulk async-group is followed by an
implicit generic-async proxy fence, so the reverse direction (a landing, then a generic
access of its bytes after the wait) needs no fence.

**Conflicts.** A generic access G of shared memory (`smem_read`: ld.shared, ldmatrix, a
generic ld of a shared address; or an `smem_write` that is no async-proxy landing:
st.shared, stmatrix, atom/red on shared memory, generic stores to it, and the landings of
cp.async, st.async and red.async) and an async-proxy access A of overlapping bytes of the
same CTA's shared memory (an `smem_write` with `proxy` `"async"`, A's landing; or a
`bulk_store`'s source read), at least one a write, conflict. The pair is ordered if:

- A's landing completed before G: P1-2's landing test (section "P1-2", `landed`) toward G's
  point: A's load may land before the return of a wait on A's mbarrier slot that surely
  returned before G (every such wait is tried, not only each role's last, so the test, once it
  holds, holds at every later point), and the loads that may land before that return bring no
  more bytes than its phases surely hold. The positions that surely follow that return are computed from
  below (`ProxyFence.returnCutsLeast`, a least fixpoint, sound by induction over time) rather
  than P1-2's `returnCuts`, which cannot show a multicast landing complete when the
  consumers of two CTAs release one slot. Also a landing of a lander (a role whose only
  events on the slot are landings: a peer CTA's copy, a multicast destination) on a slot
  whose lander attribution is proven (section "P0-4", the clauses holding under it:
  `SlotLedger.landersProven`) is complete before the return of a wait on that slot whose
  phase bound is at least the phase the landing is put in (`Core.landedByPhase`): that
  phase completed only after every landing put in it landed. E.g. CTAs exchanging partial
  sums through a ring of receive slots, where a peer may already have copied a later round
  into another slot, so the bytes the waits see do not tell which copies landed
  (`tests/lean/p1_3` `peer_rounds`). A role passes an mbarrier wait there only while the
  arrivals and the bytes of the loads and landings before the cuts can complete its phase
  ("Bytes carry order": a CTA that re-arms its own slot for a peer's multicast, TLX's
  `clc_producer` outside rank 0, runs no further than the responses it waits for). A role
  passes its k-th bar.sync of an exact named
  barrier there only once every participant reached its own k-th bar.sync (a role released by
  another role's thread after their common bar.sync, TLX's `clc_consumer`, cannot fall a
  phase behind its releaser). A landing of a multicast load names the slot of
  its destination CTA (kir.md change 24: `bar`/`idx` with `cta`), the other destinations'
  landings and the load's other transaction events lying between it and its load; or
- G happens before A is issued and a proxy fence F lies on a happens-before path between
  them: G happens before F and F before A, F covering the shared memory of G's CTA (`cta`
  of G; `.shared::cta` only in that CTA). F is found in G's threads after G (reader side:
  the fence before the release arrive), with every thread of G's role that executes G
  passing F before A is issued (or F and A in one thread, or a warp sync of the warp
  between them); in A's issuing thread before A (issuer side: the fence after the wait,
  before the copy), G happening before F in that thread; or in any role, G happening before
  F in every thread of F's role and F before A (every thread's F, or for a fence of every
  thread of its role, some thread's).

A bulk store whose source G writes is P1-3's only when G surely happens before the store is
issued (then the pair needs the fence; P1-2 accepts it). A pair unordered both ways, or the
store's read before G, stays P1-2's (the store's completion through
`cp.async.bulk.wait_group.read`), so no pair is reported twice.

**Happens-before** is P1-2's (section "P1-2": `done` and `all` per role from the P1 ledger's
waits, exact named barriers and warp syncs, the issuing thread's program order, warp syncs
ordering a warp's lanes; `StoreReuse.Core`, shared by both specs), with two additions read
from the KIR. An arrive with `every` (kir.md change 24) raises its role's `all` like an
arrive every thread issues: every thread issues it (a TLX `alloc_warp_barrier` release, a
Triton per-thread arrive), or one lane of each warp issues it right after a `warp_sync` of
the role (TLX's per-warp arrive, `bar.warp.sync` then lane 0's arrive), so every thread
passed what precedes it. An `smem_read` without `warp` stands for the reads of some threads
of its role (one event per instruction, its offsets over the executing threads): only an
order of every thread of the role (`all`) orders it before a point, and only a fence of
every thread of its role lies in each of its threads; a fence of one thread orders only that
thread's accesses. A generic write that lands later (cp.async, st.async, red.async) is
never shown performed before a point (U3 when it is issued before A).

The lock reading separates FAIL from undecided as P1-2's (waits at `lockPhase`, every
credited arrival taken as every thread's of its role, bytes carry order).

**Decision.** P1-3 holds (the theorem) iff every conflicting pair is ordered in the sound
reading and no async-proxy access meets a run of its KIR `misses` (U5 below).

| Kind      | Condition |
| --------- | --------- |
| FAIL F1   | unfenced: G happens before A is issued (in the sound reading, or for a landing at least in the lock reading, A's landing not preceding G even there) and no proxy fence lies on a happens-before path between them even in the lock reading |
| FAIL F2   | race: a landing whose load the KIR names (a slot and its transaction event after it, P1-2's landing test) and G unordered both ways, even in the lock reading |
| undecided | U1 a pair ordered only in the lock reading; U2 a pair that would be ordered if G were executed by A's issuing thread (an elected lane and a fixed lane of one warp, or another fixed lane, which a warp-synchronizing instruction the KIR does not keep, such as `shfl.sync`, may order); U3 a landing issued before G (sound or lock reading) that is not shown complete before it (its mbarrier's bytes do not show it, or it names no slot), a landing whose load the KIR does not name unordered with G both ways (its completion is not modeled, and the bytes that order a landing before a wait's return cannot show its order: no race is certain), or a generic write that lands later issued before A; U4 a pair unordered even in the lock reading whose G or A follows a wait the P1 ledger finds blocked; U5 an async-proxy access whose bytes meet on the input a run of its KIR `misses` (a landing's, kir.md change 24, or a store's, change 19: shared bytes accessed outside the P1-3 events, such as an mbarrier object or an access under a data predicate, that the frontend could not keep off an access without static bounds), whose order with it is not modeled (this decides nothing else); F pairs in a cluster with a named barrier used with two counts in no fixed per-phase pattern or whose ledger does not converge; a stopped role trace. First line `not decided on this input` |
| NOTE N1   | the P1 ledger finds a blocked wait: happens-before after it is vacuous |

Lines are located at the generic access, with both accesses (line, role, thread, bytes) and
why the pair is not ordered: `F1: the generic read at <loc> (role r, threads of the role)
reads <sym> <ranges> and the async-proxy copy issued at <loc> (role p, the elected lane of
warp w) landing in <sym> <ranges>: the generic access happens before the async one is
issued, but no fence.proxy.async on any happens-before path orders them, even under the
lockstep reading: the copy may overwrite the bytes before the generic access is performed`
(for a store: `the store may read the bytes before the generic write reaches the async
proxy`); one line per (generic line, async line) and cluster with a count of the other pairs
there. A U5 line is located at the async-proxy access, one per (access line, run) and
cluster: `not decided on this input: <the access> meets <sym> [lo, hi), bytes accessed outside
the P1-3 events (<what>): their order with it is not modeled`. With nothing certain, the `not
decided on this input` head line counts the undecided pairs, the U5 accesses or both, and ends
with what a proof needs (`P1-3 is proved only if sound happens-before orders every pair, with
a proxy fence where the generic access comes first`, and `no such access meets those bytes`).
The summary's P1-3 part: `P1-3: G generic and A async-proxy shared-memory access(es) (L
landing(s), M meeting shared bytes accessed outside the events), F proxy fence(s), P unordered
conflicting pair(s) (U undecided), ...` (the M part where M > 0).

**What a PASS means**: in the extracted model every generic access of shared memory and
every async-proxy access of overlapping bytes, one of them a write, are ordered: the landing
complete before the generic access by its mbarrier's bytes, or the generic access before the
async one is issued with a bi-directional proxy fence of the right scope on a happens-before
path between them (mbarrier and exact named-barrier happens-before, the threads' program
order, warp syncs), and no access without static bounds meets the shared bytes accessed
outside the events that its KIR `misses` lists. `ProxyFence.Holds` is stated over the windowed pair
search (`ProxyFence.pairs`: per async access and role, only the accesses between the last fence
of every thread of the role that surely precedes the async access's issue and, for a bulk store,
the point from which an access is no longer issued before it, for a landing the point from which
it is shown complete; about one tile of the trace): that it misses no pair is argued in its docstring and tested against
the all-pairs reference (`KV.SelfCheck.proxyPairsRef`) on every input of the fixtures that
decide P1-3 (the self-check), not proved. Trust items: P1-2's (happens-before, the `.sync`
order, `elect.sync`); the PTX ISA's proxy rules as read above (which accesses are in the async
proxy, that a fence on a happens-before path orders the two proxies, the implicit fence after
a completion observed through an mbarrier); the frontend's access sets (`frontend_ptx.md`,
"P1-3 pass": every generic read or write of shared memory that may meet an async-proxy access
is an event or refused, every async-proxy access of shared memory the translation supports
is an event, and every proxy fence is an event or refused); a KIR `every` meaning that every
thread of the role passed what precedes the arrive. Not covered (no event): the shared-memory
operands that `tcgen05.mma`, `tcgen05.cp` and `wgmma` read through the async proxy (their
footprints would need the shared-memory matrix descriptors; a generic write into an MMA
operand without a fence is not found), the source read of a shared::cluster bulk copy into
another CTA, the uni-directional `fence.proxy.async::generic.{release,acquire}` (refused), the
tensormap proxy (`fence.proxy.tensormap`, P1-2's tensormap writes) and global memory (a bulk
store's global write and later generic accesses of it). Write "P1-3 holds for case C, inputs
I, at REV".

**Evidence.** The fixtures in `tests/lean/p1_3` model the patterns P1-3 was written for:
`slot_reuse` (a slot a 4-warp consumer reads with generic loads and releases through an
mbarrier every thread arrives on, which a producer refills by TMA: unfenced from the second
tile on FAIL F1, one tile PASS; the fence on the reader side before the release or on the
issuer side after the wait PASS; the issuer's fence before its wait FAIL; one lane's fence
undecided, U2; a release whose arrivals the KIR does not show every thread issues
undecided, U1; the read before the landing's wait FAIL F2; a named barrier used with two
counts and a stopped trace undecided; read masks no thread holds PASS, half the threads
FAIL), `write_store` (an epilogue's staging buffer stored by TMA: the fence after the writes
or on the store's issuer after the barrier PASS, none or the issuer's before the barrier
FAIL), `multicast` (a multicast TMA load into a 2-CTA cluster whose landings complete on
each destination's mbarrier: the readers' fences or a cluster-scope fence on the issuer
PASS, a CTA-scope one FAIL), `remote_read` (a read of the peer's slot: a cluster-scope fence
PASS, a CTA-scope one FAIL), `lane_identity` (a fixed lane's read and an elected lane's copy:
undecided, U2; a warp sync between them PASS with the fence, FAIL without), `blocked` (a read
after a wait that never returns: undecided, U4), `timed` (a cp.async into bytes a later TMA
load writes: undecided, U3) and `misses` (a landing and a store source without static bounds
next to and into a run of their `misses`: PASS next to it, else undecided, U5; with a racy
write FAIL F1, beside the U5 line) (`tests/lean/p1_3/expected.txt`). The end-to-end case
`tests/e2e/cases/proxy_fence_tlx.json` runs the slot reuse through the real TLX frontend:
compiled with `disable_all_nv_fence_insertion` it is FAIL without a fence and PASS with
`tlx.fence_async_shared()` on either side, released through a warp barrier or a barrier of
count 1 one thread per warp arrives on; with Triton's fence insertion on, PASS.

## P0-7 global waits reached, co-residency (`KV.Global.Holds`, kir.md change 18)

Decided on a P0 KIR with sync tensors only (the PTX core's policy `gsync`, frontend_ptx.md
"Global synchronization"), one theorem per input after P0-1..P0-5, from the same evaluation
of the input (`#lkv_check ... gwait`). The run is one launch of every CTA of the grid; every
sync word starts at 0. A claim on a word the input starts at another value (the word's metadata
contents, KIR change 41) is a limit of the model: the claims count from 0.

Evaluation (lean/KV/Eval.lean). The roles of a CTA run in order, the roles that put relay
slots first; a relay slot is written once per CTA (trusted, as the ring's handshake delivers
it), so the order only decides that every `rget` sees the write: a read of a slot no role
wrote is a limit of the model where its value is used. A take (`gwait`) reads the value half
of the store of its tag, which another CTA may make: the launch is evaluated in passes
(`evalSyncPasses`), each from the stores of the previous one (none in the first); a take
whose store is not known stops its role, blocked, and so does a role that uses a relay slot
its blocked putter never writes. A claim (`gclaim`) reads its turn among the CTAs that
claimed on the word in the previous pass: the k-th claim of the j-th of n claiming CTAs (in
linear order) reads `(k x n + j) x value`, the representative schedule in which the
claiming CTAs claim in turn. The passes end at a fixed point (at most 256). Then
`claimsFeasible` checks that the claims of each word read exactly `0, v, ..., (T - 1) v`
(every claiming CTA claims until its turn runs past the work), and `claimTurnsFeasible` that
the turns agree with the order the run imposes between CTAs, conservatively: where CTA s
reaches CTA t (t takes a tag s stores, through any chain; the CTAs of a cluster or of an
input's `sync_groups`, e.g. a protocol region's teams, reach each other), s claims on the word
once, in an earlier turn, unless s's claims on the word are quiet (`claimQuiet`: every role of
s that claims on it makes, after its first claim on it, no event another role or CTA may
synchronize on: no arrive, transaction bytes, barrier init or inval, claim or atomic, tagged
store, store to a word some role takes, named barrier event another role may need (one of an
id another role of the CTA uses, unless every instance of that barrier is one `bar.sync` of
each role using it, with thread counts that sum to its count, and no other role has more
events on it than the claiming role had before the claim), nor any other event kind but waits,
takes, plain global accesses and bookkeeping; its trace
complete; s in no `sync_groups` group, whose synchronization the trace does not show; a
claiming role may also sync after the claim on a lockstep named barrier (`lockstepBar`: every
event on the id a `bar.sync` of one count, each role's thread count fixed, those summing to the
count, e.g. a barrier of the parts of a split role, KIR change 17, or a warp-specialize fork
barrier), and each role it releases so, from the instance it releases, and each role those
release in turn, is held to the same): then
nothing of another CTA follows those claims in every execution, so they can be delayed past
t's and their turn is free (e.g. the last-arriver tickets of the CTAs of a cluster, taken
after its last synchronization); and `claimStoreProblems` that every store to a claimed word (`gsig`,
e.g. the last arriver resetting its ticket word for the next launch) follows the word's last
claim, the one reading the highest value, in the role that makes it, so that no claim reads
it; else the input is a limit of the model. Every spec of a KIR with
claims may depend on which work a CTA claims, so `scripts/lkv.py` (`SCHEDULE_SPECS`) reports
each PASS on it UNDECIDED (`PASS on one feasible schedule only`) and keeps a FAIL, which that
schedule witnesses, unless the input has the ticket certificate (kir.md change 38,
`lean/KV/Tickets.lean`): every claim of the KIR is a ticket (frontend/tickets.py: its value
is only compared, eq/ne, with a value no claim reaches, and each such outcome reaches only
the branches it guards, in the iteration of its claim), every claimer of a word claims it once
adding 1, and the run evaluated once more per other claimer of each word, with that claimer
holding the compared value (`Host.turnPins`; its turns must pass the checks above), matches
the representative run: per role instance the same protocol events (all but the global data
accesses, the claims' values, the stores to claimed words and the named barriers private to
the role: every event on the id is a `bar.sync` of that role with a count of its threads),
over the grid the same multiset of data accesses, and every spec that holds on the
representative run holds on it. An event depends on one claim's outcome at most, so every
choice of last claimers gives the representative run's protocol traces and data accesses, and
the verdicts stand (`#lkv_schedules` proves `KV.TicketsCertified`). A P1 KIR's outcome may also
cross to another part of a split role through a relay channel only those parts get (the getter's
`rget` binds an outcome variable there), and its certificate (`certifyP1`) is per CTA, since a
P1 spec pairs events of one CTA (and its cluster) and a CTA may be the last claimer of several
words at once: on a run without takes whose outcome branches hold no mbarrier event, no event
on another CTA and no take (`localOutcomes`; and each of its runs without takes either) and, in
a cluster, no named-barrier event either
(`syncFreeOutcomes`: one would order the CTA's roles only when the branch runs, and through
remote arrives before and after it another CTA's events, a combination of two CTAs' outcomes
the per-CTA runs do not evaluate), for every CTA and every subset S of the words it claims other
than the representative run's, a run in which that CTA holds the compared value of exactly the
words of S must hold every P1 spec the representative run holds (at most `p1Cap` runs, else no
certificate). An input whose claims the ticket analysis refuses may have the cursor certificate
instead (`lean/KV/Cursors.lean`; `#lkv_cursors` proves `KV.CursorsCertified`), made for
work-index claims (a cursor: the claimed value picks the next work item, and a claimer stops
claiming once its item is past the end, so which CTA makes how many claims depends on the
order): Lean evaluates the run under claim pins (`Host.cursor`: the k-th claim of a role
instance on a word reads its pinned position times the add; a claim with no pin stops its role
there, and a value no role made yet stops the role that uses it, a poisoned variable or a
handoff read with no record, so every event of the run is a function of the pins alone),
starting with no pin; every role a run stops at an unpinned claim gives a run with that claim
pinned to the next position of its word (any word, the pins on it so far), deduplicated by pin
map (two orders of pinning that give the same map evaluate the same), until a run has no
unpinned claim (a complete run). The fetch-adds on one word are totally ordered consistently
with happens-before, and the i-th reads i times the add: taking an execution's claims in a
topological order of happens-before (it is acyclic), everything a claim's role read before it
was made by earlier events, so the claim is on the frontier of the run with the claims before
it pinned, and every execution's claim values are one complete run's (the complete runs may
also include orders no execution has, which only costs runs). The input has the certificate
when every complete run completes (no role stops, every handoff read finds its record), its
claims read their pins and exactly 0, v, ..., (N - 1) v on each claimed word, no claimed word
is written otherwise, it passes the checks above but the representative turn order (which it
does not follow), and it holds every spec that holds on the representative run, each checked
on it; a representative run that fails or has an open handoff read (its UNDECIDEDs stay), a
P0-6 witness KIR, takes or tagged stores, a claimed word that is also stored to, no spec
holding on the representative run (nothing to keep), a failing complete run (not a FAIL: the run need not be feasible), more claim orders than `cap` (512)
estimated from the representative run (per word the multinomial of its claimers' claim counts,
before any run is evaluated: a heuristic, as the counts depend on the order, but refusing is
always sound) and more than `cap` evaluated runs (one per prefix of a claim order, each about
the cost of a full evaluation) give no certificate. A FAIL stays, witnessed by
the representative schedule. Trusted, as for the ticket certificate: the evaluation behind the
axiom `#lkv_cursors` adds (deterministic given the claim values), the enumeration and its cap;
and that a role reads another role's value only after its own synchronization with the writer
(a `handoff_get` is a load of the whole role after its own wait, an `rget` follows a barrier of
the whole role, as the frontends translate them): a KIR whose role read with one warp what
another warp's synchronization ordered, and claimed with the other, could make the enumeration
miss orders.
Trusted: a tagged word's store of a tag is the one store of that tag, read by
every take of the tag (two stores of one tag with different values are a limit); a take
of tag 0 reads the start value.

Statement (lean/KV/Spec/Global.lean). Optimistic progress: every role instance (CTA, role)
runs as far as its waits allow when every store and arrival takes effect when its event is
reached (an mbarrier wait passes once the arrivals reached on its slot cover its phase,
the cluster ledger's `assumedPhase`; a named barrier's j-th sync once `j x count`
arrivals are reached; a take once a store of its tag is; a counter wait, kir.md change 35,
once the adds reached on its word fail its test), to the fixed point where no instance can
move. P0-7 holds iff no take is
blocked when no instance can move, and a take that needs a store of another CTA (outside
its cluster) runs in a grid that fits the input's `capacity` (`ctas`, and `clusters` for a
cluster launch): CUDA guarantees no dispatch order, so waiting CTAs could hold every slot
while a CTA they wait for is never scheduled.
FAIL: a take blocked forever (`global wait never returns (hang)`: no store of the launch
carries its tag, or the stores that do are never reached), a cross-CTA take in a grid over
the capacity. A run in which some roles are blocked and every stopped role is (`Run.hangs`)
leaves P0-1..P0-5 undecided (`role trace(s) are blocked forever at a take of a tagged
word`). UNDECIDED: a take not reached because an mbarrier, named-barrier or counter wait
blocks first (P0-2), a cross-CTA take without a `capacity`, every verdict on a run whose cluster barrier
ledger does not converge (the mbarrier waits' progress rests on it), and a PASS on a KIR with
`spins` (lkv.py: "Undecided specs: spins on shared memory"). Not checked: timeouts (a trap-on-timeout
path is taken to be never taken), fairness between resident CTAs, writers outside the launch.

Protocol outcomes (frontend_ptx.md, "Protocol regions"): an input `<input>@proto:<tensor>:<v>`
is the launch on one reachable outcome vector v of the protocol's teams; the frontend explores
every interleaving of the teams' accesses of the protocol word, so the inputs over all vectors
cover every execution of the launch (a verdict of the launch is the worst over its inputs), and
a FAIL on one of them is a certain violation for the executions with that outcome.
## P2 determinism (`KV.Determinism`; a P0 KIR with `determinism`)

Opt-in per case (`"determinism": true`, cases.md): many kernels add floating-point values
atomically on purpose. The P2 specs say that a kernel's output does not depend on timing
in the ways the extracted model can see: the writes to each element land in a fixed order
or in an order that does not matter, which elements are written, how often and how does not
change with the CLC schedule, and no stored value derives from a nondeterministic source. They do not say
the output is bitwise reproducible: the KIR has no data, so races on data the kernel reads
(shared memory, TMEM, global memory another CTA writes) and the order of floating-point
work inside a role are not checked (Limits). P2 verdicts are part of the outcome and the
exit status like the P0 ones, and change no P0 verdict.

**P2-1 reductions in a fixed order** (`KV.Determinism.Holds`, per input). The writes to an
element of any tensor: plain stores (gstore lanes, in-extent tma_store elements) and
reductions (gatomic lanes, in-extent tma_reduce elements), each reduction of the class of
its KIR `red`: order-free (and, or, xor; add, min, max of an integer type), order-sensitive
(add of a floating-point type: rounding depends on the order; cas, inc, dec, exch) or
unknown (any other `red`, e.g. a floating-point min or max, where signed zeros may depend
on the order, and a reduction without `red`). Order-free reductions commute only with the
same operation (`freeKey`: add of one width, either signedness; and, or, xor of one width;
min or max of one type): an order-free write whose operation differs from the element's
first order-free write counts as order-sensitive (x = 0, `red.or 1` and `red.and 0` give 0
or 1 by their order). An element has a conflict if it gets two or more writes and they are
not all order-free reductions of one operation.

- FAIL: a conflict with two writes of known class, at least one not order-free, from CTAs
  of different clusters (different CTAs without clusters) that nothing the extracted model
  admits orders: outside global synchronization (kir.md change 18) the frontends refuse a
  branch or an address that depends on a value loaded from memory, so no global flag or
  semaphore can, and CTAs of different clusters share no barrier. In a KIR with sync
  tensors the tagged words may order writes x before y of different clusters only if a
  release (`gsig`, `gclaim`, `gdirty`) may follow x in its cluster and an acquire (`gwait`,
  `gtake`, `gclaim`) may precede y in its cluster (an event of another role trace of the
  cluster may, one of x's own trace if it comes after x, resp. before y); a pair that
  neither order allows is certain. E.g. split-K partial sums added with
  `red.global.add.f32`, an atomic scatter epilogue, a TMA reduce-add into one tile from
  several CTAs, a store racing an add, an integer add and max into one element, also
  beside an unrelated global synchronization.
- UNDECIDED: the other conflicts: writes inside one cluster (CTA), which the kernel's
  barriers may order, writes of different clusters that a release and an acquire may
  order (P2-1 models neither), or with a write of unknown class.
- One thread's asynchronous bulk writes (KIR `issuer`, kir.md change 51) are performed when
  a `cp.async.bulk.wait_group` (not `.read`) of that thread completes their bulk async-group
  (`bulkDone`): an element whose writes are all one issuer's bulk writes, each issued after
  the previous one's group completed, has no conflict (PASS); two consecutive bulk writes of
  one issuer, the later issued before the earlier completed, of known class and one not
  order-free, are certain (FAIL), even in one CTA (e.g. a persistent kernel's TMA
  reduce-adds of several K tiles into one dQ tile with no completing wait between them).
- Order-free reductions of one operation from many CTAs (an integer histogram, a counter)
  PASS.

**P2-2 CLC schedule invariant writes** (`KV.Determinism.SchedHolds`, per input; frontend_ttgir.md
"Cluster Launch Control"). The CLC schedule inputs `<name>@clc:<s>` of one case input, at
least two, form a group; the group's first input is its reference schedule (`Input.schedRef`
of the others). The write signature of a run is the multiset of (tensor, element, kind) of
its writes, kind `store` or the reduction's `red`; which CTA writes and at which source line
are not part of it (a tile may move between CTAs, a peeled first tile or a drain epilogue
may write it at another line). P2-2 holds on an input if its run is complete and, unless it
is the reference, the reference's run is complete with the same signature.

- FAIL: both runs complete with different signatures: with the schedule, the elements
  written, how often or how change (e.g. a stolen tile written twice or not at all, or
  added instead of stored).
- UNDECIDED: the input's run or the reference's fails to evaluate or a role trace stops
  early.
- Note: the same signature, but writes at other source lines (the first difference).
- The three schedules (`none`, `round_robin`, `greedy`) are samples of the hardware's, not
  all of them. A value that depends on the schedule (e.g. stored from %ctaid instead of the
  tile) is P2-3's.

**P2-3 no nondeterministic stored values** (`KV.Determinism.NondetHolds`, per input; KIRs
of the PTX translation only, else "not checked": the legacy translations record no nondet
facts). The PTX frontend's nondet pass (frontend/ptx/nondet.py) tags a global store or
reduction whose value derives from a nondeterministic source: an `atom`'s result, a timer
(%clock, %clock_hi, %clock64, %globaltimer, %globaltimer_lo, %globaltimer_hi), %smid,
%gridid, a performance counter (%pm0..%pm7, %pm0_64..%pm7_64), and in a kernel with
Cluster Launch Control %ctaid (on every path only: a tile id is %ctaid on the first tile
only). It follows registers through every instruction (a forward dataflow over the CFG; at a
join and through `selp` or a guarded instruction it tells "on every path" from "on some
path"; a value an instruction guarded by g computes is on every path for later
instructions guarded by g) and shared memory at the cells (symbol, constant offset) of
`st.shared` / `ld.shared` whose address it resolves, e.g. Triton's broadcast of a scalar
atomic's result (`@p atom`, `@p st.shared`, `bar.sync`, `ld.shared`).

- FAIL: an executed store (at least one masked-in lane) whose value derives from a source
  on every path (e.g. `out[i] = atomic_add(counter, 1)`, a timestamp).
- UNDECIDED: one whose value derives from a source on some path only (`nondet_maybe`).
- Not checked: a value passed through local or global memory, through shared memory at an
  address the pass does not resolve or between roles, and strong loads of data another
  thread writes (race freedom is not checked).

Trust base, beyond the P0 items: the classes of the `red` operations (above), the nondet
pass's sources and flow rules (a guarded shared store is taken to set its cell), the
release and acquire events of P2-1, and for P2-2 the three CLC schedules.

## Undecided specs: out-of-bounds metadata loads

A role whose metadata `load` index lies outside the tensor stops at that load:
the value the GPU reads there is unknown, and later control flow and addresses
depend on it, so no value can stand in for it soundly. P0-1 FAILs with the load
(loc, tensor, index, extents). P0-2..P0-6 and P1-1..P1-3 hold only on inputs
where every role trace is complete, so their theorems are refuted; their reports
start with a `not decided on this input` line at the load and then list only the
counterexamples that are certain anyway: P0-2/P0-4 on the clusters (CTAs without
clusters) whose role traces are all complete, P0-3 double writes and stray writes
(no holes: a stopped role may still have written them), P0-5 on the evaluated
events, P0-6 the pairing of the CTAs whose role traces are all complete and the
single-event checks on the evaluated events (a role waiting on a barrier that a
stopped role would reach is not a counterexample), P1-1, P1-2 and P1-3 on the clusters
whose role traces are all complete. A spec with such a counterexample FAILs; one
without is UNDECIDED (`UNDECIDED <input> <spec>`). P0-1 is decided on the P0 KIR
only: in a P0-6 or P1 KIR the load shows only as that line.
Other CTAs and roles are evaluated as usual (roles share no values).

## Undecided specs: assumptions that do not hold

A KIR `assume` (kir.md change 16) is a condition a frontend relies on but could not
prove statically (the PTX translation: a write whose offsets have no static bounds
misses a warp-specialize capture or a handoff channel; a P1-2 store source without
static bounds gets none (P1-2 checks it, U5). Where it is false on an input, that is no
certain violation of the kernel, only of LKV's model: the role stops there as at an
out-of-bounds metadata load, without a P0-1 finding. Every spec, P0-1 included, is
then refuted on that input, reports a `not decided on this input` line at the
`assume` naming it (`... role trace(s) stop at a model assumption that does not hold
(<msg>) ...`; the summary line names it too, "P0-1..P0-5 are not decided") and lists
only what is certain anyway. Nothing of the cluster (the CTA without clusters) of the
stopped trace is: its other roles may have used a value the broken assumption made
wrong (a capture the write overwrote before they read it), so P0-1, P0-3 and P0-5 list
the counterexamples of the other clusters (`Run.certainPart`), P0-2/P0-4 those of the
clusters whose role traces completed, and P1-1, P1-2 and P1-3 decide no pair of a cluster
with a stopped trace: UNDECIDED unless such a counterexample exists. Where it holds it
changes nothing (`tests/lean/assume`, `assume_reader`, `p1/assume_p1`,
`p1_2/assume_stop`). A device `assert` stays a certain error (every spec FAILs).

## Undecided specs: a barrier ledger that does not converge

The phase classification and the lockstep contents of a cluster's ledger (one
CTA without clusters) justify each other only at a fixpoint: a round that
changes neither the phase bounds, any wait's classification nor the contents
(`KV.ledger`). Presumed skips and contents, or the contents of two slots through
each other's evidence, can instead alternate forever. A cluster that reaches no
fixpoint in (its waits + 2) rounds, or whose round brings back the state of two
rounds before (a 2-cycle, stopped at once), is not checked
(`SlotLedger.converged`): P0-2 and P0-4 list one `not decided on this input`
line for it (no IR location) and none of its slot lines or notes. Their certain
counterexamples on other clusters still FAIL the spec; without one it is
UNDECIDED (`tests/lean/ledger_cycle`: before, its P0-2 verdict flipped with the
parity of an unrelated role's trip count). The P1 specs' precise ledger
(`Run.ledgersP1`) runs the same loop: on such a cluster their F pairs (P1-1 F1, P1-2
F1/F2 within the cluster, P1-3 F1/F2) are not certain (they rest on one round's lockstep contents)
and follow a `not decided` line; their PASS, which uses sound happens-before only, is
unaffected.

## Undecided specs: spins on shared memory

The PTX translation drops a spin on shared memory, a loop whose only effect is a wait
until another thread's write of a shared-memory word passes its exit test (CuTe's `while
ld.acquire(counter) <= done: pass`, frontend_ptx.md "Control flow"), unless its word is a
counter word and its test a counter wait's (kir.md change 35, decided by P0-2's counter
rules): the KIR has no such words, so the spin is assumed to end, not checked, and the P0
KIR lists it in its top-level `spins` (kir.md change 29). Lean decides the KIR as if every spin ends: the role goes on
past it, as past an mbarrier wait whose return P0-2 decides. Whether a spin ends is a hang
question, so `scripts/lkv.py` (`SPIN_SPECS`) reports a PASS of P0-2 and of P0-7 on such a
KIR as UNDECIDED, with a `not decided` line naming each spin (role, loc, PTX line), and
keeps a FAIL, noted: in every run where the spins end it hangs or breaks the protocol as
reported, and in one where a spin does not end the kernel hangs there. The other specs
stand: they read the role traces as if every wait returns, a spin's included, and the
happens-before of P0-4's phases and of P1-1..P1-3 has no edge from a spin (a missing
order never makes them pass; they may report a pair or a stale wait that the spin
orders).

## Evaluation errors

`KV.eval` stops with an error and every spec's theorem is refuted on that input;
no counterexample is listed. The error's kind (`Eval.lean` `ErrKind`, printed as
`evaluation error (<kind>): ...`) says what that means:

- `kernel error`: the kernel or its host certainly fails on the input, so every
  spec FAILs: a failed device `assert`, an mbarrier event of a role on a slot it
  invalidated and has not initialized again, or a second `inval` of it (kir.md change 26), a barrier index out of range (of an array with a
  `place`, kir.md change 25: whose address no mbarrier array of the symbol holds; an index
  whose address another array holds is that array's slot), a `for`
  that starts below its upper bound with a step that is not positive (it never
  ends; a `for` with no trips runs nothing whatever its step), a negative grid
  dimension from the grid Exprs, a grid the cluster dims do not divide (the launch
  fails), an event naming a CTA outside the cluster (a `cta` rank, or a `cta_mask`
  bit, at or above the cluster size).
- `model limit`: the model cannot evaluate the input, so no spec is decided and
  it is not an error (UNDECIDED): a slot some role invalidates that another role of
  its cluster also names, if the slot is initialized more than once (which lifetime
  each of the other role's events falls in is not known), or in a P1 KIR at all
  (which side of the inval they fall on is not known, and the P1 specs rest on it;
  kir.md change 33, Eval.lean `sharedLifetime`);
  division or remainder by zero (in a tensor
  expression on any lane, including lanes a mask disables: tensor expressions
  evaluate every lane; the GPU computes an unspecified value, which the kernel
  may never use); a handoff through shared memory the run does not show (kir.md
  change 17: no value recorded at the arrive a get's wait pairs with, putters that
  recorded different values, waits that do not pair with the putters' arrives, or a
  putter's next put not ordered after the get; for a ring, change 22, of the element
  the get reads); an element of a `metadata_written` tensor that a `load` read and that
  a write or sync event of the launch names (kir.md change 41: its contents need not be
  what the kernel read). One exception to "no spec is decided": a role of the same CTA
  (of the cluster, with asynchronous handoff puts) evaluated before the limit stopped at
  an out-of-bounds metadata `load` or sync access, and every value it bound is one the
  input fixes (no handoff or relay get, no take, wait or claim of a sync word, no load of a
  `metadata_written` tensor: `RoleTrace.exact`). That access happens whatever the other
  roles do, so P0-1 FAILs with it as its counterexample (`EvalError.certainStop`,
  `withCertainStop`; e.g. the reader's limit is the record the stopped putter never made)
  and the other specs stay undecided.
- `unexpected`: the case or LKV must be fixed, so no spec is decided and it is
  an ERROR: a `while` exceeding `max_iters` (a hang of the kernel, or a budget
  too small for the input), an in-extent metadata `load` at a negative offset
  (negative strides) or at one the input gives no value for, a negative barrier
  `num`, a negative `expect_tx` or `complete_tx` byte count (PTX transaction
  counts are unsigned), a segmented global tensor whose strides give no unique row per offset
  (shared notions), and IR and input inconsistencies that `frontend/kir.py`
  rejects (width mismatch, unbound variable, unknown tensor/barrier, a param
  without a value).

## Reports

`#eval KV.runCase kernel input` prints a summary line (grid, CTAs, roles,
events; role traces stopped at an out-of-bounds metadata load or an assumption
that does not hold, and why; the elision flags
the input sets), then, per spec, PASS/FAIL from the decision procedure,
counterexample lines `loc: context: message` (on an undecided spec, first the
`not decided on this input` line) and note lines `note: loc: context: message`:
the first one at every distinct loc, then others up to 12 lines in all (each
list followed by `... N more` if longer; `note: ... N more` for notes). Then
come `VERDICT <input> <P0-n> PASS|FAIL` lines, for specs with notes
`NOTES <input> <P0-n> <count>` lines, and for refuted specs without a certain
counterexample `UNDECIDED <input> <P0-n>` lines. The counterexample finders
(`<Spec>.issues`) evaluate the same per-object conditions as the Props; if a
finder and the decision procedure ever disagree the verdict is printed as
`INCONSISTENT`. `#lkv_check` prints the report of an input, then, once the input's
theorems are in the environment, one `THEOREM <input> <label> PASS|FAIL` line per
spec (`KV.Holds` proved, or its negation). A P0-6 KIR's file runs
`#lkv_check_nb` instead (summary: named barrier operations, `nb_open` events and
repeated regions reached, the arrivals the warp-ahead reading holds or may hold), a
P1 KIR's `#lkv_check_p1` (a summary part per P1 spec it names); their lines have the
same form, with the labels `P0-6`, `P1-1`, `P1-2`, `P1-3`.

`scripts/lkv.py` turns these into one outcome per (variant, input, spec), taking the
verdict from the THEOREM line (a variant gets verdicts only if Lean reports no error,
exits 0 and every (input, spec) has its THEOREM line; the report's `VERDICT` line must
agree, else INCONSISTENT): PASS;
FAIL (negation proved, no `UNDECIDED` line: a certain counterexample or a kernel error);
ERROR (an `INCONSISTENT` verdict, an `UNDECIDED` line after an `unexpected`
evaluation error, or a variant that failed to translate or check: a frontend error
such as invalid KIR, a DSL version mismatch or a case annotation error, a Lean
error or timeout); UNDECIDED (any other `UNDECIDED` line, or a variant the
frontend refuses by design). A run is FAIL (exit status 1) if any verdict
FAILs, else ERROR (2) if any is an ERROR, the pipeline failed or the frontend
made no KIR, else UNDECIDED (0) if any is undecided (also when the frontend
refuses every variant by design), else PASS (0). The P1 specs' (P1-1, P1-2, P1-3) FAIL
and UNDECIDED count only with `--p1-strict`, their ERRORs always; lkv.py's own
errors exit 2. report.md opens with that result and lists the FAIL, ERROR and
UNDECIDED findings in sections of their own (P0-6's with the P0 specs', each P1
spec's in its own section).

```bash
python3 -I frontend/kir.py K.kir.json                    # contract check
python3 -I frontend/emit_lean.py K.kir.json -o K.lean     # KIR -> Lean
scripts/run_lean_check.sh K.lean                          # builds lean/KV if needed; THEOREM lines per spec, exit != 0 iff Lean fails
tests/lean/run_all.sh                                     # positive/negative controls for every spec
```

### report.json

`lkv.py run` and `check` write `<out>/report.json`; `report.md` is rendered from it. A
script that needs only pass or fail (CI) reads `result.outcome` or lkv.py's exit status;
the other keys say why.

| key | value |
|---|---|
| `result` | `{outcome, exit_status, fail, error, undecided}`: the run's outcome (`PASS`, `FAIL`, `ERROR`, `UNDECIDED`), the exit status (1 FAIL, 2 ERROR, else 0), and per class the reasons report.md's "Result" lists |
| `error` | only if the pipeline failed (e.g. the frontend crashed): the message; the run is an ERROR |
| `case`, `out`, `src`, `p1_strict` | the case name (`check`: `--name`, default `kir`), the output directory, the exported source root (null for `check` without `--src`), whether `--p1-strict` was given |
| `case_file`, `frontend`, `translation`, `target`, `rev`, `env` | `run` only: the case file, `cute` or `ttgir`, the Layer-1 translation (`legacy` or `ptx`, `--frontend`: frontend_ptx.md), the target, the analyzed revision (null if unknown), the frontend's environment record (dump.json `"env"`) |
| `loc_quality` | `run` only, and only if some KIR's source locations are best effort: `{variant: "line_only"}`, the variants the CuTe frontend translated from DSL 4.4.2 PTX (the PTX translation, the default), whose line numbers are read in the kernel's own source file (frontend_ptx.md, "Locations"); report.md's environment section names them |
| `compile` | `run` only (TLX/Triton), and only if some specialization was compiled under host settings or from generated sources: `{spec: record}`, the dump's `specs[spec].compile` (`knobs`, `env`, `same_as_default`, `stages_hook`, `sources`, `unmodeled`: frontend_ttgir.md, "Compiler settings at the launch"); report.md's environment section lists them |
| `generated_sources` | `run` only (TLX/Triton), and only if there are some: the dump's `generated_sources` (frontend_ttgir.md, "Generated sources"), by the name KIR locations give them (`<name>:line`); a counterexample's `source` and line text come from the dump's copy (`frontend/generated/`) |
| `not_tensors` | `run` only (TLX/Triton), and only if there are some: `{variant: {param: what}}`, the parameters the case's `tensors` or `intended_writes` name that are no tensors in that variant (`None`, a constexpr value or a scalar type there), whose entries do not apply to it (frontend_ttgir.md, "Case file"); report.md's "Variants" lists them |
| `host_queries` | `run` only (TLX/Triton), and only if there are some: `[{input, ...}]`, the occupancy queries host code made, answered for the modeled GPU (dump.json `inputs[...].host_queries`: frontend_ttgir.md, "Occupancy queries"); report.md's environment section lists them |
| `launched_by_host` | `run` only (TLX/Triton), and only if there are some: `{spec: [via]}`, the specializations host code launched itself (a warmup kernel's launcher, `compiled_kernel`, or the driver's C launcher, `driver`: frontend_ttgir.md, patch 17), recorded as the same launches through JITFunction.run |
| `host_rejected` | `[{input, error}]`: the inputs the host code rejected; they count toward no outcome |
| `frontend_failures` | `[{variant, kernel, inputs, kind, error}]`: the P0 variants the frontend made no KIR for, with the inputs that launched them (a failed all-preferred cluster geometry, `<spec>@cluster<dims>` or `<spec>@cluster`: every input of the specialization); `kind` is `gap` (refused by design: UNDECIDED) or `error` (ERROR; also a TTGIR variant whose P0 translation to_kir did not reach because it stopped) |
| `variants`, `variants_p1` | the P0 and the P1 KIRs Lean checked or tried to (below) |
| `variants_nb` | the P0-6 KIRs Lean checked or tried to (the frontends' variant names end in `.nb`); each also has `nb_sites`, the barrier pass's classification of every site (`{role, op, id, count, loc, ptx_line, status (counted, open), kind, certain, rep, why}`, the KIR's `nbar.sites`), for audit, and `nb_held`, the most arrivals the warp-ahead reading holds or may hold on one input (an `arrive` after which its role uses the barrier again while the others could complete the instance without it; 0: the verdicts do not rest on it; report.md lists the others in "P0-6 under the warp-ahead reading") |
| `nb_not_checked` | `[{variant, kernel, inputs, kind, error}]` (`inputs` as in `frontend_failures`): the variants without a P0-6 KIR; `kind` is `gap` (the barrier pass refuses the variant by design: UNDECIDED) or `error` (ERROR; also a TTGIR variant whose barrier pass to_kir did not reach because it stopped) |
| `p1_not_checked` | `[{variant, kernel, inputs, status, error, specs}]` (`inputs` as in `frontend_failures`; `specs`: the P1 specs it concerns): the P1 specs a variant's P1 KIR (if any) does not decide; `status` is `refused` (UNDECIDED; the outcome counts it only with `--p1-strict`), `error` (ERROR), `not_applicable` (no TMEM; for P1-2 no bulk store; for P1-3 no async-proxy access of shared memory) or `not_checked` (the legacy translations: TTGIR for every P1 spec, CuTe for P1-2 and P1-3) |
| `totals`, `totals_p1` | per spec label, counts over (variant, input) runs (below); `totals` has `P0-6` (from `variants_nb` and `nb_not_checked`) and, when a checked KIR has sync tensors, `P0-7` |

A variant is `{variant, kir, kernel, flags, p1, nb, input_names, status, ...}` (`p1`,
`nb`: a P1 or a P0-6 KIR, which puts it in `variants_p1` or `variants_nb`; `global`:
true for a P0 KIR with sync tensors; a P1 variant also has `p1_specs`, the KIR's `p1`,
else `["P1-1"]`): `variant` is the KIR file name
without `.json` (TTGIR: `.kir.json`; the frontends' P1 KIRs end in `.p1`, their P0-6
KIRs in `.nb`, and an all-preferred cluster geometry of a TTGIR variant adds
`@cluster<x>x<y>x<z>` to the spec), `flags` the variant's flag values,
`input_names` the inputs of its KIR. `status` is `checked`
(with `inputs`, `lean`, `lean_output`, `seconds`), `invalid_kir`, or `lean_error` (Lean
failed or timed out, or its output does not agree with itself, in every Lean file of the
KIR); the last two carry `error`, and every spec of each of `input_names` is an ERROR. A
checked variant some of whose Lean files (one per input of a large KIR, `lkv.py
--lean-files`) failed or timed out also carries `lean_errors`, `[{inputs, error}]` per
such file: `inputs` lacks those inputs, and every spec of each of them is an ERROR (a
variant without verdicts on them, with `error` as the reason); the other inputs keep
their verdicts. An entry of `inputs` is
`{name, eval_error, eval_kind, specs}`: `eval_error` is null or the error that stopped
the input's evaluation, `eval_kind` its kind (`kernel`, `limit` or `unexpected`;
"Evaluation errors"). `specs` maps each label (`P0-1`..`P0-5`, and `P0-7` in a run
with sync tensors; `P0-6` in `variants_nb`; in `variants_p1` the labels of the KIR's
`p1_specs`, some of `P1-1`, `P1-2`, `P1-3`)
to:

- `verdict`: `PASS` or `FAIL` as the theorem or its negation is proved, or `INCONSISTENT` if
  Lean's printed report does not say the same (a Layer 2 bug);
- `outcome`: `PASS`, `FAIL`, `ERROR` or `UNDECIDED` ("Reports" above). Read this, not
  `verdict`: a proved negation can be any of the last three;
- `counterexamples`, `notes`: the lines Lean printed (on a spec it does not decide, the
  `not decided on this input` line comes first), each `{loc, context, msg, source,
  line_text}`, where `source` and `line_text` are the exported source line of `loc`
  (null if not found); `more`, `notes_more`: how many it did not print; `note_count`:
  all notes.

`totals[label]` is `{PASS, FAIL, ERROR, UNDECIDED, INCONSISTENT, with_notes}`. The first
four partition the (variant, input) runs; each input of a variant without verdicts
counts under that variant's outcome (a frontend failure by its `kind`, a KIR that was
not checked as ERROR; in `totals_p1` a refused P1 translation as UNDECIDED and a failed
one as ERROR, with or without `--p1-strict`). The last two are sub-counts, not outcomes:
`INCONSISTENT` counts the ERROR runs whose verdict is INCONSISTENT, `with_notes` the runs
with at least one note, whatever their outcome (a PASS can have notes).

## Limits

### Scope: refused kernels and constructs, unchecked bug classes

- **Clusters: CuTe, and TLX/Triton in the PTX translation.** CuTe cluster kernels
  (2-CTA, cta_group::2), and TLX/Triton ones in the PTX translation, are checked
  with one barrier ledger per cluster (kir.md change 11): remote mbarrier arrives,
  multicast commits, cta_group::2 and multicast TMA loads, shared::cluster bulk
  copies and reduces, st.async and red.async into another CTA, the cluster barrier
  and CLC with clusters (each try_cancel response multicast to the
  cluster); P1-1 runs per cluster, a cta_group::2 MMA or copy accessing the TMEM
  of both CTAs of its pair (`Ev.tmem` CTA set), and so do P1-2 (a write into
  another CTA's shared memory is an `smem_write` with `cta`; a tensormap two
  clusters share is F2) and P1-3 (each landing of a multicast load or CLC response
  completes on its destination CTA's mbarrier; a `.shared::cta` fence covers only its
  own CTA). What P0 does not see across CTAs: which CTA's data a copy
  carries (a copy sent to the wrong CTA keeps the byte counts), DSMEM loads and
  stores outside bulk copies and st.async/red.async (of those it sees the bytes,
  not the data), the arrival of exited threads on the cluster barrier, and an
  order between another CTA's landings and a slot's phases that the ledger's
  happens-before does not find: one that only a named barrier gives (P0-2 and P0-4
  use no named barriers, P0-6 checks only their convergence: e.g. a relay warp
  whose next copy waits on a `bar.sync` with compute warps that wait for the
  peer's phase), or one carried by transaction bytes beyond the `expect_tx` bytes
  `SlotLedger.bytesNeeded` counts (those that precede, in their roles, arrivals
  the phase needs); its landings go to their first possible phase, and P0-4 is
  UNDECIDED if they then overfill one.
  Refused: in the legacy TTGIR translation, 2-CTA kernels (`ttng.two-ctas`, remote
  mbarriers, DSMEM), multi-CTA layouts (`ttg.num-ctas` > 1), CLC with clusters,
  launches with a preferred cluster, pointers carried by loops and side-effecting
  inline asm; CLC with a multi-dimensional grid whose clusters do not span its y and
  z extents (clusters other than `(c, gy, gz)`); im2col TMA; in the legacy CuTe
  translation CLC and a loop-carried value that changes structure (e.g. a pointer into
  another tensor).
- **Preferred cluster geometry (TLX/Triton).** A launch with a preferred cluster
  (`preferred_ctas_per_cga`) is checked in two geometries: all clusters regular (the
  variant's KIRs) and all preferred (`<spec>@cluster<x>x<y>x<z>` KIRs, every input;
  frontend_ptx.md "Clusters, tcgen05, CLC"): P0-6 in every translation, P0 and
  P1-1..P1-3 in the PTX translation (the legacy TTGIR translation, which checks one geometry,
  refuses the P0 KIR). A launch that
  mixes them is covered where both hold, except P0-3 (it holds for a mix only if
  both geometries write the same elements per preferred-size group of CTAs, which is
  not checked) and P1-2's tensormap check across clusters (only between clusters of
  one geometry). Refused (gap): the all-preferred P0 and P1 KIRs of a launch with
  CLC, the all-preferred KIRs of launches that disagree on the preferred dims or break
  a rule CUDA states for them (no regular cluster, i.e. cluster dims 1 x 1 x 1 without
  REQUIRED_CLUSTER; a preferred x or y that is no multiple of the regular one, or
  another z; preferred dims that do not divide every grid), a CuTe launch with a
  preferred cluster other than its cluster dims, and a TLX/Triton launch whose
  function's required cluster differs from its cluster dims (the last two with their
  P0-6 KIRs).
- **In-kernel TMA descriptors (PTX translation)**: a TMA load through one reads the
  descriptor its role's `tensormap.cp_fenceproxy` wrote. That no other role rewrites
  the descriptor's slot, and that its role does not rewrite it while a load through it
  is in flight, is assumed, not checked (P1-2 checks it for bulk stores;
  `frontend_ptx.md`, "TMA descriptors").
- **Values that pass through register memory are refused** where they decide an
  address, a mask, a barrier operand or control: in the legacy CuTe translation every
  such value (e.g. an epilogue's store predicate kept in register-memory fragments,
  slice error); in the PTX translation (both families) a local-memory load other than
  one of bytes the same thread stored at a constant offset earlier in its basic block.
  Also refused by the legacy TTGIR translation (`--frontend legacy`): a per-CTA
  tile count that warp-specialized partitions capture from an `scf.if` result
  (`no value rule for scf.if`) and `ttng.vote_ballot_sync`.
- **Completion/wait work-item correspondence is not modeled**: a mid-run extra
  completion that the waits absorb in order (an MMA commit for a zero-length Q
  tile the consumer skips) looks like a trailing completion, a note. Only two
  such completions on one CTA give a P0-2 hang.
- **P1 classes other than P1-1..P1-3 are not covered**: shared- and
  global-memory buffer reuse WAR/RAW beyond bulk store sources and the proxy order of
  P1-3 (e.g. a generic write overwriting a tile other warps still read, both through
  the generic proxy), deadlocks that depend on timing or ring depth, TMEM allocation
  lifetime and tcgen05 fences, the async proxy of MMA operands (`tcgen05.mma`,
  `tcgen05.cp`, `wgmma` shared-memory operands: section "P1-3", not covered), TMA
  descriptor legality, writer/reader layout agreement, numerics and scale factors
  (`bug_taxonomy.md`). P1-1 (TMEM reuse ordering), P1-2 (bulk store sources) and P1-3
  (async-proxy shared-memory accesses) are decided in the PTX translation of every
  family (the legacy CuTe translation: P1-1 only, the legacy TTGIR one: none). Named
  barriers and CTA syncs order nothing in P0-2/P0-4 (a P0 KIR has none): P0-6 checks
  their convergence on the P0-6 KIR, and P1-1..P1-3 use them in their happens-before.
- Only concrete inputs are checked. CLC is analyzed under 3 schedules. Variants
  selected only for huge inputs (i64 indexing) or by non-default environment
  switches are checked only where a case selects them. Ping-pong consumers that
  split one slot's phases fail P0-2 unless a uniform share assignment also fits
  (lockstep ledger) or happens-before puts their arrivals in the phases (sequential
  or phase-ordered contents, P0-2 rule 3); an order that only named barriers give
  is not seen. CuTe supports sm_100 with DSL 4.4.2 and 4.6.1.

### Spec model

- P2 (determinism) checks the order of writes and the sources of stored values on the
  case's inputs, not bitwise reproducibility: races on data the kernel reads, the order of
  floating-point work inside a role, grid or batch invariance (the same result for
  another grid or SM count) and schedules other than the three CLC samples are not
  checked; writes inside one cluster are undecided, not ordered (section "P2").

- Concrete inputs only: a verdict says nothing about a shape no input has. The
  case file picks the shapes and conditions the kernel's callers produce
  (partial tiles, zero-trip loops where a window or block sparsity leaves a
  tile without work, more tiles than CTAs, every flag combination they reach;
  very unlikely inputs such as an empty Q are left out unless asked for,
  `cases.md`), and its `elision_flags` must name every flag that selects a
  mask-elided path. A flag missing there loses nothing: the violations of its
  inputs are reported under P0-1/P0-3.
- No interleavings are enumerated. Wait cycles that exist in the lockstep model
  (every arrival as early as the roles' waits allow) FAIL P0-2; deadlocks that
  depend on timing, ring depth or bytes that never land are P1. The cross-role
  reasoning (happens-before, optimistic progress) uses mbarrier waits only (counter
  waits, kir.md change 35, add no edge; P0-2's counter rules block at them):
  named barriers and CTA syncs are not in a P0 KIR, which can only make it more
  conservative (e.g. an initialization arrival ordered by a CTA sync alone is
  not one). P1-1..P1-3 add them to their own happens-before (P0-6 checks their
  convergence, not the order they give).
- Lockstep: the happens-before arguments treat each role as one thread of
  control (all its threads at the same event), and phase contents assume every
  arriving role takes part in every waited phase of a slot with a fixed share
  (or that one initialization arrival forms phase 1). That assumption is not a
  certainty: a slot whose real phases are not uniform can still fit uniform
  shares (`nonuniform_contents`). It therefore never raises a phase lower bound:
  the lockstep credit only turns a stale repeated parity into a presumed skip,
  judged under the contents (a hang under them still FAILs,
  `zero_share_credit`), so where the assumption is wrong the cost is a missed
  stale FAIL, never a false hang. Roles that split the phases of one slot
  between them (ping-pong consumers) are outside the model: they fail P0-2 (no
  lockstep contents) unless some uniform assignment also fits, in which case
  their phases are judged under it, or happens-before puts their arrivals in the
  phases (sequential or phase-ordered contents, P0-2 rule 3), which rests on
  happens-before alone, not on the contents assumption. Early completion by a role that runs ahead
  of another inside a phase is not detected. P1-1 has every warp of a role issue
  its mbarrier events (the P1 pass splits roles so, in either family) and credits a role's
  arrivals per warp (partial credit), but does not detect a warp of a role
  running so far ahead of another that its arrivals on a slot stand in for the
  other's (section "P1-1", "What a PASS means"). Bytes are attributed under
  every fitting share assignment, at most 64 (distinct on the roles with
  transaction events): beyond that many, P0-4 could fail on bytes some untried
  assignment explains.
- Parity carries no intent, so a wait that observes a later phase than the one
  after its previous wait (a lap) is a note: the ledger synchronizes it with the
  phase it surely observes. A mid-run extra completion that the waits absorb in
  order is invisible: e.g. an MMA role that commits a dq_fulls barrier once for
  a zero-length Q tile that the consumer skips, so
  completion j carries the previous tile's dQ while the consumer's j-th wait
  belongs to its j-th tile. Every wait still observes the completion with its
  own index, and completion j+1 always follows wait j: the MMA issues it only
  after waiting on dq_empties for the consumer's j-th release, which follows
  wait j. The ledger cannot even see which completion is extra (by counts, the
  last one looks like a trailing producer_tail completion: an R < K note).
  Catching it needs a work-item correspondence: the work item of the event that
  issues the k-th completion against that of the k-th wait. The MMA partition
  carries no `work` event (it never computes off_z/off_h), and roles may
  legitimately run on different items (prefetching producers), so that is not a
  P0 FAIL today. Only one such completion per CTA is absorbed: with two
  zero-length Q tiles on one CTA the MMA's dq_empties wait needs one release
  more than the consumer makes, a P0-2 hang.
- Happens-before treats every wait inside a prefix that surely ran as returned.
  On an input where some wait never returns (a P0-2 FAIL) the conclusions drawn
  after it are vacuous, so the other notes and counterexamples of that input
  (laps, blocked waits downstream of the hang) may be consequences of the hang;
  P1-1, P1-2 and P1-3 take a pair unordered even in the lockstep reading with an event
  after such a wait as undecided (P1-1 U2, P1-2 and P1-3 U4), not as a FAIL. On the real kernels
  checked so far, this happens only on inputs that already FAIL P0-2.
- Arrivals alone decide K; a phase whose bytes never land is reported by P0-4
  (bytes of a waited phase), not as a P0-2 hang.
- A static waiter of a barrier array is expected on every completing slot with
  TMA bytes that it does not produce, so two roles that split the slots of one
  TMA barrier array between them leave P0-2 undecided (a missing wait and a split by
  design look alike in the barrier events); it fails only on a slot no role waits on.
  Where the translation bounds the indices each role's waits take per CTA (`wait_reach`,
  kir.md change 37: a role's own constant slots, a slot group a CTA's rank selects, the
  stages a counting loop's counter reaches, a role whose waits a CTA does not reach), a
  role is a static waiter only of the slots its waits can take, so such a split is
  decided; a split that the run's trip counts make beyond those bounds (a role whose
  stage counter reaches fewer stages than another's in this run) stays undecided. A
  consumer that waits on some slots of the array but skips others it should consume is
  caught only where it has no event on the skipped slot (undecided where another role
  waits on it).
- Expect-before-load is checked within a role that arrives or expects on the slot. A
  role that only loads into a slot another role arms is a lander: its bytes are put in
  the first phase they can complete by its issue order, so P0-4 is undecided where that
  order does not settle the phase (a role that both arrives and loads but expects nothing
  still fails).
- Segments split one dim; rows of pointer offsets need non-overlapping strides.
  For a contiguous tensor, a column overrun into the next row hits an element of
  that row and is not a P0-1 violation (on an output it shows up as a P0-3
  double write).
- Overflow is detected only on `addr`-marked add/sub/mul/shl/trunc, as signed
  wrap or a changed value at the node's width (any width; the frontends mark
  only address paths), and only on the lanes whose value is used: in the offsets
  of a global access, a lane its mask turns off counts no overflow, nor does the
  scalar operand of a `splat` none of whose lanes the access uses (Eval.lean
  `evalTExprC`); a wrap in a `let` counts on every lane. A shift whose operand
  adds a constant LLVM may have shrunk to the bits the shift keeps (in its expression
  or a `let` of one of its variables, also in a loop body; one whose search needs more than
  256 variables followed counts as such) is not decided (P0-1), and so is a lossy trunc of a value that adds zero-extended terms of the
  trunc's width when, with one of those terms read as signed, the value fits
  (LLVM widens a term with `zext` where every use reads only the low bits: a
  64-bit induction variable plus `zext(base)` for the source's 32-bit `base + i`).
  Overflow is detected only in
  role code: host-side Exprs (grid, extents, strides, barrier count and num)
  wrap the same way but record no events (`KV.hostInts`), so a wrap there is not
  reported and the wrapped value is used. An `addr` trunc reads its result as
  signed, so truncating a value in [2^31, 2^32) to i32 FAILs even if the result
  is zero-extended again before use. The operand a
  scalar `select` does not choose is not evaluated (its wraps and metadata loads
  are dead; a masked scalar load,
  `select(mask, load(T, [select(mask, off, 0)]), other)`, reads nothing where
  the mask is false); a tensor `select` evaluates both operands on every lane, and
  an operand's overflow counts only on the lanes that choose it.
- Elements are memory offsets: views that alias the same memory count as one
  element.
- P1-1 cost: the ledger dominates; an attention backward's P1 KIR (2 CTAs x 7
  roles, up to 68k events, 3150 TMEM accesses, 27k conflicting pairs per input)
  takes 2-3 min for 9 inputs on an x86 host, report and theorem included (its P0
  file: 8-10 min).
- Cost (native libKV.so): evaluation is cheap (about 0.6 s for 63k events with
  655k tensor-expression lanes, about 1 s to decide P0-3 over 1.3M intended
  elements); the phase ledger dominates on large role counts. A block-scaled
  attention backward kernel (2 CTAs x 11 roles, 27.7k events) takes about 105 s for the
  report; its theorems add no evaluation (`#lkv_check`: one evaluation per input), while
  the earlier form with one `native_decide` theorem per spec (`--legacy-theorems`), each
  re-evaluating the kernel (and P0-2/P0-4 their ledgers), took 515 s. Emitted files with
  20k AST nodes elaborate in about 6 s.
