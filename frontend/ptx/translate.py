# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""PTX core translator: one kernel's PTX + its LaunchRecords -> Facts.

    translate(ptx_text, entry, launch_records, policy) -> Facts
    translate_p1(ptx_text, entry, launch_records, policy) -> (Facts | None, {spec: result})
                                                   the P1 pass of both P1 specs, one
                                                   spec's refusal kept from the other's
    policy(family, **overrides) -> dict            the adapter conventions below
    param_table(records, family, fn, leaves) -> [param]
                                                   Memory's view of LaunchRecords
    mark_addr(kir)                                 frontend/cute/to_kir.py's (per role)
    writes(ptx_text, entry, params) -> [tensor] | None
                                                   the tensors a kernel may write, for
                                                   the stale-data checks of a refused one
    function_writes(fn, shared, params) -> [tensor] | None
                                                   the same on a parsed function
    guarded(facts, run), role_warps(role, nwarps), split_role(make, tree, w0, nw, ...)
                                                   the driver's parts nbar.py's pass
                                                   shares: refusals, a role's warps, its
                                                   translation per run of warps

The family assembly code (frontend/ttgir/to_kir.py build, frontend/cute/to_kir.py
Variant.kir) turns Facts into its KIR with its own naming, inputs and output files: it
keeps its tensors (shape/stride params, segments, roles, metadata contents), params,
inputs, grid (from the LaunchRecords), CLC tables and report, and takes the roles,
barriers, the tensors touched and written, the scalar params read and the work-event
count from the Facts. KIR `ir` is "ptx".

Where a variant runs: one translate() per compiled kernel (TTGIR spec, CuTe digest),
with the LaunchRecords of every launch of it (they must agree on block and cluster; the
first names the params unless the policy gives them).

Policy (a dict; `policy()` fills the family defaults):
    family          "ttgir" | "cute"
    roles           "partition": the roles of cfg.roles (default / partition<k>, the
                    TTGIR names), no splitting: a branch on the warp is a mask;
                    "warps": partition refinement from the whole block, roles
                    warps<a>_<b> (CuTe)
    src_root        the export root: KIR locs name files below it
    generated       {path: KIR name} (TTGIR): generated sources, source files like those
                    below src_root, their KIR locs `<name>:line` (_locs)
    loc_prefix      "fbcode/" (TTGIR) or "" (CuTe)
    loc_mode        "file_line": the innermost .loc frame below src_root (TLX, DSL
                    4.6.1); "line_only": DSL 4.4.2, the one .file is the
                    kernel file and only lines are trusted, a .loc on a blank or comment
                    position (or past the line's end) inherits the previous one;
                    instructions without a loc inherit the previous one
    asm_locs        True (DSL 4.6.1): an instruction inside inline asm takes the loc of
                    the asm block's start (synthetic asm locs)
    barrier_names   "ast" (TLX: the init line's assignment target) | "offset" (mbar_<off>)
    barrier_split   split barrier runs by their dynamic uses (CuTe) or not (TLX)
    max_iters       `while` budget: 65536 (TTGIR WHILE_FUEL) or the case's max_iters
    tpi             "one": threads_per_issue 1, arrive n = issuing threads (TTGIR);
                    "gcd": threads_per_issue = gcd of a role's arrive counts (CuTe; in
                    a P1 pass of their issuing threads, mem.Memory.barriers)
    vectorize       True (TTGIR): a global access of all issuing threads is one event
                    with TExpr offsets over the threads, like the TTGIR frontend's one
                    event per tensor operation; False (CuTe): per-thread events in a
                    thread loop, like the CuTe frontend's (interp.Translator.mem_event)
    tma             "desc" (TTGIR): TMA events on host descriptors, no base footprint;
                    "footprint" (CuTe): a tma_load plus its gload footprint on the base,
                    stores and reduces as gstore/gatomic footprints (tma.py)
    desc_names      "param" (TTGIR: the jit name, the kernel's <d>.shape.i params) or
                    "tma" (CuTe: tma<k>_<base>, synthetic <d>.shape.i params; tma.py)
    ptxas           the V-string of the compiler that built the kernel's cubin (CuTe:
                    its .note.nv.tkinfo, tma.tkinfo_version); unset, the LaunchRecords'
                    "ptxas" (TTGIR: `ptxas --version` at dump time). A TMA or bulk copy
                    several lanes of a warp may execute is translated only if it is in
                    tma.ISSUE_PTXAS and the PTX .target in tma.ISSUE_TARGETS (or the
                    compiler's tma.ISSUE_ONLY entry), else refused (tma.py, "Issuing
                    threads")
    blocks          {descriptor: block} (TTGIR: a host descriptor's !tt.tensordesc block,
                    KIR order): its KIR box; Triton cuts a block into hardware boxes
                    (the record's), one message each, which tma.py merges into one event
    params          param_table() of the LaunchRecords, or the adapter's own
    tensors         {tensor: {"elem_bytes"}} of the tensors the pointer params name
                    (CuTe: optionally the first launch's "shape" and "strides", which
                    pick the base of a descriptor over an aliased tensor, tma.py)
    gsync           True (opt-in): the global-synchronization events of gsev.py (kir.md change
                    18: sync tensors, gsig/gwait/gclaim, relay slots, named_bar events),
                    Facts.sync; a kernel with no sync tensor translates as without it
    sync_tensors    [tensor] (policy gsync): tensors the case declares sync tensors
    claims          "representative" (policy gsync): a claim's old value is the value the
                    CTAs claiming in turn read (gsev.py)
    relay_channels  [{symbol, start, slots, stride, name?}] (policy gsync): shared-memory
                    relay channels (gsev.py)
    protocols       [{"tensor", "start"?}]: protocol regions on the tensors' words, cut out
                    before the CFG shape check and read per CTA from `__proto<k>`
                    (proto.py; frontend_ptx.md "Protocol regions"); no sync tensors
    p1              the P1 specs of the P1 pass (True: ["P1-1"]), any family: "P1-1"
                    (tmem.py) adds the tmem and tmem_wait events of P1-1 and sets
                    Facts.tmem (refusals tagged R1-R6, R10), "P1-2" (bulk.py) the bulk store,
                    group and write events of P1-2 (refusals tagged "P1-2:"); either adds
                    the named_bar events and splits a role whose warps issue an mbarrier
                    wait, arrive or commit only in part (a split TTGIR partition's parts are
                    named <partition>_w<first>_<last>; refusals tagged R7); Facts.p1 names
                    the specs the Facts decide (translate_p1 runs it)
    work            {"fields": [name, ...], "mode": "gate" (TTGIR) | "each" (CuTe),
                    "per": [fields naming tensor segments], "sites": anchor sites}: a
                    site is anchors.Site or a dict {field, kind: "load" | "assign" |
                    "novalue", instr: (function, index in fn.instructions(), line),
                    detail: {tensor (load) | reg (assign)}}; "per": {field: [tensors
                    whose segments it names]}; a "novalue" field (it is defined there
                    but no instruction holds its value, anchors.py) is -1, refused in a
                    role that accesses a tensor whose segments it names

Facts (refusals non-empty: the variant is refused, everything else empty):
    kernel, target ("sm_100" / "sm_103"), block, cluster
    roles      [{"name", "w0", "warps", "threads_per_issue", "body", "group"?}]: bodies are KIR
               statements (frontend/kir.py), addr marks applied per role (mark_addr,
               frontend/cute/to_kir.py's, plus: the mul.hi and sign-extension
               expansions are not marked)
    barriers   [{"name", "count", "num", "place"}] (KIR; `place`: change 25)
    tensors    {name: {"uses": [gload|gstore|gatomic], "metadata", "elem_bytes"}}:
               the tensors the bodies access or `load`
    params     {name: width}: KIR scalar params the bodies read (ld.param)
    written    [tensor]: tensors with a gstore or gatomic, descriptors with a
               tma_store or tma_reduce
    descs      {name: {kind: "host" | "bulk", base, elem_bytes, box, shape, strides,
               uses}}: the KIR `desc` tensors the bodies name (tma.py), shape/strides KIR
               JSON over `params` (None for a bulk descriptor: the assembly gives it its
               base's extent and stride 1, as the CuTe frontend); role, segments
               (tma.segment_dims for an inherited one) and metadata are the assembly's
    values     [{param: value}] per LaunchRecord: the synthetic params of `descs`
               (CuTe <d>.shape.i, <d>.stride.i, <d>.off; TTGIR's are the kernel's own),
               which the assembly adds to each input
    work_events  number of work events emitted
    clc        the bodies use CLC (sync.py): the assembly declares __clc_response,
               __clc_schedule and __clc_launched and makes the per-schedule inputs, as
               frontend/ttgir/to_kir.py build does for its Translator's uses_clc
    tmem       the P1 pass of P1-1: the P1 KIR's top-level `tmem` {"cols", "base"}, None if
               the kernel allocates and accesses no TMEM (P1-1 has nothing to check)
    p1         the P1 pass: the P1 specs the Facts decide ([] outside it, or if neither has
               anything to check): "P1-1" iff `tmem` is set, "P1-2" iff the kernel has a
               bulk store, and with it cta_threads, the block's threads (KIR `cta_threads`:
               a named barrier of that count has every thread of the CTA, idle warps
               included); the KIR's top-level `p1` (kir.md change 15) where it names P1-2
    refusals   [{"kind": "gap" | "error", "msg"}]; an exception of the core is an "error"
               refusal (at the instruction being translated, if any), never raised

CLI (eyeballing dumps): python3 -I translate.py --dump DUMP.json [--case
CASE.json] [--body] [--kir] prints the Facts of every variant of a TTGIR or CuTe dump;
--kir assembles a minimal KIR (constant shapes from the first launch) and validates it
with frontend/kir.py.
"""

import argparse
import bisect
import copy
import importlib.util
import itertools
import json
import re
import sys
from collections import Counter
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import NoReturn

if __package__ in (None, ""):  # python3 -I path/to/translate.py
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    __package__ = "ptx"  # noqa: A001

from . import (  # noqa: E402
    bulk,
    cfg as C,
    cluster,
    gring,
    gsev,
    gsync,
    interp,
    launch,
    mem as M,
    nondet,
    ops,
    p1specs,
    parse,
    proto,
    regions as R,
    sync,
    tma,
    tmem,
    xchg,
)

DEFAULTS = {
    "ttgir": {"family": "ttgir", "roles": "partition", "loc_prefix": "fbcode/",
              "loc_mode": "file_line", "asm_locs": False, "barrier_names": "ast",
              "barrier_split": False, "max_iters": 1 << 16, "tpi": "one", "vectorize": True,
              "tma": "desc", "desc_names": "param", "ptxas": None},
    "cute": {"family": "cute", "roles": "warps", "loc_prefix": "", "loc_mode": "line_only",
             "asm_locs": False, "barrier_names": "offset", "barrier_split": True,
             "max_iters": 4096, "tpi": "gcd", "vectorize": False,
             "tma": "footprint", "desc_names": "tma", "ptxas": None},
}  # fmt: skip


# a bulk store (P1-2's subject): cp{.reduce}.async.bulk{.tensor.Nd}.global.shared{::cta}...
_BULK_STORE = re.compile(
    r"cp(\.reduce)?\.async\.bulk(\.tensor\.\dd)?\.global\.shared(::cta)?\."
)
# an async-proxy access of shared memory (P1-3's subject): a bulk copy into or out of it (not
# a commit, wait or prefetch), a CLC response
_ASYNC_PROXY = re.compile(
    r"cp(\.reduce)?\.async\.bulk\.(tensor\.\dd\.)?(shared|global\.shared)"
    r"|clusterlaunchcontrol\.try_cancel"
)


def _strip_issuers(stmts: list, partial: bool = True) -> None:
    """With `partial`, drop the `issuer` of the bulk writes and the bulk_commit / bulk_wait
    events of a role some of whose threads skip a bulk async-group instruction (P2-1 cannot
    apply its groups to every issuer; kir.md change 51)."""
    if not partial:
        return
    stmts[:] = [s for s in stmts if s.get("ev") not in ("bulk_commit", "bulk_wait")]
    for s in stmts:
        s.pop("issuer", None)
        for k in ("then", "else", "body"):
            if isinstance(s.get(k), list):
                _strip_issuers(s[k])


def policy(family: str, **overrides) -> dict:
    return {**DEFAULTS[family], "src_root": "", "params": [], "tensors": {},
            "work": {"fields": [], "mode": "gate" if family == "ttgir" else "each",
                     "sites": []}, **overrides}  # fmt: skip


@dataclass
class Facts:
    kernel: str
    target: str = ""
    block: tuple = ()
    cluster: tuple = (1, 1, 1)
    roles: list = field(default_factory=list)
    barriers: list = field(default_factory=list)
    tensors: dict = field(default_factory=dict)
    params: dict = field(default_factory=dict)
    written: list = field(default_factory=list)
    work_events: int = 0
    clc: bool = False
    descs: dict = field(default_factory=dict)
    values: list = field(default_factory=list)
    tmem: dict | None = None
    p1: list = field(default_factory=list)
    cta_threads: int = 0
    sync: dict = field(default_factory=dict)  # policy gsync: {sync tensor: word bits}
    refusals: list = field(default_factory=list)
    # findings that block no verdict, {"loc", "msg"} each (interp.Kernel.notes; the KIR's
    # top-level `notes`, kir.md change 27)
    notes: list = field(default_factory=list)
    # "claims" when the KIR leans on a representative schedule (gsev.py)
    representative: list = field(default_factory=list)
    # the spins on shared memory translated as nothing: {"role", "loc", "line"} each
    # (interp.Translator.run_spin; p0_top)
    spins: list = field(default_factory=list)
    # counter words (KIR change 35): the words the spins read (the candidates), and in the
    # translation with counters each word's name (p0_top)
    counter_cands: set = field(default_factory=set)
    counters: dict = field(default_factory=dict)
    # policy protocols: [(proto.Region, proto.Record)] of the regions the roles reached
    protocols: list = field(default_factory=list)
    # policy exchanges: {(first warp, warps) of a role's translation: the (region, byte)
    # it read through an exchange} where check passed (the P0-6 pass's, nbar.py)
    xchg_used: dict | None = None
    # the elements parts of a split role read without a value that a relay may give
    # (Kernel.xchg_wants: translate translates the variant again with them relayed)
    xchg_wants: set = field(default_factory=set)


# Translations with handoff channels per variant: a round's new channels (a role that read
# a channel puts another, KIR change 28) translate it again with them.
_HANDOFF_ROUNDS = 4


class _Handoffs(Exception):
    """A data value reached a root, and some stores may put handoff channels: translate
    again with them (interp.py, frontend_ptx.md "Handoffs")."""

    def __init__(self, first: interp.DataRoot, channels: dict):
        super().__init__(str(first))
        self.first, self.channels = first, channels


def translate(ptx_text: str, entry: str, launch_records: list, pol: dict,
              module=None) -> Facts:  # fmt: skip
    """The Facts of one kernel; a refusal stops the variant. `module`: ptx_text already
    parsed (never modified: the translation works on a copy of the entry function). A
    variant (either family) refused because a data value reaches a root, without the policy
    gsync (and not opted out of it, `gsync` False), whose entry has a fetch-add the census
    reads as a work claim or a last-arriver ticket, is translated again with gsync and its
    claims under the representative schedule (`auto_claims`); one refused for data (a root,
    or a warp-specialize decision) whose entry has an integer ld.shared, again with the
    shared-memory exchanges (xchg.py; policy `exchanges`, absent: tried), with the claims
    too if both apply. It keeps the first translation without a refusal, else the first
    refusal with why each retry did not carry it."""
    facts = _relayed(ptx_text, entry, launch_records, pol, module)
    if not (facts.refusals and _DATA_REFUSAL.search(facts.refusals[0]["msg"])):
        return facts
    claims = {"gsync": True, "claims": "representative"}
    tries = []
    if (pol.get("family") in ("ttgir", "cute") and "gsync" not in pol
            and _DATA_ROOT.search(facts.refusals[0]["msg"])
            and auto_claims(ptx_text, entry, pol, module)):  # fmt: skip
        tries.append(("the claims under the representative schedule", claims))
    if "exchanges" not in pol and _exchanges(module or parse.parse(ptx_text), entry):
        tries.append(("shared-memory exchanges", {"exchanges": True}))
        if len(tries) == 2:
            tries.append(("the claims and shared-memory exchanges",
                          {**claims, "exchanges": True}))  # fmt: skip
    notes = []
    for what, extra in tries:
        again = _relayed(ptx_text, entry, launch_records, {**pol, **extra}, module)
        if not again.refusals:
            return again
        notes.append(f"translated again with {what}: {again.refusals[0]['msg']}")
    if notes and facts.refusals[0]["kind"] != "error":
        facts.refusals = [dict(facts.refusals[0], msg=(
            f"{facts.refusals[0]['msg']} ({'; '.join(notes)})"))]  # fmt: skip
    return facts


# Translations again with relays per variant: a round's new wanted elements translate it
# again with them too.
_RELAY_ROUNDS = 3


def _relayed(ptx_text, entry, launch_records, pol, module) -> Facts:
    """_translate_once; a translation with exchanges refused for data in which parts of a
    split role read elements another part may have written (Facts.xchg_wants) again with
    those relayed (policy xchg_relays: xchg.py, "Relays"), while that adds some; the first
    one without a refusal, else the first refusal with why the relays did not carry it."""
    facts = _translate_once(ptx_text, entry, launch_records, pol, module)
    relays: set = set(pol.get("xchg_relays") or ())
    for _ in range(_RELAY_ROUNDS):
        new = set(facts.xchg_wants) - relays
        if not (pol.get("exchanges") and facts.refusals and new
                and _DATA_REFUSAL.search(facts.refusals[-1]["msg"])):  # fmt: skip
            return facts
        relays |= new
        again = _translate_once(ptx_text, entry, launch_records,
                                {**pol, "xchg_relays": tuple(sorted(relays, key=repr))},
                                module)  # fmt: skip
        if not again.refusals:
            return again
        if again.refusals[0]["msg"] != facts.refusals[0]["msg"]:
            facts.refusals = [dict(facts.refusals[0], msg=(
                f"{facts.refusals[0]['msg']} (translated again with the relays of "
                f"{len(relays)} element(s): {again.refusals[0]['msg']})"))]  # fmt: skip
            return facts
        facts = again
    return facts


def _exchanges(module, entry: str) -> bool:
    """The entry has a shared-memory read some exchange may give (xchg.py): an integer
    ld.shared or an ldmatrix .m8n8.x{1,2,4}.shared.b16."""
    try:
        fn = module.function(entry)
    except KeyError:
        return False
    return any(_EXCHANGE_READ.fullmatch(i.opcode) for i in fn.instructions())


_EXCHANGE_READ = re.compile(
    r"ld\.shared(\.v[24])?\.[bsu](8|16|32|64)|ldmatrix\.sync\.aligned\.m8n8\.x[124]\.shared\.b16"
)


# A refusal of a data value at a root (interp.DataRoot's message, slice soundness).
_DATA_ROOT = re.compile(r"\(slice soundness\)|becomes data")
# ... or of a warp-specialize decision on data (interp.Translator.record_gate): the
# refusals the exchanges may carry (xchg.py)
_DATA_REFUSAL = re.compile(r"\(slice soundness\)|becomes data|depends on data")


def auto_claims(ptx_text: str, entry: str, pol: dict, module=None) -> bool:
    """The entry (and what it calls) has a fetch-add that gsev.py models as a claim: a work
    cursor or a last-arriver ticket (gsev.CLAIM_IDIOMS)."""
    try:
        sites = gsync.function_census(
            module or parse.parse(ptx_text),
            entry,
            gsync.HELPERS,
            pol.get("src_root", ""),
        )["sites"]
    except Exception:  # noqa: BLE001 - no census, no retry
        return False
    return any(
        s["kind"] == "fetch" and s.get("idiom") in gsev.CLAIM_IDIOMS for s in sites
    )


def _translate_once(ptx_text: str, entry: str, launch_records: list, pol: dict,
                    module=None) -> Facts:  # fmt: skip
    """translate without the retry with claims."""
    facts = Facts(entry)
    run = _translate_gsync if pol.get("gsync") is True else _translate
    first, channels, last = None, None, None
    for _ in range(_HANDOFF_ROUNDS + 1):
        try:
            guarded(
                facts,
                lambda facts=facts, channels=channels: run(
                    facts, ptx_text, entry, launch_records, pol, channels, module
                ),
            )
            break
        except _Handoffs as h:
            first, last = first or h.first, h
            facts, channels = Facts(entry), h.channels
    else:  # rounds left new channels untried: that round's refusal stands
        if last is not None:  # (every round raised _Handoffs)
            facts.refusals.append({"kind": last.first.kind,
                                   "msg": f"{last.first} (after {_HANDOFF_ROUNDS} rounds of channels)"})  # fmt: skip
    if (
        first is not None and facts.refusals
    ):  # the first refusal, and why the channels did not carry it
        kind = "error" if facts.refusals[0]["kind"] == "error" else first.kind
        facts.refusals = [{"kind": kind, "msg": f"{first} (translated again "
                           f"with the handoff channel(s) {', '.join(channels or ())}: "
                           f"{facts.refusals[0]['msg']})"}]  # fmt: skip
    if not facts.refusals and facts.counter_cands and not pol.get("p1"):
        facts = _with_counters(facts, lambda f, p: guarded(f, lambda: run(
            f, ptx_text, entry, launch_records, p, channels, module)), pol)  # fmt: skip
    if facts.refusals:
        facts.roles, facts.barriers, facts.tensors, facts.params = [], [], {}, {}
        facts.descs, facts.values, facts.tmem, facts.p1 = {}, [], None, []
        facts.notes = []
    return facts


def _with_counters(facts, run, pol: dict):
    """The P0 translation again with the words its spins read as counter words (KIR change
    35, policy `_counters`: (region, offset) -> name): a word some write the pattern does not
    allow may touch (interp.CounterBreak) is dropped and the rest translated again. It
    replaces `facts` unless it refuses (the spins stay translated as nothing then)."""
    words = sorted(facts.counter_cands)
    while words:
        again = Facts(facts.kernel)
        try:
            run(again, {**pol, "_counters": {w: f"{w[0]}+{w[1]}" for w in words}})
        except interp.CounterBreak as e:
            words.remove(e.word)
            continue
        return facts if again.refusals else again
    return facts


# The tag of a refusal that one P1 spec's rules make: tmem.py's R1-R6 and R10 (P1-1),
# bulk.py's "P1-2:" (P1-2), proxy.py's and bulk.py's "P1-3:" (P1-3). R7 (named barriers, a
# role split by issuing warps), the P0 rules the pass runs again and bulk.py's untagged
# refusals of what P1-2 and P1-3 both read are every spec's.
_P1_TAG = re.compile(r"(?:^|: )(R(?:10|[12356])|P1-2|P1-3): ")


def p1_spec_of(msg: str) -> str | None:
    """The P1 spec whose rules made a refusal (its tag), None if every spec needs what it
    refuses."""
    m = _P1_TAG.search(msg)
    if m is None:
        return None
    return m.group(1) if m.group(1) in ("P1-2", "P1-3") else "P1-1"


def translate_p1(ptx_text: str, entry: str, launch_records: list, pol: dict,
                 module=None, specs=p1specs.SPECS) -> tuple:  # fmt: skip
    """The P1 pass of one kernel for `specs` (both by default, every family): (Facts or
    None, {spec: (kind, text)} in `specs` order), kind "kir" for a spec the Facts decide
    (facts.p1, with facts.tmem for P1-1 and facts.cta_threads for P1-2), "none" for one
    with nothing to check in the kernel (no TMEM allocated or accessed, no bulk store:
    p1specs.NONE), "gap" or "error" for a refused one with the refusal's message. The Facts are
    None if they decide no spec. One spec's refusal never takes another's verdicts: a
    refusal one spec's rules make (p1_spec_of) leaves that spec refused and translates the
    kernel again for the others; any other refusal (of what both specs read, or of an
    event one of them adds, e.g. a shared-memory write of P1-2 under a branch on data)
    translates the kernel again for each spec alone, and each alone gets its own result
    (the first spec that translates alone gives the Facts; another one that does too is
    refused with the refusal of the two together)."""
    module = module or parse.parse(ptx_text)
    has = p1_present(module.function(entry).instructions())
    results = {s: ("none", p1specs.NONE[s]) for s in specs if not has[s]}
    todo, facts = [s for s in specs if has[s]], None
    while todo:
        f = translate(ptx_text, entry, launch_records, {**pol, "p1": todo}, module)
        if not f.refusals:
            facts = f
            for s in todo:
                results[s] = ("kir", "") if s in f.p1 else ("none", p1specs.NONE[s])
            break
        r = f.refusals[0]
        s = p1_spec_of(r["msg"])
        if len(todo) == 1 or s in todo:
            results[s if s in todo else todo[0]] = (r["kind"], r["msg"])
            todo = [t for t in todo if t != s] if len(todo) > 1 else []
            continue
        facts = _p1_each_alone(ptx_text, entry, launch_records, pol, module, todo, r,
                               results)  # fmt: skip
        break
    return (facts if facts is not None and facts.p1 else None), {
        s: results[s] for s in specs
    }


def p1_present(instrs) -> dict:
    """{spec: whether the kernel has anything it checks}: a tcgen05 instruction for P1-1
    (TMEM), a bulk store for P1-2, an async-proxy access of shared memory for P1-3."""
    return {"P1-1": any(i.opcode.startswith("tcgen05.") for i in instrs),
            "P1-2": any(_BULK_STORE.match(i.opcode) for i in instrs),
            "P1-3": any(_ASYNC_PROXY.match(i.opcode) or (
                i.opcode.startswith("cp.async.bulk.tensor.") and ".tile::gather4." in i.opcode
            ) for i in instrs)}  # fmt: skip


def _p1_each_alone(
    ptx_text, entry, launch_records, pol, module, todo, refusal, results
):
    """translate_p1's translation of each spec of `todo` alone, after `refusal` of them
    together that no one spec's rules made: puts each spec's result in `results` and
    returns the Facts of the first spec that translates alone (None if none does); another
    one that does too gets `refusal`, since the two do not translate together."""
    facts = None
    for t in todo:
        alone, got = translate_p1(ptx_text, entry, launch_records, pol, module, (t,))
        if alone is not None and facts is not None:
            got = {t: (refusal["kind"], f"{refusal['msg']} (translated in one P1 KIR with "
                                        f"{', '.join(facts.p1)})")}  # fmt: skip
        elif alone is not None:
            facts = alone
        results.update(got)
    return facts


def p0_top(facts) -> dict:
    """The top-level fields of the P0 KIR of a P0 pass's Facts beyond the family's
    assembly: `spins` where a role spins on shared memory (kir.md change 29), `counters`
    where the translation has counter words (change 35)."""
    out = {"spins": list(facts.spins)} if facts.spins else {}
    if facts.counters:
        out["counters"] = sorted(facts.counters.values())
    return out


def notes_top(facts) -> dict:
    """The top-level `notes` of a KIR from its Facts (kir.md change 27): the translation's
    findings that block no verdict, if any (every family's writer adds them)."""
    return {"notes": list(facts.notes)} if facts.notes else {}


def p1_top(facts) -> dict:
    """The top-level P1 fields of the P1 KIR of a P1 pass's Facts: `tmem` where they decide
    P1-1, `p1` and `cta_threads` where they decide P1-2 (kir.md changes 10 and 15: a KIR
    with `tmem` and no `p1` decides P1-1)."""
    out = {"tmem": facts.tmem} if facts.tmem is not None else {}
    if "P1-2" in facts.p1 or "P1-3" in facts.p1:
        out |= {"p1": list(facts.p1), "cta_threads": facts.cta_threads}
    return out


def guarded(facts, run) -> bool:
    """Run `run()`, one variant's translation into `facts` (every pass: nbar.py's too): a
    refusal (interp.Unsupported, of its kind; a CfgError or RegionError: a gap) or any
    other exception is appended to facts.refusals, never raised, but _Handoffs (translate
    the variant again with handoff channels) and interp.CounterBreak (again without that
    counter word). True if refused."""
    try:
        run()
    except (_Handoffs, interp.CounterBreak):
        raise
    except interp.Unsupported as e:
        facts.refusals.append({"kind": e.kind, "msg": str(e)})
    except interp.E.Undefined as e:  # (exchanges: an undefined value reached KIR)
        facts.refusals.append({"kind": "gap", "msg": str(e)})
    except (C.CfgError, R.RegionError) as e:
        facts.refusals.append({"kind": "gap", "msg": str(e)})
    except Exception as e:  # a PtxSyntaxError, bad inputs or a bug: refused, not raised
        facts.refusals.append({"kind": "error", "msg": f"{type(e).__name__}: {e}"})
    return bool(facts.refusals)


def _translate_gsync(facts, ptx_text, entry, records, pol, handoffs=None,
                     module=None) -> None:  # fmt: skip
    """_translate with the global-synchronization events (policy gsync): again with more
    sync tensors while a translation finds some (gsev.Restart), at most 8 times. A tensor
    the variant reads as metadata and also writes stays a metadata tensor: its KIR marks
    it `metadata_written` (KIR change 41), and Lean leaves an input undecided where a
    write or sync event meets an element a load read."""
    sync = set(pol.get("sync_tensors") or ())
    confined = {
        p["tensor"] for p in pol.get("protocols") or ()
    }  # proto.py: no sync words
    try:
        sites = gsync.function_census(
            module or parse.parse(ptx_text),
            entry,
            gsync.HELPERS,
            pol.get("src_root", ""),
        )["sites"]
        sync |= gsev.seed(sites, pol.get("params") or [], pol.get("tensors") or {})
    except Exception:  # noqa: BLE001 - the seed only saves restarts
        pass
    sync -= confined
    for _ in range(8):
        f = Facts(entry)
        f.xchg_wants = facts.xchg_wants  # (kept by a translation refused)
        try:
            _translate(
                f, ptx_text, entry, records, {**pol, "_sync": sync}, handoffs, module
            )
        except gsev.Restart as r:
            if r.names & confined:
                raise interp.Unsupported("protocol", entry, f"the protocol tensors "
                                         f"{sorted(r.names & confined)} would be sync tensors")  # fmt: skip
            sync |= r.names
            continue
        facts.__dict__.update(f.__dict__)
        return
    raise interp.Unsupported(
        "gsync", entry, f"the sync tensors do not settle ({sorted(sync)})", "error"
    )


class Channels(dict):
    """The handoff channels by name (translate._channels), with `steps`: the stage stride
    of each strided ring channel (its elements the words lo + k S; interp: gets and other
    writes are matched modulo it)."""

    steps: dict = {}


def _strided_apart(k: interp.Kernel, x, y) -> bool:
    """Two ring candidates x, y (region, lo, hi) of one region with the same stage stride S
    (Kernel.handoff_ring_steps) whose words lie apart modulo S: their elements, the words
    lo + k S, never meet (4-byte words: residues apart by at least 4)."""
    sx, sy = k.handoff_ring_steps.get(x), k.handoff_ring_steps.get(y)
    return bool(sx) and sx == sy and sx % 4 == 0 and (x[1] - y[1]) % sx != 0


def _channels(k: interp.Kernel, extern: set) -> dict:
    """The handoff channels of interp.Kernel.handoff_cands: the bytes one role stores that
    overlap no other candidate's and that another role loads after a wait
    (Kernel.handoff_loads; a ring's, Kernel.handoff_rings, also the loads of
    Kernel.handoff_ring_loads, and the rings of one putter each that follow one another
    from the one holding the start of a ring load's bounds, or of the constant of its
    offset without bounds, inside them: Kernel.handoff_ring_spans, handoff_ring_open), by
    name: `<region>+<offset>`, the region of the
    .extern variables (interp._region: their first symbol, `extern` the .extern symbols)
    named `%extern`, the dynamic shared memory they all start at -> (region, lo, hi,
    putter, n), n the elements of a ring (0: one value in every word)."""
    out, cands = {}, k.handoff_cands
    named = {
        ("%extern" if r in extern else r, lo, hi): (r, lo, hi) for r, lo, hi in cands
    }

    def reached(region: str, lo: int, hi: int, roles: set) -> bool:
        # a ring load another role makes may read the rings of one putter each that
        # follow one another from the one holding the start of its bounds (or without
        # bounds, the constant of its offset) inside them: Kernel.handoff_ring_spans,
        # handoff_ring_open
        rings = sorted((x, y) for (rr, x, y), ps in cands.items()
                       if rr == region and len(ps) == 1 and (rr, x, y) in k.handoff_rings)  # fmt: skip
        starts = [(r, a, b, rd) for (r, a, b), rd in k.handoff_ring_spans.items()]
        starts += [(r, c, None, rd) for (r, c), rd in k.handoff_ring_open.items()]
        for r, a, b, readers in starts:
            if r != region or not readers - roles:
                continue
            run = [x for x in rings if x[0] <= a < x[1]]
            while run and (nxt := next((x for x in rings if x[0] == run[-1][1]), None)):
                if b is not None and nxt[1] > b:
                    break
                run.append(nxt)
            if (lo, hi) in run:
                return True
        return False

    for (name, lo, hi), (region, _lo, _hi) in sorted(named.items()):
        roles = cands[region, lo, hi]
        ring = (region, lo, hi) in k.handoff_rings
        loads = [
            *k.handoff_loads.items(),
            *(k.handoff_ring_loads.items() if ring else ()),
        ]
        step = k.handoff_ring_steps.get((region, lo, hi)) if ring else None
        if len(roles) == 1 and not any(
            r == region and a < hi and lo < b and (a, b) != (lo, hi)
            and not _strided_apart(k, (region, lo, hi), (r, a, b))
            for r, a, b in cands
        ) and (any(r == region and lo <= a and b <= hi and readers - roles
                   and (not step or (a - lo) % step == 0)
                   for (r, a, b), readers in loads)
               or (ring and reached(region, lo, hi, roles))):  # fmt: skip
            out[f"{name}+{lo}"] = (
                region,
                lo,
                hi,
                next(iter(roles)),
                (hi - lo) // 4 if ring else 0,
            )
    return out


def _translate(
    facts, ptx_text, entry, records, pol, handoffs=None, module=None
) -> None:
    if pol.get("ptxas") is None:  # TTGIR: dump.py records it in every LaunchRecord
        got = {r.get("ptxas") for r in records}
        pol = {**pol, "ptxas": got.pop() if len(got) == 1 else None}
    module = module or parse.parse(ptx_text)
    fn = module.function(entry)
    # a copy, so that the caller's module stays as it is (lower_switches rewrites the
    # function's body and registers)
    fn = replace(fn, regs=dict(fn.regs))
    facts.target = module.target.removesuffix("a")
    facts.block, facts.cluster = _launch_dims(fn, records)
    specs = ["P1-1"] if pol.get("p1") is True else list(pol.get("p1") or [])
    has = p1_present(fn.instructions())
    specs = [s for s in specs if has[s]]
    extern = {v.name for v in module.vars + fn.vars if v.space == "shared" and v.extern}
    p1 = tmem.P1(specs) if specs else None  # interp.Kernel.p1
    # work anchors by instruction, before the rewrites below shift the indices (they keep
    # the other instructions' objects)
    work_sites = _sites(fn, (pol.get("work") or {}).get("sites", ()))
    switches = C.lower_switches(fn)
    regions = []
    if pol.get(
        "protocols"
    ):  # protocol regions cut out before the shape check (proto.py)
        cfg0 = C.build(fn, check_exits=False)
        roles0, _ = C.roles(cfg0, pol["family"])
        try:
            regions = proto.find(fn, cfg0, roles0, [p["tensor"] for p in pol["protocols"]],
                                 pol["params"])  # fmt: skip
        except proto.ProtocolError as e:
            raise interp.Unsupported("protocol", fn.name, str(e)) from None
        fn = proto.rewrite(fn, regions)
    cfg = C.build_split(fn)
    cfg, roles, dispatch = C.roles_split(fn, cfg, pol["family"], C.build_split)
    locs, srclocs = _locs(fn, pol)
    shared = {v.name for v in module.vars if v.space == "shared"}
    align = {v.name: v.align for v in module.vars + fn.vars if v.space == "shared"}
    mem = M.Memory(
        cfg,
        pol["params"],
        pol["tensors"],
        {
            **pol,
            "shared_symbols": shared,
            "records": records,
            "target": facts.target,
            "shared_align": align,  # cluster.py: the peer-bit mask
            "shared_extern": extern,  # interp.py: one region (shared-write footprints)
            # mem.py: generic shared writes (the state bytes of a switch-loop dispatch)
            "dispatch": dispatch is not None and not dispatch.direct,
        },
    )
    work = pol.get("work") or {}
    k = interp.Kernel(fn, mem, locs, facts.block, facts.cluster, pol["max_iters"],
                 split=pol["roles"] == "warps", vectorize=bool(pol.get("vectorize")),
                 work=work_sites,
                 work_fields=tuple(work.get("fields", ())), work_mode=work.get("mode", "gate"),
                 work_per=dict(work.get("per", {})),
                 srclocs=srclocs, p1=p1, switches=switches,
                 captures={} if dispatch is not None else None,
                 gate_at=dispatch.gate if dispatch is not None else None,
                 handoffs=handoffs, exchanges=bool(pol.get("exchanges")),
                 xchg_protect=tuple(pol.get("xchg_protect") or ()),
                 xchg_relays=tuple(pol.get("xchg_relays") or ()))  # fmt: skip
    k.xchg_wants = facts.xchg_wants  # (kept by a translation refused later)
    k.protocols = {r.k: r for r in regions}
    k.data_pred_ok = frozenset(pol.get("data_pred_ok") or ())
    k.counters = dict(pol.get("_counters") or {})
    k.det = bool(
        pol.get("det")
    )  # kir.md change 51: the P2 facts (a case with `determinism`)
    k.nondet = nondet.analyze(cfg, locs, shared) if k.det else {}
    spins = None
    k.gring_grids = [tuple(r["grid"]) for r in records if r.get("grid")]
    if pol.get("gsync") is True:
        k.gsync = gsev.State(fn, pol.get("_sync") or set())
        k.gsync.claims = pol.get("claims") == "representative"
        k.gsync.channels = list(pol.get("relay_channels") or ())
        spins = k.gsync.spins if k.gsync.sync or k.gsync.spins else None
    translators, first, states = [], None, []
    for role in roles:
        try:
            warps = role_warps(role, facts.block[0] // 32)
            tree = R.build(cfg, role, spins, delays=True)
            got = _role(k, tree, role.name, warps[0], len(warps), pol, role.gate)
            states += [(tr.name, tr.xs) for tr in got if tr.xs is not None]
        except interp.DataRoot as e:
            # the later roles' stores may put a handoff channel that carries the value; with
            # channels, a role that reads one may put another (KIR change 28)
            first = first or e
            continue
        except (gsev.Restart, interp.CounterBreak):
            raise  # translated again (_translate_gsync, _with_counters)
        except Exception:
            if first is not None:  # the first refusal, as without handoffs
                raise first from None
            raise
        if role.padding and not any(
            s["op"] == "event" for tr in got for s in _statements(tr.stmts)
        ):
            continue  # padding warps that emit nothing (cfg.py): no role
        translators += got
    if first is not None:  # (TTGIR partitions: a CuTe role is a range of warps)
        part = pol["roles"] == "partition"
        channels = Channels(
            {**_channels(k, extern), **(gring.channels(k) if part else {})}
        )
        channels.steps = {
            name: k.handoff_ring_steps[(c[0], c[1], c[2])]
            for name, c in channels.items()
            if c[4] and k.handoff_ring_steps.get((c[0], c[1], c[2]))
        }
        if not channels or (handoffs is not None and set(channels) <= set(handoffs)):
            raise first
        merged = Channels({**(handoffs or {}), **channels})
        merged.steps = {**getattr(handoffs, "steps", {}), **channels.steps}
        raise _Handoffs(first, merged)
    if p1 is not None:
        p1.r10(translators)  # (before the arrivals are counted)
    facts.barriers = mem.barriers(translators)
    # KIR change 36: an asynchronous put lands on its landing's slot
    for tr in translators:
        for use, put in tr.async_puts:
            if use is None or use.select is not None or use.event.get("bar") is None:
                raise interp.Unsupported(
                    "st.async",
                    tr.name,
                    "an asynchronous handoff put whose landing has no "
                    "one mbarrier slot (a select between barrier arrays)",
                )
            put["bar"], put["idx"] = use.event["bar"], use.event["idx"]
    interp.check_capture_barriers(k, mem.arrays)
    if k.exchanges:
        try:
            xchg.check(k, states, mem.arrays)
            facts.xchg_used = xchg.used_bytes(states)
        except xchg.Protect as p:  # (raised once: with xchg_protect, check refuses)
            again = Facts(entry)
            _translate(again, ptx_text, entry, records,
                       {**pol, "xchg_protect": p.runs}, handoffs, module)  # fmt: skip
            facts.__dict__.update(again.__dict__)
            return
    sync.wait_reaches(translators, facts.barriers, mem.used_params)  # KIR change 37
    facts.clc = sync.finish(translators, joins=dispatch is not None)
    facts.protocols = [
        (r, k.protocol_records[r.k]) for r in regions if r.k in k.protocol_records
    ]
    facts.tmem = p1.top(translators) if p1 is not None else None
    stores, asyncs = (
        bulk.finish(p1.bulk, translators)
        if p1 is not None and p1.bulk is not None
        else (False, False)
    )
    facts.p1 = (
        ["P1-1"] * (facts.tmem is not None)
        + ["P1-2"] * (stores and "P1-2" in specs)
        + ["P1-3"] * (asyncs and "P1-3" in specs)
    )
    if "P1-2" in facts.p1 or "P1-3" in facts.p1:
        facts.cta_threads = facts.block[0] * facts.block[1] * facts.block[2]
    parts = {}  # partition -> its translators (a P1 pass splits a partition by warps)
    for tr in translators:
        parts[tr.name] = parts.get(tr.name, 0) + 1
    for tr in translators:
        name = (
            tr.name
            if pol["roles"] == "partition" and parts[tr.name] == 1
            else f"{tr.name}_w{tr.w0}_{tr.w0 + tr.nw - 1}"
            if pol["roles"] == "partition"
            else f"warps{tr.w0}_{tr.w0 + tr.nw - 1}"
        )
        _strip_issuers(tr.stmts, tr.bulk_partial)
        r = {"name": name, "w0": tr.w0, "warps": tr.nw, "threads_per_issue": tr.tpi,
             "body": tr.stmts}  # fmt: skip
        if k.handoffs and name != tr.name and pol["roles"] == "partition":
            r["group"] = tr.name  # the parts of a partition (KIR change 17)
        _drop_dead_lets(r["body"])
        mark_addr({"roles": [r]})
        facts.roles.append(r)
        facts.work_events += tr.work_events
        facts.spins += [{"role": name, "loc": loc, "line": line}
                        for line, loc in sorted(tr.spins.items())]  # fmt: skip
    loaded = {
        n["tensor"]
        for r in facts.roles
        for n in _expr_nodes(r["body"])
        if n.get("e") == "load"
    }
    for name, t in mem.tensors.items():
        if t["uses"] or name in loaded:
            facts.tensors[name] = {"uses": sorted(t["uses"]), "metadata": name in loaded,
                                   "elem_bytes": t["elem_bytes"]}  # fmt: skip
    facts.descs, facts.values = mem.tma.facts()
    facts.written = sorted(
        [n for n, t in facts.tensors.items() if {"gstore", "gatomic"} & set(t["uses"])]
        + [
            n
            for n, d in facts.descs.items()
            if {"tma_store", "tma_reduce"} & set(d["uses"])
        ]
    )
    facts.params = dict(sorted(mem.used_params.items()))
    facts.notes = list({(n["loc"], n["msg"]): n for n in k.notes}.values())
    if k.gsync is not None:
        facts.representative = sorted(k.gsync.used)
        facts.sync = {n: mem.tensors[n]["elem_bytes"] * 8 for n in sorted(k.gsync.sync)
                      if n in mem.tensors}  # fmt: skip
        for n in facts.sync:
            t = facts.tensors.setdefault(
                n, {"uses": [], "elem_bytes": mem.tensors[n]["elem_bytes"]}
            )
            # no metadata, unless the kernel also reads some of its words plainly (mem.py
            # _sync_read: their launch-time contents; the KIR marks it metadata_written)
            t["metadata"] = n in k.sync_reads
        _check_sync_reads(k, facts)
    _check_write_only(k, mem, loaded)
    facts.counter_cands, facts.counters = set(k.counter_cands), dict(k.counters)


# the events that name a sync word (kir.md change 18; frontend/kir.py SYNC_EVENTS)
_GSYNC_EVENTS = ("gsig", "gwait", "gclaim", "gtake", "gdirty")


def _check_sync_reads(k, facts) -> None:
    """Refuse a plain read of word c of a sync tensor (mem.py _sync_read) where a sync event
    of the translation may name word c: each such event's index must be a constant other
    than c. (Lean checks it again on every input, KIR change 41; refusing here spares a
    KIR whose every input would be undecided, e.g. a read of a ring's words that no ring
    get covers.)"""
    for name, reads in sorted(k.sync_reads.items()):
        for r in facts.roles:
            for s in _statements(r["body"]):
                if s.get("op") != "event" or s.get("ev") not in _GSYNC_EVENTS:
                    continue
                if s.get("tensor") != name:
                    continue
                idx = s.get("index") or {}
                if idx.get("e") == "const" and idx.get("v") not in reads:
                    continue
                c = idx.get("v") if idx.get("e") == "const" else min(reads)
                op, loc = reads.get(c, reads[min(reads)])
                raise interp.Unsupported(op, loc, f"a read of the sync tensor {name} outside a "
                                                  "spin wait")  # fmt: skip


def _check_write_only(k, mem, loaded: set) -> None:
    """Refuse the kernel if a tensor whose
    data-predicated st.global ran as if always taken (interp Translator._write_only_output)
    is also read by it: a load or atomic of it (its uses beyond gstore, TMA footprints
    included), a metadata read, or a sync word of the gsync policy."""
    for name, (op, loc) in sorted(k.data_pred_writes.items()):
        uses = set(mem.tensors.get(name, {}).get("uses", ())) - {"gstore"}
        why = (
            f"the kernel also reads it ({', '.join(sorted(uses))})"
            if uses
            else "the kernel reads it as metadata"
            if name in loaded
            else "it is a sync tensor"
            if k.gsync is not None and name in k.gsync.sync
            else None
        )
        if why:
            raise interp.Unsupported(
                op, loc, f"a st.global under a data predicate to {name}, taken as "
                f"executed by every thread of its mask, is refused: {why}")  # fmt: skip


def role_warps(role, nwarps: int) -> tuple:
    """The warps of a cfg.Role (every warp of the block for a kernel without .reqntid);
    refused unless contiguous (every pass: nbar.py's too)."""
    warps = role.warps or tuple(range(nwarps))
    if list(warps) != list(range(warps[0], warps[0] + len(warps))):
        raise interp.Unsupported("role", role.name, f"warps {warps} are not contiguous")
    return warps


def split_role(make, tree, w0: int, nw: int, gate=None, finish=None,
               keep_going: bool = False) -> list:  # fmt: skip
    """The translators of one role (every pass: nbar.py's too): translator `make(w0, nw)`
    runs the role's region tree from the top, again for each run of warps an
    interp.SplitWarps splits it into, in warp order, from the warp-specialize capture
    state the abandoned translation started from (Kernel.restore_captures). `gate`: a
    worker of a dispatch that may run no round, its region's first block (cfg.Role.gate,
    run_gated). `finish(out, tr)` after each translation, `out` the translators kept so
    far: False leaves tr out.
    `keep_going`: after a data value reaches a root in one run of warps, the later runs
    are translated too (their stores may put handoff channels, _channels), then the first
    such refusal is raised, also in place of any later refusal."""
    out, todo, first, replay = [], [(w0, nw)], None, {}
    while todo:
        a, n = todo.pop(0)
        tr = make(a, n)
        tr.xs_replay = replay.get((a, n))
        try:
            if gate is None:
                tr.run(tree.body)
            else:
                tr.run_gated(tree.body, gate)
            tr.flush()
            tr.check_aligned_paths()
        except interp.SplitWarps as s:
            tr.k.restore_captures(tr.caps0)  # (the parts start where tr started)
            info = tr.replay_info()  # (what the parts' exchanges read before the split)
            replay.update((g, info) for g in s.groups)
            todo = s.groups + todo
            continue
        except interp.DataRoot as e:
            if not keep_going:
                raise
            first = first or e
            continue
        except (interp.Unsupported, gsev.Restart, interp.CounterBreak):
            if first is not None:
                raise first from None
            raise
        except Exception as e:  # a bug of the core (an ExprError, ...): refused there
            tr.fail(tr.cur, f"{type(e).__name__}: {e}", "error")
        if finish is None or finish(out, tr):
            out.append(tr)
    if first is not None:
        raise first
    return out


def _role(k, tree, name, w0, nw, pol, gate=None) -> list:
    """The translators of one role: itself, or (policy "warps") its parts after
    partition refinement (frontend/cute/to_kir.py Variant.roles). `gate`: a worker of a
    dispatch that may run no round, its region's first block (cfg.Role.gate)."""

    def finish(out, tr) -> bool:
        _novalue(k, tr)
        if k.work_mode == "each" and k.work_fields:  # fields are -1 until an anchor
            tr.stmts[:0] = [{"op": "let", "var": f"work_{f}", "expr": {"e": "const", "w": 64, "v": -1}}
                            for f in k.work_fields]  # fmt: skip
        tr.stmts[:0] = cluster.prologue(tr)  # the role's cluster barrier parity
        # Peek variables: no peek yet (a peek source with an offset of all ones and
        # phase 2), so a wait a peek may skip reached with no peek or constant before it
        # breaks its assume
        tr.stmts[:0] = [{"op": "let", "var": v, "expr": {"e": "const", "w": 32,
                         "v": 2 if "_ph_" in v else 1 if "_src_" in v else -1}}
                        for v in sorted(tr.peek_vars)]  # fmt: skip
        if out and _idle(out[-1]) and _idle(tr) and out[-1].w0 + out[-1].nw == tr.w0:
            # warps that only park, split by LLVM's branches: one role
            out[-1].nw += tr.nw
            return False
        return True

    def make(a: int, n: int) -> interp.Translator:
        tr = interp.Translator(k, tree, a, n, name, (w0, nw))
        if pol["roles"] == "warps":  # a CuTe role's run of warps puts or gets channels
            tr.hname = f"warps{a}_{a + n - 1}"
        return tr

    # the first translation of a CuTe role (no channels yet) goes on past a data root
    keep = k.handoffs is None and pol["roles"] == "warps"
    return split_role(make, tree, w0, nw, gate, finish, keep_going=keep)


def _novalue(k, tr) -> None:
    """A work field without a value (anchors.py "novalue") is -1 in the role's work items,
    which only P0-1's segment check of an access reads: refused if the role accesses a
    tensor whose segments the field names (any event of it, conservatively)."""
    used = {s.get("tensor", s.get("desc")) for s in _statements(tr.stmts)
            if s["op"] == "event"}  # fmt: skip
    for name, i in tr.novalue.items():
        hit = sorted(used & set(k.work_per[name]))
        if hit:
            tr.fail(i, f"work field '{name}' names segments but no instruction holds its "
                    f"value (anchors.py), and the role accesses {', '.join(hit)}", "error")  # fmt: skip


def _idle(tr) -> bool:
    """The part emits nothing: constant lets only (warps that only park, e.g. the
    setmaxnreg of `if warp in (14, 15)`, which LLVM may test in two branches)."""
    return all(s["op"] == "let" and s["expr"]["e"] == "const" for s in tr.stmts)


def _launch_dims(fn, records) -> tuple:
    """(block, cluster): the launches' (all equal), checked against .reqntid; the block
    must be (32k, 1, 1) (%tid.y/z fold to 0)."""
    blocks = {tuple(r["block"]) for r in records} or {None}
    clusters = {tuple(r.get("cluster") or (1, 1, 1)) for r in records} or {(1, 1, 1)}
    req = fn.directives.get("reqntid")
    if len(blocks) != 1 or len(clusters) != 1:
        raise interp.Unsupported(
            "launch",
            fn.name,
            f"launches differ in block {blocks} or cluster {clusters}",
            "error",
        )
    block = blocks.pop() or (tuple(req) + (1, 1))[:3]
    if req and tuple(req) + (1,) * (3 - len(req)) != tuple(block):
        raise interp.Unsupported(
            "launch", fn.name, f"block {block} but .reqntid {req}", "error"
        )
    if block[0] % 32 or block[1] != 1 or block[2] != 1:
        raise interp.Unsupported(
            "launch", fn.name, f"block {block} (only (32k, 1, 1) is supported)"
        )
    return tuple(block), clusters.pop()


# ---------------------------------------------------------------------- locations


def _locs(fn, pol) -> tuple:
    """({id(instr): KIR loc}, {id(instr): (source path, line)}) per policy loc_mode. A frame
    in a generated source (policy `generated`: {path: KIR name}, the TLX dump's
    generated_sources as the PTX names them through parse's file_map) is a source frame
    like one below src_root, its KIR loc `<name>:line`."""
    root = str(pol.get("src_root") or "").rstrip("/") + "/"
    prefix, mode = pol.get("loc_prefix", ""), pol.get("loc_mode", "file_line")
    generated = pol.get("generated") or {}
    locs, srcs = {}, {}
    cur, src = "unknown", None
    lines: dict = {}
    for i in fn.instructions():
        loc = i.loc
        if pol.get("asm_locs") and i.asm is not None:
            loc = fn.asm_locs[i.asm] or loc
        frame = _frame(loc, root, mode, lines, generated)
        if frame is not None:
            src = frame
            name = generated.get(frame[0])
            cur = (
                f"{name}:{frame[1]}"
                if name is not None
                else f"{prefix}{frame[0][len(root) :]}:{frame[1]}"
            )
        locs[id(i)], srcs[id(i)] = cur, src
    return locs, srcs


def _frame(loc, root, mode, lines, generated=()):
    """(path, line) of the frame a KIR loc names, or None (inherit the previous one)."""
    if loc is None:
        return None
    if mode == "line_only":
        if not loc.file.startswith(root) or not _plausible(loc, lines):
            return None
        return loc.file, loc.line
    for f in loc.chain():
        if f.file.startswith(root) or f.file in generated:
            return f.file, f.line
    return None


def _plausible(loc, lines) -> bool:
    """line_only: the kernel file's line has code at the column (not blank, a comment, or
    past the end of the line). The DSL writes Python's 0-based ast columns."""
    if loc.file not in lines:
        try:
            lines[loc.file] = Path(loc.file).read_text().splitlines()
        except OSError:
            lines[loc.file] = []
    text = lines[loc.file]
    if not 1 <= loc.line <= len(text):
        return False
    s = text[loc.line - 1]
    code = s.split("#", 1)[0]
    if not code.strip():
        return False
    return loc.col < len(code) and not code[loc.col].isspace()


def _sites(fn, sites) -> dict:
    """{id(instr): [site dict]} of the work anchors (anchors.Site or dicts)."""
    instrs = fn.instructions()
    out: dict = {}
    for s in sites:
        s = s if isinstance(s, dict) else asdict(s)
        fname, index, line = s["instr"] if not isinstance(s["instr"], dict) else (
            s["instr"]["function"], s["instr"]["index"], s["instr"]["line"])  # fmt: skip
        if fname != fn.name:
            continue
        i = instrs[index]
        if i.line != line:
            raise interp.Unsupported(
                "work",
                f"line {line}",
                f"anchor site {index} is at line {i.line}",
                "error",
            )
        detail = s.get("detail") or {}
        out.setdefault(id(i), []).append(
            {"field": s["field"], "kind": s["kind"], **detail}
        )
    return out


# ------------------------------------------------------------------ addr marking
#
# frontend/cute/to_kir.py mark_addr, ported unchanged but for one exception, run per
# role: the nodes of a mul.hi expansion and of a sign extension (or signed bit
# field) expansion are not marked, their operands are followed. In Exprs and TExprs alike.

_ADDR_OPS = ("add", "sub", "mul", "shl")  # wraps are P0-1 violations on address paths
_MEM_EVENTS = ("gload", "gstore", "gatomic")
_SYNC_EVENTS = ("gsig", "gwait", "gclaim")


def _kind(node):
    return node.get("e") or node.get("t")


def _cval(node):
    """The value of a constant Expr or TExpr node, else None."""
    return node["v"] if _kind(node) in ("const", "full") else None


def _mark(node) -> None:
    kind = _kind(node)
    if (
        kind == "trunc" or kind == "bin" and node["o"] in _ADDR_OPS
    ) and "addr" not in node:
        node["addr"] = (
            True  # (a mark the frontend set stays: a TMA footprint's, tma.py)
        )


def _var_refs(x, out: set) -> None:
    """Add the variables x reads (its Expr `var` nodes, at any depth) to out."""
    if isinstance(x, dict):
        if x.get("e") == "var":
            out.add(x["name"])
        for v in x.values():
            _var_refs(v, out)
    elif isinstance(x, list):
        for v in x:
            _var_refs(v, out)


def _drop_dead_lets(body: list) -> None:
    """Remove the `let`s of a role body whose variable nothing reads: no event, condition,
    loop bound, assert or assume, nor a `let` of a variable one of those reads (by name,
    regardless of where: a variable read anywhere keeps every binding of it). The
    interpreter emits a value only where a root needs it, but a loop carries every register
    live at its header or exit in a slot, bound at every back and exit edge, also one that
    only reaches data (an integer global load a pipelined loop issues an iteration early,
    unpacked into floats). Such a `let` reads no tensor through a `load` that matters (the
    access is a `gload` event of its own, which P0-1 checks), so its tensor is no metadata
    tensor (translate's `loaded`)."""
    lets: dict = {}  # variable -> the variables its bindings read
    used: set = set()
    for s in _statements(body):
        if s["op"] == "let":
            _var_refs(s["expr"], lets.setdefault(s["var"], set()))
        else:
            _var_refs(
                {k: v for k, v in s.items() if k not in ("then", "else", "body")}, used
            )
    todo = list(used)
    while todo:
        for v in lets.get(todo.pop(), ()):
            if v not in used:
                used.add(v)
                todo.append(v)

    def prune(stmts: list) -> None:
        stmts[:] = [s for s in stmts if s["op"] != "let" or s["var"] in used]
        for s in stmts:
            for k in ("then", "else", "body"):
                if isinstance(s.get(k), list):
                    prune(s[k])

    prune(body)


def _statements(stmts):
    for s in stmts:
        yield s
        for k in ("then", "else", "body"):
            yield from _statements(s.get(k, []))


def _children(node) -> list:
    """Sub-nodes of a KIR Expr or TExpr (operands and load indices)."""
    return [
        node[k] for k in ("a", "b", "c") if isinstance(node.get(k), dict)
    ] + node.get("index", [])


def _nodes(node):
    yield node
    for c in _children(node):
        yield from _nodes(c)


def _mulhi_operands(e):
    """The operands of a mul.hi expansion trunc(lshr(mul(ext a, ext b), w), w)
    (expr.mul_hi; a constant operand is folded, as in a magic-number division), or
    None."""
    if _kind(e) != "trunc":
        return None
    s = e["a"]
    if _kind(s) != "bin" or s["o"] != "lshr" or _cval(s["b"]) != e["w"]:
        return None
    m = s["a"]
    if _kind(m) != "bin" or m["o"] != "mul" or m["w"] != 2 * e["w"]:
        return None
    if any(_kind(x) not in ("ext", "const", "full") for x in (m["a"], m["b"])):
        return None
    return [x["a"] for x in (m["a"], m["b"]) if _kind(x) == "ext"]


def _sext_operand(e):
    """[x] for ashr(shl(x, k), k2) with constants k <= k2: a sign extension from a
    narrow width or a signed bit field (expr._sx, expr.bfe), whose shl drops the bits
    above the field by design (cvt.s32.s8 truncates), so its wrap is no address
    overflow; else None."""
    if _kind(e) != "bin" or e["o"] != "ashr" or _kind(e["a"]) != "bin":
        return None
    s = e["a"]
    k, k2 = _cval(s["b"]), _cval(e["b"])
    if s["o"] != "shl" or k is None or k2 is None or not 0 <= k <= k2:
        return None
    return [s["a"]]


def mark_addr(kir: dict) -> None:
    """Set "addr" on every add/sub/mul/shl and trunc whose value reaches a global-memory
    offset, a TMA coordinate or a metadata load index, through any chain of `let`s (Lean
    reports their wraps and lossy truncations as P0-1 violations). A lazy `let` (KIR change
    42) that such a value reads is copied into one named `<var>_a`, which those reads name
    and which alone is marked: its other reads record no wrap, as the expression inlined
    there (where it is evaluated only) would not (_address_copies). Each role on its own:
    roles number their variables apart, so one name in two roles is two variables, and a
    read names its own role's `let`s only (_mark_role)."""
    owner: dict = {}  # id(lazy let, or a read renamed to its copy) -> its role's index
    for k, r in enumerate(kir["roles"]):
        _mark_role(r, k, owner)


def _mark_role(r: dict, k: int, owner: dict) -> None:
    """mark_addr for role r (index k). A lazy `let` whose name the role binds twice, or a
    lazy `let` or renamed read that another role's body shares (owner), would make a copy
    name the wrong expression: refused (the translation makes neither)."""
    stmts = list(_statements(r["body"]))

    def shared(what: str, name: str) -> NoReturn:
        raise interp.Unsupported("let", r["name"], f"the lazy let {name} {what} (mark_addr: "
                                 "its address copy would be ambiguous)", "error")  # fmt: skip

    lets: dict = {}
    lazy: dict = {}  # the lazy lets but the address copies: var -> statement
    copies: dict = {}  # var -> its address copy
    renamed: dict = {}  # var -> the reads that name its copy
    seeds: list = []
    for s in stmts:
        if s["op"] == "let" and s.get("lazy") and not s["var"].endswith("_a"):
            if s["var"] in lazy or s["var"] in lets:
                shared("is bound twice in its role", s["var"])
            if owner.setdefault(id(s), k) != k:
                shared("is in the body of two roles", s["var"])
            lazy[s["var"]] = s
        elif s["op"] == "let":
            if s["var"] in lazy:
                shared("is bound twice in its role", s["var"])
            lets.setdefault(s["var"], []).append(s["expr"])
        if s["op"] == "event" and s["ev"] in _MEM_EVENTS:
            seeds.append(s["offsets"])  # the TExpr arithmetic and the Exprs it splats
        if s["op"] == "event" and s["ev"] in ("tma_load", "tma_store", "tma_reduce"):
            seeds += s["coords"]
        if s["op"] == "event" and s["ev"] in _SYNC_EVENTS:  # a sync word's index
            seeds.append(s["index"])
        roots = [v for key, v in s.items() if isinstance(v, dict) and "e" in v] + s.get(
            "coords", []
        )
        seeds += [
            i
            for root in roots
            for n in _nodes(root)
            if n.get("e") == "load"
            for i in n["index"]
        ]
    done: set = set()
    while seeds:
        e = seeds.pop()
        if id(e) in done:
            continue
        done.add(id(e))
        follow = _mulhi_operands(e)
        if follow is None:
            follow = _sext_operand(e)
        if follow is not None:
            seeds += follow
            continue
        _mark(e)
        if e.get("e") == "var" and e["name"] in lazy:  # read by an address: the copy
            if owner.setdefault(id(e), k) != k:
                shared("has a read in the body of two roles", e["name"])
            c = copies.get(e["name"])
            if c is None:
                c = copies[e["name"]] = dict(lazy[e["name"]], var=e["name"] + "_a",
                                             expr=copy.deepcopy(lazy[e["name"]]["expr"]))  # fmt: skip
                # a read in the expression renamed before the copy (a node it shares with
                # an address path): the copy's is renamed too, and renamed back with it
                for n in _nodes(c["expr"]):
                    if (n.get("e") == "var" and n["name"].endswith("_a")
                            and n["name"][:-2] in renamed):  # fmt: skip
                        renamed[n["name"][:-2]].append(n)
                seeds.append(c["expr"])
            renamed.setdefault(e["name"], []).append(e)
            e["name"] = c["var"]
        elif e.get("e") == "var":
            seeds += lets.get(e["name"], [])
        seeds += _children(e)
    refs = Counter(n["name"] for n in _expr_nodes(stmts) if n.get("e") == "var")
    work = [v for v in copies if not refs[v]]
    while work:  # only addresses read it: the let itself is marked, no copy
        v = work.pop()
        old = lazy[v]["expr"]
        lazy[v]["expr"] = copies.pop(v)["expr"]
        for e in renamed[v]:
            e["name"] = v
        for n in _nodes(old):
            if n.get("e") == "var" and n["name"] in copies:
                refs[n["name"]] -= 1
                if not refs[n["name"]]:
                    work.append(n["name"])
    if copies:
        _address_copies(r["body"], copies)


def _address_copies(stmts: list, copies: dict) -> None:
    """Each lazy `let` of `copies` followed by its address copy (mark_addr), in place."""
    i = 0
    while i < len(stmts):
        s = stmts[i]
        for k in ("then", "else", "body"):
            if isinstance(s.get(k), list):
                _address_copies(s[k], copies)
        if s["op"] == "let" and s.get("lazy") and s["var"] in copies:
            stmts.insert(i + 1, copies[s["var"]])
            i += 1
        i += 1


def _expr_nodes(stmts):
    for s in _statements(stmts):
        for v in s.values():
            if isinstance(v, dict) and ("e" in v or "t" in v):
                yield from _nodes(v)
            elif isinstance(v, dict):  # work fields
                for x in v.values():
                    if isinstance(x, dict) and "e" in x:
                        yield from _nodes(x)
        for x in s.get("coords", []):
            yield from _nodes(x)


# ------------------------------------------------------------- launch records


def param_table(
    records: list, family: str, fn=None, leaves: list | None = None
) -> list:
    """Memory's parameter view of a variant's LaunchRecords (mem.py): per PTX parameter
    its kind, KIR name (a scalar param, or the tensor a pointer names) and struct
    fields. TTGIR names are the records' (jit argument names); CuTe top-level scalars are
    param<i>, fields keep the records' param<i>_<off>, and a pointer field names the
    tensor it resolves to exactly in every record where it is not null (a zero-length
    tensor's; _pointer_name). Pointers that alias one host tensor passed under several jit names
    (`leaves`, the jit argument order; same storage in every record) are named in that
    order, the k-th such field the k-th name, as pass-through arguments are; any other
    ambiguity leaves the field unnamed (a load of it is Data). A tensormap parameter has
    a "base": TTGIR its own name (what a store through it writes), CuTe the tensor its
    address resolves to, and the "aliases" of a base passed under several jit names
    (tma.desc_base); Triton's scratch pointer is "scratch"."""
    out, taken, taken_desc = [], {}, {}
    for k, p in enumerate(records[0]["params"]):
        ptx = fn.params[k].name if fn is not None else p.get("ptx", p["name"])
        kind = {"aggregate": "aggregate", "bytes": "aggregate"}.get(
            p["kind"], p["kind"]
        )
        name = p["name"] if family == "ttgir" else f"param{p['i']}"
        fields = {}
        for f in p.get("fields") or ():
            fname = f["name"]
            if f["kind"] == "ptr":
                fname = _pointer_name(records, k, f["off"], leaves or [], taken)
            fields[f["off"]] = {"size": f["size"], "kind": f["kind"], "name": fname}
        entry = {
            "ptx": ptx,
            "kind": kind,
            "name": name,
            "size": p["size"],
            "fields": fields,
        }
        if kind == "tensormap":
            entry["base"], entry["aliases"] = (name, []) if family == "ttgir" else (
                tma.desc_base(records, k, leaves or [], taken_desc))  # fmt: skip
        if p.get("scratch"):
            entry["scratch"] = True
        out.append(entry)
    return out


def _pointer_name(records, k, off, leaves, taken):
    """The tensor a struct's pointer field names (param_table): the same exact address
    candidates in every record whose pointer is not null (a zero-length tensor's null
    pointer resolves nowhere). A record where it points inside a tensor, or nowhere
    named, leaves the field unnamed: named after the other records' tensor, its accesses
    there would be checked at the wrong offsets."""
    sets = set()
    for r in records:
        rf = next(x for x in r["params"][k]["fields"] if x["off"] == off)
        if rf.get("value") == 0:
            continue
        exact = [c for c in rf.get("tensor") or () if c["match"] == "exact"]
        if not exact or len({tuple(c["storage"]) for c in exact}) != 1:
            return None  # no tensor starts there, or distinct storages: not an alias
        sets.add(frozenset(c["tensor"] for c in exact))
    if len(sets) != 1:
        return None
    (names,) = sets
    if len(names) == 1:
        return next(iter(names))
    order = [n for n in leaves if n in names]
    i = taken.get(names, 0)
    taken[names] = i + 1
    return order[i] if len(order) == len(names) and i < len(order) else None


# ------------------------------------------------------------------- write set
#
# The op table's global-memory writes (ops.py) with an address operand: generic and
# global stores, atomics, bulk copies and reductions to global memory. A TMA store or
# reduce writes its descriptor's base (tma.py): a descriptor parameter's param_table
# "base"; an in-kernel descriptor (its address derives from the scratch pointer) any
# tensor a tensormap.replace.global_address may name. tensormap.cp_fenceproxy writes the
# scratch, which is no host tensor.
_WRITES = ("st.global", "atom.global.", "red.global.", "cp.async.bulk.global.shared",
           "cp.reduce.async.bulk.global.shared")  # fmt: skip
_UNKNOWN = "?"  # a base no named pointer accounts for
_SHARED = "%shared"
_DESC = "%desc:"  # the address of a descriptor parameter (+ its PTX name)


def _tma_write(mn: str) -> bool:
    return mn.startswith(("cp.async.bulk.tensor", "cp.reduce.async.bulk.tensor")) and (
        ".global.shared" in mn
    )


def writes(
    ptx_text: str,
    entry: str,
    params: list,
    ignore=None,
    narrow=False,
    module=None,
    plain=frozenset(),
) -> list | None:
    """The tensors a kernel may write, for the stale-data checks of a variant the
    translation refused (the write set from the PTX, else every pointer argument): the
    named pointers (param_table's `params`) the address of each global write derives
    from (_Bases; through a descriptor: its base). None when some write's address has an
    unknown or no base, or an instruction has no op-table row or is refused by it (a call
    of a device function may store anywhere; of the refused rows only try_wait/test_wait,
    which read shared memory, are known to write nothing): then any argument may be
    written. `ignore(i)`: instructions the caller knows write no tensor; `narrow`: a value
    loaded with a type of 32 bits or less is no pointer (P0-6's write set, nbar.py);
    `plain`: tensors a value loaded from holds no pointer (plain_tensors). `module`:
    ptx_text already parsed (it is only read)."""
    module = module or parse.parse(ptx_text)
    fn = module.function(entry)
    shared = {v.name for v in module.vars + fn.vars if v.space == "shared"}
    return function_writes(fn, shared, params, ignore, narrow, plain)


def plain_tensors(snapshots: list, stale: list | tuple = ()) -> frozenset:
    """The tensors whose contents hold no pointer in every launch (writes' `plain`): per
    launch, its argument snapshot (frontend/ttgir/capture.py: `storage` byte range,
    `values` the recorded contents of an integer tensor) records the tensor's contents,
    they are the kernel's (not `stale`: per launch, the tensors an earlier launch may
    write, which the CPU run skipped), and none of them is an address: inside the storage
    of a tensor of one of the launches, or at least 2^32 (the CPU run's addresses; a
    pointer to a storage no launch passes). So a 64-bit value a kernel loads from one is an
    offset, an index or a flag, never a pointer (int64 `cu_seqlens`)."""
    spans = sorted({tuple(a["storage"]) for snap in snapshots for a in snap.values()
                    if a.get("kind") == "tensor"})  # fmt: skip
    starts = [lo for lo, _hi in spans]
    # the furthest end of the spans that start at or below each start: storages may overlap
    # (one inside another), so the span starting nearest below a value need not hold it
    reach = list(itertools.accumulate((hi for _lo, hi in spans), max))

    def address(v: int) -> bool:
        k = bisect.bisect_right(starts, v) - 1
        return v >= 1 << 32 or (k >= 0 and v < reach[k])

    out = None
    for k, snap in enumerate(snapshots):
        old = set(stale[k]) if k < len(stale) else set()
        got = {n for n, a in snap.items()
               if a.get("kind") == "tensor" and n not in old and "values" in a
               and not any(address(v) for v in _ints(a["values"]))}  # fmt: skip
        out = got if out is None else out & got
    return frozenset(out or ())


def _ints(v):
    if isinstance(v, list):
        for x in v:
            yield from _ints(x)
    elif isinstance(v, int):
        yield v


def shared_only(i) -> bool:
    """A store-like instruction of shared memory only (its opcode names a shared state
    space and no global one, e.g. st.async.shared::cluster): it writes no tensor, whether
    or not the op table has a row for it (`ignore` of writes / function_writes)."""
    parts = i.opcode.split(".")
    return (i.base in ("st", "cp", "red", "atom")
            and any(p.startswith("shared") for p in parts)
            and not any(p.startswith("global") for p in parts))  # fmt: skip


def function_writes(
    fn, shared: set, params: list, ignore=None, narrow=False, plain=frozenset()
) -> list | None:
    """writes() of the parsed function `fn`, `shared` the names of its shared-memory
    symbols. A `plain` tensor the kernel may write is not plain (its contents in the
    launch are not the recorded ones): the set shrinks to a fixed point."""
    try:
        for i in fn.instructions():
            if ignore is not None and ignore(i):  # the caller knows it writes no tensor
                continue
            if ops.classify(i)[0] == "refuse" and not ops.mnemonic(i.opcode).startswith(
                ("mbarrier.try_wait", "mbarrier.test_wait")
            ):
                return None
    except ops.UnknownInstruction:
        return None
    table = {p["ptx"]: p for p in params}
    plain = set(plain)
    while True:
        out = _writes(fn, table, shared, narrow, frozenset(plain), params)
        if out is None or not plain & set(out):
            return out
        plain -= set(out)


def _writes(fn, table: dict, shared: set, narrow: bool, plain: frozenset, params: list):
    """function_writes with `plain` fixed."""
    bases = _Bases(fn, table, shared, narrow, plain)
    scratch = {p["name"] for p in params if p.get("scratch")}
    replaced = set().union(*(bases.of(i.operands[1]) for i, mn in bases.instrs
                             if mn.startswith("tensormap.replace.global_address")))  # fmt: skip
    out: set = set()
    for i, mn in bases.instrs:
        if mn.startswith("tensormap.cp_fenceproxy") or _tma_write(mn):
            got = _through_descriptor(
                bases.of(i.operands[0]), mn, table, scratch, replaced
            )
            if got is None:
                return None
            out |= got
            continue
        if not (mn == "st" or mn.startswith(_WRITES)):
            continue
        got = bases.of(next(op for op in i.operands if op[0] == "mem"))
        if mn == "st" and got == {_SHARED}:
            continue  # a generic store into shared memory
        if not got - {_SHARED} or _UNKNOWN in got:
            return None
        out |= got - {_SHARED}
    return sorted(out - scratch)


def _through_descriptor(got: set, mn: str, table: dict, scratch: set, replaced: set):
    """What a cp_fenceproxy (to the scratch: nothing) or a TMA store or reduce (through a
    descriptor parameter: its base; through the scratch: any replaced global address)
    whose address has the bases `got` writes; None if unknown."""
    if not got:
        return None
    if mn.startswith("tensormap.cp_fenceproxy"):
        return set() if got <= scratch else None
    out = set()
    for b in got:
        base = table[b[len(_DESC) :]].get("base") if b.startswith(_DESC) else None
        if base is None and not (b in scratch and replaced):
            return None
        out |= {base} if base is not None else replaced
    return None if {_UNKNOWN, _SHARED} & out else out


class _Bases:
    """Per register, the pointers its value may derive from: the union of its operands'
    over every instruction writing it (flow-insensitive, so an over-approximation), to a
    fixed point. A pointer parameter or field is its tensor, a shared symbol _SHARED, a
    loaded 64-bit value or any other symbol _UNKNOWN; scalars and narrower loads none, nor
    a value loaded from `plain` tensors only (plain_tensors)."""

    def __init__(self, fn, table: dict, shared: set, narrow: bool = False,
                 plain: frozenset = frozenset()):  # fmt: skip
        self.fn, self.table, self.shared, self.narrow = fn, table, shared, narrow
        self.plain = plain
        self.regs: dict = {}
        self.instrs = [(i, ops.mnemonic(i.opcode)) for i in fn.instructions()]
        changed = True
        while changed:  # sets only grow
            changed = False
            for i, mn in self.instrs:
                for r, got in self.defined(i, mn):
                    if not got <= self.regs.get(r, set()):
                        self.regs[r] = self.regs.get(r, set()) | got
                        changed = True

    def of(self, op) -> set:
        kind = op[0]
        if kind == "reg":
            return self.regs.get(op[1], set())
        if kind == "sym":
            if self.table.get(op[1], {}).get("kind") == "tensormap":
                return {_DESC + op[1]}
            return {_SHARED} if op[1] in self.shared else {_UNKNOWN}
        if kind in ("mem", "not"):
            return self.of(op[1])
        if kind in ("vec", "list"):
            return set().union(*(self.of(x) for x in op[1]))
        return self.of(op[1]) | self.of(op[2]) if kind == "pair" else set()

    def defined(self, i, mn) -> list:
        """(register, bases) of each register instruction i writes."""
        ds = R.dests(i)
        if mn == "ld.param":
            sym, off = i.operands[1][1], i.operands[1][2]
            p = self.table.get(sym[1]) if sym[0] == "sym" else None
            size = int(re.findall(r"\d+", i.opcode.rsplit(".", 1)[-1])[0]) // 8
            return [(r, _param_bases(p, off + k * size)) for k, r in enumerate(ds)]
        if mn.startswith(("ld", "atom")):  # memory: a 64-bit value may be a pointer
            wide = {r for r in ds if self.fn.regs.get(r, "")[1:] == "64"}
            if (
                self.narrow
                and int((re.findall(r"\d+", i.opcode.rsplit(".", 1)[-1]) or ["64"])[0])
                <= 32
            ):
                wide = set()
            if wide and self.plain and mn.startswith("ld"):
                mem = next((op for op in i.operands if op[0] == "mem"), None)
                got = self.of(mem) if mem is not None else set()
                if got and got <= self.plain:  # (the bases grow to a fixed point)
                    wide = set()
            return [(r, {_UNKNOWN} if r in wide else set()) for r in ds]
        got = set().union(*(self.of(op) for op in i.operands[1:]))
        return [(r, got) for r in ds]


def _param_bases(p, off: int) -> set:
    """The bases of an ld.param result: a pointer's tensor, nothing for a scalar."""
    if p is None:
        return {_UNKNOWN}
    entry = p if p["kind"] in ("ptr", "scalar") and off == 0 else p["fields"].get(off)
    if entry is None or entry["kind"] not in ("ptr", "scalar"):
        return {_UNKNOWN}
    if entry["kind"] == "scalar":
        return set()
    return {entry["name"]} if entry["name"] else {_UNKNOWN}


TORCH_BYTES = {
    "float64": 8, "int64": 8, "float32": 4, "int32": 4, "bfloat16": 2, "float16": 2,
    "int16": 2, "uint8": 1, "int8": 1, "bool": 1, "float8_e4m3fn": 1, "float8_e5m2": 1,
    "float8_e8m0fnu": 1, "float4_e2m1fn_x2": 1,
}  # fmt: skip


def _cute_args(compile_rec: dict, args: list) -> dict:
    """{leaf name: launch argument} of a CuTe launch (tuples flattened, None dropped)."""
    flat = []

    def go(a):
        if a["kind"] == "tuple":
            for x in a["items"]:
                go(x)
        elif a["kind"] != "none":
            flat.append(a)

    for a in args:
        go(a)
    leaves = [
        x for p in compile_rec["params"] if not p["constexpr"] for x in p["leaves"]
    ]
    return dict(zip(leaves, flat))


# ---------------------------------------------------------------------------- CLI


def _variants(dump: dict, where: Path):
    """(label, ptx path, entry, [LaunchRecord], family, tensors {name: elem_bytes},
    first-launch snapshot {name: {shape, strides}}, jit leaf order) of every variant of a
    dump."""
    if "specs" in dump:  # TTGIR
        for key, spec in dump["specs"].items():
            las = [
                la
                for inp in dump["inputs"]
                for la in inp["launches"]
                if la.get("spec") == key
            ]
            recs = [la["launch"] for la in las if "launch" in la]
            snap = las[0]["args"] if las else {}
            tensors = {
                n: a["elem_bytes"] for n, a in snap.items() if a.get("kind") == "tensor"
            }
            shapes = {n: a for n, a in snap.items() if a.get("kind") == "tensor"}
            yield (key, where / spec["ptx"], recs[0]["entry"] if recs else None, recs, "ttgir",
                   tensors, shapes, [])  # fmt: skip
        return
    by_digest: dict = {}
    for c in dump["compiles"]:  # one variant per initial-MLIR digest, as cute/to_kir.py
        by_digest.setdefault(c["digest"], []).append(c)
    for digest, cs in by_digest.items():
        c = cs[0]
        idx = {x["index"] for x in cs}
        las = [
            la
            for inp in dump["inputs"]
            for la in inp["launches"]
            if la["compile"] in idx
        ]
        recs = [r for la in las for r in la.get("launch_records", [])]
        args = _cute_args(c, las[0]["args"]) if las else {}
        tensors = {
            n: TORCH_BYTES[a["dtype"]] for n, a in args.items() if a["kind"] == "tensor"
        }
        shapes = {n: {"shape": a["shape"], "strides": a["stride"]}
                  for n, a in args.items() if a["kind"] == "tensor"}  # fmt: skip
        label = f"{c['callable'].rsplit('.', 1)[-1]}__{digest}"
        leaves = [x for p in c["params"] if not p["constexpr"] for x in p["leaves"]]
        yield (label, c.get("ptx", {}).get("file"), recs[0]["entry"] if recs else None, recs,
               "cute", tensors, shapes, leaves)  # fmt: skip


def _cubin(dump: dict, label: str) -> str | None:
    """The cubin path of a CuTe variant (label: <class>__<digest>)."""
    digest = label.rsplit("__", 1)[-1]
    c = next(c for c in dump["compiles"] if c["digest"] == digest)
    return c.get("ptx", {}).get("cubin")


def _anchor_sites(work: dict, family: str, fn, root: str, case: dict) -> list:
    """Sites of the case's work anchors (frontend/ptx/anchors.py)."""
    if not work:
        return []
    from . import anchors

    mode = "line_only" if family == "cute" else "file_line"
    got = anchors.resolve(work, family, fn, [root], mode)
    return list(got[0] if isinstance(got, tuple) else got)


def _per_fields(case: dict) -> dict:
    """{work field: [tensors]} of the segment `per` fields of the case's tensor
    annotations."""
    tensors = dict(case.get("tensors", {}))
    for k in case.get("kernels", {}).values():
        tensors.update(k.get("tensors", {}))
    return per_fields(tensors)


def per_fields(annotations: dict) -> dict:
    """{work field: sorted tensors whose segments name it} of tensor annotations."""
    out = {}
    for name, t in sorted(annotations.items()):
        if t.get("segments"):
            out.setdefault(t["segments"]["per"], []).append(name)
    return out


def _minimal_kir(
    facts: Facts, label: str, record: dict, shapes: dict, params: list
) -> dict:
    """A KIR around the Facts with the first launch's constant tensor shapes, its scalar
    values (the bits the kernel reads: launch.record_value) and zero metadata contents:
    enough for frontend/kir.py."""
    tensors, metadata = [], {}
    for name, t in facts.tensors.items():
        s = shapes.get(name, {"shape": [1], "strides": [1]})
        if t["metadata"]:
            n = max(1, 1 + sum((d - 1) * st for d, st in zip(s["shape"], s["strides"])))
            dims, metadata[name] = ([n], [1]), [0] * n
        else:
            dims = (s["shape"], s["strides"])
        tensors.append({"name": name, "kind": "global", "elem_bytes": t["elem_bytes"],
                        "shape": [{"e": "const", "w": 64, "v": v} for v in dims[0]],
                        "strides": [{"e": "const", "w": 64, "v": v} for v in dims[1]],
                        "segments": None, "role": "output" if name in facts.written else "input",
                        "metadata": t["metadata"]})  # fmt: skip
    for name, d in facts.descs.items():  # a bulk descriptor spans its base's storage
        s = shapes.get(d["base"], {"shape": [1], "strides": [1]})
        span = [
            {
                "e": "const",
                "w": 64,
                "v": 1 + sum((n - 1) * st for n, st in zip(s["shape"], s["strides"])),
            }
        ]
        tensors.append({"name": name, "kind": "desc", "elem_bytes": d["elem_bytes"], "box": d["box"],
                        "shape": d["shape"] or span, "strides": d["strides"] or [{"e": "const", "w": 64, "v": 1}],
                        "segments": None, "role": "output" if name in facts.written else "input",
                        "metadata": False})  # fmt: skip
    values = dict(facts.values[0]) if facts.values else {}
    for p, rp in zip(params, record["params"]):
        entries = [(p["name"], rp)] if p["kind"] == "scalar" else []
        entries += [(f["name"], next((x for x in rp.get("fields", []) if x["off"] == off), None))
                    for off, f in p["fields"].items() if f["kind"] == "scalar"]  # fmt: skip
        for name, rec in entries:
            if name in facts.params and rec is not None:
                values[name] = launch.record_value(rec, facts.params[name])
    return {
        "kir_version": 1, "kernel": "k", "source": "ptx", "ir": "ptx", "target": facts.target,
        "grid": [{"e": "const", "w": 32, "v": g} for g in record["grid"]],
        "params": [{"name": n, "type": f"i{w}"} for n, w in facts.params.items()],
        **({"cluster": list(facts.cluster)} if facts.cluster != (1, 1, 1) else {}),
        "tensors": tensors, "barriers": facts.barriers,
        "roles": [{k: r[k] for k in ("name", "warps", "threads_per_issue", "body")} for r in facts.roles],
        "case": {"name": label, "inputs": [{
            "name": "first", "params": {n: values.get(n, 0) for n in facts.params},
            "metadata": metadata, "intended_writes": dict.fromkeys(facts.written, "unchecked")}]},
    }  # fmt: skip


def _validate(obj) -> list:
    spec = importlib.util.spec_from_file_location(
        "lkv_kir_validator", Path(__file__).resolve().parents[1] / "kir.py"
    )
    if spec is None or spec.loader is None:
        raise ImportError("cannot load the KIR validator frontend/kir.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.validate(obj)


def _summary(facts: Facts) -> str:
    out = [
        f"  kernel {facts.kernel[:80]} target {facts.target} block {facts.block} cluster {facts.cluster}"
    ]
    for r in facts.roles:
        evs = {}
        for s in _statements(r["body"]):
            if s["op"] == "event":
                evs[s["ev"]] = evs.get(s["ev"], 0) + 1
        size = len(json.dumps(r["body"]))
        out.append(f"  role {r['name']} warps {r['warps']} tpi {r['threads_per_issue']} "
                   f"{size} bytes events {dict(sorted(evs.items()))}")  # fmt: skip
    out.append(f"  barriers {[(b['name'], b['num']['v']) for b in facts.barriers]}")
    out.append(f"  tensors {facts.tensors}")
    out.append(f"  params {facts.params} work_events {facts.work_events}")
    for f in facts.refusals:
        out.append(f"  REFUSED ({f['kind']}): {f['msg']}")
    return "\n".join(out)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dump", type=Path, required=True)
    ap.add_argument("--case", type=Path)
    ap.add_argument("--only", help="variants whose label contains this text")
    ap.add_argument("--body", action="store_true", help="print the role bodies (JSON)")
    ap.add_argument(
        "--kir", action="store_true", help="validate a minimal assembled KIR"
    )
    a = ap.parse_args()
    dump = json.loads(a.dump.read_text())
    case: dict = json.loads(a.case.read_text()) if a.case else {}
    root = dump.get("src_root") or dump.get("source", {}).get("src", "")
    bad = 0
    for label, ptx, entry, recs, family, tensors, shapes, leaves in _variants(
        dump, a.dump.parent
    ):
        if a.only and a.only not in label:
            continue
        print(f"{label} ({family})")
        if not recs or not ptx or entry is None:
            print("  no LaunchRecord or PTX")
            continue
        text = Path(ptx).read_text()
        fn = parse.parse(text).function(entry)
        params = param_table(recs, family, fn, leaves)
        work = case.get("work", {}) if family == "ttgir" else (
            case.get("kernels", {}).get(label.split("__")[0], {}).get("work", {}))  # fmt: skip
        sites = _anchor_sites(work, family, fn, root, case)
        cubin = family == "cute" and _cubin(dump, label)
        pol = policy(family, src_root=root, params=params,
                     ptxas=tma.tkinfo_version(Path(cubin).read_bytes()) if cubin else None,
                     tensors={n: {"elem_bytes": b, **shapes.get(n, {})} for n, b in tensors.items()},
                     max_iters=(1 << 16) if family == "ttgir" else int(case.get("max_iters", 4096)),
                     work={"fields": list(work), "mode": "gate" if family == "ttgir" else "each",
                           "per": _per_fields(case), "sites": sites})  # fmt: skip
        facts = translate(text, entry, recs, pol)
        print(_summary(facts))
        if a.body:
            print(json.dumps(facts.roles, indent=1))
        if a.kir and not facts.refusals:
            try:
                errors = _validate(_minimal_kir(facts, label, recs[0], shapes, params))
            except launch.LaunchError as e:  # a scalar's bits are unknown
                errors = [str(e)]
            print(f"  kir.py: {'OK' if not errors else errors[:5]}")
            bad += bool(errors)
        bad += bool(facts.refusals)
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
