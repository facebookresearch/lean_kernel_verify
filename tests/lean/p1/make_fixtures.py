# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Writes the P1-1 Lean fixtures of tests/lean/p1 (P1 KIR, references/kir.md change 10).
Each fixture is a small hand-made kernel; its inputs select the variant
(param MODE) and the number of m-blocks (param M). Expected verdicts:
tests/lean/p1/expected.txt; run by tests/lean/run_all.sh, which writes them into
$LKV_TEST_OUT/gen/p1.

    python3 -I tests/lean/p1/make_fixtures.py OUT_DIR    # writes OUT_DIR/<fixture>.kir.json

The fixtures model the TMEM protocol of a block-scaled attention backward: an MMA role
(one warp) writes the S accumulator (cols [0, 128)) with a block-scaled MMA, commits
S_full, and in m-block m >= 1 waits for compute's dS of m-block m-1, copies dQ scale
factors into cols [80, 84) of the S region (tcgen05.cp) and runs the dQ MMA; a compute
role (warps 2..3, lane quarters 2 and 3) waits S_full, loads cols [64, 96) of S, stores P
to cols [0, 8), and arrives dS_full and S_empty.

A role of several warps arrives once per warp (`per_warp`, the elect-one-per-warp
pattern; count = its warps), as the CuTe P1 pass emits it: it splits a role whose warps do
not all issue an mbarrier event (interp.Translator._p1_split_by_issuers; fixture
`partial_issue` has the split form), and frontend/kir.py rejects an arrive with fewer
arrivals than warps.
"""

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.dont_write_bytecode = True  # keep the source tree free of __pycache__
sys.path.insert(0, str(HERE.parent))
from kirgen import (  # noqa: E402
    arrive,
    b,
    c,
    cmp,
    ev,
    for_,
    if_,
    inp,
    mode_is,
    nbar,
    role,
    var,
    wait,
    write,
)


def commit(bar, loc):
    return ev("commit_arrive", loc, bar=bar, idx=c(0))


def rect(use, write, lane, nlanes, col, ncols):
    return {
        "use": use,
        "write": write,
        "lane": lane,
        "nlanes": nlanes,
        "col": col,
        "ncols": ncols,
    }


def tmem(inst, warp, rects, loc, site="", maybe=None):
    e = ev("tmem", loc, inst=inst, warp=warp, rects=rects)
    if site:
        e["site"] = site
    if maybe is not None:  # KIR change 45: True or "arm"
        e["maybe"] = maybe
    return e


def twait(ld, loc, maybe=False):
    e = ev("tmem_wait", loc, ld=ld)
    if maybe:  # KIR change 45
        e["maybe"] = True
    return e


def parity(e):
    return b("and", e, c(1))


def quarter(w):
    """First lane of warp w's lane quarter: 32 * (w % 4)."""
    return b("mul", b("urem", w, c(4)), c(32))


ALL = c(0)  # lane 0: a 128-lane rectangle starts there


def mma(d_col, loc, sf=None, a=None, ncols=128, site=""):
    rs = [rect("d", True, ALL, 128, c(d_col), ncols)]
    if a is not None:
        rs.append(rect("a", False, ALL, 128, c(a[0]), a[1]))
    if sf is not None:
        rs += [
            rect("sf", False, ALL, 128, c(sf[0]), 4),
            rect("sf", False, ALL, 128, c(sf[1]), 4),
        ]
    return tmem("mma", c(0), rs, loc, site)


def cp(col, loc):
    return tmem(
        "cp",
        c(0),
        [rect("data", True, ALL, 128, c(col) if isinstance(col, int) else col, 4)],
        loc,
    )


def per_warp(inst, col, ncols, loc, write, w="w", lo=2, hi=4, lane=None):
    return for_(
        w,
        c(lo),
        c(hi),
        [
            tmem(
                inst,
                var(w),
                [rect("data", write, lane or quarter(var(w)), 32, c(col), ncols)],
                loc,
            )
        ],
        loc,
    )


def kernel(
    name, roles, barriers, inputs, params=("M", "MODE"), tmem_info=None, tensors=None
):
    return {
        "kir_version": 1,
        "kernel": name,
        "source": f"tests/lean/p1/{name}.kir.json",
        "ir": "cute-mlir",
        "grid": [c(1), c(1), c(1)],
        "params": [{"name": p, "type": "i32"} for p in params],
        "tensors": tensors or [],
        "barriers": [{"name": n, "count": c(k), "num": c(1)} for n, k in barriers],
        "roles": roles,
        "tmem": tmem_info or {"cols": 512, "base": "zero"},
        "case": {"name": name, "inputs": inputs},
    }


# ----------------------------------------------------------------------- the bug


def s2t(name, drain_mode, ins=None):
    """drain_mode: None = the parent (no S_drain); "fix" = compute arrives S_drain after
    the wait::ld and the MMA waits it before the copy; "early" = the arrive precedes the
    wait::ld; "nowait" = the arrive is there but the MMA does not wait. Inputs `ins`, by
    default 1, 2, 3 and 48 m-blocks (many_mblocks: for TmemReuse.pairs' window search, runs
    of 48 ld or st per compute warp and of 142 cp/mma in column group 2)."""
    f = f"{name}.py"
    m = var("m")
    mma_body = [
        if_(
            cmp("sge", m, c(1)),
            [wait("S_empty", parity(b("sub", m, c(1))), f"{f}:10")],
            [],
            f"{f}:10",
        ),
        mma(0, f"{f}:11", sf=(400, 404), site=f"{f}:11"),
        commit("S_full", f"{f}:12"),
        if_(
            cmp("sge", m, c(1)),
            [
                wait("dS_full", parity(b("sub", m, c(1))), f"{f}:13"),
                *(
                    [wait("S_drain", parity(m), f"{f}:14")]
                    if drain_mode == "fix" or drain_mode == "early"
                    else []
                ),
                cp(80, f"{f}:15"),
                mma(256, f"{f}:16", sf=(80, 80), site=f"{f}:16"),
                commit("dQ_full", f"{f}:17"),
            ],
            [],
            f"{f}:13",
        ),
    ]
    drain = [arrive("S_drain", f"{f}:24", per_warp=True)] if drain_mode else []
    comp_body = [
        wait("S_full", parity(m), f"{f}:20"),
        per_warp("ld", 64, 32, f"{f}:21", False),
        *(drain if drain_mode == "early" else []),
        twait(True, f"{f}:22"),
        *(drain if drain_mode in ("fix", "nowait") else []),
        per_warp("st", 0, 8, f"{f}:25", True),
        twait(False, f"{f}:26"),
        arrive("dS_full", f"{f}:27", per_warp=True),
        arrive("S_empty", f"{f}:28", per_warp=True),
    ]
    roles = [
        role("mma", 1, [for_("m", c(0), var("M"), mma_body, f"{f}:9")]),
        role("compute", 2, [for_("m", c(0), var("M"), comp_body, f"{f}:19")]),
    ]
    bars = [("S_full", 1), ("S_empty", 2), ("dS_full", 2), ("dQ_full", 1)]
    if drain_mode:
        bars.append(("S_drain", 2))
    ins = ins or [
        inp("one_mblock", M=1, MODE=0),
        inp("two_mblocks", M=2, MODE=0),
        inp("three_mblocks", M=3, MODE=0),
        inp("many_mblocks", M=48, MODE=0),
    ]
    return kernel(name, roles, bars, ins)


def s2t_drain_scale():
    """s2t_drain on 2000 m-blocks: 13998 TMEM accesses in the CTA, in runs of up to 5998,
    for the cost of TmemReuse.pairs' window search: about 2 s for the whole file, about 12 s
    with the search it replaced (every pair of a column group). run_all.sh runs it without
    the self-checks, whose reference search is that quadratic one."""
    return s2t("s2t_drain_scale", "fix", [inp("two_thousand_mblocks", M=2000, MODE=0)])


# ------------------------------------------------------------ completion rules


def handoff():
    """A writer role copies into cols [0, 4) and signals a reader role, which then loads
    cols [0, 32) in lane quarter 0. MODE: 0 commit then wait (PASS); 1 plain arrive after
    the commit (FAIL: a plain arrive does not complete the cp); 2 a slot with both a commit
    and a plain arrive of the writer (FAIL: no landing credit); 3 wait::st after the cp, then
    a plain arrive (FAIL: wait::st does not complete a cp); 4 the reader loads without a
    wait::ld before releasing, and the writer copies again after the release (FAIL: the
    load never completes); 5 as 4 with the wait::ld (PASS)."""
    f = "handoff.py"
    w_body = [
        cp(0, f"{f}:10"),
        if_(mode_is(0), [commit("ready", f"{f}:11")], [], f"{f}:11"),
        if_(
            mode_is(1),
            [commit("other", f"{f}:12"), arrive("ready", f"{f}:12")],
            [],
            f"{f}:12",
        ),
        if_(
            mode_is(2),
            [commit("ready", f"{f}:13"), arrive("ready", f"{f}:13")],
            [],
            f"{f}:13",
        ),
        if_(
            mode_is(3),
            [twait(False, f"{f}:14"), arrive("ready", f"{f}:14")],
            [],
            f"{f}:14",
        ),
        if_(
            cmp("sge", var("MODE"), c(4)),
            [
                commit("ready", f"{f}:15"),
                wait("released", c(0), f"{f}:16"),
                cp(0, f"{f}:17"),
            ],
            [],
            f"{f}:15",
        ),
    ]
    r_body = [
        # MODE 2: the slot completes at 2 arrivals (count 2)
        wait("ready", c(0), f"{f}:20"),
        tmem("ld", c(4), [rect("data", False, c(0), 32, c(0), 32)], f"{f}:21"),
        if_(cmp("ne", var("MODE"), c(4)), [twait(True, f"{f}:22")], [], f"{f}:22"),
        if_(
            cmp("sge", var("MODE"), c(4)),
            [arrive("released", f"{f}:23")],
            [],
            f"{f}:23",
        ),
    ]
    roles = [role("writer", 1, w_body), role("reader", 1, r_body)]
    ins = [
        inp("commit_then_wait", M=0, MODE=0),
        inp("plain_arrive_after_commit", M=0, MODE=1),
        inp("mixed_commit_slot", M=0, MODE=2),
        inp("wait_st_after_cp", M=0, MODE=3),
        inp("ld_without_wait", M=0, MODE=4),
        inp("ld_with_wait", M=0, MODE=5),
    ]
    k = kernel("handoff", roles, [("ready", 1), ("other", 1), ("released", 1)], ins)
    return k


def handoff_mixed():
    """A count-2 slot: the writer commits after its copy and then arrives once more,
    plainly (MODE 0) or by a second commit (MODE 1); the reader waits for the phase and
    loads the copied columns. MODE 0 FAILs: the slot is not commit-only for the writer, so
    the rule gives no landing (conservative: here the commit is one of the two needed
    arrivals); MODE 1 PASSes (the 2nd commit landed)."""
    f = "handoff_mixed.py"
    w_body = [
        cp(0, f"{f}:10"),
        commit("ready", f"{f}:11"),
        if_(
            mode_is(0),
            [arrive("ready", f"{f}:12")],
            [commit("ready", f"{f}:12")],
            f"{f}:12",
        ),
    ]
    r_body = [
        wait("ready", c(0), f"{f}:20"),
        tmem("ld", c(1), [rect("data", False, c(32), 32, c(0), 32)], f"{f}:21"),
        twait(True, f"{f}:22"),
    ]
    roles = [role("writer", 1, w_body), role("reader", 1, r_body)]
    return kernel(
        "handoff_mixed",
        roles,
        [("ready", 2)],
        [inp("commit_and_plain", M=0, MODE=0), inp("two_commits", M=0, MODE=1)],
    )


# --------------------------------------------------------------- happens-before


def split_drain():
    """A split S_drain shape: two compute roles (1 and 3 warps) arrive on one count-4
    slot, one arrival per warp per m-block, after draining their loads of cols [64, 96).
    The MMA warp copies into cols [80, 84) once per m-block m, after waiting for phase m of
    the drain (the loads of m-blocks before m) and before committing `go` (compute's loads
    of m-block m wait for it). Needs from the run totals (4m minus the other role's arrivals
    over the whole run) cannot attribute phase m to the 1-warp role; `needsWith` subtracts
    only the other role's arrivals that may precede the drain wait's return (those before
    its `go` wait of m-block m, which needs a commit after the copy), so sound
    happens-before orders every earlier load before the copy: PASS, no lockstep credit, no
    notes."""
    f = "split_drain.py"
    m = var("m")
    mma_body = [
        if_(
            cmp("sge", m, c(1)),
            [wait("drain", parity(b("sub", m, c(1))), f"{f}:10")],
            [],
            f"{f}:10",
        ),
        cp(80, f"{f}:11"),
        commit("go", f"{f}:12"),
    ]

    def comp(lo, hi, line):
        return [
            for_(
                "m",
                c(0),
                var("M"),
                [
                    wait("go", parity(m), f"{f}:{line}"),
                    per_warp("ld", 64, 32, f"{f}:{line + 1}", False, lo=lo, hi=hi),
                    twait(True, f"{f}:{line + 2}"),
                    arrive("drain", f"{f}:{line + 3}", per_warp=True),
                ],
                f"{f}:{line}",
            )
        ]

    roles = [
        role("mma", 1, [for_("m", c(0), var("M"), mma_body, f"{f}:9")]),
        role("comp_a", 1, comp(4, 5, 20)),
        role("comp_b", 3, comp(5, 8, 25)),
    ]
    # comp_a's warp 4 covers lane quarter 0, comp_b's warps 5..7 quarters 1..3
    return kernel(
        "split_drain",
        roles,
        [("go", 1), ("drain", 4)],
        [inp("two_mblocks", M=2, MODE=0), inp("three_mblocks", M=3, MODE=0)],
    )


def lockstep_only():
    """Pairs that only the lockstep contents order (review of b926ed39298b: they used to
    PASS with a note). `drain` has count 2. The reader (warp 4, lane quarter 0) per m-block
    waits `go`, loads cols [80, 84), waits for the load and arrives on `drain`; the MMA
    warp per m-block m >= 1 waits for phase m of `drain`, then copies into cols [80, 84)
    and commits `go`. MODE 0: a `credit` role arrives on `drain` once per m-block with no
    wait, so on hardware its arrivals can complete phase 1 alone and the copy of m-block 1
    can overwrite the columns while the load of m-block 0 is in flight; the lockstep
    contents (1 + 1 per phase) order the pair, sound happens-before does not: undecided
    (U1). MODE 1: the landing rule under the credit: the writer copies and commits on a
    count-2 slot a helper role arrives on twice; the reader waits for phase 1 and loads the
    copied columns: undecided. MODE 2: as 0, but the credit role waits `go` of the m-block
    before arriving, so the drain wait of m-block m sees at most m of its arrivals: PASS.
    MODE 3: as 0, plus an unordered pair (the MMA copies into cols [200, 204) at the start
    of every m-block, the reader stores there at its end): a certain FAIL (F1), so the
    input is decided and the U1 pair is listed after it without a `not decided` line.
    MODE 4: as 0, plus an unordered pair after a wait that never returns (the credit role
    waits on `never`, then stores cols [300, 304) of lane quarter 1, which the MMA copies
    into after its loop): U2, so the `not decided` line counts both kinds."""
    f = "lockstep_only.py"
    m = var("m")
    plain = cmp("ne", var("MODE"), c(1))
    mma_body = [
        if_(
            plain,
            [
                if_(
                    cmp("sge", m, c(1)),
                    [wait("drain", parity(b("sub", m, c(1))), f"{f}:10")],
                    [],
                    f"{f}:10",
                ),
                if_(mode_is(3), [cp(200, f"{f}:13")], [], f"{f}:13"),
                cp(80, f"{f}:11"),
                commit("go", f"{f}:12"),
            ],
            [],
            f"{f}:10",
        )
    ]
    credit_body = [
        if_(mode_is(2), [wait("go", parity(m), f"{f}:30")], [], f"{f}:30"),
        if_(plain, [arrive("drain", f"{f}:31")], [], f"{f}:31"),
    ]
    rd_body = [
        if_(
            plain,
            [
                wait("go", parity(m), f"{f}:20"),
                tmem("ld", c(4), [rect("data", False, c(0), 32, c(80), 4)], f"{f}:21"),
                twait(True, f"{f}:22"),
                arrive("drain", f"{f}:23"),
                if_(
                    mode_is(3),
                    [
                        tmem(
                            "st",
                            c(4),
                            [rect("data", True, c(0), 32, c(200), 4)],
                            f"{f}:24",
                        ),
                        twait(False, f"{f}:25"),
                    ],
                    [],
                    f"{f}:24",
                ),
            ],
            [],
            f"{f}:20",
        )
    ]
    w1 = [
        if_(mode_is(1), [cp(0, f"{f}:40"), commit("ready", f"{f}:41")], [], f"{f}:40")
    ]
    h1 = [
        if_(
            mode_is(1),
            [arrive("ready", f"{f}:50"), arrive("ready", f"{f}:51")],
            [],
            f"{f}:50",
        )
    ]
    w4 = [if_(mode_is(4), [cp(300, f"{f}:42")], [], f"{f}:42")]
    h4 = [
        if_(
            mode_is(4),
            [
                wait("never", c(0), f"{f}:52"),
                tmem("st", c(1), [rect("data", True, c(32), 32, c(300), 4)], f"{f}:53"),
                twait(False, f"{f}:54"),
            ],
            [],
            f"{f}:52",
        )
    ]
    r1 = [
        if_(
            mode_is(1),
            [
                wait("ready", c(0), f"{f}:60"),
                tmem("ld", c(5), [rect("data", False, c(32), 32, c(0), 4)], f"{f}:61"),
                twait(True, f"{f}:62"),
            ],
            [],
            f"{f}:60",
        )
    ]
    roles = [
        role("mma", 1, [for_("m", c(0), var("M"), mma_body, f"{f}:9")] + w1 + w4),
        role(
            "credit", 1, [for_("m", c(0), var("M"), credit_body, f"{f}:29")] + h1 + h4
        ),
        role("reader", 1, [for_("m", c(0), var("M"), rd_body, f"{f}:19")] + r1),
    ]
    return kernel(
        "lockstep_only",
        roles,
        [("go", 1), ("drain", 2), ("ready", 2), ("never", 1)],
        [
            inp("credit_two_mblocks", M=2, MODE=0),
            inp("credit_three_mblocks", M=3, MODE=0),
            inp("commit_landing", M=1, MODE=1),
            inp("waited_credit", M=3, MODE=2),
            inp("credit_and_race", M=4, MODE=3),
            inp("credit_and_blocked", M=2, MODE=4),
        ],
    )


def named_bars():
    """Two roles share a lane quarter: role a loads cols [0, 32) of quarter 0, role b then
    stores there. MODE 0: both bar.sync id 1 with count 64 (exact, PASS, no note); 1: a
    bar.arrive, b bar.sync (cap rule, PASS); 2: no barrier (FAIL); 3: b syncs on id 1 with
    count 96 (inconsistent counts: undecided)."""
    f = "named_bars.py"
    a_body = [
        tmem("ld", c(0), [rect("data", False, c(0), 32, c(0), 32)], f"{f}:10"),
        twait(True, f"{f}:11"),
        if_(cmp("sle", var("MODE"), c(0)), [nbar(1, 64, f"{f}:12")], [], f"{f}:12"),
        if_(mode_is(1), [nbar(1, 64, f"{f}:13", False)], [], f"{f}:13"),
        if_(mode_is(3), [nbar(1, 64, f"{f}:14")], [], f"{f}:14"),
    ]
    b_body = [
        if_(cmp("sle", var("MODE"), c(1)), [nbar(1, 64, f"{f}:20")], [], f"{f}:20"),
        if_(mode_is(3), [nbar(1, 96, f"{f}:21")], [], f"{f}:21"),
        tmem("st", c(4), [rect("data", True, c(0), 32, c(0), 32)], f"{f}:22"),
        twait(False, f"{f}:23"),
    ]
    roles = [role("a", 1, a_body), role("b", 1, b_body)]
    return kernel(
        "named_bars",
        roles,
        [],
        [
            inp("bar_sync", M=0, MODE=0),
            inp("bar_arrive_sync", M=0, MODE=1),
            inp("no_barrier", M=0, MODE=2),
            inp("inconsistent", M=0, MODE=3),
        ],
    )


def named_chunks():
    """A named barrier whose count changes per phase in a fixed pattern (CuTe's epilogue):
    role lead (warp 0) bar.sync 2, 128, then bar.arrive 2, 160 and bar.sync 2, 160; role
    rest (warps 1..3) bar.sync 2, 128, then bar.sync 2, 160. Rest loads cols [0, 32) of its
    lane quarters, lead copies into cols [0, 4) of all lanes. MODE 0: rest loads before its
    128 sync, lead copies after its 160 sync (chunk-exact: PASS; two counts would order
    nothing); 1: rest loads between its syncs, lead copies between its 160 arrive and sync
    (unordered: FAIL); 2: as 1, lead copies after its 160 sync (PASS); 3: as 0, rest's second
    sync with count 192 (no count every participant's chunk names: undecided)."""
    f = "named_chunks.py"
    ld = [per_warp("ld", 0, 32, f"{f}:10", False, lo=1, hi=4), twait(True, f"{f}:11")]
    late = cmp("sge", var("MODE"), c(1))
    rest = [
        if_(late, [], ld, f"{f}:10"),
        nbar(2, 128, f"{f}:12"),
        if_(late, ld, [], f"{f}:13"),
        if_(
            mode_is(3), [nbar(2, 192, f"{f}:14")], [nbar(2, 160, f"{f}:14")], f"{f}:14"
        ),
    ]
    copy = [cp(0, f"{f}:23")]
    lead = [
        nbar(2, 128, f"{f}:20"),
        nbar(2, 160, f"{f}:21", False),
        if_(mode_is(1), copy, [], f"{f}:23"),
        nbar(2, 160, f"{f}:22"),
        if_(mode_is(1), [], copy, f"{f}:23"),
    ]
    return kernel(
        "named_chunks",
        [role("lead", 1, lead), role("rest", 3, rest)],
        [],
        [
            inp("load_then_pattern", M=0, MODE=0),
            inp("copy_before_sync", M=0, MODE=1),
            inp("copy_after_sync", M=0, MODE=2),
            inp("count_not_made", M=0, MODE=3),
        ],
    )


def named_idle():
    """named_bars' roles in a CTA of 128 threads (KIR `cta_threads`, P1-1 with P1-2): the
    other 64 threads are idle warps the KIR has no role for, which take part in a CTA-wide
    barrier. Role a loads cols [0, 32) of quarter 0, role b stores there. MODE 0: both
    bar.sync id 1 with count 128 twice, a loading and b storing between (exact: phase 1 is
    each role's first bar.sync, unordered: FAIL; counting the count, a's both bar.syncs
    would be credited); 1: as 0, a loading before its first bar.sync (PASS); 2: a bar.arrive,
    b bar.sync, count 64 (not exact, so with idle warps ordered only in the lock reading:
    undecided); 3: both bar.sync with count 64, the roles' threads (exact, PASS)."""
    f = "named_idle.py"
    ld = [tmem("ld", c(0), [rect("data", False, c(0), 32, c(0), 32)], f"{f}:10"),
          twait(True, f"{f}:11")]  # fmt: skip
    st = [tmem("st", c(4), [rect("data", True, c(0), 32, c(0), 32)], f"{f}:22"),
          twait(False, f"{f}:23")]  # fmt: skip
    wide = [nbar(1, 128, f"{f}:12")]
    a_body = [
        if_(mode_is(0), wide + ld + wide, [], f"{f}:12"),
        if_(mode_is(1), ld + wide + wide, [], f"{f}:12"),
        if_(mode_is(2), ld + [nbar(1, 64, f"{f}:13", False)], [], f"{f}:13"),
        if_(mode_is(3), ld + [nbar(1, 64, f"{f}:14")], [], f"{f}:14"),
    ]
    b_body = [
        if_(cmp("sle", var("MODE"), c(1)), [nbar(1, 128, f"{f}:20")] + st
            + [nbar(1, 128, f"{f}:24")], [], f"{f}:20"),
        if_(cmp("sge", var("MODE"), c(2)), [nbar(1, 64, f"{f}:21")] + st, [], f"{f}:21"),
    ]  # fmt: skip
    roles = [role("a", 1, a_body), role("b", 1, b_body)]
    k = kernel(
        "named_idle",
        roles,
        [],
        [
            inp("cta_wide_between", M=0, MODE=0),
            inp("cta_wide_before", M=0, MODE=1),
            inp("arrive_sync_idle", M=0, MODE=2),
            inp("roles_count", M=0, MODE=3),
        ],
    )
    k["p1"] = ["P1-1", "P1-2"]
    k["cta_threads"] = 128
    return k


def same_role():
    """Same-role hazards of the MMA warp. MODE 0: cp [80, 84) then an MMA reading SF at 80
    and an MMA A read [0, 8) then an MMA D write there (pipelined, no note); 1: cp then cp
    to the same columns (N1); 2: MMA D write [0, 128) then a cp into it (N1); 3: as 2 with a
    commit and a wait on it between (no note)."""
    f = "same_role.py"
    body = [
        if_(
            mode_is(0),
            [
                cp(80, f"{f}:10"),
                mma(256, f"{f}:11", sf=(80, 80), a=(0, 8)),
                mma(0, f"{f}:12", ncols=8),
            ],
            [],
            f"{f}:10",
        ),
        if_(mode_is(1), [cp(80, f"{f}:13"), cp(80, f"{f}:14")], [], f"{f}:13"),
        if_(mode_is(2), [mma(0, f"{f}:15"), cp(80, f"{f}:16")], [], f"{f}:15"),
        if_(
            mode_is(3),
            [
                mma(0, f"{f}:17"),
                commit("acc", f"{f}:18"),
                wait("acc", c(0), f"{f}:19"),
                cp(80, f"{f}:20"),
            ],
            [],
            f"{f}:17",
        ),
    ]
    roles = [role("mma", 1, body)]
    return kernel(
        "same_role",
        roles,
        [("acc", 1)],
        [
            inp("pipelined", M=0, MODE=0),
            inp("cp_cp", M=0, MODE=1),
            inp("mma_d_cp", M=0, MODE=2),
            inp("mma_d_commit_cp", M=0, MODE=3),
        ],
    )


def cross_warp():
    """One role of warps 0 and 4 (both lane quarter 0): warp 0 loads cols [0, 32), then
    warp 4 stores there. MODE 0: no bar.sync between them (PASS with an N2 note); 1: a
    bar.sync of the role (count 64) after the wait::ld (PASS, no note)."""
    f = "cross_warp.py"
    body = [
        tmem("ld", c(0), [rect("data", False, c(0), 32, c(0), 32)], f"{f}:10"),
        twait(True, f"{f}:11"),
        if_(mode_is(1), [nbar(2, 64, f"{f}:12")], [], f"{f}:12"),
        tmem("st", c(4), [rect("data", True, c(0), 32, c(0), 32)], f"{f}:13"),
        twait(False, f"{f}:14"),
    ]
    return kernel(
        "cross_warp",
        [role("pair", 2, body)],
        [],
        [inp("no_sync", M=0, MODE=0), inp("bar_sync", M=0, MODE=1)],
    )


def cross_warp_repeat():
    """As `cross_warp` without the bar.sync, warp 0's load and its wait repeated M times before
    warp 4 stores (PASS): M pairs at the same two lines, one N2 note that counts the M - 1 others
    (the accesses of a window that share a line, an instruction and rectangles are counted
    together by `pairAgg`)."""
    f = "cross_warp_repeat.py"
    load = [
        tmem("ld", c(0), [rect("data", False, c(0), 32, c(0), 32)], f"{f}:10"),
        twait(True, f"{f}:11"),
    ]
    body = [
        for_("m", c(0), var("M"), load, f"{f}:9"),
        tmem("st", c(4), [rect("data", True, c(0), 32, c(0), 32)], f"{f}:13"),
        twait(False, f"{f}:14"),
    ]
    return kernel(
        "cross_warp_repeat", [role("pair", 2, body)], [], [inp("three", M=3, MODE=0)]
    )


def partial_issue():
    """The CuTe P1 pass's split form (interp.Translator._p1_split_by_issuers) of a
    2-warp compute role (warps 2 and 3) in which thread 0 alone issues an mbarrier event:
    the split roles c2 and c3 are one warp each and only c2 has the event (review of
    6acbcf1f3a04: as one 2-warp role these PASSed). The MMA warp copies into cols [64, 68) and commits `go`. MODE 0: both
    warps wait `go`, load cols [64, 96) of their lane quarter and wait for the load; thread
    0 (c2) alone arrives on the count-1 `drain`, which the MMA waits before copying into
    cols [64, 68) again: c3's load is unordered against that copy (FAIL). MODE 1: as 0
    with a bar.sync of both warps (id 1, count 64) between the wait::ld and the arrive
    (PASS). MODE 2: thread 0 (c2) alone waits `go` before both warps load; no second copy:
    c3's load is unordered against the first copy (FAIL)."""
    f = "partial_issue.py"
    upto1 = cmp("sle", var("MODE"), c(1))
    mma_body = [
        cp(64, f"{f}:10"),
        commit("go", f"{f}:11"),
        if_(upto1, [wait("drain", c(0), f"{f}:12"), cp(64, f"{f}:13")], [], f"{f}:12"),
    ]

    def comp(w, line, lead):
        go = [wait("go", c(0), f"{f}:{line}")]
        body = go if lead else [if_(upto1, go, [], f"{f}:{line}")]
        body += [
            tmem("ld", c(w), [rect("data", False, quarter(c(w)), 32, c(64), 32)], f"{f}:{line + 1}"),
            twait(True, f"{f}:{line + 2}"),
            if_(mode_is(1), [nbar(1, 64, f"{f}:{line + 3}")], [], f"{f}:{line + 3}"),
        ]  # fmt: skip
        if lead:
            body.append(
                if_(upto1, [arrive("drain", f"{f}:{line + 4}")], [], f"{f}:{line + 4}")
            )
        return body

    roles = [
        role("mma", 1, mma_body),
        role("c2", 1, comp(2, 20, True)),
        role("c3", 1, comp(3, 30, False)),
    ]
    return kernel(
        "partial_issue",
        roles,
        [("go", 1), ("drain", 1)],
        [
            inp("one_thread_arrives", M=0, MODE=0),
            inp("bar_sync_then_one_arrives", M=0, MODE=1),
            inp("one_thread_waits", M=0, MODE=2),
        ],
    )


def partial_event():
    """Partial credit of a multi-warp arrive (review round 2, CE1). A compute role of 2
    warps (warps 2, 3) waits `go`, loads cols [64, 96) of its lane quarter, waits for the
    load and arrives once per warp (2 arrivals). The MMA warp copies into cols [64, 68),
    commits `go`, waits for phase 1 of the drain and copies there again (WAR against the
    loads). MODE 0: `drain` has count 3 and a `credit` role arrives on it twice with no
    wait, so phase 1 can complete with warp 2's arrival while warp 3 is still loading: the
    phase needs only 1 of the event's 2 arrivals, so neither load surely completed before the
    second copy; the lockstep contents (1 + 2) order them: undecided (U1). MODE 1: no
    credit; the count-1 `drain1` completes at either warp's arrival: unordered even under
    the lockstep reading (F1). Before partial credit both PASSed."""
    f = "partial_event.py"
    mma_body = [
        cp(64, f"{f}:10"),
        commit("go", f"{f}:11"),
        if_(
            mode_is(0),
            [wait("drain", c(0), f"{f}:12")],
            [wait("drain1", c(0), f"{f}:12")],
            f"{f}:12",
        ),
        cp(64, f"{f}:13"),
    ]
    credit_body = [
        if_(
            mode_is(0),
            [arrive("drain", f"{f}:30"), arrive("drain", f"{f}:31")],
            [],
            f"{f}:30",
        )
    ]
    comp_body = [
        wait("go", c(0), f"{f}:20"),
        per_warp("ld", 64, 32, f"{f}:21", False),
        twait(True, f"{f}:22"),
        if_(
            mode_is(0),
            [arrive("drain", f"{f}:23", per_warp=True)],
            [arrive("drain1", f"{f}:23", per_warp=True)],
            f"{f}:23",
        ),
    ]
    roles = [
        role("mma", 1, mma_body),
        role("credit", 1, credit_body),
        role("compute", 2, comp_body),
    ]
    return kernel(
        "partial_event",
        roles,
        [("go", 1), ("drain", 3), ("drain1", 1)],
        [inp("credit_two", M=0, MODE=0), inp("count_one", M=0, MODE=1)],
    )


def partial_event_control():
    """`partial_event` with a count-4 `drain`. MODE 0: the credit role arrives twice, so
    phase 1 needs both compute warps' arrivals: every warp's load completed before the
    second copy (PASS, the control). MODE 1: the credit role arrives 3 times, so phase 1
    needs only one of them: undecided (U1)."""
    f = "partial_event_control.py"
    mma_body = [
        cp(64, f"{f}:10"),
        commit("go", f"{f}:11"),
        wait("drain", c(0), f"{f}:12"),
        cp(64, f"{f}:13"),
    ]
    credit_body = [
        arrive("drain", f"{f}:30"),
        arrive("drain", f"{f}:31"),
        if_(mode_is(1), [arrive("drain", f"{f}:32")], [], f"{f}:32"),
    ]
    comp_body = [
        wait("go", c(0), f"{f}:20"),
        per_warp("ld", 64, 32, f"{f}:21", False),
        twait(True, f"{f}:22"),
        arrive("drain", f"{f}:23", per_warp=True),
    ]
    roles = [
        role("mma", 1, mma_body),
        role("credit", 1, credit_body),
        role("compute", 2, comp_body),
    ]
    return kernel(
        "partial_event_control",
        roles,
        [("go", 1), ("drain", 4)],
        [inp("all_warps_needed", M=0, MODE=0), inp("credit_three", M=0, MODE=1)],
    )


def partial_sync():
    """Partial credit with a bar.sync of the role before each of its arrivals (review
    round 3, `ce1b_partial_sync`): no warp of the role runs ahead of the other, yet a phase
    can complete without one of them. Two rounds; compute (warps 2, 3) per round:
    bar.sync(1, 64) of its warps, loads cols [64, 96) of its lane quarter, wait::ld, one
    arrival per warp on the drain; round 2 first waits `go`. The MMA warp waits for phase 1,
    copies into cols [64, 68), commits `go`, waits for phase 2 and copies again. MODE 0:
    `drain` has count 3 and a credit role arrives twice up front: phase 1 needs one compute
    arrival, so the first copy may overwrite the columns while the other warp still loads;
    the lockstep contents (1 + 2) order it: undecided (U1; it used to PASS). MODE 1: the
    credit role arrives once, so phase 2 never completes (a hang P0-2 reports): the second
    copy follows that blocked wait, so its unordered pairs are U2, undecided (they were F1).
    MODE 2: no credit, count-2 `drain2`: each phase needs both compute arrivals (PASS)."""
    f = "partial_sync.py"
    two = mode_is(2)

    def drain_wait(p, loc):
        return if_(two, [wait("drain2", c(p), loc)], [wait("drain", c(p), loc)], loc)

    def rnd(first):
        pre = [] if first else [wait("go", c(0), f"{f}:20")]
        return pre + [
            nbar(1, 64, f"{f}:21"),
            per_warp("ld", 64, 32, f"{f}:22", False),
            twait(True, f"{f}:23"),
            if_(
                two,
                [arrive("drain2", f"{f}:24", per_warp=True)],
                [arrive("drain", f"{f}:24", per_warp=True)],
                f"{f}:24",
            ),
        ]

    credit_body = [
        if_(cmp("sle", var("MODE"), c(1)), [arrive("drain", f"{f}:30")], [], f"{f}:30"),
        if_(mode_is(0), [arrive("drain", f"{f}:31")], [], f"{f}:31"),
    ]
    mma_body = [
        drain_wait(0, f"{f}:10"),
        cp(64, f"{f}:11"),
        commit("go", f"{f}:12"),
        drain_wait(1, f"{f}:13"),
        cp(64, f"{f}:14"),
    ]
    roles = [
        role("mma", 1, mma_body),
        role("credit", 1, credit_body),
        role("compute", 2, rnd(True) + rnd(False)),
    ]
    return kernel(
        "partial_sync",
        roles,
        [("go", 1), ("drain", 3), ("drain2", 2)],
        [
            inp("credit_two", M=0, MODE=0),
            inp("credit_one", M=0, MODE=1),
            inp("no_credit", M=0, MODE=2),
        ],
    )


def partial_split():
    """Partial credit in the split S_drain shape: compute
    split into roles of 1 warp (c1, warp 1) and 3 warps (c3, warps 2..4) on a count-4
    drain; each loads cols [64, 96) of its lane quarters, waits for the loads and arrives
    (c3 once per warp); the MMA warp waits for phase 1 and copies into cols [64, 68).
    MODE 0: c1 arrives twice, so phase 1 needs only 2 of c3's 3 arrivals: c3's loads are
    ordered only by the lockstep contents (1 + 3): undecided (U1; it used to PASS). MODE 1:
    c1 arrives once, so phase 1 needs all of c3's arrivals (PASS)."""
    f = "partial_split.py"
    one = [
        tmem("ld", c(1), [rect("data", False, c(32), 32, c(64), 32)], f"{f}:20"),
        twait(True, f"{f}:21"),
        arrive("drain", f"{f}:22"),
        if_(mode_is(0), [arrive("drain", f"{f}:23")], [], f"{f}:23"),
    ]
    three = [
        per_warp("ld", 64, 32, f"{f}:30", False, lo=2, hi=5),
        twait(True, f"{f}:31"),
        arrive("drain", f"{f}:32", per_warp=True),
    ]
    mma_body = [wait("drain", c(0), f"{f}:10"), cp(64, f"{f}:11")]
    roles = [role("mma", 1, mma_body), role("c1", 1, one), role("c3", 3, three)]
    return kernel(
        "partial_split",
        roles,
        [("drain", 4)],
        [inp("run_ahead_one", M=0, MODE=0), inp("one_each", M=0, MODE=1)],
    )


def partial_named():
    """Partial credit on a named barrier (review round 3, `ce_nbar_partial`; count 128): Y
    (warps 1, 2) loads cols [0, 32) of its lane quarters, waits and bar.sync(1); X (warp 3)
    bar.arrive(1); C (warp 0) bar.sync(1), then copies into cols [0, 4). MODE 0: X arrives
    twice, so phase 1 needs only one Y warp (128 - 64 - 32 = 32 of Y's 64 threads): the
    copy is unordered against the other warp's load (F1; it used to PASS; the lagging warp
    then waits in phase 2, a hang the model does not report for named barriers). MODE 1: X
    arrives once, so phase 1 needs both Y warps (PASS)."""
    f = "partial_named.py"
    Y = [
        per_warp("ld", 0, 32, f"{f}:20", False, lo=1, hi=3),
        twait(True, f"{f}:21"),
        nbar(1, 128, f"{f}:22"),
    ]
    X = [
        nbar(1, 128, f"{f}:30", False),
        if_(mode_is(0), [nbar(1, 128, f"{f}:31", False)], [], f"{f}:31"),
    ]
    C = [nbar(1, 128, f"{f}:10"), cp(0, f"{f}:11")]
    roles = [role("C", 1, C), role("Y", 2, Y), role("X", 1, X)]
    return kernel(
        "partial_named",
        roles,
        [],
        [inp("x_twice", M=0, MODE=0), inp("x_once", M=0, MODE=1)],
    )


def maybe_arm():
    """KIR change 45: a lazy rescale's `if min(a) < 1.0:` on data, its arm an ld and an st
    of the accumulator (cols [0, 32) of lane quarter 0) between the MMA's commit and the
    next MMA, which waits for the correction role's arrive. The P1 pass runs the arm as if
    taken and marks its events maybe. MODE: 0 the arm's ld and st each followed by its wait
    in the arm ("arm": PASS, every pair ordered with the maybe accesses present); 1 the st
    without a wait in the arm (U3: unordered, but the st may not run: UNDECIDED); 2 a plain
    st before the arm and only a maybe wait::st in the arm (UNDECIDED: without the arm nothing
    completes the st, with it the pair is ordered, and the branch is on data; a rule letting
    the maybe wait complete it would PASS, one ignoring the arm would FAIL); 3 the arm's
    events plain (control, PASS); 4 a maybe st outside warp 4's lane quarter (F3 of an access
    that may not run: UNDECIDED)."""
    f = "maybe_arm.py"
    acc = lambda w, lane=0: [rect("data", w, c(lane), 32, c(0), 32)]  # noqa: E731

    def ld(loc, m):
        return tmem("ld", c(4), acc(False), loc, maybe=m)

    def st(loc, m, lane=0):
        return tmem("st", c(4), acc(True, lane), loc, maybe=m)

    arms = {
        0: [ld(f"{f}:12", "arm"), twait(True, f"{f}:13", True), st(f"{f}:14", "arm"),
            twait(False, f"{f}:15", True)],
        1: [ld(f"{f}:12", "arm"), twait(True, f"{f}:13", True), st(f"{f}:14", True)],
        2: [twait(False, f"{f}:15", True)],
        3: [ld(f"{f}:12", None), twait(True, f"{f}:13"), st(f"{f}:14", None),
            twait(False, f"{f}:15")],
        4: [st(f"{f}:14", "arm", lane=32), twait(False, f"{f}:15", True)],
    }  # fmt: skip
    corr = [
        wait("step_done", c(0), f"{f}:10"),
        if_(mode_is(2), [st(f"{f}:11", None)], [], f"{f}:11"),
        *[if_(mode_is(k), body, [], f"{f}:12") for k, body in arms.items()],
        arrive("acc_ready", f"{f}:16"),
    ]
    mma_body = [
        mma(0, f"{f}:20"),
        commit("step_done", f"{f}:21"),
        wait("acc_ready", c(0), f"{f}:22"),
        mma(0, f"{f}:23"),
    ]
    roles = [role("mma", 1, mma_body), role("correction", 1, corr)]
    ins = [
        inp("arm_waits", M=0, MODE=0),
        inp("arm_without_wait", M=0, MODE=1),
        inp("plain_st_maybe_wait", M=0, MODE=2),
        inp("plain_arm", M=0, MODE=3),
        inp("arm_outside_quarter", M=0, MODE=4),
    ]
    return kernel("maybe_arm", roles, [("step_done", 1), ("acc_ready", 1)], ins)


def maybe_arm_mixed(mma_first: bool):
    """KIR change 45, runs that mix accesses completed in their arm with others (the review's
    counterexamples, both role orders): a plain st, then an arm {st "arm"; maybe wait::st}
    (`plain_then_arm_st`: the plain st's run must still be searched, `pairs` keys "arm"
    accesses apart; UNDECIDED, as the arm's wait would complete it); only the maybe wait
    (`plain_st_maybe_wait`: UNDECIDED); that wait surely run (`wait_surely_runs`: PASS); an arm
    {st true} and another arm {maybe wait::st} (`true_then_other_arm_wait`: UNDECIDED; a
    `maybe: true` access completed at any wait would PASS)."""
    f = "maybe_mixed.py"

    def st(line, m=None):
        return tmem(
            "st", c(4), [rect("data", True, c(0), 32, c(0), 32)], f"{f}:{line}", maybe=m
        )

    corr = [
        wait("step_done", c(0), f"{f}:10"),
        if_(mode_is(0, 1, 2), [st(11)], [], f"{f}:11"),
        if_(mode_is(0), [st(14, "arm"), twait(False, f"{f}:15", True)], [], f"{f}:12"),
        if_(mode_is(1), [twait(False, f"{f}:15", True)], [], f"{f}:12"),
        if_(mode_is(2), [twait(False, f"{f}:15")], [], f"{f}:12"),
        if_(mode_is(3), [st(12, True)], [], f"{f}:12"),
        if_(mode_is(3), [twait(False, f"{f}:14", True)], [], f"{f}:13"),
        arrive("acc_ready", f"{f}:16"),
    ]
    mma_body = [mma(0, f"{f}:20"), commit("step_done", f"{f}:21"),
                wait("acc_ready", c(0), f"{f}:22"), mma(0, f"{f}:23")]  # fmt: skip
    roles = [role("correction", 1, corr), role("mma", 1, mma_body)]
    name = "maybe_arm_mixed" + ("_mf" if mma_first else "_cf")
    ins = [inp(n, M=0, MODE=k) for k, n in enumerate(
        ["plain_then_arm_st", "plain_st_maybe_wait", "wait_surely_runs", "true_then_other_arm_wait"])]  # fmt: skip
    return kernel(name, roles[::-1] if mma_first else roles,
                  [("step_done", 1), ("acc_ready", 1)], ins)  # fmt: skip


def stale_handoff():
    """The persistent dQ handoff shape: per tile, the MMA waits dq_empty with parity 1
    (fresh on the first tile) and writes D [256, 384); the reducer waits dq_full, loads
    the accumulator, and releases dq_empty. MODE 0 toggles the MMA's parity per tile
    (PASS); MODE 1 repeats parity 1 on every tile, a stale wait counted at its lower bound,
    so the next tile's D write is unordered against the previous tile's load (FAIL)."""
    f = "stale_handoff.py"
    t = var("t")
    par = b("xor", parity(t), c(1))
    mma_body = [
        for_(
            "t",
            c(0),
            var("M"),
            [
                if_(
                    mode_is(0),
                    [wait("dq_empty", par, f"{f}:10")],
                    [wait("dq_empty", c(1), f"{f}:11")],
                    f"{f}:10",
                ),
                mma(256, f"{f}:12"),
                commit("dq_full", f"{f}:13"),
            ],
            f"{f}:9",
        )
    ]
    red_body = [
        for_(
            "t",
            c(0),
            var("M"),
            [
                wait("dq_full", parity(t), f"{f}:20"),
                per_warp("ld", 256, 32, f"{f}:21", False, lo=0, hi=4),
                twait(True, f"{f}:22"),
                arrive("dq_empty", f"{f}:23", per_warp=True),
            ],
            f"{f}:19",
        )
    ]
    roles = [role("mma", 1, mma_body), role("reduce", 4, red_body)]
    return kernel(
        "stale_handoff",
        roles,
        [("dq_full", 1), ("dq_empty", 4)],
        [
            inp("toggled_two_tiles", M=2, MODE=0),
            inp("stale_two_tiles", M=2, MODE=1),
            inp("stale_one_tile", M=1, MODE=1),
        ],
    )


def ranges():
    """F2 and F3: MODE 0 in range (PASS); 1 a cp at column 510 (cols [510, 514) leave the
    512-column allocation: FAIL); 2 warp 1 loads lanes [0, 32) (outside its quarter [32,
    64): FAIL)."""
    f = "ranges.py"
    body = [
        if_(
            mode_is(0),
            [
                cp(508, f"{f}:10"),
                tmem("ld", c(1), [rect("data", False, c(32), 32, c(0), 8)], f"{f}:11"),
            ],
            [],
            f"{f}:10",
        ),
        if_(mode_is(1), [cp(510, f"{f}:12")], [], f"{f}:12"),
        if_(
            mode_is(2),
            [tmem("ld", c(1), [rect("data", False, c(0), 32, c(0), 8)], f"{f}:13")],
            [],
            f"{f}:13",
        ),
    ]
    k = kernel(
        "ranges",
        [role("w", 1, body)],
        [],
        [
            inp("in_range", M=0, MODE=0),
            inp("col_out_of_range", M=0, MODE=1),
            inp("lane_quarter", M=0, MODE=2),
        ],
    )
    return k


def ranges_relative():
    """F2 with a relative 256-column allocation: a cp at column M (252 in range, 254
    leaves it)."""
    f = "ranges_relative.py"
    body = [cp(var("M"), f"{f}:10")]
    return kernel(
        "ranges_relative",
        [role("w", 1, body)],
        [],
        [inp("in_range", M=252, MODE=0), inp("col_out_of_range", M=254, MODE=0)],
        tmem_info={"cols": 256, "base": "relative"},
    )


def meta_oob():
    """A role stops at an out-of-bounds metadata load before its copy: P1-1 undecided."""
    f = "meta_oob_p1.py"
    body = [
        {
            "op": "let",
            "var": "x",
            "expr": {"e": "load", "tensor": "tbl", "index": [var("M")], "w": 32},
            "loc": f"{f}:9",
        },
        cp(0, f"{f}:10"),
    ]
    r_body = [
        tmem("ld", c(0), [rect("data", False, c(0), 32, c(32), 32)], f"{f}:20"),
        twait(True, f"{f}:21"),
    ]
    tensors = [
        {
            "name": "tbl",
            "kind": "global",
            "elem_bytes": 4,
            "shape": [c(2)],
            "strides": [c(1)],
            "segments": None,
            "role": "input",
            "metadata": True,
        }
    ]
    k = kernel(
        "meta_oob_p1",
        [role("w", 1, body), role("r", 1, r_body)],
        [],
        [
            {
                "name": "in_bounds",
                "params": {"M": 1, "MODE": 0},
                "metadata": {"tbl": [0, 0]},
            },
            {"name": "oob", "params": {"M": 5, "MODE": 0}, "metadata": {"tbl": [0, 0]}},
        ],
        tensors=tensors,
    )
    return k


def assume_p1():
    """A role whose `assume` (KIR change 16) does not hold before its copy stops there: P1-1
    undecided (not FAIL), as at an out-of-bounds metadata load; where it holds, PASS."""
    f = "assume_p1.py"
    body = [
        {"op": "assume", "cond": {"e": "cmp", "o": "slt", "a": var("M"), "b": c(3), "w": 1},
         "msg": "the copy misses the capture", "loc": f"{f}:9"},
        cp(0, f"{f}:10"),
    ]  # fmt: skip
    r_body = [
        tmem("ld", c(0), [rect("data", False, c(0), 32, c(32), 32)], f"{f}:20"),
        twait(True, f"{f}:21"),
    ]
    return kernel(
        "assume_p1",
        [role("w", 1, body), role("r", 1, r_body)],
        [],
        [
            {"name": "holds", "params": {"M": 1, "MODE": 0}},
            {"name": "fails", "params": {"M": 5, "MODE": 0}},
        ],
    )


def misses_p1():
    """P1-1 with P1-2: role w (one warp) bulk-stores 16 bytes from smem + SRC, a source without
    static bounds whose `misses` (KIR change 19) name the mbarrier object [64, 72), waits for
    it, then stores TMEM cols [0, 32) of lane quarter 0; role r (warp 4) loads them after w's
    `ready` arrive (MODE 0, PASS) or without waiting (MODE 1, FAIL). Where the store's bytes
    meet the run (SRC 64) only P1-2 is undecided: the trace goes on, so P1-1 stays decided, its
    FAIL included (a KIR `assume` stopped the trace there, leaving P1-1 undecided)."""
    f = "misses_p1.py"
    store = ev("bulk_store", f"{f}:10", kind="bulk", warp=c(0), lane=c(0), sym="smem",
               src=var("SRC"), bytes=16, misses=[{"lo": 64, "hi": 72, "what": "an mbarrier object"}])  # fmt: skip
    w_body = [
        store,
        ev("bulk_commit", f"{f}:11"),
        ev("bulk_wait", f"{f}:12", n=0, read=True),
        tmem("st", c(0), [rect("data", True, c(0), 32, c(0), 32)], f"{f}:13"),
        twait(False, f"{f}:14"),
        if_(mode_is(0), [arrive("ready", f"{f}:15")], [], f"{f}:15"),
    ]
    r_body = [
        if_(mode_is(0), [wait("ready", c(0), f"{f}:20")], [], f"{f}:20"),
        tmem("ld", c(4), [rect("data", False, c(0), 32, c(0), 32)], f"{f}:21"),
        twait(True, f"{f}:22"),
    ]
    k = kernel(
        "misses_p1",
        [role("w", 1, w_body), role("r", 1, r_body)],
        [("ready", 1)],
        [
            inp("meets", MODE=0, SRC=64),
            inp("misses", MODE=0, SRC=128),
            inp("race_meets", MODE=1, SRC=64),
        ],
        params=("MODE", "SRC"),
    )
    k["p1"] = ["P1-1", "P1-2"]
    return k


def tmem_reuse_tlx():
    """The TMEM accumulator of the TLX race kernel (tests/e2e/cases/tmem_reuse_tlx.json,
    tests/e2e/kernels/lkv_e2e_tmem_reuse_tlx.py `accumulate`): per tile t of M the MMA role
    (one warp) writes D cols [0, 64) of the 128 lanes and commits to full[t]; the default
    partition (4 warps) waits on full[t] (parity 0), each warp loads cols [0, 64) of its lane
    quarter, waits for the load and arrives on `empty` (once per warp). MODE 1 (drain): from
    the second tile on the MMA role waits on `empty` before its MMA (PASS); 0 (race): it does
    not (FAIL from the second tile on: the next tile's MMA against the loads; one tile reuses
    nothing: PASS)."""
    f = "tmem_reuse_tlx.py"
    t = var("t")
    later = b("and", mode_is(1), cmp("sge", t, c(1)), 1)
    mma_body = [
        if_(
            later, [wait("empty", parity(b("sub", t, c(1))), f"{f}:52")], [], f"{f}:51"
        ),
        mma(0, f"{f}:57", ncols=64),
        ev("commit_arrive", f"{f}:57", bar="full", idx=t),
    ]
    default_body = [
        ev("wait", f"{f}:44", bar="full", idx=t, parity=c(0)),
        per_warp("ld", 0, 64, f"{f}:46", False, lo=0, hi=4),
        twait(True, f"{f}:46"),
        arrive("empty", f"{f}:47", per_warp=True),
    ]
    roles = [
        role("default", 4, [for_("t", c(0), var("M"), default_body, f"{f}:43")]),
        role("mma", 1, [for_("t", c(0), var("M"), mma_body, f"{f}:50")]),
    ]
    inputs = [
        inp("drain_three_tiles", M=3, MODE=1),
        inp("race_one_tile", M=1, MODE=0),
        inp("race_three_tiles", M=3, MODE=0),
    ]
    k = kernel("tmem_reuse_tlx", roles, [("empty", 4)], inputs)
    k["barriers"].append({"name": "full", "count": c(1), "num": var("M")})
    return k


def hang():
    """A wait that never returns (nobody arrives on `never`) and an unordered pair of a copy
    of role w into cols [0, 4) and a load of role r there. MODE 0: the copy follows the
    blocked wait: U2 (in the lockstep model the copy never runs), UNDECIDED, with the N3 note
    that happens-before after the blocked wait is vacuous; 1: its twin without the wait:
    FAIL (F1); 2: the copy precedes the blocked wait: FAIL (F1, with the note); 3: the load
    follows a blocked wait of role r: UNDECIDED (U2); 4: as 0, with a copy into cols [4, 8)
    before the blocked wait too: FAIL (that copy's F1 is certain), the U2 pair listed after it."""
    f = "hang_vacuous.py"
    w_body = [
        if_(mode_is(4), [cp(4, f"{f}:13")], [], f"{f}:13"),
        if_(mode_is(0, 4), [wait("never", c(0), f"{f}:10")], [], f"{f}:10"),
        cp(0, f"{f}:11"),
        if_(mode_is(2), [wait("never", c(0), f"{f}:12")], [], f"{f}:12"),
    ]
    r_body = [
        if_(mode_is(3), [wait("never", c(0), f"{f}:19")], [], f"{f}:19"),
        tmem("ld", c(0), [rect("data", False, c(0), 32, c(0), 32)], f"{f}:20"),
        twait(True, f"{f}:21"),
    ]
    return kernel(
        "hang_vacuous",
        [role("w", 1, w_body), role("r", 1, r_body)],
        [("never", 1)],
        [
            inp("blocked", M=0, MODE=0),
            inp("no_wait", M=0, MODE=1),
            inp("wait_after", M=0, MODE=2),
            inp("reader_blocked", M=0, MODE=3),
            inp("blocked_and_race", M=0, MODE=4),
        ],
    )


def cluster_pair():
    """A cluster of two CTAs (kir.md change 11): the leader's MMA role issues a
    cta_group::2 MMA (D cols [64, 128) in the TMEM of both CTAs, `cta_mask` 3) and commits
    `full` in both; a drain role in each CTA (warp 1) waits its `full`, loads its lane
    quarter of D and releases it on the leader's barrier (a remote arrive, `cta` 0), the
    2-CTA dQ drain. MODE 0: the MMA of m-block m >= 1 waits for both drains of m-block
    m - 1 (`empty`, count 2); MODE 1: the last m-block's MMA does not wait; MODE 2: the
    release barrier counts only the leader's drain (`empty1`, count 1), so nothing orders
    the follower's load before the next MMA writes the follower's TMEM."""
    f = "cluster_pair.py"
    rank = b("urem", {"e": "pid", "axis": 0, "w": 32}, c(2))
    m = var("m")

    def release(make):
        return if_(mode_is(2), [make("empty1")], [make("empty")], f"{f}:9")

    mma_ev = tmem("mma", c(0), [rect("d", True, ALL, 128, c(64), 64)], f"{f}:12")
    mma_ev["cta_mask"] = c(3)
    full = commit("full", f"{f}:13")
    full["cta_mask"] = c(3)
    take = release(lambda bar: wait(bar, parity(b("sub", m, c(1))), f"{f}:11"))
    mma_body = [
        if_(
            cmp("eq", rank, c(0)),
            [
                for_(
                    "m",
                    c(0),
                    var("M"),
                    [
                        if_(
                            cmp("sge", m, c(1)),
                            [if_(mode_is(1), [if_(cmp("slt", m, b("sub", var("M"), c(1))), [take], [], f"{f}:10")],
                                 [take], f"{f}:10")],
                            [],
                            f"{f}:10",
                        ),
                        mma_ev,
                        full,
                    ],
                    f"{f}:10",
                )
            ],
            [],
            f"{f}:9",
        )
    ]  # fmt: skip

    def give(bar):
        a = arrive(bar, f"{f}:23")
        a["cta"] = c(0)
        return a if bar == "empty" else if_(cmp("eq", rank, c(0)), [a], [], f"{f}:23")

    drain_body = [
        for_(
            "m",
            c(0),
            var("M"),
            [
                wait("full", parity(m), f"{f}:20"),
                tmem(
                    "ld", c(1), [rect("data", False, c(32), 32, c(64), 32)], f"{f}:21"
                ),
                twait(True, f"{f}:22"),
                release(give),
            ],
            f"{f}:19",
        )
    ]
    k = kernel(
        "cluster_pair",
        [role("mma", 1, mma_body), role("drain", 1, drain_body)],
        [("full", 1), ("empty", 2), ("empty1", 1)],
        [
            inp("ordered", M=3, MODE=0),
            inp("last_unwaited", M=3, MODE=1),
            inp("last_unwaited_one_block", M=1, MODE=1),
            inp("leader_only_release", M=2, MODE=2),
        ],
    )
    k["grid"] = [c(2), c(1), c(1)]
    k["cluster"] = [2, 1, 1]
    return k


def ledger_cycle():
    """tests/lean/ledger_cycle (CTA 0's barrier ledger does not converge: the lockstep
    contents of s0 and s2 alternate) with TMEM accesses: role a stores cols [0, 4) of lane
    quarter 0 and waits for it before its second s2 arrive; a new role e waits s2 (parity 0),
    then loads them. Under one round's contents the pair is unordered (F1), under the other
    round's ordered only by the contents (U1): with a ledger that does not converge, F1 is
    not certain and P1-1 is undecided, whichever round the loop stops in."""
    k = json.loads((HERE.parent / "ledger_cycle.kir.json").read_text())
    f = "lc.py"
    then = k["roles"][0]["body"][0]["then"]  # role a, under pid == 0
    at = next(i for i, s in enumerate(then) if s["loc"] == f"{f}:5")
    then[at:at] = [
        tmem("st", c(0), [rect("data", True, c(0), 32, c(0), 4)], f"{f}:40"),
        twait(False, f"{f}:41"),
    ]
    e_body = [
        wait("s2", c(0), f"{f}:51"),
        tmem("ld", c(4), [rect("data", False, c(0), 32, c(0), 4)], f"{f}:52"),
        twait(True, f"{f}:53"),
    ]
    pid0 = cmp("eq", {"e": "pid", "axis": 0, "w": 32}, c(0))
    k["roles"].append(role("e", 1, [if_(pid0, e_body, [], f"{f}:50")]))
    k["kernel"], k["source"] = "ledger_cycle", "tests/lean/p1/ledger_cycle.kir.json"
    k["tmem"] = {"cols": 512, "base": "zero"}
    k["case"]["inputs"] = [i for i in k["case"]["inputs"] if i["params"]["GRID"] == 1]
    return k


def ldst_runs():
    """Window search (TmemReuse.pairs): role e (one warp) loads cols [0, 8) and stores cols
    [16, 24) of its lane quarter in column group 0, waits for the store, arrives `ready`, and
    only then waits for the load; the MMA waits `ready` and writes D cols [0, 32). The load is
    unordered (F1, FAIL), the store ordered. The two are in one column group of one warp, with
    `done` (the next wait of the kind) 4 for the load and 2 for the store: a search whose runs
    mixed ld and st would bound them with a non-monotone predicate and miss the load."""
    f = "ldst_runs.py"
    e_body = [
        tmem("ld", c(1), [rect("data", False, c(32), 32, c(0), 8)], f"{f}:10"),
        tmem("st", c(1), [rect("data", True, c(32), 32, c(16), 8)], f"{f}:11"),
        twait(False, f"{f}:12"),
        arrive("ready", f"{f}:13"),
        twait(True, f"{f}:14"),
    ]
    mma_body = [wait("ready", c(0), f"{f}:20"), mma(0, f"{f}:21", ncols=32)]
    return kernel(
        "ldst_runs",
        [role("e", 1, e_body), role("mma", 1, mma_body)],
        [("ready", 1)],
        [inp("one", M=0, MODE=0)],
    )


def cross_warp_mbar():
    """As cross_warp, with an mbarrier wait of the role (on `go`, which role `other`
    completes) and no bar.sync between warp 0's completed load and warp 4's store: N2 (only
    a bar.sync of the role orders intra-role cross-warp pairs), PASS with a note."""
    f = "cross_warp_mbar.py"
    body = [
        tmem("ld", c(0), [rect("data", False, c(0), 32, c(0), 32)], f"{f}:10"),
        twait(True, f"{f}:11"),
        wait("go", c(0), f"{f}:12"),
        tmem("st", c(4), [rect("data", True, c(0), 32, c(0), 32)], f"{f}:13"),
        twait(False, f"{f}:14"),
    ]
    return kernel(
        "cross_warp_mbar",
        [role("pair", 2, body), role("other", 1, [arrive("go", f"{f}:20")])],
        [("go", 1)],
        [inp("one", M=0, MODE=0)],
    )


def r10_overcount():
    """r10_plain_arrive as the frontend wrote it when R10's conversion came after the
    counting of the role's arrivals (mem._issue_counts): the producer's threads_per_issue
    32 and its all-lanes arrive without n, so each thread-0 arrive counts 32 arrivals and
    `full`'s phase 1 completes at the first one. MODE 0 FAILs (a false FAIL), MODE 1 FAILs
    as in r10_plain_arrive."""
    k = r10_plain_arrive()
    k["kernel"] = k["case"]["name"] = "r10_overcount"
    k["source"] = "tests/lean/p1/r10_overcount.kir.json"
    prod = next(r for r in k["roles"] if r["name"] == "producer")
    prod["threads_per_issue"] = 32
    prod["body"][0].pop("n")  # the all-lanes arrive on `e`
    return k


def sync_cycle():
    """TLX's tlx.async_dot without mBarriers in a loop (kir.md changes 26 and 33): per m-block
    m, the MMA role (one warp) waits for the reader's release (from m = 1), initializes
    `sync`, writes cols [0, 32) with an MMA, commits on `sync`, waits for it (parity 0),
    invalidates it and arrives on `full`; the reader (one warp) waits `full`, loads cols
    [0, 32) of lane quarter 0, waits for the load and releases. Each m-block is a lifetime of
    `sync` of its own (a bar_init after the inval: fresh phases), whose commit the MMA role's
    own wait observes, so the MMA completed before the arrive on `full`. MODE 0 (PASS; before
    change 33 the second bar_init stopped the evaluation, a model limit); 1 without the wait
    on `sync` (FAIL: no landed commit completes the MMA before the reader's load); 2 the
    reader also waits on `sync`: a slot an inval ends that another role uses, a model limit
    (UNDECIDED), with three m-blocks (a second lifetime) and with one (in a P1 KIR)."""
    f = "sync_cycle.py"
    m = var("m")
    mma_body = [
        if_(
            cmp("sge", m, c(1)),
            [wait("released", parity(b("sub", m, c(1))), f"{f}:10")],
            [],
            f"{f}:10",
        ),
        ev("bar_init", f"{f}:11", bar="sync", idx=c(0), count=c(1)),
        mma(0, f"{f}:12", ncols=32),
        commit("sync", f"{f}:13"),
        if_(
            cmp("ne", var("MODE"), c(1)), [wait("sync", c(0), f"{f}:14")], [], f"{f}:14"
        ),
        ev("inval", f"{f}:15", bar="sync", idx=c(0)),
        arrive("full", f"{f}:16"),
    ]
    r_body = [
        wait("full", parity(m), f"{f}:20"),
        if_(mode_is(2), [wait("sync", c(0), f"{f}:21")], [], f"{f}:21"),
        tmem("ld", c(0), [rect("data", False, c(0), 32, c(0), 32)], f"{f}:22"),
        twait(True, f"{f}:23"),
        arrive("released", f"{f}:24"),
    ]
    roles = [
        role("mma", 1, [for_("m", c(0), var("M"), mma_body, f"{f}:9")]),
        role("reader", 1, [for_("m", c(0), var("M"), r_body, f"{f}:19")]),
    ]
    ins = [
        inp("cycle", M=3, MODE=0),
        inp("no_wait", M=3, MODE=1),
        inp("shared", M=3, MODE=2),
        inp("shared_once", M=1, MODE=2),
    ]
    return kernel("sync_cycle", roles, [("sync", 1), ("full", 1), ("released", 1)], ins)


def ticket_tmem(name="ticket_tmem", cluster=False, bar=False):
    """The ticket certificate of a P1 KIR (kir.md change 38): 2 CTAs each take one ticket of
    cnt; the last one loads cols [0, 8) of the S accumulator the MMA role wrote and committed
    on `full`. MODE 0: every CTA's MMA role stops there (certified: the load is ordered in
    whichever CTA is last). MODE 1: in CTA 0 the MMA role copies into cols [0, 4) after its
    commit, which the load then races, only when CTA 0 is last: the representative schedule
    (CTA 1 last) passes, the run with CTA 0 last does not, so no certificate. With `cluster`
    the 2 CTAs form one cluster, and with `bar` the branch also syncs a named barrier of its
    role: a clustered P1 KIR whose outcome branches hold a named barrier gets no certificate
    (TicketInfo.syncFreeOutcomes). Unclustered also MODE 2: each CTA claims cnt a second time (no
    certificate: a claimer claims it twice); MODE 3: CTA 0 compares its ticket with 0, CTA 1
    with 1 (no certificate: two compared values)."""
    f = "tk_p1.py"
    pid0 = cmp("eq", {"e": "pid", "axis": 0, "w": 32}, c(0))
    ld = tmem("ld", c(1), [rect("data", False, c(32), 32, c(0), 8)], f"{f}:21")
    synced = [nbar(1, 32, f"{f}:25")] if bar else []
    bound = {
        "e": "select",
        "c": b("and", mode_is(3), pid0, 1),
        "a": c(0),
        "b": c(1),
        "w": 32,
    }
    rules = (
        []
        if cluster
        else [inp("claims_twice", MODE=2, M=1), inp("two_bounds", MODE=3, M=1)]
    )
    k = kernel(
        name,
        [
            role("m", 1, [mma(0, f"{f}:10", ncols=8), commit("full", f"{f}:11"),
                          if_(b("and", mode_is(1), pid0, 1), [cp(0, f"{f}:12")], [], f"{f}:12")]),
            role("w", 1, [wait("full", c(0), f"{f}:20"),
                          ev("gclaim", f"{f}:22", tensor="cnt", index=c(0), value=c(1), var="t", w=32),
                          if_(cmp("eq", var("t"), bound), [ld, twait(True, f"{f}:23"), *synced], [], f"{f}:24"),
                          if_(mode_is(2), [ev("gclaim", f"{f}:26", tensor="cnt", index=c(0), value=c(1),
                                              var="t2", w=32)], [], f"{f}:26")]),
        ],
        [("full", 1)],
        [inp("ordered", MODE=0, M=1), inp("raced_in_cta0", MODE=1, M=1), *rules],
        tensors=[{"name": "cnt", "kind": "global", "elem_bytes": 4, "shape": [c(1)],
                  "strides": [c(1)], "segments": None, "role": "workspace", "metadata": False,
                  "sync": {"width": 32}}],
    )  # fmt: skip
    k["grid"] = [c(2), c(1), c(1)]
    k["representative"] = ["claims"]
    if cluster:
        k["cluster"] = [2, 1, 1]
    for i in k["case"]["inputs"]:
        i["capacity"] = {"ctas": 2}
    return k


def r10_plain_arrive():
    """R10 (frontend/ptx/tmem.py _r10): thread 0's commits, where the MMA is the elected
    lane's, are plain arrives, each counted once like the commit it was. The producer warp
    arrives on `e` by all 32 lanes, so its threads_per_issue is 1 and that arrive's n is
    32; it stores cols [64, 65), waits for the store and arrives (thread 0) on the count-1
    `full`, then stores the same columns again, waits and arrives on `full` once more. The
    consumer warp 4 (threads_per_issue 32) waits `full` phase 0, loads those columns, waits
    for the load and arrives on `empty`, then waits `full` phase 1 and loads them again.
    MODE 0: the producer's second store waits `empty` phase 0 (ordered: PASS; counting a
    thread-0 arrive as 32 would complete `full`'s phase 1 at the first one, FAIL); MODE 1:
    without that wait (the second store races the first load: FAIL)."""
    f = "r10_plain_arrive.py"
    col = rect("data", True, c(0), 32, c(64), 1)
    prod = [
        ev("arrive", f"{f}:10", bar="e", idx=c(0), n=32),
        mma(256, f"{f}:11"),
        tmem("st", c(0), [col], f"{f}:12"),
        twait(False, f"{f}:13"),
        arrive("full", f"{f}:14"),
        if_(mode_is(0), [wait("empty", c(0), f"{f}:15")], [], f"{f}:15"),
        tmem("st", c(0), [col], f"{f}:16"),
        twait(False, f"{f}:17"),
        arrive("full", f"{f}:18"),
    ]
    load = rect("data", False, c(0), 32, c(64), 1)
    cons = [
        wait("full", c(0), f"{f}:20"),
        tmem("ld", c(4), [load], f"{f}:21"),
        twait(True, f"{f}:22"),
        arrive("empty", f"{f}:23"),
        wait("full", c(1), f"{f}:24"),
        tmem("ld", c(4), [load], f"{f}:25"),
        twait(True, f"{f}:26"),
    ]
    consumer = role("consumer", 1, cons)
    consumer["threads_per_issue"] = 32
    roles = [role("producer", 1, prod), consumer]
    ins = [inp("ordered", M=0, MODE=0), inp("no_wait", M=0, MODE=1)]
    return kernel(
        "r10_plain_arrive", roles, [("full", 1), ("empty", 32), ("e", 32)], ins
    )


def _ticket_p1(name, roles, barriers, inputs, grid, tensors):
    k = kernel(name, roles, barriers, inputs, tensors=tensors)
    k["grid"] = [c(grid), c(1), c(1)]
    k["representative"] = ["claims"]
    for i in k["case"]["inputs"]:
        i["capacity"] = {"ctas": grid}
    return k


def _sync_tensor(name, width=32):
    return {"name": name, "kind": "global", "elem_bytes": width // 8, "shape": [c(1)],
            "strides": [c(1)], "segments": None, "role": "workspace", "metadata": False,
            "sync": {"width": width}}  # fmt: skip


def _pid_in(*ps):
    out = cmp("eq", {"e": "pid", "axis": 0, "w": 32}, c(ps[0]))
    for p in ps[1:]:
        out = b("or", out, cmp("eq", {"e": "pid", "axis": 0, "w": 32}, c(p)), 1)
    return out


def ticket_subsets():
    """The P1 ticket certificate varies every subset of a CTA's words (kir.md change 38): 3
    CTAs; CTA 0 claims cnt1 with CTA 1 and cnt2 with CTA 2. The last claimer of cnt1 copies
    into cols [0, 4) (role w1, tcgen05.cp), the last claimer of cnt2 loads lanes 64..95 of cols
    [0, 4) (role w2): the two race only in a CTA that is last on both words, CTA 0 on a schedule
    where it claims both last. The representative schedule (CTA 1 and CTA 2 last) passes, the
    run where CTA 0 holds both compared values does not: no certificate."""
    f = "tk_sub.py"

    def cl(t, v, loc):
        return ev("gclaim", loc, tensor=t, index=c(0), value=c(1), var=v, w=32)

    cpw = tmem("cp", c(1), [rect("data", True, ALL, 128, c(0), 4)], f"{f}:22")
    ldw = tmem("ld", c(2), [rect("data", False, c(64), 32, c(0), 4)], f"{f}:32")
    return _ticket_p1(
        "ticket_subsets",
        [
            role("m", 1, [mma(0, f"{f}:10", ncols=8), commit("full", f"{f}:11")]),
            role("w1", 1, [wait("full", c(0), f"{f}:20"),
                           if_(_pid_in(0, 1), [cl("cnt1", "t1", f"{f}:21"),
                                               if_(cmp("eq", var("t1"), c(1)), [cpw], [], f"{f}:23")],
                               [], f"{f}:24")]),
            role("w2", 1, [wait("full", c(0), f"{f}:30"),
                           if_(_pid_in(0, 2), [cl("cnt2", "t2", f"{f}:31"),
                                               if_(cmp("eq", var("t2"), c(1)), [ldw, twait(True, f"{f}:33")],
                                                   [], f"{f}:34")],
                               [], f"{f}:35")]),
        ],
        [("full", 1)],
        [inp("pairs", MODE=0, M=1)],
        3,
        [_sync_tensor("cnt1"), _sync_tensor("cnt2")],
    )  # fmt: skip


def ticket_p1_static(name, extra_m, extra_w, branch_extra, tensors, barriers):
    """ticket_tmem's ordered input in a KIR the P1 certificate refuses statically: an mbarrier
    arrive in the outcome branch (ticket_p1_remote: its outcome may reach another CTA's events),
    or a take (ticket_p1_take: CTA 1 waits for a tag CTA 0 stores, so a CTA's trace depends on
    another's)."""
    f = f"{name}.py"
    ld = tmem("ld", c(1), [rect("data", False, c(32), 32, c(0), 8)], f"{f}:21")
    return _ticket_p1(
        name,
        [
            role("m", 1, [mma(0, f"{f}:10", ncols=8), commit("full", f"{f}:11"), *extra_m]),
            role("w", 1, [wait("full", c(0), f"{f}:20"), *extra_w,
                          ev("gclaim", f"{f}:22", tensor="cnt", index=c(0), value=c(1), var="t", w=32),
                          if_(cmp("eq", var("t"), c(1)), [ld, twait(True, f"{f}:23"), *branch_extra],
                              [], f"{f}:24")]),
        ],
        barriers,
        [inp("ordered", MODE=0, M=1)],
        2,
        tensors,
    )  # fmt: skip


def ticket_p1_remote():
    return ticket_p1_static(
        "ticket_p1_remote",
        [],
        [],
        [arrive("done", "ticket_p1_remote.py:25")],
        [_sync_tensor("cnt")],
        [("full", 1), ("done", 1)],
    )


def ticket_p1_take():
    pid0 = cmp("eq", {"e": "pid", "axis": 0, "w": 32}, c(0))
    pid1 = cmp("eq", {"e": "pid", "axis": 0, "w": 32}, c(1))
    put = ev(
        "gsig",
        "ticket_p1_take.py:12",
        tensor="mail",
        index=c(0),
        value=c((1 << 32) | 5, 64),
    )
    get = ev("gwait", "ticket_p1_take.py:21", tensor="mail", index=c(0), target=c(1))
    return ticket_p1_static(
        "ticket_p1_take",
        [if_(pid0, [put], [], "ticket_p1_take.py:12")],
        [if_(pid1, [get], [], "ticket_p1_take.py:21")],
        [],
        [_sync_tensor("cnt"), _sync_tensor("mail", 64)],
        [("full", 1)],
    )


def ticket_take_branch():
    """A take in an outcome branch is refused by the P1 ticket certificate (kir.md change 38):
    3 CTAs; CTA 0 claims cnt1 with CTA 2, CTA 1 claims cnt2 with CTA 2. As the last claimer of
    cnt1, CTA 0 stores value 7 with tag 0 to mail; as the last claimer of cnt2, CTA 1 takes tag 0
    of mail and, on reading 7, loads cols [0, 4) of TMEM, which the MMA role's copy after its
    commit races. The representative schedule (CTA 2 last on both) has no take or store; the
    certificate's runs re-evaluate CTAs 0 and 1 from its (empty) stores, so CTA 1's take reads the
    start value 0 there and never loads, while on a schedule where CTA 0 stores before CTA 1 takes
    it reads 7 and races: no certificate."""
    f = "tk_take.py"

    def cl(t, v, loc):
        return ev("gclaim", loc, tensor=t, index=c(0), value=c(1), var=v, w=32)

    put = ev("gsig", f"{f}:23", tensor="mail", index=c(0), value=c(7, 64))
    get = ev("gwait", f"{f}:33", tensor="mail", index=c(0), target=c(0), var="x", w=32)
    ldw = tmem("ld", c(2), [rect("data", False, c(64), 32, c(0), 4)], f"{f}:35")
    return _ticket_p1(
        "ticket_take_branch",
        [
            role("m", 1, [mma(0, f"{f}:10", ncols=8), commit("full", f"{f}:11"), cp(0, f"{f}:12")]),
            role("w1", 1, [wait("full", c(0), f"{f}:20"),
                           if_(_pid_in(0, 2), [cl("cnt1", "t1", f"{f}:21"),
                                               if_(cmp("eq", var("t1"), c(1)),
                                                   [if_(_pid_in(0), [put], [], f"{f}:22")], [], f"{f}:24")],
                               [], f"{f}:25")]),
            role("w2", 1, [wait("full", c(0), f"{f}:30"),
                           if_(_pid_in(1, 2), [cl("cnt2", "t2", f"{f}:31"),
                                               if_(cmp("eq", var("t2"), c(1)),
                                                   [if_(_pid_in(1), [get,
                                                                     if_(cmp("eq", var("x"), c(7)),
                                                                         [ldw, twait(True, f"{f}:36")], [], f"{f}:34")],
                                                        [], f"{f}:32")], [], f"{f}:37")],
                               [], f"{f}:38")]),
        ],
        [("full", 1)],
        [inp("pairs", MODE=0, M=1)],
        3,
        [_sync_tensor("cnt1"), _sync_tensor("cnt2"), _sync_tensor("mail", 64)],
    )  # fmt: skip


FIXTURES = {
    "s2t_race": lambda: s2t("s2t_race", None),
    "s2t_drain": lambda: s2t("s2t_drain", "fix"),
    "s2t_drain_scale": s2t_drain_scale,
    "drain_before_wait_ld": lambda: s2t("drain_before_wait_ld", "early"),
    "drain_not_waited": lambda: s2t("drain_not_waited", "nowait"),
    "handoff": handoff,
    "handoff_mixed": handoff_mixed,
    "split_drain": split_drain,
    "lockstep_only": lockstep_only,
    "named_bars": named_bars,
    "named_chunks": named_chunks,
    "named_idle": named_idle,
    "same_role": same_role,
    "cross_warp": cross_warp,
    "cross_warp_repeat": cross_warp_repeat,
    "partial_issue": partial_issue,
    "partial_event": partial_event,
    "partial_event_control": partial_event_control,
    "partial_sync": partial_sync,
    "partial_split": partial_split,
    "partial_named": partial_named,
    "stale_handoff": stale_handoff,
    "maybe_arm": maybe_arm,
    "maybe_arm_mixed_cf": lambda: maybe_arm_mixed(False),
    "maybe_arm_mixed_mf": lambda: maybe_arm_mixed(True),
    "ranges": ranges,
    "ranges_relative": ranges_relative,
    "meta_oob_p1": meta_oob,
    "assume_p1": assume_p1,
    "misses_p1": misses_p1,
    "tmem_reuse_tlx": tmem_reuse_tlx,
    "hang_vacuous": hang,
    "cluster_pair": cluster_pair,
    "r10_overcount": r10_overcount,
    "ledger_cycle": ledger_cycle,
    "ldst_runs": ldst_runs,
    "cross_warp_mbar": cross_warp_mbar,
    "sync_cycle": sync_cycle,
    "ticket_tmem": ticket_tmem,
    "r10_plain_arrive": r10_plain_arrive,
    "ticket_tmem_cluster": lambda: ticket_tmem("ticket_tmem_cluster", cluster=True),
    "ticket_tmem_cluster_bar": lambda: ticket_tmem(
        "ticket_tmem_cluster_bar", cluster=True, bar=True
    ),
    "ticket_subsets": ticket_subsets,
    "ticket_p1_remote": ticket_p1_remote,
    "ticket_p1_take": ticket_p1_take,
    "ticket_take_branch": ticket_take_branch,
}


def fixtures():
    return {name: make() for name, make in FIXTURES.items()}


def main():
    write(fixtures())


if __name__ == "__main__":
    main()
