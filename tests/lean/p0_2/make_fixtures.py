# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Writes the P0-2 fixtures of tests/lean/p0_2: mbarrier slots whose phases role groups take in
turn (phase-ordered contents, Ledger.lean), with and without the happens-before that keeps each
group's arrivals out of the phase before theirs, with commit and remote arrivals.

    python3 -I tests/lean/p0_2/make_fixtures.py OUT_DIR    (writes OUT_DIR/<fixture>.kir.json)

tests/lean/run_all.sh writes them into $LKV_TEST_OUT/gen/p0_2 and checks them there.
"""

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.dont_write_bytecode = True  # keep the source tree free of __pycache__
sys.path.insert(0, str(HERE.parent))
from kirgen import b, c, cmp, ev, for_, if_, mode_is, role, var, write  # noqa: E402


def kernel(
    name, roles, barriers, inputs, params=("MODE",), grid=1, cluster=None, tensors=()
):
    k = {"kir_version": 1, "kernel": name, "source": f"tests/lean/p0_2/{name}", "ir": "ptx",
         "grid": [c(grid), c(1), c(1)], "params": [{"name": p, "type": "i32"} for p in params],
         "tensors": list(tensors),
         "barriers": [{"name": n, "count": k if isinstance(k, dict) else c(k), "num": c(m)}
                      for n, k, m in barriers],
         "roles": roles, "case": {"name": name, "inputs": inputs}}  # fmt: skip
    if cluster:
        k["cluster"] = [cluster, 1, 1]
    return k


def inp(name, **params):
    return {"name": name, "params": params}


def wait(bar, parity, loc, idx=None):
    return ev("wait", loc, bar=bar, idx=c(0) if idx is None else idx, parity=parity)


def arrive(bar, loc, idx=None, **f):
    return ev("arrive", loc, bar=bar, idx=c(0) if idx is None else idx, **f)


def commit(bar, loc, idx=None):
    return ev("commit_arrive", loc, bar=bar, idx=c(0) if idx is None else idx)


def bit(e):
    return b("and", e, c(1))


def release(commit_modes, bar, loc):
    """A plain arrive, or a commit in the MODEs `commit_modes`."""
    return if_(mode_is(*commit_modes), [commit(bar, loc)], [arrive(bar, loc)], loc)


# phase_groups: the S accumulator of a fused attention kernel, three heads per tile (head g =
# 3i + h of tile i). The LayerNorm groups ln0 and ln1 read the S of heads 0 and 1 of each tile,
# the compute groups compute0 and compute1 that of head 2; each reader releases s_free (count 2),
# then p_ready. proj projects head g's Q into the accumulator after its wait for phase g of
# s_free (the S of head g - 1 read) and commits qacc; the compute groups arrive on q_ready once
# they have read each Q; mma issues head g's S (a commit on s_full[h]), then waits p_ready.
# MODE 0 chained: mma waits q_ready(g) before S(g), so every release follows proj's wait for the
#   phase before it (the waits show the phase complete);
# MODE 1 p_ready_order: mma waits only p_ready(g - 1) before S(g): the releases that precede the
#   p_ready arrivals in program order show the phase complete (the arrivals);
# MODE 2 unchained: mma waits for nothing, so ln0 may release heads 0 and 1 before ln1 releases
#   head 0;
# MODE 3 commit_groups: chained, the compute groups release s_free with a commit;
# MODE 4 commit_order: commit releases and the p_ready order only: a commit's arrival may land
#   after the next head's releases.
HEAD = b("add", b("mul", c(3), var("i")), var("h"))
COMPUTE = [for_("i", c(0), var("T"), [
    for_("h", c(0), c(3), [wait("qacc", bit(HEAD), "attn.py:10"), arrive("q_ready", "attn.py:11")],
         "attn.py:9"),
    wait("s_full", bit(var("i")), "attn.py:12", idx=c(2)),
    release((3, 4), "s_free", "attn.py:13"),
    arrive("p_ready", "attn.py:14"),
], "attn.py:8")]  # fmt: skip
LN = [for_("i", c(0), var("T"), [for_("h", c(0), c(2), [
    wait("s_full", bit(var("i")), "attn.py:20", idx=var("h")),
    arrive("s_free", "attn.py:21"),
    arrive("p_ready", "attn.py:22"),
], "attn.py:19")], "attn.py:18")]  # fmt: skip
PROJ = [for_("i", c(0), var("T"), [for_("h", c(0), c(3), [
    wait("s_free", bit(b("add", HEAD, c(1))), "attn.py:30"),
    commit("qacc", "attn.py:31"),
], "attn.py:29")], "attn.py:28")]  # fmt: skip
MMA = [for_("i", c(0), var("T"), [for_("h", c(0), c(3), [
    if_(mode_is(0, 3), [wait("q_ready", bit(HEAD), "attn.py:40")], [], "attn.py:40"),
    commit("s_full", "attn.py:41", idx=var("h")),
    if_(cmp("ne", var("MODE"), c(2)), [wait("p_ready", bit(HEAD), "attn.py:42")], [], "attn.py:42"),
], "attn.py:39")], "attn.py:38")]  # fmt: skip
PHASE_GROUPS = kernel(
    "phase_groups",
    [role("compute0", 4, COMPUTE), role("compute1", 4, COMPUTE), role("ln0", 4, LN),
     role("ln1", 4, LN), role("proj", 1, PROJ), role("mma", 1, MMA)],
    [("s_full", 1, 3), ("s_free", 2, 1), ("p_ready", 2, 1), ("q_ready", 2, 1), ("qacc", 1, 1)],
    [inp(n, MODE=m, T=2) for n, m in [("chained", 0), ("p_ready_order", 1), ("unchained", 2),
                                       ("commit_groups", 3), ("commit_order", 4)]],
    params=("MODE", "T"),
)  # fmt: skip

# commit_handoff: role a releases phase 1 of x, then hands over to role b through h; b releases
# phase 2. A plain arrival lands at its event, before b's (MODE 0 plain); a commit (MODE 1) lands
# some time after its event, so b's arrival may complete phase 1: only an event order puts a's
# release first, which is neither sequential nor phase-ordered contents.
COMMIT_HANDOFF = kernel(
    "commit_handoff",
    [role("waiter", 1, [for_("k", c(0), c(2), [wait("x", bit(var("k")), "handoff.py:5")],
                             "handoff.py:4")]),
     role("a", 1, [release((1,), "x", "handoff.py:10"), arrive("h", "handoff.py:11")]),
     role("b", 1, [wait("h", c(0), "handoff.py:20"), arrive("x", "handoff.py:21")])],
    [("x", 1, 1), ("h", 1, 1)],
    [inp("plain", MODE=0), inp("commit", MODE=1)],
)  # fmt: skip

# remote_phases: slot x (count 2) of each CTA of a pair. Phase 1 from g1 and g2, phase 2 from a
# relay (2 arrivals) that waits on go, which the waiter arrives on after phase 1; phase 3 from
# g1 and g2 again after their wait on h, which the relay arrives on after x. MODE 0 local: every
# arrival on the own CTA's slots, so the arrivals before g1's and g2's second releases show
# phase 2 complete; MODE 1 remote: the waiter's go and the relay's x and h arrivals go to the
# other CTA, and a remote arrival travels: its event shows nothing about when it lands.
RANK = b("urem", {"e": "pid", "axis": 0, "w": 32}, c(2))
PEER = {"e": "select", "c": mode_is(1), "a": b("sub", c(1), RANK), "b": RANK, "w": 32}
GROUP = [
    arrive("x", "remote.py:20"),
    wait("h", c(0), "remote.py:21"),
    arrive("x", "remote.py:22"),
]
REMOTE_PHASES = kernel(
    "remote_phases",
    [role("waiter", 1, [wait("x", c(0), "remote.py:5"), arrive("go", "remote.py:6", cta=PEER),
                        wait("x", c(1), "remote.py:7"), wait("x", c(0), "remote.py:8")]),
     role("relay", 1, [wait("go", c(0), "remote.py:10"), arrive("x", "remote.py:11", cta=PEER, n=2),
                       arrive("h", "remote.py:12", cta=PEER)]),
     role("g1", 1, GROUP), role("g2", 1, GROUP)],
    [("x", 2, 1), ("go", 1, 1), ("h", 1, 1)],
    [inp("local", MODE=0), inp("remote", MODE=1)],
    grid=2,
    cluster=2,
)  # fmt: skip

# pair_release: a cta_group::2 pipeline, one stage, four units. Each CTA's producer waits its
# empty slot, then loads half of the unit's operands onto the pair leader's full slot (the
# leader's producer arms it with the bytes of both halves); the leader's MMA waits full and
# releases both CTAs' empty slots with a multicast commit (even units) or commits mmad, after
# which each CTA's bias role releases its own empty slot (odd units). The peer CTA's empty
# phases are shown complete only through the peer's landings on the leader's full slot: the MMA's
# wait there returned after them. MODE 0 wait_then_load: PASS; MODE 1 load_then_wait: the
# peer loads a unit before waiting for its stage, so the MMA's commit may land in the peer's
# empty slot before the peer's bias releases the unit before (FAIL; the landings' phases are
# not decided, P0-4 UNDECIDED).
UNIT = var("u")
PEER_FIRST = b("and", cmp("eq", RANK, c(1)), mode_is(1), 1)
A = {"name": "a", "kind": "desc", "elem_bytes": 2, "shape": [c(128)], "strides": [c(1)],
     "segments": None, "role": "input", "metadata": False, "box": [64]}  # fmt: skip
LOAD = ev("tma_load", "pair.py:12", desc="a", coords=[b("mul", RANK, c(64))], bar="full", idx=c(0),
          leader=True)  # fmt: skip
PAIR_RELEASE = kernel(
    "pair_release",
    [role("producer", 1, [for_("u", c(0), c(4), [
        if_(PEER_FIRST, [LOAD], [], "pair.py:9"),
        wait("empty", b("xor", bit(UNIT), c(1)), "pair.py:10"),
        if_(cmp("eq", RANK, c(0)), [ev("expect_tx", "pair.py:11", bar="full", idx=c(0), bytes=c(256)),
                                    arrive("full", "pair.py:11")], [], "pair.py:11"),
        if_(PEER_FIRST, [], [LOAD], "pair.py:12"),
     ], "pair.py:8")]),
     role("mma", 1, [if_(cmp("eq", RANK, c(0)), [for_("u", c(0), c(4), [
        wait("full", bit(UNIT), "pair.py:20"),
        if_(cmp("eq", bit(UNIT), c(0)),
            [ev("commit_arrive", "pair.py:21", bar="empty", idx=c(0), cta_mask=c(3))],
            [ev("commit_arrive", "pair.py:22", bar="mmad", idx=c(0), cta_mask=c(3))], "pair.py:21"),
     ], "pair.py:19")], [], "pair.py:19")]),
     role("bias", 1, [for_("k", c(0), c(2), [
        wait("mmad", bit(var("k")), "pair.py:30"),
        arrive("empty", "pair.py:31"),
     ], "pair.py:29")])],
    [("full", 1, 1), ("empty", 1, 1), ("mmad", 1, 1)],
    [inp("wait_then_load", MODE=0), inp("load_then_wait", MODE=1)],
    grid=2,
    cluster=2,
    tensors=[A],
)  # fmt: skip


# unproven_landing: slot e (count 1) released first by r, then by w after its wait on f, whose
# one phase w arms for one load of 128 bytes. The lander l2 loads onto f after its wait for
# phase 1 of e. MODE 0 one_lander: f's phase needs l2's landing, so w's release follows phase 1
# of e (PASS); MODE 1 two_landers: l1 also loads onto f, without waiting, so f receives twice
# the bytes w expects (P0-4 FAIL), no landing's phase is proved, and f may complete with l1's
# bytes alone: w's release may then complete phase 1 of e before r's (FAIL).
LANDING = ev("tma_load", "landing.py:20", desc="a", coords=[c(0)], bar="f", idx=c(0))
UNPROVEN_LANDING = kernel(
    "unproven_landing",
    [role("w", 1, [ev("expect_tx", "landing.py:5", bar="f", idx=c(0), bytes=c(128)),
                   arrive("f", "landing.py:5"), wait("f", c(0), "landing.py:6"),
                   arrive("e", "landing.py:7")]),
     role("r", 1, [arrive("e", "landing.py:10")]),
     role("l1", 1, [if_(mode_is(1), [LANDING], [], "landing.py:15")]),
     role("l2", 1, [wait("e", c(0), "landing.py:19"), LANDING]),
     role("x", 1, [wait("e", c(0), "landing.py:25"), wait("e", c(1), "landing.py:26")])],
    [("f", 1, 1), ("e", 1, 1)],
    [inp("one_lander", MODE=0), inp("two_landers", MODE=1)],
    tensors=[A],
)  # fmt: skip


# remote_skip: slot x (count 1) of each CTA of a pair. The waiter waits phase 1, then h (which
# the producer arrives on after its second arrival on x), then x with the same parity again: a
# skip to phase 3 if phase 2 surely completed before it, that is, if the producer's two arrivals
# landed. MODE 0 local: the producer serves its own CTA, its arrivals land at their events (PASS);
# MODE 1 remote: it serves the other CTA, and a remote arrival travels, so h's completion shows
# nothing about its arrivals on x: the wait returns at once or waits for phase 3, depending on
# timing (stale, P0-4 FAIL).
OWN_OR_PEER = PEER  # the own CTA's rank in MODE 0, the other's in MODE 1
REMOTE_SKIP = kernel(
    "remote_skip",
    [role("waiter", 1, [wait("x", c(0), "skip.py:5"), wait("h", c(0), "skip.py:6"),
                        wait("x", c(0), "skip.py:7")]),
     role("producer", 1, [arrive("x", "skip.py:10", cta=OWN_OR_PEER),
                          arrive("x", "skip.py:11", cta=OWN_OR_PEER),
                          arrive("h", "skip.py:12", cta=OWN_OR_PEER),
                          arrive("x", "skip.py:13", cta=OWN_OR_PEER)])],
    [("x", 1, 1), ("h", 1, 1)],
    [inp("local", MODE=0), inp("remote", MODE=1)],
    grid=2,
    cluster=2,
)  # fmt: skip

# remote_init: slot x (count 2) of each CTA of a pair, waited for 3 phases. The init role makes
# phase 1 (2 arrivals at once), then arrives on h; r1 and r2 wait h, then release phases 2 and 3,
# one arrival each (an initialization arrival, then shares 1 + 1). MODE 0 local: the init role
# serves its own CTA, so its arrivals land before r1's and r2's (PASS); MODE 1 remote: it serves
# the other CTA, and a remote arrival travels, so r1 and r2 may complete phase 1 before it lands
# (FAIL); MODE 2 remote_commits: as remote, r2 releasing with commits (the slot completes by more
# than arrivals: only the init role's own arrivals can show phase 1 alone, and they travel: FAIL);
# MODE 3 local_commits: local with r2's commits (PASS).
INIT_CTA = {
    "e": "select",
    "c": mode_is(1, 2),
    "a": b("sub", c(1), RANK),
    "b": RANK,
    "w": 32,
}
R2_RELEASE = if_(
    mode_is(2, 3),
    [commit("x", "init.py:31")],
    [arrive("x", "init.py:31")],
    "init.py:31",
)
REMOTE_INIT = kernel(
    "remote_init",
    [role("waiter", 1, [wait("x", c(0), "init.py:5"), wait("x", c(1), "init.py:6"),
                        wait("x", c(0), "init.py:7")]),
     role("init", 1, [arrive("x", "init.py:10", n=2, cta=INIT_CTA), arrive("h", "init.py:11", cta=INIT_CTA)]),
     role("r1", 1, [wait("h", c(0), "init.py:20"),
                    for_("k", c(0), c(2), [arrive("x", "init.py:21")], "init.py:21")]),
     role("r2", 1, [wait("h", c(0), "init.py:30"), for_("k", c(0), c(2), [R2_RELEASE], "init.py:31")])],
    [("x", 2, 1), ("h", 1, 1)],
    [inp("local", MODE=0), inp("remote", MODE=1), inp("remote_commits", MODE=2),
     inp("local_commits", MODE=3)],
    grid=2,
    cluster=2,
)  # fmt: skip


# cta_counts (kir.md change 49): slot full's count reads the CTA's program id, as CuTe's 2-CTA
# GEMM initializes its pipeline barriers (`(2 * (pid.x & 1)) ^ 130` there): here (2 * (pid.x &
# 1)) ^ 128, 128 in CTA 0 and 130 in CTA 1, each CTA's own (role p's bar_init gives the same
# count). p arrives K times per round for two rounds, q waits for phases 1 and 2. MODE 0
# own_counts: K is the CTA's count (PASS); MODE 1 count_mismatch: K = 127, short of both counts
# (q's first wait never returns: FAIL); MODE 2 uniform_arrivals: K = 128, CTA 1's count is 130
# (its q hangs: FAIL; with CTA 0's count in both CTAs it would pass).
PID_X = {"e": "pid", "axis": 0, "w": 32}
CTA_COUNT = b("xor", b("mul", c(2), bit(PID_X)), c(128))
ARRIVALS = {"e": "select", "c": mode_is(0), "a": CTA_COUNT, "w": 32,
            "b": {"e": "select", "c": mode_is(1), "a": c(127), "b": c(128), "w": 32}}  # fmt: skip
CTA_COUNTS = kernel(
    "cta_counts",
    [role("p", 1, [ev("bar_init", "cc.py:10", bar="full", idx=c(0), count=CTA_COUNT),
                   arrive("go", "cc.py:11"),
                   for_("r", c(0), c(2), [for_("k", c(0), ARRIVALS, [arrive("full", "cc.py:12")],
                                                "cc.py:12")], "cc.py:12")]),
     role("q", 1, [wait("go", c(0), "cc.py:20"),
                   for_("r", c(0), c(2), [wait("full", bit(var("r")), "cc.py:21")], "cc.py:21")])],
    [("full", CTA_COUNT, 1), ("go", 1, 1)],
    [inp("own_counts", MODE=0), inp("count_mismatch", MODE=1), inp("uniform_arrivals", MODE=2)],
    grid=2,
)  # fmt: skip


# cta_counts_decl: cta_counts with no bar_init (the declaration initializes full, as in a KIR
# whose kernel initializes no mbarrier): own_counts PASS, uniform_arrivals FAIL (CTA 1's q hangs;
# with CTA 0's count in both CTAs it would pass, and no bar_init's count would tell).
CTA_COUNTS_DECL = {**CTA_COUNTS, "kernel": "cta_counts_decl", "source": "tests/lean/p0_2/cta_counts_decl",
                   "roles": [{**CTA_COUNTS["roles"][0], "body": CTA_COUNTS["roles"][0]["body"][1:]},
                             CTA_COUNTS["roles"][1]],
                   "case": {"name": "cta_counts_decl", "inputs": [inp("own_counts", MODE=0),
                                                                   inp("uniform_arrivals", MODE=2)]}}  # fmt: skip


# cta_counts_tx (change 49, P0-4): slot t's count is 1 + (pid.x & 1), 1 in CTA 0 and 2 in CTA 1.
# Role p arms t for its phase and then, once per arrival the CTA's count needs, loads 128 bytes
# onto it and arrives; q waits for phase 1. MODE 0 balanced: p arms 128 bytes per arrival, its
# landings (PASS); MODE 1 over_armed: p arms 256 bytes in both CTAs, so CTA 0's phase expects
# 256 bytes and receives 128 (FAIL).
TX_C = b("add", c(1), bit(PID_X))
TX_LOAD = ev("tma_load", "tx.py:12", desc="a", coords=[c(0)], bar="t", idx=c(0))
CTA_COUNTS_TX = kernel(
    "cta_counts_tx",
    [role("p", 1, [ev("expect_tx", "tx.py:10", bar="t", idx=c(0),
                      bytes={"e": "select", "c": mode_is(0), "a": b("mul", c(128), TX_C), "b": c(256), "w": 32}),
                   for_("k", c(0), TX_C, [TX_LOAD, arrive("t", "tx.py:13")], "tx.py:11")]),
     role("q", 1, [wait("t", c(0), "tx.py:20")])],
    [("t", TX_C, 1)],
    [inp("balanced", MODE=0), inp("over_armed", MODE=1)],
    grid=2,
    tensors=[A],
)  # fmt: skip


def fixtures():
    fixtures = (
        PHASE_GROUPS,
        COMMIT_HANDOFF,
        REMOTE_PHASES,
        PAIR_RELEASE,
        UNPROVEN_LANDING,
        REMOTE_SKIP,
        REMOTE_INIT,
        CTA_COUNTS,
        CTA_COUNTS_DECL,
        CTA_COUNTS_TX,
    )
    return {k["kernel"]: k for k in fixtures}


def main():
    write(fixtures())


if __name__ == "__main__":
    main()
