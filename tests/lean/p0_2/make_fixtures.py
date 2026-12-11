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


def kernel(name, roles, barriers, inputs, params=("MODE",), grid=1, cluster=None):
    k = {"kir_version": 1, "kernel": name, "source": f"tests/lean/p0_2/{name}", "ir": "ptx",
         "grid": [c(grid), c(1), c(1)], "params": [{"name": p, "type": "i32"} for p in params],
         "tensors": [], "barriers": [{"name": n, "count": c(k), "num": c(m)} for n, k, m in barriers],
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


def fixtures():
    return {k["kernel"]: k for k in (PHASE_GROUPS, COMMIT_HANDOFF, REMOTE_PHASES)}


def main():
    write(fixtures())


if __name__ == "__main__":
    main()
