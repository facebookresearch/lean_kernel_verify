# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Writes the counter fixtures of tests/lean/counters (kir.md change 35): a pair of CTAs of a
cluster whose rank 0 adds to a counter word in rank 1's shared memory once per tile and whose
rank 1 spins on it until it passes the tiles done (CuTe's `while ld.acquire(counter) <= done`).

    python3 -I tests/lean/counters/make_fixtures.py OUT_DIR    (writes OUT_DIR/<fixture>.kir.json)

tests/lean/run_all.sh writes them into $LKV_TEST_OUT/gen/counters and checks them there.
"""

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.dont_write_bytecode = True  # keep the source tree free of __pycache__
sys.path.insert(0, str(HERE.parent))
from kirgen import b, c, cmp, ev, for_, if_, role, var, write  # noqa: E402

# MODE of fixture `pair`: 0 one add per tile (PASS), 1 one add missing (a hang), 2 one add
# too many (a note), 3 rank 0 adds before the cluster barrier (not after the zeroing), 4 no
# zeroing, 5 the last two tiles signalled by one add of 2 (CuTe's _pair_signal_n: PASS), 6 rank
# 0 adds only after an ack rank 1 sends after its spin (a cycle), 7 one add of 2^31 (the signed
# test may wrap), 8 unsigned `<` tests (PASS), 9 rank 1 zeroes its word again after its spins
# (a reset the model does not follow)
CB = "cluster_barrier"


def pid():
    return {"e": "pid", "axis": 0, "w": 32}


def mode_is(k):
    return cmp("eq", var("MODE"), c(k))


def rank_is(r):
    return cmp("eq", b("urem", pid(), c(2)), c(r))


def iff(cond, then, els=None, loc="ctr.py:1"):
    return if_(cond, then, els or [], loc)


def cluster_sync(loc):
    """barrier.cluster.arrive + wait of a one-warp role (cluster.py: every warp arrives on rank
    0's slot, count 128 = 2 CTAs x 2 roles x 32 threads)."""
    return [ev("arrive", loc, bar=CB, idx=c(0), n=32, cta=c(0)),
            ev("wait", loc, bar=CB, idx=c(0), parity=c(0), cta=c(0))]  # fmt: skip


def add(n, loc, cta=1):
    return ev(
        "ctr_add", loc, ctr="dq", n=n if isinstance(n, dict) else c(n), cta=c(cta)
    )


def spin(bound, loc, cmp_="sle"):
    return ev("ctr_wait", loc, ctr="dq", cmp=cmp_, bound=bound)


TILES = var("T")
INIT = role("init", 1, [iff(mode_is(4), [], [ev("ctr_init", "ctr.py:10", ctr="dq")])]
            + cluster_sync("ctr.py:11"))  # fmt: skip
# rank 0: one add per tile (MODE 1: one fewer, 2: one more, 5: the last two by one add, 7: one
# add of 2^31); rank 1: per tile t a spin while word <= t (8: while word < t + 1, unsigned)
adds = for_("t", c(0), TILES, [
    iff(mode_is(5),
        [iff(cmp("eq", var("t"), b("sub", TILES, c(1))), [add(2, "ctr.py:25")],
             [iff(cmp("slt", var("t"), b("sub", TILES, c(2))), [add(1, "ctr.py:26")])])],
        [iff(b("and", mode_is(1), cmp("eq", var("t"), c(0)), 1), [], [add(1, "ctr.py:21")])]),
], "ctr.py:20")  # fmt: skip
spins = for_("t", c(0), TILES, [
    iff(mode_is(8), [spin(b("add", var("t"), c(1)), "ctr.py:31", "ult")],
        [spin(var("t"), "ctr.py:30")]),
], "ctr.py:29")  # fmt: skip
RED = role("red", 1, [
    iff(mode_is(3), [iff(rank_is(0), [add(1, "ctr.py:19")])]),
    *cluster_sync("ctr.py:18"),
    iff(rank_is(0), [
        iff(mode_is(6), [ev("wait", "ctr.py:22", bar="ack", idx=c(0), parity=c(0))]),
        iff(mode_is(7), [add(1 << 31, "ctr.py:23")], [adds]),
        iff(mode_is(2), [add(1, "ctr.py:24")]),
    ], [
        spins,
        iff(mode_is(6), [ev("arrive", "ctr.py:32", bar="ack", idx=c(0), cta=c(0))]),
        iff(mode_is(9), [ev("ctr_init", "ctr.py:33", ctr="dq")]),
    ]),
])  # fmt: skip


def inp(name, mode, tiles=3):
    return {"name": name, "params": {"MODE": mode, "T": tiles}}


FIX = {
    "pair": {
        "kir_version": 1, "kernel": "pair", "source": "tests/lean/counters/pair", "ir": "ptx",
        "grid": [c(2), c(1), c(1)], "cluster": [2, 1, 1],
        "params": [{"name": "MODE", "type": "i32"}, {"name": "T", "type": "i32"}],
        "tensors": [],
        "barriers": [{"name": CB, "count": c(128), "num": c(1)},
                     {"name": "ack", "count": c(1), "num": c(1)}],
        "counters": ["dq"],
        "roles": [INIT, RED],
        "case": {"name": "pair", "inputs": [
            inp("ok", 0), inp("missing_signal", 1), inp("extra_signal", 2),
            inp("add_before_zero", 3), inp("never_zeroed", 4), inp("signal_n", 5),
            inp("cycle", 6, tiles=1), inp("wrap", 7), inp("unsigned_lt", 8),
            inp("no_tiles", 0, tiles=0), inp("reset", 9)]},
    },
}  # fmt: skip


def fixtures() -> dict:
    return FIX


if __name__ == "__main__":
    write(fixtures())
