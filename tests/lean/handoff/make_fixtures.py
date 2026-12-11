# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Writes the handoff fixtures of tests/lean/handoff (kir.md changes 17, 22, 28, 32): chained
handoffs (a role reads a channel and puts another; its putters run first whatever the role
order), a role that reads its own channel (after its arrive, before its next put), roles
that read each other's channels (a cycle: a limit), reads the barrier ledgers show where
the pairing does not (a barrier several role groups arrive on), and a read after a later wait
on another barrier (the record of the most recent wait that has one).

    python3 -I tests/lean/handoff/make_fixtures.py OUT_DIR    (writes OUT_DIR/<fixture>.kir.json)

tests/lean/run_all.sh writes them into $LKV_TEST_OUT/gen/handoff and checks them there.
"""

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.dont_write_bytecode = True  # keep the source tree free of __pycache__
sys.path.insert(0, str(HERE.parent))
from kirgen import b, c, cmp, ev, for_, if_, role, var, write  # noqa: E402


def put(chan, value, loc):
    return ev("handoff_put", loc, chan=chan, value=value)


def get(chan, var_, loc):
    return ev("handoff_get", loc, chan=chan, var=var_)


def init(bar, count, loc):
    return ev("bar_init", loc, bar=bar, idx=c(0), count=c(count))


def arrive(bar, loc):
    return ev("arrive", loc, bar=bar, idx=c(0), n=1)


def wait(bar, parity, loc):
    return ev("wait", loc, bar=bar, idx=c(0), parity=parity)


def odd(v):
    return b("and", var(v), c(1))


def gstore(t, off, loc):
    return ev("gstore", loc, tensor=t, offsets={"t": "splat", "a": off, "shape": [1], "w": 32},
              mask=None)  # fmt: skip


def kernel(name, params, barriers, roles, inputs):
    return {"kir_version": 1, "kernel": name, "source": f"tests/lean/handoff/{name}", "ir": "ptx",
            "grid": [c(1), c(1), c(1)], "params": [{"name": p, "type": "i32"} for p in params],
            "tensors": [{"name": "x", "kind": "global", "elem_bytes": 4, "shape": [c(16)],
                         "strides": [c(1)], "segments": None, "role": "workspace",
                         "metadata": False}],
            "barriers": [{"name": n, "count": c(k), "num": c(1)} for n, k in barriers],
            "roles": roles, "case": {"name": f"handoff/{name}", "inputs": inputs}}  # fmt: skip


def inp(name, **params):
    return {"name": name, "params": params, "intended_writes": {}}


def mode(k):
    return cmp("eq", var("MODE"), c(k))


FIX = {}

# A chain: prod puts A (t + 1, or t + 8: oob), mid reads A after its wait on full_a and puts
# B = 2 A, sink reads B and stores to x at it. mid comes before prod in the role order: Lean
# runs prod first, so mid's reads have prod's records, and sink's values are mid's (oob: P0-1).
FIX["chain"] = kernel(
    "chain", ["N", "MODE"], [("full_a", 1), ("empty_a", 1), ("full_b", 1), ("empty_b", 1)],
    [role("default", 1, [init("full_a", 1, "ch.py:1"), init("empty_a", 1, "ch.py:2"),
                         init("full_b", 1, "ch.py:3"), init("empty_b", 1, "ch.py:4")]),
     role("mid", 1, [for_("t", c(0), var("N"), [
         wait("full_a", odd("t"), "ch.py:20"),
         get("A", "v", "ch.py:21"),
         put("B", b("mul", var("v"), c(2)), "ch.py:22"),
         arrive("full_b", "ch.py:23"),
         arrive("empty_a", "ch.py:24"),
         wait("empty_b", odd("t"), "ch.py:25")], "ch.py:19")]),
     role("prod", 1, [for_("t", c(0), var("N"), [
         put("A", b("add", var("t"), {"e": "select", "c": mode(1), "a": c(8), "b": c(1), "w": 32}),
             "ch.py:11"),
         arrive("full_a", "ch.py:12"),
         wait("empty_a", odd("t"), "ch.py:13")], "ch.py:10")]),
     role("sink", 1, [for_("t", c(0), var("N"), [
         wait("full_b", odd("t"), "ch.py:30"),
         get("B", "w", "ch.py:31"),
         gstore("x", var("w"), "ch.py:32"),
         arrive("empty_b", "ch.py:33")], "ch.py:29")])],
    [inp("ordered", N=4, MODE=0), inp("value_oob", N=4, MODE=1)],
)  # fmt: skip

# A role that reads its own channel: sched puts C, arrives on full (count 1, its own arrive
# completes the phase), waits on it and reads C, as cons does; cons releases empty, which sched
# waits on before its next put. own_after_put: sched puts C again before its own read, which
# reads the value of its arrive, no longer the channel's: a limit (cons does not read C there,
# so only that read is not shown).
FIX["own"] = kernel(
    "own", ["N", "MODE"], [("full", 1), ("empty", 1)],
    [role("default", 1, [init("full", 1, "ow.py:1"), init("empty", 1, "ow.py:2")]),
     role("sched", 1, [for_("t", c(0), var("N"), [
         put("C", b("add", var("t"), c(1)), "ow.py:11"),
         arrive("full", "ow.py:12"),
         wait("full", odd("t"), "ow.py:13"),
         if_(mode(1), [put("C", c(15), "ow.py:14")], [], "ow.py:14"),
         get("C", "s", "ow.py:15"),
         gstore("x", var("s"), "ow.py:16"),
         wait("empty", odd("t"), "ow.py:17")], "ow.py:10")]),
     role("cons", 1, [for_("t", c(0), var("N"), [
         wait("full", odd("t"), "ow.py:20"),
         if_(mode(0), [get("C", "v", "ow.py:21"), gstore("x", var("v"), "ow.py:22")], [],
             "ow.py:21"),
         arrive("empty", "ow.py:23")], "ow.py:19")])],
    [inp("own", N=4, MODE=0), inp("own_after_put", N=4, MODE=1)],
)  # fmt: skip

# Reads the pairing does not show, shown by the barrier ledgers (KIR change 32): sched puts C
# and reads it back like r1 and r2, and all three release empty (count 3: three role groups
# arrive on it, so no wait on it pairs), which sched waits on before its next put; each phase
# of empty needs r1's and r2's arrives after their reads (ordered). early: r1 releases empty
# before its read, so sched's next put may overwrite C first: a limit.
FIX["multi"] = kernel(
    "multi", ["N", "MODE"], [("full", 1), ("empty", 3)],
    [role("default", 1, [init("full", 1, "mu.py:1"), init("empty", 3, "mu.py:2")]),
     role("sched", 1, [for_("t", c(0), var("N"), [
         wait("empty", b("xor", odd("t"), c(1)), "mu.py:10"),
         put("C", b("add", var("t"), c(1)), "mu.py:11"),
         arrive("full", "mu.py:12"),
         wait("full", odd("t"), "mu.py:13"),
         get("C", "s", "mu.py:14"),
         arrive("empty", "mu.py:15")], "mu.py:9")]),
     role("r1", 1, [for_("t", c(0), var("N"), [
         wait("full", odd("t"), "mu.py:20"),
         if_(mode(1), [arrive("empty", "mu.py:21")], [], "mu.py:21"),
         get("C", "v", "mu.py:22"),
         gstore("x", var("v"), "mu.py:23"),
         if_(mode(0), [arrive("empty", "mu.py:24")], [], "mu.py:24")], "mu.py:19")]),
     role("r2", 1, [for_("t", c(0), var("N"), [
         wait("full", odd("t"), "mu.py:30"),
         get("C", "w", "mu.py:31"),
         arrive("empty", "mu.py:32")], "mu.py:29")])],
    [inp("ordered", N=4, MODE=0), inp("early", N=4, MODE=1)],
)  # fmt: skip

# A read after a later wait on another barrier (KIR change 32): the reader waits on full, then
# on tick's barrier `other`, then reads A: the read takes the record of its most recent wait
# that has one (full's), not its last wait's (later). unordered: prod puts again without
# waiting for the reader's release: a limit.
FIX["later"] = kernel(
    "later", ["N", "MODE"], [("full", 1), ("empty", 1), ("other", 1)],
    [role("default", 1, [init("full", 1, "la.py:1"), init("empty", 1, "la.py:2"),
                         init("other", 1, "la.py:3")]),
     role("prod", 1, [for_("t", c(0), var("N"), [
         put("A", b("add", var("t"), c(1)), "la.py:11"),
         arrive("full", "la.py:12"),
         if_(mode(0), [wait("empty", odd("t"), "la.py:13")], [], "la.py:13")], "la.py:10")]),
     role("tick", 1, [for_("t", c(0), var("N"), [arrive("other", "la.py:20")], "la.py:19")]),
     role("reader", 1, [for_("t", c(0), var("N"), [
         wait("full", odd("t"), "la.py:30"),
         wait("other", odd("t"), "la.py:31"),
         get("A", "v", "la.py:32"),
         gstore("x", var("v"), "la.py:33"),
         arrive("empty", "la.py:34")], "la.py:29")])],
    [inp("later", N=4, MODE=0), inp("unordered", N=4, MODE=1)],
)  # fmt: skip

# r1 puts A and reads B, r2 puts B and reads A: neither can run first (a limit).
FIX["cycle"] = kernel(
    "cycle", [], [("fa", 1), ("fb", 1)],
    [role("default", 1, [init("fa", 1, "cy.py:1"), init("fb", 1, "cy.py:2")]),
     role("r1", 1, [put("A", c(1), "cy.py:10"), arrive("fa", "cy.py:11"),
                    wait("fb", c(0), "cy.py:12"), get("B", "v", "cy.py:13"),
                    gstore("x", var("v"), "cy.py:14")]),
     role("r2", 1, [put("B", c(2), "cy.py:20"), arrive("fb", "cy.py:21"),
                    wait("fa", c(0), "cy.py:22"), get("A", "w", "cy.py:23"),
                    gstore("x", var("w"), "cy.py:24")])],
    [inp("cycle")],
)  # fmt: skip


def fixtures():
    return FIX


def main():
    write(fixtures())


if __name__ == "__main__":
    main()
