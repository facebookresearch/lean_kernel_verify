# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Writes the handoff fixtures of tests/lean/handoff (kir.md changes 17, 22, 28, 32, 36): chained
handoffs (a role reads a channel and puts another; its putters run first whatever the role
order), a role that reads its own channel (after its arrive, before its next put), roles
that read each other's channels (a cycle: a limit), reads the barrier ledgers show where
the pairing does not (a barrier several role groups arrive on), a read after a later wait
on another barrier (the record of the most recent wait that has one), and asynchronous puts
into the CTAs of a cluster (st.async), also into a ring whose elements share one slot.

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


# A putter that stops at a certain out-of-bounds read: prod loads m[i] (4 elements; i = 4 with
# MODE 1, 0 otherwise) before its put of A, then arrives; cons reads A after its wait and
# stores x at it. MODE 1: prod stops at the read, so cons's read has no record (a limit), but
# the read is certain (prod bound only values the input fixes): P0-1 FAIL, the other specs
# undecided. putter_oob_get: prod first reads B, which feed puts (a value of another role), and
# loads m[4 + B - B]: the same read, no longer certain (a limit, every spec undecided).
def putter_oob(name, oob, imported):
    i = (
        {"e": "select", "c": mode(1), "a": c(4), "b": c(0), "w": 32}
        if not imported
        else b("add", c(4), b("sub", var("z"), var("z")))
    )
    feed = [role("feed", 1, [put("B", c(3), "po.py:2"), arrive("full_b", "po.py:3")])]
    first = (
        [wait("full_b", c(0), "po.py:9"), get("B", "z", "po.py:9")] if imported else []
    )
    k = kernel(
        name, ["MODE"], [("full", 1), ("full_b", 1)],
        [*(feed if imported else []),
         role("prod", 1, [*first,
                          {"op": "let", "var": "y", "expr": {"e": "load", "tensor": "m", "index": [i], "w": 32},
                           "loc": "po.py:10"},
                          put("A", b("add", var("y"), c(1)), "po.py:11"),
                          arrive("full", "po.py:12")]),
         role("cons", 1, [wait("full", c(0), "po.py:20"), get("A", "v", "po.py:21"),
                          gstore("x", var("v"), "po.py:22")])],
        [{**inp(n, MODE=m), "metadata": {"m": [0, 1, 2, 3]}, "intended_writes": {"x": "unchecked"}}
         for m, n in oob])  # fmt: skip
    k["tensors"].append(
        {
            "name": "m",
            "kind": "global",
            "elem_bytes": 4,
            "shape": [c(4)],
            "strides": [c(1)],
            "segments": None,
            "role": "input",
            "metadata": True,
        }
    )
    k["tensors"][0].update(shape=[c(4)], role="output")
    return k


FIX["putter_oob"] = putter_oob("putter_oob", [(0, "in_bounds"), (1, "oob")], False)
FIX["putter_oob_get"] = putter_oob("putter_oob_get", [(0, "oob_after_get")], True)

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


# KIR change 36: rank 0's scheduler st.async's each round's tile r*2+d into channel `tile` of
# CTA d of the pair (expect_tx of 4 bytes and an arrive on d's `full`, then the landing),
# after the readers' acks of the round before on its `ack`; each CTA's reader waits on its
# `full`, reads the tile, stores x[tile] (each tile once, so P0-3 sees a wrong value) and acks
# to rank 0 (but after the last round). MODE 1: no ack wait (the next round may overwrite the
# tile before the read); 2: no put into CTA 1; 3: no expect_tx (a phase completes on the
# arrive, before the bytes land); 4: the reader's last wait repeats the parity before it; 5:
# another role of CTA 1 lands 4 bytes on its `full`; 6: two arrives of one each per round on a
# `full` of count 2; 7: the put's event before the round's expect_tx, apart from its landing;
# 8: the expect_tx asks for 8 bytes (the phase does not complete with the put's 4); 9: each
# round's record is two words (elements 0 and 1 of `tile`, one landing of 8 bytes), the reader
# storing x[tile[0]] and x[tile[1] - 94].
def async_relay():
    rank = b("urem", {"e": "pid", "axis": 0, "w": 32}, c(2))
    r = var("r")

    def when(cond, body, loc):
        return if_(cond, body, [], loc)

    def not_mode(*ks):
        out = cmp("ne", var("MODE"), c(ks[0]))
        for k in ks[1:]:
            out = b("and", out, cmp("ne", var("MODE"), c(k)), 1)
        return out

    def remote(e, d):
        return {**e, "cta": c(d)}

    sched = [
        when(not_mode(1), [wait("ack", b("xor", odd("r"), c(1)), "ar.py:4")], "ar.py:4")
    ]
    puts = []
    for d in (0, 1):
        two = b("or", mode(8), mode(9), 1)
        nbytes = {"e": "select", "c": two, "a": c(8), "b": c(4), "w": 32}
        e = ev("expect_tx", "ar.py:6", bar="full", idx=c(0), bytes=nbytes, cta=c(d))
        lbytes = {"e": "select", "c": mode(9), "a": c(8), "b": c(4), "w": 32}
        land = ev(
            "complete_tx", "ar.py:7", bar="full", idx=c(0), bytes=lbytes, cta=c(d)
        )
        tile = b("add", b("mul", r, c(2)), c(d))
        p = ev(
            "handoff_put",
            "ar.py:7",
            chan="tile",
            value=tile,
            cta=c(d),
            bar="full",
            idx=c(0),
        )
        p2 = ev("handoff_put", "ar.py:7", chan="tile", value=b("add", tile, c(100)), index=c(1),
                cta=c(d), bar="full", idx=c(0))  # fmt: skip
        puts.append(p)
        # put_apart: CTA 0's put after CTA 1's expect_tx, apart from its landing
        apart = [when(mode(7), [puts[0]], "ar.py:5")] if d == 1 else []
        sched += [when(not_mode(3), [e], "ar.py:6"), *apart,
                  remote(arrive("full", "ar.py:6"), d),
                  when(mode(6), [remote(arrive("full", "ar.py:8"), d)], "ar.py:8"), land,
                  when(not_mode(2) if d == 1 else not_mode(7), [p], "ar.py:7"),
                  when(mode(9), [p2], "ar.py:7")]  # fmt: skip
    last = b("and", mode(4), cmp("eq", r, b("sub", var("T"), c(1))), 1)
    par = {
        "e": "select",
        "c": last,
        "a": b("and", b("sub", r, c(1)), c(1)),
        "b": odd("r"),
        "w": 32,
    }
    get2 = ev("handoff_get", "ar.py:16", chan="tile", var="t2", index=c(1))
    cons = [wait("full", par, "ar.py:12"), get("tile", "t", "ar.py:13"),
            gstore("x", var("t"), "ar.py:14"),
            when(mode(9), [get2, gstore("x", b("sub", var("t2"), c(94)), "ar.py:17")], "ar.py:16"),
            when(cmp("slt", b("add", r, c(1)), var("T")), [remote(arrive("ack", "ar.py:15"), 0)],
                 "ar.py:15")]  # fmt: skip
    noise = ev("complete_tx", "ar.py:20", bar="full", idx=c(0), bytes=c(4), cta=c(1))
    roles = [
        role("sched", 1, [when(cmp("eq", rank, c(0)),
                               [for_("r", c(0), var("T"), sched, "ar.py:3")], "ar.py:2")]),
        role("cons", 1, [for_("r", c(0), var("T"), cons, "ar.py:11")]),
        role("noise", 1, [when(b("and", mode(5), cmp("eq", rank, c(1)), 1), [noise], "ar.py:19")]),
    ]  # fmt: skip
    names = ["t3", "no_ack_wait", "no_put_to_cta1", "no_expect", "stale_parity",
             "other_landing", "two_arrives", "put_apart", "bytes_differ", "two_words"]  # fmt: skip
    k = kernel("async_relay", ["MODE", "T"], [("ack", 2)], roles,
               [{**inp(n, MODE=m, T=3), "grid": [2, 1, 1], "intended_writes": {"x": "all"}}
                for m, n in enumerate(names)])  # fmt: skip
    k["grid"], k["cluster"] = [c(2), c(1), c(1)], [2, 1, 1]
    k["tensors"][0].update(shape=[{"e": "select", "c": mode(9), "a": c(12), "b": c(6), "w": 32}],
                           role="output")  # fmt: skip
    k["barriers"].insert(0, {"name": "full", "num": c(1), "count": {
        "e": "select", "c": mode(6), "a": c(2), "b": c(1), "w": 32}})  # fmt: skip
    return k


FIX["async_relay"] = async_relay()


# KIR change 36, the putter reading its own put: as async_relay's t3 (the scheduler of rank 0
# st.async's tile r*2+d into CTA d), but the scheduler role of every CTA also waits on its
# own `full` each round, reads the tile, stores x[tile + 6] and acks too (`ack` counts 4):
# rank 0's reads its own put, ordered by its program order (own). MODE 1: it reads round
# r - 1's tile only after round r's puts, when its own next put may have overwritten it (a
# limit).
def async_relay_own():
    rank = b("urem", {"e": "pid", "axis": 0, "w": 32}, c(2))
    r = var("r")

    def when(cond, body, loc):
        return if_(cond, body, [], loc)

    def remote(e, d):
        return {**e, "cta": c(d)}

    puts = [wait("ack", b("xor", odd("r"), c(1)), "ao.py:4")]
    for d in (0, 1):
        puts += [ev("expect_tx", "ao.py:6", bar="full", idx=c(0), bytes=c(4), cta=c(d)),
                 remote(arrive("full", "ao.py:6"), d),
                 ev("complete_tx", "ao.py:7", bar="full", idx=c(0), bytes=c(4), cta=c(d)),
                 ev("handoff_put", "ao.py:7", chan="tile", value=b("add", b("mul", r, c(2)), c(d)),
                    cta=c(d), bar="full", idx=c(0))]  # fmt: skip
    k = b("sub", r, c(1))
    ack = when(cmp("slt", b("add", r, c(1)), var("T")), [remote(arrive("ack", "ao.py:10"), 0)],
               "ao.py:10")  # fmt: skip
    read = [wait("full", odd("r"), "ao.py:9"), get("tile", "s", "ao.py:9"),
            gstore("x", b("add", var("s"), c(6)), "ao.py:9"), ack]  # fmt: skip
    late = [wait("full", b("and", k, c(1)), "ao.py:9"), get("tile", "s", "ao.py:9"),
            gstore("x", b("add", var("s"), c(6)), "ao.py:9"), ack]  # fmt: skip
    body = [when(cmp("eq", rank, c(0)), puts, "ao.py:3"),
            when(mode(0), read, "ao.py:8"),
            when(b("and", mode(1), cmp("sge", r, c(1)), 1), late, "ao.py:8")]  # fmt: skip
    cons = [wait("full", odd("r"), "ao.py:12"), get("tile", "t", "ao.py:13"),
            gstore("x", var("t"), "ao.py:14"),
            when(cmp("slt", b("add", r, c(1)), var("T")), [remote(arrive("ack", "ao.py:15"), 0)],
                 "ao.py:15")]  # fmt: skip
    roles = [role("sched", 1, [for_("r", c(0), var("T"), body, "ao.py:2")]),
             role("cons", 1, [for_("r", c(0), var("T"), cons, "ao.py:11")])]  # fmt: skip
    k = kernel("async_relay_own", ["MODE", "T"], [("full", 1), ("ack", 4)], roles,
               [{**inp(n, MODE=m, T=3), "grid": [2, 1, 1], "intended_writes": {"x": "all"}}
                for m, n in enumerate(["own", "own_late"])])  # fmt: skip
    k["grid"], k["cluster"] = [c(2), c(1), c(1)], [2, 1, 1]
    k["tensors"][0].update(shape=[c(12)], role="output")
    return k


FIX["async_relay_own"] = async_relay_own()


# KIR change 36, asynchronous puts into a ring: as async_relay's t3 (the scheduler of rank 0
# st.async's tile r*2+d into CTA d after the ack wait), but round r's tile goes into element
# r & 1 of a two-element ring in each CTA, all on one `full` slot (the elements share its
# rounds: a put belongs to the round of the landing before it); the consumer reads element
# r & 1 after its wait for round r (ring). MODE 1: it reads element (r + 1) & 1, of no put
# of that round (a limit). MODE 2: each put comes before its round's landing, the first
# before any landing of the putter on the slot (a limit).
def async_relay_ring():
    rank = b("urem", {"e": "pid", "axis": 0, "w": 32}, c(2))
    r = var("r")

    def when(cond, body, loc):
        return if_(cond, body, [], loc)

    def remote(e, d):
        return {**e, "cta": c(d)}

    sched = [wait("ack", b("xor", odd("r"), c(1)), "rr.py:4")]
    for d in (0, 1):
        tile = b("add", b("mul", r, c(2)), c(d))
        put = ev(
            "handoff_put",
            "rr.py:7",
            chan="tile",
            value=tile,
            index=odd("r"),
            cta=c(d),
            bar="full",
            idx=c(0),
        )
        sched += [ev("expect_tx", "rr.py:6", bar="full", idx=c(0), bytes=c(4), cta=c(d)),
                  remote(arrive("full", "rr.py:6"), d), when(mode(2), [put], "rr.py:7"),
                  ev("complete_tx", "rr.py:7", bar="full", idx=c(0), bytes=c(4), cta=c(d)),
                  when(cmp("ne", var("MODE"), c(2)), [put], "rr.py:7")]  # fmt: skip
    elem = {"e": "select", "c": mode(1), "a": b("and", b("add", r, c(1)), c(1)),
            "b": odd("r"), "w": 32}  # fmt: skip
    cons = [wait("full", odd("r"), "rr.py:12"),
            ev("handoff_get", "rr.py:13", chan="tile", var="t", index=elem),
            gstore("x", var("t"), "rr.py:14"),
            when(cmp("slt", b("add", r, c(1)), var("T")), [remote(arrive("ack", "rr.py:15"), 0)],
                 "rr.py:15")]  # fmt: skip
    roles = [role("sched", 1, [when(cmp("eq", rank, c(0)),
                                    [for_("r", c(0), var("T"), sched, "rr.py:3")], "rr.py:2")]),
             role("cons", 1, [for_("r", c(0), var("T"), cons, "rr.py:11")])]  # fmt: skip
    k = kernel("async_relay_ring", ["MODE", "T"], [("full", 1), ("ack", 2)], roles,
               [{**inp(n, MODE=m, T=3), "grid": [2, 1, 1], "intended_writes": {"x": "all"}}
                for m, n in enumerate(["ring", "wrong_elem", "put_first"])])  # fmt: skip
    k["grid"], k["cluster"] = [c(2), c(1), c(1)], [2, 1, 1]
    k["tensors"][0].update(shape=[c(6)], role="output")
    return k


FIX["async_relay_ring"] = async_relay_ring()


def fixtures():
    return FIX


def main():
    write(fixtures())


if __name__ == "__main__":
    main()
