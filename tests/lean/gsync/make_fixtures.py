# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Writes the global-synchronization fixtures of tests/lean/gsync (kir.md change 18): tagged
words (a take of a stored tag, of a tag no CTA stores, of tag 0), co-residency, a take that a
named barrier keeps its store from (a hang), claims (feasible, a CTA that stops early, CTAs
that synchronize), last-arriver tickets, claim turns the tagged words may contradict, relay slots (written,
unwritten), a long take chain, a take of data, a store after the waits of an mbarrier's
lifetimes, tickets of the CTAs of a cluster (quiet claims, none in a KIR that drops a
spin or after a counter add) and a claim counter whose other word is read as metadata (KIR
change 41).

    python3 -I tests/lean/gsync/make_fixtures.py OUT_DIR    (writes OUT_DIR/<fixture>.kir.json)

tests/lean/run_all.sh writes them into $LKV_TEST_OUT/gen/gsync and checks them there.
"""

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.dont_write_bytecode = True  # keep the source tree free of __pycache__
sys.path.insert(0, str(HERE.parent))
from kirgen import b, c, cmp, ev, if_, role, var, write  # noqa: E402


def pid():
    return {"e": "pid", "axis": 0, "w": 32}


def add(x, y):
    return b("add", x, y)


def iff(cond, then, els=None, loc="k.py:1"):
    return if_(cond, then, els or [], loc)


def gstore(t, off, loc):
    return ev("gstore", loc, tensor=t, offsets={"t": "splat", "a": off, "shape": [1], "w": 32},
              mask=None)  # fmt: skip


def store(t, idx, value, loc, data=False):
    return ev(
        "gsig",
        loc,
        tensor=t,
        index=idx,
        value=c(value, 64),
        **({"data_lo": True} if data else {}),
    )


def take(t, idx, tag, loc, var_=None):
    f = {"var": var_, "w": 32} if var_ else {}
    return ev(
        "gwait",
        loc,
        tensor=t,
        index=idx,
        target=tag if isinstance(tag, dict) else c(tag),
        **f,
    )


def claim(t, var_, loc):
    return ev("gclaim", loc, tensor=t, index=c(0), value=c(1), var=var_, w=32)


def tensor(name, n, sync=None, role="workspace"):
    t = {"name": name, "kind": "global", "elem_bytes": 4, "shape": [c(n)], "strides": [c(1)],
         "segments": None, "role": role, "metadata": False}  # fmt: skip
    if sync:
        t.update(sync={"width": sync}, elem_bytes=sync // 8)
    return t


def kernel(name, grid, params, tensors, roles, inputs):
    return {"kir_version": 1, "kernel": name, "source": f"tests/lean/gsync/{name}", "ir": "ptx",
            "grid": [c(grid), c(1), c(1)], "params": [{"name": p, "type": "i32"} for p in params],
            "tensors": tensors, "barriers": [], "roles": roles,
            "case": {"name": name, "inputs": inputs}}  # fmt: skip


def inp(name, params=None, **extra):
    return {"name": name, "params": params or {}, **extra}


def pid_is(i):
    return cmp("eq", pid(), c(i))


FIX = {}

# Tagged words: CTA 0 stores tag 1 with value 2, CTA 1 takes tag TAG and stores to out at the
# value it read (PASS); a tag no CTA stores hangs (P0-7 FAIL); tag 0 is the start value's.
FIX["tagged"] = kernel(
    "tagged", 2, ["TAG"], [tensor("mail", 1, sync=64), tensor("out", 4)],
    [role("p", 1, [iff(pid_is(0), [store("mail", c(0), (1 << 32) | 2, "tg.py:10")])]),
     role("c", 1, [iff(pid_is(1), [take("mail", c(0), var("TAG"), "tg.py:20", "v"),
                                gstore("out", var("v"), "tg.py:21")])])],
    [inp("paired", {"TAG": 1}, capacity={"ctas": 2}),
     inp("unstored_tag", {"TAG": 2}, capacity={"ctas": 2}),
     inp("tag0", {"TAG": 0}, capacity={"ctas": 2})],
)  # fmt: skip

# Co-residency: CTA 0 takes the tags CTAs 1..3 store; 4 resident CTAs PASS, 2 FAIL, no
# capacity is undecided.
FIX["coresident"] = kernel(
    "coresident", 4, [], [tensor("mail", 4, sync=64)],
    [role("p", 1, [iff(pid_is(0), [], [store("mail", pid(), 1 << 32, "cr.py:10")])]),
     role("c", 1, [iff(pid_is(0), [take("mail", c(k), 1, "cr.py:20") for k in (1, 2, 3)])])],
    [inp("capacity4", capacity={"ctas": 4}), inp("capacity2", capacity={"ctas": 2}),
     inp("no_capacity")],
)  # fmt: skip
# A named barrier keeps the store from the take: role a stores after a named-barrier sync that
# needs role b's arrival, which b makes only after its take (ORDER 0: a hang, P0-7 FAIL); b
# arrives first (ORDER 1: PASS).
BAR = ev("named_bar", "nb.py:5", id=c(1), count=c(64), sync=True)
FIX["barrier_cycle"] = kernel(
    "barrier_cycle", 1, ["ORDER"], [tensor("mail", 1, sync=64)],
    [role("a", 1, [dict(BAR, loc="nb.py:10"), store("mail", c(0), 1 << 32, "nb.py:11")]),
     role("b", 1, [iff(cmp("eq", var("ORDER"), c(0)),
                    [take("mail", c(0), 1, "nb.py:20"), dict(BAR, loc="nb.py:21")],
                    [dict(BAR, loc="nb.py:22"), take("mail", c(0), 1, "nb.py:23")])])],
    [inp("cycle", {"ORDER": 0}, capacity={"ctas": 1}),
     inp("ordered", {"ORDER": 1}, capacity={"ctas": 1})],
)  # fmt: skip

# Claims: each CTA claims work items from a cursor until it runs past N, storing out at each
# (every item once: PASS); a CTA that stops after one claim (EARLY) skips values of the chain
# a fetch-add hands out: a limit of the model.
LOOP = {"op": "while", "cond": cmp("ne", var("go"), c(0)), "max_iters": 16, "loc": "cl.py:10",
        "body": [claim("ctr", "k", "cl.py:11"),
                 iff(cmp("slt", var("k"), var("N")),
                     [gstore("out", var("k"), "cl.py:12"),
                      iff(cmp("eq", add(pid(), var("EARLY")), c(2)),
                          [{"op": "let", "var": "go", "expr": c(0), "loc": "cl.py:13"}])],
                     [{"op": "let", "var": "go", "expr": c(0), "loc": "cl.py:14"}])]}  # fmt: skip
FIX["claims"] = kernel(
    "claims", 2, ["N", "EARLY"], [tensor("ctr", 1, sync=32), tensor("out", 4, role="output")],
    [role("w", 1, [{"op": "let", "var": "go", "expr": c(1), "loc": "cl.py:9"}, LOOP])],
    [inp("n4", {"N": 4, "EARLY": 0}, intended_writes={"out": [[0, 4]]}, capacity={"ctas": 2}),
     inp("stop_early", {"N": 4, "EARLY": 1}, intended_writes={"out": [[0, 4]]},
         capacity={"ctas": 2}),
     # the two CTAs synchronize outside the model (a protocol region): their turns may not
     # alternate, a limit
     inp("grouped", {"N": 4, "EARLY": 0}, intended_writes={"out": [[0, 4]]},
         capacity={"ctas": 2}, sync_groups=[[0, 1]])],
)  # fmt: skip
FIX["claims"]["representative"] = ["claims"]

# Claim turns: one CTA claims and then stores tag 1, the other takes it and then claims. CTA 1
# storing (ORDER 0) makes CTA 1's claim come first, against the turns (CTA 0 first): a limit;
# CTA 0 storing (ORDER 1) agrees with them (PASS).
FIX["claim_turns"] = kernel(
    "claim_turns", 2, ["ORDER"], [tensor("ctr", 1, sync=32), tensor("mail", 1, sync=64),
                                  tensor("out", 2, role="output")],
    [role("w", 1, [iff(cmp("eq", pid(), var("ORDER")),
                    [claim("ctr", "k", "ct.py:10"), store("mail", c(0), 1 << 32, "ct.py:11"),
                     gstore("out", var("k"), "ct.py:12")],
                    [take("mail", c(0), 1, "ct.py:20"), claim("ctr", "k", "ct.py:21"),
                     gstore("out", var("k"), "ct.py:22")])])],
    [inp("contradicted", {"ORDER": 1}, intended_writes={"out": "all"}, capacity={"ctas": 2}),
     inp("agreed", {"ORDER": 0}, intended_writes={"out": "all"}, capacity={"ctas": 2})],
)  # fmt: skip
FIX["claim_turns"]["representative"] = ["claims"]

# Last-arriver tickets: each of 4 CTAs takes one ticket (a claim); the CTA whose ticket is LAST
# stores out[0] and resets the ticket word to 0 (a gsig after its claim: no claim reads it), or
# (EVERY 1) every CTA whose ticket is at least LAST does. LAST 3 under the representative turns:
# the last CTA stores once (PASS); LAST 4: no ticket reads 4, out[0] is never written (P0-3
# FAIL, on every schedule); EVERY with LAST 2: two CTAs store (P0-3 FAIL); EARLY: every CTA
# resets the word before its ticket, a store a claim may read: a limit of the model.
RESET = ev("gsig", "tk.py:13", tensor="cnt", index=c(0), value=c(0))
FIX["tickets"] = kernel(
    "tickets", 4, ["LAST", "EVERY", "EARLY"],
    [tensor("cnt", 1, sync=32), tensor("out", 1, role="output")],
    [role("w", 1, [iff(cmp("ne", var("EARLY"), c(0)), [dict(RESET, loc="tk.py:9")]),
                   claim("cnt", "k", "tk.py:10"),
                   iff(cmp("ne", var("EVERY"), c(0)),
                       [iff(cmp("sge", var("k"), var("LAST")), [gstore("out", c(0), "tk.py:12")])],
                       [iff(cmp("eq", var("k"), var("LAST")),
                            [gstore("out", c(0), "tk.py:11"), RESET])])])],
    [inp("last", {"LAST": 3, "EVERY": 0, "EARLY": 0}, intended_writes={"out": "all"},
         capacity={"ctas": 4}),
     inp("never", {"LAST": 4, "EVERY": 0, "EARLY": 0}, intended_writes={"out": "all"},
         capacity={"ctas": 4}),
     inp("twice", {"LAST": 2, "EVERY": 1, "EARLY": 0}, intended_writes={"out": "all"},
         capacity={"ctas": 4}),
     inp("early_reset", {"LAST": 3, "EVERY": 0, "EARLY": 1}, intended_writes={"out": "all"},
         capacity={"ctas": 4})],
)  # fmt: skip
FIX["tickets"]["representative"] = ["claims"]

# Relay slots: role p claims 3 items and relays each through slot j of channel ring; role c
# reads slot j + OFF and stores out at the value (OFF 0: PASS; OFF 1: slot 3 is never written,
# a limit of the model).
FIX["relay"] = kernel(
    "relay", 1, ["OFF"], [tensor("ctr", 1, sync=32), tensor("out", 4, role="output")],
    [role("p", 1, [{"op": "for", "var": "j", "lb": c(0), "ub": c(3), "step": c(1), "loc": "rl.py:10",
                 "body": [claim("ctr", "k", "rl.py:11"),
                          ev("rput", "rl.py:12", chan="ring", ord=var("j"), field=0, value=var("k"))]}]),
     role("c", 1, [{"op": "for", "var": "j", "lb": c(0), "ub": c(3), "step": c(1), "loc": "rl.py:20",
                 "body": [ev("rget", "rl.py:21", chan="ring", ord=add(var("j"), var("OFF")), field=0,
                             var="v", w=32),
                          gstore("out", var("v"), "rl.py:22")]}])],
    [inp("written", {"OFF": 0}, intended_writes={"out": [[0, 3]]}, capacity={"ctas": 1}),
     inp("unwritten", {"OFF": 1}, intended_writes={"out": [[0, 3]]}, capacity={"ctas": 1})],
)  # fmt: skip
FIX["relay"]["representative"] = ["claims"]

# A relay chained through a role: role m reads slot j of ring and puts it into slot j of stage,
# role p (after m in role order) claims 3 items and puts them into ring, role c reads stage and
# stores out at the value. p must run before m (roleOrder): PASS.
FIX["relay_chain"] = kernel(
    "relay_chain", 1, [], [tensor("ctr", 1, sync=32), tensor("out", 4, role="output")],
    [role("m", 1, [{"op": "for", "var": "j", "lb": c(0), "ub": c(3), "step": c(1), "loc": "rc.py:10",
                 "body": [ev("rget", "rc.py:11", chan="ring", ord=var("j"), field=0, var="v", w=32),
                          ev("rput", "rc.py:12", chan="stage", ord=var("j"), field=0,
                             value=var("v"))]}]),
     role("p", 1, [{"op": "for", "var": "j", "lb": c(0), "ub": c(3), "step": c(1), "loc": "rc.py:20",
                 "body": [claim("ctr", "k", "rc.py:21"),
                          ev("rput", "rc.py:22", chan="ring", ord=var("j"), field=0, value=var("k"))]}]),
     role("c", 1, [{"op": "for", "var": "j", "lb": c(0), "ub": c(3), "step": c(1), "loc": "rc.py:30",
                 "body": [ev("rget", "rc.py:31", chan="stage", ord=var("j"), field=0, var="w", w=32),
                          gstore("out", var("w"), "rc.py:32")]}])],
    [inp("chained", intended_writes={"out": [[0, 3]]}, capacity={"ctas": 1})],
)  # fmt: skip
FIX["relay_chain"]["representative"] = ["claims"]

# A take chain longer than a fixed round bound: two CTAs pass tags 1..100 back and forth
# (PASS: every take returns).
K = 100
FIX["pingpong"] = kernel(
    "pingpong", 2, [], [tensor("a", 1, sync=64), tensor("b", 1, sync=64)],
    [role("w", 1, [iff(pid_is(0),
                    [x for j in range(1, K + 1) for x in (store("a", c(0), j << 32, "pp.py:10"),
                                                         take("b", c(0), j, "pp.py:11"))],
                    [x for j in range(1, K + 1) for x in (take("a", c(0), j, "pp.py:20"),
                                                         store("b", c(0), j << 32, "pp.py:21"))])])],
    [inp("long", capacity={"ctas": 2})],
)  # fmt: skip

# A take whose store carries data unbinds its variable, also one an earlier take bound: the use
# after it is a limit of the model (data), not a second store at the earlier value.
FIX["stale"] = kernel(
    "stale", 2, [], [tensor("mail", 1, sync=64), tensor("out", 4, role="output")],
    [role("w", 1, [iff(pid_is(0),
                    [store("mail", c(0), 1 << 32, "st.py:10"),
                     store("mail", c(0), 2 << 32, "st.py:11", data=True)],
                    [take("mail", c(0), 1, "st.py:20", "x"), gstore("out", var("x"), "st.py:21"),
                     take("mail", c(0), 2, "st.py:22", "x"), gstore("out", var("x"), "st.py:23")])])],
    [inp("data", intended_writes={"out": "unchecked"}, capacity={"ctas": 2})],
)  # fmt: skip

# An mbarrier each trip initializes again after its inval (kir.md change 33): CTA 0's role
# arrives on it and waits for it T times, then stores the tag CTA 1 takes. Each trip is a
# lifetime of its own, whose arrival its wait needs: the store is reached (PASS).
LIFE = [
    ev("bar_init", "lt.py:11", bar="m", idx=c(0), count=c(1)),
    ev("arrive", "lt.py:12", bar="m", idx=c(0)),
    ev("wait", "lt.py:13", bar="m", idx=c(0), parity=c(0)),
    ev("inval", "lt.py:14", bar="m", idx=c(0)),
]
FIX["lifetimes"] = dict(kernel(
    "lifetimes", 2, ["T"], [tensor("mail", 1, sync=64)],
    [role("p", 1, [iff(pid_is(0), [{"op": "for", "var": "t", "lb": c(0), "ub": var("T"), "step": c(1),
                                    "body": LIFE, "loc": "lt.py:10"},
                                   store("mail", c(0), 1 << 32, "lt.py:15")])]),
     role("c", 1, [iff(pid_is(1), [take("mail", c(0), 1, "lt.py:20")])])],
    [inp("three_lifetimes", {"T": 3}, capacity={"ctas": 2})],
), barriers=[{"name": "m", "count": c(1), "num": c(1)}])  # fmt: skip


# Tickets in a cluster (claimQuiet): 4 CTAs in clusters of 2 synchronize on the cluster barrier,
# then each takes one ticket of cnt (the CTAs of a cluster reach each other), the last stores
# out[0] and resets the word. Nothing after the claim may release another role or CTA (quiet,
# MODE 0; private: a named barrier no other role uses; lockstep_after: a second instance of a
# barrier of every thread of the CTA, whose one instance role o, which then exits, made before;
# shared_bar_after and lockstep_needed: an instance of a lockstep barrier role o syncs on too,
# after which o makes nothing): the turns are free, PASS. After the claim, a cluster barrier
# round (MODE 1), a claim on another word (MODE 2), a tagged store (MODE 4), or a lockstep
# barrier instance after which role o makes a tagged store (shared_bar_release,
# lockstep_release) may order the claims: a limit of the model, as for CTAs in a sync group
# (grouped).
def mode_is(m):
    return cmp("eq", var("MODE"), c(m))


def cbar(parity, loc):
    cta = {"cta": c(0)}
    return [ev("arrive", loc, bar="cluster_barrier", idx=c(0), n=32, **cta),
            ev("wait", loc, bar="cluster_barrier", idx=c(0), parity=c(parity), **cta)]  # fmt: skip


NB1 = ev("named_bar", "cq.py:30", id=c(1), count=c(64), sync=True)
NB2 = ev("named_bar", "cq.py:31", id=c(2), count=c(32), sync=True)
NB3 = ev("named_bar", "cq.py:32", id=c(3), count=c(64), sync=True)


def lockstep():
    return b("or", b("or", mode_is(6), mode_is(7), 1), mode_is(9), 1)


FIX["cluster_tickets"] = kernel(
    "cluster_tickets", 4, ["MODE"],
    [tensor("cnt", 1, sync=32), tensor("cnt2", 1, sync=32), tensor("mail", 4, sync=64),
     tensor("out", 1, role="output")],
    [role("w", 1, [*cbar(0, "cq.py:9"), iff(lockstep(), [dict(NB3, loc="cq.py:8")]),
                   claim("cnt", "k", "cq.py:10"),
                   iff(cmp("eq", var("k"), c(3)),
                       [gstore("out", c(0), "cq.py:11"),
                        ev("gsig", "cq.py:12", tensor="cnt", index=c(0), value=c(0))]),
                   iff(mode_is(1), cbar(1, "cq.py:20")),
                   iff(mode_is(2), [claim("cnt2", "k2", "cq.py:21")]),
                   iff(b("or", mode_is(3), mode_is(8), 1), [NB1]),
                   iff(mode_is(4), [store("mail", pid(), 1 << 32, "cq.py:22")]),
                   iff(mode_is(5), [NB2]),
                   iff(lockstep(), [NB3])]),
     role("o", 1, [iff(b("or", mode_is(3), mode_is(8), 1), [dict(NB1, loc="cq.py:40")]),
                   iff(mode_is(8), [store("mail", pid(), 2 << 32, "cq.py:43")]),
                   iff(lockstep(), [dict(NB3, loc="cq.py:41")]),
                   iff(b("or", mode_is(7), mode_is(9), 1), [dict(NB3, loc="cq.py:42")]),
                   iff(mode_is(9), [store("mail", pid(), 2 << 32, "cq.py:44")])])],
    [inp(name, {"MODE": m}, intended_writes={"out": "all"}, capacity={"ctas": 4})
     for name, m in (("quiet", 0), ("barrier_after", 1), ("claim_after", 2),
                     ("shared_bar_after", 3), ("tag_after", 4), ("private", 5),
                     ("lockstep_after", 6), ("lockstep_needed", 7),
                     ("shared_bar_release", 8), ("lockstep_release", 9))]
    + [inp("grouped", {"MODE": 0}, intended_writes={"out": "all"}, capacity={"ctas": 4},
           sync_groups=[[0, 1]])],
)  # fmt: skip
FIX["cluster_tickets"]["representative"] = ["claims"]
FIX["cluster_tickets"]["cluster"] = [2, 1, 1]
FIX["cluster_tickets"]["barriers"] = [
    {"name": "cluster_barrier", "count": c(64), "num": c(1)}
]

# The same quiet tickets in a KIR that drops a spin (KIR change 29, `spins`): synchronization the
# traces do not show, so no claim is quiet: a limit of the model.
FIX["cluster_tickets_spins"] = {
    **FIX["cluster_tickets"], "kernel": "cluster_tickets_spins",
    "source": "tests/lean/gsync/cluster_tickets_spins",
    "spins": [{"role": "w", "loc": "cq.py:50", "line": 1}],
    "case": {"name": "cluster_tickets_spins",
             "inputs": [i for i in FIX["cluster_tickets"]["case"]["inputs"] if i["name"] == "quiet"]},
}  # fmt: skip

# Quiet tickets beside a counter word (KIR change 35): an add to the counter of rank 0 before the
# claim leaves the claim quiet (counter_before: PASS); one after it synchronizes the CTAs (as an
# arrive does): no claim is quiet, a limit (counter_after).
CTR_INIT = ev("ctr_init", "cq.py:60", ctr="ct")
CTR_ADD = ev("ctr_add", "cq.py:61", ctr="ct", n=c(1), cta=c(0))
FIX["cluster_tickets_counter"] = {
    **FIX["cluster_tickets"], "kernel": "cluster_tickets_counter",
    "source": "tests/lean/gsync/cluster_tickets_counter", "counters": ["ct"],
    "roles": [role("w", 1, [CTR_INIT, *cbar(0, "cq.py:9"), iff(mode_is(0), [CTR_ADD]),
                            claim("cnt", "k", "cq.py:10"),
                            iff(cmp("eq", var("k"), c(3)), [gstore("out", c(0), "cq.py:11")]),
                            iff(mode_is(1), [dict(CTR_ADD, loc="cq.py:62")])])],
    "case": {"name": "cluster_tickets_counter",
             "inputs": [inp(name, {"MODE": m}, intended_writes={"out": "all"}, capacity={"ctas": 4})
                        for name, m in (("counter_before", 0), ("counter_after", 1))]},
}  # fmt: skip


# KIR change 41: word 1 of the claim counter is read as metadata (the scheduler's base, as
# FlashAttention's mSchedCounter) and never written: PASS (loaded); a CTA's store to word 1
# meets the element the loads read: no spec is decided (signalled).
SCHED = dict(tensor("sched", 2, sync=32), metadata=True, metadata_written=True)
BASE = {
    "op": "let",
    "var": "base",
    "expr": {"e": "load", "tensor": "sched", "index": [c(1)], "w": 32},
    "loc": "ms.py:8",
}
MLOOP = {
    "op": "while",
    "cond": cmp("ne", var("go"), c(0)),
    "max_iters": 16,
    "loc": "ms.py:10",
    "body": [
        claim("sched", "k", "ms.py:11"),
        iff(
            cmp("slt", var("k"), var("N")),
            [gstore("out", add(var("k"), var("base")), "ms.py:12")],
            [{"op": "let", "var": "go", "expr": c(0), "loc": "ms.py:13"}],
        ),
    ],
}
FIX["meta_sync"] = kernel(
    "meta_sync", 2, ["N", "WRITE"], [SCHED, tensor("out", 4, role="output")],
    [role("w", 1, [{"op": "let", "var": "go", "expr": c(1), "loc": "ms.py:7"}, BASE, MLOOP,
                   iff(cmp("eq", add(pid(), var("WRITE")), c(2)),
                       [ev("gsig", "ms.py:14", tensor="sched", index=c(1), value=c(0))])])],
    [inp("loaded", {"N": 4, "WRITE": 0}, metadata={"sched": [0, 0]},
         intended_writes={"out": [[0, 4]]}, capacity={"ctas": 2}),
     inp("signalled", {"N": 4, "WRITE": 1}, metadata={"sched": [0, 0]},
         intended_writes={"out": [[0, 4]]}, capacity={"ctas": 2})],
)  # fmt: skip
FIX["meta_sync"]["representative"] = ["claims"]
# Quiet tickets of a split role (KIR change 17 `group`): part w0 takes the ticket after the
# cluster barrier, then syncs with part w1 on a barrier only the parts use (instance 1, after
# instance 0 before the claim). Part w1 is released by that instance: nothing after it (parts,
# PASS), or a tagged store before it (store_before, PASS); a tagged store after it may order the
# claims (store_after: a limit of the model).
NBG = ev("named_bar", "cp.py:30", id=c(7), count=c(64), sync=True)
FIX["cluster_tickets_parts"] = kernel(
    "cluster_tickets_parts", 4, ["MODE"],
    [tensor("cnt", 1, sync=32), tensor("mail", 4, sync=64), tensor("out", 1, role="output")],
    [dict(role("w0", 1, [*cbar(0, "cp.py:9"), dict(NBG, loc="cp.py:8"), claim("cnt", "k", "cp.py:10"),
                         iff(cmp("eq", var("k"), c(3)),
                             [gstore("out", c(0), "cp.py:11"),
                              ev("gsig", "cp.py:12", tensor="cnt", index=c(0), value=c(0))]),
                         NBG]), group="w"),
     dict(role("w1", 1, [dict(NBG, loc="cp.py:40"),
                         iff(mode_is(2), [store("mail", pid(), 1 << 32, "cp.py:41")]),
                         dict(NBG, loc="cp.py:42"),
                         iff(mode_is(1), [store("mail", pid(), 1 << 32, "cp.py:43")])]), group="w")],
    [inp(name, {"MODE": m}, intended_writes={"out": "all"}, capacity={"ctas": 4})
     for name, m in (("parts", 0), ("store_after", 1), ("store_before", 2))],
)  # fmt: skip
FIX["cluster_tickets_parts"]["representative"] = ["claims"]
FIX["cluster_tickets_parts"]["cluster"] = [2, 1, 1]
FIX["cluster_tickets_parts"]["barriers"] = [
    {"name": "cluster_barrier", "count": c(64), "num": c(1)}
]

# The ticket certificate (KIR change 38): 4 CTAs each take one ticket of cnt and one of cnt2;
# the last of cnt (ticket 3) stores out[0] and resets the word, the last of cnt2 stores out[1].
# MODE 0 (pure): whichever CTA is last does the same: certified, 1 + 3 + 3 runs; in the last
# arriver's branch, MODE 1 stores out2 at the CTA's pid (the data accesses differ with another
# last claimer), MODE 2 stores a tag (a protocol event), MODE 3 syncs on a named barrier only
# its role uses (left out of the comparison: certified), MODE 4 on one role o also uses (not
# role-private: a protocol event), MODE 5 claims cnt2 a second time (a claimer claims twice).
CNT_RESET = ev("gsig", "tc.py:13", tensor="cnt", index=c(0), value=c(0))
NB5 = ev("named_bar", "tc.py:16", id=c(5), count=c(32), sync=True)
NB6 = ev("named_bar", "tc.py:17", id=c(6), count=c(32), sync=True)
FIX["ticket_cert"] = kernel(
    "ticket_cert", 4, ["MODE"],
    [tensor("cnt", 1, sync=32), tensor("cnt2", 1, sync=32), tensor("mail", 1, sync=64),
     tensor("out", 2, role="output"), tensor("out2", 4, role="output")],
    [role("w", 1, [claim("cnt", "k", "tc.py:10"),
                   iff(cmp("eq", var("k"), c(3)),
                       [gstore("out", c(0), "tc.py:11"), CNT_RESET,
                        iff(mode_is(1), [gstore("out2", pid(), "tc.py:14")]),
                        iff(mode_is(2), [store("mail", c(0), 1 << 32, "tc.py:15")]),
                        iff(mode_is(3), [NB5]),
                        iff(mode_is(4), [NB6])]),
                   iff(mode_is(5), [claim("cnt2", "j5", "tc.py:18")]),
                   claim("cnt2", "j", "tc.py:20"),
                   {"op": "let", "var": "last2", "expr": cmp("eq", var("j"), c(3)), "loc": "tc.py:21"},
                   iff(var("last2", 1), [gstore("out", c(1), "tc.py:22")])]),
     role("o", 1, [iff(mode_is(4), [dict(NB6, loc="tc.py:30")])])],
    [inp(name, {"MODE": m}, intended_writes={"out": "all", "out2": "unchecked"},
         capacity={"ctas": 4})
     for name, m in (("pure", 0), ("pid_store", 1), ("tag_store", 2), ("private_bar", 3),
                     ("shared_bar", 4), ("claims_twice", 5))],
)  # fmt: skip
FIX["ticket_cert"]["representative"] = ["claims"]


# The static conditions (frontend/tickets.py) failing, each in its own KIR (no certificate for
# any input): a ticket value stored (S1), an outcome feeding the index of a later claim (S2), a
# variable the last arriver's branch defines read after it (S2).
def _ticket_kir(name, body):
    k = kernel(
        name,
        4,
        [],
        [tensor("cnt", 2, sync=32), tensor("out", 4, role="output")],
        [role("w", 1, body)],
        [inp("only", intended_writes={"out": "unchecked"}, capacity={"ctas": 4})],
    )
    k["representative"] = ["claims"]
    return k


FIX["ticket_cert_stored"] = _ticket_kir(
    "ticket_cert_stored",
    [
        claim("cnt", "k", "ts.py:10"),
        gstore("out", var("k"), "ts.py:11"),
        iff(cmp("eq", var("k"), c(3)), [gstore("out", c(0), "ts.py:12")]),
    ],
)
FIX["ticket_cert_feeds"] = _ticket_kir(
    "ticket_cert_feeds",
    [
        claim("cnt", "k", "tf.py:10"),
        {
            "op": "let",
            "var": "last",
            "expr": cmp("eq", var("k"), c(3)),
            "loc": "tf.py:11",
        },
        {
            "op": "let",
            "var": "w2",
            "expr": {"e": "ext", "signed": False, "a": var("last", 1), "w": 32},
            "loc": "tf.py:12",
        },
        ev(
            "gclaim",
            "tf.py:13",
            tensor="cnt",
            index=var("w2"),
            value=c(1),
            var="k2",
            w=32,
        ),
        iff(cmp("eq", var("k2"), c(3)), [gstore("out", c(1), "tf.py:14")]),
    ],
)
FIX["ticket_cert_escapes"] = _ticket_kir(
    "ticket_cert_escapes",
    [
        {"op": "let", "var": "x", "expr": c(0), "loc": "te.py:9"},
        claim("cnt", "k", "te.py:10"),
        iff(
            cmp("eq", var("k"), c(3)),
            [{"op": "let", "var": "x", "expr": c(2), "loc": "te.py:11"}],
        ),
        gstore("out", var("x"), "te.py:12"),
    ],
)


# Pins of the run comparison of the ticket certificate (kir.md change 38), each fixture one
# condition a variation must meet (expected_messages.txt: SCHEDULES lines):
# - ticket_cert_stop: an assumption in the last claimer's branch holds only in CTA 3, the
#   representative last claimer; with another claimer last its role stops there, with the same
#   protocol events and data accesses: a stop in one run only, not certified (that schedule is
#   undecided).
# - ticket_cert_work: out is segmented by the work field seg (each CTA's own row); the last
#   claimer stores out[3], inside CTA 3's segment only: with another claimer last the store is
#   the same access in another work item (P0-1 FAIL on that schedule), not certified.
# - ticket_cert_bounds: the claim is compared with 3 and with 0, and the first claimer stores
#   out[pid] (intended out[0]): two compared values, not certified (another first claimer
#   writes outside the intended region).
FIX["ticket_cert_stop"] = _ticket_kir(
    "ticket_cert_stop",
    [
        claim("cnt", "k", "tp.py:10"),
        iff(
            cmp("eq", var("k"), c(3)),
            [
                gstore("out", c(0), "tp.py:11"),
                {
                    "op": "assume",
                    "cond": pid_is(3),
                    "msg": "only CTA 3 gets here",
                    "loc": "tp.py:12",
                },
            ],
        ),
    ],
)
FIX["ticket_cert_work"] = kernel(
    "ticket_cert_work", 4, [],
    [tensor("cnt", 1, sync=32),
     {"name": "segoff", "kind": "global", "elem_bytes": 4, "shape": [c(5)], "strides": [c(1)],
      "segments": None, "role": "input", "metadata": True},
     {**tensor("out", 4, role="output"),
      "segments": {"dim": 0, "offsets": "segoff", "per": "seg"}}],
    [role("w", 1, [ev("work", "tw.py:9", fields={"seg": pid()}), claim("cnt", "k", "tw.py:10"),
                   iff(cmp("eq", var("k"), c(3)), [gstore("out", c(3), "tw.py:11")])])],
    [inp("only", intended_writes={"out": "unchecked"}, capacity={"ctas": 4},
         metadata={"segoff": [0, 1, 2, 3, 4]})],
)  # fmt: skip
FIX["ticket_cert_work"]["representative"] = ["claims"]
FIX["ticket_cert_bounds"] = kernel(
    "ticket_cert_bounds", 4, [],
    [tensor("cnt", 1, sync=32), tensor("out", 4, role="output")],
    [role("w", 1, [claim("cnt", "k", "tb.py:10"),
                   iff(cmp("eq", var("k"), c(3)), [ev("gsig", "tb.py:11", tensor="cnt", index=c(0), value=c(0))]),
                   iff(cmp("eq", var("k"), c(0)), [gstore("out", pid(), "tb.py:12")])])],
    [inp("only", intended_writes={"out": [[0, 1]]}, capacity={"ctas": 4})],
)  # fmt: skip
FIX["ticket_cert_bounds"]["representative"] = ["claims"]


# Pins of claimQuiet's lockstep barriers (lockstepBar; the claim-order check, kir.md change 18):
# after the claim of role w (CTA pairs of a cluster reach each other), role o makes a tagged
# store that w's claim may precede, so no input's claim is quiet (each a limit of the model):
# - cut_order: w syncs on barrier 11, then 12, each in lockstep with o; o stores between its
#   syncs on 11 and 12, so the instance of 11 w releases already precedes the store (a later
#   release must not move o's cut past it);
# - sum_mismatch: barrier 13 has count 64 but three roles of 32 threads use it, so its instances
#   need not pair the roles' k-th syncs: w's second sync, after the claim, may complete o's
#   first, after which o stores;
# - arrive: o's event on barrier 14 is a bar.arrive, not a sync of lockstep instances.
NBL = {
    i: ev("named_bar", f"cl.py:{i}", id=c(i), count=c(64), sync=True)
    for i in (11, 12, 13, 14)
}
FIX["cluster_tickets_lockstep"] = kernel(
    "cluster_tickets_lockstep", 4, ["MODE"],
    [tensor("cnt", 1, sync=32), tensor("mail", 4, sync=64), tensor("out", 1, role="output")],
    [role("w", 1, [*cbar(0, "cl.py:9"), iff(mode_is(1), [dict(NBL[13], loc="cl.py:8")]),
                   claim("cnt", "k", "cl.py:10"),
                   iff(cmp("eq", var("k"), c(3)),
                       [gstore("out", c(0), "cl.py:11"),
                        ev("gsig", "cl.py:12", tensor="cnt", index=c(0), value=c(0))]),
                   iff(mode_is(0), [NBL[11], NBL[12]]),
                   iff(mode_is(1), [NBL[13]]),
                   iff(mode_is(2), [NBL[14]])]),
     role("o", 1, [iff(mode_is(0), [dict(NBL[11], loc="cl.py:40"),
                                    store("mail", pid(), 2 << 32, "cl.py:41"),
                                    dict(NBL[12], loc="cl.py:42")]),
                   iff(mode_is(1), [dict(NBL[13], loc="cl.py:43"),
                                    store("mail", pid(), 2 << 32, "cl.py:44")]),
                   iff(mode_is(2), [dict(NBL[14], loc="cl.py:45", sync=False)])]),
     role("p", 1, [iff(mode_is(1), [dict(NBL[13], loc="cl.py:50")])])],
    [inp(name, {"MODE": m}, intended_writes={"out": "all"}, capacity={"ctas": 4})
     for name, m in (("cut_order", 0), ("sum_mismatch", 1), ("arrive", 2))],
)  # fmt: skip
FIX["cluster_tickets_lockstep"]["representative"] = ["claims"]
FIX["cluster_tickets_lockstep"]["cluster"] = [2, 1, 1]
FIX["cluster_tickets_lockstep"]["barriers"] = [
    {"name": "cluster_barrier", "count": c(64), "num": c(1)}
]


# Counterexamples to the first form of the ticket certificate's static part (both were certified
# there while a feasible schedule fails P0-3; now not certified, with the reason):
# - ticket_relay_cx: 5 CTAs; role r1 of CTAs 0, 2, 3 claims cnt1 and of CTAs 1, 2, 4 claims cnt2,
#   and relays whether it is last on each through relay slots put inside the outcome branches;
#   role r2 stores out[0] when both relayed values are 1, and CTA 0 stores it too. No CTA is
#   last on both in the representative schedule, but CTA 2 is when it claims both words last:
#   out[0] written twice. A value put inside an outcome branch carries the outcome out of it.
# - ticket_alias_cx: a copy of the claim of cnt[0], compared after the claim variable claimed
#   cnt[1]: the comparison is of cnt[0]'s value, and another CTA claiming cnt[0] last writes
#   out[pid] outside the intended out[3]. A claim variable assigned twice.
def _relayed_word(t, kv, chan, claimers, line):
    loc = lambda k: f"rx.py:{line + k}"  # noqa: E731
    who = cmp("eq", pid(), c(claimers[0]))
    for p in claimers[1:]:
        who = b("or", who, cmp("eq", pid(), c(p)), 1)
    put = lambda v, k: ev("rput", loc(k), chan=chan, ord=c(0), field=0, value=c(v))  # noqa: E731
    return iff(who, [claim(t, kv, loc(0)),
                     iff(cmp("eq", var(kv), c(2)), [put(1, 1)], [put(0, 2)], loc=loc(3))],
               [put(0, 4)], loc=loc(5))  # fmt: skip


FIX["ticket_relay_cx"] = kernel(
    "ticket_relay_cx", 5, [],
    [tensor("cnt1", 1, sync=32), tensor("cnt2", 1, sync=32), tensor("out", 1, role="output")],
    [role("r1", 1, [_relayed_word("cnt1", "k1", "x1", (0, 2, 3), 10),
                    _relayed_word("cnt2", "k2", "x2", (1, 2, 4), 20)]),
     role("r2", 1, [ev("rget", "rx.py:30", chan="x1", ord=c(0), field=0, var="v1", w=32),
                    ev("rget", "rx.py:31", chan="x2", ord=c(0), field=0, var="v2", w=32),
                    iff(cmp("eq", b("and", var("v1"), var("v2")), c(1)), [gstore("out", c(0), "rx.py:32")]),
                    iff(pid_is(0), [gstore("out", c(0), "rx.py:33")])])],
    [inp("only", intended_writes={"out": "all"}, capacity={"ctas": 5})],
)  # fmt: skip
FIX["ticket_relay_cx"]["representative"] = ["claims"]
FIX["ticket_alias_cx"] = kernel(
    "ticket_alias_cx", 4, [],
    [tensor("cnt", 2, sync=32), tensor("out", 4, role="output")],
    [role("w", 1, [claim("cnt", "k", "ax.py:10"),
                   {"op": "let", "var": "a", "expr": var("k"), "loc": "ax.py:11"},
                   ev("gclaim", "ax.py:12", tensor="cnt", index=c(1), value=c(1), var="k", w=32),
                   {"op": "let", "var": "o", "expr": cmp("eq", var("a"), c(3)), "loc": "ax.py:13"},
                   iff(var("o", 1), [gstore("out", pid(), "ax.py:14")])])],
    [inp("only", intended_writes={"out": [[3, 4]]}, capacity={"ctas": 4})],
)  # fmt: skip
FIX["ticket_alias_cx"]["representative"] = ["claims"]


def fixtures():
    return FIX


def main():
    write(fixtures())


if __name__ == "__main__":
    main()
