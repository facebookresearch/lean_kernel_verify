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
# barrier of every thread of the CTA, whose one instance role o, which then exits, made before):
# the turns are free, PASS. After the claim, a cluster barrier round (MODE 1), a claim on
# another word (MODE 2), a named barrier role o shares (MODE 3), a tagged store (MODE 4) or the
# second instance of a lockstep barrier role o syncs on twice (lockstep_needed) may order the
# claims: a limit of the model, as for CTAs in a sync group (grouped).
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
    return b("or", mode_is(6), mode_is(7), 1)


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
                   iff(mode_is(3), [NB1]),
                   iff(mode_is(4), [store("mail", pid(), 1 << 32, "cq.py:22")]),
                   iff(mode_is(5), [NB2]),
                   iff(lockstep(), [NB3])]),
     role("o", 1, [iff(mode_is(3), [dict(NB1, loc="cq.py:40")]),
                   iff(lockstep(), [dict(NB3, loc="cq.py:41")]),
                   iff(mode_is(7), [dict(NB3, loc="cq.py:42")])])],
    [inp(name, {"MODE": m}, intended_writes={"out": "all"}, capacity={"ctas": 4})
     for name, m in (("quiet", 0), ("barrier_after", 1), ("claim_after", 2),
                     ("shared_bar_after", 3), ("tag_after", 4), ("private", 5),
                     ("lockstep_after", 6), ("lockstep_needed", 7))]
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


def fixtures():
    return FIX


def main():
    write(fixtures())


if __name__ == "__main__":
    main()
