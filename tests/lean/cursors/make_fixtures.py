# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Writes the cursor-certificate fixtures of tests/lean/cursors (lean/KV/Cursors.lean): work-index
claims ("cursors") on a KIR with representative claims, whose `#lkv_cursors` line enumerates
every order of the fetch-adds: certified orders (one word, claim counts that differ between
orders, two words, a claimer relaying its item to the CTAs of its cluster, two claiming roles in
one CTA), defects that only a non-representative order has (each caught by one leaf check: a
double write, a stopped role, a different add, an open handoff read, a handoff read with no
record, a written metadata element, a take), a FAIL of the representative run (it stays), a
representative run that fails, refused shapes (takes, a reset of the claimed word, a start value
other than 0) and the cap (by the estimate and by the node count).

    python3 -I tests/lean/cursors/make_fixtures.py OUT_DIR    (writes OUT_DIR/<fixture>.kir.json)

tests/lean/run_all.sh writes them into $LKV_TEST_OUT/gen/cursors, checks them there and compares
their enumerations with a brute force (enumerate.py).
"""

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.dont_write_bytecode = True  # keep the source tree free of __pycache__
sys.path.insert(0, str(HERE.parent))
from kirgen import b, c, cmp, ev, for_, if_, role, var, write  # noqa: E402


def pid():
    return {"e": "pid", "axis": 0, "w": 32}


def iff(cond, then, els=None, loc="k.py:1"):
    return if_(cond, then, els or [], loc)


def let(x, e, loc):
    return {"op": "let", "var": x, "expr": e, "loc": loc}


def gstore(t, off, loc):
    return ev("gstore", loc, tensor=t, offsets={"t": "splat", "a": off, "shape": [1], "w": 32},
              mask=None)  # fmt: skip


def claim(t, var_, loc, add=1):
    return ev("gclaim", loc, tensor=t, index=c(0), value=c(add), var=var_, w=32)


def tensor(name, n, sync=None, role="workspace"):
    t = {"name": name, "kind": "global", "elem_bytes": 4, "shape": [n if isinstance(n, dict) else c(n)],
         "strides": [c(1)], "segments": None, "role": role, "metadata": False}  # fmt: skip
    if sync:
        t.update(sync={"width": sync}, elem_bytes=sync // 8)
    return t


def kernel(name, grid, params, tensors, roles, inputs, barriers=()):
    return {"kir_version": 1, "kernel": name, "source": f"tests/lean/cursors/{name}", "ir": "ptx",
            "grid": [c(grid), c(1), c(1)], "params": [{"name": p, "type": "i32"} for p in params],
            "tensors": tensors, "barriers": list(barriers), "roles": roles,
            "case": {"name": name, "inputs": inputs}, "representative": ["claims"]}  # fmt: skip


def inp(name, params, **extra):
    return {"name": name, "params": params, **extra}


def mode(k):
    return cmp("eq", var("MODE"), c(k))


def lt(x, y):
    return cmp("slt", x, y)


FIX = {}


# cursor: each CTA claims items k from ctr until k runs past N, storing out[k] (each item once).
# MODE 0: PASS on every order (certified); MODE 1: CTA 1 also stores out[k] when it claims item
# 0, which the representative order (CTA 0 first) never gives it (a double write in other orders
# only: not certified); MODE 2: CTA 0 does so (a FAIL of the representative run, which stays);
# MODE 3: CTA 1 stops claiming after its first item, so the claims skip values (the
# representative run fails: no certificate, its verdicts stay undecided); MODE 4: CTA 1 assumes
# its item is not 0, so in the orders that give it item 0 its role stops there (an incomplete
# run: not certified); MODE 5: CTA 1's claim right after it claimed item 0 adds 2, not 1 (the
# claims of such orders read no chain j x 1: not certified).
def cursor_loop(loc):
    extra = b("or", b("and", mode(1), cmp("eq", pid(), c(1)), 1),
              b("and", mode(2), cmp("eq", pid(), c(0)), 1), 1)  # fmt: skip
    step = b(
        "and",
        mode(5),
        b("and", cmp("eq", pid(), c(1)), cmp("eq", var("prev"), c(0)), 1),
        1,
    )
    add = {"e": "select", "c": step, "a": c(2), "b": c(1), "w": 32}
    return {"op": "while", "cond": cmp("ne", var("go"), c(0)), "max_iters": 64, "loc": loc,
            "body": [ev("gclaim", loc, tensor="ctr", index=c(0), value=add, var="k", w=32),
                     let("prev", var("k"), loc),
                     iff(lt(var("k"), var("N")),
                         [gstore("out", var("k"), loc),
                          iff(b("and", extra, cmp("eq", var("k"), c(0)), 1), [gstore("out", var("k"), loc)]),
                          iff(b("and", mode(3), cmp("eq", pid(), c(1)), 1), [let("go", c(0), loc)]),
                          iff(b("and", mode(4), cmp("eq", pid(), c(1)), 1),
                              [{"op": "assume", "cond": cmp("ne", var("k"), c(0)), "msg": "item 0 is not CTA 1's",
                                "loc": loc}])],
                         [let("go", c(0), loc)])]}  # fmt: skip


def cursor(name, grid, n, modes):
    names = {
        0: "every_order",
        1: "other_order_twice",
        2: "representative_twice",
        3: "stops_early",
        4: "assume_other_order",
        5: "add_other_order",
    }
    return kernel(
        name, grid, ["N", "MODE"], [tensor("ctr", 1, sync=32), tensor("out", n, role="output")],
        [role("w", 1, [let("go", c(1), "cu.py:9"), let("prev", c(1), "cu.py:9"), cursor_loop("cu.py:10")])],
        [inp(names[m], {"N": n, "MODE": m}, intended_writes={"out": [[0, n]]}, capacity={"ctas": grid})
         for m in modes],
    )  # fmt: skip


FIX["cursor"] = cursor("cursor", 2, 3, [0, 1, 2, 3, 4, 5])
# add_other_order_alone: MODE 5 with `out` unchecked, so P0-3 checks nothing and only the leaf's
# claim chain (`checkRun`) refuses the orders whose claims add 2
FIX["cursor"]["case"]["inputs"].append(
    inp("add_other_order_alone", {"N": 3, "MODE": 5}, intended_writes={"out": "unchecked"},
        capacity={"ctas": 2})
)  # fmt: skip
# grouped: the two CTAs synchronize outside the model (a protocol region), so the representative
# turns may contradict that order: the representative run fails and gets no certificate (its
# UNDECIDEDs stay; the enumeration would not need the turns, but the certificate keeps only what
# the representative run decided)
FIX["cursor"]["case"]["inputs"].append(
    inp("grouped", {"N": 3, "MODE": 0}, intended_writes={"out": [[0, 3]]}, capacity={"ctas": 2},
        sync_groups=[[0, 1]])
)  # fmt: skip
FIX["cursor3"] = cursor("cursor3", 3, 2, [0])


# counts: as the FA backward's ClusterSeqScheduler: CTA p starts with item p and claims item
# G + k (G = 2 CTAs) while that is below G + M; so the claim counts of the two CTAs swap between
# orders (2 and 1, or 1 and 2). MODE 0: each item once (certified); MODE 1: CTA 1 stores item G
# twice, which it only gets when it claims first (not certified).
def counts():
    item = b("add", c(2), var("k"))
    work = [gstore("out", var("item"), "ct.py:12"),
            iff(b("and", mode(1), b("and", cmp("eq", pid(), c(1)), cmp("eq", var("item"), c(2)), 1), 1),
                [gstore("out", var("item"), "ct.py:13")])]  # fmt: skip
    loop = {"op": "while", "cond": cmp("ne", var("go"), c(0)), "max_iters": 16, "loc": "ct.py:10",
            "body": [claim("ctr", "k", "ct.py:11"), let("item", item, "ct.py:11"),
                     iff(lt(var("k"), var("M")), work, [let("go", c(0), "ct.py:14")])]}  # fmt: skip
    return kernel(
        "counts", 2, ["M", "MODE"], [tensor("ctr", 1, sync=32), tensor("out", 3, role="output")],
        [role("w", 1, [gstore("out", pid(), "ct.py:9"), let("go", c(1), "ct.py:9"), loop])],
        [inp(n, {"M": 1, "MODE": m}, intended_writes={"out": [[0, 3]]}, capacity={"ctas": 2})
         for m, n in enumerate(["swapped_counts", "swapped_twice"])],
    )  # fmt: skip


FIX["counts"] = counts()


# words: CTA 1's role claims w2 and then w, CTA 0's claims w; each stores out at its value of w
# (each item once). MODE 1: CTA 1 also stores out[1] when its claim on w reads 0, which it reads
# only when its claim on w comes first, after its claim on w2 (not certified: the next value of
# w must go to every frontier claim, including the ones a claim on another word comes first in).
def words():
    one = iff(cmp("eq", pid(), c(1)), [claim("w2", "j", "wd.py:10"), claim("w", "k", "wd.py:11"),
                                        gstore("out", var("k"), "wd.py:12"),
                                        iff(b("and", mode(1), cmp("eq", var("k"), c(0)), 1),
                                            [gstore("out", c(1), "wd.py:13")])],
              [claim("w", "k", "wd.py:20"), gstore("out", var("k"), "wd.py:21")], "wd.py:9")  # fmt: skip
    return kernel(
        "words", 2, ["MODE"],
        [tensor("w", 1, sync=32), tensor("w2", 1, sync=32), tensor("out", 2, role="output")],
        [role("w", 1, [one])],
        [inp(n, {"MODE": m}, intended_writes={"out": [[0, 2]]}, capacity={"ctas": 2})
         for m, n in enumerate(["two_words", "first_on_w"])],
    )  # fmt: skip


FIX["words"] = words()


# relay: as the FA backward's ClusterSeqScheduler relaying its item: in each cluster of 2 CTAs,
# rank 0's scheduler claims item k from ctr each round and st.async's min(k, N) into channel
# `tile` of both CTAs of its cluster (the stop marker N past the end), after the round before's
# acks; each CTA's consumer waits on its `full`, reads the tile and stores out[2 t + rank] while t
# is below N (each element once). MODE 1: CTA 3 (rank 1 of cluster 1) also stores out[2 t + 1]
# when its tile is 0, which cluster 1 only gets when its claim comes first: the defect is in a
# CTA that does not claim (not certified only if that CTA is evaluated again). MODE 2: cluster 1's
# scheduler skips the ack wait of the round after it claims item 0, which only orders where it
# claims first give it, so its next put may overwrite a tile before a consumer reads it (an open
# handoff read in such orders: not certified). Its skipped wait also breaks the parity order of
# the scheduler's waits, which P0-4 reports in such orders; MODE 3 skips it as MODE 2 does while
# role z's wait of parity 2 makes P0-4 FAIL on every order, so P0-4 holds on no run and only the
# open handoff read refuses the order.
def relay():
    rank = b("urem", pid(), c(2))
    r = var("r")

    def remote(e, d):
        return {**e, "cta": c(d)}

    tile = {
        "e": "select",
        "c": lt(var("k"), var("N")),
        "a": var("k"),
        "b": var("N"),
        "w": 32,
    }
    skip = b(
        "and",
        b("or", mode(2), mode(3), 1),
        b("and", cmp("eq", pid(), c(2)), cmp("eq", var("k"), c(0)), 1),
        1,
    )
    ack = ev(
        "wait", "rl.py:4", bar="ack", idx=c(0), parity=b("xor", b("and", r, c(1)), c(1))
    )
    sched = [iff(cmp("eq", var("skip"), c(0)), [ack], loc="rl.py:4"),
             claim("ctr", "k", "rl.py:5"), let("tile", tile, "rl.py:5"),
             let("skip", {"e": "select", "c": skip, "a": c(1), "b": c(0), "w": 32}, "rl.py:5")]  # fmt: skip
    for d in (0, 1):
        sched += [ev("expect_tx", "rl.py:6", bar="full", idx=c(0), bytes=c(4), cta=c(d)),
                  remote(ev("arrive", "rl.py:6", bar="full", idx=c(0), n=1), d),
                  ev("complete_tx", "rl.py:7", bar="full", idx=c(0), bytes=c(4), cta=c(d)),
                  ev("handoff_put", "rl.py:7", chan="tile", value=var("tile"), cta=c(d), bar="full", idx=c(0))]  # fmt: skip
    sched.append(
        iff(cmp("sge", var("k"), var("N")), [let("go", c(0), "rl.py:8")], loc="rl.py:8")
    )
    twice = b(
        "and",
        mode(1),
        b("and", cmp("eq", pid(), c(3)), cmp("eq", var("t"), c(0)), 1),
        1,
    )
    store = gstore("out", b("add", b("mul", var("t"), c(2)), rank), "rl.py:14")
    cons = [ev("wait", "rl.py:12", bar="full", idx=c(0), parity=b("and", r, c(1))),
            ev("handoff_get", "rl.py:13", chan="tile", var="t"),
            iff(lt(var("t"), var("N")),
                [store, iff(twice, [dict(store, loc="rl.py:15")], loc="rl.py:15"),
                 remote(ev("arrive", "rl.py:16", bar="ack", idx=c(0), n=1), 0)],
                [let("cgo", c(0), "rl.py:17")], "rl.py:13")]  # fmt: skip
    roles = [
        role("sched", 1, [let("go", c(1), "rl.py:2"), let("skip", c(0), "rl.py:2"),
                          iff(cmp("eq", rank, c(0)),
                              [for_("r", c(0), var("T"), [iff(cmp("ne", var("go"), c(0)), sched, loc="rl.py:3")],
                                    "rl.py:3")], loc="rl.py:2")]),
        role("cons", 1, [let("cgo", c(1), "rl.py:10"),
                         for_("r", c(0), var("T"), [iff(cmp("ne", var("cgo"), c(0)), cons, loc="rl.py:11")],
                              "rl.py:11")]),
        role("z", 1, [iff(mode(3), [ev("wait", "rl.py:20", bar="never", idx=c(0), parity=c(2))], loc="rl.py:20")]),
    ]  # fmt: skip
    k = kernel(
        "relay", 4, ["N", "T", "MODE"], [tensor("ctr", 1, sync=32), tensor("out", 4, role="output")],
        roles,
        [inp(n, {"N": 2, "T": 6, "MODE": m}, intended_writes={"out": "all"}, capacity={"ctas": 4})
         for m, n in enumerate(["relayed", "peer_twice", "skip_ack", "skip_ack_alone"])],
        barriers=[{"name": "full", "count": c(1), "num": c(1)}, {"name": "ack", "count": c(2), "num": c(1)},
                  {"name": "never", "count": c(1), "num": c(1)}],
    )  # fmt: skip
    k["cluster"] = [2, 1, 1]
    return k


FIX["relay"] = relay()


# refused: CTAs 0 and 1 claim items from ctr until past N, storing out at each. MODE 0: CTA 2
# (no claimer) stores tag 1 to mail and CTA 0 takes it after its claims (a value one CTA reads
# from another's store: refused); MODE 1: the CTA whose claim reads the last value, N + 1, resets
# ctr to 0 after it (a claimed word also stored to: refused). The representative run of both
# completes (its verdicts stay undecided).
def refused():
    loop = {"op": "while", "cond": cmp("ne", var("go"), c(0)), "max_iters": 64, "loc": "rf.py:10",
            "body": [claim("ctr", "k", "rf.py:11"),
                     iff(lt(var("k"), var("N")), [gstore("out", var("k"), "rf.py:12")],
                         [let("go", c(0), "rf.py:13")])]}  # fmt: skip
    store = ev("gsig", "rf.py:20", tensor="mail", index=c(0), value=c(1 << 32, 64))
    take = ev("gwait", "rf.py:21", tensor="mail", index=c(0), target=c(1))
    reset = ev("gsig", "rf.py:22", tensor="ctr", index=c(0), value=c(0, 32))
    claimer = [let("go", c(1), "rf.py:9"), loop,
               iff(b("and", mode(0), cmp("eq", pid(), c(0)), 1), [take], loc="rf.py:21"),
               iff(b("and", mode(1), cmp("eq", var("k"), b("add", var("N"), c(1))), 1), [reset], loc="rf.py:22")]  # fmt: skip
    body = [let("k", c(0), "rf.py:8"),
            iff(lt(pid(), c(2)), claimer, [iff(mode(0), [store], loc="rf.py:20")], "rf.py:8")]  # fmt: skip
    return kernel(
        "refused", 3, ["N", "MODE"],
        [tensor("ctr", 1, sync=32), tensor("mail", 1, sync=64), tensor("out", 2, role="output")],
        [role("w", 1, body)],
        [inp(n, {"N": 2, "MODE": m}, intended_writes={"out": [[0, 2]]}, capacity={"ctas": 3})
         for m, n in enumerate(["with_take", "with_reset"])],
    )  # fmt: skip


FIX["refused"] = refused()

# cap: 4 CTAs over 6 items: the representative run's claim counts (3, 3, 2, 2) give 25200 orders,
# more than the certificate's cap, so it refuses before evaluating any order; cap_nodes: 2 CTAs
# over 7 items: those counts (5, 4) give 126 orders, within the cap, but the 256 claim orders
# take 767 node evaluations, so the enumeration stops at the cap
FIX["cap"] = cursor("cap", 4, 6, [0])
FIX["cap_nodes"] = cursor("cap_nodes", 2, 7, [0])


# Leaf guards (G1-A's review): each defect occurs only in orders where CTA 1 claims item 0, which
# the representative order never gives it; the representative run passes everything.
# meta_written: CTAs 0 and 1 store out[k + meta[0]] (meta: a metadata tensor the launch may
# write, contents [0]); CTA 1 writes meta[0] after claiming item 0, so CTA 0's later load may read
# the written value: such a leaf is refused by checkMetaWritten (KIR change 41).
# take_zero: CTA 1 stores tag 1 to mail[0] after claiming item 0, and CTA 0 takes tag 0 of mail[0]
# after claiming item 1: on the GPU the take may run after the store and never return; a cursor
# run evaluates one pass, which knows no tagged store, so only the leaf's take check refuses it.
def guard(name, tensors, extra, metadata=None):
    def loop(body, loc):
        return {"op": "while", "cond": cmp("ne", var("go"), c(0)), "max_iters": 16, "loc": loc,
                "body": [claim("ctr", "k", loc),
                         iff(lt(var("k"), var("N")), body, [let("go", c(0), loc)])]}  # fmt: skip

    ins = inp("only", {"N": 2}, intended_writes={"out": [[0, 2]]}, capacity={"ctas": 2})
    if metadata:
        ins["metadata"] = metadata
    return kernel(name, 2, ["N"], [tensor("ctr", 1, sync=32), tensor("out", 3, role="output"), *tensors],
                  [role("w", 1, [let("go", c(1), "gd.py:9"), loop(extra, "gd.py:10")])], [ins])  # fmt: skip


def item(cta, k):
    return b("and", cmp("eq", pid(), c(cta)), cmp("eq", var("k"), c(k)), 1)


META = {"name": "meta", "kind": "global", "elem_bytes": 4, "shape": [c(1)], "strides": [c(1)],
        "segments": None, "role": "workspace", "metadata": True, "metadata_written": True}  # fmt: skip
FIX["meta_written"] = guard(
    "meta_written", [META],
    [gstore("out", b("add", var("k"), {"e": "load", "tensor": "meta", "index": [c(0)], "w": 32}), "mw.py:12"),
     iff(item(1, 0), [gstore("meta", c(0), "mw.py:13")])],
    metadata={"meta": [0]},
)  # fmt: skip
FIX["take_zero"] = guard(
    "take_zero", [tensor("mail", 1, sync=64)],
    [gstore("out", var("k"), "tz.py:12"),
     iff(item(1, 0), [ev("gsig", "tz.py:13", tensor="mail", index=c(0), value=c(1 << 32, 64))]),
     iff(item(0, 1), [ev("gwait", "tz.py:14", tensor="mail", index=c(0), target=c(0))])],
)  # fmt: skip


# roles: two claiming roles in one CTA. Role a of each CTA claims items from ctr until past N,
# storing out[k], and relays its first item to role b, which claims once more (storing out[u] if
# u is below N) when that item is not the CTA's pid: never in the representative order (CTA 0's
# first item is 0, CTA 1's 1). Certified with claim pins keyed by role: a pin keyed by CTA only
# would give role b's claim role a's first position.
def roles():
    loop = {
        "op": "while",
        "cond": cmp("ne", var("go"), c(0)),
        "max_iters": 16,
        "loc": "ro.py:10",
        "body": [
            claim("ctr", "k", "ro.py:11"),
            iff(
                cmp("eq", var("first"), c(-1)),
                [let("first", var("k"), "ro.py:11")],
                loc="ro.py:11",
            ),
            iff(
                lt(var("k"), var("N")),
                [gstore("out", var("k"), "ro.py:12")],
                [let("go", c(0), "ro.py:13")],
                "ro.py:12",
            ),
        ],
    }
    a = [
        let("go", c(1), "ro.py:9"),
        let("first", c(-1), "ro.py:9"),
        loop,
        ev("rput", "ro.py:14", chan="item", ord=c(0), field=0, value=var("first")),
    ]
    bb = [
        ev("rget", "ro.py:20", chan="item", ord=c(0), field=0, var="v", w=32),
        iff(
            cmp("ne", var("v"), pid()),
            [
                claim("ctr", "u", "ro.py:21"),
                iff(
                    lt(var("u"), var("N")),
                    [gstore("out", var("u"), "ro.py:22")],
                    loc="ro.py:22",
                ),
            ],
            loc="ro.py:21",
        ),
    ]
    return kernel(
        "roles", 2, ["N"], [tensor("ctr", 1, sync=32), tensor("out", 2, role="output")],
        [role("a", 1, a), role("b", 1, bb)],
        [inp("two_roles", {"N": 2}, intended_writes={"out": [[0, 2]]}, capacity={"ctas": 2})],
    )  # fmt: skip


FIX["roles"] = roles()


# missing_record: in each CTA the scheduler role claims items from ctr and hands each over to the
# consumer role (a handoff through `full`, released through `empty`), then the stop marker N; the
# consumer stores out[t] for each item below N. MODE 1: CTA 1's consumer, when its items were 0
# and then 2 (never in the representative order, nor in the first pass of the representative run,
# where every CTA reads 0, 1, 2), reads one round more, which the scheduler never puts (a
# hang on the GPU; the read's value unused): no record, so the order is not certified. Role z
# waits on a slot no role arrives on (a P0-2 FAIL on every order), so P0-2, which would also catch
# the extra wait, holds on no run and only the missing record refuses the order.
def missing_record():
    r = var("r")
    tile = {
        "e": "select",
        "c": lt(var("k"), var("N")),
        "a": var("k"),
        "b": var("N"),
        "w": 32,
    }
    sched = [
        ev(
            "wait",
            "mr.py:4",
            bar="empty",
            idx=c(0),
            parity=b("xor", b("and", r, c(1)), c(1)),
        ),
        claim("ctr", "k", "mr.py:5"),
        ev("handoff_put", "mr.py:6", chan="tile", value=tile),
        ev("arrive", "mr.py:7", bar="full", idx=c(0), n=1),
        iff(
            cmp("sge", var("k"), var("N")), [let("go", c(0), "mr.py:8")], loc="mr.py:8"
        ),
    ]
    first = iff(
        cmp("eq", r, c(0)), [let("first", var("t"), "mr.py:13")], loc="mr.py:13"
    )
    second = iff(
        cmp("eq", r, c(1)), [let("second", var("t"), "mr.py:13")], loc="mr.py:13"
    )
    cons = [
        ev("wait", "mr.py:12", bar="full", idx=c(0), parity=b("and", r, c(1))),
        ev("handoff_get", "mr.py:13", chan="tile", var="t"),
        first,
        second,
        iff(
            lt(var("t"), var("N")),
            [
                gstore("out", var("t"), "mr.py:14"),
                ev("arrive", "mr.py:15", bar="empty", idx=c(0), n=1),
            ],
            [let("cgo", c(0), "mr.py:16"), let("last", r, "mr.py:16")],
            "mr.py:13",
        ),
    ]
    items = b("and", cmp("eq", var("first"), c(0)), cmp("eq", var("second"), c(2)), 1)
    extra = b("and", mode(1), b("and", cmp("eq", pid(), c(1)), items, 1), 1)
    more = iff(
        extra,
        [
            ev(
                "wait",
                "mr.py:18",
                bar="full",
                idx=c(0),
                parity=b("and", b("add", var("last"), c(1)), c(1)),
            ),
            ev("handoff_get", "mr.py:19", chan="tile", var="t2"),
        ],
        loc="mr.py:17",
    )
    roles_ = [
        role(
            "sched",
            1,
            [
                let("go", c(1), "mr.py:2"),
                for_(
                    "r",
                    c(0),
                    var("T"),
                    [iff(cmp("ne", var("go"), c(0)), sched, loc="mr.py:3")],
                    "mr.py:3",
                ),
            ],
        ),
        role(
            "cons",
            1,
            [
                let("cgo", c(1), "mr.py:10"),
                let("first", c(1), "mr.py:10"),
                let("second", c(1), "mr.py:10"),
                let("last", c(0), "mr.py:10"),
                for_(
                    "r",
                    c(0),
                    var("T"),
                    [iff(cmp("ne", var("cgo"), c(0)), cons, loc="mr.py:11")],
                    "mr.py:11",
                ),
                more,
            ],
        ),
        role("z", 1, [ev("wait", "mr.py:30", bar="never", idx=c(0), parity=c(0))]),
    ]
    return kernel(
        "missing_record", 2, ["N", "T", "MODE"], [tensor("ctr", 1, sync=32), tensor("out", 2, role="output")],
        roles_,
        [inp(n, {"N": 2, "T": 6, "MODE": m}, intended_writes={"out": [[0, 2]]}, capacity={"ctas": 2})
         for m, n in enumerate(["read_rounds", "one_round_more"])],
        barriers=[{"name": "full", "count": c(1), "num": c(1)}, {"name": "empty", "count": c(1), "num": c(1)},
                  {"name": "never", "count": c(1), "num": c(1)}],
    )  # fmt: skip


FIX["missing_record"] = missing_record()


# start_value: the cursor's counter is also read as metadata (KIR change 41, as a scheduler's
# counter whose other word the host fills), so the input may give its contents: 0 (the claims'
# start: certified as `cursor`), or 5, which the claims would not start from: a limit of the
# model on every run (a claim on a word the input does not start at 0), so no certificate.
def start_value():
    k = cursor("start_value", 2, 2, [0, 0])
    k["tensors"][0].update(metadata=True, metadata_written=True)
    for i, (name, v) in enumerate([("starts_at_0", 0), ("starts_at_5", 5)]):
        k["case"]["inputs"][i].update(name=name, metadata={"ctr": [v]})
    return k


FIX["start_value"] = start_value()


# leaf_reset: CTAs 0 and 1 claim items from ctr until past N, storing out[k]; CTA 1 resets ctr to 0
# after its last claim when its first item was 0 and its last claim read the last value, N + 1:
# never in the representative order (nor in its first pass), so the representative run passes the
# refusal of stored claimed words. The reset is no defect: it follows the claim that read the top
# value, so in coherence order it follows every claim and none reads it (the representative rule
# for stores accepts it). The certificate refuses it anyway, conservatively, as it refuses every
# claimed word that is also written: the leaf's own check (`storedClaimed`) does.
def leaf_reset():
    reset = b(
        "and",
        cmp("eq", pid(), c(1)),
        b(
            "and",
            cmp("eq", var("first"), c(0)),
            cmp("eq", var("k"), b("add", var("N"), c(1))),
            1,
        ),
        1,
    )
    loop = {
        "op": "while",
        "cond": cmp("ne", var("go"), c(0)),
        "max_iters": 16,
        "loc": "lr.py:10",
        "body": [
            claim("ctr", "k", "lr.py:11"),
            iff(
                cmp("eq", var("first"), c(-1)),
                [let("first", var("k"), "lr.py:11")],
                loc="lr.py:11",
            ),
            iff(
                lt(var("k"), var("N")),
                [gstore("out", var("k"), "lr.py:12")],
                [
                    let("go", c(0), "lr.py:13"),
                    iff(
                        reset,
                        [
                            ev(
                                "gsig",
                                "lr.py:14",
                                tensor="ctr",
                                index=c(0),
                                value=c(0, 32),
                            )
                        ],
                        loc="lr.py:14",
                    ),
                ],
                "lr.py:12",
            ),
        ],
    }
    return kernel(
        "leaf_reset", 2, ["N"], [tensor("ctr", 1, sync=32), tensor("out", 2, role="output")],
        [role("w", 1, [let("go", c(1), "lr.py:9"), let("first", c(-1), "lr.py:9"), loop])],
        [inp("reset_in_other_order", {"N": 2}, intended_writes={"out": [[0, 2]]}, capacity={"ctas": 2})],
    )  # fmt: skip


FIX["leaf_reset"] = leaf_reset()


def fixtures() -> dict:
    return FIX


if __name__ == "__main__":
    write(fixtures())
