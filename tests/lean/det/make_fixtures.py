# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Writes the P2 determinism fixtures of tests/lean/det (kir.md change 51; P0 KIRs with
`determinism`, lean/KV/Spec/Determinism.lean), one KIR per group of inputs:

  reduce   P2-1 without clusters or sync tensors: float adds from two CTAs (FAIL) and one
           (PASS), integer adds (PASS), an integer add and max (FAIL: they do not commute),
           adds of both signs (PASS), a store and an add (FAIL), an add without `red`
           (UNDECIDED), TMA reduces f32 (FAIL) and s32 (PASS), two roles of one CTA
           (UNDECIDED: the CTA's barriers may order them); one thread's TMA reduces of one box
           (`issuer`): a cp.async.bulk.wait_group 0 between them (PASS), a .read wait only
           (FAIL), none (FAIL), two issuers (UNDECIDED)
  sync     P2-1 with clusters of 2 and a sync tensor: float adds in one cluster (UNDECIDED)
           and in two (FAIL: no release or acquire), one write released and the other
           acquired (UNDECIDED), both only released (FAIL)
  sched    P2-2 groups of CLC schedule inputs (`<name>@clc:<s>`; a CTA writes the tile its
           schedule entry names): the same writes (PASS), at another line (PASS, a note), a
           tile written twice (FAIL), a stopped run, the reference's (UNDECIDED) and another's
           (UNDECIDED); an input of no group (no P2-2); P2-3: a store of an atomic's result
           (FAIL), masked out (PASS), on some paths (UNDECIDED)

    python3 -I tests/lean/det/make_fixtures.py OUT_DIR    (writes OUT_DIR/<fixture>.kir.json)

tests/lean/run_all.sh writes them into $LKV_TEST_OUT/gen/det and checks them there.
"""

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.dont_write_bytecode = True  # keep the source tree free of __pycache__
sys.path.insert(0, str(HERE.parent))
from kirgen import b, c, cmp, ev, if_, role, var, write  # noqa: E402

PID = {"e": "pid", "axis": 0, "w": 32}


def offs(base, mask=None):
    """base + range(0, 4) as an i64 TExpr (the offsets of a 4-lane access)."""
    lanes = {"t": "bin", "o": "add", "shape": [4], "w": 32, "b": {"t": "range", "start": 0, "end": 4, "shape": [4], "w": 32},
             "a": {"t": "splat", "shape": [4], "w": 32, "a": base}}  # fmt: skip
    return {"t": "ext", "signed": True, "shape": [4], "w": 64, "a": lanes}


def write_ev(kind, tensor, loc, base=None, mask=None, **f):
    return ev(kind, loc, tensor=tensor, offsets=offs(base or c(0)), mask=mask, **f)


def tensor(name, n, role_="workspace", **f):
    return {"name": name, "kind": "global", "elem_bytes": 4, "shape": [c(n)], "strides": [c(1)],
            "segments": None, "role": role_, "metadata": False, **f}  # fmt: skip


def kernel(name, params, tensors, roles, inputs, **top):
    return {"kir_version": 1, "kernel": name, "source": f"tests/lean/det/{name}", "ir": "ptx",
            "grid": [var("G"), c(1), c(1)], "params": [{"name": p, "type": "i32"} for p in ["G", *params]],
            "tensors": tensors, "barriers": [], "roles": roles,
            "case": {"name": name, "inputs": inputs}, "determinism": True, **top}  # fmt: skip


def inp(name, metadata=None, extra=None, **params):
    return {"name": name, "params": params, "metadata": metadata or {}, "intended_writes": {},
            **(extra or {})}  # fmt: skip


def mode(k, then, loc):
    return if_(cmp("eq", var("MODE"), c(k)), then, [], loc)


def by_pid(i, then, els, loc):
    return if_(cmp("eq", PID, c(i)), then, els, loc)


FIX = {}

# reduce: MODE selects what every CTA writes to acc[0, 4) (rd.py:<10 + MODE>).
D = {"name": "d", "kind": "desc", "elem_bytes": 4, "shape": [c(4)], "strides": [c(1)],
     "segments": None, "role": "workspace", "metadata": False, "box": [4]}  # fmt: skip


def red(r, loc):
    return write_ev("gatomic", "acc", loc, **({"red": r} if r else {}))


def tma(r, loc, issuer=None):
    return ev("tma_reduce", loc, desc="d", coords=[c(0)], red=r,
              **({"issuer": c(issuer)} if issuer is not None else {}))  # fmt: skip


def bulk(mid, second):
    """Two TMA reduces of one box by issuer 32 (the elected lane of warp 0), then `second`,
    each followed by a commit; `mid` between them."""
    commit = ev("bulk_commit", "rd.py:23")
    return [
        tma("add.f32", "rd.py:22", 32),
        commit,
        *mid,
        tma("add.f32", "rd.py:25", second),
        commit,
    ]


def bulk_wait(read):
    return ev("bulk_wait", "rd.py:24", n=0, read=read)


FIX["reduce"] = kernel(
    "reduce", ["MODE"], [tensor("acc", 4), D],
    [role("r", 1, [mode(0, [red("add.f32", "rd.py:10")], "rd.py:9"),
                   mode(1, [red("add.u32", "rd.py:11")], "rd.py:9"),
                   mode(2, [by_pid(0, [red("add.u32", "rd.py:12")], [red("max.u32", "rd.py:13")], "rd.py:9")], "rd.py:9"),
                   mode(3, [by_pid(0, [red("add.u32", "rd.py:14")], [red("add.s32", "rd.py:15")], "rd.py:9")], "rd.py:9"),
                   mode(4, [by_pid(0, [write_ev("gstore", "acc", "rd.py:16")], [red("add.u32", "rd.py:17")], "rd.py:9")], "rd.py:9"),
                   mode(5, [red(None, "rd.py:18")], "rd.py:9"),
                   mode(6, [tma("add.f32", "rd.py:19")], "rd.py:9"),
                   mode(7, [tma("add.s32", "rd.py:20")], "rd.py:9"),
                   mode(8, [red("add.f32", "rd.py:21")], "rd.py:9"),
                   mode(9, bulk([bulk_wait(False)], 32), "rd.py:9"),
                   mode(10, bulk([bulk_wait(True)], 32), "rd.py:9"),
                   mode(11, bulk([], 32), "rd.py:9"),
                   mode(12, bulk([bulk_wait(False)], 1), "rd.py:9")]),
     role("b", 1, [mode(8, [red("add.f32", "rd.py:31")], "rd.py:30")])],
    [inp("float_two_ctas", G=2, MODE=0), inp("float_one_cta", G=1, MODE=0),
     inp("int_add", G=2, MODE=1), inp("add_max", G=2, MODE=2), inp("add_signs", G=2, MODE=3),
     inp("store_add", G=2, MODE=4), inp("unknown_red", G=2, MODE=5),
     inp("tma_f32", G=2, MODE=6), inp("tma_s32", G=2, MODE=7), inp("two_roles", G=1, MODE=8),
     inp("bulk_waited", G=1, MODE=9), inp("bulk_read_wait", G=1, MODE=10),
     inp("bulk_same_thread", G=1, MODE=11), inp("bulk_two_issuers", G=1, MODE=12)],
)  # fmt: skip

# sync: clusters of 2 CTAs, sync tensor mail. MODE 0: every CTA adds; MODE 1: CTA 0 adds and
# then stores tag 1 (a release), CTA 2 takes tag 1 (an acquire) and then adds; MODE 2: CTAs 0
# and 2 add and then store a tag.
ADD = red("add.f32", "sy.py:10")


def gsig(i, loc):
    return ev("gsig", loc, tensor="mail", index=c(i), value=c((1 << 32) | 2, 64))


GWAIT = ev("gwait", "sy.py:20", tensor="mail", index=c(0), target=c(1))
CAP = {"capacity": {"ctas": 4, "clusters": 2}}
FIX["sync"] = kernel(
    "sync", ["MODE"], [tensor("acc", 4), tensor("mail", 2, sync={"width": 64}, elem_bytes=8)],
    [role("r", 1, [mode(0, [ADD], "sy.py:9"),
                   mode(1, [by_pid(0, [ADD, gsig(0, "sy.py:11")], [by_pid(2, [GWAIT, dict(ADD, loc="sy.py:21")], [], "sy.py:19")], "sy.py:9")], "sy.py:9"),
                   mode(2, [by_pid(0, [ADD, gsig(0, "sy.py:11")], [by_pid(2, [dict(ADD, loc="sy.py:21"), gsig(1, "sy.py:22")], [], "sy.py:19")], "sy.py:9")], "sy.py:9")])],
    [inp("one_cluster", extra=CAP, G=2, MODE=0), inp("two_clusters", extra=CAP, G=4, MODE=0),
     inp("acquired", extra=CAP, G=4, MODE=1), inp("released", extra=CAP, G=4, MODE=2)],
    cluster=[2, 1, 1],
)  # fmt: skip

# sched: MODE 0, P2-2: CTA p writes out[4t, 4t + 4) for t = tiles[p * S] (a schedule is the
# metadata `tiles`); with ALT a CTA writes a tile not its own (a stolen one) at another line.
# MODE 1 and 2, P2-3: a store of an atomic's result under `N > 0` lanes, on every path or (2)
# on some.
T = b("mul", var("t"), c(4))
STOLEN = b("and", cmp("ne", var("ALT"), c(0)), cmp("ne", var("t"), PID), 1)
ND = {"nondet": "the result of atom.global.add.u32 at sc.py:30"}
MASK = {"t": "cmp", "o": "slt", "shape": [4], "w": 1, "a": {"t": "range", "start": 0, "end": 4, "shape": [4], "w": 32},
        "b": {"t": "splat", "shape": [4], "w": 32, "a": var("N")}}  # fmt: skip
FIX["sched"] = kernel(
    "sched", ["MODE", "S", "ALT", "N"],
    [tensor("tiles", 2, "input", metadata=True), tensor("out", 8), tensor("out2", 4)],
    [role("r", 1, [mode(0, [{"op": "let", "var": "t", "expr": {"e": "load", "tensor": "tiles", "index": [b("mul", PID, var("S"))], "w": 32}, "loc": "sc.py:10"},
                            if_(STOLEN, [write_ev("gstore", "out", "sc.py:13", T)], [write_ev("gstore", "out", "sc.py:11", T)], "sc.py:12")], "sc.py:9"),
                   mode(1, [write_ev("gstore", "out2", "sc.py:31", mask=MASK, **ND)], "sc.py:9"),
                   mode(2, [write_ev("gstore", "out2", "sc.py:32", **ND, nondet_maybe=True)], "sc.py:9")])],
    [inp(f"{g}@clc:{s}", {"tiles": tl}, G=2, MODE=0, S=sc, ALT=alt, N=0)
     for g, alt, scheds in (("same", 0, (("none", [0, 1], 1), ("greedy", [1, 0], 1))),
                            ("moved", 1, (("none", [0, 1], 1), ("greedy", [1, 0], 1))),
                            ("twice", 0, (("none", [0, 1], 1), ("greedy", [1, 1], 1))),
                            ("stop", 0, (("bad", [0, 1], 5), ("none", [0, 1], 1))))
     for s, tl, sc in scheds]
    + [inp("plain", {"tiles": [0, 1]}, G=2, MODE=0, S=1, ALT=0, N=0),
       inp("nondet", {"tiles": [0, 1]}, G=1, MODE=1, S=1, ALT=0, N=1),
       inp("nondet_masked", {"tiles": [0, 1]}, G=1, MODE=1, S=1, ALT=0, N=0),
       inp("nondet_maybe", {"tiles": [0, 1]}, G=1, MODE=2, S=1, ALT=0, N=0)],
)  # fmt: skip

if __name__ == "__main__":
    write(FIX)
