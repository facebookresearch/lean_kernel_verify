# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""The static conditions of the ticket certificate (frontend/tickets.py, kir.md change 38),
rule by rule: each KIR below breaks one rule and gets no certificate, each with its reason;
the ticket shapes it is built for (a branch on the compared value, through `let`s, a copy or
an `ext` of the claim, a second word) get one.

    python3 -I tests/lean/ticket_rules.py    (run by tests/lean/run_all.sh)
"""

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.dont_write_bytecode = True
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent.parent / "frontend"))
import tickets  # noqa: E402
from kirgen import c, cmp, ev, if_, role, var  # noqa: E402


def claim(var_, loc, index=None, tensor="cnt"):
    return ev(
        "gclaim", loc, tensor=tensor, index=index or c(0), value=c(1), var=var_, w=32
    )


def let(v, e, loc):
    return {"op": "let", "var": v, "expr": e, "loc": loc}


def store(off, loc):
    return ev("gstore", loc, tensor="out",
              offsets={"t": "splat", "a": off, "shape": [1], "w": 32}, mask=None)  # fmt: skip


def ext(e):
    return {"e": "ext", "signed": False, "a": e, "w": 64}


def kir(*roles, warps=1):
    return {"roles": list(roles), "representative": ["claims"]}


def loop(body, loc="t.py:1"):
    return {"op": "while", "cond": cmp("ne", var("go"), c(0)), "max_iters": 4, "loc": loc,
            "body": body}  # fmt: skip


LAST = cmp("eq", var("k"), c(3))


def part(name, group, body):
    return {**role(name, 1, body), "group": group}


def rput(value, loc, ord_=None):
    return ev("rput", loc, chan="x", ord=ord_ or c(0), field=0, value=value)


def rget(v, loc):
    return ev("rget", loc, chan="x", ord=c(0), field=0, var=v, w=32)


SEL = {"e": "select", "c": LAST, "a": c(1), "b": c(0), "w": 32}


def relayed(group2="g", getter=None, ord_=None):
    """Part w0 relays its ticket's outcome to part w1 of the same split role, which branches
    on it (an outcome crossing parts, kir.md change 38)."""
    getter = getter or [
        rget("o", "r:3"),
        if_(cmp("eq", var("o"), c(1)), [store(c(0), "r:4")], [], "r:5"),
    ]
    return kir(
        part("w0", "g", [claim("k", "r:1"), rput(SEL, "r:2", ord_)]),
        part("w1", group2, getter),
    )


GOOD = {
    "branch": kir(role("w", 1, [claim("k", "a:1"), if_(LAST, [store(c(0), "a:2")], [], "a:3")])),
    "lets": kir(role("w", 1, [claim("k", "b:1"), let("l", LAST, "b:2"),
                              let("n", {"e": "bin", "o": "xor", "a": var("l", 1), "b": c(1, 1), "w": 1}, "b:3"),
                              if_(var("n", 1), [], [store(c(0), "b:4")], "b:5")])),
    "copy_ext": kir(role("w", 1, [claim("k", "c:1"), let("k2", var("k"), "c:2"),
                                  let("k3", ext(var("k2")), "c:3"),
                                  if_(cmp("ne", var("k3", 64), c(3, 64)), [], [store(c(0), "c:4")], "c:5")])),
    "in_loop": kir(role("w", 1, [loop([claim("k", "d:1"), if_(LAST, [store(c(0), "d:2")], [], "d:3")])])),
    "two_words": kir(role("w", 1, [claim("k", "e:1"), if_(LAST, [store(c(0), "e:2")], [], "e:3"),
                                   claim("j", "e:4", tensor="cnt2"),
                                   if_(cmp("eq", var("j"), c(3)), [store(c(1), "e:5")], [], "e:6")])),
    "local_in_branch": kir(role("w", 1, [claim("k", "f:1"),
                                         if_(LAST, [let("t", c(5), "f:2"), store(var("t"), "f:3")], [], "f:4")])),
    "relayed_to_a_part": relayed(),
}  # fmt: skip

BAD = {
    # S1: the claim value used other than in an eq/ne comparison
    "stored": (kir(role("w", 1, [claim("k", "g:1"), store(var("k"), "g:2")])), "other than in an eq/ne"),
    "ordered": (kir(role("w", 1, [claim("k", "h:1"), if_(cmp("sge", var("k"), c(3)), [store(c(0), "h:2")], [], "h:3")])),
                "other than in an eq/ne"),
    "compared_to_claim": (kir(role("w", 1, [claim("k", "i:1"), claim("j", "i:2", tensor="cnt2"),
                                            if_(cmp("eq", var("k"), var("j")), [store(c(0), "i:3")], [], "i:4")])),
                          "other than in an eq/ne"),
    "trunc_alias": (kir(role("w", 1, [claim("k", "j:1"),
                                      if_(cmp("eq", {"e": "trunc", "a": var("k"), "w": 8, "addr": False}, c(3, 8)),
                                          [store(c(0), "j:3")], [], "j:4")])),
                    "other than in an eq/ne"),
    "compared_to_claim_expr": (kir(role("w", 1, [claim("k", "j:5"), claim("j", "j:6", tensor="cnt2"),
                                                 if_(cmp("eq", var("k"), {"e": "bin", "o": "add", "a": var("j"), "b": c(1), "w": 32}),
                                                     [store(c(0), "j:7")], [], "j:8")])),
                               "other than in an eq/ne"),
    "claim_reassigned": (kir(role("w", 1, [claim("k", "k:1"), let("k", c(0), "k:2"),
                                           if_(LAST, [store(c(0), "k:3")], [], "k:4")])),
                         "is assigned"),
    "claim_index": (kir(role("w", 1, [claim("k", "l:1"), claim("j", "l:2", index=var("k"), tensor="cnt2")])),
                    "other than in an eq/ne"),
    # S2: an outcome reaching anything but later lets and ifs of its block
    "outcome_stored": (kir(role("w", 1, [claim("k", "m:1"), let("l", LAST, "m:2"),
                                         store(ext(var("l", 1)), "m:3")])), "outcome variable l read"),
    "outcome_nested": (kir(role("w", 1, [claim("k", "n:1"), let("l", LAST, "n:2"),
                                         if_(cmp("eq", var("go"), c(0)),
                                             [if_(var("l", 1), [store(c(0), "n:3")], [], "n:4")], [], "n:5")])),
                       "outcome variable l read"),
    "outcome_next_iteration": (kir(role("w", 1, [loop([if_(var("l", 1), [store(c(0), "o:1")], [], "o:2"),
                                                       claim("k", "o:3"), let("l", LAST, "o:4")])])),
                               "outcome variable l read"),
    "outcome_after_loop": (kir(role("w", 1, [loop([claim("k", "p:1"), let("l", LAST, "p:2")]),
                                             if_(var("l", 1), [store(c(0), "p:3")], [], "p:4")])),
                           "outcome variable l read"),
    "outcome_twice": (kir(role("w", 1, [claim("k", "q:1"), let("l", LAST, "q:2"), let("l", LAST, "q:3"),
                                        if_(var("l", 1), [store(c(0), "q:4")], [], "q:5")])),
                      "defined twice"),
    "two_outcomes": (kir(role("w", 1, [claim("k", "r:1"), claim("j", "r:2", tensor="cnt2"),
                                       if_({"e": "bin", "o": "and", "a": LAST, "b": cmp("eq", var("j"), c(3)), "w": 1},
                                           [store(c(0), "r:3")], [], "r:4")])),
                     "not the one earlier in its block"),
    "outcome_let_two_claims": (kir(role("w", 1, [claim("k", "r:5"), claim("j", "r:6", tensor="cnt2"),
                                                 let("l", {"e": "bin", "o": "and", "a": LAST,
                                                           "b": cmp("eq", var("j"), c(3)), "w": 1}, "r:7"),
                                                 if_(var("l", 1), [store(c(0), "r:8")], [], "r:9")])),
                               "of two claims"),
    "claim_elsewhere": (kir(role("w", 1, [if_(cmp("eq", var("go"), c(0)), [claim("k", "s:1")], [], "s:2"),
                                          if_(LAST, [store(c(0), "s:3")], [], "s:4")])),
                        "not claimed or copied earlier in its block"),
    "claim_in_branch": (kir(role("w", 1, [claim("k", "t:1"),
                                          if_(LAST, [claim("j", "t:2", tensor="cnt2")], [], "t:3")])),
                        "inside an outcome branch"),
    "escapes": (kir(role("w", 1, [let("x", c(0), "u:1"), claim("k", "u:2"),
                                  if_(LAST, [let("x", c(2), "u:3")], [], "u:4"), store(var("x"), "u:5")])),
                "defines is read outside it"),
    # the compared value must be the one claimed earlier in the block (the evaluator records
    # the bound under the word the claim variable last claimed)
    "alias_then_claim_again": (kir(role("w", 1, [claim("k", "x:1"), let("a", var("k"), "x:2"),
                                                 claim("k", "x:3", index=c(1)),
                                                 if_(cmp("eq", var("a"), c(3)), [store(c(0), "x:4")], [], "x:5")])),
                               "is assigned twice"),
    "alias_defined_twice": (kir(role("w", 1, [claim("k", "x:6"), claim("j", "x:7", tensor="cnt2"),
                                              let("a", var("k"), "x:8"), let("a", var("j"), "x:9"),
                                              if_(cmp("eq", var("a"), c(3)), [store(c(0), "x:10")], [], "x:11")])),
                            "is assigned twice"),
    "alias_of_last_iteration": (kir(role("w", 1, [loop([let("a", var("k"), "x:12"), claim("k", "x:13"),
                                                        if_(cmp("eq", var("a"), c(3)), [store(c(0), "x:14")], [],
                                                            "x:15")])])),
                                "not claimed or copied earlier in its block"),
    # a value put inside an outcome branch reaches another role outside every compared trace
    "handoff_put_in_branch": (kir(role("w", 1, [claim("k", "y:1"),
                                                if_(LAST, [ev("handoff_put", "y:2", chan="h", value=c(1))],
                                                    [ev("handoff_put", "y:3", chan="h", value=c(0))], "y:4")]),
                                  role("r", 1, [ev("handoff_get", "y:5", chan="h", var="x"),
                                                if_(cmp("eq", var("x"), c(1)), [store(c(0), "y:6")], [], "y:7")])),
                              "a value put inside an outcome branch"),
    "relay_put_in_branch": (kir(role("w", 1, [claim("k", "y:8"),
                                              if_(LAST, [ev("rput", "y:9", chan="r", ord=c(0), field=0, value=c(1))],
                                                  [ev("rput", "y:10", chan="r", ord=c(0), field=0, value=c(0))],
                                                  "y:11")])),
                            "a value put inside an outcome branch"),
    "cmp_in_event": (kir(role("w", 1, [claim("k", "s:7"),
                                       store({"e": "select", "c": LAST, "a": c(0), "b": c(1), "w": 32}, "s:8")])),
                     "a ticket comparison outside an outcome let"),
    # an outcome relayed to a role that is not another part of the split role, in a relay
    # slot, or read by the getter in a nested block
    "relayed_to_another_role": (relayed(group2="h"), "relayed to a role that is not another part"),
    "relayed_before_claim": (kir(part("w0", "g", [loop([rput(SEL, "r:7"), claim("k", "r:8")])]),
                                 part("w1", "g", [rget("o", "r:9"),
                                                  if_(cmp("eq", var("o"), c(1)), [store(c(0), "r:10")], [], "r:11")])),
                             "not claimed or copied earlier in its block"),
    "relayed_in_slot": (relayed(ord_=SEL), "an outcome in a relay slot"),
    "relayed_read_nested": (relayed(getter=[rget("o", "r:3"),
                                           if_(cmp("eq", var("go"), c(0)),
                                               [if_(cmp("eq", var("o"), c(1)), [store(c(0), "r:4")], [], "r:5")],
                                               [], "r:6")]),
                            "outcome variable o read"),
    "escapes_by_loop": (kir(role("w", 1, [let("x", c(0), "v:1"),
                                          loop([store(var("x"), "v:2"), claim("k", "v:3"),
                                                if_(LAST, [let("x", c(2), "v:4")], [], "v:5")])])),
                        "defines is read outside it"),
}  # fmt: skip


def nb(i, n, sync=True, **f):
    return ev("named_bar", "x:1", id=c(i), count=c(n), sync=sync, **f)


def group_bars():
    """Barriers private to the parts of one split role: each part's syncs with the parts'
    thread count (a third role, or a count of one part's threads, is not)."""
    k = {
        "roles": [
            part("p0", "g", [nb(8, 64), nb(9, 32)]),
            part("p1", "g", [nb(8, 64), nb(9, 32)]),
            role("q", 1, [nb(10, 32)]),
            part("p2", "h", [nb(11, 64)]),
            part("p3", "g", [nb(11, 64)]),
        ]
    }
    return tickets.private_bars(k)


def local_flag():
    """Whether outcome branches stay in their CTA: none with an mbarrier event, an event on
    another CTA or a take of a tagged word (it may read another CTA's branch's store); a tagged
    store alone stays local (no take of any run reads it)."""
    out = []
    for inner in (
        [store(c(0), "l:2")],
        [ev("arrive", "l:3", bar="b", idx=c(0))],
        [ev("named_bar", "l:4", id=c(1), count=c(32), sync=True, cta=c(1))],
        [ev("gwait", "l:6", tensor="mail", index=c(0), target=c(0), var="x", w=32)],
        [ev("gtake", "l:7", tensor="mail", index=c(0), target=c(1))],
        [ev("gsig", "l:8", tensor="mail", index=c(0), value=c(7))],
    ):
        info, _ = tickets.analyze(
            kir(role("w", 1, [claim("k", "l:1"), if_(LAST, inner, [], "l:5")]))
        )
        out.append(info["local"])
    return out


def bars():
    """Role-private named barriers: one role's bar.syncs with its thread count only."""
    k = {"roles": [role("a", 2, [nb(1, 64), nb(2, 64), nb(3, 32), nb(4, 64, sync=False), nb(5, 64, all=True)]),
                   role("b", 1, [nb(2, 32), nb(6, 32)])]}  # fmt: skip
    return tickets.private_bars(k)


def main():
    failures = []
    for name, k in GOOD.items():
        info, why = tickets.analyze(k)
        if info is None:
            failures.append(f"{name}: no certificate: {why}")
    for name, (k, want) in BAD.items():
        info, why = tickets.analyze(k)
        if info is not None:
            failures.append(f"{name}: certificate, expected none ({want})")
        elif want not in why:
            failures.append(f"{name}: reason {why!r}, expected one with {want!r}")
    got = bars()
    if got != [(0, 1), (1, 6)]:
        failures.append(f"private bars {got}, expected [(0, 1), (1, 6)]")
    got = group_bars()
    if got != [(0, 8), (1, 8), (2, 10)]:
        failures.append(f"group-private bars {got}, expected [(0, 8), (1, 8), (2, 10)]")
    got = local_flag()
    if got != [True, False, False, False, False, True]:
        failures.append(
            f"local outcomes {got}, expected [True, False, False, False, False, True]"
        )
    if failures:
        print("\n".join(failures))
        sys.exit(1)
    print(
        f"ticket_rules: {len(GOOD)} certified, {len(BAD)} refused, private bars and local outcomes OK"
    )


if __name__ == "__main__":
    main()
