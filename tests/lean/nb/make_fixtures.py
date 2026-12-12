# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Write the P0-6 KIR fixtures of tests/lean/nb (lean/KV/Spec/NamedBarriers.lean).

    python3 -I tests/lean/nb/make_fixtures.py OUT_DIR    (writes OUT_DIR/<fixture>.kir.json)

tests/lean/run_all.sh writes them into $LKV_TEST_OUT/gen/nb and checks them there.

Small hand-written P0-6 KIRs (top-level `nbar`), one grid CTA unless said otherwise,
each with the verdicts nb/expected.txt lists:
  uniform        one role of 4 warps syncs barrier 1 (count 128) in a loop: PASS
  short          warp 0 alone syncs a 128-thread barrier: FAIL (waits forever)
  per_input      the short barrier under `if n > 0`: PASS for n = 0, FAIL for n = 1
  meta_stop      grid 2: each CTA loads metadata at its pid before a barrier: PASS in
                 range; UNDECIDED where CTA 1's load is out of bounds (its trace stops)
  meta_stop_two_roles  the same load in one of two roles that sync one barrier: PASS in
                 range; UNDECIDED, not FAIL, out of range (CTA 1 is not paired: the other
                 role does not wait forever on a trace that stopped)
  assume_stop    grid 2: role a assumes per thread, in a thread loop, that a write misses
                 the warp-specialize captures (the barrier pass's KIR `assume`s) before a
                 barrier it syncs with role b: PASS where that holds; UNDECIDED, not FAIL,
                 where it fails in CTA 1 (its trace stops there, as at meta_stop_two_roles)
  pairing        producers arrive and consumers sync, twice, on one barrier: PASS
  forced_pair    roles of 13 and 1 warps: [sync, arrive] / [sync, sync] (FA4's tile
                 barrier): PASS
  count_mismatch two roles sync one barrier with counts 64 and 96: FAIL
  cycle          roles sync barriers 1, 2 and 2, 1: FAIL (a cycle between barriers)
  open_certain   a reached certain nb_open: FAIL
  open_undecided a reached nb_open not certain: UNDECIDED (refuted, not certain)
  open_unreached an nb_open under a false branch: PASS
  rep_private    a repeated region whose barrier only its role uses: PASS
  rep_shared     the same barrier in a repeated region and in another role: UNDECIDED
  rep_keyed      two roles split from one role use a barrier in the same keyed region: PASS
  rep_keyed_two  the same, but the regions' keys differ: UNDECIDED
  arrive_twice   a role arrives twice, the other role syncs once: UNDECIDED (an instance
                 is left incomplete)
  arrive_double  a 1-warp role arrives and then syncs on one 160-thread instance with a
                 3-warp role: PASS (nobody else can complete it in between)
  arrive_ahead   a producer arrives twice before its consumer's first sync: PASS under the
                 warp-ahead reading (the second arrival waits for the next instance)
  arrive_waiters a 1-warp role arrives twice on each of two 128-thread instances that two
                 1-warp roles sync on (a fourth 1-warp role makes the 128 threads): PASS, no
                 arrival held (a waiting role adds nothing
                 more to its instance, and a role's later operations on the barrier past its
                 first sync count for the next one: `potential`)
  held_cycle     the same, but the consumer first waits for the producer elsewhere:
                 UNDECIDED
  rep_outside_inside  two split roles use a barrier before and inside one keyed region: PASS
  rep_mixed      one role's use outside a region pairs with another's inside it: UNDECIDED
  short_arrive_after  the short barrier, then an arrive that never runs: FAIL (the pairing
                 up to the wait that never returns has no arrive)
  arrive_leftover an arrive no operation completes: UNDECIDED
  two_ctas       grid 2: CTA 1 alone takes the short path (`pid.x == 1`): FAIL
  mix_alone      a 2-warp role syncs a 64-thread barrier once, another twice: UNDECIDED
                 (warps of both roles may complete an instance; the pairing let each role
                 complete its own)
  mix_counts     warp 0 syncs barrier 6 with count 32, warps 1-3 with count 96: UNDECIDED
  mix_groups     two 4-warp roles each sync a 128-thread barrier twice: UNDECIDED
  wait_after_rep warp 1 syncs barrier 2 in a repeated region, then both warps barrier 1:
                 UNDECIDED (the region may run no pass), in either role order
                 (wait_after_rep_swapped)
  rep_open_certain  a certain nb_open in a repeated region: UNDECIDED
  rep_bad_count  a count above the CTA's threads in a repeated region: UNDECIDED
  all_exit       warps 0-1 sync barrier 0 without a thread count, warps 2-3 end: PASS
                 (threads that exit release it); all_counted: the same with count 128: FAIL
  all_exit_two   one role syncs barrier 0 without a count twice, the other once: PASS
  all_mixed      operations with and without a count on one instance, the other role
                 ended: UNDECIDED
  all_cycle      barrier 0 without a count waits for a role blocked on barrier 1: FAIL

Witness KIRs (`nbar.witness`, kir.md change 23: one execution of the model, Eval.lean
evalWitness), grid 2, a 32-bit sync tensor `sync`:
  wit_ticket     each CTA claims a ticket, stores ticket + 1 to its slot and takes it back,
                 then reaches a certain nb_open where the value is TARGET: FAIL on input hit
                 (CTA 1's ticket is 1); on miss no nb_open is reached: PASS (lkv.py makes a
                 PASS on the representative claim schedule UNDECIDED, and drops a witness
                 KIR's verdicts but its FAILs)
  wit_cross      CTA 1 takes the value CTA 0 stores and reaches a certain nb_open on it: FAIL
                 where the input's capacity holds both CTAs (resident), UNDECIDED without one
                 (another CTA's store needs it resident while the take spins)
  wit_blocked    a take whose test no store passes: UNDECIDED (blocked)
  wit_two        a take whose test two stores pass: UNDECIDED (no one value)
  wit_dirty      a take of a word a write the run does not fix reaches: UNDECIDED
  wit_dirty_claim  a claim of such a word, whose value then decides a certain nb_open:
                 UNDECIDED (its value is unknown)
  wit_excluded   CTA 1 claims twice, CTA 0 once: the turns skip a value (no outcome of the
                 fetch-adds), so the word is left out and the nb_open that CTA 1's second
                 claim would reach is not decided: UNDECIDED
  wit_take_claimed  a take of a word the CTAs also claim (CTA 0 stores the value the take
                 accepts, but the fetch-adds change the word too): UNDECIDED
  wit_claim_stored  claims of a word CTA 0 also stores to (the turns do not account for the
                 store): the word is left out and the nb_open CTA 1's claim would reach is
                 not decided: UNDECIDED
  wit_unknown    a value selected from an unknown one: where the select takes the known
                 operand the certain nb_open is reached (SEL 1: FAIL); where it takes the
                 unknown one, a let of it binds no value without stopping and the branch on
                 it stops the role (SEL 0: UNDECIDED)
  wit_cycle      role p stores the value role c takes only after a barrier that c reaches
                 after its take: no schedule reaches c's certain nb_open (UNDECIDED);
                 wit_nocycle, p stores before the barrier: FAIL
  wit_turns      CTA 1 claims and then stores, CTA 0 takes it and then claims: CTA 0's turn 0
                 in the representative schedule contradicts that order (no schedule runs CTA 0's
                 claim, which read the smaller value, first): the nb_open on CTA 0's ticket 0 is
                 UNDECIDED, with and without a capacity
  wit_rr         both CTAs claim twice; CTA 0 reaches a certain nb_open on its turns 0 and 2:
                 FAIL where the capacity holds both CTAs (resident), UNDECIDED without one (a
                 second claim's turn needs every claimer resident)
  wit_turn_stop  CTA 1 loops past max_iters when its claim reads 0, which is CTA 0's turn: the
                 first pass, which knows no turns, stops each claimer at its claim, so CTA 1
                 reads its turn 1 and reaches a certain nb_open: FAIL
  wit_arrive_ahead  role p arrives twice on a 64-thread barrier and then stores; role c takes
                 the store and syncs: p's two arrivals may complete the first instance without
                 c, so p's second arrive waits for it and c's nb_open is UNDECIDED
  wit_bar_shared three 1-warp roles sync one 64-thread barrier (which two complete an instance
                 depends on timing), then reach a certain nb_open: UNDECIDED
  wit_take_zero  role c takes the word's start value 0: FAIL where no role stores to the word
                 (STORE 0), UNDECIDED where role p stores another value to it (STORE 1)
"""

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.dont_write_bytecode = True  # keep the source tree free of __pycache__
sys.path.insert(0, str(HERE.parent))
from kirgen import role, write  # noqa: E402


def c32(v):
    return {"e": "const", "w": 32, "v": v}


def bar(i, n, sync=True, line=1, every=False):
    ev = {"op": "event", "ev": "named_bar", "id": c32(i), "count": c32(n), "sync": sync,
          "loc": f"nb.py:{line}"}  # fmt: skip
    if every:  # no thread count: all threads of the CTA
        ev["all"] = True
    return ev


def nb_open(certain, line=1, kind="cond"):
    return {"op": "event", "ev": "nb_open", "kind": kind, "certain": certain,
            "why": f"bar.sync 1, 128 at PTX line {line}: inside a branch on data",
            "id": c32(1), "count": c32(128), "sync": True, "loc": f"nb.py:{line}"}  # fmt: skip


def rep(begin, line=1, key=None):
    ev = {"op": "event", "ev": "nb_rep", "begin": begin, "why": "a loop on uniform data",
          "loc": f"nb.py:{line}"}  # fmt: skip
    if key is not None:
        ev["key"] = key
    return ev


def loop(n, body, var="i"):
    return {"op": "for", "var": var, "lb": c32(0), "ub": c32(n), "step": c32(1),
            "body": body, "loc": "nb.py:2"}  # fmt: skip


def kir(name, roles, inputs=None, params=(), grid=(1, 1, 1)):
    inputs = inputs or [{"name": "one", "params": {}}]
    return {
        "kir_version": 1,
        "kernel": name,
        "source": "nb.py",
        "ir": "ptx",
        "grid": [c32(g) for g in grid],
        "params": [{"name": p, "type": "i32"} for p in params],
        "tensors": [],
        "barriers": [],
        "roles": roles,
        "nbar": {"sites": []},
        "case": {"name": f"nb/{name}", "inputs": inputs},
    }


def gt0(var):
    return {"e": "cmp", "w": 1, "o": "sgt", "a": {"e": "var", "w": 32, "name": var},
            "b": c32(0)}  # fmt: skip


# A load of metadata tensor `meta` at the CTA's pid, in bounds on input in_range only.
META_LOAD = {"op": "let", "var": "v", "loc": "nb.py:5",
             "expr": {"e": "load", "tensor": "meta", "w": 32,
                      "index": [{"e": "pid", "axis": 0, "w": 32}]}}  # fmt: skip
META_INPUTS = [
    {"name": "in_range", "params": {"N_META": 2}, "metadata": {"meta": [3, 5]}},
    {"name": "out_of_range", "params": {"N_META": 1}, "metadata": {"meta": [3]}},
]
META_TENSOR = {"name": "meta", "kind": "global", "elem_bytes": 4,
               "shape": [{"e": "var", "name": "N_META", "w": 32}], "strides": [c32(1)],
               "segments": None, "role": "input", "metadata": True}  # fmt: skip


# Thread t of CTA pid assumes a write misses the captures: false where t * pid == HIT.
ASSUME_MISS = {"op": "assume", "loc": "nb.py:5",
               "msg": "a shared write misses the warp-specialize captures [32, 36)",
               "cond": {"e": "cmp", "o": "ne", "w": 1,
                        "a": {"e": "bin", "o": "mul", "w": 32,
                              "a": {"e": "var", "w": 32, "name": "t"},
                              "b": {"e": "pid", "axis": 0, "w": 32}},
                        "b": {"e": "var", "w": 32, "name": "HIT"}}}  # fmt: skip


def sync_tensor(n):
    return {"name": "sync", "kind": "global", "elem_bytes": 4, "shape": [c32(n)],
            "strides": [c32(1)], "segments": None, "role": "workspace", "metadata": False,
            "sync": {"width": 32}}  # fmt: skip


def wvar(n, w=32):
    return {"e": "var", "w": w, "name": n}


def wbin(o, x, y, w=32):
    return {"e": "bin", "o": o, "a": x, "b": y, "w": w}


def wcmp(o, x, y):
    return {"e": "cmp", "o": o, "a": x, "b": y, "w": 1}


PID = {"e": "pid", "axis": 0, "w": 32}


def wev(name, line, **f):
    return {"op": "event", "ev": name, "loc": f"nbw.py:{line}", **f}


def gclaim(var, line):
    return wev("gclaim", line, tensor="sync", index=c32(0), value=c32(1), var=var, w=32)


def gsig(idx, value, line):
    return wev("gsig", line, tensor="sync", index=idx, value=value)


def gtake(idx, accept, var, line):
    return wev("gtake", line, tensor="sync", index=idx, accept=accept, var=var, w=32)


def wif(cond, then, els=(), line=1):
    return {"op": "if", "cond": cond, "then": list(then), "else": list(els),
            "loc": f"nbw.py:{line}"}  # fmt: skip


def wlet(var, expr, line=1):
    return {"op": "let", "var": var, "expr": expr, "loc": f"nbw.py:{line}"}


def witness(name, body, inputs=None, params=(), claims=False):
    """A witness KIR: one role of 4 warps running `body` in each of 2 CTAs."""
    k = kir(name, [role("a", 4, body)], inputs, params, grid=(2, 1, 1))
    k["tensors"] = [sync_tensor(8)]
    k["nbar"]["witness"] = True
    if claims:
        k["representative"] = ["claims"]
    return k


def witness_roles(name, roles, inputs=None, params=(), grid=(1, 1, 1)):
    """A witness KIR of several roles (each `role(...)`) in each CTA of `grid`."""
    k = kir(name, roles, inputs, params, grid=grid)
    k["tensors"] = [sync_tensor(8)]
    k["nbar"]["witness"] = True
    return k


def nb_open2(line):
    """A certain nb_open of barrier 2 (count 64)."""
    return dict(nb_open(True, line), id=c32(2), count=c32(64),
                why=f"bar.sync 2, 64 at PTX line {line}: under a lane condition")  # fmt: skip


# the inputs of a 2-CTA witness KIR with and without a co-resident capacity of both CTAs
RESIDENT = [{"name": "resident", "params": {}, "capacity": {"ctas": 2}},
            {"name": "no_capacity", "params": {}}]  # fmt: skip

SLOT = wbin("add", c32(1), PID)  # the CTA's slot, sync[1 + pid]
NONZERO = wcmp("ne", wvar("v"), c32(0))  # a take's test of its value `v`

WITNESS = {
    "wit_ticket": witness(
        "wit_ticket",
        [
            gclaim("t", 3),
            gsig(SLOT, wbin("add", wvar("t"), c32(1)), 4),
            gtake(SLOT, NONZERO, "v", 5),
            wif(wcmp("eq", wvar("v"), wvar("TARGET")), [nb_open(True, 7)], line=6),
        ],
        [
            {"name": "hit", "params": {"TARGET": 2}},
            {"name": "miss", "params": {"TARGET": 7}},
        ],
        params=("TARGET",),
        claims=True,
    ),  # fmt: skip
    "wit_cross": witness(
        "wit_cross",
        [
            wif(
                wcmp("eq", PID, c32(0)),
                [gsig(c32(4), c32(7), 3)],
                [
                    gtake(c32(4), wcmp("eq", wvar("v"), c32(7)), "v", 4),
                    wif(wcmp("eq", wvar("v"), c32(7)), [nb_open(True, 6)], line=5),
                ],
                line=2,
            )
        ],
        RESIDENT,
    ),  # fmt: skip
    "wit_blocked": witness(
        "wit_blocked",
        [
            gsig(SLOT, c32(1), 3),
            gtake(SLOT, wcmp("eq", wvar("v"), c32(99)), "v", 4),
            nb_open(True, 6),
        ],
    ),  # fmt: skip
    "wit_two": witness(
        "wit_two",
        [
            gsig(SLOT, c32(1), 3),
            gsig(SLOT, c32(2), 4),
            gtake(SLOT, NONZERO, "v", 5),
            nb_open(True, 6),
        ],
    ),  # fmt: skip
    "wit_dirty": witness(
        "wit_dirty",
        [
            wev("gdirty", 2, tensor="sync", index=SLOT),
            gsig(SLOT, c32(1), 3),
            gtake(SLOT, NONZERO, "v", 4),
            nb_open(True, 6),
        ],
    ),  # fmt: skip
    "wit_dirty_claim": witness(
        "wit_dirty_claim",
        [
            wev("gdirty", 2, tensor="sync", index=c32(0)),
            gclaim("t", 3),
            wif(wcmp("eq", wvar("t"), c32(0)), [nb_open(True, 6)], line=5),
        ],
        claims=True,
    ),  # fmt: skip
    "wit_excluded": witness(
        "wit_excluded",
        [
            wif(
                wcmp("eq", PID, c32(1)),
                [
                    gclaim("k1", 3),
                    gclaim("k2", 4),
                    wif(wcmp("eq", wvar("k2"), c32(3)), [nb_open(True, 6)], line=5),
                ],
                [gclaim("k0", 7)],
                line=2,
            )
        ],
        claims=True,
    ),  # fmt: skip
    "wit_take_claimed": witness(
        "wit_take_claimed",
        [
            gclaim("t", 2),
            wif(wcmp("eq", PID, c32(0)), [gsig(c32(0), c32(9), 3)], line=3),
            gtake(c32(0), wcmp("eq", wvar("v"), c32(9)), "v", 4),
            wif(wcmp("eq", wvar("v"), c32(9)), [nb_open(True, 6)], line=5),
        ],
        claims=True,
    ),  # fmt: skip
    "wit_claim_stored": witness(
        "wit_claim_stored",
        [
            wif(wcmp("eq", PID, c32(0)), [gsig(c32(0), c32(0), 2)], line=2),
            gclaim("t", 3),
            wif(wcmp("eq", wvar("t"), c32(1)), [nb_open(True, 6)], line=5),
        ],
        claims=True,
    ),  # fmt: skip
    "wit_cycle": witness_roles(
        "wit_cycle",
        [
            role("p", 1, [bar(1, 64, line=3), gsig(c32(0), c32(1), 4)]),
            role(
                "c",
                1,
                [
                    gtake(c32(0), NONZERO, "v", 5),
                    bar(1, 64, line=6),
                    wif(wcmp("eq", wvar("v"), c32(1)), [nb_open2(8)], line=7),
                ],
            ),
        ],
    ),  # fmt: skip
    "wit_nocycle": witness_roles(
        "wit_nocycle",
        [
            role("p", 1, [gsig(c32(0), c32(1), 4), bar(1, 64, line=3)]),
            role(
                "c",
                1,
                [
                    gtake(c32(0), NONZERO, "v", 5),
                    bar(1, 64, line=6),
                    wif(wcmp("eq", wvar("v"), c32(1)), [nb_open2(8)], line=7),
                ],
            ),
        ],
    ),  # fmt: skip
    "wit_turns": witness(
        "wit_turns",
        [
            wif(
                wcmp("eq", PID, c32(1)),
                [gclaim("k1", 3), gsig(c32(4), c32(1), 4)],
                [
                    gtake(c32(4), NONZERO, "v", 5),
                    gclaim("k0", 6),
                    wif(wcmp("eq", wvar("k0"), c32(0)), [nb_open(True, 8)], line=7),
                ],
                line=2,
            )
        ],
        RESIDENT,
        claims=True,
    ),  # fmt: skip
    "wit_rr": witness(
        "wit_rr",
        [
            gclaim("k1", 3),
            gclaim("k2", 4),
            wif(
                wbin(
                    "and",
                    wcmp("eq", PID, c32(0)),
                    wbin(
                        "and",
                        wcmp("eq", wvar("k1"), c32(0)),
                        wcmp("eq", wvar("k2"), c32(2)),
                        1,
                    ),
                    1,
                ),
                [nb_open(True, 6)],
                line=5,
            ),
        ],
        RESIDENT,
        claims=True,
    ),  # fmt: skip
    "wit_turn_stop": witness(
        "wit_turn_stop",
        [
            gclaim("t", 2),
            wlet(
                "lim",
                {
                    "e": "select",
                    "w": 32,
                    "c": wbin(
                        "and", wcmp("eq", PID, c32(1)), wcmp("eq", wvar("t"), c32(0)), 1
                    ),
                    "a": c32(1000),
                    "b": c32(2),
                },
                3,
            ),
            wlet("i", c32(0), 4),
            wlet("go", c32(1), 4),
            {
                "op": "while",
                "cond": wcmp("ne", wvar("go"), c32(0)),
                "max_iters": 16,
                "loc": "nbw.py:5",
                "body": [
                    wlet("i", wbin("add", wvar("i"), c32(1)), 6),
                    wlet(
                        "go",
                        {
                            "e": "select",
                            "w": 32,
                            "c": wcmp("slt", wvar("i"), wvar("lim")),
                            "a": c32(1),
                            "b": c32(0),
                        },
                        7,
                    ),
                ],
            },
            wif(
                wbin("and", wcmp("eq", PID, c32(1)), wcmp("eq", wvar("t"), c32(1)), 1),
                [nb_open(True, 9)],
                line=8,
            ),
        ],
        claims=True,
    ),  # fmt: skip
    "wit_arrive_ahead": witness_roles(
        "wit_arrive_ahead",
        [
            role(
                "p",
                1,
                [
                    bar(1, 64, sync=False, line=3),
                    bar(1, 64, sync=False, line=4),
                    gsig(c32(0), c32(1), 5),
                ],
            ),
            role(
                "c",
                1,
                [gtake(c32(0), NONZERO, "v", 6), bar(1, 64, line=7), nb_open2(8)],
            ),
        ],
    ),  # fmt: skip
    "wit_bar_shared": witness_roles(
        "wit_bar_shared",
        [
            role("a", 1, [bar(1, 64, line=3), nb_open2(4)]),
            role("b", 1, [bar(1, 64, line=5)]),
            role("c", 1, [bar(1, 64, line=6)]),
        ],
    ),  # fmt: skip
    "wit_take_zero": witness_roles(
        "wit_take_zero",
        [
            role(
                "p",
                1,
                [
                    wif(
                        wcmp("ne", wvar("STORE"), c32(0)),
                        [gsig(c32(0), c32(5), 3)],
                        line=2,
                    )
                ],
            ),
            role(
                "c",
                1,
                [gtake(c32(0), wcmp("eq", wvar("v"), c32(0)), "v", 5), nb_open2(6)],
            ),
        ],
        [
            {"name": "store0", "params": {"STORE": 0}},
            {"name": "store1", "params": {"STORE": 1}},
        ],
        params=("STORE",),
    ),  # fmt: skip
    "wit_unknown": witness(
        "wit_unknown",
        [
            wev("unknown", 2, var="u", w=32, why="a value outside the run"),
            wlet(
                "x",
                {
                    "e": "select",
                    "w": 32,
                    "c": wcmp("ne", wvar("SEL"), c32(0)),
                    "a": c32(5),
                    "b": wvar("u"),
                },
                3,
            ),
            wlet("y", wbin("add", wvar("x"), c32(1)), 4),
            wif(wcmp("eq", wvar("y"), c32(6)), [nb_open(True, 6)], line=5),
        ],
        [
            {"name": "known", "params": {"SEL": 1}},
            {"name": "unknown", "params": {"SEL": 0}},
        ],
        params=("SEL",),
    ),  # fmt: skip
}

FIXTURES = {
    "uniform": kir("uniform", [role("all", 4, [loop(3, [bar(1, 128)])])]),
    "short": kir("short", [role("w0", 1, [bar(1, 128, line=7)]), role("w1_3", 3, [])]),
    "per_input": kir(
        "per_input",
        [
            role(
                "w0",
                1,
                [
                    {
                        "op": "if",
                        "cond": gt0("n"),
                        "then": [bar(1, 128, line=7)],
                        "else": [],
                        "loc": "nb.py:6",
                    }
                ],
            ),  # fmt: skip
            role("w1_3", 3, []),
        ],  # fmt: skip
        [{"name": "n0", "params": {"n": 0}}, {"name": "n1", "params": {"n": 1}}],
        params=("n",),
    ),
    "meta_stop": dict(
        kir(
            "meta_stop",
            [role("all", 4, [META_LOAD, bar(1, 128, line=6)])],
            META_INPUTS,
            params=("N_META",),
            grid=(2, 1, 1),
        ),
        tensors=[META_TENSOR],
    ),
    "meta_stop_two_roles": dict(
        kir(
            "meta_stop_two_roles",
            [
                role("a", 2, [META_LOAD, bar(1, 128, line=6)]),
                role("b", 2, [bar(1, 128, line=7)]),
            ],
            META_INPUTS,
            params=("N_META",),
            grid=(2, 1, 1),
        ),
        tensors=[META_TENSOR],
    ),
    "assume_stop": kir(
        "assume_stop",
        [
            role("a", 2, [loop(64, [ASSUME_MISS], var="t"), bar(1, 128, line=6)]),
            role("b", 2, [bar(1, 128, line=7)]),
        ],
        [
            {"name": "hold", "params": {"HIT": -1}},
            {"name": "miss", "params": {"HIT": 5}},
        ],
        params=("HIT",),
        grid=(2, 1, 1),
    ),
    "pairing": kir(
        "pairing",
        [
            role("prod", 2, [bar(1, 128, False), bar(1, 128, False)]),
            role("cons", 2, [bar(1, 128), bar(1, 128)]),
        ],
    ),  # fmt: skip
    "forced_pair": kir(
        "forced_pair",
        [
            role(
                "w0_11", 12, [bar(5, 416), loop(4, [bar(4, 384)]), bar(5, 416, False)]
            ),
            role("w12", 1, [bar(5, 416), bar(5, 416)]),
        ],
    ),  # fmt: skip
    "count_mismatch": kir(
        "count_mismatch",
        [
            role("a", 1, [bar(1, 64)]),
            role("b", 1, [bar(1, 96, line=4)]),
            role("c", 2, []),
        ],
    ),  # fmt: skip
    "cycle": kir(
        "cycle",
        [
            role("a", 2, [bar(1, 128), bar(2, 128)]),
            role("b", 2, [bar(2, 128), bar(1, 128)]),
        ],
    ),  # fmt: skip
    "open_certain": kir("open_certain", [role("all", 4, [nb_open(True, 9)])]),
    "open_undecided": kir("open_undecided", [role("all", 4, [nb_open(False, 9)])]),
    "open_unreached": kir(
        "open_unreached",
        [
            role(
                "all",
                4,
                [
                    {
                        "op": "if",
                        "cond": gt0("n"),
                        "then": [nb_open(True, 9)],
                        "else": [],
                        "loc": "nb.py:8",
                    }
                ],
            )
        ],  # fmt: skip
        [{"name": "n0", "params": {"n": 0}}],
        params=("n",),
    ),
    "rep_private": kir(
        "rep_private",
        [
            role("a", 4, [rep(True), bar(1, 128), rep(False)]),
            role("b", 2, [bar(2, 64)]),
        ],
    ),  # fmt: skip
    "rep_shared": kir(
        "rep_shared",
        [
            role("a", 2, [rep(True), bar(1, 128, line=5), rep(False)]),
            role("b", 2, [bar(1, 128)]),
        ],
    ),  # fmt: skip
    "rep_keyed": kir(
        "rep_keyed",
        [
            role("a", 1, [rep(True, key="r@4"), bar(1, 128), rep(False, key="r@4")]),
            role(
                "b",
                3,
                [rep(True, key="r@4"), bar(1, 128, line=5), rep(False, key="r@4")],
            ),
        ],
    ),  # fmt: skip
    "rep_keyed_two": kir(
        "rep_keyed_two",
        [
            role("a", 1, [rep(True, key="r@4"), bar(1, 128), rep(False, key="r@4")]),
            role(
                "b",
                3,
                [rep(True, key="r@9"), bar(1, 128, line=5), rep(False, key="r@9")],
            ),
        ],
    ),  # fmt: skip
    "arrive_twice": kir(
        "arrive_twice",
        [
            role("a", 2, [bar(1, 128, False), bar(1, 128, False, 6)]),
            role("b", 2, [bar(2, 64), bar(1, 128)]),
        ],
    ),  # fmt: skip
    "arrive_double": kir(
        "arrive_double",
        [
            role("a", 1, [bar(1, 160, False), bar(1, 160, line=3)]),
            role("b", 3, [bar(2, 96), bar(1, 160, line=4)]),
            role("c", 1, []),
        ],
    ),  # fmt: skip
    "arrive_ahead": kir(
        "arrive_ahead",
        [
            role("p", 1, [bar(1, 64, False), bar(1, 64, False, 3)]),
            role("c", 1, [bar(2, 32), bar(1, 64, line=5), bar(1, 64, line=6)]),
        ],
    ),  # fmt: skip
    "arrive_waiters": kir(
        "arrive_waiters",
        [
            role("c", 1, [bar(1, 128, line=3), bar(1, 128, line=4)]),
            role(
                "p",
                1,
                [
                    bar(1, 128, False, 5),
                    bar(1, 128, False, 6),
                    bar(1, 128, False, 7),
                    bar(1, 128, False, 8),
                ],
            ),
            role("d", 1, [bar(1, 128, line=9), bar(1, 128, line=10)]),
            role("e", 1, []),
        ],
    ),  # fmt: skip
    "held_cycle": kir(
        "held_cycle",
        [
            role("p", 1, [bar(1, 64, False), bar(1, 64, False, 3), bar(2, 64, line=4)]),
            role("c", 1, [bar(2, 64, line=5), bar(1, 64, line=6)]),
        ],
    ),  # fmt: skip
    "rep_outside_inside": kir(
        "rep_outside_inside",
        [
            role(
                "a",
                1,
                [bar(1, 128), rep(True, key="r@4"), bar(1, 128), rep(False, key="r@4")],
            ),
            role(
                "b",
                3,
                [
                    bar(1, 128),
                    rep(True, key="r@4"),
                    bar(1, 128, line=5),
                    rep(False, key="r@4"),
                ],
            ),
        ],
    ),  # fmt: skip
    "rep_mixed": kir(
        "rep_mixed",
        [
            role("a", 1, [bar(1, 128, line=2)]),
            role(
                "b",
                3,
                [rep(True, key="r@4"), bar(1, 128, line=5), rep(False, key="r@4")],
            ),
        ],
    ),  # fmt: skip
    "short_arrive_after": kir(
        "short_arrive_after",
        [
            role("w0", 1, [bar(1, 128, line=7), bar(2, 32, False, 8)]),
            role("w1_3", 3, []),
        ],
    ),  # fmt: skip
    "arrive_leftover": kir(
        "arrive_leftover", [role("a", 2, [bar(1, 128, False, 3)]), role("b", 2, [])]
    ),  # fmt: skip
    "two_ctas": kir(
        "two_ctas",
        [
            role(
                "w0",
                1,
                [
                    {
                        "op": "if",
                        "cond": {
                            "e": "cmp",
                            "w": 1,
                            "o": "eq",
                            "a": {"e": "pid", "w": 32, "axis": 0},
                            "b": c32(1),
                        },
                        "then": [bar(1, 128, line=7)],
                        "else": [bar(1, 32)],
                        "loc": "nb.py:6",
                    }
                ],
            ),
            role("w1_3", 3, []),
        ],  # fmt: skip
        grid=(2, 1, 1),
    ),
    "mix_alone": kir(
        "mix_alone",
        [
            role("w0_1", 2, [bar(5, 64, line=3)]),
            role("w2_3", 2, [bar(5, 64, line=4), bar(5, 64, line=5)]),
        ],
    ),  # fmt: skip
    "mix_counts": kir(
        "mix_counts",
        [role("w0", 1, [bar(6, 32, line=3)]), role("w1_3", 3, [bar(6, 96)])],
    ),  # fmt: skip
    "mix_groups": kir(
        "mix_groups",
        [
            role("g0", 4, [bar(2, 128, line=3), bar(2, 128)]),
            role("g1", 4, [bar(2, 128), bar(2, 128)]),
        ],
    ),  # fmt: skip
    "wait_after_rep": kir(
        "wait_after_rep",
        [
            role("w0", 1, [bar(1, 64, line=3)]),
            role(
                "w1", 1, [rep(True), bar(2, 64, line=4), rep(False), bar(1, 64, line=5)]
            ),
        ],
    ),  # fmt: skip
    "wait_after_rep_swapped": kir(
        "wait_after_rep_swapped",
        [
            role(
                "w1", 1, [rep(True), bar(2, 64, line=4), rep(False), bar(1, 64, line=5)]
            ),
            role("w0", 1, [bar(1, 64, line=3)]),
        ],
    ),  # fmt: skip
    "rep_open_certain": kir(
        "rep_open_certain", [role("all", 4, [rep(True), nb_open(True, 9), rep(False)])]
    ),  # fmt: skip
    "rep_bad_count": kir(
        "rep_bad_count", [role("all", 4, [rep(True), bar(1, 256, line=6), rep(False)])]
    ),  # fmt: skip
    "all_exit": kir(
        "all_exit",
        [role("w0_1", 2, [bar(0, 128, line=4, every=True)]), role("w2_3", 2, [])],
    ),  # fmt: skip
    "all_counted": kir(
        "all_counted", [role("w0_1", 2, [bar(0, 128, line=4)]), role("w2_3", 2, [])]
    ),  # fmt: skip
    "all_exit_two": kir(
        "all_exit_two",
        [
            role("a", 2, [bar(0, 128, every=True), bar(0, 128, line=3, every=True)]),
            role("b", 2, [bar(0, 128, every=True)]),
        ],
    ),  # fmt: skip
    "all_mixed": kir(
        "all_mixed",
        [
            role("a", 2, [bar(0, 128, line=3, every=True)]),
            role("b", 1, [bar(0, 128, line=4)]),
            role("c", 1, []),
        ],
    ),  # fmt: skip
    "all_cycle": kir(
        "all_cycle",
        [
            role("a", 2, [bar(0, 128, line=3, every=True)]),
            role("b", 2, [bar(1, 128, line=4), bar(0, 128, every=True)]),
        ],
    ),  # fmt: skip
}


def fixtures():
    return {**FIXTURES, **WITNESS}


def main():
    write(fixtures())


if __name__ == "__main__":
    main()
