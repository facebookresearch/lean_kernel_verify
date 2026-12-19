# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Negative controls for frontend/kir.py: every mutation of a valid fixture in MUTATIONS
(and P1_MUTATIONS, P1_2_MUTATIONS, P1_3_MUTATIONS, NB_MUTATIONS, VALUE_MUTATIONS, ...) must be
rejected with the expected message; every mutation in ACCEPTED (P1_ACCEPTED) must stay valid.

    python3 -I kir_negative.py      (exit 1 if some mutation is not handled as expected)
"""

import copy
import functools
import importlib.util
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.dont_write_bytecode = True  # keep the source tree free of __pycache__
sys.path.insert(0, os.path.join(HERE, "..", "..", "frontend"))
import kir  # noqa: E402


def c(v, w=32):
    return {"e": "const", "v": v, "w": w}


@functools.cache
def generated(sub):
    """The fixtures tests/lean/<sub>/make_fixtures.py writes, by name, as JSON reads them."""
    path = os.path.join(HERE, sub, "make_fixtures.py")
    spec = importlib.util.spec_from_file_location(f"make_fixtures_{sub}", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return json.loads(json.dumps(module.fixtures()))


def load(sub, name):
    """Fixture `name` of tests/lean/`sub` ("": tests/lean; p1, p1_2, p1_3, nb, gsync, counters,
    lazy: as its make_fixtures.py writes it)."""
    if sub:
        return generated(sub)[name]
    with open(os.path.join(HERE, f"{name}.kir.json")) as f:
        return json.load(f)


def gs_ev(k, ev):  # the first `ev` event of any role
    return next(e for r in k["roles"] if (e := first_ev(r["body"], ev)) is not None)


def sync_gload(k, tensor):
    """A gload of word 1 of `tensor` at the start of the first role (a plain read)."""
    e = {"op": "event", "ev": "gload", "tensor": tensor, "mask": None, "loc": "ms.py:8",
         "offsets": {"t": "splat", "a": c(1), "shape": [1], "w": 32}}  # fmt: skip
    k["roles"][0]["body"].insert(0, e)


GSYNC_MUTATIONS = [
    (
        "meta_sync",
        "a metadata sync tensor without metadata_written (KIR change 41)",
        lambda k: k["tensors"][0].pop("metadata_written"),
        "not metadata unless metadata_written",
    ),
    (
        "tagged",
        "a gload of a sync tensor that is not metadata_written (KIR change 41)",
        lambda k: sync_gload(k, "mail"),
        "'mail' is a sync tensor: only sync events access it",
    ),
    (
        "tagged",
        "a store to a data tensor (KIR change 18)",
        lambda k: gs_ev(k, "gsig").update(tensor="out"),
        "'out' is not a sync tensor",
    ),
    (
        "tagged",
        "a data event on a sync tensor",
        lambda k: gs_ev(k, "gstore").update(tensor="mail"),
        "'mail' is a sync tensor: only sync events access it",
    ),
    (
        "tagged",
        "a tag of width 64",
        lambda k: gs_ev(k, "gwait").update(target=c(1, 64)),
        "a tag has w=32",
    ),
    (
        "tagged",
        "a take binding a var without its width",
        lambda k: gs_ev(k, "gwait").pop("w"),
        "a wait binds 'var' and 'w' together",
    ),
    (
        "tagged",
        "a sync tensor of width 16",
        lambda k: k["tensors"][0].update(sync={"width": 16}, elem_bytes=2),
        'expected {"width": 32 | 64}',
    ),
    (
        "tagged",
        "a negative co-resident capacity",
        lambda k: k["case"]["inputs"][0].update(capacity={"ctas": -1}),
        "capacity.ctas",
    ),
    (
        "tagged",
        "sync groups that are not lists of CTA indices",
        lambda k: k["case"]["inputs"][0].update(sync_groups=[0, 1]),
        "expected lists of non-negative ints (CTA indices)",
    ),
    (
        "claims",
        "claims without the representative schedule",
        lambda k: k.pop("representative"),
        "a KIR with gclaim events names 'claims'",
    ),
    (
        "claims",
        "a representative schedule other than claims",
        lambda k: k.update(representative="claims"),
        "expected a list of 'claims'",
    ),
    (
        "claims",
        "a claim bound at another width than its word's",
        lambda k: gs_ev(k, "gclaim").update(w=64),
        "must be the sync word's width 32",
    ),
    (
        "claims",
        "a data value half on a 32-bit word",
        lambda k: k["roles"][0]["body"].append(
            {
                "op": "event",
                "ev": "gsig",
                "loc": "x:1",
                "tensor": "ctr",
                "index": c(0, 32),
                "value": c(0, 32),
                "data_lo": True,
            }
        ),  # fmt: skip
        "only on a 64-bit sync word",
    ),
    (
        "relay",
        "a relay read of width 16",
        lambda k: gs_ev(k, "rget").update(w=16),
        "must be 1, 32 or 64",
    ),
]


def nb_body(k):
    return k["roles"][0]["body"]


NB_MUTATIONS = [
    (
        "uniform",
        "nb_open outside a P0-6 KIR",
        lambda k: (
            k.pop("nbar"),
            nb_body(k).append(
                {
                    "op": "event",
                    "ev": "nb_open",
                    "kind": "cond",
                    "certain": True,
                    "why": "w",
                    "id": None,
                    "count": None,
                    "sync": True,
                    "loc": "x.py:1",
                }
            ),
        ),
        "outside a P0-6 KIR",
    ),  # fmt: skip
    (
        "uniform",
        "an mbarrier event in a P0-6 KIR",
        lambda k: nb_body(k).append(
            {"op": "event", "ev": "tmem_wait", "ld": True, "loc": "x.py:1"}
        ),
        "in a P0-6 KIR",
    ),  # fmt: skip
    (
        "rep_private",
        "nb_rep begin without its end",
        lambda k: nb_body(k).pop(2),
        "without an end",
    ),
    (
        "open_certain",
        "nb_open kind",
        lambda k: nb_body(k)[0].update(kind="spin"),
        "must be one of",
    ),
    (
        "open_certain",
        "nb_open id not const",
        lambda k: nb_body(k)[0].update(id={"e": "var", "w": 32, "name": "x"}),
        "null or a const Expr",
    ),  # fmt: skip
    (
        "uniform",
        "named_bar count 100",
        lambda k: nb_body(k)[0]["body"][0].update(count=c(100)),
        "positive multiple of 32",
    ),
    (
        "uniform",
        "a declared barrier in a P0-6 KIR",
        lambda k: k["barriers"].append({"name": "b", "count": c(1), "num": c(1)}),
        "declares no barriers",
    ),
    (
        "meta_stop",
        "a non-metadata tensor in a P0-6 KIR",
        lambda k: k["tensors"][0].update(metadata=False),
        "only 1-D metadata tensors",
    ),
    (
        "meta_stop",
        "a 2-D metadata tensor in a P0-6 KIR",
        lambda k: k["tensors"][0].update(shape=[c(2), c(1)], strides=[c(1), c(1)]),
        "only 1-D metadata tensors",
    ),  # fmt: skip
    (
        "uniform",
        "a P0-6 KIR naming P1 specs",
        lambda k: k.update(p1=["P1-2"]),
        "both 'nbar'",
    ),
    (
        "all_exit",
        "named_bar all not a boolean",
        lambda k: nb_body(k)[0].update({"all": 1}),
        "expected a boolean",
    ),
    (
        "all_exit",
        "an arrive without a thread count",
        lambda k: nb_body(k)[0].update(sync=False),
        "always names a thread count",
    ),
] + [
    (
        "meta_stop",
        f"a {ev} in a P0-6 KIR",
        lambda k, ev=ev: nb_body(k).append(
            {
                "op": "event",
                "ev": ev,
                "tensor": "meta",
                "offsets": c(0),
                "mask": None,
                "loc": "x.py:1",
            }
        ),
        f"{ev} in a P0-6 KIR",
    )
    for ev in ("gload", "gstore", "gatomic")
]

# P0-6 witness KIRs (tests/lean/nb wit_*, references/kir.md change 23)
WITNESS_MUTATIONS = [
    (
        "wit_ticket",
        "a take outside a witness KIR",
        lambda k: k["nbar"].pop("witness"),
        "gtake outside a P0-6 witness KIR (change 23)",
    ),
    (
        "wit_ticket",
        "a witness flag that is not a boolean",
        lambda k: k["nbar"].update(witness=1),
        "expected a boolean",
    ),
    (
        "wit_ticket",
        "a take bound at another width than its word's",
        lambda k: gs_ev(k, "gtake").update(w=64),
        "must be the sync word's width 32",
    ),
    (
        "wit_ticket",
        "a take whose test is no condition",
        lambda k: gs_ev(k, "gtake").update(accept=c(1)),
        "w=1",
    ),
    (
        "wit_ticket",
        "a take whose test reads a variable bound nowhere",
        lambda k: gs_ev(k, "gtake").update(
            accept={
                "e": "cmp",
                "o": "eq",
                "a": {"e": "var", "name": "zz", "w": 32},
                "b": c(0),
                "w": 1,
            }
        ),  # fmt: skip
        "unbound variable 'zz'",
    ),
    (
        "wit_dirty",
        "a write the run does not fix of a tensor that is no sync tensor",
        lambda k: gs_ev(k, "gdirty").update(tensor="out"),
        "'out' is not a sync tensor",
    ),
    (
        "wit_unknown",
        "an unknown value of width 16",
        lambda k: gs_ev(k, "unknown").update(w=16),
        "must be one of (1, 32, 64)",
    ),
    (
        "wit_unknown",
        "an unknown value without its reason",
        lambda k: gs_ev(k, "unknown").pop("why"),
        "missing field 'why'",
    ),
    (
        "uniform",
        "an unknown value outside a witness KIR",
        lambda k: nb_body(k).append(
            {
                "op": "event",
                "ev": "unknown",
                "var": "u",
                "w": 32,
                "why": "w",
                "loc": "x.py:1",
            }
        ),  # fmt: skip
        "unknown outside a P0-6 witness KIR (change 23)",
    ),
]


def drop(e, *fields):  # the event without `fields`
    for f in fields:
        e.pop(f)


def first(
    k, ev, field=None
):  # the first event `ev` (with `field`) of the KIR (depth first)
    def walk(stmts):
        for x in stmts:
            if x["op"] == "event" and x["ev"] == ev and (field is None or field in x):
                return x
            for key in ("then", "else", "body"):
                got = walk(x.get(key, []))
                if got is not None:
                    return got
        return None

    return next(e for r in k["roles"] if (e := walk(r["body"])) is not None)


def p1_event_in_p0(k):  # a P1 event in a P0 KIR (no top-level tmem)
    k["roles"][0]["body"].append(
        {"op": "event", "ev": "tmem_wait", "ld": True, "loc": "x.py:1"}
    )


def drain_arrive(k):  # s2t_drain: the compute role's (2 warps) S_drain arrive
    body = k["roles"][1]["body"][0]["body"]
    return next(s for s in body if s.get("ev") == "arrive" and s["bar"] == "S_drain")


def mma_events(k):  # same_role: the MMA of input mma_d_cp
    return k["roles"][0]["body"][2]["then"][0]


def m64(k, a_rects=4):  # same_role's MMA as an M = 64 one: d (and a) per lane quarter
    e = mma_events(k)
    d = next(r for r in e["rects"] if r["use"] == "d")
    a = next(
        (r for r in e["rects"] if r["use"] == "a"), {**d, "use": "a", "write": False}
    )
    quarter = [
        {"e": "bin", "w": 32, "o": "add", "a": d["lane"], "b": c(32 * q)}
        for q in range(4)
    ]
    e["rects"] = [{**d, "lane": quarter[q], "nlanes": 16} for q in range(4)] + [
        {**a, "lane": quarter[q], "nlanes": 16} for q in range(a_rects)
    ]


def cp_event(k):  # same_role: the first cp of input cp_cp
    return k["roles"][0]["body"][1]["then"][0]


def producer(k):
    return k["roles"][0]["body"]


def loop_body(k):
    return producer(k)[1]["body"]


def store_event(k):  # floor_tile_tail: the gstore
    return k["roles"][0]["body"][1]


def spill_then(k):  # tma_store_spill: the guarded block
    return k["roles"][0]["body"][4]["then"]


def nest_event(k):
    ev = loop_body(k)[2]
    loop_body(k)[2] = {
        "op": "event",
        "event": {key: v for key, v in ev.items() if key != "op"},
    }


def branch_local_use(k):
    k["roles"][1]["body"] += [
        {
            "op": "if",
            "cond": c(1, 1),
            "then": [{"op": "let", "var": "tmp", "expr": c(1)}],
            "else": [],
        },
        {"op": "let", "var": "use", "expr": {"e": "var", "name": "tmp", "w": 32}},
    ]


def relay_copy(k):  # cluster_dsmem_relay: the relay's complete_tx
    return k["roles"][0]["body"][0]["body"][3]


def remote_arrive(k):  # cluster_remote_arrive: the worker's arrive
    return k["roles"][0]["body"][0]


# (fixture, description, mutation, expected substring of some error)
def assume_stmt(k):
    return next(x for x in k["roles"][0]["body"] if x["op"] == "assume")


def role(k, name):  # the role of that name
    return next(r for r in k["roles"] if r["name"] == name)


def first_ev(stmts, ev):  # the first `ev` event of stmts (nested blocks included)
    for s in stmts:
        if s.get("ev") == ev:
            return s
        for key in ("body", "then", "else"):
            x = first_ev(s.get(key, []), ev)
            if x is not None:
                return x
    return None


def put_ev(k):  # handoff: the putter's first put
    return first_ev(role(k, "putter")["body"], "handoff_put")


def get_ev(k):  # handoff: the reader's first get
    return first_ev(role(k, "reader")["body"], "handoff_get")


def split_putter(k):  # handoff: the putter as two parts of one role group
    b = copy.deepcopy(role(k, "putter"))
    b["name"] = "putter_b"
    k["roles"].append(b)
    for r in k["roles"][2:]:
        r["group"] = "putter"


MUTATIONS = [
    (
        "tma_wrap",
        'an addr mark that is neither a boolean nor "tma" (KIR change 47)',
        lambda k: k["roles"][0]["body"][0]["offsets"].update(addr="tmap"),
        'expected a boolean or "tma"',
    ),
    (
        "pipeline_ok",
        "spins that are no list (KIR change 29)",
        lambda k: k.update(spins={"role": "producer", "loc": "k.py:1", "line": 3}),
        "expected a non-empty list",
    ),
    (
        "pipeline_ok",
        "no spins in a spins list",
        lambda k: k.update(spins=[]),
        "expected a non-empty list",
    ),
    (
        "pipeline_ok",
        "a spin of a role the KIR does not have",
        lambda k: k.update(spins=[{"role": "nobody", "loc": "k.py:1", "line": 3}]),
        "expected {role: a role's name",
    ),
    (
        "pipeline_ok",
        "a spin without its PTX line",
        lambda k: k.update(spins=[{"role": "producer", "loc": "k.py:1"}]),
        "expected {role: a role's name",
    ),
    (
        "part_stores",
        "a part of the whole element (KIR change 48)",
        lambda k: first_ev(k["roles"][0]["body"], "gstore").update(part=4),
        "part (change 48) must be a gstore's byte count that is less than and divides",
    ),
    (
        "part_stores",
        "a part that does not divide the element",
        lambda k: first_ev(k["roles"][0]["body"], "gstore").update(part=3),
        "part (change 48) must be a gstore's byte count that is less than and divides",
    ),
    (
        "part_stores",
        "a part on a gload",
        lambda k: k["roles"][0]["body"].append(
            {
                "op": "event",
                "ev": "gload",
                "tensor": "y",
                "offsets": {"t": "range", "start": 0, "end": 4, "shape": [4], "w": 32},
                "mask": None,
                "part": 1,
                "loc": "x.py:1",
            }
        ),
        "unknown field 'part'",
    ),
    (
        "storage_span",
        "an alloc that is no list (KIR change 50)",
        lambda k: k["tensors"][0].update(alloc={"lo": c(0, 64)}),
        "expected [lo, hi]",
    ),
    (
        "storage_span",
        "an alloc of one bound",
        lambda k: k["tensors"][0].update(alloc=[c(20, 64)]),
        "expected [lo, hi]",
    ),
    (
        "storage_span",
        "an alloc on a metadata tensor",
        lambda k: k["tensors"][1].update(metadata=True, alloc=[c(0, 64), c(20, 64)]),
        "only on a global data tensor",
    ),
    (
        "storage_span",
        "an alloc whose span starts past the base",
        lambda k: k["tensors"][0].update(alloc=[c(1, 64), c(20, 64)]),
        "must hold the base",
    ),
    (
        "storage_span",
        "an alloc whose span ends at the base",
        lambda k: k["tensors"][0].update(alloc=[c(-4, 64), c(0, 64)]),
        "must hold the base",
    ),
    (
        "storage_span",
        "an alloc bound naming no parameter",
        lambda k: k["tensors"][0].update(
            alloc=[{"e": "var", "name": "nope", "w": 64}, c(20, 64)]
        ),
        "unbound variable 'nope'",
    ),
    (
        "metadata_written",
        "metadata_written on a tensor that is not metadata (KIR change 41)",
        lambda k: k["tensors"][1].update(metadata_written=True),
        "true, only on a metadata tensor",
    ),
    (
        "metadata_written",
        "metadata_written false",
        lambda k: k["tensors"][0].update(metadata_written=False),
        "true, only on a metadata tensor",
    ),
    (
        "metadata_written",
        "a write of a metadata tensor without metadata_written",
        lambda k: k["tensors"][0].pop("metadata_written"),
        "'m' is a metadata tensor: a write of it needs metadata_written",
    ),
    (
        "inval_lifetime",
        "an inval without its index (KIR change 26)",
        lambda k: next(e for e in k["roles"][0]["body"] if e.get("ev") == "inval").pop(
            "idx"
        ),
        "missing field 'idx'",
    ),
    (
        "inval_lifetime",
        "an inval of an unknown barrier",
        lambda k: next(
            e for e in k["roles"][0]["body"] if e.get("ev") == "inval"
        ).update(bar="nope"),
        "unknown barrier 'nope'",
    ),
    (
        "wait_reach",
        "a wait_reach without its upper bound (KIR change 37)",
        lambda k: next(
            e for e in k["roles"][1]["body"] if e.get("ev") == "wait_reach"
        ).pop("hi"),
        "missing field 'hi'",
    ),
    (
        "wait_reach",
        "a wait_reach of an unknown barrier",
        lambda k: next(
            e for e in k["roles"][1]["body"] if e.get("ev") == "wait_reach"
        ).update(bar="nope"),
        "unknown barrier 'nope'",
    ),
    (
        "wait_reach",
        "a wait_reach bound of 1 bit",
        lambda k: next(
            e for e in k["roles"][1]["body"] if e.get("ev") == "wait_reach"
        ).update(lo={"e": "const", "v": 0, "w": 1}),
        "must have w=32",
    ),
    (
        "inval_lifetime",
        "an inval whose joined is no bool (KIR change 44)",
        lambda k: next(
            e for e in k["roles"][0]["body"] if e.get("ev") == "inval"
        ).update(joined=1),
        "expected a bool",
    ),
    (
        "barrier_place",
        "a barrier count that reads a tensor (KIR change 49: pid and nprog only)",
        lambda k: k["barriers"][0].update(
            count={"e": "load", "tensor": "out", "index": [c(0)], "w": 32}
        ),
        "'load' is not allowed in a barrier count",
    ),
    (
        "barrier_place",
        "a barrier count that reads a role's variable",
        lambda k: k["barriers"][0].update(count={"e": "var", "name": "v", "w": 32}),
        "unbound variable 'v'",
    ),
    (
        "barrier_place",
        "a barrier num that reads the program id (only the count may)",
        lambda k: k["barriers"][0].update(num={"e": "pid", "axis": 0, "w": 32}),
        "'pid' is not allowed in a host-side expression",
    ),
    (
        "barrier_place",
        "a barrier place that is no object (KIR change 25)",
        lambda k: k["barriers"][0].update(place="smem"),
        "expected an object",
    ),
    (
        "barrier_place",
        "a barrier place without its offset",
        lambda k: k["barriers"][0]["place"].pop("off"),
        "missing field 'off'",
    ),
    (
        "barrier_place",
        "a barrier place of an empty symbol",
        lambda k: k["barriers"][0]["place"].update(sym=""),
        "must not be empty",
    ),
    (
        "barrier_place",
        "a barrier place at a negative offset",
        lambda k: k["barriers"][0]["place"].update(off=-8),
        "must be >= 0",
    ),
    (
        "barrier_place",
        "a barrier place off an 8-byte boundary",
        lambda k: k["barriers"][0]["place"].update(off=68),
        "must be a multiple of 8",
    ),
    (
        "barrier_place",
        "two barrier arrays over the same bytes",
        lambda k: k["barriers"][1]["place"].update(off=72),
        "overlaps the bytes of $.barriers[0]",
    ),
    (
        "pipeline_ok",
        "a warp_sync in a P0 KIR",
        lambda k: k["roles"][0]["body"].append(
            {"op": "event", "ev": "warp_sync", "loc": "x.py:1"}
        ),
        "P1-2 events in a KIR whose 'p1' names neither P1-2 nor P1-3",
    ),
    (
        "handoff",
        "a handoff channel put by two roles (KIR change 17)",
        lambda k: role(k, "default")["body"].append(copy.deepcopy(put_ev(k))),
        "handoff channel 'mbox' is put by two roles",
    ),
    (
        "handoff",
        "a handoff channel no role puts",
        lambda k: get_ev(k).update(chan="other"),
        "handoff channel 'other' is put by no role",
    ),
    (
        "handoff",
        "a handoff value of width 64",
        lambda k: put_ev(k).update(value=c(1, 64)),
        "must have w=32",
    ),
    (
        "handoff",
        "a ring element index of width 64 (KIR change 22)",
        lambda k: put_ev(k).update(index=c(0, 64)),
        "must have w=32",
    ),
    (
        "handoff",
        "a role group that is not a string",
        lambda k: role(k, "putter").update(group=3),
        "expected a string",
    ),
    (
        "handoff",
        "an asynchronous handoff_put without its slot (KIR change 36)",
        lambda k: put_ev(k).update(cta=c(0)),
        "an asynchronous handoff_put needs `cta`, `bar` and `idx`",
    ),
    (
        "handoff",
        "an asynchronous handoff_put landing on an unknown barrier",
        lambda k: put_ev(k).update(cta=c(0), bar="nope", idx=c(0)),
        "unknown barrier 'nope'",
    ),
    (
        "assume",
        "an assume with an i32 condition (KIR change 16)",
        lambda k: assume_stmt(k).update(cond=c(1)),
        "condition must have w=1",
    ),
    (
        "assume",
        "an assume without a message",
        lambda k: assume_stmt(k).pop("msg"),
        "missing field 'msg'",
    ),
    (
        "assume",
        "an assume with a non-string message",
        lambda k: assume_stmt(k).update(msg=3),
        "expected a string",
    ),
    (
        "cluster_pair_tma",
        "cta_mask without a cluster",
        lambda k: k.pop("cluster"),
        "cta_mask without a cluster of more than one CTA",
    ),
    (
        "cluster_pair_tma",
        "cluster dims that are not positive",
        lambda k: k.update(cluster=[0, 1, 1]),
        "$.cluster: expected 3 positive ints",
    ),
    (
        "cluster_pair_tma",
        "a pair leader in a cluster of 3",
        lambda k: k.update(cluster=[3, 1, 1]),
        "a pair leader needs an even cluster size",
    ),
    (
        "cluster_remote_arrive",
        "an i64 CTA rank",
        lambda k: remote_arrive(k).update(cta=c(0, 64)),
        "must have w=32",
    ),
    (
        "cluster_dsmem_relay",
        "complete_tx without a CTA rank",
        lambda k: relay_copy(k).pop("cta"),
        "missing field 'cta'",
    ),
    (
        "cluster_dsmem_relay",
        "complete_tx in a cluster of one CTA",
        lambda k: k.update(cluster=[1, 1, 1]),
        "complete_tx without a cluster of more than one CTA",
    ),
    (
        "pipeline_ok",
        "unknown top-level field",
        lambda k: k.update(extra=1),
        "unknown field 'extra'",
    ),
    (
        "pipeline_ok",
        "unknown target",
        lambda k: k.update(target="sm_90"),
        "$.target: must be one of ('sm_100', 'sm_103')",
    ),
    (
        "pipeline_ok",
        "compiler without a version",
        lambda k: k.update(compiler={"name": "triton"}),
        "$.compiler: missing field 'version'",
    ),
    (
        "pipeline_ok",
        "compiler version that is not a string",
        lambda k: k.update(compiler={"name": "triton", "version": 3}),
        "$.compiler.version: expected a string",
    ),
    (
        "pipeline_ok",
        "wrong kir_version",
        lambda k: k.update(kir_version=2),
        "$.kir_version: must be 1",
    ),
    (
        "pipeline_ok",
        "unsupported width",
        lambda k: k["grid"][1].update(w=16),
        "'w' must be one of",
    ),
    (
        "pipeline_ok",
        "unknown bin op",
        lambda k: k["grid"][0].update(o="pow"),
        "unknown bin op 'pow'",
    ),
    (
        "pipeline_ok",
        "literal too wide",
        lambda k: k["grid"].__setitem__(1, c(1 << 32)),
        "does not fit in 32 bits",
    ),
    (
        "pipeline_ok",
        "pid in a host expression",
        lambda k: k["grid"].__setitem__(1, {"e": "pid", "axis": 0, "w": 32}),
        "'pid' is not allowed in a host-side expression",
    ),
    (
        "pipeline_ok",
        "unbound variable",
        lambda k: producer(k)[0].update(expr={"e": "var", "name": "nope", "w": 32}),
        "unbound variable 'nope'",
    ),
    (
        "pipeline_ok",
        "operand width mismatch",
        lambda k: producer(k)[0]["expr"].update(b=c(64, 64)),
        "operand b has w=64, node has w=32",
    ),
    (
        "pipeline_ok",
        "ext that does not widen",
        lambda k: producer(k)[0].update(
            expr={"e": "ext", "signed": True, "w": 32, "a": c(1)}
        ),
        "ext must widen",
    ),
    (
        "pipeline_ok",
        "assignment to a param",
        lambda k: producer(k).insert(0, {"op": "let", "var": "N", "expr": c(1)}),
        "'N' is a param or for variable and cannot be assigned",
    ),
    (
        "pipeline_ok",
        "assignment to a for variable",
        lambda k: loop_body(k).append({"op": "let", "var": "k", "expr": c(0)}),
        "'k' is a param or for variable and cannot be assigned",
    ),
    (
        "pipeline_ok",
        "assignment changing the width",
        lambda k: loop_body(k).append({"op": "let", "var": "s", "expr": c(0, 64)}),
        "assignment changes the width of 's' from 32 to 64",
    ),
    (
        "pipeline_ok",
        "use of a branch-local variable",
        branch_local_use,
        "unbound variable 'tmp'",
    ),
    ("pipeline_ok", "nested event object", nest_event, "expected 'ev' in"),
    (
        "desc_view",
        "a view offset that is no int (KIR change 31)",
        lambda k: k["case"]["inputs"][0]["views"]["desc_dko"].update(offset="0"),
        "expected an int (elements)",
    ),
    (
        "desc_view",
        "a view of no tensor of the KIR",
        lambda k: k["case"]["inputs"][0]["views"]["desc_dko"].update(of="nope"),
        "a view and the tensor it is a view of are two tensors of the KIR",
    ),
    (
        "desc_view",
        "a view of itself",
        lambda k: k["case"]["inputs"][0]["views"]["desc_dko"].update(of="desc_dko"),
        "a view and the tensor it is a view of are two tensors of the KIR",
    ),
    (
        "desc_view",
        "a view's unchecked that is not true",
        lambda k: k["case"]["inputs"][0]["views"]["desc_dko"].update(unchecked=False),
        "expected true (or no key)",
    ),
    (
        "desc_view",
        "an output view of a workspace tensor (KIR change 31: its coverage would go unchecked)",
        lambda k: k["tensors"][0].update(role="workspace")
        or k["case"]["inputs"][0]["intended_writes"].pop("dkp"),
        "an output tensor is a view of an output tensor only",
    ),
    (
        "desc_view",
        "a view of a view",
        lambda k: k["case"]["inputs"][0]["views"].update(
            dkp={"of": "desc_dko", "offset": 0}
        ),
        "is a view itself",
    ),
    (
        "desc_view",
        "a view with its own intended_writes",
        lambda k: k["case"]["inputs"][0]["intended_writes"].update(desc_dko="all"),
        "a view has no intended_writes of its own",
    ),
    (
        "desc_view",
        "a view of another element size",
        lambda k: k["tensors"][1].update(elem_bytes=4),
        "a view has the element size of the tensor it is a view of",
    ),
    (
        "pipeline_ok",
        "frontend notes not a list (KIR change 27)",
        lambda k: k.update(notes={"loc": "k.py:1", "msg": "m"}),
        "expected a list of {loc, msg} objects",
    ),
    (
        "pipeline_ok",
        "a frontend note without its msg",
        lambda k: k.update(notes=[{"loc": "k.py:1"}]),
        "expected a list of {loc, msg} objects",
    ),
    (
        "pipeline_ok",
        "a frontend note with another field",
        lambda k: k.update(notes=[{"loc": "k.py:1", "msg": "m", "spec": "P0-6"}]),
        "expected a list of {loc, msg} objects",
    ),
    (
        "pipeline_ok",
        "a frontend note whose msg is no string",
        lambda k: k.update(notes=[{"loc": "k.py:1", "msg": 3}]),
        "expected a list of {loc, msg} objects",
    ),
    (
        "pipeline_ok",
        "event without loc",
        lambda k: loop_body(k)[5].pop("loc"),
        "missing field 'loc'",
    ),
    (
        "pipeline_ok",
        "unknown barrier",
        lambda k: loop_body(k)[2].update(bar="nope"),
        "unknown barrier 'nope'",
    ),
    (
        "pipeline_ok",
        "TMA on an unknown descriptor",
        lambda k: loop_body(k)[5].update(desc="nope"),
        "'nope' is not a desc tensor",
    ),
    (
        "pipeline_ok",
        "TMA coordinate rank",
        lambda k: k["roles"][1]["body"][1]["coords"].pop(),
        "rank 1 != tensor rank 2",
    ),
    (
        "pipeline_ok",
        "desc tensor without box",
        lambda k: k["tensors"][0].pop("box"),
        "missing field 'box'",
    ),
    (
        "pipeline_ok",
        "a desc origin with another field (KIR change 21)",
        lambda k: k["tensors"][0].update(
            origin={"param": "X", "encode": "h.py:1", "base": "x"}
        ),
        "origin",
    ),
    (
        "pipeline_ok",
        "input without a param",
        lambda k: k["case"]["inputs"][0]["params"].pop("K_TILES"),
        "missing param 'K_TILES'",
    ),
    (
        "pipeline_ok",
        "param out of range",
        lambda k: k["case"]["inputs"][0]["params"].update(N=1 << 31),
        "does not fit in 32 bits",
    ),
    (
        "pipeline_ok",
        "intended writes on an input tensor",
        lambda k: k["case"]["inputs"][0].update(intended_writes={"a": "all"}),
        "not an output tensor",
    ),
    (
        "pipeline_ok",
        "all_rows_of_segments without segments",
        lambda k: k["case"]["inputs"][0].update(
            intended_writes={"out": "all_rows_of_segments"}
        ),
        "needs a tensor with segments",
    ),
    (
        "pipeline_ok",
        "unknown intended_writes value (the opt-out is spelled unchecked)",
        lambda k: k["case"]["inputs"][0].update(intended_writes={"out": "none"}),
        "expected one of ('all_rows_of_segments', 'all', 'unchecked')",
    ),
    (
        "trunc_offset_wrap",
        "addr on trunc that is not a boolean",
        lambda k: k["roles"][0]["body"][1]["expr"].update(addr=1),
        "addr: expected a boolean",
    ),
    (
        "floor_tile_tail",
        "mask that is not i1",
        lambda k: store_event(k)["mask"].update(w=32),
        "mask must have w=1",
    ),
    (
        "floor_tile_tail",
        "range shape",
        lambda k: store_event(k)["offsets"]["b"]["a"]["a"].update(end=8),
        "range shape must be [8]",
    ),
    (
        "floor_tile_tail",
        "bcast to a wrong shape",
        lambda k: store_event(k)["offsets"]["b"].update(axis=1),
        "cannot give shape",
    ),
    (
        "tma_store_spill",
        "segment field no work event defines",
        lambda k: spill_then(k).pop(0),
        "no work event defines field 'batch'",
    ),
    (
        "tma_store_spill",
        "missing metadata contents",
        lambda k: k["case"]["inputs"][0].pop("metadata"),
        "missing contents of metadata tensor 'cu_seqlens'",
    ),
    (
        "tma_store_spill",
        "tma_store to a tensor declared input",
        lambda k: next(t for t in k["tensors"] if t["name"] == "out").update(
            role="input"
        ),
        "tma_store writes 'out', declared role 'input'",
    ),
    (
        "floor_tile_tail",
        "gstore to a tensor declared input",
        lambda k: next(t for t in k["tensors"] if t["name"] == "out").update(
            role="input"
        ),
        "gstore writes 'out', declared role 'input'",
    ),
    (
        "tma_store_spill",
        "load from a non-metadata tensor",
        lambda k: k["roles"][0]["body"][1]["expr"].update(tensor="out"),
        "'out' is not a metadata tensor",
    ),
    (
        "pipeline_ok",
        "region event (removed: P0-5 takes the case's elision_flags)",
        lambda k: loop_body(k).append(
            {"op": "event", "ev": "region", "name": "FULL_TILES", "loc": "x.py:1"}
        ),
        "expected 'ev' in",
    ),
    (
        "pipeline_ok",
        "elision_flags that is not a list",
        lambda k: k["case"].update(elision_flags="FULL_TILES"),
        "$.case.elision_flags: expected a list of distinct flag names",
    ),
    (
        "pipeline_ok",
        "elision flag that is not a string",
        lambda k: k["case"].update(elision_flags=[1]),
        "$.case.elision_flags: expected a list of distinct flag names",
    ),
    (
        "pipeline_ok",
        "repeated elision flag",
        lambda k: k["case"].update(elision_flags=["FULL_TILES", "FULL_TILES"]),
        "$.case.elision_flags: expected a list of distinct flag names",
    ),
    (
        "pipeline_ok",
        "elision_flags on an input (a case-level key)",
        lambda k: k["case"]["inputs"][0].update(elision_flags=["FULL_TILES"]),
        "unknown field 'elision_flags'",
    ),
]

# (fixture, description, mutation): valid KIR after the mutation
ACCEPTED = [
    (
        "barrier_place",
        "a barrier count of the CTA's program id and the grid size (KIR change 49)",
        lambda k: k["barriers"][0].update(
            count={
                "e": "bin",
                "o": "xor",
                "w": 32,
                "b": c(130),
                "a": {
                    "e": "bin",
                    "o": "mul",
                    "w": 32,
                    "a": c(2),
                    "b": {
                        "e": "bin",
                        "o": "and",
                        "w": 32,
                        "b": {"e": "nprog", "axis": 0, "w": 32},
                        "a": {"e": "pid", "axis": 0, "w": 32},
                    },
                },
            }  # fmt: skip
        ),
    ),
    (
        "tma_wrap",
        "a scalar Expr with a tma addr mark (KIR change 47)",
        lambda k: k["roles"][0]["body"][0]["offsets"]["b"].update(
            a={
                "e": "bin",
                "o": "mul",
                "a": c(2, 64),
                "b": c(3, 64),
                "w": 64,
                "addr": "tma",
            }
        ),
    ),
    ("handoff", "the putters of a channel: the parts of one role group", split_putter),
    (
        "gsync/meta_sync",
        "a gload of a metadata_written sync tensor's word, beside its load (KIR change 41)",
        lambda k: sync_gload(k, "sched"),
    ),
    (
        "pipeline_ok",
        "spins (KIR change 29)",
        lambda k: k.update(spins=[{"role": "consumer", "loc": "k.py:1", "line": 3}]),
    ),
    (
        "lazy/lazy",
        "a let that says it is not lazy (KIR change 42)",
        lambda k: lz_mode(k, 0)[0].update(lazy=False),
    ),  # fmt: skip
    ("pipeline_ok", "target sm_103", lambda k: k.update(target="sm_103")),
    (
        "pipeline_ok",
        "frontend notes (KIR change 27)",
        lambda k: k.update(notes=[{"loc": "k.py:1", "msg": "an .aligned instruction"}]),
    ),
    (
        "pipeline_ok",
        "a desc read through a pointer parameter (KIR change 21)",
        lambda k: k["tensors"][0].update(origin={"param": "X", "encode": "h.py:1"}),
    ),
    (
        "handoff",
        "ring element indices (KIR change 22)",
        lambda k: (put_ev(k).update(index=c(1)), get_ev(k).update(index=c(1))),
    ),
    (
        "floor_tile_tail",
        "gstore to a workspace tensor",
        lambda k: (
            next(t for t in k["tensors"] if t["name"] == "out").update(
                role="workspace"
            ),
            k["case"]["inputs"][0].pop("intended_writes", None),
            [i.pop("intended_writes", None) for i in k["case"]["inputs"]],
        ),
    ),
    (
        "pipeline_ok",
        "compiler",
        lambda k: k.update(compiler={"name": "nvidia-cutlass-dsl", "version": "4.4.2"}),
    ),
    (
        "pipeline_ok",
        "elision flags no input names",
        lambda k: k["case"].update(elision_flags=["FULL_TILES", "EVEN_N"]),
    ),
    # KIR change 52
    (
        "pipeline_ok",
        "a V KIR without value statements",
        lambda k: k.update(values=True),
    ),
    ("pipeline_ok", "values false", lambda k: k.update(values=False)),
    (
        "values/softmax_row",
        "a vload without other and mask",
        lambda k: (vs(k, "vload").pop("other"), vs(k, "vload").update(mask=None)),
    ),
    (
        "values/rmsnorm_row",
        "shared byte offsets of 64 bits",
        lambda k: vs(k, "vload", "part").update(
            offsets={
                "t": "ext",
                "signed": False,
                "a": vs(k, "vload", "part")["offsets"],
                "shape": [128],
                "w": 64,
            }
        ),  # fmt: skip
    ),
    (
        "values/cast_quant",
        "a value variable assigned again with its format",
        lambda k: insert_after(
            k, "vlet", "xc", {"op": "vlet", "var": "xc", "loc": VLOC, "v": vv("xz")}
        ),  # fmt: skip
    ),
]


P1_MUTATIONS = [
    (
        "maybe_arm",
        'a tmem maybe that is neither true nor "arm" (KIR change 45)',
        lambda k: first_ev(k["roles"][1]["body"], "tmem").update(maybe="yes"),
        'expected true or "arm" (KIR change 45)',
    ),
    (
        "maybe_arm",
        'a tmem_wait maybe "arm" (KIR change 45)',
        lambda k: first_ev(k["roles"][1]["body"], "tmem_wait").update(maybe="arm"),
        "expected true (KIR change 45)",
    ),
    (
        "maybe_arm",
        "a maybe mma (KIR change 45)",
        lambda k: first_ev(k["roles"][0]["body"], "tmem").update(maybe=True),
        "only a tcgen05.ld or st may be maybe",
    ),
    (
        "s2t_race",
        "spins in a P1 KIR (KIR change 29)",
        lambda k: k.update(
            spins=[{"role": k["roles"][0]["name"], "loc": "k.py:1", "line": 3}]
        ),
        "only a P0 KIR has 'spins'",
    ),
    (
        "s2t_race",
        "zero base with 256 columns",
        lambda k: k["tmem"].update(cols=256),
        "'zero' (absolute addresses) needs",
    ),
    (
        "s2t_race",
        "tmem without P1 events",
        lambda k: k.update(roles=[{**k["roles"][0], "body": []}]),
        "a top-level 'tmem' without",
    ),
    (
        "s2t_race",
        "cp in a 2-warp role",
        lambda k: k["roles"][0].update(warps=2),
        "cp/mma roles must be one warp",
    ),
    (
        "s2t_drain",
        "one arrival per arrive of a 2-warp role (a thread-0 arrive)",
        lambda k: drain_arrive(k).pop("per_warp"),
        "1 arrival(s) per arrive in a role of 2 warps",
    ),
    (
        "same_role",
        "unknown rect use",
        lambda k: cp_event(k)["rects"][0].update(use="meta"),
        "must be one of ('data'",
    ),
    (
        "named_bars",
        "non-constant named_bar id",
        lambda k: k["roles"][0]["body"][2]["then"][0].update(
            id={"e": "var", "name": "MODE", "w": 32}
        ),
        "named barrier id and count must be const Exprs",
    ),
    (
        "same_role",
        "mma without a d rect",
        lambda k: mma_events(k).update(
            rects=mma_events(k)["rects"][:0]
            + [{**mma_events(k)["rects"][0], "use": "a", "write": False}]
        ),
        "an mma has exactly one d write",
    ),
    (
        "same_role",
        "an mma with two d rects",
        lambda k: mma_events(k)["rects"].append(
            next(r for r in mma_events(k)["rects"] if r["use"] == "d")
        ),
        "an mma has exactly one d write",
    ),
    (
        "same_role",
        "an M = 64 mma with one a read (KIR change 30)",
        lambda k: m64(k, a_rects=1),
        "an mma has exactly one d write",
    ),
    (
        "same_role",
        "ld writing",
        lambda k: cp_event(k).update(inst="ld"),
        "an ld has only data reads",
    ),
    (
        "named_bars",
        "named_bar count 48",
        lambda k: k["roles"][0]["body"][2]["then"][0].update(count=c(48)),
        "positive multiple of 32",
    ),
    (
        "cross_warp",
        "a warp_sync in a KIR whose p1 does not name P1-2",
        lambda k: k["roles"][0]["body"].append(
            {"op": "event", "ev": "warp_sync", "loc": "x.py:1"}
        ),
        "P1-2 events in a KIR whose 'p1' names neither P1-2 nor P1-3",
    ),
    (
        "named_bars",
        "named_bar all in a P1 KIR",
        lambda k: k["roles"][0]["body"][2]["then"][0].update({"all": True}),
        "only in a P0-6 KIR",
    ),
]


def who_arrive(k):  # issuer_release: st's arrive naming its issuer (KIR change 46)
    return first(k, "arrive", "who")


P1_2_MUTATIONS = [
    (
        "issuer_release",
        "an arrive's who in a KIR whose p1 names neither P1-2 nor P1-3 (KIR change 46)",
        lambda k: k.pop("p1"),
        "an arrive's who in a KIR whose 'p1' names neither P1-2 nor P1-3",
    ),
    (
        "issuer_release",
        "an arrive's who without its lane",
        lambda k: who_arrive(k)["who"].pop("lane"),
        "expected an object with exactly 'warp' and 'lane'",
    ),
    (
        "issuer_release",
        "an arrive's who of another width",
        lambda k: who_arrive(k)["who"].update(lane=c(0, 64)),
        "expected a w=32 Expr, got w=64",
    ),
    (
        "issuer_release",
        "a per_warp arrive with who",
        lambda k: who_arrive(k).update(per_warp=True),
        "an arrive with 'who' (one issuing thread) cannot be 'per_warp'",
    ),
    (
        "same_thread",
        "P1-2 events without p1",
        lambda k: k.pop("p1"),
        "P1-2 events in a KIR whose 'p1' names neither P1-2 nor P1-3",
    ),
    (
        "same_thread",
        "p1 naming P1-1 without tmem",
        lambda k: k.update(p1=["P1-1", "P1-2"]),
        "names P1-1 iff the KIR has a top-level 'tmem'",
    ),
    (
        "same_thread",
        "unknown p1 label",
        lambda k: k.update(p1=["P1-9"]),
        "expected a non-empty list of distinct labels",
    ),
    (
        "same_thread",
        "bulk_store of an unknown kind",
        lambda k: first(k, "bulk_store").update(kind="gather"),
        "must be one of ('tensor'",
    ),
    (
        "same_thread",
        "a warp-collective write with a lane",
        lambda k: first(k, "smem_write").update(sync=True, lane=c(3)),
        "a warp-collective write (sync) has no lane",
    ),
    (
        "same_thread",
        "bulk_wait with a negative count",
        lambda k: first(k, "bulk_wait").update(n=-1),
        ".n: must be >= 0",
    ),
    (
        "landing",
        "a landing's mbarrier slot on a write that is not async",
        lambda k: first(k, "smem_write", "bar").pop("async"),
        "bar and idx name the mbarrier of an async landing",
    ),
    (
        "landing",
        "a landing's mbarrier without its index",
        lambda k: first(k, "smem_write", "bar").pop("idx"),
        "bar and idx name the mbarrier of an async landing",
    ),
    (
        "pair_chain",
        "a landing's leader without its mbarrier slot",
        lambda k: drop(first(k, "smem_write", "leader"), "bar", "idx"),
        "bar and idx name the mbarrier of an async landing",
    ),
    (
        "pair_chain",
        "a landing's leader that is no boolean",
        lambda k: first(k, "smem_write", "leader").update(leader=1),
        "leader",
    ),
    (
        "misses",
        "a store's misses that is no list (KIR change 19)",
        lambda k: first(k, "bulk_store", "misses").update(
            misses={"lo": 0, "hi": 4, "what": "an mbarrier object"}
        ),
        "misses: expected a non-empty list",
    ),
    (
        "misses",
        "a store's empty misses",
        lambda k: first(k, "bulk_store", "misses").update(misses=[]),
        "misses: expected a non-empty list",
    ),
    (
        "misses",
        "a run of misses without what",
        lambda k: first(k, "bulk_store", "misses")["misses"][0].pop("what"),
        "missing field 'what'",
    ),
    (
        "misses",
        "a run of misses with an unknown field",
        lambda k: first(k, "bulk_store", "misses")["misses"][0].update(cta=c(1)),
        "unknown field 'cta'",
    ),
    (
        "misses",
        "an empty run of misses",
        lambda k: first(k, "bulk_store", "misses")["misses"][1].update(hi=64),
        "a run needs lo < hi",
    ),
    (
        "misses",
        "a run of misses whose bound is no integer",
        lambda k: first(k, "bulk_store", "misses")["misses"][0].update(lo=c(0)),
        ".lo: expected an integer",
    ),
    (
        "misses",
        "a run of misses whose what is no string",
        lambda k: first(k, "bulk_store", "misses")["misses"][0].update(what=["x"]),
        ".what: expected a string",
    ),
    (
        "same_thread",
        "misses on a generic write (only an async-proxy landing's, KIR change 24)",
        lambda k: first(k, "smem_write").update(
            misses=[{"lo": 0, "hi": 4, "what": "an mbarrier object"}]
        ),
        "only on an async-proxy landing (proxy)",
    ),
    (
        "same_thread",
        "a warp_sync with a field",
        lambda k: first(k, "warp_sync").update(warp=c(0)),
        "unknown field 'warp'",
    ),
    (
        "staging",
        "cta_threads not a multiple of 32",
        lambda k: k.update(cta_threads=100),
        "positive multiple of 32",
    ),
    (
        "staging",
        "cta_threads below the roles' threads",
        lambda k: k.update(cta_threads=64),
        "at least the roles' threads",
    ),
]


def p1_3_ev(k, ev, field=None):  # p1_3: the first `ev` event (with `field`)
    return first(k, ev, field)


def fence_lane_no_warp(e):  # a one-thread proxy_fence's lane without its warp
    e.pop("warp")
    e["lane"] = c(0)


P1_3_MUTATIONS = [
    (
        "slot_reuse",
        "an smem_read in a KIR whose p1 does not name P1-3 (KIR change 24)",
        lambda k: k.update(p1=["P1-2"]),
        "smem_read in a KIR whose 'p1' does not name P1-3",
    ),
    (
        "slot_reuse",
        "an arrive's every in a KIR whose p1 names neither P1-2 nor P1-3 (KIR change 39)",
        lambda k: k.pop("p1"),
        "an arrive's every in a KIR whose 'p1' names neither P1-2 nor P1-3",
    ),
    (
        "slot_reuse",
        "an smem_write's proxy in a KIR whose p1 does not name P1-3",
        lambda k: k.update(p1=["P1-2"]),
        "an smem_write's proxy in a KIR whose 'p1' does not name P1-3",
    ),
    (
        "slot_reuse",
        "a proxy_fence in a KIR whose p1 does not name P1-3",
        lambda k: k.update(p1=["P1-2"]),
        "proxy_fence in a KIR whose 'p1' does not name P1-3",
    ),
    (
        "slot_reuse",
        "an arrive's every that is no boolean",
        lambda k: p1_3_ev(k, "arrive", "every").update(every=1),
        ".every: expected a boolean",
    ),
    (
        "slot_reuse",
        "an smem_write's proxy other than async",
        lambda k: p1_3_ev(k, "smem_write", "proxy").update(proxy="generic"),
        'must be "async", on an async landing',
    ),
    (
        "slot_reuse",
        "an async-proxy write that is not async",
        lambda k: p1_3_ev(k, "smem_write", "proxy").pop("async"),
        'must be "async", on an async landing',
    ),
    (
        "multicast",
        "a multicast landing's slot without proxy",
        lambda k: p1_3_ev(k, "smem_write", "cta").pop("proxy"),
        "bar and idx name the mbarrier of an async landing",
    ),
    (
        "multicast",
        "a multicast landing's slot with leader",
        lambda k: p1_3_ev(k, "smem_write", "cta").update(leader=True),
        "bar and idx name the mbarrier of an async landing",
    ),
    (
        "slot_reuse",
        "an smem_read of zero bytes",
        lambda k: p1_3_ev(k, "smem_read").update(bytes=0),
        ".bytes: must be >= 1",
    ),
    (
        "slot_reuse",
        "an smem_read whose mask is not 1-bit",
        lambda k: p1_3_ev(k, "smem_read").update(
            mask={"t": "full", "v": 1, "shape": [128], "w": 32}
        ),
        "mask must have w=1",
    ),
    (
        "slot_reuse",
        "an smem_read whose mask has another shape",
        lambda k: p1_3_ev(k, "smem_read").update(
            mask={"t": "full", "v": 1, "shape": [64], "w": 1}
        ),
        "mask shape [64] != offsets shape [128]",
    ),
    (
        "lane_identity",
        "an smem_read with a lane but no warp",
        lambda k: p1_3_ev(k, "smem_read").pop("warp"),
        "a lane needs a warp",
    ),
    (
        "slot_reuse",
        "a proxy_fence with a lane but no warp",
        lambda k: fence_lane_no_warp(p1_3_ev(k, "proxy_fence", "warp")),
        "a lane needs a warp",
    ),
    (
        "remote_read",
        "a proxy_fence whose cluster is no boolean",
        lambda k: p1_3_ev(k, "proxy_fence", "cluster").update(cluster=1),
        ".cluster: expected a boolean",
    ),
    (
        "slot_reuse",
        "an smem_read whose offsets are 1-bit",
        lambda k: p1_3_ev(k, "smem_read").update(
            offsets={"t": "full", "v": 1, "shape": [1], "w": 1}
        ),
        "byte offsets must have w=32 or 64",
    ),
    (
        "misses",
        "an smem_write's misses in a KIR whose p1 does not name P1-3",
        lambda k: k.update(p1=["P1-2"]),
        "an smem_write's misses in a KIR whose 'p1' does not name P1-3",
    ),
    (
        "misses",
        "misses on a generic smem_write",
        lambda k: p1_3_ev(k, "smem_write", "misses").pop("proxy"),
        "only on an async-proxy landing (proxy)",
    ),
    (
        "misses",
        "an smem_write's misses run with lo >= hi",
        lambda k: p1_3_ev(k, "smem_write", "misses")["misses"][0].update(lo=1032),
        "a run needs lo < hi",
    ),
]


COUNTER_MUTATIONS = [
    (
        "pair",
        "a counter event of an undeclared counter (KIR change 35)",
        lambda k: gs_ev(k, "ctr_init").update(ctr="nope"),
        "unknown counter 'nope'",
    ),
    (
        "pair",
        "counter events without counters",
        lambda k: k.pop("counters"),
        "a counter event in a KIR without 'counters'",
    ),
    (
        "pair",
        "counters that are no list",
        lambda k: k.update(counters="dq"),
        "expected a non-empty list of distinct names",
    ),
    (
        "pair",
        "a counter declared twice",
        lambda k: k.update(counters=["dq", "dq"]),
        "expected a non-empty list of distinct names",
    ),
    (
        "pair",
        "a spin with an equality test",
        lambda k: gs_ev(k, "ctr_wait").update(cmp="eq"),
        "expected one of ['sle', 'slt', 'ule', 'ult']",
    ),
    (
        "pair",
        "an add of a 64-bit value",
        lambda k: gs_ev(k, "ctr_add").update(n=c(1, 64)),
        "must have w=32",
    ),
    (
        "pair",
        "a spin bound of 64 bits",
        lambda k: gs_ev(k, "ctr_wait").update(bound=c(1, 64)),
        "must have w=32",
    ),
    (
        "pair",
        "counters in a P0-6 KIR",
        lambda k: k.update(nbar={}),
        "only a P0 KIR has 'counters'",
    ),
]

# (P1 fixture, description, mutation): valid P1 KIR after the mutation
P1_ACCEPTED = [
    ("same_role", "an M = 64 mma: four d and a rects of 16 lanes (KIR change 30)", m64),
    ("same_role", "an M = 64 mma without a TMEM A", lambda k: m64(k, a_rects=0)),
]


def lz_mode(k, m):  # lazy/lazy: the statements of MODE m
    return k["roles"][0]["body"][m]["then"]


LAZY_MUTATIONS = [
    (
        "lazy",
        "a lazy flag on an if (KIR change 42)",
        lambda k: k["roles"][0]["body"][0].update(lazy=True),
        "unknown field 'lazy'",
    ),
    (
        "lazy",
        "a lazy flag on an event",
        lambda k: lz_mode(k, 3)[0].update(lazy=True),
        "unknown field 'lazy'",
    ),
    (
        "lazy",
        "a lazy flag that is no boolean",
        lambda k: lz_mode(k, 0)[0].update(lazy=1),
        "expected a boolean",
    ),
    (
        "lazy",
        "a read of a lazy let's variable before the let",
        lambda k: lz_mode(k, 2).reverse(),
        "unbound variable 'd'",
    ),
]


def vs(k, op, var=None, n=0):  # values: the n-th value statement `op` (binding `var`)
    found = []

    def walk(stmts):
        for x in stmts:
            if x["op"] == op and var in (None, x.get("var")):
                found.append(x)
            for key in ("then", "else", "body"):
                walk(x.get(key, []))

    for r in k["roles"]:
        walk(r["body"])
    return found[n]


def vv(name, fmt="f32"):  # a value variable's VExpr
    return {"x": "var", "name": name, "fmt": fmt}


def vk(bits, fmt="f32"):  # a constant VExpr
    return {"x": "const", "bits": bits, "fmt": fmt}


def lanes(n, w=32):  # range(0, n) as a TExpr of width w
    return {"t": "range", "start": 0, "end": n, "shape": [n], "w": w}


def insert_after(
    k, op, var, stmt
):  # `stmt` after the value statement `op` binding `var`
    def walk(stmts):
        for i, x in enumerate(stmts):
            if x["op"] == op and x.get("var") == var:
                stmts.insert(i + 1, stmt)
                return True
            if any(walk(x.get(key, [])) for key in ("then", "else", "body")):
                return True
        return False

    assert walk(k["roles"][0]["body"])


def after_if(k, stmt):  # value_ops: `stmt` after its if
    body = k["roles"][0]["body"]
    body.insert(next(i for i, x in enumerate(body) if x["op"] == "if") + 1, stmt)


def vlet_v(k, var):  # the VExpr of the vlet of `var`
    return vs(k, "vlet", var)["v"]


VLOC = "v.py:1"
# PTX's rounding modifiers and .sat of the ops (kir.md "Values"), written out (not frontend/kir.py's
# tables, which these tests pin): those that need a rounding mode, those that may have one, and
# those that take sat
PTX_RND_REQUIRED = ("fma", "div", "sqrt", "rcp")
PTX_RND_OPTIONAL = ("add", "sub", "mul")
PTX_SAT = ("add", "sub", "mul", "fma")
# The cvts between float formats that do not round, which take no rounding mode; every other one
# between two float formats needs one (PTX requires the modifier on every conversion that may
# round, and on every one from or to tf32 and the 8-, 6- and 4-bit formats)
PTX_CVT_EXACT = (
    ("f16", "f32"),
    ("f16", "f64"),
    ("bf16", "f32"),
    ("bf16", "f64"),
    ("f32", "f64"),
)
CVT_ROUNDS = [(fa, f) for fa in kir.VFMT_FLOATS for f in kir.VFMT_FLOATS
              if fa != f and (fa, f) not in PTX_CVT_EXACT]  # fmt: skip


def cvt_between(
    fa, f, **mods
):  # value_ops: cvt_rn's cvt as one from a constant of fa to f
    v = {"x": "cvt", "a": {"x": "const", "bits": 0, "fmt": fa}, "fmt": f, **mods}
    return lambda k: vs(k, "vlet", "cvt_rn").update(v=v)


# A TMA descriptor tensor a value statement must not access (KIR change 52: global tensors only)
DESC = {"name": "d", "kind": "desc", "elem_bytes": 4, "shape": [c(32)], "strides": [c(1)],
        "segments": None, "role": "input", "metadata": False, "box": [32]}  # fmt: skip
# KIR change 52: V KIR fixtures (tests/lean/values) with a broken value statement or VExpr
VALUE_MUTATIONS = [
    ("softmax_row", "a value statement in a KIR without values", lambda k: k.pop("values"),
     "vload outside a V KIR (top-level 'values' true, change 52)"),
    ("rmsnorm_row", "named barriers in a P0 KIR that is no V KIR", lambda k: k.update(values=False),
     "tmem, tmem_wait or named_bar events without a top-level 'tmem'"),
    ("softmax_row", "values that is no boolean", lambda k: k.update(values=1),
     "$.values: expected a boolean"),
    ("softmax_row", "values in a P1 KIR", lambda k: k.update(p1=["P1-2"]),
     "only in a P0 KIR (a V KIR, change 52)"),
    ("softmax_row", "a value statement without a loc", lambda k: vs(k, "vlet", "m").pop("loc"),
     "missing field 'loc'"),
    ("softmax_row", "a lazy flag on a vlet", lambda k: vs(k, "vlet", "m").update(lazy=True),
     "unknown field 'lazy'"),
    ("softmax_row", "a VExpr of an unknown kind",
     lambda k: vs(k, "vlet", "m").update(v={"x": "fadd", "fmt": "f32"}),
     "expected a VExpr with 'x' in"),
    ("softmax_row", "a VExpr without a format", lambda k: vlet_v(k, "m").pop("fmt"),
     "missing field 'fmt'"),
    ("value_ops", "a 65-bit format", lambda k: vlet_v(k, "k_b64").update(fmt="b65"),
     "expected a value format"),
    ("value_ops", "a 0-bit format", lambda k: vlet_v(k, "k_b1").update(fmt="u0"),
     "expected a value format"),
    ("value_ops", "an unknown float format", lambda k: vlet_v(k, "k_f16").update(fmt="f8"),
     "expected a value format"),
    ("value_ops", "a constant past its width", lambda k: vlet_v(k, "k_u33").update(bits=1 << 33),
     "8589934592 does not fit in 33 bits"),
    ("value_ops", "a negative constant", lambda k: vlet_v(k, "k_s8").update(bits=-1),
     ".bits: must be >= 0"),
    ("value_ops", "a boolean constant", lambda k: vlet_v(k, "k_pred").update(bits=True),
     ".bits: expected an integer"),
    ("value_ops", "an fma of two operands", lambda k: vlet_v(k, "op_fma")["args"].pop(),
     "fma takes 3 operand(s), got 2"),
    ("value_ops", "an op on an operand of another format",
     lambda k: vlet_v(k, "op_add")["args"].__setitem__(0, vv("h", "f16")),
     "operand of format f16, the op's is f32"),
    ("value_ops", "an op of an integer format",
     lambda k: vs(k, "vlet", "op_neg").update(
         v={"x": "op", "o": "neg", "args": [vk(1, "s32")], "fmt": "s32"}),
     "an op computes a floating-point format, not s32"),
    ("value_ops", "an unknown op", lambda k: vlet_v(k, "op_add").update(o="exp"),
     "unknown op 'exp'"),
    ("value_ops", "an integer rounding mode", lambda k: vlet_v(k, "op_add").update(rnd="rni"),
     "must be one of ('rn', 'rz', 'rm', 'rp', 'rna')"),
    ("value_ops", "a contractible fma",
     lambda k: (vlet_v(k, "op_fma").pop("rnd"), vlet_v(k, "op_fma").update(contract=True)),
     "only on an add, sub or mul without a rounding modifier"),
    ("value_ops", "a contractible mul with a rounding mode",
     lambda k: vlet_v(k, "op_mul").update(contract=True),
     "only on an add, sub or mul without a rounding modifier"),
    ("value_ops", "an ftz that is no boolean", lambda k: vlet_v(k, "op_add").update(ftz=1),
     ".ftz: expected a boolean"),
    ("value_ops", "an iop of a float format", lambda k: vlet_v(k, "iop_add").update(fmt="f32"),
     "an iop computes an integer format (b, s or u; pred for and, or, xor, not), not f32"),
    ("value_ops", "an add of predicates", lambda k: vlet_v(k, "pred_and").update(o="add"),
     "an iop computes an integer format (b, s or u; pred for and, or, xor, not), not pred"),
    ("value_ops", "a not of two operands",
     lambda k: vlet_v(k, "pred_not")["args"].append(vlet_v(k, "pred_and")["args"][0]),
     "not takes 1 operand(s), got 2"),
    ("value_ops", "an unknown iop", lambda k: vlet_v(k, "iop_add").update(o="rotl"),
     "unknown iop 'rotl'"),
    ("value_ops", "a cmp that is no pred", lambda k: vlet_v(k, "cmp_lt").update(fmt="b1"),
     "a cmp gives a pred, not b1"),
    ("value_ops", "a cmp of integers",
     lambda k: vlet_v(k, "cmp_lt").update(a=vk(1, "s32"), b=vk(2, "s32")),
     "a cmp compares floating-point values, not s32"),
    ("value_ops", "a cmp lt of one operand", lambda k: vlet_v(k, "cmp_lt").pop("b"),
     "a cmp 'lt' has two operands (num and nan alone may test one)"),
    ("value_ops", "a cmp of two formats", lambda k: vlet_v(k, "cmp_eq").update(b=vv("h", "f16")),
     "operand of format f16, the other's is f32"),
    ("value_ops", "an unknown cmp", lambda k: vlet_v(k, "cmp_eq").update(o="ord"),
     "unknown cmp 'ord'"),
    ("value_ops", "a sel on a float", lambda k: vlet_v(k, "pick").update(c=vv("a")),
     "a sel's condition is a pred, not f32"),
    ("value_ops", "a sel arm of another format", lambda k: vlet_v(k, "pick").update(b=vk(0, "f16")),
     "arm of format f16, the sel's is f32"),
    ("value_ops", "bits of another width", lambda k: vlet_v(k, "bp").update(fmt="b8"),
     "bits reads the 1 bits of its operand as b8: the same width"),
    ("value_ops", "a pack wider than its parts", lambda k: vlet_v(k, "pk3").update(fmt="b48"),
     "the parts have 32 bits, the b48 48"),
    ("value_ops", "a pack of no part", lambda k: vlet_v(k, "pk3").update(parts=[]),
     "expected a non-empty list of VExprs"),
    ("value_ops", "an extract past its operand", lambda k: vlet_v(k, "ex").update(lo=29),
     "bits [29, 33) are not inside the 32 bits of its operand"),
    ("value_ops", "an extract at a negative bit", lambda k: vlet_v(k, "ex").update(lo=-1),
     ".lo: must be >= 0"),
    ("value_ops", "a cvt of a pred",
     lambda k: vlet_v(k, "cvt_sat").update(a={"x": "cmp", "o": "num", "a": vv("a"), "fmt": "pred"}),
     "a cvt converts numbers (floats, signed and unsigned integers), not pred"),
    ("value_ops", "a cvt to bits", lambda k: vlet_v(k, "cvt_rn").update(fmt="b16"),
     "a cvt converts numbers (floats, signed and unsigned integers), not b16"),
    ("value_ops", "an unknown saturation", lambda k: vlet_v(k, "cvt_sat").update(sat="clamp"),
     'must be "sat" or "satfinite"'),
    ("value_ops", "a relu that is no boolean", lambda k: vlet_v(k, "cvt_rz").update(relu="yes"),
     ".relu: expected a boolean"),
    ("softmax_row", "an unbound value variable", lambda k: vs(k, "vlet", "y").update(v=vv("q")),
     "unbound value variable 'q'"),
    ("softmax_row", "a read after the loop of a value variable first bound in its body",
     lambda k: vs(k, "vlet", "y").update(v=vv("t")), "unbound value variable 't'"),
    ("value_ops", "a read after the if of a value variable bound in its arms",
     lambda k: after_if(k, {"op": "vlet", "var": "w", "v": vv("z"), "loc": VLOC}),
     "unbound value variable 'z'"),
    ("softmax_row", "a value variable read as another format",
     lambda k: vs(k, "vlet", "y").update(v=vv("e", "bf16")),
     "value variable 'e' has format f32, used as bf16"),
    ("cast_quant", "a value variable assigned another format",
     lambda k: vs(k, "vlet", "xc").update(var="yb"),
     "assignment changes the format of value variable 'yb' from f32 to bf16"),
    ("value_ops", "a vred's old value assigned another format",
     lambda k: vs(k, "vred", "old_u").update(var="old_s"),
     "assignment changes the format of value variable 'old_s' from s32 to u32"),
    ("softmax_row", "a value variable named as an integer one",
     lambda k: vs(k, "vlet", "m").update(var="base"),
     "'base' is an integer variable or param: a value variable needs a name of its own"),
    ("value_ops", "a vshfl into a param", lambda k: vs(k, "vshfl", "t1").update(var="K"),
     "'K' is an integer variable or param: a value variable needs a name of its own"),
    ("softmax_row", "an integer variable named as a value one",
     lambda k: insert_after(k, "vload", "v", {"op": "let", "var": "v", "expr": c(0), "loc": VLOC}),
     "'v' is a value variable: an integer variable needs a name of its own"),
    ("softmax_row", "an Expr that reads a value variable",
     lambda k: insert_after(k, "vload", "v", {"op": "let", "var": "u", "loc": VLOC,
                                               "expr": {"e": "var", "name": "v", "w": 32}}),
     "unbound variable 'v'"),
    ("softmax_row", "a VExpr that reads an integer variable",
     lambda k: vs(k, "vlet", "y").update(v=vv("base")),
     "unbound value variable 'base' (an integer variable: a VExpr reads an integer as `int`)"),
    ("softmax_row", "offsets of fewer lanes than the role's",
     lambda k: vs(k, "vload").update(offsets=lanes(16)),
     "shape [16]: a value statement's TExpr has one value per lane of the role, shape [32]"),
    ("value_ops", "an int of more lanes than the role's", lambda k: vlet_v(k, "lane").update(t=lanes(64)),
     "shape [64]: a value statement's TExpr has one value per lane of the role, shape [32]"),
    ("softmax_row", "offsets of one bit", lambda k: vs(k, "vload").update(offsets=vs(k, "vload")["mask"]),
     ".offsets: must have w=32 or 64"),
    ("softmax_row", "a mask of 32 bits", lambda k: vs(k, "vload").update(mask=lanes(32)),
     ".mask: must have w=1"),
    ("softmax_row", "a shuffle source of 64 bits",
     lambda k: vs(k, "vshfl", "total").update(src={"t": "full", "v": 0, "shape": [32], "w": 64}),
     ".src: must have w=32"),
    ("softmax_row", "a shuffle valid of 32 bits", lambda k: vs(k, "vshfl", "total").update(valid=lanes(32)),
     ".valid: must have w=1"),
    ("softmax_row", "an unknown space", lambda k: vs(k, "vload").update(space="local"),
     "must be one of ('global', 'shared')"),
    ("softmax_row", "a global access naming a sym", lambda k: vs(k, "vload").update(sym="s"),
     "a global access names a tensor, not a sym"),
    ("rmsnorm_row", "a shared access naming a tensor", lambda k: vs(k, "vstore").update(tensor="x"),
     "a shared access names a sym, not a tensor"),
    ("softmax_row", "a global access naming no tensor", lambda k: vs(k, "vload").pop("tensor"),
     "missing field 'tensor' (a global access)"),
    ("softmax_row", "an unknown tensor", lambda k: vs(k, "vload").update(tensor="nope"),
     "'nope' is not a global tensor"),
    ("rmsnorm_row", "an empty shared symbol", lambda k: vs(k, "vstore").update(sym=""),
     ".sym: must not be empty"),
    ("cast_quant", "an atomic on a sync tensor",
     lambda k: next(t for t in k["tensors"] if t["name"] == "cnt").update(sync={"width": 32}),
     "'cnt' is a sync tensor: only sync events access it (change 18)"),
    ("softmax_row", "a vstore to an input (KIR change 6)",
     lambda k: next(t for t in k["tensors"] if t["name"] == "y").update(role="input"),
     "vstore writes 'y', declared role 'input': declare it 'output' or 'workspace' (change 6)"),
    ("value_ops", "a vred to an input", lambda k: next(t for t in k["tensors"] if t["name"] == "gs").update(role="input"),
     "vred writes 'gs', declared role 'input'"),
    ("value_ops", "a vstore to a metadata tensor (KIR change 41)",
     lambda k: next(t for t in k["tensors"] if t["name"] == "gw").update(metadata=True),
     "'gw' is a metadata tensor: a write of it needs metadata_written (change 41)"),
    ("softmax_row", "a load of a 4-bit format", lambda k: vs(k, "vload").update(fmt="e2m1"),
     "format e2m1 (4 bits) is no memory format: a value in memory is whole bytes"),
    ("cast_quant", "a store of a pred",
     lambda k: vs(k, "vstore", n=2).update(v={"x": "cmp", "o": "num", "a": vv("xz"), "fmt": "pred"}),
     "format pred (1 bits) is no memory format"),
    ("softmax_row", "a load of a format the tensor's elements do not have",
     lambda k: vs(k, "vload").update(fmt="f16"),
     "format f16 (16 bits) is not that of the elements of 'x' (elem_bytes 4)"),
    ("cast_quant", "a store of a format the tensor's elements do not have",
     lambda k: vs(k, "vstore").update(v=vv("xz")),
     "format f32 (32 bits) is not that of the elements of 'y' (elem_bytes 2)"),
    ("softmax_row", "a load's other of another format", lambda k: vs(k, "vload").update(other=vk(0, "f16")),
     "has format f16, the load's is f32"),
    ("cast_quant", "an unknown reduction", lambda k: vs(k, "vred").update(o="mul"),
     "must be one of ('add', 'min', 'max')"),
    ("value_ops", "a reduction of bits",
     lambda k: vs(k, "vred", "old_u")["v"].update(fmt="b32"),
     "a reduction's value is a float or a signed or unsigned integer (min and max need its signedness), not b32"),
    ("value_ops", "a cvt rounding mode V KIR does not have", lambda k: vlet_v(k, "cvt_rn").update(rnd="rni"),
     "v.rnd: must be one of ('rn', 'rz', 'rm', 'rp', 'rna')"),
    ("softmax_row", "a load of no value format", lambda k: vs(k, "vload").update(fmt="f8"),
     ".fmt: expected a value format"),
    ("value_ops", "a load of a TMA descriptor", lambda k: (k["tensors"].append(DESC), vs(k, "vload").update(tensor="d")),
     "'d' is not a global tensor"),
] + [
    # PTX's rounding modifiers (kir.md change 52, "Rounding"): cvts
    ("value_ops", "a narrowing cvt without a rounding mode", lambda k: vlet_v(k, "cvt_rn").pop("rnd"),
     "a cvt from f32 to bf16 needs a rounding mode"),
    ("value_ops", "a cvt between f16 and bf16 without a rounding mode", lambda k: vlet_v(k, "cvt_h2b").pop("rnd"),
     "a cvt from f16 to bf16 needs a rounding mode"),
    ("value_ops", "a cvt of a float to an integer without a rounding mode", lambda k: vlet_v(k, "cvt_sat").pop("rnd"),
     "a cvt from f32 to s8 needs a rounding mode"),
    ("value_ops", "a cvt of an integer to a float without a rounding mode", lambda k: vlet_v(k, "cvt_u16").pop("rnd"),
     "a cvt from u16 to f16 needs a rounding mode"),
    ("value_ops", "an exact widening of e4m3 without a rounding mode (PTX requires .rn)",
     lambda k: vlet_v(k, "cvt_f64")["a"].pop("rnd"), "a cvt from e4m3 to f16 needs a rounding mode"),
    ("value_ops", "a rounding mode on an exact widening", lambda k: vlet_v(k, "cvt_f64").update(rnd="rn"),
     "a cvt from f16 to f64 does not round: no rounding mode"),
    ("value_ops", "a rounding mode on a cvt between integers", lambda k: vlet_v(k, "cvt_s2u").update(rnd="rz"),
     "a cvt from s32 to u8 does not round: no rounding mode"),
    ("value_ops", "an integral rounding to an integer of rna", lambda k: vlet_v(k, "cvt_sat").update(rnd="rna"),
     "a cvt from f32 to s8 rounds to an integral value: rn, rz, rm or rp"),
    ("cast_quant", "an integral rounding between equal formats of rna", lambda k: vlet_v(k, "j").update(rnd="rna"),
     "a cvt from f32 to f32 rounds to an integral value: rn, rz, rm or rp"),
    # ops
    ("value_ops", "an op that rounds rna", lambda k: vlet_v(k, "op_add").update(rnd="rna"),
     "an op rounds rn, rz, rm or rp (PTX has .rna on cvt only)"),
] + [
    ("value_ops", f"{o} without a rounding mode", lambda k, o=o: vlet_v(k, f"op_{o}").pop("rnd"),
     f"{o} needs a rounding mode (PTX: no default for {o})")
    for o in PTX_RND_REQUIRED
] + [
    ("value_ops", f"a rounding mode on {o}", lambda k, o=o: vlet_v(k, f"op_{o}").update(rnd="rn"),
     f"{o} takes no rounding mode")
    for o in kir.VOPS if o not in PTX_RND_REQUIRED + PTX_RND_OPTIONAL
] + [
    ("value_ops", f"sat on {o}", lambda k, o=o: vlet_v(k, f"op_{o}").update(sat=True), f"{o} takes no sat")
    for o in kir.VOPS if o not in PTX_SAT
] + [
    ("value_ops", f"a cvt from {fa} to {f} without a rounding mode", cvt_between(fa, f),
     f"a cvt from {fa} to {f} needs a rounding mode")
    for fa, f in CVT_ROUNDS
] + [
    ("value_ops", f"a rounding mode on the cvt from {fa} to {f}", cvt_between(fa, f, rnd="rn"),
     f"a cvt from {fa} to {f} does not round: no rounding mode")
    for fa, f in PTX_CVT_EXACT
]  # fmt: skip
# KIR change 52: every cvt between float formats valid with the rounding PTX gives it
ACCEPTED += [
    ("values/value_ops", f"a cvt from {fa} to {f} without a rounding mode", cvt_between(fa, f))
    for fa, f in PTX_CVT_EXACT
] + [
    ("values/value_ops", f"a cvt from {fa} to {f} with a rounding mode", cvt_between(fa, f, rnd="rz"))
    for fa, f in CVT_ROUNDS
]  # fmt: skip

# The mutation tables, with the directory of their fixtures
TABLES = (
    ("", MUTATIONS),
    # P1 KIR fixtures (tests/lean/p1, references/kir.md change 10)
    ("p1", P1_MUTATIONS),
    # P1-2 KIR fixtures (tests/lean/p1_2, references/kir.md change 15)
    ("p1_2", P1_2_MUTATIONS),
    # P1-3 KIR fixtures (tests/lean/p1_3, references/kir.md change 24)
    ("p1_3", P1_3_MUTATIONS),
    # P0-6 KIR fixtures (tests/lean/nb, references/kir.md change 14)
    ("nb", NB_MUTATIONS),
    # Global-synchronization fixtures (tests/lean/gsync, references/kir.md change 18)
    ("gsync", GSYNC_MUTATIONS),
    # P0-6 witness KIR fixtures (tests/lean/nb, references/kir.md change 23)
    ("nb", WITNESS_MUTATIONS),
    # Counter fixtures (tests/lean/counters, references/kir.md change 35)
    ("counters", COUNTER_MUTATIONS),
    # Lazy-let fixtures (tests/lean/lazy, references/kir.md change 42)
    ("lazy", LAZY_MUTATIONS),
    # V KIR fixtures (tests/lean/values, references/kir.md change 52)
    ("values", VALUE_MUTATIONS),
)


def main():
    failed = 0
    for sub, table in TABLES:
        where = f"{sub}/" if sub else ""
        for name, what, mutate, expect in table:
            k = copy.deepcopy(load(sub, name))
            assert not kir.validate(k), f"{where}{name} must be valid before mutation"
            mutate(k)
            errors = kir.validate(k)
            if not any(expect in e for e in errors):
                failed += 1
                print(
                    f"kir_negative: NOT REJECTED as expected: {where}{name}: {what}: want {expect!r}, got {errors}"
                )
    k = copy.deepcopy(load("", "pipeline_ok"))
    p1_event_in_p0(k)
    if not any("without a top-level 'tmem'" in e for e in kir.validate(k)):
        failed += 1
        print(
            "kir_negative: NOT REJECTED as expected: pipeline_ok: a P1 event in a P0 KIR"
        )
    accepted = [("", *a) for a in ACCEPTED] + [("p1", *a) for a in P1_ACCEPTED]
    for sub, name, what, mutate in accepted:
        gen, _, base = name.rpartition("/")  # a generated fixture: <sub>/<name>
        sub = gen or sub
        k = copy.deepcopy(load(sub, base))
        mutate(k)
        errors = kir.validate(k)
        if errors:
            failed += 1
            print(f"kir_negative: REJECTED but valid: {sub}/{name}: {what}: {errors}")
    nmut = sum(len(table) for _, table in TABLES) + 1
    print(
        f"kir_negative: {nmut + len(accepted) - failed}/{nmut + len(accepted)} as expected"
        f" ({nmut} invalid KIR variants rejected with the expected error, {len(accepted)} valid ones accepted)"
    )
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
