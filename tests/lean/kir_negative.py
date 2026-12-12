# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Negative controls for frontend/kir.py: every mutation of a valid fixture in MUTATIONS
(and P1_MUTATIONS, P1_2_MUTATIONS, P1_3_MUTATIONS, NB_MUTATIONS) must be rejected with the expected
message; every mutation in ACCEPTED (P1_ACCEPTED) must stay valid.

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
