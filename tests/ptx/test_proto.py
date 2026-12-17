# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Tests of protocol regions (frontend/ptx/proto.py), tagged words and ring remainders under
policy gsync (frontend/ptx/gsev.py):

    python3 -I tests/ptx/test_proto.py      (or the buck target :test_proto)

A team join on a word shared by the 3 CTAs of a triple (lane 0's fetch-add broadcast by
shfl.sync, a poll loop that times out after 4 polls, a CAS that sets the abort bit, two exits)
in two orders of its tests: the count first (the abort bit missed: some CTAs of a triple may
form while another aborts) and the abort bit first (all or none form). The region is found
(one entry, its exits, live-ins), cut out (the rewritten function passes the CFG shape check),
its interleavings explored (the reachable outcome vectors), and refused where it is not one
word's morally strong protocol. The translation reads each CTA's exit from `__proto0` and
issues the word's footprint. Tagged words: a uniform tag spin is one `gwait` tag_eq binding
the value half; a tagged store with a data value half is a store of `tag << 32` with
`data_lo`; an exit condition that reads the value half is refused, and so is a spin that
also bails out to another block (it would leave to an exit selector). A relay ring slot written as
`X - ((X + (X lshr 31)) & -2)` (C's `%` by 2) is keyed by X. A work cursor's fetch-add whose
old value is a work index is a `gclaim` under policy claims "representative", else refused.
A module the caller parsed (TTGIR to_kir parses a PTX once per task) is read by the census,
by every round of the translation (a sync tensor the census missed restarts it) and by the
region's rewrite, never changed: the Facts are those of the text.
"""

import contextlib
import json
import sys
import unittest
from collections.abc import Iterable, Iterator
from pathlib import Path
from types import ModuleType
from unittest import mock

if __package__ in (None, ""):
    sys.dont_write_bytecode = True
    _root = ModuleType("lkv_root")
    _root.__path__ = [str(Path(__file__).resolve().parents[2])]
    sys.modules["lkv_root"] = _root
    __package__ = "lkv_root.tests.ptx"  # noqa: A001

from ...frontend.ptx import cfg as C, gsync, parse, proto, translate as T  # noqa: E402
from .fixtures.kernels import events, kernel, kir_errors, run, statements  # noqa: E402

JOIN = """
    ld.param.u64 %rd1, [k_param_0];
    mov.u64 %rd2, %rd1;
    ld.param.u64 %rd3, [k_param_1];
    mov.u64 %rd4, %rd3;
    mov.u32 %r1, %ctaid.x;
    mul.hi.u32 %r2, %r1, 1431655766;
    mul.wide.u32 %rd5, %r2, 4;
    add.s64 %rd6, %rd2, %rd5;
    mov.b32 %r3, 1;
    // begin inline asm
    {
    .reg .pred p; .reg .b32 l, v;
    mov.u32 l, %laneid;
    setp.eq.u32 p, l, 0;
    mov.b32 v, 0;
    @p atom.relaxed.gpu.global.add.u32 v, [%rd6], %r3;
    shfl.sync.idx.b32 %r4, v, 0, 31, -1;
    }
    // end inline asm
    add.s32 %r5, %r4, 1;
    mov.b32 %r6, 0;
    and.b32 %r12, %r5, 256;
    setp.ne.s32 %p5, %r12, 0;
    @%p5 bra $ABORT;
$POLL:
TESTS
    setp.ge.s32 %p3, %r6, 4;
    @%p3 bra $CAS;
    // begin inline asm
    {
    nanosleep.u32 64;
    ld.relaxed.gpu.global.b32 %r5, [%rd6];
    }
    // end inline asm
    add.s32 %r6, %r6, 1;
    bra.uni $POLL;
$CAS:
    or.b32 %r9, %r5, 256;
    // begin inline asm
    {
    .reg .pred p; .reg .b32 l, v;
    mov.u32 l, %laneid;
    setp.eq.u32 p, l, 0;
    mov.b32 v, 0;
    @p atom.relaxed.gpu.global.cas.b32 v, [%rd6], %r5, %r9;
    shfl.sync.idx.b32 %r10, v, 0, 31, -1;
    }
    // end inline asm
    setp.eq.s32 %p4, %r10, %r5;
    mov.b32 %r5, %r10;
    @%p4 bra $ABORT;
    bra.uni $POLL;
$FORMED:
    mul.wide.u32 %rd7, %r1, 4;
    add.s64 %rd8, %rd4, %rd7;
    st.global.u32 [%rd8], %r3;
$ABORT:
    ret;
"""

COUNT = """    and.b32 %r7, %r5, 255;
    setp.eq.s32 %p1, %r7, 3;
    @%p1 bra $FORMED;
    and.b32 %r8, %r5, 256;
    setp.ne.s32 %p2, %r8, 0;
    @%p2 bra $ABORT;"""
ABORT_FIRST = """    and.b32 %r8, %r5, 256;
    setp.ne.s32 %p2, %r8, 0;
    @%p2 bra $ABORT;
    and.b32 %r7, %r5, 255;
    setp.eq.s32 %p1, %r7, 3;
    @%p1 bra $FORMED;"""

PTRS = ("team", "out")
PARAMS = [{"ptx": f"k_param_{i}", "kind": "ptr", "name": p, "size": 8, "fields": {}}
          for i, p in enumerate(PTRS)]  # fmt: skip


def region(
    tests: str = COUNT, body: str = JOIN
) -> "tuple[parse.Function, proto.Region]":
    fn = parse.parse(kernel(body.replace("TESTS", tests), PTRS, (), 32)).function("k")
    cfg = C.build(fn, check_exits=False)
    roles, _ = C.roles(cfg, "ttgir")
    (r,) = proto.find(fn, cfg, roles, ["team"], PARAMS)
    return fn, r


def outcomes(r: "proto.Region", n: int = 3) -> "tuple[set[str], proto.Exploration]":
    group = [proto.Agent(c, (c, 0, 0), {r.addr[0]: proto.Ptr("team", 0), "%r3": 1}, ("team", 0))
             for c in range(n)]  # fmt: skip
    ex = proto.explore(r, group, 0, {"grid": (n, 1, 1), "block": (32, 1, 1), "warp": 0})
    return {"".join(str(e) for e, _ in v) for v in ex.outcomes}, ex


class Region(unittest.TestCase):
    def test_find(self) -> None:
        fn, r = region()
        self.assertEqual(r.tensor, "team")
        self.assertEqual(r.addr, ("%rd6", 0))
        self.assertEqual(r.width, 32)
        self.assertEqual(r.live_in, ["%r3", "%rd6"])
        self.assertEqual(r.live_out, [])
        self.assertEqual(r.exits, ["$ABORT", "$FORMED"])
        # the region starts at the inline asm block of the first access
        self.assertEqual(r.blocks[r.entry][0].opcode, "mov.u32")

    def test_rewrite_passes_the_shape_check(self) -> None:
        fn, r = region()
        cfg = C.build(fn, check_exits=False)
        exits = sorted(len(C._exit_blocks(cfg, body)) for body in cfg.loops.values())
        self.assertGreater(exits[-1], 1)  # the poll loop leaves to several blocks
        fn2 = proto.rewrite(fn, [r])
        self.assertEqual(C.lower_loop_exits(fn2), 0)  # the rewrite leaves one exit
        C.build(fn2)
        ops = [i.opcode for i in fn2.instructions()]
        self.assertIn("lkv.outcome.u32", ops)
        self.assertNotIn("atom.relaxed.gpu.global.cas.b32", ops)


class Explore(unittest.TestCase):
    def test_count_first_lets_one_cta_form_alone(self) -> None:
        _fn, r = region(COUNT)
        got, ex = outcomes(r)
        # exit 0 aborted, 1 formed: none, all, and one CTA alone (it saw the third
        # registration after the aborter set the abort bit)
        self.assertEqual(got, {"000", "111", "100", "010", "001"})
        self.assertTrue(ex.symmetric)
        self.assertEqual(ex.stuck, [])

    def test_abort_first_agrees(self) -> None:
        _fn, r = region(ABORT_FIRST)
        got, _ex = outcomes(r)
        # all or none
        self.assertEqual(r.exits, ["$ABORT", "$FORMED"])
        self.assertEqual(got, {"000", "111"})

    def test_a_lone_cta_never_forms(self) -> None:
        _fn, r = region(COUNT)
        got, _ex = outcomes(r, 1)
        self.assertEqual(got, {"0"})

    def test_state_budget(self):
        _fn, r = region(COUNT)
        old = proto.MAX_STATES
        proto.MAX_STATES = 10
        try:
            with self.assertRaises(proto.ProtocolError):
                outcomes(r)
        finally:
            proto.MAX_STATES = old


class Refusals(unittest.TestCase):
    def check(self, body: str, why: str, tests: str = COUNT) -> None:
        with self.assertRaises(proto.ProtocolError) as cm:
            region(tests, body)
        self.assertIn(why, str(cm.exception))

    def test_weak_load_of_the_word(self) -> None:
        self.check(JOIN.replace("ld.relaxed.gpu.global.b32 %r5", "ld.global.b32 %r5"),
                   "not an atomic or a strong")  # fmt: skip

    def test_access_outside_the_region(self) -> None:
        body = JOIN.replace(
            "    ret;\n", "    ld.relaxed.gpu.global.b32 %r12, [%rd2];\n    ret;\n"
        )
        self.check(body, "protocol region")

    def test_other_memory_in_the_region(self) -> None:
        body = JOIN.replace("    add.s32 %r6, %r6, 1;\n",
                            "    add.s32 %r6, %r6, 1;\n    st.global.u32 [%rd4], %r6;\n")  # fmt: skip
        self.check(body, "in a protocol region")

    def test_access_through_a_loaded_pointer(self) -> None:
        # a pointer read from memory may point at the word: an access outside the region
        body = JOIN.replace("    ret;\n", "    ld.global.u64 %rd9, [%rd4];\n"
                            "    ld.relaxed.gpu.global.b32 %r13, [%rd9];\n    ret;\n")  # fmt: skip
        self.check(body, "protocol region")

    def test_predicate_live_out(self) -> None:
        body = JOIN.replace(
            "    st.global.u32 [%rd8], %r3;\n", "    @%p1 st.global.u32 [%rd8], %r3;\n"
        )
        self.check(body, "live-out register %p1 is .pred, not a 32-bit integer")

    def test_provenance_of_loop_carried_registers(self) -> None:
        # a least fixpoint: the order the registers are asked in does not matter
        body = """
    ld.param.u64 %rd20, [k_param_0];
    mov.u32 %r1, 0;
$L:
    ld.global.b32 %r2, [%rd20];
    add.s64 %rd21, %rd20, 4;
    mov.u64 %rd20, %rd21;
    add.s32 %r1, %r1, 1;
    setp.lt.s32 %p1, %r1, 4;
    @%p1 bra $L;
    ret;
"""
        fn = parse.parse(kernel(body, PTRS, (), 32)).function("k")
        for order in (("%rd20", "%rd21"), ("%rd21", "%rd20")):
            prov = proto._Provenance(fn)
            self.assertEqual([prov.params(r) for r in order], [{"k_param_0"}] * 2)

    def test_divergent_branch(self) -> None:
        body = JOIN.replace("    setp.ge.s32 %p3, %r6, 4;",
                            "    mov.u32 %r12, %laneid;\n    setp.ge.s32 %p3, %r12, 4;")  # fmt: skip
        _fn, r = region(COUNT, body)
        with self.assertRaises(proto.ProtocolError) as cm:
            outcomes(r)
        self.assertIn("lanes take differently", str(cm.exception))


class Translation(unittest.TestCase):
    def facts(self, tests: str = COUNT) -> "T.Facts":
        return run(JOIN.replace("TESTS", tests), family="ttgir", ptrs=PTRS, scalars=(), threads=32,
                   gsync=True, protocols=[{"tensor": "team"}])  # fmt: skip

    def test_outcome_and_footprint(self) -> None:
        f = self.facts()
        self.assertEqual(f.refusals, [])
        ((r, rec),) = f.protocols
        self.assertEqual(sorted(rec.live_in), ["%r3", "%rd6"])
        self.assertEqual(rec.conds, [[]])
        self.assertEqual(
            len([e for e in events(f, "gatomic") if e["tensor"] == "team"]), 1
        )
        loads = [
            s
            for role in f.roles
            for s in _lets(role["body"])
            if "__proto0" in str(s["expr"])
        ]
        self.assertEqual(len(loads), 1)
        self.assertNotIn("team", f.sync)

    def test_without_the_policy_the_loop_shape_refuses(self) -> None:
        f = run(JOIN.replace("TESTS", COUNT), family="ttgir", ptrs=PTRS, scalars=(), threads=32,
                gsync=True)  # fmt: skip
        self.assertTrue(f.refusals)

    def test_scenario_inputs(self) -> None:
        # the TTGIR assembly's inputs: one per product of the groups' reachable outcome vectors
        from ...frontend.ttgir import to_kir

        base = {
            "name": "in",
            "grid": [6, 1, 1],
            "params": {},
            "metadata": {},
            "shapes": {},
        }
        for tests, n, vec in ((COUNT, 25, "100-111"), (ABORT_FIRST, 4, "000-111")):
            f = self.facts(tests)
            got = to_kir._with_protocols(
                base, f.protocols, {"protocols": [{"tensor": "team"}]}, (32, 1, 1)
            )
            self.assertEqual(len(got), n)
            one = next(x for x in got if x["name"] == f"in@proto:team:{vec}")
            self.assertEqual(
                one["metadata"]["__proto0"], [int(c) for c in vec.replace("-", "")]
            )
            self.assertEqual(one["params"]["__proto0.shape.0"], 6)
            self.assertEqual(one["sync_groups"], [[0, 1, 2], [3, 4, 5]])
        with mock.patch.object(to_kir, "MAX_PROTOCOL_INPUTS", 10):
            with self.assertRaisesRegex(
                to_kir.KirError, "25 outcome vectors .* more than 10"
            ):
                to_kir._with_protocols(base, self.facts().protocols,
                                       {"protocols": [{"tensor": "team"}]}, (32, 1, 1))  # fmt: skip

    def test_agents_from_the_record(self) -> None:
        f = self.facts()
        ((r, rec),) = f.protocols
        groups = proto.agents(rec, (6, 1, 1), {}, {})
        self.assertEqual([[a.cta for a in g] for g in groups], [[0, 1, 2], [3, 4, 5]])
        self.assertEqual([g[0].word for g in groups], [("team", 0), ("team", 1)])
        self.assertEqual(groups[1][0].regs["%rd6"], proto.Ptr("team", 4))


def _lets(stmts: Iterable[dict]) -> Iterator[dict]:
    for s in stmts:
        if s.get("op") == "let":
            yield s
        for k in ("then", "else", "body"):
            yield from _lets(s.get(k, []))


TAKE = """
    ld.param.u64 %rd1, [k_param_0];
    mov.u64 %rd2, %rd1;
    ld.param.u64 %rd3, [k_param_1];
    mov.u64 %rd4, %rd3;
    mov.u32 %r1, %ctaid.x;
    setp.ne.s32 %p1, %r1, 0;
    @%p1 bra $TAKE;
    mov.b32 %r2, 7;
    mov.b32 %r3, 1;
    // begin inline asm
    {
    .reg .b64 d;
    mov.b64 d, {%r2, %r3};
    st.relaxed.gpu.global.b64 [%rd2], d;
    }
    // end inline asm
    bra.uni $END;
$TAKE:
    mov.b32 %r4, 1;
    // begin inline asm
    {
    .reg .pred p; .reg .b64 d; .reg .b32 t;
    XW1:
    ld.relaxed.gpu.global.b64 d, [%rd2];
    mov.b64 {%r5, t}, d;
    setp.ne.s32 p, t, %r4;
    @p bra XW1;
    }
    // end inline asm
    mul.wide.u32 %rd5, %r5, 4;
    add.s64 %rd6, %rd4, %rd5;
    st.global.u32 [%rd6], %r1;
$END:
    ret;
"""


def take(body: str = TAKE) -> "T.Facts":
    return run(body, family="ttgir", ptrs=("mail", "out"), scalars=(), threads=32,
               elem={"mail": 8}, gsync=True)  # fmt: skip


class Tagged(unittest.TestCase):
    def test_uniform_take_binds_the_value(self) -> None:
        f = take()
        self.assertEqual(f.refusals, [])
        self.assertEqual(f.sync, {"mail": 64})
        (w,) = events(f, "gwait")
        self.assertEqual((w["w"], w["target"]["w"]), (32, 32))
        (st,) = [e for e in events(f, "gstore") if e["tensor"] == "out"]
        self.assertIn(w["var"], str(st["offsets"]))
        (s,) = events(f, "gsig")
        self.assertEqual(s["value"]["v"], (1 << 32) | 7)
        self.assertEqual(kir_errors(f), [])

    def test_a_spin_leaving_to_two_blocks_is_refused(self) -> None:
        # a bail-out of the spin: the loop leaves to two blocks (cfg.lower_loop_exits gives
        # it an exit selector, whose index a gwait would not set)
        body = TAKE.replace(
            "    mov.b64 {%r5, t}, d;\n    setp.ne.s32 p, t, %r4;\n",
            "    mov.b64 {%r5, t}, d;\n    setp.eq.s32 p, %r5, 99;\n    @p bra $BAIL;\n"
            "    setp.ne.s32 p, t, %r4;\n",
        ).replace(
            "$END:\n",
            "    bra.uni $END;\n$BAIL:\n    st.global.u32 [%rd4], %r1;\n$END:\n",
        )
        f = take(body)
        self.assertEqual(len(f.refusals), 1)
        self.assertIn("spin wait at XW1", f.refusals[0]["msg"])
        self.assertIn("leaves to several blocks; not modeled", f.refusals[0]["msg"])

    def test_data_value_half(self) -> None:
        body = TAKE.replace(
            "    mov.b32 %r2, 7;\n",
            "    mov.b32 %f1, 0f3F800000;\n    mov.b32 %r2, %f1;\n",
        )
        body = body.replace(
            "    mul.wide.u32 %rd5, %r5, 4;\n", "    mul.wide.u32 %rd5, %r1, 4;\n"
        )
        f = take(body)
        self.assertEqual(f.refusals, [])
        (s,) = events(f, "gsig")
        self.assertTrue(s.get("data_lo"))
        self.assertEqual(s["value"]["v"], 1 << 32)

    def test_exit_condition_on_the_value_half(self) -> None:
        f = take(TAKE.replace("setp.ne.s32 p, t, %r4;", "setp.ne.s32 p, %r5, %r4;"))
        self.assertTrue(f.refusals)


CLAIM = """
    ld.param.u64 %rd1, [k_param_0];
    ld.param.u64 %rd3, [k_param_1];
    mov.u32 %r1, %tid.x;
    setp.eq.s32 %p1, %r1, 0;
$LOOP:
    mov.u32 %r2, 0;
    @%p1 atom.global.add.u32 %r2, [%rd1], 1;
    shfl.sync.idx.b32 %r3, %r2, 0, 31, -1;
    setp.ge.u32 %p2, %r3, 4;
    @%p2 bra $END;
    mul.wide.u32 %rd5, %r3, 4;
    add.s64 %rd6, %rd3, %rd5;
    @%p1 st.global.u32 [%rd6], %r3;
    bra.uni $LOOP;
$END:
    ret;
"""


class Claims(unittest.TestCase):
    def claim(self, **pol: object) -> "T.Facts":
        return run(CLAIM, family="ttgir", ptrs=("ctr", "out"), scalars=(), threads=32,
                   gsync=True, **pol)  # fmt: skip

    def test_representative_claim(self) -> None:
        f = self.claim(claims="representative")
        self.assertEqual(f.refusals, [])
        self.assertEqual((f.sync, f.representative), ({"ctr": 32}, ["claims"]))
        (c,) = events(f, "gclaim")
        self.assertEqual((c["tensor"], c["value"]["v"], c["w"]), ("ctr", 1, 32))
        (st,) = [e for e in events(f, "gstore") if e["tensor"] == "out"]
        self.assertIn(c["var"], str(st["offsets"]))
        self.assertEqual(kir_errors(f), [])

    def test_claim_under_a_cta_uniform_condition(self) -> None:
        # thread 0 of the CTAs with an even program id claims (`@p atom` with p their
        # conjunction: its CTA-uniform part a KIR `if` around the gclaim, its value a
        # variable bound before it, 0 where the CTA does not claim)
        body = CLAIM.replace(
            "    setp.eq.s32 %p1, %r1, 0;\n",
            "    mov.u32 %r8, %ctaid.x;\n    and.b32 %r9, %r8, 1;\n"
            "    setp.eq.s32 %p7, %r9, 0;\n    setp.eq.s32 %p8, %r1, 0;\n"
            "    and.pred %p1, %p7, %p8;\n",
        )
        f = run(body, family="ttgir", ptrs=("ctr", "out"), scalars=(), threads=32,
                gsync=True, claims="representative")  # fmt: skip
        self.assertEqual(f.refusals, [])
        (c,) = events(f, "gclaim")
        (gate,) = [s for r in f.roles for s in statements(r["body"]) if s["op"] == "if"
                   and c in s["then"]]  # fmt: skip
        self.assertNotIn("%lane", json.dumps(gate["cond"]))
        bind = gate["then"][1]
        self.assertEqual((bind["op"], bind["expr"]["name"]), ("let", c["var"]))
        self.assertEqual(kir_errors(f), [])
        # a claim under a condition on the elected lane stays refused
        elect = CLAIM.replace("    setp.eq.s32 %p1, %r1, 0;\n",
                              "    elect.sync %r9|%p1, -1;\n")  # fmt: skip
        f = run(elect, family="ttgir", ptrs=("ctr", "out"), scalars=(), threads=32,
                gsync=True, claims="representative")  # fmt: skip
        self.assertTrue(f.refusals)

    def test_store_of_part_of_a_sync_word_is_refused(self) -> None:
        # a byte store into the claim cursor's word (KIR change 48's part stores are for
        # data tensors only: a sync access is one whole word)
        body = CLAIM.replace(
            "    bra.uni $LOOP;\n",
            "    mov.u16 %rs1, 1;\n    @%p1 st.global.u8 [%rd1+1], %rs1;\n    bra.uni $LOOP;\n",
        )
        f = run(body, family="ttgir", ptrs=("ctr", "out"), scalars=(), threads=32,
                gsync=True, claims="representative")  # fmt: skip
        self.assertIn("a store of 1 byte(s) of a word of the sync tensor ctr",
                      f.refusals[0]["msg"] if f.refusals else "")  # fmt: skip

    def test_claim_without_the_policy_is_refused(self) -> None:
        self.assertTrue(self.claim().refusals)


# CLAIM with its loop bounded by word 1 of the claim counter, read plainly beside the claims
# on word 0 (FlashAttention's mSchedCounter: [cursor, number of valid items]).
CLAIM_BOUND = CLAIM.replace(
    "$LOOP:\n",
    "    ld.global.u32 %r10, [%rd1+4];\n$LOOP:\n",
).replace("setp.ge.u32 %p2, %r3, 4;", "setp.ge.u32 %p2, %r3, %r10;")


class SyncWordReads(unittest.TestCase):
    """A plain read of a sync word outside a spin wait (mem.py _sync_read): a metadata load
    of the word's launch-time contents, the tensor metadata and (in the KIR) metadata_written
    (KIR change 41)."""

    def run_bound(self, body: str = CLAIM_BOUND) -> "T.Facts":
        return run(body, family="ttgir", ptrs=("ctr", "out"), scalars=(), threads=32,
                   gsync=True, claims="representative")  # fmt: skip

    def test_a_word_no_claim_names(self) -> None:
        f = self.run_bound()
        self.assertEqual(f.refusals, [])
        self.assertEqual(f.sync, {"ctr": 32})
        self.assertTrue(f.tensors["ctr"]["metadata"])
        (c,) = events(f, "gclaim")
        self.assertEqual(c["index"]["v"], 0)
        (g,) = [e for e in events(f, "gload") if e["tensor"] == "ctr"]
        self.assertEqual(json.dumps(g["offsets"]).count('"v": 1'), 1)
        loads = [n for r in f.roles for st in statements(r["body"]) for n in _loads(st)]
        self.assertIn(("ctr", 1), loads)
        self.assertEqual(kir_errors(f), [])

    def test_a_word_a_claim_names(self) -> None:
        # the plain read of the cursor itself: refused (Lean would leave every input undecided)
        f = self.run_bound(CLAIM_BOUND.replace("[%rd1+4];", "[%rd1];"))
        self.assertIn(
            "a read of the sync tensor ctr outside a spin wait",
            " ".join(r["msg"] for r in f.refusals),
        )

    def test_a_claim_at_a_word_that_varies(self) -> None:
        # claims of a word that varies between the CTAs (its index no constant): it may be the
        # word read, so the read is refused
        body = CLAIM_BOUND.replace(
            "    @%p1 atom.global.add.u32 %r2, [%rd1], 1;",
            "    mov.u32 %r11, %ctaid.x;\n    and.b32 %r12, %r11, 1;\n"
            "    mul.wide.u32 %rd10, %r12, 8;\n    add.s64 %rd11, %rd1, %rd10;\n"
            "    @%p1 atom.global.add.u32 %r2, [%rd11], 1;",
        )
        self.assertNotEqual(body, CLAIM_BOUND)
        f = self.run_bound(body)
        self.assertIn("a read of the sync tensor ctr outside a spin wait",
                      " ".join(r["msg"] for r in f.refusals))  # fmt: skip

    def test_reads_that_stay_refused(self) -> None:
        # a part of a word, two words, a word at an offset that varies
        f = self.run_bound(CLAIM_BOUND.replace("ld.global.u32 %r10, [%rd1+4];",
                                               "ld.global.u16 %r10, [%rd1+4];"))  # fmt: skip
        self.assertTrue(f.refusals)
        f = self.run_bound(CLAIM_BOUND.replace("ld.global.u32 %r10, [%rd1+4];",
                                               "ld.global.v2.u32 {%r10, %r13}, [%rd1+4];"))  # fmt: skip
        self.assertIn("a read of the sync tensor ctr outside a spin wait",
                      " ".join(r["msg"] for r in f.refusals))  # fmt: skip
        f = self.run_bound(CLAIM_BOUND.replace(
            "    ld.global.u32 %r10, [%rd1+4];",
            "    mul.wide.u32 %rd8, %r1, 4;\n    add.s64 %rd9, %rd1, %rd8;\n"
            "    ld.global.u32 %r10, [%rd9+4];"))  # fmt: skip
        self.assertIn(
            "a read of the sync tensor ctr outside a spin wait",
            " ".join(r["msg"] for r in f.refusals),
        )


def _loads(stmt: dict) -> list:
    """(tensor, constant index) of the `load` Exprs in a statement's own fields."""
    out = []

    def walk(x: object) -> None:
        if isinstance(x, dict):
            if x.get("e") == "load":
                idx = x["index"][0] if x.get("index") else {}
                out.append((x["tensor"], idx.get("v")))
            for k, v in x.items():
                if k not in ("then", "else", "body"):
                    walk(v)
        elif isinstance(x, list):
            for v in x:
                walk(v)

    walk(stmt)
    return out


# A last-arriver ticket (Triton's `if tl.atomic_add(cnt, 1) == tl.num_programs(0) - 1:`):
# thread 0 takes a ticket, the CTA whose ticket is the last one stores out[0].
TICKET = """
    ld.param.u64 %rd1, [k_param_0];
    ld.param.u64 %rd3, [k_param_1];
    mov.u32 %r1, %tid.x;
    mov.u32 %r6, %nctaid.x;
    setp.eq.s32 %p1, %r1, 0;
    mov.u32 %r2, 0;
    @%p1 atom.global.gpu.acq_rel.add.u32 %r2, [%rd1], 1;
    add.s32 %r7, %r6, -1;
    LAST
    and.pred %p3, %p1, %p2;
    @!%p3 bra $END;
    mov.u32 %r3, 5;
    st.global.u32 [%rd3], %r3;
    RESET
$END:
    ret;
"""
LAST_ARRIVER = "setp.eq.s32 %p2, %r2, %r7;"
# the old value only stored to shared memory (Triton's broadcast of a scalar atomic's result)
RELAY = "@%p1 st.shared.b32 [smem], %r2;\n    setp.eq.s32 %p2, %r7, %r7;"
LAST_MOD = "and.b32 %r8, %r2, 7;\n    setp.eq.s32 %p2, %r8, 7;"


class Tickets(unittest.TestCase):
    """Last-arriver tickets are claims (gsev.CLAIM_IDIOMS); a TLX/Triton variant refused at a
    data root that has one is translated again with them (translate.translate)."""

    def ticket(
        self, last: str = LAST_ARRIVER, reset: str = "", **pol: object
    ) -> "T.Facts":
        body = TICKET.replace("LAST", last).replace("RESET", reset)
        return run(
            body, family="ttgir", ptrs=("cnt", "out"), scalars=(), threads=32, **pol
        )

    def claimed(self, f: "T.Facts") -> None:
        self.assertEqual(f.refusals, [])
        self.assertEqual((f.sync, f.representative), ({"cnt": 32}, ["claims"]))
        (c,) = events(f, "gclaim")
        self.assertEqual((c["tensor"], c["value"]["v"]), ("cnt", 1))
        (st,) = [e for e in events(f, "gstore") if e["tensor"] == "out"]
        self.assertIn(c["var"], str(st["mask"]))
        self.assertEqual(kir_errors(f), [])

    def test_tickets_are_claims(self) -> None:
        for last in (LAST_ARRIVER, LAST_MOD):
            with self.subTest(last=last):
                self.claimed(self.ticket(last, gsync=True, claims="representative"))
                self.assertIn(
                    "only claims", self.ticket(last, gsync=True).refusals[0]["msg"]
                )
        f = self.ticket(RELAY, gsync=True, claims="representative")
        self.assertEqual((f.refusals, f.representative), ([], ["claims"]))
        self.assertEqual(len(events(f, "gclaim")), 1)
        self.assertIn("only claims", self.ticket(RELAY, gsync=True).refusals[0]["msg"])

    def test_metadata_the_kernel_writes(self) -> None:
        # a tensor read as metadata (out[1] decides a branch) and written (out[0]) stays a
        # metadata tensor, not a sync tensor (whose read would be refused outside a spin
        # wait): its KIR marks it metadata_written (KIR change 41), and Lean leaves an input
        # undecided where a write meets a loaded element
        meta = ("ld.global.u32 %r10, [%rd3+4];\n    setp.eq.s32 %p5, %r10, 0;\n"
                "    @%p5 bra $END;\n    ")  # fmt: skip
        f = self.ticket(meta + LAST_ARRIVER, gsync=True, claims="representative")
        self.assertEqual((f.refusals, f.sync), ([], {"cnt": 32}))
        self.assertTrue(f.tensors["out"]["metadata"])
        self.assertIn("out", f.written)
        self.assertEqual(kir_errors(f), [])

    def test_reset_by_exchange_is_a_store(self) -> None:
        # the last arriver leaves the word at 0 for the next launch (tl.atomic_xchg): a gsig of
        # 0 after the claim; its old value is Data (a use of it is refused)
        reset = "@%p3 atom.global.gpu.relaxed.exch.b32 %r9, [%rd1], 0;"
        f = self.ticket(reset=reset)
        self.claimed(f)
        (s,) = events(f, "gsig")
        self.assertEqual((s["tensor"], s["value"]["v"]), ("cnt", 0))
        used = (
            reset
            + "\n    setp.eq.s32 %p4, %r9, 0;\n    @%p4 st.global.u32 [%rd3+4], %r3;"
        )
        msg = self.ticket(reset=used).refusals[0]["msg"]
        self.assertRegex(
            msg,
            r"claims under the representative schedule: st\.global\.u32 .*predicate",
        )

    def test_refused_at_a_data_root_translated_again_with_claims(self) -> None:
        self.claimed(self.ticket())
        self.claimed(self.ticket(LAST_MOD))
        # a CuTe variant too (its assembly takes the sync tensors and `representative`:
        # tests/ptx/test_integration.py CuteProbe.test_claims)
        body = TICKET.replace("LAST", LAST_ARRIVER).replace("RESET", "")
        f = run(body, family="cute", ptrs=("cnt", "out"), scalars=(), threads=32)
        self.assertEqual(
            (f.refusals, f.sync, f.representative), ([], {"cnt": 32}, ["claims"])
        )
        (c,) = events(f, "gclaim")
        self.assertEqual((c["tensor"], c["value"]["v"]), ("cnt", 1))
        self.assertEqual(kir_errors(f), [])
        # opted out of gsync: no retry
        (r,) = self.ticket(gsync=False).refusals
        self.assertIn("(slice soundness)", r["msg"])
        self.assertNotIn("translated again", r["msg"])
        # a data root with no claim in the kernel: no retry
        body = TICKET.replace("LAST", LAST_ARRIVER).replace(
            "@%p1 atom.global.gpu.acq_rel.add.u32 %r2, [%rd1], 1;",
            "@%p1 ld.global.relaxed.gpu.u32 %r2, [%rd1];",
        )
        f = run(body, family="ttgir", ptrs=("cnt", "out"), scalars=(), threads=32)
        self.assertNotIn("translated again", f.refusals[0]["msg"])


class ParsedOnce(unittest.TestCase):
    """translate.translate of a module the caller parsed under policy gsync: no parse of
    the text, the module as parsed afterwards, and the Facts of the text, twice."""

    def rounds(
        self, body: str, ptrs: tuple[str, ...], census: bool = True, **pol: object
    ) -> int:
        """The rounds of one translation of the module (1: the census missed nothing)."""
        kw = dict(family="ttgir", ptrs=ptrs, scalars=(), threads=32, gsync=True, **pol)
        module = parse.parse(kernel(body, ptrs, (), 32))
        fn = module.function("k")
        parsed = (list(fn.body), dict(fn.regs))
        translate, translate_round, modules = T.translate, T._translate, []

        def of_module(text: str, entry: str, records: list, policy: dict) -> "T.Facts":
            return translate(text, entry, records, policy, module)

        def counted(*args: object) -> None:
            modules.append(args[-1])
            return translate_round(*args)

        # without the census (it only saves restarts) the first round's gsev.Restart finds
        # the sync tensors and the translation runs again
        missed = mock.patch.object(gsync, "function_census", side_effect=RuntimeError)
        with missed if not census else contextlib.nullcontext():
            want = run(body, **kw)
            for _ in range(2):
                with (
                    mock.patch.object(T, "translate", of_module),
                    mock.patch.object(T, "_translate", counted),
                    mock.patch.object(parse, "parse", side_effect=AssertionError),
                ):
                    got = run(body, **kw)
                self.assertEqual((list(fn.body), dict(fn.regs)), parsed)
                self.assertEqual((got.roles, got.sync, got.representative, got.refusals),
                                 (want.roles, want.sync, want.representative, []))  # fmt: skip
                self.assertEqual([r.k for r, _ in got.protocols],
                                 [r.k for r, _ in want.protocols])  # fmt: skip
        self.assertTrue(all(m is module for m in modules))
        return len(modules) // 2

    def test_rounds_of_a_missed_sync_tensor(self) -> None:
        self.assertEqual(
            self.rounds(TAKE, ("mail", "out"), census=False, elem={"mail": 8}), 2
        )
        self.assertEqual(self.rounds(CLAIM, ("ctr", "out"), census=False,
                                     claims="representative"), 2)  # fmt: skip

    def test_census_and_protocol_region(self) -> None:
        self.assertEqual(self.rounds(TAKE, ("mail", "out"), elem={"mail": 8}), 1)
        self.assertEqual(self.rounds(JOIN.replace("TESTS", COUNT), PTRS,
                                     protocols=[{"tensor": "team"}]), 1)  # fmt: skip


# A 3-slot relay ring at smem+64: thread 0 puts i into slot i % 3 for i in [1, n) (LLVM's
# signed remainder by a magic multiply), then -1 into slot i % 3 of the counter after the loop
# (skipped where n <= 1: the counter there merges its entry and the loop's exit value)
RING3 = """
    mov.u32 %r1, %tid.x;
    mov.u32 %r10, smem;
    setp.eq.s32 %p0, %r1, 0;
    ld.param.u32 %r30, [k_param_0];
    mov.u32 %r40, 1;
    setp.ge.s32 %p6, %r40, %r30;
    @%p6 bra $AFTER;
$LOOP:
    mul.hi.s32 %r41, %r40, 1431655766;
    shr.u32 %r42, %r41, 31;
    add.s32 %r43, %r41, %r42;
    mul.lo.s32 %r44, %r43, 3;
    sub.s32 %r45, %r40, %r44;
    shl.b32 %r46, %r45, 2;
    add.s32 %r47, %r10, %r46;
    @%p0 st.shared.b32 [%r47+64], %r40;
    add.s32 %r40, %r40, 1;
    setp.lt.s32 %p5, %r40, %r30;
    @%p5 bra $LOOP;
$AFTER:
    mul.hi.s32 %r51, %r40, 1431655766;
    shr.u32 %r52, %r51, 31;
    add.s32 %r53, %r51, %r52;
    mul.lo.s32 %r54, %r53, 3;
    sub.s32 %r55, %r40, %r54;
    shl.b32 %r56, %r55, 2;
    add.s32 %r57, %r10, %r56;
    @%p0 st.shared.b32 [%r57+64], -1;
    ret;
"""


class RelayRing(unittest.TestCase):
    def test_slots_by_a_remainder_of_three_are_keyed_by_the_counter(self) -> None:
        # the puts in the loop are keyed by the loop's counter, the one after it by the
        # counter's value there, under the assumption that it is not negative (its
        # bounds there are unknown): one slot per lap, no two puts of one key
        f = run(RING3, ptrs=(), scalars=("n",), threads=32, gsync=True,
                relay_channels=[{"symbol": "smem", "start": 64, "slots": 3, "stride": 4,
                                 "name": "ring"}])  # fmt: skip
        self.assertEqual(f.refusals, [])
        loop_put, last_put = events(f, "rput")
        self.assertEqual(
            loop_put["ord"], loop_put["value"]
        )  # the counter i, put as its value
        (assume,) = [
            s for r in f.roles for s in statements(r["body"]) if s["op"] == "assume"
        ]
        self.assertEqual(
            assume["msg"], "relay channel ring: the slot counter is not negative"
        )
        self.assertEqual(
            last_put["ord"]["e"], "var"
        )  # the counter there, which the assume bounds
        self.assertEqual(assume["cond"]["a"], last_put["ord"])
        self.assertEqual(kir_errors(f), [])


class RingRemainder(unittest.TestCase):
    def test_signed_remainder_slot_is_keyed_by_the_counter(self) -> None:
        from ...frontend.ptx import expr as E, gsev

        X = E.var("c", 32)
        r = E.bin("sub", X, E.bin("and", E.bin("add", X, E.bin("lshr", X, E.const(31, 32))),
                                  E.const(-2, 32)))  # fmt: skip
        terms = [
            (1, E.bin("shl", r, E.const(3, 32))),
            (-1, E.bin("shl", r, E.const(2, 32))),
        ]
        self.assertIs(gsev._ring_rem_terms(terms, 2, 4), X)
        self.assertIsNone(gsev._ring_rem_terms(terms, 2, 8))
        self.assertIsNone(gsev._ring_rem_terms(terms[:1], 2, 4))

    def test_remainder_by_three_is_keyed_by_the_counter(self) -> None:
        # C's `i % 3` as LLVM writes it: q = mul.hi.s32(i, 0x55555556) + (q >>u 31), then
        # i - 3 q, the slot 4 (i - 3 q) of a 3-slot ring of 4-byte slots
        from ...frontend.ptx import expr as E, gsev

        X = E.var("c", 32)
        h = E.trunc(E.bin("lshr", E.bin("mul", E.ext(X, 64, True), E.const(1431655766, 64)),
                          E.const(32, 64)), 32)  # fmt: skip
        q = E.bin("add", h, E.bin("lshr", h, E.const(31, 32)))
        terms = [(1, E.bin("shl", E.bin("sub", X, E.bin("mul", q, E.const(3, 32))),
                           E.const(2, 32)))]  # fmt: skip
        self.assertEqual(
            gsev._ring_rem_magic(terms, 3, 4, lambda e: (0, 1000)), (X, True)
        )
        # a counter whose bounds do not show it is not negative (srem's remainder is then
        # negative too): keyed by X under an assumption the caller makes, X >= 0
        self.assertEqual(
            gsev._ring_rem_magic(terms, 3, 4, lambda e: (-5, 1000)), (X, False)
        )
        self.assertEqual(gsev._ring_rem_magic(terms, 3, 4, lambda e: None), (X, False))
        # another divisor or another slot size: not a slot of the ring
        self.assertIsNone(gsev._ring_rem_magic(terms, 5, 4, lambda e: (0, 1000)))
        self.assertIsNone(gsev._ring_rem_magic(terms, 3, 8, lambda e: (0, 1000)))
        # a multiplier that is no division by 3: its remainder leaves [0, 3)
        bad = [(1, E.bin("shl", E.bin("sub", X, E.bin("mul", E.bin("add", E.trunc(E.bin(
            "lshr", E.bin("mul", E.ext(X, 64, True), E.const(1431655700, 64)), E.const(32, 64)), 32),
            E.bin("lshr", h, E.const(31, 32))), E.const(3, 32))), E.const(2, 32)))]  # fmt: skip
        self.assertIsNone(gsev._ring_rem_magic(bad, 3, 4, lambda e: (0, 1 << 30)))
        # the unsigned division (mul.hi.u32, then shr): any counter
        hu = E.bin("lshr", E.trunc(E.bin("lshr", E.bin("mul", E.ext(X, 64, False),
                                                       E.const(2863311531, 64)),
                                         E.const(32, 64)), 32), E.const(1, 32))  # fmt: skip
        tu = [
            (
                1,
                E.bin(
                    "shl",
                    E.bin("sub", X, E.bin("mul", hu, E.const(3, 32))),
                    E.const(2, 32),
                ),
            )
        ]
        self.assertEqual(gsev._ring_rem_magic(tu, 3, 4, lambda e: None), (X, True))


if __name__ == "__main__":
    unittest.main()
