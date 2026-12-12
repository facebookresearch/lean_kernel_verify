# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Writes the lazy-let fixtures of tests/lean/lazy (kir.md change 42): a lazy `let` has no
effect where its variable is never read (a metadata load out of bounds, an `addr` wrap or a
division by zero in its expression is no finding there), and the first read evaluates it with
the values its variables had at the `let`, raising its events and failures there. A memory
access is an event of its own: the out-of-bounds `gload` of a value never read still fails.

    python3 -I tests/lean/lazy/make_fixtures.py OUT_DIR    (writes OUT_DIR/<fixture>.kir.json)

tests/lean/run_all.sh writes them into $LKV_TEST_OUT/gen/lazy and checks them there.
"""

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.dont_write_bytecode = True  # keep the source tree free of __pycache__
sys.path.insert(0, str(HERE.parent))
from kirgen import b, c, cmp, ev, if_, mode_is, role, var, write  # noqa: E402

BIG = 2147483645  # K + BIG wraps i32 for K > 2


def load(i):
    return {"e": "load", "tensor": "meta", "index": [i], "w": 32}


def let(x, e, loc, lazy=False):
    s = {"op": "let", "var": x, "expr": e, "loc": loc}
    if lazy:
        s["lazy"] = True
    return s


def addr(e):
    return {**e, "addr": True}


def sel(cond, x, y):
    return {"e": "select", "c": cond, "a": x, "b": y, "w": 32}


def splat(i):
    return {"t": "splat", "a": i, "shape": [1], "w": 32}


def store(i, loc):
    return ev("gstore", loc, tensor="out", offsets=splat(i), mask=None)


def tensor(name, n, metadata, role_):
    return {"name": name, "kind": "global", "elem_bytes": 4, "shape": [c(n)],
            "strides": [c(1)], "segments": None, "role": role_, "metadata": metadata}  # fmt: skip


K = var("K")
MODES = [
    # 0: v := meta[K], read only where K < 4
    [let("v", load(K), "lz.py:10", True),
     if_(cmp("slt", K, c(4)), [store(var("v"), "lz.py:11")], [store(c(15), "lz.py:12")], "lz.py:11")],
    # 1: w := K + BIG (an address wrap for K > 2), read only where K > 100 (w - w: in bounds)
    [let("w", addr(b("add", K, c(BIG))), "lz.py:20", True),
     store(sel(cmp("sgt", K, c(100)), b("add", b("sub", var("w"), var("w")), c(1)), c(3)), "lz.py:21")],
    # 2: d := 7 / K, read only where K != 0
    [let("d", b("sdiv", c(7), K), "lz.py:30", True),
     store(sel(cmp("ne", K, c(0)), var("d"), c(4)), "lz.py:31")],
    # 3: the access of meta[K] (its gload) happens; its value, read only where K < 0, never is
    [ev("gload", "lz.py:40", tensor="meta", offsets=splat(K), mask=None),
     let("u", load(K), "lz.py:40", True),
     store(sel(cmp("slt", K, c(0)), var("u"), c(5)), "lz.py:41")],
    # 4: the read sees g as it was at the lazy let (K), not the 0 assigned after it
    [let("g", K, "lz.py:50"), let("p", b("add", var("g"), c(1)), "lz.py:51", True),
     let("g", c(0), "lz.py:52"), store(var("p"), "lz.py:53")],
    # 5: q reads a in its evaluation at its let and is never read; a's wrap still happens at the
    # read of a after it
    [let("a", addr(b("add", K, c(BIG))), "lz.py:60", True),
     let("q", b("sub", var("a"), var("a")), "lz.py:61", True),
     store(b("add", b("sub", var("a"), var("a")), c(2)), "lz.py:62")],
    # 6: r is read first by an access no lane runs (its wrap is not recorded there, as inline),
    # then by one that runs: the wrap
    [let("r", addr(b("add", K, c(BIG))), "lz.py:70", True),
     ev("gstore", "lz.py:71", tensor="out", offsets=splat(b("add", b("sub", var("r"), var("r")), c(2))),
        mask={"t": "splat", "a": c(0, 1), "shape": [1], "w": 1}),
     store(b("add", b("sub", var("r"), var("r")), c(3)), "lz.py:72")],
    # 7: s is read only by an access no lane runs: no wrap, as inline
    [let("s", addr(b("add", K, c(BIG))), "lz.py:80", True),
     ev("gstore", "lz.py:81", tensor="out", offsets=splat(b("add", b("sub", var("s"), var("s")), c(2))),
        mask={"t": "splat", "a": c(0, 1), "shape": [1], "w": 1}),
     store(c(4), "lz.py:82")],
]  # fmt: skip
BODY = [if_(mode_is(m), body, [], f"lz.py:{m}") for m, body in enumerate(MODES)]


def inp(name, mode, k, writes):
    return {"name": name, "params": {"MODE": mode, "K": k}, "metadata": {"meta": [5, 2, 6, 3]},
            "intended_writes": {"out": writes}}  # fmt: skip


FIX = {
    "lazy": {
        "kir_version": 1, "kernel": "lazy", "source": "tests/lean/lazy/lazy", "ir": "ptx",
        "grid": [c(1), c(1), c(1)], "params": [{"name": "MODE", "type": "i32"}, {"name": "K", "type": "i32"}],
        "tensors": [tensor("meta", 4, True, "input"), tensor("out", 16, False, "output")],
        "barriers": [], "roles": [role("w", 1, BODY)],
        "case": {"name": "lazy", "inputs": [
            inp("read", 0, 1, [[2, 3]]), inp("unread_oob_load", 0, 5, [[15, 16]]),
            inp("unread_wrap", 1, 5, [[3, 4]]), inp("read_wrap", 1, 200, [[1, 2]]),
            inp("unread_div0", 2, 0, [[4, 5]]), inp("read_div", 2, 2, [[3, 4]]),
            inp("oob_access", 3, 6, [[5, 6]]), inp("let_time", 4, 6, [[7, 8]]),
            inp("nested_unread", 5, 5, [[2, 3]]), inp("quiet_then_read", 6, 5, [[3, 4]]),
            inp("quiet_only", 7, 5, [[4, 5]])]},
    },
}  # fmt: skip


# KIR change 41 meets 42: the elements of a `metadata_written` tensor a lazy let's loads read
# count only where its variable is read (each mode stores out[1] and writes m[0], which the
# load reads, so a read of it stops the input at the KIR change 41 limit), as with the load
# inlined where it is read (the _inline twin): 0, never read; 1, read; 2, read by an access no
# lane runs only (inline, that load is evaluated too); 3, read only in the evaluation of another
# lazy let never read; 4, read through that other lazy let.
def meta_m(i):
    return {"e": "load", "tensor": "m", "index": [i], "w": 32}


def meta_modes(inline: bool) -> list:
    a = meta_m(c(0)) if inline else var("a")
    a1 = b("add", a, c(1))
    off = {"t": "full", "v": 0, "shape": [1], "w": 32}
    write_m = ev("gstore", "lzm.py:9", tensor="m", offsets=off, mask=None)
    lets = [] if inline else [let("a", meta_m(c(0)), "lzm.py:1", True)]
    nested = [] if inline else [let("a1", a1, "lzm.py:2", True)]
    none = {"t": "splat", "a": c(0, 1), "shape": [1], "w": 1}
    return [
        lets + [store(c(1), "lzm.py:3"), write_m],
        lets + [store(a1, "lzm.py:4"), write_m],
        lets + [ev("gstore", "lzm.py:5", tensor="out", offsets=splat(a1), mask=none),
                store(c(1), "lzm.py:6"), write_m],
        lets + nested + [store(c(1), "lzm.py:7"), write_m],
        lets + nested + [store(a1 if inline else var("a1"), "lzm.py:8"), write_m],
    ]  # fmt: skip


def meta_kir(name: str, inline: bool) -> dict:
    body = [
        if_(mode_is(k), m, [], f"lzm.py:{k}") for k, m in enumerate(meta_modes(inline))
    ]
    m = {**tensor("m", 4, True, "workspace"), "metadata_written": True}
    ins = [{"name": n, "params": {"MODE": k, "K": 0}, "metadata": {"m": [0, 0, 0, 0]},
            "intended_writes": {"out": [[1, 2]]}}
           for k, n in enumerate(["unread", "read", "quiet_read", "nested_unread", "nested_read"])]  # fmt: skip
    return {"kir_version": 1, "kernel": name, "source": f"tests/lean/lazy/{name}", "ir": "ptx",
            "grid": [c(1), c(1), c(1)],
            "params": [{"name": "MODE", "type": "i32"}, {"name": "K", "type": "i32"}],
            "tensors": [m, tensor("out", 16, False, "output")], "barriers": [],
            "roles": [role("w", 1, body)], "case": {"name": name, "inputs": ins}}  # fmt: skip


FIX["lazy_meta_written"] = meta_kir("lazy_meta_written", False)
FIX["lazy_meta_written_inline"] = meta_kir("lazy_meta_written_inline", True)


def fixtures() -> dict:
    return FIX


if __name__ == "__main__":
    write(fixtures())
