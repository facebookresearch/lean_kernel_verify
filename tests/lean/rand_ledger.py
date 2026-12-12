# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Randomized barrier-ledger test: random cluster kernels of landings, arrivals and waits,
each checked with the self-checks on (frontend/emit_lean.py --with-selfcheck), so that every
cluster's barrier ledger is compared with the one the reference helpers give (the plain
per-landing scans and the per-wait fixpoints of lean/KV/SelfCheck.lean 4.). The verdicts are
not fixed here: the reference ledger is the oracle, so a fast path of the ledger that differs
from it on some program fails this test without an expected-verdict table to keep.

    python3 -I tests/lean/rand_ledger.py OUT_DIR [SEEDS]

SEEDS is a count (the seeds 1..n, the default is 12) or a comma-separated list of seeds and
`lo-hi` ranges; LKV_RAND_SEEDS sets it too (tests/lean/run_all.sh passes neither, so the
suite runs the same programs every time).

Each seed builds one kernel of a 2-CTA cluster: in CTA 0 a lander role whose TMA loads land
on one mbarrier (runs of equal landings, some predicated), arriver roles, and waiter roles
whose waits on it release the peer CTA through a second mbarrier; in CTA 1 a role whose
`complete_tx` landings on the first mbarrier (runs again, in loops that the release may cut)
make the cluster-scale cases: the cuts of a wait's return fall inside runs of landings, and
the waits a landing must be counted for are those the ledger's lander scan skips.
"""

import os
import random
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.dont_write_bytecode = True  # keep the source tree free of __pycache__
sys.path.insert(0, str(HERE))
from kirgen import arrive, b, c, cmp, ev, for_, if_, inp, role, var, wait  # noqa: E402

ROOT = HERE.parent.parent
LOC = "rand_ledger.py"


def mine(cta, body):
    """`body` in the CTAs of rank `cta` of their cluster."""
    return if_(
        cmp("eq", b("urem", {"e": "pid", "axis": 0, "w": 32}, c(2)), c(cta)),
        body,
        [],
        f"{LOC}:1",
    )


def loads(rng, bar, idx, nbytes, n, expect):
    """`n` TMA loads landing `nbytes` bytes each on `bar[idx]`, with an expect_tx of `expect`
    bytes and an arrive before them (a run of equal landings; the bytes the expectation asks
    for beyond `n * nbytes` are the peer CTA's landings)."""
    out = [
        ev("expect_tx", f"{LOC}:2", bar=bar, idx=c(idx), bytes=c(expect)),
        arrive(bar, f"{LOC}:2"),
    ]
    for _ in range(n):
        out.append(
            ev("tma_load", f"{LOC}:3", desc="t", coords=[c(0)], bar=bar, idx=c(idx))
        )
    if rng.random() < 0.5:
        out.append(arrive(bar, f"{LOC}:4"))
    return out


def peer_run(rng, bar, nbytes, n, idx):
    """A loop of `n` landings of `nbytes` bytes on the first CTA's `bar[idx]`, from the peer
    CTA (`complete_tx`, `cta` 0): a run of `n` equal landings in a row. `idx` may alternate
    with the loop variable, and the loop may land in only part of its trips."""
    j = var("j")
    where = b("urem", j, c(2)) if idx == "alt" else c(idx)
    land = ev("complete_tx", f"{LOC}:5", bar=bar, idx=where, bytes=c(nbytes), cta=c(0))
    body = (
        [land]
        if rng.random() < 0.6
        else [if_(cmp("ult", j, c(max(1, n // 2))), [land], [], f"{LOC}:6")]
    )
    return for_("j", c(0), c(n), body, f"{LOC}:7")


def starved_kernel(rng, seed, nbytes):
    """The starved shape: the peer CTA alone lands on the slot, in two runs with its wait for
    the release between them, and the waiting role expects bytes of both runs; its own role
    is the only one arriving on the slot, so its expectation is what a phase needs. The bytes
    of the second run are behind the waiter's own return, so the waits the ledger must find
    short are short only under their own cuts, not under the cuts of a round that still holds
    the whole trace."""
    n1, n2 = rng.choice([1, 2, 3, 4]), rng.choice([1, 2, 3, 4])
    land = ev("complete_tx", f"{LOC}:5", bar="x", idx=c(0), bytes=c(nbytes), cta=c(0))
    peer = [
        for_("j", c(0), c(n1), [land], f"{LOC}:7"),
        wait("rel", c(0), f"{LOC}:12"),
        for_("j", c(0), c(n2), [land], f"{LOC}:7"),
    ]
    expecter = []
    for _k in range(rng.choice([1, 2])):
        # the share of the peer's bytes this phase asks for beyond the first run
        share = rng.choice([0, n2, (n1 + n2) // 2]) * nbytes
        expecter += [
            ev(
                "expect_tx", f"{LOC}:2", bar="x", idx=c(0), bytes=c(n1 * nbytes + share)
            ),
            arrive("x", f"{LOC}:2"),
        ]
    waiter = []
    for k in range(rng.choice([1, 2])):
        waiter.append(wait("x", c(k % 2), f"{LOC}:10"))
        rel = arrive("rel", f"{LOC}:11")
        rel["cta"] = c(1)
        waiter.append(rel)
    roles = [
        role("b", 1, [mine(0, expecter)]),
        role("w", 1, [mine(0, waiter)]),
        role("p", 1, [mine(1, peer)]),
    ]
    return roles, 1, 1


def mixed_kernel(rng, seed, nbytes, count, num):
    """The mixed shape: a lander role of the first CTA whose TMA loads land on the slot, roles
    arriving on it in loops, waiters releasing the peer CTA, and the peer's landings in runs
    (`peer_run`), some of them behind its wait for that release."""
    peer, peer_bytes = [], 0
    for k in range(rng.choice([1, 1, 2])):
        n = rng.choice([2, 3, 4, 6])
        peer.append(peer_run(rng, "x", nbytes, n, rng.choice([0, "alt"][:num])))
        peer_bytes += n * nbytes
        if k == 0 and rng.random() < 0.7:
            peer.append(wait("rel", c(0), f"{LOC}:12"))
    roles = []
    lander = []
    for _ in range(rng.choice([1, 2, 3])):
        n = rng.choice([1, 2, 3, 4])
        share = rng.randrange(0, peer_bytes // nbytes + 1) * nbytes
        lander += loads(rng, "x", rng.randrange(num), nbytes, n, n * nbytes + share)
    if rng.random() < 0.5:
        lander.append(
            for_(
                "j",
                c(0),
                c(rng.choice([2, 3, 5])),
                [arrive("x", f"{LOC}:8")],
                f"{LOC}:8",
            )
        )
    roles.append(role("b", 1, [mine(0, lander)]))
    for name in ("a", "c")[: rng.choice([1, 2])]:
        body = [
            for_(
                "j",
                c(0),
                c(rng.choice([2, 3, 4, 6])),
                [arrive("x", f"{LOC}:9")],
                f"{LOC}:9",
            )
        ]
        roles.append(role(name, rng.choice([1, 2]), [mine(0, body)]))
    for name in ("w", "z")[: rng.choice([1, 2])]:
        body = []
        for k in range(rng.choice([1, 2, 3])):
            body.append(wait("x", c(k % 2), f"{LOC}:10"))
            rel = arrive("rel", f"{LOC}:11")
            rel["cta"] = c(1)
            body.append(rel)
        roles.append(role(name, 1, [mine(0, body)]))
    roles.append(role("p", 1, [mine(1, peer)]))
    if rng.random() < 0.4:
        roles.append(
            role("q", 1, [mine(1, [peer_run(rng, "x", nbytes, rng.choice([2, 4]), 0)])])
        )
    return roles, count, num


def kernel(rng, seed):
    """One random kernel: the starved shape or the mixed one (see the module docstring)."""
    nbytes = rng.choice([16, 32, 64])
    if rng.random() < 0.5:
        roles, count, num = starved_kernel(rng, seed, nbytes)
    else:
        roles, count, num = mixed_kernel(
            rng, seed, nbytes, rng.choice([2, 3, 4]), rng.choice([1, 2])
        )
    name = f"rand{seed}"
    return {
        "kir_version": 1,
        "kernel": name,
        "source": f"tests/lean/rand_ledger.py seed {seed}",
        "ir": "ptx",
        "grid": [c(2), c(1), c(1)],
        "cluster": [2, 1, 1],
        "params": [],
        "tensors": [
            {
                "name": "t",
                "kind": "desc",
                "elem_bytes": 1,
                "shape": [c(1024)],
                "strides": [c(1)],
                "segments": None,
                "role": "input",
                "metadata": False,
                "box": [nbytes],
            }
        ],
        "barriers": [
            {"name": "x", "count": c(count), "num": c(num)},
            {"name": "rel", "count": c(1), "num": c(1)},
        ],
        "roles": roles,
        "case": {"name": name, "inputs": [inp("r")]},
    }


def seeds_of(text):
    out = []
    if text.isdigit():
        return list(range(1, int(text) + 1))
    for part in text.split(","):
        if "-" in part:
            lo, hi = part.split("-")
            out += list(range(int(lo), int(hi) + 1))
        else:
            out.append(int(part))
    return out


def check(out_dir, seed):
    """Writes the kernel of `seed`, checks it with the self-checks on, and returns its
    clusters compared with the reference ledger, or an error."""
    import json

    k = kernel(random.Random(seed), seed)
    kir = out_dir / f"rand{seed}.kir.json"
    kir.write_text(json.dumps(k, indent=1) + "\n")
    lean = out_dir / f"rand{seed}.lean"
    emit = subprocess.run(
        [
            sys.executable,
            "-I",
            str(ROOT / "frontend/emit_lean.py"),
            str(kir),
            "--with-selfcheck",
            "-o",
            str(lean),
        ],
        capture_output=True,
        text=True,
    )
    if emit.returncode != 0:
        return (
            0,
            f"seed {seed}: emit_lean.py failed: {emit.stderr.strip().splitlines()[-1:]}",
        )
    run = subprocess.run(
        [str(ROOT / "scripts/run_lean_check.sh"), str(lean)],
        capture_output=True,
        text=True,
    )
    text = run.stdout + run.stderr
    (out_dir / f"rand{seed}.out").write_text(text)
    want = lean.read_text().count("#eval KV.SelfCheck.run")
    ok = [x for x in text.splitlines() if x.startswith("SELFCHECK ") and " OK" in x]
    diffs = [
        x for x in text.splitlines() if x.startswith("SELFCHECK ") and " DIFF" in x
    ]
    if run.returncode != 0 or ": error" in text:
        return (
            0,
            f"seed {seed}: lean exit {run.returncode} or errors (output in {out_dir}/rand{seed}.out)",
        )
    if diffs or len(ok) != want:
        return (
            0,
            f"seed {seed}: {len(ok)} of {want} self-checks OK (output in {out_dir}/rand{seed}.out): {diffs[:1]}",
        )
    n = 0
    for line in ok:
        if "same barrier ledgers as the reference helpers in " in line:
            n += int(
                line.split("same barrier ledgers as the reference helpers in ")[
                    1
                ].split()[0]
            )
        elif "(evaluation error: " not in line:
            return (
                0,
                f"seed {seed}: the barrier ledgers were not compared (output in {out_dir}/rand{seed}.out)",
            )
    return n, None


def main():
    if not 2 <= len(sys.argv) <= 3:
        sys.exit(f"usage: python3 -I {sys.argv[0]} OUT_DIR [SEEDS]")
    out_dir = Path(sys.argv[1])
    out_dir.mkdir(parents=True, exist_ok=True)
    text = sys.argv[2] if len(sys.argv) == 3 else os.environ.get("LKV_RAND_SEEDS", "12")
    seeds = seeds_of(text)
    total, bad = 0, []
    for seed in seeds:
        n, err = check(out_dir, seed)
        total += n
        if err:
            bad.append(err)
    for err in bad:
        print(f"rand_ledger: FAIL: {err}")
    if bad:
        sys.exit(f"rand_ledger: {len(bad)} of {len(seeds)} random kernels failed")
    print(
        f"rand_ledger: OK: {len(seeds)} random cluster kernels, the barrier ledgers of {total} "
        "clusters as the reference helpers'"
    )


if __name__ == "__main__":
    main()
