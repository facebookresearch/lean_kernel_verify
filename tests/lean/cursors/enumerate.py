# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Compares the cursor certificate's enumeration (lean/KV/Cursors.lean, `KV.Cursors.dump`: the
pin maps of its complete runs) with a brute force over every order of the fetch-adds, for small
fixtures of make_fixtures.py: the same set of complete claim assignments, each once (a missing
order, a duplicate or an order no execution has fails), and as many node evaluations as the
distinct pin maps of their prefixes (no node evaluated twice or left out); and a complete run
evaluated again with a pin no claim reads is caught (`KV.Cursors.extraPin`); and no role that
claimed counts as exact (`KV.Cursors.exactClaimers`: its accesses depend on its claims' values).

    python3 -I tests/lean/cursors/enumerate.py    (run by tests/lean/run_all.sh)

A model gives each claiming role (CTA linear index, role index) a program: from the (word, value)
pairs of its claims so far, the word of its next claim, or None when it claims no more. The brute
force runs every interleaving: at each step any role with a next claim takes its word's next
position. Words are (tensor index, element) as Lean's `Word`.
"""

import re
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
S = HERE.parents[2]
sys.dont_write_bytecode = True  # keep the source tree free of __pycache__
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(S / "frontend"))
import emit_lean  # noqa: E402
import make_fixtures  # noqa: E402


def cursor_program(word, n):
    """Claims `word` until a claim reads a value of at least n (the first claim always)."""

    def nxt(hist):
        return word if not hist or hist[-1][1] < n else None

    return nxt


def fixed_program(words):
    """Claims `words` in order, whatever they read."""

    def nxt(hist):
        return words[len(hist)] if len(hist) < len(words) else None

    return nxt


CTR = (0, 0)
# (fixture, input index) -> {(cta, role): program}
MODELS = {
    ("cursor", 0): {(0, 0): cursor_program(CTR, 3), (1, 0): cursor_program(CTR, 3)},
    ("cursor3", 0): {(c, 0): cursor_program(CTR, 2) for c in range(3)},
    ("counts", 0): {(0, 0): cursor_program(CTR, 1), (1, 0): cursor_program(CTR, 1)},
    # words: tensors w (0), w2 (1): CTA 1 claims w2 then w, CTA 0 claims w
    ("words", 0): {
        (1, 0): fixed_program([(1, 0), (0, 0)]),
        (0, 0): fixed_program([(0, 0)]),
    },
    # relay: rank 0 of each cluster of 2 (CTAs 0 and 2), its scheduler role 0
    ("relay", 0): {(0, 0): cursor_program(CTR, 2), (2, 0): cursor_program(CTR, 2)},
}


def key(hist):
    """The canonical text of the pins of claim histories (`KV.Cursors.key`)."""
    pins = []
    for (cta, role), h in hist.items():
        seen = {}
        for w, v in h:
            k = seen.get(w, 0)
            seen[w] = k + 1
            pins.append(f"{w[0]}.{w[1]}:{cta}.{role}.{k}={v}")
    return " ".join(sorted(pins))


def brute(model):
    """The canonical pin maps (`KV.Cursors.key`) of every complete order, as a set, the number of
    interleavings, and the number of distinct pin maps of their prefixes (the nodes the
    certificate evaluates)."""
    out = set()
    nodes = set()
    count = 0

    def rec(hist, nextpos):
        nonlocal count
        nodes.add(key(hist))
        pending = [
            (cr, w) for cr, prog in model.items() if (w := prog(hist[cr])) is not None
        ]
        if not pending:
            count += 1
            out.add(key(hist))
            return
        for cr, w in pending:
            p = nextpos.get(w, 0)
            hist[cr].append((w, p))
            nextpos[w] = p + 1
            rec(hist, nextpos)
            nextpos[w] = p
            hist[cr].pop()

    rec({cr: [] for cr in model}, {})
    return out, count, len(nodes)


def lean_runs(k, inputs):
    """The `CURSOR_RUN`, `CURSOR_NODES` and `CURSOR_EXTRA_PIN` lines of `KV.Cursors.dump` and
    `KV.Cursors.extraPin` per input index."""
    names = emit_lean.input_names(k)
    text = emit_lean.emit(k, "enumerate.py")
    end = f"end KIR.«{emit_lean.ident(k['kernel'])}»"
    evals = "\n".join(
        f"#eval IO.println (KV.Cursors.dump kernel {names[i]})\n"
        f"#eval IO.println (KV.Cursors.extraPin kernel {names[i]})\n"
        f"#eval IO.println (KV.Cursors.exactClaimers kernel {names[i]})"
        for i in inputs
    )
    text = text.replace(end, evals + "\n\n" + end)
    with tempfile.TemporaryDirectory() as d:
        lean = Path(d) / f"{k['kernel']}.lean"
        lean.write_text(text)
        r = subprocess.run([str(S / "scripts/run_lean_check.sh"), str(lean)],
                           capture_output=True, text=True)  # fmt: skip
    out = {}
    for line in (r.stdout + r.stderr).splitlines():
        parts = line.split(" ", 2)
        if len(parts) == 3 and parts[0] in (
            "CURSOR_RUN",
            "CURSOR_NODES",
            "CURSOR_ERROR",
            "CURSOR_EXTRA_PIN",
            "CURSOR_EXACT",
        ):
            i = [k["case"]["inputs"][j]["name"] for j in inputs].index(parts[1])
            out.setdefault(inputs[i], []).append((parts[0], parts[2]))
    return out, r.returncode


def main():
    fixtures = make_fixtures.fixtures()
    failed = 0
    by_fixture = {}
    for (fx, i), model in MODELS.items():
        by_fixture.setdefault(fx, []).append((i, model))
    for fx, items in sorted(by_fixture.items()):
        got, status = lean_runs(fixtures[fx], [i for i, _ in items])
        if status != 0:
            print(f"enumerate: {fx}: lean exited with status {status}")
            failed += 1
        for i, model in items:
            want, interleavings, nodes = brute(model)
            lines = got.get(i, [])
            runs = [x for kind, x in lines if kind == "CURSOR_RUN"]
            evals = [x for kind, x in lines if kind == "CURSOR_NODES"]
            extra = [x for kind, x in lines if kind == "CURSOR_EXTRA_PIN"]
            if [x for kind, x in lines if kind == "CURSOR_EXACT"] != ["0"]:
                print(f"enumerate: {fx} input {i}: a role that claimed counts as exact")
                failed += 1
            m = (
                re.fullmatch(r"(\d+) pins, (\d+) claims read them", extra[0])
                if extra
                else None
            )
            if not m or int(m[1]) != int(m[2]) + 1:
                print(
                    f"enumerate: {fx} input {i}: a run with a pin no claim reads passes ({extra})"
                )
                failed += 1
            errs = [x for kind, x in lines if kind == "CURSOR_ERROR"]
            name = f"{fx} input {i}"
            if errs:
                print(f"enumerate: {name}: {errs[0]}")
                failed += 1
                continue
            if len(runs) != len(set(runs)):
                print(f"enumerate: {name}: the enumeration lists a claim order twice")
                failed += 1
            if set(runs) != want:
                print(f"enumerate: {name}: {len(set(runs))} orders, the brute force {len(want)} "
                      f"(missing {sorted(want - set(runs))[:2]}, extra {sorted(set(runs) - want)[:2]})")  # fmt: skip
                failed += 1
            elif evals != [str(nodes)]:
                print(
                    f"enumerate: {name}: {evals} node evaluations, the brute force's prefixes {nodes}"
                )
                failed += 1
            else:
                print(f"enumerate: {name}: {len(want)} complete orders and {nodes} node evaluations "
                      f"as the brute force ({interleavings} interleavings)")  # fmt: skip
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
