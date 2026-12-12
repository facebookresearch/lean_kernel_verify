# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""KIR data files (run by run_all.sh): for every fixture KIR given, the kernel and inputs
decoded from its data files (frontend/emit_data.py, lean/KV/Load.lean: `lkv_kernel%`,
`lkv_input%`) equal those Lean elaborates from its Lean terms (emit_lean.py --text), compared by
their `repr`; every key of the fixture that the Lean terms read, the data files read too (a KIR
field the data format would drop: `left_out`); and data the decoder must reject (truncated, a
forward or out-of-range reference, an unknown tag, trailing data, a string past the end,
invalid UTF-8) is rejected. One Lean file for all of them.

    python3 -I tests/lean/load_roundtrip.py OUT_DIR KIR_OR_DIR...

Exit status 0 iff every fixture's data files read its keys and decode to its elaborated values
and every bad datum fails to decode (`ROUNDTRIP <name> OK` per fixture, `REJECT <case> OK` per
bad datum).
"""

import json
import subprocess
import sys
from pathlib import Path

sys.dont_write_bytecode = True
S = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(S / "frontend"))
import emit_lean  # noqa: E402
import kir  # noqa: E402


class Tracked(dict):
    """A JSON object of a KIR that records the keys a writer reads (`track`)."""

    def __init__(self, d, kind):
        super().__init__(d)
        self.kind = kind
        self.read = set()

    def __getitem__(self, key):
        self.read.add(key)
        return super().__getitem__(key)

    def get(self, key, default=None):
        self.read.add(key)
        return super().get(key, default)

    def __contains__(self, key):
        self.read.add(key)  # a writer that probes a key depends on it being carried
        return super().__contains__(key)

    def items(self):
        self.read.update(dict.keys(self))
        return super().items()

    def values(self):
        self.read.update(dict.keys(self))
        return super().values()

    def __iter__(self):
        self.read.update(dict.keys(self))
        return super().__iter__()


def track(x, kind="kernel"):
    """`x` with every JSON object a `Tracked`, named by its `ev` (an event or statement), its `e`
    (an expression) or else its path."""
    if isinstance(x, dict):
        name = f"{x['ev']}" if "ev" in x else f"expr {x['e']}" if "e" in x else kind
        return Tracked({k: track(v, f"{kind}.{k}") for k, v in x.items()}, name)
    if isinstance(x, list):
        return [track(v, f"{kind}[]") for v in x]
    return x


def missing(a, b):
    """(object, key) of each key an object of the tracked JSON `a` had read and the same object
    of its copy `b` had not (not the keys inside its value)."""
    if isinstance(a, Tracked):
        gone = (a.read - b.read) & set(dict.keys(a))
        out = {(a.kind, k) for k in gone}
        for k in set(dict.keys(a)) - gone:
            out |= missing(dict.__getitem__(a, k), dict.__getitem__(b, k))
        return out
    if isinstance(a, list):
        return set().union(*(missing(x, y) for x, y in zip(a, b)))
    return set()


def left_out(k):
    """(object, key) of every key of KIR `k` that its Lean terms read (emit_lean.py's
    `text_defs`) and its data files do not (emit_data.py): a field the data format drops."""
    text, data = track(k), track(k)
    emit_lean.text_defs(text)
    emit_lean.data_files("left_out", data)
    return sorted(missing(text, data))


def check_tracking():
    """`missing` finds a key one copy read and the other did not, inside an event, and a key
    one copy only probed with `in` (as the writers probe `"p1" in k`)."""
    a, b = (
        track({"x": 1, "y": {"ev": "wait", "z": 2}}),
        track({"x": 1, "y": {"ev": "wait", "z": 2}}),
    )
    read = [a["x"], a["y"]["z"], b["x"], b["y"]]  # the reads `track` records
    assert read[:3] == [1, 2, 1]
    c, d = track({"p1": {}, "q": 1}), track({"p1": {}, "q": 1})
    probed = ["p1" in c, c["q"], d["q"]]
    assert probed == [True, 1, 1]
    return missing(a, b) == {("wait", "z")} and missing(c, d) == {("kernel", "p1")}


def fixtures(args):
    for a in args:
        p = Path(a)
        yield from sorted(p.glob("*.kir.json")) if p.is_dir() else [p]


def lean_str(s):
    return emit_lean.lstr(s)


def bad_data(good):
    """(name, text) of data the decoder must reject, made from a valid kernel data file."""
    lines = good.split("\n")
    nstr = int(lines[1])
    tables = 2 + nstr  # the line of the Expr table's count
    out = [
        ("truncated", good[: len(good) * 2 // 3]),
        ("trailing", good + " 7\n"),
        ("kind", good.replace("LKVD1 K", "LKVD1 I", 1)),
        ("string_past_end", "LKVD1 K\n1\n99:x\n"),
        ("utf8", "LKVD1 I\n1\n1:\u00e9\n"),  # a string's byte count splits a character
    ]
    # an Expr node naming itself (a forward reference), and an unknown Expr tag
    n_expr = int(lines[tables])
    if n_expr:
        first = tables + 1
        out.append(
            ("forward", "\n".join(lines[:first] + ["6 0 0 0 32"] + lines[first + 1 :]))
        )
        out.append(("tag", "\n".join(lines[:first] + ["42 0 32"] + lines[first + 1 :])))
        out.append(
            ("range", "\n".join(lines[:first] + [f"1 {nstr} 32"] + lines[first + 1 :]))
        )
    return out


def main():
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    lean = ["import KV", "", "set_option maxHeartbeats 0", ""]
    names = []
    good = None
    if not check_tracking():
        print("load_roundtrip: the key tracking misses a key read by one copy only")
        return 1
    dropped = []
    for i, f in enumerate(fixtures(sys.argv[2:])):
        k = json.loads(f.read_text())
        if kir.validate(k):
            print(f"load_roundtrip: {f}: invalid KIR")
            return 1
        dropped += [f"{f}: {obj}.{key}" for obj, key in left_out(k)]
        stem = f"rt{i}"
        files = emit_lean.data_files(stem, k)
        for name, text in files.items():
            (out / name).write_text(text, encoding="utf-8")
        good = good or files[f"{stem}.kernel.lkvd"]
        inputs = emit_lean.input_names(k)
        lean += [f"namespace T{i}", *emit_lean.text_defs(k), f"end T{i}", f"namespace D{i}",
                 f'def kernel : KV.Kernel := lkv_kernel% "{stem}.kernel.lkvd"']  # fmt: skip
        lean += [
            f'def {n} : KV.Input := lkv_input% "{stem}.input{j}.lkvd"'
            for j, n in enumerate(inputs)
        ]
        same = " && ".join(
            [f"reprStr T{i}.kernel == reprStr D{i}.kernel"]
            + [f"reprStr T{i}.{n} == reprStr D{i}.{n}" for n in inputs]
        )
        name = f.parent.name + "/" + f.name.removesuffix(".kir.json")
        lean += [f"end D{i}", f'#eval IO.println (if {same} then "ROUNDTRIP {name} OK" else "ROUNDTRIP {name} DIFF")', ""]  # fmt: skip
        names.append(name)
    if dropped:
        print(f"load_roundtrip: {len(dropped)} KIR key(s) the Lean terms read are not in the data "
              "files (frontend/emit_data.py, lean/KV/Load.lean):")  # fmt: skip
        for line in dropped[:40]:
            print("    " + line)
        return 1
    cases = bad_data(good)
    for case, text in cases:
        decoder = "KV.Load.inputE" if case == "utf8" else "KV.Load.kernelE"
        lean.append(
            f'#eval IO.println (match {decoder} {lean_str(text)} with | .ok _ => "REJECT {case} DIFF: decoded" '
            f'| .error e => "REJECT {case} OK: " ++ e)'
        )
    (out / "load_roundtrip.lean").write_text("\n".join(lean) + "\n", encoding="utf-8")
    r = subprocess.run([S / "scripts/run_lean_check.sh", out / "load_roundtrip.lean"],
                       capture_output=True, text=True)  # fmt: skip
    text = r.stdout + r.stderr
    (out / "load_roundtrip.out").write_text(text)
    ok = sum(f"ROUNDTRIP {n} OK" in text for n in names)
    rejected_ok = sum(f"REJECT {c} OK" in text for c, _ in cases)
    if r.returncode != 0 or ok != len(names) or rejected_ok != len(cases):
        print(f"load_roundtrip: {ok} of {len(names)} fixtures decode to their elaborated values, "
              f"{rejected_ok} of {len(cases)} bad data rejected (output in "
              f"{out / 'load_roundtrip.out'})")  # fmt: skip
        for line in text.splitlines():
            if "DIFF" in line or "error" in line:
                print("    " + line[:300])
        return 1
    print(
        f"load_roundtrip: OK: {ok} fixtures read every key the Lean terms read and decode to their "
        f"elaborated values, {rejected_ok} bad data rejected"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
