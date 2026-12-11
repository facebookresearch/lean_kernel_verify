# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""KIR data files (run by run_all.sh): for every fixture KIR given, the kernel and inputs
decoded from its data files (frontend/emit_data.py, lean/KV/Load.lean: `lkv_kernel%`,
`lkv_input%`) equal those Lean elaborates from its Lean terms (emit_lean.py --text), compared by
their `repr`; and data the decoder must reject (truncated, a forward or out-of-range reference,
an unknown tag, trailing data, a string past the end, invalid UTF-8) is rejected. One Lean file
for all of them.

    python3 -I tests/lean/load_roundtrip.py OUT_DIR KIR_OR_DIR...

Exit status 0 iff every fixture decodes to its elaborated values and every bad datum fails to
decode (`ROUNDTRIP <name> OK` per fixture, `REJECT <case> OK` per bad datum).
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
    for i, f in enumerate(fixtures(sys.argv[2:])):
        k = json.loads(f.read_text())
        if kir.validate(k):
            print(f"load_roundtrip: {f}: invalid KIR")
            return 1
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
        f"load_roundtrip: OK: {ok} fixtures decode to their elaborated values, {rejected_ok} bad data rejected"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
