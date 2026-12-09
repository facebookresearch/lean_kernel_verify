# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""The P1 specs of the P1 pass and how report.json gives its results: translate.py's
translate_p1 and both frontends' to_kir (frontend/ttgir/to_kir.py, frontend/cute/to_kir.py),
their legacy translations too, which is why this module imports nothing of the core.

    SPECS                       the P1 specs, in label order (frontend/kir.py P1_LABELS)
    NONE                        {spec: why it has nothing to check in a kernel}
    STATUS                      {result kind: report.json status} (a P0-6 result's too)
    entries(checked, others)    report.json's "p1" entries of a variant
"""

SPECS = ("P1-1", "P1-2", "P1-3")
NONE = {
    "P1-1": "the kernel allocates and accesses no tensor memory",
    "P1-2": "the kernel has no bulk async store",
    "P1-3": "the kernel has no async-proxy access of shared memory (TMA, bulk copy, CLC)",
}
STATUS = {"kir": "checked", "none": "not_applicable", "gap": "refused", "error": "error",
          "not_checked": "not_checked"}  # fmt: skip


def entries(checked: dict | None, others) -> list:
    """report.json's "p1" entries of a variant: `checked`, the entry of its P1 KIR with the
    specs it decides, if it has one, then one entry per (status, why) of the other specs,
    `others` [(spec, result kind, why)], in their order."""
    groups: dict = {}
    for s, k, t in others:
        groups.setdefault((k, t), []).append(s)
    out = [checked] if checked is not None else []
    return out + [
        {"status": STATUS[k], "error": t, "specs": ss} for (k, t), ss in groups.items()
    ]
