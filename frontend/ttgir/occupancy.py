# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Occupancy of a compiled kernel on the dump's modeled GPU (references/frontend_ttgir.md,
"Occupancy queries").

Host code may ask the driver how many CTAs or clusters of a kernel fit on the GPU at once
(`cuOccupancyMaxActiveClusters`, `cuOccupancyMaxActiveBlocksPerMultiprocessor`) and choose
a path by the answer, e.g. a cooperative grid that must be co-resident. The CPU-only dump
answers for the GPU it models: the case's `num_sms` SMs of the target architecture, every
SM in one GPC (a cluster may take any SMs, and CTAs of one cluster may share an SM). The
CTAs one SM holds follow CUDA's occupancy rules for the architecture's limits (LIMITS)
and the kernel's resources: its threads, its registers per thread and static shared
memory as ptxas compiled them (the cubin's resource usage, `cuobjdump -res-usage`), and
the dynamic shared memory of the query. A kernel whose resources cannot be read is an
error, never a guess.
"""

import re
import subprocess
import tempfile
from pathlib import Path

from triton import knobs

# Per-SM limits of the analyzed targets (CUDA C++ Programming Guide, "Technical
# Specifications per Compute Capability", compute capability 10.x): resident threads and
# CTAs, 32-bit registers (allocated per warp in units of `reg_unit`), shared memory per SM
# and per CTA (opt-in maximum), the shared memory the system reserves per CTA, and the
# shared memory allocation unit.
LIMITS = {
    target: {
        "threads": 2048,
        "ctas": 32,
        "regs": 65536,
        "reg_unit": 256,
        "smem": 233472,
        "smem_cta": 232448,
        "smem_reserved": 1024,
        "smem_unit": 128,
    }
    for target in ("sm_100", "sm_103")
}

_RES = re.compile(
    r"Function (\S+):\s*REG:(\d+)\s+STACK:(\d+)\s+SHARED:(\d+)\s+LOCAL:(\d+)"
)


def resources(kernel) -> dict:
    """{registers, static_smem, local} of a compiled kernel's entry, from its cubin
    (`cuobjdump -res-usage`), cached on the kernel. RuntimeError if they cannot be read."""
    got = getattr(kernel, "_lkv_resources", None)
    if got is not None:
        return got
    cubin = kernel.asm.get("cubin")
    if not cubin:
        raise RuntimeError(f"{kernel.name}: no cubin to read its register count from")
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "kernel.cubin"
        path.write_bytes(cubin)
        out = subprocess.run(
            [knobs.nvidia.cuobjdump.path, "-res-usage", str(path)],
            capture_output=True,
            text=True,
            check=False,
        )
    found = {m[1]: m for m in _RES.finditer(out.stdout)}
    m = found.get(kernel.metadata.name)
    if out.returncode != 0 or m is None:
        raise RuntimeError(
            f"{kernel.name}: cuobjdump -res-usage gave no resource usage of "
            f"{kernel.metadata.name} (exit {out.returncode}): {out.stderr.strip()[:200]}"
        )
    got = {"registers": int(m[2]), "static_smem": int(m[4]), "local": int(m[5])}
    kernel._lkv_resources = got
    return got


def ctas_per_sm(kernel, threads: int, dynamic_smem: int, target: str) -> dict:
    """How many CTAs of `kernel` with `threads` threads and `dynamic_smem` bytes of dynamic
    shared memory one SM holds at once: {ctas, limited_by, registers, smem_per_cta}. 0 when
    one CTA does not fit (the driver would refuse the launch)."""
    lim = LIMITS[target]
    res = resources(kernel)
    warps = -(-threads // 32)
    regs_per_warp = -(-res["registers"] * 32 // lim["reg_unit"]) * lim["reg_unit"]
    smem = res["static_smem"] + dynamic_smem
    smem_cta = -(-(smem + lim["smem_reserved"]) // lim["smem_unit"]) * lim["smem_unit"]
    bounds = {
        "ctas": lim["ctas"],
        "threads": lim["threads"] // threads if threads else 0,
        "registers": lim["regs"] // (warps * regs_per_warp)
        if regs_per_warp
        else lim["ctas"],
        "smem": lim["smem"] // smem_cta,
    }
    if threads > 1024 or smem > lim["smem_cta"]:
        bounds["launch"] = 0
    limited_by = min(bounds, key=lambda k: bounds[k])
    return {
        "ctas": bounds[limited_by],
        "limited_by": limited_by,
        "registers": res["registers"],
        "smem_per_cta": smem_cta,
    }


def max_active_clusters(
    kernel, threads: int, dynamic_smem: int, cluster: int, num_sms: int, target: str
) -> dict:
    """cuOccupancyMaxActiveClusters on the modeled GPU: the clusters of `cluster` CTAs that
    `num_sms` SMs in one GPC hold at once, with the per-SM detail of ctas_per_sm."""
    per_sm = ctas_per_sm(kernel, threads, dynamic_smem, target)
    return {**per_sm, "clusters": num_sms * per_sm["ctas"] // cluster}
