# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Writes the V KIR fixtures of tests/lean/values (kir.md change 52): P0 KIRs with `values`,
whose roles carry value statements next to the P0 events of the same accesses, as the value
pass of the PTX translation writes them. The P0 evaluation passes over the value statements, so
the P0 verdicts are those of the events alone. frontend/kir.py checks the value statements, and
the data files carry them (tests/lean/load_roundtrip.py).

  softmax_row  a row of N <= 32 floats per warp: a masked load (-inf outside the row), the
               row's max by butterfly shuffles and its sum by shuffles down (each in a loop),
               ex2.approx of (x - max) * log2(e) with a contractible mul, rcp.approx, a masked
               store
  rmsnorm_row  a bf16 row of N <= 128 per CTA of four warps: the sum of squares reduced in
               each warp, then across the warps through shared memory between two named
               barrier syncs, rsqrt.approx of the mean plus eps, the bf16 weight, a bf16 store
  cast_quant   64 lanes per CTA, elementwise: 2^x emulated with integer operations on float
               bits (floor, a polynomial, the exponent shifted into place), cvt to bf16 and to
               e4m3 with satfinite, two bf16 packed into a b32 and one extracted, NaN and range
               tests on predicates, atomic adds of the outputs and of a counter whose old value
               the add returns; on one input x is shorter than the lanes read (P0-1 FAIL)
  value_ops    every VExpr node, op, iop, cmp, rounding, saturation and format kind, and every
               form of the value statements (each optional field present and absent, a value
               statement in both arms of an if)

    python3 -I tests/lean/values/make_fixtures.py OUT_DIR    (writes OUT_DIR/<fixture>.kir.json)

tests/lean/run_all.sh writes them into $LKV_TEST_OUT/gen/values and checks them there.
"""

import struct
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.dont_write_bytecode = True  # keep the source tree free of __pycache__
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parents[2] / "frontend"))
import kir  # noqa: E402
from kirgen import b, c, cmp, ev, for_, if_, nbar, var, write  # noqa: E402

PID = {"e": "pid", "axis": 0, "w": 32}


def f32(x: float) -> int:
    """The bits of x as an f32."""
    return struct.unpack("<I", struct.pack("<f", x))[0]


NEG_INF, INF, LOG2E = 0xFF800000, 0x7F800000, f32(1.4426950408889634)


def addr(e: dict) -> dict:
    return {**e, "addr": True}


def let(x, e, loc):
    return {"op": "let", "var": x, "expr": e, "loc": loc}


# TExprs over the T lanes of a role
def rng(n):
    return {"t": "range", "start": 0, "end": n, "shape": [n], "w": 32}


def full(v, n, w=32):
    return {"t": "full", "v": v, "shape": [n], "w": w}


def splat(e, n):
    return {"t": "splat", "a": e, "shape": [n], "w": e["w"]}


def tb(o, x, y):
    return {"t": "bin", "o": o, "a": x, "b": y, "shape": x["shape"], "w": x["w"]}


def tc(o, x, y):
    return {"t": "cmp", "o": o, "a": x, "b": y, "shape": x["shape"], "w": 1}


# VExprs
def vx(kind, fmt, **f):
    return {"x": kind, "fmt": fmt, **f}


def vr(name, fmt="f32"):
    return vx("var", fmt, name=name)


def k(bits, fmt="f32"):
    return vx("const", fmt, bits=bits)


def op(o, *args, fmt="f32", **mods):
    return vx("op", fmt, o=o, args=list(args), **mods)


def iop(o, *args, fmt="s32"):
    return vx("iop", fmt, o=o, args=list(args))


def cvt(a, fmt, **mods):
    return vx("cvt", fmt, a=a, **mods)


def fcmp(o, a, b_=None):
    return vx("cmp", "pred", o=o, a=a, **({} if b_ is None else {"b": b_}))


def sel(cond, a, b_, fmt="f32"):
    return vx("sel", fmt, c=cond, a=a, b=b_)


def as_bits(a, fmt):
    return vx("bits", fmt, a=a)


# Value statements
def vlet(x, v, loc):
    return {"op": "vlet", "var": x, "v": v, "loc": loc}


def access(stmt, space, name, offsets, mask, loc, **f):
    key = "tensor" if space == "global" else "sym"
    return {"op": stmt, "space": space, key: name, "offsets": offsets, "mask": mask, "loc": loc,
            **f}  # fmt: skip


def vload(name, offsets, mask, fmt, x, loc, space="global", **f):
    return access("vload", space, name, offsets, mask, loc, fmt=fmt, var=x, **f)


def vstore(name, offsets, mask, v, loc, space="global"):
    return access("vstore", space, name, offsets, mask, loc, v=v)


def vred(name, offsets, mask, o, v, loc, space="global", **f):
    return access("vred", space, name, offsets, mask, loc, o=o, v=v, **f)


def vshfl(x, v, src, valid, loc):
    return {"op": "vshfl", "var": x, "v": v, "src": src, "valid": valid, "loc": loc}


def gev(kind, tensor, offsets, mask, loc, **f):
    return ev(kind, loc, tensor=tensor, offsets=offsets, mask=mask, **f)


def tensor(name, dims, elem_bytes, role_):
    """A row-major global tensor of `dims` (Exprs)."""
    strides = [c(1)]
    for d in reversed(dims[1:]):
        strides.insert(0, b("mul", strides[0], d))
    return {"name": name, "kind": "global", "elem_bytes": elem_bytes, "shape": dims,
            "strides": strides, "segments": None, "role": role_, "metadata": False}  # fmt: skip


def role(name, warps, body):
    return {"name": name, "warps": warps, "threads_per_issue": 32 * warps, "body": body}


def kernel(name, params, grid, tensors, body_role, inputs):
    return {"kir_version": 1, "kernel": name, "source": f"tests/lean/values/{name}", "ir": "ptx",
            "target": "sm_100", "grid": [grid, c(1), c(1)],
            "params": [{"name": p, "type": "i32"} for p in params], "tensors": tensors,
            "barriers": [], "roles": [body_role], "case": {"name": name, "inputs": inputs},
            "values": True}  # fmt: skip


def inp(name, writes, **params):
    return {
        "name": name,
        "params": params,
        "intended_writes": dict.fromkeys(writes, "all"),
    }


def butterfly(x, lane, ub, step, loc, valid=None):
    """`x` reduced in a loop of `ub` warp shuffles, k = `step` at step i: from lane xor k, or
    with `valid` (of the source lane) from lane + k (a shuffle down)."""
    src = tb("add" if valid else "xor", tb("and", lane, full(31, lane["shape"][0])),
             splat(var("k"), lane["shape"][0]))  # fmt: skip
    return for_("i", c(0), c(ub), [
        let("k", step, loc),
        vshfl("t", vr(x), src, valid(src) if valid else None, loc),
        vlet(x, op("max" if x == "m" else "add", vr(x), vr("t"),
                   **({} if x == "m" else {"rnd": "rn"})), loc),
    ], loc)  # fmt: skip


def in_warp(src):
    """The lanes whose source lane `src` is inside their warp."""
    return tc("slt", src, full(32, src["shape"][0]))


def softmax_row():
    n, lane = var("N"), rng(32)
    offs = addr(tb("add", splat(var("base"), 32), lane))
    mask = tc("slt", lane, splat(n, 32))
    half = b("lshr", c(16), var("i"))
    body = [
        let("base", addr(b("mul", PID, n)), "sm.py:10"),
        gev("gload", "x", offs, mask, "sm.py:11"),
        vload("x", offs, mask, "f32", "v", "sm.py:11", other=k(NEG_INF)),
        vlet("m", vr("v"), "sm.py:12"),
        butterfly("m", lane, 5, half, "sm.py:13"),
        vlet(
            "e",
            op(
                "ex2_approx",
                op(
                    "mul",
                    op("sub", vr("v"), vr("m"), rnd="rn"),
                    k(LOG2E),
                    contract=True,
                ),
                ftz=True,
            ),
            "sm.py:14",
        ),
        vlet("sum", vr("e"), "sm.py:15"),
        butterfly("sum", lane, 5, half, "sm.py:16", valid=in_warp),
        vshfl("total", vr("sum"), full(0, 32), None, "sm.py:17"),
        vlet(
            "y",
            op("mul", vr("e"), op("rcp_approx", vr("total"), ftz=True), rnd="rn"),
            "sm.py:18",
        ),
        gev("gstore", "y", offs, mask, "sm.py:19"),
        vstore("y", offs, mask, vr("y"), "sm.py:19"),
    ]
    m = var("M")
    return kernel("softmax_row", ["M", "N"], m,
                  [tensor("x", [m, n], 4, "input"), tensor("y", [m, n], 4, "output")],
                  role("default", 1, body),
                  [inp("rows32", ["y"], M=2, N=32), inp("rows20", ["y"], M=3, N=20)])  # fmt: skip


def rmsnorm_row():
    n, lane = var("N"), rng(128)
    offs = addr(tb("add", splat(var("base"), 128), lane))
    mask = tc("slt", lane, splat(n, 128))
    warp_first = tc("eq", tb("and", lane, full(31, 128)), full(0, 128))
    xf = cvt(vr("xb", "bf16"), "f32")
    nf = cvt(vx("int", "s32", t=splat(n, 128)), "f32", rnd="rn")
    eps = k(f32(1e-6))
    y = op(
        "mul",
        op("mul", xf, vr("inv"), rnd="rn"),
        cvt(vr("wb", "bf16"), "f32"),
        rnd="rn",
    )
    body = [
        let("base", addr(b("mul", PID, n)), "rn.py:10"),
        gev("gload", "x", offs, mask, "rn.py:11"),
        vload("x", offs, mask, "bf16", "xb", "rn.py:11", other=k(0, "bf16")),
        vlet("acc", op("mul", xf, xf, rnd="rn"), "rn.py:12"),
        butterfly("acc", lane, 5, b("lshr", c(16), var("i")), "rn.py:13"),
        # each warp's first lane stores the warp's sum, every lane reads the four sums
        vstore(
            "red",
            tb("shl", tb("lshr", lane, full(5, 128)), full(2, 128)),
            warp_first,
            vr("acc"),
            "rn.py:14",
            space="shared",
        ),
        nbar(1, 128, "rn.py:15"),
        vload(
            "red",
            tb("shl", tb("and", lane, full(3, 128)), full(2, 128)),
            None,
            "f32",
            "part",
            "rn.py:16",
            space="shared",
        ),
        butterfly("part", lane, 2, b("shl", c(1), var("i")), "rn.py:17"),
        nbar(1, 128, "rn.py:18"),
        vlet(
            "inv",
            op(
                "rsqrt_approx",
                op("add", op("div", vr("part"), nf, rnd="rn"), eps, rnd="rn"),
                ftz=True,
            ),
            "rn.py:19",
        ),
        gev("gload", "w", lane, mask, "rn.py:20"),
        vload("w", lane, mask, "bf16", "wb", "rn.py:20"),
        gev("gstore", "y", offs, mask, "rn.py:21"),
        vstore("y", offs, mask, cvt(y, "bf16", rnd="rn"), "rn.py:21"),
    ]
    m = var("M")
    return kernel("rmsnorm_row", ["M", "N"], m,
                  [tensor("x", [m, n], 2, "input"), tensor("w", [n], 2, "input"),
                   tensor("y", [m, n], 2, "output")],
                  role("default", 4, body),
                  [inp("n128", ["y"], M=2, N=128), inp("n100", ["y"], M=3, N=100)])  # fmt: skip


def ex2_emulation(x):
    """2^x for x in [-126, 126]: 2^floor(x) through the exponent bits of a polynomial for
    2^frac(x) (cvt.rmi.f32.f32, cvt.rzi.s32.f32, shl and add on the bits)."""
    j = cvt(x, "f32", rnd="rm")
    fr = op("sub", x, vr("j"), rnd="rn")
    p = k(f32(0.0555041086))
    for coef in (0.2402264923, 0.6931471806, 1.0):
        p = op("fma", p, vr("fr"), k(f32(coef)), rnd="rn")
    e = iop("add", as_bits(p, "s32"),
            iop("shl", cvt(vr("j"), "s32", rnd="rz"), k(23, "s32")))  # fmt: skip
    return [("j", j), ("fr", fr), ("e2", as_bits(e, "f32"))]


def cast_quant():
    n, lane = var("n"), rng(64)
    offs = addr(tb("add", splat(var("base"), 64), lane))
    mask = tc("slt", offs, splat(n, 64))
    lane0 = tc("eq", lane, full(0, 64))
    finite = iop("and", fcmp("num", vr("xv")), fcmp("lt", op("abs", vr("xv")), k(INF)),
                 fmt="pred")  # fmt: skip
    clamp = op("max", op("min", vr("xz"), k(f32(126.0))), k(f32(-126.0)))
    zero = full(0, 64)
    body = [
        let("base", addr(b("mul", PID, c(64))), "cq.py:10"),
        gev("gload", "x", offs, mask, "cq.py:11"),
        vload("x", offs, mask, "f32", "xv", "cq.py:11", other=k(0)),
        vlet("xz", sel(finite, vr("xv"), k(0)), "cq.py:12"),
        vlet("xc", clamp, "cq.py:13"),
        *[
            vlet(x, e, f"cq.py:{14 + i}")
            for i, (x, e) in enumerate(ex2_emulation(vr("xc")))
        ],
        vlet("yb", cvt(vr("e2"), "bf16", rnd="rn"), "cq.py:17"),
        gev("gstore", "y", offs, mask, "cq.py:18"),
        vstore("y", offs, mask, vr("yb", "bf16"), "cq.py:18"),
        vlet(
            "pk",
            vx(
                "pack", "b32", parts=[cvt(vr("xz"), "bf16", rnd="rn"), vr("yb", "bf16")]
            ),
            "cq.py:19",
        ),
        gev("gstore", "p", offs, mask, "cq.py:20"),
        vstore("p", offs, mask, as_bits(vr("pk", "b32"), "u32"), "cq.py:20"),
        gev("gstore", "q", offs, mask, "cq.py:21"),
        vstore(
            "q",
            offs,
            mask,
            cvt(
                op("mul", vr("xz"), k(f32(64.0)), rnd="rn"),
                "e4m3",
                rnd="rn",
                sat="satfinite",
            ),
            "cq.py:21",
        ),
        gev("gatomic", "s", zero, mask, "cq.py:22", red="add.f32"),
        vred(
            "s",
            zero,
            mask,
            "add",
            cvt(vx("extract", "bf16", a=vr("pk", "b32"), lo=16), "f32"),
            "cq.py:22",
        ),
        gev("gatomic", "cnt", zero, lane0, "cq.py:23", red="add.u32"),
        vred("cnt", zero, lane0, "add", k(1, "u32"), "cq.py:23", var="old"),
    ]
    one = c(1)
    grid = b("sdiv", b("add", n, c(63)), c(64))
    outs = ["y", "p", "q"]
    short = inp("x_short", outs, n=100)
    short["shapes"] = {"x": [64]}
    return kernel("cast_quant", ["n"], grid,
                  [tensor("x", [n], 4, "input"), tensor("y", [n], 2, "output"),
                   tensor("p", [n], 4, "output"), tensor("q", [n], 1, "output"),
                   tensor("s", [one], 4, "workspace"), tensor("cnt", [one], 4, "workspace")],
                  role("default", 2, body),
                  [inp("n128", outs, n=128), inp("n100", outs, n=100), short])  # fmt: skip


# value_ops: operands of the instructions of each format
ARGS = {"f32": [vr("a"), vr("b"), vr("sh")]}
# PTX's modifiers of the ops (kir.md "Values"), written out here, not taken from frontend/kir.py,
# so that the fixtures and kir_negative.py pin its tables: the ops that need a rounding modifier,
# those that may have one, and those that take .sat
PTX_RND_REQUIRED = ("fma", "div", "sqrt", "rcp")
PTX_RND_OPTIONAL = ("add", "sub", "mul")
PTX_SAT = ("add", "sub", "mul", "fma")


def every_op() -> list:
    """One vlet per op (ftz cycled, rounding modes cycled where PTX takes them, sat on every op
    that takes it), the add, sub and mul without a rounding mode and sat too, and one vlet per
    iop."""
    out = []
    for i, (o, n) in enumerate(kir.VOPS.items()):
        mods = {"ftz": i % 2 == 0}
        if o in PTX_SAT:
            mods["sat"] = True
        if o in PTX_RND_REQUIRED + PTX_RND_OPTIONAL:
            mods["rnd"] = kir.RNDS[i % 4]  # rn, rz, rm, rp: no op rounds rna
        out.append(vlet(f"op_{o}", op(o, *ARGS["f32"][:n], **mods), "vo.py:20"))
    for o in PTX_RND_OPTIONAL:
        out.append(vlet(f"op_{o}_default", op(o, vr("a"), vr("b")), "vo.py:21"))
    out.append(vlet("op_mul_c", op("mul", vr("a"), vr("b"), contract=True), "vo.py:21"))
    out.append(
        vlet("op_f16", op("add", vr("h", "f16"), vr("h", "f16"), fmt="f16"), "vo.py:22")
    )
    ints = [as_bits(vr("a"), "s32"), as_bits(vr("b"), "s32")]
    for o, n in kir.IOPS.items():
        out.append(vlet(f"iop_{o}", iop(o, *ints[:n]), "vo.py:23"))
    out.append(vlet("iop_u64", iop("mulhi_u", k(2**64 - 1, "u64"), k(3, "u64"), fmt="u64"),
                    "vo.py:24"))  # fmt: skip
    p, q = fcmp("lt", vr("a"), vr("b")), fcmp("nan", vr("a"), vr("b"))
    for o in kir.PRED_IOPS:
        out.append(
            vlet(f"pred_{o}", iop(o, *[p, q][: kir.IOPS[o]], fmt="pred"), "vo.py:25")
        )
    return out


def every_cmp_cvt() -> list:
    """One vlet per cmp (two operands each, num and nan of one too), cvts of every rounding
    mode and saturation, relu, between float and integer formats: rounding where PTX requires
    a rounding modifier, none on the exact widenings and between integer formats, an optional
    integral rounding between equal float formats."""
    out = [vlet(f"cmp_{o}", fcmp(o, vr("a"), vr("b")), "vo.py:30") for o in kir.FCMPS]
    out += [vlet("cmp_num1", fcmp("num", vr("a")), "vo.py:31"),
            vlet("cmp_nan1", fcmp("nan", vr("h", "f16")), "vo.py:31")]  # fmt: skip
    for i, r in enumerate(kir.RNDS):
        out.append(
            vlet(f"cvt_{r}", cvt(vr("a"), "bf16", rnd=r, relu=i % 2 == 1), "vo.py:32")
        )
    out += [
        vlet("cvt_sat", cvt(vr("a"), "s8", rnd="rz", sat="sat"), "vo.py:33"),
        vlet("cvt_e2m1", cvt(vr("a"), "e2m1", rnd="rn", sat="satfinite"), "vo.py:33"),
        vlet("cvt_ue8m0", cvt(vr("a"), "ue8m0", rnd="rp", sat="satfinite"), "vo.py:33"),
        vlet("cvt_u16", cvt(k(65535, "u16"), "f16", rnd="rn"), "vo.py:34"),
        vlet("cvt_f64", cvt(cvt(k(0x80, "e4m3"), "f16", rnd="rn"), "f64"), "vo.py:34"),
        vlet("cvt_tf32", cvt(vr("a"), "tf32", rnd="rna"), "vo.py:34"),
        vlet("cvt_h2b", cvt(vr("h", "f16"), "bf16", rnd="rz"), "vo.py:35"),
        vlet("cvt_same", cvt(vr("a"), "f32", sat="sat"), "vo.py:35"),
        vlet("cvt_s2u", cvt(k(5, "s32"), "u8", sat="sat"), "vo.py:35"),
    ]
    return out


def every_format() -> list:
    """A constant of every float format and of integer and bit formats of several widths, its
    largest value; the formats an e2m3 and e3m2 pack into."""
    fmts = [
        *kir.VFMT_FLOATS,
        "b1",
        "b7",
        "b64",
        "s8",
        "s64",
        "u1",
        "u33",
        "u64",
        "pred",
    ]
    out = [vlet(f"k_{f}", k((1 << kir.vfmt_width(f)) - 1, f), "vo.py:40") for f in fmts]
    out.append(vlet("pk3", vx("pack", "b32", parts=[k(1, "bf16"), k(2, "b8"), k(3, "e4m3")]),
                    "vo.py:41"))  # fmt: skip
    out.append(
        vlet("pk6", vx("pack", "b12", parts=[k(5, "e2m3"), k(6, "e3m2")]), "vo.py:41")
    )
    out.append(vlet("ex", vx("extract", "e2m1", a=vr("pk3", "b32"), lo=28), "vo.py:42"))
    out.append(vlet("bp", as_bits(fcmp("ge", vr("a"), vr("b")), "b1"), "vo.py:42"))
    out.append(vlet("lane", vx("int", "u7", t=rng(32)), "vo.py:43"))
    wide = {"t": "ext", "signed": True, "a": rng(32), "shape": [32], "w": 64}
    out.append(vlet("wide", vx("int", "s64", t=wide), "vo.py:43"))
    out.append(vlet("un", vx("undef", "f64"), "vo.py:44"))
    out.append(vlet("pick", sel(fcmp("gt", vr("a"), vr("b")), vr("a"), vx("undef", "f32")),
                    "vo.py:44"))  # fmt: skip
    return out


def value_ops():
    lane, low = rng(32), tc("slt", rng(32), full(16, 32))
    lane0 = tc("eq", lane, full(0, 32))
    bytes4 = tb("shl", lane, full(2, 32))
    body = [
        vload("g", lane, None, "f32", "a", "vo.py:10"),
        vload("g", lane, low, "f32", "b", "vo.py:11", other=k(f32(1.0))),
        vload("s", bytes4, None, "f32", "sh", "vo.py:12", space="shared"),
        vload(
            "s",
            lane,
            low,
            "f16",
            "h",
            "vo.py:13",
            space="shared",
            other=vx("undef", "f16"),
        ),
        *every_op(),
        *every_cmp_cvt(),
        *every_format(),
        if_(
            cmp("sgt", var("K"), c(0)),
            [
                vlet("z", vr("a"), "vo.py:50"),
                vstore("gw", lane, None, vr("z"), "vo.py:51"),
            ],
            [
                vlet("z", vr("b"), "vo.py:52"),
                vstore("s", bytes4, low, vr("z"), "vo.py:53", space="shared"),
            ],
            "vo.py:49",
        ),
        vred("gw", lane, None, "add", vr("op_add"), "vo.py:54"),
        vred(
            "gs",
            full(0, 32),
            lane0,
            "min",
            vr("iop_add", "s32"),
            "vo.py:55",
            var="old_s",
        ),
        vred(
            "gu",
            full(0, 32),
            lane0,
            "max",
            as_bits(vr("iop_sub", "s32"), "u32"),
            "vo.py:56",
            var="old_u",
        ),
        vred("s", bytes4, None, "add", cvt(vr("a"), "f64"), "vo.py:57", space="shared"),
        vshfl("t1", vr("a"), tb("xor", lane, full(1, 32)), None, "vo.py:58"),
        vshfl(
            "t2",
            vr("old_s", "s32"),
            tb("add", lane, full(8, 32)),
            tc("slt", tb("add", lane, full(8, 32)), full(32, 32)),
            "vo.py:59",
        ),
    ]
    one = c(1)
    tensors = [tensor("g", [c(32)], 4, "input"), tensor("gw", [c(32)], 4, "workspace"),
               tensor("gs", [one], 4, "workspace"), tensor("gu", [one], 4, "workspace")]  # fmt: skip
    return kernel("value_ops", ["K"], one, tensors, role("default", 1, body),
                  [inp("k1", [], K=1), inp("k0", [], K=0)])  # fmt: skip


def fixtures() -> dict:
    return {
        "softmax_row": softmax_row(),
        "rmsnorm_row": rmsnorm_row(),
        "cast_quant": cast_quant(),
        "value_ops": value_ops(),
    }


if __name__ == "__main__":
    write(fixtures())
