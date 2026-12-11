# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Handoff rings in the CTA's own words of a sync tensor (frontend_ptx.md "Handoffs").

A dynamic scheduler may pass the work item it claimed from one role to the others through a
few words of global memory that only its CTA uses, e.g. a ring of 2 slots per CTA at
`WorkCtr + 1 + 2 * pid + s`, s = k mod 2, stored by the claiming lane between the waits and
arrives of a pair of mbarriers, and read back by every role after its wait. The words are
those of a sync tensor (the claim cursor `WorkCtr[0]` makes it one, gsev.py), which a role
may read only in a spin wait: such a read is refused, unless it is the get of one of these
handoff rings.

A ring's words: an element offset `A + B pid + x` with x in [0, W), W <= B, pid the CTA's
index on the grid's x axis (the grid has one row of CTAs: every launch record's y and z are
1), so that no two CTAs share a word (`window`). In every translation of a kernel with sync
tensors, a 32-bit store of one value the same in every thread that stores, by threads that
are known (not a data predicate) and at least one, is a candidate put of its window
(Kernel.gring_cands), and a 32-bit load of a window by every thread of a role after a wait
of its own (Kernel.gring_loads) a candidate get. A get without its channel raises `Pending`
(a DataRoot: translate.py translates the later roles, whose stores may put the channel, and
then the variant again with the channels; without one, its refusal stands). With the
channels (translate._channels: one putter role, another role reads): the put is its
`handoff_put` (KIR changes 17 and 22: the record of the putter's next arrive) besides its
`gsig`, which keeps the store's bounds checked (a word outside the tensor stops the run),
the get a `handoff_get` of the element x (a KIR assume that x is one where its bounds do
not show it), and any other write of the tensor that may touch a window of any CTA is
refused. Where a get finds a value, the element was put by a store of that window in the
same CTA (its bounds checked), so the read lies inside the tensor too.
"""

from . import expr as E, interp, mem as M


class Pending(interp.DataRoot):
    """A get of a handoff ring whose channel the translation does not have (yet)."""


def channel_name(tensor: str, a: int) -> str:
    return f"%g:{tensor}+{a}"


def _region(tensor: str, b: int) -> str:
    """The channel's region field (translate._channels' tuples): the tensor and the
    words between two CTAs' windows."""
    return f"%g:{tensor}/{b}"


def channels(k) -> dict:
    """The handoff rings of Kernel.gring_cands that one role puts and another reads
    (Kernel.gring_loads), by name -> (region, A, A + W, putter, W)."""
    out = {}
    for (t, a, b, w), roles in sorted(k.gring_cands.items()):
        readers = k.gring_loads.get((t, a, b, w), set())
        others = [x for x in k.gring_cands if x[0] == t and x != (t, a, b, w)]
        if len(roles) == 1 and readers - roles and not others:
            out[channel_name(t, a)] = (_region(t, b), a, a + w, next(iter(roles)), w)
    return out


def _chan(k, tensor: str, win):
    """The channel of the window win = (A, B, W, x) of tensor, else None."""
    a, b, w, _x = win
    got = (k.handoffs or {}).get(channel_name(tensor, a))
    if got is None or got[0] != _region(tensor, b) or got[2] - got[1] != w:
        return None
    return got


def window(tr, off):
    """(A, B, W, x): the element offset off = A + B pid + x, x an Expr with 0 <= x < W <= B
    (bounds of x's terms from the translator: interp.bounds, the induction variables), the
    CTA's own words (module doc); None where off has another shape, or the grid more than
    one row."""
    grids = getattr(tr.k, "gring_grids", None) or []
    if not grids or any(g[1] != 1 or g[2] != 1 for g in grids):
        return None
    gx = max(g[0] for g in grids)
    c, terms = _flat(tr, off, gx)
    pid = [k for k, t in terms if t == E.pid(0)]
    rest = [(k, t) for k, t in terms if t != E.pid(0)]
    if len(pid) != 1 or pid[0] <= 0 or any("pid" in _kinds(t) for _k, t in rest):
        return None
    lo = hi = 0
    for k, t in rest:
        b = _atom_bounds(tr, t, gx)
        if b is None:
            return None
        lo, hi = lo + min(k * b[0], k * b[1]), hi + max(k * b[0], k * b[1])
    if c + lo < 0 or hi - lo + 1 > pid[0]:
        return None
    x = E.const(-lo, 64)
    for k, t in rest:
        t64 = E.ext(t, 64, False) if E.width(t) != 64 else t
        x = E.bin("add", x, t64 if k == 1 else E.bin("mul", t64, E.const(k, 64)))
    return c + lo, pid[0], hi - lo + 1, x


def _atom_bounds(tr, t, gx: int):
    """Signed bounds of a term's atom t: pid(0) in [0, gx - 1], else _bounds."""
    if t == E.pid(0):
        return 0, gx - 1
    return _bounds(tr, t)


def _flat(tr, off, gx: int):
    """The linear form (c, [(k, t)]) of the 64-bit element offset off, the extension of a
    32-bit sum flattened into its terms where every term's atom lies in [0, 2^31) and the
    sum in [0, 2^31): its value is then the integer sum, whichever extension (no wrap)."""
    c, terms = M._linear(off)
    out = []
    for k, t in terms:
        if t[0] == "ext" and t[1] == 64 and E.width(t[3]) == 32:
            ci, ts = M._linear(t[3])
            bs = [_atom_bounds(tr, x, gx) for _k, x in ts]
            if all(b is not None and 0 <= b[0] and b[1] < 1 << 31 for b in bs):
                lo = ci + sum(min(a * b[0], a * b[1]) for (a, _x), b in zip(ts, bs))
                hi = ci + sum(max(a * b[0], a * b[1]) for (a, _x), b in zip(ts, bs))
                if 0 <= lo and hi < 1 << 31:
                    c += k * ci
                    out += [(k * a, x) for a, x in ts]
                    continue
        out.append((k, t))
    return c, out


def _kinds(e) -> set:
    """The node kinds of e."""
    out, todo = set(), [e]
    while todo:
        x = todo.pop()
        if isinstance(x, tuple) and x and isinstance(x[0], str):
            out.add(x[0])
            todo.extend(y for y in x[1:] if isinstance(y, tuple))
    return out


def _bounds(tr, x):
    """Signed bounds (lo, hi) of x, else None: interp.bounds, else the induction
    variables (Translator.iv_bounds)."""
    if E.is_const(x):
        return x[2], x[2]
    b = interp.bounds(x)
    if b is not None:
        return b
    return tr.iv_bounds(x)


def store(tr, i, tensor: str, off, value) -> None:
    """A 32-bit store to a sync word (gsev.store, after its gsig): a candidate put; in the
    translation with channels the channel's `handoff_put`, any other store that may touch
    a window refused (`clobber`)."""
    win = window(tr, off)
    val = _value(tr, value)
    uni, var = tr.split_mask()
    act = tr.active(var) if E.is_const(uni, 1) else None
    ok = win is not None and val is not None and bool(act)
    if ok:
        tr.k.gring_cands.setdefault((tensor,) + win[:3], set()).add(tr.name)
    if not tr.k.handoffs:
        return
    chan = _chan(tr.k, tensor, win) if ok else None
    if chan is not None and chan[3] == tr.name:
        name = channel_name(tensor, win[0])
        tr.emit({"op": "event", "ev": "handoff_put", "chan": name, "value": tr.json(val),
                 "index": tr.json(_index(win))})  # fmt: skip
        return
    clobber(tr, i, tensor, off)


def clobber(tr, i, tensor: str, off) -> None:
    """In the translation with channels: a write of the sync tensor (a store that is not a
    put, an atomic) is refused if it may touch a window of a handoff ring of the tensor in
    any CTA (all of them lie at and above its A); a write below A of every ring is fine."""
    for name, (region, a, _hi, _putter, _n) in (tr.k.handoffs or {}).items():
        if not region.startswith(f"%g:{tensor}/"):
            continue
        b = _bounds(tr, off)
        if b is None or b[1] >= a:
            tr.fail(
                i, f"a write of {tensor} that may overwrite the handoff ring {name}"
            )


def load(tr, i, arms, regs: list) -> bool:
    """A load of a sync word outside a spin wait (mem.py): the `handoff_get` of a ring's
    element, its registers the value it binds (True); a candidate get raises Pending in a
    translation without its channel; False otherwise (refused by the caller)."""
    if len(arms) != 1 or arms[0][0] is not None or len(regs) != 1:
        return False
    tensor, off, n = arms[0][1]
    if n != 1 or M._elem_bits(i.opcode) != 32 or regs[0][0] != "reg":
        return False
    if not (E.is_const(tr.mask, 1) and tr.waited):
        return False
    win = window(tr, off)
    if win is None:
        return False
    tr.k.gring_loads.setdefault((tensor,) + win[:3], set()).add(tr.name)
    chan = _chan(tr.k, tensor, win)
    if chan is None:
        raise Pending(i.opcode, tr.loc(i), f"a read of the sync tensor {tensor} outside "
                      "a spin wait")  # fmt: skip
    name = channel_name(tensor, win[0])
    var = tr.fresh("h")
    tr.emit({"op": "event", "ev": "handoff_get", "chan": name, "var": var,
             "index": tr.json(_index(win))})  # fmt: skip
    r = regs[0][1]
    rw = interp._reg_width(tr.k.fn.regs.get(r, "b32"))
    v = E.var(var, 32)
    tr.write(r, E.ext(v, rw, i.opcode.endswith(".s32")) if rw > 32 else v)
    return True


def _index(win):
    """The element x of window win as a w=32 Expr (in [0, W): window took its bounds)."""
    x = win[3]
    return E.resize(x, 32, False) if E.width(x) != 32 else x


def _value(tr, v):
    """The stored value as one w=32 Expr the same in every thread of the role, else None."""
    if v is None or isinstance(v, interp.Data):
        return None
    v = E.resize(v, 32, False) if E.width(v) != 32 else v
    u = tr.uniform(v)
    if u is None or interp._has_elect(u):
        return None
    return u
