# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""KIR change 38: the static conditions of the ticket certificate.

A KIR evaluated on the representative claim schedule (kir.md change 18) whose claims are all
tickets is evaluated by Lean once more per possible last claimer of each claimed word, and its
verdicts hold on every schedule when every one of those runs matches the representative run
(lean/KV/Spec/Tickets.lean). This module decides the static conditions that argument needs
(references/kir.md, change 38), from the KIR alone:

S1. every claim variable is assigned by one `gclaim` and every alias by one `let` (a copy or
    an `ext` of a claim variable or alias), and each is read only by such `let`s and as an
    operand of a scalar `eq`/`ne` comparison (a ticket comparison) whose other operand reads no
    claim variable or alias;
S2. the outcome variables (a `let` whose expression holds a ticket comparison or reads an
    outcome variable) are read only by outcome `let`s and by `if` conditions, all in the block
    that defines them, after the definition (so an outcome never reaches another iteration);
    a ticket comparison sits only in such a `let` or `if` condition, and the claim variable or
    alias it compares was claimed or copied earlier in that block (so the value it compares is
    the one claimed there, of the word the evaluator records); each such `if` (an outcome
    branch) reads the outcome of exactly one claim, which precedes it in that block, holds no
    claim, no ticket comparison and no value put (`handoff_put`, `rput`: the value would reach
    another role outside every compared trace), and defines no variable that is read outside
    it.

Then the events that depend on an outcome are exactly those of its outcome branches, each run
of a branch in the iteration of its claim: an event depends on the outcome of one claim of one
word at most. It also lists the role-private named barriers (every event on the id in the
whole KIR is a `bar.sync` of one role with a constant count of that role's threads), which the
run comparison leaves out of the protocol traces.
"""

from collections.abc import Iterator

BLOCKS = ("then", "else", "body")


def reads(e, acc: set[str] | None = None) -> set[str]:
    """The variables an expression (an Expr or TExpr of the KIR) reads."""
    acc = set() if acc is None else acc
    if isinstance(e, dict):
        if e.get("e") == "var":
            acc.add(e["name"])
        for v in e.values():
            if isinstance(v, (dict, list)):
                reads(v, acc)
    elif isinstance(e, list):
        for v in e:
            reads(v, acc)
    return acc


def exprs(s: dict) -> Iterator:
    """The expressions of a statement, its nested blocks left out."""
    for key, v in s.items():
        if key not in BLOCKS and isinstance(v, (dict, list)):
            yield v


def stmts(block: list) -> Iterator[dict]:
    """Every statement of a block, nested blocks included."""
    for s in block:
        yield s
        for key in BLOCKS:
            yield from stmts(s.get(key, ()))


def _alias_of(e, aliases: dict[str, str]) -> str | None:
    """The claim variable that `e` copies (a variable, or an `ext` of one), if any."""
    while isinstance(e, dict) and e.get("e") == "ext":
        e = e["a"]
    if isinstance(e, dict) and e.get("e") == "var":
        return aliases.get(e["name"])
    return None


def _copied(e) -> str | None:
    """The variable that `e` copies (a variable, or an `ext` of one), if any."""
    while isinstance(e, dict) and e.get("e") == "ext":
        e = e["a"]
    return e["name"] if isinstance(e, dict) and e.get("e") == "var" else None


def _aliases(roles: list) -> dict[str, str]:
    """Alias -> claim variable, every claim variable its own alias."""
    aliases = {
        s["var"]: s["var"]
        for r in roles
        for s in stmts(r["body"])
        if s.get("ev") == "gclaim"
    }
    grew = True
    while grew:
        grew = False
        for r in roles:
            for s in stmts(r["body"]):
                if s.get("op") == "let" and s["var"] not in aliases:
                    c = _alias_of(s["expr"], aliases)
                    if c is not None:
                        aliases[s["var"]] = c
                        grew = True
    return aliases


def _bad_use(e, aliases: dict[str, str]) -> bool:
    """Whether `e` reads an alias anywhere but as an operand of a ticket comparison."""
    if not isinstance(e, (dict, list)):
        return False
    if isinstance(e, list):
        return any(_bad_use(x, aliases) for x in e)
    if e.get("e") == "var":
        return e["name"] in aliases
    if e.get("e") == "cmp" and e.get("o") in ("eq", "ne"):
        ca, cb = _alias_of(e["a"], aliases), _alias_of(e["b"], aliases)
        if (ca is None) != (cb is None):
            other = e["b"] if ca is not None else e["a"]
            return bool(reads(other) & aliases.keys())
    return any(_bad_use(v, aliases) for v in e.values() if isinstance(v, (dict, list)))


def ticket_cmps(e, aliases: dict[str, str], acc: set[str] | None = None) -> set[str]:
    """The claim variables whose ticket comparisons occur in `e`."""
    acc = set() if acc is None else acc
    if isinstance(e, list):
        for x in e:
            ticket_cmps(x, aliases, acc)
    elif isinstance(e, dict):
        if e.get("e") == "cmp" and e.get("o") in ("eq", "ne"):
            for side in (e["a"], e["b"]):
                if (c := _alias_of(side, aliases)) is not None:
                    acc.add(c)
        for v in e.values():
            if isinstance(v, (dict, list)):
                ticket_cmps(v, aliases, acc)
    return acc


def ticket_operands(
    e, aliases: dict[str, str], acc: set[str] | None = None
) -> set[str]:
    """The claim variables and aliases that the ticket comparisons in `e` compare."""
    acc = set() if acc is None else acc
    if isinstance(e, list):
        for x in e:
            ticket_operands(x, aliases, acc)
    elif isinstance(e, dict):
        if e.get("e") == "cmp" and e.get("o") in ("eq", "ne"):
            for side in (e["a"], e["b"]):
                if _alias_of(side, aliases) is not None:
                    acc.add(_copied(side))
        for v in e.values():
            if isinstance(v, (dict, list)):
                ticket_operands(v, aliases, acc)
    return acc


def _s1(roles: list, aliases: dict[str, str]) -> str | None:
    """Why S1 fails, else None."""
    for r in roles:
        defs: dict[str, int] = {}
        for s in stmts(r["body"]):
            if s.get("ev") == "gclaim" or (
                s.get("op") == "let" and s["var"] in aliases
            ):
                defs[s["var"]] = defs.get(s["var"], 0) + 1
                if defs[s["var"]] > 1:
                    return f"{r['name']}: claim variable or alias {s['var']} is assigned twice, again at {s.get('loc')}"
        for s in stmts(r["body"]):
            if s.get("op") == "let" and s["var"] in aliases:
                if aliases[s["var"]] != s["var"] and _alias_of(s["expr"], aliases):
                    continue
                return f"{r['name']}: {s['var']}, a claim variable, is assigned at {s.get('loc')}"
            if s.get("op") in ("let", "for") and s.get("var") in aliases:
                return f"{r['name']}: claim variable {s['var']} is bound again at {s.get('loc')}"
            for e in exprs(s):
                if _bad_use(e, aliases):
                    return (
                        f"{r['name']}: a claim value is used at {s.get('loc')} other than in an "
                        "eq/ne comparison with a value no claim reaches"
                    )
    return None


class _S2:
    """S2 over one role: its outcome variables, the statements allowed to read each, and its
    outcome branches."""

    def __init__(self, role: dict, aliases: dict[str, str]):
        self.role, self.aliases = role, aliases
        self.why: list[str] = []
        self.allowed: dict[str, set[int]] = {}  # outcome variable -> ids of its readers
        self.escapes: list[
            tuple[set[str], set[int]]
        ] = []  # (defined in a branch, its stmts)
        self.cmp_ok: set[int] = set()  # the statements a ticket comparison may sit in

    def fail(self, s: dict, what: str) -> None:
        self.why.append(f"{self.role['name']}: {what} at {s.get('loc')}")

    def branch(self, s: dict, claims: set[str], claimed: set[str]) -> None:
        """An outcome branch: on one claim earlier in its block, without claims or ticket
        comparisons inside; what it defines must not be read outside (`scan`)."""
        if len(claims) != 1 or not claims <= claimed:
            self.fail(
                s,
                "a branch on the outcome of a claim that is not the one earlier in its block",
            )
        inner = [t for key in ("then", "else") for t in stmts(s.get(key, ()))]
        for t in inner:
            if t.get("ev") == "gclaim" or any(
                ticket_cmps(e, self.aliases) for e in exprs(t)
            ):
                self.fail(t, "a claim or ticket comparison inside an outcome branch")
            if t.get("ev") in ("handoff_put", "rput"):
                self.fail(t, "a value put inside an outcome branch")
        defined = {t["var"] for t in inner if isinstance(t.get("var"), str)}
        self.escapes.append((defined, {id(t) for t in inner}))

    def block(self, block: list) -> None:
        """The outcome variables and branches of `block`, in order; nested blocks on their own
        (an outcome is visible only in the block that defines it)."""
        outcome: dict[str, str] = {}  # outcome variable -> its claim, defined so far
        claimed: set[str] = set()  # claim variables claimed and aliases copied, so far
        for s in block:
            if s.get("ev") == "gclaim":
                claimed.add(s["var"])
            op = s.get("op")
            if op == "let" and self.aliases.get(s["var"], s["var"]) != s["var"]:
                if _copied(s["expr"]) in claimed:
                    claimed.add(s["var"])
                continue
            e = s.get("expr") if op == "let" else s.get("cond") if op == "if" else None
            seen = set() if e is None else reads(e) & outcome.keys()
            claims = (set() if e is None else ticket_cmps(e, self.aliases)) | {
                outcome[v] for v in seen
            }
            for v in seen:
                self.allowed[v].add(id(s))
            if e is not None and not ticket_operands(e, self.aliases) <= claimed:
                self.fail(
                    s,
                    "a ticket comparison of a claim value not claimed or copied earlier in its block",
                )
            if claims and op == "let":
                if s["var"] in self.allowed or len(claims) > 1:
                    self.fail(s, "an outcome variable defined twice, or of two claims")
                outcome[s["var"]] = min(claims)
                self.allowed.setdefault(s["var"], set())
                self.cmp_ok.add(id(s))
            elif claims:
                self.branch(s, claims, claimed)
                self.cmp_ok.add(id(s))
                continue
            for key in BLOCKS:
                self.block(s.get(key, []))

    def scan(self) -> None:
        """Every read of an outcome variable is one `block` allowed, and so is every ticket
        comparison (an event holding one would depend on the outcome outside every branch);
        nothing an outcome branch defines is read outside it."""
        for t in stmts(self.role["body"]):
            if id(t) not in self.cmp_ok and any(
                ticket_cmps(e, self.aliases) for e in exprs(t)
            ):
                self.fail(
                    t, "a ticket comparison outside an outcome let or branch condition"
                )
            got = set().union(*(reads(e) for e in exprs(t)))
            for v in got & self.allowed.keys():
                if id(t) not in self.allowed[v]:
                    self.fail(
                        t,
                        f"outcome variable {v} read other than by a later let or if of its block",
                    )
            for defined, inside in self.escapes:
                if id(t) not in inside and got & defined:
                    self.fail(
                        t, "a variable an outcome branch defines is read outside it"
                    )


def _s2_role(role: dict, aliases: dict[str, str]) -> str | None:
    """Why S2 fails in `role`, else None."""
    s2 = _S2(role, aliases)
    s2.block(role["body"])
    s2.scan()
    return s2.why[0] if s2.why else None


def _s2(roles: list, aliases: dict[str, str]) -> str | None:
    """Why S2 fails, else None."""
    for r in roles:
        if (why := _s2_role(r, aliases)) is not None:
            return why
    return None


def private_bars(k: dict) -> list[tuple[int, int]]:
    """(role index, id) of the role-private named barriers: every named-barrier event on the
    id in the KIR is a `bar.sync` (no `all`) of that one role, with a constant count equal to
    the role's threads."""
    uses: dict[int, list] = {}
    for ri, r in enumerate(k["roles"]):
        for s in stmts(r["body"]):
            if s.get("ev") in ("named_bar", "nb_open", "nb_rep"):
                i = s.get("id")
                key = (
                    i.get("v")
                    if isinstance(i, dict) and i.get("e") == "const"
                    else None
                )
                uses.setdefault(key, []).append((ri, s))
    out = []
    for key, xs in uses.items():
        if key is None:
            continue
        ris = {ri for ri, _ in xs}
        if len(ris) != 1 or None in uses:
            continue
        (ri,) = ris
        threads = 32 * k["roles"][ri]["warps"]
        if all(
            s.get("ev") == "named_bar"
            and s.get("sync") is True
            and not s.get("all")
            and s.get("count") == {"e": "const", "w": 32, "v": threads}
            for _, s in xs
        ):
            out.append((ri, key))
    return sorted(out)


def analyze(k: dict) -> tuple[dict | None, str]:
    """(info, why): the certificate's static part when S1 and S2 hold, else None and why."""
    roles = k["roles"]
    aliases = _aliases(roles)
    if not aliases:
        return None, "the KIR claims nothing"
    why = _s1(roles, aliases) or _s2(roles, aliases)
    if why is not None:
        return None, why
    return {"aliases": sorted(aliases.items()), "private_bars": private_bars(k)}, ""
