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
# the fields of an event on another CTA of the cluster (a remote arrive or transaction bytes, a
# multicast): an outcome branch holding one is not local to its CTA
REMOTE = {"cta", "cta_mask", "ctas"}
# mbarrier events: in an outcome branch, another CTA may order its own events by them (a remote
# wait on this CTA's slot), so the branch is not local to its CTA either
MBARRIER = {"bar_init", "inval", "arrive", "commit_arrive", "expect_tx", "wait", "tma_load",
            "complete_tx"}  # fmt: skip
# takes of a tagged word: in an outcome branch, a take reads a store another CTA may make on
# another schedule (another branch's), so the CTA's events would depend on other CTAs' outcomes
TAKES = {"gwait", "gtake"}
# named-barrier events: in an outcome branch they order the CTA's roles there only when the
# branch runs, which can order another CTA's events through a remote arrive before and after
# it in a cluster (`sync_free`)
SYNC = {"named_bar", "nb_open", "nb_rep"}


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
    outcome branches. An outcome may also cross to another part of the role's split role (KIR
    change 17 `group`) through a relay channel only such parts get (`relays`: channel -> the
    roles that get it): the `rput` of an outcome reads it, and the getter's `rget` binds an
    outcome variable of the same claim, there as if the claim were (`chans`)."""

    def __init__(self, role: dict, aliases: dict[str, str], groups: dict[str, str],
                 relays: dict[str, set[str]], chans: dict[str, str]):  # fmt: skip
        self.role, self.aliases = role, aliases
        self.groups, self.relays, self.chans = groups, relays, chans
        self.found: dict[
            str, str
        ] = {}  # relay channel -> the claim whose outcome it carries
        self.remote = False  # an outcome branch holds an event on another CTA, an mbarrier event or a take
        self.sync = False  # an outcome branch holds a named-barrier event
        self.why: list[str] = []
        self.allowed: dict[str, set[int]] = {}  # outcome variable -> ids of its readers
        self.escapes: list[
            tuple[set[str], set[int]]
        ] = []  # (defined in a branch, its stmts)
        self.cmp_ok: set[int] = set()  # the statements a ticket comparison may sit in

    def fail(self, s: dict, what: str) -> None:
        self.why.append(f"{self.role['name']}: {what} at {s.get('loc')}")

    def part_relay(self, chan: str) -> bool:
        """Every role that gets relay channel `chan` is another part of this role's split role."""
        g = self.groups.get(self.role["name"], "")
        getters = self.relays.get(chan, set())
        return bool(g and getters) and all(
            self.groups.get(r, "") == g and r != self.role["name"] for r in getters
        )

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
        self.remote |= any(
            t.get("op") == "event"
            and (REMOTE & t.keys() or t.get("ev") in MBARRIER or t.get("ev") in TAKES)
            for t in inner
        )
        self.sync |= any(t.get("ev") in SYNC for t in inner)

    def relayed(self, s: dict, outcome: dict[str, str], claimed: set[str]) -> bool:
        """Whether the `rput` `s` relays an outcome (recorded in `found`); one to a role that
        is not another part of the split role, with an outcome in its slot, or comparing a
        value not claimed or copied earlier in its block, fails."""
        seen = reads(s.get("value")) & outcome.keys()
        claims = ticket_cmps(s.get("value"), self.aliases) | {outcome[v] for v in seen}
        if not claims:
            return False
        if not ticket_operands(s.get("value"), self.aliases) <= claimed:
            self.fail(
                s,
                "a ticket comparison of a claim value not claimed or copied earlier in its block",
            )
        if len(claims) > 1 or not self.part_relay(s.get("chan", "")):
            self.fail(
                s,
                "an outcome relayed to a role that is not another part of this split role",
            )
        if any(
            reads(s.get(f)) & outcome.keys() or ticket_cmps(s.get(f), self.aliases)
            for f in ("ord", "field")
        ):
            self.fail(s, "an outcome in a relay slot")
        self.cmp_ok.add(id(s))
        for v in seen:
            self.allowed[v].add(id(s))
        self.found[s["chan"]] = min(claims)
        return True

    def block(self, block: list) -> None:
        """The outcome variables and branches of `block`, in order; nested blocks on their own
        (an outcome is visible only in the block that defines it)."""
        outcome: dict[str, str] = {}  # outcome variable -> its claim, defined so far
        claimed: set[str] = set()  # claim variables claimed and aliases copied, so far
        for s in block:
            if s.get("ev") == "gclaim":
                claimed.add(s["var"])
            if s.get("ev") == "rget" and s.get("chan") in self.chans:
                c = self.chans[
                    s["chan"]
                ]  # a relayed outcome: bound here as at its claim
                if s["var"] in self.allowed:
                    self.fail(s, "an outcome variable defined twice, or of two claims")
                claimed.add(c)
                outcome[s["var"]] = c
                self.allowed.setdefault(s["var"], set())
                continue
            if s.get("ev") == "rput" and self.relayed(s, outcome, claimed):
                continue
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
                    t,
                    "a ticket comparison outside an outcome let, branch condition or relay",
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


def _s2(roles: list, aliases: dict[str, str]) -> tuple[str | None, bool, bool]:
    """(why S2 fails, else None; whether an outcome branch holds an event on another CTA, an
    mbarrier event or a take: `local` false, which the certificate of a P1 KIR needs true; whether one
    holds a named-barrier event: `sync_free` false, which a clustered P1 KIR needs true). The
    relay channels that carry outcomes are found in rounds (a relayed outcome may be relayed
    on), every role checked again with those found."""
    groups = {r["name"]: r.get("group", "") for r in roles}
    relays: dict[str, set[str]] = {}
    for r in roles:
        for s in stmts(r["body"]):
            if s.get("ev") == "rget":
                relays.setdefault(s["chan"], set()).add(r["name"])
    chans: dict[str, str] = {}
    for _ in range(len(roles) + 1):
        found: dict[str, str] = {}
        why, remote, sync = None, False, False
        for r in roles:
            s2 = _S2(r, aliases, groups, relays, chans)
            s2.block(r["body"])
            s2.scan()
            found.update(s2.found)
            remote |= s2.remote
            sync |= s2.sync
            why = why or (s2.why[0] if s2.why else None)
        if found == chans:
            return why, remote, sync
        chans = found
    return "relayed outcomes do not settle", remote, sync


def _bar_id(s: dict):
    i = s.get("id")
    return i.get("v") if isinstance(i, dict) and i.get("e") == "const" else None


def private_bars(k: dict) -> list[tuple[int, int]]:
    """(role index, id) of the named barriers private to one role, or to the parts of one split
    role (KIR change 17 `group`): every named-barrier event on the id in the KIR is a `bar.sync`
    (no `all`) of that role or those parts, with a constant count equal to the threads of the
    roles that use it; listed for each of them."""
    uses: dict[int | None, list] = {}
    for ri, r in enumerate(k["roles"]):
        for s in stmts(r["body"]):
            if s.get("ev") in ("named_bar", "nb_open", "nb_rep"):
                uses.setdefault(_bar_id(s), []).append((ri, s))
    if None in uses:
        return []
    out = []
    for key, xs in uses.items():
        ris = sorted({ri for ri, _ in xs})
        groups = {k["roles"][ri].get("group", "") for ri in ris}
        if len(ris) > 1 and (len(groups) != 1 or "" in groups):
            continue
        threads = sum(32 * k["roles"][ri]["warps"] for ri in ris)
        if all(
            s.get("ev") == "named_bar"
            and s.get("sync") is True
            and not s.get("all")
            and s.get("count") == {"e": "const", "w": 32, "v": threads}
            for _, s in xs
        ):
            out += [(ri, key) for ri in ris]
    return sorted(out)


def analyze(k: dict) -> tuple[dict | None, str]:
    """(info, why): the certificate's static part when S1 and S2 hold, else None and why."""
    roles = k["roles"]
    aliases = _aliases(roles)
    if not aliases:
        return None, "the KIR claims nothing"
    why = _s1(roles, aliases)
    why2, remote, sync = _s2(roles, aliases)
    if (why := why or why2) is not None:
        return None, why
    info = {
        "aliases": sorted(aliases.items()),
        "private_bars": private_bars(k),
        "local": not remote,
        "sync_free": not sync,
    }
    return info, ""
