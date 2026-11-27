"""Team Preview: choose 4 of 6 and 2 leads by exhaustive search.

C(6,4) x C(4,2) = 15 x 6 = 90 line-ups, each scored by

    lineup = sum of each member's matchup vs the opponent's six
           + coverage  (for every foe, our best answer to it)
           + safety    (for every foe, someone on our side that takes it well)
           + roles     (speed control, Fake Out, Intimidate, redirection; diminishing)
           - stacked weaknesses among the four
    leads  = lead-specific roles + the pair's offence vs the foe's likely leads
           + pair synergy (Fake Out + attacker/setter, TR setter + slow hitter,
             Tailwind + fast hitter, redirect + setter) - shared weaknesses
    total  = lineup + LEAD_WEIGHT * leads

If the opponent's roster is unknown we score against a neutral field
(our own species list stands in), so the choice still favours a balanced,
role-complete four.
"""

from __future__ import annotations

import itertools

from . import data
from .data import TYPES
from .draft import roles_of, weak_to
from .engine import best_damage, matchup
from .model import Mon

LEAD_WEIGHT = 0.8


def _lineup_score(four: list[Mon], foes: list[Mon]) -> float:
    s = sum(matchup(m, foes) for m in four) / 2
    for f in foes:
        s += 25 * min(1.0, max(best_damage(m, f) for m in four))  # can we hit it hard?
        s -= 15 * min(1.0, min(best_damage(f, m) for m in four))  # does someone take it well?
    roles: dict[str, int] = {}
    for m in four:
        for r in roles_of(m):
            roles[r] = roles.get(r, 0) + 1
    for r, n in roles.items():
        v = {"tailwind": 10, "trickroom": 10, "fakeout": 9, "intimidate": 8, "followme": 7, "ragepowder": 7,
             "spore": 7, "spread": 4, "priority": 3, "helpinghand": 2}.get(r, 1)
        s += v * (1 + 0.3 * (n - 1))  # diminishing returns
    for t in TYPES:
        weak = sum(weak_to(m, t) for m in four)
        if weak >= 3:
            s -= 12 * (weak - 2)
    # A Trick Room four wants slow hitters; a fast four doesn't want Trick Room.
    if roles.get("trickroom"):
        slow = sum(m.base.get("spe", 80) <= 65 for m in four)
        s += 5 * slow - 4 * (len(four) - slow)
    return s


def _lead_score(a: Mon, b: Mon, foes: list[Mon]) -> float:
    s = 0.0
    ra, rb = roles_of(a), roles_of(b)
    for r in (ra | rb):
        s += {"fakeout": 12, "intimidate": 8, "tailwind": 10, "trickroom": 9, "followme": 7, "ragepowder": 7,
              "spore": 6, "spread": 6, "prankster": 3}.get(r, 0)
    if "fakeout" in ra and "fakeout" in rb:
        s -= 6
    s += 0.5 * (matchup(a, foes) + matchup(b, foes))
    for x, y, rx in ((a, b, ra), (b, a, rb)):
        if "trickroom" in rx and y.base.get("spe", 80) <= 65:
            s += 10
        if "tailwind" in rx and y.base.get("spe", 80) >= 80:
            s += 6
        if ("followme" in rx or "ragepowder" in rx or "fakeout" in rx) and max(y.base.get("atk", 0), y.base.get("spa", 0)) >= 115:
            s += 5
    for t in TYPES:
        if weak_to(a, t) and weak_to(b, t):
            s -= 6
    # Earthquake/Discharge-style spread users want an ally that's immune.
    for x, y in ((a, b), (b, a)):
        for m in x.moves:
            if m.id in data.SPREAD_ALL and m.type:
                eff = data.effectiveness(m.type, y.types, y.effective_ability())
                s += 4 if eff == 0 else -4
    return s


def choose_lineup(roster: list[str], mons: dict[str, Mon], foes: list[Mon], bring: int = 4, leads: int = 2):
    """Return (bring list, lead list, best score, top alternatives) using the
    roster's own species strings so the server accepts them verbatim."""
    roster = list(dict.fromkeys(roster))
    field_foes = foes or [mons[s] for s in roster]
    results = []
    for four in itertools.combinations(roster, bring):
        four_mons = [mons[s] for s in four]
        base = _lineup_score(four_mons, field_foes)
        for pair in itertools.combinations(four, leads):
            lead = _lead_score(mons[pair[0]], mons[pair[1]], field_foes) if leads == 2 else 0.0
            results.append((base + LEAD_WEIGHT * lead, list(four), list(pair)))
    results.sort(key=lambda r: r[0], reverse=True)
    score, four, pair = results[0]
    # Server convention: leads first in the bring order is harmless and readable.
    ordered = list(pair) + [s for s in four if s not in pair]
    return ordered, list(pair), score, results[:5]
