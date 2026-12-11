"""Team Preview: choose 4 of 6 and 2 leads by exhaustive search.

C(6,4) x C(4,2) = 15 x 6 = 90 line-ups, each scored by

    lineup = sum of each member's matchup vs the opponent's Pokémon
           + coverage  (for every foe, our best answer to it — the matchup-matrix "assignment" idea)
           + safety    (for every foe, someone on our side that takes it well)
           + roles     (speed control, Fake Out, Intimidate, redirection; diminishing)
           - stacked weaknesses among the four
    leads  = lead-specific roles + the pair's offence vs the foe's likely leads
           + pair synergy - shared weaknesses
    total  = lineup + LEAD_WEIGHT * leads

Robust mode (Agent D+): the opponent also brings only 4. We enumerate THEIR
15 possible fours, score each from their side, turn the scores into a
softmax distribution, and evaluate our line-up as

    0.7 * E_{their four}[score]  +  0.3 * min over their likely fours [score]

so the choice holds up against several opponent plans, not just one.
Their likely leads (best lead pair of each likely four) are used for our
lead evaluation.

If the opponent's roster is unknown we score against a neutral field (our
own six stand in).
"""

from __future__ import annotations

import itertools
import math

from . import data
from .data import TYPES
from .draft import roles_of, weak_to
from .engine import best_damage
from .model import Mon

LEAD_WEIGHT = 0.8
OPP_TEMP = 10.0
OPP_TOP = 6


class _DamageCache:
    def __init__(self) -> None:
        self.c: dict[tuple[int, int], float] = {}

    def __call__(self, a: Mon, b: Mon) -> float:
        k = (id(a), id(b))
        if k not in self.c:
            self.c[k] = best_damage(a, b)
        return self.c[k]


def _matchup(bd, me: Mon, foes: list[Mon]) -> float:
    if not foes:
        return 0.0
    off = sum(min(bd(me, f), 1.0) for f in foes) / len(foes)
    dan = sum(min(bd(f, me), 1.0) for f in foes) / len(foes)
    return 100 * (off - dan)


def _lineup_score(bd, four: list[Mon], foes: list[Mon]) -> float:
    s = sum(_matchup(bd, m, foes) for m in four) / 2
    for f in foes:
        s += 25 * min(1.0, max(bd(m, f) for m in four))  # can we hit it hard?
        s -= 15 * min(1.0, min(bd(f, m) for m in four))  # does someone take it well?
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
    if roles.get("trickroom"):
        slow = sum(m.base.get("spe", 80) <= 65 for m in four)
        s += 5 * slow - 4 * (len(four) - slow)
    return s


def _lead_score(bd, a: Mon, b: Mon, foes: list[Mon]) -> float:
    s = 0.0
    ra, rb = roles_of(a), roles_of(b)
    for r in (ra | rb):
        s += {"fakeout": 12, "intimidate": 8, "tailwind": 10, "trickroom": 9, "followme": 7, "ragepowder": 7,
              "spore": 6, "spread": 6, "prankster": 3}.get(r, 0)
    if "fakeout" in ra and "fakeout" in rb:
        s -= 6
    s += 0.5 * (_matchup(bd, a, foes) + _matchup(bd, b, foes))
    for x, y, rx in ((a, b, ra), (b, a, rb)):
        if "trickroom" in rx and y.base.get("spe", 80) <= 65:
            s += 10
        if "tailwind" in rx and y.base.get("spe", 80) >= 80:
            s += 6
        if ("followme" in rx or "ragepowder" in rx or "fakeout" in rx) and \
                max(y.base.get("atk", 0), y.base.get("spa", 0)) >= 115:
            s += 5
    for t in TYPES:
        if weak_to(a, t) and weak_to(b, t):
            s -= 6
    for x, y in ((a, b), (b, a)):
        for m in x.moves:
            if m.id in data.SPREAD_ALL and m.type:
                eff = data.effectiveness(m.type, y.types, y.effective_ability())
                s += 4 if eff == 0 else -4
    return s


def predict_opponent_fours(bd, foes: list[Mon], mine: list[Mon], bring: int = 4) -> list[tuple[float, list[Mon], list[Mon]]]:
    """[(probability, their four, their likely lead pair)] for the most likely opponent plans."""
    if len(foes) <= bring:
        lead = max(itertools.combinations(foes, min(2, len(foes))),
                   key=lambda p: _lead_score(bd, p[0], p[1], mine) if len(p) == 2 else 0.0)
        return [(1.0, list(foes), list(lead))]
    plans = []
    for four in itertools.combinations(foes, bring):
        score = _lineup_score(bd, list(four), mine)
        lead = max(itertools.combinations(four, 2), key=lambda p: _lead_score(bd, p[0], p[1], mine))
        plans.append((score, list(four), list(lead)))
    mx = max(p[0] for p in plans)
    weights = [math.exp((p[0] - mx) / OPP_TEMP) for p in plans]
    z = sum(weights)
    out = sorted(((w / z, f, l) for w, (_, f, l) in zip(weights, plans)), key=lambda x: x[0], reverse=True)[:OPP_TOP]
    z2 = sum(p for p, _, _ in out)
    return [(p / z2, f, l) for p, f, l in out]


def choose_lineup(roster: list[str], mons: dict[str, Mon], foes: list[Mon], bring: int = 4, leads: int = 2,
                  robust: bool = False):
    """Return (bring list, lead list, best score, top alternatives) using the
    roster's own species strings so the server accepts them verbatim."""
    roster = list(dict.fromkeys(roster))
    bd = _DamageCache()
    field_foes = foes or [mons[s] for s in roster]
    plans = predict_opponent_fours(bd, field_foes, [mons[s] for s in roster], bring) if (robust and foes) else None
    results = []
    for four in itertools.combinations(roster, bring):
        four_mons = [mons[s] for s in four]
        if plans:
            per_plan = [_lineup_score(bd, four_mons, f) for _, f, _ in plans]
            base = 0.7 * sum(p * v for (p, _, _), v in zip(plans, per_plan)) + 0.3 * min(per_plan)
        else:
            base = _lineup_score(bd, four_mons, field_foes)
        for pair in itertools.combinations(four, leads):
            if leads != 2:
                lead = 0.0
            elif plans:
                lead = sum(p * _lead_score(bd, mons[pair[0]], mons[pair[1]], l) for p, _, l in plans)
            else:
                lead = _lead_score(bd, mons[pair[0]], mons[pair[1]], field_foes)
            results.append((base + LEAD_WEIGHT * lead, list(four), list(pair)))
    results.sort(key=lambda r: r[0], reverse=True)
    score, four, pair = results[0]
    ordered = list(pair) + [s for s in four if s not in pair]
    return ordered, list(pair), score, results[:5]
