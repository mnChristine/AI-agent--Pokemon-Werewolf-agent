"""Snake-draft pick scoring.

Each offered card gets

    score = my_fit(card) + DENIAL * their_fit(card)

* ``my_fit`` = standalone strength (stats + doubles roles + meta nudge)
  + how well it fits the roster we already have (shared weaknesses, resist
  holes it plugs, new STAB coverage, role diversity, speed-mode coherence)
  + how it matches up against what the opponent has drafted.
* ``their_fit`` is the same team-fit computed for the OPPONENT's roster:
  a card that would complete their team is worth taking away ("hate draft").

Only cards in ``state.legal_actions`` are considered, so the server's Item
Clause filter is respected automatically.
"""

from __future__ import annotations

from . import data
from .data import TYPES, norm
from .engine import matchup
from .model import Mon, build_mon

DENIAL = 0.25

# Roles a species usually brings when the card doesn't list its moves.
ROLE_HINTS: dict[str, set[str]] = {
    "incineroar": {"fakeout", "intimidate", "partingshot"}, "rillaboom": {"fakeout", "grassyglide"},
    "amoonguss": {"spore", "ragepowder"}, "tornadus": {"tailwind", "prankster"}, "whimsicott": {"tailwind", "prankster"},
    "indeedeef": {"followme", "trickroom"}, "farigiraf": {"trickroom"}, "hatterene": {"trickroom"},
    "cresselia": {"trickroom"}, "porygon2": {"trickroom"}, "dusclops": {"trickroom"}, "oranguru": {"trickroom"},
    "landorustherian": {"intimidate"}, "gyarados": {"intimidate"}, "arcanine": {"intimidate"},
    "arcaninehisui": {"intimidate"}, "salamence": {"intimidate"}, "hitmontop": {"fakeout", "intimidate"},
    "scrafty": {"fakeout", "intimidate"}, "grimmsnarl": {"prankster", "screens"}, "murkrow": {"tailwind", "prankster"},
    "pelipper": {"tailwind"}, "talonflame": {"tailwind"}, "kilowattrel": {"tailwind"}, "corviknight": {"tailwind"},
    "ogerponhearthflame": {"followme"}, "ogerponwellspring": {"followme"}, "ogerpon": {"followme"},
    "ogerponcornerstone": {"followme"}, "maushold": {"followme"}, "clefairy": {"followme"},
    "sinistcha": {"ragepowder", "trickroom"}, "kangaskhan": {"fakeout"}, "kangaskhanmega": {"fakeout"},
    "mienshao": {"fakeout"}, "weavile": {"fakeout"}, "ambipom": {"fakeout"}, "sableye": {"fakeout", "prankster"},
    "ironhands": {"fakeout"}, "smeargle": {"spore", "followme"}, "torkoal": {"sun"}, "ninetales": {"sun"},
    "politoed": {"rain"}, "tyranitar": {"sand"}, "ninetalesalola": {"veil"}, "dragonite": {"extremespeed"},
    "ursaluna": {"slowattacker"}, "ursalunabloodmoon": {"slowattacker"}, "kingambit": {"slowattacker"},
    "glimmora": {"spread"}, "chiyu": {"spread"}, "fluttermane": {"spread"},
}
ROLE_VALUE = {
    "fakeout": 12, "intimidate": 12, "tailwind": 11, "trickroom": 11, "followme": 10, "ragepowder": 10,
    "spore": 10, "prankster": 4, "partingshot": 3, "screens": 5, "veil": 5, "sun": 4, "rain": 4, "sand": 2,
    "spread": 6, "helpinghand": 3, "wideguard": 4, "priority": 3, "extremespeed": 4, "grassyglide": 4,
    "slowattacker": 0,
}


def roles_of(mon: Mon) -> set[str]:
    roles = set(ROLE_HINTS.get(mon.key, set()))
    ids = {m.id for m in mon.moves}
    for mid in ids:
        if mid in data.FAKE_OUT:
            roles.add("fakeout")
        if mid in data.TAILWIND:
            roles.add("tailwind")
        if mid in data.TRICK_ROOM:
            roles.add("trickroom")
        if mid in ("followme", "spotlight"):
            roles.add("followme")
        if mid == "ragepowder":
            roles.add("ragepowder")
        if mid in ("spore", "sleeppowder", "lovelykiss"):
            roles.add("spore")
        if mid in data.HELPING_HAND:
            roles.add("helpinghand")
        if mid in data.WIDE_GUARD:
            roles.add("wideguard")
        if mid in data.SCREENS:
            roles.add("screens")
        if data.PRIORITY.get(mid, 0) >= 1 and mid not in data.FAKE_OUT:
            roles.add("priority")
    for m in mon.moves:
        if m.id in data.SPREAD_FOES and m.type in mon.types:
            roles.add("spread")
    ab = mon.effective_ability()
    if ab == "intimidate":
        roles.add("intimidate")
    if ab == "prankster":
        roles.add("prankster")
    if ab in ("drought", "orichalcumpulse"):
        roles.add("sun")
    if ab in ("drizzle",):
        roles.add("rain")
    if mon.base.get("spe", 80) <= 55 and max(mon.base.get("atk", 0), mon.base.get("spa", 0)) >= 115:
        roles.add("slowattacker")
    return roles


def standalone(mon: Mon) -> float:
    b = mon.base
    offense = max(b.get("atk", 80), b.get("spa", 80))
    bulk = b.get("hp", 80) * (b.get("def", 80) + b.get("spd", 80)) / 2 / 100  # ~40 (frail) .. 140 (tank)
    spe = b.get("spe", 80)
    power = 0.45 * offense + 0.30 * bulk + 0.22 * spe
    if not mon.known:
        power *= 0.9  # we know little about it: be a bit careful
    role_score = sum(ROLE_VALUE.get(r, 0) for r in roles_of(mon))
    return power + role_score + data.META_BONUS.get(mon.key, 0)


def weak_to(mon: Mon, attack_type: str) -> bool:
    return data.effectiveness(attack_type, mon.types, mon.effective_ability()) > 1


def resists(mon: Mon, attack_type: str) -> bool:
    return data.effectiveness(attack_type, mon.types, mon.effective_ability()) < 1


def team_fit(card: Mon, team: list[Mon], opponents: list[Mon]) -> float:
    score = 0.0
    if team:
        # Defensive balance.
        for t in TYPES:
            weak_now = sum(weak_to(m, t) for m in team)
            if weak_to(card, t):
                score -= 3 + 5 * max(0, weak_now - 1)  # stacking a weakness gets expensive fast
            elif resists(card, t) and weak_now >= 2:
                score += 4
        # Offensive coverage: new STAB types.
        team_stabs = {t for m in team for t in m.types}
        score += 3 * len(set(card.types) - team_stabs)
        # Role diversity: a second Fake Out user is worth much less than the first.
        have = set().union(*(roles_of(m) for m in team))
        for r in roles_of(card):
            if r in have:
                score -= 0.6 * ROLE_VALUE.get(r, 0)
        # Speed-mode coherence.
        team_tr = "trickroom" in have
        if team_tr and card.base.get("spe", 80) <= 60:
            score += 7
        if "trickroom" in roles_of(card) and sum(m.base.get("spe", 80) <= 60 for m in team) >= 2:
            score += 8
        if "tailwind" in have and 80 <= card.base.get("spe", 80) <= 105:
            score += 3
        # Physical / special balance.
        phys = sum(m.physical for m in team)
        if card.physical and phys == len(team) and len(team) >= 3:
            score -= 3
        if not card.physical and phys == len(team) and len(team) >= 3:
            score += 3
    if opponents:
        score += 0.20 * matchup(card, opponents)
    return score


def coverage(team: list[Mon], opponents: list[Mon]) -> float:
    """Matchup-matrix "assignment" value: for each opponent Pokémon, how good
    is our BEST answer to it?  sum_j max_i M[i][j], with M = matchup()/100
    clipped to [-1, 1]. Rewards owning a dedicated counter to every threat
    (Tian Ji's horse-racing idea) instead of one generally strong Pokémon."""
    if not team or not opponents:
        return 0.0
    total = 0.0
    for f in opponents:
        total += max(max(-1.0, min(1.0, matchup(m, [f]) / 100)) for m in team)
    return total


SYNERGY_RULES = [
    # (condition on the card, condition on the team, bonus)
    (lambda c: c.effective_ability() in ("drought", "orichalcumpulse"),
     lambda t: any("fire" in m.types or m.effective_ability() in ("chlorophyll", "solarpower") for m in t), 6),
    (lambda c: c.effective_ability() == "drizzle",
     lambda t: any("water" in m.types or m.effective_ability() == "swiftswim" for m in t), 6),
    (lambda c: "fire" in c.types or c.effective_ability() in ("chlorophyll", "solarpower"),
     lambda t: any(m.effective_ability() in ("drought", "orichalcumpulse") for m in t), 5),
    (lambda c: "water" in c.types or c.effective_ability() == "swiftswim",
     lambda t: any(m.effective_ability() == "drizzle" for m in t), 5),
    (lambda c: c.key in ("indeedeef", "indeedee"),
     lambda t: any(m.has_move({"expandingforce"}) or "trickroom" in roles_of(m) for m in t), 5),
    (lambda c: c.has_move({"earthquake", "bulldoze", "discharge", "surf", "lavaplume", "sludgewave"}),
     lambda t: sum(1 for m in t if not m.grounded()) >= 1, 3),
    (lambda c: not c.grounded() or c.effective_ability() in ("levitate",),
     lambda t: any(m.has_move({"earthquake", "bulldoze"}) for m in t), 3),
]


def synergy(card: Mon, team: list[Mon]) -> float:
    return sum(b for cond_c, cond_t, b in SYNERGY_RULES if team and cond_c(card) and cond_t(team))


def pick_scores(offered: dict[str, dict], my_cards: list[dict], opp_cards: list[dict], *,
                matchup_matrix: bool = False, log=None) -> dict[str, float]:
    """offered: action_id -> card dict ({card_id, species, ...})."""
    mine = [build_mon(c, log=log) for c in my_cards]
    theirs = [build_mon(c, foe=True, log=log) for c in opp_cards]
    cov_mine = coverage(mine, theirs) if matchup_matrix else 0.0
    cov_theirs = coverage(theirs, mine) if matchup_matrix else 0.0
    scores: dict[str, float] = {}
    for action_id, card in offered.items():
        mon = build_mon(card, log=log)
        base = standalone(mon)
        my_fit = base + team_fit(mon, mine, theirs)
        their_fit = base + team_fit(mon, theirs, mine)
        if matchup_matrix:
            my_fit += 12 * (coverage(mine + [mon], theirs) - cov_mine) + synergy(mon, mine)
            their_fit += 12 * (coverage(theirs + [mon], mine) - cov_theirs) + synergy(mon, theirs)
        scores[action_id] = my_fit + DENIAL * their_fit
    return scores
