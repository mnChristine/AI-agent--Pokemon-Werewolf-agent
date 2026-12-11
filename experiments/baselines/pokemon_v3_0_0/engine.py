"""Damage, speed and threat estimates.

All numbers are *expected fraction of the defender's max HP* (0.0 - 1.0+).
They are rough on purpose: the goal is to rank options, not to match a
damage calculator to the last HP point.
"""

from __future__ import annotations

from dataclasses import dataclass

from . import data
from .data import norm
from .model import Mon, Move

RANDOM_AVG = 0.925  # average of the 0.85-1.00 damage roll
LEVEL = 50  # VGC battles are level 50 (verified on the live server: every card has level 50)
TYPE_ITEMS = {
    "charcoal": "fire", "mysticwater": "water", "magnet": "electric", "miracleseed": "grass", "nevermeltice": "ice",
    "blackbelt": "fighting", "poisonbarb": "poison", "softsand": "ground", "sharpbeak": "flying",
    "twistedspoon": "psychic", "silverpowder": "bug", "hardstone": "rock", "spelltag": "ghost",
    "dragonfang": "dragon", "blackglasses": "dark", "metalcoat": "steel", "fairyfeather": "fairy",
    "silkscarf": "normal",
}


@dataclass
class Field:
    weather: str = ""  # sun / rain / sand / snow
    terrain: str = ""  # grassy / electric / psychic / misty
    trick_room: bool = False
    my_tailwind: bool = False
    opp_tailwind: bool = False


def _weather(field: Field) -> str:
    w = norm(field.weather)
    if "sun" in w or "drought" in w or "harsh" in w:
        return "sun"
    if "rain" in w:
        return "rain"
    if "sand" in w:
        return "sand"
    if "snow" in w or "hail" in w:
        return "snow"
    return ""


def _weight(mon: Mon) -> float | None:
    entry = data.dex_lookup(mon.species)
    w = entry.get("weightkg") if entry else None
    return float(w) if isinstance(w, (int, float)) and w > 0 else None


def variable_power(attacker: Mon, move: Move, defender: Mon | None) -> float | None:
    """Mechanics of the common variable-power moves (Showdown implements these in
    basePowerCallback). Inputs are real data (weights from the snapshot, HP,
    speed, boosts); returns None when the rule needs information we don't have."""
    mid = move.id
    if mid in ("lowkick", "grassknot") and defender is not None:
        w = _weight(defender)
        if w is None:
            return None
        return 20 if w < 10 else 40 if w < 25 else 60 if w < 50 else 80 if w < 100 else 100 if w < 200 else 120
    if mid in ("heavyslam", "heatcrash") and defender is not None:
        wa, wd = _weight(attacker), _weight(defender)
        if not wa or not wd:
            return None
        r = wa / wd
        return 120 if r >= 5 else 100 if r >= 4 else 80 if r >= 3 else 60 if r >= 2 else 40
    if mid in ("eruption", "waterspout", "dragonenergy"):
        return max(1.0, 150 * max(attacker.hp, 0.0))
    if mid in ("hardpress",) and defender is not None:
        return max(1.0, 100 * defender.hp)
    if mid in ("storedpower", "powertrip"):
        return 20 + 20 * sum(v for v in attacker.boosts.values() if v > 0)
    if mid == "gyroball" and defender is not None:
        return min(150, 25 * defender.stat("spe") / max(attacker.stat("spe"), 1) + 1)
    if mid == "electroball" and defender is not None:
        r = attacker.stat("spe") / max(defender.stat("spe"), 1)
        return 150 if r >= 4 else 120 if r >= 3 else 80 if r >= 2 else 60 if r >= 1 else 40
    if mid == "acrobatics":
        return 110 if not attacker.item else 55
    if mid == "hex" and defender is not None and defender.status:
        return 130
    return None


def move_power(attacker: Mon, move: Move, defender: Mon | None = None) -> float:
    """Expected total base power (all hits). Server / snapshot power first, then the
    move's real mechanics; an unknown variable-power move keeps its listed power."""
    bp = float(move.base_power or 0)
    if move.id in data.VARIABLE_POWER:
        vp = variable_power(attacker, move, defender)
        if vp is not None:
            bp = vp
        elif bp <= 1:
            bp = 60.0  # conservative estimate (priority 4); the move is logged as uncertain by model.read_move
    if move.id == "facade" and attacker.status in ("brn", "par", "psn", "tox"):
        bp *= 2
    if move.id in data.TRIPLE_POWER:
        p = min(move.accuracy, 100) / 100 if move.accuracy else 1.0
        return float(sum(pw * p ** i for i, pw in enumerate(data.TRIPLE_POWER[move.id])))
    return bp * data.MULTI_HIT.get(move.id, 1.0)


_CACHE: dict = {}
_CACHE_LIMIT = 300_000


def reset_cache() -> None:
    """Called at the start of every decision (cached values depend only on the inputs in the key)."""
    _CACHE.clear()


def _sig(m: Mon) -> tuple:
    return (m.species, m.ability, m.item, m.status, round(m.hp, 2), tuple(sorted(m.boosts.items())),
            tuple(m.types), id(m.base), id(m.actual))


def _fsig(f: Field) -> tuple:
    return (f.weather, f.terrain)


def damage(attacker: Mon, move: Move, defender: Mon, field: Field | None = None, *, spread: bool = False) -> float:
    """Expected damage as a fraction of the defender's MAX HP (memoised per decision)."""
    field = field or Field()
    key = ("d", _sig(attacker), move.id, move.type, move.category, move.base_power, _sig(defender), _fsig(field), spread)
    hit = _CACHE.get(key)
    if hit is not None:
        return hit
    value = _damage(attacker, move, defender, field, spread)
    if len(_CACHE) > _CACHE_LIMIT:
        _CACHE.clear()
    _CACHE[key] = value
    return value


def _damage(attacker: Mon, move: Move, defender: Mon, field: Field, spread: bool) -> float:
    if not move.is_damaging:
        return 0.0
    eff = data.effectiveness(move.type, defender.types, defender.effective_ability())
    if move.type == "ground" and not defender.grounded() and move.id != "thousandarrows":
        eff = 0.0
    if eff == 0:
        return 0.0
    if move.id in data.FIXED_DAMAGE:  # damage = user's level (Seismic Toss, Night Shade)
        return LEVEL / defender.stat("hp")
    if move.id in data.HALF_HP:
        return 0.5 * defender.hp

    bp = move_power(attacker, move, defender)
    physical = move.category == "physical"
    # Unaware (mechanics): the holder ignores the other side's stat stages.
    ignore_atk_stages = defender.effective_ability() == "unaware"
    ignore_def_stages = attacker.effective_ability() == "unaware"
    if move.id == "bodypress":
        atk = attacker.stat("def", ignore_stages=ignore_atk_stages)
    elif move.id == "foulplay":
        atk = defender.stat("atk")
    else:
        atk = attacker.stat("atk" if physical else "spa", ignore_stages=ignore_atk_stages)
    if move.id in ("psyshock", "psystrike", "secretsword"):
        dfn = defender.stat("def", ignore_stages=ignore_def_stages)
    else:
        dfn = defender.stat("def" if physical else "spd", ignore_stages=ignore_def_stages)

    ability = attacker.effective_ability()
    if physical and ability in ("hugepower", "purepower"):
        atk *= 2
    item = norm(attacker.item)
    if item == "choiceband" and physical or item == "choicespecs" and not physical:
        atk *= 1.5
    if norm(defender.item) == "assaultvest" and not physical:
        dfn *= 1.5

    base = (22 * bp * atk / max(dfn, 1)) / 50 + 2
    mod = RANDOM_AVG * eff
    if spread:
        mod *= 0.75
    if move.type in attacker.types:
        mod *= 2.0 if ability == "adaptability" else 1.5
    w = _weather(field)
    if w == "sun":
        mod *= 1.5 if move.type == "fire" else (0.5 if move.type == "water" and move.id != "hydrosteam" else 1)
        if move.id == "hydrosteam":
            mod *= 1.5
    elif w == "rain":
        mod *= 1.5 if move.type == "water" else (0.5 if move.type == "fire" else 1)
    t = norm(field.terrain)
    if attacker.grounded() and ((t.startswith("grassy") and move.type == "grass")
                                or (t.startswith("electric") and move.type == "electric")
                                or (t.startswith("psychic") and move.type == "psychic")):
        mod *= 1.3
    if t.startswith("misty") and move.type == "dragon" and defender.grounded():
        mod *= 0.5
    if physical and attacker.status == "brn" and ability != "guts" and move.id != "facade":
        mod *= 0.5
    if move.id in data.ALWAYS_CRIT:
        mod *= 1.5
    if item == "lifeorb":
        mod *= 1.3
    elif item == "expertbelt" and eff > 1:
        mod *= 1.2
    elif TYPE_ITEMS.get(item) == move.type:
        mod *= 1.2
    d_ability = defender.effective_ability()
    if d_ability in ("multiscale", "shadowshield") and defender.hp >= 0.99:
        mod *= 0.5
    if d_ability in ("filter", "solidrock", "prismarmor") and eff > 1:
        mod *= 0.75
    if d_ability == "thickfat" and move.type in ("fire", "ice"):
        mod *= 0.5
    if d_ability == "furcoat" and physical:
        mod *= 0.5
    if move.id in data.RECHARGE_OR_CHARGE and not (move.id in ("solarbeam", "solarblade") and w == "sun") \
            and not (move.id == "electroshot" and w == "rain"):
        mod *= 0.55  # two turns of tempo for one hit
    return base * mod / defender.stat("hp")


def generic_moves(mon: Mon) -> list[Move]:
    """Moves to assume for a Pokémon whose moveset we don't know: a STAB
    attack per type on its better attacking side, plus a neutral filler."""
    cat = "physical" if mon.physical else "special"
    moves = [Move(f"stab_{t}", t, cat, 90, 100) for t in mon.types] or [Move("filler", "normal", cat, 80, 100)]
    moves.append(Move("coverage", "", cat, 70, 100))  # typeless -> neutral
    return moves


def attack_moves(mon: Mon) -> list[Move]:
    known = [m for m in mon.moves if m.is_damaging]
    return known or generic_moves(mon)


def best_damage(attacker: Mon, defender: Mon, field: Field | None = None) -> float:
    key = ("b", _sig(attacker), tuple(m.id for m in attacker.moves), _sig(defender), _fsig(field or Field()))
    hit = _CACHE.get(key)
    if hit is not None:
        return hit
    best = 0.0
    for m in attack_moves(attacker):
        spread = m.id in data.SPREAD_FOES or m.id in data.SPREAD_ALL
        best = max(best, damage(attacker, m, defender, field, spread=spread) * min(m.accuracy, 100) / 100)
    _CACHE[key] = best
    return best


def speed(mon: Mon, *, tailwind: bool = False) -> float:
    s = mon.stat("spe")
    if tailwind:
        s *= 2
    if mon.status == "par":
        s *= 0.5
    if norm(mon.item) == "choicescarf":
        s *= 1.5
    return s


def moves_first(me: Mon, foe: Mon, field: Field, my_priority: int = 0, foe_priority: int = 0) -> bool:
    if my_priority != foe_priority:
        return my_priority > foe_priority
    a = speed(me, tailwind=field.my_tailwind)
    b = speed(foe, tailwind=field.opp_tailwind)
    return a < b if field.trick_room else a > b


def matchup(me: Mon, foes: list[Mon], field: Field | None = None) -> float:
    """Offence minus danger, in %HP units, versus a group of foes."""
    if not foes:
        return 0.0
    off = sum(min(best_damage(me, f, field), 1.0) for f in foes) / len(foes)
    dan = sum(min(best_damage(f, me, field), 1.0) for f in foes) / len(foes)
    return 100 * (off - dan)
