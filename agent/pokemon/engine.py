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
    # Ruin abilities active on the field: ((ability, holder species id), ...). Each lowers one
    # stat of every OTHER Pokemon on the field by 25 %.
    ruin: tuple = ()
    my_screens: frozenset = frozenset()  # reflect / lightscreen / auroraveil on our side
    opp_screens: frozenset = frozenset()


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


def held_item(mon: Mon) -> str:
    """The item the Pokemon still holds ('' once used up or knocked off)."""
    return "" if mon.item_consumed else norm(mon.item)


def _hits(attacker: Mon, move: Move) -> float:
    hits = data.MULTI_HIT.get(move.id, 1.0)
    raw = (data.MOVES.get(move.id) or {}).get("raw") or {}
    if held_item(attacker) == "loadeddice" and raw.get("multihit") == [2, 5]:
        hits = data.LOADED_DICE_HITS
    return hits


def move_type(attacker: Mon, move: Move) -> str:
    """Type after -ate abilities (Pixilate: Normal moves become Fairy)."""
    ate = data.ATE_ABILITIES.get(attacker.effective_ability())
    return ate if ate and move.type == "normal" else move.type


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
    if move.id == "knockoff" and defender is not None and held_item(defender) and not (
            held_item(defender) == "boosterenergy"
            and defender.effective_ability() in ("protosynthesis", "quarkdrive")):
        bp *= 1.5  # x1.5 while the target holds a removable item (Booster Energy on a Paradox is not)
    if move.type == "normal" and attacker.effective_ability() in data.ATE_ABILITIES:
        bp *= 1.2
    if move.id in data.TRIPLE_POWER:
        p = min(move.accuracy, 100) / 100 if move.accuracy else 1.0
        return float(sum(pw * p ** i for i, pw in enumerate(data.TRIPLE_POWER[move.id])))
    return bp * _hits(attacker, move)


_CACHE: dict = {}
_CACHE_LIMIT = 300_000


def reset_cache() -> None:
    """Called at the start of every decision (cached values depend only on the inputs in the key)."""
    _CACHE.clear()


def _sig(m: Mon) -> tuple:
    return (m.species, m.ability, m.item, m.status, round(m.hp, 2), tuple(sorted(m.boosts.items())),
            tuple(m.types), id(m.base), id(m.actual), m.side, m.boost_stat, m.item_consumed, m.allies_fainted)


def _fsig(f: Field) -> tuple:
    return (f.weather, f.terrain, f.ruin, f.my_screens, f.opp_screens)


def paradox_stat(mon: Mon, field: Field | None) -> str:
    """Stat boosted by Protosynthesis / Quark Drive, or ''. The server log names the stat
    once it activates ('-start|...|quarkdrivespe'); before that it activates from Booster
    Energy or from sun / Electric Terrain and boosts the highest stat (Showdown rule)."""
    ab = mon.effective_ability()
    if ab not in ("protosynthesis", "quarkdrive"):
        return ""
    if mon.boost_stat:
        return mon.boost_stat
    f = field or Field()
    active = held_item(mon) == "boosterenergy" or (
        ab == "protosynthesis" and _weather(f) == "sun") or (
        ab == "quarkdrive" and norm(f.terrain).startswith("electric"))
    if not active:
        return ""
    return max(("atk", "def", "spa", "spd", "spe"), key=lambda k: mon.stat(k))


def _ruin(field: Field, stat: str, holder: Mon) -> float:
    """x0.75 when a Ruin ability lowering ``stat`` is active on a Pokemon other than ``holder``."""
    for ability, owner in field.ruin:
        if data.RUIN_ABILITIES.get(ability) == stat and owner != holder.key:
            return 0.75
    return 1.0


def _screens(defender: Mon, field: Field) -> frozenset:
    if defender.side == "me":
        return field.my_screens
    if defender.side == "foe":
        return field.opp_screens
    return frozenset()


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
    mtype = move_type(attacker, move)
    eff = data.effectiveness(mtype, defender.types, defender.effective_ability())
    if mtype == "ground" and not defender.grounded() and move.id != "thousandarrows":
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
        off_stat, atk = "def", attacker.stat("def", ignore_stages=ignore_atk_stages)
    elif move.id == "foulplay":
        off_stat, atk = "atk", defender.stat("atk")
    else:
        off_stat = "atk" if physical else "spa"
        atk = attacker.stat(off_stat, ignore_stages=ignore_atk_stages)
    def_stat = "def" if (physical or move.id in ("psyshock", "psystrike", "secretsword")) else "spd"
    dfn = defender.stat(def_stat, ignore_stages=ignore_def_stages or move.id in ("sacredsword", "darkestlariat"))

    ability = attacker.effective_ability()
    d_ability = defender.effective_ability()
    item = held_item(attacker)
    d_item = held_item(defender)
    w = _weather(field)
    t = norm(field.terrain)
    # --- attacking stat modifiers
    if physical and ability in ("hugepower", "purepower"):
        atk *= 2
    if physical and ability == "guts" and attacker.status:
        atk *= 1.5
    if item == "choiceband" and physical or item == "choicespecs" and not physical:
        atk *= 1.5
    if paradox_stat(attacker, field) == off_stat:
        atk *= 1.3
    if (ability == "orichalcumpulse" and off_stat == "atk" and w == "sun") or (
            ability == "hadronengine" and off_stat == "spa" and t.startswith("electric")):
        atk *= 5461 / 4096
    if ability == "supremeoverlord" and attacker.allies_fainted:
        atk *= 1 + 0.1 * min(5, attacker.allies_fainted)
    if move.id != "foulplay":
        atk *= _ruin(field, off_stat, attacker)
    # --- defending stat modifiers
    if d_item == "assaultvest" and def_stat == "spd":
        dfn *= 1.5
    if d_item == "eviolite" and data.is_nfe(defender.species):
        dfn *= 1.5
    if paradox_stat(defender, field) == def_stat:
        dfn *= 1.3
    if w == "sand" and def_stat == "spd" and "rock" in defender.types:
        dfn *= 1.5
    if w == "snow" and def_stat == "def" and "ice" in defender.types:
        dfn *= 1.5
    if d_item == "electricseed" and def_stat == "def" and t.startswith("electric"):
        dfn *= 1.5  # the seed is eaten on entry and gives +1 Def (afterwards the server's boost shows it)
    dfn *= _ruin(field, def_stat, defender)

    base = (22 * bp * atk / max(dfn, 1)) / 50 + 2
    mod = RANDOM_AVG * eff
    if spread:
        mod *= 0.75
    if mtype in attacker.types:
        mod *= 2.0 if ability == "adaptability" else 1.5
    if w == "sun":
        mod *= 1.5 if mtype == "fire" else (0.5 if mtype == "water" and move.id != "hydrosteam" else 1)
        if move.id == "hydrosteam":
            mod *= 1.5
    elif w == "rain":
        mod *= 1.5 if mtype == "water" else (0.5 if mtype == "fire" else 1)
    if attacker.grounded() and ((t.startswith("grassy") and mtype == "grass")
                                or (t.startswith("electric") and mtype == "electric")
                                or (t.startswith("psychic") and mtype == "psychic")):
        mod *= 1.3
    if t.startswith("misty") and mtype == "dragon" and defender.grounded():
        mod *= 0.5
    if t.startswith("grassy") and move.id in ("earthquake", "bulldoze", "magnitude") and defender.grounded():
        mod *= 0.5  # Grassy Terrain halves these against grounded targets (verified on the official logs)
    if physical and attacker.status == "brn" and ability != "guts" and move.id != "facade":
        mod *= 0.5
    if move.id in data.ALWAYS_CRIT:
        mod *= 1.5
    screens = _screens(defender, field)
    if move.id not in data.ALWAYS_CRIT and move.id not in ("brickbreak", "psychicfangs", "ragingbull") and (
            (physical and screens & {"reflect", "auroraveil"}) or (not physical and screens & {"lightscreen", "auroraveil"})):
        mod *= 2732 / 4096  # doubles screen multiplier
    if item == "lifeorb":
        mod *= 1.3
    elif item == "expertbelt" and eff > 1:
        mod *= 1.2
    elif TYPE_ITEMS.get(item) == mtype:
        mod *= 1.2
    if d_ability in ("multiscale", "shadowshield") and defender.hp >= 0.99:
        mod *= 0.5
    if d_ability in ("filter", "solidrock", "prismarmor") and eff > 1:
        mod *= 0.75
    if d_ability == "thickfat" and mtype in ("fire", "ice"):
        mod *= 0.5
    if d_ability == "furcoat" and physical:
        mod *= 0.5
    berry = data.RESIST_BERRY.get(d_item)
    if berry and berry == mtype and (eff > 1 or berry == "normal"):
        hits = _hits(attacker, move)
        mod *= (0.5 + (hits - 1)) / hits  # halves the first hit only, then it is eaten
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


def speed(mon: Mon, *, tailwind: bool = False, field: Field | None = None) -> float:
    s = mon.stat("spe")
    if tailwind:
        s *= 2
    if mon.status == "par":
        s *= 0.5
    if held_item(mon) == "choicescarf":
        s *= 1.5
    if paradox_stat(mon, field) == "spe":
        s *= 1.5
    if mon.effective_ability() == "unburden" and mon.item_consumed:
        s *= 2
    return s


def priority(mon: Mon, move: Move, field: Field | None = None) -> int:
    """Move priority including the user's ability and the field."""
    p = data.PRIORITY.get(move.id, 0)
    ab = mon.effective_ability()
    if ab == "prankster" and move.category == "status":
        p += 1
    if ab == "galewings" and move.type == "flying" and mon.hp >= 0.999:
        p += 1
    if move.id == "grassyglide" and field is not None and norm(field.terrain).startswith("grassy") and mon.grounded():
        p += 1
    return p


def moves_first(me: Mon, foe: Mon, field: Field, my_priority: int = 0, foe_priority: int = 0) -> bool:
    if my_priority != foe_priority:
        return my_priority > foe_priority
    a = speed(me, tailwind=field.my_tailwind, field=field)
    b = speed(foe, tailwind=field.opp_tailwind, field=field)
    return a < b if field.trick_room else a > b


def matchup(me: Mon, foes: list[Mon], field: Field | None = None) -> float:
    """Offence minus danger, in %HP units, versus a group of foes."""
    if not foes:
        return 0.0
    off = sum(min(best_damage(me, f, field), 1.0) for f in foes) / len(foes)
    dan = sum(min(best_damage(f, me, field), 1.0) for f in foes) / len(foes)
    return 100 * (off - dan)


SLEEP_IMMUNE_ABILITIES = {"insomnia", "vitalspirit", "sweetveil", "purifyingsalt", "comatose"}
BURN_IMMUNE_ABILITIES = {"waterveil", "waterbubble", "thermalexchange", "purifyingsalt", "comatose"}
PARA_IMMUNE_ABILITIES = {"limber", "purifyingsalt", "comatose"}


def status_block(user: Mon, target: Mon, move_id: str, field: Field | None = None) -> str:
    """Why a status move from ``user`` would not work on ``target`` ('' = it works).
    'bounce' means Magic Bounce sends it back at the user."""
    info = data.MOVES.get(move_id) or {}
    if info.get("category") != "status" or target is user:
        return ""
    t_ab = target.effective_ability()
    if t_ab == "goodasgold":
        return "goodasgold"  # blocks every status move from another Pokemon, allies included
    if t_ab == "magicbounce" and move_id in data.REFLECTABLE and target.side != user.side:
        return "bounce"
    if move_id in data.POWDER and ("grass" in target.types or t_ab == "overcoat"
                                   or held_item(target) == "safetygoggles"):
        return "powder immunity"
    cure = data.CURE_BERRY.get(held_item(target), set())
    if move_id in data.SLEEP:
        if t_ab in SLEEP_IMMUNE_ABILITIES or (field and norm(field.terrain).startswith(("electric", "misty"))
                                              and target.grounded()):
            return "sleep immunity"
        if "slp" in cure:
            return "cure berry"
    if move_id in data.BURN:
        if t_ab in BURN_IMMUNE_ABILITIES or "fire" in target.types:
            return "burn immunity"
        if "brn" in cure:
            return "cure berry"
    if move_id in data.PARALYZE:
        if t_ab in PARA_IMMUNE_ABILITIES or "electric" in target.types:
            return "paralysis immunity"
        if "par" in cure:
            return "cure berry"
    if move_id in ("taunt", "encore") and held_item(target) == "mentalherb":
        return "mental herb"
    return ""


def contact_recoil(attacker: Mon, defender: Mon, move: Move) -> float:
    """Fraction of the ATTACKER's max HP lost per contact hit (Rocky Helmet 1/6, Rough Skin / Iron Barbs 1/8)."""
    if move.id not in data.CONTACT or held_item(attacker) == "protectivepads":
        return 0.0
    frac = 0.0
    if held_item(defender) == "rockyhelmet":
        frac += 1 / 6
    if defender.effective_ability() in ("roughskin", "ironbarbs"):
        frac += 1 / 8
    return frac
