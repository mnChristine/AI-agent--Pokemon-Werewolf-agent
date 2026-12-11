"""A forgiving view of a Pokémon, built from whatever the server sends.

Data priority (highest first) — a lower source only fills a gap, never
overrides a higher one:

    server  : the current observation / action template
    cache   : facts the server sent earlier in this game (BattleMemory, draft cards)
    dex     : the static tables in ``data.py``
    default : neutral placeholders (base 80 everywhere) — flagged, never "known"

Every important field records where it came from in ``Mon.sources`` so the
decision log can show how much of a decision rested on real data.

Base stats vs actual battle stats are told apart by FIELD NAME, never by
magnitude:

* ``base_stats`` / ``baseStats`` / ``base`` -> species base stats
* ``stats`` (Showdown request format: atk/def/spa/spd/spe at the battle's
  level) and ``battle_stats`` / ``actual_stats`` -> actual battle stats,
  used directly in the damage formula.

Nothing in this module raises on an unexpected shape: a missing field just
means "unknown".
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Iterator

from . import data
from .data import norm
from .validation import DataLog

STAT_KEYS = ("hp", "atk", "def", "spa", "spd", "spe")
_STAT_ALIASES = {
    "hp": ("hp",), "atk": ("atk", "attack"), "def": ("def", "defense"),
    "spa": ("spa", "spatk", "special_attack", "sp_atk", "specialattack"),
    "spd": ("spd", "spdef", "special_defense", "sp_def", "specialdefense"), "spe": ("spe", "speed"),
}
BASE_STAT_KEYS = ("base_stats", "baseStats", "base")
ACTUAL_STAT_KEYS = ("stats", "battle_stats", "actual_stats")

DEFAULT_BASE = 80.0
UNKNOWN_ITEM = {"unknownitem", "unknown", "none", ""}  # the server's placeholder for a hidden item
NATURES = data.NATURES  # from the Showdown snapshot: nature -> (raised stat, lowered stat)
# Unknown FOES are assumed somewhat stronger than average (conservative).
CONSERVATIVE_FOE_BASE = {"hp": 85.0, "atk": 100.0, "def": 85.0, "spa": 100.0, "spd": 85.0, "spe": 95.0}


@dataclass
class Move:
    id: str
    type: str = ""
    category: str = "status"  # physical / special / status
    base_power: float = 0.0
    accuracy: float = 100.0
    source: str = "server"
    pp: float | None = None

    @property
    def is_damaging(self) -> bool:
        return self.category in ("physical", "special") and (
            self.base_power > 0 or self.id in data.VARIABLE_POWER or self.id in data.FIXED_DAMAGE
            or self.id in data.HALF_HP
        )


@dataclass
class Mon:
    species: str
    types: list[str] = field(default_factory=list)
    base: dict[str, float] = field(default_factory=dict)  # species base stats
    actual: dict[str, float] = field(default_factory=dict)  # real battle stats when the server sends them
    ability: str = ""
    item: str = ""
    moves: list[Move] = field(default_factory=list)
    hp: float = 1.0  # fraction of max HP left
    hp_certain: bool = False  # False = assumed / last-known, not confirmed this turn
    status: str = ""  # brn / par / slp / psn / tox / frz / ""
    boosts: dict[str, int] = field(default_factory=dict)
    fainted: bool = False
    sources: dict[str, str] = field(default_factory=dict)  # field -> server / cache / dex / default
    side: str = ""  # "me" / "foe" on the board ("" = unknown); screens and Ruin need it
    boost_stat: str = ""  # stat raised by Protosynthesis / Quark Drive, from the server log ("" = none seen)
    item_consumed: bool = False  # the held item was used up / removed (Unburden, berries, Booster Energy)
    allies_fainted: int = 0  # fainted team-mates (Supreme Overlord)

    @property
    def key(self) -> str:
        return norm(self.species)

    @property
    def known(self) -> bool:
        return self.sources.get("types") not in (None, "default") and self.sources.get("base") not in (None, "default")

    def stat(self, name: str, ignore_stages: bool = False) -> float:
        """Level-50 stat. Real battle stats are used as-is when known;
        otherwise a generic competitive spread is assumed from base stats."""
        if name in self.actual and name != "hp":
            value = float(self.actual[name])
        else:
            b = float(self.base.get(name, DEFAULT_BASE))
            if name == "hp":
                return float(self.actual.get("hp", b + 85))  # ~ (2B+31+EV/4)/2 + 60 with ~84 EVs
            value = b + 52 if name in ("atk", "spa", "spe") else b + 30
        stage = 0 if ignore_stages else self.boosts.get(name, 0)
        if stage:
            value *= (2 + stage) / 2 if stage > 0 else 2 / (2 - stage)
        return value

    @property
    def physical(self) -> bool:
        dmg = [m for m in self.moves if m.is_damaging]
        if dmg:
            phys = sum(1 for m in dmg if m.category == "physical")
            return phys * 2 >= len(dmg)
        return self.base.get("atk", DEFAULT_BASE) >= self.base.get("spa", DEFAULT_BASE)

    def has_move(self, names) -> bool:
        return any(m.id in names for m in self.moves)

    def grounded(self) -> bool:
        if norm(self.item) == "airballoon":
            return False
        return "flying" not in self.types and self.effective_ability() != "levitate"

    def effective_ability(self) -> str:
        """Known ability (server / cache), else the species' ability when the Showdown
        snapshot lists exactly ONE possibility, else '' (unknown — never guessed)."""
        if self.ability:
            return self.ability if self.ability.isalnum() and self.ability.islower() else norm(self.ability)
        return data.single_ability(self.species)


# --------------------------------------------------------------------------
# Generic readers
# --------------------------------------------------------------------------


def first(d: Any, *keys: str, default: Any = None) -> Any:
    if not isinstance(d, dict):
        return default
    for k in keys:
        if k in d and d[k] not in (None, ""):
            return d[k]
    return default


def dicts(obj: Any, depth: int = 0) -> Iterator[dict]:
    if depth > 8:
        return
    if isinstance(obj, dict):
        yield obj
        for v in obj.values():
            yield from dicts(v, depth + 1)
    elif isinstance(obj, list):
        for v in obj:
            yield from dicts(v, depth + 1)


_HP_RE = re.compile(r"\s*(\d+(?:\.\d+)?)\s*/\s*(\d+(?:\.\d+)?)")


def hp_fraction(d: Any) -> float | None:
    """HP as a 0..1 fraction, or None when the payload has no HP at all.
    A fainted Pokémon returns 0.0 (callers must test ``is None``, not truthiness)."""
    if not isinstance(d, dict):
        return None
    if d.get("fainted") is True:
        return 0.0
    max_hp = first(d, "max_hp", "maxhp", "hp_max")
    if isinstance(max_hp, (int, float)) and not isinstance(max_hp, bool) and max_hp <= 0:
        return None  # e.g. an opponent at Team Preview: HP not known yet (max_hp 0), not "fainted"
    for k in ("current_hp_fraction", "hp_fraction", "hp_frac", "hp_ratio"):
        v = d.get(k)
        if isinstance(v, (int, float)) and not isinstance(v, bool):
            return max(0.0, min(1.0, float(v)))
    cur = d.get("current_hp")
    if isinstance(cur, (int, float)) and isinstance(max_hp, (int, float)) and max_hp > 0:
        return max(0.0, min(1.0, float(cur) / float(max_hp)))
    for k in ("hp_percent", "hp_pct", "hp_percentage", "percent_hp"):
        v = d.get(k)
        if isinstance(v, (int, float)) and not isinstance(v, bool):
            return max(0.0, min(1.0, float(v) / 100.0))
    for k in ("condition", "hp_text", "hp_status", "hp"):
        cond = d.get(k)
        if isinstance(cond, str):
            if "fnt" in cond:
                return 0.0
            m = _HP_RE.match(cond)
            if m and float(m.group(2)) > 0:
                return max(0.0, min(1.0, float(m.group(1)) / float(m.group(2))))
    hp, max_hp = d.get("hp"), first(d, "max_hp", "maxhp", "hp_max")
    if isinstance(hp, (int, float)) and isinstance(max_hp, (int, float)) and max_hp > 0:
        return max(0.0, min(1.0, float(hp) / float(max_hp)))
    return None


def status_of(d: Any) -> str | None:
    """Major status, '' for healthy, None when the payload doesn't say."""
    if not isinstance(d, dict):
        return None
    if "status" in d or "major_status" in d:
        s = first(d, "status", "major_status", default="")
        return norm(s)[:3] if isinstance(s, str) else ""
    cond = d.get("condition")
    if isinstance(cond, str):
        for tag in ("brn", "par", "slp", "psn", "tox", "frz"):
            if tag in cond:
                return tag
        return ""
    return None


def species_of(d: Any) -> str:
    if isinstance(d, str):
        return d
    s = first(d, "species", "species_id", "name", "pokemon", "details")
    if isinstance(s, str):
        return s.split(",")[0].strip()
    if isinstance(s, dict):
        return species_of(s)
    return ""


def _read_types(d: dict) -> list[str]:
    t = first(d, "types", "type")
    if isinstance(t, str):
        t = re.split(r"[/,\s]+", t)
    if isinstance(t, list):
        return [norm(x) for x in t if norm(x) in data.TYPES]
    return []


def _read_stat_block(src: Any) -> dict[str, float]:
    if not isinstance(src, dict):
        return {}
    out: dict[str, float] = {}
    for key, aliases in _STAT_ALIASES.items():
        for a in aliases:
            v = src.get(a)
            if isinstance(v, (int, float)) and not isinstance(v, bool):
                out[key] = float(v)
                break
    return out


def read_move(m: Any, log: DataLog | None = None) -> Move | None:
    """Server fields win; the local move table only fills what's missing."""
    if isinstance(m, str):
        m = {"move_id": m}
    if not isinstance(m, dict):
        return None
    mid = norm(first(m, "move_id", "id", "move", "name", default=""))
    if not mid:
        return None
    info = data.move_info(mid)
    server_type = first(m, "move_type", "type")
    server_cat = first(m, "category", "damage_class")
    server_bp = first(m, "base_power", "basePower", "power")
    server_acc = m.get("accuracy")
    source = "server" if server_type is not None and server_cat is not None else ("dex" if info else "default")
    mtype = norm(server_type) if server_type is not None else (info or {}).get("type", "")
    cat = norm(server_cat) if server_cat is not None else (info or {}).get("category", "status")
    try:
        bp = float(server_bp) if server_bp is not None else float((info or {}).get("base_power", 0))
    except (TypeError, ValueError):
        bp = float((info or {}).get("base_power", 0))
    acc = server_acc if isinstance(server_acc, (int, float)) and not isinstance(server_acc, bool) else (
        100.0 if server_acc is True else float((info or {}).get("accuracy", 100)))
    if 0 < acc <= 1.0:
        acc *= 100.0  # the live server sends accuracy as a 0-1 fraction (1.0 = 100%)
    if log is not None:
        if info is None and source != "server":
            log.unknown("move", mid)
        elif info is not None and source == "server":
            if server_bp is not None and info["base_power"] not in (0, 1) and abs(bp - info["base_power"]) > 0.5 \
                    and mid not in data.VARIABLE_POWER and mid not in data.MULTI_HIT:
                log.conflict("move_power", mid, server=bp, local=info["base_power"])
            if mtype and info["type"] and mtype != info["type"]:
                log.conflict("move_type", mid, server=mtype, local=info["type"])
    pp = m.get("current_pp")
    return Move(mid, mtype, cat if cat in ("physical", "special", "status") else "status", bp, float(acc), source,
                float(pp) if isinstance(pp, (int, float)) and not isinstance(pp, bool) else None)


def build_mon(src: Any, cache: Any = None, *, foe: bool = False, log: DataLog | None = None) -> Mon:
    """Build a Mon. ``src`` = current server payload (highest priority),
    ``cache`` = an earlier server payload for the same Pokémon (e.g. its
    draft card). The dex and defaults fill whatever both leave empty."""
    layers = [(s, name) for s, name in ((src, "server"), (cache, "cache")) if isinstance(s, dict)]
    species = species_of(src) or species_of(cache) or "unknown"
    mon = Mon(species=species)
    for s, name in layers:
        if not mon.types:
            t = _read_types(s)
            if t:
                mon.types, mon.sources["types"] = t, name
        if not mon.base:
            for k in BASE_STAT_KEYS:
                b = _read_stat_block(s.get(k))
                if len(b) >= 5:
                    mon.base, mon.sources["base"] = b, name
                    break
        if not mon.actual:
            for k in ACTUAL_STAT_KEYS:
                a = _read_stat_block(s.get(k))
                if len(a) >= 4:
                    mon.actual, mon.sources["actual"] = a, name
                    break
        if not mon.ability:
            a = first(s, "ability", "base_ability")
            if isinstance(a, str):
                mon.ability, mon.sources["ability"] = norm(a), name
        if not mon.item:
            it = first(s, "item", "held_item")
            if isinstance(it, str) and norm(it) not in UNKNOWN_ITEM:
                mon.item, mon.sources["item"] = norm(it), name
        if not mon.moves:
            mv = first(s, "moves", "moveset", "move_list")
            if isinstance(mv, list):
                mon.moves = [x for x in (read_move(m, log) for m in mv) if x]
                if mon.moves:
                    mon.sources["moves"] = name
    dex = data.dex_lookup(species)
    if dex:
        if mon.types and log is not None and sorted(mon.types) != sorted(dex["types"]):
            log.conflict("types", species, server=mon.types, local=dex["types"])
        if mon.base and log is not None:
            diff = {k: (mon.base.get(k), v) for k, v in dex["stats"].items() if mon.base.get(k) not in (None, v)}
            if diff:
                log.conflict("base_stats", species, server=mon.base, local=dex["stats"])
        if not mon.types:
            mon.types, mon.sources["types"] = list(dex["types"]), "dex"
        if not mon.base:
            mon.base, mon.sources["base"] = dict(dex["stats"]), "dex"
    else:
        if log is not None and species != "unknown" and not (mon.types and mon.base):
            log.unknown("species", species)
    if not mon.base:
        mon.base = dict(CONSERVATIVE_FOE_BASE) if foe else {k: DEFAULT_BASE for k in STAT_KEYS}
        mon.sources["base"] = "default"
    if not mon.actual and mon.sources.get("base") != "default":
        for s, name in layers:
            spread = _stats_from_spread(mon.base, s)
            if spread:
                mon.actual, mon.sources["actual"] = spread, name
                break
    if not mon.types:
        mon.sources["types"] = "default"
    if log is not None:
        if mon.ability and mon.ability not in data.ABILITY_IDS:
            log.unknown("ability", mon.ability)
        elif mon.ability and mon.ability in data.PARTIAL:
            log.unmodelled("ability", mon.ability, data.PARTIAL[mon.ability])
        elif mon.ability and mon.ability not in data.MODELLED_ABILITIES:
            log.unmodelled("ability", mon.ability)
        if mon.item and mon.item not in data.ITEM_IDS:
            log.unknown("item", mon.item)
        elif mon.item and mon.item in data.PARTIAL:
            log.unmodelled("item", mon.item, data.PARTIAL[mon.item])
        elif mon.item and mon.item not in data.MODELLED_ITEMS:
            log.unmodelled("item", mon.item)
    if isinstance(src, dict):
        f = hp_fraction(src)
        if f is not None:
            mon.hp, mon.hp_certain, mon.sources["hp"] = f, True, "server"
            mon.fainted = f <= 0.0
        st = status_of(src)
        if st is not None:
            mon.status, mon.sources["status"] = st, "server"
        b = first(src, "boosts", "stat_stages")
        if isinstance(b, dict):
            mon.boosts = {k: int(v) for k, v in b.items() if isinstance(v, (int, float))}
            mon.sources["boosts"] = "server"
    return mon


def _stats_from_spread(base: dict, card: dict) -> dict[str, float]:
    """Real level-N stats from a card's EVs / IVs / nature (draft cards carry them)."""
    evs = card.get("evs")
    if not isinstance(evs, dict) or not all(k in base for k in STAT_KEYS):
        return {}
    level = card.get("level") if isinstance(card.get("level"), int) else 50
    ivs = card.get("ivs") if isinstance(card.get("ivs"), dict) else {}
    up, down = NATURES.get(norm(card.get("nature", "")), (None, None))
    out: dict[str, float] = {}
    for k in STAT_KEYS:
        ev = int(evs.get(k, 0) or 0)
        iv = int(ivs.get(k, 31) if ivs.get(k) is not None else 31)
        core = (2 * base[k] + iv + ev // 4) * level // 100
        if k == "hp":
            out[k] = float(core + level + 10)
        else:
            mult = 1.1 if k == up else 0.9 if k == down else 1.0
            out[k] = float(int((core + 5) * mult))
    return out
