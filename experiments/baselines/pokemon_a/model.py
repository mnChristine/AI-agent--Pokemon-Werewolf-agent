"""A forgiving view of a Pokémon, built from whatever the server sends.

The platform's exact observation schema isn't published (it lives in the
platform's own guide), so every reader here tries several likely field names
and falls back to the static tables in ``data.py``. Nothing in this module
raises on an unexpected shape: a missing field just means "unknown".
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Iterator

from . import data
from .data import norm

STAT_KEYS = ("hp", "atk", "def", "spa", "spd", "spe")
_STAT_ALIASES = {
    "hp": ("hp",), "atk": ("atk", "attack"), "def": ("def", "defense"), "spa": ("spa", "spatk", "special_attack", "sp_atk", "specialattack"),
    "spd": ("spd", "spdef", "special_defense", "sp_def", "specialdefense"), "spe": ("spe", "speed"),
}


@dataclass
class Move:
    id: str
    type: str = ""
    category: str = "status"  # physical / special / status
    base_power: float = 0.0
    accuracy: float = 100.0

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
    base: dict[str, float] = field(default_factory=dict)  # base stats
    ability: str = ""
    item: str = ""
    moves: list[Move] = field(default_factory=list)
    hp: float = 1.0  # fraction of max HP left
    status: str = ""  # brn / par / slp / psn / tox / frz / ""
    boosts: dict[str, int] = field(default_factory=dict)
    known: bool = False  # True when types/stats came from the server or the dex

    @property
    def key(self) -> str:
        return norm(self.species)

    def stat(self, name: str) -> float:
        """Level-50 stat with a generic competitive spread (offence maxed,
        some bulk). Good enough for *relative* damage estimates."""
        b = float(self.base.get(name, 80))
        if name == "hp":
            return b + 75 + 10  # ~ (2B+31+EV/4)/2 + 60 with ~84 EVs
        if name in ("atk", "spa", "spe"):
            value = b + 52  # 252 EVs, neutral nature
        else:
            value = b + 30
        stage = self.boosts.get(name, 0)
        if stage:
            value *= (2 + stage) / 2 if stage > 0 else 2 / (2 - stage)
        return value

    @property
    def physical(self) -> bool:
        return self.base.get("atk", 80) >= self.base.get("spa", 80)

    def has_move(self, names: set[str] | dict) -> bool:
        return any(m.id in names for m in self.moves)

    def grounded(self) -> bool:
        return "flying" not in self.types and norm(self.ability) != "levitate" and self.key not in data.LEVITATE_SPECIES

    def effective_ability(self) -> str:
        if self.ability:
            return norm(self.ability)
        if self.key in data.INTIMIDATE_SPECIES:
            return "intimidate"
        if self.key in data.PRANKSTER_SPECIES:
            return "prankster"
        if self.key in data.LEVITATE_SPECIES:
            return "levitate"
        return ""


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


def walk(obj: Any, depth: int = 0) -> Iterator[tuple[str, Any]]:
    """Yield (key, value) for every nested dict entry (bounded depth)."""
    if depth > 8:
        return
    if isinstance(obj, dict):
        for k, v in obj.items():
            yield str(k), v
            yield from walk(v, depth + 1)
    elif isinstance(obj, list):
        for v in obj:
            yield from walk(v, depth + 1)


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


def hp_fraction(d: Any) -> float | None:
    """Read HP as a 0..1 fraction from many plausible encodings."""
    if not isinstance(d, dict):
        return None
    for k in ("hp_fraction", "hp_frac", "hp_ratio"):
        v = d.get(k)
        if isinstance(v, (int, float)):
            return max(0.0, min(1.0, float(v)))
    for k in ("hp_percent", "hp_pct", "hp_percentage", "percent_hp"):
        v = d.get(k)
        if isinstance(v, (int, float)):
            return max(0.0, min(1.0, float(v) / 100.0))
    cond = first(d, "condition", "hp_text", "hp_status")
    if isinstance(cond, str):
        if "fnt" in cond:
            return 0.0
        m = re.match(r"\s*(\d+(?:\.\d+)?)\s*/\s*(\d+(?:\.\d+)?)", cond)
        if m and float(m.group(2)) > 0:
            return float(m.group(1)) / float(m.group(2))
    hp, max_hp = d.get("hp"), first(d, "max_hp", "maxhp", "hp_max")
    if isinstance(hp, (int, float)) and isinstance(max_hp, (int, float)) and max_hp > 0:
        return max(0.0, min(1.0, float(hp) / float(max_hp)))
    if isinstance(hp, str):
        m = re.match(r"\s*(\d+(?:\.\d+)?)\s*/\s*(\d+(?:\.\d+)?)", hp)
        if m and float(m.group(2)) > 0:
            return float(m.group(1)) / float(m.group(2))
    if d.get("fainted") is True:
        return 0.0
    return None


def status_of(d: Any) -> str:
    if not isinstance(d, dict):
        return ""
    s = first(d, "status", "major_status", "non_volatile_status")
    if isinstance(s, str):
        return norm(s)[:3]
    cond = d.get("condition")
    if isinstance(cond, str):
        for tag in ("brn", "par", "slp", "psn", "tox", "frz"):
            if tag in cond:
                return tag
    return ""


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
        out = [norm(x) for x in t if norm(x) in data.TYPES]
        return out
    return []


def _read_stats(d: dict) -> dict[str, float]:
    src = first(d, "base_stats", "baseStats", "stats", "base")
    if not isinstance(src, dict):
        return {}
    out: dict[str, float] = {}
    for key, aliases in _STAT_ALIASES.items():
        for a in aliases:
            v = src.get(a)
            if isinstance(v, (int, float)):
                out[key] = float(v)
                break
    # Real stats (e.g. 180) vs base stats (e.g. 100): convert real -> ~base.
    if out and "stats" in d and "base_stats" not in d and max(out.values()) > 200:
        out = {k: (v - 52 if k != "hp" else v - 85) for k, v in out.items()}
    return out if len(out) >= 4 else {}


def read_move(m: Any) -> Move | None:
    if isinstance(m, str):
        mid = norm(m)
        if not mid:
            return None
        info = data.MOVE_DB.get(mid, {})
        return Move(mid, info.get("type", ""), info.get("category", "status" if not info else info["category"]),
                    float(info.get("base_power", 0)), float(info.get("accuracy", 100)))
    if isinstance(m, dict):
        mid = norm(first(m, "move_id", "id", "move", "name", default=""))
        if not mid:
            return None
        info = data.MOVE_DB.get(mid, {})
        mtype = norm(first(m, "move_type", "type", default=info.get("type", "")))
        cat = norm(first(m, "category", "damage_class", default=info.get("category", "status")))
        bp = first(m, "base_power", "basePower", "power", default=info.get("base_power", 0))
        acc = first(m, "accuracy", default=info.get("accuracy", 100))
        try:
            bp = float(bp)
        except (TypeError, ValueError):
            bp = float(info.get("base_power", 0))
        if acc is True or not isinstance(acc, (int, float)):
            acc = 100
        return Move(mid, mtype, cat if cat in ("physical", "special", "status") else "status", bp, float(acc))
    return None


def build_mon(src: Any, extra: Any = None) -> Mon:
    """Build a Mon from a card / active / roster entry (dict) or a species name.
    ``extra`` is a second source (e.g. a remembered draft card) to fill gaps."""
    sources = [s for s in (src, extra) if isinstance(s, dict)]
    species = species_of(src) or species_of(extra) or "unknown"
    mon = Mon(species=species)
    for s in sources:
        if not mon.types:
            mon.types = _read_types(s)
        if not mon.base:
            mon.base = _read_stats(s)
        if not mon.ability:
            a = first(s, "ability", "base_ability")
            mon.ability = norm(a) if isinstance(a, str) else ""
        if not mon.item:
            it = first(s, "item", "held_item")
            mon.item = norm(it) if isinstance(it, str) else ""
        if not mon.moves:
            mv = first(s, "moves", "moveset", "move_list")
            if isinstance(mv, list):
                mon.moves = [x for x in (read_move(m) for m in mv) if x]
    dex = data.dex_lookup(species)
    if dex:
        mon.types = mon.types or list(dex["types"])
        mon.base = mon.base or dict(dex["stats"])
        mon.known = True
    elif mon.types and mon.base:
        mon.known = True
    if not mon.base:
        mon.base = {k: 80.0 for k in STAT_KEYS}
    if isinstance(src, dict):
        f = hp_fraction(src)
        if f is not None:
            mon.hp = f
        mon.status = status_of(src)
        b = first(src, "boosts", "stat_stages")
        if isinstance(b, dict):
            mon.boosts = {k: int(v) for k, v in b.items() if isinstance(v, (int, float))}
    return mon
