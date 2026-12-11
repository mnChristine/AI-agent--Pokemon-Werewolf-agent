"""Battle memory: the agent's *belief* about the battle, kept across turns.

The server is the only authority on the real game state. This memory only
remembers what the server has told us (or what Showdown-style log lines in
the observation reveal) so that a field missing from one observation doesn't
silently reset our picture, e.g. a damaged Pokémon switching out does NOT
come back at full HP.

Persistent per Pokémon (survive switching): HP, major status, fainted,
revealed moves / ability / item.
Volatile (reset when a Pokémon leaves the field): stat boosts, consecutive
Protect counter, "first turn on the field" (Fake Out), choice lock.

HP bookkeeping: every HP value carries ``source`` (server / log / assumed)
and the turn it was observed. A value not refreshed this turn is used as the
best estimate but flagged ``certain=False``.

A new ``BattleMemory`` is created for every game (one PokemonAgent per game,
created by the runtime's create_agent()), so nothing leaks between matches.
"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Callable

from .data import norm
from .model import first, hp_fraction, species_of, status_of

ME, FOE = "me", "foe"
_LINE = re.compile(r"^\|([^|]*)\|?(.*)$")
_IDENT = re.compile(r"^(p[1-4])([a-d]?):\s*(.+)$")


@dataclass
class MonRecord:
    species: str
    side: str
    hp: float = 1.0
    hp_source: str = "assumed"  # server / log / assumed
    hp_turn: int = -1
    status: str = ""
    fainted: bool = False
    boosts: dict[str, int] = field(default_factory=dict)
    active_slot: int | None = None  # 0/1 for us; 1/2 (position) for foes
    entered_turn: int = -1
    protect_streak: int = 0
    last_move: str = ""
    revealed_moves: Counter = field(default_factory=Counter)
    ability: str = ""
    item: str = ""
    item_consumed: bool = False
    boost_stat: str = ""  # Protosynthesis / Quark Drive stat named by the server log
    seen: bool = False  # has been on the field / in a payload

    def certain(self, turn: int) -> bool:
        return self.hp_source in ("server", "log") and self.hp_turn >= turn - 0

    def leave_field(self) -> None:
        self.active_slot = None
        self.boosts = {}
        self.boost_stat = ""
        self.protect_streak = 0
        self.last_move = ""


@dataclass
class Event:
    """One battle event parsed from a log line (only used if the server sends a log)."""

    kind: str  # move / damage / heal / faint / switch / status / curestatus / boost / unboost / ...
    side: str
    species: str
    arg: str = ""
    target_side: str = ""
    target_species: str = ""
    value: float | None = None


class BattleMemory:
    def __init__(self) -> None:
        self.turn = 0
        self.mine: dict[str, MonRecord] = {}
        self.foes: dict[str, MonRecord] = {}
        self.my_actions: list[dict] = []  # one entry per decision: turn, slot actions
        self.turn_events: list[list[Event]] = []
        self.field: dict[str, int] = {}  # e.g. {"trickroom": until_turn, "tailwind_me": until, "tailwind_foe": until}
        self.weather = ""
        self.terrain = ""
        self._side_of_player: dict[str, str] = {}  # "p1" -> me/foe
        self._alias: dict[tuple[str, str], str] = {}  # (player, norm(display name)) -> species, e.g. Landorus -> Landorus-Therian
        self._log_seen: list[str] = []
        self.listeners: list[Callable[[list[Event], "BattleMemory"], None]] = []

    # ------------------------------------------------------------------ records
    def rec(self, side: str, species: str) -> MonRecord:
        book = self.mine if side == ME else self.foes
        key = norm(species)
        if key not in book:
            book[key] = MonRecord(species=species, side=side)
        return book[key]

    def known(self, side: str, species: str) -> MonRecord | None:
        return (self.mine if side == ME else self.foes).get(norm(species))

    def set_hp(self, side: str, species: str, hp: float, source: str) -> None:
        r = self.rec(side, species)
        r.hp, r.hp_source, r.hp_turn, r.seen = max(0.0, min(1.0, hp)), source, self.turn, True
        if r.hp <= 0.0:
            r.fainted = True
            r.leave_field()

    def register_team(self, side: str, species_list) -> None:
        for sp in species_list:
            if sp:
                self.rec(side, sp)

    def active(self, side: str) -> dict[int, MonRecord]:
        book = self.mine if side == ME else self.foes
        return {r.active_slot: r for r in book.values() if r.active_slot is not None and not r.fainted}

    # ------------------------------------------------------------------ syncing
    def _learn_identities(self, obs: Any) -> None:
        """The live server keys its team dicts by Showdown identity ("p2: Landorus")
        and gives each entry its species ("landorustherian"). That tells us which
        Showdown player we are and how log names map to species."""
        if not isinstance(obs, dict):
            return
        for key, side in (("team", ME), ("opponent_team", FOE)):
            book = obs.get(key)
            if not isinstance(book, dict):
                continue
            for ident, entry in book.items():
                player, _, name = str(ident).partition(":")
                player, name = player.strip(), name.strip()
                sp = species_of(entry) if isinstance(entry, dict) else ""
                if player and sp:
                    self._side_of_player.setdefault(player, side)
                    if name:
                        self._alias[(player, norm(name))] = sp
                    self.rec(side, sp)

    def sync(self, slots: list[dict], obs: Any) -> list[str]:
        """Merge the current template + observation into memory. Returns notes."""
        notes: list[str] = []
        self._learn_identities(obs)
        events = self._ingest_log(obs)
        if events:
            notes.append(f"log events: {len(events)}")
        # 1) Our actives (verified fields).
        current = {}
        for i, slot in enumerate(slots):
            sp = species_of(slot.get("active") or {})
            if sp:
                current[i] = sp
        if current:  # the template is authoritative for OUR actives when it names them
            for r in self.mine.values():
                if r.active_slot is not None and norm(current.get(r.active_slot, "")) != norm(r.species):
                    r.leave_field()
        for i, sp in current.items():
            r = self.rec(ME, sp)
            if r.active_slot != i:
                r.active_slot, r.entered_turn = i, self.turn
                r.boosts, r.protect_streak = {}, 0
            r.seen = True
            active = slots[i].get("active") or {}
            f = hp_fraction(active)
            if f is not None:
                self.set_hp(ME, sp, f, "server")
            st = status_of(active)
            if st is not None:
                r.status = st
        # 2) Our bench: offered switches are alive.
        for slot in slots:
            for o in slot.get("options") or []:
                if o.get("type") == "switch" and o.get("species"):
                    r = self.rec(ME, o["species"])
                    r.fainted = False if r.hp > 0 else r.fainted
                    f = hp_fraction(o)
                    if f is not None:
                        self.set_hp(ME, o["species"], f, "server")
        # 3) Foe actives from target_options (verified field).
        foes_now: dict[int, str] = {}
        for slot in slots:
            for o in slot.get("options") or []:
                for t in o.get("target_options") or []:
                    if isinstance(t, dict) and t.get("side") == "opponent" and isinstance(t.get("target"), int) \
                            and t.get("species"):
                        foes_now.setdefault(t["target"], t["species"])
        if foes_now:
            for r in self.foes.values():
                if r.active_slot is not None and norm(foes_now.get(r.active_slot, "")) != norm(r.species):
                    r.leave_field()
            for pos, sp in foes_now.items():
                r = self.rec(FOE, sp)
                if r.active_slot != pos:
                    r.active_slot, r.entered_turn = pos, self.turn
                    r.boosts, r.protect_streak = {}, 0
                r.seen = True
        # 4) Any HP / status / boosts the observation states explicitly (server > memory).
        for side, species, d in self._observed_mons(obs):
            f = hp_fraction(d)
            if f is not None:
                self.set_hp(side, species, f, "server")
            st = status_of(d)
            if st is not None:
                self.rec(side, species).status = st
            b = first(d, "boosts", "stat_stages")
            if isinstance(b, dict):
                self.rec(side, species).boosts = {k: int(v) for k, v in b.items()
                                                  if isinstance(v, (int, float)) and v and k in _STATS}
            r = self.rec(side, species)
            for key, attr in (("ability", "ability"), ("item", "item")):
                v = d.get(key)
                if isinstance(v, str) and v and norm(v) not in ("unknownitem", "unknown"):
                    setattr(r, attr, norm(v))
            if d.get("fainted") is True:
                self.set_hp(side, species, 0.0, "server")
            mv = d.get("moves")
            if side == FOE and isinstance(mv, list):
                for m in mv:
                    if isinstance(m, str) and m and r.revealed_moves[norm(m)] == 0:
                        r.revealed_moves[norm(m)] = 1
        self._read_field(obs)
        for f in list(self.field):
            if self.field[f] < self.turn:
                del self.field[f]
        if events:
            for listener in self.listeners:
                listener(events, self)
        return notes

    def _observed_mons(self, obs: Any):
        """(side, species, dict) for every dict in the observation naming a
        Pokémon of either team. Side comes from the path (opp/foe/enemy) or,
        failing that, from which team the species belongs to."""
        stack = [("", obs)]
        while stack:
            path, node = stack.pop()
            if isinstance(node, dict):
                sp = species_of(node) if ("species" in node or "name" in node or "details" in node) else ""
                if sp and (hp_fraction(node) is not None or status_of(node) is not None or "boosts" in node):
                    key = norm(sp)
                    is_opp = any(w in path for w in ("opp", "foe", "enemy", "their"))
                    is_mine = any(w in path for w in ("/my", "self", "own", "/you", "ally", "player_side", "/team",
                                                      "/active_pokemon", "/available_switches"))
                    if is_opp:
                        side = FOE
                    elif is_mine:
                        side = ME
                    elif key in self.mine and key not in self.foes:
                        side = ME
                    elif key in self.foes and key not in self.mine:
                        side = FOE
                    else:
                        side = None
                    if side:
                        yield side, sp, node
                for k, v in node.items():
                    if isinstance(v, (dict, list)):
                        stack.append((path + "/" + str(k).lower(), v))
            elif isinstance(node, list):
                for v in node:
                    if isinstance(v, (dict, list)):
                        stack.append((path, v))

    def _read_field(self, obs: Any) -> None:
        if isinstance(obs, dict):
            # Live server format (verified): weather / fields / side_conditions are dicts of
            # ENUM_NAME -> turn started, e.g. {"PSYCHIC_TERRAIN": 0}, {"TAILWIND": 4}.
            w = obs.get("weather")
            if isinstance(w, dict):
                self.weather = norm(next(iter(w), ""))
            f = obs.get("fields")
            if isinstance(f, dict):
                names = [norm(k) for k in f]
                self.terrain = next((n for n in names if "terrain" in n), "")
                if any("trickroom" in n for n in names):
                    self.field.setdefault("trickroom", self.turn + 4)
                else:
                    self.field.pop("trickroom", None)
            for key, side in (("side_conditions", ME), ("opponent_side_conditions", FOE)):
                sc = obs.get(key)
                if isinstance(sc, dict):
                    names = {norm(k) for k in sc}
                    for what, life in (("tailwind", 3), ("reflect", 5), ("lightscreen", 5), ("auroraveil", 5)):
                        tag = f"{what}_{side}"
                        if any(what in n for n in names):
                            self.field.setdefault(tag, self.turn + life)
                        else:
                            self.field.pop(tag, None)
        for d in _dicts(obs):
            for k, v in d.items():
                lk = norm(k)
                if lk == "weather" and isinstance(v, str):
                    self.weather = v
                elif lk in ("terrain", "fieldterrain") and isinstance(v, str):
                    self.terrain = v

    # ------------------------------------------------------------------ log parsing
    def _ingest_log(self, obs: Any) -> list[Event]:
        lines = _find_log_lines(obs)
        if not lines:
            return []
        # Cumulative log: process only the new tail. Otherwise treat as a fresh chunk.
        if self._log_seen and lines[: len(self._log_seen)] == self._log_seen:
            new = lines[len(self._log_seen):]
        else:
            new = lines if lines != self._log_seen else []
        self._log_seen = lines
        events = []
        for line in new:
            ev = self._parse_line(line)
            if ev:
                self._apply(ev)
                events.append(ev)
        if events:
            self.turn_events.append(events)
        return events

    def _who(self, ident: str) -> tuple[str, str] | None:
        m = _IDENT.match(ident.strip())
        if not m:
            return None
        player, name = m.group(1), m.group(3).strip()
        name = self._alias.get((player, norm(name)), name)
        side = self._side_of_player.get(player)
        if side is None:
            key = norm(name)
            if key in self.mine and key not in self.foes:
                side = ME
            elif key in self.foes and key not in self.mine:
                side = FOE
            else:
                return None
            self._side_of_player[player] = side
            other = {"p1": "p2", "p2": "p1"}.get(player)
            if other:
                self._side_of_player.setdefault(other, FOE if side == ME else ME)
        return side, name

    def _parse_line(self, line: str) -> Event | None:
        m = _LINE.match(line)
        if not m:
            return None
        tag, rest = m.group(1), m.group(2).split("|")
        if tag in ("switch", "drag") and len(rest) >= 2:
            species = rest[1].split(",")[0].strip()
            m_id = _IDENT.match(rest[0].strip())
            if m_id and species:
                self._alias[(m_id.group(1), norm(m_id.group(3)))] = species
            who = self._who(rest[0])
            if who is None:  # learn sides from species
                m2 = _IDENT.match(rest[0].strip())
                if m2:
                    key = norm(species)
                    if key in self.mine and key not in self.foes:
                        self._side_of_player[m2.group(1)] = ME
                    elif key in self.foes and key not in self.mine:
                        self._side_of_player[m2.group(1)] = FOE
                    elif self._side_of_player.get({"p1": "p2", "p2": "p1"}.get(m2.group(1), "")) == ME:
                        self._side_of_player[m2.group(1)] = FOE
                who = self._who(rest[0])
            if who is None:
                return None
            pos = _IDENT.match(rest[0].strip()).group(2)
            ev = Event("switch", who[0], species, arg=pos)
            if len(rest) >= 3:
                ev.value = hp_fraction({"condition": rest[2]})
            return ev
        if tag == "move" and len(rest) >= 2:
            who = self._who(rest[0])
            if who is None:
                return None
            ev = Event("move", who[0], who[1], arg=norm(rest[1]))
            if len(rest) >= 3 and rest[2]:
                tgt = self._who(rest[2])
                if tgt:
                    ev.target_side, ev.target_species = tgt
            return ev
        if tag in ("-damage", "-heal", "-sethp") and len(rest) >= 2:
            who = self._who(rest[0])
            if who is None:
                return None
            return Event("damage" if tag == "-damage" else "heal", who[0], who[1],
                         value=hp_fraction({"condition": rest[1]}))
        if tag == "faint" and rest:
            who = self._who(rest[0])
            return Event("faint", who[0], who[1]) if who else None
        if tag in ("-status", "-curestatus") and len(rest) >= 2:
            who = self._who(rest[0])
            return Event(tag[1:], who[0], who[1], arg=norm(rest[1])) if who else None
        if tag in ("-boost", "-unboost") and len(rest) >= 3:
            who = self._who(rest[0])
            if who is None:
                return None
            try:
                n = int(rest[2])
            except ValueError:
                return None
            return Event("boost", who[0], who[1], arg=norm(rest[1]), value=n if tag == "-boost" else -n)
        if tag in ("-ability", "-item", "-enditem") and len(rest) >= 2:
            who = self._who(rest[0])
            return Event(tag[1:], who[0], who[1], arg=norm(rest[1])) if who else None
        if tag in ("-start", "-end") and len(rest) >= 2:
            txt = norm(rest[1])
            for ab in ("protosynthesis", "quarkdrive"):
                if txt.startswith(ab):
                    who = self._who(rest[0])
                    stat = txt[len(ab):]
                    if who and (tag == "-end" or stat in ("atk", "def", "spa", "spd", "spe")):
                        return Event("paradox", who[0], who[1], arg="" if tag == "-end" else stat)
        if tag == "-activate" and len(rest) >= 2 and "protect" in norm(rest[1]):
            who = self._who(rest[0])
            return Event("protected", who[0], who[1]) if who else None
        if tag == "turn" and rest:
            return Event("turn", "", "", arg=rest[0])
        if tag in ("-weather",) and rest:
            self.weather = "" if rest[0] == "none" else rest[0]
        if tag in ("-fieldstart", "-fieldend") and rest:
            if "trickroom" in norm(rest[0]):
                if tag == "-fieldstart":
                    self.field["trickroom"] = self.turn + 4
                else:
                    self.field.pop("trickroom", None)
            elif "terrain" in norm(rest[0]):
                self.terrain = norm(rest[0]).replace("move", "") if tag == "-fieldstart" else ""
        if tag in ("-sidestart", "-sideend") and len(rest) >= 2:
            what = norm(rest[1]).replace("move", "")
            side = self._side_of_player.get(rest[0].split(":")[0].strip())
            if side and what in ("reflect", "lightscreen", "auroraveil"):
                key = f"{what}_{side}"
                if tag == "-sidestart":
                    self.field[key] = self.turn + 5
                else:
                    self.field.pop(key, None)
        if tag in ("-sidestart", "-sideend") and len(rest) >= 2 and "tailwind" in norm(rest[1]):
            player = rest[0].split(":")[0].strip()
            side = self._side_of_player.get(player)
            if side:
                key = f"tailwind_{side}"
                if tag == "-sidestart":
                    self.field[key] = self.turn + 3
                else:
                    self.field.pop(key, None)
        return None

    def _apply(self, ev: Event) -> None:
        if not ev.side:
            return
        r = self.rec(ev.side, ev.species)
        r.seen = True
        if ev.kind == "switch":
            for other in (self.mine if ev.side == ME else self.foes).values():
                if other is not r and other.active_slot is not None and ev.arg and \
                        other.active_slot == _pos(ev.side, ev.arg):
                    other.leave_field()
            r.active_slot, r.entered_turn = _pos(ev.side, ev.arg), self.turn
            r.boosts, r.protect_streak, r.boost_stat = {}, 0, ""
            if ev.value is not None:
                self.set_hp(ev.side, ev.species, ev.value, "log")
        elif ev.kind in ("damage", "heal") and ev.value is not None:
            self.set_hp(ev.side, ev.species, ev.value, "log")
        elif ev.kind == "faint":
            self.set_hp(ev.side, ev.species, 0.0, "log")
        elif ev.kind == "status":
            r.status = ev.arg[:3]
        elif ev.kind == "curestatus":
            r.status = ""
        elif ev.kind == "boost" and ev.value is not None:
            r.boosts[ev.arg] = max(-6, min(6, r.boosts.get(ev.arg, 0) + int(ev.value)))
        elif ev.kind == "move":
            r.revealed_moves[ev.arg] += 1
            r.protect_streak = r.protect_streak + 1 if ev.arg in _PROTECTS else 0
            r.last_move = ev.arg
        elif ev.kind == "ability":
            r.ability = ev.arg
        elif ev.kind == "item":
            r.item = ev.arg
        elif ev.kind == "enditem":
            r.item, r.item_consumed = ev.arg, True
        elif ev.kind == "paradox":
            r.boost_stat = ev.arg

    # ------------------------------------------------------------------ our own actions
    def record_my_actions(self, actions: dict[int, dict], slot_species: dict[int, str]) -> None:
        self.my_actions.append({"turn": self.turn, "actions": actions})
        for slot, a in actions.items():
            sp = slot_species.get(slot)
            if not sp:
                continue
            r = self.rec(ME, sp)
            mid = norm(a.get("move_id", "")) if a.get("type") == "move" else ""
            r.protect_streak = r.protect_streak + 1 if mid in _PROTECTS else 0
            r.last_move = mid
            if mid:
                r.revealed_moves[mid] += 1
            if a.get("type") == "switch":
                r.leave_field()
            if mid == "tailwind":
                self.field["tailwind_me"] = self.turn + 3
            if mid == "trickroom":
                if "trickroom" in self.field:
                    self.field.pop("trickroom")
                else:
                    self.field["trickroom"] = self.turn + 4

    def end_decision(self, forced_only: bool) -> None:
        if not forced_only:
            self.turn += 1

    # ------------------------------------------------------------------ queries
    def is_first_turn(self, species: str) -> bool:
        r = self.known(ME, species)
        return r is None or r.entered_turn == self.turn

    def alive(self, side: str) -> list[MonRecord]:
        return [r for r in (self.mine if side == ME else self.foes).values() if not r.fainted]

    def snapshot(self) -> dict:
        def pack(book):
            return {k: {"hp": round(r.hp, 3), "src": r.hp_source, "t": r.hp_turn, "st": r.status,
                        "fnt": r.fainted, "slot": r.active_slot, "boosts": r.boosts,
                        "moves": dict(r.revealed_moves)} for k, r in book.items()}
        return {"turn": self.turn, "mine": pack(self.mine), "foes": pack(self.foes), "field": dict(self.field)}


_STATS = {"atk", "def", "spa", "spd", "spe"}
_PROTECTS = {"protect", "detect", "spikyshield", "kingsshield", "banefulbunker", "silktrap", "burningbulwark",
             "obstruct"}


def _pos(side: str, letter: str) -> int | None:
    if not letter:
        return None
    idx = "abcd".find(letter)
    return idx if side == ME else idx + 1


def _dicts(obj: Any, depth: int = 0):
    if depth > 8:
        return
    if isinstance(obj, dict):
        yield obj
        for v in obj.values():
            yield from _dicts(v, depth + 1)
    elif isinstance(obj, list):
        for v in obj:
            yield from _dicts(v, depth + 1)


def _find_log_lines(obs: Any) -> list[str]:
    """Showdown protocol lines ('|move|p1a: ...') anywhere in the observation."""
    best: list[str] = []
    stack = [obs]
    while stack:
        node = stack.pop()
        if isinstance(node, str) and node.count("\n|") >= 1:
            lines = [ln for ln in node.splitlines() if ln.startswith("|")]
            if len(lines) > len(best):
                best = lines
        elif isinstance(node, list):
            strs = [x for x in node if isinstance(x, str)]
            if strs and sum(1 for s in strs if s.startswith("|")) >= max(1, len(strs) // 2):
                lines = [ln for s in strs for ln in s.splitlines() if ln.startswith("|")]
                if len(lines) > len(best):
                    best = lines
            else:
                stack.extend(x for x in node if isinstance(x, (dict, list, str)))
        elif isinstance(node, dict):
            stack.extend(v for v in node.values() if isinstance(v, (dict, list, str)))
    return best
