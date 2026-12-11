"""Simplified VGC doubles battle engine (level 50, 4v4, two actives per side).

Modelled: real Gen-9 damage formula with integer stats from base stats and
a fixed EV spread, random 85-100% rolls, 1/24 crits, accuracy rolls, STAB,
type chart, spread x0.75, burn, priority, speed (Tailwind x2, paralysis x0.5,
Choice Scarf x1.5, boosts), Trick Room, Protect (1/3 on repeat), Fake Out
(first turn only), Follow Me / Rage Powder, Helping Hand, sleep (1-3
turns), burn, paralysis (25% full para), Will-O-Wisp / Thunder Wave /
Spore, setup boosts, healing moves, Intimidate on entry, recoil, drain,
self stat drops, speed-drop moves, Choice lock, Life Orb, Choice Band/Specs,
Focus Sash, Sitrus Berry, Leftovers, Assault Vest, Expert Belt, type-boost
items, Levitate, simple ability immunities, forced replacements, 30-turn
limit with a HP tiebreak.

NOT modelled: weather / terrain, Tera, Megas, abilities beyond the above,
U-turn style pivots (treated as plain attacks), Wide Guard, Taunt/Encore,
critical-hit stages, multi-hit roll variance beyond a hit count, many items.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field

from agent.pokemon import data
from agent.pokemon.data import norm

from .cards import move_info

LEVEL = 50
RECOIL = {"flareblitz": 1 / 3, "bravebird": 1 / 3, "wavecrash": 1 / 3, "doubleedge": 1 / 3, "headsmash": 1 / 2,
          "wildcharge": 1 / 4, "woodhammer": 1 / 3, "supercellslam": 0}
DRAIN = {"drainpunch": 0.5, "gigadrain": 0.5, "hornleech": 0.5, "leechlife": 0.5, "drainingkiss": 0.75,
         "bitterblade": 0.5, "matchagotcha": 0.5}
SELF_DROP = {"closecombat": {"def": -1, "spd": -1}, "superpower": {"atk": -1, "def": -1},
             "dracometeor": {"spa": -2}, "overheat": {"spa": -2}, "leafstorm": {"spa": -2},
             "makeitrain": {"spa": -1}, "armorcannon": {"def": -1, "spd": -1}, "headlongrush": {"def": -1, "spd": -1}}
TARGET_DROP = {"icywind": {"spe": -1}, "electroweb": {"spe": -1}, "bulldoze": {"spe": -1}, "snarl": {"spa": -1},
               "spiritbreak": {"spa": -1}, "lunge": {"atk": -1}, "breakingswipe": {"atk": -1}}
SETUP = {"swordsdance": {"atk": 2}, "nastyplot": {"spa": 2}, "calmmind": {"spa": 1, "spd": 1},
         "dragondance": {"atk": 1, "spe": 1}, "bulkup": {"atk": 1, "def": 1}, "quiverdance": {"spa": 1, "spd": 1, "spe": 1},
         "shellsmash": {"atk": 2, "spa": 2, "spe": 2, "def": -1, "spd": -1}, "irondefense": {"def": 2},
         "victorydance": {"atk": 1, "def": 1, "spe": 1}}
SELF_TARGET = (data.PROTECT | data.SETUP | data.HEAL | data.TAILWIND | data.TRICK_ROOM | data.REDIRECT
               | data.SCREENS | data.WIDE_GUARD | data.FIELD | {"protect"})
ALLY_TARGET = data.HELPING_HAND | {"coaching", "afteryou"}


def calc_stats(base: dict, spread_fast: bool, physical: bool) -> dict:
    def stat(b, ev):
        return math.floor((2 * b + 31 + ev // 4) * LEVEL / 100) + 5

    evs = {"hp": 4, "atk": 0, "def": 4, "spa": 0, "spd": 0, "spe": 0}
    evs["atk" if physical else "spa"] = 252
    if spread_fast:
        evs["spe"] = 252
    else:
        evs["hp"] = 252
    out = {k: stat(base[k], evs[k]) for k in ("atk", "def", "spa", "spd", "spe")}
    out["hp"] = math.floor((2 * base["hp"] + 31 + evs["hp"] // 4) * LEVEL / 100) + LEVEL + 10
    return out


@dataclass
class SimMon:
    species: str
    types: list[str]
    stats: dict
    item: str
    ability: str
    moves: list[str]
    hp: int = 0
    max_hp: int = 0
    status: str = ""
    sleep_turns: int = 0
    boosts: dict = field(default_factory=dict)
    pp: dict = field(default_factory=dict)
    entered_turn: int = 0
    protect_streak: int = 0
    choice_lock: str = ""
    item_used: bool = False

    @property
    def fainted(self) -> bool:
        return self.hp <= 0

    def eff_stat(self, k: str) -> float:
        v = self.stats[k]
        st = self.boosts.get(k, 0)
        v *= (2 + st) / 2 if st >= 0 else 2 / (2 - st)
        if k == "spe":
            if self.status == "par":
                v *= 0.5
            if self.item == "choicescarf":
                v *= 1.5
        if k == "spd" and self.item == "assaultvest":
            v *= 1.5
        return v

    def grounded(self) -> bool:
        return "flying" not in self.types and self.ability != "levitate"


def make_mon(card: dict) -> SimMon:
    """Battle-ready Pokemon from a card: base stats and types from the Showdown
    snapshot, real stats from the card's EVs / IVs / nature when it lists them."""
    entry = data.dex_lookup(card["species"])
    base = entry["stats"]
    stats = None
    if isinstance(card.get("evs"), dict):
        from agent.pokemon.model import _stats_from_spread

        stats = {k: int(v) for k, v in _stats_from_spread(base, card).items()}
    if not stats:
        physical = base["atk"] >= base["spa"]
        stats = calc_stats(base, base["spe"] >= 90, physical)
    m = SimMon(entry["name"], list(entry["types"]), stats, norm(card.get("item", "")), norm(card.get("ability", "")),
               [norm(x) for x in card["moves"]])
    m.hp = m.max_hp = stats["hp"]
    m.pp = {x: 16 for x in m.moves}
    return m


class Side:
    def __init__(self, team: list[SimMon], leads: list[str]) -> None:
        by = {m.species: m for m in team}
        order = [by[s] for s in leads] + [m for m in team if m.species not in leads]
        self.team = order
        self.active: list[SimMon | None] = [order[0], order[1]]
        self.tailwind = 0

    def bench(self) -> list[SimMon]:
        return [m for m in self.team if m not in self.active and not m.fainted]

    def alive(self) -> list[SimMon]:
        return [m for m in self.team if not m.fainted]


class Battle:
    def __init__(self, sides: list[Side], rng: random.Random) -> None:
        self.sides = sides
        self.rng = rng
        self.turn = 1
        self.trick_room = 0
        self.log: list[list[str]] = [[], []]  # per-player log since their last decision

    # ------------------------------------------------------------- logging
    def ident(self, side: int, mon: SimMon) -> str:
        s = self.sides[side]
        pos = "ab"[s.active.index(mon)] if mon in s.active else "a"
        return f"p{side + 1}{pos}: {mon.species}"

    def emit(self, line: str) -> None:
        for buf in self.log:
            buf.append(line)

    def hp_text(self, m: SimMon) -> str:
        if m.fainted:
            return "0 fnt"
        pct = max(1, math.ceil(100 * m.hp / m.max_hp))
        return f"{pct}/100" + (f" {m.status}" if m.status else "")

    # ------------------------------------------------------------- setup
    def start(self) -> None:
        for si, s in enumerate(self.sides):
            for m in s.active:
                if m:
                    self.emit(f"|switch|{self.ident(si, m)}|{m.species}, L50|{self.hp_text(m)}")
        for si, s in enumerate(self.sides):
            for m in s.active:
                if m:
                    self.on_entry(si, m)
        self.emit(f"|turn|{self.turn}")

    def on_entry(self, si: int, m: SimMon) -> None:
        m.entered_turn = self.turn
        if m.ability == "intimidate":
            for f in self.sides[1 - si].active:
                if f and not f.fainted and f.item != "clearamulet" and f.ability not in ("innerfocus", "clearbody"):
                    f.boosts["atk"] = max(-6, f.boosts.get("atk", 0) - 1)
                    self.emit(f"|-unboost|{self.ident(1 - si, f)}|atk|1")

    # ------------------------------------------------------------- views
    def foe_positions(self, si: int) -> dict[int, SimMon]:
        return {i + 1: m for i, m in enumerate(self.sides[1 - si].active) if m and not m.fainted}

    def move_options(self, si: int, slot: int) -> list[dict]:
        side = self.sides[si]
        m = side.active[slot]
        ally = side.active[1 - slot]
        foes = self.foe_positions(si)
        opts = []
        for mid in m.moves:
            if m.pp.get(mid, 0) <= 0:
                continue
            if m.choice_lock and mid != m.choice_lock:
                continue
            t, cat, bp, acc = move_info(mid)
            if mid in SELF_TARGET:
                targets = [{"target": 0, "side": "none", "species": None}]
            elif mid in ALLY_TARGET:
                targets = ([{"target": -(2 - slot), "side": "ally", "species": norm(ally.species)}]
                           if ally and not ally.fainted else [])
                if not targets:
                    continue
            elif mid in data.SPREAD_FOES or mid in data.SPREAD_ALL:
                targets = []
            else:
                targets = [{"target": p, "side": "opponent", "species": norm(f.species)} for p, f in foes.items()]
                if ally and not ally.fainted:
                    targets.insert(0, {"target": -(2 - slot), "side": "ally", "species": norm(ally.species)})
            opts.append({"type": "move", "move_id": mid, "base_power": bp, "category": cat, "move_type": t,
                         "current_pp": m.pp[mid], "accuracy": acc, "targets": [x["target"] for x in targets],
                         "target_options": targets})
        return opts

    def template(self, si: int, forced: list[bool], hp_mode: str) -> dict:
        side = self.sides[si]
        slots = []
        bench = side.bench()
        for slot in range(2):
            m = side.active[slot]
            if forced[slot]:
                opts = [{"type": "switch", "species": b.species} for b in bench] or [{"type": "pass"}]
                active = {}
            elif m is None or m.fainted:
                opts, active = [{"type": "pass"}], {}
            elif any(forced):
                opts, active = [{"type": "pass"}], {"species": m.species}
            else:
                opts = self.move_options(si, slot) + [{"type": "switch", "species": b.species} for b in bench]
                if not any(o["type"] == "move" for o in opts):
                    opts.append({"type": "move", "move_id": "struggle", "base_power": 50, "category": "physical",
                                 "move_type": "", "current_pp": 1, "accuracy": 100, "targets": [],
                                 "target_options": []})
                active = {"species": m.species}
            if hp_mode == "full" and active:
                active["condition"] = f"{m.hp}/{m.max_hp}" + (f" {m.status}" if m.status else "")
            if hp_mode == "full":
                for o in opts:
                    if o["type"] == "switch":
                        b = next(x for x in bench if x.species == o["species"])
                        o["condition"] = f"{b.hp}/{b.max_hp}"
            slots.append({"slot": slot, "board_position": -(slot + 1), "active": active,
                          "force_switch": forced[slot], "options": opts})
        return {"type": "doubles_turn", "slots": slots, "target_legend": {"1": "opp A", "2": "opp B"},
                "instructions": "Submit one action per slot."}

    def observation(self, si: int, hp_mode: str) -> dict:
        obs: dict = {"turn": self.turn}
        if hp_mode in ("full", "log"):
            obs["log"] = "\n".join(self.log[si])
        if hp_mode == "full":
            obs["opponent_side"] = [{"species": m.species, "condition": self.hp_text(m)}
                                    for m in self.sides[1 - si].active if m]
        self.log[si] = []
        return obs

    # ------------------------------------------------------------- validation
    @staticmethod
    def legal(template: dict, decision: dict) -> bool:
        try:
            if decision.get("type") != "doubles_turn":
                return False
            picks = [decision["slot_0"], decision["slot_1"]]
            for slot, ch in zip(template["slots"], picks):
                opts = slot["options"]
                if ch["type"] == "pass":
                    if not any(o["type"] == "pass" for o in opts):
                        return False
                elif ch["type"] == "switch":
                    if not any(o["type"] == "switch" and o["species"] == ch["species"] for o in opts):
                        return False
                elif ch["type"] == "move":
                    match = [o for o in opts if o["type"] == "move" and o["move_id"] == ch["move_id"]]
                    if not match:
                        return False
                    if match[0]["targets"] and ch.get("target") not in match[0]["targets"]:
                        return False
                else:
                    return False
            if picks[0]["type"] == picks[1]["type"] == "switch" and picks[0]["species"] == picks[1]["species"]:
                return False
            return True
        except (KeyError, TypeError, AttributeError):
            return False

    @staticmethod
    def default_choice(template: dict) -> dict:
        out, taken = [], None
        for slot in template["slots"]:
            ch = {"type": "pass"}
            for o in slot["options"]:
                if o["type"] == "move":
                    ch = {"type": "move", "move_id": o["move_id"]}
                    if o["targets"]:
                        ch["target"] = next((t for t in o["targets"] if t > 0), o["targets"][0])
                    break
            else:
                for o in slot["options"]:
                    if o["type"] == "switch" and o["species"] != taken:
                        ch, taken = {"type": "switch", "species": o["species"]}, o["species"]
                        break
            out.append(ch)
        return {"type": "doubles_turn", "slot_0": out[0], "slot_1": out[1]}

    # ------------------------------------------------------------- turn resolution
    def run_turn(self, choices: list[dict]) -> None:
        rng = self.rng
        actions = []  # (priority, speed, rand, si, slot, choice)
        for si in (0, 1):
            for slot in (0, 1):
                ch = choices[si][f"slot_{slot}"]
                m = self.sides[si].active[slot]
                if m is None or m.fainted or ch["type"] == "pass":
                    continue
                if ch["type"] == "switch":
                    prio = 7
                else:
                    mid = ch["move_id"]
                    prio = data.PRIORITY.get(mid, 0)
                    if mid in data.PROTECT:
                        prio = 4
                    elif mid in data.HELPING_HAND:
                        prio = 5
                    elif mid in data.REDIRECT:
                        prio = 2
                    elif mid in data.TRICK_ROOM:
                        prio = -7
                    if m.ability == "prankster" and move_info(mid)[1] == "status":
                        prio += 1
                actions.append([prio, 0.0, rng.random(), si, slot, ch, m])
        def spd(a):
            m = a[6]
            s = m.eff_stat("spe") * (2 if self.sides[a[3]].tailwind else 1)
            return -s if self.trick_room else s
        for a in actions:
            a[1] = spd(a)
        actions.sort(key=lambda a: (-a[0], -a[1], a[2]))
        self.protected: set[int] = set()
        self.redirect: dict[int, SimMon] = {}
        self.helped: set[int] = set()
        self.flinched: set[int] = set()
        moved: set[int] = set()
        # Protect streak bookkeeping: anyone not protecting this turn resets.
        protecting = {id(a[6]) for a in actions if a[5]["type"] == "move" and a[5]["move_id"] in data.PROTECT}
        for s in self.sides:
            for m in s.active:
                if m and id(m) not in protecting:
                    m.protect_streak = 0
        for a in actions:
            _, _, _, si, slot, ch, m = a
            side = self.sides[si]
            if m.fainted or side.active[slot] is not m:
                continue
            moved.add(id(m))
            if ch["type"] == "switch":
                incoming = next((b for b in side.bench() if b.species == ch["species"]), None)
                if incoming is None:
                    continue
                m.boosts, m.choice_lock, m.protect_streak = {}, "", 0
                side.active[slot] = incoming
                self.emit(f"|switch|{self.ident(si, incoming)}|{incoming.species}, L50|{self.hp_text(incoming)}")
                self.on_entry(si, incoming)
                continue
            self.use_move(si, slot, m, ch, moved)
        self.end_of_turn()

    def _can_act(self, si: int, m: SimMon) -> bool:
        if id(m) in self.flinched:
            self.emit(f"|cant|{self.ident(si, m)}|flinch")
            return False
        if m.status == "slp":
            if m.sleep_turns > 0:
                m.sleep_turns -= 1
                self.emit(f"|cant|{self.ident(si, m)}|slp")
                return False
            m.status = ""
            self.emit(f"|-curestatus|{self.ident(si, m)}|slp")
        if m.status == "par" and self.rng.random() < 0.25:
            self.emit(f"|cant|{self.ident(si, m)}|par")
            return False
        return True

    def use_move(self, si: int, slot: int, m: SimMon, ch: dict, moved: set) -> None:
        rng = self.rng
        mid = ch["move_id"]
        if not self._can_act(si, m):
            return
        if mid != "struggle":
            m.pp[mid] = m.pp.get(mid, 1) - 1
        if m.item in ("choicescarf", "choiceband", "choicespecs") and mid != "struggle":
            m.choice_lock = mid
        t, cat, bp, acc = move_info(mid) if mid != "struggle" else ("", "physical", 50, 100)
        side, foe_side = self.sides[si], self.sides[1 - si]
        ally = side.active[1 - slot]
        tgt_ident = ""
        target = ch.get("target")
        if isinstance(target, int) and target > 0:
            tm = foe_side.active[target - 1]
            if tm:
                tgt_ident = self.ident(1 - si, tm)
        elif isinstance(target, int) and target < 0 and ally:
            tgt_ident = self.ident(si, ally)
        self.emit(f"|move|{self.ident(si, m)}|{mid}|{tgt_ident}")
        # --- status / field moves
        if mid in data.PROTECT:
            if m.protect_streak and rng.random() > (1 / 3) ** m.protect_streak:
                self.emit(f"|-fail|{self.ident(si, m)}")
                m.protect_streak = 0
                return
            m.protect_streak += 1
            self.protected.add(id(m))
            return
        if mid in data.FIRST_TURN_ONLY and m.entered_turn != self.turn:
            self.emit(f"|-fail|{self.ident(si, m)}")
            return
        if mid in data.TAILWIND:
            if not side.tailwind:
                side.tailwind = 4
                self.emit(f"|-sidestart|p{si + 1}: side|move: Tailwind")
            return
        if mid in data.TRICK_ROOM:
            if self.trick_room:
                self.trick_room = 0
                self.emit("|-fieldend|move: Trick Room")
            else:
                self.trick_room = 5
                self.emit("|-fieldstart|move: Trick Room")
            return
        if mid in data.REDIRECT:
            self.redirect[1 - si] = (m, mid)  # attacks from the other side get pulled in
            return
        if mid in data.HELPING_HAND:
            if ally and not ally.fainted and id(ally) not in moved:
                self.helped.add(id(ally))
            return
        if mid in SETUP:
            for k, v in SETUP[mid].items():
                m.boosts[k] = max(-6, min(6, m.boosts.get(k, 0) + v))
                self.emit(f"|-{'boost' if v > 0 else 'unboost'}|{self.ident(si, m)}|{k}|{abs(v)}")
            return
        if mid in data.HEAL:
            m.hp = min(m.max_hp, m.hp + m.max_hp // 2)
            self.emit(f"|-heal|{self.ident(si, m)}|{self.hp_text(m)}")
            return
        if cat == "status":
            targets = self._targets(si, slot, m, mid, target)
            for tm, tsi in targets:
                if tsi != si and id(tm) in self.protected:
                    continue
                if acc < 100 and rng.random() * 100 >= acc:
                    self.emit(f"|-miss|{self.ident(si, m)}")
                    continue
                self._apply_status_move(si, mid, tm, tsi)
            return
        # --- damaging moves
        targets = self._targets(si, slot, m, mid, target)
        spread = len(targets) > 1
        for tm, tsi in targets:
            if tm.fainted:
                continue
            if tsi != si and id(tm) in self.protected:
                self.emit(f"|-activate|{self.ident(tsi, tm)}|move: Protect")
                continue
            if acc < 100 and rng.random() * 100 >= acc:
                self.emit(f"|-miss|{self.ident(si, m)}|{self.ident(tsi, tm)}")
                continue
            dmg = self._damage(m, mid, t, cat, bp, tm, spread)
            if dmg is None:
                self.emit(f"|-immune|{self.ident(tsi, tm)}")
                continue
            if id(m) in self.helped:
                dmg = int(dmg * 1.5)
            full = tm.hp == tm.max_hp
            if dmg >= tm.hp and full and tm.item == "focussash" and not tm.item_used:
                dmg = tm.hp - 1
                tm.item_used = True
                self.emit(f"|-enditem|{self.ident(tsi, tm)}|focussash")
            tm.hp = max(0, tm.hp - dmg)
            self.emit(f"|-damage|{self.ident(tsi, tm)}|{self.hp_text(tm)}")
            if mid in data.FAKE_OUT and id(tm) not in moved and "ghost" not in tm.types:
                self.flinched.add(id(tm))
            if mid in TARGET_DROP and not tm.fainted:
                for k, v in TARGET_DROP[mid].items():
                    if tm.item != "clearamulet":
                        tm.boosts[k] = max(-6, tm.boosts.get(k, 0) + v)
            if mid in RECOIL and RECOIL[mid]:
                m.hp = max(0, m.hp - int(dmg * RECOIL[mid]))
                self.emit(f"|-damage|{self.ident(si, m)}|{self.hp_text(m)}")
            if mid in DRAIN:
                m.hp = min(m.max_hp, m.hp + int(dmg * DRAIN[mid]))
                self.emit(f"|-heal|{self.ident(si, m)}|{self.hp_text(m)}")
            if m.item == "lifeorb" and not m.fainted:
                m.hp = max(0, m.hp - m.max_hp // 10)
                self.emit(f"|-damage|{self.ident(si, m)}|{self.hp_text(m)}")
            if tm.fainted:
                self.emit(f"|faint|{self.ident(tsi, tm)}")
            elif tm.item == "sitrusberry" and not tm.item_used and tm.hp <= tm.max_hp // 2:
                tm.hp = min(tm.max_hp, tm.hp + tm.max_hp // 4)
                tm.item_used = True
                self.emit(f"|-heal|{self.ident(tsi, tm)}|{self.hp_text(tm)}")
            if m.fainted:
                self.emit(f"|faint|{self.ident(si, m)}")
                break
        if mid in SELF_DROP and not m.fainted:
            for k, v in SELF_DROP[mid].items():
                m.boosts[k] = max(-6, m.boosts.get(k, 0) + v)

    def _targets(self, si: int, slot: int, m: SimMon, mid: str, target) -> list[tuple[SimMon, int]]:
        side, foe_side = self.sides[si], self.sides[1 - si]
        foes = [(f, 1 - si) for f in foe_side.active if f and not f.fainted]
        ally = side.active[1 - slot]
        if mid in data.SPREAD_FOES:
            return foes
        if mid in data.SPREAD_ALL:
            return foes + ([(ally, si)] if ally and not ally.fainted else [])
        if mid in SELF_TARGET:
            return [(m, si)]
        if isinstance(target, int) and target < 0:
            return [(ally, si)] if ally and not ally.fainted else []
        chosen = None
        if isinstance(target, int) and target > 0:
            f = foe_side.active[target - 1]
            if f and not f.fainted:
                chosen = f
        if chosen is None and foes:
            chosen = foes[0][0]  # retarget like Showdown when the target is gone
        red = self.redirect.get(si)
        if red is not None:
            red_mon, red_move = red
            powder_immune = red_move == "ragepowder" and ("grass" in m.types or m.item == "safetygoggles")
            if not red_mon.fainted and red_mon in foe_side.active and not powder_immune:
                chosen = red_mon
        return [(chosen, 1 - si)] if chosen else []

    def _apply_status_move(self, si: int, mid: str, tm: SimMon, tsi: int) -> None:
        if tm.status:
            return
        if mid in data.SLEEP:
            if mid in data.POWDER and ("grass" in tm.types or tm.item == "safetygoggles"):
                return
            tm.status, tm.sleep_turns = "slp", self.rng.randint(1, 3)
        elif mid in data.BURN:
            if "fire" in tm.types:
                return
            tm.status = "brn"
        elif mid in data.PARALYZE:
            if "electric" in tm.types or (mid == "thunderwave" and "ground" in tm.types):
                return
            tm.status = "par"
        else:
            return
        self.emit(f"|-status|{self.ident(tsi, tm)}|{tm.status}")

    def _damage(self, a: SimMon, mid: str, t: str, cat: str, bp: float, d: SimMon, spread: bool) -> int | None:
        eff = data.effectiveness(t, d.types, d.ability) if t else 1.0
        if t == "ground" and not d.grounded():
            eff = 0.0
        if eff == 0:
            return None
        if mid in data.FIXED_DAMAGE:
            return LEVEL
        if mid in data.HALF_HP:
            return max(1, d.hp // 2)
        if (not bp or bp <= 1) and mid in data.VARIABLE_POWER:
            bp = data.VARIABLE_POWER[mid]
        if mid in ("eruption", "waterspout", "dragonenergy"):
            bp = max(1, int(150 * a.hp / a.max_hp))
        hits = data.MULTI_HIT.get(mid, 1)
        if hits not in (1, 2, 3):
            hits = self.rng.choice([2, 3, 3, 4, 5]) if hits < 5 else 5
        physical = cat == "physical"
        atk = a.eff_stat("atk" if physical else "spa")
        if mid == "bodypress":
            atk = a.eff_stat("def")
        if mid == "foulplay":
            atk = d.eff_stat("atk")
        if physical and a.item == "choiceband" or not physical and a.item == "choicespecs":
            atk *= 1.5
        dfn = d.eff_stat("def" if physical or mid in ("psyshock",) else "spd")
        total = 0
        for _ in range(int(hits)):
            base = math.floor(math.floor(math.floor(2 * LEVEL / 5 + 2) * bp * atk / max(dfn, 1)) / 50) + 2
            mod = 0.75 if spread else 1.0
            crit = 1.5 if (mid in data.ALWAYS_CRIT or self.rng.random() < 1 / 24) else 1.0
            mod *= crit * self.rng.uniform(0.85, 1.0)
            if t in a.types:
                mod *= 1.5
            mod *= eff
            if physical and a.status == "brn":
                mod *= 0.5
            if a.item == "lifeorb":
                mod *= 1.3
            elif a.item == "expertbelt" and eff > 1:
                mod *= 1.2
            elif {"charcoal": "fire", "mysticwater": "water", "magnet": "electric", "miracleseed": "grass",
                  "blackglasses": "dark", "spelltag": "ghost", "fairyfeather": "fairy",
                  "dragonfang": "dragon"}.get(a.item) == t:
                mod *= 1.2
            total += max(1, int(base * mod))
        return total

    def end_of_turn(self) -> None:
        for si, s in enumerate(self.sides):
            for m in s.active:
                if not m or m.fainted:
                    continue
                if m.status == "brn":
                    m.hp = max(0, m.hp - max(1, m.max_hp // 16))
                    self.emit(f"|-damage|{self.ident(si, m)}|{self.hp_text(m)}")
                    if m.fainted:
                        self.emit(f"|faint|{self.ident(si, m)}")
                        continue
                if m.item == "leftovers" and m.hp < m.max_hp:
                    m.hp = min(m.max_hp, m.hp + max(1, m.max_hp // 16))
                    self.emit(f"|-heal|{self.ident(si, m)}|{self.hp_text(m)}")
            if s.tailwind:
                s.tailwind -= 1
                if not s.tailwind:
                    self.emit(f"|-sideend|p{si + 1}: side|move: Tailwind")
        if self.trick_room:
            self.trick_room -= 1
            if not self.trick_room:
                self.emit("|-fieldend|move: Trick Room")
        self.turn += 1

    def needs_replacement(self, si: int) -> list[bool]:
        s = self.sides[si]
        bench = s.bench()
        need = [bool(m is not None and m.fainted) for m in s.active]
        if not bench:
            return [False, False]
        if sum(need) > len(bench):  # only as many replacements as bench Pokémon
            first = need.index(True)
            need = [i == first for i in range(2)]
        return need

    def apply_replacements(self, si: int, choice: dict, forced: list[bool]) -> None:
        s = self.sides[si]
        for slot in (0, 1):
            if not forced[slot]:
                continue
            ch = choice[f"slot_{slot}"]
            pick = None
            if ch.get("type") == "switch":
                pick = next((b for b in s.bench() if b.species == ch["species"]), None)
            if pick is None:
                bench = s.bench()
                pick = bench[0] if bench else None
            if pick is None:
                continue
            s.active[slot] = pick
            self.emit(f"|switch|{self.ident(si, pick)}|{pick.species}, L50|{self.hp_text(pick)}")
            self.on_entry(si, pick)
        for slot in (0, 1):
            m = s.active[slot]
            if m is not None and m.fainted:
                s.active[slot] = None if not s.bench() else s.active[slot]

    def winner(self) -> int | None:
        alive = [len(s.alive()) for s in self.sides]
        if alive[0] == 0 and alive[1] == 0:
            return -1
        if alive[0] == 0:
            return 1
        if alive[1] == 0:
            return 0
        return None

    def tiebreak(self) -> int:
        score = [len(s.alive()) + sum(m.hp / m.max_hp for m in s.alive()) for s in self.sides]
        if abs(score[0] - score[1]) < 1e-9:
            return -1
        return 0 if score[0] > score[1] else 1
