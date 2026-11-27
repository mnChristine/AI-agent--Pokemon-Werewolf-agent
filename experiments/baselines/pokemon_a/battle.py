"""Doubles-turn decision engine.

Pipeline for one turn:

1. Read the board from VERIFIED fields only (the doubles_turn template):
   each slot's ``active.species``, its ``options`` (moves with base_power /
   move_type / category / accuracy / targets / target_options, switches,
   pass) and the opponent species named in ``target_options``.
   Optional extras (HP, status, weather) are read from the observation when
   present and otherwise assumed neutral.
2. Generate candidate actions per slot (every move x every legal target,
   every switch, pass when offered) and give each a *standalone* value plus a
   per-foe expected damage vector.
3. Jointly score every (slot_0, slot_1) pair: damage on the same foe is
   summed and capped at its HP (focus fire vs overkill), knockout bonuses
   are counted once, Helping Hand multiplies the partner's damage, friendly
   fire is penalised unless the ally protects, two switches into the same
   Pokémon are forbidden.
4. Opponent modelling: each foe is assumed to aim at whichever of our two
   actives it damages more (soft-max split), which drives Protect, switching
   and "do I move before I'm knocked out?" checks.

Units: everything is in "percent of a Pokémon's max HP" (KO bonus included),
so damage and utility can be compared on one scale.
"""

from __future__ import annotations

import itertools
import random
from dataclasses import dataclass, field

from . import data
from .data import norm
from .engine import Field, attack_moves, best_damage, damage, matchup, moves_first
from .model import Mon, Move, build_mon, dicts, first, hp_fraction, read_move, species_of, status_of

KO_BASE = 35.0  # value of removing a foe, on top of the damage itself
TOP_K = 10  # candidates per slot kept for the joint search
NOISE = 1.5  # small random tie-breaker (keeps us from being 100% predictable)


@dataclass
class Cand:
    action: dict
    label: str
    value: float = 0.0  # standalone utility (non-damage effects, penalties)
    dmg: dict[int, float] = field(default_factory=dict)  # foe position -> fraction of max HP
    ally_dmg: float = 0.0
    kind: str = "move"  # move / protect / switch / pass / helpinghand / fakeout / redirect
    move_id: str = ""
    target: int | None = None


@dataclass
class Board:
    me: dict[int, Mon]  # slot (0/1) -> our active
    foes: dict[int, Mon]  # position (1/2) -> foe active
    bench: dict[str, Mon]  # species key -> our benched Pokémon
    field: Field
    threat: dict[tuple[int, int], float]  # (foe pos, my slot) -> expected damage fraction


# --------------------------------------------------------------------------
# Board reading
# --------------------------------------------------------------------------


def _foes_from_options(slots: list[dict]) -> dict[int, str]:
    foes: dict[int, str] = {}
    for slot in slots:
        for opt in slot.get("options") or []:
            for t in opt.get("target_options") or []:
                if t.get("side") == "opponent" and isinstance(t.get("target"), int) and t.get("species"):
                    foes.setdefault(t["target"], t["species"])
    return foes


def _find_in_observation(obs: object, species: str, prefer_opponent: bool) -> dict | None:
    """A dict in the observation describing `species` (with HP if possible)."""
    key = norm(species)
    best, best_score = None, -1
    stack = [("", obs)]
    while stack:
        path, node = stack.pop()
        if isinstance(node, dict):
            if norm(species_of(node)) == key:
                score = (2 if hp_fraction(node) is not None else 0)
                is_opp = any(w in path for w in ("opp", "foe", "enemy", "their"))
                if is_opp == prefer_opponent:
                    score += 3
                if score > best_score:
                    best, best_score = node, score
            for k, v in node.items():
                if isinstance(v, (dict, list)):
                    stack.append((path + "/" + str(k).lower(), v))
        elif isinstance(node, list):
            for v in node:
                if isinstance(v, (dict, list)):
                    stack.append((path, v))
    return best


def read_field(obs: object, memory) -> Field:
    f = Field()
    for d in dicts(obs):
        for k, v in d.items():
            lk = str(k).lower()
            if lk == "weather" and isinstance(v, str):
                f.weather = v
            elif lk in ("terrain", "field_terrain") and isinstance(v, str):
                f.terrain = v
            elif "trickroom" in norm(lk) and v:
                f.trick_room = True
            elif "tailwind" in norm(lk) and v:
                path_opp = "opp" in lk or "foe" in lk
                if path_opp:
                    f.opp_tailwind = True
                else:
                    f.my_tailwind = True
    # Fallback: our own bookkeeping of the moves we used.
    t = memory.turn
    if memory.trick_room_until >= t:
        f.trick_room = True
    if memory.tailwind_until >= t:
        f.my_tailwind = True
    return f


def read_board(slots: list[dict], obs: object, memory) -> Board:
    me: dict[int, Mon] = {}
    bench: dict[str, Mon] = {}
    for i, slot in enumerate(slots):
        active = slot.get("active") or {}
        sp = species_of(active)
        extra = _find_in_observation(obs, sp, prefer_opponent=False) if sp else None
        mon = build_mon(active if isinstance(active, dict) else {"species": sp}, memory.card(sp) or extra)
        if extra and hp_fraction(active) is None and hp_fraction(extra) is not None:
            mon.hp = hp_fraction(extra) or mon.hp
            mon.status = mon.status or status_of(extra)
        live = [read_move(o) for o in slot.get("options") or [] if o.get("type") == "move"]
        live = [m for m in live if m]
        if live:
            mon.moves = live
        me[i] = mon
        for opt in slot.get("options") or []:
            if opt.get("type") == "switch" and opt.get("species"):
                sp2 = opt["species"]
                src = _find_in_observation(obs, sp2, prefer_opponent=False)
                b = build_mon(opt if len(opt) > 2 else {"species": sp2}, memory.card(sp2) or src)
                if src and hp_fraction(src) is not None:
                    b.hp = hp_fraction(src) or b.hp
                bench[norm(sp2)] = b

    foes: dict[int, Mon] = {}
    for pos, sp in _foes_from_options(slots).items():
        src = _find_in_observation(obs, sp, prefer_opponent=True)
        mon = build_mon(src or {"species": sp}, memory.opp_card(sp))
        if src and hp_fraction(src) is not None:
            mon.hp = hp_fraction(src) or 0.0
        foes[pos] = mon
    if not foes:  # every move was targetless: still guess who is out there
        for pos, sp in memory.last_foes.items():
            foes[pos] = build_mon({"species": sp}, memory.opp_card(sp))
    memory.last_foes = {p: m.species for p, m in foes.items()}
    for mon in foes.values():
        memory.note_opponent_seen(mon.species)

    fld = read_field(obs, memory)
    threat = {}
    for pos, foe in foes.items():
        raw = {s: min(best_damage(foe, m, fld), 1.5) for s, m in me.items()}
        total = sum(raw.values()) or 1.0
        for s, d in raw.items():
            share = 0.25 + 0.75 * (d / total) if len(raw) > 1 else 1.0  # foes favour the target they hurt more
            threat[(pos, s)] = d * share
    return Board(me, foes, bench, fld, threat)


# --------------------------------------------------------------------------
# Candidate generation (per slot)
# --------------------------------------------------------------------------


def incoming(board: Board, slot: int) -> float:
    return sum(v for (pos, s), v in board.threat.items() if s == slot)


def _foe_threat_to_team(board: Board, pos: int) -> float:
    return sum(v for (p, s), v in board.threat.items() if p == pos)


def _move_candidates(board: Board, slot: int, opt: dict, memory) -> list[Cand]:
    mon = board.me[slot]
    ally_slot = 1 - slot
    ally = board.me.get(ally_slot)
    move = read_move(opt)
    if move is None:
        return []
    mid = move.id
    pp = opt.get("current_pp")
    if isinstance(pp, (int, float)) and pp <= 0:
        return []
    if opt.get("disabled") is True:
        return []
    targets = opt.get("targets") or []
    sides = {t.get("target"): t.get("side") for t in opt.get("target_options") or [] if isinstance(t, dict)}
    acc = min(move.accuracy, 100) / 100 if move.accuracy else 1.0
    if mid in ("blizzard",) and "snow" in norm(board.field.weather):
        acc = 1.0
    if mid in ("thunder", "hurricane") and "rain" in norm(board.field.weather):
        acc = 1.0
    prio = data.PRIORITY.get(mid, 0)
    if mid == "grassyglide" and norm(board.field.terrain).startswith("grassy"):
        prio = 1
    if norm(mon.ability) == "prankster" and move.category == "status":
        prio = max(prio, 1)
    danger = incoming(board, slot)
    first_turn = memory.is_first_turn(slot, mon.species)

    def side_of(t: int) -> str:
        if t in sides:
            return sides[t] or "none"
        if t > 0:
            return "opponent"
        if t < 0:
            return "self" if t == -(slot + 1) else "ally"
        return "none"

    def survive_factor(foe_pos_list: list[int]) -> float:
        """Chance we act before being KO'd (foes that outspeed and can KO us)."""
        f = 1.0
        for pos, foe in board.foes.items():
            if board.threat.get((pos, slot), 0) >= mon.hp and not moves_first(mon, foe, board.field, prio, 0):
                f *= 0.55
        return f

    out: list[Cand] = []
    target_list = targets if targets else [None]
    for t in target_list:
        side = side_of(t) if t is not None else "none"
        action = {"type": "move", "move_id": opt.get("move_id")}
        if targets:
            action["target"] = t
        label = f"{mid}->{side}:{t}"
        c = Cand(action, label, move_id=mid, target=t)

        # ---------- protection ----------
        if mid in data.PROTECT:
            c.kind = "protect"
            used_last = memory.protected_last_turn(mon.species)
            v = 0.9 * min(danger, mon.hp) * 100 - 14
            if danger >= mon.hp:
                v += 12
            if used_last:
                v = v * 0.3 - 20
            c.value = v
            out.append(c)
            continue
        if mid in data.WIDE_GUARD:
            spread_foes = sum(1 for f in board.foes.values() if f.has_move(data.SPREAD_FOES | data.SPREAD_ALL))
            c.value = 14 * spread_foes - 6
            out.append(c)
            continue

        # ---------- damaging moves ----------
        if move.is_damaging:
            if mid in data.FIRST_TURN_ONLY and not first_turn:
                c.value = -80  # fails after the first turn
                out.append(c)
                continue
            spread = mid in data.SPREAD_FOES or mid in data.SPREAD_ALL
            hit_positions: list[int]
            if spread or t is None:
                hit_positions = list(board.foes)
            elif side == "opponent":
                hit_positions = [t] if t in board.foes else []
            else:
                hit_positions = []
            sf = survive_factor(hit_positions) if prio <= 0 else 1.0
            for pos in hit_positions:
                foe = board.foes[pos]
                d = damage(mon, move, foe, board.field, spread=spread and len(board.foes) > 1)
                c.dmg[pos] = d * acc * sf
            # Friendly fire: an ally target or an all-adjacent spread move.
            if ally is not None and (side in ("ally", "self") and t is not None and t != 0 or mid in data.SPREAD_ALL):
                if side == "self":
                    c.value -= 200
                elif mid == "pollenpuff" and side == "ally":
                    c.value += 50 * max(0.0, 0.5 - ally.hp) + (5 if ally.hp < 0.75 else -10)
                else:
                    c.ally_dmg = damage(mon, move, ally, board.field, spread=mid in data.SPREAD_ALL) * acc
                    if side == "ally" and mid not in data.SPREAD_ALL:
                        c.value -= 40  # never deliberately hit our partner
            if mid in data.FAKE_OUT:
                c.kind = "fakeout"
                if hit_positions:
                    foe = board.foes[hit_positions[0]]
                    if "ghost" not in foe.types and norm(foe.ability) not in ("innerfocus", "armortail", "dazzling", "queenlymajesty"):
                        c.value += 22 + 0.55 * _foe_threat_to_team(board, hit_positions[0]) * 100
            if mid in data.SPEED_DROP:
                faster = sum(1 for p in hit_positions if not moves_first(mon, board.foes[p], board.field)
                             or not moves_first(board.me.get(ally_slot, mon), board.foes[p], board.field))
                c.value += 0 if board.field.trick_room else 7 * faster
            if mid == "snarl":
                c.value += 5 * sum(1 for p in hit_positions if not board.foes[p].physical)
            if mid in ("spiritbreak", "lunge", "breakingswipe"):
                c.value += 5 * sum(1 for p in hit_positions if board.foes[p].physical)
            if mid in data.SELF_KO:
                c.value -= 70 * mon.hp
            if mid in data.PIVOT and board.bench:
                c.value += 4
            if mid in ("closecombat", "overheat", "dracometeor", "leafstorm", "makeitrain", "headlongrush",
                       "superpower", "psychoboost", "armorcannon"):
                c.value -= 3  # self stat drops
            out.append(c)
            continue

        # ---------- status / support moves ----------
        c.kind = "status"
        foe = board.foes.get(t) if (t is not None and side == "opponent") else None
        if mid in data.TAILWIND:
            if board.field.my_tailwind or board.field.trick_room:
                c.value = -40
            else:
                slower = sum(1 for s, m in board.me.items() for f in board.foes.values() if not moves_first(m, f, board.field))
                c.value = 18 + 8 * slower
        elif mid in data.TRICK_ROOM:
            mine = sum(m.stat("spe") for m in board.me.values()) / max(len(board.me), 1)
            theirs = sum(f.stat("spe") for f in board.foes.values()) / max(len(board.foes), 1)
            if board.field.trick_room:
                c.value = 25 if mine > theirs else -60  # only reverse it if it hurts us
            else:
                c.value = 50 if mine < theirs - 10 else (5 if mine < theirs else -30)
        elif mid in data.REDIRECT:
            c.kind = "redirect"
            ally_danger = incoming(board, ally_slot) if ally else 0
            powder_proof = all("grass" in f.types for f in board.foes.values()) and mid == "ragepowder"
            c.value = -10 if powder_proof else 0.45 * min(ally_danger, 1.0) * 100 - 6
        elif mid in data.HELPING_HAND:
            c.kind = "helpinghand"
            c.value = -4  # its real value is added in the joint search
        elif mid in data.SLEEP:
            if foe is not None and not foe.status and not (mid in data.POWDER and "grass" in foe.types) \
                    and not norm(board.field.terrain).startswith(("electric", "misty")):
                c.value = (22 + 0.6 * _foe_threat_to_team(board, t) * 100) * data.SLEEP[mid] / 100
                if mid == "yawn":
                    c.value *= 0.5
            else:
                c.value = -25
        elif mid in data.BURN:
            if foe is not None and not foe.status and "fire" not in foe.types and foe.physical:
                c.value = (12 + 0.5 * _foe_threat_to_team(board, t) * 100) * acc
            else:
                c.value = -15
        elif mid in data.PARALYZE:
            ok = foe is not None and not foe.status and "electric" not in foe.types and not (
                mid == "thunderwave" and "ground" in foe.types)
            c.value = (10 + (10 if foe and not moves_first(mon, foe, board.field) else 0)) * acc if ok else -15
        elif mid in data.SETUP:
            times = memory.setup_count.get(norm(mon.species), 0)
            c.value = (20 - 40 * danger - 8 * times) if danger < 0.6 else -10
        elif mid in data.HEAL:
            c.value = 70 * max(0.0, 0.85 - mon.hp) - 6
        elif mid in data.SCREENS:
            c.value = 8 if mid not in memory.screens_used else -20
            if mid == "auroraveil" and "snow" not in norm(board.field.weather):
                c.value = -30
        elif mid in data.FIELD:
            c.value = 6 if mid not in memory.field_moves_used else -15
        elif mid in ("taunt", "encore", "imprison"):
            c.value = 8
        elif mid in ("partingshot", "nobleroar", "charm", "faketears", "featherdance", "eerieimpulse", "screech"):
            c.value = 8 + (4 if foe and foe.physical == (mid in ("partingshot", "charm", "featherdance", "nobleroar")) else 0)
        elif mid in ("afteryou", "instruct", "coaching", "decorate", "allyswitch"):
            c.value = 4
        else:
            c.value = 2
        if side == "ally" and mid not in (data.HELPING_HAND | data.SPEED_SUPPORT | data.HEAL | {"acupressure"}):
            c.value -= 30  # status moves aimed at our partner are almost always wrong
        out.append(c)
    return out


def slot_candidates(board: Board, slot: int, slot_def: dict, memory) -> list[Cand]:
    mon = board.me[slot]
    options = slot_def.get("options") or []
    forced = bool(slot_def.get("force_switch"))
    cands: list[Cand] = []
    for opt in options:
        kind = opt.get("type")
        if kind == "move":
            cands.extend(_move_candidates(board, slot, opt, memory))
        elif kind == "switch" and opt.get("species"):
            sp = opt["species"]
            b = board.bench.get(norm(sp)) or build_mon({"species": sp}, memory.card(sp))
            foes = list(board.foes.values())
            gain = matchup(b, foes, board.field) * (0.4 + 0.6 * b.hp)
            if forced:
                value = 50 + gain
            else:
                cur = matchup(mon, foes, board.field)
                value = 0.7 * (gain - cur) - 22  # a free switch costs a whole action
                if mon.status in ("slp", "tox") or mon.boosts and min(mon.boosts.values()) <= -2:
                    value += 10
            cands.append(Cand({"type": "switch", "species": sp}, f"switch->{sp}", value, kind="switch"))
        elif kind == "pass":
            cands.append(Cand({"type": "pass"}, "pass", -1.0 if not forced else 0.0, kind="pass"))
    # Keep the best few by a rough standalone score so the joint search stays small.
    def rough(c: Cand) -> float:
        return c.value + 100 * sum(min(d, board.foes[p].hp) for p, d in c.dmg.items()) - 100 * c.ally_dmg
    cands.sort(key=rough, reverse=True)
    return cands[:TOP_K] if len(cands) > TOP_K else cands


# --------------------------------------------------------------------------
# Joint search
# --------------------------------------------------------------------------


def joint_score(board: Board, c0: Cand, c1: Cand) -> float:
    if c0.kind == "switch" and c1.kind == "switch" and c0.action["species"] == c1.action["species"]:
        return float("-inf")
    pair = {0: c0, 1: c1}
    total = c0.value + c1.value
    # Helping Hand boosts the partner's damage by 50%.
    mult = {0: 1.5 if c1.kind == "helpinghand" else 1.0, 1: 1.5 if c0.kind == "helpinghand" else 1.0}
    if c0.kind == "helpinghand":
        total += 0 if c1.dmg else -10
    if c1.kind == "helpinghand":
        total += 0 if c0.dmg else -10
    for pos, foe in board.foes.items():
        dealt = sum(pair[s].dmg.get(pos, 0.0) * mult[s] for s in (0, 1))
        # A foe Fake-Outed by our partner can't redirect / protect matter is ignored; we just
        # credit damage up to its remaining HP (focus fire without overkill).
        hp = max(foe.hp, 0.01)
        total += 100 * min(dealt, hp)
        if dealt > 0:
            ko_p = max(0.0, min(1.0, (dealt / hp - 0.85) / 0.35))
            total += ko_p * (KO_BASE + 60 * _foe_threat_to_team(board, pos))
    # Friendly fire (cancelled if the partner protects).
    for s in (0, 1):
        other = 1 - s
        if pair[s].ally_dmg and other in board.me and pair[other].kind != "protect":
            ally = board.me[other]
            hit = min(pair[s].ally_dmg, ally.hp)
            total -= 130 * hit + (40 if pair[s].ally_dmg >= ally.hp else 0)
    if c0.kind == c1.kind == "fakeout" and c0.target == c1.target:
        total -= 30  # the second Fake Out on the same foe is wasted
    if c0.kind == c1.kind == "protect":
        total -= 8
    if c0.kind == c1.kind == "redirect":
        total -= 20
    return total


def _valid(c0: Cand, c1: Cand, slots: list[dict]) -> bool:
    if c0.kind == "switch" and c1.kind == "switch" and c0.action["species"] == c1.action["species"]:
        return False
    if c0.kind == c1.kind == "pass":
        all_pass = all(all(o.get("type") == "pass" for o in s.get("options") or []) for s in slots)
        return all_pass
    return True


def decide(template: dict, observation: object, memory, rng: random.Random | None = None) -> tuple[dict, list[str]]:
    """Return (doubles_turn action dict, human-readable notes for the log)."""
    rng = rng or random.Random()
    slots = sorted(template["slots"], key=lambda s: s.get("slot", 0))
    board = read_board(slots, observation, memory)
    per_slot = [slot_candidates(board, i, slots[i], memory) for i in range(2)]
    if not per_slot[0] or not per_slot[1]:
        raise ValueError("a slot has no candidate actions")
    scored = []
    for c0, c1 in itertools.product(per_slot[0], per_slot[1]):
        if not _valid(c0, c1, slots):
            continue
        s = joint_score(board, c0, c1) + rng.uniform(-NOISE, NOISE)
        scored.append((s, c0, c1))
    if not scored:
        raise ValueError("no valid action pair")
    scored.sort(key=lambda x: x[0], reverse=True)
    best, c0, c1 = scored[0]
    notes = [f"board me={[m.species for m in board.me.values()]} foes={ {p: m.species for p, m in board.foes.items()} }"]
    notes += [f"{s:7.1f}  {a.label} | {b.label}" for s, a, b in scored[:5]]
    memory.record_turn(board, c0, c1)
    return {"type": "doubles_turn", "slot_0": c0.action, "slot_1": c1.action}, notes
