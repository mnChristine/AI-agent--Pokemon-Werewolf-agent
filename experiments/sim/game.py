"""Run one full game (draft -> team preview -> doubles battle) between two
agents through the SAME choose_action(state, context) interface the
tournament runtime uses, with server-shaped payloads.

Observation modes (the real server's observation schema is unverified, so
agents are tested under several):
  hp_mode   "full"    our HP in the template + opponent HP in the observation + battle log
            "log"     only a Showdown-style battle log in the observation
            "minimal" no HP anywhere and no log (template only)
  card_mode "rich"    draft cards carry item, ability and moves
            "minimal" draft cards carry only card_id, species and item
"""

from __future__ import annotations

import random
import time
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Any, Callable

from .cards import draft_pool
from .engine import Battle, Side, make_mon

SNAKE = [0, 1, 1, 0, 0, 1, 1, 0, 0, 1, 1, 0]
MAX_TURNS = 30


@dataclass
class LegalAction:
    action_id: str
    label: str | None = None
    input: dict = field(default_factory=dict)
    raw: dict = field(default_factory=dict)


@dataclass
class State:
    legal_actions: list
    phase: str
    raw: dict
    session_id: str
    game_name: str = "pokemon_vgc_doubles_draft"


@dataclass
class Context:
    session_id: str
    game_type: str = "pokemon_vgc_doubles_draft"
    seat_position: int = 0
    tournament_id: None = None
    agent_id: str = ""


@dataclass
class PlayerStats:
    latencies: list = field(default_factory=list)
    invalid: int = 0
    errors: int = 0
    timeouts: int = 0


def _deadline(seconds: float) -> str:
    return (datetime.now(timezone.utc) + timedelta(seconds=seconds)).isoformat()


def _card_view(card: dict, card_mode: str) -> dict:
    if card_mode == "rich":
        return dict(card)
    return {"card_id": card["card_id"], "species": card["species"], "item": card["item"]}


def _call(agent, state: State, ctx: Context, stats: PlayerStats, limit_s: float):
    t = time.perf_counter()
    try:
        out = agent.choose_action(state, ctx)
    except Exception:  # an agent crash must not crash the experiment
        stats.errors += 1
        out = None
    dt = time.perf_counter() - t
    stats.latencies.append(dt)
    if dt > limit_s:
        stats.timeouts += 1
    return out


def play(seed: int, factories: list[Callable[[], Any]], hp_mode: str = "log", card_mode: str = "rich") -> dict:
    rng = random.Random(seed)
    agents = [f() for f in factories]
    ctxs = [Context(f"sim{seed}-p{i + 1}", seat_position=i) for i in range(2)]
    stats = [PlayerStats(), PlayerStats()]

    # ---------------- draft
    pool = draft_pool(seed)
    rosters: list[list[dict]] = [[], []]
    for pi in SNAKE:
        items = {c["item"] for c in rosters[pi]}
        offered = [c for c in pool if c["item"] not in items] or list(pool)
        actions = [LegalAction(f"draft_pick:{c['card_id']}", f"Draft {c['card_id']}",
                               {"action_id": f"draft_pick:{c['card_id']}",
                                "action": {"type": "draft_pick", "card_id": c["card_id"]}}) for c in offered]
        obs = {"phase": "draft", "available_cards": [_card_view(c, card_mode) for c in pool],
               "rosters": {f"p{i + 1}": [_card_view(c, card_mode) for c in rosters[i]] for i in range(2)},
               "decision_deadline_at": _deadline(15)}
        out = _call(agents[pi], State(actions, "draft", {"observation": obs}, ctxs[pi].session_id), ctxs[pi],
                    stats[pi], 15.0)
        aid = getattr(out, "action_id", out if isinstance(out, str) else None)
        card = next((c for c in offered if f"draft_pick:{c['card_id']}" == aid), None)
        if card is None:
            stats[pi].invalid += 1
            card = rng.choice(offered)  # the server picks a random legal card on a bad / late pick
        rosters[pi].append(card)
        pool.remove(card)

    # ---------------- team preview
    sides = []
    for pi in (0, 1):
        roster = [c["species"] for c in rosters[pi]]
        template = {"type": "select_lineup", "roster": roster, "bring_count": 4, "lead_count": 2,
                    "instructions": "Choose exactly 4 to bring and 2 of them to lead."}
        obs = {"phase": "team_preview", "opponent_roster": [{"species": c["species"]} for c in rosters[1 - pi]]}
        state = State([LegalAction("select_lineup", "select_lineup", {"action_id": "select_lineup", "action": template})],
                      "team_preview", {"observation": obs}, ctxs[pi].session_id)
        out = _call(agents[pi], state, ctxs[pi], stats[pi], 90.0)
        ok = (isinstance(out, dict) and len(set(out.get("bring", []))) == 4 and set(out["bring"]) <= set(roster)
              and len(set(out.get("leads", []))) == 2 and set(out["leads"]) <= set(out["bring"]))
        if not ok:
            stats[pi].invalid += 1
            out = {"bring": roster[:4], "leads": roster[:2]}
        team = [make_mon(next(c for c in rosters[pi] if c["species"] == s)) for s in out["bring"]]
        sides.append(Side(team, out["leads"]))

    # ---------------- battle
    battle = Battle(sides, rng)
    battle.start()
    winner = None
    while battle.turn <= MAX_TURNS:
        choices = []
        for pi in (0, 1):
            template = battle.template(pi, [False, False], hp_mode)
            obs = battle.observation(pi, hp_mode)
            state = State([LegalAction("doubles_turn", "doubles_turn", {"action_id": "doubles_turn", "action": template})],
                          "moving", {"observation": obs}, ctxs[pi].session_id)
            out = _call(agents[pi], state, ctxs[pi], stats[pi], 55.0)
            if not (isinstance(out, dict) and Battle.legal(template, out)):
                stats[pi].invalid += 1
                out = Battle.default_choice(template)
            choices.append(out)
        battle.run_turn(choices)
        winner = battle.winner()
        if winner is not None:
            break
        for pi in (0, 1):
            need = battle.needs_replacement(pi)
            if any(need):
                template = battle.template(pi, need, hp_mode)
                obs = battle.observation(pi, hp_mode)
                state = State([LegalAction("doubles_turn", "doubles_turn",
                                           {"action_id": "doubles_turn", "action": template})],
                              "moving", {"observation": obs}, ctxs[pi].session_id)
                out = _call(agents[pi], state, ctxs[pi], stats[pi], 55.0)
                if not (isinstance(out, dict) and Battle.legal(template, out)):
                    stats[pi].invalid += 1
                    out = Battle.default_choice(template)
                battle.apply_replacements(pi, out, need)
    if winner is None:
        winner = battle.tiebreak()
    from .bots import _bst

    result = {"seed": seed, "winner": winner, "turns": battle.turn, "players": [],
              "brought": [[m.species for m in side.team] for side in sides],
              "brought_bst": [sum(_bst(m.species) for m in side.team) for side in sides],
              "alive_end": [len(side.alive()) for side in sides]}
    for pi in (0, 1):
        a = agents[pi]
        extra = {}
        mem = getattr(a, "memory", None)
        if mem is not None and hasattr(mem, "opponent"):
            extra["opp_model"] = mem.opponent.accuracy()
        if mem is not None and hasattr(mem, "datalog"):
            extra["data"] = mem.datalog.summary()
        if hasattr(a, "stats"):
            extra["fallbacks"] = a.stats.get("fallbacks", 0)
        s = stats[pi]
        result["players"].append({"decisions": len(s.latencies), "mean_ms": 1000 * sum(s.latencies) / max(1, len(s.latencies)),
                                  "max_ms": 1000 * max(s.latencies or [0]), "invalid": s.invalid, "errors": s.errors,
                                  "timeouts": s.timeouts, **extra})
    return result
