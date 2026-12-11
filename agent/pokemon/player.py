"""PokemonAgent: the object the runtime calls for every Pokémon decision.

Responsibilities
* dispatch by phase: draft -> team_preview -> doubles battle;
* keep per-game memory (drafted cards, opponent picks, turn bookkeeping);
* **never send an illegal move**: every answer is checked against the
  server's template, and any exception or failed check falls back to a
  deterministic safe choice (same rules as examples/smoke_agent.py);
* stay far inside the clocks (pure-Python heuristics, typically < 50 ms);
* write a JSONL decision log (raw observation + top candidates) so the team
  can verify the real observation schema after the first test match.

Environment variables
* ``POKEMON_LOG_DIR``  where logs go (default ``logs/pokemon``)
* ``POKEMON_LOG=0``    turn logging off
* ``POKEMON_SEED``     fixed RNG seed (reproducible tie-breaks)
"""

from __future__ import annotations

import json
import os
import random
import re
import sys
import traceback
import time
from pathlib import Path
from typing import Any

from . import battle, data, draft, preview
from .config import CONFIGS, DEFAULT, AgentConfig
from .data import norm
from .llm_assist import LLMAssistant, LLMSettings
from .memory import BattleMemory
from .model import build_mon, dicts, first, species_of
from .opponent import OpponentModel
from .validation import DataLog, safe_print

_VERSION = "3.1.0"


class Budget:
    """Wall-clock budget for one decision. The battle clock is 55 s per
    decision with a 420 s bank; we cap ourselves far below that and also
    track our own cumulative thinking time so the bank can never run out."""

    def __init__(self, seconds: float) -> None:
        self.deadline = time.monotonic() + max(0.05, seconds)

    def remaining(self) -> float:
        return self.deadline - time.monotonic()


def _bounded(value, limit: int = 4000):
    """JSON-safe copy of a server value for the log, or a truncated string if it is large."""
    text = json.dumps(value, default=str)
    return json.loads(text) if len(text) <= limit else text[:limit] + "...(truncated)"


def _server_deadline_seconds(raw: dict) -> float | None:
    """Seconds left until the server's decision_deadline_at, if it sends one."""
    obs = raw.get("observation") if isinstance(raw, dict) else None
    value = first(obs, "decision_deadline_at") if isinstance(obs, dict) else None
    if not isinstance(value, str):
        return None
    try:
        from datetime import datetime, timezone

        dt = datetime.fromisoformat(value.replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return (dt - datetime.now(timezone.utc)).total_seconds()
    except ValueError:
        return None


class GameMemory:
    """Everything the agent remembers during ONE game (fresh per game)."""

    def __init__(self) -> None:
        self.cards: dict[str, dict] = {}  # card_id -> latest card dict seen
        self.my_card_ids: list[str] = []
        self.opp_card_ids: list[str] = []
        self.opp_preview: list[dict] = []  # opponent roster as shown at Team Preview (if shown)
        self.brought: list[str] = []
        self.pool_last: set[str] = set()
        self.setup_count: dict[str, int] = {}
        self.screens_used: set[str] = set()
        self.field_moves_used: set[str] = set()
        self.datalog = DataLog()
        self.battle = BattleMemory()
        self.opponent = OpponentModel()
        self.battle.listeners.append(self.opponent.observe)
        self.think_time = 0.0  # cumulative battle decision time (our share of the bank)
        self.last_prediction: dict | None = None
        self.llm_stats = {"calls": 0, "changed": 0, "errors": 0, "skipped": 0, "latency_ms": 0.0,
                          "tokens_in": 0, "tokens_out": 0, "cost_usd": 0.0}

    # ---- cards ----
    def _by_species(self, ids: list[str], species: str) -> dict | None:
        key = norm(species)
        for cid in ids:
            card = self.cards.get(cid)
            if card and norm(species_of(card)) == key:
                return card
        return None

    def card(self, species: str) -> dict | None:
        return self._by_species(self.my_card_ids, species)

    def opp_card(self, species: str) -> dict | None:
        card = self._by_species(self.opp_card_ids, species)
        if card is None:
            key = norm(species)
            card = next((c for c in self.opp_preview if norm(species_of(c)) == key), None)
        return card

    def my_cards(self) -> list[dict]:
        return [self.cards[c] for c in self.my_card_ids if c in self.cards]

    def opp_cards(self) -> list[dict]:
        return [self.cards[c] for c in self.opp_card_ids if c in self.cards]

    def opp_team(self) -> list[dict]:
        """Opponent roster as best known (draft picks, else Team Preview, else seen in battle)."""
        team = self.opp_cards() or list(self.opp_preview)
        known = {norm(species_of(c)) for c in team}
        for r in self.battle.foes.values():
            if norm(r.species) not in known:
                team.append({"species": r.species})
        return team

    # ---- battle API used by battle.py ----
    @property
    def turn(self) -> int:
        return self.battle.turn

    def is_first_turn(self, species: str) -> bool:
        return self.battle.is_first_turn(species)

    def protected_last_turn(self, species: str) -> bool:
        r = self.battle.known("me", species)
        return r is not None and r.protect_streak > 0

    def record_turn(self, board, c0, c1) -> None:
        forced = all(c.kind in ("switch", "pass") for c in (c0, c1))
        actions, species = {}, {}
        for slot, c in ((0, c0), (1, c1)):
            mon = board.me.get(slot)
            if mon is None:
                continue
            actions[slot], species[slot] = c.action, mon.species
            key = norm(mon.species)
            if c.move_id in battle.data.SETUP:
                self.setup_count[key] = self.setup_count.get(key, 0) + 1
            if c.move_id in battle.data.SCREENS:
                self.screens_used.add(c.move_id)
            if c.move_id in battle.data.FIELD:
                self.field_moves_used.add(c.move_id)
        self.battle.record_my_actions(actions, species)
        self.battle.end_decision(forced)


class PokemonAgent:
    def __init__(self, seed: int | None = None, config: AgentConfig | None = None) -> None:
        env_seed = os.environ.get("POKEMON_SEED")
        self.rng = random.Random(seed if seed is not None else (int(env_seed) if env_seed else None))
        self.config = config or CONFIGS.get(os.environ.get("POKEMON_AGENT_CONFIG", ""), DEFAULT)
        self.memory = GameMemory()
        self.memory.opponent.epsilon = self.config.opp_epsilon
        # Optional selective LLM assistance (default off; see llm_assist.py and .env.example).
        settings = LLMSettings.from_env()
        self.llm_mode = settings.mode
        self.memory.llm = LLMAssistant(settings) if settings.mode != "off" else None
        self.memory.llm_time_left = None
        self.log_enabled = os.environ.get("POKEMON_LOG", "1") != "0"
        self.log_dir = Path(os.environ.get("POKEMON_LOG_DIR", "logs/pokemon"))
        self._log_path: Path | None = None
        self._final_logged = False
        self._stateless_logged_at: int | None = None
        self.stats = {"decisions": 0, "fallbacks": 0, "max_ms": 0.0, "total_ms": 0.0}

    # ------------------------------------------------------------------
    def choose_action(self, state, context=None):
        started = time.monotonic()
        actions = list(getattr(state, "legal_actions", []) or [])
        raw = getattr(state, "raw", {}) or {}
        obs = raw.get("observation") if isinstance(raw.get("observation"), (dict, list)) else {}
        if not actions:
            raise ValueError("Pokémon agent called with no legal actions")
        first_action = actions[0]
        kind = first_action.action_id
        notes: list[str] = []
        info: dict = {}
        source = "strategy"
        try:
            if kind == "select_lineup":
                decision, notes = self._team_preview(first_action, obs)
                self._validate_lineup(decision, first_action)
            elif kind == "doubles_turn":
                template = first_action.input["action"]
                self.memory.llm_time_left = self._llm_time_left(raw, started)
                decision, notes, info = battle.decide(template, obs, self.memory, self.rng, self.config,
                                                      self._battle_budget(raw))
                self._validate_doubles(decision, template)
            elif kind.startswith("draft_pick:") or getattr(state, "phase", "") == "draft":
                decision, notes = self._draft(actions, obs)
            else:
                decision, source = actions[0], "first-legal (unknown action kind)"
        except Exception as exc:  # never lose a game to our own bug
            source = f"FALLBACK ({type(exc).__name__}: {exc})"
            info = {"traceback": traceback.format_exc(limit=6)}
            safe_print(f"[pokemon] {source}")
            decision = self._fallback(actions)
            self.stats["fallbacks"] += 1
        elapsed = time.monotonic() - started
        if kind == "doubles_turn":
            self.memory.think_time += elapsed
        self.stats["decisions"] += 1
        self.stats["total_ms"] += elapsed * 1000
        self.stats["max_ms"] = max(self.stats["max_ms"], elapsed * 1000)
        self._log(state, context, kind, decision, notes, source, elapsed, info)
        return decision

    # ------------------------------------------------------------------
    def on_action_result(self, result, context=None) -> None:
        """SDK hook: called after every play_action with the server's answer.

        While the game continues the answer carries the post-move state. Once the move
        ends the game, the SDK documents that the answer carries NO post-move state
        (runner.py: "once it's over ... it doesn't"), so an answer without a state and
        without an error is treated as the final one and logged with whatever terminal
        fields it has. The seat whose move did not end the game gets no final answer at
        all (the SDK reads the result itself), so only one seat may have this line; the
        authoritative outcome is always the console line / platform result."""
        try:
            if not isinstance(result, dict) or "error" in result:
                return
            has_state = isinstance(result.get("state"), dict)
            state = result["state"] if has_state else {}
            obs = state.get("observation") if isinstance(state.get("observation"), dict) else {}
            # Diagnostic (3.1.0): the two self-play matches after 3.0.0 produced no match_result
            # line, so record the SHAPE of every answer (no contents) to learn how the official
            # server reports the end of a battle.
            if self.log_enabled:
                self._write_log({
                    "kind": "action_result", "keys": sorted(result.keys())[:20], "has_state": has_state,
                    "state_keys": sorted(state.keys())[:30] if has_state else None,
                    "is_terminal": result.get("is_terminal", state.get("is_terminal")),
                    "status": result.get("status", state.get("status")), "phase": state.get("phase"),
                    "observation_type": type(state.get("observation")).__name__ if has_state else None,
                    "obs_finished": obs.get("finished"), "obs_won": obs.get("won"), "obs_lost": obs.get("lost"),
                    "obs_turn": obs.get("turn"), "waiting_for_action": obs.get("waiting_for_action"),
                }, context)
            finished = bool(obs.get("finished") or state.get("is_terminal") or result.get("is_terminal")
                            or result.get("status") in ("completed", "finished") or not has_state)
            if not finished or self._final_logged:
                return
            if has_state:
                self._final_logged = True
            elif self._stateless_logged_at == self.stats["decisions"]:
                return
            else:
                # A state-less answer is final per the SDK; if a decision still follows
                # (an unexpected server variant), the later match_result line supersedes it.
                self._stateless_logged_at = self.stats["decisions"]
            terminal = {k: result.get(k) for k in ("is_terminal", "returns", "termination_reason", "winner",
                                                    "winners", "outcome", "result", "verdicts") if k in result}
            entry = {
                "kind": "match_result",
                "source": "post-move state" if has_state else "final play_action answer (no state)",
                "result_keys": sorted(result.keys())[:40],
                "terminal_fields": _bounded(terminal),
                "won": obs.get("won"), "lost": obs.get("lost"), "finished": obs.get("finished"),
                "status": result.get("status") or state.get("status"),
                "turn": obs.get("turn"), "battle_tag": obs.get("battle_tag"),
                "decisions": self.stats["decisions"], "fallbacks": self.stats["fallbacks"],
                "mean_decision_ms": round(self.stats["total_ms"] / max(1, self.stats["decisions"]), 1),
                "max_decision_ms": round(self.stats["max_ms"], 1),
                "data_quality": self.memory.datalog.summary(),
                "opponent_model": self.memory.opponent.accuracy(),
                "llm": {"mode": self.llm_mode, **self.memory.llm_stats},
                "last_protocol_lines": (obs.get("protocol_log") or [])[-25:],
            }
            self._write_log(entry, context)
        except Exception as exc:  # logging must never break play
            safe_print(f"[pokemon] result log error: {exc}")

    def _llm_time_left(self, raw: dict, started: float) -> float | None:
        """Seconds an optional LLM call may use: the server's decision clock minus what we
        already spent, and at most a tenth of the remaining bank (+10 s). None = no clock info."""
        obs = raw.get("observation") if isinstance(raw, dict) else None
        clock = obs.get("clock") if isinstance(obs, dict) else None
        if not isinstance(clock, dict) or not isinstance(clock.get("decision_seconds_left"), (int, float)):
            return None
        t = float(clock["decision_seconds_left"]) - (time.monotonic() - started)
        bank = clock.get("bank_seconds_left")
        if isinstance(bank, (int, float)):
            t = min(t, float(bank) / 10.0 + 10.0)
        return t

    def _battle_budget(self, raw: dict) -> Budget:
        """min(config cap, server deadline - 5 s safety, a fair share of the 420 s bank).
        Uses the server's own clock when it sends one (verified field: observation.clock =
        {"decision_seconds_left", "bank_seconds_left"}); otherwise our own bookkeeping."""
        cap = self.config.time_cap_s
        server = _server_deadline_seconds(raw)
        if server is not None:
            cap = min(cap, server - 5.0)
        obs = raw.get("observation") if isinstance(raw, dict) else None
        clock = obs.get("clock") if isinstance(obs, dict) else None
        decision_left = clock.get("decision_seconds_left") if isinstance(clock, dict) else None
        bank = clock.get("bank_seconds_left") if isinstance(clock, dict) else None
        if isinstance(decision_left, (int, float)):
            cap = min(cap, float(decision_left) - 5.0)
        bank_left = float(bank) if isinstance(bank, (int, float)) else 420.0 - self.memory.think_time
        cap = min(cap, max(0.2, bank_left / 20.0))
        return Budget(cap)

    # ------------------------------------------------------------------
    # Draft
    # ------------------------------------------------------------------
    def _draft(self, actions, obs):
        mem = self.memory
        for d in dicts(obs):
            cid = d.get("card_id")
            if isinstance(cid, (str, int)) and species_of(d):
                old = mem.cards.get(str(cid), {})
                mem.cards[str(cid)] = {**old, **d}
        self._update_rosters(obs)
        offered: dict[str, dict] = {}
        for a in actions:
            if not a.action_id.startswith("draft_pick:"):
                continue
            cid = str((a.input.get("action") or {}).get("card_id") or a.action_id.split(":", 1)[1])
            card = mem.cards.get(cid) or {"card_id": cid, "species": _species_from_label(a.label) or cid}
            offered[a.action_id] = card
        if not offered:
            return actions[0], ["no draft_pick actions; first legal"]
        scores = draft.pick_scores(offered, mem.my_cards(), mem.opp_cards(), matchup_matrix=self.config.matchup_draft,
                                   log=mem.datalog)
        best_id = max(scores, key=scores.get)
        chosen = next(a for a in actions if a.action_id == best_id)
        cid = str(offered[best_id].get("card_id"))
        if cid not in mem.my_card_ids:
            mem.my_card_ids.append(cid)
        mem.cards.setdefault(cid, offered[best_id])
        ranked = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)[:6]
        notes = [f"{s:6.1f} {species_of(offered[a])}" for a, s in ranked]
        return chosen, notes

    def _update_rosters(self, obs) -> None:
        """Work out who owns which card, from `rosters` if readable, else by
        noticing cards that left the pool without us picking them."""
        mem = self.memory
        rosters = first(obs, "rosters") if isinstance(obs, dict) else None
        groups: list[list[str]] = []
        if isinstance(rosters, dict):
            groups = [_card_ids(v, mem) for v in rosters.values()]
        elif isinstance(rosters, list):
            groups = [_card_ids(v, mem) for v in rosters]
        mine = set(mem.my_card_ids)
        if groups:
            for g in groups:
                if g and not (set(g) & mine) and len(groups) >= 2:
                    for cid in g:
                        if cid not in mem.opp_card_ids:
                            mem.opp_card_ids.append(cid)
                elif set(g) & mine:
                    for cid in g:  # trust the server's view of our own roster
                        if cid not in mem.my_card_ids:
                            mem.my_card_ids.append(cid)
        pool = set()
        avail = first(obs, "available_cards") if isinstance(obs, dict) else None
        if isinstance(avail, list):
            pool = {str(c.get("card_id")) for c in avail if isinstance(c, dict) and c.get("card_id") is not None}
        if mem.pool_last and pool:
            for cid in mem.pool_last - pool:
                if cid not in mem.my_card_ids and cid not in mem.opp_card_ids:
                    mem.opp_card_ids.append(cid)
        if pool:
            mem.pool_last = pool

    # ------------------------------------------------------------------
    # Team preview
    # ------------------------------------------------------------------
    def _team_preview(self, action, obs):
        mem = self.memory
        template = action.input["action"]
        roster = [s for s in template["roster"] if isinstance(s, str)]
        bring = int(template.get("bring_count") or 4)
        leads = int(template.get("lead_count") or 2)
        mons = {}
        for sp in roster:
            src = _find_species(obs, sp, opponent=False)
            mons[sp] = build_mon(src or {"species": sp}, mem.card(sp), log=mem.datalog)
        foe_cards = mem.opp_cards()
        if not foe_cards:
            mem.opp_preview = _opponent_roster(obs, roster)
            foe_cards = mem.opp_preview
        foes = [build_mon(c, foe=True, log=mem.datalog) for c in foe_cards]
        chosen, lead, score, top = preview.choose_lineup(roster, mons, foes, bring, leads,
                                                        robust=self.config.matchup_draft)
        mem.brought = list(chosen)
        mem.battle.register_team("me", chosen)
        mem.battle.register_team("foe", [f.species for f in foes])
        notes = [f"foes={[f.species for f in foes]}"] + [f"{s:6.1f} bring={b} leads={l}" for s, b, l in top]
        return {"type": "select_lineup", "bring": chosen, "leads": lead}, notes

    # ------------------------------------------------------------------
    # Validation & fallback
    # ------------------------------------------------------------------
    @staticmethod
    def _validate_lineup(decision, action) -> None:
        t = action.input["action"]
        roster = set(t["roster"])
        n_bring, n_lead = int(t.get("bring_count") or 4), int(t.get("lead_count") or 2)
        b, l = decision["bring"], decision["leads"]
        if len(b) != n_bring or len(set(b)) != n_bring or not set(b) <= roster:
            raise ValueError(f"bad bring {b}")
        if len(l) != n_lead or len(set(l)) != n_lead or not set(l) <= set(b):
            raise ValueError(f"bad leads {l}")

    @staticmethod
    def _validate_doubles(decision, template) -> None:
        slots = sorted(template["slots"], key=lambda s: s.get("slot", 0))
        chosen = [decision["slot_0"], decision["slot_1"]]
        for slot, ch in zip(slots, chosen):
            opts = slot.get("options") or []
            if ch["type"] == "pass":
                if not any(o.get("type") == "pass" for o in opts):
                    raise ValueError("pass not offered")
            elif ch["type"] == "switch":
                if not any(o.get("type") == "switch" and o.get("species") == ch["species"] for o in opts):
                    raise ValueError(f"switch {ch['species']} not offered")
            elif ch["type"] == "move":
                match = [o for o in opts if o.get("type") == "move" and o.get("move_id") == ch["move_id"]]
                if not match:
                    raise ValueError(f"move {ch['move_id']} not offered")
                targets = match[0].get("targets") or []
                if targets and ch.get("target") not in targets:
                    raise ValueError(f"target {ch.get('target')} illegal for {ch['move_id']}")
                if not targets and "target" in ch:
                    raise ValueError("target sent for a targetless move")
            else:
                raise ValueError(f"unknown slot action {ch}")
        if chosen[0]["type"] == chosen[1]["type"] == "switch" and chosen[0]["species"] == chosen[1]["species"]:
            raise ValueError("double switch into the same Pokémon")

    @staticmethod
    def _fallback(actions):
        """Deterministic, always-valid choice (the smoke agent's rules)."""
        first_action = actions[0]
        kind = first_action.action_id
        if kind == "select_lineup":
            roster = list(dict.fromkeys(first_action.input["action"]["roster"]))
            return {"type": "select_lineup", "bring": roster[:4], "leads": roster[:2]}
        if kind == "doubles_turn":
            slots = sorted(first_action.input["action"]["slots"], key=lambda s: s.get("slot", 0))
            out, taken = [], None
            for slot in slots:
                opts = slot.get("options") or []
                choice = None
                if {o.get("type") for o in opts} != {"pass"}:
                    for o in opts:
                        if o.get("type") == "move":
                            choice = {"type": "move", "move_id": o["move_id"]}
                            ts = [t for t in (o.get("targets") if isinstance(o.get("targets"), list) else [])
                                  if isinstance(t, int) and not isinstance(t, bool)]
                            if ts:
                                choice["target"] = next((t for t in ts if t > 0), ts[0])
                            break
                    if choice is None:
                        for o in opts:
                            if o.get("type") == "switch" and o.get("species") != taken:
                                choice = {"type": "switch", "species": o["species"]}
                                taken = o["species"]
                                break
                out.append(choice or {"type": "pass"})
            return {"type": "doubles_turn", "slot_0": out[0], "slot_1": out[1]}
        return first_action

    # ------------------------------------------------------------------
    def _log(self, state, context, kind, decision, notes, source, elapsed, info=None) -> None:
        warnings = self.memory.datalog.drain()
        if not self.log_enabled:
            return
        raw = getattr(state, "raw", {}) or {}
        entry = {
            "agent_version": _VERSION,
            "agent_config": self.config.name,
            "llm_mode": self.llm_mode,
            "showdown_data_commit": data.SHOWDOWN_COMMIT,
            "phase": getattr(state, "phase", ""),
            "kind": kind,
            "turn": self.memory.turn,
            "elapsed_ms": round(elapsed * 1000, 1),
            "source": source,
            "decision": decision if isinstance(decision, dict) else getattr(decision, "action_id", str(decision)),
            "top_candidates": notes,
            "info": info or {},
            "data_warnings": warnings,
            "data_quality": self.memory.datalog.summary(),
            "opponent_model": self.memory.opponent.accuracy() if kind == "doubles_turn" else None,
            "memory": self.memory.battle.snapshot() if kind == "doubles_turn" else None,
            "observation": raw.get("observation"),
            "legal_actions": [getattr(a, "raw", {}) for a in getattr(state, "legal_actions", [])][:40],
        }
        self._write_log(entry, context, state)

    def _write_log(self, entry: dict, context=None, state=None) -> None:
        if not self.log_enabled:
            return
        try:
            if self._log_path is None:
                self.log_dir.mkdir(parents=True, exist_ok=True)
                sid = getattr(context, "session_id", None) or getattr(state, "session_id", "") or "game"
                seat = getattr(context, "seat_position", None)
                if seat is None:
                    seat = getattr(context, "agent_id", None)
                if seat is not None:
                    sid = f"{sid}_seat{seat}"  # self-play: one file per seat
                sid = re.sub(r"[^A-Za-z0-9._-]", "_", str(sid))[:120]  # valid file name on Windows too
                self._log_path = self.log_dir / f"{sid}.jsonl"
            entry = {"time": time.strftime("%Y-%m-%dT%H:%M:%S"), **entry}
            with self._log_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(entry, default=str) + "\n")
        except Exception as exc:  # logging must never break play
            safe_print(f"[pokemon] log error: {exc}")


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------


def _species_from_label(label: Any) -> str:
    if isinstance(label, str) and label.lower().startswith("draft "):
        rest = label[6:].strip()
        return rest.split("(")[0].split(" - ")[0].strip()
    return ""


def _card_ids(group: Any, mem: GameMemory) -> list[str]:
    out = []
    items = group if isinstance(group, list) else (first(group, "cards", "roster", "picks") if isinstance(group, dict) else None)
    for item in items or []:
        if isinstance(item, dict) and item.get("card_id") is not None:
            cid = str(item["card_id"])
            mem.cards[cid] = {**mem.cards.get(cid, {}), **item}
            out.append(cid)
        elif isinstance(item, (str, int)) and str(item) in mem.cards:
            out.append(str(item))
    return out


def _find_species(obs: Any, species: str, opponent: bool) -> dict | None:
    return battle._find_in_observation(obs, species, prefer_opponent=opponent)


def _opponent_roster(obs: Any, my_roster: list[str]) -> list[dict]:
    """Opponent species from a Team Preview observation, if it shows them."""
    mine = {norm(s) for s in my_roster}
    found: list[dict] = []
    stack = [("", obs)]
    while stack:
        path, node = stack.pop()
        if isinstance(node, dict):
            for k, v in node.items():
                stack.append((path + "/" + str(k).lower(), v))
        elif isinstance(node, list):
            if any(w in path for w in ("opp", "foe", "enemy", "their")):
                for v in node:
                    sp = species_of(v) if isinstance(v, (dict, str)) else ""
                    if sp and norm(sp) not in {norm(species_of(f)) for f in found}:
                        found.append(v if isinstance(v, dict) else {"species": v})
            else:
                for v in node:
                    stack.append((path, v))
    return [f for f in found if norm(species_of(f)) not in mine or len(found) <= 6][:6]
