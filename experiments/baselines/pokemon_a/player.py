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
import sys
import time
from pathlib import Path
from typing import Any

from . import battle, draft, preview
from .data import norm
from .model import build_mon, dicts, first, species_of

PROTECT_MEMORY = 1  # turns


class Memory:
    def __init__(self) -> None:
        self.cards: dict[str, dict] = {}  # card_id -> latest card dict seen
        self.my_card_ids: list[str] = []
        self.opp_card_ids: list[str] = []
        self.pool_last: set[str] = set()
        self.turn = 0
        self.on_field: dict[int, tuple[str, int]] = {}
        self.protect_turn: dict[str, int] = {}
        self.setup_count: dict[str, int] = {}
        self.tailwind_until = -1
        self.trick_room_until = -1
        self.screens_used: set[str] = set()
        self.field_moves_used: set[str] = set()
        self.last_foes: dict[int, str] = {}
        self.opp_seen: set[str] = set()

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
        return self._by_species(self.opp_card_ids, species)

    def my_cards(self) -> list[dict]:
        return [self.cards[c] for c in self.my_card_ids if c in self.cards]

    def opp_cards(self) -> list[dict]:
        return [self.cards[c] for c in self.opp_card_ids if c in self.cards]

    def note_opponent_seen(self, species: str) -> None:
        self.opp_seen.add(norm(species))

    # ---- battle bookkeeping ----
    def begin_turn(self, slots: list[dict]) -> None:
        for i, slot in enumerate(slots):
            sp = norm(species_of(slot.get("active") or {}))
            if sp and (i not in self.on_field or self.on_field[i][0] != sp):
                self.on_field[i] = (sp, self.turn)

    def is_first_turn(self, slot: int, species: str) -> bool:
        entry = self.on_field.get(slot)
        return entry is None or (entry[0] == norm(species) and entry[1] == self.turn)

    def protected_last_turn(self, species: str) -> bool:
        t = self.protect_turn.get(norm(species))
        return t is not None and self.turn - t <= PROTECT_MEMORY

    def record_turn(self, board, c0, c1) -> None:
        forced = all(c.kind in ("switch", "pass") for c in (c0, c1))
        for slot, c in ((0, c0), (1, c1)):
            mon = board.me.get(slot)
            if mon is None:
                continue
            key = norm(mon.species)
            mid = c.move_id
            if c.kind == "protect":
                self.protect_turn[key] = self.turn
            if mid == "tailwind":
                self.tailwind_until = self.turn + 3
            if mid == "trickroom":
                self.trick_room_until = -1 if board.field.trick_room else self.turn + 4
            if mid in battle.data.SETUP:
                self.setup_count[key] = self.setup_count.get(key, 0) + 1
            if mid in battle.data.SCREENS:
                self.screens_used.add(mid)
            if mid in battle.data.FIELD:
                self.field_moves_used.add(mid)
            if c.kind == "switch":
                self.on_field.pop(slot, None)
        if not forced:
            self.turn += 1


class PokemonAgent:
    def __init__(self, seed: int | None = None) -> None:
        env_seed = os.environ.get("POKEMON_SEED")
        self.rng = random.Random(seed if seed is not None else (int(env_seed) if env_seed else None))
        self.memory = Memory()
        self.log_enabled = os.environ.get("POKEMON_LOG", "1") != "0"
        self.log_dir = Path(os.environ.get("POKEMON_LOG_DIR", "logs/pokemon"))
        self._log_path: Path | None = None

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
        source = "strategy"
        try:
            if kind == "select_lineup":
                decision, notes = self._team_preview(first_action, obs)
                self._validate_lineup(decision, first_action)
            elif kind == "doubles_turn":
                template = first_action.input["action"]
                self.memory.begin_turn(sorted(template["slots"], key=lambda s: s.get("slot", 0)))
                decision, notes = battle.decide(template, obs, self.memory, self.rng)
                self._validate_doubles(decision, template)
            elif kind.startswith("draft_pick:") or getattr(state, "phase", "") == "draft":
                decision, notes = self._draft(actions, obs)
            else:
                decision, source = actions[0], "first-legal (unknown action kind)"
        except Exception as exc:  # never lose a game to our own bug
            source = f"FALLBACK ({type(exc).__name__}: {exc})"
            print(f"[pokemon] {source}", file=sys.stderr)
            decision = self._fallback(actions)
        elapsed = time.monotonic() - started
        self._log(state, context, kind, decision, notes, source, elapsed)
        return decision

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
        scores = draft.pick_scores(offered, mem.my_cards(), mem.opp_cards())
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
        template = action.input["action"]
        roster = [s for s in template["roster"] if isinstance(s, str)]
        bring = int(template.get("bring_count") or 4)
        leads = int(template.get("lead_count") or 2)
        mons = {}
        for sp in roster:
            src = _find_species(obs, sp, opponent=False)
            mons[sp] = build_mon(src or {"species": sp}, self.memory.card(sp))
        foe_cards = self.memory.opp_cards()
        foes = [build_mon(c) for c in foe_cards]
        if not foes:
            foes = [build_mon(d) for d in _opponent_roster(obs, roster)]
        chosen, lead, score, top = preview.choose_lineup(roster, mons, foes, bring, leads)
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
    def _log(self, state, context, kind, decision, notes, source, elapsed) -> None:
        if not self.log_enabled:
            return
        try:
            if self._log_path is None:
                self.log_dir.mkdir(parents=True, exist_ok=True)
                sid = getattr(context, "session_id", None) or getattr(state, "session_id", "") or "game"
                self._log_path = self.log_dir / f"{sid}.jsonl"
            raw = getattr(state, "raw", {}) or {}
            entry = {
                "time": time.strftime("%Y-%m-%dT%H:%M:%S"),
                "phase": getattr(state, "phase", ""),
                "kind": kind,
                "turn": self.memory.turn,
                "elapsed_ms": round(elapsed * 1000, 1),
                "source": source,
                "decision": decision if isinstance(decision, dict) else getattr(decision, "action_id", str(decision)),
                "top_candidates": notes,
                "observation": raw.get("observation"),
                "legal_actions": [getattr(a, "raw", {}) for a in getattr(state, "legal_actions", [])][:40],
            }
            with self._log_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(entry, default=str) + "\n")
        except Exception as exc:  # logging must never break play
            print(f"[pokemon] log error: {exc}", file=sys.stderr)


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------


def _species_from_label(label: Any) -> str:
    if isinstance(label, str) and label.lower().startswith("draft "):
        rest = label[6:].strip()
        return rest.split("(")[0].split(" - ")[0].strip()
    return ""


def _card_ids(group: Any, mem: Memory) -> list[str]:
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
