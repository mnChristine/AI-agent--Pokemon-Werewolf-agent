"""Reference opponents and agent factories for the experiments."""

from __future__ import annotations

import os
import random

from agent.pokemon import data
from agent.pokemon.data import dex_lookup, norm

os.environ.setdefault("POKEMON_LOG", "0")


class RandomBot:
    """Uniformly random legal choices (sanity floor)."""

    def __init__(self, seed: int = 0) -> None:
        self.rng = random.Random(seed)

    def choose_action(self, state, ctx):
        a = state.legal_actions[0]
        if a.action_id == "select_lineup":
            roster = list(a.input["action"]["roster"])
            bring = self.rng.sample(roster, 4)
            return {"type": "select_lineup", "bring": bring, "leads": bring[:2]}
        if a.action_id == "doubles_turn":
            out, taken = [], None
            for slot in a.input["action"]["slots"]:
                opts = [o for o in slot["options"] if not (o["type"] == "switch" and o["species"] == taken)]
                o = self.rng.choice(opts)
                if o["type"] == "move":
                    ch = {"type": "move", "move_id": o["move_id"]}
                    if o["targets"]:
                        ch["target"] = self.rng.choice(o["targets"])
                elif o["type"] == "switch":
                    ch, taken = {"type": "switch", "species": o["species"]}, o["species"]
                else:
                    ch = {"type": "pass"}
                out.append(ch)
            return {"type": "doubles_turn", "slot_0": out[0], "slot_1": out[1]}
        return self.rng.choice(state.legal_actions)


def _bst(species: str) -> float:
    e = dex_lookup(species)
    return sum(e["stats"].values()) if e else 400


class GreedyBot:
    """A typical 'simple' opponent: drafts by base-stat total, brings the four
    strongest, and every turn each slot independently uses its highest
    (power x STAB x effectiveness x accuracy) attack on the best foe target.
    Never protects, never switches voluntarily."""

    def choose_action(self, state, ctx):
        a = state.legal_actions[0]
        if a.action_id.startswith("draft_pick:"):
            cards = {c["card_id"]: c for c in state.raw["observation"]["available_cards"]}
            return max(state.legal_actions, key=lambda x: _bst(cards[x.action_id.split(":", 1)[1]]["species"]))
        if a.action_id == "select_lineup":
            roster = sorted(a.input["action"]["roster"], key=_bst, reverse=True)
            return {"type": "select_lineup", "bring": roster[:4], "leads": roster[:2]}
        out, taken = [], None
        for slot in a.input["action"]["slots"]:
            me = dex_lookup((slot.get("active") or {}).get("species", ""))
            best, best_v = None, -1.0
            for o in slot["options"]:
                if o["type"] != "move" or o.get("category") == "status":
                    continue
                stab = 1.5 if me and o["move_type"] in me["types"] else 1.0
                spread = not o["targets"]
                if spread:
                    v = o["base_power"] * stab * o["accuracy"] / 100 * 1.4
                    if v > best_v:
                        best, best_v = {"type": "move", "move_id": o["move_id"]}, v
                for t in o.get("target_options") or []:
                    if t["side"] != "opponent":
                        continue
                    foe = dex_lookup(t["species"])
                    eff = data.effectiveness(o["move_type"], foe["types"]) if foe else 1.0
                    v = o["base_power"] * stab * eff * o["accuracy"] / 100
                    if v > best_v:
                        best, best_v = {"type": "move", "move_id": o["move_id"], "target": t["target"]}, v
            if best is None:
                for o in slot["options"]:
                    if o["type"] == "move":
                        best = {"type": "move", "move_id": o["move_id"]}
                        if o["targets"]:
                            best["target"] = next((t for t in o["targets"] if t > 0), o["targets"][0])
                        break
                    if o["type"] == "switch" and o["species"] != taken:
                        best, taken = {"type": "switch", "species": o["species"]}, o["species"]
                        break
            out.append(best or {"type": "pass"})
        return {"type": "doubles_turn", "slot_0": out[0], "slot_1": out[1]}


def factory(name: str, seed: int = 0):
    """name: A, B, C, D, E, greedy, random."""
    if name == "random":
        return lambda: RandomBot(seed)
    if name == "greedy":
        return GreedyBot
    if name == "A":
        from experiments.baselines.pokemon_a import PokemonAgent as AgentA

        return lambda: AgentA(seed=seed)
    if name == "V2":  # Agent D as shipped in 2.0.1 (hand-written knowledge tables)
        from experiments.baselines.pokemon_v2_0_1 import PokemonAgent as AgentV2

        return lambda: AgentV2(seed=seed)
    if name == "V3":  # Agent D+ as shipped in 3.0.0 (before the mechanics-coverage round)
        from experiments.baselines.pokemon_v3_0_0 import PokemonAgent as AgentV3

        return lambda: AgentV3(seed=seed)
    from agent.pokemon import PokemonAgent
    from agent.pokemon.config import CONFIGS

    cfg = CONFIGS[name]
    return lambda: PokemonAgent(seed=seed, config=cfg)
