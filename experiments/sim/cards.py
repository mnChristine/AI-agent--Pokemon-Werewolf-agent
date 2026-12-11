"""Draft cards for the simulator.

Since 2.1.0 the simulator draws its 18-card pools from the REAL card sets
observed on the official server (``real_cards.json``: species, item, ability,
nature, EVs and four moves exactly as the server listed them). Move and
species facts come from the Pokemon Showdown snapshot (agent/pokemon/data.py);
nothing here is hand-written game data.
"""

from __future__ import annotations

import json
import random
from pathlib import Path

from agent.pokemon import data
from agent.pokemon.data import norm

REAL_CARDS = json.loads((Path(__file__).with_name("real_cards.json")).read_text(encoding="utf-8"))["cards"]


def move_info(mid: str) -> tuple[str, str, int, int]:
    """(type, category, base power, accuracy) from the Showdown snapshot."""
    m = data.move_info(mid)
    if m is None:
        return ("normal", "status", 0, 100)
    return m["type"], m["category"], m["base_power"], m["accuracy"]


def species_pool() -> list[str]:
    return sorted({c["species"] for c in REAL_CARDS})


def draft_pool(seed: int, size: int = 18) -> list[dict]:
    """`size` distinct real cards (fewer real cards than `size` -> all of them)."""
    rng = random.Random(seed)
    chosen = rng.sample(REAL_CARDS, min(size, len(REAL_CARDS)))
    return [{**c, "card_id": f"{c['card_id']}#{seed}", "moves": [norm(m) for m in c["moves"]]} for c in chosen]
