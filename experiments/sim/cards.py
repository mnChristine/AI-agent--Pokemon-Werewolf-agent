"""Deterministic draft cards (species + item + ability + four moves) for the simulator."""

from __future__ import annotations

import random

from agent.pokemon import data
from agent.pokemon.data import DEX, MOVE_DB, norm
from agent.pokemon.draft import ROLE_HINTS

ROLE_MOVE = {"fakeout": "fakeout", "tailwind": "tailwind", "trickroom": "trickroom", "followme": "followme",
             "ragepowder": "ragepowder", "spore": "spore", "partingshot": "partingshot", "grassyglide": "grassyglide",
             "extremespeed": "extremespeed", "screens": "reflect", "veil": "auroraveil"}
EXTRA_MOVES = {
    "protect": ("normal", "status", 0, 100), "followme": ("normal", "status", 0, 100),
    "ragepowder": ("bug", "status", 0, 100), "helpinghand": ("normal", "status", 0, 100),
    "swordsdance": ("normal", "status", 0, 100), "nastyplot": ("dark", "status", 0, 100),
    "calmmind": ("psychic", "status", 0, 100), "dragondance": ("dragon", "status", 0, 100),
    "recover": ("normal", "status", 0, 100), "reflect": ("psychic", "status", 0, 100),
    "auroraveil": ("ice", "status", 0, 100), "wideguard": ("rock", "status", 0, 100),
}
ITEMS = ["sitrusberry", "lifeorb", "focussash", "choicescarf", "assaultvest", "leftovers", "choiceband",
         "choicespecs", "safetygoggles", "covertcloak", "expertbelt", "clearamulet", "mysticwater", "charcoal",
         "magnet", "miracleseed", "blackglasses", "spelltag", "fairyfeather", "dragonfang"]
EXCLUDE = {"smeargle", "pikachu", "glimmet", "palafin", "clefairy"}  # odd / unfinished movesets


def move_info(mid: str) -> tuple[str, str, int, int]:
    if mid in MOVE_DB:
        m = MOVE_DB[mid]
        return m["type"], m["category"], m["base_power"], m["accuracy"]
    return EXTRA_MOVES.get(mid, ("normal", "status", 0, 100))


def build_card(species: str, rng: random.Random) -> dict:
    entry = DEX[norm(species)]
    types = entry["types"]
    st = entry["stats"]
    cat = "physical" if st["atk"] >= st["spa"] else "special"
    key = norm(species)
    moves: list[str] = []
    for role in sorted(ROLE_HINTS.get(key, set())):
        mid = ROLE_MOVE.get(role)
        if mid and mid not in moves and len(moves) < 2:
            moves.append(mid)
    # Best STAB attack per type (prefer the matching category, sometimes a spread move).
    for t in types:
        pool = [(mid, m) for mid, m in MOVE_DB.items() if m["type"] == t and m["category"] == cat
                and m["base_power"] >= 55 and mid not in data.SELF_KO and mid not in data.RECHARGE_OR_CHARGE
                and mid not in data.FIRST_TURN_ONLY]
        if not pool:
            continue
        pool.sort(key=lambda x: x[1]["base_power"] * x[1]["accuracy"] / 100 * (1.1 if x[0] in data.SPREAD_FOES else 1),
                  reverse=True)
        pick = pool[0][0] if rng.random() < 0.7 or len(pool) == 1 else pool[1][0]
        if pick not in moves and len(moves) < 4:
            moves.append(pick)
    # Coverage of another type.
    others = [(mid, m) for mid, m in MOVE_DB.items() if m["type"] not in types and m["category"] == cat
              and 70 <= m["base_power"] <= 120 and mid not in data.SELF_KO and mid not in data.RECHARGE_OR_CHARGE
              and m["accuracy"] >= 85 and mid not in data.SPREAD_ALL and mid not in data.FIRST_TURN_ONLY]
    rng.shuffle(others)
    for mid, _ in others:
        if len(moves) >= 3:
            break
        if mid not in moves:
            moves.append(mid)
    extra = "protect" if rng.random() < 0.8 else rng.choice(["helpinghand", "swordsdance" if cat == "physical" else "nastyplot"])
    if extra not in moves:
        moves.append(extra)
    while len(moves) < 4:
        mid = rng.choice(list(MOVE_DB))
        if MOVE_DB[mid]["category"] == cat and mid not in moves and mid not in data.SELF_KO:
            moves.append(mid)
    ability = ("intimidate" if key in data.INTIMIDATE_SPECIES else "prankster" if key in data.PRANKSTER_SPECIES
               else "levitate" if key in data.LEVITATE_SPECIES else "")
    return {"species": entry["name"], "item": rng.choice(ITEMS), "ability": ability, "moves": moves[:4]}


def species_pool() -> list[str]:
    seen, names = set(), []
    for v in DEX.values():
        if v["name"] not in seen and norm(v["name"]) not in EXCLUDE:
            seen.add(v["name"])
            names.append(v["name"])
    return names


def draft_pool(seed: int, size: int = 18) -> list[dict]:
    rng = random.Random(seed)
    species = rng.sample(species_pool(), size)
    return [{"card_id": f"c{seed}_{i}", **build_card(s, random.Random(f"{seed}:{s}"))} for i, s in enumerate(species)]
