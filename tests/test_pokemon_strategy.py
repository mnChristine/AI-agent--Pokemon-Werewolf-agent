"""Tests for agent/pokemon (draft, team preview, doubles engine, safety).

Payload shapes copy the ones the SDK's own tests confirm against GameAPI
(tests/test_llm_agent.py, tests/test_smoke_agent.py). Lightweight fakes are
used for GameState/LegalAction so these tests need no network packages.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field

import pytest

from agent.pokemon import PokemonAgent
from agent.pokemon.player import GameMemory as Memory


@dataclass
class FakeAction:
    action_id: str
    label: str | None = None
    input: dict = field(default_factory=dict)
    raw: dict = field(default_factory=dict)


@dataclass
class FakeState:
    legal_actions: list
    phase: str = "moving"
    raw: dict = field(default_factory=dict)
    session_id: str = "test"
    game_name: str = "pokemon_vgc_doubles_draft"


@dataclass
class Ctx:
    game_type: str = "pokemon_vgc_doubles_draft"
    session_id: str = "test"


CTX = Ctx()


@pytest.fixture(autouse=True)
def _no_logs(monkeypatch, tmp_path):
    monkeypatch.setenv("POKEMON_LOG_DIR", str(tmp_path))
    monkeypatch.setenv("POKEMON_LOG", "1")  # the fuzz test reads these logs


def agent() -> PokemonAgent:
    return PokemonAgent(seed=1)


# ---------------------------------------------------------------- builders

def draft_state(cards, rosters=None):
    actions = [FakeAction(f"draft_pick:{c['card_id']}", f"Draft {c['card_id']}",
                          {"action_id": f"draft_pick:{c['card_id']}", "action": {"type": "draft_pick", "card_id": c["card_id"]}})
               for c in cards]
    obs = {"phase": "draft", "available_cards": cards, "rosters": rosters or {}}
    return FakeState(actions, "draft", {"observation": obs})


def lineup_state(roster, obs=None):
    t = {"type": "select_lineup", "roster": roster, "bring_count": 4, "lead_count": 2, "instructions": "..."}
    return FakeState([FakeAction("select_lineup", "select_lineup", {"action_id": "select_lineup", "action": t})],
                     "team_preview", {"observation": obs or {"turn": 0}})


def move(mid, mtype, cat, bp, targets, acc=100):
    sides = {1: "opponent", 2: "opponent", -1: "ally", -2: "ally", 0: "none"}
    return {"type": "move", "move_id": mid, "base_power": bp, "category": cat, "move_type": mtype,
            "current_pp": 10, "accuracy": acc, "targets": [t for t, _ in targets],
            "target_options": [{"target": t, "side": s if s else sides[t], "species": sp} for t, sp, s in
                               [(t, sp, None) for t, sp in targets]]}


def foe_targets(a="fluttermane", b="ironhands", ally=None, ally_pos=-2):
    out = [(1, a), (2, b)]
    if ally:
        out.insert(0, (ally_pos, ally))
    return out


def doubles_state(slot0_opts, slot1_opts, active=("Incineroar", "Rillaboom"), forced=(False, False)):
    slots = [
        {"slot": 0, "board_position": -1, "active": {"species": active[0]}, "force_switch": forced[0], "options": slot0_opts},
        {"slot": 1, "board_position": -2, "active": {"species": active[1]}, "force_switch": forced[1], "options": slot1_opts},
    ]
    t = {"type": "doubles_turn", "slots": slots, "target_legend": {"1": "opp A"}, "instructions": "..."}
    return FakeState([FakeAction("doubles_turn", "doubles_turn", {"action_id": "doubles_turn", "action": t})],
                     "moving", {"observation": {"turn": 1}})


PROTECT = {"type": "move", "move_id": "protect", "base_power": 0, "category": "status", "move_type": "normal",
           "current_pp": 10, "accuracy": 100, "targets": [0], "target_options": [{"target": 0, "side": "none", "species": None}]}
PASS = {"type": "pass"}


# ---------------------------------------------------------------- draft

def test_draft_prefers_strong_doubles_mon():
    cards = [{"card_id": "a", "species": "Pikachu"}, {"card_id": "b", "species": "Incineroar"},
             {"card_id": "c", "species": "Smeargle"}]
    d = agent().choose_action(draft_state(cards), CTX)
    assert d.action_id == "draft_pick:b"


def test_draft_avoids_stacking_a_weakness():
    a = agent()
    mem = a.memory
    # We already own two Pokémon weak to Ice/Fairy-ish overlap: Garchomp + Landorus-T (both 4x/2x weak to Ice).
    mem.cards.update({"x": {"card_id": "x", "species": "Garchomp"}, "y": {"card_id": "y", "species": "Landorus-Therian"},
                      "z": {"card_id": "z", "species": "Dragonite"}})
    mem.my_card_ids = ["x", "y", "z"]
    cards = [{"card_id": "s", "species": "Salamence"}, {"card_id": "h", "species": "Heatran"}]
    d = a.choose_action(draft_state(cards), CTX)
    assert d.action_id == "draft_pick:h"  # resists Ice/Fairy/Dragon instead of a fourth Ice-weak dragon


def test_draft_tracks_opponent_picks_from_pool():
    a = agent()
    cards = [{"card_id": str(i), "species": s} for i, s in enumerate(["Incineroar", "Rillaboom", "Amoonguss", "Tornadus"])]
    pick = a.choose_action(draft_state(cards), CTX).action_id.split(":")[1]
    remaining = [c for c in cards if c["card_id"] != pick]
    taken_by_opp = remaining.pop(0)
    a.choose_action(draft_state(remaining), CTX)
    assert taken_by_opp["card_id"] in a.memory.opp_card_ids
    assert pick in a.memory.my_card_ids


# ---------------------------------------------------------------- team preview

ROSTER = ["Incineroar", "Rillaboom", "Urshifu", "Amoonguss", "Tornadus", "Flutter Mane"]


def test_lineup_is_valid_and_deterministic():
    d = agent().choose_action(lineup_state(ROSTER), CTX)
    assert d["type"] == "select_lineup"
    assert len(set(d["bring"])) == 4 and set(d["bring"]) <= set(ROSTER)
    assert len(set(d["leads"])) == 2 and set(d["leads"]) <= set(d["bring"])
    assert d == agent().choose_action(lineup_state(ROSTER), CTX)


def test_lineup_uses_drafted_opponents():
    a = agent()
    a.memory.cards = {f"o{i}": {"card_id": f"o{i}", "species": s} for i, s in
                      enumerate(["Kyogre", "Pelipper", "Urshifu-Rapid-Strike", "Iron Bundle", "Walking Wake", "Archaludon"])}
    a.memory.opp_card_ids = list(a.memory.cards)
    d = a.choose_action(lineup_state(ROSTER), CTX)
    assert "Rillaboom" in d["bring"] or "Amoonguss" in d["bring"]  # Grass answers to a rain/water team


# ---------------------------------------------------------------- battle

def test_never_hits_ally_with_single_target_attack():
    ff = move("flareblitz", "fire", "physical", 120, foe_targets("ironhands", "fluttermane", ally="rillaboom"))
    wh = move("woodhammer", "grass", "physical", 120, [(1, "ironhands"), (2, "fluttermane"), (-1, "incineroar")])
    d = agent().choose_action(doubles_state([ff, PROTECT], [wh, PROTECT]), CTX)
    for slot in ("slot_0", "slot_1"):
        if d[slot]["type"] == "move" and d[slot]["move_id"] != "protect":
            assert d[slot]["target"] > 0


def test_super_effective_target_is_chosen():
    # Knock Off (Dark) vs Flutter Mane (Fairy resists) or Gholdengo (Ghost, weak) -> Gholdengo.
    ko = move("knockoff", "dark", "physical", 65, foe_targets("fluttermane", "gholdengo"))
    d = agent().choose_action(doubles_state([ko], [PROTECT]), CTX)
    assert d["slot_0"] == {"type": "move", "move_id": "knockoff", "target": 2}


def test_earthquake_not_used_when_it_hits_weak_ally_for_little_gain():
    eq = move("earthquake", "ground", "physical", 100, [])
    rock = move("rockslide", "rock", "physical", 75, [])
    # Foes resist / are neutral to Ground; our ally Heatran is 4x weak to it.
    tb = move("flashcannon", "steel", "special", 80, foe_targets("amoonguss", "ogerpon"))
    d = agent().choose_action(doubles_state([eq, rock], [tb], active=("Garchomp", "Heatran")), CTX)
    assert d["slot_0"]["move_id"] == "rockslide"


def test_earthquake_plus_ally_protect_combo():
    eq = move("earthquake", "ground", "physical", 100, [])
    rock = move("rockslide", "rock", "physical", 75, [])
    tb = move("flashcannon", "steel", "special", 80, foe_targets("gholdengo", "ragingbolt"))
    d = agent().choose_action(doubles_state([eq, rock], [tb, PROTECT], active=("Garchomp", "Heatran")), CTX)
    if d["slot_0"]["move_id"] == "earthquake":
        assert d["slot_1"]["move_id"] == "protect"  # friendly fire only together with the ally's Protect


def test_targetless_move_sends_no_target():
    eq = move("heatwave", "fire", "special", 95, [])
    d = agent().choose_action(doubles_state([eq], [PROTECT], active=("Charizard", "Rillaboom")), CTX)
    assert d["slot_0"] == {"type": "move", "move_id": "heatwave"}


def test_fake_out_only_on_first_turn():
    a = agent()
    fo = move("fakeout", "normal", "physical", 40, foe_targets("dondozo", "ironhands"))
    fb = move("flareblitz", "fire", "physical", 120, foe_targets("dondozo", "ironhands"))
    gg = move("grassyglide", "grass", "physical", 55, foe_targets("dondozo", "ironhands"))
    used = [a.choose_action(doubles_state([fo, fb], [gg]), CTX)["slot_0"]["move_id"] for _ in range(3)]
    assert used[0] == "fakeout"
    assert "fakeout" not in used[1:]


def test_no_double_protect_in_a_row():
    a = agent()
    sludge = move("sludgebomb", "poison", "special", 90, foe_targets("chiyu", "urshifu"))
    flare = move("flareblitz", "fire", "physical", 120, foe_targets("chiyu", "urshifu"))
    picks = [a.choose_action(doubles_state([PROTECT, sludge], [PROTECT, flare], active=("Amoonguss", "Incineroar")), CTX)
             for _ in range(2)]
    both = [all(p[s]["move_id"] == "protect" for s in ("slot_0", "slot_1")) for p in picks]
    assert not all(both)  # never a double Protect two turns running (the second would fail 2/3 of the time)


def test_forced_double_switch_uses_two_different_pokemon():
    sw = [{"type": "switch", "species": "Amoonguss"}, {"type": "switch", "species": "Tornadus"}]
    d = agent().choose_action(doubles_state(sw, list(sw), forced=(True, True)), CTX)
    assert d["slot_0"]["type"] == d["slot_1"]["type"] == "switch"
    assert d["slot_0"]["species"] != d["slot_1"]["species"]


def test_pass_when_only_option():
    sw = [{"type": "switch", "species": "Amoonguss"}]
    d = agent().choose_action(doubles_state(sw, [PASS], forced=(True, False)), CTX)
    assert d["slot_1"] == {"type": "pass"} and d["slot_0"]["species"] == "Amoonguss"


def test_focus_fire_to_secure_ko():
    # Two moderate hits on the frail Flutter Mane KO it together; split damage KOs nothing.
    a = move("ironhead", "steel", "physical", 80, foe_targets("fluttermane", "dondozo"))
    b = move("gigatonhammer", "steel", "physical", 160, foe_targets("fluttermane", "dondozo"))
    d = agent().choose_action(doubles_state([a], [b], active=("Kingambit", "Tinkaton")), CTX)
    assert d["slot_0"]["target"] == 1 or d["slot_1"]["target"] == 1


# ---------------------------------------------------------------- safety

SPECIES = ["incineroar", "rillaboom", "fluttermane", "ironhands", "amoonguss", "tornadus", "chiyu", "urshifu",
           "gholdengo", "dondozo", "unknownmon"]
MOVES = [("flareblitz", "fire", "physical", 120), ("protect", "normal", "status", 0), ("fakeout", "normal", "physical", 40),
         ("earthquake", "ground", "physical", 100), ("spore", "grass", "status", 0), ("tailwind", "flying", "status", 0),
         ("trickroom", "psychic", "status", 0), ("helpinghand", "normal", "status", 0), ("pollenpuff", "bug", "special", 90),
         ("moonblast", "fairy", "special", 95), ("weirdmove", "", "status", 0), ("lowkick", "fighting", "physical", 0)]


def _random_slot(rng, slot):
    opts = []
    forced = rng.random() < 0.15
    if not forced:
        for mid, t, c, bp in rng.sample(MOVES, 4):
            kind = rng.choice(["foes", "none", "ally", "all"])
            if mid in ("protect", "tailwind", "trickroom") or kind == "none":
                tg = [(0, None)] if rng.random() < 0.5 else []
            elif mid == "helpinghand":
                tg = [(-(2 - slot), rng.choice(SPECIES))]
            else:
                tg = [(1, rng.choice(SPECIES)), (2, rng.choice(SPECIES))][: rng.randint(1, 2)]
                if kind in ("ally", "all"):
                    tg.append((-(2 - slot), rng.choice(SPECIES)))
            m = move(mid, t, c, bp, [(x, y) for x, y in tg])
            if tg == [(0, None)]:
                m["target_options"] = [{"target": 0, "side": "none", "species": None}]
            opts.append(m)
    for sp in rng.sample(["Amoonguss", "Tornadus", "Urshifu"], rng.randint(0, 2)):
        opts.append({"type": "switch", "species": sp})
    if not any(o["type"] == "move" for o in opts):
        opts.append(PASS)  # Showdown offers pass when a slot has nothing else to do
    return opts, forced


def test_fuzz_every_answer_is_legal_and_strategy_never_falls_back(tmp_path, monkeypatch):
    import json
    rng = random.Random(7)
    a = agent()
    for _ in range(400):
        (o0, f0), (o1, f1) = _random_slot(rng, 0), _random_slot(rng, 1)
        state = doubles_state(o0, o1, active=(rng.choice(SPECIES), rng.choice(SPECIES)), forced=(f0, f1))
        d = a.choose_action(state, CTX)
        PokemonAgent._validate_doubles(d, state.legal_actions[0].input["action"])
    logs = [json.loads(line) for p in tmp_path.glob("*.jsonl") for line in p.read_text().splitlines()]
    fallbacks = [e for e in logs if e["source"] != "strategy"]
    assert not fallbacks, fallbacks[:2]
    assert max(e["elapsed_ms"] for e in logs) < 1500


def test_garbage_template_falls_back_to_a_legal_answer():
    state = doubles_state([{"type": "move", "move_id": "x", "targets": "bad"}], [PASS])
    d = agent().choose_action(state, CTX)
    assert d["type"] == "doubles_turn"


def test_memory_is_fresh_per_agent():
    assert Memory().turn == 0 and agent().memory is not agent().memory


# ---------------------------------------------------------------- router

def test_router_sends_pokemon_to_pokemon_agent_and_werewolf_elsewhere():
    from agent.agent import TeamAgent
    from agent.pokemon import PokemonAgent
    from agent.werewolf import WerewolfAgent

    t = TeamAgent()
    d = t.choose_action(lineup_state(ROSTER), CTX)
    assert d["type"] == "select_lineup"
    assert isinstance(t._delegate(CTX), PokemonAgent)
    w = TeamAgent()
    assert isinstance(w._delegate(Ctx(game_type="werewolf")), WerewolfAgent)  # the specialist, not a placeholder
