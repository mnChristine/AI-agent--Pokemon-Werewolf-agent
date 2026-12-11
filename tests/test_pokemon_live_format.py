"""Regression tests for the LIVE server payload format, taken from the first
real test match (2026-11-27). Each test pins one field shape the local
simulator did not have."""

from __future__ import annotations

import pytest

from agent.pokemon import PokemonAgent, battle
from agent.pokemon.memory import BattleMemory
from agent.pokemon.model import build_mon, hp_fraction, read_move
from tests.test_pokemon_strategy import CTX, doubles_state


@pytest.fixture(autouse=True)
def _logs(monkeypatch, tmp_path):
    monkeypatch.setenv("POKEMON_LOG_DIR", str(tmp_path))


LIVE_MOVE = {"type": "move", "move_id": "wavecrash", "base_power": 120, "category": "PHYSICAL", "move_type": "WATER",
             "current_pp": 16, "accuracy": 1.0, "targets": [-1, 1, 2],
             "target_options": [{"target": -1, "side": "ally", "species": "landorustherian"},
                                {"target": 1, "side": "opponent", "species": "ironhands"},
                                {"target": 2, "side": "opponent", "species": "tornadus"}]}
LIVE_PROTECT = {"type": "move", "move_id": "protect", "base_power": 0, "category": "STATUS", "move_type": "NORMAL",
                "current_pp": 15, "accuracy": 1.0, "targets": [0], "target_options": [{"target": 0, "side": "none", "species": None}]}


def test_accuracy_fraction_from_live_server_means_percent():
    m = read_move(LIVE_MOVE)
    assert m.accuracy == 100.0 and m.type == "water" and m.category == "physical"
    assert read_move({**LIVE_MOVE, "accuracy": 0.9}).accuracy == pytest.approx(90.0)
    assert read_move({**LIVE_MOVE, "accuracy": 85}).accuracy == 85.0  # old 0-100 scale still works


def test_live_hp_fields_and_unknown_hp_at_team_preview():
    assert hp_fraction({"current_hp": 164, "max_hp": 164, "current_hp_fraction": 1.0}) == 1.0
    assert hp_fraction({"current_hp": 42, "max_hp": 100}) == pytest.approx(0.42)
    # Opponent at Team Preview: HP is not known yet, it is NOT fainted.
    assert hp_fraction({"current_hp": 0, "max_hp": 0, "current_hp_fraction": 0, "fainted": False}) is None


def test_unknown_item_placeholder_is_not_an_item():
    mon = build_mon({"species": "ironhands", "item": "unknown_item", "ability": None})
    assert mon.item == "" and "item" not in mon.sources


def test_card_evs_and_nature_give_real_stats():
    card = {"species": "Iron Hands", "nature": "Adamant", "level": 50, "evs": {"hp": 236, "atk": 252, "spe": 20}, "ivs": {}}
    mon = build_mon(card)
    assert mon.actual["hp"] == 259  # matches max_hp the live server reported for this exact card
    assert mon.actual["atk"] == int(((2 * 140 + 31 + 63) * 50 // 100 + 5) * 1.1)  # 211
    assert mon.stat("atk") == mon.actual["atk"]


def test_display_name_maps_to_form_species_in_memory():
    bm = BattleMemory()
    obs = {
        "team": {"p2: Landorus": {"species": "landorustherian", "name": "Landorus", "current_hp": 164, "max_hp": 164,
                                  "current_hp_fraction": 1.0}},
        "opponent_team": {"p1: Indeedee": {"species": "indeedeef", "name": "Indeedee", "current_hp": 100,
                                           "max_hp": 100, "current_hp_fraction": 1.0, "moves": ["psychic"]}},
        "protocol_log": ["|switch|p1a: Indeedee|Indeedee-F, L50, F|100/100", "|switch|p2a: Landorus|Landorus-Therian, L50, M|164/164",
                         "|-damage|p1a: Indeedee|68/100"],
    }
    bm.sync([], obs)
    assert set(bm.foes) == {"indeedeef"} and set(bm.mine) == {"landorustherian"}  # no stray "indeedee"/"landorus"
    assert bm.known("foe", "indeedeef").revealed_moves["psychic"] == 1


def test_live_field_dicts_are_read():
    bm = BattleMemory()
    bm.sync([], {"weather": {"SUNNYDAY": 1}, "fields": {"PSYCHIC_TERRAIN": 0, "TRICK_ROOM": 2},
                 "side_conditions": {"TAILWIND": 4}, "opponent_side_conditions": {}})
    assert bm.weather == "sunnyday" and bm.terrain == "psychicterrain"
    assert "trickroom" in bm.field and "tailwind_me" in bm.field and "tailwind_foe" not in bm.field


def test_server_clock_limits_the_budget():
    a = PokemonAgent(seed=1)
    budget = a._battle_budget({"observation": {"clock": {"decision_seconds_left": 50, "bank_seconds_left": 10}}})
    assert budget.remaining() <= 0.5 + 0.01  # 10 s bank / 20


def test_never_attacks_ally_even_when_ally_protects():
    d = PokemonAgent(seed=1).choose_action(
        doubles_state([LIVE_PROTECT], [LIVE_MOVE, LIVE_PROTECT], active=("landorustherian", "dondozo")), CTX)
    s1 = d["slot_1"]
    assert not (s1["move_id"] == "wavecrash" and s1["target"] == -1)


def test_attacks_have_real_value_with_live_accuracy():
    a = PokemonAgent(seed=1)
    st = doubles_state([LIVE_MOVE], [LIVE_MOVE], active=("dondozo", "palafinhero"))
    t = st.legal_actions[0].input["action"]
    _, _, info = battle.decide(t, {}, a.memory, a.rng, a.config)
    best = info["eu_top"][0]
    assert "opponent" in best  # the chosen pair attacks a foe


def _result_lines(agent):
    import json

    if agent._log_path is None or not agent._log_path.exists():
        return []
    return [r for r in map(json.loads, agent._log_path.read_text().splitlines()) if r["kind"] == "match_result"]


def test_final_play_action_answer_without_state_is_logged_as_match_result():
    a = PokemonAgent(seed=1)
    a.choose_action(doubles_state([LIVE_MOVE, LIVE_PROTECT], [LIVE_PROTECT], active=("dondozo", "palafinhero")), CTX)
    a.on_action_result({"state": {"observation": {"turn": 3}, "is_terminal": False}}, CTX)  # game goes on
    a.on_action_result({"error": "STALE_STATE", "detail": "x"}, CTX)  # recovered refusal
    assert _result_lines(a) == []
    a.on_action_result({"accepted": True, "is_terminal": True, "returns": [1.0, 0.0]}, CTX)  # game over, no state
    a.on_action_result({"accepted": True, "is_terminal": True, "returns": [1.0, 0.0]}, CTX)  # duplicate ignored
    (line,) = _result_lines(a)
    assert line["source"].startswith("final play_action answer")
    assert line["terminal_fields"] == {"is_terminal": True, "returns": [1.0, 0.0]}
