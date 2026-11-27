"""Unit tests for data validation, battle memory, opponent model, FTV and time budget."""

from __future__ import annotations

import pytest

from agent.pokemon import PokemonAgent, battle
from agent.pokemon.config import CONFIGS
from agent.pokemon.ftv import ftv
from agent.pokemon.memory import BattleMemory
from agent.pokemon.model import build_mon, hp_fraction
from agent.pokemon.opponent import OpponentModel
from agent.pokemon.player import Budget
from agent.pokemon.validation import DataLog
from tests.test_pokemon_strategy import CTX, PROTECT, agent, doubles_state, foe_targets, move


@pytest.fixture(autouse=True)
def _logs(monkeypatch, tmp_path):
    monkeypatch.setenv("POKEMON_LOG_DIR", str(tmp_path))


# ------------------------------------------------------------------ data validation

def test_server_types_win_and_conflict_is_logged():
    log = DataLog(echo=False)
    mon = build_mon({"species": "Incineroar", "types": ["Fire", "Normal"]}, log=log)
    assert mon.types == ["fire", "normal"] and mon.sources["types"] == "server"
    assert log.summary()["conflicts"] == 1


def test_cache_fills_only_gaps():
    mon = build_mon({"species": "Incineroar", "item": "sitrusberry"}, {"item": "choiceband", "ability": "intimidate"})
    assert mon.item == "sitrusberry" and mon.sources["item"] == "server"
    assert mon.ability == "intimidate" and mon.sources["ability"] == "cache"


def test_base_and_actual_stats_are_told_apart_by_field_name_not_size():
    real = build_mon({"species": "Incineroar", "stats": {"atk": 135, "def": 110, "spa": 100, "spd": 110, "spe": 80}})
    assert real.actual["atk"] == 135 and real.stat("atk") == 135
    assert real.base["atk"] == 115  # base still from the dex
    base = build_mon({"species": "Incineroar", "base_stats": {"hp": 95, "atk": 115, "def": 90, "spa": 80, "spd": 90, "spe": 60}})
    assert base.sources["base"] == "server" and not base.actual


def test_unknown_species_uses_flagged_conservative_defaults():
    log = DataLog(echo=False)
    foe = build_mon({"species": "Fakemon"}, foe=True, log=log)
    assert foe.sources["base"] == "default" and not foe.known
    assert foe.base["atk"] > 80  # a stranger is assumed dangerous, not average
    assert log.summary()["unknown_entities"] == 1


def test_server_move_numbers_override_local_table():
    log = DataLog(echo=False)
    from agent.pokemon.model import read_move

    m = read_move({"move_id": "flareblitz", "base_power": 130, "move_type": "fire", "category": "physical"}, log)
    assert m.base_power == 130 and m.source == "server"
    assert log.summary()["conflicts"] == 1


def test_zero_hp_is_not_treated_as_missing():
    assert hp_fraction({"condition": "0 fnt"}) == 0.0
    assert hp_fraction({"hp": 0, "max_hp": 150}) == 0.0
    assert hp_fraction({"species": "x"}) is None
    mon = build_mon({"species": "Incineroar", "condition": "0 fnt"})
    assert mon.hp == 0.0 and mon.fainted


# ------------------------------------------------------------------ battle memory

def _slots(active0="Incineroar", active1="Rillaboom", cond0=None, switches=("Amoonguss",)):
    a0 = {"species": active0}
    if cond0:
        a0["condition"] = cond0
    tb = move("flareblitz", "fire", "physical", 120, foe_targets("fluttermane", "ironhands"))
    return [
        {"slot": 0, "active": a0, "options": [tb] + [{"type": "switch", "species": s} for s in switches]},
        {"slot": 1, "active": {"species": active1}, "options": [tb]},
    ]


def test_missing_hp_keeps_last_known_value_and_marks_uncertain():
    a = agent()
    gm = a.memory
    gm.battle.register_team("me", ["Incineroar", "Rillaboom", "Amoonguss", "Tornadus"])
    battle.read_board(_slots(cond0="40/100"), {}, gm)
    gm.battle.end_decision(False)
    board = battle.read_board(_slots(), {}, gm)  # this observation has no HP
    assert board.me[0].hp == pytest.approx(0.4)
    assert board.me[0].hp_certain is False


def test_switched_out_pokemon_keeps_its_damage():
    bm = BattleMemory()
    bm.register_team("me", ["Incineroar", "Rillaboom", "Amoonguss"])
    bm.register_team("foe", ["Flutter Mane", "Iron Hands"])
    log = "\n".join(["|switch|p1a: Incineroar|Incineroar, L50|100/100", "|switch|p2a: Flutter Mane|Flutter Mane, L50|100/100",
                     "|-damage|p1a: Incineroar|30/100", "|switch|p1a: Amoonguss|Amoonguss, L50|100/100"])
    bm.sync([], {"log": log})
    assert bm.known("me", "Incineroar").hp == pytest.approx(0.3)
    assert bm.known("me", "Incineroar").active_slot is None
    assert bm.known("me", "Amoonguss").active_slot == 0


def test_heal_and_faint_from_log_lines():
    bm = BattleMemory()
    bm.register_team("me", ["Incineroar"])
    bm.register_team("foe", ["Flutter Mane"])
    bm.sync([], {"log": "|switch|p2a: Flutter Mane|Flutter Mane, L50|100/100\n|-damage|p2a: Flutter Mane|20/100\n"
                        "|-heal|p2a: Flutter Mane|45/100"})
    assert bm.known("foe", "Flutter Mane").hp == pytest.approx(0.45)
    bm.sync([], {"log": "|switch|p2a: Flutter Mane|Flutter Mane, L50|100/100\n|-damage|p2a: Flutter Mane|20/100\n"
                        "|-heal|p2a: Flutter Mane|45/100\n|faint|p2a: Flutter Mane"})
    r = bm.known("foe", "Flutter Mane")
    assert r.fainted and r.hp == 0.0 and r not in bm.alive("foe")


def test_boosts_reset_on_switch_but_hp_persists():
    bm = BattleMemory()
    bm.register_team("foe", ["Flutter Mane", "Iron Hands"])
    bm.register_team("me", ["Incineroar"])
    bm.sync([], {"log": "|switch|p2a: Flutter Mane|Flutter Mane, L50|100/100\n|-boost|p2a: Flutter Mane|spa|2\n"
                        "|-damage|p2a: Flutter Mane|60/100"})
    assert bm.known("foe", "Flutter Mane").boosts == {"spa": 2}
    bm.sync([], {"log": "|switch|p2a: Flutter Mane|Flutter Mane, L50|100/100\n|-boost|p2a: Flutter Mane|spa|2\n"
                        "|-damage|p2a: Flutter Mane|60/100\n|switch|p2a: Iron Hands|Iron Hands, L50|100/100"})
    r = bm.known("foe", "Flutter Mane")
    assert r.boosts == {} and r.hp == pytest.approx(0.6)


def test_revealed_moves_are_recorded_for_the_opponent():
    bm = BattleMemory()
    bm.register_team("foe", ["Flutter Mane"])
    bm.register_team("me", ["Incineroar"])
    bm.sync([], {"log": "|switch|p2a: Flutter Mane|Flutter Mane, L50|100/100\n"
                        "|move|p2a: Flutter Mane|Moonblast|p1a: Incineroar"})
    assert bm.known("foe", "Flutter Mane").revealed_moves["moonblast"] == 1


def test_each_game_starts_with_fresh_memory():
    a1, a2 = agent(), agent()
    a1.memory.battle.set_hp("foe", "Flutter Mane", 0.1, "server")
    assert a2.memory.battle.known("foe", "Flutter Mane") is None


# ------------------------------------------------------------------ opponent model

def test_opponent_habits_update_with_a_prior_that_resists_overfitting():
    om = OpponentModel()
    bm = BattleMemory()
    bm.register_team("foe", ["Flutter Mane"])
    from agent.pokemon.memory import Event

    om.observe([Event("move", "foe", "Flutter Mane", arg="protect")], bm)
    one = om.category_multipliers()["protect"]
    for _ in range(9):
        om.observe([Event("move", "foe", "Flutter Mane", arg="protect")], bm)
    ten = om.category_multipliers()["protect"]
    assert 1.0 < one < 2.0  # one sample: only a small shift
    assert ten > one * 2  # consistent behaviour: a strong shift


def test_prediction_is_a_normalised_distribution_over_several_actions():
    a = agent()
    tb = move("flareblitz", "fire", "physical", 120, foe_targets("fluttermane", "ironhands"))
    slots = [{"slot": 0, "active": {"species": "Incineroar"}, "options": [tb]},
             {"slot": 1, "active": {"species": "Rillaboom"}, "options": [tb]}]
    board = battle.read_board(slots, {}, a.memory)
    preds = a.memory.opponent.predict(board, a.memory.battle, {})
    assert len(preds) > 1
    assert sum(p for p, _ in preds) == pytest.approx(1.0)


# ------------------------------------------------------------------ decisions

def test_focus_fire_without_overkill_on_a_nearly_fainted_foe():
    a = agent()
    a.memory.battle.register_team("foe", ["Iron Hands", "Kingambit"])
    a.memory.battle.set_hp("foe", "Iron Hands", 0.08, "server")
    s0 = move("moonblast", "fairy", "special", 95, foe_targets("ironhands", "kingambit"))
    s1 = move("closecombat", "fighting", "physical", 120, foe_targets("ironhands", "kingambit"))
    d = a.choose_action(doubles_state([s0, PROTECT], [s1, PROTECT], active=("Flutter Mane", "Urshifu")), CTX)
    targets = [d[s].get("target") for s in ("slot_0", "slot_1") if d[s]["move_id"] != "protect"]
    assert 2 in targets  # Kingambit (weak to Fighting) is not ignored
    assert targets.count(1) <= 1  # never two attacks into a 8% Iron Hands


def test_ftv_values_a_counter_above_a_walled_pokemon():
    foes = [build_mon({"species": "Kingambit"}), build_mon({"species": "Iron Hands"})]
    counter = build_mon({"species": "Great Tusk"})
    walled = build_mon({"species": "Clefairy"})
    team = [counter, walled]
    assert ftv(counter, team, foes) > ftv(walled, team, foes)


def test_low_time_budget_switches_to_fast_heuristic():
    a = PokemonAgent(seed=1, config=CONFIGS["E"])
    st = doubles_state([move("flareblitz", "fire", "physical", 120, foe_targets("fluttermane", "ironhands"))],
                       [move("woodhammer", "grass", "physical", 120, foe_targets("fluttermane", "ironhands"))])
    t = st.legal_actions[0].input["action"]
    _, _, info = battle.decide(t, {}, a.memory, a.rng, a.config, Budget(0.01))
    assert info["mode"] == "heuristic"
    _, _, info = battle.decide(t, {}, a.memory, a.rng, a.config, Budget(5.0))
    assert info["mode"] == "expected_utility"
