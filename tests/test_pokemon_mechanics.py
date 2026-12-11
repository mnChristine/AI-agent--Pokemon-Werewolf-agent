"""Mechanics coverage tests (3.1.0).

Every ability / item / field rule that the official-server logs showed on the field
is checked here, and several checks reproduce REAL damage numbers taken from those
logs (tests/data/official_cards.json holds the 46 cards the server deals)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from agent.pokemon import data
from agent.pokemon.engine import (Field, contact_recoil, damage, move_power, paradox_stat, priority, reset_cache,
                                  speed, status_block)
from agent.pokemon.model import Move, build_mon, read_move
from agent.pokemon.resolve import Unit, _g, evaluate, Params
from agent.pokemon.validation import DataLog

CARDS = {data.norm(c["species"]): c for c in
         json.loads((Path(__file__).parent / "data" / "official_cards.json").read_text())["cards"]}


@pytest.fixture(autouse=True)
def _fresh_cache():
    reset_cache()


def mon(species: str, side: str = "", **kw):
    card = CARDS[data.norm(species)]
    m = build_mon({"species": card["species"]}, card)
    m.side = side
    for k, v in kw.items():
        setattr(m, k, v)
    return m


def mv(name: str) -> Move:
    info = data.move_info(name)
    return Move(info["id"], info["type"], info["category"], info["base_power"], info["accuracy"])


# --------------------------------------------------------------------------- real official-log hits


def test_real_hit_eviolite_porygon2():
    # Rillaboom Wood Hammer -> Porygon2 (Eviolite), Grassy Terrain: real 108 / 192 HP.
    d = damage(mon("Rillaboom"), mv("woodhammer"), mon("Porygon2"), Field(terrain="grassyterrain"))
    assert abs(d - 108 / 192) < 0.05


def test_real_hit_grassy_terrain_halves_earthquake_and_guts():
    # Burned Ursaluna (Guts) spread Earthquake -> Amoonguss in Grassy Terrain: real 55 / 220 HP.
    d = damage(mon("Ursaluna", status="brn"), mv("earthquake"), mon("Amoonguss"),
               Field(terrain="grassyterrain"), spread=True)
    assert abs(d - 55 / 220) < 0.04
    no_guts = damage(mon("Ursaluna", status="brn", ability="intimidate"), mv("earthquake"), mon("Amoonguss"),
                     Field(terrain="grassyterrain"), spread=True)
    assert d / no_guts == pytest.approx(1.5 / 0.5, rel=0.01)  # x1.5 Attack and no burn halving


def test_real_hit_sand_spdef_and_beads_of_ruin():
    # Chi-Yu (Beads of Ruin) spread Heat Wave -> Tyranitar in sand: real 30 / 207 HP.
    fld = Field(weather="sandstorm", ruin=(("beadsofruin", "chiyu"),))
    d = damage(mon("Chi-Yu"), mv("heatwave"), mon("Tyranitar"), fld, spread=True)
    assert abs(d - 30 / 207) < 0.03


def test_real_hit_quark_drive_speed_and_beads_of_ruin():
    # Iron Bundle (Quark Drive on Speed, Booster Energy used) Hydro Pump -> Flutter Mane: real 106 / 130.
    fld = Field(ruin=(("beadsofruin", "chiyu"),))
    bundle = mon("Iron Bundle", boost_stat="spe", item_consumed=True)
    d = damage(bundle, mv("hydropump"), mon("Flutter Mane"), fld)
    assert abs(d - 106 / 130) < 0.05


# --------------------------------------------------------------------------- damage rules


def test_ruin_does_not_affect_its_holder():
    fld = Field(ruin=(("swordofruin", "chienpao"),))
    pao, lando = mon("Chien-Pao"), mon("Landorus-Therian")
    assert damage(lando, mv("earthquake"), pao, fld) == pytest.approx(damage(lando, mv("earthquake"), pao, Field()))
    hit = damage(pao, mv("iciclecrash"), lando, fld) / damage(pao, mv("iciclecrash"), lando, Field())
    assert hit == pytest.approx(1 / 0.75, rel=0.01)


def test_paradox_boost_from_booster_or_log():
    tusk = mon("Great Tusk")  # holds Booster Energy -> boosts its highest stat (Atk)
    assert paradox_stat(tusk, Field()) == "atk"
    assert paradox_stat(mon("Great Tusk", item_consumed=True), Field()) == ""  # used up, nothing in the log
    assert paradox_stat(mon("Great Tusk", item_consumed=True), Field(weather="sunnyday")) == "atk"
    assert paradox_stat(mon("Flutter Mane", boost_stat="spe"), Field()) == "spe"  # the server named it
    fm = mon("Flutter Mane", boost_stat="spe")
    assert speed(fm) == pytest.approx(1.5 * speed(mon("Flutter Mane", item_consumed=True)))


def test_pixilate_and_loaded_dice_and_knock_off():
    sylveon, dnite = mon("Sylveon"), mon("Dragonite", hp=0.5)
    plain = mon("Sylveon", ability="")
    plain.ability = "cutecharm"
    assert damage(sylveon, mv("hypervoice"), dnite, Field(), spread=True) > 2.5 * damage(
        plain, mv("hypervoice"), dnite, Field(), spread=True)  # Fairy (x2 vs Dragon) and x1.2 power
    dice = mon("Dragonite")
    assert move_power(dice, mv("scaleshot")) == pytest.approx(25 * data.LOADED_DICE_HITS)
    assert move_power(mon("Dragonite", item_consumed=True), mv("scaleshot")) == pytest.approx(25 * 3.1)
    inc = mon("Incineroar")
    assert move_power(inc, mv("knockoff"), mon("Amoonguss")) == pytest.approx(97.5)
    assert move_power(inc, mv("knockoff"), mon("Iron Bundle")) == pytest.approx(65)  # Booster Energy on a Paradox
    assert move_power(inc, mv("knockoff"), mon("Amoonguss", item_consumed=True)) == pytest.approx(65)


def test_resist_berry_screens_and_supreme_overlord():
    assert data.RESIST_BERRY["chopleberry"] == "fighting"
    ttar = mon("Tyranitar")
    lucario = mon("Lucario")
    with_berry = damage(lucario, mv("closecombat"), ttar, Field())
    without = damage(lucario, mv("closecombat"), mon("Tyranitar", item_consumed=True), Field())
    assert with_berry / without == pytest.approx(0.5, rel=0.01)
    lando = mon("Landorus-Therian")
    shielded = mon("Incineroar", side="foe")
    ratio = damage(lando, mv("earthquake"), shielded, Field(opp_screens=frozenset({"reflect"}))) / damage(
        lando, mv("earthquake"), shielded, Field())
    assert ratio == pytest.approx(2732 / 4096, rel=0.01)
    gambit = mon("Kingambit")
    boosted = mon("Kingambit", allies_fainted=2)
    assert damage(boosted, mv("ironhead"), lando, Field()) / damage(gambit, mv("ironhead"), lando, Field()) \
        == pytest.approx(1.2, rel=0.01)


# --------------------------------------------------------------------------- speed / priority


def test_gale_wings_prankster_grassy_glide_unburden():
    talon = mon("Talonflame")
    assert priority(talon, mv("bravebird")) == 1
    assert priority(mon("Talonflame", hp=0.6), mv("bravebird")) == 0  # only at full HP
    assert priority(mon("Whimsicott"), mv("tailwind")) == 1
    assert priority(mon("Rillaboom"), mv("grassyglide"), Field(terrain="grassyterrain")) == 1
    sneasler = mon("Sneasler")
    assert speed(mon("Sneasler", item_consumed=True)) == pytest.approx(2 * speed(sneasler))


# --------------------------------------------------------------------------- status blocks


def test_status_blocks():
    sab, gho, hat = mon("Sableye"), mon("Gholdengo", side="foe"), mon("Hatterene", side="foe")
    sab.side = "me"
    assert status_block(sab, gho, "willowisp") == "goodasgold"
    assert status_block(mon("Indeedee-F", side="me"), mon("Gholdengo", side="me"), "helpinghand") == "goodasgold"
    assert status_block(mon("Amoonguss", side="me"), hat, "spore") == "bounce"
    assert status_block(mon("Amoonguss", side="me"), mon("Milotic", side="foe"), "spore") == "cure berry"
    assert status_block(sab, mon("Baxcalibur", side="foe"), "willowisp") == "burn immunity"
    assert status_block(sab, mon("Tornadus", side="foe"), "taunt") == "mental herb"
    assert status_block(sab, mon("Tornadus", side="foe", item_consumed=True), "taunt") == ""
    assert status_block(sab, mon("Incineroar", side="foe"), "willowisp") == "burn immunity"  # Fire type


# --------------------------------------------------------------------------- turn resolution


def _eval(me, foes, my_acts, foe_acts):
    from agent.pokemon.resolve import state_value

    p = Params()
    v_now = state_value(me, foes, [], [], Field(), p)
    return evaluate(me, foes, {}, [], Field(), my_acts, foe_acts, p, v_now)


def test_rocky_helmet_and_rough_skin_hurt_contact_attackers():
    hands = mon("Iron Hands")
    assert contact_recoil(hands, mon("Amoonguss"), mv("closecombat")) == pytest.approx(1 / 6)
    assert contact_recoil(hands, mon("Garchomp"), mv("closecombat")) == pytest.approx(1 / 8)
    assert contact_recoil(hands, mon("Amoonguss"), mv("wildcharge")) == pytest.approx(1 / 6)
    assert contact_recoil(mon("Hatterene"), mon("Amoonguss"), mv("dazzlinggleam")) == 0.0


def test_heal_berries_and_leftovers_in_post_turn_hp():
    u = Unit("me", 0, mon("Cresselia"), 1.0)
    u.dmg = 0.6  # 40 % left -> Sitrus (+25 %) triggers
    assert u.hp_after() == pytest.approx(0.65)
    w = Unit("foe", 1, mon("Sylveon"), 0.9)
    w.dmg = 0.7  # 20 % left -> Wiki Berry (+1/3)
    assert w.hp_after() == pytest.approx(0.2 + 1 / 3)
    lefties = Unit("me", 0, mon("Archaludon"), 0.5)
    assert lefties.hp_after() == pytest.approx(0.5 + 1 / 16)


def test_guts_holder_is_not_hurt_by_burn_in_the_value():
    urs = mon("Ursaluna")
    burned = mon("Ursaluna", status="brn")
    lando_burned = mon("Landorus-Therian", status="brn")
    assert _g(1.0, 1.0, burned) / _g(1.0, 1.0, urs) > 0.95
    assert _g(1.0, 1.0, lando_burned) / _g(1.0, 1.0, mon("Landorus-Therian")) < 0.7


def test_helping_hand_into_good_as_gold_ally_adds_nothing():
    gho, ind = mon("Gholdengo", side="me"), mon("Indeedee-F", side="me")
    foes = {1: mon("Garchomp", side="foe"), 2: mon("Amoonguss", side="foe")}
    rain = mv("makeitrain")
    attack = {"kind": "move", "move": rain, "target": 0, "move_id": "makeitrain", "spread": True}
    hh = {"kind": "move", "move": mv("helpinghand"), "target": -1, "move_id": "helpinghand"}
    psychic = {"kind": "move", "move": mv("psychic"), "target": 2, "move_id": "psychic"}
    with_hh = _eval({0: gho, 1: ind}, foes, [(0, attack), (1, hh)], {})
    with_psy = _eval({0: gho, 1: ind}, foes, [(0, attack), (1, psychic)], {})
    assert with_psy > with_hh  # Good as Gold blocks the ally's Helping Hand


def test_stamina_and_defiant_in_resolution():
    from agent.pokemon.resolve import Act, resolve

    arch = mon("Archaludon", side="foe")
    hands, chomp = mon("Iron Hands", side="me"), mon("Garchomp", side="me")
    me_u = {0: Unit("me", 0, hands, 1.0), 1: Unit("me", 1, chomp, 1.0)}
    foe_u = {1: Unit("foe", 1, arch, 1.0)}
    acts = [Act(me_u[0], "move", mv("closecombat"), [foe_u[1]], 0, move_id="closecombat"),
            Act(me_u[1], "move", mv("ironhead"), [foe_u[1]], 0, move_id="ironhead")]
    resolve(me_u, foe_u, acts, Field())
    assert foe_u[1].stamina == pytest.approx(2.0)
    assert foe_u[1].boosts["def"] == pytest.approx(2.0)
    first = damage(hands, mv("closecombat"), arch, Field())
    second = damage(chomp, mv("ironhead"), arch, Field())
    # Garchomp is faster and hits first; Iron Hands' Close Combat then meets +1 Def (x2/3).
    assert foe_u[1].dmg == pytest.approx(second + first * 2 / 3, rel=0.02)
    thund = mon("Thundurus", side="foe")
    cres = mon("Cresselia", side="me")
    me2 = {0: Unit("me", 0, cres, 1.0)}
    foe2 = {1: Unit("foe", 1, thund, 1.0)}
    resolve(me2, foe2, [Act(me2[0], "move", mv("icywind"), [foe2[1]], 0, spread=True, move_id="icywind")], Field())
    assert foe2[1].boosts["atk"] == pytest.approx(2.0 * 0.95)  # Defiant, weighted by Icy Wind's 95 % accuracy


# --------------------------------------------------------------------------- logging honesty


def test_every_ability_and_item_in_the_official_pool_is_modelled_or_partial():
    missing = []
    for c in CARDS.values():
        ab, it = data.norm(c["ability"]), data.norm(c["item"])
        if ab not in data.MODELLED_ABILITIES and ab not in data.PARTIAL:
            missing.append(ab)
        if it not in data.MODELLED_ITEMS and it not in data.PARTIAL:
            missing.append(it)
    assert missing == []


def test_partial_mechanics_are_logged_with_what_is_missing():
    log = DataLog()
    build_mon({"species": "Baxcalibur", "ability": "Thermal Exchange", "item": "Loaded Dice"}, None, log=log)
    lines = log.drain()
    assert any("only partly modelled" in x and "thermalexchange" in x for x in lines)
    assert not any("loadeddice" in x for x in lines)


def test_status_move_is_never_aimed_at_our_ally_in_the_search(monkeypatch, tmp_path):
    # Real-log replay (5ede0017 seat 1, turn 10): Parting Shot scored the same on the ally as on the
    # foe in stage 2 and the tie went to the ally. The ally guard now covers status moves too.
    from agent.pokemon import PokemonAgent
    from tests.test_pokemon_strategy import CTX, PROTECT, doubles_state, move

    monkeypatch.setenv("POKEMON_LOG_DIR", str(tmp_path))
    ps = move("partingshot", "dark", "status", 0, [(-2, "cresselia"), (1, "gyarados")])
    icy = move("icywind", "ice", "special", 55, [(0, None)], acc=95)
    for seed in range(8):
        d = PokemonAgent(seed=seed).choose_action(doubles_state([ps, PROTECT], [icy, PROTECT],
                                                                active=("Incineroar", "Cresselia")), CTX)
        action = d.input["action"] if hasattr(d, "input") else d.get("action", d)
        slot0 = action["slot_0"]
        assert not (slot0.get("move_id") == "partingshot" and slot0.get("target", 0) < 0)
