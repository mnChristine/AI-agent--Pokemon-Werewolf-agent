"""Expected-value resolution of one doubles turn, and the state value V.

U(a, b) = V(state after our joint action a and the foes' joint action b) - V(state now)

Resolution (expected values, no dice):
* Order: switches (+7) > Protect (+4) > Fake Out (+3) > other priority >
  speed (Tailwind doubles, Trick Room reverses, paralysis halves). Ties go
  to the foe (conservative).
* Each action runs with probability  p_act = P(alive) * (1 - P(flinched)) *
  P(not fully paralysed / asleep).
* Damage into a target is scaled by accuracy, by (1 - P(target protected)),
  by Helping Hand (x1.5), and is redirected by Follow Me / Rage Powder.
  An attack into a Pokémon that switched out hits the replacement instead —
  which is exactly how switching to absorb a hit earns its value.
* A target's KO probability rises smoothly once expected cumulative damage
  passes ~85% of its HP (damage rolls make KOs probabilistic). Focus Sash /
  Sturdy at full HP prevent a one-hit KO.

State value V:
    V = sum_ours  w(m) * g(m)  -  sum_foes  w(f) * g(f)  + speed-order term
    g(m) = P(alive) * (0.4 + 0.6 * HP) * status/boost factor   (a living Pokémon at low HP still acts,
           so a knockout is worth much more than the same amount of chip damage)
w(m) is a flat 100 (Agent C) or the Future Tactical Value (Agent D, see
ftv.py). With ``lookahead`` (Agent E) V also adds a next-turn damage
potential term computed from the expected post-turn state (boosts, speed
control, HP) — a two-ply *static* evaluation, not a simulated second turn.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field
from typing import Callable

from . import data
from .data import norm
from .engine import Field, best_damage, contact_recoil, damage, held_item, speed, status_block
from .model import Mon, Move

G_FLOOR = 0.4
PROTECT_TEMPO = 8.0  # a Protect gives the opponent a free turn (setup, positioning, field timers)
DOUBLE_PROTECT_TEMPO = 10.0
UNKNOWN_SWITCH_IN_DAMAGE = 0.55  # an attack into an unknown switch-in is worth about half
STATUS_FACTOR = {"slp": 0.55, "frz": 0.5, "brn_phys": 0.65, "brn": 0.92, "par": 0.82, "tox": 0.86, "psn": 0.93}


@dataclass
class Unit:
    """One combatant's evolving state during resolution."""

    side: str  # me / foe
    slot: int  # our slot 0/1, or foe position 1/2
    mon: Mon
    hp0: float
    dmg: float = 0.0  # expected cumulative damage this turn (fraction of max HP)
    heal: float = 0.0
    p_protect: float = 0.0
    p_flinch: float = 0.0
    p_sleep: float = 0.0
    p_burn: float = 0.0
    p_para: float = 0.0
    boosts: dict[str, float] = field(default_factory=dict)
    acted: bool = False
    switched_out: Mon | None = None  # the Pokémon that left (keeps its HP)
    unknown_in: bool = False  # foe switched to an unknown Pokémon
    redirect: float = 0.0
    stamina: float = 0.0  # expected Stamina Def stages gained this turn

    def p_alive(self) -> float:
        hp = max(self.hp0 + self.heal, 0.0)
        if hp <= 0:
            return 0.0
        x = self.dmg / hp
        p_ko = max(0.0, min(1.0, (x - 0.85) / 0.3))
        sash = (norm(self.mon.item) == "focussash" or self.mon.effective_ability() == "sturdy") and self.hp0 >= 0.99
        if sash and x < 2.2:  # survives one big hit; two hits still can KO
            p_ko *= 0.15
        return 1.0 - p_ko

    def hp_after(self, fld: Field | None = None) -> float:
        hp = max(0.0, min(1.0, self.hp0 + self.heal - self.dmg))
        if hp <= 0:
            return 0.0
        item = held_item(self.mon)
        berry = data.HEAL_BERRY.get(item)
        if berry and self.hp0 > berry[1] >= hp:  # crossed the threshold this turn and survived
            hp += berry[0]
        # End-of-turn residuals (Leftovers, Black Sludge, Grassy Terrain).
        if item == "leftovers" or (item == "blacksludge" and "poison" in self.mon.types):
            hp += 1 / 16
        elif item == "blacksludge":
            hp -= 1 / 8
        if fld is not None and norm(fld.terrain).startswith("grassy") and self.mon.grounded():
            hp += 1 / 16
        return max(0.0, min(1.0, hp))


@dataclass
class Act:
    unit: Unit
    kind: str  # move / protect / switch / pass / support
    move: Move | None
    targets: list[Unit]
    priority: int
    spread: bool = False
    switch_to: Mon | None = None
    move_id: str = ""


@dataclass
class Params:
    weights: Callable[[str, Mon], float] | None = None  # None -> flat 100
    lookahead: float = 0.0  # gamma for the next-turn potential term
    speed_term: float = 4.0


def _weight(params: Params, side: str, mon: Mon) -> float:
    return params.weights(side, mon) if params.weights else 100.0


def _status_factor(mon: Mon, st: str) -> float:
    if mon.effective_ability() == "guts" and st in ("brn", "psn", "tox", "par"):
        # Guts: x1.5 Attack and no burn halving; only the residual chip (or paralysis' speed) remains.
        return 0.97 if st != "par" else 0.9
    if st == "brn":
        return STATUS_FACTOR["brn_phys"] if mon.physical else STATUS_FACTOR["brn"]
    return STATUS_FACTOR.get(st, 1.0)


def _g(unit_hp: float, p_alive: float, mon: Mon, extra_status: dict[str, float] | None = None) -> float:
    f = G_FLOOR + (1 - G_FLOOR) * unit_hp
    st = mon.status
    if st:
        f *= _status_factor(mon, st)
    if extra_status:
        for s, p in extra_status.items():
            if p and not st:
                f *= 1 - p * (1 - _status_factor(mon, s))
    atk_stage = mon.boosts.get("atk" if mon.physical else "spa", 0)
    f *= 1 + 0.10 * max(-3, min(3, atk_stage))
    f *= 1 + 0.04 * max(-3, min(3, mon.boosts.get("def", 0) + mon.boosts.get("spd", 0)) / 2)
    return p_alive * f


def state_value(me: dict[int, Mon], foes: dict[int, Mon], bench_me: list[Mon], bench_foe: list[Mon],
                fld: Field, params: Params) -> float:
    v = 0.0
    for m in list(me.values()) + bench_me:
        v += _weight(params, "me", m) * _g(m.hp, 0.0 if m.fainted else 1.0, m)
    for f in list(foes.values()) + bench_foe:
        v -= _weight(params, "foe", f) * _g(f.hp, 0.0 if f.fainted else 1.0, f)
    return v


def _order_key(act: Act, fld: Field) -> tuple:
    tailwind = fld.my_tailwind if act.unit.side == "me" else fld.opp_tailwind
    s = speed(act.unit.mon, tailwind=tailwind, field=fld)
    if fld.trick_room:
        s = -s
    tie = 0 if act.unit.side == "foe" else 1  # foes win ties
    return (-act.priority, -s, tie)


def resolve(me_units: dict[int, Unit], foe_units: dict[int, Unit], acts: list[Act], fld: Field) -> None:
    acts = sorted(acts, key=lambda a: _order_key(a, fld))
    # Helping Hand (+5) and redirection (+2) apply to the whole turn.
    hh = {}
    for a in acts:
        if a.move_id in data.HELPING_HAND and not any(
                t.mon.effective_ability() == "goodasgold" for t in a.targets if t is not a.unit):
            hh[(a.unit.side, a.unit.slot)] = 1.0
        if a.move_id in data.REDIRECT:
            a.unit.redirect = 1.0
    for a in acts:
        u = a.unit
        p_act = u.p_alive() * (1 - u.p_flinch) * (1 - u.p_sleep)
        if u.mon.status == "par" or u.p_para:
            p_act *= 1 - 0.25 * max(1.0 if u.mon.status == "par" else 0.0, u.p_para)
        if u.mon.status == "slp":
            p_act *= 0.33
        if u.mon.status == "frz":
            p_act *= 0.2
        u.acted = True
        if a.kind == "switch" and a.switch_to is not None:
            u.switched_out = u.mon
            u.mon, u.hp0, u.dmg, u.heal = a.switch_to, a.switch_to.hp, 0.0, 0.0
            u.p_flinch = u.p_sleep = 0.0
            continue
        if a.kind == "switch":  # foe to an unknown Pokémon
            u.switched_out = u.mon
            u.unknown_in = True
            u.hp0, u.dmg, u.heal = 1.0, 0.0, 0.0
            continue
        if a.kind == "protect":
            streak = 1.0 / 3.0 if getattr(a, "streak", 0) else 1.0
            u.p_protect = p_act * streak
            continue
        if a.move is None or p_act <= 0:
            continue
        mid = a.move_id
        if a.kind == "support" or not a.move.is_damaging:
            _support(a, p_act, me_units, foe_units)
            continue
        boost = 1.5 if hh.get((u.side, 1 - u.slot if u.side == "me" else 3 - u.slot)) else 1.0
        targets = list(a.targets)
        if not a.spread and len(targets) == 1:
            tgt = targets[0]
            redirector = _redirector(tgt, me_units if tgt.side == "me" else foe_units)
            if redirector is not None and tgt.side != u.side and mid not in ("snipeshot",):
                targets = [redirector] if redirector.redirect >= 1 else targets
        for t in targets:
            if t.p_alive() <= 0 and not t.unknown_in:
                continue
            acc = min(a.move.accuracy, 100) / 100 if a.move.accuracy else 1.0
            d = damage(u.mon, a.move, t.mon, fld, spread=a.spread and len(a.targets) > 1)
            if t.unknown_in:
                d *= UNKNOWN_SWITCH_IN_DAMAGE
            landed = p_act * acc * (1 - t.p_protect)
            if t.stamina and a.move.category == "physical":
                s0 = max(0, t.mon.boosts.get("def", 0))
                d *= (2 + s0) / (2 + s0 + t.stamina)  # earlier hits this turn already raised its Defense
            hit = landed * boost
            t.dmg += hit * d
            if not t.unknown_in:
                # Rocky Helmet / Rough Skin hurt the attacker on contact.
                u.dmg += landed * contact_recoil(u.mon, t.mon, a.move)
                if t.mon.effective_ability() == "stamina":
                    t.stamina += landed
                    t.boosts["def"] = t.boosts.get("def", 0) + landed
                _defiant(t, mid, landed)
            if mid in data.FAKE_OUT and not t.acted and "ghost" not in t.mon.types \
                    and t.mon.effective_ability() not in ("innerfocus", "armortail", "dazzling", "queenlymajesty"):
                t.p_flinch = min(1.0, t.p_flinch + hit)
        if mid in data.SELF_KO:
            u.dmg += p_act * 2.0
        if mid in ("closecombat", "superpower", "headlongrush"):
            u.boosts["def"] = u.boosts.get("def", 0) - p_act
        if mid in ("dracometeor", "overheat", "leafstorm", "makeitrain", "armorcannon"):
            u.boosts["spa"] = u.boosts.get("spa", 0) - (2 if mid != "makeitrain" else 1) * p_act
        if mid in data.SPEED_DROP:
            for t in targets:
                t.boosts["spe"] = t.boosts.get("spe", 0) - p_act * (1 - t.p_protect)


def _defiant(t: Unit, mid: str, p: float) -> None:
    """Defiant / Competitive: +2 Atk / SpA when a foe's move lowers one of its stats."""
    if mid not in data.TARGET_DROPS or p <= 0 or held_item(t.mon) == "clearamulet":
        return
    ab = t.mon.effective_ability()
    if ab in ("defiant", "competitive"):
        stat = "atk" if ab == "defiant" else "spa"
        t.boosts[stat] = t.boosts.get(stat, 0) + 2 * p


def _redirector(target: Unit, side_units: dict[int, Unit]) -> Unit | None:
    for u in side_units.values():
        if u is not target and u.redirect and u.p_alive() > 0:
            return u
    return None


def _support(a: Act, p_act: float, me_units, foe_units) -> None:
    mid = a.move_id
    u = a.unit
    for t0 in a.targets:
        hit = p_act * (1 - (t0.p_protect if t0.side != u.side else 0.0)) * (min(a.move.accuracy, 100) / 100 or 1.0)
        block = status_block(u.mon, t0.mon, mid) if a.move.category == "status" else ""
        t = t0
        if block == "bounce":
            t = u  # Magic Bounce: the move hits its user instead
        elif block:
            continue
        if t.side != u.side:
            _defiant(t, mid, hit)
        if mid in data.SLEEP and not t.mon.status and not (mid in data.POWDER and "grass" in t.mon.types):
            p = hit * data.SLEEP[mid] / 100 * (0.5 if mid == "yawn" else 1.0)
            t.p_sleep = min(1.0, t.p_sleep + (p if not t.acted else 0.0))
        elif mid in data.BURN and "fire" not in t.mon.types and not t.mon.status:
            t.p_burn = min(1.0, t.p_burn + hit)
        elif mid in data.PARALYZE and not t.mon.status and "electric" not in t.mon.types and not (
                mid == "thunderwave" and "ground" in t.mon.types):
            t.p_para = min(1.0, t.p_para + hit)
    if mid in data.HEAL:
        u.heal += p_act * 0.5
    if mid == "pollenpuff":
        for t in a.targets:
            if t.side == u.side:
                t.heal += p_act * 0.5
    if mid in data.SETUP:
        stat = "atk" if mid in ("swordsdance", "dragondance", "bulkup", "bellydrum", "victorydance", "tidyup",
                                "honeclaws", "curse", "noretreat", "filletaway", "shellsmash", "coil") else "spa"
        amount = 2 if mid in ("swordsdance", "nastyplot", "shellsmash", "filletaway", "bellydrum") else 1
        u.boosts[stat] = u.boosts.get(stat, 0) + amount * p_act
        if mid in ("dragondance", "quiverdance", "shellsmash", "victorydance", "tidyup", "agility", "shiftgear"):
            u.boosts["spe"] = u.boosts.get("spe", 0) + (2 if mid in ("shellsmash", "agility") else 1) * p_act


def evaluate(me: dict[int, Mon], foes: dict[int, Mon], bench_me: dict[str, Mon], bench_foe: list[Mon],
             fld: Field, my_acts: list[tuple[int, dict]], foe_acts: dict, params: Params, v_now: float) -> float:
    """U(a, b). ``my_acts``: [(slot, spec)] where spec has kind/move/target/switch_to/spread/priority/move_id.
    ``foe_acts``: pos -> FoeAction."""
    me_units = {s: Unit("me", s, m, m.hp) for s, m in me.items()}
    foe_units = {p: Unit("foe", p, f, f.hp) for p, f in foes.items()}
    acts: list[Act] = []
    for slot, spec in my_acts:
        u = me_units.get(slot)
        if u is None:
            continue
        kind = spec["kind"]
        if kind == "switch":
            acts.append(Act(u, "switch", None, [], 7, switch_to=spec["switch_to"]))
            continue
        if kind == "pass":
            continue
        mv: Move | None = spec.get("move")
        t = spec.get("target")
        mid = spec.get("move_id", "")
        if kind == "protect":
            act = Act(u, "protect", mv, [], 4, move_id=mid)
            act.streak = spec.get("streak", 0)
            acts.append(act)
            continue
        targets: list[Unit] = []
        spread = mid in data.SPREAD_FOES or mid in data.SPREAD_ALL
        if spread or (t in (None, 0) and mv is not None and mv.is_damaging):
            targets = list(foe_units.values())
            if mid in data.SPREAD_ALL:
                targets += [x for s2, x in me_units.items() if s2 != slot]
            spread = True
        elif isinstance(t, int) and t > 0 and t in foe_units:
            targets = [foe_units[t]]
        elif isinstance(t, int) and t < 0:
            own = -t - 1
            if own in me_units:
                targets = [me_units[own]]
        acts.append(Act(u, "move" if mv is not None and mv.is_damaging else "support", mv, targets,
                        spec.get("priority", 0), spread, move_id=mid))
    for pos, fa in foe_acts.items():
        u = foe_units.get(pos)
        if u is None:
            continue
        if fa.kind == "switch":
            acts.append(Act(u, "switch", None, [], 7))
            continue
        if fa.kind == "protect":
            act = Act(u, "protect", fa.move, [], 4, move_id="protect")
            act.streak = 0
            acts.append(act)
            continue
        if fa.move is None:
            continue
        if fa.spread:
            targets = list(me_units.values())
            if fa.move.id in data.SPREAD_ALL:
                targets += [x for p2, x in foe_units.items() if p2 != pos]
        elif fa.target_slot is not None and fa.target_slot in me_units:
            targets = [me_units[fa.target_slot]]
        elif me_units and (fa.move.id in data.SLEEP or fa.move.id in data.BURN or fa.move.id in data.PARALYZE):
            # Status aimed at us: assume the foe picks our strongest attacker.
            targets = [max(me_units.values(), key=lambda x: max(x.mon.base.get("atk", 80), x.mon.base.get("spa", 80)))]
        else:
            targets = []  # setup / heal / field moves act on the user itself
        acts.append(Act(u, "move" if fa.kind == "attack" else "support", fa.move, targets, fa.priority, fa.spread,
                        move_id=fa.move.id))
    resolve(me_units, foe_units, acts, fld)
    protects = sum(1 for _, spec in my_acts if spec["kind"] == "protect")
    tempo = PROTECT_TEMPO * protects + (DOUBLE_PROTECT_TEMPO if protects == 2 else 0.0)
    return _value_after(me_units, foe_units, bench_me, bench_foe, fld, params, acts) - v_now - tempo


def _post_mon(u: Unit, fld: Field | None = None) -> Mon:
    m = u.mon
    clone = dataclasses.replace(m, hp=u.hp_after(fld), boosts=dict(m.boosts))
    for k, v in u.boosts.items():
        clone.boosts[k] = int(round(max(-6, min(6, clone.boosts.get(k, 0) + v))))
    return clone


def _value_after(me_units, foe_units, bench_me: dict[str, Mon], bench_foe: list[Mon], fld: Field, params: Params,
                 acts) -> float:
    v = 0.0
    bench_my = dict(bench_me)
    post_me: dict[int, Mon] = {}
    post_foe: dict[int, Mon] = {}
    for s, u in me_units.items():
        if u.switched_out is not None:
            bench_my.pop(norm(u.mon.species), None)
            bench_my[norm(u.switched_out.species)] = u.switched_out
        pm = _post_mon(u, fld)
        post_me[s] = pm
        v += _weight(params, "me", u.mon) * _g(pm.hp, u.p_alive(), pm,
                                               {"slp": u.p_sleep, "brn": u.p_burn, "par": u.p_para})
    for m in bench_my.values():
        v += _weight(params, "me", m) * _g(m.hp, 0.0 if m.fainted else 1.0, m)
    for p, u in foe_units.items():
        if u.unknown_in:
            # The foe that left keeps its HP; the unknown switch-in takes the hits we aimed there.
            out = u.switched_out
            v -= _weight(params, "foe", out) * _g(out.hp, 1.0, out)
            v += 100 * u.dmg * 0.6
            continue
        pf = _post_mon(u, fld)
        post_foe[p] = pf
        v -= _weight(params, "foe", u.mon) * _g(pf.hp, u.p_alive(), pf,
                                                {"slp": u.p_sleep, "brn": u.p_burn, "par": u.p_para})
    for f in bench_foe:
        v -= _weight(params, "foe", f) * _g(f.hp, 0.0 if f.fainted else 1.0, f)
    # Speed order after the turn (Tailwind / Trick Room / speed drops change it).
    new_fld = Field(fld.weather, fld.terrain, fld.trick_room, fld.my_tailwind, fld.opp_tailwind)
    for a in acts:
        if a.move_id in data.TAILWIND and a.unit.p_alive() > 0:
            if a.unit.side == "me":
                new_fld.my_tailwind = True
            else:
                new_fld.opp_tailwind = True
        if a.move_id in data.TRICK_ROOM and a.unit.p_alive() > 0:
            new_fld.trick_room = not fld.trick_room
    v += params.speed_term * _speed_balance(post_me, post_foe, new_fld) * 1.5
    v -= params.speed_term * _speed_balance({s: u.mon for s, u in me_units.items()},
                                            {p: u.mon for p, u in foe_units.items()}, fld) * 1.5
    if params.lookahead:
        v += params.lookahead * (_potential(post_me, post_foe, new_fld, me_units, foe_units)
                                 - _potential({s: u.mon for s, u in me_units.items()},
                                              {p: u.mon for p, u in foe_units.items()}, fld, None, None))
    return v


def _speed_balance(me: dict[int, Mon], foes: dict[int, Mon], fld: Field) -> float:
    s = 0.0
    for m in me.values():
        for f in foes.values():
            a = speed(m, tailwind=fld.my_tailwind, field=fld)
            b = speed(f, tailwind=fld.opp_tailwind, field=fld)
            first = a < b if fld.trick_room else a > b
            s += 1 if first else -1
    return s


def _potential(me: dict[int, Mon], foes: dict[int, Mon], fld: Field, me_units, foe_units) -> float:
    """Next-turn damage potential: what each side could deal next turn from
    the post-turn state, moving-first adjusted. Used only by the lookahead."""
    def alive(units, key):
        return 1.0 if units is None else units[key].p_alive()

    ours = 0.0
    for s, m in me.items():
        pa = alive(me_units, s)
        if pa <= 0:
            continue
        best = max((min(best_damage(m, f, fld), f.hp) for f in foes.values()), default=0.0)
        ours += pa * best
    theirs = 0.0
    for p, f in foes.items():
        pa = alive(foe_units, p) if foe_units is None or not foe_units[p].unknown_in else 0.5
        if pa <= 0:
            continue
        best = max((min(best_damage(f, m, fld), m.hp) for m in me.values()), default=0.0)
        theirs += pa * best
    return 100 * (ours - theirs)
