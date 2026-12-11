"""Future Tactical Value (FTV): how much each remaining Pokémon is worth for
winning the REST of the game — not just its current HP.

    FTV(m) = 60
           + 60 * offence   (mean of min(best damage vs each remaining foe, 1))
           + 30 * defence   (mean of 1 - min(foe's best damage on m, 1))
           + 20 * speed     (share of remaining foes it outspeeds)
           + 10 * roles     (Fake Out, Tailwind, Trick Room, redirection, sleep, Intimidate, Helping Hand; max 3)
           + 15 * kills     (remaining foes it can likely one-hit KO; max 2)
           - 20 * replaceable (a healthy teammate already covers the same foes better)
    then x0.35 if it has no PP left in any damaging move.

HP is NOT part of FTV: the state value multiplies FTV by g(HP, P(alive)).
So a low-FTV Pokémon is "cheap": the engine is willing to let it absorb a
hit or trade it away, while a high-FTV Pokémon is worth protecting or
switching out of danger. That is the strategic-sacrifice mechanism.

The same formula runs from the foe's side with their known/assumed moves,
so knocking out THEIR key Pokémon is valued above chip damage on a weak one.
"""

from __future__ import annotations

from .draft import roles_of
from .engine import Field, best_damage, speed
from .model import Mon

SUPPORT_ROLES = {"fakeout", "tailwind", "trickroom", "followme", "ragepowder", "spore", "intimidate", "helpinghand"}


def ftv(m: Mon, allies: list[Mon], foes: list[Mon], fld: Field | None = None) -> float:
    fld = fld or Field()
    foes = [f for f in foes if not f.fainted]
    if not foes:
        return 100.0
    offence = sum(min(best_damage(m, f, fld), 1.0) for f in foes) / len(foes)
    defence = sum(1.0 - min(best_damage(f, m, fld), 1.0) for f in foes) / len(foes)
    fast = sum(1 for f in foes if (speed(m, field=fld) > speed(f, field=fld)) != fld.trick_room) / len(foes)
    roles = min(3, len(roles_of(m) & SUPPORT_ROLES))
    kills = min(2, sum(1 for f in foes if best_damage(m, f, fld) >= max(f.hp, 0.05)))
    value = 60 + 60 * offence + 30 * defence + 20 * fast + 10 * roles + 15 * kills
    healthy_allies = [a for a in allies if a is not m and not a.fainted and a.hp > 0.4]
    if healthy_allies:
        mine = [min(best_damage(m, f, fld), 1.0) for f in foes]
        covered = 0
        for a in healthy_allies:
            theirs = [min(best_damage(a, f, fld), 1.0) for f in foes]
            if all(t >= x - 0.05 for t, x in zip(theirs, mine)):
                covered = 1
                break
        value -= 20 * covered
    dmg_moves = [x for x in m.moves if x.is_damaging]
    if dmg_moves and all(x.pp is not None and x.pp <= 0 for x in dmg_moves):
        value *= 0.35
    return value


class FTVTable:
    """Per-decision cache: (side, species key) -> FTV."""

    def __init__(self, my_team: list[Mon], foe_team: list[Mon], fld: Field) -> None:
        self.values: dict[tuple[str, str], float] = {}
        for m in my_team:
            self.values[("me", m.key)] = ftv(m, my_team, foe_team, fld)
        for f in foe_team:
            self.values[("foe", f.key)] = ftv(f, foe_team, my_team, fld)

    def __call__(self, side: str, mon: Mon) -> float:
        return self.values.get((side, mon.key), 100.0)

