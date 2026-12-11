"""Opponent model: a probability distribution over each foe's next action.

1. Candidate actions per foe: every move it is known or assumed to have
   (revealed in battle > its draft card > two generic STAB attacks) x every
   target, plus Protect (if revealed or the moveset is not fully known),
   a generic switch (if it has a healthy bench), and any revealed support
   moves (Tailwind, Trick Room, setup, status).
2. A heuristic utility from the FOE's point of view: damage it deals
   (weighted by how valuable our target is), knockout chances on low-HP
   targets, Protect when it is threatened, switching when its matchup is bad.
3. Softmax over utilities (temperature ``TEMP``) gives P_base(action), mixed
   with a uniform distribution:  P = (1 - EPSILON) * softmax + EPSILON / n,
   so no single predicted action is ever treated as certain.
4. Behaviour adaptation by smoothed frequencies (a Dirichlet / Beta prior,
   i.e. Bayesian updating with pseudo-counts):

       p_c = (n_c + K * prior_c) / (N + K)       for c in {attack, protect, switch, support}
       P(action) ~ P_base(action) * (p_c / prior_c)

   Target habits are modelled the same way: "hits our lowest-HP Pokémon"
   and "both foes focus the same target". With few observations the prior
   dominates, so a couple of odd turns can't make the model overfit.
5. Joint foe actions are the product of the per-foe distributions (with the
   focus-fire habit as a correlation factor); the TOP_JOINT most likely
   combinations are kept and renormalised.

The model updates from Showdown-style log lines when the server sends them
(see memory.py). Without a log it stays at its prior: it never treats a
prediction as an observed fact.
"""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass

from . import data
from .data import norm
from .engine import Field, best_damage, damage, generic_moves
from .model import Mon, Move, read_move

TEMP = 12.0
EPSILON = 0.15  # mixture with a uniform distribution: never trust one predicted action too much
TOP_JOINT = 9
K_PRIOR = 8.0
PRIOR = {"attack": 0.72, "protect": 0.14, "switch": 0.06, "support": 0.08}


@dataclass
class FoeAction:
    pos: int
    kind: str  # attack / protect / switch / support
    move: Move | None = None
    target_slot: int | None = None  # our slot 0/1; None for spread/self/field
    spread: bool = False
    priority: int = 0
    label: str = ""
    prob: float = 0.0


def _category(move_id: str) -> str:
    if move_id in data.PROTECT:
        return "protect"
    info = data.MOVE_DB.get(move_id)
    if info and info["category"] != "status":
        return "attack"
    return "support"


class OpponentModel:
    def __init__(self, epsilon: float = EPSILON) -> None:
        self.epsilon = epsilon
        self.cat_counts: Counter = Counter()
        self.low_hp_hits = 0  # attacks that went to our lower-HP active (when HP differed clearly)
        self.low_hp_chances = 0
        self.focus_turns = 0  # turns where both foes attacked the same target
        self.focus_chances = 0
        self.move_counts: dict[str, Counter] = {}
        # prediction accuracy bookkeeping
        self.last_prediction: dict[str, dict] = {}  # foe species -> {"cat": {...}, "move": {...}}
        self.pred_total = 0
        self.pred_cat_hits = 0
        self.pred_move_hits = 0
        self.pred_logp = 0.0

    # ------------------------------------------------------------------ learning
    def observe(self, events, memory) -> None:
        """Memory listener: update habits from the foes' logged actions."""
        targets: list[str] = []
        for ev in events:
            if ev.side != "foe":
                continue
            key = norm(ev.species)
            if ev.kind == "move":
                cat = _category(ev.arg)
                self.cat_counts[cat] += 1
                self.move_counts.setdefault(key, Counter())[ev.arg] += 1
                self._score_prediction(key, cat, ev.arg)
                if cat == "attack" and ev.target_side == "me" and ev.target_species:
                    targets.append(norm(ev.target_species))
                    actives = [r for r in memory.mine.values() if r.active_slot is not None and not r.fainted]
                    if len(actives) == 2 and abs(actives[0].hp - actives[1].hp) >= 0.25:
                        low = min(actives, key=lambda r: r.hp)
                        self.low_hp_chances += 1
                        self.low_hp_hits += int(norm(low.species) == norm(ev.target_species))
            elif ev.kind == "switch" and memory.turn > 0:
                self.cat_counts["switch"] += 1
                self._score_prediction(key, "switch", None)
        if len(targets) >= 2:
            self.focus_chances += 1
            self.focus_turns += int(targets[0] == targets[1])

    def _score_prediction(self, key: str, cat: str, move_id: str | None) -> None:
        pred = self.last_prediction.pop(key, None)
        if not pred:
            return
        self.pred_total += 1
        cats = pred["cat"]
        if cats and max(cats, key=cats.get) == cat:
            self.pred_cat_hits += 1
        self.pred_logp += math.log(max(cats.get(cat, 0.0), 1e-3))
        moves = pred["move"]
        if move_id and moves and max(moves, key=moves.get) == move_id:
            self.pred_move_hits += 1

    def accuracy(self) -> dict:
        n = self.pred_total
        return {"samples": n, "category_acc": round(self.pred_cat_hits / n, 3) if n else None,
                "move_acc": round(self.pred_move_hits / n, 3) if n else None,
                "mean_logp": round(self.pred_logp / n, 3) if n else None}

    def category_multipliers(self) -> dict[str, float]:
        n = sum(self.cat_counts.values())
        return {c: ((self.cat_counts[c] + K_PRIOR * p) / (n + K_PRIOR)) / p for c, p in PRIOR.items()}

    def low_hp_bias(self) -> float:
        return (self.low_hp_hits + 3.0) / (self.low_hp_chances + 6.0)  # Beta(3,3) prior around 0.5

    def focus_bias(self) -> float:
        return (self.focus_turns + 3.0) / (self.focus_chances + 6.0)

    # ------------------------------------------------------------------ prediction
    def foe_moves(self, foe: Mon, record) -> tuple[list[Move], bool]:
        """(moves, moveset_complete)."""
        moves: dict[str, Move] = {}
        if record is not None:
            for mid in record.revealed_moves:
                m = read_move(mid)
                if m:
                    moves[m.id] = m
        for m in foe.moves:  # from its draft card / server payload
            moves.setdefault(m.id, m)
        complete = len(moves) >= 4
        if not complete:
            for m in generic_moves(foe):
                if not any(x.is_damaging and x.type == m.type for x in moves.values()):
                    moves.setdefault(m.id, m)
        return list(moves.values()), complete

    def predict(self, board, memory, values: dict[tuple[str, int], float]) -> list[tuple[float, dict[int, FoeAction]]]:
        per_foe: dict[int, list[FoeAction]] = {}
        mult = self.category_multipliers()
        low_bias = self.low_hp_bias()
        self.last_prediction = {}
        for pos, foe in board.foes.items():
            rec = memory.known("foe", foe.species) if memory is not None else None
            acts = self._foe_candidates(board, pos, foe, rec, values)
            if not acts:
                continue
            low_slot = None
            if len(board.me) == 2:
                (s0, m0), (s1, m1) = sorted(board.me.items())
                if abs(m0.hp - m1.hp) >= 0.25:
                    low_slot = s0 if m0.hp < m1.hp else s1
            utils = [a.prob for a in acts]  # utilities were stored in prob
            mx = max(utils)
            weights = []
            for a, u in zip(acts, utils):
                w = math.exp((u - mx) / TEMP) * mult.get(a.kind, 1.0)
                if low_slot is not None and a.kind == "attack" and a.target_slot is not None:
                    w *= (low_bias / 0.5) if a.target_slot == low_slot else ((1 - low_bias) / 0.5)
                weights.append(w)
            total = sum(weights) or 1.0
            for a, w in zip(acts, weights):
                a.prob = (1 - self.epsilon) * w / total + self.epsilon / len(acts)
            per_foe[pos] = sorted(acts, key=lambda a: a.prob, reverse=True)[:6]
            cat: dict[str, float] = {}
            mv: dict[str, float] = {}
            for a in acts:
                cat[a.kind] = cat.get(a.kind, 0.0) + a.prob
                if a.move is not None:
                    mv[a.move.id] = mv.get(a.move.id, 0.0) + a.prob
            self.last_prediction[norm(foe.species)] = {"cat": cat, "move": mv}
        if not per_foe:
            return [(1.0, {})]
        positions = sorted(per_foe)
        combos: list[tuple[float, dict[int, FoeAction]]] = [(1.0, {})]
        for pos in positions:
            nxt = []
            for p, combo in combos:
                for a in per_foe[pos]:
                    nxt.append((p * a.prob, {**combo, pos: a}))
            combos = nxt
        if len(positions) == 2:
            fb = self.focus_bias()
            adj = []
            for p, combo in combos:
                a, b = combo[positions[0]], combo[positions[1]]
                if a.kind == b.kind == "attack" and a.target_slot is not None and b.target_slot is not None:
                    p *= (fb / 0.5) if a.target_slot == b.target_slot else ((1 - fb) / 0.5)
                adj.append((p, combo))
            combos = adj
        combos.sort(key=lambda x: x[0], reverse=True)
        combos = combos[:TOP_JOINT]
        z = sum(p for p, _ in combos) or 1.0
        return [(p / z, c) for p, c in combos]

    def _foe_candidates(self, board, pos: int, foe: Mon, rec, values) -> list[FoeAction]:
        moves, complete = self.foe_moves(foe, rec)
        out: list[FoeAction] = []
        fld: Field = board.field
        my_items = sorted(board.me.items())
        # How threatened is this foe (our best damage on it)?
        danger = sum(min(best_damage(m, foe, fld), 1.0) for _, m in my_items)
        for m in moves:
            mid = m.id
            prio = data.PRIORITY.get(mid, 0)
            if mid in data.PROTECT:
                streak = rec.protect_streak if rec is not None else 0
                u = 80 * min(danger, foe.hp) - 18 - (45 if streak else 0)
                out.append(FoeAction(pos, "protect", m, None, False, 4, f"{foe.species}:{mid}", u))
                continue
            if m.is_damaging:
                if mid in data.FIRST_TURN_ONLY and rec is not None and rec.entered_turn != (board_turn(board)):
                    continue
                spread = mid in data.SPREAD_FOES or mid in data.SPREAD_ALL
                if spread:
                    u = 0.0
                    for s, me in my_items:
                        d = damage(foe, m, me, fld, spread=len(my_items) > 1) * m.accuracy / 100
                        u += self._hit_value(d, me, values.get(("me", s), 100.0))
                    if mid in data.SPREAD_ALL:
                        for p2, ally in board.foes.items():
                            if p2 != pos:
                                u -= 100 * min(damage(foe, m, ally, fld, spread=True), ally.hp)
                    out.append(FoeAction(pos, "attack", m, None, True, prio, f"{foe.species}:{mid}->all", u))
                else:
                    for s, me in my_items:
                        d = damage(foe, m, me, fld) * m.accuracy / 100
                        u = self._hit_value(d, me, values.get(("me", s), 100.0))
                        if mid in data.FAKE_OUT:
                            u += 20
                        out.append(FoeAction(pos, "attack", m, s, False, prio, f"{foe.species}:{mid}->{s}", u))
                continue
            # support moves
            u = 6.0
            if mid in data.TAILWIND:
                u = 25 if not fld.opp_tailwind else -30
            elif mid in data.TRICK_ROOM:
                slow = sum(f.stat("spe") for f in board.foes.values()) < sum(x.stat("spe") for x in board.me.values())
                u = (35 if slow else -10) if not fld.trick_room else (-40 if slow else 20)
            elif mid in data.SETUP:
                u = 22 - 40 * sum(min(best_damage(x, foe, fld), 1) for x in board.me.values())
            elif mid in data.SLEEP or mid in data.BURN or mid in data.PARALYZE:
                u = 22
            elif mid in data.REDIRECT or mid in data.HELPING_HAND:
                u = 14
            elif mid in data.HEAL:
                u = 60 * max(0.0, 0.8 - foe.hp)
            out.append(FoeAction(pos, "support", m, None, False, data.PRIORITY.get(mid, 0) + (
                1 if foe.effective_ability() == "prankster" else 0), f"{foe.species}:{mid}", u))
        if not complete and not any(a.kind == "protect" for a in out):
            u = 80 * min(danger, foe.hp) - 24 - (45 if rec is not None and rec.protect_streak else 0)
            out.append(FoeAction(pos, "protect", Move("protect", "normal", "status", 0, 100, "assumed"), None, False,
                                 4, f"{foe.species}:protect?", u))
        bench = getattr(board, "foe_bench", [])
        if bench:
            best_gain = max(
                (sum(min(best_damage(b, x, fld), 1) for x in board.me.values())
                 - sum(min(best_damage(x, b, fld), 1) for x in board.me.values())) for b in bench)
            cur = sum(min(best_damage(foe, x, fld), 1) for x in board.me.values()) - danger
            u = 60 * (best_gain - cur) - 30
            out.append(FoeAction(pos, "switch", None, None, False, 7, f"{foe.species}:switch", u))
        return out

    @staticmethod
    def _hit_value(d: float, target: Mon, value: float) -> float:
        dealt = min(d, target.hp)
        ko = 1.0 if d >= target.hp else max(0.0, (d / max(target.hp, 0.01) - 0.8) / 0.4)
        return (100 * dealt + 35 * ko) * (0.6 + 0.4 * value / 100.0)


def board_turn(board) -> int:
    return getattr(board, "turn", -1)
