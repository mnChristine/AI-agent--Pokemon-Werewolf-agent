"""Replay real battle decisions through the frozen 3.0.0 agent and the current agent; list changes.

    python -m experiments.validation.compare_decisions logs/pokemon/*.jsonl

Both agents see exactly the same observations (each seat replayed from its own log, from the
first battle decision), so a difference comes only from the code change.
"""
from __future__ import annotations

import contextlib
import io
import json
import os
import sys
from dataclasses import dataclass, field

os.environ["POKEMON_LOG"] = "0"

from agent.pokemon import PokemonAgent as New  # noqa: E402
from experiments.baselines.pokemon_v3_0_0 import PokemonAgent as Old  # noqa: E402


@dataclass
class _Action:
    action_id: str
    label: str | None = None
    input: dict = field(default_factory=dict)


@dataclass
class _State:
    legal_actions: list
    phase: str
    raw: dict


class _Ctx:
    session_id, game_type, seat_position = "replay", "pokemon_vgc_doubles_draft", 0


def describe(decision) -> str:
    a = decision.input.get("action", decision.input) if hasattr(decision, "input") else decision
    out = []
    for s in ("slot_0", "slot_1"):
        x = a.get(s) or {}
        txt = x.get("move_id") or (f"switch {x.get('species') or x.get('switch_to') or ''}" if x.get("type") == "switch"
                                   else str(x.get("type")))
        if x.get("target") not in (None, 0):
            txt += f"@{x['target']}"
        out.append(txt)
    return " | ".join(out)


def main(paths: list[str]) -> None:
    total = changed = 0
    for path in paths:
        rows = [json.loads(x) for x in open(path, encoding="utf-8")]
        for player in ("p1", "p2"):
            turns = [r for r in rows if r.get("kind") == "doubles_turn"
                     and isinstance((r.get("observation") or {}).get("team"), dict) and r["observation"]["team"]
                     and next(iter(r["observation"]["team"])).split(":")[0] == player]
            if not turns:
                continue
            new, old = New(seed=1), Old(seed=1)
            for r in turns:
                acts = [_Action(a["action_id"], a.get("label"), a.get("input") or {}) for a in r["legal_actions"]]
                st = _State(acts, r["phase"], {"observation": r["observation"]})
                with contextlib.redirect_stderr(io.StringIO()):
                    dn, do = new.choose_action(st, _Ctx()), old.choose_action(st, _Ctx())
                total += 1
                if describe(dn) != describe(do):
                    changed += 1
                    o = r["observation"]
                    active = [m.get("species") for k in ("team", "opponent_team") for m in (o.get(k) or {}).values()
                              if m.get("active")]
                    print(f"{os.path.basename(path)[:8]} {player} turn {o.get('turn')}: "
                          f"{describe(do)}  ->  {describe(dn)}   field={active}")
    print(f"decisions replayed: {total}, changed: {changed} ({100 * changed / max(total, 1):.1f}%)")


if __name__ == "__main__":
    main(sys.argv[1:])
