"""Offline dry run of the optional LLM module on real-server decision logs.

No network and no API key: the model call is replaced by a stub that always
returns the algorithm's own choice (candidate 0). This measures, per mode,
how often the module WOULD call the model, why, and how large the prompt is,
so the API cost can be estimated before any real experiment.

    python -m experiments.validation.llm_dryrun logs/pokemon/*.jsonl
"""

from __future__ import annotations

import collections
import json
import os
import sys
from dataclasses import dataclass, field

os.environ["POKEMON_LOG"] = "0"

from agent.pokemon import PokemonAgent  # noqa: E402
from agent.pokemon.llm_assist import LLMAssistant, LLMSettings  # noqa: E402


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
    session_id, game_type, seat_position = "dryrun", "pokemon_vgc_doubles_draft", 0


def _player(e):
    t = (e.get("observation") or {}).get("team")
    return next(iter(t)).split(":")[0] if isinstance(t, dict) and t else None


def run(paths: list[str], mode: str) -> dict:
    out = collections.Counter()
    reasons, prompt_chars = collections.Counter(), []

    def stub(settings, messages, schema, timeout):
        prompt_chars.append(sum(len(m["content"]) for m in messages))
        return {"choice": 0, "confidence": 1.0, "reason": "dry run"}, {}

    for path in paths:
        rows = [json.loads(x) for x in open(path, encoding="utf-8")]
        for player in ("p1", "p2"):
            agent = PokemonAgent(seed=1)
            agent.memory.llm = LLMAssistant(LLMSettings(mode=mode, model="dry-run", api_key="none", max_calls=10**6),
                                            complete=stub)
            for e in rows:
                if e.get("kind") != "doubles_turn" or _player(e) != player:
                    continue
                acts = [_Action(r["action_id"], r.get("label"), r.get("input") or {}) for r in e["legal_actions"]]
                agent.memory.llm_time_left = None
                agent.choose_action(_State(acts, e["phase"], {"observation": e["observation"]}), _Ctx())
                out["decisions"] += 1
            st = agent.memory.llm_stats
            out["calls"] += st.get("calls", 0)
            out["skipped"] += st.get("skipped", 0)
    avg = sum(prompt_chars) / len(prompt_chars) if prompt_chars else 0
    return {"mode": mode, **out, "avg_prompt_chars": round(avg), "approx_prompt_tokens": round(avg / 4)}


if __name__ == "__main__":
    files = sys.argv[1:]
    for m in ("selective", "rerank"):
        print(json.dumps(run(files, m)))
