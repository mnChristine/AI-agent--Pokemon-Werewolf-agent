"""Tests for the optional selective LLM assistance (no network: the model call is faked)."""

from __future__ import annotations

import json

import pytest

from agent.pokemon import PokemonAgent
from agent.pokemon.battle import Board, Cand
from agent.pokemon.engine import Field
from agent.pokemon.llm_assist import LLMAssistant, LLMSettings, assess
from tests.test_pokemon_strategy import CTX, PROTECT, doubles_state, foe_targets, move


@pytest.fixture(autouse=True)
def _env(monkeypatch, tmp_path):
    # These tests exercise the optional LLM layer itself, so they turn on its
    # master switch (off by default in the merged project).
    monkeypatch.setenv("POKEMON_LLM_ENABLED", "true")
    monkeypatch.setenv("POKEMON_LOG_DIR", str(tmp_path))
    for k in ("POKEMON_LLM_MODE", "POKEMON_LLM_MODEL", "OPENAI_MODEL", "OPENAI_API_KEY"):
        monkeypatch.delenv(k, raising=False)


def _hybrid(monkeypatch, mode="rerank", answer=None, exc=None):
    monkeypatch.setenv("POKEMON_LLM_MODE", mode)
    monkeypatch.setenv("POKEMON_LLM_MODEL", "test-model")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-secret")
    agent = PokemonAgent(seed=1)
    calls = []

    def fake(settings, messages, schema, timeout):
        calls.append({"messages": messages, "schema": schema, "timeout": timeout})
        if exc:
            raise exc
        return answer(schema) if callable(answer) else answer, {"prompt_tokens": 100, "completion_tokens": 10}

    agent.memory.llm._complete = fake
    return agent, calls


def _state():
    a = move("flareblitz", "fire", "physical", 120, foe_targets("ironhands", "fluttermane"))
    b = move("knockoff", "dark", "physical", 65, foe_targets("ironhands", "fluttermane"))
    c = move("woodhammer", "grass", "physical", 120, foe_targets("ironhands", "fluttermane"))
    return doubles_state([a, b, PROTECT], [c, PROTECT], active=("incineroar", "rillaboom"))


def _last_llm_info(agent):
    lines = [json.loads(x) for x in agent._log_path.read_text().splitlines()]
    return [l for l in lines if l["kind"] == "doubles_turn"][-1]["info"].get("llm")


def test_default_is_algorithm_only():
    a = PokemonAgent(seed=1)
    assert a.llm_mode == "off" and a.memory.llm is None
    a.choose_action(_state(), CTX)
    assert _last_llm_info(a) is None


def test_missing_model_or_key_disables_the_module(monkeypatch):
    monkeypatch.setenv("POKEMON_LLM_MODE", "selective")
    s = LLMSettings.from_env()
    assert s.usable() == (False, "OPENAI_API_KEY not set")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-x")
    assert LLMSettings.from_env().usable() == (False, "POKEMON_LLM_MODEL not set")
    assert "sk-x" not in repr(LLMSettings.from_env())  # the key never appears in reprs / logs


def test_llm_can_only_pick_among_candidates_and_change_is_logged(monkeypatch):
    agent, calls = _hybrid(monkeypatch, answer=lambda schema: {"choice": 1, "confidence": 0.6, "reason": "test"})
    algo_agent = PokemonAgent(seed=1)
    algo = algo_agent.choose_action(_state(), CTX)
    d = agent.choose_action(_state(), CTX)
    info = _last_llm_info(agent)
    assert calls and calls[0]["schema"]["properties"]["choice"]["enum"] == list(range(len(calls[0]["schema"]["properties"]["choice"]["enum"])))
    if info.get("rejected"):
        assert d == algo  # regret guard kept the algorithm's choice
    else:
        assert info["changed"] and info["final"] == info["llm_choice"] and d != algo
    assert "sk-test-secret" not in agent._log_path.read_text()


def test_invalid_llm_output_keeps_algorithm_choice(monkeypatch):
    agent, _ = _hybrid(monkeypatch, answer={"choice": 99, "confidence": 1, "reason": "x"})
    algo = PokemonAgent(seed=1).choose_action(_state(), CTX)
    assert agent.choose_action(_state(), CTX) == algo
    assert _last_llm_info(agent)["rejected"].startswith("invalid choice")


def test_api_failure_or_timeout_keeps_algorithm_choice(monkeypatch):
    agent, _ = _hybrid(monkeypatch, exc=TimeoutError("timed out"))
    algo = PokemonAgent(seed=1).choose_action(_state(), CTX)
    assert agent.choose_action(_state(), CTX) == algo
    info = _last_llm_info(agent)
    assert info["called"] and "timed out" in info["error"]
    assert agent.stats["fallbacks"] == 0  # an LLM failure is not an agent failure


def test_call_limit_and_time_budget(monkeypatch):
    monkeypatch.setenv("POKEMON_LLM_MAX_CALLS", "1")
    agent, calls = _hybrid(monkeypatch, answer={"choice": 0, "confidence": 1, "reason": "ok"})
    agent.choose_action(_state(), CTX)
    agent.choose_action(_state(), CTX)
    assert len(calls) == 1 and _last_llm_info(agent)["skipped"] == "per-game call limit reached"
    agent2, calls2 = _hybrid(monkeypatch, answer={"choice": 0, "confidence": 1, "reason": "ok"})
    st = _state()
    st.raw["observation"]["clock"] = {"decision_seconds_left": 6, "bank_seconds_left": 30}
    agent2.choose_action(st, CTX)
    info = _last_llm_info(agent2)
    assert not calls2  # with 6 s left the agent goes heuristic-only: no search stage, no LLM
    assert info is None or "not enough time" in info["skipped"]


def _cand(label, kind="move", move_id="tackle"):
    return Cand({"type": "move", "move_id": move_id}, label, kind=kind, move_id=move_id)


def _board():
    from agent.pokemon.model import build_mon

    return Board({0: build_mon({"species": "incineroar"}), 1: build_mon({"species": "rillaboom"})},
                 {1: build_mon({"species": "ironhands"}), 2: build_mon({"species": "fluttermane"})},
                 {}, Field(), {})


def test_regret_guard_rejects_a_much_worse_pick():
    results = [(50.0, 50.0, 4.0, 0, _cand("a"), _cand("b")), (20.0, 20.0, 4.0, 0, _cand("c"), _cand("d"))]
    st = LLMSettings(mode="rerank", model="m", api_key="k")
    assistant = LLMAssistant(st, complete=lambda *a: ({"choice": 1, "confidence": 1, "reason": "x"}, {}))
    idx, info = assistant.consider(_board(), results, [(1.0, {})], {}, None)
    assert idx == 0 and info["rejected"].startswith("regret guard")


def test_selective_mode_skips_clear_decisions_and_flags_close_ones():
    st = LLMSettings(mode="selective", model="m", api_key="k")
    clear = [(80.0, 80.0, 3.0, 0, _cand("a"), _cand("b")), (10.0, 10.0, 3.0, 0, _cand("c"), _cand("d"))]
    _, _, skip = assess(_board(), clear, [(1.0, {})], st)
    assert skip.startswith("clear advantage")
    close = [(30.0, 30.0, 10.0, 0, _cand("a", "protect", "protect"), _cand("b")),
             (29.0, 29.0, 10.0, 0, _cand("c"), _cand("d"))]
    score, reasons, skip = assess(_board(), close, [(0.3, {}), (0.3, {}), (0.4, {})], st)
    assert not skip and score >= st.trigger and any("close scores" in r for r in reasons)
