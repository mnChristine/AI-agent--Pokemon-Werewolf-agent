"""Integration tests for the unified entry point (agent/agent.py).

One project, two independent specialists:
* Pokemon  -> agent.pokemon (algorithm; LLM layer off unless POKEMON_LLM_ENABLED=true)
* Werewolf -> agent.werewolf (LLM-driven via agent.providers; WEREWOLF_LLM_ENABLED)

No test here touches the network: every LLM is a fake, and real network
entry points are replaced with functions that fail the test if called.
"""

from __future__ import annotations

import json
import threading
import time
import urllib.request
from pathlib import Path

import pytest

import agent.agent as entry
from agent.agent import create_agent
from agent.pokemon import PokemonAgent
from agent.providers import ProviderError
from agent.werewolf import WerewolfAgent
from altruagent import TERMINATE_MESSAGING, SendMessage
from tests.test_custom_werewolf_agent import _ww_context, _ww_state
from tests.test_pokemon_strategy import (CTX, PROTECT, Ctx, FakeState, FakeAction, doubles_state, draft_state,
                                         foe_targets, lineup_state, move)

CARDS = json.loads((Path(__file__).parent / "data" / "official_cards.json").read_text(encoding="utf-8"))["cards"]

_LLM_ENV = ("POKEMON_LLM_ENABLED", "POKEMON_LLM_MODE", "POKEMON_LLM_MODEL", "OPENAI_API_KEY", "OPENAI_MODEL",
            "GEMINI_API_KEY", "LLM_PROVIDER", "WEREWOLF_LLM_ENABLED", "WEREWOLF_DECISION_BUDGET_S")


@pytest.fixture(autouse=True)
def _clean(monkeypatch, tmp_path):
    for k in _LLM_ENV:
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("POKEMON_LOG_DIR", str(tmp_path))
    monkeypatch.setenv("AGENT_DECISION_LOG", "1")


@pytest.fixture
def no_network(monkeypatch):
    """Any real HTTP attempt fails the test."""
    calls = []

    def boom(*a, **k):
        calls.append(a)
        raise AssertionError("network call attempted")

    monkeypatch.setattr(urllib.request, "urlopen", boom)
    import httpx

    monkeypatch.setattr(httpx.Client, "send", lambda self, *a, **k: boom(*a))
    return calls


class FakeLLM:
    def __init__(self, *, delay: float = 0.0, fail: Exception | None = None):
        self.calls, self.timeouts, self.delay, self.fail = 0, [], delay, fail

    def complete_structured(self, messages, schema_name, schema, *, timeout=None):
        self.calls += 1
        self.timeouts.append(timeout)
        if self.delay:
            time.sleep(self.delay)
        if self.fail is not None:
            raise self.fail
        if schema_name == "werewolf_action":
            ids = schema["properties"]["action_id"]["enum"]
            return {"action_id": ids[-1], "reasoning_summary": "Following the vote record."}
        return {"decision": "send", "message": "Player3 voted against a confirmed villager.", "recipient": None,
                "claim_target_seat": None, "claim_verdict": "none", "claim_style": "none",
                "stood_down_as_bait": False, "reasoning_summary": "ok"}


def _use_fake_llm(monkeypatch, fake):
    monkeypatch.setenv("GEMINI_API_KEY", "AQ.fake-for-tests")
    import agent.providers as providers

    monkeypatch.setattr(providers, "provider_from_env", lambda: fake)


def _pokemon_game(router, ctx=CTX):
    """A full Pokemon flow through the router: 6 draft picks, team preview, battle turns."""
    pool = list(CARDS)[:18]
    picks = []
    for i in range(6):
        d = router.choose_action(draft_state(pool), ctx)
        picks.append(d.action_id)
        pool = [c for c in pool if f"draft_pick:{c['card_id']}" != d.action_id]
        pool = pool[1:]  # the opponent takes one
    roster = ["Incineroar", "Rillaboom", "Urshifu", "Amoonguss", "Tornadus", "Flutter Mane"]
    lineup = router.choose_action(lineup_state(roster), ctx)
    turns = []
    for _ in range(4):
        st = doubles_state([move("flareblitz", "fire", "physical", 120, foe_targets()), PROTECT],
                           [move("woodhammer", "grass", "physical", 120, foe_targets()), PROTECT])
        turns.append(router.choose_action(st, ctx))
    return picks, lineup, turns


# -- routing -----------------------------------------------------------------------------------


def test_each_game_reaches_its_own_specialist():
    r = create_agent()
    assert isinstance(r._delegate(CTX), PokemonAgent)
    r2 = create_agent()
    assert isinstance(r2._delegate(_ww_context()), WerewolfAgent)
    # detection without a game_type (state shape)
    assert entry._game_of(draft_state(CARDS[:3]), Ctx(game_type="")) == "pokemon"
    assert entry._game_of(_ww_state(("1", "Vote Player1")), Ctx(game_type="")) == "werewolf"


def test_unknown_game_is_a_loud_placeholder_not_a_specialist(capsys):
    r = create_agent()
    st = FakeState([FakeAction("x")], game_name="red_alert")
    assert r.choose_action(st, Ctx(game_type="red_alert")).action_id == "x"
    assert "is not Pokemon or Werewolf" in capsys.readouterr().out


def test_a_broken_specialist_import_is_not_hidden(monkeypatch):
    import builtins

    real_import = builtins.__import__

    def fake_import(name, *a, **k):
        if name == "agent.werewolf":
            raise ImportError("simulated broken werewolf module")
        return real_import(name, *a, **k)

    monkeypatch.setattr(builtins, "__import__", fake_import)
    with pytest.raises(ImportError):
        create_agent()._delegate(_ww_context())


# -- Pokemon: zero LLM -------------------------------------------------------------------------


def test_pokemon_full_flow_makes_zero_llm_calls_even_with_werewolf_llm_on(monkeypatch, no_network, capsys):
    # Worst case: every LLM variable set as if both games wanted one.
    monkeypatch.setenv("WEREWOLF_LLM_ENABLED", "true")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-not-for-pokemon")
    monkeypatch.setenv("POKEMON_LLM_MODE", "selective")
    monkeypatch.setenv("POKEMON_LLM_MODEL", "gpt-test")
    called = []
    import agent.providers as providers

    monkeypatch.setattr(providers, "provider_from_env", lambda: called.append(1))
    r = create_agent()
    picks, lineup, turns = _pokemon_game(r)
    pk = r._delegate(CTX)
    assert len(set(picks)) == 6 and lineup["type"] == "select_lineup" and len(turns) == 4
    assert pk.llm_mode == "off" and pk.memory.llm is None
    assert pk.memory.llm_stats["calls"] == 0 and pk.stats["fallbacks"] == 0
    assert not no_network and not called  # no HTTP, and the Werewolf provider was never built
    out = capsys.readouterr().out
    assert "[router] game=pokemon" in out and "llm=off" in out
    assert out.count("[pokemon] decision=action source=algorithm") == 11 and "llm_calls=0" in out


def test_pokemon_runs_without_any_api_key(no_network):
    r = create_agent()
    picks, lineup, turns = _pokemon_game(r)
    assert len(picks) == 6 and len(turns) == 4 and not no_network


def test_pokemon_master_switch_really_controls_the_llm_layer(monkeypatch):
    monkeypatch.setenv("POKEMON_LLM_MODE", "selective")
    monkeypatch.setenv("POKEMON_LLM_MODEL", "gpt-test")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    from agent.pokemon.llm_assist import LLMSettings

    assert LLMSettings.from_env().mode == "off" and LLMSettings.from_env().api_key == ""
    monkeypatch.setenv("POKEMON_LLM_ENABLED", "true")
    assert LLMSettings.from_env().mode == "selective"  # the switch is real, both ways


# -- Werewolf: LLM on -------------------------------------------------------------------------------


def test_werewolf_uses_its_llm_and_logs_the_source(monkeypatch, capsys):
    fake = FakeLLM()
    _use_fake_llm(monkeypatch, fake)
    r = create_agent()
    ctx = _ww_context()
    msg = r.choose_message(_ww_state(phase="messaging", day=1, version=2), ctx)
    act = r.choose_action(_ww_state(("1", "Vote Player1"), ("3", "Vote Player3"), ("7", "Abstain"), version=3), ctx)
    assert isinstance(msg, SendMessage) and act.action.action_id == "3"
    assert fake.calls == 2 and all(t is not None and t <= 100 for t in fake.timeouts)
    out = capsys.readouterr().out
    assert "[router] game=werewolf" in out and "llm=on" in out
    assert out.count("[werewolf] decision=") == 2 and "source=llm" in out and "llm_calls=1" in out


def test_werewolf_llm_switch_off_uses_the_agents_own_fallbacks(monkeypatch, capsys, no_network):
    monkeypatch.setenv("WEREWOLF_LLM_ENABLED", "false")
    monkeypatch.setenv("GEMINI_API_KEY", "AQ.fake")
    r = create_agent()
    ctx = _ww_context()
    assert r.choose_message(_ww_state(phase="messaging", day=1, version=2), ctx) is TERMINATE_MESSAGING
    act = r.choose_action(_ww_state(("7", "Abstain"), ("3", "Vote Player3"), version=3), ctx)
    assert act.action.action_id == "3"  # the agent's own fallback skips Abstain
    out = capsys.readouterr().out
    assert "llm=off" in out and "source=fallback" in out and not no_network


def test_werewolf_without_api_key_still_plays_and_create_agent_never_crashes(capsys, no_network):
    r = create_agent()  # the original Werewolf entry point raised here without a key
    act = r.choose_action(_ww_state(("1", "Vote Player1"), ("3", "Vote Player3"), version=3), _ww_context())
    assert act.action.action_id in ("1", "3")
    assert "No LLM API key" in capsys.readouterr().out


def test_werewolf_decision_budget_caps_llm_time(monkeypatch):
    monkeypatch.setenv("WEREWOLF_DECISION_BUDGET_S", "0.5")
    fake = FakeLLM(delay=0.4)
    _use_fake_llm(monkeypatch, fake)
    r = create_agent()
    fake.fail = ProviderError("bad json")  # force the agent's retry
    t0 = time.monotonic()
    r.choose_action(_ww_state(("1", "Vote Player1"), ("3", "Vote Player3"), version=3), _ww_context())
    assert time.monotonic() - t0 < 1.5 and fake.calls <= 2
    assert all(t is None or t <= 0.5 for t in fake.timeouts)
    st = _ww_state(phase="messaging", day=1, version=4, secs_left=10.0)
    assert entry._decision_budget(st, "message") <= 7.0


# -- isolation -------------------------------------------------------------------------------------


def test_werewolf_llm_failure_or_timeout_does_not_touch_pokemon(monkeypatch, no_network, capsys):
    _use_fake_llm(monkeypatch, FakeLLM(fail=TimeoutError("simulated LLM timeout")))
    ww = create_agent()
    act = ww.choose_action(_ww_state(("1", "Vote Player1"), ("3", "Vote Player3"), version=3), _ww_context())
    assert act.action.action_id in ("1", "3")  # a raw timeout becomes the agent's own fallback, not a crash
    assert "source=fallback" in capsys.readouterr().out
    pk = create_agent()
    picks, lineup, turns = _pokemon_game(pk)
    assert len(turns) == 4 and pk._delegate(CTX).stats["fallbacks"] == 0


def test_both_games_concurrently_pokemon_never_waits_for_werewolf_llm(monkeypatch):
    slow = FakeLLM(delay=1.5)
    _use_fake_llm(monkeypatch, slow)
    done = {}

    def werewolf():
        r = create_agent()
        r.choose_action(_ww_state(("1", "Vote Player1"), ("3", "Vote Player3"), version=3), _ww_context())
        done["werewolf"] = time.monotonic()

    def pokemon():
        r = create_agent()
        _pokemon_game(r)
        done["pokemon"] = time.monotonic()

    t0 = time.monotonic()
    threads = [threading.Thread(target=werewolf), threading.Thread(target=pokemon)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(30)
    assert set(done) == {"werewolf", "pokemon"}
    assert done["pokemon"] < done["werewolf"]  # Pokemon finished while the Werewolf LLM was still busy
    assert done["werewolf"] - t0 >= 1.5


def test_game_state_and_memory_never_leak_between_games_or_seats(monkeypatch):
    _use_fake_llm(monkeypatch, FakeLLM())
    a, b = create_agent(), create_agent()
    from altruagent import DecisionContext

    ca = _ww_context(seat=2)
    cb = DecisionContext(session_id="ww-2", tournament_id=None, game_type="werewolf", agent_id="a4", seat_position=4)
    a.choose_message(_ww_state(phase="messaging", day=1, version=2, messages=[(1, 5, "Player1 is lying")]), ca)
    wa, wb = a._delegate(ca), b._delegate(cb)
    assert wa is not wb and wa._transcript and not wb._transcript
    p1, p2 = create_agent(), create_agent()
    _pokemon_game(p1)
    assert p1._delegate(CTX).memory is not p2._delegate(CTX).memory
    assert p1._delegate(CTX).memory.cards and not p2._delegate(CTX).memory.cards


# -- full SDK pipeline (altruagent.runner.run_game with a scripted session) ----------------------


def test_sdk_runner_plays_a_werewolf_day_through_the_router(monkeypatch):
    from altruagent import DecisionContext
    from altruagent.runner import run_game
    from tests.test_runner import FakeMCPGameSession, no_sleep, play_action_result, result_dict, terminal_state

    class Session(FakeMCPGameSession):  # the real MCPGameSession accepts reasoning_summary
        def play_action(self, *, action_id=None, action=None, state_version, reasoning_summary=None):
            self.summaries = getattr(self, "summaries", []) + [reasoning_summary]
            return super().play_action(action_id=action_id, action=action, state_version=state_version)

    _use_fake_llm(monkeypatch, FakeLLM())
    ctx = DecisionContext(session_id="ww-1", tournament_id=None, game_type="werewolf", agent_id="a2", seat_position=2)
    chat = _ww_state(phase="messaging", day=1, version=2)
    vote = _ww_state(("1", "Vote Player1"), ("3", "Vote Player3"), ("7", "Abstain"), day=1, version=3)
    game = (Session(session_id="ww-1")
            .queue_state(chat, vote, terminal_state(session_id="ww-1", game_type="werewolf"))
            .queue_send_message({"accepted": True, "phase": "moving", "message": {"seq": 1, "type": "chat"}})
            .queue_play_action(play_action_result())
            .queue_result(result_dict(session_id="ww-1")))
    result = run_game(game, ctx, create_agent(), sleep=no_sleep, log=lambda *_: None)
    assert result.is_terminal
    assert game.send_message_calls[0]["message_type"] == "chat"
    assert game.play_action_calls[0]["action_id"] == "3"
    assert game.summaries == ["Following the vote record."]


def test_sdk_runner_plays_a_pokemon_draft_pick_through_the_router(no_network):
    from altruagent import DecisionContext, GameState
    from altruagent.runner import run_game
    from tests.test_runner import FakeMCPGameSession, no_sleep, play_action_result, result_dict, terminal_state

    pool = CARDS[:6]
    actions = [{"action_id": f"draft_pick:{c['card_id']}", "label": f"Draft {c['card_id']}",
                "input": {"action_id": f"draft_pick:{c['card_id']}", "action": {"type": "draft_pick", "card_id": c["card_id"]}}}
               for c in pool]
    st = GameState.from_mcp_state({"session_id": "pk-1", "game_type": "pokemon_vgc_doubles_draft", "status": "in_progress",
                                   "state_version": 1, "phase": "draft", "is_current_actor": True, "is_terminal": False,
                                   "observation": {"phase": "draft", "available_cards": pool, "rosters": {}},
                                   "legal_actions": {"state_version": 1, "actions": actions}})
    ctx = DecisionContext(session_id="pk-1", tournament_id=None, game_type="pokemon_vgc_doubles_draft", agent_id="a0")
    game = (FakeMCPGameSession(session_id="pk-1")
            .queue_state(st, terminal_state(session_id="pk-1", game_type="pokemon_vgc_doubles_draft"))
            .queue_play_action(play_action_result())
            .queue_result(result_dict(session_id="pk-1")))
    result = run_game(game, ctx, create_agent(), sleep=no_sleep, log=lambda *_: None)
    assert result.is_terminal
    sent = game.play_action_calls[0]
    assert (sent["action_id"] or "").startswith("draft_pick:") or (sent["action"] or {}).get("type") == "draft_pick"
    assert not no_network
