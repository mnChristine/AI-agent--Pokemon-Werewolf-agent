"""Unit tests for the custom Gemini provider and Werewolf agent (no network)."""

from __future__ import annotations

import json
from types import SimpleNamespace

import httpx
import pytest

import agent.agent as agent_entry
from agent.providers import GeminiProvider, ProviderError, provider_from_env
from agent.werewolf import WerewolfAgent
from altruagent import DecisionContext, GameState, SendMessage, TERMINATE_MESSAGING


def _ww_context(seat: int = 2) -> DecisionContext:
    return DecisionContext(
        session_id="ww-1",
        tournament_id=None,
        game_type="werewolf",
        agent_id=f"a{seat}",
        seat_position=seat,
    )


def _ww_state(
    *legal_pairs: tuple[str, str],
    phase: str = "moving",
    sub_phase: str = "day_vote",
    day: int = 1,
    version: int = 1,
    observation: str = "You are Player2. Your role: villager.",
    alive: list[str] | None = None,
    dead: list[dict] | None = None,
    vote_history: list | dict | None = None,
    messages: list[tuple] = (),
    secs_left: float | None = 60.0,
) -> GameState:
    players = [{"position": i, "name": f"Player{i}", "agent_id": f"a{i}"} for i in range(7)]
    raw = {
        "session_id": "ww-1",
        "game_type": "werewolf",
        "phase": phase,
        "status": "active",
        "state_version": version,
        "is_terminal": False,
        "is_current_actor": bool(legal_pairs),
        "your_position": 2,
        "players": players,
        "eliminated": False,
        "observation": observation,
        "game_state": {
            "phase": sub_phase,
            "day": day,
            "alive": alive if alive is not None else [p["name"] for p in players],
            "dead": dead or [],
            "vote_history": vote_history if vote_history is not None else [],
        },
        "legal_actions": {
            "state_version": version,
            "actions": [
                {"action_id": aid, "label": label, "input": {}} for aid, label in legal_pairs
            ],
        },
        "new_messages": [
            {
                "seq": m[0],
                "sender": m[1],
                "content": m[2],
                "recipients": list(m[3]) if len(m) > 3 else [],
                "type": "chat",
            }
            for m in messages
        ],
    }
    if secs_left is not None and phase == "messaging":
        raw["messaging_seconds_left"] = secs_left
    return GameState.from_mcp_state(raw)


class FakeProvider:
    def __init__(self, *answers: dict | Exception) -> None:
        self._answers = list(answers)
        self.calls: list[dict] = []

    def complete_structured(self, messages, schema_name, schema, *, timeout=None):
        self.calls.append({"messages": messages, "schema_name": schema_name, "schema": schema})
        item = self._answers.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


def test_gemini_provider_formats_request_and_falls_back_on_503():
    seen_urls: list[str] = []
    seen_headers: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen_urls.append(str(request.url))
        seen_headers.append(dict(request.headers))
        body = json.loads(request.content)
        assert body["systemInstruction"]["parts"][0]["text"] == "SYS"
        assert body["generationConfig"]["responseMimeType"] == "application/json"
        if "primary-model" in str(request.url):
            return httpx.Response(503, json={"error": {"code": 503}})
        return httpx.Response(
            200,
            json={"candidates": [{"content": {"parts": [{"text": '{"action_id": "3"}'}]}}]},
        )

    provider = GeminiProvider(
        "AQ.test_secret_key",
        model="primary-model",
        fallback_models=["backup-model"],
        transport=httpx.MockTransport(handler),
    )
    out = provider.complete_structured(
        [{"role": "system", "content": "SYS"}, {"role": "user", "content": "USER"}],
        "test",
        {"type": "object"},
    )
    assert out == {"action_id": "3"}
    assert "primary-model" in seen_urls[0] and "backup-model" in seen_urls[1]
    assert seen_headers[0]["x-goog-api-key"] == "AQ.test_secret_key"
    assert "AQ.test_secret_key" not in repr(provider)


def test_gemini_provider_does_not_leak_key_on_error():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(401, json={"error": {"message": "bad key"}})

    provider = GeminiProvider(
        "AQ.super_secret",
        model="m1",
        fallback_models=[],
        transport=httpx.MockTransport(handler),
    )
    with pytest.raises(ProviderError) as exc_info:
        provider.complete_structured([{"role": "user", "content": "hi"}], "t", {})
    assert "AQ.super_secret" not in str(exc_info.value)


def test_werewolf_agent_keeps_cross_day_chat_memory_and_avoids_abstain():
    provider = FakeProvider(
        {"decision": "send", "message": "Player4 is quiet.", "recipient": None},
        {"action_id": "4", "reasoning_summary": "Voting for Player4."},
    )
    agent = WerewolfAgent(provider)
    ctx = _ww_context()

    msg = agent.choose_message(
        _ww_state(phase="messaging", day=1, version=2, messages=[(0, 5, "I suspect Player4.")]),
        ctx,
    )
    assert isinstance(msg, SendMessage) and msg.recipients == []

    # Day 2 voting: state.new_messages is empty, but Day 1 chat must still be in chat_history.
    move = agent.choose_action(
        _ww_state(("0", "Vote Player0"), ("4", "Vote Player4"), ("7", "Abstain"), day=2, version=5),
        ctx,
    )
    assert move.action.action_id == "4"
    # Abstain ("7") was filtered out from the schema offered to the model.
    assert provider.calls[1]["schema"]["properties"]["action_id"]["enum"] == ["0", "4"]
    user_payload = json.loads(provider.calls[1]["messages"][1]["content"])
    assert any("I suspect Player4." in entry["untrusted_player_message"] for entry in user_payload["chat_history"])


def test_werewolf_seer_skips_already_investigated_seats():
    provider = FakeProvider(
        {"action_id": "1", "reasoning_summary": "Checking Player1."},
        {"action_id": "3", "reasoning_summary": "Checking Player3."},
    )
    agent = WerewolfAgent(provider)
    ctx = _ww_context()

    m1 = agent.choose_action(
        _ww_state(
            ("0", "Investigate Player0"),
            ("1", "Investigate Player1"),
            ("3", "Investigate Player3"),
            sub_phase="night_seer",
            observation="You are Player2. Your role: seer.",
            version=1,
        ),
        ctx,
    )
    assert m1.action.action_id == "1"

    m2 = agent.choose_action(
        _ww_state(
            ("0", "Investigate Player0"),
            ("1", "Investigate Player1"),
            ("3", "Investigate Player3"),
            sub_phase="night_seer",
            observation="You are Player2. Your role: seer.\nPlayer0 is a villager.",
            version=4,
        ),
        ctx,
    )
    assert m2.action.action_id == "3"
    # Both seat 0 (from observation) and seat 1 (checked on Night 1) were excluded.
    assert provider.calls[1]["schema"]["properties"]["action_id"]["enum"] == ["3"]


def test_werewolf_wolf_sanitizes_summary_and_can_send_private_dm():
    provider = FakeProvider(
        {"decision": "send", "message": "Let us kill Player5 tonight.", "recipient": 4},
        {"action_id": "5", "reasoning_summary": "I am a wolf teaming with my ally."},
    )
    agent = WerewolfAgent(provider)
    ctx = _ww_context()

    msg = agent.choose_message(
        _ww_state(
            phase="messaging",
            observation="You are Player2. Your role: werewolf. Fellow wolf: Player4.",
            version=2,
        ),
        ctx,
    )
    assert isinstance(msg, SendMessage) and msg.recipients == [4]

    move = agent.choose_action(
        _ww_state(
            ("4", "Vote Player4"),
            ("5", "Vote Player5"),
            observation="You are Player2. Your role: werewolf. Fellow wolf: Player4.",
            version=3,
        ),
        ctx,
    )
    assert move.action.action_id == "5"
    assert "ally" not in move.reasoning_summary.lower()
    assert "i am a wolf" not in move.reasoning_summary.lower()

    # Also scrub subtle team leaks like "our side" and verify 3rd message allowed for wolf coordination.
    p2 = FakeProvider(
        {"decision": "send", "message": "If we want to win, kill Player5 with me.", "recipient": 4},
        {"decision": "send", "message": "Player5 seems suspicious.", "recipient": None},
        {"decision": "send", "message": "Let us vote carefully.", "recipient": None},
        {"action_id": "5", "reasoning_summary": "Threat to our side."},
    )
    w2 = WerewolfAgent(p2)
    s_msg = _ww_state(
        phase="messaging",
        observation="You are Player2. Your role: werewolf. Fellow wolf: Player4.",
        version=10,
    )
    assert w2.choose_message(s_msg, ctx).recipients == [4]
    assert w2.choose_message(s_msg, ctx).recipients == []
    assert w2.choose_message(s_msg, ctx).recipients == []
    assert w2.choose_message(s_msg, ctx) is TERMINATE_MESSAGING
    m_leak = w2.choose_action(
        _ww_state(
            ("5", "Kill Player5"),
            sub_phase="night_wolf",
            observation="You are Player2. Your role: werewolf. Fellow wolf: Player4.",
            version=11,
        ),
        ctx,
    )
    assert "our side" not in m_leak.reasoning_summary.lower()


def test_werewolf_fallback_on_provider_failure():
    provider = FakeProvider(ProviderError("down"), ProviderError("still down"))
    agent = WerewolfAgent(provider)
    ctx = _ww_context()

    assert agent.choose_message(_ww_state(phase="messaging"), ctx) is TERMINATE_MESSAGING

    provider2 = FakeProvider(ProviderError("down"), ProviderError("still down"))
    agent2 = WerewolfAgent(provider2)
    move = agent2.choose_action(_ww_state(("7", "Abstain"), ("3", "Vote Player3")), ctx)
    # Even on fallback, Abstain is skipped in favor of a real target.
    assert move.action.action_id == "3"


def test_create_agent_and_provider_from_env(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "AQ.fake")
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("LLM_PROVIDER", raising=False)

    prov = provider_from_env()
    assert isinstance(prov, GeminiProvider)

    router = agent_entry.create_agent()
    assert router._delegate(SimpleNamespace(game_type="werewolf")) is router._delegate(_ww_context())


def test_werewolf_fake_claim_ledger_stand_down_and_suspicion_scores():
    provider = FakeProvider(
        {
            "decision": "send",
            "message": "I have strong info on Player4, trust me today.",
            "recipient": None,
            "claim_target_seat": 4,
            "claim_verdict": "suspicious",
            "claim_style": "soft",
            "stood_down_as_bait": False,
        },
        {
            "decision": "send",
            "message": "I was baiting wolf kills, follow the real Seer Player5!",
            "recipient": None,
            "claim_target_seat": None,
            "claim_verdict": "none",
            "claim_style": "none",
            "stood_down_as_bait": True,
        },
        {"action_id": "4", "reasoning_summary": "Voting for Player4 based on vote history."},
    )
    agent = WerewolfAgent(provider)
    ctx = _ww_context()

    # Day 1: Villager soft-claims on Player4 -> recorded in my_claimed_checks.
    m1 = agent.choose_message(_ww_state(phase="messaging", day=1, version=2), ctx)
    assert isinstance(m1, SendMessage)

    # Day 2: Player5 reveals as Seer; Player0 died Villager after Player4 voted them,
    # while Player3 voted confirmed dead Wolf Player1.
    s2 = _ww_state(
        phase="messaging",
        day=2,
        version=5,
        alive=["Player2", "Player3", "Player4", "Player5", "Player6"],
        dead=[
            {"name": "Player0", "role": "villager", "cause": "vote"},
            {"name": "Player1", "role": "werewolf", "cause": "vote"},
        ],
        vote_history=[
            {
                "day": 1,
                "votes": {
                    "Player2": "Player1",
                    "Player3": "Player1",
                    "Player4": "Player0",
                    "Player5": "Player1",
                    "Player6": "Abstain",
                },
            }
        ],
        messages=[(10, 5, "I am the real Seer. Checked Player4: wolf!")],
    )
    m2 = agent.choose_message(s2, ctx)
    assert isinstance(m2, SendMessage)
    p2_payload = json.loads(provider.calls[1]["messages"][1]["content"])
    assert p2_payload["my_claimed_checks"][0]["seat"] == 4
    assert p2_payload["my_claimed_checks"][0]["style"] == "soft"
    assert len(p2_payload["other_seer_claims"]) == 1

    # Day 2 vote: backed_down_as_bait is now True, and Player4 tops suspicion_scores (+2.0 + 1.5 + silent 1.0).
    s2_vote = _ww_state(
        ("3", "Vote Player3"),
        ("4", "Vote Player4"),
        ("6", "Vote Player6"),
        day=2,
        version=6,
        alive=["Player2", "Player3", "Player4", "Player5", "Player6"],
        dead=[
            {"name": "Player0", "role": "villager", "cause": "vote"},
            {"name": "Player1", "role": "werewolf", "cause": "vote"},
        ],
        vote_history=[
            {
                "day": 1,
                "votes": {
                    "Player2": "Player1",
                    "Player3": "Player1",
                    "Player4": "Player0",
                    "Player5": "Player1",
                    "Player6": "Abstain",
                },
            }
        ],
    )
    mv = agent.choose_action(s2_vote, ctx)
    assert mv.action.action_id == "4"
    vote_payload = json.loads(provider.calls[2]["messages"][1]["content"])
    assert vote_payload["backed_down_as_bait"] is True
    board = vote_payload["suspicion_scores"]
    assert board[0]["seat"] == 4 and board[0]["score"] > board[-1]["score"]
    assert board[-1]["seat"] in (3, 5) and board[-1]["score"] < 0


def test_werewolf_wolf_table_signals_and_incoming_dm_logging():
    logs: list[str] = []
    provider = FakeProvider(
        {
            "decision": "send",
            "message": "Joining the consensus on Player0.",
            "recipient": None,
            "claim_target_seat": None,
            "claim_verdict": "none",
            "claim_style": "none",
            "stood_down_as_bait": False,
        }
    )
    agent = WerewolfAgent(provider, log=logs.append)
    ctx = _ww_context(seat=2)
    s = _ww_state(
        phase="messaging",
        day=1,
        version=2,
        observation="You are Player2. Your role: werewolf. Fellow wolf: Player4.",
        messages=[
            (0, 4, "Let's kill Player5 tonight.", [2]),
            (1, 1, "Let's vote Player0 by order."),
            (2, 3, "Yes, Player0 is sequential, let's vote Player0."),
            (3, 5, "Wait, I checked Player4—vote Player4 now!"),
        ],
    )
    agent.choose_message(s, ctx)
    assert any("DM from Player4" in line for line in logs)
    payload = json.loads(provider.calls[0]["messages"][1]["content"])
    signals = payload["wolf_table_signals"]
    pushes = {p["target_seat"]: p for p in signals["today_public_pushes"]}
    assert pushes[0]["supporter_count"] == 2 and pushes[0]["ready_for_3rd_follower"] is True
    # Player5 pushed non-sequential Player4 -> flagged as possible Seer suspect.
    assert any(r["seat"] == 5 for r in signals["non_sequential_pushers"])
