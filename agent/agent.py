"""Unified team entry point: one project, two independent specialist agents.

The AltruAgent runtime calls ``create_agent()`` once per game, in that game's
own process, then ``choose_action`` / ``choose_message`` for every decision.
This module only *routes* and *instruments*; the strategies live apart:

* Pokemon VGC doubles draft -> ``agent/pokemon/`` (algorithm only by default)
* Werewolf                  -> ``agent/werewolf.py`` + ``agent/providers.py``
  (LLM-driven, with its own built-in fallbacks)

The game is identified lazily on the first call from ``context.game_type``
(falling back to the state's game name / shape), because ``create_agent()``
receives no arguments.

LLM switches are per game and independent (no global switch):

* ``POKEMON_LLM_ENABLED`` (default ``false``): when not true, the Pokemon
  agent's optional LLM layer is forced off -- no client is created, no key is
  read, no request is ever sent, whatever ``POKEMON_LLM_MODE`` says.
* ``WEREWOLF_LLM_ENABLED`` (default ``true``): when true, the Werewolf agent
  gets its configured provider (``LLM_PROVIDER`` / ``GEMINI_API_KEY`` /
  ``OPENAI_API_KEY``); when false or when no key is configured, it gets a
  provider that fails fast, so the Werewolf agent's own fallbacks play.

The Werewolf provider is built only when a Werewolf game starts, so a
Pokemon game never touches LLM configuration at all.

Every decision prints one tagged line (``[pokemon]`` / ``[werewolf]``) with
the decision source (algorithm / llm / fallback / rule), algorithm and LLM
time, LLM call count and any error. Set ``AGENT_DECISION_LOG=0`` to silence
them. Logs go to stdout only and never touch the game protocol.
"""

from __future__ import annotations

import os
import sys
import threading
import time

POKEMON = "pokemon"
WEREWOLF = "werewolf"


def _truthy(name: str, default: str) -> bool:
    return (os.environ.get(name, default) or "").strip().lower() in ("1", "true", "yes", "on")


def _log(line: str) -> None:
    if _truthy("AGENT_DECISION_LOG", "1"):
        print(line, file=sys.stdout, flush=True)


# ---------------------------------------------------------------------------
# Game detection


def _game_of(state, context) -> str | None:
    game = (getattr(context, "game_type", None) or getattr(state, "game_name", None) or "").lower()
    if game:
        if game.startswith("pokemon"):
            return POKEMON
        if game.startswith("werewolf"):
            return WEREWOLF
        return game
    actions = getattr(state, "legal_actions", None) or []
    if getattr(state, "phase", "") in ("draft", "team_preview") or any(
        a.action_id in ("select_lineup", "doubles_turn") or a.action_id.startswith("draft_pick:") for a in actions
    ):
        return POKEMON
    raw = getattr(state, "raw", None)
    if isinstance(raw, dict) and isinstance(raw.get("game_state"), dict) and "vote_history" in raw["game_state"]:
        return WEREWOLF
    return None


# Kept for compatibility with existing tests and tools.
def _is_pokemon(state, context) -> bool:
    return _game_of(state, context) == POKEMON


# ---------------------------------------------------------------------------
# Werewolf LLM provider: per-game, instrumented, with a per-decision deadline


class _DisabledProvider:
    """Fails fast so the Werewolf agent uses its own fallbacks (no network)."""

    def __init__(self, reason: str) -> None:
        self.reason = reason

    def __repr__(self) -> str:
        return f"DisabledProvider({self.reason})"

    def complete_structured(self, messages, schema_name, schema, *, timeout=None):
        from agent.providers import ProviderError

        raise ProviderError(f"Werewolf LLM unavailable: {self.reason}")


class _InstrumentedProvider:
    """Counts calls, errors and latency per decision, and caps the total LLM
    time of one decision (the Werewolf server idles a player out after 120 s;
    the agent may retry, and a Gemini call may walk through several models)."""

    def __init__(self, inner) -> None:
        self.inner = inner
        self._deadline: float | None = None
        self._lock = threading.Lock()
        self.calls = self.errors = 0
        self.ms = 0.0
        self.last_error: str | None = None

    def __repr__(self) -> str:
        return repr(self.inner)

    def begin(self, budget_s: float | None) -> None:
        with self._lock:
            self._deadline = None if budget_s is None else time.monotonic() + max(0.0, budget_s)
            self.calls = self.errors = 0
            self.ms = 0.0
            self.last_error = None

    def complete_structured(self, messages, schema_name, schema, *, timeout=None):
        from agent.providers import ProviderError

        if self._deadline is not None:
            left = self._deadline - time.monotonic()
            if left < 1.0:
                self.errors += 1
                self.last_error = "decision LLM budget exhausted"
                raise ProviderError("decision LLM budget exhausted")
            timeout = left if timeout is None else min(timeout, left)
        self.calls += 1
        t0 = time.monotonic()
        try:
            return self.inner.complete_structured(messages, schema_name, schema, timeout=timeout)
        except ProviderError as exc:
            self.errors += 1
            self.last_error = f"{type(exc).__name__}: {str(exc)[:160]}"
            raise
        except Exception as exc:  # e.g. a raw socket timeout: let the agent's own fallback handle it
            self.errors += 1
            self.last_error = f"{type(exc).__name__}: {str(exc)[:160]}"
            raise ProviderError(f"LLM call failed ({type(exc).__name__})") from None
        finally:
            self.ms += (time.monotonic() - t0) * 1000


def _werewolf_provider():
    """Build the Werewolf provider from its own settings; never raises."""
    if not _truthy("WEREWOLF_LLM_ENABLED", "true"):
        return _DisabledProvider("WEREWOLF_LLM_ENABLED=false"), False
    try:
        from dotenv import load_dotenv

        load_dotenv()  # no-op for keys already in the environment
    except Exception:
        pass
    from agent.providers import provider_from_env

    try:
        return provider_from_env(), True
    except RuntimeError as exc:  # no key configured: keep playing on the agent's fallbacks
        return _DisabledProvider(str(exc)), False


def _decision_budget(state, kind: str) -> float:
    budget = float(os.environ.get("WEREWOLF_DECISION_BUDGET_S", "100") or 100)
    if kind == "message":
        raw = getattr(state, "raw", None) or {}
        secs = raw.get("messaging_seconds_left") if isinstance(raw, dict) else None
        if isinstance(secs, (int, float)):
            budget = min(budget, max(0.0, float(secs) - 3.0))
    return budget


# ---------------------------------------------------------------------------
# Router


class _Unsupported:
    """Neither Pokemon nor Werewolf: the starter's placeholder (first legal
    action), announced loudly so it can never pass for a specialist."""

    def __init__(self, game: str | None) -> None:
        self.game = game
        _log(f"[router] WARNING game={game!r} is not Pokemon or Werewolf: placeholder (first legal action)")

    def choose_action(self, state, context):
        return state.legal_actions[0]


class TeamAgent:
    """Per-game router. Holds one specialist per game type it has seen; each
    specialist keeps its own memory, so nothing is shared between games."""

    def __init__(self) -> None:
        self._agents: dict[str, object] = {}
        self._ww_provider: _InstrumentedProvider | None = None
        self._ww_llm_on = False
        self._decisions = 0

    # -- delegate selection --------------------------------------------------------
    def _delegate(self, context, state=None):
        game = _game_of(state, context)
        if game in self._agents:
            return self._agents[game]
        if game == POKEMON:
            from agent.pokemon import create_agent as pokemon_agent

            agent = pokemon_agent()
            llm_on = getattr(agent, "llm_mode", "off") != "off"
            _log(f"[router] game=pokemon agent={type(agent).__module__}.{type(agent).__name__} "
                 f"llm={'on' if llm_on else 'off'} session={getattr(context, 'session_id', '')}")
        elif game == WEREWOLF:
            from agent.werewolf import WerewolfAgent

            inner, llm_on = _werewolf_provider()
            self._ww_provider = _InstrumentedProvider(inner)
            self._ww_llm_on = llm_on
            agent = WerewolfAgent(self._ww_provider)
            _log(f"[router] game=werewolf agent=agent.werewolf.WerewolfAgent llm={'on' if llm_on else 'off'} "
                 f"provider={inner!r} session={getattr(context, 'session_id', '')}")
        else:
            agent = _Unsupported(game)
        self._agents[game] = agent
        return agent

    def _get(self, state, context):  # backwards-compatible name
        return self._delegate(context, state)

    # -- decisions ---------------------------------------------------------------------
    def choose_action(self, state, context):
        return self._run("action", state, context)

    def choose_message(self, state, context):
        d = self._delegate(context, state)
        if getattr(d, "choose_message", None) is None:
            from altruagent import TERMINATE_MESSAGING

            return TERMINATE_MESSAGING
        return self._run("message", state, context)

    def on_action_result(self, result, context):
        agent = self._agents.get(_game_of(None, context))
        if agent is None and len(self._agents) == 1:
            agent = next(iter(self._agents.values()))
        fn = getattr(agent, "on_action_result", None)
        if fn is not None:
            fn(result, context)

    def _run(self, kind: str, state, context):
        d = self._delegate(context, state)
        game = _game_of(state, context)
        fn = getattr(d, "choose_action" if kind == "action" else "choose_message")
        t0 = time.monotonic()
        prov = self._ww_provider if game == WEREWOLF else None
        if prov is not None:
            prov.begin(_decision_budget(state, kind))
        llm_before = _pokemon_llm_calls(d) if game == POKEMON else 0
        fb_before = _pokemon_fallbacks(d) if game == POKEMON else 0
        try:
            return fn(state, context)
        finally:
            total = (time.monotonic() - t0) * 1000
            self._decisions += 1
            if game == WEREWOLF and prov is not None:
                if prov.calls == 0:
                    source = "rule"
                elif prov.errors >= prov.calls:
                    source = "fallback"
                else:
                    source = "llm"
                err = f" error={prov.last_error!r}" if prov.last_error else ""
                _log(f"[werewolf] decision={kind} source={source} llm_enabled={self._ww_llm_on} "
                     f"total_ms={total:.0f} algo_ms={max(0.0, total - prov.ms):.0f} llm_ms={prov.ms:.0f} "
                     f"llm_calls={prov.calls} llm_errors={prov.errors}{err}")
            elif game == POKEMON:
                llm_calls = _pokemon_llm_calls(d) - llm_before
                if _pokemon_fallbacks(d) > fb_before:
                    source = "fallback"
                else:
                    source = "llm" if llm_calls else "algorithm"
                _log(f"[pokemon] decision={kind} source={source} llm_enabled={getattr(d, 'llm_mode', 'off') != 'off'} "
                     f"total_ms={total:.0f} llm_calls={llm_calls}")


def _pokemon_llm_calls(agent) -> int:
    stats = getattr(agent, "llm_stats", None)
    if stats is None:
        stats = getattr(getattr(agent, "memory", None), "llm_stats", None)
    return int((stats or {}).get("calls", 0) or 0)


def _pokemon_fallbacks(agent) -> int:
    return int((getattr(agent, "stats", None) or {}).get("fallbacks", 0) or 0)


# Name used by the Werewolf project's entry point and tests.
TournamentAgent = TeamAgent


def create_agent() -> TeamAgent:
    return TeamAgent()
