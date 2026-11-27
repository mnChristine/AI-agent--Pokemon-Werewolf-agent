"""Team agent entry point: routes each game to its own strategy module.

The runtime calls ``create_agent()`` once per game (in that game's own
process) and then ``choose_action(state, context)`` for every decision.
This file only *routes*; the strategies live in their own packages so the
Pokémon and Werewolf halves of the team can be developed and merged
independently:

* Pokémon  -> ``agent/pokemon/``           (``agent.pokemon.create_agent``)
* Werewolf -> ``agent/werewolf_agent.py``  (teammate's module, must expose
  ``create_agent()``); until it exists, a minimal fallback plays the first
  legal action and lets messaging rounds end automatically.

The game is detected lazily on the first call (``context.game_type``),
because ``create_agent()`` itself receives no arguments.
"""

from __future__ import annotations

import importlib
import os

WEREWOLF_MODULE = os.environ.get("WEREWOLF_AGENT_MODULE", "agent.werewolf_agent")


def _is_pokemon(state, context) -> bool:
    game = (getattr(context, "game_type", None) or getattr(state, "game_name", "") or "").lower()
    if game:
        return game.startswith("pokemon")
    actions = getattr(state, "legal_actions", []) or []
    return getattr(state, "phase", "") in ("draft", "team_preview") or any(
        a.action_id in ("select_lineup", "doubles_turn") or a.action_id.startswith("draft_pick:") for a in actions
    )


class _FirstLegal:
    """Placeholder used only when no Werewolf module is installed."""

    def choose_action(self, state, context):
        return state.legal_actions[0]


def _werewolf_delegate():
    try:
        return importlib.import_module(WEREWOLF_MODULE).create_agent()
    except ModuleNotFoundError as exc:
        if exc.name == WEREWOLF_MODULE:  # the module itself isn't there yet
            return _FirstLegal()
        raise  # a real import error inside the teammate's code: show it


class TeamAgent:
    def __init__(self) -> None:
        self._delegate = None

    def _get(self, state, context):
        if self._delegate is None:
            if _is_pokemon(state, context):
                from agent.pokemon import create_agent as pokemon_agent

                self._delegate = pokemon_agent()
            else:
                self._delegate = _werewolf_delegate()
        return self._delegate

    def choose_action(self, state, context):
        d = self._get(state, context)
        fn = getattr(d, "choose_action", None) or d
        return fn(state, context)

    def choose_message(self, state, context):
        d = self._get(state, context)
        fn = getattr(d, "choose_message", None)
        if fn is None:
            from altruagent import TERMINATE_MESSAGING

            return TERMINATE_MESSAGING
        return fn(state, context)

    def on_action_result(self, result, context):
        fn = getattr(self._delegate, "on_action_result", None)
        if fn is not None:
            fn(result, context)


def create_agent() -> TeamAgent:
    return TeamAgent()
