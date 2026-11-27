"""Pokémon VGC doubles draft agent (rule-based + heuristic scoring + joint search).

Entry point: ``create_agent()`` returns a fresh :class:`PokemonAgent`.
The package depends only on the Python standard library, so it can be
unit-tested without the SDK's network dependencies.
"""

__version__ = "1.0.0"  # V1, frozen before the optimisation round (Agent A)

from .player import PokemonAgent


def create_agent() -> PokemonAgent:
    return PokemonAgent()


__all__ = ["PokemonAgent", "create_agent"]
