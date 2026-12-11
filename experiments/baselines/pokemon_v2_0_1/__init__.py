"""Pokémon VGC doubles draft agent (rule-based + heuristic scoring + joint search).

Entry point: ``create_agent()`` returns a fresh :class:`PokemonAgent`.
The package depends only on the Python standard library, so it can be
unit-tested without the SDK's network dependencies.
"""

__version__ = "2.0.1"  # FROZEN backup of V2.0.1 (hand-written data tables). Not used at runtime.

from .player import PokemonAgent


def create_agent() -> PokemonAgent:
    return PokemonAgent()


__all__ = ["PokemonAgent", "create_agent", "__version__"]
