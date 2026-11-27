"""Pokémon VGC doubles draft agent (rule-based + heuristic scoring + joint search).

Entry point: ``create_agent()`` returns a fresh :class:`PokemonAgent`.
The package depends only on the Python standard library, so it can be
unit-tested without the SDK's network dependencies.
"""

__version__ = "2.0.0"  # V2: agent D (see README). V1 = experiments/baselines/pokemon_a

from .player import PokemonAgent


def create_agent() -> PokemonAgent:
    return PokemonAgent()


__all__ = ["PokemonAgent", "create_agent", "__version__"]
