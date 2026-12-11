"""Pokémon VGC doubles draft agent (rule-based + heuristic scoring + joint search).

Entry point: ``create_agent()`` returns a fresh :class:`PokemonAgent`.
The package depends only on the Python standard library, so it can be
unit-tested without the SDK's network dependencies.
"""

__version__ = "3.1.0"  # V3.1: mechanics coverage. 3.0.0 = experiments/baselines/pokemon_v3_0_0

from .player import PokemonAgent


def create_agent() -> PokemonAgent:
    return PokemonAgent()


__all__ = ["PokemonAgent", "create_agent", "__version__"]
