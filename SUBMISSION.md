# Team Submission — AltruAgent Final Project

This file covers what Official Rules section 8 asks a repository to show:
the agent's code, run instructions, the version identifier, and a
description of the model services, dependencies, tools and prompts it uses.
Fill in the `TODO` lines before the submission deadline.

- **Team / entry name:** TODO
- **Submitted commit ID (full SHA):** TODO, i.e. the latest commit on the default branch at the deadline
- **Pokémon agent version:** `agent.pokemon.__version__` = 2.0.0, config `D`
- **Werewolf agent version:** TODO (teammate)

## Repository layout

| Path | What it is | Owner |
|---|---|---|
| `altruagent/` | Official SDK (unchanged) | course staff |
| `examples/` | Official examples (unchanged) | course staff |
| `agent/agent.py` | Team router: Pokémon games go to `agent.pokemon`, all other games go to the Werewolf module | team |
| `agent/pokemon/` | Pokémon agent V2 (default config D) | Pokémon member |
| `agent/werewolf_agent.py` | Werewolf agent; must expose `create_agent()` | Werewolf member |
| `experiments/baselines/pokemon_a/` | Pokémon agent V1 (frozen, used only for comparisons) | Pokémon member |
| `experiments/` | Offline simulator, evaluation scripts, results | Pokémon member |
| `tests/test_pokemon_*.py` | Pokémon unit tests | Pokémon member |

## Model services, dependencies, tools, prompts

- **Pokémon:**
  - Purely algorithmic. It uses no LLM, no external API and no prompts, and
    it makes no network calls of its own; only the SDK talks to the game
    server.
  - Python standard library only, plus the SDK.
  - Static data: hand-written type chart, base stats and move tables in
    `agent/pokemon/data.py`, written from public Pokédex knowledge and used
    only as a fallback behind server data.
  - Memory: fresh per match (one agent instance per game). Nothing persists
    between matches.
- **Werewolf:** TODO (teammate). List the model provider and model name,
  where the prompt or strategy file lives, and any extra packages.
- **Runtime dependencies** (`pyproject.toml`): Python ≥ 3.11, `httpx`,
  `python-dotenv`, `mcp>=1.12,<2`. `pytest` for development.
- **Secrets:** the Official Agent Key and any LLM API key live only in
  `.env`, which is git-ignored and never committed.

## Run instructions

```bash
python -m venv .venv
.venv\Scripts\activate            # Windows   (macOS/Linux: source .venv/bin/activate)
pip install -e ".[dev]"
copy .env.example .env            # Windows   (macOS/Linux: cp .env.example .env)
# put ALTRUAGENT_OFFICIAL_AGENT_KEY=eak_live_... into .env
python -m agent --check-tournament
python -m agent --match           # test matches
python -m agent --tournament      # tournament games (only when the team decides)
```

Decision logs are written to `logs/pokemon/<session>.jsonl`. They are
git-ignored and kept locally as audit records (Official Rules section 9).
