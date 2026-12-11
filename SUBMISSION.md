# Team Submission — AltruAgent Final Project

This file covers what Official Rules section 8 asks a repository to show:
the agent's code, run instructions, the version identifier, and a
description of the model services, dependencies, tools and prompts it uses.
Fill in the `TODO` lines before the submission deadline.

- **Team / entry name:** TODO
- **Submitted commit ID (full SHA):** TODO, i.e. the latest commit on the default branch at the deadline
- **Pokémon agent version:** `agent.pokemon.__version__` = 3.1.0, config `D`, `POKEMON_LLM_ENABLED=false` (LLM layer forced off)
- **Werewolf agent version:** TODO (teammate) — `agent/werewolf.py` + `agent/providers.py`, `WEREWOLF_LLM_ENABLED=true`

## Repository layout

| Path | What it is | Owner |
|---|---|---|
| `altruagent/` | Official SDK (unchanged) | course staff |
| `examples/` | Official examples (unchanged) | course staff |
| `agent/agent.py` | Team router: Pokémon → `agent.pokemon`, Werewolf → `agent.werewolf`, per-game LLM switches, per-decision logs, Werewolf LLM time guard | team |
| `agent/pokemon/` | Pokémon agent V3 "D+" (default config D, LLM off) | Pokémon member |
| `agent/pokemon/showdown_data/` | Pinned Pokémon Showdown data snapshot (MIT, see its LICENSE) | third party |
| `tools/showdown/` | Offline import script for that snapshot | Pokémon member |
| `experiments/baselines/pokemon_v2_0_1/` | Pokémon agent 2.0.1 (hand-written tables), kept as backup | Pokémon member |
| `experiments/baselines/pokemon_v3_0_0/` | Pokémon agent 3.0.0, kept as backup | Pokémon member |
| `agent/werewolf.py` | Werewolf agent (`WerewolfAgent`: memory, vote analysis, role prompts, fallbacks) | Werewolf member |
| `agent/providers.py` | Werewolf LLM providers (Gemini default, OpenAI, auto fallback) | Werewolf member |
| `tests/test_custom_werewolf_agent.py` | Werewolf unit tests | Werewolf member |
| `tests/test_integration_router.py` | Routing, LLM isolation, concurrency, state isolation | team |
| `experiments/baselines/pokemon_a/` | Pokémon agent V1 (frozen, used only for comparisons) | Pokémon member |
| `experiments/` | Offline simulator, evaluation scripts, results | Pokémon member |
| `tests/test_pokemon_*.py` | Pokémon unit tests | Pokémon member |

## Model services, dependencies, tools, prompts

- **Pokémon:**
  - Default (submitted) configuration: purely algorithmic. It uses no LLM,
    no external API and no prompts, and it makes no network calls of its
    own; only the SDK talks to the game server.
  - Python standard library only, plus the SDK. `httpx` is used only by
    the optional LLM module.
  - Static data: a pinned snapshot of Pokémon Showdown's public data,
    commit `c7fa6f16503de510c319239b5b2d29d4f7abd8c4`, MIT licence. It is in
    `agent/pokemon/showdown_data/` with its LICENSE and SHA-256 manifest, and
    is read locally only, behind server data.
  - Optional LLM advisor, **off by default**: `agent/pokemon/llm_assist.py`.
    - Provider: OpenAI Chat Completions with a strict JSON schema. The
      model is set by `POKEMON_LLM_MODEL` (e.g. `gpt-4.1-mini`), and the
      key is `OPENAI_API_KEY` in `.env`.
    - The prompt is the `SYSTEM` string in that file plus a JSON board
      summary.
    - It can only choose among legal actions already scored by the
      algorithm.
    - If it is ever enabled for tournament games, record the model name and
      mode here.
  - Memory: fresh per match (one agent instance per game). Nothing persists
    between matches.
- **Werewolf:** LLM-driven. Provider from `.env` (`agent/providers.py`):
  Gemini (`GEMINI_API_KEY`, default model `gemini-3-flash-preview` with
  fallbacks `gemini-3.5-flash-lite`, `gemini-3.1-flash-lite`) or OpenAI
  (`OPENAI_API_KEY`, default `gpt-4o-mini`); `LLM_PROVIDER=auto` tries Gemini
  then OpenAI. Prompts: `_BASE_RULES_PROMPT` and `_ROLE_PROMPTS` in
  `agent/werewolf.py`. Extra packages: none beyond `httpx`. Without a key or
  with `WEREWOLF_LLM_ENABLED=false` it plays on its built-in fallbacks.
  TODO (teammate): confirm the model actually used in tournament games.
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
