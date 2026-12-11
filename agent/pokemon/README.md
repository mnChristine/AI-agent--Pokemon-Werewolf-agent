# Pokémon Agent — `pokemon_vgc_doubles_draft`

An algorithm-first agent for the AltruAgent Pokémon format: an 18-card
snake draft (6 picks each, Item Clause), Team Preview (bring 4, lead 2),
then a VGC doubles battle. **Version 3.1.0 ("Agent D+", mechanics coverage)**: the Agent D
strategy on a Pokémon Showdown knowledge base, with an optional, off-by-default
LLM advisor (see [V3](#v3-showdown-knowledge-base-and-optional-llm-assistance)).
The default runs with no LLM and no API key.

It combines:
- rule-based candidate generation;
- an opponent model that outputs a probability distribution;
- a risk-adjusted expected-utility search over joint actions;
- Future Tactical Value weights;
- a matchup-matrix draft and Team Preview.

A decision takes about 10–20 ms on average and at most about 0.1 s, far
inside the 15 s draft, 90 s preview and 55 s battle clocks and the 420 s
bank.

## Quick start

```bash
pip install -e ".[dev]"
python -m pytest tests/test_pokemon_*.py   # 72 Pokémon unit tests
python -m agent --check-tournament     # agent/agent.py routes Pokémon games here
python -m agent --match                # test matches from the Testing page
```

| Variable | Default | Meaning |
|---|---|---|
| `POKEMON_AGENT_CONFIG` | `D` | which feature set to run (`B`, `C`, `D`, `E`, ...; see `config.py`) |
| `POKEMON_LOG` | `1` | set to `0` to turn decision logs off |
| `POKEMON_LOG_DIR` | `logs/pokemon` | JSONL decision logs, one file per game (in `.gitignore`) |
| `POKEMON_SEED` | random | fixed seed for reproducible tie-breaks |
| `POKEMON_LLM_MODE` | `off` | `off` / `selective` / `rerank`; other `POKEMON_LLM_*` settings in `.env.example` |

## Architecture

```mermaid
flowchart TD
    RT["SDK runtime<br/>choose_action(state, context)"] --> R["agent/agent.py<br/>TeamAgent router"]
    R -->|werewolf| W["agent/werewolf_agent.py<br/>(teammate)"]
    R -->|pokemon_*| P["player.PokemonAgent<br/>phase dispatch, validation, fallback, logging"]
    P -->|draft_pick| DR["draft.py<br/>standalone + team fit + matchup coverage + denial"]
    P -->|select_lineup| PV["preview.py<br/>90 line-ups vs predicted opponent fours"]
    P -->|doubles_turn| B["battle.decide"]
    subgraph Data["Data layer: priority server > cache > dex > default"]
        M["model.py<br/>Mon / Move with per-field sources"]
        V["validation.py<br/>conflicts, unknowns, unmodelled"]
        D["data.py<br/>type chart, Pokédex, moves, tags"]
    end
    subgraph Memory["Per-game memory"]
        BM["memory.BattleMemory<br/>HP / status / boosts / faint / reveals, log parser"]
        OM["opponent.OpponentModel<br/>softmax + Bayesian habits"]
    end
    B --> S1["Stage 1: candidates per slot<br/>+ heuristic joint score, prune to 24 pairs"]
    S1 --> S2["Stage 2: payoff matrix U(a,b)<br/>resolve.py expected-value turn"]
    OM --> S2
    BM --> B
    S2 --> F["ftv.py<br/>Future Tactical Value weights"]
    S2 --> SEL["risk-adjusted E[U] - λ·σ  ->  best joint action"]
    SEL --> P
    M --- B
    V --- M
    D --- M
```

## Data layer (`model.py`, `validation.py`, `data.py`)

**Priority: server > cached observation > local Showdown database > conservative default.** A
lower source only fills a gap and never overrides a higher one. Each
important field records where it came from in `Mon.sources`.

- **Base vs actual stats** are told apart by field name, never by size:
  - `base_stats`, `baseStats` and `base` are species base stats;
  - `stats`, `battle_stats` and `actual_stats` are real battle stats and are
    used directly in the damage formula.
- **Conflicts.** When the server and the local tables disagree on types,
  base stats, move power or move type, the server wins and a WARNING is
  logged once.
- **Unknown entities.** An unknown species, or a move that has no server
  data and isn't in the local tables, is logged.
- **Unmodelled entities.** Abilities and items the engine doesn't model are
  logged once as INFO.
- **Defaults.** Default stats (base 80) are flagged `default` and never
  count as known. An unknown foe gets conservative defaults (Atk/SpA 100,
  Spe 95), so a stranger is treated as dangerous rather than average.
- **HP 0 vs missing.** `hp_fraction()` returns `None` only when HP is
  absent. A fainted Pokémon is `0.0`, and every caller checks `is None`.
  This fixes the old `hp_fraction(...) or mon.hp` bug, which treated 0 HP
  as missing.
- **Local database (since 3.0.0).** A pinned snapshot of Pokémon Showdown's
  data (`showdown_data/`, commit `c7fa6f1`, MIT). It is read from disk only;
  nothing is fetched at match time. The hand-written tables of ≤ 2.0.1 were
  removed and survive only in `experiments/baselines/pokemon_v2_0_1/`.

## Battle memory (`memory.py`)

The server is the only authority; the memory is the agent's belief.

- **Kept across switches:** HP (with source, the turn it was observed, and a
  certain/uncertain flag), major status, fainted, revealed moves, ability
  and item.
- **Reset when a Pokémon leaves the field:** stat boosts, the Protect
  streak, the first-turn flag (Fake Out), and the Choice lock.
- **Missing HP.** If an observation has no HP, the last known value is used
  and marked `hp_certain=False`. It is never reset to full, so a damaged
  Pokémon that switches out comes back damaged.
- **Battle log.** If the observation contains Showdown protocol lines
  (`|move|`, `|-damage|`, `|-heal|`, `|faint|`, `|switch|`, `|-status|`,
  `|-boost|`, `|-ability|`, `|-item|`, Tailwind, Trick Room, ...), they are
  parsed incrementally, and each side is identified from the species of
  both teams. Every parsed event also updates the opponent model.
- **Lifetime.** One `GameMemory` per game (the runtime calls
  `create_agent()` once per game), so nothing leaks between matches.

## Opponent model (`opponent.py`)

For each foe the model lists candidate actions:
- every move it has, taken from what it has revealed, then its draft card,
  then two generic STAB attacks, paired with every target;
- Protect, if revealed or if its moveset is incomplete;
- a generic switch, if it has a bench;
- any support moves it has revealed.

Each action gets a heuristic utility from the foe's point of view: damage
weighted by our target's value, knockout chances on low-HP targets, Protect
when threatened, switching when its matchup is bad. The probabilities are:

```
P_base(x)  = softmax(utility / T),  T = 12
p_c        = (n_c + K * prior_c) / (N + K),  K = 8   # Dirichlet smoothing over attack / protect / switch / support
P(x)       ∝ P_base(x) * p_c / prior_c                # behaviour adaptation
             * low-HP targeting and focus-fire habits  # Beta(3,3) priors
P(x)       = (1 - ε) * P(x) + ε / n,  ε = 0.15         # never treat a prediction as certain
```

Joint foe actions are the product of the per-foe distributions, adjusted
for the focus-fire habit. The 9 most likely combinations are kept and
renormalised. With few observations the priors dominate, which prevents
overfitting.

Accuracy is tracked whenever the log shows the foe's real action: category
accuracy, top-move accuracy and mean log-probability. It appears in every
decision-log line.

## Decision engine (`battle.py`, `resolve.py`, `ftv.py`)

**Stage 1 — candidates and a heuristic joint score.** Every move is paired
with every legal target from `target_options`; every switch, and pass when
offered, is added. Each candidate gets:
- an expected per-foe damage vector, accounting for type, STAB, accuracy,
  spread ×0.75, items, abilities, burn and speed or priority survival;
- a utility for its non-damage effects.

Every (slot 0, slot 1) pair is then scored: damage on the same foe is
summed and capped at its HP, knockouts count once, Helping Hand applies
×1.5, friendly fire is penalised unless the ally protects, and two switches
into the same Pokémon are forbidden. The best 24 pairs go on to stage 2.

**Stage 2 — payoff matrix and expected utility.** For each of our pairs `a`
and each predicted foe joint action `b`:

```
U(a, b)  = V(after the turn) - V(now) - Protect tempo cost
score(a) = E_b[U(a, b)] - λ * Std_b[U(a, b)],  λ = 0.15     (risk-adjusted expected utility)
```

`resolve.py` plays the turn out in expected values, not dice:
- **Order:** switches, then Protect, Fake Out, other priority moves, then
  speed. Tailwind doubles speed, Trick Room reverses the order, paralysis
  halves speed, and ties go to the foe.
- Each action happens with probability P(alive) × (1 − P(flinch)) ×
  P(not asleep or fully paralysed).
- Damage is scaled by accuracy and by (1 − P(target protected)).
- Follow Me and Rage Powder redirect single-target attacks; Rage Powder
  doesn't affect Grass-types or Safety Goggles.
- Helping Hand boosts its partner's damage by ×1.5.
- An attack into a Pokémon that switched out hits the replacement.
- Knockout probability rises smoothly once cumulative damage passes about
  85% of the target's HP.
- Focus Sash and Sturdy prevent a one-hit knockout from full HP.
- Fake Out flinches only a target that hasn't acted yet.

**State value**

```
V = Σ_ours w(m) * g(m) - Σ_foes w(f) * g(f) + speed-order term
g = P(alive) * (0.4 + 0.6 * HP) * status / boost factor
```

A Pokémon at low HP still acts, so a knockout is worth much more than the
same amount of chip damage.

**Future Tactical Value** w(m) (`ftv.py`, Agent D) is the value of a
Pokémon for the rest of the game:

```
FTV = 60 + 60*offence + 30*defence + 20*speed + 10*roles + 15*kills - 20*replaceable,  then x0.35 if it has no PP left
```

The terms are measured against the opponent's remaining team. A cheap
Pokémon (low FTV) is allowed to absorb hits or be traded. A key Pokémon is
protected or switched out of danger. Knocking out the opponent's key
Pokémon is valued above chip damage. This is the strategic-sacrifice
mechanism.

**Lookahead (Agent E, off by default).** V gains γ × the change in
next-turn damage potential, computed from the expected post-turn state:
boosts, speed control and HP. This is a two-ply static evaluation; it
doesn't simulate a second turn, because the interface has no forward
model. It showed no measurable gain, so it is disabled.

## Draft and Team Preview

- **Draft (`draft.py`):**

  ```
  score = my_fit + 0.25 * their_fit
  ```

  - `their_fit` is the card's value to the opponent's roster (hate-drafting).
  - `my_fit` adds up:
    - the card's standalone value: stats plus doubles roles plus a small
      meta nudge;
    - team fit: stacked weaknesses, plugged resistance holes, new STAB
      types, role diversity, speed-mode coherence, physical/special
      balance;
    - matchup-matrix coverage: `Σ_j max_i M[i][j]`, i.e. for every opponent
      Pokémon, how good our best answer to it is;
    - weather, terrain, Trick Room and ground-immunity synergy rules.
- **Team Preview (`preview.py`):**
  - all 90 (four, lead pair) choices are scored;
  - the opponent's 15 possible fours are scored from their side and turned
    into a softmax distribution;
  - each of our line-ups is evaluated as
    `0.7 * E[score] + 0.3 * worst-case score` over their likely fours, and
    leads are evaluated against their likely lead pairs. This favours
    line-ups that adapt well over ones tuned to a single enemy plan.

## Reliability and time management

- **Validation.** Every answer is checked against the server's template:
  - the move must be offered;
  - the target must be one of that move's `targets`;
  - no target is sent for a targetless move;
  - the switch must be offered and the two slots can't switch into the
    same Pokémon;
  - pass must be offered;
  - for line-ups, the four must come from the roster and the two leads
    from the four.
- **Fallback.** Any exception falls back to a deterministic valid answer
  and is logged as `FALLBACK`.
- **Awkward inputs:**
  - Choice-locked into a failing move: the server's own options are kept as
    low-value candidates;
  - empty slot: switch or pass only;
  - unreadable target lists: skipped, never guessed;
  - unknown entities: conservative defaults.
- **Budget.** Each battle decision gets
  `min(3 s, server deadline − 5 s, (420 s − own thinking so far) / 20)`.
  With less than 1 s left the agent skips stage 2 and uses the heuristic.
  Stage 2 is anytime: it stops early and keeps the best pair so far.

## Results (local simulator only — see `experiments/README.md`)

The numbers below come from paired seeds: each seed gives both agents the
same draft pool, and they play two games with sides swapped. Each row is
300 games unless stated otherwise.

| Comparison | Win rate (95% CI) |
|---|---|
| C vs A (opponent model + EU vs the previous agent) | 0.623 (0.567–0.676); held-out: 0.623 |
| D vs C (pooled over 4 seed sets, 1,200 games) | ≈ 0.549 (≈ 0.52–0.58) |
| D vs A (two fresh seed ranges) | 0.728 and 0.717 |
| E vs D (lookahead) | 0.508 and 0.500 (no effect, so not kept) |
| D vs greedy | 0.745 |
| Invalid actions, timeouts, errors, fallbacks | 0 in every run |

**These are simulator results, not server win rates.** The simulator is
simplified: no weather, terrain, Tera or Megas, and only some abilities.
Both agents and the simulator share the local data tables.

## What changed in this optimisation round

New modules:
- `validation.py`: `DataLog` with `conflict()`, `unknown()`,
  `unmodelled()` and `summary()`.
- `memory.py`:
  - `BattleMemory.sync()`, the log parser `_parse_line()` / `_apply()`,
    `record_my_actions()`, `end_decision()` and `snapshot()`;
  - `MonRecord` with persistent and volatile state.
- `opponent.py`: `OpponentModel.predict()` and `observe()`, plus
  accuracy tracking.
- `resolve.py`: `evaluate()`, `resolve()` and `state_value()`.
- `ftv.py`: `ftv()` and `FTVTable`.
- `config.py`: `AgentConfig` and the B–E and ablation configs.

Modified modules:
- `model.py`: rewritten. Adds per-field sources, base vs actual stats,
  conservative foe defaults and the 0-HP fix; `read_move()` lets server
  values win and logs conflicts.
- `battle.py`:
  - `read_board()` now uses memory (no more full-HP assumption) and builds
    the foe bench;
  - `decide()` now runs both stages and accepts a budget;
  - `slot_candidates()` handles empty slots and forced moves;
  - `_move_candidates()` drops first-turn-only moves after turn one and
    skips unreadable target lists.
- `player.py`: `GameMemory` replaces `Memory`; adds `Budget`, the server
  deadline parser, config selection, and richer logs (data warnings,
  memory snapshot, opponent-model accuracy, EU top candidates).
- `draft.py`: `coverage()`, `synergy()`, `SYNERGY_RULES`, and a
  `pick_scores(matchup_matrix=...)` option.
- `preview.py`: `predict_opponent_fours()`, `choose_lineup(robust=...)` and
  a damage cache.
- `engine.py`: per-decision memoisation (`reset_cache()`), which cut median
  decision time from about 700 ms to about 30 ms.
- `data.py`: data-source notes, cached `norm()`, `MODELLED_ABILITIES` and
  `MODELLED_ITEMS`, and about 50 status moves. Removed one invalid move
  (`dracobarrage`) and one unverified Mega.

Not changed: the SDK (`altruagent/`), `examples/`, all Werewolf files, and
`agent/agent.py`.

## Versions

| Version | Location | Notes |
|---|---|---|
| V1 (1.0.0) | `experiments/baselines/pokemon_a/` | Frozen pre-optimisation agent ("Agent A"), kept for comparisons |
| V2 (2.0.0) | `agent/pokemon/` | Agent D as evaluated in the simulator |
| V2 (2.0.1) | `experiments/baselines/pokemon_v2_0_1/` | Same strategy, plus live-server data-format fixes (below); every decision log line records `agent_version` and `agent_config` |
| V3 (3.0.0) | `experiments/baselines/pokemon_v3_0_0/` | Agent D+: Showdown knowledge base, engine fixes, richer logs, optional LLM (off by default) |
| V3.1 (3.1.0) | `agent/pokemon/` | Same strategy; every ability / item in the official card pool now modelled (see "Mechanics coverage") |
| Results | `experiments/results/` | Raw JSON + Markdown for every reported experiment |

## Deployment compatibility

Checked locally:
- **Entry point.** `agent/agent.py:create_agent()` is loaded by the SDK's
  `load_agent_factory()` in a fresh `spawn` worker for each game, which is
  the Windows start method. The router picks the strategy lazily from
  `context.game_type`.
- **Packaging.** `pip install -e .` installs the packages `agent`,
  `agent.pokemon` and `altruagent`. `experiments/` isn't needed at runtime.
- **Decision formats.** Driven through the SDK's real `run_game()`
  (with the SDK's own `FakeMCPGameSession`), the agent sent:
  - a draft pick as `action_id="draft_pick:<id>"`;
  - the line-up as `{"type": "select_lineup", ...}`;
  - a battle turn as `{"type": "doubles_turn", ...}`.
- **SDK tests.** The SDK's own test suite gave an identical pass/fail list
  for this repository and the unmodified upstream starter. This was run
  offline with network modules stubbed, so the network-dependent tests
  failed in both.
- **Windows.** Every stderr print goes through `safe_print()`, which never
  raises on a legacy code page. Log file names are sanitised. Logs are
  written as UTF-8.
- **Not yet checked:** a real connection to the platform. That needs the
  team's Official Agent Key; see the deployment steps below.

## Live-server validation (first real test match, 2026-11-27)

One self-play test match on the official platform ran end to end: draft,
Team Preview and battle, `termination_reason=completed`, 0 fallbacks, 0
errors, and decisions of 12 ms on average (32 ms max). The decision log
showed what the live payload really contains:

- **Draft.** `available_cards` carry `item`, `ability`, `nature`, `level`,
  `evs`, `ivs` and `moves`. `rosters` maps each seat id to a list of
  `{card_id, species}`, and `picks` lists every pick.
  `decision_timeout_seconds` is 15.
- **Team Preview.** `your_roster` and `opponent_roster` list full entries.
  The opponent's entries show `max_hp: 0`, meaning HP is unknown at this
  point, and `item: "unknown_item"`. A `clock` field is included.
- **Battle.** The observation includes:
  - `team` and `opponent_team`, keyed by Showdown identity (`"p2: Landorus"`),
    with `species`, `current_hp`, `max_hp`, `current_hp_fraction`, `status`,
    `boosts`, `moves` (revealed moves for foes), `item` and `ability`;
  - `active_pokemon`, `opponent_active_pokemon`, `available_moves` and
    `available_switches`;
  - `weather`, `fields`, `side_conditions` and `opponent_side_conditions`,
    as dicts like `{"PSYCHIC_TERRAIN": 0}` or `{"TAILWIND": 4}`;
  - `protocol_log`, the full cumulative Showdown log;
  - `clock`, with `decision_seconds_left` and `bank_seconds_left`.

  Move options give `accuracy` as a **0–1 fraction** and use upper-case
  `category` / `move_type`.

Fixes in 2.0.1 — data layer only; the decision algorithm is unchanged:

1. `read_move()` now reads accuracy ≤ 1.0 as a fraction. Before this fix,
   every move was treated as 1% accurate, so attacks had almost no value.
2. `hp_fraction()` reads `current_hp_fraction` and `current_hp`/`max_hp`,
   and returns `None` when `max_hp` is 0.
3. Battle memory learns Showdown identities from `team` / `opponent_team`
   and from `|switch|` details. Display names such as "Landorus" and
   "Indeedee" now map to their form species (Landorus-Therian,
   Indeedee-F), so HP is no longer tracked on a duplicate record.
4. Weather, terrain, Trick Room and Tailwind are read from the server's
   dicts.
5. The battle budget uses the server `clock`.
6. `unknown_item` is treated as "item unknown", not as an item.
7. Real stats are computed from each card's EVs, IVs and nature. For Iron
   Hands the computed max HP matches the server's 259.
8. A safety guard means stage 2 never sends a damaging move at our own
   ally (Pollen Puff excepted).
9. Self-play logs are written to one file per seat.

`tests/test_pokemon_live_format.py` pins these shapes. Replaying the real
log through 2.0.1 gave HP sourced from the server for every Pokémon, no
duplicate records, 0 ally attacks and 0 fallbacks.

## V3: Showdown knowledge base and optional LLM assistance

### Knowledge base

- **Source.** Pokémon Showdown (`smogon/pokemon-showdown`), commit
  `c7fa6f16503de510c319239b5b2d29d4f7abd8c4`, MIT licence. The licence,
  per-file SHA-256 and source notes are in `showdown_data/LICENSE`,
  `SOURCE.json` and `SOURCE.md`.
- **Re-import.** `python tools/showdown/import_showdown_data.py [--commit SHA]`
  (needs git and Node ≥ 22.6, used offline only). It does a sparse clone,
  dumps the needed fields with `tools/showdown/dump_showdown.mts`, and
  rewrites the manifest.
- **What is derived.** `data.py` loads species (types, base stats,
  abilities, weight, doubles tier), moves (type, category, power, accuracy,
  priority, target, flags), the type chart, natures, ability and item
  names. Move tags (spread, Protect, Tailwind, sleep, pivot, multi-hit,
  fixed or variable power, ...) come from Showdown fields rather than hand
  lists. Only mechanics constants, such as which moves are Fake Out–like,
  stay in code.
- **Priority at match time.** (1) current server observation, (2) valid
  cached server observation, (3) local Showdown snapshot, (4) conservative
  default flagged as uncertain. No number is ever produced by an LLM.
- **Engine additions.** Weight-, HP-, speed- and boost-based power
  (Low Kick, Heavy Slam, Eruption, Hard Press, Stored Power, Gyro Ball,
  Electro Ball, Acrobatics, Hex); level-based fixed damage; expected
  multi-hit counts; Unaware.

### Why Showdown's damage-calc and simulator are not embedded

Both are TypeScript/JavaScript, so the agent would need Node and npm at match
time, with a separate process per worker on Windows. Against the two real
matches, the Python engine is already within about 1% of max HP of the
exact formula (below), so the expected gain is small and the crash risk is
real. Showdown is therefore used as an **offline oracle**: the data snapshot
plus `experiments/validation/validate_mechanics.py`, which re-implements
the exact Gen 9 damage-range formula to check real logs.

### Validation on the real logs (2 self-play matches)

| Check | Result |
|---|---|
| Server values vs Showdown | 0 mismatches (18 species, 33 moves × 7 fields); computed max HP 18/18 |
| Damage events inside the exact Gen 9 range | 92 / 92 (28 of them spread hits) |
| Agent's expected-damage error | MAE 1.03% of max HP, bias +0.64% |
| KO-probability calibration | Brier 0.0101 |
| Turn order (speed / priority / Trick Room) | 72 consistent, 0 violations, 24 undecidable |
| Residuals (Leftovers, Life Orb, Sitrus) | all as predicted |
| Protect blocks, friendly fire | no samples in these logs |

Replaying all three real logs through 3.0.0 gives 0 fallbacks, 0 ally
attacks and no unknown entities, at 29–39 ms per decision.

### Logging

Every decision log line records `agent_version`, `agent_config`, `llm_mode`
and `showdown_data_commit`. Battle lines also carry:
- `predicted_damage` and `prediction_check` (last turn's prediction against
  the HP actually observed);
- `foe_prediction`, data conflicts and unknowns, and latency;
- `llm`: when the module is on, its trigger reasons, the algorithm's
  choice, the LLM's choice, the final choice, `changed`, any error,
  latency, tokens and estimated cost.

A final `match_result` line records the winner, turns, fallbacks, data
quality, opponent-model accuracy and LLM totals (calls, changes, errors,
latency, tokens, cost). It is written from `on_action_result` once the
post-move state shows the game is over.

### Optional LLM assistance (`llm_assist.py`, Algorithm-First Hybrid)

```
state → knowledge base → engine → opponent model → joint-action search
      → confidence assessment → (optional LLM) → validation → action
```

- **Modes** (`POKEMON_LLM_MODE`):
  - `off` (default): exactly Agent D+.
  - `selective`: ask only when the confidence assessment flags the
    decision.
  - `rerank`: ask on every eligible decision. This mode is for comparison
    experiments.
- **Never asked when:** only one legal choice or a forced switch; the
  heuristic-only path (low time); less than `POKEMON_LLM_MIN_TIME_S` left;
  the per-game cap is reached; no key or model configured. In `selective`
  mode it is also not asked when one candidate leads clearly (this covers
  safe KOs).
- **Confidence assessment.** It is more than the score gap:
  - a close gap relative to the utility σ;
  - unknown or unmodelled abilities, items or species on the field;
  - uncertain foe HP;
  - opponent-prediction entropy;
  - doubles coordination (redirection, Helping Hand, Protect) and
    long-term plays (Tailwind, Trick Room, set-up, screens) among the
    candidates.
- **What the model sees.** The top `POKEMON_LLM_TOP_K` (5) legal,
  scored joint actions; our board; the opponent's public and revealed
  information; the opponent prediction; Python's damage and utility
  numbers. Its answer is strict JSON, and `choice` is an enum of candidate
  ids, so it cannot invent an action.
- **Checks after the answer.** An invalid id, an API error, a timeout or a
  refusal keeps the algorithm's choice. A *regret guard* rejects a pick
  whose risk-adjusted score is more than max(8, σ/2) below the best
  candidate. The final action then goes through the usual legality
  validation.
- **Configuration** (`.env`, never committed): `OPENAI_API_KEY`,
  `POKEMON_LLM_MODEL` (e.g. `gpt-4.1-mini`; there is no built-in default),
  `OPENAI_BASE_URL`, `POKEMON_LLM_TIMEOUT_S`, `POKEMON_LLM_MAX_CALLS`,
  `POKEMON_LLM_MIN_TIME_S`, `POKEMON_LLM_TRIGGER`, `POKEMON_LLM_TOP_K`, and
  optional prices for cost logging. The key goes only into the HTTP
  Authorization header. It is never logged, and HTTP errors are reported
  by status code only.
- **Offline dry run on the real logs** (`experiments/validation/llm_dryrun.py`,
  stub model, no network), over 60 battle decisions:

  | Mode | Would call | Prompt size |
  |---|---|---|
  | `selective` | 32 / 60 | ≈ 1,000 tokens per call |
  | `rerank` | 52 / 60 | ≈ 1,000 tokens per call |

  The default cap is 8 calls per game, so a game costs at most about 8k input
  tokens.

### Comparison (Phase 3), honest status

| | Agent D (2.0.1) | Agent D+ (3.0.0, default) | Agent Hybrid |
|---|---|---|---|
| Unit tests | pass | 53 / 53 pass | LLM path covered by fake-model tests |
| Sim, D+ vs D (80 games, seed 7000) | — | **0.537** [0.429, 0.643] | not run |
| Sim, vs greedy (80 games) | — | 0.775 [0.672, 0.853] | not run |
| Latency | ≈ 20–35 ms | 27–28 ms mean, 132 ms max | + LLM latency (not measured) |
| Invalid / fallback rate (sim) | 0 / 0 | 0 / 0 | — |
| API cost / LLM improvement | — | — | **unknown until real-server games with your own key** |

D+ against D is within noise. This is the expected result, because the
strategy is unchanged and the simulator cannot show the gains on real data
(for example the accuracy and HP fixes of 2.0.1, which only matter on the
server). The Hybrid has **not** been run against a real model. The sandbox
has no API key, and no result is claimed for it. **Decision rule:** keep
`POKEMON_LLM_MODE=off` for the tournament unless paired real-server test
matches show a clear benefit at acceptable latency and cost.

## Mechanics coverage (3.1.0)

Eleven official battles (18 seat logs, 225 battle decisions) showed 18 abilities and
13 items whose effects the 3.0.0 engine ignored. The server deals from a fixed pool of 46
cards, so this list is the complete set the agent can meet. Each was implemented in the
decision code, not just removed from the INFO list:

| Area | Mechanics | Where |
|---|---|---|
| Damage | Ruin abilities (x0.75, holder excluded), Protosynthesis / Quark Drive (x1.3 stat; stat from the server log, else Booster Energy / sun / Electric Terrain and the highest stat), Guts, Pixilate (and other -ate), Supreme Overlord, Orichalcum Pulse / Hadron Engine, Eviolite, sand Sp. Def / snow Def, resist berries, Loaded Dice (4.5 hits), Knock Off x1.5 (not vs Booster Energy on a Paradox), Reflect / Light Screen / Aurora Veil (x2732/4096), **Grassy Terrain halves Earthquake / Bulldoze** | `engine._damage`, `engine.move_power` |
| Speed / priority | Quark Drive / Protosynthesis Speed x1.5, Unburden x2, Gale Wings (+1 at full HP), Prankster, Grassy Glide | `engine.speed`, `engine.priority` (also used by the opponent model) |
| Survival | Sitrus (+1/4 at 50 %), Wiki / Aguav / Figy / Mago / Iapapa (+1/3 at 25 %), Leftovers, Black Sludge, Grassy Terrain heal, Stamina (+1 Def per hit within the turn) | `resolve.Unit.hp_after`, `resolve.resolve` |
| Turn effects | Rocky Helmet (1/6) and Rough Skin / Iron Barbs (1/8) on contact, Defiant / Competitive (+2 when a foe lowers a stat), Guts holders not penalised for burn | `resolve.resolve`, `resolve._status_factor` |
| Status moves | Good as Gold (blocks status moves, also an ally's Helping Hand), Magic Bounce (bounces back), Lum / Chesto and other cure berries, Thermal Exchange / Water Veil burn immunity, Mental Herb vs Taunt / Encore, powder immunity | `engine.status_block`, candidate scoring in `battle.py`, `resolve._support` |

Still partial, and logged as "only partly modelled: …": Thermal Exchange's +1 Atk when hit
by Fire, Flame Orb's turn-1 burn (the burn itself is read from the server), and Light Clay's
8-turn screens. Abilities whose effect arrives as server-reported boosts (Intimidate,
Download) are used through those boosts. New Showdown fields used (same commit `c7fa6f1`,
same dump script): `pokedex.evos` (Eviolite applies only when not fully evolved) and
`items.naturalGift` (the type each resist berry weakens).

**Validation on the official logs** (`experiments/validation/results_official_v3_1/`):

| Measure (369 single hits + 13 multi-hit uses) | 3.0.0 engine | 3.1.0 engine |
|---|---|---|
| Agent's expected damage, MAE (% of max HP) | 1.72 | **1.22** |
| … on hits involving the new mechanics: Ruin (24) / Eviolite (4) / Quark Drive (3) / Protosynthesis (10) / Guts (2) | 7.66 / 13.58 / 7.04 / 3.42 / 11.65 | **2.20 / 0.64 / 0.57 / 1.48 / 2.25** |
| Loaded Dice multi-hit totals (13 uses) | 11.65 | **4.40** |
| KO-probability Brier score | 0.0184 | **0.0127** |
| Agent's speed order vs real order (149 decidable pairs) | 148 / 149 | **149 / 149** |
| Exact Gen 9 formula (validator) inside the real damage range | — | **384 / 384** |

The validator itself had three bugs that the larger sample exposed (Trick Room taken at turn end
instead of turn start; Multiscale checked after the hit; Grassy Terrain Earthquake); all fixed.

**Decision impact**: replaying the 225 real decisions through 3.0.0 and 3.1.0 with identical
observations (`experiments/validation/compare_decisions.py`) changes 33 (14.7 %). Examples:
Helping Hand into an ally Gholdengo (blocked by Good as Gold, seen twice in real play) is no
longer chosen; Dragonite now prefers Loaded Dice Scale Shot; Ursaluna's burned Facade value
is no longer discounted. The replay also exposed an older bug: stage 2 scored a status move on
our own ally the same as on a foe (neither changes HP), so Parting Shot could be aimed at the
partner on a tie. The ally guard now covers status moves (ally-support moves excepted).
Whether all this raises the win rate can only be measured on the server; the simulator does
not model these mechanics, so its 80-game sanity run (3.1.0 vs 3.0.0: 0.55, 95 % CI
0.44–0.65, 0 invalid actions, 0 fallbacks) only shows that nothing broke.

**Damage-calc / simulator reuse, re-evaluated.** `@smogon/calc` and the Showdown `sim/` are
TypeScript; using them at match time means a Node runtime and an npm install on the match
machine and a long-lived subprocess per game worker (a decision makes ~1,000 damage queries,
far too many for one process launch each). The measured remaining error is 1.22 % of max HP
for the agent's expected value against 1.01 % for the exact formula's midpoint, so the most a
perfect calculator could add is about 0.2 percentage points. They stay offline oracles: the
Showdown checkout regenerates the data snapshot, and `validate_mechanics.py` re-implements
the exact integer formula to check every real hit.

## Getting match results

The SDK prints each result on the console but never passes it to the agent: on this game
every `play_action` answer arrives before the battle ends, and the runner fetches the final
result itself. So no agent log line can contain the winner. 3.1.0 records the shape of each answer as
`action_result` lines so this can be re-checked. `tools/pokemon_match_report.py` joins the saved
console output with the decision logs:

```bash
python -m agent --match 2>&1 | tee -a logs/official_matches.log
python tools/pokemon_match_report.py        # writes logs/pokemon_match_report.md
```

## Tournament deployment

1. Install on your own machine and run the full `pytest`:
   `pip install -e ".[dev]"`, then `pytest`.
2. Put `ALTRUAGENT_OFFICIAL_AGENT_KEY` in `.env` (never commit it), then
   run `python -m agent --check-tournament`. Every line should show ✓.
3. Play test matches with `python -m agent --match`. Then open
   `logs/pokemon/*.jsonl` and check:
   - `data_warnings`;
   - the `memory` snapshot: does HP come from the server or the log?
   - `opponent_model.samples`: is a battle log present?
   - `info.board` sources.

   If the real observation carries HP or the log under different field
   names, adjust only the readers in `memory.py` and `model.py`.
4. Only when the team decides: register the agent for the tournament on the
   dashboard and run `python -m agent --tournament`. Run a single process
   and keep it running.

## Known limitations

- The live schema has been verified on three real matches, but fields that
  never appeared there (for example Tera in use, or a Protect block) are
  still unconfirmed.
- Damage is an expected-value approximation (1.22 % MAE on 369 real hits); Tera is not
  modelled. Three effects are only partly modelled (see "Mechanics coverage").
- The optional LLM path is unit-tested with a fake model only. Its
  real-world value, latency and cost are unmeasured.
- Opponent movesets are unknown until revealed or listed on the draft
  card; generic STAB attacks stand in for them.
- The simulator is simplified (it now uses the Showdown snapshot and 27
  real server cards), so the win rates measure *relative* strength only.
- The weights (KO curve, λ, ε, T, K, FTV coefficients, denial 0.25) were
  set by hand and checked in the simulator, not tuned on real matches.
