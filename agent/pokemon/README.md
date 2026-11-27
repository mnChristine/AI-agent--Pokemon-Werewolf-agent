# Pokémon Agent — `pokemon_vgc_doubles_draft`

A purely algorithmic agent (no LLM, no API key) for the AltruAgent Pokémon
format: an 18-card snake draft (6 picks each, Item Clause), Team Preview
(bring 4, lead 2), then a VGC doubles battle.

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
pytest tests/test_pokemon_strategy.py tests/test_pokemon_memory_model.py   # 36 unit tests
python -m agent --check-tournament     # agent/agent.py routes Pokémon games here
python -m agent --match                # test matches from the Testing page
```

| Variable | Default | Meaning |
|---|---|---|
| `POKEMON_AGENT_CONFIG` | `D` | which feature set to run (`B`, `C`, `D`, `E`, ...; see `config.py`) |
| `POKEMON_LOG` | `1` | set to `0` to turn decision logs off |
| `POKEMON_LOG_DIR` | `logs/pokemon` | JSONL decision logs, one file per game (in `.gitignore`) |
| `POKEMON_SEED` | random | fixed seed for reproducible tie-breaks |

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

**Priority: server > cached observation > local tables > default.** A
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
- **Local tables.** About 250 species and 250 moves, hand-written from
  public Gen 9 knowledge. They are not downloaded from anywhere. Because
  the server's numbers may differ, the tables are only a fallback.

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
| V2 (2.0.1) | `agent/pokemon/` | Same strategy, plus live-server data-format fixes (below); every decision log line records `agent_version` and `agent_config` |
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

- The real observation schema beyond the verified template fields is
  unconfirmed. HP, log and field parsing are best-effort until checked
  against a real test-match log.
- Damage is an expected-value approximation: assumed EV spreads, no exact
  rolls, no Tera or Megas, weather and terrain only partially modelled,
  and pivot moves treated as plain attacks.
- Opponent movesets are unknown until revealed or listed on the draft
  card; generic STAB attacks stand in for them.
- The simulator is simplified and shares the local data tables, so the win
  rates measure *relative* strength only.
- The weights (KO curve, λ, ε, T, K, FTV coefficients, denial 0.25) were
  set by hand and checked in the simulator, not tuned on real matches.
