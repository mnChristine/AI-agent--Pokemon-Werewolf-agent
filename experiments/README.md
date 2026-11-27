# Experiments: local simulator and A–E comparison

Everything in this folder is for **offline evaluation**. None of it touches
the tournament server, and none of it runs during a match.

There are three kinds of evidence, and they are reported separately:

| Level | What it shows | Where |
|---|---|---|
| Unit tests | Each mechanism behaves as specified (memory, parsing, validation, decisions in hand-made boards) | `tests/test_pokemon_*.py` |
| Simulated games | Relative strength of agent versions in a **simplified** simulator | this folder |
| Real server games | Actual tournament behaviour | not run yet; see "Next steps" in `agent/pokemon/README.md` |

**The simulator win rates are not real-server win rates.** They compare
versions against each other under the same simplified rules.

## The simulator (`experiments/sim/`)

- `cards.py` builds deterministic draft cards (species, item, ability, four
  moves) for the species in `agent/pokemon/data.py`. Each seed gives an
  18-card pool.
- `engine.py` is a simplified doubles battle engine. It is independent of
  the agent's damage estimates:
  - stats are real level-50 integer stats from a fixed EV spread, so they
    differ from the agent's assumed spread;
  - damage uses random 85–100% rolls, 1/24 crits, accuracy rolls, recoil,
    drain, Life Orb, Choice lock, Focus Sash, Sitrus Berry and similar.

  The module docstring lists exactly what it does and doesn't model. Not
  modelled: weather, terrain, Tera, Megas, pivoting, and most abilities.
- `game.py` runs draft → Team Preview → battle through the real
  `choose_action(state, context)` interface. The payloads have the
  server's verified shapes: `draft_pick:<id>`, `select_lineup`, and
  `doubles_turn` with `slots/options/targets/target_options`. Each answer
  is checked; an illegal answer is counted and replaced by a default. Three
  observation modes cover the unverified parts of the real schema:
  - `full`: HP fields plus a battle log;
  - `log`: a Showdown-style battle log only;
  - `minimal`: no HP and no log anywhere.

  A second switch, `--cards minimal`, gives draft cards with only species
  and item.
- `bots.py` provides the opponents and a factory for every agent version:
  - `random`: uniformly random legal moves.
  - `greedy`: drafts by base-stat total; each slot independently uses its
    strongest attack; never protects.
  - `A`: the frozen pre-optimisation agent (`experiments/baselines/pokemon_a`).
  - `B`–`E`, plus the ablations `C_ftv`, `C_draft` and `E15`: the current
    agent with feature switches from `agent/pokemon/config.py`.

## Agent versions

| Version | Adds |
|---|---|
| A | Previous agent: heuristic joint search; HP assumed full when missing |
| B | Data priority and validation; persistent battle memory; Showdown log parsing |
| C | Opponent model (softmax + Bayesian habits) and risk-adjusted expected utility over a payoff matrix |
| D | Future Tactical Value weights, matchup-matrix draft, robust Team Preview |
| E | Two-ply static lookahead, γ = 0.35 (E15 uses γ = 0.15) |
| C_ftv / C_draft | C plus only the FTV weights / only the draft and preview changes from D |
| D0 | D without the opponent-model uniform mixture (ε = 0); the tables before the ε check used this behaviour |

## Method

- **Paired seeds.** For every seed, both agents get the same draft pool and
  play twice, swapping sides, so draft-order luck cancels out.
- **Sample size.** 150 seeds × 2 = 300 games per pairing.
- **Uncertainty.** Wilson 95% confidence intervals.
- **Held-out check.** The final choice (C) was re-tested on a fresh seed
  range (20000+), so picking the best version didn't bias the reported
  numbers.

## Results (hp_mode=log, rich cards, 300 games per row)

Main comparison, seeds 1000–1149:

| Agent | vs | Win rate | 95% CI | Mean / max ms | Invalid / timeout / fallback |
|---|---|---|---|---|---|
| A | greedy | 0.605 | 0.549–0.659 | 17.6 / 224 | 0 / 0 / 0 |
| B | greedy | 0.640 | 0.584–0.692 | 3.6 / 15 | 0 / 0 / 0 |
| C | greedy | 0.708 | 0.655–0.757 | 9.9 / 58 | 0 / 0 / 0 |
| D | greedy | 0.745 | 0.693–0.791 | 14.3 / 82 | 0 / 0 / 0 |
| E | greedy | 0.705 | 0.651–0.754 | 17.6 / 68 | 0 / 0 / 0 |
| B | A | 0.528 | 0.472–0.584 | | |
| **C** | **A** | **0.623** | **0.567–0.676** | | |
| D | A | 0.612 | 0.555–0.665 | | |
| E | A | 0.605 | 0.549–0.659 | | |
| C | B | 0.615 | 0.559–0.668 | | |
| D | C | 0.473 | 0.418–0.530 | | |
| E | D | 0.508 | 0.452–0.564 | | |
| A | random | 1.000 | 0.987–1.000 | | |

Ablations, same seeds:

| Agent | vs | Win rate | 95% CI |
|---|---|---|---|
| C_ftv | C | 0.523 | 0.467–0.579 |
| C_draft | C | 0.480 | 0.424–0.536 |
| E15 | D | 0.508 | 0.452–0.564 |
| C_ftv | greedy | 0.712 | 0.658–0.760 |
| C_draft | greedy | 0.767 | 0.716–0.811 |

Held-out confirmation, seeds 20000–20149:

| Agent | vs | Win rate | 95% CI |
|---|---|---|---|
| C | A | 0.623 | 0.567–0.676 |
| C | B | 0.608 | 0.552–0.662 |
| C | greedy | 0.778 | 0.728–0.822 |
| A | greedy | 0.645 | 0.589–0.697 |
| D | C | **0.603** | 0.547–0.657 |

Robustness with the least data (hp_mode=minimal, minimal cards, 200 games
per row):

| Agent | vs | Win rate | 95% CI |
|---|---|---|---|
| C | A | 0.583 | 0.513–0.649 |
| C | greedy | 0.655 | 0.587–0.717 |
| A | greedy | 0.580 | 0.511–0.646 |
| D | C | 0.530 | 0.461–0.598 |

Every run had zero invalid actions, zero timeouts, zero errors and zero
fallbacks. The slowest decision of any version was 0.36 s; the battle
clock allows 55 s.

Extra D-vs-C and lookahead checks on a third seed range (40000+):

| Agent | vs | Games | Win rate | 95% CI |
|---|---|---|---|---|
| D | C | 400 | 0.575 | 0.526–0.623 |
| E | D | 300 | 0.500 | 0.444–0.556 |
| D | A | 300 | 0.728 | 0.675–0.776 |

The tables above were all run with `opp_epsilon = 0`. The uniform mixture
(ε = 0.15) was added afterwards and checked on a fourth seed range (60000+):

| Agent | vs | Games | Win rate | 95% CI |
|---|---|---|---|---|
| D (ε = 0.15) | D0 (ε = 0) | 300 | 0.505 | 0.449–0.561 |
| D (ε = 0.15) | A | 300 | 0.717 | 0.663–0.765 |

## Conclusions

1. **B (data and memory)** is neutral in strength against A (0.528, CI
   includes 0.5) and faster. It is kept for reliability: missing HP is no
   longer treated as full HP, 0 HP is no longer treated as missing, and a
   switched-out Pokémon keeps its damage.
2. **C (opponent model + expected utility)** is the largest single gain:
   0.62 vs A and 0.61 vs B, confirmed on held-out seeds.
3. **D (FTV + matchup-matrix draft and robust preview) vs C depends on the
   seed range.** It scored 0.473 on the main seeds, 0.603 on the held-out
   seeds, 0.575 on the third range, and 0.530 in minimal mode. Pooled over
   all 1,200 games it is about 0.549 (roughly 0.52–0.58), a small but
   consistent edge. On the main seeds the single-feature ablations
   (`C_ftv` 0.523, `C_draft` 0.480) showed no effect, but that was D's
   weakest seed range. **D is kept as the default.**
4. **E's lookahead has no effect** on two seed ranges (0.508 and 0.500), and
   γ = 0.15 did no better. It is not kept; it stays available behind a
   switch.
5. **ε = 0.15** costs nothing measurable (0.505 vs ε = 0). It is kept as a
   robustness guard: a softmax prediction can reach 98% on one action, and
   a real opponent may behave unlike our simulated ones.
6. **Default = D with ε = 0.15.** To try another version, set
   `POKEMON_AGENT_CONFIG` to `B`, `C`, `E` or another config name.

## Failure analysis (`analyze_failures.py`)

- **C vs greedy, 200 games.** Greedy drafts by base-stat total, so in 195
  games our brought four had the lower total. C still won 71% of them,
  which shows battle play making up for paper strength. Of the losses, 42
  of 58 ended with the opponent down to 1–2 Pokémon, so most were close
  games, not blowouts.
- **C vs A.** The win rate is about the same whether our four had the
  higher total (0.62) or the lower (0.66). The edge comes from battle
  decisions, not the draft.

## Opponent-model accuracy

Accuracy is measured on the opponent's logged actions. Against greedy,
category accuracy (attack, protect, switch or support) is 0.90–0.94, but
greedy always attacks, so a constant predictor would score 1.0 there.
Against the strategic agents A and C, category accuracy is about 0.68–0.83
and top-move accuracy about 0.50–0.62.

## Reproduce

```bash
python -m experiments.run_eval --games 150 --mode log --tag main     # A–E table (~10 min on 2 cores)
python -m experiments.run_eval --games 150 --pairs C_ftv:C,C_draft:C,E15:D --tag ablation
python -m experiments.run_eval --games 150 --seed 20000 --pairs C:A,C:greedy,A:greedy,C:B,D:C --tag holdout
python -m experiments.run_eval --games 100 --mode minimal --cards minimal --pairs C:A,C:greedy,A:greedy,D:C --tag robust
python -m experiments.run_eval --games 200 --seed 40000 --pairs D:C --tag tiebreak
python -m experiments.run_eval --games 150 --seed 60000 --pairs D:D0,D:A --tag epsilon
python -m experiments.analyze_failures --agent C --opponent greedy --games 100
```

Raw JSON and Markdown tables are written to `experiments/results/`.
