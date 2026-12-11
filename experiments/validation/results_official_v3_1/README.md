# Mechanics-coverage validation (3.1.0) on the official logs

Input: the user's official-server decision logs of 2026-11-27 (11 battles, 18 seat logs:
self-play and three games against Team 1) plus the two earlier self-play seat logs.

| File | What it is |
|---|---|
| `inventory_before_3_0_0.txt` | abilities / items the 3.0.0 engine ignored: decisions with a holder on the field, battles, protocol events |
| `inventory_after_3_1_0.txt` | the same audit for 3.1.0 (only the three partial mechanics remain) |
| `observed_effects.txt` | what those mechanics did to our side in the real battles (Rocky Helmet chip, Good as Gold blocks, Stamina boosts) |
| `summary_engine_3_0_0.json` | `validate_mechanics.py --agent-engine v3_0_0`: the old engine's estimates scored on every real hit |
| `summary_engine_3_1_0.json` | the same with the 3.1.0 engine |
| `decision_changes.txt` | `compare_decisions.py`: every real battle decision where 3.1.0 chooses differently from 3.0.0 |

Reproduce (from the repository root):

```bash
python -m experiments.validation.mechanics_inventory logs/pokemon
python -m experiments.validation.validate_mechanics logs/pokemon/*.jsonl --out OUT --agent-engine v3_0_0
python -m experiments.validation.validate_mechanics logs/pokemon/*.jsonl --out OUT
python -m experiments.validation.compare_decisions logs/pokemon/*.jsonl
```
