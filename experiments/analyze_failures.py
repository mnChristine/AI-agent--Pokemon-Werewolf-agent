"""Failure-case analysis in the local simulator.

Plays AGENT vs OPPONENT on paired seeds and splits the games by whether our
brought four had a higher or lower base-stat total than theirs, to see
whether losses come mostly from the draft (weaker team) or from battle play.

    python -m experiments.analyze_failures --agent C --opponent greedy --games 100
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import os
from collections import Counter
from multiprocessing import Pool

os.environ.setdefault("POKEMON_LOG", "0")

from experiments.sim.bots import factory  # noqa: E402
from experiments.sim.game import play  # noqa: E402


def _job(args):
    seed, x, y, mode = args
    with contextlib.redirect_stderr(io.StringIO()):
        return [(play(seed, [factory(x, seed), factory(y, seed + 7919)], hp_mode=mode), 0),
                (play(seed, [factory(y, seed + 7919), factory(x, seed)], hp_mode=mode), 1)]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--agent", default="C")
    ap.add_argument("--opponent", default="greedy")
    ap.add_argument("--games", type=int, default=100)
    ap.add_argument("--mode", default="log")
    ap.add_argument("--seed", type=int, default=5000)
    args = ap.parse_args()
    with Pool(os.cpu_count() or 1) as pool:
        runs = [g for pair in pool.map(_job, [(args.seed + i, args.agent, args.opponent, args.mode)
                                              for i in range(args.games)]) for g in pair]
    buckets = {"stronger_team": [0, 0], "weaker_team": [0, 0]}
    margins = Counter()
    losses = []
    for r, me in runs:
        diff = r["brought_bst"][me] - r["brought_bst"][1 - me]
        key = "stronger_team" if diff >= 0 else "weaker_team"
        won = r["winner"] == me
        buckets[key][0] += won
        buckets[key][1] += 1
        if not won:
            margins[r["alive_end"][1 - me]] += 1
            losses.append({"seed": r["seed"], "bst_diff": diff, "turns": r["turns"],
                           "ours": r["brought"][me], "theirs": r["brought"][1 - me],
                           "their_survivors": r["alive_end"][1 - me]})
    report = {
        "agent": args.agent, "opponent": args.opponent, "games": len(runs),
        "win_rate_when_team_stronger_or_equal": round(buckets["stronger_team"][0] / max(1, buckets["stronger_team"][1]), 3),
        "games_team_stronger_or_equal": buckets["stronger_team"][1],
        "win_rate_when_team_weaker": round(buckets["weaker_team"][0] / max(1, buckets["weaker_team"][1]), 3),
        "games_team_weaker": buckets["weaker_team"][1],
        "losses_by_opponent_survivors": dict(sorted(margins.items())),
        "closest_losses": sorted(losses, key=lambda x: x["their_survivors"])[:5],
    }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
