"""Paired-seed evaluation of agent versions in the LOCAL SIMULATOR.

For every seed both agents play the SAME draft pool twice, once from each
side (who drafts first alternates), so draft-order luck cancels out.

    python -m experiments.run_eval --games 150 --mode log
    python -m experiments.run_eval --games 60 --mode minimal --pairs E:A,A:greedy

Results are written to experiments/results/<mode>_<timestamp>.json and .md.
These numbers describe the simplified simulator only, NOT the real server.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from multiprocessing import Pool
from pathlib import Path

os.environ.setdefault("POKEMON_LOG", "0")

from experiments.sim.bots import factory  # noqa: E402
from experiments.sim.game import play  # noqa: E402

DEFAULT_PAIRS = ["A:greedy", "B:greedy", "C:greedy", "D:greedy", "E:greedy",
                 "B:A", "C:A", "D:A", "E:A", "C:B", "D:C", "E:D", "A:random"]


def _job(args):
    seed, x, y, mode, card_mode = args
    import contextlib
    import io

    with contextlib.redirect_stderr(io.StringIO()):
        r1 = play(seed, [factory(x, seed), factory(y, seed + 7919)], hp_mode=mode, card_mode=card_mode)
        r2 = play(seed, [factory(y, seed + 7919), factory(x, seed)], hp_mode=mode, card_mode=card_mode)
    return seed, r1, r2


def wilson(wins: float, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (0.0, 0.0)
    p = wins / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (c - h, c + h)


def evaluate(x: str, y: str, games: int, mode: str, card_mode: str, workers: int, seed0: int) -> dict:
    jobs = [(seed0 + i, x, y, mode, card_mode) for i in range(games)]
    with Pool(workers) as pool:
        out = pool.map(_job, jobs)
    wins = 0.0
    n = 0
    lat, mx, dec, inv, err, tmo, fb, unk = [], 0.0, 0, 0, 0, 0, 0, 0
    pred = {"samples": 0, "cat_hits": 0.0, "move_hits": 0.0}
    for seed, r1, r2 in out:
        for r, xi in ((r1, 0), (r2, 1)):
            n += 1
            if r["winner"] == xi:
                wins += 1
            elif r["winner"] == -1:
                wins += 0.5
            p = r["players"][xi]
            dec += p["decisions"]
            lat.append(p["mean_ms"] * p["decisions"])
            mx = max(mx, p["max_ms"])
            inv += p["invalid"]
            err += p["errors"]
            tmo += p["timeouts"]
            fb += p.get("fallbacks", 0)
            unk += (p.get("data") or {}).get("unknown_entities", 0)
            om = p.get("opp_model") or {}
            if om.get("samples"):
                pred["samples"] += om["samples"]
                pred["cat_hits"] += om["category_acc"] * om["samples"]
                pred["move_hits"] += om["move_acc"] * om["samples"]
    lo, hi = wilson(wins, n)
    return {
        "agent": x, "opponent": y, "games": n, "mode": mode, "card_mode": card_mode,
        "win_rate": round(wins / n, 3), "ci95": [round(lo, 3), round(hi, 3)],
        "mean_decision_ms": round(sum(lat) / max(1, dec), 1), "max_decision_ms": round(mx, 1),
        "invalid_rate": round(inv / max(1, dec), 4), "error_rate": round(err / max(1, dec), 4),
        "timeout_rate": round(tmo / max(1, dec), 4), "fallback_rate": round(fb / max(1, dec), 4),
        "unknown_entities_per_game": round(unk / n, 2),
        "opp_category_acc": round(pred["cat_hits"] / pred["samples"], 3) if pred["samples"] else None,
        "opp_move_acc": round(pred["move_hits"] / pred["samples"], 3) if pred["samples"] else None,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--games", type=int, default=100, help="seeds per pairing (each seed = 2 games, sides swapped)")
    ap.add_argument("--mode", default="log", choices=["full", "log", "minimal"])
    ap.add_argument("--cards", default="rich", choices=["rich", "minimal"])
    ap.add_argument("--pairs", default=",".join(DEFAULT_PAIRS))
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    ap.add_argument("--seed", type=int, default=1000)
    ap.add_argument("--tag", default="")
    args = ap.parse_args()
    rows = []
    for pair in args.pairs.split(","):
        x, y = pair.split(":")
        t = time.time()
        row = evaluate(x, y, args.games, args.mode, args.cards, args.workers, args.seed)
        row["seconds"] = round(time.time() - t, 1)
        rows.append(row)
        print(json.dumps(row), flush=True)
    outdir = Path("experiments/results")
    outdir.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    name = f"{args.tag or args.mode}_{args.cards}_{stamp}"
    (outdir / f"{name}.json").write_text(json.dumps(rows, indent=2))
    lines = [f"# Simulator results — hp_mode={args.mode}, cards={args.cards}, seeds={args.games} (x2 sides)", "",
             "| Agent | vs | Games | Win rate | 95% CI | Mean ms | Max ms | Invalid | Timeout | Fallback | Opp. cat. acc | Opp. move acc |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        lines.append(f"| {r['agent']} | {r['opponent']} | {r['games']} | {r['win_rate']:.3f} | "
                     f"{r['ci95'][0]:.3f}–{r['ci95'][1]:.3f} | {r['mean_decision_ms']} | {r['max_decision_ms']} | "
                     f"{r['invalid_rate']} | {r['timeout_rate']} | {r['fallback_rate']} | {r['opp_category_acc']} | "
                     f"{r['opp_move_acc']} |")
    (outdir / f"{name}.md").write_text("\n".join(lines) + "\n")
    print(f"wrote {outdir / name}.md")


if __name__ == "__main__":
    main()
