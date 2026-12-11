"""Summarise real matches: results from the console log, play statistics from the decision logs.

The SDK prints each game's result on the console ("finished: your agent (player 2) won ...")
but never hands it to the agent: in this game every play_action answer comes back before
the battle ends, and the runner fetches the final result itself. So the agent's own
JSONL logs cannot contain the winner. This tool joins the two sources instead.

Save the console output while playing, e.g. in Git Bash:

    python -m agent --match 2>&1 | tee -a logs/official_matches.log

then:

    python tools/pokemon_match_report.py --console logs/official_matches.log --logs logs/pokemon

Matches are joined IN ORDER: the n-th match in the console log is the n-th game session in
logs/pokemon (sorted by the time of its first decision), and the seat number in a decision log
file name (``_seat0`` / ``_seat1``) is the console's "player 1" / "player 2". Keep the console
log and the decision logs from the same runs (do not delete one without the other).
"""

from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

_ASSIGNED = re.compile(r"Match assigned: (\S+) \(([^)]*)\)(.*)")
_OPPONENTS = re.compile(r"^\s*Opponents: (.*)")
_FINISHED = re.compile(r"\[match (\S+) seat=([^\]]+)\] finished: your agent \(player (\d+)\) (\w+) "
                       r"\(termination_reason=([^,]+), score=([^)]+)\)")


def read_console(path: Path) -> list[dict]:
    matches: list[dict] = []
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        m = _ASSIGNED.search(line)
        if m:
            matches.append({"game": m.group(1), "kind": m.group(2), "self_play": "self-play" in m.group(3),
                            "opponents": "self" if "self-play" in m.group(3) else "?", "seats": {}})
            continue
        m = _OPPONENTS.match(line)
        if m and matches:
            matches[-1]["opponents"] = m.group(1).strip()
            continue
        m = _FINISHED.search(line)
        if m and matches:
            matches[-1]["seats"][int(m.group(3)) - 1] = {"result": m.group(4), "termination": m.group(5),
                                                         "score": m.group(6)}
    return [m for m in matches if m["game"].startswith("pokemon")]


def read_sessions(folder: Path) -> list[dict]:
    sessions: dict[str, dict] = defaultdict(lambda: {"seats": {}, "first": "9999"})
    for f in sorted(folder.glob("*.jsonl")):
        sid, _, seat = f.stem.partition("_seat")
        rows = [json.loads(x) for x in f.read_text(encoding="utf-8").splitlines() if x.strip()]
        if not rows:
            continue
        turns = [r for r in rows if r.get("kind") == "doubles_turn"]
        warnings = sorted({w for r in rows for w in (r.get("data_warnings") or [])})
        last_obs = next((r.get("observation") for r in reversed(turns) if isinstance(r.get("observation"), dict)), {})
        stats = {
            "version": rows[-1].get("agent_version"), "decisions": len(rows),
            "battle_turns": last_obs.get("turn"), "battle_tag": last_obs.get("battle_tag"),
            "fallbacks": sum(1 for r in rows if str(r.get("source", "")).startswith("FALLBACK")),
            "mean_ms": round(sum(r.get("elapsed_ms", 0) for r in rows) / len(rows), 1),
            "max_ms": max(r.get("elapsed_ms", 0) for r in rows),
            "unmodelled": [w.split("INFO ", 1)[-1] for w in warnings if "INFO" in w],
            "llm_calls": sum(1 for r in turns if ((r.get("info") or {}).get("llm") or {}).get("called")),
        }
        s = sessions[sid]
        s["id"] = sid
        s["seats"][int(seat) if seat.isdigit() else 0] = stats
        s["first"] = min(s["first"], rows[0].get("time", "9999"))
    return sorted(sessions.values(), key=lambda s: s["first"])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--console", default="logs/official_matches.log")
    ap.add_argument("--logs", default="logs/pokemon")
    ap.add_argument("--out", default="logs/pokemon_match_report.md")
    args = ap.parse_args()
    matches = read_console(Path(args.console))
    sessions = read_sessions(Path(args.logs))
    # Sessions started before the console log began have no console entry: align from the end.
    offset = max(0, len(sessions) - len(matches))
    lines = ["| # | opponents | seat | result | turns | decisions | fallbacks | mean ms | max ms | version | session |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
    wins = games = 0
    for i, m in enumerate(matches):
        s = sessions[offset + i] if offset + i < len(sessions) else None
        for seat, res in sorted(m["seats"].items()):
            st = (s or {}).get("seats", {}).get(seat, {})
            if not m["self_play"]:
                games += 1
                wins += res["result"] == "won"
            lines.append(f"| {i + 1} | {m['opponents']} | {seat} | {res['result']} | {st.get('battle_turns', '?')} | "
                         f"{st.get('decisions', '?')} | {st.get('fallbacks', '?')} | {st.get('mean_ms', '?')} | "
                         f"{st.get('max_ms', '?')} | {st.get('version', '?')} | {(s or {}).get('id', '?')[:8]} |")
    lines.append("")
    lines.append(f"Games against other teams: {games}, won {wins}" + (f" ({100 * wins / games:.0f} %)" if games else ""))
    if len(sessions) != len(matches):
        lines.append(f"Note: {len(matches)} Pokémon matches in the console log, {len(sessions)} sessions in the "
                     f"decision logs; the first {offset} session(s) were matched to nothing.")
    unmodelled = sorted({u for s in sessions for st in s["seats"].values() for u in st["unmodelled"]})
    if unmodelled:
        lines += ["", "Mechanics reported as not (fully) modelled:"] + [f"- {u}" for u in unmodelled]
    text = "\n".join(lines) + "\n"
    Path(args.out).write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
