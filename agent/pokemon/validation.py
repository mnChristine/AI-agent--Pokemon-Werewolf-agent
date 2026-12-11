"""Data-quality bookkeeping: conflicts, unknown entities, and defaults used.

One ``DataLog`` lives for a whole game. Readers report into it; the agent
copies a compact summary into every decision-log line and prints each
distinct warning to stderr once, so a schema mismatch with the real server
shows up during the very first test match.
"""

from __future__ import annotations

import sys
from collections import Counter


def safe_print(text: str) -> None:
    """Print to stderr without ever raising: a Windows console or a redirected
    stream may use a legacy code page (e.g. cp1252) that can't encode every
    Pokémon name, and a logging problem must never break a decision."""
    try:
        print(text, file=sys.stderr)
    except UnicodeEncodeError:
        enc = getattr(sys.stderr, "encoding", None) or "ascii"
        print(text.encode(enc, errors="backslashreplace").decode(enc, errors="replace"), file=sys.stderr)
    except Exception:  # noqa: BLE001 - e.g. a closed stream
        pass


class DataLog:
    def __init__(self, echo: bool = True) -> None:
        self.echo = echo
        self.conflicts: dict[str, dict] = {}
        self.unknowns: Counter = Counter()
        self.unmodelled_seen: set[str] = set()
        self.lookups = 0  # entities resolved (denominator for the unknown rate)
        self._pending: list[str] = []

    def _warn(self, key: str, text: str) -> None:
        if key in self.conflicts or key in self.unknowns or key in self.unmodelled_seen:
            return
        self._pending.append(text)
        if self.echo:
            safe_print(f"[pokemon][data] {text}")

    def conflict(self, kind: str, name: str, *, server, local) -> None:
        key = f"conflict:{kind}:{name}"
        self._warn(key, f"WARNING {kind} conflict for {name}: server={server} local={local} (server value used)")
        self.conflicts[key] = {"kind": kind, "name": name, "server": server, "local": local}

    def unknown(self, kind: str, name: str) -> None:
        key = f"unknown:{kind}:{name}"
        self._warn(key, f"WARNING unknown {kind} '{name}': no server data and not in the local tables")
        self.unknowns[key] += 1

    def unmodelled(self, kind: str, name: str, partial: str = "") -> None:
        key = f"unmodelled:{kind}:{name}"
        if key not in self.unmodelled_seen:
            msg = (f"INFO {kind} '{name}' is only partly modelled: {partial}" if partial
                   else f"INFO {kind} '{name}' is known but its effect is not modelled")
            self._warn(key, msg)
            self.unmodelled_seen.add(key)

    def drain(self) -> list[str]:
        out, self._pending = self._pending, []
        return out

    def summary(self) -> dict:
        return {
            "conflicts": len(self.conflicts),
            "unknown_entities": len(self.unknowns),
            "unmodelled": len(self.unmodelled_seen),
        }
