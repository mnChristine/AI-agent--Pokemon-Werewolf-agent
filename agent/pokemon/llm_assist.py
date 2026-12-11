"""Optional, selective LLM assistance for battle decisions (Algorithm-First Hybrid).

Pipeline (battle.decide):
    state -> knowledge base -> engine -> opponent model -> joint-action search
          -> CONFIDENCE ASSESSMENT (this module) -> optional LLM rerank -> validation

Python stays in charge of everything deterministic: legality, damage, expected
utility, time. The LLM may only pick ONE of the top-K candidates Python already
generated, validated and scored; its answer is checked again (candidate id,
regret guard) and any failure falls back to the algorithm's own choice.

Modes (env POKEMON_LLM_MODE):
    off        (default) pure Agent D+ — the module does nothing
    selective  call only when the confidence assessment flags the decision
    rerank     call on every eligible decision (for comparison experiments)

Configuration (.env, never committed):
    OPENAI_API_KEY            required when a mode other than "off" is set
    POKEMON_LLM_MODEL         model name (or OPENAI_MODEL); no built-in default
    OPENAI_BASE_URL           default https://api.openai.com/v1
    POKEMON_LLM_TIMEOUT_S     per-call timeout, default 8
    POKEMON_LLM_MAX_CALLS     per-game limit, default 8
    POKEMON_LLM_MIN_TIME_S    min seconds left on the decision clock to allow a call, default 15
    POKEMON_LLM_TRIGGER       selective-mode trigger score, default 2.0
    POKEMON_LLM_TOP_K         candidates shown to the model, default 5
    POKEMON_LLM_PRICE_IN_PER_1M / POKEMON_LLM_PRICE_OUT_PER_1M   USD prices for cost logging (optional)

Only information visible to our seat is sent (our board, the opponent's
revealed / public card info, our own computations). The key is only ever put
in the Authorization header; it is never logged.
"""

from __future__ import annotations

import json
import math
import os
import time
from dataclasses import dataclass, field
from typing import Any, Callable

from . import data

MODES = ("off", "selective", "rerank")


@dataclass
class LLMSettings:
    mode: str = "off"
    model: str = ""
    api_key: str = field(default="", repr=False)
    base_url: str = "https://api.openai.com/v1"
    timeout_s: float = 8.0
    max_calls: int = 8
    min_time_s: float = 15.0
    trigger: float = 2.0
    top_k: int = 5
    price_in: float | None = None
    price_out: float | None = None

    @classmethod
    def from_env(cls) -> "LLMSettings":
        def f(name, default):
            try:
                return float(os.environ.get(name, default))
            except ValueError:
                return float(default)

        def opt(name):
            v = os.environ.get(name)
            try:
                return float(v) if v else None
            except ValueError:
                return None

        mode = (os.environ.get("POKEMON_LLM_MODE") or "off").strip().lower()
        # Master switch for this game only (independent of WEREWOLF_LLM_ENABLED):
        # unless POKEMON_LLM_ENABLED is explicitly true, the LLM layer stays off.
        if (os.environ.get("POKEMON_LLM_ENABLED") or "false").strip().lower() not in ("1", "true", "yes", "on"):
            mode = "off"
        return cls(
            mode=mode if mode in MODES else "off",
            model=(os.environ.get("POKEMON_LLM_MODEL") or os.environ.get("OPENAI_MODEL") or "").strip(),
            api_key=os.environ.get("OPENAI_API_KEY", "") if mode != "off" else "",  # never read when off
            base_url=(os.environ.get("OPENAI_BASE_URL") or "https://api.openai.com/v1").rstrip("/"),
            timeout_s=f("POKEMON_LLM_TIMEOUT_S", 8), max_calls=int(f("POKEMON_LLM_MAX_CALLS", 8)),
            min_time_s=f("POKEMON_LLM_MIN_TIME_S", 15), trigger=f("POKEMON_LLM_TRIGGER", 2.0),
            top_k=int(f("POKEMON_LLM_TOP_K", 5)), price_in=opt("POKEMON_LLM_PRICE_IN_PER_1M"),
            price_out=opt("POKEMON_LLM_PRICE_OUT_PER_1M"),
        )

    def usable(self) -> tuple[bool, str]:
        if self.mode == "off":
            return False, "mode off"
        if not self.api_key:
            return False, "OPENAI_API_KEY not set"
        if not self.model:
            return False, "POKEMON_LLM_MODEL not set"
        return True, ""


class LLMError(Exception):
    pass


def openai_complete(settings: LLMSettings, messages: list[dict], schema: dict, timeout: float) -> tuple[dict, dict]:
    """One Chat Completions call with strict JSON-schema output -> (parsed json, usage)."""
    import httpx  # the SDK's own dependency; imported lazily so tests run without it

    body = {"model": settings.model, "messages": messages,
            "response_format": {"type": "json_schema", "json_schema": {"name": "pick", "strict": True, "schema": schema}}}
    try:
        r = httpx.post(f"{settings.base_url}/chat/completions", json=body, timeout=timeout,
                       headers={"Authorization": f"Bearer {settings.api_key}"})
    except httpx.HTTPError as exc:
        raise LLMError(f"request failed ({type(exc).__name__})") from None
    if r.status_code != 200:
        raise LLMError(f"HTTP {r.status_code}")  # never echo the body: it can quote the key
    try:
        payload = r.json()
        msg = payload["choices"][0]["message"]
        if msg.get("refusal"):
            raise LLMError("refusal")
        return json.loads(msg.get("content") or ""), payload.get("usage") or {}
    except (ValueError, KeyError, IndexError, TypeError):
        raise LLMError("malformed response") from None


# --------------------------------------------------------------------------
# Confidence assessment
# --------------------------------------------------------------------------


def assess(board, results: list, predictions: list, settings: LLMSettings) -> tuple[float, list[str], str]:
    """Score how much a second opinion could help. Returns (score, reasons, skip_reason).

    results: [(risk, mean, sd, heuristic, c0, c1)] sorted best first (from battle.decide)."""
    if len(results) < 2:
        return 0.0, [], "only one candidate"
    best, second = results[0], results[1]
    reasons, score = [], 0.0
    gap = best[0] - second[0]
    sd = max(best[2], 1e-6)
    # Clear, reliable advantage -> no call (also covers safe knockouts, which score far ahead).
    if gap >= max(12.0, 0.8 * sd):
        return 0.0, [], f"clear advantage (gap {gap:.1f})"
    if gap < max(4.0, 0.25 * sd):
        score += 2.0
        reasons.append(f"close scores (gap {gap:.1f}, sd {sd:.1f})")
    # Data / mechanics the engine does not model on the field.
    mons = list(board.me.values()) + list(board.foes.values())
    unmodelled = sorted({m.ability for m in mons if m.ability and m.ability not in data.MODELLED_ABILITIES} |
                        {m.item for m in mons if m.item and m.item not in data.MODELLED_ITEMS})
    unknown = [m.species for m in mons if m.sources.get("base") == "default"]
    uncertain_hp = [m.species for m in board.foes.values() if not m.hp_certain]
    if unmodelled or unknown:
        score += 1.0
        reasons.append("unmodelled/unknown: " + ", ".join((unmodelled + unknown)[:6]))
    if uncertain_hp:
        score += 0.5
        reasons.append("uncertain foe HP")
    # Opponent prediction uncertainty: normalised entropy of the joint distribution.
    probs = [p for p, _ in predictions if p > 0]
    if len(probs) > 1:
        ent = -sum(p * math.log(p) for p in probs) / math.log(len(probs))
        if ent > 0.85:
            score += 1.0
            reasons.append(f"opponent prediction spread (entropy {ent:.2f})")
    # Doubles coordination / long-term plays among the top candidates.
    top = results[: settings.top_k]
    kinds = {c.kind for r in top for c in (r[4], r[5])}
    if kinds & {"redirect", "helpinghand", "protect"} and len(top) > 1:
        score += 0.5
        reasons.append("doubles coordination (redirect / helping hand / protect)")
    long_term = {c.move_id for r in top for c in (r[4], r[5])} & (
        data.TAILWIND | data.TRICK_ROOM | data.SETUP | data.SCREENS)
    if long_term:
        score += 0.5
        reasons.append("long-term play: " + ", ".join(sorted(long_term)))
    return score, reasons, ""


# --------------------------------------------------------------------------
# Prompt
# --------------------------------------------------------------------------

SYSTEM = (
    "You are a tactical advisor for a Pokemon VGC doubles battle (Gen 9, level 50). "
    "A search algorithm already generated legal joint actions for our two Pokemon and scored them with an "
    "expected-utility model against a probabilistic opponent model. Facts in the request come from the game "
    "server and the official Pokemon Showdown data; do not contradict them or invent numbers. Choose exactly one "
    "candidate by its id. Prefer the algorithm's choice unless you see a concrete tactical reason it missed "
    "(an ability/item/move effect the model ignores, a doubles combination, a long-term plan). Reply only with "
    "the JSON required."
)


def _mon_view(m) -> dict:
    return {"species": m.species, "types": m.types, "hp_pct": round(100 * m.hp), "hp_certain": m.hp_certain,
            "status": m.status or None, "boosts": {k: v for k, v in m.boosts.items() if v} or None,
            "ability": m.ability or None, "item": m.item or None,
            "moves": [{"id": x.id, "type": x.type, "category": x.category, "power": x.base_power,
                       "accuracy": x.accuracy} for x in m.moves][:6]}


def build_request(board, results: list, predictions: list, settings: LLMSettings) -> tuple[list[dict], dict, list]:
    top = results[: settings.top_k]
    cands = []
    for i, (risk, mean, sd, h, c0, c1) in enumerate(top):
        cands.append({"id": i, "slot_0": c0.label, "slot_1": c1.label, "risk_adjusted_score": round(risk, 1),
                      "expected_utility": round(mean, 1), "utility_sd": round(sd, 1),
                      "expected_damage_to_foes": {str(p): round(c0.dmg.get(p, 0) + c1.dmg.get(p, 0), 2)
                                                  for p in board.foes}})
    request = {
        "turn": board.turn,
        "field": {"weather": board.field.weather or None, "terrain": board.field.terrain or None,
                  "trick_room": board.field.trick_room, "our_tailwind": board.field.my_tailwind,
                  "foe_tailwind": board.field.opp_tailwind},
        "our_active": {str(s): _mon_view(m) for s, m in board.me.items()},
        "our_bench": [_mon_view(m) for m in board.bench.values()],
        "foe_active": {str(p): _mon_view(m) for p, m in board.foes.items()},
        "foe_known_bench": [m.species for m in board.foe_bench],
        "opponent_prediction_top": [{"p": round(p, 3), **{str(pos): a.label for pos, a in b.items()}}
                                    for p, b in predictions[:5]],
        "target_legend": "move targets: opponent:1/2 = foe positions, ally:-1/-2 = our slots, none = spread/self",
        "candidates": cands,
        "algorithm_choice": 0,
    }
    schema = {"type": "object", "additionalProperties": False, "required": ["choice", "confidence", "reason"],
              "properties": {"choice": {"type": "integer", "enum": list(range(len(top)))},
                             "confidence": {"type": "number"}, "reason": {"type": "string"}}}
    messages = [{"role": "system", "content": SYSTEM},
                {"role": "user", "content": json.dumps(request, separators=(",", ":"), default=str)}]
    return messages, schema, top


# --------------------------------------------------------------------------
# Main entry point
# --------------------------------------------------------------------------


class LLMAssistant:
    def __init__(self, settings: LLMSettings | None = None,
                 complete: Callable[[LLMSettings, list, dict, float], tuple[dict, dict]] | None = None) -> None:
        self.settings = settings or LLMSettings.from_env()
        self._complete = complete or openai_complete

    def consider(self, board, results: list, predictions: list, stats: dict, time_left_s: float | None,
                 forced_only: bool = False) -> tuple[int, dict]:
        """Return (index into results, log info). Index 0 = the algorithm's own choice."""
        st = self.settings
        info: dict[str, Any] = {"mode": st.mode, "called": False, "changed": False}
        ok, why = st.usable()
        if not ok:
            info["skipped"] = why
            return 0, info
        if forced_only or len(results) < 2:
            info["skipped"] = "only one legal choice"
            return 0, info
        if stats.get("calls", 0) >= st.max_calls:
            info["skipped"] = "per-game call limit reached"
            return 0, info
        if time_left_s is not None and time_left_s < st.min_time_s:
            info["skipped"] = f"not enough time ({time_left_s:.0f}s left)"
            return 0, info
        score, reasons, skip = assess(board, results, predictions, st)
        info.update({"trigger_score": round(score, 2), "reasons": reasons})
        # The confidence-based skips apply to "selective" only; "rerank" (comparison experiments)
        # asks on every decision that passes the hard limits above.
        if skip and st.mode == "selective":
            info["skipped"] = skip
            stats["skipped"] = stats.get("skipped", 0) + 1
            return 0, info
        if st.mode == "selective" and score < st.trigger:
            info["skipped"] = f"confident (score {score:.1f} < {st.trigger})"
            stats["skipped"] = stats.get("skipped", 0) + 1
            return 0, info
        messages, schema, top = build_request(board, results, predictions, st)
        timeout = st.timeout_s if time_left_s is None else max(1.0, min(st.timeout_s, time_left_s - 10.0))
        info.update({"called": True, "model": st.model, "algorithm_choice": f"{top[0][4].label} | {top[0][5].label}"})
        stats["calls"] = stats.get("calls", 0) + 1
        t0 = time.monotonic()
        try:
            answer, usage = self._complete(st, messages, schema, timeout)
        except Exception as exc:  # timeout, HTTP error, malformed output: keep the algorithm's choice
            stats["errors"] = stats.get("errors", 0) + 1
            info.update({"error": str(exc)[:200], "latency_ms": round(1000 * (time.monotonic() - t0))})
            return 0, info
        latency = 1000 * (time.monotonic() - t0)
        tin, tout = int(usage.get("prompt_tokens", 0) or 0), int(usage.get("completion_tokens", 0) or 0)
        cost = None
        if st.price_in is not None and st.price_out is not None:
            cost = (tin * st.price_in + tout * st.price_out) / 1e6
            stats["cost_usd"] = stats.get("cost_usd", 0.0) + cost
        stats["latency_ms"] = stats.get("latency_ms", 0.0) + latency
        stats["tokens_in"] = stats.get("tokens_in", 0) + tin
        stats["tokens_out"] = stats.get("tokens_out", 0) + tout
        info.update({"latency_ms": round(latency), "tokens_in": tin, "tokens_out": tout,
                     "cost_usd": round(cost, 6) if cost is not None else None})
        choice = answer.get("choice") if isinstance(answer, dict) else None
        if not isinstance(choice, int) or isinstance(choice, bool) or not 0 <= choice < len(top):
            info["rejected"] = f"invalid choice {choice!r}"
            return 0, info
        info.update({"llm_choice": f"{top[choice][4].label} | {top[choice][5].label}",
                     "llm_confidence": answer.get("confidence"), "llm_reason": str(answer.get("reason", ""))[:300]})
        # Regret guard: never accept a pick the model's own numbers rate far worse.
        best_risk, sd = top[0][0], max(top[0][2], 1e-6)
        allowed = max(8.0, 0.5 * sd)
        if top[choice][0] < best_risk - allowed:
            info["rejected"] = f"regret guard ({best_risk - top[choice][0]:.1f} > {allowed:.1f})"
            return 0, info
        if choice != 0:
            info["changed"] = True
            stats["changed"] = stats.get("changed", 0) + 1
        return choice, info
