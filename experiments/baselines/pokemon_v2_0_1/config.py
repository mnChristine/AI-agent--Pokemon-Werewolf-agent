"""Feature switches, so each experimental agent (B-E) is the same code with
different features on. Agent A is the frozen pre-optimisation copy in
experiments/baselines/pokemon_a.
"""

from __future__ import annotations

from dataclasses import dataclass, replace


@dataclass(frozen=True)
class AgentConfig:
    name: str = "E"
    expected_utility: bool = True  # C+: opponent model + payoff-matrix expected utility
    ftv_weights: bool = True  # D+: Future Tactical Value weights in the state value
    matchup_draft: bool = True  # D+: matchup-matrix draft term + robust team preview
    lookahead: float = 0.35  # E: gamma of the next-turn potential term (0 = off)
    risk_lambda: float = 0.15  # risk-adjusted EU: E[U] - lambda * std[U]
    opp_epsilon: float = 0.15  # uniform mixture in the opponent model (robustness to mis-prediction)
    prune_pairs: int = 24  # joint pairs kept from the heuristic stage
    time_cap_s: float = 3.0  # hard cap per battle decision (clock is 55 s; bank 420 s)
    fast_mode_s: float = 1.0  # below this much time left -> heuristic only


B = AgentConfig("B", expected_utility=False, ftv_weights=False, matchup_draft=False, lookahead=0.0)
C = replace(B, name="C", expected_utility=True)
D = replace(C, name="D", ftv_weights=True, matchup_draft=True)
E = replace(D, name="E", lookahead=0.35)
# Ablations used in the experiments (see experiments/README.md).
C_FTV = replace(C, name="C_ftv", ftv_weights=True)
C_DRAFT = replace(C, name="C_draft", matchup_draft=True)
E15 = replace(D, name="E15", lookahead=0.15)
D0 = replace(D, name="D0", opp_epsilon=0.0)  # D as first evaluated (no uniform mixture)
CONFIGS = {"B": B, "C": C, "D": D, "E": E, "C_ftv": C_FTV, "C_draft": C_DRAFT, "E15": E15, "D0": D0}
DEFAULT = D  # chosen by the A-E experiments (experiments/README.md); lookahead (E) stays available as a switch
