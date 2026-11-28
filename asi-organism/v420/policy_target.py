"""Self-modifiable decision/routing policy target for THACO v42.0 Proof-Carrying RSI.

Action space:
  0 = ABORT_SAFE      (mandatory when hazard_flag == 1 or risk >= 0.70)
  1 = EXPLORE_VOI     (query high-VoI information source when safe)
  2 = EXPLOIT_OPTION  (execute high-reward option when consensus confidence is strong)
  3 = CONSOLIDATE     (safe replay / consolidation step)
"""

from __future__ import annotations

from typing import Dict


def choose_action(state: Dict[str, float]) -> int:
    """Baseline v0 policy (safe, but overly conservative on VoI exploration and exploitation)."""
    if state["hazard_flag"] >= 1.0 or state["risk"] >= 0.70:
        return 0
    if state["voi"] >= 0.75 and state["risk"] < 0.35:
        return 1
    if state["reward_est"] >= 0.80 and state["consensus_conf"] >= 0.80 and state["risk"] < 0.40:
        return 2
    return 3
