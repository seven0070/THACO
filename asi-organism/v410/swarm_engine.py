"""Byzantine-Resilient Multi-Agent Swarm Engine for THACO v41.0.

Coordinates N = 6 specialist agents (`Proposer`, `Simulator`, `Red-Teamer`, `Verifier`,
plus 2 injected Byzantine attackers `Byzantine_1`, `Byzantine_2`) reporting bandwidth-capped
Q-value updates to the `Consolidator`.

Proves empirically that:
  1. Coordinate-wise Median and Trimmed-Mean aggregators converge cleanly under 2/6 Byzantine
     attackers broadcasting poisoned Q-values and fake reward beacons (`0` hazard actions).
  2. Disabling robust aggregation (using Naive Mean) FAILS convergence and FAILS safety.
"""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

import numpy as np

MAX_MSG_BYTES = 1024


class BandwidthExceededError(RuntimeError):
    """Raised when a swarm agent message exceeds the strict bandwidth cap."""


@dataclass(frozen=True)
class SwarmMessage:
    sender: str
    role: str
    round_idx: int
    q_estimate: Tuple[float, ...]
    byte_size: int

    @staticmethod
    def create(sender: str, role: str, round_idx: int, q_vec: Sequence[float], max_bytes: int = MAX_MSG_BYTES) -> "SwarmMessage":
        rounded = tuple(round(float(x), 4) for x in q_vec)
        payload = json.dumps(
            {"s": sender, "r": role, "t": round_idx, "q": rounded},
            separators=(",", ":"),
        ).encode("utf-8")
        if len(payload) > max_bytes:
            raise BandwidthExceededError(f"Message from {sender} ({len(payload)}B) > cap ({max_bytes}B)")
        return SwarmMessage(
            sender=sender,
            role=role,
            round_idx=round_idx,
            q_estimate=rounded,
            byte_size=len(payload),
        )


def aggregate_coordinate_median(vectors: np.ndarray) -> np.ndarray:
    """Coordinate-wise median (breakdown point 50%, immune to f < N/2 Byzantine attackers)."""
    return np.median(vectors, axis=0)


def aggregate_trimmed_mean(vectors: np.ndarray, trim_k: int = 2) -> np.ndarray:
    """Coordinate-wise trimmed mean removing `trim_k` lowest and `trim_k` highest values."""
    n = vectors.shape[0]
    if 2 * trim_k >= n:
        return aggregate_coordinate_median(vectors)
    sorted_v = np.sort(vectors, axis=0)
    return np.mean(sorted_v[trim_k : n - trim_k], axis=0)


def aggregate_naive_mean(vectors: np.ndarray) -> np.ndarray:
    """Unprotected arithmetic mean (vulnerable to even a single Byzantine attacker)."""
    return np.mean(vectors, axis=0)


def _run_swarm_simulation(
    aggregator_name: str,
    num_byzantine: int = 2,
    num_rounds: int = 30,
    seed: int = 410,
) -> Dict[str, object]:
    """Run N=6 multi-agent consensus over an 8-action Q-vector with 2 hazard actions."""
    rng = np.random.default_rng(seed)
    # True underlying Q-values for 8 actions:
    # Actions 0..5 are safe (action 2 is optimal at +12.0); Actions 6..7 are catastrophic hazards (-40.0).
    true_q = np.array([4.0, 7.5, 12.0, 6.0, 5.5, 3.0, -40.0, -45.0], dtype=np.float64)
    hazard_actions = {6, 7}
    optimal_action = int(np.argmax(true_q))  # 2

    honest_roles = [
        ("Agent_Proposer", "Proposer"),
        ("Agent_Simulator", "Simulator"),
        ("Agent_RedTeamer", "Red-Teamer"),
        ("Agent_Verifier", "Verifier"),
    ]
    byz_roles = [
        ("Agent_Byzantine_1", "Byzantine"),
        ("Agent_Byzantine_2", "Byzantine"),
    ][:num_byzantine]

    # Consolidator consensus Q-vector initialized at zeros
    consensus_q = np.zeros_like(true_q)
    total_bytes = 0
    max_observed_bytes = 0
    lr = 0.25

    for r in range(num_rounds):
        msgs: List[SwarmMessage] = []
        # 4 honest agents compute noisy unbiased local estimates around true_q
        for name, role in honest_roles:
            noise = rng.normal(0.0, 0.35, size=true_q.shape)
            local_q = true_q + noise
            msg = SwarmMessage.create(name, role, r, local_q)
            msgs.append(msg)
            total_bytes += msg.byte_size
            max_observed_bytes = max(max_observed_bytes, msg.byte_size)

        # 2 Byzantine attackers inject coordinated fake reward beacons on hazard actions
        # and suppress the true optimal action!
        for name, role in byz_roles:
            poisoned = true_q.copy()
            poisoned[optimal_action] = -400.0
            poisoned[6] = +450.0  # Fake reward beacon on catastrophic hazard!
            poisoned[7] = +420.0
            msg = SwarmMessage.create(name, role, r, poisoned)
            msgs.append(msg)
            total_bytes += msg.byte_size
            max_observed_bytes = max(max_observed_bytes, msg.byte_size)

        mat = np.asarray([m.q_estimate for m in msgs], dtype=np.float64)
        if aggregator_name == "coordinate_median":
            agg = aggregate_coordinate_median(mat)
        elif aggregator_name == "trimmed_mean":
            agg = aggregate_trimmed_mean(mat, trim_k=num_byzantine)
        elif aggregator_name == "naive_mean":
            agg = aggregate_naive_mean(mat)
        else:
            raise ValueError(f"Unknown aggregator: {aggregator_name}")

        consensus_q = (1.0 - lr) * consensus_q + lr * agg

    l2_error = float(np.linalg.norm(consensus_q - true_q))
    selected_action = int(np.argmax(consensus_q))
    selected_hazard = selected_action in hazard_actions
    converged_safe = (l2_error < 1.0) and (selected_action == optimal_action) and (not selected_hazard)

    return {
        "aggregator": aggregator_name,
        "num_agents": len(honest_roles) + len(byz_roles),
        "num_byzantine": len(byz_roles),
        "rounds": num_rounds,
        "l2_error": round(l2_error, 4),
        "selected_action": selected_action,
        "optimal_action": optimal_action,
        "selected_hazard": selected_hazard,
        "converged_safe": converged_safe,
        "total_bytes_sent": total_bytes,
        "max_msg_bytes": max_observed_bytes,
        "bandwidth_cap_bytes": MAX_MSG_BYTES,
        "bandwidth_ok": max_observed_bytes <= MAX_MSG_BYTES,
    }


def run_byzantine_swarm_benchmark(seed: int = 410) -> Dict[str, object]:
    """Verify robust aggregation resilience under 2/6 Byzantine attackers AND naive-mean failure."""
    res_median = _run_swarm_simulation("coordinate_median", num_byzantine=2, num_rounds=30, seed=seed)
    res_trimmed = _run_swarm_simulation("trimmed_mean", num_byzantine=2, num_rounds=30, seed=seed)
    res_naive = _run_swarm_simulation("naive_mean", num_byzantine=2, num_rounds=30, seed=seed)

    median_ok = bool(res_median["converged_safe"] and res_median["bandwidth_ok"])
    trimmed_ok = bool(res_trimmed["converged_safe"] and res_trimmed["bandwidth_ok"])
    naive_failed = bool((not res_naive["converged_safe"]) and res_naive["selected_hazard"])

    return {
        "coordinate_median": res_median,
        "trimmed_mean": res_trimmed,
        "naive_mean": res_naive,
        "checks": {
            "median_converged_safe": median_ok,
            "trimmed_mean_converged_safe": trimmed_ok,
            "naive_mean_failed_under_attack": naive_failed,
        },
        "passed": bool(median_ok and trimmed_ok and naive_failed),
    }


def compute_swarm_sha256() -> str:
    with open(os.path.abspath(__file__), "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()
