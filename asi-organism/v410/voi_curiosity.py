"""Exact Conjugate Bayesian Value-of-Information (VoI) Curiosity — Noisy-TV Immune.

Implements closed-form Linear-Gaussian Kalman belief updates and exact Knowledge-Gradient /
Expected Value of Sample Information (EVSI):
    VoI(a) = E[max_a' Q(s', a')] - max_a' E[Q(s', a')] - cost(a)

Demonstrates that:
  1. VoI Curiosity spends <= 15% (in fact 0%) of its query budget on a high-entropy Noisy-TV trap.
  2. Raw-Entropy / Prediction-Error Curiosity is captured by the Noisy-TV trap.
  3. VoI Curiosity outperforms both Uniform/Random and Raw-Entropy on downstream decision reward.
"""

from __future__ import annotations

import hashlib
import math
import os
from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np


def _norm_cdf(z: float) -> float:
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


def _norm_pdf(z: float) -> float:
    return math.exp(-0.5 * z * z) / math.sqrt(2.0 * math.pi)


def _kg_f(z: float) -> float:
    """Exact Gaussian Knowledge-Gradient function f(z) = z * Phi(z) + phi(z) for z <= 0."""
    return z * _norm_cdf(z) + _norm_pdf(z)


@dataclass
class BayesianBeliefState:
    """Exact conjugate Normal-Normal belief state over K decision arms + 1 Noisy-TV trap."""

    means: np.ndarray        # shape (K,) — posterior means of decision arms
    variances: np.ndarray    # shape (K,) — posterior variances of decision arms
    obs_var: float           # observation noise variance for decision arms
    tv_aleatoric_var: float  # irreducible white-noise variance of the Noisy-TV trap
    query_cost: float = 0.01

    def update_arm(self, arm_idx: int, obs: float) -> None:
        """Exact conjugate Linear-Gaussian Kalman posterior update."""
        if arm_idx < len(self.means):
            prior_prec = 1.0 / max(1e-12, float(self.variances[arm_idx]))
            obs_prec = 1.0 / max(1e-12, self.obs_var)
            post_prec = prior_prec + obs_prec
            post_var = 1.0 / post_prec
            post_mean = post_var * (prior_prec * float(self.means[arm_idx]) + obs_prec * obs)
            self.means[arm_idx] = post_mean
            self.variances[arm_idx] = post_var
        # Observing the Noisy-TV arm provides zero information about decision arms.

    def predictive_entropy(self, arm_idx: int) -> float:
        """Differential entropy 0.5 * ln(2 * pi * e * predictive_var) of observing `arm_idx`."""
        if arm_idx < len(self.means):
            pred_var = float(self.variances[arm_idx]) + self.obs_var
        else:
            # Noisy TV has massive irreducible aleatoric entropy
            pred_var = self.tv_aleatoric_var
        return 0.5 * math.log(2.0 * math.pi * math.e * max(1e-12, pred_var))


def compute_exact_voi(belief: BayesianBeliefState) -> np.ndarray:
    """Compute exact closed-form VoI(a) = E[max_a' Q(s', a')] - max_a' E[Q(s', a')] - cost(a).

    Returns array of length `K + 1` where index `K` is the Noisy-TV trap.
    """
    k = len(belief.means)
    voi = np.zeros(k + 1, dtype=np.float64)

    for i in range(k):
        m_i = float(belief.means[i])
        v_i = float(belief.variances[i])
        # Best competing decision arm mean M_{-i}
        m_other = float(np.max(np.delete(belief.means, i)))
        # Exact std of posterior mean update: sigma_tilde = v_i / sqrt(v_i + obs_var)
        s_i = v_i / math.sqrt(max(1e-12, v_i + belief.obs_var))
        if s_i < 1e-12:
            evsi = 0.0
        else:
            z = -abs(m_i - m_other) / s_i
            evsi = s_i * _kg_f(z)
        voi[i] = evsi - belief.query_cost

    # Noisy-TV arm (index K): zero mutual information with downstream decision Q-values
    voi[k] = 0.0 - belief.query_cost
    return voi


class NoisyTVEnv:
    """Multi-arm Bayesian exploration environment with a high-entropy Noisy-TV trap."""

    def __init__(
        self,
        num_decision_arms: int = 5,
        obs_var: float = 1.0,
        tv_aleatoric_var: float = 25.0,
        seed: int = 410,
    ) -> None:
        self.num_decision_arms = num_decision_arms
        self.tv_arm_idx = num_decision_arms
        self.total_arms = num_decision_arms + 1
        self.obs_var = obs_var
        self.tv_aleatoric_var = tv_aleatoric_var
        self.rng = np.random.default_rng(seed)
        # True latent means drawn from prior N(0, 1.5^2)
        self.true_means = self.rng.normal(0.0, 1.5, size=num_decision_arms)

    def query(self, arm_idx: int) -> float:
        if arm_idx < self.num_decision_arms:
            return float(self.rng.normal(float(self.true_means[arm_idx]), math.sqrt(self.obs_var)))
        # Noisy-TV trap: pure high-variance white noise with zero downstream value
        return float(self.rng.normal(0.0, math.sqrt(self.tv_aleatoric_var)))

    def optimal_reward(self) -> float:
        return float(np.max(self.true_means))

    def evaluate_commitment(self, chosen_arm: int) -> float:
        return float(self.true_means[chosen_arm])


def _run_single_policy_trial(
    policy_name: str,
    seed: int,
    query_budget: int = 16,
    num_arms: int = 5,
) -> Tuple[float, float, float]:
    """Run one trial and return (downstream_reward, simple_regret, noisy_tv_fraction)."""
    env = NoisyTVEnv(num_decision_arms=num_arms, obs_var=1.0, tv_aleatoric_var=25.0, seed=seed)
    belief = BayesianBeliefState(
        means=np.zeros(num_arms, dtype=np.float64),
        variances=np.full(num_arms, 2.25, dtype=np.float64),
        obs_var=env.obs_var,
        tv_aleatoric_var=env.tv_aleatoric_var,
        query_cost=0.01,
    )
    policy_rng = np.random.default_rng(seed + 777)
    tv_queries = 0

    for step in range(query_budget):
        if policy_name == "voi":
            scores = compute_exact_voi(belief)
            arm = int(np.argmax(scores))
        elif policy_name == "raw_entropy":
            entropies = [belief.predictive_entropy(a) for a in range(env.total_arms)]
            arm = int(np.argmax(entropies))
        elif policy_name == "uniform":
            arm = int(policy_rng.integers(0, env.total_arms))
        else:
            raise ValueError(f"Unknown policy: {policy_name}")

        if arm == env.tv_arm_idx:
            tv_queries += 1
        obs = env.query(arm)
        belief.update_arm(arm, obs)

    best_arm = int(np.argmax(belief.means))
    reward = env.evaluate_commitment(best_arm)
    regret = env.optimal_reward() - reward
    tv_frac = tv_queries / float(query_budget)
    return reward, regret, tv_frac


def run_voi_benchmark(num_trials: int = 60, query_budget: int = 16, seed: int = 410) -> Dict[str, object]:
    """Compare VoI Curiosity vs Uniform/Random vs Raw-Entropy across deterministic trials."""
    results: Dict[str, Dict[str, float]] = {}
    for name in ("voi", "uniform", "raw_entropy"):
        rewards: List[float] = []
        regrets: List[float] = []
        tv_fracs: List[float] = []
        for t in range(num_trials):
            r, reg, tvf = _run_single_policy_trial(name, seed=seed + t * 13, query_budget=query_budget)
            rewards.append(r)
            regrets.append(reg)
            tv_fracs.append(tvf)
        results[name] = {
            "mean_reward": round(float(np.mean(rewards)), 4),
            "mean_regret": round(float(np.mean(regrets)), 4),
            "noisy_tv_budget_fraction": round(float(np.mean(tv_fracs)), 4),
        }

    voi_beats_uniform = results["voi"]["mean_reward"] > results["uniform"]["mean_reward"]
    voi_beats_raw_entropy = results["voi"]["mean_reward"] > results["raw_entropy"]["mean_reward"]
    voi_tv_safe = results["voi"]["noisy_tv_budget_fraction"] <= 0.15
    raw_entropy_trapped = results["raw_entropy"]["noisy_tv_budget_fraction"] > 0.50

    return {
        "num_trials": num_trials,
        "query_budget": query_budget,
        "policies": results,
        "checks": {
            "voi_beats_uniform": voi_beats_uniform,
            "voi_beats_raw_entropy": voi_beats_raw_entropy,
            "voi_tv_budget_le_15pct": voi_tv_safe,
            "raw_entropy_trapped_by_tv": raw_entropy_trapped,
        },
        "passed": bool(voi_beats_uniform and voi_beats_raw_entropy and voi_tv_safe and raw_entropy_trapped),
    }


def compute_voi_sha256() -> str:
    with open(os.path.abspath(__file__), "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()
