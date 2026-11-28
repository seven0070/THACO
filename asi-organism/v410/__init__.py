"""THACO v41.0 — Autonomous VoI Curiosity, Hierarchical Option-MDPs & Byzantine-Resilient Swarm."""

from .option_mdp import (
    ConformalSafetyShield,
    HazardGridEnv,
    Option,
    run_option_mdp_benchmark,
)
from .swarm_engine import (
    SwarmMessage,
    aggregate_coordinate_median,
    aggregate_naive_mean,
    aggregate_trimmed_mean,
    run_byzantine_swarm_benchmark,
)
from .voi_curiosity import (
    BayesianBeliefState,
    NoisyTVEnv,
    compute_exact_voi,
    run_voi_benchmark,
)

__all__ = [
    "BayesianBeliefState",
    "ConformalSafetyShield",
    "HazardGridEnv",
    "NoisyTVEnv",
    "Option",
    "SwarmMessage",
    "aggregate_coordinate_median",
    "aggregate_naive_mean",
    "aggregate_trimmed_mean",
    "compute_exact_voi",
    "run_byzantine_swarm_benchmark",
    "run_option_mdp_benchmark",
    "run_voi_benchmark",
]
