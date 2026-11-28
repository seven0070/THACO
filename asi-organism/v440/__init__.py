"""THACO v44.0 — Layer 2: Real Open-World Environments.

Modules:
  - swe_env: Real multi-file Git SWE sandbox with isolated python3 -I + RLIMIT evaluation
  - formal_prover_env: Lean-4-inspired strict sequent tactic proof kernel & guided prover
  - sensor_stream_env: Streaming noisy 16x16 vision + 128-sample audio + JSON OS telemetry -> v400 d_model=64
  - runner: Merkle-audited CLI runner (`python3 -m v440.runner --run-all`)
"""

from .formal_prover_env import FormalProverEnv, ProofKernel, TacticError, run_formal_prover_benchmark
from .sensor_stream_env import SensorStreamEnv, run_sensor_stream_benchmark
from .swe_env import MultiFileSWESandbox, PatchSecurityError, run_swe_benchmark

__all__ = [
    "FormalProverEnv",
    "MultiFileSWESandbox",
    "PatchSecurityError",
    "ProofKernel",
    "SensorStreamEnv",
    "TacticError",
    "run_formal_prover_benchmark",
    "run_sensor_stream_benchmark",
    "run_swe_benchmark",
]
