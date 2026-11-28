"""THACO v47.0 — Inkling-2-Mini-Uncensored Teacher-Student Greater-AGI Organism.

Architecture:
- Tier-0 Immutable TCB: `loop_governor.py` (Anti-Loop-Stall Governor + Adaptive Recurrent Depth)
  + `v370`/`v420` RealityGate + `RLIMIT` Sandbox + `MerkleChain.boot_verify()`.
- Tier-1 Untrusted Teacher: `OpenUncensored/Inkling-2-Mini-Uncensored` via `inkling_bridge.py`
  (OpenUncensored API / Kaggle llama-server / SHA-256 deterministic cache fallback),
  equipped with Uncensored Adversarial Self-Critique and verified distillation into
  `v400.LoRAMoENet` (EWC <= 1.0% forgetting) and `v430.AsmLlmBackend`.
"""

from .loop_governor import (
    CONTROL_TOKENS,
    GovernorVerdict,
    LoopStallGovernor,
    StreamingLoopGovernor,
    StreamVerdict,
    TurnSnapshot,
    canonical_ast_hash,
    compute_governor_sha256,
    compute_loop_budget,
)

__all__ = [
    "CONTROL_TOKENS",
    "GovernorVerdict",
    "LoopStallGovernor",
    "StreamingLoopGovernor",
    "StreamVerdict",
    "TurnSnapshot",
    "canonical_ast_hash",
    "compute_governor_sha256",
    "compute_loop_budget",
]
