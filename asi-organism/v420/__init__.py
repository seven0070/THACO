"""THACO v42.0 — Proof-Carrying Self-Modification & Unified THACO AGI Organism."""

from .policy_target import choose_action
from .proof_carrying_rsi import (
    PatchReceipt,
    clopper_pearson_lower_95,
    evaluate_and_gate_patch,
    run_proof_carrying_suite,
)
from .unified_organism import run_unified_organism

__all__ = [
    "PatchReceipt",
    "choose_action",
    "clopper_pearson_lower_95",
    "evaluate_and_gate_patch",
    "run_proof_carrying_suite",
    "run_unified_organism",
]
