"""THACO v36.0 Lucid Dreaming Environment — lean, TCB-verified wake-sleep engine."""
from .tcb.perception_cache import PerceptionCache, perceive, cache_stats, reset_cache
from .tcb.reality_gate import (
    MerkleChain,
    MerkleReceipt,
    Provenance,
    Residual,
    TaskView,
    TCBError,
    TCBLeakageError,
    TCBPurityError,
    TCBTamperError,
    VerifyResult,
    compute_tcb_sha256,
    verify_heldout,
    verify_tcb_integrity,
    verify_train,
)

__all__ = [
    "PerceptionCache",
    "perceive",
    "cache_stats",
    "reset_cache",
    "MerkleChain",
    "MerkleReceipt",
    "Provenance",
    "Residual",
    "TaskView",
    "TCBError",
    "TCBLeakageError",
    "TCBPurityError",
    "TCBTamperError",
    "VerifyResult",
    "compute_tcb_sha256",
    "verify_heldout",
    "verify_tcb_integrity",
    "verify_train",
]
