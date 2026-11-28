"""TCB package exports."""

from .reality_gate import (
    MerkleBlock,
    MerkleChain,
    MetamorphicVerdict,
    PromotionDecision,
    PromotionGate,
    TCBLeakageError,
    TCBTamperError,
    Task,
    TaskView,
    compute_tcb_sha256,
    evaluate_program_on_task,
    make_task_view,
    verify_metamorphic_trace,
    verify_tcb_integrity,
)

__all__ = [
    "MerkleBlock",
    "MerkleChain",
    "MetamorphicVerdict",
    "PromotionDecision",
    "PromotionGate",
    "TCBLeakageError",
    "TCBTamperError",
    "Task",
    "TaskView",
    "compute_tcb_sha256",
    "evaluate_program_on_task",
    "make_task_view",
    "verify_metamorphic_trace",
    "verify_tcb_integrity",
]
