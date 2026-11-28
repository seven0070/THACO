"""Dream-space counterfactuals, residual mutators, SkillVault, and Wake-Sleep loop."""
from .consolidator import (
    SkillVault,
    TaskSignature,
    TaskSignatureRouter,
    compute_task_signature,
    export_verified_traces,
)
from .dream_space import (
    BUILTIN_SKILLS,
    D4_OPS,
    generate_counterfactuals,
    generate_synthetic_dreams,
    permute_colors,
    propose_residual_mutations,
    scale_grid,
)
from .wake_sleep import WakeSleepEngine, WakeReport, SleepReport

__all__ = [
    "BUILTIN_SKILLS",
    "D4_OPS",
    "generate_counterfactuals",
    "generate_synthetic_dreams",
    "permute_colors",
    "propose_residual_mutations",
    "scale_grid",
    "SkillVault",
    "TaskSignature",
    "TaskSignatureRouter",
    "compute_task_signature",
    "export_verified_traces",
    "WakeSleepEngine",
    "WakeReport",
    "SleepReport",
]
