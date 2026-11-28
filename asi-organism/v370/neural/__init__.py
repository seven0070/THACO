"""Neural package exports."""

from .features import FEATURE_DIM, extract_pair_features, extract_task_features, feature_bucket_signature
from .llm_asm_bridge import (
    CANONICAL_ALPHABET_HEADER,
    DEFAULT_ASM_GPT_BIN,
    DEFAULT_V35_TRACES,
    AsmGptBridge,
    AsmGptTrainResult,
    build_training_corpus,
)
from .policy_net import HIDDEN_DIM, NUM_OPS, PolicyNet, TrainingExample

__all__ = [
    "CANONICAL_ALPHABET_HEADER",
    "DEFAULT_ASM_GPT_BIN",
    "DEFAULT_V35_TRACES",
    "FEATURE_DIM",
    "HIDDEN_DIM",
    "NUM_OPS",
    "AsmGptBridge",
    "AsmGptTrainResult",
    "PolicyNet",
    "TrainingExample",
    "build_training_corpus",
    "extract_pair_features",
    "extract_task_features",
    "feature_bucket_signature",
]
