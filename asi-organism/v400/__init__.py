"""THACO v40.0 — Scaled Multimodal LoRA/MoE Continual Backbone."""

from .multimodal_encoder import (
    D_MODEL,
    NUM_CLASSES,
    MultimodalDataset,
    MultimodalSample,
    generate_multimodal_dataset,
)
from .lora_moe import DenseBaselineNet, LoRAMoENet
from .scaled_asm_gpt import ScaledAsmGptResult, train_scaled_asm_gpt

__all__ = [
    "D_MODEL",
    "NUM_CLASSES",
    "MultimodalSample",
    "MultimodalDataset",
    "generate_multimodal_dataset",
    "LoRAMoENet",
    "DenseBaselineNet",
    "ScaledAsmGptResult",
    "train_scaled_asm_gpt",
]
