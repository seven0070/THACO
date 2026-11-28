"""THACO v38.0 — Wake-Sleep MDL Macro Library Learning & Deep Unseen Generalization."""

from .library_learner import MacroDef, MacroLibrary, discover_macro_library
from .unseen_deep_suite import DeepBenchmarkSuite, generate_or_load_deep_suite, load_arc_agi_tasks
from .rsi_v380 import run_v380_rsi

__all__ = [
    "MacroDef",
    "MacroLibrary",
    "discover_macro_library",
    "DeepBenchmarkSuite",
    "generate_or_load_deep_suite",
    "load_arc_agi_tasks",
    "run_v380_rsi",
]
