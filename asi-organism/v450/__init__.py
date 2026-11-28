"""THACO v45.0 — Layer 3: Deep 4-Target Proof-Carrying Self-Modification.

Extends v420's Proof-Carrying Gate across 4 live executable runtime targets:
  1. Neural Architecture / Routing Mutation
  2. Optimizer / EWC Training-Rule Mutation
  3. Memory / Retrieval Engine Mutation
  4. Autonomous New Tool Creation
"""

from .deep_self_mod import (
    AutonomousToolRegistryTarget,
    EWCOptimizerTarget,
    MemoryRetrievalTarget,
    MutationReceipt,
    NeuralRoutingTarget,
    run_deep_self_mod_suite,
)

__all__ = [
    "AutonomousToolRegistryTarget",
    "EWCOptimizerTarget",
    "MemoryRetrievalTarget",
    "MutationReceipt",
    "NeuralRoutingTarget",
    "run_deep_self_mod_suite",
]
