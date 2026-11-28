"""THACO v43.0 — Foundation Backbone Adapter & Hybrid Frontier/Local Bridge (Layer 1).

Strictly outside the Tier-0 Trusted Computing Base (TCB).
All backbone proposals MUST pass Tier-0 RealityGate + MerkleChain verification.
"""

from .backbone_adapter import (
    AsmLlmBackend,
    BackboneProposal,
    FoundationBackbone,
    LocalMockFrontierServer,
    OpenAICompatibleBackend,
    QuantizedLoRAMoEBackend,
    ZeroTCBBypassBridge,
)

__all__ = [
    "FoundationBackbone",
    "BackboneProposal",
    "OpenAICompatibleBackend",
    "LocalMockFrontierServer",
    "AsmLlmBackend",
    "QuantizedLoRAMoEBackend",
    "ZeroTCBBypassBridge",
]
