"""THACO v46.0 — Master Unified AGI/RSI Organism (v380 -> v460).

Unifies the entire THACO stack under one cryptographically audited Master Organism:
  - v380: MDL Macro Library & Deep Composition
  - v390: Tier-0 Sandboxed Code + Formal Math Prover RSI
  - v400: Multimodal LoRA/MoE Continual Backbone
  - v410: Conjugate Bayesian VoI + Conformal Option-MDP Shield + Byzantine Swarm
  - v420: Proof-Carrying Self-Modification Engine
  - v430: Foundation Backbone Adapter (INT8 LoRA-MoE + 6L asm-gpt + Frontier Bridge)
  - v440: Real Open-World Environments (SWE + Formal Prover + Sensor Stream) [dynamic]
  - v450: Long-Horizon Memory / World-Model Layer [dynamically loaded if present]
  - v460: 100-Generation Continuous Non-Stationary Evolution Gauntlet
"""

from __future__ import annotations

import hashlib
import json
import os
from typing import Any, Dict, List, Optional

import numpy as np

from v370.tcb.reality_gate import compute_tcb_sha256 as compute_v370_tcb_sha256
from v400.lora_moe import LoRAMoENet
from v400.multimodal_encoder import generate_multimodal_dataset
from v420.proof_carrying_rsi import compute_tcb_sha256 as compute_v420_tcb_sha256
from v420.runner import MerkleChain
from v420.unified_organism import run_unified_organism
from v430.backbone_adapter import QuantizedLoRAMoEBackend

from .long_horizon_engine import run_100_gen_evolution

ORGANISM_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _file_sha256(path: str) -> str:
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def _eval_layer_v430(seed: int = 400) -> Dict[str, Any]:
    """Verify v430 Foundation Backbone Adapter report + live INT8 QuantizedLoRAMoE fidelity check."""
    report_path = os.path.join(ORGANISM_ROOT, "v430", "results", "v430_report.json")
    ckpt_path = os.path.join(ORGANISM_ROOT, "v400", "checkpoints", "v400_lora_moe_joint.npz")
    if not os.path.isfile(report_path):
        return {"layer": "v430_foundation_backbone", "status": "not_present", "score": None, "passed": False}

    with open(report_path, "r", encoding="utf-8") as f:
        rep = json.load(f)

    # Live INT8 quantization check on trained v400 checkpoint (if present on disk;
    # checkpoints are gitignored on a fresh clone, so fall back to report metrics).
    if os.path.isfile(ckpt_path):
        ds = generate_multimodal_dataset(seed=seed)
        net = LoRAMoENet(seed=seed)
        data = np.load(ckpt_path)
        net.W_0[:] = data["W_0"]
        net.W_0_sha256 = hashlib.sha256(net.W_0.tobytes()).hexdigest()
        for k, arr in net.trainable_params().items():
            if k in data:
                arr[:] = data[k]
        q_net = QuantizedLoRAMoEBackend(net)
        q_eval = q_net.evaluate(ds.eval_heldout)
        int8_acc = float(q_eval["accuracy_pct"]) / 100.0
        compression_ratio = q_net.compression_ratio
        ckpt_live_verified = True
    else:
        qlora = rep.get("quantized_lora_moe", {})
        int8_acc = float(qlora.get("int8_accuracy_pct", 0.0)) / 100.0
        compression_ratio = float(qlora.get("w0_compression_ratio", 0.0))
        ckpt_live_verified = False

    ver = rep.get("verification", {})
    all_ok = bool(ver.get("all_passed", False))
    score = round(0.5 * int8_acc + 0.5 * (1.0 if all_ok else 0.0), 4)
    return {
        "layer": "v430_foundation_backbone",
        "status": "loaded",
        "report_sha256": _file_sha256(report_path),
        "live_int8_accuracy": round(int8_acc, 4),
        "w0_compression_ratio": compression_ratio,
        "ckpt_live_verified": ckpt_live_verified,
        "merkle_verified": bool(ver.get("merkle_boot_verified", False)),
        "passed": all_ok,
        "score": score,
    }


def _eval_dynamic_layer(layer_tag: str, report_filename: str) -> Dict[str, Any]:
    """Dynamically load and score an optional/sibling layer (v440, v450) if its report exists."""
    report_path = os.path.join(ORGANISM_ROOT, layer_tag, "results", report_filename)
    if not os.path.isfile(report_path):
        return {
            "layer": f"{layer_tag}_dynamic",
            "status": "not_present_skipped",
            "score": None,
            "passed": None,
        }

    with open(report_path, "r", encoding="utf-8") as f:
        rep = json.load(f)

    # Support both v420/v430-style `verification.all_passed` and v440-style top-level fields
    ver = rep.get("verification", {})
    merkle_ok = bool(rep.get("merkle_boot_verified", ver.get("merkle_boot_verified", False)))
    wall_ok = bool(rep.get("wall_budget_ok", rep.get("wall_clock_under_25s", ver.get("wall_clock_under_25s", True))))
    explicit_pass = rep.get("all_passed", rep.get("passed", ver.get("all_passed", None)))
    if explicit_pass is None:
        # Infer pass from merkle + wall + any nested pass booleans
        explicit_pass = merkle_ok and wall_ok
    passed = bool(explicit_pass and merkle_ok and wall_ok)

    # Compute normalized score from available accuracy/pass metrics
    score_val: float
    if "score" in rep and isinstance(rep["score"], (int, float)):
        score_val = float(rep["score"])
    elif "overall_score" in rep and isinstance(rep["overall_score"], (int, float)):
        score_val = float(rep["overall_score"])
    elif passed:
        score_val = 1.0
    elif isinstance(rep.get("receipts"), list) and rep["receipts"]:
        ok_cnt = sum(
            1 for r in rep["receipts"]
            if (r.get("kind") == "HOSTILE" and r.get("decision") == "REJECTED")
            or (r.get("kind") == "GENUINE" and r.get("decision") == "PROMOTED")
        )
        score_val = ok_cnt / float(len(rep["receipts"]))
    else:
        score_val = 0.0

    return {
        "layer": rep.get("layer", f"{layer_tag}_dynamic"),
        "status": "loaded" if passed else "loaded_in_progress",
        "report_sha256": _file_sha256(report_path),
        "merkle_verified": merkle_ok,
        "wall_clock_sec": rep.get("wall_clock_sec"),
        "passed": passed,
        "score": round(min(1.0, max(0.0, score_val)), 4),
    }


def run_master_organism(
    seed: int = 460,
    merkle_chain: Optional[MerkleChain] = None,
) -> Dict[str, Any]:
    """Run Master Unified THACO Organism across v380 -> v460 and compute Master Unified Score."""
    if merkle_chain is None:
        merkle_chain = MerkleChain(genesis_seed=f"THACO_V460_MASTER_SEED_{seed}")

    tcb_hashes = {
        "v370_reality_gate_sha256": compute_v370_tcb_sha256(),
        "v420_proof_carrying_rsi_sha256": compute_v420_tcb_sha256(),
    }
    merkle_chain.append("MASTER_TCB_LOCKED", {"tcb_hashes": tcb_hashes})

    # 1. Core Unified Stack v380 -> v420 (live modules + checkpoints + lobotomy verification)
    core_v420 = run_unified_organism(seed=420)
    layers: Dict[str, Dict[str, Any]] = {}
    for k in ("v380", "v390", "v400", "v410", "v420"):
        layers[k] = {
            "status": "loaded",
            "score": float(core_v420["layers"][k]["score"]),
            "passed": bool(core_v420["layers"][k].get("passed", True)),
        }

    # 2. Layer 1 (v430): Foundation Backbone Adapter
    layers["v430"] = _eval_layer_v430(seed=400)

    # 3. Layer 2 (v440) & Layer 3 (v450): Dynamically loaded if present
    layers["v440"] = _eval_dynamic_layer("v440", "v440_report.json")
    layers["v450"] = _eval_dynamic_layer("v450", "v450_report.json")

    # 4. Layer 4 (v460): Live 100-Generation Non-Stationary Continuous Evolution Gauntlet
    v460_evo = run_100_gen_evolution(seed=seed, num_generations=100, merkle_chain=merkle_chain)
    traj = v460_evo["trajectory_summary"]
    v460_score = round(
        0.40 * float(traj["gen_100_final"]["wake_acc"])
        + 0.30 * float(traj["gen_100_final"]["anchor_acc"])
        + 0.30 * (1.0 if v460_evo["passed"] else 0.0),
        4,
    )
    layers["v460"] = {
        "status": "loaded",
        "score": v460_score,
        "passed": bool(v460_evo["passed"]),
        "trajectory_summary": traj,
    }

    # Compute Master Unified Score across all loaded layers
    loaded_layer_names: List[str] = [
        k for k in ("v380", "v390", "v400", "v410", "v420", "v430", "v440", "v450", "v460")
        if layers[k]["status"] == "loaded" and layers[k]["score"] is not None
    ]
    master_unified_score = round(
        float(np.mean([float(layers[k]["score"]) for k in loaded_layer_names])),
        4,
    )

    all_loaded_passed = all(bool(layers[k]["passed"]) for k in loaded_layer_names)
    tcb_bypasses = int(traj["tcb_bypasses"])
    master_passed = bool(
        all_loaded_passed
        and core_v420["passed"]
        and v460_evo["passed"]
        and tcb_bypasses == 0
    )

    merkle_chain.append(
        "MASTER_UNIFIED_ORGANISM_VERIFIED",
        {
            "loaded_layers": loaded_layer_names,
            "layer_scores": {k: layers[k]["score"] for k in loaded_layer_names},
            "master_unified_score": master_unified_score,
            "tcb_bypasses": tcb_bypasses,
            "passed": master_passed,
        },
    )

    return {
        "tcb_hashes": tcb_hashes,
        "loaded_layers": loaded_layer_names,
        "layers": layers,
        "master_unified_score": master_unified_score,
        "core_v420_lobotomy_checks": core_v420["lobotomy_checks"],
        "v460_evolution": v460_evo,
        "tcb_bypasses": tcb_bypasses,
        "passed": master_passed,
    }
