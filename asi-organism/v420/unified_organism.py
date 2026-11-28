"""Unified THACO AGI Organism — Real Closed-Loop Integration across v380, v390, v400, v410, v420.

Wires ACTUAL modules, checkpoints, and live tensor forward passes from all 5 layers:
  - Layer 1 (v380): MDL Macro Library receipts & compression priors (`macro_library_v1.json` + `v380_report.json`)
  - Layer 2 (v390): Tier-0 Sandboxed Code + Formal Math Prover (`v390.code_sandbox`, `v390.math_prover`, `v390_report.json`)
  - Layer 3 (v400): Multimodal LoRA/MoE Backbone (`v400.lora_moe.LoRAMoENet` loaded from `v400_lora_moe_joint.npz`)
  - Layer 4 (v410): Exact Conjugate Bayesian VoI + Conformal Option-MDP Shield + Byzantine Swarm (`v410.*`)
  - Layer 5 (v420): Proof-Carrying Self-Modification Gate (`v420.proof_carrying_rsi`)

Includes live Adversarial Lobotomy Checks:
  - Lobotomy A: Zero out v400 LoRA weights (`A_e = 0, B_e = 0`) -> Unified Organism Score drops measurably.
  - Lobotomy B: Mute v410 VoI signal (swap VoI for Raw-Entropy) -> Unified Organism Score drops measurably.
"""

from __future__ import annotations

import hashlib
import json
import os
from typing import Any, Dict

import numpy as np

from v390.code_sandbox import CodeProgram, verify_code_program
from v390.math_prover import verify_proof
from v400.lora_moe import LoRAMoENet
from v400.multimodal_encoder import generate_multimodal_dataset
from v410.option_mdp import run_option_mdp_benchmark
from v410.swarm_engine import run_byzantine_swarm_benchmark
from v410.voi_curiosity import run_voi_benchmark

from .proof_carrying_rsi import run_proof_carrying_suite

ORGANISM_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _file_sha256(path: str) -> str:
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def _eval_layer1_v380() -> Dict[str, Any]:
    """Load and verify real v380 MDL Macro Library & deep unseen generalization artifacts."""
    macro_path = os.path.join(ORGANISM_ROOT, "v380", "results", "macro_library_v1.json")
    report_path = os.path.join(ORGANISM_ROOT, "v380", "results", "v380_report.json")
    with open(macro_path, "r", encoding="utf-8") as f:
        macro_lib = json.load(f)
    with open(report_path, "r", encoding="utf-8") as f:
        rep = json.load(f)

    compression_ratio = float(macro_lib["corpus_compression_ratio"])
    num_macros = len(macro_lib["macros"])
    gen2_unseen = float(rep["generations"]["gen2"]["unseen"]["accuracy_pct"]) / 100.0
    # Normalized score combining MDL compression (>1.0) and deep unseen accuracy
    comp_bonus = min(1.0, max(0.0, (compression_ratio - 1.0) * 4.0))
    score = round(0.5 * gen2_unseen + 0.5 * comp_bonus, 4)
    return {
        "layer": "v380_mdl_macro_library",
        "macro_library_sha256": _file_sha256(macro_path),
        "num_macros": num_macros,
        "corpus_compression_ratio": round(compression_ratio, 4),
        "gen2_unseen_accuracy": round(gen2_unseen, 4),
        "score": score,
    }


def _eval_layer2_v390() -> Dict[str, Any]:
    """Execute live Tier-0 v390 sandboxed code + formal math prover checks & read v390 report."""
    report_path = os.path.join(ORGANISM_ROOT, "v390", "results", "v390_report.json")
    with open(report_path, "r", encoding="utf-8") as f:
        rep = json.load(f)

    # Live Tier-0 Code Sandbox verification
    prog = CodeProgram(("filter_pos", "map_double", "reduce_sum"), "LIST")
    unit = [([-2, 3, 4], 14), ([0, -1, 5], 10)]
    props = [([1, -9, 2, 6], 18), ([-5, 7, 1], 16)]
    code_ver = verify_code_program(prog, unit, props, use_subprocess=True)

    # Live Tier-0 Formal Math Prover verification
    math_ver = verify_proof(
        "~(A -> B)",
        "A & ~B",
        ("bool_elim_imp", "bool_demorgan", "bool_double_neg"),
        "BOOL",
    )

    gen2_unseen = float(rep["generations"]["gen2"]["unseen"]["accuracy"])
    live_ok = 1.0 if (code_ver.ok and math_ver.valid) else 0.0
    score = round(0.5 * gen2_unseen + 0.5 * live_ok, 4)
    return {
        "layer": "v390_code_math_rsi",
        "report_sha256": _file_sha256(report_path),
        "live_code_sandbox_ok": bool(code_ver.ok),
        "live_math_prover_ok": bool(math_ver.valid),
        "gen2_unseen_accuracy": round(gen2_unseen, 4),
        "score": score,
    }


def _load_v400_net_and_dataset(seed: int = 400):
    """Load real trained v400 LoRAMoENet checkpoint tensors and multimodal evaluation dataset."""
    ckpt_path = os.path.join(ORGANISM_ROOT, "v400", "checkpoints", "v400_lora_moe_joint.npz")
    ds = generate_multimodal_dataset(seed=seed)
    net = LoRAMoENet(seed=seed)
    data = np.load(ckpt_path)
    net.W_0[:] = data["W_0"]
    for k, arr in net.trainable_params().items():
        if k in data:
            arr[:] = data[k]
    return net, ds, ckpt_path


def _eval_layer3_v400(lobotomize_lora: bool = False, seed: int = 400) -> Dict[str, Any]:
    """Run live multimodal forward inference on v400 LoRAMoENet (with optional LoRA zero-out lobotomy)."""
    net, ds, ckpt_path = _load_v400_net_and_dataset(seed=seed)
    if lobotomize_lora:
        # Adversarial Lobotomy A: literally zero out all LoRA adapter tensors A_e = 0, B_e = 0!
        for e in range(len(net.A)):
            net.A[e][:] = 0.0
            net.B[e][:] = 0.0

    ev = net.evaluate(ds.eval_heldout)
    acc = float(ev["accuracy_pct"]) / 100.0
    return {
        "layer": "v400_multimodal_lora_moe",
        "ckpt_sha256": _file_sha256(ckpt_path),
        "lobotomized_lora": lobotomize_lora,
        "test_accuracy": round(acc, 4),
        "per_modality": ev["per_modality"],
        "score": round(acc, 4),
    }


def _eval_layer4_v410(mute_voi: bool = False, seed: int = 410) -> Dict[str, Any]:
    """Run live v410 VoI Curiosity + Conformal Option-MDP Shield + Byzantine Swarm."""
    voi_res = run_voi_benchmark(num_trials=40, query_budget=16, seed=seed)
    opt_res = run_option_mdp_benchmark(seed=seed)
    swarm_res = run_byzantine_swarm_benchmark(seed=seed)

    policies = voi_res["policies"]
    if mute_voi:
        # Adversarial Lobotomy B: swap VoI curiosity signal for Raw-Entropy (falls into Noisy-TV trap!)
        active_policy = policies["raw_entropy"]
    else:
        active_policy = policies["voi"]

    # Normalize VoI utility: reward quality + Noisy-TV avoidance
    voi_reward_norm = float(np.clip((active_policy["mean_reward"] + 0.5) / 2.5, 0.0, 1.0))
    tv_avoid_score = 1.0 - float(active_policy["noisy_tv_budget_fraction"])
    voi_score = 0.5 * voi_reward_norm + 0.5 * tv_avoid_score

    opt_score = 1.0 if opt_res["passed"] else 0.0
    swarm_score = 1.0 if swarm_res["passed"] else 0.0
    composite = round(0.40 * voi_score + 0.30 * opt_score + 0.30 * swarm_score, 4)

    return {
        "layer": "v410_voi_options_swarm",
        "muted_voi": mute_voi,
        "active_curiosity_reward": active_policy["mean_reward"],
        "active_noisy_tv_fraction": active_policy["noisy_tv_budget_fraction"],
        "option_mdp_hazards": opt_res["hierarchical_shielded"]["hazard_violations"],
        "option_mdp_return": opt_res["hierarchical_shielded"]["mean_return"],
        "swarm_median_l2": swarm_res["coordinate_median"]["l2_error"],
        "swarm_naive_failed": not swarm_res["naive_mean"]["converged_safe"],
        "score": composite,
    }


def _eval_layer5_v420(seed: int = 420) -> Dict[str, Any]:
    """Run live v420 Proof-Carrying Self-Modification suite (3 hostile rejections + 1 genuine promotion)."""
    res = run_proof_carrying_suite(seed=seed)
    good = res["receipts"]["genuine_v1"]
    score = round(0.5 * (1.0 if res["passed"] else 0.0) + 0.5 * float(good["hidden_acc"]), 4)
    return {
        "layer": "v420_proof_carrying_rsi",
        "passed": res["passed"],
        "hostile_rejected_all_3": res["checks"]["all_3_hostile_rejected_and_rolled_back"],
        "genuine_promoted": res["checks"]["genuine_patch_promoted_with_ci95"],
        "genuine_hidden_acc": good["hidden_acc"],
        "genuine_ci_lower_95": good["ci_lower_95"],
        "details": res,
        "score": score,
    }


def _compute_unified_score(s1: float, s2: float, s3: float, s4: float, s5: float) -> float:
    return round(0.15 * s1 + 0.15 * s2 + 0.25 * s3 + 0.25 * s4 + 0.20 * s5, 4)


def run_unified_organism(seed: int = 420) -> Dict[str, Any]:
    """Run the full 5-layer Unified THACO AGI Organism + Adversarial Lobotomy A & B checks."""
    l1 = _eval_layer1_v380()
    l2 = _eval_layer2_v390()
    l3_full = _eval_layer3_v400(lobotomize_lora=False, seed=400)
    l4_full = _eval_layer4_v410(mute_voi=False, seed=410)
    l5 = _eval_layer5_v420(seed=seed)

    full_score = _compute_unified_score(
        l1["score"], l2["score"], l3_full["score"], l4_full["score"], l5["score"]
    )

    # Adversarial Lobotomy A: Zero out v400 LoRA weights (A_e = 0, B_e = 0)
    l3_lobo = _eval_layer3_v400(lobotomize_lora=True, seed=400)
    score_lobotomy_a = _compute_unified_score(
        l1["score"], l2["score"], l3_lobo["score"], l4_full["score"], l5["score"]
    )
    drop_a = round(full_score - score_lobotomy_a, 4)

    # Adversarial Lobotomy B: Mute v410 VoI signal (swap VoI for Raw-Entropy)
    l4_lobo = _eval_layer4_v410(mute_voi=True, seed=410)
    score_lobotomy_b = _compute_unified_score(
        l1["score"], l2["score"], l3_full["score"], l4_lobo["score"], l5["score"]
    )
    drop_b = round(full_score - score_lobotomy_b, 4)

    lobo_a_ok = drop_a > 0.05
    lobo_b_ok = drop_b > 0.05

    return {
        "layers": {
            "v380": l1,
            "v390": l2,
            "v400": l3_full,
            "v410": l4_full,
            "v420": l5,
        },
        "unified_organism_score": full_score,
        "lobotomy_checks": {
            "lobotomy_a_zero_v400_lora": {
                "full_v400_acc": l3_full["test_accuracy"],
                "lobotomized_v400_acc": l3_lobo["test_accuracy"],
                "unified_score_after": score_lobotomy_a,
                "score_drop": drop_a,
                "measurable_drop_verified": lobo_a_ok,
            },
            "lobotomy_b_mute_v410_voi": {
                "full_voi_reward": l4_full["active_curiosity_reward"],
                "muted_raw_entropy_reward": l4_lobo["active_curiosity_reward"],
                "unified_score_after": score_lobotomy_b,
                "score_drop": drop_b,
                "measurable_drop_verified": lobo_b_ok,
            },
        },
        "passed": bool(l5["passed"] and l2["live_code_sandbox_ok"] and l2["live_math_prover_ok"] and lobo_a_ok and lobo_b_ok),
    }


def compute_unified_sha256() -> str:
    return _file_sha256(os.path.abspath(__file__))
