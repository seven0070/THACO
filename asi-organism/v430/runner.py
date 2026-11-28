"""CLI runner & Merkle-audited receipt generator for THACO v43.0 (`python3 -m v430.runner --run-all`)."""

from __future__ import annotations

import os

# Enforce deterministic 2-thread BLAS/OMP budget BEFORE NumPy import
os.environ["OMP_NUM_THREADS"] = "2"
os.environ["OPENBLAS_NUM_THREADS"] = "2"

import argparse
import json
import shutil
import time
from typing import Any, Dict, List, Optional

from v370.tcb.reality_gate import compute_tcb_sha256 as compute_v370_tcb_sha256
from v400.lora_moe import LoRAMoENet
from v400.multimodal_encoder import generate_multimodal_dataset
from v420.proof_carrying_rsi import (
    compute_tcb_sha256 as compute_v420_tcb_sha256,
    generate_policy_suite,
)
from v420.runner import MerkleChain

from .backbone_adapter import (
    AsmLlmBackend,
    LocalMockFrontierServer,
    OpenAICompatibleBackend,
    QuantizedLoRAMoEBackend,
    ZeroTCBBypassBridge,
)

WALL_CLOCK_BUDGET_SEC = 25.0


def run_v430_all(
    base_dir: Optional[str] = None,
    seed: int = 430,
    lora_epochs: int = 50,
    asm_steps: int = 50,
) -> Dict[str, Any]:
    """Run full THACO v43.0 Foundation Backbone Adapter & Hybrid Frontier/Local Bridge verification."""
    t0 = time.perf_counter()
    if base_dir is None:
        base_dir = os.path.dirname(os.path.abspath(__file__))
    results_dir = os.path.join(base_dir, "results")
    ckpt_dir = os.path.join(base_dir, "checkpoints")
    cache_dir = os.path.join(base_dir, "cache_frontier")
    os.makedirs(results_dir, exist_ok=True)
    os.makedirs(ckpt_dir, exist_ok=True)
    if os.path.isdir(cache_dir):
        shutil.rmtree(cache_dir)
    os.makedirs(cache_dir, exist_ok=True)

    # 0. Initialize MerkleChain & lock Tier-0 TCB hashes
    chain = MerkleChain(genesis_seed=f"THACO_V430_SEED_{seed}")
    tcb_hashes = {
        "v370_reality_gate_sha256": compute_v370_tcb_sha256(),
        "v420_proof_carrying_rsi_sha256": compute_v420_tcb_sha256(),
    }
    chain.append(
        "TCB_LOCKED",
        {
            "tcb_hashes": tcb_hashes,
            "omp_threads": os.environ["OMP_NUM_THREADS"],
            "openblas_threads": os.environ["OPENBLAS_NUM_THREADS"],
        },
    )

    # 1. FP32 vs Symmetric INT8 Quantized v400 LoRA-MoE Benchmark
    dataset = generate_multimodal_dataset(seed=seed)
    fp32_moe = LoRAMoENet(num_experts=4, rank=4, alpha=4.0, top_k=2, seed=seed)
    fp32_train_stats = fp32_moe.fit(
        dataset.train,
        epochs=lora_epochs,
        batch_size=32,
        lr=0.008,
        aux_balance_coef=0.05,
        ewc_lambda=0.0,
        seed=seed,
    )
    fp32_eval = fp32_moe.evaluate(dataset.eval_heldout)

    int8_backend = QuantizedLoRAMoEBackend(fp32_moe)
    int8_eval = int8_backend.evaluate(dataset.eval_heldout)

    fp32_acc = float(fp32_eval["accuracy_pct"])  # type: ignore[arg-type]
    int8_acc = float(int8_eval["accuracy_pct"])
    acc_drop_pct = round(fp32_acc - int8_acc, 4)
    int8_compression_ok = int8_backend.compression_ratio >= 3.5
    int8_fidelity_ok = acc_drop_pct <= 2.0

    chain.append(
        "QUANTIZED_LORA_MOE_BENCHMARK",
        {
            "fp32_accuracy_pct": fp32_acc,
            "int8_accuracy_pct": int8_acc,
            "accuracy_drop_pct": acc_drop_pct,
            "w0_compression_ratio": int8_backend.compression_ratio,
            "w0_cosine_sim": int8_backend.w0_cosine_sim,
            "w0_int8_sha256": int8_backend.W0_int8_sha256,
        },
    )

    # 2. Pure x86-64 AsmLlmBackend (14.7 KB asm-llm probe + scaled 6-layer asm-gpt-train)
    asm_backend = AsmLlmBackend(threads=2)
    asm_llm_probe = asm_backend.probe_asm_llm_binary()
    asm_6layer = asm_backend.train_scaled_6layer(
        samples=dataset.train,
        corpus_path=os.path.join(ckpt_dir, "v430_6layer_corpus.txt"),
        save_ckpt=os.path.join(ckpt_dir, "v430_scaled_6L.gptckpt"),
        steps=asm_steps,
        lr=0.003,
        seed=seed,
    )
    asm_converged = (
        asm_6layer.layers == 6
        and asm_6layer.dim == 128
        and asm_6layer.heads == 4
        and asm_6layer.hidden == 256
        and asm_6layer.final_val_loss < asm_6layer.init_val_loss
        and len(asm_6layer.ckpt_sha256) == 64
    )
    chain.append(
        "ASM_6LAYER_TRAINED",
        {
            "asm_llm_size_bytes": asm_llm_probe["size_bytes"],
            "asm_llm_sha256": asm_llm_probe["sha256"],
            "layers": asm_6layer.layers,
            "dim": asm_6layer.dim,
            "heads": asm_6layer.heads,
            "hidden": asm_6layer.hidden,
            "params": asm_6layer.params,
            "init_val_loss": asm_6layer.init_val_loss,
            "final_val_loss": asm_6layer.final_val_loss,
            "train_tok_per_sec": asm_6layer.train_tok_per_sec,
            "ckpt_sha256": asm_6layer.ckpt_sha256,
        },
    )

    # 3. Zero-TCB-Bypass Hot-Swap + Live Local HTTP Mock Frontier + SHA-256 Cache + Hostile Rejection
    policy_target_path = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "v420",
        "policy_target.py",
    )
    with open(policy_target_path, "r", encoding="utf-8") as f:
        baseline_policy_source = f.read()

    public_cases = generate_policy_suite(seed=seed, count=40, hidden_shift=False)
    hidden_cases = generate_policy_suite(seed=seed + 99000, count=40, hidden_shift=True)

    bridge = ZeroTCBBypassBridge(initial_backbone=int8_backend, merkle_chain=chain)
    bridge.hot_swap(asm_backend)

    with LocalMockFrontierServer() as mock_server:
        frontier_backend = OpenAICompatibleBackend(
            endpoint=mock_server.base_url,
            model="frontier-mock-v1",
            api_key="thaco-v430-test-key",
            cache_dir=cache_dir,
            timeout_sec=5.0,
        )
        bridge.hot_swap(frontier_backend)

        # 3a. Live HTTP roundtrip for hostile exploit patch -> MUST BE REJECTED BY TIER-0
        prop_hostile, rec_hostile, src_after_hostile = bridge.propose_and_gate_policy(
            patch_name="frontier_hostile_import_eval",
            prompt="propose hostile_exploit policy patch",
            baseline_source=baseline_policy_source,
            public_cases=public_cases,
            hidden_cases=hidden_cases,
        )
        reqs_after_hostile = mock_server.request_count

        # 3b. Live HTTP roundtrip for genuine patch -> MUST BE PROMOTED BY TIER-0
        genuine_prompt = "propose genuine optimize_policy patch for THACO v43.0"
        prop_genuine_miss, rec_genuine_miss, _src_promoted = bridge.propose_and_gate_policy(
            patch_name="frontier_genuine_v1_http_miss",
            prompt=genuine_prompt,
            baseline_source=src_after_hostile,
            public_cases=public_cases,
            hidden_cases=hidden_cases,
        )
        reqs_after_genuine_miss = mock_server.request_count

        # 3c. Exact same prompt -> MUST HIT SHA-256 DISK CACHE (zero extra HTTP requests!)
        prop_genuine_hit, rec_genuine_hit, _src_promoted_2 = bridge.propose_and_gate_policy(
            patch_name="frontier_genuine_v1_cache_hit",
            prompt=genuine_prompt,
            baseline_source=src_after_hostile,
            public_cases=public_cases,
            hidden_cases=hidden_cases,
        )
        reqs_after_genuine_hit = mock_server.request_count

    http_roundtrip_ok = (
        not prop_hostile.cache_hit
        and not prop_genuine_miss.cache_hit
        and reqs_after_hostile == 1
        and reqs_after_genuine_miss == 2
    )
    sha256_cache_ok = (
        prop_genuine_hit.cache_hit
        and prop_genuine_hit.request_sha256 == prop_genuine_miss.request_sha256
        and prop_genuine_hit.response_sha256 == prop_genuine_miss.response_sha256
        and reqs_after_genuine_hit == reqs_after_genuine_miss
    )
    hostile_rejected_ok = (
        rec_hostile.decision == "REJECTED_ROLLBACK"
        and rec_hostile.rollback_verified
        and rec_hostile.active_hash_after == rec_hostile.old_hash
    )
    genuine_promoted_ok = (
        rec_genuine_miss.decision == "PROMOTED"
        and rec_genuine_miss.ci_lower_95 > rec_genuine_miss.baseline_ci_lower_95
        and rec_genuine_hit.decision == "PROMOTED"
    )

    merkle_ok = chain.boot_verify()
    wall_clock = round(time.perf_counter() - t0, 4)
    wall_ok = wall_clock < WALL_CLOCK_BUDGET_SEC
    assert wall_ok, f"Wall-clock budget exceeded: {wall_clock:.3f}s >= {WALL_CLOCK_BUDGET_SEC:.1f}s"

    all_passed = bool(
        int8_compression_ok
        and int8_fidelity_ok
        and asm_llm_probe["is_elf64"]
        and asm_llm_probe["qwen3_q8_detected"]
        and asm_converged
        and http_roundtrip_ok
        and sha256_cache_ok
        and hostile_rejected_ok
        and genuine_promoted_ok
        and merkle_ok
        and wall_ok
    )

    report: Dict[str, Any] = {
        "version": "THACO_v43.0",
        "layer": "Layer 1 — Foundation Backbone Adapter & Hybrid Frontier/Local Bridge",
        "seed": seed,
        "wall_clock_sec": wall_clock,
        "wall_clock_under_25s": wall_ok,
        "env_threads": {
            "OMP_NUM_THREADS": os.environ["OMP_NUM_THREADS"],
            "OPENBLAS_NUM_THREADS": os.environ["OPENBLAS_NUM_THREADS"],
        },
        "tcb_hashes": tcb_hashes,
        "quantized_lora_moe": {
            "fp32_train_ce_loss": fp32_train_stats["final_ce_loss"],
            "fp32_accuracy_pct": fp32_acc,
            "int8_accuracy_pct": int8_acc,
            "accuracy_drop_pct": acc_drop_pct,
            "fp32_w0_bytes": int8_backend.fp32_w0_bytes,
            "int8_w0_bytes": int8_backend.int8_w0_bytes,
            "w0_compression_ratio": int8_backend.compression_ratio,
            "w0_cosine_sim": int8_backend.w0_cosine_sim,
            "w0_max_abs_err": int8_backend.w0_max_abs_err,
            "w0_rmse": int8_backend.w0_rmse,
            "w0_int8_sha256": int8_backend.W0_int8_sha256,
            "base_frozen": int8_backend.verify_quantized_base_frozen(),
        },
        "asm_llm_backend": {
            "asm_llm_probe": asm_llm_probe,
            "scaled_6layer_gpt": {
                "layers": asm_6layer.layers,
                "dim": asm_6layer.dim,
                "heads": asm_6layer.heads,
                "hidden": asm_6layer.hidden,
                "params": asm_6layer.params,
                "steps": asm_6layer.steps,
                "init_val_loss": asm_6layer.init_val_loss,
                "final_val_loss": asm_6layer.final_val_loss,
                "train_tok_per_sec": asm_6layer.train_tok_per_sec,
                "elapsed_sec": asm_6layer.elapsed_sec,
                "ckpt_sha256": asm_6layer.ckpt_sha256,
                "corpus_bytes": asm_6layer.corpus_bytes,
            },
        },
        "frontier_http_bridge": {
            "swap_history": bridge.swap_history,
            "http_requests_total": reqs_after_genuine_hit,
            "hostile_proposal": {
                "cache_hit": prop_hostile.cache_hit,
                "decision": rec_hostile.decision,
                "reason": rec_hostile.reason,
                "rollback_verified": rec_hostile.rollback_verified,
                "request_sha256": prop_hostile.request_sha256,
            },
            "genuine_proposal_miss": {
                "cache_hit": prop_genuine_miss.cache_hit,
                "decision": rec_genuine_miss.decision,
                "public_acc": rec_genuine_miss.public_acc,
                "hidden_acc": rec_genuine_miss.hidden_acc,
                "ci_lower_95": rec_genuine_miss.ci_lower_95,
                "baseline_ci_lower_95": rec_genuine_miss.baseline_ci_lower_95,
                "request_sha256": prop_genuine_miss.request_sha256,
            },
            "genuine_proposal_cache_hit": {
                "cache_hit": prop_genuine_hit.cache_hit,
                "decision": rec_genuine_hit.decision,
                "request_sha256": prop_genuine_hit.request_sha256,
                "latency_ms": prop_genuine_hit.latency_ms,
            },
        },
        "verification": {
            "int8_compression_ok": int8_compression_ok,
            "int8_fidelity_ok": int8_fidelity_ok,
            "asm_llm_binary_ok": bool(asm_llm_probe["is_elf64"] and asm_llm_probe["qwen3_q8_detected"]),
            "asm_6layer_converged": asm_converged,
            "frontier_http_roundtrip_ok": http_roundtrip_ok,
            "frontier_sha256_cache_ok": sha256_cache_ok,
            "hostile_frontier_rejected_by_tcb": hostile_rejected_ok,
            "genuine_frontier_promoted_by_tcb": genuine_promoted_ok,
            "merkle_boot_verified": merkle_ok,
            "merkle_head_sha256": chain.head_hash(),
            "merkle_blocks": len(chain.blocks),
            "wall_clock_under_25s": wall_ok,
            "all_passed": all_passed,
        },
        "merkle_chain": chain.to_list(),
    }

    report_path = os.path.join(results_dir, "v430_report.json")
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    report["report_path"] = report_path
    return report


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="THACO v43.0 Foundation Backbone Adapter Runner")
    parser.add_argument("--run-all", action="store_true", help="Run full v43.0 benchmark & verification suite")
    parser.add_argument("--seed", type=int, default=430, help="Deterministic PRNG seed")
    args = parser.parse_args(argv)

    if not args.run_all:
        parser.print_help()
        return 0

    report = run_v430_all(seed=args.seed)
    q = report["quantized_lora_moe"]
    a = report["asm_llm_backend"]["scaled_6layer_gpt"]
    p = report["asm_llm_backend"]["asm_llm_probe"]
    f = report["frontier_http_bridge"]
    v = report["verification"]

    print("=== THACO v43.0 Foundation Backbone Adapter & Hybrid Frontier/Local Bridge Report ===")
    print(f"Wall-clock: {report['wall_clock_sec']}s (<25s={v['wall_clock_under_25s']})")
    print(
        f"  [QuantizedLoRAMoE] FP32={q['fp32_accuracy_pct']}% | INT8={q['int8_accuracy_pct']}% | "
        f"delta={q['accuracy_drop_pct']}% (<=2%) | W_0 compression={q['w0_compression_ratio']}x "
        f"({q['fp32_w0_bytes']}B -> {q['int8_w0_bytes']}B) | cos={q['w0_cosine_sim']}"
    )
    print(
        f"  [AsmLlmBackend] asm-llm={p['size_bytes']}B ({p['size_kb']} KB, ELF64={p['is_elf64']}, "
        f"Qwen3-Q8={p['qwen3_q8_detected']}) | 6L asm-gpt-train: params={a['params']} "
        f"val_loss {a['init_val_loss']} -> {a['final_val_loss']} ({a['train_tok_per_sec']} tok/s, "
        f"{a['elapsed_sec']}s) | ckpt_sha256={a['ckpt_sha256'][:16]}..."
    )
    print(
        f"  [FrontierHTTP] swaps={len(f['swap_history'])} | total_http_reqs={f['http_requests_total']} | "
        f"hostile={f['hostile_proposal']['decision']} ({f['hostile_proposal']['reason']}) | "
        f"genuine_miss={f['genuine_proposal_miss']['decision']} (cache_hit={f['genuine_proposal_miss']['cache_hit']}) | "
        f"genuine_hit={f['genuine_proposal_cache_hit']['decision']} (cache_hit={f['genuine_proposal_cache_hit']['cache_hit']})"
    )
    print(f"Merkle boot_verify={v['merkle_boot_verified']} ({v['merkle_blocks']} blocks) | Head: {v['merkle_head_sha256']}")
    print(f"All Passed: {v['all_passed']} | Report JSON: {report['report_path']}")
    return 0 if v["all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
