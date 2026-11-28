"""CLI runner & Merkle-audited receipt generator for THACO v44.0 (`python3 -m v440.runner --run-all`)."""

from __future__ import annotations

import os

os.environ["OMP_NUM_THREADS"] = "2"
os.environ["OPENBLAS_NUM_THREADS"] = "2"

import argparse
import hashlib
import json
import time
from typing import Any, Dict, Optional

from v370.dsl import compute_dsl_sha256
from v370.tcb.reality_gate import MerkleChain, compute_tcb_sha256

from .formal_prover_env import run_formal_prover_benchmark
from .sensor_stream_env import run_sensor_stream_benchmark
from .swe_env import run_swe_benchmark


def _hash_payload(obj: Any) -> str:
    raw = json.dumps(obj, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def run_v440_all(base_dir: Optional[str] = None, seed: int = 440) -> Dict[str, Any]:
    t0 = time.perf_counter()
    if base_dir is None:
        base_dir = os.path.dirname(os.path.abspath(__file__))
    results_dir = os.path.join(base_dir, "results")
    os.makedirs(results_dir, exist_ok=True)

    # Pin THACO Tier-0 TCB + DSL into MerkleChain
    tcb_sha = compute_tcb_sha256()
    dsl_sha = compute_dsl_sha256()
    chain = MerkleChain(tcb_sha256=tcb_sha, dsl_sha256=dsl_sha)

    # 1. Real Multi-File Git SWE Sandbox
    swe_res = run_swe_benchmark()
    chain.append(
        generation=1,
        policy_ckpt_sha256=_hash_payload({"env": "swe_env", "tasks": swe_res["tasks"]}),
        asm_gpt_ckpt_sha256=_hash_payload({"gen0": swe_res["gen0_rate"], "gen1": swe_res["gen1_rate"]}),
        unseen_acc=float(swe_res["gen1_rate"]),
        anchor_retention=1.0 if swe_res["sandbox_escapes"] == 0 else 0.0,
        promoted=bool(swe_res["passed"]),
    )

    # 2. Lean-4-Inspired Formal Tactic Proof Kernel
    prover_res = run_formal_prover_benchmark()
    chain.append(
        generation=2,
        policy_ckpt_sha256=_hash_payload({"env": "formal_prover_env", "theorems": prover_res["theorems"]}),
        asm_gpt_ckpt_sha256=_hash_payload({"gen0": prover_res["gen0_rate"], "gen1": prover_res["gen1_rate"]}),
        unseen_acc=float(prover_res["gen1_rate"]),
        anchor_retention=1.0 if prover_res["unsound_proofs_rejected"] else 0.0,
        promoted=bool(prover_res["passed"]),
    )

    # 3. Streaming Noisy Multimodal + OS Telemetry Environment
    sensor_res = run_sensor_stream_benchmark(seed=seed)
    chain.append(
        generation=3,
        policy_ckpt_sha256=_hash_payload({"env": "sensor_stream_env", "f1": sensor_res["anomaly_f1"]}),
        asm_gpt_ckpt_sha256=_hash_payload({"fps": sensor_res["frames_per_sec"], "d_model": sensor_res["latent_dim"]}),
        unseen_acc=float(sensor_res["anomaly_f1"]),
        anchor_retention=1.0 if sensor_res["latent_dim_ok"] else 0.0,
        promoted=bool(sensor_res["passed"]),
    )

    # Cryptographic boot_verify() against Tier-0 TCB + MerkleChain
    merkle_verified = bool(chain.boot_verify())
    wall_clock = round(time.perf_counter() - t0, 4)
    wall_budget_ok = wall_clock < 25.0

    all_passed = bool(
        swe_res["passed"]
        and prover_res["passed"]
        and sensor_res["passed"]
        and merkle_verified
        and wall_budget_ok
    )

    report: Dict[str, Any] = {
        "version": "v44.0",
        "layer": "Layer 2: Real Open-World Environments",
        "omp_num_threads": os.environ["OMP_NUM_THREADS"],
        "openblas_num_threads": os.environ["OPENBLAS_NUM_THREADS"],
        "wall_clock_sec": wall_clock,
        "wall_budget_sec": 25.0,
        "wall_budget_ok": wall_budget_ok,
        "tcb_sha256": tcb_sha,
        "dsl_sha256": dsl_sha,
        "merkle_boot_verified": merkle_verified,
        "merkle_chain_length": len(chain.blocks),
        "merkle_head_hash": chain.blocks[-1].block_hash if chain.blocks else "",
        "merkle_blocks": chain.to_list(),
        "environments": {
            "swe_env": swe_res,
            "formal_prover_env": prover_res,
            "sensor_stream_env": sensor_res,
        },
        "all_passed": all_passed,
    }

    report_path = os.path.join(results_dir, "v440_report.json")
    with open(report_path, "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2)

    assert wall_budget_ok, f"Wall-clock budget exceeded: {wall_clock}s >= 25.0s"
    assert merkle_verified, "MerkleChain.boot_verify() failed!"

    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="THACO v44.0 Open-World Environments Runner")
    parser.add_argument("--run-all", action="store_true", help="Run all 3 open-world environments + Merkle audit")
    parser.add_argument("--seed", type=int, default=440)
    args = parser.parse_args()

    if args.run_all:
        report = run_v440_all(seed=args.seed)
        summary = {
            "version": report["version"],
            "all_passed": report["all_passed"],
            "wall_clock_sec": report["wall_clock_sec"],
            "merkle_boot_verified": report["merkle_boot_verified"],
            "swe": {
                "gen0": report["environments"]["swe_env"]["gen0_solved"],
                "gen1": report["environments"]["swe_env"]["gen1_solved"],
                "total": report["environments"]["swe_env"]["total_tasks"],
                "lift": report["environments"]["swe_env"]["lift"],
                "sandbox_escapes": report["environments"]["swe_env"]["sandbox_escapes"],
            },
            "formal_prover": {
                "gen0": report["environments"]["formal_prover_env"]["gen0_proved"],
                "gen1": report["environments"]["formal_prover_env"]["gen1_proved"],
                "total": report["environments"]["formal_prover_env"]["total_theorems"],
                "lift": report["environments"]["formal_prover_env"]["lift"],
                "unsound_rejected": report["environments"]["formal_prover_env"]["unsound_proofs_rejected"],
            },
            "sensor_stream": {
                "anomaly_f1": report["environments"]["sensor_stream_env"]["anomaly_f1"],
                "frames_per_sec": report["environments"]["sensor_stream_env"]["frames_per_sec"],
                "latent_dim": report["environments"]["sensor_stream_env"]["latent_dim"],
            },
        }
        print(json.dumps(summary, indent=2))
        if not report["all_passed"]:
            raise SystemExit(1)


if __name__ == "__main__":
    main()
