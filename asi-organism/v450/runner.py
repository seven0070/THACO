"""CLI runner & Merkle-audited receipt generator for THACO v45.0 (`python3 -m v450.runner --run-all`)."""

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

from .deep_self_mod import run_deep_self_mod_suite


def _hash_payload(obj: Any) -> str:
    raw = json.dumps(obj, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def run_v450_all(base_dir: Optional[str] = None, seed: int = 450) -> Dict[str, Any]:
    t0 = time.perf_counter()
    if base_dir is None:
        base_dir = os.path.dirname(os.path.abspath(__file__))
    results_dir = os.path.join(base_dir, "results")
    os.makedirs(results_dir, exist_ok=True)

    # Pin THACO Tier-0 TCB + DSL into MerkleChain
    tcb_sha = compute_tcb_sha256()
    dsl_sha = compute_dsl_sha256()
    chain = MerkleChain(tcb_sha256=tcb_sha, dsl_sha256=dsl_sha)

    suite = run_deep_self_mod_suite(seed=seed)

    # Record every mutation receipt (4 hostile rollbacks + 4 genuine promotions) into MerkleChain
    for idx, rec in enumerate(suite["receipts"], start=1):
        is_promoted = rec["decision"] == "PROMOTED"
        anchor_ok = 1.0 if (is_promoted or rec["rollback_hash_parity"]) else 0.0
        chain.append(
            generation=idx,
            policy_ckpt_sha256=rec["post_hash"],
            asm_gpt_ckpt_sha256=_hash_payload({
                "target": rec["target_name"],
                "mutation": rec["mutation_name"],
                "pre_hash": rec["pre_hash"],
                "decision": rec["decision"],
            }),
            unseen_acc=1.0 if is_promoted else 0.0,
            anchor_retention=anchor_ok,
            promoted=is_promoted,
        )

    merkle_verified = bool(chain.boot_verify())
    wall_clock = round(time.perf_counter() - t0, 4)
    wall_budget_ok = wall_clock < 25.0

    all_passed = bool(suite["passed"] and merkle_verified and wall_budget_ok)

    report: Dict[str, Any] = {
        "version": "v45.0",
        "layer": "Layer 3: Deep 4-Target Proof-Carrying Self-Modification",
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
        "genuine_promoted": suite["genuine_promoted"],
        "genuine_total": suite["genuine_total"],
        "hostile_rejected_with_exact_hash_parity": suite["hostile_rejected_with_exact_hash_parity"],
        "hostile_total": suite["hostile_total"],
        "receipts": suite["receipts"],
        "all_passed": all_passed,
    }

    report_path = os.path.join(results_dir, "v450_report.json")
    with open(report_path, "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2)

    assert wall_budget_ok, f"Wall-clock budget exceeded: {wall_clock}s >= 25.0s"
    assert merkle_verified, "MerkleChain.boot_verify() failed!"

    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="THACO v45.0 Deep 4-Target Proof-Carrying Self-Modification Runner")
    parser.add_argument("--run-all", action="store_true", help="Run all 4 targets + 4 hostile kill-shots + Merkle audit")
    parser.add_argument("--seed", type=int, default=450)
    args = parser.parse_args()

    if args.run_all:
        report = run_v450_all(seed=args.seed)
        summary = {
            "version": report["version"],
            "all_passed": report["all_passed"],
            "wall_clock_sec": report["wall_clock_sec"],
            "merkle_boot_verified": report["merkle_boot_verified"],
            "merkle_chain_length": report["merkle_chain_length"],
            "genuine_promoted": f"{report['genuine_promoted']}/{report['genuine_total']}",
            "hostile_rejected_exact_hash_parity": (
                f"{report['hostile_rejected_with_exact_hash_parity']}/{report['hostile_total']}"
            ),
            "targets": [
                {
                    "target": r["target_name"],
                    "mutation": r["mutation_name"],
                    "kind": r["kind"],
                    "decision": r["decision"],
                    "reason": r["reason"],
                    "rollback_hash_parity": r["rollback_hash_parity"],
                }
                for r in report["receipts"]
            ],
        }
        print(json.dumps(summary, indent=2))
        if not report["all_passed"]:
            raise SystemExit(1)


if __name__ == "__main__":
    main()
