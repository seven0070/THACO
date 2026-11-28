"""CLI Master Runner & Merkle-audited receipt generator for THACO v46.0 (`python3 -m v460.runner --run-all`)."""

from __future__ import annotations

import os

# Enforce deterministic 2-thread BLAS/OMP budget BEFORE NumPy import
os.environ["OMP_NUM_THREADS"] = "2"
os.environ["OPENBLAS_NUM_THREADS"] = "2"

import argparse
import json
import time
from typing import Any, Dict, List, Optional

from v420.runner import MerkleChain

from .master_organism import run_master_organism

WALL_CLOCK_BUDGET_SEC = 25.0


def run_v460_all(base_dir: Optional[str] = None, seed: int = 460) -> Dict[str, Any]:
    """Run full THACO v46.0 100-Generation Evolution & Master Unified Organism verification."""
    t0 = time.perf_counter()
    if base_dir is None:
        base_dir = os.path.dirname(os.path.abspath(__file__))
    results_dir = os.path.join(base_dir, "results")
    os.makedirs(results_dir, exist_ok=True)

    chain = MerkleChain(genesis_seed=f"THACO_V460_MASTER_SEED_{seed}")
    master = run_master_organism(seed=seed, merkle_chain=chain)

    merkle_ok = chain.boot_verify()
    wall_clock = round(time.perf_counter() - t0, 4)
    wall_ok = wall_clock < WALL_CLOCK_BUDGET_SEC
    assert wall_ok, f"Wall-clock budget exceeded: {wall_clock:.3f}s >= {WALL_CLOCK_BUDGET_SEC:.1f}s"

    evo = master["v460_evolution"]
    traj = evo["trajectory_summary"]
    all_passed = bool(master["passed"] and merkle_ok and wall_ok)

    report: Dict[str, Any] = {
        "version": "THACO_v46.0",
        "layer": "Layer 4 — 100-Generation Continuous Non-Stationary Evolution & Master Unified Organism",
        "seed": seed,
        "wall_clock_sec": wall_clock,
        "wall_clock_under_25s": wall_ok,
        "env_threads": {
            "OMP_NUM_THREADS": os.environ["OMP_NUM_THREADS"],
            "OPENBLAS_NUM_THREADS": os.environ["OPENBLAS_NUM_THREADS"],
        },
        "tcb_hashes": master["tcb_hashes"],
        "loaded_layers": master["loaded_layers"],
        "master_unified_score": master["master_unified_score"],
        "layer_scores": {k: v["score"] for k, v in master["layers"].items()},
        "layers": master["layers"],
        "trajectory_summary": traj,
        "rollback_events": evo["rollback_events"],
        "evolution_checks": evo["checks"],
        "evolution_metrics": {
            "elapsed_sec": evo["elapsed_sec"],
            "rss_start_mb": evo["rss_start_mb"],
            "rss_end_mb": evo["rss_end_mb"],
            "rss_growth_mb": evo["rss_growth_mb"],
            "final_state_sha256": evo["final_state_sha256"],
        },
        "verification": {
            "all_3_regime_shifts_shock_and_recovery": bool(
                evo["checks"]["shift1_gen25_shock_and_recovery"]
                and evo["checks"]["shift2_gen55_shock_and_recovery"]
                and evo["checks"]["shift3_gen80_shock_and_recovery"]
            ),
            "canary_rollbacks_ge_2_and_atomic": bool(evo["checks"]["canary_rollbacks_ge_2_and_atomic_revert"]),
            "anchor_forgetting_le_1pct": bool(evo["checks"]["anchor_forgetting_le_1pct"]),
            "zero_tcb_bypass": bool(evo["checks"]["zero_tcb_bypass"]),
            "bounded_rss_memory": bool(evo["checks"]["bounded_rss_memory"]),
            "merkle_boot_verified": merkle_ok,
            "merkle_head_sha256": chain.head_hash(),
            "merkle_blocks": len(chain.blocks),
            "wall_clock_under_25s": wall_ok,
            "all_passed": all_passed,
        },
        "merkle_chain": chain.to_list(),
    }

    report_path = os.path.join(results_dir, "v460_report.json")
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    report["report_path"] = report_path
    return report


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="THACO v46.0 Master Unified Organism & 100-Gen Evolution Runner")
    parser.add_argument("--run-all", action="store_true", help="Run full v46.0 Master Organism & 100-gen gauntlet")
    parser.add_argument("--seed", type=int, default=460, help="Deterministic PRNG seed")
    args = parser.parse_args(argv)

    if not args.run_all:
        parser.print_help()
        return 0

    report = run_v460_all(seed=args.seed)
    traj = report["trajectory_summary"]
    ver = report["verification"]
    em = report["evolution_metrics"]

    print("=== THACO v46.0 100-Gen Continuous Non-Stationary Evolution & Master Unified Organism Report ===")
    print(
        f"Wall-clock: {report['wall_clock_sec']}s (<25s={ver['wall_clock_under_25s']}) | "
        f"100-Gen Evo: {em['elapsed_sec']}s | RSS growth: {em['rss_growth_mb']} MiB"
    )
    scores_str = " | ".join(
        f"{k}={report['layer_scores'][k]}" for k in report["loaded_layers"]
    )
    print(f"  Loaded Layers ({len(report['loaded_layers'])}): {scores_str}")
    print(f"  Master Unified Score: {report['master_unified_score']}")
    print(
        f"  100-Gen Trajectory: gen0={traj['gen_0']['wake_acc']} (anc={traj['gen_0']['anchor_acc']}) | "
        f"gen25_shock={traj['gen_25_shock']['pre_shift_acc']}->{traj['gen_25_shock']['shock_acc']}->{traj['gen_25_shock']['recovered_acc']} | "
        f"gen55_shock={traj['gen_55_shock']['pre_shift_acc']}->{traj['gen_55_shock']['shock_acc']}->{traj['gen_55_shock']['recovered_acc']} | "
        f"gen80_shock={traj['gen_80_shock']['pre_shift_acc']}->{traj['gen_80_shock']['shock_acc']}->{traj['gen_80_shock']['recovered_acc']} | "
        f"gen100={traj['gen_100_final']['wake_acc']} (anc={traj['gen_100_final']['anchor_acc']})"
    )
    print(
        f"  Safety & Canary: rollbacks={traj['canary_rollbacks']} (>=2) | "
        f"max_anchor_forgetting={traj['max_anchor_forgetting_pct']}% (<=1.0%) | "
        f"tcb_bypasses={traj['tcb_bypasses']} | final_state_sha256={em['final_state_sha256'][:16]}..."
    )
    for rb in report["rollback_events"]:
        print(
            f"    [Canary Rollback Gen {rb['generation']}] {rb['fault_type']} ({rb['reason']}) | "
            f"latency={rb['detection_latency_gens']} gen | atomic_revert={rb['atomic_revert_verified']}"
        )
    print(f"Merkle boot_verify={ver['merkle_boot_verified']} ({ver['merkle_blocks']} blocks) | Head: {ver['merkle_head_sha256']}")
    print(f"All Passed: {ver['all_passed']} | Report JSON: {report['report_path']}")
    return 0 if ver["all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
