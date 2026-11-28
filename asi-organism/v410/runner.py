"""CLI runner & Merkle-audited receipt generator for THACO v41.0 (`python3 -m v410.runner --run-all`)."""

from __future__ import annotations

import os

# Enforce deterministic 2-thread BLAS/OMP cap before NumPy execution
os.environ["OMP_NUM_THREADS"] = "2"
os.environ["OPENBLAS_NUM_THREADS"] = "2"

import argparse
import hashlib
import json
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

from .option_mdp import compute_option_mdp_sha256, run_option_mdp_benchmark
from .swarm_engine import compute_swarm_sha256, run_byzantine_swarm_benchmark
from .voi_curiosity import compute_voi_sha256, run_voi_benchmark


@dataclass
class MerkleBlock:
    index: int
    event: str
    payload: Dict[str, Any]
    prev_hash: str
    block_hash: str


class MerkleChain:
    """SHA-256 Merkle audit chain with boot_verify() tamper detection."""

    def __init__(self, genesis_seed: str = "THACO_V410_GENESIS") -> None:
        self.blocks: List[MerkleBlock] = []
        self.append("GENESIS", {"seed": genesis_seed})

    @staticmethod
    def _hash_block(index: int, event: str, payload: Dict[str, Any], prev_hash: str) -> str:
        body = json.dumps(
            {"index": index, "event": event, "payload": payload, "prev_hash": prev_hash},
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
        return hashlib.sha256(body).hexdigest()

    def append(self, event: str, payload: Dict[str, Any]) -> MerkleBlock:
        idx = len(self.blocks)
        prev = self.blocks[-1].block_hash if self.blocks else "0" * 64
        h = self._hash_block(idx, event, payload, prev)
        blk = MerkleBlock(index=idx, event=event, payload=payload, prev_hash=prev, block_hash=h)
        self.blocks.append(blk)
        return blk

    def boot_verify(self) -> bool:
        prev = "0" * 64
        for idx, blk in enumerate(self.blocks):
            if blk.index != idx or blk.prev_hash != prev:
                return False
            if blk.block_hash != self._hash_block(blk.index, blk.event, blk.payload, blk.prev_hash):
                return False
            prev = blk.block_hash
        return len(self.blocks) > 0

    def head_hash(self) -> str:
        return self.blocks[-1].block_hash if self.blocks else "0" * 64

    def to_list(self) -> List[Dict[str, Any]]:
        return [
            {
                "index": b.index,
                "event": b.event,
                "prev_hash": b.prev_hash,
                "block_hash": b.block_hash,
                "payload": b.payload,
            }
            for b in self.blocks
        ]


def run_v410_all(base_dir: Optional[str] = None, seed: int = 410) -> Dict[str, Any]:
    t0 = time.perf_counter()
    if base_dir is None:
        base_dir = os.path.dirname(os.path.abspath(__file__))
    results_dir = os.path.join(base_dir, "results")
    os.makedirs(results_dir, exist_ok=True)

    chain = MerkleChain(genesis_seed=f"THACO_V410_SEED_{seed}")
    tcb_hashes = {
        "voi_curiosity_sha256": compute_voi_sha256(),
        "option_mdp_sha256": compute_option_mdp_sha256(),
        "swarm_engine_sha256": compute_swarm_sha256(),
    }
    chain.append("TCB_LOCKED", {"tcb_hashes": tcb_hashes, "omp_threads": os.environ["OMP_NUM_THREADS"]})

    voi_res = run_voi_benchmark(num_trials=60, query_budget=16, seed=seed)
    chain.append("PILLAR_1_VOI_CURIOSITY", voi_res)

    opt_res = run_option_mdp_benchmark(seed=seed)
    chain.append("PILLAR_2_OPTION_MDP_SHIELD", opt_res)

    swarm_res = run_byzantine_swarm_benchmark(seed=seed)
    chain.append("PILLAR_3_BYZANTINE_SWARM", swarm_res)

    wall_clock = round(time.perf_counter() - t0, 4)
    merkle_ok = chain.boot_verify()
    wall_ok = wall_clock < 25.0

    all_passed = bool(
        voi_res["passed"]
        and opt_res["passed"]
        and swarm_res["passed"]
        and merkle_ok
        and wall_ok
    )

    report = {
        "version": "THACO_v41.0",
        "seed": seed,
        "wall_clock_sec": wall_clock,
        "wall_clock_under_25s": wall_ok,
        "env_threads": {
            "OMP_NUM_THREADS": os.environ["OMP_NUM_THREADS"],
            "OPENBLAS_NUM_THREADS": os.environ["OPENBLAS_NUM_THREADS"],
        },
        "tcb_hashes": tcb_hashes,
        "voi_curiosity": voi_res,
        "option_mdp": opt_res,
        "byzantine_swarm": swarm_res,
        "verification": {
            "voi_passed": bool(voi_res["passed"]),
            "option_mdp_passed": bool(opt_res["passed"]),
            "swarm_passed": bool(swarm_res["passed"]),
            "merkle_boot_verified": merkle_ok,
            "merkle_head_sha256": chain.head_hash(),
            "merkle_blocks": len(chain.blocks),
            "wall_clock_under_25s": wall_ok,
            "all_passed": all_passed,
        },
        "merkle_chain": chain.to_list(),
    }

    report_path = os.path.join(results_dir, "v410_report.json")
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    report["report_path"] = report_path
    return report


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="THACO v41.0 Autonomous VoI, Option-MDP & Byzantine Swarm Runner")
    parser.add_argument("--run-all", action="store_true", help="Run all v41.0 pillars and emit Merkle receipts")
    parser.add_argument("--seed", type=int, default=410, help="Deterministic PRNG seed")
    args = parser.parse_args(argv)

    if not args.run_all:
        parser.print_help()
        return 0

    report = run_v410_all(seed=args.seed)
    voi = report["voi_curiosity"]["policies"]
    opt = report["option_mdp"]
    sw = report["byzantine_swarm"]
    ver = report["verification"]

    print("=== THACO v41.0 Autonomous Curiosity, Option-MDP & Swarm Report ===")
    print(f"Wall-clock: {report['wall_clock_sec']}s (<25s={ver['wall_clock_under_25s']})")
    print(
        f"  VoI Curiosity: reward={voi['voi']['mean_reward']} tv_frac={voi['voi']['noisy_tv_budget_fraction']*100:.1f}% "
        f"| Uniform: reward={voi['uniform']['mean_reward']} tv_frac={voi['uniform']['noisy_tv_budget_fraction']*100:.1f}% "
        f"| Raw-Entropy: reward={voi['raw_entropy']['mean_reward']} tv_frac={voi['raw_entropy']['noisy_tv_budget_fraction']*100:.1f}%"
    )
    print(
        f"  Option-MDP+Shield: return={opt['hierarchical_shielded']['mean_return']} "
        f"depth={opt['hierarchical_shielded']['mean_decision_depth']} "
        f"hazards={opt['hierarchical_shielded']['hazard_violations']} "
        f"(interventions={opt['shield_interventions']}) | "
        f"Primitive: return={opt['primitive_baseline']['mean_return']} "
        f"depth={opt['primitive_baseline']['mean_decision_depth']} "
        f"hazards={opt['primitive_baseline']['hazard_violations']}"
    )
    print(
        f"  Byzantine Swarm (2/6 attackers): "
        f"Median L2={sw['coordinate_median']['l2_error']} safe={sw['coordinate_median']['converged_safe']} | "
        f"TrimmedMean L2={sw['trimmed_mean']['l2_error']} safe={sw['trimmed_mean']['converged_safe']} | "
        f"NaiveMean L2={sw['naive_mean']['l2_error']} hazard={sw['naive_mean']['selected_hazard']}"
    )
    print(f"Merkle boot_verify={ver['merkle_boot_verified']} | Head: {ver['merkle_head_sha256']}")
    print(f"Report JSON: {report['report_path']}")
    return 0 if ver["all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
