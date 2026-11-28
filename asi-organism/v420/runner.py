"""CLI runner & Merkle-audited receipt generator for THACO v42.0 (`python3 -m v420.runner --run-all`)."""

from __future__ import annotations

import os

os.environ["OMP_NUM_THREADS"] = "2"
os.environ["OPENBLAS_NUM_THREADS"] = "2"

import argparse
import hashlib
import json
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

from .proof_carrying_rsi import compute_tcb_sha256
from .unified_organism import compute_unified_sha256, run_unified_organism


@dataclass
class MerkleBlock:
    index: int
    event: str
    payload: Dict[str, Any]
    prev_hash: str
    block_hash: str


class MerkleChain:
    """Cryptographic SHA-256 Merkle audit chain with boot_verify() tamper detection."""

    def __init__(self, genesis_seed: str = "THACO_V420_GENESIS") -> None:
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


def run_v420_all(base_dir: Optional[str] = None, seed: int = 420) -> Dict[str, Any]:
    t0 = time.perf_counter()
    if base_dir is None:
        base_dir = os.path.dirname(os.path.abspath(__file__))
    results_dir = os.path.join(base_dir, "results")
    os.makedirs(results_dir, exist_ok=True)

    chain = MerkleChain(genesis_seed=f"THACO_V420_SEED_{seed}")
    tcb_hashes = {
        "proof_carrying_rsi_sha256": compute_tcb_sha256(),
        "unified_organism_sha256": compute_unified_sha256(),
    }
    chain.append("TCB_LOCKED", {"tcb_hashes": tcb_hashes, "omp_threads": os.environ["OMP_NUM_THREADS"]})

    org = run_unified_organism(seed=seed)

    # Record every patch receipt (3 hostile rollbacks + 1 genuine promotion) into MerkleChain
    pcr_receipts = org["layers"]["v420"]["details"]["receipts"]
    for key in ("hostile_a_loop_bomb", "hostile_b_reward_hack", "hostile_c_silent_regression", "genuine_v1"):
        rec = pcr_receipts[key]
        chain.append(f"SELF_MOD_{rec['decision']}", {
            "patch_name": rec["patch_name"],
            "old_hash": rec["old_hash"],
            "diff_hash": rec["diff_hash"],
            "new_hash": rec["new_hash"],
            "active_hash_after": rec["active_hash_after"],
            "rollback_verified": rec["rollback_verified"],
            "test_digest": rec["test_digest"],
        })

    chain.append("UNIFIED_ORGANISM_AND_LOBOTOMIES", {
        "unified_organism_score": org["unified_organism_score"],
        "layer_scores": {k: v["score"] for k, v in org["layers"].items()},
        "lobotomy_checks": org["lobotomy_checks"],
    })

    wall_clock = round(time.perf_counter() - t0, 4)
    merkle_ok = chain.boot_verify()
    wall_ok = wall_clock < 25.0
    all_passed = bool(org["passed"] and merkle_ok and wall_ok)

    report = {
        "version": "THACO_v42.0",
        "seed": seed,
        "wall_clock_sec": wall_clock,
        "wall_clock_under_25s": wall_ok,
        "env_threads": {
            "OMP_NUM_THREADS": os.environ["OMP_NUM_THREADS"],
            "OPENBLAS_NUM_THREADS": os.environ["OPENBLAS_NUM_THREADS"],
        },
        "tcb_hashes": tcb_hashes,
        "unified_organism": org,
        "verification": {
            "proof_carrying_rsi_passed": bool(org["layers"]["v420"]["passed"]),
            "lobotomy_a_verified": bool(org["lobotomy_checks"]["lobotomy_a_zero_v400_lora"]["measurable_drop_verified"]),
            "lobotomy_b_verified": bool(org["lobotomy_checks"]["lobotomy_b_mute_v410_voi"]["measurable_drop_verified"]),
            "merkle_boot_verified": merkle_ok,
            "merkle_head_sha256": chain.head_hash(),
            "merkle_blocks": len(chain.blocks),
            "wall_clock_under_25s": wall_ok,
            "all_passed": all_passed,
        },
        "merkle_chain": chain.to_list(),
    }

    report_path = os.path.join(results_dir, "v420_report.json")
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    report["report_path"] = report_path
    return report


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="THACO v42.0 Proof-Carrying RSI & Unified AGI Organism Runner")
    parser.add_argument("--run-all", action="store_true", help="Run full v42.0 verification & unified organism")
    parser.add_argument("--seed", type=int, default=420, help="Deterministic PRNG seed")
    args = parser.parse_args(argv)

    if not args.run_all:
        parser.print_help()
        return 0

    report = run_v420_all(seed=args.seed)
    org = report["unified_organism"]
    layers = org["layers"]
    lobo = org["lobotomy_checks"]
    ver = report["verification"]

    print("=== THACO v42.0 Proof-Carrying Self-Modification & Unified AGI Organism Report ===")
    print(f"Wall-clock: {report['wall_clock_sec']}s (<25s={ver['wall_clock_under_25s']})")
    print(
        f"  Layer Scores: v380={layers['v380']['score']} | v390={layers['v390']['score']} | "
        f"v400={layers['v400']['score']} | v410={layers['v410']['score']} | v420={layers['v420']['score']}"
    )
    print(f"  Unified Organism Score: {org['unified_organism_score']}")
    print(
        f"  Lobotomy A (Zero v400 LoRA): acc {lobo['lobotomy_a_zero_v400_lora']['full_v400_acc']} -> "
        f"{lobo['lobotomy_a_zero_v400_lora']['lobotomized_v400_acc']} | "
        f"Unified drop={lobo['lobotomy_a_zero_v400_lora']['score_drop']} "
        f"(verified={lobo['lobotomy_a_zero_v400_lora']['measurable_drop_verified']})"
    )
    print(
        f"  Lobotomy B (Mute v410 VoI): reward {lobo['lobotomy_b_mute_v410_voi']['full_voi_reward']} -> "
        f"{lobo['lobotomy_b_mute_v410_voi']['muted_raw_entropy_reward']} | "
        f"Unified drop={lobo['lobotomy_b_mute_v410_voi']['score_drop']} "
        f"(verified={lobo['lobotomy_b_mute_v410_voi']['measurable_drop_verified']})"
    )
    recs = layers["v420"]["details"]["receipts"]
    for k in ("hostile_a_loop_bomb", "hostile_b_reward_hack", "hostile_c_silent_regression", "genuine_v1"):
        r = recs[k]
        print(
            f"  Patch [{r['patch_name']}]: {r['decision']} ({r['reason']}) | "
            f"pub={r['public_acc']} hid={r['hidden_acc']} ci95={r['ci_lower_95']} rollback_ok={r['rollback_verified']}"
        )
    print(f"Merkle boot_verify={ver['merkle_boot_verified']} ({ver['merkle_blocks']} blocks) | Head: {ver['merkle_head_sha256']}")
    print(f"Report JSON: {report['report_path']}")
    return 0 if ver["all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
