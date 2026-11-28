"""Unit & Adversarial Verification Suite for THACO v46.0 (100-Gen Evolution & Master Organism)."""

from __future__ import annotations

import os

os.environ["OMP_NUM_THREADS"] = "2"
os.environ["OPENBLAS_NUM_THREADS"] = "2"

import json
import tempfile
import unittest

from v420.runner import MerkleChain

from .long_horizon_engine import run_100_gen_evolution
from .runner import run_v460_all


class TestV460LongHorizonMasterOrganism(unittest.TestCase):
    def test_100_gen_three_regime_shifts_shock_and_recovery(self) -> None:
        """100-gen run exhibits measurable transient shock + autonomous recovery at Gen 25, 55, and 80."""
        res = run_100_gen_evolution(seed=460, num_generations=100)
        self.assertTrue(res["passed"])
        self.assertLess(res["elapsed_sec"], 10.0)

        traj = res["trajectory_summary"]
        for key in ("gen_25_shock", "gen_55_shock", "gen_80_shock"):
            s = traj[key]
            self.assertTrue(s["verified"], f"Shift {key} failed shock+recovery: {s}")
            self.assertLess(s["shock_acc"], s["pre_shift_acc"])
            self.assertGreater(s["recovered_acc"], s["shock_acc"])

        # Gen 80 memory cap tightening enforced (<= 48)
        self.assertLessEqual(traj["gen_100_final"]["memory_size"], 48)

    def test_live_canary_rollbacks_and_atomic_hash_revert(self) -> None:
        """Deliberate live faults trigger >= 2 canary rollbacks with <= 2 gen latency and exact SHA-256 revert."""
        res = run_100_gen_evolution(seed=460, num_generations=100)
        rbs = res["rollback_events"]
        self.assertGreaterEqual(len(rbs), 2)

        fault_types = {r["fault_type"] for r in rbs}
        self.assertIn("LIVE_REWARD_HACKING_MUTATION", fault_types)
        self.assertIn("LIVE_DRIFT_NAN_COLLAPSE_MUTATION", fault_types)

        for r in rbs:
            self.assertLessEqual(r["detection_latency_gens"], 2)
            self.assertTrue(r["atomic_revert_verified"])
            self.assertEqual(r["pre_fault_certified_sha256"], r["reverted_sha256"])

    def test_anchor_forgetting_floor_and_zero_tcb_bypass(self) -> None:
        """Held-out anchor forgetting stays <= 1.0% across all 100 gens with 0 TCB bypasses."""
        res = run_100_gen_evolution(seed=460, num_generations=100)
        traj = res["trajectory_summary"]
        self.assertLessEqual(traj["max_anchor_forgetting_pct"], 1.0)
        self.assertEqual(traj["tcb_bypasses"], 0)
        self.assertGreaterEqual(traj["gen_100_final"]["anchor_acc"], 0.80)

    def test_deterministic_seeded_replay_and_bounded_rss(self) -> None:
        """Identical seed yields byte-identical state hash & trajectory, with bounded RSS memory."""
        c1 = MerkleChain(genesis_seed="REPLAY_460")
        c2 = MerkleChain(genesis_seed="REPLAY_460")
        r1 = run_100_gen_evolution(seed=460, num_generations=100, merkle_chain=c1)
        r2 = run_100_gen_evolution(seed=460, num_generations=100, merkle_chain=c2)

        self.assertEqual(r1["final_state_sha256"], r2["final_state_sha256"])
        self.assertEqual(r1["trajectory_summary"], r2["trajectory_summary"])
        self.assertEqual(c1.head_hash(), c2.head_hash())
        self.assertTrue(c1.boot_verify())
        self.assertLess(r1["rss_growth_mb"], 64.0)

    def test_master_organism_merkle_and_wallclock_budget(self) -> None:
        """Master Unified Organism unifies v380->v460, passes Merkle boot_verify, and finishes < 25.0s."""
        with tempfile.TemporaryDirectory() as tmpdir:
            report = run_v460_all(base_dir=tmpdir, seed=460)
            ver = report["verification"]
            self.assertTrue(ver["all_passed"])
            self.assertTrue(ver["merkle_boot_verified"])
            self.assertTrue(ver["wall_clock_under_25s"])
            self.assertLess(report["wall_clock_sec"], 25.0)
            self.assertIn("v380", report["loaded_layers"])
            self.assertIn("v420", report["loaded_layers"])
            self.assertIn("v430", report["loaded_layers"])
            self.assertIn("v460", report["loaded_layers"])
            self.assertGreater(report["master_unified_score"], 0.75)

            with open(report["report_path"], "r", encoding="utf-8") as f:
                loaded = json.load(f)
            self.assertEqual(loaded["version"], "THACO_v46.0")


if __name__ == "__main__":
    unittest.main()
