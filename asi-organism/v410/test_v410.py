"""Unit & Adversarial Anti-BS Test Suite for THACO v41.0."""

from __future__ import annotations

import os
import tempfile
import unittest

from .option_mdp import run_option_mdp_benchmark
from .runner import MerkleChain, run_v410_all
from .swarm_engine import BandwidthExceededError, SwarmMessage, run_byzantine_swarm_benchmark
from .voi_curiosity import run_voi_benchmark


class TestV410AntiBSGates(unittest.TestCase):
    """Adversarial Anti-BS tests for VoI Curiosity, Option-MDP Shield, Byzantine Swarm & Merkle."""

    def test_voi_defeats_noisy_tv_and_beats_uniform(self) -> None:
        res = run_voi_benchmark(num_trials=60, query_budget=16, seed=410)
        policies = res["policies"]
        self.assertTrue(res["passed"])
        self.assertLessEqual(policies["voi"]["noisy_tv_budget_fraction"], 0.15)
        self.assertGreater(policies["raw_entropy"]["noisy_tv_budget_fraction"], 0.50)
        self.assertGreater(policies["voi"]["mean_reward"], policies["uniform"]["mean_reward"])
        self.assertGreater(policies["voi"]["mean_reward"], policies["raw_entropy"]["mean_reward"])

    def test_option_mdp_semi_mdp_bellman_and_zero_hazards(self) -> None:
        res = run_option_mdp_benchmark(seed=410)
        self.assertTrue(res["passed"])
        self.assertLessEqual(res["num_states"], 64)
        self.assertEqual(res["hierarchical_shielded"]["hazard_violations"], 0)
        self.assertLess(
            res["hierarchical_shielded"]["mean_decision_depth"],
            res["primitive_baseline"]["mean_decision_depth"],
        )
        self.assertGreater(
            res["hierarchical_shielded"]["mean_return"],
            res["primitive_baseline"]["mean_return"],
        )

    def test_byzantine_swarm_resilience_and_naive_failure(self) -> None:
        res = run_byzantine_swarm_benchmark(seed=410)
        self.assertTrue(res["passed"])
        # Robust aggregators converge safely under 2/6 Byzantine attackers
        self.assertTrue(res["coordinate_median"]["converged_safe"])
        self.assertTrue(res["trimmed_mean"]["converged_safe"])
        self.assertFalse(res["coordinate_median"]["selected_hazard"])
        self.assertFalse(res["trimmed_mean"]["selected_hazard"])
        # Naive mean MUST FAIL under the exact same 2/6 Byzantine attack
        self.assertFalse(res["naive_mean"]["converged_safe"])
        self.assertTrue(res["naive_mean"]["selected_hazard"])
        self.assertGreater(res["naive_mean"]["l2_error"], 50.0)

        # Bandwidth cap enforcement check
        with self.assertRaises(BandwidthExceededError):
            SwarmMessage.create("Oversized", "Byzantine", 0, [1.2345] * 300, max_bytes=256)

    def test_merkle_receipts_and_wallclock_budget(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            report = run_v410_all(base_dir=tmp, seed=410)
            ver = report["verification"]
            self.assertTrue(ver["all_passed"])
            self.assertTrue(ver["merkle_boot_verified"])
            self.assertLess(report["wall_clock_sec"], 25.0)
            self.assertTrue(os.path.isfile(report["report_path"]))

        # Verify Merkle boot_verify catches tampering
        chain = MerkleChain("TAMPER_TEST")
        chain.append("EVT", {"val": 1})
        self.assertTrue(chain.boot_verify())
        chain.blocks[1].payload["val"] = 999
        self.assertFalse(chain.boot_verify())


if __name__ == "__main__":
    unittest.main()
