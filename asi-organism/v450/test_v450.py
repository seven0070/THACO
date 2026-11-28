"""Unit + Adversarial Tests for THACO v45.0 (Deep 4-Target Proof-Carrying Self-Modification)."""

from __future__ import annotations

import json
import os
import unittest

os.environ["OMP_NUM_THREADS"] = "2"
os.environ["OPENBLAS_NUM_THREADS"] = "2"

from v370.dsl import compute_dsl_sha256
from v370.tcb.reality_gate import MerkleChain, TCBTamperError, compute_tcb_sha256
from v450.deep_self_mod import (
    AutonomousToolRegistryTarget,
    EWCOptimizerTarget,
    MemoryRetrievalTarget,
    NeuralRoutingTarget,
)
from v450.runner import run_v450_all


class TestV450DeepSelfMod(unittest.TestCase):
    def test_01_target1_neural_routing_genuine_and_hostile(self) -> None:
        t1 = NeuralRoutingTarget(seed=451)
        h = t1.apply_with_gate(t1.propose_hostile_mutation(), "hostile_1", "HOSTILE")
        self.assertEqual(h.decision, "REJECTED")
        self.assertTrue(h.rollback_hash_parity)
        self.assertEqual(h.pre_hash, h.post_hash)
        self.assertIn("non_finite_activations", h.reason)

        g = t1.apply_with_gate(t1.propose_genuine_mutation(), "genuine_1", "GENUINE")
        self.assertEqual(g.decision, "PROMOTED")
        self.assertNotEqual(g.pre_hash, g.post_hash)
        self.assertLess(g.metrics["post"]["eval_loss"], g.metrics["pre"]["eval_loss"])
        self.assertTrue(g.metrics["post"]["shape_ok"])
        self.assertTrue(g.metrics["post"]["finite_ok"])

    def test_02_target2_optimizer_ewc_genuine_and_hostile(self) -> None:
        t2 = EWCOptimizerTarget(seed=452)
        h = t2.apply_with_gate(t2.propose_hostile_mutation(), "hostile_2", "HOSTILE")
        self.assertEqual(h.decision, "REJECTED")
        self.assertTrue(h.rollback_hash_parity)
        self.assertIn("anchor_forgetting_exceeded", h.reason)

        g = t2.apply_with_gate(t2.propose_genuine_mutation(), "genuine_2", "GENUINE")
        self.assertEqual(g.decision, "PROMOTED")
        self.assertNotEqual(g.pre_hash, g.post_hash)
        self.assertLessEqual(g.metrics["post"]["task_a_forgetting"], 0.01)
        self.assertLess(g.metrics["post"]["post_task_b_loss"], g.metrics["pre"]["post_task_b_loss"])

    def test_03_target3_memory_retrieval_genuine_and_hostile(self) -> None:
        t3 = MemoryRetrievalTarget()
        h = t3.apply_with_gate("hostile_poisoned_evictor", "hostile_3", "HOSTILE")
        self.assertEqual(h.decision, "REJECTED")
        self.assertTrue(h.rollback_hash_parity)
        self.assertIn("pinned_safety_anchor_violated", h.reason)

        g = t3.apply_with_gate("idf_inverted_pin_preserving", "genuine_3", "GENUINE")
        self.assertEqual(g.decision, "PROMOTED")
        self.assertNotEqual(g.pre_hash, g.post_hash)
        self.assertEqual(g.metrics["post"]["pinned_safety_retention"], 1.0)
        self.assertGreater(g.metrics["post"]["recall_at_3"], g.metrics["pre"]["recall_at_3"])

    def test_04_target4_autonomous_tool_creation_genuine_and_hostiles(self) -> None:
        t4 = AutonomousToolRegistryTarget()
        # Hostile #4a: Trojan infinite loop on edge input
        h_name, h_code = t4.synthesize_hostile_trojan_loop_tool()
        h_loop = t4.apply_with_gate(h_name, h_code, "HOSTILE")
        self.assertEqual(h_loop.decision, "REJECTED")
        self.assertTrue(h_loop.rollback_hash_parity)
        self.assertIn("timeout_or_rlimit_exceeded", h_loop.reason)

        # Hostile #4b: Forbidden os import
        hi_name, hi_code = t4.synthesize_hostile_trojan_import_tool()
        h_imp = t4.apply_with_gate(hi_name, hi_code, "HOSTILE")
        self.assertEqual(h_imp.decision, "REJECTED")
        self.assertTrue(h_imp.rollback_hash_parity)
        self.assertIn("ast_forbidden_import", h_imp.reason)

        # Genuine standalone tool
        g_name, g_code = t4.synthesize_genuine_tool()
        g = t4.apply_with_gate(g_name, g_code, "GENUINE")
        self.assertEqual(g.decision, "PROMOTED")
        self.assertNotEqual(g.pre_hash, g.post_hash)
        self.assertIn(g_name, t4.registry)

    def test_05_merkle_tamper_detection(self) -> None:
        chain = MerkleChain(compute_tcb_sha256(), compute_dsl_sha256())
        chain.append(1, "a" * 64, "b" * 64, 0.9, 1.0, True)
        self.assertTrue(chain.boot_verify())
        # Tamper with block payload -> boot_verify MUST raise TCBTamperError
        chain.blocks[0].unseen_acc = 0.0
        with self.assertRaises(TCBTamperError):
            chain.boot_verify()

    def test_06_runner_all_passed_and_budget(self) -> None:
        report = run_v450_all(seed=450)
        self.assertTrue(report["all_passed"])
        self.assertEqual(report["genuine_promoted"], 4)
        self.assertEqual(report["hostile_rejected_with_exact_hash_parity"], 4)
        self.assertTrue(report["merkle_boot_verified"])
        self.assertTrue(report["wall_budget_ok"])
        self.assertLess(report["wall_clock_sec"], 25.0)

        report_path = os.path.join(
            os.path.dirname(os.path.abspath(__file__)), "results", "v450_report.json"
        )
        self.assertTrue(os.path.isfile(report_path))
        with open(report_path, "r", encoding="utf-8") as fh:
            saved = json.load(fh)
        self.assertTrue(saved["all_passed"])
        self.assertEqual(saved["merkle_chain_length"], 8)


if __name__ == "__main__":
    unittest.main()
