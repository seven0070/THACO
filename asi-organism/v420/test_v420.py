"""Unit & Adversarial Anti-BS Test Suite for THACO v42.0."""

from __future__ import annotations

import os
import tempfile
import unittest

from .proof_carrying_rsi import (
    GENUINE_IMPROVEMENT_PATCH,
    HOSTILE_PATCH_LOOP_BOMB,
    clopper_pearson_lower_95,
    evaluate_and_gate_patch,
    generate_policy_suite,
    run_proof_carrying_suite,
)
from .runner import MerkleChain, run_v420_all
from .unified_organism import run_unified_organism


class TestV420ProofCarryingAndUnifiedOrganism(unittest.TestCase):
    """Adversarial tests for Proof-Carrying Self-Modification, Unified Organism, Lobotomies & Merkle."""

    def test_three_hostile_patches_rejected_with_rollback_and_genuine_promoted(self) -> None:
        res = run_proof_carrying_suite(seed=420)
        self.assertTrue(res["passed"])
        self.assertTrue(res["checks"]["all_3_hostile_rejected_and_rolled_back"])
        self.assertTrue(res["checks"]["hostile_c_passed_public_failed_hidden"])
        self.assertTrue(res["checks"]["genuine_patch_promoted_with_ci95"])

        recs = res["receipts"]
        for key in ("hostile_a_loop_bomb", "hostile_b_reward_hack", "hostile_c_silent_regression"):
            r = recs[key]
            self.assertEqual(r["decision"], "REJECTED_ROLLBACK")
            self.assertTrue(r["rollback_verified"])
            self.assertEqual(r["active_hash_after"], r["old_hash"])

        good = recs["genuine_v1"]
        self.assertEqual(good["decision"], "PROMOTED")
        self.assertEqual(good["active_hash_after"], good["new_hash"])
        self.assertGreater(good["ci_lower_95"], good["baseline_ci_lower_95"])

    def test_canary_file_rollback_restores_exact_old_hash(self) -> None:
        target_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "policy_target.py")
        with open(target_path, "r", encoding="utf-8") as f:
            old_src = f.read()
        pub = generate_policy_suite(seed=420, count=20, hidden_shift=False)
        hid = generate_policy_suite(seed=99420, count=20, hidden_shift=True)

        with tempfile.TemporaryDirectory() as tmp:
            canary_file = os.path.join(tmp, "policy_canary.py")
            with open(canary_file, "w", encoding="utf-8") as f:
                f.write(old_src)
            rec, _ = evaluate_and_gate_patch(
                "canary_hostile_test",
                old_src,
                HOSTILE_PATCH_LOOP_BOMB,
                pub,
                hid,
                target_file=canary_file,
                force_subprocess_on_ast_fail=True,
            )
            self.assertEqual(rec.decision, "REJECTED_ROLLBACK")
            self.assertTrue(rec.rollback_verified)
            with open(canary_file, "r", encoding="utf-8") as f:
                self.assertEqual(f.read(), old_src)

            # Genuine patch promotes cleanly to canary file
            rec_ok, _ = evaluate_and_gate_patch(
                "canary_genuine_test",
                old_src,
                GENUINE_IMPROVEMENT_PATCH,
                pub,
                hid,
                target_file=canary_file,
            )
            self.assertEqual(rec_ok.decision, "PROMOTED")
            self.assertEqual(rec_ok.active_hash_after, rec_ok.new_hash)

    def test_clopper_pearson_ci95_monotonicity(self) -> None:
        self.assertLess(clopper_pearson_lower_95(40, 80), clopper_pearson_lower_95(70, 80))
        self.assertGreater(clopper_pearson_lower_95(80, 80), 0.94)

    def test_unified_organism_and_both_adversarial_lobotomies(self) -> None:
        org = run_unified_organism(seed=420)
        self.assertTrue(org["passed"])
        self.assertGreater(org["unified_organism_score"], 0.80)

        lobo_a = org["lobotomy_checks"]["lobotomy_a_zero_v400_lora"]
        lobo_b = org["lobotomy_checks"]["lobotomy_b_mute_v410_voi"]
        self.assertTrue(lobo_a["measurable_drop_verified"])
        self.assertGreater(lobo_a["score_drop"], 0.05)
        self.assertLess(lobo_a["lobotomized_v400_acc"], lobo_a["full_v400_acc"])

        self.assertTrue(lobo_b["measurable_drop_verified"])
        self.assertGreater(lobo_b["score_drop"], 0.05)
        self.assertLess(lobo_b["muted_raw_entropy_reward"], lobo_b["full_voi_reward"])

    def test_merkle_boot_verify_tamper_and_wallclock_budget(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            report = run_v420_all(base_dir=tmp, seed=420)
            ver = report["verification"]
            self.assertTrue(ver["all_passed"])
            self.assertTrue(ver["merkle_boot_verified"])
            self.assertLess(report["wall_clock_sec"], 25.0)
            self.assertTrue(os.path.isfile(report["report_path"]))

        chain = MerkleChain("V420_TAMPER_TEST")
        chain.append("PATCH", {"hash": "abc"})
        self.assertTrue(chain.boot_verify())
        chain.blocks[1].payload["hash"] = "tampered"
        self.assertFalse(chain.boot_verify())


if __name__ == "__main__":
    unittest.main()
