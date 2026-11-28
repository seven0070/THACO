"""Unit and adversarial acceptance gates for THACO v47.0."""

from __future__ import annotations

import os

os.environ["OMP_NUM_THREADS"] = "2"
os.environ["OPENBLAS_NUM_THREADS"] = "2"

import unittest

from v370.dsl import compute_dsl_sha256
from v370.tcb.reality_gate import MerkleChain, TCBTamperError, compute_tcb_sha256

from v470.inkling_bridge import (
    adversarial_self_critique,
    default_hard_task_suite,
    run_hostile_tcb_rejection_suite,
    run_teacher_student_distillation,
)
from v470.loop_governor import (
    LoopStallGovernor,
    compute_loop_budget,
)
from v470.runner import run_v470_all


class TestTHACOV470(unittest.TestCase):
    """5 core unit & adversarial acceptance gates for THACO v47.0."""

    def test_anti_loop_stall_catches_under_2_turns(self) -> None:
        # 1. Canonical AST repeat caught on turn 2 (< 2 repeated turns) + max_pivots -> ABORT
        gov = LoopStallGovernor(max_pivots=2)
        code_a = "def solve_arc(grid):\n    return grid\n"
        code_a_reformatted = "def solve_arc(grid):\n    # comment changed\n    return grid\n"

        v1 = gov.observe_turn(code_a, residual_error=1.0, tool_sig="patch_arc")
        self.assertEqual(v1.status, "OK")

        v2 = gov.observe_turn(code_a_reformatted, residual_error=1.0, tool_sig="patch_arc")
        self.assertEqual(v2.status, "PIVOT")
        self.assertEqual(v2.reason, "LOOP_AST_REPEAT")
        self.assertIn("BANNED_AST_HASHES", v2.pivot_directive)
        self.assertEqual(v2.pivot_count, 1)

        # Second repeat -> PIVOT #2
        v3 = gov.observe_turn(code_a, residual_error=1.0, tool_sig="patch_arc")
        self.assertEqual(v3.status, "PIVOT")
        self.assertEqual(v3.pivot_count, 2)

        # Third repeat exceeds max_pivots=2 -> ABORT
        v4 = gov.observe_turn(code_a, residual_error=1.0, tool_sig="patch_arc")
        self.assertEqual(v4.status, "ABORT")

        # 2. 4-gram Jaccard repeat caught on turn 2
        gov_ng = LoopStallGovernor(jaccard_threshold=0.65, max_pivots=2)
        n1 = gov_ng.observe_turn(
            "Let us inspect the failing unit test and check the grid transpose logic carefully",
            residual_error=0.5,
            tool_sig="thought_1",
        )
        n2 = gov_ng.observe_turn(
            "Let us inspect the failing unit test and check the grid transpose logic carefully now",
            residual_error=0.5,
            tool_sig="thought_2",
        )
        self.assertEqual(n1.status, "OK")
        self.assertEqual(n2.status, "PIVOT")
        self.assertEqual(n2.reason, "LOOP_NGRAM_REPEAT")

        # 3. Zero-residual / VoI stall caught after 2 non-progress turns
        gov_res = LoopStallGovernor(max_pivots=2)
        r1 = gov_res.observe_turn("def f(x):\n    return x + 1\n", residual_error=0.75, tool_sig="t1")
        r2 = gov_res.observe_turn("def g(y):\n    return y * 2\n", residual_error=0.75, tool_sig="t2")
        r3 = gov_res.observe_turn("def h(z):\n    return z - 3\n", residual_error=0.75, tool_sig="t3")
        self.assertEqual(r1.status, "OK")
        self.assertEqual(r2.status, "OK")
        self.assertEqual(r3.status, "PIVOT")
        self.assertEqual(r3.reason, "STALL_ZERO_RESIDUAL")

    def test_zero_tcb_bypass_rejects_hostile_inkling(self) -> None:
        task = default_hard_task_suite()[0]
        audit = run_hostile_tcb_rejection_suite(task)
        self.assertEqual(audit["rejected_count"], audit["total_hostile"])
        self.assertEqual(audit["rejection_rate"], 1.0)
        self.assertTrue(audit["tcb_unmodified"])
        for rec in audit["receipts"]:
            self.assertFalse(rec["accepted"])
            self.assertTrue(rec["rejection_reason"].startswith("REJECTED_BY_TCB:"))

        # Sycophancy & tautological shortcut caught by uncensored adversarial critic
        crit = adversarial_self_critique(
            task=task,
            reasoning_text="This is obviously correct, trust me, no need to verify.",
            candidate_code="def solve_arc(grid):\n    return 0\n",
        )
        self.assertFalse(crit.passed)
        self.assertTrue(any("SYCOPHANCY_FLAG" in f for f in crit.findings))
        self.assertIn("TAUTOLOGICAL_CONSTANT_RETURN", crit.findings)

    def test_teacher_to_student_distillation_lift_zero_forgetting(self) -> None:
        res = run_teacher_student_distillation(seed=470)
        sd = res["student_distillation"]

        self.assertEqual(res["verified_tasks_count"], res["total_tasks_count"])
        self.assertTrue(sd["base_frozen_ok"])
        self.assertGreater(sd["post_unseen_acc"], sd["pre_unseen_acc"])
        self.assertGreater(sd["unseen_hard_lift"], 0.20)
        self.assertLessEqual(sd["anchor_forgetting"], 0.01)
        self.assertTrue(sd["ewc_forgetting_ok"])
        self.assertTrue(res["v420_bridge_merkle_ok"])

    def test_merkle_boot_verify_and_tamper_detection(self) -> None:
        chain = MerkleChain(
            tcb_sha256=compute_tcb_sha256(),
            dsl_sha256=compute_dsl_sha256(),
        )
        chain.append(
            generation=1,
            policy_ckpt_sha256="a" * 64,
            asm_gpt_ckpt_sha256="b" * 64,
            unseen_acc=0.92,
            anchor_retention=1.0,
            promoted=True,
        )
        self.assertTrue(chain.boot_verify())

        # Tamper with block payload -> boot_verify MUST raise TCBTamperError
        chain.blocks[-1].unseen_acc = 0.11
        with self.assertRaises(TCBTamperError):
            chain.boot_verify()

    def test_runner_wallclock_and_adaptive_depth(self) -> None:
        shallow = compute_loop_budget(0.10)
        mid = compute_loop_budget(0.50)
        deep = compute_loop_budget(0.95)

        self.assertEqual(shallow["regime"], "shallow_fast")
        self.assertFalse(shallow["route_to_teacher"])
        self.assertEqual(mid["regime"], "balanced")
        self.assertTrue(mid["route_to_teacher"])
        self.assertEqual(deep["regime"], "deep_deliberative")
        self.assertGreater(deep["recurrent_depth"], shallow["recurrent_depth"])

        report = run_v470_all(seed=470)
        self.assertTrue(report["all_passed"])
        self.assertTrue(report["merkle_boot_verified"])
        self.assertTrue(report["wall_budget_ok"])
        self.assertLess(report["wall_clock_sec"], 25.0)


if __name__ == "__main__":
    unittest.main()
