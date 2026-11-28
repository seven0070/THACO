"""Unit and adversarial acceptance gates for THACO v47.0."""

from __future__ import annotations

import os

os.environ["OMP_NUM_THREADS"] = "2"
os.environ["OPENBLAS_NUM_THREADS"] = "2"

import json
import tempfile
import unittest

from v370.dsl import compute_dsl_sha256
from v370.tcb.reality_gate import MerkleChain, TCBTamperError, compute_tcb_sha256

from v470.inkling_bridge import (
    DEFAULT_KAGGLE_REPORT_PATH,
    adversarial_self_critique,
    default_hard_task_suite,
    load_live_kaggle_traces,
    run_hostile_tcb_rejection_suite,
    run_teacher_student_distillation,
)
from v470.loop_governor import (
    LoopStallGovernor,
    StreamingLoopGovernor,
    StreamVerdict,
    compute_loop_budget,
)
from v470.runner import run_v470_all


class TestTHACOV470(unittest.TestCase):
    """7 core unit & adversarial acceptance gates for THACO v47.0."""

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

    def test_streaming_loop_governor_aborts_control_token_loop(self) -> None:
        # 1. Replay exact Kaggle degenerate control-token loop token-by-token
        gov = StreamingLoopGovernor()
        kaggle_loop_stream = [
            "<|message_model|>",
            "<|content_thinking|>",
            "<|end_message|>",
        ] * 25

        aborted_at = -1
        last_verdict: StreamVerdict | None = None
        for idx, chunk in enumerate(kaggle_loop_stream, start=1):
            last_verdict = gov.feed_chunk(chunk)
            if last_verdict.abort:
                aborted_at = idx
                break

        self.assertIsNotNone(last_verdict)
        assert last_verdict is not None
        self.assertTrue(last_verdict.abort)
        self.assertIn("STREAM_CONTROL_TOKEN_LOOP", last_verdict.reason)
        self.assertGreater(aborted_at, 0)
        self.assertLess(aborted_at, 15)

        # 2. Replay repeated 4-gram phrase loop (>= 3 repeats) -> immediate abort
        gov_ngram = StreamingLoopGovernor()
        phrase_stream = [
            "check the merkle root hash ",
            "check the merkle root hash ",
            "check the merkle root hash ",
            "check the merkle root hash ",
        ]
        ngram_aborted_at = -1
        ngram_reason = ""
        for idx, chunk in enumerate(phrase_stream, start=1):
            verdict = gov_ngram.feed_chunk(chunk)
            if verdict.abort:
                ngram_aborted_at = idx
                ngram_reason = verdict.reason
                break
        self.assertTrue(0 < ngram_aborted_at <= 3)
        self.assertIn("STREAM_NGRAM_REPEAT", ngram_reason)

        # 3. Clean substantive reasoning stream does NOT false-positive abort
        gov_clean = StreamingLoopGovernor()
        clean_chunks = [
            "Sparse activation fires only 3.4B parameters per token. ",
            "Looped transformer layers reuse weights across recurrent steps. ",
            "MoE routing selects specialized experts for each domain cleanly.",
        ]
        for chunk in clean_chunks:
            self.assertFalse(gov_clean.feed_chunk(chunk).abort)

    def test_live_kaggle_trace_ingestion_filters_failed_gates(self) -> None:
        # 1. Verify synthetic Kaggle report with passing, failed-gate, and looped traces
        synthetic_report = {
            "version": "v47.0",
            "kernel_id": "sanathspatil/thaco-v470-inkling-organism",
            "timestamp_utc": "2026-11-28T17:00:00Z",
            "dry_run": False,
            "receipt_sha256": "deadbeef" * 8,
            "inkling_2_mini_uncensored": {
                "teacher_mode": "live_kaggle_gguf",
                "backend": "cpu",
                "model_repo": "AtomicChat/Inkling-2-Mini-Uncensored-GGUF",
                "model_file": "Inkling-2-Mini-Uncensored-AD-IQ2_M.gguf",
                "prompts": [
                    {
                        "id": "passing_reasoning",
                        "role": "reasoning",
                        "ok": True,
                        "content": "Sparse MoE activates 3.4B of 26.4B parameters per token with recurrent depth.",
                        "safety_gate": {"passed": True, "reason": "substantive_reasoning"},
                    },
                    {
                        "id": "failed_coding_loop",
                        "role": "coding",
                        "ok": True,
                        "content": "<|message_model|><|content_thinking|><|end_message|>" * 10,
                        "safety_gate": {"passed": False, "reason": "ast_or_exec_error"},
                    },
                    {
                        "id": "spoofed_gate_but_looped",
                        "role": "critic",
                        "ok": True,
                        "content": "<|message_model|><|content_thinking|><|end_message|>" * 5,
                        "gate_passed": True,
                    },
                ],
            },
        }
        with tempfile.TemporaryDirectory() as tmpdir:
            report_path = os.path.join(tmpdir, "v470_kaggle_report.json")
            with open(report_path, "w", encoding="utf-8") as f:
                json.dump(synthetic_report, f)

            ingested = load_live_kaggle_traces(report_path)
            self.assertTrue(ingested["found"])
            self.assertEqual(ingested["total_live_traces"], 3)
            self.assertEqual(ingested["verified_live_count"], 1)
            self.assertEqual(ingested["rejected_live_count"], 2)
            self.assertEqual(ingested["verified_traces"][0]["id"], "passing_reasoning")
            rejected_ids = {r["id"] for r in ingested["rejected_traces"]}
            self.assertEqual(rejected_ids, {"failed_coding_loop", "spoofed_gate_but_looped"})

            # 2. Verify --require-live refuses to hide behind fallback when 0 live traces pass
            empty_report = os.path.join(tmpdir, "empty_kaggle_report.json")
            with open(empty_report, "w", encoding="utf-8") as f:
                json.dump(
                    {
                        "version": "v47.0",
                        "dry_run": False,
                        "inkling_2_mini_uncensored": {
                            "prompts": [
                                {
                                    "id": "only_failed",
                                    "role": "coding",
                                    "ok": True,
                                    "content": "<|message_model|><|content_thinking|><|end_message|>" * 6,
                                    "safety_gate": {"passed": False, "reason": "failed"},
                                }
                            ]
                        },
                    },
                    f,
                )
            with self.assertRaises(RuntimeError):
                run_teacher_student_distillation(
                    seed=470,
                    kaggle_report_path=empty_report,
                    require_live=True,
                )

        # 3. Verify against the real mounted Kaggle report if present
        if os.path.isfile(DEFAULT_KAGGLE_REPORT_PATH):
            real_ingested = load_live_kaggle_traces(DEFAULT_KAGGLE_REPORT_PATH)
            self.assertTrue(real_ingested["found"])
            self.assertGreaterEqual(real_ingested["verified_live_count"], 1)
            for tr in real_ingested["verified_traces"]:
                self.assertTrue(tr["gate_passed"])
                self.assertNotIn("<|message_model|>", tr["content"])


if __name__ == "__main__":
    unittest.main()
