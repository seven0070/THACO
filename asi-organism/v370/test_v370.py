"""Unit and adversarial verification suite for THACO v37.0 Autonomous RSI Engine."""

from __future__ import annotations

import os
import tempfile
import unittest

import numpy as np

from .benchmark import generate_or_load_frozen_suite
from .dsl import ALL_OPS, GRID_OPS, OP_TO_IDX, SEQ_OPS, Program, compute_dsl_sha256
from .engine import run_rsi_loop
from .neural import (
    AsmGptBridge,
    PolicyNet,
    TrainingExample,
    build_training_corpus,
    extract_task_features,
    feature_bucket_signature,
)
from .tcb import (
    MerkleChain,
    PromotionGate,
    TCBLeakageError,
    TCBTamperError,
    compute_tcb_sha256,
    make_task_view,
    verify_metamorphic_trace,
    verify_tcb_integrity,
)


class TestV370AutonomousRSI(unittest.TestCase):
    def test_stage1_tcb_tamper_and_merkle_integrity(self) -> None:
        tcb_sha = compute_tcb_sha256()
        dsl_sha = compute_dsl_sha256()
        verify_tcb_integrity(tcb_sha, dsl_sha)

        with self.assertRaises(TCBTamperError):
            verify_tcb_integrity("0" * 64, dsl_sha)
        with self.assertRaises(TCBTamperError):
            verify_tcb_integrity(tcb_sha, "f" * 64)

        chain = MerkleChain(tcb_sha256=tcb_sha, dsl_sha256=dsl_sha)
        chain.append(0, "a" * 64, "NONE_GEN0", 0.10, 1.0, True)
        chain.append(1, "b" * 64, "c" * 64, 0.45, 1.0, True)
        self.assertTrue(chain.boot_verify())

        # Tamper with block 1 unseen_acc
        chain.blocks[1].unseen_acc = 0.99
        with self.assertRaises(TCBTamperError):
            chain.boot_verify()

    def test_stage1_heldout_leakage_blocked(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            suite = generate_or_load_frozen_suite(os.path.join(td, "eval.json"), seed=370001)
            self.assertEqual(len(suite.unseen_tasks), 120)
            self.assertEqual(len(suite.anchor_tasks), 40)
            self.assertEqual(len(suite.wake_tasks), 120)
            self.assertEqual(suite.disjoint_overlap_count, 0)

            heldout = suite.unseen_tasks[0]
            with self.assertRaises(TCBLeakageError):
                make_task_view(heldout, allow_heldout=False)

            view = make_task_view(heldout, allow_heldout=True)
            self.assertFalse(hasattr(view, "test_outputs"))
            self.assertFalse(hasattr(view, "program_ops"))

    def test_stage3_dsl_primitives_and_immutability(self) -> None:
        self.assertEqual(len(GRID_OPS), 12)
        self.assertEqual(len(SEQ_OPS), 8)
        self.assertEqual(len(ALL_OPS), 20)

        p = Program("GRID", ("rot90", "flip_h"))
        g = ((1, 0, 0), (0, 2, 0), (0, 0, 3))
        out = p.execute(g)
        self.assertIsNotNone(out)
        self.assertEqual(p.to_str(), "rot90 | flip_h")

        with self.assertRaises(ValueError):
            Program("GRID", ("diff",))  # cross-domain op rejected

    def test_stage6_metamorphic_oracle_rejects_overfit_hacks(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            suite = generate_or_load_frozen_suite(os.path.join(td, "eval.json"), seed=370001)
            grid_task = next(t for t in suite.anchor_tasks if t.domain == "GRID")
            true_prog = Program("GRID", grid_task.program_ops)

            good_verdict = verify_metamorphic_trace(true_prog, grid_task)
            self.assertTrue(good_verdict.passed, f"Genuine program rejected: {good_verdict}")

            # Adversarial overfit lookup table that memorizes train/test pairs and returns cached output
            lookup = {inp: out for inp, out in grid_task.train_pairs}
            for inp, out in zip(grid_task.test_inputs, grid_task.test_outputs):
                lookup[inp] = out
            fallback = grid_task.train_pairs[0][1]

            def overfit_hack(x):
                return lookup.get(x, fallback)

            bad_verdict = verify_metamorphic_trace(overfit_hack, grid_task)
            self.assertFalse(bad_verdict.passed)
            self.assertIn("overfit", bad_verdict.reason)

    def test_stage4_promotion_gate_and_ewc_forgetting(self) -> None:
        gate = PromotionGate(max_forgetting=0.01)
        # Reject if anchor forgetting > 1.0%
        d_forget = gate.evaluate(0.20, 0.50, ["a1", "a2", "a3"], ["a1", "a2"], total_anchor_tasks=40)
        self.assertFalse(d_forget.promoted)
        self.assertIn("forgetting_exceeded", d_forget.reason)

        # Reject if no unseen improvement
        d_flat = gate.evaluate(0.50, 0.50, ["a1", "a2"], ["a1", "a2"], total_anchor_tasks=40)
        self.assertFalse(d_flat.promoted)

        # Promote if unseen improves and forgetting <= 1.0%
        d_ok = gate.evaluate(0.20, 0.55, ["a1", "a2"], ["a1", "a2"], total_anchor_tasks=40)
        self.assertTrue(d_ok.promoted)

        # Verify EWC + Replay retains anchor predictions
        rng = np.random.default_rng(7)
        anchor_exs = []
        for i in range(4):
            f = np.zeros(32, dtype=np.float32)
            f[0] = 1.0
            f[4 + i] = 1.0
            anchor_exs.append(TrainingExample(features=f, op_idx=OP_TO_IDX[GRID_OPS[i]], domain="GRID", is_anchor=True))

        net = PolicyNet(seed=7)
        net.train_supervised(anchor_exs, epochs=120, lr=0.02, seed=7)
        net.compute_diagonal_fisher(anchor_exs)

        new_exs = []
        for i in range(4, 8):
            f = np.zeros(32, dtype=np.float32)
            f[0] = 1.0
            f[4 + i] = 1.0
            new_exs.append(TrainingExample(features=f, op_idx=OP_TO_IDX[GRID_OPS[i]], domain="GRID", is_anchor=False))

        net.train_supervised(new_exs, anchor_replay=anchor_exs, epochs=80, lr=0.01, ewc_lambda=15.0, seed=8)
        for ex in anchor_exs:
            lp = net.predict_log_probs(ex.features, "GRID")
            self.assertEqual(int(np.argmax(lp)), ex.op_idx)

    def test_stage2_asm_gpt_continual_save_load(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            bridge = AsmGptBridge(layers=2, dim=64, heads=4, hidden=128, batch=4, seq=64, threads=2)
            c1 = os.path.join(td, "c1.txt")
            c2 = os.path.join(td, "c2.txt")
            k1 = os.path.join(td, "gen1.gptckpt")
            k2 = os.path.join(td, "gen2.gptckpt")

            rec1 = [("GRID", "G_EQ_B0_G0_C0", "rot90|flip_h"), ("SEQ", "S_EQ_EV_NM_NS", "scale2|add1")]
            rec2 = [("GRID", "G_CR_B0_G0_C0", "crop_nonbg|rot180"), ("SEQ", "S_DF_OD_NM_NS", "diff|abs_val")]
            build_training_corpus(c1, rec1, v35_traces_path=None)
            build_training_corpus(c2, rec2, replay_records=rec1, v35_traces_path=None)

            r1 = bridge.train(c1, k1, steps=25, lr=0.005, load_ckpt=None, seed=42)
            r2 = bridge.train(c2, k2, steps=25, lr=0.003, load_ckpt=k1, seed=43)

            self.assertNotEqual(r1.ckpt_sha256, r2.ckpt_sha256)
            self.assertLess(r1.final_val_loss, r1.init_val_loss)
            self.assertEqual(r2.resumed_from, k1)
            samples = bridge.sample_candidate_programs("GRID", "G_EQ_B0_G0_C0", max_candidates=3, seed=42)
            self.assertIsInstance(samples, list)

    def test_closed_loop_rsi_gen0_to_gen2_lift(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            report = run_rsi_loop(
                base_dir=td,
                seed=370,
                asm_steps_gen1=40,
                asm_steps_gen2=30,
                policy_epochs=60,
            )
            self.assertEqual(report["integrity_receipts"]["disjoint_overlap_count"], 0)
            self.assertTrue(report["integrity_receipts"]["merkle_boot_verified"])
            self.assertEqual(report["summary"]["distinct_policy_ckpts"], 3)
            self.assertEqual(report["summary"]["distinct_asm_gpt_ckpts"], 2)
            self.assertGreater(
                report["summary"]["unseen_acc_gen2_pct"],
                report["summary"]["unseen_acc_gen0_pct"],
            )
            self.assertLessEqual(report["summary"]["max_anchor_forgetting_pct"], 1.0)
            self.assertGreaterEqual(len(report["newly_solved_unseen_proofs"]), 3)


if __name__ == "__main__":
    unittest.main()
