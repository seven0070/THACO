"""Unit & Adversarial Anti-BS Verification Suite for THACO v40.0 Multimodal LoRA/MoE."""

from __future__ import annotations

import os

os.environ["OMP_NUM_THREADS"] = "2"
os.environ["OPENBLAS_NUM_THREADS"] = "2"

import tempfile
import unittest

import numpy as np

from .lora_moe import DenseBaselineNet, LoRAMoENet
from .multimodal_encoder import generate_multimodal_dataset
from .runner import WALL_CLOCK_BUDGET_SEC, run_v400_all


class TestV400MultimodalLoRAMoE(unittest.TestCase):
    def test_lora_math_and_frozen_base(self) -> None:
        ds = generate_multimodal_dataset(seed=400)
        self.assertEqual(len(ds.train), 300)
        self.assertEqual(len(ds.eval_heldout), 120)
        self.assertEqual(len(ds.anchor), 60)
        self.assertEqual(ds.disjoint_overlap_count, 0)

        moe = LoRAMoENet(num_experts=4, rank=4, alpha=8.0, top_k=2, seed=400)
        W0_before = moe.W_0.copy()
        A0_before = moe.A[0].copy()
        B0_before = moe.B[0].copy()

        # Verify exact effective weight formula: W_eff_e = W_0 + (alpha / r) * (A_e @ B_e)
        expected_w0 = W0_before + (8.0 / 4.0) * (A0_before @ B0_before)
        np.testing.assert_allclose(moe.effective_weight(0), expected_w0, atol=1e-6)

        moe.fit(ds.train, epochs=25, batch_size=32, lr=0.012, seed=400)

        # Frozen base W_0 MUST remain bit-for-bit immutable
        np.testing.assert_array_equal(moe.W_0, W0_before)
        self.assertTrue(moe.verify_base_frozen())

        # Low-rank LoRA adapters MUST update
        self.assertFalse(np.allclose(moe.A[0], A0_before))
        self.assertFalse(np.allclose(moe.B[0], B0_before))
        # Verify rank of delta W_e is <= r (4)
        delta_w0 = moe.effective_weight(0) - moe.W_0
        self.assertLessEqual(int(np.linalg.matrix_rank(delta_w0, tol=1e-4)), 4)

    def test_no_expert_collapse(self) -> None:
        ds = generate_multimodal_dataset(seed=400)
        moe = LoRAMoENet(num_experts=4, rank=4, alpha=8.0, top_k=2, seed=400)
        moe.fit(ds.train, epochs=60, batch_size=32, lr=0.012, aux_balance_coef=0.15, seed=400)
        ev = moe.evaluate(ds.eval_heldout)
        self.assertLessEqual(
            float(ev["max_expert_share"]),
            0.85,
            f"Dead-expert collapse detected: shares={ev['expert_token_shares']}",
        )
        # Ensure at least 2 experts are actively used
        active_experts = sum(1 for sh in ev["expert_token_shares"] if sh > 0.05)  # type: ignore[union-attr]
        self.assertGreaterEqual(active_experts, 2)

    def test_moe_beats_dense_and_shuffled_pairing_fails(self) -> None:
        ds = generate_multimodal_dataset(seed=400)
        dense = DenseBaselineNet(seed=400)
        dense.fit(ds.train, epochs=65, batch_size=32, lr=0.008, seed=400)
        dense_ev = dense.evaluate(ds.eval_heldout)

        moe = LoRAMoENet(num_experts=4, rank=4, alpha=4.0, top_k=2, seed=400)
        moe.fit(ds.train, epochs=65, batch_size=32, lr=0.008, aux_balance_coef=0.05, seed=400)
        moe_ev = moe.evaluate(ds.eval_heldout)

        self.assertLess(
            float(moe_ev["loss"]),
            float(dense_ev["loss"]),
            f"LoRA-MoE loss {moe_ev['loss']} did not beat Dense loss {dense_ev['loss']}",
        )
        self.assertGreaterEqual(
            float(moe_ev["accuracy_pct"]),
            float(dense_ev["accuracy_pct"]),
            f"LoRA-MoE acc {moe_ev['accuracy_pct']} < Dense acc {dense_ev['accuracy_pct']}",
        )

        # Adversarial shuffled-pairing control MUST degrade performance drastically
        shuf_ds = generate_multimodal_dataset(seed=400, shuffle_train_labels=True)
        shuf_moe = LoRAMoENet(num_experts=4, rank=4, alpha=4.0, top_k=2, seed=400)
        shuf_moe.fit(shuf_ds.train, epochs=65, batch_size=32, lr=0.008, aux_balance_coef=0.05, seed=400)
        shuf_ev = shuf_moe.evaluate(shuf_ds.eval_heldout)
        self.assertGreater(float(shuf_ev["loss"]), float(moe_ev["loss"]) + 0.5)
        self.assertLess(float(shuf_ev["accuracy_pct"]), float(moe_ev["accuracy_pct"]) - 40.0)

    def test_continual_multimodal_zero_forgetting(self) -> None:
        ds = generate_multimodal_dataset(seed=400)
        stage_a_train = [s for s in ds.train if s.modality in ("VISION", "SYMBOLIC")]
        stage_a_anchor = [s for s in ds.anchor if s.modality in ("VISION", "SYMBOLIC")]
        stage_b_train = [s for s in ds.train if s.modality == "AUDIO"]
        stage_b_eval = [s for s in ds.eval_heldout if s.modality == "AUDIO"]

        moe = LoRAMoENet(num_experts=4, rank=4, alpha=4.0, top_k=2, seed=401)
        moe.fit(stage_a_train, epochs=65, batch_size=32, lr=0.008, aux_balance_coef=0.05, seed=401)
        before = moe.evaluate(stage_a_anchor)

        moe.compute_diagonal_fisher(stage_a_anchor)
        moe.fit(
            stage_b_train,
            anchor_replay=stage_a_anchor,
            epochs=65,
            batch_size=32,
            lr=0.007,
            aux_balance_coef=0.05,
            ewc_lambda=18.0,
            seed=402,
        )
        after = moe.evaluate(stage_a_anchor)
        audio_ev = moe.evaluate(stage_b_eval)

        prev_ids = set(before["correct_ids"])  # type: ignore[arg-type]
        after_ids = set(after["correct_ids"])  # type: ignore[arg-type]
        forgetting_pct = (len(prev_ids - after_ids) / max(1, len(stage_a_anchor))) * 100.0
        self.assertLessEqual(forgetting_pct, 1.0, f"Forgetting exceeded 1.0%: {forgetting_pct:.2f}%")
        self.assertGreaterEqual(float(audio_ev["accuracy_pct"]), 70.0)
        self.assertLessEqual(float(after["max_expert_share"]), 0.85)

    def test_scaled_asm_gpt_and_wallclock_budget(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            report = run_v400_all(base_dir=td, seed=400, epochs=65, asm_steps=80)
            self.assertLess(report["elapsed_total_sec"], WALL_CLOCK_BUDGET_SEC)
            self.assertTrue(report["integrity_receipts"]["merkle_boot_verified"])
            self.assertTrue(report["integrity_receipts"]["frozen_base_verified"])
            self.assertEqual(report["integrity_receipts"]["disjoint_overlap_count"], 0)
            self.assertLess(
                report["scaled_asm_gpt"]["final_val_loss"],
                report["scaled_asm_gpt"]["init_val_loss"],
            )
            self.assertEqual(report["scaled_asm_gpt"]["layers"], 4)
            self.assertEqual(report["scaled_asm_gpt"]["dim"], 128)
            self.assertTrue(report["summary"]["moe_beats_dense_loss"])
            self.assertLessEqual(report["summary"]["stage_a_to_b_anchor_forgetting_pct"], 1.0)
            self.assertLessEqual(report["summary"]["joint_max_expert_share"], 0.85)
            self.assertLessEqual(report["summary"]["continual_max_expert_share"], 0.85)


if __name__ == "__main__":
    unittest.main()
