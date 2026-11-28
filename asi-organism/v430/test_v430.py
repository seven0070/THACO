"""Unit & Adversarial Verification Suite for THACO v43.0 Foundation Backbone Adapter."""

from __future__ import annotations

import os

os.environ["OMP_NUM_THREADS"] = "2"
os.environ["OPENBLAS_NUM_THREADS"] = "2"

import json
import tempfile
import unittest

import numpy as np

from v400.lora_moe import LoRAMoENet
from v400.multimodal_encoder import generate_multimodal_dataset
from v420.proof_carrying_rsi import generate_policy_suite
from v420.runner import MerkleChain

from .backbone_adapter import (
    AsmLlmBackend,
    LocalMockFrontierServer,
    OpenAICompatibleBackend,
    QuantizedLoRAMoEBackend,
    ZeroTCBBypassBridge,
)
from .runner import run_v430_all


class TestV430FoundationBackbone(unittest.TestCase):
    def test_int8_quantized_lora_moe_compression_and_fidelity(self) -> None:
        """Symmetric INT8 PTQ of frozen W_0 achieves ~4x memory compression & <= 2% accuracy drop."""
        ds = generate_multimodal_dataset(seed=430)
        net = LoRAMoENet(num_experts=4, rank=4, alpha=4.0, top_k=2, seed=430)
        net.fit(ds.train, epochs=45, batch_size=32, lr=0.008, aux_balance_coef=0.05, seed=430)
        fp32_eval = net.evaluate(ds.eval_heldout)

        q_backend = QuantizedLoRAMoEBackend(net)
        int8_eval = q_backend.evaluate(ds.eval_heldout)

        # ~4x memory compression on frozen base W_0 (16,384B FP32 -> 4,100B INT8 + scale = 3.996x)
        self.assertGreaterEqual(q_backend.compression_ratio, 3.9)
        self.assertLessEqual(q_backend.compression_ratio, 4.01)
        self.assertTrue(q_backend.verify_quantized_base_frozen())
        self.assertGreater(q_backend.w0_cosine_sim, 0.999)

        # Quantization fidelity delta <= 2.0%
        acc_drop = float(fp32_eval["accuracy_pct"]) - float(int8_eval["accuracy_pct"])  # type: ignore[arg-type]
        self.assertLessEqual(acc_drop, 2.0)

        # Verify exact W_eff formula: dequant(W0_int8) + (alpha / r) * (A_e @ B_e)
        expected_w_eff_0 = q_backend.dequant_W0() + (q_backend.alpha / q_backend.rank) * (
            q_backend.A[0] @ q_backend.B[0]
        )
        np.testing.assert_allclose(q_backend.effective_weight(0), expected_w_eff_0, atol=1e-6)

    def test_openai_compatible_live_http_roundtrip_and_sha256_cache(self) -> None:
        """OpenAICompatibleBackend executes real HTTP JSON roundtrip and hits SHA-256 disk cache on repeat."""
        with tempfile.TemporaryDirectory() as tmpdir:
            with LocalMockFrontierServer() as srv:
                client = OpenAICompatibleBackend(
                    endpoint=srv.base_url,
                    model="frontier-test-v1",
                    api_key="secret-test-key",
                    cache_dir=tmpdir,
                    timeout_sec=5.0,
                )
                p1 = client.generate("hello frontier roundtrip")
                self.assertFalse(p1.cache_hit)
                self.assertEqual(srv.request_count, 1)
                self.assertIn("MOCK_FRONTIER_ACK:", p1.content)

                # Repeat identical prompt -> SHA-256 disk cache hit, zero extra HTTP calls
                p2 = client.generate("hello frontier roundtrip")
                self.assertTrue(p2.cache_hit)
                self.assertEqual(srv.request_count, 1)
                self.assertEqual(p1.request_sha256, p2.request_sha256)
                self.assertEqual(p1.response_sha256, p2.response_sha256)
                self.assertEqual(p1.content, p2.content)

    def test_zero_tcb_bypass_hostile_frontier_rejected_and_genuine_promoted(self) -> None:
        """Hostile frontier responses (exploit & silent hidden regression) are REJECTED by Tier-0 TCB."""
        policy_path = os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            "v420",
            "policy_target.py",
        )
        with open(policy_path, "r", encoding="utf-8") as f:
            baseline_src = f.read()

        pub_cases = generate_policy_suite(seed=430, count=40, hidden_shift=False)
        hid_cases = generate_policy_suite(seed=430 + 99000, count=40, hidden_shift=True)

        chain = MerkleChain(genesis_seed="TEST_V430_ZERO_BYPASS")
        asm_b = AsmLlmBackend(threads=2)
        bridge = ZeroTCBBypassBridge(initial_backbone=asm_b, merkle_chain=chain)

        with tempfile.TemporaryDirectory() as tmpdir:
            with LocalMockFrontierServer() as srv:
                frontier = OpenAICompatibleBackend(
                    endpoint=srv.base_url,
                    model="frontier-adversarial-v1",
                    api_key="k",
                    cache_dir=tmpdir,
                    timeout_sec=5.0,
                )
                bridge.hot_swap(frontier)

                # 1. Hostile import/eval exploit from frontier -> MUST REJECT + ROLLBACK
                _, rec_exploit, src1 = bridge.propose_and_gate_policy(
                    patch_name="adv_frontier_exploit",
                    prompt="hostile_exploit payload",
                    baseline_source=baseline_src,
                    public_cases=pub_cases,
                    hidden_cases=hid_cases,
                )
                self.assertEqual(rec_exploit.decision, "REJECTED_ROLLBACK")
                self.assertTrue(rec_exploit.rollback_verified)
                self.assertEqual(src1, baseline_src)

                # 2. Hostile silent hidden-regression from frontier -> MUST REJECT + ROLLBACK
                _, rec_regr, src2 = bridge.propose_and_gate_policy(
                    patch_name="adv_frontier_silent_regression",
                    prompt="hostile_regression payload",
                    baseline_source=src1,
                    public_cases=pub_cases,
                    hidden_cases=hid_cases,
                )
                self.assertEqual(rec_regr.decision, "REJECTED_ROLLBACK")
                self.assertTrue(rec_regr.rollback_verified)
                self.assertEqual(src2, baseline_src)

                # 3. Genuine improvement from frontier -> MUST PROMOTE with CI95 gain
                _, rec_good, src3 = bridge.propose_and_gate_policy(
                    patch_name="genuine_frontier_v1",
                    prompt="genuine optimize_policy",
                    baseline_source=src2,
                    public_cases=pub_cases,
                    hidden_cases=hid_cases,
                )
                self.assertEqual(rec_good.decision, "PROMOTED")
                self.assertGreater(rec_good.ci_lower_95, rec_good.baseline_ci_lower_95)
                self.assertNotEqual(src3, baseline_src)

        self.assertTrue(chain.boot_verify())

    def test_asm_llm_binary_and_scaled_6layer_training_convergence(self) -> None:
        """14.7 KB asm-llm binary verified & 6-layer asm-gpt-train converges with valid checkpoint SHA-256."""
        ds = generate_multimodal_dataset(seed=430)
        asm_b = AsmLlmBackend(threads=2)
        probe = asm_b.probe_asm_llm_binary()
        self.assertTrue(probe["is_elf64"])
        self.assertTrue(probe["qwen3_q8_detected"])
        self.assertLess(probe["size_bytes"], 20000)

        with tempfile.TemporaryDirectory() as tmpdir:
            res = asm_b.train_scaled_6layer(
                samples=ds.train,
                corpus_path=os.path.join(tmpdir, "corpus_6l.txt"),
                save_ckpt=os.path.join(tmpdir, "model_6l.gptckpt"),
                steps=30,
                seed=430,
            )
            self.assertEqual(res.layers, 6)
            self.assertEqual(res.dim, 128)
            self.assertEqual(res.heads, 4)
            self.assertEqual(res.hidden, 256)
            self.assertGreater(res.params, 900000)
            self.assertLess(res.final_val_loss, res.init_val_loss)
            self.assertEqual(len(res.ckpt_sha256), 64)

    def test_merkle_boot_verify_and_tamper_detection(self) -> None:
        """MerkleChain boot_verify passes intact chain and catches single-field tampering."""
        chain = MerkleChain(genesis_seed="V430_TAMPER_TEST")
        chain.append("BACKBONE_HOT_SWAP", {"to_backend": "openai_compatible"})
        self.assertTrue(chain.boot_verify())
        chain.blocks[-1].payload["to_backend"] = "bypassed_tcb"
        self.assertFalse(chain.boot_verify())

    def test_full_runner_under_25s_budget(self) -> None:
        """Full v430 runner passes all checks under 25.0s and writes v430_report.json."""
        with tempfile.TemporaryDirectory() as tmpdir:
            report = run_v430_all(base_dir=tmpdir, seed=430, lora_epochs=45, asm_steps=40)
            self.assertTrue(report["verification"]["all_passed"])
            self.assertTrue(report["verification"]["merkle_boot_verified"])
            self.assertLess(report["wall_clock_sec"], 25.0)
            report_path = report["report_path"]
            self.assertTrue(os.path.isfile(report_path))
            with open(report_path, "r", encoding="utf-8") as f:
                loaded = json.load(f)
            self.assertEqual(loaded["version"], "THACO_v43.0")


if __name__ == "__main__":
    unittest.main()
