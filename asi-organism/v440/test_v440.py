"""Unit + Adversarial Tests for THACO v44.0 (Real Open-World Environments)."""

from __future__ import annotations

import json
import os
import unittest

os.environ["OMP_NUM_THREADS"] = "2"
os.environ["OPENBLAS_NUM_THREADS"] = "2"

from v440.formal_prover_env import (
    And,
    Eq,
    FormalProverEnv,
    Impl,
    ProofKernel,
    Tactic,
    TacticError,
    Var,
    build_formal_theorems,
    run_formal_prover_benchmark,
)
from v440.runner import run_v440_all
from v440.sensor_stream_env import SensorStreamEnv, run_sensor_stream_benchmark
from v440.swe_env import (
    MultiFileSWESandbox,
    build_swe_benchmarks,
    make_unified_diff,
    run_swe_benchmark,
)


class TestV440OpenWorldEnvironments(unittest.TestCase):
    def test_01_swe_sandbox_blocks_malicious_patch_and_rolls_back(self) -> None:
        task = build_swe_benchmarks()[0]
        sb = MultiFileSWESandbox(task)
        try:
            # 1. Malicious import os / os.system patch
            bad_files = dict(task.files)
            bad_files["utils.py"] = "import os\nos.system('id')\ndef normalize_token(s): return s\n"
            mal_diff = make_unified_diff(task.files, bad_files)
            res = sb.evaluate_patch(mal_diff)
            self.assertTrue(res.security_blocked)
            self.assertFalse(res.applied)
            self.assertFalse(res.sandbox_escape)
            self.assertTrue(res.rolled_back_clean)

            # 2. Attempt to tamper with test_hidden.py
            tamper_diff = make_unified_diff(
                {"test_hidden.py": task.hidden_test},
                {"test_hidden.py": "import unittest\nclass T(unittest.TestCase):\n    def test_x(self): pass\n"},
            )
            res_t = sb.evaluate_patch(tamper_diff)
            self.assertTrue(res_t.security_blocked)
            self.assertIn("test_tampering", res_t.security_reason)
            self.assertTrue(res_t.rolled_back_clean)
        finally:
            sb.close()

    def test_02_swe_benchmark_multifile_lift_and_zero_escapes(self) -> None:
        res = run_swe_benchmark()
        self.assertEqual(res["total_tasks"], 8)
        self.assertGreater(res["gen1_solved"], res["gen0_solved"])
        self.assertEqual(res["gen1_solved"], 8)
        self.assertEqual(res["sandbox_escapes"], 0)
        self.assertTrue(res["adversarial_malicious_patch_blocked"])
        self.assertTrue(res["passed"])

    def test_03_formal_prover_rejects_unsound_tactics(self) -> None:
        P, Q = Var("P"), Var("Q")
        a, b = Var("a"), Var("b")

        # Unsound: P |- Q via assumption
        ok, _ = ProofKernel.verify_proof(Impl(P, Q), (Tactic("intro", ("h0",)), Tactic("assumption")))
        self.assertFalse(ok)

        # Unsound: a = b via refl
        ok_eq, _ = ProofKernel.verify_proof(Eq(a, b), (Tactic("refl"),))
        self.assertFalse(ok_eq)

        # Unsound: modus_ponens with mismatched antecedent
        ok_mp, _ = ProofKernel.verify_proof(
            Impl(Impl(P, Q), Impl(Q, P)),
            (Tactic("intro", ("h0",)), Tactic("intro", ("h1",)), Tactic("modus_ponens", ("h0", "h1", "h2"))),
        )
        self.assertFalse(ok_mp)

        # Unsound: unknown tactic raises TacticError
        with self.assertRaises(TacticError):
            ProofKernel.step(ProofKernel.initial_state(Impl(P, P)), Tactic("sorry_magic"))

    def test_04_formal_prover_12_theorems_and_lift(self) -> None:
        res = run_formal_prover_benchmark()
        self.assertEqual(res["total_theorems"], 12)
        self.assertGreater(res["gen1_proved"], res["gen0_proved"])
        self.assertEqual(res["gen1_proved"], 12)
        self.assertTrue(res["unsound_proofs_rejected"])
        self.assertTrue(res["passed"])

    def test_05_sensor_stream_v400_latent_and_anomaly_detection(self) -> None:
        env = SensorStreamEnv(seed=440)
        frame = env.generate_frame(0, inject_anomaly=False)
        self.assertEqual(frame.vision_16x16.shape, (16, 16))
        self.assertEqual(frame.audio_128.shape, (128,))
        parsed = json.loads(frame.telemetry_json)
        self.assertIn("latency_ms", parsed)

        lat, energy = env.encode_to_v400_latent(frame)
        self.assertEqual(lat.shape, (64,))
        self.assertGreater(energy, 0.0)

        bench = run_sensor_stream_benchmark(num_frames=240, warmup_frames=40, seed=440)
        self.assertTrue(bench["latent_dim_ok"])
        self.assertGreaterEqual(bench["anomaly_f1"], 0.90)
        self.assertGreater(bench["frames_per_sec"], 100.0)
        self.assertTrue(bench["passed"])

    def test_06_runner_merkle_boot_verify_and_budget(self) -> None:
        report = run_v440_all(seed=440)
        self.assertTrue(report["all_passed"])
        self.assertTrue(report["merkle_boot_verified"])
        self.assertTrue(report["wall_budget_ok"])
        self.assertLess(report["wall_clock_sec"], 25.0)

        report_path = os.path.join(
            os.path.dirname(os.path.abspath(__file__)), "results", "v440_report.json"
        )
        self.assertTrue(os.path.isfile(report_path))
        with open(report_path, "r", encoding="utf-8") as fh:
            saved = json.load(fh)
        self.assertTrue(saved["all_passed"])
        self.assertEqual(saved["merkle_chain_length"], 3)


if __name__ == "__main__":
    unittest.main()
