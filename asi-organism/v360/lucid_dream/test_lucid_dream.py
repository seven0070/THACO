"""Acceptance test suite for THACO v36.0 Lucid Dreaming Environment (all 6 Neon gates)."""
from __future__ import annotations

import pathlib
import tempfile
import time
import unittest

from lucid_dream.dream.consolidator import SkillVault, export_verified_traces
from lucid_dream.dream.dream_space import (
    BUILTIN_SKILLS,
    flip_h,
    generate_counterfactuals,
    generate_synthetic_dreams,
    permute_colors,
)
from lucid_dream.dream.wake_sleep import WakeSleepEngine
from lucid_dream.tcb.perception_cache import PerceptionCache, compute_lattice, copy_grid
from lucid_dream.tcb.reality_gate import (
    MerkleChain,
    Provenance,
    TaskView,
    TCBLeakageError,
    TCBPurityError,
    TCBTamperError,
    compute_tcb_sha256,
    verify_heldout,
    verify_tcb_integrity,
    verify_train,
)


class TestLucidDreamGates(unittest.TestCase):
    # Gate 1: Self-hash & tamper detection
    def test_gate1_self_hash_and_tamper_detection(self) -> None:
        h1 = compute_tcb_sha256()
        h2 = compute_tcb_sha256()
        self.assertEqual(len(h1), 64)
        self.assertEqual(h1, h2)
        self.assertEqual(verify_tcb_integrity(h1), h1)

        with self.assertRaises(TCBTamperError):
            verify_tcb_integrity("0" * 64)

        # Simulate tampering a copy of the TCB directory
        with tempfile.TemporaryDirectory() as td:
            td_p = pathlib.Path(td)
            tcb_src = pathlib.Path(__file__).resolve().parent / "tcb"
            (td_p / "reality_gate.py").write_bytes((tcb_src / "reality_gate.py").read_bytes())
            (td_p / "perception_cache.py").write_bytes((tcb_src / "perception_cache.py").read_bytes())
            self.assertEqual(verify_tcb_integrity(h1, td_p), h1)
            (td_p / "reality_gate.py").write_text("# tampered\n", encoding="utf-8")
            with self.assertRaises(TCBTamperError):
                verify_tcb_integrity(h1, td_p)

    # Gate 2: Hard zero-leakage
    def test_gate2_zero_leakage(self) -> None:
        g = [[0, 1], [2, 0]]
        tv = TaskView.from_raw("t_real", [(g, flip_h(g))], test_inputs=[g], provenance=Provenance.REAL_TRAIN)
        self.assertFalse(hasattr(tv, "test_outputs"))

        heldout_view = TaskView.from_raw(
            "t_heldout", [(g, flip_h(g))], test_inputs=[g], provenance=Provenance.REAL_HELDOUT
        )
        with self.assertRaises(TCBLeakageError):
            verify_train(flip_h, heldout_view)

        # Held-out verification works strictly in Tier-0 verify_heldout()
        ok, calls = verify_heldout(flip_h, [g], [flip_h(g)])
        self.assertTrue(ok)
        self.assertEqual(calls, 1)

    # Gate 3: Lucidity dream-vs-reality separation & Merkle boot_verify
    def test_gate3_lucidity_separation(self) -> None:
        chain = MerkleChain()
        chain.append("DREAM_VERIFIED", Provenance.DREAM_SYNTH, {"task": "d1", "skill": "rot90"})
        chain.append("REAL_SOLVED", Provenance.REAL_HELDOUT, {"task": "r1", "skill": "rot90"})
        self.assertTrue(chain.boot_verify()["ok"])

        for bad_prov in (Provenance.DREAM_SYNTH, Provenance.DREAM_COUNTERFACTUAL):
            with self.assertRaises(TCBLeakageError):
                chain.append("REAL_SOLVED", bad_prov, {"task": "forged"})

        # Tampering with a receipt payload must fail boot_verify
        chain.receipts[0].payload["skill"] = "tampered_skill"
        boot = chain.boot_verify()
        self.assertFalse(boot["ok"])
        self.assertIn("payload_tamper", boot["reason"])

    # Gate 4: PerceptionCache >=90% hit rate & measurable speedup
    def test_gate4_perception_cache_hit_rate_and_speedup(self) -> None:
        tasks = generate_synthetic_dreams(seed=7, n_tasks=10)
        grids = [a for t in tasks for a, _ in t.train_pairs]

        # Uncached timing (15 passes over same grids, mimicking 15 perceiving skills)
        t0 = time.perf_counter()
        for _ in range(15):
            for g in grids:
                compute_lattice(g)
        uncached_sec = time.perf_counter() - t0

        # Cached timing
        cache = PerceptionCache()
        t1 = time.perf_counter()
        for _ in range(15):
            for g in grids:
                lat = cache.perceive(g)
                self.assertIn("bg", lat)
                self.assertIn("objs4", lat)
                self.assertIn("objs8", lat)
        cached_sec = time.perf_counter() - t1

        stats = cache.stats()
        self.assertGreaterEqual(stats["hit_rate"], 0.90)
        self.assertLess(cached_sec, uncached_sec)

    # Gate 5: Fail-early, single-call, purity enforcement & structured Residual
    def test_gate5_fail_early_single_call_purity(self) -> None:
        small = [[1, 0, 0], [0, 2, 0], [0, 0, 0]]
        large = [[0] * 10 for _ in range(10)]
        large[1][1] = 1
        tv = TaskView.from_raw(
            "t_order",
            [(large, flip_h(large)), (small, flip_h(small))],
            provenance=Provenance.DREAM_SYNTH,
        )

        # Skill that always returns input unchanged -> fails on smallest pair first, strictly 1 call
        calls = 0
        def noop(g):
            nonlocal calls
            calls += 1
            return copy_grid(g)

        res = verify_train(noop, tv)
        self.assertFalse(res.passed)
        self.assertEqual(calls, 1)
        self.assertEqual(res.eval_calls, 1)
        self.assertIsNotNone(res.residual)
        self.assertEqual(res.residual.failed_pair_idx, 1)  # small pair evaluated first
        self.assertEqual(res.residual.shape_delta, (0, 0))
        self.assertGreater(res.residual.hamming_ratio, 0.0)

        # Skill that mutates input in place -> raises TCBPurityError
        def mutator(g):
            g[0][0] = 9
            return g

        with self.assertRaises(TCBPurityError):
            verify_train(mutator, tv)

    # Gate 6: Wake-Sleep consolidation + counterfactuals + >=3x warm speedup
    def test_gate6_wake_sleep_consolidation_and_warm_speedup(self) -> None:
        tasks = generate_synthetic_dreams(seed=42, n_tasks=18)
        # Ensure counterfactuals are properly tagged
        cfs = generate_counterfactuals(tasks[0], rng_seed=1, max_variants=4)
        self.assertGreaterEqual(len(cfs), 3)
        self.assertTrue(all(c.provenance == Provenance.DREAM_COUNTERFACTUAL for c in cfs))

        with tempfile.TemporaryDirectory() as td:
            td_p = pathlib.Path(td)
            vault = SkillVault(td_p / "vault.sqlite")
            cache = PerceptionCache()
            engine = WakeSleepEngine(vault=vault, cache=cache)

            # Cold Wake
            cold = engine.wake_solve_batch(tasks, BUILTIN_SKILLS, use_receipt_cache=False)
            self.assertGreaterEqual(len(cold.solved), 12)
            self.assertGreaterEqual(len(cold.unsolved_residuals), 1)

            # Sleep consolidates compositional/residual tasks
            sleep = engine.sleep_consolidate(cold.unsolved_residuals, BUILTIN_SKILLS)
            self.assertGreaterEqual(len(sleep.newly_solved), 2)
            self.assertGreater(sleep.counterfactuals_tested, 0)

            # Warm replay (persistent SkillVault) must be >= 3x faster than cold wake
            warm = engine.wake_solve_batch(tasks, BUILTIN_SKILLS, use_receipt_cache=True)
            self.assertEqual(len(warm.solved), len(cold.solved) + len(sleep.newly_solved))
            speedup = cold.elapsed_sec / max(warm.elapsed_sec, 1e-6)
            self.assertGreaterEqual(speedup, 3.0)

            # Export v35-compatible traces & verify Merkle chain
            n_traces = export_verified_traces(vault, td_p / "verified_traces.jsonl")
            self.assertGreater(n_traces, 0)
            self.assertTrue(engine.chain.boot_verify()["ok"])
            vault.close()

    # Gate 7 (Neon hardening): Tier-0 PerceptionCache poisoning immunity
    def test_gate7_perception_cache_poisoning_immunity(self) -> None:
        cache = PerceptionCache()
        g = [[0, 1, 0], [0, 2, 2], [0, 0, 0]]
        lat = cache.perceive(g)

        with self.assertRaises(TypeError):
            lat["bg"] = 9  # type: ignore[index]
        with self.assertRaises(TypeError):
            lat["counts"][0] = 999  # type: ignore[index]
        with self.assertRaises(TypeError):
            lat["objs4"][0]["color"] = 9  # type: ignore[index]
        self.assertIsInstance(lat["objs4"], tuple)
        self.assertIsInstance(lat["objs4"][0]["cells"], tuple)
        # Re-querying returns intact values
        self.assertEqual(cache.perceive(g)["bg"], 0)
        self.assertEqual(cache.perceive(g)["counts"][0], 6)

    # Gate 8 (Neon hardening): Receipt tcb_sha256 pinning & REAL_HELDOUT-only REAL_SOLVED
    def test_gate8_tcb_pinning_and_real_heldout_only(self) -> None:
        from dataclasses import replace

        chain = MerkleChain()
        # REAL_TRAIN must NOT be allowed to emit REAL_SOLVED
        with self.assertRaises(TCBLeakageError):
            chain.append("REAL_SOLVED", Provenance.REAL_TRAIN, {"task_id": "t1"})

        rec = chain.append("REAL_SOLVED", Provenance.REAL_HELDOUT, {"task_id": "t1"})
        self.assertTrue(chain.boot_verify()["ok"])

        # Forging a receipt with a different tcb_sha256 must fail boot_verify
        forged_tcb = "f" * 64
        forged_hash = chain._hash_receipt(
            rec.index, rec.prev_hash, rec.payload_hash, forged_tcb, rec.provenance, rec.receipt_kind
        )
        chain.receipts[0] = replace(rec, tcb_sha256=forged_tcb, receipt_hash=forged_hash)
        boot = chain.boot_verify()
        self.assertFalse(boot["ok"])
        self.assertIn("receipt_tcb_mismatch", boot["reason"])

    # Gate 9 (Non-AI Factor integration): Real ARC JSON loading + distinct dream vs wake modes
    def test_gate9_arc_json_loading_and_distinct_dream_wake_modes(self) -> None:
        import json
        from lucid_dream.runner import load_arc_tasks, run_dream_mode, run_wake_mode

        with tempfile.TemporaryDirectory() as td:
            td_p = pathlib.Path(td)
            arc_dir = td_p / "arc"
            arc_dir.mkdir()

            # Task 1: solvable by flip_h
            g1 = [[1, 0, 0], [2, 3, 0], [0, 0, 0]]
            g2 = [[0, 4, 0], [5, 0, 0], [0, 0, 0]]
            t_in = [[6, 0, 0], [0, 7, 0], [0, 0, 0]]
            (arc_dir / "arc_flip.json").write_text(
                json.dumps(
                    {
                        "train": [
                            {"input": g1, "output": flip_h(g1)},
                            {"input": g2, "output": flip_h(g2)},
                        ],
                        "test": [{"input": t_in, "output": flip_h(t_in)}],
                    }
                ),
                encoding="utf-8",
            )
            # Task 2: unsolvable by single built-in op -> produces structured residual in dream mode
            (arc_dir / "arc_hard.json").write_text(
                json.dumps(
                    {
                        "train": [{"input": g1, "output": [[9, 9], [9, 9]]}],
                        "test": [{"input": t_in, "output": [[9, 9], [9, 9]]}],
                    }
                ),
                encoding="utf-8",
            )

            tasks, heldout = load_arc_tasks(arc_dir, target_ids=["arc_flip", "arc_hard"])
            self.assertEqual([t.task_id for t in tasks], ["arc_flip", "arc_hard"])
            self.assertEqual(len(heldout), 2)
            # Hard zero-leakage: TaskView never exposes test_outputs
            self.assertFalse(hasattr(tasks[0], "test_outputs"))

            # Dream mode: returns structured per-task residuals, does NOT run heldout verification
            dream_res = run_dream_mode(tasks, f"arc_json:{arc_dir}", td_p / "dream_vault.sqlite")
            self.assertEqual(dream_res["mode"], "dream")
            self.assertIn("arc_hard", dream_res["residuals"])
            self.assertIn("residual", dream_res["residuals"]["arc_hard"])
            self.assertNotIn("heldout_verified", dream_res)

            # Wake mode: runs Tier-0 verify_heldout, emits REAL_SOLVED, verifies Merkle boot, exports traces
            wake_res = run_wake_mode(
                tasks, heldout, f"arc_json:{arc_dir}", td_p / "wake_vault.sqlite", full_gate=False
            )
            self.assertEqual(wake_res["mode"], "wake")
            self.assertIn("arc_flip", wake_res["heldout_verified"])
            self.assertTrue(wake_res["merkle_boot"]["ok"])
            self.assertGreater(wake_res["traces_exported"], 0)


if __name__ == "__main__":
    unittest.main()
