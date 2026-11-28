"""Unit and adversarial verification suite for THACO v38.0 Wake-Sleep Macro RSI Engine."""

from __future__ import annotations

import json
import os
import tempfile
import unittest

import numpy as np

from v370.dsl import ALL_OPS, GRID_OPS, SEQ_OPS, Program, compute_dsl_sha256
from v370.neural import build_training_corpus
from v370.tcb import (
    MerkleChain,
    TCBLeakageError,
    TCBTamperError,
    compute_tcb_sha256,
    make_task_view,
    verify_tcb_integrity,
)

from .library_learner import MacroLibrary, discover_macro_library
from .rsi_v380 import MacroAsmGptBridge, MacroPolicyNet, MacroTrainingExample, run_v380_rsi
from .unseen_deep_suite import generate_or_load_deep_suite, load_arc_agi_tasks


class TestV380WakeSleepMacroRSI(unittest.TestCase):
    def test_mdl_macro_discovery_and_frozen_atomic_dsl(self) -> None:
        dsl_before = compute_dsl_sha256()
        self.assertEqual(len(ALL_OPS), 20)
        self.assertEqual(len(GRID_OPS), 12)
        self.assertEqual(len(SEQ_OPS), 8)

        # Synthetic wake corpus with recurring 2-op and 3-op patterns
        progs = [
            Program("GRID", ("crop_nonbg", "gravity_down", "rot90")),
            Program("GRID", ("crop_nonbg", "gravity_down", "flip_h")),
            Program("GRID", ("rot180", "crop_nonbg", "gravity_down")),
            Program("GRID", ("crop_nonbg", "gravity_down", "recolor_shift")),
            Program("GRID", ("crop_nonbg", "gravity_down", "border_frame")),
            Program("GRID", ("crop_nonbg", "rot90", "border_frame", "flip_v")),
            Program("GRID", ("crop_nonbg", "rot90", "border_frame", "rot180")),
            Program("GRID", ("flip_h", "crop_nonbg", "rot90", "border_frame")),
            Program("GRID", ("transpose", "crop_nonbg", "rot90", "border_frame")),
            Program("SEQ", ("scale2", "add1", "reverse")),
            Program("SEQ", ("scale2", "add1", "mod5")),
            Program("SEQ", ("diff", "scale2", "add1")),
            Program("SEQ", ("reverse", "scale2", "add1")),
            Program("SEQ", ("abs_val", "scale2", "add1")),
        ]

        lib = discover_macro_library(progs, max_macros_per_domain=4, min_occurrences=3, version=1)
        dsl_after = compute_dsl_sha256()
        self.assertEqual(dsl_before, dsl_after)
        self.assertEqual(lib.dsl_sha256, dsl_before)
        self.assertGreaterEqual(len(lib.macros), 3)
        self.assertGreater(lib.corpus_compression_ratio, 1.0)
        self.assertGreater(lib.total_mdl_compression_ratio, 1.0)

        # Verify lossless rewrite -> atomic expansion round-trip
        for p in progs:
            rewritten = lib.rewrite_program(p.domain, p.ops)
            expanded = lib.expand_to_atomic(p.domain, rewritten)
            self.assertEqual(expanded, p.ops)
            self.assertLessEqual(len(rewritten), len(p.ops))

        # Cross-domain macro expansion must be rejected
        grid_macro = next(m for m in lib.macros if m.domain == "GRID")
        with self.assertRaises(ValueError):
            lib.expand_action(grid_macro.name, "SEQ")

    def test_deep_benchmark_zero_leakage_and_arc_loader(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            frozen = os.path.join(td, "eval_frozen_v380_120.json")
            suite = generate_or_load_deep_suite(frozen, seed=380001)
            self.assertEqual(len(suite.unseen_tasks), 120)
            self.assertEqual(len(suite.anchor_tasks), 40)
            self.assertEqual(len(suite.wake_tasks), 120)
            self.assertEqual(suite.disjoint_overlap_count, 0)
            self.assertTrue(all(3 <= len(t.program_ops) <= 5 for t in suite.unseen_tasks))

            # Verify REAL_HELDOUT leakage is strictly blocked
            with self.assertRaises(TCBLeakageError):
                make_task_view(suite.unseen_tasks[0], allow_heldout=False)

            view = make_task_view(suite.unseen_tasks[0], allow_heldout=True)
            self.assertFalse(hasattr(view, "test_outputs"))
            self.assertFalse(hasattr(view, "program_ops"))

            # Verify optional ARC-AGI-2 JSON loader
            arc_dir = os.path.join(td, "arc_sample")
            os.makedirs(arc_dir, exist_ok=True)
            arc_payload = {
                "train": [
                    {"input": [[1, 0], [0, 2]], "output": [[0, 1], [2, 0]]},
                    {"input": [[3, 4], [0, 0]], "output": [[4, 3], [0, 0]]},
                ],
                "test": [
                    {"input": [[5, 0], [0, 6]], "output": [[0, 5], [6, 0]]},
                ],
            }
            with open(os.path.join(arc_dir, "sample01.json"), "w", encoding="utf-8") as f:
                json.dump(arc_payload, f)
            arc_tasks = load_arc_agi_tasks(arc_dir)
            self.assertEqual(len(arc_tasks), 1)
            self.assertEqual(arc_tasks[0].domain, "GRID")
            self.assertEqual(arc_tasks[0].split, "REAL_HELDOUT")

    def test_policy_macro_expansion_ewc_preserves_anchors(self) -> None:
        empty_lib = MacroLibrary.empty(version=0)
        net = MacroPolicyNet(library=empty_lib, seed=11)

        anchor_exs = []
        for i in range(4):
            f = np.zeros(32, dtype=np.float32)
            f[0] = 1.0
            f[4 + i] = 1.0
            anchor_exs.append(
                MacroTrainingExample(
                    features=f,
                    action_idx=net.action_to_idx[GRID_OPS[i]],
                    domain="GRID",
                    is_anchor=True,
                )
            )

        net.train_supervised(anchor_exs, epochs=100, lr=0.02, seed=11)
        net.compute_diagonal_fisher(anchor_exs)

        progs = [Program("GRID", ("crop_nonbg", "gravity_down", "rot90"))] * 5
        macro_lib = discover_macro_library(progs, max_macros_per_domain=2, min_occurrences=3, version=1)
        net.expand_for_library(macro_lib, seed=12)
        self.assertGreater(len(net.actions), 20)

        macro_name = macro_lib.macros[0].name
        new_feat = np.zeros(32, dtype=np.float32)
        new_feat[0] = 1.0
        new_feat[12] = 1.0
        new_exs = [
            MacroTrainingExample(
                features=new_feat,
                action_idx=net.action_to_idx[macro_name],
                domain="GRID",
                is_anchor=False,
            )
        ]

        net.train_supervised(new_exs, anchor_replay=anchor_exs, epochs=80, lr=0.01, ewc_lambda=15.0, seed=12)
        for ex in anchor_exs:
            lp = net.predict_log_probs(ex.features, "GRID")
            self.assertEqual(int(np.argmax(lp)), ex.action_idx)
        # Also verify the expanded macro head learned its new feature
        lp_new = net.predict_log_probs(new_feat, "GRID")
        self.assertEqual(int(np.argmax(lp_new)), net.action_to_idx[macro_name])

    def test_asm_gpt_continual_save_load_with_macros(self) -> None:
        progs = [
            Program("GRID", ("crop_nonbg", "gravity_down", "rot90")),
            Program("GRID", ("crop_nonbg", "gravity_down", "flip_h")),
            Program("GRID", ("crop_nonbg", "gravity_down", "recolor_shift")),
            Program("GRID", ("crop_nonbg", "gravity_down", "border_frame")),
        ]
        lib = discover_macro_library(progs, max_macros_per_domain=2, min_occurrences=3, version=1)
        macro_name = lib.macros[0].name

        with tempfile.TemporaryDirectory() as td:
            bridge = MacroAsmGptBridge(layers=2, dim=64, heads=4, hidden=128, batch=4, seq=64, threads=2)
            c1 = os.path.join(td, "c1.txt")
            c2 = os.path.join(td, "c2.txt")
            k1 = os.path.join(td, "gen1.gptckpt")
            k2 = os.path.join(td, "gen2.gptckpt")

            rec1 = [("GRID", "G_CR_B0_G1_C0", "crop_nonbg|gravity_down|rot90")]
            rec2 = [("GRID", "G_CR_B0_G1_C0", f"{macro_name}|rot90")]
            build_training_corpus(c1, rec1, v35_traces_path=None)
            build_training_corpus(c2, rec2, replay_records=rec1, v35_traces_path=None)

            r1 = bridge.train(c1, k1, steps=25, lr=0.005, load_ckpt=None, seed=42)
            r2 = bridge.train(c2, k2, steps=25, lr=0.003, load_ckpt=k1, seed=43)

            self.assertNotEqual(r1.ckpt_sha256, r2.ckpt_sha256)
            self.assertEqual(r2.resumed_from, k1)
            cands = bridge.sample_macro_candidates("GRID", "G_CR_B0_G1_C0", lib, max_candidates=3, seed=42)
            self.assertIsInstance(cands, list)

    def test_merkle_boot_verify_and_tamper_detection(self) -> None:
        tcb_sha = compute_tcb_sha256()
        dsl_sha = compute_dsl_sha256()
        verify_tcb_integrity(tcb_sha, dsl_sha)

        chain = MerkleChain(tcb_sha256=tcb_sha, dsl_sha256=dsl_sha)
        chain.append(0, "a" * 64, "NONE_GEN0", 0.05, 1.0, True)
        chain.append(1, "b" * 64, "c" * 64, 0.45, 1.0, True)
        chain.append(2, "d" * 64, "e" * 64, 0.72, 1.0, True)
        self.assertTrue(chain.boot_verify())

        chain.blocks[2].unseen_acc = 0.99
        with self.assertRaises(TCBTamperError):
            chain.boot_verify()

    def test_end_to_end_gen0_lt_gen1_lt_gen2_with_macros(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            report = run_v380_rsi(
                base_dir=td,
                seed=380,
                asm_steps_gen1=40,
                asm_steps_gen2=35,
                policy_epochs=60,
            )
            receipts = report["integrity_receipts"]
            summary = report["summary"]

            self.assertEqual(receipts["disjoint_overlap_count"], 0)
            self.assertTrue(receipts["merkle_boot_verified"])
            self.assertTrue(receipts["dsl_frozen_verified"])
            self.assertEqual(summary["distinct_policy_ckpts"], 3)
            self.assertEqual(summary["distinct_asm_gpt_ckpts"], 2)
            self.assertGreater(summary["macros_discovered"], 0)
            self.assertGreater(summary["corpus_compression_ratio"], 1.0)
            self.assertGreater(summary["total_mdl_compression_ratio"], 1.0)
            self.assertGreater(summary["unseen_acc_gen1_pct"], summary["unseen_acc_gen0_pct"])
            self.assertGreater(summary["unseen_acc_gen2_pct"], summary["unseen_acc_gen1_pct"])
            self.assertLessEqual(summary["max_anchor_forgetting_pct"], 1.0)


if __name__ == "__main__":
    unittest.main()
