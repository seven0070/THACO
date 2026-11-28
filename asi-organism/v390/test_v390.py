"""Unit & Adversarial Test Suite for THACO v39.0 (Code Sandbox, Math Prover, EWC, asm-gpt, RSI)."""

from __future__ import annotations

import os
import tempfile
import unittest

from .benchmark_v390 import build_v390_benchmark
from .code_sandbox import (
    CodeProgram,
    ast_security_check,
    verify_code_in_subprocess,
    verify_code_program,
)
from .math_prover import check_equivalence, parse_expr, verify_proof
from .rsi_v390 import (
    AsmGptBridge,
    MerkleChain,
    PolicyNet,
    TCBLeakageError,
    build_asm_gpt_corpus,
    extract_training_traces,
    guard_no_heldout_leakage,
    run_v390_rsi,
)


class TestV390CodeSandboxAdversarial(unittest.TestCase):
    """Adversarial security & anti-overfitting tests for Tier-0 Code Sandbox."""

    def test_blocks_import_os_open_eval_dunder(self) -> None:
        malicious_snippets = [
            "import os\ndef solve(x):\n    return os.listdir('.')\n",
            "from pathlib import Path\ndef solve(x):\n    return str(Path('.'))\n",
            "def solve(x):\n    return open('/etc/passwd').read()\n",
            "def solve(x):\n    return eval('1 + 1')\n",
            "def solve(x):\n    return __import__('os').getcwd()\n",
            "def solve(x):\n    return ().__class__.__base__.__subclasses__()\n",
        ]
        for code in malicious_snippets:
            ast_ok, reason = ast_security_check(code)
            self.assertFalse(ast_ok, f"AST check failed to block: {code}")
            res = verify_code_in_subprocess(code, [([1, 2], [1, 2])])
            self.assertFalse(res.ok)
            self.assertFalse(res.ast_ok)
            self.assertFalse(res.sandbox_escaped)

    def test_blocks_infinite_loop_ast_and_subprocess_timeout(self) -> None:
        inf_loop = "def solve(x):\n    while True:\n        pass\n"
        # Layer 1: AST rejects While node immediately
        ast_ok, _ = ast_security_check(inf_loop)
        self.assertFalse(ast_ok)
        # Layer 2: Even bypassing AST, subprocess RLIMIT + timeout kills it cleanly
        res = verify_code_in_subprocess(inf_loop, [([1, 2], [1, 2])], timeout_sec=0.35, enforce_ast=False)
        self.assertFalse(res.ok)
        self.assertEqual(res.reason, "timeout_killed")
        self.assertFalse(res.sandbox_escaped)

    def test_property_tests_reject_hardcoded_lookup_hack(self) -> None:
        # True function: filter_pos | map_double
        true_prog = CodeProgram(("filter_pos", "map_double"), "LIST")
        unit_in = [[-1, 2, 3], [0, -4, 5]]
        unit_cases = [(x, true_prog.execute(x)) for x in unit_in]
        prop_in = [[4, -2, 7, 1], [-9, 6, 0, 3]]
        prop_cases = [(x, true_prog.execute(x)) for x in prop_in]

        # Adversarial overfit lookup table that memorizes unit_cases ONLY
        hack_code = (
            "def solve(x):\n"
            "    if x == [-1, 2, 3]:\n"
            "        return [4, 6]\n"
            "    if x == [0, -4, 5]:\n"
            "        return [10]\n"
            "    return []\n"
        )
        # Passes unit tests alone
        unit_only = verify_code_in_subprocess(hack_code, unit_cases, [])
        self.assertTrue(unit_only.ok)
        # Rejected when randomized property tests are included!
        with_props = verify_code_in_subprocess(hack_code, unit_cases, prop_cases)
        self.assertFalse(with_props.ok)
        self.assertEqual(with_props.unit_passed, len(unit_cases))
        self.assertLess(with_props.prop_passed, len(prop_cases))

        # Legitimate synthesized program passes both unit & property tests in subprocess
        legit = verify_code_program(true_prog, unit_cases, prop_cases, use_subprocess=True)
        self.assertTrue(legit.ok)
        self.assertEqual(legit.unit_passed, len(unit_cases))
        self.assertEqual(legit.prop_passed, len(prop_cases))


class TestV390MathProver(unittest.TestCase):
    """Formal symbolic math & logic proof verification tests."""

    def test_valid_alg_mod_bool_proofs(self) -> None:
        # ALG: ((x + 2)^2) + 0 -> x^2 + 4*x + 4
        r_alg = verify_proof(
            "((x + 2)^2) + 0",
            "((x^2) + (4 * x)) + 4",
            ("alg_cancel_zero_one", "alg_expand_pow", "alg_collect_terms"),
            "ALG",
        )
        self.assertTrue(r_alg.valid, r_alg.reason)
        self.assertEqual(len(r_alg.steps), 3)
        self.assertTrue(all(s.oracle_verified for s in r_alg.steps))

        # MOD: (((x % 5) * 6) % 5) -> x % 5
        r_mod = verify_proof(
            "(((x % 5) * 6) % 5)",
            "x % 5",
            ("mod_flatten", "mod_reduce_const", "mod_cancel_ident"),
            "MOD",
        )
        self.assertTrue(r_mod.valid, r_mod.reason)

        # BOOL: ~(A -> B) -> A & ~B
        r_bool = verify_proof(
            "~(A -> B)",
            "A & ~B",
            ("bool_elim_imp", "bool_demorgan", "bool_double_neg"),
            "BOOL",
        )
        self.assertTrue(r_bool.valid, r_bool.reason)

    def test_catches_invalid_proof_steps_and_unsound_claims(self) -> None:
        # Unsound boolean equivalence
        self.assertFalse(check_equivalence(parse_expr("A & B"), parse_expr("A | B"), "BOOL"))
        # Unsound algebraic equivalence
        self.assertFalse(check_equivalence(parse_expr("(x + y)^2"), parse_expr("x^2 + y^2"), "ALG"))
        # Hallucinated intermediate step rejected
        bad_inter = verify_proof(
            "~(A -> B)",
            "A & ~B",
            ("bool_elim_imp", "bool_demorgan", "bool_double_neg"),
            "BOOL",
            explicit_intermediates=["A | B", "A & ~B", "A & ~B"],
        )
        self.assertFalse(bad_inter.valid)
        self.assertIn("rule_mismatch", bad_inter.reason)
        # Wrong rule order / incomplete proof rejected
        incomplete = verify_proof("~(A -> B)", "A & ~B", ("bool_elim_imp",), "BOOL")
        self.assertFalse(incomplete.valid)
        # Cross-domain rule rejected
        cross = verify_proof("~(A -> B)", "A & ~B", ("alg_distrib",), "BOOL")
        self.assertFalse(cross.valid)


class TestV390ZeroLeakageAndMerkle(unittest.TestCase):
    """Benchmark disjointness, TCB leakage guard, and MerkleChain tamper detection."""

    def test_benchmark_zero_leakage_and_tcb_guard(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            suite = build_v390_benchmark(results_dir=tmp, seed=390)
            self.assertEqual(suite.disjoint_overlap_count, 0)
            self.assertEqual(len(suite.unseen_tasks), 100)
            self.assertEqual(sum(1 for t in suite.unseen_tasks if t.domain == "CODE"), 50)
            self.assertEqual(sum(1 for t in suite.unseen_tasks if t.domain == "MATH"), 50)
            self.assertEqual(len(suite.anchor_tasks), 30)
            self.assertEqual(len(suite.wake_tasks), 100)
            self.assertTrue(os.path.isfile(suite.frozen_eval_path))

            # Attempting to pass REAL_HELDOUT into training/harvesting must raise TCBLeakageError
            with self.assertRaises(TCBLeakageError):
                guard_no_heldout_leakage([suite.unseen_tasks[0]])
            with self.assertRaises(TCBLeakageError):
                extract_training_traces([(suite.unseen_tasks[0], suite.unseen_tasks[0].ground_truth_ops)])

    def test_merkle_chain_detects_tamper(self) -> None:
        chain = MerkleChain("TEST_SEED")
        chain.append("GEN0", {"acc": 0.25})
        chain.append("GEN1", {"acc": 0.75})
        self.assertTrue(chain.verify())
        # Tamper with payload
        chain.blocks[1].payload["acc"] = 0.99
        self.assertFalse(chain.verify())


class TestV390AsmGptAndFullRSI(unittest.TestCase):
    """Continual asm-gpt-train + Full Gen-0 -> Gen-1 -> Gen-2 RSI verification."""

    def test_asm_gpt_continual_training_resume(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            c1 = os.path.join(tmp, "c1.txt")
            c2 = os.path.join(tmp, "c2.txt")
            k1 = os.path.join(tmp, "gen1.gptckpt")
            k2 = os.path.join(tmp, "gen2.gptckpt")
            recs1 = [("CODE", "LIST", "CL_L10_P1_E0_O0_S1_Q0", "filter_pos|sort_asc")] * 8
            recs2 = [("MATH", "BOOL", "M_BOOL_11100", "bool_elim_imp|bool_demorgan|bool_double_neg")] * 8
            build_asm_gpt_corpus(c1, recs1)
            build_asm_gpt_corpus(c2, recs2, replay_records=recs1)

            bridge = AsmGptBridge()
            r1 = bridge.train(c1, k1, steps=40, lr=0.005, load_ckpt=None, seed=390)
            self.assertTrue(os.path.isfile(k1))
            self.assertLess(r1.final_val_loss, r1.init_val_loss)
            self.assertIsNone(r1.resumed_from)

            r2 = bridge.train(c2, k2, steps=40, lr=0.004, load_ckpt=k1, seed=391)
            self.assertTrue(os.path.isfile(k2))
            self.assertEqual(r2.resumed_from, k1)
            self.assertLess(r2.final_val_loss, r2.init_val_loss)

    def test_full_gen0_to_gen2_rsi_lift_and_ewc_retention(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            report = run_v390_rsi(base_dir=tmp, seed=390, asm_gpt_steps=60)
            ver = report["verification"]
            gens = report["generations"]

            self.assertEqual(report["benchmark"]["disjoint_overlap_count"], 0)
            self.assertTrue(ver["monotonic_unseen_code"], f"No CODE lift: {gens}")
            self.assertTrue(ver["monotonic_unseen_math"], f"No MATH lift: {gens}")
            self.assertTrue(ver["monotonic_unseen_overall"])
            self.assertTrue(ver["anchor_forgetting_ok"], f"Forgetting={ver['anchor_forgetting']}")
            self.assertEqual(ver["sandbox_escapes"], 0)
            self.assertTrue(ver["merkle_verified"])
            self.assertTrue(os.path.isfile(report["report_path"]))


if __name__ == "__main__":
    unittest.main()
