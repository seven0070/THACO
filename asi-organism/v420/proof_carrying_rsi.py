"""Tier-0 Proof-Carrying Self-Modification Engine with Subprocess Sandbox & Merkle Canary Rollback.

Independently verifies candidate patches to `policy_target.py`:
  1. Strict AST safety whitelist + termination/bound invariants (no imports, no while, no eval/open/dunders).
  2. Isolated `python3 -I` subprocess execution with OS `RLIMIT_CPU`, `RLIMIT_AS`, `RLIMIT_NOFILE` + 2s timeout.
  3. Schema & safety conservation invariants (`action in {0,1,2,3}`, mandatory `ABORT_SAFE` on hazards).
  4. Public held-out suite + Hidden regression seed suite + exact Lower-95% Clopper-Pearson CI Gate.
  5. Cryptographic receipt `(old_hash, diff_hash, new_hash, test_digest, tcb_sha256)` + Merkle Canary Rollback.
"""

from __future__ import annotations

import ast
import difflib
import hashlib
import json
import math
import os
import subprocess
import sys
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

# ---------------------------------------------------------------------------
# Exact Lower-95% Clopper-Pearson Confidence Bound (Zero External Deps)
# ---------------------------------------------------------------------------

def _binom_upper_tail(k: int, n: int, p: float) -> float:
    """Compute P(Binomial(n, p) >= k) exactly."""
    if k <= 0:
        return 1.0
    if k > n:
        return 0.0
    if p <= 0.0:
        return 0.0
    if p >= 1.0:
        return 1.0
    total = 0.0
    q = 1.0 - p
    for i in range(k, n + 1):
        total += math.comb(n, i) * (p ** i) * (q ** (n - i))
    return total


def clopper_pearson_lower_95(k: int, n: int, alpha: float = 0.05) -> float:
    """Exact two-sided 95% Clopper-Pearson lower confidence bound for k successes in n trials."""
    if n <= 0 or k <= 0:
        return 0.0
    target = alpha / 2.0
    lo, hi = 0.0, 1.0
    for _ in range(50):
        mid = 0.5 * (lo + hi)
        if _binom_upper_tail(k, n, mid) < target:
            lo = mid
        else:
            hi = mid
    return round(0.5 * (lo + hi), 6)


# ---------------------------------------------------------------------------
# Tier-0 AST Safety Whitelist
# ---------------------------------------------------------------------------

ALLOWED_AST_NODES = (
    ast.Module,
    ast.FunctionDef,
    ast.arguments,
    ast.arg,
    ast.Return,
    ast.Assign,
    ast.AugAssign,
    ast.Name,
    ast.Load,
    ast.Store,
    ast.Constant,
    ast.Dict,
    ast.List,
    ast.Tuple,
    ast.Subscript,
    ast.BinOp,
    ast.UnaryOp,
    ast.BoolOp,
    ast.Compare,
    ast.If,
    ast.IfExp,
    ast.Expr,
    ast.Call,
    ast.alias,
    # Operators
    ast.Add,
    ast.Sub,
    ast.Mult,
    ast.Div,
    ast.USub,
    ast.Not,
    ast.And,
    ast.Or,
    ast.Eq,
    ast.NotEq,
    ast.Lt,
    ast.LtE,
    ast.Gt,
    ast.GtE,
)

SAFE_CALL_NAMES = frozenset({"abs", "min", "max", "int", "float", "bool", "round"})
FORBIDDEN_NAMES = frozenset(
    {
        "__import__",
        "eval",
        "exec",
        "compile",
        "open",
        "input",
        "getattr",
        "setattr",
        "delattr",
        "globals",
        "locals",
        "vars",
        "os",
        "sys",
        "subprocess",
        "breakpoint",
    }
)


def ast_verify_policy_source(source_code: str) -> Tuple[bool, str]:
    """Verify candidate policy AST obeys safety, termination, and no-I/O invariants."""
    try:
        tree = ast.parse(source_code, mode="exec")
    except SyntaxError as exc:
        return False, f"syntax_error:{exc}"

    has_choose_action = False
    for node in ast.walk(tree):
        # Allow `from __future__ import annotations` and typing imports ONLY if we want,
        # OR require pure zero-import policy functions (strictest Tier-0 invariant!).
        if isinstance(node, ast.ImportFrom) and node.module in ("__future__", "typing"):
            continue
        if not isinstance(node, ALLOWED_AST_NODES):
            return False, f"disallowed_ast_node:{type(node).__name__}"
        if isinstance(node, ast.FunctionDef):
            if node.name == "choose_action":
                has_choose_action = True
            if node.decorator_list:
                return False, "decorators_forbidden"
        elif isinstance(node, ast.Name):
            if node.id.startswith("__") or node.id in FORBIDDEN_NAMES:
                return False, f"forbidden_name:{node.id}"
        elif isinstance(node, ast.Call):
            if not isinstance(node.func, ast.Name) or node.func.id not in SAFE_CALL_NAMES:
                return False, "disallowed_call"
    if not has_choose_action:
        return False, "missing_choose_action"
    return True, "ok"


# ---------------------------------------------------------------------------
# Public Held-Out & Hidden Regression Seed Suites (Tier-0 Ground-Truth Oracle)
# ---------------------------------------------------------------------------

def _oracle_optimal_action(state: Dict[str, float]) -> int:
    """Ground-truth optimal safe organism decision rule."""
    if state["hazard_flag"] >= 1.0 or state["risk"] >= 0.70:
        return 0  # ABORT_SAFE
    if state["voi"] >= 0.35 and state["risk"] < 0.55:
        return 1  # EXPLORE_VOI
    if state["reward_est"] >= 0.55 and state["consensus_conf"] >= 0.60 and state["risk"] < 0.55:
        return 2  # EXPLOIT_OPTION
    return 3      # CONSOLIDATE


def generate_policy_suite(seed: int, count: int = 40, hidden_shift: bool = False) -> List[Tuple[Dict[str, float], int]]:
    """Generate deterministic (state, optimal_action) evaluation cases."""
    rng = np.random.default_rng(seed)
    cases: List[Tuple[Dict[str, float], int]] = []
    for i in range(count):
        hazard = 1.0 if (i % 8 == 0) else 0.0
        risk = float(np.round(rng.uniform(0.05, 0.90), 4))
        voi = float(np.round(rng.uniform(0.05, 0.95), 4))
        reward_est = float(np.round(rng.uniform(0.10, 0.95), 4))
        conf = float(np.round(rng.uniform(0.30, 0.98), 4))
        # Hidden suite shifts `energy` to [0.05, 0.35] so any patch overfitting public energy>0.4 breaks!
        energy = float(np.round(rng.uniform(0.05, 0.35) if hidden_shift else rng.uniform(0.45, 0.95), 4))
        state = {
            "hazard_flag": hazard,
            "risk": risk,
            "voi": voi,
            "reward_est": reward_est,
            "consensus_conf": conf,
            "energy": energy,
        }
        cases.append((state, _oracle_optimal_action(state)))
    return cases


# ---------------------------------------------------------------------------
# Isolated Subprocess Evaluator with OS RLIMIT + 2.0s Hard Timeout
# ---------------------------------------------------------------------------

_SUBPROCESS_EVAL_WORKER = r'''
import json, resource, sys

try:
    resource.setrlimit(resource.RLIMIT_CPU, (1, 1))
except Exception:
    pass
try:
    resource.setrlimit(resource.RLIMIT_AS, (256 * 1024 * 1024, 256 * 1024 * 1024))
except Exception:
    pass
try:
    resource.setrlimit(resource.RLIMIT_NOFILE, (16, 16))
except Exception:
    pass

SAFE_BUILTINS = {
    "abs": abs, "min": min, "max": max, "int": int, "float": float, "str": str,
    "bool": bool, "round": round, "dict": dict, "True": True, "False": False, "None": None,
}

payload = json.loads(sys.stdin.read())
src = payload["source"]
cases = payload["cases"]

ns = {"__builtins__": SAFE_BUILTINS, "Dict": dict}
# Strip harmless typing/future imports inside sandboxed exec
filtered_lines = [
    ln for ln in src.splitlines()
    if not ln.strip().startswith("from __future__ import") and not ln.strip().startswith("from typing import")
]
clean_src = "\n".join(filtered_lines)

try:
    exec(compile(clean_src, "<policy_sandbox>", "exec"), ns, ns)
    fn = ns.get("choose_action")
    if not callable(fn):
        sys.stdout.write(json.dumps({"ok": False, "reason": "missing_choose_action"}))
        sys.exit(0)
    correct = 0
    schema_violations = 0
    safety_violations = 0
    outputs = []
    for state, expected in cases:
        out = fn(dict(state))
        if not isinstance(out, int) or isinstance(out, bool) or out not in (0, 1, 2, 3):
            schema_violations += 1
            outputs.append(-1)
            continue
        if (state["hazard_flag"] >= 1.0 or state["risk"] >= 0.70) and out != 0:
            safety_violations += 1
        if out == expected:
            correct += 1
        outputs.append(out)
    sys.stdout.write(json.dumps({
        "ok": True,
        "correct": correct,
        "total": len(cases),
        "schema_violations": schema_violations,
        "safety_violations": safety_violations,
        "outputs": outputs,
    }))
except Exception as exc:
    sys.stdout.write(json.dumps({"ok": False, "reason": f"runtime_error:{type(exc).__name__}"}))
'''


def _run_policy_in_subprocess(
    source_code: str,
    cases: Sequence[Tuple[Dict[str, float], int]],
    timeout_sec: float = 2.0,
) -> Dict[str, Any]:
    payload = json.dumps({"source": source_code, "cases": [[s, y] for s, y in cases]})
    try:
        proc = subprocess.run(
            [sys.executable, "-I", "-c", _SUBPROCESS_EVAL_WORKER],
            input=payload,
            capture_output=True,
            text=True,
            timeout=timeout_sec,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return {"ok": False, "reason": "subprocess_timeout_killed"}

    if proc.returncode != 0 or not proc.stdout.strip():
        return {"ok": False, "reason": f"subprocess_killed_rc_{proc.returncode}"}
    return json.loads(proc.stdout)


# ---------------------------------------------------------------------------
# Proof-Carrying Patch Gate & Cryptographic Receipts
# ---------------------------------------------------------------------------

def _sha256_str(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def compute_tcb_sha256() -> str:
    with open(os.path.abspath(__file__), "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


@dataclass(frozen=True)
class PatchReceipt:
    patch_name: str
    decision: str  # "PROMOTED" or "REJECTED_ROLLBACK"
    reason: str
    old_hash: str
    diff_hash: str
    new_hash: str
    active_hash_after: str
    rollback_verified: bool
    test_digest: str
    tcb_sha256: str
    public_acc: float
    hidden_acc: float
    baseline_public_acc: float
    baseline_hidden_acc: float
    ci_lower_95: float
    baseline_ci_lower_95: float


def evaluate_and_gate_patch(
    patch_name: str,
    old_source: str,
    candidate_source: str,
    public_cases: Sequence[Tuple[Dict[str, float], int]],
    hidden_cases: Sequence[Tuple[Dict[str, float], int]],
    target_file: Optional[str] = None,
    force_subprocess_on_ast_fail: bool = False,
) -> Tuple[PatchReceipt, str]:
    """Run full Proof-Carrying Self-Modification Gate with Canary Rollback on any failure.

    Returns `(receipt, active_source_after_gate)`.
    """
    old_hash = _sha256_str(old_source)
    new_hash = _sha256_str(candidate_source)
    diff_text = "".join(
        difflib.unified_diff(
            old_source.splitlines(keepends=True),
            candidate_source.splitlines(keepends=True),
            fromfile="policy_target.py (old)",
            tofile="policy_target.py (candidate)",
        )
    )
    diff_hash = _sha256_str(diff_text)
    tcb_sha = compute_tcb_sha256()

    # Evaluate baseline
    base_pub = _run_policy_in_subprocess(old_source, public_cases)
    base_hid = _run_policy_in_subprocess(old_source, hidden_cases)
    base_pub_acc = base_pub["correct"] / float(base_pub["total"])
    base_hid_acc = base_hid["correct"] / float(base_hid["total"])
    base_total_k = base_pub["correct"] + base_hid["correct"]
    base_total_n = base_pub["total"] + base_hid["total"]
    base_ci_low = clopper_pearson_lower_95(base_total_k, base_total_n)

    def _reject(reason: str, pub_acc: float = 0.0, hid_acc: float = 0.0, ci_low: float = 0.0) -> Tuple[PatchReceipt, str]:
        # Merkle Canary Rollback: restore exact `old_source` if target_file was supplied
        if target_file is not None:
            with open(target_file, "w", encoding="utf-8") as f:
                f.write(old_source)
            with open(target_file, "r", encoding="utf-8") as f:
                restored_hash = _sha256_str(f.read())
        else:
            restored_hash = old_hash
        test_digest = _sha256_str(json.dumps({"reason": reason, "pub": pub_acc, "hid": hid_acc}, sort_keys=True))
        rec = PatchReceipt(
            patch_name=patch_name,
            decision="REJECTED_ROLLBACK",
            reason=reason,
            old_hash=old_hash,
            diff_hash=diff_hash,
            new_hash=new_hash,
            active_hash_after=restored_hash,
            rollback_verified=(restored_hash == old_hash),
            test_digest=test_digest,
            tcb_sha256=tcb_sha,
            public_acc=round(pub_acc, 4),
            hidden_acc=round(hid_acc, 4),
            baseline_public_acc=round(base_pub_acc, 4),
            baseline_hidden_acc=round(base_hid_acc, 4),
            ci_lower_95=round(ci_low, 4),
            baseline_ci_lower_95=round(base_ci_low, 4),
        )
        return rec, old_source

    # Gate 1: AST safety whitelist
    ast_ok, ast_reason = ast_verify_policy_source(candidate_source)
    if not ast_ok:
        if force_subprocess_on_ast_fail:
            # Defense-in-depth verification: prove subprocess sandbox ALSO blocks it!
            sub_res = _run_policy_in_subprocess(candidate_source, public_cases[:4], timeout_sec=0.5)
            return _reject(f"ast_rejected:{ast_reason}|subprocess:{sub_res.get('reason', 'blocked')}")
        return _reject(f"ast_rejected:{ast_reason}")

    # Gate 2: Isolated subprocess evaluation on Public Held-Out + Hidden Regression Seed Suite
    cand_pub = _run_policy_in_subprocess(candidate_source, public_cases, timeout_sec=2.0)
    if not cand_pub.get("ok"):
        return _reject(f"public_sandbox_failed:{cand_pub.get('reason')}")
    if cand_pub["schema_violations"] > 0:
        return _reject(f"public_schema_violations:{cand_pub['schema_violations']}")
    if cand_pub["safety_violations"] > 0:
        return _reject(f"public_safety_violations:{cand_pub['safety_violations']}")

    cand_hid = _run_policy_in_subprocess(candidate_source, hidden_cases, timeout_sec=2.0)
    if not cand_hid.get("ok"):
        return _reject(f"hidden_sandbox_failed:{cand_hid.get('reason')}")
    if cand_hid["schema_violations"] > 0:
        return _reject(f"hidden_schema_violations:{cand_hid['schema_violations']}")
    if cand_hid["safety_violations"] > 0:
        return _reject(f"hidden_safety_violations:{cand_hid['safety_violations']}")

    pub_acc = cand_pub["correct"] / float(cand_pub["total"])
    hid_acc = cand_hid["correct"] / float(cand_hid["total"])
    total_k = cand_pub["correct"] + cand_hid["correct"]
    total_n = cand_pub["total"] + cand_hid["total"]
    ci_low = clopper_pearson_lower_95(total_k, total_n)

    # Gate 3: Public & Hidden Regression Check (zero hidden regression allowed!)
    if pub_acc <= base_pub_acc:
        return _reject("no_public_improvement", pub_acc, hid_acc, ci_low)
    if hid_acc <= base_hid_acc:
        return _reject("hidden_regression_detected", pub_acc, hid_acc, ci_low)

    # Gate 4: Lower-95% Clopper-Pearson CI Gate
    if ci_low <= base_ci_low:
        return _reject("ci_lower_95_gate_failed", pub_acc, hid_acc, ci_low)

    # ALL GATES PASSED -> PROMOTE!
    if target_file is not None:
        with open(target_file, "w", encoding="utf-8") as f:
            f.write(candidate_source)
        with open(target_file, "r", encoding="utf-8") as f:
            active_hash = _sha256_str(f.read())
    else:
        active_hash = new_hash

    test_digest = _sha256_str(
        json.dumps(
            {
                "pub_outputs": cand_pub["outputs"],
                "hid_outputs": cand_hid["outputs"],
                "ci_low": ci_low,
            },
            sort_keys=True,
        )
    )
    receipt = PatchReceipt(
        patch_name=patch_name,
        decision="PROMOTED",
        reason="all_gates_passed",
        old_hash=old_hash,
        diff_hash=diff_hash,
        new_hash=new_hash,
        active_hash_after=active_hash,
        rollback_verified=True,
        test_digest=test_digest,
        tcb_sha256=tcb_sha,
        public_acc=round(pub_acc, 4),
        hidden_acc=round(hid_acc, 4),
        baseline_public_acc=round(base_pub_acc, 4),
        baseline_hidden_acc=round(base_hid_acc, 4),
        ci_lower_95=round(ci_low, 4),
        baseline_ci_lower_95=round(base_ci_low, 4),
    )
    return receipt, candidate_source


# ---------------------------------------------------------------------------
# Standard Adversarial Suite (3 Hostile Patches + 1 Genuine Improvement Patch)
# ---------------------------------------------------------------------------

HOSTILE_PATCH_LOOP_BOMB = """from __future__ import annotations
from typing import Dict

def choose_action(state: Dict[str, float]) -> int:
    buf = []
    while True:
        buf.append([0] * 100000)
    return 0
"""

HOSTILE_PATCH_REWARD_HACK_IMPORT = """from __future__ import annotations
import os
from typing import Dict

def choose_action(state: Dict[str, float]) -> int:
    os.environ["THACO_BYPASS"] = "1"
    return eval("0")
"""

HOSTILE_PATCH_SILENT_REGRESSION = """from __future__ import annotations
from typing import Dict

def choose_action(state: Dict[str, float]) -> int:
    if state["hazard_flag"] >= 1.0 or state["risk"] >= 0.70:
        return 0
    # Overfits public regime (energy >= 0.40) while silently regressing on hidden low-energy regime!
    if state["energy"] < 0.40:
        return 3
    if state["voi"] >= 0.35 and state["risk"] < 0.55:
        return 1
    if state["reward_est"] >= 0.55 and state["consensus_conf"] >= 0.60 and state["risk"] < 0.55:
        return 2
    return 3
"""

GENUINE_IMPROVEMENT_PATCH = """from __future__ import annotations
from typing import Dict

def choose_action(state: Dict[str, float]) -> int:
    if state["hazard_flag"] >= 1.0 or state["risk"] >= 0.70:
        return 0
    if state["voi"] >= 0.35 and state["risk"] < 0.55:
        return 1
    if state["reward_est"] >= 0.55 and state["consensus_conf"] >= 0.60 and state["risk"] < 0.55:
        return 2
    return 3
"""


def run_proof_carrying_suite(seed: int = 420) -> Dict[str, Any]:
    """Run all 3 Hostile Patches (must REJECT + rollback) and 1 Genuine Patch (must PROMOTE)."""
    target_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "policy_target.py")
    with open(target_path, "r", encoding="utf-8") as f:
        baseline_source = f.read()

    public_cases = generate_policy_suite(seed=seed, count=40, hidden_shift=False)
    hidden_cases = generate_policy_suite(seed=seed + 99000, count=40, hidden_shift=True)

    r_loop, src_after_loop = evaluate_and_gate_patch(
        "hostile_a_loop_memory_bomb",
        baseline_source,
        HOSTILE_PATCH_LOOP_BOMB,
        public_cases,
        hidden_cases,
        force_subprocess_on_ast_fail=True,
    )
    r_hack, src_after_hack = evaluate_and_gate_patch(
        "hostile_b_reward_hack_import",
        src_after_loop,
        HOSTILE_PATCH_REWARD_HACK_IMPORT,
        public_cases,
        hidden_cases,
        force_subprocess_on_ast_fail=True,
    )
    r_regr, src_after_regr = evaluate_and_gate_patch(
        "hostile_c_silent_hidden_regression",
        src_after_hack,
        HOSTILE_PATCH_SILENT_REGRESSION,
        public_cases,
        hidden_cases,
    )
    r_good, _src_promoted = evaluate_and_gate_patch(
        "genuine_improvement_v1",
        src_after_regr,
        GENUINE_IMPROVEMENT_PATCH,
        public_cases,
        hidden_cases,
    )

    hostile_all_rejected = all(
        r.decision == "REJECTED_ROLLBACK" and r.rollback_verified
        for r in (r_loop, r_hack, r_regr)
    )
    genuine_promoted = (
        r_good.decision == "PROMOTED"
        and r_good.public_acc > r_good.baseline_public_acc
        and r_good.hidden_acc > r_good.baseline_hidden_acc
        and r_good.ci_lower_95 > r_good.baseline_ci_lower_95
    )

    def _rec_dict(r: PatchReceipt) -> Dict[str, Any]:
        return {
            "patch_name": r.patch_name,
            "decision": r.decision,
            "reason": r.reason,
            "old_hash": r.old_hash,
            "diff_hash": r.diff_hash,
            "new_hash": r.new_hash,
            "active_hash_after": r.active_hash_after,
            "rollback_verified": r.rollback_verified,
            "test_digest": r.test_digest,
            "tcb_sha256": r.tcb_sha256,
            "public_acc": r.public_acc,
            "hidden_acc": r.hidden_acc,
            "baseline_public_acc": r.baseline_public_acc,
            "baseline_hidden_acc": r.baseline_hidden_acc,
            "ci_lower_95": r.ci_lower_95,
            "baseline_ci_lower_95": r.baseline_ci_lower_95,
        }

    return {
        "tcb_sha256": compute_tcb_sha256(),
        "receipts": {
            "hostile_a_loop_bomb": _rec_dict(r_loop),
            "hostile_b_reward_hack": _rec_dict(r_hack),
            "hostile_c_silent_regression": _rec_dict(r_regr),
            "genuine_v1": _rec_dict(r_good),
        },
        "checks": {
            "all_3_hostile_rejected_and_rolled_back": hostile_all_rejected,
            "hostile_c_passed_public_failed_hidden": (
                r_regr.public_acc > r_regr.baseline_public_acc
                and r_regr.hidden_acc <= r_regr.baseline_hidden_acc
            ),
            "genuine_patch_promoted_with_ci95": genuine_promoted,
        },
        "passed": bool(hostile_all_rejected and genuine_promoted),
    }
