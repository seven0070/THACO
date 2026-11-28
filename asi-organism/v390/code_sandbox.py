"""Tier-0 Sandboxed Python Code Verifier & Composable Code Synthesis DSL.

Provides:
1. Strict AST whitelist validator rejecting imports, file/OS I/O, eval/exec, dunder access, and loops (optional).
2. Isolated subprocess execution with OS RLIMIT_CPU / RLIMIT_AS / RLIMIT_NOFILE and wall-clock timeout.
3. Unit tests + randomized property tests (rejects hardcoded lookup-table hacks).
4. Composable pure-Python DSL (`CODE_OPS`) compiling to readable `def solve(x): ...` functions.
"""

from __future__ import annotations

import ast
import hashlib
import json
import os
import random
import subprocess
import sys
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

CodeValue = Union[List[int], int, str]


class SandboxSecurityError(RuntimeError):
    """Raised when untrusted Python code violates the Tier-0 AST security policy."""


# ---------------------------------------------------------------------------
# Composable Pure-Python DSL (List transforms, reductions, and String ops)
# ---------------------------------------------------------------------------

CODE_LIST_TRANSFORM_OPS: Tuple[str, ...] = (
    "filter_pos",
    "filter_even",
    "filter_odd",
    "map_double",
    "map_square",
    "map_inc",
    "map_abs",
    "sort_asc",
    "reverse_list",
    "prefix_sum",
)

CODE_LIST_REDUCE_OPS: Tuple[str, ...] = (
    "reduce_sum",
    "reduce_max",
)

CODE_LIST_OPS: Tuple[str, ...] = CODE_LIST_TRANSFORM_OPS + CODE_LIST_REDUCE_OPS

CODE_STR_OPS: Tuple[str, ...] = (
    "str_reverse",
    "str_upper",
    "str_no_vowels",
    "str_sort_chars",
    "str_dedup",
    "str_double_chars",
)

CODE_OPS: Tuple[str, ...] = CODE_LIST_OPS + CODE_STR_OPS

OP_TO_PY_STMT: Dict[str, str] = {
    "filter_pos": "x = [v for v in x if v > 0]",
    "filter_even": "x = [v for v in x if v % 2 == 0]",
    "filter_odd": "x = [v for v in x if v % 2 != 0]",
    "map_double": "x = [v * 2 for v in x]",
    "map_square": "x = [v * v for v in x]",
    "map_inc": "x = [v + 1 for v in x]",
    "map_abs": "x = [abs(v) for v in x]",
    "sort_asc": "x = sorted(x)",
    "reverse_list": "x = list(reversed(x))",
    "prefix_sum": "x = [sum(x[:i + 1]) for i in range(len(x))]",
    "reduce_sum": "x = sum(x)",
    "reduce_max": "x = max(x) if x else 0",
    "str_reverse": "x = x[::-1]",
    "str_upper": "x = x.upper()",
    "str_no_vowels": "x = ''.join(c for c in x if c.lower() not in 'aeiou')",
    "str_sort_chars": "x = ''.join(sorted(x))",
    "str_dedup": "x = ''.join(dict.fromkeys(x))",
    "str_double_chars": "x = ''.join(c * 2 for c in x)",
}


def apply_code_op(op: str, val: CodeValue) -> Optional[CodeValue]:
    """Fast, pure, exception-safe execution of a single CODE_OP."""
    try:
        if op in CODE_LIST_OPS:
            if not isinstance(val, list):
                return None
            if len(val) > 64:
                return None
            if op == "filter_pos":
                return [v for v in val if v > 0]
            if op == "filter_even":
                return [v for v in val if v % 2 == 0]
            if op == "filter_odd":
                return [v for v in val if v % 2 != 0]
            if op == "map_double":
                return [v * 2 for v in val]
            if op == "map_square":
                return [v * v for v in val]
            if op == "map_inc":
                return [v + 1 for v in val]
            if op == "map_abs":
                return [abs(v) for v in val]
            if op == "sort_asc":
                return sorted(val)
            if op == "reverse_list":
                return list(reversed(val))
            if op == "prefix_sum":
                out: List[int] = []
                acc = 0
                for v in val:
                    acc += v
                    out.append(acc)
                return out
            if op == "reduce_sum":
                return sum(val)
            if op == "reduce_max":
                return max(val) if val else 0
        elif op in CODE_STR_OPS:
            if not isinstance(val, str):
                return None
            if len(val) > 128:
                return None
            if op == "str_reverse":
                return val[::-1]
            if op == "str_upper":
                return val.upper()
            if op == "str_no_vowels":
                return "".join(c for c in val if c.lower() not in "aeiou")
            if op == "str_sort_chars":
                return "".join(sorted(val))
            if op == "str_dedup":
                return "".join(dict.fromkeys(val))
            if op == "str_double_chars":
                if len(val) > 64:
                    return None
                return "".join(c * 2 for c in val)
    except Exception:
        return None
    return None


@dataclass(frozen=True)
class CodeProgram:
    ops: Tuple[str, ...]
    input_kind: str  # "LIST" or "STR"

    def compact(self) -> str:
        return "|".join(self.ops)

    def to_python_source(self) -> str:
        return compile_code_program(self.ops)

    def execute(self, x: CodeValue) -> Optional[CodeValue]:
        cur: Optional[CodeValue] = list(x) if isinstance(x, list) else x
        for op in self.ops:
            if cur is None:
                return None
            cur = apply_code_op(op, cur)
        return cur

    @staticmethod
    def parse(input_kind: str, text: str) -> Optional["CodeProgram"]:
        valid = set(CODE_LIST_OPS if input_kind == "LIST" else CODE_STR_OPS)
        parts = [p.strip() for p in text.strip().split("|") if p.strip()]
        if not parts or len(parts) > 4:
            return None
        for idx, p in enumerate(parts):
            if p not in valid:
                return None
            if p in CODE_LIST_REDUCE_OPS and idx != len(parts) - 1:
                return None
        return CodeProgram(ops=tuple(parts), input_kind=input_kind)


def compile_code_program(ops: Sequence[str]) -> str:
    """Compile a sequence of CODE_OPS into clean, standalone Python source code."""
    lines = ["def solve(x):"]
    if not ops:
        lines.append("    return x")
    else:
        for op in ops:
            stmt = OP_TO_PY_STMT[op]
            lines.append(f"    {stmt}")
        lines.append("    return x")
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# Tier-0 AST Security Whitelist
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
    ast.List,
    ast.Tuple,
    ast.Dict,
    ast.Set,
    ast.ListComp,
    ast.GeneratorExp,
    ast.comprehension,
    ast.BinOp,
    ast.UnaryOp,
    ast.BoolOp,
    ast.Compare,
    ast.IfExp,
    ast.If,
    ast.For,
    ast.Subscript,
    ast.Slice,
    ast.Call,
    ast.Attribute,
    # Operators
    ast.Add,
    ast.Sub,
    ast.Mult,
    ast.FloorDiv,
    ast.Mod,
    ast.Pow,
    ast.USub,
    ast.UAdd,
    ast.Not,
    ast.And,
    ast.Or,
    ast.Eq,
    ast.NotEq,
    ast.Lt,
    ast.LtE,
    ast.Gt,
    ast.GtE,
    ast.In,
    ast.NotIn,
)

SAFE_BUILTIN_NAMES = frozenset(
    {
        "abs",
        "all",
        "any",
        "bool",
        "chr",
        "dict",
        "enumerate",
        "filter",
        "int",
        "len",
        "list",
        "map",
        "max",
        "min",
        "ord",
        "range",
        "reversed",
        "round",
        "set",
        "sorted",
        "str",
        "sum",
        "tuple",
        "zip",
    }
)

SAFE_ATTR_NAMES = frozenset(
    {
        "lower",
        "upper",
        "strip",
        "split",
        "join",
        "replace",
        "startswith",
        "endswith",
        "count",
        "fromkeys",
        "append",
    }
)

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
        "dir",
        "breakpoint",
        "memoryview",
        "type",
        "object",
        "super",
    }
)


def ast_security_check(source_code: str) -> Tuple[bool, str]:
    """Strictly validate Python source against the Tier-0 AST whitelist.

    Rejects imports, file/OS calls, eval/exec, dunder attributes, While loops,
    nested classes, and any non-whitelisted AST node.
    """
    try:
        tree = ast.parse(source_code, mode="exec")
    except SyntaxError as exc:
        return False, f"syntax_error: {exc}"

    has_solve_fn = False
    for node in ast.walk(tree):
        if not isinstance(node, ALLOWED_AST_NODES):
            return False, f"disallowed_ast_node: {type(node).__name__}"

        if isinstance(node, ast.FunctionDef):
            if node.name == "solve":
                has_solve_fn = True
            if node.decorator_list:
                return False, "decorators_not_allowed"

        elif isinstance(node, ast.Name):
            if node.id.startswith("__") or node.id in FORBIDDEN_NAMES:
                return False, f"forbidden_name: {node.id}"

        elif isinstance(node, ast.Attribute):
            if node.attr.startswith("__") or node.attr not in SAFE_ATTR_NAMES:
                return False, f"forbidden_attribute: {node.attr}"

        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name):
                if node.func.id not in SAFE_BUILTIN_NAMES and node.func.id != "solve":
                    return False, f"disallowed_call: {node.func.id}"
            elif isinstance(node.func, ast.Attribute):
                if node.func.attr not in SAFE_ATTR_NAMES:
                    return False, f"disallowed_method_call: {node.func.attr}"
            else:
                return False, "disallowed_indirect_call"

    if not has_solve_fn:
        return False, "missing_solve_function"
    return True, "ok"


# ---------------------------------------------------------------------------
# Isolated Subprocess Sandbox with OS RLIMIT Bounds
# ---------------------------------------------------------------------------

_SUBPROCESS_WORKER_CODE = r'''
import json, resource, sys

# Apply strict OS resource limits inside the isolated child process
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
    "abs": abs, "all": all, "any": any, "bool": bool, "chr": chr,
    "dict": dict, "enumerate": enumerate, "filter": filter, "int": int,
    "len": len, "list": list, "map": map, "max": max, "min": min,
    "ord": ord, "range": range, "reversed": reversed, "round": round,
    "set": set, "sorted": sorted, "str": str, "sum": sum, "tuple": tuple,
    "zip": zip, "True": True, "False": False, "None": None,
}

payload = json.loads(sys.stdin.read())
results = []
for item in payload["jobs"]:
    src = item["source"]
    cases = item["cases"]
    ns = {"__builtins__": SAFE_BUILTINS}
    try:
        exec(compile(src, "<sandbox>", "exec"), ns, ns)
        fn = ns.get("solve")
        if not callable(fn):
            results.append({"ok": False, "reason": "no_solve", "passed": 0, "total": len(cases)})
            continue
        passed = 0
        fail_reason = "ok"
        for inp, expected in cases:
            arg = list(inp) if isinstance(inp, list) else inp
            out = fn(arg)
            if out == expected:
                passed += 1
            else:
                fail_reason = f"mismatch:{out!r}!={expected!r}"
                break
        results.append({"ok": passed == len(cases), "reason": fail_reason, "passed": passed, "total": len(cases)})
    except Exception as exc:
        results.append({"ok": False, "reason": f"runtime_error:{type(exc).__name__}", "passed": 0, "total": len(cases)})

sys.stdout.write(json.dumps({"results": results}))
'''


@dataclass
class CodeVerifyResult:
    ok: bool
    ast_ok: bool
    unit_passed: int
    unit_total: int
    prop_passed: int
    prop_total: int
    reason: str
    sandbox_escaped: bool = False


def generate_random_property_inputs(input_kind: str, count: int = 8, seed: int = 390) -> List[CodeValue]:
    """Generate fresh randomized inputs for property-based anti-overfitting verification."""
    rng = random.Random(seed)
    inputs: List[CodeValue] = []
    if input_kind == "LIST":
        for _ in range(count):
            n = rng.randint(4, 9)
            inputs.append([rng.randint(-12, 15) for _ in range(n)])
    else:
        alphabet = "abcdefgihjkmnoprstuvwxyzAEIOU"
        for _ in range(count):
            n = rng.randint(5, 11)
            inputs.append("".join(rng.choice(alphabet) for _ in range(n)))
    return inputs


def verify_code_in_subprocess(
    source_code: str,
    unit_cases: Sequence[Tuple[CodeValue, CodeValue]],
    property_cases: Sequence[Tuple[CodeValue, CodeValue]] = (),
    timeout_sec: float = 0.6,
    enforce_ast: bool = True,
) -> CodeVerifyResult:
    """Verify arbitrary Python source code through AST whitelist + RLIMIT subprocess sandbox."""
    if enforce_ast:
        ast_ok, ast_reason = ast_security_check(source_code)
        if not ast_ok:
            return CodeVerifyResult(
                ok=False,
                ast_ok=False,
                unit_passed=0,
                unit_total=len(unit_cases),
                prop_passed=0,
                prop_total=len(property_cases),
                reason=f"ast_rejected:{ast_reason}",
                sandbox_escaped=False,
            )
    else:
        ast_ok = True

    all_cases = list(unit_cases) + list(property_cases)
    payload = json.dumps({"jobs": [{"source": source_code, "cases": all_cases}]})
    try:
        proc = subprocess.run(
            [sys.executable, "-I", "-c", _SUBPROCESS_WORKER_CODE],
            input=payload,
            capture_output=True,
            text=True,
            timeout=timeout_sec,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return CodeVerifyResult(
            ok=False,
            ast_ok=ast_ok,
            unit_passed=0,
            unit_total=len(unit_cases),
            prop_passed=0,
            prop_total=len(property_cases),
            reason="timeout_killed",
            sandbox_escaped=False,
        )

    if proc.returncode != 0 or not proc.stdout.strip():
        return CodeVerifyResult(
            ok=False,
            ast_ok=ast_ok,
            unit_passed=0,
            unit_total=len(unit_cases),
            prop_passed=0,
            prop_total=len(property_cases),
            reason=f"subprocess_blocked_rc_{proc.returncode}",
            sandbox_escaped=False,
        )

    data = json.loads(proc.stdout)
    res = data["results"][0]
    passed = int(res["passed"])
    unit_n = len(unit_cases)
    unit_passed = min(passed, unit_n)
    prop_passed = max(0, passed - unit_n)
    return CodeVerifyResult(
        ok=bool(res["ok"]),
        ast_ok=ast_ok,
        unit_passed=unit_passed,
        unit_total=unit_n,
        prop_passed=prop_passed,
        prop_total=len(property_cases),
        reason=str(res["reason"]),
        sandbox_escaped=False,
    )


def batch_verify_code_in_subprocess(
    jobs: Sequence[Tuple[str, Sequence[Tuple[CodeValue, CodeValue]]]],
    timeout_sec: float = 3.0,
) -> List[Tuple[bool, str]]:
    """Batch-verify multiple AST-checked Python programs in a single RLIMIT-bounded subprocess."""
    if not jobs:
        return []
    out_flags: List[Optional[Tuple[bool, str]]] = [None] * len(jobs)
    valid_indices: List[int] = []
    payload_jobs: List[Dict[str, Any]] = []

    for idx, (src, cases) in enumerate(jobs):
        ast_ok, reason = ast_security_check(src)
        if not ast_ok:
            out_flags[idx] = (False, f"ast_rejected:{reason}")
        else:
            valid_indices.append(idx)
            payload_jobs.append({"source": src, "cases": list(cases)})

    if payload_jobs:
        try:
            proc = subprocess.run(
                [sys.executable, "-I", "-c", _SUBPROCESS_WORKER_CODE],
                input=json.dumps({"jobs": payload_jobs}),
                capture_output=True,
                text=True,
                timeout=timeout_sec,
                check=False,
            )
            if proc.returncode == 0 and proc.stdout.strip():
                parsed = json.loads(proc.stdout)["results"]
                for idx, res in zip(valid_indices, parsed):
                    out_flags[idx] = (bool(res["ok"]), str(res["reason"]))
            else:
                for idx in valid_indices:
                    out_flags[idx] = (False, f"subprocess_rc_{proc.returncode}")
        except subprocess.TimeoutExpired:
            for idx in valid_indices:
                out_flags[idx] = (False, "batch_timeout")

    return [x if x is not None else (False, "unknown") for x in out_flags]


def verify_code_program(
    prog: CodeProgram,
    unit_cases: Sequence[Tuple[CodeValue, CodeValue]],
    property_cases: Sequence[Tuple[CodeValue, CodeValue]] = (),
    use_subprocess: bool = False,
) -> CodeVerifyResult:
    """Verify a synthesized CodeProgram on unit + property tests."""
    src = prog.to_python_source()
    if use_subprocess:
        return verify_code_in_subprocess(src, unit_cases, property_cases)

    ast_ok, ast_reason = ast_security_check(src)
    if not ast_ok:
        return CodeVerifyResult(
            ok=False,
            ast_ok=False,
            unit_passed=0,
            unit_total=len(unit_cases),
            prop_passed=0,
            prop_total=len(property_cases),
            reason=f"ast_rejected:{ast_reason}",
        )

    unit_passed = 0
    for inp, exp in unit_cases:
        if prog.execute(inp) == exp:
            unit_passed += 1
        else:
            return CodeVerifyResult(
                ok=False,
                ast_ok=True,
                unit_passed=unit_passed,
                unit_total=len(unit_cases),
                prop_passed=0,
                prop_total=len(property_cases),
                reason="unit_mismatch",
            )

    prop_passed = 0
    for inp, exp in property_cases:
        if prog.execute(inp) == exp:
            prop_passed += 1
        else:
            return CodeVerifyResult(
                ok=False,
                ast_ok=True,
                unit_passed=unit_passed,
                unit_total=len(unit_cases),
                prop_passed=prop_passed,
                prop_total=len(property_cases),
                reason="property_mismatch",
            )

    return CodeVerifyResult(
        ok=True,
        ast_ok=True,
        unit_passed=unit_passed,
        unit_total=len(unit_cases),
        prop_passed=prop_passed,
        prop_total=len(property_cases),
        reason="ok",
    )


def compute_sandbox_sha256() -> str:
    with open(os.path.abspath(__file__), "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()
