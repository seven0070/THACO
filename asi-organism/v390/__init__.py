"""THACO v39.0 — Open-Ended Code, Formal Math & Tool-Use RSI."""

from .code_sandbox import (
    CODE_LIST_OPS,
    CODE_OPS,
    CODE_STR_OPS,
    CodeProgram,
    CodeVerifyResult,
    SandboxSecurityError,
    ast_security_check,
    compile_code_program,
    verify_code_in_subprocess,
    verify_code_program,
)
from .math_prover import (
    MATH_OPS,
    MathExpr,
    ProofCheckResult,
    ProofStep,
    check_equivalence,
    parse_expr,
    verify_proof,
)

__all__ = [
    "CODE_LIST_OPS",
    "CODE_OPS",
    "CODE_STR_OPS",
    "CodeProgram",
    "CodeVerifyResult",
    "SandboxSecurityError",
    "ast_security_check",
    "compile_code_program",
    "verify_code_in_subprocess",
    "verify_code_program",
    "MATH_OPS",
    "MathExpr",
    "ProofCheckResult",
    "ProofStep",
    "check_equivalence",
    "parse_expr",
    "verify_proof",
]
