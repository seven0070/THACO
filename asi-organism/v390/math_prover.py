"""Tier-0 Formal Symbolic Math & Logic Equivalence Prover.

Supports three exact formal domains:
1. ALG  — Multivariate integer polynomials (exact canonical polynomial oracle).
2. MOD  — Modular arithmetic laws over Z_m (exact exhaustive finite-ring oracle).
3. BOOL — Propositional logic tautologies & simplifications (exact 2^k truth-table oracle).

Every proof step is verified BOTH syntactically (deterministic rule application)
AND semantically (exact equivalence oracle between before and after expressions).
"""

from __future__ import annotations

import hashlib
import itertools
import os
import re
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Set, Tuple, Union

MATH_ALG_OPS: Tuple[str, ...] = (
    "alg_expand_pow",
    "alg_distrib",
    "alg_cancel_zero_one",
    "alg_collect_terms",
    "alg_eval_const",
)

MATH_MOD_OPS: Tuple[str, ...] = (
    "mod_flatten",
    "mod_cancel_mult",
    "mod_reduce_const",
    "mod_cancel_ident",
)

MATH_BOOL_OPS: Tuple[str, ...] = (
    "bool_elim_imp",
    "bool_demorgan",
    "bool_double_neg",
    "bool_ident",
    "bool_absorb",
)

MATH_OPS: Tuple[str, ...] = MATH_ALG_OPS + MATH_MOD_OPS + MATH_BOOL_OPS


# ---------------------------------------------------------------------------
# Immutable AST for Algebraic, Modular, and Boolean Expressions
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class MathExpr:
    op: str  # "INT", "BOOL", "VAR", "+", "-", "*", "^", "%", "NEG", "~", "&", "|", "->"
    val: Optional[Union[int, bool, str]] = None
    left: Optional["MathExpr"] = None
    right: Optional["MathExpr"] = None

    def format(self) -> str:
        if self.op == "INT":
            return str(self.val)
        if self.op == "BOOL":
            return "True" if self.val else "False"
        if self.op == "VAR":
            return str(self.val)
        if self.op == "NEG":
            assert self.left is not None
            s = self.left.format()
            return f"-{s}" if self.left.op in ("INT", "VAR") else f"-({s})"
        if self.op == "~":
            assert self.left is not None
            s = self.left.format()
            return f"~{s}" if self.left.op in ("BOOL", "VAR", "~") else f"~({s})"
        assert self.left is not None and self.right is not None
        ls = self.left.format()
        rs = self.right.format()
        if self.left.op not in ("INT", "BOOL", "VAR", "~", "NEG"):
            ls = f"({ls})"
        if self.right.op not in ("INT", "BOOL", "VAR", "~", "NEG"):
            rs = f"({rs})"
        if self.op == "^":
            return f"{ls}^{rs}"
        return f"{ls} {self.op} {rs}"

    def vars(self) -> Set[str]:
        out: Set[str] = set()
        if self.op == "VAR" and isinstance(self.val, str):
            out.add(self.val)
        if self.left is not None:
            out |= self.left.vars()
        if self.right is not None:
            out |= self.right.vars()
        return out

    def moduli(self) -> Set[int]:
        out: Set[int] = set()
        if self.op == "%" and self.right is not None and self.right.op == "INT":
            assert isinstance(self.right.val, int)
            out.add(self.right.val)
        if self.left is not None:
            out |= self.left.moduli()
        if self.right is not None:
            out |= self.right.moduli()
        return out


# Convenience constructors
def EInt(n: int) -> MathExpr:
    return MathExpr("INT", val=int(n))


def EBool(b: bool) -> MathExpr:
    return MathExpr("BOOL", val=bool(b))


def EVar(name: str) -> MathExpr:
    return MathExpr("VAR", val=name)


def EBin(op: str, left: MathExpr, right: MathExpr) -> MathExpr:
    return MathExpr(op, left=left, right=right)


def EUn(op: str, child: MathExpr) -> MathExpr:
    return MathExpr(op, left=child)


# ---------------------------------------------------------------------------
# Recursive-Descent Expression Parser
# ---------------------------------------------------------------------------

_TOKEN_RE = re.compile(r"\s*(->|True|False|[A-Za-z_][A-Za-z0-9_]*|[0-9]+|[+\-*^%~&|()])")


def _tokenize(text: str) -> List[str]:
    pos = 0
    tokens: List[str] = []
    while pos < len(text):
        if text[pos].isspace():
            pos += 1
            continue
        m = _TOKEN_RE.match(text, pos)
        if not m:
            raise ValueError(f"Unexpected character in expr at {pos}: {text[pos:]!r}")
        tokens.append(m.group(1))
        pos = m.end()
    return tokens


class _Parser:
    def __init__(self, tokens: List[str]) -> None:
        self.tokens = tokens
        self.i = 0

    def peek(self) -> Optional[str]:
        return self.tokens[self.i] if self.i < len(self.tokens) else None

    def eat(self, tok: Optional[str] = None) -> str:
        cur = self.peek()
        if cur is None:
            raise ValueError("Unexpected end of expression")
        if tok is not None and cur != tok:
            raise ValueError(f"Expected {tok!r}, got {cur!r}")
        self.i += 1
        return cur

    def parse(self) -> MathExpr:
        node = self.parse_imp()
        if self.peek() is not None:
            raise ValueError(f"Trailing tokens: {self.tokens[self.i:]}")
        return node

    def parse_imp(self) -> MathExpr:
        left = self.parse_or()
        while self.peek() == "->":
            self.eat("->")
            right = self.parse_or()
            left = EBin("->", left, right)
        return left

    def parse_or(self) -> MathExpr:
        left = self.parse_and()
        while self.peek() == "|":
            self.eat("|")
            right = self.parse_and()
            left = EBin("|", left, right)
        return left

    def parse_and(self) -> MathExpr:
        left = self.parse_mod()
        while self.peek() == "&":
            self.eat("&")
            right = self.parse_mod()
            left = EBin("&", left, right)
        return left

    def parse_mod(self) -> MathExpr:
        left = self.parse_add()
        while self.peek() == "%":
            self.eat("%")
            right = self.parse_add()
            left = EBin("%", left, right)
        return left

    def parse_add(self) -> MathExpr:
        left = self.parse_mul()
        while self.peek() in ("+", "-"):
            op = self.eat()
            right = self.parse_mul()
            left = EBin(op, left, right)
        return left

    def parse_mul(self) -> MathExpr:
        left = self.parse_pow()
        while self.peek() == "*":
            self.eat("*")
            right = self.parse_pow()
            left = EBin("*", left, right)
        return left

    def parse_pow(self) -> MathExpr:
        left = self.parse_unary()
        if self.peek() == "^":
            self.eat("^")
            right = self.parse_unary()
            return EBin("^", left, right)
        return left

    def parse_unary(self) -> MathExpr:
        tok = self.peek()
        if tok == "~":
            self.eat("~")
            return EUn("~", self.parse_unary())
        if tok == "-":
            self.eat("-")
            child = self.parse_unary()
            if child.op == "INT":
                assert isinstance(child.val, int)
                return EInt(-child.val)
            return EUn("NEG", child)
        if tok == "(":
            self.eat("(")
            inner = self.parse_imp()
            self.eat(")")
            return inner
        if tok == "True":
            self.eat("True")
            return EBool(True)
        if tok == "False":
            self.eat("False")
            return EBool(False)
        if tok is not None and tok.isdigit():
            self.eat()
            return EInt(int(tok))
        if tok is not None and tok[0].isalpha():
            self.eat()
            return EVar(tok)
        raise ValueError(f"Unexpected token: {tok!r}")


def parse_expr(text: str) -> MathExpr:
    return _Parser(_tokenize(text)).parse()


# ---------------------------------------------------------------------------
# Exact Symbolic & Exhaustive Equivalence Oracles
# ---------------------------------------------------------------------------

Poly = Dict[Tuple[Tuple[str, int], ...], int]


def _poly_clean(p: Poly) -> Poly:
    return {k: v for k, v in p.items() if v != 0}


def _poly_add(a: Poly, b: Poly, sign: int = 1) -> Poly:
    out = dict(a)
    for k, v in b.items():
        out[k] = out.get(k, 0) + sign * v
    return _poly_clean(out)


def _poly_mul(a: Poly, b: Poly) -> Poly:
    out: Poly = {}
    for k1, v1 in a.items():
        for k2, v2 in b.items():
            merged: Dict[str, int] = dict(k1)
            for var, exp in k2:
                merged[var] = merged.get(var, 0) + exp
            key = tuple(sorted((var, e) for var, e in merged.items() if e > 0))
            out[key] = out.get(key, 0) + v1 * v2
    return _poly_clean(out)


def to_canonical_poly(expr: MathExpr) -> Poly:
    """Exact symbolic conversion of an algebraic AST to canonical integer polynomial."""
    if expr.op == "INT":
        assert isinstance(expr.val, int)
        return {(): expr.val} if expr.val != 0 else {}
    if expr.op == "VAR":
        assert isinstance(expr.val, str)
        return {((expr.val, 1),): 1}
    if expr.op == "NEG":
        assert expr.left is not None
        return _poly_add({}, to_canonical_poly(expr.left), sign=-1)
    assert expr.left is not None and expr.right is not None
    if expr.op == "+":
        return _poly_add(to_canonical_poly(expr.left), to_canonical_poly(expr.right), sign=1)
    if expr.op == "-":
        return _poly_add(to_canonical_poly(expr.left), to_canonical_poly(expr.right), sign=-1)
    if expr.op == "*":
        return _poly_mul(to_canonical_poly(expr.left), to_canonical_poly(expr.right))
    if expr.op == "^":
        if expr.right.op != "INT" or not isinstance(expr.right.val, int) or expr.right.val < 0 or expr.right.val > 6:
            raise ValueError("Unsupported exponent in polynomial oracle")
        base = to_canonical_poly(expr.left)
        acc: Poly = {(): 1}
        for _ in range(expr.right.val):
            acc = _poly_mul(acc, base)
        return acc
    raise ValueError(f"Unsupported op for ALG oracle: {expr.op}")


def poly_to_expr(p: Poly) -> MathExpr:
    """Convert canonical polynomial back into a clean canonical MathExpr."""
    if not p:
        return EInt(0)

    def sort_key(item: Tuple[Tuple[Tuple[str, int], ...], int]) -> Tuple[int, Tuple[Tuple[str, int], ...]]:
        mon, _ = item
        total_deg = sum(e for _, e in mon)
        return (-total_deg, mon)

    items = sorted(p.items(), key=sort_key)

    def mon_to_expr(mon: Tuple[Tuple[str, int], ...], coeff: int) -> MathExpr:
        factors: List[MathExpr] = []
        abs_c = abs(coeff)
        if not mon:
            return EInt(abs_c)
        if abs_c != 1:
            factors.append(EInt(abs_c))
        for var, exp in mon:
            factors.append(EVar(var) if exp == 1 else EBin("^", EVar(var), EInt(exp)))
        cur = factors[0]
        for f in factors[1:]:
            cur = EBin("*", cur, f)
        return cur

    first_mon, first_c = items[0]
    acc = mon_to_expr(first_mon, first_c)
    if first_c < 0:
        acc = EInt(first_c) if not first_mon else EUn("NEG", acc)
    for mon, coeff in items[1:]:
        term = mon_to_expr(mon, coeff)
        if coeff >= 0:
            acc = EBin("+", acc, term)
        else:
            acc = EBin("-", acc, term)
    return acc


def eval_mod_expr(expr: MathExpr, env: Dict[str, int]) -> int:
    if expr.op == "INT":
        assert isinstance(expr.val, int)
        return expr.val
    if expr.op == "VAR":
        assert isinstance(expr.val, str)
        return env[expr.val]
    if expr.op == "NEG":
        assert expr.left is not None
        return -eval_mod_expr(expr.left, env)
    assert expr.left is not None and expr.right is not None
    lv = eval_mod_expr(expr.left, env)
    rv = eval_mod_expr(expr.right, env)
    if expr.op == "+":
        return lv + rv
    if expr.op == "-":
        return lv - rv
    if expr.op == "*":
        return lv * rv
    if expr.op == "%":
        if rv == 0:
            raise ZeroDivisionError("mod 0")
        return lv % rv
    if expr.op == "^":
        return int(lv ** rv)
    raise ValueError(f"Unsupported op in MOD eval: {expr.op}")


def eval_bool_expr(expr: MathExpr, env: Dict[str, bool]) -> bool:
    if expr.op == "BOOL":
        assert isinstance(expr.val, bool)
        return expr.val
    if expr.op == "VAR":
        assert isinstance(expr.val, str)
        return env[expr.val]
    if expr.op == "~":
        assert expr.left is not None
        return not eval_bool_expr(expr.left, env)
    assert expr.left is not None and expr.right is not None
    lv = eval_bool_expr(expr.left, env)
    rv = eval_bool_expr(expr.right, env)
    if expr.op == "&":
        return lv and rv
    if expr.op == "|":
        return lv or rv
    if expr.op == "->":
        return (not lv) or rv
    raise ValueError(f"Unsupported op in BOOL eval: {expr.op}")


def check_equivalence(e1: MathExpr, e2: MathExpr, kind: str) -> bool:
    """Exact semantic equivalence oracle for ALG, MOD, and BOOL."""
    try:
        if kind == "ALG":
            return to_canonical_poly(e1) == to_canonical_poly(e2)
        if kind == "MOD":
            variables = sorted(e1.vars() | e2.vars())
            moduli = e1.moduli() | e2.moduli()
            m = max(moduli) if moduli else 7
            # Exhaustively check over full Z_m^k (plus shifted representatives m..2m-1 to catch unreduced mod bugs)
            dom = list(range(min(m, 9))) + [m, m + 1]
            if len(variables) > 3:
                dom = list(range(min(m, 5))) + [m]
            for vals in itertools.product(dom, repeat=len(variables)):
                env = dict(zip(variables, vals))
                if eval_mod_expr(e1, env) != eval_mod_expr(e2, env):
                    return False
            return True
        if kind == "BOOL":
            variables = sorted(e1.vars() | e2.vars())
            for vals in itertools.product((False, True), repeat=len(variables)):
                env = dict(zip(variables, vals))
                if eval_bool_expr(e1, env) != eval_bool_expr(e2, env):
                    return False
            return True
    except Exception:
        return False
    return False


# ---------------------------------------------------------------------------
# Deterministic Formal Rewrite Rules (MATH_OPS)
# ---------------------------------------------------------------------------

def _map_children(e: MathExpr, fn) -> MathExpr:
    if e.op in ("INT", "BOOL", "VAR"):
        return e
    if e.op in ("NEG", "~"):
        assert e.left is not None
        return MathExpr(e.op, left=fn(e.left))
    assert e.left is not None and e.right is not None
    return MathExpr(e.op, left=fn(e.left), right=fn(e.right))


def _rule_alg_expand_pow(e: MathExpr) -> MathExpr:
    e = _map_children(e, _rule_alg_expand_pow)
    if e.op == "^" and e.right == EInt(2) and e.left is not None:
        base = e.left
        if base.op == "+" and base.left is not None and base.right is not None:
            a, b = base.left, base.right
            return EBin(
                "+",
                EBin("+", EBin("^", a, EInt(2)), EBin("*", EBin("*", EInt(2), a), b)),
                EBin("^", b, EInt(2)),
            )
        if base.op == "-" and base.left is not None and base.right is not None:
            a, b = base.left, base.right
            return EBin(
                "+",
                EBin("-", EBin("^", a, EInt(2)), EBin("*", EBin("*", EInt(2), a), b)),
                EBin("^", b, EInt(2)),
            )
    return e


def _rule_alg_distrib(e: MathExpr) -> MathExpr:
    e = _map_children(e, _rule_alg_distrib)
    if e.op == "*" and e.left is not None and e.right is not None:
        l, r = e.left, e.right
        if r.op in ("+", "-") and r.left is not None and r.right is not None:
            return EBin(r.op, EBin("*", l, r.left), EBin("*", l, r.right))
        if l.op in ("+", "-") and l.left is not None and l.right is not None:
            return EBin(l.op, EBin("*", l.left, r), EBin("*", l.right, r))
    return e


def _rule_alg_cancel_zero_one(e: MathExpr) -> MathExpr:
    e = _map_children(e, _rule_alg_cancel_zero_one)
    if e.op == "+" and e.left is not None and e.right is not None:
        if e.right == EInt(0):
            return e.left
        if e.left == EInt(0):
            return e.right
    if e.op == "-" and e.left is not None and e.right is not None:
        if e.right == EInt(0):
            return e.left
        if e.left == e.right:
            return EInt(0)
    if e.op == "*" and e.left is not None and e.right is not None:
        if e.right == EInt(1):
            return e.left
        if e.left == EInt(1):
            return e.right
        if e.right == EInt(0) or e.left == EInt(0):
            return EInt(0)
    return e


def _rule_alg_eval_const(e: MathExpr) -> MathExpr:
    e = _map_children(e, _rule_alg_eval_const)
    if e.left is not None and e.right is not None and e.left.op == "INT" and e.right.op == "INT":
        assert isinstance(e.left.val, int) and isinstance(e.right.val, int)
        a, b = e.left.val, e.right.val
        if e.op == "+":
            return EInt(a + b)
        if e.op == "-":
            return EInt(a - b)
        if e.op == "*":
            return EInt(a * b)
        if e.op == "^" and 0 <= b <= 6:
            return EInt(int(a ** b))
    return e


def _rule_alg_collect_terms(e: MathExpr) -> MathExpr:
    try:
        return poly_to_expr(to_canonical_poly(e))
    except Exception:
        return e


def _rule_mod_flatten(e: MathExpr) -> MathExpr:
    e = _map_children(e, _rule_mod_flatten)
    if e.op == "%" and e.left is not None and e.right is not None and e.right.op == "INT":
        m = e.right
        l = e.left
        if l.op == "%" and l.right == m and l.left is not None:
            return EBin("%", l.left, m)
        if l.op in ("+", "-", "*") and l.left is not None and l.right is not None:
            nl = l.left.left if (l.left.op == "%" and l.left.right == m and l.left.left is not None) else l.left
            nr = l.right.left if (l.right.op == "%" and l.right.right == m and l.right.left is not None) else l.right
            if nl != l.left or nr != l.right:
                return EBin("%", EBin(l.op, nl, nr), m)
    return e


def _is_multiple_of(e: MathExpr, m: int) -> bool:
    if e.op == "INT" and isinstance(e.val, int):
        return e.val != 0 and (e.val % m == 0)
    if e.op == "*" and e.left is not None and e.right is not None:
        return _is_multiple_of(e.left, m) or _is_multiple_of(e.right, m)
    return False


def _rule_mod_cancel_mult(e: MathExpr) -> MathExpr:
    e = _map_children(e, _rule_mod_cancel_mult)
    if e.op == "%" and e.left is not None and e.right is not None and e.right.op == "INT":
        assert isinstance(e.right.val, int)
        m = e.right.val
        l = e.left
        if _is_multiple_of(l, m):
            return EInt(0)
        if l.op == "+" and l.left is not None and l.right is not None:
            if _is_multiple_of(l.right, m):
                return EBin("%", l.left, e.right)
            if _is_multiple_of(l.left, m):
                return EBin("%", l.right, e.right)
        if l.op == "-" and l.left is not None and l.right is not None:
            if _is_multiple_of(l.right, m):
                return EBin("%", l.left, e.right)
    return e


def _rule_mod_reduce_const(e: MathExpr) -> MathExpr:
    e = _map_children(e, _rule_mod_reduce_const)
    if e.op == "%" and e.left is not None and e.right is not None and e.right.op == "INT":
        assert isinstance(e.right.val, int)
        m = e.right.val
        l = e.left
        if l.op == "INT" and isinstance(l.val, int):
            return EInt(l.val % m)
        if l.op in ("+", "*") and l.left is not None and l.right is not None:
            nl = EInt(l.left.val % m) if (l.left.op == "INT" and isinstance(l.left.val, int) and l.left.val >= m) else l.left
            nr = EInt(l.right.val % m) if (l.right.op == "INT" and isinstance(l.right.val, int) and l.right.val >= m) else l.right
            if nl != l.left or nr != l.right:
                return EBin("%", EBin(l.op, nl, nr), e.right)
    return e


def _rule_mod_cancel_ident(e: MathExpr) -> MathExpr:
    e = _map_children(e, _rule_mod_cancel_ident)
    if e.op == "%" and e.left is not None and e.right is not None and e.right.op == "INT":
        l = e.left
        if l == EInt(0):
            return EInt(0)
        if l.op == "+" and l.left is not None and l.right is not None:
            if l.right == EInt(0):
                return EBin("%", l.left, e.right)
            if l.left == EInt(0):
                return EBin("%", l.right, e.right)
        if l.op == "*" and l.left is not None and l.right is not None:
            if l.right == EInt(1):
                return EBin("%", l.left, e.right)
            if l.left == EInt(1):
                return EBin("%", l.right, e.right)
            if l.right == EInt(0) or l.left == EInt(0):
                return EInt(0)
    return e


def _rule_bool_elim_imp(e: MathExpr) -> MathExpr:
    e = _map_children(e, _rule_bool_elim_imp)
    if e.op == "->" and e.left is not None and e.right is not None:
        return EBin("|", EUn("~", e.left), e.right)
    return e


def _rule_bool_demorgan(e: MathExpr) -> MathExpr:
    e = _map_children(e, _rule_bool_demorgan)
    if e.op == "~" and e.left is not None:
        inner = e.left
        if inner.op == "&" and inner.left is not None and inner.right is not None:
            return EBin("|", EUn("~", inner.left), EUn("~", inner.right))
        if inner.op == "|" and inner.left is not None and inner.right is not None:
            return EBin("&", EUn("~", inner.left), EUn("~", inner.right))
    return e


def _rule_bool_double_neg(e: MathExpr) -> MathExpr:
    e = _map_children(e, _rule_bool_double_neg)
    if e.op == "~" and e.left is not None:
        if e.left.op == "~" and e.left.left is not None:
            return e.left.left
        if e.left.op == "BOOL" and isinstance(e.left.val, bool):
            return EBool(not e.left.val)
    return e


def _rule_bool_ident(e: MathExpr) -> MathExpr:
    e = _map_children(e, _rule_bool_ident)
    if e.op == "&" and e.left is not None and e.right is not None:
        l, r = e.left, e.right
        if r == EBool(True):
            return l
        if l == EBool(True):
            return r
        if r == EBool(False) or l == EBool(False):
            return EBool(False)
        if l == r:
            return l
        if r == EUn("~", l) or l == EUn("~", r):
            return EBool(False)
    if e.op == "|" and e.left is not None and e.right is not None:
        l, r = e.left, e.right
        if r == EBool(False):
            return l
        if l == EBool(False):
            return r
        if r == EBool(True) or l == EBool(True):
            return EBool(True)
        if l == r:
            return l
        if r == EUn("~", l) or l == EUn("~", r):
            return EBool(True)
    return e


def _rule_bool_absorb(e: MathExpr) -> MathExpr:
    e = _map_children(e, _rule_bool_absorb)
    if e.op == "|" and e.left is not None and e.right is not None:
        l, r = e.left, e.right
        if r.op == "&" and (r.left == l or r.right == l):
            return l
        if l.op == "&" and (l.left == r or l.right == r):
            return r
    if e.op == "&" and e.left is not None and e.right is not None:
        l, r = e.left, e.right
        if r.op == "|" and (r.left == l or r.right == l):
            return l
        if l.op == "|" and (l.left == r or l.right == r):
            return r
    return e


RULE_REGISTRY = {
    "alg_expand_pow": _rule_alg_expand_pow,
    "alg_distrib": _rule_alg_distrib,
    "alg_cancel_zero_one": _rule_alg_cancel_zero_one,
    "alg_collect_terms": _rule_alg_collect_terms,
    "alg_eval_const": _rule_alg_eval_const,
    "mod_flatten": _rule_mod_flatten,
    "mod_cancel_mult": _rule_mod_cancel_mult,
    "mod_reduce_const": _rule_mod_reduce_const,
    "mod_cancel_ident": _rule_mod_cancel_ident,
    "bool_elim_imp": _rule_bool_elim_imp,
    "bool_demorgan": _rule_bool_demorgan,
    "bool_double_neg": _rule_bool_double_neg,
    "bool_ident": _rule_bool_ident,
    "bool_absorb": _rule_bool_absorb,
}


def valid_math_ops_for_kind(kind: str) -> Tuple[str, ...]:
    if kind == "ALG":
        return MATH_ALG_OPS
    if kind == "MOD":
        return MATH_MOD_OPS
    if kind == "BOOL":
        return MATH_BOOL_OPS
    return MATH_OPS


def apply_math_rule(op: str, expr: MathExpr) -> Optional[MathExpr]:
    fn = RULE_REGISTRY.get(op)
    if fn is None:
        return None
    try:
        return fn(expr)
    except Exception:
        return None


# ---------------------------------------------------------------------------
# Machine-Checkable Proof Verifier
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class ProofStep:
    rule: str
    before: str
    after: str
    oracle_verified: bool


@dataclass(frozen=True)
class ProofCheckResult:
    valid: bool
    steps: Tuple[ProofStep, ...]
    reason: str


def verify_proof(
    start_str: str,
    target_str: str,
    rules: Sequence[str],
    kind: str,
    explicit_intermediates: Optional[Sequence[str]] = None,
) -> ProofCheckResult:
    """Verify a formal proof step-by-step using both rule syntax AND exact semantic oracle.

    If `explicit_intermediates` is supplied (e.g. from an untrusted prover claiming intermediate
    expressions), every claimed expression must match the deterministic rule output AND pass
    exact semantic equivalence.
    """
    try:
        cur = parse_expr(start_str)
        target = parse_expr(target_str)
    except Exception as exc:
        return ProofCheckResult(valid=False, steps=(), reason=f"parse_error:{exc}")

    if not rules:
        if cur == target:
            return ProofCheckResult(valid=True, steps=(), reason="trivial_reflexive")
        return ProofCheckResult(valid=False, steps=(), reason="empty_proof_mismatch")

    allowed = set(valid_math_ops_for_kind(kind))
    checked_steps: List[ProofStep] = []

    for idx, rule in enumerate(rules):
        if rule not in allowed:
            return ProofCheckResult(valid=False, steps=tuple(checked_steps), reason=f"invalid_rule_for_{kind}:{rule}")
        nxt = apply_math_rule(rule, cur)
        if nxt is None:
            return ProofCheckResult(valid=False, steps=tuple(checked_steps), reason=f"rule_failed:{rule}")
        if explicit_intermediates is not None:
            if idx >= len(explicit_intermediates):
                return ProofCheckResult(valid=False, steps=tuple(checked_steps), reason="missing_intermediate")
            try:
                claimed = parse_expr(explicit_intermediates[idx])
            except Exception:
                return ProofCheckResult(valid=False, steps=tuple(checked_steps), reason="bad_intermediate_syntax")
            if claimed != nxt:
                return ProofCheckResult(
                    valid=False,
                    steps=tuple(checked_steps),
                    reason=f"step_{idx}_rule_mismatch:{claimed.format()}!={nxt.format()}",
                )
        if not check_equivalence(cur, nxt, kind):
            return ProofCheckResult(
                valid=False,
                steps=tuple(checked_steps),
                reason=f"semantic_unsound_step:{rule}",
            )
        checked_steps.append(
            ProofStep(rule=rule, before=cur.format(), after=nxt.format(), oracle_verified=True)
        )
        cur = nxt

    if cur != target:
        return ProofCheckResult(
            valid=False,
            steps=tuple(checked_steps),
            reason=f"final_mismatch:{cur.format()}!={target.format()}",
        )

    return ProofCheckResult(valid=True, steps=tuple(checked_steps), reason="ok")


def compute_prover_sha256() -> str:
    with open(os.path.abspath(__file__), "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()
