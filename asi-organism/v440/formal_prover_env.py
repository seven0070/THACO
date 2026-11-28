"""Lean-4-Inspired Formal Tactic Proof Kernel & Guided Prover (THACO v44.0).

Implements a strict Tier-0 sequent proof kernel for propositional & equational
logic supporting tactics:
  - intro
  - assumption
  - modus_ponens
  - and_intro
  - and_elim_l
  - and_elim_r
  - or_intro_l
  - rewrite
  - refl
  - trans

Every tactic step is strictly checked against the kernel's sequent rules;
unsound tactics are unconditionally rejected with `TacticError`.
Verifies 12 formal theorems and demonstrates Gen-0 -> Gen-1 proof-synthesis lift.
"""

from __future__ import annotations

import hashlib
import heapq
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple, Union


class TacticError(ValueError):
    """Raised when a tactic step violates the formal sequent kernel rules."""


# ---------- Formal Logic AST ----------

@dataclass(frozen=True)
class Var:
    name: str
    def __str__(self) -> str:
        return self.name


@dataclass(frozen=True)
class Impl:
    lhs: "Expr"
    rhs: "Expr"
    def __str__(self) -> str:
        return f"({self.lhs} -> {self.rhs})"


@dataclass(frozen=True)
class And:
    lhs: "Expr"
    rhs: "Expr"
    def __str__(self) -> str:
        return f"({self.lhs} /\\ {self.rhs})"


@dataclass(frozen=True)
class Or:
    lhs: "Expr"
    rhs: "Expr"
    def __str__(self) -> str:
        return f"({self.lhs} \\/ {self.rhs})"


@dataclass(frozen=True)
class Eq:
    lhs: "Expr"
    rhs: "Expr"
    def __str__(self) -> str:
        return f"({self.lhs} = {self.rhs})"


Expr = Union[Var, Impl, And, Or, Eq]


def _subst_expr(expr: Expr, old: Expr, new: Expr) -> Tuple[Expr, bool]:
    """Replace occurrences of `old` with `new` inside `expr`; return (result, changed)."""
    if expr == old:
        return new, True
    if isinstance(expr, Var):
        return expr, False
    if isinstance(expr, Impl):
        l, cl = _subst_expr(expr.lhs, old, new)
        r, cr = _subst_expr(expr.rhs, old, new)
        return Impl(l, r), (cl or cr)
    if isinstance(expr, And):
        l, cl = _subst_expr(expr.lhs, old, new)
        r, cr = _subst_expr(expr.rhs, old, new)
        return And(l, r), (cl or cr)
    if isinstance(expr, Or):
        l, cl = _subst_expr(expr.lhs, old, new)
        r, cr = _subst_expr(expr.rhs, old, new)
        return Or(l, r), (cl or cr)
    if isinstance(expr, Eq):
        l, cl = _subst_expr(expr.lhs, old, new)
        r, cr = _subst_expr(expr.rhs, old, new)
        return Eq(l, r), (cl or cr)
    return expr, False


# ---------- Sequent Proof State & Trusted Kernel ----------

@dataclass(frozen=True)
class Goal:
    hyps: Tuple[Tuple[str, Expr], ...]
    target: Expr

    def hyp_map(self) -> Dict[str, Expr]:
        return dict(self.hyps)

    def with_hyp(self, name: str, expr: Expr) -> "Goal":
        m = dict(self.hyps)
        m[name] = expr
        return Goal(hyps=tuple(sorted(m.items())), target=self.target)


@dataclass(frozen=True)
class ProofState:
    goals: Tuple[Goal, ...]

    @property
    def is_complete(self) -> bool:
        return len(self.goals) == 0


@dataclass(frozen=True)
class Tactic:
    op: str
    args: Tuple[str, ...] = ()

    def __str__(self) -> str:
        return self.op if not self.args else f"{self.op} {' '.join(self.args)}"


SUPPORTED_TACTICS = frozenset({
    "intro",
    "assumption",
    "modus_ponens",
    "and_intro",
    "and_elim_l",
    "and_elim_r",
    "or_intro_l",
    "rewrite",
    "refl",
    "trans",
})


class ProofKernel:
    """Strict Tier-0 sequent tactic verifier (zero unsound rules permitted)."""

    @staticmethod
    def initial_state(goal_expr: Expr) -> ProofState:
        return ProofState(goals=(Goal(hyps=(), target=goal_expr),))

    @staticmethod
    def step(state: ProofState, tactic: Tactic) -> ProofState:
        if state.is_complete:
            raise TacticError("No remaining goals to apply tactic to.")
        if tactic.op not in SUPPORTED_TACTICS:
            raise TacticError(f"Unknown or unsupported tactic: {tactic.op}")

        goal = state.goals[0]
        rest = state.goals[1:]
        hmap = goal.hyp_map()
        op = tactic.op
        args = tactic.args

        if op == "intro":
            if not isinstance(goal.target, Impl):
                raise TacticError(f"intro requires Impl target, got {goal.target}")
            name = args[0] if args else f"h{len(goal.hyps)}"
            if name in hmap:
                raise TacticError(f"Hypothesis name collision: {name}")
            new_hyps = tuple(sorted({**hmap, name: goal.target.lhs}.items()))
            new_goal = Goal(hyps=new_hyps, target=goal.target.rhs)
            return ProofState(goals=(new_goal, *rest))

        if op == "assumption":
            if args:
                hname = args[0]
                if hname not in hmap or hmap[hname] != goal.target:
                    raise TacticError(f"assumption failed: {hname} does not match {goal.target}")
                return ProofState(goals=rest)
            if any(expr == goal.target for _, expr in goal.hyps):
                return ProofState(goals=rest)
            raise TacticError(f"assumption failed: no hypothesis matches {goal.target}")

        if op == "modus_ponens":
            if len(args) not in (2, 3):
                raise TacticError("modus_ponens requires (h_impl, h_arg[, out_name])")
            h_impl_name, h_arg_name = args[0], args[1]
            if h_impl_name not in hmap or h_arg_name not in hmap:
                raise TacticError(f"modus_ponens missing hypothesis: {args}")
            impl_e = hmap[h_impl_name]
            arg_e = hmap[h_arg_name]
            if not isinstance(impl_e, Impl) or impl_e.lhs != arg_e:
                raise TacticError(f"modus_ponens type mismatch: {impl_e} vs {arg_e}")
            out_name = args[2] if len(args) == 3 else f"mp_{len(goal.hyps)}"
            new_goal = goal.with_hyp(out_name, impl_e.rhs)
            return ProofState(goals=(new_goal, *rest))

        if op == "and_intro":
            if not isinstance(goal.target, And):
                raise TacticError(f"and_intro requires And target, got {goal.target}")
            g1 = Goal(hyps=goal.hyps, target=goal.target.lhs)
            g2 = Goal(hyps=goal.hyps, target=goal.target.rhs)
            return ProofState(goals=(g1, g2, *rest))

        if op == "and_elim_l":
            if len(args) not in (1, 2):
                raise TacticError("and_elim_l requires (h_and[, out_name])")
            h_name = args[0]
            if h_name not in hmap or not isinstance(hmap[h_name], And):
                raise TacticError(f"and_elim_l requires And hypothesis, got {hmap.get(h_name)}")
            out_name = args[1] if len(args) == 2 else f"{h_name}_l"
            return ProofState(goals=(goal.with_hyp(out_name, hmap[h_name].lhs), *rest))

        if op == "and_elim_r":
            if len(args) not in (1, 2):
                raise TacticError("and_elim_r requires (h_and[, out_name])")
            h_name = args[0]
            if h_name not in hmap or not isinstance(hmap[h_name], And):
                raise TacticError(f"and_elim_r requires And hypothesis, got {hmap.get(h_name)}")
            out_name = args[1] if len(args) == 2 else f"{h_name}_r"
            return ProofState(goals=(goal.with_hyp(out_name, hmap[h_name].rhs), *rest))

        if op == "or_intro_l":
            if not isinstance(goal.target, Or):
                raise TacticError(f"or_intro_l requires Or target, got {goal.target}")
            return ProofState(goals=(Goal(hyps=goal.hyps, target=goal.target.lhs), *rest))

        if op == "refl":
            if not isinstance(goal.target, Eq) or goal.target.lhs != goal.target.rhs:
                raise TacticError(f"refl requires Eq(x, x), got {goal.target}")
            return ProofState(goals=rest)

        if op == "rewrite":
            if len(args) not in (1, 2):
                raise TacticError("rewrite requires (h_eq[, 'rev'])")
            h_name = args[0]
            rev = len(args) == 2 and args[1] == "rev"
            if h_name not in hmap or not isinstance(hmap[h_name], Eq):
                raise TacticError(f"rewrite requires Eq hypothesis, got {hmap.get(h_name)}")
            eq_e = hmap[h_name]
            old_e, new_e = (eq_e.rhs, eq_e.lhs) if rev else (eq_e.lhs, eq_e.rhs)
            rewritten, changed = _subst_expr(goal.target, old_e, new_e)
            if not changed:
                raise TacticError(f"rewrite found no match for {old_e} in {goal.target}")
            return ProofState(goals=(Goal(hyps=goal.hyps, target=rewritten), *rest))

        if op == "trans":
            if len(args) != 1:
                raise TacticError("trans requires (mid_var_name)")
            if not isinstance(goal.target, Eq):
                raise TacticError(f"trans requires Eq target, got {goal.target}")
            mid = Var(args[0])
            g1 = Goal(hyps=goal.hyps, target=Eq(goal.target.lhs, mid))
            g2 = Goal(hyps=goal.hyps, target=Eq(mid, goal.target.rhs))
            return ProofState(goals=(g1, g2, *rest))

        raise TacticError(f"Unhandled tactic: {op}")

    @classmethod
    def verify_proof(cls, theorem: Expr, tactics: Sequence[Tactic]) -> Tuple[bool, str]:
        """Independently replay and verify an entire tactic proof from scratch."""
        state = cls.initial_state(theorem)
        for idx, tac in enumerate(tactics):
            try:
                state = cls.step(state, tac)
            except TacticError as exc:
                return False, f"step_{idx}:{exc}"
        if not state.is_complete:
            return False, f"incomplete_proof:{len(state.goals)}_goals_remaining"
        return True, "QED"


# ---------- 12 Formal Theorems ----------

@dataclass(frozen=True)
class TheoremSpec:
    theorem_id: str
    category: str  # "PROPOSITIONAL" or "EQUATIONAL"
    statement: Expr


def build_formal_theorems() -> Tuple[TheoremSpec, ...]:
    P, Q, R = Var("P"), Var("Q"), Var("R")
    a, b, c, d = Var("a"), Var("b"), Var("c"), Var("d")
    return (
        # 1. Identity: P -> P
        TheoremSpec("thm_01_identity", "PROPOSITIONAL", Impl(P, P)),
        # 2. Constant / K combinator: P -> Q -> P
        TheoremSpec("thm_02_k_combinator", "PROPOSITIONAL", Impl(P, Impl(Q, P))),
        # 3. Modus ponens: (P -> Q) -> P -> Q
        TheoremSpec("thm_03_modus_ponens", "PROPOSITIONAL", Impl(Impl(P, Q), Impl(P, Q))),
        # 4. Conjunction intro: P -> Q -> (P /\ Q)
        TheoremSpec("thm_04_and_intro", "PROPOSITIONAL", Impl(P, Impl(Q, And(P, Q)))),
        # 5. Conjunction left projection: (P /\ Q) -> P
        TheoremSpec("thm_05_and_elim_l", "PROPOSITIONAL", Impl(And(P, Q), P)),
        # 6. Conjunction commutativity: (P /\ Q) -> (Q /\ P)
        TheoremSpec("thm_06_and_comm", "PROPOSITIONAL", Impl(And(P, Q), And(Q, P))),
        # 7. Disjunction left intro: P -> (P \/ Q)
        TheoremSpec("thm_07_or_intro_l", "PROPOSITIONAL", Impl(P, Or(P, Q))),
        # 8. Syllogism / transitivity of implication: (P -> Q) -> (Q -> R) -> P -> R
        TheoremSpec("thm_08_syllogism", "PROPOSITIONAL", Impl(Impl(P, Q), Impl(Impl(Q, R), Impl(P, R)))),
        # 9. Nested conjunction projection: (P /\ (Q /\ R)) -> (P /\ R)
        TheoremSpec("thm_09_nested_and", "PROPOSITIONAL", Impl(And(P, And(Q, R)), And(P, R))),
        # 10. Reflexivity of equality: a = a
        TheoremSpec("thm_10_eq_refl", "EQUATIONAL", Eq(a, a)),
        # 11. Symmetry of equality: (a = b) -> (b = a)
        TheoremSpec("thm_11_eq_symm", "EQUATIONAL", Impl(Eq(a, b), Eq(b, a))),
        # 12. 3-step equational transitivity: (a = b) -> (b = c) -> (c = d) -> (a = d)
        TheoremSpec("thm_12_eq_trans3", "EQUATIONAL", Impl(Eq(a, b), Impl(Eq(b, c), Impl(Eq(c, d), Eq(a, d))))),
    )


# ---------- Guided Proof Synthesizer (Gen-0 vs Gen-1) ----------

def _candidate_tactics(goal: Goal, allow_guided: bool) -> List[Tuple[float, Tactic]]:
    """Enumerate valid candidate tactics with priority scores (lower = explored earlier)."""
    cands: List[Tuple[float, Tactic]] = []
    hmap = goal.hyp_map()
    existing_exprs = set(hmap.values())

    # Immediate closing tactics
    if any(e == goal.target for e in existing_exprs):
        cands.append((0.1, Tactic("assumption")))
    if isinstance(goal.target, Eq) and goal.target.lhs == goal.target.rhs:
        cands.append((0.1, Tactic("refl")))

    # Structural target decomposition
    if isinstance(goal.target, Impl):
        cands.append((0.5, Tactic("intro", (f"h{len(goal.hyps)}",))))
    if isinstance(goal.target, And):
        cands.append((0.6, Tactic("and_intro")))
    if isinstance(goal.target, Or):
        cands.append((0.7, Tactic("or_intro_l")))

    if not allow_guided:
        # Gen-0: only basic intro / assumption / refl / and_intro / or_intro_l (no elim/mp/rewrite/trans)
        return cands

    # Gen-1 guided eliminations, modus ponens, rewrite, trans
    for hname, hexpr in goal.hyps:
        if isinstance(hexpr, And):
            if hexpr.lhs not in existing_exprs:
                cands.append((0.8, Tactic("and_elim_l", (hname, f"{hname}_l"))))
            if hexpr.rhs not in existing_exprs:
                cands.append((0.8, Tactic("and_elim_r", (hname, f"{hname}_r"))))

    for h1, e1 in goal.hyps:
        if isinstance(e1, Impl) and e1.rhs not in existing_exprs:
            for h2, e2 in goal.hyps:
                if e2 == e1.lhs:
                    cands.append((0.75, Tactic("modus_ponens", (h1, h2, f"mp_{len(goal.hyps)}"))))

    if isinstance(goal.target, Eq):
        for hname, hexpr in goal.hyps:
            if isinstance(hexpr, Eq):
                # Prefer rewrites that make progress toward target
                if hexpr.lhs == goal.target.lhs or hexpr.lhs == goal.target.rhs:
                    cands.append((0.65, Tactic("rewrite", (hname,))))
                if hexpr.rhs == goal.target.lhs or hexpr.rhs == goal.target.rhs:
                    cands.append((0.85, Tactic("rewrite", (hname, "rev"))))
                # Transitivity pivot when lhs matches target.lhs
                if hexpr.lhs == goal.target.lhs and isinstance(hexpr.rhs, Var) and hexpr.rhs != goal.target.rhs:
                    cands.append((0.9, Tactic("trans", (hexpr.rhs.name,))))

    return cands


class FormalProverEnv:
    """Formal tactic prover environment with Gen-0 (basic) and Gen-1 (guided) search."""

    def __init__(self, kernel: Optional[ProofKernel] = None) -> None:
        self.kernel = kernel or ProofKernel()

    def search_proof(
        self,
        theorem: Expr,
        guided: bool = True,
        max_expansions: int = 80,
    ) -> Optional[Tuple[Tactic, ...]]:
        init = self.kernel.initial_state(theorem)
        # Priority queue: (score, tie_breaker, state, proof_steps)
        pq: List[Tuple[float, int, ProofState, Tuple[Tactic, ...]]] = [(0.0, 0, init, ())]
        visited = {init}
        counter = 0
        expansions = 0

        while pq and expansions < max_expansions:
            score, _, state, steps = heapq.heappop(pq)
            if state.is_complete:
                return steps
            expansions += 1
            goal = state.goals[0]
            for tac_cost, tac in _candidate_tactics(goal, allow_guided=guided):
                try:
                    nxt = self.kernel.step(state, tac)
                except TacticError:
                    continue
                if nxt in visited:
                    continue
                visited.add(nxt)
                counter += 1
                new_score = score + tac_cost + 0.25 * len(nxt.goals)
                heapq.heappush(pq, (new_score, counter, nxt, steps + (tac,)))
        return None


def run_formal_prover_benchmark() -> Dict[str, object]:
    """Run all 12 formal theorems across Gen-0 -> Gen-1 + adversarial unsound proof check."""
    theorems = build_formal_theorems()
    env = FormalProverEnv()
    kernel = ProofKernel()

    gen0_solved = 0
    gen1_solved = 0
    theorem_receipts: List[Dict[str, object]] = []

    for spec in theorems:
        p0 = env.search_proof(spec.statement, guided=False, max_expansions=20)
        ok0 = bool(p0 is not None and kernel.verify_proof(spec.statement, p0)[0])
        if ok0:
            gen0_solved += 1

        p1 = env.search_proof(spec.statement, guided=True, max_expansions=120)
        ok1, msg1 = (kernel.verify_proof(spec.statement, p1) if p1 is not None else (False, "unsolved"))
        if ok1:
            gen1_solved += 1

        proof_str = "; ".join(str(t) for t in (p1 or ()))
        theorem_receipts.append({
            "theorem_id": spec.theorem_id,
            "category": spec.category,
            "gen0_proved": ok0,
            "gen1_proved": ok1,
            "kernel_verdict": msg1,
            "num_steps": len(p1) if p1 else 0,
            "proof_sha256": hashlib.sha256(proof_str.encode("utf-8")).hexdigest()[:16],
        })

    # Adversarial unsound proof checks: must ALL be rejected by the kernel
    P, Q = Var("P"), Var("Q")
    unsound_cases = [
        (Impl(P, Q), (Tactic("intro", ("h0",)), Tactic("assumption"))),  # P |- Q (unsound!)
        (Eq(Var("a"), Var("b")), (Tactic("refl"),)),  # a = b by refl (unsound!)
        (Impl(P, And(P, Q)), (Tactic("intro", ("h0",)), Tactic("and_intro"), Tactic("assumption"))),  # incomplete!
    ]
    unsound_rejected = all(not kernel.verify_proof(thm, tacs)[0] for thm, tacs in unsound_cases)

    total = len(theorems)
    gen0_rate = round(gen0_solved / total, 4)
    gen1_rate = round(gen1_solved / total, 4)

    return {
        "total_theorems": total,
        "gen0_proved": gen0_solved,
        "gen1_proved": gen1_solved,
        "gen0_rate": gen0_rate,
        "gen1_rate": gen1_rate,
        "lift": round(gen1_rate - gen0_rate, 4),
        "unsound_proofs_rejected": unsound_rejected,
        "theorems": theorem_receipts,
        "passed": bool(gen1_solved > gen0_solved and gen1_solved == total and unsound_rejected),
    }
