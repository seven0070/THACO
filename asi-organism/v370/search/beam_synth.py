"""Neural-guided beam search synthesizer with locked budget across generations."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from ..dsl import OP_TO_IDX, Program, Value, apply_op, ops_for_domain
from ..neural import (
    AsmGptBridge,
    PolicyNet,
    extract_task_features,
    feature_bucket_signature,
)
from ..tcb import TaskView


@dataclass(frozen=True)
class SearchBudget:
    beam_width: int = 6
    max_depth: int = 4
    max_expansions: int = 48


@dataclass(frozen=True)
class SynthesisResult:
    solved: bool
    program: Optional[Program]
    expansions: int
    elapsed_ms: float
    source: str  # "asm_gpt_prior", "neural_beam", or "none"


def _matches_train_pairs(prog: Program, task_view: TaskView) -> bool:
    for inp, expected in task_view.train_pairs:
        if prog.execute(inp) != expected:
            return False
    return True


def synthesize_program(
    task_view: TaskView,
    policy: PolicyNet,
    budget: SearchBudget,
    asm_gpt: Optional[AsmGptBridge] = None,
    seed: int = 370,
) -> SynthesisResult:
    """Synthesize a DSL Program using ONLY TaskView (no test_outputs) within a locked budget."""
    t0 = time.perf_counter()
    domain = task_view.domain
    valid_ops = ops_for_domain(domain)
    init_states = tuple(inp for inp, _ in task_view.train_pairs)
    goal_states = tuple(out for _, out in task_view.train_pairs)

    expansions = 0
    visited_ops = set()

    # 1. Optional asm-gpt-train program prior proposals (counted strictly within max_expansions)
    asm_op_bonus: Dict[str, float] = {}
    if asm_gpt is not None and asm_gpt.active_ckpt is not None:
        init_feat = extract_task_features(domain, init_states, goal_states)
        feat_sig = feature_bucket_signature(domain, init_feat)
        prior_progs = asm_gpt.sample_candidate_programs(
            domain=domain,
            feat_sig=feat_sig,
            max_candidates=2,
            seed=370,
        )
        for prog in prior_progs:
            if expansions >= budget.max_expansions:
                break
            if prog.depth > budget.max_depth or prog.ops in visited_ops:
                continue
            visited_ops.add(prog.ops)
            expansions += 1
            for op in prog.ops:
                asm_op_bonus[op] = asm_op_bonus.get(op, 0.0) + 0.35
            if _matches_train_pairs(prog, task_view):
                return SynthesisResult(
                    solved=True,
                    program=prog,
                    expansions=expansions,
                    elapsed_ms=(time.perf_counter() - t0) * 1000.0,
                    source="asm_gpt_prior",
                )

    # 2. Neural-guided beam search
    # Beam item: (cum_log_prob, ops_tuple, current_states_tuple)
    beam: List[Tuple[float, Tuple[str, ...], Tuple[Value, ...]]] = [(0.0, (), init_states)]

    for depth in range(1, budget.max_depth + 1):
        if not beam or expansions >= budget.max_expansions:
            break

        next_candidates: List[Tuple[float, Tuple[str, ...], Tuple[Value, ...]]] = []
        # Allocate per-node branching so budget covers depths 1..max_depth
        remaining = budget.max_expansions - expansions
        if depth == 1:
            per_node_k = min(len(valid_ops), max(budget.beam_width, remaining // 3))
        else:
            per_node_k = max(2, min(len(valid_ops), max(2, remaining // max(1, len(beam) * (budget.max_depth - depth + 1)))))

        for score, ops_prefix, cur_states in beam:
            if expansions >= budget.max_expansions:
                break
            feat = extract_task_features(domain, cur_states, goal_states)
            log_probs = policy.predict_log_probs(feat, domain)

            # Rank valid ops by PolicyNet log-prob + asm-gpt prior bonus
            ranked_ops = sorted(
                valid_ops,
                key=lambda op: float(log_probs[OP_TO_IDX[op]]) + asm_op_bonus.get(op, 0.0),
                reverse=True,
            )

            tried_here = 0
            for op in ranked_ops:
                if tried_here >= per_node_k or expansions >= budget.max_expansions:
                    break
                new_ops = ops_prefix + (op,)
                if new_ops in visited_ops:
                    continue
                visited_ops.add(new_ops)
                expansions += 1
                tried_here += 1

                # Apply op to all training states
                new_states_list: List[Value] = []
                valid = True
                for s in cur_states:
                    try:
                        ns = apply_op(op, domain, s)
                        new_states_list.append(ns)
                    except Exception:
                        valid = False
                        break
                if not valid:
                    continue
                new_states = tuple(new_states_list)

                if new_states == goal_states:
                    return SynthesisResult(
                        solved=True,
                        program=Program(domain=domain, ops=new_ops),
                        expansions=expansions,
                        elapsed_ms=(time.perf_counter() - t0) * 1000.0,
                        source="neural_beam",
                    )

                new_score = score + float(log_probs[OP_TO_IDX[op]]) + asm_op_bonus.get(op, 0.0)
                next_candidates.append((new_score, new_ops, new_states))

        next_candidates.sort(key=lambda item: item[0], reverse=True)
        beam = next_candidates[: budget.beam_width]

    return SynthesisResult(
        solved=False,
        program=None,
        expansions=expansions,
        elapsed_ms=(time.perf_counter() - t0) * 1000.0,
        source="none",
    )
