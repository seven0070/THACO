"""Strictly Disjoint Multi-Domain Benchmark Generator for THACO v39.0.

Generates:
  - 100 UNSEEN (`REAL_HELDOUT`) tasks: 50 Python Code Synthesis + 50 Formal Math/Logic Proofs
  -  30 ANCHOR tasks:                 15 Python Code Synthesis + 15 Formal Math/Logic Proofs
  - 100 WAKE tasks:                   50 Python Code Synthesis + 50 Formal Math/Logic Proofs

Guarantees `disjoint_overlap_count == 0` across all splits (disjoint program compositions
for CODE; disjoint theorem statements for MATH) and writes `results/eval_frozen_v390_100.json`
with a cryptographic SHA-256 digest.
"""

from __future__ import annotations

import hashlib
import itertools
import json
import os
import random
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

from .code_sandbox import (
    CODE_LIST_REDUCE_OPS,
    CODE_LIST_TRANSFORM_OPS,
    CODE_STR_OPS,
    CodeProgram,
    CodeValue,
    generate_random_property_inputs,
)
from .math_prover import (
    MATH_ALG_OPS,
    MATH_BOOL_OPS,
    MATH_MOD_OPS,
    apply_math_rule,
    parse_expr,
    verify_proof,
)


@dataclass(frozen=True)
class CodeTask:
    task_id: str
    domain: str  # "CODE"
    subkind: str  # "LIST" or "STR"
    split: str  # "WAKE", "ANCHOR", "REAL_HELDOUT"
    train_pairs: Tuple[Tuple[CodeValue, CodeValue], ...]
    test_pairs: Tuple[Tuple[CodeValue, CodeValue], ...]
    property_pairs: Tuple[Tuple[CodeValue, CodeValue], ...]
    ground_truth_ops: Tuple[str, ...]
    signature: str


@dataclass(frozen=True)
class MathTask:
    task_id: str
    domain: str  # "MATH"
    subkind: str  # "ALG", "MOD", or "BOOL"
    split: str  # "WAKE", "ANCHOR", "REAL_HELDOUT"
    start_expr: str
    target_expr: str
    ground_truth_ops: Tuple[str, ...]
    signature: str


@dataclass(frozen=True)
class BenchmarkSuite:
    wake_tasks: Tuple[Any, ...]
    anchor_tasks: Tuple[Any, ...]
    unseen_tasks: Tuple[Any, ...]
    disjoint_overlap_count: int
    frozen_eval_path: str
    frozen_eval_sha256: str


# ---------------------------------------------------------------------------
# Code Synthesis Task Pool (Distinct non-degenerate compositions)
# ---------------------------------------------------------------------------

def _is_nontrivial_code_prog(prog: CodeProgram, sample_inputs: Sequence[CodeValue]) -> bool:
    """Reject degenerate programs where every op is a no-op or produces empty/constant outputs."""
    # Check each step makes a real change on at least one input
    cur_vals = [list(x) if isinstance(x, list) else x for x in sample_inputs]
    for idx, op in enumerate(prog.ops):
        sub = CodeProgram(ops=(op,), input_kind=prog.input_kind)
        nxt_vals = []
        changed = False
        for v in cur_vals:
            nv = sub.execute(v)
            if nv is None:
                return False
            if nv != v:
                changed = True
            nxt_vals.append(nv)
        if not changed:
            return False
        cur_vals = nxt_vals

    # Reject trivial constant outputs across all inputs
    if len({repr(v) for v in cur_vals}) < 2:
        return False
    # Reject empty lists everywhere
    if all(isinstance(v, list) and len(v) == 0 for v in cur_vals):
        return False
    return True


def _build_code_candidates(rng: random.Random) -> Tuple[List[CodeProgram], List[CodeProgram]]:
    """Build large pools of non-degenerate LIST and STR CodePrograms of depths 1, 2, 3."""
    list_probe = [[-3, 2, -1, 4, 5, 0], [6, -2, 3, 1, -5, 8], [-4, 1, 2, 7, -1, 3], [5, 0, -2, 3, 6, 1]]
    str_probe = ["abracadabra", "HelloWorld", "python39", "FormalMath"]

    list_d1: List[CodeProgram] = []
    list_d2: List[CodeProgram] = []
    list_d3: List[CodeProgram] = []

    for op in CODE_LIST_TRANSFORM_OPS + CODE_LIST_REDUCE_OPS:
        p = CodeProgram((op,), "LIST")
        if _is_nontrivial_code_prog(p, list_probe):
            list_d1.append(p)

    for a in CODE_LIST_TRANSFORM_OPS:
        for b in CODE_LIST_TRANSFORM_OPS + CODE_LIST_REDUCE_OPS:
            if a == b:
                continue
            p = CodeProgram((a, b), "LIST")
            if _is_nontrivial_code_prog(p, list_probe):
                list_d2.append(p)

    # Sample diverse depth-3 list compositions
    d3_combos = [
        (a, b, c)
        for a in CODE_LIST_TRANSFORM_OPS
        for b in CODE_LIST_TRANSFORM_OPS
        for c in CODE_LIST_TRANSFORM_OPS + CODE_LIST_REDUCE_OPS
        if a != b and b != c and a != c
    ]
    rng.shuffle(d3_combos)
    for combo in d3_combos:
        p = CodeProgram(combo, "LIST")
        if _is_nontrivial_code_prog(p, list_probe):
            list_d3.append(p)
            if len(list_d3) >= 120:
                break

    str_d1: List[CodeProgram] = []
    str_d2: List[CodeProgram] = []
    str_d3: List[CodeProgram] = []

    for op in CODE_STR_OPS:
        p = CodeProgram((op,), "STR")
        if _is_nontrivial_code_prog(p, str_probe):
            str_d1.append(p)

    for a in CODE_STR_OPS:
        for b in CODE_STR_OPS:
            if a == b:
                continue
            p = CodeProgram((a, b), "STR")
            if _is_nontrivial_code_prog(p, str_probe):
                str_d2.append(p)

    for a in CODE_STR_OPS:
        for b in CODE_STR_OPS:
            for c in CODE_STR_OPS:
                if len({a, b, c}) < 3:
                    continue
                p = CodeProgram((a, b, c), "STR")
                if _is_nontrivial_code_prog(p, str_probe):
                    str_d3.append(p)

    rng.shuffle(list_d1)
    rng.shuffle(list_d2)
    rng.shuffle(list_d3)
    rng.shuffle(str_d1)
    rng.shuffle(str_d2)
    rng.shuffle(str_d3)

    return (list_d1, list_d2, list_d3), (str_d1, str_d2, str_d3)  # type: ignore[return-value]


def _make_code_task(task_id: str, split: str, prog: CodeProgram, seed: int) -> CodeTask:
    train_in = generate_random_property_inputs(prog.input_kind, count=4, seed=seed)
    test_in = generate_random_property_inputs(prog.input_kind, count=2, seed=seed + 10007)
    prop_in = generate_random_property_inputs(prog.input_kind, count=6, seed=seed + 20011)

    train_pairs = tuple((inp, prog.execute(inp)) for inp in train_in)
    test_pairs = tuple((inp, prog.execute(inp)) for inp in test_in)
    prop_pairs = tuple((inp, prog.execute(inp)) for inp in prop_in)

    sig = f"CODE:{prog.input_kind}:{prog.compact()}"
    return CodeTask(
        task_id=task_id,
        domain="CODE",
        subkind=prog.input_kind,
        split=split,
        train_pairs=train_pairs,  # type: ignore[arg-type]
        test_pairs=test_pairs,  # type: ignore[arg-type]
        property_pairs=prop_pairs,  # type: ignore[arg-type]
        ground_truth_ops=prog.ops,
        signature=sig,
    )


# ---------------------------------------------------------------------------
# Formal Math & Logic Theorem Pool (Verified by Tier-0 Math Prover)
# ---------------------------------------------------------------------------

def _derive_shortest_proof(start_str: str, kind: str, target_ops: Sequence[str]) -> Optional[Tuple[str, Tuple[str, ...]]]:
    """Apply `target_ops` to `start_str`, skipping no-ops, and verify via Tier-0 prover."""
    cur = parse_expr(start_str)
    used_ops: List[str] = []
    for op in target_ops:
        nxt = apply_math_rule(op, cur)
        if nxt is not None and nxt != cur:
            used_ops.append(op)
            cur = nxt
    if not used_ops:
        return None
    target_str = cur.format()
    res = verify_proof(start_str, target_str, used_ops, kind)
    if not res.valid:
        return None
    return target_str, tuple(used_ops)


def _generate_alg_theorems(rng: random.Random) -> List[Tuple[str, str, Tuple[str, ...]]]:
    """Generate diverse algebraic identity proofs of depth 1, 2, 3."""
    vars_pairs = [("x", "y"), ("a", "b"), ("u", "v"), ("p", "q"), ("m", "n")]
    consts = [1, 2, 3, 4, 5, 6]
    templates: List[Tuple[str, Tuple[str, ...]]] = []

    for v1, v2 in vars_pairs:
        for c in consts:
            # Depth 2-3: expand square + collect / cancel
            templates.append((f"(({v1} + {c})^2) + 0", ("alg_cancel_zero_one", "alg_expand_pow", "alg_collect_terms")))
            templates.append((f"(({v1} - {c})^2) * 1", ("alg_cancel_zero_one", "alg_expand_pow", "alg_collect_terms")))
            templates.append((f"({v1} + {v2})^2", ("alg_expand_pow", "alg_collect_terms")))
            templates.append((f"({v1} - {v2})^2", ("alg_expand_pow", "alg_collect_terms")))
            # Depth 2-3: distribute + eval_const / collect
            templates.append((f"{c} * ({v1} + {v2}) + {v1}", ("alg_distrib", "alg_collect_terms")))
            templates.append((f"({c} + 1) * ({v1} + {v2})", ("alg_eval_const", "alg_distrib", "alg_collect_terms")))
            templates.append((f"({v1} * ({v2} + {c})) + 0", ("alg_cancel_zero_one", "alg_distrib", "alg_collect_terms")))
            templates.append((f"({c} * ({v1} - {v2})) * 1", ("alg_cancel_zero_one", "alg_distrib", "alg_collect_terms")))
            templates.append((f"({v1} + {c}) * 1 + (2 * 3)", ("alg_eval_const", "alg_cancel_zero_one", "alg_collect_terms")))
            templates.append((f"({v1} * 1) + ({c} + {c})", ("alg_eval_const", "alg_cancel_zero_one")))
            # Depth 1-2: direct
            templates.append((f"({v1} + 0) * 1", ("alg_cancel_zero_one",)))
            templates.append((f"{c} * ({v1} + {v2})", ("alg_distrib",)))

    seen: Set[str] = set()
    out: List[Tuple[str, str, Tuple[str, ...]]] = []
    for start_s, ops in templates:
        canon_start = parse_expr(start_s).format()
        if canon_start in seen:
            continue
        derived = _derive_shortest_proof(canon_start, "ALG", ops)
        if derived is not None:
            target_s, used_ops = derived
            seen.add(canon_start)
            out.append((canon_start, target_s, used_ops))
    rng.shuffle(out)
    return out


def _generate_mod_theorems(rng: random.Random) -> List[Tuple[str, str, Tuple[str, ...]]]:
    """Generate diverse modular arithmetic law proofs of depth 1, 2, 3."""
    var_names = ["x", "y", "a", "b", "n", "k"]
    moduli = [3, 5, 7, 11, 13]
    templates: List[Tuple[str, Tuple[str, ...]]] = []

    for m in moduli:
        for v in var_names:
            # Depth 3: flatten -> reduce_const -> cancel_ident
            templates.append((f"((({v} % {m}) + {m}) % {m})", ("mod_flatten", "mod_cancel_mult")))
            templates.append((f"((({v} % {m}) + {2 * m}) % {m})", ("mod_flatten", "mod_cancel_mult")))
            templates.append((f"((({v} % {m}) + {m + 1}) % {m})", ("mod_flatten", "mod_reduce_const")))
            templates.append((f"((({v} % {m}) * {m + 1}) % {m})", ("mod_flatten", "mod_reduce_const", "mod_cancel_ident")))
            templates.append((f"((({v} % {m}) * {2 * m + 1}) % {m})", ("mod_flatten", "mod_reduce_const", "mod_cancel_ident")))
            templates.append((f"((({v} % {m}) + {m}) % {m}) % {m}", ("mod_flatten", "mod_cancel_mult")))
            templates.append((f"(({v} + {m}) % {m}) % {m}", ("mod_flatten", "mod_cancel_mult")))
            templates.append((f"(({v} * {m + 1}) % {m})", ("mod_reduce_const", "mod_cancel_ident")))
            templates.append((f"(({v} + {3 * m}) % {m})", ("mod_cancel_mult",)))
            templates.append((f"((({v} % {m}) * 1) % {m})", ("mod_flatten", "mod_cancel_ident")))
            templates.append((f"((({v} % {m}) + 0) % {m})", ("mod_flatten", "mod_cancel_ident")))
            templates.append((f"(({v} * {2 * m}) % {m})", ("mod_cancel_mult",)))

    seen: Set[str] = set()
    out: List[Tuple[str, str, Tuple[str, ...]]] = []
    for start_s, ops in templates:
        canon_start = parse_expr(start_s).format()
        if canon_start in seen:
            continue
        derived = _derive_shortest_proof(canon_start, "MOD", ops)
        if derived is not None:
            target_s, used_ops = derived
            seen.add(canon_start)
            out.append((canon_start, target_s, used_ops))
    rng.shuffle(out)
    return out


def _generate_bool_theorems(rng: random.Random) -> List[Tuple[str, str, Tuple[str, ...]]]:
    """Generate diverse propositional logic proofs of depth 1, 2, 3."""
    var_pairs = [
        ("A", "B"),
        ("P", "Q"),
        ("X", "Y"),
        ("R", "S"),
        ("U", "V"),
        ("M", "N"),
        ("A", "C"),
        ("P", "R"),
        ("X", "Z"),
    ]
    templates: List[Tuple[str, Tuple[str, ...]]] = []

    for v1, v2 in var_pairs:
        # Depth 3: elim_imp -> demorgan -> double_neg / ident
        templates.append((f"~({v1} -> {v2})", ("bool_elim_imp", "bool_demorgan", "bool_double_neg")))
        templates.append((f"(~{v1} -> {v2}) | False", ("bool_elim_imp", "bool_double_neg", "bool_ident")))
        templates.append((f"(~{v1} -> {v1})", ("bool_elim_imp", "bool_double_neg", "bool_ident")))
        templates.append((f"~(~{v1} & ~{v2}) & True", ("bool_demorgan", "bool_double_neg", "bool_ident")))
        templates.append((f"~(~{v1} | ~{v2}) | False", ("bool_demorgan", "bool_double_neg", "bool_ident")))
        templates.append((f"~(~{v1} & ~{v2})", ("bool_demorgan", "bool_double_neg")))
        templates.append((f"~(~{v1} | ~{v2})", ("bool_demorgan", "bool_double_neg")))
        templates.append((f"({v1} -> {v1})", ("bool_elim_imp", "bool_ident")))
        templates.append((f"({v1} -> False)", ("bool_elim_imp", "bool_ident")))
        templates.append((f"({v1} -> True)", ("bool_elim_imp", "bool_ident")))
        templates.append((f"~~({v1} | ({v1} & {v2}))", ("bool_double_neg", "bool_absorb")))
        templates.append((f"~~({v1} & ({v1} | {v2}))", ("bool_double_neg", "bool_absorb")))
        templates.append((f"({v1} | ({v1} & {v2})) & True", ("bool_ident", "bool_absorb")))
        templates.append((f"({v1} & ({v1} | {v2})) | False", ("bool_ident", "bool_absorb")))
        templates.append((f"~({v1} & {v2})", ("bool_demorgan",)))
        templates.append((f"({v1} | ({v1} & {v2}))", ("bool_absorb",)))

    seen: Set[str] = set()
    out: List[Tuple[str, str, Tuple[str, ...]]] = []
    for start_s, ops in templates:
        canon_start = parse_expr(start_s).format()
        if canon_start in seen:
            continue
        derived = _derive_shortest_proof(canon_start, "BOOL", ops)
        if derived is not None:
            target_s, used_ops = derived
            seen.add(canon_start)
            out.append((canon_start, target_s, used_ops))
    rng.shuffle(out)
    return out


# ---------------------------------------------------------------------------
# Benchmark Assembly & Frozen Eval Persistence
# ---------------------------------------------------------------------------

def _pick_by_depth(
    pool: Sequence[Tuple[str, str, Tuple[str, ...]]],
    n_anchor: int,
    n_unseen: int,
    n_wake: int,
) -> Tuple[List[Tuple[str, str, Tuple[str, ...]]], List[Tuple[str, str, Tuple[str, ...]]], List[Tuple[str, str, Tuple[str, ...]]]]:
    """Partition theorem pool into strictly disjoint (anchor, unseen, wake) splits."""
    d1 = [x for x in pool if len(x[2]) == 1]
    d2 = [x for x in pool if len(x[2]) == 2]
    d3 = [x for x in pool if len(x[2]) >= 3]
    ordered = d2 + d3 + d1  # Favor depth 2 & 3 so neural guidance matters!

    # Interleave so every split gets balanced depths
    anchor: List[Tuple[str, str, Tuple[str, ...]]] = []
    unseen: List[Tuple[str, str, Tuple[str, ...]]] = []
    wake: List[Tuple[str, str, Tuple[str, ...]]] = []

    # Take depth-1/2 for anchor first, depth-2/3 for unseen & wake
    used: Set[str] = set()
    for item in d1 + d2 + d3:
        if len(anchor) >= n_anchor:
            break
        if item[0] not in used:
            anchor.append(item)
            used.add(item[0])

    # Alternate unseen and wake from remaining d2+d3+d1
    rem = [x for x in (d2 + d3 + d1) if x[0] not in used]
    for item in rem:
        if len(unseen) < n_unseen and (len(unseen) <= len(wake) or len(wake) >= n_wake):
            unseen.append(item)
            used.add(item[0])
        elif len(wake) < n_wake:
            wake.append(item)
            used.add(item[0])
        if len(unseen) >= n_unseen and len(wake) >= n_wake:
            break

    assert len(anchor) == n_anchor, f"anchor shortfall: {len(anchor)}/{n_anchor}"
    assert len(unseen) == n_unseen, f"unseen shortfall: {len(unseen)}/{n_unseen}"
    assert len(wake) == n_wake, f"wake shortfall: {len(wake)}/{n_wake}"
    return anchor, unseen, wake


def build_v390_benchmark(
    results_dir: Optional[str] = None,
    seed: int = 390,
) -> BenchmarkSuite:
    """Build strictly disjoint WAKE (100), ANCHOR (30), UNSEEN (100) suites and save frozen eval JSON."""
    rng = random.Random(seed)
    if results_dir is None:
        results_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
    os.makedirs(results_dir, exist_ok=True)

    # 1. CODE tasks: 15 ANCHOR (10 LIST + 5 STR), 50 UNSEEN (35 LIST + 15 STR), 50 WAKE (35 LIST + 15 STR)
    (list_d1, list_d2, list_d3), (str_d1, str_d2, str_d3) = _build_code_candidates(rng)

    used_code_sigs: Set[Tuple[str, Tuple[str, ...]]] = set()

    def take_code(pools: Sequence[List[CodeProgram]], n: int) -> List[CodeProgram]:
        out: List[CodeProgram] = []
        for pool in pools:
            for p in pool:
                key = (p.input_kind, p.ops)
                if key not in used_code_sigs:
                    used_code_sigs.add(key)
                    out.append(p)
                    if len(out) >= n:
                        return out
        raise RuntimeError(f"Not enough unique code programs: got {len(out)}/{n}")

    # Anchor: 4 d1 + 6 d2 LIST, 2 d1 + 3 d2 STR
    anchor_list = take_code([list_d1], 4) + take_code([list_d2], 6)
    anchor_str = take_code([str_d1], 2) + take_code([str_d2], 3)

    # Unseen: 22 d2 + 13 d3 LIST, 8 d2 + 7 d3 STR
    unseen_list = take_code([list_d2], 22) + take_code([list_d3], 13)
    unseen_str = take_code([str_d2], 8) + take_code([str_d3], 7)

    # Wake: 5 d1 + 20 d2 + 10 d3 LIST, 3 d1 + 7 d2 + 5 d3 STR
    wake_list = take_code([list_d1], 5) + take_code([list_d2], 20) + take_code([list_d3], 10)
    wake_str = take_code([str_d1], 3) + take_code([str_d2], 7) + take_code([str_d3], 5)

    anchor_tasks: List[Any] = []
    unseen_tasks: List[Any] = []
    wake_tasks: List[Any] = []

    for i, p in enumerate(anchor_list + anchor_str):
        anchor_tasks.append(_make_code_task(f"ANC_CODE_{i:03d}", "ANCHOR", p, seed=1000 + i))
    for i, p in enumerate(unseen_list + unseen_str):
        unseen_tasks.append(_make_code_task(f"UNSEEN_CODE_{i:03d}", "REAL_HELDOUT", p, seed=2000 + i))
    for i, p in enumerate(wake_list + wake_str):
        wake_tasks.append(_make_code_task(f"WAKE_CODE_{i:03d}", "WAKE", p, seed=3000 + i))

    # 2. MATH tasks: 15 ANCHOR (5 ALG + 5 MOD + 5 BOOL), 50 UNSEEN (18 ALG + 16 MOD + 16 BOOL), 50 WAKE (18 + 16 + 16)
    alg_pool = _generate_alg_theorems(rng)
    mod_pool = _generate_mod_theorems(rng)
    bool_pool = _generate_bool_theorems(rng)

    alg_a, alg_u, alg_w = _pick_by_depth(alg_pool, 5, 18, 18)
    mod_a, mod_u, mod_w = _pick_by_depth(mod_pool, 5, 16, 16)
    bool_a, bool_u, bool_w = _pick_by_depth(bool_pool, 5, 16, 16)

    def _pack_math(items: Sequence[Tuple[str, str, Tuple[str, ...]]], kind: str, split: str, prefix: str, start_idx: int) -> List[MathTask]:
        res: List[MathTask] = []
        for k, (st, tg, ops) in enumerate(items):
            sig = f"MATH:{kind}:{st}==>{tg}"
            res.append(
                MathTask(
                    task_id=f"{prefix}_{start_idx + k:03d}",
                    domain="MATH",
                    subkind=kind,
                    split=split,
                    start_expr=st,
                    target_expr=tg,
                    ground_truth_ops=ops,
                    signature=sig,
                )
            )
        return res

    anchor_tasks.extend(_pack_math(alg_a, "ALG", "ANCHOR", "ANC_MATH", 0))
    anchor_tasks.extend(_pack_math(mod_a, "MOD", "ANCHOR", "ANC_MATH", 5))
    anchor_tasks.extend(_pack_math(bool_a, "BOOL", "ANCHOR", "ANC_MATH", 10))

    unseen_tasks.extend(_pack_math(alg_u, "ALG", "REAL_HELDOUT", "UNSEEN_MATH", 0))
    unseen_tasks.extend(_pack_math(mod_u, "MOD", "REAL_HELDOUT", "UNSEEN_MATH", 18))
    unseen_tasks.extend(_pack_math(bool_u, "BOOL", "REAL_HELDOUT", "UNSEEN_MATH", 34))

    wake_tasks.extend(_pack_math(alg_w, "ALG", "WAKE", "WAKE_MATH", 0))
    wake_tasks.extend(_pack_math(mod_w, "MOD", "WAKE", "WAKE_MATH", 18))
    wake_tasks.extend(_pack_math(bool_w, "BOOL", "WAKE", "WAKE_MATH", 34))

    # 3. Verify strict zero overlap across ALL splits
    wake_sigs = {t.signature for t in wake_tasks}
    anchor_sigs = {t.signature for t in anchor_tasks}
    unseen_sigs = {t.signature for t in unseen_tasks}

    overlap = (
        len(wake_sigs & unseen_sigs)
        + len(anchor_sigs & unseen_sigs)
        + len(wake_sigs & anchor_sigs)
    )
    if overlap != 0:
        raise RuntimeError(f"Benchmark leakage detected: disjoint_overlap_count={overlap}")

    # 4. Persist frozen evaluation benchmark (100 UNSEEN + 30 ANCHOR) with SHA-256
    def _serialize_task(t: Any) -> Dict[str, Any]:
        if isinstance(t, CodeTask):
            return {
                "task_id": t.task_id,
                "domain": t.domain,
                "subkind": t.subkind,
                "split": t.split,
                "train_pairs": [list(p) for p in t.train_pairs],
                "test_pairs": [list(p) for p in t.test_pairs],
                "property_pairs": [list(p) for p in t.property_pairs],
                "ground_truth_ops": list(t.ground_truth_ops),
                "signature": t.signature,
            }
        return {
            "task_id": t.task_id,
            "domain": t.domain,
            "subkind": t.subkind,
            "split": t.split,
            "start_expr": t.start_expr,
            "target_expr": t.target_expr,
            "ground_truth_ops": list(t.ground_truth_ops),
            "signature": t.signature,
        }

    frozen_payload = {
        "version": "THACO_v39.0",
        "seed": seed,
        "counts": {
            "unseen_total": len(unseen_tasks),
            "unseen_code": sum(1 for t in unseen_tasks if t.domain == "CODE"),
            "unseen_math": sum(1 for t in unseen_tasks if t.domain == "MATH"),
            "anchor_total": len(anchor_tasks),
            "anchor_code": sum(1 for t in anchor_tasks if t.domain == "CODE"),
            "anchor_math": sum(1 for t in anchor_tasks if t.domain == "MATH"),
            "wake_total": len(wake_tasks),
            "wake_code": sum(1 for t in wake_tasks if t.domain == "CODE"),
            "wake_math": sum(1 for t in wake_tasks if t.domain == "MATH"),
        },
        "disjoint_overlap_count": overlap,
        "anchor_tasks": [_serialize_task(t) for t in anchor_tasks],
        "unseen_tasks": [_serialize_task(t) for t in unseen_tasks],
    }

    frozen_path = os.path.join(results_dir, "eval_frozen_v390_100.json")
    raw_bytes = json.dumps(frozen_payload, indent=2, sort_keys=True).encode("utf-8")
    frozen_sha = hashlib.sha256(raw_bytes).hexdigest()
    with open(frozen_path, "wb") as f:
        f.write(raw_bytes)

    return BenchmarkSuite(
        wake_tasks=tuple(wake_tasks),
        anchor_tasks=tuple(anchor_tasks),
        unseen_tasks=tuple(unseen_tasks),
        disjoint_overlap_count=overlap,
        frozen_eval_path=frozen_path,
        frozen_eval_sha256=frozen_sha,
    )
