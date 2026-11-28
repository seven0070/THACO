"""Full Gen-0 -> Gen-1 -> Gen-2 Closed-Loop Autonomous RSI Engine."""

from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

from ..benchmark import BenchmarkSuite, generate_or_load_frozen_suite
from ..dsl import OP_TO_IDX, Program, compute_dsl_sha256
from ..neural import (
    DEFAULT_ASM_GPT_BIN,
    DEFAULT_V35_TRACES,
    AsmGptBridge,
    AsmGptTrainResult,
    PolicyNet,
    TrainingExample,
    build_training_corpus,
    extract_task_features,
    feature_bucket_signature,
)
from ..search import SearchBudget, synthesize_program
from ..tcb import (
    MerkleChain,
    PromotionGate,
    Task,
    compute_tcb_sha256,
    evaluate_program_on_task,
    make_task_view,
    verify_metamorphic_trace,
)

LOCKED_EVAL_BUDGET = SearchBudget(beam_width=6, max_depth=4, max_expansions=48)
WAKE_HARVEST_BUDGET = SearchBudget(beam_width=14, max_depth=4, max_expansions=220)


@dataclass
class EvalMetrics:
    total: int
    solved: int
    accuracy: float
    grid_solved: int
    grid_total: int
    seq_solved: int
    seq_total: int
    avg_ms_per_task: float
    avg_expansions: float
    solved_programs: Dict[str, str]
    solved_sources: Dict[str, str]


@dataclass
class HarvestedTrace:
    task_id: str
    domain: str
    is_anchor: bool
    program: Program
    feat_sig: str
    examples: List[TrainingExample]


def _extract_trace_examples(task: Task, prog: Program, is_anchor: bool) -> Tuple[str, List[TrainingExample]]:
    """Convert a verified (Task, Program) into step-by-step (state_t, goal) -> op_t examples."""
    init_states = tuple(inp for inp, _ in task.train_pairs)
    goal_states = tuple(out for _, out in task.train_pairs)
    init_feat = extract_task_features(task.domain, init_states, goal_states)
    feat_sig = feature_bucket_signature(task.domain, init_feat)

    # Trace intermediate states for each train pair
    pair_traces = [prog.trace_states(inp) for inp, _ in task.train_pairs]
    examples: List[TrainingExample] = []
    if all(tr is not None for tr in pair_traces):
        for step_idx, op in enumerate(prog.ops):
            cur_states = tuple(tr[step_idx] for tr in pair_traces)  # type: ignore[index]
            feat = extract_task_features(task.domain, cur_states, goal_states)
            examples.append(
                TrainingExample(
                    features=feat,
                    op_idx=OP_TO_IDX[op],
                    domain=task.domain,
                    is_anchor=is_anchor,
                )
            )
    return feat_sig, examples


def evaluate_split(
    tasks: Sequence[Task],
    policy: PolicyNet,
    budget: SearchBudget,
    asm_gpt: Optional[AsmGptBridge] = None,
    allow_heldout: bool = False,
    seed: int = 370,
) -> EvalMetrics:
    solved_programs: Dict[str, str] = {}
    solved_sources: Dict[str, str] = {}
    grid_total = sum(1 for t in tasks if t.domain == "GRID")
    seq_total = sum(1 for t in tasks if t.domain == "SEQ")
    grid_solved = 0
    seq_solved = 0
    total_ms = 0.0
    total_exp = 0

    for idx, task in enumerate(tasks):
        view = make_task_view(task, allow_heldout=allow_heldout)
        res = synthesize_program(view, policy, budget, asm_gpt=asm_gpt, seed=seed + idx)
        total_ms += res.elapsed_ms
        total_exp += res.expansions
        if res.solved and res.program is not None:
            _, test_ok = evaluate_program_on_task(res.program, task)
            if test_ok:
                solved_programs[task.task_id] = res.program.to_str()
                solved_sources[task.task_id] = res.source
                if task.domain == "GRID":
                    grid_solved += 1
                else:
                    seq_solved += 1

    n = len(tasks)
    solved_count = len(solved_programs)
    return EvalMetrics(
        total=n,
        solved=solved_count,
        accuracy=solved_count / max(1, n),
        grid_solved=grid_solved,
        grid_total=grid_total,
        seq_solved=seq_solved,
        seq_total=seq_total,
        avg_ms_per_task=total_ms / max(1, n),
        avg_expansions=total_exp / max(1, n),
        solved_programs=solved_programs,
        solved_sources=solved_sources,
    )


def harvest_verified_traces(
    wake_tasks: Sequence[Task],
    anchor_tasks: Sequence[Task],
    policy: PolicyNet,
    budget: SearchBudget,
    asm_gpt: Optional[AsmGptBridge] = None,
    seed: int = 370,
) -> Tuple[List[HarvestedTrace], int]:
    """Autonomously harvest verified Wake + Anchor traces gated by Stage 6 Metamorphic Oracle.

    STRICT: Uses `allow_heldout=False` so REAL_HELDOUT tasks can NEVER enter harvesting.
    """
    harvested: List[HarvestedTrace] = []
    metamorphic_rejected = 0

    all_harvest_tasks: List[Tuple[Task, bool]] = [(t, True) for t in anchor_tasks] + [
        (t, False) for t in wake_tasks
    ]
    for idx, (task, is_anchor) in enumerate(all_harvest_tasks):
        view = make_task_view(task, allow_heldout=False)
        res = synthesize_program(view, policy, budget, asm_gpt=asm_gpt, seed=seed + idx)
        if not res.solved or res.program is None:
            continue
        verdict = verify_metamorphic_trace(res.program, task, seed=seed + idx)
        if not verdict.passed:
            metamorphic_rejected += 1
            continue
        feat_sig, examples = _extract_trace_examples(task, res.program, is_anchor=is_anchor)
        if examples:
            harvested.append(
                HarvestedTrace(
                    task_id=task.task_id,
                    domain=task.domain,
                    is_anchor=is_anchor,
                    program=res.program,
                    feat_sig=feat_sig,
                    examples=examples,
                )
            )
    return harvested, metamorphic_rejected


def run_rsi_loop(
    base_dir: str,
    asm_gpt_bin: str = DEFAULT_ASM_GPT_BIN,
    v35_traces_path: str = DEFAULT_V35_TRACES,
    seed: int = 370,
    asm_steps_gen1: int = 120,
    asm_steps_gen2: int = 100,
    policy_epochs: int = 90,
) -> Dict[str, Any]:
    """Run full Gen-0 -> Gen-1 -> Gen-2 closed-loop Autonomous RSI Engine."""
    t_start = time.perf_counter()
    results_dir = os.path.join(base_dir, "results")
    ckpt_dir = os.path.join(base_dir, "checkpoints")
    os.makedirs(results_dir, exist_ok=True)
    os.makedirs(ckpt_dir, exist_ok=True)

    # Stage 1: Pin TCB + DSL + Frozen Disjoint Benchmark
    tcb_sha = compute_tcb_sha256()
    dsl_sha = compute_dsl_sha256()
    frozen_path = os.path.join(results_dir, "eval_frozen_120.json")
    suite: BenchmarkSuite = generate_or_load_frozen_suite(frozen_path, seed=370001)

    merkle = MerkleChain(tcb_sha256=tcb_sha, dsl_sha256=dsl_sha)
    promo_gate = PromotionGate(max_forgetting=0.01)
    asm_gpt = AsmGptBridge(bin_path=asm_gpt_bin, layers=2, dim=64, heads=4, hidden=128, batch=8, seq=64, threads=2)

    # =========================================================================
    # GEN-0: Untrained PolicyNet, no asm-gpt
    # =========================================================================
    policy = PolicyNet(seed=seed)
    gen0_policy_path = os.path.join(ckpt_dir, "policy_gen0.npz")
    gen0_policy_sha = policy.save_checkpoint(gen0_policy_path)

    gen0_unseen = evaluate_split(
        suite.unseen_tasks, policy, LOCKED_EVAL_BUDGET, asm_gpt=None, allow_heldout=True, seed=seed
    )
    gen0_anchor = evaluate_split(
        suite.anchor_tasks, policy, LOCKED_EVAL_BUDGET, asm_gpt=None, allow_heldout=False, seed=seed + 500
    )
    merkle.append(
        generation=0,
        policy_ckpt_sha256=gen0_policy_sha,
        asm_gpt_ckpt_sha256="NONE_GEN0",
        unseen_acc=gen0_unseen.accuracy,
        anchor_retention=gen0_anchor.accuracy,
        promoted=True,
    )

    # Harvest Gen-0 Wake + Anchor traces (Stage 6 Metamorphic-Gated)
    gen0_traces, gen0_meta_rej = harvest_verified_traces(
        suite.wake_tasks, suite.anchor_tasks, policy, WAKE_HARVEST_BUDGET, asm_gpt=None, seed=seed + 1000
    )
    gen0_anchor_examples = [ex for tr in gen0_traces if tr.is_anchor for ex in tr.examples]
    gen0_all_examples = [ex for tr in gen0_traces for ex in tr.examples]
    gen0_gpt_records = [(tr.domain, tr.feat_sig, tr.program.to_compact()) for tr in gen0_traces]

    # =========================================================================
    # GEN-1: Train PolicyNet + asm-gpt-train (gen1.gptckpt) on Gen-0 verified traces
    # =========================================================================
    prev_weights = policy.clone_weights()
    prev_anchor_solved = list(gen0_anchor.solved_programs.keys())
    prev_unseen_acc = gen0_unseen.accuracy

    gen1_train_stats = policy.train_supervised(
        new_examples=gen0_all_examples,
        anchor_replay=gen0_anchor_examples,
        epochs=policy_epochs,
        batch_size=32,
        lr=0.01,
        weight_decay=1e-3,
        ewc_lambda=0.0,
        seed=seed + 1,
    )
    gen1_policy_path = os.path.join(ckpt_dir, "policy_gen1.npz")
    gen1_policy_sha = policy.save_checkpoint(gen1_policy_path)

    gen1_corpus_path = os.path.join(ckpt_dir, "corpus_gen1.txt")
    build_training_corpus(
        corpus_path=gen1_corpus_path,
        verified_records=gen0_gpt_records,
        replay_records=(),
        v35_traces_path=v35_traces_path,
    )
    gen1_gpt_path = os.path.join(ckpt_dir, "gen1.gptckpt")
    gen1_gpt_res: AsmGptTrainResult = asm_gpt.train(
        corpus_path=gen1_corpus_path,
        save_ckpt=gen1_gpt_path,
        steps=asm_steps_gen1,
        lr=0.004,
        load_ckpt=None,
        seed=seed + 1,
    )

    gen1_unseen = evaluate_split(
        suite.unseen_tasks, policy, LOCKED_EVAL_BUDGET, asm_gpt=asm_gpt, allow_heldout=True, seed=seed
    )
    gen1_anchor = evaluate_split(
        suite.anchor_tasks, policy, LOCKED_EVAL_BUDGET, asm_gpt=asm_gpt, allow_heldout=False, seed=seed + 500
    )
    gen1_promo = promo_gate.evaluate(
        prev_unseen_acc=prev_unseen_acc,
        new_unseen_acc=gen1_unseen.accuracy,
        prev_anchor_solved=prev_anchor_solved,
        new_anchor_solved=list(gen1_anchor.solved_programs.keys()),
        total_anchor_tasks=len(suite.anchor_tasks),
    )
    if not gen1_promo.promoted:
        policy.load_weights_dict(prev_weights)
    else:
        prev_unseen_acc = gen1_unseen.accuracy
        prev_anchor_solved = list(gen1_anchor.solved_programs.keys())
        prev_weights = policy.clone_weights()

    merkle.append(
        generation=1,
        policy_ckpt_sha256=gen1_policy_sha,
        asm_gpt_ckpt_sha256=gen1_gpt_res.ckpt_sha256,
        unseen_acc=gen1_unseen.accuracy,
        anchor_retention=1.0 - gen1_promo.anchor_forgetting,
        promoted=gen1_promo.promoted,
    )

    # Compute Diagonal Fisher EWC anchor on Gen-1 verified anchor traces before Gen-2
    gen1_traces, gen1_meta_rej = harvest_verified_traces(
        suite.wake_tasks, suite.anchor_tasks, policy, WAKE_HARVEST_BUDGET, asm_gpt=asm_gpt, seed=seed + 2000
    )
    gen1_anchor_examples = [ex for tr in gen1_traces if tr.is_anchor for ex in tr.examples]
    gen1_new_examples = [ex for tr in gen1_traces if not tr.is_anchor for ex in tr.examples]
    policy.compute_diagonal_fisher(gen1_anchor_examples)

    # =========================================================================
    # GEN-2: Continual EWC + Replay PolicyNet & Continual --load gen1.gptckpt -> gen2.gptckpt
    # =========================================================================
    gen2_train_stats = policy.train_supervised(
        new_examples=gen1_new_examples,
        anchor_replay=gen1_anchor_examples,
        epochs=policy_epochs,
        batch_size=32,
        lr=0.004,
        weight_decay=1e-3,
        ewc_lambda=25.0,
        seed=seed + 2,
    )
    gen2_policy_path = os.path.join(ckpt_dir, "policy_gen2.npz")
    gen2_policy_sha = policy.save_checkpoint(gen2_policy_path)

    gen1_gpt_records = [(tr.domain, tr.feat_sig, tr.program.to_compact()) for tr in gen1_traces]
    # 40% replay of Gen-0 verified records mixed with Gen-1 deeper verified records
    replay_n = max(1, int(0.4 * len(gen0_gpt_records)))
    gen2_corpus_path = os.path.join(ckpt_dir, "corpus_gen2.txt")
    build_training_corpus(
        corpus_path=gen2_corpus_path,
        verified_records=gen1_gpt_records,
        replay_records=gen0_gpt_records[:replay_n],
        v35_traces_path=v35_traces_path,
    )
    gen2_gpt_path = os.path.join(ckpt_dir, "gen2.gptckpt")
    gen2_gpt_res: AsmGptTrainResult = asm_gpt.train(
        corpus_path=gen2_corpus_path,
        save_ckpt=gen2_gpt_path,
        steps=asm_steps_gen2,
        lr=0.0025,
        load_ckpt=gen1_gpt_path,  # Continual training from gen1.gptckpt!
        seed=seed + 2,
    )

    gen2_unseen = evaluate_split(
        suite.unseen_tasks, policy, LOCKED_EVAL_BUDGET, asm_gpt=asm_gpt, allow_heldout=True, seed=seed
    )
    gen2_anchor = evaluate_split(
        suite.anchor_tasks, policy, LOCKED_EVAL_BUDGET, asm_gpt=asm_gpt, allow_heldout=False, seed=seed + 500
    )
    gen2_promo = promo_gate.evaluate(
        prev_unseen_acc=prev_unseen_acc,
        new_unseen_acc=gen2_unseen.accuracy,
        prev_anchor_solved=prev_anchor_solved,
        new_anchor_solved=list(gen2_anchor.solved_programs.keys()),
        total_anchor_tasks=len(suite.anchor_tasks),
    )
    if not gen2_promo.promoted:
        policy.load_weights_dict(prev_weights)

    merkle.append(
        generation=2,
        policy_ckpt_sha256=gen2_policy_sha,
        asm_gpt_ckpt_sha256=gen2_gpt_res.ckpt_sha256,
        unseen_acc=gen2_unseen.accuracy,
        anchor_retention=1.0 - gen2_promo.anchor_forgetting,
        promoted=gen2_promo.promoted,
    )
    merkle_verified = merkle.boot_verify()

    # Collect concrete unseen task proofs: failed by Gen-0, solved by Gen-1/Gen-2, metamorphic verified
    task_by_id = {t.task_id: t for t in suite.unseen_tasks}
    newly_solved_proofs: List[Dict[str, Any]] = []
    for tid, prog_str in gen2_unseen.solved_programs.items():
        if tid not in gen0_unseen.solved_programs:
            task = task_by_id[tid]
            prog = Program.parse(task.domain, prog_str)
            verdict = verify_metamorphic_trace(prog, task, seed=seed) if prog else None
            newly_solved_proofs.append(
                {
                    "task_id": tid,
                    "domain": task.domain,
                    "solved_in_gen1": tid in gen1_unseen.solved_programs,
                    "solved_in_gen2": True,
                    "synthesized_program": prog_str,
                    "source": gen2_unseen.solved_sources.get(tid, "unknown"),
                    "metamorphic_passed": verdict.passed if verdict else False,
                    "metamorphic_reason": verdict.reason if verdict else "parse_error",
                }
            )
            if len(newly_solved_proofs) >= 8:
                break

    def _fmt_eval(m: EvalMetrics) -> Dict[str, Any]:
        return {
            "solved": m.solved,
            "total": m.total,
            "accuracy_pct": round(m.accuracy * 100.0, 2),
            "grid_solved": m.grid_solved,
            "grid_total": m.grid_total,
            "grid_accuracy_pct": round((m.grid_solved / max(1, m.grid_total)) * 100.0, 2),
            "seq_solved": m.seq_solved,
            "seq_total": m.seq_total,
            "seq_accuracy_pct": round((m.seq_solved / max(1, m.seq_total)) * 100.0, 2),
            "avg_ms_per_task": round(m.avg_ms_per_task, 3),
            "avg_expansions": round(m.avg_expansions, 2),
        }

    max_forgetting_pct = round(max(gen1_promo.anchor_forgetting, gen2_promo.anchor_forgetting) * 100.0, 3)

    report: Dict[str, Any] = {
        "engine": "THACO v37.0 Autonomous RSI Engine",
        "elapsed_total_sec": round(time.perf_counter() - t_start, 2),
        "integrity_receipts": {
            "eval_frozen_120_sha256": suite.eval_frozen_sha256,
            "dsl_sha256": dsl_sha,
            "tcb_sha256": tcb_sha,
            "disjoint_overlap_count": suite.disjoint_overlap_count,
            "merkle_boot_verified": merkle_verified,
            "locked_eval_budget": {
                "beam_width": LOCKED_EVAL_BUDGET.beam_width,
                "max_depth": LOCKED_EVAL_BUDGET.max_depth,
                "max_expansions": LOCKED_EVAL_BUDGET.max_expansions,
            },
        },
        "generations": {
            "gen0": {
                "policy_ckpt_sha256": gen0_policy_sha,
                "asm_gpt_ckpt_sha256": "NONE_GEN0",
                "asm_gpt_val_loss": None,
                "unseen": _fmt_eval(gen0_unseen),
                "anchor": _fmt_eval(gen0_anchor),
                "wake_anchor_harvested_traces": len(gen0_traces),
                "metamorphic_rejected": gen0_meta_rej,
            },
            "gen1": {
                "policy_ckpt_sha256": gen1_policy_sha,
                "policy_train": gen1_train_stats,
                "asm_gpt_ckpt_sha256": gen1_gpt_res.ckpt_sha256,
                "asm_gpt_init_val_loss": gen1_gpt_res.init_val_loss,
                "asm_gpt_val_loss": gen1_gpt_res.final_val_loss,
                "asm_gpt_tok_per_sec": gen1_gpt_res.train_tok_per_sec,
                "asm_gpt_elapsed_sec": gen1_gpt_res.elapsed_sec,
                "unseen": _fmt_eval(gen1_unseen),
                "anchor": _fmt_eval(gen1_anchor),
                "anchor_retention_pct": round((1.0 - gen1_promo.anchor_forgetting) * 100.0, 2),
                "anchor_forgetting_pct": round(gen1_promo.anchor_forgetting * 100.0, 2),
                "promoted": gen1_promo.promoted,
                "promotion_reason": gen1_promo.reason,
                "wake_anchor_harvested_traces": len(gen1_traces),
                "metamorphic_rejected": gen1_meta_rej,
            },
            "gen2": {
                "policy_ckpt_sha256": gen2_policy_sha,
                "policy_train_ewc": gen2_train_stats,
                "asm_gpt_ckpt_sha256": gen2_gpt_res.ckpt_sha256,
                "asm_gpt_resumed_from": gen2_gpt_res.resumed_from,
                "asm_gpt_init_val_loss": gen2_gpt_res.init_val_loss,
                "asm_gpt_val_loss": gen2_gpt_res.final_val_loss,
                "asm_gpt_tok_per_sec": gen2_gpt_res.train_tok_per_sec,
                "asm_gpt_elapsed_sec": gen2_gpt_res.elapsed_sec,
                "unseen": _fmt_eval(gen2_unseen),
                "anchor": _fmt_eval(gen2_anchor),
                "anchor_retention_pct": round((1.0 - gen2_promo.anchor_forgetting) * 100.0, 2),
                "anchor_forgetting_pct": round(gen2_promo.anchor_forgetting * 100.0, 2),
                "promoted": gen2_promo.promoted,
                "promotion_reason": gen2_promo.reason,
            },
        },
        "summary": {
            "unseen_acc_gen0_pct": round(gen0_unseen.accuracy * 100.0, 2),
            "unseen_acc_gen1_pct": round(gen1_unseen.accuracy * 100.0, 2),
            "unseen_acc_gen2_pct": round(gen2_unseen.accuracy * 100.0, 2),
            "total_unseen_lift_pct": round((gen2_unseen.accuracy - gen0_unseen.accuracy) * 100.0, 2),
            "max_anchor_forgetting_pct": max_forgetting_pct,
            "distinct_policy_ckpts": len({gen0_policy_sha, gen1_policy_sha, gen2_policy_sha}),
            "distinct_asm_gpt_ckpts": len({gen1_gpt_res.ckpt_sha256, gen2_gpt_res.ckpt_sha256}),
        },
        "newly_solved_unseen_proofs": newly_solved_proofs,
        "merkle_chain": merkle.to_list(),
    }

    report_path = os.path.join(results_dir, "v370_rsi_report.json")
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    return report
