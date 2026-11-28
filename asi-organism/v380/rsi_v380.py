"""THACO v38.0 Closed-Loop Wake-Sleep Macro Library Learning & Continual RSI Engine.

Pipeline:
  - Gen-0: Frozen 20 atomic primitives, untrained PolicyNet, no asm-gpt.
  - Gen-1: Trained PolicyNet + asm-gpt-train on verified atomic Wake/Anchor traces.
  - Sleep: Stitch/DreamCoder-style MDL macro discovery (`library_learner.py`) over
           verified Wake/Anchor traces -> Tier-1 MacroLibrary v1 (`macro_0`, `macro_1`, ...).
  - Gen-2: Action-space expansion with discovered macros + Diagonal Fisher EWC + Replay
           on PolicyNet + continual `--load gen1.gptckpt -> --save gen2.gptckpt` on
           macro-compressed traces under the IDENTICAL locked expansion budget.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from v370.dsl import (
    ALL_OPS,
    Program,
    Value,
    compute_dsl_sha256,
)
from v370.dsl.program import MAX_PROGRAM_DEPTH
from v370.neural import (
    DEFAULT_ASM_GPT_BIN,
    DEFAULT_V35_TRACES,
    FEATURE_DIM,
    AsmGptBridge,
    AsmGptTrainResult,
    build_training_corpus,
    extract_task_features,
    feature_bucket_signature,
)
from v370.search import SearchBudget
from v370.tcb import (
    MerkleChain,
    PromotionGate,
    Task,
    TaskView,
    compute_tcb_sha256,
    evaluate_program_on_task,
    make_task_view,
    verify_metamorphic_trace,
)

from .library_learner import MacroLibrary, discover_macro_library
from .unseen_deep_suite import DeepBenchmarkSuite, generate_or_load_deep_suite

HIDDEN_DIM = 64

# Identical locked evaluation budget across Gen-0, Gen-1, and Gen-2
LOCKED_EVAL_BUDGET = SearchBudget(beam_width=6, max_depth=5, max_expansions=48)
WAKE_HARVEST_BUDGET = SearchBudget(beam_width=10, max_depth=5, max_expansions=120)


# =============================================================================
# Expandable Macro-Aware PolicyNet with Diagonal Fisher EWC
# =============================================================================

@dataclass
class MacroTrainingExample:
    features: np.ndarray  # shape (32,), float32
    action_idx: int
    domain: str
    is_anchor: bool = False


class MacroPolicyNet:
    """2-layer FP32 Policy MLP (32 -> 64 -> |A|) supporting dynamic Tier-1 macro expansion & EWC."""

    def __init__(self, library: Optional[MacroLibrary] = None, seed: int = 380) -> None:
        self.library = library if library is not None else MacroLibrary.empty(version=0)
        self.actions: Tuple[str, ...] = self.library.all_actions()
        self.action_to_idx: Dict[str, int] = self.library.action_to_idx()
        num_actions = len(self.actions)

        rng = np.random.default_rng(seed)
        self.W1 = (rng.standard_normal((FEATURE_DIM, HIDDEN_DIM)) * np.sqrt(2.0 / FEATURE_DIM)).astype(np.float32)
        self.b1 = np.zeros(HIDDEN_DIM, dtype=np.float32)
        self.W2 = (rng.standard_normal((HIDDEN_DIM, num_actions)) * np.sqrt(1.0 / HIDDEN_DIM)).astype(np.float32)
        self.b2 = np.zeros(num_actions, dtype=np.float32)

        self._reset_optimizer()
        self.ewc_anchor: Optional[Dict[str, np.ndarray]] = None
        self.ewc_fisher: Optional[Dict[str, np.ndarray]] = None

    def _reset_optimizer(self) -> None:
        self.step_count = 0
        self.m = {k: np.zeros_like(v) for k, v in self.params().items()}
        self.v = {k: np.zeros_like(v) for k, v in self.params().items()}

    def params(self) -> Dict[str, np.ndarray]:
        return {"W1": self.W1, "b1": self.b1, "W2": self.W2, "b2": self.b2}

    def clone_weights(self) -> Dict[str, np.ndarray]:
        return {k: v.copy() for k, v in self.params().items()}

    def load_weights_dict(self, weights: Dict[str, np.ndarray]) -> None:
        self.W1 = weights["W1"].astype(np.float32).copy()
        self.b1 = weights["b1"].astype(np.float32).copy()
        self.W2 = weights["W2"].astype(np.float32).copy()
        self.b2 = weights["b2"].astype(np.float32).copy()

    def expand_for_library(self, new_library: MacroLibrary, seed: int = 380) -> None:
        """Expand output head from atomic ops to atomic ops + discovered Tier-1 macros.

        Preserves existing hidden + atomic output weights and pads EWC anchor/Fisher
        with zeros for new macro columns so atomic anchor skills remain protected.
        """
        old_n = len(self.actions)
        new_actions = new_library.all_actions()
        if new_actions[:old_n] != self.actions:
            raise ValueError("New library must preserve existing action prefix order")
        added = len(new_actions) - old_n
        self.library = new_library
        self.actions = new_actions
        self.action_to_idx = new_library.action_to_idx()

        if added == 0:
            return

        rng = np.random.default_rng(seed)
        new_W2_cols = (rng.standard_normal((HIDDEN_DIM, added)) * np.sqrt(1.0 / HIDDEN_DIM) * 0.1).astype(np.float32)
        new_b2_cols = np.zeros(added, dtype=np.float32)

        self.W2 = np.concatenate([self.W2, new_W2_cols], axis=1)
        self.b2 = np.concatenate([self.b2, new_b2_cols], axis=0)

        if self.ewc_anchor is not None and self.ewc_fisher is not None:
            self.ewc_anchor["W2"] = np.concatenate([self.ewc_anchor["W2"], new_W2_cols.copy()], axis=1)
            self.ewc_anchor["b2"] = np.concatenate([self.ewc_anchor["b2"], new_b2_cols.copy()], axis=0)
            self.ewc_fisher["W2"] = np.concatenate(
                [self.ewc_fisher["W2"], np.zeros((HIDDEN_DIM, added), dtype=np.float32)], axis=1
            )
            self.ewc_fisher["b2"] = np.concatenate(
                [self.ewc_fisher["b2"], np.zeros(added, dtype=np.float32)], axis=0
            )
        self._reset_optimizer()

    def forward_logits(self, x: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        z1 = x @ self.W1 + self.b1
        h1 = np.maximum(z1, 0.0)
        logits = h1 @ self.W2 + self.b2
        return z1, h1, logits

    def _domain_mask(self, domain: str) -> np.ndarray:
        mask = np.full(len(self.actions), -1e9, dtype=np.float32)
        for act in self.library.actions_for_domain(domain):
            mask[self.action_to_idx[act]] = 0.0
        return mask

    def predict_log_probs(self, feat: np.ndarray, domain: str) -> np.ndarray:
        x = feat.reshape(1, -1).astype(np.float32)
        _, _, logits = self.forward_logits(x)
        masked = logits[0] + self._domain_mask(domain)
        m = float(np.max(masked))
        ex = np.exp(masked - m)
        log_probs = (masked - m) - np.log(np.sum(ex) + 1e-12)
        return log_probs.astype(np.float32)

    def compute_diagonal_fisher(self, anchor_examples: Sequence[MacroTrainingExample]) -> Dict[str, np.ndarray]:
        fisher = {k: np.zeros_like(v) for k, v in self.params().items()}
        if not anchor_examples:
            return fisher
        for ex in anchor_examples:
            x = ex.features.reshape(1, -1).astype(np.float32)
            z1, h1, logits = self.forward_logits(x)
            masked = logits[0] + self._domain_mask(ex.domain)
            m = float(np.max(masked))
            probs = np.exp(masked - m)
            probs /= np.sum(probs) + 1e-12

            for act in self.library.actions_for_domain(ex.domain):
                cls_idx = self.action_to_idx[act]
                p_c = float(probs[cls_idx])
                if p_c < 1e-4:
                    continue
                dlogits = probs.copy()
                dlogits[cls_idx] -= 1.0
                dlogits = dlogits.reshape(1, -1)

                gW2 = h1.T @ dlogits
                gb2 = dlogits[0]
                dh1 = dlogits @ self.W2.T
                dz1 = dh1 * (z1 > 0.0).astype(np.float32)
                gW1 = x.T @ dz1
                gb1 = dz1[0]

                fisher["W1"] += p_c * (gW1 * gW1)
                fisher["b1"] += p_c * (gb1 * gb1)
                fisher["W2"] += p_c * (gW2 * gW2)
                fisher["b2"] += p_c * (gb2 * gb2)

        n = float(len(anchor_examples))
        for k in fisher:
            fisher[k] /= n
        self.ewc_anchor = self.clone_weights()
        self.ewc_fisher = fisher
        return fisher

    def train_supervised(
        self,
        new_examples: Sequence[MacroTrainingExample],
        anchor_replay: Sequence[MacroTrainingExample] = (),
        epochs: int = 80,
        batch_size: int = 32,
        lr: float = 0.008,
        weight_decay: float = 1e-3,
        ewc_lambda: float = 0.0,
        seed: int = 380,
    ) -> Dict[str, float]:
        rng = np.random.default_rng(seed)
        self._reset_optimizer()

        if not new_examples and not anchor_replay:
            return {"final_loss": 0.0, "ewc_penalty": 0.0, "num_examples": 0, "num_actions": len(self.actions)}

        pool: List[MacroTrainingExample] = list(new_examples)
        if anchor_replay:
            pool.extend(anchor_replay)
            extra = len(new_examples) - len(anchor_replay)
            if extra > 0:
                rep_idx = rng.integers(0, len(anchor_replay), size=extra)
                pool.extend(anchor_replay[i] for i in rep_idx)

        X_all = np.stack([e.features for e in pool], axis=0).astype(np.float32)
        y_all = np.asarray([e.action_idx for e in pool], dtype=np.int64)
        masks_all = np.stack([self._domain_mask(e.domain) for e in pool], axis=0).astype(np.float32)

        n = len(pool)
        beta1, beta2, eps = 0.9, 0.999, 1e-8
        final_ce = 0.0
        final_ewc = 0.0

        for _epoch in range(epochs):
            perm = rng.permutation(n)
            epoch_ce = 0.0
            batches = 0
            for start in range(0, n, batch_size):
                idx = perm[start : start + batch_size]
                xb = X_all[idx]
                yb = y_all[idx]
                mb = masks_all[idx]
                bs = len(idx)

                z1, h1, logits = self.forward_logits(xb)
                masked = logits + mb
                max_l = np.max(masked, axis=1, keepdims=True)
                exp_l = np.exp(masked - max_l)
                probs = exp_l / (np.sum(exp_l, axis=1, keepdims=True) + 1e-12)

                ce_loss = float(-np.mean(np.log(probs[np.arange(bs), yb] + 1e-12)))
                epoch_ce += ce_loss
                batches += 1

                dlogits = probs.copy()
                dlogits[np.arange(bs), yb] -= 1.0
                dlogits /= float(bs)

                grads = {
                    "W2": h1.T @ dlogits,
                    "b2": np.sum(dlogits, axis=0),
                }
                dh1 = dlogits @ self.W2.T
                dz1 = dh1 * (z1 > 0.0).astype(np.float32)
                grads["W1"] = xb.T @ dz1
                grads["b1"] = np.sum(dz1, axis=0)

                ewc_loss = 0.0
                if ewc_lambda > 0.0 and self.ewc_anchor is not None and self.ewc_fisher is not None:
                    for k, p in self.params().items():
                        diff = p - self.ewc_anchor[k]
                        f_diag = self.ewc_fisher[k]
                        grads[k] = grads[k] + (ewc_lambda * f_diag * diff)
                        ewc_loss += float(0.5 * ewc_lambda * np.sum(f_diag * diff * diff))
                final_ewc = ewc_loss

                self.step_count += 1
                bc1 = 1.0 - beta1 ** self.step_count
                bc2 = 1.0 - beta2 ** self.step_count
                for k, p in self.params().items():
                    g = grads[k]
                    self.m[k] = beta1 * self.m[k] + (1.0 - beta1) * g
                    self.v[k] = beta2 * self.v[k] + (1.0 - beta2) * (g * g)
                    m_hat = self.m[k] / bc1
                    v_hat = self.v[k] / bc2
                    if k.startswith("W"):
                        p *= 1.0 - lr * weight_decay
                    p -= lr * m_hat / (np.sqrt(v_hat) + eps)

            final_ce = epoch_ce / max(1, batches)

        return {
            "final_loss": round(final_ce, 6),
            "ewc_penalty": round(final_ewc, 6),
            "num_examples": n,
            "num_actions": len(self.actions),
        }

    def save_checkpoint(self, path: str) -> str:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        np.savez(path, W1=self.W1, b1=self.b1, W2=self.W2, b2=self.b2)
        with open(path, "rb") as f:
            return hashlib.sha256(f.read()).hexdigest()


# =============================================================================
# Macro-Aware AsmGptBridge Sampling
# =============================================================================

class MacroAsmGptBridge(AsmGptBridge):
    """Extends AsmGptBridge to parse macro-compressed program proposals (`macro_0|...`)."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._macro_sample_cache: Dict[Tuple[str, str, str, str], List[Tuple[str, ...]]] = {}

    def sample_macro_candidates(
        self,
        domain: str,
        feat_sig: str,
        library: MacroLibrary,
        max_candidates: int = 3,
        seed: int = 380,
    ) -> List[Tuple[str, ...]]:
        if not self.active_ckpt or not os.path.exists(self.active_ckpt):
            return []
        cache_key = (self.active_ckpt, domain, feat_sig, library.library_sha256)
        if cache_key in self._macro_sample_cache:
            return list(self._macro_sample_cache[cache_key][:max_candidates])

        prompt = f"DOM:{domain} SIG:{feat_sig} PROG:"
        det_seed = (seed & 0xFFFF) ^ (int(hashlib.sha256(f"{domain}:{feat_sig}".encode()).hexdigest()[:8], 16) & 0xFFFF)
        cmd = [
            self.bin_path,
            "--load",
            self.active_ckpt,
            "--sample-only",
            "--prompt",
            prompt,
            "--sample-tokens",
            "110",
            "--temp",
            "0.4",
            "--topp",
            "0.90",
            "--seed",
            str(det_seed),
            "-t",
            "1",
        ]
        try:
            proc = subprocess.run(cmd, capture_output=True, text=True, check=False, timeout=5)
            raw = proc.stdout
        except subprocess.TimeoutExpired:
            raw = ""

        seen = set()
        candidates: List[Tuple[str, ...]] = []
        for match in re.finditer(r"PROG:([a-z0-9_|]+)", raw):
            act_seq = library.parse_action_sequence(domain, match.group(1), max_atomic_depth=MAX_PROGRAM_DEPTH)
            if act_seq is not None and act_seq not in seen:
                seen.add(act_seq)
                candidates.append(act_seq)
                if len(candidates) >= max_candidates:
                    break

        self._macro_sample_cache[cache_key] = candidates
        return list(candidates)


# =============================================================================
# Macro-Aware Neural Beam Search Synthesizer (Locked Expansion Budget)
# =============================================================================

@dataclass(frozen=True)
class MacroSynthesisResult:
    solved: bool
    program: Optional[Program]  # Pure atomic Program for Tier-0 TCB verification
    action_ops: Tuple[str, ...]  # Possibly macro-compressed sequence
    used_macro: bool
    expansions: int
    elapsed_ms: float
    source: str  # "asm_gpt_prior", "neural_beam", or "none"


def _matches_train_pairs(prog: Program, task_view: TaskView) -> bool:
    for inp, expected in task_view.train_pairs:
        if prog.execute(inp) != expected:
            return False
    return True


def synthesize_with_macros(
    task_view: TaskView,
    policy: MacroPolicyNet,
    budget: SearchBudget,
    library: MacroLibrary,
    asm_gpt: Optional[MacroAsmGptBridge] = None,
    seed: int = 380,
) -> MacroSynthesisResult:
    """Synthesize a DSL Program using ONLY TaskView within a locked expansion budget."""
    t0 = time.perf_counter()
    domain = task_view.domain
    valid_actions = library.actions_for_domain(domain)
    act_to_idx = policy.action_to_idx
    init_states = tuple(inp for inp, _ in task_view.train_pairs)
    goal_states = tuple(out for _, out in task_view.train_pairs)

    expansions = 0
    visited_atomic = set()

    # 1. Optional asm-gpt-train prior proposals (counted strictly within max_expansions)
    asm_act_bonus: Dict[str, float] = {}
    if asm_gpt is not None and asm_gpt.active_ckpt is not None:
        init_feat = extract_task_features(domain, init_states, goal_states)
        feat_sig = feature_bucket_signature(domain, init_feat)
        prior_seqs = asm_gpt.sample_macro_candidates(
            domain=domain,
            feat_sig=feat_sig,
            library=library,
            max_candidates=2,
            seed=seed,
        )
        for act_seq in prior_seqs:
            if expansions >= budget.max_expansions:
                break
            atomic_ops = library.expand_to_atomic(domain, act_seq)
            if len(atomic_ops) > MAX_PROGRAM_DEPTH or atomic_ops in visited_atomic:
                continue
            visited_atomic.add(atomic_ops)
            expansions += 1
            for act in act_seq:
                asm_act_bonus[act] = asm_act_bonus.get(act, 0.0) + 0.35
            prog = Program(domain=domain, ops=atomic_ops)
            if _matches_train_pairs(prog, task_view):
                return MacroSynthesisResult(
                    solved=True,
                    program=prog,
                    action_ops=act_seq,
                    used_macro=any(library.is_macro(a) for a in act_seq),
                    expansions=expansions,
                    elapsed_ms=(time.perf_counter() - t0) * 1000.0,
                    source="asm_gpt_prior",
                )

    # 2. Neural-guided beam search over (atomic + Tier-1 macro) actions
    # Beam item: (score, action_prefix, atomic_prefix, current_states)
    beam: List[Tuple[float, Tuple[str, ...], Tuple[str, ...], Tuple[Value, ...]]] = [
        (0.0, (), (), init_states)
    ]

    for depth in range(1, budget.max_depth + 1):
        if not beam or expansions >= budget.max_expansions:
            break

        next_candidates: List[Tuple[float, Tuple[str, ...], Tuple[str, ...], Tuple[Value, ...]]] = []
        remaining = budget.max_expansions - expansions
        if depth == 1:
            per_node_k = min(len(valid_actions), max(budget.beam_width, remaining // 3))
        else:
            per_node_k = max(
                2,
                min(
                    len(valid_actions),
                    max(2, remaining // max(1, len(beam) * (budget.max_depth - depth + 1))),
                ),
            )

        for score, act_prefix, atomic_prefix, cur_states in beam:
            if expansions >= budget.max_expansions:
                break
            feat = extract_task_features(domain, cur_states, goal_states)
            log_probs = policy.predict_log_probs(feat, domain)

            ranked_actions = sorted(
                valid_actions,
                key=lambda a: float(log_probs[act_to_idx[a]]) + asm_act_bonus.get(a, 0.0),
                reverse=True,
            )

            tried_here = 0
            for act in ranked_actions:
                if tried_here >= per_node_k or expansions >= budget.max_expansions:
                    break
                act_atomic = library.expand_action(act, domain)
                new_atomic = atomic_prefix + act_atomic
                if len(new_atomic) > MAX_PROGRAM_DEPTH or new_atomic in visited_atomic:
                    continue
                visited_atomic.add(new_atomic)
                expansions += 1
                tried_here += 1

                new_states_list: List[Value] = []
                valid = True
                for s in cur_states:
                    try:
                        ns = library.apply_action(act, domain, s)
                        new_states_list.append(ns)
                    except Exception:
                        valid = False
                        break
                if not valid:
                    continue
                new_states = tuple(new_states_list)
                new_acts = act_prefix + (act,)

                if new_states == goal_states:
                    return MacroSynthesisResult(
                        solved=True,
                        program=Program(domain=domain, ops=new_atomic),
                        action_ops=new_acts,
                        used_macro=any(library.is_macro(a) for a in new_acts),
                        expansions=expansions,
                        elapsed_ms=(time.perf_counter() - t0) * 1000.0,
                        source="neural_beam",
                    )

                new_score = score + float(log_probs[act_to_idx[act]]) + asm_act_bonus.get(act, 0.0)
                next_candidates.append((new_score, new_acts, new_atomic, new_states))

        next_candidates.sort(key=lambda item: item[0], reverse=True)
        beam = next_candidates[: budget.beam_width]

    return MacroSynthesisResult(
        solved=False,
        program=None,
        action_ops=(),
        used_macro=False,
        expansions=expansions,
        elapsed_ms=(time.perf_counter() - t0) * 1000.0,
        source="none",
    )


# =============================================================================
# Evaluation, Harvesting & Trace Extraction
# =============================================================================

@dataclass
class DeepEvalMetrics:
    total: int
    solved: int
    accuracy: float
    grid_solved: int
    grid_total: int
    seq_solved: int
    seq_total: int
    macro_solved: int
    avg_ms_per_task: float
    avg_expansions: float
    avg_expansions_per_solved: float
    solved_programs: Dict[str, str]
    solved_action_ops: Dict[str, str]
    solved_sources: Dict[str, str]
    depth_breakdown: Dict[str, Dict[str, int]]


@dataclass
class HarvestedTrace:
    task_id: str
    domain: str
    is_anchor: bool
    program: Program
    feat_sig: str
    task: Task


def _extract_action_examples(
    task: Task,
    action_ops: Sequence[str],
    library: MacroLibrary,
    action_to_idx: Dict[str, int],
    is_anchor: bool,
) -> List[MacroTrainingExample]:
    """Trace intermediate states executing `action_ops` (atomic or macro) and emit step examples."""
    goal_states = tuple(out for _, out in task.train_pairs)
    cur_states = tuple(inp for inp, _ in task.train_pairs)
    examples: List[MacroTrainingExample] = []
    for act in action_ops:
        feat = extract_task_features(task.domain, cur_states, goal_states)
        examples.append(
            MacroTrainingExample(
                features=feat,
                action_idx=action_to_idx[act],
                domain=task.domain,
                is_anchor=is_anchor,
            )
        )
        next_states: List[Value] = []
        try:
            for s in cur_states:
                next_states.append(library.apply_action(act, task.domain, s))
        except Exception:
            return []
        cur_states = tuple(next_states)
    return examples


def evaluate_deep_split(
    tasks: Sequence[Task],
    policy: MacroPolicyNet,
    budget: SearchBudget,
    library: MacroLibrary,
    asm_gpt: Optional[MacroAsmGptBridge] = None,
    allow_heldout: bool = False,
    seed: int = 380,
) -> DeepEvalMetrics:
    solved_programs: Dict[str, str] = {}
    solved_action_ops: Dict[str, str] = {}
    solved_sources: Dict[str, str] = {}
    grid_total = sum(1 for t in tasks if t.domain == "GRID")
    seq_total = sum(1 for t in tasks if t.domain == "SEQ")
    grid_solved = 0
    seq_solved = 0
    macro_solved = 0
    total_ms = 0.0
    total_exp = 0
    solved_exp = 0
    depth_breakdown: Dict[str, Dict[str, int]] = {}

    for idx, task in enumerate(tasks):
        d_key = f"depth_{len(task.program_ops)}" if task.program_ops else "arc_unknown"
        if d_key not in depth_breakdown:
            depth_breakdown[d_key] = {"solved": 0, "total": 0}
        depth_breakdown[d_key]["total"] += 1

        view = make_task_view(task, allow_heldout=allow_heldout)
        res = synthesize_with_macros(view, policy, budget, library, asm_gpt=asm_gpt, seed=seed + idx)
        total_ms += res.elapsed_ms
        total_exp += res.expansions
        if res.solved and res.program is not None:
            _, test_ok = evaluate_program_on_task(res.program, task)
            if test_ok:
                solved_programs[task.task_id] = res.program.to_str()
                solved_action_ops[task.task_id] = " | ".join(res.action_ops)
                solved_sources[task.task_id] = res.source
                solved_exp += res.expansions
                depth_breakdown[d_key]["solved"] += 1
                if res.used_macro:
                    macro_solved += 1
                if task.domain == "GRID":
                    grid_solved += 1
                else:
                    seq_solved += 1

    n = len(tasks)
    solved_count = len(solved_programs)
    return DeepEvalMetrics(
        total=n,
        solved=solved_count,
        accuracy=solved_count / max(1, n),
        grid_solved=grid_solved,
        grid_total=grid_total,
        seq_solved=seq_solved,
        seq_total=seq_total,
        macro_solved=macro_solved,
        avg_ms_per_task=total_ms / max(1, n),
        avg_expansions=total_exp / max(1, n),
        avg_expansions_per_solved=solved_exp / max(1, solved_count) if solved_count > 0 else float(budget.max_expansions),
        solved_programs=solved_programs,
        solved_action_ops=solved_action_ops,
        solved_sources=solved_sources,
        depth_breakdown=dict(sorted(depth_breakdown.items())),
    )


def harvest_verified_traces(
    wake_tasks: Sequence[Task],
    anchor_tasks: Sequence[Task],
    policy: MacroPolicyNet,
    budget: SearchBudget,
    library: MacroLibrary,
    asm_gpt: Optional[MacroAsmGptBridge] = None,
    seed: int = 380,
) -> Tuple[List[HarvestedTrace], int]:
    """Autonomously harvest verified Wake + Anchor traces gated by Stage 6 Metamorphic Oracle.

    STRICT: `allow_heldout=False` guarantees REAL_HELDOUT tasks can NEVER enter harvesting.
    """
    harvested: List[HarvestedTrace] = []
    metamorphic_rejected = 0

    all_tasks: List[Tuple[Task, bool]] = [(t, True) for t in anchor_tasks] + [(t, False) for t in wake_tasks]
    for idx, (task, is_anchor) in enumerate(all_tasks):
        view = make_task_view(task, allow_heldout=False)
        res = synthesize_with_macros(view, policy, budget, library, asm_gpt=asm_gpt, seed=seed + idx)
        if not res.solved or res.program is None:
            continue
        verdict = verify_metamorphic_trace(res.program, task, seed=seed + idx)
        if not verdict.passed:
            metamorphic_rejected += 1
            continue
        init_states = tuple(inp for inp, _ in task.train_pairs)
        goal_states = tuple(out for _, out in task.train_pairs)
        feat_sig = feature_bucket_signature(task.domain, extract_task_features(task.domain, init_states, goal_states))
        harvested.append(
            HarvestedTrace(
                task_id=task.task_id,
                domain=task.domain,
                is_anchor=is_anchor,
                program=res.program,
                feat_sig=feat_sig,
                task=task,
            )
        )
    return harvested, metamorphic_rejected


# =============================================================================
# Full Gen-0 -> Gen-1 -> Sleep (MDL Macros) -> Gen-2 RSI Engine
# =============================================================================

def run_v380_rsi(
    base_dir: str,
    asm_gpt_bin: str = DEFAULT_ASM_GPT_BIN,
    v35_traces_path: str = DEFAULT_V35_TRACES,
    seed: int = 380,
    asm_steps_gen1: int = 80,
    asm_steps_gen2: int = 60,
    policy_epochs: int = 75,
    arc_dir: Optional[str] = None,
) -> Dict[str, Any]:
    """Run full THACO v38.0 Gen-0 -> Gen-1 -> Sleep MDL Macro Expansion -> Gen-2 RSI loop."""
    t_start = time.perf_counter()
    results_dir = os.path.join(base_dir, "results")
    ckpt_dir = os.path.join(base_dir, "checkpoints")
    os.makedirs(results_dir, exist_ok=True)
    os.makedirs(ckpt_dir, exist_ok=True)

    # Pin Tier-0 TCB + Frozen Atomic DSL + Frozen Deep 120 Benchmark
    tcb_sha = compute_tcb_sha256()
    dsl_sha = compute_dsl_sha256()
    frozen_path = os.path.join(results_dir, "eval_frozen_v380_120.json")
    suite: DeepBenchmarkSuite = generate_or_load_deep_suite(frozen_path, seed=380001, arc_dir=arc_dir)

    merkle = MerkleChain(tcb_sha256=tcb_sha, dsl_sha256=dsl_sha)
    promo_gate = PromotionGate(max_forgetting=0.01)
    asm_gpt = MacroAsmGptBridge(
        bin_path=asm_gpt_bin, layers=2, dim=64, heads=4, hidden=128, batch=8, seq=64, threads=1
    )

    empty_lib = MacroLibrary.empty(version=0)

    # =========================================================================
    # GEN-0: Frozen Atomic Primitives, Untrained PolicyNet, No asm-gpt
    # =========================================================================
    policy = MacroPolicyNet(library=empty_lib, seed=seed)
    gen0_policy_path = os.path.join(ckpt_dir, "policy_gen0.npz")
    gen0_policy_sha = policy.save_checkpoint(gen0_policy_path)

    gen0_unseen = evaluate_deep_split(
        suite.unseen_tasks, policy, LOCKED_EVAL_BUDGET, empty_lib, asm_gpt=None, allow_heldout=True, seed=seed
    )
    gen0_anchor = evaluate_deep_split(
        suite.anchor_tasks, policy, LOCKED_EVAL_BUDGET, empty_lib, asm_gpt=None, allow_heldout=False, seed=seed + 500
    )
    merkle.append(
        generation=0,
        policy_ckpt_sha256=gen0_policy_sha,
        asm_gpt_ckpt_sha256="NONE_GEN0",
        unseen_acc=gen0_unseen.accuracy,
        anchor_retention=gen0_anchor.accuracy,
        promoted=True,
    )

    gen0_traces, gen0_meta_rej = harvest_verified_traces(
        suite.wake_tasks, suite.anchor_tasks, policy, WAKE_HARVEST_BUDGET, empty_lib, asm_gpt=None, seed=seed + 1000
    )
    gen0_anchor_exs = [
        ex
        for tr in gen0_traces
        if tr.is_anchor
        for ex in _extract_action_examples(tr.task, tr.program.ops, empty_lib, policy.action_to_idx, True)
    ]
    gen0_all_exs = [
        ex
        for tr in gen0_traces
        for ex in _extract_action_examples(tr.task, tr.program.ops, empty_lib, policy.action_to_idx, tr.is_anchor)
    ]
    gen0_gpt_records = [(tr.domain, tr.feat_sig, tr.program.to_compact()) for tr in gen0_traces]

    # =========================================================================
    # GEN-1: Trained Atomic PolicyNet + asm-gpt-train (gen1.gptckpt)
    # =========================================================================
    prev_weights = policy.clone_weights()
    prev_anchor_solved = list(gen0_anchor.solved_programs.keys())
    prev_unseen_acc = gen0_unseen.accuracy

    gen1_train_stats = policy.train_supervised(
        new_examples=gen0_all_exs,
        anchor_replay=gen0_anchor_exs,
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

    gen1_unseen = evaluate_deep_split(
        suite.unseen_tasks, policy, LOCKED_EVAL_BUDGET, empty_lib, asm_gpt=asm_gpt, allow_heldout=True, seed=seed
    )
    gen1_anchor = evaluate_deep_split(
        suite.anchor_tasks, policy, LOCKED_EVAL_BUDGET, empty_lib, asm_gpt=asm_gpt, allow_heldout=False, seed=seed + 500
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

    # Harvest Gen-1 deeper verified Wake + Anchor traces before Sleep
    gen1_traces, gen1_meta_rej = harvest_verified_traces(
        suite.wake_tasks, suite.anchor_tasks, policy, WAKE_HARVEST_BUDGET, empty_lib, asm_gpt=asm_gpt, seed=seed + 2000
    )
    # Compute Diagonal Fisher EWC anchor on Gen-1 atomic anchor examples BEFORE expanding action space
    gen1_atomic_anchor_exs = [
        ex
        for tr in gen1_traces
        if tr.is_anchor
        for ex in _extract_action_examples(tr.task, tr.program.ops, empty_lib, policy.action_to_idx, True)
    ]
    policy.compute_diagonal_fisher(gen1_atomic_anchor_exs)

    # =========================================================================
    # SLEEP PHASE: Stitch/DreamCoder-style MDL Macro Library Discovery
    # =========================================================================
    # Merge verified Wake + Anchor traces by task_id (STRICTLY zero REAL_HELDOUT tasks!)
    trace_by_id: Dict[str, HarvestedTrace] = {}
    for tr in gen0_traces:
        trace_by_id[tr.task_id] = tr
    for tr in gen1_traces:
        trace_by_id[tr.task_id] = tr
    merged_wake_traces = list(trace_by_id.values())

    macro_lib: MacroLibrary = discover_macro_library(
        programs=[tr.program for tr in merged_wake_traces],
        max_macros_per_domain=6,
        min_occurrences=3,
        version=1,
    )
    macro_lib_path = os.path.join(results_dir, "macro_library_v1.json")
    macro_lib.save(macro_lib_path)

    # Verify atomic DSL immutability after Sleep
    assert compute_dsl_sha256() == dsl_sha, "Atomic DSL SHA-256 mutated during Sleep!"

    # =========================================================================
    # GEN-2: Wake-Sleep Library Expansion + EWC PolicyNet + Continual asm-gpt
    # =========================================================================
    policy.expand_for_library(macro_lib, seed=seed + 2)

    gen2_macro_wake_exs: List[MacroTrainingExample] = []
    gen2_anchor_replay_exs: List[MacroTrainingExample] = []
    gen2_gpt_records: List[Tuple[str, str, str]] = []

    for tr in merged_wake_traces:
        rewritten = macro_lib.rewrite_program(tr.domain, tr.program.ops)
        gen2_gpt_records.append((tr.domain, tr.feat_sig, "|".join(rewritten)))
        if tr.is_anchor:
            # Retain atomic anchor skills AND teach macro-compressed forms
            gen2_anchor_replay_exs.extend(
                _extract_action_examples(tr.task, tr.program.ops, macro_lib, policy.action_to_idx, True)
            )
            if rewritten != tr.program.ops:
                gen2_anchor_replay_exs.extend(
                    _extract_action_examples(tr.task, rewritten, macro_lib, policy.action_to_idx, True)
                )
        else:
            gen2_macro_wake_exs.extend(
                _extract_action_examples(tr.task, rewritten, macro_lib, policy.action_to_idx, False)
            )
            # Also include atomic steps if no macro matched so atomic policy stays sharp
            if rewritten == tr.program.ops:
                continue

    gen2_train_stats = policy.train_supervised(
        new_examples=gen2_macro_wake_exs,
        anchor_replay=gen2_anchor_replay_exs,
        epochs=policy_epochs,
        batch_size=32,
        lr=0.008,
        weight_decay=1e-3,
        ewc_lambda=18.0,
        seed=seed + 2,
    )
    gen2_policy_path = os.path.join(ckpt_dir, "policy_gen2_macro.npz")
    gen2_policy_sha = policy.save_checkpoint(gen2_policy_path)

    replay_n = max(1, int(0.4 * len(gen0_gpt_records)))
    gen2_corpus_path = os.path.join(ckpt_dir, "corpus_gen2_macro.txt")
    build_training_corpus(
        corpus_path=gen2_corpus_path,
        verified_records=gen2_gpt_records,
        replay_records=gen0_gpt_records[:replay_n],
        v35_traces_path=v35_traces_path,
    )
    gen2_gpt_path = os.path.join(ckpt_dir, "gen2.gptckpt")
    gen2_gpt_res: AsmGptTrainResult = asm_gpt.train(
        corpus_path=gen2_corpus_path,
        save_ckpt=gen2_gpt_path,
        steps=asm_steps_gen2,
        lr=0.0025,
        load_ckpt=gen1_gpt_path,  # Continual resume with canonical alphabet header!
        seed=seed + 2,
    )

    gen2_unseen = evaluate_deep_split(
        suite.unseen_tasks, policy, LOCKED_EVAL_BUDGET, macro_lib, asm_gpt=asm_gpt, allow_heldout=True, seed=seed
    )
    gen2_anchor = evaluate_deep_split(
        suite.anchor_tasks, policy, LOCKED_EVAL_BUDGET, macro_lib, asm_gpt=asm_gpt, allow_heldout=False, seed=seed + 500
    )
    gen2_promo = promo_gate.evaluate(
        prev_unseen_acc=prev_unseen_acc,
        new_unseen_acc=gen2_unseen.accuracy,
        prev_anchor_solved=prev_anchor_solved,
        new_anchor_solved=list(gen2_anchor.solved_programs.keys()),
        total_anchor_tasks=len(suite.anchor_tasks),
    )

    merkle.append(
        generation=2,
        policy_ckpt_sha256=gen2_policy_sha,
        asm_gpt_ckpt_sha256=gen2_gpt_res.ckpt_sha256,
        unseen_acc=gen2_unseen.accuracy,
        anchor_retention=1.0 - gen2_promo.anchor_forgetting,
        promoted=gen2_promo.promoted,
    )
    merkle_verified = merkle.boot_verify()

    # Optional ARC-AGI-2 evaluation if --arc-dir provided
    arc_eval_summary: Optional[Dict[str, Any]] = None
    if suite.arc_tasks:
        arc_metrics = evaluate_deep_split(
            suite.arc_tasks, policy, LOCKED_EVAL_BUDGET, macro_lib, asm_gpt=asm_gpt, allow_heldout=True, seed=seed + 9000
        )
        arc_eval_summary = {
            "total": arc_metrics.total,
            "solved": arc_metrics.solved,
            "accuracy_pct": round(arc_metrics.accuracy * 100.0, 2),
            "macro_solved": arc_metrics.macro_solved,
            "avg_expansions": round(arc_metrics.avg_expansions, 2),
        }

    # Concrete proofs of deep unseen tasks failed in Gen-0/Gen-1 and solved in Gen-2 via macros
    task_by_id = {t.task_id: t for t in suite.unseen_tasks}
    macro_breakthrough_proofs: List[Dict[str, Any]] = []
    for tid, atomic_str in gen2_unseen.solved_programs.items():
        if tid not in gen1_unseen.solved_programs:
            task = task_by_id[tid]
            prog = Program.parse(task.domain, atomic_str)
            verdict = verify_metamorphic_trace(prog, task, seed=seed) if prog else None
            macro_breakthrough_proofs.append(
                {
                    "task_id": tid,
                    "domain": task.domain,
                    "true_depth": len(task.program_ops),
                    "solved_in_gen0": tid in gen0_unseen.solved_programs,
                    "solved_in_gen1": False,
                    "solved_in_gen2": True,
                    "macro_program": gen2_unseen.solved_action_ops.get(tid, ""),
                    "expanded_atomic_program": atomic_str,
                    "source": gen2_unseen.solved_sources.get(tid, "unknown"),
                    "metamorphic_passed": verdict.passed if verdict else False,
                }
            )
            if len(macro_breakthrough_proofs) >= 10:
                break

    def _fmt_eval(m: DeepEvalMetrics) -> Dict[str, Any]:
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
            "macro_solved": m.macro_solved,
            "avg_ms_per_task": round(m.avg_ms_per_task, 3),
            "avg_expansions": round(m.avg_expansions, 2),
            "avg_expansions_per_solved": round(m.avg_expansions_per_solved, 2),
            "depth_breakdown": m.depth_breakdown,
        }

    max_forgetting_pct = round(max(gen1_promo.anchor_forgetting, gen2_promo.anchor_forgetting) * 100.0, 3)

    report: Dict[str, Any] = {
        "engine": "THACO v38.0 Wake-Sleep MDL Macro Library Learning RSI Engine",
        "elapsed_total_sec": round(time.perf_counter() - t_start, 2),
        "integrity_receipts": {
            "eval_frozen_v380_120_sha256": suite.eval_frozen_sha256,
            "dsl_sha256": dsl_sha,
            "dsl_frozen_verified": compute_dsl_sha256() == dsl_sha,
            "tcb_sha256": tcb_sha,
            "macro_library_sha256": macro_lib.library_sha256,
            "disjoint_overlap_count": suite.disjoint_overlap_count,
            "merkle_boot_verified": merkle_verified,
            "locked_eval_budget": {
                "beam_width": LOCKED_EVAL_BUDGET.beam_width,
                "max_depth": LOCKED_EVAL_BUDGET.max_depth,
                "max_expansions": LOCKED_EVAL_BUDGET.max_expansions,
            },
        },
        "macro_library": macro_lib.to_dict(),
        "generations": {
            "gen0": {
                "action_space_size": len(ALL_OPS),
                "policy_ckpt_sha256": gen0_policy_sha,
                "asm_gpt_ckpt_sha256": "NONE_GEN0",
                "unseen": _fmt_eval(gen0_unseen),
                "anchor": _fmt_eval(gen0_anchor),
                "wake_anchor_harvested_traces": len(gen0_traces),
                "metamorphic_rejected": gen0_meta_rej,
            },
            "gen1": {
                "action_space_size": len(ALL_OPS),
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
                "action_space_size": len(macro_lib.all_actions()),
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
            "gen1_to_gen2_macro_lift_pct": round((gen2_unseen.accuracy - gen1_unseen.accuracy) * 100.0, 2),
            "total_unseen_lift_pct": round((gen2_unseen.accuracy - gen0_unseen.accuracy) * 100.0, 2),
            "expansions_per_solved_gen0": round(gen0_unseen.avg_expansions_per_solved, 2),
            "expansions_per_solved_gen1": round(gen1_unseen.avg_expansions_per_solved, 2),
            "expansions_per_solved_gen2": round(gen2_unseen.avg_expansions_per_solved, 2),
            "macros_discovered": len(macro_lib.macros),
            "corpus_compression_ratio": round(macro_lib.corpus_compression_ratio, 4),
            "total_mdl_compression_ratio": round(macro_lib.total_mdl_compression_ratio, 4),
            "gen2_unseen_solved_using_macros": gen2_unseen.macro_solved,
            "max_anchor_forgetting_pct": max_forgetting_pct,
            "distinct_policy_ckpts": len({gen0_policy_sha, gen1_policy_sha, gen2_policy_sha}),
            "distinct_asm_gpt_ckpts": len({gen1_gpt_res.ckpt_sha256, gen2_gpt_res.ckpt_sha256}),
        },
        "arc_agi_eval": arc_eval_summary,
        "macro_breakthrough_proofs": macro_breakthrough_proofs,
        "merkle_chain": merkle.to_list(),
    }

    report_path = os.path.join(results_dir, "v380_report.json")
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    return report
