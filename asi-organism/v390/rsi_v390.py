"""THACO v39.0 — Autonomous Multi-Domain RSI Engine (Sandboxed Code + Formal Math).

Combines:
  - Tier-0 RealityGate & MerkleChain (immutable cryptographic audit log + zero-leakage guard)
  - Native NumPy FP32 PolicyNet (32 -> 64 -> 32) with AdamW, Diagonal Fisher EWC, and Anchor Replay
  - Pure x86-64 Assembly Mini-GPT (/home/antigravity/llm.asm/build/asm-gpt-train) with
    canonical ASCII alphabet header and continual --load gen1.gptckpt resume
  - Neural-guided best-first search under a strictly locked expansion budget
  - Autonomous Gen-0 -> Gen-1 -> Gen-2 self-improvement loop
"""

from __future__ import annotations

import hashlib
import heapq
import json
import os
import re
import subprocess
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple, Union

import numpy as np

from .benchmark_v390 import BenchmarkSuite, CodeTask, MathTask, build_v390_benchmark
from .code_sandbox import (
    CODE_LIST_OPS,
    CODE_LIST_REDUCE_OPS,
    CODE_LIST_TRANSFORM_OPS,
    CODE_OPS,
    CODE_STR_OPS,
    CodeProgram,
    CodeValue,
    apply_code_op,
    batch_verify_code_in_subprocess,
    compute_sandbox_sha256,
    verify_code_program,
)
from .math_prover import (
    MATH_ALG_OPS,
    MATH_BOOL_OPS,
    MATH_MOD_OPS,
    MATH_OPS,
    MathExpr,
    apply_math_rule,
    compute_prover_sha256,
    parse_expr,
    valid_math_ops_for_kind,
    verify_proof,
)

# ---------------------------------------------------------------------------
# Unified Action Space (18 CODE_OPS + 14 MATH_OPS = 32 ops)
# ---------------------------------------------------------------------------

ALL_OPS: Tuple[str, ...] = CODE_OPS + MATH_OPS
OP_TO_IDX: Dict[str, int] = {op: i for i, op in enumerate(ALL_OPS)}
NUM_OPS = len(ALL_OPS)  # 32
FEATURE_DIM = 32
HIDDEN_DIM = 64

DEFAULT_ASM_GPT_BIN = "/home/antigravity/llm.asm/build/asm-gpt-train"
CANONICAL_ALPHABET_HEADER = (
    "# THACO_V390_CANONICAL_VOCAB\n"
    "# ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789"
    " _|:;.,-/+=()[]{}<>?!@#$%^&*\"'\\`~\n"
)


# ---------------------------------------------------------------------------
# Tier-0 RealityGate & MerkleChain
# ---------------------------------------------------------------------------

class TCBLeakageError(RuntimeError):
    """Raised if a REAL_HELDOUT task enters any Tier-1 training/harvesting context."""


class TCBTamperError(RuntimeError):
    """Raised if MerkleChain integrity or TCB code hash verification fails."""


@dataclass(frozen=True)
class TaskView:
    """Read-only Tier-1 view omitting test_pairs, property_pairs, and ground_truth_ops."""

    task_id: str
    domain: str
    subkind: str
    train_pairs: Optional[Tuple[Tuple[CodeValue, CodeValue], ...]] = None
    start_expr: Optional[str] = None
    target_expr: Optional[str] = None


def make_task_view(task: Union[CodeTask, MathTask]) -> TaskView:
    if isinstance(task, CodeTask):
        return TaskView(
            task_id=task.task_id,
            domain="CODE",
            subkind=task.subkind,
            train_pairs=task.train_pairs,
        )
    return TaskView(
        task_id=task.task_id,
        domain="MATH",
        subkind=task.subkind,
        start_expr=task.start_expr,
        target_expr=task.target_expr,
    )


def guard_no_heldout_leakage(tasks: Sequence[Union[CodeTask, MathTask]]) -> None:
    """Tier-0 zero-leakage gate: strictly blocks REAL_HELDOUT from training/harvesting."""
    for t in tasks:
        if t.split == "REAL_HELDOUT":
            raise TCBLeakageError(f"Zero-leakage violation: {t.task_id} (REAL_HELDOUT) passed to training!")


@dataclass
class MerkleBlock:
    index: int
    event: str
    payload: Dict[str, Any]
    prev_hash: str
    block_hash: str


class MerkleChain:
    """Cryptographic SHA-256 Merkle audit chain for THACO v39.0 RSI transitions."""

    def __init__(self, genesis_seed: str = "THACO_V390_GENESIS") -> None:
        self.blocks: List[MerkleBlock] = []
        self.append("GENESIS", {"seed": genesis_seed})

    @staticmethod
    def _compute_hash(index: int, event: str, payload: Dict[str, Any], prev_hash: str) -> str:
        body = json.dumps(
            {"index": index, "event": event, "payload": payload, "prev_hash": prev_hash},
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
        return hashlib.sha256(body).hexdigest()

    def append(self, event: str, payload: Dict[str, Any]) -> MerkleBlock:
        idx = len(self.blocks)
        prev = self.blocks[-1].block_hash if self.blocks else "0" * 64
        h = self._compute_hash(idx, event, payload, prev)
        blk = MerkleBlock(index=idx, event=event, payload=payload, prev_hash=prev, block_hash=h)
        self.blocks.append(blk)
        return blk

    def verify(self) -> bool:
        prev = "0" * 64
        for idx, blk in enumerate(self.blocks):
            if blk.index != idx or blk.prev_hash != prev:
                return False
            expected = self._compute_hash(blk.index, blk.event, blk.payload, blk.prev_hash)
            if blk.block_hash != expected:
                return False
            prev = blk.block_hash
        return True

    def head_hash(self) -> str:
        return self.blocks[-1].block_hash if self.blocks else "0" * 64

    def to_list(self) -> List[Dict[str, Any]]:
        return [
            {
                "index": b.index,
                "event": b.event,
                "prev_hash": b.prev_hash,
                "block_hash": b.block_hash,
                "payload": b.payload,
            }
            for b in self.blocks
        ]


# ---------------------------------------------------------------------------
# Domain-Grounded Feature Extraction (32-D FP32 + Discrete Signature)
# ---------------------------------------------------------------------------

def _is_perfect_square_list(xs: Sequence[int]) -> bool:
    for v in xs:
        if v < 0:
            return False
        r = int(round(v ** 0.5))
        if r * r != v:
            return False
    return len(xs) > 0


def extract_code_features(
    cur_inputs: Sequence[CodeValue],
    target_outputs: Sequence[CodeValue],
    subkind: str,
) -> Tuple[np.ndarray, str]:
    """Extract 32-D FP32 feature vector and discrete signature for CODE synthesis."""
    f = np.zeros(FEATURE_DIM, dtype=np.float32)
    f[0] = 1.0  # Domain = CODE
    f[1] = 1.0 if subkind == "LIST" else 0.0
    f[2] = 1.0 if subkind == "STR" else 0.0

    if subkind == "LIST":
        out_is_int = all(isinstance(y, int) for y in target_outputs)
        out_is_list = all(isinstance(y, list) for y in target_outputs)
        f[3] = 1.0 if out_is_int else 0.0
        f[4] = 1.0 if out_is_list else 0.0

        has_neg_in = any(isinstance(x, list) and any(v < 0 for v in x) for x in cur_inputs)
        has_odd_in = any(isinstance(x, list) and any(v % 2 != 0 for v in x) for x in cur_inputs)
        has_even_in = any(isinstance(x, list) and any(v % 2 == 0 for v in x) for x in cur_inputs)
        f[5] = 1.0 if has_neg_in else 0.0
        f[6] = 1.0 if has_odd_in else 0.0
        f[7] = 1.0 if has_even_in else 0.0

        if out_is_int:
            eq_sum = all(isinstance(x, list) and sum(x) == y for x, y in zip(cur_inputs, target_outputs))
            eq_max = all(isinstance(x, list) and (max(x) if x else 0) == y for x, y in zip(cur_inputs, target_outputs))
            f[8] = 1.0 if eq_sum else 0.0
            f[9] = 1.0 if eq_max else 0.0
            # Magnitude comparison
            in_sums = [sum(x) for x in cur_inputs if isinstance(x, list)]
            out_vals = [int(y) for y in target_outputs if isinstance(y, int)]
            f[10] = 1.0 if all(ov >= 0 for ov in out_vals) else 0.0
            f[11] = 1.0 if all(ov % 2 == 0 for ov in out_vals) else 0.0
            f[12] = 1.0 if (in_sums and out_vals and np.mean(out_vals) > np.mean(in_sums) * 1.5) else 0.0
            sig = f"CL_INT_S{int(eq_sum)}_M{int(eq_max)}_P{int(f[10])}_E{int(f[11])}"
        else:
            pairs = [(x, y) for x, y in zip(cur_inputs, target_outputs) if isinstance(x, list) and isinstance(y, list)]
            if pairs:
                len_ratios = [len(y) / max(1, len(x)) for x, y in pairs]
                mean_lr = float(np.mean(len_ratios))
                f[8] = min(2.0, mean_lr)
                f[9] = 1.0 if all(len(y) == len(x) for x, y in pairs) else 0.0
                f[10] = 1.0 if all(len(y) < len(x) for x, y in pairs) else 0.0
                all_y = [v for _, y in pairs for v in y]
                all_x = [v for x, _ in pairs for v in x]
                f[11] = 1.0 if (all_y and all(v > 0 for v in all_y)) else 0.0
                f[12] = 1.0 if (all_y and all(v >= 0 for v in all_y)) else 0.0
                f[13] = 1.0 if (all_y and all(v % 2 == 0 for v in all_y)) else 0.0
                f[14] = 1.0 if (all_y and all(v % 2 != 0 for v in all_y)) else 0.0
                f[15] = 1.0 if all(y == sorted(y) for _, y in pairs) else 0.0
                f[16] = 1.0 if all(y == sorted(y, reverse=True) for _, y in pairs) else 0.0
                f[17] = 1.0 if _is_perfect_square_list(all_y) else 0.0
                # Check direct 1-step alignment cues
                f[18] = 1.0 if all(y == [v * 2 for v in x] for x, y in pairs) else 0.0
                f[19] = 1.0 if all(y == [v + 1 for v in x] for x, y in pairs) else 0.0
                f[20] = 1.0 if all(y == list(reversed(x)) for x, y in pairs) else 0.0
                f[21] = 1.0 if all(y == [abs(v) for v in x] for x, y in pairs) else 0.0
                f[22] = 1.0 if all(y == [sum(x[: i + 1]) for i in range(len(x))] for x, y in pairs) else 0.0
                # Check growth / prefix-sum / parity-preserving cues
                in_abs_mean = float(np.mean([abs(v) for v in all_x])) if all_x else 1.0
                out_abs_mean = float(np.mean([abs(v) for v in all_y])) if all_y else 1.0
                f[23] = float(np.clip(out_abs_mean / max(1.0, in_abs_mean), 0.0, 5.0)) / 5.0
                # Check if output ends with sum of a subset or monotonic growth
                f[24] = 1.0 if all(len(y) >= 2 and abs(y[-1]) > abs(y[0]) for _, y in pairs) else 0.0
                f[25] = 1.0 if all(len(x) > 0 and len(y) > 0 and (y[0] == x[-1] or abs(y[0]) == abs(x[-1])) for x, y in pairs) else 0.0
                # Check if output lengths match count of pos/even/odd in x
                f[26] = 1.0 if all(len(y) == sum(1 for v in x if v > 0) for x, y in pairs) else 0.0
                f[27] = 1.0 if all(len(y) == sum(1 for v in x if v % 2 == 0) for x, y in pairs) else 0.0
                f[28] = 1.0 if all(len(y) == sum(1 for v in x if v % 2 != 0) for x, y in pairs) else 0.0
                # Check if values in y are sorted relative to x
                f[29] = 1.0 if all(y == sorted(x) for x, y in pairs) else 0.0
                f[30] = 1.0 if all(sorted(x) == sorted(y) for x, y in pairs) else 0.0
                f[31] = 1.0 if all(len(y) == len(x) and any(a != b for a, b in zip(x, y)) for x, y in pairs) else 0.0
            sig = f"CL_{int(f[10])}{int(f[15])}{int(f[17])}"
    else:
        pairs_s = [(x, y) for x, y in zip(cur_inputs, target_outputs) if isinstance(x, str) and isinstance(y, str)]
        if pairs_s:
            f[3] = 1.0 if all(len(y) == len(x) for x, y in pairs_s) else 0.0
            f[4] = 1.0 if all(len(y) < len(x) for x, y in pairs_s) else 0.0
            f[5] = 1.0 if all(len(y) == 2 * len(x) for x, y in pairs_s) else 0.0
            f[6] = 1.0 if all(y == y.upper() for _, y in pairs_s) else 0.0
            f[7] = 1.0 if all(x == x.upper() for x, _ in pairs_s) else 0.0
            f[8] = 1.0 if all(all(c.lower() not in "aeiou" for c in y) for _, y in pairs_s) else 0.0
            f[9] = 1.0 if all(any(c.lower() in "aeiou" for c in x) for x, _ in pairs_s) else 0.0
            f[10] = 1.0 if all(y == "".join(sorted(y)) for _, y in pairs_s) else 0.0
            f[11] = 1.0 if all(y == "".join(sorted(y, reverse=True)) for _, y in pairs_s) else 0.0
            f[12] = 1.0 if all(len(set(y)) == len(y) for _, y in pairs_s) else 0.0
            f[13] = 1.0 if all(len(set(x)) < len(x) for x, _ in pairs_s) else 0.0
            f[14] = 1.0 if all(len(y) >= 2 and all(y[i] == y[i + 1] for i in range(0, len(y) - 1, 2)) for _, y in pairs_s) else 0.0
            f[15] = 1.0 if all(y == x[::-1] for x, y in pairs_s) else 0.0
            f[16] = 1.0 if all(y == x.upper() for x, y in pairs_s) else 0.0
            f[17] = 1.0 if all(y == "".join(c for c in x if c.lower() not in "aeiou") for x, y in pairs_s) else 0.0
            f[18] = 1.0 if all(y == "".join(sorted(x)) for x, y in pairs_s) else 0.0
            f[19] = 1.0 if all(y == "".join(dict.fromkeys(x)) for x, y in pairs_s) else 0.0
            f[20] = 1.0 if all(y == "".join(c * 2 for c in x) for x, y in pairs_s) else 0.0
            f[21] = 1.0 if all(len(x) > 0 and len(y) > 0 and x[-1].lower() == y[0].lower() for x, y in pairs_s) else 0.0
        sig = f"CS_{int(f[6])}{int(f[8])}{int(f[10])}"

    return f, sig


def _expr_size(e: MathExpr) -> int:
    c = 1
    if e.left is not None:
        c += _expr_size(e.left)
    if e.right is not None:
        c += _expr_size(e.right)
    return c


def extract_math_features(cur: MathExpr, target: MathExpr, subkind: str) -> Tuple[np.ndarray, str]:
    """Extract 32-D FP32 feature vector and discrete signature for MATH proof search."""
    f = np.zeros(FEATURE_DIM, dtype=np.float32)
    f[0] = 0.0  # Domain = MATH
    f[1] = 1.0 if subkind == "ALG" else 0.0
    f[2] = 1.0 if subkind == "MOD" else 0.0
    f[3] = 1.0 if subkind == "BOOL" else 0.0

    cur_s = cur.format()
    tgt_s = target.format()
    f[4] = min(3.0, _expr_size(cur) / max(1.0, float(_expr_size(target)))) / 3.0
    f[5] = 1.0 if cur == target else 0.0

    # Check which rules actually fire (non-noop) on `cur` — purely structural AST applicability!
    # Also check whether applying each rule brings AST size closer to target!
    valid_ops = valid_math_ops_for_kind(subkind)
    fired_bits: List[str] = []
    for idx, op in enumerate(MATH_OPS):
        if op not in valid_ops:
            continue
        nxt = apply_math_rule(op, cur)
        changed = nxt is not None and nxt != cur
        if changed:
            f[6 + idx] = 1.0
            fired_bits.append("1")
            if nxt == target:
                f[20 + (idx % 12)] = 1.0
        else:
            fired_bits.append("0")

    # Subkind-specific syntax features
    if subkind == "ALG":
        f[26] = 1.0 if "^2" in cur_s else 0.0
        f[27] = 1.0 if "*" in cur_s else 0.0
        f[28] = 1.0 if ("+ 0" in cur_s or "* 1" in cur_s or "* 0" in cur_s) else 0.0
        f[29] = 1.0 if "^2" in tgt_s else 0.0
    elif subkind == "MOD":
        f[26] = float(cur_s.count("%")) / 4.0
        f[27] = 1.0 if "+ 0" in cur_s or "* 1" in cur_s else 0.0
        f[28] = 1.0 if "*" in cur_s else 0.0
        f[29] = 1.0 if "+" in cur_s else 0.0
    else:
        f[26] = 1.0 if "->" in cur_s else 0.0
        f[27] = 1.0 if "~(" in cur_s else 0.0
        f[28] = 1.0 if "~~" in cur_s else 0.0
        f[29] = 1.0 if ("True" in cur_s or "False" in cur_s) else 0.0

    sig = f"M_{subkind}_{int(f[26] > 0)}{int(f[27] > 0)}"
    return f, sig


# ---------------------------------------------------------------------------
# Native NumPy FP32 PolicyNet (32 -> 64 -> 32) with AdamW + Fisher EWC + Replay
# ---------------------------------------------------------------------------

@dataclass
class TrainingExample:
    features: np.ndarray  # shape (32,), float32
    op_idx: int
    mask_key: str  # "CODE:LIST", "CODE:STR", "MATH:ALG", "MATH:MOD", "MATH:BOOL"
    is_anchor: bool = False


def valid_ops_for_mask_key(mask_key: str) -> Tuple[str, ...]:
    if mask_key == "CODE:LIST":
        return CODE_LIST_OPS
    if mask_key == "CODE:STR":
        return CODE_STR_OPS
    if mask_key == "MATH:ALG":
        return MATH_ALG_OPS
    if mask_key == "MATH:MOD":
        return MATH_MOD_OPS
    if mask_key == "MATH:BOOL":
        return MATH_BOOL_OPS
    return ALL_OPS


class PolicyNet:
    """2-layer FP32 Policy MLP (32 -> 64 -> 32) with AdamW + Diagonal Fisher EWC."""

    def __init__(self, seed: int = 390) -> None:
        rng = np.random.default_rng(seed)
        self.W1 = (rng.standard_normal((FEATURE_DIM, HIDDEN_DIM)) * np.sqrt(2.0 / FEATURE_DIM)).astype(np.float32)
        self.b1 = np.zeros(HIDDEN_DIM, dtype=np.float32)
        self.W2 = (rng.standard_normal((HIDDEN_DIM, NUM_OPS)) * np.sqrt(1.0 / HIDDEN_DIM)).astype(np.float32)
        self.b2 = np.zeros(NUM_OPS, dtype=np.float32)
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

    def forward_logits(self, x: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        z1 = x @ self.W1 + self.b1
        h1 = np.maximum(z1, 0.0)
        logits = h1 @ self.W2 + self.b2
        return z1, h1, logits

    @staticmethod
    def _mask_vec(mask_key: str) -> np.ndarray:
        mask = np.full(NUM_OPS, -1e9, dtype=np.float32)
        for op in valid_ops_for_mask_key(mask_key):
            mask[OP_TO_IDX[op]] = 0.0
        return mask

    def predict_log_probs(self, feat: np.ndarray, mask_key: str) -> np.ndarray:
        x = feat.reshape(1, -1).astype(np.float32)
        _, _, logits = self.forward_logits(x)
        masked = logits[0] + self._mask_vec(mask_key)
        m = float(np.max(masked))
        ex = np.exp(masked - m)
        return ((masked - m) - np.log(np.sum(ex) + 1e-12)).astype(np.float32)

    def compute_diagonal_fisher(self, anchor_examples: Sequence[TrainingExample]) -> Dict[str, np.ndarray]:
        fisher = {k: np.zeros_like(v) for k, v in self.params().items()}
        if not anchor_examples:
            return fisher
        for ex in anchor_examples:
            x = ex.features.reshape(1, -1).astype(np.float32)
            z1, h1, logits = self.forward_logits(x)
            masked = logits[0] + self._mask_vec(ex.mask_key)
            m = float(np.max(masked))
            probs = np.exp(masked - m)
            probs /= np.sum(probs) + 1e-12

            for op in valid_ops_for_mask_key(ex.mask_key):
                cls_idx = OP_TO_IDX[op]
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
        new_examples: Sequence[TrainingExample],
        anchor_replay: Sequence[TrainingExample] = (),
        epochs: int = 90,
        batch_size: int = 32,
        lr: float = 0.008,
        weight_decay: float = 1e-3,
        ewc_lambda: float = 0.0,
        seed: int = 390,
    ) -> Dict[str, float]:
        rng = np.random.default_rng(seed)
        self._reset_optimizer()
        if not new_examples and not anchor_replay:
            return {"final_loss": 0.0, "ewc_penalty": 0.0, "num_examples": 0}

        pool: List[TrainingExample] = list(new_examples)
        if anchor_replay:
            target_replay = max(len(new_examples), len(anchor_replay))
            rep_idx = rng.integers(0, len(anchor_replay), size=target_replay)
            pool.extend(anchor_replay[i] for i in rep_idx)

        X_all = np.stack([e.features for e in pool], axis=0).astype(np.float32)
        y_all = np.asarray([e.op_idx for e in pool], dtype=np.int64)
        masks_all = np.stack([self._mask_vec(e.mask_key) for e in pool], axis=0).astype(np.float32)

        n = len(pool)
        beta1, beta2, eps = 0.9, 0.999, 1e-8
        final_ce = 0.0
        final_ewc = 0.0

        for _ in range(epochs):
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
        }

    def save_checkpoint(self, path: str) -> str:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        np.savez(path, W1=self.W1, b1=self.b1, W2=self.W2, b2=self.b2)
        with open(path, "rb") as f:
            return hashlib.sha256(f.read()).hexdigest()


# ---------------------------------------------------------------------------
# Pure x86-64 Assembly Mini-GPT Bridge (Continual --load gen1.gptckpt)
# ---------------------------------------------------------------------------

@dataclass
class AsmGptTrainResult:
    ckpt_path: str
    ckpt_sha256: str
    corpus_path: str
    corpus_bytes: int
    init_val_loss: float
    final_val_loss: float
    train_tok_per_sec: float
    elapsed_sec: float
    resumed_from: Optional[str]


def _file_sha256(path: str) -> str:
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def build_asm_gpt_corpus(
    corpus_path: str,
    records: Sequence[Tuple[str, str, str, str]],
    replay_records: Sequence[Tuple[str, str, str, str]] = (),
) -> Tuple[str, int]:
    """Build canonical-vocab-safe corpus for asm-gpt-train.

    Record format: `(domain, subkind, feat_sig, compact_ops)`.
    """
    lines: List[str] = [CANONICAL_ALPHABET_HEADER]
    combined = list(records) + list(replay_records)
    block = [f"DOM:{d} SUB:{sk} SIG:{sig} PROG:{ops}\n" for d, sk, sig, ops in combined]
    if not block:
        block = ["DOM:CODE SUB:LIST SIG:CL_L10_P0_E0_O0_S0_Q0 PROG:sort_asc\n"]
    repeat_n = max(10, (16000 // max(1, sum(len(x) for x in block))) + 1)
    for _ in range(repeat_n):
        lines.extend(block)
    os.makedirs(os.path.dirname(corpus_path), exist_ok=True)
    text = "".join(lines)
    with open(corpus_path, "w", encoding="utf-8") as f:
        f.write(text)
    return corpus_path, len(text.encode("utf-8"))


class AsmGptBridge:
    def __init__(
        self,
        bin_path: str = DEFAULT_ASM_GPT_BIN,
        layers: int = 2,
        dim: int = 64,
        heads: int = 4,
        hidden: int = 128,
        batch: int = 8,
        seq: int = 64,
        threads: int = 2,
    ) -> None:
        if not os.path.isfile(bin_path):
            raise FileNotFoundError(f"asm-gpt-train binary not found at {bin_path}")
        self.bin_path = bin_path
        self.layers = layers
        self.dim = dim
        self.heads = heads
        self.hidden = hidden
        self.batch = batch
        self.seq = seq
        self.threads = min(threads, max(1, os.cpu_count() or 1))
        self.active_ckpt: Optional[str] = None
        self._sample_cache: Dict[Tuple[str, str, str, str], List[Tuple[str, ...]]] = {}

    def train(
        self,
        corpus_path: str,
        save_ckpt: str,
        steps: int = 100,
        lr: float = 0.004,
        load_ckpt: Optional[str] = None,
        seed: int = 390,
    ) -> AsmGptTrainResult:
        os.makedirs(os.path.dirname(save_ckpt), exist_ok=True)
        cmd = [
            self.bin_path,
            "--data",
            corpus_path,
            "--batch",
            str(self.batch),
            "--seq",
            str(self.seq),
            "--steps",
            str(steps),
            "--lr",
            str(lr),
            "--eval-every",
            str(max(10, steps // 4)),
            "--sample-every",
            "0",
            "--seed",
            str(seed),
            "-t",
            str(self.threads),
            "--plain",
            "--save",
            save_ckpt,
        ]
        if load_ckpt is not None:
            cmd.extend(["--load", load_ckpt])
        else:
            cmd.extend(
                [
                    "--layers",
                    str(self.layers),
                    "--dim",
                    str(self.dim),
                    "--heads",
                    str(self.heads),
                    "--hidden",
                    str(self.hidden),
                ]
            )
        proc = subprocess.run(cmd, capture_output=True, text=True, check=True)
        out = proc.stdout + "\n" + proc.stderr
        val_matches = re.findall(r"val_loss=([0-9]+\.[0-9]+)", out)
        init_val = float(val_matches[0]) if val_matches else 0.0
        final_val = float(val_matches[-1]) if val_matches else init_val
        done_m = re.search(r"done:\s+\d+\s+steps\s+in\s+([0-9.]+)\s+s\s+\([^,]+,\s+([0-9.]+)\s+train tok/s", out)
        elapsed = float(done_m.group(1)) if done_m else 0.0
        tok_s = float(done_m.group(2)) if done_m else 0.0

        self.active_ckpt = save_ckpt
        self._sample_cache.clear()
        return AsmGptTrainResult(
            ckpt_path=save_ckpt,
            ckpt_sha256=_file_sha256(save_ckpt),
            corpus_path=corpus_path,
            corpus_bytes=os.path.getsize(corpus_path),
            init_val_loss=round(init_val, 4),
            final_val_loss=round(final_val, 4),
            train_tok_per_sec=round(tok_s, 2),
            elapsed_sec=round(elapsed, 3),
            resumed_from=load_ckpt,
        )

    def sample_candidates(
        self,
        domain: str,
        subkind: str,
        feat_sig: str,
        max_candidates: int = 3,
        seed: int = 390,
    ) -> List[Tuple[str, ...]]:
        if not self.active_ckpt or not os.path.exists(self.active_ckpt):
            return []
        key = (self.active_ckpt, domain, subkind, feat_sig)
        if key in self._sample_cache:
            return list(self._sample_cache[key][:max_candidates])

        prompt = f"DOM:{domain} SUB:{subkind} SIG:{feat_sig} PROG:"
        det_seed = (seed & 0xFFFF) ^ (int(hashlib.sha256(prompt.encode()).hexdigest()[:8], 16) & 0xFFFF)
        cmd = [
            self.bin_path,
            "--load",
            self.active_ckpt,
            "--sample-only",
            "--prompt",
            prompt,
            "--sample-tokens",
            "48",
            "--temp",
            "0.35",
            "--topp",
            "0.90",
            "--seed",
            str(det_seed),
            "-t",
            str(self.threads),
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        raw = proc.stdout
        valid_set = set(valid_ops_for_mask_key(f"{domain}:{subkind}"))
        seen: Set[Tuple[str, ...]] = set()
        out: List[Tuple[str, ...]] = []
        for m in re.finditer(r"PROG:([a-z0-9_|]+)", raw):
            parts = tuple(p for p in m.group(1).split("|") if p in valid_set)
            if parts and len(parts) <= 3 and parts not in seen:
                seen.add(parts)
                out.append(parts)
                if len(out) >= max_candidates:
                    break
        self._sample_cache[key] = out
        return list(out)


# ---------------------------------------------------------------------------
# Neural-Guided Best-First Search (Locked Expansion Budget)
# ---------------------------------------------------------------------------

def solve_code_task(
    view: TaskView,
    policy: PolicyNet,
    asm_gpt: Optional[AsmGptBridge],
    max_expansions: int = 12,
    top_k_branch: int = 4,
    max_depth: int = 3,
) -> Tuple[Optional[CodeProgram], int]:
    """Synthesize a pure-Python CodeProgram matching `view.train_pairs` under a locked budget."""
    assert view.train_pairs is not None
    train_in = [p[0] for p in view.train_pairs]
    train_out = [p[1] for p in view.train_pairs]
    mask_key = f"CODE:{view.subkind}"
    valid_ops = valid_ops_for_mask_key(mask_key)

    feat0, sig0 = extract_code_features(train_in, train_out, view.subkind)

    # 1. Try asm-gpt sampled priors first (counts toward expansion budget)
    expansions = 0
    if asm_gpt is not None and asm_gpt.active_ckpt is not None:
        for ops in asm_gpt.sample_candidates("CODE", view.subkind, sig0, max_candidates=2):
            prog = CodeProgram.parse(view.subkind, "|".join(ops))
            if prog is None:
                continue
            expansions += 1
            if all(prog.execute(x) == y for x, y in view.train_pairs):
                return prog, expansions

    # 2. Best-first search guided by PolicyNet log-probabilities
    # Heap items: (-log_prob, depth, ops_tuple, cur_values_list)
    heap: List[Tuple[float, int, Tuple[str, ...], List[CodeValue]]] = [(0.0, 0, (), list(train_in))]
    visited_states: Set[str] = {repr(train_in)}

    while heap and expansions < max_expansions:
        neg_lp, depth, ops, cur_vals = heapq.heappop(heap)
        if depth >= max_depth:
            continue
        expansions += 1

        feat, _ = extract_code_features(cur_vals, train_out, view.subkind)
        log_probs = policy.predict_log_probs(feat, mask_key)

        scored_ops = sorted(
            [(float(log_probs[OP_TO_IDX[op]]), op) for op in valid_ops],
            key=lambda x: x[0],
            reverse=True,
        )[:top_k_branch]

        for lp, op in scored_ops:
            if ops and ops[-1] == op:
                continue
            if view.subkind == "LIST" and op in CODE_LIST_REDUCE_OPS:
                # Reduction can only be terminal
                nxt_vals = [apply_code_op(op, v) for v in cur_vals]
                if any(v is None for v in nxt_vals):
                    continue
                new_ops = ops + (op,)
                if nxt_vals == train_out:
                    return CodeProgram(ops=new_ops, input_kind=view.subkind), expansions
                continue

            nxt_vals = [apply_code_op(op, v) for v in cur_vals]
            if any(v is None for v in nxt_vals) or nxt_vals == cur_vals:
                continue
            new_ops = ops + (op,)
            if nxt_vals == train_out:
                return CodeProgram(ops=new_ops, input_kind=view.subkind), expansions

            if depth + 1 < max_depth:
                state_key = repr(nxt_vals)
                if state_key not in visited_states:
                    visited_states.add(state_key)
                    heapq.heappush(heap, (neg_lp - lp, depth + 1, new_ops, nxt_vals))  # type: ignore[arg-type]

    return None, expansions


def solve_math_task(
    view: TaskView,
    policy: PolicyNet,
    asm_gpt: Optional[AsmGptBridge],
    max_expansions: int = 5,
    top_k_branch: int = 2,
    max_depth: int = 3,
) -> Tuple[Optional[Tuple[str, ...]], int]:
    """Synthesize a machine-checkable formal proof under a locked expansion budget."""
    assert view.start_expr is not None and view.target_expr is not None
    start = parse_expr(view.start_expr)
    target = parse_expr(view.target_expr)
    mask_key = f"MATH:{view.subkind}"
    valid_ops = valid_ops_for_mask_key(mask_key)

    feat0, sig0 = extract_math_features(start, target, view.subkind)

    expansions = 0
    if asm_gpt is not None and asm_gpt.active_ckpt is not None:
        for ops in asm_gpt.sample_candidates("MATH", view.subkind, sig0, max_candidates=2):
            expansions += 1
            chk = verify_proof(view.start_expr, view.target_expr, ops, view.subkind)
            if chk.valid:
                return ops, expansions

    heap: List[Tuple[float, int, Tuple[str, ...], MathExpr]] = [(0.0, 0, (), start)]
    visited: Set[str] = {start.format()}

    while heap and expansions < max_expansions:
        neg_lp, depth, ops, cur = heapq.heappop(heap)
        if depth >= max_depth:
            continue
        expansions += 1

        feat, _ = extract_math_features(cur, target, view.subkind)
        log_probs = policy.predict_log_probs(feat, mask_key)
        scored_ops = sorted(
            [(float(log_probs[OP_TO_IDX[op]]), op) for op in valid_ops],
            key=lambda x: x[0],
            reverse=True,
        )[:top_k_branch]

        for lp, op in scored_ops:
            nxt = apply_math_rule(op, cur)
            if nxt is None or nxt == cur:
                continue
            new_ops = ops + (op,)
            if nxt == target:
                chk = verify_proof(view.start_expr, view.target_expr, new_ops, view.subkind)
                if chk.valid:
                    return new_ops, expansions
            if depth + 1 < max_depth:
                key = nxt.format()
                if key not in visited:
                    visited.add(key)
                    heapq.heappush(heap, (neg_lp - lp, depth + 1, new_ops, nxt))

    return None, expansions


# ---------------------------------------------------------------------------
# Trace Extraction for PolicyNet & asm-gpt-train
# ---------------------------------------------------------------------------

def extract_training_traces(
    solved_pairs: Sequence[Tuple[Union[CodeTask, MathTask], Tuple[str, ...]]],
    is_anchor: bool = False,
) -> Tuple[List[TrainingExample], List[Tuple[str, str, str, str]]]:
    """Extract per-step supervised TrainingExamples and asm-gpt corpus records from verified solutions."""
    guard_no_heldout_leakage([t for t, _ in solved_pairs])

    examples: List[TrainingExample] = []
    gpt_records: List[Tuple[str, str, str, str]] = []

    for task, ops in solved_pairs:
        if isinstance(task, CodeTask):
            cur_vals = [p[0] for p in task.train_pairs]
            tgt_vals = [p[1] for p in task.train_pairs]
            _, sig0 = extract_code_features(cur_vals, tgt_vals, task.subkind)
            gpt_records.append(("CODE", task.subkind, sig0, "|".join(ops)))
            for op in ops:
                feat, _ = extract_code_features(cur_vals, tgt_vals, task.subkind)
                examples.append(
                    TrainingExample(
                        features=feat,
                        op_idx=OP_TO_IDX[op],
                        mask_key=f"CODE:{task.subkind}",
                        is_anchor=is_anchor,
                    )
                )
                nxt = [apply_code_op(op, v) for v in cur_vals]
                if any(v is None for v in nxt):
                    break
                cur_vals = nxt  # type: ignore[assignment]
        else:
            cur = parse_expr(task.start_expr)
            tgt = parse_expr(task.target_expr)
            _, sig0 = extract_math_features(cur, tgt, task.subkind)
            gpt_records.append(("MATH", task.subkind, sig0, "|".join(ops)))
            for op in ops:
                feat, _ = extract_math_features(cur, tgt, task.subkind)
                examples.append(
                    TrainingExample(
                        features=feat,
                        op_idx=OP_TO_IDX[op],
                        mask_key=f"MATH:{task.subkind}",
                        is_anchor=is_anchor,
                    )
                )
                nxt = apply_math_rule(op, cur)
                if nxt is None:
                    break
                cur = nxt

    return examples, gpt_records


# ---------------------------------------------------------------------------
# Evaluation & Full Gen-0 -> Gen-1 -> Gen-2 Autonomous RSI Loop
# ---------------------------------------------------------------------------

def evaluate_split(
    tasks: Sequence[Union[CodeTask, MathTask]],
    policy: PolicyNet,
    asm_gpt: Optional[AsmGptBridge],
    code_budget: int = 12,
    math_budget: int = 5,
    verify_code_subprocess: bool = False,
) -> Dict[str, Any]:
    """Evaluate PolicyNet + asm-gpt under locked expansion budgets on CODE and MATH."""
    code_total = 0
    code_solved = 0
    math_total = 0
    math_solved = 0
    total_expansions = 0
    subprocess_jobs: List[Tuple[str, Sequence[Tuple[CodeValue, CodeValue]]]] = []
    solved_code_ids: List[str] = []

    for task in tasks:
        view = make_task_view(task)
        if isinstance(task, CodeTask):
            code_total += 1
            prog, exps = solve_code_task(view, policy, asm_gpt, max_expansions=code_budget)
            total_expansions += exps
            if prog is not None:
                # Tier-0 verification on unit test_pairs + randomized property_pairs
                ver = verify_code_program(prog, task.test_pairs, task.property_pairs, use_subprocess=False)
                if ver.ok:
                    code_solved += 1
                    solved_code_ids.append(task.task_id)
                    if verify_code_subprocess:
                        all_cases = list(task.train_pairs) + list(task.test_pairs) + list(task.property_pairs)
                        subprocess_jobs.append((prog.to_python_source(), all_cases))
        else:
            math_total += 1
            ops, exps = solve_math_task(view, policy, asm_gpt, max_expansions=math_budget)
            total_expansions += exps
            if ops is not None:
                chk = verify_proof(task.start_expr, task.target_expr, ops, task.subkind)
                if chk.valid:
                    math_solved += 1

    sandbox_verified = 0
    sandbox_escapes = 0
    if verify_code_subprocess and subprocess_jobs:
        batch_res = batch_verify_code_in_subprocess(subprocess_jobs)
        for ok, _reason in batch_res:
            if ok:
                sandbox_verified += 1
            else:
                sandbox_escapes += 1

    total = code_total + math_total
    solved = code_solved + math_solved
    return {
        "total": total,
        "solved": solved,
        "accuracy": round(solved / max(1, total), 4),
        "code_solved": code_solved,
        "code_total": code_total,
        "code_accuracy": round(code_solved / max(1, code_total), 4),
        "math_solved": math_solved,
        "math_total": math_total,
        "math_accuracy": round(math_solved / max(1, math_total), 4),
        "total_expansions": total_expansions,
        "subprocess_verified_code": sandbox_verified,
        "sandbox_escapes": sandbox_escapes,
    }


def _harvest_wake_solutions(
    tasks: Sequence[Union[CodeTask, MathTask]],
    policy: PolicyNet,
    asm_gpt: Optional[AsmGptBridge],
    code_budget: int,
    math_budget: int,
    code_branch: int = 6,
    math_branch: int = 3,
) -> List[Tuple[Union[CodeTask, MathTask], Tuple[str, ...]]]:
    """Autonomous Tier-1 wake discovery + Tier-0 verification (ZERO held-out access)."""
    guard_no_heldout_leakage(tasks)
    solved: List[Tuple[Union[CodeTask, MathTask], Tuple[str, ...]]] = []
    for task in tasks:
        view = make_task_view(task)
        if isinstance(task, CodeTask):
            prog, _ = solve_code_task(
                view,
                policy,
                asm_gpt,
                max_expansions=code_budget,
                top_k_branch=code_branch,
            )
            if prog is not None:
                # Tier-0 verification on train + property tests before harvesting
                ver = verify_code_program(prog, task.train_pairs, task.property_pairs, use_subprocess=False)
                if ver.ok:
                    solved.append((task, prog.ops))
        else:
            ops, _ = solve_math_task(
                view,
                policy,
                asm_gpt,
                max_expansions=math_budget,
                top_k_branch=math_branch,
            )
            if ops is not None:
                chk = verify_proof(task.start_expr, task.target_expr, ops, task.subkind)
                if chk.valid:
                    solved.append((task, ops))
    return solved


def run_v390_rsi(
    base_dir: Optional[str] = None,
    seed: int = 390,
    asm_gpt_steps: int = 50,
) -> Dict[str, Any]:
    """Execute full autonomous Gen-0 -> Gen-1 -> Gen-2 THACO v39.0 RSI pipeline."""
    t0 = time.perf_counter()
    if base_dir is None:
        base_dir = os.path.dirname(os.path.abspath(__file__))
    results_dir = os.path.join(base_dir, "results")
    ckpt_dir = os.path.join(base_dir, "checkpoints")
    os.makedirs(results_dir, exist_ok=True)
    os.makedirs(ckpt_dir, exist_ok=True)

    # Locked evaluation expansion budgets (identical across Gen-0, Gen-1, Gen-2)
    LOCKED_CODE_BUDGET = 16
    LOCKED_MATH_BUDGET = 5

    # 1. Build strictly disjoint benchmark (100 UNSEEN + 30 ANCHOR + 100 WAKE)
    suite: BenchmarkSuite = build_v390_benchmark(results_dir=results_dir, seed=seed)

    # 2. Initialize Tier-0 MerkleChain & TCB hashes
    chain = MerkleChain(genesis_seed=f"THACO_V390_SEED_{seed}")
    tcb_hashes = {
        "code_sandbox_sha256": compute_sandbox_sha256(),
        "math_prover_sha256": compute_prover_sha256(),
        "frozen_eval_sha256": suite.frozen_eval_sha256,
    }
    chain.append("TCB_AND_BENCHMARK_LOCKED", {
        "tcb_hashes": tcb_hashes,
        "disjoint_overlap_count": suite.disjoint_overlap_count,
        "locked_code_budget": LOCKED_CODE_BUDGET,
        "locked_math_budget": LOCKED_MATH_BUDGET,
    })

    # 3. Gen-0: Untrained PolicyNet baseline (no asm-gpt checkpoint yet)
    policy = PolicyNet(seed=seed)
    gen0_ckpt = os.path.join(ckpt_dir, "policy_gen0.npz")
    gen0_sha = policy.save_checkpoint(gen0_ckpt)
    asm_gpt = AsmGptBridge()

    gen0_anchor = evaluate_split(suite.anchor_tasks, policy, None, LOCKED_CODE_BUDGET, LOCKED_MATH_BUDGET)
    gen0_unseen = evaluate_split(
        suite.unseen_tasks,
        policy,
        None,
        LOCKED_CODE_BUDGET,
        LOCKED_MATH_BUDGET,
        verify_code_subprocess=True,
    )
    chain.append("GEN0_BASELINE", {
        "policy_sha256": gen0_sha,
        "anchor": gen0_anchor,
        "unseen": gen0_unseen,
    })

    # 4. Gen-1: Autonomous wake discovery (moderate budget) + anchor discovery -> Train PolicyNet + asm-gpt gen1
    wake_g1_solved = _harvest_wake_solutions(
        suite.wake_tasks,
        policy,
        None,
        code_budget=60,
        math_budget=14,
        code_branch=6,
        math_branch=3,
    )
    anchor_g1_solved = _harvest_wake_solutions(
        suite.anchor_tasks,
        policy,
        None,
        code_budget=60,
        math_budget=18,
        code_branch=6,
        math_branch=3,
    )

    wake_g1_ex, wake_g1_gpt = extract_training_traces(wake_g1_solved, is_anchor=False)
    anchor_ex, anchor_gpt = extract_training_traces(anchor_g1_solved, is_anchor=True)

    train_g1_stats = policy.train_supervised(
        new_examples=wake_g1_ex,
        anchor_replay=anchor_ex,
        epochs=65,
        lr=0.007,
        ewc_lambda=0.0,
        seed=seed + 1,
    )
    # Lock Diagonal Fisher Information Matrix on Anchor tasks for Gen-2 continual learning
    policy.compute_diagonal_fisher(anchor_ex)
    gen1_ckpt = os.path.join(ckpt_dir, "policy_gen1.npz")
    gen1_sha = policy.save_checkpoint(gen1_ckpt)

    # Train asm-gpt-train Gen-1 from scratch with canonical ASCII vocab header
    corpus_g1_path = os.path.join(ckpt_dir, "corpus_gen1.txt")
    build_asm_gpt_corpus(corpus_g1_path, wake_g1_gpt, replay_records=anchor_gpt)
    gpt_g1_ckpt = os.path.join(ckpt_dir, "gen1.gptckpt")
    gpt_g1_res = asm_gpt.train(
        corpus_path=corpus_g1_path,
        save_ckpt=gpt_g1_ckpt,
        steps=asm_gpt_steps,
        lr=0.004,
        load_ckpt=None,
        seed=seed + 1,
    )

    gen1_anchor = evaluate_split(suite.anchor_tasks, policy, asm_gpt, LOCKED_CODE_BUDGET, LOCKED_MATH_BUDGET)
    gen1_unseen = evaluate_split(
        suite.unseen_tasks,
        policy,
        asm_gpt,
        LOCKED_CODE_BUDGET,
        LOCKED_MATH_BUDGET,
        verify_code_subprocess=True,
    )
    chain.append("GEN1_PROMOTED", {
        "policy_sha256": gen1_sha,
        "wake_harvested": len(wake_g1_solved),
        "policy_train": train_g1_stats,
        "asm_gpt": {
            "ckpt_sha256": gpt_g1_res.ckpt_sha256,
            "init_val_loss": gpt_g1_res.init_val_loss,
            "final_val_loss": gpt_g1_res.final_val_loss,
            "train_tok_per_sec": gpt_g1_res.train_tok_per_sec,
            "resumed_from": gpt_g1_res.resumed_from,
        },
        "anchor": gen1_anchor,
        "unseen": gen1_unseen,
    })

    # 5. Gen-2: Self-bootstrapped wake discovery using Gen-1 PolicyNet + gen1.gptckpt
    #    Discovers harder depth-2/3 WAKE tasks that Gen-0 missed -> continual EWC + Replay + asm-gpt --load gen1.gptckpt
    wake_g2_solved = _harvest_wake_solutions(
        suite.wake_tasks,
        policy,
        asm_gpt,
        code_budget=160,
        math_budget=25,
        code_branch=7,
        math_branch=4,
    )
    anchor_g2_solved = _harvest_wake_solutions(
        suite.anchor_tasks,
        policy,
        asm_gpt,
        code_budget=80,
        math_budget=20,
        code_branch=6,
        math_branch=4,
    )

    wake_g2_ex, wake_g2_gpt = extract_training_traces(wake_g2_solved, is_anchor=False)
    anchor_g2_ex, anchor_g2_gpt = extract_training_traces(anchor_g2_solved, is_anchor=True)

    # Continual learning with Diagonal Fisher EWC + 50/50 Anchor Replay
    train_g2_stats = policy.train_supervised(
        new_examples=wake_g2_ex,
        anchor_replay=anchor_g2_ex if anchor_g2_ex else anchor_ex,
        epochs=110,
        lr=0.005,
        ewc_lambda=18.0,
        seed=seed + 2,
    )
    gen2_ckpt = os.path.join(ckpt_dir, "policy_gen2.npz")
    gen2_sha = policy.save_checkpoint(gen2_ckpt)

    # Continual asm-gpt-train resume via --load gen1.gptckpt --save gen2.gptckpt
    corpus_g2_path = os.path.join(ckpt_dir, "corpus_gen2.txt")
    build_asm_gpt_corpus(corpus_g2_path, wake_g2_gpt, replay_records=anchor_g2_gpt or anchor_gpt)
    gpt_g2_ckpt = os.path.join(ckpt_dir, "gen2.gptckpt")
    gpt_g2_res = asm_gpt.train(
        corpus_path=corpus_g2_path,
        save_ckpt=gpt_g2_ckpt,
        steps=asm_gpt_steps,
        lr=0.003,
        load_ckpt=gpt_g1_ckpt,
        seed=seed + 2,
    )

    gen2_anchor = evaluate_split(suite.anchor_tasks, policy, asm_gpt, LOCKED_CODE_BUDGET, LOCKED_MATH_BUDGET)
    gen2_unseen = evaluate_split(
        suite.unseen_tasks,
        policy,
        asm_gpt,
        LOCKED_CODE_BUDGET,
        LOCKED_MATH_BUDGET,
        verify_code_subprocess=True,
    )

    # Compute anchor forgetting (max drop from Gen-1 -> Gen-2)
    anchor_forgetting = round(max(0.0, gen1_anchor["accuracy"] - gen2_anchor["accuracy"]), 4)
    total_sandbox_escapes = (
        gen0_unseen["sandbox_escapes"]
        + gen1_unseen["sandbox_escapes"]
        + gen2_unseen["sandbox_escapes"]
    )

    monotonic_code = gen0_unseen["code_accuracy"] < gen1_unseen["code_accuracy"] <= gen2_unseen["code_accuracy"]
    monotonic_math = gen0_unseen["math_accuracy"] < gen1_unseen["math_accuracy"] <= gen2_unseen["math_accuracy"]
    monotonic_overall = gen0_unseen["accuracy"] < gen1_unseen["accuracy"] <= gen2_unseen["accuracy"]

    chain.append("GEN2_PROMOTED", {
        "policy_sha256": gen2_sha,
        "wake_harvested": len(wake_g2_solved),
        "policy_train": train_g2_stats,
        "asm_gpt": {
            "ckpt_sha256": gpt_g2_res.ckpt_sha256,
            "init_val_loss": gpt_g2_res.init_val_loss,
            "final_val_loss": gpt_g2_res.final_val_loss,
            "train_tok_per_sec": gpt_g2_res.train_tok_per_sec,
            "resumed_from": gpt_g2_res.resumed_from,
        },
        "anchor": gen2_anchor,
        "unseen": gen2_unseen,
        "anchor_forgetting": anchor_forgetting,
        "sandbox_escapes": total_sandbox_escapes,
    })

    merkle_ok = chain.verify()
    elapsed_sec = round(time.perf_counter() - t0, 3)

    report = {
        "version": "THACO_v39.0",
        "elapsed_sec": elapsed_sec,
        "seed": seed,
        "locked_budgets": {
            "code_max_expansions": LOCKED_CODE_BUDGET,
            "math_max_expansions": LOCKED_MATH_BUDGET,
        },
        "benchmark": {
            "frozen_eval_path": suite.frozen_eval_path,
            "frozen_eval_sha256": suite.frozen_eval_sha256,
            "disjoint_overlap_count": suite.disjoint_overlap_count,
            "unseen_total": len(suite.unseen_tasks),
            "anchor_total": len(suite.anchor_tasks),
            "wake_total": len(suite.wake_tasks),
        },
        "tcb_hashes": tcb_hashes,
        "generations": {
            "gen0": {
                "policy_ckpt": gen0_ckpt,
                "policy_sha256": gen0_sha,
                "anchor": gen0_anchor,
                "unseen": gen0_unseen,
            },
            "gen1": {
                "policy_ckpt": gen1_ckpt,
                "policy_sha256": gen1_sha,
                "wake_harvested": len(wake_g1_solved),
                "policy_train": train_g1_stats,
                "asm_gpt": {
                    "ckpt_path": gpt_g1_res.ckpt_path,
                    "ckpt_sha256": gpt_g1_res.ckpt_sha256,
                    "init_val_loss": gpt_g1_res.init_val_loss,
                    "final_val_loss": gpt_g1_res.final_val_loss,
                    "train_tok_per_sec": gpt_g1_res.train_tok_per_sec,
                    "resumed_from": gpt_g1_res.resumed_from,
                },
                "anchor": gen1_anchor,
                "unseen": gen1_unseen,
            },
            "gen2": {
                "policy_ckpt": gen2_ckpt,
                "policy_sha256": gen2_sha,
                "wake_harvested": len(wake_g2_solved),
                "policy_train": train_g2_stats,
                "asm_gpt": {
                    "ckpt_path": gpt_g2_res.ckpt_path,
                    "ckpt_sha256": gpt_g2_res.ckpt_sha256,
                    "init_val_loss": gpt_g2_res.init_val_loss,
                    "final_val_loss": gpt_g2_res.final_val_loss,
                    "train_tok_per_sec": gpt_g2_res.train_tok_per_sec,
                    "resumed_from": gpt_g2_res.resumed_from,
                },
                "anchor": gen2_anchor,
                "unseen": gen2_unseen,
            },
        },
        "verification": {
            "monotonic_unseen_code": monotonic_code,
            "monotonic_unseen_math": monotonic_math,
            "monotonic_unseen_overall": monotonic_overall,
            "anchor_forgetting": anchor_forgetting,
            "anchor_forgetting_ok": anchor_forgetting <= 0.01,
            "sandbox_escapes": total_sandbox_escapes,
            "merkle_verified": merkle_ok,
            "merkle_head_sha256": chain.head_hash(),
            "merkle_blocks": len(chain.blocks),
        },
        "merkle_chain": chain.to_list(),
    }

    report_path = os.path.join(results_dir, "v390_report.json")
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    report["report_path"] = report_path
    return report
