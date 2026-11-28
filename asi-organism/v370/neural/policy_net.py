"""Native NumPy FP32 Policy MLP (32 -> 64 -> 20) with AdamW, Diagonal Fisher EWC, and Replay."""

from __future__ import annotations

import hashlib
import os
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from ..dsl import ALL_OPS, GRID_OPS, OP_TO_IDX, SEQ_OPS
from .features import FEATURE_DIM

HIDDEN_DIM = 64
NUM_OPS = len(ALL_OPS)  # 20


@dataclass
class TrainingExample:
    features: np.ndarray  # shape (32,), float32
    op_idx: int
    domain: str
    is_anchor: bool = False


class PolicyNet:
    """2-layer FP32 Policy MLP (32 -> 64 -> 20) with AdamW + Diagonal Fisher EWC."""

    def __init__(self, seed: int = 370) -> None:
        rng = np.random.default_rng(seed)
        # He / Xavier initialization
        self.W1 = (rng.standard_normal((FEATURE_DIM, HIDDEN_DIM)) * np.sqrt(2.0 / FEATURE_DIM)).astype(np.float32)
        self.b1 = np.zeros(HIDDEN_DIM, dtype=np.float32)
        self.W2 = (rng.standard_normal((HIDDEN_DIM, NUM_OPS)) * np.sqrt(1.0 / HIDDEN_DIM)).astype(np.float32)
        self.b2 = np.zeros(NUM_OPS, dtype=np.float32)

        # AdamW state
        self._reset_optimizer()

        # EWC anchor state (previous consolidated weights + diagonal Fisher)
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
    def _domain_mask(domain: str) -> np.ndarray:
        mask = np.full(NUM_OPS, -1e9, dtype=np.float32)
        ops = GRID_OPS if domain == "GRID" else SEQ_OPS
        for op in ops:
            mask[OP_TO_IDX[op]] = 0.0
        return mask

    def predict_log_probs(self, feat: np.ndarray, domain: str) -> np.ndarray:
        x = feat.reshape(1, -1).astype(np.float32)
        _, _, logits = self.forward_logits(x)
        masked = logits[0] + self._domain_mask(domain)
        m = float(np.max(masked))
        ex = np.exp(masked - m)
        log_probs = (masked - m) - np.log(np.sum(ex) + 1e-12)
        return log_probs.astype(np.float32)

    def compute_diagonal_fisher(self, anchor_examples: Sequence[TrainingExample]) -> Dict[str, np.ndarray]:
        """Compute exact Diagonal Fisher Information Matrix on anchor examples.

        Uses the true Fisher expectation E_{y ~ p(y|x)}[(d log p(y|x) / d theta)^2]
        so well-fitted anchor tasks retain strong curvature protection during continual updates.
        """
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

            # Sum over valid domain classes weighted by p(y|x)
            valid_ops = GRID_OPS if ex.domain == "GRID" else SEQ_OPS
            for op in valid_ops:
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
        epochs: int = 80,
        batch_size: int = 32,
        lr: float = 0.008,
        weight_decay: float = 1e-3,
        ewc_lambda: float = 0.0,
        seed: int = 370,
    ) -> Dict[str, float]:
        """Train PolicyNet with AdamW + optional Diagonal Fisher EWC + 50/50 Anchor/New Replay."""
        rng = np.random.default_rng(seed)
        self._reset_optimizer()

        if not new_examples and not anchor_replay:
            return {"final_loss": 0.0, "ewc_penalty": 0.0, "num_examples": 0}

        # Build 50/50 balanced replay pool if anchor_replay is provided
        pool: List[TrainingExample] = list(new_examples)
        if anchor_replay:
            target_replay = max(len(new_examples), len(anchor_replay))
            rep_idx = rng.integers(0, len(anchor_replay), size=target_replay)
            pool.extend(anchor_replay[i] for i in rep_idx)

        X_all = np.stack([e.features for e in pool], axis=0).astype(np.float32)
        y_all = np.asarray([e.op_idx for e in pool], dtype=np.int64)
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

                # Add Diagonal Fisher EWC quadratic penalty gradient
                ewc_loss = 0.0
                if ewc_lambda > 0.0 and self.ewc_anchor is not None and self.ewc_fisher is not None:
                    for k, p in self.params().items():
                        diff = p - self.ewc_anchor[k]
                        f_diag = self.ewc_fisher[k]
                        grads[k] = grads[k] + (ewc_lambda * f_diag * diff)
                        ewc_loss += float(0.5 * ewc_lambda * np.sum(f_diag * diff * diff))
                final_ewc = ewc_loss

                # AdamW update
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

    def load_checkpoint(self, path: str) -> str:
        with open(path, "rb") as f:
            sha = hashlib.sha256(f.read()).hexdigest()
        data = np.load(path)
        self.W1 = data["W1"].astype(np.float32)
        self.b1 = data["b1"].astype(np.float32)
        self.W2 = data["W2"].astype(np.float32)
        self.b2 = data["b2"].astype(np.float32)
        return sha
