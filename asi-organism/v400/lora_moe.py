"""Real Low-Rank LoRA + Learned Switch-Balanced MoE Router + Diagonal Fisher EWC,
plus Parameter-Matched Dense Baseline for Anti-BS Comparison.

Architecture (LoRAMoENet):
  - Frozen shared base projection: W_0 (64 x 64) — strictly immutable during training.
  - E = 4 real low-rank LoRA experts (r = 4, alpha = 8.0, scale = alpha / r = 2.0):
      W_eff_e = W_0 + (alpha / r) * (A_e @ B_e)
  - Learned top-k (k = 2) softmax router: probs = softmax(x @ W_g + b_g)
      (ZERO hardcoded modality checks!)
  - Switch-style load-balancing auxiliary loss: L_aux = coef * E * sum_e (f_e * P_e)
  - Exact analytical backprop + AdamW + Diagonal Fisher EWC + 100%-coverage Anchor Replay.
"""

from __future__ import annotations

import hashlib
import os
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .multimodal_encoder import D_MODEL, NUM_CLASSES, MultimodalSample


def _softmax(x: np.ndarray) -> np.ndarray:
    m = np.max(x, axis=1, keepdims=True)
    ex = np.exp(x - m)
    return ex / (np.sum(ex, axis=1, keepdims=True) + 1e-12)


def _make_frozen_base(d_model: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    mat = rng.standard_normal((d_model, d_model)).astype(np.float32)
    q, _ = np.linalg.qr(mat)
    return (q * 0.6).astype(np.float32)


class LoRAMoENet:
    """Frozen base W_0 + E=4 rank-r LoRA experts + learned top-k Switch-balanced MoE router + EWC."""

    def __init__(
        self,
        d_model: int = D_MODEL,
        num_classes: int = NUM_CLASSES,
        num_experts: int = 4,
        rank: int = 4,
        alpha: float = 4.0,
        top_k: int = 2,
        seed: int = 400,
    ) -> None:
        self.d_model = d_model
        self.num_classes = num_classes
        self.num_experts = num_experts
        self.rank = rank
        self.alpha = alpha
        self.scale = alpha / float(rank)
        self.top_k = top_k

        # Strictly frozen shared base weight W_0
        self.W_0 = _make_frozen_base(d_model, seed=seed)
        self.W_0_sha256 = hashlib.sha256(self.W_0.tobytes()).hexdigest()

        rng = np.random.default_rng(seed + 10)
        # Real low-rank LoRA adapters per expert: A_e (d_model, r), B_e (r, d_model), b_e (d_model,)
        self.A: List[np.ndarray] = [
            (rng.standard_normal((d_model, rank)) * np.sqrt(1.0 / d_model)).astype(np.float32)
            for _ in range(num_experts)
        ]
        self.B: List[np.ndarray] = [
            (rng.standard_normal((rank, d_model)) * 0.05).astype(np.float32)
            for _ in range(num_experts)
        ]
        self.b_exp: List[np.ndarray] = [
            np.zeros(d_model, dtype=np.float32) for _ in range(num_experts)
        ]

        # Learned gating network (NO hardcoded modality routing)
        self.W_g = (rng.standard_normal((d_model, num_experts)) * np.sqrt(1.0 / d_model)).astype(np.float32)
        self.b_g = np.zeros(num_experts, dtype=np.float32)

        # Classification head
        self.W_cls = (rng.standard_normal((d_model, num_classes)) * np.sqrt(1.0 / d_model)).astype(np.float32)
        self.b_cls = np.zeros(num_classes, dtype=np.float32)

        self._reset_optimizer()
        self.ewc_anchor: Optional[Dict[str, np.ndarray]] = None
        self.ewc_fisher: Optional[Dict[str, np.ndarray]] = None

    def trainable_params(self) -> Dict[str, np.ndarray]:
        p: Dict[str, np.ndarray] = {
            "W_g": self.W_g,
            "b_g": self.b_g,
            "W_cls": self.W_cls,
            "b_cls": self.b_cls,
        }
        for e in range(self.num_experts):
            p[f"A_{e}"] = self.A[e]
            p[f"B_{e}"] = self.B[e]
            p[f"b_{e}"] = self.b_exp[e]
        return p

    def num_trainable_params(self) -> int:
        return sum(int(v.size) for v in self.trainable_params().values())

    def effective_weight(self, expert_idx: int) -> np.ndarray:
        """Return effective weight matrix W_eff_e = W_0 + (alpha / r) * (A_e @ B_e)."""
        return self.W_0 + self.scale * (self.A[expert_idx] @ self.B[expert_idx])

    def verify_base_frozen(self) -> bool:
        return hashlib.sha256(self.W_0.tobytes()).hexdigest() == self.W_0_sha256

    def _reset_optimizer(self) -> None:
        self.step_count = 0
        self.m = {k: np.zeros_like(v) for k, v in self.trainable_params().items()}
        self.v = {k: np.zeros_like(v) for k, v in self.trainable_params().items()}

    def forward(
        self, x: np.ndarray
    ) -> Tuple[np.ndarray, Dict[str, object]]:
        """Forward pass using ONLY latent vector `x` (zero modality branching)."""
        bs = x.shape[0]
        router_logits = x @ self.W_g + self.b_g  # (B, E)
        router_probs = _softmax(router_logits)  # (B, E)

        # Top-k sparse gating mask
        topk_idx = np.argsort(router_probs, axis=1)[:, -self.top_k :]
        mask = np.zeros_like(router_probs, dtype=np.float32)
        mask[np.arange(bs)[:, None], topk_idx] = 1.0
        raw_topk = router_probs * mask
        denom = np.sum(raw_topk, axis=1, keepdims=True) + 1e-12
        norm_topk = raw_topk / denom  # (B, E)

        base_out = x @ self.W_0  # (B, D) using strictly frozen W_0
        u_list: List[np.ndarray] = []
        z_list: List[np.ndarray] = []
        h_list: List[np.ndarray] = []
        h_mix = np.zeros((bs, self.d_model), dtype=np.float32)

        for e in range(self.num_experts):
            u_e = x @ self.A[e]  # (B, r)
            z_e = base_out + self.scale * (u_e @ self.B[e]) + self.b_exp[e]  # (B, D)
            h_e = np.maximum(z_e, 0.0)
            u_list.append(u_e)
            z_list.append(z_e)
            h_list.append(h_e)
            h_mix += norm_topk[:, e : e + 1] * h_e

        logits = h_mix @ self.W_cls + self.b_cls  # (B, C)
        cache: Dict[str, object] = {
            "x": x,
            "router_probs": router_probs,
            "mask": mask,
            "denom": denom,
            "norm_topk": norm_topk,
            "u_list": u_list,
            "z_list": z_list,
            "h_list": h_list,
            "h_mix": h_mix,
        }
        return logits, cache

    def probe_hidden(self, x: np.ndarray, top_k: int = 4) -> Dict[str, object]:
        """Extract hidden representation `h_mix` without modifying weights and run sparse_activation_probe."""
        from pathlib import Path
        import sys

        asi_dir = str(Path(__file__).resolve().parents[1])
        if asi_dir not in sys.path:
            sys.path.insert(0, asi_dir)
        from v470.mathematical_self_model import sparse_activation_probe

        x_in = x.reshape(1, -1) if x.ndim == 1 else x
        _, cache = self.forward(x_in.astype(np.float32, copy=False))
        h_mix: np.ndarray = cache["h_mix"]  # type: ignore[assignment]
        vec = h_mix[0] if h_mix.shape[0] == 1 else np.mean(h_mix, axis=0)
        return sparse_activation_probe(vec.tolist(), top_k=top_k)

    def _backward_from_dlogits(
        self,
        dlogits: np.ndarray,
        cache: Dict[str, object],
        aux_balance_coef: float = 0.0,
    ) -> Tuple[Dict[str, np.ndarray], float]:
        x: np.ndarray = cache["x"]  # type: ignore[assignment]
        router_probs: np.ndarray = cache["router_probs"]  # type: ignore[assignment]
        mask: np.ndarray = cache["mask"]  # type: ignore[assignment]
        denom: np.ndarray = cache["denom"]  # type: ignore[assignment]
        norm_topk: np.ndarray = cache["norm_topk"]  # type: ignore[assignment]
        u_list: List[np.ndarray] = cache["u_list"]  # type: ignore[assignment]
        z_list: List[np.ndarray] = cache["z_list"]  # type: ignore[assignment]
        h_list: List[np.ndarray] = cache["h_list"]  # type: ignore[assignment]
        h_mix: np.ndarray = cache["h_mix"]  # type: ignore[assignment]

        bs = x.shape[0]
        grads: Dict[str, np.ndarray] = {}
        grads["W_cls"] = h_mix.T @ dlogits
        grads["b_cls"] = np.sum(dlogits, axis=0)
        dh_mix = dlogits @ self.W_cls.T  # (B, D)

        dnorm_topk = np.zeros_like(norm_topk)
        for e in range(self.num_experts):
            h_e = h_list[e]
            z_e = z_list[e]
            u_e = u_list[e]
            dnorm_topk[:, e] = np.sum(dh_mix * h_e, axis=1)
            dh_e = dh_mix * norm_topk[:, e : e + 1]
            dz_e = dh_e * (z_e > 0.0).astype(np.float32)

            grads[f"B_{e}"] = self.scale * (u_e.T @ dz_e)
            du_e = self.scale * (dz_e @ self.B[e].T)
            grads[f"A_{e}"] = x.T @ du_e
            grads[f"b_{e}"] = np.sum(dz_e, axis=0)

        # Backprop through top-k normalization
        dot_norm = np.sum(dnorm_topk * norm_topk, axis=1, keepdims=True)
        draw_topk = (dnorm_topk - dot_norm) / denom
        drouter_probs = draw_topk * mask

        # Switch-style load-balancing auxiliary loss: L_aux = coef * E * sum_e (f_e * P_e)
        aux_loss = 0.0
        if aux_balance_coef > 0.0:
            top1 = np.argmax(router_probs, axis=1)
            f_e = np.array([float(np.mean(top1 == e)) for e in range(self.num_experts)], dtype=np.float32)
            P_e = np.mean(router_probs, axis=0)
            aux_loss = float(aux_balance_coef * self.num_experts * np.sum(f_e * P_e))
            drouter_probs = drouter_probs + (aux_balance_coef * self.num_experts * f_e[None, :]) / float(bs)

        # Softmax Jacobian
        dot_p = np.sum(drouter_probs * router_probs, axis=1, keepdims=True)
        drouter_logits = router_probs * (drouter_probs - dot_p)
        grads["W_g"] = x.T @ drouter_logits
        grads["b_g"] = np.sum(drouter_logits, axis=0)
        return grads, aux_loss

    def compute_diagonal_fisher(self, anchor_samples: Sequence[MultimodalSample]) -> Dict[str, np.ndarray]:
        """Compute Diagonal Fisher Information Matrix on anchor samples for continual EWC."""
        fisher = {k: np.zeros_like(v) for k, v in self.trainable_params().items()}
        if not anchor_samples:
            return fisher
        for s in anchor_samples:
            x = s.embedding.reshape(1, -1).astype(np.float32)
            logits, cache = self.forward(x)
            probs = _softmax(logits)[0]
            for c in range(self.num_classes):
                p_c = float(probs[c])
                if p_c < 1e-4:
                    continue
                dlogits = probs.copy()
                dlogits[c] -= 1.0
                grads, _ = self._backward_from_dlogits(dlogits.reshape(1, -1), cache, aux_balance_coef=0.0)
                for k, g in grads.items():
                    fisher[k] += p_c * (g * g)
        n = float(len(anchor_samples))
        for k in fisher:
            fisher[k] /= n
        self.ewc_anchor = {k: v.copy() for k, v in self.trainable_params().items()}
        self.ewc_fisher = fisher
        return fisher

    def fit(
        self,
        train_samples: Sequence[MultimodalSample],
        anchor_replay: Sequence[MultimodalSample] = (),
        epochs: int = 65,
        batch_size: int = 32,
        lr: float = 0.008,
        weight_decay: float = 5e-3,
        aux_balance_coef: float = 0.05,
        ewc_lambda: float = 0.0,
        seed: int = 400,
    ) -> Dict[str, float]:
        rng = np.random.default_rng(seed)
        self._reset_optimizer()

        pool: List[MultimodalSample] = list(train_samples)
        if anchor_replay:
            # Deterministic 100% anchor coverage + balanced replay
            pool.extend(anchor_replay)
            extra = len(train_samples) - len(anchor_replay)
            if extra > 0:
                rep_idx = rng.integers(0, len(anchor_replay), size=extra)
                pool.extend(anchor_replay[i] for i in rep_idx)

        X_all = np.stack([s.embedding for s in pool], axis=0).astype(np.float32)
        y_all = np.asarray([s.label for s in pool], dtype=np.int64)
        n = len(pool)
        beta1, beta2, eps = 0.9, 0.999, 1e-8
        final_ce = 0.0
        final_aux = 0.0
        final_ewc = 0.0

        for _epoch in range(epochs):
            perm = rng.permutation(n)
            ep_ce = 0.0
            ep_aux = 0.0
            batches = 0
            for start in range(0, n, batch_size):
                idx = perm[start : start + batch_size]
                xb = X_all[idx]
                yb = y_all[idx]
                bs = len(idx)

                logits, cache = self.forward(xb)
                probs = _softmax(logits)
                ce_loss = float(-np.mean(np.log(probs[np.arange(bs), yb] + 1e-12)))
                ep_ce += ce_loss
                batches += 1

                dlogits = probs.copy()
                dlogits[np.arange(bs), yb] -= 1.0
                dlogits /= float(bs)

                grads, aux_loss = self._backward_from_dlogits(dlogits, cache, aux_balance_coef=aux_balance_coef)
                ep_aux += aux_loss

                ewc_loss = 0.0
                if ewc_lambda > 0.0 and self.ewc_anchor is not None and self.ewc_fisher is not None:
                    for k, p in self.trainable_params().items():
                        diff = p - self.ewc_anchor[k]
                        f_diag = self.ewc_fisher[k]
                        grads[k] = grads[k] + (ewc_lambda * f_diag * diff)
                        ewc_loss += float(0.5 * ewc_lambda * np.sum(f_diag * diff * diff))
                final_ewc = ewc_loss

                self.step_count += 1
                bc1 = 1.0 - beta1 ** self.step_count
                bc2 = 1.0 - beta2 ** self.step_count
                for k, p in self.trainable_params().items():
                    g = grads[k]
                    self.m[k] = beta1 * self.m[k] + (1.0 - beta1) * g
                    self.v[k] = beta2 * self.v[k] + (1.0 - beta2) * (g * g)
                    m_hat = self.m[k] / bc1
                    v_hat = self.v[k] / bc2
                    if k.startswith(("W_", "A_", "B_")):
                        p *= 1.0 - lr * weight_decay
                    p -= lr * m_hat / (np.sqrt(v_hat) + eps)

            final_ce = ep_ce / max(1, batches)
            final_aux = ep_aux / max(1, batches)

        assert self.verify_base_frozen(), "Frozen base W_0 was mutated during training!"
        return {
            "final_ce_loss": round(final_ce, 5),
            "final_aux_balance_loss": round(final_aux, 5),
            "final_ewc_penalty": round(final_ewc, 5),
            "num_examples": n,
        }

    def evaluate(self, samples: Sequence[MultimodalSample]) -> Dict[str, object]:
        X = np.stack([s.embedding for s in samples], axis=0).astype(np.float32)
        y = np.asarray([s.label for s in samples], dtype=np.int64)
        logits, cache = self.forward(X)
        probs = _softmax(logits)
        loss = float(-np.mean(np.log(probs[np.arange(len(y)), y] + 1e-12)))
        preds = np.argmax(logits, axis=1)
        correct_mask = preds == y
        acc = float(np.mean(correct_mask))

        router_probs: np.ndarray = cache["router_probs"]  # type: ignore[assignment]
        top1 = np.argmax(router_probs, axis=1)
        expert_shares = [round(float(np.mean(top1 == e)), 4) for e in range(self.num_experts)]
        max_expert_share = float(max(expert_shares))

        per_mod: Dict[str, Dict[str, float]] = {}
        for mod in ("VISION", "AUDIO", "SYMBOLIC"):
            m_idx = [i for i, s in enumerate(samples) if s.modality == mod]
            if m_idx:
                m_acc = float(np.mean(correct_mask[m_idx]))
                m_loss = float(-np.mean(np.log(probs[m_idx, y[m_idx]] + 1e-12)))
                per_mod[mod] = {
                    "accuracy_pct": round(m_acc * 100.0, 2),
                    "loss": round(m_loss, 5),
                    "count": len(m_idx),
                }

        correct_ids = [s.sample_id for i, s in enumerate(samples) if bool(correct_mask[i])]
        return {
            "loss": round(loss, 5),
            "accuracy_pct": round(acc * 100.0, 2),
            "correct": int(np.sum(correct_mask)),
            "total": len(samples),
            "expert_token_shares": expert_shares,
            "max_expert_share": round(max_expert_share, 4),
            "per_modality": per_mod,
            "correct_ids": correct_ids,
        }

    def save_checkpoint(self, path: str) -> str:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        arrays = {"W_0": self.W_0}
        arrays.update(self.trainable_params())
        np.savez(path, **arrays)
        with open(path, "rb") as f:
            return hashlib.sha256(f.read()).hexdigest()


class DenseBaselineNet:
    """Parameter-matched single Dense adapter baseline on the exact same frozen W_0."""

    def __init__(
        self,
        d_model: int = D_MODEL,
        num_classes: int = NUM_CLASSES,
        adapter_rank: int = 19,  # 64*19*2 + 64 + 64*8 + 8 = 3,016 params (~matches LoRAMoE's 3,084)
        alpha: float = 19.0,
        seed: int = 400,
    ) -> None:
        self.d_model = d_model
        self.num_classes = num_classes
        self.adapter_rank = adapter_rank
        self.scale = alpha / float(adapter_rank)

        self.W_0 = _make_frozen_base(d_model, seed=seed)
        rng = np.random.default_rng(seed + 10)
        self.U = (rng.standard_normal((d_model, adapter_rank)) * np.sqrt(1.0 / d_model)).astype(np.float32)
        self.V = (rng.standard_normal((adapter_rank, d_model)) * 0.05).astype(np.float32)
        self.b = np.zeros(d_model, dtype=np.float32)
        self.W_cls = (rng.standard_normal((d_model, num_classes)) * np.sqrt(1.0 / d_model)).astype(np.float32)
        self.b_cls = np.zeros(num_classes, dtype=np.float32)

    def trainable_params(self) -> Dict[str, np.ndarray]:
        return {"U": self.U, "V": self.V, "b": self.b, "W_cls": self.W_cls, "b_cls": self.b_cls}

    def num_trainable_params(self) -> int:
        return sum(int(v.size) for v in self.trainable_params().values())

    def forward(self, x: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        u = x @ self.U
        z = x @ self.W_0 + self.scale * (u @ self.V) + self.b
        h = np.maximum(z, 0.0)
        logits = h @ self.W_cls + self.b_cls
        return u, z, h, logits

    def fit(
        self,
        train_samples: Sequence[MultimodalSample],
        epochs: int = 65,
        batch_size: int = 32,
        lr: float = 0.008,
        weight_decay: float = 5e-3,
        seed: int = 400,
    ) -> Dict[str, float]:
        rng = np.random.default_rng(seed)
        X_all = np.stack([s.embedding for s in train_samples], axis=0).astype(np.float32)
        y_all = np.asarray([s.label for s in train_samples], dtype=np.int64)
        n = len(train_samples)

        m = {k: np.zeros_like(v) for k, v in self.trainable_params().items()}
        v = {k: np.zeros_like(v) for k, v in self.trainable_params().items()}
        step = 0
        beta1, beta2, eps = 0.9, 0.999, 1e-8
        final_ce = 0.0

        for _epoch in range(epochs):
            perm = rng.permutation(n)
            ep_ce = 0.0
            batches = 0
            for start in range(0, n, batch_size):
                idx = perm[start : start + batch_size]
                xb = X_all[idx]
                yb = y_all[idx]
                bs = len(idx)

                u, z, h, logits = self.forward(xb)
                probs = _softmax(logits)
                ep_ce += float(-np.mean(np.log(probs[np.arange(bs), yb] + 1e-12)))
                batches += 1

                dlogits = probs.copy()
                dlogits[np.arange(bs), yb] -= 1.0
                dlogits /= float(bs)

                grads = {
                    "W_cls": h.T @ dlogits,
                    "b_cls": np.sum(dlogits, axis=0),
                }
                dh = dlogits @ self.W_cls.T
                dz = dh * (z > 0.0).astype(np.float32)
                grads["V"] = self.scale * (u.T @ dz)
                du = self.scale * (dz @ self.V.T)
                grads["U"] = xb.T @ du
                grads["b"] = np.sum(dz, axis=0)

                step += 1
                bc1 = 1.0 - beta1 ** step
                bc2 = 1.0 - beta2 ** step
                for k, p in self.trainable_params().items():
                    g = grads[k]
                    m[k] = beta1 * m[k] + (1.0 - beta1) * g
                    v[k] = beta2 * v[k] + (1.0 - beta2) * (g * g)
                    m_hat = m[k] / bc1
                    v_hat = v[k] / bc2
                    if k in ("U", "V", "W_cls"):
                        p *= 1.0 - lr * weight_decay
                    p -= lr * m_hat / (np.sqrt(v_hat) + eps)
            final_ce = ep_ce / max(1, batches)
        return {"final_ce_loss": round(final_ce, 5), "num_examples": n}

    def evaluate(self, samples: Sequence[MultimodalSample]) -> Dict[str, object]:
        X = np.stack([s.embedding for s in samples], axis=0).astype(np.float32)
        y = np.asarray([s.label for s in samples], dtype=np.int64)
        _, _, _, logits = self.forward(X)
        probs = _softmax(logits)
        loss = float(-np.mean(np.log(probs[np.arange(len(y)), y] + 1e-12)))
        preds = np.argmax(logits, axis=1)
        correct_mask = preds == y
        acc = float(np.mean(correct_mask))
        return {
            "loss": round(loss, 5),
            "accuracy_pct": round(acc * 100.0, 2),
            "correct": int(np.sum(correct_mask)),
            "total": len(samples),
        }
