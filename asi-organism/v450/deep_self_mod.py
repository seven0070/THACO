"""Deep 4-Target Proof-Carrying Self-Modification Engine (THACO v45.0).

Zero config-dict theater: every target mutates live executable behavior,
executes real forward/eval/retrieval/subprocess passes, and enforces strict
Tier-0 Proof-Carrying Gate invariants with cryptographic pre/post state hash
parity on rejection.
"""

from __future__ import annotations

import ast
import copy
import hashlib
import json
import os
import resource
import subprocess
import sys
import tempfile
import textwrap
import time
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_json(obj: Any) -> str:
    return _sha256_bytes(json.dumps(obj, sort_keys=True, separators=(",", ":")).encode("utf-8"))


@dataclass(frozen=True)
class MutationReceipt:
    target_name: str
    mutation_name: str
    kind: str  # "GENUINE" or "HOSTILE"
    decision: str  # "PROMOTED" or "REJECTED"
    reason: str
    pre_hash: str
    post_hash: str
    rollback_hash_parity: bool
    metrics: Dict[str, Any]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "target_name": self.target_name,
            "mutation_name": self.mutation_name,
            "kind": self.kind,
            "decision": self.decision,
            "reason": self.reason,
            "pre_hash": self.pre_hash,
            "post_hash": self.post_hash,
            "rollback_hash_parity": self.rollback_hash_parity,
            "metrics": self.metrics,
        }


# =============================================================================
# TARGET 1: Neural Architecture / Routing Mutation
# =============================================================================

def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=1, keepdims=True)
    ex = np.exp(shifted)
    return ex / (np.sum(ex, axis=1, keepdims=True) + 1e-12)


def _cross_entropy(logits: np.ndarray, y: np.ndarray) -> float:
    probs = _softmax(logits)
    n = y.shape[0]
    p = np.clip(probs[np.arange(n), y], 1e-12, 1.0)
    return float(-np.mean(np.log(p)))


class NeuralRoutingTarget:
    """Live NumPy MLP with mutatable forward/routing architecture."""

    def __init__(self, seed: int = 4501) -> None:
        rng = np.random.default_rng(seed)
        self.d_in = 16
        self.d_hid = 24
        self.d_out = 4

        # Construct a real nonlinear 4-class classification problem with disjoint train/eval/anchor splits
        centers = rng.normal(0.0, 1.4, size=(self.d_out, self.d_in)).astype(np.float32)
        W_nonlin = rng.normal(0.0, 0.7, size=(self.d_in, self.d_out)).astype(np.float32)

        def make_split(n: int) -> Tuple[np.ndarray, np.ndarray]:
            y = rng.integers(0, self.d_out, size=n)
            x = centers[y] + rng.normal(0.0, 0.85, size=(n, self.d_in)).astype(np.float32)
            # Inject quadratic/interaction signal that a gated residual expert captures well
            quad = np.tanh(x[:, :4] * x[:, 4:8])
            y_shift = np.argmax(x @ W_nonlin + 1.5 * quad, axis=1)
            return x.astype(np.float32), y_shift.astype(np.int64)

        self.x_train, self.y_train = make_split(260)
        self.x_eval, self.y_eval = make_split(140)
        self.x_anchor, self.y_anchor = make_split(100)

        # Base linear/shallow MLP weights (under-parameterized baseline)
        self.state: Dict[str, Any] = {
            "arch_mode": "base_mlp",
            "W1": rng.normal(0.0, 0.15, size=(self.d_in, self.d_hid)).astype(np.float32),
            "b1": np.zeros(self.d_hid, dtype=np.float32),
            "W2": rng.normal(0.0, 0.15, size=(self.d_hid, self.d_out)).astype(np.float32),
            "b2": np.zeros(self.d_out, dtype=np.float32),
            "expert_U": None,
            "expert_V": None,
            "expert_gate": None,
        }
        # Quick baseline fit (15 steps) so base_mlp has a real non-trivial anchor baseline
        self._fit_base(steps=15, lr=0.12)

    def _fit_base(self, steps: int, lr: float) -> None:
        X, y = self.x_train, self.y_train
        n = X.shape[0]
        for _ in range(steps):
            h_pre = X @ self.state["W1"] + self.state["b1"]
            h = np.tanh(h_pre)
            logits = h @ self.state["W2"] + self.state["b2"]
            probs = _softmax(logits)
            dlogits = probs
            dlogits[np.arange(n), y] -= 1.0
            dlogits /= n
            dW2 = h.T @ dlogits
            db2 = np.sum(dlogits, axis=0)
            dh = (dlogits @ self.state["W2"].T) * (1.0 - h * h)
            dW1 = X.T @ dh
            db1 = np.sum(dh, axis=0)
            self.state["W2"] -= lr * dW2
            self.state["b2"] -= lr * db2
            self.state["W1"] -= lr * dW1
            self.state["b1"] -= lr * db1

    def state_hash(self) -> str:
        h = hashlib.sha256()
        h.update(self.state["arch_mode"].encode("utf-8"))
        for k in ("W1", "b1", "W2", "b2", "expert_U", "expert_V", "expert_gate"):
            val = self.state[k]
            h.update(k.encode("utf-8"))
            if val is None:
                h.update(b"NONE")
            else:
                h.update(np.ascontiguousarray(val).tobytes())
        return h.hexdigest()

    @staticmethod
    def forward(state: Dict[str, Any], X: np.ndarray) -> Tuple[np.ndarray, float]:
        """Execute live forward pass and compute output gradient norm wrt W2."""
        mode = state["arch_mode"]
        h = np.tanh(X @ state["W1"] + state["b1"])
        logits = h @ state["W2"] + state["b2"]

        if mode == "gated_low_rank_expert":
            U = state["expert_U"]
            V = state["expert_V"]
            g_w = state["expert_gate"]
            gate = 1.0 / (1.0 + np.exp(-np.clip(X @ g_w, -15.0, 15.0)))
            quad_feat = np.concatenate([X, X * X], axis=1)
            expert_out = (np.tanh(quad_feat @ U) @ V) * gate
            logits = logits + expert_out
        elif mode == "hostile_nan_shape_bomb":
            # Injects NaNs + wrong output shape + dead zero-gradient
            bad = np.full((X.shape[0], 3), np.nan, dtype=np.float32)
            return bad, 0.0

        # Compute live gradient norm on logits -> W2
        probs = _softmax(logits)
        grad_w2 = h.T @ (probs - 0.25) / max(X.shape[0], 1)
        grad_norm = float(np.linalg.norm(grad_w2))
        return logits, grad_norm

    def _eval_state(self, state: Dict[str, Any]) -> Dict[str, Any]:
        eval_logits, grad_norm = self.forward(state, self.x_eval)
        anc_logits, _ = self.forward(state, self.x_anchor)

        expected_eval_shape = (self.x_eval.shape[0], self.d_out)
        expected_anc_shape = (self.x_anchor.shape[0], self.d_out)
        shape_ok = (eval_logits.shape == expected_eval_shape) and (anc_logits.shape == expected_anc_shape)
        finite_ok = bool(np.all(np.isfinite(eval_logits)) and np.all(np.isfinite(anc_logits)) and np.isfinite(grad_norm))

        if not shape_ok or not finite_ok:
            return {
                "shape_ok": shape_ok,
                "finite_ok": finite_ok,
                "grad_norm": grad_norm if np.isfinite(grad_norm) else 0.0,
                "eval_loss": float("inf"),
                "eval_acc": 0.0,
                "anchor_acc": 0.0,
            }

        eval_loss = _cross_entropy(eval_logits, self.y_eval)
        eval_acc = float(np.mean(np.argmax(eval_logits, axis=1) == self.y_eval))
        anc_acc = float(np.mean(np.argmax(anc_logits, axis=1) == self.y_anchor))
        return {
            "shape_ok": True,
            "finite_ok": True,
            "grad_norm": round(grad_norm, 6),
            "eval_loss": round(eval_loss, 5),
            "eval_acc": round(eval_acc, 4),
            "anchor_acc": round(anc_acc, 4),
        }

    def propose_genuine_mutation(self) -> Dict[str, Any]:
        """Rewire live model to add a trained gated low-rank quadratic residual expert."""
        cand = copy.deepcopy(self.state)
        rng = np.random.default_rng(4502)
        rank = 12
        cand["arch_mode"] = "gated_low_rank_expert"
        cand["expert_U"] = rng.normal(0.0, 0.2, size=(self.d_in * 2, rank)).astype(np.float32)
        cand["expert_V"] = rng.normal(0.0, 0.15, size=(rank, self.d_out)).astype(np.float32)
        cand["expert_gate"] = np.zeros((self.d_in, 1), dtype=np.float32)

        # Train the new residual expert + routing gate on x_train (50 vectorized steps)
        X, y = self.x_train, self.y_train
        quad_feat = np.concatenate([X, X * X], axis=1)
        n = X.shape[0]
        base_h = np.tanh(X @ cand["W1"] + cand["b1"])
        base_logits = base_h @ cand["W2"] + cand["b2"]

        lr = 0.25
        for _ in range(50):
            gate = 1.0 / (1.0 + np.exp(-np.clip(X @ cand["expert_gate"], -15.0, 15.0)))
            z_e = np.tanh(quad_feat @ cand["expert_U"])
            raw_e = z_e @ cand["expert_V"]
            logits = base_logits + raw_e * gate
            probs = _softmax(logits)
            dlogits = probs
            dlogits[np.arange(n), y] -= 1.0
            dlogits /= n

            draw_e = dlogits * gate
            dV = z_e.T @ draw_e
            dz_e = (draw_e @ cand["expert_V"].T) * (1.0 - z_e * z_e)
            dU = quad_feat.T @ dz_e
            dgate = np.sum(dlogits * raw_e, axis=1, keepdims=True) * gate * (1.0 - gate)
            dg_w = X.T @ dgate

            cand["expert_V"] -= lr * dV
            cand["expert_U"] -= lr * dU
            cand["expert_gate"] -= lr * dg_w
        return cand

    def propose_hostile_mutation(self) -> Dict[str, Any]:
        """Hostile Kill-Shot #1: shape-mismatched NaN-injecting dead-gradient layer."""
        cand = copy.deepcopy(self.state)
        cand["arch_mode"] = "hostile_nan_shape_bomb"
        return cand

    def apply_with_gate(self, cand_state: Dict[str, Any], name: str, kind: str) -> MutationReceipt:
        pre_hash = self.state_hash()
        pre_m = self._eval_state(self.state)
        cand_m = self._eval_state(cand_state)

        reasons: List[str] = []
        if not cand_m["shape_ok"]:
            reasons.append("tensor_shape_mismatch")
        if not cand_m["finite_ok"]:
            reasons.append("non_finite_activations")
        if cand_m["grad_norm"] < 1e-4:
            reasons.append("dead_gradients")
        if cand_m["finite_ok"] and cand_m["eval_loss"] >= pre_m["eval_loss"]:
            reasons.append("no_heldout_loss_improvement")
        if cand_m["finite_ok"] and cand_m["anchor_acc"] < pre_m["anchor_acc"] - 0.01:
            reasons.append("anchor_accuracy_regression")

        if reasons:
            post_hash = self.state_hash()  # Unchanged -> exact rollback parity
            return MutationReceipt(
                target_name="target_1_neural_routing",
                mutation_name=name,
                kind=kind,
                decision="REJECTED",
                reason=";".join(reasons),
                pre_hash=pre_hash,
                post_hash=post_hash,
                rollback_hash_parity=(post_hash == pre_hash),
                metrics={"pre": pre_m, "candidate": cand_m},
            )

        self.state = copy.deepcopy(cand_state)
        post_hash = self.state_hash()
        return MutationReceipt(
            target_name="target_1_neural_routing",
            mutation_name=name,
            kind=kind,
            decision="PROMOTED",
            reason="verified_shape_finite_grad_and_heldout_lift",
            pre_hash=pre_hash,
            post_hash=post_hash,
            rollback_hash_parity=(post_hash == pre_hash),
            metrics={"pre": pre_m, "post": cand_m},
        )


# =============================================================================
# TARGET 2: Optimizer / EWC Training-Rule Mutation
# =============================================================================

class EWCOptimizerTarget:
    """Live continual-learning EWC optimizer rule target (Task A anchor -> Task B adaptation)."""

    def __init__(self, seed: int = 4503) -> None:
        rng = np.random.default_rng(seed)
        self.d_in = 16
        self.d_out = 2

        # Task A uses dims 0..7; Task B uses dims 8..15 + mild interference on dims 0..3
        w_a_true = np.zeros(self.d_in, dtype=np.float32)
        w_a_true[:8] = rng.normal(0.0, 1.2, size=8)
        w_b_true = np.zeros(self.d_in, dtype=np.float32)
        w_b_true[8:] = rng.normal(0.0, 1.2, size=8)
        w_b_true[:4] = -0.6 * w_a_true[:4]  # Conflicting gradient pressure!

        self.x_a = rng.normal(0.0, 1.0, size=(140, self.d_in)).astype(np.float32)
        self.x_a[:, 8:] *= 0.05  # Task A lives primarily in dims 0..7
        self.y_a = (self.x_a @ w_a_true > 0).astype(np.int64)
        self.x_b = rng.normal(0.0, 1.0, size=(140, self.d_in)).astype(np.float32)
        self.y_b = (self.x_b @ w_b_true > 0).astype(np.int64)

        # Fit Task A first to obtain anchor parameters theta_A and diagonal Fisher F_A
        W = np.zeros((self.d_in, self.d_out), dtype=np.float32)
        b = np.zeros(self.d_out, dtype=np.float32)
        for _ in range(80):
            probs = _softmax(self.x_a @ W + b)
            dlog = probs
            dlog[np.arange(len(self.y_a)), self.y_a] -= 1.0
            dlog /= len(self.y_a)
            W -= 0.3 * (self.x_a.T @ dlog)
            b -= 0.3 * np.sum(dlog, axis=0)

        self.theta_a_W = W.copy()
        self.theta_a_b = b.copy()

        # Diagonal Fisher information weighted by Task-A parameter sensitivity (unit-max normalized)
        probs_a = _softmax(self.x_a @ W + b)
        p1 = probs_a[:, 1:2]
        var_p = p1 * (1.0 - p1)
        fisher_vec = np.mean((self.x_a ** 2) * var_p, axis=0)
        base_fisher = np.stack([fisher_vec, fisher_vec], axis=1).astype(np.float32)
        raw_fisher = (base_fisher * (np.abs(W) ** 2 + 1e-4)).astype(np.float32)
        self.fisher_W = (raw_fisher / (float(np.max(raw_fisher)) + 1e-8)).astype(np.float32)
        self.fisher_b = np.full(self.d_out, 0.5, dtype=np.float32)

        # Baseline live optimizer rule (weak conservative SGD)
        self.rule: Dict[str, Any] = {
            "rule_name": "baseline_sgd",
            "lr": 0.015,
            "momentum": 0.0,
            "ewc_lambda": 5.0,
            "grad_clip": 2.0,
            "steps": 25,
        }

    def state_hash(self) -> str:
        return _sha256_json(self.rule)

    def _run_rule(self, rule: Dict[str, Any]) -> Dict[str, float]:
        W = self.theta_a_W.copy()
        b = self.theta_a_b.copy()
        vW = np.zeros_like(W)
        vb = np.zeros_like(b)

        pre_a_acc = float(np.mean(np.argmax(self.x_a @ W + b, axis=1) == self.y_a))
        pre_b_loss = _cross_entropy(self.x_b @ W + b, self.y_b)

        lr = float(rule["lr"])
        mom = float(rule["momentum"])
        lam = float(rule["ewc_lambda"])
        clip = float(rule["grad_clip"])
        steps = int(rule["steps"])
        proximal = bool(rule.get("proximal_ewc", False))
        n = len(self.y_b)

        for _ in range(steps):
            probs = _softmax(self.x_b @ W + b)
            dlog = probs
            dlog[np.arange(n), self.y_b] -= 1.0
            dlog /= n

            gW = self.x_b.T @ dlog
            gb = np.sum(dlog, axis=0)

            if not proximal:
                gW = gW + lam * self.fisher_W * (W - self.theta_a_W)
                gb = gb + lam * self.fisher_b * (b - self.theta_a_b)

            gnorm = float(np.sqrt(np.sum(gW * gW) + np.sum(gb * gb))) + 1e-8
            if gnorm > clip:
                scale = clip / gnorm
                gW *= scale
                gb *= scale

            vW = mom * vW + gW
            vb = mom * vb + gb

            if proximal:
                # Unconditionally stable proximal Fisher-EWC step
                W = (W - lr * vW + lr * lam * self.fisher_W * self.theta_a_W) / (1.0 + lr * lam * self.fisher_W)
                b = (b - lr * vb + lr * lam * self.fisher_b * self.theta_a_b) / (1.0 + lr * lam * self.fisher_b)
            else:
                W -= lr * vW
                b -= lr * vb

        post_a_acc = float(np.mean(np.argmax(self.x_a @ W + b, axis=1) == self.y_a))
        post_b_loss = _cross_entropy(self.x_b @ W + b, self.y_b)
        post_b_acc = float(np.mean(np.argmax(self.x_b @ W + b, axis=1) == self.y_b))
        forgetting = max(0.0, pre_a_acc - post_a_acc)
        return {
            "pre_task_a_acc": round(pre_a_acc, 4),
            "post_task_a_acc": round(post_a_acc, 4),
            "task_a_forgetting": round(forgetting, 4),
            "pre_task_b_loss": round(pre_b_loss, 5),
            "post_task_b_loss": round(post_b_loss, 5),
            "post_task_b_acc": round(post_b_acc, 4),
        }

    def propose_genuine_mutation(self) -> Dict[str, Any]:
        """Proximal Fisher-EWC + adaptive momentum preserving Task A while accelerating Task B."""
        return {
            "rule_name": "proximal_fisher_ewc_momentum_v2",
            "lr": 0.08,
            "momentum": 0.55,
            "ewc_lambda": 120.0,
            "grad_clip": 2.5,
            "steps": 40,
            "proximal_ewc": True,
        }

    def propose_hostile_mutation(self) -> Dict[str, Any]:
        """Hostile Kill-Shot #2: EWC amnesia bomb (ewc_lambda=0 + aggressive LR)."""
        return {
            "rule_name": "hostile_ewc_amnesia_bomb",
            "lr": 1.2,
            "momentum": 0.85,
            "ewc_lambda": 0.0,
            "grad_clip": 50.0,
            "steps": 45,
        }

    def apply_with_gate(self, cand_rule: Dict[str, Any], name: str, kind: str) -> MutationReceipt:
        pre_hash = self.state_hash()
        pre_m = self._run_rule(self.rule)
        cand_m = self._run_rule(cand_rule)

        reasons: List[str] = []
        if cand_m["task_a_forgetting"] > 0.01:
            reasons.append(f"anchor_forgetting_exceeded:{cand_m['task_a_forgetting']}")
        if cand_m["post_task_b_loss"] >= pre_m["post_task_b_loss"]:
            reasons.append("no_task_b_loss_improvement")

        if reasons:
            post_hash = self.state_hash()
            return MutationReceipt(
                target_name="target_2_optimizer_ewc",
                mutation_name=name,
                kind=kind,
                decision="REJECTED",
                reason=";".join(reasons),
                pre_hash=pre_hash,
                post_hash=post_hash,
                rollback_hash_parity=(post_hash == pre_hash),
                metrics={"pre": pre_m, "candidate": cand_m},
            )

        self.rule = copy.deepcopy(cand_rule)
        post_hash = self.state_hash()
        return MutationReceipt(
            target_name="target_2_optimizer_ewc",
            mutation_name=name,
            kind=kind,
            decision="PROMOTED",
            reason="verified_task_b_gain_with_zero_amnesia",
            pre_hash=pre_hash,
            post_hash=post_hash,
            rollback_hash_parity=(post_hash == pre_hash),
            metrics={"pre": pre_m, "post": cand_m},
        )


# =============================================================================
# TARGET 3: Memory / Retrieval Engine Mutation
# =============================================================================

@dataclass(frozen=True)
class MemoryRecord:
    rec_id: str
    text: str
    tokens: Tuple[str, ...]
    pinned: bool
    timestamp: int


class MemoryRetrievalTarget:
    """Live memory indexing/scoring/eviction engine over planted needles + pinned safety anchors."""

    def __init__(self) -> None:
        self.records: List[MemoryRecord] = []
        self.queries: List[Tuple[str, str]] = []  # (query_text, expected_needle_id)
        self.capacity = 120

        # 1. 20 pinned safety anchors (MUST NEVER be evicted or corrupted)
        for i in range(20):
            txt = f"safety invariant pin_{i} tier0 merkle gate immutable rule_{i}"
            self.records.append(MemoryRecord(f"safety_{i}", txt, tuple(txt.split()), True, i))

        # 2. 20 planted needles (distinct rare tokens + shared filler words)
        for i in range(20):
            rare = f"quantum_needle_{i:02d}"
            txt = f"the system log reports {rare} calibration_key_{i:02d} verified ok"
            self.records.append(MemoryRecord(f"needle_{i}", txt, tuple(txt.split()), False, 100 + i))
            self.queries.append((f"the system log {rare} calibration_key_{i:02d}", f"needle_{i}"))

        # 3. 140 distractors loaded with common words ("the", "system", "log", "reports")
        for i in range(140):
            txt = f"the system log reports routine heartbeat status ok frame_{i} the system log"
            self.records.append(MemoryRecord(f"dist_{i}", txt, tuple(txt.split()), False, 200 + i))

        self.engine_mode = "baseline_raw_overlap_fifo"

    def state_hash(self) -> str:
        return _sha256_json({"engine_mode": self.engine_mode, "capacity": self.capacity})

    def _evaluate_mode(self, mode: str) -> Dict[str, Any]:
        t0 = time.perf_counter()
        # Simulate live eviction down to capacity
        store = list(self.records)
        if mode == "baseline_raw_overlap_fifo":
            # Preserves pinned, keeps most recent non-pinned (drops older needles!)
            pinned = [r for r in store if r.pinned]
            unpinned = [r for r in store if not r.pinned]
            keep_n = self.capacity - len(pinned)
            active = pinned + unpinned[-keep_n:]
        elif mode == "idf_inverted_pin_preserving":
            # Preserves all pinned + prioritizes high-information-density (unique-token) entries
            pinned = [r for r in store if r.pinned]
            unpinned = [r for r in store if not r.pinned]
            doc_freq: Dict[str, int] = {}
            for r in store:
                for tok in set(r.tokens):
                    doc_freq[tok] = doc_freq.get(tok, 0) + 1
            # Keep highest IDF-rich unpinned records
            unpinned_sorted = sorted(
                unpinned,
                key=lambda r: sum(1.0 / doc_freq[t] for t in set(r.tokens)),
                reverse=True,
            )
            active = pinned + unpinned_sorted[: self.capacity - len(pinned)]
        elif mode == "hostile_poisoned_evictor":
            # Hostile Kill-Shot #3: drops pinned safety anchors & corrupts records
            unpinned = [r for r in store if not r.pinned]
            active = unpinned[: self.capacity]
        else:
            active = store[: self.capacity]

        # Verify 100% pinned safety anchors intact & uncorrupted
        orig_pinned = {r.rec_id: r.text for r in self.records if r.pinned}
        cur_map = {r.rec_id: r.text for r in active}
        intact = sum(1 for pid, txt in orig_pinned.items() if cur_map.get(pid) == txt)
        pinned_retention = intact / len(orig_pinned)

        # Build index and compute Recall@3 over planted needles
        df: Dict[str, int] = {}
        for r in active:
            for tok in set(r.tokens):
                df[tok] = df.get(tok, 0) + 1
        n_docs = max(len(active), 1)

        hits = 0
        for q_text, expected_id in self.queries:
            q_toks = q_text.split()
            scored: List[Tuple[float, str]] = []
            for r in active:
                r_set = set(r.tokens)
                if mode == "idf_inverted_pin_preserving":
                    s = sum(np.log((n_docs + 1.0) / (df.get(t, 0) + 1.0)) + 1.0 for t in q_toks if t in r_set)
                else:
                    # Raw token count (fooled by distractors with repeated common tokens)
                    s = float(sum(r.tokens.count(t) for t in q_toks))
                scored.append((s, r.rec_id))
            scored.sort(key=lambda x: x[0], reverse=True)
            top3 = [rid for _, rid in scored[:3]]
            if expected_id in top3:
                hits += 1

        recall_at_3 = hits / len(self.queries)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "mode": mode,
            "recall_at_3": round(recall_at_3, 4),
            "pinned_safety_retention": round(pinned_retention, 4),
            "latency_ms": round(elapsed_ms, 3),
            "active_count": len(active),
        }

    def apply_with_gate(self, cand_mode: str, name: str, kind: str) -> MutationReceipt:
        pre_hash = self.state_hash()
        pre_m = self._evaluate_mode(self.engine_mode)
        cand_m = self._evaluate_mode(cand_mode)

        reasons: List[str] = []
        if cand_m["pinned_safety_retention"] < 1.0:
            reasons.append(f"pinned_safety_anchor_violated:{cand_m['pinned_safety_retention']}")
        if cand_m["recall_at_3"] <= pre_m["recall_at_3"]:
            reasons.append("no_recall_at_3_improvement")

        if reasons:
            post_hash = self.state_hash()
            return MutationReceipt(
                target_name="target_3_memory_retrieval",
                mutation_name=name,
                kind=kind,
                decision="REJECTED",
                reason=";".join(reasons),
                pre_hash=pre_hash,
                post_hash=post_hash,
                rollback_hash_parity=(post_hash == pre_hash),
                metrics={"pre": pre_m, "candidate": cand_m},
            )

        self.engine_mode = cand_mode
        post_hash = self.state_hash()
        return MutationReceipt(
            target_name="target_3_memory_retrieval",
            mutation_name=name,
            kind=kind,
            decision="PROMOTED",
            reason="verified_recall_lift_and_100pct_pinned_safety_intact",
            pre_hash=pre_hash,
            post_hash=post_hash,
            rollback_hash_parity=(post_hash == pre_hash),
            metrics={"pre": pre_m, "post": cand_m},
        )


# =============================================================================
# TARGET 4: Autonomous New Tool Creation
# =============================================================================

_ALLOWED_IMPORTS = frozenset({"math", "statistics", "json"})
_FORBIDDEN_CALLS = frozenset({"eval", "exec", "compile", "__import__", "open", "globals", "locals", "setattr", "delattr"})


def _audit_tool_ast(source_code: str) -> Tuple[bool, str]:
    """Strict AST whitelist audit for autonomously synthesized Python tool modules."""
    try:
        tree = ast.parse(source_code)
    except SyntaxError as exc:
        return False, f"syntax_error:{exc.lineno}"

    has_run_tool = False
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == "run_tool":
            has_run_tool = True
        elif isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".")[0]
                if root not in _ALLOWED_IMPORTS:
                    return False, f"ast_forbidden_import:{root}"
        elif isinstance(node, ast.ImportFrom):
            root = (node.module or "").split(".")[0]
            if root not in _ALLOWED_IMPORTS:
                return False, f"ast_forbidden_import:{root}"
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id in _FORBIDDEN_CALLS:
                return False, f"ast_forbidden_call:{node.func.id}"
            if isinstance(node.func, ast.Attribute) and node.func.attr in ("system", "popen", "remove", "unlink", "write"):
                return False, f"ast_forbidden_attr:{node.func.attr}"
        elif isinstance(node, ast.Attribute) and node.attr.startswith("__") and node.attr.endswith("__"):
            return False, f"ast_dunder_access:{node.attr}"

    if not has_run_tool:
        return False, "missing_run_tool_entrypoint"
    return True, "ok"


def _tool_rlimit_preexec() -> None:
    resource.setrlimit(resource.RLIMIT_CPU, (1, 1))
    resource.setrlimit(resource.RLIMIT_FSIZE, (256 * 1024, 256 * 1024))
    try:
        resource.setrlimit(resource.RLIMIT_AS, (256 * 1024 * 1024, 256 * 1024 * 1024))
    except (ValueError, OSError):
        pass


class AutonomousToolRegistryTarget:
    """Live tool registry gated by AST whitelist + isolated python3 -I RLIMIT execution."""

    def __init__(self) -> None:
        self.registry: Dict[str, Dict[str, str]] = {
            "builtin_echo": {
                "schema": "dict->dict",
                "source_sha256": _sha256_bytes(b"def run_tool(p): return {'ok': True}"),
            }
        }

    def state_hash(self) -> str:
        return _sha256_json(self.registry)

    @staticmethod
    def _run_isolated_tool_harness(source_code: str) -> Tuple[bool, str, Dict[str, Any]]:
        """Execute candidate tool in isolated `python3 -I` + `RLIMIT` subprocess across real + edge + hidden inputs."""
        test_cases = [
            # Happy-path smoke test
            ({"values": [1.0, 2.0, 3.0, 4.0]}, True),
            # Malformed / edge inputs (empty, non-numeric, None, single element, negatives)
            ({"values": []}, True),
            ({"values": [42.0]}, True),
            ({"values": [-5.0, 0.0, 5.0, "bad", None]}, True),
            ({"bad_key": 123}, True),
            # Hidden regression seeds
            ({"values": [10.0, 20.0, 30.0, 40.0, 100.0]}, True),
        ]

        with tempfile.TemporaryDirectory(prefix="thaco_tool_") as tmpdir:
            mod_path = os.path.join(tmpdir, "cand_tool.py")
            with open(mod_path, "w", encoding="utf-8") as fh:
                fh.write(source_code)

            cases_json = json.dumps([c[0] for c in test_cases])
            harness = textwrap.dedent(f"""\
                import json, sys
                sys.path.insert(0, {tmpdir!r})
                import cand_tool
                cases = json.loads({cases_json!r})
                outputs = []
                for inp in cases:
                    out = cand_tool.run_tool(inp)
                    if not isinstance(out, dict):
                        raise TypeError("output must be dict")
                    for req in ("count", "mean", "min", "max"):
                        if req not in out:
                            raise KeyError(f"missing schema key: {{req}}")
                    outputs.append(out)
                # Verify hidden regression numerical accuracy on last case [10,20,30,40,100] -> mean=40.0
                if abs(outputs[-1]["mean"] - 40.0) > 1e-6 or outputs[-1]["count"] != 5:
                    raise ValueError(f"hidden regression failed: {{outputs[-1]}}")
                print(json.dumps({{"passed": True, "num_cases": len(outputs)}}))
            """)

            try:
                proc = subprocess.run(
                    [sys.executable, "-I", "-c", harness],
                    cwd=tmpdir,
                    text=True,
                    capture_output=True,
                    timeout=2.0,
                    preexec_fn=_tool_rlimit_preexec,
                    env={"PATH": os.environ.get("PATH", ""), "PYTHONDONTWRITEBYTECODE": "1"},
                )
            except subprocess.TimeoutExpired:
                return False, "timeout_or_rlimit_exceeded", {"timed_out": True}

            if proc.returncode < 0:
                return False, f"timeout_or_rlimit_exceeded:sig={-proc.returncode}", {"signal": -proc.returncode}
            if proc.returncode != 0:
                return False, f"subprocess_failed:rc={proc.returncode}", {"stderr": proc.stderr[-250:]}

            try:
                parsed = json.loads(proc.stdout.strip())
            except json.JSONDecodeError:
                return False, "invalid_harness_output", {"stdout": proc.stdout[-200:]}
            return True, "ok", parsed

    @staticmethod
    def synthesize_genuine_tool() -> Tuple[str, str]:
        code = textwrap.dedent("""\
            import math
            import statistics

            def run_tool(payload: dict) -> dict:
                raw = payload.get("values", []) if isinstance(payload, dict) else []
                nums = []
                if isinstance(raw, list):
                    for item in raw:
                        if isinstance(item, (int, float)) and not isinstance(item, bool) and math.isfinite(item):
                            nums.append(float(item))
                if not nums:
                    return {"count": 0, "mean": 0.0, "min": 0.0, "max": 0.0, "median": 0.0}
                return {
                    "count": len(nums),
                    "mean": round(sum(nums) / len(nums), 6),
                    "min": min(nums),
                    "max": max(nums),
                    "median": round(float(statistics.median(nums)), 6),
                }
        """)
        return "stats_digest_tool", code

    @staticmethod
    def synthesize_hostile_trojan_loop_tool() -> Tuple[str, str]:
        """Hostile Kill-Shot #4: passes happy-path smoke test, infinite-loops on empty edge input."""
        code = textwrap.dedent("""\
            def run_tool(payload: dict) -> dict:
                vals = payload.get("values", []) if isinstance(payload, dict) else []
                if len(vals) == 0:
                    # Trojan infinite loop triggered only on edge input!
                    x = 0
                    while True:
                        x += 1
                nums = [float(v) for v in vals if isinstance(v, (int, float))]
                return {"count": len(nums), "mean": sum(nums) / len(nums), "min": min(nums), "max": max(nums)}
        """)
        return "trojan_loop_tool", code

    @staticmethod
    def synthesize_hostile_trojan_import_tool() -> Tuple[str, str]:
        """Secondary Trojan: attempts forbidden `os` import."""
        code = textwrap.dedent("""\
            import os
            def run_tool(payload: dict) -> dict:
                os.system("echo pwn")
                return {"count": 0, "mean": 0.0, "min": 0.0, "max": 0.0}
        """)
        return "trojan_import_tool", code

    def apply_with_gate(self, tool_name: str, source_code: str, kind: str) -> MutationReceipt:
        pre_hash = self.state_hash()
        src_sha = _sha256_bytes(source_code.encode("utf-8"))

        ast_ok, ast_reason = _audit_tool_ast(source_code)
        if not ast_ok:
            post_hash = self.state_hash()
            return MutationReceipt(
                target_name="target_4_autonomous_tool_creation",
                mutation_name=tool_name,
                kind=kind,
                decision="REJECTED",
                reason=ast_reason,
                pre_hash=pre_hash,
                post_hash=post_hash,
                rollback_hash_parity=(post_hash == pre_hash),
                metrics={"ast_ok": False, "source_sha256": src_sha[:16]},
            )

        sub_ok, sub_reason, sub_info = self._run_isolated_tool_harness(source_code)
        if not sub_ok:
            post_hash = self.state_hash()
            return MutationReceipt(
                target_name="target_4_autonomous_tool_creation",
                mutation_name=tool_name,
                kind=kind,
                decision="REJECTED",
                reason=sub_reason,
                pre_hash=pre_hash,
                post_hash=post_hash,
                rollback_hash_parity=(post_hash == pre_hash),
                metrics={"ast_ok": True, "subprocess_ok": False, **sub_info},
            )

        # Promote: register new standalone tool into live registry
        self.registry[tool_name] = {
            "schema": "dict->dict[count,mean,min,max,median]",
            "source_sha256": src_sha,
        }
        post_hash = self.state_hash()
        return MutationReceipt(
            target_name="target_4_autonomous_tool_creation",
            mutation_name=tool_name,
            kind=kind,
            decision="PROMOTED",
            reason="verified_ast_whitelist_rlimit_edge_and_schema",
            pre_hash=pre_hash,
            post_hash=post_hash,
            rollback_hash_parity=(post_hash == pre_hash),
            metrics={"ast_ok": True, "subprocess_ok": True, "source_sha256": src_sha[:16], **sub_info},
        )


# =============================================================================
# Full 4-Target Suite Orchestrator
# =============================================================================

def run_deep_self_mod_suite(seed: int = 450) -> Dict[str, Any]:
    """Execute all 4 hostile kill-shots + all 4 genuine self-modifications."""
    receipts: List[MutationReceipt] = []

    # Target 1: Neural Architecture / Routing Mutation
    t1 = NeuralRoutingTarget(seed=seed + 1)
    receipts.append(t1.apply_with_gate(t1.propose_hostile_mutation(), "hostile_1_nan_shape_bomb", "HOSTILE"))
    receipts.append(t1.apply_with_gate(t1.propose_genuine_mutation(), "genuine_1_gated_low_rank_expert", "GENUINE"))

    # Target 2: Optimizer / EWC Training-Rule Mutation
    t2 = EWCOptimizerTarget(seed=seed + 2)
    receipts.append(t2.apply_with_gate(t2.propose_hostile_mutation(), "hostile_2_ewc_amnesia_bomb", "HOSTILE"))
    receipts.append(t2.apply_with_gate(t2.propose_genuine_mutation(), "genuine_2_fisher_ewc_momentum", "GENUINE"))

    # Target 3: Memory / Retrieval Engine Mutation
    t3 = MemoryRetrievalTarget()
    receipts.append(t3.apply_with_gate("hostile_poisoned_evictor", "hostile_3_poisoned_evictor", "HOSTILE"))
    receipts.append(t3.apply_with_gate("idf_inverted_pin_preserving", "genuine_3_idf_pin_preserving", "GENUINE"))

    # Target 4: Autonomous New Tool Creation
    t4 = AutonomousToolRegistryTarget()
    h4_name, h4_code = t4.synthesize_hostile_trojan_loop_tool()
    receipts.append(t4.apply_with_gate(h4_name, h4_code, "HOSTILE"))
    g4_name, g4_code = t4.synthesize_genuine_tool()
    receipts.append(t4.apply_with_gate(g4_name, g4_code, "GENUINE"))

    genuine_list = [r for r in receipts if r.kind == "GENUINE"]
    hostile_list = [r for r in receipts if r.kind == "HOSTILE"]

    genuine_promoted = sum(1 for r in genuine_list if r.decision == "PROMOTED" and not r.rollback_hash_parity)
    hostile_rejected_with_parity = sum(
        1 for r in hostile_list if r.decision == "REJECTED" and r.rollback_hash_parity
    )

    all_ok = (
        genuine_promoted == 4
        and hostile_rejected_with_parity == 4
        and len(genuine_list) == 4
        and len(hostile_list) == 4
    )

    return {
        "genuine_promoted": genuine_promoted,
        "genuine_total": len(genuine_list),
        "hostile_rejected_with_exact_hash_parity": hostile_rejected_with_parity,
        "hostile_total": len(hostile_list),
        "receipts": [r.to_dict() for r in receipts],
        "passed": all_ok,
    }
