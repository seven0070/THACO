"""THACO v47.0 — Mathematical Self-Model (Pure Python 3.12 stdlib, zero external deps).

Implements a lightweight, deterministic, Tier-0-compatible mathematical self-model:
  1. 5-D internal state vector s_t & homeostatic equilibrium s_eq
  2. Online linear-affine self-predictor s_hat_{t+1} = clip_[0,1](W_s s_t + W_a a_t + b)
     with NLMS delta-rule update and self-prediction error eps_t = ||s_t - s_hat_t||_2
  3. Homeostatic KL divergence D_KL(q_t || p_eq) & Variational Free-Energy proxy
     F_t = 0.5 * eps_t^2 + beta * D_KL
  4. Global Workspace competition W_t across TCB-Gate, LoopGovernor,
     AutonomousCoder, and Capabilities
  5. Integration / coupling proxy Phi_proxy over a rolling state window
  6. Closed-loop policy feeding tilde_F_t = 1 - exp(-gamma * F_t) into
     compute_loop_budget(drive) and selecting an actionable directive.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Deque, Dict, List, Optional, Sequence, Tuple

from v470.loop_governor import compute_loop_budget

WORKSPACE_SUBSYSTEMS: Tuple[str, ...] = (
    "TCB-Gate",
    "LoopGovernor",
    "AutonomousCoder",
    "Capabilities",
)

DIRECTIVES: Tuple[str, ...] = (
    "nominal_continue",
    "prefer_cached_skill",
    "escalate_to_teacher",
    "trigger_pivot",
)

_ACTION_DIM = len(DIRECTIVES)
_STATE_DIM = 5
_EPS = 1e-6


def _clamp01(value: float) -> float:
    return max(0.0, min(1.0, float(value)))


def _l2_norm(vec: Sequence[float]) -> float:
    return math.sqrt(sum(v * v for v in vec))


@dataclass(frozen=True)
class InternalState:
    """5-D homeostatic internal state vector s_t in [0, 1]^5."""

    error_rate: float = 0.02
    stall_ratio: float = 0.02
    normalized_latency: float = 0.10
    artifact_completeness: float = 1.00
    skill_reuse_rate: float = 0.50

    def __post_init__(self) -> None:
        object.__setattr__(self, "error_rate", _clamp01(self.error_rate))
        object.__setattr__(self, "stall_ratio", _clamp01(self.stall_ratio))
        object.__setattr__(self, "normalized_latency", _clamp01(self.normalized_latency))
        object.__setattr__(self, "artifact_completeness", _clamp01(self.artifact_completeness))
        object.__setattr__(self, "skill_reuse_rate", _clamp01(self.skill_reuse_rate))

    def to_vector(self) -> Tuple[float, float, float, float, float]:
        return (
            self.error_rate,
            self.stall_ratio,
            self.normalized_latency,
            self.artifact_completeness,
            self.skill_reuse_rate,
        )

    @classmethod
    def from_vector(cls, vec: Sequence[float]) -> "InternalState":
        if len(vec) != _STATE_DIM:
            raise ValueError(f"Expected {_STATE_DIM}-D vector, got {len(vec)}")
        return cls(
            error_rate=vec[0],
            stall_ratio=vec[1],
            normalized_latency=vec[2],
            artifact_completeness=vec[3],
            skill_reuse_rate=vec[4],
        )

    def to_dict(self) -> Dict[str, float]:
        return {
            "error_rate": round(self.error_rate, 4),
            "stall_ratio": round(self.stall_ratio, 4),
            "normalized_latency": round(self.normalized_latency, 4),
            "artifact_completeness": round(self.artifact_completeness, 4),
            "skill_reuse_rate": round(self.skill_reuse_rate, 4),
        }


DEFAULT_EQUILIBRIUM = InternalState(
    error_rate=0.02,
    stall_ratio=0.02,
    normalized_latency=0.10,
    artifact_completeness=1.00,
    skill_reuse_rate=0.50,
)


@dataclass(frozen=True)
class SubsystemSignal:
    """Candidate broadcast signal from an organism subsystem."""

    subsystem: str
    salience: float
    summary: str = ""
    payload: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "salience", max(0.0, float(self.salience)))


@dataclass(frozen=True)
class WorkspaceBroadcast:
    """Winning Global Workspace broadcast W_t."""

    winner: str
    salience: float
    competition_scores: Dict[str, float]
    summary: str = ""
    payload: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "winner": self.winner,
            "salience": round(self.salience, 4),
            "competition_scores": {k: round(v, 4) for k, v in self.competition_scores.items()},
            "summary": self.summary,
        }


@dataclass(frozen=True)
class SelfModelStep:
    """Full output of a single MathematicalSelfModel step."""

    step_index: int
    state: InternalState
    predicted_next: InternalState
    prediction_error: float
    kl_equilibrium: float
    free_energy: float
    normalized_drive: float
    loop_budget: Dict[str, Any]
    phi_proxy: float
    workspace_broadcast: WorkspaceBroadcast
    directive: str

    def to_snapshot(self) -> Dict[str, Any]:
        return {
            "step_index": self.step_index,
            "state": self.state.to_dict(),
            "predicted_next": self.predicted_next.to_dict(),
            "prediction_error": round(self.prediction_error, 4),
            "kl_equilibrium": round(self.kl_equilibrium, 4),
            "free_energy": round(self.free_energy, 4),
            "normalized_drive": round(self.normalized_drive, 4),
            "loop_budget": dict(self.loop_budget),
            "phi_proxy": round(self.phi_proxy, 4),
            "workspace_winner": self.workspace_broadcast.winner,
            "workspace_broadcast": self.workspace_broadcast.to_dict(),
            "directive": self.directive,
        }


def _directive_to_action_vec(directive: str) -> Tuple[float, ...]:
    return tuple(1.0 if d == directive else 0.0 for d in DIRECTIVES)


def _bernoulli_kl_sum(s_vec: Sequence[float], eq_vec: Sequence[float]) -> float:
    """Sum of elementwise Bernoulli KL divergences D_KL(q_i || p_i) >= 0."""
    total = 0.0
    for q_raw, p_raw in zip(s_vec, eq_vec):
        q = max(_EPS, min(1.0 - _EPS, float(q_raw)))
        p = max(_EPS, min(1.0 - _EPS, float(p_raw)))
        total += q * math.log(q / p) + (1.0 - q) * math.log((1.0 - q) / (1.0 - p))
    return max(0.0, total)


def _compute_phi_proxy(history: Sequence[Tuple[float, ...]]) -> float:
    """Rolling-window cross-dimensional coupling proxy in [0.0, 1.0].

    Computes the mean absolute Pearson correlation across all 10 distinct pairs
    of the 5 state dimensions. Constant or mutually independent dimensions yield
    0.0; tightly co-varying trajectories approach 1.0.
    """
    n = len(history)
    if n < 3:
        return 0.0

    means = [sum(row[i] for row in history) / n for i in range(_STATE_DIM)]
    centered = [[row[i] - means[i] for i in range(_STATE_DIM)] for row in history]
    stds = [
        math.sqrt(sum(c[i] * c[i] for c in centered))
        for i in range(_STATE_DIM)
    ]

    pair_corrs: List[float] = []
    for i in range(_STATE_DIM):
        for j in range(i + 1, _STATE_DIM):
            if stds[i] <= 1e-8 or stds[j] <= 1e-8:
                pair_corrs.append(0.0)
            else:
                cov = sum(c[i] * c[j] for c in centered)
                r = abs(cov / (stds[i] * stds[j]))
                pair_corrs.append(min(1.0, max(0.0, r)))

    if not pair_corrs:
        return 0.0
    return _clamp01(sum(pair_corrs) / len(pair_corrs))


class MathematicalSelfModel:
    """Pure-stdlib homeostatic & predictive Mathematical Self-Model."""

    def __init__(
        self,
        equilibrium: InternalState = DEFAULT_EQUILIBRIUM,
        *,
        beta: float = 0.50,
        gamma: float = 1.00,
        learning_rate: float = 0.35,
        window_size: int = 16,
    ) -> None:
        self.equilibrium = equilibrium
        self.beta = float(beta)
        self.gamma = float(gamma)
        self.learning_rate = float(learning_rate)
        self.window_size = max(3, int(window_size))

        # Linear-affine predictor parameters: s_hat_{t+1} = clip(W_s s_t + W_a a_t + b)
        # Initialized to identity dynamics (W_s = I_5, W_a = 0, b = 0).
        self.w_s: List[List[float]] = [
            [1.0 if i == j else 0.0 for j in range(_STATE_DIM)]
            for i in range(_STATE_DIM)
        ]
        self.w_a: List[List[float]] = [
            [0.0 for _ in range(_ACTION_DIM)]
            for _ in range(_STATE_DIM)
        ]
        self.bias: List[float] = [0.0 for _ in range(_STATE_DIM)]

        self._step_index: int = 0
        self._last_state_vec: Optional[Tuple[float, ...]] = None
        self._last_action_vec: Optional[Tuple[float, ...]] = None
        self._last_predicted_vec: Tuple[float, ...] = equilibrium.to_vector()
        self._history: Deque[Tuple[float, ...]] = deque(maxlen=self.window_size)
        self._last_step: Optional[SelfModelStep] = None

        # Initialize with an equilibrium baseline step so snapshot() is always populated.
        self.step(equilibrium)

    def _predict_next_vec(
        self,
        state_vec: Sequence[float],
        action_vec: Sequence[float],
    ) -> Tuple[float, float, float, float, float]:
        out: List[float] = []
        for i in range(_STATE_DIM):
            val = self.bias[i]
            val += sum(self.w_s[i][j] * state_vec[j] for j in range(_STATE_DIM))
            val += sum(self.w_a[i][k] * action_vec[k] for k in range(_ACTION_DIM))
            out.append(_clamp01(val))
        return (out[0], out[1], out[2], out[3], out[4])

    def _lms_update(
        self,
        prev_s: Sequence[float],
        prev_a: Sequence[float],
        target_s: Sequence[float],
        pred_s: Sequence[float],
    ) -> None:
        denom = 1.0 + sum(x * x for x in prev_s) + sum(x * x for x in prev_a)
        eta = self.learning_rate / denom
        for i in range(_STATE_DIM):
            err_i = target_s[i] - pred_s[i]
            for j in range(_STATE_DIM):
                self.w_s[i][j] += eta * err_i * prev_s[j]
            for k in range(_ACTION_DIM):
                self.w_a[i][k] += eta * err_i * prev_a[k]
            self.bias[i] += eta * err_i

    def _default_signals(self, state: InternalState) -> List[SubsystemSignal]:
        return [
            SubsystemSignal(
                subsystem="TCB-Gate",
                salience=0.20 + 0.80 * state.error_rate,
                summary=f"error_rate={state.error_rate:.2f}",
            ),
            SubsystemSignal(
                subsystem="LoopGovernor",
                salience=0.15 + 0.85 * state.stall_ratio,
                summary=f"stall_ratio={state.stall_ratio:.2f}",
            ),
            SubsystemSignal(
                subsystem="AutonomousCoder",
                salience=0.15 + 0.45 * state.skill_reuse_rate + 0.25 * (1.0 - state.normalized_latency),
                summary=f"skill_reuse={state.skill_reuse_rate:.2f}",
            ),
            SubsystemSignal(
                subsystem="Capabilities",
                salience=0.10 + 0.80 * (1.0 - state.artifact_completeness),
                summary=f"completeness={state.artifact_completeness:.2f}",
            ),
        ]

    def _compete_workspace(
        self,
        state: InternalState,
        signals: Optional[Sequence[SubsystemSignal]],
    ) -> WorkspaceBroadcast:
        candidates = list(signals) if signals else self._default_signals(state)
        if not candidates:
            candidates = self._default_signals(state)

        scores: Dict[str, float] = {}
        best: Optional[SubsystemSignal] = None
        for sig in candidates:
            prev = scores.get(sig.subsystem, -1.0)
            if sig.salience > prev:
                scores[sig.subsystem] = sig.salience
            if best is None or sig.salience > best.salience:
                best = sig

        assert best is not None
        return WorkspaceBroadcast(
            winner=best.subsystem,
            salience=best.salience,
            competition_scores=scores,
            summary=best.summary,
            payload=dict(best.payload),
        )

    def _select_directive(
        self,
        state: InternalState,
        budget: Dict[str, Any],
    ) -> str:
        regime = budget.get("regime", "shallow_fast")
        if regime == "deep_deliberative" or state.stall_ratio >= 0.55 or state.error_rate >= 0.70:
            return "trigger_pivot"
        if budget.get("route_to_teacher") or state.error_rate >= 0.35:
            return "escalate_to_teacher"
        if state.skill_reuse_rate < 0.30 and state.normalized_latency >= 0.35:
            return "prefer_cached_skill"
        return "nominal_continue"

    def step(
        self,
        state: InternalState,
        signals: Optional[Sequence[SubsystemSignal]] = None,
    ) -> SelfModelStep:
        s_vec = state.to_vector()
        eq_vec = self.equilibrium.to_vector()

        # 1. Self-prediction error eps_t = ||s_t - s_hat_t||_2
        diff = [s_vec[i] - self._last_predicted_vec[i] for i in range(_STATE_DIM)]
        eps_t = _l2_norm(diff)

        # 2. Online LMS delta-rule update using previous transition (s_{t-1}, a_{t-1}) -> s_t
        if self._last_state_vec is not None and self._last_action_vec is not None:
            self._lms_update(
                self._last_state_vec,
                self._last_action_vec,
                s_vec,
                self._last_predicted_vec,
            )

        # 3. Homeostatic KL divergence & Variational Free-Energy proxy
        kl_eq = _bernoulli_kl_sum(s_vec, eq_vec)
        free_energy = 0.5 * (eps_t * eps_t) + self.beta * kl_eq
        normalized_drive = _clamp01(1.0 - math.exp(-self.gamma * free_energy))

        # 4. Closed-loop budget & directive
        budget = compute_loop_budget(normalized_drive)
        directive = self._select_directive(state, budget)
        action_vec = _directive_to_action_vec(directive)

        # 5. Predict next state s_hat_{t+1}
        pred_next_vec = self._predict_next_vec(s_vec, action_vec)
        predicted_next = InternalState.from_vector(pred_next_vec)

        # 6. Rolling window integration / coupling proxy Phi_proxy
        self._history.append(s_vec)
        phi_proxy = _compute_phi_proxy(list(self._history))

        # 7. Global Workspace competition W_t
        broadcast = self._compete_workspace(state, signals)

        step_obj = SelfModelStep(
            step_index=self._step_index,
            state=state,
            predicted_next=predicted_next,
            prediction_error=eps_t,
            kl_equilibrium=kl_eq,
            free_energy=free_energy,
            normalized_drive=normalized_drive,
            loop_budget=budget,
            phi_proxy=phi_proxy,
            workspace_broadcast=broadcast,
            directive=directive,
        )

        self._step_index += 1
        self._last_state_vec = s_vec
        self._last_action_vec = action_vec
        self._last_predicted_vec = pred_next_vec
        self._last_step = step_obj
        return step_obj

    def snapshot(self) -> Dict[str, Any]:
        if self._last_step is None:
            return self.step(self.equilibrium).to_snapshot()
        return self._last_step.to_snapshot()


def sparse_activation_probe(
    activations: Sequence[float],
    top_k: int = 4,
) -> Dict[str, Any]:
    """Pre-output sparse activation probe (pure stdlib, zero external deps).

    Computes:
      - l1_l2_sparsity: normalized Hoyer sparsity in [0.0, 1.0]
      - top_k_concentration: fraction of L1 mass in top-k activations in [0.0, 1.0]
      - dead_ratio: fraction of near-zero (|a| <= 1e-6) activations in [0.0, 1.0]
      - collapsed: True if activations collapse to all/nearly-all 0 or a single constant
      - anomaly_score: scalar health anomaly score in [0.0, 1.0]
    """
    n = len(activations)
    if n == 0:
        return {
            "l1_l2_sparsity": 0.0,
            "top_k_concentration": 0.0,
            "dead_ratio": 1.0,
            "collapsed": True,
            "anomaly_score": 1.0,
        }

    vals = [float(v) for v in activations]
    abs_vals = [abs(v) for v in vals]
    l1 = sum(abs_vals)
    l2 = math.sqrt(sum(v * v for v in vals))

    if n == 1:
        l1_l2_sparsity = 1.0 if l2 <= 1e-12 else 0.0
    elif l2 <= 1e-12:
        l1_l2_sparsity = 1.0
    else:
        sqrt_n = math.sqrt(n)
        l1_l2_sparsity = _clamp01((sqrt_n - (l1 / l2)) / (sqrt_n - 1.0))

    k = max(1, min(int(top_k), n))
    if l1 <= 1e-12:
        top_k_concentration = 0.0
    else:
        sorted_abs = sorted(abs_vals, reverse=True)
        top_k_concentration = _clamp01(sum(sorted_abs[:k]) / l1)

    dead_count = sum(1 for a in abs_vals if a <= 1e-6)
    dead_ratio = dead_count / float(n)

    mean_v = sum(vals) / float(n)
    std_v = math.sqrt(sum((v - mean_v) ** 2 for v in vals) / float(n))
    constant_collapse = (n >= 2) and (std_v <= 1e-6 * max(1.0, abs(mean_v)))
    near_all_dead = (dead_ratio >= 0.95) or (l2 <= 1e-12)
    near_all_uniform = (n >= 4) and (l1_l2_sparsity <= 0.02)
    collapsed = bool(near_all_dead or constant_collapse or near_all_uniform)

    dead_penalty = max(0.0, (dead_ratio - 0.85) / 0.15)
    dense_penalty = max(0.0, (0.20 - l1_l2_sparsity) / 0.20) if n > 1 else 0.0
    anomaly_score = _clamp01(max(dead_penalty, dense_penalty))
    if collapsed:
        anomaly_score = max(0.85, anomaly_score)
    if near_all_dead or constant_collapse:
        anomaly_score = 1.0

    return {
        "l1_l2_sparsity": round(l1_l2_sparsity, 6),
        "top_k_concentration": round(top_k_concentration, 6),
        "dead_ratio": round(dead_ratio, 6),
        "collapsed": collapsed,
        "anomaly_score": round(anomaly_score, 6),
    }

