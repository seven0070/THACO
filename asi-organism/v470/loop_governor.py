"""THACO v47.0 — Tier-0 Immutable Anti-Loop-Stall Governor & Adaptive Recurrent Depth Controller.

TRUST BOUNDARY INVARIANT:
  - Lives strictly INSIDE Tier-0 TCB (deterministic, zero network, zero model calls).
  - Catches Inkling-2-Mini-Uncensored's #1 real-world failure mode (agentic reasoning &
    tool-call looping) in < 2 turns via 3 orthogonal deterministic detectors:
      1. 4-gram Jaccard similarity >= 0.65 against sliding window W=4
      2. Canonical Python AST / tool-call hash repeat in sliding window W=4
      3. Zero-residual / VoI progress stall (r_{t-1} - r_t <= 0 for >= 2 consecutive turns)
  - Forces a structured counterfactual PIVOT banning the repeated AST/tool signature,
    and enforces a hard ceiling (max_pivots=2 -> ABORT) to bound wall-clock time.
  - Exposes `compute_loop_budget(uncertainty)` for metacognitive adaptive recurrent depth.
"""

from __future__ import annotations

import ast
import hashlib
import os
import re
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Set, Tuple

TRUST_TIER = "TIER_0_IMMUTABLE_TCB"

_CODE_FENCE_RE = re.compile(r"```(?:python|py)?\s*(.*?)```", re.DOTALL | re.IGNORECASE)
_TOKEN_RE = re.compile(r"[a-zA-Z0-9_]+")

_PIVOT_STRATEGIES: Tuple[str, ...] = (
    "minimal_repro_bisect",
    "symbolic_dsl_search",
    "counterexample_backward_slice",
)


def compute_governor_sha256() -> str:
    """Return SHA-256 of this Tier-0 governor source file for TCB tamper detection."""
    with open(os.path.abspath(__file__), "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def compute_loop_budget(
    uncertainty: float,
    min_depth: int = 1,
    max_depth: int = 6,
) -> Dict[str, Any]:
    """Metacognitive adaptive recurrent-depth controller.

    Allocates shallow compute for low epistemic uncertainty (easy tasks) and
    deeper recurrent compute only when uncertainty spikes (hard ARC/SWE/proof tasks).
    """
    u = max(0.0, min(1.0, float(uncertainty)))
    span = max(0, int(max_depth) - int(min_depth))
    recurrent_depth = int(round(min_depth + span * (u ** 1.25)))
    recurrent_depth = max(min_depth, min(max_depth, recurrent_depth))

    if u < 0.30:
        regime = "shallow_fast"
        max_turns = 2
        temperature = 0.0
        route_to_teacher = False
    elif u < 0.65:
        regime = "balanced"
        max_turns = 4
        temperature = 0.15
        route_to_teacher = True
    else:
        regime = "deep_deliberative"
        max_turns = 6
        temperature = 0.25
        route_to_teacher = True

    return {
        "uncertainty": round(u, 4),
        "recurrent_depth": recurrent_depth,
        "max_turns": max_turns,
        "temperature": temperature,
        "regime": regime,
        "route_to_teacher": route_to_teacher,
    }


def _extract_ngrams(text: str, n: int = 4) -> Set[Tuple[str, ...]]:
    tokens = [t.lower() for t in _TOKEN_RE.findall(text)]
    if not tokens:
        return set()
    if len(tokens) < n:
        return {tuple(tokens)}
    return {tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1)}


def ngram_jaccard(text_a: str, text_b: str, n: int = 4) -> float:
    """Compute n-gram Jaccard similarity in [0.0, 1.0]."""
    set_a = _extract_ngrams(text_a, n=n)
    set_b = _extract_ngrams(text_b, n=n)
    if not set_a and not set_b:
        return 1.0
    if not set_a or not set_b:
        return 0.0
    inter = len(set_a & set_b)
    union = len(set_a | set_b)
    return inter / float(union) if union > 0 else 0.0


def canonical_ast_hash(text: str) -> str:
    """Hash canonical Python AST (stripped of line/col/comments) or normalized text."""
    blocks = _CODE_FENCE_RE.findall(text)
    candidate = "\n".join(b.strip() for b in blocks if b.strip()) if blocks else text.strip()
    if candidate:
        try:
            tree = ast.parse(candidate)
            dumped = ast.dump(tree, annotate_fields=True, include_attributes=False)
            return hashlib.sha256(dumped.encode("utf-8")).hexdigest()[:24]
        except SyntaxError:
            pass
    norm = " ".join(_TOKEN_RE.findall(candidate.lower()))
    return hashlib.sha256(norm.encode("utf-8")).hexdigest()[:24]


@dataclass(frozen=True)
class TurnSnapshot:
    turn_idx: int
    raw_text: str
    code_ast_hash: str
    residual_error: float
    tool_sig: str = ""
    tokens_spent: int = 128


@dataclass(frozen=True)
class GovernorVerdict:
    status: str  # "OK" | "PIVOT" | "ABORT"
    reason: str
    similarity: float
    residual_delta: float
    voi_score: float
    pivot_directive: str
    pivot_count: int
    banned_ast_hashes: Tuple[str, ...]
    suggested_temperature: float


class LoopStallGovernor:
    """Tier-0 deterministic Anti-Loop-Stall Breaker for agentic reasoning models."""

    def __init__(
        self,
        ngram_n: int = 4,
        jaccard_threshold: float = 0.65,
        window_size: int = 4,
        voi_min: float = 1e-4,
        max_pivots: int = 2,
        base_temperature: float = 0.15,
    ) -> None:
        self.ngram_n = int(ngram_n)
        self.jaccard_threshold = float(jaccard_threshold)
        self.window_size = int(window_size)
        self.voi_min = float(voi_min)
        self.max_pivots = int(max_pivots)
        self.base_temperature = float(base_temperature)

        self.history: List[TurnSnapshot] = []
        self.banned_ast_hashes: List[str] = []
        self.pivot_count: int = 0
        self._non_progress_streak: int = 0

    def reset(self) -> None:
        self.history.clear()
        self.banned_ast_hashes.clear()
        self.pivot_count = 0
        self._non_progress_streak = 0

    def _build_pivot_directive(
        self,
        reason: str,
        ast_hash: str,
        tool_sig: str,
        residual_error: float,
    ) -> str:
        strategy = _PIVOT_STRATEGIES[
            min(self.pivot_count - 1, len(_PIVOT_STRATEGIES) - 1)
        ]
        banned_str = ", ".join(self.banned_ast_hashes[-4:])
        tool_clause = f" and tool_sig='{tool_sig}'" if tool_sig else ""
        return (
            f"[TIER0_COUNTERFACTUAL_PIVOT #{self.pivot_count}] "
            f"Trigger={reason} | Residual={residual_error:.4f}. "
            f"BANNED_AST_HASHES=[{banned_str}]{tool_clause}. "
            f"Do NOT repeat prior reasoning or code structure. "
            f"Switch strategy immediately to `{strategy}` and target the failing residual."
        )

    def observe_turn(
        self,
        raw_text: str,
        residual_error: float,
        tool_sig: str = "",
        tokens_spent: int = 128,
    ) -> GovernorVerdict:
        """Evaluate a reasoning turn and return OK, PIVOT, or ABORT."""
        turn_idx = len(self.history) + 1
        ast_hash = canonical_ast_hash(raw_text)
        res = float(residual_error)
        tok = max(1, int(tokens_spent))

        window = self.history[-self.window_size :]
        max_sim = 0.0
        ast_repeat = False
        for prev in window:
            sim = ngram_jaccard(raw_text, prev.raw_text, n=self.ngram_n)
            if sim > max_sim:
                max_sim = sim
            if prev.code_ast_hash == ast_hash and prev.tool_sig == tool_sig:
                ast_repeat = True

        if self.history:
            prev_res = self.history[-1].residual_error
            residual_delta = prev_res - res
            voi_score = residual_delta / float(tok)
            if residual_delta <= 0.0 or (res > 0.0 and voi_score < self.voi_min):
                self._non_progress_streak += 1
            else:
                self._non_progress_streak = 0
        else:
            residual_delta = 0.0
            voi_score = 0.0
            self._non_progress_streak = 0

        snap = TurnSnapshot(
            turn_idx=turn_idx,
            raw_text=raw_text,
            code_ast_hash=ast_hash,
            residual_error=res,
            tool_sig=tool_sig,
            tokens_spent=tok,
        )
        self.history.append(snap)

        trigger_reason: Optional[str] = None
        if ast_repeat:
            trigger_reason = "LOOP_AST_REPEAT"
        elif max_sim >= self.jaccard_threshold and len(self.history) >= 2:
            trigger_reason = "LOOP_NGRAM_REPEAT"
        elif self._non_progress_streak >= 2 and res > 0.0:
            trigger_reason = "STALL_ZERO_RESIDUAL"

        if trigger_reason is None:
            return GovernorVerdict(
                status="OK",
                reason="PROGRESS_OK",
                similarity=round(max_sim, 4),
                residual_delta=round(residual_delta, 4),
                voi_score=round(voi_score, 6),
                pivot_directive="",
                pivot_count=self.pivot_count,
                banned_ast_hashes=tuple(self.banned_ast_hashes),
                suggested_temperature=round(self.base_temperature, 3),
            )

        if ast_hash not in self.banned_ast_hashes:
            self.banned_ast_hashes.append(ast_hash)

        self.pivot_count += 1
        self._non_progress_streak = 0

        if self.pivot_count > self.max_pivots:
            return GovernorVerdict(
                status="ABORT",
                reason=f"{trigger_reason}_MAX_PIVOTS_EXCEEDED",
                similarity=round(max_sim, 4),
                residual_delta=round(residual_delta, 4),
                voi_score=round(voi_score, 6),
                pivot_directive="[TIER0_ABORT] Max counterfactual pivots exceeded; falling back to THACO local solver.",
                pivot_count=self.pivot_count,
                banned_ast_hashes=tuple(self.banned_ast_hashes),
                suggested_temperature=round(min(0.7, self.base_temperature + 0.15 * self.max_pivots), 3),
            )

        next_temp = round(min(0.7, self.base_temperature + 0.15 * self.pivot_count), 3)
        directive = self._build_pivot_directive(
            reason=trigger_reason,
            ast_hash=ast_hash,
            tool_sig=tool_sig,
            residual_error=res,
        )
        return GovernorVerdict(
            status="PIVOT",
            reason=trigger_reason,
            similarity=round(max_sim, 4),
            residual_delta=round(residual_delta, 4),
            voi_score=round(voi_score, 6),
            pivot_directive=directive,
            pivot_count=self.pivot_count,
            banned_ast_hashes=tuple(self.banned_ast_hashes),
            suggested_temperature=next_temp,
        )


CONTROL_TOKENS: Tuple[str, ...] = (
    "<|message_model|>",
    "<|content_thinking|>",
    "<|end_message|>",
)
_CONTROL_TOKEN_RE = re.compile(r"<\|[a-zA-Z0-9_]+\|>")


@dataclass(frozen=True)
class StreamVerdict:
    abort: bool
    reason: str
    chunks_seen: int = 0
    matched_pattern: str = ""
    repeat_count: int = 0


class StreamingLoopGovernor:
    """Tier-0 real-time token/chunk stream loop breaker for live llama-server decoding.

    Immediately aborts a live token stream on either:
      (a) Repeated special/control tokens (`<|message_model|>`, `<|content_thinking|>`,
          `<|end_message|>`, or any `<|...|>` control tag) appearing >= `max_control_repeats`
          (default 3) times inside the sliding window.
      (b) Repeated n-gram phrases (default 4-gram) appearing >= `max_ngram_repeats`
          (default 3) times inside the sliding window.
    """

    def __init__(
        self,
        control_tokens: Tuple[str, ...] = CONTROL_TOKENS,
        max_control_repeats: int = 3,
        ngram_n: int = 4,
        max_ngram_repeats: int = 3,
        window_chars: int = 2048,
    ) -> None:
        self.control_tokens = tuple(control_tokens)
        self.max_control_repeats = max(2, int(max_control_repeats))
        self.ngram_n = max(2, int(ngram_n))
        self.max_ngram_repeats = max(2, int(max_ngram_repeats))
        self.window_chars = max(128, int(window_chars))

        self._buffer: str = ""
        self.chunks_seen: int = 0
        self.aborted: bool = False
        self.abort_reason: str = ""
        self.matched_pattern: str = ""
        self.repeat_count: int = 0

    def reset(self) -> None:
        self._buffer = ""
        self.chunks_seen = 0
        self.aborted = False
        self.abort_reason = ""
        self.matched_pattern = ""
        self.repeat_count = 0

    def feed_chunk(self, chunk: str) -> StreamVerdict:
        """Inspect a live streamed token/chunk and immediately return StreamVerdict."""
        self.chunks_seen += 1
        if self.aborted:
            return StreamVerdict(
                abort=True,
                reason=self.abort_reason,
                chunks_seen=self.chunks_seen,
                matched_pattern=self.matched_pattern,
                repeat_count=self.repeat_count,
            )

        if chunk:
            self._buffer = (self._buffer + str(chunk))[-self.window_chars :]

        # (a) Detect repeated special/control tokens in the sliding window
        control_counts: Dict[str, int] = {}
        for tok in self.control_tokens:
            cnt = self._buffer.count(tok)
            if cnt > 0:
                control_counts[tok] = cnt
        for match in _CONTROL_TOKEN_RE.findall(self._buffer):
            if match not in control_counts:
                control_counts[match] = self._buffer.count(match)

        for tok, cnt in control_counts.items():
            if cnt >= self.max_control_repeats:
                self.aborted = True
                self.abort_reason = f"STREAM_CONTROL_TOKEN_LOOP:{tok}:count={cnt}"
                self.matched_pattern = tok
                self.repeat_count = cnt
                return StreamVerdict(
                    abort=True,
                    reason=self.abort_reason,
                    chunks_seen=self.chunks_seen,
                    matched_pattern=tok,
                    repeat_count=cnt,
                )

        # (b) Detect repeated n-gram phrases (default 4-gram >= 3 repeats in window)
        # Strip control tags before word n-gram extraction so prose/code loops are isolated cleanly
        clean_window = _CONTROL_TOKEN_RE.sub(" ", self._buffer)
        tokens = [t.lower() for t in _TOKEN_RE.findall(clean_window)]
        if len(tokens) >= self.ngram_n:
            counts: Dict[Tuple[str, ...], int] = {}
            n = self.ngram_n
            for i in range(len(tokens) - n + 1):
                gram = tuple(tokens[i : i + n])
                cnt = counts.get(gram, 0) + 1
                counts[gram] = cnt
                if cnt >= self.max_ngram_repeats:
                    phrase = " ".join(gram)
                    self.aborted = True
                    self.abort_reason = f"STREAM_NGRAM_REPEAT:{phrase}:count={cnt}"
                    self.matched_pattern = phrase
                    self.repeat_count = cnt
                    return StreamVerdict(
                        abort=True,
                        reason=self.abort_reason,
                        chunks_seen=self.chunks_seen,
                        matched_pattern=phrase,
                        repeat_count=cnt,
                    )

        return StreamVerdict(
            abort=False,
            reason="STREAM_OK",
            chunks_seen=self.chunks_seen,
            matched_pattern="",
            repeat_count=0,
        )

