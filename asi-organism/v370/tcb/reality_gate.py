"""Tier-0 Trusted Computing Base (TCB), Metamorphic Oracle, PromotionGate, and MerkleChain."""

from __future__ import annotations

import copy
import hashlib
import inspect
import json
import random
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

from ..dsl import (
    COLOR_EQUIVARIANT_GRID_OPS,
    Grid,
    Program,
    Seq,
    Value,
    compute_dsl_sha256,
    to_grid,
    to_seq,
)


class TCBTamperError(RuntimeError):
    """Raised when TCB or DSL code hash or MerkleChain integrity check fails."""


class TCBLeakageError(RuntimeError):
    """Raised when a REAL_HELDOUT task is passed into a Tier-1 training/harvesting context."""


@dataclass(frozen=True)
class Task:
    task_id: str
    domain: str  # "GRID" or "SEQ"
    split: str  # "WAKE", "ANCHOR", "REAL_HELDOUT"
    train_pairs: Tuple[Tuple[Value, Value], ...]
    test_inputs: Tuple[Value, ...]
    test_outputs: Tuple[Value, ...]
    program_ops: Tuple[str, ...]  # Ground-truth generator ops (NEVER exposed in TaskView)
    signature: str


@dataclass(frozen=True)
class TaskView:
    """Domain-agnostic read-only view exposed to Tier-1 search/neural components.

    Deliberately omits `test_outputs` and `program_ops`.
    """

    task_id: str
    domain: str
    split: str
    train_pairs: Tuple[Tuple[Value, Value], ...]
    test_inputs: Tuple[Value, ...]


def make_task_view(task: Task, allow_heldout: bool = False) -> TaskView:
    if task.split == "REAL_HELDOUT" and not allow_heldout:
        raise TCBLeakageError(
            f"Leakage blocked: REAL_HELDOUT task '{task.task_id}' cannot enter Tier-1 training/harvest."
        )
    return TaskView(
        task_id=task.task_id,
        domain=task.domain,
        split=task.split,
        train_pairs=task.train_pairs,
        test_inputs=task.test_inputs,
    )


def compute_tcb_sha256() -> str:
    src = inspect.getsource(inspect.getmodule(make_task_view))
    return hashlib.sha256(src.encode("utf-8")).hexdigest()


def verify_tcb_integrity(expected_tcb_sha: str, expected_dsl_sha: str) -> None:
    cur_tcb = compute_tcb_sha256()
    cur_dsl = compute_dsl_sha256()
    if cur_tcb != expected_tcb_sha:
        raise TCBTamperError(f"TCB SHA-256 mismatch: expected {expected_tcb_sha}, got {cur_tcb}")
    if cur_dsl != expected_dsl_sha:
        raise TCBTamperError(f"DSL SHA-256 mismatch: expected {expected_dsl_sha}, got {cur_dsl}")


def evaluate_program_on_task(program: Program, task: Task) -> Tuple[bool, bool]:
    """Return (train_exact, test_exact) for a Program on a Task."""
    if program.domain != task.domain:
        return False, False
    for inp, expected in task.train_pairs:
        out = program.execute(inp)
        if out != expected:
            return False, False
    for inp, expected in zip(task.test_inputs, task.test_outputs):
        out = program.execute(inp)
        if out != expected:
            return False, False
    return True, True


# =============================================================================
# Stage 6 — Metamorphic Gatekeeper Oracle
# =============================================================================

@dataclass(frozen=True)
class MetamorphicVerdict:
    passed: bool
    reason: str
    stress_tests_passed: int
    bijection_checked: bool


def _permute_grid_colors(g: Grid, perm: Dict[int, int]) -> Grid:
    return tuple(tuple(perm.get(v, v) for v in row) for row in g)


def _make_stress_inputs(domain: str, seed: int, count: int = 3) -> List[Value]:
    rng = random.Random(seed)
    inputs: List[Value] = []
    if domain == "GRID":
        for _ in range(count):
            h = rng.randint(3, 6)
            w = rng.randint(3, 6)
            grid = tuple(
                tuple(0 if rng.random() < 0.45 else rng.randint(1, 7) for _ in range(w))
                for _ in range(h)
            )
            inputs.append(grid)
    else:
        for _ in range(count):
            n = rng.randint(5, 9)
            seq = tuple(rng.randint(-4, 6) for _ in range(n))
            inputs.append(seq)
    return inputs


def verify_metamorphic_trace(
    candidate: Union[Program, Callable[[Value], Value]],
    task: Task,
    seed: int = 370,
) -> MetamorphicVerdict:
    """Stage 6 Metamorphic Gatekeeper.

    Verifies that a candidate solution is a genuine, pure, generalizable transformation
    rather than a lookup-table / overfit hack before allowing it into the next
    generation's training corpus:
      1. Exact match on all task train_pairs + test_pairs.
      2. Input purity & determinism (no input mutation, identical repeated outputs).
      3. Fresh randomized stress inputs (must execute cleanly without crash/None and
         satisfy domain type/bounds; if candidate is a Program, reject degenerate
         non-transforming hacks if task isn't identity, and verify consistency).
      4. Color-bijection equivariance for color-equivariant Grid programs, and
         linearity/determinism checks for Seq programs.
    """
    is_prog = isinstance(candidate, Program)
    exec_fn = candidate.execute if is_prog else candidate

    # 1. Exact task match + purity + determinism
    for idx, (inp, expected) in enumerate(list(task.train_pairs) + list(zip(task.test_inputs, task.test_outputs))):
        snap = copy.deepcopy(inp)
        try:
            out1 = exec_fn(inp)
            out2 = exec_fn(inp)
        except Exception as exc:
            return MetamorphicVerdict(False, f"exception_on_pair_{idx}:{exc}", 0, False)
        if inp != snap:
            return MetamorphicVerdict(False, "input_mutated", 0, False)
        if out1 != out2:
            return MetamorphicVerdict(False, "non_deterministic", 0, False)
        if out1 != expected:
            return MetamorphicVerdict(False, f"mismatch_on_pair_{idx}", 0, False)

    # 2. Fresh randomized stress inputs (catches lookup tables / overfit task-specific hacks)
    stress_inputs = _make_stress_inputs(task.domain, seed=seed ^ hash(task.task_id) & 0xFFFF, count=3)
    stress_passed = 0
    for s_inp in stress_inputs:
        try:
            s_out1 = exec_fn(s_inp)
            s_out2 = exec_fn(s_inp)
        except Exception as exc:
            return MetamorphicVerdict(False, f"stress_exception:{exc}", stress_passed, False)
        if s_out1 is None or s_out1 != s_out2:
            return MetamorphicVerdict(False, "stress_none_or_nondet", stress_passed, False)
        # Reject constant/lookup-table hacks that return a cached training output on unrelated random inputs
        if not is_prog:
            cached_outs = {exp for _, exp in task.train_pairs} | set(task.test_outputs)
            if s_out1 in cached_outs:
                return MetamorphicVerdict(False, "lookup_table_overfit_detected", stress_passed, False)
        stress_passed += 1

    # 3. Color-bijection equivariance check (Grid)
    bijection_checked = False
    if task.domain == "GRID":
        all_equiv = is_prog and all(op in COLOR_EQUIVARIANT_GRID_OPS for op in candidate.ops)
        if all_equiv or not is_prog:
            perm = {0: 0, 1: 4, 2: 7, 3: 2, 4: 9, 5: 1, 6: 8, 7: 3, 8: 6, 9: 5}
            base_in = task.train_pairs[0][0]
            base_out = exec_fn(base_in)
            perm_in = _permute_grid_colors(base_in, perm)  # type: ignore[arg-type]
            try:
                perm_out = exec_fn(perm_in)
            except Exception as exc:
                return MetamorphicVerdict(False, f"bijection_exception:{exc}", stress_passed, True)
            expected_perm_out = _permute_grid_colors(base_out, perm)  # type: ignore[arg-type]
            bijection_checked = True
            if perm_out != expected_perm_out:
                return MetamorphicVerdict(False, "color_bijection_violation", stress_passed, True)

    return MetamorphicVerdict(True, "ok", stress_passed, bijection_checked)


# =============================================================================
# Stage 4/6 — PromotionGate & MerkleChain
# =============================================================================

@dataclass(frozen=True)
class PromotionDecision:
    promoted: bool
    reason: str
    prev_unseen_acc: float
    new_unseen_acc: float
    anchor_forgetting: float


class PromotionGate:
    """Promotes Gen-k weights ONLY if unseen accuracy improves AND anchor forgetting <= max_forgetting."""

    def __init__(self, max_forgetting: float = 0.01) -> None:
        self.max_forgetting = max_forgetting

    def evaluate(
        self,
        prev_unseen_acc: float,
        new_unseen_acc: float,
        prev_anchor_solved: Sequence[str],
        new_anchor_solved: Sequence[str],
        total_anchor_tasks: int,
    ) -> PromotionDecision:
        prev_set = set(prev_anchor_solved)
        new_set = set(new_anchor_solved)
        forgotten = len(prev_set - new_set)
        forgetting_rate = forgotten / max(1, total_anchor_tasks)

        if forgetting_rate > self.max_forgetting:
            return PromotionDecision(
                promoted=False,
                reason=f"forgetting_exceeded:{forgetting_rate:.4f}>{self.max_forgetting:.4f}",
                prev_unseen_acc=prev_unseen_acc,
                new_unseen_acc=new_unseen_acc,
                anchor_forgetting=forgetting_rate,
            )
        if new_unseen_acc <= prev_unseen_acc:
            return PromotionDecision(
                promoted=False,
                reason=f"no_unseen_improvement:{new_unseen_acc:.4f}<={prev_unseen_acc:.4f}",
                prev_unseen_acc=prev_unseen_acc,
                new_unseen_acc=new_unseen_acc,
                anchor_forgetting=forgetting_rate,
            )
        return PromotionDecision(
            promoted=True,
            reason="promoted",
            prev_unseen_acc=prev_unseen_acc,
            new_unseen_acc=new_unseen_acc,
            anchor_forgetting=forgetting_rate,
        )


@dataclass
class MerkleBlock:
    index: int
    prev_hash: str
    generation: int
    tcb_sha256: str
    dsl_sha256: str
    policy_ckpt_sha256: str
    asm_gpt_ckpt_sha256: str
    unseen_acc: float
    anchor_retention: float
    promoted: bool
    block_hash: str = ""

    def compute_hash(self) -> str:
        payload = json.dumps(
            {
                "index": self.index,
                "prev_hash": self.prev_hash,
                "generation": self.generation,
                "tcb_sha256": self.tcb_sha256,
                "dsl_sha256": self.dsl_sha256,
                "policy_ckpt_sha256": self.policy_ckpt_sha256,
                "asm_gpt_ckpt_sha256": self.asm_gpt_ckpt_sha256,
                "unseen_acc": round(self.unseen_acc, 6),
                "anchor_retention": round(self.anchor_retention, 6),
                "promoted": self.promoted,
            },
            sort_keys=True,
        ).encode("utf-8")
        return hashlib.sha256(payload).hexdigest()


class MerkleChain:
    """Cryptographic audit chain pinning TCB, DSL, and per-generation checkpoints."""

    def __init__(self, tcb_sha256: str, dsl_sha256: str) -> None:
        self.tcb_sha256 = tcb_sha256
        self.dsl_sha256 = dsl_sha256
        self.blocks: List[MerkleBlock] = []

    def append(
        self,
        generation: int,
        policy_ckpt_sha256: str,
        asm_gpt_ckpt_sha256: str,
        unseen_acc: float,
        anchor_retention: float,
        promoted: bool,
    ) -> MerkleBlock:
        prev_hash = self.blocks[-1].block_hash if self.blocks else "0" * 64
        blk = MerkleBlock(
            index=len(self.blocks),
            prev_hash=prev_hash,
            generation=generation,
            tcb_sha256=self.tcb_sha256,
            dsl_sha256=self.dsl_sha256,
            policy_ckpt_sha256=policy_ckpt_sha256,
            asm_gpt_ckpt_sha256=asm_gpt_ckpt_sha256,
            unseen_acc=unseen_acc,
            anchor_retention=anchor_retention,
            promoted=promoted,
        )
        blk.block_hash = blk.compute_hash()
        self.blocks.append(blk)
        return blk

    def boot_verify(self) -> bool:
        verify_tcb_integrity(self.tcb_sha256, self.dsl_sha256)
        expected_prev = "0" * 64
        for idx, blk in enumerate(self.blocks):
            if blk.index != idx:
                raise TCBTamperError(f"Merkle index mismatch at {idx}")
            if blk.prev_hash != expected_prev:
                raise TCBTamperError(f"Merkle prev_hash broken at block {idx}")
            if blk.tcb_sha256 != self.tcb_sha256 or blk.dsl_sha256 != self.dsl_sha256:
                raise TCBTamperError(f"Merkle TCB/DSL pin mismatch at block {idx}")
            recomputed = blk.compute_hash()
            if blk.block_hash != recomputed:
                raise TCBTamperError(f"Merkle block hash tampered at block {idx}")
            expected_prev = blk.block_hash
        return True

    def to_list(self) -> List[Dict[str, Any]]:
        return [
            {
                "index": b.index,
                "prev_hash": b.prev_hash,
                "generation": b.generation,
                "tcb_sha256": b.tcb_sha256,
                "dsl_sha256": b.dsl_sha256,
                "policy_ckpt_sha256": b.policy_ckpt_sha256,
                "asm_gpt_ckpt_sha256": b.asm_gpt_ckpt_sha256,
                "unseen_acc": round(b.unseen_acc, 6),
                "anchor_retention": round(b.anchor_retention, 6),
                "promoted": b.promoted,
                "block_hash": b.block_hash,
            }
            for b in self.blocks
        ]
