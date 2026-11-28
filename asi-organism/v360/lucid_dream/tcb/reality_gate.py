"""Self-hashed Trusted Computing Base (TCB) Reality Gate for Lucid Dreaming.

Enforces:
1. Self-hash integrity (`tcb_sha256` over canonical bytes of reality_gate.py + perception_cache.py).
2. Hard zero-leakage (`TaskView` excludes `test_outputs`; `REAL_HELDOUT` rejected in Tier-1).
3. Single-eval, fail-early, pure verification with structured `Residual` diagnostics.
4. Merkle receipt chain with strict dream-vs-reality separation.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict
from enum import Enum
import hashlib
import json
import pathlib
import time
from typing import Any, Callable, Sequence

from .perception_cache import (
    DEFAULT_CACHE,
    PerceptionCache,
    copy_grid,
    grid_hash,
    grid_shape,
    to_rows,
)


class TCBError(RuntimeError):
    """Base error for Trusted Computing Base violations."""


class TCBLeakageError(TCBError):
    """Raised when held-out data leaks into Tier-1 or dream traces forge reality."""


class TCBPurityError(TCBError):
    """Raised when a candidate skill mutates its input grid in place."""


class TCBTamperError(TCBError):
    """Raised when TCB source bytes or Merkle chain integrity fails verification."""


class Provenance(str, Enum):
    DREAM_SYNTH = "DREAM_SYNTH"
    DREAM_COUNTERFACTUAL = "DREAM_COUNTERFACTUAL"
    REAL_TRAIN = "REAL_TRAIN"
    REAL_HELDOUT = "REAL_HELDOUT"


_DREAM_PROVENANCES = frozenset({Provenance.DREAM_SYNTH, Provenance.DREAM_COUNTERFACTUAL})
_TCB_DIR = pathlib.Path(__file__).resolve().parent
_TCB_FILES = ("reality_gate.py", "perception_cache.py")


def compute_tcb_sha256(tcb_dir: pathlib.Path | None = None) -> str:
    """Compute canonical SHA-256 over the TCB source files."""
    base = tcb_dir or _TCB_DIR
    h = hashlib.sha256()
    for fname in _TCB_FILES:
        data = (base / fname).read_bytes().replace(b"\r\n", b"\n")
        h.update(fname.encode("utf-8"))
        h.update(b"\0")
        h.update(data)
        h.update(b"\0")
    return h.hexdigest()


def verify_tcb_integrity(expected_sha256: str, tcb_dir: pathlib.Path | None = None) -> str:
    """Verify TCB files match `expected_sha256`; raise `TCBTamperError` on mismatch."""
    actual = compute_tcb_sha256(tcb_dir)
    if actual != expected_sha256:
        raise TCBTamperError(
            f"TCB integrity mismatch: expected {expected_sha256[:16]}..., got {actual[:16]}..."
        )
    return actual


@dataclass(frozen=True)
class TaskView:
    """Zero-leakage task view: exposes train pairs and test inputs, NEVER test outputs."""

    task_id: str
    train_pairs: tuple[tuple[Any, Any], ...]
    test_inputs: tuple[Any, ...] = ()
    provenance: Provenance = Provenance.REAL_TRAIN

    @staticmethod
    def from_raw(
        task_id: str,
        train_pairs: Sequence[tuple[Any, Any]],
        test_inputs: Sequence[Any] = (),
        provenance: Provenance = Provenance.REAL_TRAIN,
    ) -> "TaskView":
        return TaskView(
            task_id=str(task_id),
            train_pairs=tuple((copy_grid(a), copy_grid(b)) for a, b in train_pairs),
            test_inputs=tuple(copy_grid(x) for x in test_inputs),
            provenance=provenance,
        )

    def content_hash(self) -> str:
        h = hashlib.sha256()
        h.update(self.task_id.encode("utf-8"))
        h.update(self.provenance.value.encode("utf-8"))
        for a, b in self.train_pairs:
            h.update(grid_hash(a).encode("ascii"))
            h.update(grid_hash(b).encode("ascii"))
        return h.hexdigest()


@dataclass(frozen=True)
class Residual:
    """Structured failure diagnostic for residual-driven dreaming."""

    shape_delta: tuple[int, int]
    palette_extra: tuple[int, ...]
    palette_missing: tuple[int, ...]
    hamming_ratio: float
    bbox_delta: tuple[int, int, int, int]
    obj_count_delta: int
    failed_pair_idx: int
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class VerifyResult:
    passed: bool
    eval_calls: int
    elapsed_sec: float
    residual: Residual | None
    tcb_sha256: str
    provenance: Provenance


def _nonbg_bbox(lat: dict[str, Any]) -> tuple[int, int, int, int]:
    objs = lat["objs4"]
    if not objs:
        return (0, 0, 0, 0)
    r0 = min(o["bbox"][0] for o in objs)
    r1 = max(o["bbox"][1] for o in objs)
    c0 = min(o["bbox"][2] for o in objs)
    c1 = max(o["bbox"][3] for o in objs)
    return (r0, r1, c0, c1)


def _compute_residual(
    pred: Any, target: Any, pair_idx: int, cache: PerceptionCache
) -> Residual:
    ph, pw = grid_shape(pred)
    th, tw = grid_shape(target)
    shape_delta = (ph - th, pw - tw)
    plat = cache.perceive(pred)
    tlat = cache.perceive(target)

    p_pal = set(plat["palette"])
    t_pal = set(tlat["palette"])
    palette_extra = tuple(sorted(p_pal - t_pal))
    palette_missing = tuple(sorted(t_pal - p_pal))

    if shape_delta == (0, 0) and th > 0 and tw > 0:
        prows = to_rows(pred)
        trows = to_rows(target)
        mismatches = sum(
            1 for r in range(th) for c in range(tw) if prows[r][c] != trows[r][c]
        )
        hamming_ratio = round(mismatches / (th * tw), 6)
    else:
        hamming_ratio = 1.0

    pbb = _nonbg_bbox(plat)
    tbb = _nonbg_bbox(tlat)
    bbox_delta = (pbb[0] - tbb[0], pbb[1] - tbb[1], pbb[2] - tbb[2], pbb[3] - tbb[3])
    obj_count_delta = len(plat["objs4"]) - len(tlat["objs4"])

    return Residual(
        shape_delta=shape_delta,
        palette_extra=palette_extra,
        palette_missing=palette_missing,
        hamming_ratio=hamming_ratio,
        bbox_delta=bbox_delta,
        obj_count_delta=obj_count_delta,
        failed_pair_idx=pair_idx,
    )


def _grids_equal(a: Any, b: Any) -> bool:
    return to_rows(a) == to_rows(b)


def verify_train(
    fn: Callable[[Any], Any],
    task_view: TaskView,
    cache: PerceptionCache | None = None,
    tcb_sha256: str | None = None,
    compute_residual: bool = True,
) -> VerifyResult:
    """Tier-1 verifier: single-eval, fail-early, pure, zero-leakage.

    Sorts train pairs by ascending H*W, invokes `fn(copy(inp))` strictly once per pair,
    checks purity (no input mutation), and short-circuits:
    shape_match -> color_histogram_match -> exact_cell_equal.
    """
    if task_view.provenance == Provenance.REAL_HELDOUT:
        raise TCBLeakageError("REAL_HELDOUT tasks are forbidden inside Tier-1 verify_train()")

    t0 = time.perf_counter()
    pcache = cache if cache is not None else DEFAULT_CACHE
    tcb_sha = tcb_sha256 if tcb_sha256 is not None else compute_tcb_sha256()

    indexed_pairs = [
        (idx, a, b, grid_shape(a)[0] * grid_shape(a)[1])
        for idx, (a, b) in enumerate(task_view.train_pairs)
    ]
    indexed_pairs.sort(key=lambda item: item[3])

    eval_calls = 0
    for idx, inp, target, _ in indexed_pairs:
        inp_copy = copy_grid(inp)
        pre_hash = grid_hash(inp_copy)
        eval_calls += 1
        try:
            pred = fn(inp_copy)
        except Exception as exc:
            res = (
                Residual(
                    shape_delta=(0, 0),
                    palette_extra=(),
                    palette_missing=(),
                    hamming_ratio=1.0,
                    bbox_delta=(0, 0, 0, 0),
                    obj_count_delta=0,
                    failed_pair_idx=idx,
                    error=f"{type(exc).__name__}: {exc}",
                )
                if compute_residual
                else None
            )
            return VerifyResult(
                passed=False,
                eval_calls=eval_calls,
                elapsed_sec=time.perf_counter() - t0,
                residual=res,
                tcb_sha256=tcb_sha,
                provenance=task_view.provenance,
            )

        if grid_hash(inp_copy) != pre_hash:
            raise TCBPurityError(
                f"Skill mutated input grid in place on task={task_view.task_id} pair={idx}"
            )

        # Short-circuit 1: shape_match
        if grid_shape(pred) != grid_shape(target):
            res = _compute_residual(pred, target, idx, pcache) if compute_residual else None
            return VerifyResult(False, eval_calls, time.perf_counter() - t0, res, tcb_sha, task_view.provenance)

        # Short-circuit 2: color_histogram_match (lightweight pred count vs cached target counts)
        tlat = pcache.perceive(target)
        prows = to_rows(pred)
        pcounts: dict[int, int] = {}
        for row in prows:
            for v in row:
                pcounts[v] = pcounts.get(v, 0) + 1
        if pcounts != tlat["counts"]:
            res = _compute_residual(pred, target, idx, pcache) if compute_residual else None
            return VerifyResult(False, eval_calls, time.perf_counter() - t0, res, tcb_sha, task_view.provenance)

        # Short-circuit 3: exact_cell_equal
        if prows != to_rows(target):
            res = _compute_residual(pred, target, idx, pcache) if compute_residual else None
            return VerifyResult(False, eval_calls, time.perf_counter() - t0, res, tcb_sha, task_view.provenance)

    return VerifyResult(
        passed=True,
        eval_calls=eval_calls,
        elapsed_sec=time.perf_counter() - t0,
        residual=None,
        tcb_sha256=tcb_sha,
        provenance=task_view.provenance,
    )


def verify_heldout(
    fn: Callable[[Any], Any],
    test_inputs: Sequence[Any],
    test_outputs: Sequence[Any],
) -> tuple[bool, int]:
    """Tier-0 reality gate for held-out test pairs (strictly outside Tier-1 search)."""
    if len(test_inputs) != len(test_outputs):
        raise ValueError("test_inputs and test_outputs length mismatch")
    calls = 0
    for inp, expected in zip(test_inputs, test_outputs):
        inp_copy = copy_grid(inp)
        pre_hash = grid_hash(inp_copy)
        calls += 1
        try:
            pred = fn(inp_copy)
        except Exception:
            return False, calls
        if grid_hash(inp_copy) != pre_hash:
            raise TCBPurityError("Skill mutated held-out test input in place")
        if grid_shape(pred) != grid_shape(expected) or not _grids_equal(pred, expected):
            return False, calls
    return True, calls


@dataclass(frozen=True)
class MerkleReceipt:
    index: int
    prev_hash: str
    payload_hash: str
    tcb_sha256: str
    provenance: str
    receipt_kind: str
    receipt_hash: str
    payload: dict[str, Any]


class MerkleChain:
    """Append-only Merkle receipt chain with strict dream-vs-reality separation."""

    GENESIS = "0" * 64

    def __init__(self, expected_tcb_sha256: str | None = None) -> None:
        self.tcb_sha256 = expected_tcb_sha256 or compute_tcb_sha256()
        self.receipts: list[MerkleReceipt] = []

    @staticmethod
    def _hash_payload(payload: dict[str, Any]) -> str:
        raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(raw).hexdigest()

    @staticmethod
    def _hash_receipt(
        index: int,
        prev_hash: str,
        payload_hash: str,
        tcb_sha256: str,
        provenance: str,
        receipt_kind: str,
    ) -> str:
        body = f"{index}|{prev_hash}|{payload_hash}|{tcb_sha256}|{provenance}|{receipt_kind}"
        return hashlib.sha256(body.encode("utf-8")).hexdigest()

    def append(
        self,
        receipt_kind: str,
        provenance: Provenance,
        payload: dict[str, Any],
    ) -> MerkleReceipt:
        if receipt_kind == "REAL_SOLVED" and provenance != Provenance.REAL_HELDOUT:
            raise TCBLeakageError(
                f"Lucidity violation: only REAL_HELDOUT may emit REAL_SOLVED (got {provenance.value})"
            )
        prev_hash = self.receipts[-1].receipt_hash if self.receipts else self.GENESIS
        idx = len(self.receipts)
        phash = self._hash_payload(payload)
        rhash = self._hash_receipt(
            idx, prev_hash, phash, self.tcb_sha256, provenance.value, receipt_kind
        )
        rec = MerkleReceipt(
            index=idx,
            prev_hash=prev_hash,
            payload_hash=phash,
            tcb_sha256=self.tcb_sha256,
            provenance=provenance.value,
            receipt_kind=receipt_kind,
            receipt_hash=rhash,
            payload=dict(payload),
        )
        self.receipts.append(rec)
        return rec

    def boot_verify(self, verify_live_tcb: bool = True) -> dict[str, Any]:
        """Re-verify the entire Merkle chain and TCB integrity."""
        live_tcb = compute_tcb_sha256()
        if verify_live_tcb and live_tcb != self.tcb_sha256:
            return {"ok": False, "reason": "tcb_sha256_mismatch", "count": len(self.receipts)}
        prev = self.GENESIS
        for i, rec in enumerate(self.receipts):
            if rec.index != i or rec.prev_hash != prev:
                return {"ok": False, "reason": f"chain_break_at_{i}", "count": len(self.receipts)}
            if rec.tcb_sha256 != self.tcb_sha256:
                return {"ok": False, "reason": f"receipt_tcb_mismatch_at_{i}", "count": len(self.receipts)}
            if rec.receipt_kind == "REAL_SOLVED" and rec.provenance != Provenance.REAL_HELDOUT.value:
                return {"ok": False, "reason": f"lucidity_violation_at_{i}", "count": len(self.receipts)}
            if self._hash_payload(rec.payload) != rec.payload_hash:
                return {"ok": False, "reason": f"payload_tamper_at_{i}", "count": len(self.receipts)}
            expected = self._hash_receipt(
                rec.index,
                rec.prev_hash,
                rec.payload_hash,
                rec.tcb_sha256,
                rec.provenance,
                rec.receipt_kind,
            )
            if rec.receipt_hash != expected:
                return {"ok": False, "reason": f"receipt_hash_tamper_at_{i}", "count": len(self.receipts)}
            prev = rec.receipt_hash
        return {"ok": True, "count": len(self.receipts), "head": prev, "tcb_sha256": self.tcb_sha256}
