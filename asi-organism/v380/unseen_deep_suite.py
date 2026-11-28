"""Frozen 120+ Deep Unseen Generalization Benchmark (depth 3..5) & Optional ARC-AGI-2 Loader.

Splits:
  - 120 UNSEEN held-out tasks (70 Grid + 50 Seq, depth 3..5)
  -  40 ANCHOR tasks          (20 Grid + 20 Seq, depth 1..3)
  - 120 WAKE tasks            (70 Grid + 50 Seq, depth 2..5)

Strict invariants:
  - `disjoint_overlap_count == 0`: exact full-program signature disjointness between
    UNSEEN and (ANCHOR | WAKE).
  - Frozen to `results/eval_frozen_v380_120.json` with SHA-256 receipt.
  - Optional `load_arc_agi_tasks(arc_dir)` for official ARC-AGI-2 JSON evaluation files.
"""

from __future__ import annotations

import glob
import hashlib
import json
import os
import random
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

from v370.dsl import GRID_OPS, SEQ_OPS, Program, Value, to_grid, to_seq
from v370.tcb import Task


@dataclass(frozen=True)
class DeepBenchmarkSuite:
    unseen_tasks: Tuple[Task, ...]
    anchor_tasks: Tuple[Task, ...]
    wake_tasks: Tuple[Task, ...]
    eval_frozen_sha256: str
    disjoint_overlap_count: int
    arc_tasks: Tuple[Task, ...] = ()


_GRID_CANCEL_PAIRS = {
    ("rot90", "rot270"),
    ("rot270", "rot90"),
    ("rot180", "rot180"),
    ("flip_h", "flip_h"),
    ("flip_v", "flip_v"),
    ("transpose", "transpose"),
    ("invert_binary", "invert_binary"),
    ("crop_nonbg", "crop_nonbg"),
    ("gravity_down", "gravity_down"),
    ("tile_2x2", "tile_2x2"),
    ("border_frame", "border_frame"),
}

_SEQ_CANCEL_PAIRS = {
    ("reverse", "reverse"),
    ("abs_val", "abs_val"),
    ("mod5", "mod5"),
    ("diff", "diff"),
    ("cumsum", "cumsum"),
}

# Latent domain compositional motifs (ONLY used by the benchmark generator to emulate
# realistic compositional task distributions; NEVER exposed to Tier-1 learners).
_LATENT_GRID_MOTIFS: Tuple[Tuple[str, ...], ...] = (
    ("crop_nonbg", "gravity_down"),
    ("rot90", "flip_h"),
    ("gravity_down", "recolor_shift"),
    ("flip_v", "transpose"),
    ("crop_nonbg", "rot90", "border_frame"),
    ("recolor_shift", "invert_binary"),
)

_LATENT_SEQ_MOTIFS: Tuple[Tuple[str, ...], ...] = (
    ("scale2", "add1"),
    ("diff", "abs_val"),
    ("reverse", "shift_right"),
    ("cumsum", "mod5"),
    ("abs_val", "scale2", "add1"),
)


def _gen_grid_input(rng: random.Random) -> Value:
    h = rng.randint(4, 6)
    w = rng.randint(4, 6)
    grid = []
    for r in range(h):
        row = []
        for c in range(w):
            if (r == 0 or r == h - 1) and rng.random() < 0.7:
                row.append(0)
            elif rng.random() < 0.55:
                row.append(0)
            else:
                row.append(rng.randint(1, 6))
        grid.append(tuple(row))
    if sum(1 for row in grid for v in row if v != 0) < 2:
        g_list = [list(row) for row in grid]
        g_list[1][1] = rng.randint(1, 5)
        g_list[2][2] = rng.randint(1, 5)
        grid = [tuple(r) for r in g_list]
    return tuple(grid)


def _gen_seq_input(rng: random.Random) -> Value:
    n = rng.randint(6, 9)
    return tuple(rng.randint(-4, 6) for _ in range(n))


def _is_valid_append(domain: str, prefix: Sequence[str], op: str) -> bool:
    cancels = _GRID_CANCEL_PAIRS if domain == "GRID" else _SEQ_CANCEL_PAIRS
    if prefix and (prefix[-1], op) in cancels:
        return False
    if domain == "GRID":
        if op in ("tile_2x2", "border_frame") and op in prefix:
            return False
        if op == "tile_2x2" and "border_frame" in prefix:
            return False
        if op == "border_frame" and "tile_2x2" in prefix:
            return False
    else:
        if op == "diff" and prefix.count("diff") >= 1:
            return False
        if op == "cumsum" and prefix.count("cumsum") >= 2:
            return False
    return True


def _sample_deep_program(
    domain: str,
    depth: int,
    rng: random.Random,
    motif_prob: float = 0.72,
) -> Program:
    ops_pool = GRID_OPS if domain == "GRID" else SEQ_OPS
    motifs = _LATENT_GRID_MOTIFS if domain == "GRID" else _LATENT_SEQ_MOTIFS

    chosen: List[str] = []
    while len(chosen) < depth:
        remaining = depth - len(chosen)
        use_motif = remaining >= 2 and rng.random() < motif_prob
        if use_motif:
            eligible = [m for m in motifs if len(m) <= remaining]
            if eligible:
                cand = rng.choice(eligible)
                ok = True
                temp = list(chosen)
                for op in cand:
                    if not _is_valid_append(domain, temp, op):
                        ok = False
                        break
                    temp.append(op)
                if ok:
                    chosen = temp
                    continue

        # Atomic step fallback
        placed = False
        for _ in range(40):
            op = rng.choice(ops_pool)
            if _is_valid_append(domain, chosen, op):
                chosen.append(op)
                placed = True
                break
        if not placed:
            chosen.append(rng.choice(ops_pool))

    return Program(domain=domain, ops=tuple(chosen[:depth]))


def _build_task_for_program(
    task_id: str,
    split: str,
    prog: Program,
    rng: random.Random,
) -> Optional[Task]:
    train_pairs: List[Tuple[Value, Value]] = []
    test_inputs: List[Value] = []
    test_outputs: List[Value] = []
    changed = 0
    for idx in range(4):
        inp = _gen_grid_input(rng) if prog.domain == "GRID" else _gen_seq_input(rng)
        out = prog.execute(inp)
        if out is None:
            return None
        if out != inp:
            changed += 1
        if idx < 3:
            train_pairs.append((inp, out))
        else:
            test_inputs.append(inp)
            test_outputs.append(out)
    if changed < 3:
        return None
    sig = f"{prog.domain}::{prog.to_compact()}"
    return Task(
        task_id=task_id,
        domain=prog.domain,
        split=split,
        train_pairs=tuple(train_pairs),
        test_inputs=tuple(test_inputs),
        test_outputs=tuple(test_outputs),
        program_ops=prog.ops,
        signature=sig,
    )


def _sample_split_tasks(
    split: str,
    domain: str,
    count: int,
    depths: Sequence[int],
    used_sigs: Set[str],
    rng: random.Random,
    prefix: str,
    motif_prob: float,
) -> List[Task]:
    tasks: List[Task] = []
    attempts = 0
    while len(tasks) < count:
        attempts += 1
        if attempts > count * 300:
            raise RuntimeError(f"Failed to sample {count} unique {split}/{domain} tasks")
        depth = depths[len(tasks) % len(depths)]
        prog = _sample_deep_program(domain, depth, rng, motif_prob=motif_prob)
        sig = f"{domain}::{prog.to_compact()}"
        if sig in used_sigs:
            continue
        task_id = f"{prefix}_{domain.lower()}_{len(tasks):03d}"
        task = _build_task_for_program(task_id, split, prog, rng)
        if task is None:
            continue
        used_sigs.add(sig)
        tasks.append(task)
    return tasks


def _serialize_value(v: Value) -> Any:
    if isinstance(v, tuple) and v and isinstance(v[0], tuple):
        return [list(row) for row in v]
    return list(v)


def _deserialize_value(domain: str, raw: Any) -> Value:
    if domain == "GRID":
        return to_grid(raw)
    return to_seq(raw)


def _serialize_task(t: Task) -> Dict[str, Any]:
    return {
        "task_id": t.task_id,
        "domain": t.domain,
        "split": t.split,
        "train_pairs": [
            [_serialize_value(inp), _serialize_value(out)] for inp, out in t.train_pairs
        ],
        "test_inputs": [_serialize_value(inp) for inp in t.test_inputs],
        "test_outputs": [_serialize_value(out) for out in t.test_outputs],
        "program_ops": list(t.program_ops),
        "signature": t.signature,
    }


def _deserialize_task(d: Dict[str, Any]) -> Task:
    dom = d["domain"]
    return Task(
        task_id=d["task_id"],
        domain=dom,
        split=d["split"],
        train_pairs=tuple(
            (_deserialize_value(dom, p[0]), _deserialize_value(dom, p[1])) for p in d["train_pairs"]
        ),
        test_inputs=tuple(_deserialize_value(dom, x) for x in d["test_inputs"]),
        test_outputs=tuple(_deserialize_value(dom, x) for x in d["test_outputs"]),
        program_ops=tuple(d["program_ops"]),
        signature=d["signature"],
    )


def load_arc_agi_tasks(arc_dir: str, max_tasks: int = 100) -> Tuple[Task, ...]:
    """Load official ARC-AGI / ARC-AGI-2 JSON tasks from a directory as REAL_HELDOUT GRID tasks."""
    if not os.path.isdir(arc_dir):
        raise FileNotFoundError(f"ARC directory not found: {arc_dir}")
    paths = sorted(glob.glob(os.path.join(arc_dir, "*.json")))[:max_tasks]
    tasks: List[Task] = []
    for p in paths:
        with open(p, "r", encoding="utf-8") as f:
            data = json.load(f)
        train_pairs = tuple((to_grid(pair["input"]), to_grid(pair["output"])) for pair in data.get("train", []))
        test_list = data.get("test", [])
        test_inputs = tuple(to_grid(pair["input"]) for pair in test_list)
        test_outputs = tuple(to_grid(pair["output"]) for pair in test_list if "output" in pair)
        if not train_pairs or not test_inputs or len(test_outputs) != len(test_inputs):
            continue
        stem = os.path.splitext(os.path.basename(p))[0]
        tasks.append(
            Task(
                task_id=f"arc_{stem}",
                domain="GRID",
                split="REAL_HELDOUT",
                train_pairs=train_pairs,
                test_inputs=test_inputs,
                test_outputs=test_outputs,
                program_ops=(),
                signature=f"ARC::{stem}",
            )
        )
    return tuple(tasks)


def generate_or_load_deep_suite(
    frozen_path: str,
    seed: int = 380001,
    force_regenerate: bool = False,
    arc_dir: Optional[str] = None,
) -> DeepBenchmarkSuite:
    """Generate deterministic strictly disjoint deep benchmark (depth 3..5) & freeze with SHA-256."""
    arc_tasks = load_arc_agi_tasks(arc_dir) if arc_dir else ()

    if os.path.exists(frozen_path) and not force_regenerate:
        with open(frozen_path, "rb") as f:
            raw_bytes = f.read()
        sha = hashlib.sha256(raw_bytes).hexdigest()
        payload = json.loads(raw_bytes.decode("utf-8"))
        unseen = tuple(_deserialize_task(d) for d in payload["unseen_tasks"])
        anchor = tuple(_deserialize_task(d) for d in payload["anchor_tasks"])
        wake = tuple(_deserialize_task(d) for d in payload["wake_tasks"])
        overlap = len({t.signature for t in unseen} & ({t.signature for t in anchor} | {t.signature for t in wake}))
        assert overlap == 0, f"Disjointness violated: overlap={overlap}"
        return DeepBenchmarkSuite(
            unseen_tasks=unseen,
            anchor_tasks=anchor,
            wake_tasks=wake,
            eval_frozen_sha256=sha,
            disjoint_overlap_count=overlap,
            arc_tasks=arc_tasks,
        )

    rng = random.Random(seed)
    used_sigs: Set[str] = set()

    # 1. 120 DEEP UNSEEN held-out tasks (70 Grid + 50 Seq, depth 3..5)
    unseen_grid = _sample_split_tasks(
        split="REAL_HELDOUT",
        domain="GRID",
        count=70,
        depths=[3, 3, 4, 4, 5],
        used_sigs=used_sigs,
        rng=rng,
        prefix="unseen_deep",
        motif_prob=0.75,
    )
    unseen_seq = _sample_split_tasks(
        split="REAL_HELDOUT",
        domain="SEQ",
        count=50,
        depths=[3, 3, 4, 4, 5],
        used_sigs=used_sigs,
        rng=rng,
        prefix="unseen_deep",
        motif_prob=0.75,
    )
    unseen = tuple(unseen_grid + unseen_seq)

    # 2. 40 ANCHOR tasks (20 Grid + 20 Seq, depth 1..3)
    anchor_grid = _sample_split_tasks(
        split="ANCHOR",
        domain="GRID",
        count=20,
        depths=[1] * 4 + [2] * 10 + [3] * 6,
        used_sigs=used_sigs,
        rng=rng,
        prefix="anchor",
        motif_prob=0.55,
    )
    anchor_seq = _sample_split_tasks(
        split="ANCHOR",
        domain="SEQ",
        count=20,
        depths=[1] * 4 + [2] * 10 + [3] * 6,
        used_sigs=used_sigs,
        rng=rng,
        prefix="anchor",
        motif_prob=0.55,
    )
    anchor = tuple(anchor_grid + anchor_seq)

    # 3. 120 WAKE tasks (70 Grid + 50 Seq, depth 2..5)
    wake_grid = _sample_split_tasks(
        split="WAKE",
        domain="GRID",
        count=70,
        depths=[2] * 24 + [3] * 26 + [4] * 14 + [5] * 6,
        used_sigs=used_sigs,
        rng=rng,
        prefix="wake",
        motif_prob=0.75,
    )
    wake_seq = _sample_split_tasks(
        split="WAKE",
        domain="SEQ",
        count=50,
        depths=[2] * 18 + [3] * 18 + [4] * 10 + [5] * 4,
        used_sigs=used_sigs,
        rng=rng,
        prefix="wake",
        motif_prob=0.75,
    )
    wake = tuple(wake_grid + wake_seq)

    unseen_sigs = {t.signature for t in unseen}
    anchor_sigs = {t.signature for t in anchor}
    wake_sigs = {t.signature for t in wake}
    overlap = len(unseen_sigs & (anchor_sigs | wake_sigs))
    assert overlap == 0, f"Disjointness assertion failed: overlap={overlap}"
    assert len(unseen) == 120 and len(anchor) == 40 and len(wake) == 120
    assert all(3 <= len(t.program_ops) <= 5 for t in unseen), "All unseen tasks must have depth 3..5"

    payload = {
        "schema": "thaco_v380_eval_frozen_deep_120",
        "seed": seed,
        "depth_range_unseen": [3, 5],
        "counts": {
            "unseen_total": len(unseen),
            "unseen_grid": len(unseen_grid),
            "unseen_seq": len(unseen_seq),
            "anchor_total": len(anchor),
            "wake_total": len(wake),
        },
        "unseen_tasks": [_serialize_task(t) for t in unseen],
        "anchor_tasks": [_serialize_task(t) for t in anchor],
        "wake_tasks": [_serialize_task(t) for t in wake],
    }
    os.makedirs(os.path.dirname(frozen_path), exist_ok=True)
    raw_bytes = json.dumps(payload, indent=2, sort_keys=True).encode("utf-8")
    with open(frozen_path, "wb") as f:
        f.write(raw_bytes)
    sha = hashlib.sha256(raw_bytes).hexdigest()

    return DeepBenchmarkSuite(
        unseen_tasks=unseen,
        anchor_tasks=anchor,
        wake_tasks=wake,
        eval_frozen_sha256=sha,
        disjoint_overlap_count=overlap,
        arc_tasks=arc_tasks,
    )
