"""CLI runner and empirical benchmark for THACO v36.0 Lucid Dreaming Environment.

Usage (from asi-organism/v360):
    python3 -m lucid_dream.runner --mode dream [--arc-dir PATH] [--tasks id1,id2]
    python3 -m lucid_dream.runner --mode wake  [--arc-dir PATH] [--tasks id1,id2] [--full-gate]
    python3 -m lucid_dream.runner --benchmark  [--arc-dir PATH | --synthetic]
"""
from __future__ import annotations

import argparse
import json
import pathlib
import subprocess
import sys
import time
from typing import Any, Callable

from .dream.consolidator import SkillVault, export_verified_traces
from .dream.dream_space import BUILTIN_SKILLS, generate_synthetic_dreams
from .dream.wake_sleep import WakeSleepEngine
from .tcb.perception_cache import (
    PerceptionCache,
    compute_lattice,
    copy_grid,
    grid_shape,
    to_rows,
)
from .tcb.reality_gate import (
    Provenance,
    TaskView,
    compute_tcb_sha256,
    verify_heldout,
)

V360_DIR = pathlib.Path(__file__).resolve().parent.parent
DEFAULT_ARC_DIR = V360_DIR.parent / "v24" / "data" / "arc"
DEFAULT_OUT_DIR = V360_DIR / "results" / "lucid_dream"


def load_skill_library(cache: PerceptionCache) -> tuple[dict[str, Callable[[Any], Any]], list[str]]:
    """Load BUILTIN_SKILLS and wire arc_v36_skills.V36_SKILLS when numpy is available."""
    skills: dict[str, Callable[[Any], Any]] = {
        name: (lambda g, _f=fn, _c=cache: _f(g, cache=_c)) for name, fn in BUILTIN_SKILLS.items()
    }
    sources = ["builtin"]
    try:
        import numpy as np  # type: ignore

        if str(V360_DIR) not in sys.path:
            sys.path.insert(0, str(V360_DIR))
        import arc_v36_skills  # type: ignore

        # Inject memoized PerceptionCache.perceive into arc_v36_skills
        arc_v36_skills.perceive = cache.perceive
        for sname, sfn in arc_v36_skills.V36_SKILLS.items():
            def _wrap(g: Any, _f: Callable[[Any], Any] = sfn, _np: Any = np) -> list[list[int]]:
                arr = g if isinstance(g, _np.ndarray) else _np.array(g, dtype=int)
                out = _f(arr)
                return out.tolist() if isinstance(out, _np.ndarray) else to_rows(out)

            skills[sname] = _wrap
        sources.append("v36_skills")
    except Exception:
        pass
    return skills, sources


def load_arc_tasks(
    arc_dir: pathlib.Path,
    target_ids: list[str] | None = None,
    limit: int | None = None,
) -> tuple[list[TaskView], dict[str, list[list[list[int]]]]]:
    """Load real ARC-AGI-2 JSON files into zero-leakage TaskViews + separate held-out outputs."""
    manifest_path = arc_dir.parent / "arc-manifest.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        filenames = list(manifest.get("tasks", {}).keys())
    else:
        filenames = sorted(p.name for p in arc_dir.glob("*.json"))

    target_set = set(target_ids) if target_ids else None
    tasks: list[TaskView] = []
    heldout_outputs: dict[str, list[list[list[int]]]] = {}

    for fname in filenames:
        tid = fname[:-5] if fname.endswith(".json") else fname
        if target_set is not None and tid not in target_set:
            continue
        fp = arc_dir / fname
        if not fp.exists():
            continue
        raw = json.loads(fp.read_text(encoding="utf-8"))
        train_pairs = [(p["input"], p["output"]) for p in raw.get("train", [])]
        test_entries = raw.get("test", [])
        test_inputs = [p["input"] for p in test_entries]
        tv = TaskView.from_raw(
            task_id=tid,
            train_pairs=train_pairs,
            test_inputs=test_inputs,
            provenance=Provenance.REAL_TRAIN,
        )
        tasks.append(tv)
        if all("output" in p for p in test_entries) and test_entries:
            heldout_outputs[tid] = [p["output"] for p in test_entries]
        if limit is not None and len(tasks) >= limit:
            break

    return tasks, heldout_outputs


def _parse_tasks_arg(tasks_arg: str | None) -> tuple[list[str] | None, int | None]:
    if not tasks_arg:
        return None, None
    stripped = tasks_arg.strip()
    if stripped.isdigit():
        return None, int(stripped)
    ids = [t.strip().replace(".json", "") for t in stripped.split(",") if t.strip()]
    return (ids or None), None


def _resolve_tasks(
    arc_dir_arg: str | None,
    synthetic: bool,
    tasks_arg: str | None,
    seed: int,
    default_n: int = 18,
) -> tuple[list[TaskView], dict[str, list[list[list[int]]]], str]:
    target_ids, limit = _parse_tasks_arg(tasks_arg)
    arc_path = pathlib.Path(arc_dir_arg) if arc_dir_arg else DEFAULT_ARC_DIR
    if not synthetic and arc_path.exists() and any(arc_path.glob("*.json")):
        tasks, heldout = load_arc_tasks(arc_path, target_ids=target_ids, limit=limit)
        return tasks, heldout, f"arc_json:{arc_path}"

    n = limit if limit is not None else default_n
    tasks = generate_synthetic_dreams(seed=seed, n_tasks=n)
    if target_ids:
        tset = set(target_ids)
        tasks = [t for t in tasks if t.task_id in tset]
    return tasks, {}, "synthetic_dreams"


def _run_naive_baseline(tasks: list[TaskView], skills: dict[str, Callable[[Any], Any]]) -> dict[str, Any]:
    """Mirror the pre-fix v360 pattern: unmemoized perceive + double-eval + linear scan."""
    t0 = time.perf_counter()
    skill_calls = 0
    perceive_calls = 0
    solved: dict[str, str] = {}

    class _NoCache(PerceptionCache):
        def perceive(self, g: Any) -> Any:
            nonlocal perceive_calls
            perceive_calls += 1
            return compute_lattice(g)

    nocache = _NoCache()
    naive_skills: dict[str, Callable[[Any], Any]] = {
        name: (lambda g, _f=fn, _c=nocache: _f(g, cache=_c)) for name, fn in BUILTIN_SKILLS.items()
    }
    for task in tasks:
        for sname, sfn in naive_skills.items():
            ok = True
            for a, b in task.train_pairs:
                skill_calls += 1
                p1 = sfn(copy_grid(a))
                if grid_shape(p1) != grid_shape(b):
                    ok = False
                    break
                # Mirrors original v360 double-eval bug
                skill_calls += 1
                p2 = sfn(copy_grid(a))
                if to_rows(p2) != to_rows(b):
                    ok = False
                    break
            if ok:
                solved[task.task_id] = sname
                break

    return {
        "elapsed_sec": round(time.perf_counter() - t0, 4),
        "solved": len(solved),
        "total_tasks": len(tasks),
        "skill_calls": skill_calls,
        "perceive_calls": perceive_calls,
    }


def run_dream_mode(
    tasks: list[TaskView],
    source_label: str,
    vault_path: pathlib.Path,
) -> dict[str, Any]:
    """Fast inner loop targeting selected/unsolved tasks with structured per-task Residuals.

    Intentionally skips Tier-0 held-out verification and heavy external pipeline gates.
    """
    t0 = time.perf_counter()
    cache = PerceptionCache()
    skills, skill_sources = load_skill_library(cache)
    vault = SkillVault(vault_path)
    try:
        engine = WakeSleepEngine(vault=vault, cache=cache)
        wake = engine.wake_solve_batch(tasks, skills, use_receipt_cache=True)
        sleep = engine.sleep_consolidate(wake.unsolved_residuals, skills)

        residuals_out: dict[str, dict[str, Any]] = {}
        for tid, (_, best_skill, res) in wake.unsolved_residuals.items():
            residuals_out[tid] = {
                "closest_skill": best_skill,
                "resolved_by_sleep": tid in sleep.newly_solved,
                "sleep_skill": sleep.newly_solved.get(tid),
                "residual": res.to_dict(),
            }
    finally:
        vault.close()

    return {
        "mode": "dream",
        "task_source": source_label,
        "skill_sources": skill_sources,
        "elapsed_sec": round(time.perf_counter() - t0, 4),
        "total_tasks": len(tasks),
        "wake_solved": len(wake.solved),
        "sleep_solved": len(sleep.newly_solved),
        "total_solved": len(wake.solved) + len(sleep.newly_solved),
        "promoted_skills": sorted(sleep.promoted_skills.keys()),
        "residuals": residuals_out,
        "perception_cache": cache.stats(),
        "tcb_sha256": compute_tcb_sha256(),
    }


def run_wake_mode(
    tasks: list[TaskView],
    heldout_outputs: dict[str, list[list[list[int]]]],
    source_label: str,
    vault_path: pathlib.Path,
    full_gate: bool = False,
) -> dict[str, Any]:
    """Full verification & consolidation mode: Wake + Sleep + Tier-0 held-out + Merkle boot_verify."""
    t0 = time.perf_counter()
    cache = PerceptionCache()
    skills, skill_sources = load_skill_library(cache)
    vault = SkillVault(vault_path)
    try:
        engine = WakeSleepEngine(vault=vault, cache=cache)
        wake = engine.wake_solve_batch(tasks, skills, use_receipt_cache=True)
        sleep = engine.sleep_consolidate(wake.unsolved_residuals, skills)

        all_skills = {**skills, **engine.promoted_skills}
        train_solved = {**wake.solved, **sleep.newly_solved}

        # Tier-0 reality gate on held-out test pairs (strictly outside Tier-1)
        heldout_verified: dict[str, str] = {}
        heldout_failed: list[str] = []
        for task in tasks:
            tid = task.task_id
            if tid not in train_solved or tid not in heldout_outputs:
                continue
            sname = train_solved[tid]
            sfn = all_skills.get(sname)
            if sfn is None:
                continue
            ok, _ = verify_heldout(sfn, task.test_inputs, heldout_outputs[tid])
            if ok:
                heldout_verified[tid] = sname
                engine.chain.append(
                    receipt_kind="REAL_SOLVED",
                    provenance=Provenance.REAL_HELDOUT,
                    payload={"task_id": tid, "skill_id": sname, "task_hash": task.content_hash()},
                )
            else:
                heldout_failed.append(tid)

        boot = engine.chain.boot_verify()
        traces_path = vault_path.parent / "verified_traces.jsonl"
        n_traces = export_verified_traces(vault, traces_path)
    finally:
        vault.close()

    full_gate_status: dict[str, Any] | None = None
    if full_gate:
        pipe_script = V360_DIR / "run_frontier_arc_pipeline.py"
        if pipe_script.exists() and (V360_DIR.parent / "v300").exists():
            proc = subprocess.run(
                [sys.executable, str(pipe_script), "--mock-frontier"],
                cwd=str(V360_DIR),
                capture_output=True,
                text=True,
                check=False,
            )
            full_gate_status = {
                "executed": True,
                "returncode": proc.returncode,
            }
        else:
            full_gate_status = {
                "executed": False,
                "reason": "external v300/v310 pipeline dependencies not unpacked",
            }

    return {
        "mode": "wake",
        "task_source": source_label,
        "skill_sources": skill_sources,
        "elapsed_sec": round(time.perf_counter() - t0, 4),
        "total_tasks": len(tasks),
        "train_solved": len(train_solved),
        "heldout_eligible": len(heldout_outputs),
        "heldout_verified": heldout_verified,
        "heldout_failed": heldout_failed,
        "promoted_skills": sorted(sleep.promoted_skills.keys()),
        "cache_hits": wake.cache_hits,
        "perception_cache": cache.stats(),
        "merkle_boot": boot,
        "traces_exported": n_traces,
        "full_gate": full_gate_status,
        "tcb_sha256": compute_tcb_sha256(),
    }


def run_benchmark(
    tasks: list[TaskView],
    source_label: str,
    out_dir: pathlib.Path,
) -> dict[str, Any]:
    """Run apples-to-apples benchmark: Naive Baseline vs Lucid Cold vs Lucid Warm."""
    out_dir.mkdir(parents=True, exist_ok=True)
    cache = PerceptionCache()
    skills, skill_sources = load_skill_library(cache)

    # 1. Naive baseline (unmemoized, unrouted, double-eval)
    baseline = _run_naive_baseline(tasks, skills)

    # 2. Lucid Cold + Warm using a fresh persistent vault
    vault_path = out_dir / "skill_vault.sqlite"
    if vault_path.exists():
        vault_path.unlink()

    vault = SkillVault(vault_path)
    try:
        engine = WakeSleepEngine(vault=vault, cache=cache)
        cold_wake = engine.wake_solve_batch(tasks, skills, use_receipt_cache=False)
        cold_sleep = engine.sleep_consolidate(cold_wake.unsolved_residuals, skills)
        cold_total_sec = cold_wake.elapsed_sec + cold_sleep.elapsed_sec

        warm_routed = engine.wake_solve_batch(tasks, skills, use_receipt_cache=False)
        warm_replay = engine.wake_solve_batch(tasks, skills, use_receipt_cache=True)

        boot = engine.chain.boot_verify()
        traces_count = export_verified_traces(vault, out_dir / "verified_traces.jsonl")
    finally:
        vault.close()

    pstats = cache.stats()
    b_sec = max(baseline["elapsed_sec"], 1e-6)
    cw_sec = max(cold_wake.elapsed_sec, 1e-6)
    wr_sec = max(warm_routed.elapsed_sec, 1e-6)
    wp_sec = max(warm_replay.elapsed_sec, 1e-6)

    report = {
        "subject": "v360_lucid_dream_benchmark",
        "task_source": source_label,
        "skill_sources": skill_sources,
        "tcb_sha256": compute_tcb_sha256(),
        "n_tasks": len(tasks),
        "n_skills": len(skills),
        "baseline_naive": baseline,
        "lucid_cold": {
            "wake_sec": round(cold_wake.elapsed_sec, 4),
            "sleep_sec": round(cold_sleep.elapsed_sec, 4),
            "total_sec": round(cold_total_sec, 4),
            "wake_solved": len(cold_wake.solved),
            "sleep_solved": len(cold_sleep.newly_solved),
            "total_solved": len(cold_wake.solved) + len(cold_sleep.newly_solved),
            "eval_calls": cold_wake.total_eval_calls,
            "promoted_skills": sorted(cold_sleep.promoted_skills.keys()),
            "counterfactuals_tested": cold_sleep.counterfactuals_tested,
            "counterfactuals_passed": cold_sleep.counterfactuals_passed,
        },
        "lucid_warm_routed": {
            "elapsed_sec": round(warm_routed.elapsed_sec, 4),
            "solved": len(warm_routed.solved),
            "eval_calls": warm_routed.total_eval_calls,
        },
        "lucid_warm_replay": {
            "elapsed_sec": round(warm_replay.elapsed_sec, 4),
            "solved": len(warm_replay.solved),
            "cache_hits": warm_replay.cache_hits,
            "eval_calls": warm_replay.total_eval_calls,
        },
        "perception_cache": pstats,
        "speedups": {
            "cold_wake_vs_baseline": round(b_sec / cw_sec, 2),
            "warm_routed_vs_baseline": round(b_sec / wr_sec, 2),
            "warm_routed_vs_cold_wake": round(cw_sec / wr_sec, 2),
            "warm_replay_vs_cold_wake": round(cw_sec / wp_sec, 2),
            "warm_replay_vs_baseline": round(b_sec / wp_sec, 2),
            "skill_call_reduction_cold_vs_baseline": round(
                baseline["skill_calls"] / max(1, cold_wake.total_eval_calls), 2
            ),
            "skill_call_reduction_warm_routed_vs_baseline": round(
                baseline["skill_calls"] / max(1, warm_routed.total_eval_calls), 2
            ),
        },
        "merkle_boot": boot,
        "traces_exported": traces_count,
    }

    report_path = out_dir / "lucid_dream_report.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description="THACO v36.0 Lucid Dreaming Environment Runner")
    ap.add_argument("--mode", choices=("dream", "wake"), default="dream")
    ap.add_argument("--benchmark", action="store_true", help="Run cold-vs-warm benchmark and write report JSON")
    ap.add_argument("--arc-dir", default=None, help="Directory of ARC-AGI-2 JSON tasks (auto-checks v24/data/arc)")
    ap.add_argument("--synthetic", action="store_true", help="Force synthetic dream tasks even if ARC dir exists")
    ap.add_argument("--tasks", default=None, help="Comma-separated task IDs (e.g. id1,id2) or integer count")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--vault", default=str(DEFAULT_OUT_DIR / "skill_vault.sqlite"))
    ap.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR))
    ap.add_argument("--full-gate", action="store_true", help="In wake mode, chain into run_frontier_arc_pipeline.py if available")
    args = ap.parse_args()

    tasks, heldout_outputs, source_label = _resolve_tasks(
        arc_dir_arg=args.arc_dir,
        synthetic=args.synthetic,
        tasks_arg=args.tasks,
        seed=args.seed,
    )

    if args.benchmark:
        res = run_benchmark(tasks, source_label, pathlib.Path(args.out_dir))
    elif args.mode == "wake":
        res = run_wake_mode(
            tasks=tasks,
            heldout_outputs=heldout_outputs,
            source_label=source_label,
            vault_path=pathlib.Path(args.vault),
            full_gate=args.full_gate,
        )
    else:
        res = run_dream_mode(
            tasks=tasks,
            source_label=source_label,
            vault_path=pathlib.Path(args.vault),
        )

    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
