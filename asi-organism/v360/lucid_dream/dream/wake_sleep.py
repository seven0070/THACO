"""Wake-Sleep consolidation engine: fast signature-routed Wake + residual/macro Sleep."""
from __future__ import annotations

from dataclasses import dataclass, field
import time
from typing import Any, Callable, Sequence

from ..tcb.perception_cache import DEFAULT_CACHE, PerceptionCache
from ..tcb.reality_gate import (
    MerkleChain,
    Provenance,
    Residual,
    TaskView,
    compute_tcb_sha256,
    verify_train,
)
from .consolidator import SkillVault, TaskSignatureRouter, compute_task_signature
from .dream_space import generate_counterfactuals, propose_residual_mutations


@dataclass
class WakeReport:
    solved: dict[str, str]
    cache_hits: int
    total_tasks: int
    total_eval_calls: int
    elapsed_sec: float
    unsolved_residuals: dict[str, tuple[TaskView, str, Residual]] = field(default_factory=dict)


@dataclass
class SleepReport:
    promoted_skills: dict[str, Callable[[Any], Any]]
    newly_solved: dict[str, str]
    counterfactuals_tested: int
    counterfactuals_passed: int
    elapsed_sec: float


class WakeSleepEngine:
    """Coordinates fast Wake solving and offline Sleep consolidation."""

    def __init__(
        self,
        vault: SkillVault,
        cache: PerceptionCache | None = None,
        chain: MerkleChain | None = None,
    ) -> None:
        self.vault = vault
        self.cache = cache if cache is not None else DEFAULT_CACHE
        self.tcb_sha256 = compute_tcb_sha256()
        self.chain = chain if chain is not None else MerkleChain(self.tcb_sha256)
        self.router = TaskSignatureRouter(vault)
        self.promoted_skills: dict[str, Callable[[Any], Any]] = {}

    def wake_solve_batch(
        self,
        tasks: Sequence[TaskView],
        skills: dict[str, Callable[[Any], Any]],
        use_receipt_cache: bool = True,
    ) -> WakeReport:
        """Fast Wake phase: O(1) receipt replay -> signature-routed single-eval sweep."""
        t0 = time.perf_counter()
        all_skills = {**skills, **self.promoted_skills}
        solved: dict[str, str] = {}
        unsolved: dict[str, tuple[TaskView, str, Residual]] = {}
        cache_hits = 0
        total_eval_calls = 0

        for task in tasks:
            thash = task.content_hash()
            if use_receipt_cache:
                cached = self.vault.lookup_cached_solve(thash, self.tcb_sha256)
                if cached is not None:
                    solved[task.task_id] = cached["skill_id"]
                    cache_hits += 1
                    continue

            sig = compute_task_signature(task, self.cache)
            ranked = self.router.rank_skills(sig, all_skills)

            matched_name: str | None = None

            for sname, sfn in ranked:
                res = verify_train(
                    sfn,
                    task,
                    cache=self.cache,
                    tcb_sha256=self.tcb_sha256,
                    compute_residual=False,
                )
                total_eval_calls += res.eval_calls
                lat_ms = res.elapsed_sec * 1000.0
                self.vault.record_attempt(
                    skill_id=sname,
                    solved=res.passed,
                    latency_ms=lat_ms,
                    signature=sig,
                    tcb_sha256=self.tcb_sha256,
                    provenance=task.provenance,
                    auto_commit=False,
                )
                if res.passed:
                    matched_name = sname
                    solved[task.task_id] = sname
                    self.vault.record_receipt(
                        task_hash=thash,
                        task_id=task.task_id,
                        skill_id=sname,
                        provenance=task.provenance,
                        tcb_sha256=self.tcb_sha256,
                        elapsed_ms=lat_ms,
                        auto_commit=False,
                    )
                    kind = (
                        "DREAM_VERIFIED"
                        if task.provenance in (Provenance.DREAM_SYNTH, Provenance.DREAM_COUNTERFACTUAL)
                        else "TRAIN_VERIFIED"
                    )
                    self.chain.append(
                        receipt_kind=kind,
                        provenance=task.provenance,
                        payload={"task_id": task.task_id, "skill_id": sname, "task_hash": thash},
                    )
                    break

            if matched_name is None and ranked:
                top_name, top_fn = ranked[0]
                diag = verify_train(
                    top_fn,
                    task,
                    cache=self.cache,
                    tcb_sha256=self.tcb_sha256,
                    compute_residual=True,
                )
                if diag.residual is not None:
                    unsolved[task.task_id] = (task, top_name, diag.residual)

        self.vault.commit()
        return WakeReport(
            solved=solved,
            cache_hits=cache_hits,
            total_tasks=len(tasks),
            total_eval_calls=total_eval_calls,
            elapsed_sec=time.perf_counter() - t0,
            unsolved_residuals=unsolved,
        )

    def sleep_consolidate(
        self,
        unsolved_residuals: dict[str, tuple[TaskView, str, Residual]],
        base_skills: dict[str, Callable[[Any], Any]],
        max_macro_bases: int = 8,
    ) -> SleepReport:
        """Sleep phase: residual-driven mutation + 2-op macro composition + counterfactual stress-test."""
        t0 = time.perf_counter()
        promoted: dict[str, Callable[[Any], Any]] = {}
        newly_solved: dict[str, str] = {}
        cf_tested = 0
        cf_passed = 0

        top_bases = list(base_skills.items())[:max_macro_bases]

        for tid, (task, best_name, best_res) in unsolved_residuals.items():
            candidates: list[tuple[str, Callable[[Any], Any]]] = []

            # 1. Residual-driven mutations on best_name and top bases
            if best_name in base_skills:
                candidates.extend(
                    propose_residual_mutations(
                        best_name, base_skills[best_name], best_res, task.train_pairs, self.cache
                    )
                )
            for bname, bfn in top_bases:
                if bname == best_name:
                    continue
                res_b = verify_train(bfn, task, cache=self.cache)
                if res_b.residual is not None:
                    candidates.extend(
                        propose_residual_mutations(
                            bname, bfn, res_b.residual, task.train_pairs, self.cache
                        )
                    )

            # 2. Targeted 2-step macro composition on top primitives
            comp_pool = [
                k for k in ("rot90", "flip_h", "flip_v", "gravity_down", "crop_nonbg", "mirror_complete_h")
                if k in base_skills
            ]
            for n1 in comp_pool:
                f1 = base_skills[n1]
                for n2 in comp_pool:
                    if n1 == n2:
                        continue
                    f2 = base_skills[n2]
                    candidates.append((f"macro_{n1}_then_{n2}", lambda g, _f1=f1, _f2=f2: _f2(_f1(g))))

            # 3. Verify candidates via Tier-1 + counterfactual stress-test
            seen_names: set[str] = set()
            for cname, cfn in candidates:
                if cname in seen_names:
                    continue
                seen_names.add(cname)
                vres = verify_train(cfn, task, cache=self.cache)
                if not vres.passed:
                    continue

                # Counterfactual stress-test (strictly tagged DREAM_COUNTERFACTUAL)
                cfs = generate_counterfactuals(task, rng_seed=hash(tid) & 0xFFFF, max_variants=3)
                passed_any_cf = 0
                for cf_task in cfs:
                    cf_tested += 1
                    cf_res = verify_train(cfn, cf_task, cache=self.cache)
                    if cf_res.passed:
                        cf_passed += 1
                        passed_any_cf += 1

                # Promote into SkillVault + active library (never emitting REAL_SOLVED)
                sig = compute_task_signature(task, self.cache)
                self.promoted_skills[cname] = cfn
                promoted[cname] = cfn
                newly_solved[tid] = cname
                self.vault.record_attempt(
                    skill_id=cname,
                    solved=True,
                    latency_ms=vres.elapsed_sec * 1000.0,
                    signature=sig,
                    tcb_sha256=self.tcb_sha256,
                    source="sleep_consolidator",
                    provenance=Provenance.DREAM_SYNTH,
                )
                self.vault.record_receipt(
                    task_hash=task.content_hash(),
                    task_id=tid,
                    skill_id=cname,
                    provenance=Provenance.DREAM_SYNTH,
                    tcb_sha256=self.tcb_sha256,
                    elapsed_ms=vres.elapsed_sec * 1000.0,
                )
                self.chain.append(
                    receipt_kind="DREAM_PROMOTED",
                    provenance=Provenance.DREAM_SYNTH,
                    payload={
                        "task_id": tid,
                        "skill_id": cname,
                        "cf_passed": passed_any_cf,
                        "cf_tested": len(cfs),
                    },
                )
                break

        return SleepReport(
            promoted_skills=promoted,
            newly_solved=newly_solved,
            counterfactuals_tested=cf_tested,
            counterfactuals_passed=cf_passed,
            elapsed_sec=time.perf_counter() - t0,
        )
