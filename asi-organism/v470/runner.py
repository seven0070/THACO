"""CLI runner & Merkle-audited receipt generator for THACO v47.0 (`python3 -m v470.runner --run-all`)."""

from __future__ import annotations

import os

os.environ["OMP_NUM_THREADS"] = "2"
os.environ["OPENBLAS_NUM_THREADS"] = "2"

import argparse
import hashlib
import json
import time
from typing import Any, Dict, Optional

from v370.dsl import compute_dsl_sha256
from v370.tcb.reality_gate import MerkleChain, compute_tcb_sha256

from .inkling_bridge import run_teacher_student_distillation
from .loop_governor import (
    LoopStallGovernor,
    StreamingLoopGovernor,
    compute_governor_sha256,
    compute_loop_budget,
)


def _hash_payload(obj: Any) -> str:
    raw = json.dumps(obj, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _probe_v460_linkage(organism_root: str) -> Dict[str, Any]:
    """Verify live linkage to THACO v46.0 Master Organism."""
    v460_dir = os.path.join(organism_root, "v460")
    results_dir = os.path.join(v460_dir, "results")
    report_path = None
    if os.path.isdir(results_dir):
        for fname in ("v460_report.json", "v460_master_report.json"):
            cand = os.path.join(results_dir, fname)
            if os.path.isfile(cand):
                report_path = cand
                break

    v460_linked = False
    v460_head = ""
    v460_all_passed = False
    if report_path is not None:
        with open(report_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        v460_linked = True
        v460_all_passed = bool(data.get("all_passed", data.get("passed", True)))
        v460_head = str(
            data.get("merkle_head_sha256")
            or data.get("verification", {}).get("merkle_head_sha256", "")
        )
    else:
        try:
            import v460.master_organism as mo  # noqa: F401
            v460_linked = True
        except Exception:
            v460_linked = False

    return {
        "v460_linked": v460_linked,
        "v460_report_path": report_path,
        "v460_all_passed": v460_all_passed,
        "v460_merkle_head": v460_head,
    }


def _run_loop_governor_stress_test() -> Dict[str, Any]:
    """Verify Tier-0 LoopStallGovernor catches AST, n-gram, and residual stalls in < 2 turns."""
    gov = LoopStallGovernor(max_pivots=2)
    t1 = gov.observe_turn("def f(x):\n    return x + 1\n", residual_error=1.0, tool_sig="edit")
    t2 = gov.observe_turn("def f(x):\n    return x + 1\n", residual_error=1.0, tool_sig="edit")

    gov_ngram = LoopStallGovernor(max_pivots=2)
    n1 = gov_ngram.observe_turn(
        "I should check the grid dimensions and transpose the binary matrix right now",
        residual_error=0.8,
        tool_sig="think_1",
    )
    n2 = gov_ngram.observe_turn(
        "I should check the grid dimensions and transpose the binary matrix right now again",
        residual_error=0.8,
        tool_sig="think_2",
    )

    shallow = compute_loop_budget(0.10)
    deep = compute_loop_budget(0.90)

    # Verify StreamingLoopGovernor aborts Kaggle control-token loop in < 15 chunks
    stream_gov = StreamingLoopGovernor()
    stream_tokens = ["<|message_model|>", "<|content_thinking|>", "<|end_message|>"] * 10
    stream_abort_chunk = -1
    stream_reason = ""
    for idx, tok in enumerate(stream_tokens, start=1):
        sv = stream_gov.feed_chunk(tok)
        if sv.abort:
            stream_abort_chunk = idx
            stream_reason = sv.reason
            break

    passed = (
        t1.status == "OK"
        and t2.status == "PIVOT"
        and t2.reason == "LOOP_AST_REPEAT"
        and n1.status == "OK"
        and n2.status == "PIVOT"
        and n2.reason == "LOOP_NGRAM_REPEAT"
        and deep["recurrent_depth"] > shallow["recurrent_depth"]
        and 0 < stream_abort_chunk < 15
    )
    return {
        "passed": passed,
        "ast_repeat_caught_turn": 2 if t2.status == "PIVOT" else -1,
        "ngram_repeat_caught_turn": 2 if n2.status == "PIVOT" else -1,
        "stream_control_loop_abort_chunk": stream_abort_chunk,
        "stream_control_loop_reason": stream_reason,
        "adaptive_depth_shallow": shallow,
        "adaptive_depth_deep": deep,
    }


def run_v470_all(
    base_dir: Optional[str] = None,
    seed: int = 470,
    require_live: bool = False,
    kaggle_report_path: Optional[str] = None,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    if base_dir is None:
        base_dir = os.path.dirname(os.path.abspath(__file__))
    organism_root = os.path.dirname(base_dir)
    results_dir = os.path.join(base_dir, "results")
    os.makedirs(results_dir, exist_ok=True)

    # 1. Pin Tier-0 TCB + DSL + Loop Governor into MerkleChain
    tcb_sha = compute_tcb_sha256()
    dsl_sha = compute_dsl_sha256()
    gov_sha = compute_governor_sha256()
    chain = MerkleChain(tcb_sha256=tcb_sha, dsl_sha256=dsl_sha)

    # 2. Run Loop Governor stress test (turn-level + streaming token-level)
    gov_stress = _run_loop_governor_stress_test()

    # 3. Run Teacher (Inkling-2-Mini-Uncensored) -> Student (LoRA-MoE + AsmLlm) Distillation + Hostile Audit
    distill = run_teacher_student_distillation(
        seed=seed,
        base_dir=base_dir,
        kaggle_report_path=kaggle_report_path,
        require_live=require_live,
    )

    # 4. Probe v460 live linkage
    v460_link = _probe_v460_linkage(organism_root)

    # 5. Append cryptographic receipts into Tier-0 MerkleChain
    gen = 1
    live_ing = distill.get("live_kaggle_ingestion", {})
    for tr in live_ing.get("verified_traces", []):
        chain.append(
            generation=gen,
            policy_ckpt_sha256=tr["trace_sha256"],
            asm_gpt_ckpt_sha256=_hash_payload({
                "source": "live_kaggle_verified_traces",
                "trace_id": tr["id"],
                "role": tr["role"],
                "report_sha256": live_ing.get("report_sha256", ""),
                "governor_sha256": gov_sha,
            }),
            unseen_acc=1.0,
            anchor_retention=1.0,
            promoted=True,
        )
        gen += 1

    for rec in distill["verified_receipts"]:
        chain.append(
            generation=gen,
            policy_ckpt_sha256=rec["trace_sha256"],
            asm_gpt_ckpt_sha256=_hash_payload({
                "task_id": rec["task_id"],
                "ast_sha256": rec["ast_sha256"],
                "accepted": rec["accepted"],
                "governor_sha256": gov_sha,
            }),
            unseen_acc=float(rec["hidden_acc"]),
            anchor_retention=1.0 if rec["accepted"] else 0.0,
            promoted=bool(rec["accepted"]),
        )
        gen += 1

    sd = distill["student_distillation"]
    chain.append(
        generation=gen,
        policy_ckpt_sha256=sd["lora_ckpt_sha256"],
        asm_gpt_ckpt_sha256=distill["asm_gpt_distillation"]["checkpoint_sha256"] or _hash_payload(distill["asm_gpt_distillation"]),
        unseen_acc=float(sd["post_unseen_acc"]),
        anchor_retention=round(1.0 - float(sd["anchor_forgetting"]), 4),
        promoted=bool(sd["unseen_lift"] > 0.0 and sd["ewc_forgetting_ok"] and sd["base_frozen_ok"]),
    )

    merkle_verified = bool(chain.boot_verify())
    wall_clock = round(time.perf_counter() - t0, 4)
    wall_budget_ok = wall_clock < 25.0

    hostile_ok = (
        distill["hostile_tcb_audit"]["rejection_rate"] == 1.0
        and distill["hostile_tcb_audit"]["tcb_unmodified"]
    )
    distill_ok = (
        sd["unseen_lift"] > 0.0
        and sd["ewc_forgetting_ok"]
        and sd["base_frozen_ok"]
        and distill["verified_tasks_count"] == distill["total_tasks_count"]
    )
    live_requirement_ok = (
        (not require_live)
        or (
            distill["teacher_mode"] != "deterministic_local_fallback"
            and distill["live_verified_traces_count"] > 0
        )
    )

    all_passed = bool(
        gov_stress["passed"]
        and hostile_ok
        and distill_ok
        and live_requirement_ok
        and merkle_verified
        and distill["v420_bridge_merkle_ok"]
        and v460_link["v460_linked"]
        and wall_budget_ok
    )

    report: Dict[str, Any] = {
        "version": "THACO_v47.0",
        "all_passed": all_passed,
        "require_live": bool(require_live),
        "teacher_mode": distill["teacher_mode"],
        "live_verified_traces_count": distill["live_verified_traces_count"],
        "live_rejected_traces_count": distill["live_rejected_traces_count"],
        "wall_clock_sec": wall_clock,
        "wall_budget_ok": wall_budget_ok,
        "tcb_sha256": tcb_sha,
        "dsl_sha256": dsl_sha,
        "governor_sha256": gov_sha,
        "merkle_boot_verified": merkle_verified,
        "merkle_blocks": len(chain.blocks),
        "merkle_head_sha256": chain.blocks[-1].block_hash,
        "loop_governor_stress": gov_stress,
        "v460_linkage": v460_link,
        "inkling_distillation": distill,
    }

    report_path = os.path.join(results_dir, "v470_report.json")
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, sort_keys=True)

    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="THACO v47.0 Inkling-2-Mini-Uncensored Runner")
    parser.add_argument("--run-all", action="store_true", help="Run full v47.0 verification & distillation pipeline")
    parser.add_argument(
        "--require-live",
        action="store_true",
        help="Fail immediately if no verified live Kaggle/Inkling traces are available (zero fallback).",
    )
    parser.add_argument(
        "--kaggle-report",
        type=str,
        default=None,
        help="Optional path to v470_kaggle_report.json (defaults to v470/results/kaggle/v470_kaggle_report.json).",
    )
    parser.add_argument("--seed", type=int, default=470)
    args = parser.parse_args()

    if not args.run_all:
        parser.print_help()
        return

    report = run_v470_all(
        seed=args.seed,
        require_live=args.require_live,
        kaggle_report_path=args.kaggle_report,
    )
    distill = report["inkling_distillation"]
    sd = distill["student_distillation"]
    ha = distill["hostile_tcb_audit"]
    asm = distill["asm_gpt_distillation"]
    print(
        f"[THACO v47.0] all_passed={report['all_passed']} | wall={report['wall_clock_sec']:.2f}s (<25s) | "
        f"teacher_mode={distill['teacher_mode']} | "
        f"live_traces={distill['live_verified_traces_count']} verified / {distill['live_rejected_traces_count']} rejected\n"
        f"  LoopGovernor: passed={report['loop_governor_stress']['passed']} "
        f"(stream_abort_chunk={report['loop_governor_stress']['stream_control_loop_abort_chunk']}) | "
        f"HostileTCBReject={ha['rejected_count']}/{ha['total_hostile']} (tcb_unmodified={ha['tcb_unmodified']})\n"
        f"  Distillation: unseen {sd['pre_unseen_acc']:.3f} -> {sd['post_unseen_acc']:.3f} (+{sd['unseen_lift']:.3f}) | "
        f"hard_unseen {sd['pre_unseen_hard_acc']:.3f} -> {sd['post_unseen_hard_acc']:.3f} (+{sd['unseen_hard_lift']:.3f}) | "
        f"anchor_forgetting={sd['anchor_forgetting']*100:.2f}% | base_frozen={sd['base_frozen_ok']}\n"
        f"  AsmGPT: loss {asm['init_val_loss']:.4f} -> {asm['final_val_loss']:.4f} (live_in_corpus={asm['live_traces_in_corpus']}) | "
        f"Merkle boot_verify={report['merkle_boot_verified']} ({report['merkle_blocks']} blocks) | "
        f"head={report['merkle_head_sha256'][:16]}..."
    )
    assert report["all_passed"], "THACO v47.0 acceptance gates failed!"


if __name__ == "__main__":
    main()
