"""CLI & Engine Runner for THACO v40.0 Scaled Multimodal LoRA/MoE Continual Backbone."""

from __future__ import annotations

import os

# Enforce deterministic 2-thread BLAS/OMP budget BEFORE NumPy import
os.environ["OMP_NUM_THREADS"] = "2"
os.environ["OPENBLAS_NUM_THREADS"] = "2"

import argparse
import json
import time
from typing import Any, Dict

from v370.dsl import compute_dsl_sha256
from v370.tcb import MerkleChain, compute_tcb_sha256

from .lora_moe import DenseBaselineNet, LoRAMoENet
from .multimodal_encoder import generate_multimodal_dataset
from .scaled_asm_gpt import train_scaled_asm_gpt

WALL_CLOCK_BUDGET_SEC = 25.0


def run_v400_all(
    base_dir: str,
    seed: int = 400,
    epochs: int = 65,
    asm_steps: int = 80,
) -> Dict[str, Any]:
    """Run full THACO v40.0 multimodal LoRA/MoE + continual EWC + scaled 4-layer asm-gpt pipeline."""
    t_start = time.perf_counter()
    results_dir = os.path.join(base_dir, "results")
    ckpt_dir = os.path.join(base_dir, "checkpoints")
    os.makedirs(results_dir, exist_ok=True)
    os.makedirs(ckpt_dir, exist_ok=True)

    tcb_sha = compute_tcb_sha256()
    dsl_sha = compute_dsl_sha256()
    merkle = MerkleChain(tcb_sha256=tcb_sha, dsl_sha256=dsl_sha)

    # 1. Strictly disjoint 3-modality dataset (300 Train / 120 Held-Out Eval / 60 Anchor)
    dataset = generate_multimodal_dataset(seed=seed)

    # 2. Parameter-Matched Dense Baseline vs. Real Low-Rank LoRA-MoE (E=4, r=4, Switch-balanced)
    dense = DenseBaselineNet(seed=seed)
    dense_train = dense.fit(dataset.train, epochs=epochs, batch_size=32, lr=0.008, seed=seed)
    dense_eval = dense.evaluate(dataset.eval_heldout)

    moe = LoRAMoENet(num_experts=4, rank=4, alpha=4.0, top_k=2, seed=seed)
    moe_train = moe.fit(
        dataset.train,
        epochs=epochs,
        batch_size=32,
        lr=0.008,
        aux_balance_coef=0.05,
        ewc_lambda=0.0,
        seed=seed,
    )
    moe_eval = moe.evaluate(dataset.eval_heldout)
    moe_ckpt_path = os.path.join(ckpt_dir, "v400_lora_moe_joint.npz")
    moe_ckpt_sha = moe.save_checkpoint(moe_ckpt_path)

    # 3. Adversarial Shuffled-Pairing Control (must degrade held-out performance sharply)
    shuffled_ds = generate_multimodal_dataset(seed=seed, shuffle_train_labels=True)
    moe_shuf = LoRAMoENet(num_experts=4, rank=4, alpha=4.0, top_k=2, seed=seed)
    moe_shuf.fit(shuffled_ds.train, epochs=epochs, batch_size=32, lr=0.008, aux_balance_coef=0.05, seed=seed)
    shuf_eval = moe_shuf.evaluate(shuffled_ds.eval_heldout)

    # 4. Continual Multimodal Learning (Stage A: Vision + Symbolic -> Stage B: Audio + Replay + EWC)
    stage_a_train = [s for s in dataset.train if s.modality in ("VISION", "SYMBOLIC")]
    stage_a_anchor = [s for s in dataset.anchor if s.modality in ("VISION", "SYMBOLIC")]
    stage_b_train = [s for s in dataset.train if s.modality == "AUDIO"]
    stage_b_eval = [s for s in dataset.eval_heldout if s.modality == "AUDIO"]

    cont_moe = LoRAMoENet(num_experts=4, rank=4, alpha=4.0, top_k=2, seed=seed + 1)
    stage_a_stats = cont_moe.fit(
        stage_a_train,
        epochs=epochs,
        batch_size=32,
        lr=0.008,
        aux_balance_coef=0.05,
        ewc_lambda=0.0,
        seed=seed + 1,
    )
    stage_a_anchor_before = cont_moe.evaluate(stage_a_anchor)
    stage_a_ckpt_sha = cont_moe.save_checkpoint(os.path.join(ckpt_dir, "v400_stage_a.npz"))

    # Compute Diagonal Fisher EWC anchor on Stage A anchor samples
    cont_moe.compute_diagonal_fisher(stage_a_anchor)

    # Train Stage B (Noisy Audio/Spectral + 100%-coverage Stage A Anchor Replay + EWC)
    stage_b_stats = cont_moe.fit(
        stage_b_train,
        anchor_replay=stage_a_anchor,
        epochs=epochs,
        batch_size=32,
        lr=0.007,
        aux_balance_coef=0.05,
        ewc_lambda=18.0,
        seed=seed + 2,
    )
    stage_a_anchor_after = cont_moe.evaluate(stage_a_anchor)
    stage_b_audio_eval = cont_moe.evaluate(stage_b_eval)
    stage_b_all_eval = cont_moe.evaluate(dataset.eval_heldout)
    stage_b_ckpt_sha = cont_moe.save_checkpoint(os.path.join(ckpt_dir, "v400_stage_b_continual.npz"))

    prev_correct = set(stage_a_anchor_before["correct_ids"])  # type: ignore[arg-type]
    after_correct = set(stage_a_anchor_after["correct_ids"])  # type: ignore[arg-type]
    forgotten_count = len(prev_correct - after_correct)
    anchor_forgetting_pct = round((forgotten_count / max(1, len(stage_a_anchor))) * 100.0, 3)

    # 5. Scaled 4-Layer Assembly Mini-GPT Backbone (`L=4, D=128, H=4, FF=256, steps=80, -t 2`)
    asm_res = train_scaled_asm_gpt(
        samples=dataset.train,
        corpus_path=os.path.join(ckpt_dir, "v400_cross_modal_corpus.txt"),
        save_ckpt=os.path.join(ckpt_dir, "v400_scaled_4L.gptckpt"),
        layers=4,
        dim=128,
        heads=4,
        hidden=256,
        batch=4,
        seq=64,
        steps=asm_steps,
        lr=0.003,
        threads=2,
        seed=seed,
    )

    # 6. MerkleChain Audit Pinning + Boot Verification
    merkle.append(
        generation=0,
        policy_ckpt_sha256=stage_a_ckpt_sha,
        asm_gpt_ckpt_sha256="STAGE_A_ONLY",
        unseen_acc=float(stage_a_anchor_before["accuracy_pct"]) / 100.0,
        anchor_retention=1.0,
        promoted=True,
    )
    merkle.append(
        generation=1,
        policy_ckpt_sha256=stage_b_ckpt_sha,
        asm_gpt_ckpt_sha256=asm_res.ckpt_sha256,
        unseen_acc=float(stage_b_all_eval["accuracy_pct"]) / 100.0,
        anchor_retention=1.0 - (anchor_forgetting_pct / 100.0),
        promoted=(anchor_forgetting_pct <= 1.0),
    )
    merkle_verified = merkle.boot_verify()

    elapsed_sec = round(time.perf_counter() - t_start, 3)
    assert elapsed_sec < WALL_CLOCK_BUDGET_SEC, (
        f"Wall-clock budget exceeded: {elapsed_sec:.2f}s >= {WALL_CLOCK_BUDGET_SEC:.1f}s"
    )

    # Strip verbose ID lists from report JSON
    def _clean_eval(d: Dict[str, Any]) -> Dict[str, Any]:
        return {k: v for k, v in d.items() if k != "correct_ids"}

    report: Dict[str, Any] = {
        "engine": "THACO v40.0 Scaled Multimodal LoRA/MoE Continual Backbone",
        "elapsed_total_sec": elapsed_sec,
        "wall_clock_budget_sec": WALL_CLOCK_BUDGET_SEC,
        "omp_openblas_threads": 2,
        "integrity_receipts": {
            "dataset_sha256": dataset.dataset_sha256,
            "disjoint_overlap_count": dataset.disjoint_overlap_count,
            "tcb_sha256": tcb_sha,
            "dsl_sha256": dsl_sha,
            "frozen_base_W0_sha256": moe.W_0_sha256,
            "frozen_base_verified": moe.verify_base_frozen() and cont_moe.verify_base_frozen(),
            "joint_moe_ckpt_sha256": moe_ckpt_sha,
            "stage_a_ckpt_sha256": stage_a_ckpt_sha,
            "stage_b_ckpt_sha256": stage_b_ckpt_sha,
            "scaled_asm_gpt_ckpt_sha256": asm_res.ckpt_sha256,
            "merkle_boot_verified": merkle_verified,
        },
        "dense_vs_lora_moe": {
            "dense_baseline": {
                "trainable_params": dense.num_trainable_params(),
                "train": dense_train,
                "eval_heldout": dense_eval,
            },
            "lora_moe": {
                "num_experts": moe.num_experts,
                "rank": moe.rank,
                "alpha": moe.alpha,
                "top_k": moe.top_k,
                "trainable_params": moe.num_trainable_params(),
                "train": moe_train,
                "eval_heldout": _clean_eval(moe_eval),
            },
            "shuffled_pairing_control": {
                "eval_heldout": _clean_eval(shuf_eval),
            },
        },
        "continual_multimodal_stage_a_to_b": {
            "stage_a_train": stage_a_stats,
            "stage_a_anchor_before": _clean_eval(stage_a_anchor_before),
            "stage_b_train_ewc": stage_b_stats,
            "stage_a_anchor_after": _clean_eval(stage_a_anchor_after),
            "stage_b_audio_heldout": _clean_eval(stage_b_audio_eval),
            "stage_b_all_modalities_heldout": _clean_eval(stage_b_all_eval),
            "anchor_forgotten_count": forgotten_count,
            "anchor_forgetting_pct": anchor_forgetting_pct,
        },
        "scaled_asm_gpt": {
            "layers": asm_res.layers,
            "dim": asm_res.dim,
            "heads": asm_res.heads,
            "hidden": asm_res.hidden,
            "params": asm_res.params,
            "steps": asm_res.steps,
            "init_val_loss": asm_res.init_val_loss,
            "final_val_loss": asm_res.final_val_loss,
            "train_tok_per_sec": asm_res.train_tok_per_sec,
            "elapsed_sec": asm_res.elapsed_sec,
            "ckpt_sha256": asm_res.ckpt_sha256,
        },
        "summary": {
            "dense_heldout_loss": dense_eval["loss"],
            "dense_heldout_acc_pct": dense_eval["accuracy_pct"],
            "lora_moe_heldout_loss": moe_eval["loss"],
            "lora_moe_heldout_acc_pct": moe_eval["accuracy_pct"],
            "moe_beats_dense_loss": bool(moe_eval["loss"] < dense_eval["loss"]),
            "moe_beats_dense_acc": bool(moe_eval["accuracy_pct"] >= dense_eval["accuracy_pct"]),
            "shuffled_pairing_acc_pct": shuf_eval["accuracy_pct"],
            "joint_max_expert_share": moe_eval["max_expert_share"],
            "continual_max_expert_share": stage_b_all_eval["max_expert_share"],
            "stage_a_to_b_anchor_forgetting_pct": anchor_forgetting_pct,
            "stage_b_audio_heldout_acc_pct": stage_b_audio_eval["accuracy_pct"],
            "stage_b_all_heldout_acc_pct": stage_b_all_eval["accuracy_pct"],
            "scaled_asm_gpt_init_val_loss": asm_res.init_val_loss,
            "scaled_asm_gpt_final_val_loss": asm_res.final_val_loss,
            "elapsed_total_sec": elapsed_sec,
        },
        "merkle_chain": merkle.to_list(),
    }

    report_path = os.path.join(results_dir, "v400_report.json")
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="THACO v40.0 Scaled Multimodal LoRA/MoE Continual Backbone")
    parser.add_argument("--run-all", action="store_true", help="Run full THACO v40.0 pipeline")
    parser.add_argument("--seed", type=int, default=400)
    parser.add_argument("--epochs", type=int, default=65)
    parser.add_argument("--asm-steps", type=int, default=80)
    args = parser.parse_args()

    base_dir = os.path.dirname(os.path.abspath(__file__))
    if args.run_all:
        report = run_v400_all(
            base_dir=base_dir,
            seed=args.seed,
            epochs=args.epochs,
            asm_steps=args.asm_steps,
        )
        print(json.dumps(report["summary"], indent=2))
        print(json.dumps(report["integrity_receipts"], indent=2))
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
