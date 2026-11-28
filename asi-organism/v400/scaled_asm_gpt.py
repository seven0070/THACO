"""Scaled 4-Layer x86-64 Assembly Mini-GPT Backbone (`--layers 4 --dim 128 --heads 4 --hidden 256`)."""

from __future__ import annotations

import hashlib
import os
import re
import subprocess
from dataclasses import dataclass
from typing import Sequence

from v370.neural.llm_asm_bridge import CANONICAL_ALPHABET_HEADER, DEFAULT_ASM_GPT_BIN

from .multimodal_encoder import MultimodalSample


@dataclass(frozen=True)
class ScaledAsmGptResult:
    ckpt_path: str
    ckpt_sha256: str
    corpus_path: str
    corpus_bytes: int
    params: int
    layers: int
    dim: int
    heads: int
    hidden: int
    steps: int
    init_val_loss: float
    final_val_loss: float
    train_tok_per_sec: float
    elapsed_sec: float


def build_cross_modal_corpus(
    corpus_path: str,
    samples: Sequence[MultimodalSample],
    min_bytes: int = 24000,
) -> int:
    """Build canonical-alphabet-safe cross-modal symbolic corpus for scaled asm-gpt-train."""
    lines = [CANONICAL_ALPHABET_HEADER]
    trace_lines = [f"{s.symbolic_trace}\n" for s in samples]
    block_bytes = max(1, sum(len(x) for x in trace_lines))
    repeats = max(4, (min_bytes // block_bytes) + 1)
    for _ in range(repeats):
        lines.extend(trace_lines)

    os.makedirs(os.path.dirname(corpus_path), exist_ok=True)
    text = "".join(lines)
    with open(corpus_path, "w", encoding="utf-8") as f:
        f.write(text)
    return len(text.encode("utf-8"))


def train_scaled_asm_gpt(
    samples: Sequence[MultimodalSample],
    corpus_path: str,
    save_ckpt: str,
    bin_path: str = DEFAULT_ASM_GPT_BIN,
    layers: int = 4,
    dim: int = 128,
    heads: int = 4,
    hidden: int = 256,
    batch: int = 4,
    seq: int = 64,
    steps: int = 80,
    lr: float = 0.003,
    threads: int = 2,
    seed: int = 400,
) -> ScaledAsmGptResult:
    if not os.path.isfile(bin_path):
        raise FileNotFoundError(f"asm-gpt-train binary not found at {bin_path}")
    corpus_bytes = build_cross_modal_corpus(corpus_path, samples)
    os.makedirs(os.path.dirname(save_ckpt), exist_ok=True)

    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = str(threads)
    env["OPENBLAS_NUM_THREADS"] = str(threads)

    cmd = [
        bin_path,
        "--data",
        corpus_path,
        "--layers",
        str(layers),
        "--dim",
        str(dim),
        "--heads",
        str(heads),
        "--hidden",
        str(hidden),
        "--batch",
        str(batch),
        "--seq",
        str(seq),
        "--steps",
        str(steps),
        "--lr",
        str(lr),
        "--eval-every",
        str(max(10, steps // 2)),
        "--sample-every",
        "0",
        "--seed",
        str(seed),
        "-t",
        str(threads),
        "--plain",
        "--save",
        save_ckpt,
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=True, env=env)
    out = proc.stdout + "\n" + proc.stderr

    val_matches = re.findall(r"val_loss=([0-9]+\.[0-9]+)", out)
    init_val = float(val_matches[0]) if val_matches else 0.0
    final_val = float(val_matches[-1]) if val_matches else init_val

    params_m = re.search(r"params=(\d+)", out)
    params = int(params_m.group(1)) if params_m else 0

    done_m = re.search(r"done:\s+\d+\s+steps\s+in\s+([0-9.]+)\s+s\s+\([^,]+,\s+([0-9.]+)\s+train tok/s", out)
    elapsed = float(done_m.group(1)) if done_m else 0.0
    tok_s = float(done_m.group(2)) if done_m else 0.0

    with open(save_ckpt, "rb") as f:
        ckpt_sha = hashlib.sha256(f.read()).hexdigest()

    return ScaledAsmGptResult(
        ckpt_path=save_ckpt,
        ckpt_sha256=ckpt_sha,
        corpus_path=corpus_path,
        corpus_bytes=corpus_bytes,
        params=params,
        layers=layers,
        dim=dim,
        heads=heads,
        hidden=hidden,
        steps=steps,
        init_val_loss=round(init_val, 4),
        final_val_loss=round(final_val, 4),
        train_tok_per_sec=round(tok_s, 2),
        elapsed_sec=round(elapsed, 3),
    )
