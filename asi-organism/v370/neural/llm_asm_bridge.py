"""Bridge to pure x86-64 assembly Mini-GPT trainer/sampler (/home/antigravity/llm.asm/build/asm-gpt-train)."""

from __future__ import annotations

import hashlib
import os
import re
import subprocess
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

from ..dsl import Program

DEFAULT_ASM_GPT_BIN = "/home/antigravity/llm.asm/build/asm-gpt-train"
DEFAULT_V35_TRACES = "/home/antigravity/seven0070/THACO/asi-organism/v360/results/v35_distillation_traces.jsonl"

# Canonical ASCII alphabet header prepended to EVERY generation's corpus so
# --save gen1.gptckpt -> --load gen1.gptckpt continual training NEVER misaligns char vocab!
CANONICAL_ALPHABET_HEADER = (
    "# THACO_V370_CANONICAL_VOCAB\n"
    "# ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789"
    " _|:;.,-/+=()[]{}<>?!@#$%^&*\"'\\`~\n"
)


@dataclass
class AsmGptTrainResult:
    ckpt_path: str
    ckpt_sha256: str
    corpus_path: str
    corpus_bytes: int
    init_val_loss: float
    final_val_loss: float
    train_tok_per_sec: float
    elapsed_sec: float
    resumed_from: Optional[str]


def _file_sha256(path: str) -> str:
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def build_training_corpus(
    corpus_path: str,
    verified_records: Sequence[Tuple[str, str, str]],
    replay_records: Sequence[Tuple[str, str, str]] = (),
    v35_traces_path: Optional[str] = DEFAULT_V35_TRACES,
    min_repeat: int = 8,
) -> Tuple[str, int]:
    """Build a canonical-vocab-safe text corpus for asm-gpt-train.

    Each record is `(domain, feat_sig, compact_prog)` serialized as:
      `DOM:GRID SIG:G_EQ_B0_G0_C0 PROG:rot90|flip_h\n`
    """
    lines: List[str] = [CANONICAL_ALPHABET_HEADER]

    # Optionally include compact v35/v36 skill priors as domain-general DSL structure
    if v35_traces_path and os.path.exists(v35_traces_path):
        with open(v35_traces_path, "r", encoding="utf-8") as f:
            for raw in f:
                raw = raw.strip()
                if raw:
                    lines.append(f"PRIOR {raw}\n")

    # Mix newly verified traces + replay traces (30-50% replay when resuming)
    combined: List[Tuple[str, str, str]] = list(verified_records)
    if replay_records:
        combined.extend(replay_records)

    # Repeat deterministically so 90/10 split has ample tokens for --seq 64
    block_lines = [f"DOM:{dom} SIG:{sig} PROG:{prog}\n" for dom, sig, prog in combined]
    if not block_lines:
        block_lines = ["DOM:GRID SIG:G_EQ_B0_G0_C0 PROG:rot90\n"]

    repeat_count = max(min_repeat, (16000 // max(1, sum(len(x) for x in block_lines))) + 1)
    for _ in range(repeat_count):
        lines.extend(block_lines)

    os.makedirs(os.path.dirname(corpus_path), exist_ok=True)
    text = "".join(lines)
    with open(corpus_path, "w", encoding="utf-8") as f:
        f.write(text)
    return corpus_path, len(text.encode("utf-8"))


class AsmGptBridge:
    """Wrapper for continual training and program-prior sampling with build/asm-gpt-train."""

    def __init__(
        self,
        bin_path: str = DEFAULT_ASM_GPT_BIN,
        layers: int = 2,
        dim: int = 64,
        heads: int = 4,
        hidden: int = 128,
        batch: int = 8,
        seq: int = 64,
        threads: int = 2,
    ) -> None:
        if not os.path.isfile(bin_path):
            raise FileNotFoundError(f"asm-gpt-train binary not found at {bin_path}")
        self.bin_path = bin_path
        self.layers = layers
        self.dim = dim
        self.heads = heads
        self.hidden = hidden
        self.batch = batch
        self.seq = seq
        self.threads = threads
        self.active_ckpt: Optional[str] = None
        self._sample_cache: Dict[Tuple[str, str, str], List[Program]] = {}

    def train(
        self,
        corpus_path: str,
        save_ckpt: str,
        steps: int = 120,
        lr: float = 0.004,
        load_ckpt: Optional[str] = None,
        seed: int = 370,
    ) -> AsmGptTrainResult:
        os.makedirs(os.path.dirname(save_ckpt), exist_ok=True)
        cmd = [
            self.bin_path,
            "--data",
            corpus_path,
            "--batch",
            str(self.batch),
            "--seq",
            str(self.seq),
            "--steps",
            str(steps),
            "--lr",
            str(lr),
            "--eval-every",
            str(max(10, steps // 4)),
            "--sample-every",
            "0",
            "--seed",
            str(seed),
            "-t",
            str(self.threads),
            "--plain",
            "--save",
            save_ckpt,
        ]
        if load_ckpt is not None:
            cmd.extend(["--load", load_ckpt])
        else:
            cmd.extend(
                [
                    "--layers",
                    str(self.layers),
                    "--dim",
                    str(self.dim),
                    "--heads",
                    str(self.heads),
                    "--hidden",
                    str(self.hidden),
                ]
            )

        proc = subprocess.run(cmd, capture_output=True, text=True, check=True)
        out = proc.stdout + "\n" + proc.stderr

        val_matches = re.findall(r"val_loss=([0-9]+\.[0-9]+)", out)
        init_val = float(val_matches[0]) if val_matches else 0.0
        final_val = float(val_matches[-1]) if val_matches else init_val

        done_m = re.search(r"done:\s+\d+\s+steps\s+in\s+([0-9.]+)\s+s\s+\([^,]+,\s+([0-9.]+)\s+train tok/s", out)
        elapsed = float(done_m.group(1)) if done_m else 0.0
        tok_s = float(done_m.group(2)) if done_m else 0.0

        self.active_ckpt = save_ckpt
        self._sample_cache.clear()
        return AsmGptTrainResult(
            ckpt_path=save_ckpt,
            ckpt_sha256=_file_sha256(save_ckpt),
            corpus_path=corpus_path,
            corpus_bytes=os.path.getsize(corpus_path),
            init_val_loss=round(init_val, 4),
            final_val_loss=round(final_val, 4),
            train_tok_per_sec=round(tok_s, 2),
            elapsed_sec=round(elapsed, 3),
            resumed_from=load_ckpt,
        )

    def sample_candidate_programs(
        self,
        domain: str,
        feat_sig: str,
        max_candidates: int = 4,
        seed: int = 370,
    ) -> List[Program]:
        """Sample candidate DSL programs from the active .gptckpt via --sample-only.

        Memoized per `(ckpt, domain, feat_sig)` so evaluation over 120 tasks stays fast.
        """
        if not self.active_ckpt or not os.path.exists(self.active_ckpt):
            return []
        cache_key = (self.active_ckpt, domain, feat_sig)
        if cache_key in self._sample_cache:
            return list(self._sample_cache[cache_key][:max_candidates])

        prompt = f"DOM:{domain} SIG:{feat_sig} PROG:"
        det_seed = (seed & 0xFFFF) ^ (int(hashlib.sha256(f"{domain}:{feat_sig}".encode()).hexdigest()[:8], 16) & 0xFFFF)
        cmd = [
            self.bin_path,
            "--load",
            self.active_ckpt,
            "--sample-only",
            "--prompt",
            prompt,
            "--sample-tokens",
            "180",
            "--temp",
            "0.4",
            "--topp",
            "0.90",
            "--seed",
            str(det_seed),
            "-t",
            str(self.threads),
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        raw = proc.stdout

        seen = set()
        candidates: List[Program] = []
        for match in re.finditer(r"PROG:([a-z0-9_|]+)", raw):
            prog = Program.parse(domain, match.group(1))
            if prog is not None and prog.ops not in seen:
                seen.add(prog.ops)
                candidates.append(prog)
                if len(candidates) >= max_candidates:
                    break

        self._sample_cache[cache_key] = candidates
        return list(candidates)
