"""CLI runner for THACO v39.0 (`python3 -m v390.runner --run-all`)."""

from __future__ import annotations

import argparse
import json
import sys

from .rsi_v390 import run_v390_rsi


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="THACO v39.0 Multi-Domain Code & Formal Math RSI Runner")
    parser.add_argument("--run-all", action="store_true", help="Run full Gen-0 -> Gen-1 -> Gen-2 RSI pipeline")
    parser.add_argument("--seed", type=int, default=390, help="Deterministic PRNG seed")
    parser.add_argument("--asm-steps", type=int, default=50, help="Training steps per generation for asm-gpt-train")
    args = parser.parse_args(argv)

    if not args.run_all:
        parser.print_help()
        return 0

    report = run_v390_rsi(seed=args.seed, asm_gpt_steps=args.asm_steps)
    gens = report["generations"]
    ver = report["verification"]

    print("=== THACO v39.0 Multi-Domain RSI Report ===")
    print(f"Elapsed: {report['elapsed_sec']}s | Disjoint overlap: {report['benchmark']['disjoint_overlap_count']}")
    for g in ("gen0", "gen1", "gen2"):
        u = gens[g]["unseen"]
        a = gens[g]["anchor"]
        print(
            f"  {g.upper()}: UNSEEN={u['solved']}/{u['total']} ({u['accuracy']*100:.1f}%) "
            f"[CODE={u['code_solved']}/{u['code_total']} ({u['code_accuracy']*100:.1f}%), "
            f"MATH={u['math_solved']}/{u['math_total']} ({u['math_accuracy']*100:.1f}%)] | "
            f"ANCHOR={a['solved']}/{a['total']} ({a['accuracy']*100:.1f}%) | "
            f"SUBPROC_VERIFIED={u['subprocess_verified_code']}"
        )
    print(
        f"Verification: monotonic_code={ver['monotonic_unseen_code']} "
        f"monotonic_math={ver['monotonic_unseen_math']} "
        f"anchor_forgetting={ver['anchor_forgetting']*100:.2f}% "
        f"sandbox_escapes={ver['sandbox_escapes']} "
        f"merkle_verified={ver['merkle_verified']}"
    )
    print(f"Merkle Head: {ver['merkle_head_sha256']}")
    print(f"Report JSON: {report['report_path']}")

    ok = (
        ver["monotonic_unseen_code"]
        and ver["monotonic_unseen_math"]
        and ver["anchor_forgetting_ok"]
        and ver["sandbox_escapes"] == 0
        and ver["merkle_verified"]
    )
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
