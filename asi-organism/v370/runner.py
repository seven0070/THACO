"""CLI runner for THACO v37.0 Autonomous RSI Engine."""

from __future__ import annotations

import argparse
import json
import os

from .engine import run_rsi_loop


def main() -> None:
    parser = argparse.ArgumentParser(description="THACO v37.0 Autonomous RSI Engine")
    parser.add_argument("--run-all", action="store_true", help="Run full Gen-0 -> Gen-1 -> Gen-2 RSI loop")
    parser.add_argument("--seed", type=int, default=370)
    parser.add_argument("--asm-steps-gen1", type=int, default=120)
    parser.add_argument("--asm-steps-gen2", type=int, default=100)
    parser.add_argument("--policy-epochs", type=int, default=90)
    args = parser.parse_args()

    base_dir = os.path.dirname(os.path.abspath(__file__))
    if args.run_all:
        report = run_rsi_loop(
            base_dir=base_dir,
            seed=args.seed,
            asm_steps_gen1=args.asm_steps_gen1,
            asm_steps_gen2=args.asm_steps_gen2,
            policy_epochs=args.policy_epochs,
        )
        print(json.dumps(report["summary"], indent=2))
        print(json.dumps(report["integrity_receipts"], indent=2))
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
