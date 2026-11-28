"""CLI runner for THACO v38.0 Wake-Sleep MDL Macro Library Learning RSI Engine."""

from __future__ import annotations

import argparse
import json
import os

from .rsi_v380 import run_v380_rsi


def main() -> None:
    parser = argparse.ArgumentParser(description="THACO v38.0 Wake-Sleep MDL Macro Library Learning RSI Engine")
    parser.add_argument("--run-all", action="store_true", help="Run full Gen-0 -> Gen-1 -> Sleep -> Gen-2 RSI loop")
    parser.add_argument("--seed", type=int, default=380)
    parser.add_argument("--asm-steps-gen1", type=int, default=80)
    parser.add_argument("--asm-steps-gen2", type=int, default=60)
    parser.add_argument("--policy-epochs", type=int, default=75)
    parser.add_argument("--arc-dir", type=str, default=None, help="Optional directory of official ARC-AGI-2 JSON tasks")
    args = parser.parse_args()

    base_dir = os.path.dirname(os.path.abspath(__file__))
    if args.run_all:
        report = run_v380_rsi(
            base_dir=base_dir,
            seed=args.seed,
            asm_steps_gen1=args.asm_steps_gen1,
            asm_steps_gen2=args.asm_steps_gen2,
            policy_epochs=args.policy_epochs,
            arc_dir=args.arc_dir,
        )
        print(json.dumps(report["summary"], indent=2))
        print(json.dumps(report["integrity_receipts"], indent=2))
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
