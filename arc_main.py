"""Entry point for the ARC-AGI-2 solver container."""
from __future__ import annotations
import argparse
import sys

from arc_prep_phase import run_prep_phase
from arc_inference_phase import run_inference_phase


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--phase",  required=True, choices=["prep", "inference"])
    p.add_argument("--input",  required=True)
    p.add_argument("--output", required=True)
    args = p.parse_args()

    try:
        if args.phase == "prep":
            run_prep_phase(args.input, args.output)
        else:
            run_inference_phase(args.input, args.output)
        return 0
    except Exception as e:
        print(f"Error in {args.phase} phase: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
