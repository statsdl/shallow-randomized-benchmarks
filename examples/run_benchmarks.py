#!/usr/bin/env python
from __future__ import annotations

import argparse
from pathlib import Path

from shallow_randomized_benchmarks.benchmark import run_all


def main():
    parser = argparse.ArgumentParser(description="Run shallow randomized architecture benchmarks.")
    parser.add_argument("--outdir", default="docs/results", help="Output directory for CSV files, figures, and README report.")
    parser.add_argument("--fast", action="store_true", help="Run compact benchmark configuration.")
    parser.add_argument("--full", action="store_true", help="Run larger benchmark configuration.")
    parser.add_argument("--max-samples", type=int, default=1200, help="Maximum samples for large tabular datasets.")
    parser.add_argument("--alpha", type=float, default=0.10, help="Conformal miscoverage level.")
    args = parser.parse_args()

    fast = True
    if args.full:
        fast = False
    if args.fast:
        fast = True

    results, ranks = run_all(outdir=Path(args.outdir), fast=fast, max_samples=args.max_samples, alpha=args.alpha)
    print("Benchmark complete.")
    print(f"Results written to: {args.outdir}")
    print(ranks.to_string(index=False))


if __name__ == "__main__":
    main()
