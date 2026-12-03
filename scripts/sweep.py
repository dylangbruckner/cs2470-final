#!/usr/bin/env python3
"""Grid sweep over Triton autotuning configs.

Usage:
  python scripts/sweep.py --impl kernels/scan_vNNN.py --exp eNNN

Runs bench.py with each config and reports the best.
"""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

REPO_DIR = Path(__file__).parent.parent


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--impl", required=True)
    parser.add_argument("--exp", required=True)
    parser.add_argument("--output", default=None)
    args = parser.parse_args()

    # For now, sweep is a stub that runs bench.py once with the default config.
    # Triton's built-in autotune handles config selection.
    # This script exists so agent_loop.sh can call it uniformly.
    cmd = [
        sys.executable, "-u", "harness/bench.py",
        "--impl", args.impl,
        "--kind", "sweep",
        "--exp", args.exp,
    ]
    if args.output:
        cmd.extend(["--output", args.output])

    print(f"Running: {' '.join(cmd)}")
    result = subprocess.run(cmd, cwd=str(REPO_DIR))
    sys.exit(result.returncode)


if __name__ == "__main__":
    main()
