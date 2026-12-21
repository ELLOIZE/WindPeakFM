"""Replay the nine paper conditions after the standard full run."""

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def main():
    if not (ROOT / "runs/full/summary.csv").exists():
        raise SystemExit("First complete the standard experiment with python run.py --device auto")
    if not __debug__ or sys.flags.optimize:
        raise SystemExit("Run without Python optimization so the verification checks stay enabled.")
    stages = [
        ["verify_results.py"],
        ["ablation_train.py"],
        ["ablation_eval.py"],
        ["ablation_report.py"],
        ["ablation_thresholds.py"],
        ["ablation_gradients.py"],
        ["verify_ablation.py"],
        ["paper.py", "--input", "runs/ablation", "--output", "runs/ablation/paper"],
    ]
    for stage in stages:
        print(f"\nRunning {' '.join(stage)}", flush=True)
        subprocess.run([sys.executable, "-u", *stage], cwd=ROOT, check=True)


if __name__ == "__main__":
    main()
