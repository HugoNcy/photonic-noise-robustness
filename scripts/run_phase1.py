"""Run the phase 1 experiment: hybrid model vs classical baseline, several seeds.

Usage (from the repository root, with the venv activated):

    python scripts/run_phase1.py                 # 5 seeds, 700 steps, ~10 min on a laptop
    python scripts/run_phase1.py --seeds 0 1 --steps 200

Results are written to results/phase1/results.json and read by notebooks/phase_1.ipynb.
"""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from metrics import success_criteria, summary_table  # noqa: E402
from train import run_experiment  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    parser.add_argument("--steps", type=int, default=700)
    parser.add_argument("--lr", type=float, default=1e-2)
    parser.add_argument("--kinds", nargs="+", default=["hybrid_mzi", "classical"])
    parser.add_argument("--out", default=str(ROOT / "results" / "phase1"))
    args = parser.parse_args()

    results = run_experiment(
        kinds=tuple(args.kinds),
        seeds=tuple(args.seeds),
        steps=args.steps,
        lr=args.lr,
        out_dir=args.out,
        verbose=True,
    )

    df, agg = summary_table(results)
    print("\nnoise floor:", round(results["noise_floor"], 4), "| reference MMD (10 % shift):", round(results["reference_mmd"], 4))
    print(df.round(4).to_string(index=False))
    print("\nmean +- std per kind:")
    print(agg[["mmd_test", "frac_left", "std_left", "std_right"]].round(4).to_string())
    print("\nsuccess criteria per run:")
    for run in results["runs"]:
        print(run["kind"], run["seed"], success_criteria(run, results["reference_mmd"]))


if __name__ == "__main__":
    main()
