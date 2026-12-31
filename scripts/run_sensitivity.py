#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Hyperparameter sensitivity analysis (Table 5): one setting changes at a time.

Default setting is Production_Data, seed 42, 100 epochs. Each run is executed
through pmc.run_experiment and the resulting test MAE is appended to
<output-dir>/sensitivity_summary.csv.
"""
import argparse
import csv
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
os.chdir(ROOT)
sys.path.insert(0, str(ROOT))

from pmc import PaperConfig, run_experiment

# name -> overrides with respect to the default configuration
SENSITIVITY_CONFIGS = [
    ("default", {}),
    ("beta_0.1", {"beta": 0.1}),
    ("beta_0.5", {"beta": 0.5}),
    ("k_10", {"walk_length": 10}),
    ("k_30", {"walk_length": 30}),
    ("tau_0.1_1.0", {"tau_low": 0.1, "tau_high": 1.0}),
    ("tau_0.4_4.0", {"tau_low": 0.4, "tau_high": 4.0}),
    ("alpha_0.01", {"alpha": 0.01}),
    ("alpha_0.0001", {"alpha": 0.0001}),
    ("theta_0.05", {"theta": 0.05}),
    ("theta_0.2", {"theta": 0.2}),
    ("truncation_0.5", {"selection_strength": 0.5, "lam": 0.5}),
    ("lambda_0.0_trunc", {"selection_strength": 0.5, "lam": 0.0}),
    ("lambda_1.0_trunc", {"selection_strength": 0.5, "lam": 1.0}),
]


def main():
    ap = argparse.ArgumentParser(description="Run the Table 5 hyperparameter sensitivity analysis")
    ap.add_argument("--dataset", default="Production_Data")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--data-dir", default=str(ROOT / "datasets"))
    ap.add_argument("--output-dir", default=str(ROOT / "outputs" / "sensitivity"))
    ap.add_argument("--model-dir", default=str(ROOT / "models" / "sensitivity"))
    ap.add_argument("--no-save-model", action="store_true")
    args = ap.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    out_csv = os.path.join(args.output_dir, "sensitivity_summary.csv")
    print(f"Sensitivity runs: {len(SENSITIVITY_CONFIGS)} on {args.dataset} (seed {args.seed})")

    for name, overrides in SENSITIVITY_CONFIGS:
        print("=" * 80)
        print(f"[{name}] {overrides}")
        cfg = PaperConfig(dataset=args.dataset, seed=args.seed, epochs=args.epochs,
                          data_dir=args.data_dir, output_dir=args.output_dir,
                          model_dir=args.model_dir, save_model=not args.no_save_model,
                          **overrides)
        try:
            res = run_experiment(cfg)
        except Exception as e:
            import traceback
            traceback.print_exc()
            print(f"[FAILED] {name}: {e}")
            continue
        header = not os.path.exists(out_csv)
        with open(out_csv, "a", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            if header:
                w.writerow(["Setting", "Dataset", "Seed", "Test_MAE_Days", "BestEpoch",
                            "TrainSec", "Overrides"])
            w.writerow([name, args.dataset, args.seed, f"{res['test_mae']:.6f}",
                        res["best_epoch"], f"{res['train_sec']:.1f}", str(overrides)])
    print(f"\nSummary written to {out_csv}")


if __name__ == "__main__":
    main()
