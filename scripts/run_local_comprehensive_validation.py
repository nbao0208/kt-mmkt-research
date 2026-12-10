"""
CLI Entry Point for Running the Local Post-Hoc Validation Suite on ACD-MMKTv3.

Runs all non-training diagnostic, psychometric, statistical, monotonicity,
linear-probing, and ERASER faithfulness checks on Eedi and/or XES3G5M and
persists structured JSON results to outputs/reports/acd_mmkt_v3/local_validation/.

Usage:
    conda run -n kt-research-env python scripts/run_local_comprehensive_validation.py --dataset both
"""

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.evaluation.local_validation_suite import run_all_local_checks_for_dataset


def parse_args():
    parser = argparse.ArgumentParser(description="Run local post-hoc comprehensive validation for ACD-MMKTv3.")
    parser.add_argument("--dataset", type=str, choices=["eedi", "xes3g5m", "both"], default="both")
    parser.add_argument("--device", type=str, default="cpu", help="Compute device ('cpu', 'mps', 'auto')")
    parser.add_argument("--n-bootstrap", type=int, default=2000, help="Number of student-clustered bootstrap replicates")
    parser.add_argument("--max-mono-windows-xes", type=int, default=500, help="Stratified windows for XES3G5M exact autograd audit")
    parser.add_argument("--out-dir", type=str, default="outputs/reports/acd_mmkt_v3/local_validation")
    return parser.parse_args()


def main():
    args = parse_args()
    datasets = ["eedi", "xes3g5m"] if args.dataset == "both" else [args.dataset]
    os.makedirs(args.out_dir, exist_ok=True)

    all_results = {}
    for ds in datasets:
        res = run_all_local_checks_for_dataset(
            dataset_key=ds,
            device_str=args.device,
            n_bootstrap=args.n_bootstrap,
            max_mono_windows_xes=args.max_mono_windows_xes,
            out_dir=args.out_dir,
        )
        all_results[ds] = res
        per_ds_path = os.path.join(args.out_dir, f"local_validation_{ds}.json")
        with open(per_ds_path, "w", encoding="utf-8") as f:
            json.dump(res, f, indent=2)
        print(f"Saved {ds} results -> {per_ds_path}")

    combined_path = os.path.join(args.out_dir, "local_validation_results.json")
    with open(combined_path, "w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=2)
    print(f"\nAll local validation results saved -> {combined_path}")


if __name__ == "__main__":
    main()
