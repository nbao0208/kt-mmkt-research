"""
CLI Entry Point for Running the Local Post-Hoc Validation Suite on ACD-MMKTv3.2.

Runs all 6 non-training post-hoc diagnostic modules (paired statistical tests & slices,
Tier-3 text/visual plausibility recovery, deep psychometrics & Stage-1 gradient ratios,
C4 stress-test & C7 partial Spearman, C8/C9/C10/C12 diagnostics, and Pairwise ERASER
faithfulness) on Eedi and/or XES3G5M Fold-0 checkpoints and persists structured JSON
plus a Markdown verification summary.

Usage:
    conda run -n kt-research-env python scripts/run_local_v3_2_validation.py --dataset both --device cpu
"""

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.evaluation.v3_2_local_validation import (
    run_all_local_v3_2_checks_for_dataset,
    write_local_validation_summary_md,
)


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for local post-hoc v3.2 validation."""
    parser = argparse.ArgumentParser(
        description="Run local post-hoc comprehensive validation for ACD-MMKTv3.2."
    )
    parser.add_argument(
        "--dataset",
        type=str,
        choices=["eedi", "xes3g5m", "both"],
        default="both",
        help="Target dataset(s) to validate.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cpu",
        help="Compute device ('cpu', 'mps', or 'auto'). Default 'cpu' for exact numerical parity.",
    )
    parser.add_argument(
        "--n-bootstrap",
        type=int,
        default=2000,
        help="Number of student-clustered bootstrap replicates.",
    )
    parser.add_argument(
        "--out-dir",
        type=str,
        default="outputs/reports/acd_mmkt_v3_2/local_validation",
        help="Output directory for JSON and Markdown summary files.",
    )
    parser.add_argument(
        "--opt-dir",
        type=str,
        default=None,
        help="Optional directory containing v3.2+ optimization checkpoints (e.g. outputs/checkpoints/acd_mmkt_v3_2_plus_opt).",
    )
    parser.add_argument(
        "--opt-exp-ids",
        type=str,
        default=None,
        help="Optional comma-separated experiment IDs inside --opt-dir for targeted local auditing.",
    )
    return parser.parse_args()


def main() -> None:
    """Execute local post-hoc validation checks and write JSON + Markdown artifacts."""
    args = parse_args()
    datasets = ["eedi", "xes3g5m"] if args.dataset == "both" else [args.dataset]
    opt_exp_ids = (
        [x.strip() for x in args.opt_exp_ids.split(",") if x.strip()]
        if args.opt_exp_ids
        else None
    )
    os.makedirs(args.out_dir, exist_ok=True)

    all_results = {}
    for ds in datasets:
        res = run_all_local_v3_2_checks_for_dataset(
            dataset_key=ds,
            device_str=args.device,
            n_bootstrap=args.n_bootstrap,
            opt_dir=args.opt_dir,
            opt_exp_ids=opt_exp_ids,
        )
        all_results[ds] = res
        per_ds_path = os.path.join(args.out_dir, f"local_validation_v3_2_{ds}.json")
        with open(per_ds_path, "w", encoding="utf-8") as f:
            json.dump(res, f, indent=2)
        print(f"Saved {ds} v3.2 local validation -> {per_ds_path}", flush=True)

    # Merge any existing per-dataset validation files so single-dataset runs preserve prior results
    merged_results = {}
    for ds_name in ("eedi", "xes3g5m"):
        if ds_name in all_results:
            merged_results[ds_name] = all_results[ds_name]
        else:
            existing_p = os.path.join(args.out_dir, f"local_validation_v3_2_{ds_name}.json")
            if os.path.exists(existing_p):
                with open(existing_p, "r", encoding="utf-8") as ef:
                    merged_results[ds_name] = json.load(ef)

    combined_path = os.path.join(args.out_dir, "local_validation_v3_2_results.json")
    with open(combined_path, "w", encoding="utf-8") as f:
        json.dump(merged_results, f, indent=2)

    summary_md_path = os.path.join(args.out_dir, "local_validation_v3_2_summary.md")
    write_local_validation_summary_md(merged_results, summary_md_path)
    print(f"Saved combined results -> {combined_path}", flush=True)
    print(f"Saved Markdown summary -> {summary_md_path}", flush=True)


if __name__ == "__main__":
    main()
