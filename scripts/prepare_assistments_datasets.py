"""
CLI Entry Point for Official pyKT + Split-Aligned ACD-MMKTv3.2 Preprocessing on
ASSISTments Benchmarks (assist2009, assist2012, assist2017).

Usage:
    conda run -n kt-research-env python scripts/prepare_assistments_datasets.py --datasets all
    conda run -n kt-research-env python scripts/prepare_assistments_datasets.py --datasets assist2009 assist2017 --force
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.data.assistments_preprocessor import (
    ASSISTMENTS_SPECS,
    preprocess_assistments_dataset,
    resolve_assistments_key,
)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Preprocess ASSISTments 2009, 2012, and 2017Chall using official pyKT 5-fold splits."
    )
    parser.add_argument(
        "--datasets",
        type=str,
        nargs="+",
        default=["all"],
        help="Target datasets ('all' or subset of assist2009, assist2012, assist2017).",
    )
    parser.add_argument(
        "--min-seq-len",
        type=int,
        default=3,
        help="Minimum student interaction length for pyKT split_datasets (default: 3).",
    )
    parser.add_argument(
        "--maxlen",
        type=int,
        default=200,
        help="Maximum sequence window length (default: 200).",
    )
    parser.add_argument(
        "--test-stride",
        type=int,
        default=100,
        help="Context-preserving test window stride for ACD-MMKTv3.2 adapter (default: 100).",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Force regeneration even if preprocessed artifacts already exist.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    if len(args.datasets) == 1 and args.datasets[0].lower() == "all":
        targets = list(ASSISTMENTS_SPECS.keys())
    else:
        targets = [resolve_assistments_key(d) for d in args.datasets]

    for key in targets:
        summary = preprocess_assistments_dataset(
            dataset_name=key,
            min_seq_len=args.min_seq_len,
            maxlen=args.maxlen,
            test_stride=args.test_stride,
            force=args.force,
        )
        print(
            f"[DONE] {key}: num_questions={summary['num_questions']}, "
            f"num_kcs={summary['num_kcs']}, test_eval={summary['test_eval_interactions']}"
        )


if __name__ == "__main__":
    main()
