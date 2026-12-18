"""
CLI Entry Point for Exp 4.1: Rebuilding Clean Eedi Tier-1 Artifacts (`Eedi-Clean-v2`).

Supports generating pure-text mathematical solutions (`Qwen/Qwen2.5-Math-7B-Instruct`)
without slide images and extracting OCR-cleaned 14x14=196 spatial visual patches using
both CLIP ViT-B/16 (`data/processed/Eedi_clean_v2`) and SigLIP (`data/processed/Eedi_clean_v2_siglip`).

Usage:
    conda run -n kt-research-env python scripts/build_eedi_clean_v2.py --step all
"""

import argparse
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.eedi_clean_v2_builder import (
    build_eedi_clean_v2_tier1_packages,
    generate_clean_v2_solutions_hf,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build Eedi-Clean-v2 Tier-1 multimodal datasets for Exp 4.1.")
    parser.add_argument("--step", type=str, choices=["solutions", "features", "all"], default="all")
    parser.add_argument("--model-name", type=str, default="Qwen/Qwen2.5-Math-7B-Instruct")
    parser.add_argument("--load-in-4bit", action="store_true")
    parser.add_argument("--skip-siglip", action="store_true")
    parser.add_argument("--limit-qids", type=int, default=None, help="Optional subset limit for debugging")
    parser.add_argument("--raw-images-dir", type=str, default="data/raw/Eedi NeurIPS 2020/data_extracted/data/images")
    parser.add_argument("--features-dir", type=str, default="data/features/Eedi")
    parser.add_argument("--out-features-dir", type=str, default="data/features/Eedi_clean_v2")
    parser.add_argument("--orig-processed-dir", type=str, default="data/processed/Eedi")
    parser.add_argument("--out-clip-dir", type=str, default="data/processed/Eedi_clean_v2")
    parser.add_argument("--out-siglip-dir", type=str, default="data/processed/Eedi_clean_v2_siglip")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.step in ("solutions", "all"):
        generate_clean_v2_solutions_hf(
            features_dir=args.features_dir,
            out_features_dir=args.out_features_dir,
            model_name=args.model_name,
            load_in_4bit=args.load_in_4bit,
            limit_qids=args.limit_qids,
        )
    if args.step in ("features", "all"):
        build_eedi_clean_v2_tier1_packages(
            raw_images_dir=args.raw_images_dir,
            features_dir=args.features_dir,
            out_features_dir=args.out_features_dir,
            orig_processed_dir=args.orig_processed_dir,
            out_clip_dir=args.out_clip_dir,
            out_siglip_dir=args.out_siglip_dir,
            skip_siglip=args.skip_siglip,
        )


if __name__ == "__main__":
    main()
