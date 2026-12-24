"""
CLI Entry Point for FoundationalASSIST 10-Step Multimodal Preprocessing.

Usage:
    # Full 10-step pipeline (recommended on Google Colab L4 / A100):
    conda run -n kt-research-env python scripts/preprocess_foundational_assist.py \
        --config configs/dataset/foundational_assist.yaml

    # Run only Steps 1-3 locally to audit image URL recovery before starting Colab GPU:
    conda run -n kt-research-env python scripts/preprocess_foundational_assist.py \
        --steps 1 2 3 --image-workers 8

    # Resume from Step 4 (Ollama VLM/LLM solution recovery) with Drive backup:
    conda run -n kt-research-env python scripts/preprocess_foundational_assist.py \
        --steps 4 5 6 7 8 9 10 --workers 4 --drive-backup-dir /content/drive/MyDrive/kt_backup/FoundationalASSIST
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import shutil
import sys
from typing import Optional

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.data.foundational_assist_preprocessor import FoundationalASSISTPreprocessor
from src.utils.config import load_yaml_config
from src.utils.logger import get_logger
from src.utils.seed import set_seed


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="10-step multimodal preprocessing pipeline for FoundationalASSIST."
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/dataset/foundational_assist.yaml",
        help="Path to dataset YAML configuration.",
    )
    parser.add_argument(
        "--steps",
        type=int,
        nargs="+",
        default=[1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
        help="Subset of steps (1..10) to execute.",
    )
    parser.add_argument("--vlm-model", type=str, default=None, help="Override Ollama VLM model name.")
    parser.add_argument("--llm-model", type=str, default=None, help="Override Ollama LLM model name.")
    parser.add_argument("--workers", type=int, default=None, help="Parallel Ollama workers for Step 4.")
    parser.add_argument("--image-workers", type=int, default=None, help="Parallel download workers for Step 3.")
    parser.add_argument(
        "--drive-backup-dir",
        type=str,
        default=None,
        help="Optional Google Drive root for periodic backup of features/processed/splits.",
    )
    parser.add_argument("--skip-images", action="store_true", help="Skip HTTP downloads in Step 3.")
    parser.add_argument("--skip-vlm", action="store_true", help="Skip Ollama generation in Step 4.")
    parser.add_argument("--force", action="store_true", help="Delete cached step checkpoints before running.")
    return parser.parse_args()


def _make_drive_backup_fn(cfg: dict, drive_root: Optional[str]):
    if not drive_root:
        return None
    dst_root = Path(drive_root)
    dst_root.mkdir(parents=True, exist_ok=True)
    sync_pairs = [
        (Path(cfg.get("features_dir", "data/features/FoundationalASSIST")), dst_root / "features"),
        (Path(cfg.get("data_dir", "data/processed/FoundationalASSIST")), dst_root / "processed"),
        (Path(cfg.get("splits_dir", "data/splits/FoundationalASSIST")), dst_root / "splits"),
    ]

    def _backup() -> None:
        for src, dst in sync_pairs:
            if src.exists():
                dst.mkdir(parents=True, exist_ok=True)
                shutil.copytree(src, dst, dirs_exist_ok=True)

    return _backup


def main() -> None:
    args = parse_args()
    cfg = load_yaml_config(args.config)
    set_seed(int(cfg.get("seed", 42)))

    log_dir = Path("outputs/logs/preprocessing")
    log_dir.mkdir(parents=True, exist_ok=True)
    logger = get_logger("preprocess_fa", log_file=str(log_dir / "foundational_assist.log"))

    if args.force:
        feat_dir = Path(cfg.get("features_dir", "data/features/FoundationalASSIST"))
        for fname in (
            "step1_canonical_meta.json",
            "stem_texts_q.jsonl",
            "image_url_cache.jsonl",
            "solutions_s.jsonl",
            "extracted_embeddings.pt",
        ):
            fp = feat_dir / fname
            if fp.exists():
                fp.unlink()
        logger.info("[FORCE] Cleared prior intermediate feature checkpoints.")

    backup_fn = _make_drive_backup_fn(cfg, args.drive_backup_dir)
    preprocessor = FoundationalASSISTPreprocessor(cfg=cfg, logger=logger)
    preprocessor.run(
        steps=args.steps,
        vlm_model=args.vlm_model,
        llm_model=args.llm_model,
        workers=args.workers,
        image_workers=args.image_workers,
        skip_images=args.skip_images,
        skip_vlm=args.skip_vlm,
        drive_backup_fn=backup_fn,
    )
    if backup_fn is not None:
        logger.info(f"Running final backup sync to {args.drive_backup_dir} ...")
        backup_fn()
        logger.info("Final backup sync complete.")


if __name__ == "__main__":
    main()
