"""
Centralized configuration for the ACD-MMKTv3 Fold-0 visualization system.

Isolates dataset artifacts, Fold-0 checkpoints, pre-generated Fold-0 baseline
predictions, and runtime cache directories separately for Eedi and XES3G5M.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Dict


PROJECT_ROOT = Path(__file__).resolve().parent.parent
VISUALIZATION_DIR = PROJECT_ROOT / "visualization"
STATIC_DIR = VISUALIZATION_DIR / "static"
CACHE_DIR = VISUALIZATION_DIR / "cache"
CACHE_DIR.mkdir(parents=True, exist_ok=True)


@dataclass(frozen=True)
class DatasetPathsConfig:
    """Immutable path and parameter configuration for a single benchmark dataset."""

    key: str
    display_name: str
    short_name: str
    language: str
    num_questions: int
    num_kcs: int
    num_test_students: int
    num_eval_interactions: int
    processed_dir: Path
    raw_dir: Path
    raw_images_dir: Path
    static_item_bank_path: Path
    mg_item_bank_path: Path
    aux_metadata_path: Path
    sequences_test_path: Path
    acd_checkpoint_path: Path
    acd_preds_path: Path
    acd_targets_path: Path
    baseline_preds_paths: Dict[str, Path]
    item_cache_path: Path
    student_index_path: Path
    stem_224_cache_dir: Path


DATASET_CONFIGS: Dict[str, DatasetPathsConfig] = {
    "eedi": DatasetPathsConfig(
        key="eedi",
        display_name="Eedi NeurIPS 2020 (Task 3 & 4)",
        short_name="Eedi",
        language="en",
        num_questions=948,
        num_kcs=85,
        num_test_students=1230,
        num_eval_interactions=124960,
        processed_dir=PROJECT_ROOT / "data" / "processed" / "Eedi",
        raw_dir=PROJECT_ROOT / "data" / "raw" / "Eedi NeurIPS 2020" / "data_extracted" / "data",
        raw_images_dir=PROJECT_ROOT / "data" / "raw" / "Eedi NeurIPS 2020" / "data_extracted" / "data" / "images",
        static_item_bank_path=PROJECT_ROOT / "data" / "processed" / "Eedi" / "static_item_bank.pt",
        mg_item_bank_path=PROJECT_ROOT / "data" / "processed" / "Eedi" / "mg_static_item_bank.pt",
        aux_metadata_path=PROJECT_ROOT / "data" / "processed" / "Eedi" / "acd_v3_aux_metadata.pt",
        sequences_test_path=PROJECT_ROOT / "data" / "processed" / "Eedi" / "sequences_test.pt",
        acd_checkpoint_path=(
            PROJECT_ROOT
            / "outputs"
            / "checkpoints"
            / "eedi"
            / "acd_mmkt_v3_full_5fold"
            / "acd_mmkt_v3_fold0"
            / "best_model.pt"
        ),
        acd_preds_path=(
            PROJECT_ROOT
            / "outputs"
            / "checkpoints"
            / "eedi"
            / "acd_mmkt_v3_full_5fold"
            / "acd_mmkt_v3_fold0"
            / "test_predictions.npy"
        ),
        acd_targets_path=(
            PROJECT_ROOT
            / "outputs"
            / "checkpoints"
            / "eedi"
            / "acd_mmkt_v3_full_5fold"
            / "acd_mmkt_v3_fold0"
            / "test_targets.npy"
        ),
        baseline_preds_paths={
            "dkt": PROJECT_ROOT / "outputs" / "checkpoints" / "eedi" / "dkt_fold0" / "test_preds.npy",
            "dkvmn": PROJECT_ROOT / "outputs" / "checkpoints" / "eedi" / "dkvmn_fold0" / "test_preds.npy",
            "sakt": PROJECT_ROOT / "outputs" / "checkpoints" / "eedi" / "sakt_fold0" / "test_preds.npy",
        },
        item_cache_path=CACHE_DIR / "eedi_item_cache_fold0.pt",
        student_index_path=CACHE_DIR / "eedi_student_index_fold0.json",
        stem_224_cache_dir=CACHE_DIR / "eedi_stem_224",
    ),
    "xes3g5m": DatasetPathsConfig(
        key="xes3g5m",
        display_name="XES3G5M (Multimodal K-12 Math)",
        short_name="XES3G5M",
        language="zh",
        num_questions=7652,
        num_kcs=1175,
        num_test_students=3613,
        num_eval_interactions=1099197,
        processed_dir=PROJECT_ROOT / "data" / "processed" / "XES3G5M",
        raw_dir=PROJECT_ROOT / "data" / "raw" / "XES3G5M",
        raw_images_dir=PROJECT_ROOT / "data" / "raw" / "XES3G5M" / "metadata" / "images",
        static_item_bank_path=PROJECT_ROOT / "data" / "processed" / "XES3G5M" / "static_item_bank.pt",
        mg_item_bank_path=PROJECT_ROOT / "data" / "processed" / "XES3G5M" / "mg_static_item_bank.pt",
        aux_metadata_path=PROJECT_ROOT / "data" / "processed" / "XES3G5M" / "acd_v3_aux_metadata.pt",
        sequences_test_path=PROJECT_ROOT / "data" / "processed" / "XES3G5M" / "sequences_test.pt",
        acd_checkpoint_path=(
            PROJECT_ROOT
            / "outputs"
            / "checkpoints"
            / "acd_mmkt_v3_full_5fold"
            / "acd_mmkt_v3_fold0"
            / "best_model.pt"
        ),
        acd_preds_path=(
            PROJECT_ROOT
            / "outputs"
            / "checkpoints"
            / "acd_mmkt_v3_full_5fold"
            / "acd_mmkt_v3_fold0"
            / "test_predictions.npy"
        ),
        acd_targets_path=(
            PROJECT_ROOT
            / "outputs"
            / "checkpoints"
            / "acd_mmkt_v3_full_5fold"
            / "acd_mmkt_v3_fold0"
            / "test_targets.npy"
        ),
        baseline_preds_paths={
            "dkt": PROJECT_ROOT / "outputs" / "checkpoints" / "dkt_fold0" / "test_preds.npy",
            "dkvmn": PROJECT_ROOT / "outputs" / "checkpoints" / "dkvmn_fold0" / "test_preds.npy",
            "sakt": PROJECT_ROOT / "outputs" / "checkpoints" / "sakt_fold0" / "test_preds.npy",
        },
        item_cache_path=CACHE_DIR / "xes3g5m_item_cache_fold0.pt",
        student_index_path=CACHE_DIR / "xes3g5m_student_index_fold0.json",
        stem_224_cache_dir=CACHE_DIR / "xes3g5m_stem_224",
    ),
}

EEDI_FEATURES_DIR = PROJECT_ROOT / "data" / "features" / "Eedi"
EEDI_SPLITS_DIR = PROJECT_ROOT / "data" / "splits" / "Eedi"
TRANSLATION_DB_PATH = CACHE_DIR / "xes3g5m_translations.sqlite"

MODEL_ORDER = ["acd_mmkt_v3", "dkt", "dkvmn", "sakt"]
MODEL_DISPLAY_NAMES = {
    "acd_mmkt_v3": "ACD-MMKTv3",
    "dkt": "DKT",
    "dkvmn": "DKVMN",
    "sakt": "SAKT",
}
MODEL_COLORS = {
    "acd_mmkt_v3": "#2563EB",
    "dkt": "#D97706",
    "dkvmn": "#0D9488",
    "sakt": "#9333EA",
}


def get_dataset_config(dataset_key: str) -> DatasetPathsConfig:
    """Resolve canonical DatasetPathsConfig or raise KeyError if invalid."""
    key = dataset_key.strip().lower()
    if key.startswith("eedi"):
        return DATASET_CONFIGS["eedi"]
    if key.startswith("xes"):
        return DATASET_CONFIGS["xes3g5m"]
    raise KeyError(f"Unsupported dataset '{dataset_key}'. Expected 'eedi' or 'xes3g5m'.")
