"""
Centralized configuration for the ACD-MMKTv3 & ACD-MMKTv3.1 Fold-0 visualization system.

Isolates dataset artifacts, Fold-0 checkpoints (auto-discovering ACD-MMKTv3.1
Pairwise GCN and Standard 0-Layer variants), pre-generated Fold-0 baseline
predictions, offline 2PL-IRT anchors, and runtime cache directories separately
for Eedi and XES3G5M.
"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional


PROJECT_ROOT = Path(__file__).resolve().parent.parent
VISUALIZATION_DIR = PROJECT_ROOT / "visualization"
STATIC_DIR = VISUALIZATION_DIR / "static"
CACHE_DIR = VISUALIZATION_DIR / "cache"
CACHE_DIR.mkdir(parents=True, exist_ok=True)

EEDI_FEATURES_DIR = PROJECT_ROOT / "data" / "features" / "Eedi"
EEDI_SPLITS_DIR = PROJECT_ROOT / "data" / "splits" / "Eedi"
TRANSLATION_DB_PATH = CACHE_DIR / "xes3g5m_translations.sqlite"
V3_1_REPORT_JSON_PATH = (
    PROJECT_ROOT / "outputs" / "reports" / "acd_mmkt_v3_1" / "acd_mmkt_v3_1_fold0_results.json"
)


@dataclass(frozen=True)
class ACDModelSpec:
    """Immutable metadata and visual identity for an ACD-MMKT model variant."""

    key: str
    display_name: str
    short_name: str
    version: str
    color: str
    always_visible: bool
    concept_mode: str
    report_exp_id: Optional[str] = None
    description: str = ""


ACD_MODEL_SPECS: Dict[str, ACDModelSpec] = {
    "acd_mmkt_v3": ACDModelSpec(
        key="acd_mmkt_v3",
        display_name="ACD-MMKTv3",
        short_name="v3",
        version="v3",
        color="#2563EB",
        always_visible=True,
        concept_mode="hgnn_2layer",
        report_exp_id="ref_v3_full",
        description="Original 2-layer HGNN + 1D Gram-Schmidt + 3-term LLTM + CTT loss",
    ),
    "acd_mmkt_v3_1_pairwise_gcn": ACDModelSpec(
        key="acd_mmkt_v3_1_pairwise_gcn",
        display_name="ACD-MMKTv3.1 (Pairwise GCN)",
        short_name="v3.1 (GCN)",
        version="v3_1",
        color="#BE185D",
        always_visible=True,
        concept_mode="pairwise_gcn",
        report_exp_id="v3_1_pairwise_gcn",
        description="Recommended v3.1: 1-layer Pairwise GCN + LLTM-R (ε_q) + Query-Decoupled + Pairwise Ebbinghaus + IRT-IW",
    ),
    "acd_mmkt_v3_1_standard": ACDModelSpec(
        key="acd_mmkt_v3_1_standard",
        display_name="ACD-MMKTv3.1 (Standard 0-Layer)",
        short_name="v3.1 (0-Layer)",
        version="v3_1",
        color="#4F46E5",
        always_visible=False,
        concept_mode="zero_layer_semantic",
        report_exp_id="v3_1_standard",
        description="Lightweight v3.1: 0-layer Semantic KC + LLTM-R (ε_q) + Query-Decoupled + Pairwise Ebbinghaus + IRT-IW",
    ),
}

ACD_MODEL_ORDER: List[str] = [
    "acd_mmkt_v3",
    "acd_mmkt_v3_1_pairwise_gcn",
    "acd_mmkt_v3_1_standard",
]
BASELINE_MODELS: List[str] = ["dkt", "dkvmn", "sakt"]
MODEL_ORDER: List[str] = ACD_MODEL_ORDER + BASELINE_MODELS

MODEL_DISPLAY_NAMES: Dict[str, str] = {
    **{k: spec.display_name for k, spec in ACD_MODEL_SPECS.items()},
    "dkt": "DKT",
    "dkvmn": "DKVMN",
    "sakt": "SAKT",
}
MODEL_COLORS: Dict[str, str] = {
    **{k: spec.color for k, spec in ACD_MODEL_SPECS.items()},
    "dkt": "#D97706",
    "dkvmn": "#0D9488",
    "sakt": "#9333EA",
}


def normalize_model_key(model_key: Optional[str]) -> str:
    """Normalize user/API model aliases into canonical ACD_MODEL_SPECS keys."""
    if not model_key:
        return "acd_mmkt_v3"
    raw = model_key.strip().lower().replace("-", "_").replace(".", "_")
    aliases = {
        "v3": "acd_mmkt_v3",
        "v3_0": "acd_mmkt_v3",
        "acd_mmkt_v3": "acd_mmkt_v3",
        "ref_v3_full": "acd_mmkt_v3",
        "v3_1": "acd_mmkt_v3_1_pairwise_gcn",
        "acd_mmkt_v3_1": "acd_mmkt_v3_1_pairwise_gcn",
        "v3_1_pairwise_gcn": "acd_mmkt_v3_1_pairwise_gcn",
        "pairwise_gcn": "acd_mmkt_v3_1_pairwise_gcn",
        "acd_mmkt_v3_1_pairwise_gcn": "acd_mmkt_v3_1_pairwise_gcn",
        "v3_1_standard": "acd_mmkt_v3_1_standard",
        "standard": "acd_mmkt_v3_1_standard",
        "acd_mmkt_v3_1_standard": "acd_mmkt_v3_1_standard",
        "zero_layer_semantic": "acd_mmkt_v3_1_standard",
    }
    if raw in aliases:
        return aliases[raw]
    raise KeyError(
        f"Unsupported model '{model_key}'. Expected one of {ACD_MODEL_ORDER}."
    )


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
    offline_2pl_irt_path: Path
    v3_1_checkpoint_candidates: Dict[str, List[Path]] = field(default_factory=dict)


def _build_v3_1_candidates(ds_dir_name: str) -> Dict[str, List[Path]]:
    """Build ordered candidate checkpoint paths matching Colab and local v3.1 training layouts."""
    v31_fold0_root = PROJECT_ROOT / "outputs" / "checkpoints" / "acd_mmkt_v3_1_fold0"
    v31_root = PROJECT_ROOT / "outputs" / "checkpoints" / "acd_mmkt_v3_1"
    return {
        "acd_mmkt_v3_1_pairwise_gcn": [
            v31_fold0_root / ds_dir_name / "v3_1_pairwise_gcn" / "best_model.pt",
            v31_root / "fold0" / ds_dir_name / "v3_1_pairwise_gcn" / "best_model.pt",
            v31_root / ds_dir_name / "v3_1_pairwise_gcn" / "best_model.pt",
            v31_root / ds_dir_name / "acd_mmkt_v3_1_fold0_pairwise_gcn" / "best_model.pt",
            v31_root / "fold0" / ds_dir_name / "pairwise_gcn" / "best_model.pt",
        ],
        "acd_mmkt_v3_1_standard": [
            v31_fold0_root / ds_dir_name / "v3_1_standard" / "best_model.pt",
            v31_root / "fold0" / ds_dir_name / "v3_1_standard" / "best_model.pt",
            v31_root / ds_dir_name / "v3_1_standard" / "best_model.pt",
            v31_root / ds_dir_name / "acd_mmkt_v3_1_fold0_zero_layer_semantic" / "best_model.pt",
            v31_root / "fold0" / ds_dir_name / "standard" / "best_model.pt",
        ],
    }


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
            / "acd_mmkt_v3"
            / "eedi"
            / "acd_mmkt_v3_full_5fold"
            / "acd_mmkt_v3_fold0"
            / "best_model.pt"
        ),
        acd_preds_path=(
            PROJECT_ROOT
            / "outputs"
            / "checkpoints"
            / "acd_mmkt_v3"
            / "eedi"
            / "acd_mmkt_v3_full_5fold"
            / "acd_mmkt_v3_fold0"
            / "test_predictions.npy"
        ),
        acd_targets_path=(
            PROJECT_ROOT
            / "outputs"
            / "checkpoints"
            / "acd_mmkt_v3"
            / "eedi"
            / "acd_mmkt_v3_full_5fold"
            / "acd_mmkt_v3_fold0"
            / "test_targets.npy"
        ),
        baseline_preds_paths={
            "dkt": PROJECT_ROOT / "outputs" / "checkpoints" / "pykt_baselines" / "eedi" / "dkt" / "dkt_fold0" / "test_preds.npy",
            "dkvmn": PROJECT_ROOT / "outputs" / "checkpoints" / "pykt_baselines" / "eedi" / "dkvmn" / "dkvmn_fold0" / "test_preds.npy",
            "sakt": PROJECT_ROOT / "outputs" / "checkpoints" / "pykt_baselines" / "eedi" / "sakt" / "sakt_fold0" / "test_preds.npy",
        },
        item_cache_path=CACHE_DIR / "eedi_item_cache_fold0.pt",
        student_index_path=CACHE_DIR / "eedi_student_index_fold0.json",
        stem_224_cache_dir=CACHE_DIR / "eedi_stem_224",
        offline_2pl_irt_path=(
            PROJECT_ROOT / "outputs" / "reports" / "acd_mmkt_v3" / "local_validation" / "eedi_fold0_offline_2pl_irt.pt"
        ),
        v3_1_checkpoint_candidates=_build_v3_1_candidates("eedi"),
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
            / "acd_mmkt_v3"
            / "xes3g5m"
            / "acd_mmkt_v3_full_5fold"
            / "acd_mmkt_v3_fold0"
            / "best_model.pt"
        ),
        acd_preds_path=(
            PROJECT_ROOT
            / "outputs"
            / "checkpoints"
            / "acd_mmkt_v3"
            / "xes3g5m"
            / "acd_mmkt_v3_full_5fold"
            / "acd_mmkt_v3_fold0"
            / "test_predictions.npy"
        ),
        acd_targets_path=(
            PROJECT_ROOT
            / "outputs"
            / "checkpoints"
            / "acd_mmkt_v3"
            / "xes3g5m"
            / "acd_mmkt_v3_full_5fold"
            / "acd_mmkt_v3_fold0"
            / "test_targets.npy"
        ),
        baseline_preds_paths={
            "dkt": PROJECT_ROOT / "outputs" / "checkpoints" / "pykt_baselines" / "xes3g5m" / "dkt" / "dkt_fold0" / "test_preds.npy",
            "dkvmn": PROJECT_ROOT / "outputs" / "checkpoints" / "pykt_baselines" / "xes3g5m" / "dkvmn" / "dkvmn_fold0" / "test_preds.npy",
            "sakt": PROJECT_ROOT / "outputs" / "checkpoints" / "pykt_baselines" / "xes3g5m" / "sakt" / "sakt_fold0" / "test_preds.npy",
        },
        item_cache_path=CACHE_DIR / "xes3g5m_item_cache_fold0.pt",
        student_index_path=CACHE_DIR / "xes3g5m_student_index_fold0.json",
        stem_224_cache_dir=CACHE_DIR / "xes3g5m_stem_224",
        offline_2pl_irt_path=(
            PROJECT_ROOT / "outputs" / "reports" / "acd_mmkt_v3" / "local_validation" / "xes3g5m_fold0_offline_2pl_irt.pt"
        ),
        v3_1_checkpoint_candidates=_build_v3_1_candidates("xes3g5m"),
    ),
}


def get_dataset_config(dataset_key: str) -> DatasetPathsConfig:
    """Resolve canonical DatasetPathsConfig or raise KeyError if invalid."""
    key = dataset_key.strip().lower()
    if key.startswith("eedi"):
        return DATASET_CONFIGS["eedi"]
    if key.startswith("xes"):
        return DATASET_CONFIGS["xes3g5m"]
    raise KeyError(f"Unsupported dataset '{dataset_key}'. Expected 'eedi' or 'xes3g5m'.")


def resolve_model_checkpoint(dataset_key: str, model_key: str) -> Optional[Path]:
    """Return the first existing Fold-0 checkpoint path for (dataset_key, model_key), or None."""
    cfg = get_dataset_config(dataset_key)
    norm_model = normalize_model_key(model_key)
    if norm_model == "acd_mmkt_v3":
        return cfg.acd_checkpoint_path if cfg.acd_checkpoint_path.exists() else None
    for cand in cfg.v3_1_checkpoint_candidates.get(norm_model, []):
        if cand.exists():
            return cand
    return None


def get_expected_checkpoint_path(dataset_key: str, model_key: str) -> Path:
    """Return the primary canonical checkpoint path expected on disk for guidance messages."""
    cfg = get_dataset_config(dataset_key)
    norm_model = normalize_model_key(model_key)
    if norm_model == "acd_mmkt_v3":
        return cfg.acd_checkpoint_path
    cands = cfg.v3_1_checkpoint_candidates.get(norm_model, [])
    return cands[0] if cands else (PROJECT_ROOT / "outputs" / "checkpoints" / "acd_mmkt_v3_1_fold0" / cfg.key / norm_model / "best_model.pt")


def get_model_cache_paths(dataset_key: str, model_key: str) -> Dict[str, Path]:
    """
    Resolve per-model item cache, student index, and fallback prediction paths.
    Preserves legacy filenames for ACD-MMKTv3 to stay 100% backward-compatible.
    """
    cfg = get_dataset_config(dataset_key)
    norm_model = normalize_model_key(model_key)
    if norm_model == "acd_mmkt_v3":
        return {
            "item_cache_path": cfg.item_cache_path,
            "student_index_path": cfg.student_index_path,
            "fallback_preds_path": CACHE_DIR / f"{cfg.key}_{norm_model}_preds_fold0.npy",
        }
    return {
        "item_cache_path": CACHE_DIR / f"{cfg.key}_{norm_model}_item_cache_fold0.pt",
        "student_index_path": CACHE_DIR / f"{cfg.key}_{norm_model}_student_index_fold0.json",
        "fallback_preds_path": CACHE_DIR / f"{cfg.key}_{norm_model}_preds_fold0.npy",
    }
