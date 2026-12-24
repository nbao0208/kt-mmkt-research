"""
Dataset Routing and Configuration Resolution Utilities for XES3G5M and Eedi (Task 3 & 4).

Centralizes dataset detection, dataset-isolated checkpoint/report/log paths,
DataLoader construction, and fold-specific ACD-MMKTv3 auxiliary metadata loading
so all training, evaluation, and ablation scripts operate identically across datasets.
"""

import os
from typing import Any, Dict, Optional, Tuple

import torch
from torch.utils.data import DataLoader

from src.data.assistments_dataset import (
    get_assistments_dataloaders,
    load_assistments_static_item_bank,
)
from src.data.eedi_dataset import get_eedi_dataloaders, load_eedi_static_item_bank
from src.data.foundational_assist_dataset import (
    get_foundational_assist_dataloaders,
    load_foundational_assist_static_item_bank,
)
from src.data.xes3g5m_dataset import get_xes3g5m_dataloaders, load_static_item_bank_optimized


ASSISTMENTS_DISPLAY_NAMES = {
    "assist2009": "ASSISTments 2009",
    "assist2012": "ASSISTments 2012",
    "assist2017": "ASSISTments 2017 Challenge",
}


def resolve_dataset_key(
    dataset_cfg: Optional[Dict[str, Any]] = None,
    dataset_arg: Optional[str] = None,
    data_dir: Optional[str] = None,
) -> str:
    """
    Determine canonical dataset key ('xes3g5m', 'eedi', 'foundational_assist',
    'assist2009', 'assist2012', or 'assist2017') from CLI flag, dataset config, or path.
    """
    if dataset_arg:
        arg_low = dataset_arg.strip().lower()
        if arg_low.startswith("eedi"):
            return "eedi"
        if arg_low.startswith("xes"):
            return "xes3g5m"
        if "foundational" in arg_low or arg_low == "fassist":
            return "foundational_assist"
        if "2009" in arg_low or arg_low == "assist09":
            return "assist2009"
        if "2012" in arg_low or arg_low == "assist12":
            return "assist2012"
        if "2017" in arg_low or arg_low == "assist17":
            return "assist2017"
        raise ValueError(f"Unsupported dataset identifier: {dataset_arg}")

    if dataset_cfg:
        name = str(dataset_cfg.get("dataset_name", "")).strip().lower()
        if name.startswith("eedi"):
            return "eedi"
        if "foundational" in name or name == "fassist":
            return "foundational_assist"
        if "2009" in name:
            return "assist2009"
        if "2012" in name:
            return "assist2012"
        if "2017" in name:
            return "assist2017"
        cfg_dir = str(dataset_cfg.get("data_dir", "")).strip().lower()
        if "eedi" in cfg_dir:
            return "eedi"
        if "foundational" in cfg_dir:
            return "foundational_assist"
        if "assist2009" in cfg_dir or "assistments2009" in cfg_dir:
            return "assist2009"
        if "assist2012" in cfg_dir or "assistments2012" in cfg_dir:
            return "assist2012"
        if "assist2017" in cfg_dir or "assistments2017" in cfg_dir:
            return "assist2017"

    if data_dir:
        d_low = str(data_dir).strip().lower()
        if "eedi" in d_low:
            return "eedi"
        if "foundational" in d_low:
            return "foundational_assist"
        if "assist2009" in d_low or "assistments2009" in d_low:
            return "assist2009"
        if "assist2012" in d_low or "assistments2012" in d_low:
            return "assist2012"
        if "assist2017" in d_low or "assistments2017" in d_low:
            return "assist2017"

    return "xes3g5m"


def resolve_dataset_paths(
    dataset_key: str,
    dataset_cfg: Optional[Dict[str, Any]] = None,
    train_cfg: Optional[Dict[str, Any]] = None,
    checkpoint_dir: Optional[str] = None,
    output_report_dir: Optional[str] = None,
    log_dir: Optional[str] = None,
    model_family: str = "acd_mmkt_v3",
) -> Dict[str, str]:
    """
    Resolve model- and dataset-isolated data, checkpoint, report, and log directories.
    Organizes outputs under outputs/{checkpoints,reports,logs}/<model_family>/<dataset_key>/.
    """
    is_eedi = dataset_key == "eedi"
    is_fa = dataset_key == "foundational_assist"
    is_assist = dataset_key in ASSISTMENTS_DISPLAY_NAMES
    if is_eedi:
        default_data_dir = "data/processed/Eedi"
    elif is_fa:
        default_data_dir = "data/processed/FoundationalASSIST"
    elif is_assist:
        default_data_dir = f"data/processed/{dataset_key}/acd_v3"
    else:
        default_data_dir = "data/processed/XES3G5M"

    data_dir = (
        (dataset_cfg or {}).get("data_dir")
        or (train_cfg or {}).get("data_dir")
        or default_data_dir
    )

    # Isolate checkpoints/reports/logs by model family and dataset unless explicitly overridden
    default_ckpt = f"outputs/checkpoints/{model_family}/{dataset_key}"
    default_rep = f"outputs/reports/{model_family}/{dataset_key}"
    default_log = f"outputs/logs/{model_family}/{dataset_key}"

    all_known_keys = ("xes3g5m", "eedi", "foundational_assist", "assist2009", "assist2012", "assist2017")

    def _safe_cfg_path(cfg_val: Optional[str], default_val: str) -> str:
        if not cfg_val:
            return default_val
        low = str(cfg_val).lower()
        # Reject shared train_cfg paths hardcoded to a different dataset
        for other_key in all_known_keys:
            if other_key != dataset_key and other_key in low:
                return default_val
        return str(cfg_val)

    if checkpoint_dir is not None and checkpoint_dir not in ("outputs/checkpoints", "outputs/checkpoints/"):
        resolved_ckpt = checkpoint_dir
    else:
        resolved_ckpt = _safe_cfg_path((train_cfg or {}).get("checkpoint_dir"), default_ckpt)

    if output_report_dir is not None and output_report_dir not in ("outputs/reports", "outputs/reports/"):
        resolved_rep = output_report_dir
    else:
        resolved_rep = _safe_cfg_path((train_cfg or {}).get("output_report_dir"), default_rep)

    if log_dir is not None and log_dir not in ("outputs/logs", "outputs/logs/"):
        resolved_log = log_dir
    else:
        resolved_log = _safe_cfg_path((train_cfg or {}).get("log_dir"), default_log)

    if is_eedi:
        display_name = "Eedi NeurIPS 2020 (Task 3 & 4)"
    elif is_fa:
        display_name = "FoundationalASSIST"
    elif is_assist:
        display_name = ASSISTMENTS_DISPLAY_NAMES[dataset_key]
    else:
        display_name = "XES3G5M"
    return {
        "dataset_key": dataset_key,
        "display_name": display_name,
        "data_dir": data_dir,
        "checkpoint_dir": resolved_ckpt,
        "output_report_dir": resolved_rep,
        "log_dir": resolved_log,
    }


def load_static_item_bank_for_dataset(
    dataset_key: str,
    data_dir: str,
    model_type: str = "acd_mmkt_v3",
) -> Dict[str, Any]:
    """Load Tier 1 static item bank using the dataset-appropriate loader."""
    if dataset_key == "eedi":
        return load_eedi_static_item_bank(data_dir, model_type=model_type)
    if dataset_key == "foundational_assist":
        return load_foundational_assist_static_item_bank(data_dir, model_type=model_type)
    if dataset_key in ASSISTMENTS_DISPLAY_NAMES:
        return load_assistments_static_item_bank(data_dir, model_type=model_type)
    return load_static_item_bank_optimized(data_dir, model_type=model_type)


def get_dataloaders_for_dataset(
    dataset_key: str,
    data_dir: str,
    val_fold: int = 0,
    model_type: str = "acd_mmkt_v3",
    batch_size: int = 64,
    test_batch_size: int = 128,
    p_drop: float = 0.15,
    test_stride: int = 100,
    num_workers: int = 0,
    test_split: str = "unified",
) -> Tuple[DataLoader, DataLoader, DataLoader, Dict[str, Any]]:
    """Construct Train, Validation, and Test DataLoaders for any supported dataset."""
    if dataset_key == "eedi":
        return get_eedi_dataloaders(
            data_dir=data_dir,
            val_fold=val_fold,
            model_type=model_type,
            batch_size=batch_size,
            test_batch_size=test_batch_size,
            p_drop=p_drop,
            test_stride=test_stride,
            num_workers=num_workers,
            test_split=test_split,
        )
    if dataset_key == "foundational_assist":
        return get_foundational_assist_dataloaders(
            data_dir=data_dir,
            val_fold=val_fold,
            model_type=model_type,
            batch_size=batch_size,
            test_batch_size=test_batch_size,
            p_drop=p_drop,
            test_stride=test_stride,
            num_workers=num_workers,
        )
    if dataset_key in ASSISTMENTS_DISPLAY_NAMES:
        return get_assistments_dataloaders(
            data_dir=data_dir,
            val_fold=val_fold,
            model_type=model_type,
            batch_size=batch_size,
            test_batch_size=test_batch_size,
            num_workers=num_workers,
        )
    return get_xes3g5m_dataloaders(
        data_dir=data_dir,
        val_fold=val_fold,
        model_type=model_type,
        batch_size=batch_size,
        test_batch_size=test_batch_size,
        p_drop=p_drop,
        test_stride=test_stride,
        num_workers=num_workers,
    )


def resolve_split_tag(dataset_key: str, test_split: Optional[str] = "unified") -> str:
    """Return filename suffix to isolate non-unified Eedi splits without altering defaults."""
    split_val = (test_split or "unified").strip().lower()
    if dataset_key == "eedi" and split_val != "unified":
        return f"_{split_val}"
    return ""


def load_acd_v3_fold_metadata(
    data_dir: str,
    val_fold: int,
    num_questions: int,
    default_error_prob: float = 0.20,
    default_logit_prior: float = -1.37,
) -> Dict[str, Any]:
    """
    Load fold-specific empirical Bayes priors and auxiliary metadata from acd_v3_aux_metadata.pt.
    Falls back cleanly using dataset item count if metadata file is unavailable.
    """
    aux_path = os.path.join(data_dir, "acd_v3_aux_metadata.pt")
    if os.path.exists(aux_path):
        aux_data = torch.load(aux_path, map_location="cpu", weights_only=False)
        return {
            "aux_data": aux_data,
            "aux_path": aux_path,
            "mu_concept_prior": aux_data["mu_concept_folds"][val_fold],
            "mu_prior_prob": aux_data["mu_prior_folds"][val_fold],
            "n_q": aux_data["N_q_folds"][val_fold],
            "d_q": aux_data["D_q_folds"][val_fold],
            "omega_q": aux_data["omega_q_folds"][val_fold],
        }

    return {
        "aux_data": None,
        "aux_path": None,
        "mu_concept_prior": torch.full((num_questions,), default_logit_prior, dtype=torch.float32),
        "mu_prior_prob": torch.full((num_questions,), default_error_prob, dtype=torch.float32),
        "n_q": torch.zeros(num_questions, dtype=torch.int64),
        "d_q": torch.full((num_questions,), default_error_prob, dtype=torch.float32),
        "omega_q": torch.zeros(num_questions, dtype=torch.float32),
    }
