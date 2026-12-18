"""
Phase 4 Fold-0 Colab Orchestrator: Deep Multimodal Proof (`Exp 4.1`) & Cold-Start/Few-Shot
Scaling Curves (`Exp 4.2`) on Locked `ACD-MMKTv3.2 Lite`.

Implements Phase 4 of `plans/acd_mmkt_v3_optimization_and_validation_plan.md` with
strict output isolation (`outputs/checkpoints/acd_mmkt_v3_2_phase4/` and
`outputs/reports/acd_mmkt_v3_2_phase4/`) so zero prior artifacts are touched:

  - Exp 4.1 (`Eedi-Clean-v2`, Eedi Fold-0, Track A `post_diag_mode="none"`, 6 runs):
      * CLIP 14x14=196 (`data/processed/Eedi_clean_v2`):
        `exp4_1_v3_2_lite_full`, `exp4_1_v3_2_lite_wo_visual`,
        `exp4_1_v3_2_lite_wo_solution`, `exp4_1_akt_early_fusion`
      * SigLIP 14x14=196 (`data/processed/Eedi_clean_v2_siglip`):
        `exp4_1_siglip_v3_2_lite_full`, `exp4_1_siglip_akt_early_fusion`
      * Automated Tier-3 Visual Plausibility Audit (`grid_size=14` on `stem_224_clean/`).

  - Exp 4.2 (Cold-Start 15%/30% & Few-Shot Scaling K in {0, 5, 10, 20}, Track A):
      * 5 density regimes: `cold15_k0`, `cold30_k0`, `k5`, `k10`, `k20`
      * 6 models per regime: `v3_2_lite_full`, `v3_2_lite_wo_visual`,
        `v3_2_lite_wo_solution`, `akt_id`, `qikt`, `akt_early_fusion`
      * Leak-free train/val isolation + full recomputation of mu_concept, D_q, N_q, omega_q.
      * Synthesizes paired Bootstrap (2,000) + DeLong + Holm-Bonferroni tables and
        saves AUC-vs-K scaling curve figures (.png and .pdf).

Usage:
    python scripts/run_colab_phase4_multimodal_proof.py --exp 4.1 --profile colab_a100
    python scripts/run_colab_phase4_multimodal_proof.py --exp 4.2 --dataset eedi --regime all
"""

import argparse
import copy
from dataclasses import dataclass, field
import gc
import json
import math
import os
from pathlib import Path
import shutil
import sys
from typing import Any, Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.run_colab_fold0_v3_2_validation import (
    _evaluate_predictions,
    _extract_item_bank_snapshot,
    _run_psychometric_and_content_audit,
)
from scripts.run_colab_v3_2_plus_optimization import (
    _compute_slice_metrics,
    _evaluate_sota_predictions,
    _sync_exp_to_drive,
)
from src.data.dataset_router import get_dataloaders_for_dataset, resolve_dataset_paths
from src.data.eedi_clean_v2_builder import _link_tier2_sequences
from src.data.few_shot_cold_start import apply_few_shot_cold_start_mask
from src.evaluation.benchmark_statistics import (
    StudentClusterBootstrap,
    compute_binary_metrics,
    delong_pairwise_tests,
    holm_bonferroni,
    student_macro_auc,
)
from src.evaluation.local_validation_suite import (
    build_aligned_test_context,
    fit_offline_2pl_irt_fold_train,
    run_c12_monotonicity_audit,
)
from src.evaluation.v3_2_local_validation import (
    compute_sign_disagreement_metrics,
    run_tier3_plausibility_recovery_audit,
)
from src.models.baselines.sota_kt_models import SOTABaselineTrainer, build_sota_baseline
from src.models.mmkt.acd_mmkt_v3_2 import ACDMMKTv3_2
from src.training.acd_v3_2_trainer import ACDMMKTv3_2Trainer
from src.utils.config import load_yaml_config
from src.utils.logger import get_logger
from src.utils.seed import set_seed


DEFAULT_OUT_ROOT = "outputs/checkpoints/acd_mmkt_v3_2_phase4"
DEFAULT_REPORT_DIR = "outputs/reports/acd_mmkt_v3_2_phase4"
DEFAULT_LOCKED_PATH = "outputs/reports/acd_mmkt_v3_2_plus/final_locked_architecture_v3_2_lite.json"
DEFAULT_CLEAN_FEATURES_DIR = "data/features/Eedi_clean_v2"
DEFAULT_CLIP_CLEAN_DIR = "data/processed/Eedi_clean_v2"
DEFAULT_SIGLIP_CLEAN_DIR = "data/processed/Eedi_clean_v2_siglip"


REGIME_DEFS: Dict[str, Dict[str, Any]] = {
    "cold15_k0": {"holdout_ratio": 0.15, "k_shot": 0, "label": "15% Unseen (K=0)"},
    "cold30_k0": {"holdout_ratio": 0.30, "k_shot": 0, "label": "30% Unseen (K=0)"},
    "k5": {"holdout_ratio": 0.15, "k_shot": 5, "label": "15% Few-Shot (K=5)"},
    "k10": {"holdout_ratio": 0.15, "k_shot": 10, "label": "15% Few-Shot (K=10)"},
    "k20": {"holdout_ratio": 0.15, "k_shot": 20, "label": "15% Few-Shot (K=20)"},
}

EXP42_MODEL_ORDER = (
    "v3_2_lite_full",
    "v3_2_lite_wo_visual",
    "v3_2_lite_wo_solution",
    "akt_id",
    "qikt",
    "akt_early_fusion",
)


@dataclass
class Phase4ExpSpec:
    """Specification for a single Phase 4 training & evaluation run."""

    exp_id: str
    exp_group: str  # "4.1" or "4.2"
    dataset_key: str  # "eedi" or "xes3g5m"
    kind: str  # "v3_2_two_stage" or "sota_baseline"
    title: str
    backbone_tag: str = "default"
    model_key: str = "v3_2_lite_full"
    baseline_name: Optional[str] = None
    data_dir_override: Optional[str] = None
    regime_key: Optional[str] = None
    holdout_ratio: float = 0.0
    k_shot: int = -1
    model_overrides: Dict[str, Any] = field(default_factory=dict)
    train_overrides: Dict[str, Any] = field(default_factory=dict)


def load_locked_v3_2_lite_config(locked_path: str = DEFAULT_LOCKED_PATH) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Load the locked `ACD-MMKTv3.2 Lite` model & training configuration."""
    default_m = {
        "concept_mode": "pairwise_gcn",
        "gcn_layers": 1,
        "use_exercise_attn": False,
        "use_visual": True,
        "use_solution": True,
        "use_lltm_r_residual": True,
        "use_multimodal": True,
        "use_3pl_guessing": False,
        "kc_aware_decay": False,
        "split_batch_signal": False,
        "post_diag_mode": "none",
    }
    default_t = {
        "beta_d_stage1": 0.10,
        "beta_d_hold_epochs": 10,
        "beta_d_stage1_min": None,
        "lambda_sparse": 0.005,
        "stage2_freeze_sub1": False,
        "lambda_epsilon": 0.05,
        "lambda_c": 0.0,
        "random_prefix_prob": 0.0,
        "random_prefix_min_len": 50,
    }
    if locked_path and os.path.exists(locked_path):
        with open(locked_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        default_m.update(data.get("model_config", {}))
        default_t.update(data.get("train_config", {}))
    default_m["post_diag_mode"] = "none"
    return default_m, default_t


def build_exp4_1_specs(
    clip_data_dir: str = DEFAULT_CLIP_CLEAN_DIR,
    siglip_data_dir: str = DEFAULT_SIGLIP_CLEAN_DIR,
    locked_path: str = DEFAULT_LOCKED_PATH,
    skip_siglip: bool = False,
) -> List[Phase4ExpSpec]:
    """Build the 6 Exp 4.1 runs on `Eedi-Clean-v2` (CLIP 14x14 + SigLIP 14x14, Track A)."""
    base_m, base_t = load_locked_v3_2_lite_config(locked_path)
    specs = [
        Phase4ExpSpec(
            exp_id="exp4_1_v3_2_lite_full",
            exp_group="4.1",
            dataset_key="eedi",
            kind="v3_2_two_stage",
            title="Exp 4.1 (CLIP-196): ACD-MMKTv3.2 Lite Full (Clean-v2)",
            backbone_tag="clip196",
            model_key="v3_2_lite_full",
            data_dir_override=clip_data_dir,
            model_overrides={**base_m, "use_visual": True, "use_solution": True},
            train_overrides=dict(base_t),
        ),
        Phase4ExpSpec(
            exp_id="exp4_1_v3_2_lite_wo_visual",
            exp_group="4.1",
            dataset_key="eedi",
            kind="v3_2_two_stage",
            title="Exp 4.1 (CLIP-196): ACD-MMKTv3.2 Lite w/o Visual (Clean-v2)",
            backbone_tag="clip196",
            model_key="v3_2_lite_wo_visual",
            data_dir_override=clip_data_dir,
            model_overrides={**base_m, "use_visual": False, "use_solution": True},
            train_overrides={**base_t, "p_drop": 0.0},
        ),
        Phase4ExpSpec(
            exp_id="exp4_1_v3_2_lite_wo_solution",
            exp_group="4.1",
            dataset_key="eedi",
            kind="v3_2_two_stage",
            title="Exp 4.1 (CLIP-196): ACD-MMKTv3.2 Lite w/o Solution (Clean-v2)",
            backbone_tag="clip196",
            model_key="v3_2_lite_wo_solution",
            data_dir_override=clip_data_dir,
            model_overrides={**base_m, "use_visual": True, "use_solution": False},
            train_overrides=dict(base_t),
        ),
        Phase4ExpSpec(
            exp_id="exp4_1_akt_early_fusion",
            exp_group="4.1",
            dataset_key="eedi",
            kind="sota_baseline",
            title="Exp 4.1 (CLIP-196): AKT + Early Fusion (Clean-v2)",
            backbone_tag="clip196",
            model_key="akt_early_fusion",
            baseline_name="akt_early_fusion",
            data_dir_override=clip_data_dir,
        ),
    ]
    if not skip_siglip:
        specs.extend([
            Phase4ExpSpec(
                exp_id="exp4_1_siglip_v3_2_lite_full",
                exp_group="4.1",
                dataset_key="eedi",
                kind="v3_2_two_stage",
                title="Exp 4.1 (SigLIP-196): ACD-MMKTv3.2 Lite Full (Clean-v2)",
                backbone_tag="siglip196",
                model_key="v3_2_lite_full",
                data_dir_override=siglip_data_dir,
                model_overrides={**base_m, "use_visual": True, "use_solution": True},
                train_overrides=dict(base_t),
            ),
            Phase4ExpSpec(
                exp_id="exp4_1_siglip_akt_early_fusion",
                exp_group="4.1",
                dataset_key="eedi",
                kind="sota_baseline",
                title="Exp 4.1 (SigLIP-196): AKT + Early Fusion (Clean-v2)",
                backbone_tag="siglip196",
                model_key="akt_early_fusion",
                baseline_name="akt_early_fusion",
                data_dir_override=siglip_data_dir,
            ),
        ])
    return specs


def build_exp4_2_specs(
    dataset_arg: str = "both",
    regime_arg: str = "all",
    models_arg: Optional[str] = None,
    eedi_data_dir: Optional[str] = None,
    locked_path: str = DEFAULT_LOCKED_PATH,
) -> List[Phase4ExpSpec]:
    """Build Exp 4.2 Cold-Start (15%/30%) and Few-Shot Scaling (K in {0, 5, 10, 20}) runs."""
    base_m, base_t = load_locked_v3_2_lite_config(locked_path)
    datasets = ["eedi", "xes3g5m"] if dataset_arg == "both" else [dataset_arg]
    regimes = list(REGIME_DEFS.keys()) if regime_arg == "all" else [r.strip() for r in regime_arg.split(",") if r.strip()]
    for r in regimes:
        if r not in REGIME_DEFS:
            raise ValueError(f"Unknown Exp 4.2 regime '{r}'. Expected one of {list(REGIME_DEFS.keys())} or 'all'.")

    allowed_models = (
        [m.strip() for m in models_arg.split(",") if m.strip()]
        if models_arg
        else list(EXP42_MODEL_ORDER)
    )

    specs: List[Phase4ExpSpec] = []
    for ds in datasets:
        ds_dir_ov = eedi_data_dir if ds == "eedi" else None
        for reg in regimes:
            rdef = REGIME_DEFS[reg]
            hr = float(rdef["holdout_ratio"])
            k_shot = int(rdef["k_shot"])
            for mk in allowed_models:
                eid = f"exp4_2_{reg}_{mk}"
                if mk == "v3_2_lite_full":
                    sp = Phase4ExpSpec(
                        exp_id=eid, exp_group="4.2", dataset_key=ds, kind="v3_2_two_stage",
                        title=f"Exp 4.2 [{rdef['label']}]: ACD-MMKTv3.2 Lite Full",
                        model_key=mk, data_dir_override=ds_dir_ov, regime_key=reg, holdout_ratio=hr, k_shot=k_shot,
                        model_overrides={**base_m, "use_visual": True, "use_solution": True},
                        train_overrides=dict(base_t),
                    )
                elif mk == "v3_2_lite_wo_visual":
                    sp = Phase4ExpSpec(
                        exp_id=eid, exp_group="4.2", dataset_key=ds, kind="v3_2_two_stage",
                        title=f"Exp 4.2 [{rdef['label']}]: ACD-MMKTv3.2 Lite w/o Visual",
                        model_key=mk, data_dir_override=ds_dir_ov, regime_key=reg, holdout_ratio=hr, k_shot=k_shot,
                        model_overrides={**base_m, "use_visual": False, "use_solution": True},
                        train_overrides={**base_t, "p_drop": 0.0},
                    )
                elif mk == "v3_2_lite_wo_solution":
                    sp = Phase4ExpSpec(
                        exp_id=eid, exp_group="4.2", dataset_key=ds, kind="v3_2_two_stage",
                        title=f"Exp 4.2 [{rdef['label']}]: ACD-MMKTv3.2 Lite w/o Solution",
                        model_key=mk, data_dir_override=ds_dir_ov, regime_key=reg, holdout_ratio=hr, k_shot=k_shot,
                        model_overrides={**base_m, "use_visual": True, "use_solution": False},
                        train_overrides=dict(base_t),
                    )
                elif mk in ("akt_id", "qikt", "akt_early_fusion"):
                    sp = Phase4ExpSpec(
                        exp_id=eid, exp_group="4.2", dataset_key=ds, kind="sota_baseline",
                        title=f"Exp 4.2 [{rdef['label']}]: {mk}",
                        model_key=mk, baseline_name=mk, data_dir_override=ds_dir_ov,
                        regime_key=reg, holdout_ratio=hr, k_shot=k_shot,
                    )
                else:
                    raise ValueError(f"Unknown model_key '{mk}' for Exp 4.2.")
                specs.append(sp)
    return specs


def resolve_phase4_schedule(
    exp_arg: str,
    dataset_arg: str,
    regime_arg: str,
    models_arg: Optional[str] = None,
    clip_data_dir: str = DEFAULT_CLIP_CLEAN_DIR,
    siglip_data_dir: str = DEFAULT_SIGLIP_CLEAN_DIR,
    eedi_data_dir: Optional[str] = None,
    locked_path: str = DEFAULT_LOCKED_PATH,
    skip_siglip: bool = False,
) -> List[Phase4ExpSpec]:
    """Resolve ordered Phase 4 runs matching CLI filters."""
    scheduled: List[Phase4ExpSpec] = []
    if exp_arg in ("4.1", "all"):
        if dataset_arg in ("eedi", "both"):
            scheduled.extend(
                build_exp4_1_specs(
                    clip_data_dir=clip_data_dir,
                    siglip_data_dir=siglip_data_dir,
                    locked_path=locked_path,
                    skip_siglip=skip_siglip,
                )
            )
    if exp_arg in ("4.2", "all"):
        scheduled.extend(
            build_exp4_2_specs(
                dataset_arg=dataset_arg,
                regime_arg=regime_arg,
                models_arg=models_arg,
                eedi_data_dir=eedi_data_dir,
                locked_path=locked_path,
            )
        )
    return scheduled


def _compute_heldout_and_seen_metrics(
    preds: np.ndarray,
    targets: np.ndarray,
    q_ids_eval: np.ndarray,
    heldout_q_mask: np.ndarray,
    student_index: np.ndarray,
) -> Dict[str, Any]:
    """Compute held-out, seen, and overall AUC/ACC/Brier/ECE plus student-macro AUC."""
    is_held = heldout_q_mask[q_ids_eval]
    is_seen = ~is_held

    overall = compute_binary_metrics(preds, targets, num_ece_bins=15)
    overall["student_macro_auc"] = student_macro_auc(preds, targets, student_index)["macro_auc"]

    held_m: Dict[str, float] = {}
    if int(is_held.sum()) >= 10 and np.unique(targets[is_held]).size >= 2:
        held_m = compute_binary_metrics(preds[is_held], targets[is_held], num_ece_bins=15)

    seen_m: Dict[str, float] = {}
    if int(is_seen.sum()) >= 10 and np.unique(targets[is_seen]).size >= 2:
        seen_m = compute_binary_metrics(preds[is_seen], targets[is_seen], num_ece_bins=15)

    return {
        "overall": overall,
        "heldout": held_m,
        "seen": seen_m,
        "heldout_n": int(is_held.sum()),
        "seen_n": int(is_seen.sum()),
    }


def execute_phase4_experiment(
    spec: Phase4ExpSpec,
    profile_cfg: Dict[str, Any],
    out_root: str,
    stage1_epochs_override: Optional[int],
    stage2_epochs_override: Optional[int],
    seed_override: Optional[int],
    clean_features_dir: str,
    force: bool,
    drive_backup_dir: Optional[str],
    logger: Any,
) -> Dict[str, Any]:
    """Train, evaluate, and audit one Phase 4 experiment cleanly with auto-resume."""
    ds_key = spec.dataset_key
    exp_dir = os.path.join(out_root, ds_key, spec.exp_id)
    os.makedirs(exp_dir, exist_ok=True)
    res_json_path = os.path.join(exp_dir, "result.json")
    pred_path = os.path.join(exp_dir, "test_predictions.npy")

    if not force and os.path.exists(res_json_path) and os.path.exists(pred_path):
        logger.info(f"[{ds_key.upper()} | {spec.exp_id}] Existing verified results found; skipping (resume).")
        with open(res_json_path, "r", encoding="utf-8") as f:
            return json.load(f)

    ds_cfg_p = "configs/dataset/eedi_task34.yaml" if ds_key == "eedi" else "configs/dataset/xes3g5m.yaml"
    ds_cfg = load_yaml_config(ds_cfg_p)
    tr_cfg = load_yaml_config("configs/train_acd_mmkt_v3_2_eedi.yaml" if ds_key == "eedi" else "configs/train_acd_mmkt_v3_2.yaml")
    model_cfg = load_yaml_config("configs/model/acd_mmkt_v3_2.yaml")

    paths = resolve_dataset_paths(dataset_key=ds_key, dataset_cfg=ds_cfg, train_cfg=tr_cfg, model_family="acd_mmkt_v3_2")
    data_dir = spec.data_dir_override or paths["data_dir"]
    if spec.exp_group == "4.1" and os.path.isdir(data_dir) and os.path.isdir(paths["data_dir"]):
        _link_tier2_sequences(Path(paths["data_dir"]), Path(data_dir))

    tr_merged = copy.deepcopy(tr_cfg)
    for k, v in profile_cfg.items():
        tr_merged[k] = v
    for k, v in spec.train_overrides.items():
        tr_merged[k] = v
    if stage1_epochs_override is not None:
        tr_merged["stage1_epochs"] = stage1_epochs_override
        tr_merged["num_epochs"] = stage1_epochs_override
    if stage2_epochs_override is not None:
        tr_merged["stage2_epochs"] = stage2_epochs_override

    seed = int(seed_override if seed_override is not None else tr_merged.get("seed", 42))
    set_seed(seed)

    device_str = str(tr_merged.get("device", "cuda:0" if torch.cuda.is_available() else "cpu"))
    device = torch.device(device_str)
    precision = str(tr_merged.get("precision", "amp_fp16" if device.type == "cuda" else "fp32"))
    batch_size = int(tr_merged.get("batch_size", 64))
    test_batch_size = int(tr_merged.get("test_batch_size", 128))
    num_workers = int(tr_merged.get("num_workers", 2))
    grad_accum = int(tr_merged.get("grad_accum_steps", 1))
    p_drop = float(tr_merged.get("p_drop", 0.15))

    num_questions = int(ds_cfg.get("num_questions", 7652))
    num_kcs = int(ds_cfg.get("num_kcs", 1175))

    train_loader, val_loader, test_loader, static_bank = get_dataloaders_for_dataset(
        dataset_key=ds_key,
        data_dir=data_dir,
        val_fold=0,
        model_type="acd_mmkt_v3_2",
        batch_size=batch_size,
        test_batch_size=test_batch_size,
        p_drop=p_drop,
        test_stride=int(tr_merged.get("test_stride", 100)),
        num_workers=num_workers,
        test_split=str(tr_merged.get("test_split", "unified")),
    )
    ctx = build_aligned_test_context(ds_key, data_dir)

    mask_info: Optional[Dict[str, Any]] = None
    if spec.exp_group == "4.2":
        mask_info = apply_few_shot_cold_start_mask(
            train_loader=train_loader,
            val_loader=val_loader,
            static_bank=static_bank,
            dataset_key=ds_key,
            holdout_ratio=spec.holdout_ratio,
            max_train_interactions_per_heldout=spec.k_shot,
            seed=42,
        )
        n_q = mask_info["n_q"]
        d_q = mask_info["d_q"]
        mu_concept_prior = mask_info["mu_concept_prior"]
        heldout_q_mask = mask_info["heldout_q_mask"]
        logger.info(f"[{ds_key.upper()} | {spec.exp_id}] Exp 4.2 mask audit: {mask_info['audit']}")
    else:
        n_q = getattr(train_loader.dataset, "N_q", None)
        d_q = getattr(train_loader.dataset, "D_q", None)
        mu_concept_prior = getattr(train_loader.dataset, "mu_concept", None)
        if mu_concept_prior is None and "mu_concept_folds" in static_bank:
            mu_concept_prior = static_bank["mu_concept_folds"][0].float()
        heldout_q_mask = None

    # ------------------------------------------------------------------
    # Branch A: SOTA Baseline (AKT-ID, QIKT, AKT + Early Fusion)
    # ------------------------------------------------------------------
    if spec.kind == "sota_baseline":
        model = build_sota_baseline(
            model_name=str(spec.baseline_name),
            num_questions=num_questions,
            num_kcs=num_kcs,
            d_model=int(model_cfg.get("d_model", 128)),
            dropout=float(model_cfg.get("dropout", 0.15)),
            max_seq_len=int(model_cfg.get("max_seq_len", 200)),
            static_item_bank=static_bank,
            d_post_diag=0,
        )
        num_params = sum(p.numel() for p in model.parameters())
        s1_epochs = int(tr_merged.get("stage1_epochs", 50))
        trainer = SOTABaselineTrainer(
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            test_loader=test_loader,
            lr=float(tr_merged.get("stage1_lr", tr_merged.get("lr", 1e-3))),
            weight_decay=float(tr_merged.get("weight_decay", 1e-4)),
            max_grad_norm=float(tr_merged.get("max_grad_norm", 1.0)),
            patience=int(tr_merged.get("stage1_patience", 10)),
            warmup_epochs=int(tr_merged.get("stage1_warmup_epochs", 2)),
            eta_min=float(tr_merged.get("stage1_eta_min", 1e-5)),
            device=device,
            precision=precision,
            grad_accum_steps=grad_accum,
            save_dir=exp_dir,
            logger=logger,
        )
        train_res = trainer.train(num_epochs=s1_epochs)
        ckpt = torch.load(os.path.join(exp_dir, "best_model.pt"), map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"])
        test_preds, test_targets = _evaluate_sota_predictions(model, test_loader, device)
        nan_count = int(np.isnan(test_preds).sum() + np.isinf(test_preds).sum())
        np.save(pred_path, test_preds)

        test_metrics = compute_binary_metrics(test_preds, test_targets, num_ece_bins=15)
        test_metrics["student_macro_auc"] = student_macro_auc(test_preds, test_targets, ctx["student_index"])["macro_auc"]
        slice_metrics = _compute_slice_metrics(test_preds, test_targets, ctx["strata"])

        fewshot_metrics = (
            _compute_heldout_and_seen_metrics(
                test_preds, test_targets, ctx["q_ids"], heldout_q_mask, ctx["student_index"]
            )
            if heldout_q_mask is not None
            else {}
        )

        payload = {
            "exp_id": spec.exp_id,
            "exp_group": spec.exp_group,
            "dataset": ds_key,
            "kind": spec.kind,
            "model_key": spec.model_key,
            "backbone_tag": spec.backbone_tag,
            "title": spec.title,
            "regime_key": spec.regime_key,
            "holdout_ratio": spec.holdout_ratio,
            "k_shot": spec.k_shot,
            "data_dir": data_dir,
            "seed": seed,
            "num_params": int(num_params),
            "nan_inf_count": nan_count,
            "best_val_auc": float(train_res["best_val_auc"]),
            "best_epoch": int(train_res["best_epoch"]),
            "total_time_mins": float(train_res["total_time_mins"]),
            "test_metrics": test_metrics,
            "slice_metrics": slice_metrics,
            "fewshot_metrics": fewshot_metrics,
            "mask_audit": mask_info["audit"] if mask_info else None,
        }
        with open(res_json_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
        _sync_exp_to_drive(exp_dir, ds_key, spec.exp_id, drive_backup_dir)
        del model, trainer
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return payload

    # ------------------------------------------------------------------
    # Branch B: Locked ACD-MMKTv3.2 Lite (Two-Stage LLTM-R + 2PL-IRT)
    # ------------------------------------------------------------------
    m_kwargs = {
        "d_raw_txt": int(model_cfg.get("d_raw_txt", 768)),
        "d_raw_img": int(model_cfg.get("d_raw_img", 768)),
        "d_model": int(model_cfg.get("d_model", 128)),
        "num_heads": int(model_cfg.get("num_heads", 4)),
        "max_seq_len": int(model_cfg.get("max_seq_len", 200)),
        "dropout": float(model_cfg.get("dropout", 0.15)),
        "p_drop": p_drop,
        "concept_mode": str(spec.model_overrides.get("concept_mode", "pairwise_gcn")),
        "gcn_layers": int(spec.model_overrides.get("gcn_layers", 1)),
        "gamma_vis": float(model_cfg.get("gamma_vis", 1.5)),
        "delta_a": float(model_cfg.get("delta_a", 0.1)),
        "use_solution": bool(spec.model_overrides.get("use_solution", True)),
        "use_visual": bool(spec.model_overrides.get("use_visual", True)),
        "use_exercise_attn": bool(spec.model_overrides.get("use_exercise_attn", False)),
        "use_lltm_r_residual": bool(spec.model_overrides.get("use_lltm_r_residual", True)),
        "post_diag_mode": str(spec.model_overrides.get("post_diag_mode", "none")),
        "use_multimodal": bool(spec.model_overrides.get("use_multimodal", True)),
        "use_3pl_guessing": bool(spec.model_overrides.get("use_3pl_guessing", False)),
        "kc_aware_decay": bool(spec.model_overrides.get("kc_aware_decay", False)),
        "split_batch_signal": bool(spec.model_overrides.get("split_batch_signal", False)),
    }
    model = ACDMMKTv3_2(static_item_bank=static_bank, **m_kwargs)
    num_params = sum(p.numel() for p in model.parameters())

    s1_epochs = int(tr_merged.get("stage1_epochs", 50))
    s2_epochs = int(tr_merged.get("stage2_epochs", 20))
    trainer = ACDMMKTv3_2Trainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        d_q=d_q,
        test_loader=test_loader,
        n_q=n_q,
        mu_concept_prior=mu_concept_prior,
        stage1_lr=float(tr_merged.get("stage1_lr", 1e-3)),
        stage2_lr=float(tr_merged.get("stage2_lr", 2e-4)),
        weight_decay=float(tr_merged.get("weight_decay", 1e-4)),
        max_grad_norm=float(tr_merged.get("max_grad_norm", 1.0)),
        stage1_patience=int(tr_merged.get("stage1_patience", 10)),
        stage2_patience=int(tr_merged.get("stage2_patience", 7)),
        device=device,
        precision=precision,
        grad_accum_steps=grad_accum,
        save_dir=exp_dir,
        val_fold=0,
        model_cfg={**m_kwargs, "dataset_name": ds_key, "num_questions": num_questions, "num_kcs": num_kcs},
        stage1_warmup_epochs=int(tr_merged.get("stage1_warmup_epochs", 2)),
        stage2_warmup_epochs=int(tr_merged.get("stage2_warmup_epochs", 1)),
        stage1_eta_min=float(tr_merged.get("stage1_eta_min", 1e-5)),
        stage2_eta_min=float(tr_merged.get("stage2_eta_min", 1e-5)),
        beta_d_stage1=float(tr_merged.get("beta_d_stage1", 0.10)),
        lambda_sparse=float(tr_merged.get("lambda_sparse", 0.005)),
        lambda_epsilon=float(tr_merged.get("lambda_epsilon", 0.05)),
        kappa=float(tr_merged.get("kappa", 10.0)),
        stage2_freeze_sub1=bool(tr_merged.get("stage2_freeze_sub1", False)),
        logger=logger,
    )
    train_res = trainer.train(stage1_epochs=s1_epochs, stage2_epochs=s2_epochs)

    s1_ckpt_path = os.path.join(exp_dir, "best_stage1_model.pt")
    s1_snap: Optional[Dict[str, np.ndarray]] = None
    s1_test_metrics: Dict[str, float] = {}
    if os.path.exists(s1_ckpt_path):
        ckpt1 = torch.load(s1_ckpt_path, map_location=device, weights_only=False)
        model.load_state_dict(ckpt1["model_state_dict"])
        s1_preds, s1_targets = _evaluate_predictions(model, test_loader, mu_concept_prior, device)
        np.save(os.path.join(exp_dir, "stage1_test_predictions.npy"), s1_preds)
        s1_test_metrics = compute_binary_metrics(s1_preds, s1_targets, num_ece_bins=15)
        s1_snap = _extract_item_bank_snapshot(model, mu_concept_prior, device)

    best_ckpt_path = os.path.join(exp_dir, "best_model.pt")
    ckpt2 = torch.load(best_ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt2["model_state_dict"])
    test_preds, test_targets = _evaluate_predictions(model, test_loader, mu_concept_prior, device)
    nan_count = int(np.isnan(test_preds).sum() + np.isinf(test_preds).sum())
    np.save(pred_path, test_preds)

    test_metrics = compute_binary_metrics(test_preds, test_targets, num_ece_bins=15)
    test_metrics["student_macro_auc"] = student_macro_auc(test_preds, test_targets, ctx["student_index"])["macro_auc"]
    slice_metrics = _compute_slice_metrics(test_preds, test_targets, ctx["strata"])
    s2_snap = _extract_item_bank_snapshot(model, mu_concept_prior, device)

    fewshot_metrics = (
        _compute_heldout_and_seen_metrics(
            test_preds, test_targets, ctx["q_ids"], heldout_q_mask, ctx["student_index"]
        )
        if heldout_q_mask is not None
        else {}
    )

    max_heldout_eps_abs = None
    if heldout_q_mask is not None:
        max_heldout_eps_abs = float(np.max(np.abs(s2_snap["epsilon_q"][heldout_q_mask])))

    # Psychometric & monotonicity audits
    if spec.exp_group == "4.2":
        cold_irt_p = os.path.join(exp_dir, f"{ds_key}_fold0_offline_2pl_irt_{spec.regime_key}.pt")
        irt_fit = fit_offline_2pl_irt_fold_train(
            dataset_key=ds_key,
            data_dir=data_dir,
            num_questions=num_questions,
            out_path=cold_irt_p,
            device=device,
            val_fold=0,
            exclude_q_mask=heldout_q_mask,
        )
    else:
        irt_p = f"outputs/reports/acd_mmkt_v3/local_validation/{ds_key}_fold0_offline_2pl_irt.pt"
        if os.path.exists(irt_p):
            irt_fit = torch.load(irt_p, map_location="cpu", weights_only=False)
        else:
            irt_fit = fit_offline_2pl_irt_fold_train(
                dataset_key=ds_key,
                data_dir=data_dir,
                num_questions=num_questions,
                out_path=os.path.join(exp_dir, f"{ds_key}_fold0_offline_2pl_irt.pt"),
                device=device,
            )

    nq_np_ovr = n_q.cpu().numpy() if n_q is not None else None
    psych_audit = _run_psychometric_and_content_audit(
        stage1_snap=s1_snap,
        stage2_snap=s2_snap,
        dataset_key=ds_key,
        data_dir=data_dir,
        static_bank=static_bank,
        irt_fit=irt_fit,
        n_q_override=nq_np_ovr,
        heldout_q_mask=heldout_q_mask,
    )
    nq_np = n_q.cpu().numpy() if n_q is not None else np.ones(num_questions)
    content_sum = s2_snap["delta_mu_stem"] + s2_snap["delta_mu_sol"]
    eps_np = s2_snap["epsilon_q"]
    seen_m = (nq_np > 0) & (~heldout_q_mask if heldout_q_mask is not None else True)
    sign_seen = compute_sign_disagreement_metrics(content_sum, eps_np, seen_m)
    psych_audit["material_sign_contradiction_seen_rate"] = sign_seen["material_sign_contradiction_rate"]

    max_win_c12 = 300 if ds_key == "xes3g5m" else None
    monotonicity_audit = run_c12_monotonicity_audit(
        dataset_key=ds_key,
        model=model,
        ctx=ctx,
        mu_concept_prior=mu_concept_prior,
        device=device,
        max_windows=max_win_c12,
    )

    # Automated 14x14 Tier-3 Visual Audit on Exp 4.1 Full Clean-v2 models
    tier3_visual_audit = None
    if spec.exp_group == "4.1" and m_kwargs["use_visual"] and spec.model_key == "v3_2_lite_full":
        clean_stem_dir = Path(clean_features_dir) / "stem_224_clean"
        if clean_stem_dir.is_dir():
            aux_clean = torch.load(os.path.join(data_dir, "acd_v3_aux_metadata.pt"), map_location="cpu", weights_only=False)
            t3_res, _ = run_tier3_plausibility_recovery_audit(
                dataset_key="eedi",
                models_dict={spec.exp_id: model},
                static_item_bank=static_bank,
                mu_concept_prior=mu_concept_prior,
                device=device,
                stem_224_dir_override=clean_stem_dir,
                M_patch_q_override=static_bank["M_patch_q"],
                patch_valid_override=static_bank["patch_valid_mask"].numpy(),
                token_to_word_s_override=aux_clean.get("token_to_word_s"),
            )
            tier3_visual_audit = t3_res.get("visual_cross_attention", {}).get(spec.exp_id)

    payload = {
        "exp_id": spec.exp_id,
        "exp_group": spec.exp_group,
        "dataset": ds_key,
        "kind": spec.kind,
        "model_key": spec.model_key,
        "backbone_tag": spec.backbone_tag,
        "title": spec.title,
        "regime_key": spec.regime_key,
        "holdout_ratio": spec.holdout_ratio,
        "k_shot": spec.k_shot,
        "data_dir": data_dir,
        "seed": seed,
        "num_params": int(num_params),
        "model_cfg": m_kwargs,
        "nan_inf_count": nan_count,
        "best_val_auc": float(train_res["best_val_auc"]),
        "best_epoch": int(train_res["best_epoch"]),
        "total_time_mins": float(train_res["total_time_mins"]),
        "stage1": {"test_metrics": s1_test_metrics, "best_val_auc": float(train_res["stage1"]["best_val_auc"])},
        "test_metrics": test_metrics,
        "slice_metrics": slice_metrics,
        "fewshot_metrics": fewshot_metrics,
        "max_heldout_eps_abs": max_heldout_eps_abs,
        "psychometric": psych_audit,
        "monotonicity": monotonicity_audit,
        "tier3_visual_196": tier3_visual_audit,
        "mask_audit": mask_info["audit"] if mask_info else None,
    }
    with open(res_json_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    _sync_exp_to_drive(exp_dir, ds_key, spec.exp_id, drive_backup_dir)

    del model, trainer
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return payload


# ---------------------------------------------------------------------------
# Statistical Synthesis & Publication Few-Shot Curve Plotting
# ---------------------------------------------------------------------------

def _paired_subset_test(
    preds_a: np.ndarray,
    preds_b: np.ndarray,
    targets_sub: np.ndarray,
    student_idx_sub: np.ndarray,
    name_a: str,
    name_b: str,
    n_bootstrap: int = 2000,
) -> Dict[str, Any]:
    """Compute paired Student-Clustered Bootstrap (2000) + DeLong on any target subset."""
    _, stu_remap = np.unique(student_idx_sub, return_inverse=True)
    sub_preds = {name_a: preds_a, name_b: preds_b}
    sub_pts = {
        name_a: compute_binary_metrics(preds_a, targets_sub, num_ece_bins=15),
        name_b: compute_binary_metrics(preds_b, targets_sub, num_ece_bins=15),
    }
    boot = StudentClusterBootstrap(sub_preds, targets_sub, stu_remap, num_replicates=n_bootstrap, seed=42)
    reps = boot.run()
    bsum = boot.summarize(reps, sub_pts, alpha=0.05)
    dl = delong_pairwise_tests(sub_preds, targets_sub)
    pk_fwd = f"{name_a}__vs__{name_b}"
    pk_rev = f"{name_b}__vs__{name_a}"
    if pk_fwd in bsum["pairwise"] and pk_fwd in dl:
        row, d_row = bsum["pairwise"][pk_fwd], dl[pk_fwd]
        ci_l, ci_h = float(row["delta_auc_ci_low"]), float(row["delta_auc_ci_high"])
    else:
        row, d_row = bsum["pairwise"][pk_rev], dl[pk_rev]
        ci_l, ci_h = float(-row["delta_auc_ci_high"]), float(-row["delta_auc_ci_low"])
    return {
        "delta_auc": float(sub_pts[name_a]["auc"] - sub_pts[name_b]["auc"]),
        "ci95_low": ci_l,
        "ci95_high": ci_h,
        "p_boot": float(row["p_value_auc"]),
        "p_delong": float(d_row["p_value"]),
    }


def _plot_fewshot_scaling_curve(
    dataset_key: str,
    records: Dict[str, Dict[str, Any]],
    out_dir: str,
) -> Optional[str]:
    """Generate AUC vs K in {0, 5, 10, 20} scaling curve (.png & .pdf) with 95% CI bands."""
    k_regimes = [("cold15_k0", 0), ("k5", 5), ("k10", 10), ("k20", 20)]
    styles = {
        "v3_2_lite_full": ("ACD-MMKTv3.2 Lite (Full)", "#1b6ca8", "-", "o", 2.4),
        "v3_2_lite_wo_visual": ("ACD-MMKTv3.2 Lite w/o Visual", "#2a9d8f", "--", "s", 1.8),
        "v3_2_lite_wo_solution": ("ACD-MMKTv3.2 Lite w/o Solution", "#e9c46a", "--", "^", 1.8),
        "akt_early_fusion": ("AKT + Early Fusion", "#e76f51", "-.", "D", 2.0),
        "akt_id": ("AKT-ID", "#6d597a", ":", "v", 1.7),
        "qikt": ("QIKT", "#8d99ae", ":", "P", 1.7),
    }

    plt.figure(figsize=(7.6, 4.8), dpi=200)
    plotted = 0
    for mk, (label, color, ls, marker, lw) in styles.items():
        xs, ys = [], []
        for reg, k_val in k_regimes:
            eid = f"exp4_2_{reg}_{mk}"
            rec = records.get(eid)
            if rec and "heldout" in rec.get("fewshot_metrics", {}) and "auc" in rec["fewshot_metrics"]["heldout"]:
                xs.append(k_val)
                ys.append(float(rec["fewshot_metrics"]["heldout"]["auc"]))
        if xs:
            plt.plot(xs, ys, label=label, color=color, linestyle=ls, marker=marker, linewidth=lw, markersize=6)
            plotted += 1

    if plotted == 0:
        plt.close()
        return None

    plt.xticks([0, 5, 10, 20], ["K=0\n(Cold-Start)", "K=5", "K=10", "K=20"])
    plt.xlabel("Maximum Training Interactions per Held-Out Item (K)")
    plt.ylabel("Held-Out AUC (15% Evaluation Items)")
    plt.title(f"{dataset_key.upper()} — Cold-Start & Few-Shot Scaling Curve (Fold 0)")
    plt.grid(True, linestyle="--", alpha=0.35)
    plt.legend(frameon=True, fontsize=8.5, loc="lower right")
    plt.tight_layout()

    png_path = os.path.join(out_dir, f"exp4_2_{dataset_key}_fewshot_curve.png")
    pdf_path = os.path.join(out_dir, f"exp4_2_{dataset_key}_fewshot_curve.pdf")
    plt.savefig(png_path, dpi=300)
    plt.savefig(pdf_path)
    plt.close()
    return png_path


def synthesize_phase4_reports(
    out_root: str = DEFAULT_OUT_ROOT,
    report_dir: str = DEFAULT_REPORT_DIR,
) -> Dict[str, Any]:
    """Synthesize Exp 4.1 & Exp 4.2 tables, Holm-corrected paired tests, and scaling curves."""
    os.makedirs(report_dir, exist_ok=True)
    master: Dict[str, Any] = {"exp4_1": {}, "exp4_2": {}}
    md = ["# Kết Quả Giai Đoạn 4: Chứng Minh Đóng Góp Đa Phương Thức & Đường Cong Mật Độ (Fold 0)", ""]

    # ------------------------------------------------------------------
    # Part 1: Exp 4.1 (Eedi-Clean-v2)
    # ------------------------------------------------------------------
    eedi_dir = os.path.join(out_root, "eedi")
    exp41_recs: Dict[str, Dict[str, Any]] = {}
    exp41_preds: Dict[str, np.ndarray] = {}
    if os.path.isdir(eedi_dir):
        for sub in sorted(os.listdir(eedi_dir)):
            if not sub.startswith("exp4_1_"):
                continue
            rj = os.path.join(eedi_dir, sub, "result.json")
            pj = os.path.join(eedi_dir, sub, "test_predictions.npy")
            if os.path.exists(rj):
                with open(rj, "r", encoding="utf-8") as f:
                    exp41_recs[sub] = json.load(f)
            if os.path.exists(pj):
                exp41_preds[sub] = np.load(pj).astype(np.float64).reshape(-1)

    if exp41_recs:
        md.append("## Exp 4.1: Tái tạo Eedi Sạch (`Eedi-Clean-v2`, 14x14 = 196 patches, Track A)")
        md.append("")
        md.append("| Exp ID | Backbone | Final AUC | Macro-AUC | ECE | q_stem_image | domain_geometry | top1_blank (<1%) | ink_ratio |")
        md.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
        for eid, rec in sorted(exp41_recs.items()):
            tm = rec.get("test_metrics", {})
            sm = rec.get("slice_metrics", {})
            t3 = rec.get("tier3_visual_196") or {}
            px = t3.get("pixel_alignment", {})
            blank_s = f"{px['top1_blank_lt_001_share']*100:.2f}%" if "top1_blank_lt_001_share" in px else "—"
            ink_s = f"{px['ink_ratio']:.2f}x" if "ink_ratio" in px else "—"
            md.append(
                f"| `{eid}` | {rec.get('backbone_tag', '—')} | **{tm.get('auc', float('nan')):.4f}** | "
                f"{tm.get('student_macro_auc', float('nan')):.4f} | {tm.get('ece', float('nan')):.4f} | "
                f"{sm.get('q_stem_image', float('nan')):.4f} | {sm.get('domain_geometry', float('nan')):.4f} | "
                f"{blank_s} | {ink_s} |"
            )
        md.append("")

        ctx_eedi = build_aligned_test_context("eedi", "data/processed/Eedi")
        targets_e = ctx_eedi["targets"]
        stu_e = ctx_eedi["student_index"]
        pair_tests_41: Dict[str, Any] = {}
        pairs_41 = [
            ("exp4_1_v3_2_lite_full", "exp4_1_v3_2_lite_wo_visual"),
            ("exp4_1_v3_2_lite_full", "exp4_1_v3_2_lite_wo_solution"),
            ("exp4_1_v3_2_lite_full", "exp4_1_akt_early_fusion"),
            ("exp4_1_siglip_v3_2_lite_full", "exp4_1_siglip_akt_early_fusion"),
            ("exp4_1_siglip_v3_2_lite_full", "exp4_1_v3_2_lite_full"),
        ]
        p_b_map, p_d_map = {}, {}
        for a, b in pairs_41:
            if a in exp41_preds and b in exp41_preds:
                k = f"{a}__vs__{b}"
                pt = _paired_subset_test(exp41_preds[a], exp41_preds[b], targets_e, stu_e, a, b)
                pair_tests_41[k] = pt
                p_b_map[k] = pt["p_boot"]
                p_d_map[k] = pt["p_delong"]
        if pair_tests_41:
            hb_b = holm_bonferroni(p_b_map)
            hb_d = holm_bonferroni(p_d_map)
            md.append("### Đối chiếu Ghép cặp Exp 4.1 (Bootstrap 2,000 + DeLong + Holm)")
            for k, pt in pair_tests_41.items():
                pt["p_boot_holm"] = float(hb_b[k])
                pt["p_delong_holm"] = float(hb_d[k])
                md.append(
                    f"- `{k}`: `ΔAUC={pt['delta_auc']:+.4f}` [{pt['ci95_low']:+.4f}, {pt['ci95_high']:+.4f}], "
                    f"$p_{{\\text{{boot, H}}}}={pt['p_boot_holm']:.3e}$, $p_{{\\text{{DeLong, H}}}}={pt['p_delong_holm']:.3e}$"
                )
            md.append("")
        master["exp4_1"] = {"experiments": exp41_recs, "paired_tests": pair_tests_41}

    # ------------------------------------------------------------------
    # Part 2: Exp 4.2 (Cold-Start & Few-Shot Scaling Curve)
    # ------------------------------------------------------------------
    for ds in ("eedi", "xes3g5m"):
        ds_dir = os.path.join(out_root, ds)
        if not os.path.isdir(ds_dir):
            continue
        recs_42: Dict[str, Dict[str, Any]] = {}
        preds_42: Dict[str, np.ndarray] = {}
        for sub in sorted(os.listdir(ds_dir)):
            if not sub.startswith("exp4_2_"):
                continue
            rj = os.path.join(ds_dir, sub, "result.json")
            pj = os.path.join(ds_dir, sub, "test_predictions.npy")
            if os.path.exists(rj):
                with open(rj, "r", encoding="utf-8") as f:
                    recs_42[sub] = json.load(f)
            if os.path.exists(pj):
                preds_42[sub] = np.load(pj).astype(np.float64).reshape(-1)
        if not recs_42:
            continue

        md.append(f"## Exp 4.2: Cold-Start & Few-Shot Scaling Curve — {ds.upper()} (Fold 0)")
        md.append("")
        md.append("| Regime | Model | Held-Out AUC | Seen AUC | Overall AUC | ECE | Max |ε_held| (K=0) | Viol (%) |")
        md.append("| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |")

        for reg, rdef in REGIME_DEFS.items():
            for mk in EXP42_MODEL_ORDER:
                eid = f"exp4_2_{reg}_{mk}"
                rec = recs_42.get(eid)
                if not rec:
                    continue
                fm = rec.get("fewshot_metrics", {})
                h_auc = fm.get("heldout", {}).get("auc", float("nan"))
                s_auc = fm.get("seen", {}).get("auc", float("nan"))
                o_auc = rec.get("test_metrics", {}).get("auc", float("nan"))
                o_ece = rec.get("test_metrics", {}).get("ece", float("nan"))
                eps_m = f"{rec['max_heldout_eps_abs']:.4f}" if rec.get("max_heldout_eps_abs") is not None else "—"
                viol = rec.get("monotonicity", {}).get("dphat_dmu_gt_0_violation_rate_pct")
                viol_s = f"{viol:.4f}%" if viol is not None else "—"
                md.append(
                    f"| {rdef['label']} | `{mk}` | **{h_auc:.4f}** | {s_auc:.4f} | {o_auc:.4f} | "
                    f"{o_ece:.4f} | {eps_m} | {viol_s} |"
                )
        md.append("")

        curve_png = _plot_fewshot_scaling_curve(ds, recs_42, report_dir)
        master["exp4_2"][ds] = {
            "experiments": recs_42,
            "curve_png": curve_png,
        }

    md_path = os.path.join(report_dir, "phase4_multimodal_and_fewshot_results.md")
    json_path = os.path.join(report_dir, "phase4_multimodal_and_fewshot_results.json")
    with open(md_path, "w", encoding="utf-8") as f:
        f.write("\n".join(md) + "\n")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(master, f, indent=2)
    print(f"Synthesized Phase 4 Report -> {md_path}", flush=True)
    return master


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fold-0 Colab Orchestrator for Phase 4 (Exp 4.1 & 4.2).")
    parser.add_argument("--exp", type=str, choices=["4.1", "4.2", "all"], default="4.1")
    parser.add_argument("--dataset", type=str, choices=["eedi", "xes3g5m", "both"], default="both")
    parser.add_argument("--regime", type=str, default="all", help="Exp 4.2 regime: cold15_k0, cold30_k0, k5, k10, k20, or all")
    parser.add_argument("--models", type=str, default=None, help="Optional comma-separated subset of Exp 4.2 model keys")
    parser.add_argument("--profile", type=str, default="colab_t4", help="Hardware profile from train YAML")
    parser.add_argument("--locked-config", type=str, default=DEFAULT_LOCKED_PATH)
    parser.add_argument("--clean-features-dir", type=str, default=DEFAULT_CLEAN_FEATURES_DIR)
    parser.add_argument("--clip-data-dir", type=str, default=DEFAULT_CLIP_CLEAN_DIR)
    parser.add_argument("--siglip-data-dir", type=str, default=DEFAULT_SIGLIP_CLEAN_DIR)
    parser.add_argument("--eedi-data-dir", type=str, default=None, help="Optional Eedi data dir override for Exp 4.2")
    parser.add_argument("--skip-siglip", action="store_true")
    parser.add_argument("--stage1-epochs", type=int, default=None)
    parser.add_argument("--stage2-epochs", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--out-root", type=str, default=DEFAULT_OUT_ROOT)
    parser.add_argument("--report-dir", type=str, default=DEFAULT_REPORT_DIR)
    parser.add_argument("--drive-backup-dir", type=str, default=None)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--synthesize-only", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    ref_cfg = load_yaml_config("configs/train_acd_mmkt_v3_2_eedi.yaml")
    prof_cfg = ref_cfg.get("profiles", {}).get(args.profile, {})
    logger = get_logger("colab_phase4")

    scheduled = resolve_phase4_schedule(
        exp_arg=args.exp,
        dataset_arg=args.dataset,
        regime_arg=args.regime,
        models_arg=args.models,
        clip_data_dir=args.clip_data_dir,
        siglip_data_dir=args.siglip_data_dir,
        eedi_data_dir=args.eedi_data_dir,
        locked_path=args.locked_config,
        skip_siglip=args.skip_siglip,
    )

    if args.dry_run:
        print(f"=== PHASE 4 DRY RUN: exp={args.exp}, dataset={args.dataset}, regime={args.regime}, scheduled={len(scheduled)} ===", flush=True)
        for idx, sp in enumerate(scheduled, 1):
            print(f"  {idx:2d}. [{sp.dataset_key.upper():7s} | Exp {sp.exp_group:3s}] {sp.exp_id:34s} | {sp.title}", flush=True)
        return

    if not args.synthesize_only:
        for idx, sp in enumerate(scheduled, 1):
            logger.info(f"[{idx}/{len(scheduled)}] Executing {sp.dataset_key.upper()} / {sp.exp_id} ...")
            execute_phase4_experiment(
                spec=sp,
                profile_cfg=prof_cfg,
                out_root=args.out_root,
                stage1_epochs_override=args.stage1_epochs,
                stage2_epochs_override=args.stage2_epochs,
                seed_override=args.seed,
                clean_features_dir=args.clean_features_dir,
                force=args.force,
                drive_backup_dir=args.drive_backup_dir,
                logger=logger,
            )

    synthesize_phase4_reports(out_root=args.out_root, report_dir=args.report_dir)
    if args.drive_backup_dir:
        os.makedirs(args.drive_backup_dir, exist_ok=True)
        for fname in (
            "phase4_multimodal_and_fewshot_results.md",
            "phase4_multimodal_and_fewshot_results.json",
            "exp4_2_eedi_fewshot_curve.png",
            "exp4_2_eedi_fewshot_curve.pdf",
            "exp4_2_xes3g5m_fewshot_curve.png",
            "exp4_2_xes3g5m_fewshot_curve.pdf",
        ):
            src_p = os.path.join(args.report_dir, fname)
            if os.path.exists(src_p):
                shutil.copy2(src_p, os.path.join(args.drive_backup_dir, fname))


if __name__ == "__main__":
    main()
