"""
Unified Fold-0 Colab Orchestrator for ACD-MMKTv3.2+ Optimization & Validation (Phases 1-3).

Implements Phases 1, 2a, 2b, and 3 of `plans/acd_mmkt_v3_optimization_and_validation_plan.md`
with config-driven dynamic candidate selection (`phase2_candidate_manifest.json` ->
`v3_2_plus_locked_config.json`) and strict output isolation:
  - Checkpoints: `outputs/checkpoints/acd_mmkt_v3_2_plus_opt/{dataset}/{exp_id}/`
  - Reports & Manifests: `outputs/reports/acd_mmkt_v3_2_plus/`

Phases:
  - Phase 1 (Eedi Fold-0, 7 runs):
      * Exp 1.1: `exp1_1_akt_ef_with_vpost`, `exp1_1_qikt_with_vpost` (Track B fair baselines)
      * Exp 1.2: `exp1_2_v3_2_wo_visual`, `exp1_2_v3_2_wo_solution`,
                 `exp1_2_v3_2_wo_sol_wo_vis`, `exp1_2_v3_2_pure_kc` (Track A VLM leakage diagnosis)
      * Exp 1.3: `exp1_3_v3_2_lite_with_vpost` (Track B Lite benchmark)
  - Phase 2a (Eedi Fold-0 on `v3_2_lite` Track A backbone, 7 runs):
      * Exp 2.1: `exp2_1_3pl_lc0`, `exp2_1_3pl_lc001` (Format-Conditioned Bounded 3PL-IRT)
      * Exp 2.2: `exp2_2_c10_kc_step`, `exp2_2_c10_kc_step_split_batch` (C10 KC-Aware Ebbinghaus)
      * Exp 2.3: `exp2_3a_anneal_min001_eps0015`, `exp2_3a_anneal_min002_eps0025`,
                 `exp2_3b_random_prefix` (Cosine beta_D annealing + prefix length matching)
      * Automatically evaluates Go/No-Go gates and writes `phase2_candidate_manifest.json`.
  - Phase 2b (Eedi Fold-0, reads `v3_2_plus_locked_config.json`, 2 runs):
      * Exp 2.4: `exp2_4_v3_2_plus_trackA` (`post_diag_mode="none"`),
                 `exp2_4_v3_2_plus_trackB` (`post_diag_mode="diagnostic"`)
  - Phase 3 (XES3G5M Fold-0, reads `v3_2_plus_locked_config.json`, up to 4 runs):
      * Exp 3.1: `exp3_1_v3_2_plus`
      * Exp 3.2: Dynamically generated single-component ablations for active flags
                 (`exp3_2_plus_3pl`, `exp3_2_plus_c10_kc_step`, `exp3_2_plus_schedule`)
"""

from __future__ import annotations

import argparse
import copy
import gc
import json
import math
import os
import shutil
import sys
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.data.dataset_router import get_dataloaders_for_dataset, resolve_dataset_paths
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
    _extract_batch_temporal_and_vpost,
    _recompute_pairwise_sub3_scores,
    compute_sign_disagreement_metrics,
)
from src.models.baselines.sota_kt_models import SOTABaselineTrainer, build_sota_baseline
from src.models.mmkt.acd_mmkt_v3_2 import ACDMMKTv3_2
from src.training.acd_v3_2_trainer import ACDMMKTv3_2Trainer
from src.utils.config import load_yaml_config
from src.utils.logger import get_logger
from src.utils.seed import set_seed

# Reuse verified evaluation & snapshot helpers from v3.2 validation orchestrator
from scripts.run_colab_fold0_v3_2_validation import (
    _discover_reference_predictions,
    _evaluate_predictions,
    _extract_item_bank_snapshot,
    _run_psychometric_and_content_audit,
    _save_sample_explanation,
)


DEFAULT_OUT_ROOT = "outputs/checkpoints/acd_mmkt_v3_2_plus_opt"
DEFAULT_REPORT_DIR = "outputs/reports/acd_mmkt_v3_2_plus"
DEFAULT_MANIFEST_PATH = os.path.join(DEFAULT_REPORT_DIR, "phase2_candidate_manifest.json")
DEFAULT_LOCKED_CONFIG_PATH = os.path.join(DEFAULT_REPORT_DIR, "v3_2_plus_locked_config.json")


@dataclass
class OptExpSpec:
    """Configuration specification for one Phase 1-3 optimization experiment."""

    exp_id: str
    phase: str  # "1", "2a", "2b", "3"
    family: str  # "baseline_vpost", "vlm_diag", "lite_vpost", "3pl", "c10", "schedule", "prefix", "unified", "ablation"
    title: str
    kind: str  # "sota_baseline" or "v3_2_two_stage"
    datasets: Tuple[str, ...]
    model_overrides: Dict[str, Any] = field(default_factory=dict)
    train_overrides: Dict[str, Any] = field(default_factory=dict)
    baseline_name: Optional[str] = None


def default_v3_2_plus_candidate_config() -> Dict[str, Any]:
    """Return baseline `v3_2_lite` configuration when no Phase-2a upgrades are active."""
    return {
        "concept_mode": "pairwise_gcn",
        "gcn_layers": 1,
        "use_exercise_attn": False,
        "use_3pl_guessing": False,
        "max_guess": 0.25,
        "lambda_c": 0.0,
        "kc_aware_decay": False,
        "split_batch_signal": False,
        "beta_d_stage1": 0.10,
        "beta_d_hold_epochs": 10,
        "beta_d_stage1_min": None,
        "stage2_freeze_sub1": False,
        "lambda_epsilon": 0.05,
        "random_prefix_prob": 0.0,
        "random_prefix_min_len": 50,
    }


def build_phase1_specs() -> List[OptExpSpec]:
    """Phase 1: Fair Track-B SOTA baselines & Track-A Eedi VLM-leakage diagnostics."""
    return [
        OptExpSpec(
            exp_id="exp1_1_akt_ef_with_vpost",
            phase="1",
            family="baseline_vpost",
            title="Exp 1.1: AKT + Early Fusion + Causal v_post (Eedi Track B)",
            kind="sota_baseline",
            baseline_name="akt_early_fusion_vpost",
            datasets=("eedi",),
            model_overrides={"d_post_diag": 8},
        ),
        OptExpSpec(
            exp_id="exp1_1_qikt_with_vpost",
            phase="1",
            family="baseline_vpost",
            title="Exp 1.1: QIKT + Causal v_post (Eedi Track B)",
            kind="sota_baseline",
            baseline_name="qikt_vpost",
            datasets=("eedi",),
            model_overrides={"d_post_diag": 8},
        ),
        OptExpSpec(
            exp_id="exp1_2_v3_2_wo_visual",
            phase="1",
            family="vlm_diag",
            title="Exp 1.2: ACD-MMKTv3.2 w/o Visual (T_q + T_s, Track A)",
            kind="v3_2_two_stage",
            datasets=("eedi",),
            model_overrides={
                "concept_mode": "pairwise_gcn",
                "gcn_layers": 1,
                "use_visual": False,
                "use_solution": True,
                "post_diag_mode": "none",
            },
            train_overrides={"p_drop": 0.0},
        ),
        OptExpSpec(
            exp_id="exp1_2_v3_2_wo_solution",
            phase="1",
            family="vlm_diag",
            title="Exp 1.2: ACD-MMKTv3.2 w/o Solution (T_q + I_q, Track A)",
            kind="v3_2_two_stage",
            datasets=("eedi",),
            model_overrides={
                "concept_mode": "pairwise_gcn",
                "gcn_layers": 1,
                "use_visual": True,
                "use_solution": False,
                "post_diag_mode": "none",
            },
        ),
        OptExpSpec(
            exp_id="exp1_2_v3_2_wo_sol_wo_vis",
            phase="1",
            family="vlm_diag",
            title="Exp 1.2: ACD-MMKTv3.2 w/o Solution & Visual (Pure T_q, Track A)",
            kind="v3_2_two_stage",
            datasets=("eedi",),
            model_overrides={
                "concept_mode": "pairwise_gcn",
                "gcn_layers": 1,
                "use_visual": False,
                "use_solution": False,
                "post_diag_mode": "none",
            },
            train_overrides={"p_drop": 0.0},
        ),
        OptExpSpec(
            exp_id="exp1_2_v3_2_pure_kc",
            phase="1",
            family="vlm_diag",
            title="Exp 1.2: ACD-MMKTv3.2 Pure KC (w/o All Multimodal, Track A)",
            kind="v3_2_two_stage",
            datasets=("eedi",),
            model_overrides={
                "concept_mode": "pairwise_gcn",
                "gcn_layers": 1,
                "use_multimodal": False,
                "use_visual": False,
                "use_solution": False,
                "post_diag_mode": "none",
            },
            train_overrides={"beta_d_stage1": 0.0, "lambda_sparse": 0.0, "p_drop": 0.0},
        ),
        OptExpSpec(
            exp_id="exp1_3_v3_2_lite_with_vpost",
            phase="1",
            family="lite_vpost",
            title="Exp 1.3: ACD-MMKTv3.2 Lite + Diagnostic v_post (Eedi Track B)",
            kind="v3_2_two_stage",
            datasets=("eedi",),
            model_overrides={
                "concept_mode": "pairwise_gcn",
                "gcn_layers": 1,
                "use_exercise_attn": False,
                "post_diag_mode": "diagnostic",
            },
        ),
    ]


def build_phase2a_specs() -> List[OptExpSpec]:
    """Phase 2a: Screening candidate architectural upgrades on Eedi Fold-0 (`v3_2_lite`, Track A)."""
    base_m = {
        "concept_mode": "pairwise_gcn",
        "gcn_layers": 1,
        "use_exercise_attn": False,
        "post_diag_mode": "none",
    }
    return [
        OptExpSpec(
            exp_id="exp2_1_3pl_lc0",
            phase="2a",
            family="3pl",
            title="Exp 2.1: Format-Conditioned Bounded 3PL-IRT (lambda_c=0.0)",
            kind="v3_2_two_stage",
            datasets=("eedi",),
            model_overrides={**base_m, "use_3pl_guessing": True, "max_guess": 0.25},
            train_overrides={"lambda_c": 0.0},
        ),
        OptExpSpec(
            exp_id="exp2_1_3pl_lc001",
            phase="2a",
            family="3pl",
            title="Exp 2.1: Format-Conditioned Bounded 3PL-IRT (lambda_c=0.01)",
            kind="v3_2_two_stage",
            datasets=("eedi",),
            model_overrides={**base_m, "use_3pl_guessing": True, "max_guess": 0.25},
            train_overrides={"lambda_c": 0.01},
        ),
        OptExpSpec(
            exp_id="exp2_2_c10_kc_step",
            phase="2a",
            family="c10",
            title="Exp 2.2: C10 KC-Aware Pairwise Ebbinghaus (same_kc vs other_kc steps)",
            kind="v3_2_two_stage",
            datasets=("eedi",),
            model_overrides={**base_m, "kc_aware_decay": True, "split_batch_signal": False},
        ),
        OptExpSpec(
            exp_id="exp2_2_c10_kc_step_split_batch",
            phase="2a",
            family="c10",
            title="Exp 2.2: C10 KC-Aware + Split Batch (is_zero_dt + same_quiz_pair)",
            kind="v3_2_two_stage",
            datasets=("eedi",),
            model_overrides={**base_m, "kc_aware_decay": True, "split_batch_signal": True},
        ),
        OptExpSpec(
            exp_id="exp2_3a_anneal_min001_eps0015",
            phase="2a",
            family="schedule",
            title="Exp 2.3a: Cosine Annealing beta_D (0.10->0.01) + FreezeSub1 + lambda_eps=0.015",
            kind="v3_2_two_stage",
            datasets=("eedi",),
            model_overrides=dict(base_m),
            train_overrides={
                "beta_d_stage1": 0.10,
                "beta_d_hold_epochs": 10,
                "beta_d_stage1_min": 0.01,
                "stage2_freeze_sub1": True,
                "lambda_epsilon": 0.015,
            },
        ),
        OptExpSpec(
            exp_id="exp2_3a_anneal_min002_eps0025",
            phase="2a",
            family="schedule",
            title="Exp 2.3a: Cosine Annealing beta_D (0.10->0.02) + FreezeSub1 + lambda_eps=0.025",
            kind="v3_2_two_stage",
            datasets=("eedi",),
            model_overrides=dict(base_m),
            train_overrides={
                "beta_d_stage1": 0.10,
                "beta_d_hold_epochs": 10,
                "beta_d_stage1_min": 0.02,
                "stage2_freeze_sub1": True,
                "lambda_epsilon": 0.025,
            },
        ),
        OptExpSpec(
            exp_id="exp2_3b_random_prefix",
            phase="2a",
            family="prefix",
            title="Exp 2.3b: Random Prefix Masking (p=0.40, L_eff in [50, 200])",
            kind="v3_2_two_stage",
            datasets=("eedi",),
            model_overrides=dict(base_m),
            train_overrides={"random_prefix_prob": 0.40, "random_prefix_min_len": 50},
        ),
    ]


def _split_model_and_train_cfg(locked_cfg: Dict[str, Any], dataset_key: str) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Split a unified candidate config into dataset-appropriate model_overrides and train_overrides."""
    is_eedi = dataset_key == "eedi"
    m_ov = {
        "concept_mode": str(locked_cfg.get("concept_mode", "pairwise_gcn")),
        "gcn_layers": int(locked_cfg.get("gcn_layers", 1)),
        "use_exercise_attn": bool(locked_cfg.get("use_exercise_attn", False)),
        "use_3pl_guessing": bool(locked_cfg.get("use_3pl_guessing", False)),
        "max_guess": float(locked_cfg.get("max_guess", 0.25)),
        "is_mcq_ctx_idx": 0 if is_eedi else 1,
        "kc_aware_decay": bool(locked_cfg.get("kc_aware_decay", False)),
        "split_batch_signal": bool(locked_cfg.get("split_batch_signal", False)) if is_eedi else False,
    }
    t_ov = {
        "lambda_c": float(locked_cfg.get("lambda_c", 0.0)) if m_ov["use_3pl_guessing"] else 0.0,
        "beta_d_stage1": float(locked_cfg.get("beta_d_stage1", 0.10)),
        "beta_d_hold_epochs": int(locked_cfg.get("beta_d_hold_epochs", 10)),
        "beta_d_stage1_min": locked_cfg.get("beta_d_stage1_min", None),
        "stage2_freeze_sub1": bool(locked_cfg.get("stage2_freeze_sub1", False)),
        "lambda_epsilon": float(locked_cfg.get("lambda_epsilon", 0.05)),
        "random_prefix_prob": float(locked_cfg.get("random_prefix_prob", 0.0)) if is_eedi else 0.0,
        "random_prefix_min_len": int(locked_cfg.get("random_prefix_min_len", 50)),
    }
    return m_ov, t_ov


def build_phase2b_specs(locked_cfg: Dict[str, Any]) -> List[OptExpSpec]:
    """Phase 2b: Unified `ACD-MMKTv3.2+` candidate on Eedi Track A and Track B."""
    m_ov, t_ov = _split_model_and_train_cfg(locked_cfg, "eedi")
    return [
        OptExpSpec(
            exp_id="exp2_4_v3_2_plus_trackA",
            phase="2b",
            family="unified",
            title="Exp 2.4: Unified ACD-MMKTv3.2+ (Eedi Track A: post_diag_mode=none)",
            kind="v3_2_two_stage",
            datasets=("eedi",),
            model_overrides={**m_ov, "post_diag_mode": "none"},
            train_overrides=dict(t_ov),
        ),
        OptExpSpec(
            exp_id="exp2_4_v3_2_plus_trackB",
            phase="2b",
            family="unified",
            title="Exp 2.4: Unified ACD-MMKTv3.2+ (Eedi Track B: post_diag_mode=diagnostic)",
            kind="v3_2_two_stage",
            datasets=("eedi",),
            model_overrides={**m_ov, "post_diag_mode": "diagnostic"},
            train_overrides=dict(t_ov),
        ),
    ]


def build_phase3_specs(locked_cfg: Dict[str, Any]) -> List[OptExpSpec]:
    """
    Phase 3: Unified `ACD-MMKTv3.2+` on XES3G5M Fold-0 + dynamically generated
    single-component ablations for whichever upgrades are active in `locked_cfg`.
    """
    m_ov, t_ov = _split_model_and_train_cfg(locked_cfg, "xes3g5m")
    specs: List[OptExpSpec] = [
        OptExpSpec(
            exp_id="exp3_1_v3_2_plus",
            phase="3",
            family="unified",
            title="Exp 3.1: Unified ACD-MMKTv3.2+ on XES3G5M Fold-0",
            kind="v3_2_two_stage",
            datasets=("xes3g5m",),
            model_overrides={**m_ov, "post_diag_mode": "none"},
            train_overrides=dict(t_ov),
        )
    ]

    # Base XES3G5M v3_2_lite settings to isolate each active new feature cleanly (Exp 3.2)
    lite_m = {
        "concept_mode": str(locked_cfg.get("concept_mode", "pairwise_gcn")),
        "gcn_layers": int(locked_cfg.get("gcn_layers", 1)),
        "use_exercise_attn": bool(locked_cfg.get("use_exercise_attn", False)),
        "is_mcq_ctx_idx": 1,
        "post_diag_mode": "none",
    }

    if m_ov["use_3pl_guessing"]:
        specs.append(
            OptExpSpec(
                exp_id="exp3_2_plus_3pl",
                phase="3",
                family="ablation",
                title="Exp 3.2: Isolated +3PL-IRT (is_mcq col 1) on XES3G5M v3_2_lite",
                kind="v3_2_two_stage",
                datasets=("xes3g5m",),
                model_overrides={**lite_m, "use_3pl_guessing": True, "max_guess": m_ov["max_guess"]},
                train_overrides={"lambda_c": t_ov["lambda_c"]},
            )
        )

    if m_ov["kc_aware_decay"]:
        specs.append(
            OptExpSpec(
                exp_id="exp3_2_plus_c10_kc_step",
                phase="3",
                family="ablation",
                title="Exp 3.2: Isolated +C10 KC-Aware Step on XES3G5M v3_2_lite",
                kind="v3_2_two_stage",
                datasets=("xes3g5m",),
                model_overrides={**lite_m, "kc_aware_decay": True},
            )
        )

    has_sched = (
        t_ov["beta_d_stage1_min"] is not None
        or t_ov["stage2_freeze_sub1"]
        or abs(t_ov["lambda_epsilon"] - 0.05) > 1e-9
    )
    if has_sched:
        specs.append(
            OptExpSpec(
                exp_id="exp3_2_plus_schedule",
                phase="3",
                family="ablation",
                title="Exp 3.2: Isolated +Schedule (Annealing/Stage2) on XES3G5M v3_2_lite",
                kind="v3_2_two_stage",
                datasets=("xes3g5m",),
                model_overrides=dict(lite_m),
                train_overrides={
                    "beta_d_stage1": t_ov["beta_d_stage1"],
                    "beta_d_hold_epochs": t_ov["beta_d_hold_epochs"],
                    "beta_d_stage1_min": t_ov["beta_d_stage1_min"],
                    "stage2_freeze_sub1": t_ov["stage2_freeze_sub1"],
                    "lambda_epsilon": t_ov["lambda_epsilon"],
                },
            )
        )
    return specs


# ---------------------------------------------------------------------------
# Post-Run Diagnostic Audits (C10 Decay Shares & 3PL Guessing & Sign Definitions)
# ---------------------------------------------------------------------------

@torch.no_grad()
def _compute_c10_decay_shares(
    model: ACDMMKTv3_2,
    ctx: Dict[str, Any],
    mu_concept_prior: torch.Tensor,
    device: torch.device,
) -> Dict[str, Any]:
    """Measure learned Ebbinghaus decay shares (supports both standard and KC-aware steps)."""
    model.eval()
    model.precompute_item_bank_cache(mu_concept_prior.to(device), chunk_size=256)
    cache = {k: v.detach() for k, v in model.cached_item_properties.items() if isinstance(v, torch.Tensor)}
    model.clear_item_bank_cache()

    strided = ctx["strided_seq"]
    seq_lens = strided["seq_mask"].sum(dim=1).numpy()
    long_idx = np.where(seq_lens >= 50)[0][:96]
    if len(long_idx) == 0:
        long_idx = np.where(seq_lens >= 10)[0][:96]

    step_vals, same_vals, other_vals, time_vals, kc_vals = [], [], [], [], []
    for start in range(0, len(long_idx), 32):
        idx = long_idx[start : start + 32]
        q_b = strided["q_seq"][idx].to(device)
        sm_b = strided["seq_mask"][idx].to(device)
        tp = _extract_batch_temporal_and_vpost(model, strided, idx, device)

        rec = _recompute_pairwise_sub3_scores(
            model.sub3,
            cache["x_q"][q_b],
            cache["x_query"][q_b],
            tp["lag_b"],
            tp["kc_b"],
            tp["kc_first_flag"],
            tp["batch_flag"],
            leaf_kcs=model.bank_leaf_kcs[q_b],
            leaf_kc_mask=model.bank_kc_mask[q_b],
            quiz_id_seq=tp["quiz_id_seq"],
        )
        for b_i in range(q_b.size(0)):
            ln = int(sm_b[b_i].sum().item())
            if ln < 10:
                continue
            tril_m = torch.tril(torch.ones((ln, ln), dtype=torch.bool, device=device), diagonal=-1)
            step_vals.append(rec["step_pen"][b_i, :, :ln, :ln][:, tril_m].cpu().numpy())
            same_vals.append(rec["same_step_pen"][b_i, :, :ln, :ln][:, tril_m].cpu().numpy())
            other_vals.append(rec["other_step_pen"][b_i, :, :ln, :ln][:, tril_m].cpu().numpy())
            time_vals.append(rec["time_pen"][b_i, :, :ln, :ln][:, tril_m].cpu().numpy())
            kc_vals.append(rec["kc_pen"][b_i, :, :ln, :ln][:, tril_m].cpu().numpy())

    sp_all = np.concatenate(step_vals, axis=1)
    ssp_all = np.concatenate(same_vals, axis=1)
    osp_all = np.concatenate(other_vals, axis=1)
    tp_all = np.concatenate(time_vals, axis=1)
    kp_all = np.concatenate(kc_vals, axis=1)
    tot_all = sp_all + tp_all + kp_all + 1e-12

    out = {
        "kc_aware_decay": bool(getattr(model.sub3, "kc_aware_decay", False)),
        "split_batch_signal": bool(getattr(model.sub3, "split_batch_signal", False)),
        "step_share_pct": float(100.0 * np.mean(sp_all / tot_all)),
        "same_step_share_pct": float(100.0 * np.mean(ssp_all / tot_all)),
        "other_step_share_pct": float(100.0 * np.mean(osp_all / tot_all)),
        "time_share_pct": float(100.0 * np.mean(tp_all / tot_all)),
        "kc_share_pct": float(100.0 * np.mean(kp_all / tot_all)),
    }
    if getattr(model.sub3, "kc_aware_decay", False) and model.sub3.omega_same is not None:
        out["theta_same_kc_mean"] = float(F.softplus(model.sub3.omega_same).mean().item())
        out["theta_other_kc_mean"] = float(F.softplus(model.sub3.omega_other).mean().item())
    if getattr(model.sub3, "split_batch_signal", False) and model.sub3.eta_zero_dt is not None:
        out["eta_zero_dt_mean"] = float(model.sub3.eta_zero_dt.mean().item())
        out["eta_same_quiz_mean"] = float(model.sub3.eta_same_quiz.mean().item())
    return out


def _compute_slice_metrics(
    preds: np.ndarray,
    targets: np.ndarray,
    strata: Dict[str, np.ndarray],
) -> Dict[str, float]:
    """Compute AUC across all relevant targeted slices."""
    out: Dict[str, float] = {}
    for sname, smask in strata.items():
        if sname == "overall" or int(np.sum(smask)) < 10:
            continue
        ym = targets[smask]
        if np.unique(ym).size < 2:
            continue
        out[sname] = float(compute_binary_metrics(preds[smask], ym)["auc"])
    return out


@torch.no_grad()
def _evaluate_sota_predictions(
    model: torch.nn.Module,
    test_loader: DataLoader,
    device: torch.device,
) -> Tuple[np.ndarray, np.ndarray]:
    """Run deterministic inference for SOTA baseline models."""
    model.eval()
    preds, targets = [], []
    for batch in test_loader:
        batch = {k: (v.to(device, non_blocking=True) if isinstance(v, torch.Tensor) else v) for k, v in batch.items()}
        em = batch.get("eval_mask", batch["loss_mask"]).bool()
        out = model(batch)
        if em.any():
            preds.append(out["probs"][em].detach().float().cpu().numpy())
            targets.append(batch["r_seq"][em].detach().cpu().numpy())
    return np.concatenate(preds), np.concatenate(targets)


def _sync_exp_to_drive(exp_dir: str, dataset_key: str, exp_id: str, drive_backup_dir: Optional[str]) -> None:
    """Copy finished experiment artifacts to Google Drive backup directory."""
    if not drive_backup_dir:
        return
    dst_dir = os.path.join(drive_backup_dir, dataset_key, exp_id)
    os.makedirs(dst_dir, exist_ok=True)
    for fn in os.listdir(exp_dir):
        src_f = os.path.join(exp_dir, fn)
        if os.path.isfile(src_f):
            shutil.copy2(src_f, os.path.join(dst_dir, fn))


# ---------------------------------------------------------------------------
# Experiment Execution
# ---------------------------------------------------------------------------

def execute_optimization_experiment(
    spec: OptExpSpec,
    dataset_key: str,
    profile_cfg: Dict[str, Any],
    stage1_epochs_override: Optional[int],
    stage2_epochs_override: Optional[int],
    seed_override: Optional[int],
    out_root: str,
    force: bool,
    drive_backup_dir: Optional[str],
    logger: Any,
) -> Dict[str, Any]:
    """Train, evaluate, and run automated Post-Run Gates for one Phase 1-3 experiment."""
    exp_dir = os.path.join(out_root, dataset_key, spec.exp_id)
    res_json_path = os.path.join(exp_dir, "result.json")

    if os.path.exists(res_json_path) and not force:
        logger.info(f"[SKIP] {dataset_key}/{spec.exp_id} already completed.")
        with open(res_json_path, "r", encoding="utf-8") as f:
            return json.load(f)

    os.makedirs(exp_dir, exist_ok=True)
    ds_cfg = load_yaml_config("configs/dataset/eedi_task34.yaml" if dataset_key == "eedi" else "configs/dataset/xes3g5m.yaml")
    tr_cfg = load_yaml_config("configs/train_acd_mmkt_v3_2_eedi.yaml" if dataset_key == "eedi" else "configs/train_acd_mmkt_v3_2.yaml")
    model_cfg = load_yaml_config("configs/model/acd_mmkt_v3_2.yaml")

    paths = resolve_dataset_paths(dataset_key=dataset_key, dataset_cfg=ds_cfg, train_cfg=tr_cfg, model_family="acd_mmkt_v3_2")
    data_dir = paths["data_dir"]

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
        dataset_key=dataset_key,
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
    ctx = build_aligned_test_context(dataset_key, data_dir)

    # ------------------------------------------------------------------
    # Branch A: SOTA Baseline with Optional Causal v_post (Exp 1.1)
    # ------------------------------------------------------------------
    if spec.kind == "sota_baseline":
        d_post = int(spec.model_overrides.get("d_post_diag", 0))
        model = build_sota_baseline(
            model_name=str(spec.baseline_name),
            num_questions=num_questions,
            num_kcs=num_kcs,
            d_model=int(model_cfg.get("d_model", 128)),
            dropout=float(model_cfg.get("dropout", 0.15)),
            max_seq_len=int(model_cfg.get("max_seq_len", 200)),
            static_item_bank=static_bank,
            d_post_diag=d_post,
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
        np.save(os.path.join(exp_dir, "test_predictions.npy"), test_preds)

        test_metrics = compute_binary_metrics(test_preds, test_targets, num_ece_bins=15)
        test_metrics["student_macro_auc"] = student_macro_auc(test_preds, test_targets, ctx["student_index"])["macro_auc"]
        slice_metrics = _compute_slice_metrics(test_preds, test_targets, ctx["strata"])

        result_payload = {
            "exp_id": spec.exp_id,
            "phase": spec.phase,
            "family": spec.family,
            "title": spec.title,
            "dataset": dataset_key,
            "kind": spec.kind,
            "seed": seed,
            "num_params": int(num_params),
            "best_val_auc": float(train_res["best_val_auc"]),
            "best_epoch": int(train_res["best_epoch"]),
            "total_time_mins": float(train_res["total_time_mins"]),
            "nan_inf_count": nan_count,
            "test_metrics": test_metrics,
            "slice_metrics": slice_metrics,
        }
        with open(res_json_path, "w", encoding="utf-8") as f:
            json.dump(result_payload, f, indent=2)
        _sync_exp_to_drive(exp_dir, dataset_key, spec.exp_id, drive_backup_dir)
        del model, trainer
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return result_payload

    # ------------------------------------------------------------------
    # Branch B: ACD-MMKTv3_2 / v3.2+ Two-Stage Training & Post-Run Gates
    # ------------------------------------------------------------------
    item_bank_meta = train_loader.dataset.get_static_item_bank()
    n_q = item_bank_meta.get("N_q")
    d_q = item_bank_meta.get("D_q")
    mu_concept_prior = item_bank_meta.get("mu_concept")

    m_kwargs: Dict[str, Any] = {
        "d_raw_txt": int(model_cfg.get("d_raw_txt", 768)),
        "d_raw_img": int(model_cfg.get("d_raw_img", 768)),
        "d_model": int(model_cfg.get("d_model", 128)),
        "num_heads": int(model_cfg.get("num_heads", 4)),
        "max_seq_len": int(model_cfg.get("max_seq_len", 200)),
        "dropout": float(model_cfg.get("dropout", 0.15)),
        "p_drop": p_drop,
        "concept_mode": str(spec.model_overrides.get("concept_mode", model_cfg.get("concept_mode", "pairwise_gcn"))),
        "gcn_layers": int(spec.model_overrides.get("gcn_layers", model_cfg.get("gcn_layers", 1))),
        "gamma_vis": float(model_cfg.get("gamma_vis", 1.5)),
        "delta_a": float(model_cfg.get("delta_a", 0.1)),
        "use_solution": bool(spec.model_overrides.get("use_solution", model_cfg.get("use_solution", True))),
        "use_visual": bool(spec.model_overrides.get("use_visual", model_cfg.get("use_visual", True))),
        "use_exercise_attn": bool(spec.model_overrides.get("use_exercise_attn", model_cfg.get("use_exercise_attn", True))),
        "use_lltm_r_residual": bool(spec.model_overrides.get("use_lltm_r_residual", model_cfg.get("use_lltm_r_residual", True))),
        "post_diag_mode": str(spec.model_overrides.get("post_diag_mode", tr_merged.get("post_diag_mode", "none"))),
        "use_multimodal": bool(spec.model_overrides.get("use_multimodal", True)),
        "use_3pl_guessing": bool(spec.model_overrides.get("use_3pl_guessing", False)),
        "max_guess": float(spec.model_overrides.get("max_guess", 0.25)),
        "is_mcq_ctx_idx": int(spec.model_overrides.get("is_mcq_ctx_idx", 0 if dataset_key == "eedi" else 1)),
        "kc_aware_decay": bool(spec.model_overrides.get("kc_aware_decay", False)),
        "split_batch_signal": bool(spec.model_overrides.get("split_batch_signal", False)),
    }

    model = ACDMMKTv3_2(static_item_bank=static_bank, **m_kwargs)
    num_params = sum(p.numel() for p in model.parameters())

    s1_epochs = int(tr_merged.get("stage1_epochs", 50))
    s2_epochs = int(tr_merged.get("stage2_epochs", 20))
    beta_d_s1 = float(tr_merged.get("beta_d_stage1", 0.10))
    lambda_sparse = float(tr_merged.get("lambda_sparse", 0.005))
    lambda_eps = float(tr_merged.get("lambda_epsilon", 0.05))
    kappa = float(tr_merged.get("kappa", 10.0))
    stage2_freeze_sub1 = bool(tr_merged.get("stage2_freeze_sub1", False))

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
        model_cfg=m_kwargs,
        stage1_warmup_epochs=int(tr_merged.get("stage1_warmup_epochs", 2)),
        stage2_warmup_epochs=int(tr_merged.get("stage2_warmup_epochs", 1)),
        stage1_eta_min=float(tr_merged.get("stage1_eta_min", 1e-5)),
        stage2_eta_min=float(tr_merged.get("stage2_eta_min", 1e-5)),
        beta_d_stage1=beta_d_s1,
        lambda_sparse=lambda_sparse,
        lambda_epsilon=lambda_eps,
        kappa=kappa,
        stage2_freeze_sub1=stage2_freeze_sub1,
        lambda_c=float(tr_merged.get("lambda_c", 0.0)),
        beta_d_stage1_min=tr_merged.get("beta_d_stage1_min", None),
        beta_d_hold_epochs=int(tr_merged.get("beta_d_hold_epochs", 10)),
        random_prefix_prob=float(tr_merged.get("random_prefix_prob", 0.0)),
        random_prefix_min_len=int(tr_merged.get("random_prefix_min_len", 50)),
        logger=logger,
    )
    train_res = trainer.train(stage1_epochs=s1_epochs, stage2_epochs=s2_epochs)

    # Evaluate best Stage-1 and final Stage-2 checkpoints cleanly
    s1_ckpt_path = os.path.join(exp_dir, "best_stage1_model.pt")
    s1_snap: Optional[Dict[str, np.ndarray]] = None
    s1_test_metrics: Dict[str, float] = {}
    if os.path.exists(s1_ckpt_path):
        ckpt1 = torch.load(s1_ckpt_path, map_location=device, weights_only=False)
        model.load_state_dict(ckpt1["model_state_dict"])
        s1_preds, s1_targets = _evaluate_predictions(model, test_loader, mu_concept_prior, device)
        np.save(os.path.join(exp_dir, "stage1_test_predictions.npy"), s1_preds)
        s1_test_metrics = compute_binary_metrics(s1_preds, s1_targets, num_ece_bins=15)
        s1_test_metrics["student_macro_auc"] = student_macro_auc(s1_preds, s1_targets, ctx["student_index"])["macro_auc"]
        s1_snap = _extract_item_bank_snapshot(model, mu_concept_prior, device)

    best_ckpt_path = os.path.join(exp_dir, "best_model.pt")
    ckpt2 = torch.load(best_ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt2["model_state_dict"])
    test_preds, test_targets = _evaluate_predictions(model, test_loader, mu_concept_prior, device)
    nan_count = int(np.isnan(test_preds).sum() + np.isinf(test_preds).sum())
    np.save(os.path.join(exp_dir, "test_predictions.npy"), test_preds)

    test_metrics = compute_binary_metrics(test_preds, test_targets, num_ece_bins=15)
    test_metrics["student_macro_auc"] = student_macro_auc(test_preds, test_targets, ctx["student_index"])["macro_auc"]
    slice_metrics = _compute_slice_metrics(test_preds, test_targets, ctx["strata"])
    s2_snap = _extract_item_bank_snapshot(model, mu_concept_prior, device)

    # ------------------------------------------------------------------
    # Automated Post-Run Gates: IRT, Tier-2 Sign Definitions, 3PL, C10, C12
    # ------------------------------------------------------------------
    irt_path = f"outputs/reports/acd_mmkt_v3/local_validation/{dataset_key}_fold0_offline_2pl_irt.pt"
    if os.path.exists(irt_path):
        irt_fit = torch.load(irt_path, map_location="cpu", weights_only=False)
    else:
        irt_fit = fit_offline_2pl_irt_fold_train(dataset_key, data_dir, device)

    psych_audit = _run_psychometric_and_content_audit(
        stage1_snap=s1_snap,
        stage2_snap=s2_snap,
        dataset_key=dataset_key,
        data_dir=data_dir,
        static_bank=static_bank,
        irt_fit=irt_fit,
    )

    # Material (>0.05) & flip sign contradiction definitions
    nq_np = n_q.cpu().numpy() if n_q is not None else np.ones(num_questions)
    content_sum = s2_snap["delta_mu_stem"] + s2_snap["delta_mu_sol"]
    eps_np = s2_snap["epsilon_q"]
    seen_m = nq_np > 0
    rare_m = (nq_np > 0) & (nq_np <= 10)
    sign_seen = compute_sign_disagreement_metrics(content_sum, eps_np, seen_m)
    sign_rare = compute_sign_disagreement_metrics(content_sum, eps_np, rare_m)
    psych_audit["material_sign_contradiction_seen_rate"] = sign_seen["material_sign_contradiction_rate"]
    psych_audit["material_sign_contradiction_rare_rate"] = sign_rare["material_sign_contradiction_rate"]
    psych_audit["total_sign_flip_seen_rate"] = sign_seen["total_sign_flip_rate"]

    # 3PL Guessing distribution audit
    if model.use_3pl_guessing:
        model.eval()
        model.precompute_item_bank_cache(mu_concept_prior.to(device), chunk_size=256)
        props_3pl = model.cached_item_properties
        cg_np = props_3pl["c_guess"].detach().cpu().numpy()
        mcq_np = props_3pl["is_mcq"].detach().cpu().numpy() > 0.5
        model.clear_item_bank_cache()
        cg_mcq = cg_np[mcq_np] if np.any(mcq_np) else cg_np
        psych_audit["c_guess_audit"] = {
            "num_mcq": int(np.sum(mcq_np)),
            "mean": float(np.mean(cg_mcq)),
            "std": float(np.std(cg_mcq)),
            "min": float(np.min(cg_mcq)),
            "max": float(np.max(cg_mcq)),
        }

    # Exact C12 total-derivative monotonicity audit
    max_win_c12 = 300 if dataset_key == "xes3g5m" else None
    monotonicity_audit = run_c12_monotonicity_audit(
        dataset_key=dataset_key,
        model=model,
        ctx=ctx,
        mu_concept_prior=mu_concept_prior,
        device=device,
        max_windows=max_win_c12,
    )

    # C10 decay shares
    c10_shares = _compute_c10_decay_shares(model, ctx, mu_concept_prior, device)

    try:
        _save_sample_explanation(
            model=model,
            test_loader=test_loader,
            data_dir=data_dir,
            mu_prior=mu_concept_prior,
            device=device,
            out_md_path=os.path.join(exp_dir, "sample_explanation.md"),
        )
    except Exception as e:
        logger.warning(f"Sample explanation extraction skipped for {spec.exp_id}: {e}")

    result_payload = {
        "exp_id": spec.exp_id,
        "phase": spec.phase,
        "family": spec.family,
        "title": spec.title,
        "dataset": dataset_key,
        "kind": spec.kind,
        "seed": seed,
        "num_params": int(num_params),
        "model_cfg": m_kwargs,
        "train_overrides": spec.train_overrides,
        "best_val_auc": float(train_res["best_val_auc"]),
        "best_epoch": int(train_res["best_epoch"]),
        "total_time_mins": float(train_res["total_time_mins"]),
        "nan_inf_count": nan_count,
        "stage1": {"test_metrics": s1_test_metrics, "best_val_auc": float(train_res["stage1"]["best_val_auc"])},
        "test_metrics": test_metrics,
        "slice_metrics": slice_metrics,
        "psychometric": psych_audit,
        "monotonicity": monotonicity_audit,
        "c10_decay_shares": c10_shares,
    }
    with open(res_json_path, "w", encoding="utf-8") as f:
        json.dump(result_payload, f, indent=2)
    _sync_exp_to_drive(exp_dir, dataset_key, spec.exp_id, drive_backup_dir)

    del model, trainer
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return result_payload


# ---------------------------------------------------------------------------
# Phase-2a Automated Gate Selection & Candidate Manifest Builder
# ---------------------------------------------------------------------------

def evaluate_phase2a_gates(
    exp_records: Dict[str, Dict[str, Any]],
    ref_auc: float = 0.7876,
    ref_ece: float = 0.0119,
    ref_long_gap_1d: float = 0.7737,
    ref_long_gap_7d: float = 0.7651,
) -> Dict[str, Any]:
    """
    Evaluate all Phase-2a runs against quantitative Go/No-Go gates and produce the
    auto-recommended `ACD-MMKTv3.2+` configuration manifest.
    """
    gate_details: Dict[str, Any] = {}
    passing_by_family: Dict[str, List[Tuple[str, float, float]]] = {}

    for spec in build_phase2a_specs():
        eid = spec.exp_id
        rec = exp_records.get(eid)
        if not rec:
            continue

        tm = rec.get("test_metrics", {})
        s1_auc = float(rec.get("stage1", {}).get("test_metrics", {}).get("auc", float("nan")))
        s2_auc = float(tm.get("auc", 0.0))
        ece = float(tm.get("ece", 1.0))
        sl = rec.get("slice_metrics", {})
        ps = rec.get("psychometric", {})
        mn = rec.get("monotonicity", {})
        c10 = rec.get("c10_decay_shares", {})

        checks: Dict[str, bool] = {
            "nan_inf_zero": int(rec.get("nan_inf_count", 1)) == 0,
            "c12_zero_viol": float(mn.get("dphat_dmu_gt_0_violation_rate_pct", 100.0)) == 0.0,
            "c12_zero_dtheta": float(mn.get("dtheta_dmu_abs_max", 1.0)) <= 1e-7,
            "rho_irt_ge_090": float(ps.get("tilde_mu_vs_b_irt_warm_spearman", {}).get("rho", 0.0)) >= 0.90,
            "rho_content_ge_92": float(ps.get("rho_content_seen_mean", 0.0)) >= 0.92,
            "material_flip_lt_2pct": float(ps.get("material_sign_contradiction_seen_rate", 1.0)) < 0.02,
            "material_flip_rare_0pct": float(ps.get("material_sign_contradiction_rare_rate", 1.0)) == 0.0,
            "stage2_non_regression": (not math.isfinite(s1_auc)) or (s2_auc >= s1_auc - 1e-4),
        }

        if spec.family == "3pl":
            cg_std = float(ps.get("c_guess_audit", {}).get("std", 0.0))
            checks["3pl_non_degenerate_std_gt_001"] = cg_std > 0.01
            checks["auc_gain_or_ece"] = (s2_auc > ref_auc) or (s2_auc >= ref_auc - 1e-4 and ece < ref_ece)
        elif spec.family == "c10":
            t_share = float(c10.get("time_share_pct", 0.0))
            checks["c10_time_share_gt_25pct"] = t_share > 25.0
            checks["auc_gain_or_ece"] = (s2_auc > ref_auc) or (s2_auc >= ref_auc - 1e-4 and ece < ref_ece)
        elif spec.family == "schedule":
            checks["auc_gain_or_ece"] = (s2_auc > ref_auc) or (s2_auc >= ref_auc - 1e-4 and ece < ref_ece)
        elif spec.family == "prefix":
            lg1 = float(sl.get("long_gap_1d", 0.0))
            lg7 = float(sl.get("long_gap_7d", 0.0))
            checks["long_gap_1d_ok"] = lg1 >= ref_long_gap_1d - 0.002
            checks["long_gap_7d_ok"] = lg7 >= ref_long_gap_7d - 0.002
            checks["auc_strictly_better"] = s2_auc > ref_auc

        passed = all(checks.values())
        gate_details[eid] = {
            "family": spec.family,
            "auc": s2_auc,
            "ece": ece,
            "delta_auc_vs_v3_2_lite": float(s2_auc - ref_auc),
            "passed_all_gates": passed,
            "checks": checks,
        }
        if passed:
            passing_by_family.setdefault(spec.family, []).append((eid, s2_auc, ece))

    recommended = default_v3_2_plus_candidate_config()
    selected_exp_ids: Dict[str, Optional[str]] = {}
    spec_map = {s.exp_id: s for s in build_phase2a_specs()}

    for fam in ("3pl", "c10", "schedule", "prefix"):
        cands = passing_by_family.get(fam, [])
        if not cands:
            selected_exp_ids[fam] = None
            continue
        # Pick highest AUC, breaking ties by lowest ECE
        cands.sort(key=lambda x: (x[1], -x[2]), reverse=True)
        best_eid = cands[0][0]
        selected_exp_ids[fam] = best_eid
        sp = spec_map[best_eid]
        for k in ("use_3pl_guessing", "max_guess", "kc_aware_decay", "split_batch_signal"):
            if k in sp.model_overrides:
                recommended[k] = sp.model_overrides[k]
        for k in (
            "lambda_c",
            "beta_d_stage1",
            "beta_d_hold_epochs",
            "beta_d_stage1_min",
            "stage2_freeze_sub1",
            "lambda_epsilon",
            "random_prefix_prob",
            "random_prefix_min_len",
        ):
            if k in sp.train_overrides:
                recommended[k] = sp.train_overrides[k]

    return {
        "reference_v3_2_lite": {
            "auc": ref_auc,
            "ece": ref_ece,
            "long_gap_1d": ref_long_gap_1d,
            "long_gap_7d": ref_long_gap_7d,
        },
        "gate_details": gate_details,
        "selected_family_winners": selected_exp_ids,
        "recommended_config": recommended,
    }


def load_locked_candidate_config(
    candidate_config_path: Optional[str],
    manifest_path: str = DEFAULT_MANIFEST_PATH,
) -> Dict[str, Any]:
    """Load locked `v3_2_plus` config, falling back to Phase-2a manifest recommendation or baseline."""
    paths_to_try = [p for p in (candidate_config_path, DEFAULT_LOCKED_CONFIG_PATH) if p]
    for p in paths_to_try:
        if os.path.exists(p):
            with open(p, "r", encoding="utf-8") as f:
                data = json.load(f)
            if "recommended_config" in data:
                return dict(data["recommended_config"])
            return dict(data)
    if os.path.exists(manifest_path):
        with open(manifest_path, "r", encoding="utf-8") as f:
            mdata = json.load(f)
        if "recommended_config" in mdata:
            return dict(mdata["recommended_config"])
    return default_v3_2_plus_candidate_config()


# ---------------------------------------------------------------------------
# Report Synthesis (Bootstrap 2,000 + DeLong + Holm-Bonferroni)
# ---------------------------------------------------------------------------

def _load_opt_records(out_root: str, dataset_key: str) -> Dict[str, Dict[str, Any]]:
    ds_dir = os.path.join(out_root, dataset_key)
    records: Dict[str, Dict[str, Any]] = {}
    if not os.path.isdir(ds_dir):
        return records
    for sub in sorted(os.listdir(ds_dir)):
        rj = os.path.join(ds_dir, sub, "result.json")
        if os.path.exists(rj):
            with open(rj, "r", encoding="utf-8") as f:
                records[sub] = json.load(f)
    return records


def _discover_all_refs(dataset_key: str, out_root: str) -> Dict[str, np.ndarray]:
    """Load historical v3.0/v3.1/v3.2/SOTA predictions plus any completed Phase 1-3 runs."""
    refs = _discover_reference_predictions(dataset_key)
    extra_candidates = {
        "v3_2_lite": [
            f"outputs/checkpoints/acd_mmkt_v3_2_fold0_validation/{dataset_key}/v3_2_lite/test_predictions.npy",
        ],
        "v3_2_with_vpost": [
            f"outputs/checkpoints/acd_mmkt_v3_2_fold0_validation/{dataset_key}/v3_2_with_vpost/test_predictions.npy",
        ],
    }
    for name, cands in extra_candidates.items():
        if name not in refs:
            for p in cands:
                if os.path.exists(p):
                    refs[name] = np.load(p).astype(np.float64)
                    break

    ds_dir = os.path.join(out_root, dataset_key)
    if os.path.isdir(ds_dir):
        for sub in sorted(os.listdir(ds_dir)):
            pp = os.path.join(ds_dir, sub, "test_predictions.npy")
            if os.path.exists(pp):
                refs[sub] = np.load(pp).astype(np.float64)
    return refs


def synthesize_optimization_reports(
    out_root: str = DEFAULT_OUT_ROOT,
    report_dir: str = DEFAULT_REPORT_DIR,
) -> None:
    """Synthesize Markdown + JSON reports for Phases 1-3 and write `phase2_candidate_manifest.json`."""
    os.makedirs(report_dir, exist_ok=True)
    master: Dict[str, Any] = {}
    md_lines = ["# Kết Quả Chiến Dịch Tối Ưu & Kiểm Định ACD-MMKTv3.2+ (Giai Đoạn 1–3, Fold 0)", ""]

    for ds in ("eedi", "xes3g5m"):
        exp_records = _load_opt_records(out_root, ds)
        if not exp_records:
            continue

        data_dir = "data/processed/Eedi" if ds == "eedi" else "data/processed/XES3G5M"
        ctx = build_aligned_test_context(ds, data_dir)
        targets = ctx["targets"]
        student_idx = ctx["student_index"]

        pred_map_all = _discover_all_refs(ds, out_root)
        pred_map: Dict[str, np.ndarray] = {}
        point_map: Dict[str, Dict[str, float]] = {}
        for k, p in pred_map_all.items():
            if len(p) == len(targets):
                pred_map[k] = p
                m = compute_binary_metrics(p, targets, num_ece_bins=15)
                m["student_macro_auc"] = student_macro_auc(p, targets, student_idx)["macro_auc"]
                point_map[k] = m

        ref_keys = [
            r for r in (
                "v3_2_lite",
                "v3_2_pairwise_gcn",
                "v3_2_with_vpost",
                "sota_akt_early_fusion",
                "exp1_1_akt_ef_with_vpost",
                "exp1_1_qikt_with_vpost",
                "c10_pairwise_realtime_repair",
                "v3_1_pairwise_gcn",
                "ref_v3_full",
                "exp1_2_v3_2_wo_sol_wo_vis",
            )
            if r in pred_map
        ]
        cand_keys = [k for k in exp_records if k in pred_map]

        comparisons: Dict[str, Dict[str, Any]] = {}
        if ref_keys and cand_keys:
            sub_preds = {k: pred_map[k] for k in set(ref_keys) | set(cand_keys)}
            sub_pts = {k: point_map[k] for k in sub_preds}
            boot = StudentClusterBootstrap(sub_preds, targets, student_idx, num_replicates=2000, seed=2026)
            reps = boot.run()
            bsum = boot.summarize(reps, sub_pts, alpha=0.05)
            dl = delong_pairwise_tests(sub_preds, targets)

            for rkey in ref_keys:
                p_b_raw, p_d_raw = {}, {}
                rows: Dict[str, Any] = {}
                for cid in cand_keys:
                    if cid == rkey:
                        continue
                    pk_fwd = f"{rkey}__vs__{cid}"
                    pk_rev = f"{cid}__vs__{rkey}"
                    if pk_fwd in bsum["pairwise"] and pk_fwd in dl:
                        row, d_row = bsum["pairwise"][pk_fwd], dl[pk_fwd]
                        ci_l, ci_h = float(-row["delta_auc_ci_high"]), float(-row["delta_auc_ci_low"])
                    elif pk_rev in bsum["pairwise"] and pk_rev in dl:
                        row, d_row = bsum["pairwise"][pk_rev], dl[pk_rev]
                        ci_l, ci_h = float(row["delta_auc_ci_low"]), float(row["delta_auc_ci_high"])
                    else:
                        continue
                    p_b_raw[cid] = float(row["p_value_auc"])
                    p_d_raw[cid] = float(d_row["p_value"])
                    rows[cid] = {
                        "delta_auc": float(point_map[cid]["auc"] - point_map[rkey]["auc"]),
                        "ci95_low": ci_l,
                        "ci95_high": ci_h,
                        "p_boot": float(row["p_value_auc"]),
                        "p_delong": float(d_row["p_value"]),
                    }
                hb_b = holm_bonferroni(p_b_raw) if p_b_raw else {}
                hb_d = holm_bonferroni(p_d_raw) if p_d_raw else {}
                for cid in rows:
                    rows[cid]["p_boot_holm"] = float(hb_b[cid])
                    rows[cid]["p_delong_holm"] = float(hb_d[cid])
                comparisons[rkey] = rows

        master[ds] = {
            "ref_metrics": {k: point_map[k] for k in ref_keys if k in point_map},
            "experiments": exp_records,
            "comparisons": comparisons,
        }

        md_lines.append(f"## {ds.upper()} (Fold 0)")
        md_lines.append("")
        md_lines.append("| Phase | Exp ID | Params | S1 AUC | Final AUC | Macro-AUC | ACC (%) | Brier | ECE | Viol (%) | ρ_content | MatFlip (%) |")
        md_lines.append("| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
        for eid, rec in sorted(exp_records.items(), key=lambda kv: (kv[1].get("phase", ""), kv[0])):
            tm = rec.get("test_metrics", {})
            s1_a = rec.get("stage1", {}).get("test_metrics", {}).get("auc", float("nan"))
            s1_s = f"{s1_a:.4f}" if math.isfinite(s1_a) else "—"
            ps = rec.get("psychometric", {})
            mn = rec.get("monotonicity", {})
            viol_s = f"{mn['dphat_dmu_gt_0_violation_rate_pct']:.4f}%" if "dphat_dmu_gt_0_violation_rate_pct" in mn else "—"
            rho_c = f"{ps['rho_content_seen_mean']*100:.1f}%" if "rho_content_seen_mean" in ps else "—"
            mflip = f"{ps['material_sign_contradiction_seen_rate']*100:.1f}%" if "material_sign_contradiction_seen_rate" in ps else "—"
            md_lines.append(
                f"| {rec.get('phase', '')} | `{eid}` | {rec.get('num_params', 0):,} | {s1_s} | "
                f"**{tm.get('auc', 0.0):.4f}** | {tm.get('student_macro_auc', 0.0):.4f} | "
                f"{tm.get('acc', 0.0)*100:.2f}% | {tm.get('brier', 0.0):.4f} | {tm.get('ece', 0.0):.4f} | "
                f"{viol_s} | {rho_c} | {mflip} |"
            )
        md_lines.append("")

        if ds == "eedi":
            # Phase-1 VLM leakage diagnostic summary
            if "exp1_2_v3_2_wo_solution" in exp_records and "exp1_2_v3_2_wo_sol_wo_vis" in exp_records:
                r_vis = exp_records["exp1_2_v3_2_wo_solution"]
                r_txt = exp_records["exp1_2_v3_2_wo_sol_wo_vis"]
                pw = comparisons.get("exp1_2_v3_2_wo_sol_wo_vis", {}).get("exp1_2_v3_2_wo_solution", {})
                md_lines.append("### Chẩn đoán Rò rỉ VLM (Exp 1.2: `T_q + I_q` vs `T_q` thuần)")
                for sl_name in ("q_stem_image", "layout_vertical", "domain_geometry", "freq_rare_le10"):
                    v1 = r_vis.get("slice_metrics", {}).get(sl_name, float("nan"))
                    v0 = r_txt.get("slice_metrics", {}).get(sl_name, float("nan"))
                    md_lines.append(f"- `{sl_name}`: `w/o Solution (T_q+I_q)` = `{v1:.4f}` vs `w/o Sol & Vis (T_q)` = `{v0:.4f}` (`Δ = {v1 - v0:+.4f}`)")
                if pw:
                    md_lines.append(
                        f"- Overall paired test: `ΔAUC = {pw['delta_auc']:+.4f}` "
                        f"[{pw['ci95_low']:+.4f}, {pw['ci95_high']:+.4f}], "
                        f"$p_{{\\text{{boot, Holm}}}} = {pw['p_boot_holm']:.3e}$, $p_{{\\text{{DeLong, Holm}}}} = {pw['p_delong_holm']:.3e}$"
                    )
                md_lines.append("")

            # Build Phase-2a candidate manifest whenever Phase-2a runs are present
            p2a_present = any(rec.get("phase") == "2a" for rec in exp_records.values())
            if p2a_present:
                ref_lite_auc = float(point_map["v3_2_lite"]["auc"]) if "v3_2_lite" in point_map else 0.7876
                ref_lite_ece = float(point_map["v3_2_lite"]["ece"]) if "v3_2_lite" in point_map else 0.0119
                ref_lg1, ref_lg7 = 0.7737, 0.7651
                v3_2_lite_res = "outputs/checkpoints/acd_mmkt_v3_2_fold0_validation/eedi/v3_2_lite/result.json"
                if os.path.exists(v3_2_lite_res):
                    with open(v3_2_lite_res, "r", encoding="utf-8") as lf:
                        lr_data = json.load(lf)
                    ref_lg1 = float(lr_data.get("extra", {}).get("long_gap_1d", ref_lg1))
                    ref_lg7 = float(lr_data.get("extra", {}).get("long_gap_7d", ref_lg7))

                manifest = evaluate_phase2a_gates(
                    exp_records=exp_records,
                    ref_auc=ref_lite_auc,
                    ref_ece=ref_lite_ece,
                    ref_long_gap_1d=ref_lg1,
                    ref_long_gap_7d=ref_lg7,
                )
                with open(os.path.join(report_dir, "phase2_candidate_manifest.json"), "w", encoding="utf-8") as mf:
                    json.dump(manifest, mf, indent=2)
                master["phase2_candidate_manifest"] = manifest

                md_lines.append("### Cổng Sàng lọc Phase 2a & Cấu hình Đề xuất `ACD-MMKTv3.2+`")
                for eid, gd in manifest["gate_details"].items():
                    status = "PASS" if gd["passed_all_gates"] else "FAIL"
                    md_lines.append(
                        f"- `{eid}` (`{gd['family']}`): **[{status}]** AUC=`{gd['auc']:.4f}` "
                        f"(`Δ={gd['delta_auc_vs_v3_2_lite']:+.4f}`), ECE=`{gd['ece']:.4f}`"
                    )
                md_lines.append("")
                md_lines.append(f"- **Family Winners:** `{manifest['selected_family_winners']}`")
                md_lines.append("")

        if ds == "xes3g5m":
            md_lines.append("### Lát cắt MCQ vs Điền khuyết (XES3G5M Phase 3)")
            for eid, rec in sorted(exp_records.items()):
                sm = rec.get("slice_metrics", {})
                if "is_mcq" in sm or "fill_blank" in sm:
                    md_lines.append(
                        f"- `{eid}`: `is_mcq` = `{sm.get('is_mcq', float('nan')):.4f}` | "
                        f"`fill_blank` = `{sm.get('fill_blank', float('nan')):.4f}` | "
                        f"`time_share` = `{rec.get('c10_decay_shares', {}).get('time_share_pct', 0.0):.2f}%`"
                    )
            md_lines.append("")

        if comparisons:
            md_lines.append(f"### Đối chiếu Ghép cặp Thống kê (`{ds.upper()}`)")
            for rkey, rows in comparisons.items():
                for cid, c in sorted(rows.items()):
                    md_lines.append(
                        f"- `{cid}` vs `{rkey}`: `ΔAUC={c['delta_auc']:+.4f}` "
                        f"[{c['ci95_low']:+.4f}, {c['ci95_high']:+.4f}], "
                        f"$p_{{\\text{{boot, H}}}}={c['p_boot_holm']:.3e}$, $p_{{\\text{{DeLong, H}}}}={c['p_delong_holm']:.3e}$"
                    )
            md_lines.append("")

    md_path = os.path.join(report_dir, "acd_mmkt_v3_2_plus_phases1_3_results.md")
    json_path = os.path.join(report_dir, "acd_mmkt_v3_2_plus_phases1_3_results.json")
    with open(md_path, "w", encoding="utf-8") as f:
        f.write("\n".join(md_lines) + "\n")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(master, f, indent=2)
    print(f"Synthesized Phase 1-3 Optimization Report -> {md_path}", flush=True)


# ---------------------------------------------------------------------------
# CLI Entry Point
# ---------------------------------------------------------------------------

def resolve_phase_schedule(
    phase_arg: str,
    dataset_arg: Optional[str],
    exp_ids_arg: Optional[str],
    candidate_config_path: Optional[str],
) -> List[Tuple[str, OptExpSpec]]:
    """Build ordered (dataset_key, OptExpSpec) execution list for Phases 1, 2a, 2b, 3."""
    locked_cfg = load_locked_candidate_config(candidate_config_path)
    all_specs: List[OptExpSpec] = []
    if phase_arg in ("1", "all"):
        all_specs.extend(build_phase1_specs())
    if phase_arg in ("2a", "all"):
        all_specs.extend(build_phase2a_specs())
    if phase_arg in ("2b", "all"):
        all_specs.extend(build_phase2b_specs(locked_cfg))
    if phase_arg in ("3", "all"):
        all_specs.extend(build_phase3_specs(locked_cfg))

    explicit_ids = [e.strip() for e in exp_ids_arg.split(",") if e.strip()] if exp_ids_arg else None
    if explicit_ids is not None:
        known = {s.exp_id for s in all_specs}
        for eid in explicit_ids:
            if eid not in known:
                raise ValueError(f"Unknown or out-of-phase exp_id '{eid}'. Available for phase={phase_arg}: {sorted(known)}")

    if dataset_arg == "both":
        allowed_ds = ("eedi", "xes3g5m")
    elif dataset_arg in ("eedi", "xes3g5m"):
        allowed_ds = (dataset_arg,)
    else:
        allowed_ds = ("eedi", "xes3g5m")

    scheduled: List[Tuple[str, OptExpSpec]] = []
    for spec in all_specs:
        if explicit_ids is not None and spec.exp_id not in explicit_ids:
            continue
        for ds in spec.datasets:
            if ds in allowed_ds:
                scheduled.append((ds, spec))
    return scheduled


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fold-0 Colab Orchestrator for ACD-MMKTv3.2+ Optimization (Phases 1-3).")
    parser.add_argument("--phase", type=str, choices=["1", "2a", "2b", "3", "all"], default="1")
    parser.add_argument("--dataset", type=str, choices=["eedi", "xes3g5m", "both"], default=None)
    parser.add_argument("--exp-ids", type=str, default=None, help="Optional comma-separated experiment IDs")
    parser.add_argument("--candidate-config", type=str, default=None, help="Path to v3_2_plus_locked_config.json")
    parser.add_argument("--profile", type=str, default="colab_t4", help="Hardware profile from train YAML")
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
    logger = get_logger("colab_v3_2_plus_opt")

    scheduled = resolve_phase_schedule(
        phase_arg=args.phase,
        dataset_arg=args.dataset,
        exp_ids_arg=args.exp_ids,
        candidate_config_path=args.candidate_config,
    )

    if args.dry_run:
        print(f"=== DRY RUN: Phase={args.phase}, Profile={args.profile}, Scheduled={len(scheduled)} runs ===")
        for idx, (ds, sp) in enumerate(scheduled, 1):
            print(f"  {idx:2d}. [{ds.upper():7s} | Phase {sp.phase:2s} | {sp.family:14s}] {sp.exp_id:34s} | {sp.title}")
        return

    if not args.synthesize_only:
        for idx, (ds, sp) in enumerate(scheduled, 1):
            logger.info(f"[{idx}/{len(scheduled)}] Running {ds.upper()} / {sp.exp_id} (Phase {sp.phase})...")
            execute_optimization_experiment(
                spec=sp,
                dataset_key=ds,
                profile_cfg=prof_cfg,
                stage1_epochs_override=args.stage1_epochs,
                stage2_epochs_override=args.stage2_epochs,
                seed_override=args.seed,
                out_root=args.out_root,
                force=args.force,
                drive_backup_dir=args.drive_backup_dir,
                logger=logger,
            )

    synthesize_optimization_reports(out_root=args.out_root, report_dir=args.report_dir)
    if args.drive_backup_dir:
        os.makedirs(args.drive_backup_dir, exist_ok=True)
        for fname in (
            "acd_mmkt_v3_2_plus_phases1_3_results.md",
            "acd_mmkt_v3_2_plus_phases1_3_results.json",
            "phase2_candidate_manifest.json",
            "v3_2_plus_locked_config.json",
        ):
            src_p = os.path.join(args.report_dir, fname)
            if os.path.exists(src_p):
                shutil.copy2(src_p, os.path.join(args.drive_backup_dir, fname))


if __name__ == "__main__":
    main()
