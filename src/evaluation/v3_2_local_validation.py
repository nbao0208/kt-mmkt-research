"""
Local Post-Hoc Validation Suite for ACD-MMKTv3.2 (with 3-Version Parity vs v3.0 & v3.1).

Executes all non-training diagnostic, statistical, psychometric, faithfulness, linear-probe,
Ebbinghaus decay, adversarial attention, and Tier-3 plausibility audits on pre-trained Fold-0
checkpoints for Eedi and XES3G5M without retraining any neural networks:

1. run_paired_stats_and_slices_v3_2:
   - Full binary/calibration metrics + all targeted slices.
   - Student-Clustered Paired Bootstrap (2,000 replicates) + DeLong + Holm-Bonferroni across:
     * v3.2 validation variants vs v3_2_pairwise_gcn (filling Colab comparison gaps)
     * v3.2 variants vs ref_v3_full
     * v3.2 variants vs v3_1_pairwise_gcn / v3_1_standard / v3_1_no_vpost
     * Stage 2 vs Stage 1 directly
     * Clean Cold-Start 15% Unseen slice (v3_2_cold_start vs v3_1_cold_start)
   - Also attaches preserved Colab comparisons vs sota_akt_early_fusion / c10 / repaired_full.

2. run_eraser_faithfulness_pairwise:
   - ERASER Comprehensiveness / Sufficiency AOPC for Tier-3 text_q, Tier-3 text_s,
     Tier-3 spatial_cross (+ letterbox leakage), and Tier-4 history_ret adapted accurately
     for PairwiseMonotonicRetriever (separate x_query / x_key, per-head Ebbinghaus penalties,
     eta_first, eta_batch).

3. run_deep_psychometric_and_gradient_audit:
   - Frequency-stratified Tier-2 content preservation (rho_content, Delta_stem/sol),
     3 definitions of sign contradiction (raw, material > 0.05, total sign flip),
     cross-branch collinearity, CTT-vs-2PL scale bias across discrimination strata,
     and Stage-1 empirical gradient ratio |d(0.10 L_D^(CTT-IW))/d(tilde_mu)| / |d(L_BCE)/d(tilde_mu)|.

4. run_c4_stress_and_c7_visual_audit:
   - C4 cognitive gate stats, Eedi domain separation (Cliff's delta), and fixed Drop0->50->100
     missing-image stress test.
   - C7 signed visual load polarity, empirical student error rate split (scaffold vs overload),
     and Partial Spearman correlations controlling for resid_IRT against 224x224 pixel proxies.

5. run_c8_c9_c10_c12_diagnostics:
   - C8 No-GS |cos(d_q, c_C)| and 5-fold StratifiedKFold LogisticRegression Leaf-KC/Domain probes.
   - C9 representation geometry (mean pairwise cosine & Stable Rank of V, tilde_x, tilde_x_query).
   - C10 Pairwise Ebbinghaus learned decay rates and empirical causal distance shares
     (step_share%, time_share%, kc_share%).
   - C12 Wiegreffe & Pinter Adversarial Attention Audit adapted for PairwiseMonotonicRetriever.

6. run_tier3_plausibility_recovery_audit:
   - Full-bank Tier-3 text attribution taxonomy & effective token ratio, plus Tier-3 visual
     cross-attention concentration, token-conditioning JSD, pixel ink/edge alignment, and
     blank-whitespace top-1 rate compared against v3.0 & v3.1 from item_level_audit.json.
"""

import gc
import json
import math
import os
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import scipy.stats as stats
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedKFold

from scripts.analysis.audit_item_evidence import (
    SPECIAL_TOKENS,
    _jsd_matrix_mean,
    _partial_spearman,
    audit_text_attribution,
    compute_patch_visual_stats,
)
from src.data.dataset_router import (
    get_dataloaders_for_dataset,
    load_static_item_bank_for_dataset,
)
from src.evaluation.eedi_test_context import evaluate_task3_expert_pairs
from src.evaluation.benchmark_statistics import (
    StudentClusterBootstrap,
    compute_binary_metrics,
    delong_pairwise_tests,
    holm_bonferroni,
    student_macro_auc,
)
from src.evaluation.local_validation_suite import (
    build_aligned_test_context,
    cliffs_delta,
    load_trained_acd_v3,
    safe_pearson,
    safe_spearman,
)
from src.models.mmkt.acd_mmkt_v3_1 import ACDMMKTv3_1
from src.models.mmkt.acd_mmkt_v3_2 import ACDMMKTv3_2
from src.models.modules.pairwise_monotonic_retriever import PairwiseMonotonicRetriever
from src.training.losses import ACDMMKTv3_2Loss
from visualization.config import DATASET_CONFIGS
from visualization.question_store import EediQuestionStore, XES3G5MQuestionStore


_LOG1P_1E7 = math.log1p(1e7)


def _get_dataset_paths(dataset_key: str) -> Dict[str, str]:
    """Return canonical processed data directory and display name for a dataset."""
    if dataset_key == "eedi":
        return {"data_dir": "data/processed/Eedi", "display_name": "Eedi"}
    if dataset_key == "xes3g5m":
        return {"data_dir": "data/processed/XES3G5M", "display_name": "XES3G5M"}
    raise ValueError(f"Unsupported dataset_key '{dataset_key}'.")


def _model_checkpoint_catalog(
    dataset_key: str,
    opt_dir: Optional[str] = None,
    opt_exp_ids: Optional[List[str]] = None,
) -> Dict[str, Dict[str, str]]:
    """
    Return exact local Fold-0 checkpoint and prediction file locations for v3.0, v3.1, v3.2,
    and optional v3.2+ optimization checkpoints under opt_dir.
    """
    v3_2_main = f"outputs/checkpoints/acd_mmkt_v3_2_fold0/{dataset_key}/v3_2_pairwise_gcn"
    v3_2_val = f"outputs/checkpoints/acd_mmkt_v3_2_fold0_validation/{dataset_key}"
    v3_1_dir = f"outputs/checkpoints/acd_mmkt_v3_1_fold0/{dataset_key}"
    v3_0_dir = f"outputs/checkpoints/acd_mmkt_v3/{dataset_key}/acd_mmkt_v3_full_5fold/acd_mmkt_v3_fold0"

    cat: Dict[str, Dict[str, str]] = {
        "ref_v3_full": {
            "version": "v3_0",
            "dir": v3_0_dir,
            "ckpt": os.path.join(v3_0_dir, "best_model.pt"),
            "pred": os.path.join(v3_0_dir, "test_predictions.npy"),
        },
        "v3_1_pairwise_gcn": {
            "version": "v3_1",
            "dir": os.path.join(v3_1_dir, "v3_1_pairwise_gcn"),
            "ckpt": os.path.join(v3_1_dir, "v3_1_pairwise_gcn", "best_model.pt"),
            "pred": os.path.join(v3_1_dir, "v3_1_pairwise_gcn", "test_predictions.npy"),
        },
        "v3_1_standard": {
            "version": "v3_1",
            "dir": os.path.join(v3_1_dir, "v3_1_standard"),
            "ckpt": os.path.join(v3_1_dir, "v3_1_standard", "best_model.pt"),
            "pred": os.path.join(v3_1_dir, "v3_1_standard", "test_predictions.npy"),
        },
        "v3_2_pairwise_gcn": {
            "version": "v3_2",
            "dir": v3_2_main,
            "ckpt": os.path.join(v3_2_main, "best_model.pt"),
            "stage1_ckpt": os.path.join(v3_2_main, "best_stage1_model.pt"),
            "pred": os.path.join(v3_2_main, "test_predictions.npy"),
            "stage1_pred": os.path.join(v3_2_main, "stage1_test_predictions.npy"),
        },
        "v3_2_zero_layer": {
            "version": "v3_2",
            "dir": os.path.join(v3_2_val, "v3_2_zero_layer"),
            "ckpt": os.path.join(v3_2_val, "v3_2_zero_layer", "best_model.pt"),
            "stage1_ckpt": os.path.join(v3_2_val, "v3_2_zero_layer", "best_stage1_model.pt"),
            "pred": os.path.join(v3_2_val, "v3_2_zero_layer", "test_predictions.npy"),
            "stage1_pred": os.path.join(v3_2_val, "v3_2_zero_layer", "stage1_test_predictions.npy"),
        },
        "v3_2_lite": {
            "version": "v3_2",
            "dir": os.path.join(v3_2_val, "v3_2_lite"),
            "ckpt": os.path.join(v3_2_val, "v3_2_lite", "best_model.pt"),
            "stage1_ckpt": os.path.join(v3_2_val, "v3_2_lite", "best_stage1_model.pt"),
            "pred": os.path.join(v3_2_val, "v3_2_lite", "test_predictions.npy"),
            "stage1_pred": os.path.join(v3_2_val, "v3_2_lite", "stage1_test_predictions.npy"),
        },
        "v3_2_ablation_single_stage_ctt": {
            "version": "v3_2",
            "dir": os.path.join(v3_2_val, "v3_2_ablation_single_stage_ctt"),
            "ckpt": os.path.join(v3_2_val, "v3_2_ablation_single_stage_ctt", "best_model.pt"),
            "pred": os.path.join(v3_2_val, "v3_2_ablation_single_stage_ctt", "test_predictions.npy"),
        },
        "v3_2_ablation_stage2_freeze_sub1": {
            "version": "v3_2",
            "dir": os.path.join(v3_2_val, "v3_2_ablation_stage2_freeze_sub1"),
            "ckpt": os.path.join(v3_2_val, "v3_2_ablation_stage2_freeze_sub1", "best_model.pt"),
            "stage1_ckpt": os.path.join(v3_2_val, "v3_2_ablation_stage2_freeze_sub1", "best_stage1_model.pt"),
            "pred": os.path.join(v3_2_val, "v3_2_ablation_stage2_freeze_sub1", "test_predictions.npy"),
            "stage1_pred": os.path.join(v3_2_val, "v3_2_ablation_stage2_freeze_sub1", "stage1_test_predictions.npy"),
        },
        "v3_2_ablation_stage2_eps_tuned": {
            "version": "v3_2",
            "dir": os.path.join(v3_2_val, "v3_2_ablation_stage2_eps_tuned"),
            "ckpt": os.path.join(v3_2_val, "v3_2_ablation_stage2_eps_tuned", "best_model.pt"),
            "stage1_ckpt": os.path.join(v3_2_val, "v3_2_ablation_stage2_eps_tuned", "best_stage1_model.pt"),
            "pred": os.path.join(v3_2_val, "v3_2_ablation_stage2_eps_tuned", "test_predictions.npy"),
            "stage1_pred": os.path.join(v3_2_val, "v3_2_ablation_stage2_eps_tuned", "stage1_test_predictions.npy"),
        },
        "v3_2_ablation_no_ctt_stage1": {
            "version": "v3_2",
            "dir": os.path.join(v3_2_val, "v3_2_ablation_no_ctt_stage1"),
            "ckpt": os.path.join(v3_2_val, "v3_2_ablation_no_ctt_stage1", "best_model.pt"),
            "stage1_ckpt": os.path.join(v3_2_val, "v3_2_ablation_no_ctt_stage1", "best_stage1_model.pt"),
            "pred": os.path.join(v3_2_val, "v3_2_ablation_no_ctt_stage1", "test_predictions.npy"),
            "stage1_pred": os.path.join(v3_2_val, "v3_2_ablation_no_ctt_stage1", "stage1_test_predictions.npy"),
        },
        "v3_2_cold_start": {
            "version": "v3_2",
            "dir": os.path.join(v3_2_val, "v3_2_cold_start"),
            "ckpt": os.path.join(v3_2_val, "v3_2_cold_start", "best_model.pt"),
            "pred": os.path.join(v3_2_val, "v3_2_cold_start", "test_predictions.npy"),
            "result": os.path.join(v3_2_val, "v3_2_cold_start", "result.json"),
        },
        "v3_1_cold_start": {
            "version": "v3_1",
            "dir": os.path.join(v3_2_val, "v3_1_cold_start"),
            "ckpt": os.path.join(v3_2_val, "v3_1_cold_start", "best_model.pt"),
            "pred": os.path.join(v3_2_val, "v3_1_cold_start", "test_predictions.npy"),
            "result": os.path.join(v3_2_val, "v3_1_cold_start", "result.json"),
        },
    }

    if dataset_key == "eedi":
        cat["v3_1_no_vpost"] = {
            "version": "v3_1",
            "dir": os.path.join(v3_1_dir, "v3_1_no_vpost"),
            "ckpt": os.path.join(v3_1_dir, "v3_1_no_vpost", "best_model.pt"),
            "pred": os.path.join(v3_1_dir, "v3_1_no_vpost", "test_predictions.npy"),
        }
        cat["v3_2_with_vpost"] = {
            "version": "v3_2",
            "dir": os.path.join(v3_2_val, "v3_2_with_vpost"),
            "ckpt": os.path.join(v3_2_val, "v3_2_with_vpost", "best_model.pt"),
            "stage1_ckpt": os.path.join(v3_2_val, "v3_2_with_vpost", "best_stage1_model.pt"),
            "pred": os.path.join(v3_2_val, "v3_2_with_vpost", "test_predictions.npy"),
            "stage1_pred": os.path.join(v3_2_val, "v3_2_with_vpost", "stage1_test_predictions.npy"),
        }
        cat["v3_2_cold_start_with_vpost"] = {
            "version": "v3_2",
            "dir": os.path.join(v3_2_val, "v3_2_cold_start_with_vpost"),
            "ckpt": os.path.join(v3_2_val, "v3_2_cold_start_with_vpost", "best_model.pt"),
            "pred": os.path.join(v3_2_val, "v3_2_cold_start_with_vpost", "test_predictions.npy"),
            "result": os.path.join(v3_2_val, "v3_2_cold_start_with_vpost", "result.json"),
        }
    if opt_dir:
        allowed_opt = set(opt_exp_ids) if opt_exp_ids is not None else None
        ds_opt = os.path.join(opt_dir, dataset_key)
        if os.path.isdir(ds_opt):
            for exp_name in sorted(os.listdir(ds_opt)):
                if allowed_opt is not None and exp_name not in allowed_opt:
                    continue
                edir = os.path.join(ds_opt, exp_name)
                if not os.path.isdir(edir):
                    continue
                ckpt_p = os.path.join(edir, "best_model.pt")
                pred_p = os.path.join(edir, "test_predictions.npy")
                if os.path.exists(ckpt_p) and os.path.exists(pred_p):
                    ckpt_meta = torch.load(ckpt_p, map_location="cpu", weights_only=False)
                    if "model_cfg" in ckpt_meta and ckpt_meta.get("model_version", "acd_mmkt_v3_2") == "acd_mmkt_v3_2":
                        cat[exp_name] = {
                            "version": "v3_2",
                            "dir": edir,
                            "ckpt": ckpt_p,
                            "stage1_ckpt": os.path.join(edir, "best_stage1_model.pt"),
                            "pred": pred_p,
                            "stage1_pred": os.path.join(edir, "stage1_test_predictions.npy"),
                        }
    return cat


def load_trained_acd_v3_x(
    ckpt_path: str,
    version: str,
    static_item_bank: Dict[str, Any],
    device: torch.device,
) -> Tuple[nn.Module, Dict[str, Any]]:
    """
    Instantiate ACDMMKTv3_2, ACDMMKTv3_1, or ACDMMKTv3 from checkpoint metadata
    and strictly restore trained weights (including Stage-2 persistent buffers).
    """
    if version == "v3_0":
        return load_trained_acd_v3(ckpt_path, static_item_bank, device)

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    mcfg = dict(ckpt.get("model_cfg", {}))
    cls = ACDMMKTv3_2 if version == "v3_2" else ACDMMKTv3_1
    extra_kwargs: Dict[str, Any] = {}
    if version == "v3_2":
        extra_kwargs = {
            "use_multimodal": bool(mcfg.get("use_multimodal", True)),
            "use_3pl_guessing": bool(mcfg.get("use_3pl_guessing", False)),
            "max_guess": float(mcfg.get("max_guess", 0.25)),
            "is_mcq_ctx_idx": int(mcfg.get("is_mcq_ctx_idx", 0)),
            "kc_aware_decay": bool(mcfg.get("kc_aware_decay", False)),
            "split_batch_signal": bool(mcfg.get("split_batch_signal", False)),
        }
    model = cls(
        static_item_bank=static_item_bank,
        d_raw_txt=int(mcfg.get("d_raw_txt", 768)),
        d_raw_img=int(mcfg.get("d_raw_img", 768)),
        d_model=int(mcfg.get("d_model", 128)),
        num_heads=int(mcfg.get("num_heads", 4)),
        max_seq_len=int(mcfg.get("max_seq_len", 200)),
        dropout=float(mcfg.get("dropout", 0.15)),
        p_drop=float(mcfg.get("p_drop", 0.15)),
        concept_mode=str(mcfg.get("concept_mode", "pairwise_gcn" if version == "v3_2" else "zero_layer_semantic")),
        gcn_layers=int(mcfg.get("gcn_layers", 1)),
        gamma_vis=float(mcfg.get("gamma_vis", 1.5)),
        delta_a=float(mcfg.get("delta_a", 0.1)),
        use_solution=bool(mcfg.get("use_solution", True)),
        use_visual=bool(mcfg.get("use_visual", True)),
        use_exercise_attn=bool(mcfg.get("use_exercise_attn", True)),
        use_lltm_r_residual=bool(mcfg.get("use_lltm_r_residual", True)),
        post_diag_mode=str(mcfg.get("post_diag_mode", "none")),
        **extra_kwargs,
    )
    model.load_state_dict(ckpt["model_state_dict"], strict=True)
    model.to(device)
    model.eval()
    return model, ckpt


def _extract_batch_temporal_and_vpost(
    model: nn.Module,
    strided: Dict[str, torch.Tensor],
    idx: np.ndarray,
    device: torch.device,
) -> Dict[str, Optional[torch.Tensor]]:
    """Extract aligned temporal decay tensors and causal post-diagnostic history vectors."""
    if "norm_delta_t_lag" in strided:
        lag_b = strided["norm_delta_t_lag"][idx].to(device)
    else:
        lag_b = torch.clamp(strided["delta_t_lag"][idx], 0.0, 1.0).to(device)

    if "norm_delta_t_kc" in strided:
        kc_b = strided["norm_delta_t_kc"][idx].to(device)
    else:
        dk = strided["delta_t_kc"][idx]
        kc_b = torch.where(dk >= 0, torch.clamp(dk / 16.118, 0.0, 1.0), torch.zeros_like(dk)).to(device)

    if "kc_first_flag" in strided:
        kc_first = strided["kc_first_flag"][idx].to(device)
    elif "delta_t_kc" in strided:
        kc_first = (strided["delta_t_kc"][idx] < 0).float().to(device)
    else:
        kc_first = None

    batch_flag = strided["batch_flag"][idx].to(device) if "batch_flag" in strided else None

    v_post = None
    if getattr(model, "post_diag_mode", "none") == "diagnostic" and "post_diag_vec" in strided:
        pv = strided["post_diag_vec"]
        v_post = (pv[0, idx] if pv.ndim == 4 else pv[idx]).to(device, dtype=torch.float32)

    quiz_id_seq = strided["quiz_id_seq"][idx].to(device) if "quiz_id_seq" in strided else None

    return {
        "lag_b": lag_b,
        "kc_b": kc_b,
        "kc_first_flag": kc_first,
        "batch_flag": batch_flag,
        "v_post": v_post,
        "quiz_id_seq": quiz_id_seq,
    }


def _recompute_pairwise_sub3_scores(
    sub3: PairwiseMonotonicRetriever,
    x_seq: torch.Tensor,
    x_query_seq: torch.Tensor,
    lag_b: Optional[torch.Tensor],
    kc_b: Optional[torch.Tensor],
    kc_first_flag: Optional[torch.Tensor],
    batch_flag: Optional[torch.Tensor],
    leaf_kcs: Optional[torch.Tensor] = None,
    leaf_kc_mask: Optional[torch.Tensor] = None,
    quiz_id_seq: Optional[torch.Tensor] = None,
) -> Dict[str, torch.Tensor]:
    """
    Reproduce exact pre-mask retrieval logits and pairwise Ebbinghaus distance components
    of PairwiseMonotonicRetriever so Tier-4 ERASER re-masking and C10 share audits match
    the trained model bit-for-bit up to floating point precision.
    """
    B, L, _ = x_seq.shape
    device = x_seq.device

    if sub3.use_exercise_attn and sub3.exercise_causal_attn is not None and sub3.norm_exercise is not None:
        causal_mask_ex = torch.triu(torch.ones(L, L, device=device, dtype=torch.bool), diagonal=1)
        ex_k_out = sub3._run_causal_attn(sub3.exercise_causal_attn, x_seq, causal_mask_ex)
        tilde_x = sub3.norm_exercise(x_seq + sub3.dropout(ex_k_out))
        ex_q_out = sub3._run_causal_attn(sub3.exercise_causal_attn, x_query_seq, causal_mask_ex)
        tilde_x_query = sub3.norm_exercise(x_query_seq + sub3.dropout(ex_q_out))
    else:
        tilde_x = x_seq
        tilde_x_query = x_query_seq

    Q = sub3.W_Q_ret(tilde_x_query).view(B, L, sub3.num_heads, sub3.head_dim).transpose(1, 2)
    K = sub3.W_K_ret(tilde_x).view(B, L, sub3.num_heads, sub3.head_dim).transpose(1, 2)
    scores_content = torch.matmul(Q, K.transpose(-2, -1)) / (sub3.head_dim ** 0.5)

    step_indices = torch.arange(L, device=device)
    theta_time = F.softplus(sub3.omega_time).view(1, sub3.num_heads, 1, 1)
    theta_kc = F.softplus(sub3.omega_kc).view(1, sub3.num_heads, 1, 1)

    if getattr(sub3, "kc_aware_decay", False) and sub3.omega_same is not None and sub3.omega_other is not None:
        n_same_kc, n_other_kc = sub3.compute_kc_intervening_counts(leaf_kcs, leaf_kc_mask)
        theta_same = F.softplus(sub3.omega_same).view(1, sub3.num_heads, 1, 1)
        theta_other = F.softplus(sub3.omega_other).view(1, sub3.num_heads, 1, 1)
        same_step_pen = theta_same * n_same_kc.unsqueeze(1).expand(B, sub3.num_heads, L, L)
        other_step_pen = theta_other * n_other_kc.unsqueeze(1).expand(B, sub3.num_heads, L, L)
        step_pen = same_step_pen + other_step_pen
    else:
        pos_dist = torch.clamp(step_indices.unsqueeze(1) - step_indices.unsqueeze(0), min=0).float()
        theta_step = F.softplus(sub3.omega_step).view(1, sub3.num_heads, 1, 1)
        step_pen = theta_step * pos_dist.unsqueeze(0).unsqueeze(0).expand(B, sub3.num_heads, L, L)
        same_step_pen = step_pen
        other_step_pen = torch.zeros_like(step_pen)

    time_pen = torch.zeros_like(step_pen)
    kc_pen = torch.zeros_like(step_pen)

    if lag_b is not None:
        dt_sec = torch.expm1(torch.clamp(lag_b.float(), 0.0, 1.0) * _LOG1P_1E7)
        t_cum = torch.cumsum(dt_sec, dim=-1)
        pw_dt = torch.clamp(t_cum.unsqueeze(-1) - t_cum.unsqueeze(-2), min=0.0)
        pw_norm = (torch.log1p(pw_dt) / _LOG1P_1E7).unsqueeze(1)
        time_pen = theta_time * pw_norm.expand(B, sub3.num_heads, L, L)

    if kc_b is not None:
        kc_pen = theta_kc * kc_b.float().unsqueeze(1).unsqueeze(2).expand(B, sub3.num_heads, L, L)

    extra_bias = torch.zeros_like(scores_content)
    if kc_first_flag is not None:
        extra_bias = extra_bias + sub3.eta_first.view(1, sub3.num_heads, 1, 1) * kc_first_flag.float().unsqueeze(1).unsqueeze(2)
    if getattr(sub3, "split_batch_signal", False) and sub3.eta_zero_dt is not None and sub3.eta_same_quiz is not None:
        if lag_b is not None:
            is_zero_dt = (lag_b.float() <= 1e-8).float()
            is_zero_dt[:, 0] = 0.0
            extra_bias = extra_bias + sub3.eta_zero_dt.view(1, sub3.num_heads, 1, 1) * is_zero_dt.unsqueeze(1).unsqueeze(2)
        if quiz_id_seq is not None:
            valid_q = quiz_id_seq >= 0
            same_quiz_pair = (
                (quiz_id_seq.unsqueeze(2) == quiz_id_seq.unsqueeze(1))
                & valid_q.unsqueeze(2)
                & valid_q.unsqueeze(1)
            ).float()
            extra_bias = extra_bias + sub3.eta_same_quiz.view(1, sub3.num_heads, 1, 1) * same_quiz_pair.unsqueeze(1)
    elif batch_flag is not None and sub3.eta_batch is not None:
        extra_bias = extra_bias + sub3.eta_batch.view(1, sub3.num_heads, 1, 1) * batch_flag.float().unsqueeze(1).unsqueeze(2)

    raw_scores = scores_content - (step_pen + time_pen + kc_pen) + extra_bias
    return {
        "raw_scores": raw_scores,
        "tilde_x": tilde_x,
        "tilde_x_query": tilde_x_query,
        "step_pen": step_pen,
        "same_step_pen": same_step_pen,
        "other_step_pen": other_step_pen,
        "time_pen": time_pen,
        "kc_pen": kc_pen,
    }


def _run_pairwise_subarray_tests(
    pred_map: Dict[str, np.ndarray],
    point_map: Dict[str, Dict[str, float]],
    targets: np.ndarray,
    student_idx: np.ndarray,
    ref_keys: List[str],
    candidate_keys: List[str],
    n_bootstrap: int = 2000,
    seed: int = 2026,
) -> Dict[str, Dict[str, Any]]:
    """Run Student-Clustered Paired Bootstrap, DeLong, and Holm-Bonferroni per reference."""
    boot = StudentClusterBootstrap(pred_map, targets, student_idx, num_replicates=n_bootstrap, seed=seed)
    reps = boot.run()
    bsum = boot.summarize(reps, point_map, alpha=0.05)
    dl = delong_pairwise_tests(pred_map, targets)

    comparisons: Dict[str, Dict[str, Any]] = {}
    for ref_key in ref_keys:
        if ref_key not in pred_map:
            continue
        p_boot_raw, p_dl_raw = {}, {}
        comp_rows: Dict[str, Any] = {}
        for exp_id in candidate_keys:
            if exp_id == ref_key or exp_id not in pred_map:
                continue
            pk_fwd = f"{ref_key}__vs__{exp_id}"
            pk_rev = f"{exp_id}__vs__{ref_key}"
            if pk_fwd in bsum["pairwise"] and pk_fwd in dl:
                row = bsum["pairwise"][pk_fwd]
                d_row = dl[pk_fwd]
                ci_low = float(-row["delta_auc_ci_high"])
                ci_high = float(-row["delta_auc_ci_low"])
            elif pk_rev in bsum["pairwise"] and pk_rev in dl:
                row = bsum["pairwise"][pk_rev]
                d_row = dl[pk_rev]
                ci_low = float(row["delta_auc_ci_low"])
                ci_high = float(row["delta_auc_ci_high"])
            else:
                continue
            p_boot_raw[exp_id] = float(row["p_value_auc"])
            p_dl_raw[exp_id] = float(d_row["p_value"])
            comp_rows[exp_id] = {
                "delta_auc": float(point_map[exp_id]["auc"] - point_map[ref_key]["auc"]),
                "ci95_low": ci_low,
                "ci95_high": ci_high,
                "p_boot": float(row["p_value_auc"]),
                "p_delong": float(d_row["p_value"]),
            }
        hb_b = holm_bonferroni(p_boot_raw) if p_boot_raw else {}
        hb_d = holm_bonferroni(p_dl_raw) if p_dl_raw else {}
        for exp_id in comp_rows:
            comp_rows[exp_id]["p_boot_holm"] = float(hb_b[exp_id])
            comp_rows[exp_id]["p_delong_holm"] = float(hb_d[exp_id])
        comparisons[ref_key] = comp_rows
    return comparisons


# ---------------------------------------------------------------------------
# Module 1: Complete Paired Statistical Comparisons & Extended Slices
# ---------------------------------------------------------------------------

def run_paired_stats_and_slices_v3_2(
    dataset_key: str,
    static_item_bank: Dict[str, Any],
    ctx: Dict[str, Any],
    n_bootstrap: int = 2000,
    opt_dir: Optional[str] = None,
    opt_exp_ids: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """
    Compute full pointwise/calibration/slice metrics and complete Student-Clustered
    Paired Bootstrap + DeLong + Holm-Bonferroni tests across local v3.2, v3.1, and v3.0
    predictions, Stage 2 vs Stage 1 transitions, and the clean Cold-Start 15% Unseen slice.
    """
    targets = ctx["targets"]
    student_idx = ctx["student_index"]
    strata = ctx["strata"]
    catalog = _model_checkpoint_catalog(dataset_key, opt_dir=opt_dir, opt_exp_ids=opt_exp_ids)

    full_ids = [
        k for k in catalog
        if "cold_start" not in k and os.path.exists(catalog[k]["pred"])
    ]
    pred_map: Dict[str, np.ndarray] = {}
    point_map: Dict[str, Dict[str, float]] = {}
    slice_map: Dict[str, Dict[str, float]] = {}
    stage1_preds: Dict[str, np.ndarray] = {}

    for mkey in full_ids:
        preds = np.load(catalog[mkey]["pred"]).astype(np.float64).reshape(-1)
        assert len(preds) == len(targets), f"Length mismatch for {mkey}: {len(preds)} vs {len(targets)}"
        pred_map[mkey] = preds
        bm = compute_binary_metrics(preds, targets, num_ece_bins=15)
        bm["student_macro_auc"] = student_macro_auc(preds, targets, student_idx)["macro_auc"]
        point_map[mkey] = bm
        s_dict: Dict[str, float] = {}
        for sname, smask in strata.items():
            if sname == "overall" or int(np.sum(smask)) < 10:
                continue
            ym = targets[smask]
            if np.unique(ym).size < 2:
                continue
            s_dict[sname] = float(compute_binary_metrics(preds[smask], ym)["auc"])
        slice_map[mkey] = s_dict

        s1_path = catalog[mkey].get("stage1_pred")
        if s1_path and os.path.exists(s1_path):
            s1_p = np.load(s1_path).astype(np.float64).reshape(-1)
            if len(s1_p) == len(targets):
                stage1_preds[mkey] = s1_p

    v3_2_candidates = [k for k in full_ids if k.startswith("v3_2_") or k.startswith("exp")]
    ref_keys = [
        r for r in (
            "v3_2_pairwise_gcn",
            "ref_v3_full",
            "v3_1_pairwise_gcn",
            "v3_1_standard",
            "v3_1_no_vpost",
        )
        if r in pred_map
    ]
    comparisons = _run_pairwise_subarray_tests(
        pred_map=pred_map,
        point_map=point_map,
        targets=targets,
        student_idx=student_idx,
        ref_keys=ref_keys,
        candidate_keys=v3_2_candidates,
        n_bootstrap=n_bootstrap,
        seed=2026,
    )

    # Direct Stage 2 vs Stage 1 paired comparison (single joint bootstrap call)
    stage2_vs_stage1: Dict[str, Any] = {}
    if stage1_preds:
        s12_preds: Dict[str, np.ndarray] = {}
        s12_points: Dict[str, Dict[str, float]] = {}
        s1_metrics_cache: Dict[str, Dict[str, float]] = {}
        for mkey, s1_p in stage1_preds.items():
            s1_m = compute_binary_metrics(s1_p, targets, num_ece_bins=15)
            s1_m["student_macro_auc"] = student_macro_auc(s1_p, targets, student_idx)["macro_auc"]
            s1_metrics_cache[mkey] = s1_m
            s12_preds[f"{mkey}__s1"] = s1_p
            s12_preds[f"{mkey}__s2"] = pred_map[mkey]
            s12_points[f"{mkey}__s1"] = s1_m
            s12_points[f"{mkey}__s2"] = point_map[mkey]

        boot_s12 = StudentClusterBootstrap(s12_preds, targets, student_idx, num_replicates=n_bootstrap, seed=2026)
        bsum_s12 = boot_s12.summarize(boot_s12.run(), s12_points, alpha=0.05)
        dl_s12 = delong_pairwise_tests(s12_preds, targets)

        p_s12_boot, p_s12_dl = {}, {}
        for mkey in stage1_preds:
            pk = f"{mkey}__s1__vs__{mkey}__s2"
            row = bsum_s12["pairwise"][pk]
            d_row = dl_s12[pk]
            s1_m = s1_metrics_cache[mkey]
            p_s12_boot[mkey] = float(row["p_value_auc"])
            p_s12_dl[mkey] = float(d_row["p_value"])
            stage2_vs_stage1[mkey] = {
                "stage1_auc": float(s1_m["auc"]),
                "stage2_auc": float(point_map[mkey]["auc"]),
                "stage1_ece": float(s1_m["ece"]),
                "stage2_ece": float(point_map[mkey]["ece"]),
                "delta_auc_s2_minus_s1": float(point_map[mkey]["auc"] - s1_m["auc"]),
                "ci95_low": float(-row["delta_auc_ci_high"]),
                "ci95_high": float(-row["delta_auc_ci_low"]),
                "p_boot": float(row["p_value_auc"]),
                "p_delong": float(d_row["p_value"]),
            }
        hb_b = holm_bonferroni(p_s12_boot)
        hb_d = holm_bonferroni(p_s12_dl)
        for mkey in stage2_vs_stage1:
            stage2_vs_stage1[mkey]["p_boot_holm"] = float(hb_b[mkey])
            stage2_vs_stage1[mkey]["p_delong_holm"] = float(hb_d[mkey])

    # Cold-Start 15% Unseen-Question Paired Comparison
    num_questions = int(static_item_bank["modality_masks"].size(0))
    rng = np.random.default_rng(42)
    heldout_qs = rng.choice(num_questions, size=max(1, int(0.15 * num_questions)), replace=False)
    heldout_item_mask = np.zeros(num_questions, dtype=bool)
    heldout_item_mask[heldout_qs] = True
    unseen_eval_mask = heldout_item_mask[ctx["q_ids"]]

    cold_ids = [k for k in catalog if "cold_start" in k and os.path.exists(catalog[k]["pred"])]
    cold_results: Dict[str, Any] = {
        "num_questions": num_questions,
        "num_heldout_questions": int(heldout_item_mask.sum()),
        "unseen_eval_count": int(unseen_eval_mask.sum()),
        "seen_eval_count": int((~unseen_eval_mask).sum()),
        "models": {},
        "unseen_pairwise": {},
        "overall_pairwise": {},
    }
    cold_pred_map: Dict[str, np.ndarray] = {}
    cold_point_overall: Dict[str, Dict[str, float]] = {}
    cold_point_unseen: Dict[str, Dict[str, float]] = {}
    cold_unseen_pred_map: Dict[str, np.ndarray] = {}
    unseen_targets = targets[unseen_eval_mask]
    _, unseen_student_idx = np.unique(student_idx[unseen_eval_mask], return_inverse=True)

    for cid in cold_ids:
        cp = np.load(catalog[cid]["pred"]).astype(np.float64).reshape(-1)
        cold_pred_map[cid] = cp
        cm_all = compute_binary_metrics(cp, targets, num_ece_bins=15)
        cm_all["student_macro_auc"] = student_macro_auc(cp, targets, student_idx)["macro_auc"]
        cm_unseen = compute_binary_metrics(cp[unseen_eval_mask], unseen_targets, num_ece_bins=15)
        cm_seen = compute_binary_metrics(cp[~unseen_eval_mask], targets[~unseen_eval_mask], num_ece_bins=15)

        # Verify against saved result.json when available
        res_path = catalog[cid].get("result")
        saved_unseen_cnt = None
        if res_path and os.path.exists(res_path):
            with open(res_path, "r", encoding="utf-8") as rf:
                saved_unseen_cnt = json.load(rf).get("extra", {}).get("cold_start_unseen_count")
        assert saved_unseen_cnt is None or int(saved_unseen_cnt) == int(unseen_eval_mask.sum()), (
            f"Cold-start unseen mask mismatch for {cid}: computed={int(unseen_eval_mask.sum())} vs saved={saved_unseen_cnt}"
        )

        cold_point_overall[cid] = cm_all
        cold_point_unseen[cid] = cm_unseen
        cold_unseen_pred_map[cid] = cp[unseen_eval_mask]
        cold_results["models"][cid] = {
            "overall": cm_all,
            "unseen": cm_unseen,
            "seen": cm_seen,
        }

    if "v3_1_cold_start" in cold_pred_map and len(cold_pred_map) >= 2:
        cold_cands = [k for k in cold_ids if k != "v3_1_cold_start"]
        cold_results["overall_pairwise"] = _run_pairwise_subarray_tests(
            pred_map=cold_pred_map,
            point_map=cold_point_overall,
            targets=targets,
            student_idx=student_idx,
            ref_keys=["v3_1_cold_start"],
            candidate_keys=cold_cands,
            n_bootstrap=n_bootstrap,
            seed=2026,
        ).get("v3_1_cold_start", {})
        cold_results["unseen_pairwise"] = _run_pairwise_subarray_tests(
            pred_map=cold_unseen_pred_map,
            point_map=cold_point_unseen,
            targets=unseen_targets,
            student_idx=unseen_student_idx,
            ref_keys=["v3_1_cold_start"],
            candidate_keys=cold_cands,
            n_bootstrap=n_bootstrap,
            seed=2026,
        ).get("v3_1_cold_start", {})

    # Preserve Colab pairwise comparisons vs SOTA AKT+EF / repaired_full / c10 where .npy files are Colab-only
    preserved_colab: Dict[str, Any] = {}
    for colab_json, tag in [
        ("outputs/reports/acd_mmkt_v3_2/acd_mmkt_v3_2_fold0_results.json", "main_fold0"),
        ("outputs/reports/acd_mmkt_v3_2/acd_mmkt_v3_2_colab_fold0_validation_results.json", "colab_validation"),
    ]:
        if os.path.exists(colab_json):
            with open(colab_json, "r", encoding="utf-8") as cf:
                c_data = json.load(cf).get(dataset_key, {})
            preserved_colab[tag] = {
                "ref_metrics": c_data.get("ref_metrics", {}),
                "comparisons": c_data.get("comparisons", {}),
            }

    return {
        "metrics": point_map,
        "slice_aucs": slice_map,
        "comparisons": comparisons,
        "stage2_vs_stage1": stage2_vs_stage1,
        "cold_start_15pct": cold_results,
        "preserved_colab_references": preserved_colab,
    }


# ---------------------------------------------------------------------------
# Module 2: ERASER Faithfulness Suite Adapted for PairwiseMonotonicRetriever
# ---------------------------------------------------------------------------

def run_eraser_faithfulness_pairwise(
    dataset_key: str,
    model: nn.Module,
    static_item_bank: Dict[str, Any],
    ctx: Dict[str, Any],
    mu_concept_prior: torch.Tensor,
    device: torch.device,
) -> Dict[str, Any]:
    """
    Run ERASER Comprehensiveness, Sufficiency, and AOPC checks for PairwiseMonotonicRetriever
    models (ACD-MMKTv3.1 / ACD-MMKTv3.2):
    - Tier 3 Text Attention (beta_txt_q, beta_txt_s)
    - Tier 3 Spatial Cross-Attention (A_cross_q) + Letterbox leakage check
    - Tier 4 Retrieval History Attention (alpha_ret) using exact decoupled Q/K + Pairwise Ebbinghaus
    """
    model.eval()
    num_q = int(static_item_bank["modality_masks"].size(0))
    mod_masks = static_item_bank["modality_masks"].numpy()
    rng = np.random.default_rng(42)
    all_kc_emb = model.compute_all_kc_embeddings().detach()

    q_sample_txt = np.arange(num_q) if num_q <= 1000 else np.sort(rng.choice(num_q, size=1000, replace=False))
    k_pcts = [10, 20, 30]

    def _eval_text_eraser(stream: str) -> Dict[str, Any]:
        fc_h_chk = model.sub2.fc_txt_hidden if stream == "stem" else model.sub2.fc_sol_hidden
        fc_o_chk = model.sub2.fc_txt_out if stream == "stem" else model.sub2.fc_sol_out
        if fc_h_chk is None or fc_o_chk is None:
            return {
                "num_items": 0,
                "skipped": True,
                "comp_aopc_attn": 0.0,
                "comp_aopc_random": 0.0,
                "comp_aopc_grad": 0.0,
                "suff_aopc_attn": 0.0,
                "comp_vs_random_ratio": 1.0,
                "wilcoxon_p_vs_random": 1.0,
            }
        comp_attn, comp_rand, comp_grad = {k: [] for k in k_pcts}, {k: [] for k in k_pcts}, {k: [] for k in k_pcts}
        suff_attn = {k: [] for k in k_pcts}

        for st in range(0, len(q_sample_txt), 128):
            q_sub = torch.tensor(q_sample_txt[st : st + 128], dtype=torch.long, device=device)
            E_raw = (model.acd_E_txt_q[q_sub] if stream == "stem" else model.acd_E_txt_s[q_sub]).float()
            mask_raw = (model.acd_mask_txt_q[q_sub] if stream == "stem" else model.acd_mask_txt_s[q_sub]).bool()
            fc_h = model.sub2.fc_txt_hidden if stream == "stem" else model.sub2.fc_sol_hidden
            fc_o = model.sub2.fc_txt_out if stream == "stem" else model.sub2.fc_sol_out

            def _score_from_mask(m_bool: torch.Tensor, req_grad: bool = False) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
                E_in = E_raw.detach().requires_grad_(req_grad)
                H = model.sub1.norm_txt(model.sub1.proj_txt(E_in))
                sc = (torch.matmul(H, model.sub1.q_pool_txt) / (model.d_model ** 0.5)).float()
                sc = sc.masked_fill(~m_bool, -1e9)
                beta = F.softmax(sc, dim=-1) * m_bool.float()
                beta = beta / beta.sum(dim=-1, keepdim=True).clamp(min=1e-8)
                u = torch.bmm(beta.unsqueeze(1), H.float()).squeeze(1)
                dmu = fc_o(F.gelu(fc_h(u))).squeeze(-1)
                return dmu, beta, E_in

            with torch.enable_grad():
                dmu_base, beta_base, E_in = _score_from_mask(mask_raw, req_grad=True)
                g_E = torch.autograd.grad(dmu_base.sum(), E_in)[0]
                grad_imp = g_E.norm(dim=-1).detach()

            base_np = dmu_base.detach().cpu().numpy()
            beta_np = beta_base.detach().cpu().numpy()
            grad_np = grad_imp.cpu().numpy()
            mask_np = mask_raw.cpu().numpy()

            for k_pct in k_pcts:
                m_comp_a = mask_raw.clone()
                m_comp_g = mask_raw.clone()
                m_suff_a = torch.zeros_like(mask_raw)
                for i in range(len(q_sub)):
                    valid_pos = np.where(mask_np[i])[0]
                    if len(valid_pos) <= 2:
                        m_suff_a[i] = mask_raw[i]
                        continue
                    top_n = min(len(valid_pos) - 1, max(1, int(math.ceil(len(valid_pos) * k_pct / 100.0))))
                    ord_a = valid_pos[np.argsort(beta_np[i, valid_pos])[::-1][:top_n]]
                    ord_g = valid_pos[np.argsort(grad_np[i, valid_pos])[::-1][:top_n]]
                    m_comp_a[i, torch.tensor(ord_a, device=device)] = False
                    m_comp_g[i, torch.tensor(ord_g, device=device)] = False
                    m_suff_a[i, torch.tensor(ord_a, device=device)] = True

                with torch.no_grad():
                    da, _, _ = _score_from_mask(m_comp_a)
                    dg, _, _ = _score_from_mask(m_comp_g)
                    sa, _, _ = _score_from_mask(m_suff_a)
                    comp_attn[k_pct].append(np.abs(base_np - da.cpu().numpy()))
                    comp_grad[k_pct].append(np.abs(base_np - dg.cpu().numpy()))
                    suff_attn[k_pct].append(np.abs(base_np - sa.cpu().numpy()))

                    rand_diffs = []
                    for _ in range(3):
                        m_comp_r = mask_raw.clone()
                        for i in range(len(q_sub)):
                            valid_pos = np.where(mask_np[i])[0]
                            if len(valid_pos) <= 2:
                                continue
                            top_n = min(len(valid_pos) - 1, max(1, int(math.ceil(len(valid_pos) * k_pct / 100.0))))
                            ord_r = rng.choice(valid_pos, size=top_n, replace=False)
                            m_comp_r[i, torch.tensor(ord_r, device=device)] = False
                        dr, _, _ = _score_from_mask(m_comp_r)
                        rand_diffs.append(np.abs(base_np - dr.cpu().numpy()))
                    comp_rand[k_pct].append(np.mean(rand_diffs, axis=0))

        ca = {k: np.concatenate(comp_attn[k]) for k in k_pcts}
        cr = {k: np.concatenate(comp_rand[k]) for k in k_pcts}
        cg = {k: np.concatenate(comp_grad[k]) for k in k_pcts}
        sa = {k: np.concatenate(suff_attn[k]) for k in k_pcts}
        aopc_a = float(np.mean([np.mean(ca[k]) for k in k_pcts]))
        aopc_r = float(np.mean([np.mean(cr[k]) for k in k_pcts]))
        w_p = float(stats.wilcoxon(np.mean([ca[k] for k in k_pcts], axis=0), np.mean([cr[k] for k in k_pcts], axis=0), alternative="greater").pvalue)
        return {
            "num_items": int(len(q_sample_txt)),
            "comp_aopc_attn": aopc_a,
            "comp_aopc_random": aopc_r,
            "comp_aopc_grad": float(np.mean([np.mean(cg[k]) for k in k_pcts])),
            "suff_aopc_attn": float(np.mean([np.mean(sa[k]) for k in k_pcts])),
            "comp_vs_random_ratio": float(aopc_a / max(aopc_r, 1e-8)),
            "wilcoxon_p_vs_random": w_p,
        }

    tier3_text_q = _eval_text_eraser("stem")
    tier3_text_s = _eval_text_eraser("sol")

    # Part B: Tier 3 Spatial Cross-Attention
    vis_q_all = np.where(mod_masks[:, 0] > 0.5)[0]
    vis_sample = vis_q_all if len(vis_q_all) <= 1000 else np.sort(rng.choice(vis_q_all, size=1000, replace=False))
    comp_p_a, comp_p_r, suff_p_a = {k: [] for k in k_pcts}, {k: [] for k in k_pcts}, {k: [] for k in k_pcts}
    letterbox_leak_list = []

    for st in range(0, len(vis_sample), 128):
        q_sub = torch.tensor(vis_sample[st : st + 128], dtype=torch.long, device=device)
        E_tq = model.acd_E_txt_q[q_sub].float()
        m_tq = model.acd_mask_txt_q[q_sub].bool()
        E_iq = model.acd_E_img_q[q_sub].float()
        M_pq = model.bank_M_patch_q[q_sub].float()
        mod_b = model.bank_modality_masks[q_sub].float()
        s_ctx_b = model.bank_static_ctx[q_sub].float()
        c_C_b = model.sub2.concept_encoder(all_kc_emb, model.bank_leaf_kcs[q_sub], model.bank_kc_mask[q_sub])

        with torch.no_grad():
            base_s1 = model.sub1(
                E_tq, m_tq, E_iq, M_pq,
                model.acd_E_txt_s[q_sub], model.acd_mask_txt_s[q_sub], model.acd_E_img_s[q_sub],
                mod_b, c_C_b, s_ctx_b, return_cross_weights=True,
            )
            base_dvis = model.gamma_vis * torch.tanh(model.sub2.fc_vis_out(F.gelu(model.sub2.fc_vis_hidden(base_s1["u_cross_q"]))).squeeze(-1))
            base_np = base_dvis.cpu().numpy()
            patch_imp = torch.bmm(base_s1["beta_txt_q"].unsqueeze(1), base_s1["A_cross_q"]).squeeze(1).cpu().numpy()
            valid_patch = (M_pq > -1e4).cpu().numpy()
            if (~valid_patch).any():
                leak_vals = (patch_imp * (~valid_patch)).sum(axis=1)[(~valid_patch).any(axis=1)]
                letterbox_leak_list.append(leak_vals)

            for k_pct in k_pcts:
                M_comp_a = M_pq.clone()
                M_suff_a = torch.full_like(M_pq, -1e9)
                for i in range(len(q_sub)):
                    vp = np.where(valid_patch[i])[0]
                    if len(vp) <= 2:
                        M_suff_a[i] = M_pq[i]
                        continue
                    top_n = min(len(vp) - 1, max(1, int(math.ceil(len(vp) * k_pct / 100.0))))
                    ord_a = vp[np.argsort(patch_imp[i, vp])[::-1][:top_n]]
                    M_comp_a[i, torch.tensor(ord_a, device=device)] = -1e9
                    M_suff_a[i, torch.tensor(ord_a, device=device)] = 0.0

                ca_s1 = model.sub1(E_tq, m_tq, E_iq, M_comp_a, model.acd_E_txt_s[q_sub], model.acd_mask_txt_s[q_sub], model.acd_E_img_s[q_sub], mod_b, c_C_b, s_ctx_b)
                ca_dv = model.gamma_vis * torch.tanh(model.sub2.fc_vis_out(F.gelu(model.sub2.fc_vis_hidden(ca_s1["u_cross_q"]))).squeeze(-1))
                comp_p_a[k_pct].append(np.abs(base_np - ca_dv.cpu().numpy()))

                sa_s1 = model.sub1(E_tq, m_tq, E_iq, M_suff_a, model.acd_E_txt_s[q_sub], model.acd_mask_txt_s[q_sub], model.acd_E_img_s[q_sub], mod_b, c_C_b, s_ctx_b)
                sa_dv = model.gamma_vis * torch.tanh(model.sub2.fc_vis_out(F.gelu(model.sub2.fc_vis_hidden(sa_s1["u_cross_q"]))).squeeze(-1))
                suff_p_a[k_pct].append(np.abs(base_np - sa_dv.cpu().numpy()))

                rand_diffs = []
                for _ in range(3):
                    M_comp_r = M_pq.clone()
                    for i in range(len(q_sub)):
                        vp = np.where(valid_patch[i])[0]
                        if len(vp) <= 2:
                            continue
                        top_n = min(len(vp) - 1, max(1, int(math.ceil(len(vp) * k_pct / 100.0))))
                        ord_r = rng.choice(vp, size=top_n, replace=False)
                        M_comp_r[i, torch.tensor(ord_r, device=device)] = -1e9
                    cr_s1 = model.sub1(E_tq, m_tq, E_iq, M_comp_r, model.acd_E_txt_s[q_sub], model.acd_mask_txt_s[q_sub], model.acd_E_img_s[q_sub], mod_b, c_C_b, s_ctx_b)
                    cr_dv = model.gamma_vis * torch.tanh(model.sub2.fc_vis_out(F.gelu(model.sub2.fc_vis_hidden(cr_s1["u_cross_q"]))).squeeze(-1))
                    rand_diffs.append(np.abs(base_np - cr_dv.cpu().numpy()))
                comp_p_r[k_pct].append(np.mean(rand_diffs, axis=0))

    cpa = {k: np.concatenate(comp_p_a[k]) for k in k_pcts}
    cpr = {k: np.concatenate(comp_p_r[k]) for k in k_pcts}
    spa = {k: np.concatenate(suff_p_a[k]) for k in k_pcts}
    aopc_pa = float(np.mean([np.mean(cpa[k]) for k in k_pcts]))
    aopc_pr = float(np.mean([np.mean(cpr[k]) for k in k_pcts]))
    w_p_patch = float(stats.wilcoxon(np.mean([cpa[k] for k in k_pcts], axis=0), np.mean([cpr[k] for k in k_pcts], axis=0), alternative="greater").pvalue)
    tier3_spatial = {
        "num_visual_items": int(len(vis_sample)),
        "comp_aopc_attn": aopc_pa,
        "comp_aopc_random": aopc_pr,
        "suff_aopc_attn": float(np.mean([np.mean(spa[k]) for k in k_pcts])),
        "comp_vs_random_ratio": float(aopc_pa / max(aopc_pr, 1e-8)),
        "wilcoxon_p_vs_random": w_p_patch,
        "letterbox_padding_max_leakage": float(np.max(np.concatenate(letterbox_leak_list))) if letterbox_leak_list else 0.0,
    }

    # Part C: Tier 4 History Faithfulness (PairwiseMonotonicRetriever)
    model.precompute_item_bank_cache(mu_concept_prior.to(device), chunk_size=256)
    cache = model.cached_item_properties
    strided = ctx["strided_seq"]
    eval_mask = ctx["eval_mask"]

    win_candidates = np.where(eval_mask[:, 10:].any(dim=1).numpy())[0]
    chosen_w = win_candidates[:1000] if len(win_candidates) > 1000 else win_candidates
    top_k_list = [1, 3, 5]
    t4_comp_a = {k: [] for k in k_pcts}
    t4_comp_r = {k: [] for k in k_pcts}
    t4_comp_rec = {k: [] for k in k_pcts}
    t4_comp_grad = {k: [] for k in k_pcts}
    t4_suff_a = {k: [] for k in k_pcts}
    t4_topk_a = {k: [] for k in top_k_list}
    t4_topk_r = {k: [] for k in top_k_list}

    for st in range(0, len(chosen_w), 64):
        idx = chosen_w[st : st + 64]
        q_b = strided["q_seq"][idx].to(device)
        r_b = strided["r_seq"][idx].to(device)
        em_b = eval_mask[idx].to(device)
        B, L_seq = q_b.shape
        tp = _extract_batch_temporal_and_vpost(model, strided, idx, device)

        c_C_b = cache["c_C"][q_b]
        mu_b = cache["mu_q"][q_b]
        tmu_b = cache["tilde_mu"][q_b]
        d_b = cache["d_q"][q_b]
        x_b = cache["x_q"][q_b]
        xq_b = cache["x_query"][q_b]
        vs_b = cache["v_stem"][q_b]
        vl_b = cache["v_sol"][q_b]
        lk_b = model.bank_leaf_kcs[q_b]
        lkm_b = model.bank_kc_mask[q_b]
        is_mcq_b = model.bank_is_mcq[q_b] if (getattr(model, "use_3pl_guessing", False) and hasattr(model, "bank_is_mcq")) else None

        with torch.no_grad():
            h_b, tx_b, alpha_b = model.sub3(
                x_b, c_C_b, mu_b, d_b, r_b,
                tp["lag_b"], tp["kc_b"], tp["v_post"],
                x_query_seq=xq_b, kc_first_flag=tp["kc_first_flag"], batch_flag=tp["batch_flag"],
                leaf_kcs=lk_b, leaf_kc_mask=lkm_b, quiz_id_seq=tp["quiz_id_seq"],
            )
            y_b = model.sub3.compute_experience_stream(c_C_b, mu_b, d_b, r_b, tp["v_post"])
            V_b = model.sub3.W_V_ret(y_b).view(B, L_seq, model.sub3.num_heads, model.sub3.head_dim).transpose(1, 2)
            rec_scores = _recompute_pairwise_sub3_scores(
                model.sub3, x_b, xq_b, tp["lag_b"], tp["kc_b"], tp["kc_first_flag"], tp["batch_flag"],
                leaf_kcs=lk_b, leaf_kc_mask=lkm_b, quiz_id_seq=tp["quiz_id_seq"],
            )
            raw_scores = rec_scores["raw_scores"]

        sel_b, sel_t = [], []
        em_np = em_b.cpu().numpy()
        for bi in range(B):
            ts = np.where(em_np[bi, 10:])[0] + 10
            if len(ts) > 0:
                picks = ts[np.linspace(0, len(ts) - 1, min(3, len(ts)), dtype=int)]
                for t_val in picks:
                    sel_b.append(bi)
                    sel_t.append(int(t_val))
        if not sel_b:
            continue
        sb_t = torch.tensor(sel_b, dtype=torch.long, device=device)
        st_t = torch.tensor(sel_t, dtype=torch.long, device=device)
        N_sel = len(sel_b)

        with torch.enable_grad():
            V_var = V_b[sb_t].detach().requires_grad_(True)
            w_orig = alpha_b[sb_t, st_t]
            sc_sel = raw_scores[sb_t, :, st_t, :]
            causal_t = torch.arange(L_seq, device=device).unsqueeze(0) < st_t.unsqueeze(1)
            sc_sel_m = sc_sel.masked_fill(~causal_t.unsqueeze(1), -1e9)
            aw_sel = F.softmax(sc_sel_m.float(), dim=-1) * causal_t.unsqueeze(1).float()
            # Aligns identically to PairwiseMonotonicRetriever (transpose(1,2).view)
            h_mh = torch.einsum("nhl,nhld->nhd", aw_sel, V_var).reshape(N_sel, model.d_model)
            h_sel = model.sub3.norm_h(model.sub3.out_proj(h_mh))
            lgt_sel, p_sel_base, _, _ = model.sub4(
                h_sel, c_C_b[sb_t, st_t], d_b[sb_t, st_t], vs_b[sb_t, st_t], vl_b[sb_t, st_t], tmu_b[sb_t, st_t], tx_b[sb_t, st_t],
                is_mcq=(is_mcq_b[sb_t, st_t] if is_mcq_b is not None else None),
            )
            g_V = torch.autograd.grad(lgt_sel.sum(), V_var)[0]
            grad_hist = g_V.norm(dim=(1, 3)).detach().cpu().numpy()

        base_p_np = p_sel_base.detach().cpu().numpy()
        w_orig_np = w_orig.cpu().numpy()

        def _eval_hist_mask(keep_mask_nl: torch.Tensor) -> np.ndarray:
            with torch.no_grad():
                m_eff = keep_mask_nl & causal_t
                sc_m = sc_sel.masked_fill(~m_eff.unsqueeze(1), -1e9)
                aw = F.softmax(sc_m.float(), dim=-1) * m_eff.unsqueeze(1).float()
                h_m = torch.einsum("nhl,nhld->nhd", aw, V_b[sb_t]).reshape(N_sel, model.d_model)
                h_out = model.sub3.norm_h(model.sub3.out_proj(h_m))
                _, p_m, _, _ = model.sub4(
                    h_out, c_C_b[sb_t, st_t], d_b[sb_t, st_t], vs_b[sb_t, st_t], vl_b[sb_t, st_t], tmu_b[sb_t, st_t], tx_b[sb_t, st_t],
                    is_mcq=(is_mcq_b[sb_t, st_t] if is_mcq_b is not None else None),
                )
                return p_m.cpu().numpy()

        for k_pct in k_pcts:
            km_a, km_g, km_rec = causal_t.clone(), causal_t.clone(), causal_t.clone()
            sm_a = torch.zeros_like(causal_t)
            for idx_n in range(N_sel):
                t_val = sel_t[idx_n]
                top_n = min(t_val - 1, max(1, int(math.ceil(t_val * k_pct / 100.0))))
                ord_a = np.argsort(w_orig_np[idx_n, :t_val])[::-1][:top_n].copy()
                ord_g = np.argsort(grad_hist[idx_n, :t_val])[::-1][:top_n].copy()
                ord_rec = np.arange(t_val - top_n, t_val).copy()
                km_a[idx_n, torch.tensor(ord_a, device=device)] = False
                km_g[idx_n, torch.tensor(ord_g, device=device)] = False
                km_rec[idx_n, torch.tensor(ord_rec, device=device)] = False
                sm_a[idx_n, torch.tensor(ord_a, device=device)] = True

            t4_comp_a[k_pct].append(np.abs(base_p_np - _eval_hist_mask(km_a)))
            t4_comp_grad[k_pct].append(np.abs(base_p_np - _eval_hist_mask(km_g)))
            t4_comp_rec[k_pct].append(np.abs(base_p_np - _eval_hist_mask(km_rec)))
            t4_suff_a[k_pct].append(np.abs(base_p_np - _eval_hist_mask(sm_a)))

            r_diffs = []
            for _ in range(3):
                km_r = causal_t.clone()
                for idx_n in range(N_sel):
                    t_val = sel_t[idx_n]
                    top_n = min(t_val - 1, max(1, int(math.ceil(t_val * k_pct / 100.0))))
                    ord_r = rng.choice(t_val, size=top_n, replace=False)
                    km_r[idx_n, torch.tensor(ord_r, device=device)] = False
                r_diffs.append(np.abs(base_p_np - _eval_hist_mask(km_r)))
            t4_comp_r[k_pct].append(np.mean(r_diffs, axis=0))

        for k_abs in top_k_list:
            km_a, km_r = causal_t.clone(), causal_t.clone()
            for idx_n in range(N_sel):
                t_val = sel_t[idx_n]
                top_n = min(t_val - 1, k_abs)
                ord_a = np.argsort(w_orig_np[idx_n, :t_val])[::-1][:top_n].copy()
                ord_r = rng.choice(t_val, size=top_n, replace=False)
                km_a[idx_n, torch.tensor(ord_a, device=device)] = False
                km_r[idx_n, torch.tensor(ord_r, device=device)] = False
            t4_topk_a[k_abs].append(np.abs(base_p_np - _eval_hist_mask(km_a)))
            t4_topk_r[k_abs].append(np.abs(base_p_np - _eval_hist_mask(km_r)))

    model.clear_item_bank_cache()

    t4a = {k: np.concatenate(t4_comp_a[k]) for k in k_pcts}
    t4r = {k: np.concatenate(t4_comp_r[k]) for k in k_pcts}
    t4g = {k: np.concatenate(t4_comp_grad[k]) for k in k_pcts}
    t4rec = {k: np.concatenate(t4_comp_rec[k]) for k in k_pcts}
    t4sa = {k: np.concatenate(t4_suff_a[k]) for k in k_pcts}
    aopc_4a = float(np.mean([np.mean(t4a[k]) for k in k_pcts]))
    aopc_4r = float(np.mean([np.mean(t4r[k]) for k in k_pcts]))
    w_p_4 = float(stats.wilcoxon(np.mean([t4a[k] for k in k_pcts], axis=0), np.mean([t4r[k] for k in k_pcts], axis=0), alternative="greater").pvalue)

    tier4_hist = {
        "num_target_steps": int(len(t4a[10])),
        "comp_aopc_attn": aopc_4a,
        "comp_aopc_random": aopc_4r,
        "comp_aopc_recency": float(np.mean([np.mean(t4rec[k]) for k in k_pcts])),
        "comp_aopc_grad": float(np.mean([np.mean(t4g[k]) for k in k_pcts])),
        "suff_aopc_attn": float(np.mean([np.mean(t4sa[k]) for k in k_pcts])),
        "comp_vs_random_ratio": float(aopc_4a / max(aopc_4r, 1e-8)),
        "wilcoxon_p_vs_random": w_p_4,
    }
    return {
        "tier3_text_q": tier3_text_q,
        "tier3_text_s": tier3_text_s,
        "tier3_spatial_cross": tier3_spatial,
        "tier4_history_ret": tier4_hist,
    }


# ---------------------------------------------------------------------------
# Module 3: Deep Psychometrics, Sign Contradiction & Stage-1 Gradient Ratio
# ---------------------------------------------------------------------------

def compute_sign_disagreement_metrics(
    content_dev: np.ndarray,
    eps_q: np.ndarray,
    mask: np.ndarray,
) -> Dict[str, float]:
    """
    Compute three complementary residual sign-contradiction definitions on masked items:
      1. raw_sign_disagreement_rate: opposite signs whenever |content_dev| > 1e-6 and |eps_q| > 1e-6
      2. material_sign_contradiction_rate: opposite signs where |content_dev| > 0.05 AND |eps_q| > 0.05
         (matching audit_item_evidence.py Plausibility Audit standard)
      3. total_sign_flip_rate: eps_q flips the net sign of (content_dev + eps_q) where |content_dev| > 0.05
    """
    if not np.any(mask):
        return {
            "raw_sign_disagreement_rate": 0.0,
            "material_sign_contradiction_rate": 0.0,
            "total_sign_flip_rate": 0.0,
        }
    c_m = content_dev[mask]
    e_m = eps_q[mask]

    active_raw = (np.abs(c_m) > 1e-6) & (np.abs(e_m) > 1e-6)
    raw_rate = float(np.mean((c_m[active_raw] * e_m[active_raw]) < 0.0)) if np.any(active_raw) else 0.0

    mat_opp = (np.abs(c_m) > 0.05) & (np.abs(e_m) > 0.05) & (np.sign(c_m) != np.sign(e_m))
    mat_rate = float(np.mean(mat_opp))

    flip_opp = (np.abs(c_m) > 0.05) & (np.sign(c_m) != np.sign(c_m + e_m))
    flip_rate = float(np.mean(flip_opp))

    return {
        "raw_sign_disagreement_rate": raw_rate,
        "material_sign_contradiction_rate": mat_rate,
        "total_sign_flip_rate": flip_rate,
    }


def _compute_ctt_vs_2pl_scale_bias(
    tilde_mu: np.ndarray,
    b_irt: np.ndarray,
    a_irt: np.ndarray,
    n_q: np.ndarray,
) -> Dict[str, Any]:
    """Measure systematic scale discrepancy (tilde_mu - b_irt) across discrimination strata."""
    warm = n_q >= 30
    diff = tilde_mu - b_irt
    out: Dict[str, Any] = {}
    for bname, bmask in [
        ("all_warm_ge30", warm),
        ("low_a_lt_0.7", warm & (a_irt < 0.7)),
        ("mid_a_0.7_1.5", warm & (a_irt >= 0.7) & (a_irt <= 1.5)),
        ("high_a_gt_1.5", warm & (a_irt > 1.5)),
    ]:
        if int(np.sum(bmask)) < 5:
            continue
        out[bname] = {
            "n_items": int(np.sum(bmask)),
            "mean_signed_diff": float(np.mean(diff[bmask])),
            "mae": float(np.mean(np.abs(diff[bmask]))),
            "rmse": float(np.sqrt(np.mean(diff[bmask] ** 2))),
        }
    return out


def compute_stage1_gradient_ratio(
    dataset_key: str,
    data_dir: str,
    stage1_model: ACDMMKTv3_2,
    aux: Dict[str, Any],
    device: torch.device,
    beta_d_stage1: float = 0.10,
    kappa: float = 10.0,
    max_batches: int = 12,
) -> Dict[str, Any]:
    """
    Measure the exact empirical gradient ratio:
        |d(beta_d_stage1 * L_D^(CTT-IW)) / d(tilde_mu_q)| / |d(L_BCE) / d(tilde_mu_q)|
    across item frequency strata on Fold-0 training batches for ACD-MMKTv3.2 Stage 1.
    """
    n_q_f0 = aux["N_q_folds"][0].cpu().numpy().astype(np.float64)
    d_q_f0 = aux["D_q_folds"][0].cpu().numpy().astype(np.float32) if "D_q_folds" in aux else None
    if d_q_f0 is None:
        _, _, _, _ = get_dataloaders_for_dataset(dataset_key, data_dir, val_fold=0, batch_size=64, num_workers=0)

    train_loader, _, _, _ = get_dataloaders_for_dataset(
        dataset_key=dataset_key,
        data_dir=data_dir,
        val_fold=0,
        model_type="acd_mmkt_v3",
        batch_size=64,
        test_batch_size=64,
        p_drop=0.0,
        num_workers=0,
    )
    meta = train_loader.dataset.get_static_item_bank()
    n_q_t = meta["N_q"].to(device)
    d_q_t = meta["D_q"].to(device, dtype=torch.float32)
    prior_t = aux["mu_concept_folds"][0].to(device)

    loss_fn = ACDMMKTv3_2Loss(beta_d_stage1=beta_d_stage1, lambda_sparse=0.005, kappa=kappa)
    stage1_model.clear_item_bank_cache()
    orig_p_drop = stage1_model.p_drop
    stage1_model.p_drop = 0.0
    stage1_model.train()

    grad_ratios_by_q: Dict[int, List[float]] = {}
    for b_idx, batch in enumerate(train_loader):
        if b_idx >= max_batches:
            break
        batch = {k: (v.to(device) if isinstance(v, torch.Tensor) else v) for k, v in batch.items()}
        out = stage1_model(batch, mu_concept_prior=prior_t, use_cache=False)
        uniq_q = out["unique_q"]
        clean_tmu = out["clean_item_props"]["tilde_mu"]
        l_bce = loss_fn.bce_loss_fn(out["logits"], batch["r_seq"], batch["loss_mask"])

        lm = batch["loss_mask"].bool()
        tmu_seq = out["clean_tilde_mu"].float()
        q_act = batch["q_seq"][lm].long()
        n_act = n_q_t[q_act].float()
        d_act = d_q_t[q_act].float()
        omega_act = n_act / (n_act + kappa)
        bce_i = F.binary_cross_entropy_with_logits(tmu_seq[lm], d_act, reduction="none")
        p = d_act.clamp(min=1e-7, max=1.0 - 1e-7)
        ent = -(p * torch.log(p) + (1.0 - p) * torch.log(1.0 - p))
        l_diff = beta_d_stage1 * (omega_act * torch.clamp(bce_i - ent, min=0.0)).mean()

        g_bce = torch.autograd.grad(l_bce, clean_tmu, retain_graph=True, allow_unused=True)[0]
        g_diff = torch.autograd.grad(l_diff, clean_tmu, retain_graph=False, allow_unused=True)[0]
        if g_bce is not None and g_diff is not None:
            gb = g_bce.abs().detach().cpu().numpy()
            gd = g_diff.abs().detach().cpu().numpy()
            uq_np = uniq_q.detach().cpu().numpy()
            for idx_i, qid in enumerate(uq_np):
                if gb[idx_i] > 1e-12:
                    grad_ratios_by_q.setdefault(int(qid), []).append(float(gd[idx_i] / gb[idx_i]))

    stage1_model.p_drop = orig_p_drop
    stage1_model.eval()
    stage1_model.zero_grad(set_to_none=True)

    q_mean_ratios = {q: float(np.mean(vals)) for q, vals in grad_ratios_by_q.items()}
    strata_out: Dict[str, Any] = {}
    for s_label, lo, hi in [
        ("rare_le_10", 0, 10),
        ("low_11_50", 11, 50),
        ("mid_51_500", 51, 500),
        ("freq_gt_500", 501, 10_000_000),
    ]:
        vals = [r for q, r in q_mean_ratios.items() if lo <= n_q_f0[q] <= hi]
        if vals:
            strata_out[s_label] = {
                "n_items": len(vals),
                "mean_ratio_diff_over_bce": float(np.mean(vals)),
                "median_ratio_diff_over_bce": float(np.median(vals)),
                "p90_ratio_diff_over_bce": float(np.percentile(vals, 90)),
            }
    return strata_out


def run_deep_psychometric_and_gradient_audit(
    dataset_key: str,
    data_dir: str,
    static_item_bank: Dict[str, Any],
    aux: Dict[str, Any],
    irt_obj: Dict[str, Any],
    device: torch.device,
    opt_dir: Optional[str] = None,
    opt_exp_ids: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """
    Audit frequency-stratified Tier-2 content preservation, three definitions of residual
    sign contradiction, cross-branch collinearity, CTT-vs-2PL scale bias across v3.0/v3.1/v3.2,
    Task 3 consensus, and Stage-1 empirical gradient ratios for ACD-MMKTv3.2.
    """
    catalog = _model_checkpoint_catalog(dataset_key, opt_dir=opt_dir, opt_exp_ids=opt_exp_ids)
    n_q = aux["N_q_folds"][0].cpu().numpy().astype(np.float64)
    mu_concept_prior = aux["mu_concept_folds"][0].float()
    mu_concept = mu_concept_prior.numpy().astype(np.float64)
    b_irt = irt_obj["b_q_irt"].float().numpy().astype(np.float64)
    a_irt = irt_obj["a_q_irt"].float().numpy().astype(np.float64)
    resid_irt = b_irt - mu_concept
    vis_mask = static_item_bank["modality_masks"][:, 0].numpy() > 0.5

    target_keys = [
        "ref_v3_full",
        "v3_1_pairwise_gcn",
        "v3_2_pairwise_gcn",
        "v3_2_lite",
        "v3_2_zero_layer",
        "v3_2_ablation_single_stage_ctt",
        "v3_2_ablation_stage2_freeze_sub1",
        "v3_2_ablation_stage2_eps_tuned",
        "v3_2_ablation_no_ctt_stage1",
    ]
    if dataset_key == "eedi":
        target_keys.insert(3, "v3_2_with_vpost")
    for k in catalog:
        if k.startswith("exp") and k not in target_keys:
            target_keys.append(k)

    per_model: Dict[str, Any] = {}
    stage1_grad_ratio: Dict[str, Any] = {}

    for mkey in target_keys:
        entry = catalog.get(mkey)
        if not entry or not os.path.exists(entry["ckpt"]):
            continue
        model, _ = load_trained_acd_v3_x(entry["ckpt"], entry["version"], static_item_bank, device)
        model.precompute_item_bank_cache(mu_concept_prior.to(device), chunk_size=256)
        props = {k: v.detach().cpu() for k, v in model.cached_item_properties.items() if isinstance(v, torch.Tensor)}
        model.clear_item_bank_cache()

        d_txt = props["delta_mu_txt"].numpy().astype(np.float64)
        d_vis = props["delta_mu_vis"].numpy().astype(np.float64)
        d_stem = props["delta_mu_stem"].numpy().astype(np.float64)
        d_sol = props["delta_mu_sol"].numpy().astype(np.float64)
        tilde_mu = props["tilde_mu"].numpy().astype(np.float64)
        a_q = props["a_q"].numpy().astype(np.float64)
        eps_q = props["epsilon_q"].numpy().astype(np.float64) if "epsilon_q" in props else np.zeros_like(tilde_mu)

        content_dev = d_stem + d_sol
        content_abs = np.abs(d_stem) + np.abs(d_sol)
        rho_content = content_abs / (content_abs + np.abs(eps_q) + 1e-8)

        tier2_strata: Dict[str, Any] = {}
        for bname, bmask in [
            ("unseen_N0", n_q == 0),
            ("rare_1_to_10", (n_q >= 1) & (n_q <= 10)),
            ("medium_11_to_100", (n_q > 10) & (n_q <= 100)),
            ("frequent_gt_100", n_q > 100),
            ("warm_ge_30", n_q >= 30),
            ("all_seen", n_q > 0),
        ]:
            cnt = int(np.sum(bmask))
            if cnt == 0:
                continue
            signs = compute_sign_disagreement_metrics(content_dev, eps_q, bmask)
            tier2_strata[bname] = {
                "count": cnt,
                "mean_abs_content_dev": float(np.mean(np.abs(content_dev[bmask]))),
                "mean_abs_epsilon_q": float(np.mean(np.abs(eps_q[bmask]))),
                "epsilon_q_abs_max": float(np.max(np.abs(eps_q[bmask]))),
                "rho_content_mean": float(np.mean(rho_content[bmask])),
                "rho_content_median": float(np.median(rho_content[bmask])),
                "var_content_dev": float(np.var(content_dev[bmask])),
                "var_epsilon_q": float(np.var(eps_q[bmask])),
                "corr_content_vs_resid_irt": safe_spearman(content_dev[bmask], resid_irt[bmask])["rho"] if cnt >= 10 else None,
                "corr_eps_vs_resid_irt": safe_spearman(eps_q[bmask], resid_irt[bmask])["rho"] if (cnt >= 10 and np.std(eps_q[bmask]) > 1e-8) else None,
                **signs,
            }

        warm_mask = n_q >= 30
        collinearity = {
            "txt_vs_sol_all": safe_spearman(d_txt, d_sol)["rho"],
            "vis_vs_sol_on_vis": safe_spearman(d_vis[vis_mask], d_sol[vis_mask])["rho"],
            "stem_vs_sol_all": safe_spearman(d_stem, d_sol)["rho"],
            "content_sum_vs_eps_warm": safe_spearman(content_dev[warm_mask], eps_q[warm_mask])["rho"]
            if ("epsilon_q" in props and np.std(eps_q[warm_mask]) > 1e-8) else None,
        }

        m_entry: Dict[str, Any] = {
            "tier2_strata": tier2_strata,
            "collinearity": collinearity,
            "tilde_mu_vs_b_irt_scale_bias": _compute_ctt_vs_2pl_scale_bias(tilde_mu, b_irt, a_irt, n_q),
            "warm_tilde_mu_vs_b_irt": safe_spearman(tilde_mu[warm_mask], b_irt[warm_mask]),
            "ge50_a_q_vs_a_irt": safe_spearman(a_q[n_q >= 50], a_irt[n_q >= 50]),
        }
        if getattr(model, "use_3pl_guessing", False) and "c_guess" in props:
            cg_all = props["c_guess"].numpy().astype(np.float64)
            mcq_m = (props["is_mcq"].numpy() > 0.5) if "is_mcq" in props else np.ones_like(cg_all, dtype=bool)
            cg_mcq = cg_all[mcq_m]
            m_entry["c_guess_audit"] = {
                "num_mcq": int(np.sum(mcq_m)),
                "mean": float(np.mean(cg_mcq)) if cg_mcq.size > 0 else 0.0,
                "std": float(np.std(cg_mcq)) if cg_mcq.size > 0 else 0.0,
                "min": float(np.min(cg_mcq)) if cg_mcq.size > 0 else 0.0,
                "max": float(np.max(cg_mcq)) if cg_mcq.size > 0 else 0.0,
                "spearman_vs_a_q": safe_spearman(cg_mcq, a_q[mcq_m]),
                "spearman_vs_tilde_mu": safe_spearman(cg_mcq, tilde_mu[mcq_m]),
            }
        if dataset_key == "eedi" and "task3_expert_pairs" in aux:
            t3 = evaluate_task3_expert_pairs(a_q, tilde_mu, aux["task3_expert_pairs"])
            t3["binom_p_one_sided"] = float(
                stats.binomtest(int(t3["a_q_correct"]), int(t3["num_pairs"]), p=0.5, alternative="greater").pvalue
            )
            m_entry["task3_expert_pairs"] = t3

        per_model[mkey] = m_entry
        del model
        gc.collect()
        if device.type == "mps":
            torch.mps.empty_cache()

    # Compute Stage-1 empirical gradient ratio on best_stage1_model.pt of v3_2_pairwise_gcn
    s1_ckpt = catalog["v3_2_pairwise_gcn"]["stage1_ckpt"]
    if os.path.exists(s1_ckpt):
        s1_model, _ = load_trained_acd_v3_x(s1_ckpt, "v3_2", static_item_bank, device)
        stage1_grad_ratio = compute_stage1_gradient_ratio(
            dataset_key=dataset_key,
            data_dir=data_dir,
            stage1_model=s1_model,  # type: ignore[arg-type]
            aux=aux,
            device=device,
            beta_d_stage1=0.10,
            kappa=10.0,
        )
        del s1_model
        gc.collect()
        if device.type == "mps":
            torch.mps.empty_cache()

    return {
        "models": per_model,
        "v3_2_stage1_empirical_grad_ratio": stage1_grad_ratio,
    }


# ---------------------------------------------------------------------------
# Module 4: C4 Cognitive Gate + Drop 0/50/100 & C7 Signed Visual Load Audit
# ---------------------------------------------------------------------------

def run_c4_stress_and_c7_visual_audit(
    dataset_key: str,
    model: nn.Module,
    static_item_bank: Dict[str, Any],
    ctx: Dict[str, Any],
    mu_concept_prior: torch.Tensor,
    irt_obj: Dict[str, Any],
    img_summary_by_qid: Dict[int, Dict[str, float]],
    device: torch.device,
) -> Dict[str, Any]:
    """
    Evaluate C4 cognitive gate distribution, domain separation, Drop 0->50->100 stress test
    (strictly enforcing use_cache=False whenever visual mask is modified), and C7 signed
    visual load empirical error split + Partial Spearman controlling for resid_IRT.
    """
    model.eval()
    model.precompute_item_bank_cache(mu_concept_prior.to(device), chunk_size=256)
    props = {k: v.detach().cpu() for k, v in model.cached_item_properties.items() if isinstance(v, torch.Tensor)}
    model.clear_item_bank_cache()

    mod_masks = static_item_bank["modality_masks"].numpy()
    s_ctx = static_item_bank["question_static_ctx"].numpy()
    vis_mask = mod_masks[:, 0] > 0.5
    lam_all = props["bar_lambda_q"].numpy().reshape(-1).astype(np.float64)
    lam_vis = lam_all[vis_mask]

    b_irt = irt_obj["b_q_irt"].float().numpy().astype(np.float64)
    mu_concept = mu_concept_prior.cpu().numpy().astype(np.float64)
    resid_irt = b_irt - mu_concept

    gate_stats = {
        "num_visual_items": int(np.sum(vis_mask)),
        "mean": float(np.mean(lam_vis)),
        "std": float(np.std(lam_vis)),
        "median": float(np.median(lam_vis)),
        "pct_lt_0.05": float(100.0 * np.mean(lam_vis < 0.05)),
        "pct_gt_0.50": float(100.0 * np.mean(lam_vis > 0.50)),
        "non_visual_max_leak": float(np.max(np.abs(lam_all[~vis_mask]))) if np.any(~vis_mask) else 0.0,
        "corr_with_resid_irt": safe_spearman(lam_vis, resid_irt[vis_mask]),
    }

    domain_tests: Dict[str, Any] = {}
    if dataset_key == "eedi":
        geom = lam_all[vis_mask & (s_ctx[:, 2] > 0.5)]
        num = lam_all[vis_mask & (s_ctx[:, 1] > 0.5)]
        alg = lam_all[vis_mask & (s_ctx[:, 3] > 0.5)]
        for name, other in [("geom_vs_number", num), ("geom_vs_algebra", alg)]:
            if len(geom) >= 5 and len(other) >= 5:
                u_res = stats.mannwhitneyu(geom, other, alternative="two-sided")
                domain_tests[name] = {
                    "n_geom": int(len(geom)),
                    "mean_geom": float(np.mean(geom)),
                    "n_other": int(len(other)),
                    "mean_other": float(np.mean(other)),
                    "cliffs_delta": float(cliffs_delta(geom, other)),
                    "mann_whitney_p": float(u_res.pvalue),
                }

    # Drop 0 -> 50 -> 100% forced missing-image stress test
    strided = ctx["strided_seq"]
    eval_mask = ctx["eval_mask"]
    targets = ctx["targets"]
    vis_eval_mask = mod_masks[ctx["q_ids"], 0] > 0.5
    rng = np.random.default_rng(42)
    all_q_vis_idx = np.where(vis_mask)[0]
    drop_50_set = set(rng.choice(all_q_vis_idx, size=len(all_q_vis_idx) // 2, replace=False).tolist())

    stress_results: Dict[str, Any] = {}
    bank_masks_orig = model.bank_modality_masks.clone()
    mu_dev = mu_concept_prior.to(device)
    for drop_label, drop_q_ids in [
        ("drop_0pct", set()),
        ("drop_50pct", drop_50_set),
        ("drop_100pct", set(all_q_vis_idx.tolist())),
    ]:
        mod_override = bank_masks_orig.clone()
        if drop_q_ids:
            idx_t = torch.tensor(sorted(drop_q_ids), dtype=torch.long, device=device)
            mod_override[idx_t, 0] = 0.0
        model.bank_modality_masks.copy_(mod_override)
        model.precompute_item_bank_cache(mu_dev, chunk_size=256)

        preds_list = []
        n_w = strided["q_seq"].size(0)
        with torch.no_grad():
            for st in range(0, n_w, 128):
                ed = min(st + 128, n_w)
                idx = np.arange(st, ed)
                tp = _extract_batch_temporal_and_vpost(model, strided, idx, device)
                batch = {
                    "q_seq": strided["q_seq"][st:ed].to(device),
                    "r_seq": strided["r_seq"][st:ed].to(device),
                    "seq_mask": strided["seq_mask"][st:ed].to(device),
                    "norm_delta_t_lag": tp["lag_b"],
                    "norm_delta_t_kc": tp["kc_b"],
                }
                if tp["kc_first_flag"] is not None:
                    batch["kc_first_flag"] = tp["kc_first_flag"]
                if tp["batch_flag"] is not None:
                    batch["batch_flag"] = tp["batch_flag"]
                if tp["v_post"] is not None:
                    batch["post_diag_vec"] = tp["v_post"]
                out = model(batch, mu_concept_prior=mu_dev, use_cache=True)
                em_b = eval_mask[st:ed].to(device).bool()
                preds_list.append(out["probs"][em_b].float().cpu().numpy())

        model.clear_item_bank_cache()
        preds_np = np.concatenate(preds_list)
        om = compute_binary_metrics(preds_np, targets)
        vm = compute_binary_metrics(preds_np[vis_eval_mask], targets[vis_eval_mask])
        stress_results[drop_label] = {
            "overall_auc": om["auc"],
            "overall_brier": om["brier"],
            "visual_slice_auc": vm["auc"],
            "visual_slice_brier": vm["brier"],
        }
    model.bank_modality_masks.copy_(bank_masks_orig)

    # C7 Signed Visual Load & Partial Spearman against image complexity proxies
    dvis_all = props["delta_mu_vis"].numpy().reshape(-1).astype(np.float64)
    dvis_vis = dvis_all[vis_mask]
    dvis_eval = dvis_all[ctx["q_ids"]]
    vis_eval = mod_masks[ctx["q_ids"], 0] > 0.5
    scaf_eval = vis_eval & (dvis_eval < 0)
    over_eval = vis_eval & (dvis_eval > 0)
    err_scaf = float(1.0 - np.mean(targets[scaf_eval])) if np.any(scaf_eval) else float("nan")
    err_over = float(1.0 - np.mean(targets[over_eval])) if np.any(over_eval) else float("nan")

    num_q = len(dvis_all)
    img_ink = np.zeros(num_q, dtype=np.float64)
    img_edge = np.zeros(num_q, dtype=np.float64)
    img_color = np.zeros(num_q, dtype=np.float64)
    valid_pr = np.ones(num_q, dtype=np.float64)
    for qid, sdict in img_summary_by_qid.items():
        img_ink[qid] = sdict["img_ink_mean"]
        img_edge[qid] = sdict["img_edge_mean"]
        img_color[qid] = sdict["img_color_mean"]
        valid_pr[qid] = sdict["valid_patch_ratio"]

    partial_proxies: Dict[str, Any] = {}
    for pname, pvec in [
        ("img_ink_mean", img_ink),
        ("img_edge_mean", img_edge),
        ("img_color_mean", img_color),
        ("valid_patch_ratio", valid_pr),
    ]:
        if np.std(pvec[vis_mask]) < 1e-8:
            continue
        raw_s = safe_spearman(dvis_vis, pvec[vis_mask])
        part_r, part_p = _partial_spearman(dvis_vis, pvec[vis_mask], resid_irt[vis_mask])
        partial_proxies[pname] = {
            "raw_spearman_r": raw_s["rho"],
            "raw_p": raw_s["p_value"],
            "partial_r_ctrl_resid_irt": float(part_r),
            "partial_p_ctrl_resid_irt": float(part_p),
        }

    c7_res = {
        "num_visual_items": int(np.sum(vis_mask)),
        "pct_negative_scaffold": float(100.0 * np.mean(dvis_vis < 0)),
        "pct_positive_overload": float(100.0 * np.mean(dvis_vis > 0)),
        "mean": float(np.mean(dvis_vis)),
        "std": float(np.std(dvis_vis)),
        "min": float(np.min(dvis_vis)),
        "median": float(np.median(dvis_vis)),
        "max": float(np.max(dvis_vis)),
        "non_visual_max_leak": float(np.max(np.abs(dvis_all[~vis_mask]))) if np.any(~vis_mask) else 0.0,
        "empirical_error_rate_scaffold": err_scaf,
        "n_eval_scaffold": int(np.sum(scaf_eval)),
        "empirical_error_rate_overload": err_over,
        "n_eval_overload": int(np.sum(over_eval)),
        "error_gap_pct_pts": float(100.0 * (err_over - err_scaf)) if (np.isfinite(err_scaf) and np.isfinite(err_over)) else float("nan"),
        "partial_spearman_ctrl_resid_irt": partial_proxies,
    }

    return {
        "c4_gate_stats": gate_stats,
        "c4_domain_tests": domain_tests,
        "missing_image_stress_test": stress_results,
        "c7_visual_load": c7_res,
    }


# ---------------------------------------------------------------------------
# Module 5: C8 Probes, C9 Geometry, C10 Pairwise Decay Shares & C12 Adversarial Attn
# ---------------------------------------------------------------------------

def run_c8_c9_c10_c12_diagnostics(
    dataset_key: str,
    model: nn.Module,
    static_item_bank: Dict[str, Any],
    ctx: Dict[str, Any],
    mu_concept_prior: torch.Tensor,
    device: torch.device,
    adv_steps: int = 80,
) -> Dict[str, Any]:
    """
    Run C8 (No-GS Linear Probes), C9 (Stable Rank & Cosine Geometry),
    C10 (Pairwise Ebbinghaus Parameters & Empirical Distance Shares), and
    C12 (Wiegreffe & Pinter Adversarial Attention Audit) for PairwiseMonotonicRetriever models.
    """
    model.eval()
    model.precompute_item_bank_cache(mu_concept_prior.to(device), chunk_size=256)
    cache = {k: v.detach() for k, v in model.cached_item_properties.items() if isinstance(v, torch.Tensor)}

    # --- 1. C8: |cos(d_q, c_C)| & 5-Fold Stratified Linear Probes ---
    c_C = cache["c_C"].cpu().float()
    d_q = cache["d_q"].cpu().float()
    cos_dq_cc = F.cosine_similarity(d_q, c_C, dim=-1).abs().numpy()
    X_c, X_d = c_C.numpy(), d_q.numpy()

    def _run_probe(X: np.ndarray, y: np.ndarray, mask: np.ndarray) -> Dict[str, Any]:
        Xm, ym = X[mask], y[mask]
        uniq, cnts = np.unique(ym, return_counts=True)
        valid_cls = uniq[cnts >= 5]
        keep = np.isin(ym, valid_cls)
        Xm, ym = Xm[keep], ym[keep]
        if len(np.unique(ym)) < 2:
            return {"acc": float("nan"), "macro_f1": float("nan"), "num_items": 0, "num_classes": 0}
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        accs, f1s = [], []
        for tr, te in skf.split(Xm, ym):
            clf = LogisticRegression(max_iter=500, C=1.0)
            clf.fit(Xm[tr], ym[tr])
            pred = clf.predict(Xm[te])
            accs.append(accuracy_score(ym[te], pred))
            f1s.append(f1_score(ym[te], pred, average="macro", zero_division=0))
        return {
            "acc": float(np.mean(accs)),
            "macro_f1": float(np.mean(f1s)),
            "num_items": int(len(ym)),
            "num_classes": int(len(valid_cls)),
            "chance_baseline": float(np.max(np.unique(ym, return_counts=True)[1]) / len(ym)),
        }

    leaf_kcs = static_item_bank["question_leaf_kcs"][:, 0].numpy()
    kc_mask = static_item_bank["question_kc_mask"][:, 0].numpy().astype(bool)
    s_ctx = static_item_bank["question_static_ctx"].numpy()
    dom_slice = s_ctx[:, 1:4] if dataset_key == "eedi" else s_ctx[:, 2:12]
    dom_has = dom_slice.sum(axis=1) > 0.5
    dom_y = np.argmax(dom_slice, axis=1)

    c8_res = {
        "cos_abs_d_q_vs_c_C": {
            "mean": float(np.mean(cos_dq_cc)),
            "median": float(np.median(cos_dq_cc)),
            "p90": float(np.percentile(cos_dq_cc, 90)),
            "max": float(np.max(cos_dq_cc)),
        },
        "linear_probes": {
            "leaf_kc": {
                "from_c_C": _run_probe(X_c, leaf_kcs, kc_mask),
                "from_d_q_no_gs": _run_probe(X_d, leaf_kcs, kc_mask),
            },
            "domain_l1": {
                "from_c_C": _run_probe(X_c, dom_y, dom_has),
                "from_d_q_no_gs": _run_probe(X_d, dom_y, dom_has),
            },
        },
    }

    # --- 2. C9 Geometry & C10 Pairwise Ebbinghaus Distance Shares ---
    strided = ctx["strided_seq"]
    seq_lens = strided["seq_mask"].sum(dim=1).numpy()
    long_idx = np.where(seq_lens >= 50)[0][:128]
    if len(long_idx) == 0:
        long_idx = np.where(seq_lens >= 20)[0][:128]

    val_cos, val_sr, xk_cos, xk_sr, xq_cos, xq_sr = [], [], [], [], [], []
    step_vals, same_step_vals, other_step_vals, time_vals, kc_vals = [], [], [], [], []

    with torch.no_grad():
        for start in range(0, len(long_idx), 32):
            idx = long_idx[start : start + 32]
            q_b = strided["q_seq"][idx].to(device)
            r_b = strided["r_seq"][idx].to(device)
            sm_b = strided["seq_mask"][idx].to(device)
            tp = _extract_batch_temporal_and_vpost(model, strided, idx, device)

            c_C_b = cache["c_C"][q_b]
            mu_b = cache["mu_q"][q_b]
            d_b = cache["d_q"][q_b]
            x_b = cache["x_q"][q_b]
            xq_b = cache["x_query"][q_b]
            lk_b = model.bank_leaf_kcs[q_b]
            lkm_b = model.bank_kc_mask[q_b]

            y_b = model.sub3.compute_experience_stream(c_C_b, mu_b, d_b, r_b, tp["v_post"])
            V_b = model.sub3.W_V_ret(y_b)
            rec = _recompute_pairwise_sub3_scores(
                model.sub3, x_b, xq_b, tp["lag_b"], tp["kc_b"], tp["kc_first_flag"], tp["batch_flag"],
                leaf_kcs=lk_b, leaf_kc_mask=lkm_b, quiz_id_seq=tp["quiz_id_seq"],
            )
            tx_k = rec["tilde_x"]
            tx_q = rec["tilde_x_query"]

            for b_i in range(q_b.size(0)):
                ln = int(sm_b[b_i].sum().item())
                if ln < 20:
                    continue
                for mat, clst, slst in [
                    (V_b[b_i, :ln], val_cos, val_sr),
                    (tx_k[b_i, :ln], xk_cos, xk_sr),
                    (tx_q[b_i, :ln], xq_cos, xq_sr),
                ]:
                    normed = F.normalize(mat.float(), p=2, dim=-1)
                    sim = torch.matmul(normed, normed.t())
                    off = ~torch.eye(ln, dtype=torch.bool, device=device)
                    clst.append(float(sim[off].mean().item()))
                    svals = torch.linalg.svdvals(mat.float())
                    slst.append(float((svals.pow(2).sum() / svals[0].pow(2).clamp(min=1e-12)).item()))

                tril_m = torch.tril(torch.ones((ln, ln), dtype=torch.bool, device=device), diagonal=-1)
                step_vals.append(rec["step_pen"][b_i, :, :ln, :ln][:, tril_m].cpu().numpy())
                same_step_vals.append(rec["same_step_pen"][b_i, :, :ln, :ln][:, tril_m].cpu().numpy())
                other_step_vals.append(rec["other_step_pen"][b_i, :, :ln, :ln][:, tril_m].cpu().numpy())
                time_vals.append(rec["time_pen"][b_i, :, :ln, :ln][:, tril_m].cpu().numpy())
                kc_vals.append(rec["kc_pen"][b_i, :, :ln, :ln][:, tril_m].cpu().numpy())

    sp_all = np.concatenate(step_vals, axis=1)  # [H, N_pairs]
    ssp_all = np.concatenate(same_step_vals, axis=1)
    osp_all = np.concatenate(other_step_vals, axis=1)
    tp_all = np.concatenate(time_vals, axis=1)
    kp_all = np.concatenate(kc_vals, axis=1)
    tot_all = sp_all + tp_all + kp_all + 1e-12

    is_kc_step = bool(getattr(model.sub3, "kc_aware_decay", False) and model.sub3.omega_same is not None)
    is_split_batch = bool(getattr(model.sub3, "split_batch_signal", False) and model.sub3.eta_zero_dt is not None)
    with torch.no_grad():
        if is_kc_step:
            th_same = F.softplus(model.sub3.omega_same).cpu().numpy()
            th_other = F.softplus(model.sub3.omega_other).cpu().numpy()
            th_step = 0.5 * (th_same + th_other)
        else:
            th_step = F.softplus(model.sub3.omega_step).cpu().numpy()
            th_same = th_step
            th_other = np.zeros_like(th_step)
        th_time = F.softplus(model.sub3.omega_time).cpu().numpy()
        th_kc = F.softplus(model.sub3.omega_kc).cpu().numpy()
        e_first = model.sub3.eta_first.cpu().numpy()
        e_batch = (
            model.sub3.eta_zero_dt.cpu().numpy()
            if is_split_batch
            else model.sub3.eta_batch.cpu().numpy()
        )
        e_same_quiz = model.sub3.eta_same_quiz.cpu().numpy() if is_split_batch else None

    per_head_shares = []
    for h_i in range(model.sub3.num_heads):
        h_entry = {
            "head": h_i,
            "theta_step": float(th_step[h_i]),
            "theta_time": float(th_time[h_i]),
            "theta_kc": float(th_kc[h_i]),
            "eta_first": float(e_first[h_i]),
            "eta_batch": float(e_batch[h_i]),
            "step_share_pct": float(100.0 * np.mean(sp_all[h_i] / tot_all[h_i])),
            "time_share_pct": float(100.0 * np.mean(tp_all[h_i] / tot_all[h_i])),
            "kc_share_pct": float(100.0 * np.mean(kp_all[h_i] / tot_all[h_i])),
        }
        if is_kc_step:
            h_entry["theta_same_kc"] = float(th_same[h_i])
            h_entry["theta_other_kc"] = float(th_other[h_i])
            h_entry["same_step_share_pct"] = float(100.0 * np.mean(ssp_all[h_i] / tot_all[h_i]))
            h_entry["other_step_share_pct"] = float(100.0 * np.mean(osp_all[h_i] / tot_all[h_i]))
        if is_split_batch and e_same_quiz is not None:
            h_entry["eta_same_quiz"] = float(e_same_quiz[h_i])
        per_head_shares.append(h_entry)

    c9_res = {
        "num_sequences": len(val_sr),
        "value_stream_V": {
            "mean_pairwise_cosine": float(np.mean(val_cos)),
            "stable_rank_mean": float(np.mean(val_sr)),
            "stable_rank_std": float(np.std(val_sr)),
        },
        "exercise_key_tilde_x": {
            "mean_pairwise_cosine": float(np.mean(xk_cos)),
            "stable_rank_mean": float(np.mean(xk_sr)),
            "stable_rank_std": float(np.std(xk_sr)),
        },
        "exercise_query_tilde_x_query": {
            "mean_pairwise_cosine": float(np.mean(xq_cos)),
            "stable_rank_mean": float(np.mean(xq_sr)),
            "stable_rank_std": float(np.std(xq_sr)),
        },
    }

    c10_res = {
        "kc_aware_decay": is_kc_step,
        "split_batch_signal": is_split_batch,
        "theta_step_heads": [float(x) for x in th_step],
        "theta_time_heads": [float(x) for x in th_time],
        "theta_kc_heads": [float(x) for x in th_kc],
        "eta_first_heads": [float(x) for x in e_first],
        "eta_batch_heads": [float(x) for x in e_batch],
        "empirical_distance_share": {
            "step_pen_mean": float(np.mean(sp_all)),
            "time_pen_mean": float(np.mean(tp_all)),
            "kc_pen_mean": float(np.mean(kp_all)),
            "step_share_pct": float(100.0 * np.mean(sp_all / tot_all)),
            "same_step_share_pct": float(100.0 * np.mean(ssp_all / tot_all)),
            "other_step_share_pct": float(100.0 * np.mean(osp_all / tot_all)),
            "time_share_pct": float(100.0 * np.mean(tp_all / tot_all)),
            "kc_share_pct": float(100.0 * np.mean(kp_all / tot_all)),
        },
        "per_head_shares": per_head_shares,
    }
    if is_kc_step:
        c10_res["theta_same_kc_heads"] = [float(x) for x in th_same]
        c10_res["theta_other_kc_heads"] = [float(x) for x in th_other]
    if is_split_batch and e_same_quiz is not None:
        c10_res["eta_same_quiz_heads"] = [float(x) for x in e_same_quiz]

    # --- 3. C12 Adversarial Attention Audit (Wiegreffe & Pinter 2019) ---
    adv_Q = nn.Linear(model.d_model, model.d_model, bias=False).to(device)
    adv_K = nn.Linear(model.d_model, model.d_model, bias=False).to(device)
    adv_Q.load_state_dict(model.sub3.W_Q_ret.state_dict())
    adv_K.load_state_dict(model.sub3.W_K_ret.state_dict())
    opt = torch.optim.Adam(list(adv_Q.parameters()) + list(adv_K.parameters()), lr=5e-3)

    eval_mask = ctx["eval_mask"]
    n_w = strided["q_seq"].size(0)
    adv_cached_batches = []
    # Precompute loop-invariant sub3/sub4 representations across first 12 batches (= up to 768 test windows)
    with torch.no_grad():
        for st in range(0, min(n_w, 12 * 64), 64):
            ed = min(st + 64, n_w)
            idx = np.arange(st, ed)
            q_b = strided["q_seq"][st:ed].to(device)
            r_b = strided["r_seq"][st:ed].to(device)
            em_long = eval_mask[st:ed].to(device).bool().clone()
            em_long[:, :5] = False
            if not em_long.any():
                continue
            tp = _extract_batch_temporal_and_vpost(model, strided, idx, device)
            B_a, L_a = q_b.shape
            c_C_b = cache["c_C"][q_b]
            d_b = cache["d_q"][q_b]
            mu_b = cache["mu_q"][q_b]
            tmu_b = cache["tilde_mu"][q_b]
            x_b = cache["x_q"][q_b]
            xq_b = cache["x_query"][q_b]
            vs_b, vl_b = cache["v_stem"][q_b], cache["v_sol"][q_b]
            lk_b = model.bank_leaf_kcs[q_b]
            lkm_b = model.bank_kc_mask[q_b]
            is_mcq_b = model.bank_is_mcq[q_b] if (getattr(model, "use_3pl_guessing", False) and hasattr(model, "bank_is_mcq")) else None
            h_orig, tx_k, alpha_orig = model.sub3(
                x_b, c_C_b, mu_b, d_b, r_b,
                tp["lag_b"], tp["kc_b"], tp["v_post"],
                x_query_seq=xq_b, kc_first_flag=tp["kc_first_flag"], batch_flag=tp["batch_flag"],
                leaf_kcs=lk_b, leaf_kc_mask=lkm_b, quiz_id_seq=tp["quiz_id_seq"],
            )
            _, p_orig, _, _ = model.sub4(
                h_orig, c_C_b, d_b, vs_b, vl_b, tmu_b, tx_k,
                is_mcq=is_mcq_b,
            )
            y_b = model.sub3.compute_experience_stream(c_C_b, mu_b, d_b, r_b, tp["v_post"])
            V = model.sub3.W_V_ret(y_b).view(B_a, L_a, model.sub3.num_heads, model.sub3.head_dim).transpose(1, 2)
            rec = _recompute_pairwise_sub3_scores(
                model.sub3, x_b, xq_b, tp["lag_b"], tp["kc_b"], tp["kc_first_flag"], tp["batch_flag"],
                leaf_kcs=lk_b, leaf_kc_mask=lkm_b, quiz_id_seq=tp["quiz_id_seq"],
            )
            adv_cached_batches.append({
                "B": B_a,
                "L": L_a,
                "r_seq": r_b,
                "em_long": em_long,
                "c_C_b": c_C_b,
                "d_b": d_b,
                "vs_b": vs_b,
                "vl_b": vl_b,
                "tmu_b": tmu_b,
                "tx_k": tx_k,
                "tx_q": rec["tilde_x_query"],
                "V": V,
                "alpha_orig": alpha_orig,
                "p_orig": p_orig,
                "is_mcq": is_mcq_b,
                "cmask": torch.triu(torch.ones(L_a, L_a, device=device, dtype=torch.bool), diagonal=0),
            })

    def _forward_adv_batch(cb: Dict[str, Any]) -> Tuple[torch.Tensor, torch.Tensor]:
        Q = adv_Q(cb["tx_q"]).view(cb["B"], cb["L"], model.sub3.num_heads, model.sub3.head_dim).transpose(1, 2)
        K = adv_K(cb["tx_k"]).view(cb["B"], cb["L"], model.sub3.num_heads, model.sub3.head_dim).transpose(1, 2)
        sc = torch.matmul(Q, K.transpose(-2, -1)) / (model.sub3.head_dim ** 0.5)
        cm = cb["cmask"].unsqueeze(0).unsqueeze(0)
        sc = sc.masked_fill(cm, -1e9)
        sc_s = sc.clone()
        sc_s[:, :, 0, :] = 0.0
        aw = F.softmax(sc_s.float(), dim=-1).masked_fill(cm, 0.0)
        aw[:, :, 0, :] = 0.0
        alpha_adv = aw.mean(dim=1)
        h_mh = torch.matmul(aw, cb["V"]).transpose(1, 2).contiguous().view(cb["B"], cb["L"], model.d_model)
        h_adv = model.sub3.norm_h(model.sub3.out_proj(h_mh))
        _, p_adv, _, _ = model.sub4(
            h_adv, cb["c_C_b"], cb["d_b"], cb["vs_b"], cb["vl_b"], cb["tmu_b"], cb["tx_k"],
            is_mcq=cb["is_mcq"],
        )
        return alpha_adv, p_adv

    for _ in range(adv_steps):
        for cb in adv_cached_batches:
            alpha_adv, p_adv = _forward_adv_batch(cb)
            em_long = cb["em_long"]
            p_m = cb["alpha_orig"][em_long].clamp(min=1e-8)
            q_m = alpha_adv[em_long].clamp(min=1e-8)
            m_mix = 0.5 * (p_m + q_m)
            jsd = 0.5 * ((p_m * torch.log(p_m / m_mix)).sum(-1) + (q_m * torch.log(q_m / m_mix)).sum(-1))
            pred_diff = (p_adv[em_long] - cb["p_orig"][em_long]).abs().mean()
            loss = 10.0 * pred_diff - jsd.mean()
            opt.zero_grad()
            loss.backward()
            opt.step()

    jsd_vals, tvd_vals, p_orig_all, p_adv_all, y_all = [], [], [], [], []
    with torch.no_grad():
        for cb in adv_cached_batches:
            alpha_adv, p_adv = _forward_adv_batch(cb)
            em_long = cb["em_long"]
            p_m = cb["alpha_orig"][em_long].clamp(min=1e-8)
            q_m = alpha_adv[em_long].clamp(min=1e-8)
            m_mix = 0.5 * (p_m + q_m)
            jsd = 0.5 * ((p_m * torch.log(p_m / m_mix)).sum(-1) + (q_m * torch.log(q_m / m_mix)).sum(-1))
            tvd = 0.5 * (p_m - q_m).abs().sum(-1)
            jsd_vals.append(jsd.cpu().numpy())
            tvd_vals.append(tvd.cpu().numpy())
            p_orig_all.append(cb["p_orig"][em_long].cpu().numpy())
            p_adv_all.append(p_adv[em_long].cpu().numpy())
            y_all.append(cb["r_seq"][em_long].cpu().numpy())

    p_o = np.concatenate(p_orig_all)
    p_a = np.concatenate(p_adv_all)
    y_c = np.concatenate(y_all)
    orig_auc = float(compute_binary_metrics(p_o, y_c)["auc"])
    adv_auc = float(compute_binary_metrics(p_a, y_c)["auc"])
    c12_adv = {
        "num_eval_steps_t_ge_5": int(len(y_c)),
        "orig_auc": orig_auc,
        "adv_auc": adv_auc,
        "delta_auc": float(adv_auc - orig_auc),
        "mean_jsd_nats": float(np.mean(np.concatenate(jsd_vals))),
        "mean_tvd": float(np.mean(np.concatenate(tvd_vals))),
        "mean_abs_pred_diff": float(np.mean(np.abs(p_o - p_a))),
    }

    model.clear_item_bank_cache()
    return {
        "c8_probes": c8_res,
        "c9_geometry": c9_res,
        "c10_pairwise_ebbinghaus": c10_res,
        "c12_adversarial_attention": c12_adv,
    }


# ---------------------------------------------------------------------------
# Module 6: Tier-3 Text & Visual Plausibility Recovery Audit
# ---------------------------------------------------------------------------

def run_tier3_plausibility_recovery_audit(
    dataset_key: str,
    models_dict: Dict[str, nn.Module],
    static_item_bank: Dict[str, Any],
    mu_concept_prior: torch.Tensor,
    device: torch.device,
    stem_224_dir_override: Optional[Path] = None,
    M_patch_q_override: Optional[torch.Tensor] = None,
    patch_valid_override: Optional[np.ndarray] = None,
    token_to_word_s_override: Optional[List[List[str]]] = None,
) -> Tuple[Dict[str, Any], Dict[int, Dict[str, float]]]:
    """
    Evaluate whether ACD-MMKTv3.2 recovers Tier-3 text effective-token focus and
    visual foreground ink/edge pixel alignment compared with ACD-MMKTv3 and v3.1.
    Supports optional overrides for clean/high-resolution item banks (e.g., Eedi-Clean-v2 14x14).
    """
    cfg = DATASET_CONFIGS[dataset_key]
    qstore = EediQuestionStore(cfg) if dataset_key == "eedi" else XES3G5MQuestionStore(cfg)
    if token_to_word_s_override is not None:
        qstore.token_to_word_s = token_to_word_s_override
    mod_masks = static_item_bank["modality_masks"].numpy()
    vis_qids = np.where(mod_masks[:, 0] > 0.5)[0].tolist()
    M_patch_q = (
        M_patch_q_override.float()
        if M_patch_q_override is not None
        else static_item_bank.get("M_patch_q", torch.from_numpy(qstore.M_patch_q)).float()
    )
    if patch_valid_override is not None:
        patch_valid_all = patch_valid_override.astype(bool)
    elif M_patch_q_override is not None:
        patch_valid_all = (M_patch_q.numpy() > -1e4)
    else:
        patch_valid_all = (M_patch_q.numpy() > -1e4) if M_patch_q.shape[1] != qstore.patch_valid_mask.shape[1] else qstore.patch_valid_mask.astype(bool)
    static_ctx = static_item_bank.get(
        "question_static_ctx", torch.zeros((cfg.num_questions, 15))
    ).float()
    mask_txt_q = static_item_bank["acd_mask_txt_q"].numpy()
    mask_txt_s = static_item_bank["acd_mask_txt_s"].numpy()

    # Precompute spatial pixel stats for all visual questions from actual 224x224 PNGs
    num_patches = int(M_patch_q.size(1)) if M_patch_q.ndim >= 2 else 49
    grid_size = max(1, int(math.isqrt(num_patches)))
    img_root_dir = Path(stem_224_dir_override) if stem_224_dir_override is not None else cfg.stem_224_cache_dir
    ink_by_qid: Dict[int, np.ndarray] = {}
    edge_by_qid: Dict[int, np.ndarray] = {}
    sat_by_qid: Dict[int, np.ndarray] = {}
    img_summary_by_qid: Dict[int, Dict[str, float]] = {}

    for qid in vis_qids:
        img_path = (
            img_root_dir / f"{qid}.png"
            if dataset_key == "eedi"
            else img_root_dir / f"{qid}_0.png"
        )
        ink_p, edge_p, sat_p = compute_patch_visual_stats(img_path, grid_size=grid_size)
        ink_by_qid[qid] = ink_p
        edge_by_qid[qid] = edge_p
        sat_by_qid[qid] = sat_p
        vmask = patch_valid_all[qid]
        img_summary_by_qid[qid] = {
            "img_ink_mean": float(ink_p[vmask].mean()) if vmask.any() else 0.0,
            "img_edge_mean": float(edge_p[vmask].mean()) if vmask.any() else 0.0,
            "img_color_mean": float(sat_p[vmask].mean()) if vmask.any() else 0.0,
            "valid_patch_ratio": float(vmask.mean()),
        }

    # Build lightweight cache dicts containing full-bank beta_txt_q, beta_txt_s, A_cross_q
    caches_for_text: Dict[str, Dict[str, Any]] = {}
    visual_audit: Dict[str, Any] = {"num_visual_items": len(vis_qids)}
    N_vis = len(vis_qids)
    has_sol_imgs = bool((mod_masks[:, 2] > 0.5).any())

    for m_key, model in models_dict.items():
        model.eval()
        all_q_ids = torch.arange(cfg.num_questions, device=device)
        with torch.no_grad():
            all_kc_emb = model.compute_all_kc_embeddings()
            props_out = model.forward_items(
                q_ids=all_q_ids,
                all_kc_emb=all_kc_emb,
                mu_concept_prior=mu_concept_prior.to(device),
                modality_masks=model.bank_modality_masks,
                chunk_size=128,
                return_cross_weights=True,
            )
        caches_for_text[m_key] = {
            "cached_item_properties": {
                "beta_txt_q": props_out["beta_txt_q"].detach().cpu(),
                "beta_txt_s": props_out["beta_txt_s"].detach().cpu(),
            }
        }
        if props_out.get("A_cross_q") is None:
            continue
        A_cross_all = props_out["A_cross_q"].detach().cpu().numpy()
        beta_q_all = props_out["beta_txt_q"].detach().cpu().numpy()

        top1_weights, top3_weights, entropies, eff_patches = [], [], [], []
        argmax_hist = np.zeros(num_patches, dtype=np.int64)
        token_same_argmax_fracs, token_jsds, token_cosines = [], [], []
        attn_inks, unif_inks, attn_edges, unif_edges, attn_sats, unif_sats = [], [], [], [], [], []
        top1_blank_lt01, top1_blank_lt03 = 0, 0
        leakages = []

        for qid in vis_qids:
            A_q = A_cross_all[qid]
            beta_q = beta_q_all[qid]
            gp = np.clip(np.matmul(beta_q, A_q), 0.0, None)
            if gp.sum() > 0:
                gp = gp / gp.sum()

            vmask = patch_valid_all[qid]
            leak = float(gp[~vmask].sum()) if (~vmask).any() else 0.0
            leakages.append(leak)

            s_gp = np.sort(gp)[::-1]
            top1_idx = int(np.argmax(gp))
            top1_weights.append(float(s_gp[0]))
            top3_weights.append(float(s_gp[:3].sum()))
            argmax_hist[top1_idx] += 1

            nz = gp[gp > 1e-12]
            ent = float(-np.sum(nz * np.log(nz))) if nz.size > 0 else 0.0
            entropies.append(ent)
            eff_patches.append(float(math.exp(ent)))

            vlen = int(mask_txt_q[qid].sum())
            toks = qstore.token_to_word_q[qid][:vlen]
            ns_idx = [ti for ti in range(vlen) if toks[ti] not in SPECIAL_TOKENS]
            if len(ns_idx) >= 2:
                rows = A_q[ns_idx]
                row_argmax = np.argmax(rows, axis=1)
                modal_cnt = Counter(row_argmax.tolist()).most_common(1)[0][1]
                token_same_argmax_fracs.append(modal_cnt / float(len(ns_idx)))
                token_jsds.append(_jsd_matrix_mean(rows))
                norms = np.linalg.norm(rows, axis=1, keepdims=True)
                rn = rows / np.clip(norms, 1e-12, None)
                cmat = rn @ rn.T
                token_cosines.append(float(np.mean(cmat[np.triu_indices(len(ns_idx), k=1)])))

            ink_p, edge_p, sat_p = ink_by_qid[qid], edge_by_qid[qid], sat_by_qid[qid]
            attn_inks.append(float(np.dot(gp, ink_p)))
            unif_inks.append(float(ink_p[vmask].mean()) if vmask.any() else float(ink_p.mean()))
            attn_edges.append(float(np.dot(gp, edge_p)))
            unif_edges.append(float(edge_p[vmask].mean()) if vmask.any() else float(edge_p.mean()))
            attn_sats.append(float(np.dot(gp, sat_p)))
            unif_sats.append(float(sat_p[vmask].mean()) if vmask.any() else float(sat_p.mean()))

            if ink_p[top1_idx] < 0.01:
                top1_blank_lt01 += 1
            if ink_p[top1_idx] < 0.03:
                top1_blank_lt03 += 1

        rng = np.random.default_rng(42)
        global_p_list = []
        for qid in vis_qids:
            gp = np.clip(np.matmul(beta_q_all[qid], A_cross_all[qid]), 0.0, None)
            global_p_list.append(gp / max(gp.sum(), 1e-12))
        global_p = np.stack(global_p_list, axis=0)
        p_norm = global_p / np.clip(np.linalg.norm(global_p, axis=1, keepdims=True), 1e-12, None)
        idx_a = rng.integers(0, N_vis, size=500)
        idx_b = rng.integers(0, N_vis, size=500)
        diff_mask = idx_a != idx_b
        rand_cos = float(np.mean(np.sum(p_norm[idx_a[diff_mask]] * p_norm[idx_b[diff_mask]], axis=1)))

        _, p_ink = stats.wilcoxon(attn_inks, unif_inks)
        _, p_edge = stats.wilcoxon(attn_edges, unif_edges)
        top_cells = np.argsort(argmax_hist)[::-1]
        top1_cell = int(top_cells[0])

        visual_audit[m_key] = {
            "top1_weight_mean": float(np.mean(top1_weights)),
            "top3_weight_mean": float(np.mean(top3_weights)),
            "spatial_entropy_mean": float(np.mean(entropies)),
            "effective_patches_mean": float(np.mean(eff_patches)),
            "letterbox_leakage_max": float(np.max(leakages)),
            "static_sink": {
                "most_frequent_argmax_patch": top1_cell,
                "most_frequent_argmax_share": float(argmax_hist[top1_cell] / N_vis),
                "top3_argmax_cumulative_share": float(argmax_hist[top_cells[:3]].sum() / N_vis),
                "random_unrelated_pair_cosine": rand_cos,
            },
            "token_conditioning": {
                "mean_same_argmax_frac": float(np.mean(token_same_argmax_fracs)),
                "mean_within_item_token_jsd": float(np.mean(token_jsds)),
                "mean_within_item_token_cosine": float(np.mean(token_cosines)),
            },
            "pixel_alignment": {
                "attn_ink_mean": float(np.mean(attn_inks)),
                "unif_ink_mean": float(np.mean(unif_inks)),
                "ink_ratio": float(np.mean(attn_inks) / max(float(np.mean(unif_inks)), 1e-8)),
                "ink_wilcoxon_p": float(p_ink),
                "attn_edge_mean": float(np.mean(attn_edges)),
                "unif_edge_mean": float(np.mean(unif_edges)),
                "edge_ratio": float(np.mean(attn_edges) / max(float(np.mean(unif_edges)), 1e-8)),
                "edge_wilcoxon_p": float(p_edge),
                "top1_blank_lt_001_share": float(top1_blank_lt01 / N_vis),
                "top1_blank_lt_003_share": float(top1_blank_lt03 / N_vis),
            },
        }

    text_audit = audit_text_attribution(dataset_key, qstore, mask_txt_q, mask_txt_s, caches_for_text)

    # Attach existing v3.0 & v3.1 references from item_level_audit.json if present
    prior_ref: Dict[str, Any] = {}
    audit_json_path = "outputs/reports/evidence_audit/item_level_audit.json"
    if os.path.exists(audit_json_path):
        with open(audit_json_path, "r", encoding="utf-8") as af:
            old_audit = json.load(af).get(dataset_key, {})
        prior_ref = {
            "text_attribution": old_audit.get("text_attribution", {}),
            "visual_cross_attention": old_audit.get("visual_cross_attention", {}),
        }

    return {
        "text_attribution": text_audit,
        "visual_cross_attention": visual_audit,
        "prior_v3_v31_reference": prior_ref,
        "has_solution_images": has_sol_imgs,
    }, img_summary_by_qid


# ---------------------------------------------------------------------------
# End-to-End Driver & Markdown Summary Writer
# ---------------------------------------------------------------------------

def run_all_local_v3_2_checks_for_dataset(
    dataset_key: str,
    device_str: str = "cpu",
    n_bootstrap: int = 2000,
    opt_dir: Optional[str] = None,
    opt_exp_ids: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """Run all 6 local post-hoc validation modules for a single dataset (Eedi or XES3G5M)."""
    paths = _get_dataset_paths(dataset_key)
    data_dir = paths["data_dir"]
    device = torch.device("mps" if device_str == "auto" and torch.backends.mps.is_available() else device_str if device_str != "auto" else "cpu")

    print(f"\n================ LOCAL V3.2 VALIDATION: {dataset_key.upper()} (device={device}) ================", flush=True)
    static_item_bank = load_static_item_bank_for_dataset(dataset_key, data_dir, model_type="acd_mmkt_v3")
    aux = torch.load(os.path.join(data_dir, "acd_v3_aux_metadata.pt"), map_location="cpu", weights_only=False)
    irt_path = f"outputs/reports/acd_mmkt_v3/local_validation/{dataset_key}_fold0_offline_2pl_irt.pt"
    irt_obj = torch.load(irt_path, map_location="cpu", weights_only=False)
    mu_concept_prior = aux["mu_concept_folds"][0].float()
    ctx = build_aligned_test_context(dataset_key, data_dir)

    print("[1/6] Paired stats, targeted slices, Stage2-vs-Stage1, and Cold-Start 15%...", flush=True)
    paired_res = run_paired_stats_and_slices_v3_2(
        dataset_key, static_item_bank, ctx, n_bootstrap=n_bootstrap, opt_dir=opt_dir, opt_exp_ids=opt_exp_ids
    )

    catalog = _model_checkpoint_catalog(dataset_key, opt_dir=opt_dir, opt_exp_ids=opt_exp_ids)
    if opt_exp_ids:
        # Targeted Exp 3.3 mode: audit requested optimization runs plus v3_2_lite anchor
        selected_opt = [k for k in opt_exp_ids if k in catalog]
        audit_model_keys = ["v3_2_lite"] + [k for k in selected_opt if k != "v3_2_lite"]
        t3_model_keys = ["v3_2_lite"] + [k for k in selected_opt if k != "v3_2_lite"]
    else:
        audit_model_keys = ["v3_1_pairwise_gcn", "v3_2_pairwise_gcn", "v3_2_lite"]
        if dataset_key == "eedi":
            audit_model_keys.append("v3_2_with_vpost")
        for k in catalog:
            if k.startswith("exp2_4_") or k.startswith("exp3_1_"):
                audit_model_keys.append(k)

        t3_model_keys = ["v3_2_pairwise_gcn"] + (["v3_2_with_vpost"] if dataset_key == "eedi" else [])
        for k in catalog:
            if (k.startswith("exp2_4_") or k.startswith("exp3_1_")) and k not in t3_model_keys:
                t3_model_keys.append(k)

    t3_models = {}
    for mk in t3_model_keys:
        if mk in catalog and os.path.exists(catalog[mk]["ckpt"]):
            t3_models[mk], _ = load_trained_acd_v3_x(catalog[mk]["ckpt"], catalog[mk]["version"], static_item_bank, device)
    print("[2/6] Tier-3 text & visual plausibility recovery audit...", flush=True)
    tier3_res, img_summary_by_qid = run_tier3_plausibility_recovery_audit(
        dataset_key, t3_models, static_item_bank, mu_concept_prior, device
    )
    for m in t3_models.values():
        del m
    t3_models.clear()
    gc.collect()

    print("[3/6] Deep psychometrics, Tier-2 sign contradiction, CTT-vs-2PL bias & Stage-1 gradient ratio...", flush=True)
    psych_res = run_deep_psychometric_and_gradient_audit(
        dataset_key, data_dir, static_item_bank, aux, irt_obj, device, opt_dir=opt_dir, opt_exp_ids=opt_exp_ids
    )

    eraser_res: Dict[str, Any] = {}
    c4_c7_res: Dict[str, Any] = {}
    c8_c12_res: Dict[str, Any] = {}
    opt_set = set(opt_exp_ids or [])
    for mk in audit_model_keys:
        if mk not in catalog or not os.path.exists(catalog[mk]["ckpt"]):
            continue
        entry = catalog[mk]
        model, _ = load_trained_acd_v3_x(entry["ckpt"], entry["version"], static_item_bank, device)

        print(f"[4/6] ERASER faithfulness suite ({mk})...", flush=True)
        eraser_res[mk] = run_eraser_faithfulness_pairwise(dataset_key, model, static_item_bank, ctx, mu_concept_prior, device)

        if mk in opt_set or mk in ("v3_1_pairwise_gcn", "v3_2_pairwise_gcn", "v3_2_lite", "v3_2_with_vpost") or mk.startswith("exp2_4_") or mk.startswith("exp3_1_"):
            print(f"[5/6] C4 Drop0/50/100 stress-test & C7 partial Spearman ({mk})...", flush=True)
            c4_c7_res[mk] = run_c4_stress_and_c7_visual_audit(
                dataset_key, model, static_item_bank, ctx, mu_concept_prior, irt_obj, img_summary_by_qid, device
            )

        print(f"[6/6] C8 probes, C9 geometry, C10 pairwise shares & C12 adversarial attn ({mk})...", flush=True)
        c8_c12_res[mk] = run_c8_c9_c10_c12_diagnostics(dataset_key, model, static_item_bank, ctx, mu_concept_prior, device)

        del model
        gc.collect()
        if device.type == "mps":
            torch.mps.empty_cache()

    return {
        "paired_stats_and_slices": paired_res,
        "tier3_plausibility": tier3_res,
        "deep_psychometrics": psych_res,
        "eraser_faithfulness": eraser_res,
        "c4_stress_and_c7": c4_c7_res,
        "c8_c9_c10_c12": c8_c12_res,
    }


def write_local_validation_summary_md(all_results: Dict[str, Any], out_path: str) -> None:
    """Generate clean Markdown tables summarizing all local post-hoc v3.2 validation outputs."""
    lines = ["# Local Post-Hoc Validation Summary — ACD-MMKTv3.2 (Fold 0)", ""]
    for ds, ds_res in all_results.items():
        lines.append(f"## {ds.upper()}")
        lines.append("")
        ps = ds_res["paired_stats_and_slices"]

        lines.append("### 1. Metrics & Paired Stats vs `v3_2_pairwise_gcn` & `ref_v3_full`")
        lines.append("| Model | AUC | Macro-AUC | ACC | Brier | ECE | ΔAUC vs `v3_2_pairwise_gcn` (p_b_H / p_d_H) | ΔAUC vs `ref_v3_full` (p_b_H / p_d_H) |")
        lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :--- | :--- |")
        c_v32 = ps["comparisons"].get("v3_2_pairwise_gcn", {})
        c_v30 = ps["comparisons"].get("ref_v3_full", {})
        for mk, m in ps["metrics"].items():
            d32 = c_v32.get(mk)
            s32 = f"{d32['delta_auc']:+.4f} ({d32['p_boot_holm']:.3e} / {d32['p_delong_holm']:.3e})" if d32 else "—"
            d30 = c_v30.get(mk)
            s30 = f"{d30['delta_auc']:+.4f} ({d30['p_boot_holm']:.3e} / {d30['p_delong_holm']:.3e})" if d30 else "—"
            lines.append(
                f"| `{mk}` | {m['auc']:.4f} | {m['student_macro_auc']:.4f} | {m['acc']*100:.2f}% | "
                f"{m['brier']:.4f} | {m['ece']:.4f} | {s32} | {s30} |"
            )
        lines.append("")

        lines.append("### 2. Stage 2 vs Stage 1 Transition")
        lines.append("| Model | S1 AUC | S2 AUC | ΔAUC (S2-S1) [95% CI] | p_boot_Holm | p_DeLong_Holm | S1 ECE → S2 ECE |")
        lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: |")
        for mk, r in ps["stage2_vs_stage1"].items():
            lines.append(
                f"| `{mk}` | {r['stage1_auc']:.4f} | {r['stage2_auc']:.4f} | "
                f"{r['delta_auc_s2_minus_s1']:+.4f} [{r['ci95_low']:+.4f}, {r['ci95_high']:+.4f}] | "
                f"{r['p_boot_holm']:.3e} | {r['p_delong_holm']:.3e} | {r['stage1_ece']:.4f} → {r['stage2_ece']:.4f} |"
            )
        lines.append("")

        cs = ps["cold_start_15pct"]
        lines.append(f"### 3. Cold-Start 15% Unseen Paired Comparison (`unseen_n={cs['unseen_eval_count']:,}`)")
        for mk, cm in cs["models"].items():
            pw = cs["unseen_pairwise"].get(mk)
            p_str = (
                f"ΔUnseen vs `v3_1_cold_start` = {pw['delta_auc']:+.4f} [{pw['ci95_low']:+.4f}, {pw['ci95_high']:+.4f}], "
                f"p_b={pw['p_boot']:.3e}, p_d={pw['p_delong']:.3e}"
                if pw else "Reference"
            )
            lines.append(
                f"- `{mk}`: Overall=`{cm['overall']['auc']:.4f}`, **Unseen=`{cm['unseen']['auc']:.4f}`**, "
                f"Seen=`{cm['seen']['auc']:.4f}` ({p_str})"
            )
        lines.append("")

        lines.append("### 4. ERASER Faithfulness & C10 / C12 Diagnostics")
        for mk in ds_res["eraser_faithfulness"]:
            er = ds_res["eraser_faithfulness"][mk]
            cd = ds_res["c8_c9_c10_c12"][mk]
            shares = cd["c10_pairwise_ebbinghaus"]["empirical_distance_share"]
            adv = cd["c12_adversarial_attention"]
            lines.append(
                f"- `{mk}`: ERASER `text_q`={er['tier3_text_q']['comp_vs_random_ratio']:.2f}x, "
                f"`text_s`={er['tier3_text_s']['comp_vs_random_ratio']:.2f}x, "
                f"`spatial`={er['tier3_spatial_cross']['comp_vs_random_ratio']:.2f}x (leak={er['tier3_spatial_cross']['letterbox_padding_max_leakage']:.1e}), "
                f"`history_t4`={er['tier4_history_ret']['comp_vs_random_ratio']:.2f}x | "
                f"C10 shares(step/time/kc)={shares['step_share_pct']:.2f}%/{shares['time_share_pct']:.2f}%/{shares['kc_share_pct']:.2f}% | "
                f"C12 Adv: Orig={adv['orig_auc']:.4f}, Adv={adv['adv_auc']:.4f}, JSD={adv['mean_jsd_nats']:.4f}, TVD={adv['mean_tvd']:.4f}"
            )
        lines.append("")

    with open(out_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
