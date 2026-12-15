"""
Local Post-Hoc Comprehensive Validation Suite for ACD-MMKTv3 (XES3G5M & Eedi).

Executes all non-training diagnostic, psychometric, statistical, geometric,
counterfactual, and ERASER faithfulness audits on trained checkpoints and
processed datasets without launching any neural model training:
1. Statistical & Calibration Audit (7 metrics, Nadeau-Bengio 5-fold t-test,
   Student-Clustered Bootstrap 2000 reps, DeLong, Holm-Bonferroni, MDE, all strata).
2. Offline 2PL-IRT Calibration (strictly on Fold-0 Train split) & C6/C11/C13 audits,
   including Eedi Task 3 50-pair binomial test and empirical gradient-ratio paradox.
3. C12 Exact Total-Derivative Monotonicity Audit & Counterfactual Perturbation Sweep.
4. C4 Cognitive Gate (bar_lambda_q) Domain Separation & Forced Missing-Image Stress Test.
5. C7 Signed Visual Cognitive Load (Delta_mu_vis) Construct Audit & Blind Teacher Sheet.
6. C8 Gram-Schmidt Geometry & Concept-Leakage Linear Probing.
7. C9 & C10 Representation Stable Rank / Cosine Similarity & Ebbinghaus Decay Audit.
8. C2, C3, C9, C12 ERASER Faithfulness Suite (Comprehensiveness, Sufficiency, AOPC).
9. C1 Eedi VLM Visual-Summary Overlap & Tier-1 Memory Scaling Audit.
"""

from __future__ import annotations

import csv
import json
import math
import os
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import scipy.stats as stats
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedKFold

from src.data.dataset_router import (
    get_dataloaders_for_dataset,
    load_acd_v3_fold_metadata,
    load_static_item_bank_for_dataset,
)
from src.data.eedi_dataset import EediDataset, build_eedi_test_strided_windows, collate_eedi
from src.data.xes3g5m_dataset import XES3G5MDataset, build_test_strided_windows, collate_xes3g5m
from src.evaluation.benchmark_statistics import (
    StudentClusterBootstrap,
    compute_binary_metrics,
    delong_pairwise_tests,
    holm_bonferroni,
    paired_fold_tests,
    student_macro_auc,
)
from src.evaluation.eedi_test_context import EediTestContext, evaluate_task3_expert_pairs
from src.models.mmkt.acd_mmkt_v3 import ACDMMKTv3
from src.training.losses import ACDMMKTv3Loss


# ---------------------------------------------------------------------------
# General Helpers
# ---------------------------------------------------------------------------

def resolve_local_device(device_str: str = "cpu") -> torch.device:
    """Resolve compute device for local inference and statistical fitting."""
    if device_str == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda:0")
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    return torch.device(device_str)


def cliffs_delta(x: np.ndarray, y: np.ndarray) -> float:
    """Compute non-parametric Cliff's delta effect size P(x > y) - P(x < y)."""
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if len(x) == 0 or len(y) == 0:
        return float("nan")
    # Vectorized dominance matrix for moderate sample sizes
    diff = x[:, None] - y[None, :]
    gt = float(np.sum(diff > 0))
    lt = float(np.sum(diff < 0))
    return (gt - lt) / float(len(x) * len(y))


def safe_spearman(x: np.ndarray, y: np.ndarray) -> Dict[str, float]:
    """Compute Spearman correlation and p-value safely."""
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    valid = np.isfinite(x) & np.isfinite(y)
    if np.sum(valid) < 5 or np.std(x[valid]) < 1e-12 or np.std(y[valid]) < 1e-12:
        return {"rho": float("nan"), "p_value": float("nan"), "n": int(np.sum(valid))}
    res = stats.spearmanr(x[valid], y[valid])
    return {"rho": float(res.statistic), "p_value": float(res.pvalue), "n": int(np.sum(valid))}


def safe_pearson(x: np.ndarray, y: np.ndarray) -> Dict[str, float]:
    """Compute Pearson correlation and p-value safely."""
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    valid = np.isfinite(x) & np.isfinite(y)
    if np.sum(valid) < 5 or np.std(x[valid]) < 1e-12 or np.std(y[valid]) < 1e-12:
        return {"r": float("nan"), "p_value": float("nan"), "n": int(np.sum(valid))}
    r, p = stats.pearsonr(x[valid], y[valid])
    return {"r": float(r), "p_value": float(p), "n": int(np.sum(valid))}


def load_trained_acd_v3(
    ckpt_path: str,
    static_item_bank: Dict[str, Any],
    device: torch.device,
) -> Tuple[ACDMMKTv3, Dict[str, Any]]:
    """Instantiate ACDMMKTv3 from checkpoint model_cfg and load weights strictly."""
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    mcfg = ckpt.get("model_cfg", {})
    model = ACDMMKTv3(
        static_item_bank=static_item_bank,
        d_raw_txt=int(mcfg.get("d_raw_txt", 768)),
        d_raw_img=int(mcfg.get("d_raw_img", 768)),
        d_model=int(mcfg.get("d_model", 128)),
        num_heads=int(mcfg.get("num_heads", 4)),
        max_seq_len=int(mcfg.get("max_seq_len", 200)),
        dropout=float(mcfg.get("dropout", 0.15)),
        p_drop=float(mcfg.get("p_visual_drop", mcfg.get("p_drop", 0.15))),
        hgnn_layers=int(mcfg.get("hgnn_layers", 2)),
        gamma_vis=float(mcfg.get("gamma_vis", 1.5)),
        delta_a=float(mcfg.get("delta_a", 0.1)),
        use_solution=bool(mcfg.get("use_solution", True)),
        use_visual=bool(mcfg.get("use_visual", True)),
        use_multimodal=bool(mcfg.get("use_multimodal", True)),
        unanchored_concept=bool(mcfg.get("unanchored_concept", False)),
        polluted_experience_attn=bool(mcfg.get("polluted_experience_attn", False)),
        use_deep_irt=bool(mcfg.get("use_deep_irt", True)),
        use_hypergraph=bool(mcfg.get("use_hypergraph", True)),
        use_gram_schmidt=bool(mcfg.get("use_gram_schmidt", True)),
        post_diag_mode=str(mcfg.get("post_diag_mode", "none")),
    )
    model.load_state_dict(ckpt["model_state_dict"], strict=True)
    model.to(device)
    model.eval()
    return model, ckpt


def build_aligned_test_context(dataset_key: str, data_dir: str) -> Dict[str, Any]:
    """
    Build fast, exact test interaction metadata aligned 1-to-1 with saved test_predictions.npy.
    """
    if dataset_key == "eedi":
        ctx = EediTestContext(processed_dir=data_dir, test_split="unified", test_stride=100)
        seq_raw = torch.load(os.path.join(data_dir, "sequences_test.pt"), map_location="cpu")
        sidecar_p = os.path.join(data_dir, "quiz_id_sidecar_test.pt")
        if os.path.exists(sidecar_p) and "quiz_id_seq" not in seq_raw:
            seq_raw["quiz_id_seq"] = torch.load(sidecar_p, map_location="cpu")["quiz_id_seq"]
        strided, eval_mask = build_eedi_test_strided_windows(seq_raw, max_seq_len=200, stride=100)
        em = eval_mask.bool()
        lag_days = torch.expm1(strided["norm_delta_t_lag"][em] * 16.11809565).numpy() / 86400.0
        kc_days = torch.expm1(strided["norm_delta_t_kc"][em] * 16.11809565).numpy() / 86400.0
        batch_flag = strided["batch_flag"][em].numpy()
        kc_first = strided["kc_first_flag"][em].numpy()
        strata = ctx.strata_masks()
        strata["long_gap_1d"] = lag_days >= 1.0
        strata["long_gap_7d"] = lag_days >= 7.0
        strata["kc_gap_7d"] = (kc_days >= 7.0) & (kc_first < 0.5)
        return {
            "targets": ctx.targets,
            "q_ids": ctx.q_ids,
            "student_index": ctx.student_index,
            "num_students": int(ctx.student_index.max()) + 1,
            "strata": strata,
            "strided_seq": strided,
            "eval_mask": em,
            "batch_flag": batch_flag,
            "kc_first_flag": kc_first,
        }

    # XES3G5M fast reconstruction directly from sequences_test.pt + static_item_bank + aux
    seq_raw = torch.load(os.path.join(data_dir, "sequences_test.pt"), map_location="cpu")
    strided, eval_mask = build_test_strided_windows(seq_raw, max_seq_len=200, stride=100)
    em = eval_mask.bool()
    targets = strided["r_seq"][em].numpy().astype(np.int64)
    q_ids = strided["q_seq"][em].numpy().astype(np.int64)
    uid_grid = strided["uid_seq"].unsqueeze(1).expand_as(em)
    uids = uid_grid[em].numpy().astype(np.int64)
    _, student_index = np.unique(uids, return_inverse=True)
    student_index = student_index.astype(np.int64)

    # Previous-step response within the strided window (step t-1 is guaranteed valid since eval starts >= 1)
    r_prev_2d = torch.zeros_like(strided["r_seq"])
    r_prev_2d[:, 1:] = strided["r_seq"][:, :-1]
    prev_r = r_prev_2d[em].numpy().astype(np.int64)

    bank = torch.load(os.path.join(data_dir, "mg_static_item_bank.pt"), map_location="cpu")
    mod_masks = bank["modality_masks"].numpy()
    kc_counts = bank["question_kc_mask"].sum(dim=1).numpy()

    aux = torch.load(os.path.join(data_dir, "acd_v3_aux_metadata.pt"), map_location="cpu", weights_only=False)
    n_q_all = aux["N_q_folds"][0].numpy()
    # Full train+val counts estimated as sum over folds? Better: N_q_folds[0] * 5/4 or directly use Fold 0 train count
    train_q_cnt = n_q_all[q_ids]

    # XES3G5M delta_t_lag is normalized in [0, 1] via ln(1+dt)/ln(1+1e7); delta_t_kc is ln(1+dt_kc) or -1
    norm_lag = np.clip(strided["delta_t_lag"][em].numpy(), 0.0, 1.0)
    raw_kc = strided["delta_t_kc"][em].numpy()
    kc_first = (raw_kc < 0).astype(np.float32)
    lag_days = np.expm1(norm_lag * math.log1p(1e7)) / 86400.0
    kc_days = np.where(raw_kc >= 0, np.expm1(np.clip(raw_kc, 0.0, 20.0)) / 86400.0, -1.0)
    batch_flag = strided["batch_flag"][em].numpy()

    m_img_q = mod_masks[q_ids, 0] > 0.5
    m_img_s = mod_masks[q_ids, 2] > 0.5
    n_kc_q = kc_counts[q_ids]
    s_ctx_np = bank["question_static_ctx"].numpy()
    is_mcq_q = s_ctx_np[q_ids, 1] > 0.5

    strata = {
        "overall": np.ones(len(targets), dtype=bool),
        "q_stem_image": m_img_q,
        "q_text_only": ~m_img_q,
        "q_solution_image": m_img_s,
        "is_mcq": is_mcq_q,
        "fill_blank": ~is_mcq_q,
        "after_error": prev_r == 0,
        "after_correct": prev_r == 1,
        "freq_rare_le10": train_q_cnt <= 10,
        "freq_medium_11_100": (train_q_cnt > 10) & (train_q_cnt <= 100),
        "freq_frequent_gt100": train_q_cnt > 100,
        "single_kc": n_kc_q == 1,
        "multi_kc": n_kc_q >= 2,
        "batch_submit": batch_flag > 0.5,
        "non_batch": batch_flag <= 0.5,
        "long_gap_1d": lag_days >= 1.0,
        "long_gap_7d": lag_days >= 7.0,
        "kc_first_exposure": kc_first > 0.5,
        "kc_gap_7d": (kc_days >= 7.0) & (kc_first < 0.5),
    }
    return {
        "targets": targets,
        "q_ids": q_ids,
        "student_index": student_index,
        "num_students": int(student_index.max()) + 1,
        "strata": strata,
        "strided_seq": strided,
        "eval_mask": em,
        "batch_flag": batch_flag,
        "kc_first_flag": kc_first,
    }


# ---------------------------------------------------------------------------
# 1. Statistical & Calibration Audit
# ---------------------------------------------------------------------------

def run_statistical_calibration_audit(
    dataset_key: str,
    data_dir: str,
    ckpt_root: str,
    ctx: Dict[str, Any],
    n_bootstrap: int = 2000,
) -> Dict[str, Any]:
    """
    Compute 7-metric calibration & performance suite, Nadeau-Bengio corrected 5-fold t-tests,
    Student-Clustered Paired Bootstrap, DeLong tests, Holm-Bonferroni corrections, and
    stratified metrics across all available models and folds.
    """
    targets = ctx["targets"]
    student_index = ctx["student_index"]
    strata = ctx["strata"]

    pykt_ckpt_root = f"outputs/checkpoints/pykt_baselines/{dataset_key}"
    model_specs = {
        "full": (ckpt_root, "acd_mmkt_v3_full_5fold/acd_mmkt_v3_fold{fold}", "test_predictions.npy"),
        "ab3_wo_visual": (ckpt_root, "acd_mmkt_v3_ablation3_wo_visual_5fold/acd_mmkt_v3_fold{fold}", "test_predictions.npy"),
        "ab2_wo_solution": (ckpt_root, "acd_mmkt_v3_ablation2_wo_solution_5fold/acd_mmkt_v3_fold{fold}", "test_predictions.npy"),
        "ab1_pure_kc": (ckpt_root, "acd_mmkt_v3_ablation1_wo_all_multimodal_5fold/acd_mmkt_v3_fold{fold}", "test_predictions.npy"),
        "dkt": (pykt_ckpt_root, "dkt/dkt_fold{fold}", "test_preds.npy"),
        "dkvmn": (pykt_ckpt_root, "dkvmn/dkvmn_fold{fold}", "test_preds.npy"),
        "sakt": (pykt_ckpt_root, "sakt/sakt_fold{fold}", "test_preds.npy"),
    }

    fold_preds: Dict[str, List[np.ndarray]] = {}
    fold_metrics: Dict[str, List[Dict[str, float]]] = {}
    ens_preds: Dict[str, np.ndarray] = {}
    ens_metrics: Dict[str, Dict[str, float]] = {}

    for mkey, (base_root, pat, fname) in model_specs.items():
        preds_list = []
        m_list = []
        for f in range(5):
            fpath = os.path.join(base_root, pat.format(fold=f), fname)
            if not os.path.exists(fpath):
                continue
            p = np.load(fpath).astype(np.float64).reshape(-1)
            assert len(p) == len(targets), f"Length mismatch for {fpath}: {len(p)} vs {len(targets)}"
            bm = compute_binary_metrics(p, targets, num_ece_bins=15)
            sm = student_macro_auc(p, targets, student_index)
            bm["student_macro_auc"] = sm["macro_auc"]
            preds_list.append(p)
            m_list.append(bm)
        if len(preds_list) == 5:
            fold_preds[mkey] = preds_list
            fold_metrics[mkey] = m_list
            ep = np.mean(np.stack(preds_list, axis=0), axis=0)
            ens_preds[mkey] = ep
            ebm = compute_binary_metrics(ep, targets, num_ece_bins=15)
            esm = student_macro_auc(ep, targets, student_index)
            ebm["student_macro_auc"] = esm["macro_auc"]
            ens_metrics[mkey] = ebm

    # Summarize 5-fold Mean +- Std + Fold 0
    summary_table = {}
    for mkey, m_list in fold_metrics.items():
        summary_table[mkey] = {
            "fold0": m_list[0],
            "ensemble": ens_metrics[mkey],
            "mean_5fold": {
                k: float(np.mean([m[k] for m in m_list]))
                for k in ("auc", "acc", "rmse", "log_loss", "brier", "ece", "student_macro_auc")
            },
            "std_5fold": {
                k: float(np.std([m[k] for m in m_list], ddof=1))
                for k in ("auc", "acc", "rmse", "log_loss", "brier", "ece", "student_macro_auc")
            },
        }

    # Nadeau-Bengio corrected 5-fold paired t-test (t_NB = (2/3) * t_raw for 5-fold overlap 4/5)
    nb_tests = {}
    raw_p_nb = {}
    full_aucs = [m["auc"] for m in fold_metrics["full"]]
    for mkey in fold_metrics:
        if mkey == "full":
            continue
        other_aucs = [m["auc"] for m in fold_metrics[mkey]]
        pf = paired_fold_tests(full_aucs, other_aucs)
        t_raw = pf["t_statistic"]
        t_nb = (2.0 / 3.0) * t_raw
        p_nb = float(2.0 * stats.t.sf(abs(t_nb), df=4)) if np.isfinite(t_nb) else 1.0
        raw_p_nb[mkey] = p_nb
        nb_tests[mkey] = {
            "delta_auc_mean": pf["mean_diff"],
            "std_diff": pf["std_diff"],
            "t_raw": t_raw,
            "p_raw": pf["p_value_ttest"],
            "t_nadeau_bengio": float(t_nb),
            "p_nadeau_bengio": p_nb,
        }
    holm_nb = holm_bonferroni(raw_p_nb)
    for mkey, padj in holm_nb.items():
        nb_tests[mkey]["p_nadeau_bengio_holm"] = float(padj)

    # Student-Clustered Bootstrap (2000 reps) + DeLong on Fold 0 and Ensemble
    def _run_boot_and_delong(preds_dict: Dict[str, np.ndarray], point_dict: Dict[str, Dict[str, float]]) -> Dict[str, Any]:
        boot = StudentClusterBootstrap(
            preds_by_model=preds_dict,
            targets=targets,
            student_index=student_index,
            num_replicates=n_bootstrap,
            seed=2026,
        )
        reps = boot.run()
        boot_sum = boot.summarize(reps, point_dict, alpha=0.05)
        delong = delong_pairwise_tests(preds_dict, targets)

        # Extract pairwise vs full and apply Holm-Bonferroni
        vs_full = {}
        p_boot_map = {}
        p_delong_map = {}
        for pair_key, row in boot_sum["pairwise"].items():
            if row["model_a"] == "full" or row["model_b"] == "full":
                other = row["model_b"] if row["model_a"] == "full" else row["model_a"]
                sign = 1.0 if row["model_a"] == "full" else -1.0
                d_row = delong[pair_key]
                p_boot_map[other] = float(row["p_value_auc"])
                p_delong_map[other] = float(d_row["p_value"])
                boot_se = float(np.std(reps["full"][:, 0] - reps[other][:, 0], ddof=1))
                vs_full[other] = {
                    "delta_auc_full_minus_other": float(sign * row["delta_auc"]),
                    "boot_ci95_low": float(sign * row["delta_auc_ci_low"] if sign > 0 else -row["delta_auc_ci_high"]),
                    "boot_ci95_high": float(sign * row["delta_auc_ci_high"] if sign > 0 else -row["delta_auc_ci_low"]),
                    "boot_se_diff": boot_se,
                    "empirical_mde_80pct_power": float(2.80 * boot_se),
                    "p_boot": float(row["p_value_auc"]),
                    "delong_se": float(d_row["se"]),
                    "delong_z": float(sign * d_row["z"]),
                    "p_delong": float(d_row["p_value"]),
                }
        hb_boot = holm_bonferroni(p_boot_map)
        hb_delong = holm_bonferroni(p_delong_map)
        for other in vs_full:
            vs_full[other]["p_boot_holm"] = float(hb_boot[other])
            vs_full[other]["p_delong_holm"] = float(hb_delong[other])
        return {"per_model": boot_sum["per_model"], "vs_full": vs_full}

    fold0_preds_dict = {k: v[0] for k, v in fold_preds.items()}
    fold0_point_dict = {k: v[0] for k, v in fold_metrics.items()}
    boot_delong_fold0 = _run_boot_and_delong(fold0_preds_dict, fold0_point_dict)
    boot_delong_ens = _run_boot_and_delong(ens_preds, ens_metrics)

    # Stratified metrics (Ensemble & Fold 0) across all strata masks
    strata_results = {}
    for s_name, s_mask in strata.items():
        n_s = int(np.sum(s_mask))
        if n_s < 10:
            strata_results[s_name] = {"num_samples": n_s, "skipped": True}
            continue
        y_s = targets[s_mask]
        row_s = {"num_samples": n_s, "pos_rate": float(np.mean(y_s)), "ensemble": {}, "fold0": {}}
        for mkey in ens_preds:
            row_s["ensemble"][mkey] = compute_binary_metrics(ens_preds[mkey][s_mask], y_s, num_ece_bins=15)
            row_s["fold0"][mkey] = compute_binary_metrics(fold0_preds_dict[mkey][s_mask], y_s, num_ece_bins=15)
        strata_results[s_name] = row_s

    return {
        "summary_table": summary_table,
        "nadeau_bengio_5fold": nb_tests,
        "bootstrap_delong_fold0": boot_delong_fold0,
        "bootstrap_delong_ensemble": boot_delong_ens,
        "strata": strata_results,
    }


# ---------------------------------------------------------------------------
# 2. Offline 2PL-IRT Calibration & C6/C11/C13 Psychometric Audit
# ---------------------------------------------------------------------------

def fit_offline_2pl_irt_fold_train(
    dataset_key: str,
    data_dir: str,
    num_questions: int,
    out_path: str,
    device: torch.device,
    val_fold: int = 0,
    max_iters: int = 250,
    exclude_q_mask: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """
    Fit an independent 2PL-IRT model (theta_u, b_q, a_q > 0) strictly on Training
    interactions (all folds except val_fold) via MAP estimation with alternating theta standardization.
    Optionally excludes held-out cold-start questions via `exclude_q_mask` to prevent any target leakage.
    """
    expected_excl = int(np.sum(exclude_q_mask)) if exclude_q_mask is not None else 0
    if os.path.exists(out_path):
        saved = torch.load(out_path, map_location="cpu", weights_only=False)
        if (
            saved.get("num_questions") == num_questions
            and saved.get("num_excluded_questions", 0) == expected_excl
            and (
                exclude_q_mask is None
                or int(saved["n_q_train_irt"][torch.as_tensor(exclude_q_mask, dtype=torch.bool)].sum().item()) == 0
            )
        ):
            return saved

    train_folds = [f for f in range(5) if f != int(val_fold)]
    u_list, q_list, r_list = [], [], []
    for f in train_folds:
        sd = torch.load(os.path.join(data_dir, f"sequences_fold_{f}.pt"), map_location="cpu")
        sm = sd["seq_mask"].bool()
        # Note: sequences_fold_{f} are non-overlapping windows of train students,
        # so seq_mask selects valid interactions. For Eedi, sliding windows can overlap
        # context; check eval_mask or loss_mask if present to avoid double-counting.
        if "eval_mask" in sd:
            vm = sd["eval_mask"].bool() & sm
            # Step 0 of student first window has eval_mask False; include step 0 when context_start == 0
            if "context_start" in sd:
                first_w = (sd["context_start"] == 0) & sm[:, 0]
                vm[:, 0] = vm[:, 0] | first_w
        else:
            vm = sm
        uid_grid = sd["uid_seq"].unsqueeze(1).expand_as(vm)
        u_list.append(uid_grid[vm].long())
        q_list.append(sd["q_seq"][vm].long())
        r_list.append(sd["r_seq"][vm].float())

    u_raw = torch.cat(u_list, dim=0)
    q_all = torch.cat(q_list, dim=0)
    r_all = torch.cat(r_list, dim=0)

    if exclude_q_mask is not None:
        excl_t = torch.as_tensor(exclude_q_mask, dtype=torch.bool)
        keep_mask = ~excl_t[q_all]
        u_raw = u_raw[keep_mask]
        q_all = q_all[keep_mask]
        r_all = r_all[keep_mask]

    _, u_idx = torch.unique(u_raw, return_inverse=True)
    num_users = int(u_idx.max().item()) + 1

    # Question counts in Fold-0 Train
    n_q_counts = torch.bincount(q_all, minlength=num_questions).cpu().numpy()

    u_idx = u_idx.to(device)
    q_all = q_all.to(device)
    r_all = r_all.to(device)

    theta = nn.Parameter(torch.zeros(num_users, device=device, dtype=torch.float32))
    b_q = nn.Parameter(torch.zeros(num_questions, device=device, dtype=torch.float32))
    log_a_q = nn.Parameter(torch.zeros(num_questions, device=device, dtype=torch.float32))

    opt = torch.optim.Adam([theta, b_q, log_a_q], lr=0.08)
    n_obs = float(r_all.numel())

    for step in range(max_iters):
        opt.zero_grad()
        # Subsample or full-batch (4.4M fits comfortably on MPS/CPU in ~150MB)
        a_sel = torch.exp(torch.clamp(log_a_q[q_all], -2.3, 1.6))
        th_sel = theta[u_idx]
        b_sel = b_q[q_all]
        logits = a_sel * (th_sel - b_sel)
        nll = F.binary_cross_entropy_with_logits(logits, r_all, reduction="mean")
        # Weak Gaussian MAP priors for numerical stability on rare items
        prior_pen = (
            0.5 * (theta.pow(2).mean()) / max(n_obs / num_users, 1.0)
            + 0.125 * (b_q.pow(2).mean()) / max(n_obs / num_questions, 1.0)
            + 0.5 * (log_a_q.pow(2).mean()) / max(n_obs / num_questions, 1.0)
        )
        loss = nll + prior_pen
        loss.backward()
        opt.step()

        # Re-standardize theta scale periodically for 2PL-IRT identifiability
        if (step + 1) % 25 == 0:
            with torch.no_grad():
                m_th = theta.mean()
                s_th = theta.std().clamp(min=1e-4)
                theta.sub_(m_th).div_(s_th)
                b_q.sub_(m_th).div_(s_th)
                log_a_q.add_(torch.log(s_th)).clamp_(-2.3, 1.6)

    with torch.no_grad():
        m_th = theta.mean()
        s_th = theta.std().clamp(min=1e-4)
        theta_final = ((theta - m_th) / s_th).cpu()
        b_final = ((b_q - m_th) / s_th).cpu()
        a_final = (torch.exp(torch.clamp(log_a_q, -2.3, 1.6)) * s_th).cpu()
        if exclude_q_mask is not None:
            excl_cpu = torch.as_tensor(exclude_q_mask, dtype=torch.bool)
            b_final[excl_cpu] = 0.0
            a_final[excl_cpu] = 1.0

    payload = {
        "dataset": dataset_key,
        "num_questions": num_questions,
        "num_users": num_users,
        "num_train_interactions": int(r_all.numel()),
        "num_excluded_questions": expected_excl,
        "b_q_irt": b_final,
        "a_q_irt": a_final,
        "n_q_train_irt": torch.tensor(n_q_counts, dtype=torch.int64),
    }
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    torch.save(payload, out_path)
    return payload


def fit_offline_2pl_irt_fold0_train(
    dataset_key: str,
    data_dir: str,
    num_questions: int,
    out_path: str,
    device: torch.device,
    max_iters: int = 250,
) -> Dict[str, Any]:
    """Backward-compatible wrapper fitting leak-free 2PL-IRT strictly on Fold-0 Train splits."""
    return fit_offline_2pl_irt_fold_train(
        dataset_key=dataset_key,
        data_dir=data_dir,
        num_questions=num_questions,
        out_path=out_path,
        device=device,
        val_fold=0,
        max_iters=max_iters,
    )


def run_psychometric_c6_c11_c13_audit(
    dataset_key: str,
    data_dir: str,
    ckpt_root: str,
    static_item_bank: Dict[str, Any],
    device: torch.device,
    out_dir: str,
) -> Dict[str, Any]:
    """
    Run C6, C11, C13 psychometric calibration, Task 3 binomial evaluation, cross-fold drift,
    CTT-vs-2PL scale bias, and empirical gradient-ratio audit on real Fold-0 mini-batches.
    """
    num_q = int(static_item_bank["modality_masks"].size(0))
    irt_path = os.path.join(out_dir, f"{dataset_key}_fold0_offline_2pl_irt.pt")
    irt_fit = fit_offline_2pl_irt_fold0_train(
        dataset_key=dataset_key,
        data_dir=data_dir,
        num_questions=num_q,
        out_path=irt_path,
        device=device,
    )
    b_irt = irt_fit["b_q_irt"].numpy()
    a_irt = irt_fit["a_q_irt"].numpy()

    aux = torch.load(os.path.join(data_dir, "acd_v3_aux_metadata.pt"), map_location="cpu", weights_only=False)
    n_q_f0 = aux["N_q_folds"][0].numpy()
    d_q_f0 = aux["D_q_folds"][0].numpy()
    mu_concept_f0 = aux["mu_concept_folds"][0].numpy()

    # Extract item properties across all 5 folds for cross-fold drift & Fold-0 deep audit
    fold_tilde_mu = []
    fold_delta_stem = []
    fold_delta_sol = []
    fold_a_q = []
    f0_props = None
    f0_model = None

    for f in range(5):
        ckpt_p = os.path.join(ckpt_root, f"acd_mmkt_v3_full_5fold/acd_mmkt_v3_fold{f}/best_model.pt")
        model_f, _ = load_trained_acd_v3(ckpt_p, static_item_bank, device)
        prior_f = aux["mu_concept_folds"][f].to(device)
        model_f.precompute_item_bank_cache(prior_f, chunk_size=256)
        props = {k: v.detach().cpu() for k, v in model_f.cached_item_properties.items() if isinstance(v, torch.Tensor)}
        fold_tilde_mu.append(props["tilde_mu"].numpy())
        fold_delta_stem.append(props["delta_mu_stem"].numpy())
        fold_delta_sol.append(props["delta_mu_sol"].numpy())
        fold_a_q.append(props["a_q"].numpy())
        if f == 0:
            f0_props = props
            f0_model = model_f
        else:
            del model_f

    tilde_mu_f0 = fold_tilde_mu[0]
    a_q_f0 = fold_a_q[0]
    delta_sol_f0 = fold_delta_sol[0]
    delta_stem_f0 = fold_delta_stem[0]

    # C6 Metrics: correlation with b_q_irt & cross-fold stability
    warm_mask = n_q_f0 >= 30
    rare_mask = (n_q_f0 > 0) & (n_q_f0 <= 10)
    ge50_mask = n_q_f0 >= 50

    sol_len = static_item_bank["acd_mask_txt_s"].sum(dim=1).numpy().astype(np.float64)
    stem_len = static_item_bank["acd_mask_txt_q"].sum(dim=1).numpy().astype(np.float64)

    stack_mu = np.stack(fold_tilde_mu, axis=0)
    stack_stem = np.stack(fold_delta_stem, axis=0)
    stack_sol = np.stack(fold_delta_sol, axis=0)

    c6_res = {
        "offline_2pl_irt_meta": {
            "num_users": irt_fit["num_users"],
            "num_train_interactions": irt_fit["num_train_interactions"],
            "b_irt_mean": float(np.mean(b_irt)),
            "b_irt_std": float(np.std(b_irt)),
            "a_irt_mean": float(np.mean(a_irt)),
            "a_irt_std": float(np.std(a_irt)),
        },
        "tilde_mu_vs_b_irt_all": {
            **safe_pearson(tilde_mu_f0, b_irt),
            **safe_spearman(tilde_mu_f0, b_irt),
            "mae": float(np.mean(np.abs(tilde_mu_f0 - b_irt))),
        },
        "tilde_mu_vs_b_irt_warm_ge30": {
            **safe_pearson(tilde_mu_f0[warm_mask], b_irt[warm_mask]),
            **safe_spearman(tilde_mu_f0[warm_mask], b_irt[warm_mask]),
            "mae": float(np.mean(np.abs(tilde_mu_f0[warm_mask] - b_irt[warm_mask]))),
        },
        "tilde_mu_vs_b_irt_rare_le10": {
            **safe_pearson(tilde_mu_f0[rare_mask], b_irt[rare_mask]),
            **safe_spearman(tilde_mu_f0[rare_mask], b_irt[rare_mask]),
            "mae": float(np.mean(np.abs(tilde_mu_f0[rare_mask] - b_irt[rare_mask]))),
        },
        "mu_concept_vs_b_irt_warm_ge30": safe_spearman(mu_concept_f0[warm_mask], b_irt[warm_mask]),
        "delta_sol_vs_sol_token_len": safe_spearman(delta_sol_f0, sol_len),
        "delta_txt_vs_stem_token_len": safe_spearman(f0_props["delta_mu_txt"].numpy(), stem_len),
        "cross_fold_drift": {
            "abs_mean_delta_stem_f0": float(np.abs(np.mean(delta_stem_f0))),
            "abs_mean_delta_sol_f0": float(np.abs(np.mean(delta_sol_f0))),
            "mean_cross_fold_std_tilde_mu": float(np.mean(np.std(stack_mu, axis=0))),
            "mean_cross_fold_std_delta_stem": float(np.mean(np.std(stack_stem, axis=0))),
            "mean_cross_fold_std_delta_sol": float(np.mean(np.std(stack_sol, axis=0))),
            "mean_delta_stem_across_folds": [float(np.mean(x)) for x in fold_delta_stem],
            "mean_delta_sol_across_folds": [float(np.mean(x)) for x in fold_delta_sol],
        },
    }

    # C11 Metrics: a_q distribution, correlation with a_q_irt, and Task 3 pairs
    c11_res = {
        "a_q_summary": {
            "mean": float(np.mean(a_q_f0)),
            "std": float(np.std(a_q_f0)),
            "cv": float(np.std(a_q_f0) / max(np.mean(a_q_f0), 1e-8)),
            "min": float(np.min(a_q_f0)),
            "p10": float(np.percentile(a_q_f0, 10)),
            "median": float(np.median(a_q_f0)),
            "p90": float(np.percentile(a_q_f0, 90)),
            "max": float(np.max(a_q_f0)),
        },
        "a_q_vs_a_irt_all": {
            **safe_pearson(a_q_f0, a_irt),
            **safe_spearman(a_q_f0, a_irt),
        },
        "a_q_vs_a_irt_ge50": {
            **safe_pearson(a_q_f0[ge50_mask], a_irt[ge50_mask]),
            **safe_spearman(a_q_f0[ge50_mask], a_irt[ge50_mask]),
        },
    }

    if dataset_key == "eedi" and "task3_expert_pairs" in aux:
        pairs = aux["task3_expert_pairs"]
        t3 = evaluate_task3_expert_pairs(a_q_f0, tilde_mu_f0, pairs)
        n_total = int(t3["num_pairs"])
        k_total = int(t3["a_q_correct"])
        n_strong = int(t3["num_strong_consensus_pairs"])
        k_strong = int(round(t3["a_q_strong_consensus_agreement"] * n_strong))
        p_binom_all = float(stats.binomtest(k_total, n_total, p=0.5, alternative="greater").pvalue)
        p_binom_strong = float(stats.binomtest(k_strong, n_strong, p=0.5, alternative="greater").pvalue)

        # Also evaluate 5-fold mean a_q
        a_q_mean5 = np.mean(np.stack(fold_a_q, axis=0), axis=0)
        t3_ens = evaluate_task3_expert_pairs(a_q_mean5, np.mean(stack_mu, axis=0), pairs)
        k_ens = int(t3_ens["a_q_correct"])
        p_binom_ens = float(stats.binomtest(k_ens, n_total, p=0.5, alternative="greater").pvalue)

        c11_res["task3_expert_pairs"] = {
            "fold0": {**t3, "binom_p_one_sided": p_binom_all, "strong_correct": k_strong, "strong_binom_p": p_binom_strong},
            "mean5fold": {**t3_ens, "binom_p_one_sided": p_binom_ens},
        }

    # C13 Audit: Empirical CTT-vs-2PL scale bias & Empirical gradient ratio on Fold-0 training batches
    ctt_logit = np.log(np.clip(d_q_f0, 1e-4, 1 - 1e-4) / (1.0 - np.clip(d_q_f0, 1e-4, 1 - 1e-4)))
    bias_ctt_minus_irt = ctt_logit - b_irt
    ctt_bias_bins = {}
    for bname, bmask in [
        ("all_warm_ge30", warm_mask),
        ("low_a_lt_0.7", warm_mask & (a_irt < 0.7)),
        ("mid_a_0.7_1.5", warm_mask & (a_irt >= 0.7) & (a_irt <= 1.5)),
        ("high_a_gt_1.5", warm_mask & (a_irt > 1.5)),
    ]:
        if np.sum(bmask) >= 5:
            ctt_bias_bins[bname] = {
                "n_items": int(np.sum(bmask)),
                "mean_signed_bias": float(np.mean(bias_ctt_minus_irt[bmask])),
                "mean_abs_bias": float(np.mean(np.abs(bias_ctt_minus_irt[bmask]))),
                "rmse_bias": float(np.sqrt(np.mean(bias_ctt_minus_irt[bmask] ** 2))),
            }

    # Empirical gradient magnitude ratio ||d(beta_D L_D)/d(tilde_mu_q)|| vs ||d(L_BCE)/d(tilde_mu_q)||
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
    f0_model.clear_item_bank_cache()
    loss_fn = ACDMMKTv3Loss(beta_d=0.20, lambda_sparse=0.01, kappa=10.0)
    n_q_t = torch.tensor(n_q_f0, device=device)
    d_q_t = torch.tensor(d_q_f0, device=device, dtype=torch.float32)
    prior_t = aux["mu_concept_folds"][0].to(device)

    grad_ratios_by_q: Dict[int, List[float]] = {}
    f0_model.train()  # enable training path for clean_item_props
    for b_idx, batch in enumerate(train_loader):
        if b_idx >= 12:
            break
        batch = {k: (v.to(device) if isinstance(v, torch.Tensor) else v) for k, v in batch.items()}
        out = f0_model(batch, mu_concept_prior=prior_t, use_cache=False)
        uniq_q = out["unique_q"]
        clean_tmu = out["clean_item_props"]["tilde_mu"]
        # Retain grad on non-leaf tensors via autograd.grad
        l_bce = loss_fn.bce_loss_fn(out["logits"], batch["r_seq"], batch["loss_mask"])
        l_diff = 0.20 * loss_fn.diff_loss_fn(clean_tmu, d_q_t[uniq_q], n_q_t[uniq_q])

        g_bce = torch.autograd.grad(l_bce, clean_tmu, retain_graph=True, allow_unused=True)[0]
        g_diff = torch.autograd.grad(l_diff, clean_tmu, retain_graph=False, allow_unused=True)[0]
        if g_bce is not None and g_diff is not None:
            gb = g_bce.abs().detach().cpu().numpy()
            gd = g_diff.abs().detach().cpu().numpy()
            uq_np = uniq_q.detach().cpu().numpy()
            for idx_i, qid in enumerate(uq_np):
                if gb[idx_i] > 1e-12:
                    grad_ratios_by_q.setdefault(int(qid), []).append(float(gd[idx_i] / gb[idx_i]))
    f0_model.eval()
    f0_model.zero_grad(set_to_none=True)

    grad_ratio_strata = {}
    q_mean_ratios = {q: float(np.mean(vals)) for q, vals in grad_ratios_by_q.items()}
    for s_label, lo, hi in [
        ("rare_le_10", 0, 10),
        ("low_11_50", 11, 50),
        ("mid_51_500", 51, 500),
        ("freq_gt_500", 501, 10_000_000),
    ]:
        vals = [r for q, r in q_mean_ratios.items() if lo <= n_q_f0[q] <= hi]
        if len(vals) > 0:
            grad_ratio_strata[s_label] = {
                "n_items": len(vals),
                "mean_ratio_diff_over_bce": float(np.mean(vals)),
                "median_ratio_diff_over_bce": float(np.median(vals)),
                "p90_ratio_diff_over_bce": float(np.percentile(vals, 90)),
            }

    del f0_model
    return {
        "c6": c6_res,
        "c11": c11_res,
        "c13": {
            "ctt_vs_2pl_scale_bias": ctt_bias_bins,
            "empirical_grad_ratio_diff_over_bce": grad_ratio_strata,
        },
        "f0_props": f0_props,
    }


# ---------------------------------------------------------------------------
# 3. C12 Exact Total-Derivative Monotonicity & Counterfactual Audit
# ---------------------------------------------------------------------------

def run_c12_monotonicity_audit(
    dataset_key: str,
    model: ACDMMKTv3,
    ctx: Dict[str, Any],
    mu_concept_prior: torch.Tensor,
    device: torch.device,
    max_windows: Optional[int] = None,
) -> Dict[str, Any]:
    """
    Compute exact total derivatives d(theta_{u,t})/d(tilde_mu_{q,t}) and d(p_hat_t)/d(tilde_mu_{q,t})
    through the actual trained Fold-0 computational graph x_t -> tilde_x_t -> q_t -> h_t -> theta_{u,t},
    plus counterfactual perturbation sweeps (+0.5, +1.0, +2.0, +3.0 logits) and decision faithfulness.
    """
    model.eval()
    model.precompute_item_bank_cache(mu_concept_prior.to(device), chunk_size=256)
    cache = {k: v.detach().to(device) for k, v in model.cached_item_properties.items() if isinstance(v, torch.Tensor)}
    model.clear_item_bank_cache()

    strided = ctx["strided_seq"]
    eval_mask = ctx["eval_mask"]
    n_win = strided["q_seq"].size(0)
    if max_windows is not None and n_win > max_windows:
        rng = np.random.default_rng(42)
        chosen = np.sort(rng.choice(n_win, size=max_windows, replace=False))
    else:
        chosen = np.arange(n_win)

    dtheta_vals: List[np.ndarray] = []
    dphat_vals: List[np.ndarray] = []
    c_guess_vals: List[np.ndarray] = []
    faithful_cnt = 0
    total_cnt = 0
    max_recon_err = 0.0

    # Counterfactual deltas
    cf_deltas = [0.5, 1.0, 2.0, 3.0]
    cf_violations = {d: 0 for d in cf_deltas}
    cf_total = 0

    batch_size = 64
    L = strided["q_seq"].size(1)
    is_pairwise_sub3 = hasattr(model.sub3, "kc_aware_decay") or hasattr(model.sub3, "split_batch_signal")
    use_3pl = bool(getattr(model, "use_3pl_guessing", False))

    for start in range(0, len(chosen), batch_size):
        idx = chosen[start : start + batch_size]
        q_seq = strided["q_seq"][idx].to(device)
        r_seq = strided["r_seq"][idx].to(device)
        em_b = eval_mask[idx].to(device)
        B = q_seq.size(0)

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
            kc_first_b = strided["kc_first_flag"][idx].to(device)
        elif "delta_t_kc" in strided:
            kc_first_b = (strided["delta_t_kc"][idx] < 0).float().to(device)
        else:
            kc_first_b = None

        batch_flag_b = strided["batch_flag"][idx].to(device) if "batch_flag" in strided else None
        quiz_id_b = strided["quiz_id_seq"][idx].to(device) if "quiz_id_seq" in strided else None

        v_post = None
        if model.post_diag_mode == "diagnostic" and "post_diag_vec" in strided:
            pv = strided["post_diag_vec"]
            v_post = (pv[0, idx] if pv.ndim == 4 else pv[idx]).to(device, dtype=torch.float32)

        c_C_b = cache["c_C"][q_seq]
        d_q_b = cache["d_q"][q_seq]
        v_stem_b = cache["v_stem"][q_seq]
        v_sol_b = cache["v_sol"][q_seq]
        tilde_mu_base = cache["tilde_mu"][q_seq]
        x_query_b = (c_C_b + d_q_b) if getattr(model, "query_decoupled", False) else None
        leaf_kcs_b = model.bank_leaf_kcs[q_seq] if is_pairwise_sub3 else None
        leaf_kc_mask_b = model.bank_kc_mask[q_seq] if is_pairwise_sub3 else None
        is_mcq_b = model.bank_is_mcq[q_seq] if (use_3pl and hasattr(model, "bank_is_mcq")) else None

        sub3_extra = (
            {"leaf_kcs": leaf_kcs_b, "leaf_kc_mask": leaf_kc_mask_b, "quiz_id_seq": quiz_id_b}
            if is_pairwise_sub3
            else {}
        )
        sub4_extra = {"is_mcq": is_mcq_b} if use_3pl else {}

        # Reconstruction error & decision faithfulness (no grad needed)
        with torch.no_grad():
            recon = cache["mu_concept"][q_seq] + cache["delta_mu_stem"][q_seq] + cache["delta_mu_sol"][q_seq]
            if "epsilon_q" in cache:
                recon = recon + cache["epsilon_q"][q_seq]
            err = (tilde_mu_base - recon)[em_b].abs().max().item() if em_b.any() else 0.0
            max_recon_err = max(max_recon_err, float(err))

        # Exact column-wise autograd for steps t >= 1 that have at least one active eval item
        active_t = torch.where(em_b.any(dim=0))[0].tolist()
        # Use enable_grad
        with torch.enable_grad():
            tilde_mu_var = tilde_mu_base.clone().detach().requires_grad_(True)
            mu_q_var = torch.sigmoid(tilde_mu_var)
            x_seq_var = c_C_b + mu_q_var.unsqueeze(-1) * d_q_b
            h_seq, tilde_x_seq, _ = model.sub3(
                x_seq=x_seq_var,
                c_C_seq=c_C_b,
                mu_q_seq=mu_q_var,
                d_q_seq=d_q_b,
                r_seq=r_seq,
                delta_t_lag=lag_b,
                delta_t_kc=kc_b,
                v_post_diag=v_post,
                x_query_seq=x_query_b,
                kc_first_flag=kc_first_b,
                batch_flag=batch_flag_b,
                **sub3_extra,
            )
            _, probs_var, theta_var, _ = model.sub4(
                h_t=h_seq,
                c_C_t=c_C_b,
                d_q_t=d_q_b,
                v_stem_t=v_stem_b,
                v_sol_t=v_sol_b,
                tilde_mu_t=tilde_mu_var,
                tilde_x_t=tilde_x_seq,
                **sub4_extra,
            )

            with torch.no_grad():
                m_np = em_b
                p_sel = probs_var[m_np]
                th_sel = theta_var[m_np]
                mu_sel = tilde_mu_var[m_np]
                if use_3pl and getattr(model.sub4, "last_c_guess", None) is not None:
                    c_sel = model.sub4.last_c_guess[m_np]
                    thresh = 0.5 * (1.0 + c_sel)
                    c_guess_vals.append(c_sel.detach().cpu().numpy())
                else:
                    thresh = 0.5
                faithful_cnt += int(((p_sel >= thresh) == (th_sel >= mu_sel)).sum().item())
                total_cnt += int(p_sel.numel())

            for t_idx in active_t:
                step_mask = em_b[:, t_idx]
                g_th = torch.autograd.grad(
                    theta_var[step_mask, t_idx].sum(),
                    tilde_mu_var,
                    retain_graph=True,
                )[0][step_mask, t_idx]
                g_p = torch.autograd.grad(
                    probs_var[step_mask, t_idx].sum(),
                    tilde_mu_var,
                    retain_graph=(t_idx != active_t[-1]),
                )[0][step_mask, t_idx]
                dtheta_vals.append(g_th.detach().cpu().numpy())
                dphat_vals.append(g_p.detach().cpu().numpy())

        # Counterfactual sweep on the first 4 batches (representative subset) for efficiency
        if start < 4 * batch_size and len(active_t) > 0:
            sample_steps = active_t[::max(1, len(active_t) // 8)][:8]
            with torch.no_grad():
                mu_base_0 = torch.sigmoid(tilde_mu_base)
                x_base_0 = c_C_b + mu_base_0.unsqueeze(-1) * d_q_b
                h0, tx0, _ = model.sub3(
                    x_seq=x_base_0,
                    c_C_seq=c_C_b,
                    mu_q_seq=mu_base_0,
                    d_q_seq=d_q_b,
                    r_seq=r_seq,
                    delta_t_lag=lag_b,
                    delta_t_kc=kc_b,
                    v_post_diag=v_post,
                    x_query_seq=x_query_b,
                    kc_first_flag=kc_first_b,
                    batch_flag=batch_flag_b,
                    **sub3_extra,
                )
                _, p0, _, _ = model.sub4(h0, c_C_b, d_q_b, v_stem_b, v_sol_b, tilde_mu_base, tx0, **sub4_extra)

                for t_idx in sample_steps:
                    smask = em_b[:, t_idx]
                    n_s = int(smask.sum().item())
                    if n_s == 0:
                        continue
                    cf_total += n_s
                    for dlt in cf_deltas:
                        tmu_pert = tilde_mu_base.clone()
                        tmu_pert[:, t_idx] = tmu_pert[:, t_idx] + dlt
                        mu_p = torch.sigmoid(tmu_pert)
                        x_p = c_C_b + mu_p.unsqueeze(-1) * d_q_b
                        hp, txp, _ = model.sub3(
                            x_seq=x_p,
                            c_C_seq=c_C_b,
                            mu_q_seq=mu_p,
                            d_q_seq=d_q_b,
                            r_seq=r_seq,
                            delta_t_lag=lag_b,
                            delta_t_kc=kc_b,
                            v_post_diag=v_post,
                            x_query_seq=x_query_b,
                            kc_first_flag=kc_first_b,
                            batch_flag=batch_flag_b,
                            **sub3_extra,
                        )
                        _, pp, _, _ = model.sub4(hp, c_C_b, d_q_b, v_stem_b, v_sol_b, tmu_pert, txp, **sub4_extra)
                        cf_violations[dlt] += int((pp[smask, t_idx] > p0[smask, t_idx]).sum().item())

    dth = np.concatenate(dtheta_vals)
    dph = np.concatenate(dphat_vals)
    res_dict = {
        "num_evaluated_steps": int(len(dph)),
        "num_windows_audited": int(len(chosen)),
        "is_3pl_irt": bool(use_3pl),
        "decision_faithfulness_pct": float(100.0 * faithful_cnt / max(total_cnt, 1)),
        "max_additive_reconstruction_err": float(max_recon_err),
        "dtheta_dmu_abs_mean": float(np.mean(np.abs(dth))),
        "dtheta_dmu_abs_p95": float(np.percentile(np.abs(dth), 95)),
        "dtheta_dmu_abs_max": float(np.max(np.abs(dth))),
        "dtheta_dmu_gt_1_rate_pct": float(100.0 * np.mean(dth > 1.0)),
        "dphat_dmu_gt_0_violation_rate_pct": float(100.0 * np.mean(dph > 0.0)),
        "dphat_dmu_gt_0_count": int(np.sum(dph > 0.0)),
        "dphat_dmu_max": float(np.max(dph)),
        "counterfactual_num_steps": int(cf_total),
        "counterfactual_violation_rates_pct": {
            f"+{d}": float(100.0 * cnt / max(cf_total, 1)) for d, cnt in cf_violations.items()
        },
    }
    if c_guess_vals:
        cg_np = np.concatenate(c_guess_vals)
        res_dict["c_guess_stats"] = {
            "mean": float(np.mean(cg_np)),
            "std": float(np.std(cg_np)),
            "min": float(np.min(cg_np)),
            "max": float(np.max(cg_np)),
        }
    return res_dict


# ---------------------------------------------------------------------------
# 4. C4 Cognitive Gate & Forced Missing-Image Stress Test
# ---------------------------------------------------------------------------

def run_c4_gate_and_stress_test(
    dataset_key: str,
    model: ACDMMKTv3,
    static_item_bank: Dict[str, Any],
    f0_props: Dict[str, torch.Tensor],
    ctx: Dict[str, Any],
    mu_concept_prior: torch.Tensor,
    device: torch.device,
) -> Dict[str, Any]:
    """
    Analyze bar_lambda_q across visual items and domains, plus inference-only
    forced missing-image stress test (0%, 50%, 100% dropped visual channels).
    """
    mod_masks = static_item_bank["modality_masks"].numpy()
    s_ctx = static_item_bank["question_static_ctx"].numpy()
    vis_mask = mod_masks[:, 0] > 0.5
    lam_all = f0_props["bar_lambda_q"].numpy().reshape(-1)
    lam_vis = lam_all[vis_mask]

    gate_stats = {
        "num_visual_items": int(np.sum(vis_mask)),
        "mean": float(np.mean(lam_vis)),
        "std": float(np.std(lam_vis)),
        "median": float(np.median(lam_vis)),
        "q25": float(np.percentile(lam_vis, 25)),
        "q75": float(np.percentile(lam_vis, 75)),
        "min": float(np.min(lam_vis)),
        "max": float(np.max(lam_vis)),
        "pct_lt_0.05": float(100.0 * np.mean(lam_vis < 0.05)),
        "pct_gt_0.50": float(100.0 * np.mean(lam_vis > 0.50)),
        "non_visual_max_leak": float(np.max(np.abs(lam_all[~vis_mask]))) if np.any(~vis_mask) else 0.0,
    }

    domain_tests = {}
    if dataset_key == "eedi":
        # static_ctx[:, 1]=Number, [2]=Geometry, [3]=Algebra, [12]=stroke_density, [13]=valid_patch_ratio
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
        domain_tests["corr_stroke_density"] = safe_spearman(lam_vis, s_ctx[vis_mask, 12])
        domain_tests["corr_valid_patch_ratio"] = safe_spearman(lam_vis, s_ctx[vis_mask, 13])
    else:
        # XES3G5M static_ctx[:, 2:12] = 10 root domains
        dom_means = {}
        for d_idx in range(10):
            dm = vis_mask & (s_ctx[:, 2 + d_idx] > 0.5)
            if np.sum(dm) >= 10:
                dom_means[f"domain_{d_idx}"] = {"n": int(np.sum(dm)), "mean_lambda": float(np.mean(lam_all[dm]))}
        domain_tests["domain_breakdown"] = dom_means

    # Inference-only Forced Missing-Image Stress Test (0%, 50%, 100%)
    strided = ctx["strided_seq"]
    eval_mask = ctx["eval_mask"]
    targets = ctx["targets"]
    q_ids_eval = ctx["q_ids"]
    vis_eval_mask = mod_masks[q_ids_eval, 0] > 0.5

    rng = np.random.default_rng(42)
    all_q_vis_idx = np.where(vis_mask)[0]
    drop_50_set = set(rng.choice(all_q_vis_idx, size=len(all_q_vis_idx) // 2, replace=False).tolist())

    stress_results = {}
    bank_masks_orig = model.bank_modality_masks.clone()
    model.eval()
    for drop_pct, drop_q_ids in [
        ("drop_0pct", set()),
        ("drop_50pct", drop_50_set),
        ("drop_100pct", set(all_q_vis_idx.tolist())),
    ]:
        mod_override = bank_masks_orig.clone()
        if drop_q_ids:
            idx_t = torch.tensor(sorted(drop_q_ids), dtype=torch.long, device=device)
            mod_override[idx_t, 0] = 0.0
        # Temporarily set bank_modality_masks so precompute_item_bank_cache uses exact override
        model.bank_modality_masks.copy_(mod_override)
        model.precompute_item_bank_cache(mu_concept_prior.to(device), chunk_size=256)

        preds_list = []
        bs = 128
        n_w = strided["q_seq"].size(0)
        with torch.no_grad():
            for st in range(0, n_w, bs):
                ed = min(st + bs, n_w)
                batch = {
                    "q_seq": strided["q_seq"][st:ed].to(device),
                    "r_seq": strided["r_seq"][st:ed].to(device),
                    "seq_mask": strided["seq_mask"][st:ed].to(device),
                    "eval_mask": eval_mask[st:ed].to(device),
                }
                if "norm_delta_t_lag" in strided:
                    batch["norm_delta_t_lag"] = strided["norm_delta_t_lag"][st:ed].to(device)
                else:
                    batch["norm_delta_t_lag"] = torch.clamp(strided["delta_t_lag"][st:ed], 0.0, 1.0).to(device)
                if "norm_delta_t_kc" in strided:
                    batch["norm_delta_t_kc"] = strided["norm_delta_t_kc"][st:ed].to(device)
                else:
                    dk = strided["delta_t_kc"][st:ed]
                    batch["norm_delta_t_kc"] = torch.where(dk >= 0, torch.clamp(dk / 16.118, 0.0, 1.0), torch.zeros_like(dk)).to(device)
                if model.post_diag_mode == "diagnostic" and "post_diag_vec" in strided:
                    pv = strided["post_diag_vec"]
                    batch["post_diag_vec"] = (pv[0, st:ed] if pv.ndim == 4 else pv[st:ed]).to(device, dtype=torch.float32)

                out = model(batch, mu_concept_prior=mu_concept_prior.to(device), use_cache=True)
                em_b = batch["eval_mask"].bool()
                preds_list.append(out["probs"][em_b].float().cpu().numpy())

        model.clear_item_bank_cache()
        preds_np = np.concatenate(preds_list)
        overall_m = compute_binary_metrics(preds_np, targets)
        vis_m = compute_binary_metrics(preds_np[vis_eval_mask], targets[vis_eval_mask])
        stress_results[drop_pct] = {
            "overall_auc": overall_m["auc"],
            "overall_brier": overall_m["brier"],
            "visual_slice_auc": vis_m["auc"],
            "visual_slice_brier": vis_m["brier"],
        }

    # Restore original bank_modality_masks cleanly
    model.bank_modality_masks.copy_(bank_masks_orig)
    return {
        "gate_stats": gate_stats,
        "domain_tests": domain_tests,
        "missing_image_stress_test": stress_results,
    }


# ---------------------------------------------------------------------------
# 5. C7 Signed Visual Load Audit & Blind Teacher Annotation Sheet
# ---------------------------------------------------------------------------

def run_c7_visual_load_audit(
    dataset_key: str,
    static_item_bank: Dict[str, Any],
    f0_props: Dict[str, torch.Tensor],
    ctx: Dict[str, Any],
    out_dir: str,
) -> Dict[str, Any]:
    """
    Audit signed visual load Delta_mu_vis^q: polarity distribution, empirical error rates
    between facilitation (<0) and overload (>0), proxy correlations on Eedi, and export
    a 60-item domain-stratified blind annotation package for expert Mayer validation.
    """
    mod_masks = static_item_bank["modality_masks"].numpy()
    s_ctx = static_item_bank["question_static_ctx"].numpy()
    vis_mask = mod_masks[:, 0] > 0.5
    dvis_all = f0_props["delta_mu_vis"].numpy().reshape(-1)
    dvis_vis = dvis_all[vis_mask]

    q_ids_eval = ctx["q_ids"]
    targets = ctx["targets"]
    dvis_eval = dvis_all[q_ids_eval]
    vis_eval = mod_masks[q_ids_eval, 0] > 0.5
    scaf_eval = vis_eval & (dvis_eval < 0)
    over_eval = vis_eval & (dvis_eval > 0)

    res: Dict[str, Any] = {
        "num_visual_items": int(np.sum(vis_mask)),
        "pct_negative_scaffold": float(100.0 * np.mean(dvis_vis < 0)),
        "pct_positive_overload": float(100.0 * np.mean(dvis_vis > 0)),
        "mean": float(np.mean(dvis_vis)),
        "std": float(np.std(dvis_vis)),
        "min": float(np.min(dvis_vis)),
        "p10": float(np.percentile(dvis_vis, 10)),
        "median": float(np.median(dvis_vis)),
        "p90": float(np.percentile(dvis_vis, 90)),
        "max": float(np.max(dvis_vis)),
        "skewness": float(stats.skew(dvis_vis)),
        "non_visual_max_leak": float(np.max(np.abs(dvis_all[~vis_mask]))) if np.any(~vis_mask) else 0.0,
        "empirical_error_rate_scaffold": float(1.0 - np.mean(targets[scaf_eval])) if np.any(scaf_eval) else float("nan"),
        "n_eval_scaffold": int(np.sum(scaf_eval)),
        "empirical_error_rate_overload": float(1.0 - np.mean(targets[over_eval])) if np.any(over_eval) else float("nan"),
        "n_eval_overload": int(np.sum(over_eval)),
    }

    if dataset_key == "eedi":
        # Correlate with stroke density [12], valid patch ratio [13], layout [4..6], options_have_diagrams
        res["corr_stroke_density"] = safe_spearman(dvis_vis, s_ctx[vis_mask, 12])
        res["corr_valid_patch_ratio"] = safe_spearman(dvis_vis, s_ctx[vis_mask, 13])
        res["corr_stem_len_ratio"] = safe_spearman(dvis_vis, s_ctx[vis_mask, 9])

        ocr_path = "data/features/Eedi/ocr_texts_q.jsonl"
        if os.path.exists(ocr_path):
            records = {}
            with open(ocr_path, "r", encoding="utf-8") as f:
                for line in f:
                    rec = json.loads(line)
                    records[int(rec["qid"])] = rec

            opt_diag = np.array([1.0 if records.get(q, {}).get("options_have_diagrams", False) else 0.0 for q in np.where(vis_mask)[0]])
            g_opt = dvis_vis[opt_diag > 0.5]
            g_noopt = dvis_vis[opt_diag <= 0.5]
            if len(g_opt) >= 5 and len(g_noopt) >= 5:
                u_opt = stats.mannwhitneyu(g_opt, g_noopt, alternative="two-sided")
                res["options_have_diagrams_test"] = {
                    "n_opt_diag": int(len(g_opt)),
                    "mean_dvis_opt_diag": float(np.mean(g_opt)),
                    "n_opt_text": int(len(g_noopt)),
                    "mean_dvis_opt_text": float(np.mean(g_noopt)),
                    "mann_whitney_p": float(u_opt.pvalue),
                }

            # Export 60-item domain-stratified blind teacher annotation sheet (30 most negative, 30 most positive)
            vis_qids = np.where(vis_mask)[0]
            # Pick 10 per domain or top/bottom 30 stratified by domain
            selected_neg, selected_pos = [], []
            for dom_idx, dom_name in [(1, "Number"), (2, "Geometry"), (3, "Algebra")]:
                dom_q = [int(q) for q in vis_qids if s_ctx[q, dom_idx] > 0.5]
                dom_q_sorted = sorted(dom_q, key=lambda q: dvis_all[q])
                k_take = min(10, len(dom_q_sorted) // 2)
                selected_neg.extend([(q, dom_name, "negative_extreme") for q in dom_q_sorted[:k_take]])
                selected_pos.extend([(q, dom_name, "positive_extreme") for q in dom_q_sorted[-k_take:]])

            all_selected = selected_neg + selected_pos
            rng = np.random.default_rng(42)
            perm = rng.permutation(len(all_selected))

            sheet_path = os.path.join(out_dir, "c7_mayer_blind_annotation_sheet.csv")
            key_path = os.path.join(out_dir, "c7_mayer_annotation_key.json")
            key_rows = []
            with open(sheet_path, "w", newline="", encoding="utf-8") as cf:
                writer = csv.writer(cf)
                writer.writerow([
                    "blind_id", "qid", "domain", "stem_text",
                    "options_A_to_D", "expert_mayer_score_1_to_5", "expert_notes"
                ])
                for b_i, orig_idx in enumerate(perm):
                    qid, dom_name, bucket = all_selected[int(orig_idx)]
                    rec = records.get(qid, {})
                    opts = rec.get("options", {})
                    opt_str = " | ".join(f"{k}: {opts.get(k, '')}" for k in ("A", "B", "C", "D"))
                    blind_id = f"MAYER_{b_i+1:02d}"
                    writer.writerow([blind_id, qid, dom_name, rec.get("stem_text", ""), opt_str, "", ""])
                    key_rows.append({
                        "blind_id": blind_id,
                        "qid": qid,
                        "domain": dom_name,
                        "bucket": bucket,
                        "delta_mu_vis": float(dvis_all[qid]),
                        "bar_lambda_q": float(f0_props["bar_lambda_q"][qid].item()),
                    })
            with open(key_path, "w", encoding="utf-8") as kf:
                json.dump(key_rows, kf, indent=2)
            res["blind_annotation_sheet"] = sheet_path
            res["blind_annotation_count"] = len(key_rows)

    return res


# ---------------------------------------------------------------------------
# 6. C8 Gram-Schmidt Geometry & Linear Probing
# ---------------------------------------------------------------------------

def run_c8_gram_schmidt_and_probe(
    dataset_key: str,
    model: ACDMMKTv3,
    static_item_bank: Dict[str, Any],
    f0_props: Dict[str, torch.Tensor],
    device: torch.device,
) -> Dict[str, Any]:
    """
    Measure exact |cos(tilde_d^q, c_C)| BEFORE Gram-Schmidt vs |cos(d^q, c_C)| AFTER,
    and run 5-fold stratified LogisticRegression linear probes predicting primary leaf KC
    and Level-1 domain from c_C, tilde_d^q (pre-GS), and d^q (post-GS).
    """
    c_C = f0_props["c_C"].float()
    v_stem = f0_props["v_stem"].float()
    v_sol = f0_props["v_sol"].float()
    d_q = f0_props["d_q"].float()

    with torch.no_grad():
        mlp_in = torch.cat([v_stem, v_sol], dim=-1) if model.use_solution else v_stem
        tilde_d = model.sub2.norm_d_raw(model.sub2.mlp_d(mlp_in.to(device))).cpu()

    cos_pre = F.cosine_similarity(tilde_d, c_C, dim=-1).abs().numpy()
    cos_post = F.cosine_similarity(d_q, c_C, dim=-1).abs().numpy()

    X_c = c_C.numpy()
    X_pre = tilde_d.numpy()
    X_post = d_q.numpy()

    def _run_probe(X: np.ndarray, y: np.ndarray, mask: np.ndarray) -> Dict[str, float]:
        Xm, ym = X[mask], y[mask]
        # Keep classes with >= 5 examples for valid 5-fold stratified CV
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

    # Primary leaf KC probe
    leaf_kcs = static_item_bank["question_leaf_kcs"][:, 0].numpy()
    kc_mask = static_item_bank["question_kc_mask"][:, 0].numpy().astype(bool)

    probes = {
        "leaf_kc": {
            "from_c_C": _run_probe(X_c, leaf_kcs, kc_mask),
            "from_tilde_d_pre_gs": _run_probe(X_pre, leaf_kcs, kc_mask),
            "from_d_q_post_gs": _run_probe(X_post, leaf_kcs, kc_mask),
        }
    }

    # Level-1 Domain probe from static_ctx
    s_ctx = static_item_bank["question_static_ctx"].numpy()
    dom_slice = s_ctx[:, 1:4] if dataset_key == "eedi" else s_ctx[:, 2:12]
    dom_has = dom_slice.sum(axis=1) > 0.5
    dom_y = np.argmax(dom_slice, axis=1)
    probes["domain_l1"] = {
        "from_c_C": _run_probe(X_c, dom_y, dom_has),
        "from_tilde_d_pre_gs": _run_probe(X_pre, dom_y, dom_has),
        "from_d_q_post_gs": _run_probe(X_post, dom_y, dom_has),
    }

    return {
        "cos_abs_pre_gs": {
            "mean": float(np.mean(cos_pre)),
            "median": float(np.median(cos_pre)),
            "p90": float(np.percentile(cos_pre, 90)),
            "max": float(np.max(cos_pre)),
        },
        "cos_abs_post_gs": {
            "mean": float(np.mean(cos_post)),
            "max": float(np.max(cos_post)),
        },
        "linear_probes": probes,
    }


# ---------------------------------------------------------------------------
# 7. C9 & C10 Representation Geometry & Ebbinghaus Decay Audit
# ---------------------------------------------------------------------------

def run_c9_c10_geometry_and_decay_audit(
    dataset_key: str,
    ckpt_root: str,
    static_item_bank: Dict[str, Any],
    ctx: Dict[str, Any],
    mu_concept_prior: torch.Tensor,
    device: torch.device,
) -> Dict[str, Any]:
    """
    Compute C9 Value/Exercise Stable Rank & Mean Pairwise Cosine Similarity on test sequences,
    and C10 converged Ebbinghaus parameters across 5 folds + empirical scale breakdown of d(t, tau).
    """
    # 1. C10 5-fold parameter convergence
    fold_params = []
    f0_model = None
    for f in range(5):
        ckpt_p = os.path.join(ckpt_root, f"acd_mmkt_v3_full_5fold/acd_mmkt_v3_fold{f}/best_model.pt")
        m_f, _ = load_trained_acd_v3(ckpt_p, static_item_bank, device)
        with torch.no_grad():
            th_d = F.softplus(m_f.sub3.omega_decay).detach().cpu().numpy()
            g_t = float(F.softplus(m_f.sub3.omega_time).item())
            g_k = float(F.softplus(m_f.sub3.omega_kc).item())
        fold_params.append({
            "fold": f,
            "theta_decay_heads": [float(x) for x in th_d],
            "half_life_steps_heads": [float(math.log(2.0) / max(x, 1e-8)) for x in th_d],
            "gamma_time": g_t,
            "gamma_kc": g_k,
        })
        if f == 0:
            f0_model = m_f
        else:
            del m_f

    # 2. C9 Stable Rank & Mean Pairwise Cosine Similarity on 128 test sequences (len >= 50)
    assert f0_model is not None
    f0_model.precompute_item_bank_cache(mu_concept_prior.to(device), chunk_size=256)
    cache = f0_model.cached_item_properties
    strided = ctx["strided_seq"]
    seq_lens = strided["seq_mask"].sum(dim=1).numpy()
    long_idx = np.where(seq_lens >= 50)[0][:128]

    val_cos_list, val_sr_list = [], []
    x_cos_list, x_sr_list = [], []
    step_d_list, time_d_list, kc_d_list = [], [], []

    with torch.no_grad():
        for start in range(0, len(long_idx), 32):
            idx = long_idx[start : start + 32]
            q_b = strided["q_seq"][idx].to(device)
            r_b = strided["r_seq"][idx].to(device)
            sm_b = strided["seq_mask"][idx].to(device)

            if "norm_delta_t_lag" in strided:
                lag_b = strided["norm_delta_t_lag"][idx].to(device)
            else:
                lag_b = torch.clamp(strided["delta_t_lag"][idx], 0.0, 1.0).to(device)
            if "norm_delta_t_kc" in strided:
                kc_b = strided["norm_delta_t_kc"][idx].to(device)
            else:
                dk = strided["delta_t_kc"][idx]
                kc_b = torch.where(dk >= 0, torch.clamp(dk / 16.118, 0.0, 1.0), torch.zeros_like(dk)).to(device)

            v_post = None
            if f0_model.post_diag_mode == "diagnostic" and "post_diag_vec" in strided:
                pv = strided["post_diag_vec"]
                v_post = (pv[0, idx] if pv.ndim == 4 else pv[idx]).to(device, dtype=torch.float32)

            c_C_b = cache["c_C"][q_b]
            mu_b = cache["mu_q"][q_b]
            d_b = cache["d_q"][q_b]
            x_b = cache["x_q"][q_b]

            y_b = f0_model.sub3.compute_experience_stream(c_C_b, mu_b, d_b, r_b, v_post)
            V_b = f0_model.sub3.W_V_ret(y_b)
            _, tilde_x_b, _ = f0_model.sub3(x_b, c_C_b, mu_b, d_b, r_b, lag_b, kc_b, v_post)

            for b_i in range(q_b.size(0)):
                ln = int(sm_b[b_i].sum().item())
                if ln < 20:
                    continue
                for mat, c_lst, s_lst in [(V_b[b_i, :ln], val_cos_list, val_sr_list), (tilde_x_b[b_i, :ln], x_cos_list, x_sr_list)]:
                    normed = F.normalize(mat.float(), p=2, dim=-1)
                    sim = torch.matmul(normed, normed.t())
                    off = ~torch.eye(ln, dtype=torch.bool, device=device)
                    c_lst.append(float(sim[off].mean().item()))
                    svals = torch.linalg.svdvals(mat.float())
                    sr = float((svals.pow(2).sum() / svals[0].pow(2).clamp(min=1e-12)).item())
                    s_lst.append(sr)

                # Empirical d(t, tau) term breakdown at last step t = ln - 1
                g_t = fold_params[0]["gamma_time"]
                g_k = fold_params[0]["gamma_kc"]
                t_last = ln - 1
                pos_dists = np.arange(t_last, 0, -1, dtype=np.float64)
                t_terms = g_t * lag_b[b_i, :t_last].cpu().numpy()
                k_terms = g_k * kc_b[b_i, :t_last].cpu().numpy()
                step_d_list.append(pos_dists)
                time_d_list.append(t_terms)
                kc_d_list.append(k_terms)

    f0_model.clear_item_bank_cache()
    del f0_model

    sd_all = np.concatenate(step_d_list)
    td_all = np.concatenate(time_d_list)
    kd_all = np.concatenate(kc_d_list)
    tot_d = sd_all + td_all + kd_all + 1e-12

    return {
        "c9_representation_geometry": {
            "num_sequences": len(val_sr_list),
            "value_stream_V": {
                "mean_pairwise_cosine": float(np.mean(val_cos_list)),
                "stable_rank_mean": float(np.mean(val_sr_list)),
                "stable_rank_std": float(np.std(val_sr_list)),
            },
            "exercise_stream_tilde_x": {
                "mean_pairwise_cosine": float(np.mean(x_cos_list)),
                "stable_rank_mean": float(np.mean(x_sr_list)),
                "stable_rank_std": float(np.std(x_sr_list)),
            },
        },
        "c10_ebbinghaus_convergence": {
            "per_fold": fold_params,
            "mean_theta_decay_heads": np.mean([fp["theta_decay_heads"] for fp in fold_params], axis=0).tolist(),
            "mean_gamma_time": float(np.mean([fp["gamma_time"] for fp in fold_params])),
            "mean_gamma_kc": float(np.mean([fp["gamma_kc"] for fp in fold_params])),
            "empirical_distance_share": {
                "step_dist_mean": float(np.mean(sd_all)),
                "time_term_mean": float(np.mean(td_all)),
                "kc_term_mean": float(np.mean(kd_all)),
                "step_share_pct": float(100.0 * np.mean(sd_all / tot_d)),
                "time_share_pct": float(100.0 * np.mean(td_all / tot_d)),
                "kc_share_pct": float(100.0 * np.mean(kd_all / tot_d)),
            },
        },
    }


# ---------------------------------------------------------------------------
# 8. C2, C3, C9, C12 ERASER Faithfulness Suite
# ---------------------------------------------------------------------------

def run_eraser_faithfulness_suite(
    dataset_key: str,
    model: ACDMMKTv3,
    static_item_bank: Dict[str, Any],
    ctx: Dict[str, Any],
    mu_concept_prior: torch.Tensor,
    device: torch.device,
) -> Dict[str, Any]:
    """
    Run ERASER Comprehensiveness, Sufficiency, and AOPC checks for:
    - Tier 3 Text Attention (beta_txt_q, beta_txt_s)
    - Tier 3 Spatial Cross-Attention (A_cross_q) + Letterbox leakage check
    - Tier 4 Retrieval History Attention (alpha_ret)
    """
    model.eval()
    num_q = int(static_item_bank["modality_masks"].size(0))
    mod_masks = static_item_bank["modality_masks"].numpy()
    rng = np.random.default_rng(42)

    all_kc_emb = model.compute_all_kc_embeddings().detach()

    # --- Part A: Tier 3 Text Faithfulness (C2) ---
    q_sample_txt = np.arange(num_q) if num_q <= 1000 else np.sort(rng.choice(num_q, size=1000, replace=False))
    k_pcts = [10, 20, 30]

    def _eval_text_eraser(stream: str) -> Dict[str, Any]:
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
                    top_n = max(1, int(math.ceil(len(valid_pos) * k_pct / 100.0)))
                    if top_n >= len(valid_pos):
                        top_n = len(valid_pos) - 1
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

                    # Random baseline averaged over 3 seeds
                    rand_diffs = []
                    for _rseed in range(3):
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
        aopc_g = float(np.mean([np.mean(cg[k]) for k in k_pcts]))
        suff_aopc = float(np.mean([np.mean(sa[k]) for k in k_pcts]))
        w_p = float(stats.wilcoxon(np.mean([ca[k] for k in k_pcts], axis=0), np.mean([cr[k] for k in k_pcts], axis=0), alternative="greater").pvalue)
        return {
            "num_items": int(len(q_sample_txt)),
            "comp_aopc_attn": aopc_a,
            "comp_aopc_random": aopc_r,
            "comp_aopc_grad": aopc_g,
            "suff_aopc_attn": suff_aopc,
            "comp_vs_random_ratio": float(aopc_a / max(aopc_r, 1e-8)),
            "wilcoxon_p_vs_random": w_p,
            "by_k_pct": {str(k): {"attn": float(np.mean(ca[k])), "random": float(np.mean(cr[k])), "grad": float(np.mean(cg[k])), "suff": float(np.mean(sa[k]))} for k in k_pcts},
        }

    tier3_text_q = _eval_text_eraser("stem")
    tier3_text_s = _eval_text_eraser("sol")

    # --- Part B: Tier 3 Spatial Cross-Attention Faithfulness (C3) ---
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
            base_s1 = model.sub1(E_tq, m_tq, E_iq, M_pq, model.acd_E_txt_s[q_sub], model.acd_mask_txt_s[q_sub], model.acd_E_img_s[q_sub], mod_b, c_C_b, s_ctx_b, return_cross_weights=True)
            base_dvis = model.gamma_vis * torch.tanh(model.sub2.fc_vis_out(F.gelu(model.sub2.fc_vis_hidden(base_s1["u_cross_q"]))).squeeze(-1))
            base_np = base_dvis.cpu().numpy()

            # Compute patch importance = sum_tok beta_txt_q * A_cross_q
            patch_imp = torch.bmm(base_s1["beta_txt_q"].unsqueeze(1), base_s1["A_cross_q"]).squeeze(1).cpu().numpy()
            valid_patch = (M_pq > -1e4).cpu().numpy()
            # Letterbox leakage = mass assigned to invalid patches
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
                for _rseed in range(3):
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

    # --- Part C: Tier 4 Empirical History Faithfulness (C9 & C12) ---
    model.precompute_item_bank_cache(mu_concept_prior.to(device), chunk_size=256)
    cache = model.cached_item_properties
    strided = ctx["strided_seq"]
    eval_mask = ctx["eval_mask"]

    # Sample up to 3,000 target steps with >= 10 history steps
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
        B = q_b.size(0)

        if "norm_delta_t_lag" in strided:
            lag_b = strided["norm_delta_t_lag"][idx].to(device)
        else:
            lag_b = torch.clamp(strided["delta_t_lag"][idx], 0.0, 1.0).to(device)
        if "norm_delta_t_kc" in strided:
            kc_b = strided["norm_delta_t_kc"][idx].to(device)
        else:
            dk = strided["delta_t_kc"][idx]
            kc_b = torch.where(dk >= 0, torch.clamp(dk / 16.118, 0.0, 1.0), torch.zeros_like(dk)).to(device)

        v_post = None
        if model.post_diag_mode == "diagnostic" and "post_diag_vec" in strided:
            pv = strided["post_diag_vec"]
            v_post = (pv[0, idx] if pv.ndim == 4 else pv[idx]).to(device, dtype=torch.float32)

        c_C_b = cache["c_C"][q_b]
        mu_b = cache["mu_q"][q_b]
        tmu_b = cache["tilde_mu"][q_b]
        d_b = cache["d_q"][q_b]
        x_b = cache["x_q"][q_b]
        vs_b = cache["v_stem"][q_b]
        vl_b = cache["v_sol"][q_b]

        with torch.no_grad():
            h_b, tx_b, alpha_b = model.sub3(x_b, c_C_b, mu_b, d_b, r_b, lag_b, kc_b, v_post)
            _, p_b, _, _ = model.sub4(h_b, c_C_b, d_b, vs_b, vl_b, tmu_b, tx_b)
            y_b = model.sub3.compute_experience_stream(c_C_b, mu_b, d_b, r_b, v_post)
            V_b = model.sub3.W_V_ret(y_b).view(B, q_b.size(1), model.sub3.num_heads, model.sub3.head_dim).transpose(1, 2)

            # Recompute exact per-head attention weights so we can re-mask individual history columns tau
            Q = model.sub3.W_Q_ret(tx_b).view(B, q_b.size(1), model.sub3.num_heads, model.sub3.head_dim).transpose(1, 2)
            K = model.sub3.W_K_ret(tx_b).view(B, q_b.size(1), model.sub3.num_heads, model.sub3.head_dim).transpose(1, 2)
            sc_c = torch.matmul(Q, K.transpose(-2, -1)) / (model.sub3.head_dim ** 0.5)
            L_seq = q_b.size(1)
            si = torch.arange(L_seq, device=device)
            p_dist = torch.clamp(si.unsqueeze(1) - si.unsqueeze(0), min=0).float()
            gt = F.softplus(model.sub3.omega_time)
            gk = F.softplus(model.sub3.omega_kc)
            d_mat = p_dist.unsqueeze(0).unsqueeze(0) + (gt * lag_b).unsqueeze(1).unsqueeze(2) + (gk * kc_b).unsqueeze(1).unsqueeze(2)
            td = F.softplus(model.sub3.omega_decay).view(1, model.sub3.num_heads, 1, 1)
            raw_scores = sc_c - td * d_mat

        # Pick 3 valid eval positions per sequence with t >= 10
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

        # Compute gradient importance wrt V_b at selected (b, t)
        with torch.enable_grad():
            V_var = V_b[sb_t].detach().requires_grad_(True)  # [N_sel, H, L, d_h]
            w_orig = alpha_b[sb_t, st_t]  # [N_sel, L]
            # Use exact per-head weights for base forward
            sc_sel = raw_scores[sb_t, :, st_t, :]  # [N_sel, H, L]
            causal_t = torch.arange(L_seq, device=device).unsqueeze(0) < st_t.unsqueeze(1)  # [N_sel, L]
            sc_sel_m = sc_sel.masked_fill(~causal_t.unsqueeze(1), -1e9)
            aw_sel = F.softmax(sc_sel_m.float(), dim=-1) * causal_t.unsqueeze(1).float()  # [N_sel, H, L]
            h_mh = torch.einsum("nhl,nhld->nhd", aw_sel, V_var).reshape(N_sel, model.d_model)
            h_sel = model.sub3.norm_h(model.sub3.out_proj(h_mh))
            lgt_sel, p_sel_base, _, _ = model.sub4(
                h_sel, c_C_b[sb_t, st_t], d_b[sb_t, st_t], vs_b[sb_t, st_t], vl_b[sb_t, st_t], tmu_b[sb_t, st_t], tx_b[sb_t, st_t]
            )
            g_V = torch.autograd.grad(lgt_sel.sum(), V_var)[0]  # [N_sel, H, L, d_h]
            grad_hist = g_V.norm(dim=(1, 3)).detach().cpu().numpy()  # [N_sel, L]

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
                    h_out, c_C_b[sb_t, st_t], d_b[sb_t, st_t], vs_b[sb_t, st_t], vl_b[sb_t, st_t], tmu_b[sb_t, st_t], tx_b[sb_t, st_t]
                )
                return p_m.cpu().numpy()

        for k_pct in k_pcts:
            km_a = causal_t.clone()
            km_g = causal_t.clone()
            km_rec = causal_t.clone()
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
            km_a = causal_t.clone()
            km_r = causal_t.clone()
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
        "by_k_pct": {
            str(k): {
                "attn": float(np.mean(t4a[k])),
                "random": float(np.mean(t4r[k])),
                "recency": float(np.mean(t4rec[k])),
                "grad": float(np.mean(t4g[k])),
                "suff": float(np.mean(t4sa[k])),
            }
            for k in k_pcts
        },
        "by_top_k_steps": {
            str(k): {
                "attn": float(np.mean(np.concatenate(t4_topk_a[k]))),
                "random": float(np.mean(np.concatenate(t4_topk_r[k]))),
            }
            for k in top_k_list
        },
    }

    return {
        "tier3_text_q": tier3_text_q,
        "tier3_text_s": tier3_text_s,
        "tier3_spatial_cross": tier3_spatial,
        "tier4_history_ret": tier4_hist,
    }


# ---------------------------------------------------------------------------
# 9. C1 Eedi VLM Visual-Summary Overlap & Tier-1 Storage Audit
# ---------------------------------------------------------------------------

def run_c1_storage_and_eedi_vlm_audit(
    dataset_key: str,
    static_item_bank: Dict[str, Any],
) -> Dict[str, Any]:
    """
    Audit Tier-1 tensor footprint (49-patch float16 vs 196-patch projection) and, on Eedi,
    quantify VLM visual_summary overlap inside restored text_q and solutions_s.
    """
    bytes_t1 = sum(
        v.numel() * v.element_size()
        for v in static_item_bank.values()
        if isinstance(v, torch.Tensor)
    )
    img_q_bytes = static_item_bank["acd_E_img_q"].numel() * static_item_bank["acd_E_img_q"].element_size()
    projected_196_bytes = bytes_t1 + 3 * img_q_bytes  # 49 -> 196 adds 3x patch tensor

    res: Dict[str, Any] = {
        "tier1_total_mb": float(bytes_t1 / (1024 ** 2)),
        "tier1_img_q_49patch_mb": float(img_q_bytes / (1024 ** 2)),
        "tier1_projected_196patch_mb": float(projected_196_bytes / (1024 ** 2)),
        "patch_compression_ratio": 4.0,
    }

    if dataset_key == "eedi":
        ocr_path = "data/features/Eedi/ocr_texts_q.jsonl"
        sol_path = "data/features/Eedi/solutions_s.jsonl"
        if os.path.exists(ocr_path) and os.path.exists(sol_path):
            q_recs = [json.loads(line) for line in open(ocr_path, "r", encoding="utf-8")]
            s_recs = [json.loads(line) for line in open(sol_path, "r", encoding="utf-8")]
            vis_q = [r for r in q_recs if r.get("has_stem_diagram", False)]
            txt_q = [r for r in q_recs if not r.get("has_stem_diagram", False)]
            nonempty_summary = [r for r in vis_q if str(r.get("stem_visual_summary", "")).strip()]
            opt_diag_tag = [r for r in vis_q if "[VISUAL_DIAGRAM_OPTION_" in str(r.get("text_q", ""))]
            summary_word_lens = [len(str(r.get("stem_visual_summary", "")).split()) for r in nonempty_summary]
            sol_vlm = [r for r in s_recs if "vl" in str(r.get("model_used", "")).lower()]
            sol_llm = [r for r in s_recs if "vl" not in str(r.get("model_used", "")).lower()]
            res["eedi_vlm_overlap"] = {
                "total_unique_questions": len(q_recs),
                "visual_questions": len(vis_q),
                "text_only_questions": len(txt_q),
                "visual_with_nonempty_stem_summary": len(nonempty_summary),
                "visual_with_nonempty_stem_summary_pct": float(100.0 * len(nonempty_summary) / max(len(vis_q), 1)),
                "mean_stem_summary_words": float(np.mean(summary_word_lens)) if summary_word_lens else 0.0,
                "visual_with_diagram_option_placeholders": len(opt_diag_tag),
                "solutions_generated_by_vlm": len(sol_vlm),
                "solutions_generated_by_text_llm": len(sol_llm),
                "mean_solution_chars_vlm": float(np.mean([len(r.get("text_s", "")) for r in sol_vlm])) if sol_vlm else 0.0,
                "mean_solution_chars_llm": float(np.mean([len(r.get("text_s", "")) for r in sol_llm])) if sol_llm else 0.0,
            }

    return res


# ---------------------------------------------------------------------------
# Master Local Runner per Dataset
# ---------------------------------------------------------------------------

def run_all_local_checks_for_dataset(
    dataset_key: str,
    device_str: str = "cpu",
    n_bootstrap: int = 2000,
    max_mono_windows_xes: int = 500,
    out_dir: str = "outputs/reports/acd_mmkt_v3/local_validation",
) -> Dict[str, Any]:
    """Execute all 9 local diagnostic modules for one dataset ('eedi' or 'xes3g5m')."""
    t0 = time.perf_counter()
    os.makedirs(out_dir, exist_ok=True)
    device = resolve_local_device(device_str)

    if dataset_key == "eedi":
        data_dir = "data/processed/Eedi"
        ckpt_root = "outputs/checkpoints/acd_mmkt_v3/eedi"
        max_mono_w = None  # 100% of 1,353 windows (124,960 steps)
    else:
        data_dir = "data/processed/XES3G5M"
        ckpt_root = "outputs/checkpoints/acd_mmkt_v3/xes3g5m"
        max_mono_w = max_mono_windows_xes

    print(f"\n{'='*72}\nRunning Local Validation Suite for [{dataset_key.upper()}] on {device}\n{'='*72}")

    ctx = build_aligned_test_context(dataset_key, data_dir)
    print(f"[1/9] Statistical & Calibration Audit ({len(ctx['targets']):,} eval steps, {ctx['num_students']:,} students)...")
    stat_res = run_statistical_calibration_audit(dataset_key, data_dir, ckpt_root, ctx, n_bootstrap=n_bootstrap)

    print("[2/9] Loading static item bank & running Offline 2PL-IRT + C6/C11/C13 Psychometric Audit...")
    static_bank = load_static_item_bank_for_dataset(dataset_key, data_dir, model_type="acd_mmkt_v3")
    psych_res = run_psychometric_c6_c11_c13_audit(dataset_key, data_dir, ckpt_root, static_bank, device, out_dir)
    f0_props = psych_res.pop("f0_props")

    aux_meta = load_acd_v3_fold_metadata(data_dir, val_fold=0, num_questions=int(static_bank["modality_masks"].size(0)))
    mu_prior_f0 = aux_meta["mu_concept_prior"]
    f0_ckpt_path = os.path.join(ckpt_root, "acd_mmkt_v3_full_5fold/acd_mmkt_v3_fold0/best_model.pt")
    f0_model, _ = load_trained_acd_v3(f0_ckpt_path, static_bank, device)

    print("[3/9] C12 Exact Total-Derivative Monotonicity & Counterfactual Audit...")
    c12_res = run_c12_monotonicity_audit(dataset_key, f0_model, ctx, mu_prior_f0, device, max_windows=max_mono_w)

    print("[4/9] C4 Cognitive Gate & Forced Missing-Image Stress Test...")
    c4_res = run_c4_gate_and_stress_test(dataset_key, f0_model, static_bank, f0_props, ctx, mu_prior_f0, device)

    print("[5/9] C7 Signed Visual Cognitive Load Audit & Blind Sheet...")
    c7_res = run_c7_visual_load_audit(dataset_key, static_bank, f0_props, ctx, out_dir)

    print("[6/9] C8 Gram-Schmidt Geometry & Linear Probing...")
    c8_res = run_c8_gram_schmidt_and_probe(dataset_key, f0_model, static_bank, f0_props, device)

    print("[8/9] ERASER Faithfulness Suite (C2 Text, C3 Spatial, C9/C12 History)...")
    eraser_res = run_eraser_faithfulness_suite(dataset_key, f0_model, static_bank, ctx, mu_prior_f0, device)

    del f0_model
    print("[7/9] C9 & C10 Representation Geometry & Ebbinghaus Convergence Audit...")
    c9_c10_res = run_c9_c10_geometry_and_decay_audit(dataset_key, ckpt_root, static_item_bank=static_bank, ctx=ctx, mu_concept_prior=mu_prior_f0, device=device)

    print("[9/9] C1 Storage & Eedi VLM Overlap Audit...")
    c1_res = run_c1_storage_and_eedi_vlm_audit(dataset_key, static_bank)

    elapsed = time.perf_counter() - t0
    print(f"Completed [{dataset_key.upper()}] local validation in {elapsed:.1f}s.")

    return {
        "dataset": dataset_key,
        "elapsed_seconds": float(elapsed),
        "statistical_and_calibration": stat_res,
        "psychometrics_c6_c11_c13": psych_res,
        "c12_monotonicity": c12_res,
        "c4_cognitive_gate": c4_res,
        "c7_signed_visual_load": c7_res,
        "c8_gram_schmidt_and_probe": c8_res,
        "c9_c10_geometry_and_decay": c9_c10_res,
        "eraser_faithfulness": eraser_res,
        "c1_storage_and_vlm": c1_res,
    }
