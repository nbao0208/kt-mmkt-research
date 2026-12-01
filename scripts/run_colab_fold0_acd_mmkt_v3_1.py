"""
Fold-0 Experiment Orchestrator & Markdown Synthesizer for ACD-MMKTv3.1 (Google Colab & Local).

Trains and thoroughly evaluates ACD-MMKTv3.1 strictly on Fold 0 across Eedi and/or XES3G5M:
- Default main variants (1 seed = 42, concise):
  1. `standard`: 0-layer Semantic KC + Stream 1 Causal Self-Attn (exact default spec).
  2. `pairwise_gcn`: 1-layer Pairwise Co-Occurrence GCN + Stream 1 Causal Self-Attn.
- Optional opt-in variants via `--variants`:
  * `lite`: 0-layer Semantic KC without Stream 1 Causal Self-Attn (-66,304 params).
  * `no_vpost`: `standard` with `post_diag_mode="none"` on Eedi (fair comparison vs AKT Early Fusion).

Post-training diagnostics executed automatically for every variant:
1. Global & Student-Clustered metrics (AUC, ACC, Brier, LogLoss, ECE, Student Macro-AUC) + targeted slices.
2. Psychometric 2PL-IRT alignment (rho(tilde_mu, b_IRT) warm/rare, rho(a_q, a_IRT), CV(a_q), epsilon_q stats,
   Eedi Task 3 expert pairs, Eedi cognitive gate Geometry vs Algebra Cliff's delta).
3. Exact total-derivative monotonicity audit via patched `run_c12_monotonicity_audit` (|d(theta)/d(tilde_mu)| == 0).
4. Fixed 100% forced missing-image stress test passing modified modality_masks with use_cache=False.
5. Sample 4-Tier Explainability Markdown report (including Tier-2 epsilon_q).
6. Paired Student-Clustered Bootstrap (2,000 reps) + DeLong + Holm-Bonferroni against available Fold-0 references
   and synthesis to `outputs/reports/acd_mmkt_v3_1_fold0_results.md` and `.json`.
"""

from __future__ import annotations

import argparse
import copy
import gc
import json
import os
import shutil
import sys
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import scipy.stats as stats
import torch
from torch.utils.data import DataLoader

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.data.dataset_router import get_dataloaders_for_dataset, resolve_dataset_paths
from src.evaluation.acd_v3_explainability import ACDv3ExplainabilityEngine
from src.evaluation.benchmark_statistics import (
    StudentClusterBootstrap,
    compute_binary_metrics,
    delong_pairwise_tests,
    holm_bonferroni,
    student_macro_auc,
)
from src.evaluation.eedi_test_context import evaluate_task3_expert_pairs
from src.evaluation.local_validation_suite import (
    build_aligned_test_context,
    cliffs_delta,
    fit_offline_2pl_irt_fold_train,
    run_c12_monotonicity_audit,
    safe_pearson,
    safe_spearman,
)
from src.models.mmkt.acd_mmkt_v3_1 import ACDMMKTv3_1
from src.training.acd_v3_1_trainer import ACDMMKTv3_1Trainer
from src.utils.config import load_yaml_config
from src.utils.logger import get_logger
from src.utils.seed import set_seed


# ---------------------------------------------------------------------------
# Variant Registry
# ---------------------------------------------------------------------------

@dataclass
class V31VariantSpec:
    """Configuration specification for one ACD-MMKTv3.1 Fold-0 experiment variant."""

    variant_id: str
    title: str
    datasets: Tuple[str, ...] = ("eedi", "xes3g5m")
    model_overrides: Dict[str, Any] = field(default_factory=dict)


VARIANT_REGISTRY: Dict[str, V31VariantSpec] = {
    "standard": V31VariantSpec(
        variant_id="standard",
        title="ACD-MMKTv3.1 Standard (0-Layer Semantic KC + Exercise Attn)",
        datasets=("eedi", "xes3g5m"),
        model_overrides={"concept_mode": "zero_layer_semantic", "gcn_layers": 1, "use_exercise_attn": True},
    ),
    "pairwise_gcn": V31VariantSpec(
        variant_id="pairwise_gcn",
        title="ACD-MMKTv3.1 Pairwise GCN (1-Layer Co-Occurrence GCN + Exercise Attn)",
        datasets=("eedi", "xes3g5m"),
        model_overrides={"concept_mode": "pairwise_gcn", "gcn_layers": 1, "use_exercise_attn": True},
    ),
    "lite": V31VariantSpec(
        variant_id="lite",
        title="ACD-MMKTv3.1 Lite (0-Layer Semantic KC, No Exercise Attn)",
        datasets=("eedi", "xes3g5m"),
        model_overrides={"concept_mode": "zero_layer_semantic", "gcn_layers": 1, "use_exercise_attn": False},
    ),
    "no_vpost": V31VariantSpec(
        variant_id="no_vpost",
        title="ACD-MMKTv3.1 Fair Eedi (0-Layer Semantic KC, post_diag_mode=none)",
        datasets=("eedi",),
        model_overrides={
            "concept_mode": "zero_layer_semantic",
            "gcn_layers": 1,
            "use_exercise_attn": True,
            "post_diag_mode": "none",
        },
    ),
}


# ---------------------------------------------------------------------------
# Evaluation & Diagnostic Helpers
# ---------------------------------------------------------------------------

@torch.no_grad()
def _evaluate_predictions(
    model: ACDMMKTv3_1,
    test_loader: DataLoader,
    mu_concept_prior: torch.Tensor,
    device: torch.device,
) -> Tuple[np.ndarray, np.ndarray]:
    """Run deterministic inference on test_loader using precomputed item bank cache."""
    model.eval()
    model.precompute_item_bank_cache(mu_concept_prior.to(device), chunk_size=256)
    preds, targets = [], []
    for batch in test_loader:
        batch = {k: (v.to(device, non_blocking=True) if isinstance(v, torch.Tensor) else v) for k, v in batch.items()}
        em = batch.get("eval_mask", batch["loss_mask"]).bool()
        out = model(batch, mu_concept_prior=mu_concept_prior.to(device), use_cache=True)
        if em.any():
            preds.append(out["probs"][em].detach().float().cpu().numpy())
            targets.append(batch["r_seq"][em].detach().cpu().numpy())
    model.clear_item_bank_cache()
    return np.concatenate(preds), np.concatenate(targets)


@torch.no_grad()
def _run_stress_test_drop100(
    model: ACDMMKTv3_1,
    test_loader: DataLoader,
    mu_concept_prior: torch.Tensor,
    ctx: Dict[str, Any],
    device: torch.device,
) -> Dict[str, float]:
    """
    Fixed 100% Forced Missing-Image Stress Test:
    Explicitly zeroes batch["modality_masks"][:, :, 0] = 0.0 and runs use_cache=False
    so has_custom_masks=True enforces genuine visual channel removal on every visual item.
    """
    model.eval()
    model.clear_item_bank_cache()
    preds, targets = [], []
    mu_dev = mu_concept_prior.to(device)

    for batch in test_loader:
        batch_dev = {}
        for k, v in batch.items():
            if isinstance(v, torch.Tensor):
                batch_dev[k] = v.to(device, non_blocking=True).clone() if k == "modality_masks" else v.to(device, non_blocking=True)
            else:
                batch_dev[k] = v
        if "modality_masks" in batch_dev and batch_dev["modality_masks"] is not None:
            batch_dev["modality_masks"][..., 0] = 0.0
        em = batch_dev.get("eval_mask", batch_dev["loss_mask"]).bool()
        out = model(batch_dev, mu_concept_prior=mu_dev, use_cache=False)
        if em.any():
            preds.append(out["probs"][em].detach().float().cpu().numpy())
            targets.append(batch_dev["r_seq"][em].detach().cpu().numpy())

    p_drop = np.concatenate(preds)
    t_drop = np.concatenate(targets)
    vm = ctx["strata"]["q_stem_image"]
    return {
        "overall_auc": float(compute_binary_metrics(p_drop, t_drop)["auc"]),
        "visual_slice_auc": float(compute_binary_metrics(p_drop[vm], t_drop[vm])["auc"]) if np.any(vm) else float("nan"),
    }


def _run_psychometric_audit(
    model: ACDMMKTv3_1,
    dataset_key: str,
    data_dir: str,
    static_bank: Dict[str, Any],
    irt_fit: Dict[str, Any],
    mu_prior: torch.Tensor,
    device: torch.device,
) -> Dict[str, Any]:
    """Measure 2PL-IRT alignment, LLTM-R residual statistics, Task 3 pairs, and cognitive gate domain separation."""
    model.eval()
    model.precompute_item_bank_cache(mu_prior.to(device), chunk_size=256)
    props = model.cached_item_properties
    tmu = props["tilde_mu"].cpu().numpy()
    aq = props["a_q"].cpu().numpy()
    eps_q = props["epsilon_q"].cpu().numpy()
    d_stem = props["delta_mu_stem"].cpu().numpy()
    d_sol = props["delta_mu_sol"].cpu().numpy()
    lam_all = props["bar_lambda_q"].cpu().numpy().reshape(-1)
    model.clear_item_bank_cache()

    aux = torch.load(os.path.join(data_dir, "acd_v3_aux_metadata.pt"), map_location="cpu", weights_only=False)
    nq = aux["N_q_folds"][0].numpy()
    warm = nq >= 30
    rare = nq <= 10
    ge50 = nq >= 50
    seen = nq > 0
    unseen = ~seen

    b_irt = irt_fit["b_q_irt"].numpy()
    a_irt = irt_fit["a_q_irt"].numpy()

    res: Dict[str, Any] = {
        "tilde_mu_vs_b_irt_warm_spearman": safe_spearman(tmu[warm], b_irt[warm]),
        "tilde_mu_vs_b_irt_warm_pearson": safe_pearson(tmu[warm], b_irt[warm]),
        "tilde_mu_vs_b_irt_rare_spearman": safe_spearman(tmu[rare], b_irt[rare]) if np.sum(rare) >= 5 else {"rho": float("nan"), "n": int(np.sum(rare))},
        "a_q_vs_a_irt_ge50_spearman": safe_spearman(aq[ge50], a_irt[ge50]),
        "a_q_vs_a_irt_ge50_pearson": safe_pearson(aq[ge50], a_irt[ge50]),
        "a_q_mean": float(np.mean(aq)),
        "a_q_std": float(np.std(aq)),
        "a_q_cv": float(np.std(aq) / max(float(np.mean(aq)), 1e-8)),
        "abs_mean_delta_stem": float(np.abs(np.mean(d_stem))),
        "abs_mean_delta_sol": float(np.abs(np.mean(d_sol))),
        "epsilon_q_seen_mean": float(np.mean(eps_q[seen])) if np.any(seen) else 0.0,
        "epsilon_q_seen_std": float(np.std(eps_q[seen])) if np.any(seen) else 0.0,
        "epsilon_q_seen_abs_max": float(np.max(np.abs(eps_q[seen]))) if np.any(seen) else 0.0,
        "epsilon_q_unseen_abs_max": float(np.max(np.abs(eps_q[unseen]))) if np.any(unseen) else 0.0,
    }

    if dataset_key == "eedi" and "task3_expert_pairs" in aux:
        res["task3"] = evaluate_task3_expert_pairs(aq, tmu, aux["task3_expert_pairs"])

    # Cognitive gate separation (Geometry vs Algebra on Eedi visual items)
    mod_masks = static_bank["modality_masks"].numpy()
    vis_mask = mod_masks[:, 0] > 0.5
    if dataset_key == "eedi":
        s_ctx = static_bank["question_static_ctx"].numpy()
        geom = lam_all[vis_mask & (s_ctx[:, 2] > 0.5)]
        alg = lam_all[vis_mask & (s_ctx[:, 3] > 0.5)]
        if len(geom) >= 5 and len(alg) >= 5:
            u_res = stats.mannwhitneyu(geom, alg, alternative="two-sided")
            res["gate_geom_vs_algebra"] = {
                "mean_geom": float(np.mean(geom)),
                "mean_algebra": float(np.mean(alg)),
                "cliffs_delta": float(cliffs_delta(geom, alg)),
                "mann_whitney_p": float(u_res.pvalue),
            }
    res["gate_visual_mean"] = float(np.mean(lam_all[vis_mask])) if np.any(vis_mask) else 0.0
    res["gate_non_visual_max_leak"] = float(np.max(np.abs(lam_all[~vis_mask]))) if np.any(~vis_mask) else 0.0
    return res


def _save_sample_explanation(
    model: ACDMMKTv3_1,
    test_loader: DataLoader,
    data_dir: str,
    mu_prior: torch.Tensor,
    device: torch.device,
    out_md_path: str,
) -> None:
    """Extract and save one 4-Tier LLTM-R explainability report sample."""
    aux_path = os.path.join(data_dir, "acd_v3_aux_metadata.pt")
    engine = ACDv3ExplainabilityEngine(model=model, aux_metadata_path=aux_path, device=device)
    first_batch = next(iter(test_loader))
    explanation = engine.explain_interaction(
        batch=first_batch,
        sample_idx=0,
        target_step=-1,
        mu_concept_prior=mu_prior.to(device),
    )
    report_md = engine.format_markdown_report(explanation)
    with open(out_md_path, "w", encoding="utf-8") as f:
        f.write(report_md)


# ---------------------------------------------------------------------------
# Single Experiment Runner (Fold 0)
# ---------------------------------------------------------------------------

def execute_v3_1_experiment(
    spec: V31VariantSpec,
    dataset_key: str,
    seed: int,
    multi_seed: bool,
    profile_cfg: Dict[str, Any],
    num_epochs_override: Optional[int],
    out_root: str,
    force: bool,
    drive_backup_dir: Optional[str],
    logger: Any,
) -> Dict[str, Any]:
    """Train, evaluate, audit, and persist one ACD-MMKTv3.1 Fold-0 experiment."""
    exp_id = f"v3_1_{spec.variant_id}" if (seed == 42 and not multi_seed) else f"v3_1_{spec.variant_id}_s{seed}"
    exp_dir = os.path.join(out_root, dataset_key, exp_id)
    res_json_path = os.path.join(exp_dir, "result.json")

    if os.path.exists(res_json_path) and not force:
        logger.info(f"[SKIP] {dataset_key}/{exp_id} already completed.")
        with open(res_json_path, "r", encoding="utf-8") as f:
            return json.load(f)

    os.makedirs(exp_dir, exist_ok=True)
    ds_cfg = load_yaml_config("configs/dataset/eedi_task34.yaml" if dataset_key == "eedi" else "configs/dataset/xes3g5m.yaml")
    tr_cfg = load_yaml_config("configs/train_acd_mmkt_v3_1_eedi.yaml" if dataset_key == "eedi" else "configs/train_acd_mmkt_v3_1.yaml")
    model_cfg = load_yaml_config("configs/model/acd_mmkt_v3_1.yaml")
    paths = resolve_dataset_paths(dataset_key=dataset_key, dataset_cfg=ds_cfg, train_cfg=tr_cfg)
    data_dir = paths["data_dir"]

    tr_merged = copy.deepcopy(tr_cfg)
    for k, v in profile_cfg.items():
        tr_merged[k] = v
    if num_epochs_override is not None:
        tr_merged["num_epochs"] = num_epochs_override

    set_seed(seed)

    device_str = str(tr_merged.get("device", "cuda:0" if torch.cuda.is_available() else "cpu"))
    device = torch.device(device_str)
    precision = str(tr_merged.get("precision", "amp_fp16" if device.type == "cuda" else "fp32"))
    batch_size = int(tr_merged.get("batch_size", 64))
    test_batch_size = int(tr_merged.get("test_batch_size", 128))
    num_workers = int(tr_merged.get("num_workers", 2))
    grad_accum = int(tr_merged.get("grad_accum_steps", 1))
    num_epochs = int(tr_merged.get("num_epochs", 50))
    p_drop = float(tr_merged.get("p_drop", 0.15))

    post_diag_mode = str(spec.model_overrides.get("post_diag_mode", tr_merged.get("post_diag_mode", "none")))
    num_questions = int(ds_cfg.get("num_questions", 7652))
    num_kcs = int(ds_cfg.get("num_kcs", 1175))

    # Load DataLoaders & Static Item Bank
    train_loader, val_loader, test_loader, static_bank = get_dataloaders_for_dataset(
        dataset_key=dataset_key,
        data_dir=data_dir,
        val_fold=0,
        model_type="acd_mmkt_v3_1",
        batch_size=batch_size,
        test_batch_size=test_batch_size,
        p_drop=p_drop,
        test_stride=int(tr_merged.get("test_stride", 100)),
        num_workers=num_workers,
        test_split=str(tr_merged.get("test_split", "unified")),
    )

    item_bank_meta = train_loader.dataset.get_static_item_bank()
    n_q = item_bank_meta.get("N_q")
    mu_concept_prior = item_bank_meta.get("mu_concept")

    # Fit or load leak-free Fold-0 Train 2PL-IRT targets
    irt_path = os.path.join("outputs/reports/local_validation", f"{dataset_key}_fold0_offline_2pl_irt.pt")
    irt_fit = fit_offline_2pl_irt_fold_train(
        dataset_key=dataset_key,
        data_dir=data_dir,
        num_questions=num_questions,
        out_path=irt_path,
        device=device,
        val_fold=0,
    )
    b_q_irt_tensor = irt_fit["b_q_irt"]

    m_kwargs: Dict[str, Any] = {
        "d_raw_txt": int(model_cfg.get("d_raw_txt", 768)),
        "d_raw_img": int(model_cfg.get("d_raw_img", 768)),
        "d_model": int(model_cfg.get("d_model", 128)),
        "num_heads": int(model_cfg.get("num_heads", 4)),
        "max_seq_len": int(model_cfg.get("max_seq_len", 200)),
        "dropout": float(model_cfg.get("dropout", 0.15)),
        "p_drop": p_drop,
        "concept_mode": str(model_cfg.get("concept_mode", "zero_layer_semantic")),
        "gcn_layers": int(model_cfg.get("gcn_layers", 1)),
        "gamma_vis": float(model_cfg.get("gamma_vis", 1.5)),
        "delta_a": float(model_cfg.get("delta_a", 0.1)),
        "use_solution": bool(model_cfg.get("use_solution", True)),
        "use_visual": bool(model_cfg.get("use_visual", True)),
        "use_exercise_attn": bool(model_cfg.get("use_exercise_attn", True)),
        "use_lltm_r_residual": bool(model_cfg.get("use_lltm_r_residual", True)),
        "post_diag_mode": post_diag_mode,
    }
    m_kwargs.update(spec.model_overrides)

    model = ACDMMKTv3_1(static_item_bank=static_bank, **m_kwargs)
    n_params = int(sum(p.numel() for p in model.parameters() if p.requires_grad))
    logger.info(f"[{dataset_key.upper()} | {exp_id}] Trainable params: {n_params:,} | config={m_kwargs}")

    trainer = ACDMMKTv3_1Trainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        b_q_irt=b_q_irt_tensor,
        test_loader=test_loader,
        n_q=n_q,
        mu_concept_prior=mu_concept_prior,
        lr=float(tr_merged.get("lr", 1e-3)),
        weight_decay=float(tr_merged.get("weight_decay", 1e-4)),
        max_grad_norm=float(tr_merged.get("max_grad_norm", 1.0)),
        patience=int(tr_merged.get("patience", 10)),
        device=device,
        precision=precision,
        grad_accum_steps=grad_accum,
        save_dir=exp_dir,
        val_fold=0,
        model_cfg={**m_kwargs, "dataset_name": paths["display_name"], "num_questions": num_questions, "num_kcs": num_kcs},
        warmup_epochs=int(tr_merged.get("warmup_epochs", 2)),
        eta_min=float(tr_merged.get("eta_min", 1e-5)),
        beta_d=float(tr_merged.get("beta_d", 0.20)),
        lambda_sparse=float(tr_merged.get("lambda_sparse", 0.01)),
        lambda_epsilon=float(tr_merged.get("lambda_epsilon", 0.01)),
        kappa=float(tr_merged.get("kappa", 10.0)),
        logger=logger,
    )
    tr_res = trainer.train(num_epochs=num_epochs)

    # Load best checkpoint and run comprehensive Fold-0 evaluations
    ckpt = torch.load(os.path.join(exp_dir, "best_model.pt"), map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    preds, targets = _evaluate_predictions(model, test_loader, mu_concept_prior, device)
    np.save(os.path.join(exp_dir, "test_predictions.npy"), preds)
    np.save(os.path.join(exp_dir, "test_targets.npy"), targets)

    ctx = build_aligned_test_context(dataset_key, data_dir)
    bm = compute_binary_metrics(preds, targets)
    bm["student_macro_auc"] = student_macro_auc(preds, targets, ctx["student_index"])["macro_auc"]

    slice_aucs: Dict[str, float] = {}
    for skey in (
        "q_stem_image",
        "q_text_only",
        "freq_rare_le10",
        "multi_kc",
        "long_gap_1d",
        "long_gap_7d",
        "kc_first_exposure",
        "after_dom_misconception",
        "after_overconfident_error",
    ):
        if skey in ctx["strata"]:
            sm = ctx["strata"][skey]
            if np.sum(sm) >= 20 and len(np.unique(targets[sm])) == 2:
                slice_aucs[skey] = float(compute_binary_metrics(preds[sm], targets[sm])["auc"])

    logger.info(f"[{dataset_key.upper()} | {exp_id}] Running psychometric, monotonicity, and stress-test audits...")
    psych_res = _run_psychometric_audit(model, dataset_key, data_dir, static_bank, irt_fit, mu_concept_prior, device)
    mono_max_w = None if dataset_key == "eedi" else 300
    mono_res = run_c12_monotonicity_audit(dataset_key, model, ctx, mu_concept_prior, device, max_windows=mono_max_w)
    stress_res = _run_stress_test_drop100(model, test_loader, mu_concept_prior, ctx, device)
    _save_sample_explanation(model, test_loader, data_dir, mu_concept_prior, device, os.path.join(exp_dir, "explain_sample.md"))

    payload: Dict[str, Any] = {
        "exp_id": exp_id,
        "variant_id": spec.variant_id,
        "seed": seed,
        "title": spec.title,
        "dataset": dataset_key,
        "num_params": n_params,
        "model_cfg": m_kwargs,
        "best_epoch": int(tr_res["best_epoch"]),
        "best_val_auc": float(tr_res["best_val_auc"]),
        "total_time_mins": float(tr_res["total_time_mins"]),
        "test_metrics": bm,
        "slice_aucs": slice_aucs,
        "psychometric": psych_res,
        "monotonicity": mono_res,
        "stress_test_drop100": stress_res,
    }
    with open(res_json_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    if drive_backup_dir:
        shutil.copytree(exp_dir, os.path.join(drive_backup_dir, dataset_key, exp_id), dirs_exist_ok=True)

    del model, trainer, static_bank
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return payload


# ---------------------------------------------------------------------------
# Report Synthesizer (Bootstrap + DeLong + Holm-Bonferroni)
# ---------------------------------------------------------------------------

def _discover_reference_predictions(dataset_key: str) -> Dict[str, np.ndarray]:
    """Locate available Fold-0 reference test_predictions.npy for statistical comparison."""
    refs: Dict[str, np.ndarray] = {}
    ckpt_root = "outputs/checkpoints/eedi" if dataset_key == "eedi" else "outputs/checkpoints"
    candidates = {
        "ref_v3_full": os.path.join(ckpt_root, "acd_mmkt_v3_full_5fold/acd_mmkt_v3_fold0/test_predictions.npy"),
        "sota_akt_early_fusion": os.path.join("outputs/checkpoints/colab_fold0_validation", dataset_key, "sota_akt_early_fusion/test_predictions.npy"),
        "c10_pairwise_realtime_repair": os.path.join("outputs/checkpoints/colab_fold0_validation", dataset_key, "c10_pairwise_realtime_repair/test_predictions.npy"),
        "c13_irt_target_supervision": os.path.join("outputs/checkpoints/colab_fold0_validation", dataset_key, "c13_irt_target_supervision/test_predictions.npy"),
        "acd_mmkt_v3_repaired_full": os.path.join("outputs/checkpoints/colab_fold0_validation", dataset_key, "acd_mmkt_v3_repaired_full/test_predictions.npy"),
    }
    for name, path in candidates.items():
        if os.path.exists(path):
            refs[name] = np.load(path).astype(np.float64)
    return refs


def synthesize_v3_1_fold0_report(
    datasets: List[str],
    out_root: str,
    report_md_path: str = "outputs/reports/acd_mmkt_v3_1_fold0_results.md",
    report_json_path: str = "outputs/reports/acd_mmkt_v3_1_fold0_results.json",
) -> None:
    """Aggregate Fold-0 results for ACD-MMKTv3.1, run paired statistical tests, and export Markdown + JSON."""
    lines = [
        "# Kết Quả Thực Nghiệm Mô Hình ACD-MMKTv3.1 Trên Fold 0 (XES3G5M & Eedi)",
        "",
        "Báo cáo này tổng hợp tự động kết quả huấn luyện, đánh giá phân tầng, kiểm toán tâm trắc học 2PL-IRT, "
        "kiểm toán đơn điệu đạo hàm toàn phần và stress-test mất ảnh cho **ACD-MMKTv3.1** trên **Fold 0**, "
        "kèm đối sánh ghép cặp (**Student-Clustered Paired Bootstrap 2,000 lần**, **DeLong**, **Holm–Bonferroni**) với các mốc tham chiếu.",
        "",
    ]
    master_json: Dict[str, Any] = {}

    for ds in datasets:
        ds_dir = os.path.join(out_root, ds)
        if not os.path.exists(ds_dir):
            continue

        data_dir = "data/processed/Eedi" if ds == "eedi" else "data/processed/XES3G5M"
        ctx = build_aligned_test_context(ds, data_dir)
        targets = ctx["targets"]
        student_idx = ctx["student_index"]

        exp_records: Dict[str, Dict[str, Any]] = {}
        pred_map: Dict[str, np.ndarray] = {}
        point_map: Dict[str, Dict[str, float]] = {}

        refs = _discover_reference_predictions(ds)
        ref_metrics_map: Dict[str, Dict[str, float]] = {}
        for rname, rpreds in refs.items():
            if len(rpreds) == len(targets):
                pred_map[rname] = rpreds
                rm = compute_binary_metrics(rpreds, targets)
                rm["student_macro_auc"] = student_macro_auc(rpreds, targets, student_idx)["macro_auc"]
                point_map[rname] = rm
                ref_metrics_map[rname] = rm

        for sub in sorted(os.listdir(ds_dir)):
            rj = os.path.join(ds_dir, sub, "result.json")
            pp = os.path.join(ds_dir, sub, "test_predictions.npy")
            if not os.path.exists(rj):
                continue
            with open(rj, "r", encoding="utf-8") as f:
                rec = json.load(f)
            exp_records[sub] = rec
            if os.path.exists(pp) and "test_metrics" in rec:
                pred_map[sub] = np.load(pp).astype(np.float64)
                point_map[sub] = rec["test_metrics"]

        if not exp_records:
            continue

        # Run paired bootstrap & DeLong against available references (primarily ref_v3_full if present)
        comparisons: Dict[str, Dict[str, Any]] = {}
        available_refs = [r for r in ("ref_v3_full", "sota_akt_early_fusion", "c10_pairwise_realtime_repair", "acd_mmkt_v3_repaired_full") if r in pred_map]
        if available_refs and len(pred_map) > len(available_refs):
            boot = StudentClusterBootstrap(pred_map, targets, student_idx, num_replicates=2000, seed=2026)
            reps = boot.run()
            bsum = boot.summarize(reps, point_map, alpha=0.05)
            dl = delong_pairwise_tests(pred_map, targets)

            for ref_key in available_refs:
                p_boot_raw, p_dl_raw = {}, {}
                comp_rows: Dict[str, Any] = {}
                for exp_id in exp_records:
                    if exp_id not in pred_map:
                        continue
                    pk = f"{ref_key}__vs__{exp_id}"
                    if pk in bsum["pairwise"] and pk in dl:
                        row = bsum["pairwise"][pk]
                        d_row = dl[pk]
                        p_boot_raw[exp_id] = float(row["p_value_auc"])
                        p_dl_raw[exp_id] = float(d_row["p_value"])
                        comp_rows[exp_id] = {
                            "delta_auc": float(point_map[exp_id]["auc"] - point_map[ref_key]["auc"]),
                            "ci95_low": float(-row["delta_auc_ci_high"]),
                            "ci95_high": float(-row["delta_auc_ci_low"]),
                            "p_boot": float(row["p_value_auc"]),
                            "p_delong": float(d_row["p_value"]),
                        }
                hb_b = holm_bonferroni(p_boot_raw) if p_boot_raw else {}
                hb_d = holm_bonferroni(p_dl_raw) if p_dl_raw else {}
                for exp_id in comp_rows:
                    comp_rows[exp_id]["p_boot_holm"] = float(hb_b[exp_id])
                    comp_rows[exp_id]["p_delong_holm"] = float(hb_d[exp_id])
                comparisons[ref_key] = comp_rows

        master_json[ds] = {
            "ref_metrics": ref_metrics_map,
            "experiments": exp_records,
            "comparisons": comparisons,
        }

        lines.append(f"## Tập dữ liệu: {ds.upper()} (Fold 0)")
        lines.append("")
        if ref_metrics_map:
            lines.append("**Mốc tham chiếu Fold-0 hiện có:**")
            for rname, rm in ref_metrics_map.items():
                lines.append(
                    f"- `{rname}`: AUC = `{rm['auc']:.4f}`, ACC = `{rm['acc']*100:.2f}%`, "
                    f"Brier = `{rm['brier']:.4f}`, ECE = `{rm['ece']:.4f}`"
                )
            lines.append("")

        primary_ref = "ref_v3_full" if "ref_v3_full" in comparisons else (available_refs[0] if available_refs else None)
        ref_label = primary_ref or "Ref"
        lines.append(f"### 1. Hiệu Năng Dự Đoán & Hiệu Chuẩn (`{ds.upper()}`)")
        lines.append(
            f"| Mã thí nghiệm | Seed | Tham số | Epoch | AUC | Macro-AUC | ACC (%) | Brier | LogLoss | ECE | ΔAUC vs `{ref_label}` [95% CI] | p_boot (Holm) | p_DeLong (Holm) |"
        )
        lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")

        for exp_id, rec in sorted(exp_records.items()):
            tm = rec["test_metrics"]
            comp = comparisons.get(primary_ref, {}).get(exp_id, {}) if primary_ref else {}
            d_str = f"{comp['delta_auc']:+.4f} [{comp['ci95_low']:+.4f}, {comp['ci95_high']:+.4f}]" if comp else "—"
            pb_str = f"{comp['p_boot_holm']:.3e}" if comp else "—"
            pd_str = f"{comp['p_delong_holm']:.3e}" if comp else "—"
            lines.append(
                f"| `{exp_id}` | {rec.get('seed', 42)} | {rec.get('num_params', 0):,} | {rec.get('best_epoch', 0) + 1} | "
                f"**{tm['auc']:.4f}** | {tm.get('student_macro_auc', 0.0):.4f} | {tm['acc']*100:.2f}% | "
                f"{tm['brier']:.4f} | {tm['log_loss']:.4f} | {tm['ece']:.4f} | {d_str} | {pb_str} | {pd_str} |"
            )
        lines.append("")

        # Secondary head-to-head comparisons (e.g., vs sota_akt_early_fusion, c10_pairwise_realtime_repair)
        other_refs = [r for r in available_refs if r != primary_ref]
        if other_refs:
            lines.append(f"### 2. Đối Chiếu Trực Tiếp Với Các Mốc SOTA & Bản Vá Trước (`{ds.upper()}`)")
            for rname in other_refs:
                for exp_id, comp in sorted(comparisons.get(rname, {}).items()):
                    lines.append(
                        f"- `{exp_id}` vs `{rname}`: ΔAUC = `{comp['delta_auc']:+.4f}` "
                        f"[{comp['ci95_low']:+.4f}, {comp['ci95_high']:+.4f}] "
                        f"($p_{{\\text{{boot, Holm}}}} = {comp['p_boot_holm']:.3e}$, "
                        f"$p_{{\\text{{DeLong, Holm}}}} = {comp['p_delong_holm']:.3e}$)"
                    )
            lines.append("")

        # Psychometric & Monotonicity & Stress-Test summary table
        lines.append(f"### 3. Kiểm Toán Tâm Trắc 2PL-IRT, Đơn Điệu Toàn Phần & Stress-Test (`{ds.upper()}`)")
        lines.append(
            "| Mã thí nghiệm | ρ(μ̃, b_IRT) Warm | ρ(a_q, a_IRT) | CV(a_q) | |ε_q| Max (Seen/Unseen) | |dθ/dμ̃| Max | Viol (%) | CF Viol (%) | Drop100 AUC (Vis) |"
        )
        lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
        for exp_id, rec in sorted(exp_records.items()):
            ps = rec.get("psychometric", {})
            mn = rec.get("monotonicity", {})
            st = rec.get("stress_test_drop100", {})
            cf_max = max(mn.get("counterfactual_violation_rates_pct", {"0": 0.0}).values())
            lines.append(
                f"| `{exp_id}` | {ps.get('tilde_mu_vs_b_irt_warm_spearman', {}).get('rho', float('nan')):.4f} | "
                f"{ps.get('a_q_vs_a_irt_ge50_spearman', {}).get('rho', float('nan')):.4f} | "
                f"{ps.get('a_q_cv', float('nan')):.4f} | "
                f"{ps.get('epsilon_q_seen_abs_max', 0.0):.3f} / {ps.get('epsilon_q_unseen_abs_max', 0.0):.3f} | "
                f"{mn.get('dtheta_dmu_abs_max', float('nan')):.2e} | "
                f"{mn.get('dphat_dmu_gt_0_violation_rate_pct', float('nan')):.4f}% | "
                f"{cf_max:.4f}% | "
                f"{st.get('overall_auc', float('nan')):.4f} ({st.get('visual_slice_auc', float('nan')):.4f}) |"
            )
        lines.append("")

        # Targeted Slices
        lines.append(f"### 4. Lát Cắt Mục Tiêu (`{ds.upper()}`)")
        for exp_id, rec in sorted(exp_records.items()):
            sl = rec.get("slice_aucs", {})
            if sl:
                sl_fmt = ", ".join(f"`{k}`={v:.4f}" for k, v in sl.items())
                lines.append(f"- **`{exp_id}`:** {sl_fmt}")
        lines.append("")

    os.makedirs(os.path.dirname(report_md_path), exist_ok=True)
    with open(report_md_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    with open(report_json_path, "w", encoding="utf-8") as f:
        json.dump(master_json, f, indent=2)
    print(f"Synthesized ACD-MMKTv3.1 Fold-0 Report -> {report_md_path}")


# ---------------------------------------------------------------------------
# CLI Entry Point
# ---------------------------------------------------------------------------

def parse_args():
    """Parse CLI arguments for Fold-0 ACD-MMKTv3.1 orchestrator."""
    parser = argparse.ArgumentParser(description="Fold-0 Colab Orchestrator for ACD-MMKTv3.1.")
    parser.add_argument("--dataset", type=str, choices=["eedi", "xes3g5m", "both"], default="both")
    parser.add_argument(
        "--variants",
        type=str,
        default="standard,pairwise_gcn",
        help="Comma-separated variant IDs from {standard, pairwise_gcn, lite, no_vpost}",
    )
    parser.add_argument("--seeds", type=str, default="42", help="Comma-separated random seeds (default: '42')")
    parser.add_argument("--profile", type=str, default="colab_t4", help="Hardware profile from train YAML")
    parser.add_argument("--num-epochs", type=int, default=None, help="Override training epochs")
    parser.add_argument("--out-root", type=str, default="outputs/checkpoints/acd_mmkt_v3_1_fold0")
    parser.add_argument("--drive-backup-dir", type=str, default=None)
    parser.add_argument("--force", action="store_true", help="Re-run even if result.json exists")
    parser.add_argument("--synthesize-only", action="store_true", help="Skip training and synthesize report only")
    parser.add_argument("--dry-run", action="store_true", help="Print scheduled runs without executing")
    return parser.parse_args()


def main():
    args = parse_args()
    datasets = ["eedi", "xes3g5m"] if args.dataset == "both" else [args.dataset]
    variant_ids = [v.strip() for v in args.variants.split(",") if v.strip()]
    for vid in variant_ids:
        if vid not in VARIANT_REGISTRY:
            raise ValueError(f"Unknown variant '{vid}'. Available: {list(VARIANT_REGISTRY.keys())}")
    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    multi_seed = len(seeds) > 1

    ref_cfg = load_yaml_config("configs/train_acd_mmkt_v3_1_eedi.yaml")
    prof_cfg = ref_cfg.get("profiles", {}).get(args.profile, {})
    logger = get_logger("colab_fold0_v3_1")

    if args.dry_run:
        print(f"=== DRY RUN: ACD-MMKTv3.1 Fold-0 (dataset={args.dataset}, variants={variant_ids}, seeds={seeds}, profile={args.profile}) ===")
        total = 0
        for ds in datasets:
            ds_specs = [VARIANT_REGISTRY[v] for v in variant_ids if ds in VARIANT_REGISTRY[v].datasets]
            print(f"\n[{ds.upper()}] {len(ds_specs) * len(seeds)} scheduled runs:")
            for sp in ds_specs:
                for sd in seeds:
                    eid = f"v3_1_{sp.variant_id}" if (sd == 42 and not multi_seed) else f"v3_1_{sp.variant_id}_s{sd}"
                    print(f"  - {eid:26s} | seed={sd} | {sp.title}")
                    total += 1
        print(f"\nTotal scheduled Fold-0 runs: {total}")
        return

    if not args.synthesize_only:
        for ds in datasets:
            ds_specs = [VARIANT_REGISTRY[v] for v in variant_ids if ds in VARIANT_REGISTRY[v].datasets]
            runs = [(sp, sd) for sp in ds_specs for sd in seeds]
            for idx, (sp, sd) in enumerate(runs, 1):
                logger.info(f"[{ds.upper()} {idx}/{len(runs)}] Running variant='{sp.variant_id}', seed={sd}...")
                execute_v3_1_experiment(
                    spec=sp,
                    dataset_key=ds,
                    seed=sd,
                    multi_seed=multi_seed,
                    profile_cfg=prof_cfg,
                    num_epochs_override=args.num_epochs,
                    out_root=args.out_root,
                    force=args.force,
                    drive_backup_dir=args.drive_backup_dir,
                    logger=logger,
                )

    synthesize_v3_1_fold0_report(datasets=datasets, out_root=args.out_root)
    if args.drive_backup_dir:
        for fname in ("acd_mmkt_v3_1_fold0_results.md", "acd_mmkt_v3_1_fold0_results.json"):
            src = os.path.join("outputs/reports", fname)
            if os.path.exists(src):
                shutil.copy2(src, os.path.join(args.drive_backup_dir, fname))


if __name__ == "__main__":
    main()
