"""
Fold-0 Experiment Orchestrator & Markdown Synthesizer for ACD-MMKTv3.2 (Google Colab & Local).

Trains and thoroughly evaluates ACD-MMKTv3.2 strictly on Fold 0 across Eedi and/or XES3G5M:
- Default main variant (`VARIANTS = "pairwise_gcn"`, `SEEDS = "42"`):
  * `pairwise_gcn`: 1-layer Pairwise Co-Occurrence GCN + Stream 1 Causal Self-Attn +
    Two-Stage Content-Preserving Residual Training (post_diag_mode="none" on both datasets
    for fair comparison against v3.1_no_vpost and sota_akt_early_fusion).
- Optional opt-in variants via `--variants`:
  * `zero_layer`: 0-layer Semantic KC + Stream 1 Causal Self-Attn (lightweight concept ablation).
  * `lite`: 1-layer Pairwise GCN without Stream 1 Causal Self-Attn (-66,304 params).
  * `with_vpost`: `pairwise_gcn` on Eedi with `post_diag_mode="diagnostic"`.

Note on offline 2PL-IRT labels:
- Training is 100% endogenous (uses D_q CTT-IW in Stage 1 and pure L_BCE + L_eps in Stage 2;
  ZERO offline b_q_irt supervision).
- Post-training evaluation optionally loads/fits offline 2PL-IRT strictly for independent
  psychometric alignment benchmarking (rho(tilde_mu, b_IRT), rho(a_q, a_IRT)).

Post-training diagnostics executed automatically for every variant:
1. Stage-1 vs Stage-2 prediction metrics (AUC, ACC, Brier, LogLoss, ECE, Student Macro-AUC) + targeted slices.
2. Content-Preservation & Residual Shrinkage Audit (rho_content distribution across seen/warm/rare items,
   Delta_mu_stem & Delta_mu_sol std retention from Stage 1 to Stage 2, epsilon_q rare vs warm shrinkage).
3. Independent post-hoc 2PL-IRT alignment + Eedi Task 3 pairs + Eedi cognitive gate Cliff's delta.
4. Exact total-derivative monotonicity audit via `run_c12_monotonicity_audit` (|d(theta)/d(tilde_mu)| == 0).
5. Fixed 100% forced missing-image stress test passing modified modality_masks with use_cache=False.
6. Sample 4-Tier Explainability Markdown report (including Tier-2 epsilon_q and rho_content).
7. Paired Student-Clustered Bootstrap (2,000 reps) + DeLong + Holm-Bonferroni against Fold-0 references
   (v3.1 and v3.0/SOTA) and synthesis to `outputs/reports/acd_mmkt_v3_2/acd_mmkt_v3_2_fold0_results.{md,json}`.
"""

from __future__ import annotations

import argparse
import copy
import gc
import json
import os
import shutil
import sys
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
from src.models.mmkt.acd_mmkt_v3_2 import ACDMMKTv3_2
from src.training.acd_v3_2_trainer import ACDMMKTv3_2Trainer
from src.utils.config import load_yaml_config
from src.utils.logger import get_logger
from src.utils.seed import set_seed


# ---------------------------------------------------------------------------
# Variant Registry
# ---------------------------------------------------------------------------

@dataclass
class V32VariantSpec:
    """Configuration specification for one ACD-MMKTv3.2 Fold-0 experiment variant."""

    variant_id: str
    title: str
    datasets: Tuple[str, ...] = ("eedi", "xes3g5m")
    model_overrides: Dict[str, Any] = field(default_factory=dict)


VARIANT_REGISTRY: Dict[str, V32VariantSpec] = {
    "pairwise_gcn": V32VariantSpec(
        variant_id="pairwise_gcn",
        title="ACD-MMKTv3.2 Pairwise GCN (1-Layer Co-Occurrence GCN + Two-Stage LLTM-R, no v_post)",
        datasets=("eedi", "xes3g5m"),
        model_overrides={
            "concept_mode": "pairwise_gcn",
            "gcn_layers": 1,
            "use_exercise_attn": True,
            "post_diag_mode": "none",
        },
    ),
    "zero_layer": V32VariantSpec(
        variant_id="zero_layer",
        title="ACD-MMKTv3.2 Zero-Layer Semantic (0-Layer Semantic KC + Two-Stage LLTM-R, no v_post)",
        datasets=("eedi", "xes3g5m"),
        model_overrides={
            "concept_mode": "zero_layer_semantic",
            "gcn_layers": 1,
            "use_exercise_attn": True,
            "post_diag_mode": "none",
        },
    ),
    "lite": V32VariantSpec(
        variant_id="lite",
        title="ACD-MMKTv3.2 Lite (1-Layer Pairwise GCN, No Exercise Attn, no v_post)",
        datasets=("eedi", "xes3g5m"),
        model_overrides={
            "concept_mode": "pairwise_gcn",
            "gcn_layers": 1,
            "use_exercise_attn": False,
            "post_diag_mode": "none",
        },
    ),
    "with_vpost": V32VariantSpec(
        variant_id="with_vpost",
        title="ACD-MMKTv3.2 Eedi Diagnostic (1-Layer Pairwise GCN, post_diag_mode=diagnostic)",
        datasets=("eedi",),
        model_overrides={
            "concept_mode": "pairwise_gcn",
            "gcn_layers": 1,
            "use_exercise_attn": True,
            "post_diag_mode": "diagnostic",
        },
    ),
}


# ---------------------------------------------------------------------------
# Evaluation & Diagnostic Helpers
# ---------------------------------------------------------------------------

@torch.no_grad()
def _evaluate_predictions(
    model: ACDMMKTv3_2,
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
def _extract_item_bank_snapshot(
    model: ACDMMKTv3_2,
    mu_concept_prior: torch.Tensor,
    device: torch.device,
) -> Dict[str, np.ndarray]:
    """Extract static item-level difficulty decomposition arrays from current model state."""
    model.eval()
    model.precompute_item_bank_cache(mu_concept_prior.to(device), chunk_size=256)
    props = model.cached_item_properties
    snap = {
        "tilde_mu": props["tilde_mu"].cpu().numpy(),
        "a_q": props["a_q"].cpu().numpy(),
        "epsilon_q": props["epsilon_q"].cpu().numpy(),
        "delta_mu_stem": props["delta_mu_stem"].cpu().numpy(),
        "delta_mu_sol": props["delta_mu_sol"].cpu().numpy(),
        "bar_lambda_q": props["bar_lambda_q"].cpu().numpy().reshape(-1),
    }
    model.clear_item_bank_cache()
    return snap


@torch.no_grad()
def _run_stress_test_drop100(
    model: ACDMMKTv3_2,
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


def _run_psychometric_and_content_audit(
    stage1_snap: Optional[Dict[str, np.ndarray]],
    stage2_snap: Dict[str, np.ndarray],
    dataset_key: str,
    data_dir: str,
    static_bank: Dict[str, Any],
    irt_fit: Dict[str, Any],
) -> Dict[str, Any]:
    """
    Measure independent post-hoc 2PL-IRT alignment, Stage-1 vs Stage-2 content preservation
    (rho_content, Delta_stem/sol retention), LLTM-R residual shrinkage, Task 3 pairs, and cognitive gate separation.
    """
    tmu = stage2_snap["tilde_mu"]
    aq = stage2_snap["a_q"]
    eps_q = stage2_snap["epsilon_q"]
    d_stem = stage2_snap["delta_mu_stem"]
    d_sol = stage2_snap["delta_mu_sol"]
    lam_all = stage2_snap["bar_lambda_q"]

    aux = torch.load(os.path.join(data_dir, "acd_v3_aux_metadata.pt"), map_location="cpu", weights_only=False)
    nq = aux["N_q_folds"][0].numpy()
    warm = nq >= 30
    rare = (nq > 0) & (nq <= 10)
    all_le10 = nq <= 10
    ge50 = nq >= 50
    seen = nq > 0
    unseen = ~seen

    b_irt = irt_fit["b_q_irt"].numpy()
    a_irt = irt_fit["a_q_irt"].numpy()

    content_abs = np.abs(d_stem) + np.abs(d_sol)
    rho_content = content_abs / (content_abs + np.abs(eps_q) + 1e-8)

    s1_stem_std = float(np.std(stage1_snap["delta_mu_stem"])) if stage1_snap is not None else float(np.std(d_stem))
    s1_sol_std = float(np.std(stage1_snap["delta_mu_sol"])) if stage1_snap is not None else float(np.std(d_sol))
    s2_stem_std = float(np.std(d_stem))
    s2_sol_std = float(np.std(d_sol))

    res: Dict[str, Any] = {
        "tilde_mu_vs_b_irt_warm_spearman": safe_spearman(tmu[warm], b_irt[warm]),
        "tilde_mu_vs_b_irt_warm_pearson": safe_pearson(tmu[warm], b_irt[warm]),
        "tilde_mu_vs_b_irt_rare_spearman": safe_spearman(tmu[all_le10], b_irt[all_le10]) if np.sum(all_le10) >= 5 else {"rho": float("nan"), "n": int(np.sum(all_le10))},
        "a_q_vs_a_irt_ge50_spearman": safe_spearman(aq[ge50], a_irt[ge50]),
        "a_q_vs_a_irt_ge50_pearson": safe_pearson(aq[ge50], a_irt[ge50]),
        "a_q_mean": float(np.mean(aq)),
        "a_q_std": float(np.std(aq)),
        "a_q_cv": float(np.std(aq) / max(float(np.mean(aq)), 1e-8)),
        # Content-Preservation Audit (v3.2 core metric)
        "delta_stem_std_stage1": s1_stem_std,
        "delta_stem_std_stage2": s2_stem_std,
        "delta_stem_retention_ratio": float(s2_stem_std / max(s1_stem_std, 1e-8)),
        "delta_sol_std_stage1": s1_sol_std,
        "delta_sol_std_stage2": s2_sol_std,
        "delta_sol_retention_ratio": float(s2_sol_std / max(s1_sol_std, 1e-8)),
        "abs_mean_delta_stem": float(np.mean(np.abs(d_stem))),
        "abs_mean_delta_sol": float(np.mean(np.abs(d_sol))),
        "rho_content_seen_mean": float(np.mean(rho_content[seen])) if np.any(seen) else 1.0,
        "rho_content_seen_median": float(np.median(rho_content[seen])) if np.any(seen) else 1.0,
        "rho_content_seen_p25": float(np.percentile(rho_content[seen], 25)) if np.any(seen) else 1.0,
        "rho_content_seen_p75": float(np.percentile(rho_content[seen], 75)) if np.any(seen) else 1.0,
        "rho_content_warm_mean": float(np.mean(rho_content[warm])) if np.any(warm) else 1.0,
        "rho_content_rare_mean": float(np.mean(rho_content[rare])) if np.any(rare) else 1.0,
        # Residual shrinkage audit
        "epsilon_q_seen_mean": float(np.mean(eps_q[seen])) if np.any(seen) else 0.0,
        "epsilon_q_seen_std": float(np.std(eps_q[seen])) if np.any(seen) else 0.0,
        "epsilon_q_seen_abs_mean": float(np.mean(np.abs(eps_q[seen]))) if np.any(seen) else 0.0,
        "epsilon_q_warm_abs_mean": float(np.mean(np.abs(eps_q[warm]))) if np.any(warm) else 0.0,
        "epsilon_q_rare_abs_mean": float(np.mean(np.abs(eps_q[rare]))) if np.any(rare) else 0.0,
        "epsilon_q_seen_abs_max": float(np.max(np.abs(eps_q[seen]))) if np.any(seen) else 0.0,
        "epsilon_q_unseen_abs_max": float(np.max(np.abs(eps_q[unseen]))) if np.any(unseen) else 0.0,
    }

    if stage1_snap is not None:
        res["stage1_tilde_mu_vs_b_irt_warm_spearman"] = safe_spearman(stage1_snap["tilde_mu"][warm], b_irt[warm])
        res["stage1_a_q_vs_a_irt_ge50_spearman"] = safe_spearman(stage1_snap["a_q"][ge50], a_irt[ge50])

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
    model: ACDMMKTv3_2,
    test_loader: DataLoader,
    data_dir: str,
    mu_prior: torch.Tensor,
    device: torch.device,
    out_md_path: str,
) -> None:
    """Extract and save one 4-Tier LLTM-R explainability report sample (including rho_content)."""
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

def execute_v3_2_experiment(
    spec: V32VariantSpec,
    dataset_key: str,
    seed: int,
    multi_seed: bool,
    profile_cfg: Dict[str, Any],
    stage1_epochs_override: Optional[int],
    stage2_epochs_override: Optional[int],
    out_root: str,
    force: bool,
    drive_backup_dir: Optional[str],
    logger: Any,
) -> Dict[str, Any]:
    """Train (2-stage, zero b_q_irt), evaluate (Stage 1 & Stage 2), audit, and persist one Fold-0 run."""
    exp_id = f"v3_2_{spec.variant_id}" if (seed == 42 and not multi_seed) else f"v3_2_{spec.variant_id}_s{seed}"
    exp_dir = os.path.join(out_root, dataset_key, exp_id)
    res_json_path = os.path.join(exp_dir, "result.json")

    if os.path.exists(res_json_path) and not force:
        logger.info(f"[SKIP] {dataset_key}/{exp_id} already completed.")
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
    if stage1_epochs_override is not None:
        tr_merged["stage1_epochs"] = stage1_epochs_override
    if stage2_epochs_override is not None:
        tr_merged["stage2_epochs"] = stage2_epochs_override

    set_seed(seed)

    device_str = str(tr_merged.get("device", "cuda:0" if torch.cuda.is_available() else "cpu"))
    device = torch.device(device_str)
    precision = str(tr_merged.get("precision", "amp_fp16" if device.type == "cuda" else "fp32"))
    batch_size = int(tr_merged.get("batch_size", 64))
    test_batch_size = int(tr_merged.get("test_batch_size", 128))
    num_workers = int(tr_merged.get("num_workers", 2))
    grad_accum = int(tr_merged.get("grad_accum_steps", 1))
    stage1_epochs = int(tr_merged.get("stage1_epochs", 50))
    stage2_epochs = int(tr_merged.get("stage2_epochs", 20))
    p_drop = float(tr_merged.get("p_drop", 0.15))

    post_diag_mode = str(spec.model_overrides.get("post_diag_mode", tr_merged.get("post_diag_mode", "none")))
    num_questions = int(ds_cfg.get("num_questions", 7652))
    num_kcs = int(ds_cfg.get("num_kcs", 1175))

    # 1. Load DataLoaders & Static Item Bank (endogenous CTT metadata only, no b_q_irt)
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

    item_bank_meta = train_loader.dataset.get_static_item_bank()
    n_q = item_bank_meta.get("N_q")
    d_q = item_bank_meta.get("D_q")
    mu_concept_prior = item_bank_meta.get("mu_concept")
    if d_q is None:
        raise RuntimeError(f"Missing fold-specific Empirical Bayes CTT difficulty D_q in {data_dir}.")

    m_kwargs: Dict[str, Any] = {
        "d_raw_txt": int(model_cfg.get("d_raw_txt", 768)),
        "d_raw_img": int(model_cfg.get("d_raw_img", 768)),
        "d_model": int(model_cfg.get("d_model", 128)),
        "num_heads": int(model_cfg.get("num_heads", 4)),
        "max_seq_len": int(model_cfg.get("max_seq_len", 200)),
        "dropout": float(model_cfg.get("dropout", 0.15)),
        "p_drop": p_drop,
        "concept_mode": str(model_cfg.get("concept_mode", "pairwise_gcn")),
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

    model = ACDMMKTv3_2(static_item_bank=static_bank, **m_kwargs)
    n_params = int(sum(p.numel() for p in model.parameters()))
    logger.info(f"[{dataset_key.upper()} | {exp_id}] Total params: {n_params:,} | config={m_kwargs}")

    # 2. Two-Stage Content-Preserving Training (zero offline 2PL-IRT labels)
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
        model_cfg={**m_kwargs, "dataset_name": paths["display_name"], "num_questions": num_questions, "num_kcs": num_kcs},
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
    tr_res = trainer.train(stage1_epochs=stage1_epochs, stage2_epochs=stage2_epochs)

    ctx = build_aligned_test_context(dataset_key, data_dir)

    # 3A. Evaluate Stage-1 Checkpoint
    s1_ckpt_path = os.path.join(exp_dir, "best_stage1_model.pt")
    s1_metrics: Dict[str, float] = {}
    s1_slice_aucs: Dict[str, float] = {}
    s1_snap: Optional[Dict[str, np.ndarray]] = None
    if os.path.exists(s1_ckpt_path):
        ckpt1 = torch.load(s1_ckpt_path, map_location=device, weights_only=False)
        model.load_state_dict(ckpt1["model_state_dict"])
        model.eval()
        s1_preds, s1_targets = _evaluate_predictions(model, test_loader, mu_concept_prior, device)
        np.save(os.path.join(exp_dir, "stage1_test_predictions.npy"), s1_preds)
        s1_metrics = compute_binary_metrics(s1_preds, s1_targets)
        s1_metrics["student_macro_auc"] = student_macro_auc(s1_preds, s1_targets, ctx["student_index"])["macro_auc"]
        s1_snap = _extract_item_bank_snapshot(model, mu_concept_prior, device)
        for skey in ("q_stem_image", "q_text_only", "freq_rare_le10", "multi_kc"):
            if skey in ctx["strata"]:
                sm = ctx["strata"][skey]
                if np.sum(sm) >= 20 and len(np.unique(s1_targets[sm])) == 2:
                    s1_slice_aucs[skey] = float(compute_binary_metrics(s1_preds[sm], s1_targets[sm])["auc"])

    # 3B. Evaluate Final Stage-2 Checkpoint
    ckpt2 = torch.load(os.path.join(exp_dir, "best_model.pt"), map_location=device, weights_only=False)
    model.load_state_dict(ckpt2["model_state_dict"])
    model.eval()

    preds, targets = _evaluate_predictions(model, test_loader, mu_concept_prior, device)
    np.save(os.path.join(exp_dir, "test_predictions.npy"), preds)
    np.save(os.path.join(exp_dir, "test_targets.npy"), targets)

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

    # 4. Post-Hoc Independent Benchmark Audits (loads offline 2PL-IRT ONLY for evaluation)
    logger.info(f"[{dataset_key.upper()} | {exp_id}] Running post-hoc psychometric, content-preservation, monotonicity, and stress-test audits...")
    irt_path = os.path.join("outputs/reports/acd_mmkt_v3/local_validation", f"{dataset_key}_fold0_offline_2pl_irt.pt")
    irt_fit = fit_offline_2pl_irt_fold_train(
        dataset_key=dataset_key,
        data_dir=data_dir,
        num_questions=num_questions,
        out_path=irt_path,
        device=device,
        val_fold=0,
    )
    s2_snap = _extract_item_bank_snapshot(model, mu_concept_prior, device)
    psych_res = _run_psychometric_and_content_audit(s1_snap, s2_snap, dataset_key, data_dir, static_bank, irt_fit)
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
        "stage1": {
            "best_epoch": int(tr_res["stage1"]["best_epoch"]),
            "best_val_auc": float(tr_res["stage1"]["best_val_auc"]),
            "time_mins": float(tr_res["stage1"]["time_mins"]),
            "test_metrics": s1_metrics,
            "slice_aucs": s1_slice_aucs,
        },
        "stage2": {
            "best_epoch": int(tr_res["stage2"]["best_epoch"]),
            "best_val_auc": float(tr_res["stage2"]["best_val_auc"]),
            "time_mins": float(tr_res["stage2"]["time_mins"]),
        },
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
    """Locate available Fold-0 reference test_predictions.npy from v3.1, v3.0, and SOTA baselines."""
    refs: Dict[str, np.ndarray] = {}
    ckpt_v3 = f"outputs/checkpoints/acd_mmkt_v3/{dataset_key}"
    colab_v3 = "outputs/checkpoints/acd_mmkt_v3/colab_fold0_validation"

    candidate_paths: Dict[str, List[str]] = {
        "v3_1_pairwise_gcn": [
            f"outputs/checkpoints/acd_mmkt_v3_1_fold0/{dataset_key}/v3_1_pairwise_gcn/test_predictions.npy",
            f"outputs/checkpoints/acd_mmkt_v3_1/fold0/{dataset_key}/v3_1_pairwise_gcn/test_predictions.npy",
        ],
        "v3_1_standard": [
            f"outputs/checkpoints/acd_mmkt_v3_1_fold0/{dataset_key}/v3_1_standard/test_predictions.npy",
            f"outputs/checkpoints/acd_mmkt_v3_1/fold0/{dataset_key}/v3_1_standard/test_predictions.npy",
        ],
        "v3_1_no_vpost": [
            f"outputs/checkpoints/acd_mmkt_v3_1_fold0/{dataset_key}/v3_1_no_vpost/test_predictions.npy",
            f"outputs/checkpoints/acd_mmkt_v3_1/fold0/{dataset_key}/v3_1_no_vpost/test_predictions.npy",
        ],
        "ref_v3_full": [
            os.path.join(ckpt_v3, "acd_mmkt_v3_full_5fold/acd_mmkt_v3_fold0/test_predictions.npy"),
        ],
        "sota_akt_early_fusion": [
            os.path.join(colab_v3, dataset_key, "sota_akt_early_fusion/test_predictions.npy"),
        ],
        "c10_pairwise_realtime_repair": [
            os.path.join(colab_v3, dataset_key, "c10_pairwise_realtime_repair/test_predictions.npy"),
        ],
        "acd_mmkt_v3_repaired_full": [
            os.path.join(colab_v3, dataset_key, "acd_mmkt_v3_repaired_full/test_predictions.npy"),
        ],
    }

    for name, paths in candidate_paths.items():
        for path in paths:
            if os.path.exists(path):
                refs[name] = np.load(path).astype(np.float64)
                break
    return refs


def synthesize_v3_2_fold0_report(
    datasets: List[str],
    out_root: str,
    report_md_path: str = "outputs/reports/acd_mmkt_v3_2/acd_mmkt_v3_2_fold0_results.md",
    report_json_path: str = "outputs/reports/acd_mmkt_v3_2/acd_mmkt_v3_2_fold0_results.json",
) -> None:
    """Aggregate Fold-0 results for ACD-MMKTv3.2, run paired statistical tests, and export Markdown + JSON."""
    lines = [
        "# Kết Quả Thực Nghiệm Mô Hình ACD-MMKTv3.2 Trên Fold 0 (XES3G5M & Eedi)",
        "",
        "Báo cáo tổng hợp kết quả huấn luyện hai giai đoạn bảo toàn nội dung (**Stage 1:** $\\mathcal{L}_D^{\\text{CTT-IW}}, \\epsilon_q \\equiv 0$; "
        "**Stage 2:** đóng băng 6 ma trận độ khó nội dung, mở khóa $\\epsilon_q$, $\\beta_D^{(2)}=0$), kiểm toán bảo toàn giải phẫu $\\rho_{\\text{content}}$, "
        "kiểm toán hậu kiểm 2PL-IRT, đơn điệu đạo hàm toàn phần và stress-test mất ảnh cho **ACD-MMKTv3.2** trên **Fold 0**, "
        "kèm đối sánh ghép cặp (**Student-Clustered Paired Bootstrap 2,000 lần**, **DeLong**, **Holm–Bonferroni**) với v3.1, v3.0 và SOTA.",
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

        comparisons: Dict[str, Dict[str, Any]] = {}
        available_refs = [
            r for r in (
                "v3_1_pairwise_gcn",
                "v3_1_no_vpost",
                "v3_1_standard",
                "ref_v3_full",
                "sota_akt_early_fusion",
                "c10_pairwise_realtime_repair",
                "acd_mmkt_v3_repaired_full",
            )
            if r in pred_map
        ]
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

        preferred_order = ["v3_1_no_vpost", "v3_1_pairwise_gcn", "ref_v3_full", "sota_akt_early_fusion"] if ds == "eedi" else ["v3_1_pairwise_gcn", "ref_v3_full", "sota_akt_early_fusion"]
        primary_ref = next((r for r in preferred_order if r in comparisons), available_refs[0] if available_refs else None)
        ref_label = primary_ref or "Ref"

        lines.append(f"### 1. Hiệu Năng Dự Đoán & Hiệu Chuẩn (`{ds.upper()}`)")
        lines.append(
            f"| Mã thí nghiệm | Seed | Tham số | Epoch (S1/S2) | S1 AUC | Final AUC | Macro-AUC | ACC (%) | Brier | ECE | ΔAUC vs `{ref_label}` [95% CI] | p_boot (Holm) | p_DeLong (Holm) |"
        )
        lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")

        for exp_id, rec in sorted(exp_records.items()):
            tm = rec["test_metrics"]
            s1_auc = rec.get("stage1", {}).get("test_metrics", {}).get("auc", float("nan"))
            s1_ep = rec.get("stage1", {}).get("best_epoch", 0) + 1
            s2_ep = rec.get("stage2", {}).get("best_epoch", 0) + 1
            comp = comparisons.get(primary_ref, {}).get(exp_id, {}) if primary_ref else {}
            d_str = f"{comp['delta_auc']:+.4f} [{comp['ci95_low']:+.4f}, {comp['ci95_high']:+.4f}]" if comp else "—"
            pb_str = f"{comp['p_boot_holm']:.3e}" if comp else "—"
            pd_str = f"{comp['p_delong_holm']:.3e}" if comp else "—"
            lines.append(
                f"| `{exp_id}` | {rec.get('seed', 42)} | {rec.get('num_params', 0):,} | {s1_ep}/{s2_ep} | "
                f"{s1_auc:.4f} | **{tm['auc']:.4f}** | {tm.get('student_macro_auc', 0.0):.4f} | {tm['acc']*100:.2f}% | "
                f"{tm['brier']:.4f} | {tm['ece']:.4f} | {d_str} | {pb_str} | {pd_str} |"
            )
        lines.append("")

        other_refs = [r for r in available_refs if r != primary_ref]
        if other_refs:
            lines.append(f"### 2. Đối Chiếu Trực Tiếp Với Các Mốc v3.1, v3.0 & SOTA (`{ds.upper()}`)")
            for rname in other_refs:
                for exp_id, comp in sorted(comparisons.get(rname, {}).items()):
                    lines.append(
                        f"- `{exp_id}` vs `{rname}`: ΔAUC = `{comp['delta_auc']:+.4f}` "
                        f"[{comp['ci95_low']:+.4f}, {comp['ci95_high']:+.4f}] "
                        f"($p_{{\\text{{boot, Holm}}}} = {comp['p_boot_holm']:.3e}$, "
                        f"$p_{{\\text{{DeLong, Holm}}}} = {comp['p_delong_holm']:.3e}$)"
                    )
            lines.append("")

        lines.append(f"### 3. Kiểm Toán Bảo Toàn Nội Dung Tầng 2 & Co Cụm Phần Dư (`{ds.upper()}`)")
        lines.append(
            "| Mã thí nghiệm | std(Δμ_stem) S1→S2 (Giữ %) | std(Δμ_sol) S1→S2 (Giữ %) | ρ_content Mean (Seen/Warm/Rare) | |ε_q| Mean (Warm/Rare) | |ε_q| Max (Seen/Unseen) |"
        )
        lines.append("| :--- | :---: | :---: | :---: | :---: | :---: |")
        for exp_id, rec in sorted(exp_records.items()):
            ps = rec.get("psychometric", {})
            lines.append(
                f"| `{exp_id}` | "
                f"{ps.get('delta_stem_std_stage1', 0.0):.3f}→{ps.get('delta_stem_std_stage2', 0.0):.3f} ({ps.get('delta_stem_retention_ratio', 1.0)*100:.1f}%) | "
                f"{ps.get('delta_sol_std_stage1', 0.0):.3f}→{ps.get('delta_sol_std_stage2', 0.0):.3f} ({ps.get('delta_sol_retention_ratio', 1.0)*100:.1f}%) | "
                f"{ps.get('rho_content_seen_mean', 1.0)*100:.1f}% / {ps.get('rho_content_warm_mean', 1.0)*100:.1f}% / {ps.get('rho_content_rare_mean', 1.0)*100:.1f}% | "
                f"{ps.get('epsilon_q_warm_abs_mean', 0.0):.4f} / {ps.get('epsilon_q_rare_abs_mean', 0.0):.4f} | "
                f"{ps.get('epsilon_q_seen_abs_max', 0.0):.3f} / {ps.get('epsilon_q_unseen_abs_max', 0.0):.3f} |"
            )
        lines.append("")

        lines.append(f"### 4. Kiểm Toán Hậu Kiểm 2PL-IRT, Đơn Điệu Toàn Phần & Stress-Test (`{ds.upper()}`)")
        lines.append(
            "| Mã thí nghiệm | ρ(μ̃, b_IRT) Warm (S1→S2) | ρ(a_q, a_IRT) | CV(a_q) | |dθ/dμ̃| Max | Viol (%) | CF Viol (%) | Drop100 AUC (Vis) |"
        )
        lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
        for exp_id, rec in sorted(exp_records.items()):
            ps = rec.get("psychometric", {})
            mn = rec.get("monotonicity", {})
            st = rec.get("stress_test_drop100", {})
            cf_max = max(mn.get("counterfactual_violation_rates_pct", {"0": 0.0}).values())
            s1_rho = ps.get("stage1_tilde_mu_vs_b_irt_warm_spearman", {}).get("rho", float("nan"))
            s2_rho = ps.get("tilde_mu_vs_b_irt_warm_spearman", {}).get("rho", float("nan"))
            lines.append(
                f"| `{exp_id}` | {s1_rho:.4f}→{s2_rho:.4f} | "
                f"{ps.get('a_q_vs_a_irt_ge50_spearman', {}).get('rho', float('nan')):.4f} | "
                f"{ps.get('a_q_cv', float('nan')):.4f} | "
                f"{mn.get('dtheta_dmu_abs_max', float('nan')):.2e} | "
                f"{mn.get('dphat_dmu_gt_0_violation_rate_pct', float('nan')):.4f}% | "
                f"{cf_max:.4f}% | "
                f"{st.get('overall_auc', float('nan')):.4f} ({st.get('visual_slice_auc', float('nan')):.4f}) |"
            )
        lines.append("")

        lines.append(f"### 5. Lát Cắt Mục Tiêu (`{ds.upper()}`)")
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
    print(f"Synthesized ACD-MMKTv3.2 Fold-0 Report -> {report_md_path}")


# ---------------------------------------------------------------------------
# CLI Entry Point
# ---------------------------------------------------------------------------

def parse_args():
    """Parse CLI arguments for Fold-0 ACD-MMKTv3.2 orchestrator."""
    parser = argparse.ArgumentParser(description="Fold-0 Colab Orchestrator for ACD-MMKTv3.2.")
    parser.add_argument("--dataset", type=str, choices=["eedi", "xes3g5m", "both"], default="both")
    parser.add_argument(
        "--variants",
        type=str,
        default="pairwise_gcn",
        help="Comma-separated variant IDs from {pairwise_gcn, zero_layer, lite, with_vpost}",
    )
    parser.add_argument("--seeds", type=str, default="42", help="Comma-separated random seeds (default: '42')")
    parser.add_argument("--profile", type=str, default="colab_t4", help="Hardware profile from train YAML")
    parser.add_argument("--stage1-epochs", type=int, default=None, help="Override Stage-1 max epochs (default: 50)")
    parser.add_argument("--stage2-epochs", type=int, default=None, help="Override Stage-2 max epochs (default: 20)")
    parser.add_argument("--out-root", type=str, default="outputs/checkpoints/acd_mmkt_v3_2/fold0")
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

    ref_cfg = load_yaml_config("configs/train_acd_mmkt_v3_2_eedi.yaml")
    prof_cfg = ref_cfg.get("profiles", {}).get(args.profile, {})
    logger = get_logger("colab_fold0_v3_2")

    if args.dry_run:
        s1_ep = args.stage1_epochs if args.stage1_epochs is not None else ref_cfg.get("stage1_epochs", 50)
        s2_ep = args.stage2_epochs if args.stage2_epochs is not None else ref_cfg.get("stage2_epochs", 20)
        print(
            f"=== DRY RUN: ACD-MMKTv3.2 Fold-0 (dataset={args.dataset}, variants={variant_ids}, "
            f"seeds={seeds}, profile={args.profile}, S1={s1_ep}, S2={s2_ep}) ==="
        )
        total = 0
        for ds in datasets:
            ds_specs = [VARIANT_REGISTRY[v] for v in variant_ids if ds in VARIANT_REGISTRY[v].datasets]
            print(f"\n[{ds.upper()}] {len(ds_specs) * len(seeds)} scheduled runs:")
            for sp in ds_specs:
                for sd in seeds:
                    eid = f"v3_2_{sp.variant_id}" if (sd == 42 and not multi_seed) else f"v3_2_{sp.variant_id}_s{sd}"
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
                execute_v3_2_experiment(
                    spec=sp,
                    dataset_key=ds,
                    seed=sd,
                    multi_seed=multi_seed,
                    profile_cfg=prof_cfg,
                    stage1_epochs_override=args.stage1_epochs,
                    stage2_epochs_override=args.stage2_epochs,
                    out_root=args.out_root,
                    force=args.force,
                    drive_backup_dir=args.drive_backup_dir,
                    logger=logger,
                )

    synthesize_v3_2_fold0_report(datasets=datasets, out_root=args.out_root)
    if args.drive_backup_dir:
        for fname in ("acd_mmkt_v3_2_fold0_results.md", "acd_mmkt_v3_2_fold0_results.json"):
            src = os.path.join("outputs/reports/acd_mmkt_v3_2", fname)
            if os.path.exists(src):
                shutil.copy2(src, os.path.join(args.drive_backup_dir, fname))


if __name__ == "__main__":
    main()
