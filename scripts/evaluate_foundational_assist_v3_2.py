"""
Comprehensive 5-Fold, 29-Strata, and 4-Tier Explainability Evaluator for
ACD-MMKTv3.2 (without epsilon_q) on FoundationalASSIST.

Produces:
  - Global 5-fold Mean +/- Std & 5-fold Soft Ensemble (AUC, ACC, RMSE, LogLoss, Brier, ECE, Macro-AUC)
  - Stratified evaluation across all 29 slices in `test_strata_masks.pt`
  - 4-Tier Pedagogical Evidence & Faithfulness Audit on Fold-0 checkpoint:
      * Tier 1: C12 exact total-derivative monotonicity & binary decision consistency
      * Tier 2: Difficulty decomposition stats (confirming epsilon_q == 0), correlation with
                test empirical difficulty & offline 2PL-IRT difficulty b_q (fit on Fold-0 Train)
      * Tier 3: ERASER AOPC (top-k token & visual patch deletion vs random) + Letterbox leakage
      * Tier 4: Learned Ebbinghaus multi-head decay parameters
  - Optional statistical comparison (DeLong + Student-Clustered Bootstrap + Holm-Bonferroni)
    against any completed pyKT baseline predictions under `outputs/checkpoints/pykt_baselines/foundational_assist/`.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
from typing import Any, Dict, List, Optional

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.data.foundational_assist_dataset import load_foundational_assist_static_item_bank
from src.evaluation.benchmark_statistics import (
    StudentClusterBootstrap,
    compute_binary_metrics,
    delong_pairwise_tests,
    holm_bonferroni,
    student_macro_auc,
)
from src.evaluation.local_validation_suite import (
    fit_offline_2pl_irt_fold_train,
    run_c12_monotonicity_audit,
    safe_pearson,
    safe_spearman,
)
from src.models.mmkt.acd_mmkt_v3_2 import ACDMMKTv3_2
from src.utils.logger import get_logger


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Comprehensive evaluator for ACD-MMKTv3.2 (no eps) on FoundationalASSIST."
    )
    parser.add_argument("--data-dir", type=str, default="data/processed/FoundationalASSIST")
    parser.add_argument(
        "--checkpoint-dir",
        type=str,
        default="outputs/checkpoints/acd_mmkt_v3_2_no_eps/foundational_assist",
    )
    parser.add_argument(
        "--pykt-checkpoint-dir",
        type=str,
        default="outputs/checkpoints/pykt_baselines/foundational_assist",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="outputs/reports/acd_mmkt_v3_2_no_eps/foundational_assist",
    )
    parser.add_argument("--folds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--max-c12-windows", type=int, default=200)
    parser.add_argument("--max-eraser-windows", type=int, default=64)
    parser.add_argument("--bootstrap-reps", type=int, default=1000)
    parser.add_argument("--skip-irt", action="store_true")
    parser.add_argument("--skip-eraser", action="store_true")
    return parser.parse_args()


def _resolve_device(dev_str: str) -> torch.device:
    if dev_str == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda:0")
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    return torch.device(dev_str)


def _load_fold0_model(
    ckpt_path: str,
    static_bank: Dict[str, Any],
    device: torch.device,
) -> tuple[ACDMMKTv3_2, Dict[str, Any]]:
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    mcfg = ckpt.get("model_cfg", {})
    model = ACDMMKTv3_2(
        static_item_bank=static_bank,
        d_raw_txt=int(mcfg.get("d_raw_txt", 768)),
        d_raw_img=int(mcfg.get("d_raw_img", 768)),
        d_model=int(mcfg.get("d_model", 128)),
        num_heads=int(mcfg.get("num_heads", 4)),
        max_seq_len=int(mcfg.get("max_seq_len", 200)),
        dropout=float(mcfg.get("dropout", 0.15)),
        p_drop=0.0,
        concept_mode=str(mcfg.get("concept_mode", "pairwise_gcn")),
        gcn_layers=int(mcfg.get("gcn_layers", 1)),
        gamma_vis=float(mcfg.get("gamma_vis", 1.5)),
        delta_a=float(mcfg.get("delta_a", 0.1)),
        use_solution=bool(mcfg.get("use_solution", True)),
        use_visual=bool(mcfg.get("use_visual", True)),
        use_exercise_attn=bool(mcfg.get("use_exercise_attn", True)),
        use_lltm_r_residual=False,
        post_diag_mode=str(mcfg.get("post_diag_mode", "none")),
        use_multimodal=bool(mcfg.get("use_multimodal", True)),
        use_3pl_guessing=False,
    )
    model.load_state_dict(ckpt["model_state_dict"], strict=True)
    model.to(device)
    model.eval()
    return model, ckpt


def _compute_tier2_difficulty_audit(
    model: ACDMMKTv3_2,
    mu_concept_prior: torch.Tensor,
    test_seq: Dict[str, torch.Tensor],
    data_dir: str,
    out_dir: str,
    device: torch.device,
    skip_irt: bool = False,
) -> Dict[str, Any]:
    """Audit Tier-2 difficulty decomposition, epsilon_q==0 invariant, and IRT correlations."""
    model.eval()
    with torch.no_grad():
        all_kc_emb = model.compute_all_kc_embeddings()
        q_ids = torch.arange(model.num_questions, device=device)
        item_out = model.forward_items(
            q_ids=q_ids,
            all_kc_emb=all_kc_emb,
            mu_concept_prior=mu_concept_prior.to(device),
            chunk_size=256,
        )

    tilde_mu = item_out["tilde_mu"].squeeze(-1).cpu().numpy()
    mu_concept = item_out["mu_concept"].squeeze(-1).cpu().numpy()
    d_stem = item_out["delta_mu_stem"].squeeze(-1).cpu().numpy()
    d_txt = item_out["delta_mu_txt"].squeeze(-1).cpu().numpy()
    d_vis = item_out["delta_mu_vis"].squeeze(-1).cpu().numpy()
    d_sol = item_out["delta_mu_sol"].squeeze(-1).cpu().numpy()
    eps_q = item_out["epsilon_q"].squeeze(-1).cpu().numpy()

    # Compute empirical test difficulty (1 - accuracy) for items with >= 10 test attempts
    em = test_seq["eval_mask"].bool()
    tq = test_seq["q_seq"][em].numpy()
    tr = test_seq["r_seq"][em].numpy()
    cnt_q = np.bincount(tq, minlength=model.num_questions)
    err_q = np.bincount(tq, weights=(1 - tr), minlength=model.num_questions)
    enough = cnt_q >= 10
    emp_diff = np.full(model.num_questions, np.nan, dtype=np.float64)
    emp_diff[enough] = err_q[enough] / cnt_q[enough]

    result: Dict[str, Any] = {
        "max_abs_epsilon_q": float(np.max(np.abs(eps_q))),
        "epsilon_q_strictly_zero": bool(np.allclose(eps_q, 0.0, atol=1e-12)),
        "has_item_residual_param": model.sub2.item_diff_residual is not None,
        "component_stats": {
            "tilde_mu": {"mean": float(np.mean(tilde_mu)), "std": float(np.std(tilde_mu))},
            "mu_concept": {"mean": float(np.mean(mu_concept)), "std": float(np.std(mu_concept))},
            "delta_mu_stem": {"mean": float(np.mean(d_stem)), "std": float(np.std(d_stem))},
            "delta_mu_txt": {"mean": float(np.mean(d_txt)), "std": float(np.std(d_txt))},
            "delta_mu_vis": {
                "mean": float(np.mean(d_vis)),
                "std": float(np.std(d_vis)),
                "neg_frac": float(np.mean(d_vis < 0)),
                "pos_frac": float(np.mean(d_vis > 0)),
            },
            "delta_mu_sol": {"mean": float(np.mean(d_sol)), "std": float(np.std(d_sol))},
        },
        "corr_tilde_mu_vs_test_emp_diff": {
            "pearson": safe_pearson(tilde_mu[enough], emp_diff[enough]),
            "spearman": safe_spearman(tilde_mu[enough], emp_diff[enough]),
        },
    }

    if not skip_irt:
        irt_path = os.path.join(out_dir, "offline_2pl_irt_fold0.pt")
        try:
            irt = fit_offline_2pl_irt_fold_train(
                dataset_key="foundational_assist",
                data_dir=data_dir,
                num_questions=model.num_questions,
                out_path=irt_path,
                device=device,
                val_fold=0,
            )
            b_q = irt["b_q"].numpy() if isinstance(irt["b_q"], torch.Tensor) else np.asarray(irt["b_q"])
            result["corr_tilde_mu_vs_offline_2pl_b"] = {
                "pearson": safe_pearson(tilde_mu[enough], b_q[enough]),
                "spearman": safe_spearman(tilde_mu[enough], b_q[enough]),
            }
        except Exception as exc:
            result["offline_2pl_irt_error"] = str(exc)

    return result


def _compute_tier3_eraser_and_letterbox(
    model: ACDMMKTv3_2,
    mu_concept_prior: torch.Tensor,
    test_seq: Dict[str, torch.Tensor],
    device: torch.device,
    max_windows: int = 64,
) -> Dict[str, Any]:
    """
    Lightweight ERASER faithfulness check (top-k vs random patch/token deletion AOPC)
    plus exact Letterbox padding leakage verification on `M_patch_q`.
    """
    model.eval()
    leakage_max = 0.0
    aopc_vis_top: List[float] = []
    aopc_vis_rand: List[float] = []
    aopc_tok_top: List[float] = []
    aopc_tok_rand: List[float] = []

    rng = np.random.default_rng(42)
    vis_q_ids = torch.where(model.bank_modality_masks[:, 0] > 0.5)[0]

    with torch.no_grad():
        all_kc = model.compute_all_kc_embeddings()
        # 1. Letterbox padding leakage across all visual questions
        if vis_q_ids.numel() > 0:
            sub_q = vis_q_ids[: min(256, vis_q_ids.numel())].to(device)
            out_vis = model.forward_items(
                q_ids=sub_q,
                all_kc_emb=all_kc,
                mu_concept_prior=mu_concept_prior[sub_q].to(device),
                chunk_size=128,
                return_cross_weights=True,
            )
            a_cross = out_vis.get("A_cross_q")
            if a_cross is not None:
                m_patch = model.bank_M_patch_q[sub_q]
                pad_mask = (m_patch <= -1e8).unsqueeze(1).expand_as(a_cross)
                if pad_mask.any():
                    leakage_max = float(a_cross[pad_mask].abs().max().item())

        # 2. Item-level ERASER AOPC on difficulty prediction delta_mu_vis & delta_mu_txt
        sample_q = torch.arange(model.num_questions, device=device)
        if sample_q.numel() > max_windows:
            idx_np = rng.choice(sample_q.numel(), size=max_windows, replace=False)
            sample_q = sample_q[torch.from_numpy(idx_np).to(device)]

        if model.acd_E_txt_q is not None:
            base_out = model.forward_items(
                q_ids=sample_q,
                all_kc_emb=all_kc,
                mu_concept_prior=mu_concept_prior[sample_q].to(device),
                chunk_size=64,
                return_cross_weights=True,
            )
            base_txt = base_out["delta_mu_txt"].squeeze(-1)
            base_vis = base_out["delta_mu_vis"].squeeze(-1)
            beta_q = base_out["beta_txt_q"]
            a_cross = base_out.get("A_cross_q")

            # Backup original buffers for clean restoration after perturbation
            orig_txt_q = model.acd_E_txt_q[sample_q].clone()
            orig_img_q = model.acd_E_img_q[sample_q].clone()

            # Token deletion (top-k vs random 20% of active tokens)
            for i in range(sample_q.numel()):
                qid = int(sample_q[i].item())
                active = torch.where(model.acd_mask_txt_q[qid])[0]
                k = max(1, int(round(0.2 * active.numel())))
                if active.numel() <= k:
                    continue
                scores = beta_q[i, active]
                topk_pos = active[torch.topk(scores, k=k).indices]
                rand_pos = active[torch.from_numpy(rng.choice(active.numel(), size=k, replace=False)).to(device)]

                model.acd_E_txt_q[qid, topk_pos] = 0
                out_t = model._forward_items_chunk(
                    sample_q[i : i + 1], all_kc, mu_concept_prior[sample_q[i : i + 1]].to(device)
                )
                aopc_tok_top.append(float((out_t["delta_mu_txt"].squeeze() - base_txt[i]).abs().item()))
                model.acd_E_txt_q[qid] = orig_txt_q[i]

                model.acd_E_txt_q[qid, rand_pos] = 0
                out_r = model._forward_items_chunk(
                    sample_q[i : i + 1], all_kc, mu_concept_prior[sample_q[i : i + 1]].to(device)
                )
                aopc_tok_rand.append(float((out_r["delta_mu_txt"].squeeze() - base_txt[i]).abs().item()))
                model.acd_E_txt_q[qid] = orig_txt_q[i]

            # Visual patch deletion (top-k vs random valid patches)
            if vis_q_ids.numel() > 0:
                vis_sample = vis_q_ids[: min(32, vis_q_ids.numel())].to(device)
                v_base = model.forward_items(
                    vis_sample, all_kc, mu_concept_prior[vis_sample].to(device), return_cross_weights=True
                )
                v_ac = v_base.get("A_cross_q")
                v_orig_img = model.acd_E_img_q[vis_sample].clone()
                for i in range(vis_sample.numel()):
                    qid = int(vis_sample[i].item())
                    valid_p = torch.where(model.bank_M_patch_q[qid] == 0.0)[0]
                    k = max(1, int(round(0.2 * valid_p.numel())))
                    if valid_p.numel() <= k or v_ac is None:
                        continue
                    p_scores = v_ac[i].mean(dim=0)[valid_p]
                    top_p = valid_p[torch.topk(p_scores, k=k).indices]
                    rnd_p = valid_p[torch.from_numpy(rng.choice(valid_p.numel(), size=k, replace=False)).to(device)]

                    model.acd_E_img_q[qid, top_p] = 0
                    out_pt = model._forward_items_chunk(
                        vis_sample[i : i + 1], all_kc, mu_concept_prior[vis_sample[i : i + 1]].to(device)
                    )
                    aopc_vis_top.append(float((out_pt["delta_mu_vis"].squeeze() - v_base["delta_mu_vis"][i].squeeze()).abs().item()))
                    model.acd_E_img_q[qid] = v_orig_img[i]

                    model.acd_E_img_q[qid, rnd_p] = 0
                    out_pr = model._forward_items_chunk(
                        vis_sample[i : i + 1], all_kc, mu_concept_prior[vis_sample[i : i + 1]].to(device)
                    )
                    aopc_vis_rand.append(float((out_pr["delta_mu_vis"].squeeze() - v_base["delta_mu_vis"][i].squeeze()).abs().item()))
                    model.acd_E_img_q[qid] = v_orig_img[i]

    mean_tt = float(np.mean(aopc_tok_top)) if aopc_tok_top else 0.0
    mean_tr = float(np.mean(aopc_tok_rand)) if aopc_tok_rand else 0.0
    mean_vt = float(np.mean(aopc_vis_top)) if aopc_vis_top else 0.0
    mean_vr = float(np.mean(aopc_vis_rand)) if aopc_vis_rand else 0.0

    return {
        "letterbox_padding_leakage_max": leakage_max,
        "text_aopc_topk": mean_tt,
        "text_aopc_random": mean_tr,
        "text_aopc_ratio": float(mean_tt / mean_tr) if mean_tr > 1e-9 else None,
        "visual_aopc_topk": mean_vt,
        "visual_aopc_random": mean_vr,
        "visual_aopc_ratio": float(mean_vt / mean_vr) if mean_vr > 1e-9 else None,
        "n_text_samples": len(aopc_tok_top),
        "n_visual_samples": len(aopc_vis_top),
    }


def _compute_tier4_ebbinghaus_params(model: ACDMMKTv3_2) -> Dict[str, Any]:
    """Extract learned per-head Ebbinghaus decay rates and modulation weights."""
    ret = model.sub3
    with torch.no_grad():
        theta_step = F.softplus(ret.omega_step).detach().cpu().numpy().tolist()
        theta_time = F.softplus(ret.omega_time).detach().cpu().numpy().tolist()
        theta_kc = F.softplus(ret.omega_kc).detach().cpu().numpy().tolist()
        eta_first = ret.eta_first.detach().cpu().numpy().tolist()
        eta_batch = ret.eta_batch.detach().cpu().numpy().tolist()
    return {
        "theta_step": theta_step,
        "theta_time": theta_time,
        "theta_kc": theta_kc,
        "eta_first": eta_first,
        "eta_batch": eta_batch,
    }


def main() -> None:
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    logger = get_logger("eval_fa_v3_2", log_file=os.path.join(args.output_dir, "comprehensive_evaluation.log"))
    device = _resolve_device(args.device)

    fold_preds: List[np.ndarray] = []
    targets: Optional[np.ndarray] = None
    student_index: Optional[np.ndarray] = None
    fold_global_metrics: List[Dict[str, Any]] = []

    for f in args.folds:
        fdir = os.path.join(args.checkpoint_dir, f"acd_mmkt_v3_2_no_eps_fold{f}")
        p_path = os.path.join(fdir, "test_predictions.npy")
        t_path = os.path.join(fdir, "test_targets.npy")
        u_path = os.path.join(fdir, "test_student_index.npy")
        if not os.path.exists(p_path):
            raise FileNotFoundError(f"Missing fold {f} predictions: {p_path}")
        preds = np.load(p_path)
        fold_preds.append(preds)
        if targets is None:
            targets = np.load(t_path)
        if student_index is None and os.path.exists(u_path):
            student_index = np.load(u_path)
        m = compute_binary_metrics(preds, targets)
        if student_index is not None:
            m["student_macro_auc"] = student_macro_auc(preds, targets, student_index)["macro_auc"]
        fold_global_metrics.append(m)

    assert targets is not None
    ens_preds = np.mean(fold_preds, axis=0)
    ens_metrics = compute_binary_metrics(ens_preds, targets)
    if student_index is not None:
        ens_metrics["student_macro_auc"] = student_macro_auc(ens_preds, targets, student_index)["macro_auc"]

    # 29-Strata Evaluation
    strata_path = os.path.join(args.data_dir, "test_strata_masks.pt")
    strata_results: Dict[str, Any] = {}
    if os.path.exists(strata_path):
        raw_strata = torch.load(strata_path, map_location="cpu", weights_only=False)
        for s_name, s_mask_t in raw_strata.items():
            s_mask = s_mask_t.numpy().astype(bool)
            n_s = int(s_mask.sum())
            if n_s < 10:
                strata_results[s_name] = {"num_samples": n_s, "skipped": True}
                continue
            y_s = targets[s_mask]
            f_aucs = [compute_binary_metrics(fp[s_mask], y_s)["auc"] for fp in fold_preds]
            ens_m = compute_binary_metrics(ens_preds[s_mask], y_s)
            strata_results[s_name] = {
                "num_samples": n_s,
                "pos_rate": float(np.mean(y_s)),
                "mean_auc": float(np.nanmean(f_aucs)),
                "std_auc": float(np.nanstd(f_aucs)),
                "ensemble": ens_m,
            }

    # 4-Tier Explainability & Psychometric Audit on Fold 0
    tier_audit: Dict[str, Any] = {}
    fold0_ckpt = os.path.join(args.checkpoint_dir, "acd_mmkt_v3_2_no_eps_fold0", "best_model.pt")
    if os.path.exists(fold0_ckpt):
        static_bank = load_foundational_assist_static_item_bank(args.data_dir, model_type="acd_mmkt_v3_2")
        test_seq = torch.load(os.path.join(args.data_dir, "sequences_test.pt"), map_location="cpu", weights_only=False)
        mu_prior_f0 = static_bank["mu_concept_folds"][0]
        model, _ = _load_fold0_model(fold0_ckpt, static_bank, device)

        logger.info("Running Tier-1 C12 total-derivative monotonicity audit...")
        c12_ctx = {"strided_seq": test_seq, "eval_mask": test_seq["eval_mask"].bool()}
        tier1 = run_c12_monotonicity_audit(
            dataset_key="foundational_assist",
            model=model,
            ctx=c12_ctx,
            mu_concept_prior=mu_prior_f0,
            device=device,
            max_windows=args.max_c12_windows,
        )
        logger.info("Running Tier-2 LLTM-R difficulty audit (epsilon_q == 0)...")
        tier2 = _compute_tier2_difficulty_audit(
            model=model,
            mu_concept_prior=mu_prior_f0,
            test_seq=test_seq,
            data_dir=args.data_dir,
            out_dir=args.output_dir,
            device=device,
            skip_irt=args.skip_irt,
        )
        tier3 = {}
        if not args.skip_eraser:
            logger.info("Running Tier-3 ERASER & Letterbox padding leakage audit...")
            tier3 = _compute_tier3_eraser_and_letterbox(
                model=model,
                mu_concept_prior=mu_prior_f0,
                test_seq=test_seq,
                device=device,
                max_windows=args.max_eraser_windows,
            )
        logger.info("Extracting Tier-4 Ebbinghaus decay parameters...")
        tier4 = _compute_tier4_ebbinghaus_params(model)
        tier_audit = {
            "tier1_monotonicity_c12": tier1,
            "tier2_difficulty_no_eps": tier2,
            "tier3_eraser_and_letterbox": tier3,
            "tier4_ebbinghaus_decay": tier4,
        }

    # Optional statistical comparison against completed pyKT baselines
    pykt_comparison: Dict[str, Any] = {}
    pykt_root = Path(args.pykt_checkpoint_dir)
    if pykt_root.exists() and student_index is not None:
        preds_dict: Dict[str, np.ndarray] = {"acd_mmkt_v3_2_no_eps": ens_preds}
        point_dict: Dict[str, Dict[str, float]] = {"acd_mmkt_v3_2_no_eps": ens_metrics}
        for model_dir in sorted(pykt_root.iterdir()):
            if not model_dir.is_dir():
                continue
            m_preds = []
            for f in args.folds:
                fp = model_dir / f"{model_dir.name}_fold{f}" / "test_preds.npy"
                if fp.exists():
                    m_preds.append(np.load(fp))
            if len(m_preds) == len(args.folds):
                m_ens = np.mean(m_preds, axis=0)
                if len(m_ens) == len(targets):
                    preds_dict[model_dir.name] = m_ens
                    point_dict[model_dir.name] = compute_binary_metrics(m_ens, targets)
        if len(preds_dict) > 1:
            logger.info(f"Running DeLong & Student Bootstrap vs {len(preds_dict)-1} pyKT baselines...")
            delong = delong_pairwise_tests(preds_dict, targets)
            boot = StudentClusterBootstrap(
                preds_by_model=preds_dict,
                targets=targets,
                student_index=student_index,
                num_replicates=args.bootstrap_reps,
                seed=2026,
            )
            reps = boot.run()
            boot_sum = boot.summarize(reps, point_dict, alpha=0.05)
            p_delong = {k: v["p_value"] for k, v in delong.items() if "acd_mmkt_v3_2_no_eps" in k}
            pykt_comparison = {
                "baselines_included": [k for k in preds_dict if k != "acd_mmkt_v3_2_no_eps"],
                "delong": delong,
                "delong_holm": holm_bonferroni(p_delong),
                "bootstrap": boot_sum,
            }

    global_summary = {
        "mean": {
            k: float(np.mean([m[k] for m in fold_global_metrics if k in m]))
            for k in ("auc", "acc", "rmse", "log_loss", "brier", "ece", "student_macro_auc")
            if all(k in m for m in fold_global_metrics)
        },
        "std": {
            k: float(np.std([m[k] for m in fold_global_metrics if k in m]))
            for k in ("auc", "acc", "rmse", "log_loss", "brier", "ece", "student_macro_auc")
            if all(k in m for m in fold_global_metrics)
        },
        "ensemble": ens_metrics,
        "folds": fold_global_metrics,
    }

    report = {
        "model_name": "acd_mmkt_v3_2_no_eps",
        "dataset": "foundational_assist",
        "global_metrics": global_summary,
        "strata_metrics": strata_results,
        "explainability_audit_fold0": tier_audit,
        "pykt_comparison": pykt_comparison,
    }

    json_out = os.path.join(args.output_dir, "comprehensive_evaluation.json")
    with open(json_out, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    md_lines = [
        "# Comprehensive Evaluation — ACD-MMKTv3.2 (No $\\epsilon_q$) on FoundationalASSIST",
        "",
        "## 1. Global 5-Fold Metrics",
        f"- **Mean Test AUC:** `{global_summary['mean']['auc']:.4f} ± {global_summary['std']['auc']:.4f}`",
        f"- **Mean Test ACC:** `{global_summary['mean']['acc']:.4f} ± {global_summary['std']['acc']:.4f}`",
        f"- **Mean Test RMSE:** `{global_summary['mean']['rmse']:.4f} ± {global_summary['std']['rmse']:.4f}`",
        f"- **5-Fold Soft Ensemble AUC / ACC:** `{ens_metrics['auc']:.4f}` / `{ens_metrics['acc']:.4f}`",
        "",
        "## 2. Stratified Performance Summary",
        "| Stratum | N | Mean AUC ± Std | Ensemble AUC | Ensemble ACC |",
        "| :--- | :---: | :---: | :---: | :---: |",
    ]
    for s_name, s_val in strata_results.items():
        if s_val.get("skipped"):
            md_lines.append(f"| `{s_name}` | {s_val['num_samples']} | skipped | — | — |")
        else:
            md_lines.append(
                f"| `{s_name}` | {s_val['num_samples']:,} | "
                f"{s_val['mean_auc']:.4f} ± {s_val['std_auc']:.4f} | "
                f"{s_val['ensemble']['auc']:.4f} | {s_val['ensemble']['acc']:.4f} |"
            )

    if tier_audit:
        t2 = tier_audit.get("tier2_difficulty_no_eps", {})
        t3 = tier_audit.get("tier3_eraser_and_letterbox", {})
        md_lines.extend(
            [
                "",
                "## 3. 4-Tier Explainability Audit (Fold 0)",
                f"- **Tier 2 `epsilon_q == 0` invariant:** `{t2.get('epsilon_q_strictly_zero')}` (max `|eps|` = `{t2.get('max_abs_epsilon_q', 0.0):.2e}`)",
                f"- **Tier 3 Letterbox Padding Leakage (max):** `{t3.get('letterbox_padding_leakage_max', 0.0):.6f}`",
            ]
        )

    md_out = os.path.join(args.output_dir, "comprehensive_evaluation.md")
    with open(md_out, "w", encoding="utf-8") as f:
        f.write("\n".join(md_lines) + "\n")
    logger.info(f"Saved comprehensive evaluation report to {json_out} and {md_out}")


if __name__ == "__main__":
    main()
