"""
5-Fold Cross-Validation Runner for ACD-MMKTv3.2 (without epsilon_q) across all 5 Datasets:
XES3G5M, Eedi, ASSISTments 2009, ASSISTments 2012, and ASSISTments 2017Chall.

Strictly follows docs/models/ACD-MMKTv3.2.md with item-specific residual epsilon_q removed:
- use_lltm_r_residual = False (epsilon_q == 0 identically)
- Stage 1 only (stage2_epochs = 0, lambda_epsilon = 0.0)
- Multimodal mode (use_multimodal=True, beta_d_stage1=0.10, lambda_sparse=0.005) on XES3G5M & Eedi
- Non-multimodal mode (use_multimodal=False, beta_d_stage1=0.0, lambda_sparse=0.0) on ASSISTments

Usage:
    conda run -n kt-research-env python scripts/run_5fold_acd_mmkt_v3_2_no_eps.py --dataset xes3g5m --profile colab_t4
    conda run -n kt-research-env python scripts/run_5fold_acd_mmkt_v3_2_no_eps.py --dataset assist2009 --profile colab_t4
"""

import argparse
import gc
import json
import os
import shutil
import sys
from typing import Any, Dict, List, Optional, Tuple

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("PYTORCH_MPS_HIGH_WATERMARK_RATIO", "0.0")

import numpy as np
import torch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.data.dataset_router import (
    get_dataloaders_for_dataset,
    resolve_dataset_key,
    resolve_dataset_paths,
    resolve_split_tag,
)
from src.evaluation.benchmark_statistics import compute_binary_metrics, student_macro_auc
from src.models.mmkt.acd_mmkt_v3_2 import ACDMMKTv3_2
from src.training.acd_v3_2_trainer import ACDMMKTv3_2Trainer
from src.utils.config import load_yaml_config
from src.utils.logger import get_logger
from src.utils.seed import set_seed


DATASET_CONFIG_MAP = {
    "xes3g5m": "configs/dataset/xes3g5m.yaml",
    "eedi": "configs/dataset/eedi_task34.yaml",
    "foundational_assist": "configs/dataset/foundational_assist.yaml",
    "assist2009": "configs/dataset/assist2009_pykt.yaml",
    "assist2012": "configs/dataset/assist2012_pykt.yaml",
    "assist2017": "configs/dataset/assist2017_pykt.yaml",
}


def parse_args():
    parser = argparse.ArgumentParser(
        description="5-Fold CV runner for ACD-MMKTv3.2 without epsilon_q across all 6 datasets."
    )
    parser.add_argument(
        "--dataset",
        type=str,
        required=True,
        choices=["xes3g5m", "eedi", "foundational_assist", "assist2009", "assist2012", "assist2017"],
        help="Target dataset key.",
    )
    parser.add_argument("--config-model", type=str, default="configs/model/acd_mmkt_v3_2_no_eps.yaml")
    parser.add_argument("--config-train", type=str, default="configs/train_acd_mmkt_v3_2_no_eps.yaml")
    parser.add_argument("--config-dataset", type=str, default=None)
    parser.add_argument("--test-split", type=str, choices=["unified", "public", "private"], default="unified")
    parser.add_argument("--folds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    parser.add_argument("--stage1-epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--stage1-lr", type=float, default=None)
    parser.add_argument("--patience", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument(
        "--profile",
        type=str,
        choices=["m1_pro", "dual_gpu_5060ti", "dual_gpu_3060", "kaggle_t4", "colab_t4", "colab_l4", "colab_a100"],
        default=None,
    )
    parser.add_argument("--precision", type=str, choices=["fp32", "amp_fp16", "amp_bf16"], default=None)
    parser.add_argument("--grad-accum-steps", type=int, default=None)
    parser.add_argument("--num-workers", type=int, default=None)
    parser.add_argument("--checkpoint-dir", type=str, default=None)
    parser.add_argument("--output-report-dir", type=str, default=None)
    parser.add_argument("--drive-backup-dir", type=str, default=None)
    parser.add_argument("--eval-only", action="store_true")
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def _sync_dir_to_drive(local_dir: str, drive_root: Optional[str], rel_subpath: str) -> None:
    if not drive_root:
        return
    dst = os.path.join(drive_root, rel_subpath)
    os.makedirs(dst, exist_ok=True)
    shutil.copytree(local_dir, dst, dirs_exist_ok=True)


@torch.no_grad()
def _predict_test_with_uids(
    model: ACDMMKTv3_2,
    test_loader,
    mu_concept_prior: torch.Tensor,
    device: torch.device,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Run deterministic cached evaluation returning aligned (preds, targets, student_index)."""
    model.eval()
    model.precompute_item_bank_cache(mu_concept_prior.to(device), chunk_size=256)
    preds_list: List[np.ndarray] = []
    targets_list: List[np.ndarray] = []
    uids_list: List[np.ndarray] = []

    for batch in test_loader:
        batch_dev = {
            k: (v.to(device, non_blocking=True) if isinstance(v, torch.Tensor) else v)
            for k, v in batch.items()
        }
        em = batch_dev.get("eval_mask", batch_dev["loss_mask"]).bool()
        out = model(batch_dev, mu_concept_prior=mu_concept_prior.to(device), use_cache=True)
        if em.any():
            preds_list.append(out["probs"][em].detach().float().cpu().numpy())
            targets_list.append(batch_dev["r_seq"][em].detach().cpu().numpy().astype(np.int64))
            uid_mat = batch_dev["uid"].unsqueeze(1).expand_as(em)
            uids_list.append(uid_mat[em].detach().cpu().numpy().astype(np.int64))

    model.clear_item_bank_cache()
    preds = np.concatenate(preds_list) if preds_list else np.array([], dtype=np.float32)
    targets = np.concatenate(targets_list) if targets_list else np.array([], dtype=np.int64)
    raw_uids = np.concatenate(uids_list) if uids_list else np.array([], dtype=np.int64)
    _, student_index = np.unique(raw_uids, return_inverse=True)
    return preds, targets, student_index


def _compute_rich_metrics(
    preds: np.ndarray,
    targets: np.ndarray,
    student_index: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    metrics = compute_binary_metrics(preds, targets)
    if student_index is not None and len(student_index) == len(preds):
        macro = student_macro_auc(preds, targets, student_index)
        metrics["student_macro_auc"] = macro["macro_auc"]
        metrics["student_macro_auc_std"] = macro["std_auc"]
    return metrics


def run_fold(
    fold: int,
    dataset_key: str,
    paths: Dict[str, str],
    model_cfg: Dict[str, Any],
    train_cfg: Dict[str, Any],
    args,
    logger,
) -> Dict[str, Any]:
    """Train and/or evaluate a single fold of ACD-MMKTv3.2 (without epsilon_q)."""
    split_tag = resolve_split_tag(dataset_key, args.test_split)
    fold_dir = os.path.join(paths["checkpoint_dir"], f"acd_mmkt_v3_2_no_eps_fold{fold}")
    os.makedirs(fold_dir, exist_ok=True)

    ckpt_path = os.path.join(fold_dir, "best_model.pt")
    preds_path = os.path.join(fold_dir, f"test_predictions{split_tag}.npy")
    targets_path = os.path.join(fold_dir, f"test_targets{split_tag}.npy")
    uids_path = os.path.join(fold_dir, f"test_student_index{split_tag}.npy")
    metrics_path = os.path.join(fold_dir, f"fold_metrics{split_tag}.json")

    if (
        not args.force
        and os.path.exists(ckpt_path)
        and os.path.exists(preds_path)
        and os.path.exists(metrics_path)
    ):
        logger.info(f"[RESUME] Skipping {dataset_key} Fold {fold}: found {metrics_path}")
        with open(metrics_path, "r", encoding="utf-8") as f:
            return json.load(f)

    seed = int(args.seed) if args.seed is not None else int(train_cfg.get("seed", 42))
    set_seed(seed)

    is_multimodal = dataset_key in ("xes3g5m", "eedi", "foundational_assist")
    stage1_epochs = (
        int(args.stage1_epochs)
        if args.stage1_epochs is not None
        else int(train_cfg.get("stage1_epochs", 50))
    )
    batch_size = int(args.batch_size) if args.batch_size is not None else int(train_cfg.get("batch_size", 64))
    test_batch_size = int(train_cfg.get("test_batch_size", 128))
    stage1_lr = float(args.stage1_lr) if args.stage1_lr is not None else float(train_cfg.get("stage1_lr", 1e-3))
    patience = int(args.patience) if args.patience is not None else int(train_cfg.get("stage1_patience", 10))
    precision = args.precision or str(train_cfg.get("precision", "fp32"))
    grad_accum = int(args.grad_accum_steps) if args.grad_accum_steps is not None else int(train_cfg.get("grad_accum_steps", 1))
    num_workers = int(args.num_workers) if args.num_workers is not None else int(train_cfg.get("num_workers", 0))
    device_arg = args.device or train_cfg.get("device", None)

    p_drop = float(train_cfg.get("p_drop", 0.15)) if is_multimodal else 0.0
    beta_d_stage1 = float(train_cfg.get("beta_d_stage1", 0.10)) if is_multimodal else 0.0
    lambda_sparse = float(train_cfg.get("lambda_sparse", 0.005)) if is_multimodal else 0.0

    train_loader, val_loader, test_loader, static_item_bank = get_dataloaders_for_dataset(
        dataset_key=dataset_key,
        data_dir=paths["data_dir"],
        val_fold=fold,
        model_type="acd_mmkt_v3_2",
        batch_size=batch_size,
        test_batch_size=test_batch_size,
        p_drop=p_drop,
        test_stride=int(train_cfg.get("test_stride", 100)),
        num_workers=num_workers,
        test_split=args.test_split,
    )

    item_bank_meta = train_loader.dataset.get_static_item_bank()
    n_q = item_bank_meta.get("N_q")
    d_q = item_bank_meta.get("D_q")
    mu_concept_prior = item_bank_meta.get("mu_concept")

    fold_model_cfg = dict(model_cfg)
    fold_model_cfg["use_multimodal"] = is_multimodal
    fold_model_cfg["use_solution"] = bool(model_cfg.get("use_solution", True)) and is_multimodal
    fold_model_cfg["use_visual"] = bool(model_cfg.get("use_visual", True)) and is_multimodal
    fold_model_cfg["use_lltm_r_residual"] = False
    fold_model_cfg["num_questions"] = int(static_item_bank["modality_masks"].size(0))
    if "num_kcs" in item_bank_meta:
        fold_model_cfg["num_kcs"] = int(item_bank_meta["num_kcs"])
    elif "acd_kc_init_emb" in static_item_bank and static_item_bank["acd_kc_init_emb"] is not None:
        fold_model_cfg["num_kcs"] = int(static_item_bank["acd_kc_init_emb"].size(0))

    model = ACDMMKTv3_2(
        static_item_bank=static_item_bank,
        d_raw_txt=int(fold_model_cfg.get("d_raw_txt", 768)),
        d_raw_img=int(fold_model_cfg.get("d_raw_img", 768)),
        d_model=int(fold_model_cfg.get("d_model", 128)),
        num_heads=int(fold_model_cfg.get("num_heads", 4)),
        max_seq_len=int(fold_model_cfg.get("max_seq_len", 200)),
        dropout=float(fold_model_cfg.get("dropout", 0.15)),
        p_drop=p_drop,
        concept_mode=str(fold_model_cfg.get("concept_mode", "pairwise_gcn")),
        gcn_layers=int(fold_model_cfg.get("gcn_layers", 1)),
        gamma_vis=float(fold_model_cfg.get("gamma_vis", 1.5)),
        delta_a=float(fold_model_cfg.get("delta_a", 0.1)),
        use_solution=fold_model_cfg["use_solution"],
        use_visual=fold_model_cfg["use_visual"],
        use_exercise_attn=bool(fold_model_cfg.get("use_exercise_attn", True)),
        use_lltm_r_residual=False,
        post_diag_mode=str(fold_model_cfg.get("post_diag_mode", "none")),
        use_multimodal=is_multimodal,
        use_3pl_guessing=False,
    )

    del static_item_bank
    gc.collect()

    num_params = int(sum(p.numel() for p in model.parameters() if p.requires_grad))
    trainer = ACDMMKTv3_2Trainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        d_q=d_q,
        test_loader=test_loader,
        n_q=n_q,
        mu_concept_prior=mu_concept_prior,
        stage1_lr=stage1_lr,
        stage2_lr=float(train_cfg.get("stage2_lr", 2e-4)),
        weight_decay=float(train_cfg.get("weight_decay", 1e-4)),
        max_grad_norm=float(train_cfg.get("max_grad_norm", 1.0)),
        stage1_patience=patience,
        stage2_patience=0,
        device=device_arg,
        precision=precision,
        grad_accum_steps=grad_accum,
        save_dir=fold_dir,
        val_fold=fold,
        model_cfg=fold_model_cfg,
        stage1_warmup_epochs=int(train_cfg.get("stage1_warmup_epochs", 2)),
        stage1_eta_min=float(train_cfg.get("stage1_eta_min", 1e-5)),
        beta_d_stage1=beta_d_stage1,
        lambda_sparse=lambda_sparse,
        lambda_epsilon=0.0,
        kappa=float(train_cfg.get("kappa", 10.0)),
        logger=logger,
    )

    train_res: Dict[str, Any] = {}
    if not args.eval_only:
        train_res = trainer.train(stage1_epochs=stage1_epochs, stage2_epochs=0)
    elif not os.path.exists(ckpt_path):
        raise FileNotFoundError(f"Eval-only requested but missing checkpoint: {ckpt_path}")

    ckpt = torch.load(ckpt_path, map_location=trainer.device, weights_only=False)
    trainer.model.load_state_dict(ckpt["model_state_dict"])

    preds, targets, student_index = _predict_test_with_uids(
        trainer.model,
        test_loader,
        trainer.mu_concept_prior,
        trainer.device,
    )
    np.save(preds_path, preds)
    np.save(targets_path, targets)
    np.save(uids_path, student_index)

    test_metrics = _compute_rich_metrics(preds, targets, student_index)
    fold_out = {
        "model_name": "acd_mmkt_v3_2_no_eps",
        "dataset": dataset_key,
        "fold": fold,
        "use_multimodal": is_multimodal,
        "use_lltm_r_residual": False,
        "num_parameters": num_params,
        "best_epoch": int(ckpt.get("epoch", train_res.get("best_epoch", 0))),
        "best_val_auc": float(ckpt.get("best_val_auc", train_res.get("best_val_auc", 0.0))),
        "test_metrics": test_metrics,
        "train_time_mins": float(train_res.get("total_time_mins", 0.0)),
    }
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(fold_out, f, indent=2)

    _sync_dir_to_drive(
        fold_dir,
        args.drive_backup_dir,
        os.path.join("checkpoints", "acd_mmkt_v3_2_no_eps", dataset_key, f"acd_mmkt_v3_2_no_eps_fold{fold}"),
    )
    logger.info(
        f"[{dataset_key}][Fold {fold}] Test AUC={test_metrics['auc']:.4f} | "
        f"ACC={test_metrics['acc']:.4f} | RMSE={test_metrics['rmse']:.4f} | "
        f"Macro-AUC={test_metrics.get('student_macro_auc', 0.0):.4f}"
    )
    return fold_out


def synthesize_5fold_summary(
    dataset_key: str,
    paths: Dict[str, str],
    fold_results: List[Dict[str, Any]],
    test_split: str,
    drive_backup_dir: Optional[str],
    logger,
) -> Dict[str, Any]:
    """Aggregate 5-fold metrics (Mean +/- Std) and compute 5-fold soft ensemble."""
    split_tag = resolve_split_tag(dataset_key, test_split)
    report_dir = paths["output_report_dir"]
    os.makedirs(report_dir, exist_ok=True)

    all_preds: List[np.ndarray] = []
    targets: Optional[np.ndarray] = None
    student_index: Optional[np.ndarray] = None

    for res in fold_results:
        f = res["fold"]
        fold_dir = os.path.join(paths["checkpoint_dir"], f"acd_mmkt_v3_2_no_eps_fold{f}")
        p_path = os.path.join(fold_dir, f"test_predictions{split_tag}.npy")
        t_path = os.path.join(fold_dir, f"test_targets{split_tag}.npy")
        u_path = os.path.join(fold_dir, f"test_student_index{split_tag}.npy")
        if os.path.exists(p_path):
            all_preds.append(np.load(p_path))
        if targets is None and os.path.exists(t_path):
            targets = np.load(t_path)
        if student_index is None and os.path.exists(u_path):
            student_index = np.load(u_path)

    aucs = [r["test_metrics"]["auc"] for r in fold_results]
    accs = [r["test_metrics"]["acc"] for r in fold_results]
    rmses = [r["test_metrics"]["rmse"] for r in fold_results]
    log_losses = [r["test_metrics"]["log_loss"] for r in fold_results]
    briers = [r["test_metrics"]["brier"] for r in fold_results]
    eces = [r["test_metrics"]["ece"] for r in fold_results]
    macro_aucs = [r["test_metrics"].get("student_macro_auc", 0.0) for r in fold_results]

    ensemble_metrics: Dict[str, Any] = {}
    if all_preds and targets is not None and len(all_preds) == len(fold_results):
        ens_preds = np.mean(all_preds, axis=0)
        ensemble_metrics = _compute_rich_metrics(ens_preds, targets, student_index)
        np.save(os.path.join(report_dir, f"ensemble_predictions{split_tag}.npy"), ens_preds)

    summary = {
        "model_name": "acd_mmkt_v3_2_no_eps",
        "dataset": dataset_key,
        "display_name": paths["display_name"],
        "num_folds": len(fold_results),
        "num_parameters": fold_results[0]["num_parameters"] if fold_results else 0,
        "fold_aucs": aucs,
        "fold_accs": accs,
        "mean_auc": float(np.mean(aucs)),
        "std_auc": float(np.std(aucs)),
        "mean_acc": float(np.mean(accs)),
        "std_acc": float(np.std(accs)),
        "mean_rmse": float(np.mean(rmses)),
        "std_rmse": float(np.std(rmses)),
        "mean_log_loss": float(np.mean(log_losses)),
        "std_log_loss": float(np.std(log_losses)),
        "mean_brier": float(np.mean(briers)),
        "mean_ece": float(np.mean(eces)),
        "mean_macro_auc": float(np.mean(macro_aucs)),
        "ensemble_metrics": ensemble_metrics,
        "folds": fold_results,
    }

    json_path = os.path.join(report_dir, f"acd_mmkt_v3_2_no_eps_5fold_summary{split_tag}.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    md_lines = [
        f"# ACD-MMKTv3.2 (without epsilon_q) 5-Fold Report — {paths['display_name']}",
        "",
        f"- **Evaluated Folds:** {len(fold_results)} | **Parameters:** {summary['num_parameters']:,}",
        f"- **Mean Test AUC:** `{summary['mean_auc']:.4f} ± {summary['std_auc']:.4f}`",
        f"- **Mean Test ACC:** `{summary['mean_acc']:.4f} ± {summary['std_acc']:.4f}`",
        f"- **Mean Test RMSE:** `{summary['mean_rmse']:.4f} ± {summary['std_rmse']:.4f}`",
    ]
    if ensemble_metrics:
        md_lines.append(
            f"- **5-Fold Ensemble AUC / ACC:** `{ensemble_metrics['auc']:.4f}` / `{ensemble_metrics['acc']:.4f}`"
        )
    md_path = os.path.join(report_dir, f"acd_mmkt_v3_2_no_eps_5fold_summary{split_tag}.md")
    with open(md_path, "w", encoding="utf-8") as f:
        f.write("\n".join(md_lines) + "\n")

    _sync_dir_to_drive(
        report_dir,
        drive_backup_dir,
        os.path.join("reports", "acd_mmkt_v3_2_no_eps", dataset_key),
    )
    logger.info(
        f"[{dataset_key}] 5-Fold ACD-MMKTv3.2 (no eps) Summary: "
        f"AUC={summary['mean_auc']:.4f} +/- {summary['std_auc']:.4f} | "
        f"ACC={summary['mean_acc']:.4f} +/- {summary['std_acc']:.4f}"
    )
    return summary


def main():
    args = parse_args()
    dataset_cfg_path = args.config_dataset or DATASET_CONFIG_MAP[args.dataset]
    dataset_cfg = load_yaml_config(dataset_cfg_path) if os.path.exists(dataset_cfg_path) else {}
    dataset_key = resolve_dataset_key(dataset_cfg=dataset_cfg, dataset_arg=args.dataset)

    model_cfg = load_yaml_config(args.config_model)
    train_cfg = load_yaml_config(args.config_train)
    if args.profile and "profiles" in train_cfg and args.profile in train_cfg["profiles"]:
        for k, v in train_cfg["profiles"][args.profile].items():
            train_cfg[k] = v

    paths = resolve_dataset_paths(
        dataset_key=dataset_key,
        dataset_cfg=dataset_cfg,
        train_cfg=train_cfg,
        checkpoint_dir=args.checkpoint_dir,
        output_report_dir=args.output_report_dir,
        model_family="acd_mmkt_v3_2_no_eps",
    )

    os.makedirs(paths["log_dir"], exist_ok=True)
    logger = get_logger(
        f"acd_v3_2_no_eps_{dataset_key}",
        log_file=os.path.join(paths["log_dir"], f"run_5fold_{dataset_key}.log"),
    )

    fold_results: List[Dict[str, Any]] = []
    for f in args.folds:
        res = run_fold(
            fold=f,
            dataset_key=dataset_key,
            paths=paths,
            model_cfg=model_cfg,
            train_cfg=train_cfg,
            args=args,
            logger=logger,
        )
        fold_results.append(res)

    if fold_results:
        synthesize_5fold_summary(
            dataset_key=dataset_key,
            paths=paths,
            fold_results=fold_results,
            test_split=args.test_split,
            drive_backup_dir=args.drive_backup_dir,
            logger=logger,
        )


if __name__ == "__main__":
    main()
