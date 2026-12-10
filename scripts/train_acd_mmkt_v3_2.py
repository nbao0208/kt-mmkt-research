"""
CLI Entry Point for Training ACD-MMKTv3.2 on XES3G5M or Eedi (Task 3 & 4) with 5-Fold CV.
Asymmetric Causal-Disentangled Multimodal Knowledge Tracing v3.2.

Implements Two-Stage Content-Preserving Residual Training with endogenous CTT
interaction-weighted supervision L_D^(CTT-IW) (zero offline 2PL-IRT dependency).

Usage:
    # Default 1-Layer Pairwise Co-Occurrence GCN on XES3G5M Fold 0
    conda run -n kt-research-env python scripts/train_acd_mmkt_v3_2.py --dataset xes3g5m --val-fold 0

    # Fair Eedi Fold 0 (post_diag_mode=none)
    conda run -n kt-research-env python scripts/train_acd_mmkt_v3_2.py --dataset eedi --val-fold 0 --profile m1_pro

    # 0-Layer Semantic KC ablation
    conda run -n kt-research-env python scripts/train_acd_mmkt_v3_2.py --dataset xes3g5m --val-fold 0 --concept-mode zero_layer_semantic
"""

import argparse
import gc
import json
import os
import sys

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("PYTORCH_MPS_HIGH_WATERMARK_RATIO", "0.0")

import numpy as np
import torch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.data.dataset_router import (
    get_dataloaders_for_dataset,
    resolve_dataset_key,
    resolve_dataset_paths,
)
from src.models.mmkt.acd_mmkt_v3_2 import ACDMMKTv3_2
from src.training.acd_v3_2_trainer import ACDMMKTv3_2Trainer
from src.utils.config import load_yaml_config
from src.utils.logger import get_logger
from src.utils.seed import set_seed


def parse_args():
    """Parse CLI arguments for ACD-MMKTv3.2 two-stage training."""
    parser = argparse.ArgumentParser(description="Train ACD-MMKTv3.2 on XES3G5M or Eedi.")
    parser.add_argument("--dataset", type=str, choices=["xes3g5m", "eedi"], default=None, help="Target dataset ('xes3g5m' or 'eedi')")
    parser.add_argument("--config-model", type=str, default="configs/model/acd_mmkt_v3_2.yaml", help="Path to model config YAML")
    parser.add_argument("--config-train", type=str, default=None, help="Path to train config YAML")
    parser.add_argument("--config-dataset", type=str, default=None, help="Path to dataset config YAML")
    parser.add_argument("--val-fold", type=int, default=None, help="Designated validation fold (0..4)")
    parser.add_argument("--test-split", type=str, choices=["unified", "public", "private"], default=None, help="Eedi test split")
    parser.add_argument("--concept-mode", type=str, choices=["pairwise_gcn", "zero_layer_semantic"], default=None, help="Concept encoder mode")
    parser.add_argument("--gcn-layers", type=int, default=None, help="Number of GCN layers when concept-mode=pairwise_gcn (default: 1)")
    parser.add_argument("--no-exercise-attn", action="store_true", help="Disable Stream 1 Causal Self-Attention (lite variant)")
    parser.add_argument("--no-lltm-r-residual", action="store_true", help="Disable LLTM-R item residual epsilon_q")
    parser.add_argument("--post-diag-mode", type=str, choices=["none", "behavioral", "diagnostic"], default=None, help="Override post-diagnostic vector mode")
    parser.add_argument("--stage1-epochs", type=int, default=None, help="Max epochs for Stage 1")
    parser.add_argument("--stage2-epochs", type=int, default=None, help="Max epochs for Stage 2")
    parser.add_argument("--batch-size", type=int, default=None, help="Training mini-batch size")
    parser.add_argument("--stage1-lr", type=float, default=None, help="Peak AdamW LR for Stage 1")
    parser.add_argument("--stage2-lr", type=float, default=None, help="Peak AdamW LR for Stage 2")
    parser.add_argument("--beta-d-stage1", type=float, default=None, help="Stage-1 weight for L_D^(CTT-IW)")
    parser.add_argument("--lambda-sparse", type=float, default=None, help="Stage-1 weight for content difficulty shrinkage")
    parser.add_argument("--lambda-epsilon", type=float, default=None, help="Stage-2 weight for LLTM-R epsilon_q L2 shrinkage")
    parser.add_argument("--stage2-freeze-sub1", action="store_true", help="Also freeze Subsystem 1 and concept encoder during Stage 2")
    parser.add_argument("--seed", type=int, default=None, help="Random seed")
    parser.add_argument("--device", type=str, default=None, help="Compute device")
    parser.add_argument(
        "--profile",
        type=str,
        choices=["m1_pro", "dual_gpu_5060ti", "dual_gpu_3060", "kaggle_t4", "colab_t4", "colab_l4", "colab_a100", "colab_tpu_v5e"],
        default=None,
        help="Hardware execution profile",
    )
    parser.add_argument("--precision", type=str, choices=["fp32", "amp_fp16", "amp_bf16"], default=None, help="Precision mode")
    parser.add_argument("--grad-accum-steps", type=int, default=None, help="Gradient accumulation steps")
    parser.add_argument("--num-workers", type=int, default=None, help="DataLoader workers")
    parser.add_argument("--save-dir", type=str, default=None, help="Checkpoint output directory")
    return parser.parse_args()


@torch.no_grad()
def _dump_test_predictions(
    model: ACDMMKTv3_2,
    test_loader,
    mu_concept_prior: torch.Tensor,
    device: torch.device,
    save_dir: str,
    pred_filename: str = "test_predictions.npy",
    save_targets: bool = True,
) -> None:
    """Evaluate checkpoint on test_loader and persist flat predictions and targets."""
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
    if preds:
        np.save(os.path.join(save_dir, pred_filename), np.concatenate(preds))
        if save_targets:
            np.save(os.path.join(save_dir, "test_targets.npy"), np.concatenate(targets))


def main():
    args = parse_args()

    # 1. Resolve dataset and load configs
    config_dataset_path = args.config_dataset
    if config_dataset_path is None:
        config_dataset_path = "configs/dataset/eedi_task34.yaml" if args.dataset == "eedi" else "configs/dataset/xes3g5m.yaml"
    dataset_cfg = load_yaml_config(config_dataset_path)
    dataset_key = resolve_dataset_key(dataset_cfg=dataset_cfg, dataset_arg=args.dataset)

    config_train_path = args.config_train
    if config_train_path is None:
        eedi_train_cfg = "configs/train_acd_mmkt_v3_2_eedi.yaml"
        config_train_path = eedi_train_cfg if (dataset_key == "eedi" and os.path.exists(eedi_train_cfg)) else "configs/train_acd_mmkt_v3_2.yaml"

    model_cfg = load_yaml_config(args.config_model)
    train_cfg = load_yaml_config(config_train_path)
    paths = resolve_dataset_paths(
        dataset_key=dataset_key,
        dataset_cfg=dataset_cfg,
        train_cfg=train_cfg,
        model_family="acd_mmkt_v3_2",
    )

    if args.profile and "profiles" in train_cfg and args.profile in train_cfg["profiles"]:
        for k, v in train_cfg["profiles"][args.profile].items():
            train_cfg[k] = v

    val_fold = args.val_fold if args.val_fold is not None else int(train_cfg.get("val_fold", 0))
    stage1_epochs = args.stage1_epochs if args.stage1_epochs is not None else int(train_cfg.get("stage1_epochs", 50))
    stage2_epochs = args.stage2_epochs if args.stage2_epochs is not None else int(train_cfg.get("stage2_epochs", 20))
    batch_size = args.batch_size if args.batch_size is not None else int(train_cfg.get("batch_size", 64))
    test_batch_size = int(train_cfg.get("test_batch_size", 128))
    stage1_lr = args.stage1_lr if args.stage1_lr is not None else float(train_cfg.get("stage1_lr", 1e-3))
    stage2_lr = args.stage2_lr if args.stage2_lr is not None else float(train_cfg.get("stage2_lr", 2e-4))
    beta_d_stage1 = args.beta_d_stage1 if args.beta_d_stage1 is not None else float(train_cfg.get("beta_d_stage1", 0.10))
    lambda_sparse = args.lambda_sparse if args.lambda_sparse is not None else float(train_cfg.get("lambda_sparse", 0.005))
    lambda_epsilon = args.lambda_epsilon if args.lambda_epsilon is not None else float(train_cfg.get("lambda_epsilon", 0.05))
    stage2_freeze_sub1 = bool(args.stage2_freeze_sub1 or train_cfg.get("stage2_freeze_sub1", False))
    seed = args.seed if args.seed is not None else int(train_cfg.get("seed", 42))
    device_arg = args.device if args.device is not None else train_cfg.get("device", None)
    precision = args.precision if args.precision is not None else str(train_cfg.get("precision", "fp32"))
    grad_accum_steps = args.grad_accum_steps if args.grad_accum_steps is not None else int(train_cfg.get("grad_accum_steps", 1))
    num_workers = args.num_workers if args.num_workers is not None else int(train_cfg.get("num_workers", 0))
    test_split = args.test_split or train_cfg.get("test_split", "unified")

    if args.concept_mode is not None:
        model_cfg["concept_mode"] = args.concept_mode
    if args.gcn_layers is not None:
        model_cfg["gcn_layers"] = args.gcn_layers
    if args.no_exercise_attn:
        model_cfg["use_exercise_attn"] = False
    if args.no_lltm_r_residual:
        model_cfg["use_lltm_r_residual"] = False
    if args.post_diag_mode is not None:
        model_cfg["post_diag_mode"] = args.post_diag_mode
    elif "post_diag_mode" in train_cfg and train_cfg["post_diag_mode"] is not None:
        model_cfg["post_diag_mode"] = train_cfg["post_diag_mode"]

    num_questions = int(dataset_cfg.get("num_questions", model_cfg.get("num_questions", 7652)))
    num_kcs = int(dataset_cfg.get("num_kcs", model_cfg.get("num_kcs", 1175)))
    model_cfg["dataset_name"] = paths["display_name"]
    model_cfg["num_questions"] = num_questions
    model_cfg["num_kcs"] = num_kcs

    p_drop = float(train_cfg.get("p_drop", model_cfg.get("p_visual_drop", 0.15)))
    model_cfg["p_visual_drop"] = p_drop
    model_cfg["p_drop"] = p_drop

    concept_mode = str(model_cfg.get("concept_mode", "pairwise_gcn"))
    suffix = f"_{concept_mode}"
    if not model_cfg.get("use_exercise_attn", True):
        suffix += "_lite"

    if args.save_dir is not None:
        save_dir = args.save_dir
    elif train_cfg.get("save_dir") is not None:
        save_dir = train_cfg["save_dir"]
    else:
        save_dir = os.path.join(paths["checkpoint_dir"], f"acd_mmkt_v3_2_fold{val_fold}{suffix}")

    log_dir = paths["log_dir"]
    os.makedirs(log_dir, exist_ok=True)
    log_file = os.path.join(log_dir, f"train_acd_mmkt_v3_2_fold{val_fold}{suffix}.log")
    logger = get_logger(f"train_v3_2_{dataset_key}_f{val_fold}", log_file=log_file)

    logger.info(
        f"Dataset: {paths['display_name']} | concept_mode={concept_mode} | "
        f"gcn_layers={model_cfg.get('gcn_layers', 1)} | use_exercise_attn={model_cfg.get('use_exercise_attn', True)} | "
        f"post_diag_mode={model_cfg.get('post_diag_mode', 'none')} | "
        f"S1(ep={stage1_epochs}, lr={stage1_lr}, beta_d={beta_d_stage1}, sparse={lambda_sparse}) | "
        f"S2(ep={stage2_epochs}, lr={stage2_lr}, lambda_eps={lambda_epsilon}, freeze_sub1={stage2_freeze_sub1})"
    )
    logger.info(f"Target Checkpoint Directory: {save_dir}")

    set_seed(seed)
    data_dir = paths["data_dir"]

    # 2. Construct DataLoaders & retrieve fold-specific endogenous CTT metadata (no b_q_irt)
    train_loader, val_loader, test_loader, static_item_bank = get_dataloaders_for_dataset(
        dataset_key=dataset_key,
        data_dir=data_dir,
        val_fold=val_fold,
        model_type="acd_mmkt_v3_2",
        batch_size=batch_size,
        test_batch_size=test_batch_size,
        p_drop=p_drop,
        test_stride=int(train_cfg.get("test_stride", dataset_cfg.get("test_stride", 100))),
        num_workers=num_workers,
        test_split=test_split,
    )

    item_bank_meta = train_loader.dataset.get_static_item_bank()
    n_q = item_bank_meta.get("N_q")
    d_q = item_bank_meta.get("D_q")
    mu_concept_prior = item_bank_meta.get("mu_concept")
    if d_q is None:
        raise RuntimeError(f"Missing fold-specific Empirical Bayes CTT difficulty D_q in {data_dir}.")

    # 3. Instantiate ACDMMKTv3_2
    model = ACDMMKTv3_2(
        static_item_bank=static_item_bank,
        d_raw_txt=int(model_cfg.get("d_raw_txt", 768)),
        d_raw_img=int(model_cfg.get("d_raw_img", 768)),
        d_model=int(model_cfg.get("d_model", 128)),
        num_heads=int(model_cfg.get("num_heads", 4)),
        max_seq_len=int(model_cfg.get("max_seq_len", 200)),
        dropout=float(model_cfg.get("dropout", 0.15)),
        p_drop=p_drop,
        concept_mode=concept_mode,
        gcn_layers=int(model_cfg.get("gcn_layers", 1)),
        gamma_vis=float(model_cfg.get("gamma_vis", 1.5)),
        delta_a=float(model_cfg.get("delta_a", 0.1)),
        use_solution=bool(model_cfg.get("use_solution", True)),
        use_visual=bool(model_cfg.get("use_visual", True)),
        use_exercise_attn=bool(model_cfg.get("use_exercise_attn", True)),
        use_lltm_r_residual=bool(model_cfg.get("use_lltm_r_residual", True)),
        post_diag_mode=str(model_cfg.get("post_diag_mode", "none")),
    )

    del static_item_bank
    gc.collect()

    total_params = sum(p.numel() for p in model.parameters())
    logger.info(f"ACD-MMKTv3.2 built. Total model parameters: {total_params:,}")

    # 4. Two-stage training & evaluation (zero offline 2PL-IRT dependency)
    trainer = ACDMMKTv3_2Trainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        d_q=d_q,
        test_loader=test_loader,
        n_q=n_q,
        mu_concept_prior=mu_concept_prior,
        stage1_lr=stage1_lr,
        stage2_lr=stage2_lr,
        weight_decay=float(train_cfg.get("weight_decay", 1e-4)),
        max_grad_norm=float(train_cfg.get("max_grad_norm", 1.0)),
        stage1_patience=int(train_cfg.get("stage1_patience", 10)),
        stage2_patience=int(train_cfg.get("stage2_patience", 7)),
        device=device_arg,
        precision=precision,
        grad_accum_steps=grad_accum_steps,
        save_dir=save_dir,
        val_fold=val_fold,
        model_cfg=model_cfg,
        stage1_warmup_epochs=int(train_cfg.get("stage1_warmup_epochs", 2)),
        stage2_warmup_epochs=int(train_cfg.get("stage2_warmup_epochs", 1)),
        stage1_eta_min=float(train_cfg.get("stage1_eta_min", 1e-5)),
        stage2_eta_min=float(train_cfg.get("stage2_eta_min", 1e-5)),
        beta_d_stage1=beta_d_stage1,
        lambda_sparse=lambda_sparse,
        lambda_epsilon=lambda_epsilon,
        kappa=float(train_cfg.get("kappa", 10.0)),
        stage2_freeze_sub1=stage2_freeze_sub1,
        logger=logger,
    )

    train_results = trainer.train(stage1_epochs=stage1_epochs, stage2_epochs=stage2_epochs)

    stage1_ckpt_path = os.path.join(save_dir, "best_stage1_model.pt")
    if test_loader is not None and os.path.exists(stage1_ckpt_path):
        ckpt1 = torch.load(stage1_ckpt_path, map_location=trainer.device, weights_only=False)
        trainer.model.load_state_dict(ckpt1["model_state_dict"])
        _dump_test_predictions(
            trainer.model,
            test_loader,
            trainer.mu_concept_prior,
            trainer.device,
            save_dir,
            pred_filename="stage1_test_predictions.npy",
            save_targets=False,
        )

    best_ckpt_path = os.path.join(save_dir, "best_model.pt")
    if test_loader is not None and os.path.exists(best_ckpt_path):
        ckpt2 = torch.load(best_ckpt_path, map_location=trainer.device, weights_only=False)
        trainer.model.load_state_dict(ckpt2["model_state_dict"])
        _dump_test_predictions(
            trainer.model,
            test_loader,
            trainer.mu_concept_prior,
            trainer.device,
            save_dir,
            pred_filename="test_predictions.npy",
            save_targets=True,
        )

    summary_path = os.path.join(save_dir, "train_summary.json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(train_results, f, indent=2)
    logger.info(f"Saved training summary to {summary_path}")


if __name__ == "__main__":
    main()
