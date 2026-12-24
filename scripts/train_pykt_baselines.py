"""
Training script for all 8 official pyKT baseline models
(DKT, DKVMN, SAKT, DeepIRT, AKT, simpleKT, QIKT, SAINT)
across all 5 datasets (XES3G5M, Eedi, ASSISTments 2009, 2012, 2017Chall).

Usage:
    conda run -n kt-research-env python scripts/train_pykt_baselines.py --dataset assist2009 --model akt --fold 0
    conda run -n kt-research-env python scripts/train_pykt_baselines.py --dataset xes3g5m --model qikt --fold -1
"""

import argparse
import json
import os
import shutil
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.data.dataset_router import resolve_dataset_key, resolve_dataset_paths
from src.data.pykt_dataset import ensure_quelevel_train_csv, get_pykt_dataloaders, infer_max_concepts
from src.models.baselines.pykt_models import SUPPORTED_PYKT_MODELS
from src.training.pykt_trainer import PyKTTrainer
from src.utils.config import load_yaml_config
from src.utils.logger import get_logger
from src.utils.seed import set_seed


DATASET_PYKT_CFG_MAP = {
    "xes3g5m": "configs/dataset/xes3g5m_pykt.yaml",
    "eedi": "configs/dataset/eedi_pykt.yaml",
    "foundational_assist": "configs/dataset/foundational_assist_pykt.yaml",
    "assist2009": "configs/dataset/assist2009_pykt.yaml",
    "assist2012": "configs/dataset/assist2012_pykt.yaml",
    "assist2017": "configs/dataset/assist2017_pykt.yaml",
}


def parse_args():
    parser = argparse.ArgumentParser(description="Train official pyKT baseline models.")
    parser.add_argument(
        "--dataset",
        type=str,
        default=None,
        choices=["xes3g5m", "eedi", "foundational_assist", "assist2009", "assist2012", "assist2017"],
        help="Target dataset shortcut.",
    )
    parser.add_argument(
        "--model",
        type=str,
        required=True,
        choices=list(SUPPORTED_PYKT_MODELS),
        help="Baseline model architecture identifier.",
    )
    parser.add_argument(
        "--fold",
        type=int,
        default=0,
        help="Fold index (0..4) or -1 to train all 5 folds sequentially.",
    )
    parser.add_argument("--model_config", type=str, default=None, help="Path to model YAML configuration file.")
    parser.add_argument("--train_config", type=str, default=None, help="Path to training YAML configuration file.")
    parser.add_argument("--dataset_config", type=str, default=None, help="Path to dataset YAML configuration file.")
    parser.add_argument("--save_dir", type=str, default=None, help="Optional override for checkpoint base directory.")
    parser.add_argument("--epochs", type=int, default=None, help="Override maximum number of epochs.")
    parser.add_argument("--batch_size", type=int, default=None, help="Override training batch size.")
    parser.add_argument("--lr", type=float, default=None, help="Override learning rate.")
    parser.add_argument("--patience", type=int, default=None, help="Override early stopping patience.")
    parser.add_argument("--device", type=str, default="auto", help="Execution device ('auto', 'cuda', 'mps', 'cpu').")
    parser.add_argument("--seed", type=int, default=None, help="Random seed for reproducibility.")
    parser.add_argument("--force", action="store_true", help="Retrain even if best_model.pt and history exist.")
    parser.add_argument("--drive-backup-dir", type=str, default=None, help="Optional Google Drive backup root.")
    return parser.parse_args()


def resolve_pykt_dataset_dims(dataset_key: str, dataset_cfg: dict) -> dict:
    """Resolve num_c, num_q, and max_concepts dynamically from config or keyid2idx/data_config."""
    raw_data_dir = dataset_cfg.get("raw_data_dir", "data/raw/XES3G5M/kc_level")
    num_c = dataset_cfg.get("num_c", dataset_cfg.get("num_leaf_kcs"))
    num_q = dataset_cfg.get("num_questions", dataset_cfg.get("num_q"))
    max_concepts = dataset_cfg.get("max_concepts")

    keyid_path = os.path.join(raw_data_dir, "keyid2idx.json")
    if os.path.exists(keyid_path):
        with open(keyid_path, "r", encoding="utf-8") as f:
            k2i = json.load(f)
        if num_c is None and "concepts" in k2i and isinstance(k2i["concepts"], dict) and k2i["concepts"]:
            c_vals = [int(v) for v in k2i["concepts"].values()]
            num_c = max(len(k2i["concepts"]), max(c_vals) + 1)
        if num_q is None and "questions" in k2i and isinstance(k2i["questions"], dict) and k2i["questions"]:
            q_vals = [int(v) for v in k2i["questions"].values()]
            num_q = max(len(k2i["questions"]), max(q_vals) + 1)
        if max_concepts is None and "max_concepts" in k2i:
            max_concepts = int(k2i["max_concepts"])

    dcfg_path = os.path.join(raw_data_dir, "data_config.json")
    if os.path.exists(dcfg_path):
        with open(dcfg_path, "r", encoding="utf-8") as f:
            dcfg_json = json.load(f)
        if dataset_key in dcfg_json:
            entry = dcfg_json[dataset_key]
            if "num_c" in entry:
                num_c = max(int(num_c or 0), int(entry["num_c"]))
            if "num_q" in entry:
                num_q = max(int(num_q or 0), int(entry["num_q"]))
            if max_concepts is None and "max_concepts" in entry:
                max_concepts = int(entry["max_concepts"])

    if num_c is None:
        num_c = 865 if dataset_key == "xes3g5m" else 57
    if num_q is None:
        num_q = 7652 if dataset_key == "xes3g5m" else (948 if dataset_key == "eedi" else int(num_c))
    if max_concepts is None:
        if dataset_key == "xes3g5m":
            max_concepts = 6
        elif dataset_key == "eedi":
            max_concepts = 2
        else:
            max_concepts = 1

    return {
        "num_c": int(num_c),
        "num_q": int(num_q),
        "max_concepts": max(1, int(max_concepts)),
    }


def load_pykt_model_config(model_name: str, model_config_path: str | None) -> dict:
    """Load model hyperparameters from pykt_baselines_all.yaml or dedicated legacy YAML."""
    if model_config_path and os.path.exists(model_config_path):
        cfg = load_yaml_config(model_config_path)
        if "models" in cfg and model_name in cfg["models"]:
            return dict(cfg["models"][model_name])
        return dict(cfg)

    unified_path = "configs/model/pykt_baselines_all.yaml"
    if os.path.exists(unified_path):
        cfg = load_yaml_config(unified_path)
        if "models" in cfg and model_name in cfg["models"]:
            return dict(cfg["models"][model_name])

    legacy_path = f"configs/model/{model_name}.yaml"
    if os.path.exists(legacy_path):
        return load_yaml_config(legacy_path)

    return {}


def train_single_fold(
    model_name: str,
    dataset_key: str,
    fold: int,
    model_cfg: dict,
    train_cfg: dict,
    dataset_cfg: dict,
    device: torch.device,
    logger,
    force: bool = False,
    drive_backup_dir: str | None = None,
) -> dict:
    """Train a single fold of the specified pyKT baseline model with auto-resume."""
    base_save_dir = train_cfg.get("save_dir", f"outputs/checkpoints/pykt_baselines/{dataset_key}")
    if os.path.basename(os.path.normpath(base_save_dir)) == model_name:
        fold_dir = os.path.join(base_save_dir, f"{model_name}_fold{fold}")
    else:
        fold_dir = os.path.join(base_save_dir, model_name, f"{model_name}_fold{fold}")

    ckpt_path = os.path.join(fold_dir, "best_model.pt")
    history_file = os.path.join(fold_dir, "training_history.json")
    if not force and os.path.exists(ckpt_path) and os.path.exists(history_file):
        logger.info(f"[RESUME] Skipping {model_name.upper()} on {dataset_key} Fold {fold}: {ckpt_path} exists.")
        with open(history_file, "r", encoding="utf-8") as f:
            return json.load(f)

    logger.info(f"========== Initiating {model_name.upper()} Training ({dataset_key} Fold {fold}) ==========")
    raw_data_dir = dataset_cfg.get("raw_data_dir", "data/raw/XES3G5M/kc_level")
    train_valid_file = dataset_cfg.get("train_valid_file", "train_valid_sequences.csv")
    batch_size = int(train_cfg.get("batch_size", 256))
    num_workers = int(train_cfg.get("num_workers", 0))
    maxlen = int(dataset_cfg.get("max_seq_len", 200))

    quelevel_dir = None
    if model_name == "qikt":
        if dataset_key == "xes3g5m":
            quelevel_dir = os.path.join(dataset_cfg.get("raw_root_dir", "data/raw/XES3G5M"), "question_level")
        else:
            quelevel_dir = raw_data_dir
        que_csv = ensure_quelevel_train_csv(
            raw_data_dir=raw_data_dir,
            train_valid_file=train_valid_file,
            quelevel_dir=quelevel_dir,
            maxlen=maxlen,
        )
        model_cfg["max_concepts"] = max(
            int(model_cfg.get("max_concepts", 1)),
            infer_max_concepts(que_csv),
        )

    train_loader, val_loader = get_pykt_dataloaders(
        raw_data_dir=raw_data_dir,
        train_valid_file=train_valid_file,
        fold=fold,
        batch_size=batch_size,
        num_workers=num_workers,
        model_name=model_name,
        num_c=int(model_cfg["num_c"]),
        max_concepts=int(model_cfg.get("max_concepts", 1)),
        quelevel_dir=quelevel_dir,
        maxlen=maxlen,
    )

    trainer = PyKTTrainer(
        model_name=model_name,
        model_config=model_cfg,
        train_config=train_cfg,
        fold=fold,
        device=device,
        logger=logger,
    )

    results = trainer.fit(train_loader, val_loader)

    with open(history_file, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    if drive_backup_dir:
        dst_dir = os.path.join(
            drive_backup_dir, "checkpoints", "pykt_baselines", dataset_key, model_name, f"{model_name}_fold{fold}"
        )
        os.makedirs(dst_dir, exist_ok=True)
        shutil.copytree(trainer.save_dir, dst_dir, dirs_exist_ok=True)

    logger.info(
        f"========== Completed {model_name.upper()} ({dataset_key} Fold {fold}) | "
        f"Best Val AUC: {results['best_val_auc']:.4f} =========="
    )
    return results


def main():
    args = parse_args()

    dataset_config_path = args.dataset_config or DATASET_PYKT_CFG_MAP.get(
        args.dataset or "xes3g5m", "configs/dataset/xes3g5m_pykt.yaml"
    )
    dataset_cfg = load_yaml_config(dataset_config_path) if os.path.exists(dataset_config_path) else {}
    dataset_key = resolve_dataset_key(dataset_cfg=dataset_cfg, dataset_arg=args.dataset)

    train_config_path = args.train_config or (
        "configs/train_pykt_eedi.yaml"
        if (dataset_key == "eedi" and os.path.exists("configs/train_pykt_eedi.yaml"))
        else "configs/train_pykt.yaml"
    )
    model_cfg = load_pykt_model_config(args.model, args.model_config)
    train_cfg = load_yaml_config(train_config_path) if os.path.exists(train_config_path) else {}

    paths = resolve_dataset_paths(
        dataset_key=dataset_key,
        dataset_cfg=dataset_cfg,
        train_cfg=train_cfg,
        checkpoint_dir=args.save_dir,
        model_family="pykt_baselines",
    )
    if args.save_dir is None:
        train_cfg["save_dir"] = f"outputs/checkpoints/pykt_baselines/{dataset_key}"
    else:
        train_cfg["save_dir"] = paths["checkpoint_dir"]

    dims = resolve_pykt_dataset_dims(dataset_key, dataset_cfg)
    model_cfg["num_c"] = dims["num_c"]
    model_cfg["num_q"] = dims["num_q"]
    model_cfg["max_concepts"] = dims["max_concepts"]
    if "max_seq_len" in dataset_cfg:
        model_cfg["seq_len"] = int(dataset_cfg["max_seq_len"])
    model_cfg["dataset_name"] = paths["display_name"]

    seed = int(args.seed) if args.seed is not None else int(train_cfg.get("seed", 42))
    set_seed(seed)

    log_dir = os.path.join(f"outputs/logs/pykt_baselines/{dataset_key}", args.model)
    os.makedirs(log_dir, exist_ok=True)
    log_file = os.path.join(log_dir, f"train_{args.model}.log")
    logger = get_logger(f"TrainPyKT_{args.model.upper()}_{dataset_key}", log_file=log_file)

    if args.device == "auto":
        if torch.cuda.is_available():
            device = torch.device("cuda")
        elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            device = torch.device("mps")
        else:
            device = torch.device("cpu")
    else:
        device = torch.device(args.device)

    if args.epochs is not None:
        train_cfg["num_epochs"] = args.epochs
    if args.batch_size is not None:
        train_cfg["batch_size"] = args.batch_size
    if args.lr is not None:
        train_cfg["lr"] = args.lr
    if args.patience is not None:
        train_cfg["patience"] = args.patience

    logger.info(
        f"Dataset: {paths['display_name']} (key={dataset_key}) | Model={args.model} | "
        f"num_c={model_cfg['num_c']}, num_q={model_cfg['num_q']}, max_concepts={model_cfg['max_concepts']} | "
        f"save_dir={train_cfg['save_dir']} | device={device}"
    )

    folds_to_train = [args.fold] if args.fold >= 0 else [0, 1, 2, 3, 4]
    all_results = []
    for f in folds_to_train:
        res = train_single_fold(
            model_name=args.model,
            dataset_key=dataset_key,
            fold=f,
            model_cfg=model_cfg,
            train_cfg=train_cfg,
            dataset_cfg=dataset_cfg,
            device=device,
            logger=logger,
            force=args.force,
            drive_backup_dir=args.drive_backup_dir,
        )
        all_results.append(res)

    if len(all_results) > 1:
        val_aucs = [r["best_val_auc"] for r in all_results]
        logger.info(
            f"5-Fold Training Complete for {args.model.upper()} on {paths['display_name']}: "
            f"Mean Val AUC={np.mean(val_aucs):.4f} +/- {np.std(val_aucs):.4f}"
        )


if __name__ == "__main__":
    main()
