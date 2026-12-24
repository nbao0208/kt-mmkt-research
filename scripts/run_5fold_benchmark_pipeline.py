"""
Master 5-Fold Cross-Validation Benchmark Pipeline across 5 Datasets x 9 Models.

Orchestrates end-to-end training, strict pyKT-aligned evaluation, and unified
statistical synthesis for:
  - Proposed Model (without epsilon_q):
      acd_mmkt_v3_2_no_eps (Stage 1 only, use_lltm_r_residual=False, lambda_epsilon=0.0)
      - Multimodal (use_multimodal=True) on XES3G5M and Eedi
      - Non-multimodal (use_multimodal=False) on ASSISTments 2009, 2012, 2017Chall
  - 8 Official pyKT Baselines (instantiated natively from pykt.models):
      dkt, dkvmn, sakt, deep_irt, akt, simplekt, qikt, saint

Usage:
    # Preview exact plan and fold completion status
    conda run -n kt-research-env python scripts/run_5fold_benchmark_pipeline.py --datasets all --models all --dry-run

    # Run all 9 models on ASSISTments 2009 with Colab T4 profile and Drive sync
    conda run -n kt-research-env python scripts/run_5fold_benchmark_pipeline.py \
        --datasets assist2009 --models all --profile colab_t4 --drive-backup-dir /content/drive/MyDrive/...

    # Synthesize consolidated reports from existing checkpoints/summaries
    conda run -n kt-research-env python scripts/run_5fold_benchmark_pipeline.py --synthesize-only
"""

import argparse
import csv
import json
import os
import shutil
import subprocess
import sys
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

# Ensure project root is importable when invoked from any working directory
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.data.assistments_preprocessor import is_assistments_preprocessed
from src.data.dataset_router import resolve_split_tag
from src.evaluation.pykt_evaluator import PyKTEvaluator
from src.models.baselines.pykt_models import SUPPORTED_PYKT_MODELS
from src.utils.logger import get_logger

ALL_DATASETS: Tuple[str, ...] = (
    "xes3g5m",
    "eedi",
    "foundational_assist",
    "assist2009",
    "assist2012",
    "assist2017",
)

PROPOSED_MODEL = "acd_mmkt_v3_2_no_eps"
ALL_MODELS: Tuple[str, ...] = (PROPOSED_MODEL,) + tuple(SUPPORTED_PYKT_MODELS)

DATASET_DISPLAY_NAMES: Dict[str, str] = {
    "xes3g5m": "XES3G5M",
    "eedi": "Eedi (Task 3&4)",
    "foundational_assist": "FoundationalASSIST",
    "assist2009": "ASSISTments 2009",
    "assist2012": "ASSISTments 2012",
    "assist2017": "ASSISTments 2017Chall",
}

DATASET_PYKT_CFG_MAP: Dict[str, str] = {
    "xes3g5m": "configs/dataset/xes3g5m_pykt.yaml",
    "eedi": "configs/dataset/eedi_pykt.yaml",
    "foundational_assist": "configs/dataset/foundational_assist_pykt.yaml",
    "assist2009": "configs/dataset/assist2009_pykt.yaml",
    "assist2012": "configs/dataset/assist2012_pykt.yaml",
    "assist2017": "configs/dataset/assist2017_pykt.yaml",
}


def expand_dataset_selection(selections: List[str]) -> List[str]:
    """Expand 'all' shortcut while preserving canonical benchmark order and uniqueness."""
    if not selections or "all" in selections:
        return list(ALL_DATASETS)
    selected_set = set(selections)
    return [ds for ds in ALL_DATASETS if ds in selected_set]


def expand_model_selection(selections: List[str]) -> List[str]:
    """Expand 'all' or 'pykt' shortcuts while preserving canonical model order."""
    if not selections or "all" in selections:
        return list(ALL_MODELS)
    expanded = set()
    for item in selections:
        if item == "pykt":
            expanded.update(SUPPORTED_PYKT_MODELS)
        else:
            expanded.add(item)
    return [m for m in ALL_MODELS if m in expanded]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Unified 5-Fold Benchmark Orchestrator (ACD-MMKTv3.2 w/o epsilon_q + 8 pyKT Baselines across 5 Datasets)."
    )
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=["all"],
        choices=["all"] + list(ALL_DATASETS),
        help="Target datasets or 'all'.",
    )
    parser.add_argument(
        "--models",
        nargs="+",
        default=["all"],
        choices=["all", "pykt"] + list(ALL_MODELS),
        help="Target models ('all', 'pykt', 'acd_mmkt_v3_2_no_eps', or specific pyKT model names).",
    )
    parser.add_argument(
        "--folds",
        type=int,
        nargs="+",
        default=[0, 1, 2, 3, 4],
        help="Fold indices to train/evaluate (default: 0 1 2 3 4).",
    )
    parser.add_argument(
        "--test-split",
        type=str,
        default="unified",
        choices=["unified", "public", "private"],
        help="Eedi test split selector (ignored for other datasets).",
    )
    parser.add_argument(
        "--profile",
        type=str,
        default=None,
        choices=[
            "m1_pro",
            "dual_gpu_5060ti",
            "dual_gpu_3060",
            "kaggle_t4",
            "colab_t4",
            "colab_l4",
            "colab_a100",
        ],
        help="Optional hardware profile forwarded to ACD-MMKTv3.2 runner.",
    )
    parser.add_argument("--device", type=str, default="auto", help="Execution device ('auto', 'cuda', 'mps', 'cpu').")
    parser.add_argument("--acd-epochs", type=int, default=None, help="Override Stage-1 max epochs for ACD-MMKTv3.2.")
    parser.add_argument("--pykt-epochs", type=int, default=None, help="Override max epochs for pyKT baselines.")
    parser.add_argument("--acd-batch-size", type=int, default=None, help="Override batch size for ACD-MMKTv3.2.")
    parser.add_argument("--pykt-batch-size", type=int, default=None, help="Override batch size for pyKT baselines.")
    parser.add_argument("--seed", type=int, default=None, help="Optional random seed override.")
    parser.add_argument("--dry-run", action="store_true", help="Print resolved execution plan and completion status without running.")
    parser.add_argument("--force", action="store_true", help="Force retraining and recomputation even when checkpoints exist.")
    parser.add_argument("--skip-prepare-assist", action="store_true", help="Do not auto-run ASSISTments preprocessor if missing.")
    parser.add_argument("--drive-backup-dir", type=str, default=None, help="Optional Google Drive root for incremental backup.")
    parser.add_argument("--synthesize-only", action="store_true", help="Skip execution and synthesize consolidated comparison tables.")
    parser.add_argument("--report-dir", type=str, default="outputs/reports/benchmark_5fold", help="Output directory for master reports.")
    return parser.parse_args()


def check_dataset_ready(dataset_key: str) -> Tuple[bool, str]:
    """Verify whether preprocessed artifacts required for training exist on disk."""
    if dataset_key == "xes3g5m":
        acd_reqs = (
            "data/processed/XES3G5M/acd_v3_aux_metadata.pt",
            "data/processed/XES3G5M/static_item_bank.pt",
            "data/processed/XES3G5M/sequences_fold_0.pt",
        )
        acd_ok = all(os.path.exists(p) for p in acd_reqs)
        pykt_req = "data/raw/XES3G5M/kc_level/train_valid_sequences.csv"
        pykt_ok = os.path.exists(pykt_req)
        return acd_ok and pykt_ok, f"acd_v3={acd_ok}, pykt={pykt_ok}"
    if dataset_key == "eedi":
        acd_reqs = (
            "data/processed/Eedi/acd_v3_aux_metadata.pt",
            "data/processed/Eedi/static_item_bank.pt",
            "data/processed/Eedi/sequences_fold_0.pt",
        )
        acd_ok = all(os.path.exists(p) for p in acd_reqs)
        pykt_req = "data/processed/Eedi/pykt_kc_level/train_valid_sequences.csv"
        pykt_ok = os.path.exists(pykt_req)
        return acd_ok and pykt_ok, f"acd_v3={acd_ok}, pykt={pykt_ok}"
    if dataset_key == "foundational_assist":
        acd_reqs = (
            "data/processed/FoundationalASSIST/static_item_bank.pt",
            "data/processed/FoundationalASSIST/acd_v3_aux_metadata.pt",
            "data/processed/FoundationalASSIST/sequences_fold_0.pt",
            "data/processed/FoundationalASSIST/sequences_test.pt",
        )
        acd_ok = all(os.path.exists(p) for p in acd_reqs)
        pykt_req = "data/processed/FoundationalASSIST/pykt/train_valid_sequences.csv"
        pykt_ok = os.path.exists(pykt_req)
        return acd_ok and pykt_ok, f"acd_v3={acd_ok}, pykt={pykt_ok}"
    if dataset_key in {"assist2009", "assist2012", "assist2017"}:
        out_root = os.path.join("data", "processed", dataset_key)
        ok = is_assistments_preprocessed(out_root)
        return ok, f"preprocessed={ok} ({out_root})"
    return False, "unknown dataset"


def inspect_completed_folds(dataset_key: str, model_name: str, folds: List[int], split_tag: str) -> List[int]:
    """Return subset of requested folds that already have checkpoint + fold metrics or predictions."""
    completed: List[int] = []
    for f in folds:
        if model_name == PROPOSED_MODEL:
            ckpt_dir = os.path.join("outputs", "checkpoints", PROPOSED_MODEL, dataset_key, f"{PROPOSED_MODEL}_fold{f}")
            ckpt_ok = os.path.exists(os.path.join(ckpt_dir, "best_model.pt"))
            metrics_ok = os.path.exists(os.path.join(ckpt_dir, f"fold_metrics{split_tag}.json"))
            preds_ok = os.path.exists(os.path.join(ckpt_dir, f"test_predictions{split_tag}.npy"))
        else:
            ckpt_dir = os.path.join("outputs", "checkpoints", "pykt_baselines", dataset_key, model_name, f"{model_name}_fold{f}")
            ckpt_ok = os.path.exists(os.path.join(ckpt_dir, "best_model.pt"))
            metrics_ok = os.path.exists(os.path.join(ckpt_dir, f"fold_metrics{split_tag}.json"))
            preds_ok = os.path.exists(os.path.join(ckpt_dir, f"test_preds{split_tag}.npy"))
        if ckpt_ok and (metrics_ok or preds_ok):
            completed.append(f)
    return completed


def _run_subprocess(cmd: List[str], logger: Any) -> int:
    """Execute a subprocess with unbuffered Python output so logs stream live."""
    run_cmd = list(cmd)
    if run_cmd and run_cmd[0] == sys.executable and (len(run_cmd) < 2 or run_cmd[1] != "-u"):
        run_cmd.insert(1, "-u")
    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    logger.info(f"[EXEC] {' '.join(run_cmd)}")
    sys.stdout.flush()
    sys.stderr.flush()
    proc = subprocess.run(run_cmd, env=env)
    return int(proc.returncode)


def ensure_assistments_ready(dataset_key: str, python_bin: str, args: argparse.Namespace, logger: Any) -> None:
    """Trigger ASSISTments preprocessing automatically if preprocessed splits are missing."""
    if dataset_key not in {"assist2009", "assist2012", "assist2017"}:
        return
    ready, detail = check_dataset_ready(dataset_key)
    if ready:
        logger.info(f"[{dataset_key}] Preprocessed data already available ({detail}).")
        return
    if args.skip_prepare_assist:
        raise FileNotFoundError(
            f"[{dataset_key}] Preprocessed data missing ({detail}) and --skip-prepare-assist is set."
        )
    cmd = [python_bin, "scripts/prepare_assistments_datasets.py", "--datasets", dataset_key]
    rc = _run_subprocess(cmd, logger)
    if rc != 0:
        raise RuntimeError(f"ASSISTments preprocessing failed for {dataset_key} with exit code {rc}")


def build_acd_command(dataset_key: str, python_bin: str, args: argparse.Namespace) -> List[str]:
    """Build subprocess CLI command for ACD-MMKTv3.2 (without epsilon_q)."""
    cmd = [
        python_bin,
        "scripts/run_5fold_acd_mmkt_v3_2_no_eps.py",
        "--dataset",
        dataset_key,
        "--test-split",
        args.test_split,
        "--device",
        args.device,
        "--folds",
    ] + [str(f) for f in args.folds]
    if args.profile:
        cmd.extend(["--profile", args.profile])
    if args.acd_epochs is not None:
        cmd.extend(["--stage1-epochs", str(args.acd_epochs)])
    if args.acd_batch_size is not None:
        cmd.extend(["--batch-size", str(args.acd_batch_size)])
    if args.seed is not None:
        cmd.extend(["--seed", str(args.seed)])
    if args.force:
        cmd.append("--force")
    if args.drive_backup_dir:
        cmd.extend(["--drive-backup-dir", args.drive_backup_dir])
    return cmd


def build_pykt_train_command(
    dataset_key: str,
    model_name: str,
    fold: int,
    python_bin: str,
    args: argparse.Namespace,
) -> List[str]:
    """Build subprocess CLI command to train one pyKT baseline fold."""
    cmd = [
        python_bin,
        "scripts/train_pykt_baselines.py",
        "--dataset",
        dataset_key,
        "--dataset_config",
        DATASET_PYKT_CFG_MAP[dataset_key],
        "--model",
        model_name,
        "--fold",
        str(fold),
        "--device",
        args.device,
    ]
    if dataset_key == "eedi" and os.path.exists("configs/train_pykt_eedi.yaml"):
        cmd.extend(["--train_config", "configs/train_pykt_eedi.yaml"])
    else:
        cmd.extend(["--train_config", "configs/train_pykt.yaml"])
    if args.pykt_epochs is not None:
        cmd.extend(["--epochs", str(args.pykt_epochs)])
    if args.pykt_batch_size is not None:
        cmd.extend(["--batch_size", str(args.pykt_batch_size)])
    if args.seed is not None:
        cmd.extend(["--seed", str(args.seed)])
    if args.force:
        cmd.append("--force")
    if args.drive_backup_dir:
        cmd.extend(["--drive-backup-dir", args.drive_backup_dir])
    return cmd


def build_pykt_eval_command(dataset_key: str, python_bin: str, args: argparse.Namespace) -> List[str]:
    """Build subprocess CLI command to evaluate all available pyKT checkpoints for a dataset."""
    cmd = [
        python_bin,
        "scripts/evaluate_pykt_baselines.py",
        "--dataset",
        dataset_key,
        "--dataset_config",
        DATASET_PYKT_CFG_MAP[dataset_key],
        "--model",
        "all",
        "--test_split",
        args.test_split,
        "--device",
        args.device,
    ]
    if dataset_key == "eedi" and os.path.exists("configs/train_pykt_eedi.yaml"):
        cmd.extend(["--train_config", "configs/train_pykt_eedi.yaml"])
    else:
        cmd.extend(["--train_config", "configs/train_pykt.yaml"])
    if args.force:
        cmd.append("--recompute")
    else:
        cmd.append("--reuse_preds")
    if args.drive_backup_dir:
        cmd.extend(["--drive-backup-dir", args.drive_backup_dir])
    return cmd


def _load_acd_result(dataset_key: str, split_tag: str) -> Optional[Dict[str, Any]]:
    """Load ACD-MMKTv3.2 (no epsilon_q) 5-fold summary JSON or reconstruct from fold_metrics JSONs."""
    summary_path = os.path.join(
        "outputs",
        "reports",
        PROPOSED_MODEL,
        dataset_key,
        f"{PROPOSED_MODEL}_5fold_summary{split_tag}.json",
    )
    if os.path.exists(summary_path):
        with open(summary_path, "r", encoding="utf-8") as f:
            raw = json.load(f)
        em = raw.get("ensemble_metrics", {}) or {}
        return {
            "model_name": PROPOSED_MODEL,
            "source": "ACD-MMKTv3.2 (no eps)",
            "num_parameters": int(raw.get("num_parameters", 0)),
            "num_folds": int(raw.get("num_folds", len(raw.get("fold_aucs", [])))),
            "fold_aucs": [float(x) for x in raw.get("fold_aucs", [])],
            "fold_accs": [float(x) for x in raw.get("fold_accs", [])],
            "mean_auc": float(raw.get("mean_auc", 0.0)),
            "std_auc": float(raw.get("std_auc", 0.0)),
            "mean_acc": float(raw.get("mean_acc", 0.0)),
            "std_acc": float(raw.get("std_acc", 0.0)),
            "ensemble_auc": float(em["auc"]) if "auc" in em else None,
            "ensemble_acc": float(em["acc"]) if "acc" in em else None,
            "rmse": float(em.get("rmse", raw.get("mean_rmse", 0.0))),
            "brier": float(em.get("brier", raw.get("mean_brier", 0.0))),
            "ece": float(em.get("ece", raw.get("mean_ece", 0.0))),
            "student_macro_auc": float(em.get("student_macro_auc", raw.get("mean_macro_auc", 0.0))),
        }

    # Fallback: scan individual fold_metrics files if summary wasn't synthesized yet
    fold_aucs, fold_accs, rmses, briers, eces, macro_aucs = [], [], [], [], [], []
    n_params = 0
    for fold in range(5):
        fm_path = os.path.join(
            "outputs",
            "checkpoints",
            PROPOSED_MODEL,
            dataset_key,
            f"{PROPOSED_MODEL}_fold{fold}",
            f"fold_metrics{split_tag}.json",
        )
        if os.path.exists(fm_path):
            with open(fm_path, "r", encoding="utf-8") as f:
                fm = json.load(f)
            tm = fm.get("test_metrics", {})
            if "auc" in tm:
                fold_aucs.append(float(tm["auc"]))
                fold_accs.append(float(tm.get("acc", 0.0)))
                rmses.append(float(tm.get("rmse", 0.0)))
                briers.append(float(tm.get("brier", 0.0)))
                eces.append(float(tm.get("ece", 0.0)))
                macro_aucs.append(float(tm.get("student_macro_auc", 0.0)))
                n_params = int(fm.get("num_parameters", n_params))
    if not fold_aucs:
        return None
    return {
        "model_name": PROPOSED_MODEL,
        "source": "ACD-MMKTv3.2 (no eps)",
        "num_parameters": n_params,
        "num_folds": len(fold_aucs),
        "fold_aucs": fold_aucs,
        "fold_accs": fold_accs,
        "mean_auc": float(np.mean(fold_aucs)),
        "std_auc": float(np.std(fold_aucs)),
        "mean_acc": float(np.mean(fold_accs)),
        "std_acc": float(np.std(fold_accs)),
        "ensemble_auc": None,
        "ensemble_acc": None,
        "rmse": float(np.mean(rmses)) if rmses else None,
        "brier": float(np.mean(briers)) if briers else None,
        "ece": float(np.mean(eces)) if eces else None,
        "student_macro_auc": float(np.mean(macro_aucs)) if macro_aucs else None,
    }


def _load_pykt_results(dataset_key: str, split_tag: str) -> Dict[str, Dict[str, Any]]:
    """Load pyKT comprehensive evaluation JSON and merge any per-fold JSON fallbacks."""
    collected: Dict[str, Dict[str, Any]] = {}
    eval_json = os.path.join(
        "outputs",
        "reports",
        "pykt_baselines",
        dataset_key,
        f"pykt_baselines_comprehensive_evaluation{split_tag}.json",
    )
    if os.path.exists(eval_json):
        with open(eval_json, "r", encoding="utf-8") as f:
            raw_dict = json.load(f)
        for m_name, raw in raw_dict.items():
            if not raw:
                continue
            em = raw.get("ensemble_metrics", {}) or {}
            ext = em.get("overall_extended", {}) or {}
            ov = em.get("overall", {}) or {}
            collected[m_name] = {
                "model_name": m_name,
                "source": "pyKT (pykt.models)",
                "num_parameters": int(raw.get("num_parameters", 0)),
                "num_folds": int(raw.get("num_evaluated_folds", len(raw.get("fold_aucs", [])))),
                "fold_aucs": [float(x) for x in raw.get("fold_aucs", [])],
                "fold_accs": [float(x) for x in raw.get("fold_accs", [])],
                "mean_auc": float(raw.get("mean_test_auc", 0.0)),
                "std_auc": float(raw.get("std_test_auc", 0.0)),
                "mean_acc": float(raw.get("mean_test_acc", 0.0)),
                "std_acc": float(raw.get("std_test_acc", 0.0)),
                "ensemble_auc": float(ov["auc"]) if "auc" in ov else None,
                "ensemble_acc": float(ov["acc"]) if "acc" in ov else None,
                "rmse": float(ext["rmse"]) if "rmse" in ext else None,
                "brier": float(ext["brier"]) if "brier" in ext else None,
                "ece": float(ext["ece"]) if "ece" in ext else None,
                "student_macro_auc": float(ext["student_macro_auc"]) if "student_macro_auc" in ext else None,
            }

    # Merge any models present only via fold_metrics JSONs
    for m_name in SUPPORTED_PYKT_MODELS:
        if m_name in collected:
            continue
        fold_aucs, fold_accs, rmses, briers, eces, macro_aucs = [], [], [], [], [], []
        n_params = 0
        for fold in range(5):
            fm_path = os.path.join(
                "outputs",
                "checkpoints",
                "pykt_baselines",
                dataset_key,
                m_name,
                f"{m_name}_fold{fold}",
                f"fold_metrics{split_tag}.json",
            )
            if os.path.exists(fm_path):
                with open(fm_path, "r", encoding="utf-8") as f:
                    fm = json.load(f)
                ov = fm.get("overall", {})
                ext = fm.get("overall_extended", {})
                if "auc" in ov:
                    fold_aucs.append(float(ov["auc"]))
                    fold_accs.append(float(ov.get("acc", 0.0)))
                    if "rmse" in ext:
                        rmses.append(float(ext["rmse"]))
                    if "brier" in ext:
                        briers.append(float(ext["brier"]))
                    if "ece" in ext:
                        eces.append(float(ext["ece"]))
                    if "student_macro_auc" in ext:
                        macro_aucs.append(float(ext["student_macro_auc"]))
                    n_params = int(fm.get("num_parameters", n_params))
        if fold_aucs:
            collected[m_name] = {
                "model_name": m_name,
                "source": "pyKT (pykt.models)",
                "num_parameters": n_params,
                "num_folds": len(fold_aucs),
                "fold_aucs": fold_aucs,
                "fold_accs": fold_accs,
                "mean_auc": float(np.mean(fold_aucs)),
                "std_auc": float(np.std(fold_aucs)),
                "mean_acc": float(np.mean(fold_accs)),
                "std_acc": float(np.std(fold_accs)),
                "ensemble_auc": None,
                "ensemble_acc": None,
                "rmse": float(np.mean(rmses)) if rmses else None,
                "brier": float(np.mean(briers)) if briers else None,
                "ece": float(np.mean(eces)) if eces else None,
                "student_macro_auc": float(np.mean(macro_aucs)) if macro_aucs else None,
            }
    return collected


def synthesize_benchmark_reports(
    datasets: List[str],
    models: List[str],
    test_split: str,
    report_dir: str,
    drive_backup_dir: Optional[str],
    logger: Any,
) -> Dict[str, Any]:
    """Aggregate all available per-dataset results into Markdown, JSON, CSV, and LaTeX."""
    os.makedirs(report_dir, exist_ok=True)
    split_tag = resolve_split_tag("eedi", test_split) if "eedi" in datasets else ""

    master_data: Dict[str, Any] = {
        "test_split": test_split,
        "datasets": {},
        "statistical_significance": {},
    }

    csv_rows: List[Dict[str, Any]] = []
    for ds in datasets:
        ds_split_tag = resolve_split_tag(ds, test_split)
        ds_models: Dict[str, Any] = {}
        acd_res = _load_acd_result(ds, ds_split_tag)
        if acd_res and PROPOSED_MODEL in models:
            ds_models[PROPOSED_MODEL] = acd_res
        pykt_res = _load_pykt_results(ds, ds_split_tag)
        for m_name in SUPPORTED_PYKT_MODELS:
            if m_name in models and m_name in pykt_res:
                ds_models[m_name] = pykt_res[m_name]
        master_data["datasets"][ds] = ds_models

        # Paired statistical significance: ACD-MMKTv3.2 (no eps) vs each pyKT baseline
        sig_for_ds: Dict[str, Any] = {}
        prop_aucs = (ds_models.get(PROPOSED_MODEL) or {}).get("fold_aucs", [])
        if len(prop_aucs) == 5:
            for m_name in SUPPORTED_PYKT_MODELS:
                base_aucs = (ds_models.get(m_name) or {}).get("fold_aucs", [])
                if len(base_aucs) == 5:
                    sig_for_ds[m_name] = PyKTEvaluator.compute_paired_statistical_tests(base_aucs, prop_aucs)
        master_data["statistical_significance"][ds] = sig_for_ds

        for m_name in ALL_MODELS:
            if m_name not in ds_models:
                continue
            r = ds_models[m_name]
            csv_rows.append(
                {
                    "dataset": ds,
                    "model": m_name,
                    "source": r["source"],
                    "num_folds": r["num_folds"],
                    "num_parameters": r["num_parameters"],
                    "mean_auc": r["mean_auc"],
                    "std_auc": r["std_auc"],
                    "mean_acc": r["mean_acc"],
                    "std_acc": r["std_acc"],
                    "ensemble_auc": r["ensemble_auc"],
                    "ensemble_acc": r["ensemble_acc"],
                    "rmse": r["rmse"],
                    "brier": r["brier"],
                    "ece": r["ece"],
                    "student_macro_auc": r["student_macro_auc"],
                }
            )

    def _fmt(val: Optional[float], digits: int = 4) -> str:
        return "--" if val is None else f"{val:.{digits}f}"

    def _fmt_mean_std(mean_v: Optional[float], std_v: Optional[float]) -> str:
        if mean_v is None:
            return "--"
        if std_v is None:
            return f"{mean_v:.4f}"
        return f"{mean_v:.4f} ± {std_v:.4f}"

    # 1. Markdown summary
    md_lines = [
        "# 5-Fold Cross-Validation Benchmark: ACD-MMKTv3.2 (w/o $\\epsilon_q$) vs. 8 Official pyKT Baselines",
        "",
        "## 1. Cross-Dataset Global ROC-AUC Matrix (5-Fold Mean ± Std)",
        "",
        "| Model | Architecture Source | " + " | ".join(DATASET_DISPLAY_NAMES[d] for d in datasets) + " |",
        "| :--- | :--- | " + " | ".join(":---:" for _ in datasets) + " |",
    ]
    for m_name in models:
        label = "**ACD-MMKTv3.2 (no $\\epsilon_q$)**" if m_name == PROPOSED_MODEL else f"**{m_name.upper()}**"
        src = "Proposed (`stage2_epochs=0`)" if m_name == PROPOSED_MODEL else "Official `pykt.models`"
        cells = []
        for ds in datasets:
            entry = master_data["datasets"].get(ds, {}).get(m_name)
            cells.append(_fmt_mean_std(entry["mean_auc"], entry["std_auc"]) if entry else "--")
        md_lines.append(f"| {label} | {src} | " + " | ".join(cells) + " |")

    md_lines.extend(["", "---", "", "## 2. Per-Dataset Detailed Performance & Calibration"])
    for ds in datasets:
        ds_models = master_data["datasets"].get(ds, {})
        md_lines.extend(
            [
                "",
                f"### {DATASET_DISPLAY_NAMES[ds]} (`{ds}`)",
                "",
                "| Model | Folds | Params | Test AUC (Mean ± Std) | Test ACC (Mean ± Std) | Ens. AUC | Ens. ACC | RMSE | Brier | ECE | Macro-AUC |",
                "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
            ]
        )
        if not ds_models:
            md_lines.append("| *(No completed runs yet)* | -- | -- | -- | -- | -- | -- | -- | -- | -- | -- |")
            continue
        for m_name in models:
            r = ds_models.get(m_name)
            if not r:
                continue
            label = "ACD-MMKTv3.2 (no $\\epsilon_q$)" if m_name == PROPOSED_MODEL else m_name.upper()
            md_lines.append(
                f"| **{label}** | {r['num_folds']}/5 | {r['num_parameters']:,} | "
                f"{_fmt_mean_std(r['mean_auc'], r['std_auc'])} | "
                f"{_fmt_mean_std(r['mean_acc'], r['std_acc'])} | "
                f"{_fmt(r['ensemble_auc'])} | {_fmt(r['ensemble_acc'])} | "
                f"{_fmt(r['rmse'])} | {_fmt(r['brier'])} | {_fmt(r['ece'])} | "
                f"{_fmt(r['student_macro_auc'])} |"
            )

    md_lines.extend(
        [
            "",
            "---",
            "",
            "## 3. Paired Statistical Significance (ACD-MMKTv3.2 w/o $\\epsilon_q$ vs. pyKT Baselines)",
            "",
            "| Dataset | Baseline | $\\Delta$ Mean AUC | $t$-stat | $p$-value ($t$-test) | Wilcoxon stat | $p$-value (Wilcoxon) | Sig. ($p<0.05$) |",
            "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
    )
    sig_rows = 0
    for ds in datasets:
        sig_map = master_data["statistical_significance"].get(ds, {})
        for m_name in SUPPORTED_PYKT_MODELS:
            if m_name not in sig_map:
                continue
            s = sig_map[m_name]
            p_t = s["p_value_ttest"]
            sig_label = "**p < 0.001**" if p_t < 0.001 else ("**p < 0.05**" if p_t < 0.05 else "n.s.")
            md_lines.append(
                f"| {DATASET_DISPLAY_NAMES[ds]} | {m_name.upper()} | {s['mean_diff']:+.4f} | "
                f"{s['t_statistic']:.3f} | {p_t:.3e} | {s['wilcoxon_stat']:.1f} | {s['p_value_wilcoxon']:.3e} | {sig_label} |"
            )
            sig_rows += 1
    if sig_rows == 0:
        md_lines.append("| *(Pending 5-fold completion for paired tests)* | -- | -- | -- | -- | -- | -- | -- |")

    # Suffix handles eedi non-unified splits cleanly without losing multi-dataset naming
    file_suffix = f"_{test_split}" if test_split != "unified" and "eedi" in datasets else ""

    md_path = os.path.join(report_dir, f"benchmark_5fold_summary{file_suffix}.md")
    with open(md_path, "w", encoding="utf-8") as f:
        f.write("\n".join(md_lines) + "\n")

    json_path = os.path.join(report_dir, f"benchmark_5fold_summary{file_suffix}.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(master_data, f, indent=2)

    csv_path = os.path.join(report_dir, f"benchmark_5fold_table{file_suffix}.csv")
    fieldnames = [
        "dataset",
        "model",
        "source",
        "num_folds",
        "num_parameters",
        "mean_auc",
        "std_auc",
        "mean_acc",
        "std_acc",
        "ensemble_auc",
        "ensemble_acc",
        "rmse",
        "brier",
        "ece",
        "student_macro_auc",
    ]
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in csv_rows:
            writer.writerow(row)

    # 4. LaTeX table
    col_spec = "l" + "c" * len(datasets)
    tex_lines = [
        f"\\begin{{tabular}}{{{col_spec}}}",
        "\\toprule",
        "Model & " + " & ".join(DATASET_DISPLAY_NAMES[d] for d in datasets) + " \\\\",
        "\\midrule",
    ]
    for m_name in models:
        disp_m = "ACD-MMKTv3.2 (no $\\epsilon_q$)" if m_name == PROPOSED_MODEL else m_name.upper().replace("_", "\\_")
        cells = []
        for ds in datasets:
            entry = master_data["datasets"].get(ds, {}).get(m_name)
            if entry:
                cells.append(f"${entry['mean_auc']:.4f} \\pm {entry['std_auc']:.4f}$")
            else:
                cells.append("--")
        tex_lines.append(f"{disp_m} & " + " & ".join(cells) + " \\\\")
    tex_lines.extend(["\\bottomrule", "\\end{tabular}"])
    tex_path = os.path.join(report_dir, f"benchmark_5fold_table{file_suffix}.tex")
    with open(tex_path, "w", encoding="utf-8") as f:
        f.write("\n".join(tex_lines) + "\n")

    logger.info(f"Synthesized benchmark reports at: {md_path}, {json_path}, {csv_path}, {tex_path}")
    if drive_backup_dir:
        dst = os.path.join(drive_backup_dir, "reports", "benchmark_5fold")
        os.makedirs(dst, exist_ok=True)
        shutil.copytree(report_dir, dst, dirs_exist_ok=True)
        logger.info(f"Synced consolidated reports to Drive backup: {dst}")
    return master_data


def main() -> None:
    args = parse_args()
    datasets = expand_dataset_selection(args.datasets)
    models = expand_model_selection(args.models)
    python_bin = sys.executable

    os.makedirs("outputs/logs", exist_ok=True)
    logger = get_logger("Benchmark5Fold", log_file="outputs/logs/run_5fold_benchmark_pipeline.log")
    logger.info(f"Datasets ({len(datasets)}): {datasets}")
    logger.info(f"Models ({len(models)}): {models}")
    logger.info(f"Folds: {args.folds} | Test Split: {args.test_split} | Force: {args.force} | Dry-Run: {args.dry_run}")

    if args.dry_run:
        print("=" * 88)
        print("5-FOLD BENCHMARK DRY-RUN PLAN")
        print(f"Datasets: {datasets}")
        print(f"Models:   {models}")
        print(f"Folds:    {args.folds} | Profile: {args.profile or 'default'} | Device: {args.device}")
        print("-" * 88)
        for ds in datasets:
            ready, detail = check_dataset_ready(ds)
            split_tag = resolve_split_tag(ds, args.test_split)
            print(f"[Dataset: {ds}] ready={ready} ({detail})")
            if not ready and ds in {"assist2009", "assist2012", "assist2017"} and not args.skip_prepare_assist:
                print(f"  -> Plan Prep: {python_bin} scripts/prepare_assistments_datasets.py --datasets {ds}")
            for m_name in models:
                done_folds = inspect_completed_folds(ds, m_name, args.folds, split_tag)
                pending_folds = args.folds if args.force else [f for f in args.folds if f not in done_folds]
                status = f"done={done_folds}, pending={pending_folds}"
                if not pending_folds:
                    print(f"  - {m_name:<22} | {status} -> SKIP (complete)")
                elif m_name == PROPOSED_MODEL:
                    cmd = build_acd_command(ds, python_bin, args)
                    print(f"  - {m_name:<22} | {status} -> {' '.join(cmd)}")
                else:
                    print(
                        f"  - {m_name:<22} | {status} -> train folds {pending_folds} + evaluate_pykt_baselines.py"
                    )
        print("=" * 88)
        return

    if not args.synthesize_only:
        for ds in datasets:
            logger.info(f"================ DATASET: {ds.upper()} ================")
            ensure_assistments_ready(ds, python_bin, args, logger)
            split_tag = resolve_split_tag(ds, args.test_split)

            # 1. Proposed model: ACD-MMKTv3.2 without epsilon_q
            if PROPOSED_MODEL in models:
                done_folds = inspect_completed_folds(ds, PROPOSED_MODEL, args.folds, split_tag)
                summary_exists = os.path.exists(
                    os.path.join(
                        "outputs",
                        "reports",
                        PROPOSED_MODEL,
                        ds,
                        f"{PROPOSED_MODEL}_5fold_summary{split_tag}.json",
                    )
                )
                if not args.force and len(done_folds) == len(args.folds) and summary_exists:
                    logger.info(f"[{ds}] {PROPOSED_MODEL} already complete for folds {args.folds}; skipping.")
                else:
                    rc = _run_subprocess(build_acd_command(ds, python_bin, args), logger)
                    if rc != 0:
                        logger.error(f"[{ds}] {PROPOSED_MODEL} failed with exit code {rc}")
                        sys.exit(rc)

            # 2. Official pyKT baselines
            pykt_models = [m for m in models if m != PROPOSED_MODEL]
            if pykt_models:
                if ds == "xes3g5m":
                    missing_xes = [
                        p
                        for p in (
                            "data/raw/XES3G5M/kc_level/train_valid_sequences.csv",
                            "data/raw/XES3G5M/kc_level/test.csv",
                        )
                        if not os.path.exists(p)
                    ]
                    if missing_xes:
                        logger.error(
                            "[xes3g5m] Missing required pyKT CSV files: %s. "
                            "Upload `kc_level/train_valid_sequences.csv` (166 MB) and `kc_level/test.csv` (41 MB) "
                            "(plus optional `metadata/questions.json` and `question_level/train_valid_sequences_quelevel.csv`) "
                            "to Google Drive under `kt-mmkt-research/data/raw/XES3G5M/` and re-run Cell 5.",
                            missing_xes,
                        )
                        sys.exit(1)
                any_trained = False
                for m_name in pykt_models:
                    done_folds = inspect_completed_folds(ds, m_name, args.folds, split_tag)
                    pending = args.folds if args.force else [f for f in args.folds if f not in done_folds]
                    if not pending:
                        logger.info(f"[{ds}] {m_name} already has checkpoints/metrics for folds {args.folds}; skipping training.")
                        continue
                    for fold in pending:
                        cmd = build_pykt_train_command(ds, m_name, fold, python_bin, args)
                        rc = _run_subprocess(cmd, logger)
                        if rc != 0:
                            logger.error(f"[{ds}] {m_name} fold {fold} training failed with exit code {rc}")
                            sys.exit(rc)
                        any_trained = True

                # Evaluate/re-aggregate all available pyKT checkpoints on this dataset
                eval_json = os.path.join(
                    "outputs",
                    "reports",
                    "pykt_baselines",
                    ds,
                    f"pykt_baselines_comprehensive_evaluation{split_tag}.json",
                )
                need_eval = args.force or any_trained or not os.path.exists(eval_json)
                if not need_eval and os.path.exists(eval_json):
                    with open(eval_json, "r", encoding="utf-8") as ef:
                        existing_eval = json.load(ef)
                    if any(m_name not in existing_eval for m_name in pykt_models):
                        need_eval = True
                if need_eval:
                    rc = _run_subprocess(build_pykt_eval_command(ds, python_bin, args), logger)
                    if rc != 0:
                        logger.error(f"[{ds}] pyKT evaluation failed with exit code {rc}")
                        sys.exit(rc)

    synthesize_benchmark_reports(
        datasets=datasets,
        models=models,
        test_split=args.test_split,
        report_dir=args.report_dir,
        drive_backup_dir=args.drive_backup_dir,
        logger=logger,
    )


if __name__ == "__main__":
    main()
