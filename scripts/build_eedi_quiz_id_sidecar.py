"""
Lightweight Eedi Quiz-ID Sidecar Extractor for Exp 2.2 (Split Batch Signal).

Extracts `quiz_id_seq` ([N_seq, 200] int64, padded with -1) directly from raw Eedi
Task 3 & 4 CSVs and existing fold splits, verifying 100% row-by-row alignment
against existing `sequences_fold_{0..4}.pt` and `sequences_test*.pt` without
modifying any original `.pt` files.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
import yaml

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

MAX_SEQ_LEN = 200
TEST_STRIDE = 100


def _build_quiz_windows_for_df(df: pd.DataFrame) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Reconstruct deterministic strided windows matching EediTask34Preprocessor._build_split_sequences
    and extract aligned (uid_seq, context_start, q_seq, quiz_id_seq).
    """
    df_sorted = df.sort_values(["UserId", "DateAnswered_sec", "QuizId", "AnswerId"]).reset_index(drop=True)
    out_uid: List[int] = []
    out_ctx: List[int] = []
    out_q: List[torch.Tensor] = []
    out_quiz: List[torch.Tensor] = []

    for uid, u_df in df_sorted.groupby("UserId", sort=True):
        T = len(u_df)
        q_arr = u_df["QuestionId"].to_numpy(dtype=np.int64, copy=True)
        quiz_arr = u_df["QuizId"].to_numpy(dtype=np.int64, copy=True)

        windows: List[Tuple[int, int]] = []
        windows.append((0, min(MAX_SEQ_LEN, T)))
        cur_eval_start = MAX_SEQ_LEN
        while cur_eval_start < T:
            cur_end = min(cur_eval_start + TEST_STRIDE, T)
            ctx_start = max(0, cur_end - MAX_SEQ_LEN)
            windows.append((ctx_start, cur_end))
            cur_eval_start = cur_end

        for ctx_s, g_end in windows:
            s_len = g_end - ctx_s
            q_buf = torch.zeros(MAX_SEQ_LEN, dtype=torch.int64)
            quiz_buf = torch.full((MAX_SEQ_LEN,), -1, dtype=torch.int64)
            q_buf[:s_len] = torch.from_numpy(q_arr[ctx_s:g_end])
            quiz_buf[:s_len] = torch.from_numpy(quiz_arr[ctx_s:g_end])
            out_uid.append(int(uid))
            out_ctx.append(int(ctx_s))
            out_q.append(q_buf)
            out_quiz.append(quiz_buf)

    return (
        torch.tensor(out_uid, dtype=torch.int64),
        torch.tensor(out_ctx, dtype=torch.int64),
        torch.stack(out_q, dim=0),
        torch.stack(out_quiz, dim=0),
    )


def _verify_and_save(
    target_seq_path: Path,
    sidecar_path: Path,
    uid_seq: torch.Tensor,
    ctx_start: torch.Tensor,
    q_seq: torch.Tensor,
    quiz_id_seq: torch.Tensor,
) -> None:
    """Assert 100% alignment against existing Tier-2 sequence file and persist sidecar."""
    if not target_seq_path.exists():
        raise FileNotFoundError(f"Processed sequence file not found: {target_seq_path}")
    ref = torch.load(target_seq_path, map_location="cpu", weights_only=False)
    if not torch.equal(ref["uid_seq"], uid_seq):
        raise AssertionError(f"uid_seq mismatch for {target_seq_path}")
    if "context_start" in ref and not torch.equal(ref["context_start"], ctx_start):
        raise AssertionError(f"context_start mismatch for {target_seq_path}")
    if not torch.equal(ref["q_seq"], q_seq):
        raise AssertionError(f"q_seq mismatch for {target_seq_path}")
    # Verify padding positions match ~seq_mask strictly
    seq_mask = ref["seq_mask"].bool()
    if not bool((quiz_id_seq[seq_mask] >= 0).all().item()):
        raise AssertionError(f"Found negative quiz_id inside active seq_mask for {target_seq_path}")
    if bool((quiz_id_seq[~seq_mask] != -1).any().item()):
        raise AssertionError(f"Found non -1 quiz_id in padding positions for {target_seq_path}")

    torch.save({"quiz_id_seq": quiz_id_seq}, sidecar_path)
    print(f"[OK] Saved verified sidecar {sidecar_path} (shape={tuple(quiz_id_seq.shape)})", flush=True)


def build_sidecars(config_path: str = "configs/dataset/eedi_task34.yaml", force: bool = False) -> None:
    """Build quiz_id_sidecar_*.pt files for all 5 folds and 3 test splits of Eedi."""
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    raw_dir = Path(cfg["raw_data_dir"])
    out_dir = Path(cfg["data_dir"])
    splits_dir = Path(cfg["splits_dir"])

    expected_files = [
        *[out_dir / f"quiz_id_sidecar_fold_{i}.pt" for i in range(5)],
        out_dir / "quiz_id_sidecar_test_public.pt",
        out_dir / "quiz_id_sidecar_test_private.pt",
        out_dir / "quiz_id_sidecar_test.pt",
    ]
    if not force and all(p.exists() for p in expected_files):
        print("[SKIP] All Eedi quiz_id_sidecar_*.pt files already exist.", flush=True)
        return

    print(f"Loading raw Eedi CSVs from {raw_dir}...", flush=True)
    train_df = pd.read_csv(raw_dir / "train_data" / "train_task_3_4.csv")
    pub_df = pd.read_csv(raw_dir / "test_data" / "test_public_task_4_more_splits.csv")
    priv_df = pd.read_csv(raw_dir / "test_data" / "test_private_task_4_more_splits.csv")
    ans_meta = pd.read_csv(raw_dir / "metadata" / "answer_metadata_task_3_4.csv")

    ans_meta["DateAnswered_sec"] = pd.to_datetime(ans_meta["DateAnswered"]).astype("datetime64[s]").astype("int64")
    ans_cols = ans_meta[["AnswerId", "DateAnswered_sec", "QuizId"]]

    train_m = train_df.merge(ans_cols, on="AnswerId", how="left", validate="one_to_one")
    pub_m = pub_df.merge(ans_cols, on="AnswerId", how="left", validate="one_to_one")
    priv_m = priv_df.merge(ans_cols, on="AnswerId", how="left", validate="one_to_one")

    split_path = splits_dir / "train_val_folds.json"
    if not split_path.exists():
        raise FileNotFoundError(f"Split file not found: {split_path}")
    with open(split_path, "r", encoding="utf-8") as f:
        split_dict: Dict[str, List[int]] = json.load(f)

    for f_idx in range(5):
        uids = set(int(u) for u in split_dict[f"fold_{f_idx}"])
        sub_df = train_m[train_m["UserId"].isin(uids)]
        u, cs, q, qz = _build_quiz_windows_for_df(sub_df)
        _verify_and_save(
            out_dir / f"sequences_fold_{f_idx}.pt",
            out_dir / f"quiz_id_sidecar_fold_{f_idx}.pt",
            u, cs, q, qz,
        )

    for tag, df_split, seq_name in [
        ("test_public", pub_m, "sequences_test_public.pt"),
        ("test_private", priv_m, "sequences_test_private.pt"),
        ("test", pd.concat([pub_m, priv_m], ignore_index=True), "sequences_test.pt"),
    ]:
        u, cs, q, qz = _build_quiz_windows_for_df(df_split)
        _verify_and_save(
            out_dir / seq_name,
            out_dir / f"quiz_id_sidecar_{tag}.pt",
            u, cs, q, qz,
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build Eedi quiz_id_sidecar_*.pt files.")
    parser.add_argument("--config", type=str, default="configs/dataset/eedi_task34.yaml", help="Eedi dataset YAML config.")
    parser.add_argument("--force", action="store_true", help="Overwrite existing sidecar files.")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    build_sidecars(config_path=args.config, force=args.force)
