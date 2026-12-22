"""
Official pyKT 5-Fold Preprocessing and Split-Aligned ACD-MMKTv3.2 Adapter for
ASSISTments Benchmarks (assist2009, assist2012, assist2017).

Two-Stage Deterministic Pipeline:
  Stage A (pyKT Native):
    1. Executes pykt.preprocess.{assist2009,assist2012,assist2017}_preprocess.read_data_from_csv
       on the raw CSV file to generate `data.txt`.
    2. Executes pykt.preprocess.split_datasets.main(..., min_seq_len=3, maxlen=200, kfold=5)
       to produce the official 80% 5-fold train/valid split + 20% independent student test split
       under `data/processed/<dataset>/pykt/`.
    3. Converts `train_valid.csv` and `test.csv` into question-level (`quelevel`) CSVs
       (`train_valid_sequences_quelevel.csv`, `test_quelevel.csv`) for native `pykt.models.qikt.QIKT`
       while preserving 100% identical student splits, folds, and item/concept IDs.

  Stage B (ACD-MMKTv3.2 Non-Multimodal Adapter):
    1. Reads `train_valid.csv`, `test.csv`, and `keyid2idx.json` directly from Stage A.
    2. Collapses multi-KC unrolled steps (`is_repeat == 1`) back into question-level trajectories.
    3. Computes log-compressed real-time lag features (`delta_t_lag`, `delta_t_kc`, `kc_first_flag`,
       `batch_flag`) and builds non-overlapping 200-step fold sequences (`sequences_fold_{0..4}.pt`)
       plus context-preserving strided test windows (`sequences_test.pt`, stride=100).
    4. Computes leak-free fold-specific Empirical Bayes priors (`N_q_folds`, `D_q_folds`,
       `omega_q_folds`, `mu_prior_folds`, `mu_concept_folds`) and lightweight `static_item_bank.pt`.
    5. Asserts exact 1-to-1 alignment between `sequences_test.pt` eval_mask targets and pyKT test targets.
"""

from __future__ import annotations

from collections import defaultdict
import json
import math
import os
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch

from pykt.preprocess import assist2009_preprocess, assist2012_preprocess, assist2017_preprocess
from pykt.preprocess import split_datasets as pykt_split


LOG_MAX_LAG = math.log1p(10_000_000.0)

ASSISTMENTS_SPECS: Dict[str, Dict[str, Any]] = {
    "assist2009": {
        "display_name": "ASSISTments 2009",
        "default_raw_csv": "data/raw/assistments2009/skill_builder_data_corrected.csv",
        "default_output_root": "data/processed/assist2009",
        "has_timestamps": False,
        "reader_fn": assist2009_preprocess.read_data_from_csv,
    },
    "assist2012": {
        "display_name": "ASSISTments 2012",
        "default_raw_csv": "data/raw/assistments2012/2012-2013-data-with-predictions-4-final.csv",
        "default_output_root": "data/processed/assist2012",
        "has_timestamps": True,
        "reader_fn": assist2012_preprocess.read_data_from_csv,
    },
    "assist2017": {
        "display_name": "ASSISTments 2017 Challenge",
        "default_raw_csv": "data/raw/assistments2017Chall/Released Full Dataset/anonymized_full_release_competition_dataset.csv",
        "default_output_root": "data/processed/assist2017",
        "has_timestamps": True,
        "reader_fn": assist2017_preprocess.read_data_from_csv,
    },
}


def resolve_assistments_key(dataset_name: str) -> str:
    """Normalize dataset aliases ('assistments2009', 'assist2017Chall', etc.) to canonical key."""
    low = str(dataset_name).strip().lower()
    if "2009" in low or low == "assist09":
        return "assist2009"
    if "2012" in low or low == "assist12":
        return "assist2012"
    if "2017" in low or low == "assist17":
        return "assist2017"
    raise ValueError(f"Unsupported ASSISTments dataset identifier: '{dataset_name}'")


def _collapse_kc_row_to_questions(row: pd.Series) -> Dict[str, Any]:
    """
    Collapse one unrolled kc_level student trajectory row (from train_valid.csv or test.csv)
    back into question-level arrays using `is_repeat`.
    """
    qs = [int(x) for x in str(row["questions"]).split(",")]
    cs = [int(x) for x in str(row["concepts"]).split(",")]
    rs = [int(x) for x in str(row["responses"]).split(",")]
    has_rep = "is_repeat" in row and pd.notna(row["is_repeat"])
    reps = [int(x) for x in str(row["is_repeat"]).split(",")] if has_rep else [0] * len(qs)
    has_ts = "timestamps" in row and pd.notna(row["timestamps"]) and "NA" not in str(row["timestamps"])
    ts = [int(float(x)) for x in str(row["timestamps"]).split(",")] if has_ts else None

    q_list: List[int] = []
    c_groups: List[List[int]] = []
    r_list: List[int] = []
    ts_list: List[int] = []

    cur_q: Optional[int] = None
    cur_cs: List[int] = []
    cur_r: Optional[int] = None
    cur_t: int = 0

    for idx, (q, c, r, rep) in enumerate(zip(qs, cs, rs, reps)):
        if q == -1 or c == -1 or r == -1:
            continue
        if rep == 0 or cur_q is None:
            if cur_cs:
                q_list.append(cur_q)
                c_groups.append(cur_cs)
                r_list.append(cur_r if cur_r is not None else 0)
                if ts is not None:
                    ts_list.append(cur_t)
            cur_q = q
            cur_cs = [c]
            cur_r = r
            cur_t = ts[idx] if ts is not None else 0
        else:
            if c not in cur_cs:
                cur_cs.append(c)

    if cur_cs and cur_q is not None:
        q_list.append(cur_q)
        c_groups.append(cur_cs)
        r_list.append(cur_r if cur_r is not None else 0)
        if ts is not None:
            ts_list.append(cur_t)

    return {
        "fold": int(row["fold"]) if "fold" in row and pd.notna(row["fold"]) else -1,
        "uid": int(row["uid"]),
        "questions": q_list,
        "concept_groups": c_groups,
        "responses": r_list,
        "timestamps": ts_list if ts is not None else None,
    }


def build_quelevel_csvs_from_kc_level(
    train_valid_csv: str | Path,
    test_csv: str | Path,
    out_train_que_csv: str | Path,
    out_test_que_csv: str | Path,
    maxlen: int = 200,
    min_q_len: int = 2,
) -> Dict[str, int]:
    """
    Convert unchunked `train_valid.csv` and `test.csv` (kc_level) into pyKT question-level
    CSVs (`train_valid_sequences_quelevel.csv` and `test_quelevel.csv`) for KTQueDataset / QIKT.

    Preserves exact student splits, 5-fold assignments, and 0-based question/concept indices.
    """
    tv_df = pd.read_csv(train_valid_csv)
    has_ts = "timestamps" in tv_df.columns
    tv_rows: List[Dict[str, Any]] = []
    max_concepts = 1

    for _, row in tv_df.iterrows():
        col = _collapse_kc_row_to_questions(row)
        q_arr = col["questions"]
        c_arr = col["concept_groups"]
        r_arr = col["responses"]
        t_arr = col["timestamps"]
        for cg in c_arr:
            if len(cg) > max_concepts:
                max_concepts = len(cg)

        total = len(q_arr)
        j = 0
        while j < total:
            end = min(j + maxlen, total)
            seg_len = end - j
            if seg_len < min_q_len:
                break
            pad = maxlen - seg_len
            q_str = ",".join([str(x) for x in q_arr[j:end]] + ["-1"] * pad)
            c_tokens = ["_".join(str(c) for c in cg) for cg in c_arr[j:end]] + ["-1"] * pad
            c_str = ",".join(c_tokens)
            r_str = ",".join([str(x) for x in r_arr[j:end]] + ["-1"] * pad)
            sm_str = ",".join(["1"] * seg_len + ["-1"] * pad)
            rec: Dict[str, Any] = {
                "fold": col["fold"],
                "uid": col["uid"],
                "questions": q_str,
                "concepts": c_str,
                "responses": r_str,
                "selectmasks": sm_str,
            }
            if has_ts and t_arr is not None:
                rec["timestamps"] = ",".join([str(x) for x in t_arr[j:end]] + ["-1"] * pad)
            tv_rows.append(rec)
            j = end

    out_tv_df = pd.DataFrame(tv_rows)
    Path(out_train_que_csv).parent.mkdir(parents=True, exist_ok=True)
    out_tv_df.to_csv(out_train_que_csv, index=False)

    # Full unchunked test trajectories for anti-leakage sliding-window evaluation
    test_df = pd.read_csv(test_csv)
    has_test_ts = "timestamps" in test_df.columns
    test_rows: List[Dict[str, Any]] = []
    total_eval_q = 0

    for _, row in test_df.iterrows():
        col = _collapse_kc_row_to_questions(row)
        q_arr = col["questions"]
        c_arr = col["concept_groups"]
        r_arr = col["responses"]
        t_arr = col["timestamps"]
        for cg in c_arr:
            if len(cg) > max_concepts:
                max_concepts = len(cg)
        if len(q_arr) <= 1:
            continue
        total_eval_q += len(q_arr) - 1
        rec = {
            "fold": -1,
            "uid": col["uid"],
            "questions": ",".join(str(x) for x in q_arr),
            "concepts": ",".join("_".join(str(c) for c in cg) for cg in c_arr),
            "responses": ",".join(str(x) for x in r_arr),
            "selectmasks": ",".join(["1"] * len(q_arr)),
        }
        if has_test_ts and t_arr is not None:
            rec["timestamps"] = ",".join(str(x) for x in t_arr)
        test_rows.append(rec)

    pd.DataFrame(test_rows).to_csv(out_test_que_csv, index=False)
    return {
        "train_valid_que_chunks": len(out_tv_df),
        "test_que_students": len(test_rows),
        "test_eval_questions": total_eval_q,
        "max_concepts": max_concepts,
    }


def _compute_temporal_arrays(
    concept_groups: List[List[int]],
    responses: List[int],
    timestamps: Optional[List[int]],
    ts_scale_to_sec: float = 1.0,
) -> Dict[str, np.ndarray]:
    """
    Compute causal temporal dynamics and running accuracy arrays for one student question trajectory.
    """
    T = len(responses)
    delta_t_lag = np.zeros(T, dtype=np.float32)
    delta_t_kc = np.full(T, -1.0, dtype=np.float32)
    norm_delta_t_kc = np.zeros(T, dtype=np.float32)
    kc_first_flag = np.ones(T, dtype=np.float32)
    batch_flag = np.zeros(T, dtype=np.float32)
    running_acc_prev = np.zeros(T, dtype=np.float32)

    last_kc_step: Dict[int, int] = {}
    last_kc_time: Dict[int, float] = {}
    correct_so_far = 0

    for t in range(T):
        if t > 0:
            running_acc_prev[t] = float(correct_so_far) / float(t)
        correct_so_far += int(responses[t])

        if timestamps is not None and len(timestamps) == T:
            t_curr = float(timestamps[t]) * ts_scale_to_sec
            if t > 0:
                dt_sec = max(0.0, t_curr - float(timestamps[t - 1]) * ts_scale_to_sec)
                delta_t_lag[t] = float(min(1.0, math.log1p(dt_sec) / LOG_MAX_LAG))
                batch_flag[t] = 1.0 if dt_sec == 0.0 else 0.0

            prev_dts: List[float] = []
            for k in concept_groups[t]:
                if k in last_kc_time:
                    prev_dts.append(max(0.0, t_curr - last_kc_time[k]))
                last_kc_time[k] = t_curr
                last_kc_step[k] = t
            if prev_dts:
                min_dt = min(prev_dts)
                log_dt = math.log1p(min_dt)
                delta_t_kc[t] = float(log_dt)
                norm_delta_t_kc[t] = float(min(1.0, log_dt / LOG_MAX_LAG))
                kc_first_flag[t] = 0.0
        else:
            seen_before = False
            for k in concept_groups[t]:
                if k in last_kc_step:
                    seen_before = True
                last_kc_step[k] = t
            if seen_before:
                delta_t_kc[t] = 0.0
                norm_delta_t_kc[t] = 0.0
                kc_first_flag[t] = 0.0

    return {
        "delta_t_lag": delta_t_lag,
        "norm_delta_t_lag": delta_t_lag.copy(),
        "delta_t_kc": delta_t_kc,
        "norm_delta_t_kc": norm_delta_t_kc,
        "kc_first_flag": kc_first_flag,
        "batch_flag": batch_flag,
        "running_acc_prev": running_acc_prev,
    }


def _pack_sequence_windows(
    trajectories: List[Dict[str, Any]],
    max_seq_len: int = 200,
    is_test: bool = False,
    test_stride: int = 100,
    ts_scale_to_sec: float = 1.0,
) -> Dict[str, torch.Tensor]:
    """
    Pack collapsed question trajectories into fixed-length padded tensors matching
    EediDataset / XES3G5MDataset schema (`q_seq`, `r_seq`, `seq_mask`, `loss_mask`, `eval_mask`, etc.).
    """
    rows: Dict[str, List[np.ndarray]] = defaultdict(list)
    uids: List[int] = []
    ctx_starts: List[int] = []

    for traj in trajectories:
        q_arr = np.asarray(traj["questions"], dtype=np.int64)
        r_arr = np.asarray(traj["responses"], dtype=np.int64)
        T = len(q_arr)
        if T < 2:
            continue
        temp = _compute_temporal_arrays(
            concept_groups=traj["concept_groups"],
            responses=traj["responses"],
            timestamps=traj["timestamps"],
            ts_scale_to_sec=ts_scale_to_sec,
        )

        def _append_slice(s_idx: int, e_idx: int, eval_start: int, ctx_off: int) -> None:
            slen = e_idx - s_idx
            q_pad = np.zeros(max_seq_len, dtype=np.int64)
            r_pad = np.zeros(max_seq_len, dtype=np.int64)
            sm_pad = np.zeros(max_seq_len, dtype=bool)
            lm_pad = np.zeros(max_seq_len, dtype=bool)
            em_pad = np.zeros(max_seq_len, dtype=bool)

            q_pad[:slen] = q_arr[s_idx:e_idx]
            r_pad[:slen] = r_arr[s_idx:e_idx]
            sm_pad[:slen] = True
            if slen > 1:
                lm_pad[1:slen] = True
            if eval_start < slen:
                em_pad[eval_start:slen] = True

            rows["q_seq"].append(q_pad)
            rows["r_seq"].append(r_pad)
            rows["seq_mask"].append(sm_pad)
            rows["loss_mask"].append(lm_pad)
            rows["eval_mask"].append(em_pad)

            for tk in (
                "delta_t_lag",
                "norm_delta_t_lag",
                "delta_t_kc",
                "norm_delta_t_kc",
                "kc_first_flag",
                "batch_flag",
                "running_acc_prev",
            ):
                arr_pad = np.zeros(max_seq_len, dtype=np.float32)
                if tk == "delta_t_kc":
                    arr_pad[:] = -1.0
                arr_pad[:slen] = temp[tk][s_idx:e_idx]
                rows[tk].append(arr_pad)

            uids.append(int(traj["uid"]))
            ctx_starts.append(int(ctx_off))

        if not is_test:
            # Non-overlapping chunks matching pyKT's generate_sequences
            j = 0
            while j < T:
                e = min(j + max_seq_len, T)
                if e - j < 2:
                    break
                _append_slice(j, e, eval_start=1, ctx_off=j)
                j = e
        else:
            # Context-preserving strided windows so every t in 1..T-1 is evaluated exactly once
            w_len = min(max_seq_len, T)
            _append_slice(0, w_len, eval_start=1, ctx_off=0)
            cur_eval_start = max_seq_len
            while cur_eval_start < T:
                cur_eval_end = min(cur_eval_start + test_stride, T)
                context_start = max(0, cur_eval_end - max_seq_len)
                _append_slice(
                    context_start,
                    cur_eval_end,
                    eval_start=cur_eval_start - context_start,
                    ctx_off=context_start,
                )
                cur_eval_start = cur_eval_end

    if not uids:
        empty_len = 0
        return {
            "q_seq": torch.zeros((empty_len, max_seq_len), dtype=torch.int64),
            "r_seq": torch.zeros((empty_len, max_seq_len), dtype=torch.int64),
            "seq_mask": torch.zeros((empty_len, max_seq_len), dtype=torch.bool),
            "loss_mask": torch.zeros((empty_len, max_seq_len), dtype=torch.bool),
            "eval_mask": torch.zeros((empty_len, max_seq_len), dtype=torch.bool),
            "delta_t_lag": torch.zeros((empty_len, max_seq_len), dtype=torch.float32),
            "norm_delta_t_lag": torch.zeros((empty_len, max_seq_len), dtype=torch.float32),
            "delta_t_kc": torch.zeros((empty_len, max_seq_len), dtype=torch.float32),
            "norm_delta_t_kc": torch.zeros((empty_len, max_seq_len), dtype=torch.float32),
            "kc_first_flag": torch.zeros((empty_len, max_seq_len), dtype=torch.float32),
            "batch_flag": torch.zeros((empty_len, max_seq_len), dtype=torch.float32),
            "running_acc_prev": torch.zeros((empty_len, max_seq_len), dtype=torch.float32),
            "uid_seq": torch.zeros((empty_len,), dtype=torch.int64),
            "context_start": torch.zeros((empty_len,), dtype=torch.int64),
        }

    out: Dict[str, torch.Tensor] = {k: torch.from_numpy(np.stack(v, axis=0)) for k, v in rows.items()}
    out["uid_seq"] = torch.tensor(uids, dtype=torch.int64)
    out["context_start"] = torch.tensor(ctx_starts, dtype=torch.int64)
    return out


def _detect_timestamp_scale(trajectories: List[Dict[str, Any]]) -> float:
    """Detect whether timestamps are in milliseconds (> 1e11) and return multiplier to seconds."""
    sample_vals: List[int] = []
    for traj in trajectories[:200]:
        ts = traj.get("timestamps")
        if ts:
            sample_vals.extend(ts[:20])
            if len(sample_vals) >= 100:
                break
    if not sample_vals:
        return 1.0
    med = float(np.median(sample_vals))
    return 1e-3 if med > 1e11 else 1.0


def _compute_empirical_bayes_folds(
    fold_trajectories: Dict[int, List[Dict[str, Any]]],
    leaf_kcs: torch.Tensor,
    leaf_kc_mask: torch.Tensor,
    num_questions: int,
    num_kcs: int,
    kappa: float = 10.0,
    m_kc: float = 10.0,
    m_item: float = 1.0,
) -> Dict[str, torch.Tensor]:
    """
    Compute strictly leak-free per-fold Empirical Bayes priors across 5 folds
    (computed solely on the 4 training folds of each validation fold f).
    """
    n_q_folds = torch.zeros((5, num_questions), dtype=torch.int64)
    d_q_folds = torch.zeros((5, num_questions), dtype=torch.float32)
    omega_q_folds = torch.zeros((5, num_questions), dtype=torch.float32)
    mu_prior_folds = torch.zeros((5, num_questions), dtype=torch.float32)
    mu_concept_folds = torch.zeros((5, num_questions), dtype=torch.float32)

    q_kc_lists: List[List[int]] = [
        leaf_kcs[q][leaf_kc_mask[q]].tolist() for q in range(num_questions)
    ]

    for val_fold in range(5):
        q_cnt = np.zeros(num_questions, dtype=np.int64)
        q_fail = np.zeros(num_questions, dtype=np.float64)
        kc_cnt = np.zeros(num_kcs, dtype=np.float64)
        kc_fail = np.zeros(num_kcs, dtype=np.float64)
        tot_cnt = 0
        tot_fail = 0.0

        for f_idx in range(5):
            if f_idx == val_fold:
                continue
            for traj in fold_trajectories[f_idx]:
                for q, r in zip(traj["questions"], traj["responses"]):
                    fail = 1.0 - float(r)
                    q_cnt[q] += 1
                    q_fail[q] += fail
                    tot_cnt += 1
                    tot_fail += fail
                    for k in q_kc_lists[q]:
                        kc_cnt[k] += 1.0
                        kc_fail[k] += fail

        d_global = float(tot_fail / max(1, tot_cnt))
        d_global = float(np.clip(d_global, 1e-4, 1.0 - 1e-4))
        bar_d_kc = (kc_fail + m_kc * d_global) / (kc_cnt + m_kc)

        mu_prior = np.full(num_questions, d_global, dtype=np.float64)
        for q in range(num_questions):
            ks = q_kc_lists[q]
            if ks:
                mu_prior[q] = float(np.mean(bar_d_kc[ks]))
        mu_prior = np.clip(mu_prior, 1e-4, 1.0 - 1e-4)
        mu_concept = np.log(mu_prior / (1.0 - mu_prior))

        d_q = (q_fail + m_item * mu_prior) / (q_cnt.astype(np.float64) + m_item)
        d_q = np.clip(d_q, 1e-4, 1.0 - 1e-4)
        omega_q = q_cnt.astype(np.float64) / (q_cnt.astype(np.float64) + kappa)

        n_q_folds[val_fold] = torch.from_numpy(q_cnt)
        d_q_folds[val_fold] = torch.from_numpy(d_q.astype(np.float32))
        omega_q_folds[val_fold] = torch.from_numpy(omega_q.astype(np.float32))
        mu_prior_folds[val_fold] = torch.from_numpy(mu_prior.astype(np.float32))
        mu_concept_folds[val_fold] = torch.from_numpy(mu_concept.astype(np.float32))

    return {
        "N_q_folds": n_q_folds,
        "D_q_folds": d_q_folds,
        "omega_q_folds": omega_q_folds,
        "mu_prior_folds": mu_prior_folds,
        "mu_concept_folds": mu_concept_folds,
    }


def is_assistments_preprocessed(output_root: str | Path) -> bool:
    """Return True if both pyKT and ACD-MMKTv3.2 artifacts exist and are non-empty."""
    root = Path(output_root)
    pykt_dir = root / "pykt"
    acd_dir = root / "acd_v3"
    required = [
        pykt_dir / "train_valid_sequences.csv",
        pykt_dir / "train_valid_sequences_quelevel.csv",
        pykt_dir / "test.csv",
        pykt_dir / "test_quelevel.csv",
        pykt_dir / "keyid2idx.json",
        acd_dir / "static_item_bank.pt",
        acd_dir / "acd_v3_aux_metadata.pt",
        acd_dir / "sequences_test.pt",
        acd_dir / "metadata_summary.json",
    ] + [acd_dir / f"sequences_fold_{f}.pt" for f in range(5)]
    return all(p.exists() and p.stat().st_size > 0 for p in required)


def preprocess_assistments_dataset(
    dataset_name: str,
    raw_csv_path: Optional[str | Path] = None,
    output_root: Optional[str | Path] = None,
    min_seq_len: int = 3,
    maxlen: int = 200,
    test_stride: int = 100,
    force: bool = False,
) -> Dict[str, Any]:
    """
    Execute the complete pyKT + ACD-MMKTv3.2 preprocessing pipeline for one ASSISTments dataset.
    """
    key = resolve_assistments_key(dataset_name)
    spec = ASSISTMENTS_SPECS[key]
    raw_csv = Path(raw_csv_path or spec["default_raw_csv"])
    out_root = Path(output_root or spec["default_output_root"])

    if not force and is_assistments_preprocessed(out_root):
        summary_path = out_root / "acd_v3" / "metadata_summary.json"
        with open(summary_path, "r", encoding="utf-8") as f:
            return json.load(f)

    if not raw_csv.exists():
        raise FileNotFoundError(f"Raw CSV not found for {key}: {raw_csv}")

    pykt_dir = out_root / "pykt"
    acd_dir = out_root / "acd_v3"
    pykt_dir.mkdir(parents=True, exist_ok=True)
    acd_dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # Stage A: Official pyKT preprocessing & 5-fold split
    # ------------------------------------------------------------------
    data_txt = pykt_dir / "data.txt"
    reader_fn: Callable[[str, str], None] = spec["reader_fn"]
    print(f"[{key}] Running official pyKT reader on {raw_csv} -> {data_txt}...", flush=True)
    reader_fn(str(raw_csv), str(data_txt))

    configf = pykt_dir / "data_config.json"
    with open(configf, "w", encoding="utf-8") as f:
        json.dump({key: {}}, f)

    print(f"[{key}] Running pykt.preprocess.split_datasets (5-fold, maxlen={maxlen})...", flush=True)
    pykt_split.main(
        dname=str(pykt_dir),
        fname=str(data_txt),
        dataset_name=key,
        configf=str(configf),
        min_seq_len=min_seq_len,
        maxlen=maxlen,
        kfold=5,
    )

    from src.data.pykt_dataset import sanitize_pykt_int_csv_columns

    for csv_name in ("train_valid.csv", "train_valid_sequences.csv", "test.csv"):
        sanitize_pykt_int_csv_columns(str(pykt_dir / csv_name))

    que_stats = build_quelevel_csvs_from_kc_level(
        train_valid_csv=pykt_dir / "train_valid.csv",
        test_csv=pykt_dir / "test.csv",
        out_train_que_csv=pykt_dir / "train_valid_sequences_quelevel.csv",
        out_test_que_csv=pykt_dir / "test_quelevel.csv",
        maxlen=maxlen,
        min_q_len=2,
    )

    with open(pykt_dir / "keyid2idx.json", "r", encoding="utf-8") as f:
        keyid2idx = json.load(f)
    num_questions = len(keyid2idx["questions"])
    num_kcs = len(keyid2idx["concepts"])

    # ------------------------------------------------------------------
    # Stage B: Split-Aligned ACD-MMKTv3.2 Non-Multimodal Adapter
    # ------------------------------------------------------------------
    print(f"[{key}] Building 100% split-aligned ACD-MMKTv3.2 adapter in {acd_dir}...", flush=True)
    tv_df = pd.read_csv(pykt_dir / "train_valid.csv")
    test_df = pd.read_csv(pykt_dir / "test.csv")

    fold_trajectories: Dict[int, List[Dict[str, Any]]] = {f: [] for f in range(5)}
    test_trajectories: List[Dict[str, Any]] = []
    q_to_kc_set: Dict[int, set[int]] = defaultdict(set)

    for _, row in tv_df.iterrows():
        col = _collapse_kc_row_to_questions(row)
        fold_trajectories[col["fold"]].append(col)
        for q, cg in zip(col["questions"], col["concept_groups"]):
            q_to_kc_set[q].update(cg)

    for _, row in test_df.iterrows():
        col = _collapse_kc_row_to_questions(row)
        test_trajectories.append(col)
        for q, cg in zip(col["questions"], col["concept_groups"]):
            q_to_kc_set[q].update(cg)

    max_q_kcs = max((len(v) for v in q_to_kc_set.values()), default=1)
    leaf_kcs = torch.zeros((num_questions, max_q_kcs), dtype=torch.int64)
    leaf_kc_mask = torch.zeros((num_questions, max_q_kcs), dtype=torch.bool)
    for qid, kc_set in q_to_kc_set.items():
        if 0 <= qid < num_questions:
            sorted_kcs = sorted(kc_set)
            leaf_kcs[qid, : len(sorted_kcs)] = torch.tensor(sorted_kcs, dtype=torch.int64)
            leaf_kc_mask[qid, : len(sorted_kcs)] = True

    all_trajs = [t for f in range(5) for t in fold_trajectories[f]] + test_trajectories
    ts_scale = _detect_timestamp_scale(all_trajs) if spec["has_timestamps"] else 1.0

    for f_idx in range(5):
        fold_seqs = _pack_sequence_windows(
            fold_trajectories[f_idx],
            max_seq_len=maxlen,
            is_test=False,
            test_stride=test_stride,
            ts_scale_to_sec=ts_scale,
        )
        torch.save(fold_seqs, acd_dir / f"sequences_fold_{f_idx}.pt")

    test_seqs = _pack_sequence_windows(
        test_trajectories,
        max_seq_len=maxlen,
        is_test=True,
        test_stride=test_stride,
        ts_scale_to_sec=ts_scale,
    )
    torch.save(test_seqs, acd_dir / "sequences_test.pt")

    # Strict 1-to-1 verification against pyKT question-level test evaluation targets
    expected_targets: List[int] = []
    for traj in test_trajectories:
        if len(traj["responses"]) > 1:
            expected_targets.extend(traj["responses"][1:])
    expected_arr = np.asarray(expected_targets, dtype=np.int64)
    actual_eval_mask = test_seqs["eval_mask"].bool()
    actual_arr = test_seqs["r_seq"][actual_eval_mask].numpy().astype(np.int64)
    if len(actual_arr) != len(expected_arr) or not np.array_equal(actual_arr, expected_arr):
        raise AssertionError(
            f"[{key}] Test target alignment mismatch: ACD eval={len(actual_arr)} vs pyKT={len(expected_arr)}"
        )

    aux_meta = _compute_empirical_bayes_folds(
        fold_trajectories=fold_trajectories,
        leaf_kcs=leaf_kcs,
        leaf_kc_mask=leaf_kc_mask,
        num_questions=num_questions,
        num_kcs=num_kcs,
    )
    torch.save(aux_meta, acd_dir / "acd_v3_aux_metadata.pt")

    static_item_bank = {
        "num_questions": int(num_questions),
        "num_kcs": int(num_kcs),
        "modality_masks": torch.zeros((num_questions, 3), dtype=torch.float32),
        "question_leaf_kcs": leaf_kcs,
        "question_kc_mask": leaf_kc_mask,
        "question_static_ctx": torch.zeros((num_questions, 15), dtype=torch.float32),
    }
    torch.save(static_item_bank, acd_dir / "static_item_bank.pt")

    summary = {
        "dataset_key": key,
        "display_name": spec["display_name"],
        "num_questions": int(num_questions),
        "num_kcs": int(num_kcs),
        "max_concepts": int(max(que_stats["max_concepts"], max_q_kcs)),
        "train_valid_students": int(sum(len(fold_trajectories[f]) for f in range(5))),
        "test_students": int(len(test_trajectories)),
        "test_eval_interactions": int(len(expected_arr)),
        "has_timestamps": bool(spec["has_timestamps"]),
        "ts_scale_to_sec": float(ts_scale),
        "pykt_dir": str(pykt_dir),
        "acd_dir": str(acd_dir),
        "quelevel_stats": que_stats,
    }
    with open(acd_dir / "metadata_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(
        f"[{key}] Preprocessing complete: Q={num_questions:,}, KC={num_kcs:,}, "
        f"Test Eval={len(expected_arr):,} interactions (1-to-1 verified).",
        flush=True,
    )
    return summary
