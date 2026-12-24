"""
Data loading, preprocessing, question-level conversion, and test set alignment
module for official pyKT baseline models (DKT, DKVMN, SAKT, DeepIRT, AKT, simpleKT, QIKT, SAINT).

Supports all 5 datasets:
- XES3G5M (`xes3g5m`)
- Eedi NeurIPS 2020 Task 3 & 4 (`eedi`)
- ASSISTments 2009 (`assist2009`)
- ASSISTments 2012 (`assist2012`)
- ASSISTments 2017 Challenge (`assist2017`)
"""

import json
import os
import re
from collections import Counter
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

import pykt.datasets.data_loader as p_dl
from pykt.datasets.data_loader import KTDataset
from pykt.datasets.que_data_loader import KTQueDataset

from src.utils.seed import seed_worker

# Ensure KTDataset tensors are always allocated on CPU RAM during DataLoader collation
p_dl.FloatTensor = torch.FloatTensor
p_dl.LongTensor = torch.LongTensor


def _collapse_chunk_row_to_quelevel(row: pd.Series, maxlen: int = 200) -> Dict[str, Any]:
    """
    Collapse one chunked kc_level sequence row (from `train_valid_sequences.csv`)
    into a padded question-level sequence row compatible with `KTQueDataset`.
    """
    qs = str(row["questions"]).split(",")
    cs = str(row["concepts"]).split(",")
    rs = str(row["responses"]).split(",")
    sms = str(row["selectmasks"]).split(",") if "selectmasks" in row and pd.notna(row["selectmasks"]) else ["1"] * len(qs)
    reps = str(row["is_repeat"]).split(",") if "is_repeat" in row and pd.notna(row["is_repeat"]) else ["0"] * len(qs)
    has_ts = "timestamps" in row and pd.notna(row["timestamps"]) and "NA" not in str(row["timestamps"])
    ts = str(row["timestamps"]).split(",") if has_ts else None

    new_q: List[str] = []
    new_c: List[str] = []
    new_r: List[str] = []
    new_ts: List[str] = []
    tmp_c: List[str] = []
    is_first = True

    for idx, (q, c, r, sm, rep) in enumerate(zip(qs, cs, rs, sms, reps)):
        if q == "-1" or r == "-1":
            break
        if is_first:
            rep = "0"
            is_first = False
        if rep == "0":
            if tmp_c:
                new_c.append("_".join(tmp_c))
                tmp_c = []
            new_q.append(q)
            new_r.append(r)
            if ts is not None:
                new_ts.append(ts[idx])
            tmp_c = [c]
        else:
            tmp_c.append(c)
    if tmp_c:
        new_c.append("_".join(tmp_c))

    valid_len = len(new_q)
    new_sm = ["1"] * valid_len
    if valid_len < maxlen:
        pad = maxlen - valid_len
        new_q += ["-1"] * pad
        new_c += ["-1"] * pad
        new_r += ["-1"] * pad
        new_sm += ["-1"] * pad
        if ts is not None:
            new_ts += ["-1"] * pad

    out = {
        "fold": int(row["fold"]),
        "uid": int(row["uid"]),
        "questions": ",".join(new_q[:maxlen]),
        "concepts": ",".join(new_c[:maxlen]),
        "responses": ",".join(new_r[:maxlen]),
        "selectmasks": ",".join(new_sm[:maxlen]),
    }
    if ts is not None:
        out["timestamps"] = ",".join(new_ts[:maxlen])
    return out


def ensure_quelevel_train_csv(
    raw_data_dir: str,
    train_valid_file: str = "train_valid_sequences.csv",
    quelevel_dir: Optional[str] = None,
    maxlen: int = 200,
) -> str:
    """
    Locate or deterministically generate `train_valid_sequences_quelevel.csv`
    for question-level pyKT models (`KTQueDataset` / `QIKT`).
    """
    candidates = []
    if quelevel_dir:
        candidates.append(os.path.join(quelevel_dir, "train_valid_sequences_quelevel.csv"))
    candidates.append(os.path.join(raw_data_dir, "train_valid_sequences_quelevel.csv"))
    # Standard XES3G5M layout: raw_data_dir = .../kc_level -> sibling .../question_level
    parent_dir = os.path.dirname(os.path.normpath(raw_data_dir))
    candidates.append(os.path.join(parent_dir, "question_level", "train_valid_sequences_quelevel.csv"))

    for cand in candidates:
        if os.path.exists(cand) and os.path.getsize(cand) > 0:
            return cand

    src_kc_csv = os.path.join(raw_data_dir, train_valid_file)
    if not os.path.exists(src_kc_csv):
        raise FileNotFoundError(
            f"Cannot generate question-level CSV: source kc_level file missing at {src_kc_csv}"
        )

    out_dir = quelevel_dir or raw_data_dir
    os.makedirs(out_dir, exist_ok=True)
    out_csv = os.path.join(out_dir, "train_valid_sequences_quelevel.csv")
    df_kc = pd.read_csv(src_kc_csv)
    rows = [_collapse_chunk_row_to_quelevel(row, maxlen=maxlen) for _, row in df_kc.iterrows()]
    pd.DataFrame(rows).to_csv(out_csv, index=False)
    return out_csv


def infer_max_concepts(que_csv_path: str, sample_rows: int = 2000) -> int:
    """Infer maximum concepts per question from a question-level CSV."""
    df = pd.read_csv(que_csv_path, nrows=sample_rows)
    max_c = 1
    for val in df["concepts"].dropna():
        for tok in str(val).split(","):
            if tok != "-1" and "_" in tok:
                max_c = max(max_c, len(tok.split("_")))
    return max_c


def sanitize_pykt_int_csv_columns(
    csv_path: str,
    columns: Tuple[str, ...] = ("usetimes", "timestamps"),
) -> bool:
    """
    Normalize float-formatted numeric tokens (e.g. '29000.0' produced by
    pykt.preprocess.assist2017_preprocess from float `timeTaken`) into integer
    strings so pyKT's `KTDataset` / `KTQueDataset` (`int(tok)`) do not crash
    with ValueError. Returns True if the CSV was modified in place.
    """
    if not os.path.exists(csv_path):
        return False

    header_cols = pd.read_csv(csv_path, nrows=0).columns.tolist()
    target_cols = [c for c in columns if c in header_cols]
    if not target_cols:
        return False

    df = pd.read_csv(csv_path, dtype=str)
    changed = False
    for col in target_cols:
        series = df[col]
        if series.notna().any() and series.dropna().str.contains(".", regex=False).any():
            def _fix_seq(val: Any) -> Any:
                if pd.isna(val):
                    return val
                s = str(val)
                if "." not in s:
                    return s
                out_toks = []
                for tok in s.split(","):
                    if "." in tok:
                        try:
                            out_toks.append(str(int(round(float(tok)))))
                        except ValueError:
                            out_toks.append(tok)
                    else:
                        out_toks.append(tok)
                return ",".join(out_toks)

            df[col] = series.map(_fix_seq)
            changed = True

    if changed:
        tmp_path = csv_path + ".sanitized.tmp"
        df.to_csv(tmp_path, index=False)
        os.replace(tmp_path, csv_path)
    return changed


def get_pykt_dataloaders(
    raw_data_dir: str = "data/raw/XES3G5M/kc_level",
    train_valid_file: str = "train_valid_sequences.csv",
    fold: int = 0,
    batch_size: int = 256,
    num_workers: int = 0,
    model_name: str = "dkt",
    num_c: int = 865,
    max_concepts: Optional[int] = None,
    quelevel_dir: Optional[str] = None,
    maxlen: int = 200,
) -> Tuple[DataLoader, DataLoader]:
    """
    Initialize 5-fold training and validation DataLoaders using pyKT's native datasets
    (`KTQueDataset` for QIKT, `KTDataset` for DKT/DKVMN/SAKT/DeepIRT/AKT/simpleKT/SAINT).
    """
    all_folds = {0, 1, 2, 3, 4}
    train_folds = all_folds - {fold}
    val_folds = {fold}

    m_key = model_name.lower().strip()
    if m_key == "qikt":
        que_csv = ensure_quelevel_train_csv(
            raw_data_dir=raw_data_dir,
            train_valid_file=train_valid_file,
            quelevel_dir=quelevel_dir,
            maxlen=maxlen,
        )
        sanitize_pykt_int_csv_columns(que_csv)
        eff_max_c = int(max_concepts) if max_concepts is not None else infer_max_concepts(que_csv)
        train_ds = KTQueDataset(
            file_path=que_csv,
            input_type=["questions", "concepts"],
            folds=train_folds,
            concept_num=int(num_c),
            max_concepts=eff_max_c,
            qtest=False,
        )
        val_ds = KTQueDataset(
            file_path=que_csv,
            input_type=["questions", "concepts"],
            folds=val_folds,
            concept_num=int(num_c),
            max_concepts=eff_max_c,
            qtest=False,
        )
    else:
        seq_path = os.path.join(raw_data_dir, train_valid_file)
        if not os.path.exists(seq_path):
            raise FileNotFoundError(f"Training sequence file not found at: {seq_path}")
        sanitize_pykt_int_csv_columns(seq_path)

        train_ds = KTDataset(
            file_path=seq_path,
            input_type=["questions", "concepts"],
            folds=train_folds,
            qtest=False,
        )
        val_ds = KTDataset(
            file_path=seq_path,
            input_type=["questions", "concepts"],
            folds=val_folds,
            qtest=False,
        )

    worker_fn = seed_worker if num_workers > 0 else None

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        worker_init_fn=worker_fn,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        worker_init_fn=worker_fn,
    )

    return train_loader, val_loader


def load_test_grouped_data(
    test_csv_path: str = "data/raw/XES3G5M/kc_level/test.csv",
    expected_eval_count: Optional[int] = 1099197,
) -> List[Dict[str, Any]]:
    """
    Load a pyKT kc_level test CSV and group interactions by question for each student.

    In kc_level test CSVs, multi-concept questions are unrolled into consecutive steps
    with `is_repeat == 0` for the first skill and `is_repeat == 1` for subsequent skills.
    The first question (t = 0) has no prior history and is skipped from evaluation.
    """
    if not os.path.exists(test_csv_path):
        raise FileNotFoundError(f"Test CSV not found at: {test_csv_path}")

    df = pd.read_csv(test_csv_path)
    students: List[Dict[str, Any]] = []
    total_eval_interactions = 0

    for _, row in df.iterrows():
        uid = int(row["uid"])
        questions = [int(x) for x in str(row["questions"]).split(",") if x != "-1"]
        concepts = [int(x) for x in str(row["concepts"]).split(",") if x != "-1"]
        responses = [int(x) for x in str(row["responses"]).split(",") if x != "-1"]
        has_rep = "is_repeat" in row and pd.notna(row["is_repeat"])
        repeats = (
            [int(x) for x in str(row["is_repeat"]).split(",")[: len(questions)]]
            if has_rep
            else [0] * len(questions)
        )

        grouped_q = []
        cur_q_id = None
        cur_concepts: List[int] = []
        cur_resp = None

        for q, c, r, rep in zip(questions, concepts, responses, repeats):
            if rep == 0 or cur_q_id is None:
                if cur_concepts:
                    grouped_q.append({
                        "q_id": cur_q_id,
                        "concepts": cur_concepts,
                        "response": cur_resp,
                    })
                cur_q_id = q
                cur_concepts = [c]
                cur_resp = r
            else:
                cur_concepts.append(c)

        if cur_concepts:
            grouped_q.append({
                "q_id": cur_q_id,
                "concepts": cur_concepts,
                "response": cur_resp,
            })

        eval_q = grouped_q[1:] if len(grouped_q) > 1 else []
        total_eval_interactions += len(eval_q)

        students.append({
            "uid": uid,
            "all_questions": grouped_q,
            "eval_questions": eval_q,
        })

    if expected_eval_count is not None:
        assert total_eval_interactions == expected_eval_count, (
            f"Expected exactly {expected_eval_count:,} evaluated interactions, got {total_eval_interactions:,}!"
        )
    return students


def _count_train_questions_from_csv(csv_path: str) -> Dict[int, int]:
    """Count question attempts in training CSV without double-counting multi-KC repeats or padding."""
    counts: Counter = Counter()
    df_train = pd.read_csv(csv_path)
    has_rep = "is_repeat" in df_train.columns
    for _, row in df_train.iterrows():
        qs = [int(x) for x in str(row["questions"]).split(",")]
        if has_rep and pd.notna(row["is_repeat"]):
            reps = [int(x) for x in str(row["is_repeat"]).split(",")]
        else:
            reps = [0] * len(qs)
        for q, rep in zip(qs, reps):
            if q != -1 and rep == 0:
                counts[q] += 1
    return dict(counts)


def load_stratification_metadata(
    raw_data_dir: str = "data/raw/XES3G5M",
    test_grouped_students: Optional[List[Dict[str, Any]]] = None,
    processed_dir: Optional[str] = None,
    dataset_key: str = "xes3g5m",
    test_split: str = "unified",
    test_csv_path: Optional[str] = None,
    expected_eval_count: Optional[int] = None,
    test_stride: int = 100,
    train_valid_csv_path: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Extract test target alignment and stratification metadata across all 5 datasets
    (`xes3g5m`, `eedi`, `assist2009`, `assist2012`, `assist2017`).
    """
    ds_key = dataset_key.strip().lower()
    if ds_key == "eedi":
        from src.evaluation.eedi_test_context import EediTestContext, EXPECTED_EEDI_EVAL_COUNTS

        split_key = test_split.strip().lower()
        exp_count = expected_eval_count if expected_eval_count is not None else EXPECTED_EEDI_EVAL_COUNTS.get(split_key)
        proc_dir = processed_dir or "data/processed/Eedi"
        if test_grouped_students is None:
            resolved_test_csv = test_csv_path or os.path.join(raw_data_dir, f"test_{split_key}.csv")
            if not os.path.exists(resolved_test_csv):
                resolved_test_csv = os.path.join(proc_dir, "pykt_kc_level", f"test_{split_key}.csv")
            test_grouped_students = load_test_grouped_data(
                resolved_test_csv, expected_eval_count=exp_count
            )

        targets_list: List[int] = []
        q_ids_list: List[int] = []
        remedial_mask_list: List[bool] = []
        student_idx_list: List[int] = []
        for s_idx, s in enumerate(test_grouped_students):
            all_q = s["all_questions"]
            for t in range(1, len(all_q)):
                targets_list.append(int(all_q[t]["response"]))
                q_ids_list.append(int(all_q[t]["q_id"]))
                remedial_mask_list.append(int(all_q[t - 1]["response"]) == 0)
                student_idx_list.append(s_idx)

        targets_arr = np.asarray(targets_list, dtype=np.int64)
        q_ids_arr = np.asarray(q_ids_list, dtype=np.int64)
        remedial_arr = np.asarray(remedial_mask_list, dtype=bool)
        student_idx_arr = np.asarray(student_idx_list, dtype=np.int64)

        ctx = EediTestContext(processed_dir=proc_dir, test_split=split_key, test_stride=test_stride)
        assert np.array_equal(targets_arr, ctx.targets), (
            f"Eedi pyKT targets mismatch against EediTestContext on split '{split_key}'!"
        )
        assert np.array_equal(q_ids_arr, ctx.q_ids), (
            f"Eedi pyKT q_ids mismatch against EediTestContext on split '{split_key}'!"
        )

        strata_masks = ctx.strata_masks()
        m_img_q_arr = strata_masks["q_stem_image"].astype(np.float32)
        prev_m_img_s_arr = np.zeros(len(targets_arr), dtype=np.float32)

        tv_csv = train_valid_csv_path or os.path.join(raw_data_dir, "train_valid_sequences.csv")
        if not os.path.exists(tv_csv):
            tv_csv = os.path.join(proc_dir, "pykt_kc_level", "train_valid_sequences.csv")
        if os.path.exists(tv_csv):
            train_counts = _count_train_questions_from_csv(tv_csv)
        else:
            train_counts = {}
            aux_path = os.path.join(proc_dir, "acd_v3_aux_metadata.pt")
            if os.path.exists(aux_path):
                aux = torch.load(aux_path, map_location="cpu", weights_only=False)
                for qid, cnt in enumerate(aux["question_train_counts"].tolist()):
                    if cnt > 0:
                        train_counts[qid] = int(cnt)

        return {
            "targets": targets_arr,
            "q_ids": q_ids_arr,
            "m_img_q": m_img_q_arr,
            "prev_m_img_s": prev_m_img_s_arr,
            "remedial_mask": remedial_arr,
            "student_index": student_idx_arr,
            "train_question_counts": train_counts,
            "eedi_context": ctx,
            "strata_masks": strata_masks,
        }

    if ds_key == "foundational_assist":
        proc_dir = processed_dir or "data/processed/FoundationalASSIST"
        resolved_test_csv = test_csv_path or os.path.join(raw_data_dir, "test.csv")
        if not os.path.exists(resolved_test_csv):
            resolved_test_csv = os.path.join(proc_dir, "pykt", "test.csv")
        if test_grouped_students is None:
            test_grouped_students = load_test_grouped_data(
                resolved_test_csv, expected_eval_count=expected_eval_count
            )

        tv_orig_csv = os.path.join(raw_data_dir, "train_valid.csv")
        tv_seq_csv = train_valid_csv_path or os.path.join(raw_data_dir, "train_valid_sequences.csv")
        if os.path.exists(tv_orig_csv):
            train_counts = _count_train_questions_from_csv(tv_orig_csv)
        elif os.path.exists(tv_seq_csv):
            train_counts = _count_train_questions_from_csv(tv_seq_csv)
        else:
            train_counts = {}

        targets_list = []
        q_ids_list = []
        remedial_mask_list = []
        student_idx_list = []
        for s_idx, s in enumerate(test_grouped_students):
            all_q = s["all_questions"]
            for t in range(1, len(all_q)):
                targets_list.append(int(all_q[t]["response"]))
                q_ids_list.append(int(all_q[t]["q_id"]))
                remedial_mask_list.append(int(all_q[t - 1]["response"]) == 0)
                student_idx_list.append(s_idx)

        n_eval = len(targets_list)
        strata_path = os.path.join(proc_dir, "test_strata_masks.pt")
        strata_masks: Optional[Dict[str, np.ndarray]] = None
        m_img_q_arr = np.zeros(n_eval, dtype=np.float32)
        if os.path.exists(strata_path):
            raw_strata = torch.load(strata_path, map_location="cpu", weights_only=False)
            strata_masks = {k: v.numpy().astype(bool) for k, v in raw_strata.items()}
            if "img_recovered" in strata_masks and len(strata_masks["img_recovered"]) == n_eval:
                m_img_q_arr = strata_masks["img_recovered"].astype(np.float32)

        out = {
            "targets": np.asarray(targets_list, dtype=np.int64),
            "q_ids": np.asarray(q_ids_list, dtype=np.int64),
            "m_img_q": m_img_q_arr,
            "prev_m_img_s": np.zeros(n_eval, dtype=np.float32),
            "remedial_mask": np.asarray(remedial_mask_list, dtype=bool),
            "student_index": np.asarray(student_idx_list, dtype=np.int64),
            "train_question_counts": train_counts,
        }
        if strata_masks is not None:
            out["strata_masks"] = strata_masks
        return out

    if ds_key in ("assist2009", "assist2012", "assist2017"):
        resolved_test_csv = test_csv_path or os.path.join(raw_data_dir, "test.csv")
        if test_grouped_students is None:
            test_grouped_students = load_test_grouped_data(
                resolved_test_csv, expected_eval_count=expected_eval_count
            )

        tv_orig_csv = os.path.join(raw_data_dir, "train_valid.csv")
        tv_seq_csv = train_valid_csv_path or os.path.join(raw_data_dir, "train_valid_sequences.csv")
        if os.path.exists(tv_orig_csv):
            train_counts = _count_train_questions_from_csv(tv_orig_csv)
        elif os.path.exists(tv_seq_csv):
            train_counts = _count_train_questions_from_csv(tv_seq_csv)
        else:
            train_counts = {}

        targets_list = []
        q_ids_list = []
        remedial_mask_list = []
        student_idx_list = []
        for s_idx, s in enumerate(test_grouped_students):
            all_q = s["all_questions"]
            for t in range(1, len(all_q)):
                targets_list.append(int(all_q[t]["response"]))
                q_ids_list.append(int(all_q[t]["q_id"]))
                remedial_mask_list.append(int(all_q[t - 1]["response"]) == 0)
                student_idx_list.append(s_idx)

        n_eval = len(targets_list)
        return {
            "targets": np.asarray(targets_list, dtype=np.int64),
            "q_ids": np.asarray(q_ids_list, dtype=np.int64),
            "m_img_q": np.zeros(n_eval, dtype=np.float32),
            "prev_m_img_s": np.zeros(n_eval, dtype=np.float32),
            "remedial_mask": np.asarray(remedial_mask_list, dtype=bool),
            "student_index": np.asarray(student_idx_list, dtype=np.int64),
            "train_question_counts": train_counts,
        }

    # Default: XES3G5M
    if test_grouped_students is None:
        resolved_test_csv = test_csv_path or os.path.join(raw_data_dir, "kc_level", "test.csv")
        exp_count = expected_eval_count if expected_eval_count is not None else 1099197
        test_grouped_students = load_test_grouped_data(
            resolved_test_csv, expected_eval_count=exp_count
        )

    q_meta_path = os.path.join(raw_data_dir, "metadata", "questions.json")
    has_stem_img_map: Dict[int, float] = {}
    has_sol_img_map: Dict[int, float] = {}

    if os.path.exists(q_meta_path):
        img_ref_regex = re.compile(r"((?:question|analysis)_\d+-image_\d+)(?:\.png)?")
        with open(q_meta_path, "r", encoding="utf-8") as f:
            questions_raw = json.load(f)

        for qid_str, q_info in questions_raw.items():
            qid = int(qid_str)
            content = q_info.get("content", "")
            opts = q_info.get("options", {})
            opt_str = " ".join(str(v) for v in opts.values()) if isinstance(opts, dict) else ""
            analysis = q_info.get("analysis", "")

            has_stem_img_map[qid] = 1.0 if len(img_ref_regex.findall(content + " " + opt_str)) > 0 else 0.0
            has_sol_img_map[qid] = 1.0 if len(img_ref_regex.findall(analysis)) > 0 else 0.0
    elif processed_dir and os.path.exists(os.path.join(processed_dir, "mg_static_item_bank.pt")):
        bank = torch.load(os.path.join(processed_dir, "mg_static_item_bank.pt"), map_location="cpu")
        m_masks = bank.get("modality_masks", bank.get("mod_mask"))
        for qid in range(len(m_masks)):
            has_stem_img_map[qid] = float(m_masks[qid, 0].item())
            has_sol_img_map[qid] = float(m_masks[qid, 2].item())

    raw_seq_csv = train_valid_csv_path or os.path.join(raw_data_dir, "kc_level", "train_valid_sequences.csv")
    if os.path.exists(raw_seq_csv):
        train_counts = _count_train_questions_from_csv(raw_seq_csv)
    else:
        cnt_counter: Counter = Counter()
        if processed_dir:
            for f in range(5):
                fold_file = os.path.join(processed_dir, f"sequences_fold_{f}.pt")
                if os.path.exists(fold_file):
                    f_data = torch.load(fold_file, map_location="cpu")
                    valid_mask = f_data["seq_mask"]
                    cnt_counter.update(f_data["q_seq"][valid_mask].tolist())
        train_counts = dict(cnt_counter)

    targets_list = []
    q_ids_list = []
    m_img_q_list = []
    prev_m_img_s_list = []
    remedial_mask_list = []
    student_idx_list = []

    for s_idx, s in enumerate(test_grouped_students):
        all_q = s["all_questions"]
        for t in range(1, len(all_q)):
            cur_q = all_q[t]
            prev_q = all_q[t - 1]
            q_id = cur_q["q_id"]
            targets_list.append(cur_q["response"])
            q_ids_list.append(q_id)
            m_img_q_list.append(has_stem_img_map.get(q_id, 0.0))
            prev_m_img_s_list.append(has_sol_img_map.get(prev_q["q_id"], 0.0))
            remedial_mask_list.append(prev_q["response"] == 0)
            student_idx_list.append(s_idx)

    return {
        "targets": np.asarray(targets_list, dtype=np.int64),
        "q_ids": np.asarray(q_ids_list, dtype=np.int64),
        "m_img_q": np.asarray(m_img_q_list, dtype=np.float32),
        "prev_m_img_s": np.asarray(prev_m_img_s_list, dtype=np.float32),
        "remedial_mask": np.asarray(remedial_mask_list, dtype=bool),
        "student_index": np.asarray(student_idx_list, dtype=np.int64),
        "train_question_counts": train_counts,
    }
