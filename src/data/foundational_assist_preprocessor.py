"""
End-to-End 10-Step Multimodal Preprocessing Pipeline for FoundationalASSIST.

Produces a Two-Tier Storage Architecture strictly compatible with ACD-MMKTv3.2
(no epsilon_q / full multimodal) and split-aligned pyKT baselines (DKT, DKVMN,
SAKT, DeepIRT, AKT, simpleKT, QIKT, SAINT):

  Tier 1 (`data/processed/FoundationalASSIST/`):
    - `static_item_bank.pt`: RoBERTa-base token states (L_q=128, L_s=160), CLIP ViT-B/16
      7x7 spatial patches (49x768, strictly zeroed when m_img^q=0), zero solution-image
      tensor (m_img^s=0), semantic KC init embeddings [163, 768], modality masks,
      leaf KC tensors, and 15D item-invariant static context.
    - `acd_v3_aux_metadata.pt`: Letterbox masks `M_patch_q`, `patch_valid_mask`, leak-free
      5-fold 3-tier Empirical Bayes priors (`Global -> 10 CCSS Domains -> 163 node_code`),
      token-to-word maps, CCSS metadata, and image recovery status flags.

  Tier 2 (`data/processed/FoundationalASSIST/`):
    - `sequences_fold_{0..4}.pt` (80% Dev = 4,000 students, 800/fold, rare-item hill-climbing)
    - `sequences_test.pt` (20% independent Test = 1,000 students, strided L=200, S=100)
    - `test_strata_masks.pt` (29 stratified masks aligned 1-to-1 with `eval_mask` flattened)
    - `metadata_summary.json`

  pyKT-Aligned Export (`data/processed/FoundationalASSIST/pykt/`):
    - `train_valid.csv`, `test.csv`, `train_valid_sequences.csv`,
      `train_valid_sequences_quelevel.csv`, `test_quelevel.csv`, `keyid2idx.json`
"""

from __future__ import annotations

from collections import defaultdict
import json
import math
import os
from pathlib import Path
import random
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch

from src.data.foundational_assist_media import (
    build_stem_text_q,
    composite_and_letterbox_image,
    recover_problem_images,
)
from src.data.foundational_assist_vlm import (
    extract_canonical_answer,
    format_solution_text_s,
    recover_solutions_ollama,
    select_ollama_models_by_vram,
)


LOG_MAX_LAG = math.log1p(10_000_000.0)

# Canonical 10 Common Core State Standards (CCSS) domains extracted from `node_code.split(".")[1]`
CCSS_DOMAINS: Tuple[str, ...] = ("EE", "G", "NS", "SP", "NF", "MD", "RP", "NBT", "OA", "F")
CCSS_DOMAIN_TO_ID: Dict[str, int] = {d: i for i, d in enumerate(CCSS_DOMAINS)}
CCSS_DOMAIN_NAMES: Dict[str, str] = {
    "EE": "Expressions and Equations",
    "G": "Geometry",
    "NS": "The Number System",
    "SP": "Statistics and Probability",
    "NF": "Number and Operations — Fractions",
    "MD": "Measurement and Data",
    "RP": "Ratios and Proportional Relationships",
    "NBT": "Number and Operations in Base Ten",
    "OA": "Operations and Algebraic Thinking",
    "F": "Functions",
}


def _logit_safe(prob: np.ndarray, eps: float = 1e-4) -> np.ndarray:
    """Compute numerically stable logit(clip(prob, eps, 1 - eps))."""
    p = np.clip(prob.astype(np.float64), eps, 1.0 - eps)
    return np.log(p / (1.0 - p)).astype(np.float32)


def _merge_duplicate_problems(prob_df: pd.DataFrame) -> pd.DataFrame:
    """
    Deduplicate `Problems.csv` by `problem_id`.
    For non-exact duplicate rows sharing the same `problem_id` (e.g., pid=437233 with
    permuted comma-separated answer '2, 4' vs '4, 2'), keeps the lexicographically
    canonical first record deterministically.
    """
    df = prob_df.copy()
    df["problem_id"] = df["problem_id"].astype(np.int64)
    df = df.sort_values(
        by=["problem_id", "Fill-in Answers", "Multiple Choice Answers"],
        na_position="last",
        kind="mergesort",
    )
    return df.drop_duplicates(subset=["problem_id"], keep="first").reset_index(drop=True)


def _is_mcq_answer_type(ans_type: str) -> float:
    """Return 1.0 for Multiple Choice / Check All That Apply / Drop Down, else 0.0."""
    low = (ans_type or "").lower()
    if any(k in low for k in ("multiple choice", "check all", "drop down")):
        return 1.0
    return 0.0


def _problem_type_bucket(ptype: str) -> str:
    """Map raw `Problem Type` into one of 4 canonical evaluation strata keys."""
    low = (ptype or "").lower()
    if "select 1" in low:
        return "ptype_mc_single"
    if "select all" in low:
        return "ptype_mc_multi"
    if "order" in low or "sort" in low:
        return "ptype_ordering"
    return "ptype_fill_in"


class FoundationalASSISTPreprocessor:
    """
    Orchestrates the deterministic 10-step preprocessing pipeline for FoundationalASSIST.
    Supports resuming individual steps via `--steps` and CPU-only unit-test execution
    via `skip_images=True` and `skip_vlm=True`.
    """

    def __init__(self, cfg: Dict[str, Any], logger: Any = None):
        self.cfg = cfg
        self.logger = logger

        self.raw_data_dir = Path(cfg.get("raw_data_dir", "data/raw/FoundationalASSIST/Data"))
        self.data_dir = Path(cfg.get("data_dir", "data/processed/FoundationalASSIST"))
        self.features_dir = Path(cfg.get("features_dir", "data/features/FoundationalASSIST"))
        self.splits_dir = Path(cfg.get("splits_dir", "data/splits/FoundationalASSIST"))
        self.pykt_dir = Path(cfg.get("pykt_dir", str(self.data_dir / "pykt")))

        for d in (self.data_dir, self.features_dir, self.splits_dir, self.pykt_dir):
            d.mkdir(parents=True, exist_ok=True)

        self.max_seq_len = int(cfg.get("max_seq_len", 200))
        self.test_stride = int(cfg.get("test_stride", 100))
        self.max_token_len_q = int(cfg.get("max_token_len_q", 128))
        self.max_token_len_s = int(cfg.get("max_token_len_s", 160))
        self.num_patches = int(cfg.get("num_patches", 49))
        self.target_image_size = int(cfg.get("target_image_size", 224))
        self.dev_ratio = float(cfg.get("dev_ratio", 0.80))
        self.num_folds = int(cfg.get("num_folds", 5))
        self.seed = int(cfg.get("seed", 42))

        text_cfg = cfg.get("text", {})
        vis_cfg = cfg.get("vision", {})
        self.text_model_name = str(text_cfg.get("model_name", "roberta-base"))
        self.vision_model_name = str(vis_cfg.get("model_name", "openai/clip-vit-base-patch16"))
        self.d_raw_txt = int(text_cfg.get("d_raw", 768))
        self.d_raw_img = int(vis_cfg.get("d_raw", 768))

        ctt_cfg = cfg.get("ctt", {})
        self.kappa = float(ctt_cfg.get("kappa", 10.0))
        self.m_kc = float(ctt_cfg.get("m_kc", 10.0))
        self.m_item = float(ctt_cfg.get("m_item", 1.0))

        self.img_cfg = cfg.get("image_recovery", {})
        self.ollama_cfg = cfg.get("ollama", {})

    def _log(self, msg: str) -> None:
        if self.logger is not None:
            self.logger.info(msg)
        else:
            print(msg, flush=True)

    # ------------------------------------------------------------------
    # Step 1: Audit, Deduplicate, Canonicalize (163 Common Core KCs)
    # ------------------------------------------------------------------
    def run_step1_audit_and_canonicalize(self) -> Dict[str, Any]:
        """
        Clean raw CSVs, deduplicate `id` and `problem_id`, parse `end_time` safely
        with `format='mixed'` into float Unix seconds, filter null scores/timestamps,
        and merge duplicate `skill_id`s onto canonical Common Core `node_code`s.
        """
        prob_raw = pd.read_csv(self.raw_data_dir / "Problems.csv")
        skills_raw = pd.read_csv(self.raw_data_dir / "Skills.csv")
        inter_raw = pd.read_csv(self.raw_data_dir / "Interactions.csv")

        n_inter_raw = len(inter_raw)
        prob_dedup = _merge_duplicate_problems(prob_raw)

        # Deduplicate interactions by primary key `id`
        inter = inter_raw.drop_duplicates(subset=["id"], keep="first").copy()
        n_after_dedup = len(inter)

        # Drop open-ended rows without binary `discrete_score`
        inter = inter[inter["discrete_score"].notna()].copy()
        n_after_score = len(inter)

        # Parse mixed-format ISO timestamps into UTC float Unix seconds (safe across pandas 2.x [us] vs [ns])
        ts_parsed = pd.to_datetime(inter["end_time"], format="mixed", utc=True, errors="coerce")
        valid_ts_mask = ts_parsed.notna()
        inter = inter[valid_ts_mask].copy()
        ts_parsed = ts_parsed[valid_ts_mask]
        epoch = pd.Timestamp("1970-01-01", tz="UTC")
        inter["ts_sec"] = (ts_parsed - epoch).dt.total_seconds().astype(np.float64)
        n_after_ts = len(inter)

        inter["problem_id"] = inter["problem_id"].astype(np.int64)
        inter["r"] = inter["discrete_score"].astype(np.int64)
        inter["hint_count"] = inter["hint_count"].fillna(0).astype(np.int64)
        inter["saw_answer"] = inter["saw_answer"].fillna(False).astype(bool)

        # Restrict canonical problem bank to problems that appear in valid interactions
        valid_pids = sorted(inter["problem_id"].unique().tolist())
        pid_to_qid = {int(pid): i for i, pid in enumerate(valid_pids)}
        inter["q_id"] = inter["problem_id"].map(pid_to_qid).astype(np.int64)

        prob_valid = prob_dedup[prob_dedup["problem_id"].isin(pid_to_qid)].copy()
        prob_valid["q_id"] = prob_valid["problem_id"].map(pid_to_qid).astype(np.int64)
        prob_valid = prob_valid.sort_values("q_id").reset_index(drop=True)

        # Canonicalize student IDs
        valid_users = sorted(inter["user_id"].astype(str).unique().tolist())
        user_to_uid = {u: i for i, u in enumerate(valid_users)}
        inter["u_id"] = inter["user_id"].astype(str).map(user_to_uid).astype(np.int64)

        # Canonicalize Problem Set IDs (for quiz_id_seq and batch_flag)
        pset_vals = sorted(prob_valid["Problem Set Id"].fillna("UNK").astype(str).unique().tolist())
        pset_to_id = {ps: i for i, ps in enumerate(pset_vals)}
        prob_valid["pset_id"] = prob_valid["Problem Set Id"].fillna("UNK").astype(str).map(pset_to_id).astype(np.int64)

        # Deterministic temporal ordering per student
        inter = inter.sort_values(["u_id", "ts_sec", "id"], kind="mergesort").reset_index(drop=True)

        # Merge duplicate skill_ids onto unique Common Core `node_code`s
        sk_valid = skills_raw[skills_raw["problem_id"].isin(pid_to_qid)].copy()
        sk_valid["node_code"] = sk_valid["node_code"].astype(str).str.strip()
        sk_valid["node_name"] = sk_valid["node_name"].astype(str).str.strip()
        sk_unique_codes = sorted(sk_valid["node_code"].unique().tolist())
        kc_code_to_id = {code: i for i, code in enumerate(sk_unique_codes)}
        code_to_name = (
            sk_valid[["node_code", "node_name"]]
            .drop_duplicates("node_code")
            .set_index("node_code")["node_name"]
            .to_dict()
        )

        kc_descriptions: List[str] = []
        kc_domain_ids: List[int] = []
        kc_grades: List[str] = []
        for code in sk_unique_codes:
            parts = code.split(".")
            grade = parts[0] if len(parts) >= 1 else "U"
            dom = parts[1] if len(parts) >= 2 and parts[1] in CCSS_DOMAIN_TO_ID else "EE"
            dom_name = CCSS_DOMAIN_NAMES.get(dom, dom)
            name = code_to_name.get(code, code)
            desc = f"Mathematics Curriculum | Grade {grade} | Domain: {dom_name} ({dom}) | Standard {code}: {name}"
            kc_descriptions.append(desc)
            kc_domain_ids.append(CCSS_DOMAIN_TO_ID[dom])
            kc_grades.append(grade)

        # Map each canonical q_id to sorted unique leaf KC IDs (deduplicating repeated node_codes)
        qid_to_kcs: List[List[int]] = [[] for _ in range(len(valid_pids))]
        qid_to_codes: List[List[str]] = [[] for _ in range(len(valid_pids))]
        for pid, grp in sk_valid.groupby("problem_id"):
            qid = pid_to_qid[int(pid)]
            codes = sorted(grp["node_code"].unique().tolist())
            qid_to_codes[qid] = codes
            qid_to_kcs[qid] = [kc_code_to_id[c] for c in codes]

        max_leaf_kcs = max(len(kcs) for kcs in qid_to_kcs) if qid_to_kcs else 1

        # Compute exact dt == 0 rate for audit
        dt_vals = inter.groupby("u_id")["ts_sec"].diff()
        zero_dt_rate = float((dt_vals == 0.0).mean()) if dt_vals.notna().any() else 0.0

        audit_stats = {
            "raw_interactions": int(n_inter_raw),
            "after_id_dedup": int(n_after_dedup),
            "removed_duplicate_ids": int(n_inter_raw - n_after_dedup),
            "after_nonnull_score": int(n_after_score),
            "removed_null_score": int(n_after_dedup - n_after_score),
            "after_nonnull_timestamp": int(n_after_ts),
            "removed_null_timestamp": int(n_after_score - n_after_ts),
            "num_users": len(valid_users),
            "num_questions": len(valid_pids),
            "num_problems_raw_unique": int(prob_dedup["problem_id"].nunique()),
            "num_kcs": len(sk_unique_codes),
            "num_raw_skill_ids": int(sk_valid["skill_id"].nunique()),
            "num_domains": len(CCSS_DOMAINS),
            "max_leaf_kcs": int(max_leaf_kcs),
            "mean_accuracy": float(inter["r"].mean()),
            "zero_dt_rate": zero_dt_rate,
            "median_dt_sec": float(dt_vals.median()) if dt_vals.notna().any() else 0.0,
        }
        self._log(
            f"[Step 1] Clean interactions={n_after_ts:,} | users={audit_stats['num_users']:,} | "
            f"questions={audit_stats['num_questions']:,} | KCs={audit_stats['num_kcs']} "
            f"(merged from {audit_stats['num_raw_skill_ids']} skill_ids) | "
            f"max_leaf_kcs={max_leaf_kcs} | acc={audit_stats['mean_accuracy']:.4f} | "
            f"dt==0 rate={zero_dt_rate:.5f}"
        )

        # Persist canonical tables under splits/features for resumable step execution
        inter[["u_id", "q_id", "problem_id", "r", "ts_sec", "id", "hint_count", "saw_answer"]].to_parquet(
            self.splits_dir / "clean_interactions.parquet", index=False
        ) if _has_pyarrow() else inter[
            ["u_id", "q_id", "problem_id", "r", "ts_sec", "id", "hint_count", "saw_answer"]
        ].to_pickle(self.splits_dir / "clean_interactions.pkl")
        prob_valid.to_pickle(self.splits_dir / "clean_problems.pkl")

        meta_step1 = {
            "audit": audit_stats,
            "pid_to_qid": {str(k): int(v) for k, v in pid_to_qid.items()},
            "kc_code_to_id": kc_code_to_id,
            "id_to_kc_code": sk_unique_codes,
            "kc_descriptions": kc_descriptions,
            "kc_domain_ids": kc_domain_ids,
            "kc_grades": kc_grades,
            "qid_to_kcs": qid_to_kcs,
            "qid_to_codes": qid_to_codes,
            "pset_to_id": pset_to_id,
        }
        with open(self.features_dir / "step1_canonical_meta.json", "w", encoding="utf-8") as f:
            json.dump(meta_step1, f, indent=2, ensure_ascii=False)
        return meta_step1

    def _load_step1(self) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, Any]]:
        meta_path = self.features_dir / "step1_canonical_meta.json"
        if not meta_path.exists():
            meta = self.run_step1_audit_and_canonicalize()
        else:
            with open(meta_path, "r", encoding="utf-8") as f:
                meta = json.load(f)
        pq_path = self.splits_dir / "clean_interactions.parquet"
        pkl_path = self.splits_dir / "clean_interactions.pkl"
        if pq_path.exists():
            inter = pd.read_parquet(pq_path)
        else:
            inter = pd.read_pickle(pkl_path)
        prob = pd.read_pickle(self.splits_dir / "clean_problems.pkl")
        return inter, prob, meta

    # ------------------------------------------------------------------
    # Step 2: Clean HTML/MathML/Wiris -> Leak-Free Stem Text T_q
    # ------------------------------------------------------------------
    def run_step2_build_stem_texts(self, tokenizer: Any = None) -> List[Dict[str, Any]]:
        """Build leak-free stem texts T_q, canonical answers, and extracted real image URLs."""
        _, prob, meta = self._load_step1()
        qid_to_kcs = meta["qid_to_kcs"]
        qid_to_codes = meta["qid_to_codes"]
        kc_domain_ids = meta["kc_domain_ids"]
        kc_grades = meta["kc_grades"]
        kc_descriptions = meta["kc_descriptions"]

        records: List[Dict[str, Any]] = []
        for _, row in prob.iterrows():
            qid = int(row["q_id"])
            kcs = qid_to_kcs[qid]
            codes = qid_to_codes[qid]
            primary_kc = kcs[0] if kcs else 0
            dom_id = kc_domain_ids[primary_kc] if kcs else 0
            dom_code = CCSS_DOMAINS[dom_id]
            grade_val = kc_grades[primary_kc] if kcs else "U"
            cc_meta = {
                "grade_label": f"G{grade_val}",
                "domain_name": CCSS_DOMAIN_NAMES.get(dom_code, dom_code),
                "standards_str": ", ".join(codes) if codes else "General",
            }
            row_dict = row.to_dict()
            stem_q, imgs = build_stem_text_q(
                row_dict, cc_meta, tokenizer=tokenizer, max_tokens=self.max_token_len_q
            )
            canon_ans, distractors = extract_canonical_answer(row_dict)
            records.append(
                {
                    "q_id": qid,
                    "problem_id": int(row["problem_id"]),
                    "pset_id": int(row["pset_id"]),
                    "problem_type": str(row.get("Problem Type", "")),
                    "answer_type": str(row.get("Answer Types", "")),
                    "is_mcq": _is_mcq_answer_type(str(row.get("Answer Types", ""))),
                    "cc_desc": kc_descriptions[primary_kc] if kcs else "Mathematics",
                    "stem_text_q": stem_q,
                    "canonical_answer": canon_ans,
                    "distractors": distractors,
                    "images": imgs,
                    "has_img_tag": len(imgs) > 0,
                    "m_img_q": 0.0,
                    "img_recovery_status": "pure_text" if not imgs else "pending",
                    "composite_image_path": None,
                }
            )

        out_path = self.features_dir / "stem_texts_q.jsonl"
        with open(out_path, "w", encoding="utf-8") as f:
            for rec in records:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")

        n_img = sum(1 for r in records if r["has_img_tag"])
        self._log(
            f"[Step 2] Built {len(records)} leak-free stem texts T_q | "
            f"problems with real <img> tags: {n_img} ({n_img / max(1, len(records)):.2%})"
        )
        return records

    def _load_step2(self) -> List[Dict[str, Any]]:
        path = self.features_dir / "stem_texts_q.jsonl"
        if not path.exists():
            return self.run_step2_build_stem_texts()
        records: List[Dict[str, Any]] = []
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    records.append(json.loads(line))
        records.sort(key=lambda r: int(r["q_id"]))
        return records

    def _save_step2(self, records: List[Dict[str, Any]]) -> None:
        out_path = self.features_dir / "stem_texts_q.jsonl"
        with open(out_path, "w", encoding="utf-8") as f:
            for rec in records:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    # ------------------------------------------------------------------
    # Step 3: Multi-Host Image Recovery & 4-Tier Verification
    # ------------------------------------------------------------------
    def run_step3_recover_images(
        self,
        max_workers: Optional[int] = None,
        skip_images: bool = False,
        drive_backup_fn: Optional[Callable[[], None]] = None,
    ) -> Dict[str, Any]:
        """Download, verify (4-tier), and MD5-deduplicate real problem images."""
        records = self._load_step2()
        if skip_images:
            for rec in records:
                rec["m_img_q"] = 0.0
                rec["img_recovery_status"] = "pure_text" if not rec["has_img_tag"] else "missing_all"
                rec["recovered_paths"] = []
            self._save_step2(records)
            audit = {
                "skipped": True,
                "problem_status_counts": {
                    "pure_text": sum(1 for r in records if r["img_recovery_status"] == "pure_text"),
                    "recovered_full": 0,
                    "recovered_partial": 0,
                    "missing_all": sum(1 for r in records if r["img_recovery_status"] == "missing_all"),
                },
            }
            with open(self.features_dir / "image_recovery_audit.json", "w", encoding="utf-8") as f:
                json.dump(audit, f, indent=2)
            self._log("[Step 3] Skipped image downloads (--skip-images).")
            return audit

        workers = int(max_workers if max_workers is not None else self.img_cfg.get("max_workers", 8))
        audit = recover_problem_images(
            problem_records=records,
            features_dir=self.features_dir,
            max_workers=workers,
            timeout=int(self.img_cfg.get("timeout_seconds", 15)),
            max_retries=int(self.img_cfg.get("max_retries", 2)),
            min_dim=int(self.img_cfg.get("min_dim", 16)),
            max_dim=int(self.img_cfg.get("max_dim", 8192)),
            min_pixel_std=float(self.img_cfg.get("min_pixel_std", 1.0)),
            drive_backup_fn=drive_backup_fn,
            logger=self.logger,
        )
        pmap = audit["problem_image_map"]
        for rec in records:
            info = pmap.get(str(rec["q_id"]), {})
            status = info.get("status", "pure_text")
            rpaths = info.get("recovered_paths", [])
            rec["img_recovery_status"] = status
            rec["recovered_paths"] = rpaths
            rec["m_img_q"] = 1.0 if (status in ("recovered_full", "recovered_partial") and rpaths) else 0.0
        self._save_step2(records)
        self._log(
            f"[Step 3] Verified URLs: {audit['verified_ok_urls']}/{audit['total_unique_urls']} | "
            f"Problem status counts: {audit['problem_status_counts']}"
        )
        return audit

    # ------------------------------------------------------------------
    # Step 4: Answer-Anchored Solution Recovery (T_s) via Ollama
    # ------------------------------------------------------------------
    def run_step4_recover_solutions(
        self,
        vlm_model: Optional[str] = None,
        llm_model: Optional[str] = None,
        workers: Optional[int] = None,
        skip_vlm: bool = False,
        drive_backup_fn: Optional[Callable[[], None]] = None,
    ) -> Dict[str, Any]:
        """Generate and verify answer-anchored solutions T_s via parallel Ollama."""
        records = self._load_step2()
        if skip_vlm:
            jsonl_path = self.features_dir / "solutions_s.jsonl"
            with open(jsonl_path, "w", encoding="utf-8") as f:
                for rec in records:
                    steps = (
                        f"Using {rec['cc_desc']}, apply the appropriate mathematical procedure "
                        f"for this {rec['answer_type'].lower()} problem to arrive at {rec['canonical_answer']}."
                    )
                    misc = "Watch for sign errors, unit mismatches, or applying an unrelated formula."
                    item = {
                        "q_id": int(rec["q_id"]),
                        "problem_id": int(rec["problem_id"]),
                        "canonical_answer": rec["canonical_answer"],
                        "steps": steps,
                        "misconceptions": misc,
                        "solution_text_s": format_solution_text_s(rec["canonical_answer"], steps, misc),
                        "source": "skipped_placeholder",
                        "model": "none",
                        "verified": False,
                        "verify_reason": "skip_vlm_flag",
                    }
                    f.write(json.dumps(item, ensure_ascii=False) + "\n")
            audit = {"skipped": True, "total_problems": len(records)}
            with open(self.features_dir / "solution_recovery_audit.json", "w", encoding="utf-8") as f:
                json.dump(audit, f, indent=2)
            self._log("[Step 4] Skipped Ollama VLM/LLM solution recovery (--skip-vlm).")
            return audit

        # Auto-select model pair from CUDA VRAM if not explicitly passed
        if not vlm_model or not llm_model:
            vram_gb = 0.0
            if torch.cuda.is_available():
                vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
            auto_vlm, auto_llm = select_ollama_models_by_vram(vram_gb)
            vlm_model = vlm_model or auto_vlm
            llm_model = llm_model or auto_llm

        audit = recover_solutions_ollama(
            problem_records=records,
            features_dir=self.features_dir,
            ollama_url=str(self.ollama_cfg.get("ollama_url", "http://127.0.0.1:11434/api/generate")),
            vlm_model=vlm_model,
            llm_model=llm_model,
            workers=int(workers if workers is not None else self.ollama_cfg.get("num_parallel", 4)),
            timeout=int(self.ollama_cfg.get("timeout_seconds", 180)),
            drive_backup_fn=drive_backup_fn,
            backup_every=int(self.ollama_cfg.get("backup_every", 200)),
            logger=self.logger,
        )
        self._log(
            f"[Step 4] Solutions complete: {audit['verified_count']}/{audit['total_problems']} verified "
            f"(pass_rate={audit['pass_rate']:.2%}, sources={audit['source_counts']})"
        )
        return audit

    # ------------------------------------------------------------------
    # Step 5: Composite Multi-Images, Letterbox 224x224 & M_patch_q (7x7)
    # ------------------------------------------------------------------
    def run_step5_letterbox_images(self) -> Tuple[np.ndarray, np.ndarray]:
        """Composite multi-image problems onto 224x224 Letterbox PNGs and build `M_patch_q`."""
        records = self._load_step2()
        num_q = len(records)
        comp_dir = self.features_dir / "stem_224"
        comp_dir.mkdir(parents=True, exist_ok=True)

        patch_valid = np.ones((num_q, self.num_patches), dtype=bool)
        m_patch_q = np.zeros((num_q, self.num_patches), dtype=np.float32)
        img_meta: Dict[str, Any] = {}

        n_comp = 0
        for rec in records:
            qid = int(rec["q_id"])
            rpaths = [Path(p) for p in rec.get("recovered_paths", []) if Path(p).exists()]
            if rec.get("m_img_q", 0.0) > 0.5 and rpaths:
                out_png = comp_dir / f"q_{qid:04d}.png"
                valid_mask, m_mask, meta_one = composite_and_letterbox_image(
                    image_paths=rpaths,
                    out_path=out_png,
                    target_size=self.target_image_size,
                    grid_size=7,
                )
                patch_valid[qid] = valid_mask
                m_patch_q[qid] = m_mask
                rec["composite_image_path"] = str(out_png)
                img_meta[str(qid)] = meta_one
                n_comp += 1
            else:
                rec["m_img_q"] = 0.0
                rec["composite_image_path"] = None
                patch_valid[qid] = True
                m_patch_q[qid] = 0.0

        self._save_step2(records)
        np.save(self.features_dir / "patch_valid_mask.npy", patch_valid)
        np.save(self.features_dir / "M_patch_q.npy", m_patch_q)
        with open(self.features_dir / "letterbox_meta.json", "w", encoding="utf-8") as f:
            json.dump(img_meta, f, indent=2)
        self._log(f"[Step 5] Built Letterbox 224x224 & 7x7 M_patch_q masks for {n_comp}/{num_q} visual problems.")
        return patch_valid, m_patch_q

    # ------------------------------------------------------------------
    # Step 6: Offline Frozen Feature Extraction (RoBERTa-base + CLIP ViT-B/16)
    # ------------------------------------------------------------------
    def run_step6_extract_embeddings(
        self,
        text_batch_size: int = 32,
        img_batch_size: int = 32,
        device: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Extract frozen `roberta-base` token states, KC embeddings, and `CLIP ViT-B/16` 7x7 patches."""
        from transformers import AutoModel, AutoTokenizer, CLIPProcessor, CLIPVisionModel
        from PIL import Image

        records = self._load_step2()
        _, _, meta = self._load_step1()
        num_q = len(records)
        kc_descriptions = meta["kc_descriptions"]

        sol_map: Dict[int, str] = {}
        sol_path = self.features_dir / "solutions_s.jsonl"
        if sol_path.exists():
            with open(sol_path, "r", encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        item = json.loads(line)
                        sol_map[int(item["q_id"])] = str(item["solution_text_s"])

        exec_dev = torch.device(
            device or ("cuda" if torch.cuda.is_available() else "cpu")
        )
        self._log(f"[Step 6] Extracting frozen RoBERTa & CLIP features on {exec_dev}...")

        # --- Text Encoder: RoBERTa-base ---
        tokenizer = AutoTokenizer.from_pretrained(self.text_model_name)
        text_model = AutoModel.from_pretrained(self.text_model_name).to(exec_dev)
        text_model.eval()

        def _encode_texts(texts: List[str], max_len: int) -> Tuple[torch.Tensor, torch.Tensor, List[List[str]]]:
            n = len(texts)
            embs = torch.zeros((n, max_len, self.d_raw_txt), dtype=torch.float16)
            masks = torch.zeros((n, max_len), dtype=torch.bool)
            tok_words: List[List[str]] = []
            with torch.no_grad():
                for start in range(0, n, text_batch_size):
                    end = min(start + text_batch_size, n)
                    batch_txts = texts[start:end]
                    enc = tokenizer(
                        batch_txts,
                        padding="max_length",
                        truncation=True,
                        max_length=max_len,
                        return_tensors="pt",
                    )
                    input_ids = enc["input_ids"].to(exec_dev)
                    attn_mask = enc["attention_mask"].to(exec_dev)
                    out = text_model(input_ids=input_ids, attention_mask=attn_mask)
                    hidden = out.last_hidden_state.to(torch.float16).cpu()
                    mask_cpu = attn_mask.bool().cpu()
                    embs[start:end] = hidden
                    masks[start:end] = mask_cpu
                    for bi in range(end - start):
                        ids_row = enc["input_ids"][bi].tolist()
                        toks = tokenizer.convert_ids_to_tokens(ids_row)
                        # Verify 1-to-1 alignment with attention mask
                        assert len(toks) == max_len
                        tok_words.append(toks)
            return embs, masks, tok_words

        texts_q = [r["stem_text_q"] for r in records]
        texts_s = [
            sol_map.get(int(r["q_id"]), format_solution_text_s(r["canonical_answer"], r["cc_desc"], ""))
            for r in records
        ]

        E_txt_q, mask_txt_q, tok_q = _encode_texts(texts_q, self.max_token_len_q)
        E_txt_s, mask_txt_s, tok_s = _encode_texts(texts_s, self.max_token_len_s)

        # Encode hierarchical CCSS KC descriptions with masked mean pooling
        kc_embs_raw, kc_masks, _ = _encode_texts(kc_descriptions, 64)
        kc_m_f = kc_masks.unsqueeze(-1).float()
        kc_init_emb = (
            (kc_embs_raw.float() * kc_m_f).sum(dim=1) / kc_m_f.sum(dim=1).clamp(min=1e-8)
        ).to(torch.float32)

        del text_model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        # --- Vision Encoder: CLIP ViT-B/16 (14x14 -> 2x2 AvgPool -> 7x7 = 49 patches) ---
        E_img_q = torch.zeros((num_q, self.num_patches, self.d_raw_img), dtype=torch.float16)
        E_img_s = torch.zeros((num_q, self.d_raw_img), dtype=torch.float16)

        vis_indices = [
            i for i, r in enumerate(records)
            if r.get("m_img_q", 0.0) > 0.5 and r.get("composite_image_path") and Path(r["composite_image_path"]).exists()
        ]
        if vis_indices:
            clip_proc = CLIPProcessor.from_pretrained(self.vision_model_name)
            clip_model = CLIPVisionModel.from_pretrained(self.vision_model_name).to(exec_dev)
            clip_model.eval()
            with torch.no_grad():
                for start in range(0, len(vis_indices), img_batch_size):
                    end = min(start + img_batch_size, len(vis_indices))
                    batch_idxs = vis_indices[start:end]
                    pil_list = [Image.open(records[i]["composite_image_path"]).convert("RGB") for i in batch_idxs]
                    inputs = clip_proc(images=pil_list, return_tensors="pt")
                    pv = inputs["pixel_values"].to(exec_dev)
                    out = clip_model(pixel_values=pv)
                    # Drop [CLS] token (index 0) -> 196 patches (14x14) -> 2x2 avg pool -> 49 patches (7x7)
                    patches = out.last_hidden_state[:, 1:, :]
                    bsz, _, dim = patches.shape
                    grid14 = patches.view(bsz, 14, 14, dim).permute(0, 3, 1, 2)
                    grid7 = torch.nn.functional.avg_pool2d(grid14, kernel_size=2, stride=2)
                    patches49 = grid7.permute(0, 2, 3, 1).reshape(bsz, self.num_patches, dim)
                    patches49_fp16 = patches49.to(torch.float16).cpu()
                    for bi, qid in enumerate(batch_idxs):
                        E_img_q[qid] = patches49_fp16[bi]
            del clip_model
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        emb_payload = {
            "acd_E_txt_q": E_txt_q,
            "acd_mask_txt_q": mask_txt_q,
            "acd_E_txt_s": E_txt_s,
            "acd_mask_txt_s": mask_txt_s,
            "acd_E_img_q": E_img_q,
            "acd_E_img_s": E_img_s,
            "acd_kc_init_emb": kc_init_emb,
            "token_to_word_q": tok_q,
            "token_to_word_s": tok_s,
        }
        torch.save(emb_payload, self.features_dir / "extracted_embeddings.pt")
        self._log(
            f"[Step 6] Saved extracted embeddings | txt_q={tuple(E_txt_q.shape)} | "
            f"txt_s={tuple(E_txt_s.shape)} | img_q={tuple(E_img_q.shape)} ({len(vis_indices)} visual) | "
            f"kc_init={tuple(kc_init_emb.shape)}"
        )
        return {"num_visual_encoded": len(vis_indices)}

    # ------------------------------------------------------------------
    # Step 7: Static Item Context (15D) & Leaf KC Tensors
    # ------------------------------------------------------------------
    def run_step7_static_context(
        self,
        records: List[Dict[str, Any]],
        meta: Dict[str, Any],
        mask_txt_q: torch.Tensor,
        patch_valid_mask: np.ndarray,
    ) -> Dict[str, torch.Tensor]:
        """Build item-invariant 15D `question_static_ctx`, `modality_masks`, and leaf KC tensors."""
        num_q = len(records)
        qid_to_kcs = meta["qid_to_kcs"]
        kc_domain_ids = meta["kc_domain_ids"]
        max_leaf_kcs = max(1, int(meta["audit"]["max_leaf_kcs"]))

        leaf_kcs = torch.zeros((num_q, max_leaf_kcs), dtype=torch.int64)
        kc_mask = torch.zeros((num_q, max_leaf_kcs), dtype=torch.bool)
        modality_masks = torch.zeros((num_q, 3), dtype=torch.float32)
        static_ctx = torch.zeros((num_q, 15), dtype=torch.float32)

        active_lens = mask_txt_q.float().sum(dim=1)
        for rec in records:
            qid = int(rec["q_id"])
            kcs = qid_to_kcs[qid][:max_leaf_kcs]
            for j, k in enumerate(kcs):
                leaf_kcs[qid, j] = int(k)
                kc_mask[qid, j] = True

            m_img_q = 1.0 if rec.get("m_img_q", 0.0) > 0.5 else 0.0
            modality_masks[qid, 0] = m_img_q
            modality_masks[qid, 1] = 1.0  # 100% solution text present (recovered/anchored)
            modality_masks[qid, 2] = 0.0  # No solution images on FoundationalASSIST

            # col 0: is_mcq flag (aligns with ACDMMKTv3_2 default is_mcq_ctx_idx=0)
            static_ctx[qid, 0] = float(rec.get("is_mcq", 0.0))
            # cols 1..10: 10D CCSS Domain averaged indicator
            if kcs:
                dom_vec = np.zeros(len(CCSS_DOMAINS), dtype=np.float32)
                for k in kcs:
                    dom_vec[kc_domain_ids[int(k)]] += 1.0
                dom_vec /= float(len(kcs))
                static_ctx[qid, 1:11] = torch.from_numpy(dom_vec)
            # col 11: normalized number of leaf KCs
            static_ctx[qid, 11] = min(1.0, float(len(kcs)) / 3.0)
            # col 12: normalized stem text token length
            static_ctx[qid, 12] = min(1.0, float(active_lens[qid].item()) / float(self.max_token_len_q))
            # col 13: recovered stem image flag
            static_ctx[qid, 13] = m_img_q
            # col 14: valid patch fraction on 7x7 grid
            static_ctx[qid, 14] = float(patch_valid_mask[qid].mean()) if m_img_q > 0.5 else 0.0

        return {
            "question_leaf_kcs": leaf_kcs,
            "question_kc_mask": kc_mask,
            "modality_masks": modality_masks,
            "question_static_ctx": static_ctx,
        }

    # ------------------------------------------------------------------
    # Step 8: 80/20 Student Split, 5-Fold Rare-Item Hill Climbing & Windowing
    # ------------------------------------------------------------------
    def _stratified_split_dev_test_and_folds(
        self,
        inter: pd.DataFrame,
        num_users: int,
    ) -> Tuple[List[int], List[int], Dict[int, int]]:
        """
        Split students 80/20 (Dev/Test) on a 4x4 quantile grid of `(seq_len, mean_acc)`
        and assign Dev students to 5 stratified folds optimized via hill-climbing swaps
        so rare questions (Dev freq <= 15) are maximally represented in every 4-fold train set.
        """
        rng = random.Random(self.seed)
        stats = inter.groupby("u_id").agg(seq_len=("r", "size"), mean_acc=("r", "mean")).reindex(range(num_users))
        len_bins = pd.qcut(stats["seq_len"].rank(method="first"), q=min(4, max(1, num_users // 4)), labels=False)
        acc_bins = pd.qcut(stats["mean_acc"].rank(method="first"), q=min(4, max(1, num_users // 4)), labels=False)

        strata: Dict[Tuple[int, int], List[int]] = defaultdict(list)
        for u in range(num_users):
            key = (int(len_bins.iloc[u]), int(acc_bins.iloc[u]))
            strata[key].append(u)

        dev_users: List[int] = []
        test_users: List[int] = []
        for key in sorted(strata.keys()):
            group = list(strata[key])
            rng.shuffle(group)
            n_test = max(1, int(round(len(group) * (1.0 - self.dev_ratio)))) if len(group) >= 5 else 0
            test_users.extend(group[:n_test])
            dev_users.extend(group[n_test:])

        # Enforce exact rounded 20% target count if minor rounding drift occurred
        target_test = int(round(num_users * (1.0 - self.dev_ratio)))
        if len(test_users) > target_test:
            extra = test_users[target_test:]
            test_users = test_users[:target_test]
            dev_users.extend(extra)
        elif len(test_users) < target_test and len(dev_users) > (target_test - len(test_users)):
            need = target_test - len(test_users)
            test_users.extend(dev_users[-need:])
            dev_users = dev_users[:-need]

        dev_users = sorted(dev_users)
        test_users = sorted(test_users)

        # Assign Dev students round-robin per stratum across 5 folds
        dev_set = set(dev_users)
        uid_to_fold: Dict[int, int] = {}
        dev_strata: Dict[Tuple[int, int], List[int]] = defaultdict(list)
        fold_cursor = 0
        for key in sorted(strata.keys()):
            members = [u for u in strata[key] if u in dev_set]
            rng.shuffle(members)
            dev_strata[key] = members
            for u in members:
                uid_to_fold[u] = fold_cursor % self.num_folds
                fold_cursor += 1

        # Hill-climbing swaps for rare questions (Dev frequency <= 15) across folds
        dev_inter = inter[inter["u_id"].isin(dev_set)]
        q_counts = dev_inter["q_id"].value_counts()
        rare_qs = set(q_counts[q_counts <= 15].index.tolist())
        if rare_qs:
            u_rare_qs: Dict[int, set] = defaultdict(set)
            for u, q in zip(dev_inter["u_id"].tolist(), dev_inter["q_id"].tolist()):
                if q in rare_qs:
                    u_rare_qs[int(u)].add(int(q))

            fold_q_cnt: List[Dict[int, int]] = [defaultdict(int) for _ in range(self.num_folds)]
            for u, qs in u_rare_qs.items():
                f_u = uid_to_fold[u]
                for q in qs:
                    fold_q_cnt[f_u][q] += 1

            def _spread_score(f_a: int, f_b: int, q_set: set) -> int:
                # Reward increasing distinct folds containing each rare question
                score = 0
                for q in q_set:
                    ca, cb = fold_q_cnt[f_a][q], fold_q_cnt[f_b][q]
                    if ca > 1 and cb == 0:
                        score += 1
                return score

            for key, members in dev_strata.items():
                if len(members) < 2:
                    continue
                for u_a in members:
                    qs_a = u_rare_qs.get(u_a)
                    if not qs_a:
                        continue
                    f_a = uid_to_fold[u_a]
                    best_u = None
                    best_gain = 0
                    for u_b in members:
                        f_b = uid_to_fold[u_b]
                        if f_b == f_a:
                            continue
                        qs_b = u_rare_qs.get(u_b, set())
                        gain = _spread_score(f_a, f_b, qs_a) - _spread_score(f_a, f_b, qs_b)
                        if gain > best_gain:
                            best_gain = gain
                            best_u = u_b
                    if best_u is not None and best_gain > 0:
                        f_b = uid_to_fold[best_u]
                        qs_b = u_rare_qs.get(best_u, set())
                        for q in qs_a:
                            fold_q_cnt[f_a][q] -= 1
                            fold_q_cnt[f_b][q] += 1
                        for q in qs_b:
                            fold_q_cnt[f_b][q] -= 1
                            fold_q_cnt[f_a][q] += 1
                        uid_to_fold[u_a] = f_b
                        uid_to_fold[best_u] = f_a

        return dev_users, test_users, uid_to_fold

    def _build_windows_for_students(
        self,
        inter_df: pd.DataFrame,
        target_uids: List[int],
        qid_to_kcs: List[List[int]],
        qid_to_pset: np.ndarray,
    ) -> Dict[str, torch.Tensor]:
        """Build context-preserving strided windows (`L=200, S=100`) for ordered `target_uids`."""
        L = self.max_seq_len
        S = self.test_stride

        keys_int = ("q_seq", "r_seq", "quiz_id_seq")
        keys_bool = ("seq_mask", "loss_mask", "eval_mask")
        keys_flt = (
            "delta_t_lag",
            "norm_delta_t_lag",
            "delta_t_kc",
            "norm_delta_t_kc",
            "kc_first_flag",
            "batch_flag",
            "running_acc_prev",
        )
        rows: Dict[str, List[np.ndarray]] = {k: [] for k in keys_int + keys_bool + keys_flt}
        rows["post_diag_vec"] = []
        uid_list: List[int] = []
        ctx_start_list: List[int] = []

        grouped = inter_df.groupby("u_id", sort=False)
        log_denom_hint = math.log1p(4.0)

        for uid in sorted(target_uids):
            if uid not in grouped.groups:
                continue
            g = grouped.get_group(uid)
            q_arr = g["q_id"].to_numpy(dtype=np.int64)
            r_arr = g["r"].to_numpy(dtype=np.int64)
            t_arr = g["ts_sec"].to_numpy(dtype=np.float64)
            hc_arr = g["hint_count"].to_numpy(dtype=np.int64)
            sa_arr = g["saw_answer"].to_numpy(dtype=bool)
            T = len(q_arr)
            if T <= 1:
                continue

            pset_arr = qid_to_pset[q_arr]
            lag_arr = np.zeros(T, dtype=np.float32)
            kc_lag_arr = np.zeros(T, dtype=np.float32)
            kc_first_arr = np.ones(T, dtype=np.float32)
            batch_arr = np.zeros(T, dtype=np.float32)
            run_acc_arr = np.zeros(T, dtype=np.float32)
            post_arr = np.zeros((T, 4), dtype=np.float32)

            last_kc_time: Dict[int, float] = {}
            corr_sum = 0
            for t in range(T):
                if t > 0:
                    run_acc_arr[t] = float(corr_sum) / float(t)
                    dt_sec = max(0.0, float(t_arr[t] - t_arr[t - 1]))
                    lag_arr[t] = float(min(1.0, math.log1p(dt_sec) / LOG_MAX_LAG))
                    batch_arr[t] = 1.0 if (dt_sec == 0.0 or int(pset_arr[t]) == int(pset_arr[t - 1])) else 0.0
                corr_sum += int(r_arr[t])

                prev_dts: List[float] = []
                for k in qid_to_kcs[int(q_arr[t])]:
                    if k in last_kc_time:
                        prev_dts.append(max(0.0, float(t_arr[t] - last_kc_time[k])))
                    last_kc_time[k] = float(t_arr[t])
                if prev_dts:
                    min_dt = min(prev_dts)
                    kc_lag_arr[t] = float(min(1.0, math.log1p(min_dt) / LOG_MAX_LAG))
                    kc_first_arr[t] = 0.0

                has_hint = 1.0 if hc_arr[t] > 0 else 0.0
                hint_norm = min(1.0, math.log1p(float(max(0, hc_arr[t]))) / log_denom_hint)
                saw_ans = 1.0 if sa_arr[t] else 0.0
                support_corr = 1.0 if (r_arr[t] == 1 and (has_hint > 0 or saw_ans > 0)) else 0.0
                post_arr[t] = [has_hint, hint_norm, saw_ans, support_corr]

            # Build pyKT context-preserving strided windows
            win_specs: List[Tuple[int, int, int]] = []
            first_end = min(L, T)
            win_specs.append((0, first_end, 1))
            eval_start = first_end
            while eval_start < T:
                end = min(eval_start + S, T)
                ctx_start = max(0, end - L)
                win_specs.append((ctx_start, end, eval_start))
                eval_start = end

            for ctx_s, end, ev_s in win_specs:
                wlen = end - ctx_s
                q_w = np.zeros(L, dtype=np.int64)
                r_w = np.zeros(L, dtype=np.int64)
                ps_w = np.full(L, -1, dtype=np.int64)
                sm_w = np.zeros(L, dtype=bool)
                em_w = np.zeros(L, dtype=bool)
                lag_w = np.zeros(L, dtype=np.float32)
                kcl_w = np.zeros(L, dtype=np.float32)
                kcf_w = np.ones(L, dtype=np.float32)
                bf_w = np.zeros(L, dtype=np.float32)
                ra_w = np.zeros(L, dtype=np.float32)
                pd_w = np.zeros((L, 4), dtype=np.float32)

                q_w[:wlen] = q_arr[ctx_s:end]
                r_w[:wlen] = r_arr[ctx_s:end]
                ps_w[:wlen] = pset_arr[ctx_s:end]
                sm_w[:wlen] = True
                em_w[ev_s - ctx_s : wlen] = True
                lag_w[:wlen] = lag_arr[ctx_s:end]
                kcl_w[:wlen] = kc_lag_arr[ctx_s:end]
                kcf_w[:wlen] = kc_first_arr[ctx_s:end]
                bf_w[:wlen] = batch_arr[ctx_s:end]
                ra_w[:wlen] = run_acc_arr[ctx_s:end]
                pd_w[:wlen] = post_arr[ctx_s:end]

                rows["q_seq"].append(q_w)
                rows["r_seq"].append(r_w)
                rows["quiz_id_seq"].append(ps_w)
                rows["seq_mask"].append(sm_w)
                rows["loss_mask"].append(em_w)
                rows["eval_mask"].append(em_w)
                rows["delta_t_lag"].append(lag_w)
                rows["norm_delta_t_lag"].append(lag_w)
                rows["delta_t_kc"].append(kcl_w)
                rows["norm_delta_t_kc"].append(kcl_w)
                rows["kc_first_flag"].append(kcf_w)
                rows["batch_flag"].append(bf_w)
                rows["running_acc_prev"].append(ra_w)
                rows["post_diag_vec"].append(pd_w)
                uid_list.append(int(uid))
                ctx_start_list.append(int(ctx_s))

        out = {k: torch.from_numpy(np.stack(v, axis=0)) for k, v in rows.items()}
        out["uid_seq"] = torch.tensor(uid_list, dtype=torch.int64)
        out["context_start"] = torch.tensor(ctx_start_list, dtype=torch.int64)
        return out

    # ------------------------------------------------------------------
    # Step 9: 3-Tier Hierarchical Empirical Bayes per Fold
    # ------------------------------------------------------------------
    def run_step9_empirical_bayes_folds(
        self,
        dev_inter: pd.DataFrame,
        uid_to_fold: Dict[int, int],
        num_q: int,
        qid_to_kcs: List[List[int]],
        kc_domain_ids: List[int],
    ) -> Dict[str, torch.Tensor]:
        """
        Compute strictly leak-free 3-tier Empirical Bayes priors per fold:
            Global -> 10 CCSS Domains (m_kc=10) -> 163 leaf node_code (m_kc=10)
        and Kelley-weighted CTT item labels (`m_item=1.0`, `kappa=10.0`).
        """
        num_kcs = len(kc_domain_ids)
        num_dom = len(CCSS_DOMAINS)

        n_q_folds = np.zeros((self.num_folds, num_q), dtype=np.int64)
        d_q_folds = np.zeros((self.num_folds, num_q), dtype=np.float32)
        omega_q_folds = np.zeros((self.num_folds, num_q), dtype=np.float32)
        mu_prior_folds = np.zeros((self.num_folds, num_q), dtype=np.float32)
        mu_concept_folds = np.zeros((self.num_folds, num_q), dtype=np.float32)

        dev_folds = dev_inter["u_id"].map(uid_to_fold).to_numpy(dtype=np.int64)
        q_all = dev_inter["q_id"].to_numpy(dtype=np.int64)
        err_all = (1 - dev_inter["r"].to_numpy(dtype=np.int64)).astype(np.float64)

        for f in range(self.num_folds):
            tr_mask = dev_folds != f
            qf = q_all[tr_mask]
            ef = err_all[tr_mask]

            global_err = float(ef.mean()) if len(ef) > 0 else 0.38
            n_q = np.bincount(qf, minlength=num_q).astype(np.int64)
            e_q = np.bincount(qf, weights=ef, minlength=num_q).astype(np.float64)

            n_kc = np.zeros(num_kcs, dtype=np.float64)
            e_kc = np.zeros(num_kcs, dtype=np.float64)
            n_dom = np.zeros(num_dom, dtype=np.float64)
            e_dom = np.zeros(num_dom, dtype=np.float64)

            for qid in range(num_q):
                cnt = float(n_q[qid])
                if cnt == 0.0:
                    continue
                err_q = float(e_q[qid])
                kcs = qid_to_kcs[qid]
                for k in kcs:
                    n_kc[k] += cnt
                    e_kc[k] += err_q
                    dom = kc_domain_ids[k]
                    n_dom[dom] += cnt
                    e_dom[dom] += err_q

            d_dom = (e_dom + self.m_kc * global_err) / (n_dom + self.m_kc)
            d_kc = np.zeros(num_kcs, dtype=np.float64)
            for k in range(num_kcs):
                d_kc[k] = (e_kc[k] + self.m_kc * d_dom[kc_domain_ids[k]]) / (n_kc[k] + self.m_kc)

            mu_prior = np.zeros(num_q, dtype=np.float32)
            for qid in range(num_q):
                kcs = qid_to_kcs[qid]
                raw_p = float(np.mean([d_kc[k] for k in kcs])) if kcs else global_err
                mu_prior[qid] = float(np.clip(raw_p, 1e-4, 1.0 - 1e-4))

            d_q = np.clip(
                (e_q + self.m_item * mu_prior) / (n_q.astype(np.float64) + self.m_item),
                1e-4,
                1.0 - 1e-4,
            ).astype(np.float32)
            omega_q = (n_q.astype(np.float64) / (n_q.astype(np.float64) + self.kappa)).astype(np.float32)

            n_q_folds[f] = n_q
            d_q_folds[f] = d_q
            omega_q_folds[f] = omega_q
            mu_prior_folds[f] = mu_prior
            mu_concept_folds[f] = _logit_safe(mu_prior)

        return {
            "N_q_folds": torch.from_numpy(n_q_folds),
            "D_q_folds": torch.from_numpy(d_q_folds),
            "omega_q_folds": torch.from_numpy(omega_q_folds),
            "mu_prior_folds": torch.from_numpy(mu_prior_folds),
            "mu_concept_folds": torch.from_numpy(mu_concept_folds),
            "question_train_counts": torch.from_numpy(np.bincount(q_all, minlength=num_q).astype(np.int64)),
        }

    # ------------------------------------------------------------------
    # Step 10: Stratified Test Masks, pyKT Export & 10 Acceptance Gates
    # ------------------------------------------------------------------
    def _build_test_strata_masks(
        self,
        test_seq: Dict[str, torch.Tensor],
        records: List[Dict[str, Any]],
        n_q_fold0: np.ndarray,
        qid_to_kcs: List[List[int]],
        kc_domain_ids: List[int],
    ) -> Dict[str, np.ndarray]:
        """Build 29 boolean stratification masks aligned 1-to-1 with `test_seq['eval_mask']` flattened."""
        em = test_seq["eval_mask"].bool().numpy()
        q_seq = test_seq["q_seq"].numpy()
        r_seq = test_seq["r_seq"].numpy()
        ps_seq = test_seq["quiz_id_seq"].numpy()
        kcf_seq = test_seq["kc_first_flag"].numpy()

        n_eval = int(em.sum())
        flat_q = np.zeros(n_eval, dtype=np.int64)
        flat_prev_r = np.zeros(n_eval, dtype=np.int64)
        flat_same_ps = np.zeros(n_eval, dtype=bool)
        flat_kcf = np.zeros(n_eval, dtype=bool)

        pos = 0
        for bi in range(q_seq.shape[0]):
            ev_cols = np.where(em[bi])[0]
            for c in ev_cols:
                flat_q[pos] = q_seq[bi, c]
                if c > 0:
                    flat_prev_r[pos] = r_seq[bi, c - 1]
                    flat_same_ps[pos] = (ps_seq[bi, c] == ps_seq[bi, c - 1]) and (ps_seq[bi, c] >= 0)
                flat_kcf[pos] = bool(kcf_seq[bi, c] > 0.5)
                pos += 1

        q_status = [r.get("img_recovery_status", "pure_text") for r in records]
        q_m_img = np.array([1 if r.get("m_img_q", 0.0) > 0.5 else 0 for r in records], dtype=np.int64)
        q_ptype = [_problem_type_bucket(r.get("problem_type", "")) for r in records]
        q_nkc = np.array([len(kcs) for kcs in qid_to_kcs], dtype=np.int64)

        eval_nq = n_q_fold0[flat_q]
        masks: Dict[str, np.ndarray] = {
            "cold_start_unseen": eval_nq == 0,
            "rare_1_10": (eval_nq >= 1) & (eval_nq <= 10),
            "medium_11_100": (eval_nq >= 11) & (eval_nq <= 100),
            "popular_gt_100": eval_nq > 100,
            "img_recovered": q_m_img[flat_q] == 1,
            "img_missing_dead_url": np.array([q_status[q] == "missing_all" for q in flat_q], dtype=bool),
            "pure_text_no_img": np.array([q_status[q] == "pure_text" for q in flat_q], dtype=bool),
            "ptype_fill_in": np.array([q_ptype[q] == "ptype_fill_in" for q in flat_q], dtype=bool),
            "ptype_mc_single": np.array([q_ptype[q] == "ptype_mc_single" for q in flat_q], dtype=bool),
            "ptype_mc_multi": np.array([q_ptype[q] == "ptype_mc_multi" for q in flat_q], dtype=bool),
            "ptype_ordering": np.array([q_ptype[q] == "ptype_ordering" for q in flat_q], dtype=bool),
            "single_kc": q_nkc[flat_q] == 1,
            "multi_kc": q_nkc[flat_q] > 1,
            "post_error": flat_prev_r == 0,
            "post_correct": flat_prev_r == 1,
            "kc_first": flat_kcf,
            "kc_repeat": ~flat_kcf,
            "same_problem_set": flat_same_ps,
            "cross_problem_set": ~flat_same_ps,
        }
        for d_idx, dom in enumerate(CCSS_DOMAINS):
            q_has_dom = np.array([any(kc_domain_ids[k] == d_idx for k in kcs) for kcs in qid_to_kcs], dtype=bool)
            masks[f"domain_{dom}"] = q_has_dom[flat_q]
        return masks

    def _export_pykt_files(
        self,
        inter: pd.DataFrame,
        dev_users: List[int],
        test_users: List[int],
        uid_to_fold: Dict[int, int],
        qid_to_kcs: List[List[int]],
        meta: Dict[str, Any],
    ) -> Dict[str, Any]:
        """Export split-aligned pyKT CSVs (`kc_level` and `quelevel`) matching 1-to-1 with Tier 2."""
        grouped = inter.groupby("u_id", sort=False)
        L = self.max_seq_len

        def _unroll_student(uid: int, fold_val: int) -> Tuple[Optional[Dict[str, Any]], List[Dict[str, Any]], Optional[Dict[str, Any]]]:
            if uid not in grouped.groups:
                return None, [], None
            g = grouped.get_group(uid)
            qs = g["q_id"].to_numpy(dtype=np.int64)
            rs = g["r"].to_numpy(dtype=np.int64)
            ts_ms = np.rint(g["ts_sec"].to_numpy(dtype=np.float64) * 1000.0).astype(np.int64)
            if len(qs) <= 1:
                return None, [], None

            uq, uc, ur, uts, urep = [], [], [], [], []
            for q, r, tm in zip(qs, rs, ts_ms):
                kcs = qid_to_kcs[int(q)] or [0]
                for idx_k, kc in enumerate(kcs):
                    uq.append(str(int(q)))
                    uc.append(str(int(kc)))
                    ur.append(str(int(r)))
                    uts.append(str(int(tm)))
                    urep.append("0" if idx_k == 0 else "1")

            full_kc = {
                "fold": fold_val,
                "uid": int(uid),
                "questions": ",".join(uq),
                "concepts": ",".join(uc),
                "responses": ",".join(ur),
                "is_repeat": ",".join(urep),
                "timestamps": ",".join(uts),
            }

            # Chunked kc_level sequences (maxlen=200) for KTDataset
            chunks: List[Dict[str, Any]] = []
            for start in range(0, len(uq), L):
                end = min(start + L, len(uq))
                seg = end - start
                if seg < 2:
                    continue
                pad = L - seg
                chunks.append(
                    {
                        "fold": fold_val,
                        "uid": int(uid),
                        "questions": ",".join(uq[start:end] + ["-1"] * pad),
                        "concepts": ",".join(uc[start:end] + ["-1"] * pad),
                        "responses": ",".join(ur[start:end] + ["-1"] * pad),
                        "is_repeat": ",".join(urep[start:end] + ["-1"] * pad),
                        "timestamps": ",".join(uts[start:end] + ["-1"] * pad),
                        "selectmasks": ",".join(["1"] * seg + ["-1"] * pad),
                    }
                )

            # Question-level unpadded / padded row
            c_tokens = ["_".join(str(k) for k in (qid_to_kcs[int(q)] or [0])) for q in qs]
            que_row = {
                "fold": fold_val,
                "uid": int(uid),
                "questions": ",".join(str(int(q)) for q in qs),
                "concepts": ",".join(c_tokens),
                "responses": ",".join(str(int(r)) for r in rs),
                "timestamps": ",".join(str(int(tm)) for tm in ts_ms),
                "selectmasks": ",".join(["1"] * len(qs)),
            }
            return full_kc, chunks, que_row

        tv_full, tv_chunks, tv_que = [], [], []
        for u in sorted(dev_users):
            fk, ch, _ = _unroll_student(u, uid_to_fold[u])
            if fk is not None:
                tv_full.append(fk)
                tv_chunks.extend(ch)
            if u in grouped.groups:
                g = grouped.get_group(u)
                qs = g["q_id"].to_numpy(dtype=np.int64)
                rs = g["r"].to_numpy(dtype=np.int64)
                ts_ms = np.rint(g["ts_sec"].to_numpy(dtype=np.float64) * 1000.0).astype(np.int64)
                for start in range(0, len(qs), L):
                    end = min(start + L, len(qs))
                    seg = end - start
                    if seg < 2:
                        continue
                    pad = L - seg
                    c_tokens = ["_".join(str(k) for k in (qid_to_kcs[int(q)] or [0])) for q in qs[start:end]]
                    tv_que.append(
                        {
                            "fold": uid_to_fold[u],
                            "uid": int(u),
                            "questions": ",".join([str(int(q)) for q in qs[start:end]] + ["-1"] * pad),
                            "concepts": ",".join(c_tokens + ["-1"] * pad),
                            "responses": ",".join([str(int(r)) for r in rs[start:end]] + ["-1"] * pad),
                            "timestamps": ",".join([str(int(tm)) for tm in ts_ms[start:end]] + ["-1"] * pad),
                            "selectmasks": ",".join(["1"] * seg + ["-1"] * pad),
                        }
                    )

        te_full, te_que = [], []
        for u in sorted(test_users):
            fk, _, qr = _unroll_student(u, -1)
            if fk is not None and qr is not None:
                te_full.append(fk)
                te_que.append(qr)

        pd.DataFrame(tv_full).to_csv(self.pykt_dir / "train_valid.csv", index=False)
        pd.DataFrame(tv_chunks).to_csv(self.pykt_dir / "train_valid_sequences.csv", index=False)
        pd.DataFrame(tv_que).to_csv(self.pykt_dir / "train_valid_sequences_quelevel.csv", index=False)
        pd.DataFrame(te_full).to_csv(self.pykt_dir / "test.csv", index=False)
        pd.DataFrame(te_que).to_csv(self.pykt_dir / "test_quelevel.csv", index=False)

        keyid2idx = {
            "questions": meta["pid_to_qid"],
            "concepts": meta["kc_code_to_id"],
            "num_q": int(meta["audit"]["num_questions"]),
            "num_c": int(meta["audit"]["num_kcs"]),
        }
        with open(self.pykt_dir / "keyid2idx.json", "w", encoding="utf-8") as f:
            json.dump(keyid2idx, f, indent=2)

        return {
            "train_valid_students": len(tv_full),
            "train_valid_kc_chunks": len(tv_chunks),
            "train_valid_que_chunks": len(tv_que),
            "test_students": len(te_full),
        }

    def run_acceptance_gates(
        self,
        static_bank: Dict[str, torch.Tensor],
        aux_meta: Dict[str, Any],
        fold_seqs: Dict[int, Dict[str, torch.Tensor]],
        test_seq: Dict[str, torch.Tensor],
        strata_masks: Dict[str, np.ndarray],
        records: List[Dict[str, Any]],
        dev_users: List[int],
        test_users: List[int],
    ) -> Dict[str, bool]:
        """Execute 10 strict data-integrity acceptance gates."""
        from src.data.foundational_assist_media import _has_leakage
        from src.data.pykt_dataset import load_test_grouped_data

        gates: Dict[str, bool] = {}

        # Gate 1: Zero NaN / Inf in all numeric bank & EB tensors
        no_nan = True
        for name, t in static_bank.items():
            if isinstance(t, torch.Tensor) and t.is_floating_point():
                if not torch.isfinite(t).all():
                    no_nan = False
        for name in ("D_q_folds", "omega_q_folds", "mu_prior_folds", "mu_concept_folds"):
            if not torch.isfinite(aux_meta[name]).all():
                no_nan = False
        gates["gate_01_no_nan_inf"] = no_nan

        # Gate 2: Student-disjoint Dev / Test and 5-fold partitions
        dev_set = set(dev_users)
        test_set = set(test_users)
        fold_sets = [set(fold_seqs[f]["uid_seq"].tolist()) for f in range(self.num_folds)]
        disjoint = len(dev_set & test_set) == 0
        for i in range(self.num_folds):
            disjoint = disjoint and len(fold_sets[i] & test_set) == 0
            for j in range(i + 1, self.num_folds):
                disjoint = disjoint and len(fold_sets[i] & fold_sets[j]) == 0
        gates["gate_02_disjoint_student_splits"] = disjoint

        # Gate 3: 1-to-1 alignment between token_to_word lists and token lengths
        tok_q = aux_meta["token_to_word_q"]
        tok_s = aux_meta["token_to_word_s"]
        gates["gate_03_token_to_word_alignment"] = (
            len(tok_q) == static_bank["acd_mask_txt_q"].size(0)
            and len(tok_s) == static_bank["acd_mask_txt_s"].size(0)
            and all(len(t) == static_bank["acd_mask_txt_q"].size(1) for t in tok_q)
            and all(len(t) == static_bank["acd_mask_txt_s"].size(1) for t in tok_s)
        )

        # Gate 4: Zero answer-key leakage markers in stem texts T_q
        gates["gate_04_no_stem_answer_leakage"] = all(not _has_leakage(r["stem_text_q"]) for r in records)

        # Gate 5: Visual embeddings strictly zeroed where m_img^q == 0
        no_img_mask = static_bank["modality_masks"][:, 0] < 0.5
        gates["gate_05_zero_visual_when_masked"] = (
            True
            if not no_img_mask.any()
            else bool((static_bank["acd_E_img_q"][no_img_mask] == 0).all().item())
        )

        # Gate 6: Solution image mask strictly zero (no solution images on FoundationalASSIST)
        gates["gate_06_solution_img_mask_zero"] = bool(
            (static_bank["modality_masks"][:, 2] == 0).all().item()
            and (static_bank["acd_E_img_s"] == 0).all().item()
        )

        # Gate 7: M_patch_q has no all-masked rows and stays strictly in {0.0, -1e9}
        mp = aux_meta["M_patch_q"]
        valid_vals = ((mp == 0.0) | (mp <= -1e8)).all().item()
        has_open = (mp == 0.0).any(dim=1).all().item()
        gates["gate_07_valid_letterbox_patch_masks"] = bool(valid_vals and has_open)

        # Gate 8: Empirical Bayes probabilities strictly inside (0, 1)
        gates["gate_08_eb_bounds_valid"] = bool(
            (aux_meta["mu_prior_folds"] > 0.0).all().item()
            and (aux_meta["mu_prior_folds"] < 1.0).all().item()
            and (aux_meta["D_q_folds"] > 0.0).all().item()
            and (aux_meta["D_q_folds"] < 1.0).all().item()
            and (aux_meta["omega_q_folds"] >= 0.0).all().item()
            and (aux_meta["omega_q_folds"] < 1.0).all().item()
        )

        # Gate 9: Exact 1-to-1 alignment between sequences_test.pt[eval_mask] and pykt/test.csv
        em = test_seq["eval_mask"].bool()
        pt_q = test_seq["q_seq"][em].numpy().astype(np.int64)
        pt_r = test_seq["r_seq"][em].numpy().astype(np.int64)
        pykt_students = load_test_grouped_data(str(self.pykt_dir / "test.csv"), expected_eval_count=len(pt_q))
        pk_q, pk_r = [], []
        for s in pykt_students:
            for item in s["eval_questions"]:
                pk_q.append(int(item["q_id"]))
                pk_r.append(int(item["response"]))
        gates["gate_09_exact_pykt_test_alignment"] = (
            np.array_equal(pt_q, np.asarray(pk_q, dtype=np.int64))
            and np.array_equal(pt_r, np.asarray(pk_r, dtype=np.int64))
        )

        # Gate 10: Every strata mask has exact length equal to eval_mask.sum()
        n_eval = int(em.sum().item())
        gates["gate_10_strata_masks_aligned"] = (
            len(strata_masks) >= 28
            and all(len(v) == n_eval and v.dtype == np.bool_ for v in strata_masks.values())
        )

        failed = [k for k, ok in gates.items() if not ok]
        if failed:
            raise AssertionError(f"FoundationalASSIST acceptance gates FAILED: {failed}")
        self._log(f"[Step 10] All {len(gates)}/10 acceptance gates PASSED.")
        return gates

    # ------------------------------------------------------------------
    # Full Steps 7-10 Packaging
    # ------------------------------------------------------------------
    def run_steps7_to_10_package(
        self,
        emb_override: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Package Tier 1, Tier 2, 29 strata masks, pyKT CSVs, and verify 10 acceptance gates."""
        inter, _, meta = self._load_step1()
        records = self._load_step2()
        num_q = len(records)
        qid_to_kcs = meta["qid_to_kcs"]
        kc_domain_ids = meta["kc_domain_ids"]

        if emb_override is not None:
            emb = emb_override
        else:
            emb = torch.load(self.features_dir / "extracted_embeddings.pt", map_location="cpu", weights_only=False)

        pv_path = self.features_dir / "patch_valid_mask.npy"
        mp_path = self.features_dir / "M_patch_q.npy"
        if pv_path.exists() and mp_path.exists():
            patch_valid_mask = np.load(pv_path)
            m_patch_q = np.load(mp_path)
        else:
            patch_valid_mask = np.ones((num_q, self.num_patches), dtype=bool)
            m_patch_q = np.zeros((num_q, self.num_patches), dtype=np.float32)

        # Step 7: Static context & leaf KC tensors
        ctx_dict = self.run_step7_static_context(records, meta, emb["acd_mask_txt_q"], patch_valid_mask)
        static_bank: Dict[str, torch.Tensor] = {
            "acd_E_txt_q": emb["acd_E_txt_q"].half(),
            "acd_mask_txt_q": emb["acd_mask_txt_q"].bool(),
            "acd_E_txt_s": emb["acd_E_txt_s"].half(),
            "acd_mask_txt_s": emb["acd_mask_txt_s"].bool(),
            "acd_E_img_q": emb["acd_E_img_q"].half(),
            "acd_E_img_s": emb["acd_E_img_s"].half(),
            "acd_kc_init_emb": emb["acd_kc_init_emb"].float(),
            **ctx_dict,
        }
        # Guarantee zero visual features where m_img^q == 0
        no_img_q = static_bank["modality_masks"][:, 0] < 0.5
        if no_img_q.any():
            static_bank["acd_E_img_q"][no_img_q] = 0

        # Step 8: Split 80/20 + 5-fold rare-item optimization + context-preserving windows
        num_users = int(inter["u_id"].max()) + 1
        dev_users, test_users, uid_to_fold = self._stratified_split_dev_test_and_folds(inter, num_users)
        qid_to_pset = np.array([int(r["pset_id"]) for r in records], dtype=np.int64)

        fold_seqs: Dict[int, Dict[str, torch.Tensor]] = {}
        for f in range(self.num_folds):
            f_uids = [u for u in dev_users if uid_to_fold[u] == f]
            fold_seqs[f] = self._build_windows_for_students(inter, f_uids, qid_to_kcs, qid_to_pset)
        test_seq = self._build_windows_for_students(inter, test_users, qid_to_kcs, qid_to_pset)

        # Save split assignments for reproducibility
        with open(self.splits_dir / "student_splits.json", "w", encoding="utf-8") as f:
            json.dump(
                {
                    "seed": self.seed,
                    "dev_users": dev_users,
                    "test_users": test_users,
                    "uid_to_fold": {str(k): int(v) for k, v in uid_to_fold.items()},
                },
                f,
                indent=2,
            )

        # Step 9: 3-Tier Empirical Bayes strictly on Dev 4-fold train sets
        dev_inter = inter[inter["u_id"].isin(set(dev_users))]
        eb_dict = self.run_step9_empirical_bayes_folds(
            dev_inter=dev_inter,
            uid_to_fold=uid_to_fold,
            num_q=num_q,
            qid_to_kcs=qid_to_kcs,
            kc_domain_ids=kc_domain_ids,
        )

        # Step 10: Build strata masks, serialize Tier 1 & Tier 2, export pyKT, run gates
        strata_masks = self._build_test_strata_masks(
            test_seq=test_seq,
            records=records,
            n_q_fold0=eb_dict["N_q_folds"][0].numpy(),
            qid_to_kcs=qid_to_kcs,
            kc_domain_ids=kc_domain_ids,
        )
        pykt_summary = self._export_pykt_files(
            inter=inter,
            dev_users=dev_users,
            test_users=test_users,
            uid_to_fold=uid_to_fold,
            qid_to_kcs=qid_to_kcs,
            meta=meta,
        )

        aux_meta: Dict[str, Any] = {
            "M_patch_q": torch.from_numpy(m_patch_q.astype(np.float32)),
            "patch_valid_mask": torch.from_numpy(patch_valid_mask.astype(bool)),
            **eb_dict,
            "token_to_word_q": emb["token_to_word_q"],
            "token_to_word_s": emb["token_to_word_s"],
            "kc_descriptions": meta["kc_descriptions"],
            "kc_code_to_id": meta["kc_code_to_id"],
            "id_to_kc_code": meta["id_to_kc_code"],
            "kc_domain_ids": kc_domain_ids,
            "ccss_domains": list(CCSS_DOMAINS),
            "problem_id_to_qid": {int(k): int(v) for k, v in meta["pid_to_qid"].items()},
            "img_recovery_status": [r.get("img_recovery_status", "pure_text") for r in records],
            "d_post_diag": 4,
            "max_leaf_kcs": int(meta["audit"]["max_leaf_kcs"]),
        }

        gates = self.run_acceptance_gates(
            static_bank=static_bank,
            aux_meta=aux_meta,
            fold_seqs=fold_seqs,
            test_seq=test_seq,
            strata_masks=strata_masks,
            records=records,
            dev_users=dev_users,
            test_users=test_users,
        )

        torch.save(static_bank, self.data_dir / "static_item_bank.pt")
        torch.save(aux_meta, self.data_dir / "acd_v3_aux_metadata.pt")
        for f in range(self.num_folds):
            torch.save(fold_seqs[f], self.data_dir / f"sequences_fold_{f}.pt")
        torch.save(test_seq, self.data_dir / "sequences_test.pt")
        torch.save({k: torch.from_numpy(v) for k, v in strata_masks.items()}, self.data_dir / "test_strata_masks.pt")

        summary = {
            "dataset_name": "foundational_assist",
            "audit": meta["audit"],
            "num_dev_users": len(dev_users),
            "num_test_users": len(test_users),
            "num_test_windows": int(test_seq["q_seq"].size(0)),
            "num_test_eval_steps": int(test_seq["eval_mask"].sum().item()),
            "num_visual_recovered_problems": int((static_bank["modality_masks"][:, 0] > 0.5).sum().item()),
            "num_strata_masks": len(strata_masks),
            "strata_counts": {k: int(v.sum()) for k, v in strata_masks.items()},
            "fold_min_item_counts": [int(eb_dict["N_q_folds"][f].min().item()) for f in range(self.num_folds)],
            "fold_zero_item_counts": [int((eb_dict["N_q_folds"][f] == 0).sum().item()) for f in range(self.num_folds)],
            "pykt_export": pykt_summary,
            "acceptance_gates": gates,
        }
        with open(self.data_dir / "metadata_summary.json", "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)
        self._log(
            f"[Done] FoundationalASSIST packaged to {self.data_dir} | "
            f"test_eval_steps={summary['num_test_eval_steps']:,} | "
            f"visual_recovered={summary['num_visual_recovered_problems']}/{num_q} | "
            f"fold_unseen_q={summary['fold_zero_item_counts']}"
        )
        return summary

    def run(
        self,
        steps: Optional[List[int]] = None,
        vlm_model: Optional[str] = None,
        llm_model: Optional[str] = None,
        workers: Optional[int] = None,
        image_workers: Optional[int] = None,
        skip_images: bool = False,
        skip_vlm: bool = False,
        drive_backup_fn: Optional[Callable[[], None]] = None,
    ) -> Dict[str, Any]:
        """Run selected preprocessing steps in canonical order."""
        selected = set(steps or [1, 2, 3, 4, 5, 6, 7, 8, 9, 10])
        results: Dict[str, Any] = {}
        if 1 in selected:
            results["step1"] = self.run_step1_audit_and_canonicalize()
        if 2 in selected:
            tokenizer = None
            try:
                from transformers import AutoTokenizer
                tokenizer = AutoTokenizer.from_pretrained(self.text_model_name)
            except Exception as exc:
                self._log(f"[Step 2] Could not load tokenizer ({exc}); using char-budget fallback.")
            self.run_step2_build_stem_texts(tokenizer=tokenizer)
        if 3 in selected:
            results["step3"] = self.run_step3_recover_images(
                max_workers=image_workers, skip_images=skip_images, drive_backup_fn=drive_backup_fn
            )
        if 4 in selected:
            results["step4"] = self.run_step4_recover_solutions(
                vlm_model=vlm_model,
                llm_model=llm_model,
                workers=workers,
                skip_vlm=skip_vlm,
                drive_backup_fn=drive_backup_fn,
            )
        if 5 in selected:
            self.run_step5_letterbox_images()
        if 6 in selected:
            results["step6"] = self.run_step6_extract_embeddings()
        if selected & {7, 8, 9, 10}:
            results["package"] = self.run_steps7_to_10_package()
        return results


def _has_pyarrow() -> bool:
    try:
        import pyarrow  # noqa: F401
        return True
    except ImportError:
        return False
