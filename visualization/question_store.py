"""
Question, Solution, Knowledge Concept, and Visual Media Metadata Stores.

Provides dataset-isolated, read-only item metadata access for:
- EediQuestionStore (948 questions, 85 KCs, OCR stem/options, solutions, layout/calculator
  flags, Task 3 expert pairs, and lazy pixel-exact 224x224 letterboxed stem reconstruction).
- XES3G5MQuestionStore (7,652 questions, 1,175 KCs, Chinese questions/options/solutions,
  KC route trees, and alpha-composited white-background image serving).
"""

import ast
import io
import json
import os
import re
import tempfile
import threading
import unicodedata
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd
from PIL import Image
import torch

from src.data.eedi_preprocessor import EediTask34Preprocessor
from src.data.eedi_slide_cv import extract_no_calc_template, extract_slide_rois_and_metadata
from src.encoders.vision_encoder import letterbox_image_and_mask
from visualization.config import (
    DATASET_CONFIGS,
    EEDI_FEATURES_DIR,
    EEDI_SPLITS_DIR,
    DatasetPathsConfig,
)


IMG_REF_REGEX = re.compile(r"((?:question|analysis)_\d+-image_\d+)(?:\.png)?")
BLANK_REGEX = re.compile(r"_{2,}|（\s*）|\(\s*\)")


def _replace_img_ref(match: re.Match) -> str:
    """Replace raw XES3G5M image filename reference with [IMG_k] semantic tag."""
    idx_match = re.search(r"image_(\d+)", match.group(1))
    k = idx_match.group(1) if idx_match else "0"
    return f" [IMG_{k}] "


def _clean_xes_display_text(text: str, is_stem: bool = True) -> str:
    """Clean raw XES3G5M HTML/Unicode text while keeping inline LaTeX and [IMG_k] tags readable."""
    if not text:
        return ""
    out = unicodedata.normalize("NFKC", str(text))
    out = re.sub(r"<[^>]+>", " ", out)
    out = (
        out.replace("&nbsp;", " ")
        .replace("&gt;", ">")
        .replace("&lt;", "<")
        .replace("&amp;", "&")
    )
    out = IMG_REF_REGEX.sub(_replace_img_ref, out)
    if is_stem:
        out = BLANK_REGEX.sub(" [BLANK] ", out)
    # Normalize $$...$$ to inline $...$ for consistent KaTeX rendering
    out = re.sub(r"\$\$\s*(.*?)\s*\$\$", r"$\1$", out, flags=re.DOTALL)
    out = re.sub(r"\s+", " ", out).strip()
    return out


class EediQuestionStore:
    """
    Complete multimodal metadata and visual asset store for Eedi NeurIPS 2020 (Task 3 & 4).
    """

    def __init__(self, cfg: DatasetPathsConfig = DATASET_CONFIGS["eedi"]):
        """Load Eedi question texts, solutions, layouts, KC tree, splits, and Fold-0 priors."""
        self.cfg = cfg
        self.raw_images_dir = cfg.raw_images_dir
        self.stem_224_dir = cfg.stem_224_cache_dir
        self.stem_224_dir.mkdir(parents=True, exist_ok=True)
        self._img_lock = threading.Lock()
        self._ref_calc_template: Optional[Any] = None

        # Load auxiliary metadata & lightweight MG item bank
        aux = torch.load(cfg.aux_metadata_path, map_location="cpu", weights_only=False)
        mg_bank = torch.load(cfg.mg_item_bank_path, map_location="cpu", weights_only=False)

        self.dup_to_rep: Dict[int, int] = {
            int(k): int(v) for k, v in aux.get("question_duplicate_groups", {}).items()
        }
        self.correct_answer_idx: List[int] = [int(x) for x in mg_bank["correct_answer_idx"].tolist()]
        self.modality_masks = mg_bank["modality_masks"].numpy()
        self.question_leaf_kcs = mg_bank["question_leaf_kcs"].numpy()
        self.question_kc_mask = mg_bank["question_kc_mask"].numpy()

        self.M_patch_q = aux["M_patch_q"].numpy()
        self.patch_valid_mask = aux["patch_valid_mask"].numpy()
        self.image_meta_q: List[Dict[str, Any]] = aux["image_meta_q"]
        self.token_to_word_q: List[List[str]] = aux["token_to_word_q"]
        self.token_to_word_s: List[List[str]] = aux["token_to_word_s"]
        self.n_q_fold0 = aux["N_q_folds"][0].numpy()
        self.d_q_fold0 = aux["D_q_folds"][0].numpy()
        self.mu_prior_fold0 = aux["mu_prior_folds"][0].numpy()
        self.mu_concept_fold0 = aux["mu_concept_folds"][0].numpy()
        self.dom_distractor_fold0 = aux["fold_dominant_distractor"][0].numpy()
        self.distractor_entropy_fold0 = aux["fold_distractor_entropy"][0].numpy()
        self.kc_id_to_raw: Dict[int, int] = {int(k): int(v) for k, v in aux["kc_id_to_raw"].items()}
        self.raw_to_kc_id: Dict[int, int] = {int(k): int(v) for k, v in aux["raw_to_kc_id"].items()}
        self.kc_descriptions: List[str] = aux["kc_descriptions"]

        # Map Task 3 expert pairs by involved question ID
        self.task3_pairs_by_qid: Dict[int, List[Dict[str, Any]]] = {}
        for pair in aux.get("task3_expert_pairs", []):
            left_q = int(pair["left"])
            right_q = int(pair["right"])
            self.task3_pairs_by_qid.setdefault(left_q, []).append(pair)
            self.task3_pairs_by_qid.setdefault(right_q, []).append(pair)

        # Load student public/private splits
        with open(EEDI_SPLITS_DIR / "test_public_uids.json", "r", encoding="utf-8") as f:
            self.public_uids = {int(u) for u in json.load(f)}
        with open(EEDI_SPLITS_DIR / "test_private_uids.json", "r", encoding="utf-8") as f:
            self.private_uids = {int(u) for u in json.load(f)}

        # Load OCR texts and answer-anchored solutions (947 unique qids)
        self.ocr_by_qid: Dict[int, Dict[str, Any]] = {}
        with open(EEDI_FEATURES_DIR / "ocr_texts_q.jsonl", "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    rec = json.loads(line)
                    self.ocr_by_qid[int(rec["qid"])] = rec

        self.sol_by_qid: Dict[int, Dict[str, Any]] = {}
        with open(EEDI_FEATURES_DIR / "solutions_s.jsonl", "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    rec = json.loads(line)
                    self.sol_by_qid[int(rec["qid"])] = rec

        with open(EEDI_FEATURES_DIR / "layout_inventory.json", "r", encoding="utf-8") as f:
            raw_inv = json.load(f)
        self.layout_by_qid: Dict[int, Dict[str, Any]] = {int(k): v for k, v in raw_inv.items()}

        # Build subject hierarchy map
        subj_df = pd.read_csv(cfg.raw_dir / "metadata" / "subject_metadata.csv")
        self.subj_lookup: Dict[int, Dict[str, Any]] = subj_df.set_index("SubjectId").to_dict("index")
        q_meta_df = pd.read_csv(cfg.raw_dir / "metadata" / "question_metadata_task_3_4.csv")
        self.q_raw_subjects: Dict[int, List[int]] = {
            int(row["QuestionId"]): [int(x) for x in ast.literal_eval(str(row["SubjectId"]))]
            for _, row in q_meta_df.iterrows()
        }

        # Prebuild structured KC info per kc_id (0..84)
        self.kc_info: Dict[int, Dict[str, Any]] = {}
        for kc_id, raw_id in self.kc_id_to_raw.items():
            node = self.subj_lookup.get(raw_id, {})
            name = str(node.get("Name", f"KC_{kc_id}")).strip()
            lvl = int(node.get("Level", 3))
            route_parts = self._build_subject_lineage(raw_id)
            self.kc_info[kc_id] = {
                "kc_id": kc_id,
                "raw_id": raw_id,
                "level": lvl,
                "name": name,
                "name_en": name,
                "route": " → ".join(route_parts),
                "route_parts": route_parts,
            }

    def _build_subject_lineage(self, raw_subject_id: int) -> List[str]:
        """Traverse ParentId pointers in subject_metadata.csv from root to target subject."""
        parts: List[str] = []
        cur: Optional[int] = raw_subject_id
        seen = set()
        while cur is not None and cur in self.subj_lookup and cur not in seen:
            seen.add(cur)
            node = self.subj_lookup[cur]
            parts.append(str(node["Name"]).strip())
            parent = node.get("ParentId")
            cur = int(parent) if pd.notna(parent) else None
        parts.reverse()
        return parts

    def get_student_split(self, uid: int) -> str:
        """Return 'public', 'private', or 'train' for an Eedi student UID."""
        if uid in self.public_uids:
            return "public"
        if uid in self.private_uids:
            return "private"
        return "train"

    def resolve_rep_qid(self, qid: int) -> int:
        """Resolve MD5-duplicate question IDs (e.g., 812 -> 220) to canonical representative."""
        return self.dup_to_rep.get(int(qid), int(qid))

    def get_question_kcs(self, qid: int) -> List[Dict[str, Any]]:
        """Return ordered leaf KC dictionaries with hierarchical paths for a question."""
        kcs: List[Dict[str, Any]] = []
        mask = self.question_kc_mask[qid]
        ids = self.question_leaf_kcs[qid]
        for valid, kid in zip(mask, ids):
            if bool(valid):
                kcs.append(dict(self.kc_info[int(kid)]))
        return kcs

    def get_question_preview(self, qid: int) -> Dict[str, Any]:
        """Lightweight summary of a question for history attribution cards."""
        qid = int(qid)
        rep = self.resolve_rep_qid(qid)
        ocr = self.ocr_by_qid.get(rep, {})
        kcs = self.get_question_kcs(qid)
        stem = str(ocr.get("stem_text", ""))
        return {
            "qid": qid,
            "rep_qid": rep,
            "stem_preview": stem[:160] + ("..." if len(stem) > 160 else ""),
            "stem_preview_en": stem[:160] + ("..." if len(stem) > 160 else ""),
            "has_stem_image": bool(self.modality_masks[qid, 0] > 0.5),
            "kcs": kcs,
        }

    def get_question_detail(self, qid: int) -> Dict[str, Any]:
        """Return complete question, options, solution, KCs, layout, and Fold-0 stats."""
        qid = int(qid)
        rep = self.resolve_rep_qid(qid)
        ocr = self.ocr_by_qid.get(rep, {})
        sol = self.sol_by_qid.get(rep, {})
        imeta = self.image_meta_q[qid] if qid < len(self.image_meta_q) else {}
        lmeta = self.layout_by_qid.get(qid, self.layout_by_qid.get(rep, {}))

        correct_idx = self.correct_answer_idx[qid]
        letters = ["A", "B", "C", "D"]
        correct_letter = letters[correct_idx] if 0 <= correct_idx < 4 else "?"
        dom_dist_idx = int(self.dom_distractor_fold0[qid])
        dom_dist_letter = letters[dom_dist_idx] if 0 <= dom_dist_idx < 4 else None

        kcs = self.get_question_kcs(qid)
        options_dict = ocr.get("options", {})
        options_list = [
            {
                "key": letter,
                "idx": i,
                "text": str(options_dict.get(letter, "")),
                "is_correct": i == correct_idx,
                "is_dominant_distractor": i == dom_dist_idx and i != correct_idx,
                "is_visual_option": bool(str(options_dict.get(letter, "")).startswith("[VISUAL_DIAGRAM_OPTION_")),
            }
            for i, letter in enumerate(letters)
        ]

        has_stem_img = bool(self.modality_masks[qid, 0] > 0.5)
        expert_pairs = []
        for pair in self.task3_pairs_by_qid.get(qid, []):
            other = pair["right"] if pair["left"] == qid else pair["left"]
            preferred_this = (
                (pair["consensus_pref"] == 1 and pair["left"] == qid)
                or (pair["consensus_pref"] == 2 and pair["right"] == qid)
            )
            expert_pairs.append({
                "split": pair["split"],
                "other_qid": int(other),
                "preferred_this": bool(preferred_this),
                "left_votes": int(pair["left_votes"]),
                "right_votes": int(pair["right_votes"]),
            })

        return {
            "qid": qid,
            "rep_qid": rep,
            "is_duplicate": rep != qid,
            "language": "en",
            "question_type": "single_choice",
            "stem_text": str(ocr.get("stem_text", "")),
            "stem_visual_summary": str(ocr.get("stem_visual_summary", "")),
            "options": options_list,
            "correct_idx": correct_idx,
            "correct_letter": correct_letter,
            "dominant_distractor_idx": dom_dist_idx,
            "dominant_distractor_letter": dom_dist_letter,
            "distractor_entropy": float(self.distractor_entropy_fold0[qid]),
            "solution_steps": str(sol.get("steps", "")),
            "misconceptions": str(sol.get("misconceptions", "")),
            "solution_raw": str(sol.get("text_s", "")),
            "kcs": kcs,
            "has_stem_image": has_stem_img,
            "has_sol_image": False,
            "options_have_diagrams": bool(imeta.get("options_have_diagrams", ocr.get("options_have_diagrams", False))),
            "layout_type": str(imeta.get("layout_type", lmeta.get("layout_type", "unknown"))),
            "calculator_status": str(imeta.get("calculator_status", lmeta.get("calculator_status", "unknown"))),
            "calculator_allowed": bool(imeta.get("calculator_allowed_flag", 0.0) > 0.5),
            "raw_image_url": f"/api/datasets/eedi/images/{qid}/raw",
            "stem_224_url": f"/api/datasets/eedi/images/{qid}/stem_224",
            "solution_image_urls": [],
            "letterbox_bbox_224": list(imeta.get("letterbox_bbox_224x224", [0, 0, 224, 224])),
            "n_q_train": int(self.n_q_fold0[qid]),
            "d_q_train": float(self.d_q_fold0[qid]),
            "mu_prior_prob": float(self.mu_prior_fold0[qid]),
            "mu_concept_logit": float(self.mu_concept_fold0[qid]),
            "task3_expert_pairs": expert_pairs,
        }

    def get_raw_image_bytes(self, qid: int) -> bytes:
        """Read original Eedi slide JPEG bytes from disk."""
        img_path = self.raw_images_dir / f"{int(qid)}.jpg"
        if not img_path.exists():
            raise FileNotFoundError(f"Raw Eedi slide image not found: {img_path}")
        return img_path.read_bytes()

    def get_stem_224_bytes(self, qid: int) -> bytes:
        """
        Return exact 224x224 white-letterboxed stem PNG bytes matching Step 5 preprocessing.
        Reconstructs lazily via CV RoI extraction + letterbox_image_and_mask and caches to disk.
        """
        qid = int(qid)
        cache_path = self.stem_224_dir / f"{qid}.png"
        if cache_path.exists():
            return cache_path.read_bytes()

        with self._img_lock:
            if cache_path.exists():
                return cache_path.read_bytes()

            raw_path = self.raw_images_dir / f"{qid}.jpg"
            if not raw_path.exists():
                raise FileNotFoundError(f"Raw Eedi slide image not found: {raw_path}")

            if self._ref_calc_template is None:
                self._ref_calc_template = extract_no_calc_template(self.raw_images_dir / "0.jpg")

            rep = self.resolve_rep_qid(qid)
            ocr = self.ocr_by_qid.get(rep, {})
            imeta = self.image_meta_q[qid] if qid < len(self.image_meta_q) else {}
            has_diagram = bool(self.modality_masks[qid, 0] > 0.5)
            has_vis_opts = bool(imeta.get("options_have_diagrams", ocr.get("options_have_diagrams", False)))

            with tempfile.TemporaryDirectory() as tmp_dir:
                res = extract_slide_rois_and_metadata(
                    qid=qid,
                    img_path=raw_path,
                    ocr_items=[],
                    rois_out_dir=Path(tmp_dir),
                    ref_calc_template=self._ref_calc_template,
                )
                if has_diagram and has_vis_opts and res["layout_type"] not in ("horiz_ref", "grid_embedded"):
                    vis_input: Any = EediTask34Preprocessor._compose_stem_with_visual_options(
                        res["roi_stem_path"], res["roi_opt_paths"]
                    )
                else:
                    vis_input = res["roi_stem_path"]

                lb_img, _, _, _ = letterbox_image_and_mask(vis_input, target_size=224, grid_size=7)
                tmp_out = self.stem_224_dir / f".tmp_{qid}_{os.getpid()}.png"
                lb_img.save(tmp_out, format="PNG")
                os.replace(tmp_out, cache_path)

            return cache_path.read_bytes()


class XES3G5MQuestionStore:
    """
    Complete multimodal metadata and alpha-composited image store for XES3G5M.
    """

    def __init__(self, cfg: DatasetPathsConfig = DATASET_CONFIGS["xes3g5m"]):
        """Load XES3G5M questions.json, kc_routes_map.json, MG item bank, and Fold-0 priors."""
        self.cfg = cfg
        self.raw_images_dir = cfg.raw_images_dir
        self.stem_224_dir = cfg.stem_224_cache_dir
        self.stem_224_dir.mkdir(parents=True, exist_ok=True)
        self._img_lock = threading.Lock()

        with open(cfg.raw_dir / "metadata" / "questions.json", "r", encoding="utf-8") as f:
            self.questions_raw: Dict[str, Dict[str, Any]] = json.load(f)

        with open(cfg.raw_dir / "metadata" / "kc_routes_map.json", "r", encoding="utf-8") as f:
            kc_map_raw = json.load(f)
        self.kc_zh_by_id: Dict[int, str] = {int(k): str(v).strip() for k, v in kc_map_raw.items()}
        self.kc_id_by_zh: Dict[str, int] = {v: k for k, v in self.kc_zh_by_id.items()}

        aux = torch.load(cfg.aux_metadata_path, map_location="cpu", weights_only=False)
        mg_bank = torch.load(cfg.mg_item_bank_path, map_location="cpu", weights_only=False)

        self.modality_masks = mg_bank["modality_masks"].numpy()
        self.question_leaf_kcs = mg_bank["question_leaf_kcs"].numpy()
        self.question_kc_mask = mg_bank["question_kc_mask"].numpy()

        self.M_patch_q = aux["M_patch_q"].numpy()
        self.patch_valid_mask = aux["patch_valid_mask"].numpy()
        self.image_meta_q: List[Dict[str, Any]] = aux["image_meta_q"]
        self.image_meta_s: List[Dict[str, Any]] = aux["image_meta_s"]
        self.token_to_word_q: List[List[str]] = aux["token_to_word_q"]
        self.token_to_word_s: List[List[str]] = aux["token_to_word_s"]
        self.n_q_fold0 = aux["N_q_folds"][0].numpy()
        self.d_q_fold0 = aux["D_q_folds"][0].numpy()
        self.mu_prior_fold0 = aux["mu_prior_folds"][0].numpy()
        self.mu_concept_fold0 = aux["mu_concept_folds"][0].numpy()

        # Prebuild route strings per leaf KC if available in questions.json
        self.kc_route_by_id: Dict[int, List[str]] = {}
        for q_info in self.questions_raw.values():
            for route in q_info.get("kc_routes", []):
                parts = [p.strip() for p in str(route).split("----") if p.strip()]
                if parts:
                    leaf_name = parts[-1]
                    leaf_id = self.kc_id_by_zh.get(leaf_name)
                    if leaf_id is not None and leaf_id not in self.kc_route_by_id:
                        self.kc_route_by_id[leaf_id] = parts

    def get_question_kcs(self, qid: int, kc_translations: Optional[Dict[str, str]] = None) -> List[Dict[str, Any]]:
        """Return leaf KCs and full hierarchy routes (with optional English translations)."""
        qid = int(qid)
        q_info = self.questions_raw.get(str(qid), {})
        routes_raw = q_info.get("kc_routes", [])
        parsed_routes = [
            [p.strip() for p in str(r).split("----") if p.strip()]
            for r in routes_raw
        ]

        kcs: List[Dict[str, Any]] = []
        mask = self.question_kc_mask[qid]
        ids = self.question_leaf_kcs[qid]
        for valid, kid in zip(mask, ids):
            if not bool(valid):
                continue
            kc_id = int(kid)
            name_zh = self.kc_zh_by_id.get(kc_id, f"KC_{kc_id}")
            matched_parts = next(
                (pts for pts in parsed_routes if pts and pts[-1] == name_zh),
                self.kc_route_by_id.get(kc_id, [name_zh]),
            )
            route_zh = " → ".join(matched_parts)
            name_en = kc_translations.get(name_zh) if kc_translations else None
            if kc_translations:
                en_parts = [kc_translations.get(p, p) for p in matched_parts]
                route_en = " → ".join(en_parts)
            else:
                en_parts = None
                route_en = None
            kcs.append({
                "kc_id": kc_id,
                "name": name_zh,
                "name_zh": name_zh,
                "name_en": name_en,
                "route": route_zh,
                "route_zh": route_zh,
                "route_en": route_en,
                "route_parts_zh": matched_parts,
                "route_parts_en": en_parts,
            })
        return kcs

    def get_raw_question_for_translation(self, qid: int) -> Dict[str, Any]:
        """Extract clean Chinese fields and hierarchical KC terms for translation."""
        qid = int(qid)
        q_info = self.questions_raw.get(str(qid), {})
        content_zh = _clean_xes_display_text(q_info.get("content", ""), is_stem=True)
        q_type = str(q_info.get("type", "填空"))
        raw_options = q_info.get("options", {})
        options_zh: Dict[str, str] = {}
        if isinstance(raw_options, dict) and raw_options:
            for k in sorted(raw_options.keys()):
                options_zh[str(k)] = _clean_xes_display_text(str(raw_options[k]), is_stem=False)

        raw_ans = q_info.get("answer", [])
        if isinstance(raw_ans, list):
            ans_zh = " ; ".join(_clean_xes_display_text(str(a), is_stem=False) for a in raw_ans)
        else:
            ans_zh = _clean_xes_display_text(str(raw_ans), is_stem=False)

        analysis_zh = _clean_xes_display_text(q_info.get("analysis", ""), is_stem=False)

        kc_terms: List[str] = []
        for route in q_info.get("kc_routes", []):
            for part in str(route).split("----"):
                part_s = part.strip()
                if part_s and part_s not in kc_terms:
                    kc_terms.append(part_s)

        return {
            "qid": qid,
            "question_type": "single_choice" if q_type == "单选" else "fill_in_blank",
            "question_type_zh": q_type,
            "content_zh": content_zh,
            "options_zh": options_zh,
            "answer_zh": ans_zh,
            "analysis_zh": analysis_zh,
            "kc_terms_zh": kc_terms,
        }

    def get_question_preview(
        self,
        qid: int,
        cached_trans: Optional[Dict[str, Any]] = None,
        kc_translations: Optional[Dict[str, str]] = None,
    ) -> Dict[str, Any]:
        """Lightweight summary of a question for history attribution cards."""
        qid = int(qid)
        q_info = self.questions_raw.get(str(qid), {})
        stem_zh = _clean_xes_display_text(q_info.get("content", ""), is_stem=True)
        stem_en = cached_trans.get("content_en") if cached_trans else None
        kcs = self.get_question_kcs(qid, kc_translations=kc_translations)
        return {
            "qid": qid,
            "stem_preview": stem_zh[:140] + ("..." if len(stem_zh) > 140 else ""),
            "stem_preview_zh": stem_zh[:140] + ("..." if len(stem_zh) > 140 else ""),
            "stem_preview_en": (stem_en[:160] + ("..." if len(stem_en) > 160 else "")) if stem_en else None,
            "has_stem_image": bool(self.modality_masks[qid, 0] > 0.5),
            "has_sol_image": bool(self.modality_masks[qid, 2] > 0.5),
            "kcs": kcs,
        }

    def get_question_detail(
        self,
        qid: int,
        cached_trans: Optional[Dict[str, Any]] = None,
        kc_translations: Optional[Dict[str, str]] = None,
    ) -> Dict[str, Any]:
        """Return complete Chinese + optional English question, options, solution, images, and KCs."""
        qid = int(qid)
        raw_fields = self.get_raw_question_for_translation(qid)
        imeta_q = self.image_meta_q[qid] if qid < len(self.image_meta_q) else {}
        imeta_s = self.image_meta_s[qid] if qid < len(self.image_meta_s) else {}

        stem_files = list(imeta_q.get("all_files", []))
        sol_files = list(imeta_s.get("all_files", []))

        options_en_map = (cached_trans or {}).get("options_en", {}) or {}
        ans_en = (cached_trans or {}).get("answer_en")
        correct_ans_zh = raw_fields["answer_zh"]

        options_list = []
        for idx, (letter, txt_zh) in enumerate(raw_fields["options_zh"].items()):
            is_corr = (letter == correct_ans_zh.strip())
            options_list.append({
                "key": letter,
                "idx": idx,
                "text_zh": txt_zh,
                "text_en": options_en_map.get(letter),
                "text": options_en_map.get(letter) or txt_zh,
                "is_correct": is_corr,
            })

        kcs = self.get_question_kcs(qid, kc_translations=kc_translations)

        return {
            "qid": qid,
            "language": "zh",
            "question_type": raw_fields["question_type"],
            "question_type_zh": raw_fields["question_type_zh"],
            "stem_text_zh": raw_fields["content_zh"],
            "stem_text_en": (cached_trans or {}).get("content_en"),
            "stem_text": (cached_trans or {}).get("content_en") or raw_fields["content_zh"],
            "options": options_list,
            "answer_zh": correct_ans_zh,
            "answer_en": ans_en,
            "solution_steps_zh": raw_fields["analysis_zh"],
            "solution_steps_en": (cached_trans or {}).get("analysis_en"),
            "solution_steps": (cached_trans or {}).get("analysis_en") or raw_fields["analysis_zh"],
            "token_glosses": (cached_trans or {}).get("token_glosses", {}),
            "translation_cached": cached_trans is not None,
            "translation_provider": (cached_trans or {}).get("provider"),
            "kcs": kcs,
            "has_stem_image": bool(self.modality_masks[qid, 0] > 0.5),
            "has_sol_image": bool(self.modality_masks[qid, 2] > 0.5),
            "stem_image_files": stem_files,
            "stem_image_urls": [f"/api/datasets/xes3g5m/images/file/{fn}" for fn in stem_files],
            "solution_image_files": sol_files,
            "solution_image_urls": [f"/api/datasets/xes3g5m/images/file/{fn}" for fn in sol_files],
            "raw_image_url": f"/api/datasets/xes3g5m/images/{qid}/raw" if stem_files else None,
            "stem_224_url": f"/api/datasets/xes3g5m/images/{qid}/stem_224" if stem_files else None,
            "letterbox_bbox_224": list(imeta_q.get("letterbox_bbox_224") or [0, 0, 224, 224]),
            "multi_stem_images_averaged": len(stem_files) > 1,
            "n_q_train": int(self.n_q_fold0[qid]),
            "d_q_train": float(self.d_q_fold0[qid]),
            "mu_prior_prob": float(self.mu_prior_fold0[qid]),
            "mu_concept_logit": float(self.mu_concept_fold0[qid]),
        }

    @staticmethod
    def _composite_on_white(img_path: Path) -> Image.Image:
        """Load PNG and alpha-composite RGBA/LA/P transparency onto pure white RGB."""
        with Image.open(img_path) as im:
            if im.mode in ("RGBA", "LA") or (im.mode == "P" and "transparency" in im.info):
                rgba = im.convert("RGBA")
                canvas = Image.new("RGB", rgba.size, (255, 255, 255))
                canvas.paste(rgba, mask=rgba.split()[3])
                return canvas
            return im.convert("RGB")

    def get_clean_image_bytes(self, filename: str) -> bytes:
        """Serve an alpha-composited white-background PNG by basename (path-traversal safe)."""
        safe_name = os.path.basename(filename)
        if safe_name != filename or ".." in filename or "/" in filename or "\\" in filename:
            raise ValueError(f"Invalid image filename: {filename}")
        img_path = (self.raw_images_dir / safe_name).resolve()
        if img_path.parent != self.raw_images_dir.resolve() or not img_path.exists():
            raise FileNotFoundError(f"XES3G5M image not found: {safe_name}")
        rgb = self._composite_on_white(img_path)
        buf = io.BytesIO()
        rgb.save(buf, format="PNG")
        return buf.getvalue()

    def get_raw_image_bytes(self, qid: int) -> bytes:
        """Return primary clean stem image bytes for a question."""
        qid = int(qid)
        files = self.image_meta_q[qid].get("all_files", [])
        if not files:
            raise FileNotFoundError(f"Question Q_{qid} has no stem image.")
        return self.get_clean_image_bytes(files[0])

    def get_stem_224_bytes(self, qid: int, img_idx: int = 0) -> bytes:
        """Return exact 224x224 white-letterboxed PNG matching Step 3/4 Vision Backbone input."""
        qid = int(qid)
        files = self.image_meta_q[qid].get("all_files", [])
        if not files or img_idx >= len(files):
            raise FileNotFoundError(f"Question Q_{qid} has no stem image at index {img_idx}.")
        cache_path = self.stem_224_dir / f"{qid}_{img_idx}.png"
        if cache_path.exists():
            return cache_path.read_bytes()

        with self._img_lock:
            if cache_path.exists():
                return cache_path.read_bytes()
            src_path = self.raw_images_dir / files[img_idx]
            lb_img, _, _, _ = letterbox_image_and_mask(str(src_path), target_size=224, grid_size=7)
            tmp_out = self.stem_224_dir / f".tmp_{qid}_{img_idx}_{os.getpid()}.png"
            lb_img.save(tmp_out, format="PNG")
            os.replace(tmp_out, cache_path)
            return cache_path.read_bytes()
