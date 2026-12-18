"""
Exp 4.1: Pure-Text Solution & Selective OCR-Cleaned Visual Pipeline (`Eedi-Clean-v2`).

Builds isolated Tier-1 feature banks (`data/processed/Eedi_clean_v2/` with CLIP 14x14
and `data/processed/Eedi_clean_v2_siglip/` with SigLIP 14x14) reusing shared intermediate
assets under `data/features/Eedi_clean_v2/` and symlinking Tier-2 sequence files from
`data/processed/Eedi/` without ever modifying original data directories.

Core Guarantees:
1. Pure-Text Mathematical Solution Regeneration (`T_s^clean`):
   - Generated strictly from `T_q`, cleaned options, canonical answer letter/text, and
     3-level curriculum KC path (`L1 | L2 | L3`) using a pure-text math LLM
     (`Qwen/Qwen2.5-Math-7B-Instruct`) with ZERO slide images and ZERO `stem_visual_summary`.
   - Removes the rigid 45-95 word budget and stereotyped `Misconception Note`, allowing
     natural step count variance (1 step for direct recognition, 3-5 steps for multi-step items).
   - MD5-identical duplicate pair (220, 812) is synchronized 100%.
2. Selective OCR Stem-Text Whiteout & Native 14x14 = 196 Spatial Patches:
   - Reconstructs badge-clean `RoI_stem` from raw 640x480 slides and `layout_inventory.json`
     without merging the 4 option crops onto the stem canvas.
   - Masks out long prose question lines (>= 3 words or top question sentences) using cached
     Apple Vision OCR boxes while strictly preserving short diagram labels (`A`, `B`, `45 deg`,
     `5 cm`, axis ticks).
   - Retains native 14x14 = 196 patches (no 2x2 pooling) for both CLIP ViT-B/16 and SigLIP.
"""

from collections import Counter
import json
import math
import os
from pathlib import Path
import re
import shutil
from typing import Any, Dict, Iterable, List, Optional, Tuple

import numpy as np
from PIL import Image, ImageDraw
import torch
from transformers import AutoTokenizer

from src.data.eedi_slide_cv import STD_HEIGHT, STD_WIDTH, load_standardized_slide
from src.data.eedi_vlm_ocr import normalize_math_text
from src.encoders import FrozenTextEncoder, FrozenVisionEncoder, letterbox_image_and_mask


NUM_QUESTIONS = 948
DUPLICATE_SRC_QID = 220
DUPLICATE_DST_QID = 812
MAX_LEN_S = 160
GRID_SIZE_14 = 14
NUM_PATCHES_196 = GRID_SIZE_14 * GRID_SIZE_14

PROMPT_TRIGGER_WORDS = {
    "which", "what", "find", "work", "calculate", "complete", "choose",
    "write", "simplify", "solve", "true", "false", "statement", "statements",
    "value", "following", "diagram", "shown", "below", "above", "look",
    "each", "always", "sometimes", "never", "correctly", "incorrect",
    "mistake", "agree", "correct", "missing", "fraction", "shaded",
    "percentage", "estimate", "convert", "express", "arrange", "order",
    "match", "whose", "equals", "represents", "between", "greater", "smaller",
}

VISUAL_PLACEHOLDER_RE = re.compile(r"\[VISUAL_DIAGRAM_OPTION_[A-D]\]", flags=re.IGNORECASE)

VISUAL_LEAK_PATTERNS = [
    re.compile(r"\[VISUAL_DIAGRAM_OPTION", flags=re.IGNORECASE),
    re.compile(r"stem_visual_summary", flags=re.IGNORECASE),
    re.compile(r"\b(in|from|looking at|see|refer to|based on)\s+the\s+(image|diagram|figure|picture|graph|chart|grid)\b", flags=re.IGNORECASE),
    re.compile(r"\b(shown|pictured|illustrated|drawn)\s+(above|below|in\s+the\s+(image|diagram|figure))\b", flags=re.IGNORECASE),
    re.compile(r"\bas\s+(shown|pictured|illustrated|seen)\s+(in|on)\b", flags=re.IGNORECASE),
]


def _extract_stem_and_kc_from_text_q(text_q: str) -> Tuple[str, str]:
    """Parse `[DOMAIN: ... | TOPIC: ... | SKILL: ...] Question: ... [SEP] Option A: ...`."""
    kc_path = ""
    m_kc = re.search(r"\[(DOMAIN:[^\]]+)\]", text_q or "")
    if m_kc:
        kc_path = m_kc.group(1).strip()

    stem_part = ""
    if "Question:" in (text_q or ""):
        after_q = text_q.split("Question:", 1)[1]
        stem_part = after_q.split("[SEP]", 1)[0].strip()
    return kc_path, stem_part


def strip_visual_placeholders_from_text(text: str) -> str:
    """Remove `[VISUAL_DIAGRAM_OPTION_X]` tags and clean whitespace for pure-text prompts."""
    if not text:
        return ""
    cleaned = VISUAL_PLACEHOLDER_RE.sub("", str(text)).strip()
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return normalize_math_text(cleaned)


def classify_ocr_box_as_stem_prose(
    text: str,
    rel_y_center: float,
) -> bool:
    """
    Decide whether an OCR bounding box belongs to long stem question text (to white out)
    or a short visual diagram annotation (to keep).

    Rules:
    - Always mask boxes containing >= 3 word tokens.
    - Always mask longer prose fragments (>= 15 chars with >= 2 alphabetic words).
    - Mask top-band prompt headers (rel_y_center < 0.28) with >= 2 words containing a
      prompt trigger word or >= 2 alphabetic words longer than 2 chars.
    - Preserve short labels like `A`, `B`, `C`, `5 cm`, `40 deg`, `x`, `y`, `(2, 3)`, ticks.
    """
    t = str(text or "").strip()
    if not t:
        return False

    # Ignore single chrome characters or bare numbers/angles/units
    if len(t) <= 3:
        return False
    words = [w for w in re.split(r"\s+", t) if w]
    alpha_words = [re.sub(r"[^A-Za-z]", "", w) for w in words]
    alpha_words = [w for w in alpha_words if len(w) > 0]
    lower_words = {w.lower() for w in alpha_words}

    if len(words) >= 3 and len(alpha_words) >= 2:
        return True
    if len(t) >= 15 and len(alpha_words) >= 2:
        return True
    if rel_y_center < 0.28 and len(alpha_words) >= 2 and (
        bool(lower_words & PROMPT_TRIGGER_WORDS) or sum(len(w) >= 3 for w in alpha_words) >= 2
    ):
        return True
    # Catch single long hyphenated/joined OCR tokens (e.g. "calculate" / "statement:")
    if len(alpha_words) == 1 and len(alpha_words[0]) >= 7 and alpha_words[0].lower() in PROMPT_TRIGGER_WORDS:
        return True
    return False


def _box_intersection(
    b1: Tuple[int, int, int, int],
    b2: Tuple[int, int, int, int],
) -> Optional[Tuple[int, int, int, int]]:
    x0 = max(b1[0], b2[0])
    y0 = max(b1[1], b2[1])
    x1 = min(b1[2], b2[2])
    y1 = min(b1[3], b2[3])
    if x1 <= x0 or y1 <= y0:
        return None
    return (x0, y0, x1, y1)


def clean_stem_roi_with_ocr_mask(
    slide_640x480: Image.Image,
    layout_meta: Dict[str, Any],
    ocr_items: List[Dict[str, Any]],
) -> Tuple[Image.Image, Dict[str, Any]]:
    """
    Reconstruct badge-free RoI_stem from a 640x480 slide and apply selective OCR whiteout
    removing long question prose while keeping short diagram labels intact.

    Never merges option crops onto the stem canvas. Falls back to the unmasked RoI_stem
    if selective masking would remove >98% of dark foreground pixels.
    """
    if slide_640x480.size != (STD_WIDTH, STD_HEIGHT):
        slide = slide_640x480.convert("RGB").resize((STD_WIDTH, STD_HEIGHT), Image.Resampling.LANCZOS)
    else:
        slide = slide_640x480.convert("RGB")

    sb = layout_meta["stem_bbox"]
    sx0, sy0, sx1, sy1 = int(sb[0]), int(sb[1]), int(sb[2]), int(sb[3])
    sx0 = max(0, min(STD_WIDTH - 2, sx0))
    sy0 = max(0, min(STD_HEIGHT - 2, sy0))
    sx1 = max(sx0 + 1, min(STD_WIDTH, sx1))
    sy1 = max(sy0 + 1, min(STD_HEIGHT, sy1))
    stem_box = (sx0, sy0, sx1, sy1)

    roi_unmasked = slide.crop(stem_box)
    layout_type = str(layout_meta.get("layout_type", "horiz_below"))

    # Mask badges / option areas that sit inside stem_bbox matching Step 2 geometry
    badge_wipe_boxes: List[Tuple[int, int, int, int]] = []
    badges = layout_meta.get("badges", {})
    opt_bboxes = layout_meta.get("opt_bboxes", {})
    if layout_type in ("vert_left", "vert_right"):
        all_opt_x = [b["x0"] for b in badges.values()] + [v[0] for v in opt_bboxes.values()]
        all_opt_x1 = [b["x1"] for b in badges.values()] + [v[2] for v in opt_bboxes.values()]
        all_opt_y = [b["y0"] for b in badges.values()] + [v[1] for v in opt_bboxes.values()]
        all_opt_y1 = [b["y1"] for b in badges.values()] + [v[3] for v in opt_bboxes.values()]
        if all_opt_x:
            badge_wipe_boxes.append((min(all_opt_x) - 6, min(all_opt_y) - 6, max(all_opt_x1) + 6, max(all_opt_y1) + 6))
    elif layout_type in ("horiz_ref", "grid_embedded"):
        for ltr in "ABCD":
            b = badges.get(ltr)
            if b:
                badge_wipe_boxes.append((int(b["x0"]) - 3, int(b["y0"]) - 3, int(b["x1"]) + 4, int(b["y1"]) + 4))

    roi_work = roi_unmasked.copy()
    draw = ImageDraw.Draw(roi_work)
    for wb in badge_wipe_boxes:
        inter = _box_intersection(stem_box, wb)
        if inter is not None:
            draw.rectangle(
                [inter[0] - sx0, inter[1] - sy0, inter[2] - sx0, inter[3] - sy0],
                fill=(255, 255, 255),
            )

    gray_before = np.asarray(roi_work.convert("L"))
    ink_before = int((gray_before < 235).sum())

    stem_h = max(1, sy1 - sy0)
    num_masked_boxes = 0
    num_kept_boxes = 0

    for item in ocr_items:
        txt = str(item.get("text", "")).strip()
        bbox_norm = item.get("bbox")
        if not txt or not bbox_norm or len(bbox_norm) != 4:
            continue
        nx, ny, nw, nh = [float(v) for v in bbox_norm]
        bx0 = int(math.floor(nx * STD_WIDTH)) - 2
        by0 = int(math.floor(ny * STD_HEIGHT)) - 2
        bx1 = int(math.ceil((nx + nw) * STD_WIDTH)) + 2
        by1 = int(math.ceil((ny + nh) * STD_HEIGHT)) + 2

        inter = _box_intersection(stem_box, (bx0, by0, bx1, by1))
        if inter is None:
            continue

        rel_y_center = (0.5 * (inter[1] + inter[3]) - sy0) / float(stem_h)
        if classify_ocr_box_as_stem_prose(txt, rel_y_center):
            draw.rectangle(
                [inter[0] - sx0, inter[1] - sy0, inter[2] - sx0, inter[3] - sy0],
                fill=(255, 255, 255),
            )
            num_masked_boxes += 1
        else:
            num_kept_boxes += 1

    gray_after = np.asarray(roi_work.convert("L"))
    ink_after = int((gray_after < 235).sum())
    fallback_to_unmasked = False
    if ink_before > 50 and ink_after < max(12, int(0.02 * ink_before)):
        # Safety fallback: never return an empty white image if prose whiteout wiped too aggressively
        roi_final = roi_unmasked
        fallback_to_unmasked = True
    else:
        non_white = np.where(gray_after < 242)
        if len(non_white[0]) > 0:
            ty0 = max(0, int(non_white[0].min()) - 4)
            ty1 = min(roi_work.height, int(non_white[0].max()) + 5)
            tx0 = max(0, int(non_white[1].min()) - 4)
            tx1 = min(roi_work.width, int(non_white[1].max()) + 5)
            roi_final = roi_work.crop((tx0, ty0, tx1, ty1))
        else:
            roi_final = roi_unmasked
            fallback_to_unmasked = True

    stats = {
        "masked_ocr_boxes": num_masked_boxes,
        "kept_ocr_boxes": num_kept_boxes,
        "ink_before": ink_before,
        "ink_after": int((np.asarray(roi_final.convert("L")) < 235).sum()),
        "fallback_to_unmasked": fallback_to_unmasked,
        "size": list(roi_final.size),
    }
    return roi_final, stats


def build_pure_text_solution_prompt(
    qid: int,
    ocr_rec: Dict[str, Any],
    canonical_answer_idx: int,
) -> List[Dict[str, str]]:
    """
    Build a strictly pure-text chat prompt for `Qwen/Qwen2.5-Math-7B-Instruct`.

    Includes ONLY cleaned question text, cleaned options, canonical answer letter/text,
    and 3-level curriculum KC metadata. Excludes all slide images and `stem_visual_summary`,
    removes fixed word-length constraints, and omits distractor misconception notes.
    """
    letters = ["A", "B", "C", "D"]
    c_letter = letters[int(canonical_answer_idx)]
    kc_path, parsed_stem = _extract_stem_and_kc_from_text_q(ocr_rec.get("text_q", ""))
    stem_text = strip_visual_placeholders_from_text(ocr_rec.get("stem_text") or parsed_stem)

    raw_opts = ocr_rec.get("options", {})
    opt_lines = []
    for ltr in letters:
        ov = strip_visual_placeholders_from_text(raw_opts.get(ltr, ""))
        opt_lines.append(f"- Option {ltr}: {ov if ov else '[diagram choice]'}")
    c_opt_clean = strip_visual_placeholders_from_text(raw_opts.get(c_letter, ""))

    system_msg = (
        "You are an expert mathematics tutor writing a concise algebraic and conceptual "
        "solution explanation strictly from text.\n"
        "Rules:\n"
        "1. Do NOT reference any figure, image, diagram, picture, or visual layout "
        "(never write phrases like 'in the diagram', 'from the image', 'shown above').\n"
        "2. Match solution depth strictly to the problem's real complexity: use 1 short "
        "direct sentence for immediate recall/definition items, and 2 to 5 explicit algebraic "
        "or logical steps for multi-step items. Do NOT pad short items.\n"
        "3. Never include a Misconception Note or discuss wrong options unless contrastively "
        "necessary to verify the rule.\n"
        f"4. Your conclusion MUST clearly support Option ({c_letter})."
    )
    user_msg = (
        f"Question ID: {qid}\n"
        f"Curriculum Topic: {kc_path or 'Mathematics'}\n"
        f"Question: {stem_text}\n"
        "Options:\n"
        + "\n".join(opt_lines)
        + f"\nOfficial Correct Option: ({c_letter}) {c_opt_clean}\n\n"
        "Write ONLY the direct solution steps explaining mathematically why "
        f"Option ({c_letter}) is correct, in plain text / inline LaTeX `$...$`:"
    )
    return [
        {"role": "system", "content": system_msg},
        {"role": "user", "content": user_msg},
    ]


def check_visual_leakage(text: str) -> List[str]:
    """Return list of matched visual leakage pattern strings found in text (empty if clean)."""
    hits: List[str] = []
    t = str(text or "")
    for pat in VISUAL_LEAK_PATTERNS:
        m = pat.search(t)
        if m:
            hits.append(m.group(0))
    return hits


def check_answer_consistency(text: str, correct_letter: str) -> bool:
    """Verify text does not claim a wrong option letter A/B/C/D as the final correct answer."""
    wrong_letters = [l for l in "ABCD" if l != correct_letter]
    t = str(text or "")
    for wl in wrong_letters:
        if re.search(rf"\b(correct answer|answer|option)\s+(is|:)\s*\(?{wl}\)?\b", t, flags=re.IGNORECASE):
            return False
    return True


def _sanitize_pure_text_steps(raw_text: str) -> str:
    """Strip visual leakage phrases, markdown fencing, and normalize math text."""
    t = str(raw_text or "").strip()
    t = re.sub(r"^```[a-zA-Z]*\s*|\s*```$", "", t, flags=re.DOTALL).strip()
    t = VISUAL_PLACEHOLDER_RE.sub("", t)
    t = re.sub(r"\b(in|from|looking at|see|refer to|based on)\s+the\s+(image|diagram|figure|picture|graph|chart|grid)\b", "from the problem statement", t, flags=re.IGNORECASE)
    t = re.sub(r"\b(shown|pictured|illustrated|drawn)\s+(above|below|in\s+the\s+(image|diagram|figure))\b", "stated", t, flags=re.IGNORECASE)
    t = re.sub(r"\s*Misconception Note:.*$", "", t, flags=re.IGNORECASE | re.DOTALL)
    return normalize_math_text(t)


def format_clean_v2_text_s(
    correct_letter: str,
    correct_opt_clean: str,
    steps_text: str,
    tokenizer: Any,
    max_len: int = MAX_LEN_S,
) -> str:
    """
    Format `T_s^clean` without Misconception Note and truncate gracefully on sentence boundaries
    so tokenized length stays within `max_len` (<= 156 content tokens + special tokens).
    """
    opt_part = correct_opt_clean if correct_opt_clean else f"Option {correct_letter}"
    prefix = f"Standard Answer: ({correct_letter}) {opt_part} [SEP] Solution Steps: "
    steps = normalize_math_text(steps_text)
    if not steps:
        steps = f"Apply the mathematical definition to verify Option ({correct_letter})."

    candidate = prefix + steps
    if len(tokenizer.encode(candidate, add_special_tokens=True)) <= max_len:
        return candidate

    # Trim trailing sentences cleanly before hard token clipping
    sents = re.split(r"(?<=[.!?])\s+", steps)
    while len(sents) > 1:
        sents.pop()
        candidate = prefix + " ".join(sents)
        if len(tokenizer.encode(candidate, add_special_tokens=True)) <= max_len:
            return candidate

    words = steps.split()
    while len(words) > 4:
        words.pop()
        candidate = prefix + " ".join(words)
        if len(tokenizer.encode(candidate, add_special_tokens=True)) <= max_len:
            return candidate
    return candidate


def _deterministic_pure_text_fallback(
    ocr_rec: Dict[str, Any],
    correct_letter: str,
) -> str:
    """Safe zero-leak fallback solution derived strictly from KC path and canonical option."""
    kc_path, parsed_stem = _extract_stem_and_kc_from_text_q(ocr_rec.get("text_q", ""))
    raw_opts = ocr_rec.get("options", {})
    c_opt = strip_visual_placeholders_from_text(raw_opts.get(correct_letter, ""))
    val_phrase = c_opt if c_opt else f"Option ({correct_letter})"
    return (
        f"Using the concept rules in {kc_path or 'mathematics'} for {parsed_stem[:80]}, "
        f"evaluating the given conditions yields {val_phrase}, confirming Option ({correct_letter})."
    )


def generate_clean_v2_solutions_hf(
    features_dir: str = "data/features/Eedi",
    out_features_dir: str = "data/features/Eedi_clean_v2",
    model_name: str = "Qwen/Qwen2.5-Math-7B-Instruct",
    load_in_4bit: bool = False,
    text_encoder_name: str = "roberta-base",
    limit_qids: Optional[int] = None,
) -> Path:
    """
    Generate pure-text solutions `T_s^clean` across all 947 unique Eedi items using
    `Qwen/Qwen2.5-Math-7B-Instruct` with incremental JSONL auto-resume and audit checks.
    """
    from transformers import AutoModelForCausalLM

    feat_p = Path(features_dir)
    out_p = Path(out_features_dir)
    out_p.mkdir(parents=True, exist_ok=True)
    out_jsonl = out_p / "solutions_s_clean_v2.jsonl"

    ocr_map: Dict[int, Dict[str, Any]] = {}
    with open(feat_p / "ocr_texts_q.jsonl", "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rec = json.loads(line)
                ocr_map[int(rec["qid"])] = rec

    old_sol_map: Dict[int, Dict[str, Any]] = {}
    with open(feat_p / "solutions_s.jsonl", "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rec = json.loads(line)
                old_sol_map[int(rec["qid"])] = rec

    # Resume completed items if file already exists
    done_records: Dict[int, Dict[str, Any]] = {}
    if out_jsonl.exists():
        with open(out_jsonl, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    rec = json.loads(line)
                    done_records[int(rec["qid"])] = rec
        print(f"[Exp 4.1a] Resumed {len(done_records)} existing clean solutions from {out_jsonl}", flush=True)

    unique_qids = sorted(q for q in ocr_map.keys() if q != DUPLICATE_DST_QID)
    if limit_qids is not None:
        unique_qids = unique_qids[: int(limit_qids)]
    pending_qids = [q for q in unique_qids if q not in done_records]

    rob_tok = AutoTokenizer.from_pretrained(text_encoder_name)

    if pending_qids:
        print(f"[Exp 4.1a] Loading {model_name} (4bit={load_in_4bit}) for {len(pending_qids)} remaining items...", flush=True)
        llm_tok = AutoTokenizer.from_pretrained(model_name)
        model_kwargs: Dict[str, Any] = {"device_map": "auto"}
        if load_in_4bit:
            from transformers import BitsAndBytesConfig
            model_kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_compute_dtype=torch.float16,
            )
        else:
            model_kwargs["torch_dtype"] = torch.bfloat16 if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else torch.float16
        llm = AutoModelForCausalLM.from_pretrained(model_name, **model_kwargs).eval()

        with open(out_jsonl, "a", encoding="utf-8") as wf:
            for idx, qid in enumerate(pending_qids, 1):
                ocr_rec = ocr_map[qid]
                old_rec = old_sol_map.get(qid, {})
                c_idx = int(old_rec.get("correct_idx", 0))
                c_letter = str(old_rec.get("correct_letter", "ABCD"[c_idx]))
                c_opt_clean = strip_visual_placeholders_from_text(ocr_rec.get("options", {}).get(c_letter, ""))

                messages = build_pure_text_solution_prompt(qid, ocr_rec, c_idx)
                prompt_text = llm_tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
                inputs = llm_tok([prompt_text], return_tensors="pt").to(llm.device)

                best_steps = ""
                passed = False
                for attempt in range(2):
                    temp = 0.0 if attempt == 0 else 0.2
                    with torch.no_grad():
                        gen_ids = llm.generate(
                            **inputs,
                            max_new_tokens=220,
                            do_sample=(temp > 0.0),
                            temperature=temp if temp > 0.0 else None,
                            pad_token_id=llm_tok.eos_token_id,
                        )
                    new_tokens = gen_ids[0, inputs["input_ids"].shape[1]:]
                    raw_out = llm_tok.decode(new_tokens, skip_special_tokens=True)
                    cleaned_steps = _sanitize_pure_text_steps(raw_out)
                    leaks = check_visual_leakage(cleaned_steps)
                    ok_ans = check_answer_consistency(cleaned_steps, c_letter)
                    if cleaned_steps and not leaks and ok_ans and len(cleaned_steps.split()) >= 6:
                        best_steps = cleaned_steps
                        passed = True
                        break

                if not passed:
                    best_steps = _deterministic_pure_text_fallback(ocr_rec, c_letter)

                text_s_clean = format_clean_v2_text_s(c_letter, c_opt_clean, best_steps, rob_tok, max_len=MAX_LEN_S)
                rec_out = {
                    "qid": int(qid),
                    "correct_idx": int(c_idx),
                    "correct_letter": c_letter,
                    "model_used": model_name,
                    "verified_clean": bool(passed),
                    "steps": best_steps,
                    "text_s": text_s_clean,
                    "token_len": int(len(rob_tok.encode(text_s_clean, add_special_tokens=True))),
                }
                wf.write(json.dumps(rec_out, ensure_ascii=False) + "\n")
                wf.flush()
                done_records[qid] = rec_out
                if idx % 50 == 0 or idx == len(pending_qids):
                    print(f"  Generated {idx}/{len(pending_qids)} clean solutions...", flush=True)

        del llm
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    audit = audit_clean_v2_solutions(done_records, old_sol_map, tokenizer=rob_tok)
    with open(out_p / "clean_v2_solutions_audit.json", "w", encoding="utf-8") as af:
        json.dump(audit, af, indent=2)
    print(f"[Exp 4.1a] Solution audit complete -> {json.dumps(audit, indent=2)}", flush=True)
    return out_jsonl


def audit_clean_v2_solutions(
    clean_records: Dict[int, Dict[str, Any]],
    old_records: Optional[Dict[int, Dict[str, Any]]] = None,
    tokenizer: Optional[Any] = None,
    token_to_word_s: Optional[List[List[str]]] = None,
    mask_txt_s: Optional[torch.Tensor] = None,
) -> Dict[str, Any]:
    """
    Verify all Exp 4.1 solution data-cleanliness checks:
    zero visual leaks, zero answer contradictions, increased length variance,
    exact (220, 812) identity, and optional 1-to-1 subword mask alignment.
    """
    leak_qids: List[int] = []
    contradiction_qids: List[int] = []
    clean_word_lens: List[int] = []
    clean_tok_lens: List[int] = []
    old_word_lens: List[int] = []
    old_tok_lens: List[int] = []

    # Synchronize canonical view including duplicate 812 mapped from 220
    resolved: Dict[int, Dict[str, Any]] = {int(k): v for k, v in clean_records.items()}
    if DUPLICATE_SRC_QID in resolved:
        dup_rec = dict(resolved[DUPLICATE_SRC_QID])
        dup_rec["qid"] = DUPLICATE_DST_QID
        resolved[DUPLICATE_DST_QID] = dup_rec

    for qid, rec in sorted(resolved.items()):
        ts = str(rec.get("text_s", ""))
        c_ltr = str(rec.get("correct_letter", "A"))
        if check_visual_leakage(ts) or check_visual_leakage(str(rec.get("steps", ""))):
            leak_qids.append(qid)
        if not check_answer_consistency(ts, c_ltr):
            contradiction_qids.append(qid)
        clean_word_lens.append(len(ts.split()))
        if tokenizer is not None:
            clean_tok_lens.append(len(tokenizer.encode(ts, add_special_tokens=True)))
        elif "token_len" in rec:
            clean_tok_lens.append(int(rec["token_len"]))

        if old_records and qid in old_records:
            ots = str(old_records[qid].get("text_s", ""))
            old_word_lens.append(len(ots.split()))
            if tokenizer is not None:
                old_tok_lens.append(len(tokenizer.encode(ots, add_special_tokens=True)))

    pair_ok = True
    if DUPLICATE_SRC_QID in resolved and DUPLICATE_DST_QID in resolved:
        pair_ok = resolved[DUPLICATE_SRC_QID]["text_s"] == resolved[DUPLICATE_DST_QID]["text_s"]

    token_align_mismatches = 0
    if token_to_word_s is not None and mask_txt_s is not None:
        for q in range(min(len(token_to_word_s), int(mask_txt_s.size(0)))):
            active = sum(1 for tk in token_to_word_s[q] if tk != "<pad>")
            if len(token_to_word_s[q]) != int(mask_txt_s.size(1)) or active != int(mask_txt_s[q].sum().item()):
                token_align_mismatches += 1

    return {
        "num_items": len(resolved),
        "visual_leak_count": len(leak_qids),
        "visual_leak_qids": leak_qids,
        "answer_contradiction_count": len(contradiction_qids),
        "answer_contradiction_qids": contradiction_qids,
        "pair_220_812_identical": bool(pair_ok),
        "clean_word_len_mean": float(np.mean(clean_word_lens)) if clean_word_lens else 0.0,
        "clean_word_len_std": float(np.std(clean_word_lens)) if clean_word_lens else 0.0,
        "clean_tok_len_mean": float(np.mean(clean_tok_lens)) if clean_tok_lens else 0.0,
        "clean_tok_len_std": float(np.std(clean_tok_lens)) if clean_tok_lens else 0.0,
        "old_word_len_std": float(np.std(old_word_lens)) if old_word_lens else 0.0,
        "old_tok_len_std": float(np.std(old_tok_lens)) if old_tok_lens else 0.0,
        "token_to_word_s_mismatch_count": int(token_align_mismatches),
    }


def _link_tier2_sequences(orig_dir: Path, dst_dir: Path) -> None:
    """Symlink Tier-2 sequence files and sidecars from `orig_dir` into `dst_dir`."""
    patterns = ("sequences_*.pt", "test_strata_masks.pt", "quiz_id_sidecar_*.pt", "metadata_summary.json")
    for pat in patterns:
        for src in sorted(orig_dir.glob(pat)):
            dst = dst_dir / src.name
            if dst.exists() or dst.is_symlink():
                continue
            try:
                os.symlink(src.resolve(), dst)
            except Exception:
                shutil.copy2(src, dst)


def build_eedi_clean_v2_tier1_packages(
    raw_images_dir: str = "data/raw/Eedi NeurIPS 2020/data_extracted/data/images",
    features_dir: str = "data/features/Eedi",
    out_features_dir: str = "data/features/Eedi_clean_v2",
    orig_processed_dir: str = "data/processed/Eedi",
    out_clip_dir: str = "data/processed/Eedi_clean_v2",
    out_siglip_dir: str = "data/processed/Eedi_clean_v2_siglip",
    text_model_name: str = "roberta-base",
    clip_model_name: str = "openai/clip-vit-base-patch16",
    siglip_model_name: str = "google/siglip-base-patch16-224",
    skip_siglip: bool = False,
) -> Dict[str, Any]:
    """
    Build cleaned 224x224 OCR-masked stem images, 14x14=196 patch masks, RoBERTa-base
    solution embeddings (`T_s^clean`), CLIP 14x14 item bank, and optional SigLIP 14x14
    comparison item bank while preserving Tier-2 sequences via symlinks.
    """
    raw_img_p = Path(raw_images_dir)
    feat_p = Path(features_dir)
    out_feat_p = Path(out_features_dir)
    orig_proc_p = Path(orig_processed_dir)
    stem_clean_dir = out_feat_p / "stem_224_clean"
    stem_clean_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load cached OCR boxes, layout inventory, and regenerated solutions
    with open(feat_p / "layout_inventory.json", "r", encoding="utf-8") as f:
        layout_inv = {int(k): v for k, v in json.load(f).items()}

    ocr_boxes: Dict[int, List[Dict[str, Any]]] = {}
    with open(feat_p / "apple_vision_ocr.jsonl", "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rec = json.loads(line)
                ocr_boxes[int(rec["qid"])] = rec.get("items", [])

    clean_sols: Dict[int, Dict[str, Any]] = {}
    sol_path = out_feat_p / "solutions_s_clean_v2.jsonl"
    if not sol_path.exists():
        raise FileNotFoundError(f"Missing clean solutions file: {sol_path}. Run --step solutions first.")
    with open(sol_path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rec = json.loads(line)
                clean_sols[int(rec["qid"])] = rec
    if DUPLICATE_SRC_QID in clean_sols and DUPLICATE_DST_QID not in clean_sols:
        dup = dict(clean_sols[DUPLICATE_SRC_QID])
        dup["qid"] = DUPLICATE_DST_QID
        clean_sols[DUPLICATE_DST_QID] = dup

    old_sols: Dict[int, Dict[str, Any]] = {}
    if (feat_p / "solutions_s.jsonl").exists():
        with open(feat_p / "solutions_s.jsonl", "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    rec = json.loads(line)
                    old_sols[int(rec["qid"])] = rec

    orig_bank = torch.load(orig_proc_p / "static_item_bank.pt", map_location="cpu", weights_only=False)
    orig_aux = torch.load(orig_proc_p / "acd_v3_aux_metadata.pt", map_location="cpu", weights_only=False)
    orig_mg = torch.load(orig_proc_p / "mg_static_item_bank.pt", map_location="cpu", weights_only=False)
    modality_masks = orig_bank["modality_masks"].clone()

    # 2. Construct OCR-cleaned stem images (sync 220 -> 812) and 14x14=196 patch masks
    print("[Exp 4.1b] Building OCR-cleaned 224x224 stem images & 14x14 letterbox masks...", flush=True)
    stem_imgs_224: List[Image.Image] = [None] * NUM_QUESTIONS  # type: ignore
    m_patch_196 = torch.zeros((NUM_QUESTIONS, NUM_PATCHES_196), dtype=torch.float32)
    patch_valid_196 = torch.ones((NUM_QUESTIONS, NUM_PATCHES_196), dtype=torch.bool)
    img_clean_stats: List[Dict[str, Any]] = []
    lb_bboxes: List[List[int]] = []

    for qid in range(NUM_QUESTIONS):
        src_qid = DUPLICATE_SRC_QID if qid == DUPLICATE_DST_QID else qid
        img_file = raw_img_p / f"{src_qid}.jpg"
        if not img_file.exists():
            img_file = raw_img_p / f"{src_qid}.png"
        slide, _ = load_standardized_slide(img_file)
        roi_clean, st = clean_stem_roi_with_ocr_mask(
            slide,
            layout_inv[src_qid],
            ocr_boxes.get(src_qid, []),
        )
        lb_img, m_p, p_val, lb_bbox = letterbox_image_and_mask(
            roi_clean, target_size=224, grid_size=GRID_SIZE_14
        )
        lb_out = stem_clean_dir / f"{qid}.png"
        lb_img.save(lb_out)
        stem_imgs_224[qid] = lb_img
        lb_bboxes.append(list(lb_bbox))

        if float(modality_masks[qid, 0].item()) > 0.5:
            m_patch_196[qid] = m_p
            patch_valid_196[qid] = p_val
        else:
            m_patch_196[qid] = torch.zeros(NUM_PATCHES_196, dtype=torch.float32)
            patch_valid_196[qid] = torch.ones(NUM_PATCHES_196, dtype=torch.bool)
        img_clean_stats.append({"qid": qid, **st})

    # 3. Extract RoBERTa-base solution embeddings (`L_s = 160`)
    print("[Exp 4.1b] Encoding pure-text solutions T_s^clean via RoBERTa-base...", flush=True)
    texts_s = [clean_sols[q]["text_s"] for q in range(NUM_QUESTIONS)]
    txt_enc = FrozenTextEncoder(model_name=text_model_name, local_files_only=False)
    E_txt_s, mask_txt_s, v_txt_s, tok_s = txt_enc.encode_texts(texts_s, max_length=MAX_LEN_S, batch_size=64)
    sol_audit = audit_clean_v2_solutions(
        clean_sols, old_sols, tokenizer=txt_enc.tokenizer, token_to_word_s=tok_s, mask_txt_s=mask_txt_s
    )
    txt_enc.release()

    if sol_audit["visual_leak_count"] > 0 or sol_audit["token_to_word_s_mismatch_count"] > 0:
        raise RuntimeError(f"Eedi-Clean-v2 audit check failed: {sol_audit}")

    # Update the 2 changed static context columns (dim 10 = sol len ratio, dim 13 = valid patch ratio)
    static_ctx = orig_bank["question_static_ctx"].clone().float()
    static_ctx[:, 10] = mask_txt_s.float().sum(dim=1) / float(MAX_LEN_S)
    static_ctx[:, 13] = patch_valid_196.float().mean(dim=1)

    updated_img_meta_q = []
    for qid, meta in enumerate(orig_aux.get("image_meta_q", [{"qid": q} for q in range(NUM_QUESTIONS)])):
        m = dict(meta)
        m["letterbox_bbox_224x224"] = lb_bboxes[qid]
        m["stem_224_path"] = str(stem_clean_dir / f"{qid}.png")
        m["clean_v2_grid"] = GRID_SIZE_14
        updated_img_meta_q.append(m)

    def _save_vision_package(v_model_name: str, dst_dir_str: str) -> Dict[str, Any]:
        dst_p = Path(dst_dir_str)
        dst_p.mkdir(parents=True, exist_ok=True)
        print(f"[Exp 4.1b] Extracting 14x14=196 patches with {v_model_name} -> {dst_p}...", flush=True)
        vis_enc = FrozenVisionEncoder(model_name=v_model_name, local_files_only=False)
        patch_q, _, pooled_img_q = vis_enc.encode_images(
            stem_imgs_224,
            patch_valid_masks=patch_valid_196,
            batch_size=64,
            grid_size=GRID_SIZE_14,
        )
        vis_enc.release()

        m_img_bool = modality_masks[:, 0] > 0.5
        acd_E_img_q = torch.zeros_like(patch_q)
        mg_v_img_q = torch.zeros_like(pooled_img_q)
        acd_E_img_q[m_img_bool] = patch_q[m_img_bool]
        mg_v_img_q[m_img_bool] = pooled_img_q[m_img_bool]

        # Build updated static_item_bank.pt
        new_bank = {k: (v.clone() if isinstance(v, torch.Tensor) else v) for k, v in orig_bank.items()}
        new_bank["acd_E_txt_s"] = E_txt_s
        new_bank["acd_mask_txt_s"] = mask_txt_s
        new_bank["acd_E_img_q"] = acd_E_img_q
        new_bank["M_patch_q"] = m_patch_196
        new_bank["patch_valid_mask"] = patch_valid_196
        new_bank["mg_v_txt_s"] = v_txt_s
        new_bank["mg_v_img_q"] = mg_v_img_q
        new_bank["question_static_ctx"] = static_ctx
        torch.save(new_bank, dst_p / "static_item_bank.pt")

        # Build updated mg_static_item_bank.pt
        new_mg = {k: (v.clone() if isinstance(v, torch.Tensor) else v) for k, v in orig_mg.items()}
        new_mg["mg_v_txt_s"] = v_txt_s
        new_mg["mg_v_img_q"] = mg_v_img_q
        torch.save(new_mg, dst_p / "mg_static_item_bank.pt")

        # Build updated acd_v3_aux_metadata.pt
        new_aux = {k: (v.clone() if isinstance(v, torch.Tensor) else v) for k, v in orig_aux.items()}
        new_aux["M_patch_q"] = m_patch_196
        new_aux["patch_valid_mask"] = patch_valid_196
        new_aux["token_to_word_s"] = tok_s
        new_aux["image_meta_q"] = updated_img_meta_q
        torch.save(new_aux, dst_p / "acd_v3_aux_metadata.pt")

        _link_tier2_sequences(orig_proc_p, dst_p)
        return {
            "out_dir": str(dst_p),
            "vision_model": v_model_name,
            "acd_E_img_q_shape": list(acd_E_img_q.shape),
            "acd_E_txt_s_shape": list(E_txt_s.shape),
        }

    clip_info = _save_vision_package(clip_model_name, out_clip_dir)
    siglip_info = None if skip_siglip else _save_vision_package(siglip_model_name, out_siglip_dir)

    full_report = {
        "solution_audit": sol_audit,
        "image_whiteout_summary": {
            "num_images": len(img_clean_stats),
            "mean_masked_ocr_boxes": float(np.mean([s["masked_ocr_boxes"] for s in img_clean_stats])),
            "mean_kept_ocr_boxes": float(np.mean([s["kept_ocr_boxes"] for s in img_clean_stats])),
            "fallback_to_unmasked_count": int(sum(s["fallback_to_unmasked"] for s in img_clean_stats)),
            "valid_patches_196_mean_visual": float(patch_valid_196[modality_masks[:, 0] > 0.5].float().sum(dim=1).mean().item()),
        },
        "clip_package": clip_info,
        "siglip_package": siglip_info,
    }
    with open(out_feat_p / "clean_v2_audit_report.json", "w", encoding="utf-8") as rf:
        json.dump(full_report, rf, indent=2)
    print(f"[Exp 4.1b] Clean-v2 build finished -> {out_feat_p / 'clean_v2_audit_report.json'}", flush=True)
    return full_report
