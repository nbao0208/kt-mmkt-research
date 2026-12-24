"""
Answer-Anchored Pedagogical Solution Recovery (T_s) via Parallel Local Ollama
for FoundationalASSIST on Google Colab (L4 22GB / A100 40GB-80GB / T4 16GB).

Mirrors the verified answer-anchored 3-part format of `src/data/eedi_vlm_ocr.py`:
    "Standard Answer: <canonical_answer> [SEP] Solution Analysis: <steps> | Misconception Note: <misc>"

Key features:
- Automatic VRAM-tiered model selection (`select_ollama_models_by_vram`).
- Parallel worker execution matching `OLLAMA_NUM_PARALLEL=4`.
- Type-aware answer consistency verification across all 9 FoundationalASSIST `Answer Types`
  (Numeric, Multiple Choice, Check All That Apply, Algebraic Expression, Exact Match,
  Ordering, Exact Fraction, Drop Down, Numeric Expression, and composite types).
- Incremental thread-safe JSONL checkpointing with periodic Drive backup callback.
"""

from __future__ import annotations

import base64
from concurrent.futures import ThreadPoolExecutor, as_completed
from fractions import Fraction
import io
import json
import math
from pathlib import Path
import re
import threading
import time
from typing import Any, Callable, Dict, List, Optional, Tuple
import urllib.request

from PIL import Image

from src.data.foundational_assist_media import (
    clean_html_and_extract_images,
    normalize_plain_math_text,
    split_dropdown_options,
    split_mc_options,
)


DEFAULT_OLLAMA_URL = "http://127.0.0.1:11434/api/generate"


def select_ollama_models_by_vram(vram_gb: float) -> Tuple[str, str]:
    """
    Select optimal `(vlm_model, llm_model)` pair for Ollama given detected GPU VRAM.

    - A100 80GB (`>= 70 GB`): `qwen2.5vl:7b` + `qwen2.5:32b`
    - L4 22GB / A100 40GB (`>= 18 GB`): `qwen2.5vl:7b` + `qwen2.5:14b`
    - T4 16GB fallback (`< 18 GB`): `qwen2.5vl:3b` + `qwen2.5:7b`
    """
    if float(vram_gb) >= 70.0:
        return "qwen2.5vl:7b", "qwen2.5:32b"
    if float(vram_gb) >= 18.0:
        return "qwen2.5vl:7b", "qwen2.5:14b"
    return "qwen2.5vl:3b", "qwen2.5:7b"


def _is_nonempty(val: Any) -> bool:
    if val is None:
        return False
    try:
        if isinstance(val, float) and math.isnan(val):
            return False
    except Exception:
        pass
    s = str(val).strip()
    return bool(s) and s.lower() not in ("nan", "n/a", "none")


def extract_canonical_answer(problem_row: Dict[str, Any]) -> Tuple[str, List[str]]:
    """
    Extract a clean canonical ground-truth answer string and distractor list
    across all 9 FoundationalASSIST `Answer Types` (and composite types).

    Returns:
        Tuple of `(canonical_answer_str, distractor_texts)`.
    """
    ans_type = str(problem_row.get("Answer Types", "") or "").strip()
    ans_low = ans_type.lower()
    mc_opts_raw = problem_row.get("Multiple Choice Options")
    mc_ans_raw = problem_row.get("Multiple Choice Answers")
    fi_opts_raw = problem_row.get("Fill-in Options")
    fi_ans_raw = problem_row.get("Fill-in Answers")

    distractors: List[str] = []

    if ("multiple choice" in ans_low or "check all" in ans_low) and _is_nonempty(mc_ans_raw):
        all_opts_raw = split_mc_options(mc_opts_raw)
        correct_raw_parts = [p.strip() for p in str(mc_ans_raw).split("||") if p.strip()]
        correct_norm_set = set()
        correct_clean: List[str] = []
        for cp in correct_raw_parts:
            ctxt, _ = clean_html_and_extract_images(cp)
            if ctxt:
                correct_clean.append(ctxt)
                correct_norm_set.add(ctxt.lower())
        labeled_correct: List[str] = []
        for idx, opt_raw in enumerate(all_opts_raw):
            otxt, _ = clean_html_and_extract_images(opt_raw)
            letter = chr(ord("A") + idx) if idx < 26 else str(idx + 1)
            if otxt.lower() in correct_norm_set:
                labeled_correct.append(f"({letter}) {otxt}")
            elif otxt:
                distractors.append(f"({letter}) {otxt}")
        if labeled_correct:
            return " ; ".join(labeled_correct), distractors
        return " ; ".join(correct_clean) or normalize_plain_math_text(str(mc_ans_raw)), distractors

    if "drop down" in ans_low and _is_nonempty(fi_ans_raw):
        ans_clean, _ = clean_html_and_extract_images(fi_ans_raw)
        for opt_raw in split_dropdown_options(fi_opts_raw):
            otxt, _ = clean_html_and_extract_images(opt_raw)
            if otxt and otxt.lower() != ans_clean.lower():
                distractors.append(otxt)
        return ans_clean or normalize_plain_math_text(str(fi_ans_raw)), distractors

    if _is_nonempty(fi_ans_raw):
        ans_clean, _ = clean_html_and_extract_images(fi_ans_raw)
        return ans_clean or normalize_plain_math_text(str(fi_ans_raw)), distractors

    if _is_nonempty(mc_ans_raw):
        ans_clean, _ = clean_html_and_extract_images(mc_ans_raw)
        return ans_clean or normalize_plain_math_text(str(mc_ans_raw)), distractors

    return "Unknown", distractors


def _parse_numeric_value(text: str) -> Optional[float]:
    """Parse a float or simple fraction string such as '3/4' or '-2.5'."""
    s = (text or "").strip().replace(",", "").replace("$", "").replace("%", "")
    s = s.strip("()[] ")
    if not s:
        return None
    try:
        return float(s)
    except ValueError:
        pass
    m = re.match(r"^(-?\d+)\s*/\s*(-?\d+)$", s)
    if m:
        try:
            return float(Fraction(int(m.group(1)), int(m.group(2))))
        except ZeroDivisionError:
            return None
    return None


def _extract_numbers_in_text(text: str) -> List[float]:
    """Extract numeric and simple fraction tokens from generated solution text."""
    vals: List[float] = []
    for m in re.finditer(r"(?<![A-Za-z])-?\d+(?:,\d{3})*(?:\.\d+)?(?:\s*/\s*-?\d+)?", text):
        v = _parse_numeric_value(m.group(0))
        if v is not None:
            vals.append(v)
    return vals


def verify_solution_consistency(
    steps: str,
    misconceptions: str,
    canonical_answer: str,
    answer_type: str,
    distractors: Optional[List[str]] = None,
) -> Tuple[bool, str]:
    """
    Validate generated solution text against ground-truth canonical answer across all
    9 FoundationalASSIST `Answer Types`.
    """
    steps_clean = (steps or "").strip()
    misc_clean = (misconceptions or "").strip()
    if not steps_clean:
        return False, "empty_steps"
    combined_words = len((steps_clean + " " + misc_clean).split())
    if combined_words < 12:
        return False, f"too_short:{combined_words}_words"

    ans_low = (answer_type or "").lower()
    steps_low = steps_clean.lower()
    distractors = distractors or []

    # Check explicit contradiction declaring a distractor as the final answer
    if "multiple choice" in ans_low or "check all" in ans_low:
        correct_letters = re.findall(r"\(([A-Z])\)", canonical_answer)
        distractor_letters = []
        for d in distractors:
            distractor_letters.extend(re.findall(r"\(([A-Z])\)", d))
        final_claims = re.findall(
            r"(?:correct\s+answer|final\s+answer|therefore(?:\s+the\s+answer\s+is)?|so\s+the\s+answer\s+is)"
            r"\s*(?:is|:)?\s*(?:option\s*)?\(?([A-Z])\)?\b",
            steps_clean,
            flags=re.IGNORECASE,
        )
        for claimed in final_claims:
            cl_u = claimed.upper()
            if cl_u in distractor_letters and cl_u not in correct_letters:
                return False, f"contradicts_mc_answer:claimed_{cl_u}"
        # Require at least one correct letter or core answer substring to appear
        ans_tokens = [re.sub(r"\([A-Z]\)\s*", "", part).strip().lower() for part in canonical_answer.split(";")]
        has_letter = any(re.search(rf"\b{re.escape(l)}\b", steps_clean) for l in correct_letters)
        has_text = any(tok and tok in steps_low for tok in ans_tokens)
        if not (has_letter or has_text):
            return False, "missing_mc_answer_reference"
        return True, "ok"

    if "drop down" in ans_low:
        ans_norm = canonical_answer.strip().lower()
        if ans_norm and ans_norm not in steps_low:
            # Allow numeric equivalence if dropdown option is numeric
            target_num = _parse_numeric_value(canonical_answer)
            if target_num is not None:
                nums = _extract_numbers_in_text(steps_clean)
                if any(math.isclose(n, target_num, abs_tol=0.01, rel_tol=0.01) for n in nums):
                    return True, "ok"
            return False, "missing_dropdown_answer"
        return True, "ok"

    if any(k in ans_low for k in ("numeric", "exact fraction")):
        # Handle comma-separated multi-answer fill-in keys (e.g., "2, 4")
        cand_parts = [p.strip() for p in canonical_answer.split(",") if p.strip()]
        target_nums = [v for p in cand_parts if (v := _parse_numeric_value(p)) is not None]
        if target_nums:
            found_nums = _extract_numbers_in_text(steps_clean)
            matched = any(
                any(math.isclose(fn, tn, abs_tol=0.01, rel_tol=0.01) for fn in found_nums)
                for tn in target_nums
            )
            if not matched:
                return False, "missing_numeric_answer"
        return True, "ok"

    if "ordering" in ans_low:
        items = [re.sub(r"\s+", " ", p).strip().lower() for p in canonical_answer.split(",") if p.strip()]
        if items:
            hit_count = sum(1 for it in items if it in steps_low)
            if hit_count < max(1, len(items) // 2):
                return False, "missing_ordering_items"
        return True, "ok"

    # Algebraic Expression / Exact Match / fallback
    norm_ans = re.sub(r"\s+", "", canonical_answer.lower())
    norm_steps = re.sub(r"\s+", "", steps_low)
    if norm_ans and norm_ans != "unknown":
        # Check direct match or key alphanumeric tokens
        if norm_ans not in norm_steps:
            core_tokens = [t for t in re.split(r"[^a-z0-9]+", canonical_answer.lower()) if t]
            if core_tokens and not any(t in steps_low for t in core_tokens):
                return False, "missing_symbolic_answer"
    return True, "ok"


def format_solution_text_s(
    canonical_answer: str,
    steps: str,
    misconceptions: str,
    tokenizer: Any = None,
    max_tokens: int = 160,
) -> str:
    """
    Format 3-part solution text T_s matching the Eedi ACD-MMKTv3.2 schema and enforce
    the `max_tokens` budget by trimming trailing misconception sentences first.
    """
    ans = normalize_plain_math_text(canonical_answer) or "Unknown"
    st = normalize_plain_math_text(steps)
    mi = normalize_plain_math_text(misconceptions)

    def _compose(m_txt: str) -> str:
        if m_txt:
            return f"Standard Answer: {ans} [SEP] Solution Analysis: {st} | Misconception Note: {m_txt}"
        return f"Standard Answer: {ans} [SEP] Solution Analysis: {st}"

    out = _compose(mi)
    budget = max(48, int(max_tokens) - 4)
    if tokenizer is None:
        return out

    if len(tokenizer.encode(out, add_special_tokens=False)) <= budget:
        return out

    # Trim trailing sentences of misconception note first to preserve answer and steps
    if mi:
        sents = re.split(r"(?<=[.!?])\s+", mi)
        while sents and len(tokenizer.encode(_compose(" ".join(sents)), add_special_tokens=False)) > budget:
            sents.pop()
        out = _compose(" ".join(sents))

    if len(tokenizer.encode(out, add_special_tokens=False)) > budget:
        ids = tokenizer.encode(out, add_special_tokens=False)[:budget]
        out = tokenizer.decode(ids, skip_special_tokens=True).strip()
    return out


def _encode_image_b64(img_path: Path, max_side: int = 512) -> str:
    """Encode a composite problem image as base64 JPEG for Qwen2.5-VL via Ollama."""
    im = Image.open(img_path).convert("RGB")
    if max(im.size) > max_side:
        scale = max_side / float(max(im.size))
        im = im.resize(
            (max(28, int(round(im.width * scale))), max(28, int(round(im.height * scale)))),
            Image.Resampling.LANCZOS,
        )
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=90)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _extract_json_object(raw_text: str) -> Dict[str, Any]:
    """Parse JSON returned by Ollama with recovery for fenced blocks or trailing text."""
    s = (raw_text or "").strip()
    if s.startswith("```"):
        s = re.sub(r"^```(?:json)?\s*", "", s)
        s = re.sub(r"\s*```$", "", s)
    try:
        obj = json.loads(s)
        if isinstance(obj, dict):
            return obj
    except json.JSONDecodeError:
        pass
    m = re.search(r"\{.*\}", s, flags=re.DOTALL)
    if m:
        obj = json.loads(m.group(0))
        if isinstance(obj, dict):
            return obj
    raise json.JSONDecodeError("Could not locate JSON object", s, 0)


def call_ollama_json(
    model: str,
    prompt: str,
    img_b64: Optional[str] = None,
    ollama_url: str = DEFAULT_OLLAMA_URL,
    num_predict: int = 360,
    timeout: int = 180,
    retries: int = 2,
) -> Dict[str, Any]:
    """Send a structured JSON generation request to a local Ollama server."""
    payload: Dict[str, Any] = {
        "model": model,
        "prompt": prompt,
        "stream": False,
        "format": "json",
        "keep_alive": "60m",
        "options": {"temperature": 0.0, "num_predict": num_predict, "num_ctx": 2048},
    }
    if img_b64 is not None:
        payload["images"] = [img_b64]

    body = json.dumps(payload).encode("utf-8")
    last_exc: Optional[Exception] = None
    for attempt in range(retries + 1):
        req = urllib.request.Request(
            ollama_url,
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                resp_data = json.loads(resp.read().decode("utf-8"))
            return _extract_json_object(resp_data.get("response", ""))
        except Exception as exc:
            last_exc = exc
            if attempt < retries:
                time.sleep(1.0 * (attempt + 1))
    raise RuntimeError(f"Ollama call failed for model={model}: {last_exc}")


def _build_solution_prompt(rec: Dict[str, Any], has_image: bool) -> str:
    """Build an answer-anchored pedagogical solution prompt."""
    ans_type = rec.get("answer_type", "Unknown")
    canon_ans = rec.get("canonical_answer", "Unknown")
    distractors = rec.get("distractors", [])
    dist_str = "; ".join(distractors[:5]) if distractors else "N/A (open-response)"
    cc_desc = rec.get("cc_desc", "Mathematics")
    visual_note = (
        "Examine the attached problem diagram carefully alongside the text."
        if has_image
        else "Solve purely from the problem text and mathematical expression."
    )
    return (
        "You are an expert middle-school mathematics tutor writing a concise, accurate "
        "worked solution for Knowledge Tracing difficulty estimation.\n"
        f"{visual_note}\n"
        f"Curriculum Standard: {cc_desc}\n"
        f"Problem: {rec['stem_text_q']}\n"
        f"Answer Format: {ans_type}\n"
        f"OFFICIAL CORRECT ANSWER (MUST MATCH EXACTLY): {canon_ans}\n"
        f"Distractors: {dist_str}\n\n"
        "Instructions:\n"
        "1. Write step-by-step mathematical reasoning that arrives at the OFFICIAL CORRECT ANSWER.\n"
        "2. Match solution detail to the actual problem complexity (1-2 crisp steps for simple recall; "
        "full intermediate transformations for multi-step problems; 45 to 100 words total).\n"
        "3. Briefly note the most common student misconception leading to a wrong answer.\n"
        '4. Output STRICT JSON ONLY with keys: {"steps": "...", "misconceptions": "..."}'
    )


def _deterministic_fallback_solution(rec: Dict[str, Any]) -> Tuple[str, str]:
    """Generate a guaranteed-consistent CCSS+answer-anchored fallback solution."""
    cc_desc = rec.get("cc_desc", "the target mathematical standard")
    ans_type = rec.get("answer_type", "math problem")
    canon_ans = rec.get("canonical_answer", "Unknown")
    steps = (
        f"Applying {cc_desc} to solve this {ans_type.lower()} prompt, "
        f"evaluate the given mathematical quantities and constraints directly to obtain {canon_ans}."
    )
    misc = (
        "Common errors include misreading units or signs, skipping an intermediate transformation, "
        "or confusing the target relationship with a related rule."
    )
    return steps, misc


def _solve_single_problem(
    rec: Dict[str, Any],
    ollama_url: str,
    vlm_model: str,
    llm_model: str,
    timeout: int,
) -> Dict[str, Any]:
    """Generate and verify solution text T_s for one canonical problem."""
    has_img = bool(rec.get("m_img_q", 0) > 0.5 and rec.get("composite_image_path"))
    img_path = Path(rec["composite_image_path"]) if has_img else None
    use_vlm = has_img and img_path is not None and img_path.exists()

    canon_ans = rec.get("canonical_answer", "Unknown")
    ans_type = rec.get("answer_type", "Unknown")
    distractors = rec.get("distractors", [])

    # Attempt primary model (VLM for visual problems, LLM for text-only), then fallback to LLM
    attempts: List[Tuple[str, Optional[str], str]] = []
    if use_vlm and img_path is not None:
        img_b64 = _encode_image_b64(img_path)
        attempts.append((vlm_model, img_b64, "vlm"))
        attempts.append((llm_model, None, "llm_after_vlm_fail"))
    else:
        attempts.append((llm_model, None, "llm"))
        attempts.append((llm_model, None, "llm_retry"))

    last_reason = "unattempted"
    for model_name, img_b64, src_tag in attempts:
        prompt = _build_solution_prompt(rec, has_image=(img_b64 is not None))
        try:
            obj = call_ollama_json(
                model=model_name,
                prompt=prompt,
                img_b64=img_b64,
                ollama_url=ollama_url,
                timeout=timeout,
            )
            steps = str(obj.get("steps", "")).strip()
            misc = str(obj.get("misconceptions", "")).strip()
            ok, reason = verify_solution_consistency(
                steps=steps,
                misconceptions=misc,
                canonical_answer=canon_ans,
                answer_type=ans_type,
                distractors=distractors,
            )
            if ok:
                return {
                    "q_id": int(rec["q_id"]),
                    "problem_id": int(rec["problem_id"]),
                    "canonical_answer": canon_ans,
                    "steps": steps,
                    "misconceptions": misc,
                    "solution_text_s": format_solution_text_s(canon_ans, steps, misc),
                    "source": src_tag,
                    "model": model_name,
                    "verified": True,
                    "verify_reason": "ok",
                }
            last_reason = reason
        except Exception as exc:
            last_reason = f"call_error:{type(exc).__name__}"

    fb_steps, fb_misc = _deterministic_fallback_solution(rec)
    return {
        "q_id": int(rec["q_id"]),
        "problem_id": int(rec["problem_id"]),
        "canonical_answer": canon_ans,
        "steps": fb_steps,
        "misconceptions": fb_misc,
        "solution_text_s": format_solution_text_s(canon_ans, fb_steps, fb_misc),
        "source": "fallback",
        "model": "deterministic_fallback",
        "verified": False,
        "verify_reason": last_reason,
    }


def recover_solutions_ollama(
    problem_records: List[Dict[str, Any]],
    features_dir: str | Path,
    ollama_url: str = DEFAULT_OLLAMA_URL,
    vlm_model: str = "qwen2.5vl:7b",
    llm_model: str = "qwen2.5:14b",
    workers: int = 4,
    timeout: int = 180,
    drive_backup_fn: Optional[Callable[[], None]] = None,
    backup_every: int = 200,
    logger: Any = None,
) -> Dict[str, Any]:
    """
    Parallel, resumable Ollama solution recovery across all canonical problems.
    Checkpoints every completed item to `features_dir/solutions_s.jsonl` and emits
    `features_dir/solution_recovery_audit.json`.
    """
    feat_path = Path(features_dir)
    feat_path.mkdir(parents=True, exist_ok=True)
    jsonl_path = feat_path / "solutions_s.jsonl"
    audit_path = feat_path / "solution_recovery_audit.json"

    existing: Dict[int, Dict[str, Any]] = {}
    if jsonl_path.exists():
        with open(jsonl_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    item = json.loads(line)
                    existing[int(item["q_id"])] = item
                except (json.JSONDecodeError, KeyError, ValueError):
                    continue

    pending = [rec for rec in problem_records if int(rec["q_id"]) not in existing]
    if logger:
        logger.info(
            f"[Step 4] Total problems: {len(problem_records)} | Cached: {len(existing)} | "
            f"Pending: {len(pending)} | VLM={vlm_model} | LLM={llm_model} | workers={workers}"
        )

    write_lock = threading.Lock()
    if pending:
        done = 0
        with open(jsonl_path, "a", encoding="utf-8") as jf:
            with ThreadPoolExecutor(max_workers=max(1, int(workers))) as ex:
                fut_map = {
                    ex.submit(
                        _solve_single_problem,
                        rec,
                        ollama_url=ollama_url,
                        vlm_model=vlm_model,
                        llm_model=llm_model,
                        timeout=timeout,
                    ): int(rec["q_id"])
                    for rec in pending
                }
                for fut in as_completed(fut_map):
                    res = fut.result()
                    with write_lock:
                        existing[int(res["q_id"])] = res
                        jf.write(json.dumps(res, ensure_ascii=False) + "\n")
                        jf.flush()
                        done += 1
                        if logger and (done % 50 == 0 or done == len(pending)):
                            verified_n = sum(1 for v in existing.values() if v.get("verified"))
                            logger.info(
                                f"  [Step 4] Completed {done}/{len(pending)} "
                                f"(verified: {verified_n}/{len(existing)})"
                            )
                        if drive_backup_fn and backup_every > 0 and done % backup_every == 0:
                            drive_backup_fn()

    source_counts: Dict[str, int] = {}
    verified_count = 0
    for item in existing.values():
        src = str(item.get("source", "unknown"))
        source_counts[src] = source_counts.get(src, 0) + 1
        if item.get("verified"):
            verified_count += 1

    total = len(problem_records)
    audit = {
        "total_problems": total,
        "completed_records": len(existing),
        "verified_count": verified_count,
        "fallback_count": source_counts.get("fallback", 0),
        "pass_rate": float(verified_count / max(1, total)),
        "source_counts": source_counts,
        "vlm_model": vlm_model,
        "llm_model": llm_model,
    }
    with open(audit_path, "w", encoding="utf-8") as f:
        json.dump(audit, f, indent=2, ensure_ascii=False)
    if drive_backup_fn:
        drive_backup_fn()
    return audit
