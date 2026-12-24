"""
HTML/MathML/Wiris Text Cleaning, Multi-Host Image Recovery, 4-Tier Verification,
and Letterbox Spatial Mask Generation for FoundationalASSIST.

Uses BeautifulSoup4 (`html.parser`) to build fault-tolerant DOM trees directly
extending the original FoundationalASSIST `clean_utils.py` logic with full MathML
support (`<mfrac>`, `<msup>`, `<msub>`, `<msubsup>`, `<msqrt>`, `<mroot>`,
`<mfenced>`, `<mo>`, `<mn>`, `<mi>`, `<mtext>`, `<mrow>`, `<math>`, `<mpadded>`,
`<mstyle>`), Wiris formula image decoding, table flattening, strict anti-leakage
filtering on `Fill-in Options`, concurrent multi-host image recovery with 4-tier
byte/image verification, MD5 deduplication, and 7x7 Letterbox `M_patch_q` masks.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import html
import io
import json
import math
from pathlib import Path
import re
import threading
import time
from typing import Any, Callable, Dict, List, Optional, Tuple
import unicodedata
import urllib.error
import urllib.request

from bs4 import BeautifulSoup, NavigableString
import numpy as np
from PIL import Image


USER_AGENT = (
    "Mozilla/5.0 (compatible; KT-MMKT-Research/1.0; "
    "+https://github.com/nbao0208/kt-mmkt-research)"
)

# Regex patterns to guard against accidental answer-key leakage inside stem text T_q
LEAKAGE_PATTERNS: List[re.Pattern[str]] = [
    re.compile(r"\bcorrect\s+answer\s*(is|:)", re.IGNORECASE),
    re.compile(r"\bofficial\s+key\b", re.IGNORECASE),
    re.compile(r"\bstandard\s+answer\s*:", re.IGNORECASE),
    re.compile(r"\bsolution\s+analysis\s*:", re.IGNORECASE),
    re.compile(r"\banswer\s+key\s*:", re.IGNORECASE),
]

MATH_OPERATORS = {"÷", "×", "·", "+", "-", "−", "=", "<", ">", "≤", "≥", "≠", "≈"}

IMAGE_MAGIC_BYTES: Tuple[Tuple[bytes, str], ...] = (
    (b"\x89PNG\r\n\x1a\n", "image/png"),
    (b"\xff\xd8\xff", "image/jpeg"),
    (b"GIF87a", "image/gif"),
    (b"GIF89a", "image/gif"),
    (b"BM", "image/bmp"),
)

# Answer types whose `Fill-in Options` field MUST NEVER be placed in stem text T_q
# because it contains the answer key or the exact correct ordering.
FORBIDDEN_FILL_IN_OPT_TYPES = {
    "numeric",
    "algebraic expression",
    "exact match",
    "exact fraction",
    "numeric expression",
    "ordering",
}


def is_wiris_image(src: str) -> bool:
    """Return True if an `<img>` source points to a Wiris inline math equation render."""
    low = (src or "").strip().lower()
    return ("wiris" in low) or ("pluginwiris" in low)


def parse_mathml_element(elem: Any) -> str:
    """
    Recursively convert a BeautifulSoup MathML element into readable inline math text.
    Supports nested fractions, superscripts, subscripts, sub-superscripts, square roots,
    nth roots, fenced expressions, operators, identifiers, and grouped rows.
    """
    if elem is None:
        return ""
    if isinstance(elem, NavigableString):
        return str(elem).strip()
    tag = (getattr(elem, "name", None) or "").lower()
    if not tag:
        return str(elem).strip()

    children = [c for c in elem.children if getattr(c, "name", None)]

    if tag == "mfrac":
        if len(children) >= 2:
            num = parse_mathml_element(children[0])
            denom = parse_mathml_element(children[1])
            return f"({num}/{denom})"
        return elem.get_text(strip=True)

    if tag == "msup":
        if len(children) >= 2:
            base = parse_mathml_element(children[0])
            exp = parse_mathml_element(children[1])
            return f"{base}^{exp}"
        return elem.get_text(strip=True)

    if tag == "msub":
        if len(children) >= 2:
            base = parse_mathml_element(children[0])
            sub = parse_mathml_element(children[1])
            return f"{base}_{sub}"
        return elem.get_text(strip=True)

    if tag == "msubsup":
        if len(children) >= 3:
            base = parse_mathml_element(children[0])
            sub = parse_mathml_element(children[1])
            sup = parse_mathml_element(children[2])
            return f"{base}_{sub}^{sup}"
        return parse_mathml_children(elem)

    if tag == "msqrt":
        return f"√({parse_mathml_children(elem)})"

    if tag == "mroot":
        if len(children) >= 2:
            radicand = parse_mathml_element(children[0])
            degree = parse_mathml_element(children[1])
            return f"root({degree}, {radicand})"
        return f"√({parse_mathml_children(elem)})"

    if tag == "mfenced":
        open_ch = elem.get("open", "(")
        close_ch = elem.get("close", ")")
        sep = elem.get("separators", ",")
        sep_str = sep[0] if sep else ","
        parts = [parse_mathml_element(c) for c in children]
        return f"{open_ch}{f'{sep_str} '.join(parts)}{close_ch}"

    if tag == "mo":
        op = elem.get_text(strip=True)
        if op in MATH_OPERATORS:
            return f" {op} "
        return op

    if tag in ("mn", "mi", "mtext"):
        return elem.get_text(strip=True)

    if tag in ("mrow", "math", "mpadded", "mstyle", "semantics", "mtable", "mtr", "mtd"):
        return parse_mathml_children(elem)

    return elem.get_text(strip=True)


def parse_mathml_children(elem: Any) -> str:
    """Parse all direct child nodes (text and tags) of a MathML container element."""
    parts: List[str] = []
    for child in elem.children:
        if isinstance(child, NavigableString):
            txt = str(child).strip()
            if txt:
                parts.append(txt)
        elif getattr(child, "name", None):
            parsed = parse_mathml_element(child)
            if parsed:
                parts.append(parsed)
    return "".join(parts)


def _decode_wiris_mathml(raw_mathml: str) -> str:
    """Decode Wiris-encoded MathML attribute strings into clean inline math text."""
    math_str = (
        raw_mathml.replace("«", "<")
        .replace("»", ">")
        .replace("¨", '"')
    )
    msoup = BeautifulSoup(math_str, "html.parser")
    math_elem = msoup.find("math")
    if math_elem is not None:
        mtext = parse_mathml_element(math_elem)
    else:
        mtext = msoup.get_text(separator="")
    mtext = (
        mtext.replace("§#247;", "÷")
        .replace("§#215;", "×")
        .replace("§#8722;", "-")
        .replace("§#160;", " ")
        .replace("§#183;", "·")
        .replace("§#", "&#")
    )
    mtext = html.unescape(mtext).strip()
    return mtext


def normalize_plain_math_text(text: str) -> str:
    """Normalize Unicode compatibility characters, blanks, and whitespace."""
    if not text:
        return ""
    out = html.unescape(str(text))
    out = unicodedata.normalize("NFKC", out)
    # Normalize unicode empty boxes and long underscore blanks without breaking subscripts like x_1
    out = re.sub(r"[□▢◻⬜■▪]+", " [BLANK] ", out)
    out = re.sub(r"\\boxed\{\s*\}", " [BLANK] ", out)
    out = re.sub(r"(?<![A-Za-z0-9_\\])_{2,}(?![A-Za-z0-9_{])", " [BLANK] ", out)
    out = re.sub(r"\s+", " ", out).strip()
    return out


def classify_image_host(raw_src: str) -> str:
    """Classify a raw `<img>` src string into a canonical host bucket for audit logging."""
    src = (raw_src or "").strip()
    low = src.lower()
    if low.startswith("data:image"):
        return "data_uri"
    if low.startswith("/images/"):
        return "relative_images_assistments"
    if "resources.assistments.org" in low:
        return "resources_assistments_org"
    if "cms-k12oer-staging.s3.amazonaws.com" in low:
        return "s3_cms_k12oer_staging"
    if "openupresources.org" in low:
        return "openupresources_org"
    if "illustrativemathematics.org" in low:
        return "illustrativemathematics_org"
    if "app.assistments.org" in low:
        return "app_assistments_org"
    if low.startswith("http://") or low.startswith("https://") or low.startswith("//"):
        return "other_http"
    return "other_relative"


def resolve_candidate_image_urls(raw_src: str) -> Tuple[str, List[str]]:
    """
    Resolve a raw HTML image `src` into its host category and ordered HTTPS candidate URLs.

    Returns:
        Tuple of (host_category, ordered_candidate_urls).
    """
    src = (raw_src or "").strip()
    host_cat = classify_image_host(src)
    if not src:
        return host_cat, []
    if src.lower().startswith("data:image"):
        return host_cat, [src]
    if src.startswith("//"):
        return host_cat, [f"https:{src}"]
    if src.startswith("/images/"):
        return host_cat, [
            f"https://app.assistments.org{src}",
            f"https://www.assistments.org{src}",
            f"https://new.assistments.org{src}",
        ]
    if src.startswith("/"):
        return host_cat, [
            f"https://app.assistments.org{src}",
            f"https://www.assistments.org{src}",
        ]
    if src.lower().startswith("http://"):
        https_ver = "https://" + src[len("http://"):]
        return host_cat, [https_ver, src]
    if src.lower().startswith("https://"):
        return host_cat, [src]
    return host_cat, []


def clean_html_and_extract_images(
    html_str: Any,
    img_start_idx: int = 0,
) -> Tuple[str, List[Dict[str, str]]]:
    """
    Clean an HTML fragment using BeautifulSoup4 while preserving inline MathML,
    Wiris equations, tables, and extracting all non-Wiris image references.

    Args:
        html_str: Raw HTML string (or NaN/None).
        img_start_idx: Starting index for `[IMG_k]` placeholders so body + options
            maintain globally unique placeholders per problem.

    Returns:
        Tuple of (cleaned_text, extracted_real_images).
    """
    if html_str is None:
        return "", []
    try:
        if isinstance(html_str, float) and math.isnan(html_str):
            return "", []
    except Exception:
        pass
    raw = str(html_str).strip()
    if not raw or raw.lower() == "nan":
        return "", []

    soup = BeautifulSoup(raw, "html.parser")
    extracted_imgs: List[Dict[str, str]] = []
    img_idx = int(img_start_idx)

    # 1. Convert inline <math> elements into readable inline math strings
    for math_tag in soup.find_all("math"):
        parsed = parse_mathml_element(math_tag)
        math_tag.replace_with(f" {parsed} ")

    # 2. Separate Wiris inline equation images from genuine visual diagrams
    for img_tag in soup.find_all("img"):
        src = (img_tag.get("src") or "").strip()
        alt = (img_tag.get("alt") or "").strip()
        data_mathml = img_tag.get("data-mathml") or ""

        if is_wiris_image(src):
            if alt and alt.upper() not in ("NO ALT", "NONE"):
                img_tag.replace_with(f" [{alt}] ")
            elif data_mathml:
                decoded = _decode_wiris_mathml(data_mathml)
                img_tag.replace_with(f" [{decoded}] " if decoded else " [math] ")
            else:
                img_tag.replace_with(" [math] ")
            continue

        host_cat = classify_image_host(src)
        clean_alt = ""
        if alt and alt.upper() not in ("NO ALT", "NONE", "N/A"):
            clean_alt = re.sub(r"\s+", " ", html.unescape(alt)).strip()

        extracted_imgs.append(
            {
                "placeholder": f"[IMG_{img_idx}]",
                "raw_src": src,
                "alt": clean_alt,
                "host_category": host_cat,
            }
        )
        if clean_alt:
            img_tag.replace_with(f" [IMG_{img_idx}: {clean_alt[:120]}] ")
        else:
            img_tag.replace_with(f" [IMG_{img_idx}] ")
        img_idx += 1

    # 3. Flatten HTML tables into structured text
    for table_tag in soup.find_all("table"):
        rows: List[str] = []
        for tr in table_tag.find_all("tr"):
            cells = [td.get_text(" ", strip=True) for td in tr.find_all(["td", "th"])]
            cells = [re.sub(r"\s+", " ", c).strip() for c in cells]
            if any(cells):
                rows.append(" | ".join(cells))
        if rows:
            table_tag.replace_with(f" [Table: {' ; '.join(rows)}] ")
        else:
            table_tag.decompose()

    # 4. Drop non-content tags if present
    for tag in soup.find_all(["script", "style"]):
        tag.decompose()

    text = soup.get_text(separator=" ")
    return normalize_plain_math_text(text), extracted_imgs


def split_mc_options(raw_mc_opts: Any) -> List[str]:
    """Split ASSISTments `Multiple Choice Options` delimited by '||'."""
    if raw_mc_opts is None:
        return []
    raw = str(raw_mc_opts).strip()
    if not raw or raw.lower() in ("nan", "n/a", "none"):
        return []
    return [part.strip() for part in raw.split("||") if part.strip()]


def split_dropdown_options(raw_fill_opts: Any) -> List[str]:
    """Split `Drop Down` choices in `Fill-in Options` delimited by '</p>,'."""
    if raw_fill_opts is None:
        return []
    raw = str(raw_fill_opts).strip()
    if not raw or raw.lower() in ("nan", "n/a", "none"):
        return []
    if "</p>," in raw.lower():
        parts = re.split(r"</p>\s*,", raw, flags=re.IGNORECASE)
        return [p.strip() for p in parts if p.strip()]
    if "||" in raw:
        return [p.strip() for p in raw.split("||") if p.strip()]
    return [p.strip() for p in raw.split(",") if p.strip()]


def _has_leakage(text: str) -> bool:
    """Return True if any forbidden answer-key pattern appears in stem text."""
    return any(pat.search(text) for pat in LEAKAGE_PATTERNS)


def sanitize_stem_text(text: str) -> str:
    """Strip any accidental leakage markers from stem text T_q."""
    out = text
    for pat in LEAKAGE_PATTERNS:
        out = pat.sub("", out)
    return re.sub(r"\s+", " ", out).strip()


def build_stem_text_q(
    problem_row: Dict[str, Any],
    cc_meta: Dict[str, Any],
    tokenizer: Any = None,
    max_tokens: int = 128,
) -> Tuple[str, List[Dict[str, str]]]:
    """
    Construct canonical leak-free stem text T_q and extract all real image references.

    ANTI-LEAKAGE GUARANTEE:
        - `Multiple Choice` and `Check All That Apply` include cleaned `Multiple Choice Options`.
        - `Drop Down` includes `Fill-in Options` sorted alphabetically so choice order never
          exposes the answer key.
        - `Numeric`, `Algebraic Expression`, `Exact Match`, `Exact Fraction`,
          `Numeric Expression`, and `Ordering` NEVER include `Fill-in Options` because that
          column holds the answer key or the exact sorted solution order.
    """
    body_text, imgs = clean_html_and_extract_images(problem_row.get("Problem Body", ""), img_start_idx=0)
    ans_type = str(problem_row.get("Answer Types", "") or "").strip()
    ans_type_low = ans_type.lower()

    options_texts: List[str] = []
    if "multiple choice" in ans_type_low or "check all" in ans_type_low:
        raw_opts = split_mc_options(problem_row.get("Multiple Choice Options"))
        for idx, opt_html in enumerate(raw_opts):
            letter = chr(ord("A") + idx) if idx < 26 else str(idx + 1)
            opt_txt, opt_imgs = clean_html_and_extract_images(opt_html, img_start_idx=len(imgs))
            for im in opt_imgs:
                im["source_field"] = f"mc_option_{letter}"
            imgs.extend(opt_imgs)
            options_texts.append(f"{letter}: {opt_txt}" if opt_txt else f"{letter}: [option]")
    elif "drop down" in ans_type_low:
        raw_opts = split_dropdown_options(problem_row.get("Fill-in Options"))
        cleaned_dd: List[str] = []
        for opt_html in raw_opts:
            opt_txt, _ = clean_html_and_extract_images(opt_html, img_start_idx=len(imgs))
            if opt_txt:
                cleaned_dd.append(opt_txt)
        # Sort alphabetically so original answer order cannot leak
        for opt_txt in sorted(set(cleaned_dd), key=lambda s: s.lower()):
            options_texts.append(opt_txt)
    else:
        # Strictly exclude Fill-in Options for Numeric/Algebraic/Exact/Ordering
        assert (
            ans_type_low in FORBIDDEN_FILL_IN_OPT_TYPES
            or any(ft in ans_type_low for ft in FORBIDDEN_FILL_IN_OPT_TYPES)
            or not options_texts
        )

    for im in imgs:
        im.setdefault("source_field", "problem_body")

    grade = cc_meta.get("grade_label", "Unknown")
    domain_name = cc_meta.get("domain_name", "Mathematics")
    standards = cc_meta.get("standards_str", "General")

    prefix = f"[GRADE: {grade} | DOMAIN: {domain_name} | STANDARD: {standards}] Question: "
    body_clean = sanitize_stem_text(body_text) if body_text else "[Problem text unavailable]"
    format_seg = f" [SEP] Format: {ans_type or 'Unknown'}"
    opt_seg = f" | Options: {' ; '.join(options_texts)}" if options_texts else ""

    full_text = f"{prefix}{body_clean}{format_seg}{opt_seg}".strip()

    # Enforce token budget (keeping CCSS prefix and stem body intact before compacting options)
    budget = max(32, int(max_tokens) - 4)
    if tokenizer is not None:
        if len(tokenizer.encode(full_text, add_special_tokens=False)) > budget and options_texts:
            compact_opts = [o[:32].rstrip() for o in options_texts]
            opt_seg_short = f" | Options: {' ; '.join(compact_opts)}"
            full_text = f"{prefix}{body_clean}{format_seg}{opt_seg_short}".strip()
        if len(tokenizer.encode(full_text, add_special_tokens=False)) > budget and options_texts:
            full_text = f"{prefix}{body_clean}{format_seg}".strip()
        if len(tokenizer.encode(full_text, add_special_tokens=False)) > budget:
            ids = tokenizer.encode(full_text, add_special_tokens=False)[:budget]
            full_text = tokenizer.decode(ids, skip_special_tokens=True).strip()
    else:
        # Lightweight char-level safeguard when tokenizer is absent (e.g., CPU-only unit tests)
        if len(full_text) > budget * 6 and options_texts:
            compact_opts = [o[:32].rstrip() for o in options_texts]
            full_text = f"{prefix}{body_clean}{format_seg} | Options: {' ; '.join(compact_opts)}".strip()

    if _has_leakage(full_text):
        full_text = sanitize_stem_text(full_text)
    return full_text, imgs


def _composite_rgba_on_white(img: Image.Image) -> Image.Image:
    """Alpha-composite any RGBA/LA/P image cleanly onto a pure white RGB background."""
    if img.mode in ("RGBA", "LA") or (img.mode == "P" and "transparency" in img.info):
        rgba = img.convert("RGBA")
        bg = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
        return Image.alpha_composite(bg, rgba).convert("RGB")
    return img.convert("RGB")


def _detect_magic_mime(raw_bytes: bytes) -> Optional[str]:
    """Detect image MIME type from leading magic bytes when Content-Type is missing."""
    for magic, mime in IMAGE_MAGIC_BYTES:
        if raw_bytes.startswith(magic):
            return mime
    if len(raw_bytes) >= 12 and raw_bytes[:4] == b"RIFF" and raw_bytes[8:12] == b"WEBP":
        return "image/webp"
    return None


def verify_image_bytes(
    raw_bytes: bytes,
    content_type: str = "",
    min_dim: int = 16,
    max_dim: int = 8192,
    min_pixel_std: float = 1.0,
) -> Tuple[bool, str, Optional[Dict[str, Any]]]:
    """
    4-tier verification for downloaded image bytes:
      1. Content-Type must be `image/*` (or matching binary image magic bytes; strictly rejects HTML).
      2. PIL `verify()` and full decode/convert must succeed without error.
      3. Dimensions must lie in `[min_dim, max_dim]` and RGB pixel std must exceed `min_pixel_std`
         (filtering empty white/black frames and 1x1 tracking pixels).
      4. Computes canonical MD5 digest of raw bytes for deduplication.
    """
    if not raw_bytes or len(raw_bytes) < 32:
        return False, "empty_or_too_small_bytes", None

    ct_low = (content_type or "").split(";")[0].strip().lower()
    if "text/html" in ct_low or raw_bytes.lstrip()[:16].lower().startswith((b"<!doctype", b"<html")):
        return False, "html_response_not_image", None

    magic_mime = _detect_magic_mime(raw_bytes)
    if not ct_low.startswith("image/") and magic_mime is None:
        return False, f"invalid_content_type:{ct_low or 'none'}", None

    # Tier 2: PIL structural integrity check + full pixel decode
    try:
        with Image.open(io.BytesIO(raw_bytes)) as im_check:
            im_check.verify()
        with Image.open(io.BytesIO(raw_bytes)) as im_load:
            im_rgb = _composite_rgba_on_white(im_load)
            w, h = im_rgb.size
            orig_mode = im_load.mode
    except Exception as exc:
        return False, f"pil_decode_error:{type(exc).__name__}", None

    # Tier 3: Dimension bounds and non-trivial pixel variance
    if w < min_dim or h < min_dim:
        return False, f"dim_too_small:{w}x{h}", None
    if w > max_dim or h > max_dim:
        return False, f"dim_too_large:{w}x{h}", None

    arr = np.asarray(im_rgb, dtype=np.float32)
    pixel_std = float(arr.std())
    if pixel_std <= min_pixel_std:
        return False, f"blank_or_uniform_image:std={pixel_std:.3f}", None

    # Tier 4: Canonical MD5 fingerprint
    md5_hex = hashlib.md5(raw_bytes).hexdigest()
    meta = {
        "md5": md5_hex,
        "width": int(w),
        "height": int(h),
        "orig_mode": orig_mode,
        "pixel_std": round(pixel_std, 4),
        "content_type": ct_low or (magic_mime or "unknown"),
        "byte_size": len(raw_bytes),
    }
    return True, "ok", meta


def _fetch_single_url_with_fallback(
    raw_src: str,
    timeout: int = 15,
    max_retries: int = 2,
    min_dim: int = 16,
    max_dim: int = 8192,
    min_pixel_std: float = 1.0,
) -> Tuple[Dict[str, Any], Optional[bytes]]:
    """Attempt downloading and 4-tier verifying one raw image URL across candidate hosts."""
    import base64

    host_cat, candidates = resolve_candidate_image_urls(raw_src)
    if not candidates:
        return (
            {
                "raw_src": raw_src,
                "host_category": host_cat,
                "ok": False,
                "reason": "no_candidate_url",
                "used_url": None,
                "md5": None,
            },
            None,
        )

    last_reason = "unknown_error"
    for cand_url in candidates:
        if cand_url.lower().startswith("data:image"):
            try:
                header, b64_data = cand_url.split(",", 1)
                ct = header.split(";")[0].replace("data:", "")
                raw_bytes = base64.b64decode(b64_data)
                ok, reason, meta = verify_image_bytes(
                    raw_bytes, ct, min_dim=min_dim, max_dim=max_dim, min_pixel_std=min_pixel_std
                )
                if ok and meta is not None:
                    return (
                        {
                            "raw_src": raw_src,
                            "host_category": host_cat,
                            "ok": True,
                            "reason": "ok",
                            "used_url": "data_uri",
                            **meta,
                        },
                        raw_bytes,
                    )
                last_reason = reason
            except Exception as exc:
                last_reason = f"data_uri_error:{type(exc).__name__}"
            continue

        for attempt in range(max_retries + 1):
            req = urllib.request.Request(cand_url, headers={"User-Agent": USER_AGENT})
            try:
                with urllib.request.urlopen(req, timeout=timeout) as resp:
                    status = int(getattr(resp, "status", 200))
                    if status != 200:
                        last_reason = f"http_{status}"
                        continue
                    ct = resp.headers.get("Content-Type", "")
                    raw_bytes = resp.read()
                ok, reason, meta = verify_image_bytes(
                    raw_bytes, ct, min_dim=min_dim, max_dim=max_dim, min_pixel_std=min_pixel_std
                )
                if ok and meta is not None:
                    return (
                        {
                            "raw_src": raw_src,
                            "host_category": host_cat,
                            "ok": True,
                            "reason": "ok",
                            "used_url": cand_url,
                            **meta,
                        },
                        raw_bytes,
                    )
                last_reason = reason
                break  # Content failed verification; try next host instead of retrying same bad payload
            except urllib.error.HTTPError as exc:
                last_reason = f"http_{exc.code}"
                if exc.code in (400, 401, 403, 404, 410):
                    break  # Deterministic failure on this host
                if attempt < max_retries:
                    time.sleep(0.5 * (attempt + 1))
            except Exception as exc:
                last_reason = f"net_error:{type(exc).__name__}"
                if attempt < max_retries:
                    time.sleep(0.5 * (attempt + 1))

    return (
        {
            "raw_src": raw_src,
            "host_category": host_cat,
            "ok": False,
            "reason": last_reason,
            "used_url": None,
            "md5": None,
        },
        None,
    )


def recover_problem_images(
    problem_records: List[Dict[str, Any]],
    features_dir: str | Path,
    max_workers: int = 8,
    timeout: int = 15,
    max_retries: int = 2,
    min_dim: int = 16,
    max_dim: int = 8192,
    min_pixel_std: float = 1.0,
    drive_backup_fn: Optional[Callable[[], None]] = None,
    logger: Any = None,
) -> Dict[str, Any]:
    """
    Concurrently download, verify (4-tier), MD5-deduplicate, and cache real images
    referenced by `problem_records`. Incrementally resumes from `image_url_cache.jsonl`.

    Saves verified PNGs (alpha-composited on white) under `features_dir/raw_images/<md5>.png`
    and writes per-host and per-problem statistics to `features_dir/image_recovery_audit.json`.
    """
    feat_path = Path(features_dir)
    raw_img_dir = feat_path / "raw_images"
    raw_img_dir.mkdir(parents=True, exist_ok=True)
    cache_path = feat_path / "image_url_cache.jsonl"
    audit_path = feat_path / "image_recovery_audit.json"

    # Load incremental cache of already fetched URLs
    url_cache: Dict[str, Dict[str, Any]] = {}
    if cache_path.exists():
        with open(cache_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                    if "raw_src" in rec:
                        # If previously ok, verify file still exists on disk
                        if rec.get("ok") and rec.get("md5"):
                            if (raw_img_dir / f"{rec['md5']}.png").exists():
                                url_cache[rec["raw_src"]] = rec
                        else:
                            url_cache[rec["raw_src"]] = rec
                except json.JSONDecodeError:
                    continue

    # Collect unique raw URLs across all problems
    all_raw_urls: List[str] = []
    seen_urls = set()
    for rec in problem_records:
        for im in rec.get("images", []):
            src = (im.get("raw_src") or "").strip()
            if src and src not in seen_urls:
                seen_urls.add(src)
                all_raw_urls.append(src)

    pending_urls = [u for u in all_raw_urls if u not in url_cache]
    if logger:
        logger.info(
            f"[Step 3] Unique non-Wiris image URLs: {len(all_raw_urls)} | "
            f"Cached: {len(url_cache)} | Pending fetch: {len(pending_urls)}"
        )

    write_lock = threading.Lock()
    if pending_urls:
        completed = 0
        with open(cache_path, "a", encoding="utf-8") as cf:
            with ThreadPoolExecutor(max_workers=max(1, int(max_workers))) as ex:
                fut_map = {
                    ex.submit(
                        _fetch_single_url_with_fallback,
                        u,
                        timeout=timeout,
                        max_retries=max_retries,
                        min_dim=min_dim,
                        max_dim=max_dim,
                        min_pixel_std=min_pixel_std,
                    ): u
                    for u in pending_urls
                }
                for fut in as_completed(fut_map):
                    res, raw_bytes = fut.result()
                    if res.get("ok") and raw_bytes is not None and res.get("md5"):
                        out_png = raw_img_dir / f"{res['md5']}.png"
                        if not out_png.exists():
                            with Image.open(io.BytesIO(raw_bytes)) as im_in:
                                im_clean = _composite_rgba_on_white(im_in)
                                im_clean.save(out_png, format="PNG")
                    with write_lock:
                        url_cache[res["raw_src"]] = res
                        cf.write(json.dumps(res, ensure_ascii=False) + "\n")
                        completed += 1
                        if logger and (completed % 100 == 0 or completed == len(pending_urls)):
                            ok_so_far = sum(1 for r in url_cache.values() if r.get("ok"))
                            logger.info(
                                f"  [Step 3] Fetched {completed}/{len(pending_urls)} URLs "
                                f"(total verified ok: {ok_so_far}/{len(url_cache)})"
                            )
                        if drive_backup_fn and completed % 250 == 0:
                            cf.flush()
                            drive_backup_fn()

    # Build per-host and per-problem recovery statistics
    host_stats: Dict[str, Dict[str, Any]] = {}
    error_counts: Dict[str, int] = {}
    unique_md5s = set()

    for src in all_raw_urls:
        res = url_cache.get(src, {"host_category": classify_image_host(src), "ok": False, "reason": "unfetched"})
        hc = res.get("host_category", "unknown")
        hs = host_stats.setdefault(hc, {"total": 0, "ok": 0, "failed": 0})
        hs["total"] += 1
        if res.get("ok"):
            hs["ok"] += 1
            if res.get("md5"):
                unique_md5s.add(res["md5"])
        else:
            hs["failed"] += 1
            reason = str(res.get("reason", "unknown"))
            error_counts[reason] = error_counts.get(reason, 0) + 1

    status_counts = {
        "pure_text": 0,
        "recovered_full": 0,
        "recovered_partial": 0,
        "missing_all": 0,
    }
    problem_image_map: Dict[str, Dict[str, Any]] = {}
    for rec in problem_records:
        qid = str(rec["q_id"])
        imgs = rec.get("images", [])
        if not imgs:
            status = "pure_text"
            recovered_paths: List[str] = []
        else:
            recovered_md5s: List[str] = []
            seen_local = set()
            for im in imgs:
                src = (im.get("raw_src") or "").strip()
                res = url_cache.get(src)
                if res and res.get("ok") and res.get("md5"):
                    md5_val = res["md5"]
                    p = raw_img_dir / f"{md5_val}.png"
                    if p.exists() and md5_val not in seen_local:
                        seen_local.add(md5_val)
                        recovered_md5s.append(md5_val)
            recovered_paths = [str(raw_img_dir / f"{m}.png") for m in recovered_md5s]
            n_ok = sum(1 for im in imgs if url_cache.get((im.get("raw_src") or "").strip(), {}).get("ok"))
            if n_ok == 0:
                status = "missing_all"
            elif n_ok == len(imgs):
                status = "recovered_full"
            else:
                status = "recovered_partial"
        status_counts[status] += 1
        problem_image_map[qid] = {
            "status": status,
            "num_expected": len(imgs),
            "num_recovered": len(recovered_paths),
            "recovered_paths": recovered_paths,
        }

    audit = {
        "total_unique_urls": len(all_raw_urls),
        "verified_ok_urls": sum(1 for s in all_raw_urls if url_cache.get(s, {}).get("ok")),
        "failed_urls": sum(1 for s in all_raw_urls if not url_cache.get(s, {}).get("ok")),
        "unique_verified_md5_images": len(unique_md5s),
        "host_stats": host_stats,
        "error_breakdown": dict(sorted(error_counts.items(), key=lambda x: -x[1])),
        "problem_status_counts": status_counts,
        "problem_image_map": problem_image_map,
    }
    with open(audit_path, "w", encoding="utf-8") as f:
        json.dump(audit, f, indent=2, ensure_ascii=False)
    if drive_backup_fn:
        drive_backup_fn()
    return audit


def composite_multiple_images(
    image_paths: List[Path],
    gap: int = 8,
) -> Image.Image:
    """
    Composite one or more verified RGB images onto a clean white canvas with `gap` px spacing.
    Uses vertical stack for 2 images and 2xN grid for 3+ images to preserve aspect readability.
    """
    pil_imgs = [_composite_rgba_on_white(Image.open(p)) for p in image_paths]
    if len(pil_imgs) == 1:
        return pil_imgs[0]

    if len(pil_imgs) == 2:
        w = max(im.width for im in pil_imgs)
        h = pil_imgs[0].height + gap + pil_imgs[1].height
        canvas = Image.new("RGB", (w, h), (255, 255, 255))
        y = 0
        for im in pil_imgs:
            x = (w - im.width) // 2
            canvas.paste(im, (x, y))
            y += im.height + gap
        return canvas

    cols = 2
    rows = int(math.ceil(len(pil_imgs) / cols))
    cell_w = max(im.width for im in pil_imgs)
    cell_h = max(im.height for im in pil_imgs)
    canvas = Image.new(
        "RGB",
        (cols * cell_w + (cols - 1) * gap, rows * cell_h + (rows - 1) * gap),
        (255, 255, 255),
    )
    for idx, im in enumerate(pil_imgs):
        r, c = divmod(idx, cols)
        x0 = c * (cell_w + gap) + (cell_w - im.width) // 2
        y0 = r * (cell_h + gap) + (cell_h - im.height) // 2
        canvas.paste(im, (x0, y0))
    return canvas


def composite_and_letterbox_image(
    image_paths: List[Path],
    out_path: Optional[Path] = None,
    target_size: int = 224,
    grid_size: int = 7,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    """
    Composite verified images for one problem, apply aspect-ratio-preserving Letterbox
    resize onto a white `target_size x target_size` canvas, and compute exact `7x7`
    spatial patch masks (`patch_valid_mask` and `M_patch_q`).

    Returns:
        Tuple of:
          - patch_valid_mask: bool array [49]
          - M_patch_q: float32 array [49] with 0.0 on valid cells and -1e9 on padded cells
          - meta: dictionary recording original size, resized bbox, and valid patch count
    """
    comp = composite_multiple_images(image_paths, gap=8)
    orig_w, orig_h = comp.size
    scale = float(target_size) / float(max(orig_w, orig_h, 1))
    new_w = max(1, min(target_size, int(round(orig_w * scale))))
    new_h = max(1, min(target_size, int(round(orig_h * scale))))

    resized = comp.resize((new_w, new_h), Image.Resampling.BICUBIC)
    canvas = Image.new("RGB", (target_size, target_size), (255, 255, 255))
    x0 = (target_size - new_w) // 2
    y0 = (target_size - new_h) // 2
    x1 = x0 + new_w
    y1 = y0 + new_h
    canvas.paste(resized, (x0, y0))

    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        canvas.save(out_path, format="PNG")

    # Compute exact 7x7 cell overlap against placed image bbox [x0, y0, x1, y1]
    cell_sz = float(target_size) / float(grid_size)
    valid = np.zeros(grid_size * grid_size, dtype=bool)
    for r in range(grid_size):
        cy0, cy1 = r * cell_sz, (r + 1) * cell_sz
        for c in range(grid_size):
            cx0, cx1 = c * cell_sz, (c + 1) * cell_sz
            inter_w = max(0.0, min(cx1, float(x1)) - max(cx0, float(x0)))
            inter_h = max(0.0, min(cy1, float(y1)) - max(cy0, float(y0)))
            if inter_w > 0.0 and inter_h > 0.0:
                valid[r * grid_size + c] = True

    # Guarantee center cell (3, 3) is always valid to prevent Softmax NaN
    center_idx = (grid_size // 2) * grid_size + (grid_size // 2)
    if not valid.any():
        valid[center_idx] = True

    m_patch = np.where(valid, 0.0, -1e9).astype(np.float32)
    meta = {
        "orig_w": int(orig_w),
        "orig_h": int(orig_h),
        "bbox": [int(x0), int(y0), int(x1), int(y1)],
        "num_valid_patches": int(valid.sum()),
        "num_images_composited": len(image_paths),
    }
    return valid, m_patch, meta
