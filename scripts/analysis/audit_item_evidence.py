"""
Item-Level Content-Grounded Plausibility Audit (Tiers 1, 2, 3) for ACD-MMKTv3 vs ACD-MMKTv3.1.

Evaluates whether model-generated item-level evidence (E_t Tiers 1, 2, 3) is genuinely
plausible when audited against actual question stems, options, solutions, and 224x224
letterboxed images across the entire item banks of Eedi (948 items) and XES3G5M (7,652 items):

1. Tier 3 Text Attribution (beta_txt_q, beta_txt_s):
   - Mutually exclusive token taxonomy (special, punctuation, structure/option markers,
     stopwords/function words, math numbers/symbols, substantive math content words).
   - Structural zone breakdown on Eedi (curriculum prefix vs stem body vs options;
     answer prefix vs solution steps vs misconception notes).
   - Attention entropy, effective token ratio, and top-1 sink frequency tables.

2. Tier 3 Visual Cross-Attention (A_cross_q) & Cognitive Gate (bar_lambda_q):
   - Full-bank batched forward pass through Subsystem 1 across all 495 Eedi and
     2,221 XES3G5M visual questions for both v3 and v3.1 (Pairwise GCN).
   - Concentration, static positional sink test, within-question token-conditioning
     sensitivity (is it genuinely text-guided or collapsed?), and pixel-level alignment
     with foreground ink density, edge density, and color saturation on 224x224 PNGs.

3. Tier 2 Difficulty Decomposition & LLTM-R (epsilon_q):
   - Convergent & discriminant validity against objective content complexity proxies.
   - Partial correlation test for Mayer-Sweller visual load (delta_mu_vis vs visual
     complexity controlling for residual difficulty b_IRT - mu_concept).
   - LLTM-R epsilon_q variance/L1 absorption and sign-contradiction audit in v3.1.

4. Tier 1 Discrimination (a_q) & Eedi Task 3 Expert Pair Audit:
   - Extreme high/low a_q items and qualitative dissection of Task 3 expert consensus pairs.
"""

import json
import math
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image
import scipy.stats as stats
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.models.modules.text_guided_cross_aligner import TextGuidedCrossAligner
from visualization.config import DATASET_CONFIGS, EEDI_FEATURES_DIR, resolve_model_checkpoint
from visualization.question_store import EediQuestionStore, XES3G5MQuestionStore


OUTPUT_DIR = PROJECT_ROOT / "outputs" / "reports" / "evidence_audit"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# Token Taxonomy Helpers
# ---------------------------------------------------------------------------

SPECIAL_TOKENS = {"<s>", "</s>", "[CLS]", "[SEP]", "<pad>", "[PAD]", "<unk>", "[UNK]"}

EN_STOPWORDS = {
    "the", "is", "are", "was", "were", "be", "been", "being", "am",
    "of", "in", "to", "a", "an", "and", "or", "but", "if", "then",
    "which", "what", "who", "whom", "whose", "where", "when", "why", "how",
    "this", "that", "these", "those", "it", "its", "they", "them", "their",
    "for", "on", "at", "with", "by", "from", "as", "into", "about", "than",
    "would", "could", "should", "can", "will", "may", "might", "must", "do",
    "does", "did", "has", "have", "had", "not", "no", "nor", "so", "too",
    "very", "just", "only", "also", "more", "most", "some", "any", "each",
    "all", "both", "such", "following", "correct", "correctly", "shown",
    "below", "above", "right", "left", "true", "false", "statement", "statements",
    "diagram", "picture", "figure", "pattern", "patterns", "question", "given",
    "answer", "mark", "marks", "says", "say", "said", "arguing", "trying",
    "find", "work", "out", "give", "gives", "replace", "missing", "one",
    "two", "three", "four", "there", "here", "she", "he", "his", "her",
}

ZH_FUNCTION_CHARS = set(
    "的是了在有和与为中个一不这那都把被从到用则即所以因为那么而并或及等把让给向对把于把着过得地"
)
ZH_BOILERPLATE_TOKENS = {
    "已知", "如图", "求", "问", "则", "那么", "所以", "因为", "解", "答",
    "解答", "答案", "解析", "标准", "选项", "选择", "下列", "说法", "正确",
    "错误", "的是", "多少", "几个", "如果", "根据", "观察", "分析", "可得",
}

MATH_KEYWORDS_EN = {
    "angle", "angles", "triangle", "triangles", "square", "squares", "rectangle",
    "circle", "circles", "perimeter", "area", "volume", "length", "width",
    "height", "radius", "diameter", "circumference", "parallel", "perpendicular",
    "isosceles", "equilateral", "polygon", "pentagon", "hexagon", "coordinate",
    "coordinates", "axis", "axes", "slope", "gradient", "equation", "expression",
    "factor", "factors", "factorise", "factorised", "prime", "multiple",
    "fraction", "fractions", "decimal", "decimals", "percent", "percentage",
    "ratio", "proportion", "integer", "negative", "positive", "odd", "even",
    "mean", "median", "mode", "range", "probability", "venn", "reflex",
    "obtuse", "acute", "vertex", "vertices", "symmetry", "congruent", "similar",
    "simplify", "expand", "substitute", "solve", "calculate", "evaluate",
    "estimate", "round", "convert", "equivalent", "power", "powers", "root",
    "roots", "cube", "cubed", "squared", "indices", "index", "term", "terms",
    "sequence", "linear", "quadratic", "graph", "intersect", "midpoint",
    "cm", "mm", "km", "kg", "ml", "hr", "hrs", "min", "mins", "sec",
}

LATEX_CMDS = {
    "frac", "times", "div", "sqrt", "angle", "pi", "cdot", "pm", "leq", "geq",
    "neq", "approx", "circ", "degree", "text", "left", "right", "over", "triangle",
}


def _clean_raw_tok(tok: str, lang: str) -> str:
    """Strip BPE/WordPiece prefix markers while preserving special tags."""
    if tok in SPECIAL_TOKENS:
        return tok
    if lang == "en":
        return tok[1:] if tok.startswith("Ġ") else tok
    return tok[2:] if tok.startswith("##") else tok


def classify_token(
    tok: str,
    lang: str,
    zone: str = "body",
) -> str:
    """
    Classify a single subword token into a mutually exclusive plausibility category:
      - special
      - punctuation
      - structure_or_marker
      - stopword_function
      - math_number_symbol
      - math_content_word
    """
    if tok in SPECIAL_TOKENS:
        return "special"

    clean = _clean_raw_tok(tok, lang).strip()
    if not clean:
        return "punctuation"

    # Pure punctuation / formatting symbols (excluding math operators)
    if all(ch in ".,;:!?()[]{}|\"'“”‘’，。、；：！？（）【】《》_~`" for ch in clean):
        return "punctuation"

    # Structural boilerplate / metadata headers / option tags
    if zone in ("eedi_header", "eedi_ans_prefix"):
        return "structure_or_marker"
    if clean in ("[BLANK]", "BLANK", "SEP", "IMG", "DOMAIN", "TOPIC", "SKILL",
                 "VISUAL", "DIAGRAM", "OPTION", "Misconception", "misconception",
                 "Solution", "Analysis", "Standard", "Answer"):
        return "structure_or_marker"
    if re.fullmatch(r"\[IMG_\d+\]", clean) or re.fullmatch(r"IMG_\d+", clean):
        return "structure_or_marker"
    if clean in ("A", "B", "C", "D") and not tok.startswith("Ġ"):
        # Subword or bare option tag without space can be variable or marker; handled below
        pass

    # Math symbols, digits, operators, variables, LaTeX commands
    if any(ch.isdigit() for ch in clean):
        return "math_number_symbol"
    if all(ch in "+-−×÷*/=<>^%°$\\{}|" for ch in clean):
        return "math_number_symbol"
    if clean.lower() in LATEX_CMDS:
        return "math_number_symbol"
    if len(clean) == 1 and clean.isalpha() and clean in "xyzpqabcmnkt":
        return "math_number_symbol"

    if lang == "en":
        low = clean.lower()
        if low in MATH_KEYWORDS_EN:
            return "math_content_word"
        if low in EN_STOPWORDS:
            return "stopword_function"
        # Short fragments of punctuation/markers
        if len(low) == 1 and low in ("a", "b", "c", "d", "i", "s", "t"):
            return "structure_or_marker"
        return "math_content_word"
    else:
        if clean in ZH_BOILERPLATE_TOKENS:
            return "structure_or_marker"
        if all(ch in ZH_FUNCTION_CHARS for ch in clean):
            return "stopword_function"
        if len(clean) == 1 and clean in ("解", "答", "问", "求", "设", "若", "由", "得", "知"):
            return "structure_or_marker"
        return "math_content_word"


def compute_eedi_token_zones(tokens: List[str], valid_len: int, is_stem: bool) -> List[str]:
    """
    Segment Eedi RoBERTa token positions into structural zones:
      - Stem: eedi_header (curriculum [DOMAIN:..|TOPIC:..|SKILL:..]) vs body vs options
      - Solution: eedi_ans_prefix (Standard Answer: (X) ...) vs steps vs misconceptions
    """
    zones = ["body"] * valid_len
    if is_stem:
        # Find first [SEP] token sequence ("[", "SE", "P", "]") or end of header "]"
        sep_positions: List[int] = []
        for idx in range(valid_len - 3):
            joined = "".join(_clean_raw_tok(tokens[k], "en") for k in range(idx, idx + 4))
            if "[SEP]" in joined:
                sep_positions.append(idx)
        # Curriculum header spans from token 1 up to the closing "]" before stem text
        header_end = 0
        for idx in range(1, min(valid_len, 45)):
            if "]" in _clean_raw_tok(tokens[idx], "en"):
                header_end = idx + 1
                break
        if header_end > 0:
            for idx in range(1, header_end):
                zones[idx] = "eedi_header"
        # Options follow the first [SEP] after the stem body
        if sep_positions:
            first_opt_sep = sep_positions[0]
            for idx in range(first_opt_sep, valid_len):
                if tokens[idx] not in SPECIAL_TOKENS:
                    zones[idx] = "eedi_options"
    else:
        # Solution format: "<s> Standard Answer: (X) ... [SEP] Solution Analysis: ... | Misconception Note: ..."
        sep_positions = []
        for idx in range(valid_len - 3):
            joined = "".join(_clean_raw_tok(tokens[k], "en") for k in range(idx, idx + 4))
            if "[SEP]" in joined:
                sep_positions.append(idx)
        misc_pos = None
        for idx in range(valid_len - 3):
            joined = "".join(_clean_raw_tok(tokens[k], "en") for k in range(idx, idx + 4)).lower()
            if "misconception" in joined:
                misc_pos = idx - 1 if (idx > 0 and _clean_raw_tok(tokens[idx - 1], "en").strip() == "|") else idx
                break
        if sep_positions:
            for idx in range(1, sep_positions[0]):
                zones[idx] = "eedi_ans_prefix"
            sol_end = misc_pos if misc_pos is not None else valid_len
            for idx in range(sep_positions[0], sol_end):
                if tokens[idx] not in SPECIAL_TOKENS:
                    zones[idx] = "eedi_sol_steps"
            if misc_pos is not None:
                for idx in range(misc_pos, valid_len):
                    if tokens[idx] not in SPECIAL_TOKENS:
                        zones[idx] = "eedi_misconception"
    return zones


def audit_text_attribution(
    dataset_key: str,
    qstore: Any,
    mask_txt_q: np.ndarray,
    mask_txt_s: np.ndarray,
    caches: Dict[str, Dict[str, Any]],
) -> Dict[str, Any]:
    """Audit Tier-3 text attention weights beta_txt_q and beta_txt_s across full item bank."""
    lang = "en" if dataset_key == "eedi" else "zh"
    num_q = len(qstore.token_to_word_q)
    categories = [
        "special",
        "punctuation",
        "structure_or_marker",
        "stopword_function",
        "math_number_symbol",
        "math_content_word",
    ]
    out: Dict[str, Any] = {}

    for m_key, cache in caches.items():
        props = cache["cached_item_properties"]
        beta_q_all = props["beta_txt_q"].numpy()
        beta_s_all = props["beta_txt_s"].numpy()
        m_res: Dict[str, Any] = {}

        for stream_name, beta_all, t2w_all, mask_all, is_stem in [
            ("stem_q", beta_q_all, qstore.token_to_word_q, mask_txt_q, True),
            ("sol_s", beta_s_all, qstore.token_to_word_s, mask_txt_s, False),
        ]:
            cat_mass = {c: [] for c in categories}
            top1_all_cats = Counter()
            top1_nonspec_cats = Counter()
            top5_nonspec_cats = Counter()
            top1_tokens_counter = Counter()
            top1_nonspec_tokens_counter = Counter()
            entropies = []
            eff_ratios = []
            zone_mass_acc: Dict[str, List[float]] = {}
            if dataset_key == "eedi":
                zone_keys = (
                    ["eedi_header", "body", "eedi_options"]
                    if is_stem
                    else ["eedi_ans_prefix", "eedi_sol_steps", "eedi_misconception"]
                )
                zone_mass_acc = {zk: [] for zk in zone_keys}

            for qid in range(num_q):
                valid_len = int(mask_all[qid].sum())
                if valid_len <= 0:
                    continue
                toks = t2w_all[qid][:valid_len]
                w = beta_all[qid][:valid_len].astype(np.float64)
                w = np.clip(w, 0.0, None)
                w_sum = float(w.sum())
                if w_sum > 0:
                    w = w / w_sum

                zones = (
                    compute_eedi_token_zones(toks, valid_len, is_stem=is_stem)
                    if dataset_key == "eedi"
                    else ["body"] * valid_len
                )
                per_cat = {c: 0.0 for c in categories}
                per_zone = {zk: 0.0 for zk in zone_mass_acc}
                nonspec_indices = []
                for i in range(valid_len):
                    cat = classify_token(toks[i], lang=lang, zone=zones[i])
                    per_cat[cat] += float(w[i])
                    if zones[i] in per_zone:
                        per_zone[zones[i]] += float(w[i])
                    if cat != "special":
                        nonspec_indices.append(i)

                for c in categories:
                    cat_mass[c].append(per_cat[c])
                for zk in zone_mass_acc:
                    zone_mass_acc[zk].append(per_zone[zk])

                # Entropy and effective token support
                nz = w[w > 1e-12]
                ent = float(-np.sum(nz * np.log(nz))) if nz.size > 0 else 0.0
                entropies.append(ent)
                eff_ratios.append(float(math.exp(ent) / max(valid_len, 1)))

                # Top-1 over all valid tokens
                top1_idx = int(np.argmax(w))
                top1_cat = classify_token(toks[top1_idx], lang=lang, zone=zones[top1_idx])
                top1_all_cats[top1_cat] += 1
                top1_tokens_counter[_clean_raw_tok(toks[top1_idx], lang)] += 1

                # Top-1 and Top-5 over non-special tokens
                if nonspec_indices:
                    ns_sorted = sorted(nonspec_indices, key=lambda idx: float(w[idx]), reverse=True)
                    ns1 = ns_sorted[0]
                    ns1_cat = classify_token(toks[ns1], lang=lang, zone=zones[ns1])
                    top1_nonspec_cats[ns1_cat] += 1
                    top1_nonspec_tokens_counter[_clean_raw_tok(toks[ns1], lang)] += 1
                    for rank_idx in ns_sorted[:5]:
                        rcat = classify_token(toks[rank_idx], lang=lang, zone=zones[rank_idx])
                        top5_nonspec_cats[rcat] += 1

            total_top1_ns = max(sum(top1_nonspec_cats.values()), 1)
            total_top5_ns = max(sum(top5_nonspec_cats.values()), 1)
            m_res[stream_name] = {
                "num_items": num_q,
                "mean_entropy": float(np.mean(entropies)),
                "mean_eff_token_ratio": float(np.mean(eff_ratios)),
                "mean_category_mass": {c: float(np.mean(cat_mass[c])) for c in categories},
                "top1_all_category_share": {c: float(top1_all_cats[c] / num_q) for c in categories},
                "top1_nonspec_category_share": {
                    c: float(top1_nonspec_cats[c] / total_top1_ns) for c in categories if c != "special"
                },
                "top5_nonspec_category_share": {
                    c: float(top5_nonspec_cats[c] / total_top5_ns) for c in categories if c != "special"
                },
                "top20_top1_tokens_all": top1_tokens_counter.most_common(20),
                "top20_top1_tokens_nonspec": top1_nonspec_tokens_counter.most_common(20),
                "eedi_zone_mean_mass": {zk: float(np.mean(vals)) for zk, vals in zone_mass_acc.items()},
            }
        out[m_key] = m_res
    return out


# ---------------------------------------------------------------------------
# Visual Cross-Attention & Pixel Alignment Audit
# ---------------------------------------------------------------------------

def _load_sub1_module(dataset_key: str, model_key: str, item_bank: Dict[str, Any]) -> Tuple[TextGuidedCrossAligner, torch.Tensor]:
    """Instantiate Subsystem 1 and load trained Fold-0 checkpoint weights strictly."""
    ckpt_path = resolve_model_checkpoint(dataset_key, model_key)
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    mcfg = dict(ckpt["model_cfg"])
    sd = ckpt["model_state_dict"]
    has_sol_imgs = bool((item_bank["modality_masks"][:, 2] > 0.5).any().item())
    sub1 = TextGuidedCrossAligner(
        d_raw_txt=int(mcfg.get("d_raw_txt", 768)),
        d_raw_img=int(mcfg.get("d_raw_img", 768)),
        d_model=int(mcfg.get("d_model", 128)),
        d_static_ctx=15,
        dropout=float(mcfg.get("dropout", 0.15)),
        use_visual=bool(mcfg.get("use_visual", True)),
        use_solution=bool(mcfg.get("use_solution", True)),
        use_multimodal=bool(mcfg.get("use_multimodal", True)),
        has_solution_images=has_sol_imgs,
    ).eval()
    sub1_sd = {k.split(".", 1)[1]: v for k, v in sd.items() if k.startswith("sub1.")}
    sub1.load_state_dict(sub1_sd, strict=True)

    # Also return precomputed c_C from the corresponding Fold-0 item cache
    from visualization.config import get_model_cache_paths
    cpath = get_model_cache_paths(dataset_key, model_key)["item_cache_path"]
    icache = torch.load(cpath, map_location="cpu", weights_only=False)
    c_C_all = icache["cached_item_properties"]["c_C"].float()
    return sub1, c_C_all


def compute_patch_visual_stats(img_path: Path, grid_size: int = 7) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Compute P = grid_size^2 patch foreground ink density, edge density, and color saturation
    from a 224x224 letterboxed PNG divided into a grid_size x grid_size grid.
    """
    with Image.open(img_path) as im:
        arr = np.asarray(im.convert("RGB"), dtype=np.float32)  # [224, 224, 3]
    gray = 0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]
    # Finite-difference gradient magnitude for edge density
    gx = np.abs(np.diff(gray, axis=1, prepend=gray[:, :1]))
    gy = np.abs(np.diff(gray, axis=0, prepend=gray[:1, :]))
    grad = np.hypot(gx, gy) / 255.0
    sat = (arr.max(axis=2) - arr.min(axis=2)) / 255.0
    ink = (gray < 240.0).astype(np.float32)

    h_img, w_img = arr.shape[:2]
    num_patches = grid_size * grid_size
    ink_p = np.zeros(num_patches, dtype=np.float64)
    edge_p = np.zeros(num_patches, dtype=np.float64)
    sat_p = np.zeros(num_patches, dtype=np.float64)
    for idx in range(num_patches):
        r, c = idx // grid_size, idx % grid_size
        y0 = (r * h_img) // grid_size
        y1 = ((r + 1) * h_img) // grid_size
        x0 = (c * w_img) // grid_size
        x1 = ((c + 1) * w_img) // grid_size
        ink_p[idx] = float(ink[y0:y1, x0:x1].mean())
        edge_p[idx] = float(grad[y0:y1, x0:x1].mean())
        sat_p[idx] = float(sat[y0:y1, x0:x1].mean())
    return ink_p, edge_p, sat_p


def _jsd_matrix_mean(probs: np.ndarray) -> float:
    """Compute mean pairwise Jensen-Shannon divergence (nats) across rows of probs [K, P]."""
    k = probs.shape[0]
    if k < 2:
        return 0.0
    # Subsample up to 24 rows evenly for speed while remaining exact in expectation
    if k > 24:
        idx = np.linspace(0, k - 1, 24, dtype=int)
        probs = probs[idx]
        k = 24
    p = np.clip(probs, 1e-12, 1.0)
    p = p / p.sum(axis=1, keepdims=True)
    # Vectorized pairwise JSD
    p1 = p[:, None, :]
    p2 = p[None, :, :]
    m = 0.5 * (p1 + p2)
    kl1 = np.sum(p1 * (np.log(p1) - np.log(m)), axis=2)
    kl2 = np.sum(p2 * (np.log(p2) - np.log(m)), axis=2)
    jsd_mat = 0.5 * (kl1 + kl2)
    triu = jsd_mat[np.triu_indices(k, k=1)]
    return float(np.mean(triu))


def audit_visual_cross_attention(
    dataset_key: str,
    qstore: Any,
    bank: Dict[str, Any],
    caches: Dict[str, Dict[str, Any]],
) -> Tuple[Dict[str, Any], Dict[int, Dict[str, float]]]:
    """
    Extract A_cross_q for ALL visual questions (m_img^q == 1) in batched chunks
    and audit concentration, positional sinks, token-conditioning collapse, and
    pixel-level ink/edge alignment against 224x224 PNGs.
    """
    cfg = DATASET_CONFIGS[dataset_key]
    mod_masks = qstore.modality_masks
    vis_qids = np.where(mod_masks[:, 0] > 0.5)[0].tolist()
    M_patch_q = torch.from_numpy(qstore.M_patch_q).float()
    patch_valid_all = qstore.patch_valid_mask.astype(bool)
    static_ctx = bank.get("question_static_ctx", torch.zeros((cfg.num_questions, 15))).float()

    # Precompute 7x7 pixel statistics for every visual question
    ink_by_qid: Dict[int, np.ndarray] = {}
    edge_by_qid: Dict[int, np.ndarray] = {}
    sat_by_qid: Dict[int, np.ndarray] = {}
    img_summary_by_qid: Dict[int, Dict[str, float]] = {}

    for qid in vis_qids:
        img_path = (
            cfg.stem_224_cache_dir / f"{qid}.png"
            if dataset_key == "eedi"
            else cfg.stem_224_cache_dir / f"{qid}_0.png"
        )
        ink_p, edge_p, sat_p = compute_patch_visual_stats(img_path)
        ink_by_qid[qid] = ink_p
        edge_by_qid[qid] = edge_p
        sat_by_qid[qid] = sat_p
        vmask = patch_valid_all[qid]
        img_summary_by_qid[qid] = {
            "img_ink_mean": float(ink_p[vmask].mean()) if vmask.any() else 0.0,
            "img_edge_mean": float(edge_p[vmask].mean()) if vmask.any() else 0.0,
            "img_color_mean": float(sat_p[vmask].mean()) if vmask.any() else 0.0,
            "valid_patch_ratio": float(vmask.mean()),
        }

    # Extract batched A_cross_q and global patch weights for v3 and v3.1
    global_maps_by_model: Dict[str, np.ndarray] = {}
    visual_audit: Dict[str, Any] = {"num_visual_items": len(vis_qids)}

    for m_key in caches:
        sub1, c_C_all = _load_sub1_module(dataset_key, m_key, bank)
        N_vis = len(vis_qids)
        global_p = np.zeros((N_vis, 49), dtype=np.float64)

        top1_weights = []
        top3_weights = []
        entropies = []
        eff_patches = []
        argmax_hist = np.zeros(49, dtype=np.int64)
        token_same_argmax_fracs = []
        token_jsds = []
        token_cosines = []

        attn_inks, unif_inks = [], []
        attn_edges, unif_edges = [], []
        attn_sats, unif_sats = [], []
        top1_blank_lt01 = 0
        top1_blank_lt03 = 0
        leakages = []
        per_item_vis_records = []

        bs = 64
        with torch.no_grad():
            for start in range(0, N_vis, bs):
                batch_qids = vis_qids[start : start + bs]
                q_t = torch.tensor(batch_qids, dtype=torch.long)
                E_txt_q = bank["acd_E_txt_q"][q_t].float()
                mask_txt_q = bank["acd_mask_txt_q"][q_t].bool()
                E_img_q = bank["acd_E_img_q"][q_t].float()
                E_txt_s = bank["acd_E_txt_s"][q_t].float()
                mask_txt_s = bank["acd_mask_txt_s"][q_t].bool()
                E_img_s = bank["acd_E_img_s"][q_t].float() if "acd_E_img_s" in bank else None
                mm = torch.from_numpy(mod_masks[batch_qids]).float()
                mp = M_patch_q[q_t]
                sc = static_ctx[q_t]
                c_C = c_C_all[q_t]

                out1 = sub1(
                    E_txt_q=E_txt_q,
                    mask_txt_q=mask_txt_q,
                    E_img_q=E_img_q,
                    M_patch_q=mp,
                    E_txt_s=E_txt_s,
                    mask_txt_s=mask_txt_s,
                    E_img_s=E_img_s,
                    modality_masks=mm,
                    c_C=c_C,
                    c_ctx=sc,
                    return_cross_weights=True,
                )
                A_batch = out1["A_cross_q"].numpy()  # [B, L_q, 49]
                beta_batch = out1["beta_txt_q"].numpy()  # [B, L_q]
                mask_np = mask_txt_q.numpy()

                for b_i, qid in enumerate(batch_qids):
                    g_idx = start + b_i
                    A_q = A_batch[b_i]
                    beta_q = beta_batch[b_i]
                    gp = np.matmul(beta_q, A_q)
                    gp = np.clip(gp, 0.0, None)
                    if gp.sum() > 0:
                        gp = gp / gp.sum()
                    global_p[g_idx] = gp

                    vmask = patch_valid_all[qid]
                    leak = float(gp[~vmask].sum()) if (~vmask).any() else 0.0
                    leakages.append(leak)

                    s_gp = np.sort(gp)[::-1]
                    t1_w = float(s_gp[0])
                    t3_w = float(s_gp[:3].sum())
                    top1_idx = int(np.argmax(gp))
                    top1_weights.append(t1_w)
                    top3_weights.append(t3_w)
                    argmax_hist[top1_idx] += 1

                    nz = gp[gp > 1e-12]
                    ent = float(-np.sum(nz * np.log(nz))) if nz.size > 0 else 0.0
                    entropies.append(ent)
                    eff_patches.append(float(math.exp(ent)))

                    # Token-conditioning sensitivity (exclude special tokens)
                    vlen = int(mask_np[b_i].sum())
                    toks = qstore.token_to_word_q[qid][:vlen]
                    ns_idx = [ti for ti in range(vlen) if toks[ti] not in SPECIAL_TOKENS]
                    if len(ns_idx) >= 2:
                        rows = A_q[ns_idx]
                        row_argmax = np.argmax(rows, axis=1)
                        # Fraction matching the global Top-1 or modal token argmax
                        modal_cnt = Counter(row_argmax.tolist()).most_common(1)[0][1]
                        token_same_argmax_fracs.append(modal_cnt / float(len(ns_idx)))
                        token_jsds.append(_jsd_matrix_mean(rows))
                        norms = np.linalg.norm(rows, axis=1, keepdims=True)
                        rn = rows / np.clip(norms, 1e-12, None)
                        cmat = rn @ rn.T
                        token_cosines.append(float(np.mean(cmat[np.triu_indices(len(ns_idx), k=1)])))

                    # Pixel-level foreground ink/edge/color alignment
                    ink_p = ink_by_qid[qid]
                    edge_p = edge_by_qid[qid]
                    sat_p = sat_by_qid[qid]
                    a_ink = float(np.dot(gp, ink_p))
                    u_ink = float(ink_p[vmask].mean()) if vmask.any() else float(ink_p.mean())
                    a_edge = float(np.dot(gp, edge_p))
                    u_edge = float(edge_p[vmask].mean()) if vmask.any() else float(edge_p.mean())
                    a_sat = float(np.dot(gp, sat_p))
                    u_sat = float(sat_p[vmask].mean()) if vmask.any() else float(sat_p.mean())

                    attn_inks.append(a_ink)
                    unif_inks.append(u_ink)
                    attn_edges.append(a_edge)
                    unif_edges.append(u_edge)
                    attn_sats.append(a_sat)
                    unif_sats.append(u_sat)

                    if ink_p[top1_idx] < 0.01:
                        top1_blank_lt01 += 1
                    if ink_p[top1_idx] < 0.03:
                        top1_blank_lt03 += 1

                    per_item_vis_records.append({
                        "qid": int(qid),
                        "top1_patch": top1_idx,
                        "top1_row": int(top1_idx // 7),
                        "top1_col": int(top1_idx % 7),
                        "top1_weight": round(t1_w, 5),
                        "top3_weight": round(t3_w, 5),
                        "top1_ink": round(float(ink_p[top1_idx]), 5),
                        "unif_ink": round(u_ink, 5),
                        "attn_ink": round(a_ink, 5),
                        "token_jsd": round(token_jsds[-1], 5) if token_jsds else 0.0,
                    })

        # Static positional sink check: pairwise cosine of global_p across 500 random unrelated pairs
        rng = np.random.default_rng(42)
        p_norm = global_p / np.clip(np.linalg.norm(global_p, axis=1, keepdims=True), 1e-12, None)
        idx_a = rng.integers(0, N_vis, size=500)
        idx_b = rng.integers(0, N_vis, size=500)
        diff_mask = idx_a != idx_b
        rand_cos = float(np.mean(np.sum(p_norm[idx_a[diff_mask]] * p_norm[idx_b[diff_mask]], axis=1)))

        _, p_ink = stats.wilcoxon(attn_inks, unif_inks)
        _, p_edge = stats.wilcoxon(attn_edges, unif_edges)
        _, p_sat = stats.wilcoxon(attn_sats, unif_sats)

        top_cells = np.argsort(argmax_hist)[::-1]
        top3_cell_share = float(argmax_hist[top_cells[:3]].sum() / N_vis)
        top1_cell = int(top_cells[0])

        global_maps_by_model[m_key] = global_p
        visual_audit[m_key] = {
            "top1_weight_mean": float(np.mean(top1_weights)),
            "top1_weight_median": float(np.median(top1_weights)),
            "top3_weight_mean": float(np.mean(top3_weights)),
            "frac_top1_gt_050": float(np.mean(np.array(top1_weights) > 0.50)),
            "frac_top1_gt_080": float(np.mean(np.array(top1_weights) > 0.80)),
            "spatial_entropy_mean": float(np.mean(entropies)),
            "effective_patches_mean": float(np.mean(eff_patches)),
            "letterbox_leakage_max": float(np.max(leakages)),
            "static_sink": {
                "most_frequent_argmax_patch": top1_cell,
                "most_frequent_argmax_rc": [int(top1_cell // 7), int(top1_cell % 7)],
                "most_frequent_argmax_share": float(argmax_hist[top1_cell] / N_vis),
                "top3_argmax_cells": [[int(c), int(c // 7), int(c % 7), int(argmax_hist[c])] for c in top_cells[:5]],
                "top3_argmax_cumulative_share": top3_cell_share,
                "random_unrelated_pair_cosine": rand_cos,
                "argmax_histogram_49": argmax_hist.tolist(),
            },
            "token_conditioning": {
                "mean_same_argmax_frac": float(np.mean(token_same_argmax_fracs)),
                "mean_within_item_token_jsd": float(np.mean(token_jsds)),
                "mean_within_item_token_cosine": float(np.mean(token_cosines)),
            },
            "pixel_alignment": {
                "attn_ink_mean": float(np.mean(attn_inks)),
                "unif_ink_mean": float(np.mean(unif_inks)),
                "ink_ratio": float(np.mean(attn_inks) / max(float(np.mean(unif_inks)), 1e-8)),
                "ink_wilcoxon_p": float(p_ink),
                "attn_edge_mean": float(np.mean(attn_edges)),
                "unif_edge_mean": float(np.mean(unif_edges)),
                "edge_ratio": float(np.mean(attn_edges) / max(float(np.mean(unif_edges)), 1e-8)),
                "edge_wilcoxon_p": float(p_edge),
                "attn_sat_mean": float(np.mean(attn_sats)),
                "unif_sat_mean": float(np.mean(unif_sats)),
                "sat_wilcoxon_p": float(p_sat),
                "top1_blank_lt_001_share": float(top1_blank_lt01 / N_vis),
                "top1_blank_lt_003_share": float(top1_blank_lt03 / N_vis),
            },
            "sample_extreme_items": {
                "highest_ink_hit": sorted(per_item_vis_records, key=lambda d: d["attn_ink"] - d["unif_ink"], reverse=True)[:10],
                "blank_whitespace_hits": sorted(
                    [r for r in per_item_vis_records if r["top1_ink"] < 0.02],
                    key=lambda d: d["top1_weight"],
                    reverse=True,
                )[:10],
            },
        }

    # Cross-model spatial agreement between v3 and v3.1
    if "acd_mmkt_v3" in global_maps_by_model and "acd_mmkt_v3_1_pairwise_gcn" in global_maps_by_model:
        g3 = global_maps_by_model["acd_mmkt_v3"]
        g31 = global_maps_by_model["acd_mmkt_v3_1_pairwise_gcn"]
        p1 = np.clip(g3, 1e-12, 1.0)
        p2 = np.clip(g31, 1e-12, 1.0)
        m = 0.5 * (p1 + p2)
        jsd = 0.5 * (np.sum(p1 * (np.log(p1) - np.log(m)), axis=1) + np.sum(p2 * (np.log(p2) - np.log(m)), axis=1))
        cos = np.sum(
            (g3 / np.clip(np.linalg.norm(g3, axis=1, keepdims=True), 1e-12, None))
            * (g31 / np.clip(np.linalg.norm(g31, axis=1, keepdims=True), 1e-12, None)),
            axis=1,
        )
        top1_match = float(np.mean(np.argmax(g3, axis=1) == np.argmax(g31, axis=1)))
        visual_audit["v3_vs_v31_spatial_agreement"] = {
            "mean_jsd_nats": float(np.mean(jsd)),
            "mean_cosine": float(np.mean(cos)),
            "top1_patch_match_rate": top1_match,
        }

    return visual_audit, img_summary_by_qid


# ---------------------------------------------------------------------------
# Tier 2 Construct Validity & LLTM-R Residual Absorption Audit
# ---------------------------------------------------------------------------

def _partial_spearman(x: np.ndarray, y: np.ndarray, z: np.ndarray) -> Tuple[float, float]:
    """Compute partial Spearman rank correlation between x and y controlling for z."""
    rx = stats.rankdata(x)
    ry = stats.rankdata(y)
    rz = stats.rankdata(z)
    # Linear regression residuals on ranks
    slope_xz, int_xz, _, _, _ = stats.linregress(rz, rx)
    slope_yz, int_yz, _, _, _ = stats.linregress(rz, ry)
    res_x = rx - (slope_xz * rz + int_xz)
    res_y = ry - (slope_yz * rz + int_yz)
    r, p = stats.pearsonr(res_x, res_y)
    return float(r), float(p)


def build_content_proxies(
    dataset_key: str,
    qstore: Any,
    bank: Dict[str, Any],
    img_summary_by_qid: Dict[int, Dict[str, float]],
) -> Dict[str, np.ndarray]:
    """Compute objective, label-free stem, visual, and solution complexity proxies."""
    num_q = DATASET_CONFIGS[dataset_key].num_questions
    stem_tok_len = bank["acd_mask_txt_q"].numpy().sum(axis=1).astype(np.float64)
    sol_tok_len = bank["acd_mask_txt_s"].numpy().sum(axis=1).astype(np.float64)
    mod_masks = qstore.modality_masks
    has_img_q = mod_masks[:, 0] > 0.5
    has_img_s = mod_masks[:, 2] > 0.5

    stem_char_len = np.zeros(num_q, dtype=np.float64)
    latex_count = np.zeros(num_q, dtype=np.float64)
    num_digits = np.zeros(num_q, dtype=np.float64)
    sol_len = np.zeros(num_q, dtype=np.float64)
    sol_step_count = np.zeros(num_q, dtype=np.float64)
    sol_eq_count = np.zeros(num_q, dtype=np.float64)
    extra_flag_a = np.zeros(num_q, dtype=np.float64)  # Eedi: options_have_diagrams; XES: is_mcq
    extra_num_b = np.zeros(num_q, dtype=np.float64)   # Eedi: vlm_summary_words; XES: num_stem_images

    if dataset_key == "eedi":
        for qid in range(num_q):
            rep = qstore.resolve_rep_qid(qid)
            ocr = qstore.ocr_by_qid.get(rep, {})
            sol = qstore.sol_by_qid.get(rep, {})
            stem = str(ocr.get("stem_text", ""))
            vis_sum = str(ocr.get("stem_visual_summary", ""))
            steps = str(sol.get("steps", ""))
            misc = str(sol.get("misconceptions", ""))

            stem_char_len[qid] = len(stem)
            latex_count[qid] = stem.count("$") // 2 + stem.count("\\")
            num_digits[qid] = len(re.findall(r"\d+(?:\.\d+)?", stem))
            sol_len[qid] = len(steps.split()) + len(misc.split())
            sol_step_count[qid] = max(1, len([s for s in re.split(r"[.;\n]|Step\s+\d+", steps) if s.strip()]))
            sol_eq_count[qid] = steps.count("=") + steps.count("+") + steps.count("-") + steps.count("\\")
            imeta = qstore.image_meta_q[qid] if qid < len(qstore.image_meta_q) else {}
            extra_flag_a[qid] = float(bool(imeta.get("options_have_diagrams", ocr.get("options_have_diagrams", False))))
            extra_num_b[qid] = float(len(vis_sum.split()))
    else:
        for qid in range(num_q):
            raw = qstore.get_raw_question_for_translation(qid)
            stem = raw["content_zh"]
            steps = raw["analysis_zh"]
            stem_char_len[qid] = len(stem)
            latex_count[qid] = stem.count("$") // 2 + stem.count("\\")
            num_digits[qid] = len(re.findall(r"\d+(?:\.\d+)?", stem))
            sol_len[qid] = len(steps)
            sol_step_count[qid] = max(1, len([s for s in re.split(r"[。；;\n]", steps) if s.strip()]))
            sol_eq_count[qid] = steps.count("=") + steps.count("+") + steps.count("×") + steps.count("÷") + steps.count("\\")
            extra_flag_a[qid] = float(raw["question_type"] == "single_choice")
            imeta = qstore.image_meta_q[qid] if qid < len(qstore.image_meta_q) else {}
            extra_num_b[qid] = float(len(imeta.get("all_files", [])))

    img_ink = np.zeros(num_q, dtype=np.float64)
    img_edge = np.zeros(num_q, dtype=np.float64)
    img_sat = np.zeros(num_q, dtype=np.float64)
    valid_patch_ratio = np.ones(num_q, dtype=np.float64)
    for qid, sdict in img_summary_by_qid.items():
        img_ink[qid] = sdict["img_ink_mean"]
        img_edge[qid] = sdict["img_edge_mean"]
        img_sat[qid] = sdict["img_color_mean"]
        valid_patch_ratio[qid] = sdict["valid_patch_ratio"]

    return {
        "has_img_q": has_img_q.astype(np.float64),
        "has_img_s": has_img_s.astype(np.float64),
        "stem_tok_len": stem_tok_len,
        "stem_char_len": stem_char_len,
        "latex_count": latex_count,
        "num_digits": num_digits,
        "sol_tok_len": sol_tok_len,
        "sol_len": sol_len,
        "sol_step_count": sol_step_count,
        "sol_eq_count": sol_eq_count,
        "img_ink_mean": img_ink,
        "img_edge_mean": img_edge,
        "img_color_mean": img_sat,
        "valid_patch_ratio": valid_patch_ratio,
        "extra_flag_a": extra_flag_a,
        "extra_num_b": extra_num_b,
    }


def audit_tier2_and_lltmr(
    dataset_key: str,
    qstore: Any,
    bank: Dict[str, Any],
    caches: Dict[str, Dict[str, Any]],
    proxies: Dict[str, np.ndarray],
    b_irt: np.ndarray,
    a_irt: np.ndarray,
) -> Dict[str, Any]:
    """Audit Tier-2 difficulty decomposition construct validity, Mayer-Sweller confounding, and v3.1 epsilon_q."""
    n_q = qstore.n_q_fold0.astype(np.float64)
    d_q = qstore.d_q_fold0.astype(np.float64)
    d_q_clipped = np.clip(d_q, 1e-4, 1.0 - 1e-4)
    d_q_logit = np.log(d_q_clipped / (1.0 - d_q_clipped))
    mu_concept = qstore.mu_concept_fold0.astype(np.float64)
    resid_irt = b_irt - mu_concept
    resid_ctt = d_q_logit - mu_concept
    static_ctx = bank["question_static_ctx"].numpy()
    vis_mask = proxies["has_img_q"] > 0.5
    warm_mask = n_q >= 30

    out: Dict[str, Any] = {}
    vis_signs = {}

    for m_key, cache in caches.items():
        props = cache["cached_item_properties"]
        d_txt = props["delta_mu_txt"].numpy().astype(np.float64)
        d_vis = props["delta_mu_vis"].numpy().astype(np.float64)
        bar_lam = props["bar_lambda_q"].numpy().reshape(-1).astype(np.float64)
        vis_eff = np.where(vis_mask, bar_lam * d_vis, 0.0)
        d_stem = props["delta_mu_stem"].numpy().astype(np.float64)
        d_sol = props["delta_mu_sol"].numpy().astype(np.float64)
        tilde_mu = props["tilde_mu"].numpy().astype(np.float64)
        a_q = props["a_q"].numpy().astype(np.float64)
        eps_q = props["epsilon_q"].numpy().astype(np.float64) if "epsilon_q" in props else np.zeros_like(tilde_mu)

        vis_signs[m_key] = d_vis[vis_mask]

        # 1. Convergent / Discriminant correlations against objective content proxies
        proxy_names = [
            "stem_tok_len", "stem_char_len", "latex_count", "num_digits",
            "sol_tok_len", "sol_len", "sol_step_count", "sol_eq_count",
        ]
        comp_dict = {
            "delta_mu_txt": d_txt,
            "delta_mu_stem": d_stem,
            "delta_mu_sol": d_sol,
            "epsilon_q": eps_q,
            "tilde_mu": tilde_mu,
            "a_q": a_q,
        }
        proxy_corrs: Dict[str, Dict[str, float]] = {}
        for cname, cvec in comp_dict.items():
            proxy_corrs[cname] = {}
            for pname in proxy_names:
                r_sp = float(stats.spearmanr(cvec, proxies[pname]).statistic)
                proxy_corrs[cname][pname] = round(r_sp, 4)
            proxy_corrs[cname]["resid_irt_warm"] = round(
                float(stats.spearmanr(cvec[warm_mask], resid_irt[warm_mask]).statistic), 4
            )
            proxy_corrs[cname]["resid_ctt_warm"] = round(
                float(stats.spearmanr(cvec[warm_mask], resid_ctt[warm_mask]).statistic), 4
            )

        # 2. Inter-component collinearity (are stem, visual, solution disentangled?)
        collinearity = {
            "txt_vs_sol_all": float(stats.spearmanr(d_txt, d_sol).statistic),
            "txt_vs_vis_on_vis": float(stats.spearmanr(d_txt[vis_mask], d_vis[vis_mask]).statistic),
            "vis_vs_sol_on_vis": float(stats.spearmanr(d_vis[vis_mask], d_sol[vis_mask]).statistic),
            "stem_vs_sol_all": float(stats.spearmanr(d_stem, d_sol).statistic),
            "content_sum_vs_eps_warm": float(stats.spearmanr((d_stem + d_sol)[warm_mask], eps_q[warm_mask]).statistic)
            if "epsilon_q" in props else None,
        }

        # 3. Mayer-Sweller Partial Correlation Test on visual questions
        vis_warm = vis_mask & warm_mask
        vis_proxies = ["img_ink_mean", "img_edge_mean", "img_color_mean", "valid_patch_ratio", "extra_flag_a", "extra_num_b"]
        mayer_tests: Dict[str, Any] = {
            "n_vis_all": int(vis_mask.sum()),
            "n_vis_warm": int(vis_warm.sum()),
            "raw_corr_dvis_vs_resid_irt": float(stats.spearmanr(d_vis[vis_warm], resid_irt[vis_warm]).statistic),
            "raw_corr_dvis_vs_b_irt": float(stats.spearmanr(d_vis[vis_warm], b_irt[vis_warm]).statistic),
            "partial_corr_dvis_vs_resid_irt_ctrl_sol": _partial_spearman(
                d_vis[vis_warm], resid_irt[vis_warm], d_sol[vis_warm]
            )[0],
            "by_proxy": {},
        }
        for vp in vis_proxies:
            arr_vp = proxies[vp]
            if np.std(arr_vp[vis_warm]) < 1e-8:
                continue
            raw_r, raw_p = stats.spearmanr(d_vis[vis_warm], arr_vp[vis_warm])
            part_r, part_p = _partial_spearman(d_vis[vis_warm], arr_vp[vis_warm], resid_irt[vis_warm])
            mayer_tests["by_proxy"][vp] = {
                "raw_spearman_r": round(float(raw_r), 4),
                "raw_p": float(raw_p),
                "partial_r_ctrl_resid_irt": round(part_r, 4),
                "partial_p_ctrl_resid_irt": float(part_p),
            }

        # 4. Cognitive gate bar_lambda_q drivers on visual questions
        gate_corrs = {}
        for vp in ["img_ink_mean", "img_edge_mean", "img_color_mean", "valid_patch_ratio", "extra_flag_a", "extra_num_b", "stem_tok_len"]:
            arr_vp = proxies[vp]
            if np.std(arr_vp[vis_mask]) > 1e-8:
                gate_corrs[vp] = round(float(stats.spearmanr(bar_lam[vis_mask], arr_vp[vis_mask]).statistic), 4)
        gate_corrs["abs_delta_mu_vis"] = round(float(stats.spearmanr(bar_lam[vis_mask], np.abs(d_vis[vis_mask])).statistic), 4)
        gate_corrs["resid_irt_warm"] = round(float(stats.spearmanr(bar_lam[vis_warm], resid_irt[vis_warm]).statistic), 4)

        domain_gate = {}
        if dataset_key == "eedi":
            for d_idx, d_name in [(1, "Number"), (2, "Geometry"), (3, "Algebra")]:
                dm = vis_mask & (static_ctx[:, d_idx] > 0.5)
                if dm.any():
                    domain_gate[d_name] = {
                        "count": int(dm.sum()),
                        "mean_bar_lambda": float(bar_lam[dm].mean()),
                        "mean_delta_vis": float(d_vis[dm].mean()),
                        "frac_overload": float((d_vis[dm] > 0.05).mean()),
                        "frac_scaffold": float((d_vis[dm] < -0.05).mean()),
                    }
        else:
            # XES3G5M domain one-hot sits in static_ctx[:, 2:12]
            for d_idx in range(2, 12):
                dm = vis_mask & (static_ctx[:, d_idx] > 0.5)
                if dm.sum() >= 10:
                    domain_gate[f"domain_ctx_{d_idx}"] = {
                        "count": int(dm.sum()),
                        "mean_bar_lambda": float(bar_lam[dm].mean()),
                        "mean_delta_vis": float(d_vis[dm].mean()),
                    }

        # 5. LLTM-R epsilon_q cannibalization audit (relevant for v3.1)
        lltmr_audit: Dict[str, Any] = {}
        if "epsilon_q" in props:
            content_dev = d_stem + d_sol
            total_dev = tilde_mu - mu_concept  # == content_dev + eps_q
            bins = [
                ("unseen_N0", n_q == 0),
                ("rare_1_to_10", (n_q >= 1) & (n_q <= 10)),
                ("medium_11_to_100", (n_q > 10) & (n_q <= 100)),
                ("frequent_gt_100", n_q > 100),
                ("all_seen", n_q > 0),
            ]
            for bname, bmask in bins:
                cnt = int(bmask.sum())
                if cnt == 0:
                    continue
                c_abs = np.abs(content_dev[bmask])
                e_abs = np.abs(eps_q[bmask])
                denom = np.maximum(c_abs + e_abs, 1e-8)
                sign_opp = (
                    (np.abs(content_dev[bmask]) > 0.05)
                    & (np.abs(eps_q[bmask]) > 0.05)
                    & (np.sign(content_dev[bmask]) != np.sign(eps_q[bmask]))
                )
                lltmr_audit[bname] = {
                    "count": cnt,
                    "mean_abs_content_dev": float(c_abs.mean()),
                    "mean_abs_epsilon_q": float(e_abs.mean()),
                    "mean_epsilon_L1_share": float((e_abs / denom).mean()),
                    "var_content_dev": float(np.var(content_dev[bmask])),
                    "var_epsilon_q": float(np.var(eps_q[bmask])),
                    "var_total_dev": float(np.var(total_dev[bmask])),
                    "sign_contradiction_rate": float(sign_opp.mean()),
                    "corr_content_vs_resid_irt": float(stats.spearmanr(content_dev[bmask], resid_irt[bmask]).statistic)
                    if cnt >= 10 else None,
                    "corr_eps_vs_resid_irt": float(stats.spearmanr(eps_q[bmask], resid_irt[bmask]).statistic)
                    if cnt >= 10 and np.std(eps_q[bmask]) > 1e-8 else None,
                }

        out[m_key] = {
            "proxy_correlations": proxy_corrs,
            "collinearity": collinearity,
            "mayer_sweller_tests": mayer_tests,
            "cognitive_gate_correlations": gate_corrs,
            "domain_gate_breakdown": domain_gate,
            "lltmr_residual_audit": lltmr_audit,
        }

    if "acd_mmkt_v3" in vis_signs and "acd_mmkt_v3_1_pairwise_gcn" in vis_signs:
        v3_s = vis_signs["acd_mmkt_v3"]
        v31_s = vis_signs["acd_mmkt_v3_1_pairwise_gcn"]
        out["v3_vs_v31_delta_vis_agreement"] = {
            "spearman_r": float(stats.spearmanr(v3_s, v31_s).statistic),
            "sign_agreement_rate": float(np.mean((v3_s > 0) == (v31_s > 0))),
            "strong_sign_agreement_rate": float(
                np.mean((v3_s[np.abs(v3_s) > 0.1] > 0) == (v31_s[np.abs(v3_s) > 0.1] > 0))
            )
            if np.any(np.abs(v3_s) > 0.1) else None,
        }

    return out


# ---------------------------------------------------------------------------
# Tier 1 Discrimination & Eedi Task 3 Expert Pair Audit
# ---------------------------------------------------------------------------

def audit_tier1_discrimination(
    dataset_key: str,
    qstore: Any,
    caches: Dict[str, Dict[str, Any]],
    b_irt: np.ndarray,
    a_irt: np.ndarray,
) -> Dict[str, Any]:
    """Audit extreme high/low discrimination items and Eedi Task 3 expert pair disagreements."""
    n_q = qstore.n_q_fold0
    d_q = qstore.d_q_fold0
    out: Dict[str, Any] = {}

    for m_key, cache in caches.items():
        props = cache["cached_item_properties"]
        a_q = props["a_q"].numpy().astype(np.float64)
        tilde_mu = props["tilde_mu"].numpy().astype(np.float64)
        warm = np.where(n_q >= 50)[0]
        order = warm[np.argsort(a_q[warm])]

        def _summarize_q(qid: int) -> Dict[str, Any]:
            if dataset_key == "eedi":
                det = qstore.get_question_detail(int(qid))
                stem_txt = det["stem_text"]
                opts = {o["key"]: o["text"] for o in det["options"]}
            else:
                raw = qstore.get_raw_question_for_translation(int(qid))
                stem_txt = raw["content_zh"][:180]
                opts = raw["options_zh"]
            return {
                "qid": int(qid),
                "a_q": round(float(a_q[qid]), 4),
                "a_irt": round(float(a_irt[qid]), 4),
                "tilde_mu": round(float(tilde_mu[qid]), 4),
                "b_irt": round(float(b_irt[qid]), 4),
                "emp_error_rate": round(float(d_q[qid]), 4),
                "n_q_train": int(n_q[qid]),
                "has_stem_img": bool(qstore.modality_masks[qid, 0] > 0.5),
                "stem_preview": stem_txt,
                "options": opts,
            }

        m_out: Dict[str, Any] = {
            "lowest_a_q_items": [_summarize_q(q) for q in order[:8]],
            "highest_a_q_items": [_summarize_q(q) for q in order[-8:][::-1]],
        }

        if dataset_key == "eedi":
            aux = torch.load(DATASET_CONFIGS["eedi"].aux_metadata_path, map_location="cpu", weights_only=False)
            pairs = aux.get("task3_expert_pairs", [])
            agreements = 0
            strong_disagreements = []
            strong_agreements = []
            for p in pairs:
                lq, rq = int(p["left"]), int(p["right"])
                pref = int(p["consensus_pref"])
                lv, rv = int(p["left_votes"]), int(p["right_votes"])
                model_pref = 1 if a_q[lq] > a_q[rq] else 2
                agree = model_pref == pref
                if agree:
                    agreements += 1
                rec = {
                    "left_qid": lq,
                    "right_qid": rq,
                    "expert_pref": "left" if pref == 1 else "right",
                    "votes": f"{lv}-{rv}",
                    "left_a_q": round(float(a_q[lq]), 4),
                    "right_a_q": round(float(a_q[rq]), 4),
                    "left_a_irt": round(float(a_irt[lq]), 4),
                    "right_a_irt": round(float(a_irt[rq]), 4),
                    "left_err": round(float(d_q[lq]), 4),
                    "right_err": round(float(d_q[rq]), 4),
                    "left_stem": qstore.get_question_detail(lq)["stem_text"][:140],
                    "right_stem": qstore.get_question_detail(rq)["stem_text"][:140],
                }
                if max(lv, rv) >= 4:
                    if not agree:
                        strong_disagreements.append(rec)
                    else:
                        strong_agreements.append(rec)

            m_out["task3_expert_audit"] = {
                "total_pairs": len(pairs),
                "model_agreements": agreements,
                "agreement_rate": float(agreements / max(len(pairs), 1)),
                "irt_a_agreements": int(
                    sum(
                        (1 if a_irt[int(p["left"])] > a_irt[int(p["right"])] else 2) == int(p["consensus_pref"])
                        for p in pairs
                    )
                ),
                "strong_consensus_disagreements_sample": strong_disagreements[:6],
                "strong_consensus_agreements_sample": strong_agreements[:4],
            }

        out[m_key] = m_out
    return out


# ---------------------------------------------------------------------------
# Main Driver
# ---------------------------------------------------------------------------

def main() -> None:
    results: Dict[str, Any] = {}
    for dataset_key in ["eedi", "xes3g5m"]:
        print(f"=== Auditing Item-Level Evidence on {dataset_key.upper()} ===", flush=True)
        cfg = DATASET_CONFIGS[dataset_key]
        qstore = EediQuestionStore(cfg) if dataset_key == "eedi" else XES3G5MQuestionStore(cfg)
        bank = torch.load(cfg.static_item_bank_path, mmap=True, map_location="cpu")
        irt_obj = torch.load(cfg.offline_2pl_irt_path, map_location="cpu", weights_only=False)
        b_irt = irt_obj["b_q_irt"].float().numpy()
        a_irt = irt_obj["a_q_irt"].float().numpy()

        from visualization.config import get_model_cache_paths
        caches = {
            m_key: torch.load(get_model_cache_paths(dataset_key, m_key)["item_cache_path"], map_location="cpu", weights_only=False)
            for m_key in ["acd_mmkt_v3", "acd_mmkt_v3_1_pairwise_gcn"]
        }

        mask_txt_q = bank["acd_mask_txt_q"].numpy()
        mask_txt_s = bank["acd_mask_txt_s"].numpy()

        print(f"  [1/4] Text attribution taxonomy ({dataset_key})...", flush=True)
        text_audit = audit_text_attribution(dataset_key, qstore, mask_txt_q, mask_txt_s, caches)

        print(f"  [2/4] Visual cross-attention & pixel alignment ({dataset_key})...", flush=True)
        visual_audit, img_summary_by_qid = audit_visual_cross_attention(dataset_key, qstore, bank, caches)

        print(f"  [3/4] Tier-2 construct validity & LLTM-R residual absorption ({dataset_key})...", flush=True)
        proxies = build_content_proxies(dataset_key, qstore, bank, img_summary_by_qid)
        tier2_audit = audit_tier2_and_lltmr(dataset_key, qstore, bank, caches, proxies, b_irt, a_irt)

        print(f"  [4/4] Tier-1 discrimination & expert pair audit ({dataset_key})...", flush=True)
        tier1_audit = audit_tier1_discrimination(dataset_key, qstore, caches, b_irt, a_irt)

        results[dataset_key] = {
            "text_attribution": text_audit,
            "visual_cross_attention": visual_audit,
            "tier2_difficulty": tier2_audit,
            "tier1_discrimination": tier1_audit,
        }

    out_path = OUTPUT_DIR / "item_level_audit.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"Saved full item-level audit to {out_path}", flush=True)


if __name__ == "__main__":
    main()
