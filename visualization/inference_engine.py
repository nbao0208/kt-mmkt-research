"""
Fold-0 Multi-Model Inference, Student Trajectory Alignment, Counterfactual Diagnostics,
and 4-Tier Evidence Engine for ACD-MMKTv3 and ACD-MMKTv3.1.

Provides exact, leak-free Fold-0 inference and explainability extraction for both
Eedi NeurIPS 2020 (Task 3 & 4) and XES3G5M across:
- ACD-MMKTv3 (2-layer HGNN, 1D Gram-Schmidt, 3-term LLTM, CTT loss)
- ACD-MMKTv3.1 (Pairwise Co-Occurrence GCN / 0-layer Semantic KC, 4-term LLTM-R
  with seen-only item residual epsilon_q, query-decoupled total-derivative
  monotonicity d(theta)/d(tilde_mu) == 0, pairwise real-time Ebbinghaus decay)

Key capabilities:
1. Precomputes lightweight Fold-0 item bank caches without keeping 4.5 GB tensors in RAM.
2. Shares a single dataset context (`SharedDatasetContext`) across loaded ACD models
   including strided test sequences, baseline predictions (DKT, DKVMN, SAKT),
   mmap static item bank handle, and Fold-0 offline 2PL-IRT reference parameters.
3. Reconstructs exact per-head Tier-4 retrieval weights (alpha_heads) and pairwise
   elapsed real time alongside 4-tier evidence E_t, peer model deltas, and
   live counterfactual monotonicity / missing-image probes.
"""

from collections import OrderedDict, defaultdict
import json
import math
from pathlib import Path
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from sklearn.metrics import accuracy_score, brier_score_loss, log_loss, roc_auc_score
import scipy.stats as stats
import torch
import torch.nn.functional as F

from src.data.eedi_dataset import build_eedi_test_strided_windows, load_eedi_static_item_bank
from src.data.xes3g5m_dataset import build_test_strided_windows, load_static_item_bank_optimized
from src.models.mmkt.acd_mmkt_v3 import ACDMMKTv3
from src.models.mmkt.acd_mmkt_v3_1 import ACDMMKTv3_1
from src.models.modules.atomic_monotonic_retriever import AtomicMonotonicRetriever
from src.models.modules.identifiable_2pl_irt import Identifiable2PLIRT
from src.models.modules.identifiable_rasch_hypergraph import IdentifiableRaschHypergraph
from src.models.modules.pairwise_monotonic_retriever import PairwiseMonotonicRetriever
from src.models.modules.semantic_lltmr_psychometrics import LLTMRPsychometricDecomposer
from src.models.modules.text_guided_cross_aligner import TextGuidedCrossAligner
from visualization.config import (
    ACD_MODEL_SPECS,
    BASELINE_MODELS,
    DATASET_CONFIGS,
    MODEL_DISPLAY_NAMES,
    DatasetPathsConfig,
    get_expected_checkpoint_path,
    get_model_cache_paths,
    normalize_model_key,
    resolve_model_checkpoint,
)
from visualization.zh_math_lexicon import contains_hanzi, segment_zh_token_spans


OPTION_LETTERS = ["A", "B", "C", "D"]
_LOG1P_1E7 = math.log1p(1e7)


def _safe_binary_metrics(preds: np.ndarray, targets: np.ndarray) -> Dict[str, Any]:
    """Compute AUC, ACC, Brier, RMSE, LogLoss, and 15-bin ECE safely on binary slices."""
    n = int(len(targets))
    if n == 0:
        return {
            "count": 0,
            "auc": None,
            "acc": None,
            "brier": None,
            "rmse": None,
            "log_loss": None,
            "ece": None,
            "pos_rate": None,
        }
    p = np.clip(preds.astype(np.float64), 1e-6, 1.0 - 1e-6)
    y = targets.astype(np.int64)
    has_both = len(np.unique(y)) > 1
    auc = float(roc_auc_score(y, p)) if has_both else None
    acc = float(accuracy_score(y, (p >= 0.5).astype(np.int64)))
    brier = float(brier_score_loss(y, p))
    rmse = float(np.sqrt(brier))
    ll = float(log_loss(y, p, labels=[0, 1]))

    bins = np.linspace(0.0, 1.0, 16)
    ece = 0.0
    for i in range(15):
        lo, hi = bins[i], bins[i + 1]
        mask = (p >= lo) & (p <= hi) if i == 14 else (p >= lo) & (p < hi)
        cnt = int(mask.sum())
        if cnt > 0:
            ece += (cnt / float(n)) * abs(float(y[mask].mean()) - float(p[mask].mean()))

    return {
        "count": n,
        "auc": auc,
        "acc": acc,
        "brier": brier,
        "rmse": rmse,
        "log_loss": ll,
        "ece": float(ece),
        "pos_rate": float(y.mean()),
    }


def _compute_entropy_and_eff_count(weights: np.ndarray) -> Tuple[float, float]:
    """Compute Shannon entropy (nats) and effective support exp(H) for a probability vector."""
    arr = np.asarray(weights, dtype=np.float64)
    arr = arr[arr > 1e-12]
    if arr.size == 0:
        return 0.0, 0.0
    arr = arr / arr.sum()
    ent = float(-np.sum(arr * np.log(arr)))
    return ent, float(math.exp(ent))


def _decode_tokens_clean(
    tokens: List[str],
    weights: np.ndarray,
    language: str,
    valid_mask: Optional[np.ndarray] = None,
    extra_zh_vocab: Optional[Dict[str, str]] = None,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """
    Convert raw BPE/WordPiece token arrays + attention weights into structured token items
    and merged contiguous keyword spans for readable Tier-3 visualization.

    For Chinese (`language == "zh"`), groups contiguous Hanzi tokens into mathematical
    compound words via `segment_zh_token_spans` so both inline hover tooltips and
    top-keyword rankings reflect whole math concepts (e.g. "三角形", "面积") instead
    of isolated characters.
    """
    special_set = {"[PAD]", "[CLS]", "[SEP]", "[UNK]", "<pad>", "<s>", "</s>", "<unk>"}
    items: List[Dict[str, Any]] = []
    max_len = min(len(tokens), len(weights))
    for idx in range(max_len):
        raw_tok = str(tokens[idx])
        is_valid = True if valid_mask is None else bool(valid_mask[idx])
        is_spec = raw_tok in special_set
        if not is_valid and is_spec:
            continue
        if raw_tok in ("[PAD]", "<pad>"):
            continue

        w = float(weights[idx])
        if language == "en":
            has_space_before = raw_tok.startswith("Ġ")
            clean_txt = raw_tok[1:] if has_space_before else raw_tok
            is_cont = (not has_space_before) and (len(items) > 0) and (not items[-1]["is_special"])
        else:
            if raw_tok.startswith("##"):
                clean_txt = raw_tok[2:]
                is_cont = len(items) > 0 and not items[-1]["is_special"]
                has_space_before = False
            else:
                clean_txt = raw_tok
                is_cont = False
                has_space_before = False

        items.append({
            "idx": int(idx),
            "raw_token": raw_tok,
            "text": clean_txt,
            "weight": w,
            "is_special": is_spec,
            "is_continuation": is_cont,
            "has_space_before": has_space_before,
        })

    punct_chars = set(".,;:!?()[]{}|/\\-+=*\"'，。、；：！？（）【】《》“”‘’")

    if language == "zh":
        segment_zh_token_spans(items, extra_vocab=extra_zh_vocab)
        # Aggregate attention weights per compound word span (or ASCII/number continuation)
        words_by_span: Dict[int, Dict[str, Any]] = {}
        for it in items:
            if it["is_special"]:
                continue
            txt = it["text"]
            if not txt.strip():
                continue
            sid = int(it["span_id"])
            if sid not in words_by_span:
                words_by_span[sid] = {
                    "text": it.get("word_text", txt),
                    "weight": it["weight"],
                    "token_indices": list(it.get("word_token_indices", [it["idx"]])),
                    "primary_idx": it["idx"],
                    "lexicon_gloss": it.get("lexicon_gloss"),
                }
            else:
                words_by_span[sid]["weight"] += it["weight"]
        words = list(words_by_span.values())
    else:
        words = []
        for it in items:
            if it["is_special"]:
                continue
            txt = it["text"]
            if not txt.strip():
                continue
            if it["is_continuation"] and words:
                words[-1]["text"] += txt
                words[-1]["weight"] += it["weight"]
                words[-1]["token_indices"].append(it["idx"])
            else:
                words.append({
                    "text": txt,
                    "weight": it["weight"],
                    "token_indices": [it["idx"]],
                    "primary_idx": it["idx"],
                })

    ranked_words = [
        w for w in words
        if any(ch not in punct_chars for ch in w["text"])
    ]
    ranked_words.sort(key=lambda d: d["weight"], reverse=True)
    return items, ranked_words


def build_item_cache_fold0(
    dataset_key: str,
    model_key: str = "acd_mmkt_v3",
    force: bool = False,
    checkpoint_path: Optional[Path] = None,
    cache_path: Optional[Path] = None,
) -> Path:
    """
    Build and persist the lightweight Fold-0 static item cache for a dataset and model.
    Supports both ACDMMKTv3 and ACDMMKTv3_1 (Pairwise GCN / Standard 0-Layer).
    """
    cfg = DATASET_CONFIGS[dataset_key]
    norm_model = normalize_model_key(model_key)
    spec = ACD_MODEL_SPECS[norm_model]
    out_cache_path = cache_path or get_model_cache_paths(dataset_key, norm_model)["item_cache_path"]
    if out_cache_path.exists() and not force:
        return out_cache_path

    ckpt_path = checkpoint_path or resolve_model_checkpoint(dataset_key, norm_model)
    if ckpt_path is None or not ckpt_path.exists():
        expected = get_expected_checkpoint_path(dataset_key, norm_model)
        raise FileNotFoundError(
            f"Checkpoint for {dataset_key}/{norm_model} not found. Expected at: {expected}"
        )

    print(
        f"[{dataset_key.upper()} | {norm_model}] Building Fold-0 item cache from {ckpt_path}...",
        flush=True,
    )
    t0 = time.perf_counter()

    m_type = "acd_mmkt_v3_1" if spec.version == "v3_1" else "acd_mmkt_v3"
    if dataset_key == "eedi":
        item_bank = load_eedi_static_item_bank(str(cfg.processed_dir), model_type=m_type)
    else:
        item_bank = load_static_item_bank_optimized(str(cfg.processed_dir), model_type=m_type)

    aux = torch.load(cfg.aux_metadata_path, map_location="cpu", weights_only=False)
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    assert int(ckpt.get("val_fold", 0)) == 0, f"Expected fold 0 checkpoint, got {ckpt.get('val_fold')}"
    model_cfg = dict(ckpt["model_cfg"])
    mu_concept_fold0 = aux["mu_concept_folds"][0].float()
    n_q_fold0 = aux["N_q_folds"][0]

    if spec.version == "v3_1":
        model = ACDMMKTv3_1(
            static_item_bank=item_bank,
            d_raw_txt=int(model_cfg.get("d_raw_txt", 768)),
            d_raw_img=int(model_cfg.get("d_raw_img", 768)),
            d_model=int(model_cfg.get("d_model", 128)),
            num_heads=int(model_cfg.get("num_heads", 4)),
            max_seq_len=int(model_cfg.get("max_seq_len", 200)),
            dropout=float(model_cfg.get("dropout", 0.15)),
            p_drop=0.0,
            concept_mode=str(model_cfg.get("concept_mode", spec.concept_mode)),
            gcn_layers=int(model_cfg.get("gcn_layers", 1)),
            gamma_vis=float(model_cfg.get("gamma_vis", 1.5)),
            delta_a=float(model_cfg.get("delta_a", 0.1)),
            use_solution=bool(model_cfg.get("use_solution", True)),
            use_visual=bool(model_cfg.get("use_visual", True)),
            use_exercise_attn=bool(model_cfg.get("use_exercise_attn", True)),
            use_lltm_r_residual=bool(model_cfg.get("use_lltm_r_residual", True)),
            post_diag_mode=str(model_cfg.get("post_diag_mode", "none")),
        )
        model.set_seen_item_mask(n_q_fold0)
    else:
        model = ACDMMKTv3(
            static_item_bank=item_bank,
            d_raw_txt=model_cfg.get("d_raw_txt", 768),
            d_raw_img=model_cfg.get("d_raw_img", 768),
            d_model=model_cfg.get("d_model", 128),
            num_heads=model_cfg.get("num_heads", 4),
            max_seq_len=model_cfg.get("max_seq_len", 200),
            dropout=model_cfg.get("dropout", 0.15),
            p_drop=0.0,
            hgnn_layers=model_cfg.get("hgnn_layers", 2),
            gamma_vis=model_cfg.get("gamma_vis", 1.5),
            delta_a=model_cfg.get("delta_a", 0.1),
            use_solution=model_cfg.get("use_solution", True),
            use_visual=model_cfg.get("use_visual", True),
            use_multimodal=model_cfg.get("use_multimodal", True),
            unanchored_concept=model_cfg.get("unanchored_concept", False),
            polluted_experience_attn=model_cfg.get("polluted_experience_attn", False),
            use_deep_irt=model_cfg.get("use_deep_irt", True),
            use_hypergraph=model_cfg.get("use_hypergraph", True),
            use_gram_schmidt=model_cfg.get("use_gram_schmidt", True),
            post_diag_mode=model_cfg.get("post_diag_mode", "none"),
        )

    model.load_state_dict(ckpt["model_state_dict"], strict=True)
    model.eval()

    with torch.no_grad():
        all_kc_emb = model.compute_all_kc_embeddings().detach().cpu().float()
        model.precompute_item_bank_cache(mu_concept_fold0)

    props = {}
    for k, v in model.cached_item_properties.items():
        if isinstance(v, torch.Tensor):
            props[k] = v.detach().cpu().float() if v.dtype.is_floating_point else v.detach().cpu()

    has_sol_images = bool((item_bank["modality_masks"][:, 2] > 0.5).any().item())
    if spec.version == "v3_1":
        payload = {
            "dataset": dataset_key,
            "model_key": norm_model,
            "model_version": "v3_1",
            "val_fold": 0,
            "model_cfg": model_cfg,
            "has_solution_images": has_sol_images,
            "all_kc_emb": all_kc_emb,
            "cached_item_properties": props,
            "seen_item_mask": model.seen_item_mask.detach().cpu().bool(),
            "theta_step_heads": F.softplus(model.sub3.omega_step).detach().cpu().float(),
            "theta_time_heads": F.softplus(model.sub3.omega_time).detach().cpu().float(),
            "theta_kc_heads": F.softplus(model.sub3.omega_kc).detach().cpu().float(),
            "eta_first_heads": model.sub3.eta_first.detach().cpu().float(),
            "eta_batch_heads": model.sub3.eta_batch.detach().cpu().float(),
        }
    else:
        payload = {
            "dataset": dataset_key,
            "model_key": norm_model,
            "model_version": "v3",
            "val_fold": 0,
            "model_cfg": model_cfg,
            "has_solution_images": has_sol_images,
            "all_kc_emb": all_kc_emb,
            "cached_item_properties": props,
            "theta_decay_heads": F.softplus(model.sub3.omega_decay).detach().cpu().float(),
            "gamma_time": float(F.softplus(model.sub3.omega_time).item()),
            "gamma_kc": float(F.softplus(model.sub3.omega_kc).item()),
        }

    out_cache_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_cache_path.with_suffix(".tmp.pt")
    torch.save(payload, tmp_path)
    tmp_path.replace(out_cache_path)
    elapsed = time.perf_counter() - t0
    size_mb = out_cache_path.stat().st_size / 1e6
    print(f"[{dataset_key.upper()} | {norm_model}] Saved item cache ({size_mb:.2f} MB) in {elapsed:.2f}s.", flush=True)
    return out_cache_path


class SharedDatasetContext:
    """
    Dataset-level shared read-only resources (strided test sequences, baseline
    predictions, mmap static item bank, and offline Fold-0 2PL-IRT anchors).
    Shared across ACD-MMKTv3 and ACD-MMKTv3.1 engines for the same dataset.
    """

    def __init__(self, dataset_key: str, question_store: Any):
        self.dataset_key = dataset_key
        self.cfg: DatasetPathsConfig = DATASET_CONFIGS[dataset_key]
        self.qstore = question_store

        # Memory-mapped handle to static_item_bank.pt for <1ms single-item slicing
        try:
            self._mmap_bank = torch.load(self.cfg.static_item_bank_path, mmap=True, map_location="cpu")
        except Exception:
            self._mmap_bank = torch.load(self.cfg.static_item_bank_path, map_location="cpu")

        self.bank_static_ctx: torch.Tensor = self._mmap_bank.get(
            "question_static_ctx",
            torch.zeros((self.cfg.num_questions, 15), dtype=torch.float32),
        ).float()
        self.bank_modality_masks: torch.Tensor = torch.from_numpy(self.qstore.modality_masks).float()
        self.bank_M_patch_q: torch.Tensor = torch.from_numpy(self.qstore.M_patch_q).float()
        self.mu_concept_prior: torch.Tensor = torch.from_numpy(self.qstore.mu_concept_fold0).float()
        self.seen_item_mask: torch.Tensor = torch.from_numpy(self.qstore.n_q_fold0 > 0).bool()

        # Load offline leak-free Fold-0 2PL-IRT reference (b_q_irt, a_q_irt) if available
        self.b_q_irt: Optional[np.ndarray] = None
        self.a_q_irt: Optional[np.ndarray] = None
        self.n_q_train_irt: Optional[np.ndarray] = None
        if self.cfg.offline_2pl_irt_path.exists():
            irt_obj = torch.load(self.cfg.offline_2pl_irt_path, map_location="cpu", weights_only=False)
            self.b_q_irt = irt_obj["b_q_irt"].float().numpy()
            self.a_q_irt = irt_obj["a_q_irt"].float().numpy()
            if "n_q_train_irt" in irt_obj:
                self.n_q_train_irt = irt_obj["n_q_train_irt"].numpy()

        # Load strided test sequences & baseline predictions
        self._load_test_sequences_and_baselines()
        self._build_question_inverted_index()

    def _load_test_sequences_and_baselines(self) -> None:
        """Load strided test windows and verify 1-to-1 target alignment."""
        raw_test = torch.load(self.cfg.sequences_test_path, map_location="cpu", weights_only=False)
        if self.dataset_key == "eedi":
            strided, eval_mask = build_eedi_test_strided_windows(raw_test, max_seq_len=200, stride=100)
        else:
            strided, eval_mask = build_test_strided_windows(raw_test, max_seq_len=200, stride=100)
            dt_lag = strided["delta_t_lag"]
            dt_kc = strided["delta_t_kc"]
            strided["norm_delta_t_lag"] = torch.clamp(dt_lag, min=0.0, max=1.0)
            strided["norm_delta_t_kc"] = torch.where(
                dt_kc >= 0,
                torch.clamp(dt_kc / 16.118, min=0.0, max=1.0),
                torch.zeros_like(dt_kc),
            )
            strided["kc_first_flag"] = (dt_kc < 0).float()

        self.strided_test = strided
        self.eval_mask = eval_mask.bool()
        self.n_eval = int(self.eval_mask.sum().item())
        assert self.n_eval == self.cfg.num_eval_interactions, (
            f"Eval count mismatch on {self.dataset_key}: {self.n_eval} != {self.cfg.num_eval_interactions}"
        )

        seq_targets = self.strided_test["r_seq"][self.eval_mask].numpy().astype(np.int64)
        if self.cfg.acd_targets_path.exists():
            acd_targets = np.load(self.cfg.acd_targets_path).astype(np.int64)
            assert np.array_equal(acd_targets, seq_targets), (
                f"Target mismatch between sequences_test and test_targets.npy on {self.dataset_key}"
            )
        self.eval_targets = seq_targets
        self.eval_q_ids = self.strided_test["q_seq"][self.eval_mask].numpy().astype(np.int64)

        self.baseline_preds: Dict[str, np.ndarray] = {}
        for m_name, p_path in self.cfg.baseline_preds_paths.items():
            arr = np.load(p_path).astype(np.float32)
            assert len(arr) == self.n_eval, f"{m_name} length {len(arr)} != {self.n_eval}"
            self.baseline_preds[m_name] = arr

        flat_idx_grid = torch.full(self.eval_mask.shape, -1, dtype=torch.int64)
        flat_idx_grid[self.eval_mask] = torch.arange(self.n_eval, dtype=torch.int64)
        self.flat_idx_grid = flat_idx_grid

        uid_list = self.strided_test["uid_seq"].tolist()
        self.uid_to_windows: Dict[int, List[int]] = defaultdict(list)
        for w_idx, u in enumerate(uid_list):
            self.uid_to_windows[int(u)].append(w_idx)

        self.student_step_maps: Dict[int, Dict[str, Any]] = {}
        ctx_starts = self.strided_test["context_start"].tolist()
        seq_masks = self.strided_test["seq_mask"].bool()

        for uid, w_indices in self.uid_to_windows.items():
            w_sorted = sorted(w_indices, key=lambda wi: int(ctx_starts[wi]))
            self.uid_to_windows[uid] = w_sorted
            global_steps: Dict[int, Tuple[int, int, int]] = {}
            max_g_step = -1
            for wi in w_sorted:
                cs = int(ctx_starts[wi])
                s_len = int(seq_masks[wi].sum().item())
                max_g_step = max(max_g_step, cs + s_len - 1)
                if cs == 0 and 0 not in global_steps and s_len > 0:
                    global_steps[0] = (wi, 0, -1)
                eval_locals = torch.where(self.eval_mask[wi])[0].tolist()
                for loc in eval_locals:
                    g_step = cs + int(loc)
                    flat_i = int(flat_idx_grid[wi, loc].item())
                    global_steps[g_step] = (wi, int(loc), flat_i)

            self.student_step_maps[uid] = {
                "windows": w_sorted,
                "total_steps": max_g_step + 1,
                "steps": global_steps,
            }

        # Precompute flat step-level alignment vectors for fast overview stratification
        self._precompute_flat_step_metadata()

    def _precompute_flat_step_metadata(self) -> None:
        """Precompute boolean strata masks across all n_eval test interactions once."""
        r_seq = self.strided_test["r_seq"].numpy()
        ctx_starts = self.strided_test["context_start"].numpy()
        post_diag_all = (
            self.strided_test["post_diag_vec"][0].numpy()
            if "post_diag_vec" in self.strided_test
            else None
        )

        win_indices, loc_indices = torch.where(self.eval_mask)
        win_np = win_indices.numpy()
        loc_np = loc_indices.numpy()

        prev_r_flat = np.full(self.n_eval, -1, dtype=np.int64)
        valid_prev = loc_np >= 1
        prev_r_flat[valid_prev] = r_seq[win_np[valid_prev], loc_np[valid_prev] - 1]
        self.prev_r_flat = prev_r_flat
        self.g_step_flat = ctx_starts[win_np] + loc_np

        if post_diag_all is not None:
            self.is_dom_misc_flat = post_diag_all[win_np, loc_np, 4] > 0.5
            self.is_overconf_flat = post_diag_all[win_np, loc_np, 7] > 0.5
        else:
            self.is_dom_misc_flat = np.zeros(self.n_eval, dtype=bool)
            self.is_overconf_flat = np.zeros(self.n_eval, dtype=bool)

        # Reconstruct elapsed lag days for long-gap strata (1d, 7d)
        norm_lag_flat = np.clip(self.strided_test["norm_delta_t_lag"][self.eval_mask].numpy(), 0.0, 1.0)
        self.lag_days_flat = np.expm1(norm_lag_flat * _LOG1P_1E7) / 86400.0

    def _build_question_inverted_index(self) -> None:
        """Index evaluated occurrences by question ID for instant Q_id search."""
        self.q_to_occurrences: Dict[int, List[Tuple[int, int]]] = defaultdict(list)
        q_seq = self.strided_test["q_seq"]
        for uid, info in self.student_step_maps.items():
            for g_step, (wi, loc, flat_i) in info["steps"].items():
                if flat_i < 0:
                    continue
                qid = int(q_seq[wi, loc].item())
                self.q_to_occurrences[qid].append((uid, g_step))


class DatasetInferenceEngine:
    """
    Lightweight Fold-0 inference, counterfactual probing, and 4-tier evidence engine
    for a single (dataset, model_key) pair.
    """

    def __init__(
        self,
        dataset_key: str,
        question_store: Any,
        model_key: str = "acd_mmkt_v3",
        shared_ctx: Optional[SharedDatasetContext] = None,
        checkpoint_path: Optional[Path] = None,
        cache_paths: Optional[Dict[str, Path]] = None,
    ):
        """Load Fold-0 item cache, lightweight submodules, aligned sequences, and student index."""
        self.dataset_key = dataset_key
        self.cfg = DATASET_CONFIGS[dataset_key]
        self.qstore = question_store
        self.model_key = normalize_model_key(model_key)
        self.spec = ACD_MODEL_SPECS[self.model_key]
        self.model_version = self.spec.version
        self.device = torch.device("cpu")

        self.shared = shared_ctx or SharedDatasetContext(dataset_key, question_store)
        self.strided_test = self.shared.strided_test
        self.eval_mask = self.shared.eval_mask
        self.n_eval = self.shared.n_eval
        self.eval_targets = self.shared.eval_targets
        self.eval_q_ids = self.shared.eval_q_ids
        self.flat_idx_grid = self.shared.flat_idx_grid
        self.uid_to_windows = self.shared.uid_to_windows
        self.student_step_maps = self.shared.student_step_maps
        self.q_to_occurrences = self.shared.q_to_occurrences
        self._mmap_bank = self.shared._mmap_bank
        self.bank_static_ctx = self.shared.bank_static_ctx
        self.bank_modality_masks = self.shared.bank_modality_masks
        self.bank_M_patch_q = self.shared.bank_M_patch_q
        self.mu_concept_prior = self.shared.mu_concept_prior
        self.seen_item_mask = self.shared.seen_item_mask

        resolved_caches = cache_paths or get_model_cache_paths(dataset_key, self.model_key)
        self.item_cache_path = resolved_caches["item_cache_path"]
        self.student_index_path = resolved_caches["student_index_path"]
        self.fallback_preds_path = resolved_caches["fallback_preds_path"]

        ckpt_path = checkpoint_path or resolve_model_checkpoint(dataset_key, self.model_key)
        if ckpt_path is None or not ckpt_path.exists():
            expected = get_expected_checkpoint_path(dataset_key, self.model_key)
            raise FileNotFoundError(
                f"Checkpoint for {dataset_key}/{self.model_key} not found. Expected at: {expected}"
            )
        self.checkpoint_path = ckpt_path

        if not self.item_cache_path.exists():
            build_item_cache_fold0(
                dataset_key,
                model_key=self.model_key,
                checkpoint_path=self.checkpoint_path,
                cache_path=self.item_cache_path,
            )

        cache = torch.load(self.item_cache_path, map_location="cpu", weights_only=False)
        self.model_cfg: Dict[str, Any] = dict(cache["model_cfg"])
        self.has_solution_images: bool = bool(cache["has_solution_images"])
        self.all_kc_emb: torch.Tensor = cache["all_kc_emb"].float()
        self.item_props: Dict[str, torch.Tensor] = cache["cached_item_properties"]

        if self.model_version == "v3_1":
            self.theta_step_heads: List[float] = [float(x) for x in cache["theta_step_heads"].tolist()]
            self.theta_time_heads: List[float] = [float(x) for x in cache["theta_time_heads"].tolist()]
            self.theta_kc_heads: List[float] = [float(x) for x in cache["theta_kc_heads"].tolist()]
            self.eta_first_heads: List[float] = [float(x) for x in cache["eta_first_heads"].tolist()]
            self.eta_batch_heads: List[float] = [float(x) for x in cache["eta_batch_heads"].tolist()]
            self.theta_decay_heads = self.theta_step_heads
            self.gamma_time = float(np.mean(self.theta_time_heads))
            self.gamma_kc = float(np.mean(self.theta_kc_heads))
            if "seen_item_mask" in cache:
                self.seen_item_mask = cache["seen_item_mask"].bool()
        else:
            self.theta_decay_heads = [float(x) for x in cache["theta_decay_heads"].tolist()]
            self.gamma_time = float(cache["gamma_time"])
            self.gamma_kc = float(cache["gamma_kc"])
            self.theta_step_heads = self.theta_decay_heads
            self.theta_time_heads = [self.gamma_time] * len(self.theta_decay_heads)
            self.theta_kc_heads = [self.gamma_kc] * len(self.theta_decay_heads)
            self.eta_first_heads = [0.0] * len(self.theta_decay_heads)
            self.eta_batch_heads = [0.0] * len(self.theta_decay_heads)

        # Instantiate ONLY the 4 lightweight neural submodules (~3 MB) with strict=True weights
        ckpt = torch.load(self.checkpoint_path, map_location="cpu", weights_only=False)
        state_dict: Dict[str, torch.Tensor] = ckpt["model_state_dict"]
        self._init_submodules(state_dict)

        # Load saved Fold-0 predictions (or compute deterministically from cached item props)
        self.preds_by_model: Dict[str, np.ndarray] = dict(self.shared.baseline_preds)
        self.preds_by_model[self.model_key] = self._load_or_compute_model_predictions()

        # LRU cache of computed student window forward passes
        self._student_lru: OrderedDict[int, Dict[int, Dict[str, Any]]] = OrderedDict()
        self._student_lru_cap = 16

        # Load or build student index + overview metrics
        if self.student_index_path.exists():
            with open(self.student_index_path, "r", encoding="utf-8") as f:
                idx_payload = json.load(f)
            self.dataset_overview = idx_payload["overview"]
            self.student_summaries: List[Dict[str, Any]] = idx_payload["students"]
        else:
            idx_payload = self.build_student_index_fold0(save=True)
            self.dataset_overview = idx_payload["overview"]
            self.student_summaries = idx_payload["students"]

        self.student_summary_by_uid: Dict[int, Dict[str, Any]] = {
            int(s["uid"]): s for s in self.student_summaries
        }

    def _init_submodules(self, state_dict: Dict[str, torch.Tensor]) -> None:
        """Instantiate v3 or v3.1 submodules and load checkpoint weights strictly."""
        d_model = int(self.model_cfg.get("d_model", 128))
        num_heads = int(self.model_cfg.get("num_heads", 4))
        max_seq_len = int(self.model_cfg.get("max_seq_len", 200))
        dropout = float(self.model_cfg.get("dropout", 0.15))
        use_visual = bool(self.model_cfg.get("use_visual", True))
        use_solution = bool(self.model_cfg.get("use_solution", True))
        gamma_vis = float(self.model_cfg.get("gamma_vis", 1.5))
        delta_a = float(self.model_cfg.get("delta_a", 0.1))

        post_diag_mode = str(self.model_cfg.get("post_diag_mode", "none")).lower()
        d_post_diag = 4 if post_diag_mode == "behavioral" else (8 if post_diag_mode == "diagnostic" else 0)
        self.post_diag_mode = post_diag_mode
        self.d_post_diag = d_post_diag

        if self.model_version == "v3_1":
            self.query_decoupled = True
            self.use_exercise_attn = bool(self.model_cfg.get("use_exercise_attn", True))
            self.use_lltm_r_residual = bool(self.model_cfg.get("use_lltm_r_residual", True))
            self.concept_mode = str(self.model_cfg.get("concept_mode", self.spec.concept_mode)).lower()

            self.sub1 = TextGuidedCrossAligner(
                d_raw_txt=int(self.model_cfg.get("d_raw_txt", 768)),
                d_raw_img=int(self.model_cfg.get("d_raw_img", 768)),
                d_model=d_model,
                d_static_ctx=15,
                dropout=dropout,
                use_visual=use_visual,
                use_solution=use_solution,
                use_multimodal=True,
                has_solution_images=self.has_solution_images,
            ).eval()

            self.sub2 = LLTMRPsychometricDecomposer(
                num_kcs=self.cfg.num_kcs,
                num_questions=self.cfg.num_questions,
                d_raw_kc=int(self.model_cfg.get("d_raw_txt", 768)),
                d_model=d_model,
                concept_mode=self.concept_mode,
                gcn_layers=int(self.model_cfg.get("gcn_layers", 1)),
                gamma_vis=gamma_vis,
                dropout=dropout,
                use_solution=use_solution,
                use_visual=use_visual,
                use_lltm_r_residual=self.use_lltm_r_residual,
            ).eval()

            self.sub3 = PairwiseMonotonicRetriever(
                d_model=d_model,
                num_heads=num_heads,
                max_seq_len=max_seq_len,
                dropout=dropout,
                d_post_diag=d_post_diag,
                use_exercise_attn=self.use_exercise_attn,
            ).eval()

            self.sub4 = Identifiable2PLIRT(
                d_model=d_model,
                delta_a=delta_a,
                use_deep_irt=True,
                use_solution=use_solution,
                use_multimodal=True,
                ability_interaction_mode="hadamard",
                discrimination_mode="content_2pl",
                num_questions=self.cfg.num_questions,
            ).eval()
        else:
            self.query_decoupled = bool(self.model_cfg.get("query_decoupled", False))
            self.use_exercise_attn = bool(self.model_cfg.get("use_exercise_attn", True))
            self.use_lltm_r_residual = False
            self.concept_mode = "hgnn_2layer"

            self.sub1 = TextGuidedCrossAligner(
                d_raw_txt=self.model_cfg.get("d_raw_txt", 768),
                d_raw_img=self.model_cfg.get("d_raw_img", 768),
                d_model=d_model,
                d_static_ctx=15,
                dropout=dropout,
                use_visual=use_visual,
                use_solution=use_solution,
                use_multimodal=self.model_cfg.get("use_multimodal", True),
                has_solution_images=self.has_solution_images,
            ).eval()

            self.sub2 = IdentifiableRaschHypergraph(
                num_kcs=self.cfg.num_kcs,
                d_raw_kc=self.model_cfg.get("d_raw_txt", 768),
                d_model=d_model,
                hgnn_layers=self.model_cfg.get("hgnn_layers", 2),
                gamma_vis=gamma_vis,
                dropout=dropout,
                use_solution=use_solution,
                use_visual=use_visual,
                use_hypergraph=self.model_cfg.get("use_hypergraph", True),
                use_gram_schmidt=self.model_cfg.get("use_gram_schmidt", True),
                unanchored_concept=self.model_cfg.get("unanchored_concept", False),
                use_multimodal=self.model_cfg.get("use_multimodal", True),
            ).eval()

            self.sub3 = AtomicMonotonicRetriever(
                d_model=d_model,
                num_heads=num_heads,
                max_seq_len=max_seq_len,
                dropout=dropout,
                d_post_diag=d_post_diag,
                polluted_experience_attn=self.model_cfg.get("polluted_experience_attn", False),
                use_multimodal=self.model_cfg.get("use_multimodal", True),
            ).eval()

            self.sub4 = Identifiable2PLIRT(
                d_model=d_model,
                delta_a=delta_a,
                use_deep_irt=self.model_cfg.get("use_deep_irt", True),
                use_solution=use_solution,
                use_multimodal=self.model_cfg.get("use_multimodal", True),
            ).eval()

        buckets: Dict[str, Dict[str, torch.Tensor]] = {"sub1": {}, "sub2": {}, "sub3": {}, "sub4": {}}
        for key, val in state_dict.items():
            if "." not in key:
                continue
            prefix, rest = key.split(".", 1)
            if prefix in buckets:
                buckets[prefix][rest] = val

        self.sub1.load_state_dict(buckets["sub1"], strict=True)
        self.sub2.load_state_dict(buckets["sub2"], strict=True)
        self.sub3.load_state_dict(buckets["sub3"], strict=True)
        self.sub4.load_state_dict(buckets["sub4"], strict=True)

    def _load_or_compute_model_predictions(self) -> np.ndarray:
        """Load saved Fold-0 test_predictions.npy or compute deterministically via cached item props."""
        candidate_paths: List[Path] = []
        if self.model_key == "acd_mmkt_v3":
            candidate_paths.append(self.cfg.acd_preds_path)
        candidate_paths.append(self.checkpoint_path.parent / "test_predictions.npy")
        candidate_paths.append(self.fallback_preds_path)

        for p_path in candidate_paths:
            if p_path.exists():
                arr = np.load(p_path).astype(np.float32)
                if len(arr) == self.n_eval:
                    return arr

        print(
            f"[{self.dataset_key.upper()} | {self.model_key}] Generating Fold-0 predictions from checkpoint...",
            flush=True,
        )
        t0 = time.perf_counter()
        total_windows = int(self.strided_test["q_seq"].size(0))
        preds_chunks: List[np.ndarray] = []
        chunk_bs = 128

        with torch.no_grad():
            for start in range(0, total_windows, chunk_bs):
                end = min(start + chunk_bs, total_windows)
                q_seq = self.strided_test["q_seq"][start:end]
                r_seq = self.strided_test["r_seq"][start:end]
                norm_lag = self.strided_test["norm_delta_t_lag"][start:end]
                norm_kc = self.strided_test["norm_delta_t_kc"][start:end]
                em = self.eval_mask[start:end]

                c_C_seq = self.item_props["c_C"][q_seq]
                v_stem_seq = self.item_props["v_stem"][q_seq]
                v_sol_seq = self.item_props["v_sol"][q_seq]
                x_seq = self.item_props["x_q"][q_seq]
                d_q_seq = self.item_props["d_q"][q_seq]
                mu_q_seq = self.item_props["mu_q"][q_seq]
                tilde_mu_seq = self.item_props["tilde_mu"][q_seq]

                v_post_diag = self._build_v_post_diag(slice(start, end), q_seq, r_seq, norm_lag)

                if self.model_version == "v3_1":
                    x_query_seq = self.item_props["x_query"][q_seq]
                    kc_first_flag = self.strided_test.get("kc_first_flag")
                    batch_flag = self.strided_test.get("batch_flag")
                    h_seq, tilde_x_seq, _ = self.sub3(
                        x_seq=x_seq,
                        c_C_seq=c_C_seq,
                        mu_q_seq=mu_q_seq,
                        d_q_seq=d_q_seq,
                        r_seq=r_seq,
                        delta_t_lag=norm_lag,
                        delta_t_kc=norm_kc,
                        v_post_diag=v_post_diag,
                        x_query_seq=x_query_seq,
                        kc_first_flag=kc_first_flag[start:end] if kc_first_flag is not None else None,
                        batch_flag=batch_flag[start:end] if batch_flag is not None else None,
                    )
                else:
                    h_seq, tilde_x_seq, _ = self.sub3(
                        x_seq=x_seq,
                        c_C_seq=c_C_seq,
                        mu_q_seq=mu_q_seq,
                        d_q_seq=d_q_seq,
                        r_seq=r_seq,
                        delta_t_lag=norm_lag,
                        delta_t_kc=norm_kc,
                        v_post_diag=v_post_diag,
                    )

                _, probs, _, _ = self.sub4(
                    h_t=h_seq,
                    c_C_t=c_C_seq,
                    d_q_t=d_q_seq,
                    v_stem_t=v_stem_seq,
                    v_sol_t=v_sol_seq,
                    tilde_mu_t=tilde_mu_seq,
                    tilde_x_t=tilde_x_seq,
                    q_ids_seq=q_seq,
                )
                if em.any():
                    preds_chunks.append(probs[em].detach().float().cpu().numpy())

        flat_preds = np.concatenate(preds_chunks).astype(np.float32)
        assert len(flat_preds) == self.n_eval
        self.fallback_preds_path.parent.mkdir(parents=True, exist_ok=True)
        np.save(self.fallback_preds_path, flat_preds)
        print(
            f"[{self.dataset_key.upper()} | {self.model_key}] Computed & cached {self.n_eval:,} Fold-0 predictions "
            f"in {time.perf_counter() - t0:.2f}s.",
            flush=True,
        )
        return flat_preds

    def _build_v_post_diag(
        self,
        win_idx: Any,
        q_seq: torch.Tensor,
        r_seq: torch.Tensor,
        norm_lag: torch.Tensor,
    ) -> Optional[torch.Tensor]:
        """Construct causal post-response diagnostic tensor for historical steps."""
        if self.post_diag_mode == "behavioral":
            batch_flag = self.strided_test["batch_flag"][win_idx].unsqueeze(-1).float()
            q_fmt = self.bank_static_ctx[q_seq, 0:1]
            return torch.cat(
                [r_seq.unsqueeze(-1).float(), batch_flag, norm_lag.unsqueeze(-1).float(), q_fmt.float()],
                dim=-1,
            )
        if self.post_diag_mode == "diagnostic":
            if "post_diag_vec" in self.strided_test:
                return self.strided_test["post_diag_vec"][0, win_idx].float()
            return torch.zeros((q_seq.size(0), q_seq.size(1), self.d_post_diag), dtype=torch.float32)
        return None

    def _forward_sub3_with_heads(
        self,
        x_seq: torch.Tensor,
        c_C_seq: torch.Tensor,
        mu_q_seq: torch.Tensor,
        d_q_seq: torch.Tensor,
        r_seq: torch.Tensor,
        delta_t_lag: torch.Tensor,
        delta_t_kc: torch.Tensor,
        v_post_diag: Optional[torch.Tensor],
        x_query_seq: Optional[torch.Tensor],
        kc_first_flag: Optional[torch.Tensor],
        batch_flag: Optional[torch.Tensor],
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, Dict[str, Any]]:
        """
        Execute Subsystem 3 identically to `sub3.forward(...)` while additionally
        returning per-head retrieval attention matrices `[B, M, L, L]` and temporal
        diagnostics (pairwise elapsed seconds for v3.1, or step-penalty share for v3).
        """
        B, L, D = x_seq.shape
        device = x_seq.device
        sub3 = self.sub3
        num_heads = sub3.num_heads
        head_dim = sub3.head_dim

        # Stream 1: Contextualized exercise representations
        causal_mask_ex = torch.triu(torch.ones(L, L, device=device, dtype=torch.bool), diagonal=1)
        if self.model_version == "v3_1":
            if x_query_seq is None:
                raise ValueError("v3.1 requires x_query_seq")
            if sub3.use_exercise_attn and sub3.exercise_causal_attn is not None and sub3.norm_exercise is not None:
                ex_k = sub3._run_causal_attn(sub3.exercise_causal_attn, x_seq, causal_mask_ex)
                tilde_x = sub3.norm_exercise(x_seq + sub3.dropout(ex_k))
                ex_q = sub3._run_causal_attn(sub3.exercise_causal_attn, x_query_seq, causal_mask_ex)
                tilde_x_query = sub3.norm_exercise(x_query_seq + sub3.dropout(ex_q))
            else:
                tilde_x = x_seq
                tilde_x_query = x_query_seq
        else:
            if sub3.use_exercise_attn and sub3.exercise_causal_attn is not None:
                ex_out = sub3._run_causal_attn(sub3.exercise_causal_attn, x_seq, causal_mask_ex)
                tilde_x = sub3.norm_exercise(x_seq + sub3.dropout(ex_out))
                if sub3.query_decoupled and x_query_seq is not None:
                    ex_q_out = sub3._run_causal_attn(sub3.exercise_causal_attn, x_query_seq, causal_mask_ex)
                    tilde_x_query = sub3.norm_exercise(x_query_seq + sub3.dropout(ex_q_out))
                else:
                    tilde_x_query = tilde_x
            else:
                tilde_x = x_seq
                tilde_x_query = x_query_seq if (sub3.query_decoupled and x_query_seq is not None) else x_seq

        # Stream 2: Atomic empirical experience stream
        y_seq = sub3.compute_experience_stream(
            c_C_seq=c_C_seq,
            mu_q_seq=mu_q_seq,
            d_q_seq=d_q_seq,
            r_seq=r_seq,
            v_post_diag=v_post_diag,
        )

        # Multi-head projections
        Q = sub3.W_Q_ret(tilde_x_query).view(B, L, num_heads, head_dim).transpose(1, 2)
        K = sub3.W_K_ret(tilde_x).view(B, L, num_heads, head_dim).transpose(1, 2)
        V = sub3.W_V_ret(y_seq).view(B, L, num_heads, head_dim).transpose(1, 2)

        scale_ret = 1.0 / (head_dim ** 0.5)
        scores_content = torch.matmul(Q, K.transpose(-2, -1)) * scale_ret

        step_indices = torch.arange(L, device=device)
        pos_dist = torch.clamp(step_indices.unsqueeze(1) - step_indices.unsqueeze(0), min=0).float()

        extra_temporal: Dict[str, Any] = {}
        if self.model_version == "v3_1":
            theta_step = F.softplus(sub3.omega_step).view(1, num_heads, 1, 1)
            theta_time = F.softplus(sub3.omega_time).view(1, num_heads, 1, 1)
            theta_kc = F.softplus(sub3.omega_kc).view(1, num_heads, 1, 1)

            penalty = theta_step * pos_dist.unsqueeze(0).unsqueeze(0)
            pw_dt_mat = None
            pw_norm_mat = None
            if delta_t_lag is not None:
                dt_sec = torch.expm1(torch.clamp(delta_t_lag.float(), 0.0, 1.0) * _LOG1P_1E7)
                t_cum = torch.cumsum(dt_sec, dim=-1)
                pw_dt_mat = torch.clamp(t_cum.unsqueeze(-1) - t_cum.unsqueeze(-2), min=0.0)
                pw_norm = (torch.log1p(pw_dt_mat) / _LOG1P_1E7).unsqueeze(1)
                pw_norm_mat = pw_norm.squeeze(1)
                penalty = penalty + theta_time * pw_norm

            if delta_t_kc is not None:
                penalty = penalty + theta_kc * delta_t_kc.float().unsqueeze(1).unsqueeze(2)

            extra_bias = 0.0
            if kc_first_flag is not None:
                extra_bias = extra_bias + sub3.eta_first.view(1, num_heads, 1, 1) * kc_first_flag.float().unsqueeze(1).unsqueeze(2)
            if batch_flag is not None:
                extra_bias = extra_bias + sub3.eta_batch.view(1, num_heads, 1, 1) * batch_flag.float().unsqueeze(1).unsqueeze(2)

            ret_scores = scores_content - penalty + extra_bias
            extra_temporal["pw_dt_sec"] = pw_dt_mat
            extra_temporal["pw_norm"] = pw_norm_mat
        else:
            gamma_time = F.softplus(sub3.omega_time)
            gamma_kc = F.softplus(sub3.omega_kc)
            lag_term = (gamma_time * delta_t_lag).unsqueeze(1).unsqueeze(2) if delta_t_lag is not None else 0.0
            kc_term = (gamma_kc * delta_t_kc).unsqueeze(1).unsqueeze(2) if delta_t_kc is not None else 0.0
            d_mat = pos_dist.unsqueeze(0).unsqueeze(0) + lag_term + kc_term
            theta_decay = F.softplus(sub3.omega_decay).view(1, num_heads, 1, 1)
            ret_scores = scores_content - theta_decay * d_mat

        strict_causal_mask = torch.triu(torch.ones(L, L, device=device, dtype=torch.bool), diagonal=0)
        ret_scores_masked = ret_scores.masked_fill(strict_causal_mask.unsqueeze(0).unsqueeze(0), -1e9)
        ret_scores_safe = ret_scores_masked.clone()
        ret_scores_safe[:, :, 0, :] = 0.0

        attn_weights = F.softmax(ret_scores_safe.float(), dim=-1).type_as(ret_scores)
        attn_weights = attn_weights.masked_fill(strict_causal_mask.unsqueeze(0).unsqueeze(0), 0.0)
        attn_weights[:, :, 0, :] = 0.0

        h_multihead = torch.matmul(attn_weights, V)
        h_multihead = h_multihead.transpose(1, 2).contiguous().view(B, L, D)
        h_ret = sub3.norm_h(sub3.out_proj(h_multihead))

        h_seq = h_ret.clone()
        h_seq[:, 0, :] = sub3.h_init.unsqueeze(0).expand(B, D)
        alpha_ret = attn_weights.mean(dim=1)
        return h_seq, tilde_x, alpha_ret, attn_weights, extra_temporal

    def _run_student_windows_live(self, uid: int) -> Dict[int, Dict[str, Any]]:
        """
        Execute live Sub3 + Sub4 forward pass over all strided windows of one student
        using cached item properties. Cached in LRU for instant step scrubbing.
        """
        uid = int(uid)
        if uid in self._student_lru:
            self._student_lru.move_to_end(uid)
            return self._student_lru[uid]

        if uid not in self.student_step_maps:
            raise KeyError(f"Student UID {uid} not found in {self.dataset_key} test set.")

        w_indices = self.student_step_maps[uid]["windows"]
        w_t = torch.tensor(w_indices, dtype=torch.long)

        q_seq = self.strided_test["q_seq"][w_t]
        r_seq = self.strided_test["r_seq"][w_t]
        seq_mask = self.strided_test["seq_mask"][w_t]
        norm_lag = self.strided_test["norm_delta_t_lag"][w_t]
        norm_kc = self.strided_test["norm_delta_t_kc"][w_t]
        kc_first_t = self.strided_test["kc_first_flag"][w_t] if "kc_first_flag" in self.strided_test else None
        batch_flag_t = self.strided_test["batch_flag"][w_t] if "batch_flag" in self.strided_test else None

        c_C_seq = self.item_props["c_C"][q_seq]
        v_stem_seq = self.item_props["v_stem"][q_seq]
        v_sol_seq = self.item_props["v_sol"][q_seq]
        x_seq = self.item_props["x_q"][q_seq]
        x_query_seq = self.item_props["x_query"][q_seq] if "x_query" in self.item_props else None
        d_q_seq = self.item_props["d_q"][q_seq]
        mu_q_seq = self.item_props["mu_q"][q_seq]
        tilde_mu_seq = self.item_props["tilde_mu"][q_seq]

        v_post_diag = self._build_v_post_diag(w_t, q_seq, r_seq, norm_lag)

        with torch.no_grad():
            h_seq, tilde_x_seq, alpha_ret, alpha_heads, extra_temp = self._forward_sub3_with_heads(
                x_seq=x_seq,
                c_C_seq=c_C_seq,
                mu_q_seq=mu_q_seq,
                d_q_seq=d_q_seq,
                r_seq=r_seq,
                delta_t_lag=norm_lag,
                delta_t_kc=norm_kc,
                v_post_diag=v_post_diag,
                x_query_seq=x_query_seq,
                kc_first_flag=kc_first_t,
                batch_flag=batch_flag_t,
            )
            logits, probs, theta, a_disc = self.sub4(
                h_t=h_seq,
                c_C_t=c_C_seq,
                d_q_t=d_q_seq,
                v_stem_t=v_stem_seq,
                v_sol_t=v_sol_seq,
                tilde_mu_t=tilde_mu_seq,
                tilde_x_t=tilde_x_seq,
                q_ids_seq=q_seq,
            )

        pw_dt = extra_temp.get("pw_dt_sec")
        pw_norm = extra_temp.get("pw_norm")

        out_by_window: Dict[int, Dict[str, Any]] = {}
        for idx, wi in enumerate(w_indices):
            out_by_window[wi] = {
                "probs": probs[idx].cpu().numpy(),
                "theta": theta[idx].cpu().numpy(),
                "tilde_mu": tilde_mu_seq[idx].cpu().numpy(),
                "mu_q": mu_q_seq[idx].cpu().numpy(),
                "a_disc": a_disc[idx].cpu().numpy(),
                "alpha_ret": alpha_ret[idx].cpu().numpy(),
                "alpha_heads": alpha_heads[idx].cpu().numpy(),
                "pw_dt_sec": pw_dt[idx].cpu().numpy() if pw_dt is not None else None,
                "pw_norm": pw_norm[idx].cpu().numpy() if pw_norm is not None else None,
                "seq_mask": seq_mask[idx].cpu().numpy(),
            }

        self._student_lru[uid] = out_by_window
        if len(self._student_lru) > self._student_lru_cap:
            self._student_lru.popitem(last=False)
        return out_by_window

    def build_student_index_fold0(self, save: bool = True) -> Dict[str, Any]:
        """
        Compute Fold-0 overall/stratified overview benchmarks, 2PL-IRT validation metrics,
        and per-student performance + diagnostic counts for curated case exploration.
        """
        t0 = time.perf_counter()
        print(f"[{self.dataset_key.upper()} | {self.model_key}] Building Fold-0 student & overview index...", flush=True)

        targets = self.eval_targets
        q_ids = self.eval_q_ids
        mod_masks = self.qstore.modality_masks
        delta_vis_all = self.item_props["delta_mu_vis"].numpy()
        tilde_mu_all = self.item_props["tilde_mu"].numpy()
        mu_q_all = self.item_props["mu_q"].numpy()
        a_q_all = self.item_props["a_q"].numpy()
        bar_lambda_all = self.item_props["bar_lambda_q"].numpy().reshape(-1)
        n_q_train_all = self.qstore.n_q_fold0
        kc_counts_all = self.qstore.question_kc_mask.sum(axis=1)

        has_stem_img = mod_masks[q_ids, 0] > 0.5
        has_sol_img = mod_masks[q_ids, 2] > 0.5
        q_delta_vis = delta_vis_all[q_ids]
        vis_scaffold = has_stem_img & (q_delta_vis < -0.05)
        vis_overload = has_stem_img & (q_delta_vis > 0.05)
        n_q_eval = n_q_train_all[q_ids]
        multi_kc = kc_counts_all[q_ids] >= 2

        prev_r_flat = self.shared.prev_r_flat
        g_step_flat = self.shared.g_step_flat
        is_dom_misc_flat = self.shared.is_dom_misc_flat
        is_overconf_flat = self.shared.is_overconf_flat
        lag_days_flat = self.shared.lag_days_flat

        strata_masks: Dict[str, Tuple[str, np.ndarray]] = {
            "overall": ("Overall Test Set", np.ones(self.n_eval, dtype=bool)),
            "q_stem_image": ("Stem Image Present (m_img^q = 1)", has_stem_img),
            "q_text_only": ("Stem Text Only (m_img^q = 0)", ~has_stem_img),
            "vis_scaffold": ("Visual Scaffold (Δμ_vis < -0.05)", vis_scaffold),
            "vis_overload": ("Visual Overload (Δμ_vis > +0.05)", vis_overload),
            "after_error": ("Remedial After Error (r_{t-1} = 0)", prev_r_flat == 0),
            "after_correct": ("After Correct (r_{t-1} = 1)", prev_r_flat == 1),
            "cold_start": ("Cold-Start / Rare (N_q ≤ 10)", n_q_eval <= 10),
            "medium_freq": ("Medium Freq (11 ≤ N_q ≤ 100)", (n_q_eval > 10) & (n_q_eval <= 100)),
            "frequent": ("Frequent Items (N_q > 100)", n_q_eval > 100),
            "multi_kc": ("Multi-Concept (|C_q| ≥ 2)", multi_kc),
            "long_gap_1d": ("Long Forgetting Gap (Δt ≥ 1 day)", lag_days_flat >= 1.0),
            "long_gap_7d": ("Long Forgetting Gap (Δt ≥ 7 days)", lag_days_flat >= 7.0),
            "long_seq": ("Long Trajectory (Step ≥ 200)", g_step_flat >= 200),
        }
        if self.dataset_key == "xes3g5m":
            strata_masks["q_sol_image"] = ("Solution Image Present (m_img^s = 1)", has_sol_img)

        eval_models = [self.model_key] + list(BASELINE_MODELS)
        strata_table = []
        for s_key, (s_label, s_mask) in strata_masks.items():
            cnt = int(s_mask.sum())
            if cnt == 0:
                continue
            row = {"key": s_key, "label": s_label, "count": cnt, "models": {}}
            for m_name in eval_models:
                row["models"][m_name] = _safe_binary_metrics(self.preds_by_model[m_name][s_mask], targets[s_mask])
            strata_table.append(row)

        # Psychometric validation against empirical test error rate AND offline Fold-0 2PL-IRT
        q_counts = np.bincount(q_ids, minlength=self.cfg.num_questions)
        q_errs = np.bincount(q_ids[targets == 0], minlength=self.cfg.num_questions)
        active_qs = np.where(q_counts >= 5)[0]
        emp_err_rates = q_errs[active_qs] / q_counts[active_qs]
        pearson_r, _ = stats.pearsonr(mu_q_all[active_qs], emp_err_rates)
        spearman_rho, _ = stats.spearmanr(tilde_mu_all[active_qs], emp_err_rates)

        psychometrics_meta: Dict[str, Any] = {
            "model_key": self.model_key,
            "model_version": self.model_version,
            "active_items_count": int(len(active_qs)),
            "pearson_r_mu_q": float(pearson_r),
            "spearman_rho_tilde_mu": float(spearman_rho),
            "theta_decay_heads": self.theta_decay_heads,
            "mean_theta_decay": float(np.mean(self.theta_decay_heads)),
            "gamma_time": self.gamma_time,
            "gamma_kc": self.gamma_kc,
            "a_q_mean": float(np.mean(a_q_all)),
            "a_q_cv": float(np.std(a_q_all) / max(float(np.mean(a_q_all)), 1e-8)),
            "decision_faithfulness_pct": 100.0,
            "query_decoupled": bool(self.query_decoupled),
        }

        if self.model_version == "v3_1":
            psychometrics_meta["theta_step_heads"] = self.theta_step_heads
            psychometrics_meta["theta_time_heads"] = self.theta_time_heads
            psychometrics_meta["theta_kc_heads"] = self.theta_kc_heads
            psychometrics_meta["eta_first_heads"] = self.eta_first_heads
            psychometrics_meta["eta_batch_heads"] = self.eta_batch_heads
            if "epsilon_q" in self.item_props:
                eps_np = self.item_props["epsilon_q"].numpy()
                seen_np = self.seen_item_mask.numpy()
                psychometrics_meta["epsilon_q_seen_abs_max"] = (
                    float(np.max(np.abs(eps_np[seen_np]))) if np.any(seen_np) else 0.0
                )
                psychometrics_meta["epsilon_q_unseen_abs_max"] = (
                    float(np.max(np.abs(eps_np[~seen_np]))) if np.any(~seen_np) else 0.0
                )

        if self.shared.b_q_irt is not None and self.shared.a_q_irt is not None:
            b_irt = self.shared.b_q_irt
            a_irt = self.shared.a_q_irt
            warm_m = n_q_train_all >= 30
            rare_m = (n_q_train_all > 0) & (n_q_train_all <= 10)
            ge50_m = n_q_train_all >= 50
            if np.sum(warm_m) >= 5:
                psychometrics_meta["spearman_rho_b_irt_warm"] = float(
                    stats.spearmanr(tilde_mu_all[warm_m], b_irt[warm_m]).statistic
                )
                psychometrics_meta["pearson_r_b_irt_warm"] = float(
                    stats.pearsonr(tilde_mu_all[warm_m], b_irt[warm_m]).statistic
                )
            if np.sum(rare_m) >= 5:
                psychometrics_meta["spearman_rho_b_irt_rare"] = float(
                    stats.spearmanr(tilde_mu_all[rare_m], b_irt[rare_m]).statistic
                )
            if np.sum(ge50_m) >= 5:
                psychometrics_meta["spearman_rho_a_irt"] = float(
                    stats.spearmanr(a_q_all[ge50_m], a_irt[ge50_m]).statistic
                )

        if self.dataset_key == "eedi":
            vis_m = mod_masks[:, 0] > 0.5
            s_ctx = self.bank_static_ctx.numpy()
            geom = bar_lambda_all[vis_m & (s_ctx[:, 2] > 0.5)]
            alg = bar_lambda_all[vis_m & (s_ctx[:, 3] > 0.5)]
            if len(geom) >= 5 and len(alg) >= 5:
                # Vectorized Cliff's delta between Geometry and Algebra visual gates
                diffs = np.sign(geom[:, None] - alg[None, :])
                psychometrics_meta["gate_geom_vs_algebra_cliffs_delta"] = float(np.mean(diffs))
                psychometrics_meta["gate_geom_mean"] = float(np.mean(geom))
                psychometrics_meta["gate_alg_mean"] = float(np.mean(alg))

        # Per-student Fold-0 summary rows
        acd_p = self.preds_by_model[self.model_key]
        dkt_p = self.preds_by_model["dkt"]
        dkv_p = self.preds_by_model["dkvmn"]
        sak_p = self.preds_by_model["sakt"]

        acd_ok_all = (acd_p >= 0.5).astype(np.int64) == targets
        dkt_ok_all = (dkt_p >= 0.5).astype(np.int64) == targets
        dkv_ok_all = (dkv_p >= 0.5).astype(np.int64) == targets
        sak_ok_all = (sak_p >= 0.5).astype(np.int64) == targets
        acd_only_win_all = acd_ok_all & (~dkt_ok_all) & (~dkv_ok_all) & (~sak_ok_all)
        acd_only_loss_all = (~acd_ok_all) & dkt_ok_all & dkv_ok_all & sak_ok_all

        student_rows: List[Dict[str, Any]] = []
        for uid, s_info in self.student_step_maps.items():
            flat_indices = [
                flat_i
                for g_step, (_, _, flat_i) in sorted(s_info["steps"].items())
                if flat_i >= 0
            ]
            if not flat_indices:
                continue
            f_arr = np.asarray(flat_indices, dtype=np.int64)
            y_u = targets[f_arr]
            q_u = q_ids[f_arr]
            has_both = len(np.unique(y_u)) > 1

            aucs: Dict[str, Optional[float]] = {}
            accs: Dict[str, float] = {}
            briers: Dict[str, float] = {}
            for m_name in eval_models:
                pm = self.preds_by_model[m_name][f_arr]
                aucs[m_name] = float(roc_auc_score(y_u, pm)) if has_both else None
                accs[m_name] = float(np.mean((pm >= 0.5).astype(np.int64) == y_u))
                briers[m_name] = float(np.mean((pm - y_u) ** 2))

            # Maintain legacy "acd_mmkt_v3" alias inside student summary only if self.model_key == "acd_mmkt_v3"
            best_base_auc = max(
                [aucs[m] for m in BASELINE_MODELS if aucs[m] is not None],
                default=None,
            )
            acd_auc_val = aucs[self.model_key]
            auc_gain_dkt = (
                (acd_auc_val - aucs["dkt"])
                if (acd_auc_val is not None and aucs["dkt"] is not None)
                else None
            )
            auc_gain_best = (
                (acd_auc_val - best_base_auc)
                if (acd_auc_val is not None and best_base_auc is not None)
                else None
            )

            win_mask_u = acd_only_win_all[f_arr]
            loss_mask_u = acd_only_loss_all[f_arr]
            vis_u = has_stem_img[f_arr]
            scaf_u = vis_scaffold[f_arr]
            over_u = vis_overload[f_arr]
            cold_u = n_q_eval[f_arr] <= 10
            long_gap_u = lag_days_flat[f_arr] >= 1.0
            rem_win_u = (prev_r_flat[f_arr] == 0) & acd_ok_all[f_arr] & (~dkt_ok_all[f_arr])

            split_label = self.qstore.get_student_split(uid) if self.dataset_key == "eedi" else "test"
            student_rows.append({
                "uid": int(uid),
                "split": split_label,
                "seq_len": int(s_info["total_steps"]),
                "num_eval": int(len(f_arr)),
                "correct_rate": float(y_u.mean()),
                "auc": aucs,
                "acc": accs,
                "brier": briers,
                "auc_gain_vs_dkt": auc_gain_dkt,
                "auc_gain_vs_best_baseline": auc_gain_best,
                "acd_only_wins": int(win_mask_u.sum()),
                "acd_only_losses": int(loss_mask_u.sum()),
                "acd_wins_visual": int((win_mask_u & vis_u).sum()),
                "num_visual_items": int(vis_u.sum()),
                "num_scaffold_items": int(scaf_u.sum()),
                "num_overload_items": int(over_u.sum()),
                "num_cold_start_items": int(cold_u.sum()),
                "num_long_gap_1d": int(long_gap_u.sum()),
                "num_remedial_wins": int(rem_win_u.sum()),
                "num_misconception_steps": int(is_dom_misc_flat[f_arr].sum()),
                "num_overconfident_errors": int(is_overconf_flat[f_arr].sum()),
                "unique_questions": int(len(np.unique(q_u))),
            })

        student_rows.sort(
            key=lambda r: (r["acd_only_wins"], r["auc_gain_vs_dkt"] or -1.0),
            reverse=True,
        )

        overview = {
            "dataset": self.dataset_key,
            "display_name": self.cfg.display_name,
            "model_key": self.model_key,
            "model_display_name": self.spec.display_name,
            "model_version": self.model_version,
            "val_fold": 0,
            "num_test_students": len(student_rows),
            "num_eval_interactions": int(self.n_eval),
            "num_questions": int(self.cfg.num_questions),
            "num_kcs": int(self.cfg.num_kcs),
            "global_models": strata_table[0]["models"],
            "stratified_table": strata_table,
            "psychometrics": psychometrics_meta,
        }
        payload = {"overview": overview, "students": student_rows}

        if save:
            self.student_index_path.parent.mkdir(parents=True, exist_ok=True)
            tmp_idx = self.student_index_path.with_suffix(".tmp.json")
            with open(tmp_idx, "w", encoding="utf-8") as f:
                json.dump(payload, f, ensure_ascii=False)
            tmp_idx.replace(self.student_index_path)
            print(
                f"[{self.dataset_key.upper()} | {self.model_key}] Saved student index ({len(student_rows)} students) "
                f"in {time.perf_counter() - t0:.2f}s.",
                flush=True,
            )
        return payload

    def get_overview_with_peers(
        self,
        peer_engines: Optional[Dict[str, "DatasetInferenceEngine"]] = None,
    ) -> Dict[str, Any]:
        """
        Return dataset overview enriched with live metrics from any loaded peer ACD
        models (so Overview Modal compares v3, v3.1, and pyKT baselines side-by-side).
        """
        ov = json.loads(json.dumps(self.dataset_overview))
        # Ensure backward-compatible psychometrics fields even on legacy cached index files
        psy = ov.setdefault("psychometrics", {})
        psy.setdefault("model_key", self.model_key)
        psy.setdefault("model_version", self.model_version)
        psy.setdefault("query_decoupled", bool(self.query_decoupled))
        if self.shared.b_q_irt is not None and "spearman_rho_b_irt_warm" not in psy:
            n_q_train_all = self.qstore.n_q_fold0
            tilde_mu_all = self.item_props["tilde_mu"].numpy()
            a_q_all = self.item_props["a_q"].numpy()
            b_irt = self.shared.b_q_irt
            a_irt = self.shared.a_q_irt
            warm_m = n_q_train_all >= 30
            rare_m = (n_q_train_all > 0) & (n_q_train_all <= 10)
            ge50_m = n_q_train_all >= 50
            if np.sum(warm_m) >= 5:
                psy["spearman_rho_b_irt_warm"] = float(stats.spearmanr(tilde_mu_all[warm_m], b_irt[warm_m]).statistic)
                psy["pearson_r_b_irt_warm"] = float(stats.pearsonr(tilde_mu_all[warm_m], b_irt[warm_m]).statistic)
            if np.sum(rare_m) >= 5:
                psy["spearman_rho_b_irt_rare"] = float(stats.spearmanr(tilde_mu_all[rare_m], b_irt[rare_m]).statistic)
            if np.sum(ge50_m) >= 5:
                psy["spearman_rho_a_irt"] = float(stats.spearmanr(a_q_all[ge50_m], a_irt[ge50_m]).statistic)
            psy["a_q_cv"] = float(np.std(a_q_all) / max(float(np.mean(a_q_all)), 1e-8))

        if not peer_engines:
            return ov

        for p_key, p_eng in peer_engines.items():
            if p_key == self.model_key:
                continue
            p_ov = p_eng.dataset_overview
            for m_k, m_val in p_ov.get("global_models", {}).items():
                if m_k not in ov["global_models"]:
                    ov["global_models"][m_k] = m_val
            p_strata_by_key = {row["key"]: row for row in p_ov.get("stratified_table", [])}
            for row in ov.get("stratified_table", []):
                p_row = p_strata_by_key.get(row["key"])
                if p_row and p_key in p_row.get("models", {}):
                    row["models"][p_key] = p_row["models"][p_key]
        return ov

    def query_students(
        self,
        preset: str = "all",
        split: str = "all",
        search: str = "",
        sort_by: str = "acd_only_wins",
        limit: int = 40,
        offset: int = 0,
        peer_engines: Optional[Dict[str, "DatasetInferenceEngine"]] = None,
    ) -> Dict[str, Any]:
        """Filter, search (by UID or Q_id), and paginate Fold-0 test students."""
        rows = self.student_summaries
        split_low = split.strip().lower()
        if split_low != "all" and self.dataset_key == "eedi":
            rows = [r for r in rows if r["split"] == split_low]

        # Precompute v3 vs v3.1 step win counts per student if peer engine is available
        v3_eng = (peer_engines or {}).get("acd_mmkt_v3")
        v31_eng = (
            (peer_engines or {}).get("acd_mmkt_v3_1_pairwise_gcn")
            or (peer_engines or {}).get("acd_mmkt_v3_1_standard")
        )

        p = preset.strip().lower()
        if p == "acd_beats_all":
            rows = [r for r in rows if r["acd_only_wins"] >= 1 and (r["auc_gain_vs_dkt"] or 0.0) > 0.0]
        elif p == "v3_1_beats_v3":
            if v3_eng is not None and v31_eng is not None:
                p_v3 = v3_eng.preds_by_model[v3_eng.model_key]
                p_v31 = v31_eng.preds_by_model[v31_eng.model_key]
                t_arr = self.eval_targets
                beat_mask = ((p_v31 >= 0.5).astype(np.int64) == t_arr) & ((p_v3 >= 0.5).astype(np.int64) != t_arr)
                filtered = []
                for r in rows:
                    s_info = self.student_step_maps[r["uid"]]
                    f_idx = [fi for _, (_, _, fi) in sorted(s_info["steps"].items()) if fi >= 0]
                    if f_idx and int(beat_mask[f_idx].sum()) >= 1:
                        filtered.append(r)
                rows = filtered
            else:
                rows = [r for r in rows if r["acd_only_wins"] >= 1]
        elif p == "visual_rich":
            rows = [
                r for r in rows
                if r["num_visual_items"] >= 5 and (r["num_scaffold_items"] + r["num_overload_items"]) >= 2
            ]
        elif p == "remedial":
            rows = [r for r in rows if r["num_remedial_wins"] >= 2]
        elif p == "cold_start":
            rows = [r for r in rows if r["num_cold_start_items"] >= 1]
        elif p == "long_gap":
            rows = [r for r in rows if r.get("num_long_gap_1d", 0) >= 1]
        elif p == "misconceptions":
            rows = [r for r in rows if r["num_misconception_steps"] >= 3 or r["num_overconfident_errors"] >= 1]
        elif p == "long_seq":
            rows = [r for r in rows if r["seq_len"] >= 200]

        q_match_steps: Dict[int, List[int]] = {}
        q_str = search.strip()
        if q_str:
            upper = q_str.upper()
            if upper.startswith("Q_") or upper.startswith("Q"):
                num_part = upper.lstrip("Q_")
                if num_part.isdigit():
                    target_q = int(num_part)
                    occ = self.q_to_occurrences.get(target_q, [])
                    for u_id, g_step in occ:
                        q_match_steps.setdefault(u_id, []).append(g_step)
                    rows = [r for r in rows if r["uid"] in q_match_steps]
                else:
                    rows = []
            elif q_str.isdigit():
                num = int(q_str)
                uid_matches = [r for r in rows if q_str in str(r["uid"])]
                if uid_matches:
                    rows = uid_matches
                elif num in self.q_to_occurrences:
                    for u_id, g_step in self.q_to_occurrences[num]:
                        q_match_steps.setdefault(u_id, []).append(g_step)
                    rows = [r for r in rows if r["uid"] in q_match_steps]
                else:
                    rows = []
            else:
                rows = [r for r in rows if q_str.lower() in str(r["uid"]).lower()]

        if sort_by == "auc_gain":
            rows = sorted(rows, key=lambda r: r["auc_gain_vs_dkt"] if r["auc_gain_vs_dkt"] is not None else -9.0, reverse=True)
        elif sort_by == "acd_wins_visual":
            rows = sorted(rows, key=lambda r: (r["acd_wins_visual"], r["acd_only_wins"]), reverse=True)
        elif sort_by == "seq_len":
            rows = sorted(rows, key=lambda r: r["seq_len"], reverse=True)
        elif sort_by == "uid":
            rows = sorted(rows, key=lambda r: r["uid"])
        else:
            rows = sorted(
                rows,
                key=lambda r: (r["acd_only_wins"], r["auc_gain_vs_dkt"] if r["auc_gain_vs_dkt"] is not None else -9.0),
                reverse=True,
            )

        total = len(rows)
        sliced = rows[offset : offset + limit]
        items = []
        for r in sliced:
            item = dict(r)
            if r["uid"] in q_match_steps:
                item["matched_steps"] = sorted(q_match_steps[r["uid"]])[:10]
            items.append(item)
        return {"total": total, "offset": offset, "limit": limit, "items": items}

    def get_student_trajectory(
        self,
        uid: int,
        peer_engines: Optional[Dict[str, "DatasetInferenceEngine"]] = None,
    ) -> Dict[str, Any]:
        """
        Return the complete aligned interaction trajectory (steps 0..T-1) for one student,
        combining active ACD model psychometric trajectories with loaded peer ACD models
        and Fold-0 pyKT baselines.
        """
        uid = int(uid)
        s_map = self.student_step_maps[uid]
        win_outputs = self._run_student_windows_live(uid)

        total_T = s_map["total_steps"]
        q_seq = self.strided_test["q_seq"]
        r_seq = self.strided_test["r_seq"]
        dt_lag = self.strided_test["delta_t_lag"]
        dt_kc = self.strided_test["delta_t_kc"]
        ctx_starts = self.strided_test["context_start"]
        ans_val_seq = self.strided_test.get("ans_val_seq")
        post_diag_seq = self.strided_test["post_diag_vec"][0] if "post_diag_vec" in self.strided_test else None

        delta_vis_all = self.item_props["delta_mu_vis"].numpy()
        bar_lambda_all = self.item_props["bar_lambda_q"].numpy().reshape(-1)
        eps_all = self.item_props["epsilon_q"].numpy() if "epsilon_q" in self.item_props else None
        mod_masks = self.qstore.modality_masks
        leaf_kcs_all = self.qstore.question_leaf_kcs
        leaf_mask_all = self.qstore.question_kc_mask
        n_q_all = self.qstore.n_q_fold0

        peers = peer_engines or {}
        steps_out: List[Dict[str, Any]] = []
        max_pred_diff = 0.0
        window_boundaries: List[int] = []
        seen_ctx = set()

        for g_step in range(total_T):
            wi, loc, flat_i = s_map["steps"][g_step]
            cs = int(ctx_starts[wi].item())
            if cs > 0 and cs not in seen_ctx:
                seen_ctx.add(cs)
                window_boundaries.append(cs)

            qid = int(q_seq[wi, loc].item())
            r_t = int(r_seq[wi, loc].item())
            wo = win_outputs[wi]

            acd_live = float(wo["probs"][loc])
            theta_t = float(wo["theta"][loc])
            tilde_mu_t = float(wo["tilde_mu"][loc])
            mu_q_t = float(wo["mu_q"][loc])
            a_t = float(wo["a_disc"][loc])

            if flat_i >= 0:
                acd_saved = float(self.preds_by_model[self.model_key][flat_i])
                max_pred_diff = max(max_pred_diff, abs(acd_live - acd_saved))
                preds: Dict[str, Optional[float]] = {
                    self.model_key: acd_saved,
                    "dkt": float(self.preds_by_model["dkt"][flat_i]),
                    "dkvmn": float(self.preds_by_model["dkvmn"][flat_i]),
                    "sakt": float(self.preds_by_model["sakt"][flat_i]),
                }
                for p_key, p_eng in peers.items():
                    if p_key != self.model_key:
                        preds[p_key] = float(p_eng.preds_by_model[p_key][flat_i])
                evaluated = True
            else:
                preds = {self.model_key: acd_live, "dkt": None, "dkvmn": None, "sakt": None}
                for p_key in peers:
                    if p_key != self.model_key:
                        preds[p_key] = None
                evaluated = False

            has_stem_img = bool(mod_masks[qid, 0] > 0.5)
            has_sol_img = bool(mod_masks[qid, 2] > 0.5)
            d_vis = float(delta_vis_all[qid]) if has_stem_img else 0.0
            kcs = [int(k) for v, k in zip(leaf_mask_all[qid], leaf_kcs_all[qid]) if bool(v)]

            if evaluated:
                active_p = preds[self.model_key]
                acd_ok = (active_p >= 0.5) == (r_t == 1)
                base_oks = [(preds[m] >= 0.5) == (r_t == 1) for m in BASELINE_MODELS]
                acd_beats_all = acd_ok and not any(base_oks)
                all_wrong = not acd_ok and not any(base_oks)
                acd_only_wrong = (not acd_ok) and all(base_oks)

                v3_p = preds.get("acd_mmkt_v3")
                v31_p = preds.get("acd_mmkt_v3_1_pairwise_gcn") or preds.get("acd_mmkt_v3_1_standard")
                v3_1_beats_v3 = (
                    v3_p is not None
                    and v31_p is not None
                    and ((v31_p >= 0.5) == (r_t == 1))
                    and ((v3_p >= 0.5) != (r_t == 1))
                )
            else:
                acd_ok = None
                acd_beats_all = False
                all_wrong = False
                acd_only_wrong = False
                v3_1_beats_v3 = False

            norm_lag_val = float(self.strided_test["norm_delta_t_lag"][wi, loc].item())
            lag_days_val = float(np.expm1(max(0.0, min(1.0, norm_lag_val)) * _LOG1P_1E7) / 86400.0)

            step_rec: Dict[str, Any] = {
                "step": g_step,
                "window_idx": wi,
                "local_step": loc,
                "context_start": cs,
                "evaluated": evaluated,
                "q_id": qid,
                "r": r_t,
                "preds": preds,
                "acd_correct": acd_ok,
                "acd_beats_all": acd_beats_all,
                "v3_1_beats_v3": v3_1_beats_v3,
                "acd_only_wrong": acd_only_wrong,
                "all_wrong": all_wrong,
                "theta": theta_t,
                "tilde_mu": tilde_mu_t,
                "mu_q": mu_q_t,
                "a_disc": a_t,
                "epsilon_q": float(eps_all[qid]) if eps_all is not None else None,
                "delta_gap": theta_t - tilde_mu_t,
                "has_stem_image": has_stem_img,
                "has_sol_image": has_sol_img,
                "delta_mu_vis": d_vis,
                "bar_lambda_q": float(bar_lambda_all[qid]) if has_stem_img else 0.0,
                "leaf_kcs": kcs,
                "n_q_train": int(n_q_all[qid]),
                "delta_t_lag": float(dt_lag[wi, loc].item()),
                "delta_t_kc": float(dt_kc[wi, loc].item()),
                "lag_days": lag_days_val,
            }

            if self.dataset_key == "eedi" and post_diag_seq is not None:
                pdv = post_diag_seq[wi, loc].numpy()
                chosen_idx = int(ans_val_seq[wi, loc].item()) if ans_val_seq is not None else int(np.argmax(pdv[:4]))
                step_rec["post_diag"] = {
                    "chosen_idx": chosen_idx,
                    "chosen_letter": OPTION_LETTERS[chosen_idx] if 0 <= chosen_idx < 4 else "?",
                    "is_dom_misconception": bool(pdv[4] > 0.5),
                    "has_conf": bool(pdv[5] > 0.5),
                    "conf_pct": round(float(pdv[6]) * 100.0, 1) if pdv[5] > 0.5 else None,
                    "is_overconfident_error": bool(pdv[7] > 0.5),
                }

            steps_out.append(step_rec)

        summary = dict(self.student_summary_by_uid[uid])
        summary["live_prediction_max_abs_diff"] = float(max_pred_diff)
        # Merge peer student summary KPIs if loaded
        for p_key, p_eng in peers.items():
            if p_key != self.model_key and uid in p_eng.student_summary_by_uid:
                ps = p_eng.student_summary_by_uid[uid]
                for metric_map_name in ("auc", "acc", "brier"):
                    if p_key in ps.get(metric_map_name, {}):
                        summary.setdefault(metric_map_name, {})[p_key] = ps[metric_map_name][p_key]

        return {
            "dataset": self.dataset_key,
            "model_key": self.model_key,
            "model_version": self.model_version,
            "model_display_name": self.spec.display_name,
            "uid": uid,
            "summary": summary,
            "total_steps": total_T,
            "window_boundaries": sorted(window_boundaries),
            "steps": steps_out,
        }

    def _extract_single_item_cross_details(
        self,
        target_q_id: int,
        force_zero_visual: bool = False,
    ) -> Dict[str, Any]:
        """
        Run Subsystem 1 & 2 for a single target question slicing ONLY 1 row from the
        mmap static_item_bank so A_cross_q ([L_q, 49]) is extracted in < 1 ms with near-zero RAM.
        """
        q_idx = torch.tensor([target_q_id], dtype=torch.long)
        leaf_kcs = torch.from_numpy(self.qstore.question_leaf_kcs[target_q_id : target_q_id + 1]).long()
        leaf_kc_mask = torch.from_numpy(self.qstore.question_kc_mask[target_q_id : target_q_id + 1]).bool()
        mod_masks = self.bank_modality_masks[q_idx].clone()
        if force_zero_visual:
            mod_masks[:, 0] = 0.0
        M_patch_q = self.bank_M_patch_q[q_idx]
        static_ctx = self.bank_static_ctx[q_idx]
        prior = self.mu_concept_prior[q_idx]

        E_txt_q = self._mmap_bank["acd_E_txt_q"][target_q_id : target_q_id + 1].float()
        mask_txt_q = self._mmap_bank["acd_mask_txt_q"][target_q_id : target_q_id + 1].bool()
        E_img_q = self._mmap_bank["acd_E_img_q"][target_q_id : target_q_id + 1].float()
        E_txt_s = self._mmap_bank["acd_E_txt_s"][target_q_id : target_q_id + 1].float()
        mask_txt_s = self._mmap_bank["acd_mask_txt_s"][target_q_id : target_q_id + 1].bool()
        E_img_s = (
            self._mmap_bank["acd_E_img_s"][target_q_id : target_q_id + 1].float()
            if "acd_E_img_s" in self._mmap_bank
            else None
        )

        with torch.no_grad():
            c_C = self.sub2.concept_encoder(
                all_kc_emb=self.all_kc_emb,
                leaf_kcs=leaf_kcs,
                leaf_kc_mask=leaf_kc_mask,
            )
            sub1_out = self.sub1(
                E_txt_q=E_txt_q,
                mask_txt_q=mask_txt_q,
                E_img_q=E_img_q,
                M_patch_q=M_patch_q,
                E_txt_s=E_txt_s,
                mask_txt_s=mask_txt_s,
                E_img_s=E_img_s,
                modality_masks=mod_masks,
                c_C=c_C,
                c_ctx=static_ctx,
                return_cross_weights=True,
            )

            # Compute scalar solution visual gate bar_gate_s when solution images are present
            bar_gate_s = 0.0
            if (
                self.sub1.use_multimodal
                and self.sub1.use_solution
                and self.sub1.use_visual
                and self.sub1.gate_sol_img is not None
                and E_img_s is not None
                and float(mod_masks[0, 2].item()) > 0.5
            ):
                H_txt_s = self.sub1.dropout(self.sub1.norm_txt(self.sub1.proj_txt(E_txt_s.float())))
                sol_q = self.sub1.q_pool_txt_sol if self.sub1.q_pool_txt_sol is not None else self.sub1.q_pool_txt
                u_txt_s, _ = self.sub1._pool_text(H_txt_s, mask_txt_s, sol_q)
                raw_img_s = E_img_s.mean(dim=1) if E_img_s.dim() == 3 else E_img_s
                v_img_s = self.sub1.norm_img_sol(self.sub1.proj_img_sol(raw_img_s.float()))
                gate_s_vec = torch.sigmoid(self.sub1.gate_sol_img(torch.cat([u_txt_s, v_img_s], dim=-1)))
                bar_gate_s = float(gate_s_vec.mean().item())

            if self.model_version == "v3_1":
                sub2_out = self.sub2(
                    v_stem=sub1_out["v_stem"],
                    v_sol=sub1_out["v_sol"],
                    u_txt_q=sub1_out["u_txt_q"],
                    u_cross_q=sub1_out["u_cross_q"],
                    bar_lambda_q=sub1_out["bar_lambda_q"],
                    m_img_q=mod_masks[:, 0:1],
                    c_C=c_C,
                    mu_concept_prior=prior,
                    q_ids=q_idx,
                    seen_item_mask=self.seen_item_mask,
                )
            else:
                sub2_out = self.sub2(
                    v_stem=sub1_out["v_stem"],
                    v_sol=sub1_out["v_sol"],
                    u_txt_q=sub1_out["u_txt_q"],
                    u_cross_q=sub1_out["u_cross_q"],
                    bar_lambda_q=sub1_out["bar_lambda_q"],
                    m_img_q=mod_masks[:, 0:1],
                    c_C=c_C,
                    mu_concept_prior=prior,
                )

            if not self.sub4.use_multimodal:
                disc_in = c_C
            elif self.sub4.use_solution:
                disc_in = torch.cat([c_C, sub1_out["v_stem"], sub1_out["v_sol"]], dim=-1)
            else:
                disc_in = torch.cat([c_C, sub1_out["v_stem"]], dim=-1)
            raw_a = self.sub4.fc_a(disc_in).squeeze(-1).float() if self.sub4.use_deep_irt else torch.ones_like(sub2_out["tilde_mu"])
            a_q = float((F.softplus(raw_a) + self.sub4.delta_a)[0].item()) if self.sub4.use_deep_irt else 1.0

        return {
            "mask_txt_q": mask_txt_q[0].cpu().numpy(),
            "mask_txt_s": mask_txt_s[0].cpu().numpy(),
            "beta_txt_q": sub1_out["beta_txt_q"][0].cpu().numpy(),
            "beta_txt_s": sub1_out["beta_txt_s"][0].cpu().numpy(),
            "A_cross_q": sub1_out["A_cross_q"][0].cpu().numpy() if sub1_out["A_cross_q"] is not None else None,
            "lambda_q": sub1_out["lambda_q"][0].cpu().numpy(),
            "bar_lambda_q": float(sub1_out["bar_lambda_q"][0, 0].item()),
            "bar_gate_s": bar_gate_s,
            "c_C": c_C[0].cpu(),
            "v_stem": sub1_out["v_stem"][0].cpu(),
            "v_sol": sub1_out["v_sol"][0].cpu(),
            "d_q": sub2_out["d_q"][0].cpu(),
            "x_q": sub2_out["x_q"][0].cpu(),
            "x_query": sub2_out["x_query"][0].cpu() if "x_query" in sub2_out else None,
            "mu_concept": float(sub2_out["mu_concept"][0].item()),
            "delta_mu_txt": float(sub2_out["delta_mu_txt"][0].item()),
            "delta_mu_vis": float(sub2_out["delta_mu_vis"][0].item()),
            "delta_mu_stem": float(sub2_out["delta_mu_stem"][0].item()),
            "delta_mu_sol": float(sub2_out["delta_mu_sol"][0].item()),
            "epsilon_q": float(sub2_out["epsilon_q"][0].item()) if "epsilon_q" in sub2_out else None,
            "tilde_mu": float(sub2_out["tilde_mu"][0].item()),
            "mu_q": float(sub2_out["mu_q"][0].item()),
            "a_q": a_q,
        }

    def get_step_evidence(
        self,
        uid: int,
        global_step: int,
        kc_translations: Optional[Dict[str, str]] = None,
        q_trans: Optional[Dict[str, Any]] = None,
        peer_engines: Optional[Dict[str, "DatasetInferenceEngine"]] = None,
        translator: Optional[Any] = None,
    ) -> Dict[str, Any]:
        """
        Extract complete 4-Tier Quantitative Evidence E_t, question/solution/KC details,
        merged Chinese token glosses, peer model snapshot, and baseline contrast notes.
        """
        uid = int(uid)
        global_step = int(global_step)
        s_map = self.student_step_maps[uid]
        if global_step not in s_map["steps"]:
            raise IndexError(f"Step {global_step} out of range for student {uid} (0..{s_map['total_steps'] - 1})")

        wi, loc, flat_i = s_map["steps"][global_step]
        ctx_start = int(self.strided_test["context_start"][wi].item())
        win_out = self._run_student_windows_live(uid)[wi]

        q_seq = self.strided_test["q_seq"][wi]
        r_seq = self.strided_test["r_seq"][wi]
        norm_lag = self.strided_test["norm_delta_t_lag"][wi]
        norm_kc = self.strided_test["norm_delta_t_kc"][wi]
        raw_lag = self.strided_test["delta_t_lag"][wi]
        raw_kc = self.strided_test["delta_t_kc"][wi]
        batch_flag = self.strided_test["batch_flag"][wi]
        kc_first_seq = self.strided_test["kc_first_flag"][wi] if "kc_first_flag" in self.strided_test else None
        ans_val_seq = self.strided_test.get("ans_val_seq")
        post_diag_win = self.strided_test["post_diag_vec"][0, wi] if "post_diag_vec" in self.strided_test else None

        target_q_id = int(q_seq[loc].item())
        target_r = int(r_seq[loc].item())
        item_detail = self._extract_single_item_cross_details(target_q_id)

        # Offline Fold-0 2PL-IRT anchor references
        b_q_irt_val = float(self.shared.b_q_irt[target_q_id]) if self.shared.b_q_irt is not None else None
        a_q_irt_val = float(self.shared.a_q_irt[target_q_id]) if self.shared.a_q_irt is not None else None

        # Tier 1: Psychometric Equilibrium
        theta_val = float(win_out["theta"][loc])
        tilde_mu_val = float(item_detail["tilde_mu"])
        mu_q_val = float(item_detail["mu_q"])
        a_val = float(item_detail["a_q"])
        p_hat_live = float(win_out["probs"][loc])
        delta_gap = theta_val - tilde_mu_val
        evaluated = flat_i >= 0

        peers = peer_engines or {}
        if evaluated:
            preds: Dict[str, Optional[float]] = {
                self.model_key: float(self.preds_by_model[self.model_key][flat_i]),
                "dkt": float(self.preds_by_model["dkt"][flat_i]),
                "dkvmn": float(self.preds_by_model["dkvmn"][flat_i]),
                "sakt": float(self.preds_by_model["sakt"][flat_i]),
            }
            for p_key, p_eng in peers.items():
                if p_key != self.model_key:
                    preds[p_key] = float(p_eng.preds_by_model[p_key][flat_i])
        else:
            preds = {self.model_key: p_hat_live, "dkt": None, "dkvmn": None, "sakt": None}
            for p_key in peers:
                if p_key != self.model_key:
                    preds[p_key] = None

        tier1 = {
            "model_key": self.model_key,
            "model_version": self.model_version,
            "p_hat": preds[self.model_key],
            "p_hat_live": p_hat_live,
            "theta": theta_val,
            "tilde_mu": tilde_mu_val,
            "mu_q": mu_q_val,
            "a_disc": a_val,
            "delta_gap": delta_gap,
            "b_q_irt": b_q_irt_val,
            "a_q_irt": a_q_irt_val,
            "tilde_mu_vs_b_irt_err": abs(tilde_mu_val - b_q_irt_val) if b_q_irt_val is not None else None,
            "query_decoupled": bool(self.query_decoupled),
            "prediction_faithful": bool((p_hat_live >= 0.5) == (delta_gap >= 0.0)),
            "evaluated": evaluated,
            "ground_truth": target_r,
            "baseline_preds": preds,
        }

        # Tier 2: Difficulty Source Anatomy (3-term LLTM for v3, 4-term LLTM-R for v3.1)
        has_stem_img = bool(self.qstore.modality_masks[target_q_id, 0] > 0.5)
        has_sol_img = bool(self.qstore.modality_masks[target_q_id, 2] > 0.5)
        bar_lambda = float(item_detail["bar_lambda_q"]) if has_stem_img else 0.0
        delta_vis = float(item_detail["delta_mu_vis"]) if has_stem_img else 0.0
        vis_effective = (bar_lambda * delta_vis) if has_stem_img else 0.0
        n_q_train_val = int(self.qstore.n_q_fold0[target_q_id])
        is_seen = bool(self.seen_item_mask[target_q_id].item())
        eps_val = float(item_detail["epsilon_q"]) if (self.model_version == "v3_1" and item_detail["epsilon_q"] is not None) else None

        tilde_rec = (
            item_detail["mu_concept"]
            + item_detail["delta_mu_stem"]
            + item_detail["delta_mu_sol"]
            + (eps_val if eps_val is not None else 0.0)
        )

        tier2 = {
            "formula_type": "lltm_r_4term" if self.model_version == "v3_1" else "lltm_3term",
            "mu_concept": item_detail["mu_concept"],
            "mu_prior_prob": float(self.qstore.mu_prior_fold0[target_q_id]),
            "delta_mu_txt": item_detail["delta_mu_txt"],
            "delta_mu_vis": delta_vis,
            "bar_lambda_q": bar_lambda,
            "visual_effective_delta": vis_effective,
            "delta_mu_stem": item_detail["delta_mu_stem"],
            "delta_mu_sol": item_detail["delta_mu_sol"],
            "epsilon_q": eps_val,
            "is_seen_in_train": is_seen,
            "tilde_mu_reconstructed": tilde_rec,
            "reconstruction_error": abs(tilde_rec - tilde_mu_val),
            "empirical_d_q_train": float(self.qstore.d_q_fold0[target_q_id]),
            "b_q_irt": b_q_irt_val,
            "a_q_irt": a_q_irt_val,
            "n_q_train": n_q_train_val,
        }

        # Tier 3: Fine-Grained Multimodal Attribution (Text + Visual Cross-Modal)
        lang = self.cfg.language
        raw_tokens_q = self.qstore.token_to_word_q[target_q_id]
        raw_tokens_s = self.qstore.token_to_word_s[target_q_id]
        extra_zh_vocab = (q_trans or {}).get("token_glosses") if lang == "zh" else None

        tok_items_q, top_words_q = _decode_tokens_clean(
            raw_tokens_q,
            item_detail["beta_txt_q"],
            lang,
            valid_mask=item_detail["mask_txt_q"],
            extra_zh_vocab=extra_zh_vocab,
        )
        tok_items_s, top_words_s = _decode_tokens_clean(
            raw_tokens_s,
            item_detail["beta_txt_s"],
            lang,
            valid_mask=item_detail["mask_txt_s"],
            extra_zh_vocab=extra_zh_vocab,
        )

        # Build merged bilingual token gloss map (contextual -> global SQLite -> offline math lexicon)
        merged_token_glosses: Dict[str, Dict[str, str]] = {}
        if lang == "zh":
            terms_to_resolve: List[str] = []
            for it in tok_items_q + tok_items_s:
                if it.get("is_special"):
                    continue
                for cand in (it.get("word_text"), it.get("text")):
                    if cand and contains_hanzi(cand):
                        terms_to_resolve.append(cand)
            if translator is not None:
                merged_token_glosses = translator.get_merged_gloss_map(
                    qid=target_q_id,
                    terms_zh=terms_to_resolve,
                    cached_question_trans=q_trans,
                )
            else:
                from visualization.zh_math_lexicon import lookup_lexicon_gloss
                for cand in dict.fromkeys(terms_to_resolve):
                    lex = lookup_lexicon_gloss(cand)
                    if lex:
                        merged_token_glosses[cand] = {"gloss": lex, "source": "math_lexicon"}

        # Attach resolved gloss directly to top words for convenience
        for w_list in (top_words_q, top_words_s):
            for w in w_list:
                g_info = merged_token_glosses.get(w["text"])
                if g_info:
                    w["gloss_en"] = g_info["gloss"]
                    w["gloss_source"] = g_info["source"]

        raw_tok_q_sorted = sorted(
            [it for it in tok_items_q if not it["is_special"] and it["text"].strip()],
            key=lambda d: d["weight"],
            reverse=True,
        )[:10]
        raw_tok_s_sorted = sorted(
            [it for it in tok_items_s if not it["is_special"] and it["text"].strip()],
            key=lambda d: d["weight"],
            reverse=True,
        )[:10]

        if not has_stem_img:
            vis_semantics = "Text-Only Item (m_img^q = 0, Δμ_vis = 0)"
        elif delta_vis < -0.05:
            vis_semantics = "Visual Scaffold / Aid (Diagram lowers effective cognitive load)"
        elif delta_vis > 0.05:
            vis_semantics = "Visual Cognitive Overload (Dense diagram increases difficulty load)"
        else:
            vis_semantics = "Neutral Visual Impact (Balanced visual contribution)"

        A_cross = item_detail["A_cross_q"]
        patch_valid = self.qstore.patch_valid_mask[target_q_id].astype(bool).tolist()
        global_patch_weights: Optional[List[float]] = None
        letterbox_leakage = 0.0
        top_patches: List[Dict[str, Any]] = []
        token_to_patch: Dict[str, List[float]] = {}

        if has_stem_img and A_cross is not None:
            beta_q = item_detail["beta_txt_q"]
            gp_w = np.matmul(beta_q, A_cross)
            global_patch_weights = [round(float(x), 6) for x in gp_w.tolist()]
            letterbox_leakage = float(sum(w for w, v in zip(gp_w, patch_valid) if not v))

            for it in tok_items_q:
                idx = it["idx"]
                if not it["is_special"]:
                    token_to_patch[str(idx)] = [round(float(v), 4) for v in A_cross[idx].tolist()]

            tok_lookup = {it["idx"]: it for it in tok_items_q}
            order_p = np.argsort(gp_w)[::-1]
            for p_idx in order_p[:8]:
                p_w = float(gp_w[p_idx])
                if p_w <= 1e-6:
                    continue
                r_p, c_p = int(p_idx // 7), int(p_idx % 7)
                tok_contrib = beta_q * A_cross[:, p_idx]
                top_tok_for_p = []
                for ti in np.argsort(tok_contrib)[::-1]:
                    if tok_contrib[ti] <= 1e-6:
                        break
                    rtok = raw_tokens_q[ti] if ti < len(raw_tokens_q) else f"tok_{ti}"
                    if rtok in ("[PAD]", "[CLS]", "[SEP]", "<s>", "</s>", "<pad>"):
                        continue
                    clean_rtok = rtok[1:] if (lang == "en" and rtok.startswith("Ġ")) else rtok.lstrip("#")
                    tok_meta = tok_lookup.get(int(ti), {})
                    word_txt = tok_meta.get("word_text", clean_rtok)
                    g_en = (
                        (merged_token_glosses.get(word_txt) or {}).get("gloss")
                        or (merged_token_glosses.get(clean_rtok) or {}).get("gloss")
                    )
                    top_tok_for_p.append({
                        "token_idx": int(ti),
                        "token": clean_rtok,
                        "word_text": word_txt,
                        "gloss_en": g_en,
                        "contribution": round(float(tok_contrib[ti]), 5),
                    })
                    if len(top_tok_for_p) >= 4:
                        break
                top_patches.append({
                    "patch_idx": int(p_idx),
                    "row": r_p,
                    "col": c_p,
                    "weight": round(p_w, 5),
                    "valid": bool(patch_valid[p_idx]),
                    "top_tokens": top_tok_for_p,
                })

        ent_q, eff_tok_q = _compute_entropy_and_eff_count(item_detail["beta_txt_q"])
        ent_s, eff_tok_s = _compute_entropy_and_eff_count(item_detail["beta_txt_s"])
        lam_arr = item_detail["lambda_q"]

        tier3 = {
            "delta_mu_txt": item_detail["delta_mu_txt"],
            "delta_mu_vis": delta_vis,
            "visual_impact_semantics": vis_semantics,
            "bar_lambda_q": bar_lambda,
            "has_sol_image": has_sol_img,
            "bar_gate_s": float(item_detail["bar_gate_s"]) if has_sol_img else 0.0,
            "lambda_q_stats": {
                "min": float(lam_arr.min()),
                "median": float(np.median(lam_arr)),
                "max": float(lam_arr.max()),
                "frac_above_half": float(np.mean(lam_arr > 0.5)),
            } if has_stem_img else None,
            "beta_q_entropy": ent_q,
            "beta_q_eff_tokens": eff_tok_q,
            "beta_s_entropy": ent_s,
            "beta_s_eff_tokens": eff_tok_s,
            "tokens_q": tok_items_q,
            "tokens_s": tok_items_s,
            "top_words_q": top_words_q[:8],
            "top_words_s": top_words_s[:8],
            "top_raw_tokens_q": raw_tok_q_sorted,
            "top_raw_tokens_s": raw_tok_s_sorted,
            "token_glosses": merged_token_glosses,
            "has_stem_image": has_stem_img,
            "patch_valid_mask": patch_valid,
            "global_patch_weights": global_patch_weights,
            "letterbox_leakage": letterbox_leakage,
            "top_patches": top_patches,
            "token_to_patch": token_to_patch,
        }

        # Tier 4: Full Causal Empirical History Attribution in Active Window (Mean + Per-Head)
        target_kcs = {
            int(k)
            for v, k in zip(self.qstore.question_kc_mask[target_q_id], self.qstore.question_leaf_kcs[target_q_id])
            if bool(v)
        }
        alpha_vec = win_out["alpha_ret"][loc, :loc]
        alpha_heads_slice = win_out["alpha_heads"][:, loc, :loc]  # [M, loc]
        pw_dt_row = win_out["pw_dt_sec"][loc, :loc] if win_out.get("pw_dt_sec") is not None else None
        pw_norm_row = win_out["pw_norm"][loc, :loc] if win_out.get("pw_norm") is not None else None

        history_all: List[Dict[str, Any]] = []
        same_kc_weight = 0.0
        same_kc_count = 0
        diff_kc_weight = 0.0
        diff_kc_count = 0

        target_kc_encounters = 0
        target_kc_correct = 0
        for prev_g in range(global_step):
            p_wi, p_loc, _ = s_map["steps"][prev_g]
            pq = int(self.strided_test["q_seq"][p_wi, p_loc].item())
            pr = int(self.strided_test["r_seq"][p_wi, p_loc].item())
            p_kcs = {
                int(k)
                for v, k in zip(self.qstore.question_kc_mask[pq], self.qstore.question_leaf_kcs[pq])
                if bool(v)
            }
            if target_kcs & p_kcs:
                target_kc_encounters += 1
                target_kc_correct += pr

        # Accumulate cumulative seconds for v3 pairwise elapsed display fallback
        if pw_dt_row is None and loc > 0:
            step_secs = np.expm1(np.clip(norm_lag[: loc + 1].numpy(), 0.0, 1.0) * _LOG1P_1E7)
            cum_secs = np.cumsum(step_secs)
            pw_dt_fallback = np.maximum(0.0, cum_secs[loc] - cum_secs[:loc])
        else:
            pw_dt_fallback = None

        for tau in range(loc):
            past_q = int(q_seq[tau].item())
            past_r = int(r_seq[tau].item())
            past_mu_q = float(win_out["mu_q"][tau])
            alpha_w = float(alpha_vec[tau])
            g_tau = ctx_start + tau
            past_kcs = {
                int(k)
                for v, k in zip(self.qstore.question_kc_mask[past_q], self.qstore.question_leaf_kcs[past_q])
                if bool(v)
            }
            same_kc = bool(target_kcs & past_kcs)
            if same_kc:
                same_kc_weight += alpha_w
                same_kc_count += 1
            else:
                diff_kc_weight += alpha_w
                diff_kc_count += 1

            n_lag = float(norm_lag[tau].item())
            n_kc = float(norm_kc[tau].item())
            b_flag = bool(batch_flag[tau].item() > 0.5)
            k_first = bool(kc_first_seq[tau].item() > 0.5) if kc_first_seq is not None else (float(raw_kc[tau].item()) < 0)
            elapsed_sec = float(pw_dt_row[tau]) if pw_dt_row is not None else (float(pw_dt_fallback[tau]) if pw_dt_fallback is not None else 0.0)
            elapsed_norm = float(pw_norm_row[tau]) if pw_norm_row is not None else float(math.log1p(elapsed_sec) / _LOG1P_1E7)

            if self.model_version == "v3_1":
                cog_dist = (
                    float(np.mean(self.theta_step_heads)) * float(loc - tau)
                    + float(np.mean(self.theta_time_heads)) * elapsed_norm
                    + float(np.mean(self.theta_kc_heads)) * n_kc
                )
            else:
                cog_dist = float(loc - tau) + self.gamma_time * n_lag + self.gamma_kc * n_kc

            hist_item: Dict[str, Any] = {
                "local_step": int(tau),
                "global_step": int(g_tau),
                "step_distance": int(loc - tau),
                "q_id": past_q,
                "r": past_r,
                "mu_q": past_mu_q,
                "alpha_weight": alpha_w,
                "alpha_heads": [round(float(x), 6) for x in alpha_heads_slice[:, tau].tolist()],
                "same_kc": same_kc,
                "norm_delta_t_lag": n_lag,
                "norm_delta_t_kc": n_kc,
                "raw_delta_t_lag": float(raw_lag[tau].item()),
                "raw_delta_t_kc": float(raw_kc[tau].item()),
                "pairwise_elapsed_sec": elapsed_sec,
                "pairwise_elapsed_norm": elapsed_norm,
                "kc_first_flag": k_first,
                "batch_flag": b_flag,
                "cognitive_distance": cog_dist,
            }
            if self.dataset_key == "eedi" and post_diag_win is not None:
                pdv = post_diag_win[tau].numpy()
                c_idx = int(ans_val_seq[wi, tau].item()) if ans_val_seq is not None else int(np.argmax(pdv[:4]))
                hist_item["post_diag"] = {
                    "chosen_idx": c_idx,
                    "chosen_letter": OPTION_LETTERS[c_idx] if 0 <= c_idx < 4 else "?",
                    "is_dom_misconception": bool(pdv[4] > 0.5),
                    "has_conf": bool(pdv[5] > 0.5),
                    "conf_pct": round(float(pdv[6]) * 100.0, 1) if pdv[5] > 0.5 else None,
                    "is_overconfident_error": bool(pdv[7] > 0.5),
                }
            history_all.append(hist_item)

        top_history = sorted(history_all, key=lambda d: d["alpha_weight"], reverse=True)[:8]
        for hi in top_history:
            if self.dataset_key == "xes3g5m":
                cached_hi_trans = translator.get_cached_question_translation(hi["q_id"]) if translator is not None else None
                hi["question_preview"] = self.qstore.get_question_preview(
                    hi["q_id"],
                    cached_trans=cached_hi_trans,
                    kc_translations=kc_translations,
                )
            else:
                hi["question_preview"] = self.qstore.get_question_preview(hi["q_id"])

        mean_same = same_kc_weight / same_kc_count if same_kc_count > 0 else 0.0
        mean_diff = diff_kc_weight / diff_kc_count if diff_kc_count > 0 else 0.0
        concentration_ratio = (mean_same / mean_diff) if mean_diff > 1e-9 else None
        hist_ent, eff_hist_steps = _compute_entropy_and_eff_count(alpha_vec)

        if self.model_version == "v3_1":
            ebb_params: Dict[str, Any] = {
                "decay_mode": "pairwise_realtime",
                "num_heads": len(self.theta_step_heads),
                "theta_step_heads": self.theta_step_heads,
                "theta_time_heads": self.theta_time_heads,
                "theta_kc_heads": self.theta_kc_heads,
                "eta_first_heads": self.eta_first_heads,
                "eta_batch_heads": self.eta_batch_heads,
                "mean_theta_decay": float(np.mean(self.theta_step_heads)),
                "gamma_time": float(np.mean(self.theta_time_heads)),
                "gamma_kc": float(np.mean(self.theta_kc_heads)),
            }
        else:
            ebb_params = {
                "decay_mode": "legacy_current",
                "num_heads": len(self.theta_decay_heads),
                "theta_decay_heads": self.theta_decay_heads,
                "mean_theta_decay": float(np.mean(self.theta_decay_heads)),
                "gamma_time": self.gamma_time,
                "gamma_kc": self.gamma_kc,
            }

        adv_note = (
            "Adversarial attention audit (Validation §4.1): On Eedi with post-diagnostic history, "
            "Tier-4 attention is distributionally stable (JSD = 0.0339 nats, TVD = 0.1801)."
            if self.dataset_key == "eedi"
            else "Adversarial attention audit (Validation §4.1): On XES3G5M consecutive same-KC drills, "
            "top-K weights are causally faithful (ERASER AOPC = 4.19×) though non-unique across interchangeable KC steps (JSD = 0.4015 nats)."
        )

        tier4 = {
            "window_local_step": int(loc),
            "context_start": ctx_start,
            "total_history_in_window": int(loc),
            "same_kc_attention_share": float(same_kc_weight),
            "same_kc_count": int(same_kc_count),
            "diff_kc_count": int(diff_kc_count),
            "same_kc_concentration_ratio": float(concentration_ratio) if concentration_ratio is not None else None,
            "attention_entropy": hist_ent,
            "effective_history_steps": eff_hist_steps,
            "num_heads": ebb_params["num_heads"],
            "ebbinghaus_params": ebb_params,
            "adversarial_uniqueness_note": adv_note,
            "all_history": history_all,
            "top_interactions": top_history,
        }

        # Complete target question details
        if self.dataset_key == "xes3g5m":
            question_detail = self.qstore.get_question_detail(
                target_q_id, cached_trans=q_trans, kc_translations=kc_translations
            )
        else:
            question_detail = self.qstore.get_question_detail(target_q_id)
            if post_diag_win is not None:
                pdv_cur = post_diag_win[loc].numpy()
                c_cur = int(ans_val_seq[wi, loc].item()) if ans_val_seq is not None else int(np.argmax(pdv_cur[:4]))
                question_detail["student_response_diag"] = {
                    "chosen_idx": c_cur,
                    "chosen_letter": OPTION_LETTERS[c_cur] if 0 <= c_cur < 4 else "?",
                    "is_dom_misconception": bool(pdv_cur[4] > 0.5),
                    "has_conf": bool(pdv_cur[5] > 0.5),
                    "conf_pct": round(float(pdv_cur[6]) * 100.0, 1) if pdv_cur[5] > 0.5 else None,
                    "is_overconfident_error": bool(pdv_cur[7] > 0.5),
                }

        question_detail["student_kc_history"] = {
            "encounters_before_step": target_kc_encounters,
            "correct_before_step": target_kc_correct,
            "accuracy_before_step": (
                float(target_kc_correct / target_kc_encounters) if target_kc_encounters > 0 else None
            ),
        }

        # Optional Peer ACD Model Snapshot (e.g. compare v3 <-> v3.1 at exact same step)
        peer_snapshot = self._build_peer_snapshot(uid, global_step, wi, loc, target_q_id, peers)

        notes = self._build_comparative_notes(
            model_key=self.model_key,
            model_version=self.model_version,
            model_display_name=self.spec.display_name,
            tier1=tier1,
            tier2=tier2,
            tier3=tier3,
            tier4=tier4,
            q_detail=question_detail,
            global_step=global_step,
            peer_snapshot=peer_snapshot,
        )

        return {
            "dataset": self.dataset_key,
            "model_key": self.model_key,
            "model_version": self.model_version,
            "model_display_name": self.spec.display_name,
            "architecture_profile": {
                "concept_mode": self.concept_mode,
                "query_decoupled": self.query_decoupled,
                "use_exercise_attn": self.use_exercise_attn,
                "use_lltm_r_residual": self.use_lltm_r_residual,
                "decay_mode": ebb_params["decay_mode"],
                "post_diag_mode": self.post_diag_mode,
            },
            "uid": uid,
            "step": global_step,
            "question": question_detail,
            "tier1_psychometrics": tier1,
            "tier2_difficulty": tier2,
            "tier3_multimodal": tier3,
            "tier4_history": tier4,
            "peer_model_snapshot": peer_snapshot,
            "comparative_notes": notes,
        }

    def _build_peer_snapshot(
        self,
        uid: int,
        global_step: int,
        wi: int,
        loc: int,
        target_q_id: int,
        peers: Dict[str, "DatasetInferenceEngine"],
    ) -> Optional[Dict[str, Any]]:
        """Extract lightweight Tier-1/2/3/4 comparison snapshot from the primary peer ACD model."""
        preferred_order = (
            ["acd_mmkt_v3_1_pairwise_gcn", "acd_mmkt_v3_1_standard"]
            if self.model_key == "acd_mmkt_v3"
            else ["acd_mmkt_v3", "acd_mmkt_v3_1_pairwise_gcn", "acd_mmkt_v3_1_standard"]
        )
        peer_eng = next((peers[k] for k in preferred_order if k in peers and k != self.model_key), None)
        if peer_eng is None:
            return None

        p_win = peer_eng._run_student_windows_live(uid)[wi]
        p_theta = float(p_win["theta"][loc])
        p_tmu = float(p_win["tilde_mu"][loc])
        p_a = float(p_win["a_disc"][loc])
        p_prob = float(p_win["probs"][loc])
        p_eps = (
            float(peer_eng.item_props["epsilon_q"][target_q_id].item())
            if "epsilon_q" in peer_eng.item_props
            else None
        )
        p_lam = float(peer_eng.item_props["bar_lambda_q"][target_q_id].item())
        p_vis = float(peer_eng.item_props["delta_mu_vis"][target_q_id].item())

        # Same-KC share in active window
        target_kcs = {
            int(k)
            for v, k in zip(self.qstore.question_kc_mask[target_q_id], self.qstore.question_leaf_kcs[target_q_id])
            if bool(v)
        }
        q_seq = self.strided_test["q_seq"][wi]
        alpha_vec = p_win["alpha_ret"][loc, :loc]
        same_share = 0.0
        for tau in range(loc):
            pq = int(q_seq[tau].item())
            p_kcs = {
                int(k)
                for v, k in zip(self.qstore.question_kc_mask[pq], self.qstore.question_leaf_kcs[pq])
                if bool(v)
            }
            if target_kcs & p_kcs:
                same_share += float(alpha_vec[tau])

        return {
            "model_key": peer_eng.model_key,
            "model_version": peer_eng.model_version,
            "display_name": peer_eng.spec.display_name,
            "p_hat": p_prob,
            "theta": p_theta,
            "tilde_mu": p_tmu,
            "a_disc": p_a,
            "delta_gap": p_theta - p_tmu,
            "epsilon_q": p_eps,
            "bar_lambda_q": p_lam,
            "delta_mu_vis": p_vis,
            "same_kc_attention_share": same_share,
        }

    def run_step_counterfactuals(self, uid: int, global_step: int) -> Dict[str, Any]:
        """
        Execute live causal & monotonicity counterfactual diagnostics on step `global_step`:
        1. Difficulty Perturbation Sweep: Perturbs tilde_mu_{q,t} by delta in
           [-1.0, -0.5, -0.25, 0.0, +0.25, +0.5, +1.0], propagates through Sub3 + Sub4,
           and measures d(theta_{u,t})/d(tilde_mu_{q,t}) invariance (0.0 on v3.1!)
           plus strict monotonic decrease of p_hat.
        2. Missing-Image Counterfactual (if stem image present): Zeroes m_img^q -> 0
           and measures exact shift in tilde_mu, theta, a_q, and p_hat.
        """
        uid = int(uid)
        global_step = int(global_step)
        s_map = self.student_step_maps[uid]
        if global_step not in s_map["steps"]:
            raise IndexError(f"Step {global_step} out of range for student {uid}")

        wi, loc, _ = s_map["steps"][global_step]
        q_seq = self.strided_test["q_seq"][wi : wi + 1]
        r_seq = self.strided_test["r_seq"][wi : wi + 1]
        norm_lag = self.strided_test["norm_delta_t_lag"][wi : wi + 1]
        norm_kc = self.strided_test["norm_delta_t_kc"][wi : wi + 1]
        kc_first = self.strided_test["kc_first_flag"][wi : wi + 1] if "kc_first_flag" in self.strided_test else None
        batch_flag = self.strided_test["batch_flag"][wi : wi + 1] if "batch_flag" in self.strided_test else None

        target_q_id = int(q_seq[0, loc].item())
        c_C_seq = self.item_props["c_C"][q_seq].clone()
        v_stem_seq = self.item_props["v_stem"][q_seq].clone()
        v_sol_seq = self.item_props["v_sol"][q_seq].clone()
        x_seq_base = self.item_props["x_q"][q_seq].clone()
        x_query_base = self.item_props["x_query"][q_seq].clone() if "x_query" in self.item_props else None
        d_q_seq = self.item_props["d_q"][q_seq].clone()
        mu_q_seq = self.item_props["mu_q"][q_seq].clone()
        tilde_mu_seq = self.item_props["tilde_mu"][q_seq].clone()
        v_post_diag = self._build_v_post_diag(slice(wi, wi + 1), q_seq, r_seq, norm_lag)

        win_out = self._run_student_windows_live(uid)[wi]
        theta_orig = float(win_out["theta"][loc])
        tilde_mu_orig = float(win_out["tilde_mu"][loc])
        p_hat_orig = float(win_out["probs"][loc])
        a_orig = float(win_out["a_disc"][loc])

        deltas = [-1.0, -0.5, -0.25, 0.0, 0.25, 0.5, 1.0]
        sweep_rows: List[Dict[str, Any]] = []
        max_abs_dtheta = 0.0
        prev_p = None
        monotonic_pass_all = True

        with torch.no_grad():
            for d_val in deltas:
                cf_tmu = tilde_mu_orig + d_val
                cf_mu_q = float(1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, cf_tmu)))))

                x_cf = x_seq_base.clone()
                x_cf[0, loc] = c_C_seq[0, loc] + cf_mu_q * d_q_seq[0, loc]
                tmu_cf_seq = tilde_mu_seq.clone()
                tmu_cf_seq[0, loc] = cf_tmu
                mu_cf_seq = mu_q_seq.clone()
                mu_cf_seq[0, loc] = cf_mu_q

                h_seq, tilde_x, _, _, _ = self._forward_sub3_with_heads(
                    x_seq=x_cf,
                    c_C_seq=c_C_seq,
                    mu_q_seq=mu_cf_seq,
                    d_q_seq=d_q_seq,
                    r_seq=r_seq,
                    delta_t_lag=norm_lag,
                    delta_t_kc=norm_kc,
                    v_post_diag=v_post_diag,
                    x_query_seq=x_query_base,
                    kc_first_flag=kc_first,
                    batch_flag=batch_flag,
                )
                _, probs_cf, theta_cf, _ = self.sub4(
                    h_t=h_seq,
                    c_C_t=c_C_seq,
                    d_q_t=d_q_seq,
                    v_stem_t=v_stem_seq,
                    v_sol_t=v_sol_seq,
                    tilde_mu_t=tmu_cf_seq,
                    tilde_x_t=tilde_x,
                    q_ids_seq=q_seq,
                )
                th_val = float(theta_cf[0, loc].item())
                p_val = float(probs_cf[0, loc].item())
                d_th = th_val - theta_orig
                max_abs_dtheta = max(max_abs_dtheta, abs(d_th))
                mono_ok = True if prev_p is None else (p_val <= prev_p + 1e-7)
                if not mono_ok:
                    monotonic_pass_all = False
                prev_p = p_val
                sweep_rows.append({
                    "delta": d_val,
                    "tilde_mu_cf": cf_tmu,
                    "theta_cf": th_val,
                    "delta_theta": d_th,
                    "p_hat_cf": p_val,
                    "monotonic_ok": mono_ok,
                })

        # Missing-Image Counterfactual (m_img^q: 1 -> 0)
        has_stem_img = bool(self.qstore.modality_masks[target_q_id, 0] > 0.5)
        missing_image_res: Optional[Dict[str, Any]] = None
        if has_stem_img:
            no_img_item = self._extract_single_item_cross_details(target_q_id, force_zero_visual=True)
            with torch.no_grad():
                c_C_ni = c_C_seq.clone()
                v_stem_ni = v_stem_seq.clone()
                v_sol_ni = v_sol_seq.clone()
                x_ni = x_seq_base.clone()
                d_q_ni = d_q_seq.clone()
                mu_ni = mu_q_seq.clone()
                tmu_ni = tilde_mu_seq.clone()

                c_C_ni[0, loc] = no_img_item["c_C"]
                v_stem_ni[0, loc] = no_img_item["v_stem"]
                v_sol_ni[0, loc] = no_img_item["v_sol"]
                x_ni[0, loc] = no_img_item["x_q"]
                d_q_ni[0, loc] = no_img_item["d_q"]
                mu_ni[0, loc] = no_img_item["mu_q"]
                tmu_ni[0, loc] = no_img_item["tilde_mu"]

                x_q_ni = x_query_base.clone() if x_query_base is not None else None
                if x_q_ni is not None and no_img_item["x_query"] is not None:
                    x_q_ni[0, loc] = no_img_item["x_query"]

                h_ni, tilde_x_ni, _, _, _ = self._forward_sub3_with_heads(
                    x_seq=x_ni,
                    c_C_seq=c_C_ni,
                    mu_q_seq=mu_ni,
                    d_q_seq=d_q_ni,
                    r_seq=r_seq,
                    delta_t_lag=norm_lag,
                    delta_t_kc=norm_kc,
                    v_post_diag=v_post_diag,
                    x_query_seq=x_q_ni,
                    kc_first_flag=kc_first,
                    batch_flag=batch_flag,
                )
                _, probs_ni, theta_ni, a_ni = self.sub4(
                    h_t=h_ni,
                    c_C_t=c_C_ni,
                    d_q_t=d_q_ni,
                    v_stem_t=v_stem_ni,
                    v_sol_t=v_sol_ni,
                    tilde_mu_t=tmu_ni,
                    tilde_x_t=tilde_x_ni,
                    q_ids_seq=q_seq,
                )
                p_ni = float(probs_ni[0, loc].item())
                th_ni = float(theta_ni[0, loc].item())
                tmu_ni_val = float(no_img_item["tilde_mu"])
                a_ni_val = float(a_ni[0, loc].item())

            missing_image_res = {
                "p_hat_orig": p_hat_orig,
                "p_hat_no_img": p_ni,
                "delta_p_hat": p_ni - p_hat_orig,
                "tilde_mu_orig": tilde_mu_orig,
                "tilde_mu_no_img": tmu_ni_val,
                "delta_tilde_mu": tmu_ni_val - tilde_mu_orig,
                "theta_orig": theta_orig,
                "theta_no_img": th_ni,
                "delta_theta": th_ni - theta_orig,
                "a_disc_orig": a_orig,
                "a_disc_no_img": a_ni_val,
                "decision_flipped": bool((p_ni >= 0.5) != (p_hat_orig >= 0.5)),
            }

        return {
            "dataset": self.dataset_key,
            "model_key": self.model_key,
            "model_version": self.model_version,
            "query_decoupled": bool(self.query_decoupled),
            "uid": uid,
            "step": global_step,
            "q_id": target_q_id,
            "difficulty_sweep": {
                "theta_orig": theta_orig,
                "tilde_mu_orig": tilde_mu_orig,
                "p_hat_orig": p_hat_orig,
                "max_abs_delta_theta": float(max_abs_dtheta),
                "monotonic_pass_all": bool(monotonic_pass_all),
                "rows": sweep_rows,
            },
            "missing_image_ablation": missing_image_res,
        }

    @staticmethod
    def format_step_markdown(ev: Dict[str, Any]) -> str:
        """Render a publication-grade Markdown 4-Tier Evidence Report for export."""
        t1 = ev["tier1_psychometrics"]
        t2 = ev["tier2_difficulty"]
        t3 = ev["tier3_multimodal"]
        t4 = ev["tier4_history"]
        q = ev["question"]
        qid = q["qid"]
        step = ev["step"]
        m_name = ev.get("model_display_name", ev.get("model_key", "ACD-MMKT"))

        lines = [
            f"# {m_name} · 4-Tier Quantitative Evidence Report ($\\mathcal{{E}}_{{{step}}}$)",
            "",
            f"- **Dataset:** `{ev['dataset'].upper()}` | **Student UID:** `{ev['uid']}` | **Step:** `{step}` | **Question:** `Q_{qid}`",
            f"- **Ground Truth:** `r_t = {t1['ground_truth']}` ({'Correct' if t1['ground_truth'] == 1 else 'Incorrect'})",
            "",
            "## Tier 1: Psychometric Equilibrium (2PL-IRT)",
            "| Quantity | Symbol | Value | Reference / Note |",
            "| :--- | :---: | :---: | :--- |",
            f"| Predicted Probability | $\\hat{{p}}_t$ | **{t1['p_hat']:.4f}** | Decision faithfulness: `{t1['prediction_faithful']}` |",
            f"| Student Ability | $\\theta_{{u,t}}$ | **{t1['theta']:+.4f}** | Query-decoupled: `{t1['query_decoupled']}` |",
            f"| Composite Difficulty | $\\tilde{{\\mu}}_{{q,t}}$ | **{t1['tilde_mu']:+.4f}** | Prob $\\mu_q = {t1['mu_q']:.4f}$"
            + (f" · Offline 2PL $b_q^{{\\text{{IRT}}}} = {t1['b_q_irt']:+.4f}$" if t1.get("b_q_irt") is not None else "") + " |",
            f"| Ability-Difficulty Gap | $\\Delta_{{\\text{{gap}}}}$ | **{t1['delta_gap']:+.4f}** | $\\theta_{{u,t}} - \\tilde{{\\mu}}_{{q,t}}$ |",
            f"| Discrimination | $a_{{q_t}}$ | **{t1['a_disc']:.4f}** | "
            + (f"Offline 2PL $a_q^{{\\text{{IRT}}}} = {t1['a_q_irt']:.4f}$" if t1.get("a_q_irt") is not None else "Content-derived $a_q > 0.1$") + " |",
            "",
            "## Tier 2: Identifiable Difficulty Source Anatomy",
        ]
        if t2.get("formula_type") == "lltm_r_4term":
            lines.append("Model equation (LLTM-R): $\\tilde{\\mu}_q = \\mu_{\\text{concept}} + \\Delta\\mu_{\\text{stem}} + \\Delta\\mu_{\\text{sol}} + \\epsilon_q$")
        else:
            lines.append("Model equation (LLTM): $\\tilde{\\mu}_q = \\mu_{\\text{concept}} + \\Delta\\mu_{\\text{stem}} + \\Delta\\mu_{\\text{sol}}$")

        lines.extend([
            "",
            "| Component | Symbol | Logit Value |",
            "| :--- | :---: | :---: |",
            f"| Concept Anchor (Empirical Bayes) | $\\mu_{{\\text{{concept}}}}$ | `{t2['mu_concept']:+.4f}` (prior prob `{t2['mu_prior_prob']:.4f}`) |",
            f"| Stem Text Load | $\\Delta\\mu_{{\\text{{txt}}}}^q$ | `{t2['delta_mu_txt']:+.4f}` |",
            f"| Effective Visual Load | $\\bar{{\\lambda}}_q \\Delta\\mu_{{\\text{{vis}}}}^q$ | `{t2['visual_effective_delta']:+.4f}` (`λ̄={t2['bar_lambda_q']:.4f}`, `Δμ_vis={t2['delta_mu_vis']:+.4f}`) |",
            f"| Solution Algorithmic Load | $\\Delta\\mu_{{\\text{{sol}}}}$ | `{t2['delta_mu_sol']:+.4f}` |",
        ])
        if t2.get("epsilon_q") is not None:
            seen_tag = "Seen in Train" if t2.get("is_seen_in_train") else "Unseen Zero-Locked"
            lines.append(f"| LLTM-R Item Residual | $\\epsilon_{{q_t}}$ | `{t2['epsilon_q']:+.4f}` ({seen_tag}) |")
        lines.append(f"| **Total Reconstructed** | $\\tilde{{\\mu}}_q^{{\\text{{rec}}}}$ | **`{t2['tilde_mu_reconstructed']:+.4f}`** (err `{t2['reconstruction_error']:.2e}`) |")
        lines.append("")

        lines.append("## Tier 3: Fine-Grained Multimodal Attribution")
        lines.append(f"- **Visual Impact:** {t3['visual_impact_semantics']}")
        lines.append(f"- **Stem Attention Entropy:** $H = {t3['beta_q_entropy']:.3f}$ nats ($e^H = {t3['beta_q_eff_tokens']:.1f}$ effective tokens)")
        lines.append("- **Top Stem Keywords:**")
        for kw in t3.get("top_words_q", [])[:8]:
            gloss = f" ({kw['gloss_en']})" if kw.get("gloss_en") else ""
            lines.append(f"  - `{kw['text']}`{gloss}: $\\beta_q = {kw['weight']:.4f}$")
        if t3.get("top_patches"):
            lines.append(f"- **Top Visual Patches (Letterbox Pad Leakage = `{t3['letterbox_leakage']:.6f}`):**")
            for p in t3["top_patches"][:5]:
                toks = ", ".join(
                    f"`{t['word_text']}`" + (f" ({t['gloss_en']})" if t.get("gloss_en") else "")
                    for t in p.get("top_tokens", [])
                )
                lines.append(f"  - Patch `({p['row']}, {p['col']})`: weight `{p['weight']:.4f}` · tokens: {toks}")
        lines.append("")

        lines.append("## Tier 4: Causal Empirical History Trace")
        lines.append(
            f"- **Same-KC Attention Share:** `{t4['same_kc_attention_share']*100:.1f}%` "
            f"({t4['same_kc_count']}/{t4['total_history_in_window']} steps) · "
            f"**Effective History Support:** $e^H = {t4['effective_history_steps']:.1f}$ steps"
        )
        lines.append(f"- **Audit Note:** {t4['adversarial_uniqueness_note']}")
        lines.append("")
        if t4.get("top_interactions"):
            lines.append("| Step τ | Question | Outcome | Same KC | α_ret | Elapsed Time |")
            lines.append("| :---: | :---: | :---: | :---: | :---: | :---: |")
            for hi in t4["top_interactions"]:
                sec = hi.get("pairwise_elapsed_sec", 0.0)
                dur = "0s (batch)" if sec < 1.0 else (f"{sec/86400:.1f}d" if sec >= 86400 else f"{sec/60:.1f}m")
                lines.append(
                    f"| {hi['global_step']} | `Q_{hi['q_id']}` | {'Correct (1)' if hi['r'] == 1 else 'Wrong (0)'} | "
                    f"{'Yes' if hi['same_kc'] else 'No'} | **{hi['alpha_weight']:.4f}** | {dur} |"
                )
        lines.append("")
        return "\n".join(lines)

    @staticmethod
    def _build_comparative_notes(
        model_key: str,
        model_version: str,
        model_display_name: str,
        tier1: Dict[str, Any],
        tier2: Dict[str, Any],
        tier3: Dict[str, Any],
        tier4: Dict[str, Any],
        q_detail: Dict[str, Any],
        global_step: int,
        peer_snapshot: Optional[Dict[str, Any]] = None,
    ) -> List[str]:
        """Synthesize concise academic evidence bullets explaining model vs baselines and peer."""
        notes: List[str] = []
        p_acd = tier1["p_hat"]
        r_t = tier1["ground_truth"]
        preds = tier1["baseline_preds"]

        if tier1["evaluated"]:
            acd_ok = (p_acd >= 0.5) == (r_t == 1)
            wrong_bases = [
                m.upper()
                for m in BASELINE_MODELS
                if preds.get(m) is not None and ((preds[m] >= 0.5) != (r_t == 1))
            ]
            if acd_ok and len(wrong_bases) == 3:
                notes.append(
                    f"{model_display_name} predicts {'CORRECT' if p_acd >= 0.5 else 'INCORRECT'} "
                    f"(p={p_acd:.3f}) matching ground truth r={r_t}, whereas all three KC-only baselines "
                    f"({', '.join(f'{m}={preds[m.lower()]:.3f}' for m in wrong_bases)}) misclassify this interaction."
                )
            elif acd_ok and wrong_bases:
                notes.append(
                    f"{model_display_name} agrees with ground truth r={r_t} (p={p_acd:.3f}), outperforming {', '.join(wrong_bases)}."
                )

        if peer_snapshot is not None and tier1["evaluated"]:
            p_peer = peer_snapshot["p_hat"]
            peer_ok = (p_peer >= 0.5) == (r_t == 1)
            acd_ok = (p_acd >= 0.5) == (r_t == 1)
            if acd_ok and not peer_ok:
                notes.append(
                    f"{model_display_name} (p={p_acd:.3f}) classifies r={r_t} accurately while "
                    f"{peer_snapshot['display_name']} (p={p_peer:.3f}) flips to the wrong side."
                )

        d_stem = tier2["delta_mu_stem"]
        d_sol = tier2["delta_mu_sol"]
        d_vis = tier2["delta_mu_vis"]
        eps_q = tier2.get("epsilon_q")
        if abs(d_stem + d_sol) > 0.25 or (eps_q is not None and abs(eps_q) > 0.25):
            direction = "harder" if (tier1["tilde_mu"] > tier2["mu_concept"]) else "easier"
            eps_txt = f", ε_q={eps_q:+.3f}" if eps_q is not None else ""
            notes.append(
                f"Multimodal difficulty shifts Q_{q_detail['qid']} {direction} than its concept prior "
                f"(μ_concept={tier2['mu_concept']:+.3f} → μ̃={tier1['tilde_mu']:+.3f}; "
                f"Δμ_stem={d_stem:+.3f}, Δμ_sol={d_sol:+.3f}{eps_txt})."
            )
        if tier3["has_stem_image"] and abs(d_vis) > 0.05:
            kind = "Visual Scaffold" if d_vis < 0 else "Visual Overload"
            notes.append(
                f"{kind} detected: cognitive visual gate λ̄={tier3['bar_lambda_q']:.3f} applies "
                f"effective visual offset {tier2['visual_effective_delta']:+.3f} logit "
                f"(raw Δμ_vis={d_vis:+.3f}), with {tier3['letterbox_leakage']:.4f} letterbox leakage."
            )
        if tier2["n_q_train"] <= 10:
            eps_msg = " (ε_q strictly zero-locked for unseen items)" if model_version == "v3_1" and not tier2.get("is_seen_in_train") else ""
            notes.append(
                f"Cold-start item (N_q={tier2['n_q_train']} in Fold-0 train): {model_display_name} leverages stem/solution "
                f"semantics + empirical Bayes concept anchor (μ_prior={tier2['mu_prior_prob']:.3f}){eps_msg}."
            )
        if tier4["total_history_in_window"] > 0:
            share_pct = tier4["same_kc_attention_share"] * 100.0
            ratio = tier4["same_kc_concentration_ratio"]
            ratio_str = f" ({ratio:.2f}× higher mean weight than different-KC steps)" if ratio is not None else ""
            decay_lbl = "Pairwise real-time Ebbinghaus retriever" if model_version == "v3_1" else "Monotonic retriever"
            notes.append(
                f"{decay_lbl} allocates {share_pct:.1f}% of causal attention across "
                f"{tier4['same_kc_count']}/{tier4['total_history_in_window']} same-KC history steps{ratio_str}."
            )
        if not notes and global_step == 0:
            notes.append("Initial interaction step (t=0): uses learned prior knowledge state h_init (excluded from pyKT evaluation).")
        return notes
