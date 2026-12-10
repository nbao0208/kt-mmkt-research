"""
Unified Fold-0 Colab Validation Orchestrator & Markdown Synthesizer for ACD-MMKTv3.

Runs all retraining-required validation experiments strictly on Fold 0 across Eedi
and/or XES3G5M (Suites 1-5) and synthesizes all results (including Student-Clustered
Paired Bootstrap, DeLong, Holm-Bonferroni, stratified slices, psychometric correlations,
monotonicity checks, linear probes, and adversarial attention audits) into a single
self-contained Markdown report:
    outputs/reports/acd_mmkt_v3/acd_mmkt_v3_colab_fold0_validation_results.md

Supports:
- --priority core|full (run the decisive core subset or exhaustive full matrix)
- --suite 1|2|3|4|5|6|all (6 = synthesize Markdown report from completed runs)
- --dry-run (print resolved experiment matrix without training)
- Auto-resume (skips completed experiments unless --force is passed)
- Optional incremental backup to Google Drive (--drive-backup-dir)
"""

from __future__ import annotations

import argparse
import copy
import gc
import inspect
import json
import math
import os
import re
import shutil
import sys
import time
from dataclasses import dataclass, field, replace
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import scipy.stats as stats
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.data.dataset_router import (
    get_dataloaders_for_dataset,
    load_acd_v3_fold_metadata,
    load_static_item_bank_for_dataset,
    resolve_dataset_paths,
)
from src.data.eedi_dataset import EediDataset, collate_eedi
from src.data.xes3g5m_dataset import XES3G5MDataset, collate_xes3g5m
from src.evaluation.benchmark_statistics import (
    StudentClusterBootstrap,
    compute_binary_metrics,
    delong_pairwise_tests,
    holm_bonferroni,
    student_macro_auc,
)
from src.evaluation.eedi_test_context import evaluate_task3_expert_pairs
from src.evaluation.local_validation_suite import (
    build_aligned_test_context,
    cliffs_delta,
    fit_offline_2pl_irt_fold0_train,
    load_trained_acd_v3,
    run_c12_monotonicity_audit,
    run_c8_gram_schmidt_and_probe,
    safe_pearson,
    safe_spearman,
)
from src.models.baselines.sota_kt_models import SOTABaselineTrainer, build_sota_baseline
from src.models.mmkt.acd_mmkt_v3 import ACDMMKTv3
from src.training.acd_v3_trainer import ACDMMKTv3Trainer
from src.utils.config import load_yaml_config
from src.utils.logger import get_logger
from src.utils.seed import set_seed


# ---------------------------------------------------------------------------
# Experiment Specification Registry
# ---------------------------------------------------------------------------

@dataclass
class ExperimentSpec:
    exp_id: str
    suite: int
    component: str
    title: str
    kind: str  # "acd_v3", "sota_baseline", "cold_start_acd", "cold_start_sota", "c1_extract_train", "c12_adversarial"
    priority: str = "core"  # "core" or "extended"
    datasets: Tuple[str, ...] = ("eedi", "xes3g5m")
    model_overrides: Dict[str, Any] = field(default_factory=dict)
    train_overrides: Dict[str, Any] = field(default_factory=dict)
    baseline_name: Optional[str] = None
    c1_mode: Optional[str] = None
    extra_eval: Tuple[str, ...] = ()


def build_experiment_catalog() -> List[ExperimentSpec]:
    """Define the full validation experiment matrix from docs/analysis/acd-mmktv3-analysis.md."""
    specs: List[ExperimentSpec] = []

    # ---- SUITE 1: SOTA Baselines & Input Confounder Controls ----
    for bname, title, prio in [
        ("akt_id", "AKT (ID + KC Rasch)", "core"),
        ("akt_early_fusion", "AKT + Early Fusion (RoBERTa + CLIP)", "core"),
        ("simplekt", "simpleKT (Rasch, No Attn/Decay)", "core"),
        ("saint_plus", "SAINT+ (Enc-Dec + Lag Time)", "core"),
        ("deep_irt", "Deep-IRT (DKVMN + 1PL)", "core"),
        ("qikt", "QIKT (Dual Q/KC LSTM)", "core"),
    ]:
        specs.append(ExperimentSpec(
            exp_id=f"sota_{bname}",
            suite=1,
            component="Pillar 1",
            title=title,
            kind="sota_baseline",
            priority=prio,
            baseline_name=bname,
        ))

    specs.append(ExperimentSpec(
        exp_id="c9_wo_vpost",
        suite=1,
        component="C9 / Confounder",
        title="ACD-MMKTv3 w/o v_post^diag (Eedi post_diag_mode=none)",
        kind="acd_v3",
        priority="core",
        datasets=("eedi",),
        model_overrides={"post_diag_mode": "none"},
    ))
    specs.append(ExperimentSpec(
        exp_id="c9_behavioral_vpost",
        suite=1,
        component="C9 / Confounder",
        title="ACD-MMKTv3 w/ behavioral v_post (XES3G5M)",
        kind="acd_v3",
        priority="extended",
        datasets=("xes3g5m",),
        model_overrides={"post_diag_mode": "behavioral"},
    ))

    # ---- SUITE 2: Subsystem 1 (C1, C2, C3, C4) ----
    specs.extend([
        ExperimentSpec(
            exp_id="c1_clean_vlm_full",
            suite=2,
            component="C1",
            title="Eedi Clean Text (No VLM Visual Summary) — Full",
            kind="c1_extract_train",
            priority="core",
            datasets=("eedi",),
            c1_mode="clean_vlm",
        ),
        ExperimentSpec(
            exp_id="c1_clean_vlm_wo_visual",
            suite=2,
            component="C1",
            title="Eedi Clean Text (No VLM Visual Summary) — w/o Visual",
            kind="c1_extract_train",
            priority="core",
            datasets=("eedi",),
            c1_mode="clean_vlm",
            model_overrides={"use_visual": False},
            train_overrides={"p_drop": 0.0},
        ),
        ExperimentSpec(
            exp_id="c1_mathbert",
            suite=2,
            component="C1",
            title="Eedi MathBERT Text Encoder",
            kind="c1_extract_train",
            priority="extended",
            datasets=("eedi",),
            c1_mode="mathbert",
        ),
        ExperimentSpec(
            exp_id="c1_196_patches",
            suite=2,
            component="C1",
            title="CLIP 14x14 (196 Unpooled Patches)",
            kind="c1_extract_train",
            priority="extended",
            datasets=("eedi",),
            c1_mode="clip_196",
        ),
        ExperimentSpec(
            exp_id="c1_dinov2",
            suite=2,
            component="C1",
            title="DINOv2-Base Visual Encoder (Geometric)",
            kind="c1_extract_train",
            priority="core",
            datasets=("eedi",),
            c1_mode="dinov2",
        ),
        ExperimentSpec(
            exp_id="c1_no_letterbox",
            suite=2,
            component="C1",
            title="Direct Stretch Resize (w/o Letterbox/Alpha)",
            kind="c1_extract_train",
            priority="extended",
            datasets=("eedi",),
            c1_mode="no_letterbox",
        ),
        # C2
        ExperimentSpec("c2_mean_pool", 2, "C2", "Text Mean Pooling", "acd_v3", "core", model_overrides={"text_pool_mode": "mean"}),
        ExperimentSpec("c2_cls_pool", 2, "C2", "Text [CLS] Pooling", "acd_v3", "extended", model_overrides={"text_pool_mode": "cls"}),
        ExperimentSpec("c2_separate_qpool", 2, "C2", "Separate q_pool^q != q_pool^s", "acd_v3", "core", model_overrides={"text_pool_mode": "separate_attn"}),
        ExperimentSpec("c2_full_pma", 2, "C2", "Full Set Transformer PMA (4 heads + rFF)", "acd_v3", "extended", model_overrides={"text_pool_mode": "full_pma"}),
        ExperimentSpec("c2_wo_sol_img_gate", 2, "C2", "w/o Solution Image Gate (gate_s=0)", "acd_v3", "extended", datasets=("xes3g5m",), model_overrides={"use_sol_img_gate": False}),
        # C3
        ExperimentSpec("c3_vis_mean_pool", 2, "C3", "Visual Mean Pooling (w/o Cross-Attn)", "acd_v3", "core", model_overrides={"visual_align_mode": "mean_pool"}),
        ExperimentSpec("c3_vis_self_attn", 2, "C3", "Visual Self-Attention Pooling", "acd_v3", "extended", model_overrides={"visual_align_mode": "self_attn_pool"}),
        ExperimentSpec("c3_bidirectional_coattn", 2, "C3", "Bidirectional Co-Attention (ViLBERT-style)", "acd_v3", "extended", model_overrides={"visual_align_mode": "bidirectional"}),
        ExperimentSpec("c3_wo_patch_mask", 2, "C3", "w/o Letterbox Patch Mask M_patch_q", "acd_v3", "extended", model_overrides={"use_patch_mask": False}),
        # C4
        ExperimentSpec("c4_static_add", 2, "C4", "Static Addition (u_txt + m_img * u_cross)", "acd_v3", "core", model_overrides={"gate_mode": "static_add"}, extra_eval=("stress_test",)),
        ExperimentSpec("c4_concat_linear", 2, "C4", "Concat + Linear Gate Replacement", "acd_v3", "extended", model_overrides={"gate_mode": "concat_linear"}, extra_eval=("stress_test",)),
        ExperimentSpec("c4_gmu_pure", 2, "C4", "Pure GMU (tanh + no c_C/c_ctx)", "acd_v3", "extended", model_overrides={"gate_mode": "gmu_pure"}, extra_eval=("stress_test",)),
        ExperimentSpec("c4_wo_concept_gate", 2, "C4", "Cognitive Gate w/o c_C", "acd_v3", "extended", model_overrides={"gate_mode": "no_concept"}),
        ExperimentSpec("c4_wo_ctx_gate", 2, "C4", "Cognitive Gate w/o c_ctx", "acd_v3", "extended", model_overrides={"gate_mode": "no_ctx"}),
        ExperimentSpec("c4_pdrop_00", 2, "C4", "Visual Modality Dropout p_drop=0.0", "acd_v3", "core", train_overrides={"p_drop": 0.0}, extra_eval=("stress_test",)),
        ExperimentSpec("c4_pdrop_30", 2, "C4", "Visual Modality Dropout p_drop=0.30", "acd_v3", "extended", train_overrides={"p_drop": 0.30}, extra_eval=("stress_test",)),
    ])

    # ---- SUITE 3: Subsystem 2 (C5, C6, C7, C8) ----
    specs.extend([
        # C5
        ExperimentSpec("c5_zero_layer_semantic", 3, "C5", "0-Layer Semantic KC (No HGNN)", "acd_v3", "core", model_overrides={"concept_graph_mode": "zero_layer_semantic"}),
        ExperimentSpec("c5_random_init_hgnn", 3, "C5", "Random Init + 2-Layer HGNN", "acd_v3", "extended", model_overrides={"concept_graph_mode": "random_init_hgnn"}),
        ExperimentSpec("c5_leaf_only_hgnn", 3, "C5", "Leaf-Only Binary Hypergraph H", "acd_v3", "extended", model_overrides={"concept_graph_mode": "leaf_only_hgnn"}),
        ExperimentSpec("c5_pairwise_gcn", 3, "C5", "Pairwise Co-Occurrence GCN", "acd_v3", "core", model_overrides={"concept_graph_mode": "pairwise_gcn"}),
        ExperimentSpec("c5_hgnn_1layer", 3, "C5", "1-Layer HGNN", "acd_v3", "extended", model_overrides={"hgnn_layers": 1}),
        ExperimentSpec("c5_hgnn_3layer", 3, "C5", "3-Layer HGNN", "acd_v3", "extended", model_overrides={"hgnn_layers": 3}),
        ExperimentSpec("c5_hgnn_2layer_no_res", 3, "C5", "2-Layer HGNN w/o Residual", "acd_v3", "extended", model_overrides={"hgnn_residual": False}),
        # C6
        ExperimentSpec("c6_unanchored_concept", 3, "C6", "Unanchored Learned mu_concept", "acd_v3", "core", model_overrides={"unanchored_concept": True}, train_overrides={"lambda_sparse": 0.0}, extra_eval=("psychometric",)),
        ExperimentSpec("c6_with_bias", 3, "C6", "Difficulty Heads w/ Free Bias", "acd_v3", "extended", model_overrides={"difficulty_bias": True}, extra_eval=("psychometric",)),
        ExperimentSpec("c6_lltm_r", 3, "C6", "LLTM-R (Per-Item ID Residual epsilon_q)", "acd_v3", "core", model_overrides={"use_lltm_r_residual": True}, extra_eval=("psychometric",)),
        ExperimentSpec("c6_seed_1024", 3, "C6", "Seed Stability Check (seed=1024)", "acd_v3", "extended", train_overrides={"seed": 1024}, extra_eval=("psychometric",)),
        ExperimentSpec("c6_seed_2025", 3, "C6", "Seed Stability Check (seed=2025)", "acd_v3", "extended", train_overrides={"seed": 2025}, extra_eval=("psychometric",)),
        # C6 Unseen-Question Cold-Start Benchmark (15% held-out questions)
        ExperimentSpec("c6_cold_acd", 3, "C6", "Cold-Start 15% Unseen Split: ACD-MMKTv3", "cold_start_acd", "core", extra_eval=("cold_start",)),
        ExperimentSpec("c6_cold_lltm_r", 3, "C6", "Cold-Start 15% Unseen Split: LLTM-R", "cold_start_acd", "core", model_overrides={"use_lltm_r_residual": True}, extra_eval=("cold_start",)),
        ExperimentSpec("c6_cold_akt_id", 3, "C6", "Cold-Start 15% Unseen Split: AKT (ID-only)", "cold_start_sota", "core", baseline_name="akt_id", extra_eval=("cold_start",)),
        ExperimentSpec("c6_cold_akt_ef", 3, "C6", "Cold-Start 15% Unseen Split: AKT + Early Fusion", "cold_start_sota", "extended", baseline_name="akt_early_fusion", extra_eval=("cold_start",)),
        # C7
        ExperimentSpec("c7_nonneg_softplus", 3, "C7", "Non-Negative Visual Load (Softplus)", "acd_v3", "core", model_overrides={"visual_load_mode": "nonneg_softplus"}),
        ExperimentSpec("c7_nonneg_sigmoid", 3, "C7", "Non-Negative Visual Load (Sigmoid)", "acd_v3", "extended", model_overrides={"visual_load_mode": "nonneg_sigmoid"}),
        ExperimentSpec("c7_unbounded_linear", 3, "C7", "Unbounded Linear Visual Load", "acd_v3", "extended", model_overrides={"visual_load_mode": "unbounded_linear"}),
        ExperimentSpec("c7_wo_lambda_mod", 3, "C7", "Visual Load w/o Gate Modulation", "acd_v3", "extended", model_overrides={"visual_load_mode": "no_lambda_mod"}),
        ExperimentSpec("c7_gamma_05", 3, "C7", "Visual Load Bound gamma_vis=0.5", "acd_v3", "extended", model_overrides={"gamma_vis": 0.5}),
        ExperimentSpec("c7_gamma_20", 3, "C7", "Visual Load Bound gamma_vis=2.0", "acd_v3", "extended", model_overrides={"gamma_vis": 2.0}),
        # C8
        ExperimentSpec("c8_wo_gram_schmidt", 3, "C8", "w/o Gram-Schmidt (Use tilde_d)", "acd_v3", "core", model_overrides={"use_gram_schmidt": False, "ortho_mode": "none"}, extra_eval=("gram_schmidt",)),
        ExperimentSpec("c8_soft_cosine", 3, "C8", "Soft Cosine Orthogonality Penalty", "acd_v3", "extended", model_overrides={"use_gram_schmidt": False, "ortho_mode": "soft_cosine"}, train_overrides={"lambda_orth": 0.05}, extra_eval=("gram_schmidt",)),
        ExperimentSpec("c8_subspace_proj", 3, "C8", "KC Subspace Orthogonal Projection (r=16)", "acd_v3", "extended", model_overrides={"ortho_mode": "subspace", "subspace_rank": 16}, extra_eval=("gram_schmidt",)),
    ])

    # ---- SUITE 4: Subsystems 3 & 4 (C9, C10, C11, C12) ----
    specs.extend([
        # C9 2x2 Matrix
        ExperimentSpec("c9_no_xattn_atomic_y", 4, "C9", "No x-Attn + Atomic y (simpleKT-style)", "acd_v3", "core", model_overrides={"use_exercise_attn": False, "polluted_experience_attn": False}, extra_eval=("rep_geometry",)),
        ExperimentSpec("c9_xattn_1layer_yattn", 4, "C9", "x-Attn + 1-Layer y-Attn (AKT-style)", "acd_v3", "core", model_overrides={"use_exercise_attn": True, "polluted_experience_attn": True, "polluted_experience_layers": 1}, extra_eval=("rep_geometry",)),
        ExperimentSpec("c9_xattn_2layer_yattn", 4, "C9", "x-Attn + 2-Layer y-Attn (Deep Pollution)", "acd_v3", "extended", model_overrides={"use_exercise_attn": True, "polluted_experience_attn": True, "polluted_experience_layers": 2}, extra_eval=("rep_geometry",)),
        ExperimentSpec("c9_no_xattn_1layer_yattn", 4, "C9", "No x-Attn + 1-Layer y-Attn", "acd_v3", "extended", model_overrides={"use_exercise_attn": False, "polluted_experience_attn": True, "polluted_experience_layers": 1}, extra_eval=("rep_geometry",)),
        ExperimentSpec("c9_wo_exp_d_mod", 4, "C9", "w/o W_exp^(r) d^q in Experience Stream", "acd_v3", "extended", model_overrides={"use_exp_d_mod": False}),
        # C10
        ExperimentSpec("c10_no_decay", 4, "C10", "No Monotonic Decay (theta_decay=0)", "acd_v3", "core", model_overrides={"decay_mode": "none"}),
        ExperimentSpec("c10_step_only", 4, "C10", "Step-Only Decay (|t - tau|)", "acd_v3", "core", model_overrides={"decay_mode": "step_only"}),
        ExperimentSpec("c10_akt_context", 4, "C10", "AKT Context-Aware Distance", "acd_v3", "extended", model_overrides={"decay_mode": "akt_context"}),
        ExperimentSpec("c10_pairwise_realtime_repair", 4, "C10", "Pairwise Real-Time Ebbinghaus Repair", "acd_v3", "core", model_overrides={"decay_mode": "pairwise_realtime"}),
        # C11
        ExperimentSpec("c11_concat_mlp_ability", 4, "C11", "Ability Interaction: Concat-MLP", "acd_v3", "extended", model_overrides={"ability_interaction_mode": "concat_mlp"}),
        ExperimentSpec("c11_dot_ability", 4, "C11", "Ability Interaction: Scaled Dot-Product", "acd_v3", "extended", model_overrides={"ability_interaction_mode": "dot_product"}),
        ExperimentSpec("c11_1pl_rasch", 4, "C11", "1PL Rasch (a_q == 1.0 fixed)", "acd_v3", "core", model_overrides={"discrimination_mode": "rasch_1pl"}, extra_eval=("psychometric",)),
        ExperimentSpec("c11_1pl_scalar", 4, "C11", "1PL Shared Scalar Discrimination", "acd_v3", "extended", model_overrides={"discrimination_mode": "rasch_1pl_scalar"}, extra_eval=("psychometric",)),
        ExperimentSpec("c11_2pl_id_based", 4, "C11", "2PL ID-Based Discrimination", "acd_v3", "extended", model_overrides={"discrimination_mode": "id_2pl"}, extra_eval=("psychometric",)),
        ExperimentSpec("c11_2pl_no_floor", 4, "C11", "2PL Content-Based w/o delta_a=0.1 Floor", "acd_v3", "extended", model_overrides={"discrimination_mode": "content_2pl_no_floor"}, extra_eval=("psychometric",)),
        # C12
        ExperimentSpec("c12_blackbox_mlp", 4, "C12", "Black-Box MLP Readout (w/o 2PL-IRT)", "acd_v3", "core", model_overrides={"use_deep_irt": False}),
        ExperimentSpec("c12_query_decoupled_repair", 4, "C12", "Query-Decoupled ACD-MMKTv3 (Zero-Leak Repair)", "acd_v3", "core", model_overrides={"query_decoupled": True}, extra_eval=("monotonicity",)),
        ExperimentSpec("c12_adversarial_attention", 4, "C12", "Adversarial Attention Audit (Wiegreffe & Pinter)", "c12_adversarial", "core"),
    ])

    # ---- SUITE 5: C13 Objective & Integrated Repaired Architecture ----
    specs.extend([
        ExperimentSpec("c13_beta_00", 5, "C13", "No Difficulty Loss (beta_D=0.0)", "acd_v3", "core", train_overrides={"beta_d": 0.0}, extra_eval=("psychometric",)),
        ExperimentSpec("c13_beta_005", 5, "C13", "Low Difficulty Weight (beta_D=0.05)", "acd_v3", "extended", train_overrides={"beta_d": 0.05}, extra_eval=("psychometric",)),
        ExperimentSpec("c13_beta_050", 5, "C13", "High Difficulty Weight (beta_D=0.50)", "acd_v3", "extended", train_overrides={"beta_d": 0.50}, extra_eval=("psychometric",)),
        ExperimentSpec("c13_no_sparse", 5, "C13", "No Deviation Shrinkage (lambda_sparse=0.0)", "acd_v3", "extended", train_overrides={"lambda_sparse": 0.0}, extra_eval=("psychometric",)),
        ExperimentSpec("c13_l1_lasso", 5, "C13", "L1 Lasso Deviation Shrinkage", "acd_v3", "extended", train_overrides={"sparse_norm": "l1"}, extra_eval=("psychometric",)),
        ExperimentSpec("c13_uniform_omega", 5, "C13", "Uniform Sample Weight (omega_q=1)", "acd_v3", "extended", train_overrides={"diff_weight_mode": "unique_uniform"}, extra_eval=("psychometric",)),
        ExperimentSpec("c13_interaction_weighted_repair", 5, "C13", "Interaction-Weighted L_D Repair", "acd_v3", "core", train_overrides={"diff_weight_mode": "interaction_weighted"}, extra_eval=("psychometric",)),
        ExperimentSpec("c13_irt_target_supervision", 5, "C13", "2PL-IRT Target Supervision (b_q^IRT)", "acd_v3", "core", train_overrides={"diff_weight_mode": "irt_target_mse"}, extra_eval=("psychometric",)),
        ExperimentSpec("c13_kappa_5", 5, "C13", "Kelley Shrinkage kappa=5.0", "acd_v3", "extended", train_overrides={"kappa": 5.0}),
        ExperimentSpec("c13_kappa_30", 5, "C13", "Kelley Shrinkage kappa=30.0", "acd_v3", "extended", train_overrides={"kappa": 30.0}),
        # Integrated Repaired Architecture
        ExperimentSpec(
            exp_id="acd_mmkt_v3_repaired_full",
            suite=5,
            component="Integrated Repair",
            title="Integrated Repaired ACD-MMKTv3 (Query-Decoupled + Pairwise-RT + Interaction-L_D)",
            kind="acd_v3",
            priority="core",
            model_overrides={"query_decoupled": True, "decay_mode": "pairwise_realtime"},
            train_overrides={"diff_weight_mode": "interaction_weighted"},
            extra_eval=("psychometric", "monotonicity"),
        ),
    ])

    return specs


# ---------------------------------------------------------------------------
# C1 Clean-Text / Alternative Encoder Cache Builders (Colab GPU)
# ---------------------------------------------------------------------------

def _strip_visual_summary_text(rec: Dict[str, Any], stream: str) -> str:
    """Remove VLM-generated visual descriptions from Eedi text_q or text_s."""
    if stream == "stem":
        t = str(rec.get("text_q", ""))
        # Remove any explicit visual_summary text if appended, keep structural placeholders [VISUAL_DIAGRAM_OPTION_X]
        vis_sum = str(rec.get("stem_visual_summary", "")).strip()
        if vis_sum and vis_sum in t:
            t = t.replace(vis_sum, "")
        return re.sub(r"\s{2,}", " ", t).strip()

    # Solution stream: if generated by VLM on a visual item, strip visual appearance clauses while keeping anchor + algebraic steps
    t_s = str(rec.get("text_s", ""))
    t_s = re.sub(r"\[VISUAL_DIAGRAM_OPTION_[A-D]\]\s*[^\|\[]*", lambda m: m.group(0).split()[0] + " ", t_s)
    return re.sub(r"\s{2,}", " ", t_s).strip()


def _encode_texts_hf(texts: List[str], model_name: str, max_len: int, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
    """Encode a list of texts into [N, max_len, 768] float16 states and [N, max_len] bool masks."""
    from transformers import AutoModel, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_name)
    enc = AutoModel.from_pretrained(model_name).to(device).eval()
    all_emb, all_mask = [], []
    with torch.no_grad():
        for st in range(0, len(texts), 32):
            chunk = texts[st : st + 32]
            toks = tok(chunk, padding="max_length", truncation=True, max_length=max_len, return_tensors="pt")
            toks_dev = {k: v.to(device) for k, v in toks.items()}
            out = enc(**toks_dev).last_hidden_state.half().cpu()
            all_emb.append(out)
            all_mask.append(toks["attention_mask"].bool().cpu())
    del enc
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return torch.cat(all_emb, dim=0), torch.cat(all_mask, dim=0)


def build_c1_modified_item_bank(
    c1_mode: str,
    base_bank: Dict[str, Any],
    data_dir: str,
    cache_dir: str,
    device: torch.device,
) -> Dict[str, Any]:
    """Build or load cached C1 feature-ablation static item bank on Colab GPU."""
    os.makedirs(cache_dir, exist_ok=True)
    cache_file = os.path.join(cache_dir, f"c1_bank_{c1_mode}.pt")
    bank = {k: (v.clone() if isinstance(v, torch.Tensor) else copy.deepcopy(v)) for k, v in base_bank.items()}

    if os.path.exists(cache_file):
        override = torch.load(cache_file, map_location="cpu")
        bank.update(override)
        return bank

    override: Dict[str, Any] = {}
    if c1_mode in ("clean_vlm", "mathbert"):
        ocr_recs = {int(r["qid"]): r for r in map(json.loads, open("data/features/Eedi/ocr_texts_q.jsonl", encoding="utf-8"))}
        sol_recs = {int(r["qid"]): r for r in map(json.loads, open("data/features/Eedi/solutions_s.jsonl", encoding="utf-8"))}
        num_q = int(bank["modality_masks"].size(0))

        # Handle duplicate qid 812 -> 220 mapping if missing from jsonl
        def _get_rec(d: Dict[int, Dict], q: int) -> Dict:
            if q in d:
                return d[q]
            return d.get(220, {})

        if c1_mode == "clean_vlm":
            hf_name = "roberta-base"
            tq_list = [_strip_visual_summary_text(_get_rec(ocr_recs, q), "stem") for q in range(num_q)]
            ts_list = [_strip_visual_summary_text(_get_rec(sol_recs, q), "sol") for q in range(num_q)]
        else:
            hf_name = "tbs17/MathBERT"
            tq_list = [str(_get_rec(ocr_recs, q).get("text_q", "")) for q in range(num_q)]
            ts_list = [str(_get_rec(sol_recs, q).get("text_s", "")) for q in range(num_q)]

        e_tq, m_tq = _encode_texts_hf(tq_list, hf_name, 128, device)
        e_ts, m_ts = _encode_texts_hf(ts_list, hf_name, 160, device)
        override["acd_E_txt_q"] = e_tq
        override["acd_mask_txt_q"] = m_tq
        override["acd_E_txt_s"] = e_ts
        override["acd_mask_txt_s"] = m_ts
    else:
        # Vision encoder ablations ("clip_196", "dinov2", "no_letterbox") from raw Eedi slide images
        img_dir = "data/raw/Eedi NeurIPS 2020/data_extracted/data/images"
        if not os.path.exists(img_dir):
            raise FileNotFoundError(f"Raw Eedi image folder not found at {img_dir} for c1_mode={c1_mode}")
        from PIL import Image
        from transformers import AutoImageProcessor, AutoModel, CLIPVisionModel, CLIPImageProcessor

        num_q = int(bank["modality_masks"].size(0))
        vis_flags = bank["modality_masks"][:, 0] > 0.5
        imgs_pil = []
        vis_qids = [q for q in range(num_q) if vis_flags[q]]
        for q in vis_qids:
            # Find image matching QuestionId; fallback to 220 if duplicate
            cand = os.path.join(img_dir, f"{q}.jpg")
            if not os.path.exists(cand):
                cand = os.path.join(img_dir, f"{q}.png")
            if not os.path.exists(cand):
                cand = os.path.join(img_dir, "220.jpg")
            im = Image.open(cand).convert("RGB")
            if c1_mode == "no_letterbox":
                im = im.resize((224, 224), Image.BICUBIC)
            else:
                # Letterbox preserve aspect ratio onto white background
                w0, h0 = im.size
                scale = 224.0 / max(w0, h0)
                nw, nh = int(round(w0 * scale)), int(round(h0 * scale))
                im_r = im.resize((nw, nh), Image.BICUBIC)
                canvas = Image.new("RGB", (224, 224), (255, 255, 255))
                canvas.paste(im_r, ((224 - nw) // 2, (224 - nh) // 2))
                im = canvas
            imgs_pil.append(im)

        if c1_mode == "dinov2":
            proc = AutoImageProcessor.from_pretrained("facebook/dinov2-base")
            vis_model = AutoModel.from_pretrained("facebook/dinov2-base").to(device).eval()
            patch_dim = 49
        else:
            proc = CLIPImageProcessor.from_pretrained("openai/clip-vit-base-patch16")
            vis_model = CLIPVisionModel.from_pretrained("openai/clip-vit-base-patch16").to(device).eval()
            patch_dim = 196 if c1_mode == "clip_196" else 49

        e_img_out = torch.zeros((num_q, patch_dim, 768), dtype=torch.float16)
        with torch.no_grad():
            for st in range(0, len(imgs_pil), 32):
                batch_im = imgs_pil[st : st + 32]
                inputs = proc(images=batch_im, return_tensors="pt")
                pv = inputs["pixel_values"].to(device)
                hs = vis_model(pixel_values=pv).last_hidden_state[:, 1:, :]  # drop CLS
                if patch_dim == 49:
                    side = int(math.sqrt(hs.size(1)))
                    hs = hs.transpose(1, 2).reshape(hs.size(0), 768, side, side)
                    hs = F.adaptive_avg_pool2d(hs, (7, 7)).flatten(2).transpose(1, 2)
                e_img_out[vis_qids[st : st + 32]] = hs.half().cpu()
        del vis_model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        override["acd_E_img_q"] = e_img_out
        if c1_mode == "clip_196":
            # Expand 7x7 M_patch_q to 14x14 [948, 196]
            mp7 = bank["M_patch_q"].view(num_q, 1, 7, 7)
            override["M_patch_q"] = F.interpolate(mp7, size=(14, 14), mode="nearest").view(num_q, 196)
        elif c1_mode == "no_letterbox":
            override["M_patch_q"] = torch.zeros((num_q, 49), dtype=torch.float32)

    torch.save(override, cache_file)
    bank.update(override)
    return bank


# ---------------------------------------------------------------------------
# Extra Post-Training Diagnostics (Stress Test, Linear Probe, Stable Rank, Adv Attn)
# ---------------------------------------------------------------------------

def _run_adversarial_attention_audit(
    model: ACDMMKTv3,
    test_loader: DataLoader,
    mu_concept_prior: torch.Tensor,
    device: torch.device,
    steps: int = 80,
) -> Dict[str, Any]:
    """
    Wiegreffe & Pinter (2019) Adversarial Attention Test on Tier-4 alpha_ret:
    Trains an adversarial retriever head maximizing JSD(alpha_adv, alpha_orig) while
    minimizing |p_adv - p_orig| to test whether alternative attention distributions
    yield nearly identical predictions.
    """
    model.eval()
    model.precompute_item_bank_cache(mu_concept_prior.to(device), chunk_size=256)
    cache = {k: v.detach() for k, v in model.cached_item_properties.items() if isinstance(v, torch.Tensor)}
    model.clear_item_bank_cache()

    adv_Q = nn.Linear(model.d_model, model.d_model, bias=False).to(device)
    adv_K = nn.Linear(model.d_model, model.d_model, bias=False).to(device)
    adv_Q.load_state_dict(model.sub3.W_Q_ret.state_dict())
    adv_K.load_state_dict(model.sub3.W_K_ret.state_dict())
    opt = torch.optim.Adam(list(adv_Q.parameters()) + list(adv_K.parameters()), lr=5e-3)

    batches = []
    for b_idx, b in enumerate(test_loader):
        if b_idx >= 12:
            break
        batches.append({k: (v.to(device) if isinstance(v, torch.Tensor) else v) for k, v in b.items()})

    for _step in range(steps):
        for b in batches:
            q_seq, r_seq = b["q_seq"], b["r_seq"]
            em = b.get("eval_mask", b["loss_mask"]).bool()
            if not em.any():
                continue
            B, L = q_seq.shape
            with torch.no_grad():
                c_C = cache["c_C"][q_seq]
                d_q = cache["d_q"][q_seq]
                mu_q = cache["mu_q"][q_seq]
                tmu = cache["tilde_mu"][q_seq]
                x_seq = cache["x_q"][q_seq]
                vs, vl = cache["v_stem"][q_seq], cache["v_sol"][q_seq]
                lag = b.get("norm_delta_t_lag", b.get("delta_t_lag"))
                kc = b.get("norm_delta_t_kc", b.get("delta_t_kc"))
                v_post = b.get("post_diag_vec") if model.post_diag_mode == "diagnostic" else None
                h_orig, tx, alpha_orig = model.sub3(x_seq, c_C, mu_q, d_q, r_seq, lag, kc, v_post)
                _, p_orig, _, _ = model.sub4(h_orig, c_C, d_q, vs, vl, tmu, tx)
                y_seq = model.sub3.compute_experience_stream(c_C, mu_q, d_q, r_seq, v_post)
                V = model.sub3.W_V_ret(y_seq).view(B, L, model.sub3.num_heads, model.sub3.head_dim).transpose(1, 2)

            Q = adv_Q(tx).view(B, L, model.sub3.num_heads, model.sub3.head_dim).transpose(1, 2)
            K = adv_K(tx).view(B, L, model.sub3.num_heads, model.sub3.head_dim).transpose(1, 2)
            sc = torch.matmul(Q, K.transpose(-2, -1)) / (model.sub3.head_dim ** 0.5)
            cmask = torch.triu(torch.ones(L, L, device=device, dtype=torch.bool), diagonal=0)
            sc = sc.masked_fill(cmask.unsqueeze(0).unsqueeze(0), -1e9)
            sc_s = sc.clone()
            sc_s[:, :, 0, :] = 0.0
            aw = F.softmax(sc_s.float(), dim=-1).masked_fill(cmask.unsqueeze(0).unsqueeze(0), 0.0)
            aw[:, :, 0, :] = 0.0
            alpha_adv = aw.mean(dim=1)

            h_mh = torch.matmul(aw, V).transpose(1, 2).contiguous().view(B, L, model.d_model)
            h_adv = model.sub3.norm_h(model.sub3.out_proj(h_mh))
            _, p_adv, _, _ = model.sub4(h_adv, c_C, d_q, vs, vl, tmu, tx)

            # JSD between alpha_adv and alpha_orig on active eval steps with history >= 5
            em_long = em.clone()
            em_long[:, :5] = False
            if not em_long.any():
                continue
            p_m = alpha_orig[em_long].clamp(min=1e-8)
            q_m = alpha_adv[em_long].clamp(min=1e-8)
            m_mix = 0.5 * (p_m + q_m)
            jsd = 0.5 * ((p_m * torch.log(p_m / m_mix)).sum(-1) + (q_m * torch.log(q_m / m_mix)).sum(-1))
            pred_diff = (p_adv[em_long] - p_orig[em_long]).abs().mean()
            loss = 10.0 * pred_diff - jsd.mean()
            opt.zero_grad()
            loss.backward()
            opt.step()

    # Final measurement across held-out batches
    jsd_vals, tvd_vals, p_orig_all, p_adv_all, y_all = [], [], [], [], []
    with torch.no_grad():
        for b in batches:
            q_seq, r_seq = b["q_seq"], b["r_seq"]
            em = b.get("eval_mask", b["loss_mask"]).bool()
            B, L = q_seq.shape
            c_C, d_q, mu_q, tmu = cache["c_C"][q_seq], cache["d_q"][q_seq], cache["mu_q"][q_seq], cache["tilde_mu"][q_seq]
            x_seq, vs, vl = cache["x_q"][q_seq], cache["v_stem"][q_seq], cache["v_sol"][q_seq]
            lag, kc = b.get("norm_delta_t_lag", b.get("delta_t_lag")), b.get("norm_delta_t_kc", b.get("delta_t_kc"))
            v_post = b.get("post_diag_vec") if model.post_diag_mode == "diagnostic" else None
            h_orig, tx, alpha_orig = model.sub3(x_seq, c_C, mu_q, d_q, r_seq, lag, kc, v_post)
            _, p_orig, _, _ = model.sub4(h_orig, c_C, d_q, vs, vl, tmu, tx)
            y_seq = model.sub3.compute_experience_stream(c_C, mu_q, d_q, r_seq, v_post)
            V = model.sub3.W_V_ret(y_seq).view(B, L, model.sub3.num_heads, model.sub3.head_dim).transpose(1, 2)
            Q = adv_Q(tx).view(B, L, model.sub3.num_heads, model.sub3.head_dim).transpose(1, 2)
            K = adv_K(tx).view(B, L, model.sub3.num_heads, model.sub3.head_dim).transpose(1, 2)
            sc = torch.matmul(Q, K.transpose(-2, -1)) / (model.sub3.head_dim ** 0.5)
            cmask = torch.triu(torch.ones(L, L, device=device, dtype=torch.bool), diagonal=0)
            sc = sc.masked_fill(cmask.unsqueeze(0).unsqueeze(0), -1e9)
            sc_s = sc.clone(); sc_s[:, :, 0, :] = 0.0
            aw = F.softmax(sc_s.float(), dim=-1).masked_fill(cmask.unsqueeze(0).unsqueeze(0), 0.0); aw[:, :, 0, :] = 0.0
            alpha_adv = aw.mean(dim=1)
            h_adv = model.sub3.norm_h(model.sub3.out_proj(torch.matmul(aw, V).transpose(1, 2).contiguous().view(B, L, model.d_model)))
            _, p_adv, _, _ = model.sub4(h_adv, c_C, d_q, vs, vl, tmu, tx)

            em_long = em.clone(); em_long[:, :5] = False
            if em_long.any():
                p_m = alpha_orig[em_long].clamp(min=1e-8)
                q_m = alpha_adv[em_long].clamp(min=1e-8)
                m_mix = 0.5 * (p_m + q_m)
                jsd = 0.5 * ((p_m * torch.log(p_m / m_mix)).sum(-1) + (q_m * torch.log(q_m / m_mix)).sum(-1))
                tvd = 0.5 * (alpha_orig[em_long] - alpha_adv[em_long]).abs().sum(-1)
                jsd_vals.append(jsd.cpu().numpy())
                tvd_vals.append(tvd.cpu().numpy())
                p_orig_all.append(p_orig[em_long].cpu().numpy())
                p_adv_all.append(p_adv[em_long].cpu().numpy())
                y_all.append(r_seq[em_long].cpu().numpy())

    po = np.concatenate(p_orig_all); pa = np.concatenate(p_adv_all); yt = np.concatenate(y_all)
    m_o = compute_binary_metrics(po, yt)
    m_a = compute_binary_metrics(pa, yt)
    return {
        "orig_auc": m_o["auc"],
        "adv_auc": m_a["auc"],
        "delta_auc": float(m_a["auc"] - m_o["auc"]),
        "mean_abs_pred_diff": float(np.mean(np.abs(po - pa))),
        "mean_jsd_nats": float(np.mean(np.concatenate(jsd_vals))),
        "mean_tvd": float(np.mean(np.concatenate(tvd_vals))),
    }


def _evaluate_model_predictions(
    model: ACDMMKTv3,
    test_loader: DataLoader,
    mu_concept_prior: torch.Tensor,
    device: torch.device,
    strip_batch_modality_masks: bool = False,
) -> Tuple[np.ndarray, np.ndarray]:
    """Run deterministic inference on test_loader and return flat probs & targets."""
    model.eval()
    model.precompute_item_bank_cache(mu_concept_prior.to(device), chunk_size=256)
    preds, targets = [], []
    with torch.no_grad():
        for batch in test_loader:
            batch = {
                k: (v.to(device, non_blocking=True) if isinstance(v, torch.Tensor) else v)
                for k, v in batch.items()
                if not (strip_batch_modality_masks and k == "modality_masks")
            }
            em = batch.get("eval_mask", batch["loss_mask"]).bool()
            out = model(batch, mu_concept_prior=mu_concept_prior.to(device), use_cache=True)
            if em.any():
                preds.append(out["probs"][em].detach().float().cpu().numpy())
                targets.append(batch["r_seq"][em].detach().cpu().numpy())
    model.clear_item_bank_cache()
    return np.concatenate(preds), np.concatenate(targets)


def _run_extra_eval_hooks(
    spec: ExperimentSpec,
    model: ACDMMKTv3,
    dataset_key: str,
    data_dir: str,
    static_bank: Dict[str, Any],
    test_loader: DataLoader,
    mu_prior: torch.Tensor,
    ctx: Dict[str, Any],
    device: torch.device,
) -> Dict[str, Any]:
    """Run optional targeted diagnostics requested by spec.extra_eval."""
    extras: Dict[str, Any] = {}
    if "psychometric" in spec.extra_eval:
        irt_path = os.path.join("outputs/reports/acd_mmkt_v3/local_validation", f"{dataset_key}_fold0_offline_2pl_irt.pt")
        irt = fit_offline_2pl_irt_fold0_train(dataset_key, data_dir, int(static_bank["modality_masks"].size(0)), irt_path, device)
        model.precompute_item_bank_cache(mu_prior.to(device), chunk_size=256)
        props = model.cached_item_properties
        tmu = props["tilde_mu"].cpu().numpy()
        aq = props["a_q"].cpu().numpy()
        model.clear_item_bank_cache()

        aux = torch.load(os.path.join(data_dir, "acd_v3_aux_metadata.pt"), map_location="cpu", weights_only=False)
        nq = aux["N_q_folds"][0].numpy()
        warm = nq >= 30
        ge50 = nq >= 50
        b_irt = irt["b_q_irt"].numpy()
        a_irt = irt["a_q_irt"].numpy()
        p_res = {
            "tilde_mu_vs_b_irt_warm_spearman": safe_spearman(tmu[warm], b_irt[warm]),
            "a_q_vs_a_irt_ge50_spearman": safe_spearman(aq[ge50], a_irt[ge50]),
            "a_q_cv": float(np.std(aq) / max(np.mean(aq), 1e-8)),
            "abs_mean_delta_stem": float(np.abs(props["delta_mu_stem"].cpu().numpy().mean())),
            "abs_mean_delta_sol": float(np.abs(props["delta_mu_sol"].cpu().numpy().mean())),
        }
        if dataset_key == "eedi" and "task3_expert_pairs" in aux:
            p_res["task3"] = evaluate_task3_expert_pairs(aq, tmu, aux["task3_expert_pairs"])
        extras["psychometric"] = p_res

    if "monotonicity" in spec.extra_eval:
        max_w = None if dataset_key == "eedi" else 300
        extras["monotonicity"] = run_c12_monotonicity_audit(dataset_key, model, ctx, mu_prior, device, max_windows=max_w)

    if "gram_schmidt" in spec.extra_eval:
        model.precompute_item_bank_cache(mu_prior.to(device), chunk_size=256)
        props = {k: v.detach().cpu() for k, v in model.cached_item_properties.items() if isinstance(v, torch.Tensor)}
        model.clear_item_bank_cache()
        extras["gram_schmidt"] = run_c8_gram_schmidt_and_probe(dataset_key, model, static_bank, props, device)

    if "stress_test" in spec.extra_eval:
        mod_orig = model.bank_modality_masks.clone()
        vis_idx = torch.where(mod_orig[:, 0] > 0.5)[0]
        mod_drop = mod_orig.clone()
        mod_drop[vis_idx, 0] = 0.0
        model.bank_modality_masks.copy_(mod_drop)
        # Strip batch["modality_masks"] so ACDMMKTv3.forward respects dropped bank_modality_masks
        p_drop100, t_drop100 = _evaluate_model_predictions(
            model,
            test_loader,
            mu_prior,
            device,
            strip_batch_modality_masks=True,
        )
        model.bank_modality_masks.copy_(mod_orig)
        vm = ctx["strata"]["q_stem_image"]
        extras["stress_test_drop100"] = {
            "overall_auc": compute_binary_metrics(p_drop100, t_drop100)["auc"],
            "visual_slice_auc": compute_binary_metrics(p_drop100[vm], t_drop100[vm])["auc"],
        }

    if "rep_geometry" in spec.extra_eval:
        model.precompute_item_bank_cache(mu_prior.to(device), chunk_size=256)
        cache = model.cached_item_properties
        sr_vals, cos_vals = [], []
        with torch.no_grad():
            for b_idx, batch in enumerate(test_loader):
                if b_idx >= 4:
                    break
                batch = {k: (v.to(device) if isinstance(v, torch.Tensor) else v) for k, v in batch.items()}
                q_b = batch["q_seq"]
                v_post = batch.get("post_diag_vec") if model.post_diag_mode == "diagnostic" else None
                y_b = model.sub3.compute_experience_stream(cache["c_C"][q_b], cache["mu_q"][q_b], cache["d_q"][q_b], batch["r_seq"], v_post)
                V_b = model.sub3.W_V_ret(y_b)
                for i in range(q_b.size(0)):
                    ln = int(batch["seq_mask"][i].sum().item())
                    if ln < 20:
                        continue
                    mat = V_b[i, :ln].float()
                    nm = F.normalize(mat, p=2, dim=-1)
                    sim = torch.matmul(nm, nm.t())
                    off = ~torch.eye(ln, dtype=torch.bool, device=device)
                    cos_vals.append(float(sim[off].mean().item()))
                    sv = torch.linalg.svdvals(mat)
                    sr_vals.append(float((sv.pow(2).sum() / sv[0].pow(2).clamp(min=1e-12)).item()))
        model.clear_item_bank_cache()
        extras["rep_geometry"] = {
            "value_mean_pairwise_cosine": float(np.mean(cos_vals)),
            "value_stable_rank_mean": float(np.mean(sr_vals)),
        }

    return extras


# ---------------------------------------------------------------------------
# Single Experiment Executor (Fold 0)
# ---------------------------------------------------------------------------

def execute_single_experiment(
    spec: ExperimentSpec,
    dataset_key: str,
    profile_cfg: Dict[str, Any],
    num_epochs_override: Optional[int],
    out_root: str,
    force: bool,
    drive_backup_dir: Optional[str],
    logger: Any,
) -> Dict[str, Any]:
    """Run one Fold-0 experiment (train or evaluate), save metrics & predictions, and backup."""
    exp_dir = os.path.join(out_root, dataset_key, spec.exp_id)
    res_json_path = os.path.join(exp_dir, "result.json")
    if os.path.exists(res_json_path) and not force:
        logger.info(f"[SKIP] {dataset_key}/{spec.exp_id} already completed.")
        with open(res_json_path, "r", encoding="utf-8") as f:
            return json.load(f)

    os.makedirs(exp_dir, exist_ok=True)
    ds_cfg = load_yaml_config("configs/dataset/eedi_task34.yaml" if dataset_key == "eedi" else "configs/dataset/xes3g5m.yaml")
    tr_cfg = load_yaml_config("configs/train_acd_mmkt_v3_eedi.yaml" if dataset_key == "eedi" else "configs/train_acd_mmkt_v3.yaml")
    model_cfg = load_yaml_config("configs/model/acd_mmkt_v3.yaml")
    paths = resolve_dataset_paths(dataset_key=dataset_key, dataset_cfg=ds_cfg, train_cfg=tr_cfg)
    data_dir = paths["data_dir"]

    # Resolve profile & overrides
    tr_merged = copy.deepcopy(tr_cfg)
    for k, v in profile_cfg.items():
        tr_merged[k] = v
    for k, v in spec.train_overrides.items():
        tr_merged[k] = v
    if num_epochs_override is not None:
        tr_merged["num_epochs"] = num_epochs_override

    seed = int(tr_merged.get("seed", 42))
    set_seed(seed)

    device_str = str(tr_merged.get("device", "cuda:0" if torch.cuda.is_available() else "cpu"))
    device = torch.device(device_str)
    precision = str(tr_merged.get("precision", "amp_fp16" if device.type == "cuda" else "fp32"))
    batch_size = int(tr_merged.get("batch_size", 64))
    test_batch_size = int(tr_merged.get("test_batch_size", 128))
    num_workers = int(tr_merged.get("num_workers", 2))
    grad_accum = int(tr_merged.get("grad_accum_steps", 1))
    num_epochs = int(tr_merged.get("num_epochs", 50))
    p_drop = float(tr_merged.get("p_drop", 0.15))

    post_diag_mode = spec.model_overrides.get("post_diag_mode", tr_merged.get("post_diag_mode", "none"))
    num_questions = int(ds_cfg.get("num_questions", 7652))
    num_kcs = int(ds_cfg.get("num_kcs", 1175))

    # Handle C12 Adversarial Attention Audit directly on existing Fold-0 Full checkpoint
    if spec.kind == "c12_adversarial":
        static_bank = load_static_item_bank_for_dataset(dataset_key, data_dir, model_type="acd_mmkt_v3")
        _, _, test_loader, _ = get_dataloaders_for_dataset(
            dataset_key, data_dir, val_fold=0, model_type="acd_mmkt_v3",
            batch_size=batch_size, test_batch_size=test_batch_size, p_drop=0.0, num_workers=num_workers,
        )
        aux = load_acd_v3_fold_metadata(data_dir, val_fold=0, num_questions=num_questions)
        ckpt_root = f"outputs/checkpoints/acd_mmkt_v3/{dataset_key}"
        f0_ckpt = os.path.join(ckpt_root, "acd_mmkt_v3_full_5fold/acd_mmkt_v3_fold0/best_model.pt")
        f0_model, _ = load_trained_acd_v3(f0_ckpt, static_bank, device)
        adv_res = _run_adversarial_attention_audit(f0_model, test_loader, aux["mu_concept_prior"], device)
        payload = {"exp_id": spec.exp_id, "suite": spec.suite, "component": spec.component, "title": spec.title, "dataset": dataset_key, "adversarial_attention": adv_res}
        with open(res_json_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
        del f0_model
        return payload

    # Load DataLoaders & Static Bank
    train_loader, val_loader, test_loader, static_bank = get_dataloaders_for_dataset(
        dataset_key=dataset_key,
        data_dir=data_dir,
        val_fold=0,
        model_type="acd_mmkt_v3",
        batch_size=batch_size,
        test_batch_size=test_batch_size,
        p_drop=p_drop,
        test_stride=int(tr_merged.get("test_stride", 100)),
        num_workers=num_workers,
    )

    if spec.kind == "c1_extract_train" and spec.c1_mode is not None:
        c1_cache_dir = os.path.join(out_root, "_c1_cache", dataset_key)
        static_bank = build_c1_modified_item_bank(spec.c1_mode, static_bank, data_dir, c1_cache_dir, device)

    # Cold-Start 15% Unseen-Question Split handling (C6)
    heldout_q_mask_item = np.zeros(num_questions, dtype=bool)
    if spec.kind in ("cold_start_acd", "cold_start_sota"):
        rng = np.random.default_rng(42)
        heldout_qs = rng.choice(num_questions, size=max(1, int(0.15 * num_questions)), replace=False)
        heldout_q_mask_item[heldout_qs] = True
        heldout_t = torch.tensor(heldout_q_mask_item, dtype=torch.bool)
        seen_candidates = np.where(~heldout_q_mask_item)[0]
        first_seen_q = int(seen_candidates[0]) if len(seen_candidates) > 0 else 0
        # Strictly exclude held-out items from appearing in train & val sequences (IDs, responses, and masks)
        for loader_obj in (train_loader, val_loader):
            ds = loader_obj.dataset
            q_tensor = ds.seq_data["q_seq"].clone()
            is_held = heldout_t[q_tensor]
            q_tensor[is_held] = first_seen_q
            ds.seq_data["q_seq"] = q_tensor

            r_tensor = ds.seq_data["r_seq"].clone()
            r_tensor[is_held] = 0
            ds.seq_data["r_seq"] = r_tensor

            if "post_diag_vec" in ds.seq_data and ds.seq_data["post_diag_vec"] is not None:
                pv = ds.seq_data["post_diag_vec"].clone()
                if pv.ndim == 4:
                    pv[:, is_held, :] = 0.0
                else:
                    pv[is_held, :] = 0.0
                ds.seq_data["post_diag_vec"] = pv

            ds.seq_data["seq_mask"] = ds.seq_data["seq_mask"] & (~is_held)
            ds.loss_mask = ds.loss_mask & (~is_held)
            ds.custom_eval_mask = ds.custom_eval_mask & (~is_held)

    # SOTA Baseline Branch
    if spec.kind in ("sota_baseline", "cold_start_sota"):
        assert spec.baseline_name is not None
        model = build_sota_baseline(
            spec.baseline_name,
            num_questions=num_questions,
            num_kcs=num_kcs,
            d_model=int(model_cfg.get("d_model", 128)),
            dropout=float(model_cfg.get("dropout", 0.15)),
            max_seq_len=int(model_cfg.get("max_seq_len", 200)),
            static_item_bank=static_bank,
        )
        n_params = int(sum(p.numel() for p in model.parameters() if p.requires_grad))
        trainer = SOTABaselineTrainer(
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            test_loader=test_loader,
            lr=float(tr_merged.get("lr", 1e-3)),
            weight_decay=float(tr_merged.get("weight_decay", 1e-4)),
            patience=int(tr_merged.get("patience", 10)),
            device=device,
            precision=precision,
            grad_accum_steps=grad_accum,
            save_dir=exp_dir,
            logger=logger,
        )
        tr_res = trainer.train(num_epochs=num_epochs)
        preds = np.load(os.path.join(exp_dir, "test_predictions.npy"))
        targets = np.load(os.path.join(exp_dir, "test_targets.npy"))
        ctx = build_aligned_test_context(dataset_key, data_dir)
        bm = compute_binary_metrics(preds, targets)
        bm["student_macro_auc"] = student_macro_auc(preds, targets, ctx["student_index"])["macro_auc"]

        extra = {}
        if spec.kind == "cold_start_sota":
            unseen_eval = heldout_q_mask_item[ctx["q_ids"]]
            extra["cold_start_unseen_auc"] = compute_binary_metrics(preds[unseen_eval], targets[unseen_eval])["auc"]
            extra["cold_start_seen_auc"] = compute_binary_metrics(preds[~unseen_eval], targets[~unseen_eval])["auc"]

        payload = {
            "exp_id": spec.exp_id,
            "suite": spec.suite,
            "component": spec.component,
            "title": spec.title,
            "dataset": dataset_key,
            "num_params": n_params,
            "best_epoch": tr_res["best_epoch"],
            "best_val_auc": tr_res["best_val_auc"],
            "total_time_mins": tr_res["total_time_mins"],
            "test_metrics": bm,
            "extra": extra,
        }
        with open(res_json_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
        if drive_backup_dir:
            shutil.copytree(exp_dir, os.path.join(drive_backup_dir, dataset_key, spec.exp_id), dirs_exist_ok=True)
        del model, trainer
        gc.collect()
        return payload

    # ACD-MMKTv3 Variant Branch
    item_bank_meta = train_loader.dataset.get_static_item_bank()
    n_q = item_bank_meta.get("N_q")
    d_q = item_bank_meta.get("D_q")
    omega_q = item_bank_meta.get("omega_q")
    mu_concept_prior = item_bank_meta.get("mu_concept")

    m_kwargs = {
        "d_raw_txt": int(model_cfg.get("d_raw_txt", 768)),
        "d_raw_img": int(model_cfg.get("d_raw_img", 768)),
        "d_model": int(model_cfg.get("d_model", 128)),
        "num_heads": int(model_cfg.get("num_heads", 4)),
        "max_seq_len": int(model_cfg.get("max_seq_len", 200)),
        "dropout": float(model_cfg.get("dropout", 0.15)),
        "p_drop": p_drop,
        "hgnn_layers": int(model_cfg.get("hgnn_layers", 2)),
        "gamma_vis": float(model_cfg.get("gamma_vis", 1.5)),
        "delta_a": float(model_cfg.get("delta_a", 0.1)),
        "post_diag_mode": post_diag_mode,
    }
    m_kwargs.update(spec.model_overrides)
    model = ACDMMKTv3(static_item_bank=static_bank, **m_kwargs)
    n_params = int(sum(p.numel() for p in model.parameters() if p.requires_grad))

    b_q_irt_tensor = None
    if tr_merged.get("diff_weight_mode") == "irt_target_mse":
        irt_path = os.path.join("outputs/reports/acd_mmkt_v3/local_validation", f"{dataset_key}_fold0_offline_2pl_irt.pt")
        irt_fit = fit_offline_2pl_irt_fold0_train(dataset_key, data_dir, num_questions, irt_path, device)
        b_q_irt_tensor = irt_fit["b_q_irt"]

    trainer = ACDMMKTv3Trainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        test_loader=test_loader,
        n_q=n_q,
        d_q=d_q,
        omega_q=omega_q,
        mu_concept_prior=mu_concept_prior,
        lr=float(tr_merged.get("lr", 1e-3)),
        weight_decay=float(tr_merged.get("weight_decay", 1e-4)),
        max_grad_norm=float(tr_merged.get("max_grad_norm", 1.0)),
        patience=int(tr_merged.get("patience", 10)),
        device=device,
        precision=precision,
        grad_accum_steps=grad_accum,
        save_dir=exp_dir,
        val_fold=0,
        model_cfg=m_kwargs,
        beta_d=float(tr_merged.get("beta_d", 0.20)),
        lambda_sparse=float(tr_merged.get("lambda_sparse", 0.01)),
        kappa=float(tr_merged.get("kappa", 10.0)),
        diff_weight_mode=str(tr_merged.get("diff_weight_mode", "unique_kelley")),
        sparse_norm=str(tr_merged.get("sparse_norm", "l2")),
        lambda_orth=float(tr_merged.get("lambda_orth", 0.0)),
        b_q_irt=b_q_irt_tensor,
        logger=logger,
    )
    tr_res = trainer.train(num_epochs=num_epochs)

    # Load best weights for test prediction dump + extra diagnostics
    ckpt = torch.load(os.path.join(exp_dir, "best_model.pt"), map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    preds, targets = _evaluate_model_predictions(model, test_loader, mu_concept_prior, device)
    np.save(os.path.join(exp_dir, "test_predictions.npy"), preds)
    np.save(os.path.join(exp_dir, "test_targets.npy"), targets)

    ctx = build_aligned_test_context(dataset_key, data_dir)
    bm = compute_binary_metrics(preds, targets)
    bm["student_macro_auc"] = student_macro_auc(preds, targets, ctx["student_index"])["macro_auc"]

    # Targeted slice metrics
    slice_aucs = {}
    for skey in ("q_stem_image", "q_text_only", "freq_rare_le10", "multi_kc", "long_gap_1d", "long_gap_7d", "kc_first_exposure", "after_dom_misconception", "after_overconfident_error"):
        if skey in ctx["strata"]:
            sm = ctx["strata"][skey]
            if np.sum(sm) >= 20 and len(np.unique(targets[sm])) == 2:
                slice_aucs[skey] = compute_binary_metrics(preds[sm], targets[sm])["auc"]

    extra = _run_extra_eval_hooks(spec, model, dataset_key, data_dir, static_bank, test_loader, mu_concept_prior, ctx, device)
    if spec.kind == "cold_start_acd":
        unseen_eval = heldout_q_mask_item[ctx["q_ids"]]
        extra["cold_start_unseen_auc"] = compute_binary_metrics(preds[unseen_eval], targets[unseen_eval])["auc"]
        extra["cold_start_seen_auc"] = compute_binary_metrics(preds[~unseen_eval], targets[~unseen_eval])["auc"]

    payload = {
        "exp_id": spec.exp_id,
        "suite": spec.suite,
        "component": spec.component,
        "title": spec.title,
        "dataset": dataset_key,
        "num_params": n_params,
        "best_epoch": tr_res["best_epoch"],
        "best_val_auc": tr_res["best_val_auc"],
        "total_time_mins": tr_res["total_time_mins"],
        "test_metrics": bm,
        "slice_aucs": slice_aucs,
        "extra": extra,
    }
    with open(res_json_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    if drive_backup_dir:
        shutil.copytree(exp_dir, os.path.join(drive_backup_dir, dataset_key, spec.exp_id), dirs_exist_ok=True)

    del model, trainer, static_bank
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return payload


def reaudit_existing_experiment(
    spec: ExperimentSpec,
    dataset_key: str,
    profile_cfg: Dict[str, Any],
    out_root: str,
    drive_backup_dir: Optional[str],
    reaudit_hooks: Optional[Tuple[str, ...]],
    logger: Any,
) -> Dict[str, Any]:
    """
    Reload a previously trained Fold-0 checkpoint and re-run extra audit hooks
    (e.g. monotonicity, stress_test) without retraining, updating result.json.
    """
    exp_dir = os.path.join(out_root, dataset_key, spec.exp_id)
    res_json_path = os.path.join(exp_dir, "result.json")
    ckpt_path = os.path.join(exp_dir, "best_model.pt")
    if not os.path.exists(res_json_path):
        raise FileNotFoundError(f"Missing result.json for --reaudit-only at {res_json_path}")
    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(f"Missing best_model.pt for --reaudit-only at {ckpt_path}")

    with open(res_json_path, "r", encoding="utf-8") as f:
        payload = json.load(f)

    target_hooks = tuple(
        h for h in spec.extra_eval
        if (reaudit_hooks is None or h in reaudit_hooks)
    )
    if not target_hooks:
        logger.info(f"[REAUDIT-SKIP] {dataset_key}/{spec.exp_id}: no matching extra_eval hooks ({reaudit_hooks}).")
        return payload

    ds_cfg = load_yaml_config("configs/dataset/eedi_task34.yaml" if dataset_key == "eedi" else "configs/dataset/xes3g5m.yaml")
    tr_cfg = load_yaml_config("configs/train_acd_mmkt_v3_eedi.yaml" if dataset_key == "eedi" else "configs/train_acd_mmkt_v3.yaml")
    model_cfg = load_yaml_config("configs/model/acd_mmkt_v3.yaml")
    paths = resolve_dataset_paths(dataset_key=dataset_key, dataset_cfg=ds_cfg, train_cfg=tr_cfg)
    data_dir = paths["data_dir"]

    tr_merged = copy.deepcopy(tr_cfg)
    for k, v in profile_cfg.items():
        tr_merged[k] = v
    for k, v in spec.train_overrides.items():
        tr_merged[k] = v

    device_str = str(tr_merged.get("device", "cuda:0" if torch.cuda.is_available() else "cpu"))
    device = torch.device(device_str)
    num_questions = int(ds_cfg.get("num_questions", 7652))
    post_diag_mode = spec.model_overrides.get("post_diag_mode", tr_merged.get("post_diag_mode", "none"))

    static_bank = load_static_item_bank_for_dataset(dataset_key, data_dir, model_type="acd_mmkt_v3")
    aux = load_acd_v3_fold_metadata(data_dir, val_fold=0, num_questions=num_questions)
    ctx = build_aligned_test_context(dataset_key, data_dir)

    need_loader = any(h in ("stress_test", "rep_geometry") for h in target_hooks)
    test_loader = None
    if need_loader:
        _, _, test_loader, _ = get_dataloaders_for_dataset(
            dataset_key=dataset_key,
            data_dir=data_dir,
            val_fold=0,
            model_type="acd_mmkt_v3",
            batch_size=int(tr_merged.get("batch_size", 64)),
            test_batch_size=int(tr_merged.get("test_batch_size", 128)),
            p_drop=0.0,
            test_stride=int(tr_merged.get("test_stride", 100)),
            num_workers=int(tr_merged.get("num_workers", 2)),
        )

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    ckpt_mcfg = ckpt.get("model_cfg", {})
    valid_init_params = set(inspect.signature(ACDMMKTv3.__init__).parameters.keys()) - {"self", "static_item_bank"}

    m_kwargs: Dict[str, Any] = {
        "d_raw_txt": int(model_cfg.get("d_raw_txt", 768)),
        "d_raw_img": int(model_cfg.get("d_raw_img", 768)),
        "d_model": int(model_cfg.get("d_model", 128)),
        "num_heads": int(model_cfg.get("num_heads", 4)),
        "max_seq_len": int(model_cfg.get("max_seq_len", 200)),
        "dropout": float(model_cfg.get("dropout", 0.15)),
        "p_drop": float(tr_merged.get("p_drop", 0.15)),
        "hgnn_layers": int(model_cfg.get("hgnn_layers", 2)),
        "gamma_vis": float(model_cfg.get("gamma_vis", 1.5)),
        "delta_a": float(model_cfg.get("delta_a", 0.1)),
        "post_diag_mode": post_diag_mode,
    }
    m_kwargs.update(spec.model_overrides)
    for k, v in ckpt_mcfg.items():
        mapped_k = "p_drop" if k == "p_visual_drop" else k
        if mapped_k in valid_init_params:
            m_kwargs[mapped_k] = v

    model = ACDMMKTv3(static_item_bank=static_bank, **m_kwargs)
    model.load_state_dict(ckpt["model_state_dict"], strict=True)
    model.to(device)
    model.eval()

    spec_eval = replace(spec, extra_eval=target_hooks)
    new_extras = _run_extra_eval_hooks(
        spec_eval,
        model,
        dataset_key,
        data_dir,
        static_bank,
        test_loader,
        aux["mu_concept_prior"],
        ctx,
        device,
    )
    payload.setdefault("extra", {}).update(new_extras)

    with open(res_json_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    if "monotonicity" in new_extras:
        mn = new_extras["monotonicity"]
        logger.info(
            f"[REAUDIT {dataset_key}/{spec.exp_id}] Monotonicity: "
            f"viol={mn['dphat_dmu_gt_0_violation_rate_pct']:.4f}%, "
            f"|dtheta/dmu|_mean={mn['dtheta_dmu_abs_mean']:.6f}, "
            f"max={mn['dtheta_dmu_abs_max']:.6f}, cf={mn['counterfactual_violation_rates_pct']}"
        )
    if "stress_test_drop100" in new_extras:
        st = new_extras["stress_test_drop100"]
        logger.info(
            f"[REAUDIT {dataset_key}/{spec.exp_id}] Stress-Test Drop100: "
            f"overall_auc={st['overall_auc']:.4f}, visual_slice_auc={st['visual_slice_auc']:.4f}"
        )

    if drive_backup_dir:
        dst_dir = os.path.join(drive_backup_dir, dataset_key, spec.exp_id)
        os.makedirs(dst_dir, exist_ok=True)
        shutil.copy2(res_json_path, os.path.join(dst_dir, "result.json"))

    del model, static_bank
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return payload


# ---------------------------------------------------------------------------
# Suite 6: Master Markdown Synthesizer
# ---------------------------------------------------------------------------

def synthesize_colab_markdown_report(
    datasets: List[str],
    out_root: str,
    report_md_path: str = "outputs/reports/acd_mmkt_v3/acd_mmkt_v3_colab_fold0_validation_results.md",
    report_json_path: str = "outputs/reports/acd_mmkt_v3/acd_mmkt_v3_colab_fold0_validation_results.json",
) -> None:
    """
    Aggregate all completed Fold-0 Colab experiments, run Student-Clustered Bootstrap
    + DeLong + Holm-Bonferroni against Fold-0 Full reference, and export a clean
    Markdown file ready to merge back into the repository.
    """
    lines = [
        "# Kết Quả Kiểm Định Huấn Luyện Fold-0 Trên Google Colab — ACD-MMKTv3",
        "",
        "Tài liệu này tổng hợp tự động toàn bộ kết quả huấn luyện và đánh giá lại trên **Fold 0** cho cả **Eedi** và **XES3G5M**, kèm kiểm định ghép cặp phân cụm học sinh (**Student-Clustered Paired Bootstrap 2,000 lần**, **DeLong** và hiệu chỉnh **Holm–Bonferroni**).",
        "",
    ]
    master_json: Dict[str, Any] = {}

    for ds in datasets:
        data_dir = "data/processed/Eedi" if ds == "eedi" else "data/processed/XES3G5M"
        ckpt_root = f"outputs/checkpoints/acd_mmkt_v3/{ds}"
        ctx = build_aligned_test_context(ds, data_dir)
        targets = ctx["targets"]
        student_idx = ctx["student_index"]

        ds_dir = os.path.join(out_root, ds)
        if not os.path.exists(ds_dir):
            continue

        # Load Fold-0 Full reference predictions
        ref_pred_path = os.path.join(ckpt_root, "acd_mmkt_v3_full_5fold/acd_mmkt_v3_fold0/test_predictions.npy")
        ref_preds = np.load(ref_pred_path).astype(np.float64) if os.path.exists(ref_pred_path) else None
        ref_metrics = compute_binary_metrics(ref_preds, targets) if ref_preds is not None else None

        exp_records = {}
        pred_map: Dict[str, np.ndarray] = {}
        point_map: Dict[str, Dict[str, float]] = {}
        if ref_preds is not None and ref_metrics is not None:
            pred_map["ref_full"] = ref_preds
            point_map["ref_full"] = ref_metrics

        for sub in sorted(os.listdir(ds_dir)):
            rj = os.path.join(ds_dir, sub, "result.json")
            if not os.path.exists(rj):
                continue
            with open(rj, "r", encoding="utf-8") as f:
                rec = json.load(f)
            exp_records[sub] = rec
            pp = os.path.join(ds_dir, sub, "test_predictions.npy")
            if os.path.exists(pp) and "test_metrics" in rec:
                pred_map[sub] = np.load(pp).astype(np.float64)
                point_map[sub] = rec["test_metrics"]

        # Pairwise Bootstrap & DeLong vs ref_full
        vs_ref: Dict[str, Dict[str, Any]] = {}
        if "ref_full" in pred_map and len(pred_map) > 1:
            boot = StudentClusterBootstrap(pred_map, targets, student_idx, num_replicates=2000, seed=2026)
            reps = boot.run()
            bsum = boot.summarize(reps, point_map, alpha=0.05)
            dl = delong_pairwise_tests(pred_map, targets)
            p_boot_raw, p_dl_raw = {}, {}
            for k in pred_map:
                if k == "ref_full":
                    continue
                pk = f"ref_full__vs__{k}"
                if pk in bsum["pairwise"]:
                    row = bsum["pairwise"][pk]
                    d_row = dl[pk]
                    p_boot_raw[k] = float(row["p_value_auc"])
                    p_dl_raw[k] = float(d_row["p_value"])
                    vs_ref[k] = {
                        "delta_auc": float(point_map[k]["auc"] - point_map["ref_full"]["auc"]),
                        "ci95_low": float(-row["delta_auc_ci_high"]),
                        "ci95_high": float(-row["delta_auc_ci_low"]),
                        "p_boot": float(row["p_value_auc"]),
                        "p_delong": float(d_row["p_value"]),
                    }
            hb_b = holm_bonferroni(p_boot_raw)
            hb_d = holm_bonferroni(p_dl_raw)
            for k in vs_ref:
                vs_ref[k]["p_boot_holm"] = float(hb_b[k])
                vs_ref[k]["p_delong_holm"] = float(hb_d[k])

        master_json[ds] = {"ref_metrics": ref_metrics, "experiments": exp_records, "vs_ref": vs_ref}

        lines.append(f"## Tập dữ liệu: {ds.upper()} (Fold 0)")
        lines.append("")
        if ref_metrics:
            lines.append(f"- **Mốc tham chiếu Full ACD-MMKTv3 (Fold 0):** AUC = `{ref_metrics['auc']:.4f}`, ACC = `{ref_metrics['acc']*100:.2f}%`, Brier = `{ref_metrics['brier']:.4f}`, LogLoss = `{ref_metrics['log_loss']:.4f}`, ECE = `{ref_metrics['ece']:.4f}`.")
            lines.append("")

        lines.append("| Suite | Thành phần | Mã thí nghiệm | Tham số | AUC | ACC (%) | Brier | LogLoss | ECE | ΔAUC vs Full [95% CI] | p_boot (Holm) | p_DeLong (Holm) |")
        lines.append("| :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")

        for exp_id, rec in sorted(exp_records.items(), key=lambda kv: (kv[1].get("suite", 99), kv[0])):
            if "test_metrics" not in rec:
                continue
            tm = rec["test_metrics"]
            vr = vs_ref.get(exp_id, {})
            d_str = f"{vr['delta_auc']:+.4f} [{vr['ci95_low']:+.4f}, {vr['ci95_high']:+.4f}]" if vr else "—"
            pb_str = f"{vr['p_boot_holm']:.3e}" if vr else "—"
            pd_str = f"{vr['p_delong_holm']:.3e}" if vr else "—"
            lines.append(
                f"| {rec.get('suite')} | {rec.get('component')} | `{exp_id}` | {rec.get('num_params', 0):,} | "
                f"{tm['auc']:.4f} | {tm['acc']*100:.2f}% | {tm['brier']:.4f} | {tm['log_loss']:.4f} | {tm['ece']:.4f} | "
                f"{d_str} | {pb_str} | {pd_str} |"
            )
        lines.append("")

        # Extra Diagnostics Summary (Cold-start, Monotonicity, Psychometrics, Adv Attention)
        lines.append(f"### Chẩn đoán Chuyên biệt Trên {ds.upper()} (Fold 0)")
        lines.append("")
        for exp_id, rec in sorted(exp_records.items()):
            ex = rec.get("extra", {})
            adv = rec.get("adversarial_attention")
            sl = rec.get("slice_aucs", {})
            if adv:
                lines.append(f"- **`{exp_id}` (Adversarial Attention):** Orig AUC = `{adv['orig_auc']:.4f}` vs Adv AUC = `{adv['adv_auc']:.4f}` (`{adv['delta_auc']:+.4f}`), Mean JSD = `{adv['mean_jsd_nats']:.4f}` nats, TVD = `{adv['mean_tvd']:.4f}`.")
            if "cold_start_unseen_auc" in ex:
                lines.append(f"- **`{exp_id}` (15% Unseen Cold-Start):** Unseen AUC = `{ex['cold_start_unseen_auc']:.4f}`, Seen AUC = `{ex['cold_start_seen_auc']:.4f}`.")
            if "monotonicity" in ex:
                mn = ex["monotonicity"]
                lines.append(f"- **`{exp_id}` (Monotonicity):** Violation rate = `{mn['dphat_dmu_gt_0_violation_rate_pct']:.4f}%`, |d(theta)/d(mu)| mean = `{mn['dtheta_dmu_abs_mean']:.6f}`.")
            if "psychometric" in ex:
                ps = ex["psychometric"]
                lines.append(f"- **`{exp_id}` (Psychometric):** rho(tilde_mu, b_IRT) = `{ps['tilde_mu_vs_b_irt_warm_spearman']['rho']:.4f}`, rho(a_q, a_IRT) = `{ps['a_q_vs_a_irt_ge50_spearman']['rho']:.4f}`, CV(a_q) = `{ps['a_q_cv']:.4f}`.")
            if "gram_schmidt" in ex:
                gs = ex["gram_schmidt"]
                lines.append(f"- **`{exp_id}` (Gram-Schmidt):** Pre-GS |cos| = `{gs['cos_abs_pre_gs']['mean']:.4f}`, Post-GS |cos| = `{gs['cos_abs_post_gs']['mean']:.6f}`, Probe Acc (d_q -> KC) = `{gs['linear_probes']['leaf_kc']['from_d_q_post_gs']['acc']:.4f}`.")
            if "stress_test_drop100" in ex:
                st = ex["stress_test_drop100"]
                lines.append(f"- **`{exp_id}` (100% Visual Drop Stress):** Overall AUC = `{st['overall_auc']:.4f}`, Visual Slice AUC = `{st['visual_slice_auc']:.4f}`.")
            if sl:
                sl_fmt = ", ".join(f"{k}={v:.4f}" for k, v in sl.items())
                lines.append(f"- **`{exp_id}` (Targeted Slices):** {sl_fmt}")
        lines.append("")

    os.makedirs(os.path.dirname(report_md_path), exist_ok=True)
    with open(report_md_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    with open(report_json_path, "w", encoding="utf-8") as f:
        json.dump(master_json, f, indent=2)
    print(f"Synthesized Colab Fold-0 Validation Report -> {report_md_path}")


# ---------------------------------------------------------------------------
# CLI Entry Point
# ---------------------------------------------------------------------------

def parse_args():
    parser = argparse.ArgumentParser(description="Colab Fold-0 Comprehensive Validation Orchestrator for ACD-MMKTv3.")
    parser.add_argument("--dataset", type=str, choices=["eedi", "xes3g5m", "both"], default="both")
    parser.add_argument("--suite", type=str, choices=["1", "2", "3", "4", "5", "6", "all"], default="all")
    parser.add_argument("--priority", type=str, choices=["core", "full"], default="core")
    parser.add_argument("--exp-ids", type=str, default=None, help="Comma-separated list of exp_id to run selectively.")
    parser.add_argument("--reaudit-only", action="store_true", help="Reload saved best_model.pt and re-run extra_eval hooks without retraining.")
    parser.add_argument("--reaudit-hooks", type=str, default=None, help="Comma-separated subset of extra_eval hooks for --reaudit-only (e.g. monotonicity,stress_test).")
    parser.add_argument("--profile", type=str, default="colab_t4")
    parser.add_argument("--num-epochs", type=int, default=None)
    parser.add_argument("--out-root", type=str, default="outputs/checkpoints/acd_mmkt_v3/colab_fold0_validation")
    parser.add_argument("--drive-backup-dir", type=str, default=None)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    datasets = ["eedi", "xes3g5m"] if args.dataset == "both" else [args.dataset]
    catalog = build_experiment_catalog()
    logger = get_logger("colab_fold0_val")

    # Resolve profile settings from train yaml
    ref_cfg = load_yaml_config("configs/train_acd_mmkt_v3_eedi.yaml")
    prof_cfg = ref_cfg.get("profiles", {}).get(args.profile, {})

    reaudit_hooks: Optional[Tuple[str, ...]] = None
    if args.reaudit_hooks:
        reaudit_hooks = tuple(h.strip() for h in args.reaudit_hooks.split(",") if h.strip())

    if args.exp_ids:
        requested = [x.strip() for x in args.exp_ids.split(",") if x.strip()]
        catalog_ids = {sp.exp_id for sp in catalog}
        unknown = [x for x in requested if x not in catalog_ids]
        if unknown:
            raise ValueError(f"Unknown exp_id(s) in --exp-ids: {unknown}")
        requested_set = set(requested)
        selected_specs = [sp for sp in catalog if sp.exp_id in requested_set]
    else:
        selected_suites = {1, 2, 3, 4, 5} if args.suite == "all" else ({int(args.suite)} if args.suite != "6" else set())
        selected_specs = [
            sp for sp in catalog
            if sp.suite in selected_suites and (args.priority == "full" or sp.priority == "core")
        ]

    if args.dry_run:
        mode_str = "reaudit_only" if args.reaudit_only else ("selective" if args.exp_ids else args.priority)
        print(f"=== DRY RUN (dataset={args.dataset}, suite={args.suite}, mode={mode_str}, profile={args.profile}, hooks={reaudit_hooks}) ===")
        total_runs = 0
        for ds in datasets:
            ds_specs = [sp for sp in selected_specs if ds in sp.datasets]
            print(f"\n[{ds.upper()}] {len(ds_specs)} scheduled experiments:")
            for sp in ds_specs:
                print(f"  - Suite {sp.suite} | {sp.component:14s} | {sp.exp_id:34s} | {sp.priority:8s} | {sp.title}")
            total_runs += len(ds_specs)
        print(f"\nTotal scheduled Fold-0 runs: {total_runs}")
        return

    for ds in datasets:
        ds_specs = [sp for sp in selected_specs if ds in sp.datasets]
        for idx, sp in enumerate(ds_specs, 1):
            if args.reaudit_only:
                logger.info(f"[{ds.upper()} {idx}/{len(ds_specs)}] Re-auditing {sp.exp_id}: {sp.title}")
                reaudit_existing_experiment(
                    spec=sp,
                    dataset_key=ds,
                    profile_cfg=prof_cfg,
                    out_root=args.out_root,
                    drive_backup_dir=args.drive_backup_dir,
                    reaudit_hooks=reaudit_hooks,
                    logger=logger,
                )
            else:
                logger.info(f"[{ds.upper()} {idx}/{len(ds_specs)}] Starting {sp.exp_id}: {sp.title}")
                execute_single_experiment(
                    spec=sp,
                    dataset_key=ds,
                    profile_cfg=prof_cfg,
                    num_epochs_override=args.num_epochs,
                    out_root=args.out_root,
                    force=args.force,
                    drive_backup_dir=args.drive_backup_dir,
                    logger=logger,
                )

    if not args.exp_ids and not args.reaudit_only and args.suite in ("6", "all"):
        synthesize_colab_markdown_report(datasets=datasets, out_root=args.out_root)
        if args.drive_backup_dir:
            for fname in ("acd_mmkt_v3_colab_fold0_validation_results.md", "acd_mmkt_v3_colab_fold0_validation_results.json"):
                src = os.path.join("outputs/reports/acd_mmkt_v3", fname)
                if os.path.exists(src):
                    shutil.copy2(src, os.path.join(args.drive_backup_dir, fname))


if __name__ == "__main__":
    main()
