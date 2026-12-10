"""
Generate Publication-Grade Figures for the Content- & Trajectory-Grounded
Evidence Plausibility Audit of ACD-MMKTv3 vs ACD-MMKTv3.1.

Reads JSON audit artifacts from outputs/reports/evidence_audit/ and extracts
live 7x7 A_cross_q attention overlays on actual 224x224 PNGs to render:
  1. fig1_tier3_text_token_taxonomy.png
  2. fig2_tier3_visual_diagnostics.png
  3. fig3_eedi_visual_heatmap_cases.png
  4. fig4_xes3g5m_visual_heatmap_cases.png
  5. fig5_tier2_construct_validity_and_lltmr.png
  6. fig6_tier4_trajectory_plausibility.png
"""

import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np
from PIL import Image
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from visualization.config import DATASET_CONFIGS
from visualization.inference_engine import DatasetInferenceEngine, SharedDatasetContext
from visualization.question_store import EediQuestionStore, XES3G5MQuestionStore


AUDIT_DIR = PROJECT_ROOT / "outputs" / "reports" / "evidence_audit"
FIG_DIR = PROJECT_ROOT / "docs" / "analysis" / "figures" / "evidence_audit"
FIG_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "figure.facecolor": "white",
    "axes.facecolor": "#FAFAFA",
    "axes.grid": True,
    "grid.alpha": 0.25,
})


def make_fig1_text_taxonomy(item_audit: Dict[str, Any]) -> None:
    """Plot Tier-3 text attention mass & Top-1 taxonomy plus Eedi structural zones."""
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.4), gridspec_kw={"width_ratios": [1.25, 1.25, 1.0]})

    cats = [
        ("math_content_word", "Math Content Words", "#1D4ED8"),
        ("math_number_symbol", "Numbers / Symbols / LaTeX", "#0D9488"),
        ("stopword_function", "Stopwords / Function", "#F59E0B"),
        ("structure_or_marker", "Structure / Headers / Labels", "#EA580C"),
        ("punctuation", "Punctuation", "#DC2626"),
        ("special", "Special ([CLS]/[SEP]/<s>)", "#6B7280"),
    ]

    # Panel A: Mean Attention Mass Sum(beta)
    ax = axes[0]
    labels, bars = [], {c[0]: [] for c in cats}
    for ds, ds_lbl in [("eedi", "Eedi"), ("xes3g5m", "XES")]:
        for st, st_lbl in [("stem_q", "Stem"), ("sol_s", "Sol")]:
            for mk, m_lbl in [("acd_mmkt_v3", "v3"), ("acd_mmkt_v3_1_pairwise_gcn", "v3.1")]:
                labels.append(f"{ds_lbl} {st_lbl}\n({m_lbl})")
                mass = item_audit[ds]["text_attribution"][mk][st]["mean_category_mass"]
                for ck, _, _ in cats:
                    bars[ck].append(mass[ck] * 100.0)

    x = np.arange(len(labels))
    bottom = np.zeros(len(labels))
    for ck, cname, col in cats:
        vals = np.array(bars[ck])
        ax.bar(x, vals, bottom=bottom, label=cname, color=col, width=0.66, edgecolor="white", linewidth=0.5)
        bottom += vals
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.5)
    ax.set_ylabel("Mean Attention Mass (%)")
    ax.set_ylim(0, 103)
    ax.set_title("(a) Full-Bank Attention Mass Share ($\\sum \\beta_{\\mathrm{txt}}$)")

    # Panel B: Top-1 Token Category Share
    ax2 = axes[1]
    bars_t1 = {c[0]: [] for c in cats}
    for ds in ["eedi", "xes3g5m"]:
        for st in ["stem_q", "sol_s"]:
            for mk in ["acd_mmkt_v3", "acd_mmkt_v3_1_pairwise_gcn"]:
                t1 = item_audit[ds]["text_attribution"][mk][st]["top1_all_category_share"]
                for ck, _, _ in cats:
                    bars_t1[ck].append(t1[ck] * 100.0)
    bottom2 = np.zeros(len(labels))
    for ck, cname, col in cats:
        vals = np.array(bars_t1[ck])
        ax2.bar(x, vals, bottom=bottom2, color=col, width=0.66, edgecolor="white", linewidth=0.5)
        bottom2 += vals
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=8.5)
    ax2.set_ylabel("Top-1 Token Frequency (%)")
    ax2.set_ylim(0, 103)
    ax2.set_title("(b) Argmax (Top-1) Token Category Share")

    # Panel C: Eedi Structural Zone Allocation (Stem & Solution)
    ax3 = axes[2]
    z_labels = ["Eedi Stem\n(v3)", "Eedi Stem\n(v3.1)", "Eedi Sol\n(v3)", "Eedi Sol\n(v3.1)"]
    zx = np.arange(len(z_labels))
    # Stem zones: header, body, options; Sol zones: ans_prefix, sol_steps, misconception
    z1 = [
        item_audit["eedi"]["text_attribution"]["acd_mmkt_v3"]["stem_q"]["eedi_zone_mean_mass"]["eedi_header"] * 100,
        item_audit["eedi"]["text_attribution"]["acd_mmkt_v3_1_pairwise_gcn"]["stem_q"]["eedi_zone_mean_mass"]["eedi_header"] * 100,
        item_audit["eedi"]["text_attribution"]["acd_mmkt_v3"]["sol_s"]["eedi_zone_mean_mass"]["eedi_ans_prefix"] * 100,
        item_audit["eedi"]["text_attribution"]["acd_mmkt_v3_1_pairwise_gcn"]["sol_s"]["eedi_zone_mean_mass"]["eedi_ans_prefix"] * 100,
    ]
    z2 = [
        item_audit["eedi"]["text_attribution"]["acd_mmkt_v3"]["stem_q"]["eedi_zone_mean_mass"]["body"] * 100,
        item_audit["eedi"]["text_attribution"]["acd_mmkt_v3_1_pairwise_gcn"]["stem_q"]["eedi_zone_mean_mass"]["body"] * 100,
        item_audit["eedi"]["text_attribution"]["acd_mmkt_v3"]["sol_s"]["eedi_zone_mean_mass"]["eedi_sol_steps"] * 100,
        item_audit["eedi"]["text_attribution"]["acd_mmkt_v3_1_pairwise_gcn"]["sol_s"]["eedi_zone_mean_mass"]["eedi_sol_steps"] * 100,
    ]
    z3 = [
        item_audit["eedi"]["text_attribution"]["acd_mmkt_v3"]["stem_q"]["eedi_zone_mean_mass"]["eedi_options"] * 100,
        item_audit["eedi"]["text_attribution"]["acd_mmkt_v3_1_pairwise_gcn"]["stem_q"]["eedi_zone_mean_mass"]["eedi_options"] * 100,
        item_audit["eedi"]["text_attribution"]["acd_mmkt_v3"]["sol_s"]["eedi_zone_mean_mass"]["eedi_misconception"] * 100,
        item_audit["eedi"]["text_attribution"]["acd_mmkt_v3_1_pairwise_gcn"]["sol_s"]["eedi_zone_mean_mass"]["eedi_misconception"] * 100,
    ]
    ax3.bar(zx, z1, width=0.55, color="#EA580C", label="Header / Ans Prefix")
    ax3.bar(zx, z2, bottom=z1, width=0.55, color="#2563EB", label="Stem Body / Sol Steps")
    ax3.bar(zx, z3, bottom=np.array(z1) + np.array(z2), width=0.55, color="#7C3AED", label="Options A-D / Misconception")
    for idx in range(4):
        ax3.text(zx[idx], z1[idx] / 2, f"{z1[idx]:.1f}%", ha="center", va="center", color="white", fontsize=8, fontweight="bold")
        ax3.text(zx[idx], z1[idx] + z2[idx] / 2, f"{z2[idx]:.1f}%", ha="center", va="center", color="white", fontsize=8, fontweight="bold")
        ax3.text(zx[idx], z1[idx] + z2[idx] + z3[idx] / 2, f"{z3[idx]:.1f}%", ha="center", va="center", color="white", fontsize=8, fontweight="bold")
    ax3.set_xticks(zx)
    ax3.set_xticklabels(z_labels, fontsize=8.5)
    ax3.set_ylabel("Mean Attention Mass (%)")
    ax3.set_ylim(0, 103)
    ax3.set_title("(c) Eedi Structural Zone Allocation")
    ax3.legend(loc="upper right", fontsize=7.5, framealpha=0.9)

    handles, leg_labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, leg_labels, loc="lower center", ncol=6, frameon=True, fontsize=8.5, bbox_to_anchor=(0.39, -0.02))
    fig.suptitle("Tier 3 Text Attribution Plausibility: Semantic Content vs. Punctuation, Headers & Sink Tokens", fontsize=12.5, fontweight="bold", y=1.01)
    plt.tight_layout(rect=[0, 0.05, 1, 0.98])
    fig.savefig(FIG_DIR / "fig1_tier3_text_token_taxonomy.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def make_fig2_visual_diagnostics(item_audit: Dict[str, Any]) -> None:
    """Plot Tier-3 visual cross-attention concentration, positional sink, pixel ink, and token-collapse tests."""
    fig = plt.figure(figsize=(15.5, 9.5))
    gs = fig.add_gridspec(2, 3, width_ratios=[1.1, 1.0, 1.0], hspace=0.35, wspace=0.28)

    # Panel A: Pixel Ink & Edge Alignment Ratio + Whitespace Top-1 Failure Rate
    ax_a = fig.add_subplot(gs[0, 0])
    groups = ["Eedi\n(v3)", "Eedi\n(v3.1)", "XES3G5M\n(v3)", "XES3G5M\n(v3.1)"]
    gx = np.arange(4)
    w = 0.28
    ink_ratios = [
        item_audit["eedi"]["visual_cross_attention"]["acd_mmkt_v3"]["pixel_alignment"]["ink_ratio"],
        item_audit["eedi"]["visual_cross_attention"]["acd_mmkt_v3_1_pairwise_gcn"]["pixel_alignment"]["ink_ratio"],
        item_audit["xes3g5m"]["visual_cross_attention"]["acd_mmkt_v3"]["pixel_alignment"]["ink_ratio"],
        item_audit["xes3g5m"]["visual_cross_attention"]["acd_mmkt_v3_1_pairwise_gcn"]["pixel_alignment"]["ink_ratio"],
    ]
    edge_ratios = [
        item_audit["eedi"]["visual_cross_attention"]["acd_mmkt_v3"]["pixel_alignment"]["edge_ratio"],
        item_audit["eedi"]["visual_cross_attention"]["acd_mmkt_v3_1_pairwise_gcn"]["pixel_alignment"]["edge_ratio"],
        item_audit["xes3g5m"]["visual_cross_attention"]["acd_mmkt_v3"]["pixel_alignment"]["edge_ratio"],
        item_audit["xes3g5m"]["visual_cross_attention"]["acd_mmkt_v3_1_pairwise_gcn"]["pixel_alignment"]["edge_ratio"],
    ]
    blank_pct = [
        item_audit["eedi"]["visual_cross_attention"]["acd_mmkt_v3"]["pixel_alignment"]["top1_blank_lt_001_share"] * 100,
        item_audit["eedi"]["visual_cross_attention"]["acd_mmkt_v3_1_pairwise_gcn"]["pixel_alignment"]["top1_blank_lt_001_share"] * 100,
        item_audit["xes3g5m"]["visual_cross_attention"]["acd_mmkt_v3"]["pixel_alignment"]["top1_blank_lt_001_share"] * 100,
        item_audit["xes3g5m"]["visual_cross_attention"]["acd_mmkt_v3_1_pairwise_gcn"]["pixel_alignment"]["top1_blank_lt_001_share"] * 100,
    ]
    ax_a.bar(gx - w / 2, ink_ratios, width=w, color="#2563EB", label="Ink Density Ratio (Attn / Unif)")
    ax_a.bar(gx + w / 2, edge_ratios, width=w, color="#0D9488", label="Edge Density Ratio (Attn / Unif)")
    ax_a.axhline(1.0, color="#6B7280", linestyle="--", linewidth=1.0, label="Uniform Random Baseline (1.0×)")
    ax_a.set_xticks(gx)
    ax_a.set_xticklabels(groups, fontsize=8.5)
    ax_a.set_ylabel("Attention / Uniform Ratio (×)")
    ax_a.set_ylim(0, 2.35)
    ax_a.set_title("(a) Pixel Grounding vs. Blank Whitespace Hits")
    ax_a_twin = ax_a.twinx()
    ax_a_twin.plot(gx, blank_pct, "o-", color="#DC2626", linewidth=2, markersize=6, label="Top-1 Blank Patch (<1% ink, %)")
    for i, bp in enumerate(blank_pct):
        ax_a_twin.annotate(f"{bp:.1f}%", (gx[i], bp), textcoords="offset points", xytext=(0, 7), ha="center", color="#DC2626", fontsize=8, fontweight="bold")
    ax_a_twin.set_ylabel("Top-1 Blank Patch Rate (%)", color="#DC2626")
    ax_a_twin.set_ylim(0, 30)
    ax_a_twin.grid(False)
    ax_a.legend(loc="upper left", fontsize=7.5)

    # Panel B & C: 7x7 Static Positional Argmax Histograms (Eedi v3 & v3.1)
    for col_i, (mk, m_title) in enumerate([("acd_mmkt_v3", "Eedi v3 Argmax Grid (%)"), ("acd_mmkt_v3_1_pairwise_gcn", "Eedi v3.1 Argmax Grid (%)")], start=1):
        ax = fig.add_subplot(gs[0, col_i])
        va = item_audit["eedi"]["visual_cross_attention"][mk]
        hist = np.array(va["static_sink"]["argmax_histogram_49"], dtype=np.float64).reshape(7, 7)
        hist_pct = hist / va["num_visual_items"] * 100.0 if "num_visual_items" in va else hist / 495.0 * 100.0
        im = ax.imshow(hist_pct, cmap="YlOrRd", vmin=0, vmax=12)
        for r in range(7):
            for c in range(7):
                val = hist_pct[r, c]
                if val >= 1.0:
                    ax.text(c, r, f"{val:.1f}", ha="center", va="center", fontsize=7, color="white" if val > 6.5 else "black")
        ax.set_title(f"(b{col_i}) {m_title}\n(Top-3 cells = {va['static_sink']['top3_argmax_cumulative_share']*100:.1f}%)")
        ax.set_xticks(range(7))
        ax.set_yticks(range(7))
        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    # Panel D: Token-Conditioning Collapse Test
    ax_d = fig.add_subplot(gs[1, 0])
    same_argmax = [
        item_audit["eedi"]["visual_cross_attention"]["acd_mmkt_v3"]["token_conditioning"]["mean_same_argmax_frac"] * 100,
        item_audit["eedi"]["visual_cross_attention"]["acd_mmkt_v3_1_pairwise_gcn"]["token_conditioning"]["mean_same_argmax_frac"] * 100,
        item_audit["xes3g5m"]["visual_cross_attention"]["acd_mmkt_v3"]["token_conditioning"]["mean_same_argmax_frac"] * 100,
        item_audit["xes3g5m"]["visual_cross_attention"]["acd_mmkt_v3_1_pairwise_gcn"]["token_conditioning"]["mean_same_argmax_frac"] * 100,
    ]
    tok_cos = [
        item_audit["eedi"]["visual_cross_attention"]["acd_mmkt_v3"]["token_conditioning"]["mean_within_item_token_cosine"] * 100,
        item_audit["eedi"]["visual_cross_attention"]["acd_mmkt_v3_1_pairwise_gcn"]["token_conditioning"]["mean_within_item_token_cosine"] * 100,
        item_audit["xes3g5m"]["visual_cross_attention"]["acd_mmkt_v3"]["token_conditioning"]["mean_within_item_token_cosine"] * 100,
        item_audit["xes3g5m"]["visual_cross_attention"]["acd_mmkt_v3_1_pairwise_gcn"]["token_conditioning"]["mean_within_item_token_cosine"] * 100,
    ]
    top1_w = [
        item_audit["eedi"]["visual_cross_attention"]["acd_mmkt_v3"]["top1_weight_mean"] * 100,
        item_audit["eedi"]["visual_cross_attention"]["acd_mmkt_v3_1_pairwise_gcn"]["top1_weight_mean"] * 100,
        item_audit["xes3g5m"]["visual_cross_attention"]["acd_mmkt_v3"]["top1_weight_mean"] * 100,
        item_audit["xes3g5m"]["visual_cross_attention"]["acd_mmkt_v3_1_pairwise_gcn"]["top1_weight_mean"] * 100,
    ]
    ax_d.bar(gx - w, same_argmax, width=w, color="#7C3AED", label="Tokens Sharing Same Argmax Patch (%)")
    ax_d.bar(gx, tok_cos, width=w, color="#F59E0B", label="Within-Item Token-to-Token Cosine (×100)")
    ax_d.bar(gx + w, top1_w, width=w, color="#BE185D", label="Mean Top-1 Patch Weight (%)")
    for i in range(4):
        ax_d.text(gx[i] - w, same_argmax[i] + 1.5, f"{same_argmax[i]:.0f}%", ha="center", fontsize=7.5)
        ax_d.text(gx[i], tok_cos[i] + 1.5, f"{tok_cos[i]:.0f}", ha="center", fontsize=7.5)
        ax_d.text(gx[i] + w, top1_w[i] + 1.5, f"{top1_w[i]:.0f}%", ha="center", fontsize=7.5)
    ax_d.set_xticks(gx)
    ax_d.set_xticklabels(groups, fontsize=8.5)
    ax_d.set_ylim(0, 122)
    ax_d.set_ylabel("Percentage / Score")
    ax_d.set_title("(c) Text-Guided Token Conditioning Collapse Test")
    ax_d.legend(loc="upper right", fontsize=7.5, framealpha=0.92)

    # Panel E & F: 7x7 Static Positional Argmax Histograms (XES3G5M v3 & v3.1)
    for col_i, (mk, m_title) in enumerate([("acd_mmkt_v3", "XES3G5M v3 Argmax Grid (%)"), ("acd_mmkt_v3_1_pairwise_gcn", "XES3G5M v3.1 Argmax Grid (%)")], start=1):
        ax = fig.add_subplot(gs[1, col_i])
        va = item_audit["xes3g5m"]["visual_cross_attention"][mk]
        hist = np.array(va["static_sink"]["argmax_histogram_49"], dtype=np.float64).reshape(7, 7)
        hist_pct = hist / 2221.0 * 100.0
        im = ax.imshow(hist_pct, cmap="YlOrRd", vmin=0, vmax=9)
        for r in range(7):
            for c in range(7):
                val = hist_pct[r, c]
                if val >= 1.5:
                    ax.text(c, r, f"{val:.1f}", ha="center", va="center", fontsize=7, color="white" if val > 5.0 else "black")
        ax.set_title(f"(d{col_i}) {m_title}\n(Top-3 cells = {va['static_sink']['top3_argmax_cumulative_share']*100:.1f}%)")
        ax.set_xticks(range(7))
        ax.set_yticks(range(7))
        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    fig.suptitle("Tier 3 Visual Cross-Attention Diagnostics: Pixel Grounding, Positional Sinks & Token Collapse", fontsize=13, fontweight="bold", y=0.98)
    fig.savefig(FIG_DIR / "fig2_tier3_visual_diagnostics.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def _render_visual_case_grid(
    dataset_key: str,
    qids: List[Tuple[int, str]],
    out_name: str,
    title: str,
) -> None:
    """Render side-by-side 224x224 raw vs v3 vs v3.1 7x7 A_cross_q heatmap overlays."""
    qstore = EediQuestionStore() if dataset_key == "eedi" else XES3G5MQuestionStore()
    shared = SharedDatasetContext(dataset_key, qstore)
    eng_v3 = DatasetInferenceEngine(dataset_key, qstore, model_key="acd_mmkt_v3", shared_ctx=shared)
    eng_v31 = DatasetInferenceEngine(dataset_key, qstore, model_key="acd_mmkt_v3_1_pairwise_gcn", shared_ctx=shared)
    cfg = DATASET_CONFIGS[dataset_key]

    n_rows = len(qids)
    fig, axes = plt.subplots(n_rows, 3, figsize=(12.0, 3.6 * n_rows))
    if n_rows == 1:
        axes = axes[None, :]

    for r_i, (qid, note) in enumerate(qids):
        img_path = cfg.stem_224_cache_dir / (f"{qid}.png" if dataset_key == "eedi" else f"{qid}_0.png")
        with Image.open(img_path) as im:
            rgb = np.asarray(im.convert("RGB"))
        gray = 0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2]
        ink = (gray < 240.0).astype(np.float32)

        d3 = eng_v3._extract_single_item_cross_details(qid)
        d31 = eng_v31._extract_single_item_cross_details(qid)
        pvalid = qstore.patch_valid_mask[qid].astype(bool).reshape(7, 7)

        gp3 = np.matmul(d3["beta_txt_q"], d3["A_cross_q"]).reshape(7, 7)
        gp31 = np.matmul(d31["beta_txt_q"], d31["A_cross_q"]).reshape(7, 7)

        # Col 0: Raw 224x224 Input
        ax0 = axes[r_i, 0]
        ax0.imshow(rgb)
        ax0.set_title(f"Q_{qid}: {note}", fontsize=9.5, fontweight="bold")
        ax0.set_xticks([])
        ax0.set_yticks([])

        for col_i, (m_lbl, gp, det) in enumerate([("v3", gp3, d3), ("v3.1", gp31, d31)], start=1):
            ax = axes[r_i, col_i]
            ax.imshow(rgb)
            # Upsample 7x7 heatmap cleanly to 224x224
            hm_up = np.repeat(np.repeat(gp, 32, axis=0), 32, axis=1)
            vmax = max(float(gp.max()), 0.15)
            ax.imshow(hm_up, cmap="jet", alpha=0.45, vmin=0.0, vmax=vmax)

            # Hatch letterbox-masked cells and highlight top-1 cell
            top_flat = int(np.argmax(gp))
            tr, tc = top_flat // 7, top_flat % 7
            top_w = float(gp[tr, tc])
            top_ink = float(ink[tr * 32 : (tr + 1) * 32, tc * 32 : (tc + 1) * 32].mean())

            for pr in range(7):
                for pc in range(7):
                    if not pvalid[pr, pc]:
                        rect = patches.Rectangle((pc * 32, pr * 32), 32, 32, linewidth=0.4, edgecolor="#9CA3AF", facecolor="#E5E7EB", alpha=0.55, hatch="///")
                        ax.add_patch(rect)
            # Box top-1 patch
            top_rect = patches.Rectangle((tc * 32, tr * 32), 32, 32, linewidth=2.2, edgecolor="#FFFF00", facecolor="none")
            ax.add_patch(top_rect)
            ax.text(tc * 32 + 16, tr * 32 + 16, f"{top_w:.2f}", color="white", fontsize=8, fontweight="bold", ha="center", va="center", bbox=dict(boxstyle="round,pad=0.15", facecolor="black", alpha=0.65))
            ax.set_title(
                f"{m_lbl} | top=({tr},{tc}) w={top_w:.2f} ink={top_ink*100:.1f}%\n"
                f"Δμ_vis={det['delta_mu_vis']:+.2f}, λ̄={det['bar_lambda_q']:.2f}",
                fontsize=8.5,
            )
            ax.set_xticks([])
            ax.set_yticks([])

    fig.suptitle(title, fontsize=12.5, fontweight="bold", y=0.995)
    plt.tight_layout(rect=[0, 0, 1, 0.985])
    fig.savefig(FIG_DIR / out_name, dpi=180, bbox_inches="tight")
    plt.close(fig)


def make_fig5_tier2_and_lltmr(item_audit: Dict[str, Any]) -> None:
    """Plot Tier-2 collinearity, Mayer-Sweller partial correlations, and v3.1 LLTM-R epsilon_q share."""
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.2), gridspec_kw={"width_ratios": [1.05, 1.15, 1.1]})

    # Panel A: Inter-component Collinearity & Proxy Alignment
    ax = axes[0]
    metrics_labels = [
        "ρ(Δμ_vis, Δμ_sol)",
        "ρ(Δμ_txt, Δμ_sol)",
        "ρ(Δμ_vis, resid_IRT)",
        "ρ(Δμ_sol, sol_len)",
        "ρ(Δμ_txt, stem_len)",
    ]
    y_pos = np.arange(len(metrics_labels))
    h = 0.19
    series = [
        ("Eedi v3", "#2563EB", "eedi", "acd_mmkt_v3"),
        ("Eedi v3.1", "#BE185D", "eedi", "acd_mmkt_v3_1_pairwise_gcn"),
        ("XES v3", "#60A5FA", "xes3g5m", "acd_mmkt_v3"),
        ("XES v3.1", "#F472B6", "xes3g5m", "acd_mmkt_v3_1_pairwise_gcn"),
    ]
    for s_i, (s_lbl, col, ds, mk) in enumerate(series):
        t2 = item_audit[ds]["tier2_difficulty"][mk]
        vals = [
            t2["collinearity"]["vis_vs_sol_on_vis"],
            t2["collinearity"]["txt_vs_sol_all"],
            t2["mayer_sweller_tests"]["raw_corr_dvis_vs_resid_irt"],
            t2["proxy_correlations"]["delta_mu_sol"]["sol_len"],
            t2["proxy_correlations"]["delta_mu_txt"]["stem_char_len"],
        ]
        ax.barh(y_pos + (1.5 - s_i) * h, vals, height=h, color=col, label=s_lbl)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(metrics_labels, fontsize=8.5)
    ax.set_xlim(-0.05, 0.95)
    ax.set_xlabel("Spearman Rank Correlation (ρ)")
    ax.set_title("(a) Difficulty Collinearity vs. Content Alignment")
    ax.legend(loc="lower right", fontsize=7.5)

    # Panel B: Mayer-Sweller Partial Correlation Test (Controlling for Difficulty Residual)
    ax2 = axes[1]
    vp_labels = [
        "Eedi Ink\n(v3)", "Eedi Edge\n(v3)", "Eedi Ink\n(v3.1)", "Eedi Edge\n(v3.1)",
        "XES Ink\n(v3)", "XES Color\n(v3)", "XES Ink\n(v3.1)", "XES Edge\n(v3.1)",
    ]
    vp_pairs = [
        ("eedi", "acd_mmkt_v3", "img_ink_mean"),
        ("eedi", "acd_mmkt_v3", "img_edge_mean"),
        ("eedi", "acd_mmkt_v3_1_pairwise_gcn", "img_ink_mean"),
        ("eedi", "acd_mmkt_v3_1_pairwise_gcn", "img_edge_mean"),
        ("xes3g5m", "acd_mmkt_v3", "img_ink_mean"),
        ("xes3g5m", "acd_mmkt_v3", "img_color_mean"),
        ("xes3g5m", "acd_mmkt_v3_1_pairwise_gcn", "img_ink_mean"),
        ("xes3g5m", "acd_mmkt_v3_1_pairwise_gcn", "img_edge_mean"),
    ]
    raw_rs = [item_audit[ds]["tier2_difficulty"][mk]["mayer_sweller_tests"]["by_proxy"][pk]["raw_spearman_r"] for ds, mk, pk in vp_pairs]
    part_rs = [item_audit[ds]["tier2_difficulty"][mk]["mayer_sweller_tests"]["by_proxy"][pk]["partial_r_ctrl_resid_irt"] for ds, mk, pk in vp_pairs]
    vx = np.arange(len(vp_labels))
    bw = 0.34
    ax2.bar(vx - bw / 2, raw_rs, width=bw, color="#94A3B8", label="Raw ρ(Δμ_vis, visual_proxy)")
    ax2.bar(vx + bw / 2, part_rs, width=bw, color="#DC2626", label="Partial ρ (controlling resid_IRT)")
    ax2.axhline(0.0, color="black", linewidth=0.8)
    ax2.set_xticks(vx)
    ax2.set_xticklabels(vp_labels, fontsize=7.5)
    ax2.set_ylim(-0.14, 0.30)
    ax2.set_ylabel("Spearman ρ")
    ax2.set_title("(b) Mayer–Sweller Partial Correlation Test\n(Δμ_vis vs. Pixel Complexity | Difficulty Residual)")
    ax2.legend(loc="upper right", fontsize=7.5)

    # Panel C: v3.1 LLTM-R epsilon_q L1 Share & Sign Contradiction Rate
    ax3 = axes[2]
    bins = ["rare_1_to_10", "medium_11_to_100", "frequent_gt_100", "all_seen"]
    bin_lbls = ["Rare\n(1–10)", "Medium\n(11–100)", "Frequent\n(>100)", "All Seen"]
    bx = np.arange(len(bins))
    eedi_eps_share = [item_audit["eedi"]["tier2_difficulty"]["acd_mmkt_v3_1_pairwise_gcn"]["lltmr_residual_audit"][b]["mean_epsilon_L1_share"] * 100 for b in bins]
    xes_eps_share = [item_audit["xes3g5m"]["tier2_difficulty"]["acd_mmkt_v3_1_pairwise_gcn"]["lltmr_residual_audit"][b]["mean_epsilon_L1_share"] * 100 for b in bins]
    eedi_contra = [item_audit["eedi"]["tier2_difficulty"]["acd_mmkt_v3_1_pairwise_gcn"]["lltmr_residual_audit"][b]["sign_contradiction_rate"] * 100 for b in bins]
    xes_contra = [item_audit["xes3g5m"]["tier2_difficulty"]["acd_mmkt_v3_1_pairwise_gcn"]["lltmr_residual_audit"][b]["sign_contradiction_rate"] * 100 for b in bins]

    bw2 = 0.2
    ax3.bar(bx - 1.5 * bw2, eedi_eps_share, width=bw2, color="#2563EB", label="Eedi ε_q L1 Share (%)")
    ax3.bar(bx - 0.5 * bw2, xes_eps_share, width=bw2, color="#0D9488", label="XES ε_q L1 Share (%)")
    ax3.bar(bx + 0.5 * bw2, eedi_contra, width=bw2, color="#F59E0B", label="Eedi Sign Conflict (%)")
    ax3.bar(bx + 1.5 * bw2, xes_contra, width=bw2, color="#DC2626", label="XES Sign Conflict (%)")
    ax3.set_xticks(bx)
    ax3.set_xticklabels(bin_lbls, fontsize=8.5)
    ax3.set_ylim(0, 62)
    ax3.set_ylabel("Percentage (%)")
    ax3.set_title("(c) v3.1 LLTM-R ε_q Absorption & Sign Conflicts")
    ax3.legend(loc="upper right", fontsize=7.5)

    fig.suptitle("Tier 2 Difficulty Decomposition: Construct Validity, Visual-Difficulty Confounding & LLTM-R Residual Trade-off", fontsize=12.5, fontweight="bold", y=1.01)
    plt.tight_layout()
    fig.savefig(FIG_DIR / "fig5_tier2_construct_validity_and_lltmr.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def make_fig6_tier4_trajectories(traj_audit: Dict[str, Any]) -> None:
    """Plot Tier-4 retrieval relevance, recency trap, head specialization, forgetting, and polarity."""
    fig, axes = plt.subplots(2, 2, figsize=(15.0, 9.2))

    # Panel A: Same-KC Retrieval Relevance & Off-KC Recency Trap
    ax = axes[0, 0]
    metrics = [
        ("mean_same_kc_share", "Same-KC Attn Share (%)"),
        ("top1_same_kc_hit_rate", "Top-1 Same-KC Hit (%)"),
        ("top3_same_kc_hit_rate", "Top-3 Same-KC Hit (%)"),
        ("off_kc_prev1_recency_trap_rate", "Off-KC t-1 Trap (%)"),
    ]
    mx = np.arange(len(metrics))
    bw = 0.19
    configs = [
        ("Eedi v3", "#2563EB", "eedi", "acd_mmkt_v3"),
        ("Eedi v3.1", "#BE185D", "eedi", "acd_mmkt_v3_1_pairwise_gcn"),
        ("XES v3", "#60A5FA", "xes3g5m", "acd_mmkt_v3"),
        ("XES v3.1", "#F472B6", "xes3g5m", "acd_mmkt_v3_1_pairwise_gcn"),
    ]
    for ci, (clbl, col, ds, mk) in enumerate(configs):
        vals = [traj_audit[ds][mk]["retrieval_relevance"][k] * 100.0 for k, _ in metrics]
        ax.bar(mx + (ci - 1.5) * bw, vals, width=bw, color=col, label=clbl)
        for i, v in enumerate(vals):
            ax.text(mx[i] + (ci - 1.5) * bw, v + 1.2, f"{v:.1f}", ha="center", fontsize=6.8)
    ax.set_xticks(mx)
    ax.set_xticklabels([m[1] for m in metrics], fontsize=8.5)
    ax.set_ylim(0, 102)
    ax.set_ylabel("Percentage (%)")
    ax.set_title("(a) Tier-4 Retrieval Relevance vs. Off-KC Recency Trap")
    ax.legend(loc="upper right", fontsize=8)

    # Panel B: Per-Head Specialization Scatter (Step Distance vs Same-KC Share)
    ax_b = axes[0, 1]
    markers = {"eedi": "o", "xes3g5m": "^"}
    colors = {"acd_mmkt_v3": "#2563EB", "acd_mmkt_v3_1_pairwise_gcn": "#BE185D"}
    for ds in ["eedi", "xes3g5m"]:
        for mk in ["acd_mmkt_v3", "acd_mmkt_v3_1_pairwise_gcn"]:
            hds = traj_audit[ds][mk]["head_specialization"]
            xs = [h["mean_step_distance"] for h in hds]
            ys = [h["mean_same_kc_share"] * 100.0 for h in hds]
            sz = [h["mean_eff_steps"] * 6.0 for h in hds]
            lbl = f"{'Eedi' if ds=='eedi' else 'XES'} {'v3' if mk=='acd_mmkt_v3' else 'v3.1'}"
            ax_b.scatter(xs, ys, s=sz, c=colors[mk], marker=markers[ds], alpha=0.72, edgecolors="black", linewidths=0.7, label=lbl)
            for h in hds:
                dy = -9 if (ds == "xes3g5m" and mk == "acd_mmkt_v3_1_pairwise_gcn" and h["head"] == 2) else 4
                dx = -10 if (ds == "xes3g5m" and mk == "acd_mmkt_v3_1_pairwise_gcn" and h["head"] == 2) else 4
                ax_b.annotate(f"H{h['head']}", (h["mean_step_distance"], h["mean_same_kc_share"] * 100.0), fontsize=7.5, xytext=(dx, dy), textcoords="offset points")
    ax_b.set_xlabel("Mean Attended Step Distance (t - τ)")
    ax_b.set_ylabel("Mean Same-KC Attention Share (%)")
    ax_b.set_title("(b) Per-Head Specialization (size = Effective Support $e^H$)")
    ax_b.legend(loc="upper right", fontsize=8)

    # Panel C: Temporal Forgetting on >=1d and >=7d Gap Steps
    ax_c = axes[1, 0]
    gap_lbls = ["Eedi ≥1d\n(Δθ)", "Eedi ≥7d\n(Δθ)", "XES ≥1d\n(Δθ)", "XES ≥7d\n(Δθ)"]
    gx = np.arange(4)
    v3_shifts = [
        traj_audit["eedi"]["acd_mmkt_v3"]["temporal_forgetting"]["on_gap_1d_mean_theta_shift"],
        traj_audit["eedi"]["acd_mmkt_v3"]["temporal_forgetting"]["on_gap_7d_mean_theta_shift"],
        traj_audit["xes3g5m"]["acd_mmkt_v3"]["temporal_forgetting"]["on_gap_1d_mean_theta_shift"],
        traj_audit["xes3g5m"]["acd_mmkt_v3"]["temporal_forgetting"]["on_gap_7d_mean_theta_shift"],
    ]
    v31_shifts = [
        traj_audit["eedi"]["acd_mmkt_v3_1_pairwise_gcn"]["temporal_forgetting"]["on_gap_1d_mean_theta_shift"],
        traj_audit["eedi"]["acd_mmkt_v3_1_pairwise_gcn"]["temporal_forgetting"]["on_gap_7d_mean_theta_shift"],
        traj_audit["xes3g5m"]["acd_mmkt_v3_1_pairwise_gcn"]["temporal_forgetting"]["on_gap_1d_mean_theta_shift"],
        traj_audit["xes3g5m"]["acd_mmkt_v3_1_pairwise_gcn"]["temporal_forgetting"]["on_gap_7d_mean_theta_shift"],
    ]
    ax_c.bar(gx - 0.18, v3_shifts, width=0.34, color="#2563EB", label="ACD-MMKTv3 (Mean Δθ on gap step)")
    ax_c.bar(gx + 0.18, v31_shifts, width=0.34, color="#BE185D", label="ACD-MMKTv3.1 (Mean Δθ on gap step)")
    ax_c.axhline(0.0, color="black", linewidth=0.9)
    for i in range(4):
        ax_c.text(gx[i] - 0.18, v3_shifts[i] + (0.012 if v3_shifts[i] >= 0 else -0.025), f"{v3_shifts[i]:+.3f}", ha="center", fontsize=8)
        ax_c.text(gx[i] + 0.18, v31_shifts[i] + (0.012 if v31_shifts[i] >= 0 else -0.025), f"{v31_shifts[i]:+.3f}", ha="center", fontsize=8)
    ax_c.set_xticks(gx)
    ax_c.set_xticklabels(gap_lbls, fontsize=8.5)
    ax_c.set_ylim(-0.36, 0.16)
    ax_c.set_ylabel("Mean Ability Shift Δθ across Gap")
    ax_c.set_title("(c) Long-Gap Forgetting Response (v3 vs. v3.1)")
    ax_c.legend(loc="lower left", fontsize=8)

    # Panel D: Polarity Consistency & Contradiction Decomposition
    ax_d = axes[1, 1]
    pol_lbls = ["Eedi v3", "Eedi v3.1", "XES v3", "XES v3.1"]
    px = np.arange(4)
    p_corrs = [
        traj_audit[ds][mk]["polarity_consistency"]["pearson_r_bar_alpha_vs_theta"]
        for ds, mk in [("eedi", "acd_mmkt_v3"), ("eedi", "acd_mmkt_v3_1_pairwise_gcn"), ("xes3g5m", "acd_mmkt_v3"), ("xes3g5m", "acd_mmkt_v3_1_pairwise_gcn")]
    ]
    pos_contra = [
        traj_audit[ds][mk]["polarity_consistency"]["pos_hist_pred_neg_rate"]
        for ds, mk in [("eedi", "acd_mmkt_v3"), ("eedi", "acd_mmkt_v3_1_pairwise_gcn"), ("xes3g5m", "acd_mmkt_v3"), ("xes3g5m", "acd_mmkt_v3_1_pairwise_gcn")]
    ]
    neg_contra = [
        traj_audit[ds][mk]["polarity_consistency"]["neg_hist_pred_pos_rate"]
        for ds, mk in [("eedi", "acd_mmkt_v3"), ("eedi", "acd_mmkt_v3_1_pairwise_gcn"), ("xes3g5m", "acd_mmkt_v3"), ("xes3g5m", "acd_mmkt_v3_1_pairwise_gcn")]
    ]
    bw3 = 0.25
    ax_d.bar(px - bw3, p_corrs, width=bw3, color="#0D9488", label="r(r̄_α, θ_{u,t})")
    ax_d.bar(px, pos_contra, width=bw3, color="#EA580C", label="P(p̂<0.5 | r̄_top5 ≥ 0.8)")
    ax_d.bar(px + bw3, neg_contra, width=bw3, color="#7C3AED", label="P(p̂≥0.5 | r̄_top5 ≤ 0.2)")
    for i in range(4):
        ax_d.text(px[i] - bw3, p_corrs[i] + 0.02, f"{p_corrs[i]:.2f}", ha="center", fontsize=8)
        ax_d.text(px[i], pos_contra[i] + 0.02, f"{pos_contra[i]*100:.1f}%", ha="center", fontsize=7.5)
        ax_d.text(px[i] + bw3, neg_contra[i] + 0.02, f"{neg_contra[i]*100:.1f}%", ha="center", fontsize=7.5)
    ax_d.set_xticks(px)
    ax_d.set_xticklabels(pol_lbls, fontsize=9)
    ax_d.set_ylim(0, 1.02)
    ax_d.set_ylabel("Correlation / Rate")
    ax_d.set_title("(d) Tier-4 History Polarity Consistency vs. Tier-1 θ")
    ax_d.legend(loc="upper right", fontsize=8)

    fig.suptitle("Tier 4 Trajectory Plausibility: Same-KC Retrieval, Head Specialization, Forgetting & Polarity", fontsize=13, fontweight="bold", y=0.99)
    plt.tight_layout(rect=[0, 0, 1, 0.97])
    fig.savefig(FIG_DIR / "fig6_tier4_trajectory_plausibility.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    with open(AUDIT_DIR / "item_level_audit.json", "r", encoding="utf-8") as f:
        item_audit = json.load(f)
    with open(AUDIT_DIR / "trajectory_level_audit.json", "r", encoding="utf-8") as f:
        traj_audit = json.load(f)

    print("Generating fig1_tier3_text_token_taxonomy.png...", flush=True)
    make_fig1_text_taxonomy(item_audit)

    print("Generating fig2_tier3_visual_diagnostics.png...", flush=True)
    make_fig2_visual_diagnostics(item_audit)

    print("Generating fig3_eedi_visual_heatmap_cases.png...", flush=True)
    eedi_cases = [
        (823, "Equilateral triangle rotational symmetry (high ink)"),
        (64, "Parallel sides with visual options (diagram target)"),
        (87, "Clock 12h/24h misconception (7.45 pm vs 06.45)"),
        (52, "Venn / region placement of 6 (blank patch check)"),
        (155, "Isosceles triangle angle p (difficulty confounding)"),
        (247, "Translation of shape S to T (grid localization)"),
    ]
    _render_visual_case_grid(
        "eedi",
        eedi_cases,
        "fig3_eedi_visual_heatmap_cases.png",
        "Eedi Real 224×224 Stem Visual Grounding: Raw Slide vs. v3 vs. v3.1 Cross-Attention (A_cross^q)",
    )

    print("Generating fig4_xes3g5m_visual_heatmap_cases.png...", flush=True)
    xes_cases = [
        (6045, "Visual high-ink alignment case"),
        (1983, "Four rectangles area (36, 8, 2, ?)"),
        (4199, "Unit-square grid trapezoid area"),
        (973, "Eulerian one-stroke drawing (v3.1 whitespace check)"),
        (776, "5x5 Tents-and-Trees logic puzzle"),
        (5017, "Eulerian path multi-figure comparison"),
    ]
    _render_visual_case_grid(
        "xes3g5m",
        xes_cases,
        "fig4_xes3g5m_visual_heatmap_cases.png",
        "XES3G5M Real 224×224 Stem Visual Grounding: Original vs. v3 vs. v3.1 Cross-Attention (A_cross^q)",
    )

    print("Generating fig5_tier2_construct_validity_and_lltmr.png...", flush=True)
    make_fig5_tier2_and_lltmr(item_audit)

    print("Generating fig6_tier4_trajectory_plausibility.png...", flush=True)
    make_fig6_tier4_trajectories(traj_audit)
    print("All 6 figures generated cleanly in", FIG_DIR, flush=True)


if __name__ == "__main__":
    main()
