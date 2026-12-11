"""
Supplementary Fold-0 Colab Validation & Ablation Orchestrator for ACD-MMKTv3.2.

Executes all Fold-0 supplementary experiments that require model training/re-training
on Google Colab (while keeping the local workstation training-free):
- Suite 1 (core) — Fair Apples-to-Apples & Architectural Variants:
    * `v3_2_with_vpost` (Eedi, post_diag_mode="diagnostic"): fair comparison against
      `ref_v3_full`, `v3_1_pairwise_gcn`, `c10_pairwise_realtime_repair`, and `acd_mmkt_v3_repaired_full`.
    * `v3_2_zero_layer` (Both): 0-layer Semantic KC ablation under two-stage endogenous training (C5).
    * `v3_2_lite` (Both): Stream-1 Causal Self-Attention removed (-66,304 params) (C9).
- Suite 2 (core) — Two-Stage Content-Preserving & Endogenous Loss Ablations:
    * `v3_2_ablation_single_stage_ctt` (Both): joint 1-stage training without Stage-2 freeze/detach.
    * `v3_2_ablation_stage2_freeze_sub1` (Both): freezes Subsystem 1 + concept encoder in Stage 2
      for exact 100.0% content-difficulty amplitude retention.
    * `v3_2_ablation_stage2_eps_tuned` (Both): relaxed Stage-2 regularization (lambda_epsilon=0.005,
      stage2_lr=5e-4, stage2_freeze_sub1=True) to probe the AUC / IRT / rho_content Pareto frontier.
    * `v3_2_ablation_no_ctt_stage1` (Both): disables Stage-1 CTT-IW anchoring (beta_d_stage1=0.0) (C13).
- Suite 3 (core) — Clean 15% Unseen-Question Cold-Start Benchmark (seed=42, zero leakage):
    * `v3_2_cold_start` (Both, post_diag_mode="none").
    * `v3_2_cold_start_with_vpost` (Eedi, post_diag_mode="diagnostic").
    * `v3_1_cold_start` (Both, refits 2PL-IRT strictly on the 85% seen training items).
- Suite 4 (extended) — Multimodal Stream Ablations & Multi-Seed Stability:
    * `v3_2_wo_visual`, `v3_2_wo_solution` (Both).
    * `v3_2_pairwise_gcn_s1024`, `v3_2_pairwise_gcn_s2025` (Both).
    * `v3_2_with_vpost_s1024`, `v3_2_with_vpost_s2025` (Eedi).
- Suite 5 — Automated Statistical Synthesis (`--synthesize-only` or end-of-run):
    * Student-Clustered Paired Bootstrap (2,000 replicates), DeLong tests, Holm-Bonferroni
      correction, Tier-2 content preservation / sign-contradiction tables, and Cold-Start tables
      saved to `outputs/reports/acd_mmkt_v3_2/acd_mmkt_v3_2_colab_fold0_validation_results.{md,json}`.
"""

from __future__ import annotations

import argparse
import copy
import gc
import json
import os
import shutil
import sys
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import scipy.stats as stats
import torch
from torch.utils.data import DataLoader

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.data.dataset_router import get_dataloaders_for_dataset, resolve_dataset_paths
from src.evaluation.acd_v3_explainability import ACDv3ExplainabilityEngine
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
    fit_offline_2pl_irt_fold_train,
    run_c12_monotonicity_audit,
    safe_pearson,
    safe_spearman,
)
from src.models.mmkt.acd_mmkt_v3_1 import ACDMMKTv3_1
from src.models.mmkt.acd_mmkt_v3_2 import ACDMMKTv3_2
from src.training.acd_v3_1_trainer import ACDMMKTv3_1Trainer
from src.training.acd_v3_2_trainer import ACDMMKTv3_2Trainer
from src.training.losses import ACDMMKTv3_2Loss
from src.utils.config import load_yaml_config
from src.utils.logger import get_logger
from src.utils.seed import set_seed


# ---------------------------------------------------------------------------
# Experiment Registry
# ---------------------------------------------------------------------------

@dataclass
class V32ValidationSpec:
    """Configuration specification for one Fold-0 supplementary validation experiment."""

    exp_id: str
    suite: int
    component: str
    title: str
    kind: str  # "v3_2_two_stage", "v3_2_single_stage", "v3_2_cold_start", "v3_1_cold_start"
    priority: str = "core"  # "core" or "extended"
    datasets: Tuple[str, ...] = ("eedi", "xes3g5m")
    model_overrides: Dict[str, Any] = field(default_factory=dict)
    train_overrides: Dict[str, Any] = field(default_factory=dict)


def build_validation_registry() -> List[V32ValidationSpec]:
    """Build the ordered registry of Fold-0 supplementary validation runs (Suites 1-4)."""
    return [
        # Suite 1 (core): Fair Comparison & Architectural Variants
        V32ValidationSpec(
            exp_id="v3_2_with_vpost",
            suite=1,
            component="C9/Fair",
            title="ACD-MMKTv3.2 Pairwise GCN + Diagnostic v_post (Eedi Fair Comparison)",
            kind="v3_2_two_stage",
            priority="core",
            datasets=("eedi",),
            model_overrides={
                "concept_mode": "pairwise_gcn",
                "gcn_layers": 1,
                "use_exercise_attn": True,
                "post_diag_mode": "diagnostic",
            },
        ),
        V32ValidationSpec(
            exp_id="v3_2_zero_layer",
            suite=1,
            component="C5",
            title="ACD-MMKTv3.2 Zero-Layer Semantic KC (Two-Stage, no v_post)",
            kind="v3_2_two_stage",
            priority="core",
            datasets=("eedi", "xes3g5m"),
            model_overrides={
                "concept_mode": "zero_layer_semantic",
                "gcn_layers": 1,
                "use_exercise_attn": True,
                "post_diag_mode": "none",
            },
        ),
        V32ValidationSpec(
            exp_id="v3_2_lite",
            suite=1,
            component="C9",
            title="ACD-MMKTv3.2 Lite (Pairwise GCN, No Stream-1 Causal Self-Attn, -66k params)",
            kind="v3_2_two_stage",
            priority="core",
            datasets=("eedi", "xes3g5m"),
            model_overrides={
                "concept_mode": "pairwise_gcn",
                "gcn_layers": 1,
                "use_exercise_attn": False,
                "post_diag_mode": "none",
            },
        ),
        # Suite 2 (core): Two-Stage Content-Preserving & Endogenous Loss Ablations
        V32ValidationSpec(
            exp_id="v3_2_ablation_single_stage_ctt",
            suite=2,
            component="C6/2-Stage",
            title="Ablation: Single-Stage Joint Training (CTT-IW + Unfrozen Content + epsilon_q)",
            kind="v3_2_single_stage",
            priority="core",
            datasets=("eedi", "xes3g5m"),
            model_overrides={
                "concept_mode": "pairwise_gcn",
                "gcn_layers": 1,
                "use_exercise_attn": True,
                "post_diag_mode": "none",
            },
            train_overrides={
                "beta_d_stage1": 0.10,
                "lambda_sparse": 0.005,
                "lambda_epsilon": 0.05,
            },
        ),
        V32ValidationSpec(
            exp_id="v3_2_ablation_stage2_freeze_sub1",
            suite=2,
            component="C6/2-Stage",
            title="Ablation: Stage-2 Freeze Subsystem 1 (Exact 100% Content Amplitude Lock)",
            kind="v3_2_two_stage",
            priority="core",
            datasets=("eedi", "xes3g5m"),
            model_overrides={
                "concept_mode": "pairwise_gcn",
                "gcn_layers": 1,
                "use_exercise_attn": True,
                "post_diag_mode": "none",
            },
            train_overrides={
                "stage2_freeze_sub1": True,
            },
        ),
        V32ValidationSpec(
            exp_id="v3_2_ablation_stage2_eps_tuned",
            suite=2,
            component="C6/2-Stage",
            title="Ablation: Relaxed Stage-2 Residual (lambda_eps=0.005, lr2=5e-4, freeze_sub1=True)",
            kind="v3_2_two_stage",
            priority="core",
            datasets=("eedi", "xes3g5m"),
            model_overrides={
                "concept_mode": "pairwise_gcn",
                "gcn_layers": 1,
                "use_exercise_attn": True,
                "post_diag_mode": "none",
            },
            train_overrides={
                "stage2_freeze_sub1": True,
                "lambda_epsilon": 0.005,
                "stage2_lr": 5e-4,
            },
        ),
        V32ValidationSpec(
            exp_id="v3_2_ablation_no_ctt_stage1",
            suite=2,
            component="C13",
            title="Ablation: Disable Stage-1 CTT-IW Difficulty Anchor (beta_d_stage1=0.0)",
            kind="v3_2_two_stage",
            priority="core",
            datasets=("eedi", "xes3g5m"),
            model_overrides={
                "concept_mode": "pairwise_gcn",
                "gcn_layers": 1,
                "use_exercise_attn": True,
                "post_diag_mode": "none",
            },
            train_overrides={
                "beta_d_stage1": 0.0,
            },
        ),
        # Suite 3 (core): Clean 15% Unseen-Question Cold-Start Benchmark
        V32ValidationSpec(
            exp_id="v3_2_cold_start",
            suite=3,
            component="C6/Cold-Start",
            title="Cold-Start 15% Unseen Split: ACD-MMKTv3.2 (no v_post)",
            kind="v3_2_cold_start",
            priority="core",
            datasets=("eedi", "xes3g5m"),
            model_overrides={
                "concept_mode": "pairwise_gcn",
                "gcn_layers": 1,
                "use_exercise_attn": True,
                "post_diag_mode": "none",
            },
        ),
        V32ValidationSpec(
            exp_id="v3_2_cold_start_with_vpost",
            suite=3,
            component="C6/Cold-Start",
            title="Cold-Start 15% Unseen Split: ACD-MMKTv3.2 + Diagnostic v_post (Eedi)",
            kind="v3_2_cold_start",
            priority="core",
            datasets=("eedi",),
            model_overrides={
                "concept_mode": "pairwise_gcn",
                "gcn_layers": 1,
                "use_exercise_attn": True,
                "post_diag_mode": "diagnostic",
            },
        ),
        V32ValidationSpec(
            exp_id="v3_1_cold_start",
            suite=3,
            component="C6/Cold-Start",
            title="Cold-Start 15% Unseen Split: ACD-MMKTv3.1 Pairwise GCN (Leak-Free IRT Refit)",
            kind="v3_1_cold_start",
            priority="core",
            datasets=("eedi", "xes3g5m"),
            model_overrides={
                "concept_mode": "pairwise_gcn",
                "gcn_layers": 1,
                "use_exercise_attn": True,
            },
        ),
        # Suite 4 (extended): Multimodal Stream Ablations & Multi-Seed Stability
        V32ValidationSpec(
            exp_id="v3_2_wo_visual",
            suite=4,
            component="C3/C4",
            title="Ablation: ACD-MMKTv3.2 Without Stem Visual Stream (use_visual=False)",
            kind="v3_2_two_stage",
            priority="extended",
            datasets=("eedi", "xes3g5m"),
            model_overrides={
                "concept_mode": "pairwise_gcn",
                "gcn_layers": 1,
                "use_exercise_attn": True,
                "use_visual": False,
                "post_diag_mode": "none",
            },
        ),
        V32ValidationSpec(
            exp_id="v3_2_wo_solution",
            suite=4,
            component="C2/Sol",
            title="Ablation: ACD-MMKTv3.2 Without Algorithmic Solution Stream (use_solution=False)",
            kind="v3_2_two_stage",
            priority="extended",
            datasets=("eedi", "xes3g5m"),
            model_overrides={
                "concept_mode": "pairwise_gcn",
                "gcn_layers": 1,
                "use_exercise_attn": True,
                "use_solution": False,
                "post_diag_mode": "none",
            },
        ),
        V32ValidationSpec(
            exp_id="v3_2_pairwise_gcn_s1024",
            suite=4,
            component="Stability",
            title="Seed Stability: ACD-MMKTv3.2 Pairwise GCN (no v_post, seed=1024)",
            kind="v3_2_two_stage",
            priority="extended",
            datasets=("eedi", "xes3g5m"),
            model_overrides={
                "concept_mode": "pairwise_gcn",
                "gcn_layers": 1,
                "use_exercise_attn": True,
                "post_diag_mode": "none",
            },
            train_overrides={"seed": 1024},
        ),
        V32ValidationSpec(
            exp_id="v3_2_pairwise_gcn_s2025",
            suite=4,
            component="Stability",
            title="Seed Stability: ACD-MMKTv3.2 Pairwise GCN (no v_post, seed=2025)",
            kind="v3_2_two_stage",
            priority="extended",
            datasets=("eedi", "xes3g5m"),
            model_overrides={
                "concept_mode": "pairwise_gcn",
                "gcn_layers": 1,
                "use_exercise_attn": True,
                "post_diag_mode": "none",
            },
            train_overrides={"seed": 2025},
        ),
        V32ValidationSpec(
            exp_id="v3_2_with_vpost_s1024",
            suite=4,
            component="Stability",
            title="Seed Stability: ACD-MMKTv3.2 + Diagnostic v_post (Eedi, seed=1024)",
            kind="v3_2_two_stage",
            priority="extended",
            datasets=("eedi",),
            model_overrides={
                "concept_mode": "pairwise_gcn",
                "gcn_layers": 1,
                "use_exercise_attn": True,
                "post_diag_mode": "diagnostic",
            },
            train_overrides={"seed": 1024},
        ),
        V32ValidationSpec(
            exp_id="v3_2_with_vpost_s2025",
            suite=4,
            component="Stability",
            title="Seed Stability: ACD-MMKTv3.2 + Diagnostic v_post (Eedi, seed=2025)",
            kind="v3_2_two_stage",
            priority="extended",
            datasets=("eedi",),
            model_overrides={
                "concept_mode": "pairwise_gcn",
                "gcn_layers": 1,
                "use_exercise_attn": True,
                "post_diag_mode": "diagnostic",
            },
            train_overrides={"seed": 2025},
        ),
    ]


VALIDATION_EXPERIMENTS: List[V32ValidationSpec] = build_validation_registry()
EXP_BY_ID: Dict[str, V32ValidationSpec] = {s.exp_id: s for s in VALIDATION_EXPERIMENTS}


# ---------------------------------------------------------------------------
# Cold-Start Isolation & Single-Stage Ablation Trainer
# ---------------------------------------------------------------------------

def apply_clean_cold_start_mask(
    train_loader: DataLoader,
    val_loader: DataLoader,
    num_questions: int,
    n_q: Optional[torch.Tensor],
    d_q: Optional[torch.Tensor],
    seed: int = 42,
    holdout_ratio: float = 0.15,
) -> Tuple[np.ndarray, torch.Tensor, Optional[torch.Tensor]]:
    """
    Strictly isolate 15% held-out questions from train & validation splits for Cold-Start testing.

    Matches the exact `np.random.default_rng(42)` item selection of `run_colab_fold0_validation.py`,
    replaces held-out question IDs in `q_seq`, zeroes responses and `post_diag_vec` at held-out
    positions, masks `seq_mask`/`loss_mask`/`custom_eval_mask`, and zeroes `n_q[heldout]` while
    setting `d_q[heldout] = 0.5` so zero item-level training statistics leak to held-out questions.
    """
    rng = np.random.default_rng(seed)
    heldout_qs = rng.choice(num_questions, size=max(1, int(holdout_ratio * num_questions)), replace=False)
    heldout_q_mask_item = np.zeros(num_questions, dtype=bool)
    heldout_q_mask_item[heldout_qs] = True
    heldout_t = torch.tensor(heldout_q_mask_item, dtype=torch.bool)

    seen_candidates = np.where(~heldout_q_mask_item)[0]
    first_seen_q = int(seen_candidates[0]) if len(seen_candidates) > 0 else 0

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
        if hasattr(ds, "custom_eval_mask") and ds.custom_eval_mask is not None:
            ds.custom_eval_mask = ds.custom_eval_mask & (~is_held)

    n_q_cold = (
        n_q.clone() if n_q is not None else torch.ones(num_questions, dtype=torch.int64)
    )
    n_q_cold[heldout_t] = 0

    d_q_cold = d_q.clone() if d_q is not None else None
    if d_q_cold is not None:
        d_q_cold[heldout_t] = 0.5

    return heldout_q_mask_item, n_q_cold, d_q_cold


class SingleStageV32Trainer(ACDMMKTv3_2Trainer):
    """
    Single-stage joint ablation trainer for ACD-MMKTv3.2 (`v3_2_ablation_single_stage_ctt`).

    Trains all parameters jointly (including Subsystem 1, the 6 content difficulty heads, and
    per-item residuals epsilon_q) in a single stage with L_BCE + beta_d * L_D^(CTT-IW) +
    lambda_sparse * L_sparse + lambda_epsilon * L_eps, isolating the contribution of v3.2's
    two-stage freeze-and-detach schedule.
    """

    def __init__(self, *args: Any, **kwargs: Any):
        super().__init__(*args, **kwargs)
        self.criterion = ACDMMKTv3_2Loss(
            beta_d_stage1=self.beta_d_stage1,
            lambda_sparse=self.lambda_sparse,
            lambda_epsilon=self.lambda_epsilon,
            kappa=self.kappa,
            single_stage_joint=True,
        )

    def train(self, stage1_epochs: int = 50, stage2_epochs: int = 0) -> Dict[str, Any]:
        """Execute single-stage joint training for `stage1_epochs` and evaluate best checkpoint."""
        self.logger.info("=" * 60)
        self.logger.info("=== ACD-MMKTv3.2 Single-Stage Joint Ablation (No Freeze / No Detach) ===")
        self.model.enable_single_stage_joint_ablation()
        self.scaler = self._make_grad_scaler()
        self.optimizer = self._build_optimizer(self.stage1_lr)
        self.scheduler = self._build_cosine_scheduler(
            optimizer=self.optimizer,
            lr=self.stage1_lr,
            eta_min=self.stage1_eta_min,
            warmup_epochs=self.stage1_warmup_epochs,
            num_epochs=stage1_epochs,
        )

        best_val_auc = 0.0
        best_epoch = 0
        best_diag: Dict[str, float] = {}
        patience_counter = 0
        best_model_path = os.path.join(self.save_dir, "best_model.pt")
        start_time = time.time()

        for epoch in range(stage1_epochs):
            t_epoch_start = time.time()
            current_lr = self.optimizer.param_groups[0]["lr"]

            train_metrics = self.train_epoch(epoch, stage=2)
            val_metrics = self.evaluate(self.val_loader, desc="Val-Single")
            stage_diag = self._compute_stage_diagnostics()

            if self.scheduler is not None:
                self.scheduler.step()
                if self.is_xla:
                    import torch_xla.core.xla_model as xm
                    xm.mark_step()

            epoch_dur = time.time() - t_epoch_start
            val_auc = val_metrics.get("auc", 0.0)
            val_acc = val_metrics.get("acc", 0.0)

            improved = val_auc > best_val_auc
            if improved:
                best_val_auc = val_auc
                best_epoch = epoch
                best_diag = stage_diag
                patience_counter = 0
                self._save_checkpoint(
                    path=best_model_path,
                    stage=2,
                    epoch=epoch,
                    best_val_auc=best_val_auc,
                    val_metrics=val_metrics,
                    stage_diag=stage_diag,
                )
            else:
                patience_counter += 1

            self.logger.info(
                f"[Single {epoch+1:02d}/{stage1_epochs:02d}] ({epoch_dur:.1f}s, lr={current_lr:.6f}) - "
                f"Loss: {train_metrics['loss']:.4f} (BCE: {train_metrics['bce']:.4f}, "
                f"CTT-IW: {train_metrics['diff']:.4f}, Eps: {train_metrics['eps']:.4f}) | "
                f"rho_content={stage_diag['rho_content_seen_mean']:.3f} | "
                f"Val AUC: {val_auc:.4f}, Val Acc: {val_acc:.4f} "
                f"{'[BEST]' if improved else f'(Patience: {patience_counter}/{self.stage1_patience})'}"
            )

            if patience_counter >= self.stage1_patience:
                self.logger.info(
                    f"Single-stage early stopping after {epoch+1} epochs "
                    f"(Best Val AUC: {best_val_auc:.4f} at epoch {best_epoch+1})."
                )
                break

        total_time_mins = (time.time() - start_time) / 60.0
        test_metrics: Dict[str, float] = {}
        if self.test_loader is not None and os.path.exists(best_model_path):
            ckpt = torch.load(best_model_path, map_location=self.device, weights_only=False)
            self.model.load_state_dict(ckpt["model_state_dict"])
            test_metrics = self.evaluate(self.test_loader, desc="Test-Single")

        return {
            "stage1": {
                "best_epoch": int(best_epoch),
                "best_val_auc": float(best_val_auc),
                "diagnostics": best_diag,
                "time_mins": float(total_time_mins),
                "checkpoint_path": best_model_path,
            },
            "stage2": {
                "skipped": True,
                "best_epoch": 0,
                "best_val_auc": float(best_val_auc),
                "diagnostics": best_diag,
                "time_mins": 0.0,
                "checkpoint_path": best_model_path,
            },
            "best_epoch": int(best_epoch),
            "best_val_auc": float(best_val_auc),
            "stage1_test_metrics": test_metrics,
            "test_metrics": test_metrics,
            "total_time_mins": float(total_time_mins),
        }


# ---------------------------------------------------------------------------
# Evaluation & Diagnostic Helpers
# ---------------------------------------------------------------------------

@torch.no_grad()
def _evaluate_predictions(
    model: torch.nn.Module,
    test_loader: DataLoader,
    mu_concept_prior: torch.Tensor,
    device: torch.device,
) -> Tuple[np.ndarray, np.ndarray]:
    """Run deterministic inference on test_loader using precomputed item bank cache."""
    model.eval()
    model.precompute_item_bank_cache(mu_concept_prior.to(device), chunk_size=256)
    preds, targets = [], []
    for batch in test_loader:
        batch = {k: (v.to(device, non_blocking=True) if isinstance(v, torch.Tensor) else v) for k, v in batch.items()}
        em = batch.get("eval_mask", batch["loss_mask"]).bool()
        out = model(batch, mu_concept_prior=mu_concept_prior.to(device), use_cache=True)
        if em.any():
            preds.append(out["probs"][em].detach().float().cpu().numpy())
            targets.append(batch["r_seq"][em].detach().cpu().numpy())
    model.clear_item_bank_cache()
    return np.concatenate(preds), np.concatenate(targets)


@torch.no_grad()
def _extract_item_bank_snapshot(
    model: torch.nn.Module,
    mu_concept_prior: torch.Tensor,
    device: torch.device,
) -> Dict[str, np.ndarray]:
    """Extract static item-level difficulty decomposition arrays from current model state."""
    model.eval()
    model.precompute_item_bank_cache(mu_concept_prior.to(device), chunk_size=256)
    props = model.cached_item_properties
    snap = {
        "tilde_mu": props["tilde_mu"].cpu().numpy(),
        "a_q": props["a_q"].cpu().numpy(),
        "epsilon_q": props["epsilon_q"].cpu().numpy(),
        "delta_mu_stem": props["delta_mu_stem"].cpu().numpy(),
        "delta_mu_sol": props["delta_mu_sol"].cpu().numpy(),
        "bar_lambda_q": props["bar_lambda_q"].cpu().numpy().reshape(-1),
    }
    model.clear_item_bank_cache()
    return snap


@torch.no_grad()
def _run_stress_test_drop100(
    model: torch.nn.Module,
    test_loader: DataLoader,
    mu_concept_prior: torch.Tensor,
    ctx: Dict[str, Any],
    device: torch.device,
) -> Dict[str, float]:
    """
    Fixed 100% Forced Missing-Image Stress Test:
    Explicitly zeroes batch["modality_masks"][..., 0] = 0.0 and runs use_cache=False
    so has_custom_masks=True enforces genuine visual channel removal on every visual item.
    """
    model.eval()
    model.clear_item_bank_cache()
    preds, targets = [], []
    mu_dev = mu_concept_prior.to(device)

    for batch in test_loader:
        batch_dev = {}
        for k, v in batch.items():
            if isinstance(v, torch.Tensor):
                batch_dev[k] = v.to(device, non_blocking=True).clone() if k == "modality_masks" else v.to(device, non_blocking=True)
            else:
                batch_dev[k] = v
        if "modality_masks" in batch_dev and batch_dev["modality_masks"] is not None:
            batch_dev["modality_masks"][..., 0] = 0.0
        em = batch_dev.get("eval_mask", batch_dev["loss_mask"]).bool()
        out = model(batch_dev, mu_concept_prior=mu_dev, use_cache=False)
        if em.any():
            preds.append(out["probs"][em].detach().float().cpu().numpy())
            targets.append(batch_dev["r_seq"][em].detach().cpu().numpy())

    p_drop = np.concatenate(preds)
    t_drop = np.concatenate(targets)
    vm = ctx["strata"]["q_stem_image"]
    return {
        "overall_auc": float(compute_binary_metrics(p_drop, t_drop)["auc"]),
        "visual_slice_auc": float(compute_binary_metrics(p_drop[vm], t_drop[vm])["auc"]) if np.any(vm) else float("nan"),
    }


def _compute_sign_contradiction_rate(content_sum: np.ndarray, eps_q: np.ndarray, mask: np.ndarray) -> float:
    """Compute fraction of masked items where residual epsilon_q opposes content deviation sign."""
    if not np.any(mask):
        return 0.0
    c_m = content_sum[mask]
    e_m = eps_q[mask]
    active = (np.abs(c_m) > 1e-6) & (np.abs(e_m) > 1e-6)
    if not np.any(active):
        return 0.0
    return float(np.mean((c_m[active] * e_m[active]) < 0.0))


def _run_psychometric_and_content_audit(
    stage1_snap: Optional[Dict[str, np.ndarray]],
    stage2_snap: Dict[str, np.ndarray],
    dataset_key: str,
    data_dir: str,
    static_bank: Dict[str, Any],
    irt_fit: Dict[str, Any],
    n_q_override: Optional[np.ndarray] = None,
    heldout_q_mask: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """
    Measure independent post-hoc 2PL-IRT alignment, Stage-1 vs Stage-2 content preservation
    (rho_content, Delta_stem/sol retention, sign contradiction rate), residual shrinkage,
    Eedi Task 3 pairs, and cognitive gate domain separation.
    """
    tmu = stage2_snap["tilde_mu"]
    aq = stage2_snap["a_q"]
    eps_q = stage2_snap["epsilon_q"]
    d_stem = stage2_snap["delta_mu_stem"]
    d_sol = stage2_snap["delta_mu_sol"]
    lam_all = stage2_snap["bar_lambda_q"]

    aux = torch.load(os.path.join(data_dir, "acd_v3_aux_metadata.pt"), map_location="cpu", weights_only=False)
    nq = n_q_override if n_q_override is not None else aux["N_q_folds"][0].numpy()
    warm = nq >= 30
    rare = (nq > 0) & (nq <= 10)
    all_le10 = (nq <= 10) & (~heldout_q_mask if heldout_q_mask is not None else True)
    ge50 = nq >= 50
    seen = nq > 0
    unseen = ~seen

    b_irt = irt_fit["b_q_irt"].numpy()
    a_irt = irt_fit["a_q_irt"].numpy()

    content_sum = d_stem + d_sol
    content_abs = np.abs(d_stem) + np.abs(d_sol)
    rho_content = content_abs / (content_abs + np.abs(eps_q) + 1e-8)

    s1_stem_std = float(np.std(stage1_snap["delta_mu_stem"])) if stage1_snap is not None else float(np.std(d_stem))
    s1_sol_std = float(np.std(stage1_snap["delta_mu_sol"])) if stage1_snap is not None else float(np.std(d_sol))
    s2_stem_std = float(np.std(d_stem))
    s2_sol_std = float(np.std(d_sol))

    res: Dict[str, Any] = {
        "tilde_mu_vs_b_irt_warm_spearman": safe_spearman(tmu[warm], b_irt[warm]) if np.sum(warm) >= 5 else {"rho": float("nan"), "n": int(np.sum(warm))},
        "tilde_mu_vs_b_irt_warm_pearson": safe_pearson(tmu[warm], b_irt[warm]) if np.sum(warm) >= 5 else {"r": float("nan"), "n": int(np.sum(warm))},
        "tilde_mu_vs_b_irt_rare_spearman": safe_spearman(tmu[all_le10], b_irt[all_le10]) if np.sum(all_le10) >= 5 else {"rho": float("nan"), "n": int(np.sum(all_le10))},
        "a_q_vs_a_irt_ge50_spearman": safe_spearman(aq[ge50], a_irt[ge50]) if np.sum(ge50) >= 5 else {"rho": float("nan"), "n": int(np.sum(ge50))},
        "a_q_vs_a_irt_ge50_pearson": safe_pearson(aq[ge50], a_irt[ge50]) if np.sum(ge50) >= 5 else {"r": float("nan"), "n": int(np.sum(ge50))},
        "a_q_mean": float(np.mean(aq)),
        "a_q_std": float(np.std(aq)),
        "a_q_cv": float(np.std(aq) / max(float(np.mean(aq)), 1e-8)),
        # Content-Preservation & Sign Contradiction Audit
        "delta_stem_std_stage1": s1_stem_std,
        "delta_stem_std_stage2": s2_stem_std,
        "delta_stem_retention_ratio": float(s2_stem_std / max(s1_stem_std, 1e-8)),
        "delta_sol_std_stage1": s1_sol_std,
        "delta_sol_std_stage2": s2_sol_std,
        "delta_sol_retention_ratio": float(s2_sol_std / max(s1_sol_std, 1e-8)),
        "abs_mean_delta_stem": float(np.mean(np.abs(d_stem))),
        "abs_mean_delta_sol": float(np.mean(np.abs(d_sol))),
        "rho_content_seen_mean": float(np.mean(rho_content[seen])) if np.any(seen) else 1.0,
        "rho_content_seen_median": float(np.median(rho_content[seen])) if np.any(seen) else 1.0,
        "rho_content_warm_mean": float(np.mean(rho_content[warm])) if np.any(warm) else 1.0,
        "rho_content_rare_mean": float(np.mean(rho_content[rare])) if np.any(rare) else 1.0,
        "sign_contradiction_seen_rate": _compute_sign_contradiction_rate(content_sum, eps_q, seen),
        "sign_contradiction_warm_rate": _compute_sign_contradiction_rate(content_sum, eps_q, warm),
        "sign_contradiction_rare_rate": _compute_sign_contradiction_rate(content_sum, eps_q, rare),
        # Residual shrinkage audit
        "epsilon_q_seen_mean": float(np.mean(eps_q[seen])) if np.any(seen) else 0.0,
        "epsilon_q_seen_std": float(np.std(eps_q[seen])) if np.any(seen) else 0.0,
        "epsilon_q_seen_abs_mean": float(np.mean(np.abs(eps_q[seen]))) if np.any(seen) else 0.0,
        "epsilon_q_warm_abs_mean": float(np.mean(np.abs(eps_q[warm]))) if np.any(warm) else 0.0,
        "epsilon_q_rare_abs_mean": float(np.mean(np.abs(eps_q[rare]))) if np.any(rare) else 0.0,
        "epsilon_q_seen_abs_max": float(np.max(np.abs(eps_q[seen]))) if np.any(seen) else 0.0,
        "epsilon_q_unseen_abs_max": float(np.max(np.abs(eps_q[unseen]))) if np.any(unseen) else 0.0,
    }
    if heldout_q_mask is not None and np.any(heldout_q_mask):
        res["epsilon_q_heldout_abs_max"] = float(np.max(np.abs(eps_q[heldout_q_mask])))

    if stage1_snap is not None and np.sum(warm) >= 5:
        res["stage1_tilde_mu_vs_b_irt_warm_spearman"] = safe_spearman(stage1_snap["tilde_mu"][warm], b_irt[warm])
        if np.sum(ge50) >= 5:
            res["stage1_a_q_vs_a_irt_ge50_spearman"] = safe_spearman(stage1_snap["a_q"][ge50], a_irt[ge50])

    if dataset_key == "eedi" and "task3_expert_pairs" in aux:
        res["task3"] = evaluate_task3_expert_pairs(aq, tmu, aux["task3_expert_pairs"])

    mod_masks = static_bank["modality_masks"].numpy()
    vis_mask = mod_masks[:, 0] > 0.5
    if dataset_key == "eedi":
        s_ctx = static_bank["question_static_ctx"].numpy()
        geom = lam_all[vis_mask & (s_ctx[:, 2] > 0.5)]
        alg = lam_all[vis_mask & (s_ctx[:, 3] > 0.5)]
        if len(geom) >= 5 and len(alg) >= 5:
            u_res = stats.mannwhitneyu(geom, alg, alternative="two-sided")
            res["gate_geom_vs_algebra"] = {
                "mean_geom": float(np.mean(geom)),
                "mean_algebra": float(np.mean(alg)),
                "cliffs_delta": float(cliffs_delta(geom, alg)),
                "mann_whitney_p": float(u_res.pvalue),
            }
    res["gate_visual_mean"] = float(np.mean(lam_all[vis_mask])) if np.any(vis_mask) else 0.0
    res["gate_non_visual_max_leak"] = float(np.max(np.abs(lam_all[~vis_mask]))) if np.any(~vis_mask) else 0.0
    return res


def _save_sample_explanation(
    model: torch.nn.Module,
    test_loader: DataLoader,
    data_dir: str,
    mu_prior: torch.Tensor,
    device: torch.device,
    out_md_path: str,
) -> None:
    """Extract and save one 4-Tier LLTM-R explainability report sample."""
    aux_path = os.path.join(data_dir, "acd_v3_aux_metadata.pt")
    engine = ACDv3ExplainabilityEngine(model=model, aux_metadata_path=aux_path, device=device)
    first_batch = next(iter(test_loader))
    explanation = engine.explain_interaction(
        batch=first_batch,
        sample_idx=0,
        target_step=-1,
        mu_concept_prior=mu_prior.to(device),
    )
    report_md = engine.format_markdown_report(explanation)
    with open(out_md_path, "w", encoding="utf-8") as f:
        f.write(report_md)


# ---------------------------------------------------------------------------
# Single Experiment Runner (Fold 0)
# ---------------------------------------------------------------------------

def execute_validation_experiment(
    spec: V32ValidationSpec,
    dataset_key: str,
    profile_cfg: Dict[str, Any],
    stage1_epochs_override: Optional[int],
    stage2_epochs_override: Optional[int],
    out_root: str,
    force: bool,
    drive_backup_dir: Optional[str],
    logger: Any,
) -> Dict[str, Any]:
    """Train, evaluate, audit, and persist one Fold-0 supplementary validation experiment."""
    exp_dir = os.path.join(out_root, dataset_key, spec.exp_id)
    res_json_path = os.path.join(exp_dir, "result.json")

    if os.path.exists(res_json_path) and not force:
        logger.info(f"[SKIP] {dataset_key}/{spec.exp_id} already completed.")
        with open(res_json_path, "r", encoding="utf-8") as f:
            return json.load(f)

    os.makedirs(exp_dir, exist_ok=True)
    is_v3_1 = (spec.kind == "v3_1_cold_start")

    ds_cfg = load_yaml_config("configs/dataset/eedi_task34.yaml" if dataset_key == "eedi" else "configs/dataset/xes3g5m.yaml")
    if is_v3_1:
        tr_cfg = load_yaml_config("configs/train_acd_mmkt_v3_1_eedi.yaml" if dataset_key == "eedi" else "configs/train_acd_mmkt_v3_1.yaml")
        model_cfg = load_yaml_config("configs/model/acd_mmkt_v3_1.yaml")
        model_family = "acd_mmkt_v3_1"
    else:
        tr_cfg = load_yaml_config("configs/train_acd_mmkt_v3_2_eedi.yaml" if dataset_key == "eedi" else "configs/train_acd_mmkt_v3_2.yaml")
        model_cfg = load_yaml_config("configs/model/acd_mmkt_v3_2.yaml")
        model_family = "acd_mmkt_v3_2"

    paths = resolve_dataset_paths(dataset_key=dataset_key, dataset_cfg=ds_cfg, train_cfg=tr_cfg, model_family=model_family)
    data_dir = paths["data_dir"]

    tr_merged = copy.deepcopy(tr_cfg)
    for k, v in profile_cfg.items():
        tr_merged[k] = v
    for k, v in spec.train_overrides.items():
        tr_merged[k] = v
    if stage1_epochs_override is not None:
        tr_merged["stage1_epochs"] = stage1_epochs_override
        tr_merged["num_epochs"] = stage1_epochs_override
    if stage2_epochs_override is not None:
        tr_merged["stage2_epochs"] = stage2_epochs_override

    seed = int(tr_merged.get("seed", 42))
    set_seed(seed)

    device_str = str(tr_merged.get("device", "cuda:0" if torch.cuda.is_available() else "cpu"))
    device = torch.device(device_str)
    precision = str(tr_merged.get("precision", "amp_fp16" if device.type == "cuda" else "fp32"))
    batch_size = int(tr_merged.get("batch_size", 64))
    test_batch_size = int(tr_merged.get("test_batch_size", 128))
    num_workers = int(tr_merged.get("num_workers", 2))
    grad_accum = int(tr_merged.get("grad_accum_steps", 1))
    p_drop = float(tr_merged.get("p_drop", 0.15))

    default_pd = "diagnostic" if (is_v3_1 and dataset_key == "eedi") else tr_merged.get("post_diag_mode", "none")
    post_diag_mode = str(spec.model_overrides.get("post_diag_mode", default_pd))
    num_questions = int(ds_cfg.get("num_questions", 7652))
    num_kcs = int(ds_cfg.get("num_kcs", 1175))

    train_loader, val_loader, test_loader, static_bank = get_dataloaders_for_dataset(
        dataset_key=dataset_key,
        data_dir=data_dir,
        val_fold=0,
        model_type=model_family,
        batch_size=batch_size,
        test_batch_size=test_batch_size,
        p_drop=p_drop,
        test_stride=int(tr_merged.get("test_stride", 100)),
        num_workers=num_workers,
        test_split=str(tr_merged.get("test_split", "unified")),
    )

    item_bank_meta = train_loader.dataset.get_static_item_bank()
    n_q = item_bank_meta.get("N_q")
    d_q = item_bank_meta.get("D_q")
    mu_concept_prior = item_bank_meta.get("mu_concept")

    is_cold_start = spec.kind in ("v3_2_cold_start", "v3_1_cold_start")
    heldout_q_mask_item: Optional[np.ndarray] = None
    if is_cold_start:
        heldout_q_mask_item, n_q, d_q = apply_clean_cold_start_mask(
            train_loader=train_loader,
            val_loader=val_loader,
            num_questions=num_questions,
            n_q=n_q,
            d_q=d_q,
            seed=42,
            holdout_ratio=0.15,
        )

    m_kwargs: Dict[str, Any] = {
        "d_raw_txt": int(model_cfg.get("d_raw_txt", 768)),
        "d_raw_img": int(model_cfg.get("d_raw_img", 768)),
        "d_model": int(model_cfg.get("d_model", 128)),
        "num_heads": int(model_cfg.get("num_heads", 4)),
        "max_seq_len": int(model_cfg.get("max_seq_len", 200)),
        "dropout": float(model_cfg.get("dropout", 0.15)),
        "p_drop": p_drop,
        "concept_mode": str(model_cfg.get("concept_mode", "pairwise_gcn")),
        "gcn_layers": int(model_cfg.get("gcn_layers", 1)),
        "gamma_vis": float(model_cfg.get("gamma_vis", 1.5)),
        "delta_a": float(model_cfg.get("delta_a", 0.1)),
        "use_solution": bool(model_cfg.get("use_solution", True)),
        "use_visual": bool(model_cfg.get("use_visual", True)),
        "use_exercise_attn": bool(model_cfg.get("use_exercise_attn", True)),
        "use_lltm_r_residual": bool(model_cfg.get("use_lltm_r_residual", True)),
        "post_diag_mode": post_diag_mode,
    }
    m_kwargs.update(spec.model_overrides)
    m_kwargs["post_diag_mode"] = post_diag_mode

    s1_snap: Optional[Dict[str, np.ndarray]] = None
    s1_metrics: Dict[str, float] = {}
    s1_slice_aucs: Dict[str, float] = {}

    if is_v3_1:
        # Leak-free Cold-Start 2PL-IRT refit strictly on the 85% seen items
        cold_irt_path = os.path.join(exp_dir, f"{dataset_key}_fold0_offline_2pl_irt_cold15.pt")
        irt_fit = fit_offline_2pl_irt_fold_train(
            dataset_key=dataset_key,
            data_dir=data_dir,
            num_questions=num_questions,
            out_path=cold_irt_path,
            device=device,
            val_fold=0,
            exclude_q_mask=heldout_q_mask_item,
        )
        model = ACDMMKTv3_1(static_item_bank=static_bank, **m_kwargs)
        n_params = int(sum(p.numel() for p in model.parameters() if p.requires_grad))
        logger.info(f"[{dataset_key.upper()} | {spec.exp_id}] v3.1 Cold-Start params={n_params:,} | cfg={m_kwargs}")

        num_epochs = int(tr_merged.get("num_epochs", 50))
        trainer = ACDMMKTv3_1Trainer(
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            b_q_irt=irt_fit["b_q_irt"],
            test_loader=test_loader,
            n_q=n_q,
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
            model_cfg={**m_kwargs, "dataset_name": paths["display_name"], "num_questions": num_questions, "num_kcs": num_kcs},
            warmup_epochs=int(tr_merged.get("warmup_epochs", 2)),
            eta_min=float(tr_merged.get("eta_min", 1e-5)),
            beta_d=float(tr_merged.get("beta_d", 0.20)),
            lambda_sparse=float(tr_merged.get("lambda_sparse", 0.01)),
            lambda_epsilon=float(tr_merged.get("lambda_epsilon", 0.01)),
            kappa=float(tr_merged.get("kappa", 10.0)),
            logger=logger,
        )
        tr_res = trainer.train(num_epochs=num_epochs)
        tr_res_wrapped = {
            "stage1": {"best_epoch": int(tr_res["best_epoch"]), "best_val_auc": float(tr_res["best_val_auc"]), "time_mins": float(tr_res["total_time_mins"])},
            "stage2": {"skipped": True, "best_epoch": 0, "best_val_auc": float(tr_res["best_val_auc"]), "time_mins": 0.0},
            "best_epoch": int(tr_res["best_epoch"]),
            "best_val_auc": float(tr_res["best_val_auc"]),
            "total_time_mins": float(tr_res["total_time_mins"]),
        }
    else:
        if d_q is None:
            raise RuntimeError(f"Missing fold-specific CTT difficulty D_q in {data_dir}.")
        model = ACDMMKTv3_2(static_item_bank=static_bank, **m_kwargs)
        n_params = int(sum(p.numel() for p in model.parameters()))
        logger.info(f"[{dataset_key.upper()} | {spec.exp_id}] v3.2 params={n_params:,} | cfg={m_kwargs}")

        stage1_epochs = int(tr_merged.get("stage1_epochs", 50))
        stage2_epochs = int(tr_merged.get("stage2_epochs", 20))
        trainer_cls = SingleStageV32Trainer if spec.kind == "v3_2_single_stage" else ACDMMKTv3_2Trainer
        trainer = trainer_cls(
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            d_q=d_q,
            test_loader=test_loader,
            n_q=n_q,
            mu_concept_prior=mu_concept_prior,
            stage1_lr=float(tr_merged.get("stage1_lr", 1e-3)),
            stage2_lr=float(tr_merged.get("stage2_lr", 2e-4)),
            weight_decay=float(tr_merged.get("weight_decay", 1e-4)),
            max_grad_norm=float(tr_merged.get("max_grad_norm", 1.0)),
            stage1_patience=int(tr_merged.get("stage1_patience", 10)),
            stage2_patience=int(tr_merged.get("stage2_patience", 7)),
            device=device,
            precision=precision,
            grad_accum_steps=grad_accum,
            save_dir=exp_dir,
            val_fold=0,
            model_cfg={**m_kwargs, "dataset_name": paths["display_name"], "num_questions": num_questions, "num_kcs": num_kcs},
            stage1_warmup_epochs=int(tr_merged.get("stage1_warmup_epochs", 2)),
            stage2_warmup_epochs=int(tr_merged.get("stage2_warmup_epochs", 1)),
            stage1_eta_min=float(tr_merged.get("stage1_eta_min", 1e-5)),
            stage2_eta_min=float(tr_merged.get("stage2_eta_min", 1e-5)),
            beta_d_stage1=float(tr_merged.get("beta_d_stage1", 0.10)),
            lambda_sparse=float(tr_merged.get("lambda_sparse", 0.005)),
            lambda_epsilon=float(tr_merged.get("lambda_epsilon", 0.05)),
            kappa=float(tr_merged.get("kappa", 10.0)),
            stage2_freeze_sub1=bool(tr_merged.get("stage2_freeze_sub1", False)),
            logger=logger,
        )
        tr_res_wrapped = trainer.train(stage1_epochs=stage1_epochs, stage2_epochs=stage2_epochs)

    ctx = build_aligned_test_context(dataset_key, data_dir)

    # Evaluate Stage 1 if present (two-stage runs)
    s1_ckpt_path = os.path.join(exp_dir, "best_stage1_model.pt")
    if (not is_v3_1) and spec.kind != "v3_2_single_stage" and os.path.exists(s1_ckpt_path):
        ckpt1 = torch.load(s1_ckpt_path, map_location=device, weights_only=False)
        model.load_state_dict(ckpt1["model_state_dict"])
        model.eval()
        s1_preds, s1_targets = _evaluate_predictions(model, test_loader, mu_concept_prior, device)
        np.save(os.path.join(exp_dir, "stage1_test_predictions.npy"), s1_preds)
        s1_metrics = compute_binary_metrics(s1_preds, s1_targets)
        s1_metrics["student_macro_auc"] = student_macro_auc(s1_preds, s1_targets, ctx["student_index"])["macro_auc"]
        s1_snap = _extract_item_bank_snapshot(model, mu_concept_prior, device)
        for skey in ("q_stem_image", "q_text_only", "freq_rare_le10", "multi_kc"):
            if skey in ctx["strata"]:
                sm = ctx["strata"][skey]
                if np.sum(sm) >= 20 and len(np.unique(s1_targets[sm])) == 2:
                    s1_slice_aucs[skey] = float(compute_binary_metrics(s1_preds[sm], s1_targets[sm])["auc"])

    # Evaluate Final Checkpoint
    ckpt2 = torch.load(os.path.join(exp_dir, "best_model.pt"), map_location=device, weights_only=False)
    model.load_state_dict(ckpt2["model_state_dict"])
    model.eval()

    preds, targets = _evaluate_predictions(model, test_loader, mu_concept_prior, device)
    np.save(os.path.join(exp_dir, "test_predictions.npy"), preds)
    np.save(os.path.join(exp_dir, "test_targets.npy"), targets)

    bm = compute_binary_metrics(preds, targets)
    bm["student_macro_auc"] = student_macro_auc(preds, targets, ctx["student_index"])["macro_auc"]

    slice_aucs: Dict[str, float] = {}
    for skey in (
        "q_stem_image",
        "q_text_only",
        "freq_rare_le10",
        "multi_kc",
        "long_gap_1d",
        "long_gap_7d",
        "kc_first_exposure",
        "after_dom_misconception",
        "after_overconfident_error",
    ):
        if skey in ctx["strata"]:
            sm = ctx["strata"][skey]
            if np.sum(sm) >= 20 and len(np.unique(targets[sm])) == 2:
                slice_aucs[skey] = float(compute_binary_metrics(preds[sm], targets[sm])["auc"])

    # Post-Hoc Independent Audits
    if not is_v3_1:
        irt_path = (
            os.path.join(exp_dir, f"{dataset_key}_fold0_offline_2pl_irt_cold15.pt")
            if is_cold_start
            else os.path.join("outputs/reports/acd_mmkt_v3/local_validation", f"{dataset_key}_fold0_offline_2pl_irt.pt")
        )
        irt_fit = fit_offline_2pl_irt_fold_train(
            dataset_key=dataset_key,
            data_dir=data_dir,
            num_questions=num_questions,
            out_path=irt_path,
            device=device,
            val_fold=0,
            exclude_q_mask=heldout_q_mask_item,
        )

    s2_snap = _extract_item_bank_snapshot(model, mu_concept_prior, device)
    n_q_np = n_q.cpu().numpy() if is_cold_start and n_q is not None else None
    psych_res = _run_psychometric_and_content_audit(
        stage1_snap=s1_snap,
        stage2_snap=s2_snap,
        dataset_key=dataset_key,
        data_dir=data_dir,
        static_bank=static_bank,
        irt_fit=irt_fit,
        n_q_override=n_q_np,
        heldout_q_mask=heldout_q_mask_item,
    )

    mono_max_w = None if dataset_key == "eedi" else 300
    mono_res = run_c12_monotonicity_audit(dataset_key, model, ctx, mu_concept_prior, device, max_windows=mono_max_w)

    if bool(m_kwargs.get("use_visual", True)):
        stress_res = _run_stress_test_drop100(model, test_loader, mu_concept_prior, ctx, device)
    else:
        stress_res = {"skipped": True, "overall_auc": bm["auc"], "visual_slice_auc": slice_aucs.get("q_stem_image", float("nan"))}

    _save_sample_explanation(model, test_loader, data_dir, mu_concept_prior, device, os.path.join(exp_dir, "explain_sample.md"))

    extra: Dict[str, Any] = {}
    if is_cold_start and heldout_q_mask_item is not None:
        unseen_eval = heldout_q_mask_item[ctx["q_ids"]]
        extra["cold_start_unseen_auc"] = float(compute_binary_metrics(preds[unseen_eval], targets[unseen_eval])["auc"])
        extra["cold_start_seen_auc"] = float(compute_binary_metrics(preds[~unseen_eval], targets[~unseen_eval])["auc"])
        extra["cold_start_unseen_count"] = int(np.sum(unseen_eval))
        extra["cold_start_seen_count"] = int(np.sum(~unseen_eval))
        extra["epsilon_q_heldout_abs_max"] = float(psych_res.get("epsilon_q_heldout_abs_max", 0.0))

    payload: Dict[str, Any] = {
        "exp_id": spec.exp_id,
        "suite": spec.suite,
        "component": spec.component,
        "kind": spec.kind,
        "priority": spec.priority,
        "seed": seed,
        "title": spec.title,
        "dataset": dataset_key,
        "num_params": n_params,
        "model_cfg": m_kwargs,
        "train_overrides": spec.train_overrides,
        "stage1": {
            "best_epoch": int(tr_res_wrapped["stage1"]["best_epoch"]),
            "best_val_auc": float(tr_res_wrapped["stage1"]["best_val_auc"]),
            "time_mins": float(tr_res_wrapped["stage1"]["time_mins"]),
            "test_metrics": s1_metrics,
            "slice_aucs": s1_slice_aucs,
        },
        "stage2": {
            "skipped": bool(tr_res_wrapped["stage2"].get("skipped", False)),
            "best_epoch": int(tr_res_wrapped["stage2"]["best_epoch"]),
            "best_val_auc": float(tr_res_wrapped["stage2"]["best_val_auc"]),
            "time_mins": float(tr_res_wrapped["stage2"]["time_mins"]),
        },
        "best_epoch": int(tr_res_wrapped["best_epoch"]),
        "best_val_auc": float(tr_res_wrapped["best_val_auc"]),
        "total_time_mins": float(tr_res_wrapped["total_time_mins"]),
        "test_metrics": bm,
        "slice_aucs": slice_aucs,
        "psychometric": psych_res,
        "monotonicity": mono_res,
        "stress_test_drop100": stress_res,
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


# ---------------------------------------------------------------------------
# Report Synthesizer (Suites 1-4 + Paired Bootstrap/DeLong/Holm-Bonferroni)
# ---------------------------------------------------------------------------

def _discover_reference_predictions(dataset_key: str) -> Dict[str, np.ndarray]:
    """Locate available Fold-0 reference test_predictions.npy from v3.2, v3.1, v3.0, and SOTA baselines."""
    refs: Dict[str, np.ndarray] = {}
    ckpt_v3 = f"outputs/checkpoints/acd_mmkt_v3/{dataset_key}"
    colab_v3 = "outputs/checkpoints/acd_mmkt_v3/colab_fold0_validation"

    candidate_paths: Dict[str, List[str]] = {
        "v3_2_pairwise_gcn": [
            f"outputs/checkpoints/acd_mmkt_v3_2_fold0/{dataset_key}/v3_2_pairwise_gcn/test_predictions.npy",
            f"outputs/checkpoints/acd_mmkt_v3_2/fold0/{dataset_key}/v3_2_pairwise_gcn/test_predictions.npy",
        ],
        "v3_1_pairwise_gcn": [
            f"outputs/checkpoints/acd_mmkt_v3_1_fold0/{dataset_key}/v3_1_pairwise_gcn/test_predictions.npy",
            f"outputs/checkpoints/acd_mmkt_v3_1/fold0/{dataset_key}/v3_1_pairwise_gcn/test_predictions.npy",
        ],
        "v3_1_standard": [
            f"outputs/checkpoints/acd_mmkt_v3_1_fold0/{dataset_key}/v3_1_standard/test_predictions.npy",
            f"outputs/checkpoints/acd_mmkt_v3_1/fold0/{dataset_key}/v3_1_standard/test_predictions.npy",
        ],
        "v3_1_no_vpost": [
            f"outputs/checkpoints/acd_mmkt_v3_1_fold0/{dataset_key}/v3_1_no_vpost/test_predictions.npy",
            f"outputs/checkpoints/acd_mmkt_v3_1/fold0/{dataset_key}/v3_1_no_vpost/test_predictions.npy",
        ],
        "ref_v3_full": [
            os.path.join(ckpt_v3, "acd_mmkt_v3_full_5fold/acd_mmkt_v3_fold0/test_predictions.npy"),
        ],
        "sota_akt_early_fusion": [
            os.path.join(colab_v3, dataset_key, "sota_akt_early_fusion/test_predictions.npy"),
        ],
        "c10_pairwise_realtime_repair": [
            os.path.join(colab_v3, dataset_key, "c10_pairwise_realtime_repair/test_predictions.npy"),
        ],
        "acd_mmkt_v3_repaired_full": [
            os.path.join(colab_v3, dataset_key, "acd_mmkt_v3_repaired_full/test_predictions.npy"),
        ],
    }

    for name, paths in candidate_paths.items():
        for path in paths:
            if os.path.exists(path):
                refs[name] = np.load(path).astype(np.float64)
                break
    return refs


def synthesize_v3_2_validation_report(
    datasets: List[str],
    out_root: str,
    report_md_path: str = "outputs/reports/acd_mmkt_v3_2/acd_mmkt_v3_2_colab_fold0_validation_results.md",
    report_json_path: str = "outputs/reports/acd_mmkt_v3_2/acd_mmkt_v3_2_colab_fold0_validation_results.json",
) -> None:
    """Aggregate supplementary Fold-0 results for ACD-MMKTv3.2, run paired tests, and export MD + JSON."""
    lines = [
        "# Kết Quả Chiến Dịch Kiểm Định Bổ Sung Fold 0 Cho ACD-MMKTv3.2 (Google Colab)",
        "",
        "Tổng hợp toàn bộ thí nghiệm kiểm định bổ sung của **ACD-MMKTv3.2** trên **Fold 0**:",
        "- **Suite 1:** Đối sánh công bằng `v3_2_with_vpost` (Eedi), `v3_2_zero_layer` (C5), và `v3_2_lite` (C9).",
        "- **Suite 2:** Ablation cơ chế hai pha bảo toàn nội dung & hàm mục tiêu nội sinh (`single_stage_ctt`, `stage2_freeze_sub1`, `stage2_eps_tuned`, `no_ctt_stage1`).",
        "- **Suite 3:** Kiểm chuẩn **Cold-Start 15% Unseen-Question** sạch tuyệt đối (`v3_2_cold_start`, `v3_2_cold_start_with_vpost`, `v3_1_cold_start`).",
        "- **Suite 4 (Extended):** Ablation luồng đa phương thức (`wo_visual`, `wo_solution`) và độ ổn định đa seed (`42, 1024, 2025`).",
        "",
    ]
    master_json: Dict[str, Any] = {}

    for ds in datasets:
        ds_dir = os.path.join(out_root, ds)
        if not os.path.exists(ds_dir):
            continue

        data_dir = "data/processed/Eedi" if ds == "eedi" else "data/processed/XES3G5M"
        ctx = build_aligned_test_context(ds, data_dir)
        targets = ctx["targets"]
        student_idx = ctx["student_index"]

        exp_records: Dict[str, Dict[str, Any]] = {}
        pred_map: Dict[str, np.ndarray] = {}
        point_map: Dict[str, Dict[str, float]] = {}

        refs = _discover_reference_predictions(ds)
        ref_metrics_map: Dict[str, Dict[str, float]] = {}
        for rname, rpreds in refs.items():
            if len(rpreds) == len(targets):
                pred_map[rname] = rpreds
                rm = compute_binary_metrics(rpreds, targets)
                rm["student_macro_auc"] = student_macro_auc(rpreds, targets, student_idx)["macro_auc"]
                point_map[rname] = rm
                ref_metrics_map[rname] = rm

        for sub in sorted(os.listdir(ds_dir)):
            rj = os.path.join(ds_dir, sub, "result.json")
            pp = os.path.join(ds_dir, sub, "test_predictions.npy")
            if not os.path.exists(rj):
                continue
            with open(rj, "r", encoding="utf-8") as f:
                rec = json.load(f)
            exp_records[sub] = rec
            if os.path.exists(pp) and "test_metrics" in rec:
                pred_map[sub] = np.load(pp).astype(np.float64)
                point_map[sub] = rec["test_metrics"]

        if not exp_records:
            continue

        # Paired statistical tests for full-split experiments against available references
        non_cold_ids = [
            eid for eid, rec in exp_records.items()
            if rec.get("kind") not in ("v3_2_cold_start", "v3_1_cold_start") and eid in pred_map
        ]
        available_refs = [
            r for r in (
                "v3_2_pairwise_gcn",
                "v3_1_pairwise_gcn",
                "v3_1_no_vpost",
                "v3_1_standard",
                "ref_v3_full",
                "sota_akt_early_fusion",
                "c10_pairwise_realtime_repair",
                "acd_mmkt_v3_repaired_full",
            )
            if r in pred_map
        ]
        comparisons: Dict[str, Dict[str, Any]] = {}
        if available_refs and non_cold_ids:
            sub_pred_map = {k: pred_map[k] for k in set(available_refs) | set(non_cold_ids)}
            sub_point_map = {k: point_map[k] for k in sub_pred_map}
            boot = StudentClusterBootstrap(sub_pred_map, targets, student_idx, num_replicates=2000, seed=2026)
            reps = boot.run()
            bsum = boot.summarize(reps, sub_point_map, alpha=0.05)
            dl = delong_pairwise_tests(sub_pred_map, targets)

            for ref_key in available_refs:
                p_boot_raw, p_dl_raw = {}, {}
                comp_rows: Dict[str, Any] = {}
                for exp_id in non_cold_ids:
                    if exp_id == ref_key:
                        continue
                    pk = f"{ref_key}__vs__{exp_id}"
                    if pk in bsum["pairwise"] and pk in dl:
                        row = bsum["pairwise"][pk]
                        d_row = dl[pk]
                        p_boot_raw[exp_id] = float(row["p_value_auc"])
                        p_dl_raw[exp_id] = float(d_row["p_value"])
                        comp_rows[exp_id] = {
                            "delta_auc": float(point_map[exp_id]["auc"] - point_map[ref_key]["auc"]),
                            "ci95_low": float(-row["delta_auc_ci_high"]),
                            "ci95_high": float(-row["delta_auc_ci_low"]),
                            "p_boot": float(row["p_value_auc"]),
                            "p_delong": float(d_row["p_value"]),
                        }
                hb_b = holm_bonferroni(p_boot_raw) if p_boot_raw else {}
                hb_d = holm_bonferroni(p_dl_raw) if p_dl_raw else {}
                for exp_id in comp_rows:
                    comp_rows[exp_id]["p_boot_holm"] = float(hb_b[exp_id])
                    comp_rows[exp_id]["p_delong_holm"] = float(hb_d[exp_id])
                comparisons[ref_key] = comp_rows

        master_json[ds] = {
            "ref_metrics": ref_metrics_map,
            "experiments": exp_records,
            "comparisons": comparisons,
        }

        lines.append(f"## Tập dữ liệu: {ds.upper()} (Fold 0)")
        lines.append("")
        if ref_metrics_map:
            lines.append("**Mốc tham chiếu Fold-0 đã liên kết:**")
            for rname, rm in ref_metrics_map.items():
                lines.append(
                    f"- `{rname}`: AUC = `{rm['auc']:.4f}`, ACC = `{rm['acc']*100:.2f}%`, "
                    f"Brier = `{rm['brier']:.4f}`, ECE = `{rm['ece']:.4f}`"
                )
            lines.append("")

        primary_ref = "v3_2_pairwise_gcn" if "v3_2_pairwise_gcn" in comparisons else (available_refs[0] if available_refs else None)
        ref_label = primary_ref or "Ref"

        # Table 1: Suite 1 & Suite 2 & Suite 4 Full-Split Experiments
        full_recs = [(eid, rec) for eid, rec in sorted(exp_records.items()) if rec.get("suite") in (1, 2, 4)]
        if full_recs:
            lines.append(f"### 1. Hiệu Năng Dự Đoán & Đối Sánh Với `{ref_label}` (Suites 1, 2, 4 — `{ds.upper()}`)")
            lines.append(
                f"| Suite | Mã thí nghiệm | Seed | Params | S1 AUC | Final AUC | ACC (%) | Brier | ECE | ΔAUC vs `{ref_label}` [95% CI] | p_boot (Holm) | p_DeLong (Holm) |"
            )
            lines.append("| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
            for eid, rec in full_recs:
                tm = rec["test_metrics"]
                s1_auc = rec.get("stage1", {}).get("test_metrics", {}).get("auc", float("nan"))
                s1_str = f"{s1_auc:.4f}" if np.isfinite(s1_auc) else "—"
                comp = comparisons.get(primary_ref, {}).get(eid, {}) if primary_ref else {}
                d_str = f"{comp['delta_auc']:+.4f} [{comp['ci95_low']:+.4f}, {comp['ci95_high']:+.4f}]" if comp else "—"
                pb_str = f"{comp['p_boot_holm']:.3e}" if comp else "—"
                pd_str = f"{comp['p_delong_holm']:.3e}" if comp else "—"
                lines.append(
                    f"| {rec['suite']} | `{eid}` | {rec.get('seed', 42)} | {rec.get('num_params', 0):,} | {s1_str} | "
                    f"**{tm['auc']:.4f}** | {tm['acc']*100:.2f}% | {tm['brier']:.4f} | {tm['ece']:.4f} | "
                    f"{d_str} | {pb_str} | {pd_str} |"
                )
            lines.append("")

            # Cross-reference highlights vs v3.1 / v3.0 / SOTA
            other_refs = [r for r in available_refs if r != primary_ref]
            if other_refs and non_cold_ids:
                lines.append(f"### 2. Đối Chiếu Trực Tiếp Với Các Mốc v3.1, v3.0 & SOTA (`{ds.upper()}`)")
                for rname in other_refs:
                    for eid, comp in sorted(comparisons.get(rname, {}).items()):
                        lines.append(
                            f"- `{eid}` vs `{rname}`: ΔAUC = `{comp['delta_auc']:+.4f}` "
                            f"[{comp['ci95_low']:+.4f}, {comp['ci95_high']:+.4f}] "
                            f"($p_{{\\text{{boot, Holm}}}} = {comp['p_boot_holm']:.3e}$, "
                            f"$p_{{\\text{{DeLong, Holm}}}} = {comp['p_delong_holm']:.3e}$)"
                        )
                lines.append("")

            # Table 3: Tier-2 Content Preservation, Sign Contradiction & Psychometrics
            lines.append(f"### 3. Kiểm Toán Bảo Toàn Nội Dung Tầng 2, Mâu Thuẫn Dấu & 2PL-IRT (`{ds.upper()}`)")
            lines.append(
                "| Mã thí nghiệm | std(Δμ_stem) S1→S2 (%) | std(Δμ_sol) S1→S2 (%) | ρ_content (Seen/Warm/Rare) | Mâu thuẫn dấu (Seen/Rare) | |ε_q| Mean (Warm/Rare) | ρ(μ̃, b_IRT) Warm | ρ(a_q, a_IRT) | Viol (%) |"
            )
            lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
            for eid, rec in full_recs:
                ps = rec.get("psychometric", {})
                mn = rec.get("monotonicity", {})
                lines.append(
                    f"| `{eid}` | "
                    f"{ps.get('delta_stem_std_stage1', 0.0):.3f}→{ps.get('delta_stem_std_stage2', 0.0):.3f} ({ps.get('delta_stem_retention_ratio', 1.0)*100:.1f}%) | "
                    f"{ps.get('delta_sol_std_stage1', 0.0):.3f}→{ps.get('delta_sol_std_stage2', 0.0):.3f} ({ps.get('delta_sol_retention_ratio', 1.0)*100:.1f}%) | "
                    f"{ps.get('rho_content_seen_mean', 1.0)*100:.1f}% / {ps.get('rho_content_warm_mean', 1.0)*100:.1f}% / {ps.get('rho_content_rare_mean', 1.0)*100:.1f}% | "
                    f"{ps.get('sign_contradiction_seen_rate', 0.0)*100:.1f}% / {ps.get('sign_contradiction_rare_rate', 0.0)*100:.1f}% | "
                    f"{ps.get('epsilon_q_warm_abs_mean', 0.0):.4f} / {ps.get('epsilon_q_rare_abs_mean', 0.0):.4f} | "
                    f"{ps.get('tilde_mu_vs_b_irt_warm_spearman', {}).get('rho', float('nan')):.4f} | "
                    f"{ps.get('a_q_vs_a_irt_ge50_spearman', {}).get('rho', float('nan')):.4f} | "
                    f"{mn.get('dphat_dmu_gt_0_violation_rate_pct', float('nan')):.4f}% |"
                )
            lines.append("")

        # Table 4: Suite 3 Cold-Start 15% Unseen-Question Results
        cold_recs = [(eid, rec) for eid, rec in sorted(exp_records.items()) if rec.get("suite") == 3]
        if cold_recs:
            lines.append(f"### 4. Kiểm Chuẩn Cold-Start 15% Unseen-Question (`{ds.upper()}`)")
            lines.append(
                "| Mã thí nghiệm | Params | Overall AUC | **Unseen AUC (15%)** | Seen AUC (85%) | Brier | ECE | |ε_q| Held-Out Max | Viol (%) |"
            )
            lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
            for eid, rec in cold_recs:
                tm = rec["test_metrics"]
                ex = rec.get("extra", {})
                mn = rec.get("monotonicity", {})
                lines.append(
                    f"| `{eid}` | {rec.get('num_params', 0):,} | {tm['auc']:.4f} | "
                    f"**{ex.get('cold_start_unseen_auc', float('nan')):.4f}** | "
                    f"{ex.get('cold_start_seen_auc', float('nan')):.4f} | "
                    f"{tm['brier']:.4f} | {tm['ece']:.4f} | "
                    f"{ex.get('epsilon_q_heldout_abs_max', 0.0):.4f} | "
                    f"{mn.get('dphat_dmu_gt_0_violation_rate_pct', float('nan')):.4f}% |"
                )
            lines.append("")

    os.makedirs(os.path.dirname(report_md_path), exist_ok=True)
    with open(report_md_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    with open(report_json_path, "w", encoding="utf-8") as f:
        json.dump(master_json, f, indent=2)
    print(f"Synthesized ACD-MMKTv3.2 Validation Report -> {report_md_path}")


# ---------------------------------------------------------------------------
# CLI Entry Point
# ---------------------------------------------------------------------------

def filter_experiments(
    suite: str,
    priority: str,
    dataset_arg: str,
    exp_ids_arg: Optional[str],
) -> List[Tuple[str, V32ValidationSpec]]:
    """Select ordered (dataset_key, spec) pairs matching CLI filters."""
    datasets = ["eedi", "xes3g5m"] if dataset_arg == "both" else [dataset_arg]
    explicit_ids = [e.strip() for e in exp_ids_arg.split(",") if e.strip()] if exp_ids_arg else None
    if explicit_ids:
        for eid in explicit_ids:
            if eid not in EXP_BY_ID:
                raise ValueError(f"Unknown experiment ID '{eid}'. Available: {list(EXP_BY_ID.keys())}")

    selected: List[Tuple[str, V32ValidationSpec]] = []
    for ds in datasets:
        for spec in VALIDATION_EXPERIMENTS:
            if ds not in spec.datasets:
                continue
            if explicit_ids is not None:
                if spec.exp_id not in explicit_ids:
                    continue
            else:
                if suite != "all" and str(spec.suite) != str(suite):
                    continue
                if priority == "core" and spec.priority != "core":
                    continue
            selected.append((ds, spec))
    return selected


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for Fold-0 ACD-MMKTv3.2 supplementary validation orchestrator."""
    parser = argparse.ArgumentParser(description="Fold-0 Supplementary Colab Validation Orchestrator for ACD-MMKTv3.2.")
    parser.add_argument("--dataset", type=str, choices=["eedi", "xes3g5m", "both"], default="both")
    parser.add_argument("--suite", type=str, choices=["1", "2", "3", "4", "all"], default="all")
    parser.add_argument("--priority", type=str, choices=["core", "extended"], default="core")
    parser.add_argument("--exp-ids", type=str, default=None, help="Optional comma-separated explicit exp_ids to run")
    parser.add_argument("--profile", type=str, default="colab_t4", help="Hardware profile from train YAML")
    parser.add_argument("--stage1-epochs", type=int, default=None, help="Override Stage-1 max epochs (default: 50)")
    parser.add_argument("--stage2-epochs", type=int, default=None, help="Override Stage-2 max epochs (default: 20)")
    parser.add_argument("--out-root", type=str, default="outputs/checkpoints/acd_mmkt_v3_2_fold0_validation")
    parser.add_argument("--drive-backup-dir", type=str, default=None)
    parser.add_argument("--force", action="store_true", help="Re-run even if result.json exists")
    parser.add_argument("--synthesize-only", action="store_true", help="Skip training and synthesize report only")
    parser.add_argument("--dry-run", action="store_true", help="Print scheduled runs without executing")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    datasets = ["eedi", "xes3g5m"] if args.dataset == "both" else [args.dataset]
    scheduled = filter_experiments(args.suite, args.priority, args.dataset, args.exp_ids)

    ref_cfg = load_yaml_config("configs/train_acd_mmkt_v3_2_eedi.yaml")
    prof_cfg = ref_cfg.get("profiles", {}).get(args.profile, {})
    logger = get_logger("colab_fold0_v3_2_val")

    if args.dry_run:
        s1_ep = args.stage1_epochs if args.stage1_epochs is not None else ref_cfg.get("stage1_epochs", 50)
        s2_ep = args.stage2_epochs if args.stage2_epochs is not None else ref_cfg.get("stage2_epochs", 20)
        print(
            f"=== DRY RUN: ACD-MMKTv3.2 Fold-0 Validation (dataset={args.dataset}, suite={args.suite}, "
            f"priority={args.priority}, profile={args.profile}, S1={s1_ep}, S2={s2_ep}) ==="
        )
        for ds in datasets:
            ds_runs = [sp for d, sp in scheduled if d == ds]
            print(f"\n[{ds.upper()}] {len(ds_runs)} scheduled runs:")
            for sp in ds_runs:
                print(f"  - [Suite {sp.suite} | {sp.priority:8s}] {sp.exp_id:34s} | {sp.title}")
        print(f"\nTotal scheduled Fold-0 runs: {len(scheduled)}")
        return

    if not args.synthesize_only:
        for idx, (ds, sp) in enumerate(scheduled, 1):
            logger.info(f"[{idx}/{len(scheduled)}] Running {ds.upper()} / {sp.exp_id} (Suite {sp.suite})...")
            execute_validation_experiment(
                spec=sp,
                dataset_key=ds,
                profile_cfg=prof_cfg,
                stage1_epochs_override=args.stage1_epochs,
                stage2_epochs_override=args.stage2_epochs,
                out_root=args.out_root,
                force=args.force,
                drive_backup_dir=args.drive_backup_dir,
                logger=logger,
            )

    synthesize_v3_2_validation_report(datasets=datasets, out_root=args.out_root)
    if args.drive_backup_dir:
        for fname in (
            "acd_mmkt_v3_2_colab_fold0_validation_results.md",
            "acd_mmkt_v3_2_colab_fold0_validation_results.json",
        ):
            src = os.path.join("outputs/reports/acd_mmkt_v3_2", fname)
            if os.path.exists(src):
                shutil.copy2(src, os.path.join(args.drive_backup_dir, fname))


if __name__ == "__main__":
    main()
