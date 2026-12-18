"""
Two-Stage Content-Preserving Residual Trainer for ACD-MMKTv3.2.

Implements Section 5 of docs/models/ACD-MMKTv3.2.md:
- Zero dependency on offline 2PL-IRT difficulty labels b_q^(IRT).
- Stage 1 (Content Representation & CTT Scale Anchoring):
  * Locks epsilon_q == 0 so Delta_mu_stem and Delta_mu_sol absorb all content-driven difficulty variance.
  * Optimizes L_BCE + beta_d_stage1 * L_D^(CTT-IW) + lambda_sparse * (Delta_stem^2 + Delta_sol^2)
    with AdamW (stage1_lr=1e-3), linear warmup, Cosine Annealing, and early stopping on Val ROC-AUC.
  * Atomically saves best Stage-1 checkpoint to `best_stage1_model.pt`.
- Stage 2 (Item-Specific Residual Refinement & Dynamic 2PL-IRT Calibration):
  * Reloads `best_stage1_model.pt`, freezes the 6 content difficulty projection matrices
    (and detaches their inputs in forward pass), and unlocks zero-initialized epsilon_q.
  * Disables CTT difficulty loss (beta_d_stage2 = 0.0) and enables full-Q_train L2 shrinkage
    lambda_epsilon * (1/|Q_train|) sum_{q in Q_train} epsilon_q^2.
  * Rebuilds fresh AdamW (stage2_lr=2e-4, with item_diff_residual in zero-weight-decay group)
    and fresh Cosine Annealing + GradScaler, saving `best_stage2_model.pt` and `best_model.pt`.
"""

from typing import Any, Dict, Optional, Union
import os
import shutil
import time
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.nn.utils import clip_grad_norm_

from src.training.losses import ACDMMKTv3_2Loss
from src.evaluation.metrics import calculate_metrics
from src.utils.logger import get_logger


class ACDMMKTv3_2Trainer:
    """
    Two-Stage Content-Preserving Residual Trainer for ACD-MMKTv3.2.
    """

    def __init__(
        self,
        model: nn.Module,
        train_loader: DataLoader,
        val_loader: DataLoader,
        d_q: torch.Tensor,
        test_loader: Optional[DataLoader] = None,
        n_q: Optional[torch.Tensor] = None,
        mu_concept_prior: Optional[torch.Tensor] = None,
        stage1_lr: float = 1e-3,
        stage2_lr: float = 2e-4,
        weight_decay: float = 1e-4,
        max_grad_norm: float = 1.0,
        stage1_patience: int = 10,
        stage2_patience: int = 7,
        device: Optional[Union[str, torch.device]] = None,
        precision: str = "fp32",
        grad_accum_steps: int = 1,
        save_dir: str = "outputs/checkpoints/acd_mmkt_v3_2/xes3g5m/acd_mmkt_v3_2_fold0",
        val_fold: int = 0,
        model_cfg: Optional[Dict[str, Any]] = None,
        stage1_warmup_epochs: int = 2,
        stage2_warmup_epochs: int = 1,
        stage1_eta_min: float = 1e-5,
        stage2_eta_min: float = 1e-5,
        beta_d_stage1: float = 0.10,
        lambda_sparse: float = 0.005,
        lambda_epsilon: float = 0.05,
        kappa: float = 10.0,
        stage2_freeze_sub1: bool = False,
        lambda_c: float = 0.0,
        beta_d_stage1_min: Optional[float] = None,
        beta_d_hold_epochs: int = 10,
        random_prefix_prob: float = 0.0,
        random_prefix_min_len: int = 50,
        logger: Optional[Any] = None,
    ):
        """
        Initialize ACDMMKTv3_2Trainer.

        Args:
            model: ACDMMKTv3_2 model instance.
            train_loader: DataLoader for training split (4 merged folds).
            val_loader: DataLoader for validation split (1 designated fold).
            d_q: Required fold-specific empirical Bayes smoothed CTT error rate tensor [num_questions].
            test_loader: Optional DataLoader for test split.
            n_q: Fold-specific training attempt counts N_q [num_questions].
            mu_concept_prior: Fold-specific Empirical Bayes concept logit prior [num_questions].
            stage1_lr: Peak AdamW learning rate for Stage 1 (default: 1e-3).
            stage2_lr: Peak AdamW learning rate for Stage 2 (default: 2e-4).
            weight_decay: Decoupled weight decay for 2D weight matrices (default: 1e-4).
            max_grad_norm: Gradient clipping L2 norm threshold (default: 1.0).
            stage1_patience: Early stopping patience epochs in Stage 1 (default: 10).
            stage2_patience: Early stopping patience epochs in Stage 2 (default: 7).
            device: Compute device ('cuda:0', 'mps', 'xla', or 'cpu').
            precision: Precision mode ('fp32', 'amp_fp16', 'amp_bf16').
            grad_accum_steps: Gradient accumulation steps (default: 1).
            save_dir: Checkpoint directory.
            val_fold: Designated validation fold index (0..4).
            model_cfg: Serialized model configuration dictionary stored in checkpoint.
            stage1_warmup_epochs: Linear warmup epochs in Stage 1 (default: 2).
            stage2_warmup_epochs: Linear warmup epochs in Stage 2 (default: 1).
            stage1_eta_min: Minimum cosine LR in Stage 1 (default: 1e-5).
            stage2_eta_min: Minimum cosine LR in Stage 2 (default: 1e-5).
            beta_d_stage1: Weight for L_D^(CTT-IW) in Stage 1 (default: 0.10).
            lambda_sparse: Weight for L2 shrinkage on Delta_mu_stem and Delta_mu_sol (default: 0.005).
            lambda_epsilon: Stage-2 weight for L2 shrinkage on epsilon_q over Q_train (default: 0.05).
            kappa: Kelley confidence smoothing constant (default: 10.0).
            stage2_freeze_sub1: Whether to also freeze Subsystem 1 in Stage 2 (default: False).
            logger: Optional logger instance.
        """
        if d_q is None and float(beta_d_stage1) > 0.0:
            raise ValueError("ACDMMKTv3_2Trainer requires fold-specific CTT tensor d_q when beta_d_stage1 > 0.")

        if device is None:
            if "PJRT_DEVICE" in os.environ and os.environ.get("PJRT_DEVICE") == "TPU" or "TPU_NAME" in os.environ:
                try:
                    import torch_xla.core.xla_model as xm
                    self.device = xm.xla_device()
                except Exception:
                    self.device = torch.device("xla")
            elif torch.cuda.is_available():
                self.device = torch.device("cuda:0")
            elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
                self.device = torch.device("mps")
            else:
                self.device = torch.device("cpu")
        elif isinstance(device, str):
            if "xla" in device.lower() or "tpu" in device.lower():
                try:
                    import torch_xla.core.xla_model as xm
                    self.device = xm.xla_device()
                except Exception:
                    self.device = torch.device("xla")
            else:
                self.device = torch.device(device)
        else:
            self.device = device

        self.is_xla = getattr(self.device, "type", "") == "xla"
        self.precision = precision
        self.use_amp = (self.precision in ("amp_fp16", "amp_bf16")) and (self.device.type == "cuda")
        self.use_xla_amp = self.is_xla and (self.precision in ("amp_bf16", "amp_fp16"))
        self.amp_dtype = torch.bfloat16 if self.precision == "amp_bf16" else torch.float16
        self.use_scaler = (self.precision == "amp_fp16") and (self.device.type == "cuda")

        self.model = model.to(self.device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.test_loader = test_loader
        self.val_fold = val_fold

        if n_q is not None:
            self.n_q = n_q.to(self.device)
        else:
            self.n_q = torch.ones(self.model.num_questions, dtype=torch.int64, device=self.device)

        if hasattr(self.model, "set_seen_item_mask"):
            self.model.set_seen_item_mask(self.n_q)

        if mu_concept_prior is not None:
            self.mu_concept_prior = mu_concept_prior.to(self.device)
        else:
            self.mu_concept_prior = torch.full(
                (self.model.num_questions,),
                getattr(self.model, "default_mu_concept", -1.37),
                dtype=torch.float32,
                device=self.device,
            )

        if d_q is not None:
            self.d_q = d_q.to(self.device)
        else:
            self.d_q = torch.zeros(self.model.num_questions, dtype=torch.float32, device=self.device)
        self.stage1_lr = float(stage1_lr)
        self.stage2_lr = float(stage2_lr)
        self.weight_decay = float(weight_decay)
        self.max_grad_norm = float(max_grad_norm)
        self.stage1_patience = int(stage1_patience)
        self.stage2_patience = int(stage2_patience)
        self.grad_accum_steps = int(grad_accum_steps)
        self.save_dir = save_dir
        self.model_cfg = model_cfg or {}
        self.stage1_warmup_epochs = int(stage1_warmup_epochs)
        self.stage2_warmup_epochs = int(stage2_warmup_epochs)
        self.stage1_eta_min = float(stage1_eta_min)
        self.stage2_eta_min = float(stage2_eta_min)
        self.beta_d_stage1 = float(beta_d_stage1)
        self.lambda_sparse = float(lambda_sparse)
        self.lambda_epsilon = float(lambda_epsilon)
        self.kappa = float(kappa)
        self.stage2_freeze_sub1 = bool(stage2_freeze_sub1)
        self.lambda_c = float(lambda_c)
        self.beta_d_stage1_min = float(beta_d_stage1_min) if beta_d_stage1_min is not None else None
        self.beta_d_hold_epochs = max(0, int(beta_d_hold_epochs))
        self.random_prefix_prob = float(random_prefix_prob)
        self.random_prefix_min_len = max(2, int(random_prefix_min_len))
        self.logger = logger or get_logger("acd_v3_2_trainer")

        os.makedirs(self.save_dir, exist_ok=True)

        self.criterion = ACDMMKTv3_2Loss(
            beta_d_stage1=self.beta_d_stage1,
            lambda_sparse=self.lambda_sparse,
            lambda_epsilon=self.lambda_epsilon,
            kappa=self.kappa,
            lambda_c=self.lambda_c,
        )

        self.scaler = self._make_grad_scaler()
        self.optimizer: Optional[torch.optim.Optimizer] = None
        self.scheduler: Optional[torch.optim.lr_scheduler._LRScheduler] = None

    def _make_grad_scaler(self):
        """Instantiate CUDA GradScaler compatible across PyTorch versions."""
        try:
            return torch.amp.GradScaler("cuda", enabled=self.use_scaler)
        except Exception:
            return torch.cuda.amp.GradScaler(enabled=self.use_scaler)

    def _build_optimizer(self, lr: float) -> torch.optim.Optimizer:
        """
        Build AdamW optimizer strictly over currently trainable parameters (requires_grad=True),
        assigning zero weight decay to biases, LayerNorms, 1D parameters, response/query vectors,
        Ebbinghaus decay/flag parameters, and LLTM-R residuals (governed explicitly by lambda_epsilon).
        """
        decay_params = []
        no_decay_params = []

        for name, param in self.model.named_parameters():
            if not param.requires_grad:
                continue
            lname = name.lower()
            if (
                param.ndim <= 1
                or "norm" in lname
                or "bias" in lname
                or "b_" in lname
                or "q_pool" in lname
                or "v_correct" in lname
                or "v_wrong" in lname
                or "f_correct" in lname
                or "f_wrong" in lname
                or "h_init" in lname
                or "omega_" in lname
                or "eta_" in lname
                or "item_diff_residual" in lname
            ):
                no_decay_params.append(param)
            else:
                decay_params.append(param)

        self.logger.info(
            f"AdamW (lr={lr:.6f}): {len(decay_params)} weight matrices (weight_decay={self.weight_decay}), "
            f"{len(no_decay_params)} bias/norm/embedding/residual tensors (weight_decay=0.0)."
        )
        return torch.optim.AdamW(
            [
                {"params": decay_params, "weight_decay": self.weight_decay},
                {"params": no_decay_params, "weight_decay": 0.0},
            ],
            lr=lr,
        )

    def _build_cosine_scheduler(
        self,
        optimizer: torch.optim.Optimizer,
        lr: float,
        eta_min: float,
        warmup_epochs: int,
        num_epochs: int,
    ) -> torch.optim.lr_scheduler._LRScheduler:
        """Build linear warmup followed by Cosine Annealing learning rate scheduler."""
        warmup_steps = max(0, int(warmup_epochs))
        min_ratio = float(eta_min) / max(float(lr), 1e-12)

        def lr_lambda(epoch: int) -> float:
            if warmup_steps > 0 and epoch < warmup_steps:
                return float(epoch + 1) / float(warmup_steps)
            denom = max(1, num_epochs - warmup_steps)
            progress = min(1.0, float(epoch - warmup_steps) / float(denom))
            cosine_decay = 0.5 * (1.0 + np.cos(np.pi * progress))
            return float(min_ratio + (1.0 - min_ratio) * cosine_decay)

        return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)

    def _get_stage1_beta_d(self, epoch: int, num_epochs: int) -> float:
        """
        Compute Stage-1 beta_d^(1) schedule: holds at beta_d_stage1 for beta_d_hold_epochs,
        then cosine anneals to beta_d_stage1_min (when configured).
        """
        if self.beta_d_stage1_min is None:
            return self.beta_d_stage1
        if epoch < self.beta_d_hold_epochs:
            return self.beta_d_stage1
        rem_epochs = max(1, int(num_epochs) - self.beta_d_hold_epochs - 1)
        progress = min(1.0, float(epoch - self.beta_d_hold_epochs) / float(rem_epochs))
        cosine = 0.5 * (1.0 + np.cos(np.pi * progress))
        return float(self.beta_d_stage1_min + (self.beta_d_stage1 - self.beta_d_stage1_min) * cosine)

    def _apply_random_prefix_masking(self, batch: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        """
        During training only, randomly truncate initial-window sequences (context_start == 0)
        to L_eff ~ Uniform[random_prefix_min_len, valid_len] with probability random_prefix_prob
        to match shorter test trajectory lengths (e.g., Eedi median 239 train vs 101/68 test).
        Never mutates underlying dataset tensors.
        """
        if self.random_prefix_prob <= 0.0:
            return batch
        ctx_start = batch.get("context_start")
        seq_mask = batch["seq_mask"]
        loss_mask = batch["loss_mask"]
        B, L = seq_mask.shape
        device = seq_mask.device

        if ctx_start is not None:
            eligible = (ctx_start == 0).cpu().numpy()
        else:
            eligible = np.ones(B, dtype=bool)

        if not eligible.any():
            return batch

        new_seq_mask = seq_mask.clone()
        new_loss_mask = loss_mask.clone()
        valid_lens = seq_mask.long().sum(dim=1).tolist()

        for i in range(B):
            if not eligible[i]:
                continue
            vlen = int(valid_lens[i])
            if vlen <= self.random_prefix_min_len:
                continue
            if float(torch.rand(1).item()) < self.random_prefix_prob:
                l_eff = int(torch.randint(self.random_prefix_min_len, vlen + 1, (1,)).item())
                if l_eff < L:
                    new_seq_mask[i, l_eff:] = False
                    new_loss_mask[i, l_eff:] = False

        out = dict(batch)
        out["seq_mask"] = new_seq_mask
        out["loss_mask"] = new_loss_mask
        return out

    @torch.no_grad()
    def _compute_stage_diagnostics(self) -> Dict[str, float]:
        """Compute lightweight item-bank statistics for Tier-2 content preservation & residual shrinkage."""
        self.model.eval()
        self.model.precompute_item_bank_cache(self.mu_concept_prior)
        props = self.model.cached_item_properties
        d_stem = props["delta_mu_stem"].detach().float()
        d_sol = props["delta_mu_sol"].detach().float()
        eps_q = props["epsilon_q"].detach().float()

        seen_m = self.n_q > 0
        rare_m = (self.n_q > 0) & (self.n_q <= 10)

        content_abs = d_stem.abs() + d_sol.abs()
        rho_all = content_abs / (content_abs + eps_q.abs() + 1e-8)

        diag = {
            "delta_stem_std": float(d_stem.std().item()) if d_stem.numel() > 1 else 0.0,
            "delta_sol_std": float(d_sol.std().item()) if d_sol.numel() > 1 else 0.0,
            "delta_stem_abs_mean": float(d_stem.abs().mean().item()),
            "delta_sol_abs_mean": float(d_sol.abs().mean().item()),
            "eps_seen_abs_mean": float(eps_q[seen_m].abs().mean().item()) if seen_m.any() else 0.0,
            "eps_rare_abs_mean": float(eps_q[rare_m].abs().mean().item()) if rare_m.any() else 0.0,
            "rho_content_seen_mean": float(rho_all[seen_m].mean().item()) if seen_m.any() else 1.0,
        }
        if getattr(self.model, "use_3pl_guessing", False) and "c_guess" in props:
            cg = props["c_guess"].detach().float()
            is_mcq = props.get("is_mcq")
            if is_mcq is not None and (is_mcq > 0.5).any():
                cg_m = cg[is_mcq > 0.5]
            else:
                cg_m = cg
            diag["c_guess_mcq_mean"] = float(cg_m.mean().item()) if cg_m.numel() > 0 else 0.0
            diag["c_guess_mcq_std"] = float(cg_m.std().item()) if cg_m.numel() > 1 else 0.0
        self.model.clear_item_bank_cache()
        return diag

    def train_epoch(self, epoch: int, stage: int, beta_d_override: Optional[float] = None) -> Dict[str, float]:
        """Execute one training epoch for the active stage (1 or 2)."""
        self.model.train()
        self.model.clear_item_bank_cache()
        if self.is_xla:
            import torch_xla.core.xla_model as xm
            xm.mark_step()

        total_loss = 0.0
        total_bce = 0.0
        total_diff = 0.0
        total_sparse = 0.0
        total_eps = 0.0
        num_batches = 0

        self.optimizer.zero_grad()

        for batch_idx, batch in enumerate(self.train_loader):
            for k, v in batch.items():
                if isinstance(v, torch.Tensor):
                    batch[k] = v.to(self.device, non_blocking=True)

            if self.random_prefix_prob > 0.0:
                batch = self._apply_random_prefix_masking(batch)

            targets = batch["r_seq"]
            loss_mask = batch["loss_mask"]

            if self.use_xla_amp:
                with torch.autocast(device_type="xla", dtype=torch.bfloat16):
                    outputs = self.model(batch, mu_concept_prior=self.mu_concept_prior)
                    loss, metrics = self.criterion(
                        model_outputs=outputs,
                        targets=targets,
                        loss_mask=loss_mask,
                        n_q_all=self.n_q,
                        d_q_all=self.d_q,
                        q_seq=batch["q_seq"],
                        stage=stage,
                        beta_d_override=beta_d_override,
                    )
                    loss = loss / self.grad_accum_steps
                loss.backward()
                if (batch_idx + 1) % self.grad_accum_steps == 0 or (batch_idx + 1) == len(self.train_loader):
                    clip_grad_norm_(
                        [p for p in self.model.parameters() if p.requires_grad],
                        self.max_grad_norm,
                    )
                    import torch_xla.core.xla_model as xm
                    xm.optimizer_step(self.optimizer)
                    self.optimizer.zero_grad()
            elif self.use_amp:
                autocast_ctx = (
                    torch.amp.autocast("cuda", dtype=self.amp_dtype)
                    if hasattr(torch, "amp") and hasattr(torch.amp, "autocast")
                    else torch.cuda.amp.autocast(dtype=self.amp_dtype)
                )
                with autocast_ctx:
                    outputs = self.model(batch, mu_concept_prior=self.mu_concept_prior)
                    loss, metrics = self.criterion(
                        model_outputs=outputs,
                        targets=targets,
                        loss_mask=loss_mask,
                        n_q_all=self.n_q,
                        d_q_all=self.d_q,
                        q_seq=batch["q_seq"],
                        stage=stage,
                        beta_d_override=beta_d_override,
                    )
                    loss = loss / self.grad_accum_steps

                if self.use_scaler:
                    self.scaler.scale(loss).backward()
                    if (batch_idx + 1) % self.grad_accum_steps == 0 or (batch_idx + 1) == len(self.train_loader):
                        self.scaler.unscale_(self.optimizer)
                        clip_grad_norm_(
                            [p for p in self.model.parameters() if p.requires_grad],
                            self.max_grad_norm,
                        )
                        self.scaler.step(self.optimizer)
                        self.scaler.update()
                        self.optimizer.zero_grad()
                else:
                    loss.backward()
                    if (batch_idx + 1) % self.grad_accum_steps == 0 or (batch_idx + 1) == len(self.train_loader):
                        clip_grad_norm_(
                            [p for p in self.model.parameters() if p.requires_grad],
                            self.max_grad_norm,
                        )
                        self.optimizer.step()
                        self.optimizer.zero_grad()
            else:
                outputs = self.model(batch, mu_concept_prior=self.mu_concept_prior)
                loss, metrics = self.criterion(
                    model_outputs=outputs,
                    targets=targets,
                    loss_mask=loss_mask,
                    n_q_all=self.n_q,
                    d_q_all=self.d_q,
                    q_seq=batch["q_seq"],
                    stage=stage,
                    beta_d_override=beta_d_override,
                )
                loss = loss / self.grad_accum_steps
                loss.backward()

                if (batch_idx + 1) % self.grad_accum_steps == 0 or (batch_idx + 1) == len(self.train_loader):
                    clip_grad_norm_(
                        [p for p in self.model.parameters() if p.requires_grad],
                        self.max_grad_norm,
                    )
                    if self.is_xla:
                        import torch_xla.core.xla_model as xm
                        xm.optimizer_step(self.optimizer)
                    else:
                        self.optimizer.step()
                    self.optimizer.zero_grad()

            total_loss += metrics["loss_total"]
            total_bce += metrics["loss_bce"]
            total_diff += metrics["loss_diff"]
            total_sparse += metrics["loss_sparse"]
            total_eps += metrics["loss_eps"]
            num_batches += 1

        if self.is_xla:
            import torch_xla.core.xla_model as xm
            xm.mark_step()

        denom = max(1, num_batches)
        return {
            "loss": total_loss / denom,
            "bce": total_bce / denom,
            "diff": total_diff / denom,
            "sparse": total_sparse / denom,
            "eps": total_eps / denom,
        }

    @torch.no_grad()
    def evaluate(self, data_loader: DataLoader, desc: str = "Val") -> Dict[str, float]:
        """Evaluate model using precomputed offline item bank cache."""
        self.model.eval()
        self.model.precompute_item_bank_cache(self.mu_concept_prior)
        cur_stage = self.model.training_stage

        all_preds = []
        all_targets = []
        total_loss = 0.0
        num_batches = 0

        for batch in data_loader:
            for k, v in batch.items():
                if isinstance(v, torch.Tensor):
                    batch[k] = v.to(self.device, non_blocking=True)

            targets = batch["r_seq"]
            loss_mask = batch["loss_mask"]
            eval_mask = batch.get("eval_mask", loss_mask)

            outputs = self.model(batch, mu_concept_prior=self.mu_concept_prior)
            loss, _ = self.criterion(
                model_outputs=outputs,
                targets=targets,
                loss_mask=eval_mask,
                n_q_all=self.n_q,
                d_q_all=self.d_q,
                q_seq=batch["q_seq"],
                stage=cur_stage,
            )

            total_loss += loss.item()
            num_batches += 1

            probs = outputs["probs"]
            mask_b = eval_mask.bool()
            if mask_b.any():
                all_preds.append(probs[mask_b].detach().cpu().numpy())
                all_targets.append(targets[mask_b].detach().cpu().numpy())

        self.model.clear_item_bank_cache()
        if self.is_xla:
            import torch_xla.core.xla_model as xm
            xm.mark_step()

        if len(all_preds) > 0:
            flat_preds = np.concatenate(all_preds)
            flat_targets = np.concatenate(all_targets)
            metrics = calculate_metrics(flat_preds, flat_targets)
        else:
            metrics = {"auc": 0.0, "acc": 0.0}
        metrics["loss"] = total_loss / max(1, num_batches)
        return metrics

    def _save_checkpoint(
        self,
        path: str,
        stage: int,
        epoch: int,
        best_val_auc: float,
        val_metrics: Dict[str, float],
        stage_diag: Dict[str, float],
    ) -> None:
        """Atomically persist model checkpoint with stage metadata."""
        tmp_path = path + ".tmp"
        torch.save(
            {
                "model_version": "acd_mmkt_v3_2",
                "training_stage": int(stage),
                "epoch": int(epoch),
                "val_fold": self.val_fold,
                "model_state_dict": self.model.state_dict(),
                "optimizer_state_dict": self.optimizer.state_dict() if self.optimizer is not None else None,
                "best_val_auc": float(best_val_auc),
                "val_metrics": val_metrics,
                "stage_diagnostics": stage_diag,
                "model_cfg": self.model_cfg,
            },
            tmp_path,
        )
        os.replace(tmp_path, path)

    def train_stage1(self, num_epochs: int = 50) -> Dict[str, Any]:
        """
        Execute Stage 1: Content-driven multimodal difficulty & sequential KT optimization
        with epsilon_q locked at 0.0 and L_D^(CTT-IW) supervision.
        """
        self.logger.info("=" * 60)
        self.logger.info("=== ACD-MMKTv3.2 Stage 1: Content-Preserving Representation & CTT Anchoring ===")
        self.model.set_training_stage(1, freeze_sub1=False, reset_residual=True)
        self.scaler = self._make_grad_scaler()
        self.optimizer = self._build_optimizer(self.stage1_lr)
        self.scheduler = self._build_cosine_scheduler(
            optimizer=self.optimizer,
            lr=self.stage1_lr,
            eta_min=self.stage1_eta_min,
            warmup_epochs=self.stage1_warmup_epochs,
            num_epochs=num_epochs,
        )

        best_val_auc = 0.0
        best_epoch = 0
        best_diag: Dict[str, float] = {}
        patience_counter = 0
        best_stage1_path = os.path.join(self.save_dir, "best_stage1_model.pt")
        start_time = time.time()

        for epoch in range(num_epochs):
            t_epoch_start = time.time()
            current_lr = self.optimizer.param_groups[0]["lr"]
            beta_d_epoch = self._get_stage1_beta_d(epoch, num_epochs)

            train_metrics = self.train_epoch(epoch, stage=1, beta_d_override=beta_d_epoch)
            val_metrics = self.evaluate(self.val_loader, desc="Val-S1")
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
                    path=best_stage1_path,
                    stage=1,
                    epoch=epoch,
                    best_val_auc=best_val_auc,
                    val_metrics=val_metrics,
                    stage_diag=stage_diag,
                )
            else:
                patience_counter += 1

            self.logger.info(
                f"[S1 {epoch+1:02d}/{num_epochs:02d}] ({epoch_dur:.1f}s, lr={current_lr:.6f}) - "
                f"Loss: {train_metrics['loss']:.4f} (BCE: {train_metrics['bce']:.4f}, "
                f"CTT-IW: {train_metrics['diff']:.4f}, Sparse: {train_metrics['sparse']:.4f}) | "
                f"std(stem/sol)={stage_diag['delta_stem_std']:.3f}/{stage_diag['delta_sol_std']:.3f} | "
                f"Val AUC: {val_auc:.4f}, Val Acc: {val_acc:.4f} "
                f"{'[BEST]' if improved else f'(Patience: {patience_counter}/{self.stage1_patience})'}"
            )

            if patience_counter >= self.stage1_patience:
                self.logger.info(
                    f"Stage 1 early stopping after {epoch+1} epochs "
                    f"(Best Val AUC: {best_val_auc:.4f} at epoch {best_epoch+1})."
                )
                break

        stage1_time = (time.time() - start_time) / 60.0
        self.logger.info(
            f"Stage 1 completed in {stage1_time:.2f} mins. Best Val AUC: {best_val_auc:.4f} (Epoch {best_epoch+1})."
        )
        return {
            "best_epoch": int(best_epoch),
            "best_val_auc": float(best_val_auc),
            "diagnostics": best_diag,
            "time_mins": float(stage1_time),
            "checkpoint_path": best_stage1_path,
        }

    def train_stage2(self, num_epochs: int = 20) -> Dict[str, Any]:
        """
        Execute Stage 2: Freeze content difficulty heads (with input detachment), unlock epsilon_q
        on seen items, disable CTT loss (beta_d_stage2 = 0), and refine dynamic 2PL-IRT + residuals.
        """
        best_stage1_path = os.path.join(self.save_dir, "best_stage1_model.pt")
        best_stage2_path = os.path.join(self.save_dir, "best_stage2_model.pt")
        best_model_path = os.path.join(self.save_dir, "best_model.pt")

        if os.path.exists(best_stage1_path):
            ckpt_s1 = torch.load(best_stage1_path, map_location=self.device, weights_only=False)
            self.model.load_state_dict(ckpt_s1["model_state_dict"])

        if num_epochs <= 0:
            if os.path.exists(best_stage1_path):
                shutil.copy2(best_stage1_path, best_model_path)
            return {
                "skipped": True,
                "best_epoch": 0,
                "best_val_auc": float(ckpt_s1["best_val_auc"]) if os.path.exists(best_stage1_path) else 0.0,
                "diagnostics": self._compute_stage_diagnostics(),
                "time_mins": 0.0,
                "checkpoint_path": best_model_path,
            }

        self.logger.info("=" * 60)
        self.logger.info("=== ACD-MMKTv3.2 Stage 2: Frozen-Content Residual Refinement & Dynamic 2PL-IRT ===")
        self.model.set_training_stage(2, freeze_sub1=self.stage2_freeze_sub1, reset_residual=True)
        self.scaler = self._make_grad_scaler()
        self.optimizer = self._build_optimizer(self.stage2_lr)
        self.scheduler = self._build_cosine_scheduler(
            optimizer=self.optimizer,
            lr=self.stage2_lr,
            eta_min=self.stage2_eta_min,
            warmup_epochs=self.stage2_warmup_epochs,
            num_epochs=num_epochs,
        )

        best_val_auc = 0.0
        best_epoch = 0
        best_diag: Dict[str, float] = {}
        patience_counter = 0
        start_time = time.time()

        for epoch in range(num_epochs):
            t_epoch_start = time.time()
            current_lr = self.optimizer.param_groups[0]["lr"]

            train_metrics = self.train_epoch(epoch, stage=2)
            val_metrics = self.evaluate(self.val_loader, desc="Val-S2")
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
                    path=best_stage2_path,
                    stage=2,
                    epoch=epoch,
                    best_val_auc=best_val_auc,
                    val_metrics=val_metrics,
                    stage_diag=stage_diag,
                )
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
                f"[S2 {epoch+1:02d}/{num_epochs:02d}] ({epoch_dur:.1f}s, lr={current_lr:.6f}) - "
                f"Loss: {train_metrics['loss']:.4f} (BCE: {train_metrics['bce']:.4f}, "
                f"Eps: {train_metrics['eps']:.4f}) | |eps|_seen/rare="
                f"{stage_diag['eps_seen_abs_mean']:.4f}/{stage_diag['eps_rare_abs_mean']:.4f} | "
                f"rho_content={stage_diag['rho_content_seen_mean']:.3f} | "
                f"Val AUC: {val_auc:.4f}, Val Acc: {val_acc:.4f} "
                f"{'[BEST]' if improved else f'(Patience: {patience_counter}/{self.stage2_patience})'}"
            )

            if patience_counter >= self.stage2_patience:
                self.logger.info(
                    f"Stage 2 early stopping after {epoch+1} epochs "
                    f"(Best Val AUC: {best_val_auc:.4f} at epoch {best_epoch+1})."
                )
                break

        stage2_time = (time.time() - start_time) / 60.0
        self.logger.info(
            f"Stage 2 completed in {stage2_time:.2f} mins. Best Val AUC: {best_val_auc:.4f} (Epoch {best_epoch+1})."
        )
        return {
            "skipped": False,
            "best_epoch": int(best_epoch),
            "best_val_auc": float(best_val_auc),
            "diagnostics": best_diag,
            "time_mins": float(stage2_time),
            "checkpoint_path": best_model_path,
        }

    def train(self, stage1_epochs: int = 50, stage2_epochs: int = 20) -> Dict[str, Any]:
        """Execute full two-stage training loop and evaluate both Stage 1 and Stage 2 on test_loader."""
        self.logger.info("=" * 60)
        self.logger.info("=== Starting ACD-MMKTv3.2 Two-Stage Content-Preserving Training ===")
        self.logger.info(
            f"Device: {self.device}, Precision: {self.precision}, Batch Size: {self.train_loader.batch_size}, "
            f"Grad Accum: {self.grad_accum_steps}, S1(epochs={stage1_epochs}, lr={self.stage1_lr}), "
            f"S2(epochs={stage2_epochs}, lr={self.stage2_lr}), FreezeSub1={self.stage2_freeze_sub1}."
        )

        t0 = time.time()
        effective_s2_epochs = (
            0
            if (stage2_epochs <= 0 or not getattr(self.model, "use_lltm_r_residual", True))
            else int(stage2_epochs)
        )
        s1_res = self.train_stage1(num_epochs=stage1_epochs)
        s2_res = self.train_stage2(num_epochs=effective_s2_epochs)
        total_time_mins = (time.time() - t0) / 60.0

        stage1_test_metrics: Dict[str, float] = {}
        test_metrics: Dict[str, float] = {}

        best_stage1_path = os.path.join(self.save_dir, "best_stage1_model.pt")
        best_model_path = os.path.join(self.save_dir, "best_model.pt")

        if s2_res.get("skipped", False):
            if self.test_loader is not None and os.path.exists(best_model_path):
                self.logger.info("Evaluating Stage-1-only best checkpoint on Test set (Stage 2 skipped)...")
                ckpt = torch.load(best_model_path, map_location=self.device, weights_only=False)
                self.model.load_state_dict(ckpt["model_state_dict"])
                test_metrics = self.evaluate(self.test_loader, desc="Test-S1")
                stage1_test_metrics = dict(test_metrics)
                self.logger.info(
                    f"Final Test Evaluation: AUC = {test_metrics.get('auc', 0.0):.4f}, "
                    f"Acc = {test_metrics.get('acc', 0.0):.4f}"
                )
        else:
            if self.test_loader is not None and os.path.exists(best_stage1_path):
                self.logger.info("Evaluating best Stage-1 checkpoint on Test set...")
                ckpt1 = torch.load(best_stage1_path, map_location=self.device, weights_only=False)
                self.model.load_state_dict(ckpt1["model_state_dict"])
                stage1_test_metrics = self.evaluate(self.test_loader, desc="Test-S1")
                self.logger.info(
                    f"Stage-1 Test Evaluation: AUC = {stage1_test_metrics.get('auc', 0.0):.4f}, "
                    f"Acc = {stage1_test_metrics.get('acc', 0.0):.4f}"
                )

            if self.test_loader is not None and os.path.exists(best_model_path):
                self.logger.info("Evaluating final Stage-2 best checkpoint on Test set...")
                ckpt2 = torch.load(best_model_path, map_location=self.device, weights_only=False)
                self.model.load_state_dict(ckpt2["model_state_dict"])
                test_metrics = self.evaluate(self.test_loader, desc="Test-S2")
                self.logger.info(
                    f"Final Stage-2 Test Evaluation: AUC = {test_metrics.get('auc', 0.0):.4f}, "
                    f"Acc = {test_metrics.get('acc', 0.0):.4f}"
                )

        return {
            "stage1": s1_res,
            "stage2": s2_res,
            "best_epoch": int(s2_res["best_epoch"] if not s2_res.get("skipped", False) else s1_res["best_epoch"]),
            "best_val_auc": float(s2_res["best_val_auc"] if not s2_res.get("skipped", False) else s1_res["best_val_auc"]),
            "stage1_test_metrics": stage1_test_metrics,
            "test_metrics": test_metrics,
            "total_time_mins": float(total_time_mins),
        }
