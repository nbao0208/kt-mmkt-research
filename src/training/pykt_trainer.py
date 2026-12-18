"""
Unified Trainer for all 8 official pyKT Baseline Models:
DKT, DKVMN, SAKT, DeepIRT, AKT, simpleKT, QIKT, and SAINT.

Implements the official pyKT training loop, forward calls, and loss objectives
(including AKT Rasch L2 regularization and QIKT multi-branch train_one_step),
with validation ROC-AUC monitoring, early stopping, and atomic checkpointing.
Compatible with NVIDIA CUDA, Apple Silicon MPS, and CPU.
"""

import os
import time
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
import torch
import torch.nn as nn
from torch.nn.functional import binary_cross_entropy, one_hot
from torch.utils.data import DataLoader
from sklearn.metrics import accuracy_score, roc_auc_score

from src.models.baselines.pykt_models import (
    SUPPORTED_PYKT_MODELS,
    init_pykt_baseline,
    sync_pykt_device,
)
from src.utils.logger import get_logger


class PyKTTrainer:
    """
    Trainer executing 5-fold cross-validation for all 8 official pyKT baseline models.
    """

    def __init__(
        self,
        model_name: str,
        model_config: Dict[str, Any],
        train_config: Dict[str, Any],
        fold: int = 0,
        device: Optional[torch.device] = None,
        logger: Optional[Any] = None,
    ):
        self.model_name = model_name.lower().strip()
        if self.model_name not in SUPPORTED_PYKT_MODELS:
            raise ValueError(
                f"Unsupported pyKT model '{self.model_name}'. "
                f"Expected one of {list(SUPPORTED_PYKT_MODELS)}."
            )

        self.model_config = dict(model_config)
        self.train_config = dict(train_config)
        self.fold = int(fold)

        if device is None:
            if torch.cuda.is_available():
                self.device = torch.device("cuda")
            elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
                self.device = torch.device("mps")
            else:
                self.device = torch.device("cpu")
        else:
            self.device = torch.device(device) if isinstance(device, str) else device

        sync_pykt_device(self.device)

        self.logger = logger or get_logger(f"PyKTTrainer_{self.model_name}_Fold{self.fold}")

        self.num_epochs = int(self.train_config.get("num_epochs", 50))
        self.lr = float(self.train_config.get("lr", 1e-3))
        self.weight_decay = float(self.train_config.get("weight_decay", 0.0))
        self.patience = int(self.train_config.get("patience", 10))
        self.max_grad_norm = float(self.train_config.get("max_grad_norm", 1.0))

        base_save_dir = self.train_config.get("save_dir", "outputs/checkpoints/pykt_baselines/xes3g5m")
        if os.path.basename(os.path.normpath(base_save_dir)) == self.model_name:
            self.save_dir = os.path.join(base_save_dir, f"{self.model_name}_fold{self.fold}")
        else:
            self.save_dir = os.path.join(base_save_dir, self.model_name, f"{self.model_name}_fold{self.fold}")
        os.makedirs(self.save_dir, exist_ok=True)

        self.model = init_pykt_baseline(
            model_name=self.model_name,
            model_config=self.model_config,
            device=self.device,
        )

        self.optimizer = torch.optim.Adam(
            self.model.parameters(),
            lr=self.lr,
            weight_decay=self.weight_decay,
        )

    def _prepare_batch(self, data: Dict[str, Any]) -> Dict[str, torch.Tensor]:
        """Move batch tensors to active device and fill missing optional timestamps."""
        out: Dict[str, torch.Tensor] = {}
        for k, v in data.items():
            if isinstance(v, torch.Tensor):
                out[k] = v.to(self.device, non_blocking=True)
        if "masks" in out:
            out["masks"] = out["masks"].bool()
        if "smasks" in out:
            out["smasks"] = out["smasks"].bool()
        q = out["qseqs"]
        if "tseqs" not in out or out["tseqs"].numel() == 0:
            out["tseqs"] = torch.zeros_like(q)
            out["shft_tseqs"] = torch.zeros_like(q)
        return out

    def _forward_and_loss(
        self,
        data: Dict[str, Any],
        is_train: bool = True,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        """
        Execute forward propagation and compute loss for any of the 8 official pyKT models.

        Returns:
            Tuple of (predictions [B, L-1], target responses [B, L-1], select mask [B, L-1], scalar loss).
        """
        dcur = self._prepare_batch(data)
        q = dcur["qseqs"]
        c = dcur["cseqs"]
        r = dcur["rseqs"]
        qshft = dcur["shft_qseqs"]
        cshft = dcur["shft_cseqs"]
        rshft = dcur["shft_rseqs"]
        sm = dcur["smasks"].bool()

        if self.model_name == "qikt":
            if is_train:
                y, loss = self.model.train_one_step(dcur)
                return y, rshft, sm, loss
            y = self.model.predict_one_step(dcur)
            active_y = torch.masked_select(y, sm).float().clamp(1e-7, 1.0 - 1e-7)
            active_t = torch.masked_select(rshft, sm).float()
            loss = binary_cross_entropy(active_y, active_t) if active_y.numel() > 0 else None
            return y, rshft, sm, loss

        reg_loss: Any = 0.0
        cq = torch.cat((q[:, 0:1], qshft), dim=1)
        cc = torch.cat((c[:, 0:1], cshft), dim=1)
        cr = torch.cat((r[:, 0:1], rshft), dim=1)

        if self.model_name == "dkt":
            y_all = self.model(c.long(), r.long())
            num_c = int(getattr(self.model, "num_c", self.model_config.get("num_c", 865)))
            y = (y_all * one_hot(cshft.long(), num_c)).sum(-1)
        elif self.model_name in ("dkvmn", "deep_irt"):
            y_full = self.model(cc.long(), cr.long())
            y = y_full[:, 1:]
        elif self.model_name == "sakt":
            y = self.model(c.long(), r.long(), cshft.long())
        elif self.model_name == "saint":
            y_full = self.model(cq.long(), cc.long(), r.long())
            y = y_full[:, 1:]
        elif self.model_name == "akt":
            y_full, reg_loss = self.model(cc.long(), cr.long(), cq.long())
            y = y_full[:, 1:]
        elif self.model_name == "simplekt":
            dcur_kt = {
                "qseqs": q.long(),
                "cseqs": c.long(),
                "rseqs": r.long(),
                "shft_qseqs": qshft.long(),
                "shft_cseqs": cshft.long(),
                "shft_rseqs": rshft.long(),
            }
            if is_train:
                y_full, _, _ = self.model(dcur_kt, train=True)
            else:
                y_full = self.model(dcur_kt, train=False)
            y = y_full[:, 1:]
        else:
            raise NotImplementedError(f"Forward step not implemented for {self.model_name}")

        active_y = torch.masked_select(y, sm).float().clamp(1e-7, 1.0 - 1e-7)
        active_t = torch.masked_select(rshft, sm).float()
        if active_y.numel() == 0:
            return y, rshft, sm, None

        loss = binary_cross_entropy(active_y, active_t)
        if isinstance(reg_loss, torch.Tensor):
            loss = loss + reg_loss.float()
        elif isinstance(reg_loss, (int, float)) and reg_loss != 0.0:
            loss = loss + float(reg_loss)
        return y, rshft, sm, loss

    def train_epoch(self, train_loader: DataLoader) -> float:
        """Train the model for one epoch and return mean training loss."""
        if self.model_name == "qikt":
            self.model.model.train()
        else:
            self.model.train()

        total_loss = 0.0
        num_batches = 0

        for batch_data in train_loader:
            self.optimizer.zero_grad()
            _, _, _, loss = self._forward_and_loss(batch_data, is_train=True)
            if loss is None:
                continue

            loss.backward()
            if self.max_grad_norm > 0:
                nn.utils.clip_grad_norm_(self.model.parameters(), self.max_grad_norm)

            self.optimizer.step()
            total_loss += float(loss.item())
            num_batches += 1

        return total_loss / max(num_batches, 1)

    @torch.no_grad()
    def evaluate(self, val_loader: DataLoader) -> Dict[str, float]:
        """Evaluate prediction performance on the validation loader."""
        if self.model_name == "qikt":
            self.model.model.eval()
        else:
            self.model.eval()

        all_preds: List[np.ndarray] = []
        all_targets: List[np.ndarray] = []
        total_loss = 0.0
        num_batches = 0

        for batch_data in val_loader:
            y, rshft, sm, loss = self._forward_and_loss(batch_data, is_train=False)
            active_y = torch.masked_select(y, sm)
            active_t = torch.masked_select(rshft, sm)
            if active_y.numel() == 0:
                continue

            if loss is not None:
                total_loss += float(loss.item())
            num_batches += 1

            all_preds.append(active_y.detach().float().cpu().numpy())
            all_targets.append(active_t.detach().float().cpu().numpy())

        if len(all_targets) == 0:
            return {"auc": 0.5, "acc": 0.0, "loss": 0.0}

        y_true = np.concatenate(all_targets, axis=0)
        y_score = np.concatenate(all_preds, axis=0)

        auc = float(roc_auc_score(y_true, y_score)) if len(np.unique(y_true)) > 1 else 0.5
        acc = float(accuracy_score(y_true, (y_score >= 0.5).astype(int)))
        mean_loss = total_loss / max(num_batches, 1)

        return {"auc": auc, "acc": acc, "loss": mean_loss}

    def fit(
        self,
        train_loader: DataLoader,
        val_loader: DataLoader,
    ) -> Dict[str, Any]:
        """Run complete training loop with early stopping on validation ROC-AUC."""
        self.logger.info(
            f"Starting training for {self.model_name.upper()} Fold {self.fold} "
            f"on {self.device} (Max Epochs: {self.num_epochs}, Patience: {self.patience})"
        )

        best_auc = -1.0
        best_acc = 0.0
        best_epoch = 0
        history: List[Dict[str, Any]] = []
        start_time = time.time()
        ckpt_path = os.path.join(self.save_dir, "best_model.pt")

        for epoch in range(1, self.num_epochs + 1):
            t_epoch_start = time.time()
            train_loss = self.train_epoch(train_loader)
            val_metrics = self.evaluate(val_loader)
            epoch_duration = time.time() - t_epoch_start

            val_auc = val_metrics["auc"]
            val_acc = val_metrics["acc"]
            val_loss = val_metrics["loss"]

            record = {
                "epoch": epoch,
                "train_loss": round(train_loss, 4),
                "val_loss": round(val_loss, 4),
                "val_auc": round(val_auc, 4),
                "val_acc": round(val_acc, 4),
                "epoch_time_s": round(epoch_duration, 2),
            }
            history.append(record)

            self.logger.info(
                f"Epoch {epoch:02d}/{self.num_epochs:02d} - "
                f"Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f} | "
                f"Val AUC: {val_auc:.4f} | Val ACC: {val_acc:.4f} | "
                f"Time: {epoch_duration:.1f}s"
            )

            if val_auc > best_auc + 1e-4 or best_epoch == 0:
                best_auc = val_auc
                best_acc = val_acc
                best_epoch = epoch

                tmp_path = ckpt_path + ".tmp"
                torch.save(
                    {
                        "model_name": self.model_name,
                        "model_config": self.model_config,
                        "fold": self.fold,
                        "epoch": epoch,
                        "val_auc": val_auc,
                        "val_acc": val_acc,
                        "model_state_dict": self.model.state_dict(),
                        "optimizer_state_dict": self.optimizer.state_dict(),
                    },
                    tmp_path,
                )
                os.replace(tmp_path, ckpt_path)
                self.logger.info(
                    f"--> Best checkpoint saved (Epoch {epoch:02d}, Val AUC: {val_auc:.4f})"
                )

            if epoch - best_epoch >= self.patience:
                self.logger.info(
                    f"Early stopping triggered at epoch {epoch} (No improvement since epoch {best_epoch})."
                )
                break

        total_time = time.time() - start_time
        self.logger.info(
            f"Finished training {self.model_name.upper()} Fold {self.fold} in {total_time:.1f}s. "
            f"Best Val AUC: {best_auc:.4f} (Epoch {best_epoch})"
        )

        return {
            "model_name": self.model_name,
            "fold": self.fold,
            "best_epoch": best_epoch,
            "best_val_auc": best_auc,
            "best_val_acc": best_acc,
            "total_time_s": total_time,
            "checkpoint_path": ckpt_path,
            "history": history,
        }
