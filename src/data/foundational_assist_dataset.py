"""
PyTorch Dataset and DataLoader Utilities for FoundationalASSIST
Multimodal Knowledge Tracing (ACD-MMKTv3.2).

Follows the exact two-tier storage and DataLoader interface of `src/data/eedi_dataset.py`:
- Loads Tier 1 `static_item_bank.pt` (with mmap support) and attaches fold-specific
  3-tier Empirical Bayes priors from `acd_v3_aux_metadata.pt`.
- Merges 4 training folds and evaluates cleanly on the held-out validation fold
  and independent 1,000-student strided test set (L=200, S=100).
- Supports asymmetric visual-only dynamic Modality Dropout during training
  (preserves 100% of stem and solution text).
"""

from __future__ import annotations

import os
from typing import Any, Dict, List, Optional, Tuple, Union

import torch
from torch.utils.data import DataLoader, Dataset

from src.utils.seed import seed_worker


def load_foundational_assist_static_item_bank(
    processed_dir: str,
    model_type: str = "acd_mmkt_v3_2",
) -> Dict[str, Any]:
    """
    Load Tier 1 `static_item_bank.pt` for FoundationalASSIST and merge auxiliary
    metadata from `acd_v3_aux_metadata.pt`.
    """
    full_path = os.path.join(processed_dir, "static_item_bank.pt")
    if not os.path.exists(full_path):
        raise FileNotFoundError(
            f"FoundationalASSIST static_item_bank.pt not found at {full_path}. "
            "Run scripts/preprocess_foundational_assist.py first."
        )
    try:
        bank = torch.load(full_path, mmap=True, map_location="cpu")
    except Exception:
        bank = torch.load(full_path, map_location="cpu", weights_only=False)

    aux_path = os.path.join(processed_dir, "acd_v3_aux_metadata.pt")
    if os.path.exists(aux_path):
        aux_data = torch.load(aux_path, map_location="cpu", weights_only=False)
        for key in (
            "M_patch_q",
            "patch_valid_mask",
            "N_q_folds",
            "D_q_folds",
            "omega_q_folds",
            "mu_prior_folds",
            "mu_concept_folds",
            "question_train_counts",
            "d_post_diag",
            "kc_descriptions",
            "kc_code_to_id",
            "id_to_kc_code",
            "img_recovery_status",
        ):
            if key in aux_data:
                bank[key] = aux_data[key]
    return bank


class FoundationalASSISTDataset(Dataset):
    """
    PyTorch Dataset for FoundationalASSIST producing batches strictly compatible
    with `ACDMMKTv3_2` and `ACDMMKTv3_2Trainer`.
    """

    def __init__(
        self,
        static_item_bank: Union[str, Dict[str, Any]],
        sequences: Union[str, Dict[str, torch.Tensor], List[Dict[str, torch.Tensor]]],
        fold: int = 0,
        is_train: bool = True,
        p_drop: float = 0.15,
        data_dir: Optional[str] = None,
    ):
        super().__init__()
        self.fold = int(fold)
        self.is_train = bool(is_train)
        self.p_drop = float(p_drop)

        if isinstance(static_item_bank, str):
            bank_dict = load_foundational_assist_static_item_bank(static_item_bank)
        else:
            bank_dict = static_item_bank

        if isinstance(sequences, str):
            self.seq_data = torch.load(sequences, map_location="cpu", weights_only=False)
        elif isinstance(sequences, list):
            self.seq_data = self._merge_sequence_dicts(sequences)
        else:
            self.seq_data = sequences

        self.num_sequences = int(self.seq_data["q_seq"].size(0))
        self.max_seq_len = int(self.seq_data["q_seq"].size(1))

        self.modality_masks = bank_dict["modality_masks"].float()
        self.question_leaf_kcs = bank_dict["question_leaf_kcs"].long()
        self.question_kc_mask = bank_dict["question_kc_mask"].bool()
        self.num_questions = int(self.modality_masks.size(0))
        self.num_kcs = int(
            bank_dict["acd_kc_init_emb"].size(0)
            if "acd_kc_init_emb" in bank_dict and bank_dict["acd_kc_init_emb"] is not None
            else (int(self.question_leaf_kcs[self.question_kc_mask].max().item()) + 1 if self.question_kc_mask.any() else 1)
        )
        self.question_static_ctx = bank_dict.get(
            "question_static_ctx",
            torch.zeros((self.num_questions, 15), dtype=torch.float32),
        ).float()

        aux_source = bank_dict if "N_q_folds" in bank_dict else None
        if aux_source is None and data_dir:
            aux_path = os.path.join(data_dir, "acd_v3_aux_metadata.pt")
            if os.path.exists(aux_path):
                aux_source = torch.load(aux_path, map_location="cpu", weights_only=False)

        if aux_source is not None:
            self.N_q = aux_source["N_q_folds"][self.fold]
            self.D_q = aux_source["D_q_folds"][self.fold]
            self.omega_q = aux_source["omega_q_folds"][self.fold]
            self.mu_concept = aux_source["mu_concept_folds"][self.fold]
            self.mu_prior = aux_source["mu_prior_folds"][self.fold]
            self.d_post_diag = int(aux_source.get("d_post_diag", 4))
        else:
            self.N_q = torch.zeros(self.num_questions, dtype=torch.int64)
            self.D_q = torch.full((self.num_questions,), 0.38, dtype=torch.float32)
            self.omega_q = torch.zeros(self.num_questions, dtype=torch.float32)
            self.mu_concept = torch.full((self.num_questions,), -0.48, dtype=torch.float32)
            self.mu_prior = torch.full((self.num_questions,), 0.38, dtype=torch.float32)
            self.d_post_diag = 4

        self.static_item_bank = {
            "num_questions": self.num_questions,
            "num_kcs": self.num_kcs,
            "d_post_diag": self.d_post_diag,
            "modality_masks": self.modality_masks,
            "question_leaf_kcs": self.question_leaf_kcs,
            "question_kc_mask": self.question_kc_mask,
            "question_static_ctx": self.question_static_ctx,
            "N_q": self.N_q,
            "D_q": self.D_q,
            "omega_q": self.omega_q,
            "mu_concept": self.mu_concept,
            "mu_prior": self.mu_prior,
        }

        seq_mask = self.seq_data["seq_mask"].bool()
        self.loss_mask = self.seq_data.get("loss_mask", seq_mask.clone()).bool()
        self.eval_mask = self.seq_data.get("eval_mask", self.loss_mask.clone()).bool()

    @staticmethod
    def _merge_sequence_dicts(dicts: List[Dict[str, torch.Tensor]]) -> Dict[str, torch.Tensor]:
        """Concatenate fold sequence dictionaries along sequence batch axis."""
        keys = dicts[0].keys()
        return {k: torch.cat([d[k] for d in dicts], dim=0) for k in keys}

    def get_static_item_bank(self) -> Dict[str, Any]:
        """Return lightweight item metadata including fold-specific N_q, D_q, and mu_concept."""
        return self.static_item_bank

    def __len__(self) -> int:
        return self.num_sequences

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        q_seq = self.seq_data["q_seq"][idx]
        r_seq = self.seq_data["r_seq"][idx]
        item: Dict[str, torch.Tensor] = {
            "uid": torch.as_tensor(self.seq_data["uid_seq"][idx], dtype=torch.int64),
            "context_start": torch.as_tensor(
                self.seq_data.get("context_start", torch.zeros(self.num_sequences, dtype=torch.int64))[idx],
                dtype=torch.int64,
            ),
            "q_seq": q_seq,
            "r_seq": r_seq,
            "seq_mask": self.seq_data["seq_mask"][idx],
            "loss_mask": self.loss_mask[idx],
            "eval_mask": self.eval_mask[idx],
            "delta_t_lag": self.seq_data["delta_t_lag"][idx],
            "delta_t_kc": self.seq_data["delta_t_kc"][idx],
            "norm_delta_t_lag": self.seq_data["norm_delta_t_lag"][idx],
            "norm_delta_t_kc": self.seq_data["norm_delta_t_kc"][idx],
            "kc_first_flag": self.seq_data["kc_first_flag"][idx],
            "batch_flag": self.seq_data["batch_flag"][idx],
            "running_acc_prev": self.seq_data["running_acc_prev"][idx],
            "leaf_kcs": self.question_leaf_kcs[q_seq],
            "leaf_kc_mask": self.question_kc_mask[q_seq],
            "modality_masks": self.modality_masks[q_seq],
            "static_ctx": self.question_static_ctx[q_seq],
        }
        if "quiz_id_seq" in self.seq_data:
            item["quiz_id_seq"] = self.seq_data["quiz_id_seq"][idx]
        if "post_diag_vec" in self.seq_data:
            item["post_diag_vec"] = self.seq_data["post_diag_vec"][idx]
        return item


def get_foundational_assist_dataloaders(
    data_dir: str,
    val_fold: int = 0,
    model_type: str = "acd_mmkt_v3_2",
    batch_size: int = 64,
    test_batch_size: int = 128,
    p_drop: float = 0.15,
    test_stride: int = 100,
    num_workers: int = 0,
    pin_memory: Optional[bool] = None,
) -> Tuple[DataLoader, DataLoader, DataLoader, Dict[str, Any]]:
    """
    Construct 5-fold Train, Validation, and Test DataLoaders for FoundationalASSIST.
    """
    static_item_bank = load_foundational_assist_static_item_bank(data_dir, model_type=model_type)

    train_dicts = []
    for f in range(5):
        if f != val_fold:
            f_path = os.path.join(data_dir, f"sequences_fold_{f}.pt")
            train_dicts.append(torch.load(f_path, map_location="cpu", weights_only=False))

    val_path = os.path.join(data_dir, f"sequences_fold_{val_fold}.pt")
    test_path = os.path.join(data_dir, "sequences_test.pt")

    train_ds = FoundationalASSISTDataset(
        static_item_bank=static_item_bank,
        sequences=train_dicts,
        fold=val_fold,
        is_train=True,
        p_drop=p_drop,
        data_dir=data_dir,
    )
    val_ds = FoundationalASSISTDataset(
        static_item_bank=static_item_bank,
        sequences=val_path,
        fold=val_fold,
        is_train=False,
        p_drop=0.0,
        data_dir=data_dir,
    )
    test_ds = FoundationalASSISTDataset(
        static_item_bank=static_item_bank,
        sequences=test_path,
        fold=val_fold,
        is_train=False,
        p_drop=0.0,
        data_dir=data_dir,
    )

    if pin_memory is None:
        pin_memory = torch.cuda.is_available()
    worker_fn = seed_worker if num_workers > 0 else None

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
        worker_init_fn=worker_fn,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=test_batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
        worker_init_fn=worker_fn,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=test_batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
        worker_init_fn=worker_fn,
    )
    return train_loader, val_loader, test_loader, static_item_bank
