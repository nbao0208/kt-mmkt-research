"""
PyTorch Dataset and DataLoader Utilities for Non-Multimodal Tabular KT Benchmarks
(ASSISTments 2009, 2012, 2017Chall) adapted to ACD-MMKTv3.2.

Loads lightweight split-aligned tensors from `data/processed/<dataset>/acd_v3/`
without allocating any multimodal text or vision feature buffers.
"""

import os
from typing import Any, Dict, List, Optional, Tuple, Union

import torch
from torch.utils.data import DataLoader, Dataset

from src.utils.seed import seed_worker


def load_assistments_static_item_bank(
    data_dir: str,
    model_type: str = "acd_mmkt_v3_2",
) -> Dict[str, Any]:
    """
    Load lightweight static item bank and fold-specific Empirical Bayes metadata
    from `data/processed/<dataset>/acd_v3/`.
    """
    bank_path = os.path.join(data_dir, "static_item_bank.pt")
    if not os.path.exists(bank_path):
        raise FileNotFoundError(
            f"ASSISTments static_item_bank.pt not found at {bank_path}. "
            f"Run scripts/prepare_assistments_datasets.py first."
        )
    bank = torch.load(bank_path, map_location="cpu", weights_only=False)
    aux_path = os.path.join(data_dir, "acd_v3_aux_metadata.pt")
    if os.path.exists(aux_path):
        aux_data = torch.load(aux_path, map_location="cpu", weights_only=False)
        for key in (
            "N_q_folds",
            "D_q_folds",
            "omega_q_folds",
            "mu_prior_folds",
            "mu_concept_folds",
        ):
            if key in aux_data:
                bank[key] = aux_data[key]
    return bank


class TabularACDDataset(Dataset):
    """
    PyTorch Dataset for split-aligned tabular KT benchmarks (ASSISTments 2009/2012/2017)
    producing batches strictly compatible with ACDMMKTv3_2 and ACDMMKTv3_2Trainer.
    """

    def __init__(
        self,
        static_item_bank: Union[str, Dict[str, Any]],
        sequences: Union[str, Dict[str, torch.Tensor], List[Dict[str, torch.Tensor]]],
        fold: int = 0,
        is_train: bool = True,
        data_dir: Optional[str] = None,
    ):
        super().__init__()
        self.fold = int(fold)
        self.is_train = bool(is_train)

        if isinstance(static_item_bank, str):
            bank_dict = load_assistments_static_item_bank(static_item_bank)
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

        self.modality_masks = bank_dict["modality_masks"]
        self.question_leaf_kcs = bank_dict["question_leaf_kcs"]
        self.question_kc_mask = bank_dict["question_kc_mask"]
        self.num_questions = int(self.modality_masks.size(0))
        self.num_kcs = int(
            bank_dict.get(
                "num_kcs",
                int(self.question_leaf_kcs[self.question_kc_mask].max().item()) + 1
                if self.question_kc_mask.any()
                else 1,
            )
        )
        self.question_static_ctx = bank_dict.get(
            "question_static_ctx",
            torch.zeros((self.num_questions, 15), dtype=torch.float32),
        )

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
        else:
            self.N_q = torch.zeros(self.num_questions, dtype=torch.int64)
            self.D_q = torch.full((self.num_questions,), 0.5, dtype=torch.float32)
            self.omega_q = torch.zeros(self.num_questions, dtype=torch.float32)
            self.mu_concept = torch.zeros(self.num_questions, dtype=torch.float32)
            self.mu_prior = torch.full((self.num_questions,), 0.5, dtype=torch.float32)

        self.static_item_bank = {
            "num_questions": self.num_questions,
            "num_kcs": self.num_kcs,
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
        if "loss_mask" in self.seq_data:
            self.loss_mask = self.seq_data["loss_mask"].bool()
        else:
            self.loss_mask = seq_mask.clone()
            self.loss_mask[:, 0] = False

        if "eval_mask" in self.seq_data:
            self.eval_mask = self.seq_data["eval_mask"].bool()
        else:
            self.eval_mask = self.loss_mask.clone()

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
        return {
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


def get_assistments_dataloaders(
    data_dir: str,
    val_fold: int = 0,
    model_type: str = "acd_mmkt_v3_2",
    batch_size: int = 64,
    test_batch_size: int = 128,
    num_workers: int = 0,
    pin_memory: Optional[bool] = None,
) -> Tuple[DataLoader, DataLoader, DataLoader, Dict[str, Any]]:
    """
    Construct 5-fold Train, Validation, and Test DataLoaders for an ASSISTments benchmark.
    """
    static_item_bank = load_assistments_static_item_bank(data_dir, model_type=model_type)

    train_dicts = []
    for f in range(5):
        if f != val_fold:
            f_path = os.path.join(data_dir, f"sequences_fold_{f}.pt")
            train_dicts.append(torch.load(f_path, map_location="cpu", weights_only=False))

    val_path = os.path.join(data_dir, f"sequences_fold_{val_fold}.pt")
    test_path = os.path.join(data_dir, "sequences_test.pt")

    train_ds = TabularACDDataset(
        static_item_bank=static_item_bank,
        sequences=train_dicts,
        fold=val_fold,
        is_train=True,
        data_dir=data_dir,
    )
    val_ds = TabularACDDataset(
        static_item_bank=static_item_bank,
        sequences=val_path,
        fold=val_fold,
        is_train=False,
        data_dir=data_dir,
    )
    test_ds = TabularACDDataset(
        static_item_bank=static_item_bank,
        sequences=test_path,
        fold=val_fold,
        is_train=False,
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
