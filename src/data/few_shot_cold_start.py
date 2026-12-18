"""
Exp 4.2: Leak-Free Cold-Start (15% / 30%) & Few-Shot Scaling Engine (K in {0, 5, 10, 20}).

Provides clean item holdout selection, deterministic interaction subsampling on train
and validation splits (guaranteeing strictly <= K interactions per held-out question in
Train and 0 held-out interactions in Val), and full Empirical Bayes prior recomputation
(mu_concept, D_q, N_q, omega_q) strictly from the post-mask training interactions.

Zero-Leakage Guarantees:
1. Overlap-consistent global-step tracking: when `uid_seq` and `context_start` are
   available on sliding windows, every student global interaction (uid, global_step) is
   decided consistently across both primary and context-overlap windows.
2. Hidden positions are masked across `q_seq`, `r_seq`, `post_diag_vec`, `seq_mask`,
   `loss_mask`, and `custom_eval_mask` so neither attention baselines (`AKT`) nor
   `PairwiseMonotonicRetriever` receive gradients or signals from held-out interactions.
3. At K = 0, `n_q[heldout] == 0`, `omega_q[heldout] == 0`, `D_q[heldout] == mu_prior[heldout]`,
   and Stage-2 LLTM-R residuals satisfy |epsilon_q|_{K=0} == 0.0.
"""

import math
from typing import Any, Dict, Optional, Set, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader


def select_heldout_question_mask(
    num_questions: int,
    holdout_ratio: float = 0.15,
    seed: int = 42,
) -> np.ndarray:
    """
    Deterministically select held-out question IDs matching the canonical seed=42
    15% selection in `run_colab_fold0_validation.py` / `v3_2_validation.py`.
    """
    rng = np.random.default_rng(seed)
    n_hold = max(1, int(float(holdout_ratio) * int(num_questions)))
    n_hold = min(int(num_questions) - 1, n_hold)
    heldout_qs = rng.choice(int(num_questions), size=n_hold, replace=False)
    mask = np.zeros(int(num_questions), dtype=bool)
    mask[heldout_qs] = True
    return mask


def _extract_unique_active_interactions(
    seq_data: Dict[str, torch.Tensor],
    loss_mask: Optional[torch.Tensor] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Extract unique active `(q, r)` interactions from a sequence store without
    double-counting overlapping context steps on strided windows.
    """
    q_np = seq_data["q_seq"].cpu().numpy().astype(np.int64)
    r_np = seq_data["r_seq"].cpu().numpy().astype(np.int64)
    sm_np = seq_data["seq_mask"].cpu().numpy().astype(bool)
    N_seq, L = q_np.shape

    if "uid_seq" in seq_data and "context_start" in seq_data:
        uid_np = seq_data["uid_seq"].cpu().numpy().astype(np.int64)
        ctx_np = seq_data["context_start"].cpu().numpy().astype(np.int64)
        seen_global: Set[Tuple[int, int]] = set()
        q_out = []
        r_out = []
        for i in range(N_seq):
            u = int(uid_np[i])
            c0 = int(ctx_np[i])
            valid_ts = np.where(sm_np[i])[0]
            for t in valid_ts:
                key = (u, c0 + int(t))
                if key not in seen_global:
                    seen_global.add(key)
                    q_out.append(int(q_np[i, t]))
                    r_out.append(int(r_np[i, t]))
        return np.asarray(q_out, dtype=np.int64), np.asarray(r_out, dtype=np.int64)

    if loss_mask is not None and "context_start" in seq_data:
        lm_np = loss_mask.cpu().numpy().astype(bool)
        ctx_np = seq_data["context_start"].cpu().numpy().astype(np.int64)
        keep_mask = sm_np & lm_np
        init_win = (ctx_np == 0) & sm_np[:, 0]
        keep_mask[init_win, 0] = True
        return q_np[keep_mask], r_np[keep_mask]

    return q_np[sm_np], r_np[sm_np]


def recompute_fold_priors_from_masked_train(
    train_seq_data: Dict[str, torch.Tensor],
    static_bank: Dict[str, Any],
    dataset_key: str,
    num_questions: Optional[int] = None,
    num_kcs: Optional[int] = None,
    loss_mask: Optional[torch.Tensor] = None,
    m_kc: float = 10.0,
    m_item: float = 1.0,
    kappa: float = 10.0,
) -> Dict[str, torch.Tensor]:
    """
    Recompute leak-free Empirical Bayes `N_q`, `D_q`, `omega_q`, `mu_prior`, and
    `mu_concept` strictly from post-mask training interactions.

    Uses 3-level hierarchy (Global -> L1 discipline -> Leaf KC) for Eedi when L1
    indicators exist in `question_static_ctx[:, 1:4]`, and 2-level hierarchy
    (Global -> Leaf KC) for XES3G5M, matching the preprocessing specifications.
    """
    leaf_kcs = static_bank["question_leaf_kcs"].long().cpu()
    leaf_kc_mask = static_bank["question_kc_mask"].bool().cpu()
    Q = int(num_questions if num_questions is not None else leaf_kcs.size(0))
    if num_kcs is not None:
        K_total = int(num_kcs)
    elif "acd_kc_init_emb" in static_bank and static_bank["acd_kc_init_emb"] is not None:
        K_total = int(static_bank["acd_kc_init_emb"].size(0))
    else:
        K_total = int(leaf_kcs.max().item()) + 1

    q_arr, r_arr = _extract_unique_active_interactions(train_seq_data, loss_mask=loss_mask)
    if len(q_arr) == 0:
        err_global = 0.5
        n_q = np.zeros(Q, dtype=np.int64)
        e_q = np.zeros(Q, dtype=np.float64)
    else:
        err_arr = 1.0 - r_arr.astype(np.float64)
        err_global = float(err_arr.mean())
        n_q = np.bincount(q_arr, minlength=Q)
        e_q = np.bincount(q_arr, weights=err_arr, minlength=Q)

    err_global = float(np.clip(err_global, 1e-4, 1.0 - 1e-4))
    n_q_t = torch.from_numpy(n_q).long()
    e_q_t = torch.from_numpy(e_q).double()

    is_eedi_3level = (
        dataset_key.lower() == "eedi"
        and "question_static_ctx" in static_bank
        and static_bank["question_static_ctx"] is not None
        and static_bank["question_static_ctx"].size(1) >= 4
    )

    if is_eedi_3level:
        sctx = static_bank["question_static_ctx"][:, 1:4].cpu().numpy()  # [Q, 3]
        q_l1 = np.argmax(sctx, axis=1)
        d_l1 = np.full(3, err_global, dtype=np.float64)
        for l1 in range(3):
            has_l1 = (q_l1 == l1)
            n_l1 = float(n_q[has_l1].sum())
            e_l1 = float(e_q[has_l1].sum())
            d_l1[l1] = (e_l1 + m_kc * err_global) / (n_l1 + m_kc)

        bar_d_kc = np.full(K_total, err_global, dtype=np.float64)
        lk_np = leaf_kcs.numpy()
        lm_np = leaf_kc_mask.numpy()
        # Accumulate per-leaf-KC counts from item counts
        for c in range(K_total):
            has_kc = ((lk_np == c) & lm_np).any(axis=1)
            if not has_kc.any():
                continue
            n_c = float(n_q[has_kc].sum())
            e_c = float(e_q[has_kc].sum())
            # Majority parent L1 discipline for leaf KC c
            l1_votes = q_l1[has_kc]
            l1_parent = int(np.bincount(l1_votes, minlength=3).argmax())
            bar_d_kc[c] = (e_c + m_kc * d_l1[l1_parent]) / (n_c + m_kc)
    else:
        n_kc = torch.zeros(K_total, dtype=torch.float64)
        e_kc = torch.zeros(K_total, dtype=torch.float64)
        if len(q_arr) > 0:
            q_t = torch.from_numpy(q_arr).long()
            r_t = torch.from_numpy(r_arr).long()
            b_lk = leaf_kcs[q_t]
            b_km = leaf_kc_mask[q_t]
            flat_kcs = b_lk[b_km].long()
            exp_r = r_t.unsqueeze(-1).expand_as(b_lk)[b_km].long()
            flat_err = flat_kcs[exp_r == 0]
            n_kc = torch.bincount(flat_kcs, minlength=K_total).double()
            if len(flat_err) > 0:
                e_kc = torch.bincount(flat_err, minlength=K_total).double()
        bar_d_kc = ((e_kc + m_kc * err_global) / (n_kc + m_kc)).numpy()

    mu_prior = torch.zeros(Q, dtype=torch.float32)
    mu_concept = torch.zeros(Q, dtype=torch.float32)
    lk_np = leaf_kcs.numpy()
    lm_np = leaf_kc_mask.numpy()
    for q in range(Q):
        kcs_q = lk_np[q][lm_np[q]]
        if len(kcs_q) > 0:
            p_val = float(np.mean(bar_d_kc[kcs_q]))
        else:
            p_val = err_global
        p_val = float(np.clip(p_val, 1e-4, 1.0 - 1e-4))
        mu_prior[q] = p_val
        mu_concept[q] = float(math.log(p_val / (1.0 - p_val)))

    n_qf = n_q_t.float()
    e_qf = e_q_t.float()
    d_q = ((e_qf + m_item * mu_prior) / (n_qf + m_item)).clamp(min=1e-4, max=1.0 - 1e-4)
    omega_q = n_qf / (n_qf + float(kappa))

    return {
        "n_q": n_q_t,
        "e_q": e_q_t.float(),
        "mu_prior": mu_prior,
        "mu_concept": mu_concept,
        "d_q": d_q,
        "omega_q": omega_q,
        "global_err_rate": torch.tensor(err_global, dtype=torch.float32),
    }


def _apply_mask_to_dataset(
    ds: Any,
    mask_positions: torch.Tensor,
    first_seen_q: int,
) -> None:
    """Zero out `q_seq`, `r_seq`, `post_diag_vec`, `seq_mask`, `loss_mask`, `custom_eval_mask` at `mask_positions`."""
    q_tensor = ds.seq_data["q_seq"].clone()
    q_tensor[mask_positions] = int(first_seen_q)
    ds.seq_data["q_seq"] = q_tensor

    r_tensor = ds.seq_data["r_seq"].clone()
    r_tensor[mask_positions] = 0
    ds.seq_data["r_seq"] = r_tensor

    if "post_diag_vec" in ds.seq_data and ds.seq_data["post_diag_vec"] is not None:
        pv = ds.seq_data["post_diag_vec"].clone()
        if pv.ndim == 4:
            pv[:, mask_positions, :] = 0.0
        else:
            pv[mask_positions, :] = 0.0
        ds.seq_data["post_diag_vec"] = pv

    ds.seq_data["seq_mask"] = ds.seq_data["seq_mask"].bool() & (~mask_positions)
    if "loss_mask" in ds.seq_data and ds.seq_data["loss_mask"] is not None:
        ds.seq_data["loss_mask"] = ds.seq_data["loss_mask"].bool() & (~mask_positions)
    if "eval_mask" in ds.seq_data and ds.seq_data["eval_mask"] is not None:
        ds.seq_data["eval_mask"] = ds.seq_data["eval_mask"].bool() & (~mask_positions)
    if hasattr(ds, "loss_mask") and ds.loss_mask is not None:
        ds.loss_mask = ds.loss_mask.bool() & (~mask_positions)
    if hasattr(ds, "custom_eval_mask") and ds.custom_eval_mask is not None:
        ds.custom_eval_mask = ds.custom_eval_mask.bool() & (~mask_positions)


def apply_few_shot_cold_start_mask(
    train_loader: DataLoader,
    val_loader: DataLoader,
    static_bank: Dict[str, Any],
    dataset_key: str,
    holdout_ratio: float = 0.15,
    max_train_interactions_per_heldout: int = 0,
    seed: int = 42,
) -> Dict[str, Any]:
    """
    Isolate held-out questions from `train_loader` and `val_loader` allowing at most
    `K = max_train_interactions_per_heldout` training interactions per held-out question
    (0 = strict Cold-Start Unseen; 5/10/20 = Few-Shot Scaling), then recompute all
    fold-level Empirical Bayes item priors from the remaining visible training interactions.

    Validation held-out occurrences are masked 100% across all K regimes to prevent
    early stopping from leaking validation performance on the target evaluation items.
    """
    num_questions = int(static_bank["modality_masks"].size(0))
    heldout_q_mask = select_heldout_question_mask(
        num_questions=num_questions,
        holdout_ratio=holdout_ratio,
        seed=seed,
    )
    heldout_t = torch.from_numpy(heldout_q_mask).bool()
    seen_candidates = np.where(~heldout_q_mask)[0]
    first_seen_q = int(seen_candidates[0]) if len(seen_candidates) > 0 else 0
    K = int(max(0, max_train_interactions_per_heldout))

    # 1. Validation loader: mask 100% of held-out item occurrences
    val_ds = val_loader.dataset
    val_held = heldout_t[val_ds.seq_data["q_seq"].long()]
    _apply_mask_to_dataset(val_ds, val_held, first_seen_q)

    # 2. Training loader: allow at most K first interactions per held-out item
    train_ds = train_loader.dataset
    q_tr = train_ds.seq_data["q_seq"].long()
    sm_tr = train_ds.seq_data["seq_mask"].bool()
    is_held_tr = heldout_t[q_tr] & sm_tr
    N_seq, L = q_tr.shape

    if K == 0:
        mask_tr = heldout_t[q_tr]
    else:
        mask_tr = heldout_t[q_tr] & (~sm_tr)  # always mask inactive padding if any
        q_np = q_tr.numpy()
        held_np = is_held_tr.numpy()
        kept_counts = np.zeros(num_questions, dtype=np.int64)

        has_global_ids = ("uid_seq" in train_ds.seq_data) and ("context_start" in train_ds.seq_data)
        if has_global_ids:
            uid_np = train_ds.seq_data["uid_seq"].cpu().numpy().astype(np.int64)
            ctx_np = train_ds.seq_data["context_start"].cpu().numpy().astype(np.int64)
            step_decision: Dict[Tuple[int, int], bool] = {}

        row_indices, col_indices = np.where(held_np)
        # Sort deterministically by (row, col)
        for idx_pair in range(len(row_indices)):
            i = int(row_indices[idx_pair])
            t = int(col_indices[idx_pair])
            q_id = int(q_np[i, t])
            if has_global_ids:
                g_key = (int(uid_np[i]), int(ctx_np[i]) + t)
                if g_key in step_decision:
                    allow = step_decision[g_key]
                else:
                    if kept_counts[q_id] < K:
                        kept_counts[q_id] += 1
                        allow = True
                    else:
                        allow = False
                    step_decision[g_key] = allow
            else:
                if kept_counts[q_id] < K:
                    kept_counts[q_id] += 1
                    allow = True
                else:
                    allow = False

            if not allow:
                mask_tr[i, t] = True

    _apply_mask_to_dataset(train_ds, mask_tr, first_seen_q)

    # 3. Recompute Empirical Bayes priors strictly from remaining visible train steps
    priors = recompute_fold_priors_from_masked_train(
        train_seq_data=train_ds.seq_data,
        static_bank=static_bank,
        dataset_key=dataset_key,
        num_questions=num_questions,
        loss_mask=getattr(train_ds, "loss_mask", None),
    )

    # Refresh dataset prior attributes cleanly
    for ds_obj in (train_ds, val_ds):
        ds_obj.N_q = priors["n_q"]
        ds_obj.D_q = priors["d_q"]
        ds_obj.omega_q = priors["omega_q"]
        ds_obj.mu_prior = priors["mu_prior"]
        ds_obj.mu_concept = priors["mu_concept"]
        if hasattr(ds_obj, "static_item_bank") and isinstance(ds_obj.static_item_bank, dict):
            ds_obj.static_item_bank["N_q"] = priors["n_q"]
            ds_obj.static_item_bank["D_q"] = priors["d_q"]
            ds_obj.static_item_bank["omega_q"] = priors["omega_q"]
            ds_obj.static_item_bank["mu_prior"] = priors["mu_prior"]
            ds_obj.static_item_bank["mu_concept"] = priors["mu_concept"]

    held_n = priors["n_q"][heldout_t]
    return {
        "heldout_q_mask": heldout_q_mask,
        "n_q": priors["n_q"],
        "d_q": priors["d_q"],
        "omega_q": priors["omega_q"],
        "mu_prior": priors["mu_prior"],
        "mu_concept_prior": priors["mu_concept"],
        "audit": {
            "holdout_ratio": float(holdout_ratio),
            "k_shot_cap": int(K),
            "num_heldout_questions": int(heldout_q_mask.sum()),
            "num_masked_train_steps": int(mask_tr.sum().item()),
            "num_masked_val_steps": int(val_held.sum().item()),
            "max_heldout_train_count": int(held_n.max().item()) if held_n.numel() > 0 else 0,
            "mean_heldout_train_count": float(held_n.float().mean().item()) if held_n.numel() > 0 else 0.0,
        },
    }
