"""
Unit and Integration Tests for ACD-MMKTv3.2+ Optimization & Validation (Phases 1-3).

Verifies all 8 verification groups:
1. Strict causality of `v_post` (`post_diag_vec`) on `AKTBaseline` and `QIKTBaseline`.
2. `use_multimodal=False` Pure KC mode on `ACDMMKTv3_2` (zero Sub1 fusion/difficulty params,
   zeroed delta_mu_*, clean S1->S2 training step).
3. Format-Conditioned Bounded 3PL-IRT (`is_mcq=0` exact 2PL collapse, `is_mcq=1` bounded guessing,
   |dtheta/dmu|_max == 0.0, dp_hat/dmu <= 0, Decision Faithfulness with (1+c_q)/2 threshold,
   fp32 log-space BCE exactness & extreme-logit stability, lambda_c loss_guess).
4. C10 KC-Aware Pairwise Ebbinghaus (`n_same + n_other == t - tau - 1`, strict future causality
   on `q_seq`, `r_seq`, `leaf_kcs`, `quiz_id_seq`, and `split_batch_signal`).
5. Stage-1 Cosine Annealing `beta_d` schedule (`_get_stage1_beta_d`) & train-only
   `_apply_random_prefix_masking` without dataset mutation.
6. Dynamic `P=196` visual patches in `ACDMMKTv3_2` forward/backward and `compute_patch_visual_stats`.
7. Strict backward compatibility of default `ACDMMKTv3_2`, `AKTBaseline`, and `QIKTBaseline`
   (including optional `strict=True` load against local Fold-0 v3.2 checkpoint if present).
8. Phase-2a automated gate selection (`evaluate_phase2a_gates`), locked candidate loading
   (`load_locked_candidate_config`), and dynamic Phase-3 ablation spec generation (`build_phase3_specs`).
"""

import json
import os
import sys
from pathlib import Path
from typing import Dict

import numpy as np
import pytest
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from scripts.analysis.audit_item_evidence import compute_patch_visual_stats
from scripts.run_colab_v3_2_plus_optimization import (
    build_phase3_specs,
    evaluate_phase2a_gates,
    load_locked_candidate_config,
)
from src.evaluation.local_validation_suite import run_c12_monotonicity_audit
from src.models.baselines.sota_kt_models import AKTBaseline, QIKTBaseline, build_sota_baseline
from src.models.mmkt.acd_mmkt_v3_2 import ACDMMKTv3_2
from src.models.modules.pairwise_monotonic_retriever import PairwiseMonotonicRetriever
from src.training.acd_v3_2_trainer import ACDMMKTv3_2Trainer
from src.training.losses import ACDMMKTv3_2Loss


def _make_bank(
    num_q: int = 32,
    num_kcs: int = 12,
    d_raw: int = 64,
    num_patches: int = 49,
    d_post_diag: int = 8,
    include_ctx_mcq: bool = True,
) -> Dict[str, torch.Tensor]:
    """Create a deterministic synthetic static item bank for fast unit testing."""
    g = torch.Generator().manual_seed(42)
    leaf_kcs = torch.randint(0, num_kcs, (num_q, 6), generator=g)
    kc_mask = torch.zeros((num_q, 6), dtype=torch.bool)
    kc_mask[:, 0] = True
    kc_mask[: num_q // 2, 1] = True

    mod_masks = torch.ones((num_q, 3), dtype=torch.float32)
    mod_masks[::2, 0] = 0.0

    m_patch = torch.zeros((num_q, num_patches), dtype=torch.float32)
    keep_p = max(1, (num_patches * 4) // 5)
    m_patch[:, keep_p:] = -1e9

    static_ctx = torch.rand((num_q, 15), generator=g)
    if include_ctx_mcq:
        static_ctx[: num_q // 2, 0] = 1.0
        static_ctx[num_q // 2 :, 0] = 0.0

    return {
        "acd_E_txt_q": torch.randn((num_q, 10, d_raw), generator=g).half(),
        "acd_mask_txt_q": torch.ones((num_q, 10), dtype=torch.bool),
        "acd_E_img_q": torch.randn((num_q, num_patches, d_raw), generator=g).half(),
        "acd_E_txt_s": torch.randn((num_q, 12, d_raw), generator=g).half(),
        "acd_mask_txt_s": torch.ones((num_q, 12), dtype=torch.bool),
        "acd_E_img_s": torch.randn((num_q, num_patches, d_raw), generator=g).half(),
        "mg_v_txt_q": torch.randn((num_q, d_raw), generator=g).half(),
        "mg_v_txt_s": torch.randn((num_q, d_raw), generator=g).half(),
        "mg_v_img_q": torch.randn((num_q, d_raw), generator=g).half(),
        "acd_kc_init_emb": torch.randn((num_kcs, d_raw), generator=g),
        "modality_masks": mod_masks,
        "question_leaf_kcs": leaf_kcs,
        "question_kc_mask": kc_mask,
        "question_static_ctx": static_ctx,
        "M_patch_q": m_patch,
        "mu_concept_folds": torch.zeros((5, num_q)),
        "d_post_diag": d_post_diag,
    }


def _make_batch(
    B: int = 4,
    L: int = 14,
    num_q: int = 32,
    bank: Dict[str, torch.Tensor] = None,
    d_post_diag: int = 8,
    include_quiz_id: bool = True,
) -> Dict[str, torch.Tensor]:
    """Create a deterministic synthetic student batch matching dataset collation output."""
    g = torch.Generator().manual_seed(17)
    q_seq = torch.randint(0, num_q, (B, L), generator=g)
    r_seq = torch.randint(0, 2, (B, L), generator=g)
    seq_mask = torch.ones((B, L), dtype=torch.bool)
    loss_mask = torch.ones((B, L), dtype=torch.bool)
    loss_mask[:, 0] = False
    mod_masks = bank["modality_masks"][q_seq].clone() if bank is not None else torch.ones((B, L, 3))
    dt_lag = torch.rand((B, L), generator=g) * 0.5
    dt_lag[:, 3] = 0.0  # force an explicit zero-gap batch boundary at t=3
    batch = {
        "q_seq": q_seq,
        "r_seq": r_seq,
        "seq_mask": seq_mask,
        "loss_mask": loss_mask,
        "eval_mask": loss_mask.clone(),
        "norm_delta_t_lag": dt_lag,
        "norm_delta_t_kc": torch.rand((B, L), generator=g) * 0.5,
        "kc_first_flag": (torch.rand((B, L), generator=g) < 0.2).float(),
        "batch_flag": (dt_lag == 0.0).float(),
        "post_diag_vec": torch.randn((B, L, d_post_diag), generator=g),
        "modality_masks": mod_masks,
        "context_start": torch.zeros((B,), dtype=torch.long),
    }
    if include_quiz_id:
        quiz_id_seq = torch.arange(L).unsqueeze(0).expand(B, L) // 3 + 1
        batch["quiz_id_seq"] = quiz_id_seq
    return batch


class _SyntheticDataset(Dataset):
    """Minimal sequence dataset wrapping a synthetic batch for trainer tests."""

    def __init__(self, batch: Dict[str, torch.Tensor]):
        self.batch = batch
        self.n = int(batch["q_seq"].size(0))

    def __len__(self) -> int:
        return self.n

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        return {k: v[idx] for k, v in self.batch.items() if isinstance(v, torch.Tensor)}


# ---------------------------------------------------------------------------
# 1. Strict Causality of v_post on SOTA Baselines (AKT & QIKT)
# ---------------------------------------------------------------------------

def test_sota_baselines_vpost_strict_causality():
    """Verify AKT_EF+v_post and QIKT+v_post cannot leak post_diag_vec[:, t:] into step t."""
    num_q, num_kcs, B, L, d_post = 24, 8, 3, 12, 8
    bank = _make_bank(num_q=num_q, num_kcs=num_kcs, d_raw=32, d_post_diag=d_post)
    batch = _make_batch(B=B, L=L, num_q=num_q, bank=bank, d_post_diag=d_post)

    akt_vp = build_sota_baseline(
        "akt_early_fusion_vpost",
        num_questions=num_q,
        num_kcs=num_kcs,
        d_model=32,
        dropout=0.0,
        static_item_bank=bank,
        d_post_diag=d_post,
    )
    qikt_vp = build_sota_baseline(
        "qikt_vpost",
        num_questions=num_q,
        num_kcs=num_kcs,
        d_model=32,
        dropout=0.0,
        static_item_bank=bank,
        d_post_diag=d_post,
    )
    assert isinstance(akt_vp, AKTBaseline) and akt_vp.W_post is not None
    assert isinstance(qikt_vp, QIKTBaseline) and qikt_vp.W_post is not None

    t_cut = 5
    batch_future_pert = {k: v.clone() if isinstance(v, torch.Tensor) else v for k, v in batch.items()}
    batch_future_pert["post_diag_vec"][:, t_cut:, :] += 10.0

    batch_past_pert = {k: v.clone() if isinstance(v, torch.Tensor) else v for k, v in batch.items()}
    batch_past_pert["post_diag_vec"][:, :t_cut, :] += 10.0

    for model in (akt_vp, qikt_vp):
        model.eval()
        with torch.no_grad():
            p_base = model(batch)["probs"]
            p_fut = model(batch_future_pert)["probs"]
            p_past = model(batch_past_pert)["probs"]

        # Perturbing post_diag_vec[:, t_cut:] must have 0.0 effect on steps <= t_cut.
        diff_causal = (p_fut[:, : t_cut + 1] - p_base[:, : t_cut + 1]).abs().max().item()
        assert diff_causal == 0.0

        # Perturbing earlier steps must influence future predictions (>= t_cut).
        diff_past = (p_past[:, t_cut:] - p_base[:, t_cut:]).abs().max().item()
        assert diff_past > 1e-4


# ---------------------------------------------------------------------------
# 2. Pure KC Mode (use_multimodal=False)
# ---------------------------------------------------------------------------

def test_acd_mmkt_v3_2_pure_kc_mode(tmp_path):
    """Verify use_multimodal=False drops multimodal Sub1 difficulty heads and trains cleanly S1->S2."""
    num_q, num_kcs = 24, 8
    bank = _make_bank(num_q=num_q, num_kcs=num_kcs, d_raw=32)
    batch = _make_batch(B=4, L=10, num_q=num_q, bank=bank)

    model = ACDMMKTv3_2(
        static_item_bank=bank,
        d_raw_txt=32,
        d_raw_img=32,
        d_model=32,
        num_heads=4,
        use_multimodal=False,
        dropout=0.0,
    )
    assert model.sub1.use_multimodal is False
    assert model.sub2.use_multimodal is False
    sub1_params = list(model.sub1.named_parameters())
    assert len(sub1_params) == 0, f"Pure KC Sub1 should have 0 fusion/diff params, got {[n for n, _ in sub1_params]}"
    assert model.sub2.fc_txt_hidden is None
    assert model.sub2.fc_vis_hidden is None
    assert model.sub2.fc_sol_hidden is None
    assert model.sub2.concept_encoder.discrete_kc_emb is not None

    out = model(batch)
    assert out["delta_mu_vis"].abs().max().item() == 0.0
    assert out["delta_mu_txt"].abs().max().item() == 0.0
    assert out["delta_mu_sol"].abs().max().item() == 0.0
    props = out["clean_item_props"]
    assert props["d_q"].abs().max().item() == 0.0
    assert torch.allclose(props["x_q"], props["c_C"])

    ds = _SyntheticDataset(batch)
    loader = DataLoader(ds, batch_size=2, shuffle=False)
    trainer = ACDMMKTv3_2Trainer(
        model=model,
        train_loader=loader,
        val_loader=loader,
        test_loader=loader,
        d_q=torch.zeros(num_q),
        n_q=torch.full((num_q,), 10.0),
        device="cpu",
        save_dir=str(tmp_path / "pure_kc_ckpt"),
    )
    res = trainer.train(stage1_epochs=1, stage2_epochs=1)
    assert np.isfinite(res["best_val_auc"])


# ---------------------------------------------------------------------------
# 3. Format-Conditioned Bounded 3PL-IRT & fp32 Log-Space Loss
# ---------------------------------------------------------------------------

def test_format_conditioned_bounded_3pl_irt_and_loss():
    """Verify 3PL guessing bounds, is_mcq=0 collapse, zero theta leakage, faithfulness, and fp32 BCE."""
    num_q, num_kcs = 24, 8
    bank = _make_bank(num_q=num_q, num_kcs=num_kcs, d_raw=32, include_ctx_mcq=True)
    batch = _make_batch(B=4, L=10, num_q=num_q, bank=bank)

    model = ACDMMKTv3_2(
        static_item_bank=bank,
        d_raw_txt=32,
        d_raw_img=32,
        d_model=32,
        num_heads=4,
        use_3pl_guessing=True,
        max_guess=0.25,
        is_mcq_ctx_idx=0,
        dropout=0.0,
    )
    model.eval()
    out = model(batch)
    c_guess = out["c_guess"]
    is_mcq = out["is_mcq"]
    assert torch.all((c_guess >= 0.0) & (c_guess <= 0.25))

    non_mcq_mask = is_mcq == 0.0
    mcq_mask = is_mcq == 1.0
    assert non_mcq_mask.any() and mcq_mask.any()
    assert c_guess[non_mcq_mask].abs().max().item() == 0.0
    assert torch.all((c_guess[mcq_mask] > 0.0) & (c_guess[mcq_mask] < 0.25))

    # Strict zero theta leakage and strict negative difficulty monotonicity under 3PL
    ctx = {"strided_seq": batch, "eval_mask": batch["eval_mask"]}
    audit = run_c12_monotonicity_audit(
        dataset_key="eedi",
        model=model,
        ctx=ctx,
        mu_concept_prior=torch.zeros(num_q),
        device=torch.device("cpu"),
    )
    assert audit["dtheta_dmu_abs_max"] == 0.0
    assert audit["dphat_dmu_gt_0_violation_rate_pct"] == 0.0
    assert audit["decision_faithfulness_pct"] == 100.0
    assert audit["is_3pl_irt"] is True

    # extract_evidence Tier-1 prediction faithfulness must respect (1 + c_q) / 2
    ev_mcq = model.extract_evidence(batch, sample_idx=0, target_step=2)
    t1 = ev_mcq["tier1_psychometrics"]
    assert "c_guess" in t1
    expected_faithful = (t1["p_hat"] >= 0.5 * (1.0 + t1["c_guess"])) == (t1["delta_gap"] >= 0.0)
    assert t1["prediction_faithful"] == expected_faithful

    # fp32 log-space 3PL BCE parity against exact formula + stability on extreme logits
    loss_fn = ACDMMKTv3_2Loss(beta_d_stage1=0.0, lambda_c=0.05)
    z_mod = torch.tensor([[-2.5, 0.3, 2.0, -0.7]], dtype=torch.float32, requires_grad=True)
    y_mod = torch.tensor([[0.0, 1.0, 1.0, 0.0]], dtype=torch.float32)
    c_mod = torch.tensor([[0.20, 0.15, 0.0, 0.18]], dtype=torch.float32)
    mask_mod = torch.ones_like(y_mod, dtype=torch.bool)

    sig_z = torch.sigmoid(z_mod.detach())
    p_exact = c_mod + (1.0 - c_mod) * sig_z
    bce_exact = -(y_mod * torch.log(p_exact) + (1.0 - y_mod) * torch.log(1.0 - p_exact)).mean()

    fake_out = {
        "logits": z_mod,
        "theta": torch.zeros_like(z_mod),
        "a_disc": torch.ones_like(z_mod),
        "mu_q": torch.zeros_like(z_mod),
        "tilde_mu": torch.zeros_like(z_mod),
        "epsilon_q": torch.zeros(4),
        "c_guess": c_mod,
        "training_stage": 1,
    }
    nq_t = torch.full((4,), 10.0)
    dq_t = torch.full((4,), 0.5)
    q_t = torch.arange(4, dtype=torch.long).unsqueeze(0)
    loss_mod, res_mod = loss_fn(fake_out, y_mod, mask_mod, n_q_all=nq_t, d_q_all=dq_t, q_seq=q_t, stage=1)
    assert torch.isfinite(loss_mod)
    assert res_mod["loss_bce"] == pytest.approx(float(bce_exact.item()), abs=1e-6)
    assert res_mod["loss_guess"] > 0.0

    # Extreme logits (+50 / -50) must stay finite with finite gradients
    z_ext = torch.tensor([[50.0, -50.0, -50.0, 50.0]], dtype=torch.float32, requires_grad=True)
    c_ext = torch.tensor([[0.22, 0.22, 0.22, 0.0]], dtype=torch.float32)
    fake_ext = dict(fake_out, logits=z_ext, c_guess=c_ext)
    loss_ext, _ = loss_fn(fake_ext, y_mod, mask_mod, n_q_all=nq_t, d_q_all=dq_t, q_seq=q_t, stage=1)
    assert torch.isfinite(loss_ext)
    loss_ext.backward()
    assert torch.isfinite(z_ext.grad).all()


# ---------------------------------------------------------------------------
# 4. C10 KC-Aware Pairwise Ebbinghaus & Split Batch Signal
# ---------------------------------------------------------------------------

def test_c10_kc_aware_decay_and_split_batch_causality():
    """Verify intervening KC counts, split_batch_signal, and strict future causality."""
    B, L, num_kcs = 2, 8, 6
    leaf_kcs = torch.tensor(
        [
            [[0, 1], [2, 3], [0, 4], [5, 0], [1, 2], [0, 3], [4, 5], [0, 1]],
            [[1, 1], [1, 1], [2, 2], [1, 1], [3, 3], [1, 1], [2, 2], [1, 1]],
        ],
        dtype=torch.long,
    )
    leaf_kc_mask = torch.ones((B, L, 2), dtype=torch.bool)
    n_same, n_other = PairwiseMonotonicRetriever.compute_kc_intervening_counts(leaf_kcs, leaf_kc_mask)

    for b in range(B):
        for t in range(L):
            for tau in range(L):
                if tau < t:
                    assert n_same[b, t, tau].item() + n_other[b, t, tau].item() == float(t - tau - 1)
                else:
                    assert n_same[b, t, tau].item() == 0.0
                    assert n_other[b, t, tau].item() == 0.0

    # Strictly causal end-to-end test inside ACDMMKTv3_2 with kc_aware_decay & split_batch_signal
    num_q = 20
    bank = _make_bank(num_q=num_q, num_kcs=num_kcs, d_raw=32)
    batch = _make_batch(B=2, L=10, num_q=num_q, bank=bank, include_quiz_id=True)
    model = ACDMMKTv3_2(
        static_item_bank=bank,
        d_raw_txt=32,
        d_raw_img=32,
        d_model=32,
        num_heads=4,
        kc_aware_decay=True,
        split_batch_signal=True,
        dropout=0.0,
    )
    model.eval()
    assert model.sub3.omega_same is not None
    assert model.sub3.eta_zero_dt is not None
    assert model.sub3.eta_same_quiz is not None

    t_cut = 5
    pert_r = {k: v.clone() if isinstance(v, torch.Tensor) else v for k, v in batch.items()}
    pert_r["r_seq"][:, t_cut:] = 1 - pert_r["r_seq"][:, t_cut:]

    pert_q_future = {k: v.clone() if isinstance(v, torch.Tensor) else v for k, v in batch.items()}
    pert_q_future["q_seq"][:, t_cut + 1 :] = (pert_q_future["q_seq"][:, t_cut + 1 :] + 3) % num_q
    pert_q_future["modality_masks"] = bank["modality_masks"][pert_q_future["q_seq"]]

    pert_quiz = {k: v.clone() if isinstance(v, torch.Tensor) else v for k, v in batch.items()}
    pert_quiz["quiz_id_seq"][:, t_cut + 1 :] += 99

    with torch.no_grad():
        theta_base = model(batch)["theta"]
        theta_r = model(pert_r)["theta"]
        theta_q = model(pert_q_future)["theta"]
        theta_quiz = model(pert_quiz)["theta"]

    # r_seq at >= t_cut must not affect theta at <= t_cut
    assert (theta_r[:, : t_cut + 1] - theta_base[:, : t_cut + 1]).abs().max().item() < 1e-6
    # future questions/quiz IDs at > t_cut must not affect theta at <= t_cut
    assert (theta_q[:, : t_cut + 1] - theta_base[:, : t_cut + 1]).abs().max().item() < 1e-6
    assert (theta_quiz[:, : t_cut + 1] - theta_base[:, : t_cut + 1]).abs().max().item() < 1e-6

    # Safe fallback when quiz_id_seq is omitted
    batch_no_quiz = {k: v for k, v in batch.items() if k != "quiz_id_seq"}
    with torch.no_grad():
        out_no_quiz = model(batch_no_quiz)
    assert torch.isfinite(out_no_quiz["probs"]).all()


# ---------------------------------------------------------------------------
# 5. Stage-1 Cosine beta_d Schedule & Random Prefix Masking
# ---------------------------------------------------------------------------

def test_cosine_beta_d_schedule_and_random_prefix_masking(tmp_path):
    """Verify Stage-1 cosine beta_d hold/decay and train-only non-mutating prefix masking."""
    num_q, num_kcs = 16, 6
    bank = _make_bank(num_q=num_q, num_kcs=num_kcs, d_raw=32)
    batch = _make_batch(B=4, L=20, num_q=num_q, bank=bank)
    batch["context_start"] = torch.tensor([0, 0, 12, 0], dtype=torch.long)

    model = ACDMMKTv3_2(static_item_bank=bank, d_raw_txt=32, d_raw_img=32, d_model=32, num_heads=4, dropout=0.0)
    ds = _SyntheticDataset(batch)
    loader = DataLoader(ds, batch_size=4, shuffle=False)

    trainer = ACDMMKTv3_2Trainer(
        model=model,
        train_loader=loader,
        val_loader=loader,
        d_q=torch.zeros(num_q),
        beta_d_stage1=0.10,
        beta_d_hold_epochs=10,
        beta_d_stage1_min=0.01,
        random_prefix_prob=1.0,
        random_prefix_min_len=6,
        device="cpu",
        save_dir=str(tmp_path / "sched_ckpt"),
    )

    assert trainer._get_stage1_beta_d(0, 50) == pytest.approx(0.10)
    assert trainer._get_stage1_beta_d(9, 50) == pytest.approx(0.10)
    mid_bd = trainer._get_stage1_beta_d(30, 50)
    assert 0.01 < mid_bd < 0.10
    assert trainer._get_stage1_beta_d(49, 50) == pytest.approx(0.01)

    trainer_const = ACDMMKTv3_2Trainer(
        model=model,
        train_loader=loader,
        val_loader=loader,
        d_q=torch.zeros(num_q),
        beta_d_stage1=0.10,
        beta_d_stage1_min=None,
        device="cpu",
        save_dir=str(tmp_path / "const_ckpt"),
    )
    assert trainer_const._get_stage1_beta_d(49, 50) == pytest.approx(0.10)

    # Random prefix masking must keep context_start != 0 untouched and avoid mutating input
    orig_seq_mask = batch["seq_mask"].clone()
    orig_loss_mask = batch["loss_mask"].clone()
    masked = trainer._apply_random_prefix_masking(batch)
    assert torch.equal(batch["seq_mask"], orig_seq_mask)
    assert torch.equal(batch["loss_mask"], orig_loss_mask)
    assert torch.equal(masked["seq_mask"][2], orig_seq_mask[2])  # context_start == 12 untouched
    assert masked["seq_mask"][0].sum().item() >= 6
    assert masked["loss_mask"][0][~masked["seq_mask"][0]].sum().item() == 0


# ---------------------------------------------------------------------------
# 6. Dynamic Visual Patch Count P=196
# ---------------------------------------------------------------------------

def test_dynamic_196_patch_support(tmp_path):
    """Verify ACDMMKTv3_2 and compute_patch_visual_stats handle P=196 (14x14) patches cleanly."""
    num_q, num_kcs, d_raw = 16, 6, 32
    bank_196 = _make_bank(num_q=num_q, num_kcs=num_kcs, d_raw=d_raw, num_patches=196)
    batch = _make_batch(B=2, L=8, num_q=num_q, bank=bank_196)

    model = ACDMMKTv3_2(
        static_item_bank=bank_196,
        d_raw_txt=d_raw,
        d_raw_img=d_raw,
        d_model=32,
        num_heads=4,
        dropout=0.0,
    )
    assert model.bank_M_patch_q.shape == (num_q, 196)

    out = model(batch)
    loss = out["logits"].sum()
    loss.backward()
    assert out["logits"].shape == (2, 8)
    assert torch.isfinite(out["probs"]).all()

    img_path = tmp_path / "synthetic_140.png"
    arr = np.full((140, 140, 3), 240, dtype=np.uint8)
    arr[20:60, 20:60, :] = 20
    Image.fromarray(arr).save(img_path)

    ink_p, edge_p, sat_p = compute_patch_visual_stats(img_path, grid_size=14)
    assert len(ink_p) == 196 and len(edge_p) == 196 and len(sat_p) == 196
    assert np.isfinite(ink_p).all() and np.isfinite(edge_p).all() and np.isfinite(sat_p).all()


# ---------------------------------------------------------------------------
# 7. Strict Backward Compatibility (Default Flags & SOTA Baseline Weights)
# ---------------------------------------------------------------------------

def test_strict_backward_compatibility_with_defaults():
    """Verify default flags preserve exact state_dict keys, param counts, and optional Fold-0 load."""
    num_q, num_kcs = 24, 8
    bank = _make_bank(num_q=num_q, num_kcs=num_kcs, d_raw=32)

    m_default = ACDMMKTv3_2(static_item_bank=bank, d_raw_txt=32, d_raw_img=32, d_model=32, num_heads=4)
    sd_keys = set(m_default.state_dict().keys())

    # Persistent state_dict must stay identical to prior v3.2 (bank_is_mcq is non-persistent)
    assert "bank_is_mcq" not in sd_keys
    for forbidden in (
        "sub4.W_c",
        "sub3.omega_same",
        "sub3.omega_other",
        "sub3.eta_zero_dt",
        "sub3.eta_same_quiz",
    ):
        assert forbidden not in sd_keys

    # Also verify SOTA baselines with d_post_diag=0 carry no W_post parameter
    akt0 = AKTBaseline(num_q, num_kcs, d_model=32, static_item_bank=bank, d_post_diag=0)
    qikt0 = QIKTBaseline(num_q, num_kcs, d_model=32, static_item_bank=bank, d_post_diag=0)
    assert not any("W_post" in k for k in akt0.state_dict().keys())
    assert not any("W_post" in k for k in qikt0.state_dict().keys())

    # Optional check against a real Fold-0 v3.2 checkpoint if available on disk
    ckpt_candidates = [
        Path("outputs/checkpoints/acd_mmkt_v3_2_fold0/eedi/v3_2_pairwise_gcn/best_model.pt"),
        Path("outputs/checkpoints/acd_mmkt_v3_2_fold0_validation/eedi/v3_2_lite/best_model.pt"),
    ]
    real_ckpt = next((p for p in ckpt_candidates if p.exists()), None)
    eedi_bank_p = Path("data/processed/Eedi/static_item_bank.pt")
    if real_ckpt is not None and eedi_bank_p.exists():
        real_bank = torch.load(eedi_bank_p, map_location="cpu", weights_only=False)
        payload = torch.load(real_ckpt, map_location="cpu", weights_only=False)
        state = payload["model_state_dict"] if "model_state_dict" in payload else payload
        d_raw_txt = int(real_bank["acd_E_txt_q"].size(-1))
        d_raw_img = int(real_bank["acd_E_img_q"].size(-1))
        lite_flag = "lite" in str(real_ckpt)
        m_real = ACDMMKTv3_2(
            static_item_bank=real_bank,
            d_raw_txt=d_raw_txt,
            d_raw_img=d_raw_img,
            d_model=128,
            use_exercise_attn=not lite_flag,
        )
        m_real.load_state_dict(state, strict=True)


# ---------------------------------------------------------------------------
# 8. Phase-2a Automated Gate Selection & Dynamic Phase-3 Ablations
# ---------------------------------------------------------------------------

def _make_fake_phase2a_record(
    auc: float,
    ece: float,
    rho_content: float = 0.94,
    long_1d: float = 0.7745,
    long_7d: float = 0.7660,
    cg_std: float = 0.04,
    time_share: float = 35.0,
) -> Dict:
    return {
        "nan_inf_count": 0,
        "stage1": {"test_metrics": {"auc": auc - 0.002}},
        "test_metrics": {"auc": auc, "ece": ece},
        "slice_metrics": {"long_gap_1d": long_1d, "long_gap_7d": long_7d},
        "psychometric": {
            "tilde_mu_vs_b_irt_warm_spearman": {"rho": 0.92},
            "rho_content_seen_mean": rho_content,
            "material_sign_contradiction_seen_rate": 0.01,
            "material_sign_contradiction_rare_rate": 0.0,
            "c_guess_audit": {"std": cg_std},
        },
        "monotonicity": {
            "dphat_dmu_gt_0_violation_rate_pct": 0.0,
            "dtheta_dmu_abs_max": 0.0,
            "decision_faithfulness_pct": 100.0,
        },
        "c10_decay_shares": {"time_share_pct": time_share},
    }


def test_phase2a_gate_selection_locked_loader_and_phase3_specs(tmp_path):
    """Verify evaluate_phase2a_gates, load_locked_candidate_config, and build_phase3_specs."""
    fake_records = {
        "exp2_1_3pl_lc0": _make_fake_phase2a_record(auc=0.7892, ece=0.0108, cg_std=0.045),
        "exp2_1_3pl_lc001": _make_fake_phase2a_record(auc=0.7870, ece=0.0130, cg_std=0.040),  # fails AUC/ECE
        "exp2_2_c10_kc_step": _make_fake_phase2a_record(auc=0.7890, ece=0.0115, time_share=32.0),
        "exp2_2_c10_kc_step_split_batch": _make_fake_phase2a_record(auc=0.7860, ece=0.0130, time_share=20.0),  # fails
        "exp2_3a_anneal_min001_eps0015": _make_fake_phase2a_record(auc=0.7885, ece=0.0114, rho_content=0.96),
        "exp2_3b_random_prefix": _make_fake_phase2a_record(auc=0.7895, ece=0.0116, long_1d=0.7745, long_7d=0.7660),
    }

    manifest = evaluate_phase2a_gates(fake_records)
    assert manifest["gate_details"]["exp2_1_3pl_lc0"]["passed_all_gates"] is True
    assert manifest["gate_details"]["exp2_1_3pl_lc001"]["passed_all_gates"] is False
    assert manifest["gate_details"]["exp2_2_c10_kc_step"]["passed_all_gates"] is True
    assert manifest["gate_details"]["exp2_2_c10_kc_step_split_batch"]["passed_all_gates"] is False
    assert manifest["gate_details"]["exp2_3a_anneal_min001_eps0015"]["passed_all_gates"] is True
    assert manifest["gate_details"]["exp2_3b_random_prefix"]["passed_all_gates"] is True

    rec_cfg = manifest["recommended_config"]
    assert rec_cfg["use_3pl_guessing"] is True
    assert rec_cfg["lambda_c"] == pytest.approx(0.0)
    assert rec_cfg["kc_aware_decay"] is True
    assert rec_cfg["split_batch_signal"] is False
    assert rec_cfg["beta_d_stage1_min"] == pytest.approx(0.01)
    assert rec_cfg["random_prefix_prob"] == pytest.approx(0.40)

    # Test load_locked_candidate_config with locked JSON and manifest fallback
    manifest_p = tmp_path / "phase2_candidate_manifest.json"
    manifest_p.write_text(json.dumps(manifest), encoding="utf-8")
    loaded_from_manifest = load_locked_candidate_config(None, manifest_path=str(manifest_p))
    assert loaded_from_manifest["use_3pl_guessing"] is True

    locked_p = tmp_path / "v3_2_plus_locked_config.json"
    locked_p.write_text(json.dumps({"recommended_config": rec_cfg}), encoding="utf-8")
    loaded_locked = load_locked_candidate_config(str(locked_p), manifest_path=str(manifest_p))
    assert loaded_locked["kc_aware_decay"] is True

    # Phase 3 dynamically generates exp3_1 + leave-one-out ablations for active components
    specs = build_phase3_specs(loaded_locked)
    exp_ids = [s.exp_id for s in specs]
    assert exp_ids[0] == "exp3_1_v3_2_plus"
    assert len(exp_ids) == 4  # exp3_1 + capped at 3 leave-one-out ablations
    assert any(eid.startswith("exp3_2_") for eid in exp_ids[1:])
