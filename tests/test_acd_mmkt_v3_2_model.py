"""
Unit & Integration Tests for ACD-MMKTv3.2 Architecture, Two-Stage Loss,
Two-Stage Trainer, Content-Head Freezing & Detachment, Monotonicity Audit,
Explainability (rho_content), and Visual-Drop Stress Test.

Verifies:
1. Tensor shapes & clean parameter audit across pairwise_gcn (default 1-layer),
   zero_layer_semantic, and lite (no Stream-1 attn, exact -66,304 params at d=128).
2. Strict causality at step t=5 under perturbations of r_seq[:, 5:] and post_diag_vec[:, 5:].
3. Exact analytical zero leakage |d(theta_{u,t})/d(tilde_mu_{q,t})| == 0 and d(p_hat_t)/d(tilde_mu_{q,t}) < 0,
   plus direct verification of run_c12_monotonicity_audit() in BOTH Stage 1 and Stage 2.
4. Two-Stage Content-Preserving Residual Gating & Gradient Isolation:
   - Stage 1: epsilon_q == 0.0, item_diff_residual.grad is None, content difficulty heads receive grads.
   - Stage 2: all 6 content difficulty head matrices have requires_grad=False and stay bit-identical
     after an optimizer step; detached inputs ensure delta_mu_stem/delta_mu_sol have requires_grad=False;
     item_diff_residual receives grads on seen items and 0.0 value + 0.0 grad on unseen items.
5. ACDMMKTv3_2Loss: L_D^(CTT-IW) interaction-weighted gradient scaling in Stage 1 (no b_q_irt),
   Stage 2 disables CTT loss (loss_diff == 0.0), and L_eps regularizes full Q_train seen items.
6. 4-Tier extract_evidence() and ACDv3ExplainabilityEngine Markdown rendering with rho_content.
7. End-to-end 2-stage ACDMMKTv3_2Trainer smoke test (1 epoch S1 + 1 epoch S2, persistent stage/mask
   checkpoint reload, cache vs non-cache equivalence, and 100% visual-drop stress test).
"""

import os
import sys
import tempfile
import pytest
import torch
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.evaluation.acd_v3_explainability import ACDv3ExplainabilityEngine
from src.evaluation.local_validation_suite import run_c12_monotonicity_audit
from src.models.mmkt.acd_mmkt_v3_2 import ACDMMKTv3_2
from src.training.acd_v3_2_trainer import ACDMMKTv3_2Trainer
from src.training.losses import ACDMMKTv3_2Loss
from scripts.run_colab_fold0_acd_mmkt_v3_2 import _run_stress_test_drop100


def _make_synthetic_bank(num_q: int = 32, num_kcs: int = 12, d_raw: int = 768) -> dict:
    torch.manual_seed(42)
    leaf_kcs = torch.randint(0, num_kcs, (num_q, 6))
    kc_mask = torch.zeros((num_q, 6), dtype=torch.bool)
    kc_mask[:, 0] = True
    kc_mask[: num_q // 2, 1] = True

    mod_masks = torch.ones((num_q, 3), dtype=torch.float32)
    mod_masks[::2, 0] = 0.0  # half have stem image

    m_patch = torch.zeros((num_q, 49), dtype=torch.float32)
    m_patch[:, 40:] = -1e9

    return {
        "acd_E_txt_q": torch.randn((num_q, 16, d_raw)).half(),
        "acd_mask_txt_q": torch.ones((num_q, 16), dtype=torch.bool),
        "acd_E_img_q": torch.randn((num_q, 49, d_raw)).half(),
        "acd_E_txt_s": torch.randn((num_q, 20, d_raw)).half(),
        "acd_mask_txt_s": torch.ones((num_q, 20), dtype=torch.bool),
        "acd_E_img_s": torch.randn((num_q, 49, d_raw)).half(),
        "acd_kc_init_emb": torch.randn((num_kcs, d_raw)),
        "modality_masks": mod_masks,
        "question_leaf_kcs": leaf_kcs,
        "question_kc_mask": kc_mask,
        "question_static_ctx": torch.rand((num_q, 15)),
        "M_patch_q": m_patch,
        "mu_concept_folds": torch.zeros((5, num_q)),
        "d_post_diag": 8,
    }


def _make_synthetic_batch(B: int = 4, L: int = 12, num_q: int = 32, bank: dict = None) -> dict:
    torch.manual_seed(7)
    q_seq = torch.randint(0, num_q, (B, L))
    r_seq = torch.randint(0, 2, (B, L))
    seq_mask = torch.ones((B, L), dtype=torch.bool)
    loss_mask = torch.ones((B, L), dtype=torch.bool)
    loss_mask[:, 0] = False
    mod_masks = bank["modality_masks"][q_seq].clone() if bank is not None else torch.ones((B, L, 3))
    return {
        "q_seq": q_seq,
        "r_seq": r_seq,
        "seq_mask": seq_mask,
        "loss_mask": loss_mask,
        "eval_mask": loss_mask.clone(),
        "norm_delta_t_lag": torch.rand((B, L)) * 0.5,
        "norm_delta_t_kc": torch.rand((B, L)) * 0.5,
        "kc_first_flag": (torch.rand((B, L)) < 0.2).float(),
        "batch_flag": (torch.rand((B, L)) < 0.5).float(),
        "post_diag_vec": torch.randn((B, L, 8)),
        "modality_masks": mod_masks,
    }


class _SyntheticSeqDataset(Dataset):
    def __init__(self, batch: dict):
        self.batch = batch
        self.n = batch["q_seq"].size(0)

    def __len__(self):
        return self.n

    def __getitem__(self, idx: int):
        return {k: v[idx] for k, v in self.batch.items()}


@pytest.mark.parametrize("variant_kwargs", [
    {"concept_mode": "pairwise_gcn", "gcn_layers": 1, "use_exercise_attn": True},
    {"concept_mode": "zero_layer_semantic", "use_exercise_attn": True},
    {"concept_mode": "pairwise_gcn", "gcn_layers": 1, "use_exercise_attn": False},
])
def test_shapes_clean_params_and_strict_causality(variant_kwargs):
    bank = _make_synthetic_bank()
    batch = _make_synthetic_batch(bank=bank)
    model = ACDMMKTv3_2(
        static_item_bank=bank,
        d_model=128,
        num_heads=4,
        max_seq_len=12,
        post_diag_mode="diagnostic",
        **variant_kwargs,
    )

    param_names = [n for n, _ in model.named_parameters()]
    assert not any("hgnn_weights" in n for n in param_names)
    assert not any("sub3.omega_decay" in n for n in param_names)
    assert model.training_stage == 1

    model.train()
    out = model(batch)
    B, L = batch["q_seq"].shape
    assert out["logits"].shape == (B, L)
    assert out["probs"].shape == (B, L)
    assert out["theta"].shape == (B, L)
    assert out["a_disc"].shape == (B, L)
    assert out["tilde_mu"].shape == (B, L)
    assert out["clean_tilde_mu"].shape == (B, L)
    assert out["epsilon_q"].shape == (B, L)
    assert out["alpha_ret"].shape == (B, L, L)
    assert out["training_stage"] == 1
    assert torch.all(out["epsilon_q"] == 0.0)

    loss_fn = ACDMMKTv3_2Loss(beta_d_stage1=0.10, lambda_sparse=0.005, lambda_epsilon=0.05)
    n_q_all = torch.full((32,), 25)
    d_q_all = torch.full((32,), 0.35)
    loss, metrics = loss_fn(out, batch["r_seq"], batch["loss_mask"], n_q_all=n_q_all, d_q_all=d_q_all, q_seq=batch["q_seq"])
    assert torch.isfinite(loss)
    assert set(metrics.keys()) == {"loss_total", "loss_bce", "loss_diff", "loss_sparse", "loss_eps"}
    assert metrics["loss_eps"] == 0.0
    loss.backward()

    # Strict causality at step t = 5 when perturbing future responses and post_diag_vec at t' >= 5
    model.eval()
    with torch.no_grad():
        p_orig = model(batch, use_cache=False)["probs"][:, 5].clone()
        batch_pert = {k: v.clone() if isinstance(v, torch.Tensor) else v for k, v in batch.items()}
        batch_pert["r_seq"][:, 5:] = 1 - batch_pert["r_seq"][:, 5:]
        batch_pert["post_diag_vec"][:, 5:] = batch_pert["post_diag_vec"][:, 5:] + 5.0
        p_pert = model(batch_pert, use_cache=False)["probs"][:, 5]
        assert torch.allclose(p_orig, p_pert, atol=1e-6)


def test_lite_variant_saves_exact_66304_params():
    bank = _make_synthetic_bank()
    m_std = ACDMMKTv3_2(static_item_bank=bank, d_model=128, num_heads=4, use_exercise_attn=True)
    m_lite = ACDMMKTv3_2(static_item_bank=bank, d_model=128, num_heads=4, use_exercise_attn=False)
    n_std = sum(p.numel() for p in m_std.parameters())
    n_lite = sum(p.numel() for p in m_lite.parameters())
    assert n_std - n_lite == 66304


@pytest.mark.parametrize("stage", [1, 2])
def test_exact_zero_total_derivative_and_c12_audit_both_stages(stage):
    bank = _make_synthetic_bank()
    batch = _make_synthetic_batch(B=4, L=12, bank=bank)
    model = ACDMMKTv3_2(static_item_bank=bank, d_model=32, num_heads=4, max_seq_len=12, post_diag_mode="diagnostic")
    model.set_training_stage(stage, reset_residual=False)
    if stage == 2:
        with torch.no_grad():
            model.sub2.item_diff_residual.weight.fill_(0.25)
    model.eval()

    # 1. Direct autograd verification on model.sub3 + model.sub4
    model.precompute_item_bank_cache()
    cache = model.cached_item_properties
    q_seq = batch["q_seq"]
    c_C = cache["c_C"][q_seq].detach()
    d_q = cache["d_q"][q_seq].detach()
    v_s = cache["v_stem"][q_seq].detach()
    v_l = cache["v_sol"][q_seq].detach()
    tmu = cache["tilde_mu"][q_seq].detach().requires_grad_(True)
    mu_q = torch.sigmoid(tmu)
    x_seq = c_C + mu_q.unsqueeze(-1) * d_q
    x_query = c_C + d_q
    h_seq, tilde_x, _ = model.sub3(
        x_seq=x_seq,
        c_C_seq=c_C,
        mu_q_seq=mu_q,
        d_q_seq=d_q,
        r_seq=batch["r_seq"],
        delta_t_lag=batch["norm_delta_t_lag"],
        delta_t_kc=batch["norm_delta_t_kc"],
        v_post_diag=batch["post_diag_vec"],
        x_query_seq=x_query,
        kc_first_flag=batch["kc_first_flag"],
        batch_flag=batch["batch_flag"],
    )
    _, probs, theta, _ = model.sub4(h_seq, c_C, d_q, v_s, v_l, tmu, tilde_x)

    t_check = 6
    g_theta = torch.autograd.grad(theta[:, t_check].sum(), tmu, retain_graph=True)[0][:, t_check]
    g_probs = torch.autograd.grad(probs[:, t_check].sum(), tmu)[0][:, t_check]
    assert torch.allclose(g_theta, torch.zeros_like(g_theta), atol=1e-7)
    assert (g_probs < 0).all()

    # 2. Direct test of run_c12_monotonicity_audit()
    ctx = {
        "strided_seq": {
            "q_seq": batch["q_seq"],
            "r_seq": batch["r_seq"],
            "norm_delta_t_lag": batch["norm_delta_t_lag"],
            "norm_delta_t_kc": batch["norm_delta_t_kc"],
            "kc_first_flag": batch["kc_first_flag"],
            "batch_flag": batch["batch_flag"],
            "post_diag_vec": batch["post_diag_vec"],
        },
        "eval_mask": batch["eval_mask"],
    }
    audit = run_c12_monotonicity_audit(
        dataset_key="eedi",
        model=model,
        ctx=ctx,
        mu_concept_prior=torch.zeros(32),
        device=torch.device("cpu"),
    )
    assert audit["decision_faithfulness_pct"] == 100.0
    assert audit["max_additive_reconstruction_err"] < 1e-5
    assert audit["dtheta_dmu_abs_max"] < 1e-6
    assert audit["dphat_dmu_gt_0_violation_rate_pct"] == 0.0
    assert all(v == 0.0 for v in audit["counterfactual_violation_rates_pct"].values())


def test_two_stage_gating_freezing_and_gradient_isolation():
    bank = _make_synthetic_bank()
    model = ACDMMKTv3_2(static_item_bank=bank, d_model=32, num_heads=4, max_seq_len=12, p_drop=0.0)

    n_q = torch.full((32,), 20, dtype=torch.int64)
    unseen_qs = [0, 1, 2]
    n_q[unseen_qs] = 0
    model.set_seen_item_mask(n_q)

    batch = _make_synthetic_batch(B=4, L=12, bank=bank)
    batch["q_seq"][:, 1] = 0  # unseen item
    batch["q_seq"][:, 2] = 5  # seen item

    # Stage 1 checks: epsilon_q locked at 0, content difficulty heads trainable
    model.set_training_stage(1, reset_residual=True)
    assert model.sub2.item_diff_residual.weight.requires_grad is False
    assert all(p.requires_grad for p in model.sub2.content_difficulty_parameters())

    model.train()
    out_s1 = model(batch)
    assert torch.all(out_s1["epsilon_q"] == 0.0)
    loss_fn = ACDMMKTv3_2Loss(beta_d_stage1=0.10, lambda_sparse=0.005, lambda_epsilon=0.05)
    d_q_all = torch.full((32,), 0.40)
    loss_s1, m_s1 = loss_fn(out_s1, batch["r_seq"], batch["loss_mask"], n_q_all=n_q, d_q_all=d_q_all, q_seq=batch["q_seq"])
    loss_s1.backward()
    assert model.sub2.item_diff_residual.weight.grad is None
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.sub2.content_difficulty_parameters())
    assert m_s1["loss_diff"] >= 0.0 and m_s1["loss_eps"] == 0.0

    # Stage 2 checks: 6 content difficulty matrices frozen + inputs detached; epsilon_q active on seen items
    model.zero_grad(set_to_none=True)
    model.set_training_stage(2, freeze_sub1=False, reset_residual=True)
    frozen_before = [p.detach().clone() for p in model.sub2.content_difficulty_parameters()]
    assert all(not p.requires_grad for p in model.sub2.content_difficulty_parameters())
    assert model.sub2.item_diff_residual.weight.requires_grad is True

    opt_s2 = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=2e-4)
    out_s2 = model(batch)
    # Input detachment ensures delta_mu_stem and delta_mu_sol carry no grad back to Subsystem 1
    assert out_s2["clean_item_props"]["delta_mu_stem"].requires_grad is False
    assert out_s2["clean_item_props"]["delta_mu_sol"].requires_grad is False

    loss_s2, m_s2 = loss_fn(out_s2, batch["r_seq"], batch["loss_mask"], n_q_all=n_q, d_q_all=d_q_all, q_seq=batch["q_seq"])
    assert m_s2["loss_diff"] == 0.0  # beta_D^(2) == 0
    loss_s2.backward()
    grad_w = model.sub2.item_diff_residual.weight.grad.squeeze(-1)
    assert torch.all(grad_w[unseen_qs] == 0.0)
    assert grad_w[5].abs().item() > 0.0

    opt_s2.step()
    for p_before, p_after in zip(frozen_before, model.sub2.content_difficulty_parameters()):
        assert torch.equal(p_before, p_after)
    with torch.no_grad():
        eps_unseen_vals = model(batch)["epsilon_q"][batch["q_seq"] <= 2]
        assert torch.all(eps_unseen_vals == 0.0)


def test_ctt_iw_frequency_scaling_and_stage2_full_qtrain_eps_penalty():
    # 1. Stage-1 L_D^(CTT-IW) gradient scales linearly with interaction count in loss_mask (no b_q_irt)
    loss_fn = ACDMMKTv3_2Loss(beta_d_stage1=1.0, lambda_sparse=0.0, lambda_epsilon=0.05, kappa=10.0)
    q_seq = torch.tensor([[0, 3, 3, 3, 4]])
    targets = torch.tensor([[1, 1, 0, 1, 0]])
    loss_mask = torch.tensor([[False, True, True, True, True]])
    n_q_all = torch.full((10,), 20)
    d_q_all = torch.full((10,), 0.25)

    tilde_mu_item = torch.tensor([0.0, 0.0, 0.0, 1.0, 1.0], requires_grad=True)
    clean_tilde_mu = tilde_mu_item[q_seq]
    logits = torch.zeros_like(clean_tilde_mu)
    out_s1 = {"logits": logits, "tilde_mu": clean_tilde_mu, "clean_tilde_mu": clean_tilde_mu, "training_stage": 1}
    loss_1, _ = loss_fn(out_s1, targets, loss_mask, n_q_all=n_q_all, d_q_all=d_q_all, q_seq=q_seq)
    loss_1.backward()
    g = tilde_mu_item.grad
    assert torch.isclose(g[3], 3.0 * g[4], atol=1e-6)

    # Guard check: Stage 1 with beta_d_stage1 > 0 and d_q_all=None must raise ValueError
    with pytest.raises(ValueError):
        loss_fn(out_s1, targets, loss_mask, n_q_all=n_q_all, d_q_all=None, q_seq=q_seq)

    # 2. Stage-2 L_eps penalizes full Q_train uniformly and keeps loss_diff == 0.0
    eps_all = torch.full((10,), 0.5, requires_grad=True)
    seen_mask = torch.ones(10, dtype=torch.bool)
    seen_mask[0] = False
    out_s2 = {
        "logits": torch.zeros((1, 5), requires_grad=True),
        "tilde_mu": torch.zeros((1, 5)),
        "clean_tilde_mu": torch.zeros((1, 5)),
        "training_stage": 2,
        "all_seen_epsilon_q": eps_all[seen_mask],
    }
    loss_2, m_2 = loss_fn(out_s2, targets, loss_mask, n_q_all=n_q_all, d_q_all=d_q_all, q_seq=q_seq)
    assert m_2["loss_diff"] == 0.0
    assert pytest.approx(m_2["loss_eps"], rel=1e-5) == 0.25
    loss_2.backward()
    assert eps_all.grad[0].item() == 0.0
    # Rare seen items not present in q_seq (e.g., item 9) still receive exact L2 shrinkage gradient
    assert eps_all.grad[9].item() > 0.0


def test_extract_evidence_rho_content_and_explainability_markdown():
    bank = _make_synthetic_bank()
    batch = _make_synthetic_batch(B=2, L=10, bank=bank)
    model = ACDMMKTv3_2(static_item_bank=bank, d_model=32, num_heads=4, max_seq_len=10, p_drop=0.0)

    # Stage 1: epsilon_q == 0 -> rho_content ~ 1.0
    model.set_training_stage(1, reset_residual=True)
    model.eval()
    ev1 = model.extract_evidence(batch, sample_idx=0, target_step=6)
    assert ev1["tier2_difficulty"]["epsilon_q"] == 0.0
    assert ev1["tier2_difficulty"]["rho_content"] >= 0.99

    # Stage 2: non-zero epsilon_q -> exact rho_content formula + Markdown rendering
    model.set_training_stage(2, reset_residual=False)
    with torch.no_grad():
        model.sub2.item_diff_residual.weight.fill_(0.20)
    ev2 = model.extract_evidence(batch, sample_idx=0, target_step=6)
    t1 = ev2["tier1_psychometrics"]
    t2 = ev2["tier2_difficulty"]
    assert t1["prediction_faithful"] is True
    assert abs(t2["tilde_mu_reconstructed"] - t1["tilde_mu"]) < 1e-5
    expected_rho = (abs(t2["delta_mu_stem"]) + abs(t2["delta_mu_sol"])) / (
        abs(t2["delta_mu_stem"]) + abs(t2["delta_mu_sol"]) + abs(t2["epsilon_q"]) + 1e-8
    )
    assert abs(t2["rho_content"] - expected_rho) < 1e-6

    engine = ACDv3ExplainabilityEngine(model=model, aux_metadata_path=None, device=torch.device("cpu"))
    exp = engine.explain_interaction(batch, sample_idx=0, target_step=6)
    md = engine.format_markdown_report(exp)
    assert "ACD-MMKTv3.2" in md
    assert "LLTM-R" in md
    assert "rho_{\\text{content}" in md


def test_two_stage_trainer_smoke_cache_equivalence_and_visual_stress_test():
    bank = _make_synthetic_bank()
    batch = _make_synthetic_batch(B=8, L=12, bank=bank)
    ds = _SyntheticSeqDataset(batch)
    loader = DataLoader(ds, batch_size=4, shuffle=False)

    model = ACDMMKTv3_2(static_item_bank=bank, d_model=32, num_heads=4, max_seq_len=12, post_diag_mode="none")
    n_q = torch.full((32,), 20, dtype=torch.int64)
    n_q[0] = 0
    d_q = torch.full((32,), 0.35)

    with tempfile.TemporaryDirectory() as tmpdir:
        trainer = ACDMMKTv3_2Trainer(
            model=model,
            train_loader=loader,
            val_loader=loader,
            d_q=d_q,
            test_loader=loader,
            n_q=n_q,
            mu_concept_prior=torch.zeros(32),
            device="cpu",
            precision="fp32",
            save_dir=tmpdir,
            stage1_patience=5,
            stage2_patience=5,
        )
        res = trainer.train(stage1_epochs=1, stage2_epochs=1)
        assert os.path.exists(os.path.join(tmpdir, "best_stage1_model.pt"))
        assert os.path.exists(os.path.join(tmpdir, "best_stage2_model.pt"))
        assert os.path.exists(os.path.join(tmpdir, "best_model.pt"))
        assert 0.0 <= res["stage1"]["best_val_auc"] <= 1.0
        assert 0.0 <= res["stage2"]["best_val_auc"] <= 1.0

        # Strict checkpoint reload automatically restores training_stage == 2 & seen_item_mask
        ckpt = torch.load(os.path.join(tmpdir, "best_model.pt"), map_location="cpu", weights_only=False)
        assert ckpt["model_version"] == "acd_mmkt_v3_2"
        assert ckpt["training_stage"] == 2

        m2 = ACDMMKTv3_2(static_item_bank=bank, d_model=32, num_heads=4, max_seq_len=12, post_diag_mode="none")
        assert m2.training_stage == 1
        m2.load_state_dict(ckpt["model_state_dict"], strict=True)
        assert m2.training_stage == 2
        assert bool(m2.seen_item_mask[0].item()) is False

        m2.eval()
        m2.precompute_item_bank_cache(torch.zeros(32))
        with torch.no_grad():
            p_cached = m2(batch, mu_concept_prior=torch.zeros(32), use_cache=True)["probs"]
            p_nocache = m2(batch, mu_concept_prior=torch.zeros(32), use_cache=False)["probs"]
            assert torch.allclose(p_cached, p_nocache, atol=1e-5)

            # Fixed 100% visual-drop stress test genuinely alters visual items
            em = batch["eval_mask"].bool()
            q_flat = batch["q_seq"][em].numpy()
            vis_flat = (bank["modality_masks"][q_flat, 0] > 0.5).numpy()
            ctx = {"strata": {"q_stem_image": vis_flat}}
            stress = _run_stress_test_drop100(m2, loader, torch.zeros(32), ctx, torch.device("cpu"))
            assert 0.0 <= stress["overall_auc"] <= 1.0

            batch_drop = {k: (v.clone() if isinstance(v, torch.Tensor) else v) for k, v in batch.items()}
            batch_drop["modality_masks"][..., 0] = 0.0
            p_dropped = m2(batch_drop, mu_concept_prior=torch.zeros(32), use_cache=False)["probs"]
            has_vis_pos = (bank["modality_masks"][batch["q_seq"], 0] > 0.5) & em
            assert not torch.allclose(p_nocache[has_vis_pos], p_dropped[has_vis_pos], atol=1e-6)
