"""
Unit & Integration Tests for ACD-MMKTv3.1 Architecture, Loss, Trainer,
Monotonicity Audit Fix, Explainability, and Visual-Drop Stress Test.

Verifies:
1. Tensor shapes & clean parameter audit across standard (0-layer semantic),
   pairwise_gcn (1-layer co-occurrence GCN), and lite (no Stream-1 attn, exact -66,304 params at d=128).
2. Strict causality at step t=5 under perturbations of r_seq[:, 5:] and post_diag_vec[:, 5:].
3. Exact analytical zero leakage |d(theta_{u,t})/d(tilde_mu_{q,t})| == 0 and d(p_hat_t)/d(tilde_mu_{q,t}) < 0,
   plus direct verification of patched run_c12_monotonicity_audit().
4. Unseen item LLTM-R residual enforcement (epsilon_q == 0.0 and zero gradient when seen_item_mask[q] == False).
5. ACDMMKTv3_1Loss: L_D^(IRT-IW) interaction-weighted gradient scaling, L_eps penalty, and missing b_q_irt guard.
6. 4-Tier extract_evidence() and ACDv3ExplainabilityEngine Markdown rendering with epsilon_q.
7. End-to-end 1-epoch ACDMMKTv3_1Trainer smoke test (cache vs non-cache equivalence, strict checkpoint reload,
   and 100% visual-drop stress test modifying visual item predictions).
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
from src.models.mmkt.acd_mmkt_v3_1 import ACDMMKTv3_1
from src.training.acd_v3_1_trainer import ACDMMKTv3_1Trainer
from src.training.losses import ACDMMKTv3_1Loss
from scripts.run_colab_fold0_acd_mmkt_v3_1 import _run_stress_test_drop100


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
    {"concept_mode": "zero_layer_semantic", "use_exercise_attn": True},
    {"concept_mode": "pairwise_gcn", "gcn_layers": 1, "use_exercise_attn": True},
    {"concept_mode": "zero_layer_semantic", "use_exercise_attn": False},
])
def test_shapes_clean_params_and_strict_causality(variant_kwargs):
    bank = _make_synthetic_bank()
    batch = _make_synthetic_batch(bank=bank)
    model = ACDMMKTv3_1(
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

    loss_fn = ACDMMKTv3_1Loss(beta_d=0.20, lambda_sparse=0.01, lambda_epsilon=0.01)
    n_q_all = torch.full((32,), 25)
    b_q_irt = torch.zeros(32)
    loss, metrics = loss_fn(out, batch["r_seq"], batch["loss_mask"], n_q_all=n_q_all, b_q_irt=b_q_irt, q_seq=batch["q_seq"])
    assert torch.isfinite(loss)
    assert set(metrics.keys()) == {"loss_total", "loss_bce", "loss_diff", "loss_sparse", "loss_eps"}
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
    m_std = ACDMMKTv3_1(static_item_bank=bank, d_model=128, num_heads=4, use_exercise_attn=True)
    m_lite = ACDMMKTv3_1(static_item_bank=bank, d_model=128, num_heads=4, use_exercise_attn=False)
    n_std = sum(p.numel() for p in m_std.parameters() if p.requires_grad)
    n_lite = sum(p.numel() for p in m_lite.parameters() if p.requires_grad)
    assert n_std - n_lite == 66304


def test_exact_zero_total_derivative_and_patched_c12_audit():
    bank = _make_synthetic_bank()
    batch = _make_synthetic_batch(B=4, L=12, bank=bank)
    model = ACDMMKTv3_1(static_item_bank=bank, d_model=32, num_heads=4, max_seq_len=12, post_diag_mode="diagnostic")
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

    # 2. Direct test of patched run_c12_monotonicity_audit() including epsilon_q in recon
    with torch.no_grad():
        model.sub2.item_diff_residual.weight.fill_(0.25)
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


def test_unseen_item_residual_zeroing_and_loss_properties():
    bank = _make_synthetic_bank()
    model = ACDMMKTv3_1(static_item_bank=bank, d_model=32, num_heads=4, max_seq_len=12)
    with torch.no_grad():
        model.sub2.item_diff_residual.weight.fill_(0.5)

    n_q = torch.full((32,), 20, dtype=torch.int64)
    unseen_qs = [0, 1, 2]
    n_q[unseen_qs] = 0
    model.set_seen_item_mask(n_q)

    batch = _make_synthetic_batch(B=4, L=12, bank=bank)
    batch["q_seq"][:, 1] = 0  # force unseen item in sequence
    model.train()
    out = model(batch)

    unseen_mask_seq = batch["q_seq"] <= 2
    assert torch.all(out["epsilon_q"][unseen_mask_seq] == 0.0)

    loss_fn = ACDMMKTv3_1Loss(beta_d=0.20, lambda_sparse=0.01, lambda_epsilon=0.05)
    loss, _ = loss_fn(out, batch["r_seq"], batch["loss_mask"], n_q_all=n_q, b_q_irt=torch.zeros(32), q_seq=batch["q_seq"])
    loss.backward()
    grad_w = model.sub2.item_diff_residual.weight.grad.squeeze(-1)
    assert torch.all(grad_w[unseen_qs] == 0.0)

    # Guard check: beta_d > 0 without b_q_irt must raise ValueError
    with pytest.raises(ValueError):
        loss_fn(out, batch["r_seq"], batch["loss_mask"], n_q_all=n_q, b_q_irt=None, q_seq=batch["q_seq"])


def test_irt_iw_gradient_scales_with_interaction_frequency():
    loss_fn = ACDMMKTv3_1Loss(beta_d=1.0, lambda_sparse=0.0, lambda_epsilon=0.0, kappa=10.0)
    # Item 3 appears 3 times in loss_mask; Item 4 appears 1 time; both have same N_q = 20
    q_seq = torch.tensor([[0, 3, 3, 3, 4]])
    targets = torch.tensor([[1, 1, 0, 1, 0]])
    loss_mask = torch.tensor([[False, True, True, True, True]])
    n_q_all = torch.full((10,), 20)
    b_q_irt = torch.zeros(10)

    tilde_mu_item = torch.tensor([0.0, 0.0, 0.0, 1.0, 1.0], requires_grad=True)
    clean_tilde_mu = tilde_mu_item[q_seq]
    logits = torch.zeros_like(clean_tilde_mu)
    out = {"logits": logits, "tilde_mu": clean_tilde_mu, "clean_tilde_mu": clean_tilde_mu}
    loss, _ = loss_fn(out, targets, loss_mask, n_q_all=n_q_all, b_q_irt=b_q_irt, q_seq=q_seq)
    loss.backward()
    g = tilde_mu_item.grad
    assert torch.isclose(g[3], 3.0 * g[4], atol=1e-6)


def test_extract_evidence_and_explainability_markdown():
    bank = _make_synthetic_bank()
    batch = _make_synthetic_batch(B=2, L=10, bank=bank)
    model = ACDMMKTv3_1(static_item_bank=bank, d_model=32, num_heads=4, max_seq_len=10, p_drop=0.0)
    with torch.no_grad():
        model.sub2.item_diff_residual.weight.fill_(0.15)
    model.eval()

    ev = model.extract_evidence(batch, sample_idx=0, target_step=6)
    t1 = ev["tier1_psychometrics"]
    t2 = ev["tier2_difficulty"]
    assert t1["prediction_faithful"] is True
    assert "epsilon_q" in t2
    assert abs(t2["tilde_mu_reconstructed"] - t1["tilde_mu"]) < 1e-5

    engine = ACDv3ExplainabilityEngine(model=model, aux_metadata_path=None, device=torch.device("cpu"))
    exp = engine.explain_interaction(batch, sample_idx=0, target_step=6)
    md = engine.format_markdown_report(exp)
    assert "LLTM-R" in md
    assert "epsilon" in md.lower()


def test_trainer_smoke_cache_equivalence_and_visual_stress_test():
    bank = _make_synthetic_bank()
    batch = _make_synthetic_batch(B=8, L=12, bank=bank)
    ds = _SyntheticSeqDataset(batch)
    loader = DataLoader(ds, batch_size=4, shuffle=False)

    model = ACDMMKTv3_1(static_item_bank=bank, d_model=32, num_heads=4, max_seq_len=12, post_diag_mode="diagnostic")
    n_q = torch.full((32,), 20, dtype=torch.int64)
    n_q[0] = 0
    b_q_irt = torch.randn(32) * 0.3

    with tempfile.TemporaryDirectory() as tmpdir:
        trainer = ACDMMKTv3_1Trainer(
            model=model,
            train_loader=loader,
            val_loader=loader,
            b_q_irt=b_q_irt,
            test_loader=loader,
            n_q=n_q,
            mu_concept_prior=torch.zeros(32),
            device="cpu",
            precision="fp32",
            save_dir=tmpdir,
            patience=5,
        )
        res = trainer.train(num_epochs=1)
        assert os.path.exists(os.path.join(tmpdir, "best_model.pt"))
        assert 0.0 <= res["best_val_auc"] <= 1.0

        # Strict checkpoint reload & cache vs non-cache equivalence
        ckpt = torch.load(os.path.join(tmpdir, "best_model.pt"), map_location="cpu", weights_only=False)
        assert ckpt["model_version"] == "acd_mmkt_v3_1"
        m2 = ACDMMKTv3_1(static_item_bank=bank, d_model=32, num_heads=4, max_seq_len=12, post_diag_mode="diagnostic")
        m2.set_seen_item_mask(n_q)
        m2.load_state_dict(ckpt["model_state_dict"], strict=True)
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
