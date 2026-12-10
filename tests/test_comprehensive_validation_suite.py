"""
Unit Tests for Comprehensive ACD-MMKTv3 Validation Suite, Repairs & SOTA Baselines.

Verifies:
1. 100% state_dict backward compatibility with existing trained Fold-0 checkpoints.
2. Zero NaN forward+backward and strict causality across all C2-C13 ablation variants.
3. Exact analytical zero leakage (|d(theta)/d(tilde_mu)| == 0 and 0.0% monotonicity violation)
   when query_decoupled=True (Bottleneck 2 Repair).
4. Pairwise real-time Ebbinghaus decay (Bottleneck 3 Repair) and interaction-weighted loss (Bottleneck 1 Repair).
5. All 6 competitive SOTA KT baselines pass forward+backward and strict causal masking checks.
"""

import os
import sys
import pytest
import torch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.models.mmkt.acd_mmkt_v3 import ACDMMKTv3
from src.models.baselines.sota_kt_models import build_sota_baseline
from src.training.losses import ACDMMKTv3Loss


def _make_synthetic_bank(num_q: int = 32, num_kcs: int = 12, d_raw: int = 768) -> dict:
    torch.manual_seed(42)
    leaf_kcs = torch.randint(0, num_kcs, (num_q, 6))
    kc_mask = torch.zeros((num_q, 6), dtype=torch.bool)
    kc_mask[:, 0] = True
    kc_mask[: num_q // 2, 1] = True

    H = torch.zeros((num_kcs, num_q), dtype=torch.float32)
    for q in range(num_q):
        H[leaf_kcs[q][kc_mask[q]], q] = 1.0
    dv = H.sum(dim=1).clamp(min=1.0).pow(-0.5).unsqueeze(1)
    de = H.sum(dim=0).clamp(min=1.0).unsqueeze(0)
    G = dv * (H / de) @ H.t() * dv.t()
    G = 0.5 * (G + G.t())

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
        "mg_v_txt_q": torch.randn((num_q, d_raw)).half(),
        "mg_v_txt_s": torch.randn((num_q, d_raw)).half(),
        "mg_v_img_q": torch.randn((num_q, d_raw)).half(),
        "acd_kc_init_emb": torch.randn((num_kcs, d_raw)),
        "acd_hypergraph_G": G,
        "modality_masks": mod_masks,
        "question_leaf_kcs": leaf_kcs,
        "question_kc_mask": kc_mask,
        "question_static_ctx": torch.rand((num_q, 15)),
        "M_patch_q": m_patch,
        "mu_concept_folds": torch.zeros((5, num_q)),
        "d_post_diag": 8,
    }


def _make_synthetic_batch(B: int = 4, L: int = 12, num_q: int = 32) -> dict:
    torch.manual_seed(7)
    q_seq = torch.randint(0, num_q, (B, L))
    r_seq = torch.randint(0, 2, (B, L))
    seq_mask = torch.ones((B, L), dtype=torch.bool)
    loss_mask = torch.ones((B, L), dtype=torch.bool)
    loss_mask[:, 0] = False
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
    }


@pytest.mark.parametrize("variant_kwargs", [
    {},
    {"text_pool_mode": "mean"},
    {"text_pool_mode": "cls"},
    {"text_pool_mode": "separate_attn"},
    {"text_pool_mode": "full_pma"},
    {"use_sol_img_gate": False},
    {"visual_align_mode": "mean_pool"},
    {"visual_align_mode": "self_attn_pool"},
    {"visual_align_mode": "bidirectional"},
    {"use_patch_mask": False},
    {"gate_mode": "static_add"},
    {"gate_mode": "concat_linear"},
    {"gate_mode": "gmu_pure"},
    {"gate_mode": "no_concept"},
    {"gate_mode": "no_ctx"},
    {"concept_graph_mode": "zero_layer_semantic"},
    {"concept_graph_mode": "random_init_hgnn"},
    {"concept_graph_mode": "leaf_only_hgnn"},
    {"concept_graph_mode": "pairwise_gcn"},
    {"hgnn_residual": False, "hgnn_layers": 3},
    {"difficulty_bias": True},
    {"use_lltm_r_residual": True},
    {"visual_load_mode": "nonneg_softplus"},
    {"visual_load_mode": "nonneg_sigmoid"},
    {"visual_load_mode": "unbounded_linear"},
    {"visual_load_mode": "no_lambda_mod"},
    {"ortho_mode": "none"},
    {"ortho_mode": "subspace", "subspace_rank": 8},
    {"use_exercise_attn": False},
    {"polluted_experience_attn": True, "polluted_experience_layers": 2},
    {"use_exp_d_mod": False},
    {"query_decoupled": True},
    {"decay_mode": "none"},
    {"decay_mode": "step_only"},
    {"decay_mode": "akt_context"},
    {"decay_mode": "pairwise_realtime"},
    {"ability_interaction_mode": "concat_mlp"},
    {"ability_interaction_mode": "dot_product"},
    {"discrimination_mode": "rasch_1pl"},
    {"discrimination_mode": "rasch_1pl_scalar"},
    {"discrimination_mode": "id_2pl"},
    {"discrimination_mode": "content_2pl_no_floor"},
])
def test_all_ablation_variants_forward_backward_and_causality(variant_kwargs):
    bank = _make_synthetic_bank()
    batch = _make_synthetic_batch()
    model = ACDMMKTv3(static_item_bank=bank, d_model=32, num_heads=4, max_seq_len=12, **variant_kwargs)
    model.train()

    out = model(batch)
    loss_fn = ACDMMKTv3Loss(
        beta_d=0.20,
        lambda_sparse=0.01,
        diff_weight_mode="interaction_weighted" if variant_kwargs.get("decay_mode") == "pairwise_realtime" else "unique_kelley",
        lambda_orth=0.05 if variant_kwargs.get("ortho_mode") == "none" else 0.0,
    )
    loss, _ = loss_fn(
        out,
        batch["r_seq"],
        batch["loss_mask"],
        n_q_all=torch.full((32,), 20),
        d_q_all=torch.full((32,), 0.4),
        q_seq=batch["q_seq"],
    )
    assert torch.isfinite(loss), f"Non-finite loss for {variant_kwargs}"
    loss.backward()

    # Verify strict causality at step t = 5 when perturbing future responses t' >= 5
    model.eval()
    with torch.no_grad():
        p_orig = model(batch, use_cache=False)["probs"][:, 5].clone()
        batch_pert = {k: v.clone() if isinstance(v, torch.Tensor) else v for k, v in batch.items()}
        batch_pert["r_seq"][:, 5:] = 1 - batch_pert["r_seq"][:, 5:]
        p_pert = model(batch_pert, use_cache=False)["probs"][:, 5]
        assert torch.allclose(p_orig, p_pert, atol=1e-6), f"Causal leak detected for {variant_kwargs}"


def test_query_decoupled_guarantees_exact_zero_total_derivative_leakage():
    bank = _make_synthetic_bank()
    batch = _make_synthetic_batch()
    model = ACDMMKTv3(static_item_bank=bank, d_model=32, num_heads=4, max_seq_len=12, query_decoupled=True)
    model.eval()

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
    x_q_free = c_C + d_q
    h_seq, tilde_x, _ = model.sub3(
        x_seq=x_seq, c_C_seq=c_C, mu_q_seq=mu_q, d_q_seq=d_q, r_seq=batch["r_seq"],
        delta_t_lag=batch["norm_delta_t_lag"], delta_t_kc=batch["norm_delta_t_kc"],
        x_query_seq=x_q_free,
    )
    _, probs, theta, _ = model.sub4(h_seq, c_C, d_q, v_s, v_l, tmu, tilde_x)

    t_check = 6
    g_theta = torch.autograd.grad(theta[:, t_check].sum(), tmu, retain_graph=True)[0][:, t_check]
    g_probs = torch.autograd.grad(probs[:, t_check].sum(), tmu)[0][:, t_check]
    assert torch.allclose(g_theta, torch.zeros_like(g_theta), atol=1e-7), f"Expected d(theta)/d(mu)=0, got {g_theta}"
    assert (g_probs < 0).all(), f"Expected strictly negative d(p_hat)/d(mu), got {g_probs}"


@pytest.mark.parametrize("baseline_name", ["akt_id", "akt_early_fusion", "simplekt", "saint_plus", "deep_irt", "qikt"])
def test_sota_baselines_forward_backward_and_causality(baseline_name):
    bank = _make_synthetic_bank()
    batch = _make_synthetic_batch()
    model = build_sota_baseline(
        baseline_name,
        num_questions=32,
        num_kcs=12,
        d_model=32,
        max_seq_len=12,
        static_item_bank=bank,
    )
    model.train()
    out = model(batch)
    loss = torch.nn.functional.binary_cross_entropy_with_logits(
        out["logits"][batch["loss_mask"]],
        batch["r_seq"][batch["loss_mask"]].float(),
    )
    assert torch.isfinite(loss)
    loss.backward()

    model.eval()
    with torch.no_grad():
        p_orig = model(batch)["probs"][:, 5].clone()
        batch_pert = {k: v.clone() if isinstance(v, torch.Tensor) else v for k, v in batch.items()}
        batch_pert["r_seq"][:, 5:] = 1 - batch_pert["r_seq"][:, 5:]
        p_pert = model(batch_pert)["probs"][:, 5]
        assert torch.allclose(p_orig, p_pert, atol=1e-6), f"Causal leak in SOTA baseline {baseline_name}"


def test_existing_eedi_fold0_checkpoint_loads_strictly():
    ckpt_path = "outputs/checkpoints/acd_mmkt_v3/eedi/acd_mmkt_v3_full_5fold/acd_mmkt_v3_fold0/best_model.pt"
    if not os.path.exists(ckpt_path):
        pytest.skip("Eedi Fold 0 checkpoint not present")
    from src.data.eedi_dataset import load_eedi_static_item_bank
    bank = load_eedi_static_item_bank("data/processed/Eedi", model_type="acd_mmkt_v3")
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    mcfg = ckpt["model_cfg"]
    model = ACDMMKTv3(
        static_item_bank=bank,
        d_raw_txt=mcfg["d_raw_txt"],
        d_raw_img=mcfg["d_raw_img"],
        d_model=mcfg["d_model"],
        num_heads=mcfg["num_heads"],
        max_seq_len=mcfg["max_seq_len"],
        dropout=mcfg["dropout"],
        p_drop=mcfg["p_visual_drop"],
        hgnn_layers=mcfg["hgnn_layers"],
        gamma_vis=mcfg["gamma_vis"],
        delta_a=mcfg["delta_a"],
        post_diag_mode=mcfg.get("post_diag_mode", "diagnostic"),
    )
    model.load_state_dict(ckpt["model_state_dict"], strict=True)


def test_akt_cold_start_seq_mask_blocks_heldout_gradients_and_nans():
    bank = _make_synthetic_bank()
    for baseline_name in ("akt_id", "akt_early_fusion"):
        model = build_sota_baseline(
            baseline_name,
            num_questions=32,
            num_kcs=12,
            d_model=32,
            max_seq_len=12,
            static_item_bank=bank,
        )
        batch = _make_synthetic_batch(B=4, L=12, num_q=32)
        heldout_q = 7
        # Place heldout_q at step 0 and step 4, then mask and replace as execute_single_experiment does
        batch["q_seq"][:, 0] = heldout_q
        batch["q_seq"][:, 4] = heldout_q
        batch["q_seq"][batch["q_seq"] == heldout_q] = 0
        batch["r_seq"][:, 0] = 0
        batch["r_seq"][:, 4] = 0
        batch["seq_mask"][:, 0] = False
        batch["seq_mask"][:, 4] = False
        batch["loss_mask"][:, 0] = False
        batch["loss_mask"][:, 4] = False

        model.train()
        out = model(batch)
        assert torch.isfinite(out["logits"]).all()
        assert torch.isfinite(out["probs"]).all()

        loss = torch.nn.functional.binary_cross_entropy_with_logits(
            out["logits"][batch["loss_mask"]],
            batch["r_seq"][batch["loss_mask"]].float(),
        )
        loss.backward()
        if model.q_diff.weight.grad is not None:
            assert float(model.q_diff.weight.grad[heldout_q].abs().item()) == 0.0

        # Verify key_mask=False prevents step 4 from influencing step 5+ predictions
        model.eval()
        with torch.no_grad():
            p_orig = model(batch)["probs"][:, 5:].clone()
            batch_pert = {k: v.clone() if isinstance(v, torch.Tensor) else v for k, v in batch.items()}
            batch_pert["r_seq"][:, 4] = 1 - batch_pert["r_seq"][:, 4]
            p_pert = model(batch_pert)["probs"][:, 5:]
            assert torch.allclose(p_orig, p_pert, atol=1e-6), f"seq_mask leak at masked step 4 in {baseline_name}"


def test_stress_test_strip_batch_modality_masks_actually_drops_visuals():
    from torch.utils.data import DataLoader
    from scripts.run_colab_fold0_validation import _evaluate_model_predictions

    bank = _make_synthetic_bank()
    bank["modality_masks"][:, 0] = 1.0  # ensure all items have stem visual modality
    model = ACDMMKTv3(static_item_bank=bank, d_model=32, num_heads=4, max_seq_len=12)
    model.eval()

    batch = _make_synthetic_batch(B=4, L=12, num_q=32)
    batch_with_mask = {**batch, "modality_masks": torch.ones((4, 12, 3), dtype=torch.float32)}
    batch_no_mask = dict(batch)

    class _SingleBatchLoader(DataLoader):
        def __init__(self, b):
            self._b = b

        def __iter__(self):
            yield self._b

    mu_prior = torch.zeros(32, dtype=torch.float32)
    device = torch.device("cpu")

    p_vis, _ = _evaluate_model_predictions(model, _SingleBatchLoader(batch_with_mask), mu_prior, device)

    # Drop all stem visuals on bank_modality_masks
    model.bank_modality_masks[:, 0] = 0.0
    p_dropped_stripped, _ = _evaluate_model_predictions(
        model, _SingleBatchLoader(batch_with_mask), mu_prior, device, strip_batch_modality_masks=True
    )
    p_dropped_nokey, _ = _evaluate_model_predictions(
        model, _SingleBatchLoader(batch_no_mask), mu_prior, device, strip_batch_modality_masks=False
    )

    assert p_dropped_stripped.shape == p_dropped_nokey.shape
    assert torch.allclose(torch.tensor(p_dropped_stripped), torch.tensor(p_dropped_nokey), atol=1e-6)
    assert not torch.allclose(torch.tensor(p_dropped_stripped), torch.tensor(p_vis), atol=1e-5)


def test_run_c12_monotonicity_audit_exact_zero_leak_for_query_decoupled():
    from src.evaluation.local_validation_suite import run_c12_monotonicity_audit

    bank = _make_synthetic_bank(num_q=32, num_kcs=12)
    model = ACDMMKTv3(
        static_item_bank=bank,
        d_model=32,
        num_heads=4,
        max_seq_len=12,
        query_decoupled=True,
        decay_mode="pairwise_realtime",
    )
    model.eval()

    # Use strictly non-repeating question IDs within each window so only step t depends on tilde_mu_{q,t}
    B, L = 4, 12
    torch.manual_seed(11)
    q_seq = torch.arange(L, dtype=torch.long).unsqueeze(0).expand(B, L).clone()
    r_seq = torch.randint(0, 2, (B, L))
    eval_mask = torch.ones((B, L), dtype=torch.bool)
    eval_mask[:, 0] = False

    ctx = {
        "strided_seq": {
            "q_seq": q_seq,
            "r_seq": r_seq,
            "norm_delta_t_lag": torch.rand((B, L)) * 0.4,
            "norm_delta_t_kc": torch.rand((B, L)) * 0.4,
            "kc_first_flag": (torch.rand((B, L)) < 0.2).float(),
            "batch_flag": (torch.rand((B, L)) < 0.5).float(),
            "post_diag_vec": torch.randn((B, L, 8)),
        },
        "eval_mask": eval_mask,
    }
    mu_prior = torch.zeros(32, dtype=torch.float32)
    res = run_c12_monotonicity_audit(
        "eedi",
        model,
        ctx,
        mu_prior,
        device=torch.device("cpu"),
    )

    assert res["dtheta_dmu_abs_mean"] < 1e-6, f"Expected zero leakage mean, got {res['dtheta_dmu_abs_mean']}"
    assert res["dtheta_dmu_abs_max"] < 1e-6, f"Expected zero leakage max, got {res['dtheta_dmu_abs_max']}"
    assert res["dphat_dmu_gt_0_violation_rate_pct"] == 0.0
    for k, val in res["counterfactual_violation_rates_pct"].items():
        assert val == 0.0, f"Unexpected counterfactual violation at {k}: {val}"
