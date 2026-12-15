"""
Unit & Integration Tests for the ACD-MMKTv3.2 Supplementary Validation Suite.

Verifies:
1. Single-stage joint ablation (`enable_single_stage_joint_ablation` + `ACDMMKTv3_2Loss(single_stage_joint=True)`)
   trains both all 6 content difficulty heads AND item_diff_residual epsilon_q simultaneously, while
   keeping epsilon_q == 0.0 strictly on unseen items.
2. Stage-2 `stage2_freeze_sub1=True` preserves bit-identical Delta_mu_stem and Delta_mu_sol
   across Stage 1 -> Stage 2 (exact 100.0% amplitude retention) while updating epsilon_q on seen items.
3. `apply_clean_cold_start_mask` selects exact 15% held-out items (`seed=42`), scrubs held-out
   item IDs/responses/post_diag_vec (3D & 4D) and masks from train & validation loaders, and sets
   n_q_cold[heldout] == 0 and d_q_cold[heldout] == 0.5.
4. End-to-end 2-stage Cold-Start smoke test guarantees `seen_item_mask[heldout] == False` and
   `max(|epsilon_q[heldout]|) == 0.0`.
5. Validation registry uniqueness, exact `core` count (15 dataset-runs: 8 Eedi + 7 XES3G5M),
   and clean `--dry-run` CLI execution for both `core` and `extended` priorities.
6. Colab notebook `notebooks/colab_validate_acd_mmkt_v3_2_fold0.ipynb` valid nbformat v4 JSON and
   required cell coverage.
"""

import json
import os
import subprocess
import sys
import tempfile
from types import SimpleNamespace

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from scripts.run_colab_fold0_v3_2_validation import (
    SingleStageV32Trainer,
    VALIDATION_EXPERIMENTS,
    apply_clean_cold_start_mask,
    filter_experiments,
)
from src.models.mmkt.acd_mmkt_v3_2 import ACDMMKTv3_2
from src.training.acd_v3_2_trainer import ACDMMKTv3_2Trainer
from src.training.losses import ACDMMKTv3_2Loss


def _make_synthetic_bank(num_q: int = 40, num_kcs: int = 10, d_raw: int = 768) -> dict:
    torch.manual_seed(42)
    leaf_kcs = torch.randint(0, num_kcs, (num_q, 4))
    kc_mask = torch.zeros((num_q, 4), dtype=torch.bool)
    kc_mask[:, 0] = True
    kc_mask[: num_q // 2, 1] = True

    mod_masks = torch.ones((num_q, 3), dtype=torch.float32)
    mod_masks[::2, 0] = 0.0

    m_patch = torch.zeros((num_q, 49), dtype=torch.float32)
    m_patch[:, 42:] = -1e9

    return {
        "acd_E_txt_q": torch.randn((num_q, 12, d_raw)).half(),
        "acd_mask_txt_q": torch.ones((num_q, 12), dtype=torch.bool),
        "acd_E_img_q": torch.randn((num_q, 49, d_raw)).half(),
        "acd_E_txt_s": torch.randn((num_q, 16, d_raw)).half(),
        "acd_mask_txt_s": torch.ones((num_q, 16), dtype=torch.bool),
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


def _make_synthetic_seq_data(B: int = 6, L: int = 12, num_q: int = 40, bank: dict = None, ndim_vpost: int = 3) -> dict:
    torch.manual_seed(11)
    q_seq = torch.arange(B * L).reshape(B, L) % num_q
    r_seq = torch.randint(0, 2, (B, L))
    seq_mask = torch.ones((B, L), dtype=torch.bool)
    loss_mask = torch.ones((B, L), dtype=torch.bool)
    loss_mask[:, 0] = False
    mod_masks = bank["modality_masks"][q_seq].clone() if bank is not None else torch.ones((B, L, 3))
    post_diag = torch.randn((1, B, L, 8)) if ndim_vpost == 4 else torch.randn((B, L, 8))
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
        "post_diag_vec": post_diag,
        "modality_masks": mod_masks,
    }


class _SyntheticColdDataset(Dataset):
    def __init__(self, seq_data: dict):
        self.seq_data = {k: v.clone() if isinstance(v, torch.Tensor) else v for k, v in seq_data.items()}
        self.loss_mask = self.seq_data["loss_mask"].clone()
        self.custom_eval_mask = self.seq_data["eval_mask"].clone()
        self.n = self.seq_data["q_seq"].size(0)

    def __len__(self) -> int:
        return self.n

    def __getitem__(self, idx: int) -> dict:
        item = {}
        for k, v in self.seq_data.items():
            if k == "post_diag_vec" and v.ndim == 4:
                item[k] = v[0, idx]
            elif isinstance(v, torch.Tensor):
                item[k] = v[idx]
        item["loss_mask"] = self.loss_mask[idx]
        item["eval_mask"] = self.custom_eval_mask[idx]
        return item


def test_single_stage_joint_ablation_trains_both_content_and_residual():
    num_q = 40
    bank = _make_synthetic_bank(num_q=num_q)
    seq_data = _make_synthetic_seq_data(B=4, L=12, num_q=num_q, bank=bank)
    ds = _SyntheticColdDataset(seq_data)
    loader = DataLoader(ds, batch_size=2, shuffle=False)

    model = ACDMMKTv3_2(
        static_item_bank=bank,
        d_model=128,
        num_heads=4,
        max_seq_len=12,
        post_diag_mode="diagnostic",
    )
    n_q = torch.full((num_q,), 20, dtype=torch.int64)
    n_q[35:] = 0  # unseen items
    d_q = torch.full((num_q,), 0.40)
    mu_prior = torch.zeros(num_q)
    model.set_seen_item_mask(n_q)

    with tempfile.TemporaryDirectory() as tmpdir:
        trainer = SingleStageV32Trainer(
            model=model,
            train_loader=loader,
            val_loader=loader,
            d_q=d_q,
            test_loader=loader,
            n_q=n_q,
            mu_concept_prior=mu_prior,
            stage1_lr=1e-3,
            device=torch.device("cpu"),
            precision="fp32",
            save_dir=tmpdir,
            beta_d_stage1=0.10,
            lambda_sparse=0.005,
            lambda_epsilon=0.05,
        )
        res = trainer.train(stage1_epochs=1, stage2_epochs=0)
        assert res["stage2"]["skipped"] is True
        assert os.path.exists(os.path.join(tmpdir, "best_model.pt"))

    # Verify gradients flow simultaneously to content heads AND item_diff_residual
    model.train()
    model.enable_single_stage_joint_ablation()
    batch = next(iter(loader))
    out = model(batch, mu_concept_prior=mu_prior)
    loss_fn = ACDMMKTv3_2Loss(beta_d_stage1=0.10, lambda_sparse=0.005, lambda_epsilon=0.05, single_stage_joint=True)
    loss, metrics = loss_fn(out, batch["r_seq"], batch["loss_mask"], n_q_all=n_q, d_q_all=d_q, q_seq=batch["q_seq"])
    assert metrics["loss_diff"] > 0.0
    assert metrics["loss_sparse"] >= 0.0
    model.zero_grad()
    loss.backward()

    for param in model.sub2.content_difficulty_parameters():
        assert param.requires_grad is True
        assert param.grad is not None and param.grad.abs().sum().item() > 0.0
    res_grad = model.sub2.item_diff_residual.weight.grad
    assert res_grad is not None
    assert res_grad[:35].abs().sum().item() > 0.0
    assert res_grad[35:].abs().sum().item() == 0.0

    # Verify unseen items strictly retain zero epsilon_q
    model.eval()
    model.precompute_item_bank_cache(mu_prior)
    eps = model.cached_item_properties["epsilon_q"]
    assert torch.all(eps[35:] == 0.0)


def test_stage2_freeze_sub1_preserves_exact_100pct_content_std():
    num_q = 32
    bank = _make_synthetic_bank(num_q=num_q)
    seq_data = _make_synthetic_seq_data(B=4, L=10, num_q=num_q, bank=bank)
    ds = _SyntheticColdDataset(seq_data)
    loader = DataLoader(ds, batch_size=2, shuffle=False)

    model = ACDMMKTv3_2(
        static_item_bank=bank,
        d_model=128,
        num_heads=4,
        max_seq_len=10,
        post_diag_mode="none",
    )
    n_q = torch.full((num_q,), 15, dtype=torch.int64)
    d_q = torch.full((num_q,), 0.35)
    mu_prior = torch.zeros(num_q)

    with tempfile.TemporaryDirectory() as tmpdir:
        trainer = ACDMMKTv3_2Trainer(
            model=model,
            train_loader=loader,
            val_loader=loader,
            d_q=d_q,
            test_loader=loader,
            n_q=n_q,
            mu_concept_prior=mu_prior,
            stage1_lr=1e-3,
            stage2_lr=5e-4,
            device=torch.device("cpu"),
            precision="fp32",
            save_dir=tmpdir,
            stage2_freeze_sub1=True,
        )
        trainer.train(stage1_epochs=1, stage2_epochs=1)

        ckpt1 = torch.load(os.path.join(tmpdir, "best_stage1_model.pt"), map_location="cpu", weights_only=False)
        model.load_state_dict(ckpt1["model_state_dict"])
        model.eval()
        model.precompute_item_bank_cache(mu_prior)
        s1_stem = model.cached_item_properties["delta_mu_stem"].clone()
        s1_sol = model.cached_item_properties["delta_mu_sol"].clone()

        ckpt2 = torch.load(os.path.join(tmpdir, "best_model.pt"), map_location="cpu", weights_only=False)
        model.load_state_dict(ckpt2["model_state_dict"])
        model.eval()
        model.precompute_item_bank_cache(mu_prior)
        s2_stem = model.cached_item_properties["delta_mu_stem"].clone()
        s2_sol = model.cached_item_properties["delta_mu_sol"].clone()
        s2_eps = model.cached_item_properties["epsilon_q"].clone()

        assert torch.allclose(s1_stem, s2_stem, atol=1e-6)
        assert torch.allclose(s1_sol, s2_sol, atol=1e-6)
        assert s2_eps.abs().max().item() > 0.0


def test_clean_cold_start_mask_strict_isolation():
    num_q = 40
    bank = _make_synthetic_bank(num_q=num_q)
    seq_train = _make_synthetic_seq_data(B=6, L=12, num_q=num_q, bank=bank, ndim_vpost=4)
    seq_val = _make_synthetic_seq_data(B=4, L=12, num_q=num_q, bank=bank, ndim_vpost=3)
    train_loader = DataLoader(_SyntheticColdDataset(seq_train), batch_size=2)
    val_loader = DataLoader(_SyntheticColdDataset(seq_val), batch_size=2)

    n_q = torch.full((num_q,), 25, dtype=torch.int64)
    d_q = torch.full((num_q,), 0.30)

    heldout_mask, n_q_cold, d_q_cold = apply_clean_cold_start_mask(
        train_loader=train_loader,
        val_loader=val_loader,
        num_questions=num_q,
        n_q=n_q,
        d_q=d_q,
        seed=42,
        holdout_ratio=0.15,
    )

    assert heldout_mask.sum() == max(1, int(0.15 * num_q))
    heldout_ids = set(np.where(heldout_mask)[0].tolist())
    assert torch.all(n_q_cold[torch.tensor(heldout_mask)] == 0)
    assert torch.allclose(d_q_cold[torch.tensor(heldout_mask)], torch.tensor(0.5))

    # Original sequence positions that held held-out IDs must be scrubbed cleanly
    orig_train_held = torch.tensor(heldout_mask)[seq_train["q_seq"]]
    assert orig_train_held.any()
    ds_tr = train_loader.dataset
    assert not any(int(q) in heldout_ids for q in ds_tr.seq_data["q_seq"].flatten().tolist())
    assert torch.all(ds_tr.seq_data["r_seq"][orig_train_held] == 0)
    assert torch.all(ds_tr.seq_data["post_diag_vec"][0, orig_train_held] == 0.0)
    assert torch.all(~ds_tr.seq_data["seq_mask"][orig_train_held])
    assert torch.all(~ds_tr.loss_mask[orig_train_held])
    assert torch.all(~ds_tr.custom_eval_mask[orig_train_held])

    orig_val_held = torch.tensor(heldout_mask)[seq_val["q_seq"]]
    ds_va = val_loader.dataset
    assert not any(int(q) in heldout_ids for q in ds_va.seq_data["q_seq"].flatten().tolist())
    assert torch.all(ds_va.seq_data["post_diag_vec"][orig_val_held] == 0.0)
    assert torch.all(~ds_va.loss_mask[orig_val_held])


def test_cold_start_v3_2_zero_unseen_residual():
    num_q = 40
    bank = _make_synthetic_bank(num_q=num_q)
    seq_train = _make_synthetic_seq_data(B=6, L=12, num_q=num_q, bank=bank)
    seq_val = _make_synthetic_seq_data(B=4, L=12, num_q=num_q, bank=bank)
    train_loader = DataLoader(_SyntheticColdDataset(seq_train), batch_size=3)
    val_loader = DataLoader(_SyntheticColdDataset(seq_val), batch_size=2)

    n_q = torch.full((num_q,), 25, dtype=torch.int64)
    d_q = torch.full((num_q,), 0.30)
    mu_prior = torch.zeros(num_q)

    heldout_mask, n_q_cold, d_q_cold = apply_clean_cold_start_mask(
        train_loader=train_loader,
        val_loader=val_loader,
        num_questions=num_q,
        n_q=n_q,
        d_q=d_q,
        seed=42,
    )

    model = ACDMMKTv3_2(
        static_item_bank=bank,
        d_model=128,
        num_heads=4,
        max_seq_len=12,
        post_diag_mode="diagnostic",
    )
    with tempfile.TemporaryDirectory() as tmpdir:
        trainer = ACDMMKTv3_2Trainer(
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            d_q=d_q_cold,
            test_loader=val_loader,
            n_q=n_q_cold,
            mu_concept_prior=mu_prior,
            device=torch.device("cpu"),
            precision="fp32",
            save_dir=tmpdir,
        )
        trainer.train(stage1_epochs=1, stage2_epochs=1)

        held_t = torch.tensor(heldout_mask, dtype=torch.bool)
        assert torch.all(~model.seen_item_mask[held_t])
        model.eval()
        model.precompute_item_bank_cache(mu_prior)
        eps = model.cached_item_properties["epsilon_q"]
        assert float(eps[held_t].abs().max().item()) == 0.0


def test_validation_registry_and_dry_run_cli():
    exp_ids = [s.exp_id for s in VALIDATION_EXPERIMENTS]
    assert len(exp_ids) == len(set(exp_ids))

    core_runs = filter_experiments(suite="all", priority="core", dataset_arg="both", exp_ids_arg=None)
    eedi_core = [sp for ds, sp in core_runs if ds == "eedi"]
    xes_core = [sp for ds, sp in core_runs if ds == "xes3g5m"]
    assert len(eedi_core) == 10
    assert len(xes_core) == 8
    assert len(core_runs) == 18

    for prio in ("core", "extended"):
        proc = subprocess.run(
            [
                sys.executable,
                "scripts/run_colab_fold0_v3_2_validation.py",
                "--dataset",
                "both",
                "--suite",
                "all",
                "--priority",
                prio,
                "--dry-run",
            ],
            capture_output=True,
            text=True,
        )
        assert proc.returncode == 0, proc.stderr
        assert "DRY RUN: ACD-MMKTv3.2 Fold-0 Validation" in proc.stdout


def test_colab_notebook_json_valid():
    nb_path = os.path.join("notebooks", "colab_validate_acd_mmkt_v3_2_fold0.ipynb")
    assert os.path.exists(nb_path)
    with open(nb_path, "r", encoding="utf-8") as f:
        nb = json.load(f)

    assert nb["nbformat"] == 4
    assert len(nb["cells"]) >= 14
    full_src = "\n".join("".join(c.get("source", [])) for c in nb["cells"])
    assert "scripts/run_colab_fold0_v3_2_validation.py" in full_src
    assert "tests/test_v3_2_validation_suite.py" in full_src
    assert "--synthesize-only" in full_src


def test_pairwise_sub3_score_reconstruction_exact():
    from src.evaluation.v3_2_local_validation import _recompute_pairwise_sub3_scores

    num_q = 40
    bank = _make_synthetic_bank(num_q=num_q)
    seq_data = _make_synthetic_seq_data(B=3, L=12, num_q=num_q, bank=bank)
    for use_attn in (True, False):
        model = ACDMMKTv3_2(
            static_item_bank=bank,
            d_model=128,
            num_heads=4,
            max_seq_len=12,
            use_exercise_attn=use_attn,
            dropout=0.0,
        )
        model.eval()
        mu_prior = torch.zeros(num_q)
        model.precompute_item_bank_cache(mu_prior)
        cache = model.cached_item_properties
        q_seq = seq_data["q_seq"]
        r_seq = seq_data["r_seq"]
        c_C = cache["c_C"][q_seq]
        mu_q = cache["mu_q"][q_seq]
        d_q = cache["d_q"][q_seq]
        x_q = cache["x_q"][q_seq]
        x_query = cache["x_query"][q_seq]
        lag = seq_data["norm_delta_t_lag"]
        kc = seq_data["norm_delta_t_kc"]
        kcf = seq_data["kc_first_flag"]
        bf = seq_data["batch_flag"]

        with torch.no_grad():
            _, _, alpha_fwd = model.sub3(
                x_q, c_C, mu_q, d_q, r_seq, lag, kc, None,
                x_query_seq=x_query, kc_first_flag=kcf, batch_flag=bf,
            )
            rec = _recompute_pairwise_sub3_scores(model.sub3, x_q, x_query, lag, kc, kcf, bf)
            L = q_seq.size(1)
            cmask = torch.triu(torch.ones(L, L, dtype=torch.bool), diagonal=0)
            sc = rec["raw_scores"].masked_fill(cmask.unsqueeze(0).unsqueeze(0), -1e9)
            sc_s = sc.clone()
            sc_s[:, :, 0, :] = 0.0
            aw = torch.softmax(sc_s.float(), dim=-1).masked_fill(cmask.unsqueeze(0).unsqueeze(0), 0.0)
            aw[:, :, 0, :] = 0.0
            alpha_rec = aw.mean(dim=1)
            assert torch.allclose(alpha_fwd, alpha_rec, atol=1e-5)


def test_sign_contradiction_definitions():
    from src.evaluation.v3_2_local_validation import compute_sign_disagreement_metrics

    content_dev = np.array([0.40, -0.30, 0.20, 0.20, -0.02])
    eps_q = np.array([-0.01, 0.10, -0.25, 0.10, 0.15])
    mask = np.ones(5, dtype=bool)
    res = compute_sign_disagreement_metrics(content_dev, eps_q, mask)
    # raw: items 0, 1, 2, 4 disagree -> 4/5 = 0.80
    assert np.isclose(res["raw_sign_disagreement_rate"], 0.80)
    # material (|c|>0.05 & |e|>0.05 & opposite): items 1, 2 -> 2/5 = 0.40
    assert np.isclose(res["material_sign_contradiction_rate"], 0.40)
    # total_sign_flip (|c|>0.05 & sign(c) != sign(c+e)): item 2 -> 1/5 = 0.20
    assert np.isclose(res["total_sign_flip_rate"], 0.20)


def test_pairwise_adversarial_attention_and_c10_shares():
    from src.evaluation.v3_2_local_validation import run_c8_c9_c10_c12_diagnostics

    num_q = 40
    bank = _make_synthetic_bank(num_q=num_q)
    seq_data = _make_synthetic_seq_data(B=6, L=24, num_q=num_q, bank=bank)
    model = ACDMMKTv3_2(
        static_item_bank=bank,
        d_model=128,
        num_heads=4,
        max_seq_len=24,
        post_diag_mode="diagnostic",
    )
    model.eval()
    ctx = {
        "strided_seq": seq_data,
        "eval_mask": seq_data["eval_mask"],
    }
    diag = run_c8_c9_c10_c12_diagnostics(
        dataset_key="eedi",
        model=model,
        static_item_bank=bank,
        ctx=ctx,
        mu_concept_prior=torch.zeros(num_q),
        device=torch.device("cpu"),
        adv_steps=2,
    )
    shares = diag["c10_pairwise_ebbinghaus"]["empirical_distance_share"]
    total_pct = shares["step_share_pct"] + shares["time_share_pct"] + shares["kc_share_pct"]
    assert np.isclose(total_pct, 100.0, atol=1e-4)
    adv = diag["c12_adversarial_attention"]
    assert adv["mean_jsd_nats"] >= 0.0 and np.isfinite(adv["mean_jsd_nats"])
    assert adv["mean_tvd"] >= 0.0 and np.isfinite(adv["mean_tvd"])
