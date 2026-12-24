"""
Comprehensive Automated Test Suite for FoundationalASSIST Multimodal Preprocessing,
Two-Tier Dataset, Router Integration, pyKT Alignment, and End-to-End ACD-MMKTv3.2
(without epsilon_q) Training & C12 Monotonicity Verification.

Executes entirely locally without network downloads or heavy VLM/RoBERTa/CLIP inference.
"""

from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from PIL import Image
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.dataset_router import resolve_dataset_key, resolve_dataset_paths
from src.data.foundational_assist_dataset import get_foundational_assist_dataloaders
from src.data.foundational_assist_media import (
    _has_leakage,
    build_stem_text_q,
    clean_html_and_extract_images,
    composite_and_letterbox_image,
    resolve_candidate_image_urls,
    verify_image_bytes,
)
from src.data.foundational_assist_preprocessor import (
    CCSS_DOMAINS,
    FoundationalASSISTPreprocessor,
)
from src.data.foundational_assist_vlm import (
    extract_canonical_answer,
    format_solution_text_s,
    select_ollama_models_by_vram,
    verify_solution_consistency,
)
from src.evaluation.local_validation_suite import run_c12_monotonicity_audit
from src.models.mmkt.acd_mmkt_v3_2 import ACDMMKTv3_2
from src.training.acd_v3_2_trainer import ACDMMKTv3_2Trainer


RAW_FA_DIR = Path("data/raw/FoundationalASSIST/Data")


def _make_png_bytes(size=(64, 48), mode="RGB", gradient=True) -> bytes:
    """Create valid non-uniform PNG bytes for image verification and Letterbox tests."""
    w, h = size
    if gradient:
        x = np.linspace(0, 255, w, dtype=np.uint8)
        y = np.linspace(0, 255, h, dtype=np.uint8)
        arr = np.zeros((h, w, 3), dtype=np.uint8)
        arr[:, :, 0] = x[None, :]
        arr[:, :, 1] = y[:, None]
        arr[:, :, 2] = 128
        if mode == "RGBA":
            alpha = np.full((h, w, 1), 180, dtype=np.uint8)
            arr = np.concatenate([arr, alpha], axis=2)
    else:
        arr = np.full((h, w, 3), 255, dtype=np.uint8)
    buf = io.BytesIO()
    Image.fromarray(arr, mode=mode).save(buf, format="PNG")
    return buf.getvalue()


def test_html_mathml_wiris_and_anti_leakage_on_real_problems():
    """Verify BeautifulSoup MathML/Wiris/Table parsing and zero answer leakage on real CSV rows."""
    # 1. Synthetic edge cases covering MathML extensions + Wiris + Table + Real img
    html_sample = (
        '<p>Compute <math><mfrac><msup><mi>x</mi><mn>2</mn></msup><msqrt><mn>16</mn></msqrt></mfrac></math> '
        'and <img src="https://www.assistments.org/pluginwiris/showimage.png" '
        'data-mathml="«math»«mfrac»«mn»3«/mn»«mn»4«/mn»«/mfrac»«/math»" /> '
        'plus <img src="/images/assistments/12345.jpg" alt="Right triangle ABC" />.</p>'
        '<table><tr><th>x</th><th>y</th></tr><tr><td>1</td><td>2</td></tr></table>'
    )
    txt, imgs = clean_html_and_extract_images(html_sample)
    assert "(x^2/√(16))" in txt
    assert "[(3/4)]" in txt
    assert "[Table: x | y ; 1 | 2]" in txt
    assert "[IMG_0: Right triangle ABC]" in txt
    # Wiris equation image must NOT be treated as a visual diagram
    assert len(imgs) == 1
    assert imgs[0]["raw_src"] == "/images/assistments/12345.jpg"

    # 2. Anti-leakage for Ordering & Numeric (Fill-in Options MUST be excluded)
    cc_meta = {"grade_label": "G7", "domain_name": "The Number System", "standards_str": "7.NS.A.1"}
    ord_row = {
        "Problem Body": "<p>Order these numbers from least to greatest.</p>",
        "Answer Types": "Ordering",
        "Fill-in Options": "-5, -1, 0, 4",
        "Fill-in Answers": "-5, -1, 0, 4",
        "Multiple Choice Options": np.nan,
    }
    stem_ord, _ = build_stem_text_q(ord_row, cc_meta)
    assert "-5, -1, 0, 4" not in stem_ord
    assert "Options:" not in stem_ord

    num_row = {
        "Problem Body": "<p>What is 12 + 30?</p>",
        "Answer Types": "Numeric",
        "Fill-in Options": "42",
        "Fill-in Answers": "42",
        "Multiple Choice Options": np.nan,
    }
    stem_num, _ = build_stem_text_q(num_row, cc_meta)
    assert "42" not in stem_num
    assert not _has_leakage(stem_num)

    # 3. Drop Down options MUST be alphabetically sorted so original answer order cannot leak
    dd_row = {
        "Problem Body": "<p>Choose the correct sign.</p>",
        "Answer Types": "Drop Down",
        "Fill-in Options": "<p>greater</p>,<p>equal</p>,<p>less</p>",
        "Fill-in Answers": "<p>greater</p>",
        "Multiple Choice Options": np.nan,
    }
    stem_dd, _ = build_stem_text_q(dd_row, cc_meta)
    assert "equal ; greater ; less" in stem_dd

    # 4. Real Problems.csv rows across multiple answer types
    if (RAW_FA_DIR / "Problems.csv").exists():
        prob = pd.read_csv(RAW_FA_DIR / "Problems.csv").drop_duplicates("problem_id")
        for atype in ("Numeric", "Multiple Choice", "Check All That Apply", "Ordering", "Drop Down"):
            sub = prob[prob["Answer Types"] == atype]
            if not sub.empty:
                row = sub.iloc[0].to_dict()
                st, _ = build_stem_text_q(row, cc_meta)
                assert st and not _has_leakage(st)
        math_sub = prob[prob["Problem Body"].fillna("").str.contains("<math", case=False)]
        assert len(math_sub) > 0
        m_txt, _ = clean_html_and_extract_images(math_sub.iloc[0]["Problem Body"])
        assert "<math" not in m_txt.lower()


def test_image_url_resolution_4tier_verification_and_letterbox(tmp_path: Path):
    """Verify multi-host URL normalization, 4-tier byte verification, and 7x7 M_patch_q."""
    # Host resolution across all FoundationalASSIST patterns
    hc1, u1 = resolve_candidate_image_urls("//resources.assistments.org/fetch/C/abc.jpeg")
    assert hc1 == "resources_assistments_org" and u1 == ["https://resources.assistments.org/fetch/C/abc.jpeg"]
    hc2, u2 = resolve_candidate_image_urls("/images/assistments/100953.jpg")
    assert hc2 == "relative_images_assistments"
    assert u2[0] == "https://app.assistments.org/images/assistments/100953.jpg"
    assert len(u2) == 3
    hc3, u3 = resolve_candidate_image_urls("https://cms-k12oer-staging.s3.amazonaws.com/uploads/x.png")
    assert hc3 == "s3_cms_k12oer_staging" and u3 == ["https://cms-k12oer-staging.s3.amazonaws.com/uploads/x.png"]
    hc4, u4 = resolve_candidate_image_urls("https://cdn.openupresources.org/uploads/x.png")
    assert hc4 == "openupresources_org" and len(u4) == 1
    hc5, u5 = resolve_candidate_image_urls("https://cms-assets.illustrativemathematics.org/abc")
    assert hc5 == "illustrativemathematics_org" and len(u5) == 1
    hc6, u6 = resolve_candidate_image_urls("http://app.assistments.org/images/assistments/1.jpg")
    assert hc6 == "app_assistments_org" and u6[0].startswith("https://")

    # 4-tier verification: accept valid RGB & RGBA PNGs; reject HTML, blank, 1px, corrupt
    good_bytes = _make_png_bytes((64, 48), mode="RGBA", gradient=True)
    ok, reason, meta = verify_image_bytes(good_bytes, "image/png")
    assert ok and reason == "ok" and meta is not None
    assert meta["md5"] == hashlib.md5(good_bytes).hexdigest()

    ok_html, r_html, _ = verify_image_bytes(
        b"<!DOCTYPE html><html><head><title>404 Not Found</title></head><body>Page missing</body></html>",
        "text/html",
    )
    assert not ok_html and "html" in r_html

    blank_bytes = _make_png_bytes((64, 64), mode="RGB", gradient=False)
    ok_blank, r_blank, _ = verify_image_bytes(blank_bytes, "image/png")
    assert not ok_blank and "blank" in r_blank

    tiny_bytes = _make_png_bytes((8, 8), mode="RGB", gradient=True)
    ok_tiny, r_tiny, _ = verify_image_bytes(tiny_bytes, "image/png")
    assert not ok_tiny and "small" in r_tiny

    ok_corrupt, _, _ = verify_image_bytes(b"\x89PNG\r\n\x1a\nbadbytes" * 10, "image/png")
    assert not ok_corrupt

    # Composite + Letterbox wide image -> should produce padded top/bottom rows (-1e9)
    wide_p = tmp_path / "wide.png"
    wide_p.write_bytes(_make_png_bytes((224, 56), mode="RGBA", gradient=True))
    out_p = tmp_path / "letterbox.png"
    valid_m, m_patch, lmeta = composite_and_letterbox_image([wide_p], out_path=out_p, target_size=224, grid_size=7)
    assert out_p.exists()
    assert valid_m.shape == (49,) and valid_m.dtype == bool
    assert m_patch.shape == (49,) and m_patch.dtype == np.float32
    assert valid_m.any() and (~valid_m).any()  # Must mask top/bottom white bars
    assert set(np.unique(m_patch).tolist()).issubset({0.0, -1e9})
    assert lmeta["num_valid_patches"] == int(valid_m.sum())


def test_vlm_vram_routing_and_9_answer_type_validators():
    """Verify VRAM-tiered Ollama model routing and answer consistency checks across all 9 types."""
    assert select_ollama_models_by_vram(15.0) == ("qwen2.5vl:3b", "qwen2.5:7b")
    assert select_ollama_models_by_vram(22.5) == ("qwen2.5vl:7b", "qwen2.5:14b")
    assert select_ollama_models_by_vram(40.0) == ("qwen2.5vl:7b", "qwen2.5:14b")
    assert select_ollama_models_by_vram(80.0) == ("qwen2.5vl:7b", "qwen2.5:32b")

    cases = [
        ("Numeric", "12", [], "Multiply 3 by 4 to get 12, which is the exact numeric answer for the prompt.", True),
        ("Numeric", "12", [], "Multiply 3 by 5 to get 15, ignoring the actual values given in the question.", False),
        ("Exact Fraction", "3/4", [], "Convert 6/8 by dividing numerator and denominator by 2 to obtain the fraction 3/4.", True),
        ("Numeric Expression", "1331", [], "Raise 11 to the third power: 11 * 11 * 11 = 1331 directly.", True),
        ("Algebraic Expression", "2x+3", [], "Combine like terms x + x + 3 carefully to simplify the expression into 2x + 3.", True),
        ("Exact Match", "(2, 5)", [], "Moving right 2 units and up 5 units from the origin lands at coordinates (2, 5).", True),
        ("Ordering", "-3, 0, 2", [], "On the number line from left to right we order the values as -3, 0, 2.", True),
        ("Drop Down", "greater", ["less", "equal"], "Comparing 0.8 and 0.5 shows 0.8 is greater than 0.5 on the number line.", True),
        ("Multiple Choice", "(B) 10", ["(A) 5", "(C) 15"], "Adding 4 and 6 gives 10, so option (B) is the correct answer for this item.", True),
        ("Multiple Choice", "(B) 10", ["(A) 5", "(C) 15"], "Computing the sum wrongly gives 5, therefore the correct answer is (A).", False),
        ("Check All That Apply", "(A) 2 ; (C) 6", ["(B) 3"], "Both 2 and 6 are even integers, so options (A) and (C) satisfy the condition.", True),
    ]
    for atype, canon, dist, steps, expected_ok in cases:
        ok, _ = verify_solution_consistency(
            steps=steps,
            misconceptions="Students often forget sign rules or arithmetic order of operations.",
            canonical_answer=canon,
            answer_type=atype,
            distractors=dist,
        )
        assert ok is expected_ok, f"Failed validator for ({atype}, expected={expected_ok})"

    # Test canonical extraction for MC & Check All
    mc_row = {
        "Answer Types": "Multiple Choice",
        "Multiple Choice Options": "<p>5</p>||<p>10</p>||<p>15</p>",
        "Multiple Choice Answers": "<p>10</p>",
    }
    canon_mc, dist_mc = extract_canonical_answer(mc_row)
    assert "(B) 10" in canon_mc and len(dist_mc) == 2

    formatted = format_solution_text_s("10", "Add 4 and 6 to get 10.", "Misreading operator.")
    assert formatted.startswith("Standard Answer: 10 [SEP] Solution Analysis:")


@pytest.mark.skipif(not (RAW_FA_DIR / "Interactions.csv").exists(), reason="Raw FoundationalASSIST CSVs not present")
def test_step1_real_data_audit_163_ccss_kcs_and_timestamps(tmp_path: Path):
    """Run Step 1 on the real FoundationalASSIST dataset and assert exact audit counts."""
    cfg = {
        "raw_data_dir": str(RAW_FA_DIR),
        "data_dir": str(tmp_path / "processed"),
        "features_dir": str(tmp_path / "features"),
        "splits_dir": str(tmp_path / "splits"),
        "pykt_dir": str(tmp_path / "processed" / "pykt"),
        "seed": 42,
    }
    prep = FoundationalASSISTPreprocessor(cfg)
    meta = prep.run_step1_audit_and_canonicalize()
    audit = meta["audit"]
    assert audit["num_users"] == 5000
    assert audit["num_questions"] == 3359
    assert audit["num_kcs"] == 163
    assert audit["num_domains"] == len(CCSS_DOMAINS) == 10
    assert audit["after_nonnull_timestamp"] == 1709601
    assert audit["zero_dt_rate"] < 0.01
    assert audit["max_leaf_kcs"] == 3


def _build_synthetic_fa_workspace(tmp_path: Path, num_users: int = 40, num_q: int = 24, num_kcs: int = 10):
    """Create a realistic mini FoundationalASSIST raw workspace + synthetic embeddings."""
    rng = np.random.default_rng(42)
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)

    codes = [f"7.{CCSS_DOMAINS[i % 10]}.A.{i + 1}" for i in range(num_kcs)]
    prob_rows = []
    skill_rows = []
    for q in range(num_q):
        pid = 1000 + q
        is_mc = (q % 2 == 0)
        prob_rows.append(
            {
                "Problem Set Id": f"PS{q // 3}",
                "Problem Part": (q % 3) + 1,
                "Problem Type": "Multiple Choice (select 1)" if is_mc else "Fill-in-the-blank(s)",
                "Answer Types": "Multiple Choice" if is_mc else "Numeric",
                "Problem Body": f"<p>Compute value {q} + 1.</p>" + (
                    '<img src="/images/assistments/99.jpg" alt="diagram" />' if q % 4 == 0 else ""
                ),
                "Fill-in Options": np.nan if is_mc else str(q + 1),
                "Fill-in Answers": np.nan if is_mc else str(q + 1),
                "Multiple Choice Options": f"<p>{q}</p>||<p>{q+1}</p>||<p>{q+2}</p>" if is_mc else np.nan,
                "Multiple Choice Answers": f"<p>{q+1}</p>" if is_mc else np.nan,
                "problem_id": pid,
            }
        )
        k1 = q % num_kcs
        skill_rows.append({"problem_id": pid, "skill_id": k1 + 1, "node_code": codes[k1], "node_name": f"Skill {k1}"})
        if q % 5 == 0:
            k2 = (q + 1) % num_kcs
            skill_rows.append({"problem_id": pid, "skill_id": k2 + 1, "node_code": codes[k2], "node_name": f"Skill {k2}"})

    inter_rows = []
    iid = 1
    base_ts = pd.Timestamp("2022-01-01T00:00:00Z")
    for u in range(num_users):
        cur_ts = base_ts
        seq_len = int(rng.integers(25, 45))
        for t in range(seq_len):
            q = int(rng.integers(0, num_q))
            cur_ts = cur_ts + pd.Timedelta(seconds=int(rng.integers(10, 600)))
            inter_rows.append(
                {
                    "id": iid,
                    "problem_id": 1000 + q,
                    "hint_count": int(rng.choice([0, 0, 0, 1, 2])),
                    "answer_text": "1",
                    "saw_answer": bool(rng.random() < 0.1),
                    "discrete_score": float(rng.integers(0, 2)),
                    "end_time": cur_ts.isoformat(),
                    "user_id": f"user_{u:03d}",
                }
            )
            iid += 1

    pd.DataFrame(prob_rows).to_csv(raw_dir / "Problems.csv", index=False)
    pd.DataFrame(skill_rows).to_csv(raw_dir / "Skills.csv", index=False)
    pd.DataFrame(inter_rows).to_csv(raw_dir / "Interactions.csv", index=False)

    cfg = {
        "raw_data_dir": str(raw_dir),
        "data_dir": str(tmp_path / "processed"),
        "features_dir": str(tmp_path / "features"),
        "splits_dir": str(tmp_path / "splits"),
        "pykt_dir": str(tmp_path / "processed" / "pykt"),
        "max_seq_len": 32,
        "test_stride": 16,
        "max_token_len_q": 24,
        "max_token_len_s": 28,
        "num_patches": 49,
        "target_image_size": 224,
        "dev_ratio": 0.80,
        "num_folds": 5,
        "seed": 42,
        "text": {"d_raw": 32},
        "vision": {"d_raw": 32},
    }
    prep = FoundationalASSISTPreprocessor(cfg)
    prep.run(steps=[1, 2, 3, 4, 5], skip_images=True, skip_vlm=True)

    # Mark two image problems as recovered with valid non-zero letterbox masks for visual gradient testing
    records = prep._load_step2()
    patch_valid = np.ones((num_q, 49), dtype=bool)
    m_patch = np.zeros((num_q, 49), dtype=np.float32)
    for rec in records:
        if rec["has_img_tag"]:
            rec["m_img_q"] = 1.0
            rec["img_recovery_status"] = "recovered_full"
            patch_valid[rec["q_id"], :7] = False
            patch_valid[rec["q_id"], 42:] = False
            m_patch[rec["q_id"]] = np.where(patch_valid[rec["q_id"]], 0.0, -1e9).astype(np.float32)
    prep._save_step2(records)
    np.save(Path(cfg["features_dir"]) / "patch_valid_mask.npy", patch_valid)
    np.save(Path(cfg["features_dir"]) / "M_patch_q.npy", m_patch)

    torch.manual_seed(42)
    emb = {
        "acd_E_txt_q": torch.randn((num_q, 24, 32), dtype=torch.float16) * 0.2,
        "acd_mask_txt_q": torch.ones((num_q, 24), dtype=torch.bool),
        "acd_E_txt_s": torch.randn((num_q, 28, 32), dtype=torch.float16) * 0.2,
        "acd_mask_txt_s": torch.ones((num_q, 28), dtype=torch.bool),
        "acd_E_img_q": torch.randn((num_q, 49, 32), dtype=torch.float16) * 0.2,
        "acd_E_img_s": torch.zeros((num_q, 32), dtype=torch.float16),
        "acd_kc_init_emb": torch.randn((num_kcs, 32), dtype=torch.float32) * 0.2,
        "token_to_word_q": [[f"tok{j}" for j in range(24)] for _ in range(num_q)],
        "token_to_word_s": [[f"stok{j}" for j in range(28)] for _ in range(num_q)],
    }
    summary = prep.run_steps7_to_10_package(emb_override=emb)
    return cfg, summary


def test_split_empirical_bayes_zero_leakage_and_pykt_alignment(tmp_path: Path):
    """Verify disjoint 80/20 + 5-fold split, 29 strata masks, pyKT alignment, and all 10 gates."""
    cfg, summary = _build_synthetic_fa_workspace(tmp_path)
    assert all(summary["acceptance_gates"].values())
    assert summary["num_dev_users"] == 32
    assert summary["num_test_users"] == 8
    assert summary["num_strata_masks"] == 29

    pykt_dir = Path(cfg["pykt_dir"])
    for fname in (
        "train_valid.csv",
        "test.csv",
        "train_valid_sequences.csv",
        "train_valid_sequences_quelevel.csv",
        "test_quelevel.csv",
        "keyid2idx.json",
    ):
        assert (pykt_dir / fname).exists()


def test_end_to_end_acd_mmkt_v3_2_no_eps_train_eval_and_c12(tmp_path: Path):
    """Smoke-test FoundationalASSISTDataset -> ACDMMKTv3_2(no eps) -> Trainer -> C12 audit."""
    cfg, _ = _build_synthetic_fa_workspace(tmp_path)
    train_loader, val_loader, test_loader, static_bank = get_foundational_assist_dataloaders(
        data_dir=cfg["data_dir"],
        val_fold=0,
        model_type="acd_mmkt_v3_2",
        batch_size=8,
        test_batch_size=16,
        p_drop=0.15,
        num_workers=0,
    )
    meta = train_loader.dataset.get_static_item_bank()
    model = ACDMMKTv3_2(
        static_item_bank=static_bank,
        d_raw_txt=32,
        d_raw_img=32,
        d_model=32,
        num_heads=4,
        max_seq_len=32,
        dropout=0.1,
        p_drop=0.15,
        concept_mode="pairwise_gcn",
        gcn_layers=1,
        use_solution=True,
        use_visual=True,
        use_exercise_attn=True,
        use_lltm_r_residual=False,
        post_diag_mode="none",
        use_multimodal=True,
        use_3pl_guessing=False,
    )
    assert model.sub2.item_diff_residual is None

    trainer = ACDMMKTv3_2Trainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        d_q=meta["D_q"],
        test_loader=test_loader,
        n_q=meta["N_q"],
        mu_concept_prior=meta["mu_concept"],
        stage1_lr=1e-3,
        stage1_patience=2,
        stage2_patience=0,
        device="cpu",
        precision="fp32",
        save_dir=str(tmp_path / "ckpt"),
        val_fold=0,
        beta_d_stage1=0.10,
        lambda_sparse=0.005,
        lambda_epsilon=0.0,
    )
    res = trainer.train(stage1_epochs=1, stage2_epochs=0)
    assert "best_val_auc" in res

    # Verify epsilon_q == 0 and non-zero gradients on all 3 multimodal difficulty heads
    batch = next(iter(train_loader))
    model.train()
    model.zero_grad()
    out = model(batch, mu_concept_prior=meta["mu_concept"], use_cache=False)
    assert torch.allclose(out["epsilon_q"], torch.zeros_like(out["epsilon_q"]))
    total_loss, loss_metrics = trainer.criterion(
        model_outputs=out,
        targets=batch["r_seq"],
        loss_mask=batch["loss_mask"],
        n_q_all=meta["N_q"],
        d_q_all=meta["D_q"],
        q_seq=batch["q_seq"],
        stage=1,
    )
    assert float(loss_metrics.get("loss_epsilon", loss_metrics.get("eps_loss", 0.0))) == 0.0
    total_loss.backward()
    assert model.sub2.fc_txt_out.weight.grad is not None and model.sub2.fc_txt_out.weight.grad.abs().sum() > 0
    assert model.sub2.fc_vis_out.weight.grad is not None and model.sub2.fc_vis_out.weight.grad.abs().sum() > 0
    assert model.sub2.fc_sol_out.weight.grad is not None and model.sub2.fc_sol_out.weight.grad.abs().sum() > 0

    # Verify C12 exact total-derivative monotonicity
    test_seq = torch.load(Path(cfg["data_dir"]) / "sequences_test.pt", map_location="cpu", weights_only=False)
    c12 = run_c12_monotonicity_audit(
        dataset_key="foundational_assist",
        model=model,
        ctx={"strided_seq": test_seq, "eval_mask": test_seq["eval_mask"].bool()},
        mu_concept_prior=meta["mu_concept"],
        device=torch.device("cpu"),
    )
    assert c12["dtheta_dmu_abs_max"] < 1e-5
    assert c12["decision_faithfulness_pct"] == 100.0
    assert c12["dphat_dmu_gt_0_violation_rate_pct"] == 0.0


def test_notebooks_valid_json_and_router_registration():
    """Validate nbformat v4 JSON syntax of both Colab notebooks and dataset router mapping."""
    for nb_name in (
        "colab_preprocess_foundational_assist.ipynb",
        "colab_train_eval_foundational_assist_v3_2_no_eps.ipynb",
    ):
        nb_path = Path("notebooks") / nb_name
        assert nb_path.exists()
        nb = json.loads(nb_path.read_text(encoding="utf-8"))
        assert nb["nbformat"] == 4
        assert len(nb["cells"]) >= 6

    assert resolve_dataset_key(dataset_arg="foundational_assist") == "foundational_assist"
    assert resolve_dataset_key(dataset_arg="fassist") == "foundational_assist"
    assert resolve_dataset_key(data_dir="data/processed/FoundationalASSIST") == "foundational_assist"
    paths = resolve_dataset_paths("foundational_assist", model_family="acd_mmkt_v3_2_no_eps")
    assert paths["data_dir"] == "data/processed/FoundationalASSIST"
    assert "foundational_assist" in paths["checkpoint_dir"]
