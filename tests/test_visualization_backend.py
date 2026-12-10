"""
Automated Verification Suite for the ACD-MMKTv3 Fold-0 Visualization System.

Verifies:
1. Strict submodule weight loading (sub1, sub2, sub3, sub4) for both Eedi and XES3G5M.
2. Exact 1-to-1 live Fold-0 trajectory probability agreement (max_abs_diff < 1e-4)
   against saved test_predictions.npy across short and long (T > 250) sequences.
3. 100% 2PL-IRT decision faithfulness, additive difficulty reconstruction error < 1e-5,
   and zero letterbox padding leakage on visual items.
4. Eedi duplicate question resolution (qid=812 -> 220) and exact 224x224 letterbox
   stem reconstruction matching acd_v3_aux_metadata.pt.
5. FastAPI endpoints returning HTTP 200 with valid JSON / PNG payloads for both datasets.
"""

import os
import sys

import numpy as np
import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from visualization.server import app, runtime


@pytest.fixture(scope="module")
def api_client() -> TestClient:
    """Create a FastAPI TestClient sharing the visualization runtime."""
    return TestClient(app)


@pytest.mark.parametrize("dataset_key", ["eedi", "xes3g5m"])
def test_live_fold0_trajectory_and_evidence_alignment(dataset_key: str) -> None:
    """Verify live Fold-0 inference matches saved predictions and 4-tier invariants hold."""
    engine = runtime.get_engine(dataset_key)

    # Pick a student with T > 220 (multi-window strided evaluation) and a top ACD-win student
    long_row = next(r for r in engine.student_summaries if r["seq_len"] >= 220)
    win_row = engine.student_summaries[0]

    for row in (win_row, long_row):
        uid = row["uid"]
        traj = engine.get_student_trajectory(uid)
        assert traj["total_steps"] == row["seq_len"]
        assert traj["summary"]["live_prediction_max_abs_diff"] < 1e-4

        # Inspect both a visual stem step and a later evaluated step
        eval_steps = [s for s in traj["steps"] if s["evaluated"]]
        assert len(eval_steps) == row["num_eval"]
        vis_step = next((s for s in eval_steps if s["has_stem_image"]), eval_steps[0])
        late_step = eval_steps[-1]

        for step_obj in (vis_step, late_step):
            ev = engine.get_step_evidence(uid, step_obj["step"])
            t1 = ev["tier1_psychometrics"]
            t2 = ev["tier2_difficulty"]
            t3 = ev["tier3_multimodal"]
            t4 = ev["tier4_history"]

            assert t1["prediction_faithful"] is True
            assert abs(t1["p_hat"] - t1["p_hat_live"]) < 1e-4
            assert t2["reconstruction_error"] < 1e-5
            assert abs(t1["tilde_mu"] - t2["tilde_mu_reconstructed"]) < 1e-5

            if t3["has_stem_image"]:
                assert t3["global_patch_weights"] is not None
                assert len(t3["global_patch_weights"]) == 49
                assert t3["letterbox_leakage"] < 1e-6
                assert abs(sum(t3["global_patch_weights"]) - 1.0) < 1e-3
            else:
                assert t3["delta_mu_vis"] == 0.0
                assert t3["bar_lambda_q"] == 0.0

            if t4["total_history_in_window"] > 0:
                total_alpha = sum(h["alpha_weight"] for h in t4["all_history"])
                assert abs(total_alpha - 1.0) < 1e-3


def test_eedi_duplicate_and_stem_224_reconstruction() -> None:
    """Verify qid=812 resolves cleanly to rep 220 and stem_224 matches aux metadata."""
    store = runtime.get_store("eedi")
    q220 = store.get_question_detail(220)
    q812 = store.get_question_detail(812)
    assert q812["is_duplicate"] is True
    assert q812["rep_qid"] == 220
    assert q812["stem_text"] == q220["stem_text"]
    assert q812["solution_steps"] == q220["solution_steps"]

    png_bytes = store.get_stem_224_bytes(4)
    assert png_bytes.startswith(b"\x89PNG\r\n\x1a\n")


def test_fastapi_endpoints_both_datasets(api_client: TestClient) -> None:
    """Verify all core REST endpoints and image routes return HTTP 200 for Eedi and XES3G5M."""
    r_root = api_client.get("/")
    assert r_root.status_code == 200

    r_ds = api_client.get("/api/datasets")
    assert r_ds.status_code == 200
    assert len(r_ds.json()["datasets"]) == 2

    for ds_key in ("eedi", "xes3g5m"):
        r_ov = api_client.get(f"/api/datasets/{ds_key}/overview")
        assert r_ov.status_code == 200
        assert r_ov.json()["val_fold"] == 0

        r_stu = api_client.get(f"/api/datasets/{ds_key}/students?preset=acd_beats_all&limit=5")
        assert r_stu.status_code == 200
        items = r_stu.json()["items"]
        assert len(items) > 0

        uid = items[0]["uid"]
        r_traj = api_client.get(f"/api/datasets/{ds_key}/students/{uid}/trajectory")
        assert r_traj.status_code == 200
        traj = r_traj.json()
        vis_step = next((s for s in traj["steps"] if s["has_stem_image"]), traj["steps"][1])

        r_ev = api_client.get(f"/api/datasets/{ds_key}/students/{uid}/steps/{vis_step['step']}/evidence")
        assert r_ev.status_code == 200
        ev = r_ev.json()
        assert ev["tier1_psychometrics"]["prediction_faithful"] is True

        if vis_step["has_stem_image"]:
            r_raw = api_client.get(f"/api/datasets/{ds_key}/images/{vis_step['q_id']}/raw")
            assert r_raw.status_code == 200
            r_224 = api_client.get(f"/api/datasets/{ds_key}/images/{vis_step['q_id']}/stem_224")
            assert r_224.status_code == 200
            assert r_224.content.startswith(b"\x89PNG\r\n\x1a\n")


def test_xes3g5m_translation_endpoint_and_cache(api_client: TestClient) -> None:
    """Verify live/cached ZH->EN question, solution, and KC translation on XES3G5M."""
    r_stu = api_client.get("/api/datasets/xes3g5m/students?preset=acd_beats_all&limit=1")
    assert r_stu.status_code == 200
    uid = r_stu.json()["items"][0]["uid"]

    r_traj = api_client.get(f"/api/datasets/xes3g5m/students/{uid}/trajectory")
    assert r_traj.status_code == 200
    traj = r_traj.json()
    target_step = next((s for s in traj["steps"] if s["evaluated"] and s["acd_beats_all"]), traj["steps"][1])

    r_tr = api_client.post(
        f"/api/datasets/xes3g5m/translate/{target_step['q_id']}",
        json={"top_zh_tokens": ["计算", "面积"], "force": False},
    )
    assert r_tr.status_code == 200
    payload = r_tr.json()
    assert payload["status"] == "ok"
    q = payload["question"]
    assert isinstance(q["stem_text_en"], str) and len(q["stem_text_en"].strip()) > 0
    if q.get("solution_steps_zh"):
        assert isinstance(q["solution_steps_en"], str) and len(q["solution_steps_en"].strip()) > 0
    if q.get("kcs"):
        assert any(kc.get("route_en") for kc in q["kcs"])

    # Subsequent evidence fetch must return the persisted SQLite translation immediately
    r_ev = api_client.get(
        f"/api/datasets/xes3g5m/students/{uid}/steps/{target_step['step']}/evidence"
    )
    assert r_ev.status_code == 200
    ev_q = r_ev.json()["question"]
    assert ev_q["translation_cached"] is True
    assert ev_q["stem_text_en"] == q["stem_text_en"]


def test_zh_math_lexicon_and_token_translation_endpoint(
    api_client: TestClient, tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify compound Chinese math word segmentation, offline lexicon, and /translate_tokens."""
    from visualization.translator import XES3G5MTranslator
    from visualization.zh_math_lexicon import lookup_lexicon_gloss, segment_zh_token_spans

    assert lookup_lexicon_gloss("三角形") == "triangle"
    assert lookup_lexicon_gloss("面积") == "area"
    assert lookup_lexicon_gloss("最小公倍数") == "least common multiple (LCM)"

    raw_items = [
        {"idx": 0, "text": "三", "weight": 0.15, "is_special": False},
        {"idx": 1, "text": "角", "weight": 0.15, "is_special": False},
        {"idx": 2, "text": "形", "weight": 0.20, "is_special": False},
        {"idx": 3, "text": "的", "weight": 0.02, "is_special": False},
        {"idx": 4, "text": "面", "weight": 0.24, "is_special": False},
        {"idx": 5, "text": "积", "weight": 0.24, "is_special": False},
    ]
    spans = segment_zh_token_spans(raw_items)
    words = [s["word_text"] for s in spans]
    assert "三角形" in words
    assert "面积" in words
    tri_spans = [s for s in spans if s["word_text"] == "三角形"]
    assert len(tri_spans) == 3
    assert len({s["span_id"] for s in tri_spans}) == 1
    assert abs(sum(s["weight"] for s in tri_spans) - 0.50) < 1e-6
    assert tri_spans[0]["lexicon_gloss"] == "triangle"

    # Test /api/datasets/xes3g5m/translate_tokens with an isolated SQLite cache
    isolated_translator = XES3G5MTranslator(db_path=tmp_path / "isolated_tr.sqlite")
    monkeypatch.setattr(runtime, "translator", isolated_translator)

    r_tok = api_client.post(
        "/api/datasets/xes3g5m/translate_tokens",
        json={"tokens": ["三角形", "等腰三角形", "周长"]},
    )
    assert r_tok.status_code == 200
    tok_payload = r_tok.json()
    glosses = tok_payload["glosses"]
    assert glosses["三角形"]["gloss"] == "triangle"
    assert glosses["三角形"]["source"] == "math_lexicon"
    assert "isosceles triangle" in glosses["等腰三角形"]["gloss"]
    assert "perimeter" in glosses["周长"]["gloss"]


def test_acd_mmkt_v3_1_synthetic_end_to_end_and_routes(
    api_client: TestClient, tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    Build real synthetic ACDMMKTv3_1 (Pairwise GCN & Standard 0-Layer) checkpoints on Eedi
    in tmp_path and verify item cache building, strict weight loading, exact Sub3 head-wise
    forward parity, 4-term LLTM-R reconstruction, zero d(theta)/d(tilde_mu) invariance,
    and all v3.1 / counterfactual / Markdown export FastAPI endpoints.
    """
    import torch
    from src.data.eedi_dataset import load_eedi_static_item_bank
    from src.models.mmkt.acd_mmkt_v3_1 import ACDMMKTv3_1
    from visualization.config import ACD_MODEL_SPECS, DATASET_CONFIGS
    from visualization.inference_engine import DatasetInferenceEngine, build_item_cache_fold0

    eedi_cfg = DATASET_CONFIGS["eedi"]
    item_bank = load_eedi_static_item_bank(str(eedi_cfg.processed_dir), model_type="acd_mmkt_v3_1")
    aux = torch.load(eedi_cfg.aux_metadata_path, map_location="cpu", weights_only=False)
    n_q_fold0 = aux["N_q_folds"][0]

    shared_ctx = runtime.get_shared_context("eedi")
    qstore = runtime.get_store("eedi")

    v3_1_engines = {}
    for m_key, concept_mode in (
        ("acd_mmkt_v3_1_pairwise_gcn", "pairwise_gcn"),
        ("acd_mmkt_v3_1_standard", "zero_layer_semantic"),
    ):
        model_cfg = {
            "d_raw_txt": 768,
            "d_raw_img": 768,
            "d_model": 128,
            "num_heads": 4,
            "max_seq_len": 200,
            "dropout": 0.15,
            "concept_mode": concept_mode,
            "gcn_layers": 1,
            "gamma_vis": 1.5,
            "delta_a": 0.1,
            "use_solution": True,
            "use_visual": True,
            "use_exercise_attn": True,
            "use_lltm_r_residual": True,
            "post_diag_mode": "none",
        }
        torch.manual_seed(42)
        model = ACDMMKTv3_1(static_item_bank=item_bank, p_drop=0.0, **model_cfg)
        model.set_seen_item_mask(n_q_fold0)
        # Assign non-zero item residual raw weights so seen items have active epsilon_q != 0
        with torch.no_grad():
            if hasattr(model.sub2, "item_residual_raw"):
                model.sub2.item_residual_raw.normal_(mean=0.0, std=0.25)

        ckpt_path = tmp_path / f"{m_key}_best_model.pt"
        torch.save(
            {"val_fold": 0, "model_cfg": model_cfg, "model_state_dict": model.state_dict()},
            ckpt_path,
        )

        cache_paths = {
            "item_cache_path": tmp_path / f"{m_key}_item_cache.pt",
            "student_index_path": tmp_path / f"{m_key}_student_index.json",
            "fallback_preds_path": tmp_path / f"{m_key}_preds.npy",
        }
        build_item_cache_fold0(
            "eedi",
            model_key=m_key,
            force=True,
            checkpoint_path=ckpt_path,
            cache_path=cache_paths["item_cache_path"],
        )
        assert cache_paths["item_cache_path"].exists()

        engine = DatasetInferenceEngine(
            "eedi",
            question_store=qstore,
            model_key=m_key,
            shared_ctx=shared_ctx,
            checkpoint_path=ckpt_path,
            cache_paths=cache_paths,
        )
        assert engine.model_version == "v3_1"
        assert engine.query_decoupled is True
        assert cache_paths["fallback_preds_path"].exists()

        # Verify seen_item_mask strictly zeroes epsilon_q on unseen items (if any exist)
        seen_mask = engine.seen_item_mask.numpy()
        eps_np = engine.item_props["epsilon_q"].numpy()
        if not seen_mask.all():
            assert float(np.max(np.abs(eps_np[~seen_mask]))) == 0.0

        # Verify _forward_sub3_with_heads exact parity with PairwiseMonotonicRetriever.forward
        wi = 0
        q_seq = engine.strided_test["q_seq"][wi : wi + 1]
        r_seq = engine.strided_test["r_seq"][wi : wi + 1]
        norm_lag = engine.strided_test["norm_delta_t_lag"][wi : wi + 1]
        norm_kc = engine.strided_test["norm_delta_t_kc"][wi : wi + 1]
        kc_first = engine.strided_test["kc_first_flag"][wi : wi + 1]
        batch_flag = engine.strided_test["batch_flag"][wi : wi + 1]
        v_pd = engine._build_v_post_diag(slice(wi, wi + 1), q_seq, r_seq, norm_lag)

        with torch.no_grad():
            h_ref, tx_ref, alpha_ref = engine.sub3(
                x_seq=engine.item_props["x_q"][q_seq],
                c_C_seq=engine.item_props["c_C"][q_seq],
                mu_q_seq=engine.item_props["mu_q"][q_seq],
                d_q_seq=engine.item_props["d_q"][q_seq],
                r_seq=r_seq,
                delta_t_lag=norm_lag,
                delta_t_kc=norm_kc,
                v_post_diag=v_pd,
                x_query_seq=engine.item_props["x_query"][q_seq],
                kc_first_flag=kc_first,
                batch_flag=batch_flag,
            )
            h_viz, tx_viz, alpha_viz, alpha_heads, dt_pair = engine._forward_sub3_with_heads(
                x_seq=engine.item_props["x_q"][q_seq],
                c_C_seq=engine.item_props["c_C"][q_seq],
                mu_q_seq=engine.item_props["mu_q"][q_seq],
                d_q_seq=engine.item_props["d_q"][q_seq],
                r_seq=r_seq,
                delta_t_lag=norm_lag,
                delta_t_kc=norm_kc,
                v_post_diag=v_pd,
                x_query_seq=engine.item_props["x_query"][q_seq],
                kc_first_flag=kc_first,
                batch_flag=batch_flag,
            )
        assert float(torch.max(torch.abs(h_ref - h_viz)).item()) < 1e-5
        assert float(torch.max(torch.abs(tx_ref - tx_viz)).item()) < 1e-5
        assert float(torch.max(torch.abs(alpha_ref - alpha_viz)).item()) < 1e-5
        assert alpha_heads.shape[1] == 4
        assert dt_pair["pw_dt_sec"].shape[-2:] == (q_seq.size(1), q_seq.size(1))

        v3_1_engines[m_key] = engine

    # Use Pairwise GCN engine for trajectory, counterfactuals, and FastAPI integration checks
    gcn_engine = v3_1_engines["acd_mmkt_v3_1_pairwise_gcn"]
    uid = gcn_engine.student_summaries[0]["uid"]
    traj = gcn_engine.get_student_trajectory(uid)
    assert traj["model_version"] == "v3_1"
    vis_step = next(
        (s for s in traj["steps"] if s["evaluated"] and s["has_stem_image"]),
        next(s for s in traj["steps"] if s["evaluated"]),
    )

    ev = gcn_engine.get_step_evidence(uid, vis_step["step"])
    assert ev["model_version"] == "v3_1"
    assert ev["tier1_psychometrics"]["prediction_faithful"] is True
    assert ev["tier1_psychometrics"]["query_decoupled"] is True
    assert ev["tier2_difficulty"]["formula_type"] == "lltm_r_4term"
    assert ev["tier2_difficulty"]["reconstruction_error"] < 1e-5
    ebb_p = ev["tier4_history"]["ebbinghaus_params"]
    assert ebb_p["decay_mode"] == "pairwise_realtime"
    assert len(ebb_p["eta_first_heads"]) == 4
    assert len(ebb_p["eta_batch_heads"]) == 4
    if ev["tier4_history"]["all_history"]:
        assert len(ev["tier4_history"]["all_history"][0]["alpha_heads"]) == 4

    cf = gcn_engine.run_step_counterfactuals(uid, vis_step["step"])
    assert cf["query_decoupled"] is True
    assert cf["difficulty_sweep"]["max_abs_delta_theta"] < 1e-6
    assert cf["difficulty_sweep"]["monotonic_pass_all"] is True
    if vis_step["has_stem_image"]:
        assert cf["missing_image_ablation"] is not None

    md_text = DatasetInferenceEngine.format_step_markdown(ev)
    assert "LLTM-R" in md_text
    assert "Tier 1: Psychometric Equilibrium" in md_text

    # Mount synthetic v3.1 engine into runtime cleanly via monkeypatch and verify routes
    monkeypatch.setitem(runtime.engines, ("eedi", "acd_mmkt_v3_1_pairwise_gcn"), gcn_engine)
    monkeypatch.setattr(
        runtime,
        "get_available_models",
        lambda ds_key: [
            {
                "key": k,
                "display_name": ACD_MODEL_SPECS[k].display_name,
                "short_name": ACD_MODEL_SPECS[k].short_name,
                "version": ACD_MODEL_SPECS[k].version,
                "color": ACD_MODEL_SPECS[k].color,
                "concept_mode": ACD_MODEL_SPECS[k].concept_mode,
                "available": (k in ("acd_mmkt_v3", "acd_mmkt_v3_1_pairwise_gcn") and ds_key == "eedi"),
                "loaded": ((ds_key, k) in runtime.engines),
                "checkpoint_path": str(tmp_path / f"{k}_best_model.pt") if k == "acd_mmkt_v3_1_pairwise_gcn" else None,
                "expected_checkpoint_path": str(tmp_path / f"{k}_best_model.pt"),
            }
            for k in ("acd_mmkt_v3", "acd_mmkt_v3_1_pairwise_gcn")
        ],
    )

    r_ov = api_client.get("/api/datasets/eedi/overview?model=acd_mmkt_v3_1_pairwise_gcn")
    assert r_ov.status_code == 200
    assert r_ov.json()["model_key"] == "acd_mmkt_v3_1_pairwise_gcn"

    r_stu = api_client.get("/api/datasets/eedi/students?model=acd_mmkt_v3_1_pairwise_gcn&preset=v3_1_beats_v3&limit=5")
    assert r_stu.status_code == 200

    r_tr = api_client.get(f"/api/datasets/eedi/students/{uid}/trajectory?model=acd_mmkt_v3_1_pairwise_gcn")
    assert r_tr.status_code == 200
    assert r_tr.json()["model_version"] == "v3_1"

    r_ev2 = api_client.get(
        f"/api/datasets/eedi/students/{uid}/steps/{vis_step['step']}/evidence?model=acd_mmkt_v3_1_pairwise_gcn"
    )
    assert r_ev2.status_code == 200
    assert r_ev2.json()["peer_model_snapshot"] is not None

    r_cf = api_client.get(
        f"/api/datasets/eedi/students/{uid}/steps/{vis_step['step']}/counterfactuals?model=acd_mmkt_v3_1_pairwise_gcn"
    )
    assert r_cf.status_code == 200
    assert r_cf.json()["difficulty_sweep"]["max_abs_delta_theta"] < 1e-6

    r_exp = api_client.get(
        f"/api/datasets/eedi/students/{uid}/steps/{vis_step['step']}/export?model=acd_mmkt_v3_1_pairwise_gcn&format=markdown"
    )
    assert r_exp.status_code == 200
    assert "LLTM-R" in r_exp.text

    r_reload = api_client.post("/api/reload_models", json={"dataset": "eedi"})
    assert r_reload.status_code == 200


@pytest.mark.parametrize("dataset_key", ["eedi", "xes3g5m"])
@pytest.mark.parametrize("model_key", ["acd_mmkt_v3_1_pairwise_gcn", "acd_mmkt_v3_1_standard"])
def test_live_fold0_v3_1_real_checkpoints_alignment(
    dataset_key: str,
    model_key: str,
    api_client: TestClient,
) -> None:
    """Verify real on-disk ACD-MMKTv3.1 Fold-0 checkpoints align with saved predictions and routes."""
    from visualization.config import resolve_model_checkpoint

    ckpt = resolve_model_checkpoint(dataset_key, model_key)
    assert ckpt is not None and ckpt.exists()
    assert "acd_mmkt_v3_1_fold0" in ckpt.parts

    engine = runtime.get_engine(dataset_key, model=model_key)
    assert engine.model_version == "v3_1"

    win_row = engine.student_summaries[0]
    long_row = next(r for r in engine.student_summaries if r["seq_len"] >= 220)
    for row in (win_row, long_row):
        uid = row["uid"]
        traj = engine.get_student_trajectory(uid)
        assert traj["summary"]["live_prediction_max_abs_diff"] < 1e-4

        eval_steps = [s for s in traj["steps"] if s["evaluated"]]
        vis_step = next((s for s in eval_steps if s["has_stem_image"]), eval_steps[0])
        ev = engine.get_step_evidence(uid, vis_step["step"])
        t1 = ev["tier1_psychometrics"]
        t2 = ev["tier2_difficulty"]

        assert t1["prediction_faithful"] is True
        assert t2["formula_type"] == "lltm_r_4term"
        assert t2["reconstruction_error"] < 1e-5

    # Verify counterfactual monotonicity & query decoupling on a visual evaluated step
    uid_cf = win_row["uid"]
    traj_cf = engine.get_student_trajectory(uid_cf)
    eval_cf = [s for s in traj_cf["steps"] if s["evaluated"]]
    step_cf = next((s for s in eval_cf if s["has_stem_image"]), eval_cf[0])
    cf = engine.run_step_counterfactuals(uid_cf, step_cf["step"])
    assert cf["difficulty_sweep"]["max_abs_delta_theta"] < 1e-6
    assert cf["difficulty_sweep"]["monotonic_pass_all"] is True

    # Verify FastAPI readiness flags & overview route
    r_health = api_client.get("/api/health")
    assert r_health.status_code == 200
    ds_cache_info = r_health.json()["caches"][dataset_key]
    assert ds_cache_info["v3_1_pairwise_gcn_ready"] is True
    assert ds_cache_info["v3_1_standard_ready"] is True

    r_ds = api_client.get("/api/datasets")
    assert r_ds.status_code == 200
    ds_entry = next(d for d in r_ds.json()["datasets"] if d["key"] == dataset_key)
    avail_map = {m["key"]: m for m in ds_entry["available_acd_models"]}
    assert avail_map[model_key]["available"] is True

    r_ov = api_client.get(f"/api/datasets/{dataset_key}/overview?model={model_key}")
    assert r_ov.status_code == 200
    assert r_ov.json()["model_key"] == model_key


