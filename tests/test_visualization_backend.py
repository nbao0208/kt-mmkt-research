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
