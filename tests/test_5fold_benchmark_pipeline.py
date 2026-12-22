"""
Comprehensive Test Suite for the Unified 5-Fold Benchmark Pipeline:
  - 8 Official pyKT Baselines (DKT, DKVMN, SAKT, DeepIRT, AKT, simpleKT, QIKT, SAINT)
  - ACD-MMKTv3.2 without epsilon_q (multimodal & non-multimodal Stage-1-only)
  - Official pyKT 5-Fold ASSISTments Preprocessing + Split-Aligned Adapter (2009, 2012, 2017)
  - 1-to-1 Test Alignment, Strict Causal Anti-Leakage, Master Orchestrator, & Colab Notebook
"""

import ast
import json
import os
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.data.assistments_dataset import get_assistments_dataloaders, load_assistments_static_item_bank
from src.data.assistments_preprocessor import preprocess_assistments_dataset
from src.data.pykt_dataset import get_pykt_dataloaders, infer_max_concepts
from src.evaluation.pykt_evaluator import PyKTEvaluator
from src.models.baselines.pykt_models import (
    PYKT_QUE_LEVEL_MODELS,
    SUPPORTED_PYKT_MODELS,
    init_pykt_baseline,
)
from src.models.mmkt.acd_mmkt_v3_2 import ACDMMKTv3_2
from src.training.acd_v3_2_trainer import ACDMMKTv3_2Trainer
from src.training.losses import ACDMMKTv3_2Loss
from src.training.pykt_trainer import PyKTTrainer


def _tiny_model_config(num_c: int = 12, num_q: int = 18, max_concepts: int = 2, seq_len: int = 16) -> dict:
    return {
        "num_c": num_c,
        "num_q": num_q,
        "max_concepts": max_concepts,
        "seq_len": seq_len,
        "emb_size": 16,
        "dim_s": 16,
        "size_m": 6,
        "d_model": 16,
        "d_ff": 32,
        "n_blocks": 1,
        "num_attn_heads": 2,
        "num_en": 1,
        "final_fc_dim": 32,
        "dropout": 0.1,
        "use_pid": True,
        "l2": 1e-5,
        "separate_qa": False,
        "emb_type": "qid",
    }


def _make_synthetic_assist_2009_csv(path: str, n_students: int = 12, seq_len: int = 14) -> None:
    """Create a synthetic ASSISTments 2009 CSV compatible with pykt.assist2009_preprocess."""
    rng = np.random.default_rng(2009)
    rows = []
    order_id = 1
    for sid in range(1, n_students + 1):
        for step in range(seq_len):
            prob_id = int(rng.integers(100, 112))
            skill_id = 1 + (prob_id % 5)
            correct = int(rng.integers(0, 2))
            rows.append(
                {
                    "order_id": order_id,
                    "assignment_id": 1,
                    "user_id": 1000 + sid,
                    "assistment_id": prob_id,
                    "problem_id": prob_id,
                    "original": 1,
                    "correct": correct,
                    "attempt_count": 1,
                    "ms_first_response": 1000,
                    "tutor_mode": "tutor",
                    "answer_type": "choose_1",
                    "sequence_id": 1,
                    "student_class_id": 1,
                    "position": step,
                    "type": "MasterySection",
                    "base_sequence_id": 1,
                    "skill_id": skill_id,
                    "skill_name": f"skill_{skill_id}",
                    "teacher_id": 1,
                    "school_id": 1,
                    "hint_count": 0,
                    "hint_total": 0,
                    "overlap_time": 1000,
                    "template_id": 1,
                    "answer_id": 1,
                    "answer_text": "A",
                    "first_action": 0,
                    "bottom_hint": 0,
                    "opportunity": step + 1,
                    "opportunity_original": step + 1,
                }
            )
            order_id += 1
    pd.DataFrame(rows).to_csv(path, index=False)


def _make_synthetic_assist_2012_csv(path: str, n_students: int = 12, seq_len: int = 14) -> None:
    """Create a synthetic ASSISTments 2012 CSV compatible with pykt.assist2012_preprocess."""
    rng = np.random.default_rng(2012)
    rows = []
    base_ts = pd.Timestamp("2012-09-01 08:00:00")
    order_id = 1
    for sid in range(1, n_students + 1):
        for step in range(seq_len):
            prob_id = int(rng.integers(200, 212))
            skill_id = 1 + (prob_id % 5)
            correct = float(rng.integers(0, 2))
            ts_str = (base_ts + pd.Timedelta(seconds=step * 90 + sid * 10)).strftime("%Y-%m-%d %H:%M:%S")
            rows.append(
                {
                    "problem_log_id": order_id,
                    "skill": f"skill_{skill_id}",
                    "skill_id": skill_id,
                    "problem_id": prob_id,
                    "user_id": 2000 + sid,
                    "assignment_id": 1,
                    "assistment_id": prob_id,
                    "start_time": ts_str,
                    "end_time": ts_str,
                    "problem_type": "choose_1",
                    "original": 1,
                    "correct": correct,
                    "bottom_hint": 0,
                    "hint_count": 0,
                    "actions": "",
                    "attempt_count": 1,
                    "ms_first_response": 1000,
                    "tutor_mode": "tutor",
                    "sequence_id": 1,
                    "student_class_id": 1,
                    "position": step,
                    "problem_set_type": "Linear",
                    "base_sequence_id": 1,
                    "list_skills": str(skill_id),
                    "list_skill_ids": str(skill_id),
                    "teacher_id": 1,
                    "school_id": 1,
                    "overlap_time": 1000,
                    "template_id": 1,
                    "answer_id": 1,
                    "answer_text": "A",
                    "first_action": 0,
                    "problemlogid": order_id,
                    "average_confidence(FRUSTRATED)": 0.1,
                    "average_confidence(CONFUSED)": 0.1,
                    "average_confidence(CONCENTRATING)": 0.8,
                    "average_confidence(BORED)": 0.1,
                }
            )
            order_id += 1
    pd.DataFrame(rows).to_csv(path, index=False)


def _make_synthetic_assist_2017_csv(path: str, n_students: int = 12, seq_len: int = 14) -> None:
    """Create a synthetic ASSISTments 2017 CSV compatible with pykt.assist2017_preprocess."""
    rng = np.random.default_rng(2017)
    rows = []
    start_unix = 1_500_000_000
    for sid in range(1, n_students + 1):
        for step in range(seq_len):
            prob_id = int(rng.integers(300, 312))
            skill_name = f"skill_{1 + (prob_id % 5)}"
            correct = int(rng.integers(0, 2))
            rows.append(
                {
                    "studentId": 3000 + sid,
                    "problemId": prob_id,
                    "skill": skill_name,
                    "correct": correct,
                    "startTime": start_unix + step * 120,
                    "timeTaken": 15.5,
                    "attemptCount": 1,
                }
            )
    pd.DataFrame(rows).to_csv(path, index=False)


def test_all_8_pykt_models_native_instantiation():
    """Verify every baseline resolves to an official pykt.models class."""
    cfg = _tiny_model_config()
    device = torch.device("cpu")
    for m_name in SUPPORTED_PYKT_MODELS:
        model = init_pykt_baseline(m_name, cfg, device=device)
        assert isinstance(model, nn.Module)
        assert type(model).__module__.startswith("pykt.models"), (
            f"{m_name} must originate directly from pykt.models, got {type(model).__module__}"
        )


@pytest.mark.parametrize("model_name", list(SUPPORTED_PYKT_MODELS))
def test_pykt_trainer_single_epoch_all_8_models(tmp_path, model_name):
    """Run a 1-epoch train/val/checkpoint pass for every pyKT model architecture."""
    torch.manual_seed(42)
    cfg = _tiny_model_config(num_c=8, num_q=10, max_concepts=2, seq_len=10)
    B, T = 6, 8

    if model_name in PYKT_QUE_LEVEL_MODELS:
        qseqs = torch.randint(0, 10, (B, T - 1))
        cseqs = torch.randint(0, 8, (B, T - 1, 2))
        rseqs = torch.randint(0, 2, (B, T - 1))
        shft_q = torch.randint(0, 10, (B, T - 1))
        shft_c = torch.randint(0, 8, (B, T - 1, 2))
        shft_r = torch.randint(0, 2, (B, T - 1))
        masks = torch.ones((B, T - 1), dtype=torch.float32)
        smasks = torch.ones((B, T - 1), dtype=torch.float32)

        class _DictDS(torch.utils.data.Dataset):
            def __len__(self):
                return B

            def __getitem__(self, idx):
                return {
                    "qseqs": qseqs[idx],
                    "cseqs": cseqs[idx],
                    "rseqs": rseqs[idx],
                    "shft_qseqs": shft_q[idx],
                    "shft_cseqs": shft_c[idx],
                    "shft_rseqs": shft_r[idx],
                    "masks": masks[idx],
                    "smasks": smasks[idx],
                }

        loader = DataLoader(_DictDS(), batch_size=3, shuffle=False)
    else:
        cseqs = torch.randint(0, 8, (B, T - 1))
        rseqs = torch.randint(0, 2, (B, T - 1))
        shft_c = torch.randint(0, 8, (B, T - 1))
        shft_r = torch.randint(0, 2, (B, T - 1))
        qseqs = torch.randint(0, 10, (B, T - 1))
        shft_q = torch.randint(0, 10, (B, T - 1))
        masks = torch.ones((B, T - 1), dtype=torch.bool)
        smasks = torch.ones((B, T - 1), dtype=torch.bool)

        class _KCDictDS(torch.utils.data.Dataset):
            def __len__(self):
                return B

            def __getitem__(self, idx):
                return {
                    "qseqs": qseqs[idx],
                    "cseqs": cseqs[idx],
                    "rseqs": rseqs[idx],
                    "shft_qseqs": shft_q[idx],
                    "shft_cseqs": shft_c[idx],
                    "shft_rseqs": shft_r[idx],
                    "masks": masks[idx],
                    "smasks": smasks[idx],
                }

        loader = DataLoader(_KCDictDS(), batch_size=3, shuffle=False)

    train_cfg = {
        "num_epochs": 1,
        "lr": 1e-3,
        "weight_decay": 0.0,
        "patience": 2,
        "max_grad_norm": 1.0,
        "save_dir": str(tmp_path),
    }
    trainer = PyKTTrainer(
        model_name=model_name,
        model_config=cfg,
        train_config=train_cfg,
        fold=0,
        device=torch.device("cpu"),
    )
    res = trainer.fit(loader, loader)
    assert np.isfinite(res["best_val_auc"])
    assert os.path.exists(res["checkpoint_path"])


def _build_synthetic_acd_batch(use_multimodal: bool, num_q: int = 16, num_kcs: int = 6, B: int = 4, L: int = 10):
    rng = torch.Generator().manual_seed(7)
    q_seq = torch.randint(1, num_q, (B, L), generator=rng)
    r_seq = torch.randint(0, 2, (B, L), generator=rng)
    seq_mask = torch.ones((B, L), dtype=torch.bool)
    loss_mask = torch.ones((B, L), dtype=torch.bool)
    loss_mask[:, 0] = False

    q_leaf = torch.randint(0, num_kcs, (num_q, 2), generator=rng)
    q_kc_mask = torch.zeros((num_q, 2), dtype=torch.bool)
    q_kc_mask[:, 0] = True
    mod_masks = torch.ones((num_q, 3), dtype=torch.float32)
    if use_multimodal:
        mod_masks[::2, 0] = 0.0

    batch = {
        "q_seq": q_seq,
        "r_seq": r_seq,
        "seq_mask": seq_mask,
        "loss_mask": loss_mask,
        "eval_mask": loss_mask.clone(),
        "norm_delta_t_lag": torch.rand((B, L), generator=rng) * 0.5,
        "norm_delta_t_kc": torch.rand((B, L), generator=rng) * 0.5,
        "kc_first_flag": (torch.rand((B, L), generator=rng) < 0.25).float(),
        "batch_flag": (torch.rand((B, L), generator=rng) < 0.5).float(),
        "modality_masks": mod_masks[q_seq].clone(),
    }
    bank = {
        "question_leaf_kcs": q_leaf,
        "question_kc_mask": q_kc_mask,
        "modality_masks": mod_masks,
        "question_static_ctx": torch.rand((num_q, 15), generator=rng),
        "mu_concept_folds": torch.zeros((5, num_q)),
        "num_kcs": num_kcs,
    }
    if use_multimodal:
        m_patch = torch.zeros((num_q, 16), dtype=torch.float32)
        m_patch[:, 12:] = -1e9
        bank["acd_E_txt_q"] = torch.randn((num_q, 8, 16), generator=rng).half()
        bank["acd_mask_txt_q"] = torch.ones((num_q, 8), dtype=torch.bool)
        bank["acd_E_img_q"] = torch.randn((num_q, 16, 16), generator=rng).half()
        bank["acd_E_txt_s"] = torch.randn((num_q, 8, 16), generator=rng).half()
        bank["acd_mask_txt_s"] = torch.ones((num_q, 8), dtype=torch.bool)
        bank["acd_E_img_s"] = torch.randn((num_q, 16, 16), generator=rng).half()
        bank["acd_kc_init_emb"] = torch.randn((num_kcs, 16), generator=rng)
        bank["M_patch_q"] = m_patch
    return batch, bank


class _ACDSeqDataset(torch.utils.data.Dataset):
    def __init__(self, batch: dict):
        self.batch = batch
        self.n = batch["q_seq"].size(0)

    def __len__(self):
        return self.n

    def __getitem__(self, idx: int):
        return {k: v[idx] for k, v in self.batch.items()}


@pytest.mark.parametrize("use_multimodal", [True, False])
def test_acd_mmkt_v3_2_no_epsilon_q_and_stage1_only(tmp_path, use_multimodal):
    """
    Verify ACD-MMKTv3.2 without epsilon_q:
      - item_diff_residual is None
      - epsilon_q == 0 identically
      - loss_eps == 0.0 when lambda_epsilon == 0.0
      - 1-epoch ACDMMKTv3_2Trainer with stage2_epochs=0 skips Stage 2 cleanly.
    """
    num_q = 16
    batch, bank = _build_synthetic_acd_batch(use_multimodal=use_multimodal, num_q=num_q)
    model = ACDMMKTv3_2(
        static_item_bank=bank,
        d_raw_txt=16,
        d_raw_img=16,
        d_model=16,
        num_heads=2,
        max_seq_len=12,
        dropout=0.1,
        p_drop=0.15 if use_multimodal else 0.0,
        use_solution=use_multimodal,
        use_visual=use_multimodal,
        use_lltm_r_residual=False,
        post_diag_mode="none",
        use_multimodal=use_multimodal,
        use_3pl_guessing=False,
    )
    assert model.sub2.item_diff_residual is None

    n_q = torch.full((num_q,), 20, dtype=torch.int64)
    d_q = torch.full((num_q,), 0.35)
    mu_concept_prior = torch.zeros(num_q)

    out = model(batch, mu_concept_prior=mu_concept_prior)
    assert torch.all(out["epsilon_q"] == 0.0)

    criterion = ACDMMKTv3_2Loss(
        beta_d_stage1=0.10 if use_multimodal else 0.0,
        lambda_sparse=0.005 if use_multimodal else 0.0,
        lambda_epsilon=0.0,
    )
    loss_total, loss_metrics = criterion(
        out,
        batch["r_seq"],
        batch["loss_mask"],
        n_q_all=n_q,
        d_q_all=d_q,
        q_seq=batch["q_seq"],
    )
    assert float(loss_metrics["loss_eps"]) == 0.0
    assert torch.isfinite(loss_total)
    loss_total.backward()

    loader = DataLoader(_ACDSeqDataset(batch), batch_size=2, shuffle=False)
    trainer = ACDMMKTv3_2Trainer(
        model=model,
        train_loader=loader,
        val_loader=loader,
        d_q=d_q if use_multimodal else None,
        test_loader=loader,
        n_q=n_q,
        mu_concept_prior=mu_concept_prior,
        device="cpu",
        precision="fp32",
        save_dir=str(tmp_path),
        stage1_patience=5,
        stage2_patience=0,
        beta_d_stage1=0.10 if use_multimodal else 0.0,
        lambda_sparse=0.005 if use_multimodal else 0.0,
        lambda_epsilon=0.0,
    )
    fit_res = trainer.train(stage1_epochs=1, stage2_epochs=0)
    assert os.path.exists(os.path.join(str(tmp_path), "best_model.pt"))
    assert "stage1" in fit_res and fit_res.get("stage2", {}).get("skipped") is True
    assert 0.0 <= fit_res["stage1"]["best_val_auc"] <= 1.0


@pytest.mark.parametrize("dataset_name", ["assist2009", "assist2012", "assist2017"])
def test_assistments_preprocessing_split_alignment_and_8_models_eval(tmp_path, dataset_name):
    """
    End-to-end verification on synthetic ASSISTments 2009/2012/2017 CSVs:
      1. Official pykt.preprocess generates 5-fold train/valid + 20% test CSVs.
      2. Disjoint student UIDs across train/valid vs test.
      3. Leak-free Empirical Bayes priors & exact 1-to-1 test target count match
         between PyKTEvaluator and TabularACDDataset.
      4. All 8 official pyKT models produce valid predictions without future leakage.
    """
    raw_csv = str(tmp_path / f"{dataset_name}.csv")
    if dataset_name == "assist2009":
        _make_synthetic_assist_2009_csv(raw_csv, n_students=15, seq_len=14)
    elif dataset_name == "assist2012":
        _make_synthetic_assist_2012_csv(raw_csv, n_students=15, seq_len=14)
    else:
        _make_synthetic_assist_2017_csv(raw_csv, n_students=15, seq_len=14)

    out_root = str(tmp_path / f"processed_{dataset_name}")
    meta = preprocess_assistments_dataset(
        dataset_name=dataset_name,
        raw_csv_path=raw_csv,
        output_root=out_root,
        min_seq_len=3,
        maxlen=10,
        test_stride=5,
        force=True,
    )

    pykt_dir = os.path.join(out_root, "pykt")
    acd_dir = os.path.join(out_root, "acd_v3")
    for fname in (
        "train_valid.csv",
        "train_valid_sequences.csv",
        "test.csv",
        "test_window_sequences.csv",
        "train_valid_sequences_quelevel.csv",
        "test_quelevel.csv",
        "keyid2idx.json",
        "data_config.json",
    ):
        assert os.path.exists(os.path.join(pykt_dir, fname)), f"Missing {fname} for {dataset_name}"

    tv_df = pd.read_csv(os.path.join(pykt_dir, "train_valid.csv"))
    te_df = pd.read_csv(os.path.join(pykt_dir, "test.csv"))
    assert set(tv_df["fold"].unique().tolist()).issubset({0, 1, 2, 3, 4})
    assert len(set(tv_df["uid"]).intersection(set(te_df["uid"]))) == 0

    # Verify exact 1-to-1 target alignment between TabularACDDataset and PyKTEvaluator
    _, _, test_loader, bank = get_assistments_dataloaders(
        data_dir=acd_dir,
        val_fold=0,
        batch_size=8,
        test_batch_size=8,
    )
    acd_targets = []
    for batch in test_loader:
        mask = batch["eval_mask"]
        acd_targets.extend(batch["r_seq"][mask].numpy().astype(np.int64).tolist())

    evaluator = PyKTEvaluator(
        raw_data_dir=pykt_dir,
        test_csv_path=os.path.join(pykt_dir, "test.csv"),
        processed_dir=acd_dir,
        dataset_key=dataset_name,
        expected_eval_count=meta["test_eval_interactions"],
        test_stride=5,
        train_valid_csv_path=os.path.join(pykt_dir, "train_valid_sequences.csv"),
        device=torch.device("cpu"),
    )
    assert len(acd_targets) == len(evaluator.ground_truth_targets)
    assert np.array_equal(np.array(acd_targets), evaluator.ground_truth_targets)

    # Check DataLoaders and evaluate all 8 pyKT models on 1 fold
    num_c = int(meta["num_kcs"])
    num_q = int(meta["num_questions"])
    max_concepts = infer_max_concepts(os.path.join(pykt_dir, "train_valid_sequences_quelevel.csv"))

    if dataset_name == "assist2017":
        tr_l, va_l = get_pykt_dataloaders(
            raw_data_dir=pykt_dir,
            fold=0,
            batch_size=8,
            model_name="dkt",
            num_c=num_c,
            max_concepts=max_concepts,
            maxlen=10,
        )
        assert len(tr_l) > 0 and len(va_l) > 0

    if dataset_name == "assist2009":
        for m_name in SUPPORTED_PYKT_MODELS:
            model_cfg = {
                "num_c": num_c,
                "num_q": num_q,
                "max_concepts": max_concepts,
                "seq_len": 10,
                "emb_size": 16,
                "dim_s": 16,
                "size_m": 6,
                "d_model": 16,
                "d_ff": 32,
                "n_blocks": 1,
                "num_attn_heads": 2,
                "num_en": 1,
                "final_fc_dim": 32,
                "dropout": 0.1,
                "use_pid": True,
                "l2": 1e-5,
                "separate_qa": False,
                "emb_type": "qid",
            }
            tr_loader, va_loader = get_pykt_dataloaders(
                raw_data_dir=pykt_dir,
                fold=0,
                batch_size=8,
                model_name=m_name,
                num_c=num_c,
                max_concepts=max_concepts,
                maxlen=10,
            )
            assert len(tr_loader) > 0 and len(va_loader) > 0
            model = init_pykt_baseline(m_name, model_cfg, device=torch.device("cpu"))
            preds = evaluator.predict_model(model, m_name)
            assert len(preds) == len(evaluator.ground_truth_targets)
            assert np.isfinite(preds).all()
            assert (preds >= 0.0).all() and (preds <= 1.0).all()

            # Causal anti-leakage verification: flip responses for step >= 1 on student 0
            # and verify prediction for step 1 (preds[0]) is invariant.
            orig_students = evaluator.test_students
            flipped_students = [
                {
                    "uid": st["uid"],
                    "all_questions": [dict(q) for q in st["all_questions"]],
                    "eval_questions": [],
                }
                for st in orig_students
            ]
            for st in flipped_students:
                st["eval_questions"] = st["all_questions"][1:] if len(st["all_questions"]) > 1 else []
            for q in flipped_students[0]["all_questions"][1:]:
                q["response"] = 1 - int(q["response"])
            orig_first = int(orig_students[0]["all_questions"][1]["response"])
            try:
                evaluator.test_students = flipped_students
                preds_flipped = evaluator.predict_model(model, m_name)
            finally:
                evaluator.test_students = orig_students
            assert abs(float(preds[0]) - float(preds_flipped[0])) < 1e-5, (
                f"Anti-leakage check failed for {m_name}: "
                f"orig={preds[0]:.6f}, flipped={preds_flipped[0]:.6f} (orig_r={orig_first})"
            )


def test_benchmark_orchestrator_dry_run_and_colab_notebook_validity():
    """Verify master orchestrator --dry-run and parse-check the Colab notebook JSON & cells."""
    res = subprocess.run(
        [
            sys.executable,
            "scripts/run_5fold_benchmark_pipeline.py",
            "--datasets",
            "assist2009",
            "--models",
            "all",
            "--dry-run",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    out = res.stdout
    for expected in (
        "acd_mmkt_v3_2_no_eps",
        "dkt",
        "dkvmn",
        "sakt",
        "deep_irt",
        "akt",
        "simplekt",
        "qikt",
        "saint",
    ):
        assert expected in out

    nb_path = "notebooks/colab_5fold_benchmark_acd_v3_2_no_eps_and_pykt.ipynb"
    assert os.path.exists(nb_path)
    with open(nb_path, "r", encoding="utf-8") as f:
        nb = json.load(f)
    cells = nb.get("cells", [])
    code_cells = [c for c in cells if c.get("cell_type") == "code"]
    assert len(code_cells) == 12
    for idx, cell in enumerate(code_cells):
        src_lines = cell.get("source", [])
        clean_lines = [
            ln for ln in src_lines if not ln.lstrip().startswith(("!", "%"))
        ]
        ast.parse("".join(clean_lines), filename=f"{nb_path}:code_cell_{idx + 1}")

    # Verify Cells 6-11 stream subprocess output live into IPython stdout via run_live
    cell1_src = "".join(code_cells[0].get("source", []))
    assert "def run_live(" in cell1_src and "subprocess.Popen" in cell1_src
    for cell_num in (6, 7, 8, 9, 10, 11):
        c_src = "".join(code_cells[cell_num - 1].get("source", []))
        assert "run_live(" in c_src, f"Code cell {cell_num} must use run_live() for Colab streaming logs"
    for cell_num in (9, 10):
        c_src = "".join(code_cells[cell_num - 1].get("source", []))
        assert "subprocess.run(" not in c_src, f"Code cell {cell_num} must not use bare subprocess.run()"

    # Smoke-execute run_live extracted from Cell 1 against an unbuffered Python print
    import io
    from contextlib import redirect_stdout

    ns: dict = {}
    exec("import datetime, os, subprocess, sys, time\n" + cell1_src.split("if torch.cuda.is_available():")[0], ns)
    buf = io.StringIO()
    with redirect_stdout(buf):
        ns["run_live"]([sys.executable, "-c", "print('stream_ok_line_1'); print('stream_ok_line_2')"], title="SmokeLive")
    streamed = buf.getvalue()
    assert "stream_ok_line_1" in streamed and "stream_ok_line_2" in streamed
    assert "[DONE]" in streamed

    # Regression check: shared train_cfg paths for another dataset must never hijack assist2009/2012/2017
    from src.data.dataset_router import resolve_dataset_paths

    bad_train_cfg = {
        "checkpoint_dir": "outputs/checkpoints/pykt_baselines/xes3g5m",
        "output_report_dir": "outputs/reports/pykt_baselines/xes3g5m",
        "log_dir": "outputs/logs/pykt_baselines/xes3g5m",
    }
    for ds_key in ("assist2009", "assist2012", "assist2017", "eedi"):
        resolved = resolve_dataset_paths(
            dataset_key=ds_key,
            train_cfg=bad_train_cfg,
            model_family="pykt_baselines",
        )
        assert resolved["checkpoint_dir"] == f"outputs/checkpoints/pykt_baselines/{ds_key}"
        assert resolved["output_report_dir"] == f"outputs/reports/pykt_baselines/{ds_key}"
        assert resolved["log_dir"] == f"outputs/logs/pykt_baselines/{ds_key}"


@pytest.mark.parametrize("output_mode", ["an", "an_irt"])
def test_qikt_streaming_eval_exact_equivalence_with_predict_one_step(output_mode):
    """
    Verify that the O(1)-VRAM streaming `predict_qikt_all` produces mathematically identical
    predictions (< 1e-5) to native `QIKT.predict_one_step` across multi-concept trajectories
    and chunk boundaries (`chunk_len=4` over 11-step student sequences).
    """
    torch.manual_seed(123)
    num_q, num_c, max_c = 25, 10, 3
    model_cfg = {
        "num_q": num_q,
        "num_c": num_c,
        "max_concepts": max_c,
        "emb_size": 16,
        "dropout": 0.0,
        "emb_type": "iekt",
        "mlp_layer_num": 1,
        "output_mode": output_mode,
    }
    model = init_pykt_baseline("qikt", model_cfg, device=torch.device("cpu"))
    model.model.eval()

    # Construct 3 synthetic students of varying lengths (including > chunk_len)
    students = [
        {
            "uid": 1,
            "all_questions": [
                {"q_id": (i * 3) % num_q, "concepts": [i % num_c, (i + 2) % num_c], "response": i % 2}
                for i in range(11)
            ],
        },
        {
            "uid": 2,
            "all_questions": [
                {"q_id": (i * 5 + 1) % num_q, "concepts": [i % num_c], "response": (i + 1) % 2}
                for i in range(6)
            ],
        },
        {
            "uid": 3,
            "all_questions": [
                {"q_id": (i * 7 + 2) % num_q, "concepts": [0, 3, 7], "response": 1 if i % 3 == 0 else 0}
                for i in range(9)
            ],
        },
    ]
    for s in students:
        s["eval_questions"] = s["all_questions"][1:]

    ev = PyKTEvaluator.__new__(PyKTEvaluator)
    ev.device = torch.device("cpu")
    ev.test_students = students
    ev.expected_eval_count = sum(len(s["eval_questions"]) for s in students)
    ev.logger = PyKTEvaluator.__dict__.get("logger", None)

    streaming_preds = ev.predict_qikt_all(model, batch_size=2, chunk_len=4)

    # Reference predictions using native QIKT.predict_one_step directly on each full student
    ref_preds = []
    with torch.no_grad():
        for s in students:
            all_q = s["all_questions"]
            L = len(all_q)
            cq = torch.tensor([[q["q_id"] for q in all_q]], dtype=torch.long)
            cc = torch.full((1, L, max_c), -1, dtype=torch.long)
            for t, q in enumerate(all_q):
                for j, c_id in enumerate(q["concepts"]):
                    cc[0, t, j] = c_id
            cr = torch.tensor([[q["response"] for q in all_q]], dtype=torch.float32)
            dcur = {
                "qseqs": cq[:, :-1],
                "cseqs": cc[:, :-1, :],
                "rseqs": cr[:, :-1],
                "tseqs": torch.zeros_like(cq[:, :-1]),
                "shft_qseqs": cq[:, 1:],
                "shft_cseqs": cc[:, 1:, :],
                "shft_rseqs": cr[:, 1:],
                "shft_tseqs": torch.zeros_like(cq[:, 1:]),
                "masks": torch.ones_like(cq[:, :-1], dtype=torch.bool),
                "smasks": torch.ones_like(cq[:, :-1], dtype=torch.bool),
            }
            y = model.predict_one_step(dcur)[0].cpu().numpy()
            ref_preds.extend(y.tolist())

    ref_arr = np.asarray(ref_preds, dtype=np.float32)
    assert streaming_preds.shape == ref_arr.shape
    max_diff = float(np.max(np.abs(streaming_preds - ref_arr)))
    assert max_diff < 1e-5, f"Streaming QIKT mismatch for output_mode={output_mode}: max_diff={max_diff}"
