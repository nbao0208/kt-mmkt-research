"""
Unit and Integration Tests for Targeted Exp 3.3 Filtering & Phase 4 (`Eedi-Clean-v2` + Few-Shot).

Covers all 7 verification groups:
1. Selective OCR stem-text whiteout (`clean_stem_roi_with_ocr_mask`) preserves short diagram
   labels while removing multi-word stem prose and never merges options onto stem canvas.
2. Pure-text solution prompt & leakage audit (`build_pure_text_solution_prompt`,
   `audit_clean_v2_solutions`) catches visual leaks, catches answer contradictions,
   enforces pair (220, 812) identity, and checks 1-to-1 `token_to_word_s` alignment.
3. `FrozenVisionEncoder` supports native 14x14=196 patches and SigLIP (no `[CLS]` token)
   while keeping 7x7=49 CLIP pooling intact.
4. Leak-free Few-Shot & Cold-Start engine (`apply_few_shot_cold_start_mask` and
   `recompute_fold_priors_from_masked_train`) on both Eedi (3-level EB) and XES3G5M (2-level EB),
   confirming zero leakage from hidden interactions, exact K-cap, zero held-out epsilon at K=0,
   and zero gradient leakage on `AKTBaseline`.
5. Targeted `--opt-exp-ids` filtering in `v3_2_local_validation._model_checkpoint_catalog`.
6. Phase 4 orchestrator registry & CLI schedule (`build_exp4_1_specs`, `build_exp4_2_specs`,
   `resolve_phase4_schedule` — 6 runs for Exp 4.1, 60 runs for Exp 4.2 full grid).
7. Google Colab notebook JSON & Python AST validation on `notebooks/colab_phase4_multimodal_and_fewshot.ipynb`.
"""

import ast
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace
from typing import Dict

import numpy as np
from PIL import Image, ImageDraw
import pytest
import torch
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from scripts.run_colab_phase4_multimodal_proof import (
    build_exp4_1_specs,
    build_exp4_2_specs,
    resolve_phase4_schedule,
)
from src.data.eedi_clean_v2_builder import (
    audit_clean_v2_solutions,
    build_pure_text_solution_prompt,
    clean_stem_roi_with_ocr_mask,
    classify_ocr_box_as_stem_prose,
    format_clean_v2_text_s,
    strip_visual_placeholders_from_text,
)
from src.data.few_shot_cold_start import (
    apply_few_shot_cold_start_mask,
    recompute_fold_priors_from_masked_train,
    select_heldout_question_mask,
)
from src.encoders.vision_encoder import FrozenVisionEncoder, letterbox_image_and_mask
from src.evaluation.v3_2_local_validation import _model_checkpoint_catalog
from src.models.baselines.sota_kt_models import build_sota_baseline
from src.models.mmkt.acd_mmkt_v3_2 import ACDMMKTv3_2
from src.training.acd_v3_2_trainer import ACDMMKTv3_2Trainer


def _make_synthetic_bank(
    num_q: int = 30,
    num_kcs: int = 9,
    d_raw: int = 32,
    num_patches: int = 49,
) -> Dict[str, torch.Tensor]:
    g = torch.Generator().manual_seed(42)
    leaf_kcs = torch.randint(0, num_kcs, (num_q, 6), generator=g)
    kc_mask = torch.zeros((num_q, 6), dtype=torch.bool)
    kc_mask[:, 0] = True

    mod_masks = torch.ones((num_q, 3), dtype=torch.float32)
    mod_masks[::2, 0] = 0.0

    sctx = torch.zeros((num_q, 15), dtype=torch.float32)
    sctx[:, 0] = 1.0
    for q in range(num_q):
        sctx[q, 1 + (q % 3)] = 1.0  # L1 discipline one-hot for Eedi 3-level EB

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
        "question_static_ctx": sctx,
        "M_patch_q": torch.zeros((num_q, num_patches), dtype=torch.float32),
        "mu_concept_folds": torch.zeros((5, num_q)),
        "d_post_diag": 8,
    }


class _SyntheticSeqDs(Dataset):
    """Dataset mimicking Eedi/XES3G5M `.seq_data` structure for Exp 4.2 masking tests."""

    def __init__(self, seq_data: Dict[str, torch.Tensor], bank: Dict[str, torch.Tensor]):
        self.seq_data = seq_data
        self.loss_mask = seq_data["loss_mask"].clone()
        self.custom_eval_mask = seq_data["eval_mask"].clone()
        self.modality_masks = bank["modality_masks"]
        self.question_leaf_kcs = bank["question_leaf_kcs"]
        self.question_kc_mask = bank["question_kc_mask"]
        self.question_static_ctx = bank["question_static_ctx"]
        self.static_item_bank = dict(bank)
        self.n = int(seq_data["q_seq"].size(0))

    def __len__(self) -> int:
        return self.n

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        q_i = self.seq_data["q_seq"][idx]
        return {
            "q_seq": q_i,
            "r_seq": self.seq_data["r_seq"][idx],
            "seq_mask": self.seq_data["seq_mask"][idx],
            "loss_mask": self.loss_mask[idx],
            "eval_mask": self.custom_eval_mask[idx],
            "norm_delta_t_lag": self.seq_data["norm_delta_t_lag"][idx],
            "norm_delta_t_kc": self.seq_data["norm_delta_t_kc"][idx],
            "kc_first_flag": self.seq_data["kc_first_flag"][idx],
            "batch_flag": self.seq_data["batch_flag"][idx],
            "post_diag_vec": self.seq_data["post_diag_vec"][idx],
            "modality_masks": self.modality_masks[q_i],
            "context_start": self.seq_data["context_start"][idx],
        }


# ---------------------------------------------------------------------------
# 1. Selective OCR Stem-Text Whiteout & Label Preservation
# ---------------------------------------------------------------------------

def test_selective_ocr_stem_whiteout_preserves_diagram_labels():
    """Verify long prose OCR lines are erased while short diagram annotations stay intact."""
    slide = Image.new("RGB", (640, 480), (255, 255, 255))
    draw = ImageDraw.Draw(slide)
    # Top prose text box in STEM region: x in [80, 500], y in [60, 100]
    draw.rectangle([90, 68, 460, 92], fill=(0, 0, 0))
    # Diagram geometry in middle + short vertex label "A" & "5 cm": x in [200, 400], y in [160, 260]
    draw.polygon([(220, 250), (380, 250), (300, 170)], outline=(0, 0, 0), width=3)
    draw.rectangle([292, 148, 308, 165], fill=(0, 0, 0))  # stands for short label "A"

    layout_meta = {
        "layout_type": "horiz_below",
        "stem_bbox": [60, 55, 520, 280],
        "badges": {"A": {"x0": 70, "y0": 310, "x1": 110, "y1": 350}},
        "opt_bboxes": {"A": [60, 370, 140, 410]},
    }
    ocr_items = [
        {
            "text": "Calculate the missing angle",
            "bbox": [80 / 640.0, 60 / 480.0, 420 / 640.0, 40 / 480.0],
        },
        {
            "text": "A",
            "bbox": [290 / 640.0, 146 / 480.0, 20 / 640.0, 22 / 480.0],
        },
        {
            "text": "5 cm",
            "bbox": [260 / 640.0, 252 / 480.0, 40 / 640.0, 18 / 480.0],
        },
    ]

    assert classify_ocr_box_as_stem_prose("Calculate the missing angle", 0.15) is True
    assert classify_ocr_box_as_stem_prose("A", 0.45) is False
    assert classify_ocr_box_as_stem_prose("5 cm", 0.85) is False

    cleaned, stats = clean_stem_roi_with_ocr_mask(slide, layout_meta, ocr_items)
    assert stats["masked_ocr_boxes"] == 1
    assert stats["kept_ocr_boxes"] == 2
    assert stats["fallback_to_unmasked"] is False
    assert stats["ink_after"] > 0 and stats["ink_after"] < stats["ink_before"]

    # Resulting 224x224 14x14 letterbox mask has valid_patches > 0 and <= 196
    lb, mp, pv, _ = letterbox_image_and_mask(cleaned, target_size=224, grid_size=14)
    assert lb.size == (224, 224)
    assert mp.shape == (196,)
    assert pv.shape == (196,) and pv.any()


# ---------------------------------------------------------------------------
# 2. Pure-Text Solution Prompt & Leakage Audit
# ---------------------------------------------------------------------------

def test_pure_text_prompt_and_clean_v2_solution_audit():
    """Verify pure-text prompt omits visual summaries and audit_clean_v2_solutions enforces 0 leaks."""
    assert strip_visual_placeholders_from_text("[VISUAL_DIAGRAM_OPTION_A] Triangle XYZ") == "Triangle XYZ"

    ocr_rec = {
        "qid": 220,
        "stem_text": "What is the value of $x$ when $2x + 4 = 12$?",
        "options": {"A": "3", "B": "4", "C": "[VISUAL_DIAGRAM_OPTION_C] 5", "D": "6"},
        "text_q": "[DOMAIN: Algebra | TOPIC: Equations | SKILL: Linear Equations] Question: What is the value of $x$ when $2x + 4 = 12$? [SEP] Option A: 3",
        "stem_visual_summary": "SECRET_IMAGE_DESCRIPTION_SHOULD_NOT_APPEAR",
    }
    msgs = build_pure_text_solution_prompt(220, ocr_rec, canonical_answer_idx=1)
    joined_prompt = msgs[0]["content"] + "\n" + msgs[1]["content"]
    assert "SECRET_IMAGE_DESCRIPTION_SHOULD_NOT_APPEAR" not in joined_prompt
    assert "[VISUAL_DIAGRAM_OPTION" not in joined_prompt
    assert "Misconception Note" not in msgs[1]["content"]
    assert "Official Correct Option: (B) 4" in msgs[1]["content"]

    class _DummyTok:
        def encode(self, txt, add_special_tokens=True):
            return list(range(len(txt.split())))

    tok = _DummyTok()
    ts_clean = format_clean_v2_text_s("B", "4", "Subtract 4 from both sides to get $2x = 8$, so $x = 4$.", tok, max_len=160)
    assert "Misconception Note" not in ts_clean

    clean_records = {
        0: {"qid": 0, "correct_letter": "A", "steps": "Simple arithmetic gives 10.", "text_s": "Standard Answer: (A) 10 [SEP] Solution Steps: Simple arithmetic gives 10."},
        220: {"qid": 220, "correct_letter": "B", "steps": "Solve 2x=8 to obtain x=4.", "text_s": ts_clean},
    }
    audit_ok = audit_clean_v2_solutions(clean_records, tokenizer=tok)
    assert audit_ok["visual_leak_count"] == 0
    assert audit_ok["answer_contradiction_count"] == 0
    assert audit_ok["pair_220_812_identical"] is True
    assert audit_ok["num_items"] == 3  # 0, 220, and auto-synced 812

    leaky_records = {
        1: {"qid": 1, "correct_letter": "A", "steps": "Looking at the diagram in the image, option A matches.", "text_s": "Standard Answer: (A) 5 [SEP] Solution Steps: From the diagram shown above the answer is B."}
    }
    audit_bad = audit_clean_v2_solutions(leaky_records, tokenizer=tok)
    assert audit_bad["visual_leak_count"] == 1
    assert audit_bad["answer_contradiction_count"] == 1


# ---------------------------------------------------------------------------
# 3. FrozenVisionEncoder Native 196 Patches & SigLIP Branch
# ---------------------------------------------------------------------------

def test_frozen_vision_encoder_196_and_siglip_mode():
    """Verify FrozenVisionEncoder outputs [N, 196, H] at grid_size=14 for both CLIP and SigLIP."""
    class _DummyProc:
        def __call__(self, images, return_tensors="pt"):
            return {"pixel_values": torch.zeros((len(images), 3, 224, 224), dtype=torch.float32)}

    class _DummyCLIPModel(torch.nn.Module):
        def __init__(self, h=64):
            super().__init__()
            self.config = SimpleNamespace(hidden_size=h)
        def forward(self, pixel_values):
            B = pixel_values.size(0)
            return SimpleNamespace(last_hidden_state=torch.ones((B, 197, self.config.hidden_size)))

    class _DummySiglipModel(torch.nn.Module):
        def __init__(self, h=64):
            super().__init__()
            self.config = SimpleNamespace(hidden_size=h)
        def forward(self, pixel_values):
            B = pixel_values.size(0)
            return SimpleNamespace(
                last_hidden_state=torch.full((B, 196, self.config.hidden_size), 2.0),
                pooler_output=torch.full((B, self.config.hidden_size), 2.0),
            )

    imgs = [Image.new("RGB", (224, 224), (255, 255, 255)) for _ in range(3)]
    valid_196 = torch.ones((3, 196), dtype=torch.bool)
    valid_196[:, 100:] = False

    # CLIP branch without loading weights from HF
    clip_enc = FrozenVisionEncoder.__new__(FrozenVisionEncoder)
    clip_enc.model_name = "openai/clip-vit-base-patch16"
    clip_enc.is_siglip = False
    clip_enc.device = torch.device("cpu")
    clip_enc.processor = _DummyProc()
    clip_enc.model = _DummyCLIPModel(h=64)

    p196, cls_c, pool_c = clip_enc.encode_images(imgs, patch_valid_masks=valid_196, grid_size=14)
    p49, _, _ = clip_enc.encode_images(imgs, grid_size=7)
    assert p196.shape == (3, 196, 64) and cls_c.shape == (3, 64) and pool_c.shape == (3, 64)
    assert p49.shape == (3, 49, 64)

    # SigLIP branch (no [CLS] prefix token)
    sig_enc = FrozenVisionEncoder.__new__(FrozenVisionEncoder)
    sig_enc.model_name = "google/siglip-base-patch16-224"
    sig_enc.is_siglip = True
    sig_enc.device = torch.device("cpu")
    sig_enc.processor = _DummyProc()
    sig_enc.model = _DummySiglipModel(h=64)

    sp196, scls, spool = sig_enc.encode_images(imgs, patch_valid_masks=valid_196, grid_size=14)
    assert sp196.shape == (3, 196, 64) and scls.shape == (3, 64)
    assert torch.allclose(spool.float(), torch.full((3, 64), 2.0), atol=1e-3)


# ---------------------------------------------------------------------------
# 4. Leak-Free Cold-Start & Few-Shot Subsampler
# ---------------------------------------------------------------------------

def test_few_shot_cold_start_mask_leak_free_and_zero_eps(tmp_path):
    """Verify exact K-shot capping, zero leakage of hidden responses into priors, and |eps|_{K=0} == 0."""
    num_q, num_kcs, B, L = 30, 9, 10, 20
    bank = _make_synthetic_bank(num_q=num_q, num_kcs=num_kcs, d_raw=32)
    g = torch.Generator().manual_seed(99)

    def _make_seq(rows: int) -> Dict[str, torch.Tensor]:
        return {
            "q_seq": torch.randint(0, num_q, (rows, L), generator=g),
            "r_seq": torch.randint(0, 2, (rows, L), generator=g),
            "seq_mask": torch.ones((rows, L), dtype=torch.bool),
            "loss_mask": torch.cat([torch.zeros((rows, 1), dtype=torch.bool), torch.ones((rows, L - 1), dtype=torch.bool)], dim=1),
            "eval_mask": torch.cat([torch.zeros((rows, 1), dtype=torch.bool), torch.ones((rows, L - 1), dtype=torch.bool)], dim=1),
            "norm_delta_t_lag": torch.rand((rows, L), generator=g) * 0.5,
            "norm_delta_t_kc": torch.rand((rows, L), generator=g) * 0.5,
            "kc_first_flag": torch.zeros((rows, L), dtype=torch.float32),
            "batch_flag": torch.zeros((rows, L), dtype=torch.float32),
            "post_diag_vec": torch.randn((rows, L, 8), generator=g),
            "context_start": torch.zeros((rows,), dtype=torch.long),
            "uid_seq": torch.arange(rows, dtype=torch.long),
        }

    # Test K=5 leak-free invariance on both Eedi and XES3G5M EB hierarchies
    for ds_key in ("eedi", "xes3g5m"):
        tr_seq = _make_seq(B)
        va_seq = _make_seq(4)
        tr_seq_flipped = {k: v.clone() for k, v in tr_seq.items()}
        tr_ds_a = _SyntheticSeqDs(tr_seq, bank)
        va_ds_a = _SyntheticSeqDs(va_seq, bank)
        tr_load_a = DataLoader(tr_ds_a, batch_size=5, shuffle=False)
        va_load_a = DataLoader(va_ds_a, batch_size=4, shuffle=False)

        res_a = apply_few_shot_cold_start_mask(
            tr_load_a, va_load_a, bank, dataset_key=ds_key, holdout_ratio=0.15, max_train_interactions_per_heldout=5, seed=42
        )
        assert res_a["audit"]["max_heldout_train_count"] <= 5
        held_mask = res_a["heldout_q_mask"]
        assert not torch.from_numpy(held_mask)[va_ds_a.seq_data["q_seq"][va_ds_a.seq_data["seq_mask"]]].any()

        # Flip responses at ALL positions that got masked in Train -> priors must remain bit-identical
        tr_seq_flipped["r_seq"][~tr_ds_a.seq_data["seq_mask"]] = 1 - tr_seq_flipped["r_seq"][~tr_ds_a.seq_data["seq_mask"]]
        tr_ds_b = _SyntheticSeqDs(tr_seq_flipped, bank)
        va_ds_b = _SyntheticSeqDs({k: v.clone() for k, v in va_seq.items()}, bank)
        res_b = apply_few_shot_cold_start_mask(
            DataLoader(tr_ds_b, batch_size=5, shuffle=False),
            DataLoader(va_ds_b, batch_size=4, shuffle=False),
            bank,
            dataset_key=ds_key,
            holdout_ratio=0.15,
            max_train_interactions_per_heldout=5,
            seed=42,
        )
        assert torch.allclose(res_a["mu_concept_prior"], res_b["mu_concept_prior"], atol=1e-7)
        assert torch.allclose(res_a["d_q"], res_b["d_q"], atol=1e-7)
        assert torch.equal(res_a["n_q"], res_b["n_q"])

    # Test K=0 strict isolation on ACDMMKTv3_2 (epsilon_q[heldout] == 0.0 after Stage 2) and AKTBaseline
    tr_ds0 = _SyntheticSeqDs(_make_seq(B), bank)
    va_ds0 = _SyntheticSeqDs(_make_seq(4), bank)
    tr_l0 = DataLoader(tr_ds0, batch_size=5, shuffle=False)
    va_l0 = DataLoader(va_ds0, batch_size=4, shuffle=False)
    res0 = apply_few_shot_cold_start_mask(
        tr_l0, va_l0, bank, dataset_key="eedi", holdout_ratio=0.30, max_train_interactions_per_heldout=0, seed=42
    )
    assert res0["audit"]["max_heldout_train_count"] == 0
    assert float(res0["omega_q"][res0["heldout_q_mask"]].abs().max().item()) == 0.0

    m_lite = ACDMMKTv3_2(
        static_item_bank=bank, d_raw_txt=32, d_raw_img=32, d_model=32, num_heads=4, use_exercise_attn=False, dropout=0.0
    )
    trainer = ACDMMKTv3_2Trainer(
        model=m_lite,
        train_loader=tr_l0,
        val_loader=va_l0,
        test_loader=va_l0,
        d_q=res0["d_q"],
        n_q=res0["n_q"],
        mu_concept_prior=res0["mu_concept_prior"],
        device="cpu",
        save_dir=str(tmp_path / "k0_ckpt"),
    )
    trainer.train(stage1_epochs=1, stage2_epochs=1)
    eps_held = m_lite.sub2.item_diff_residual.weight.detach().squeeze(-1)[res0["heldout_q_mask"]]
    assert float(eps_held.abs().max().item()) == 0.0

    # AKTBaseline on K=0 receives zero gradient on held-out q_emb embeddings
    akt = build_sota_baseline("akt_id", num_questions=num_q, num_kcs=num_kcs, d_model=32, static_item_bank=bank)
    for b in tr_l0:
        out = akt(b)
        loss = torch.nn.functional.binary_cross_entropy_with_logits(out["logits"][b["loss_mask"]], b["r_seq"][b["loss_mask"]].float())
        loss.backward()
    # q_diff embedding on held-out questions cannot receive gradient because held-out IDs were replaced
    held_idx = torch.where(torch.from_numpy(res0["heldout_q_mask"]))[0]
    assert float(akt.q_diff.weight.grad[held_idx].abs().max().item()) == 0.0


# ---------------------------------------------------------------------------
# 5. Targeted Local Exp 3.3 Filtering (`opt_exp_ids`)
# ---------------------------------------------------------------------------

def test_local_validation_opt_exp_ids_filter(tmp_path):
    """Verify `_model_checkpoint_catalog(..., opt_exp_ids=...)` selects only requested runs."""
    opt_root = tmp_path / "opt"
    for eid in ("exp_keep", "exp_skip"):
        ed = opt_root / "eedi" / eid
        ed.mkdir(parents=True)
        torch.save({"model_cfg": {}, "model_version": "acd_mmkt_v3_2"}, ed / "best_model.pt")
        np.save(ed / "test_predictions.npy", np.zeros(4))

    cat_filtered = _model_checkpoint_catalog("eedi", opt_dir=str(opt_root), opt_exp_ids=["exp_keep"])
    assert "exp_keep" in cat_filtered
    assert "exp_skip" not in cat_filtered

    cat_all = _model_checkpoint_catalog("eedi", opt_dir=str(opt_root), opt_exp_ids=None)
    assert "exp_keep" in cat_all and "exp_skip" in cat_all


# ---------------------------------------------------------------------------
# 6 & 7. Phase 4 Orchestrator Registry & Colab Notebook AST Validation
# ---------------------------------------------------------------------------

def test_phase4_schedule_and_notebook_valid():
    """Verify Exp 4.1 (6 runs) & Exp 4.2 (60 runs) schedule builders and Colab notebook AST."""
    sp41 = build_exp4_1_specs()
    assert len(sp41) == 6
    assert [s.exp_id for s in sp41] == [
        "exp4_1_v3_2_lite_full",
        "exp4_1_v3_2_lite_wo_visual",
        "exp4_1_v3_2_lite_wo_solution",
        "exp4_1_akt_early_fusion",
        "exp4_1_siglip_v3_2_lite_full",
        "exp4_1_siglip_akt_early_fusion",
    ]

    sp42_all = build_exp4_2_specs(dataset_arg="both", regime_arg="all")
    assert len(sp42_all) == 60  # 2 datasets x 5 regimes x 6 models
    sp42_cold15 = build_exp4_2_specs(dataset_arg="eedi", regime_arg="cold15_k0")
    assert len(sp42_cold15) == 6

    sched_all = resolve_phase4_schedule(exp_arg="all", dataset_arg="both", regime_arg="all")
    assert len(sched_all) == 66

    nb_path = Path("notebooks/colab_phase4_multimodal_and_fewshot.ipynb")
    assert nb_path.exists()
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    code_cells = [c for c in nb["cells"] if c["cell_type"] == "code"]
    assert len(code_cells) == 12
    for c in code_cells:
        lines = []
        for line in "".join(c["source"]).splitlines():
            s = line.lstrip()
            if s.startswith(("!", "%")):
                indent = line[: len(line) - len(s)]
                lines.append(f"{indent}pass")
            else:
                lines.append(line)
        ast.parse("\n".join(lines))
