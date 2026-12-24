"""
Question-Level Anti-Leakage Evaluator and Unified Benchmark Suite for all 8 pyKT Baselines
(DKT, DKVMN, SAKT, DeepIRT, AKT, simpleKT, QIKT, SAINT) across all 5 Datasets
(XES3G5M, Eedi, ASSISTments 2009, ASSISTments 2012, ASSISTments 2017Chall).

Enforces:
1. Anti-leakage inference on multi-concept questions (is_repeat == 1).
2. Late Mean Fusion for KC-level models: p_hat(u, t) = mean_{c in Q(u, t)} p_hat(u, t, c).
3. Direct question-level inference for QIKT (QueBaseModel).
4. 1-to-1 alignment with ACD-MMKTv3.2 evaluated test interactions on every dataset.
5. Comprehensive global calibration (AUC, ACC, RMSE, LogLoss, Brier, ECE, Macro-AUC),
   stratified breakdowns, and paired statistical tests across 5 folds.
"""

from collections import defaultdict
import os
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import scipy.stats as stats
import torch
import torch.nn as nn

from src.data.pykt_dataset import load_stratification_metadata, load_test_grouped_data
from src.evaluation.benchmark_statistics import compute_binary_metrics, student_macro_auc
from src.evaluation.metrics import calculate_metrics, multimodal_stratified_evaluation
from src.models.baselines.pykt_models import init_pykt_baseline, sync_pykt_device
from src.utils.logger import get_logger


class PyKTEvaluator:
    """
    Evaluator performing unrolled, anti-leakage question-level inference
    and comparative analysis for all 8 official pyKT baseline models.
    """

    def __init__(
        self,
        raw_data_dir: str = "data/raw/XES3G5M",
        test_csv_path: Optional[str] = None,
        processed_dir: Optional[str] = None,
        dataset_key: str = "xes3g5m",
        test_split: str = "unified",
        expected_eval_count: Optional[int] = None,
        test_stride: int = 100,
        train_valid_csv_path: Optional[str] = None,
        device: Optional[torch.device] = None,
        logger: Optional[Any] = None,
    ):
        self.raw_data_dir = raw_data_dir
        self.dataset_key = dataset_key.strip().lower()
        self.test_split = test_split.strip().lower()
        self.test_stride = test_stride
        self.logger = logger or get_logger("PyKTEvaluator")

        if self.dataset_key == "eedi":
            from src.evaluation.eedi_test_context import EXPECTED_EEDI_EVAL_COUNTS

            self.processed_dir = processed_dir or "data/processed/Eedi"
            self.expected_eval_count = (
                int(expected_eval_count)
                if expected_eval_count is not None
                else int(EXPECTED_EEDI_EVAL_COUNTS[self.test_split])
            )
            default_test_csv = os.path.join(raw_data_dir, f"test_{self.test_split}.csv")
            if not os.path.exists(default_test_csv):
                default_test_csv = os.path.join(
                    self.processed_dir, "pykt_kc_level", f"test_{self.test_split}.csv"
                )
            self.test_csv_path = test_csv_path or default_test_csv
        elif self.dataset_key == "foundational_assist":
            self.processed_dir = processed_dir or "data/processed/FoundationalASSIST"
            self.expected_eval_count = int(expected_eval_count) if expected_eval_count is not None else None
            default_test_csv = os.path.join(raw_data_dir, "test.csv")
            if not os.path.exists(default_test_csv):
                default_test_csv = "data/processed/FoundationalASSIST/pykt/test.csv"
            self.test_csv_path = test_csv_path or default_test_csv
        elif self.dataset_key in ("assist2009", "assist2012", "assist2017"):
            self.processed_dir = processed_dir or f"data/processed/{self.dataset_key}/acd_v3"
            self.expected_eval_count = int(expected_eval_count) if expected_eval_count is not None else None
            default_test_csv = os.path.join(raw_data_dir, "test.csv")
            if not os.path.exists(default_test_csv):
                default_test_csv = f"data/processed/{self.dataset_key}/pykt/test.csv"
            self.test_csv_path = test_csv_path or default_test_csv
        else:
            self.processed_dir = processed_dir
            self.expected_eval_count = int(expected_eval_count) if expected_eval_count is not None else 1099197
            self.test_csv_path = test_csv_path or os.path.join(raw_data_dir, "kc_level", "test.csv")

        if device is None:
            if torch.cuda.is_available():
                self.device = torch.device("cuda")
            elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
                self.device = torch.device("mps")
            else:
                self.device = torch.device("cpu")
        else:
            self.device = torch.device(device) if isinstance(device, str) else device

        sync_pykt_device(self.device)

        self.logger.info(
            f"Loading test student sequences and metadata for {self.dataset_key.upper()} "
            f"(split={self.test_split}, path={self.test_csv_path})..."
        )
        self.test_students = load_test_grouped_data(
            self.test_csv_path,
            expected_eval_count=self.expected_eval_count,
        )
        self.strat_meta = load_stratification_metadata(
            raw_data_dir=self.raw_data_dir,
            test_grouped_students=self.test_students,
            processed_dir=self.processed_dir,
            dataset_key=self.dataset_key,
            test_split=self.test_split,
            test_csv_path=self.test_csv_path,
            expected_eval_count=self.expected_eval_count,
            test_stride=self.test_stride,
            train_valid_csv_path=train_valid_csv_path,
        )
        self.eedi_ctx = self.strat_meta.get("eedi_context")
        self.ground_truth_targets = self.strat_meta["targets"]
        if self.expected_eval_count is None:
            self.expected_eval_count = len(self.ground_truth_targets)
        assert len(self.ground_truth_targets) == self.expected_eval_count, (
            f"Expected {self.expected_eval_count:,} targets, got {len(self.ground_truth_targets):,}"
        )
        self.logger.info(
            f"Loaded {len(self.test_students)} students ({len(self.ground_truth_targets):,} interactions)."
        )

    def predict_dkt_all(self, model: nn.Module, batch_size: int = 1024) -> np.ndarray:
        """Anti-leakage question-level inference for DKT (maxlen=200, Late Mean Fusion)."""
        all_preds: List[float] = []
        long_q_sub_c: List[List[int]] = []
        long_q_sub_r: List[List[int]] = []
        long_q_targets: List[List[int]] = []
        long_q_positions: List[int] = []
        pred_index = 0

        for student in self.test_students:
            all_q = student["all_questions"]
            if len(all_q) <= 1:
                continue

            c_list, r_list, q_end_indices = [], [], []
            for q in all_q:
                for c in q["concepts"]:
                    c_list.append(c)
                    r_list.append(q["response"])
                q_end_indices.append(len(c_list) - 1)

            prefix_len = min(len(c_list), 199)
            c_prefix = torch.tensor([c_list[:prefix_len]], dtype=torch.long, device=self.device)
            r_prefix = torch.tensor([r_list[:prefix_len]], dtype=torch.long, device=self.device)

            with torch.no_grad():
                y_prefix = model(c_prefix, r_prefix)[0].cpu().numpy()

            for t in range(1, len(all_q)):
                h_step = q_end_indices[t - 1]
                cur_concepts = all_q[t]["concepts"]

                if h_step < 199:
                    probs_at_step = y_prefix[h_step]
                    all_preds.append(float(np.mean(probs_at_step[cur_concepts])))
                else:
                    all_preds.append(0.0)
                    h_end = h_step + 1
                    long_q_sub_c.append(c_list[h_end - 199 : h_end])
                    long_q_sub_r.append(r_list[h_end - 199 : h_end])
                    long_q_targets.append(cur_concepts)
                    long_q_positions.append(pred_index)

                pred_index += 1

        num_long = len(long_q_positions)
        if num_long > 0:
            c_batch = torch.zeros((batch_size, 199), dtype=torch.long, device=self.device)
            r_batch = torch.zeros((batch_size, 199), dtype=torch.long, device=self.device)

            for b_start in range(0, num_long, batch_size):
                b_end = min(b_start + batch_size, num_long)
                cur_b = b_end - b_start
                for i in range(cur_b):
                    idx = b_start + i
                    c_batch[i] = torch.tensor(long_q_sub_c[idx], device=self.device)
                    r_batch[i] = torch.tensor(long_q_sub_r[idx], device=self.device)
                with torch.no_grad():
                    y_last = model(c_batch[:cur_b], r_batch[:cur_b])[:, -1, :].cpu().numpy()
                for i in range(cur_b):
                    idx = b_start + i
                    all_preds[long_q_positions[idx]] = float(np.mean(y_last[i, long_q_targets[idx]]))

        return np.asarray(all_preds, dtype=np.float32)

    def _predict_memory_network_all(
        self,
        model: nn.Module,
        is_deep_irt: bool = False,
        batch_size: int = 512,
    ) -> np.ndarray:
        """
        Shared anti-leakage question-level inference for memory-augmented models
        (DKVMN and DeepIRT) with maxlen=200 and Late Mean Fusion.
        """
        all_preds: List[float] = []
        long_q_sub_c: List[List[int]] = []
        long_q_sub_r: List[List[int]] = []
        long_q_targets: List[List[int]] = []
        long_q_positions: List[int] = []
        pred_index = 0

        def _read_probs(mv_sub: torch.Tensor, c_sub: torch.Tensor) -> np.ndarray:
            k_sub = model.k_emb_layer(c_sub)
            w_sub = torch.softmax(torch.matmul(k_sub, model.Mk.T), dim=-1)
            read_vec = (w_sub.unsqueeze(-1) * mv_sub.unsqueeze(1)).sum(-2)
            f_sub = torch.tanh(model.f_layer(torch.cat([read_vec, k_sub], dim=-1)))
            if is_deep_irt:
                stu_ability = model.ability_layer(model.dropout_layer(f_sub))
                que_diff = model.diff_layer(model.dropout_layer(k_sub))
                return torch.sigmoid(3.0 * stu_ability - que_diff).squeeze(-1).cpu().numpy()
            return torch.sigmoid(model.p_layer(model.dropout_layer(f_sub))).squeeze(-1).cpu().numpy()

        for student in self.test_students:
            all_q = student["all_questions"]
            if len(all_q) <= 1:
                continue

            c_list, r_list, q_end_indices = [], [], []
            for q in all_q:
                for c in q["concepts"]:
                    c_list.append(c)
                    r_list.append(q["response"])
                q_end_indices.append(len(c_list) - 1)

            prefix_len = min(len(c_list), 199)
            c_prefix = torch.tensor([c_list[:prefix_len]], dtype=torch.long, device=self.device)
            r_prefix = torch.tensor([r_list[:prefix_len]], dtype=torch.long, device=self.device)

            with torch.no_grad():
                k = model.k_emb_layer(c_prefix)
                x = c_prefix + model.num_c * r_prefix
                v = model.v_emb_layer(x)
                w = torch.softmax(torch.matmul(k, model.Mk.T), dim=-1)
                e = torch.sigmoid(model.e_layer(v))
                a = torch.tanh(model.a_layer(v))

                Mvt = model.Mv0.unsqueeze(0)
                Mv = [Mvt]
                for et, at, wt in zip(e.permute(1, 0, 2), a.permute(1, 0, 2), w.permute(1, 0, 2)):
                    Mvt = Mvt * (1 - (wt.unsqueeze(-1) * et.unsqueeze(1))) + (wt.unsqueeze(-1) * at.unsqueeze(1))
                    Mv.append(Mvt)
                Mv_seq = torch.stack(Mv, dim=1)[0]

            q_lengths, mv_indices, flat_concepts, short_q_slots = [], [], [], []
            for t in range(1, len(all_q)):
                h_step = q_end_indices[t - 1]
                cur_cs = all_q[t]["concepts"]

                if h_step < 199:
                    all_preds.append(0.0)
                    short_q_slots.append(pred_index)
                    mv_idx = h_step + 1
                    q_lengths.append(len(cur_cs))
                    for c in cur_cs:
                        mv_indices.append(mv_idx)
                        flat_concepts.append(c)
                else:
                    all_preds.append(0.0)
                    h_end = h_step + 1
                    long_q_sub_c.append(c_list[h_end - 199 : h_end])
                    long_q_sub_r.append(r_list[h_end - 199 : h_end])
                    long_q_targets.append(cur_cs)
                    long_q_positions.append(pred_index)

                pred_index += 1

            if len(flat_concepts) > 0:
                with torch.no_grad():
                    mv_sub = Mv_seq[mv_indices]
                    c_sub = torch.tensor(flat_concepts, dtype=torch.long, device=self.device).unsqueeze(1)
                    p_sub = _read_probs(mv_sub, c_sub)

                if p_sub.ndim == 0:
                    p_sub = np.array([p_sub.item()])

                cur_idx = 0
                for s_i, m_len in enumerate(q_lengths):
                    pos = short_q_slots[s_i]
                    all_preds[pos] = float(np.mean(p_sub[cur_idx : cur_idx + m_len]))
                    cur_idx += m_len

        num_long = len(long_q_positions)
        if num_long > 0:
            c_batch = torch.zeros((batch_size, 199), dtype=torch.long, device=self.device)
            r_batch = torch.zeros((batch_size, 199), dtype=torch.long, device=self.device)

            for b_start in range(0, num_long, batch_size):
                b_end = min(b_start + batch_size, num_long)
                cur_b = b_end - b_start
                for i in range(cur_b):
                    idx = b_start + i
                    c_batch[i] = torch.tensor(long_q_sub_c[idx], device=self.device)
                    r_batch[i] = torch.tensor(long_q_sub_r[idx], device=self.device)

                with torch.no_grad():
                    c_sub_b = c_batch[:cur_b]
                    r_sub_b = r_batch[:cur_b]
                    k = model.k_emb_layer(c_sub_b)
                    x = c_sub_b + model.num_c * r_sub_b
                    v = model.v_emb_layer(x)
                    w = torch.softmax(torch.matmul(k, model.Mk.T), dim=-1)
                    e = torch.sigmoid(model.e_layer(v))
                    a = torch.tanh(model.a_layer(v))

                    Mvt = model.Mv0.unsqueeze(0).repeat(cur_b, 1, 1)
                    for et, at, wt in zip(e.permute(1, 0, 2), a.permute(1, 0, 2), w.permute(1, 0, 2)):
                        Mvt = Mvt * (1 - (wt.unsqueeze(-1) * et.unsqueeze(1))) + (wt.unsqueeze(-1) * at.unsqueeze(1))

                    for i in range(cur_b):
                        idx = b_start + i
                        cur_cs = long_q_targets[idx]
                        pos = long_q_positions[idx]
                        c_q = torch.tensor(cur_cs, dtype=torch.long, device=self.device).unsqueeze(1)
                        mv_i = Mvt[i].unsqueeze(0).repeat(len(cur_cs), 1, 1)
                        p_q = _read_probs(mv_i, c_q)
                        all_preds[pos] = float(np.mean(p_q))

        return np.asarray(all_preds, dtype=np.float32)

    def predict_dkvmn_all(self, model: nn.Module, batch_size: int = 512) -> np.ndarray:
        """Anti-leakage question-level inference for DKVMN."""
        return self._predict_memory_network_all(model, is_deep_irt=False, batch_size=batch_size)

    def predict_deep_irt_all(self, model: nn.Module, batch_size: int = 512) -> np.ndarray:
        """Anti-leakage question-level inference for DeepIRT."""
        return self._predict_memory_network_all(model, is_deep_irt=True, batch_size=batch_size)

    @staticmethod
    def _infer_model_max_seq_len(model: nn.Module, default: int = 200) -> int:
        if hasattr(model, "seq_len"):
            return int(getattr(model, "seq_len"))
        embd_pos = getattr(model, "embd_pos", None)
        if embd_pos is not None and hasattr(embd_pos, "num_embeddings"):
            return int(embd_pos.num_embeddings)
        inner = getattr(model, "model", None)
        pos_emb = getattr(inner, "position_emb", None) if inner is not None else None
        if pos_emb is not None:
            if hasattr(pos_emb, "weight"):
                return int(pos_emb.weight.size(1))
            if hasattr(pos_emb, "pe"):
                return int(pos_emb.pe.size(1))
        return int(default)

    def predict_sakt_all(self, model: nn.Module, batch_size: int = 512) -> np.ndarray:
        """Anti-leakage right-padded batched question-level inference for SAKT."""
        max_hist = max(1, self._infer_model_max_seq_len(model, default=200) - 1)
        all_preds: List[float] = []
        q_kc_counts: List[int] = []
        kc_preds_list: List[float] = []

        c_mat = torch.zeros((batch_size, max_hist), dtype=torch.long, device=self.device)
        r_mat = torch.zeros((batch_size, max_hist), dtype=torch.long, device=self.device)
        qry_mat = torch.zeros((batch_size, max_hist), dtype=torch.long, device=self.device)
        h_lens_tensor = torch.zeros(batch_size, dtype=torch.long, device=self.device)

        buf_hist_c: List[List[int]] = []
        buf_hist_r: List[List[int]] = []
        buf_qry: List[int] = []

        def flush_batch():
            cur_b = len(buf_qry)
            if cur_b == 0:
                return
            c_mat[:cur_b].zero_()
            r_mat[:cur_b].zero_()
            qry_mat[:cur_b].zero_()

            for i in range(cur_b):
                h_c = buf_hist_c[i]
                h_r = buf_hist_r[i]
                h_l = len(h_c)
                h_lens_tensor[i] = h_l
                t_c = torch.tensor(h_c, dtype=torch.long, device=self.device)
                t_r = torch.tensor(h_r, dtype=torch.long, device=self.device)
                c_mat[i, :h_l] = t_c
                r_mat[i, :h_l] = t_r
                if h_l > 1:
                    qry_mat[i, : h_l - 1] = t_c[1:]
                qry_mat[i, h_l - 1] = buf_qry[i]

            with torch.no_grad():
                out = model(c_mat[:cur_b], r_mat[:cur_b], qry_mat[:cur_b])
                row_indices = torch.arange(cur_b, device=self.device)
                col_indices = h_lens_tensor[:cur_b] - 1
                batch_preds = out[row_indices, col_indices].cpu().numpy()
                kc_preds_list.extend(batch_preds.tolist())

            buf_hist_c.clear()
            buf_hist_r.clear()
            buf_qry.clear()

        for student in self.test_students:
            all_q = student["all_questions"]
            if len(all_q) <= 1:
                continue

            c_list, r_list, q_end_indices = [], [], []
            for q in all_q:
                for c in q["concepts"]:
                    c_list.append(c)
                    r_list.append(q["response"])
                q_end_indices.append(len(c_list) - 1)

            for t in range(1, len(all_q)):
                h_end = q_end_indices[t - 1] + 1
                h_start = max(0, h_end - max_hist)
                sub_c = c_list[h_start:h_end]
                sub_r = r_list[h_start:h_end]
                cur_cs = all_q[t]["concepts"]
                q_kc_counts.append(len(cur_cs))

                for c in cur_cs:
                    buf_hist_c.append(sub_c)
                    buf_hist_r.append(sub_r)
                    buf_qry.append(c)
                    if len(buf_qry) >= batch_size:
                        flush_batch()

        flush_batch()

        cur_idx = 0
        all_kc_preds = np.asarray(kc_preds_list, dtype=np.float32)
        for m_len in q_kc_counts:
            all_preds.append(float(np.mean(all_kc_preds[cur_idx : cur_idx + m_len])))
            cur_idx += m_len

        return np.asarray(all_preds, dtype=np.float32)

    @staticmethod
    def _infer_model_vocab_limits(model: nn.Module, model_name: str) -> Tuple[Optional[int], Optional[int], Optional[int]]:
        """
        Inspect actual embedding table sizes on an official pyKT model.

        Returns:
            (q_limit, c_limit, q_oob_fallback) where valid indices are:
              0 <= q < q_limit, 0 <= c < c_limit.
            For AKT / simpleKT, `difficult_param` has size `n_pid + 1` with index `n_pid`
            zero-initialized specifically as the unknown/padding item slot.
        """
        m_key = model_name.lower().strip()
        q_limit: Optional[int] = None
        c_limit: Optional[int] = None
        q_fallback: Optional[int] = None

        if m_key in ("akt", "simplekt"):
            if hasattr(model, "difficult_param") and getattr(model, "n_pid", 0) > 0:
                n_emb = int(model.difficult_param.num_embeddings)
                q_limit = n_emb
                q_fallback = n_emb - 1
            if hasattr(model, "q_embed"):
                c_limit = int(model.q_embed.num_embeddings)
        elif m_key == "saint":
            enc = getattr(model, "encoder", None)
            if enc is not None and len(enc) > 0:
                if hasattr(enc[0], "embd_ex"):
                    q_limit = int(enc[0].embd_ex.num_embeddings)
                    q_fallback = max(0, q_limit - 1)
                if hasattr(enc[0], "embd_in"):
                    c_limit = int(enc[0].embd_in.num_embeddings)
        elif m_key == "qikt":
            inner = getattr(model, "model", None)
            q_emb = getattr(inner, "que_emb", None) if inner is not None else None
            if q_emb is not None:
                if hasattr(q_emb, "que_emb") and hasattr(q_emb.que_emb, "num_embeddings"):
                    q_limit = int(q_emb.que_emb.num_embeddings)
                    q_fallback = max(0, q_limit - 1)
                if hasattr(q_emb, "concept_emb"):
                    c_emb = q_emb.concept_emb
                    if hasattr(c_emb, "num_embeddings"):
                        c_limit = int(c_emb.num_embeddings)
                    elif hasattr(c_emb, "shape") and len(c_emb.shape) >= 1:
                        c_limit = int(c_emb.shape[0])
                elif hasattr(inner, "num_c"):
                    c_limit = int(inner.num_c)
        return q_limit, c_limit, q_fallback

    def _predict_attn_windowed_all(
        self,
        model: nn.Module,
        model_name: str,
        batch_size: int = 1024,
    ) -> np.ndarray:
        """
        Length-bucketed, zero-padding, anti-leakage batched question-level inference
        for attention models requiring full (q, c, r) history (`akt`, `simplekt`, `saint`).

        For every target question t >= 1 and each concept c in Q_t:
        - History spans at most `max_hist` steps strictly before question t (`0 .. h_end - 1`).
        - Target (q_t, c) is placed at position `h_len` with dummy response 0 (never read).
        - Multi-concept question predictions are aggregated via Late Mean Fusion.
        """
        max_hist = max(1, self._infer_model_max_seq_len(model, default=200) - 1)
        buckets: Dict[int, List[Tuple[int, List[int], List[int], List[int], int, int]]] = defaultdict(list)
        q_kc_counts: List[int] = []
        kc_slot = 0

        for student in self.test_students:
            all_q = student["all_questions"]
            if len(all_q) <= 1:
                continue

            q_list, c_list, r_list, q_end_indices = [], [], [], []
            for q in all_q:
                for c in q["concepts"]:
                    q_list.append(q["q_id"])
                    c_list.append(c)
                    r_list.append(q["response"])
                q_end_indices.append(len(c_list) - 1)

            for t in range(1, len(all_q)):
                h_end = q_end_indices[t - 1] + 1
                h_start = max(0, h_end - max_hist)
                h_len = h_end - h_start
                sub_q = q_list[h_start:h_end]
                sub_c = c_list[h_start:h_end]
                sub_r = r_list[h_start:h_end]
                tgt_q = all_q[t]["q_id"]
                cur_cs = all_q[t]["concepts"]
                q_kc_counts.append(len(cur_cs))

                for c in cur_cs:
                    buckets[h_len].append((kc_slot, sub_q, sub_c, sub_r, tgt_q, c))
                    kc_slot += 1

        kc_preds = np.zeros(kc_slot, dtype=np.float32)
        q_limit, c_limit, q_fallback = self._infer_model_vocab_limits(model, model_name)
        warned_oob_q = False
        warned_oob_c = False
        warned_oob_r = False

        for h_len, items in buckets.items():
            seq_len = h_len + 1
            for b_start in range(0, len(items), batch_size):
                chunk = items[b_start : b_start + batch_size]
                cur_b = len(chunk)

                cq_np = np.zeros((cur_b, seq_len), dtype=np.int64)
                cc_np = np.zeros((cur_b, seq_len), dtype=np.int64)
                cr_np = np.zeros((cur_b, seq_len), dtype=np.int64)
                slots = np.empty(cur_b, dtype=np.int64)

                for i, (slot_idx, sq, sc, sr, tq, tc) in enumerate(chunk):
                    slots[i] = slot_idx
                    cq_np[i, :h_len] = sq
                    cq_np[i, h_len] = tq
                    cc_np[i, :h_len] = sc
                    cc_np[i, h_len] = tc
                    cr_np[i, :h_len] = sr
                    cr_np[i, h_len] = 0

                if q_limit is not None:
                    oob_q = (cq_np < 0) | (cq_np >= q_limit)
                    if oob_q.any():
                        if not warned_oob_q:
                            self.logger.warning(
                                f"[OOB GUARD] {model_name.upper()} question IDs out of bounds for "
                                f"embedding size {q_limit} (min={int(cq_np.min())}, max={int(cq_np.max())}, "
                                f"count={int(oob_q.sum())}); mapping OOB IDs to fallback slot {q_fallback}."
                            )
                            warned_oob_q = True
                        cq_np = np.where(oob_q, int(q_fallback if q_fallback is not None else 0), cq_np)

                if c_limit is not None:
                    oob_c = (cc_np < 0) | (cc_np >= c_limit)
                    if oob_c.any():
                        if not warned_oob_c:
                            self.logger.warning(
                                f"[OOB GUARD] {model_name.upper()} concept IDs out of bounds for "
                                f"embedding size {c_limit} (min={int(cc_np.min())}, max={int(cc_np.max())}, "
                                f"count={int(oob_c.sum())}); clamping into [0, {c_limit - 1}]."
                            )
                            warned_oob_c = True
                        cc_np = np.clip(cc_np, 0, c_limit - 1)

                oob_r = (cr_np < 0) | (cr_np > 1)
                if oob_r.any():
                    if not warned_oob_r:
                        self.logger.warning(
                            f"[OOB GUARD] {model_name.upper()} response values out of {{0, 1}} "
                            f"(min={int(cr_np.min())}, max={int(cr_np.max())}, count={int(oob_r.sum())}); clamping."
                        )
                        warned_oob_r = True
                    cr_np = np.clip(cr_np, 0, 1)

                cq = torch.from_numpy(cq_np).to(self.device)
                cc = torch.from_numpy(cc_np).to(self.device)
                cr = torch.from_numpy(cr_np).to(self.device)

                with torch.no_grad():
                    if model_name == "akt":
                        y, _ = model(cc, cr, cq)
                        p = y[:, -1]
                    elif model_name == "simplekt":
                        dcur = {
                            "qseqs": cq[:, :-1],
                            "cseqs": cc[:, :-1],
                            "rseqs": cr[:, :-1],
                            "shft_qseqs": cq[:, 1:],
                            "shft_cseqs": cc[:, 1:],
                            "shft_rseqs": cr[:, 1:],
                        }
                        y = model(dcur, train=False)
                        p = y[:, -1]
                    elif model_name == "saint":
                        y = model(cq, cc, cr[:, :-1])
                        p = y[:, -1]
                    else:
                        raise ValueError(f"Unsupported attention model '{model_name}'")

                kc_preds[slots] = p.detach().float().cpu().numpy()

        all_preds = np.empty(len(q_kc_counts), dtype=np.float32)
        cur_idx = 0
        for q_i, m_len in enumerate(q_kc_counts):
            all_preds[q_i] = float(np.mean(kc_preds[cur_idx : cur_idx + m_len]))
            cur_idx += m_len
        return all_preds

    def predict_akt_all(self, model: nn.Module, batch_size: int = 1024) -> np.ndarray:
        """Anti-leakage question-level inference for AKT."""
        return self._predict_attn_windowed_all(model, "akt", batch_size=batch_size)

    def predict_simplekt_all(self, model: nn.Module, batch_size: int = 1024) -> np.ndarray:
        """Anti-leakage question-level inference for simpleKT."""
        return self._predict_attn_windowed_all(model, "simplekt", batch_size=batch_size)

    def predict_saint_all(self, model: nn.Module, batch_size: int = 1024) -> np.ndarray:
        """Anti-leakage question-level inference for SAINT."""
        return self._predict_attn_windowed_all(model, "saint", batch_size=batch_size)

    def predict_qikt_all(
        self,
        model: nn.Module,
        batch_size: int = 64,
        chunk_len: int = 256,
    ) -> np.ndarray:
        """
        Memory-safe, streaming, anti-leakage question-level inference for native pyKT QIKT.

        Because QIKTNet is a strictly causal unidirectional LSTM (`que_lstm_layer` and
        `concept_lstm_layer`) followed by pointwise MLP heads, each student's full
        trajectory can be streamed in chunks of `chunk_len` steps while carrying LSTM
        hidden states across chunks. Moreover, `y_question_all` only requires the dot
        product against row `q_tgt` of `out_question_all.out.weight`, avoiding the
        massive `[B, T, num_q]` + `F.one_hot(..., num_q)` allocation (~65 GB on
        ASSISTments 2012 where num_q > 53,000) while remaining mathematically identical
        to `QIKT.predict_one_step` (< 1e-6 float32 tolerance).
        """
        net = model.model
        net.eval()

        max_concepts = 1
        for s in self.test_students:
            for q in s["all_questions"]:
                if len(q["concepts"]) > max_concepts:
                    max_concepts = len(q["concepts"])

        # Collect valid students (at least 2 questions) along with output offset
        valid_records: List[Tuple[int, int, List[int], List[List[int]], List[int]]] = []
        total_eval = 0
        for student in self.test_students:
            all_q = student["all_questions"]
            n_q = len(all_q)
            if n_q <= 1:
                continue
            q_list = [int(q["q_id"]) for q in all_q]
            c_list = [list(q["concepts"]) for q in all_q]
            r_list = [int(q["response"]) for q in all_q]
            valid_records.append((total_eval, n_q, q_list, c_list, r_list))
            total_eval += n_q - 1

        all_preds = np.zeros(total_eval, dtype=np.float32)
        if not valid_records:
            return all_preds

        q_limit, c_limit, q_fallback = self._infer_model_vocab_limits(model, "qikt")
        warned_qikt_q = False
        warned_qikt_c = False

        # Sort by sequence length to minimize padding waste within each batch
        valid_records.sort(key=lambda rec: rec[1])

        output_c_all_lambda = float(net.other_config.get("output_c_all_lambda", 1))
        output_c_next_lambda = float(net.other_config.get("output_c_next_lambda", 1))
        output_q_all_lambda = float(net.other_config.get("output_q_all_lambda", 1))
        output_mode = getattr(net, "output_mode", "an")

        for b_start in range(0, len(valid_records), batch_size):
            batch_recs = valid_records[b_start : b_start + batch_size]
            cur_b = len(batch_recs)
            max_len = max(rec[1] for rec in batch_recs)

            q_np = np.zeros((cur_b, max_len), dtype=np.int64)
            c_np = np.full((cur_b, max_len, max_concepts), -1, dtype=np.int64)
            r_np = np.zeros((cur_b, max_len), dtype=np.int64)
            lengths = np.empty(cur_b, dtype=np.int64)

            for i, (_, n_q, ql, cl, rl) in enumerate(batch_recs):
                lengths[i] = n_q
                q_np[i, :n_q] = ql
                r_np[i, :n_q] = rl
                for step_idx, cs in enumerate(cl):
                    n_c = min(len(cs), max_concepts)
                    c_np[i, step_idx, :n_c] = cs[:n_c]

            if q_limit is not None:
                oob_q = (q_np < 0) | (q_np >= q_limit)
                if oob_q.any():
                    if not warned_qikt_q:
                        self.logger.warning(
                            f"[OOB GUARD] QIKT question IDs out of bounds for embedding size {q_limit} "
                            f"(min={int(q_np.min())}, max={int(q_np.max())}); mapping to fallback {q_fallback}."
                        )
                        warned_qikt_q = True
                    q_np = np.where(oob_q, int(q_fallback if q_fallback is not None else 0), q_np)

            if c_limit is not None:
                valid_c = c_np != -1
                oob_c = valid_c & ((c_np < 0) | (c_np >= c_limit))
                if oob_c.any():
                    if not warned_qikt_c:
                        self.logger.warning(
                            f"[OOB GUARD] QIKT concept IDs out of bounds for embedding size {c_limit}; clamping."
                        )
                        warned_qikt_c = True
                    c_np = np.where(oob_c, np.clip(c_np, 0, c_limit - 1), c_np)

            r_np = np.clip(r_np, 0, 1)

            que_state = None
            concept_state = None
            batch_preds_chunks: List[np.ndarray] = []

            # Stream transitions t -> t+1 in chunks of `chunk_len`
            total_steps = max_len - 1
            with torch.no_grad():
                for t0 in range(0, total_steps, chunk_len):
                    t1 = min(total_steps, t0 + chunk_len)
                    q_in = torch.from_numpy(q_np[:, t0:t1]).to(self.device)
                    c_in = torch.from_numpy(c_np[:, t0:t1, :]).to(self.device)
                    r_in = torch.from_numpy(r_np[:, t0:t1]).to(self.device)

                    q_tgt = torch.from_numpy(q_np[:, t0 + 1 : t1 + 1]).to(self.device)
                    c_tgt = torch.from_numpy(c_np[:, t0 + 1 : t1 + 1, :]).to(self.device)
                    # Dummy zeros for target response: emb_qc never reads target r_t (strict anti-leakage)
                    r_dummy = torch.zeros_like(q_tgt)

                    _, emb_qca_cur, _, _, emb_c_in = net.que_emb(q_in, c_in, r_in)
                    _, _, emb_qc_shift, _, _ = net.que_emb(q_tgt, c_tgt, r_dummy)

                    que_h, que_state = net.que_lstm_layer(emb_qca_cur, que_state)
                    que_h = net.dropout_layer(que_h)

                    r_in_f = r_in.float().unsqueeze(-1)
                    emb_ca_cur = torch.cat(
                        [emb_c_in * (1.0 - r_in_f), emb_c_in * r_in_f],
                        dim=-1,
                    )
                    concept_h, concept_state = net.concept_lstm_layer(emb_ca_cur, concept_state)
                    concept_h = net.dropout_layer(concept_h)

                    # Exact O(1)-VRAM equivalent of:
                    #   (torch.sigmoid(net.out_question_all(que_h)) * F.one_hot(q_tgt, num_q)).sum(-1)
                    x_qa = que_h
                    for lin in net.out_question_all.lins:
                        x_qa = torch.relu(lin(x_qa))
                    x_qa = net.out_question_all.dropout(x_qa)
                    w_q = net.out_question_all.out.weight[q_tgt]
                    b_q = net.out_question_all.out.bias[q_tgt]
                    y_question_all = torch.sigmoid((x_qa * w_q).sum(-1) + b_q)

                    # Concept-level branches (num_c is small: 57..865)
                    h_c_next = torch.cat([emb_qc_shift, concept_h], dim=-1)
                    y_concept_next_raw = torch.sigmoid(net.out_concept_next(h_c_next))
                    y_concept_all_raw = torch.sigmoid(net.out_concept_all(concept_h))
                    y_concept_next = net.get_avg_fusion_concepts(y_concept_next_raw, c_tgt)
                    y_concept_all = net.get_avg_fusion_concepts(y_concept_all_raw, c_tgt)

                    if output_mode == "an_irt":
                        eps = 1e-8
                        def _sig_inv(x: torch.Tensor) -> torch.Tensor:
                            return torch.log(x / (1.0 - x + eps) + eps)

                        y_chunk = torch.sigmoid(
                            _sig_inv(y_question_all) * output_q_all_lambda
                            + _sig_inv(y_concept_all) * output_c_all_lambda
                            + _sig_inv(y_concept_next) * output_c_next_lambda
                        )
                    else:
                        denom = output_q_all_lambda + output_c_all_lambda + output_c_next_lambda
                        y_chunk = (
                            y_question_all * output_q_all_lambda
                            + y_concept_all * output_c_all_lambda
                            + y_concept_next * output_c_next_lambda
                        ) / denom

                    batch_preds_chunks.append(y_chunk.detach().float().cpu().numpy())

            batch_preds = np.concatenate(batch_preds_chunks, axis=1)
            for i, (out_offset, n_q, _, _, _) in enumerate(batch_recs):
                n_eval = n_q - 1
                all_preds[out_offset : out_offset + n_eval] = batch_preds[i, :n_eval]

        return all_preds

    def predict_model(
        self,
        model: nn.Module,
        model_name: str,
    ) -> np.ndarray:
        """
        Generate aligned question-level predictions across all test students.
        """
        m_key = model_name.lower().strip()
        if m_key == "qikt":
            model.model.eval()
        else:
            model.eval()

        self.logger.info(f"Running anti-leakage question-level inference for {m_key.upper()}...")

        if m_key in ("dkt", "dkt+"):
            preds_arr = self.predict_dkt_all(model)
        elif m_key == "dkvmn":
            preds_arr = self.predict_dkvmn_all(model)
        elif m_key == "deep_irt":
            preds_arr = self.predict_deep_irt_all(model)
        elif m_key == "sakt":
            preds_arr = self.predict_sakt_all(model)
        elif m_key == "akt":
            preds_arr = self.predict_akt_all(model)
        elif m_key == "simplekt":
            preds_arr = self.predict_simplekt_all(model)
        elif m_key == "saint":
            preds_arr = self.predict_saint_all(model)
        elif m_key == "qikt":
            preds_arr = self.predict_qikt_all(model)
        else:
            raise ValueError(f"Unsupported model name: {model_name}")

        assert len(preds_arr) == self.expected_eval_count, (
            f"Prediction length mismatch: expected {self.expected_eval_count:,}, got {len(preds_arr):,}"
        )
        return preds_arr

    def evaluate_checkpoint(
        self,
        checkpoint_path: str,
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        """
        Load checkpoint, run question-level inference, and compute all metrics.
        """
        if not os.path.exists(checkpoint_path):
            raise FileNotFoundError(f"Checkpoint not found at: {checkpoint_path}")

        ckpt = torch.load(checkpoint_path, map_location=self.device, weights_only=False)
        model_name = ckpt["model_name"]
        model_config = ckpt["model_config"]
        fold = ckpt.get("fold", 0)

        model = init_pykt_baseline(
            model_name=model_name,
            model_config=model_config,
            device=self.device,
        )
        model.load_state_dict(ckpt["model_state_dict"])
        num_params = int(sum(p.numel() for p in model.parameters() if p.requires_grad))
        self.logger.info(
            f"Loaded {model_name.upper()} Fold {fold} checkpoint "
            f"(num_c={model_config.get('num_c')}, num_q={model_config.get('num_q')}, params={num_params:,})."
        )

        preds = self.predict_model(model, model_name)
        metrics = self.compute_all_metrics(preds)
        metrics["model_name"] = model_name
        metrics["fold"] = fold
        metrics["val_auc"] = ckpt.get("val_auc", 0.0)
        metrics["num_parameters"] = num_params

        return preds, metrics

    def compute_all_metrics(
        self,
        preds: np.ndarray,
    ) -> Dict[str, Any]:
        """
        Compute global binary & calibration metrics, student macro-AUC, frequency tiers,
        remedial stratification, and dataset-specific multimodal / Eedi strata.
        """
        targets = self.strat_meta["targets"]
        q_ids = self.strat_meta["q_ids"]
        m_img_q = self.strat_meta["m_img_q"]
        prev_m_img_s = self.strat_meta["prev_m_img_s"]
        train_counts = self.strat_meta["train_question_counts"]

        strat_results = multimodal_stratified_evaluation(
            preds=preds,
            targets=targets,
            q_ids=q_ids,
            m_img_q=m_img_q,
            prev_m_img_s=prev_m_img_s,
            train_question_counts=train_counts,
            rare_threshold=10,
        )

        remedial_mask = self.strat_meta["remedial_mask"]
        strat_results["remedial_after_incorrect"] = calculate_metrics(
            preds[remedial_mask], targets[remedial_mask]
        )
        strat_results["normal_after_correct"] = calculate_metrics(
            preds[~remedial_mask], targets[~remedial_mask]
        )

        q_freqs = np.array([train_counts.get(int(q), 0) for q in q_ids])
        mask_rare = q_freqs <= 10
        mask_med = (q_freqs > 10) & (q_freqs <= 100)
        mask_freq = q_freqs > 100

        strat_results["freq_rare_le10"] = calculate_metrics(preds[mask_rare], targets[mask_rare])
        strat_results["freq_medium_11to100"] = calculate_metrics(preds[mask_med], targets[mask_med])
        strat_results["freq_frequent_gt100"] = calculate_metrics(preds[mask_freq], targets[mask_freq])

        ext_global = compute_binary_metrics(preds, targets)
        student_index = self.strat_meta.get("student_index")
        if student_index is not None:
            macro = student_macro_auc(preds, targets, student_index)
            ext_global["student_macro_auc"] = macro["macro_auc"]
            ext_global["student_macro_auc_std"] = macro["std_auc"]
        strat_results["overall_extended"] = ext_global

        if getattr(self, "eedi_ctx", None) is not None:
            eedi_strata: Dict[str, Dict[str, Any]] = {}
            for s_name, s_mask in self.eedi_ctx.strata_masks().items():
                if int(np.sum(s_mask)) == 0:
                    eedi_strata[s_name] = {
                        "auc": None, "acc": None, "rmse": None, "log_loss": None,
                        "brier": None, "ece": None, "pos_rate": None,
                        "mean_pred": None, "num_samples": 0,
                    }
                else:
                    eedi_strata[s_name] = compute_binary_metrics(preds[s_mask], targets[s_mask])
            strat_results["eedi_strata"] = eedi_strata

        return strat_results

    @staticmethod
    def compute_paired_statistical_tests(
        baseline_fold_aucs: List[float],
        proposed_fold_aucs: List[float],
    ) -> Dict[str, float]:
        """Execute paired Student's t-test and Wilcoxon signed-rank test across 5 folds."""
        assert len(baseline_fold_aucs) == len(proposed_fold_aucs) == 5, (
            "Both models must have exactly 5 fold AUC values."
        )
        diff = np.array(proposed_fold_aucs) - np.array(baseline_fold_aucs)
        t_res = stats.ttest_rel(proposed_fold_aucs, baseline_fold_aucs)
        try:
            w_res = stats.wilcoxon(proposed_fold_aucs, baseline_fold_aucs)
            w_stat, w_p = float(w_res.statistic), float(w_res.pvalue)
        except Exception:
            w_stat, w_p = 0.0, 1.0

        return {
            "mean_diff": float(np.mean(diff)),
            "std_diff": float(np.std(diff)),
            "t_statistic": float(t_res.statistic),
            "p_value_ttest": float(t_res.pvalue),
            "wilcoxon_stat": w_stat,
            "p_value_wilcoxon": w_p,
        }
