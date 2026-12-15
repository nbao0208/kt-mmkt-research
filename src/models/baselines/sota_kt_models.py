"""
Competitive SOTA Knowledge Tracing Baselines (Question + KC + Multimodal Early Fusion).

Implements clean, self-contained, strictly causal PyTorch baselines operating on the exact
same two-tier datasets and 5-fold CV splits as ACD-MMKTv3 (both XES3G5M and Eedi):
1. AKTBaseline (Ghosh et al., KDD 2020): Rasch embeddings + dual causal encoders + monotonic context-aware attention.
2. AKTEarlyFusionBaseline: AKT augmented with frozen RoBERTa + CLIP static item bank embeddings (early fusion).
3. SimpleKTBaseline (Liu et al., ICLR 2023): Rasch embeddings + unstacked dot-product attention without decay.
4. SAINTPlusBaseline (Choi et al., 2020; Shin et al., 2021): Exercise Encoder + Response Decoder + lag-time embeddings.
5. DeepIRTBaseline (Yeung, EDM 2019): Dynamic key-value memory network with IRT readout.
6. QIKTBaseline (Chen et al., AAAI 2023): Question-centric & KC-centric dual LSTM with IRT-style additive combination.

Also provides SOTABaselineTrainer matching ACDMMKTv3Trainer's optimization protocol.
"""

from __future__ import annotations

import os
import time
from typing import Any, Dict, Optional, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils import clip_grad_norm_
from torch.utils.data import DataLoader

from src.evaluation.metrics import calculate_metrics
from src.training.losses import MaskedBCELoss
from src.utils.logger import get_logger


def _extract_batch_kcs(
    batch: Dict[str, torch.Tensor],
    bank_leaf_kcs: Optional[torch.Tensor] = None,
    bank_kc_mask: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Retrieve [B, L, K] leaf KC indices and boolean masks from batch or bank."""
    if "leaf_kcs" in batch and "leaf_kc_mask" in batch:
        return batch["leaf_kcs"].long(), batch["leaf_kc_mask"].bool()
    q_seq = batch["q_seq"].long()
    assert bank_leaf_kcs is not None and bank_kc_mask is not None
    return bank_leaf_kcs[q_seq], bank_kc_mask[q_seq]


def _pool_kcs(kc_emb: nn.Embedding, leaf_kcs: torch.Tensor, leaf_kc_mask: torch.Tensor) -> torch.Tensor:
    """Mean-pool multi-KC embeddings [B, L, K, d] -> [B, L, d]."""
    vecs = kc_emb(leaf_kcs)
    m = leaf_kc_mask.unsqueeze(-1).float()
    return (vecs * m).sum(dim=2) / m.sum(dim=2).clamp(min=1e-8)


class _MonotonicCausalAttentionLayer(nn.Module):
    """AKT-style monotonic context-aware causal attention (optional self-only or cross-retrieval)."""

    def __init__(self, d_model: int = 128, num_heads: int = 4, dropout: float = 0.15, use_decay: bool = True):
        super().__init__()
        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        self.use_decay = use_decay
        self.W_Q = nn.Linear(d_model, d_model, bias=False)
        self.W_K = nn.Linear(d_model, d_model, bias=False)
        self.W_V = nn.Linear(d_model, d_model, bias=False)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)
        self.dropout = nn.Dropout(dropout)
        if use_decay:
            self.gamma = nn.Parameter(torch.full((num_heads,), -1.5))
        else:
            self.gamma = None

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        include_self: bool = True,
        key_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        B, L, D = query.shape
        device = query.device
        Q = self.W_Q(query).view(B, L, self.num_heads, self.head_dim).transpose(1, 2)
        K = self.W_K(key).view(B, L, self.num_heads, self.head_dim).transpose(1, 2)
        V = self.W_V(value).view(B, L, self.num_heads, self.head_dim).transpose(1, 2)

        scores = torch.matmul(Q, K.transpose(-2, -1)) / (self.head_dim ** 0.5)
        diag = 1 if include_self else 0
        causal_mask = torch.triu(torch.ones(L, L, device=device, dtype=torch.bool), diagonal=diag)

        if self.use_decay and self.gamma is not None:
            idx = torch.arange(L, device=device)
            pos_dist = torch.clamp(idx.unsqueeze(1) - idx.unsqueeze(0), min=0).float()
            # Context-aware monotonic decay as in AKT (exclude masked key positions)
            strict_lower = torch.tril(torch.ones(L, L, device=device, dtype=torch.float32), diagonal=-1)
            if key_mask is not None:
                valid_k = key_mask.bool().unsqueeze(1).unsqueeze(2).float()
                att_sig = torch.sigmoid(scores.float()) * strict_lower.unsqueeze(0).unsqueeze(0) * valid_k
            else:
                att_sig = torch.sigmoid(scores.float()) * strict_lower.unsqueeze(0).unsqueeze(0)
            prefix = torch.cumsum(att_sig, dim=-1)
            total_row = prefix[..., -1:].expand_as(prefix)
            d_ctx = pos_dist.unsqueeze(0).unsqueeze(0) * torch.clamp(total_row - prefix, min=0.0)
            rate = F.softplus(self.gamma).view(1, self.num_heads, 1, 1)
            scores = scores - rate * d_ctx

        combined_mask = causal_mask.unsqueeze(0).unsqueeze(0)
        if key_mask is not None:
            combined_mask = combined_mask | (~key_mask.bool()).unsqueeze(1).unsqueeze(2)

        scores_m = scores.masked_fill(combined_mask, -1e9)
        all_masked = combined_mask.all(dim=-1, keepdim=True)
        if all_masked.any():
            scores_m = scores_m.masked_fill(all_masked, 0.0)
        w = F.softmax(scores_m.float(), dim=-1).type_as(scores)
        w = w.masked_fill(combined_mask, 0.0)
        w = self.dropout(w)
        out = torch.matmul(w, V).transpose(1, 2).contiguous().view(B, L, D)
        return self.out_proj(out)


class AKTBaseline(nn.Module):
    """
    Attentive Knowledge Tracing (Ghosh et al., KDD 2020) with Rasch embeddings
    and optional multimodal Early Fusion (for AKTEarlyFusionBaseline).
    """

    def __init__(
        self,
        num_questions: int,
        num_kcs: int,
        d_model: int = 128,
        num_heads: int = 4,
        dropout: float = 0.15,
        max_seq_len: int = 200,
        static_item_bank: Optional[Dict[str, torch.Tensor]] = None,
        use_early_fusion: bool = False,
        d_post_diag: int = 0,
    ):
        super().__init__()
        self.num_questions = num_questions
        self.num_kcs = num_kcs
        self.d_model = d_model
        self.use_early_fusion = use_early_fusion
        self.d_post_diag = int(d_post_diag)

        self.kc_emb = nn.Embedding(num_kcs, d_model)
        self.kc_var = nn.Embedding(num_kcs, d_model)
        self.q_diff = nn.Embedding(num_questions, 1)
        self.r_emb = nn.Embedding(2, d_model)
        self.f_r_emb = nn.Embedding(2, d_model)
        nn.init.normal_(self.kc_emb.weight, std=0.02)
        nn.init.normal_(self.kc_var.weight, std=0.02)
        nn.init.zeros_(self.q_diff.weight)
        nn.init.normal_(self.r_emb.weight, std=0.02)
        nn.init.normal_(self.f_r_emb.weight, std=0.02)

        if static_item_bank is not None:
            self.register_buffer("bank_leaf_kcs", static_item_bank["question_leaf_kcs"].long(), persistent=False)
            self.register_buffer("bank_kc_mask", static_item_bank["question_kc_mask"].bool(), persistent=False)
        else:
            self.bank_leaf_kcs = None
            self.bank_kc_mask = None

        if self.use_early_fusion and static_item_bank is not None:
            # Fuse pooled RoBERTa stem + solution + CLIP image into question representation
            v_tq = static_item_bank["mg_v_txt_q"].float()
            v_ts = static_item_bank["mg_v_txt_s"].float()
            v_iq = static_item_bank["mg_v_img_q"].float()
            fused = torch.cat([v_tq, v_ts, v_iq], dim=-1)  # [Q, 3*768]
            self.register_buffer("mm_bank", fused.half(), persistent=False)
            self.mm_proj = nn.Sequential(
                nn.Linear(fused.size(-1), d_model),
                nn.LayerNorm(d_model),
            )
        else:
            self.mm_bank = None
            self.mm_proj = None

        self.enc_x = _MonotonicCausalAttentionLayer(d_model, num_heads, dropout, use_decay=True)
        self.norm_x1 = nn.LayerNorm(d_model)
        self.ffn_x = nn.Sequential(nn.Linear(d_model, 2 * d_model), nn.GELU(), nn.Dropout(dropout), nn.Linear(2 * d_model, d_model))
        self.norm_x2 = nn.LayerNorm(d_model)

        self.enc_y = _MonotonicCausalAttentionLayer(d_model, num_heads, dropout, use_decay=True)
        self.norm_y1 = nn.LayerNorm(d_model)
        self.ffn_y = nn.Sequential(nn.Linear(d_model, 2 * d_model), nn.GELU(), nn.Dropout(dropout), nn.Linear(2 * d_model, d_model))
        self.norm_y2 = nn.LayerNorm(d_model)

        self.retriever = _MonotonicCausalAttentionLayer(d_model, num_heads, dropout, use_decay=True)
        self.norm_h1 = nn.LayerNorm(d_model)
        self.readout = nn.Sequential(
            nn.Linear(2 * d_model, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, 1),
        )
        self.h_init = nn.Parameter(torch.zeros(d_model))
        self.dropout = nn.Dropout(dropout)
        if self.d_post_diag > 0:
            # Causal post-diagnostic projection added strictly to experience stream y
            self.W_post = nn.Linear(self.d_post_diag, d_model, bias=False)
        else:
            self.W_post = None

    def forward(self, batch: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        q_seq = batch["q_seq"].long()
        r_seq = batch["r_seq"].long()
        seq_mask = batch.get("seq_mask")
        leaf_kcs, leaf_kc_mask = _extract_batch_kcs(batch, self.bank_leaf_kcs, self.bank_kc_mask)

        c = _pool_kcs(self.kc_emb, leaf_kcs, leaf_kc_mask)
        d = _pool_kcs(self.kc_var, leaf_kcs, leaf_kc_mask)
        mu = self.q_diff(q_seq)  # [B, L, 1]

        if self.use_early_fusion and self.mm_bank is not None and self.mm_proj is not None:
            mm_emb = self.mm_proj(self.mm_bank[q_seq].float())
            c = c + mm_emb

        x = c + mu * d
        y = c + self.r_emb(r_seq) + mu * self.f_r_emb(r_seq)
        if self.W_post is not None and "post_diag_vec" in batch and batch["post_diag_vec"] is not None:
            # retriever masks tau >= t (include_self=False), so target step t never sees post_diag_vec[:, t]
            y = y + self.W_post(batch["post_diag_vec"].to(device=q_seq.device, dtype=torch.float32))

        tx = self.norm_x1(x + self.dropout(self.enc_x(x, x, x, include_self=True, key_mask=seq_mask)))
        tx = self.norm_x2(tx + self.dropout(self.ffn_x(tx)))

        ty = self.norm_y1(y + self.dropout(self.enc_y(y, y, y, include_self=True, key_mask=seq_mask)))
        ty = self.norm_y2(ty + self.dropout(self.ffn_y(ty)))

        h = self.norm_h1(self.retriever(tx, tx, ty, include_self=False, key_mask=seq_mask))
        h = h.clone()
        h[:, 0, :] = self.h_init.unsqueeze(0).expand(q_seq.size(0), self.d_model)

        logits = self.readout(torch.cat([h, tx], dim=-1)).squeeze(-1).float()
        return {"logits": logits, "probs": torch.sigmoid(logits)}


class SimpleKTBaseline(nn.Module):
    """
    simpleKT (Liu et al., ICLR 2023): Rasch embeddings + unstacked scaled dot-product
    attention without monotonic distance decay or self-attention encoders.
    """

    def __init__(
        self,
        num_questions: int,
        num_kcs: int,
        d_model: int = 128,
        num_heads: int = 4,
        dropout: float = 0.15,
        max_seq_len: int = 200,
        static_item_bank: Optional[Dict[str, torch.Tensor]] = None,
    ):
        super().__init__()
        self.d_model = d_model
        self.kc_emb = nn.Embedding(num_kcs, d_model)
        self.kc_var = nn.Embedding(num_kcs, d_model)
        self.q_diff = nn.Embedding(num_questions, 1)
        self.r_emb = nn.Embedding(2, d_model)
        self.f_r_emb = nn.Embedding(2, d_model)
        nn.init.normal_(self.kc_emb.weight, std=0.02)
        nn.init.normal_(self.kc_var.weight, std=0.02)
        nn.init.zeros_(self.q_diff.weight)
        nn.init.normal_(self.r_emb.weight, std=0.02)
        nn.init.normal_(self.f_r_emb.weight, std=0.02)

        if static_item_bank is not None:
            self.register_buffer("bank_leaf_kcs", static_item_bank["question_leaf_kcs"].long(), persistent=False)
            self.register_buffer("bank_kc_mask", static_item_bank["question_kc_mask"].bool(), persistent=False)
        else:
            self.bank_leaf_kcs = None
            self.bank_kc_mask = None

        self.retriever = _MonotonicCausalAttentionLayer(d_model, num_heads, dropout, use_decay=False)
        self.norm_h = nn.LayerNorm(d_model)
        self.readout = nn.Sequential(
            nn.Linear(2 * d_model, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, 1),
        )
        self.h_init = nn.Parameter(torch.zeros(d_model))

    def forward(self, batch: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        q_seq = batch["q_seq"].long()
        r_seq = batch["r_seq"].long()
        leaf_kcs, leaf_kc_mask = _extract_batch_kcs(batch, self.bank_leaf_kcs, self.bank_kc_mask)
        c = _pool_kcs(self.kc_emb, leaf_kcs, leaf_kc_mask)
        d = _pool_kcs(self.kc_var, leaf_kcs, leaf_kc_mask)
        mu = self.q_diff(q_seq)
        x = c + mu * d
        y = c + self.r_emb(r_seq) + mu * self.f_r_emb(r_seq)

        h = self.norm_h(self.retriever(x, x, y, include_self=False))
        h = h.clone()
        h[:, 0, :] = self.h_init.unsqueeze(0).expand(q_seq.size(0), self.d_model)
        logits = self.readout(torch.cat([h, x], dim=-1)).squeeze(-1).float()
        return {"logits": logits, "probs": torch.sigmoid(logits)}


class SAINTPlusBaseline(nn.Module):
    """
    SAINT+ (Choi et al., 2020; Shin et al., 2021): Separate Causal Transformer Encoder
    over exercises and Causal Transformer Decoder over shifted responses + lag-time embeddings.
    """

    def __init__(
        self,
        num_questions: int,
        num_kcs: int,
        d_model: int = 128,
        num_heads: int = 4,
        num_layers: int = 2,
        dropout: float = 0.15,
        max_seq_len: int = 200,
        static_item_bank: Optional[Dict[str, torch.Tensor]] = None,
    ):
        super().__init__()
        self.d_model = d_model
        self.q_emb = nn.Embedding(num_questions, d_model)
        self.kc_emb = nn.Embedding(num_kcs, d_model)
        self.pos_emb = nn.Embedding(max_seq_len, d_model)
        self.r_emb = nn.Embedding(3, d_model)  # 0=wrong, 1=correct, 2=start_token
        self.lag_proj = nn.Linear(1, d_model)
        nn.init.normal_(self.q_emb.weight, std=0.02)
        nn.init.normal_(self.kc_emb.weight, std=0.02)

        if static_item_bank is not None:
            self.register_buffer("bank_leaf_kcs", static_item_bank["question_leaf_kcs"].long(), persistent=False)
            self.register_buffer("bank_kc_mask", static_item_bank["question_kc_mask"].bool(), persistent=False)
        else:
            self.bank_leaf_kcs = None
            self.bank_kc_mask = None

        enc_layer = nn.TransformerEncoderLayer(d_model, num_heads, 2 * d_model, dropout, activation="gelu", batch_first=True)
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=num_layers)
        dec_layer = nn.TransformerDecoderLayer(d_model, num_heads, 2 * d_model, dropout, activation="gelu", batch_first=True)
        self.decoder = nn.TransformerDecoder(dec_layer, num_layers=num_layers)
        self.out = nn.Linear(d_model, 1)

    def forward(self, batch: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        q_seq = batch["q_seq"].long()
        r_seq = batch["r_seq"].long()
        B, L = q_seq.shape
        device = q_seq.device
        leaf_kcs, leaf_kc_mask = _extract_batch_kcs(batch, self.bank_leaf_kcs, self.bank_kc_mask)

        pos = torch.arange(L, device=device).unsqueeze(0).expand(B, L)
        pe = self.pos_emb(pos)
        ex_in = self.q_emb(q_seq) + _pool_kcs(self.kc_emb, leaf_kcs, leaf_kc_mask) + pe

        # Shift responses right by 1 so decoder step t only sees r_{<t} (strictly causal)
        shifted_r = torch.full((B, L), 2, dtype=torch.long, device=device)
        shifted_r[:, 1:] = r_seq[:, :-1]
        lag = batch.get("norm_delta_t_lag", batch.get("delta_t_lag", torch.zeros_like(q_seq, dtype=torch.float32)))
        lag = torch.clamp(lag.float(), 0.0, 1.0).unsqueeze(-1)
        dec_in = self.r_emb(shifted_r) + self.lag_proj(lag) + pe

        causal = torch.triu(torch.ones(L, L, device=device, dtype=torch.bool), diagonal=1)
        mem = self.encoder(ex_in, mask=causal)
        dec = self.decoder(dec_in, mem, tgt_mask=causal, memory_mask=causal)
        logits = self.out(dec).squeeze(-1).float()
        return {"logits": logits, "probs": torch.sigmoid(logits)}


class DeepIRTBaseline(nn.Module):
    """
    Deep-IRT (Yeung, EDM 2019): DKVMN key-value dynamic memory paired with 1PL-IRT readout.
    """

    def __init__(
        self,
        num_questions: int,
        num_kcs: int,
        d_model: int = 128,
        memory_size: int = 50,
        dropout: float = 0.15,
        static_item_bank: Optional[Dict[str, torch.Tensor]] = None,
    ):
        super().__init__()
        self.d_model = d_model
        self.memory_size = memory_size
        self.q_emb = nn.Embedding(num_questions, d_model)
        self.kc_emb = nn.Embedding(num_kcs, d_model)
        self.qa_emb = nn.Embedding(2 * num_kcs, d_model)
        self.q_diff_emb = nn.Embedding(num_questions, d_model)

        self.M_k = nn.Parameter(torch.randn(memory_size, d_model) * 0.05)
        self.M_v_init = nn.Parameter(torch.randn(memory_size, d_model) * 0.05)
        self.erase_fc = nn.Linear(d_model, d_model)
        self.add_fc = nn.Linear(d_model, d_model)

        self.f_theta = nn.Sequential(nn.Linear(2 * d_model, d_model), nn.Tanh(), nn.Dropout(dropout), nn.Linear(d_model, 1))
        self.f_b = nn.Sequential(nn.Linear(d_model, d_model), nn.Tanh(), nn.Dropout(dropout), nn.Linear(d_model, 1))

        if static_item_bank is not None:
            self.register_buffer("bank_leaf_kcs", static_item_bank["question_leaf_kcs"].long(), persistent=False)
            self.register_buffer("bank_kc_mask", static_item_bank["question_kc_mask"].bool(), persistent=False)
        else:
            self.bank_leaf_kcs = None
            self.bank_kc_mask = None

    def forward(self, batch: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        q_seq = batch["q_seq"].long()
        r_seq = batch["r_seq"].long()
        B, L = q_seq.shape
        leaf_kcs, leaf_kc_mask = _extract_batch_kcs(batch, self.bank_leaf_kcs, self.bank_kc_mask)

        k_t = self.q_emb(q_seq) + _pool_kcs(self.kc_emb, leaf_kcs, leaf_kc_mask)  # [B, L, d]
        primary_kc = leaf_kcs[:, :, 0]
        qa_idx = primary_kc + r_seq * self.kc_emb.num_embeddings
        v_t = self.qa_emb(qa_idx)  # [B, L, d]

        # Attention weights w_t over memory slots [B, L, M]
        w_all = F.softmax(torch.matmul(k_t, self.M_k.t()), dim=-1)
        erase_all = torch.sigmoid(self.erase_fc(v_t))
        add_all = torch.tanh(self.add_fc(v_t))

        M_v = self.M_v_init.unsqueeze(0).expand(B, self.memory_size, self.d_model).clone()
        read_list = []
        for t in range(L):
            wt = w_all[:, t, :]  # [B, M]
            # Read BEFORE updating with step t's response (strictly causal)
            rt = torch.bmm(wt.unsqueeze(1), M_v).squeeze(1)  # [B, d]
            read_list.append(rt)
            et = erase_all[:, t, :].unsqueeze(1)  # [B, 1, d]
            at = add_all[:, t, :].unsqueeze(1)    # [B, 1, d]
            w_exp = wt.unsqueeze(-1)              # [B, M, 1]
            M_v = M_v * (1.0 - w_exp * et) + w_exp * at

        read_seq = torch.stack(read_list, dim=1)  # [B, L, d]
        theta = self.f_theta(torch.cat([read_seq, k_t], dim=-1)).squeeze(-1).float()
        beta = self.f_b(self.q_diff_emb(q_seq) + _pool_kcs(self.kc_emb, leaf_kcs, leaf_kc_mask)).squeeze(-1).float()
        logits = 3.0 * (theta - beta)
        return {"logits": logits, "probs": torch.sigmoid(logits)}


class QIKTBaseline(nn.Module):
    """
    QIKT (Chen et al., AAAI 2023): Question-centric & KC-centric dual LSTM tracing
    with IRT-style additive combination.
    """

    def __init__(
        self,
        num_questions: int,
        num_kcs: int,
        d_model: int = 128,
        dropout: float = 0.15,
        static_item_bank: Optional[Dict[str, torch.Tensor]] = None,
        d_post_diag: int = 0,
    ):
        super().__init__()
        self.d_model = d_model
        self.d_post_diag = int(d_post_diag)
        self.q_emb = nn.Embedding(num_questions, d_model)
        self.kc_emb = nn.Embedding(num_kcs, d_model)
        self.r_emb = nn.Embedding(3, d_model)  # 0, 1, 2=start
        self.q_bias = nn.Embedding(num_questions, 1)
        self.kc_bias = nn.Embedding(num_kcs, 1)
        nn.init.zeros_(self.q_bias.weight)
        nn.init.zeros_(self.kc_bias.weight)

        if self.d_post_diag > 0:
            # Causal post-diagnostic projection shifted right by 1 step before entering LSTMs
            self.W_post = nn.Linear(self.d_post_diag, d_model, bias=False)
        else:
            self.W_post = None

        self.lstm_q = nn.LSTM(2 * d_model, d_model, batch_first=True)
        self.lstm_c = nn.LSTM(2 * d_model, d_model, batch_first=True)
        self.proj_q = nn.Sequential(nn.Linear(2 * d_model, d_model), nn.GELU(), nn.Dropout(dropout), nn.Linear(d_model, 1))
        self.proj_c = nn.Sequential(nn.Linear(2 * d_model, d_model), nn.GELU(), nn.Dropout(dropout), nn.Linear(d_model, 1))

        if static_item_bank is not None:
            self.register_buffer("bank_leaf_kcs", static_item_bank["question_leaf_kcs"].long(), persistent=False)
            self.register_buffer("bank_kc_mask", static_item_bank["question_kc_mask"].bool(), persistent=False)
        else:
            self.bank_leaf_kcs = None
            self.bank_kc_mask = None

    def forward(self, batch: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        q_seq = batch["q_seq"].long()
        r_seq = batch["r_seq"].long()
        B, L = q_seq.shape
        device = q_seq.device
        leaf_kcs, leaf_kc_mask = _extract_batch_kcs(batch, self.bank_leaf_kcs, self.bank_kc_mask)

        qv = self.q_emb(q_seq)
        cv = _pool_kcs(self.kc_emb, leaf_kcs, leaf_kc_mask)

        # Shift historical inputs right by 1 so hidden state at step t depends only on <= t-1
        prev_q = torch.zeros_like(qv)
        prev_c = torch.zeros_like(cv)
        prev_r = torch.full((B, L), 2, dtype=torch.long, device=device)
        prev_q[:, 1:] = qv[:, :-1]
        prev_c[:, 1:] = cv[:, :-1]
        prev_r[:, 1:] = r_seq[:, :-1]
        rv = self.r_emb(prev_r)
        if self.W_post is not None:
            prev_post = torch.zeros((B, L, self.d_post_diag), dtype=torch.float32, device=device)
            if "post_diag_vec" in batch and batch["post_diag_vec"] is not None:
                prev_post[:, 1:, :] = batch["post_diag_vec"][:, :-1, :].to(device=device, dtype=torch.float32)
            rv = rv + self.W_post(prev_post)

        hq, _ = self.lstm_q(torch.cat([prev_q, rv], dim=-1))
        hc, _ = self.lstm_c(torch.cat([prev_c, rv], dim=-1))

        score_q = self.proj_q(torch.cat([hq, qv], dim=-1)).squeeze(-1).float() - self.q_bias(q_seq).squeeze(-1).float()
        kc_b = _pool_kcs(self.kc_bias, leaf_kcs, leaf_kc_mask).squeeze(-1).float()
        score_c = self.proj_c(torch.cat([hc, cv], dim=-1)).squeeze(-1).float() - kc_b
        logits = score_q + score_c
        return {"logits": logits, "probs": torch.sigmoid(logits)}


def build_sota_baseline(
    model_name: str,
    num_questions: int,
    num_kcs: int,
    d_model: int = 128,
    dropout: float = 0.15,
    max_seq_len: int = 200,
    static_item_bank: Optional[Dict[str, torch.Tensor]] = None,
    d_post_diag: int = 0,
) -> nn.Module:
    """Factory function instantiating any competitive SOTA KT baseline."""
    key = model_name.lower().strip()
    if key == "akt_id":
        return AKTBaseline(num_questions, num_kcs, d_model=d_model, dropout=dropout, max_seq_len=max_seq_len, static_item_bank=static_item_bank, use_early_fusion=False, d_post_diag=d_post_diag)
    if key == "akt_early_fusion":
        return AKTBaseline(num_questions, num_kcs, d_model=d_model, dropout=dropout, max_seq_len=max_seq_len, static_item_bank=static_item_bank, use_early_fusion=True, d_post_diag=d_post_diag)
    if key == "akt_early_fusion_vpost":
        return AKTBaseline(num_questions, num_kcs, d_model=d_model, dropout=dropout, max_seq_len=max_seq_len, static_item_bank=static_item_bank, use_early_fusion=True, d_post_diag=d_post_diag if d_post_diag > 0 else 8)
    if key == "simplekt":
        return SimpleKTBaseline(num_questions, num_kcs, d_model=d_model, dropout=dropout, max_seq_len=max_seq_len, static_item_bank=static_item_bank)
    if key == "saint_plus":
        return SAINTPlusBaseline(num_questions, num_kcs, d_model=d_model, dropout=dropout, max_seq_len=max_seq_len, static_item_bank=static_item_bank)
    if key == "deep_irt":
        return DeepIRTBaseline(num_questions, num_kcs, d_model=d_model, dropout=dropout, static_item_bank=static_item_bank)
    if key == "qikt":
        return QIKTBaseline(num_questions, num_kcs, d_model=d_model, dropout=dropout, static_item_bank=static_item_bank, d_post_diag=d_post_diag)
    if key == "qikt_vpost":
        return QIKTBaseline(num_questions, num_kcs, d_model=d_model, dropout=dropout, static_item_bank=static_item_bank, d_post_diag=d_post_diag if d_post_diag > 0 else 8)
    raise ValueError(f"Unknown SOTA KT baseline: {model_name}")


class SOTABaselineTrainer:
    """
    Unified Trainer for competitive SOTA KT baselines under identical optimization
    schedule as ACDMMKTv3Trainer (AdamW, Cosine Annealing, Early Stopping on Val Micro AUC).
    """

    def __init__(
        self,
        model: nn.Module,
        train_loader: DataLoader,
        val_loader: DataLoader,
        test_loader: Optional[DataLoader] = None,
        lr: float = 1e-3,
        weight_decay: float = 1e-4,
        max_grad_norm: float = 1.0,
        patience: int = 10,
        warmup_epochs: int = 2,
        eta_min: float = 1e-5,
        device: Optional[Union[str, torch.device]] = None,
        precision: str = "fp32",
        grad_accum_steps: int = 1,
        save_dir: str = "outputs/checkpoints/sota_baselines",
        logger: Optional[Any] = None,
    ):
        if device is None:
            if torch.cuda.is_available():
                self.device = torch.device("cuda:0")
            elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
                self.device = torch.device("mps")
            else:
                self.device = torch.device("cpu")
        else:
            self.device = torch.device(device) if isinstance(device, str) else device

        self.precision = precision
        self.use_amp = (precision in ("amp_fp16", "amp_bf16")) and (self.device.type == "cuda")
        self.amp_dtype = torch.bfloat16 if precision == "amp_bf16" else torch.float16
        self.use_scaler = (precision == "amp_fp16") and (self.device.type == "cuda")

        self.model = model.to(self.device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.test_loader = test_loader
        self.lr = lr
        self.weight_decay = weight_decay
        self.max_grad_norm = max_grad_norm
        self.patience = patience
        self.warmup_epochs = warmup_epochs
        self.eta_min = eta_min
        self.grad_accum_steps = grad_accum_steps
        self.save_dir = save_dir
        self.logger = logger or get_logger("sota_kt_trainer")
        os.makedirs(self.save_dir, exist_ok=True)

        self.criterion = MaskedBCELoss()
        self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=lr, weight_decay=weight_decay)
        try:
            self.scaler = torch.amp.GradScaler("cuda", enabled=self.use_scaler)
        except Exception:
            self.scaler = torch.cuda.amp.GradScaler(enabled=self.use_scaler)

    def _build_scheduler(self, num_epochs: int) -> torch.optim.lr_scheduler.LambdaLR:
        w = self.warmup_epochs

        def lr_lambda(epoch: int) -> float:
            if epoch < w:
                return float(epoch + 1) / float(max(1, w))
            prog = float(epoch - w) / float(max(1, num_epochs - w))
            c = 0.5 * (1.0 + np.cos(np.pi * prog))
            return float(self.eta_min / self.lr + (1.0 - self.eta_min / self.lr) * c)

        return torch.optim.lr_scheduler.LambdaLR(self.optimizer, lr_lambda=lr_lambda)

    @torch.no_grad()
    def evaluate(self, loader: DataLoader) -> Tuple[Dict[str, float], np.ndarray, np.ndarray]:
        self.model.eval()
        preds_all, targets_all = [], []
        for batch in loader:
            batch = {k: (v.to(self.device, non_blocking=True) if isinstance(v, torch.Tensor) else v) for k, v in batch.items()}
            out = self.model(batch)
            em = batch.get("eval_mask", batch["loss_mask"]).bool()
            if em.any():
                preds_all.append(out["probs"][em].detach().cpu().numpy())
                targets_all.append(batch["r_seq"][em].detach().cpu().numpy())
        p_np = np.concatenate(preds_all) if preds_all else np.array([], dtype=np.float32)
        t_np = np.concatenate(targets_all) if targets_all else np.array([], dtype=np.int64)
        return calculate_metrics(p_np, t_np), p_np, t_np

    def train(self, num_epochs: int = 50) -> Dict[str, Any]:
        scheduler = self._build_scheduler(num_epochs)
        best_val_auc = 0.0
        best_epoch = 0
        patience_cnt = 0
        best_path = os.path.join(self.save_dir, "best_model.pt")
        t0 = time.time()

        for epoch in range(num_epochs):
            self.model.train()
            self.optimizer.zero_grad()
            tot_loss, nb = 0.0, 0
            for b_idx, batch in enumerate(self.train_loader):
                batch = {k: (v.to(self.device, non_blocking=True) if isinstance(v, torch.Tensor) else v) for k, v in batch.items()}
                if self.use_amp:
                    with torch.amp.autocast("cuda", dtype=self.amp_dtype):
                        out = self.model(batch)
                        loss = self.criterion(out["logits"], batch["r_seq"], batch["loss_mask"]) / self.grad_accum_steps
                    if self.use_scaler:
                        self.scaler.scale(loss).backward()
                        if (b_idx + 1) % self.grad_accum_steps == 0 or (b_idx + 1) == len(self.train_loader):
                            self.scaler.unscale_(self.optimizer)
                            clip_grad_norm_(self.model.parameters(), self.max_grad_norm)
                            self.scaler.step(self.optimizer)
                            self.scaler.update()
                            self.optimizer.zero_grad()
                    else:
                        loss.backward()
                        if (b_idx + 1) % self.grad_accum_steps == 0 or (b_idx + 1) == len(self.train_loader):
                            clip_grad_norm_(self.model.parameters(), self.max_grad_norm)
                            self.optimizer.step()
                            self.optimizer.zero_grad()
                else:
                    out = self.model(batch)
                    loss = self.criterion(out["logits"], batch["r_seq"], batch["loss_mask"]) / self.grad_accum_steps
                    loss.backward()
                    if (b_idx + 1) % self.grad_accum_steps == 0 or (b_idx + 1) == len(self.train_loader):
                        clip_grad_norm_(self.model.parameters(), self.max_grad_norm)
                        self.optimizer.step()
                        self.optimizer.zero_grad()

                tot_loss += loss.item() * self.grad_accum_steps
                nb += 1

            val_m, _, _ = self.evaluate(self.val_loader)
            scheduler.step()
            if val_m["auc"] > best_val_auc:
                best_val_auc = val_m["auc"]
                best_epoch = epoch
                patience_cnt = 0
                torch.save({"epoch": epoch, "model_state_dict": self.model.state_dict(), "best_val_auc": best_val_auc}, best_path)
            else:
                patience_cnt += 1

            self.logger.info(f"Epoch [{epoch+1:02d}/{num_epochs:02d}] Loss={tot_loss/max(1,nb):.4f} Val AUC={val_m['auc']:.4f} Best={best_val_auc:.4f}")
            if patience_cnt >= self.patience:
                break

        test_m = {}
        if self.test_loader is not None and os.path.exists(best_path):
            ckpt = torch.load(best_path, map_location=self.device, weights_only=False)
            self.model.load_state_dict(ckpt["model_state_dict"])
            test_m, preds, targets = self.evaluate(self.test_loader)
            np.save(os.path.join(self.save_dir, "test_predictions.npy"), preds)
            np.save(os.path.join(self.save_dir, "test_targets.npy"), targets)

        return {
            "best_epoch": best_epoch,
            "best_val_auc": best_val_auc,
            "test_metrics": test_m,
            "total_time_mins": (time.time() - t0) / 60.0,
        }
