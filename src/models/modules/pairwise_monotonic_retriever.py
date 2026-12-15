"""
Subsystem 3 for ACD-MMKTv3.1: Query-Decoupled Dual-Stream Encoder & Pairwise Real-Time Monotonic Retriever.

Implements Section 3 of docs/models/ACD-MMKTv3.1.md:
- Stream 1 (Query-Decoupled Exercise Streams):
  * Optional shared Causal Self-Attention (use_exercise_attn=True standard, or False for lightweight variant)
    applied independently to historical key stream x_{1:t-1} and difficulty-free query stream x_query_{1:t}.
  * Strictly guarantees d(h_t) / d(tilde_mu_{q,t}) == 0.
- Stream 2 (Atomic Empirical Experience Stream):
  * Never passes through cross-step self-attention (prevents over-smoothing and preserves Tier-4 attribution).
  * Optionally incorporates causal post-diagnostic vector v_post_tau^diag for tau < t (Eedi).
- Pairwise Real-Time Ebbinghaus Monotonic Retriever:
  * Reconstructs exact pairwise elapsed time tilde_Delta_t_pair(t, tau) in [0, 1].
  * Per-head independent Softplus positive decay rates (theta_step, theta_time, theta_kc)
    plus explicit modulation scalars (eta_first, eta_batch) for kc_first_flag and batch_flag.
"""

import math
from typing import Optional, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F


_LOG1P_1E7 = math.log1p(1e7)


class PairwiseMonotonicRetriever(nn.Module):
    """
    Subsystem 3 of ACD-MMKTv3.1: Query-Decoupled Dual-Stream Encoder
    & Pairwise Real-Time Ebbinghaus Monotonic Retriever.
    """

    def __init__(
        self,
        d_model: int = 128,
        num_heads: int = 4,
        max_seq_len: int = 200,
        dropout: float = 0.15,
        d_post_diag: int = 0,
        use_exercise_attn: bool = True,
        kc_aware_decay: bool = False,
        split_batch_signal: bool = False,
    ):
        """
        Initialize PairwiseMonotonicRetriever.

        Args:
            d_model: Latent embedding dimension (128).
            num_heads: Number of monotonic retrieval heads M (4).
            max_seq_len: Maximum sequence length (200).
            dropout: Dropout probability (0.15).
            d_post_diag: Dimensionality of causal post-response diagnostic vector v_post^diag (0 or 8).
            use_exercise_attn: Whether to apply Causal Self-Attention on Stream 1 (True=standard, False=lite).
            kc_aware_decay: Whether to split step distance |t-tau| into same-KC vs other-KC intervening counts.
            split_batch_signal: Whether to split batch_flag into is_zero_dt and same_quiz_pair(t, tau).
        """
        super().__init__()
        self.d_model = int(d_model)
        self.num_heads = int(num_heads)
        self.max_seq_len = int(max_seq_len)
        self.use_exercise_attn = bool(use_exercise_attn)
        self.kc_aware_decay = bool(kc_aware_decay)
        self.split_batch_signal = bool(split_batch_signal)
        self.head_dim = self.d_model // self.num_heads

        # 3.1 Stream 1: Optional Causal Self-Attention over exercise representations
        if self.use_exercise_attn:
            self.exercise_causal_attn = nn.MultiheadAttention(
                embed_dim=self.d_model,
                num_heads=self.num_heads,
                dropout=dropout,
                batch_first=True,
            )
            self.norm_exercise = nn.LayerNorm(self.d_model)
        else:
            self.exercise_causal_attn = None
            self.norm_exercise = None

        # 3.1 Stream 2: Atomic Empirical Experience Stream (never smoothed across steps)
        self.v_correct = nn.Parameter(torch.randn(self.d_model))
        self.v_wrong = nn.Parameter(torch.randn(self.d_model))
        self.f_correct = nn.Parameter(torch.randn(self.d_model))
        self.f_wrong = nn.Parameter(torch.randn(self.d_model))
        nn.init.normal_(self.v_correct, std=0.02)
        nn.init.normal_(self.v_wrong, std=0.02)
        nn.init.normal_(self.f_correct, std=0.02)
        nn.init.normal_(self.f_wrong, std=0.02)

        self.W_exp_1 = nn.Linear(self.d_model, self.d_model, bias=False)
        self.W_exp_0 = nn.Linear(self.d_model, self.d_model, bias=False)
        self.norm_y = nn.LayerNorm(self.d_model)

        if d_post_diag > 0:
            self.W_post = nn.Linear(int(d_post_diag), self.d_model, bias=False)
        else:
            self.W_post = None

        # 3.2 Monotonic Knowledge Retriever Projections
        self.W_Q_ret = nn.Linear(self.d_model, self.d_model, bias=False)
        self.W_K_ret = nn.Linear(self.d_model, self.d_model, bias=False)
        self.W_V_ret = nn.Linear(self.d_model, self.d_model, bias=False)
        self.out_proj = nn.Linear(self.d_model, self.d_model, bias=False)

        # Clean per-head Ebbinghaus decay rates & binary temporal flag modulations
        if self.kc_aware_decay:
            self.omega_step = None
            self.omega_same = nn.Parameter(torch.full((self.num_heads,), -2.25))
            self.omega_other = nn.Parameter(torch.full((self.num_heads,), -2.25))
        else:
            self.omega_step = nn.Parameter(torch.full((self.num_heads,), -2.25))
            self.omega_same = None
            self.omega_other = None

        self.omega_time = nn.Parameter(torch.zeros(self.num_heads))
        self.omega_kc = nn.Parameter(torch.zeros(self.num_heads))
        self.eta_first = nn.Parameter(torch.zeros(self.num_heads))

        if self.split_batch_signal:
            self.eta_batch = None
            self.eta_zero_dt = nn.Parameter(torch.zeros(self.num_heads))
            self.eta_same_quiz = nn.Parameter(torch.zeros(self.num_heads))
        else:
            self.eta_batch = nn.Parameter(torch.zeros(self.num_heads))
            self.eta_zero_dt = None
            self.eta_same_quiz = None

        self.h_init = nn.Parameter(torch.randn(self.d_model))
        nn.init.normal_(self.h_init, std=0.02)

        self.norm_h = nn.LayerNorm(self.d_model)
        self.dropout = nn.Dropout(dropout)

    def _run_causal_attn(self, mha: nn.MultiheadAttention, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """Execute causal MultiheadAttention with MPS fallback when need_weights=False is unsupported."""
        try:
            out, _ = mha(x, x, x, attn_mask=mask, need_weights=False)
        except NotImplementedError:
            out, _ = mha(x, x, x, attn_mask=mask, need_weights=True)
        return out

    def compute_experience_stream(
        self,
        c_C_seq: torch.Tensor,
        mu_q_seq: torch.Tensor,
        d_q_seq: torch.Tensor,
        r_seq: torch.Tensor,
        v_post_diag: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Compute atomic empirical experience vectors y_tau in R^{d_model} for tau < t.
        Strictly excludes cross-step Self-Attention to preserve Tier-4 attribution.
        """
        B, L, _ = c_C_seq.shape
        r_float = r_seq.unsqueeze(-1).float()
        mu_float = mu_q_seq.view(B, L, 1).float()

        base_exp = c_C_seq + r_float * self.v_correct + (1.0 - r_float) * self.v_wrong
        mod_1 = self.f_correct + self.W_exp_1(d_q_seq)
        mod_0 = self.f_wrong + self.W_exp_0(d_q_seq)
        mod_term = mu_float * (r_float * mod_1 + (1.0 - r_float) * mod_0)

        y_atomic = base_exp + mod_term
        if self.W_post is not None and v_post_diag is not None:
            y_atomic = y_atomic + self.W_post(v_post_diag.float())
        return self.norm_y(y_atomic)

    @staticmethod
    def compute_kc_intervening_counts(
        leaf_kcs: torch.Tensor,
        leaf_kc_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Compute strictly causal intervening step counts between target t and past step tau < t:
            n_same_kc(t, tau) = sum_{k=tau+1}^{t-1} I(C_k intersect C_t != empty)
            n_other_kc(t, tau) = max(0, t - tau - 1) - n_same_kc(t, tau)
        Guarantees n_same_kc(t, tau) + n_other_kc(t, tau) == t - tau - 1 for all tau < t,
        without inspecting any future step k >= t.
        """
        B, L, _ = leaf_kcs.shape
        device = leaf_kcs.device
        eq = leaf_kcs.unsqueeze(2).unsqueeze(4) == leaf_kcs.unsqueeze(1).unsqueeze(3)
        valid = leaf_kc_mask.bool().unsqueeze(2).unsqueeze(4) & leaf_kc_mask.bool().unsqueeze(1).unsqueeze(3)
        overlap = (eq & valid).any(dim=(-1, -2)).float()  # [B, L, L]

        cs = overlap.cumsum(dim=-1)  # [B, L, L]
        t_idx = torch.arange(L, device=device)
        prev_idx = torch.clamp(t_idx - 1, min=0)
        cs_before_t = cs[:, t_idx, prev_idx].unsqueeze(-1)  # [B, L, 1]
        cs_before_t = torch.cat([torch.zeros((B, 1, 1), device=device, dtype=cs.dtype), cs_before_t[:, 1:, :]], dim=1)

        strict_lower = torch.tril(torch.ones(L, L, device=device, dtype=torch.bool), diagonal=-1).unsqueeze(0)
        n_same_kc = torch.where(strict_lower, torch.clamp(cs_before_t - cs, min=0.0), torch.zeros_like(cs))
        intervening_total = torch.clamp((t_idx.unsqueeze(1) - t_idx.unsqueeze(0) - 1).float(), min=0.0).unsqueeze(0)
        n_other_kc = torch.where(strict_lower, torch.clamp(intervening_total - n_same_kc, min=0.0), torch.zeros_like(cs))
        return n_same_kc, n_other_kc

    def forward(
        self,
        x_seq: torch.Tensor,
        c_C_seq: torch.Tensor,
        mu_q_seq: torch.Tensor,
        d_q_seq: torch.Tensor,
        r_seq: torch.Tensor,
        delta_t_lag: Optional[torch.Tensor] = None,
        delta_t_kc: Optional[torch.Tensor] = None,
        v_post_diag: Optional[torch.Tensor] = None,
        x_query_seq: Optional[torch.Tensor] = None,
        kc_first_flag: Optional[torch.Tensor] = None,
        batch_flag: Optional[torch.Tensor] = None,
        leaf_kcs: Optional[torch.Tensor] = None,
        leaf_kc_mask: Optional[torch.Tensor] = None,
        quiz_id_seq: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Forward pass for Subsystem 3 of ACD-MMKTv3.1.

        Args:
            x_seq: Difficulty-modulated exercise sequence [B, L, d_model] (keys for tau < t).
            c_C_seq: Core concept sequence [B, L, d_model].
            mu_q_seq: Normalized difficulty sequence [B, L].
            d_q_seq: Content variation sequence [B, L, d_model].
            r_seq: Binary correctness sequence [B, L].
            delta_t_lag: Normalized inter-step lag time in [0, 1], shape [B, L].
            delta_t_kc: Normalized KC revisit lag time in [0, 1], shape [B, L].
            v_post_diag: Optional causal post-diagnostic history vector [B, L, d_post_diag].
            x_query_seq: Difficulty-free exercise query sequence (c_C + d_q) [B, L, d_model].
            kc_first_flag: Binary flag indicating first exposure to the item's KCs [B, L].
            batch_flag: Binary flag indicating simultaneous/batch submission [B, L].

        Returns:
            Tuple of:
                - h_seq: Retrieved latent knowledge state [B, L, d_model] (strictly independent of tilde_mu_t).
                - tilde_x: Contextualized key exercise stream [B, L, d_model].
                - alpha_ret: Head-averaged retrieval attention weights [B, L, L].
        """
        if x_query_seq is None:
            raise ValueError(
                "PairwiseMonotonicRetriever requires difficulty-free x_query_seq "
                "to guarantee exact zero total-derivative leakage d(theta)/d(tilde_mu) == 0."
            )

        B, L, D = x_seq.shape
        device = x_seq.device

        # 3.1 Stream 1: Separate Causal Self-Attention for key stream (x) and query stream (x_query)
        if self.use_exercise_attn and self.exercise_causal_attn is not None and self.norm_exercise is not None:
            causal_mask_ex = torch.triu(torch.ones(L, L, device=device, dtype=torch.bool), diagonal=1)
            ex_k_out = self._run_causal_attn(self.exercise_causal_attn, x_seq, causal_mask_ex)
            tilde_x = self.norm_exercise(x_seq + self.dropout(ex_k_out))

            ex_q_out = self._run_causal_attn(self.exercise_causal_attn, x_query_seq, causal_mask_ex)
            tilde_x_query = self.norm_exercise(x_query_seq + self.dropout(ex_q_out))
        else:
            tilde_x = x_seq
            tilde_x_query = x_query_seq

        # 3.1 Stream 2: Atomic Empirical Experience Stream
        y_seq = self.compute_experience_stream(
            c_C_seq=c_C_seq,
            mu_q_seq=mu_q_seq,
            d_q_seq=d_q_seq,
            r_seq=r_seq,
            v_post_diag=v_post_diag,
        )

        # 3.2 Pairwise Real-Time Ebbinghaus Monotonic Retrieval
        Q = self.W_Q_ret(tilde_x_query).view(B, L, self.num_heads, self.head_dim).transpose(1, 2)
        K = self.W_K_ret(tilde_x).view(B, L, self.num_heads, self.head_dim).transpose(1, 2)
        V = self.W_V_ret(y_seq).view(B, L, self.num_heads, self.head_dim).transpose(1, 2)

        scale_ret = 1.0 / (self.head_dim ** 0.5)
        scores_content = torch.matmul(Q, K.transpose(-2, -1)) * scale_ret  # [B, M, L, L]

        step_indices = torch.arange(L, device=device)
        theta_time = F.softplus(self.omega_time).view(1, self.num_heads, 1, 1)
        theta_kc = F.softplus(self.omega_kc).view(1, self.num_heads, 1, 1)

        if self.kc_aware_decay and self.omega_same is not None and self.omega_other is not None:
            if leaf_kcs is None or leaf_kc_mask is None:
                raise ValueError("leaf_kcs and leaf_kc_mask must be provided when kc_aware_decay=True.")
            n_same_kc, n_other_kc = self.compute_kc_intervening_counts(leaf_kcs, leaf_kc_mask)
            theta_same = F.softplus(self.omega_same).view(1, self.num_heads, 1, 1)
            theta_other = F.softplus(self.omega_other).view(1, self.num_heads, 1, 1)
            penalty = theta_same * n_same_kc.unsqueeze(1) + theta_other * n_other_kc.unsqueeze(1)
        else:
            pos_dist = torch.clamp(step_indices.unsqueeze(1) - step_indices.unsqueeze(0), min=0).float()
            theta_step = F.softplus(self.omega_step).view(1, self.num_heads, 1, 1)
            penalty = theta_step * pos_dist.unsqueeze(0).unsqueeze(0)

        if delta_t_lag is not None:
            # Reconstruct pairwise elapsed real time tilde_Delta_t_pair(t, tau) in [0, 1]
            dt_sec = torch.expm1(torch.clamp(delta_t_lag.float(), 0.0, 1.0) * _LOG1P_1E7)
            t_cum = torch.cumsum(dt_sec, dim=-1)  # [B, L]
            pw_dt = torch.clamp(t_cum.unsqueeze(-1) - t_cum.unsqueeze(-2), min=0.0)  # [B, L, L]
            pw_norm = (torch.log1p(pw_dt) / _LOG1P_1E7).unsqueeze(1)  # [B, 1, L, L]
            penalty = penalty + theta_time * pw_norm

        if delta_t_kc is not None:
            penalty = penalty + theta_kc * delta_t_kc.float().unsqueeze(1).unsqueeze(2)

        extra_bias = 0.0
        if kc_first_flag is not None:
            extra_bias = extra_bias + self.eta_first.view(1, self.num_heads, 1, 1) * kc_first_flag.float().unsqueeze(1).unsqueeze(2)
        if self.split_batch_signal and self.eta_zero_dt is not None and self.eta_same_quiz is not None:
            if delta_t_lag is not None:
                is_zero_dt = (delta_t_lag.float() <= 1e-8).float()
                is_zero_dt[:, 0] = 0.0
                extra_bias = extra_bias + self.eta_zero_dt.view(1, self.num_heads, 1, 1) * is_zero_dt.unsqueeze(1).unsqueeze(2)
            if quiz_id_seq is not None:
                valid_q = quiz_id_seq >= 0
                same_quiz_pair = (
                    (quiz_id_seq.unsqueeze(2) == quiz_id_seq.unsqueeze(1))
                    & valid_q.unsqueeze(2)
                    & valid_q.unsqueeze(1)
                ).float()  # [B, L, L]
                extra_bias = extra_bias + self.eta_same_quiz.view(1, self.num_heads, 1, 1) * same_quiz_pair.unsqueeze(1)
        elif batch_flag is not None and self.eta_batch is not None:
            extra_bias = extra_bias + self.eta_batch.view(1, self.num_heads, 1, 1) * batch_flag.float().unsqueeze(1).unsqueeze(2)

        ret_scores = scores_content - penalty + extra_bias

        # Strict causal masking: step t attends strictly to tau < t (diagonal=0 masked)
        strict_causal_mask = torch.triu(torch.ones(L, L, device=device, dtype=torch.bool), diagonal=0)
        ret_scores_masked = ret_scores.masked_fill(strict_causal_mask.unsqueeze(0).unsqueeze(0), -1e9)
        ret_scores_safe = ret_scores_masked.clone()
        ret_scores_safe[:, :, 0, :] = 0.0

        attn_weights = F.softmax(ret_scores_safe.float(), dim=-1).type_as(ret_scores)
        attn_weights = attn_weights.masked_fill(strict_causal_mask.unsqueeze(0).unsqueeze(0), 0.0)
        attn_weights[:, :, 0, :] = 0.0

        h_multihead = torch.matmul(attn_weights, V)
        h_multihead = h_multihead.transpose(1, 2).contiguous().view(B, L, D)
        h_ret = self.norm_h(self.out_proj(h_multihead))

        h_seq = h_ret.clone()
        h_seq[:, 0, :] = self.h_init.unsqueeze(0).expand(B, D)
        alpha_ret = attn_weights.mean(dim=1)

        return h_seq, tilde_x, alpha_ret
