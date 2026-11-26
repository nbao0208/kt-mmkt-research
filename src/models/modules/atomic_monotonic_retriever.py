"""
Subsystem 3: Dual-Stream Asymmetric Encoder & Unpolluted Monotonic Knowledge Retriever.
Implements the exact mathematical specification for ACD-MMKTv3 (Section 3, Subsystem 3),
plus backward-compatible architectural ablations and mathematical repairs (C9, C10, C12):
- use_exercise_attn: True (default) or False (simpleKT-style no causal attn on x).
- polluted_experience_attn / polluted_experience_layers: 1 or 2 stacked causal attn layers on y.
- use_exp_d_mod: True (default) or False (ablate W_exp^(r) d^q term in y_tau).
- query_decoupled: False (default) or True (Bottleneck 2 Repair: decouple target query
  from mu_{q,t} using difficulty-free x_query = c_C + d_q so d(theta_{u,t})/d(tilde_mu_{q,t}) == 0).
- decay_mode: "current" (default), "none", "step_only", "akt_context", or
  "pairwise_realtime" (Bottleneck 3 Repair: pairwise elapsed time + per-component decay +
  kc_first_flag and batch_flag logit terms).
"""

import math
from typing import Optional, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F


_LOG1P_1E7 = math.log1p(1e7)


class AtomicMonotonicRetriever(nn.Module):
    """
    Subsystem 3 of ACD-MMKTv3: Dual-Stream Asymmetric Encoder & Unpolluted Monotonic Knowledge Retriever.
    """

    def __init__(
        self,
        d_model: int = 128,
        num_heads: int = 4,
        max_seq_len: int = 200,
        dropout: float = 0.15,
        polluted_experience_attn: bool = False,
        polluted_experience_layers: int = 1,
        d_post_diag: int = 0,
        use_multimodal: bool = True,
        use_exercise_attn: bool = True,
        use_exp_d_mod: bool = True,
        query_decoupled: bool = False,
        decay_mode: str = "current",
    ):
        super().__init__()
        self.d_model = d_model
        self.num_heads = num_heads
        self.max_seq_len = max_seq_len
        self.polluted_experience_attn = polluted_experience_attn
        self.polluted_experience_layers = max(1, int(polluted_experience_layers))
        self.use_multimodal = use_multimodal
        self.use_exercise_attn = bool(use_exercise_attn)
        self.use_exp_d_mod = bool(use_exp_d_mod)
        self.query_decoupled = bool(query_decoupled)
        self.decay_mode = str(decay_mode).lower()
        self.head_dim = d_model // num_heads

        # 3.1 Exercise Stream Causal Encoder
        if self.use_exercise_attn:
            self.exercise_causal_attn = nn.MultiheadAttention(
                embed_dim=d_model,
                num_heads=num_heads,
                dropout=dropout,
                batch_first=True,
            )
            self.norm_exercise = nn.LayerNorm(d_model)
        else:
            self.exercise_causal_attn = None
            self.norm_exercise = None

        # 3.1 Empirical Knowledge Experience Stream
        self.v_correct = nn.Parameter(torch.randn(d_model))
        self.v_wrong = nn.Parameter(torch.randn(d_model))
        self.f_correct = nn.Parameter(torch.randn(d_model))
        self.f_wrong = nn.Parameter(torch.randn(d_model))
        nn.init.normal_(self.v_correct, std=0.02)
        nn.init.normal_(self.v_wrong, std=0.02)
        nn.init.normal_(self.f_correct, std=0.02)
        nn.init.normal_(self.f_wrong, std=0.02)

        if self.use_multimodal and self.use_exp_d_mod:
            self.W_exp_1 = nn.Linear(d_model, d_model, bias=False)
            self.W_exp_0 = nn.Linear(d_model, d_model, bias=False)
        else:
            self.W_exp_1 = None
            self.W_exp_0 = None
        self.norm_y = nn.LayerNorm(d_model)

        if d_post_diag > 0:
            self.W_post = nn.Linear(d_post_diag, d_model, bias=False)
        else:
            self.W_post = None

        # Ablation 5: Polluted Experience Stream Attention (1 or 2 stacked layers)
        if self.polluted_experience_attn:
            if self.polluted_experience_layers == 1:
                self.experience_causal_attn = nn.MultiheadAttention(
                    embed_dim=d_model,
                    num_heads=num_heads,
                    dropout=dropout,
                    batch_first=True,
                )
                self.norm_experience = nn.LayerNorm(d_model)
                self.experience_extra_attns = None
                self.experience_extra_norms = None
            else:
                self.experience_causal_attn = None
                self.norm_experience = None
                self.experience_extra_attns = nn.ModuleList([
                    nn.MultiheadAttention(d_model, num_heads, dropout=dropout, batch_first=True)
                    for _ in range(self.polluted_experience_layers)
                ])
                self.experience_extra_norms = nn.ModuleList([
                    nn.LayerNorm(d_model) for _ in range(self.polluted_experience_layers)
                ])

        # 3.2 Monotonic Knowledge Retriever
        self.W_Q_ret = nn.Linear(d_model, d_model, bias=False)
        self.W_K_ret = nn.Linear(d_model, d_model, bias=False)
        self.W_V_ret = nn.Linear(d_model, d_model, bias=False)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)

        # Positive decay rates (preserved identically for default state_dict compatibility)
        self.omega_decay = nn.Parameter(torch.full((num_heads,), -2.25))
        self.omega_time = nn.Parameter(torch.tensor([-1.0]))
        self.omega_kc = nn.Parameter(torch.tensor([-1.0]))

        # Extra parameters ONLY instantiated for pairwise_realtime repair (C10)
        if self.decay_mode == "pairwise_realtime":
            self.omega_time_head = nn.Parameter(torch.full((num_heads,), 0.0))
            self.omega_kc_head = nn.Parameter(torch.full((num_heads,), 0.0))
            self.omega_first_kc = nn.Parameter(torch.zeros(num_heads))
            self.omega_batch_flag = nn.Parameter(torch.zeros(num_heads))

        self.h_init = nn.Parameter(torch.randn(d_model))
        nn.init.normal_(self.h_init, std=0.02)

        self.norm_h = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def _run_causal_attn(self, mha: nn.MultiheadAttention, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """Execute causal MHA with MPS dropout fallback."""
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
        """Compute empirical experience representations [B, L, d_model]."""
        B, L, _ = c_C_seq.shape
        device = c_C_seq.device

        r_float = r_seq.unsqueeze(-1).float()
        mu_float = mu_q_seq.view(B, L, 1).float()

        base_exp = c_C_seq + r_float * self.v_correct + (1.0 - r_float) * self.v_wrong

        if self.use_multimodal and self.use_exp_d_mod and self.W_exp_1 is not None and self.W_exp_0 is not None:
            mod_1 = self.f_correct + self.W_exp_1(d_q_seq)
            mod_0 = self.f_wrong + self.W_exp_0(d_q_seq)
        else:
            mod_1 = self.f_correct
            mod_0 = self.f_wrong
        mod_term = mu_float * (r_float * mod_1 + (1.0 - r_float) * mod_0)

        y_atomic = base_exp + mod_term
        if self.W_post is not None and v_post_diag is not None:
            y_atomic = y_atomic + self.W_post(v_post_diag.float())
        y_atomic = self.norm_y(y_atomic)

        if self.polluted_experience_attn:
            causal_mask_exp = torch.triu(torch.ones(L, L, device=device, dtype=torch.bool), diagonal=1)
            y_seq = y_atomic
            if self.polluted_experience_layers == 1 and self.experience_causal_attn is not None:
                exp_out = self._run_causal_attn(self.experience_causal_attn, y_seq, causal_mask_exp)
                y_seq = self.norm_experience(y_seq + self.dropout(exp_out))
            elif self.experience_extra_attns is not None:
                for mha, norm in zip(self.experience_extra_attns, self.experience_extra_norms):
                    exp_out = self._run_causal_attn(mha, y_seq, causal_mask_exp)
                    y_seq = norm(y_seq + self.dropout(exp_out))
            return y_seq
        return y_atomic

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
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Forward pass for Subsystem 3."""
        B, L, D = x_seq.shape
        device = x_seq.device

        # 3.1 Exercise Stream: Causal Self-Attention (tau <= t)
        causal_mask_ex = torch.triu(torch.ones(L, L, device=device, dtype=torch.bool), diagonal=1)
        if self.use_exercise_attn and self.exercise_causal_attn is not None:
            ex_out = self._run_causal_attn(self.exercise_causal_attn, x_seq, causal_mask_ex)
            tilde_x = self.norm_exercise(x_seq + self.dropout(ex_out))

            if self.query_decoupled and x_query_seq is not None:
                # Query-decoupled path: query stem depends strictly on mu-free x_query_seq,
                # eliminating the indirect tilde_mu_{q,t} -> x_t -> q_t -> h_t -> theta_{u,t} leak.
                ex_q_out = self._run_causal_attn(self.exercise_causal_attn, x_query_seq, causal_mask_ex)
                tilde_x_query = self.norm_exercise(x_query_seq + self.dropout(ex_q_out))
            else:
                tilde_x_query = tilde_x
        else:
            tilde_x = x_seq
            tilde_x_query = x_query_seq if (self.query_decoupled and x_query_seq is not None) else x_seq

        # 3.1 Empirical Experience Stream
        y_seq = self.compute_experience_stream(
            c_C_seq=c_C_seq,
            mu_q_seq=mu_q_seq,
            d_q_seq=d_q_seq,
            r_seq=r_seq,
            v_post_diag=v_post_diag,
        )

        # 3.2 Monotonic Knowledge Retriever
        Q = self.W_Q_ret(tilde_x_query).view(B, L, self.num_heads, self.head_dim).transpose(1, 2)
        K = self.W_K_ret(tilde_x).view(B, L, self.num_heads, self.head_dim).transpose(1, 2)
        V = self.W_V_ret(y_seq).view(B, L, self.num_heads, self.head_dim).transpose(1, 2)

        scale_ret = 1.0 / (self.head_dim ** 0.5)
        scores_content = torch.matmul(Q, K.transpose(-2, -1)) * scale_ret  # [B, H, L, L]

        step_indices = torch.arange(L, device=device)
        pos_dist = torch.clamp(step_indices.unsqueeze(1) - step_indices.unsqueeze(0), min=0).float()

        if self.decay_mode == "none":
            ret_scores = scores_content
        elif self.decay_mode == "step_only":
            theta_decay = F.softplus(self.omega_decay).view(1, self.num_heads, 1, 1)
            ret_scores = scores_content - theta_decay * pos_dist.unsqueeze(0).unsqueeze(0)
        elif self.decay_mode == "akt_context":
            # AKT context-aware monotonic distance: d(t, tau) = |t - tau| * sum_{t'=tau+1}^t gamma_{t, t'}
            # where gamma_{t, t'} = sigmoid(scores_content_{t, t'})
            strict_lower = torch.tril(torch.ones(L, L, device=device, dtype=torch.float32), diagonal=-1)
            gamma = torch.sigmoid(scores_content.float()) * strict_lower.unsqueeze(0).unsqueeze(0)
            # Cumulative sum from tau+1 to t along key axis (last dim):
            # prefix[t, tau] = sum_{j<=tau} gamma[t, j]; total[t] - prefix[t, tau] = sum_{j=tau+1}^t gamma[t, j]
            prefix = torch.cumsum(gamma, dim=-1)
            total_row = prefix[..., -1:].expand_as(prefix)
            d_ctx = pos_dist.unsqueeze(0).unsqueeze(0) * torch.clamp(total_row - prefix, min=0.0)
            theta_decay = F.softplus(self.omega_decay).view(1, self.num_heads, 1, 1)
            ret_scores = scores_content - theta_decay * d_ctx
        elif self.decay_mode == "pairwise_realtime":
            # Bottleneck 3 Repair: pairwise elapsed time (t_t - t_tau) + separate per-head decay + flags
            theta_step = F.softplus(self.omega_decay).view(1, self.num_heads, 1, 1)
            theta_t = F.softplus(self.omega_time_head).view(1, self.num_heads, 1, 1)
            theta_k = F.softplus(self.omega_kc_head).view(1, self.num_heads, 1, 1)

            penalty = theta_step * pos_dist.unsqueeze(0).unsqueeze(0)
            if delta_t_lag is not None:
                # Reconstruct cumulative elapsed seconds from normalized log(1+dt)/log(1+1e7)
                dt_sec = torch.expm1(torch.clamp(delta_t_lag.float(), 0.0, 1.0) * _LOG1P_1E7)
                t_cum = torch.cumsum(dt_sec, dim=-1)  # [B, L]
                pw_dt = torch.clamp(t_cum.unsqueeze(-1) - t_cum.unsqueeze(-2), min=0.0)  # [B, L, L]
                pw_norm = (torch.log1p(pw_dt) / _LOG1P_1E7).unsqueeze(1)  # [B, 1, L, L]
                penalty = penalty + theta_t * pw_norm

            if delta_t_kc is not None:
                penalty = penalty + theta_k * delta_t_kc.float().unsqueeze(1).unsqueeze(2)

            extra_bias = 0.0
            if kc_first_flag is not None:
                extra_bias = extra_bias + self.omega_first_kc.view(1, self.num_heads, 1, 1) * kc_first_flag.float().unsqueeze(1).unsqueeze(2)
            if batch_flag is not None:
                extra_bias = extra_bias + self.omega_batch_flag.view(1, self.num_heads, 1, 1) * batch_flag.float().unsqueeze(1).unsqueeze(2)

            ret_scores = scores_content - penalty + extra_bias
        else:
            # Default "current" specification
            gamma_time = F.softplus(self.omega_time)
            gamma_kc = F.softplus(self.omega_kc)
            lag_term = (gamma_time * delta_t_lag).unsqueeze(1).unsqueeze(2) if delta_t_lag is not None else 0.0
            kc_term = (gamma_kc * delta_t_kc).unsqueeze(1).unsqueeze(2) if delta_t_kc is not None else 0.0
            d_mat = pos_dist.unsqueeze(0).unsqueeze(0) + lag_term + kc_term
            theta_decay = F.softplus(self.omega_decay).view(1, self.num_heads, 1, 1)
            ret_scores = scores_content - theta_decay * d_mat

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
