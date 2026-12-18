"""
Subsystem 1: Text-Guided Cross-Modal Alignment & Lightweight Cognitive Gating.
Implements the exact mathematical specification for ACD-MMKTv3 (Section 3, Subsystem 1),
plus backward-compatible architectural ablation modes for C2, C3, and C4 validation:
- text_pool_mode: "shared_attn" (default), "mean", "cls", "separate_attn", "full_pma".
- use_sol_img_gate: True (default) or False (ablate solution image gate).
- visual_align_mode: "text_guided" (default), "mean_pool", "self_attn_pool", "bidirectional".
- use_patch_mask: True (default) or False (ablate Letterbox M_patch_q mask).
- gate_mode: "cognitive" (default), "static_add", "concat_linear", "gmu_pure", "no_concept", "no_ctx".
"""

from typing import Dict, Any, Optional
import torch
import torch.nn as nn
import torch.nn.functional as F


class TextGuidedCrossAligner(nn.Module):
    """
    Subsystem 1 of ACD-MMKTv3: Text-Guided Cross-Modal Alignment & Lightweight Cognitive Gating.
    """

    def __init__(
        self,
        d_raw_txt: int = 768,
        d_raw_img: int = 768,
        d_model: int = 128,
        d_static_ctx: int = 15,
        dropout: float = 0.15,
        use_visual: bool = True,
        use_solution: bool = True,
        use_multimodal: bool = True,
        has_solution_images: bool = True,
        text_pool_mode: str = "shared_attn",
        use_sol_img_gate: bool = True,
        visual_align_mode: str = "text_guided",
        use_patch_mask: bool = True,
        gate_mode: str = "cognitive",
    ):
        """
        Initialize TextGuidedCrossAligner.

        Default arguments reproduce the exact original ACD-MMKTv3 parameter names and behavior.
        """
        super().__init__()
        self.d_model = d_model
        self.use_visual = use_visual
        self.use_solution = use_solution
        self.use_multimodal = use_multimodal
        self.has_solution_images = has_solution_images
        self.text_pool_mode = str(text_pool_mode).lower()
        self.use_sol_img_gate = bool(use_sol_img_gate)
        self.visual_align_mode = str(visual_align_mode).lower()
        self.use_patch_mask = bool(use_patch_mask)
        self.gate_mode = str(gate_mode).lower()

        if not self.use_multimodal:
            # Ablation 1: pure KC interaction, no Subsystem 1 parameters instantiated
            self.proj_txt = None
            self.norm_txt = None
            self.proj_img = None
            self.norm_img = None
            self.q_pool_txt = None
            self.proj_img_sol = None
            self.norm_img_sol = None
            self.gate_sol_img = None
            self.W_cm_Q = None
            self.W_cm_K = None
            self.W_cm_V = None
            self.proj_ctx = None
            self.norm_ctx = None
            self.W_gate_q = None
            self.dropout = None
            return

        # 1.1 Base text linear projections (shared between stem and solution)
        self.proj_txt = nn.Linear(d_raw_txt, d_model)
        self.norm_txt = nn.LayerNorm(d_model)

        # 1.2 Text Pooling (default: single shared learnable query q_pool_txt)
        if self.text_pool_mode in ("shared_attn", "separate_attn", "full_pma"):
            self.q_pool_txt = nn.Parameter(torch.randn(d_model))
            nn.init.normal_(self.q_pool_txt, std=0.02)
        else:
            self.q_pool_txt = None

        if self.text_pool_mode == "separate_attn" and self.use_solution:
            self.q_pool_txt_sol = nn.Parameter(torch.randn(d_model))
            nn.init.normal_(self.q_pool_txt_sol, std=0.02)
        else:
            self.q_pool_txt_sol = None

        if self.text_pool_mode == "full_pma":
            # Full Set Transformer PMA block (k=1, 4 heads, rFF + residual + LayerNorms)
            self.pma_mab = nn.MultiheadAttention(d_model, num_heads=4, dropout=dropout, batch_first=True)
            self.pma_norm1 = nn.LayerNorm(d_model)
            self.pma_rff = nn.Sequential(
                nn.Linear(d_model, 2 * d_model),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(2 * d_model, d_model),
            )
            self.pma_norm2 = nn.LayerNorm(d_model)
        else:
            self.pma_mab = None

        self.dropout = nn.Dropout(dropout)

        # 1.3 Visual Stream components (only instantiated when use_visual=True)
        if self.use_visual:
            self.proj_img = nn.Linear(d_raw_img, d_model)
            self.norm_img = nn.LayerNorm(d_model)

            # Solution image projection (optional global visual supplement)
            if self.use_solution and self.has_solution_images and self.use_sol_img_gate:
                self.proj_img_sol = nn.Linear(d_raw_img, d_model)
                self.norm_img_sol = nn.LayerNorm(d_model)
                self.gate_sol_img = nn.Linear(2 * d_model, d_model)
            else:
                self.proj_img_sol = None
                self.norm_img_sol = None
                self.gate_sol_img = None

            # Visual alignment projections
            if self.visual_align_mode in ("text_guided", "bidirectional"):
                self.W_cm_Q = nn.Linear(d_model, d_model, bias=False)
                self.W_cm_K = nn.Linear(d_model, d_model, bias=False)
                self.W_cm_V = nn.Linear(d_model, d_model, bias=False)
            else:
                self.W_cm_Q = None
                self.W_cm_K = None
                self.W_cm_V = None

            if self.visual_align_mode == "self_attn_pool":
                self.q_pool_img = nn.Parameter(torch.randn(d_model))
                nn.init.normal_(self.q_pool_img, std=0.02)
            else:
                self.q_pool_img = None

            if self.visual_align_mode == "bidirectional":
                # ViLBERT/LXMERT reverse stream (Image queries Text) + intra-block residual/norms
                self.W_cm_Q_img = nn.Linear(d_model, d_model, bias=False)
                self.W_cm_K_txt = nn.Linear(d_model, d_model, bias=False)
                self.W_cm_V_txt = nn.Linear(d_model, d_model, bias=False)
                self.bi_norm_txt = nn.LayerNorm(d_model)
                self.bi_norm_img = nn.LayerNorm(d_model)
                self.bi_ffn_txt = nn.Sequential(nn.Linear(d_model, d_model), nn.GELU(), nn.Linear(d_model, d_model))
                self.bi_ffn_img = nn.Sequential(nn.Linear(d_model, d_model), nn.GELU(), nn.Linear(d_model, d_model))
            else:
                self.W_cm_Q_img = None

            # Intrinsic Cognitive Gate lambda_q (C4)
            if self.gate_mode in ("cognitive", "no_concept"):
                self.proj_ctx = nn.Linear(d_static_ctx, d_model)
                self.norm_ctx = nn.LayerNorm(d_model)
            else:
                self.proj_ctx = None
                self.norm_ctx = None

            if self.gate_mode == "cognitive":
                self.W_gate_q = nn.Linear(4 * d_model, d_model, bias=True)
                nn.init.constant_(self.W_gate_q.bias, -1.0)
            elif self.gate_mode in ("no_concept", "no_ctx"):
                self.W_gate_q = nn.Linear(3 * d_model, d_model, bias=True)
                nn.init.constant_(self.W_gate_q.bias, -1.0)
            elif self.gate_mode == "gmu_pure":
                self.W_gmu_t = nn.Linear(d_model, d_model)
                self.W_gmu_v = nn.Linear(d_model, d_model)
                self.W_gate_q = nn.Linear(2 * d_model, d_model, bias=True)
            elif self.gate_mode == "concat_linear":
                self.W_gate_q = None
                self.W_concat_stem = nn.Linear(2 * d_model, d_model)
            else:  # "static_add"
                self.W_gate_q = None
        else:
            self.proj_img = None
            self.norm_img = None
            self.proj_img_sol = None
            self.norm_img_sol = None
            self.gate_sol_img = None
            self.W_cm_Q = None
            self.W_cm_K = None
            self.W_cm_V = None
            self.q_pool_img = None
            self.W_cm_Q_img = None
            self.proj_ctx = None
            self.norm_ctx = None
            self.W_gate_q = None

    def _pool_text(
        self,
        H_txt: torch.Tensor,
        mask_txt: torch.Tensor,
        q_vec: Optional[torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Pool variable-length token states [M, L, d] into global vector [M, d] and weights [M, L]."""
        M, L, _ = H_txt.shape
        device = H_txt.device
        scale_txt = 1.0 / (self.d_model ** 0.5)
        mask_b = mask_txt.bool()

        if self.text_pool_mode == "mean":
            m_f = mask_b.float()
            beta = m_f / m_f.sum(dim=-1, keepdim=True).clamp(min=1e-8)
            u = torch.bmm(beta.unsqueeze(1), H_txt.float()).squeeze(1)
            return u, beta

        if self.text_pool_mode == "cls":
            beta = torch.zeros((M, L), device=device, dtype=torch.float32)
            beta[:, 0] = 1.0
            u = H_txt[:, 0, :].float()
            return u, beta

        if self.text_pool_mode == "full_pma" and self.pma_mab is not None:
            seed_q = q_vec.view(1, 1, self.d_model).expand(M, 1, self.d_model)
            key_pad = ~mask_b
            # Guard against all-masked rows
            all_pad = key_pad.all(dim=-1)
            if all_pad.any():
                key_pad = key_pad.clone()
                key_pad[all_pad, 0] = False
            attn_out, attn_w = self.pma_mab(
                seed_q, H_txt.float(), H_txt.float(),
                key_padding_mask=key_pad,
                need_weights=True,
                average_attn_weights=True,
            )
            h1 = self.pma_norm1(seed_q + attn_out)
            h2 = self.pma_norm2(h1 + self.pma_rff(h1))
            u = h2.squeeze(1)
            beta = attn_w.squeeze(1) * mask_b.float()
            beta = beta / beta.sum(dim=-1, keepdim=True).clamp(min=1e-8)
            return u, beta

        # Default: single-query scaled dot-product attention pooling
        scores = (torch.matmul(H_txt, q_vec) * scale_txt).float()
        scores = scores.masked_fill(~mask_b, -1e9)
        beta = F.softmax(scores, dim=-1) * mask_b.float()
        beta = beta / beta.sum(dim=-1, keepdim=True).clamp(min=1e-8)
        u = torch.bmm(beta.unsqueeze(1), H_txt.float()).squeeze(1)
        return u, beta

    def forward(
        self,
        E_txt_q: torch.Tensor,
        mask_txt_q: torch.Tensor,
        E_img_q: torch.Tensor,
        M_patch_q: torch.Tensor,
        E_txt_s: torch.Tensor,
        mask_txt_s: torch.Tensor,
        E_img_s: torch.Tensor,
        modality_masks: torch.Tensor,
        c_C: torch.Tensor,
        c_ctx: torch.Tensor,
        return_cross_weights: bool = False,
    ) -> Dict[str, Any]:
        """Forward pass for Subsystem 1."""
        if not self.use_multimodal:
            M = c_C.size(0)
            device = c_C.device
            zeros_vec = torch.zeros((M, self.d_model), device=device, dtype=torch.float32)
            zeros_bar = torch.zeros((M, 1), device=device, dtype=torch.float32)
            len_q = E_txt_q.size(1) if E_txt_q is not None else 128
            len_s = E_txt_s.size(1) if E_txt_s is not None else 160
            return {
                "v_stem": zeros_vec,
                "v_sol": zeros_vec,
                "lambda_q": zeros_vec,
                "bar_lambda_q": zeros_bar,
                "beta_txt_q": torch.zeros((M, len_q), device=device, dtype=torch.float32),
                "beta_txt_s": torch.zeros((M, len_s), device=device, dtype=torch.float32),
                "A_cross_q": None,
                "u_txt_q": zeros_vec,
                "u_cross_q": zeros_vec,
            }

        M = E_txt_q.size(0)
        device = E_txt_q.device

        scale_txt = 1.0 / (self.d_model ** 0.5)
        m_img_q = modality_masks[:, 0:1].float()
        m_img_s = modality_masks[:, 2:3].float()

        # 1.1 & 1.2 Stem Text Projection and Pooling
        H_txt_q = self.dropout(self.norm_txt(self.proj_txt(E_txt_q.float())))
        u_txt_q, beta_txt_q = self._pool_text(H_txt_q, mask_txt_q, self.q_pool_txt)

        # 1.3 Solution Stream
        if self.use_solution:
            H_txt_s = self.dropout(self.norm_txt(self.proj_txt(E_txt_s.float())))
            sol_q = self.q_pool_txt_sol if self.q_pool_txt_sol is not None else self.q_pool_txt
            u_txt_s, beta_txt_s = self._pool_text(H_txt_s, mask_txt_s, sol_q)

            if self.use_visual and self.use_sol_img_gate and self.proj_img_sol is not None and (m_img_s > 0.5).any():
                raw_img_s = E_img_s.mean(dim=1) if E_img_s.dim() == 3 else E_img_s
                v_img_s = self.norm_img_sol(self.proj_img_sol(raw_img_s.float()))
                gate_s = torch.sigmoid(self.gate_sol_img(torch.cat([u_txt_s, v_img_s], dim=-1))) * m_img_s
                v_sol = (1.0 - gate_s) * u_txt_s + gate_s * v_img_s
            else:
                v_sol = u_txt_s
        else:
            v_sol = torch.zeros_like(u_txt_q)
            len_s = E_txt_s.size(1) if E_txt_s is not None else 160
            beta_txt_s = torch.zeros((M, len_s), device=device, dtype=torch.float32)

        # 1.4 Visual Stream Alignment
        u_cross_q = torch.zeros_like(u_txt_q)
        A_cross_q = None

        if self.use_visual:
            has_img_mask = m_img_q.squeeze(-1) > 0.5
            if has_img_mask.any():
                img_indices = torch.where(has_img_mask)[0]
                sub_H_txt = H_txt_q[img_indices]
                sub_E_img = E_img_q[img_indices]
                sub_M_patch = (
                    M_patch_q[img_indices]
                    if self.use_patch_mask
                    else torch.zeros_like(M_patch_q[img_indices])
                )
                sub_beta = beta_txt_q[img_indices]
                sub_mask_txt = mask_txt_q[img_indices]
                sub_H_img = self.dropout(self.norm_img(self.proj_img(sub_E_img.float())))

                if self.visual_align_mode == "mean_pool":
                    vp_mask = (sub_M_patch > -1e4).float()
                    vp_w = vp_mask / vp_mask.sum(dim=-1, keepdim=True).clamp(min=1e-8)
                    sub_u_cross = torch.bmm(vp_w.unsqueeze(1), sub_H_img.float()).squeeze(1)
                elif self.visual_align_mode == "self_attn_pool":
                    p_sc = (torch.matmul(sub_H_img, self.q_pool_img) * scale_txt).float() + sub_M_patch.float()
                    vp_w = F.softmax(p_sc, dim=-1)
                    sub_u_cross = torch.bmm(vp_w.unsqueeze(1), sub_H_img.float()).squeeze(1)
                elif self.visual_align_mode == "bidirectional":
                    # Text -> Image
                    Q_t = self.W_cm_Q(sub_H_txt)
                    K_i = self.W_cm_K(sub_H_img)
                    V_i = self.W_cm_V(sub_H_img)
                    sc_ti = (torch.bmm(Q_t.float(), K_i.float().transpose(1, 2)) * scale_txt) + sub_M_patch.float().unsqueeze(1)
                    sub_A_cross = F.softmax(sc_ti, dim=-1) * sub_mask_txt.unsqueeze(-1).float()
                    C_t2i = torch.bmm(sub_A_cross, V_i.float())
                    H_t_bi = self.bi_norm_txt(sub_H_txt + C_t2i)
                    H_t_bi = self.bi_norm_txt(H_t_bi + self.bi_ffn_txt(H_t_bi))
                    # Image -> Text
                    Q_i = self.W_cm_Q_img(sub_H_img)
                    K_t = self.W_cm_K_txt(sub_H_txt)
                    V_t = self.W_cm_V_txt(sub_H_txt)
                    m_txt_add = torch.zeros_like(sub_mask_txt, dtype=torch.float32).masked_fill(~sub_mask_txt.bool(), -1e9)
                    sc_it = (torch.bmm(Q_i.float(), K_t.float().transpose(1, 2)) * scale_txt) + m_txt_add.unsqueeze(1)
                    A_i2t = F.softmax(sc_it, dim=-1) * (sub_M_patch > -1e4).unsqueeze(-1).float()
                    C_i2t = torch.bmm(A_i2t, V_t.float())
                    H_i_bi = self.bi_norm_img(sub_H_img + C_i2t)
                    H_i_bi = self.bi_norm_img(H_i_bi + self.bi_ffn_img(H_i_bi))
                    sub_u_cross = torch.bmm(sub_beta.unsqueeze(1), H_t_bi).squeeze(1) + H_i_bi.mean(dim=1) * 0.5
                    if return_cross_weights:
                        A_cross_q = torch.zeros((M, E_txt_q.size(1), E_img_q.size(1)), device=device, dtype=torch.float32)
                        A_cross_q[img_indices] = sub_A_cross
                else:
                    # Default: text_guided single-stream Cross-Attention
                    Q = self.W_cm_Q(sub_H_txt)
                    K = self.W_cm_K(sub_H_img)
                    V = self.W_cm_V(sub_H_img)
                    scores_cm = (torch.bmm(Q.float(), K.float().transpose(1, 2)) * scale_txt) + sub_M_patch.float().unsqueeze(1)
                    sub_A_cross = F.softmax(scores_cm, dim=-1) * sub_mask_txt.unsqueeze(-1).float()
                    sub_C_cross = torch.bmm(sub_A_cross, V.float())
                    sub_u_cross = torch.bmm(sub_beta.unsqueeze(1), sub_C_cross).squeeze(1)
                    if return_cross_weights:
                        A_cross_q = torch.zeros((M, E_txt_q.size(1), E_img_q.size(1)), device=device, dtype=torch.float32)
                        A_cross_q[img_indices] = sub_A_cross

                u_cross_q[img_indices] = sub_u_cross

            # 1.5 Cognitive Gate lambda_q & v_stem (C4)
            if self.gate_mode == "static_add":
                lambda_q = 0.5 * m_img_q.expand(-1, self.d_model)
                bar_lambda_q = 0.5 * m_img_q
                v_stem = u_txt_q + m_img_q * u_cross_q
            elif self.gate_mode == "concat_linear":
                lambda_q = 0.5 * m_img_q.expand(-1, self.d_model)
                bar_lambda_q = 0.5 * m_img_q
                v_stem = self.W_concat_stem(torch.cat([u_txt_q, m_img_q * u_cross_q], dim=-1))
            elif self.gate_mode == "gmu_pure":
                h_t = torch.tanh(self.W_gmu_t(u_txt_q))
                h_v = torch.tanh(self.W_gmu_v(u_cross_q))
                lambda_q = torch.sigmoid(self.W_gate_q(torch.cat([u_txt_q, u_cross_q], dim=-1))) * m_img_q
                bar_lambda_q = lambda_q.mean(dim=-1, keepdim=True)
                v_stem = (1.0 - lambda_q) * h_t + lambda_q * h_v
            else:
                if self.gate_mode == "no_concept":
                    c_ctx_emb = self.norm_ctx(self.proj_ctx(c_ctx.float()))
                    gate_in = torch.cat([u_txt_q, u_cross_q, c_ctx_emb], dim=-1)
                elif self.gate_mode == "no_ctx":
                    gate_in = torch.cat([u_txt_q, u_cross_q, c_C], dim=-1)
                else:
                    c_ctx_emb = self.norm_ctx(self.proj_ctx(c_ctx.float()))
                    gate_in = torch.cat([u_txt_q, u_cross_q, c_C, c_ctx_emb], dim=-1)
                lambda_q = torch.sigmoid(self.W_gate_q(gate_in)) * m_img_q
                bar_lambda_q = lambda_q.mean(dim=-1, keepdim=True)
                v_stem = (1.0 - lambda_q) * u_txt_q + lambda_q * u_cross_q
        else:
            lambda_q = torch.zeros_like(u_txt_q)
            bar_lambda_q = torch.zeros((M, 1), device=device, dtype=torch.float32)
            v_stem = u_txt_q

        return {
            "v_stem": v_stem,
            "v_sol": v_sol,
            "lambda_q": lambda_q,
            "bar_lambda_q": bar_lambda_q,
            "beta_txt_q": beta_txt_q,
            "beta_txt_s": beta_txt_s,
            "A_cross_q": A_cross_q,
            "u_txt_q": u_txt_q,
            "u_cross_q": u_cross_q,
        }
