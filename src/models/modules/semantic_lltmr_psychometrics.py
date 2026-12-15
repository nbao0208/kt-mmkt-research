"""
Subsystem 2 for ACD-MMKTv3.1: Semantic Concept Representation & LLTM-R Psychometrics.

Implements Section 2 of docs/models/ACD-MMKTv3.1.md:
- 2.1 Lightweight Concept Representation:
  * "zero_layer_semantic" (default): Direct LayerNorm linear projection of RoBERTa KC path embeddings E_K^(0).
  * "pairwise_gcn": Symmetric normalized co-occurrence GCN over leaf KCs (default 1 layer),
    removing the 2-layer hierarchical HGNN matrix G.
- 2.2 LLTM-R Multi-Source Difficulty Decomposition:
  * Empirical Bayes fixed concept anchor mu_concept = logit(mu_prior).
  * Bias-free stem text load, bounded signed visual load [-gamma_vis, +gamma_vis], and algorithmic solution load.
  * Per-item residual parameter epsilon_q constrained strictly to 0.0 for unseen questions (N_q == 0).
- 2.3 Query-Decoupled Dual Exercise Representations (without 1D Gram-Schmidt):
  * x_q = c_C + mu_q * d^q (difficulty-modulated representation for historical keys tau < t).
  * x_query = c_C + d^q (difficulty-free representation for target query at step t).
"""

from typing import Dict, Optional
import torch
import torch.nn as nn
import torch.nn.functional as F


class SemanticConceptEncoder(nn.Module):
    """
    Subsystem 2.1 of ACD-MMKTv3.1: Lightweight Semantic Concept Encoder.
    Replaces 2-layer HGNN with either direct linear semantic projection (0-layer)
    or a pairwise co-occurrence GCN over question leaf KCs.
    """

    def __init__(
        self,
        num_kcs: int = 1175,
        d_raw_kc: int = 768,
        d_model: int = 128,
        concept_mode: str = "zero_layer_semantic",
        gcn_layers: int = 1,
        dropout: float = 0.15,
        use_multimodal: bool = True,
    ):
        """
        Initialize SemanticConceptEncoder.

        Args:
            num_kcs: Total number of knowledge components in the bank.
            d_raw_kc: Dimension of pretrained RoBERTa KC path initialization embeddings (768).
            d_model: Latent model embedding dimension (128).
            concept_mode: Either "zero_layer_semantic" (default) or "pairwise_gcn".
            gcn_layers: Number of co-occurrence GCN propagation layers when concept_mode="pairwise_gcn" (default: 1).
            dropout: Dropout probability applied after GCN activation.
            use_multimodal: Whether to use pretrained semantic KC embeddings (True) or discrete ID embeddings (False).
        """
        super().__init__()
        mode = str(concept_mode).lower()
        if mode not in ("zero_layer_semantic", "pairwise_gcn"):
            raise ValueError(
                f"Unsupported concept_mode '{concept_mode}'. "
                "Expected 'zero_layer_semantic' or 'pairwise_gcn'."
            )
        self.num_kcs = int(num_kcs)
        self.d_raw_kc = int(d_raw_kc)
        self.d_model = int(d_model)
        self.concept_mode = mode
        self.gcn_layers = max(1, int(gcn_layers))
        self.use_multimodal = bool(use_multimodal)

        if self.use_multimodal:
            self.kc_proj = nn.Linear(self.d_raw_kc, self.d_model)
            self.discrete_kc_emb = None
        else:
            self.kc_proj = None
            self.discrete_kc_emb = nn.Embedding(self.num_kcs, self.d_model)
            nn.init.normal_(self.discrete_kc_emb.weight, std=0.02)
        self.norm_kc = nn.LayerNorm(self.d_model)
        self.dropout = nn.Dropout(dropout)

        if self.concept_mode == "pairwise_gcn":
            self.gcn_weights = nn.ParameterList([
                nn.Parameter(torch.empty(self.d_model, self.d_model))
                for _ in range(self.gcn_layers)
            ])
            for w in self.gcn_weights:
                nn.init.xavier_uniform_(w)
        else:
            self.gcn_weights = None

    @staticmethod
    def build_pairwise_cooccurrence_adj(
        num_kcs: int,
        leaf_kcs: torch.Tensor,
        kc_mask: torch.Tensor,
    ) -> torch.Tensor:
        """
        Build symmetric normalized co-occurrence adjacency matrix:
            tilde_A_co = D_co^{-1/2} (A_co + I) D_co^{-1/2}
        from question leaf-KC incidence tensors.
        """
        A = torch.eye(num_kcs, dtype=torch.float32)
        num_q = leaf_kcs.size(0)
        for q in range(num_q):
            valid = leaf_kcs[q][kc_mask[q]].tolist()
            for i in range(len(valid)):
                for j in range(i + 1, len(valid)):
                    u, v = int(valid[i]), int(valid[j])
                    A[u, v] += 1.0
                    A[v, u] += 1.0
        deg = A.sum(dim=1).clamp(min=1e-8)
        d_inv_sqrt = deg.pow(-0.5)
        adj_norm = d_inv_sqrt.unsqueeze(1) * A * d_inv_sqrt.unsqueeze(0)
        return 0.5 * (adj_norm + adj_norm.t())

    def compute_all_kc_embeddings(
        self,
        raw_kc_emb: Optional[torch.Tensor] = None,
        adj_co: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Compute concept embeddings E_K in R^{|K| x d_model}.

        Args:
            raw_kc_emb: Semantic KC initialization tensor E_K^(0) [|K|, d_raw_kc].
            adj_co: Symmetric normalized co-occurrence matrix [|K|, |K|] (required for pairwise_gcn).

        Returns:
            Normalized concept embedding matrix [|K|, d_model].
        """
        if self.use_multimodal and self.kc_proj is not None:
            proj = self.kc_proj(raw_kc_emb.float())
        else:
            proj = self.discrete_kc_emb.weight.float()
        if self.concept_mode == "zero_layer_semantic":
            return self.norm_kc(proj)

        if adj_co is None:
            raise ValueError("adj_co must be provided when concept_mode='pairwise_gcn'.")

        adj = adj_co.float()
        h = proj
        for w in self.gcn_weights:
            h = torch.matmul(torch.matmul(adj, h), w)
            h = self.dropout(F.leaky_relu(h, negative_slope=0.2))
        return self.norm_kc(h)

    def forward(
        self,
        all_kc_emb: torch.Tensor,
        leaf_kcs: torch.Tensor,
        leaf_kc_mask: torch.Tensor,
    ) -> torch.Tensor:
        """
        Aggregate core concept vector c_C = (1/|C_tau|) * sum_{k in C_tau} E_{K,k}.
        """
        kc_vecs = F.embedding(leaf_kcs, all_kc_emb)
        mask_float = leaf_kc_mask.unsqueeze(-1).float()
        sum_vecs = (kc_vecs * mask_float).sum(dim=1)
        sum_mask = mask_float.sum(dim=1).clamp(min=1e-8)
        return sum_vecs / sum_mask


class LLTMRPsychometricDecomposer(nn.Module):
    """
    Subsystem 2.2 & 2.3 of ACD-MMKTv3.1: LLTM-R Difficulty Decomposition
    and Query-Decoupled Content Variation Projector (without 1D Gram-Schmidt).
    """

    def __init__(
        self,
        num_kcs: int = 1175,
        num_questions: int = 7652,
        d_raw_kc: int = 768,
        d_model: int = 128,
        concept_mode: str = "zero_layer_semantic",
        gcn_layers: int = 1,
        gamma_vis: float = 1.5,
        dropout: float = 0.15,
        use_solution: bool = True,
        use_visual: bool = True,
        use_lltm_r_residual: bool = True,
        use_multimodal: bool = True,
    ):
        """
        Initialize LLTMRPsychometricDecomposer.

        Args:
            num_kcs: Total number of knowledge components.
            num_questions: Total number of questions in the item bank.
            d_raw_kc: Raw KC embedding dimension (768).
            d_model: Latent embedding dimension (128).
            concept_mode: Concept graph mode ("zero_layer_semantic" or "pairwise_gcn").
            gcn_layers: Number of GCN layers for "pairwise_gcn" mode (default: 1).
            gamma_vis: Bound for bidirectional signed visual cognitive load [-gamma_vis, +gamma_vis].
            dropout: Dropout probability.
            use_solution: Whether solution algorithmic stream is enabled.
            use_visual: Whether stem visual stream is enabled.
            use_lltm_r_residual: Whether per-item residual epsilon_q is enabled (default: True).
            use_multimodal: Whether multimodal content branches are enabled (False = Pure KC).
        """
        super().__init__()
        self.d_model = int(d_model)
        self.num_questions = int(num_questions)
        self.gamma_vis = float(gamma_vis)
        self.use_solution = bool(use_solution)
        self.use_visual = bool(use_visual)
        self.use_lltm_r_residual = bool(use_lltm_r_residual)
        self.use_multimodal = bool(use_multimodal)

        # 2.1 Semantic Concept Encoder
        self.concept_encoder = SemanticConceptEncoder(
            num_kcs=num_kcs,
            d_raw_kc=d_raw_kc,
            d_model=d_model,
            concept_mode=concept_mode,
            gcn_layers=gcn_layers,
            dropout=dropout,
            use_multimodal=self.use_multimodal,
        )

        # 2.2 LLTM-R Difficulty Heads (strictly bias-free projections)
        if self.use_multimodal:
            self.fc_txt_hidden = nn.Linear(d_model, d_model, bias=False)
            self.fc_txt_out = nn.Linear(d_model, 1, bias=False)
            nn.init.normal_(self.fc_txt_out.weight, std=0.01)

            if self.use_visual:
                self.fc_vis_hidden = nn.Linear(d_model, d_model, bias=False)
                self.fc_vis_out = nn.Linear(d_model, 1, bias=False)
                nn.init.normal_(self.fc_vis_out.weight, std=0.01)
            else:
                self.fc_vis_hidden = None
                self.fc_vis_out = None

            if self.use_solution:
                self.fc_sol_hidden = nn.Linear(d_model, d_model, bias=False)
                self.fc_sol_out = nn.Linear(d_model, 1, bias=False)
                nn.init.normal_(self.fc_sol_out.weight, std=0.01)
            else:
                self.fc_sol_hidden = None
                self.fc_sol_out = None
        else:
            self.fc_txt_hidden = None
            self.fc_txt_out = None
            self.fc_vis_hidden = None
            self.fc_vis_out = None
            self.fc_sol_hidden = None
            self.fc_sol_out = None

        # Per-item LLTM-R residual parameter epsilon_q (zero-initialized, masked to 0 for unseen items)
        if self.use_lltm_r_residual and self.num_questions > 0:
            self.item_diff_residual = nn.Embedding(self.num_questions, 1)
            nn.init.zeros_(self.item_diff_residual.weight)
        else:
            self.item_diff_residual = None

        # 2.3 Content Variation Projector MLP_d (no 1D Gram-Schmidt projection)
        if self.use_multimodal:
            in_dim = 2 * d_model if self.use_solution else d_model
            self.mlp_d = nn.Sequential(
                nn.Linear(in_dim, d_model),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(d_model, d_model),
            )
            self.norm_d_raw = nn.LayerNorm(d_model)
        else:
            self.mlp_d = None
            self.norm_d_raw = None

    def content_difficulty_modules(self) -> list:
        """
        Return the list of active content difficulty projection modules
        (W_txt, w_txt, W_vis, w_vis, W_sol, w_sol) frozen during Stage 2 in ACD-MMKTv3.2.
        """
        modules = []
        if self.fc_txt_hidden is not None and self.fc_txt_out is not None:
            modules.extend([self.fc_txt_hidden, self.fc_txt_out])
        if self.fc_vis_hidden is not None and self.fc_vis_out is not None:
            modules.extend([self.fc_vis_hidden, self.fc_vis_out])
        if self.fc_sol_hidden is not None and self.fc_sol_out is not None:
            modules.extend([self.fc_sol_hidden, self.fc_sol_out])
        return modules

    def content_difficulty_parameters(self) -> list:
        """
        Return all trainable parameter tensors belonging to the content difficulty heads.
        """
        params = []
        for mod in self.content_difficulty_modules():
            params.extend(list(mod.parameters()))
        return params

    def set_content_difficulty_trainable(self, trainable: bool) -> None:
        """
        Enable or freeze gradient updates for all content difficulty projection heads.
        """
        flag = bool(trainable)
        for param in self.content_difficulty_parameters():
            param.requires_grad = flag

    def set_residual_trainable(self, trainable: bool, reset_zero: bool = False) -> None:
        """
        Enable or freeze gradient updates for per-item LLTM-R residuals epsilon_q,
        optionally resetting the residual table to exact zeros.
        """
        if self.item_diff_residual is None:
            return
        if reset_zero:
            with torch.no_grad():
                nn.init.zeros_(self.item_diff_residual.weight)
        self.item_diff_residual.weight.requires_grad = bool(trainable)

    def forward(
        self,
        v_stem: torch.Tensor,
        v_sol: torch.Tensor,
        u_txt_q: torch.Tensor,
        u_cross_q: torch.Tensor,
        bar_lambda_q: torch.Tensor,
        m_img_q: torch.Tensor,
        c_C: torch.Tensor,
        mu_concept_prior: torch.Tensor,
        q_ids: torch.Tensor,
        seen_item_mask: Optional[torch.Tensor] = None,
        enable_residual: bool = True,
        detach_content_diff_inputs: bool = False,
    ) -> Dict[str, torch.Tensor]:
        """
        Compute 4-term LLTM-R difficulty decomposition and dual exercise representations.

        Args:
            v_stem: Gated stem representation [M, d_model].
            v_sol: Solution representation [M, d_model].
            u_txt_q: Pure stem text pooled vector [M, d_model].
            u_cross_q: Text-guided visual cross-aligned vector [M, d_model].
            bar_lambda_q: Mean cognitive visual gate weight [M, 1].
            m_img_q: Binary stem image presence flag [M, 1].
            c_C: Core concept vector [M, d_model].
            mu_concept_prior: Fixed Empirical Bayes concept logit anchor [M].
            q_ids: Item indices [M].
            seen_item_mask: Optional boolean mask [num_questions] where True denotes q in Q_train.
            enable_residual: Whether item-specific residual epsilon_q is active (Stage 2) or zeroed (Stage 1).
            detach_content_diff_inputs: When True (Stage 2), detach inputs entering the frozen content
                difficulty heads so neither L_BCE nor L_sparse propagates through them into Subsystem 1.

        Returns:
            Dictionary of difficulty components, d_q, historical x_q, and difficulty-free x_query.
        """
        mu_concept = mu_concept_prior.view(-1).float()
        m_img_flat = m_img_q.view(-1).float()

        if not self.use_multimodal or self.fc_txt_hidden is None or self.fc_txt_out is None:
            delta_mu_txt = torch.zeros_like(mu_concept)
            delta_mu_vis = torch.zeros_like(mu_concept)
            delta_mu_stem = torch.zeros_like(mu_concept)
            delta_mu_sol = torch.zeros_like(mu_concept)
        else:
            # Isolate inputs to content difficulty heads when frozen in Stage 2
            u_txt_in = u_txt_q.detach().float() if detach_content_diff_inputs else u_txt_q.float()
            u_cross_in = u_cross_q.detach().float() if detach_content_diff_inputs else u_cross_q.float()
            bar_lam_in = bar_lambda_q.detach().view(-1).float() if detach_content_diff_inputs else bar_lambda_q.view(-1).float()
            v_sol_in = v_sol.detach().float() if detach_content_diff_inputs else v_sol.float()

            # Stem text cognitive load
            h_txt = F.gelu(self.fc_txt_hidden(u_txt_in))
            delta_mu_txt = self.fc_txt_out(h_txt).squeeze(-1).float()

            # Bidirectional signed visual cognitive load in [-gamma_vis, +gamma_vis]
            if self.use_visual and self.fc_vis_hidden is not None and self.fc_vis_out is not None:
                h_vis = F.gelu(self.fc_vis_hidden(u_cross_in))
                raw_vis = self.fc_vis_out(h_vis).squeeze(-1).float()
                delta_mu_vis = self.gamma_vis * torch.tanh(raw_vis) * m_img_flat
            else:
                delta_mu_vis = torch.zeros_like(delta_mu_txt)

            delta_mu_stem = delta_mu_txt + m_img_flat * bar_lam_in * delta_mu_vis

            # Solution algorithmic load
            if self.use_solution and self.fc_sol_hidden is not None and self.fc_sol_out is not None:
                h_sol = F.gelu(self.fc_sol_hidden(v_sol_in))
                delta_mu_sol = self.fc_sol_out(h_sol).squeeze(-1).float()
            else:
                delta_mu_sol = torch.zeros_like(delta_mu_stem)

        # Item-specific LLTM-R residual epsilon_q (strictly 0 in Stage 1 and for unseen questions)
        if enable_residual and self.item_diff_residual is not None:
            raw_eps = self.item_diff_residual(q_ids.long()).squeeze(-1).float()
            if seen_item_mask is not None:
                is_seen = seen_item_mask[q_ids.long()].float()
                epsilon_q = raw_eps * is_seen
            else:
                epsilon_q = raw_eps
        else:
            epsilon_q = torch.zeros_like(delta_mu_stem)

        # 4-term additive LLTM-R logit difficulty
        tilde_mu = (mu_concept + delta_mu_stem + delta_mu_sol + epsilon_q).float()
        mu_q = torch.sigmoid(tilde_mu)

        # Direct content variation vector d^q without 1D Gram-Schmidt
        c_fp32 = c_C.float()
        if not self.use_multimodal or self.mlp_d is None or self.norm_d_raw is None:
            d_q = torch.zeros_like(c_fp32)
            x_q = c_fp32
            x_query = c_fp32
        else:
            mlp_in = torch.cat([v_stem, v_sol], dim=-1) if self.use_solution else v_stem
            d_q = self.norm_d_raw(self.mlp_d(mlp_in.float()))

            # Dual decoupled exercise representations (Section 2.3)
            x_q = c_fp32 + mu_q.unsqueeze(-1) * d_q
            x_query = c_fp32 + d_q

        return {
            "mu_concept": mu_concept,
            "delta_mu_txt": delta_mu_txt,
            "delta_mu_vis": delta_mu_vis,
            "delta_mu_stem": delta_mu_stem,
            "delta_mu_sol": delta_mu_sol,
            "epsilon_q": epsilon_q,
            "tilde_mu": tilde_mu,
            "mu_q": mu_q,
            "d_q": d_q,
            "x_q": x_q,
            "x_query": x_query,
        }
