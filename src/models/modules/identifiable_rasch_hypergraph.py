"""
Subsystem 2: Hypergraph Concept Representation, Identifiable Difficulty Decomposition & Gram-Schmidt Disentanglement.
Implements the exact mathematical specification for ACD-MMKTv3 (Section 3, Subsystem 2),
plus backward-compatible architectural ablations for C5, C6, C7, and C8 validation:
- concept_graph_mode: "hgnn" (default), "zero_layer_semantic", "random_init_hgnn", "leaf_only_hgnn", "pairwise_gcn".
- hgnn_residual: True (default) or False.
- difficulty_bias: False (default) or True (ablate bias-free final linear layers).
- use_lltm_r_residual: False (default) or True (add per-item ID random residual epsilon_q, LLTM-R).
- visual_load_mode: "signed_tanh" (default), "nonneg_softplus", "nonneg_sigmoid", "unbounded_linear", "no_lambda_mod".
- ortho_mode: "gram_schmidt" (default), "none", "soft_cosine", "subspace".
"""

from typing import Dict, Any, Optional
import torch
import torch.nn as nn
import torch.nn.functional as F


class HypergraphConceptEncoder(nn.Module):
    """
    Subsystem 2.1: Hypergraph Neural Network for Knowledge Component Representations.
    """

    def __init__(
        self,
        num_kcs: int = 1175,
        d_raw_kc: int = 768,
        d_model: int = 128,
        hgnn_layers: int = 2,
        dropout: float = 0.15,
        use_hypergraph: bool = True,
        use_multimodal: bool = True,
        concept_graph_mode: str = "hgnn",
        hgnn_residual: bool = True,
    ):
        super().__init__()
        self.num_kcs = num_kcs
        self.d_model = d_model
        self.hgnn_layers = hgnn_layers
        self.use_hypergraph = use_hypergraph
        self.use_multimodal = use_multimodal
        self.concept_graph_mode = str(concept_graph_mode).lower()
        self.hgnn_residual = bool(hgnn_residual)

        if not self.use_multimodal:
            self.kc_proj = None
            self.kc_embedding = nn.Embedding(num_kcs, d_model)
            nn.init.normal_(self.kc_embedding.weight, std=0.02)
            self.norm_kc_init = nn.LayerNorm(d_model)
            if self.use_hypergraph:
                self.hgnn_weights = nn.ParameterList([
                    nn.Parameter(torch.empty(d_model, d_model)) for _ in range(hgnn_layers)
                ])
                self.hgnn_norms = nn.ModuleList([
                    nn.LayerNorm(d_model) for _ in range(hgnn_layers)
                ])
                self.dropout = nn.Dropout(dropout)
                for w in self.hgnn_weights:
                    nn.init.xavier_uniform_(w)
            else:
                self.hgnn_weights = None
                self.hgnn_norms = None
                self.dropout = nn.Dropout(dropout)
        elif not self.use_hypergraph:
            self.kc_proj = None
            self.kc_embedding = nn.Embedding(num_kcs, d_model)
            nn.init.normal_(self.kc_embedding.weight, std=0.02)
            self.norm_kc = nn.LayerNorm(d_model)
            self.hgnn_weights = None
            self.hgnn_norms = None
            self.dropout = None
        elif self.concept_graph_mode == "zero_layer_semantic":
            # Semantic RoBERTa initialization projected directly without graph propagation
            self.kc_embedding = None
            self.kc_proj = nn.Linear(d_raw_kc, d_model)
            self.norm_kc_init = nn.LayerNorm(d_model)
            self.hgnn_weights = None
            self.hgnn_norms = None
            self.dropout = nn.Dropout(dropout)
        elif self.concept_graph_mode == "random_init_hgnn":
            # Random learnable KC init propagated through HGNN (separates graph vs semantics)
            self.kc_proj = None
            self.kc_embedding = nn.Embedding(num_kcs, d_model)
            nn.init.normal_(self.kc_embedding.weight, std=0.02)
            self.norm_kc_init = nn.LayerNorm(d_model)
            self.hgnn_weights = nn.ParameterList([
                nn.Parameter(torch.empty(d_model, d_model)) for _ in range(hgnn_layers)
            ])
            self.hgnn_norms = nn.ModuleList([
                nn.LayerNorm(d_model) for _ in range(hgnn_layers)
            ])
            self.dropout = nn.Dropout(dropout)
            for w in self.hgnn_weights:
                nn.init.xavier_uniform_(w)
        else:
            # Default: "hgnn", "leaf_only_hgnn", "pairwise_gcn"
            self.kc_embedding = None
            self.kc_proj = nn.Linear(d_raw_kc, d_model)
            self.norm_kc_init = nn.LayerNorm(d_model)
            self.hgnn_weights = nn.ParameterList([
                nn.Parameter(torch.empty(d_model, d_model)) for _ in range(hgnn_layers)
            ])
            self.hgnn_norms = nn.ModuleList([
                nn.LayerNorm(d_model) for _ in range(hgnn_layers)
            ])
            self.dropout = nn.Dropout(dropout)
            for w in self.hgnn_weights:
                nn.init.xavier_uniform_(w)

    def compute_all_kc_embeddings(
        self,
        raw_kc_emb: Optional[torch.Tensor],
        hypergraph_G: torch.Tensor,
    ) -> torch.Tensor:
        """Compute enriched KC representations for all KCs."""
        if not self.use_multimodal:
            all_kc_indices = torch.arange(self.num_kcs, device=hypergraph_G.device)
            E_K = self.norm_kc_init(self.kc_embedding(all_kc_indices))
            if not self.use_hypergraph:
                return E_K
        elif not self.use_hypergraph:
            return self.norm_kc(self.kc_embedding.weight)
        elif self.concept_graph_mode == "zero_layer_semantic":
            return self.norm_kc_init(self.kc_proj(raw_kc_emb.float()))
        elif self.concept_graph_mode == "random_init_hgnn":
            all_kc_indices = torch.arange(self.num_kcs, device=hypergraph_G.device)
            E_K = self.norm_kc_init(self.kc_embedding(all_kc_indices))
        else:
            E_K = self.norm_kc_init(self.kc_proj(raw_kc_emb.float()))

        G = hypergraph_G.float()
        for l in range(self.hgnn_layers):
            W = self.hgnn_weights[l]
            prop = torch.matmul(torch.matmul(G, E_K), W)
            prop = self.dropout(F.leaky_relu(prop, negative_slope=0.2))
            E_K = self.hgnn_norms[l](E_K + prop if self.hgnn_residual else prop)
        return E_K

    def forward(
        self,
        all_kc_emb: torch.Tensor,
        leaf_kcs: torch.Tensor,
        leaf_kc_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Aggregate core concept representation c_C for given items."""
        kc_vecs = F.embedding(leaf_kcs, all_kc_emb)
        mask_float = leaf_kc_mask.unsqueeze(-1).float()
        sum_vecs = (kc_vecs * mask_float).sum(dim=1)
        sum_mask = mask_float.sum(dim=1).clamp(min=1e-8)
        return sum_vecs / sum_mask


class IdentifiableRaschHypergraph(nn.Module):
    """
    Subsystem 2 of ACD-MMKTv3: Identifiable Difficulty Decomposition & Gram-Schmidt Disentanglement.
    """

    def __init__(
        self,
        num_kcs: int = 1175,
        d_raw_kc: int = 768,
        d_model: int = 128,
        hgnn_layers: int = 2,
        gamma_vis: float = 1.5,
        dropout: float = 0.15,
        use_solution: bool = True,
        use_visual: bool = True,
        use_hypergraph: bool = True,
        use_gram_schmidt: bool = True,
        unanchored_concept: bool = False,
        use_multimodal: bool = True,
        concept_graph_mode: str = "hgnn",
        hgnn_residual: bool = True,
        difficulty_bias: bool = False,
        use_lltm_r_residual: bool = False,
        num_questions: int = 0,
        visual_load_mode: str = "signed_tanh",
        ortho_mode: str = "gram_schmidt",
    ):
        super().__init__()
        self.d_model = d_model
        self.gamma_vis = gamma_vis
        self.use_solution = use_solution
        self.use_visual = use_visual
        self.use_hypergraph = use_hypergraph
        self.use_gram_schmidt = use_gram_schmidt
        self.unanchored_concept = unanchored_concept
        self.use_multimodal = use_multimodal
        self.difficulty_bias = bool(difficulty_bias)
        self.use_lltm_r_residual = bool(use_lltm_r_residual)
        self.visual_load_mode = str(visual_load_mode).lower()
        self.ortho_mode = "none" if not use_gram_schmidt else str(ortho_mode).lower()

        # 2.1 Hypergraph Concept Encoder
        self.concept_encoder = HypergraphConceptEncoder(
            num_kcs=num_kcs,
            d_raw_kc=d_raw_kc,
            d_model=d_model,
            hgnn_layers=hgnn_layers,
            dropout=dropout,
            use_hypergraph=use_hypergraph,
            use_multimodal=use_multimodal,
            concept_graph_mode=concept_graph_mode,
            hgnn_residual=hgnn_residual,
        )

        # 2.2 Concept baseline difficulty head (if unanchored)
        if self.unanchored_concept:
            self.fc_unanchored_concept = nn.Linear(d_model, 1, bias=True)
            nn.init.constant_(self.fc_unanchored_concept.bias, -1.37)
            nn.init.normal_(self.fc_unanchored_concept.weight, std=0.01)
        else:
            self.fc_unanchored_concept = None

        # Optional LLTM-R item-specific residual parameter epsilon_q (C6 ablation)
        if self.use_lltm_r_residual and num_questions > 0:
            self.item_diff_residual = nn.Embedding(num_questions, 1)
            nn.init.zeros_(self.item_diff_residual.weight)
        else:
            self.item_diff_residual = None

        if not self.use_multimodal:
            self.fc_txt_hidden = None
            self.fc_txt_out = None
            self.fc_vis_hidden = None
            self.fc_vis_out = None
            self.fc_sol_hidden = None
            self.fc_sol_out = None
            self.mlp_d = None
            self.norm_d_raw = None
            return

        # Stem text difficulty head
        self.fc_txt_hidden = nn.Linear(d_model, d_model, bias=self.difficulty_bias)
        self.fc_txt_out = nn.Linear(d_model, 1, bias=self.difficulty_bias)
        nn.init.normal_(self.fc_txt_out.weight, std=0.01)
        if self.difficulty_bias:
            nn.init.zeros_(self.fc_txt_out.bias)

        # Stem visual difficulty head
        if self.use_visual:
            self.fc_vis_hidden = nn.Linear(d_model, d_model, bias=self.difficulty_bias)
            self.fc_vis_out = nn.Linear(d_model, 1, bias=self.difficulty_bias)
            nn.init.normal_(self.fc_vis_out.weight, std=0.01)
            if self.difficulty_bias:
                nn.init.zeros_(self.fc_vis_out.bias)
        else:
            self.fc_vis_hidden = None
            self.fc_vis_out = None

        # Solution algorithmic difficulty head
        if self.use_solution:
            self.fc_sol_hidden = nn.Linear(d_model, d_model, bias=self.difficulty_bias)
            self.fc_sol_out = nn.Linear(d_model, 1, bias=self.difficulty_bias)
            nn.init.normal_(self.fc_sol_out.weight, std=0.01)
            if self.difficulty_bias:
                nn.init.zeros_(self.fc_sol_out.bias)
        else:
            self.fc_sol_hidden = None
            self.fc_sol_out = None

        # 2.3 Variation Projector MLP_d
        in_dim = 2 * d_model if self.use_solution else d_model
        self.mlp_d = nn.Sequential(
            nn.Linear(in_dim, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, d_model),
        )
        self.norm_d_raw = nn.LayerNorm(d_model)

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
        q_ids: Optional[torch.Tensor] = None,
        kc_subspace_basis: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """Forward pass for Subsystem 2."""
        M = c_C.size(0)
        device = c_C.device

        if self.unanchored_concept and self.fc_unanchored_concept is not None:
            mu_concept = self.fc_unanchored_concept(c_C).squeeze(-1)
        else:
            mu_concept = mu_concept_prior.view(-1).float()

        if not self.use_multimodal:
            zero_delta = torch.zeros(M, device=device, dtype=torch.float32)
            tilde_mu = mu_concept.float()
            if self.item_diff_residual is not None and q_ids is not None:
                tilde_mu = tilde_mu + self.item_diff_residual(q_ids).squeeze(-1).float()
            mu_q = torch.sigmoid(tilde_mu)
            d_q = torch.zeros((M, self.d_model), device=device, dtype=torch.float32)
            return {
                "mu_concept": mu_concept,
                "delta_mu_txt": zero_delta,
                "delta_mu_vis": zero_delta,
                "delta_mu_stem": zero_delta,
                "delta_mu_sol": zero_delta,
                "tilde_mu": tilde_mu,
                "mu_q": mu_q,
                "d_q": d_q,
                "tilde_d": d_q,
                "x_q": c_C.float(),
            }

        # Stem text load
        h_txt = F.gelu(self.fc_txt_hidden(u_txt_q.float()))
        delta_mu_txt = self.fc_txt_out(h_txt).squeeze(-1).float()

        # Stem visual load (C7 variants)
        if self.use_visual and self.fc_vis_hidden is not None:
            h_vis = F.gelu(self.fc_vis_hidden(u_cross_q.float()))
            raw_vis = self.fc_vis_out(h_vis).squeeze(-1).float()
            m_i = m_img_q.view(-1).float()
            if self.visual_load_mode == "nonneg_softplus":
                delta_mu_vis = F.softplus(raw_vis) * m_i
            elif self.visual_load_mode == "nonneg_sigmoid":
                delta_mu_vis = self.gamma_vis * torch.sigmoid(raw_vis) * m_i
            elif self.visual_load_mode == "unbounded_linear":
                delta_mu_vis = raw_vis * m_i
            else:  # "signed_tanh" or "no_lambda_mod"
                delta_mu_vis = self.gamma_vis * torch.tanh(raw_vis) * m_i
        else:
            delta_mu_vis = torch.zeros_like(delta_mu_txt)

        if self.visual_load_mode == "no_lambda_mod":
            stem_vis_term = m_img_q.view(-1).float() * delta_mu_vis
        else:
            stem_vis_term = m_img_q.view(-1).float() * bar_lambda_q.view(-1).float() * delta_mu_vis
        delta_mu_stem = delta_mu_txt + stem_vis_term

        # Solution algorithmic load
        if self.use_solution and self.fc_sol_hidden is not None:
            h_sol = F.gelu(self.fc_sol_hidden(v_sol.float()))
            delta_mu_sol = self.fc_sol_out(h_sol).squeeze(-1).float()
        else:
            delta_mu_sol = torch.zeros_like(delta_mu_stem)

        tilde_mu = (mu_concept + delta_mu_stem + delta_mu_sol).float()
        if self.item_diff_residual is not None and q_ids is not None:
            tilde_mu = tilde_mu + self.item_diff_residual(q_ids).squeeze(-1).float()
        mu_q = torch.sigmoid(tilde_mu)

        # 2.3 Orthogonalization (C8 variants)
        mlp_in = torch.cat([v_stem, v_sol], dim=-1) if self.use_solution else v_stem
        tilde_d = self.norm_d_raw(self.mlp_d(mlp_in.float()))

        if self.ortho_mode == "gram_schmidt":
            c_fp32 = c_C.float()
            d_fp32 = tilde_d.float()
            dot_prod = (d_fp32 * c_fp32).sum(dim=-1, keepdim=True)
            c_norm_sq = (c_fp32 * c_fp32).sum(dim=-1, keepdim=True) + 1e-8
            d_q = d_fp32 - (dot_prod / c_norm_sq) * c_fp32
        elif self.ortho_mode == "subspace" and kc_subspace_basis is not None:
            d_fp32 = tilde_d.float()
            # Project out top-r KC subspace basis [d_model, r] and single c_C direction
            U = kc_subspace_basis.float()
            d_sub = d_fp32 - torch.matmul(torch.matmul(d_fp32, U), U.t())
            c_fp32 = c_C.float()
            dot_prod = (d_sub * c_fp32).sum(dim=-1, keepdim=True)
            c_norm_sq = (c_fp32 * c_fp32).sum(dim=-1, keepdim=True) + 1e-8
            d_q = d_sub - (dot_prod / c_norm_sq) * c_fp32
        else:  # "none" or "soft_cosine"
            d_q = tilde_d.float()

        x_q = c_C.float() + mu_q.unsqueeze(-1) * d_q

        return {
            "mu_concept": mu_concept,
            "delta_mu_txt": delta_mu_txt,
            "delta_mu_vis": delta_mu_vis,
            "delta_mu_stem": delta_mu_stem,
            "delta_mu_sol": delta_mu_sol,
            "tilde_mu": tilde_mu,
            "mu_q": mu_q,
            "d_q": d_q,
            "tilde_d": tilde_d,
            "x_q": x_q,
        }
