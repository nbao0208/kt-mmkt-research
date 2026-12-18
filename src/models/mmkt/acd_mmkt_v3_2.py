"""
End-to-End ACD-MMKTv3.2 Model Architecture.
Asymmetric Causal-Disentangled Multimodal Knowledge Tracing v3.2.

Implements docs/models/ACD-MMKTv3.2.md:
- Subsystem 1 (preserved intact): Text-Guided Cross-Modal Alignment & Cognitive Gating
  (shared q_pool^txt, Text->Image Cross-Attention with M_patch_q, cognitive gate lambda_q).
- Subsystem 2 (1-Layer Pairwise GCN + Two-Stage Content-Preserving LLTM-R):
  * Defaults to 1-layer Pairwise Co-Occurrence GCN (concept_mode="pairwise_gcn") with optional
    0-layer Semantic KC projection ("zero_layer_semantic").
  * Two-stage gated 4-term additive difficulty:
      tilde_mu = mu_concept + Delta_mu_stem + Delta_mu_sol + I(stage == 2) * epsilon_q
    where Stage 1 locks epsilon_q == 0 so multimodal content branches absorb all content-driven
    difficulty variance, and Stage 2 freezes content difficulty heads (with input detachment)
    while unlocking epsilon_q on seen training items (epsilon_q == 0 strictly for unseen items).
  * Removes 1D Gram-Schmidt orthogonalization; outputs difficulty-modulated historical keys
    x_tau = c_C + mu_q * d^q and difficulty-free target queries x_query = c_C + d^q.
- Subsystem 3 (Query-Decoupled Pairwise Real-Time Monotonic Retriever):
  * Decouples target query from tilde_mu_{q,t}, guaranteeing d(theta_{u,t})/d(tilde_mu_{q,t}) == 0.
  * Preserves atomic empirical experience stream y_tau without cross-step self-attention.
  * Pairwise real-time Ebbinghaus elapsed decay with per-head rates & kc_first/batch flags.
- Subsystem 4 (Identifiable Hadamard Ability & Monotonic 2PL-IRT Readout):
  * Full 4-Tier Pedagogical Evidence Extraction including Stage-2 epsilon_q and
    content-explanation ratio rho_content in Tier 2.
"""

from typing import Any, Dict, Optional
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models.modules.text_guided_cross_aligner import TextGuidedCrossAligner
from src.models.modules.semantic_lltmr_psychometrics import (
    SemanticConceptEncoder,
    LLTMRPsychometricDecomposer,
)
from src.models.modules.pairwise_monotonic_retriever import PairwiseMonotonicRetriever
from src.models.modules.identifiable_2pl_irt import Identifiable2PLIRT


class ACDMMKTv3_2(nn.Module):
    """
    Asymmetric Causal-Disentangled Multimodal Knowledge Tracing Model v3.2.
    """

    def __init__(
        self,
        static_item_bank: Dict[str, torch.Tensor],
        d_raw_txt: int = 768,
        d_raw_img: int = 768,
        d_model: int = 128,
        num_heads: int = 4,
        max_seq_len: int = 200,
        dropout: float = 0.15,
        p_drop: float = 0.15,
        concept_mode: str = "pairwise_gcn",
        gcn_layers: int = 1,
        gamma_vis: float = 1.5,
        delta_a: float = 0.1,
        use_solution: bool = True,
        use_visual: bool = True,
        use_exercise_attn: bool = True,
        use_lltm_r_residual: bool = True,
        post_diag_mode: str = "none",
        use_multimodal: bool = True,
        use_3pl_guessing: bool = False,
        max_guess: float = 0.25,
        is_mcq_ctx_idx: int = 0,
        kc_aware_decay: bool = False,
        split_batch_signal: bool = False,
    ):
        """
        Initialize ACDMMKTv3_2.

        Args:
            static_item_bank: Dictionary of pre-extracted multimodal tensors and KC metadata.
            d_raw_txt: Raw text feature dimension (768).
            d_raw_img: Raw visual patch feature dimension (768).
            d_model: Latent embedding dimension (128).
            num_heads: Number of attention heads (4).
            max_seq_len: Maximum sequence window length (200).
            dropout: Dropout probability (0.15).
            p_drop: Asymmetric stem visual modality dropout probability (0.15).
            concept_mode: Concept representation mode ("pairwise_gcn" default or "zero_layer_semantic").
            gcn_layers: Number of GCN propagation layers when concept_mode="pairwise_gcn" (1).
            gamma_vis: Bound for bidirectional signed visual cognitive load [-gamma_vis, +gamma_vis].
            delta_a: Minimum positive discrimination floor (0.1).
            use_solution: Whether solution algorithmic stream is enabled (True).
            use_visual: Whether stem visual stream is enabled (True).
            use_exercise_attn: Whether Stream 1 applies Causal Self-Attention (True=standard, False=lite).
            use_lltm_r_residual: Whether LLTM-R item-specific residual epsilon_q is enabled in Stage 2 (True).
            post_diag_mode: Causal history post-diagnostic mode ("none", "behavioral", or "diagnostic").
            use_multimodal: Whether multimodal content branches are enabled (False = Pure KC).
            use_3pl_guessing: Whether Format-Conditioned Bounded 3PL-IRT guessing c_q is enabled (default: False).
            max_guess: Upper bound for 3PL guessing probability on MCQs (default: 0.25).
            is_mcq_ctx_idx: Column index in question_static_ctx encoding MCQ format flag (0=Eedi, 1=XES3G5M).
            kc_aware_decay: Whether C10 splits |t-tau| into same-KC and other-KC intervening counts (default: False).
            split_batch_signal: Whether C10 splits batch_flag into is_zero_dt and same_quiz_pair (default: False).
        """
        super().__init__()
        self.d_model = int(d_model)
        self.num_heads = int(num_heads)
        self.max_seq_len = int(max_seq_len)
        self.dropout_rate = float(dropout)
        self.p_drop = float(p_drop)
        self.concept_mode = str(concept_mode).lower()
        self.gcn_layers = max(1, int(gcn_layers))
        self.gamma_vis = float(gamma_vis)
        self.delta_a = float(delta_a)
        self.use_solution = bool(use_solution)
        self.use_visual = bool(use_visual)
        self.use_exercise_attn = bool(use_exercise_attn)
        self.use_lltm_r_residual = bool(use_lltm_r_residual)
        self.post_diag_mode = str(post_diag_mode).lower()
        self.use_multimodal = bool(use_multimodal)
        self.use_3pl_guessing = bool(use_3pl_guessing)
        self.max_guess = float(max_guess)
        self.is_mcq_ctx_idx = int(is_mcq_ctx_idx)
        self.kc_aware_decay = bool(kc_aware_decay)
        self.split_batch_signal = bool(split_batch_signal)

        # Compatibility flags for shared audit and explainability tools
        self.query_decoupled = True
        self.unanchored_concept = False

        # Register structural metadata unconditionally; allocate heavy multimodal token/patch tensors only when enabled
        self.register_buffer("bank_modality_masks", static_item_bank["modality_masks"].float(), persistent=False)
        self.register_buffer("bank_leaf_kcs", static_item_bank["question_leaf_kcs"].long(), persistent=False)
        self.register_buffer("bank_kc_mask", static_item_bank["question_kc_mask"].bool(), persistent=False)
        self.num_questions = int(self.bank_modality_masks.size(0))

        if self.use_multimodal:
            self.register_buffer("acd_E_txt_q", static_item_bank["acd_E_txt_q"].half(), persistent=False)
            self.register_buffer("acd_mask_txt_q", static_item_bank["acd_mask_txt_q"].bool(), persistent=False)
            self.register_buffer("acd_E_img_q", static_item_bank["acd_E_img_q"].half(), persistent=False)
            self.register_buffer("acd_E_txt_s", static_item_bank["acd_E_txt_s"].half(), persistent=False)
            self.register_buffer("acd_mask_txt_s", static_item_bank["acd_mask_txt_s"].bool(), persistent=False)
            self.register_buffer("acd_E_img_s", static_item_bank["acd_E_img_s"].half(), persistent=False)
            self.register_buffer("acd_kc_init_emb", static_item_bank["acd_kc_init_emb"].float(), persistent=False)
            self.num_kcs = int(self.acd_kc_init_emb.size(0))
        else:
            self.acd_E_txt_q = None
            self.acd_mask_txt_q = None
            self.acd_E_img_q = None
            self.acd_E_txt_s = None
            self.acd_mask_txt_s = None
            self.acd_E_img_s = None
            if "acd_kc_init_emb" in static_item_bank and static_item_bank["acd_kc_init_emb"] is not None:
                self.register_buffer("acd_kc_init_emb", static_item_bank["acd_kc_init_emb"].float(), persistent=False)
                self.num_kcs = int(self.acd_kc_init_emb.size(0))
            else:
                self.acd_kc_init_emb = None
                if "num_kcs" in static_item_bank and static_item_bank["num_kcs"] is not None:
                    self.num_kcs = int(static_item_bank["num_kcs"])
                elif self.bank_kc_mask.any():
                    self.num_kcs = int(self.bank_leaf_kcs[self.bank_kc_mask].max().item()) + 1
                else:
                    self.num_kcs = int(self.bank_leaf_kcs.max().item()) + 1

        self.register_buffer(
            "bank_static_ctx",
            static_item_bank.get(
                "question_static_ctx",
                torch.zeros((self.num_questions, 15), dtype=torch.float32),
            ).float(),
            persistent=False,
        )

        num_patches = int(self.acd_E_img_q.size(1)) if (self.acd_E_img_q is not None and self.acd_E_img_q.ndim >= 2) else 49
        if "M_patch_q" in static_item_bank and static_item_bank["M_patch_q"] is not None:
            self.register_buffer("bank_M_patch_q", static_item_bank["M_patch_q"].float(), persistent=False)
        else:
            self.register_buffer("bank_M_patch_q", torch.zeros((self.num_questions, num_patches), dtype=torch.float32), persistent=False)

        if 0 <= self.is_mcq_ctx_idx < self.bank_static_ctx.size(1):
            is_mcq_vec = (self.bank_static_ctx[:, self.is_mcq_ctx_idx] > 0.5).float()
        else:
            is_mcq_vec = torch.ones(self.num_questions, dtype=torch.float32)
        self.register_buffer("bank_is_mcq", is_mcq_vec, persistent=False)

        # Persistent buffers so checkpoint reload automatically restores stage & seen-item mask
        self.register_buffer("training_stage_buf", torch.tensor(1, dtype=torch.int64), persistent=True)
        self.register_buffer("seen_item_mask", torch.ones(self.num_questions, dtype=torch.bool), persistent=True)

        # Dataset-calibrated default concept prior on logit scale
        if "mu_concept_folds" in static_item_bank and static_item_bank["mu_concept_folds"] is not None:
            self.default_mu_concept = float(static_item_bank["mu_concept_folds"].float().mean().item())
        elif "mu_concept" in static_item_bank and static_item_bank["mu_concept"] is not None:
            self.default_mu_concept = float(static_item_bank["mu_concept"].float().mean().item())
        else:
            self.default_mu_concept = -1.37

        # Symmetric co-occurrence adjacency matrix for pairwise_gcn mode
        if self.concept_mode == "pairwise_gcn":
            adj_co = SemanticConceptEncoder.build_pairwise_cooccurrence_adj(
                num_kcs=self.num_kcs,
                leaf_kcs=self.bank_leaf_kcs,
                kc_mask=self.bank_kc_mask,
            )
            self.register_buffer("adj_co", adj_co, persistent=False)
        else:
            self.adj_co = None

        # -------------------------------------------------------------
        # Subsystems Initialization
        # -------------------------------------------------------------
        # Subsystem 1: Text-Guided Cross-Modal Alignment & Cognitive Gating
        has_solution_images = bool((self.bank_modality_masks[:, 2] > 0.5).any().item())
        self.sub1 = TextGuidedCrossAligner(
            d_raw_txt=d_raw_txt,
            d_raw_img=d_raw_img,
            d_model=self.d_model,
            d_static_ctx=15,
            dropout=self.dropout_rate,
            use_visual=self.use_visual and self.use_multimodal,
            use_solution=self.use_solution and self.use_multimodal,
            use_multimodal=self.use_multimodal,
            has_solution_images=has_solution_images,
        )

        # Subsystem 2: Semantic Concept Encoder & Two-Stage LLTM-R Decomposer
        self.sub2 = LLTMRPsychometricDecomposer(
            num_kcs=self.num_kcs,
            num_questions=self.num_questions,
            d_raw_kc=d_raw_txt,
            d_model=self.d_model,
            concept_mode=self.concept_mode,
            gcn_layers=self.gcn_layers,
            gamma_vis=self.gamma_vis,
            dropout=self.dropout_rate,
            use_solution=self.use_solution,
            use_visual=self.use_visual,
            use_lltm_r_residual=self.use_lltm_r_residual,
            use_multimodal=self.use_multimodal,
        )

        # Subsystem 3: Query-Decoupled Pairwise Real-Time Monotonic Retriever
        if self.post_diag_mode == "behavioral":
            self.d_post_diag = 4
        elif self.post_diag_mode == "diagnostic":
            self.d_post_diag = int(static_item_bank.get("d_post_diag", 8))
        else:
            self.d_post_diag = 0

        self.sub3 = PairwiseMonotonicRetriever(
            d_model=self.d_model,
            num_heads=self.num_heads,
            max_seq_len=self.max_seq_len,
            dropout=self.dropout_rate,
            d_post_diag=self.d_post_diag,
            use_exercise_attn=self.use_exercise_attn,
            kc_aware_decay=self.kc_aware_decay,
            split_batch_signal=self.split_batch_signal,
        )

        # Subsystem 4: Identifiable Hadamard Ability & Monotonic 2PL/3PL-IRT
        self.sub4 = Identifiable2PLIRT(
            d_model=self.d_model,
            delta_a=self.delta_a,
            use_deep_irt=True,
            use_solution=self.use_solution,
            use_multimodal=self.use_multimodal,
            ability_interaction_mode="hadamard",
            discrimination_mode="content_2pl",
            num_questions=self.num_questions,
            use_3pl_guessing=self.use_3pl_guessing,
            max_guess=self.max_guess,
        )

        self.cached_item_properties: Optional[Dict[str, torch.Tensor]] = None
        self.detach_content_in_stage2: bool = True
        # Initialize cleanly in Stage 1 (epsilon_q frozen at 0)
        self.set_training_stage(1, freeze_sub1=False, reset_residual=True)

    @property
    def training_stage(self) -> int:
        """Return active training stage (1 or 2) stored in persistent buffer."""
        return int(self.training_stage_buf.item())

    def set_training_stage(
        self,
        stage: int,
        freeze_sub1: bool = False,
        reset_residual: bool = False,
    ) -> None:
        """
        Configure Two-Stage Content-Preserving Residual Training state.

        Stage 1:
            - Locks epsilon_q == 0 (non-trainable) so Delta_mu_stem and Delta_mu_sol absorb
              all content-explainable difficulty variance.
            - Enables gradients on Subsystem 1 and all 6 content difficulty head matrices.
        Stage 2:
            - Freezes all 6 content difficulty head matrices (W_txt, w_txt, W_vis, w_vis, W_sol, w_sol)
              and detaches their inputs during forward pass so L_BCE/L_sparse cannot shrink
              content difficulty amplitudes.
            - Optionally freezes Subsystem 1 when freeze_sub1=True.
            - Unlocks item_diff_residual epsilon_q (zero-initialized if reset_residual=True).
        """
        stage_int = int(stage)
        if stage_int not in (1, 2):
            raise ValueError(f"Unsupported training stage '{stage}'. Expected 1 or 2.")

        self.training_stage_buf.fill_(stage_int)

        if stage_int == 1:
            for p in self.sub1.parameters():
                p.requires_grad = True
            for p in self.sub2.concept_encoder.parameters():
                p.requires_grad = True
            self.sub2.set_content_difficulty_trainable(True)
            self.sub2.set_residual_trainable(False, reset_zero=reset_residual)
        else:
            if freeze_sub1:
                for p in self.sub1.parameters():
                    p.requires_grad = False
                for p in self.sub2.concept_encoder.parameters():
                    p.requires_grad = False
            self.sub2.set_content_difficulty_trainable(False)
            self.sub2.set_residual_trainable(True, reset_zero=reset_residual)

        self.clear_item_bank_cache()

    def enable_single_stage_joint_ablation(self) -> None:
        """
        Configure single-stage joint ablation mode (used exclusively for Suite-2 ablation):
        unlocks item_diff_residual epsilon_q alongside trainable Subsystem 1 and all 6
        content difficulty heads without Stage-2 input detachment.
        """
        self.training_stage_buf.fill_(2)
        self.detach_content_in_stage2 = False
        for p in self.sub1.parameters():
            p.requires_grad = True
        for p in self.sub2.concept_encoder.parameters():
            p.requires_grad = True
        self.sub2.set_content_difficulty_trainable(True)
        self.sub2.set_residual_trainable(True, reset_zero=True)
        self.clear_item_bank_cache()

    def set_seen_item_mask(self, n_q: torch.Tensor) -> None:
        """
        Update the seen-item mask from fold-specific training attempt counts N_q^(f).
        Ensures epsilon_q == 0.0 strictly for unseen questions (N_q == 0).
        """
        mask = (n_q.to(self.seen_item_mask.device) > 0).bool()
        self.seen_item_mask.copy_(mask)
        self.clear_item_bank_cache()

    def compute_all_kc_embeddings(self) -> torch.Tensor:
        """Compute concept embeddings E_K across all KCs in the knowledge bank."""
        return self.sub2.concept_encoder.compute_all_kc_embeddings(
            raw_kc_emb=self.acd_kc_init_emb,
            adj_co=self.adj_co,
        )

    def _forward_items_chunk(
        self,
        q_ids: torch.Tensor,
        all_kc_emb: torch.Tensor,
        mu_concept_prior: torch.Tensor,
        modality_masks: Optional[torch.Tensor] = None,
        return_cross_weights: bool = False,
    ) -> Dict[str, Any]:
        """Compute static item representations and IRT parameters for a micro-chunk of questions."""
        q_ids = q_ids.long()
        leaf_kcs = self.bank_leaf_kcs[q_ids]
        leaf_kc_mask = self.bank_kc_mask[q_ids]
        mod_masks = self.bank_modality_masks[q_ids] if modality_masks is None else modality_masks

        # 1. Core Concept Vector c_C
        c_C = self.sub2.concept_encoder(
            all_kc_emb=all_kc_emb,
            leaf_kcs=leaf_kcs,
            leaf_kc_mask=leaf_kc_mask,
        )

        E_txt_q = self.acd_E_txt_q[q_ids] if (self.use_multimodal and self.acd_E_txt_q is not None) else None
        mask_txt_q = self.acd_mask_txt_q[q_ids] if (self.use_multimodal and self.acd_mask_txt_q is not None) else None
        E_img_q = self.acd_E_img_q[q_ids] if (self.use_multimodal and self.use_visual and self.acd_E_img_q is not None) else None
        M_patch_q = self.bank_M_patch_q[q_ids] if (self.use_multimodal and self.use_visual) else None

        E_txt_s = self.acd_E_txt_s[q_ids] if (self.use_multimodal and self.use_solution and self.acd_E_txt_s is not None) else None
        mask_txt_s = self.acd_mask_txt_s[q_ids] if (self.use_multimodal and self.use_solution and self.acd_mask_txt_s is not None) else None
        E_img_s = self.acd_E_img_s[q_ids] if (self.use_multimodal and self.use_solution and self.use_visual and self.acd_E_img_s is not None) else None
        static_ctx = self.bank_static_ctx[q_ids]

        # 2. Subsystem 1: Text-Guided Cross-Modal Alignment & Cognitive Gating
        sub1_out = self.sub1(
            E_txt_q=E_txt_q,
            mask_txt_q=mask_txt_q,
            E_img_q=E_img_q,
            M_patch_q=M_patch_q,
            E_txt_s=E_txt_s,
            mask_txt_s=mask_txt_s,
            E_img_s=E_img_s,
            modality_masks=mod_masks,
            c_C=c_C,
            c_ctx=static_ctx,
            return_cross_weights=return_cross_weights,
        )

        # 3. Subsystem 2: Two-Stage LLTM-R Decomposition & Dual Decoupled Exercise Vectors
        is_stage2 = (self.training_stage == 2)
        sub2_out = self.sub2(
            v_stem=sub1_out["v_stem"],
            v_sol=sub1_out["v_sol"],
            u_txt_q=sub1_out["u_txt_q"],
            u_cross_q=sub1_out["u_cross_q"],
            bar_lambda_q=sub1_out["bar_lambda_q"],
            m_img_q=mod_masks[:, 0:1],
            c_C=c_C,
            mu_concept_prior=mu_concept_prior,
            q_ids=q_ids,
            seen_item_mask=self.seen_item_mask,
            enable_residual=is_stage2,
            detach_content_diff_inputs=(is_stage2 and self.detach_content_in_stage2),
        )

        # 4. Subsystem 4 Content Discrimination a_q and optional 3PL guessing c_q
        if not self.use_multimodal:
            disc_in = c_C
        elif self.use_solution:
            disc_in = torch.cat([c_C, sub1_out["v_stem"], sub1_out["v_sol"]], dim=-1)
        else:
            disc_in = torch.cat([c_C, sub1_out["v_stem"]], dim=-1)
        raw_a = self.sub4.fc_a(disc_in).squeeze(-1).float()
        a_q = F.softplus(raw_a) + self.delta_a
        is_mcq_u = self.bank_is_mcq[q_ids]
        c_q = self.sub4.compute_guessing(
            c_C_t=c_C,
            v_stem_t=sub1_out["v_stem"],
            v_sol_t=sub1_out["v_sol"],
            is_mcq=is_mcq_u,
        )

        return {
            "q_ids": q_ids,
            "c_C": c_C,
            "v_stem": sub1_out["v_stem"],
            "v_sol": sub1_out["v_sol"],
            "lambda_q": sub1_out["lambda_q"],
            "bar_lambda_q": sub1_out["bar_lambda_q"],
            "beta_txt_q": sub1_out["beta_txt_q"],
            "beta_txt_s": sub1_out["beta_txt_s"],
            "A_cross_q": sub1_out["A_cross_q"],
            "u_txt_q": sub1_out["u_txt_q"],
            "u_cross_q": sub1_out["u_cross_q"],
            "mu_concept": sub2_out["mu_concept"],
            "delta_mu_txt": sub2_out["delta_mu_txt"],
            "delta_mu_vis": sub2_out["delta_mu_vis"],
            "delta_mu_stem": sub2_out["delta_mu_stem"],
            "delta_mu_sol": sub2_out["delta_mu_sol"],
            "epsilon_q": sub2_out["epsilon_q"],
            "tilde_mu": sub2_out["tilde_mu"],
            "mu_q": sub2_out["mu_q"],
            "d_q": sub2_out["d_q"],
            "x_q": sub2_out["x_q"],
            "x_query": sub2_out["x_query"],
            "a_q": a_q,
            "c_guess": c_q,
            "is_mcq": is_mcq_u,
        }

    def forward_items(
        self,
        q_ids: torch.Tensor,
        all_kc_emb: torch.Tensor,
        mu_concept_prior: torch.Tensor,
        modality_masks: Optional[torch.Tensor] = None,
        chunk_size: int = 256,
        return_cross_weights: bool = False,
    ) -> Dict[str, Any]:
        """Compute static item representations for question IDs using micro-chunking."""
        q_ids = q_ids.long()
        M = q_ids.size(0)
        if M <= chunk_size:
            return self._forward_items_chunk(
                q_ids=q_ids,
                all_kc_emb=all_kc_emb,
                mu_concept_prior=mu_concept_prior,
                modality_masks=modality_masks,
                return_cross_weights=return_cross_weights,
            )

        accumulated: Dict[str, list] = {}
        for start_idx in range(0, M, chunk_size):
            end_idx = min(start_idx + chunk_size, M)
            sub_q = q_ids[start_idx:end_idx]
            sub_prior = mu_concept_prior[start_idx:end_idx]
            sub_masks = modality_masks[start_idx:end_idx] if modality_masks is not None else None
            chunk_out = self._forward_items_chunk(
                q_ids=sub_q,
                all_kc_emb=all_kc_emb,
                mu_concept_prior=sub_prior,
                modality_masks=sub_masks,
                return_cross_weights=return_cross_weights,
            )
            for k, v in chunk_out.items():
                if v is None:
                    continue
                accumulated.setdefault(k, []).append(v)

        return {k: torch.cat(v_list, dim=0) for k, v_list in accumulated.items()}

    def precompute_item_bank_cache(
        self,
        mu_concept_prior: Optional[torch.Tensor] = None,
        chunk_size: int = 256,
    ) -> None:
        """Precompute all item bank representations once for fast deterministic evaluation."""
        self.eval()
        with torch.no_grad():
            all_kc_emb = self.compute_all_kc_embeddings()
            all_q_ids = torch.arange(self.num_questions, device=self.bank_modality_masks.device)
            if mu_concept_prior is not None:
                prior_tensor = mu_concept_prior.to(all_q_ids.device)
            else:
                prior_tensor = torch.full(
                    (self.num_questions,),
                    self.default_mu_concept,
                    device=all_q_ids.device,
                    dtype=torch.float32,
                )

            self.cached_item_properties = self.forward_items(
                q_ids=all_q_ids,
                all_kc_emb=all_kc_emb,
                mu_concept_prior=prior_tensor,
                modality_masks=self.bank_modality_masks,
                chunk_size=chunk_size,
                return_cross_weights=False,
            )

    def clear_item_bank_cache(self) -> None:
        """Clear cached item bank representations."""
        self.cached_item_properties = None

    def forward(
        self,
        batch: Dict[str, torch.Tensor],
        mu_concept_prior: Optional[torch.Tensor] = None,
        use_cache: bool = True,
    ) -> Dict[str, Any]:
        """
        Sequential Knowledge Tracing forward pass for ACD-MMKTv3.2.

        Args:
            batch: Dictionary with q_seq, r_seq, seq_mask, loss_mask, norm_delta_t_lag,
                   norm_delta_t_kc, kc_first_flag, batch_flag, modality_masks, post_diag_vec.
            mu_concept_prior: Fold-specific Empirical Bayes concept logit prior [num_questions].
            use_cache: Use precomputed item bank cache during evaluation if masks match.

        Returns:
            Dictionary of logits, probabilities, IRT parameters, difficulty decomposition,
            training_stage, all_seen_epsilon_q, and retrieval attention weights.
        """
        q_seq = batch["q_seq"]
        r_seq = batch["r_seq"]
        seq_mask = batch["seq_mask"]
        B, L = q_seq.shape
        device = q_seq.device

        norm_delta_t_lag = batch.get("norm_delta_t_lag", batch.get("delta_t_lag"))
        norm_delta_t_kc = batch.get("norm_delta_t_kc", batch.get("delta_t_kc"))
        kc_first_flag = batch.get("kc_first_flag")
        if kc_first_flag is None and "delta_t_kc" in batch:
            kc_first_flag = (batch["delta_t_kc"] < 0).float()

        # Check whether evaluation batch overrides modality masks (e.g. missing-image stress test)
        custom_masks = batch.get("modality_masks")
        has_custom_masks = False
        if not self.training and self.use_visual and custom_masks is not None:
            active_q = q_seq[seq_mask.bool()] if seq_mask.bool().any() else q_seq.view(-1)
            if active_q.numel() > 0:
                bank_masks_active = self.bank_modality_masks[active_q]
                batch_masks_active = custom_masks[seq_mask.bool()] if seq_mask.bool().any() else custom_masks.view(-1, 3)
                if not torch.allclose(bank_masks_active, batch_masks_active):
                    has_custom_masks = True

        # -------------------------------------------------------------
        # Path A: Fast Evaluation using Precomputed Item Bank Cache
        # -------------------------------------------------------------
        if use_cache and not self.training and self.cached_item_properties is not None and not has_custom_masks:
            cache = self.cached_item_properties
            c_C_seq = cache["c_C"][q_seq]
            v_stem_seq = cache["v_stem"][q_seq]
            v_sol_seq = cache["v_sol"][q_seq]
            x_seq = cache["x_q"][q_seq]
            x_query_seq = cache["x_query"][q_seq]
            d_q_seq = cache["d_q"][q_seq]
            mu_q_seq = cache["mu_q"][q_seq]
            tilde_mu_seq = cache["tilde_mu"][q_seq]
            clean_tilde_mu_seq = tilde_mu_seq
            mu_concept_seq = cache["mu_concept"][q_seq]
            delta_mu_stem_seq = cache["delta_mu_stem"][q_seq]
            delta_mu_sol_seq = cache["delta_mu_sol"][q_seq]
            delta_mu_txt_seq = cache["delta_mu_txt"][q_seq]
            delta_mu_vis_seq = cache["delta_mu_vis"][q_seq]
            epsilon_q_seq = cache["epsilon_q"][q_seq]
            bar_lambda_seq = cache["bar_lambda_q"][q_seq]
            lambda_seq = cache["lambda_q"][q_seq]

            clean_item_props = None
            unique_q = None

        # -------------------------------------------------------------
        # Path B: Dynamic / Training Mode via Unique Item Batch Indexing
        # -------------------------------------------------------------
        else:
            all_kc_emb = self.compute_all_kc_embeddings()
            valid_mask = seq_mask.bool()
            unique_q = torch.unique(q_seq[valid_mask]) if valid_mask.any() else torch.unique(q_seq)

            if mu_concept_prior is not None:
                uniq_prior = mu_concept_prior[unique_q].to(device)
            else:
                uniq_prior = torch.full((len(unique_q),), self.default_mu_concept, device=device, dtype=torch.float32)

            uniq_clean_masks = self.bank_modality_masks[unique_q]

            # 1. Forward unique items on clean modalities (used by L_D^(CTT-IW), L_sparse)
            clean_item_props = self.forward_items(
                q_ids=unique_q,
                all_kc_emb=all_kc_emb,
                mu_concept_prior=uniq_prior,
                modality_masks=uniq_clean_masks,
                chunk_size=256,
                return_cross_weights=False,
            )

            # 2. Asymmetric Visual Modality Dropout during training (100% text preserved)
            if self.training and self.p_drop > 0.0 and self.use_visual:
                uniq_mod_masks = uniq_clean_masks.clone()
                drop_q = (torch.rand(len(unique_q), device=device) >= self.p_drop).float()
                uniq_mod_masks[:, 0] = uniq_mod_masks[:, 0] * drop_q
                if self.use_solution:
                    drop_s = (torch.rand(len(unique_q), device=device) >= self.p_drop).float()
                    uniq_mod_masks[:, 2] = uniq_mod_masks[:, 2] * drop_s

                dropped_sub_indices = torch.where((uniq_mod_masks != uniq_clean_masks).any(dim=-1))[0]
                if len(dropped_sub_indices) > 0:
                    dyn_item_props = {k: v.clone() if isinstance(v, torch.Tensor) else v for k, v in clean_item_props.items()}
                    dropped_props = self.forward_items(
                        q_ids=unique_q[dropped_sub_indices],
                        all_kc_emb=all_kc_emb,
                        mu_concept_prior=uniq_prior[dropped_sub_indices],
                        modality_masks=uniq_mod_masks[dropped_sub_indices],
                        chunk_size=256,
                        return_cross_weights=False,
                    )
                    for k, v in dropped_props.items():
                        if isinstance(v, torch.Tensor) and k in dyn_item_props:
                            dyn_item_props[k][dropped_sub_indices] = v
                else:
                    dyn_item_props = clean_item_props
            elif has_custom_masks and custom_masks is not None and self.use_visual:
                uniq_mod_masks = uniq_clean_masks.clone()
                for i_q, q_val in enumerate(unique_q):
                    pos = torch.where((q_seq == q_val) & valid_mask)
                    if len(pos[0]) > 0:
                        uniq_mod_masks[i_q] = custom_masks[pos[0][0], pos[1][0]]
                    else:
                        pos_fb = torch.where(q_seq == q_val)
                        if len(pos_fb[0]) > 0:
                            uniq_mod_masks[i_q] = custom_masks[pos_fb[0][0], pos_fb[1][0]]
                dyn_item_props = self.forward_items(
                    q_ids=unique_q,
                    all_kc_emb=all_kc_emb,
                    mu_concept_prior=uniq_prior,
                    modality_masks=uniq_mod_masks,
                    chunk_size=256,
                    return_cross_weights=False,
                )
            else:
                dyn_item_props = clean_item_props

            q_to_uniq = torch.full((self.num_questions,), -1, dtype=torch.long, device=device)
            q_to_uniq[unique_q] = torch.arange(len(unique_q), device=device)

            safe_q_seq = q_seq.clone()
            if (~valid_mask).any():
                safe_q_seq[~valid_mask] = unique_q[0]
            indices_in_uniq = q_to_uniq[safe_q_seq]

            c_C_seq = dyn_item_props["c_C"][indices_in_uniq]
            v_stem_seq = dyn_item_props["v_stem"][indices_in_uniq]
            v_sol_seq = dyn_item_props["v_sol"][indices_in_uniq]
            x_seq = dyn_item_props["x_q"][indices_in_uniq]
            x_query_seq = dyn_item_props["x_query"][indices_in_uniq]
            d_q_seq = dyn_item_props["d_q"][indices_in_uniq]
            mu_q_seq = dyn_item_props["mu_q"][indices_in_uniq]
            tilde_mu_seq = dyn_item_props["tilde_mu"][indices_in_uniq]
            clean_tilde_mu_seq = clean_item_props["tilde_mu"][indices_in_uniq]
            mu_concept_seq = dyn_item_props["mu_concept"][indices_in_uniq]
            delta_mu_stem_seq = dyn_item_props["delta_mu_stem"][indices_in_uniq]
            delta_mu_sol_seq = dyn_item_props["delta_mu_sol"][indices_in_uniq]
            delta_mu_txt_seq = dyn_item_props["delta_mu_txt"][indices_in_uniq]
            delta_mu_vis_seq = dyn_item_props["delta_mu_vis"][indices_in_uniq]
            epsilon_q_seq = dyn_item_props["epsilon_q"][indices_in_uniq]
            bar_lambda_seq = dyn_item_props["bar_lambda_q"][indices_in_uniq]
            lambda_seq = dyn_item_props["lambda_q"][indices_in_uniq]

        # -------------------------------------------------------------
        # Subsystem 3: Query-Decoupled Dual-Stream Encoder & Pairwise Retriever
        # -------------------------------------------------------------
        v_post_diag = None
        if self.post_diag_mode == "behavioral":
            batch_flag_b = batch.get("batch_flag", torch.zeros_like(r_seq, dtype=torch.float32)).unsqueeze(-1)
            norm_lag = (norm_delta_t_lag if norm_delta_t_lag is not None else torch.zeros_like(r_seq, dtype=torch.float32)).unsqueeze(-1)
            q_fmt = self.bank_static_ctx[q_seq, 0:1]
            v_post_diag = torch.cat([r_seq.unsqueeze(-1).float(), batch_flag_b.float(), norm_lag.float(), q_fmt.float()], dim=-1)
        elif self.post_diag_mode == "diagnostic":
            if "post_diag_vec" in batch and batch["post_diag_vec"] is not None:
                v_post_diag = batch["post_diag_vec"].to(device=device, dtype=torch.float32)
            else:
                v_post_diag = torch.zeros((B, L, self.d_post_diag), device=device, dtype=torch.float32)

        leaf_kcs_seq = batch.get("leaf_kcs", self.bank_leaf_kcs[q_seq])
        leaf_kc_mask_seq = batch.get("leaf_kc_mask", self.bank_kc_mask[q_seq])
        is_mcq_seq = self.bank_is_mcq[q_seq]
        quiz_id_seq = batch.get("quiz_id_seq")

        h_seq, tilde_x_seq, alpha_ret = self.sub3(
            x_seq=x_seq,
            c_C_seq=c_C_seq,
            mu_q_seq=mu_q_seq,
            d_q_seq=d_q_seq,
            r_seq=r_seq,
            delta_t_lag=norm_delta_t_lag,
            delta_t_kc=norm_delta_t_kc,
            v_post_diag=v_post_diag,
            x_query_seq=x_query_seq,
            kc_first_flag=kc_first_flag,
            batch_flag=batch.get("batch_flag"),
            leaf_kcs=leaf_kcs_seq,
            leaf_kc_mask=leaf_kc_mask_seq,
            quiz_id_seq=quiz_id_seq,
        )

        # -------------------------------------------------------------
        # Subsystem 4: Monotonic 2PL/3PL-IRT Readout
        # -------------------------------------------------------------
        logits, probs, theta, a_disc = self.sub4(
            h_t=h_seq,
            c_C_t=c_C_seq,
            d_q_t=d_q_seq,
            v_stem_t=v_stem_seq,
            v_sol_t=v_sol_seq,
            tilde_mu_t=tilde_mu_seq,
            tilde_x_t=tilde_x_seq,
            q_ids_seq=q_seq,
            is_mcq=is_mcq_seq,
        )
        c_guess_seq = (
            self.sub4.last_c_guess
            if (self.use_3pl_guessing and self.sub4.last_c_guess is not None)
            else torch.zeros_like(logits)
        )

        # Full Q_train residual vector for Stage 2 L2 penalty (1/|Q_train| sum_{q in Q_train} eps_q^2)
        all_seen_epsilon_q = None
        if self.training_stage == 2 and self.sub2.item_diff_residual is not None and self.seen_item_mask.any():
            all_seen_epsilon_q = self.sub2.item_diff_residual.weight.squeeze(-1).float()[self.seen_item_mask]

        return {
            "logits": logits,
            "probs": probs,
            "theta": theta,
            "a_disc": a_disc,
            "c_guess": c_guess_seq,
            "is_mcq": is_mcq_seq,
            "tilde_mu": tilde_mu_seq,
            "clean_tilde_mu": clean_tilde_mu_seq,
            "mu_q": mu_q_seq,
            "mu_concept": mu_concept_seq,
            "delta_mu_stem": delta_mu_stem_seq,
            "delta_mu_sol": delta_mu_sol_seq,
            "delta_mu_txt": delta_mu_txt_seq,
            "delta_mu_vis": delta_mu_vis_seq,
            "epsilon_q": epsilon_q_seq,
            "bar_lambda_q": bar_lambda_seq,
            "lambda_q": lambda_seq,
            "alpha_ret": alpha_ret,
            "unique_q": unique_q,
            "clean_item_props": clean_item_props,
            "training_stage": self.training_stage,
            "all_seen_epsilon_q": all_seen_epsilon_q,
        }

    @torch.no_grad()
    def extract_evidence(
        self,
        batch: Dict[str, torch.Tensor],
        sample_idx: int = 0,
        target_step: int = -1,
        top_k_history: int = 5,
        mu_concept_prior: Optional[torch.Tensor] = None,
    ) -> Dict[str, Any]:
        """
        Extract the 100% faithful 4-Tier Evidence Package E_t for ACD-MMKTv3.2,
        including the 4-term LLTM-R difficulty anatomy and content explanation ratio rho_content in Tier 2.
        """
        self.eval()
        q_seq = batch["q_seq"]
        seq_mask = batch["seq_mask"]
        eval_mask = batch.get("eval_mask", seq_mask)
        device = q_seq.device

        if target_step == -1:
            valid_steps = torch.where(eval_mask[sample_idx])[0]
            if len(valid_steps) > 0:
                t = int(valid_steps[-1].item())
            else:
                t = int(torch.where(seq_mask[sample_idx])[0][-1].item())
        else:
            t = target_step

        target_q_id = int(q_seq[sample_idx, t].item())
        outputs = self.forward(batch, mu_concept_prior=mu_concept_prior)

        all_kc_emb = self.compute_all_kc_embeddings()
        single_q = torch.tensor([target_q_id], device=device, dtype=torch.long)
        single_prior = (
            mu_concept_prior[single_q]
            if mu_concept_prior is not None
            else torch.tensor([self.default_mu_concept], device=device)
        )

        if "modality_masks" in batch and batch["modality_masks"] is not None:
            single_mask = batch["modality_masks"][sample_idx, t : t + 1].to(device)
        else:
            single_mask = self.bank_modality_masks[single_q]

        item_detail = self.forward_items(
            q_ids=single_q,
            all_kc_emb=all_kc_emb,
            mu_concept_prior=single_prior,
            modality_masks=single_mask,
            chunk_size=1,
            return_cross_weights=True,
        )

        # Tier 1: Psychometric Equilibrium Evidence
        theta_val = float(outputs["theta"][sample_idx, t].item())
        tilde_mu_val = float(outputs["tilde_mu"][sample_idx, t].item())
        mu_q_val = float(outputs["mu_q"][sample_idx, t].item())
        a_val = float(outputs["a_disc"][sample_idx, t].item())
        c_val = float(outputs["c_guess"][sample_idx, t].item()) if "c_guess" in outputs else 0.0
        p_hat_val = float(outputs["probs"][sample_idx, t].item())
        delta_gap_val = theta_val - tilde_mu_val
        thresh_val = 0.5 * (1.0 + c_val) if self.use_3pl_guessing else 0.5

        tier1 = {
            "theta": theta_val,
            "tilde_mu": tilde_mu_val,
            "mu_q": mu_q_val,
            "a_disc": a_val,
            "c_guess": c_val,
            "p_hat": p_hat_val,
            "delta_gap": delta_gap_val,
            "prediction_faithful": bool((p_hat_val >= thresh_val) == (delta_gap_val >= 0.0)),
        }

        # Tier 2: Two-Stage 4-Term LLTM-R Difficulty Source Anatomy + rho_content
        mu_concept_val = float(item_detail["mu_concept"][0].item())
        delta_stem_val = float(item_detail["delta_mu_stem"][0].item())
        delta_sol_val = float(item_detail["delta_mu_sol"][0].item())
        epsilon_val = float(item_detail["epsilon_q"][0].item())
        content_abs = abs(delta_stem_val) + abs(delta_sol_val)
        rho_content = content_abs / (content_abs + abs(epsilon_val) + 1e-8)

        tier2 = {
            "mu_concept": mu_concept_val,
            "delta_mu_stem": delta_stem_val,
            "delta_mu_sol": delta_sol_val,
            "epsilon_q": epsilon_val,
            "rho_content": float(rho_content),
            "training_stage": self.training_stage,
            "tilde_mu_reconstructed": mu_concept_val + delta_stem_val + delta_sol_val + epsilon_val,
        }

        # Tier 3: Fine-Grained Multimodal Attribution
        delta_txt_val = float(item_detail["delta_mu_txt"][0].item())
        delta_vis_val = float(item_detail["delta_mu_vis"][0].item())
        bar_lambda_val = float(item_detail["bar_lambda_q"][0].item())
        beta_txt_q_np = item_detail["beta_txt_q"][0].cpu().numpy()
        beta_txt_s_np = item_detail["beta_txt_s"][0].cpu().numpy()
        A_cross_q_np = item_detail["A_cross_q"][0].cpu().numpy() if item_detail["A_cross_q"] is not None else None

        tier3 = {
            "delta_mu_txt": delta_txt_val,
            "delta_mu_vis": delta_vis_val,
            "bar_lambda_q": bar_lambda_val,
            "visual_scaffold_flag": bool(delta_vis_val < 0.0),
            "visual_distractor_flag": bool(delta_vis_val > 0.0),
            "beta_txt_q": beta_txt_q_np,
            "beta_txt_s": beta_txt_s_np,
            "A_cross_q": A_cross_q_np,
        }

        # Tier 4: Empirical History Tracing
        alpha_weights = outputs["alpha_ret"][sample_idx, t, :t].cpu().numpy()
        top_k = min(top_k_history, len(alpha_weights))
        top_indices = np.argsort(alpha_weights)[::-1][:top_k]

        context_offset = int(
            batch.get(
                "context_start",
                torch.zeros(batch["q_seq"].size(0), dtype=torch.int64),
            )[sample_idx].item()
        )

        history_items = []
        for idx in top_indices:
            past_q = int(q_seq[sample_idx, idx].item())
            past_r = int(batch["r_seq"][sample_idx, idx].item())
            past_mu = float(outputs["mu_q"][sample_idx, idx].item())
            weight = float(alpha_weights[idx])
            b_flag = int(batch["batch_flag"][sample_idx, idx].item()) if "batch_flag" in batch else 0
            t_lag = float(batch["delta_t_lag"][sample_idx, idx].item()) if "delta_t_lag" in batch else 0.0
            history_items.append({
                "local_step": int(idx),
                "global_step": int(idx + context_offset),
                "q_id": past_q,
                "r": past_r,
                "mu_q": past_mu,
                "alpha_weight": weight,
                "batch_flag": b_flag,
                "delta_t_lag": t_lag,
            })

        tier4 = {
            "target_step": t,
            "global_target_step": t + context_offset,
            "top_interactions": history_items,
        }

        return {
            "sample_idx": sample_idx,
            "target_step": t,
            "target_q_id": target_q_id,
            "tier1_psychometrics": tier1,
            "tier2_difficulty": tier2,
            "tier3_multimodal": tier3,
            "tier4_history": tier4,
        }
