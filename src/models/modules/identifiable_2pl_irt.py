r"""
Subsystem 4.1: Identifiable Multi-Trait Hadamard Psychometric Interaction & Monotonic 2PL-IRT Readout.
Implements the exact mathematical specification for ACD-MMKTv3 (Section 3, Subsystem 4),
plus backward-compatible architectural ablations for C11 and C12 validation:
- ability_interaction_mode: "hadamard" (default), "concat_mlp", "dot_product".
- discrimination_mode: "content_2pl" (default), "rasch_1pl", "rasch_1pl_scalar",
  "id_2pl", "content_2pl_no_floor".
"""

from typing import Optional, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F


class Identifiable2PLIRT(nn.Module):
    """
    Subsystem 4.1 of ACD-MMKTv3: Identifiable Monotonic 2PL-IRT Readout Layer.
    """

    def __init__(
        self,
        d_model: int = 128,
        delta_a: float = 0.1,
        use_deep_irt: bool = True,
        use_solution: bool = True,
        use_multimodal: bool = True,
        initial_bias_a: float = 0.5413,
        ability_interaction_mode: str = "hadamard",
        discrimination_mode: str = "content_2pl",
        num_questions: int = 0,
        use_3pl_guessing: bool = False,
        max_guess: float = 0.25,
        initial_bias_c: float = -1.5,
    ):
        super().__init__()
        self.d_model = d_model
        self.delta_a = delta_a
        self.use_deep_irt = use_deep_irt
        self.use_solution = use_solution
        self.use_multimodal = use_multimodal
        self.ability_interaction_mode = str(ability_interaction_mode).lower()
        self.discrimination_mode = str(discrimination_mode).lower()
        self.use_3pl_guessing = bool(use_3pl_guessing)
        self.max_guess = float(max_guess)
        self.last_c_guess: Optional[torch.Tensor] = None

        if self.use_deep_irt:
            k_in_dim = d_model if not self.use_multimodal else (2 * d_model)

            # 1. Ability Interaction Branch (C11)
            if self.ability_interaction_mode == "concat_mlp":
                self.W_h = None
                self.W_k = None
                self.b_z = None
                self.fc_theta = None
                self.ability_mlp = nn.Sequential(
                    nn.Linear(d_model + k_in_dim, d_model),
                    nn.GELU(),
                    nn.Linear(d_model, 1),
                )
            else:
                # "hadamard" (default) or "dot_product"
                self.W_h = nn.Linear(d_model, d_model, bias=False)
                self.W_k = nn.Linear(k_in_dim, d_model, bias=False)
                self.b_z = nn.Parameter(torch.zeros(d_model))
                self.fc_theta = nn.Linear(d_model, 1, bias=True)
                nn.init.normal_(self.fc_theta.weight, std=0.02)
                nn.init.constant_(self.fc_theta.bias, 0.0)
                self.ability_mlp = None

            # 2. Item Discrimination Branch (C11)
            if not self.use_multimodal:
                disc_in_dim = d_model
            elif self.use_solution:
                disc_in_dim = 3 * d_model
            else:
                disc_in_dim = 2 * d_model

            if self.discrimination_mode in ("content_2pl", "content_2pl_no_floor"):
                self.fc_a = nn.Linear(disc_in_dim, 1, bias=True)
                nn.init.normal_(self.fc_a.weight, std=0.02)
                nn.init.constant_(self.fc_a.bias, initial_bias_a)
                self.a_scalar = None
                self.a_id_emb = None
            elif self.discrimination_mode == "rasch_1pl_scalar":
                self.fc_a = None
                self.a_scalar = nn.Parameter(torch.tensor([initial_bias_a]))
                self.a_id_emb = None
            elif self.discrimination_mode == "id_2pl" and num_questions > 0:
                self.fc_a = None
                self.a_scalar = None
                self.a_id_emb = nn.Embedding(num_questions, 1)
                nn.init.constant_(self.a_id_emb.weight, initial_bias_a)
            else:
                # "rasch_1pl": fixed a == 1.0
                self.fc_a = None
                self.a_scalar = None
                self.a_id_emb = None

            # 3. Optional Format-Conditioned Bounded 3PL Guessing Branch (strictly independent of tilde_mu & h_t)
            if self.use_3pl_guessing:
                self.fc_c = nn.Linear(disc_in_dim, 1, bias=True)
                nn.init.normal_(self.fc_c.weight, std=0.02)
                nn.init.constant_(self.fc_c.bias, initial_bias_c)
            else:
                self.fc_c = None
        else:
            self.mlp_blackbox = nn.Sequential(
                nn.Linear(2 * d_model, d_model),
                nn.GELU(),
                nn.Linear(d_model, 1),
            )
            self.fc_c = None

    def compute_guessing(
        self,
        c_C_t: torch.Tensor,
        v_stem_t: torch.Tensor,
        v_sol_t: torch.Tensor,
        is_mcq: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Compute bounded format-conditioned 3PL guessing parameter c_{q_t} in [0, max_guess].
        Strictly independent of student state h_t and item difficulty tilde_mu_{q,t}.
        """
        if not (self.use_deep_irt and self.use_3pl_guessing and self.fc_c is not None):
            return torch.zeros(c_C_t.shape[:-1], device=c_C_t.device, dtype=torch.float32)

        if not self.use_multimodal:
            disc_in = c_C_t
        elif self.use_solution:
            disc_in = torch.cat([c_C_t, v_stem_t, v_sol_t], dim=-1)
        else:
            disc_in = torch.cat([c_C_t, v_stem_t], dim=-1)

        raw_c = self.fc_c(disc_in).squeeze(-1).float()
        c_q = self.max_guess * torch.sigmoid(raw_c)
        if is_mcq is not None:
            c_q = c_q * is_mcq.to(device=c_q.device, dtype=torch.float32).view_as(c_q)
        return c_q

    def forward(
        self,
        h_t: torch.Tensor,
        c_C_t: torch.Tensor,
        d_q_t: torch.Tensor,
        v_stem_t: torch.Tensor,
        v_sol_t: torch.Tensor,
        tilde_mu_t: torch.Tensor,
        tilde_x_t: Optional[torch.Tensor] = None,
        q_ids_seq: Optional[torch.Tensor] = None,
        is_mcq: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Forward pass for 2PL-IRT (or format-conditioned bounded 3PL-IRT) prediction."""
        tilde_mu_flat = tilde_mu_t.squeeze(-1).float()

        if self.use_deep_irt:
            k_target = c_C_t if not self.use_multimodal else torch.cat([c_C_t, d_q_t], dim=-1)

            if self.ability_interaction_mode == "concat_mlp":
                theta = self.ability_mlp(torch.cat([h_t, k_target], dim=-1)).squeeze(-1).float()
            elif self.ability_interaction_mode == "dot_product":
                proj_h = self.W_h(h_t)
                proj_k = self.W_k(k_target)
                theta = ((proj_h * proj_k).sum(dim=-1) / (self.d_model ** 0.5)).float()
            else:
                proj_h = self.W_h(h_t)
                proj_k = self.W_k(k_target)
                z_int = torch.tanh(proj_h * proj_k + self.b_z)
                theta = self.fc_theta(z_int).squeeze(-1).float()

            # Item Discrimination a_{q_t}
            if self.discrimination_mode == "rasch_1pl":
                a_disc = torch.ones_like(tilde_mu_flat)
            elif self.discrimination_mode == "rasch_1pl_scalar" and self.a_scalar is not None:
                a_disc = (F.softplus(self.a_scalar) + self.delta_a).expand_as(tilde_mu_flat).float()
            elif self.discrimination_mode == "id_2pl" and self.a_id_emb is not None and q_ids_seq is not None:
                raw_a = self.a_id_emb(q_ids_seq.long()).squeeze(-1).float()
                a_disc = F.softplus(raw_a) + self.delta_a
            else:
                if not self.use_multimodal:
                    disc_in = c_C_t
                elif self.use_solution:
                    disc_in = torch.cat([c_C_t, v_stem_t, v_sol_t], dim=-1)
                else:
                    disc_in = torch.cat([c_C_t, v_stem_t], dim=-1)
                raw_a = self.fc_a(disc_in).squeeze(-1).float()
                floor = 1e-4 if self.discrimination_mode == "content_2pl_no_floor" else self.delta_a
                a_disc = F.softplus(raw_a) + floor

            logits = a_disc * (theta - tilde_mu_flat)
            sig = torch.sigmoid(logits)
            if self.use_3pl_guessing and self.fc_c is not None:
                c_q = self.compute_guessing(c_C_t, v_stem_t, v_sol_t, is_mcq=is_mcq)
                probs = c_q + (1.0 - c_q) * sig
                self.last_c_guess = c_q
            else:
                probs = sig
                self.last_c_guess = None
            return logits, probs, theta, a_disc
        else:
            if tilde_x_t is None:
                tilde_x_t = c_C_t
            bb_in = torch.cat([h_t, tilde_x_t], dim=-1)
            logits = self.mlp_blackbox(bb_in).squeeze(-1).float()
            probs = torch.sigmoid(logits)
            self.last_c_guess = None
            return logits, probs, logits, torch.ones_like(logits)
