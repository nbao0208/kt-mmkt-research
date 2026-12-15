"""
Loss Functions for Knowledge Tracing and Multimodal Knowledge Tracing.

Implements:
1. MaskedBCELoss: Numerically stable masked Binary Cross-Entropy with Logits (pyKT standard).
2. SolutionDistillationLoss (L_distill): MSE + InfoNCE contrastive distillation from Teacher sg(v_sol)
   to Student hat_v_sol on items with solutions (m_txt_s == 1).
3. CTTDifficultyCalibrationLoss (L_D): BCE loss calibrating estimated difficulty logit mu_q to
   empirical CTT difficulty labels D_q on reliable questions (ctt_valid_mask == True).
4. OrthogonalDisentanglementLoss (L_disen): Penalizes cosine similarity squared between concept
   representation c_C and item-specific variation d_q.
5. DeepIRTResidualRegLoss (L_res_reg): L2 regularization on DeepIRT residual logit ell_res.
6. ACDMMKTLoss: Multi-task objective orchestrating Stage 1 and Stage 2 curriculum optimization.
"""

from typing import Dict, Any, Optional, Tuple, Union
import torch
import torch.nn as nn
import torch.nn.functional as F


class MaskedBCELoss(nn.Module):
    """
    Masked Binary Cross-Entropy Loss with Logits.
    Ensures numerical stability via log-sum-exp formulation and normalizes
    strictly by the number of valid active interactions in the batch.
    """

    def __init__(self):
        super().__init__()

    def forward(
        self,
        logits: torch.Tensor,
        targets: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        """
        Compute masked BCE loss.

        Args:
            logits: Unnormalized model prediction logits [B, L].
            targets: Binary ground-truth student correctness labels [B, L] in {0, 1}.
            mask: Binary validity mask [B, L] (e.g. loss_mask or eval_mask).

        Returns:
            Scalar loss tensor normalized by valid interaction count.
        """
        loss_unreduced = F.binary_cross_entropy_with_logits(
            logits.float(),
            targets.float(),
            reduction="none",
        )
        masked_loss = loss_unreduced * mask.float()
        total_valid = torch.clamp(mask.float().sum(), min=1.0)
        return masked_loss.sum() / total_valid


class SolutionDistillationLoss(nn.Module):
    """
    Multimodal Solution Distillation Loss (Formula 71 in docs/models/ACD-MMKT.md).
    Combines MSE feature reconstruction and InfoNCE contrastive distillation
    from Teacher sg(v_sol) to Student hat_v_sol.
    """

    def __init__(self, tau_temp: float = 0.10):
        super().__init__()
        self.tau_temp = tau_temp

    def forward(
        self,
        hat_v_sol: torch.Tensor,
        v_sol: torch.Tensor,
        m_txt_s: torch.Tensor,
    ) -> torch.Tensor:
        """
        Args:
            hat_v_sol: Student predicted solution representations [N, d].
            v_sol: Teacher ground-truth solution representations [N, d].
            m_txt_s: Solution text presence flag [N, 1] or [N].

        Returns:
            Scalar distillation loss.
        """
        # Ensure float32 for numerical stability in cosine similarity and InfoNCE
        hat_v = hat_v_sol.float()
        # CRITICAL: Stop gradient on Teacher representation to prevent representation collapse
        teacher_v = v_sol.detach().float()

        mask = (m_txt_s.view(-1) > 0.5)
        num_valid = int(mask.sum().item())
        if num_valid == 0:
            return torch.tensor(0.0, device=hat_v.device, requires_grad=True)

        valid_hat = hat_v[mask]          # [M, d]
        valid_teacher = teacher_v[mask]  # [M, d]
        d = valid_hat.size(-1)

        # 1. Normalized Mean Squared Error (divided by dimension d to match BCE scale)
        mse_loss = F.mse_loss(valid_hat, valid_teacher, reduction="mean")

        # 2. InfoNCE Contrastive Distillation Loss
        if num_valid > 1:
            u_norm = F.normalize(valid_hat, p=2, dim=-1, eps=1e-8)       # [M, d]
            v_norm = F.normalize(valid_teacher, p=2, dim=-1, eps=1e-8)   # [M, d]

            # Similarity matrix [M, M]
            sim_matrix = torch.matmul(u_norm, v_norm.t()) / self.tau_temp
            # Targets: diagonal pairs (i, i) are positive pairs
            labels = torch.arange(num_valid, device=hat_v.device)
            infonce_loss = F.cross_entropy(sim_matrix, labels)
        else:
            infonce_loss = torch.tensor(0.0, device=hat_v.device)

        return mse_loss + infonce_loss


class CTTDifficultyCalibrationLoss(nn.Module):
    """
    CTT Difficulty Calibration Loss (Section 4 in docs/models/ACD-MMKT.md).
    Calibrates estimated difficulty logit ell_mu to empirical CTT error rate D_q.
    """

    def __init__(self):
        super().__init__()

    def forward(
        self,
        logit_mu: torch.Tensor,
        d_ctt: torch.Tensor,
        valid_mask: torch.Tensor,
    ) -> torch.Tensor:
        """
        Args:
            logit_mu: Predicted difficulty logits [N] or [B, L].
            d_ctt: Empirical CTT error rates in (0, 1) [N] or [B, L].
            valid_mask: Reliability mask (True if N_train >= 5) [N] or [B, L].

        Returns:
            Scalar calibration loss.
        """
        flat_logits = logit_mu.reshape(-1).float()
        flat_targets = d_ctt.reshape(-1).float()
        flat_mask = valid_mask.reshape(-1).bool()

        if not flat_mask.any():
            return torch.tensor(0.0, device=logit_mu.device, requires_grad=True)

        active_logits = flat_logits[flat_mask]
        active_targets = flat_targets[flat_mask]

        # BCE with logits against soft targets minus empirical entropy H(D_q) (Plan Step 6.2)
        bce = F.binary_cross_entropy_with_logits(
            active_logits, active_targets, reduction="none"
        )
        eps = 1e-7
        target_entropy = -(
            active_targets * torch.log(active_targets.clamp(min=eps))
            + (1.0 - active_targets) * torch.log((1.0 - active_targets).clamp(min=eps))
        )
        # Shifted so that optimal calibration loss is 0.0 when sigmoid(logit_mu) == d_ctt
        return torch.clamp(bce - target_entropy, min=0.0).mean()



class OrthogonalDisentanglementLoss(nn.Module):
    """
    Orthogonal Disentanglement Loss (Section 4 in docs/models/ACD-MMKT.md).
    Regularizes cosine similarity squared between core concept c_C and variation d_q.
    """

    def __init__(self):
        super().__init__()

    def forward(
        self,
        c_C: torch.Tensor,
        d_q: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Args:
            c_C: Concept representations [..., d].
            d_q: Item-specific variation representations [..., d].
            mask: Optional boolean or float validity mask [...] indicating active interactions.

        Returns:
            Scalar orthogonality loss.
        """
        if mask is not None:
            flat_mask = mask.reshape(-1).bool()
            if not flat_mask.any():
                return torch.tensor(0.0, device=c_C.device, requires_grad=True)
            c_flat = c_C.reshape(-1, c_C.size(-1))[flat_mask].float()
            d_flat = d_q.reshape(-1, d_q.size(-1))[flat_mask].float()
        else:
            c_flat = c_C.reshape(-1, c_C.size(-1)).float()
            d_flat = d_q.reshape(-1, d_q.size(-1)).float()

        cos_sim = F.cosine_similarity(c_flat, d_flat, dim=-1, eps=1e-8)
        return torch.mean(cos_sim ** 2)


class DeepIRTResidualRegLoss(nn.Module):
    """
    L2 Regularization on DeepIRT Residual Logit (Section 3.4 in docs/models/ACD-MMKT.md).
    Prevents deep residual branch from overpowering psychometric IRT formulation.
    """

    def __init__(self):
        super().__init__()

    def forward(self, ell_res: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """
        Args:
            ell_res: Residual logits [B, L].
            mask: Validity mask [B, L].

        Returns:
            Scalar L2 regularization loss.
        """
        res_sq = (ell_res.float() ** 2) * mask.float()
        total_valid = torch.clamp(mask.float().sum(), min=1.0)
        return res_sq.sum() / total_valid


class ACDMMKTLoss(nn.Module):
    """
    Multi-Task Objective for ACD-MMKT Curriculum Training.
    Orchestrates Stage 1 (Item-Bank Pre-training) and Stage 2 (Sequential KT Fine-tuning).
    """

    def __init__(
        self,
        beta_distill: float = 0.10,
        beta_ctt: float = 0.20,
        beta_disen: float = 0.05,
        lambda_res: float = 1e-3,
        tau_temp: float = 0.10,
    ):
        super().__init__()
        self.beta_distill = beta_distill
        self.beta_ctt = beta_ctt
        self.beta_disen = beta_disen
        self.lambda_res = lambda_res

        self.bce_loss_fn = MaskedBCELoss()
        self.distill_loss_fn = SolutionDistillationLoss(tau_temp=tau_temp)
        self.ctt_loss_fn = CTTDifficultyCalibrationLoss()
        self.disen_loss_fn = OrthogonalDisentanglementLoss()
        self.res_reg_loss_fn = DeepIRTResidualRegLoss()

    def forward_stage1(
        self,
        item_outputs: Dict[str, torch.Tensor],
        d_ctt: torch.Tensor,
        ctt_valid_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """
        Stage 1 Multi-Task Loss: Pre-train item representations on question bank.
        L_Stage1 = beta_distill * L_distill + beta_ctt * L_D + beta_disen * L_disen.
        """
        hat_v_sol = item_outputs["hat_v_sol"]
        v_sol = item_outputs["v_sol"]
        m_txt_s = item_outputs["m_txt_s"]
        logit_mu = item_outputs["logit_mu"]
        c_C = item_outputs["c_C"]
        d_q = item_outputs["d_q"]
        q_idx = item_outputs.get("item_indices")

        # Distillation loss
        if self.beta_distill > 0.0:
            l_distill = self.distill_loss_fn(hat_v_sol, v_sol, m_txt_s)
        else:
            l_distill = torch.tensor(0.0, device=hat_v_sol.device)

        # CTT difficulty calibration loss
        if self.beta_ctt > 0.0:
            if q_idx is not None:
                cur_d_ctt = d_ctt[q_idx]
                cur_valid = ctt_valid_mask[q_idx]
            else:
                cur_d_ctt = d_ctt
                cur_valid = ctt_valid_mask
            l_ctt = self.ctt_loss_fn(logit_mu, cur_d_ctt, cur_valid)
        else:
            l_ctt = torch.tensor(0.0, device=logit_mu.device)

        # Orthogonal disentanglement loss
        if self.beta_disen > 0.0:
            l_disen = self.disen_loss_fn(c_C, d_q)
        else:
            l_disen = torch.tensor(0.0, device=c_C.device)

        total_loss = (
            self.beta_distill * l_distill
            + self.beta_ctt * l_ctt
            + self.beta_disen * l_disen
        )

        metrics = {
            "loss_stage1_total": total_loss.item(),
            "loss_distill": l_distill.item(),
            "loss_ctt": l_ctt.item(),
            "loss_disen": l_disen.item(),
        }
        return total_loss, metrics

    def forward_stage2(
        self,
        seq_outputs: Dict[str, torch.Tensor],
        targets: torch.Tensor,
        loss_mask: torch.Tensor,
        d_ctt: torch.Tensor,
        ctt_valid_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """
        Stage 2 Multi-Task Loss: End-to-end sequential Knowledge Tracing fine-tuning.
        L_Stage2 = L_BCE + beta_distill * L_distill + beta_ctt * L_D + beta_disen * L_disen + lambda_res * L_res.
        """
        logits = seq_outputs["logits"]
        ell_res = seq_outputs["ell_res"]
        logit_mu = seq_outputs["logit_mu"]
        c_C = seq_outputs["c_C"]
        d_q = seq_outputs["d_q"]

        # Primary Knowledge Tracing BCE loss
        l_bce = self.bce_loss_fn(logits, targets, loss_mask)

        # Distillation loss computed on unique items in batch
        if self.beta_distill > 0.0:
            uniq_hat = seq_outputs["uniq_hat_v_sol"]
            uniq_v = seq_outputs["uniq_v_sol"]
            uniq_m_txt = seq_outputs["uniq_m_txt_s"]
            l_distill = self.distill_loss_fn(uniq_hat, uniq_v, uniq_m_txt)
        else:
            l_distill = torch.tensor(0.0, device=logits.device)

        # CTT difficulty calibration loss
        if self.beta_ctt > 0.0:
            l_ctt = self.ctt_loss_fn(logit_mu, d_ctt, ctt_valid_mask & loss_mask)
        else:
            l_ctt = torch.tensor(0.0, device=logits.device)

        # Orthogonal disentanglement loss (masked by loss_mask to exclude padding tokens)
        if self.beta_disen > 0.0:
            l_disen = self.disen_loss_fn(c_C, d_q, mask=loss_mask)
        else:
            l_disen = torch.tensor(0.0, device=logits.device)

        # Residual branch L2 regularization
        if self.lambda_res > 0.0:
            l_res = self.res_reg_loss_fn(ell_res, loss_mask)
        else:
            l_res = torch.tensor(0.0, device=logits.device)

        total_loss = (
            l_bce
            + self.beta_distill * l_distill
            + self.beta_ctt * l_ctt
            + self.beta_disen * l_disen
            + self.lambda_res * l_res
        )


        metrics = {
            "loss_total": total_loss.item(),
            "loss_bce": l_bce.item(),
            "loss_distill": l_distill.item(),
            "loss_ctt": l_ctt.item(),
            "loss_disen": l_disen.item(),
            "loss_res_reg": l_res.item(),
        }
        return total_loss, metrics


class PrivilegedSolutionDistillationLoss(nn.Module):
    """
    Privileged Solution Distillation Loss for MG-MMKT v2 (Formula in docs/models/MG-MMKTv2.md Section 5.2).
    Combines MSE feature reconstruction and Cosine distance between Student hat_z_s and Teacher sg(z_s_clean).
    Active on valid interactions where a solution exists (m_sol_t == 1).
    """

    def __init__(self, eps: float = 1e-8):
        super().__init__()
        self.eps = eps

    def forward(
        self,
        hat_z_s: torch.Tensor,
        z_s_clean: torch.Tensor,
        m_sol: torch.Tensor,
    ) -> torch.Tensor:
        """
        Args:
            hat_z_s: Student estimated cognitive demand [B, L, d].
            z_s_clean: Teacher clean solution representations [B, L, d].
            m_sol: Binary indicator of solution existence and sequence validity [B, L].

        Returns:
            Scalar distillation loss.
        """
        # Ensure float32 for stable distance computation
        hat_z = hat_z_s.float()
        # CRITICAL: Stop gradient on Teacher representation to isolate autograd flow
        teacher_z = z_s_clean.detach().float()

        mask = m_sol.bool()
        num_valid = mask.sum().float()

        if num_valid.item() == 0:
            return torch.tensor(0.0, device=hat_z.device, requires_grad=True)

        valid_hat = hat_z[mask]          # [M, d]
        valid_teacher = teacher_z[mask]  # [M, d]
        d = valid_hat.size(-1)

        # 1. Normalized Mean Squared Error (divided by dimension d)
        mse = torch.mean((valid_hat - valid_teacher) ** 2) / d

        # 2. Cosine Distance: 1 - cos(hat_z, teacher_z)
        hat_norm = F.normalize(valid_hat, p=2, dim=-1, eps=self.eps)
        teacher_norm = F.normalize(valid_teacher, p=2, dim=-1, eps=self.eps)
        cos_sim = (hat_norm * teacher_norm).sum(dim=-1)
        cos_dist = torch.mean(1.0 - cos_sim)

        return mse + cos_dist


class ModalitySuppressionRegularizationLoss(nn.Module):
    """
    Modality Suppression Regularization Loss for MG-MMKT v2 (Section 5.3).
    Penalizes non-zero gate weights on missing visual modalities (alpha_img_q and beta_img_s).
    """

    def __init__(self):
        super().__init__()

    def forward(
        self,
        alpha_q: torch.Tensor,
        beta_s: torch.Tensor,
        m_img_q: torch.Tensor,
        m_img_s: torch.Tensor,
        seq_mask: torch.Tensor,
    ) -> torch.Tensor:
        """
        Args:
            alpha_q: Question gate weights [B, L, 3] (id, txt, img).
            beta_s: Solution gate weights [B, L, 2] (txt, img).
            m_img_q: Question image presence flags [B, L, 1] or [B, L].
            m_img_s: Solution image presence flags [B, L, 1] or [B, L].
            seq_mask: Interaction sequence validity mask [B, L].

        Returns:
            Scalar gate regularization loss.
        """
        alpha_img = alpha_q[..., 2].float()  # [B, L]
        beta_img = beta_s[..., 1].float()    # [B, L]
        m_q = m_img_q.view_as(alpha_img).float()
        m_s = m_img_s.view_as(beta_img).float()
        valid = seq_mask.float()

        # Penalize squared gate weight when modality is missing (1 - m)
        q_penalty = (1.0 - m_q) * (alpha_img ** 2)
        s_penalty = (1.0 - m_s) * (beta_img ** 2)

        total_penalty = (q_penalty + s_penalty) * valid
        total_valid = torch.clamp(valid.sum(), min=1.0)
        return total_penalty.sum() / total_valid


class MGMMKTv2Loss(nn.Module):
    """
    End-to-End Multi-Task Loss for MG-MMKT v2:
    L_total = L_BCE + lambda_priv * L_priv + lambda_gate * L_gate
    """

    def __init__(
        self,
        lambda_priv: float = 0.10,
        lambda_gate: float = 0.05,
    ):
        super().__init__()
        self.lambda_priv = lambda_priv
        self.lambda_gate = lambda_gate

        self.bce_loss_fn = MaskedBCELoss()
        self.priv_loss_fn = PrivilegedSolutionDistillationLoss()
        self.gate_reg_fn = ModalitySuppressionRegularizationLoss()

    def forward(
        self,
        model_outputs: Dict[str, torch.Tensor],
        targets: torch.Tensor,
        loss_mask: torch.Tensor,
        seq_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """
        Compute total multi-task loss and component metrics.

        Args:
            model_outputs: Dictionary returned by MGMMKTv2.forward().
            targets: Binary ground-truth student correctness labels [B, L].
            loss_mask: pyKT loss mask (step 0 excluded) [B, L].
            seq_mask: Sequence validity mask (all active steps) [B, L].

        Returns:
            Tuple of:
                - total_loss: Scalar multi-task loss.
                - metrics: Dictionary of individual loss components.
        """
        logits = model_outputs["logits"]
        hat_z_s = model_outputs.get("hat_z_s")
        z_s_clean = model_outputs.get("z_s_clean")
        alpha_q = model_outputs["alpha_q"]
        beta_s = model_outputs["beta_s"]
        raw_mod_masks = model_outputs.get("raw_modality_masks")
        dyn_mod_masks = model_outputs.get("modality_masks")

        # 1. Primary Knowledge Tracing BCE loss (evaluated on loss_mask)
        l_bce = self.bce_loss_fn(logits, targets, loss_mask)

        # 2. Privileged Solution Distillation loss (LUPI)
        if self.lambda_priv > 0.0 and hat_z_s is not None and z_s_clean is not None and raw_mod_masks is not None:
            # Solution existence indicator: max(m_txt_s^raw, m_img_s^raw) * seq_mask
            m_sol_raw = torch.max(raw_mod_masks[..., 1], raw_mod_masks[..., 2])
            m_sol_valid = (m_sol_raw > 0.5) & seq_mask.bool()
            l_priv = self.priv_loss_fn(hat_z_s, z_s_clean, m_sol_valid)
        else:
            l_priv = torch.tensor(0.0, device=logits.device)

        # 3. Modality Suppression Regularization loss
        if self.lambda_gate > 0.0 and dyn_mod_masks is not None:
            m_img_q = dyn_mod_masks[..., 0]
            m_img_s = dyn_mod_masks[..., 2]
            l_gate = self.gate_reg_fn(alpha_q, beta_s, m_img_q, m_img_s, seq_mask)
        else:
            l_gate = torch.tensor(0.0, device=logits.device)

        total_loss = l_bce + self.lambda_priv * l_priv + self.lambda_gate * l_gate

        metrics = {
            "loss_total": total_loss.item(),
            "loss_bce": l_bce.item(),
            "loss_priv": l_priv.item(),
            "loss_gate": l_gate.item(),
        }
        return total_loss, metrics


class BayesianWeightedDifficultyLoss(nn.Module):
    """
    Bayesian Sample-Size Weighted Difficulty Calibration Loss (L_D^weighted).
    Implements Section 4.1 in docs/models/ACD-MMKTv2.md:
        omega_q = N_q / (N_q + kappa)
        L_D^weighted = (1 / |Q|) sum_{q in Q} omega_q * (BCE_logits(tilde_mu_q, D_q) - H(D_q))
    Normalized so that the optimal loss is 0.0 when sigmoid(tilde_mu_q) == D_q.
    """

    def __init__(self, kappa: float = 10.0):
        super().__init__()
        self.kappa = kappa

    def forward(
        self,
        logit_mu: torch.Tensor,
        d_err: torch.Tensor,
        n_obs: torch.Tensor,
    ) -> torch.Tensor:
        """
        Compute weighted difficulty calibration loss.

        Args:
            logit_mu: Model predicted difficulty logits [M].
            d_err: Empirical CTT error rates in [0, 1] [M].
            n_obs: Interaction attempt sample sizes N_q >= 0 [M].

        Returns:
            Scalar weighted calibration loss.
        """
        flat_logits = logit_mu.reshape(-1).float()
        flat_targets = d_err.reshape(-1).float()
        flat_n = n_obs.reshape(-1).float()

        if len(flat_logits) == 0:
            return torch.tensor(0.0, device=logit_mu.device, requires_grad=True)

        # Bayesian confidence weight omega_q = N_q / (N_q + kappa)
        omega = flat_n / (flat_n + self.kappa)  # [M] in [0, 1)

        # Numerically stable BCE with logits against soft empirical targets
        bce = F.binary_cross_entropy_with_logits(
            flat_logits, flat_targets, reduction="none"
        )

        # Target entropy H(D_q) with safe clamping
        eps = 1e-7
        p = flat_targets.clamp(min=eps, max=1.0 - eps)
        target_entropy = -(p * torch.log(p) + (1.0 - p) * torch.log(1.0 - p))

        # Shifted so that optimal loss is 0.0 and clamp to non-negative
        shifted_loss = torch.clamp(bce - target_entropy, min=0.0)
        weighted_loss = omega * shifted_loss

        return weighted_loss.mean()


class ACDMMKTv2Loss(nn.Module):
    """
    Multi-Task Loss Objective for ACD-MMKTv2.
    Combines:
    1. Primary pyKT sequential prediction BCE loss (L_BCE) on active interactions (loss_mask).
    2. Bayesian sample-size weighted difficulty calibration loss (L_D^weighted) on unique items.
    L_ACD = L_BCE + beta_D * L_D^weighted.
    """

    def __init__(self, beta_d: float = 0.20, kappa: float = 10.0):
        """
        Initialize ACDMMKTv2Loss.

        Args:
            beta_d: Weight for difficulty calibration loss (default: 0.20).
            kappa: Bayesian sample size smoothing constant (default: 10.0).
        """
        super().__init__()
        self.beta_d = beta_d
        self.bce_loss_fn = MaskedBCELoss()
        self.diff_loss_fn = BayesianWeightedDifficultyLoss(kappa=kappa)

    def forward_stage1(
        self,
        tilde_mu: torch.Tensor,
        d_err: torch.Tensor,
        n_obs: torch.Tensor,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """
        Stage 1 loss: Pure item-bank pre-training on L_D^weighted.
        """
        diff_loss = self.diff_loss_fn(tilde_mu, d_err, n_obs)
        total_loss = self.beta_d * diff_loss

        metrics = {
            "loss_total": total_loss.item(),
            "loss_diff": diff_loss.item(),
        }
        return total_loss, metrics

    def forward(
        self,
        model_outputs: Dict[str, torch.Tensor],
        targets: torch.Tensor,
        loss_mask: torch.Tensor,
        n_q_all: torch.Tensor,
        d_q_all: torch.Tensor,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """
        Stage 2 multi-task loss.

        Args:
            model_outputs: Output dictionary from ACDMMKTv2.forward().
            targets: Binary student response targets [B, L].
            loss_mask: Evaluation / loss mask (step 0 excluded) [B, L].
            n_q_all: Full fold sample size array [7652].
            d_q_all: Full fold empirical error rate array [7652].

        Returns:
            Tuple of (total_loss, metrics_dict).
        """
        logits = model_outputs["logits"]

        # 1. Primary Knowledge Tracing BCE loss
        l_bce = self.bce_loss_fn(logits, targets, loss_mask)

        # 2. Bayesian weighted difficulty calibration loss on unique active questions
        active_q = model_outputs.get("active_unique_q")
        active_tilde_mu = model_outputs.get("active_unique_tilde_mu")

        if active_q is not None and len(active_q) > 0 and active_tilde_mu is not None and self.beta_d > 0.0:
            target_n = n_q_all[active_q]
            target_d = d_q_all[active_q]
            l_diff = self.diff_loss_fn(active_tilde_mu, target_d, target_n)
        else:
            l_diff = torch.tensor(0.0, device=logits.device)

        total_loss = l_bce + self.beta_d * l_diff

        metrics = {
            "loss_total": total_loss.item(),
            "loss_bce": l_bce.item(),
            "loss_diff": l_diff.item(),
        }
        return total_loss, metrics


class ACDMMKTv3Loss(nn.Module):
    """
    Multi-Task Loss Objective for ACD-MMKTv3.
    Combines:
    1. Primary pyKT sequential prediction BCE loss (L_BCE) on active interactions (loss_mask).
    2. Difficulty calibration loss (L_D) supporting unique_kelley (default), unique_uniform,
       interaction_weighted (Bottleneck 1 Repair), and irt_target_mse.
    3. Difficulty deviation shrinkage penalty (L2 Ridge default, or L1 Lasso).
    4. Optional soft cosine orthogonality penalty (lambda_orth > 0 for C8).
    """

    def __init__(
        self,
        beta_d: float = 0.20,
        lambda_sparse: float = 0.01,
        kappa: float = 10.0,
        diff_weight_mode: str = "unique_kelley",
        sparse_norm: str = "l2",
        lambda_orth: float = 0.0,
    ):
        super().__init__()
        self.beta_d = beta_d
        self.lambda_sparse = lambda_sparse
        self.kappa = kappa
        self.diff_weight_mode = str(diff_weight_mode).lower()
        self.sparse_norm = str(sparse_norm).lower()
        self.lambda_orth = float(lambda_orth)
        self.bce_loss_fn = MaskedBCELoss()
        self.diff_loss_fn = BayesianWeightedDifficultyLoss(kappa=kappa)

    def forward(
        self,
        model_outputs: Dict[str, torch.Tensor],
        targets: torch.Tensor,
        loss_mask: torch.Tensor,
        n_q_all: torch.Tensor,
        d_q_all: torch.Tensor,
        unanchored_concept: bool = False,
        q_seq: Optional[torch.Tensor] = None,
        b_q_irt: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """Compute total ACD-MMKTv3 loss and metrics."""
        logits = model_outputs["logits"]

        # 1. Primary Knowledge Tracing BCE loss
        l_bce = self.bce_loss_fn(logits, targets, loss_mask)

        # 2. Extract unique active questions and clean item properties
        clean_props = model_outputs.get("clean_item_props")
        unique_q = model_outputs.get("unique_q")

        l_diff = torch.tensor(0.0, device=logits.device)
        l_sparse = torch.tensor(0.0, device=logits.device)
        l_orth = torch.tensor(0.0, device=logits.device)

        if self.beta_d > 0.0 and self.diff_weight_mode == "interaction_weighted" and q_seq is not None:
            # Bottleneck 1 Repair: average weighted difficulty loss across active interactions
            # so gradient ratio L_D / L_BCE scales proportionally to omega_q = N_q / (N_q + kappa).
            tmu_seq = model_outputs["tilde_mu"].float()
            lm = loss_mask.bool()
            if lm.any() and tmu_seq.requires_grad:
                q_act = q_seq[lm].long()
                n_act = n_q_all.to(q_act.device)[q_act].to(logits.device).float()
                d_act = d_q_all.to(q_act.device)[q_act].to(logits.device).float()
                omega_act = n_act / (n_act + self.kappa)
                bce_i = F.binary_cross_entropy_with_logits(tmu_seq[lm], d_act, reduction="none")
                p = d_act.clamp(min=1e-7, max=1.0 - 1e-7)
                ent = -(p * torch.log(p) + (1.0 - p) * torch.log(1.0 - p))
                l_diff = (omega_act * torch.clamp(bce_i - ent, min=0.0)).mean()
        elif clean_props is not None and unique_q is not None and len(unique_q) > 0:
            clean_tilde_mu = clean_props["tilde_mu"]
            if self.beta_d > 0.0 and (not torch.is_grad_enabled() or clean_tilde_mu.requires_grad):
                n_dev = n_q_all.to(unique_q.device)
                d_dev = d_q_all.to(unique_q.device)
                target_n = n_dev[unique_q].to(logits.device)
                target_d = d_dev[unique_q].to(logits.device)

                if self.diff_weight_mode == "unique_uniform":
                    bce_u = F.binary_cross_entropy_with_logits(clean_tilde_mu.float(), target_d.float(), reduction="none")
                    p = target_d.float().clamp(min=1e-7, max=1.0 - 1e-7)
                    ent = -(p * torch.log(p) + (1.0 - p) * torch.log(1.0 - p))
                    l_diff = torch.clamp(bce_u - ent, min=0.0).mean()
                elif self.diff_weight_mode == "irt_target_mse" and b_q_irt is not None:
                    b_dev = b_q_irt.to(unique_q.device)[unique_q].to(logits.device).float()
                    omega = target_n.float() / (target_n.float() + self.kappa)
                    l_diff = (omega * (clean_tilde_mu.float() - b_dev).pow(2)).mean()
                else:
                    l_diff = self.diff_loss_fn(clean_tilde_mu, target_d, target_n)

        if clean_props is not None and unique_q is not None and len(unique_q) > 0:
            clean_delta_stem = clean_props["delta_mu_stem"]
            clean_delta_sol = clean_props["delta_mu_sol"]

            if self.lambda_sparse > 0.0 and not unanchored_concept:
                sparse_terms = []
                for term in (clean_delta_stem, clean_delta_sol):
                    if term is not None and (term.requires_grad or (term != 0).any()):
                        sparse_terms.append(term.abs() if self.sparse_norm == "l1" else term.pow(2))
                if len(sparse_terms) > 0:
                    l_sparse = sum(sparse_terms).mean()

            if self.lambda_orth > 0.0 and "tilde_d" in clean_props and "c_C" in clean_props:
                td = clean_props["tilde_d"].float()
                cc = clean_props["c_C"].float()
                if td.requires_grad:
                    l_orth = F.cosine_similarity(td, cc, dim=-1, eps=1e-8).pow(2).mean()

        total_loss = l_bce + self.beta_d * l_diff + self.lambda_sparse * l_sparse + self.lambda_orth * l_orth

        metrics = {
            "loss_total": total_loss.item(),
            "loss_bce": l_bce.item(),
            "loss_diff": l_diff.item(),
            "loss_sparse": l_sparse.item(),
            "loss_orth": l_orth.item(),
        }
        return total_loss, metrics


class ACDMMKTv3_1Loss(nn.Module):
    """
    Multi-Task Objective for ACD-MMKTv3.1 (Section 5 of docs/models/ACD-MMKTv3.1.md):
        L = L_BCE + beta_D * L_D^(IRT-IW) + lambda_sparse * L_sparse + lambda_epsilon * L_eps
    (L2 network parameter regularization lambda_reg * ||Theta||_2^2 is applied via AdamW weight decay.)

    Key upgrades over v3.0:
    1. L_D^(IRT-IW) averages Kelley-weighted squared error against leak-free offline 2PL-IRT
       difficulty b_q^(IRT) directly across active interactions (loss_mask), sharing the exact
       denominator with L_BCE so gradient contribution scales monotonically with N_q * omega_q.
    2. Explicit L2 shrinkage L_eps on LLTM-R item residuals epsilon_q over seen training items.
    """

    def __init__(
        self,
        beta_d: float = 0.20,
        lambda_sparse: float = 0.01,
        lambda_epsilon: float = 0.01,
        kappa: float = 10.0,
    ):
        """
        Initialize ACDMMKTv3_1Loss.

        Args:
            beta_d: Coefficient for 2PL-IRT interaction-weighted difficulty loss (default: 0.20).
            lambda_sparse: Coefficient for L2 shrinkage on Delta_mu_stem and Delta_mu_sol (default: 0.01).
            lambda_epsilon: Coefficient for L2 shrinkage on LLTM-R item residuals epsilon_q (default: 0.01).
            kappa: Kelley shrinkage smoothing constant (default: 10.0).
        """
        super().__init__()
        self.beta_d = float(beta_d)
        self.lambda_sparse = float(lambda_sparse)
        self.lambda_epsilon = float(lambda_epsilon)
        self.kappa = float(kappa)
        self.bce_loss_fn = MaskedBCELoss()

    def forward(
        self,
        model_outputs: Dict[str, Any],
        targets: torch.Tensor,
        loss_mask: torch.Tensor,
        n_q_all: torch.Tensor,
        b_q_irt: Optional[torch.Tensor],
        q_seq: torch.Tensor,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """
        Compute total ACD-MMKTv3.1 loss and individual loss metrics.

        Args:
            model_outputs: Output dictionary from ACDMMKTv3_1.forward().
            targets: Binary correctness targets [B, L].
            loss_mask: Active interaction validity mask [B, L].
            n_q_all: Fold-specific training attempt counts N_q [num_questions].
            b_q_irt: Leak-free offline 2PL-IRT item difficulties b_q^(IRT) [num_questions].
            q_seq: Question ID sequence [B, L].

        Returns:
            Tuple of (total_loss, metrics_dict).
        """
        logits = model_outputs["logits"]
        device = logits.device

        # 1. Primary Knowledge Tracing BCE Loss
        l_bce = self.bce_loss_fn(logits, targets, loss_mask)

        # 2. Interaction-Weighted 2PL-IRT Difficulty Supervision L_D^(IRT-IW)
        l_diff = torch.tensor(0.0, device=device)
        if self.beta_d > 0.0:
            if b_q_irt is None:
                raise ValueError("ACDMMKTv3_1Loss requires b_q_irt when beta_d > 0.0.")
            tmu_seq = model_outputs.get("clean_tilde_mu", model_outputs["tilde_mu"]).float()
            lm = loss_mask.bool()
            if lm.any() and (not torch.is_grad_enabled() or tmu_seq.requires_grad):
                q_act = q_seq[lm].long()
                n_act = n_q_all.to(q_act.device)[q_act].to(device).float()
                b_act = b_q_irt.to(q_act.device)[q_act].to(device).float()
                omega_act = n_act / (n_act + self.kappa)
                l_diff = (omega_act * (tmu_seq[lm] - b_act).pow(2)).mean()

        # 3. Multimodal Deviation Shrinkage (L_sparse) & LLTM-R Residual Shrinkage (L_eps)
        l_sparse = torch.tensor(0.0, device=device)
        l_eps = torch.tensor(0.0, device=device)
        clean_props = model_outputs.get("clean_item_props")
        unique_q = model_outputs.get("unique_q")

        if clean_props is not None and unique_q is not None and len(unique_q) > 0:
            if self.lambda_sparse > 0.0:
                sparse_terms = []
                for key in ("delta_mu_stem", "delta_mu_sol"):
                    term = clean_props.get(key)
                    if term is not None and (not torch.is_grad_enabled() or term.requires_grad or (term != 0).any()):
                        sparse_terms.append(term.float().pow(2))
                if len(sparse_terms) > 0:
                    l_sparse = sum(sparse_terms).mean()

            if self.lambda_epsilon > 0.0 and "epsilon_q" in clean_props:
                eps_vals = clean_props["epsilon_q"].float()
                seen_u = n_q_all.to(unique_q.device)[unique_q] > 0
                if seen_u.any() and (not torch.is_grad_enabled() or eps_vals.requires_grad):
                    l_eps = eps_vals[seen_u.to(eps_vals.device)].pow(2).mean()

        total_loss = (
            l_bce
            + self.beta_d * l_diff
            + self.lambda_sparse * l_sparse
            + self.lambda_epsilon * l_eps
        )

        metrics = {
            "loss_total": float(total_loss.item()),
            "loss_bce": float(l_bce.item()),
            "loss_diff": float(l_diff.item()),
            "loss_sparse": float(l_sparse.item()),
            "loss_eps": float(l_eps.item()),
        }
        return total_loss, metrics


class ACDMMKTv3_2Loss(nn.Module):
    """
    Two-Stage Content-Preserving Multi-Task Objective for ACD-MMKTv3.2
    (Section 5 of docs/models/ACD-MMKTv3.2.md):
        L^(s) = L_BCE + beta_D^(s) * L_D^(CTT-IW) + lambda_sparse * (Delta_stem^2 + Delta_sol^2)
                + I(s == 2) * lambda_epsilon * (1/|Q_train|) * sum_{q in Q_train} epsilon_q^2

    Key properties:
    1. Zero dependency on offline 2PL-IRT difficulty labels b_q^(IRT).
    2. L_D^(CTT-IW) supervises tilde_mu directly against empirical Bayes smoothed CTT error rate D_q
       with Kelley confidence weight omega_q = N_q / (N_q + kappa), normalized over active interactions
       in loss_mask so it shares the exact denominator with L_BCE.
    3. Stage 1 (s=1): beta_D^(1) > 0, epsilon_q == 0, content heads learn full multimodal variance.
    4. Stage 2 (s=2): beta_D^(2) = 0, content difficulty heads are frozen & detached, and L_eps shrinks
       per-item residuals epsilon_q over all Q_train items while L_BCE calibrates dynamic 2PL-IRT.
    """

    def __init__(
        self,
        beta_d_stage1: float = 0.10,
        lambda_sparse: float = 0.005,
        lambda_epsilon: float = 0.05,
        kappa: float = 10.0,
        single_stage_joint: bool = False,
        lambda_c: float = 0.0,
    ):
        """
        Initialize ACDMMKTv3_2Loss.

        Args:
            beta_d_stage1: Stage-1 weight for CTT interaction-weighted difficulty loss L_D^(CTT-IW) (default: 0.10).
            lambda_sparse: Stage-1 weight for L2 shrinkage on Delta_mu_stem and Delta_mu_sol (default: 0.005).
            lambda_epsilon: Stage-2 weight for L2 shrinkage on LLTM-R residuals epsilon_q over Q_train (default: 0.05).
            kappa: Kelley confidence smoothing constant (default: 10.0).
            single_stage_joint: When True, activates CTT difficulty, content sparsity, and epsilon_q shrinkage
                simultaneously in a single training stage for Suite-2 ablation (default: False).
            lambda_c: Weight for L2 shrinkage on 3PL guessing parameter c_q^2 over active MCQ items (default: 0.0).
        """
        super().__init__()
        self.beta_d_stage1 = float(beta_d_stage1)
        self.lambda_sparse = float(lambda_sparse)
        self.lambda_epsilon = float(lambda_epsilon)
        self.kappa = float(kappa)
        self.single_stage_joint = bool(single_stage_joint)
        self.lambda_c = float(lambda_c)
        self.bce_loss_fn = MaskedBCELoss()

    def forward(
        self,
        model_outputs: Dict[str, Any],
        targets: torch.Tensor,
        loss_mask: torch.Tensor,
        n_q_all: torch.Tensor,
        d_q_all: Optional[torch.Tensor],
        q_seq: torch.Tensor,
        stage: Optional[int] = None,
        beta_d_override: Optional[float] = None,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """
        Compute total ACD-MMKTv3.2 loss and individual loss components.

        Args:
            model_outputs: Output dictionary from ACDMMKTv3_2.forward().
            targets: Binary correctness targets [B, L].
            loss_mask: Active interaction validity mask [B, L].
            n_q_all: Fold-specific training attempt counts N_q [num_questions].
            d_q_all: Fold-specific empirical Bayes smoothed CTT error rates D_q in (0, 1) [num_questions].
            q_seq: Question ID sequence [B, L].
            stage: Optional stage override (1 or 2). Defaults to model_outputs["training_stage"].
            beta_d_override: Optional dynamic Stage-1 beta_d schedule value overriding self.beta_d_stage1.

        Returns:
            Tuple of (total_loss, metrics_dict).
        """
        logits = model_outputs["logits"]
        device = logits.device
        cur_stage = int(stage if stage is not None else model_outputs.get("training_stage", 1))
        if cur_stage not in (1, 2):
            raise ValueError(f"Unsupported stage '{cur_stage}' in ACDMMKTv3_2Loss. Expected 1 or 2.")

        # 1. Primary Knowledge Tracing BCE Loss (numerically stable log-space exact 3PL when c_guess > 0)
        c_guess_seq = model_outputs.get("c_guess")
        has_3pl_guessing = bool((c_guess_seq > 0).any().item()) if c_guess_seq is not None else False
        if has_3pl_guessing:
            lm_bce = loss_mask.bool()
            if lm_bce.any():
                ell = logits[lm_bce].float()
                y_act = targets[lm_bce].float()
                c_act = c_guess_seq[lm_bce].float().clamp(min=0.0, max=0.9999)
                log_1_minus_c = torch.log1p(-c_act)
                log_sig = -F.softplus(-ell)
                log_1_minus_sig = -F.softplus(ell)
                log_p = torch.where(
                    c_act > 0.0,
                    torch.logaddexp(torch.log(c_act.clamp(min=1e-12)), log_1_minus_c + log_sig),
                    log_sig,
                )
                log_1_minus_p = log_1_minus_c + log_1_minus_sig
                l_bce = -(y_act * log_p + (1.0 - y_act) * log_1_minus_p).mean()
            else:
                l_bce = torch.tensor(0.0, device=device, requires_grad=logits.requires_grad)
        else:
            l_bce = self.bce_loss_fn(logits, targets, loss_mask)

        # 2. Stage-1 Interaction-Weighted CTT Difficulty Supervision L_D^(CTT-IW)
        l_diff = torch.tensor(0.0, device=device)
        base_beta_d = self.beta_d_stage1 if beta_d_override is None else float(beta_d_override)
        beta_d_eff = base_beta_d if (cur_stage == 1 or self.single_stage_joint) else 0.0
        if beta_d_eff > 0.0:
            if d_q_all is None:
                raise ValueError("ACDMMKTv3_2Loss requires d_q_all when stage == 1 and beta_d_stage1 > 0.0.")
            tmu_seq = model_outputs.get("clean_tilde_mu", model_outputs["tilde_mu"]).float()
            lm = loss_mask.bool()
            if lm.any() and (not torch.is_grad_enabled() or tmu_seq.requires_grad):
                q_act = q_seq[lm].long()
                n_act = n_q_all.to(q_act.device)[q_act].to(device).float()
                d_act = d_q_all.to(q_act.device)[q_act].to(device).float()
                omega_act = n_act / (n_act + self.kappa)
                bce_i = F.binary_cross_entropy_with_logits(tmu_seq[lm], d_act, reduction="none")
                p = d_act.clamp(min=1e-7, max=1.0 - 1e-7)
                ent = -(p * torch.log(p) + (1.0 - p) * torch.log(1.0 - p))
                l_diff = (omega_act * torch.clamp(bce_i - ent, min=0.0)).mean()

        # 3. Multimodal Content Deviation Shrinkage (active in Stage 1; logged only in Stage 2)
        l_sparse = torch.tensor(0.0, device=device)
        clean_props = model_outputs.get("clean_item_props")
        unique_q = model_outputs.get("unique_q")
        if clean_props is not None and unique_q is not None and len(unique_q) > 0:
            sparse_terms = []
            for key in ("delta_mu_stem", "delta_mu_sol"):
                term = clean_props.get(key)
                if term is not None and (not torch.is_grad_enabled() or term.requires_grad or (term != 0).any()):
                    sparse_terms.append(term.float().pow(2))
            if len(sparse_terms) > 0:
                l_sparse = sum(sparse_terms).mean()

        lambda_sparse_eff = self.lambda_sparse if ((cur_stage == 1 or self.single_stage_joint) and l_sparse.requires_grad) else 0.0

        # 4. Stage-2 Full-Q_train Residual Shrinkage L_eps = (1/|Q_train|) sum_{q in Q_train} eps_q^2
        l_eps = torch.tensor(0.0, device=device)
        lambda_eps_eff = self.lambda_epsilon if (cur_stage == 2 or self.single_stage_joint) else 0.0
        if lambda_eps_eff > 0.0:
            all_seen_eps = model_outputs.get("all_seen_epsilon_q")
            if all_seen_eps is not None and all_seen_eps.numel() > 0:
                if not torch.is_grad_enabled() or all_seen_eps.requires_grad:
                    l_eps = all_seen_eps.float().pow(2).mean()
            elif clean_props is not None and unique_q is not None and len(unique_q) > 0 and "epsilon_q" in clean_props:
                eps_vals = clean_props["epsilon_q"].float()
                seen_u = n_q_all.to(unique_q.device)[unique_q] > 0
                if seen_u.any() and (not torch.is_grad_enabled() or eps_vals.requires_grad):
                    l_eps = eps_vals[seen_u.to(eps_vals.device)].pow(2).mean()

        # 5. Optional 3PL Guessing Regularization L_guess = lambda_c * mean(c_q^2) on active MCQ items
        l_guess = torch.tensor(0.0, device=device)
        if self.lambda_c > 0.0:
            if clean_props is not None and "c_guess" in clean_props:
                c_vals = clean_props["c_guess"].float()
                is_mcq_u = clean_props.get("is_mcq")
                if is_mcq_u is not None:
                    mcq_mask = is_mcq_u > 0.5
                    c_vals = c_vals[mcq_mask] if mcq_mask.any() else c_vals[:0]
                if c_vals.numel() > 0 and (not torch.is_grad_enabled() or c_vals.requires_grad):
                    l_guess = c_vals.pow(2).mean()
            elif c_guess_seq is not None:
                c_act = c_guess_seq[loss_mask.bool()].float()
                pos_c = c_act[c_act > 0.0]
                if pos_c.numel() > 0:
                    l_guess = pos_c.pow(2).mean()

        total_loss = (
            l_bce
            + beta_d_eff * l_diff
            + lambda_sparse_eff * l_sparse
            + lambda_eps_eff * l_eps
            + self.lambda_c * l_guess
        )

        metrics = {
            "loss_total": float(total_loss.item()),
            "loss_bce": float(l_bce.item()),
            "loss_diff": float(l_diff.item()),
            "loss_sparse": float(l_sparse.item()),
            "loss_eps": float(l_eps.item()),
        }
        if has_3pl_guessing or self.lambda_c > 0.0:
            metrics["loss_guess"] = float(l_guess.item())
        return total_loss, metrics


