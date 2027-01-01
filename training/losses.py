"""Conditional VAE objective and SOH training losses."""

import torch
import torch.nn as nn
import torch.nn.functional as F

from .schedules import beta_schedule


class CVAELoss(nn.Module):
    """Combine reconstruction error and diagonal Gaussian KL divergence."""

    def __init__(
        self,
        recon_type: str = "mse",  # "mse" | "bce_logits"
        use_conditional_prior: bool = True,  # Choose p(z | c) or the standard normal.
        free_nats_per_dim: float = 0.0,  # Charge only the excess KL per dimension.
        reduction: str = "mean",
        beta: float = 1.0,  # Can be overridden in forward().
        detach_prior_input: bool = True,  # The generator handles detachment.
        store_on_outputs: bool = True,
        prefix: str = "cvae",
    ):
        super().__init__()
        assert recon_type in ("mse", "bce_logits")
        assert reduction in ("mean", "sum", "none")
        self.recon_type = recon_type
        self.use_conditional_prior = use_conditional_prior
        self.free_nats_per_dim = float(free_nats_per_dim)
        self.reduction = reduction
        self.default_beta = float(beta)
        self.detach_prior_input = bool(detach_prior_input)
        self.store_on_outputs = bool(store_on_outputs)
        self.prefix = str(prefix)

    @staticmethod
    def _kl_normal_diag_cond(
        mu_q, logvar_q, mu_p, logvar_p, reduction: str = "mean", free_nats_per_dim: float = 0.0
    ):
        """
        KL( N(mu_q, diag(exp(logvar_q))) || N(mu_p, diag(exp(logvar_p))) )
        Subtract the free allowance from each dimension before clipping and summing.
        """
        # [B, L]
        var_ratio = torch.exp(logvar_q - logvar_p)  # σ_q^2 / σ_p^2
        mu_diff = mu_q - mu_p
        kl_dim = (logvar_p - logvar_q) + var_ratio + mu_diff.pow(2) * torch.exp(-logvar_p) - 1.0
        kl_dim = 0.5 * kl_dim  # [B, L]

        if free_nats_per_dim > 0.0:
            kl_dim = (kl_dim - free_nats_per_dim).clamp_min(0.0)

        kl = kl_dim.sum(dim=-1)  # [B]
        if reduction == "none":
            return kl
        return kl.mean() if reduction == "mean" else kl.sum()

    def forward(self, outputs: dict, beta: float = None):
        """Return the total and individual terms. A conditional prior requires mu_p and logvar_p."""
        x_hat = outputs["reconstructed"]
        x = outputs["seq_features"]
        mu_q = outputs["mu"]
        logvar_q = outputs["logvar"]

        if self.recon_type == "mse":
            recon = F.mse_loss(x_hat, x)
        else:  # "bce_logits"
            recon = F.binary_cross_entropy_with_logits(x_hat, x, reduction=self.reduction)

        # Choose the conditional or standard normal prior.
        if self.use_conditional_prior:
            mu_p, logvar_p = outputs["mu_p"], outputs["logvar_p"]
        else:
            mu_p, logvar_p = torch.zeros_like(mu_q), torch.zeros_like(logvar_q)

        kl = self._kl_normal_diag_cond(
            mu_q,
            logvar_q,
            mu_p,
            logvar_p,
            reduction=self.reduction,
            free_nats_per_dim=self.free_nats_per_dim,
        )

        beta_eff = self.default_beta if (beta is None) else float(beta)
        total = recon + beta_eff * kl
        # Always report the ELBO at beta = 1.
        elbo = -(recon + kl)
        cvae_losses = {"recon": recon, "kl": kl, "elbo": elbo, "total": total}

        # Support both flat metric keys and the optional nested losses dictionary.
        if self.store_on_outputs:
            for name, value in cvae_losses.items():
                suffix = "loss" if name == "total" else name
                outputs[f"{self.prefix}_{suffix}"] = value
            if isinstance(outputs.get("losses"), dict):
                for name, value in cvae_losses.items():
                    outputs["losses"][f"{self.prefix}/{name}"] = value
        return total, cvae_losses


def source_losses(outputs, soh_labels, cvae_loss, config):
    """Compute the supervised and reconstruction losses for source pretraining."""
    losses = {}
    losses["soh"] = F.mse_loss(outputs["soh"], soh_labels)
    # A zero KL weight leaves only reconstruction in the CVAE term.
    total_cvae_s, _ = cvae_loss(outputs, beta=0)
    losses["cvae"] = total_cvae_s
    base_src = config.get("stage1_loss_weights", {})
    w_soh_1 = float(base_src.get("w_soh_1", 5.0))
    w_cvae_1 = float(base_src.get("w_cvae_1", 1.0))
    losses["total"] = w_soh_1 * losses["soh"] + w_cvae_1 * losses["cvae"]

    return losses


def adaptation_losses(
    source_outputs,
    target_outputs,
    source_labels,
    epoch,
    source_cvae,
    target_cvae,
    domain_loss,
    config,
):
    """Compute the adaptation objective using only source SOH labels."""
    losses = {}
    y_s = source_labels.detach()
    losses["soh"] = F.mse_loss(source_outputs["soh"], y_s)

    # Use separate KL schedules for the two domains.
    beta_s_max = float(config.get("beta_s_max", 0.6))
    beta_t_max = float(config.get("beta_t_max", 0.1))
    beta_s = beta_schedule(epoch, T_warm=20, beta_max=beta_s_max)
    beta_t = beta_schedule(epoch, T_warm=30, beta_max=beta_t_max)
    total_cvae_s, _ = source_cvae(source_outputs, beta=beta_s)
    total_cvae_t, _ = target_cvae(target_outputs, beta=beta_t)
    losses["cvae_s"] = total_cvae_s
    losses["cvae_t"] = total_cvae_t
    losses["cvae"] = total_cvae_s + total_cvae_t

    # Smooth the domain labels to [0, 0.1] for source and [0.9, 1] for target.
    y_t_soh = target_outputs["soh"]
    domain_cond_pred_s = source_outputs["logits_cond"]
    domain_cond_pred_t = target_outputs["logits_cond"]
    domain_lbl_s = torch.zeros(
        domain_cond_pred_s.size(0), dtype=torch.float, device=y_s.device
    ).uniform_(0.0, 0.1)
    domain_lbl_t = torch.ones(
        domain_cond_pred_t.size(0), dtype=torch.float, device=y_s.device
    ).uniform_(0.9, 1.0)
    adv_cond_s = domain_loss(domain_cond_pred_s, domain_lbl_s)
    adv_cond_t = domain_loss(domain_cond_pred_t, domain_lbl_t)
    adv_cond = 0.5 * (adv_cond_s + adv_cond_t)
    losses["adv_cond_s"] = adv_cond_s
    losses["adv_cond_t"] = adv_cond_t
    losses["adv_cond"] = adv_cond

    ps = torch.sigmoid(domain_cond_pred_s)
    pt = torch.sigmoid(domain_cond_pred_t)
    acc_s = (ps < 0.5).float().mean()
    acc_t = (pt >= 0.5).float().mean()
    losses["adv_cond_acc"] = 0.5 * (acc_s + acc_t)

    # Penalize extreme target predictions and low within-batch variation.
    y_clip = float(config.get("y_clip_abs", 1.02))
    loss_y_range = F.relu(y_t_soh.abs() - y_clip).pow(2).mean()
    std_t = y_t_soh.std(unbiased=False).clamp_min(1e-6)
    # The original trainer used the longer name. Accept the notebook spelling too.
    std_floor = float(config.get("pred_stat_std_floor", config.get("std_floor", 0.4)))
    loss_var_floor = F.relu(std_floor - std_t).pow(2)
    losses["pred_stat"] = loss_y_range + 10.0 * loss_var_floor

    base = config.get("stage2_loss_weights", {})
    # Ramp up adversarial training between epochs 20 and 30.
    ramp = float(min(1.0, max(0.0, (epoch - 20) / 10)))
    w_soh = float(base.get("w_soh", 1.0))
    w_cvae = float(base.get("w_cvae", 0.5))
    w_adv_cond = ramp * float(base.get("w_adv_cond", 0.5))
    w_pred = float(base.get("w_pred_stat", 5.0))

    total = (
        w_soh * losses["soh"]
        + w_cvae * losses["cvae"]
        + w_adv_cond * losses["adv_cond"]
        + w_pred * losses["pred_stat"]
    )
    losses["total"] = total
    weights = {"soh": w_soh, "cvae": w_cvae, "adv_cond": w_adv_cond, "pred_stat": w_pred}

    return losses, weights
