"""Cross-domain battery SOH estimation. Module names preserve checkpoint keys."""

import torch
import torch.nn as nn

from .adaptation import CondDomainDiscriminator, ResidualMapper
from .backbone import LightweightBackbone
from .generator import ConditionalGenerator
from .estimation import SOHEstimator


class HybridConditionalSOHModel(nn.Module):
    """Combine temporal features, a conditional VAE, SOH regression and domain classifiers."""

    def __init__(self, config):
        super().__init__()
        self.config = dict(config)
        self.config["bypass_dafa_in_eval"] = False
        t_scale_init = config.get("tgt_scale_init", 1.3)
        t_bias_init = config.get("tgt_bias_init", -0.6)
        # Backbone
        self.backbone = LightweightBackbone(
            input_channels=config["input_channels"],
            d_model=config["d_model"],
            n_layers=config["n_backbone_layers"],
            dropout=config["dropout"],
        )

        self.generator = ConditionalGenerator(
            d_model=config["d_model"],
            cond_input=config["cond_input"],
            latent_dim=config["latent_dim"],
            condition_dim=config["condition_dim"],
            hidden_dim=config["d_model"],
            n_heads=8,
            enc_layers=2,
        )
        self.z_head_norm = nn.LayerNorm(config["latent_dim"])
        self.soh_predictor = SOHEstimator(
            out_dim=config.get("out_dim", 1),
            latent_dim=config["latent_dim"],
            condition_dim=config["condition_dim"],
            hidden_dim=config["d_model"],
            tgt_scale_init=t_scale_init,
            tgt_bias_init=t_bias_init,
        )
        self.domain_mapper = ResidualMapper(config["latent_dim"])
        self.use_domain_adaptation = config.get("use_domain_adaptation", True)
        self.domain_disc = CondDomainDiscriminator(
            z_dim=self.config["latent_dim"], phi_y_dim=2, c_dim=0, hidden_dim=32, dropout=0.2
        )
        self.cond_domain_disc = CondDomainDiscriminator(
            z_dim=self.config["latent_dim"],
            phi_y_dim=2,
            c_dim=self.config["condition_dim"],
            hidden_dim=32,
            dropout=0.2,
        )

        self.current_epoch = 0
        # Store running target statistics in the model state dict.
        self.register_buffer("target_cond_mean", torch.zeros(1, config["condition_dim"]))
        self.register_buffer("target_cond_std", torch.ones(1, config["condition_dim"]))
        self.register_buffer("cond_initialized", torch.tensor(0).float())

    def update_target_stats(self, cond_features):
        """Update the running mean and standard deviation of target conditions."""
        with torch.no_grad():
            batch_mean = cond_features.mean(dim=0, keepdim=True)
            batch_std = (
                cond_features.std(dim=0, keepdim=True, unbiased=cond_features.size(0) > 1) + 1e-6
            )
            if self.cond_initialized < 0.5:
                self.target_cond_mean.copy_(batch_mean)
                self.target_cond_std.copy_(batch_std)
                self.cond_initialized.fill_(1.0)
            else:
                # Update statistics with a momentum of 0.99.
                self.target_cond_mean.copy_(0.99 * self.target_cond_mean + 0.01 * batch_mean)
                self.target_cond_std.copy_(0.99 * self.target_cond_std + 0.01 * batch_std)

    def calculate_domain_weight(self, cond_features, domain):
        """
        Give target samples unit weight and downweight distant source conditions.
        """
        if domain == "target":
            return torch.ones(cond_features.size(0), 1, device=cond_features.device)
        # Compute the mean squared distance in standardized coordinates.
        delta = (cond_features - self.target_cond_mean) / (self.target_cond_std + 1e-6)
        dist = delta.pow(2).mean(dim=1, keepdim=True)  # [B, 1]
        # Convert distance to a weight using a Gaussian kernel.
        sigma = 2.0
        weights = torch.exp(-dist / (sigma**2))
        return weights.detach()

    def _build_phi_y(self, y):
        """
        Encode a vector of SOH predictions or shared scores of shape [B].
        Return detached rank features of shape [B, 2].
        """
        y = y.detach().view(-1)
        # Scale within-batch ranks to [-1, 1] before applying tanh.
        ranks = torch.argsort(torch.argsort(y))
        ranks = ranks.float() / max(1, y.numel() - 1)
        y_norm = (ranks * 2.0 - 1.0).tanh()
        ones = torch.ones_like(y_norm)
        phi_y = torch.stack([ones, y_norm], dim=1)  # [B, 2]
        return phi_y

    def _build_phi_c(self, cond_feat):
        """
        Detach global conditions of shape [B, condition_dim] for either domain.
        CondDomainDiscriminator projects them to a smaller dimension.
        """
        if cond_feat is None:
            return None
        return cond_feat.detach()

    def forward(
        self,
        x,
        condition_seq,
        mode="train",
        domain="source",
        alpha=0.0,
        apply_mapper=False,
        stage="SourceTraining",
    ):
        """Predict SOH from signals [B, T, C] and current [B, T, 1].

        The target branch always maps the latent vector. Set apply_mapper to
        map the source branch as well. Alpha scales the reversed gradient.
        SourceTraining samples the posterior. TargetTraining uses its mean.

        Both cond_seq and condition_seq contain raw current. The encoded
        sequence is available in generator["cond_seq"].
        """
        seq_features = self.backbone(x, domain=domain)  # [B, D, T]
        gen_outputs = self.generator(
            seq_features, condition_seq, mode=mode, domain=domain, stage=stage
        )
        z_domain = gen_outputs["z_domain"]
        condition_features = gen_outputs["cond_features"]

        if (domain == "target" and hasattr(self, "domain_mapper")) or apply_mapper:
            z_mapped = self.domain_mapper(z_domain)
        else:
            z_mapped = z_domain
        z_head = self.z_head_norm(z_mapped)
        soh, y_shared, aux_pred = self.soh_predictor(z_head, condition_features, domain=domain)

        # Both heads use prediction ranks. The conditional head also uses current features.
        phi_y = self._build_phi_y(soh.detach())
        phi_c = self._build_phi_c(condition_features.detach())
        logits = self.domain_disc(z_head, phi_y, lambda_=alpha, domain=domain).squeeze(-1)
        logits_cond = self.cond_domain_disc(
            z_head, phi_y, phi_c, lambda_=alpha, domain=domain
        ).squeeze(-1)

        domain_weights = None
        if self.training:
            if domain == "target":
                self.update_target_stats(condition_features.detach())
            domain_weights = self.calculate_domain_weight(condition_features.detach(), domain)

        return {
            "x": x,
            "x_enc": gen_outputs["x_enc"],
            "cond_seq": condition_seq,
            "soh": soh.squeeze(-1),
            "y_shared": y_shared.squeeze(-1),
            "y_res": aux_pred["y_res"].squeeze(-1),
            "y_cond": aux_pred["y_cond"].squeeze(-1),
            "gate": aux_pred.get("gate"),
            "mu": gen_outputs["mu"],
            "mu_p": gen_outputs["mu_p"],
            "logvar": gen_outputs["logvar"],
            "logvar_p": gen_outputs["logvar_p"],
            "z": gen_outputs["z"],
            "z_mapped": z_mapped,
            "z_domain": z_domain,
            "z_head": z_head,
            "reconstructed": gen_outputs["reconstructed"],
            "generator": gen_outputs,
            "global_features": gen_outputs["global_features"],
            "seq_features": seq_features,
            "aligned_features": seq_features,
            "condition_features": condition_features,
            "condition_seq": condition_seq,
            "domain_weights": domain_weights,
            "logits": logits,
            "logits_cond": logits_cond,
        }
