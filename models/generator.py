"""Conditional Gaussian prior and sequence reconstruction."""

import torch
import torch.nn as nn
import torch.nn.functional as F

from .backbone import Identity
from .encoder import ConditionalEncoder


class ConditionalGaussianPrior(nn.Module):
    """
    p(z|C) = N(mu_p(C), diag(exp(logvar_p(C))))
    C is the global condition vector of shape [B, condition_dim].
    """

    def __init__(self, condition_dim, latent_dim, hidden=(128,)):
        super().__init__()
        dims = [condition_dim] + list(hidden)
        layers = []
        for i in range(len(dims) - 1):
            layers += [nn.Linear(dims[i], dims[i + 1]), nn.LeakyReLU(inplace=True)]
        self.backbone = nn.Sequential(*layers) if layers else nn.Identity()
        hdim = hidden[-1] if hidden else condition_dim
        self.mu = nn.Linear(hdim, latent_dim)
        self.logvar = nn.Linear(hdim, latent_dim)
        # Bound the log variance of the conditional prior.
        self.register_buffer("_low", torch.tensor(-6.0))
        self.register_buffer("_high", torch.tensor(6.0))

    def forward(self, cond_features):
        h = self.backbone(cond_features)
        mu_p = self.mu(h)
        logvar_p = self.logvar(h).clamp(self._low.item(), self._high.item())
        return mu_p, logvar_p


class ConditionalGenerator(nn.Module):
    """Encode and reconstruct backbone features conditioned on the current trace."""

    def __init__(
        self,
        d_model=256,
        cond_input=1,
        latent_dim=64,
        condition_dim=128,
        hidden_dim=256,
        n_heads=8,
        enc_layers=1,
    ):
        super().__init__()
        self.latent_dim = latent_dim

        self.shared_encoder = ConditionalEncoder(
            d_model=d_model,
            cond_input=cond_input,
            condition_dim=condition_dim,
            hidden_dim=hidden_dim,
            n_heads=n_heads,
            enc_layers=enc_layers,
            latent_dim=latent_dim,
        )
        self.domain_heads = nn.ModuleDict({"source": Identity(), "target": Identity()})

        # Reconstruct the backbone sequence from the latent and condition vectors.
        self.decoder = nn.ModuleList(
            [
                nn.ConvTranspose1d(
                    latent_dim + condition_dim, hidden_dim, kernel_size=4, stride=2, padding=1
                ),
                nn.ConvTranspose1d(hidden_dim, hidden_dim // 2, kernel_size=4, stride=2, padding=1),
                nn.Conv1d(hidden_dim // 2, d_model, kernel_size=3, padding=1),
            ]
        )
        self.decoder_norms = nn.ModuleList([Identity(), Identity(), Identity()])
        self.proj_to_dmodel = nn.Conv1d(hidden_dim, d_model, kernel_size=3)
        self.prior_net = ConditionalGaussianPrior(
            condition_dim=condition_dim, latent_dim=latent_dim
        )

    def reparameterize(self, mu, logvar, add_noise=False, stochastic=True):
        """Use stochastic to control sampling. Keep add_noise for older callers."""
        if not stochastic:
            return mu
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        z = mu + eps * std
        return z

    def shared_decoder(self, z, cond_features, target_len):
        """
        Args:
            z: Latent vectors of shape [batch, latent_dim].
            cond_features: Global conditions of shape [batch, condition_dim].
            target_len: Number of time steps to reconstruct.
        """

        z_cond = torch.cat([z, cond_features], dim=1)
        x = z_cond.unsqueeze(2)  # [batch, latent_dim + cond_dim, 1]

        for layer, norm in zip(self.decoder[:-1], self.decoder_norms[:-1]):
            x = layer(x)
            # Normalization expects [B, T, C] and convolution expects [B, C, T].
            x_perm = x.permute(0, 2, 1)
            x_perm = norm(x_perm)
            x = x_perm.permute(0, 2, 1)
            x = F.leaky_relu(x)

        x = self.decoder[-1](x)
        x = self.decoder_norms[-1](x)
        # Interpolate to match the length of the backbone features.
        if x.size(2) != target_len:
            x = F.interpolate(x, size=target_len, mode="linear", align_corners=False)
        return x

    def forward(self, feat, condition_seq, mode="train", domain="source", stage="SourceTraining"):

        mu, logvar, seq_features, x_enc, global_features, cond_features, cond_seq = (
            self.shared_encoder(feat, condition_seq, domain=domain)
        )
        # The stage controls posterior sampling even during inference.
        if stage == "SourceTraining":
            z = self.reparameterize(mu, logvar, add_noise=(domain == "target"))
        else:
            z = mu

        z_domain = self.domain_heads[domain](z)

        target_len = seq_features.size(2)
        reconstructed = self.shared_decoder(z_domain, cond_features, target_len)
        mu_p, logvar_p = self.prior_net(cond_features.detach())

        return {
            "reconstructed": reconstructed,
            "mu": mu,
            "mu_p": mu_p,
            "logvar": logvar,
            "logvar_p": logvar_p,
            "z": z,
            "z_domain": z_domain,
            "seq_features": seq_features,
            "x_enc": x_enc,
            "global_features": global_features,
            "cond_features": cond_features,
            "cond_seq": cond_seq,
        }
