"""Gradient reversal, domain classifiers and residual mapping."""

import torch
import torch.nn as nn
from torch.nn.utils import spectral_norm


class GradientReversalFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, lambda_):
        ctx.lambda_ = lambda_
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_output):
        output = grad_output.neg() * ctx.lambda_
        return output, None


class GradientReversalLayer(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x, lambda_):
        return GradientReversalFunction.apply(x, lambda_)


class DomainDiscriminator(nn.Module):
    """Classify a latent vector as source or target."""

    def __init__(self, input_dim, hidden_dim=256, dropout=0.2):
        super().__init__()
        self.grl = GradientReversalLayer()

        self.discriminator = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Linear(hidden_dim // 2, 2),  # Source and target logits
        )

    def forward(self, x, lambda_=1.0):
        x_reversed = self.grl(x, lambda_)
        return self.discriminator(x_reversed)


class CondDomainDiscriminator(nn.Module):
    """Discriminate domains using interactions with predictions and operating conditions."""

    def __init__(self, z_dim, phi_y_dim, c_dim=0, hidden_dim=128, dropout=0.2):
        super().__init__()
        self.grl = GradientReversalLayer()
        self.use_c = c_dim > 0
        if self.use_c:
            # Compress the global condition before forming the outer product.
            self.c_proj = nn.Linear(c_dim, 8)
            phi_c_dim = 8
        else:
            phi_c_dim = 0

        in_dim = z_dim * (phi_y_dim + phi_c_dim)  # z⊗φ_y + z⊗φ_C
        self.discriminator = nn.Sequential(
            spectral_norm(nn.Linear(in_dim, hidden_dim, bias=True)),
            nn.LayerNorm(hidden_dim),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Dropout(dropout),
            spectral_norm(nn.Linear(hidden_dim, 1)),
        )

    @staticmethod
    def bilinear_concat(z, phi):
        """Flatten the outer product for each sample to [B, D * K]."""
        return torch.einsum("bd,bk->bdk", z, phi).reshape(z.size(0), -1)

    def forward(self, z, phi_y, phi_C=None, lambda_=1.0, domain="source"):
        """
        z:      [B, Dz]
        phi_y:  [B, Ky], detached by the caller.
        phi_C:  [B, Kc], detached by the caller, or None.
        """
        if self.training:
            z = z + torch.randn_like(z) * 0.1
            phi_y = phi_y + torch.randn_like(phi_y) * 0.1

        z_cond = self.bilinear_concat(z, phi_y)
        if self.use_c and (phi_C is not None):
            # Keep the original noise on condition features even during evaluation.
            phi_C = phi_C + torch.randn_like(phi_C) * 0.1
            c_small = self.c_proj(phi_C)
            z_cond = torch.cat([z_cond, self.bilinear_concat(z, c_small)], dim=1)
        z_y_reversed = self.grl(z_cond, lambda_)
        domain_lbl = self.discriminator(z_y_reversed)
        return domain_lbl


class ResidualMapper(nn.Module):
    def __init__(self, L):
        super().__init__()
        self.fc1 = nn.Linear(L, L)
        self.act = nn.LeakyReLU()
        self.fc2 = nn.Linear(L, L)
        nn.init.xavier_normal_(self.fc1.weight, gain=0.1)  # Start near the identity.
        nn.init.xavier_normal_(self.fc2.weight, gain=0.1)
        nn.init.zeros_(self.fc1.bias)
        nn.init.zeros_(self.fc2.bias)
        # Learn how much of the residual to add.
        self.gate = nn.Parameter(torch.tensor(0.5))

    def forward(self, z):
        residual = self.fc2(self.act(self.fc1(z)))
        return z + torch.sigmoid(self.gate) * residual
