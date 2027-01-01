"""Shared SOH regression and domain-specific calibration."""

import torch
import torch.nn as nn


class SOHEstimator(nn.Module):
    """Predict SOH with conditional calibration, a target residual and per-domain scaling."""

    def __init__(
        self,
        out_dim=1,
        latent_dim=64,
        condition_dim=128,
        hidden_dim=128,
        dropout=0.2,
        tgt_scale_init=1.3,
        tgt_bias_init=-0.2,
    ):
        super().__init__()
        self.hidden = hidden_dim
        self.dropout_p = dropout
        # Shared and target-specific residuals.
        self.fz_trunk = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim), nn.PReLU(), nn.Linear(hidden_dim, 32), nn.PReLU()
        )
        self.fz_last = nn.Linear(32, out_dim)
        self.fz_last_tgt = nn.Sequential(
            nn.Linear(latent_dim, 16),
            nn.PReLU(),
            nn.Linear(16, out_dim),
        )
        self.tgt_gate = nn.Parameter(torch.tensor(1.0))
        # Calibration from the global condition vector.
        self.cond_trunk = nn.Sequential(
            nn.Linear(condition_dim, 32),
            nn.PReLU(),
        )
        self.cond_last = nn.Linear(32, 1)

        # Both sigmoid gates start at 0.5.
        self.cond_gate_alpha = nn.ParameterDict(
            {
                "source": nn.Parameter(torch.tensor(0.0)),
                "target": nn.Parameter(torch.tensor(0.0)),
            }
        )
        # Apply a separate affine transformation for each domain.
        self.output_scale = nn.ParameterDict(
            {
                "source": nn.Parameter(torch.tensor(1.0)),
                "target": nn.Parameter(torch.tensor(float(tgt_scale_init))),
            }
        )
        self.output_bias = nn.ParameterDict(
            {
                "source": nn.Parameter(torch.tensor(0.0)),
                "target": nn.Parameter(torch.tensor(float(tgt_bias_init))),
            }
        )

    def forward(self, z_head, condition=None, domain="source"):
        """Combine normalized latents [B, L] with global conditions [B, condition_dim]."""
        y_trunk = self.fz_trunk(z_head)
        y_res = self.fz_last(y_trunk)  # [B, out_dim]
        gate = torch.sigmoid(self.cond_gate_alpha[domain])
        if condition is not None:
            y_cond = self.cond_last(self.cond_trunk(condition))  # [B, 1]
            y_shared = y_res + gate * y_cond
        else:
            y_cond = torch.zeros_like(y_res)
            y_shared = y_res

        if domain == "target":
            y_linear = self.fz_last_tgt(z_head)
            y_shared = y_shared + y_linear
        scale = self.output_scale[domain]
        bias = self.output_bias[domain]
        soh = y_shared * scale + bias
        soh = torch.clamp(soh, -1.3, 1.3)
        aux = {"y_res": y_res, "y_cond": y_cond, "gate": gate}
        return soh, y_shared, aux
