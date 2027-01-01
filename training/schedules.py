"""Warm-up schedules for gradient reversal and KL regularization."""

import numpy as np


def grl_lambda(epoch, config):
    """Increase the gradient reversal coefficient up to 0.3 during adaptation."""
    progress = epoch / max(1, config.get("stage2_epochs", 80))
    alpha = 2.0 / (1.0 + np.exp(-10 * progress)) - 1
    return min(alpha, 0.3)


def beta_schedule(epoch, T_warm=20, beta_max=1.0):
    # Warm up the KL weight linearly and then hold it constant.
    if epoch < T_warm:
        return beta_max * (epoch / max(1, T_warm))
    return beta_max


def free_nats_schedule(epoch, per_dim_max=0.02, T_ramp=30):
    # Increase the free KL allowance per latent dimension.
    if epoch < T_ramp:
        return per_dim_max * (epoch / max(1, T_ramp))
    return per_dim_max
