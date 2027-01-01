"""Experiment settings shared by the model, data loaders and two-stage trainer."""

import os
import random
from copy import deepcopy
from datetime import datetime

import numpy as np
import torch


def get_config(**overrides):
    """Return an independent NE17 to EES22 configuration for one run.

    Keyword arguments replace individual settings. Partial loss dictionaries
    override only the supplied weights, keeping the other experiment values.
    """
    config = {
        # Temporal backbone and conditional VAE
        "input_channels": 3,
        "d_model": 256,
        "n_backbone_layers": 2,
        "latent_dim": 32,
        "condition_dim": 64,
        "cond_input": 1,
        "dropout": 0.1,
        # Data loaders and source pretraining
        "batch_size": 32,
        "stage1_epochs": 50,
        "lr": 1e-4,
        "weight_decay": 1e-4,
        "stage1_loss_weights": {
            "w_soh_1": 5.0,
            "w_cvae_1": 1.0,
        },
        # Adaptation and the six AdamW groups in training/optimization.py
        "stage2_epochs": 100,
        "patience": 50,
        "lr_target_critical": 1e-2,
        "lr_soh_head": 1e-4,
        "lr_target_special": 6e-5,
        "lr_discriminator": 1e-4,
        "lr_attn_src": 3e-5,
        "lr_attn": 1e-5,
        "stage2_loss_weights": {
            "w_soh": 1.0,
            "w_cvae": 1.0,
            "w_adv_cond": 0.2,
            "w_pred_stat": 1.5,
        },
        # Target calibration, KL schedules and prediction constraints
        "tgt_scale_init": 1.0,
        "tgt_bias_init": 0.0,
        "beta_s_max": 0.6,
        "beta_t_max": 0.5,
        "std_floor": 0.4,
        "y_clip_abs": 1.02,
        "alpha_halve_std": 0.02,
        "alpha_halve_ratio": 0.5,
        # Use a fresh directory so a new run leaves prior checkpoints intact.
        "save_dir": f"./experiments/{datetime.now():%Y%m%d_%H%M%S_%f}",
        "device": "cuda" if torch.cuda.is_available() else "cpu",
        "seed": 20,
        "show_plots": True,
        # Legacy notebook metadata. Neither field enters the current objective.
        "probe_with_cond": True,
        "beta_kl": 0.01,
    }
    for key, value in overrides.items():
        if key in ("stage1_loss_weights", "stage2_loss_weights"):
            config[key].update(deepcopy(value))
        else:
            config[key] = deepcopy(value)

    config["save_dir"] = str(config["save_dir"])
    config["device"] = str(config["device"])
    return config


def seed_everything(seed):
    """Seed Python, NumPy and PyTorch before building data loaders and models."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)    
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True, warn_only=True)
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    torch.backends.cuda.enable_math_sdp(True)
