"""Experiment files and checkpoint compatibility."""

import json
import os
from datetime import datetime

import numpy as np
import torch


def create_run_directory(config):
    """Create a directory for checkpoints, plots, and configuration."""
    save_dir = config.get(
        "save_dir", f'./experiments/exp_{datetime.now().strftime("%Y%m%d_%H%M%S")}'
    )
    os.makedirs(save_dir, exist_ok=True)
    os.makedirs(os.path.join(save_dir, "checkpoints"), exist_ok=True)
    os.makedirs(os.path.join(save_dir, "plots"), exist_ok=True)

    save_config(save_dir, config)
    return save_dir


def save_config(save_dir, config):
    """Record the effective settings after any explicit training overrides."""
    with open(os.path.join(save_dir, "config.json"), "w", encoding="utf-8") as f:
        json.dump(config, f, indent=4)


def serializable_history(history):
    """Convert metric lists to built-in Python types for JSON and weights-only loading."""
    return {
        key: [float(x) if isinstance(x, (np.floating, torch.Tensor)) else x for x in values]
        for key, values in history.items()
    }


def save_checkpoint(save_dir, model, teacher, optimizer, history, config, epoch, tag):
    """Save both models, the optimizer, history and run configuration."""
    checkpoint = {
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "teacher_state_dict": teacher.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "history": serializable_history(history),
        "config": dict(config),
    }
    path = os.path.join(save_dir, "checkpoints", f"{tag}.pth")
    torch.save(checkpoint, path)


def load_best_checkpoint(save_dir, model, device, stage, *, trusted_legacy=False):
    """Restore the best student and handle the original scalar source gate."""
    filename = f"{stage}_best.pth"
    path = os.path.join(save_dir, "checkpoints", filename)
    if not os.path.exists(path):
        print(
            f"WARNING: {filename} NOT FOUND! Training from current state "
            "(Risk of bad initialization)."
        )
        return

    print(f"Loading best model from: {path}")
    checkpoint = torch.load(path, map_location=device, weights_only=not trusted_legacy)
    state_dict = checkpoint["model_state_dict"]
    legacy_gate = "soh_predictor.cond_gate_alpha"
    if stage == "stage1" and legacy_gate in state_dict:
        print(
            "Adapting legacy checkpoint key 'soh_predictor.cond_gate_alpha' "
            "-> source/target dict"
        )
        state_dict[f"{legacy_gate}.source"] = state_dict.pop(legacy_gate)
        state_dict.setdefault(
            f"{legacy_gate}.target", model.soh_predictor.cond_gate_alpha["target"]
        )

    model.load_state_dict(state_dict)
    print(f"Stage {stage[-1]} best model loaded successfully.")
    domain = "source" if stage == "stage1" else "target"
    alpha = model.soh_predictor.cond_gate_alpha[domain].item()
    print(f"{domain.title()} gate parameter: {alpha}")


def save_history(save_dir, history):
    path = os.path.join(save_dir, "history.json")
    with open(path, "w", encoding="utf-8") as stream:
        json.dump(serializable_history(history), stream, indent=4)
    print(f"Results saved to {save_dir}")
