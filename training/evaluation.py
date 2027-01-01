"""Batch handling, validation and unsupervised checkpoint selection."""

from collections import defaultdict

import numpy as np
import torch
import torch.nn.functional as F

from .metrics import AverageMeter


def prepare_batch(batch, device):
    """Move a three- or five-element batch to the selected device."""
    if len(batch) == 3:
        x, condition, soh = batch
    elif len(batch) == 5:
        _, x, condition, _, soh = batch
    else:
        raise ValueError(f"Unexpected batch format with {len(batch)} elements")

    x = x.to(device)
    condition = condition.to(device)
    soh = soh[:, 0].to(device) if soh.dim() > 1 else soh.to(device)

    return x, condition, soh


def _update_validation_metrics(metrics, estimation, target, batch_size):
    # Preserve the sample-weighted mean of batch RMSEs used in earlier runs.
    mse = F.mse_loss(estimation, target)
    metrics["soh_loss"].update(mse.item(), batch_size)
    metrics["mae"].update(F.l1_loss(estimation, target).item(), batch_size)
    metrics["rmse"].update(torch.sqrt(mse).item(), batch_size)


@torch.no_grad()
def validate_source(model, loader, device, stage):
    metrics = defaultdict(AverageMeter)
    estimation, targets = [], []
    for batch in loader:
        x, condition, labels = prepare_batch(batch, device)

        outputs = model(x, condition, mode="inference", domain="source", stage=stage)
        _update_validation_metrics(metrics, outputs["soh"], labels, x.size(0))
        estimation.extend(outputs["soh"].cpu().numpy())
        targets.extend(labels.cpu().numpy())

    if not estimation:
        raise ValueError("The source validation loader is empty.")
    return {
        "source": {k: v.avg for k, v in metrics.items()},
        "source_estimation": estimation,
        "source_targets": targets,
    }


@torch.no_grad()
def validate_target(model, teacher, loader, device):
    metrics = defaultdict(AverageMeter)
    estimation, targets, latent = [], [], []
    options = dict(
        mode="inference", domain="target", alpha=0.0, apply_mapper=True, stage="TargetTraining"
    )
    for batch in loader:
        x, condition, labels = prepare_batch(batch, device)

        student = model(x, condition, **options)
        pred = student["soh"]
        if teacher is not None:
            teacher_outputs = teacher(x, condition, **options)
            consistency = F.l1_loss(pred, teacher_outputs["soh"])
            metrics["consistency_mae"].update(consistency.item(), x.size(0))

        # Target labels are used only for reporting and plotting.
        _update_validation_metrics(metrics, pred, labels, x.size(0))
        estimation.append(pred.detach().cpu().view(-1))
        targets.append(labels.detach().cpu().view(-1))
        latent.append(student["z_head"].detach().cpu())

    if not estimation:
        raise ValueError("The target validation loader is empty.")
    results = {
        "target": {k: v.avg for k, v in metrics.items()},
        "target_estimation": np.concatenate([t.numpy() for t in estimation]).tolist(),
        "target_targets": np.concatenate([t.numpy() for t in targets]).tolist(),
        "target_z_head": np.concatenate([t.numpy() for t in latent]).tolist(),
    }
    results["target"]["pred_std"] = np.std(results["target_estimation"])
    return results


def proxy_score(train_metrics, val_results, epoch):
    """Score source error, alignment and teacher agreement without target labels."""
    loss_gap = abs(train_metrics.get("adv_cond", 0.0) - 0.693)
    acc_gap = abs(train_metrics.get("adv_cond_acc", 1.0) - 0.5)
    alignment_penalty = loss_gap + acc_gap
    if epoch <= 25:
        alignment_penalty += 2

    source_mae = val_results["source"]["mae"]
    consistency_mae = val_results["target"].get("consistency_mae", 0.0)
    score = 1.0 * source_mae + 5.0 * alignment_penalty + 1.0 * consistency_mae
    target_pred_std = val_results["target"].get("pred_std", 0.0)
    if target_pred_std < 0.05:
        score += 10.0
        print(f"Warning: Target Collapse Detected (Std={target_pred_std:.4f})")
    return score, alignment_penalty, consistency_mae
