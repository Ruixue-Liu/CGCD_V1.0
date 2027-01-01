"""Training curves, estimation scatter plots and latent alignment."""

import os

import matplotlib.pyplot as plt
import numpy as np
import torch

from .evaluation import prepare_batch


def _save_plot(fig, save_dir, show, filename):
    fig.tight_layout()
    fig.savefig(os.path.join(save_dir, "plots", filename))
    if show:
        plt.show()
    plt.close(fig)


def plot_progress(save_dir, history, epoch, stage, show):
    """Show metrics recorded by the active training stage."""
    panels = [
        ("Training loss", {"Total": f"{stage}_train_total"}),
    ]
    if stage == "stage1":
        panels.extend(
            [
                ("Source validation MAE", {"MAE": "stage1_val_mae"}),
            ]
        )
    else:
        panels.extend(
            [
                ("Validation MAE", {"Source": "stage2_source_mae", "Target": "stage2_target_mae"}),
                ("Proxy score", {"Score": "stage2_proxy_score"}),
            ]
        )
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for ax, (title, series) in zip(axes.flat, panels):
        for label, key in series.items():
            values = history.get(key, [])
            ax.plot(range(1, len(values) + 1), values, label=label)
        ax.set(title=title, xlabel="Epoch")
        ax.grid(True, alpha=0.3)
        if len(series) > 1:
            ax.legend()
    _save_plot(fig, save_dir, show, f"{stage}_progress_epoch_{epoch}.png")


def plot_estimation(save_dir, val_results, epoch, show, stage=None):
    """Plot estimation against reference SOH values."""
    n_plots = 2 if "target" in val_results else 1
    fig, axes = plt.subplots(1, n_plots, figsize=(6 * n_plots, 5))
    if n_plots == 1:
        axes = [axes]
    for ax, domain in zip(axes, ("source", "target")):
        pred = np.array(val_results[f"{domain}_estimation"])
        true = np.array(val_results[f"{domain}_targets"])
        style = {"color": "orange"} if domain == "target" else {}
        ax.scatter(true, pred, alpha=0.5, **style)
        limits = [true.min(), true.max()]
        ax.plot(limits, limits, "r--")
        ax.set_xlabel("True SOH")
        ax.set_ylabel("Predicted SOH")
        ax.set_title(f"{domain.title()} Domain (Epoch {epoch})")

        mae = np.mean(np.abs(pred - true))
        rmse = np.sqrt(np.mean((pred - true) ** 2))
        corr = np.corrcoef(pred, true)[0, 1] if np.std(pred) and np.std(true) else np.nan
        ax.text(
            0.05,
            0.95,
            f"MAE: {mae:.4f}\nRMSE: {rmse:.4f}\nPearson r²: {corr**2:.4f}",
            transform=ax.transAxes,
            verticalalignment="top",
            bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.5),
        )
    prefix = f"{stage}_" if stage else ""
    _save_plot(fig, save_dir, show, f"{prefix}estimation_epoch_{epoch}.png")


@torch.no_grad()
def _collect_latent(model, device, loader, domain):
    """Collect up to ten batches per domain with the default sampling stage."""
    latent = []
    for batch in loader:
        x, condition, _ = prepare_batch(batch, device)
        outputs = model(x, condition, mode="inference", domain=domain)
        latent.append(outputs["z_head"].cpu())
        if len(latent) >= 10:
            break
    if not latent:
        raise ValueError(f"The {domain} validation loader is empty.")
    return torch.cat(latent, dim=0).numpy()


def analyze_domain_alignment(
    save_dir, model, device, source_loader, target_loader, epoch, show, stage=None
):
    """Visualize source and target latent features with t-SNE."""
    model.eval()
    source_z = _collect_latent(model, device, source_loader, "source")
    target_z = _collect_latent(model, device, target_loader, "target")

    from sklearn.manifold import TSNE

    all_z = np.vstack([source_z, target_z])
    if all_z.shape[0] <= 3:
        return
    fig, axes = plt.subplots(figsize=(6, 5))

    tsne = TSNE(n_components=2, random_state=42, perplexity=min(30, all_z.shape[0] - 1))
    z_2d = tsne.fit_transform(all_z)

    n_source = len(source_z)
    axes.scatter(z_2d[:n_source, 0], z_2d[:n_source, 1], c="blue", label="Source", alpha=0.6)
    axes.scatter(z_2d[n_source:, 0], z_2d[n_source:, 1], c="red", label="Target", alpha=0.6)
    axes.set_title("Latent Space Alignment")
    axes.legend()
    prefix = f"{stage}_" if stage else ""
    _save_plot(fig, save_dir, show, f"{prefix}alignment_epoch_{epoch}.png")
