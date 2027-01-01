"""Two-stage training for cross-domain SOH estimation."""

import copy
from collections import defaultdict

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm

from . import checkpoints, plots
from .evaluation import prepare_batch, validate_source, validate_target
from .evaluation import proxy_score as compute_proxy_score
from .losses import CVAELoss, adaptation_losses, source_losses
from .metrics import AverageMeter, EarlyStopping, EstimationStdMonitor
from .optimization import stage2_parameter_groups, update_teacher
from .schedules import free_nats_schedule, grl_lambda


class TwoStageTrainer:
    """Pretrain on source data and adapt with a conditional discriminator and an EMA teacher."""

    def __init__(self, model, config, device=None):
        self.config = copy.deepcopy(config)
        if device is None:
            device = config.get("device") or ("cuda" if torch.cuda.is_available() else "cpu")
        self.device = device
        self.config["device"] = str(device)
        self.model = model.to(device)

        self.domain_loss = nn.BCEWithLogitsLoss()

        self.optimizer = optim.AdamW(
            model.parameters(),
            lr=config.get("lr", 1e-4),
            weight_decay=config.get("weight_decay", 1e-4),
        )

        self.scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer, mode="min", factor=0.5, patience=10, min_lr=1e-6
        )

        self.target_std_monitor = EstimationStdMonitor()
        self.early_stopping = EarlyStopping(patience=config.get("patience", 30))

        self.history = defaultdict(list)
        self.teacher = copy.deepcopy(self.model).to(device)
        # Older callers set this flag to False when restoring an adapted head.
        self.stage2_inited = True
        self.save_dir = checkpoints.create_run_directory(self.config)
        self.show_plots = config.get("show_plots", True)

    def train(
        self,
        source_train_loader,
        source_val_loader,
        target_train_loader=None,
        target_val_loader=None,
        stage1_epochs=None,
        stage2_epochs=None,
    ):
        """
        Run source training and optionally adapt when both target loaders are available.
        """
        print("Starting Two-Stage Training")
        print(f"Device: {self.device}")
        print(f"Model parameters: {sum(p.numel() for p in self.model.parameters()):,}")

        self.train_stage1(source_train_loader, source_val_loader, target_val_loader, stage1_epochs)

        if target_train_loader is not None and target_val_loader is not None:
            _, self.history = self.train_stage2(
                source_train_loader,
                target_train_loader,
                source_val_loader,
                target_val_loader,
                stage2_epochs,
            )

        self.save_final_results()
        return self.model, self.history

    def _record_metrics(self, prefix, metrics):
        for name, value in metrics.items():
            self.history[f"{prefix}_{name}"].append(value)

    @staticmethod
    def _update_meters(meters, losses, batch_size):
        for name, value in losses.items():
            if isinstance(value, torch.Tensor):
                meters[name].update(value.item(), batch_size)

    def _resolve_epochs(self, stage, epochs):
        """Apply explicit overrides to the loop, schedules and saved run settings."""
        key = f"stage{stage}_epochs"
        if epochs is None:
            epochs = self.config.get(key, 50 if stage == 1 else 100)
        if epochs < 1:
            raise ValueError(f"Stage {stage} requires at least one epoch.")
        # Legacy dictionaries without stage2_epochs use a separate 80-epoch GRL schedule.
        if key in self.config and self.config[key] != epochs:
            self.config[key] = epochs
            checkpoints.save_config(self.save_dir, self.config)
        return epochs

    def train_stage1(self, train_loader, val_loader, target_val_loader=None, epochs=None):
        """Select the checkpoint with the lowest source validation MSE."""
        epochs = self._resolve_epochs(1, epochs)
        print("\n" + "=" * 80)
        print("STAGE 1: Source Domain Pre-training")
        print("=" * 80)

        best_val_loss = float("inf")
        for epoch in range(1, epochs + 1):
            train_metrics = self._train_epoch_stage1(train_loader, epoch)
            val_results = self.validate_stage1(val_loader, None, epoch)
            self.scheduler.step(val_results["source"]["soh_loss"])

            self._record_metrics("stage1_train", train_metrics)
            self._record_metrics("stage1_val", val_results["source"])

            print(f"\nStage 1 - Epoch {epoch}/{epochs}")
            print(f"Train Loss: {train_metrics['total']:.4f}, SOH Loss: {train_metrics['soh']:.4f}")
            print(
                f"Val Loss: {val_results['source']['soh_loss']:.4f}, "
                f"MAE: {val_results['source']['mae']:.4f}, "
                f"RMSE: {val_results['source']['rmse']:.4f}"
            )
            print(f"LR: {self.optimizer.param_groups[0]['lr']:.6f}")

            if val_results["source"]["soh_loss"] < best_val_loss:
                best_val_loss = val_results["source"]["soh_loss"]
                self.save_checkpoint(epoch, "stage1_best")
                print(f"Saved best model (val_loss: {best_val_loss:.4f})")

        self.plot_progress(epoch, stage="stage1")
        self._load_best_checkpoint("stage1")
        print(f"\nStage 1 completed! Best val loss: {best_val_loss:.4f}")
        val_results = self.validate_stage1(val_loader, None, epoch)
        self.plot_estimation(val_results, epoch, stage="stage1")

        if target_val_loader is not None:
            print("\nDomain alignment after stage 1:")
            self.analyze_domain_alignment(val_loader, target_val_loader, epoch, stage="stage1")
        return best_val_loss, train_metrics, val_results

    def _train_epoch_stage1(self, train_loader, epoch):
        """Train for one pass over the source data."""
        self.model.train()
        meters = defaultdict(AverageMeter)

        free_s = free_nats_schedule(epoch, per_dim_max=0.2, T_ramp=10)
        source_cvae = CVAELoss(use_conditional_prior=False, free_nats_per_dim=free_s)

        pbar = tqdm(train_loader, desc=f"Stage1 Epoch {epoch}")
        for batch in pbar:
            x, condition, soh_labels = prepare_batch(batch, self.device)

            self.optimizer.zero_grad()
            outputs = self.model(
                x, condition, mode="train", domain="source", stage="SourceTraining"
            )

            losses = source_losses(outputs, soh_labels, source_cvae, self.config)

            losses["total"].backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
            self.optimizer.step()

            self._update_meters(meters, losses, x.size(0))

            pbar.set_postfix(
                {
                    "loss": f"{meters['total'].avg:.4f}",
                    "soh": f"{meters['soh'].avg:.4f}",
                    "recon": f"{meters['cvae'].avg:.4f}",
                }
            )

        if not meters:
            raise ValueError("The source training loader is empty.")
        return {k: v.avg for k, v in meters.items()}

    def setup_stage2_optimization(self, epoch):
        """Initialize the target head only on the first call. Keep epoch for older callers."""
        groups = stage2_parameter_groups(
            self.model, self.config, initialize_target=self.stage2_inited
        )
        self.stage2_inited = False
        return groups

    def _initialize_stage2(self, epochs):
        """Copy the teacher before initializing the student target head and optimizer."""
        print("Initializing the teacher from the stage 1 model.")
        self.teacher.load_state_dict(self.model.state_dict())
        self.teacher.eval()
        for param in self.teacher.parameters():
            param.requires_grad = False
        param_groups = self.setup_stage2_optimization(epoch=1)
        self.optimizer = optim.AdamW(param_groups, weight_decay=1e-5)
        self.scheduler = optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer, T_max=epochs, eta_min=1e-6
        )

    def train_stage2(
        self,
        source_train_loader,
        target_train_loader,
        source_val_loader,
        target_val_loader,
        epochs=None,
        trial=None,
    ):
        """Use the proxy score for selection and early stopping. Retain the legacy (inf, history) result."""
        epochs = self._resolve_epochs(2, epochs)
        print("\n" + "=" * 80)
        print("STAGE 2: Domain Adaptation")
        print("=" * 80)
        best_proxy_score = float("inf")
        best_epoch = 0
        self._initialize_stage2(epochs)

        for epoch in range(1, epochs + 1):
            self.current_epoch = epoch
            train_metrics = self._train_epoch_stage2(
                source_train_loader, target_train_loader, epoch
            )
            val_results = self.validate_stage2(source_val_loader, target_val_loader, epoch)
            proxy_score, alignment_penalty, consistency_mae = compute_proxy_score(
                train_metrics, val_results, epoch
            )
            self.scheduler.step()

            self._record_metrics("stage2_train", train_metrics)
            self._record_metrics("stage2_source", val_results["source"])
            self._record_metrics("stage2_target", val_results["target"])
            self.history["stage2_proxy_score"].append(proxy_score)
            self.history["stage2_consistency"].append(consistency_mae)

            source_mae = val_results["source"]["mae"]
            target_estimation_std = np.std(val_results["target_estimation"])
            print(f"\nStage 2 - Epoch {epoch}/{epochs}")
            print(f"Train Loss: {train_metrics['total']:.4f}")
            print(
                f"Source - Loss: {val_results['source']['soh_loss']:.4f}, "
                f"MAE: {val_results['source']['mae']:.4f}"
            )
            print(
                f"Target - Loss: {val_results['target']['soh_loss']:.4f}, "
                f"MAE: {val_results['target']['mae']:.4f}, "
                f"Estimation STD: {target_estimation_std:.4f}"
            )
            print(
                f"Val Metric -> Proxy Score: {proxy_score:.4f} "
                f"(source MAE={source_mae:.3f}, alignment penalty={alignment_penalty:.3f}, consistency={consistency_mae:.3f})"
            )

            if proxy_score < best_proxy_score:
                best_proxy_score = proxy_score
                best_epoch = epoch
                self.save_checkpoint(epoch, "stage2_best")
                print(f"Saved best model (Proxy Score: {best_proxy_score:.4f}) at epoch {epoch}")

            if epoch == 100:
                self.save_checkpoint(epoch, "stage2_epoch_100")
                print("Saved checkpoint at epoch 100")

            if epoch == epochs:
                self.save_checkpoint(epoch, "stage2_end")
                print(f"Saved final checkpoint at epoch {epoch}")

            if self.early_stopping(proxy_score):
                print("Early stopping triggered by Proxy Score!")
                print(epoch)
                break

        self.plot_progress(epoch, stage="stage2")
        self._load_best_checkpoint("stage2")
        self.analyze_domain_alignment(source_val_loader, target_val_loader, epoch, stage="stage2")
        val_results_best = self.validate_stage2(source_val_loader, target_val_loader, epoch)
        self.plot_estimation(val_results_best, epoch, stage="stage2")

        print(
            f"\nStage 2 completed! Best Proxy Score: {best_proxy_score:.4f} at Epoch {best_epoch}"
        )

        # Older notebooks unpack this placeholder before reading the history.
        return float("inf"), self.history

    def _train_epoch_stage2(self, source_loader, target_loader, epoch):
        """Cycle through target batches for one pass over the source loader."""
        self.model.train()
        meters = defaultdict(AverageMeter)

        free_s = free_nats_schedule(epoch, per_dim_max=0.02, T_ramp=30)
        free_t = free_nats_schedule(epoch, per_dim_max=0.02, T_ramp=40)
        source_cvae = CVAELoss(use_conditional_prior=True, free_nats_per_dim=free_s)
        target_cvae = CVAELoss(use_conditional_prior=True, free_nats_per_dim=free_t)

        target_iter = iter(target_loader)
        alpha_base = grl_lambda(epoch, self.config)
        pbar = tqdm(source_loader, desc=f"Stage2 Epoch {epoch}")
        for source_batch in pbar:
            try:
                target_batch = next(target_iter)
            except StopIteration:
                target_iter = iter(target_loader)
                target_batch = next(target_iter, None)
                if target_batch is None:
                    raise ValueError("The target training loader is empty.")

            x_s, cond_s, soh_s = prepare_batch(source_batch, self.device)
            x_t, cond_t, _ = prepare_batch(target_batch, self.device)
            self.optimizer.zero_grad(set_to_none=True)

            # Reduce gradient reversal for this batch if recent target estimation vary too little.
            alpha = alpha_base
            if self.target_std_monitor.get_std() < float(self.config.get("alpha_halve_std", 0.02)):
                alpha = alpha_base * float(self.config.get("alpha_halve_ratio", 0.5))

            self.model.current_epoch = epoch
            source_outputs = self.model(
                x_s,
                cond_s,
                mode="train",
                domain="source",
                alpha=alpha,
                apply_mapper=False,
                stage="TargetTraining",
            )
            target_outputs = self.model(
                x_t,
                cond_t,
                mode="train",
                domain="target",
                alpha=alpha,
                apply_mapper=True,
                stage="TargetTraining",
            )
            self.target_std_monitor.update(target_outputs["soh"])

            losses, _ = adaptation_losses(
                source_outputs,
                target_outputs,
                soh_s,
                epoch,
                source_cvae,
                target_cvae,
                self.domain_loss,
                self.config,
            )

            losses["total"].backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 0.5)
            self.optimizer.step()
            update_teacher(self.teacher, self.model)
            self._update_meters(meters, losses, x_s.size(0))

            pbar.set_postfix(
                {
                    "loss": f"{meters['total'].avg:.4f}",
                    "soh": f"{meters['soh'].avg:.4f}",
                    "adv": f"{meters['adv_cond'].avg:.4f}",
                    "pred_stat": f"{meters['pred_stat'].avg:.4f}",
                }
            )

        if not meters:
            raise ValueError("The source training loader is empty.")

        return {k: v.avg for k, v in meters.items()}

    def validate_stage1(self, source_loader, target_loader, epoch):
        """Evaluate the source branch with posterior sampling."""
        return self._validate(source_loader, target_loader=None, epoch=epoch, stage="stage1")

    def validate_stage2(self, source_loader, target_loader, epoch):
        """Evaluate both branches using posterior means."""
        return self._validate(source_loader, target_loader, epoch, stage="stage2")

    def _validate(self, source_loader, target_loader, epoch, stage="stage1"):
        """Collect per-domain metrics, estimations and target latent features."""
        self.model.eval()
        self.teacher.eval()

        fw_stage = "SourceTraining" if stage == "stage1" else "TargetTraining"
        results = validate_source(self.model, source_loader, self.device, fw_stage)
        if target_loader is not None:
            results.update(validate_target(self.model, self.teacher, target_loader, self.device))
        return results

    def save_checkpoint(self, epoch, tag="checkpoint"):
        checkpoints.save_checkpoint(
            self.save_dir,
            self.model,
            self.teacher,
            self.optimizer,
            self.history,
            self.config,
            epoch,
            tag,
        )

    def _load_best_checkpoint(self, stage):
        checkpoints.load_best_checkpoint(self.save_dir, self.model, self.device, stage)

    def save_final_results(self):
        checkpoints.save_history(self.save_dir, self.history)

    def plot_progress(self, epoch, stage="stage1"):
        plots.plot_progress(self.save_dir, self.history, epoch, stage, self.show_plots)

    def plot_estimation(self, val_results, epoch, stage=None):
        plots.plot_estimation(self.save_dir, val_results, epoch, self.show_plots, stage)

    def analyze_domain_alignment(self, source_loader, target_loader, epoch, stage=None):
        plots.analyze_domain_alignment(
            self.save_dir,
            self.model,
            self.device,
            source_loader,
            target_loader,
            epoch,
            self.show_plots,
            stage,
        )
