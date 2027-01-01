"""Running metrics, estimation monitoring and early stopping."""

from collections import deque

import numpy as np
import torch


class AverageMeter:
    """Track the latest value and a sample-weighted running average."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0

    def update(self, val, n=1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count


class EarlyStopping:
    """Stop after a fixed number of evaluations without sufficient improvement."""

    def __init__(self, patience=20, min_delta=1e-4, mode="min"):
        self.patience = patience
        self.min_delta = min_delta
        self.mode = mode
        self.counter = 0
        self.best_score = None
        self.early_stop = False

    def __call__(self, score):
        if self.best_score is None:
            self.best_score = score
            return False

        if self.mode == "min":
            improved = score < (self.best_score - self.min_delta)
        else:
            improved = score > (self.best_score + self.min_delta)

        if improved:
            self.best_score = score
            self.counter = 0
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True

        return self.early_stop


class EstimationStdMonitor:
    """Monitor estimation spread over a rolling window of samples."""

    def __init__(self, window_size=1000):
        self.estimation = deque(maxlen=window_size)

    def update(self, pred):
        """Append a batch of detached estimation."""
        if isinstance(pred, torch.Tensor):
            pred = pred.detach().cpu().numpy()
        self.estimation.extend(pred.flatten())

    def get_std(self):
        """Return zero until two samples are available."""
        if len(self.estimation) > 1:
            return np.std(self.estimation)
        return 0.0

    def is_collapsed(self, threshold=0.01):
        """Check whether the estimation spread is below the threshold."""
        return self.get_std() < threshold
