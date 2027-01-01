"""Load data."""

from pathlib import Path
import numpy as np
import pickle
import json
import torch
from torch.utils.data import DataLoader, TensorDataset
from sklearn.preprocessing import StandardScaler, MinMaxScaler

def load_pickle_data(file_path):
    with open(file_path, 'rb') as f:
        data = pickle.load(f)
    return data


def load_target_labels(path, split="test"):
    path = Path(path)
    labels = load_pickle_data(path / "evaluation_labels" / f"target_{split}.pkl")
    return labels


def zeros_from_spec(spec):
    kind = spec["kind"]
    if kind in ("list", "tuple"):
        items = [zeros_from_spec(x) for x in spec["items"]]
        return tuple(items) if kind == "tuple" else items

    if kind == "numpy":
        return np.zeros(spec["shape"], dtype=spec["dtype"])
    dtype = getattr(torch, spec["dtype"].split(".")[-1])

    return torch.zeros(spec["shape"], dtype=dtype)


def load_arrays(path, splits=("train", "valid", "test"), with_labels=False):
    path = Path(path)
    # read data config
    with open(path / "manifest.json", "r", encoding="utf-8") as f:
        cfg = json.load(f)

    tag = cfg["tag"]
    data_arrays = {}
    for split in splits:
        folder = path / ("test_inputs" if split == "test" else "development")
        src_name = f"{split}_data_arrays"
        tgt_name = f"tgt_{tag}_{split}_data_arrays"

        # load source domain input data
        data_arrays[src_name] = load_pickle_data(folder / f"source_{split}.pkl")
        # load target domain input data
        cycle_data, cond_data = load_pickle_data(folder / f"target_{split}.pkl")
        # whether to load target domain true labels
        if with_labels:
            labels = load_pickle_data(path / "evaluation_labels" / f"target_{split}.pkl")
        else:
            labels = zeros_from_spec(cfg["arrays"][tgt_name][2])

        data_arrays[tgt_name] = [cycle_data, cond_data, labels]

    return data_arrays


def create_dataloader(data_arrays, batch_size, shuffle, drop_last=True):
    tensors = [torch.Tensor(arr) for arr in data_arrays]
    dataset = TensorDataset(*tensors)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, drop_last=drop_last)
    return loader



class SohRangeScaler:
    """
    Normalizaiton for SOH, mapping the range [0.8, 1.0] to [-1, 1].
    Assumes the SOH feature is located in the first column of the input data.
    """
    def __init__(self, soh_min=0.8, soh_max=1.0):
        self.soh_min = soh_min
        self.soh_max = soh_max
        self.soh_mean = (soh_min + soh_max) / 2
        self.soh_range_half = (soh_max - soh_min) / 2
        
    def fit(self, X):
        return self
    
    def transform(self, X):
        """
        Normalize the input data X.   SOH normalization: (SOH - 0.9) / 0.1
        """
        X_norm = X.copy()        
        X_norm[:, 0] = (X_norm[:, 0] - self.soh_mean) / self.soh_range_half        
        return X_norm
    
    def inverse_transform(self, X_norm):
        """
        Inverse normalization, mapping [-1, 1] back to [0.8, 1.0].
        """
        X = X_norm.copy()
        # y = y_norm * 0.1 + 0.9
        X[:, 0] = X[:, 0] * self.soh_range_half + self.soh_mean
        return X
    
