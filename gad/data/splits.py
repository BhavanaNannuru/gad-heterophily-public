"""Stratified train/val/test splits.

Protocol: train = `rate` of eligible nodes (per class), val = same size as train
(per class), test = all remaining eligible nodes. Splits are deterministic given
(dataset, rate, seed), saved to disk once and reused by every model.
"""
from pathlib import Path

import numpy as np
import torch

from gad.config import SPLIT_DIR
from gad.utils import rate_tag


def make_split(y: torch.Tensor, eligible_mask: torch.Tensor, rate: float, seed: int) -> dict:
    rng = np.random.default_rng(seed)
    y_np = y.cpu().numpy()
    elig = np.where(eligible_mask.cpu().numpy())[0]
    train, val, test = [], [], []
    for c in np.unique(y_np[elig]):
        idx = elig[y_np[elig] == c]
        idx = idx[rng.permutation(len(idx))]
        k = max(1, int(round(rate * len(idx))))
        train.append(idx[:k])
        val.append(idx[k:2 * k])
        test.append(idx[2 * k:])
    as_t = lambda parts: torch.from_numpy(np.sort(np.concatenate(parts))).long()
    return {"train": as_t(train), "val": as_t(val), "test": as_t(test), "rate": rate, "seed": seed}


def split_path(dataset: str, rate: float, seed: int, root: Path = SPLIT_DIR) -> Path:
    return Path(root) / dataset / f"{rate_tag(rate)}_seed{seed}.pt"


def get_split(data, dataset: str, rate: float, seed: int, root: Path = SPLIT_DIR) -> dict:
    """Load a saved split, or create and save it."""
    p = split_path(dataset, rate, seed, root)
    if p.exists():
        return torch.load(p)
    split = make_split(data.y, data.eligible_mask, rate, seed)
    p.parent.mkdir(parents=True, exist_ok=True)
    torch.save(split, p)
    return split


def split_summary(split: dict, y: torch.Tensor) -> dict:
    out = {}
    for part in ("train", "val", "test"):
        idx = split[part]
        out[part] = {"n": int(len(idx)), "n_anom": int(y[idx].sum())}
    return out
