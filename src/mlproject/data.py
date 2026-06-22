"""Toy datasets.

These builders return small, deterministic tensors so the template trains in
seconds and tests stay offline. The classification builder makes linearly
separable clusters, one per class, so a simple model can reach high accuracy.
The regression builder makes a noisy linear target.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch.utils.data import DataLoader, TensorDataset


@dataclass
class Splits:
    """A train and validation pair of data loaders."""

    train: DataLoader
    val: DataLoader
    input_dim: int
    output_dim: int


def _generator(seed: int) -> torch.Generator:
    g = torch.Generator()
    g.manual_seed(int(seed))
    return g


def make_classification_dataset(
    n_samples: int = 256,
    n_features: int = 8,
    n_classes: int = 3,
    seed: int = 0,
    separation: float = 3.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build a clustered classification problem.

    Each class is a Gaussian blob centered at a random point. The blobs are
    pushed apart by ``separation`` so the classes are easy but not trivial.
    Returns features of shape ``(n_samples, n_features)`` and integer labels.
    """
    if n_classes < 2:
        raise ValueError("n_classes must be at least 2")
    g = _generator(seed)
    centers = torch.randn(n_classes, n_features, generator=g) * separation
    labels = torch.randint(0, n_classes, (n_samples,), generator=g)
    noise = torch.randn(n_samples, n_features, generator=g)
    features = centers[labels] + noise
    return features.float(), labels.long()


def make_regression_dataset(
    n_samples: int = 256,
    n_features: int = 8,
    seed: int = 0,
    noise: float = 0.1,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build a noisy linear regression problem.

    The target is a fixed linear combination of the features plus a bias and
    a little Gaussian noise. Returns features and a target column of shape
    ``(n_samples, 1)``.
    """
    g = _generator(seed)
    features = torch.randn(n_samples, n_features, generator=g)
    weight = torch.randn(n_features, 1, generator=g)
    bias = torch.randn(1, generator=g)
    target = features @ weight + bias + noise * torch.randn(n_samples, 1, generator=g)
    return features.float(), target.float()


def make_loaders(
    features: torch.Tensor,
    targets: torch.Tensor,
    val_fraction: float = 0.25,
    batch_size: int = 32,
    seed: int = 0,
) -> tuple[DataLoader, DataLoader]:
    """Split tensors into train and validation loaders.

    The split is deterministic for a given seed. Both loaders shuffle their
    own subset; validation shuffling does not affect metrics but keeps the
    interface uniform.
    """
    if not 0.0 <= val_fraction < 1.0:
        raise ValueError("val_fraction must be in [0, 1)")
    n = features.shape[0]
    g = _generator(seed)
    perm = torch.randperm(n, generator=g)
    n_val = int(round(n * val_fraction))
    val_idx, train_idx = perm[:n_val], perm[n_val:]

    train_ds = TensorDataset(features[train_idx], targets[train_idx])
    val_ds = TensorDataset(features[val_idx], targets[val_idx])

    loader_g = _generator(seed + 1)
    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True, generator=loader_g
    )
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)
    return train_loader, val_loader
