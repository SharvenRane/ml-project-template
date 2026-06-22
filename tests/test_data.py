"""Tests for the toy datasets and loader splitting."""

import torch

from mlproject.data import (
    make_classification_dataset,
    make_loaders,
    make_regression_dataset,
)


def test_classification_shapes_and_labels():
    x, y = make_classification_dataset(n_samples=64, n_features=5, n_classes=4, seed=0)
    assert x.shape == (64, 5)
    assert y.shape == (64,)
    assert y.dtype == torch.long
    assert int(y.min()) >= 0
    assert int(y.max()) <= 3


def test_classification_is_deterministic():
    a_x, a_y = make_classification_dataset(seed=7)
    b_x, b_y = make_classification_dataset(seed=7)
    assert torch.allclose(a_x, b_x)
    assert torch.equal(a_y, b_y)


def test_different_seeds_differ():
    a_x, _ = make_classification_dataset(seed=1)
    b_x, _ = make_classification_dataset(seed=2)
    assert not torch.allclose(a_x, b_x)


def test_regression_shapes():
    x, y = make_regression_dataset(n_samples=40, n_features=3, seed=0)
    assert x.shape == (40, 3)
    assert y.shape == (40, 1)
    assert y.dtype == torch.float32


def test_loaders_split_sizes_and_no_overlap():
    x, y = make_classification_dataset(n_samples=100, n_features=4, n_classes=2, seed=0)
    train_loader, val_loader = make_loaders(
        x, y, val_fraction=0.25, batch_size=16, seed=0
    )
    n_train = sum(b[0].shape[0] for b in train_loader)
    n_val = sum(b[0].shape[0] for b in val_loader)
    assert n_train + n_val == 100
    assert n_val == 25
    assert n_train == 75


def test_loader_batch_shapes_match_features():
    x, y = make_classification_dataset(n_samples=50, n_features=6, n_classes=3, seed=3)
    train_loader, _ = make_loaders(x, y, batch_size=8, seed=3)
    feats, labels = next(iter(train_loader))
    assert feats.shape[1] == 6
    assert feats.shape[0] == labels.shape[0]
