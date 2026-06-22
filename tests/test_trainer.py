"""Behavior tests for the trainer: it must actually learn on the toy data."""

import pytest

from mlproject.data import (
    make_classification_dataset,
    make_loaders,
    make_regression_dataset,
)
from mlproject.models import MLP, LinearClassifier
from mlproject.trainer import Trainer, set_seed


def _clf_loaders(seed=0):
    x, y = make_classification_dataset(
        n_samples=300, n_features=8, n_classes=3, seed=seed, separation=4.0
    )
    return make_loaders(x, y, val_fraction=0.25, batch_size=32, seed=seed)


def test_classification_loss_decreases():
    set_seed(0)
    train_loader, val_loader = _clf_loaders()
    model = MLP(input_dim=8, output_dim=3, hidden_sizes=[16])
    trainer = Trainer(model, task="classification", lr=0.05, log_every=0)
    result = trainer.fit(train_loader, val_loader, epochs=30)
    first = result.history[0]["train_loss"]
    last = result.history[-1]["train_loss"]
    assert last < first


def test_classification_reaches_high_accuracy():
    set_seed(0)
    train_loader, val_loader = _clf_loaders()
    model = MLP(input_dim=8, output_dim=3, hidden_sizes=[16])
    trainer = Trainer(model, task="classification", lr=0.05, log_every=0)
    result = trainer.fit(train_loader, val_loader, epochs=40)
    # well separated blobs: a small MLP should clear chance (~0.33) by a lot
    assert result.best_val_metric > 0.8


def test_history_length_matches_epochs():
    set_seed(1)
    train_loader, val_loader = _clf_loaders(seed=1)
    model = LinearClassifier(input_dim=8, output_dim=3)
    trainer = Trainer(model, task="classification", lr=0.05, log_every=0)
    result = trainer.fit(train_loader, val_loader, epochs=12)
    assert result.epochs_run == 12
    assert len(result.history) == 12


def test_regression_mse_decreases():
    set_seed(0)
    x, y = make_regression_dataset(n_samples=300, n_features=6, seed=0)
    train_loader, val_loader = make_loaders(
        x, y, val_fraction=0.25, batch_size=32, seed=0
    )
    model = LinearClassifier(input_dim=6, output_dim=1)
    trainer = Trainer(model, task="regression", lr=0.05, log_every=0)
    result = trainer.fit(train_loader, val_loader, epochs=60)
    first = result.history[0]["val_metric"]
    last = result.best_val_metric
    assert last < first
    # a linear model on a linear target should fit it tightly
    assert last < 0.5


def test_unknown_task_raises():
    model = LinearClassifier(input_dim=4, output_dim=2)
    with pytest.raises(ValueError):
        Trainer(model, task="ranking")


def test_training_is_reproducible_with_seed():
    def run():
        set_seed(123)
        train_loader, val_loader = _clf_loaders(seed=5)
        set_seed(123)
        model = MLP(input_dim=8, output_dim=3, hidden_sizes=[16])
        trainer = Trainer(model, task="classification", lr=0.05, log_every=0)
        return trainer.fit(train_loader, val_loader, epochs=10).best_val_metric

    assert run() == run()
