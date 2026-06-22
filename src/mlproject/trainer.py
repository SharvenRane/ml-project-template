"""Training loop.

The :class:`Trainer` ties a model, a loss, and an optimizer together and runs
a plain epoch loop over a training loader, evaluating on a validation loader.
It supports both classification (cross entropy, accuracy) and regression
(mean squared error). Results come back as a :class:`TrainResult` with the
per epoch history so callers can assert on the learning curve.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

import torch
from torch import nn
from torch.utils.data import DataLoader

from .logging_utils import get_logger

Task = Literal["classification", "regression"]


@dataclass
class TrainResult:
    """Outcome of a training run.

    ``history`` holds one dict per epoch with the keys ``train_loss``,
    ``val_loss``, and ``val_metric``. For classification the metric is
    accuracy in [0, 1]; for regression it is the validation mean squared
    error, which equals ``val_loss``.
    """

    history: list[dict[str, float]] = field(default_factory=list)
    best_val_metric: float = 0.0
    final_train_loss: float = 0.0

    @property
    def epochs_run(self) -> int:
        return len(self.history)


def set_seed(seed: int) -> None:
    """Seed Python, NumPy free torch RNGs for reproducible runs."""
    torch.manual_seed(int(seed))


class Trainer:
    def __init__(
        self,
        model: nn.Module,
        task: Task = "classification",
        lr: float = 0.05,
        weight_decay: float = 0.0,
        log_every: int = 5,
        logger=None,
    ):
        if task not in ("classification", "regression"):
            raise ValueError(f"Unknown task {task!r}")
        self.model = model
        self.task = task
        self.log_every = int(log_every)
        self.logger = logger or get_logger("mlproject.trainer")
        self.optimizer = torch.optim.Adam(
            model.parameters(), lr=lr, weight_decay=weight_decay
        )
        self.loss_fn: nn.Module = (
            nn.CrossEntropyLoss() if task == "classification" else nn.MSELoss()
        )

    # Metrics ------------------------------------------------------------
    def _metric(self, logits: torch.Tensor, targets: torch.Tensor) -> float:
        if self.task == "classification":
            preds = logits.argmax(dim=1)
            return (preds == targets).float().mean().item()
        return self.loss_fn(logits, targets).item()

    # Loop ---------------------------------------------------------------
    def _run_epoch(self, loader: DataLoader, train: bool) -> tuple[float, float]:
        self.model.train(train)
        total_loss = 0.0
        total_metric = 0.0
        total_n = 0
        context = torch.enable_grad() if train else torch.no_grad()
        with context:
            for features, targets in loader:
                out = self.model(features)
                loss = self.loss_fn(out, targets)
                if train:
                    self.optimizer.zero_grad()
                    loss.backward()
                    self.optimizer.step()
                batch_n = features.shape[0]
                total_loss += loss.item() * batch_n
                total_metric += self._metric(out, targets) * batch_n
                total_n += batch_n
        if total_n == 0:
            return 0.0, 0.0
        return total_loss / total_n, total_metric / total_n

    def fit(
        self,
        train_loader: DataLoader,
        val_loader: DataLoader,
        epochs: int = 20,
    ) -> TrainResult:
        """Train for ``epochs`` and return the history.

        For classification the best metric is the highest validation accuracy.
        For regression it is the lowest validation mean squared error.
        """
        result = TrainResult()
        better = max if self.task == "classification" else min
        best = -float("inf") if self.task == "classification" else float("inf")

        for epoch in range(1, int(epochs) + 1):
            train_loss, _ = self._run_epoch(train_loader, train=True)
            val_loss, val_metric = self._run_epoch(val_loader, train=False)
            result.history.append(
                {
                    "train_loss": train_loss,
                    "val_loss": val_loss,
                    "val_metric": val_metric,
                }
            )
            best = better(best, val_metric)
            if self.log_every and (epoch % self.log_every == 0 or epoch == 1):
                self.logger.info(
                    "epoch %d | train_loss %.4f | val_loss %.4f | val_metric %.4f",
                    epoch,
                    train_loss,
                    val_loss,
                    val_metric,
                )

        result.best_val_metric = best
        result.final_train_loss = result.history[-1]["train_loss"] if result.history else 0.0
        return result
