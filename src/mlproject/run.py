"""End to end run entrypoint.

:func:`run_from_config` reads a config, builds the toy dataset, model, and
trainer, then runs the loop and returns the result. The ``__main__`` block
lets you train from the command line::

    python -m mlproject.run --config configs/default.yaml optim.lr=0.01
"""

from __future__ import annotations

import argparse
from typing import Iterable

from .config import Config, load_config
from .data import (
    make_classification_dataset,
    make_loaders,
    make_regression_dataset,
)
from .logging_utils import get_logger
from .models import build_model
from .trainer import Trainer, TrainResult, set_seed


def run_from_config(cfg: Config) -> TrainResult:
    """Build everything from ``cfg`` and run training to completion."""
    logger = get_logger("mlproject", level=cfg.log.get("level", "INFO"))
    set_seed(cfg.get("seed", 0))

    task = cfg.get("task", "classification")
    data_cfg = cfg.data

    if task == "classification":
        features, targets = make_classification_dataset(
            n_samples=data_cfg.get("n_samples", 256),
            n_features=data_cfg.get("n_features", 8),
            n_classes=data_cfg.get("n_classes", 3),
            seed=cfg.get("seed", 0),
        )
        output_dim = int(data_cfg.get("n_classes", 3))
    elif task == "regression":
        features, targets = make_regression_dataset(
            n_samples=data_cfg.get("n_samples", 256),
            n_features=data_cfg.get("n_features", 8),
            seed=cfg.get("seed", 0),
        )
        output_dim = 1
    else:
        raise ValueError(f"Unknown task {task!r}")

    input_dim = int(data_cfg.get("n_features", features.shape[1]))

    train_loader, val_loader = make_loaders(
        features,
        targets,
        val_fraction=data_cfg.get("val_fraction", 0.25),
        batch_size=cfg.train.get("batch_size", 32),
        seed=cfg.get("seed", 0),
    )

    model = build_model(cfg.model, input_dim=input_dim, output_dim=output_dim)
    logger.info(
        "built %s model for %s with input_dim=%d output_dim=%d",
        cfg.model.get("name", "mlp"),
        task,
        input_dim,
        output_dim,
    )

    trainer = Trainer(
        model,
        task=task,
        lr=cfg.optim.get("lr", 0.05),
        weight_decay=cfg.optim.get("weight_decay", 0.0),
        log_every=cfg.log.get("every", 5),
        logger=logger,
    )
    return trainer.fit(train_loader, val_loader, epochs=cfg.train.get("epochs", 20))


def main(argv: Iterable[str] | None = None) -> TrainResult:
    parser = argparse.ArgumentParser(description="Train the toy template model.")
    parser.add_argument("--config", default=None, help="Path to a YAML config file.")
    parser.add_argument(
        "overrides",
        nargs="*",
        help="Dotted overrides such as optim.lr=0.01 train.epochs=10.",
    )
    args = parser.parse_args(list(argv) if argv is not None else None)

    cfg = load_config(path=args.config, overrides=args.overrides)
    result = run_from_config(cfg)
    get_logger("mlproject").info(
        "done | epochs=%d | best_val_metric=%.4f | final_train_loss=%.4f",
        result.epochs_run,
        result.best_val_metric,
        result.final_train_loss,
    )
    return result


if __name__ == "__main__":  # pragma: no cover
    main()
