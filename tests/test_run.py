"""End to end test: the template trains the toy example from a config."""

from mlproject.config import load_config
from mlproject.run import main, run_from_config


def test_run_from_config_classification():
    cfg = load_config(
        overrides=[
            "task=classification",
            "train.epochs=30",
            "data.n_samples=300",
            "log.every=0",
        ]
    )
    result = run_from_config(cfg)
    assert result.epochs_run == 30
    # better than three class chance
    assert result.best_val_metric > 0.6


def test_run_default_config_file():
    cfg = load_config(overrides=["log.every=0"])
    result = run_from_config(cfg)
    assert result.history[-1]["train_loss"] < result.history[0]["train_loss"]


def test_main_cli_path_with_overrides():
    # exercise the argv parsing path without touching a real file
    result = main(["task=classification", "train.epochs=15", "log.every=0"])
    assert result.epochs_run == 15


def test_run_regression_task():
    cfg = load_config(
        overrides=[
            "task=regression",
            "model.name=linear",
            "data.n_features=6",
            "train.epochs=50",
            "log.every=0",
        ]
    )
    result = run_from_config(cfg)
    assert result.best_val_metric < result.history[0]["val_metric"]
