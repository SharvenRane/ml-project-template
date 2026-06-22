# ml-project-template

A small, reusable starting point for a machine learning project. It gives you a clean package layout, a config system you can override from the command line, a couple of tiny models, a training loop, and logging. Everything runs on CPU and trains in a second or two, so you can clone it, swap in your own data and model, and keep the surrounding structure.

This is a working example, not empty scaffolding. The training loop really learns the toy task, and the test suite checks that behavior rather than just that the code imports.

## Layout

```
ml-project-template/
  src/mlproject/
    config.py          config loading, defaults, dotted overrides
    data.py            toy classification and regression datasets
    models.py          LinearClassifier, MLP, and a build_model factory
    trainer.py         the epoch loop, metrics, and TrainResult history
    logging_utils.py   one consistent named logger
    run.py             wires config to data, model, trainer, and a CLI
  configs/
    default.yaml       toy classification settings
    regression.yaml    a regression variant
  tests/               pytest behavior tests
  requirements.txt
  pyproject.toml
```

## Install

The package uses a `src` layout. Point Python at `src` either by installing the package or by setting `PYTHONPATH`.

```
pip install -r requirements.txt
pip install -e .          # optional, makes "import mlproject" work anywhere
```

## Train the toy example

From a config file, with optional dotted overrides:

```
PYTHONPATH=src python -m mlproject.run --config configs/default.yaml optim.lr=0.03 train.epochs=15
```

On a recent local run that command produced a clean fit: validation accuracy reached 1.0000 by epoch 5 and the training loss fell to about 0.0000 by epoch 15. The classes in the toy dataset are well separated Gaussian blobs, so a small MLP learns them quickly. Your own data will not look like this, which is the point: the template is the part you keep.

You can also call it from Python:

```python
from mlproject.config import load_config
from mlproject.run import run_from_config

cfg = load_config("configs/default.yaml", overrides=["train.epochs=30"])
result = run_from_config(cfg)
print(result.best_val_metric, result.final_train_loss)
```

## The config system

A config is a nested dictionary with sensible defaults baked in. `load_config` layers three sources in order: the built in defaults, then a YAML file if you pass one, then any dotted overrides. Later layers win.

Overrides use a `key.path=value` syntax and the value is typed for you. `optim.lr=0.01` becomes a float, `train.epochs=7` becomes an int, `model.hidden_sizes=[16,8]` becomes a list, and `task=regression` stays a string.

```python
from mlproject.config import load_config

cfg = load_config(overrides=["optim.lr=0.01", "model.hidden_sizes=[16,8]"])
cfg.optim.lr          # 0.01, reached by attribute access
cfg["model"]["name"]  # also works as a plain mapping
```

The returned `Config` is read only so a run cannot quietly mutate its own settings. Use `cfg.to_dict()` when you need a plain dictionary to copy or serialize.

## Tasks and models

Two tasks ship with the template. Classification uses cross entropy and reports accuracy. Regression uses mean squared error. The model factory reads the `model` block of the config: `name: linear` builds a single linear layer and `name: mlp` builds a multilayer perceptron with the hidden sizes you give it. An MLP with no hidden layers is just a linear layer, so the two share one code path.

## Tests

```
PYTHONPATH=src python -m pytest tests/ -q
```

The suite covers config loading and override typing, dataset shapes and determinism, model output shapes and gradient flow, and the trainer itself. The trainer tests are behavior checks: classification loss must fall over training, validation accuracy on the separated blobs must clear chance by a wide margin, and a linear model must drive regression error down on a linear target. There are no downloads and no API keys, and every run is seeded so results repeat.

## Making it yours

Swap `make_classification_dataset` for your own dataset that returns features and targets, point `build_model` at your architecture, and adjust the config defaults. The trainer, logging, and config plumbing stay the same.
