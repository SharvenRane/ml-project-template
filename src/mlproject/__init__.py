"""A small, reusable machine learning project template.

The package gives you a config system, a toy dataset, a couple of simple
models, a training loop, and logging utilities. Everything runs on CPU and
trains in seconds so the template is easy to copy and adapt.
"""

from .config import Config, load_config, merge_overrides
from .data import make_classification_dataset, make_regression_dataset
from .models import LinearClassifier, MLP
from .trainer import Trainer, TrainResult
from .logging_utils import get_logger

__all__ = [
    "Config",
    "load_config",
    "merge_overrides",
    "make_classification_dataset",
    "make_regression_dataset",
    "LinearClassifier",
    "MLP",
    "Trainer",
    "TrainResult",
    "get_logger",
]

__version__ = "0.1.0"
