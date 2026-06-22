"""Models.

Two small networks cover the toy tasks. :class:`LinearClassifier` is a single
linear layer for the simplest case. :class:`MLP` stacks hidden layers with
ReLU and works for both classification and regression depending on the output
size. A small factory builds a model from a config block.
"""

from __future__ import annotations

from typing import Mapping, Sequence

import torch
from torch import nn


class LinearClassifier(nn.Module):
    """A single linear layer mapping features to class logits or a value."""

    def __init__(self, input_dim: int, output_dim: int):
        super().__init__()
        self.linear = nn.Linear(input_dim, output_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear(x)


class MLP(nn.Module):
    """A multilayer perceptron with ReLU activations.

    With ``hidden_sizes=[]`` this reduces to a single linear layer, so the MLP
    is a strict generalization of :class:`LinearClassifier`.
    """

    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        hidden_sizes: Sequence[int] = (16,),
    ):
        super().__init__()
        sizes = [int(input_dim), *[int(h) for h in hidden_sizes], int(output_dim)]
        layers: list[nn.Module] = []
        for i in range(len(sizes) - 1):
            layers.append(nn.Linear(sizes[i], sizes[i + 1]))
            if i < len(sizes) - 2:
                layers.append(nn.ReLU())
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def build_model(
    model_cfg: Mapping[str, object],
    input_dim: int,
    output_dim: int,
) -> nn.Module:
    """Build a model from a config block.

    Recognized names are ``"linear"`` and ``"mlp"``. The lookup is case
    insensitive. An unknown name raises a clear error.
    """
    name = str(model_cfg.get("name", "mlp")).lower()
    if name == "linear":
        return LinearClassifier(input_dim, output_dim)
    if name == "mlp":
        hidden = model_cfg.get("hidden_sizes", [16])
        return MLP(input_dim, output_dim, hidden_sizes=list(hidden))
    raise ValueError(f"Unknown model name {name!r}. Use 'linear' or 'mlp'.")
