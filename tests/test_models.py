"""Tests for the models and the model factory."""

import pytest
import torch

from mlproject.models import MLP, LinearClassifier, build_model


def test_linear_output_shape():
    model = LinearClassifier(input_dim=5, output_dim=3)
    out = model(torch.randn(8, 5))
    assert out.shape == (8, 3)


def test_mlp_output_shape():
    model = MLP(input_dim=5, output_dim=2, hidden_sizes=[8, 4])
    out = model(torch.randn(7, 5))
    assert out.shape == (7, 2)


def test_mlp_with_no_hidden_layers_is_linear_in_depth():
    model = MLP(input_dim=4, output_dim=2, hidden_sizes=[])
    # one Linear, no activation
    linears = [m for m in model.net if isinstance(m, torch.nn.Linear)]
    assert len(linears) == 1
    assert model(torch.randn(3, 4)).shape == (3, 2)


def test_mlp_has_expected_layer_count():
    model = MLP(input_dim=4, output_dim=2, hidden_sizes=[8, 8])
    linears = [m for m in model.net if isinstance(m, torch.nn.Linear)]
    relus = [m for m in model.net if isinstance(m, torch.nn.ReLU)]
    assert len(linears) == 3  # in->h1, h1->h2, h2->out
    assert len(relus) == 2


def test_build_model_factory():
    lin = build_model({"name": "linear"}, input_dim=4, output_dim=2)
    assert isinstance(lin, LinearClassifier)
    mlp = build_model({"name": "MLP", "hidden_sizes": [3]}, input_dim=4, output_dim=2)
    assert isinstance(mlp, MLP)


def test_build_model_unknown_name_raises():
    with pytest.raises(ValueError):
        build_model({"name": "transformer"}, input_dim=4, output_dim=2)


def test_forward_is_differentiable():
    model = MLP(input_dim=3, output_dim=2, hidden_sizes=[4])
    out = model(torch.randn(5, 3))
    out.sum().backward()
    grads = [p.grad for p in model.parameters()]
    assert all(g is not None for g in grads)
    assert any(g.abs().sum() > 0 for g in grads)
