"""Tests for the config system: loading, defaults, and overrides."""

import pytest

from mlproject.config import (
    DEFAULT_CONFIG,
    Config,
    load_config,
    merge_overrides,
)


def test_defaults_load_without_a_file():
    cfg = load_config()
    assert cfg.task == "classification"
    assert cfg.optim.lr == DEFAULT_CONFIG["optim"]["lr"]
    assert cfg.model.name == "mlp"


def test_attribute_and_item_access_agree():
    cfg = load_config()
    assert cfg.optim.lr == cfg["optim"]["lr"]
    assert cfg.data.n_classes == cfg["data"]["n_classes"]


def test_config_is_read_only():
    cfg = load_config()
    with pytest.raises(AttributeError):
        cfg.seed = 5


def test_missing_key_raises_attribute_error():
    cfg = load_config()
    with pytest.raises(AttributeError):
        _ = cfg.nope


def test_yaml_overrides_defaults(tmp_path):
    path = tmp_path / "c.yaml"
    path.write_text(
        "task: regression\noptim:\n  lr: 0.001\n",
        encoding="utf-8",
    )
    cfg = load_config(path)
    # value present in the file wins
    assert cfg.task == "regression"
    assert cfg.optim.lr == 0.001
    # nested keys not in the file keep their default
    assert cfg.optim.weight_decay == DEFAULT_CONFIG["optim"]["weight_decay"]
    # untouched top level keys survive
    assert cfg.data.n_features == DEFAULT_CONFIG["data"]["n_features"]


def test_dotted_overrides_apply_in_order():
    cfg = load_config(overrides=["optim.lr=0.5", "train.epochs=3"])
    assert cfg.optim.lr == 0.5
    assert cfg.train.epochs == 3


def test_override_type_coercion():
    merged = merge_overrides(
        DEFAULT_CONFIG,
        [
            "optim.lr=0.01",          # float
            "train.epochs=7",         # int
            "model.hidden_sizes=[4,2]",  # list
            "log.level=DEBUG",        # string stays a string
            "train.shuffle=true",     # bool
        ],
    )
    assert merged["optim"]["lr"] == 0.01
    assert isinstance(merged["optim"]["lr"], float)
    assert merged["train"]["epochs"] == 7
    assert isinstance(merged["train"]["epochs"], int)
    assert merged["model"]["hidden_sizes"] == [4, 2]
    assert merged["log"]["level"] == "DEBUG"
    assert merged["train"]["shuffle"] is True


def test_override_creates_nested_paths():
    merged = merge_overrides({}, ["a.b.c=1"])
    assert merged["a"]["b"]["c"] == 1


def test_override_without_equals_raises():
    with pytest.raises(ValueError):
        merge_overrides(DEFAULT_CONFIG, ["optim.lr"])


def test_overrides_do_not_mutate_base():
    base = {"optim": {"lr": 0.05}}
    merge_overrides(base, ["optim.lr=0.9"])
    assert base["optim"]["lr"] == 0.05


def test_to_dict_round_trips():
    cfg = load_config()
    d = cfg.to_dict()
    assert isinstance(d, dict)
    assert Config(d) == cfg
    # mutating the returned dict must not touch the config
    d["seed"] = 999
    assert cfg.seed != 999


def test_layering_order_file_then_overrides(tmp_path):
    path = tmp_path / "c.yaml"
    path.write_text("optim:\n  lr: 0.2\n", encoding="utf-8")
    cfg = load_config(path, overrides=["optim.lr=0.9"])
    assert cfg.optim.lr == 0.9  # override beats the file
