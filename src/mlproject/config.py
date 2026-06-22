"""Configuration system.

A config is a nested dictionary that you can load from a YAML file and then
override from the command line or from code. The override syntax uses dotted
keys, for example ``optim.lr=0.01`` or ``model.hidden_sizes=[16,8]``.

The :class:`Config` wrapper lets you read nested values with attribute access
(``cfg.optim.lr``) while still behaving like a plain mapping when you need it.
"""

from __future__ import annotations

import ast
import copy
import os
from dataclasses import dataclass, field
from typing import Any, Iterable, Mapping

import yaml


# Sensible defaults so a config is usable even with an empty file.
DEFAULT_CONFIG: dict[str, Any] = {
    "seed": 0,
    "task": "classification",
    "data": {
        "n_samples": 256,
        "n_features": 8,
        "n_classes": 3,
        "val_fraction": 0.25,
    },
    "model": {
        "name": "mlp",
        "hidden_sizes": [16],
    },
    "optim": {
        "lr": 0.05,
        "weight_decay": 0.0,
    },
    "train": {
        "epochs": 20,
        "batch_size": 32,
    },
    "log": {
        "level": "INFO",
        "every": 5,
    },
}


class Config(Mapping):
    """A read friendly view over a nested config dictionary.

    Values can be reached through attribute access or item access. Nested
    dictionaries are wrapped on the fly so ``cfg.model.name`` works. The
    underlying data stays a plain dict, reachable through :meth:`to_dict`.
    """

    def __init__(self, data: Mapping[str, Any]):
        if not isinstance(data, Mapping):
            raise TypeError(f"Config expects a mapping, got {type(data)!r}")
        object.__setattr__(self, "_data", dict(data))

    # Mapping protocol ---------------------------------------------------
    def __getitem__(self, key: str) -> Any:
        value = self._data[key]
        if isinstance(value, Mapping):
            return Config(value)
        return value

    def __iter__(self):
        return iter(self._data)

    def __len__(self) -> int:
        return len(self._data)

    # Attribute access ---------------------------------------------------
    def __getattr__(self, key: str) -> Any:
        try:
            return self[key]
        except KeyError as exc:
            raise AttributeError(key) from exc

    def __setattr__(self, key: str, value: Any) -> None:
        raise AttributeError(
            "Config is read only. Build a new one with merge_overrides or to_dict."
        )

    # Helpers ------------------------------------------------------------
    def get(self, key: str, default: Any = None) -> Any:
        try:
            return self[key]
        except KeyError:
            return default

    def to_dict(self) -> dict[str, Any]:
        """Return a deep copy as a plain nested dict."""
        return copy.deepcopy(self._data)

    def __repr__(self) -> str:
        return f"Config({self._data!r})"

    def __eq__(self, other: Any) -> bool:
        if isinstance(other, Config):
            return self._data == other._data
        if isinstance(other, Mapping):
            return self._data == dict(other)
        return NotImplemented


def _deep_merge(base: dict[str, Any], extra: Mapping[str, Any]) -> dict[str, Any]:
    """Recursively merge ``extra`` into a copy of ``base``."""
    out = copy.deepcopy(base)
    for key, value in extra.items():
        if (
            key in out
            and isinstance(out[key], Mapping)
            and isinstance(value, Mapping)
        ):
            out[key] = _deep_merge(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


def _coerce_scalar(text: str) -> Any:
    """Turn a string from the command line into a typed Python value.

    ``"3"`` becomes ``3``, ``"0.1"`` becomes ``0.1``, ``"true"`` becomes
    ``True``, ``"[1,2]"`` becomes a list, and anything else stays a string.
    """
    lowered = text.strip().lower()
    if lowered in {"true", "false"}:
        return lowered == "true"
    if lowered in {"none", "null"}:
        return None
    try:
        return ast.literal_eval(text)
    except (ValueError, SyntaxError):
        return text


def _split_override(item: str) -> tuple[list[str], Any]:
    if "=" not in item:
        raise ValueError(
            f"Override {item!r} is missing '='. Use the form key.subkey=value."
        )
    dotted, raw = item.split("=", 1)
    keys = [k for k in dotted.strip().split(".") if k]
    if not keys:
        raise ValueError(f"Override {item!r} has an empty key.")
    return keys, _coerce_scalar(raw)


def merge_overrides(base: Mapping[str, Any], overrides: Iterable[str]) -> dict[str, Any]:
    """Apply a list of ``key.path=value`` strings on top of ``base``.

    Returns a new plain dict. The base mapping is not mutated.
    """
    if isinstance(base, Config):
        base = base.to_dict()
    out = copy.deepcopy(dict(base))
    for item in overrides:
        keys, value = _split_override(item)
        cursor = out
        for key in keys[:-1]:
            nxt = cursor.get(key)
            if not isinstance(nxt, dict):
                nxt = {}
                cursor[key] = nxt
            cursor = nxt
        cursor[keys[-1]] = value
    return out


def load_config(
    path: str | os.PathLike[str] | None = None,
    overrides: Iterable[str] | None = None,
    defaults: Mapping[str, Any] | None = None,
) -> Config:
    """Load a config from YAML, layered on defaults, with optional overrides.

    The merge order is defaults, then the YAML file, then the dotted
    overrides. Any layer may be omitted.
    """
    base = copy.deepcopy(DEFAULT_CONFIG if defaults is None else dict(defaults))

    if path is not None:
        with open(path, "r", encoding="utf-8") as handle:
            loaded = yaml.safe_load(handle) or {}
        if not isinstance(loaded, Mapping):
            raise ValueError(f"Config file {path} must contain a mapping at the top level.")
        base = _deep_merge(base, loaded)

    if overrides:
        base = merge_overrides(base, overrides)

    return Config(base)
