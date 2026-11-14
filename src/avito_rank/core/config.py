"""Python configs with inheritance.

A config file is plain Python. Every top-level name that does not start with "_"
and is not a module/function/class becomes a config key. `_base_` lists parent
configs (paths relative to the file); dicts are merged recursively, the child wins.
Set `_delete_=True` inside a dict to replace the parent's dict instead of merging.

    _base_ = ["../_base_/data.py", "../_base_/lgbm.py"]
    experiment = dict(id="E-20261113-lgb-hist-v1", seed=42)
    model = dict(params=dict(learning_rate=0.05))
"""
import copy
import json
import runpy
import types
from pathlib import Path
from typing import Any


class Config(dict):
    """dict with attribute access; nested dicts are Configs too."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        for key, value in self.items():
            if isinstance(value, dict) and not isinstance(value, Config):
                self[key] = Config(value)

    def __getattr__(self, name: str) -> Any:
        try:
            return self[name]
        except KeyError as error:
            raise AttributeError(name) from error

    def __setattr__(self, name: str, value: Any) -> None:
        self[name] = Config(value) if isinstance(value, dict) and not isinstance(value, Config) else value

    def to_dict(self) -> dict:
        return json.loads(json.dumps(self, default=str))

    def dump(self, path: Path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=2, ensure_ascii=False) + "\n")


def _merge(base: dict, child: dict) -> dict:
    out = copy.deepcopy(base)
    for key, value in child.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict) and not value.get("_delete_", False):
            out[key] = _merge(out[key], value)
        else:
            if isinstance(value, dict) and isinstance(out.get(key), dict):
                value = {k: v for k, v in value.items() if k != "_delete_"}
            # with nothing to replace yet, `_delete_` is kept so it still applies when this file is
            # itself a base of another config; load_config strips the leftovers
            out[key] = copy.deepcopy(value)
    return out


def _strip_delete(node):
    if isinstance(node, dict):
        return {k: _strip_delete(v) for k, v in node.items() if k != "_delete_"}
    if isinstance(node, list):
        return [_strip_delete(v) for v in node]
    return node


def _read(path: Path) -> dict:
    namespace = runpy.run_path(str(path))
    skip = (types.ModuleType, types.FunctionType, type)
    raw = {k: v for k, v in namespace.items() if not k.startswith("_") and not isinstance(v, skip)}
    bases = namespace.get("_base_", [])
    if isinstance(bases, str):
        bases = [bases]
    merged: dict = {}
    for base in bases:
        merged = _merge(merged, _read((path.parent / base).resolve()))
    return _merge(merged, raw)


def load_config(path: str | Path, overrides: list[str] | None = None) -> Config:
    """Load a config file and apply CLI overrides like `model.params.learning_rate=0.1`."""
    path = Path(path).resolve()
    cfg = _strip_delete(_read(path))
    for item in overrides or []:
        key, value = item.split("=", 1)
        node = cfg
        *parents, leaf = key.split(".")
        for part in parents:
            node = node.setdefault(part, {})
        try:
            node[leaf] = json.loads(value)
        except json.JSONDecodeError:
            node[leaf] = value
    cfg = Config(cfg)
    cfg["_path"] = str(path)
    return cfg
