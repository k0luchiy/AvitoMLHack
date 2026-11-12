"""Name -> class registry, so configs can say `type="lgbm_ranker"` instead of importing code."""
from typing import Any, Callable


class Registry:
    def __init__(self, name: str):
        self.name = name
        self._items: dict[str, Callable] = {}

    def register(self, name: str | None = None) -> Callable:
        def decorator(obj: Callable) -> Callable:
            key = name or obj.__name__
            if key in self._items:
                raise KeyError(f"{key} is already registered in {self.name}")
            self._items[key] = obj
            return obj

        return decorator

    def get(self, name: str) -> Callable:
        if name not in self._items:
            raise KeyError(f"Unknown {self.name} '{name}'. Known: {sorted(self._items)}")
        return self._items[name]

    def build(self, cfg: dict, **kwargs: Any) -> Any:
        cfg = dict(cfg)
        return self.get(cfg.pop("type"))(**cfg, **kwargs)

    def __contains__(self, name: str) -> bool:
        return name in self._items

    def __repr__(self) -> str:
        return f"Registry({self.name}: {sorted(self._items)})"


MODELS = Registry("model")
LOSSES = Registry("loss")
HOOKS = Registry("hook")
FEATURES = Registry("feature block")
