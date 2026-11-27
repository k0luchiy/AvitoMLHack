"""Listwise losses for neural rankers (require the `nn` extra: torch)."""
try:
    from .listwise import (
        HybridListwiseLambdaNDCG,
        LambdaNDCGLoss,
        ListMLE,
        ListwiseSoftmax,
        MaskedBCE,
    )
except ImportError:  # torch is optional; GBDT pipelines do not need it
    __all__: list[str] = []
else:
    __all__ = [
        "HybridListwiseLambdaNDCG",
        "LambdaNDCGLoss",
        "ListMLE",
        "ListwiseSoftmax",
        "MaskedBCE",
    ]
