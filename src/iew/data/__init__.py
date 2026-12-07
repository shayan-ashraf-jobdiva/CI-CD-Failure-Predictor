"""Data layer. Names are imported lazily so ``python -m iew.data.build`` runs cleanly."""
from __future__ import annotations

__all__ = ["build_dataset", "load_manifest", "load_split"]


def __getattr__(name: str):
    if name in __all__:
        from . import build

        return getattr(build, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
