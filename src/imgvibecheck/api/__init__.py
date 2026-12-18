"""Public API: validates arguments and dispatches to the backends."""

from __future__ import annotations

from .. import backends, registry
from ..backends import set_torch_compile
from . import maps
from .classes import Delentropy, EdgeDensity, Entropy, Laplacian
from .dataset import DatasetStats, describe
from .scores import delentropy, edge_density, entropy, laplacian


def list_metrics(backend: str | None = None) -> list[str]:
    """Metric names implemented by ``backend`` (default: numpy)."""
    backend = backend or "numpy"
    backends.load(backend)
    return registry.metrics(backend)


__all__ = [
    "DatasetStats",
    "Delentropy",
    "EdgeDensity",
    "Entropy",
    "Laplacian",
    "delentropy",
    "describe",
    "edge_density",
    "entropy",
    "laplacian",
    "list_metrics",
    "maps",
    "set_torch_compile",
]
