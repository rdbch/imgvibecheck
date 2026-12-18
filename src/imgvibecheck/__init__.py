"""imgvibecheck - fast image complexity metrics on numpy, torch and jax."""

from .api import (
    DatasetStats,
    Delentropy,
    EdgeDensity,
    Entropy,
    Laplacian,
    delentropy,
    describe,
    edge_density,
    entropy,
    laplacian,
    list_metrics,
    maps,
    set_torch_compile,
)
from .backends import available_backends, list_backends

__version__ = "0.1.0"

__all__ = [
    "DatasetStats",
    "Delentropy",
    "EdgeDensity",
    "Entropy",
    "Laplacian",
    "available_backends",
    "delentropy",
    "describe",
    "edge_density",
    "entropy",
    "laplacian",
    "list_backends",
    "list_metrics",
    "maps",
    "set_torch_compile",
]
