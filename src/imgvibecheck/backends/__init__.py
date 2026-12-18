"""Backend discovery and lazy loading. Optional frameworks are imported only when first used."""

from __future__ import annotations

import importlib
import importlib.util
import os
from functools import cache
from types import ModuleType

ENV_BACKEND = "IMGVIBECHECK_BACKEND"

# backend name -> framework package it needs
_FRAMEWORKS = {"numpy": "numpy", "torch": "torch", "jax": "jax"}

_torch_compile = False  # read by the torch backend on every call; storing it here keeps torch unimported


def set_torch_compile(enabled: bool) -> None:
    """Run the torch backend's tensor pipelines through ``torch.compile`` (off by default).

    The gray conversion, the blur and the per-metric score and map math are compiled on
    first use for each shape and parameter set (seconds), then reused. Data-dependent steps
    (histogram method choice, row chunking) stay eager. CUDA and CPU only: MPS runs eagerly,
    and a device where compilation fails falls back to eager with a one-time warning.
    Results agree with the eager ones to float32 rounding.
    """
    if not isinstance(enabled, bool):
        raise TypeError(f"set_torch_compile expects True or False, got {enabled!r}")
    global _torch_compile
    _torch_compile = enabled


def torch_compile_enabled() -> bool:
    return _torch_compile


def list_backends() -> list[str]:
    """All backends known to imgvibecheck, installed or not."""
    return list(_FRAMEWORKS)


@cache
def _installed(name: str) -> bool:
    return importlib.util.find_spec(_FRAMEWORKS[name]) is not None


def available_backends() -> list[str]:
    """Backends whose framework is installed (checked without importing it)."""
    return [name for name in _FRAMEWORKS if _installed(name)]


def load(name: str) -> ModuleType:
    """Import and return the ``imgvibecheck.backends.<name>`` package."""
    if name not in _FRAMEWORKS:
        raise ValueError(f"unknown backend {name!r}; choose from {list_backends()} or 'auto'")
    if not _installed(name):
        raise ImportError(f"backend {name!r} requires {_FRAMEWORKS[name]!r}: pip install imgvibecheck[{name}]")
    return importlib.import_module(f"imgvibecheck.backends.{name}")


@cache
def _default_backend() -> str:
    env = os.environ.get(ENV_BACKEND)
    if env and env != "auto":
        return env
    for name in ("torch", "jax"):
        if _installed(name) and load(name).has_accelerator():
            return name
    return "numpy"


def resolve(name: str = "auto", input_kind: str | None = None) -> str:
    """Resolve ``"auto"`` to a concrete backend name.

    Tensors stay in their own framework (no copies); everything else goes to a
    GPU backend if one is installed and usable, NumPy otherwise.
    """
    if name == "auto":
        return input_kind if input_kind in ("torch", "jax") else _default_backend()
    return name
