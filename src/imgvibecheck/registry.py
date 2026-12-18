"""Registry of the metric implementations each backend provides: one table, (metric, backend) -> MetricImpl.

Backend modules themselves are found by ``backends.load(name)``."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable


@dataclass(frozen=True)
class MetricImpl:
    """One metric on one backend: a global score, a windowed map, and whether it works on a histogram."""

    score: Callable[..., Any]
    get_map: Callable[..., Any]
    histogram: bool


_IMPLS: dict[tuple[str, str], MetricImpl] = {}  # (metric, backend) -> implementation, in registration order


def register_metric(
    metric: str, backend: str, *, score: Callable[..., Any], get_map: Callable[..., Any], histogram: bool
) -> None:
    _IMPLS[(metric, backend)] = MetricImpl(score, get_map, histogram)


def get_impl(metric: str, backend: str) -> MetricImpl:
    try:
        return _IMPLS[(metric, backend)]
    except KeyError:
        raise ValueError(f"metric {metric!r} is not supported by the {backend!r} backend") from None


def metrics(backend: str | None = None) -> list[str]:
    """Metric names in registration order, optionally only those a backend implements."""
    names: list[str] = []
    for metric, impl_backend in _IMPLS:
        if (backend is None or impl_backend == backend) and metric not in names:
            names.append(metric)
    return names
