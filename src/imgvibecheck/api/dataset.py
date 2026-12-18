"""Statistics over sets of images."""

from __future__ import annotations

import os
from collections import deque
from collections.abc import Callable, Iterable, Mapping
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np

from .. import backends
from ..inputs import array_kind, foreign_to_numpy
from . import scores as score_functions
from .classes import SCORE_FUNCTIONS, _Metric


@dataclass
class DatasetStats:
    metric: str
    params: dict[str, Any]
    count: int
    mean: float
    std: float
    min: float
    max: float
    median: float
    per_image: dict[str, float] = field(repr=False)
    blur: float | None = None
    blur_ksize: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def __str__(self) -> str:
        return (
            f"{self.metric} over {self.count} images: mean={self.mean:.4f} std={self.std:.4f} "
            f"min={self.min:.4f} median={self.median:.4f} max={self.max:.4f}"
        )


def default_workers(instance: _Metric) -> int:
    """Threads for scoring a set: NumPy releases the GIL in its heavy kernels, so CPU
    scoring scales with cores; torch and jax parallelize (or run on a device) themselves."""
    return min(8, os.cpu_count() or 1) if backends.resolve(instance.backend) == "numpy" else 1


def score_items(
    instance: _Metric,
    items: Iterable[tuple[Any, Any]],
    num_workers: int | None = None,
    load: Callable[[Any], Any] | None = None,
) -> dict[str, float]:
    """Score ``(key, image)`` pairs in order, ``num_workers`` at a time.

    ``items`` is consumed lazily with a bounded number of images in flight, so a
    generator keeps memory flat. ``load`` (e.g. a decoder) runs in the worker too.
    """
    workers = default_workers(instance) if num_workers is None else max(1, num_workers)

    def score(img: Any) -> float:
        return float(instance(load(img) if load is not None else img))

    if workers == 1:
        return {str(key): score(img) for key, img in items}
    results: dict[str, float] = {}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        pending: deque = deque()
        for key, img in items:
            pending.append((key, pool.submit(score, img)))
            if len(pending) >= 2 * workers:
                done, fut = pending.popleft()
                results[str(done)] = fut.result()
        for done, fut in pending:
            results[str(done)] = fut.result()
    return results


def summarize(instance: _Metric, scores: dict[str, float]) -> DatasetStats:
    """Aggregate precomputed per-image scores of ``instance``."""
    if not scores:
        raise ValueError("no images to describe")
    v = np.fromiter(scores.values(), dtype=np.float64, count=len(scores))
    return DatasetStats(
        metric=instance.name,
        params=dict(instance.params),
        count=len(v),
        mean=float(v.mean()),
        std=float(v.std()),
        min=float(v.min()),
        max=float(v.max()),
        median=float(np.median(v)),
        per_image=scores,
        blur=None if instance.blur is None else instance.blur[0],
        blur_ksize=None if instance.blur is None else instance.blur[1],
    )


def describe(images: Any, metric: Any = score_functions.entropy, *, num_workers: int | None = None, **params):
    """Compute ``metric`` for every image in a set and aggregate the scores.

    ``metric`` is a score function (``ivc.entropy``; ``params`` such as ``bins``, ``blur`` or
    ``backend`` build the instance) or a class instance (``ivc.Entropy(bins=64)``; no ``params``).
    ``images`` is a batch array / tensor ``(N, ...)``, an iterable of PIL images / arrays / tensors
    (consumed lazily, so a generator works for large datasets), or a ``{name: image}`` mapping whose
    names key ``per_image``. Images are scored in ``num_workers`` threads (default: up to 8 for the
    NumPy backend, 1 otherwise).
    """
    if isinstance(metric, _Metric):
        if params:
            raise TypeError("pass parameters to the class constructor, not to describe, when metric is an instance")
        instance = metric
    elif metric in SCORE_FUNCTIONS:
        instance = SCORE_FUNCTIONS[metric](**params)
    else:
        raise TypeError(f"metric must be an ivc score function or class instance (score function), got {metric!r}")
    if isinstance(images, (str, bytes, os.PathLike)):
        raise TypeError("imgvibecheck does not load files; pass a sequence of PIL images or arrays")
    if hasattr(images, "shape"):  # (N, ...) batch: one vectorized call
        out = instance(images)
        batch = np.asarray(foreign_to_numpy(out, array_kind(out)), dtype=np.float64).reshape(-1)
        scores = {f"#{i}": float(x) for i, x in enumerate(batch)}
    else:
        items = images.items() if isinstance(images, Mapping) else ((f"#{i}", x) for i, x in enumerate(images))
        scores = score_items(instance, items, num_workers)
    return summarize(instance, scores)
