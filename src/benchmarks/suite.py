"""Standardized speed suite: the same scenarios, inputs and timing protocol for
every metric on every backend and device.

- Metrics: every registered metric.
- Scenarios: one global score, a global score over a batch of 8, and three maps
  (sparse k=32 s=16, overlapping k=32 s=4, dense k=15 s=1 "same").
- Targets: every installed backend/device pair (numpy, torch:cpu, torch:cuda,
  torch:mps, jax:cpu, jax:gpu), with inputs created natively on that device.
- Inputs: deterministic synthetic RGB uint8 images (smooth structure + texture
  + sensor noise), a different seed per batch element.
- Timing: warm-up (includes JAX compilation), device synchronization after
  every call, then repeats until a time budget is spent (3 to 50 runs);
  reported as milliseconds per image (median, min, interquartile range).

Used by ``src/benchmarks/bench.py`` and ``tests/test_speed.py``.
"""

from __future__ import annotations

import importlib.util
import os
import platform
import time
from dataclasses import asdict, dataclass, field
from typing import Any, Callable

import numpy as np

import imgvibecheck as ivc

SIZE = (1024, 1024)
BATCH = 8
HISTOGRAM_METHODS = ("bincount", "sort", "boxfilter", "slide")


@dataclass(frozen=True)
class Scenario:
    name: str
    map_kw: dict[str, Any] | None = None  # None: global score
    batch: int = 1


SCENARIOS = (
    Scenario("global"),
    Scenario("global-batch8", batch=BATCH),
    Scenario("map-sparse", {"kernel_size": 32, "stride": 16}),
    Scenario("map-overlap", {"kernel_size": 32, "stride": 4}),
    Scenario("map-dense", {"kernel_size": 15, "stride": 1, "padding": "same"}),
)
MAP_SCENARIOS = tuple(s for s in SCENARIOS if s.map_kw is not None)


def scenario(name: str) -> Scenario:
    return next(s for s in SCENARIOS if s.name == name)


# ---------------------------------------------------------------------- targets
def available_targets() -> list[str]:
    """Every installed ``backend[:device]`` pair on this machine."""
    targets = ["numpy"]
    if importlib.util.find_spec("torch") is not None:
        import torch

        targets.append("torch:cpu")
        if torch.cuda.is_available():
            targets.append("torch:cuda")
        if torch.backends.mps.is_available():
            targets.append("torch:mps")
    if importlib.util.find_spec("jax") is not None:
        import jax

        targets.append("jax:cpu")
        if any(d.platform != "cpu" for d in jax.devices()):
            targets.append("jax:gpu")
    return targets


def split_target(target: str) -> tuple[str, str | None]:
    backend, _, device = target.partition(":")
    return backend, device or None


def is_cpu(target: str) -> bool:
    return split_target(target)[1] in (None, "cpu")


# ----------------------------------------------------------------------- inputs
def make_image(h: int, w: int, seed: int = 0) -> np.ndarray:
    """Deterministic RGB uint8 test image: smooth structure, fine texture and noise."""
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[0:h, 0:w]
    phase = rng.uniform(0, 2 * np.pi, 2)
    base = 127 + 70 * np.sin(x / 23.0 + phase[0]) * np.cos(y / 31.0 + phase[1]) + 40 * np.sin((x + y) / 7.0)
    return np.clip(base[..., None] + rng.normal(0, 20, (h, w, 3)), 0, 255).astype(np.uint8)


def make_input(target: str, sc: Scenario, size: tuple[int, int] = SIZE):
    """The scenario's input, created natively on the target's device."""
    imgs = np.stack([make_image(*size, seed=i) for i in range(sc.batch)])
    x = imgs[0] if sc.batch == 1 else imgs
    backend, device = split_target(target)
    if backend == "torch":
        import torch

        return torch.from_numpy(x).to(device or "cpu")
    if backend == "jax":
        import jax

        return jax.device_put(x, jax.devices("cpu" if device in (None, "cpu") else None)[0])
    return x


def _sync_fn(target: str) -> Callable[[Any], None]:
    backend, device = split_target(target)
    if backend == "torch" and device == "cuda":
        import torch

        return lambda _: torch.cuda.synchronize()
    if backend == "torch" and device == "mps":
        import torch

        return lambda _: torch.mps.synchronize()
    if backend == "jax":
        return lambda out: out.block_until_ready() if hasattr(out, "block_until_ready") else None
    return lambda _: None


# ----------------------------------------------------------------------- timing
@dataclass
class Timing:
    median_ms: float
    min_ms: float
    iqr_ms: float
    runs: int


def measure(fn: Callable[[], Any], sync: Callable[[Any], None], budget_s: float = 1.0, max_runs: int = 50) -> Timing:
    """Warm up, then time ``fn`` until ``budget_s`` is spent (at least 3, at most ``max_runs`` runs)."""
    t0 = time.perf_counter()
    sync(fn())  # first call: allocation, JAX compilation, cost-model warm-up
    if time.perf_counter() - t0 < budget_s / 10:
        sync(fn())
    times: list[float] = []
    spent = 0.0
    while len(times) < 3 or (spent < budget_s and len(times) < max_runs):
        t = time.perf_counter()
        sync(fn())
        times.append(time.perf_counter() - t)
        spent += times[-1]
    q1, med, q3 = np.percentile(times, [25, 50, 75]) * 1e3
    return Timing(float(med), float(min(times) * 1e3), float(q3 - q1), len(times))


@dataclass
class Result:
    metric: str
    scenario: str
    target: str
    method: str
    size: tuple[int, int]
    timing: Timing  # per image
    extra: dict[str, Any] = field(default_factory=dict)

    @property
    def key(self) -> str:
        return f"{self.metric}|{self.scenario}|{self.target}|{self.method}|{self.size[0]}x{self.size[1]}"


def run_case(
    metric: str,
    sc: Scenario,
    target: str,
    method: str = "auto",
    size: tuple[int, int] = SIZE,
    budget_s: float = 1.0,
    x: Any = None,
) -> Result:
    """Time one (metric, scenario, target, method) cell; times are per image."""
    backend, _ = split_target(target)
    x = make_input(target, sc, size) if x is None else x
    if sc.map_kw is None:

        def fn():
            return getattr(ivc, metric)(x, backend=backend)
    else:
        kw = dict(sc.map_kw)
        if metric in ("entropy", "delentropy"):  # only histogram metrics have a map method
            kw["method"] = method

        def fn():
            return getattr(ivc.maps, metric)(x, backend=backend, **kw)

    t = measure(fn, _sync_fn(target), budget_s=budget_s)
    per_image = Timing(t.median_ms / sc.batch, t.min_ms / sc.batch, t.iqr_ms / sc.batch, t.runs)
    return Result(metric, sc.name, target, method, tuple(size), per_image)


def methods_for(metric: str, sc: Scenario) -> tuple[str, ...]:
    """Explicit map methods worth timing: all four for entropy; for delentropy all but the
    boxfilter (2041^2 bins); none for global scenarios or window-mean metrics (edge_density, laplacian)."""
    if sc.map_kw is None or metric not in ("entropy", "delentropy"):
        return ()
    if metric == "delentropy":
        return tuple(m for m in HISTOGRAM_METHODS if m != "boxfilter")
    return HISTOGRAM_METHODS


# -------------------------------------------------------------------- reporting
def environment() -> dict[str, Any]:
    env = {
        "imgvibecheck": ivc.__version__,
        "python": platform.python_version(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "cpu_count": os.cpu_count(),
        "numpy": np.__version__,
    }
    for name in ("torch", "jax"):
        if importlib.util.find_spec(name) is not None:
            env[name] = __import__(name).__version__
    return env


def to_json(results: list[Result], config: dict[str, Any]) -> dict[str, Any]:
    return {
        "environment": environment(),
        "config": config,
        "results": {r.key: {**asdict(r), "size": list(r.size)} for r in results},
    }
