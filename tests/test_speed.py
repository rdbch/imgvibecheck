"""Standardized speed tests, opt-in: ``pytest --speed``.

Every check runs uniformly over the same grid: every metric x every scenario x
every installed backend/device (see ``src/benchmarks/suite.py``). The assertions
are relative, so they hold on any machine:

- scaling: 4x the pixels costs at most 8x the time (linear is 4x)
- batching: a batch never costs more per image than single images
- auto method: within 1.5x of the fastest explicit map method
- regressions (with ``--speed-baseline``): at most 1.3x slower than a saved run,
  e.g. ``python src/benchmarks/bench.py --size 512 512 --json baseline.json``
"""

from __future__ import annotations

import json
import sys
from functools import cache
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src" / "benchmarks"))

from suite import MAP_SCENARIOS, SCENARIOS, available_targets, methods_for, run_case, scenario

import imgvibecheck as ivc

pytestmark = pytest.mark.speed

METRICS = ivc.list_metrics()
TARGETS = available_targets()
BUDGET_S = 0.3
# absolute slack (ms) so sub-millisecond timings don't fail on scheduler noise
SLACK_MS = 0.5


@pytest.fixture(scope="session")
def size(request):
    n = request.config.getoption("--speed-size")
    return (n, n)


@cache
def timed(metric: str, scenario_name: str, target: str, method: str, size: tuple[int, int]) -> float:
    """Median ms per image; cached so every cell is timed once per session."""
    return run_case(metric, scenario(scenario_name), target, method, size, BUDGET_S).timing.median_ms


grid = pytest.mark.parametrize(
    "metric,scenario_name,target",
    [(m, s.name, t) for m in METRICS for s in SCENARIOS for t in TARGETS],
)


@grid
def test_scales_linearly(metric, scenario_name, target, size):
    half = (size[0] // 2, size[1] // 2)
    small, full = timed(metric, scenario_name, target, "auto", half), timed(metric, scenario_name, target, "auto", size)
    assert full <= 8 * small + SLACK_MS, f"{full:.2f} ms at {size} vs {small:.2f} ms at {half}: worse than linear"


@pytest.mark.parametrize("metric,target", [(m, t) for m in METRICS for t in TARGETS])
def test_batching_does_not_cost_more_per_image(metric, target, size):
    single = timed(metric, "global", target, "auto", size)
    batched = timed(metric, "global-batch8", target, "auto", size)
    assert batched <= 1.25 * single + SLACK_MS, f"batch {batched:.2f} ms/image vs single {single:.2f} ms/image"


@pytest.mark.parametrize(
    "metric,scenario_name,target",
    [(m, s.name, t) for m in METRICS for s in MAP_SCENARIOS for t in TARGETS if methods_for(m, s)],
)
def test_auto_method_is_near_fastest(metric, scenario_name, target, size):
    sc = scenario(scenario_name)
    times = {method: timed(metric, scenario_name, target, method, size) for method in methods_for(metric, sc)}
    best = min(times, key=times.get)
    auto = timed(metric, scenario_name, target, "auto", size)
    detail = ", ".join(f"{m}={t:.1f}" for m, t in sorted(times.items(), key=lambda kv: kv[1]))
    assert auto <= 1.5 * times[best] + SLACK_MS, f"auto {auto:.1f} ms vs best {best} {times[best]:.1f} ms ({detail})"


@pytest.fixture(scope="session")
def baseline(request):
    path = request.config.getoption("--speed-baseline")
    if path is None:
        pytest.skip("no --speed-baseline given")
    return json.loads(Path(path).read_text())["results"]


@grid
def test_no_regression_against_baseline(metric, scenario_name, target, size, baseline):
    key = f"{metric}|{scenario_name}|{target}|auto|{size[0]}x{size[1]}"
    if key not in baseline:
        pytest.skip(f"{key} not in baseline")
    old = baseline[key]["timing"]["median_ms"]
    now = timed(metric, scenario_name, target, "auto", size)
    assert now <= 1.3 * old + SLACK_MS, f"{now:.2f} ms vs baseline {old:.2f} ms ({now / old:.2f}x)"
