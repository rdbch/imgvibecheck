import importlib.util

import numpy as np
import pytest

HAS_TORCH = importlib.util.find_spec("torch") is not None
HAS_JAX = importlib.util.find_spec("jax") is not None

BACKENDS = ["numpy"] + (["torch"] if HAS_TORCH else []) + (["jax"] if HAS_JAX else [])
ACCEL_BACKENDS = [b for b in BACKENDS if b != "numpy"]


def to_framework(a: np.ndarray, kind: str, device=None):
    if kind == "torch":
        import torch

        return torch.from_numpy(np.ascontiguousarray(a)).to(device or "cpu")
    if kind == "jax":
        import jax.numpy as jnp

        return jnp.asarray(a)
    return a


def to_numpy(x):
    if hasattr(x, "detach"):
        return x.detach().cpu().numpy()
    return np.asarray(x)


def torch_devices():
    if not HAS_TORCH:
        return []
    import torch

    devs = ["cpu"]
    if torch.cuda.is_available():
        devs.append("cuda")
    if torch.backends.mps.is_available():
        devs.append("mps")
    return devs


def torch_devices_without_mps():
    return [d for d in torch_devices() if d != "mps"]


@pytest.fixture
def rng():
    return np.random.default_rng(1234)


@pytest.fixture
def rgb(rng):
    """Smooth-ish RGB image with structure (not pure noise)."""
    y, x = np.mgrid[0:97, 0:131]
    base = 127 + 60 * np.sin(x / 9.0) * np.cos(y / 13.0)
    img = base[..., None] + rng.normal(0, 25, (97, 131, 3))
    return np.clip(img, 0, 255).astype(np.uint8)


# ------------------------------------------------------------- speed tests
def pytest_addoption(parser):
    group = parser.getgroup("imgvibecheck speed")
    group.addoption("--speed", action="store_true", help="run the speed tests (tests/test_speed.py)")
    group.addoption(
        "--speed-baseline", default=None, metavar="JSON", help="fail on regressions against a bench.py --json run"
    )
    group.addoption("--speed-size", type=int, default=512, help="image side for the speed tests (default 512)")


def pytest_collection_modifyitems(config, items):
    if config.getoption("--speed"):
        return
    skip = pytest.mark.skip(reason="speed test: run with --speed")
    for item in items:
        if "speed" in item.keywords:
            item.add_marker(skip)
