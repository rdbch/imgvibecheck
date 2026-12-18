"""Global and windowed means of per-pixel features."""

from __future__ import annotations

from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax


def mean(x: jax.Array) -> jax.Array:
    """Per-image mean -> (N,) float32."""
    return x.reshape(x.shape[0], -1).astype(jnp.float32).mean(1)


@partial(jax.jit, static_argnames=("kernel_size", "stride"))
def windowed_mean(x: jax.Array, kernel_size: int, stride: int) -> jax.Array:
    """Mean of every ``kernel_size`` window of a padded (N, H, W) batch -> float32."""
    k, s = kernel_size, stride
    total = lax.reduce_window(x.astype(jnp.float32), np.float32(0), lax.add, (1, k, k), (1, s, s), "VALID")
    return total / (k * k)
