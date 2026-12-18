"""Laplacian: variance of the 4-neighbour Laplacian, a sharpness / fine-detail score."""

from __future__ import annotations

from functools import partial

import jax
import jax.numpy as jnp

from . import convert
from .mean import windowed_mean

MAX_VARIANCE = 16.0  # L lies in [-4, 4]; a checkerboard alternates between the two extremes


def laplacian(gray: jax.Array) -> jax.Array:
    """4-neighbour Laplacian ``[[0,1,0],[1,-4,1],[0,1,0]]`` with reflected borders, float32 in
    unit-intensity scale (uint8 is computed in exact integers, then divided by 255)."""
    x = gray.astype(jnp.int32) if gray.dtype == jnp.uint8 else gray.astype(jnp.float32)
    p = convert.pad_reflect(x, (1, 1, 1, 1))
    lap = p[:, :-2, 1:-1] + p[:, 2:, 1:-1] + p[:, 1:-1, :-2] + p[:, 1:-1, 2:] - 4 * p[:, 1:-1, 1:-1]
    return lap.astype(jnp.float32) / 255 if gray.dtype == jnp.uint8 else lap


# pure array math (score and map): one compiled call each instead of ~15 eager dispatches
@partial(jax.jit, static_argnames=("normalize",))
def score(gray, *, normalize):
    lap = laplacian(gray)
    value = lap.reshape(lap.shape[0], -1).var(axis=1)
    return value / MAX_VARIANCE if normalize else value


@partial(jax.jit, static_argnames=("normalize", "kernel_size", "stride", "geom"))
def get_map(gray, *, normalize, kernel_size, stride, geom):
    lap = convert.pad_reflect(laplacian(gray), geom.pad)
    mean = windowed_mean(lap, kernel_size, stride)
    value = jnp.maximum(windowed_mean(lap * lap, kernel_size, stride) - mean * mean, 0.0)  # E[L^2] - E[L]^2
    return value / MAX_VARIANCE if normalize else value
