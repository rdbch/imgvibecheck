"""Shannon entropy of the grayscale intensity histogram."""

from __future__ import annotations

import math
from functools import partial

import jax
import jax.numpy as jnp

from . import convert
from .histogram import hist_entropy, windowed_entropy


def bin_index(gray: jax.Array, bins: int) -> jax.Array:
    if gray.dtype == jnp.uint8:
        # (v * 256) // 255 == v for every uint8 v < 255 -> identity mapping
        return gray if bins == 256 else convert.quantize_int(gray, bins, 0, 255)
    return convert.quantize(gray, bins, 0.0, 1.0)


# pure array math: one compiled call instead of a handful of eager dispatches
@partial(jax.jit, static_argnames=("bins", "normalize"))
def score(gray, *, bins, normalize):
    value = hist_entropy(bin_index(gray, bins), bins)
    if normalize:
        return value * (1.0 / math.log2(bins))
    return value


# the windowed method dispatch below runs in Python (device- and size-dependent); its input is compiled here
@partial(jax.jit, static_argnames=("bins", "pad"))
def _padded_bin_index(gray, bins, pad):
    return convert.pad_reflect(bin_index(gray, bins), pad)


def get_map(gray, *, bins, normalize, kernel_size, stride, geom, method):
    idx = _padded_bin_index(gray, bins, geom.pad)
    scale = 1.0 / math.log2(bins) if normalize else None
    return windowed_entropy(idx, bins, kernel_size, stride, method, scale=scale)
