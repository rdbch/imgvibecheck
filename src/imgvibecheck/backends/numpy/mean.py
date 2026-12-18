"""Global and windowed means of per-pixel features."""

from __future__ import annotations

import numpy as np


def mean(x: np.ndarray) -> np.ndarray:
    """Per-image mean -> (N,) float64."""
    return x.reshape(x.shape[0], -1).mean(axis=1, dtype=np.float64)


def box_sum(x: np.ndarray, k: int, s: int, out_h: int, out_w: int, dtype) -> np.ndarray:
    """Sum over every (k, k) window with stride s, via separable integral images."""
    n, hp, wp = x.shape
    c = np.zeros((n, hp, wp + 1), dtype=dtype)
    np.cumsum(x, axis=2, dtype=dtype, out=c[:, :, 1:])
    c = c[:, :, k : k + (out_w - 1) * s + 1 : s] - c[:, :, : (out_w - 1) * s + 1 : s]
    r = np.zeros((n, hp + 1, out_w), dtype=dtype)
    np.cumsum(c, axis=1, out=r[:, 1:])
    return r[:, k : k + (out_h - 1) * s + 1 : s] - r[:, : (out_h - 1) * s + 1 : s]


def windowed_mean(x: np.ndarray, kernel_size: int, stride: int) -> np.ndarray:
    """Mean of every ``kernel_size`` window of a padded (N, H, W) batch."""
    hp, wp = x.shape[1:]
    k, s = kernel_size, stride
    out_h, out_w = (hp - k) // s + 1, (wp - k) // s + 1
    return box_sum(x, k, s, out_h, out_w, np.float64) / (k * k)
