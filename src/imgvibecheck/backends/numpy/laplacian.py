"""Laplacian: variance of the 4-neighbour Laplacian, a sharpness / fine-detail score."""

from __future__ import annotations

import numpy as np

from . import convert
from .mean import windowed_mean

MAX_VARIANCE = 16.0  # L lies in [-4, 4]; a checkerboard alternates between the two extremes


def laplacian(gray: np.ndarray) -> np.ndarray:
    """4-neighbour Laplacian ``[[0,1,0],[1,-4,1],[0,1,0]]`` with reflected borders, float64 in
    unit-intensity scale (uint8 is computed in exact integers, then divided by 255)."""
    x = gray.astype(np.int32, copy=False) if gray.dtype == np.uint8 else gray.astype(np.float64, copy=False)
    p = convert.pad_reflect(x, (1, 1, 1, 1))
    lap = p[:, :-2, 1:-1] + p[:, 2:, 1:-1] + p[:, 1:-1, :-2] + p[:, 1:-1, 2:] - 4 * p[:, 1:-1, 1:-1]
    return lap / 255.0 if gray.dtype == np.uint8 else lap


def score(gray, *, normalize):
    lap = laplacian(gray)
    value = lap.reshape(lap.shape[0], -1).var(axis=1)
    return value / MAX_VARIANCE if normalize else value


def get_map(gray, *, normalize, kernel_size, stride, geom):
    lap = convert.pad_reflect(laplacian(gray), geom.pad)
    mean = windowed_mean(lap, kernel_size, stride)
    value = np.maximum(windowed_mean(lap * lap, kernel_size, stride) - mean * mean, 0.0)  # E[L^2] - E[L]^2
    return value / MAX_VARIANCE if normalize else value
