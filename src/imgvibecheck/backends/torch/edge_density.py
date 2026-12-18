"""Edge density: fraction of pixels whose Sobel gradient magnitude exceeds a threshold."""

from __future__ import annotations

import math

import torch

from . import convert
from .compiled import compiled
from .mean import mean, windowed_mean

UINT8_SCALE = 4 * 255  # |sobel| of a uint8 image in integer units; a full step edge maps to 1


def edge_feature(gray: torch.Tensor, threshold) -> torch.Tensor:
    """Per-pixel edge indicator (0/1), or the gradient magnitude when ``threshold`` is None."""
    if gray.dtype == torch.uint8:
        # exact integer gradients: thresholding is bit-identical on every backend,
        # even for magnitudes that land exactly on the threshold
        gx, gy = convert.sobel(gray.to(torch.int32), scale=None)
        m2 = gx * gx + gy * gy
        if threshold is None:
            return torch.sqrt(m2.float()) / UINT8_SCALE
        return (m2 > math.floor((threshold * UINT8_SCALE) ** 2)).float()
    gx, gy = convert.sobel(gray)
    mag = torch.sqrt(gx * gx + gy * gy)
    return mag if threshold is None else (mag > threshold).float()


def chunk_score(gray: torch.Tensor, *, threshold) -> torch.Tensor:
    return mean(edge_feature(gray, threshold))


def map_kernel(gray: torch.Tensor, *, threshold, normalize, kernel_size, stride, pad) -> torch.Tensor:
    feature = convert.pad_reflect(edge_feature(gray, threshold), pad)
    value = windowed_mean(feature, kernel_size, stride)
    if normalize:
        return value / (1.0 if threshold is not None else math.sqrt(2))
    return value


@torch.no_grad()
def score(gray, *, threshold, normalize):
    run = compiled(chunk_score, gray.device, threshold=threshold)
    value = torch.cat([run(g) for g in convert.split_batch(gray)])
    if normalize:
        return value / (1.0 if threshold is not None else math.sqrt(2))
    return value


@torch.no_grad()
def get_map(gray, *, threshold, normalize, kernel_size, stride, geom):
    run = compiled(
        map_kernel,
        gray.device,
        threshold=threshold,
        normalize=normalize,
        kernel_size=kernel_size,
        stride=stride,
        pad=geom.pad,
    )
    return run(gray)
