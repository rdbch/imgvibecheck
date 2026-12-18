"""Laplacian: variance of the 4-neighbour Laplacian, a sharpness / fine-detail score."""

from __future__ import annotations

import torch

from . import convert
from .compiled import compiled
from .mean import windowed_mean

MAX_VARIANCE = 16.0  # L lies in [-4, 4]; a checkerboard alternates between the two extremes


def laplacian(gray: torch.Tensor) -> torch.Tensor:
    """4-neighbour Laplacian ``[[0,1,0],[1,-4,1],[0,1,0]]`` with reflected borders, float32 in
    unit-intensity scale (uint8 is computed in exact integers, then divided by 255)."""
    x = gray.to(torch.int32) if gray.dtype == torch.uint8 else gray.float()
    p = convert.pad_reflect(x, (1, 1, 1, 1))
    lap = p[:, :-2, 1:-1] + p[:, 2:, 1:-1] + p[:, 1:-1, :-2] + p[:, 1:-1, 2:] - 4 * p[:, 1:-1, 1:-1]
    return lap.float() / 255 if gray.dtype == torch.uint8 else lap


def chunk_score(gray: torch.Tensor) -> torch.Tensor:
    return laplacian(gray).flatten(1).var(dim=1, correction=0)


def map_kernel(gray: torch.Tensor, *, normalize, kernel_size, stride, pad) -> torch.Tensor:
    lap = convert.pad_reflect(laplacian(gray), pad)
    mean = windowed_mean(lap, kernel_size, stride)
    value = (windowed_mean(lap * lap, kernel_size, stride) - mean * mean).clamp_(min=0)  # E[L^2] - E[L]^2
    return value / MAX_VARIANCE if normalize else value


@torch.no_grad()
def score(gray, *, normalize):
    run = compiled(chunk_score, gray.device)
    value = torch.cat([run(g) for g in convert.split_batch(gray)])
    return value / MAX_VARIANCE if normalize else value


@torch.no_grad()
def get_map(gray, *, normalize, kernel_size, stride, geom):
    run = compiled(map_kernel, gray.device, normalize=normalize, kernel_size=kernel_size, stride=stride, pad=geom.pad)
    return run(gray)
