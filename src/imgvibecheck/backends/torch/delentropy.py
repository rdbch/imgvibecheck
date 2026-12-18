"""Delentropy: half the entropy of the joint histogram of the Sobel gradients."""

from __future__ import annotations

import math

import torch

from . import convert
from .compiled import compiled
from .histogram import hist_entropy, windowed_entropy

SOBEL_MAX = 4 * 255  # 3x3 Sobel of a uint8 image: integer gradients in [-1020, 1020]


def bin_index(gray: torch.Tensor, bins: int) -> torch.Tensor:
    if gray.dtype == torch.uint8:
        gx, gy = convert.sobel(gray.to(torch.int32), scale=None)
        if bins == 2 * SOBEL_MAX + 1:  # one bin per gradient value: quantization is a shift
            return gx * bins + (gy + SOBEL_MAX * (bins + 1))
        qx = convert.quantize_int(gx, bins, -SOBEL_MAX, SOBEL_MAX)
        qy = convert.quantize_int(gy, bins, -SOBEL_MAX, SOBEL_MAX)
    else:
        gx, gy = convert.sobel(gray)  # scaled to [-1, 1]
        qx = convert.quantize(gx, bins, -1.0, 1.0)
        qy = convert.quantize(gy, bins, -1.0, 1.0)
    return qx * bins + qy


def chunk_score(gray: torch.Tensor, *, bins: int) -> torch.Tensor:
    return hist_entropy(bin_index(gray, bins), bins**2)


def padded_bin_index(gray: torch.Tensor, *, bins: int, pad: tuple[int, int, int, int]) -> torch.Tensor:
    return convert.pad_reflect(bin_index(gray, bins), pad)


@torch.no_grad()
def score(gray, *, bins, normalize):
    run = compiled(chunk_score, gray.device, bins=bins)
    value = torch.cat([run(g) for g in convert.split_batch(gray)])
    factor = 0.5 / (0.5 * math.log2(bins**2)) if normalize else 0.5
    return value * factor


@torch.no_grad()
def get_map(gray, *, bins, normalize, kernel_size, stride, geom, method):
    idx = compiled(padded_bin_index, gray.device, bins=bins, pad=geom.pad)(gray)
    value = windowed_entropy(idx, bins**2, kernel_size, stride, method)
    factor = 0.5 / (0.5 * math.log2(bins**2)) if normalize else 0.5
    return value * factor
