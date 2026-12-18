"""Shannon entropy of the grayscale intensity histogram."""

from __future__ import annotations

import math

import torch

from . import convert
from .compiled import compiled
from .histogram import hist_entropy, windowed_entropy


def bin_index(gray: torch.Tensor, bins: int) -> torch.Tensor:
    if gray.dtype == torch.uint8:
        # (v * 256) // 255 == v for every uint8 v < 255 -> identity mapping
        return gray if bins == 256 else convert.quantize_int(gray, bins, 0, 255)
    return convert.quantize(gray, bins, 0.0, 1.0)


def chunk_score(gray: torch.Tensor, *, bins: int) -> torch.Tensor:
    return hist_entropy(bin_index(gray, bins), bins)


def padded_bin_index(gray: torch.Tensor, *, bins: int, pad: tuple[int, int, int, int]) -> torch.Tensor:
    return convert.pad_reflect(bin_index(gray, bins), pad)


@torch.no_grad()
def score(gray, *, bins, normalize):
    run = compiled(chunk_score, gray.device, bins=bins)
    value = torch.cat([run(g) for g in convert.split_batch(gray)])
    if normalize:
        return value * (1.0 / math.log2(bins))
    return value


@torch.no_grad()
def get_map(gray, *, bins, normalize, kernel_size, stride, geom, method):
    if gray.dtype == torch.uint8 and bins == 256 and not any(geom.pad):
        idx = gray  # the identity: nothing to compile
    else:
        idx = compiled(padded_bin_index, gray.device, bins=bins, pad=geom.pad)(gray)
    value = windowed_entropy(idx, bins, kernel_size, stride, method)
    if normalize:
        return value * (1.0 / math.log2(bins))
    return value
