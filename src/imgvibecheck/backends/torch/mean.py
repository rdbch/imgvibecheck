"""Global and windowed means of per-pixel features."""

from __future__ import annotations

import torch
import torch.nn.functional as F


def mean(x: torch.Tensor) -> torch.Tensor:
    """Per-image mean -> (N,) float32."""
    return x.reshape(x.shape[0], -1).float().mean(1)


def box_sum(x: torch.Tensor, k: int, s: int, out_h: int, out_w: int) -> torch.Tensor:
    """Sum over every (k, k) window with stride s, via separable float64 integral images."""
    c = F.pad(x.double().cumsum(2), (1, 0))
    c = c[:, :, k : k + (out_w - 1) * s + 1 : s] - c[:, :, : (out_w - 1) * s + 1 : s]
    r = F.pad(c.cumsum(1), (0, 0, 1, 0))
    return r[:, k : k + (out_h - 1) * s + 1 : s] - r[:, : (out_h - 1) * s + 1 : s]


def windowed_mean(x: torch.Tensor, kernel_size: int, stride: int) -> torch.Tensor:
    """Mean of every ``kernel_size`` window of a padded (N, H, W) batch -> float32."""
    hp, wp = x.shape[1:]
    k, s = kernel_size, stride
    out_h, out_w = (hp - k) // s + 1, (wp - k) // s + 1
    if x.device.type != "cpu" or out_h * out_w * k * k < 4 * hp * wp:
        return F.avg_pool2d(x[:, None].float(), k, s)[:, 0]
    # heavily overlapping windows on CPU: the integral image is O(HW), not O(HW k^2 / s^2)
    return (box_sum(x, k, s, out_h, out_w) / (k * k)).float()
