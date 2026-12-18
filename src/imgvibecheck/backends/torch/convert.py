"""PyTorch backend contract (CPU, CUDA, MPS): input conversion, blur, padding, Sobel and quantization helpers."""

from __future__ import annotations

import functools

import numpy as np
import torch

from ...utils import reflect_index
from .compiled import compiled

NAME = "torch"


def has_accelerator() -> bool:
    return torch.cuda.is_available()


def is_native(x) -> bool:
    return isinstance(x, torch.Tensor)


def to_numpy(x) -> np.ndarray:
    return x.detach().cpu().numpy()


def finalize(out, original):
    """A float32 tensor on the input's device (0-d for a single image)."""
    return out.to(device=original.device, dtype=torch.float32)


def default_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def split_batch(gray: torch.Tensor) -> list[torch.Tensor]:
    """Chunks of an (N, H, W) batch for global scores.

    On CPU, ~1M-pixel chunks keep the intermediates cache-resident: a batch of eight
    1024x1024 images is up to 1.6x slower per image in one piece.
    """
    if gray.device.type != "cpu" or gray.shape[0] == 1:
        return [gray]
    return list(torch.split(gray, max(1, (1 << 20) // (gray.shape[1] * gray.shape[2]))))


# ------------------------------------------------------------------ gray conversion
def normalize(x: torch.Tensor) -> torch.Tensor:
    """uint8 stays; everything else becomes float32 in [0, 1] (integers are divided by their max)."""
    if x.dtype == torch.uint8:
        return x
    if x.dtype == torch.bool:
        return x.float()
    if x.dtype.is_floating_point:
        return x.float()
    return x.float() / torch.iinfo(x.dtype).max


def rgb_to_gray_uint8(r: torch.Tensor, g: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Fixed-point ITU-R 601, the same formula as PIL's "L" conversion, so results are bit-identical."""
    r, g, b = r.to(torch.int32), g.to(torch.int32), b.to(torch.int32)
    return ((r * 19595 + g * 38470 + b * 7471 + 0x8000) >> 16).to(torch.uint8)


def as_tensor(x, device) -> torch.Tensor:
    """A tensor on ``device``; by default a tensor stays where it is and an array goes to the best device."""
    if isinstance(x, torch.Tensor):
        x = x.detach()
        return x if device is None else x.to(device)
    a = np.asarray(x)
    if a.dtype.kind == "u" and a.dtype.itemsize > 1:  # torch has poor uint16+ support
        a = a / np.float32(np.iinfo(a.dtype).max)
    if a.dtype == np.float64:
        a = a.astype(np.float32)
    if not a.flags.writeable or not a.flags.c_contiguous:
        a = np.array(a, order="C")
    return torch.from_numpy(a).to(default_device() if device is None else device)


@torch.no_grad()
def prepare(x, layout, device) -> torch.Tensor:
    """Any supported layout -> (N, H, W) uint8 or float32 in [0, 1], on ``device``."""
    x = as_tensor(x, None if device is None else torch.device(device))
    ch = layout.channel_axis
    if not layout.batched:
        x = x[None]
        ch = None if ch is None else ch + 1
    if ch is not None:
        x = x.movedim(ch, 1)
        if x.shape[1] == 1:
            x, ch = x[:, 0], None
    if ch is None and x.dtype in (torch.uint8, torch.float32):
        return x.contiguous()  # already gray: nothing to compute
    return compiled(to_gray, x.device, color=ch is not None)(x)


def to_gray(x: torch.Tensor, *, color: bool) -> torch.Tensor:
    """(N, H, W) or colour (N, C, H, W) -> (N, H, W) uint8 or float32 in [0, 1]."""
    if color:
        if x.dtype == torch.uint8:
            x = rgb_to_gray_uint8(x[:, 0], x[:, 1], x[:, 2])
        else:
            f = normalize(x)
            x = 0.299 * f[:, 0] + 0.587 * f[:, 1] + 0.114 * f[:, 2]
    return normalize(x).contiguous()


# ------------------------------------------------------------------ spatial helpers
def pad_reflect(x: torch.Tensor, pad: tuple[int, int, int, int]) -> torch.Tensor:
    """Reflect-pad the last two axes by (top, bottom, left, right)."""
    top, bottom, left, right = pad
    if not any(pad):
        return x
    if torch.compiler.is_compiling():
        # slices, flips and concatenation: plain index arithmetic in the fused kernels, no host index array
        return reflect_pad_axis(reflect_pad_axis(x, 1, top, bottom), 2, left, right)
    h, w = x.shape[-2:]
    rows = torch.as_tensor(reflect_index(h, top, bottom), device=x.device)
    cols = torch.as_tensor(reflect_index(w, left, right), device=x.device)
    return x.index_select(1, rows).index_select(2, cols)


def reflect_pad_axis(x: torch.Tensor, dim: int, before: int, after: int) -> torch.Tensor:
    """:func:`utils.reflect_index` padding of one axis without a gather (for compiled code)."""
    n = x.shape[dim]
    if before == after == 0:
        return x
    if n == 1:
        return torch.cat([x] * (before + 1 + after), dim)
    if before < n and after < n:
        head = x.narrow(dim, 1, before).flip(dim)
        tail = x.narrow(dim, n - 1 - after, after).flip(dim)
        return torch.cat([head, x, tail], dim)
    # pads longer than the axis: the reflection is periodic, period 2 (n - 1)
    period = 2 * (n - 1)
    cycle = torch.cat([x, x.narrow(dim, 1, n - 2).flip(dim)], dim)
    reps = (before + n + after) // period + 2
    return torch.cat([cycle] * reps, dim).narrow(dim, -before % period, before + n + after)


def sobel(x: torch.Tensor, scale: float | None = 0.25) -> tuple[torch.Tensor, torch.Tensor]:
    """Sobel gradients; the default scale makes a unit step edge give 1.

    With ``scale=None`` integer inputs give exact integer gradients.
    """
    p = pad_reflect(x, (1, 1, 1, 1))
    # separable: [1, 2, 1] smoothing across the derivative direction, then a central difference
    sy = p[:, :-2] + 2 * p[:, 1:-1] + p[:, 2:]
    sx = p[:, :, :-2] + 2 * p[:, :, 1:-1] + p[:, :, 2:]
    gx, gy = sy[:, :, 2:] - sy[:, :, :-2], sx[:, 2:] - sx[:, :-2]
    return (gx, gy) if scale is None else (gx * scale, gy * scale)


def round_uint8(x: torch.Tensor) -> torch.Tensor:
    return x.round().clamp_(0, 255).to(torch.uint8)


@functools.lru_cache(maxsize=64)
def gaussian_weights(sigma: float, ksize: int) -> tuple[float, ...]:
    r = ksize // 2
    t = np.arange(ksize) - r
    w = np.exp(-(t**2) / (2.0 * sigma**2))
    return tuple((w / w.sum()).tolist())


def gaussian_blur(x: torch.Tensor, weights: tuple[float, ...]) -> torch.Tensor:
    """Separable blur of a float batch with odd-length ``weights``; reflect borders (OpenCV's BORDER_REFLECT_101)."""
    ksize = len(weights)
    r = ksize // 2
    h, wd = x.shape[-2:]
    p = pad_reflect(x, (r, r, 0, 0))
    y = sum(weights[i] * p[:, i : i + h] for i in range(ksize))
    p = pad_reflect(y, (0, 0, r, r))
    return sum(weights[i] * p[:, :, i : i + wd] for i in range(ksize))


@torch.no_grad()
def blur(gray: torch.Tensor, sigma: float, ksize: int) -> torch.Tensor:
    """Gaussian pre-blur; uint8 images are blurred in float and rounded back to uint8 (like OpenCV)."""
    if ksize == 1:
        return gray
    return compiled(blur_kernel, gray.device, weights=gaussian_weights(sigma, ksize))(gray)


def blur_kernel(gray: torch.Tensor, *, weights: tuple[float, ...]) -> torch.Tensor:
    if gray.dtype == torch.uint8:
        return round_uint8(gaussian_blur(gray.float(), weights))
    return gaussian_blur(gray, weights)


# ------------------------------------------------------------------ quantization
def quantize(x: torch.Tensor, bins: int, lo: float, hi: float) -> torch.Tensor:
    """floor((x - lo) / (hi - lo) * bins) clipped to [0, bins - 1], int32."""
    return ((x - lo) * (bins / (hi - lo))).clamp_(0, bins - 1).to(torch.int32)


def quantize_int(x: torch.Tensor, bins: int, lo: int, hi: int) -> torch.Tensor:
    """Exact integer version of :func:`quantize` for integer inputs."""
    q = torch.div((x.to(torch.int32) - lo) * bins, hi - lo, rounding_mode="floor")
    return q.clamp_(0, bins - 1)
